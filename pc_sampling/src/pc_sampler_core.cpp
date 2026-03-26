#include "pc_sampler_core.h"
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <unordered_set>

// Error checking macros
#define CUPTI_API_CALL(call)                                            \
do {                                                                    \
    CUptiResult _status = call;                                         \
    if (_status != CUPTI_SUCCESS) {                                     \
        const char *errstr;                                             \
        cuptiGetResultString(_status, &errstr);                         \
        throw std::runtime_error(                                       \
            std::string("CUPTI Error in ") + __FILE__ + ":" +           \
            std::to_string(__LINE__) + " - " + #call + ": " + errstr); \
    }                                                                   \
} while (0)

#define DRIVER_API_CALL(call)                                           \
do {                                                                    \
    CUresult _status = call;                                            \
    if (_status != CUDA_SUCCESS) {                                      \
        const char *errstr;                                             \
        cuGetErrorString(_status, &errstr);                             \
        throw std::runtime_error(                                       \
            std::string("CUDA Driver Error in ") + __FILE__ + ":" +     \
            std::to_string(__LINE__) + " - " + #call + ": " + errstr); \
    }                                                                   \
} while (0)

// Constructor
PCSamplingSession::PCSamplingSession(int deviceId, int samplingPeriod)
    : deviceId_(deviceId),
      samplingPeriod_(samplingPeriod),
      ctx_(nullptr),
      device_(0),
      ownsContext_(false),
      numStallReasons_(0),
      pcSamplingDataAllocated_(false),
      initialized_(false),
      samplingActive_(false),
      pcSamplingEnabled_(false)
{
    memset(&pcSamplingData_, 0, sizeof(pcSamplingData_));
    statistics_.totalSamples = 0;
    statistics_.droppedSamples = 0;

    // Validate sampling period range
    if (samplingPeriod_ != -1 && (samplingPeriod_ < 5 || samplingPeriod_ > 31)) {
        throw std::runtime_error(
            "sampling_period must be between 5-31, or -1 for default. Got: " +
            std::to_string(samplingPeriod_));
    }
}

// Destructor
PCSamplingSession::~PCSamplingSession() {
    try {
        if (samplingActive_) {
            stop();
        }
        if (initialized_) {
            finalize();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error in PCSamplingSession destructor: " << e.what() << std::endl;
    }
}

// Initialize the sampling session
void PCSamplingSession::initialize() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    if (initialized_) {
        throw std::runtime_error("PCSamplingSession already initialized");
    }

    // Initialize CUDA driver
    DRIVER_API_CALL(cuInit(0));

    // Initialize device
    initializeDevice();

    // Initialize profiler API
    CUpti_Profiler_Initialize_Params profilerInitializeParams = {
        CUpti_Profiler_Initialize_Params_STRUCT_SIZE
    };
    CUPTI_API_CALL(cuptiProfilerInitialize(&profilerInitializeParams));

    // Check device support for PC Sampling
    CUpti_Profiler_DeviceSupported_Params params = {
        CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE
    };
    params.cuDevice = deviceId_;
    params.api = CUPTI_PROFILER_PC_SAMPLING;
    CUPTI_API_CALL(cuptiProfilerDeviceSupported(&params));

    if (params.isSupported != CUPTI_PROFILER_CONFIGURATION_SUPPORTED) {
        throw std::runtime_error("Device does not support PC Sampling");
    }

    // Enable PC Sampling
    enablePCSampling();

    // Get stall reasons
    getStallReasonsInfo();

    // Allocate PC sampling data buffer
    allocatePCSamplingData();

    // Configure PC Sampling
    configurePCSampling();

    initialized_ = true;
}

// Start sampling
void PCSamplingSession::start() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    if (!initialized_) {
        throw std::runtime_error("PCSamplingSession not initialized");
    }
    if (samplingActive_) {
        throw std::runtime_error("Sampling already active");
    }

    // Clear previous data
    samples_.clear();
    statistics_.stallReasonCounts.clear();
    statistics_.totalSamples = 0;
    statistics_.droppedSamples = 0;

    // Start PC Sampling
    CUpti_PCSamplingStartParams pcSamplingStartParams = {};
    pcSamplingStartParams.size = CUpti_PCSamplingStartParamsSize;
    pcSamplingStartParams.ctx = ctx_;
    CUPTI_API_CALL(cuptiPCSamplingStart(&pcSamplingStartParams));

    samplingActive_ = true;
}

// Stop sampling
void PCSamplingSession::stop() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    if (!samplingActive_) {
        throw std::runtime_error("No active sampling session");
    }

    // Stop PC Sampling
    CUpti_PCSamplingStopParams pcSamplingStopParams = {};
    pcSamplingStopParams.size = CUpti_PCSamplingStopParamsSize;
    pcSamplingStopParams.ctx = ctx_;
    CUPTI_API_CALL(cuptiPCSamplingStop(&pcSamplingStopParams));

    // Get PC Sampling data
    CUpti_PCSamplingGetDataParams pcSamplingGetDataParams = {};
    pcSamplingGetDataParams.size = CUpti_PCSamplingGetDataParamsSize;
    pcSamplingGetDataParams.ctx = ctx_;
    pcSamplingGetDataParams.pcSamplingData = (void*)&pcSamplingData_;
    CUPTI_API_CALL(cuptiPCSamplingGetData(&pcSamplingGetDataParams));

    // Process the collected data
    processPCSamplingData();

    samplingActive_ = false;
}

// Get stall distribution
py::dict PCSamplingSession::getStallDistribution() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    py::dict result;
    for (const auto& pair : statistics_.stallReasonCounts) {
        result[pair.first.c_str()] = pair.second;
    }
    return result;
}

// Get hotspots
py::list PCSamplingSession::getHotspots(int topN) {
    std::lock_guard<std::mutex> lock(dataMutex_);

    // Calculate total samples per PC
    std::vector<std::pair<size_t, uint64_t>> pcSamples;
    for (size_t i = 0; i < samples_.size(); ++i) {
        uint64_t totalSamples = 0;
        for (const auto& pair : samples_[i].stallReasonSamples) {
            totalSamples += pair.second;
        }
        pcSamples.push_back({i, totalSamples});
    }

    // Sort by sample count
    std::sort(pcSamples.begin(), pcSamples.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    py::list result;
    int count = std::min(topN, (int)pcSamples.size());
    for (int i = 0; i < count; ++i) {
        const auto& sample = samples_[pcSamples[i].first];
        py::dict hotspot;
        hotspot["pc_offset"] = sample.pcOffset;
        hotspot["function_name"] = sample.functionName;
        hotspot["correlation_id"] = sample.correlationId;
        hotspot["total_samples"] = pcSamples[i].second;

        py::dict stallReasons;
        for (const auto& pair : sample.stallReasonSamples) {
            stallReasons[pair.first.c_str()] = pair.second;
        }
        hotspot["stall_reasons"] = stallReasons;
        result.append(hotspot);
    }
    return result;
}

// Get statistics
py::dict PCSamplingSession::getStatistics() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    py::dict result;
    result["total_samples"] = statistics_.totalSamples;
    result["dropped_samples"] = statistics_.droppedSamples;
    result["collected_pc_samples"] = samples_.size();
    return result;
}

// Finalize
void PCSamplingSession::finalize() {
    std::lock_guard<std::mutex> lock(dataMutex_);

    if (!initialized_) {
        return;
    }

    // Free PC sampling data
    freePCSamplingData();

    // Disable PC Sampling
    if (pcSamplingEnabled_) {
        disablePCSampling();
    }

    // Deinitialize profiler
    CUpti_Profiler_DeInitialize_Params profilerDeInitializeParams = {
        CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE
    };
    CUPTI_API_CALL(cuptiProfilerDeInitialize(&profilerDeInitializeParams));

    // Destroy context if we created it
    if (ctx_ && ownsContext_) {
        DRIVER_API_CALL(cuCtxDestroy(ctx_));
    }
    ctx_ = nullptr;
    ownsContext_ = false;

    initialized_ = false;
}

// ============================================================================
// Private helper methods
// ============================================================================

void PCSamplingSession::initializeDevice() {
    // Get CUDA device
    DRIVER_API_CALL(cuDeviceGet(&device_, deviceId_));

    // Try to get existing context (e.g., from PyTorch)
    CUresult result = cuCtxGetCurrent(&ctx_);
    if (result == CUDA_SUCCESS && ctx_ != nullptr) {
        ownsContext_ = false;
    } else {
        // Create new context
#if CUDA_VERSION >= 13000
        CUctxCreateParams params = {};
        DRIVER_API_CALL(cuCtxCreate(&ctx_, &params, 0, device_));
#else
        DRIVER_API_CALL(cuCtxCreate(&ctx_, 0, device_));
#endif
        ownsContext_ = true;
    }

    // Verify compute capability (PC Sampling needs 7.0+)
    int major, minor;
    DRIVER_API_CALL(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_));
    DRIVER_API_CALL(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_));

    if (major < 8) {
        throw std::runtime_error(
            "PC Sampling requires compute capability 8.0 or higher. Device has " +
            std::to_string(major) + "." + std::to_string(minor));
    }
}

void PCSamplingSession::enablePCSampling() {
    CUpti_PCSamplingEnableParams pcSamplingEnableParams = {};
    pcSamplingEnableParams.size = CUpti_PCSamplingEnableParamsSize;
    pcSamplingEnableParams.ctx = ctx_;
    CUPTI_API_CALL(cuptiPCSamplingEnable(&pcSamplingEnableParams));
    pcSamplingEnabled_ = true;
}

void PCSamplingSession::disablePCSampling() {
    CUpti_PCSamplingDisableParams pcSamplingDisableParams = {};
    pcSamplingDisableParams.size = CUpti_PCSamplingDisableParamsSize;
    pcSamplingDisableParams.ctx = ctx_;
    CUPTI_API_CALL(cuptiPCSamplingDisable(&pcSamplingDisableParams));
    pcSamplingEnabled_ = false;
}

void PCSamplingSession::getStallReasonsInfo() {
    // Get number of stall reasons
    CUpti_PCSamplingGetNumStallReasonsParams numStallReasonsParams = {};
    numStallReasonsParams.size = CUpti_PCSamplingGetNumStallReasonsParamsSize;
    numStallReasonsParams.ctx = ctx_;
    numStallReasonsParams.numStallReasons = &numStallReasons_;
    CUPTI_API_CALL(cuptiPCSamplingGetNumStallReasons(&numStallReasonsParams));

    // Allocate memory for stall reason names
    std::vector<char*> stallReasonPtrs(numStallReasons_);
    for (size_t i = 0; i < numStallReasons_; i++) {
        stallReasonPtrs[i] = new char[CUPTI_STALL_REASON_STRING_SIZE];
        memset(stallReasonPtrs[i], 0, CUPTI_STALL_REASON_STRING_SIZE);
    }
    stallReasonIndex_.resize(numStallReasons_);

    // Get stall reasons
    CUpti_PCSamplingGetStallReasonsParams stallReasonsParams = {};
    stallReasonsParams.size = CUpti_PCSamplingGetStallReasonsParamsSize;
    stallReasonsParams.ctx = ctx_;
    stallReasonsParams.numStallReasons = numStallReasons_;
    stallReasonsParams.stallReasonIndex = stallReasonIndex_.data();
    stallReasonsParams.stallReasons = stallReasonPtrs.data();
    CUPTI_API_CALL(cuptiPCSamplingGetStallReasons(&stallReasonsParams));

    // Copy to our vectors
    stallReasons_.resize(numStallReasons_);
    for (size_t i = 0; i < numStallReasons_; i++) {
        stallReasons_[i] = std::string(stallReasonPtrs[i]);
        delete[] stallReasonPtrs[i];
    }
}

void PCSamplingSession::allocatePCSamplingData() {
    pcSamplingData_.size = sizeof(CUpti_PCSamplingData);
    pcSamplingData_.collectNumPcs = NUM_PC_COLLECT;
    pcSamplingData_.pPcData = (CUpti_PCSamplingPCData*)calloc(NUM_PC_COLLECT, sizeof(CUpti_PCSamplingPCData));
    if (!pcSamplingData_.pPcData) {
        throw std::runtime_error("Failed to allocate PC sampling data buffer");
    }

    for (size_t i = 0; i < NUM_PC_COLLECT; i++) {
        pcSamplingData_.pPcData[i].stallReason = (CUpti_PCSamplingStallReason*)calloc(
            numStallReasons_, sizeof(CUpti_PCSamplingStallReason));
        if (!pcSamplingData_.pPcData[i].stallReason) {
            throw std::runtime_error("Failed to allocate stall reason buffer");
        }
    }
    pcSamplingDataAllocated_ = true;
}

void PCSamplingSession::freePCSamplingData() {
    if (!pcSamplingDataAllocated_) return;

    // Free function names (they are allocated by CUPTI)
    std::unordered_set<char*> functions;
    for (size_t i = 0; i < pcSamplingData_.collectNumPcs; i++) {
        if (pcSamplingData_.pPcData[i].functionName) {
            functions.insert(pcSamplingData_.pPcData[i].functionName);
        }
    }
    for (auto* fn : functions) {
        free(fn);
    }

    // Free stall reason buffers
    for (size_t i = 0; i < pcSamplingData_.collectNumPcs; i++) {
        if (pcSamplingData_.pPcData[i].stallReason) {
            free(pcSamplingData_.pPcData[i].stallReason);
        }
    }

    // Free PC data array
    if (pcSamplingData_.pPcData) {
        free(pcSamplingData_.pPcData);
    }

    pcSamplingDataAllocated_ = false;
}

void PCSamplingSession::configurePCSampling() {
    // Enable start/stop control
    CUpti_PCSamplingConfigurationInfo enableStartStop = {};
    enableStartStop.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
    enableStartStop.attributeData.enableStartStopControlData.enableStartStopControl = true;

    // Set sampling data buffer
    CUpti_PCSamplingConfigurationInfo samplingDataBuffer = {};
    samplingDataBuffer.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
    samplingDataBuffer.attributeData.samplingDataBufferData.samplingDataBuffer = (void*)&pcSamplingData_;

    std::vector<CUpti_PCSamplingConfigurationInfo> configs;
    configs.push_back(enableStartStop);
    configs.push_back(samplingDataBuffer);

    // Set custom sampling period if specified (not using default)
    if (samplingPeriod_ != -1) {
        CUpti_PCSamplingConfigurationInfo samplingPeriodConfig = {};
        samplingPeriodConfig.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
        samplingPeriodConfig.attributeData.samplingPeriodData.samplingPeriod = static_cast<uint32_t>(samplingPeriod_);
        configs.push_back(samplingPeriodConfig);
    }

    CUpti_PCSamplingConfigurationInfoParams configParams = {};
    configParams.size = CUpti_PCSamplingConfigurationInfoParamsSize;
    configParams.ctx = ctx_;
    configParams.numAttributes = configs.size();
    configParams.pPCSamplingConfigurationInfo = configs.data();

    CUPTI_API_CALL(cuptiPCSamplingSetConfigurationAttribute(&configParams));
}

void PCSamplingSession::processPCSamplingData() {
    // Update statistics
    // Note: We don't use pcSamplingData_.totalSamples directly because it may be 0
    // in some environments
    statistics_.droppedSamples += pcSamplingData_.droppedSamples;

    // Process each PC
    for (size_t i = 0; i < pcSamplingData_.totalNumPcs; i++) {
        const auto& pcData = pcSamplingData_.pPcData[i];

        PCSample sample;
        sample.pcOffset = pcData.pcOffset;
        sample.functionName = pcData.functionName ? std::string(pcData.functionName) : "";
        sample.correlationId = pcData.correlationId;

        // Process stall reasons
        for (size_t j = 0; j < pcData.stallReasonCount; j++) {
            const char* stallReasonName = getStallReasonName(pcData.stallReason[j].pcSamplingStallReasonIndex);
            uint64_t samples = pcData.stallReason[j].samples;

            sample.stallReasonSamples[stallReasonName] = samples;

            // Update global statistics
            statistics_.stallReasonCounts[stallReasonName] += samples;
        }

        samples_.push_back(sample);
    }

    // Calculate totalSamples as sum of all stall reason counts
    // This is necessary because pcSamplingData_.totalSamples may be 0 in some environments
    statistics_.totalSamples = 0;
    for (const auto& pair : statistics_.stallReasonCounts) {
        statistics_.totalSamples += pair.second;
    }
}

const char* PCSamplingSession::getStallReasonName(uint32_t stallReasonIdx) {
    for (size_t i = 0; i < numStallReasons_; i++) {
        if (stallReasonIndex_[i] == stallReasonIdx) {
            return stallReasons_[i].c_str();
        }
    }
    return "UNKNOWN";
}
