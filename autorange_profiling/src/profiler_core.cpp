#include "profiler_core.h"
#include <iostream>
#include <stdexcept>
#include <cstring>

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

#define NVPW_API_CALL(call)                                             \
do {                                                                    \
    NVPA_Status _status = call;                                         \
    if (_status != NVPA_STATUS_SUCCESS) {                               \
        throw std::runtime_error(                                       \
            std::string("NVPW Error in ") + __FILE__ + ":" +            \
            std::to_string(__LINE__) + " - " + #call);                  \
    }                                                                   \
} while (0)

// ============================================================================
// Inlined NVPW helper functions (replacing profilerHostUtil dependency)
// ============================================================================

namespace {

// Get raw metric requests from metric names
bool GetRawMetricRequests(
    const std::string& chipName,
    const std::vector<std::string>& metricNames,
    std::vector<NVPA_RawMetricRequest>& rawMetricRequests,
    const uint8_t* pCounterAvailabilityImage)
{
    NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params calculateScratchBufferSizeParam = {
        NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params_STRUCT_SIZE
    };
    calculateScratchBufferSizeParam.pChipName = chipName.c_str();
    calculateScratchBufferSizeParam.pCounterAvailabilityImage = pCounterAvailabilityImage;
    NVPA_Status status = NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize(&calculateScratchBufferSizeParam);
    if (status != NVPA_STATUS_SUCCESS) return false;

    std::vector<uint8_t> scratchBuffer(calculateScratchBufferSizeParam.scratchBufferSize);
    NVPW_CUDA_MetricsEvaluator_Initialize_Params metricEvaluatorInitializeParams = {
        NVPW_CUDA_MetricsEvaluator_Initialize_Params_STRUCT_SIZE
    };
    metricEvaluatorInitializeParams.scratchBufferSize = scratchBuffer.size();
    metricEvaluatorInitializeParams.pScratchBuffer = scratchBuffer.data();
    metricEvaluatorInitializeParams.pChipName = chipName.c_str();
    metricEvaluatorInitializeParams.pCounterAvailabilityImage = pCounterAvailabilityImage;
    status = NVPW_CUDA_MetricsEvaluator_Initialize(&metricEvaluatorInitializeParams);
    if (status != NVPA_STATUS_SUCCESS) return false;
    NVPW_MetricsEvaluator* metricEvaluator = metricEvaluatorInitializeParams.pMetricsEvaluator;

    std::vector<const char*> rawMetricNames;
    for (const auto& metricName : metricNames) {
        NVPW_MetricEvalRequest metricEvalRequest;
        NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params convertMetricToEvalRequest = {
            NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params_STRUCT_SIZE
        };
        convertMetricToEvalRequest.pMetricsEvaluator = metricEvaluator;
        convertMetricToEvalRequest.pMetricName = metricName.c_str();
        convertMetricToEvalRequest.pMetricEvalRequest = &metricEvalRequest;
        convertMetricToEvalRequest.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
        status = NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest(&convertMetricToEvalRequest);
        if (status != NVPA_STATUS_SUCCESS) {
            NVPW_MetricsEvaluator_Destroy_Params destroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
            destroyParams.pMetricsEvaluator = metricEvaluator;
            NVPW_MetricsEvaluator_Destroy(&destroyParams);
            return false;
        }

        std::vector<const char*> rawDependencies;
        NVPW_MetricsEvaluator_GetMetricRawDependencies_Params getMetricRawDependenciesParms = {
            NVPW_MetricsEvaluator_GetMetricRawDependencies_Params_STRUCT_SIZE
        };
        getMetricRawDependenciesParms.pMetricsEvaluator = metricEvaluator;
        getMetricRawDependenciesParms.pMetricEvalRequests = &metricEvalRequest;
        getMetricRawDependenciesParms.numMetricEvalRequests = 1;
        getMetricRawDependenciesParms.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
        getMetricRawDependenciesParms.metricEvalRequestStrideSize = sizeof(NVPW_MetricEvalRequest);
        status = NVPW_MetricsEvaluator_GetMetricRawDependencies(&getMetricRawDependenciesParms);
        if (status != NVPA_STATUS_SUCCESS) {
            NVPW_MetricsEvaluator_Destroy_Params destroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
            destroyParams.pMetricsEvaluator = metricEvaluator;
            NVPW_MetricsEvaluator_Destroy(&destroyParams);
            return false;
        }
        rawDependencies.resize(getMetricRawDependenciesParms.numRawDependencies);
        getMetricRawDependenciesParms.ppRawDependencies = rawDependencies.data();
        status = NVPW_MetricsEvaluator_GetMetricRawDependencies(&getMetricRawDependenciesParms);
        if (status != NVPA_STATUS_SUCCESS) {
            NVPW_MetricsEvaluator_Destroy_Params destroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
            destroyParams.pMetricsEvaluator = metricEvaluator;
            NVPW_MetricsEvaluator_Destroy(&destroyParams);
            return false;
        }

        for (size_t i = 0; i < rawDependencies.size(); ++i) {
            rawMetricNames.push_back(rawDependencies[i]);
        }
    }

    for (const auto& rawMetricName : rawMetricNames) {
        NVPA_RawMetricRequest metricRequest = { NVPA_RAW_METRIC_REQUEST_STRUCT_SIZE };
        metricRequest.pMetricName = rawMetricName;
        metricRequest.isolated = true;
        metricRequest.keepInstances = true;
        rawMetricRequests.push_back(metricRequest);
    }

    NVPW_MetricsEvaluator_Destroy_Params metricEvaluatorDestroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
    metricEvaluatorDestroyParams.pMetricsEvaluator = metricEvaluator;
    status = NVPW_MetricsEvaluator_Destroy(&metricEvaluatorDestroyParams);
    return status == NVPA_STATUS_SUCCESS;
}

// Generate config image from metric names
bool GetConfigImage(
    const std::string& chipName,
    const std::vector<std::string>& metricNames,
    std::vector<uint8_t>& configImage,
    const uint8_t* pCounterAvailabilityImage)
{
    std::vector<NVPA_RawMetricRequest> rawMetricRequests;
    if (!GetRawMetricRequests(chipName, metricNames, rawMetricRequests, pCounterAvailabilityImage)) {
        return false;
    }

    NVPW_CUDA_RawMetricsConfig_Create_V2_Params rawMetricsConfigCreateParams = {
        NVPW_CUDA_RawMetricsConfig_Create_V2_Params_STRUCT_SIZE
    };
    rawMetricsConfigCreateParams.activityKind = NVPA_ACTIVITY_KIND_PROFILER;
    rawMetricsConfigCreateParams.pChipName = chipName.c_str();
    rawMetricsConfigCreateParams.pCounterAvailabilityImage = pCounterAvailabilityImage;
    NVPA_Status status = NVPW_CUDA_RawMetricsConfig_Create_V2(&rawMetricsConfigCreateParams);
    if (status != NVPA_STATUS_SUCCESS) return false;
    NVPA_RawMetricsConfig* pRawMetricsConfig = rawMetricsConfigCreateParams.pRawMetricsConfig;

    if (pCounterAvailabilityImage) {
        NVPW_RawMetricsConfig_SetCounterAvailability_Params setCounterAvailabilityParams = {
            NVPW_RawMetricsConfig_SetCounterAvailability_Params_STRUCT_SIZE
        };
        setCounterAvailabilityParams.pRawMetricsConfig = pRawMetricsConfig;
        setCounterAvailabilityParams.pCounterAvailabilityImage = pCounterAvailabilityImage;
        status = NVPW_RawMetricsConfig_SetCounterAvailability(&setCounterAvailabilityParams);
        if (status != NVPA_STATUS_SUCCESS) {
            NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
            destroyParams.pRawMetricsConfig = pRawMetricsConfig;
            NVPW_RawMetricsConfig_Destroy(&destroyParams);
            return false;
        }
    }

    NVPW_RawMetricsConfig_BeginPassGroup_Params beginPassGroupParams = {
        NVPW_RawMetricsConfig_BeginPassGroup_Params_STRUCT_SIZE
    };
    beginPassGroupParams.pRawMetricsConfig = pRawMetricsConfig;
    status = NVPW_RawMetricsConfig_BeginPassGroup(&beginPassGroupParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
        destroyParams.pRawMetricsConfig = pRawMetricsConfig;
        NVPW_RawMetricsConfig_Destroy(&destroyParams);
        return false;
    }

    NVPW_RawMetricsConfig_AddMetrics_Params addMetricsParams = {
        NVPW_RawMetricsConfig_AddMetrics_Params_STRUCT_SIZE
    };
    addMetricsParams.pRawMetricsConfig = pRawMetricsConfig;
    addMetricsParams.pRawMetricRequests = rawMetricRequests.data();
    addMetricsParams.numMetricRequests = rawMetricRequests.size();
    status = NVPW_RawMetricsConfig_AddMetrics(&addMetricsParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
        destroyParams.pRawMetricsConfig = pRawMetricsConfig;
        NVPW_RawMetricsConfig_Destroy(&destroyParams);
        return false;
    }

    NVPW_RawMetricsConfig_EndPassGroup_Params endPassGroupParams = {
        NVPW_RawMetricsConfig_EndPassGroup_Params_STRUCT_SIZE
    };
    endPassGroupParams.pRawMetricsConfig = pRawMetricsConfig;
    status = NVPW_RawMetricsConfig_EndPassGroup(&endPassGroupParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
        destroyParams.pRawMetricsConfig = pRawMetricsConfig;
        NVPW_RawMetricsConfig_Destroy(&destroyParams);
        return false;
    }

    NVPW_RawMetricsConfig_GenerateConfigImage_Params generateConfigImageParams = {
        NVPW_RawMetricsConfig_GenerateConfigImage_Params_STRUCT_SIZE
    };
    generateConfigImageParams.pRawMetricsConfig = pRawMetricsConfig;
    status = NVPW_RawMetricsConfig_GenerateConfigImage(&generateConfigImageParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
        destroyParams.pRawMetricsConfig = pRawMetricsConfig;
        NVPW_RawMetricsConfig_Destroy(&destroyParams);
        return false;
    }

    NVPW_RawMetricsConfig_GetConfigImage_Params getConfigImageParams = {
        NVPW_RawMetricsConfig_GetConfigImage_Params_STRUCT_SIZE
    };
    getConfigImageParams.pRawMetricsConfig = pRawMetricsConfig;
    getConfigImageParams.bytesAllocated = 0;
    getConfigImageParams.pBuffer = nullptr;
    status = NVPW_RawMetricsConfig_GetConfigImage(&getConfigImageParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
        destroyParams.pRawMetricsConfig = pRawMetricsConfig;
        NVPW_RawMetricsConfig_Destroy(&destroyParams);
        return false;
    }

    configImage.resize(getConfigImageParams.bytesCopied);
    getConfigImageParams.bytesAllocated = configImage.size();
    getConfigImageParams.pBuffer = configImage.data();
    status = NVPW_RawMetricsConfig_GetConfigImage(&getConfigImageParams);

    NVPW_RawMetricsConfig_Destroy_Params destroyParams = { NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE };
    destroyParams.pRawMetricsConfig = pRawMetricsConfig;
    NVPW_RawMetricsConfig_Destroy(&destroyParams);

    return status == NVPA_STATUS_SUCCESS;
}

// Generate counter data prefix image
bool GetCounterDataPrefixImage(
    const std::string& chipName,
    const std::vector<std::string>& metricNames,
    std::vector<uint8_t>& counterDataImagePrefix,
    const uint8_t* pCounterAvailabilityImage)
{
    std::vector<NVPA_RawMetricRequest> rawMetricRequests;
    if (!GetRawMetricRequests(chipName, metricNames, rawMetricRequests, pCounterAvailabilityImage)) {
        return false;
    }

    NVPW_CUDA_CounterDataBuilder_Create_Params counterDataBuilderCreateParams = {
        NVPW_CUDA_CounterDataBuilder_Create_Params_STRUCT_SIZE
    };
    counterDataBuilderCreateParams.pChipName = chipName.c_str();
    counterDataBuilderCreateParams.pCounterAvailabilityImage = pCounterAvailabilityImage;
    NVPA_Status status = NVPW_CUDA_CounterDataBuilder_Create(&counterDataBuilderCreateParams);
    if (status != NVPA_STATUS_SUCCESS) return false;

    NVPW_CounterDataBuilder_AddMetrics_Params addMetricsParams = {
        NVPW_CounterDataBuilder_AddMetrics_Params_STRUCT_SIZE
    };
    addMetricsParams.pCounterDataBuilder = counterDataBuilderCreateParams.pCounterDataBuilder;
    addMetricsParams.pRawMetricRequests = rawMetricRequests.data();
    addMetricsParams.numMetricRequests = rawMetricRequests.size();
    status = NVPW_CounterDataBuilder_AddMetrics(&addMetricsParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_CounterDataBuilder_Destroy_Params destroyParams = { NVPW_CounterDataBuilder_Destroy_Params_STRUCT_SIZE };
        destroyParams.pCounterDataBuilder = counterDataBuilderCreateParams.pCounterDataBuilder;
        NVPW_CounterDataBuilder_Destroy(&destroyParams);
        return false;
    }

    NVPW_CounterDataBuilder_GetCounterDataPrefix_Params getCounterDataPrefixParams = {
        NVPW_CounterDataBuilder_GetCounterDataPrefix_Params_STRUCT_SIZE
    };
    getCounterDataPrefixParams.pCounterDataBuilder = counterDataBuilderCreateParams.pCounterDataBuilder;
    getCounterDataPrefixParams.bytesAllocated = 0;
    getCounterDataPrefixParams.pBuffer = nullptr;
    status = NVPW_CounterDataBuilder_GetCounterDataPrefix(&getCounterDataPrefixParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_CounterDataBuilder_Destroy_Params destroyParams = { NVPW_CounterDataBuilder_Destroy_Params_STRUCT_SIZE };
        destroyParams.pCounterDataBuilder = counterDataBuilderCreateParams.pCounterDataBuilder;
        NVPW_CounterDataBuilder_Destroy(&destroyParams);
        return false;
    }

    counterDataImagePrefix.resize(getCounterDataPrefixParams.bytesCopied);
    getCounterDataPrefixParams.bytesAllocated = counterDataImagePrefix.size();
    getCounterDataPrefixParams.pBuffer = counterDataImagePrefix.data();
    status = NVPW_CounterDataBuilder_GetCounterDataPrefix(&getCounterDataPrefixParams);

    NVPW_CounterDataBuilder_Destroy_Params destroyParams = { NVPW_CounterDataBuilder_Destroy_Params_STRUCT_SIZE };
    destroyParams.pCounterDataBuilder = counterDataBuilderCreateParams.pCounterDataBuilder;
    NVPW_CounterDataBuilder_Destroy(&destroyParams);

    return status == NVPA_STATUS_SUCCESS;
}

// Evaluate metrics from counter data image
bool GetMetricGpuValue(
    const std::string& chipName,
    const std::vector<uint8_t>& counterDataImage,
    const std::vector<std::string>& metricNames,
    std::vector<MetricNameValue>& metricNameValueMap,
    const uint8_t* pCounterAvailabilityImage)
{
    if (counterDataImage.empty()) {
        std::cerr << "Counter Data Image is empty!" << std::endl;
        return false;
    }

    NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params calculateScratchBufferSizeParam = {
        NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params_STRUCT_SIZE
    };
    calculateScratchBufferSizeParam.pChipName = chipName.c_str();
    calculateScratchBufferSizeParam.pCounterAvailabilityImage = pCounterAvailabilityImage;
    NVPA_Status status = NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize(&calculateScratchBufferSizeParam);
    if (status != NVPA_STATUS_SUCCESS) return false;

    std::vector<uint8_t> scratchBuffer(calculateScratchBufferSizeParam.scratchBufferSize);
    NVPW_CUDA_MetricsEvaluator_Initialize_Params metricEvaluatorInitializeParams = {
        NVPW_CUDA_MetricsEvaluator_Initialize_Params_STRUCT_SIZE
    };
    metricEvaluatorInitializeParams.scratchBufferSize = scratchBuffer.size();
    metricEvaluatorInitializeParams.pScratchBuffer = scratchBuffer.data();
    metricEvaluatorInitializeParams.pChipName = chipName.c_str();
    metricEvaluatorInitializeParams.pCounterAvailabilityImage = pCounterAvailabilityImage;
    status = NVPW_CUDA_MetricsEvaluator_Initialize(&metricEvaluatorInitializeParams);
    if (status != NVPA_STATUS_SUCCESS) return false;
    NVPW_MetricsEvaluator* metricEvaluator = metricEvaluatorInitializeParams.pMetricsEvaluator;

    NVPW_CounterData_GetNumRanges_Params getNumRangesParams = { NVPW_CounterData_GetNumRanges_Params_STRUCT_SIZE };
    getNumRangesParams.pCounterDataImage = counterDataImage.data();
    status = NVPW_CounterData_GetNumRanges(&getNumRangesParams);
    if (status != NVPA_STATUS_SUCCESS) {
        NVPW_MetricsEvaluator_Destroy_Params destroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
        destroyParams.pMetricsEvaluator = metricEvaluator;
        NVPW_MetricsEvaluator_Destroy(&destroyParams);
        return false;
    }

    for (size_t metricIndex = 0; metricIndex < metricNames.size(); ++metricIndex) {
        NVPW_MetricEvalRequest metricEvalRequest;
        NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params convertMetricToEvalRequest = {
            NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params_STRUCT_SIZE
        };
        convertMetricToEvalRequest.pMetricsEvaluator = metricEvaluator;
        convertMetricToEvalRequest.pMetricName = metricNames[metricIndex].c_str();
        convertMetricToEvalRequest.pMetricEvalRequest = &metricEvalRequest;
        convertMetricToEvalRequest.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
        status = NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest(&convertMetricToEvalRequest);
        if (status != NVPA_STATUS_SUCCESS) {
            NVPW_MetricsEvaluator_Destroy_Params destroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
            destroyParams.pMetricsEvaluator = metricEvaluator;
            NVPW_MetricsEvaluator_Destroy(&destroyParams);
            return false;
        }

        MetricNameValue metricNameValue;
        metricNameValue.metricName = metricNames[metricIndex];

        for (size_t rangeIndex = 0; rangeIndex < getNumRangesParams.numRanges; ++rangeIndex) {
            NVPW_Profiler_CounterData_GetRangeDescriptions_Params getRangeDescParams = {
                NVPW_Profiler_CounterData_GetRangeDescriptions_Params_STRUCT_SIZE
            };
            getRangeDescParams.pCounterDataImage = counterDataImage.data();
            getRangeDescParams.rangeIndex = rangeIndex;
            status = NVPW_Profiler_CounterData_GetRangeDescriptions(&getRangeDescParams);
            if (status != NVPA_STATUS_SUCCESS) continue;

            std::vector<const char*> descriptionPtrs(getRangeDescParams.numDescriptions);
            getRangeDescParams.ppDescriptions = descriptionPtrs.data();
            status = NVPW_Profiler_CounterData_GetRangeDescriptions(&getRangeDescParams);
            if (status != NVPA_STATUS_SUCCESS) continue;

            std::string rangeName;
            for (size_t descriptionIndex = 0; descriptionIndex < getRangeDescParams.numDescriptions; ++descriptionIndex) {
                if (descriptionIndex) rangeName += "/";
                rangeName += descriptionPtrs[descriptionIndex];
            }

            NVPW_MetricsEvaluator_SetDeviceAttributes_Params setDeviceAttribParams = {
                NVPW_MetricsEvaluator_SetDeviceAttributes_Params_STRUCT_SIZE
            };
            setDeviceAttribParams.pMetricsEvaluator = metricEvaluator;
            setDeviceAttribParams.pCounterDataImage = counterDataImage.data();
            setDeviceAttribParams.counterDataImageSize = counterDataImage.size();
            status = NVPW_MetricsEvaluator_SetDeviceAttributes(&setDeviceAttribParams);
            if (status != NVPA_STATUS_SUCCESS) continue;

            double metricValue = 0.0;
            NVPW_MetricsEvaluator_EvaluateToGpuValues_Params evaluateToGpuValuesParams = {
                NVPW_MetricsEvaluator_EvaluateToGpuValues_Params_STRUCT_SIZE
            };
            evaluateToGpuValuesParams.pMetricsEvaluator = metricEvaluator;
            evaluateToGpuValuesParams.pMetricEvalRequests = &metricEvalRequest;
            evaluateToGpuValuesParams.numMetricEvalRequests = 1;
            evaluateToGpuValuesParams.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
            evaluateToGpuValuesParams.metricEvalRequestStrideSize = sizeof(NVPW_MetricEvalRequest);
            evaluateToGpuValuesParams.pCounterDataImage = counterDataImage.data();
            evaluateToGpuValuesParams.counterDataImageSize = counterDataImage.size();
            evaluateToGpuValuesParams.rangeIndex = rangeIndex;
            evaluateToGpuValuesParams.isolated = true;
            evaluateToGpuValuesParams.pMetricValues = &metricValue;
            status = NVPW_MetricsEvaluator_EvaluateToGpuValues(&evaluateToGpuValuesParams);
            if (status != NVPA_STATUS_SUCCESS) continue;

            metricNameValue.rangeNames.push_back(rangeName);
            metricNameValue.values.push_back(metricValue);
        }
        metricNameValueMap.push_back(metricNameValue);
    }

    NVPW_MetricsEvaluator_Destroy_Params metricEvaluatorDestroyParams = { NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE };
    metricEvaluatorDestroyParams.pMetricsEvaluator = metricEvaluator;
    status = NVPW_MetricsEvaluator_Destroy(&metricEvaluatorDestroyParams);
    return status == NVPA_STATUS_SUCCESS;
}

} // anonymous namespace

// ============================================================================
// ProfilerSession implementation
// ============================================================================

// Constructor
ProfilerSession::ProfilerSession(const std::vector<std::string>& metrics,
                                                                int deviceId)
    : ctx_(nullptr),
      device_(0),
      ownsContext_(false),
      metrics_(metrics),
      deviceId_(deviceId),
      initialized_(false),
      sessionActive_(false)
{
    if (metrics_.empty()) {
        throw std::invalid_argument("Metrics list cannot be empty");
    }
}

// Destructor
ProfilerSession::~ProfilerSession() {
    try {
        if (sessionActive_) {
            stop();
        }
        if (initialized_) {
            finalize();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error in ProfilerSession destructor: " << e.what() << std::endl;
    }
}

// Initialize profiler
void ProfilerSession::initialize() {
    std::lock_guard<std::mutex> lock(stateMutex_);

    if (initialized_) {
        throw std::runtime_error("ProfilerSession already initialized");
    }

    // Initialize CUDA driver
    DRIVER_API_CALL(cuInit(0));

    // Get device
    DRIVER_API_CALL(cuDeviceGet(&device_, deviceId_));

    // Verify compute capability (requires 8.0+ for full profiler support)
    int major, minor;
    DRIVER_API_CALL(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_));
    DRIVER_API_CALL(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_));
    if (major < 8) {
        throw std::runtime_error(
            "Autorange Profiling requires compute capability 8.0 or higher. Device has " +
            std::to_string(major) + "." + std::to_string(minor));
    }

    // Try to get current context (reuse existing, e.g., from PyTorch)
    CUresult result = cuCtxGetCurrent(&ctx_);
    if (result == CUDA_SUCCESS && ctx_ != nullptr) {
        // Reuse existing context
        ownsContext_ = false;
    } else {
        // Create new context if none exists
#if CUDA_VERSION >= 13000
        CUctxCreateParams params = {};
        DRIVER_API_CALL(cuCtxCreate(&ctx_, &params, 0, device_));
#else
        DRIVER_API_CALL(cuCtxCreate(&ctx_, 0, device_));
#endif
        ownsContext_ = true;
    }

    // Initialize profiler API
    initializeProfilerAPI();

    // Get chip name
    getChipName();

    // Get counter availability
    getCounterAvailability();

    // Initialize NVPW
    NVPW_InitializeHost_Params initializeHostParams = { NVPW_InitializeHost_Params_STRUCT_SIZE };
    NVPW_API_CALL(NVPW_InitializeHost(&initializeHostParams));

    // Generate config and prefix images
    generateConfigImage();
    getCounterDataPrefix();

    // Create counter data image
    createCounterDataImage();

    initialized_ = true;
}

// Start profiling
void ProfilerSession::start() {
    std::lock_guard<std::mutex> lock(stateMutex_);

    if (!initialized_) {
        throw std::runtime_error("ProfilerSession not initialized");
    }
    if (sessionActive_) {
        throw std::runtime_error("Profiling session already active");
    }

    beginSession();
    setConfig();
    enableProfiling();

    sessionActive_ = true;
}

// Stop profiling
void ProfilerSession::stop() {
    std::lock_guard<std::mutex> lock(stateMutex_);

    if (!sessionActive_) {
        throw std::runtime_error("No active profiling session");
    }

    disableProfiling();
    unsetConfig();
    endSession();

    sessionActive_ = false;
}

// Get profiling results
py::dict ProfilerSession::getResults() {
    std::lock_guard<std::mutex> lock(stateMutex_);

    if (!initialized_) {
        throw std::runtime_error("ProfilerSession not initialized");
    }
    if (sessionActive_) {
        throw std::runtime_error("Cannot get results while session is active");
    }

    // Evaluate metrics using inlined function
    std::vector<MetricNameValue> metricValues;

    bool success = GetMetricGpuValue(
        chipName_,
        counterDataImage_,
        metrics_,
        metricValues,
        counterAvailabilityImage_.data()
    );

    if (!success) {
        throw std::runtime_error("Failed to evaluate metrics");
    }

    // Convert to Python dict
    py::dict results;
    py::dict metricsDict;

    for (const auto& metricValue : metricValues) {
        py::list valuesList;
        py::list rangesList;

        for (size_t i = 0; i < metricValue.values.size(); ++i) {
            rangesList.append(metricValue.rangeNames[i]);
            valuesList.append(metricValue.values[i]);
        }

        py::dict metricData;
        metricData["values"] = valuesList;
        metricData["ranges"] = rangesList;
        metricsDict[metricValue.metricName.c_str()] = metricData;
    }

    results["metrics"] = metricsDict;

    return results;
}

// Finalize profiler
void ProfilerSession::finalize() {
    std::lock_guard<std::mutex> lock(stateMutex_);

    if (!initialized_) {
        return;
    }

    // Deinitialize profiler
    CUpti_Profiler_DeInitialize_Params profilerDeInitializeParams = {
        CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE
    };
    CUPTI_API_CALL(cuptiProfilerDeInitialize(&profilerDeInitializeParams));

    // Only destroy context if we created it
    if (ctx_ && ownsContext_) {
        DRIVER_API_CALL(cuCtxDestroy(ctx_));
    }
    ctx_ = nullptr;
    ownsContext_ = false;

    initialized_ = false;
}

// Private helper methods

void ProfilerSession::initializeProfilerAPI() {
    CUpti_Profiler_Initialize_Params profilerInitializeParams = {
        CUpti_Profiler_Initialize_Params_STRUCT_SIZE
    };
    CUPTI_API_CALL(cuptiProfilerInitialize(&profilerInitializeParams));

    // Check device support
    CUpti_Profiler_DeviceSupported_Params params = {
        CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE
    };
    params.cuDevice = deviceId_;
    params.api = CUPTI_PROFILER_RANGE_PROFILING;
    CUPTI_API_CALL(cuptiProfilerDeviceSupported(&params));

    if (params.isSupported != CUPTI_PROFILER_CONFIGURATION_SUPPORTED) {
        throw std::runtime_error("Device does not support profiling");
    }
}

void ProfilerSession::getChipName() {
    CUpti_Device_GetChipName_Params getChipNameParams = {
        CUpti_Device_GetChipName_Params_STRUCT_SIZE
    };
    getChipNameParams.deviceIndex = deviceId_;
    CUPTI_API_CALL(cuptiDeviceGetChipName(&getChipNameParams));
    chipName_ = std::string(getChipNameParams.pChipName);
}

void ProfilerSession::getCounterAvailability() {
    CUpti_Profiler_GetCounterAvailability_Params getCounterAvailabilityParams = {
        CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE
    };
    getCounterAvailabilityParams.ctx = ctx_;
    CUPTI_API_CALL(cuptiProfilerGetCounterAvailability(&getCounterAvailabilityParams));

    counterAvailabilityImage_.resize(getCounterAvailabilityParams.counterAvailabilityImageSize);
    getCounterAvailabilityParams.pCounterAvailabilityImage = counterAvailabilityImage_.data();
    CUPTI_API_CALL(cuptiProfilerGetCounterAvailability(&getCounterAvailabilityParams));
}

void ProfilerSession::generateConfigImage() {
    bool success = GetConfigImage(
        chipName_,
        metrics_,
        configImage_,
        counterAvailabilityImage_.data()
    );

    if (!success) {
        throw std::runtime_error("Failed to generate config image");
    }
}

void ProfilerSession::getCounterDataPrefix() {
    bool success = GetCounterDataPrefixImage(
        chipName_,
        metrics_,
        counterDataPrefixImage_,
        counterAvailabilityImage_.data()
    );

    if (!success) {
        throw std::runtime_error("Failed to generate counter data prefix image");
    }
}

void ProfilerSession::createCounterDataImage() {
    // Set up counter data image options
    CUpti_Profiler_CounterDataImageOptions counterDataImageOptions;
    counterDataImageOptions.pCounterDataPrefix = counterDataPrefixImage_.data();
    counterDataImageOptions.counterDataPrefixSize = counterDataPrefixImage_.size();
    counterDataImageOptions.maxNumRanges = 100;  // Allow up to 100 kernel launches
    counterDataImageOptions.maxNumRangeTreeNodes = 100;
    counterDataImageOptions.maxRangeNameLength = 64;

    // Calculate size
    CUpti_Profiler_CounterDataImage_CalculateSize_Params calculateSizeParams = {
        CUpti_Profiler_CounterDataImage_CalculateSize_Params_STRUCT_SIZE
    };
    calculateSizeParams.pOptions = &counterDataImageOptions;
    calculateSizeParams.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    CUPTI_API_CALL(cuptiProfilerCounterDataImageCalculateSize(&calculateSizeParams));

    // Initialize counter data image
    CUpti_Profiler_CounterDataImage_Initialize_Params initializeParams = {
        CUpti_Profiler_CounterDataImage_Initialize_Params_STRUCT_SIZE
    };
    initializeParams.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    initializeParams.pOptions = &counterDataImageOptions;
    initializeParams.counterDataImageSize = calculateSizeParams.counterDataImageSize;

    counterDataImage_.resize(calculateSizeParams.counterDataImageSize);
    initializeParams.pCounterDataImage = counterDataImage_.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageInitialize(&initializeParams));

    // Calculate scratch buffer size
    CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params scratchBufferSizeParams = {
        CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params_STRUCT_SIZE
    };
    scratchBufferSizeParams.counterDataImageSize = calculateSizeParams.counterDataImageSize;
    scratchBufferSizeParams.pCounterDataImage = initializeParams.pCounterDataImage;
    CUPTI_API_CALL(cuptiProfilerCounterDataImageCalculateScratchBufferSize(&scratchBufferSizeParams));

    counterDataScratchBuffer_.resize(scratchBufferSizeParams.counterDataScratchBufferSize);

    // Initialize scratch buffer
    CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params initScratchBufferParams = {
        CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params_STRUCT_SIZE
    };
    initScratchBufferParams.counterDataImageSize = calculateSizeParams.counterDataImageSize;
    initScratchBufferParams.pCounterDataImage = initializeParams.pCounterDataImage;
    initScratchBufferParams.counterDataScratchBufferSize = scratchBufferSizeParams.counterDataScratchBufferSize;
    initScratchBufferParams.pCounterDataScratchBuffer = counterDataScratchBuffer_.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageInitializeScratchBuffer(&initScratchBufferParams));
}

void ProfilerSession::beginSession() {
    beginSessionParams_ = { CUpti_Profiler_BeginSession_Params_STRUCT_SIZE };
    beginSessionParams_.ctx = nullptr;  // Use current context
    beginSessionParams_.counterDataImageSize = counterDataImage_.size();
    beginSessionParams_.pCounterDataImage = counterDataImage_.data();
    beginSessionParams_.counterDataScratchBufferSize = counterDataScratchBuffer_.size();
    beginSessionParams_.pCounterDataScratchBuffer = counterDataScratchBuffer_.data();
    beginSessionParams_.range = CUPTI_AutoRange;
    beginSessionParams_.replayMode = CUPTI_KernelReplay;
    beginSessionParams_.maxRangesPerPass = 100;
    beginSessionParams_.maxLaunchesPerPass = 100;

    CUPTI_API_CALL(cuptiProfilerBeginSession(&beginSessionParams_));
}

void ProfilerSession::setConfig() {
    setConfigParams_ = { CUpti_Profiler_SetConfig_Params_STRUCT_SIZE };
    setConfigParams_.pConfig = configImage_.data();
    setConfigParams_.configSize = configImage_.size();
    setConfigParams_.passIndex = 0;

    CUPTI_API_CALL(cuptiProfilerSetConfig(&setConfigParams_));
}

void ProfilerSession::enableProfiling() {
    enableProfilingParams_ = { CUpti_Profiler_EnableProfiling_Params_STRUCT_SIZE };
    CUPTI_API_CALL(cuptiProfilerEnableProfiling(&enableProfilingParams_));
}

void ProfilerSession::disableProfiling() {
    disableProfilingParams_ = { CUpti_Profiler_DisableProfiling_Params_STRUCT_SIZE };
    CUPTI_API_CALL(cuptiProfilerDisableProfiling(&disableProfilingParams_));
}

void ProfilerSession::unsetConfig() {
    unsetConfigParams_ = { CUpti_Profiler_UnsetConfig_Params_STRUCT_SIZE };
    CUPTI_API_CALL(cuptiProfilerUnsetConfig(&unsetConfigParams_));
}

void ProfilerSession::endSession() {
    endSessionParams_ = { CUpti_Profiler_EndSession_Params_STRUCT_SIZE };
    CUPTI_API_CALL(cuptiProfilerEndSession(&endSessionParams_));
}
