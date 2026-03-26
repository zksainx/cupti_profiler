#include "activity_trace_core.h"
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <unordered_map>

// Buffer size for activity records (1 MB for autotune scenarios)
// Can store ~2500+ kernel records (each ~400 bytes)
#define BUF_SIZE (1024 * 1024)
#define ALIGN_SIZE (8)
#define ALIGN_BUFFER(buffer, align) \
    (((uintptr_t)(buffer) & ((align)-1)) ? ((buffer) + (align) - ((uintptr_t)(buffer) & ((align)-1))) : (buffer))

// Error checking macro
#define CUPTI_CALL(call)                                                \
do {                                                                    \
    CUptiResult _status = call;                                         \
    if (_status != CUPTI_SUCCESS) {                                     \
        const char *errstr;                                             \
        cuptiGetResultString(_status, &errstr);                         \
        throw std::runtime_error(                                       \
            std::string("CUPTI Error: ") + #call + " - " + errstr);    \
    }                                                                   \
} while (0)

// Global map to track buffer allocations: aligned_ptr -> raw_ptr
static std::unordered_map<uint8_t*, uint8_t*> g_bufferMap;
static std::mutex g_bufferMapMutex;

// Static member initialization
ActivityTracer* ActivityTracer::instance_ = nullptr;
std::mutex ActivityTracer::instanceMutex_;

// Constructor
ActivityTracer::ActivityTracer() : isActive_(false) {
    std::lock_guard<std::mutex> lock(instanceMutex_);
    if (instance_ != nullptr) {
        throw std::runtime_error("Only one ActivityTracer instance can be active at a time");
    }
    instance_ = this;

    // Register callbacks once during construction (avoids re-registration in start())
    CUPTI_CALL(cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted));
}

// Destructor
ActivityTracer::~ActivityTracer() {
    try {
        if (isActive_) {
            stop();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error in ActivityTracer destructor: " << e.what() << std::endl;
    }

    std::lock_guard<std::mutex> lock(instanceMutex_);
    instance_ = nullptr;
}

// Start activity tracing
void ActivityTracer::start() {
    if (isActive_) {
        throw std::runtime_error("ActivityTracer is already active");
    }

    // Clear previous records
    {
        std::lock_guard<std::mutex> lock(recordsMutex_);
        kernelRecords_.clear();
    }

    // Enable kernel activity tracing (callbacks already registered in constructor)
    CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));

    isActive_ = true;
}

// Stop activity tracing
void ActivityTracer::stop() {
    if (!isActive_) {
        throw std::runtime_error("ActivityTracer is not active");
    }

    // Disable kernel activity tracing
    CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));

    // Flush all pending activity records
    CUPTI_CALL(cuptiActivityFlushAll(0));

    isActive_ = false;
}

// Get average duration for matching kernels
double ActivityTracer::getAverageDuration(const std::string& kernel_pattern, int count) {
    std::lock_guard<std::mutex> lock(recordsMutex_);

    std::vector<uint64_t> matchedDurations;

    // Find all matching kernels
    for (const auto& record : kernelRecords_) {
        if (record.name.find(kernel_pattern) != std::string::npos) {
            matchedDurations.push_back(record.duration_ns);
        }
    }

    if (matchedDurations.empty()) {
        throw std::runtime_error("No kernels matching pattern '" + kernel_pattern + "' found");
    }

    // Determine how many to average
    size_t numToAverage = matchedDurations.size();
    if (count > 0 && static_cast<size_t>(count) < numToAverage) {
        numToAverage = static_cast<size_t>(count);
    }

    // Take the last 'count' matches (most recent)
    size_t startIdx = matchedDurations.size() - numToAverage;

    // Calculate average
    uint64_t totalNs = 0;
    for (size_t i = startIdx; i < matchedDurations.size(); ++i) {
        totalNs += matchedDurations[i];
    }

    // Convert to microseconds
    double avgUs = static_cast<double>(totalNs) / static_cast<double>(numToAverage) / 1000.0;

    return avgUs;
}

// Get all captured kernel records
std::vector<KernelRecord> ActivityTracer::getKernelRecords() {
    std::lock_guard<std::mutex> lock(recordsMutex_);
    return kernelRecords_;
}

// Clear all captured records
void ActivityTracer::clear() {
    std::lock_guard<std::mutex> lock(recordsMutex_);
    kernelRecords_.clear();
}

// CUPTI callback: request a new buffer
void CUPTIAPI ActivityTracer::bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
    uint8_t* rawBuffer = (uint8_t*)malloc(BUF_SIZE + ALIGN_SIZE);
    if (rawBuffer == nullptr) {
        *buffer = nullptr;
        *size = 0;
        *maxNumRecords = 0;
        return;
    }

    uint8_t* alignedBuffer = ALIGN_BUFFER(rawBuffer, ALIGN_SIZE);

    // Record the mapping: aligned_ptr -> raw_ptr
    {
        std::lock_guard<std::mutex> lock(g_bufferMapMutex);
        g_bufferMap[alignedBuffer] = rawBuffer;
    }

    *size = BUF_SIZE;
    *buffer = alignedBuffer;
    *maxNumRecords = 0;
}

// CUPTI callback: process a completed buffer
void CUPTIAPI ActivityTracer::bufferCompleted(CUcontext ctx, uint32_t streamId,
                                               uint8_t* buffer, size_t size, size_t validSize) {
    CUptiResult status;
    CUpti_Activity* record = nullptr;

    if (validSize > 0) {
        do {
            status = cuptiActivityGetNextRecord(buffer, validSize, &record);
            if (status == CUPTI_SUCCESS) {
                processActivity(record);
            } else if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) {
                break;
            } else {
                const char* errstr;
                cuptiGetResultString(status, &errstr);
                std::cerr << "CUPTI Activity error: " << errstr << std::endl;
                break;
            }
        } while (1);

        // Check for dropped records
        size_t dropped;
        cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped);
        if (dropped != 0) {
            std::cerr << "Warning: Dropped " << dropped << " activity records" << std::endl;
        }
    }

    // Free the buffer using the tracked raw pointer
    {
        std::lock_guard<std::mutex> lock(g_bufferMapMutex);
        auto it = g_bufferMap.find(buffer);
        if (it != g_bufferMap.end()) {
            free(it->second);  // Free the original raw pointer
            g_bufferMap.erase(it);
        }
    }
}

// Process a single activity record
void ActivityTracer::processActivity(CUpti_Activity* record) {
    if (instance_ == nullptr) {
        return;
    }

    switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_KERNEL:
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        {
            CUpti_ActivityKernel4* kernel = (CUpti_ActivityKernel4*)record;

            KernelRecord rec;
            rec.name = kernel->name ? kernel->name : "<unknown>";
            rec.duration_ns = kernel->end - kernel->start;

            {
                std::lock_guard<std::mutex> lock(instance_->recordsMutex_);
                instance_->kernelRecords_.push_back(rec);
            }
            break;
        }
        default:
            // Ignore other activity types
            break;
    }
}
