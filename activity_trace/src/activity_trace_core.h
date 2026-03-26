#ifndef ACTIVITY_TRACE_CORE_H
#define ACTIVITY_TRACE_CORE_H

#include <cuda.h>
#include <cupti.h>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>

struct KernelRecord {
    std::string name;
    uint64_t duration_ns;  // Duration in nanoseconds
};

class ActivityTracer {
public:
    ActivityTracer();
    ~ActivityTracer();

    // Start activity tracing
    void start();

    // Stop activity tracing
    void stop();

    // Get average duration (in microseconds) for kernels matching the pattern
    // kernel_pattern: partial name match (uses std::string::find)
    // count: number of kernel invocations to average (-1 for all matches)
    double getAverageDuration(const std::string& kernel_pattern, int count = -1);

    // Get all captured kernel records
    std::vector<KernelRecord> getKernelRecords();

    // Clear all captured records
    void clear();

private:
    // CUPTI callbacks (must be static for C callback interface)
    static void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords);
    static void CUPTIAPI bufferCompleted(CUcontext ctx, uint32_t streamId,
                                         uint8_t* buffer, size_t size, size_t validSize);

    // Process a single activity record
    static void processActivity(CUpti_Activity* record);

    // Instance pointer for static callbacks to access instance data
    static ActivityTracer* instance_;
    static std::mutex instanceMutex_;

    // State
    std::atomic<bool> isActive_;
    std::vector<KernelRecord> kernelRecords_;
    std::mutex recordsMutex_;
};

#endif // ACTIVITY_TRACE_CORE_H
