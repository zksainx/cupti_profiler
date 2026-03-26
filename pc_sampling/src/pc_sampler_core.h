#ifndef PC_SAMPLER_CORE_H
#define PC_SAMPLER_CORE_H

#include <cuda.h>
#include <cupti_pcsampling.h>
#include <cupti_profiler_target.h>

#include <vector>
#include <string>
#include <mutex>
#include <map>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Structure to hold PC sampling data for a single PC
struct PCSample {
    uint64_t pcOffset;
    std::string functionName;
    uint32_t correlationId;
    std::map<std::string, uint64_t> stallReasonSamples;  // stallReason -> sample count
};

// Structure for aggregated stall statistics
struct StallStatistics {
    std::map<std::string, uint64_t> stallReasonCounts;
    uint64_t totalSamples;
    uint64_t droppedSamples;
};

class PCSamplingSession {
private:
    int deviceId_;
    int samplingPeriod_;  // -1 = use default, 5-31 = custom sampling period

    CUcontext ctx_;
    CUdevice device_;
    bool ownsContext_;

    // Stall reasons info
    size_t numStallReasons_;
    std::vector<uint32_t> stallReasonIndex_;
    std::vector<std::string> stallReasons_;

    // PC Sampling data buffer
    static constexpr size_t NUM_PC_COLLECT = 1000;  // Max PCs to collect
    CUpti_PCSamplingData pcSamplingData_;
    bool pcSamplingDataAllocated_;

    // Collected samples
    std::vector<PCSample> samples_;
    StallStatistics statistics_;
    std::mutex dataMutex_;

    // State management
    bool initialized_;
    bool samplingActive_;
    bool pcSamplingEnabled_;

public:
    PCSamplingSession(int deviceId = 0, int samplingPeriod = -1);
    ~PCSamplingSession();

    // Main API
    void initialize();
    void start();
    void stop();
    py::dict getStallDistribution();
    py::list getHotspots(int topN = 10);
    py::dict getStatistics();
    void finalize();

private:
    // Helper methods
    void initializeDevice();
    void enablePCSampling();
    void disablePCSampling();
    void getStallReasonsInfo();
    void allocatePCSamplingData();
    void freePCSamplingData();
    void configurePCSampling();

    // Processing
    void processPCSamplingData();

    // Utility functions
    const char* getStallReasonName(uint32_t stallReasonIndex);
};

#endif // PC_SAMPLER_CORE_H
