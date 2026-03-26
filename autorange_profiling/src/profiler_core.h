#ifndef PROFILER_CORE_H
#define PROFILER_CORE_H

#include <cuda.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>
#include <nvperf_host.h>
#include <nvperf_target.h>
#include <nvperf_cuda_host.h>

#include <vector>
#include <string>
#include <mutex>
#include <map>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Helper structure for metric results
struct MetricNameValue {
    std::string metricName;
    std::vector<double> values;
    std::vector<std::string> rangeNames;
};

class ProfilerSession {
private:
    CUcontext ctx_;
    CUdevice device_;
    bool ownsContext_;  // Whether we created the context or are reusing existing one
    std::string chipName_;
    std::vector<std::string> metrics_;
    int deviceId_;

    // CUPTI state buffers
    std::vector<uint8_t> counterDataImage_;
    std::vector<uint8_t> counterDataScratchBuffer_;
    std::vector<uint8_t> configImage_;
    std::vector<uint8_t> counterAvailabilityImage_;
    std::vector<uint8_t> counterDataPrefixImage_;

    // State management
    bool initialized_ = false;
    bool sessionActive_ = false;
    std::mutex stateMutex_;

    // Profiling state
    CUpti_Profiler_BeginSession_Params beginSessionParams_;
    CUpti_Profiler_SetConfig_Params setConfigParams_;
    CUpti_Profiler_EnableProfiling_Params enableProfilingParams_;
    CUpti_Profiler_DisableProfiling_Params disableProfilingParams_;
    CUpti_Profiler_UnsetConfig_Params unsetConfigParams_;
    CUpti_Profiler_EndSession_Params endSessionParams_;

public:
    ProfilerSession(const std::vector<std::string>& metrics,
                    int deviceId = 0);
    ~ProfilerSession();

    // Main API
    void initialize();
    void start();
    void stop();
    py::dict getResults();
    void finalize();

private:
    // Helper methods
    void initializeProfilerAPI();
    void getChipName();
    void createCounterDataImage();
    void generateConfigImage();
    void getCounterAvailability();
    void getCounterDataPrefix();

    void beginSession();
    void setConfig();
    void enableProfiling();
    void disableProfiling();
    // NOTE: flushCounterData() not needed in KernelReplay mode
    void unsetConfig();
    void endSession();
};

#endif // PROFILER_CORE_H
