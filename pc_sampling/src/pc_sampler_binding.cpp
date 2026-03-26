#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "pc_sampler_core.h"

namespace py = pybind11;

PYBIND11_MODULE(pc_sampling, m) {
    m.doc() = "CUPTI PC Sampling module for instruction-level hotspot and stall analysis";

    // PCSamplingSession class
    py::class_<PCSamplingSession>(m, "PCSamplingSession")
        .def(py::init<int, int>(),
             py::arg("device_id") = 0,
             py::arg("sampling_period") = -1,
             R"pbdoc(
                Create a new PC sampling session.

                Args:
                    device_id: CUDA device ID to profile (default: 0)
                    sampling_period: PC sampling period (5-31), or -1 for default.
                        Sampling period = 2^sampling_period cycles.
                        Lower values = higher sampling frequency, more overhead.
                        Higher values = lower sampling frequency, less overhead.
                        (default: -1, use CUPTI default based on SM count)

                Example:
                    # Use default sampling period
                    sampler = pc_sampling.PCSamplingSession(device_id=0)

                    # Custom sampling period (1024 cycles = 2^10)
                    sampler = pc_sampling.PCSamplingSession(
                        device_id=0,
                        sampling_period=10
                    )

                Note:
                    Requires compute capability 8.0 or higher (Ampere+)
             )pbdoc")

        .def("initialize", [](PCSamplingSession& self) {
            try {
                self.initialize();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to initialize sampler: ") + e.what());
            }
        },
        R"pbdoc(
            Initialize the PC sampling session.

            This must be called before start(). It initializes CUDA and configures
            the sampling infrastructure.

            Raises:
                RuntimeError: If initialization fails or device doesn't support PC sampling
        )pbdoc")

        .def("start", [](PCSamplingSession& self) {
            try {
                self.start();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to start sampling: ") + e.what());
            }
        },
        R"pbdoc(
            Start PC sampling.

            After calling this, all CUDA kernel executions will be sampled until stop() is called.
            Samples include program counter (PC) offsets, function names, and stall reasons.

            Raises:
                RuntimeError: If sampling cannot be started
        )pbdoc")

        .def("stop", [](PCSamplingSession& self) {
            try {
                self.stop();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to stop sampling: ") + e.what());
            }
        },
        R"pbdoc(
            Stop PC sampling.

            This ends sampling and collects all sampled data. After this, you can call
            get_stall_distribution() and get_hotspots() to analyze the results.

            Raises:
                RuntimeError: If stopping sampling fails
        )pbdoc")

        .def("get_stall_distribution", [](PCSamplingSession& self) {
            try {
                return self.getStallDistribution();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get stall distribution: ") + e.what());
            }
        },
        R"pbdoc(
            Get the distribution of stall reasons.

            Returns:
                dict: Dictionary mapping stall reason names to sample counts:
                    {
                        'smsp__pcsamp_warps_issue_stalled_barrier': 12345,
                        'smsp__pcsamp_warps_issue_stalled_membar': 5678,
                        'smsp__pcsamp_warps_issue_stalled_long_scoreboard': 3456,
                        ...
                    }

            Raises:
                RuntimeError: If retrieving distribution fails
        )pbdoc")

        .def("get_hotspots", [](PCSamplingSession& self, int topN) {
            try {
                return self.getHotspots(topN);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get hotspots: ") + e.what());
            }
        },
        py::arg("top_n") = 10,
        R"pbdoc(
            Get the top N instruction hotspots by sample count.

            Args:
                top_n: Number of top hotspots to return (default: 10)

            Returns:
                list: List of dictionaries, each containing:
                    [
                        {
                            'pc_offset': 1234,               # Program counter offset
                            'function_name': 'kernel_name',  # Kernel function name
                            'correlation_id': 42,            # Correlation ID
                            'total_samples': 5000,           # Total samples at this PC
                            'stall_reasons': {               # Stall reason breakdown
                                'smsp__pcsamp_warps_issue_stalled_barrier': 3000,
                                'smsp__pcsamp_warps_issue_stalled_membar': 2000
                            }
                        },
                        ...
                    ]

            Raises:
                RuntimeError: If retrieving hotspots fails
        )pbdoc")

        .def("get_statistics", [](PCSamplingSession& self) {
            try {
                return self.getStatistics();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get statistics: ") + e.what());
            }
        },
        R"pbdoc(
            Get overall sampling statistics.

            Returns:
                dict: Statistics dictionary:
                    {
                        'total_samples': 100000,      # Total samples collected
                        'dropped_samples': 123,       # Samples that were dropped
                        'collected_pc_samples': 4567  # Unique PC locations sampled
                    }

            Raises:
                RuntimeError: If retrieving statistics fails
        )pbdoc")

        .def("finalize", [](PCSamplingSession& self) {
            try {
                self.finalize();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to finalize sampler: ") + e.what());
            }
        },
        R"pbdoc(
            Finalize and cleanup the sampling session.

            This is automatically called in the destructor, but can be called manually
            to cleanup resources earlier.
        )pbdoc");

    // Version info
    m.attr("__version__") = "1.0.0";
}
