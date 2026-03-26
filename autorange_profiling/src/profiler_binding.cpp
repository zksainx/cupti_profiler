#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "profiler_core.h"

namespace py = pybind11;

PYBIND11_MODULE(autorange_profiling, m) {
    m.doc() = "CUPTI AutoRange profiling module for kernel-level metrics collection";

    py::class_<ProfilerSession>(m, "ProfilerSession")
        .def(py::init<const std::vector<std::string>&, int>(),
             py::arg("metrics"),
             py::arg("device_id") = 0,
             R"pbdoc(
                Create a new profiling session.

                Args:
                    metrics: List of metric names to collect (e.g., ['smsp__cycles_elapsed.avg', 'dram__bytes.sum'])
                    device_id: CUDA device ID to profile (default: 0)

                Example:
                    profiler = autorange_profiling.ProfilerSession(
                        metrics=['smsp__cycles_elapsed.avg', 'dram__bytes.sum'],
                        device_id=0
                    )
             )pbdoc")

        .def("initialize", [](ProfilerSession& self) {
            try {
                self.initialize();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to initialize profiler: ") + e.what());
            }
        },
        R"pbdoc(
            Initialize the profiling session.

            This must be called before start(). It initializes CUDA, CUPTI, and prepares
            all internal buffers for profiling.

            Raises:
                RuntimeError: If initialization fails
        )pbdoc")

        .def("start", [](ProfilerSession& self) {
            try {
                self.start();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to start profiling: ") + e.what());
            }
        },
        R"pbdoc(
            Start the profiling session.

            After calling this, all CUDA kernel launches will be profiled until stop() is called.

            Raises:
                RuntimeError: If profiling cannot be started
        )pbdoc")

        .def("stop", [](ProfilerSession& self) {
            try {
                self.stop();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to stop profiling: ") + e.what());
            }
        },
        R"pbdoc(
            Stop the profiling session.

            This ends profiling and flushes all collected data. After this, you can call
            get_results() to retrieve the metrics.

            Raises:
                RuntimeError: If stopping profiling fails
        )pbdoc")

        .def("get_results", [](ProfilerSession& self) {
            try {
                return self.getResults();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get results: ") + e.what());
            }
        },
        R"pbdoc(
            Get the profiling results.

            Returns:
                dict: Dictionary containing profiling metrics with structure:
                    {
                        'metrics': {
                            'metric_name': {
                                'values': [val1, val2, ...],
                                'ranges': ['kernel1', 'kernel2', ...]
                            },
                            ...
                        }
                    }

            Raises:
                RuntimeError: If retrieving results fails
        )pbdoc")

        .def("finalize", [](ProfilerSession& self) {
            try {
                self.finalize();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to finalize profiler: ") + e.what());
            }
        },
        R"pbdoc(
            Finalize and cleanup the profiling session.

            This is automatically called in the destructor, but can be called manually
            to cleanup resources earlier.
        )pbdoc");

    // Version info
    m.attr("__version__") = "1.0.0";
}
