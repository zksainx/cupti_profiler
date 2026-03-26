#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "activity_trace_core.h"

namespace py = pybind11;

PYBIND11_MODULE(activity_trace, m) {
    m.doc() = "CUPTI Activity Trace module for kernel timing collection";

    // Expose KernelRecord struct
    py::class_<KernelRecord>(m, "KernelRecord")
        .def_readonly("name", &KernelRecord::name,
            "Kernel name")
        .def_readonly("duration_ns", &KernelRecord::duration_ns,
            "Kernel duration in nanoseconds")
        .def("duration_us", [](const KernelRecord& self) {
            return static_cast<double>(self.duration_ns) / 1000.0;
        }, "Get kernel duration in microseconds");

    // Expose ActivityTracer class
    py::class_<ActivityTracer>(m, "ActivityTracer")
        .def(py::init<>(),
            R"pbdoc(
                Create a new ActivityTracer.

                Note: Only one ActivityTracer can be active at a time.

                Example:
                    tracer = activity_trace.ActivityTracer()
                    tracer.start()
                    # ... run CUDA kernels ...
                    tracer.stop()
                    avg_us = tracer.get_average_duration("kernel_name", count=10)
            )pbdoc")

        .def("start", [](ActivityTracer& self) {
            try {
                self.start();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to start tracing: ") + e.what());
            }
        },
        R"pbdoc(
            Start activity tracing.

            After calling this, all CUDA kernel executions will be recorded.
            Call stop() when done to retrieve results.

            Raises:
                RuntimeError: If tracing is already active or fails to start
        )pbdoc")

        .def("stop", [](ActivityTracer& self) {
            try {
                self.stop();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to stop tracing: ") + e.what());
            }
        },
        R"pbdoc(
            Stop activity tracing.

            This flushes all pending records and makes them available for retrieval.

            Raises:
                RuntimeError: If tracing is not active or fails to stop
        )pbdoc")

        .def("get_average_duration", [](ActivityTracer& self, const std::string& kernel_pattern, int count) {
            try {
                return self.getAverageDuration(kernel_pattern, count);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get average duration: ") + e.what());
            }
        },
        py::arg("kernel_pattern"),
        py::arg("count") = -1,
        R"pbdoc(
            Get average duration (in microseconds) for kernels matching the pattern.

            Args:
                kernel_pattern: Partial kernel name to match (uses substring search)
                count: Number of kernel invocations to average (-1 for all matches)
                       If count > 0, uses the last 'count' matching kernels

            Returns:
                float: Average duration in microseconds (us)

            Raises:
                RuntimeError: If no matching kernels found

            Example:
                # Get average of last 10 invocations of kernel containing "gemm"
                avg_us = tracer.get_average_duration("gemm", count=10)
        )pbdoc")

        .def("get_kernel_records", [](ActivityTracer& self) {
            try {
                return self.getKernelRecords();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to get kernel records: ") + e.what());
            }
        },
        R"pbdoc(
            Get all captured kernel records.

            Returns:
                list[KernelRecord]: List of all captured kernel records

            Example:
                records = tracer.get_kernel_records()
                for r in records:
                    print(f"{r.name}: {r.duration_us():.2f} us")
        )pbdoc")

        .def("clear", [](ActivityTracer& self) {
            try {
                self.clear();
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("Failed to clear records: ") + e.what());
            }
        },
        R"pbdoc(
            Clear all captured kernel records.
        )pbdoc");

    // Version info
    m.attr("__version__") = "1.0.0";
}
