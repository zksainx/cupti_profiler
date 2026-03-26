# CUPTI Profiler for PyTorch

A high-performance GPU profiling toolkit built on NVIDIA CUPTI (CUDA Profiling Tools Interface), designed for deep learning models (especially PyTorch) and CUDA kernel optimization.

This project contains three core modules with Python bindings (pybind11) for easy integration into existing Python/PyTorch workflows.

## Core Modules

### 1. AutoRange Profiling (`autorange_profiling`)
**Purpose**: Collect kernel-level hardware performance metrics.
- **Features**: Automatically detect CUDA kernel execution ranges and collect specified CUPTI metrics (e.g., `smsp__cycles_elapsed.avg`, `dram__bytes.sum`).
- **Use Cases**: Analyze kernel compute intensity, memory bandwidth utilization, cache hit rates, etc.

### 2. PC Sampling (`pc_sampling`)
**Purpose**: Instruction-level hotspot analysis.
- **Features**: Sample GPU program counter (PC) at fixed frequency, track instruction execution frequency and warp stall reasons.
- **Use Cases**: Pinpoint code bottlenecks within kernels, analyze whether stalls are due to compute latency, memory dependencies, or other causes.

### 3. Activity Trace (`activity_trace`)
**Purpose**: Measure CUDA kernel execution time.
- **Features**: Asynchronously record all CUDA kernel execution times using CUPTI Activity API, with partial name matching and statistical analysis.
- **Use Cases**: Quickly measure average execution time of specific kernels, similar to PyTorch's `torch.profiler` but more lightweight with lower overhead.

---

## Requirements

- **OS**: Linux
- **CUDA Toolkit**: 12.x or 13.0+
- **GPU Compute Capability**: 8.0+ (Ampere, Ada, Hopper)
- **Python**: 3.7+
- **Dependencies**: `pybind11`

## Installation

All three modules support `pip install` and can be imported from anywhere after installation.

### Install all modules

```bash
cd cupti_profiler
./init_all.sh
```

### Install individual modules

```bash
cd activity_trace
./init.sh
```

```bash
cd autorange_profiling
./init.sh
```

```bash
cd pc_sampling
./init.sh
```

### Custom CUDA path

If your CUDA installation is not at `/usr/local/cuda`:

```bash
export CUDA_INSTALL_PATH=/path/to/your/cuda
./init_all.sh
```

### Uninstall

```bash
pip uninstall activity_trace autorange_profiling pc_sampling
```

---

## Usage Guide & API Reference

### 1. AutoRange Profiling

#### API Parameters

**`ProfilerSession(metrics, device_id=0)`**

*   **`metrics`** (list[str], **required**): List of CUPTI metric names to collect.
    *   Example: `['smsp__cycles_elapsed.avg', 'dram__bytes.sum']`
    *   Refer to [NVIDIA Nsight Compute Metrics Guide](https://docs.nvidia.com/nsight-compute/NsightComputeMetricsGuide/index.html) for metric names.
*   **`device_id`** (int, optional): CUDA device ID for profiling.
    *   Default: `0`

#### Usage Example

```python
import torch
import autorange_profiling as arp

# 1. Initialize Profiler
# metrics: required, specify hardware metrics to collect
profiler = arp.ProfilerSession(
    metrics=[
        'smsp__cycles_elapsed.avg',
        'dram__bytes.sum',
        'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'
    ],
    device_id=0  # optional: specify GPU
)

profiler.initialize()

# 2. Start Profiling
profiler.start()

# --- Run your CUDA code / PyTorch model ---
# Warmup should typically be done before start()
output = model(input_data)
torch.cuda.synchronize()
# ---------------------------------------

# 3. Stop Profiling and get results
profiler.stop()
results = profiler.get_results()

# 4. Print results
for kernel_name, metrics in results.items():
    print(f"Kernel: {kernel_name}")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value}")

profiler.finalize()
```

### 2. PC Sampling

#### API Parameters

**`PCSamplingSession(device_id=0, sampling_period=-1)`**

*   **`device_id`** (int, optional): CUDA device ID for sampling.
    *   Default: `0`
*   **`sampling_period`** (int, optional): PC sampling period (5-31), or -1 for default.
    *   Sampling period = 2^sampling_period clock cycles
    *   Lower value = higher sampling frequency, higher overhead
    *   Higher value = lower sampling frequency, lower overhead
    *   Default: `-1` (use CUPTI default)

**`get_hotspots(top_n=10)`**

*   **`top_n`** (int, optional): Get top N instruction hotspots by sample count.
    *   Default: `10`

#### Usage Example

```python
import torch
import pc_sampling as pcs

# 1. Initialize Sampler
sampler = pcs.PCSamplingSession(device_id=0)

sampler.initialize()

# 2. Start sampling
sampler.start()

# --- Run your CUDA code / PyTorch model ---
output = model(input_data)
torch.cuda.synchronize()
# ---------------------------------------

# 3. Stop sampling
sampler.stop()

# 4. Get analysis results
# Get top 20 hotspot instructions
hotspots = sampler.get_hotspots(top_n=20)
for hotspot in hotspots:
    print(f"PC: {hotspot['pc_offset']}, Function: {hotspot['function_name']}")
    print(f"  Total Samples: {hotspot['total_samples']}")
    print(f"  Stall Reasons: {hotspot['stall_reasons']}")

# Get overall statistics
stats = sampler.get_statistics()
print(f"Total Samples: {stats['total_samples']}")
```

### 3. Activity Trace

#### API Parameters

**`ActivityTracer()`**

*   No parameters. **Note**: Only one `ActivityTracer` instance can be active at a time.

**`get_average_duration(kernel_pattern, count=-1)`**

*   **`kernel_pattern`** (str, **required**): Kernel name pattern to match (substring matching).
    *   Example: `"gemm"` matches `"ampere_sgemm_128x64_nn"`
*   **`count`** (int, optional): Use last N matching kernels for average calculation.
    *   Default: `-1` (use all matching kernels)
    *   If `count > 0`, only use the last `count` occurrences

**Returns**: Average execution time in microseconds (us)

#### Usage Example

```python
import torch
import activity_trace

# 1. Create Tracer
tracer = activity_trace.ActivityTracer()

# 2. Start tracing
tracer.start()

# --- Run your CUDA code / PyTorch model ---
# Recommend warmup before start() to avoid JIT overhead
a = torch.randn(2048, 2048, device='cuda')
b = torch.randn(2048, 2048, device='cuda')

for i in range(30):
    c = torch.mm(a, b)

torch.cuda.synchronize()
# ---------------------------------------

# 3. Stop tracing
tracer.stop()

# 4. Get average time for matching kernels
# Method 1: Get average of all matching kernels
avg_us_all = tracer.get_average_duration("gemm")
print(f"Average duration (all): {avg_us_all:.2f} us")

# Method 2: Use only last 10 occurrences
avg_us_10 = tracer.get_average_duration("gemm", count=10)
print(f"Average duration (last 10): {avg_us_10:.2f} us")

# 5. View all captured kernel records
records = tracer.get_kernel_records()
for r in records[:5]:  # Print first 5
    print(f"{r.name}: {r.duration_us():.2f} us")

# 6. Clear records (optional)
tracer.clear()
```

#### bench_kineto-like Usage

```python
def bench_like_kineto(fn, kernel_pattern, num_tests=30, warmup=5):
    """Benchmark function similar to PyTorch's bench_kineto"""
    tracer = activity_trace.ActivityTracer()

    # Warmup (outside tracing)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # Start tracing
    tracer.start()

    # Execute tests
    for _ in range(num_tests):
        fn()
    torch.cuda.synchronize()

    # Stop and get results
    tracer.stop()
    avg_us = tracer.get_average_duration(kernel_pattern, count=num_tests)

    return avg_us

# Usage example
a = torch.randn(2048, 2048, device='cuda')
b = torch.randn(2048, 2048, device='cuda')

def matmul_fn():
    return torch.mm(a, b)

avg_us = bench_like_kineto(matmul_fn, "gemm", num_tests=30, warmup=5)
print(f"Average kernel duration: {avg_us:.2f} us")
```

#### Autotune Scenario: High-Frequency Reuse Pattern

For autotune scenarios that test thousands of configurations per shape, reuse the same `ActivityTracer` instance to reduce overhead:

```python
import activity_trace
import torch

# Create once, reuse multiple times (avoid repeated construction/destruction overhead)
tracer = activity_trace.ActivityTracer()

# Assume 1000+ configurations to test
configs = generate_tile_configs()  # (tile_size, num_stages, num_warps, ...)
results = {}

for config in configs:
    # start() automatically clears previous records
    tracer.start()

    # Run kernel with current configuration
    output = run_kernel_with_config(
        input_data,
        tile_m=config.tile_m,
        tile_n=config.tile_n,
        num_stages=config.num_stages,
        num_warps=config.num_warps
    )
    torch.cuda.synchronize()

    tracer.stop()

    # Get average time for this config (using last 30 occurrences)
    try:
        avg_us = tracer.get_average_duration("my_kernel", count=30)
        results[config] = avg_us
    except RuntimeError:
        # If kernel doesn't match, record failure
        results[config] = float('inf')

# Destroy after all tests complete
del tracer

# Find fastest configuration
best_config = min(results, key=results.get)
print(f"Best config: {best_config}, time: {results[best_config]:.2f} us")
```

**Performance optimization tips**:
- **Reuse instances**: Avoid `ActivityTracer()` → `del` every time; CUPTI callbacks are registered once during construction
- **Buffer size**: Optimized to 1 MB, can store 2500+ kernel records, suitable for high-frequency testing
- **Auto-clear**: Each `start()` automatically clears previous records, no need for manual `clear()`


## Directory Structure

```
cupti_profiler/
├── init_all.sh                # Install all modules
├── README.md                  # This document
├── autorange_profiling/       # AutoRange Profiling module
│   ├── setup.py               # Package build script
│   ├── pyproject.toml         # Package metadata
│   ├── MANIFEST.in            # Package file manifest
│   ├── init.sh                # Installation script
│   ├── Makefile               # Manual compilation script
│   ├── src/                   # C++ core implementation
│   └── test_profiler.py       # Test script
├── pc_sampling/               # PC Sampling module
│   ├── setup.py               # Package build script
│   ├── pyproject.toml         # Package metadata
│   ├── MANIFEST.in            # Package file manifest
│   ├── init.sh                # Installation script
│   ├── Makefile               # Manual compilation script
│   ├── src/                   # C++ core implementation
│   └── test_sampler.py        # Test script
├── activity_trace/            # Activity Trace module
│   ├── setup.py               # Package build script
│   ├── pyproject.toml         # Package metadata
│   ├── MANIFEST.in            # Package file manifest
│   ├── init.sh                # Installation script
│   ├── Makefile               # Manual compilation script
│   ├── src/                   # C++ core implementation
│   └── test_activity_trace.py # Test script
└── README.md                  # This document
```

## Internal Configuration & Limitations

Current version has some hardcoded parameters in the C++ core layer that are not exposed in the Python API. Understanding these limitations helps plan profiling strategies.

#### AutoRange Profiling
*   **Max Ranges Per Pass**: `100`
    *   Maximum 100 ranges (kernels) collected per pass. If your model executes more than 100 kernels, subsequent kernels may not be profiled.
*   **Max Launches Per Pass**: `100`
    *   Maximum 100 kernel launches supported per pass.
*   **Replay Mode**: `CUPTI_KernelReplay`
    *   Forces kernel replay mode. Each kernel is executed multiple times to collect all requested metrics. Ensure your kernels are deterministic and have no side effects, otherwise replay may produce incorrect results.

#### PC Sampling
*   **Sampling Period**: Configurable (5-31)
    *   Configured via `sampling_period` parameter in constructor, default -1 uses CUPTI default sampling frequency.
    *   Sampling period = 2^sampling_period clock cycles.
*   **Max PCs to Collect**: `1000`
    *   Buffer stores maximum 1000 unique PC (Program Counter) addresses. If kernel is very large with scattered hotspots, some PC data may be lost.

#### Activity Trace
*   **Buffer Size**: `1 MB` (optimized)
    *   Can store ~2500+ kernel records (~400 bytes each). Suitable for autotune and high-frequency testing scenarios.
    *   If kernel execution frequency is extremely high causing buffer overflow, warning "Dropped N activity records" will appear.
*   **Activity Type**: `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`
    *   Only tracks kernel execution activity, not memory copies, API calls, or other activities.
*   **Thread Safety**: Single instance limitation
    *   Only one `ActivityTracer` instance can be active at a time (due to static callbacks).
    *   **Recommended practice**: Create one instance and reuse multiple times (`start()` → `stop()` loop) rather than frequent creation/destruction.
*   **Callback Registration**: One-time registration
    *   CUPTI callbacks registered once in constructor, automatically cleaned up in destructor, avoiding repeated registration overhead in `start()`/`stop()` loops.
*   **Kernel Name Matching**: Substring matching
    *   Uses `std::string::find()` for substring matching, no regex support. Recommend using short keywords (e.g., "gemm", "sgemm", "ampere") to match target kernels.

## CUDA Version Compatibility

This project supports both CUDA 12.x and CUDA 13.0+. The code automatically detects the CUDA version at compile time and uses the appropriate API:

- **CUDA 12.x**: Uses the legacy 3-parameter `cuCtxCreate` API
- **CUDA 13.0+**: Uses the new 4-parameter `cuCtxCreate_v4` API with `CUctxCreateParams`

No manual configuration is needed - the build system handles version detection automatically.

## Common Issues

1.  **`ImportError: No module named ...`**:
    - Ensure you've successfully run `./init.sh` or `./init_all.sh` to install modules.
    - Check installation status: `pip list | grep -E "activity_trace|autorange_profiling|pc_sampling"`
    - If installation failed, try manual installation: `cd <module_dir> && pip install -e . --no-build-isolation`

2.  **`CUPTI_ERROR_NOT_INITIALIZED` or permission errors**:
    - Some CUPTI features require root privileges or specific system configuration.
    - Try running with `sudo`, or consult NVIDIA documentation on "CUPTI Permissions".
    - Ensure no other profilers (e.g., Nsight Systems/Compute) are running simultaneously.

3.  **Compilation error `undefined symbol: NVPW_RawMetricsConfig_AddMetrics`**:
    - This is caused by missing link libraries in autorange_profiling module.
    - Ensure using latest setup.py (includes `-lnvperf_host -lnvperf_target`).
    - Reinstall: `cd autorange_profiling && ./init.sh`

4.  **CUDA 13.0 compilation errors**:
    - Ensure you're using the latest version of the code with CUDA 13.0 compatibility fixes.
    - The `cuCtxCreate` API changed in CUDA 13.0 - the code now handles both versions automatically.
