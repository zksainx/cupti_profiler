CUDA_INSTALL_PATH ?= /usr/local/cuda
NVCC := $(CUDA_INSTALL_PATH)/bin/nvcc

# Include paths (removed profilerhost_util dependency)
INCLUDES := -I$(CUDA_INSTALL_PATH)/include \
            -I$(CUDA_INSTALL_PATH)/extras/CUPTI/include \
            -Isrc

# Library paths (removed profilerhost_util dependency)
LIBS := -L$(CUDA_INSTALL_PATH)/lib64 \
        -L$(CUDA_INSTALL_PATH)/extras/CUPTI/lib64 \
        -lcuda -lcupti -lnvperf_host -lnvperf_target

# Pybind11 includes
PYBIND11_INCLUDES := $(shell python3 -m pybind11 --includes)

# Python extension suffix
PYTHON_EXT_SUFFIX := $(shell python3-config --extension-suffix)

# Target architectures (sm_80 and above)
SMS := 80 86 89 90
GENCODE_FLAGS := $(foreach sm,$(SMS),-gencode arch=compute_$(sm),code=sm_$(sm))

# Compiler flags
CXXFLAGS := -std=c++14 -fPIC -O2

.PHONY: all clean

all: autorange_profiling$(PYTHON_EXT_SUFFIX)

# Build the Python module (no external dependencies)
autorange_profiling$(PYTHON_EXT_SUFFIX): src/profiler_core.cpp src/profiler_binding.cpp
	@echo "Building autorange_profiling module..."
	$(NVCC) -shared -o $@ \
		src/profiler_core.cpp \
		src/profiler_binding.cpp \
		$(INCLUDES) $(PYBIND11_INCLUDES) \
		$(LIBS) \
		-Xcompiler "$(CXXFLAGS)" \
		$(GENCODE_FLAGS)
	@echo "Successfully built $@"

clean:
	rm -f autorange_profiling$(PYTHON_EXT_SUFFIX) autorange_profiling.so
	@echo "Cleaned autorange_profiling module"

test: all
	@echo "Testing autorange_profiling module..."
	python3 -c "import autorange_profiling; print('Module imported successfully'); print('Version:', autorange_profiling.__version__)"

.PHONY: help
help:
	@echo "Makefile for autorange_profiling module"
	@echo ""
	@echo "Targets:"
	@echo "  all                  - Build the autorange_profiling Python module (default)"
	@echo "  clean                - Remove built files"
	@echo "  test                 - Build and test import of the module"
	@echo "  help                 - Show this help message"
	@echo ""
	@echo "Variables:"
	@echo "  CUDA_INSTALL_PATH    - Path to CUDA installation (default: /usr/local/cuda)"
