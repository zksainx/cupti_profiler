CUDA_INSTALL_PATH ?= /usr/local/cuda
NVCC := $(CUDA_INSTALL_PATH)/bin/nvcc

# Include paths
INCLUDES := -I$(CUDA_INSTALL_PATH)/include \
            -I$(CUDA_INSTALL_PATH)/extras/CUPTI/include \
            -Isrc

# Library paths (only need CUPTI, not nvperf)
LIBS := -L$(CUDA_INSTALL_PATH)/lib64 \
        -L$(CUDA_INSTALL_PATH)/extras/CUPTI/lib64 \
        -lcuda -lcupti

# Pybind11 includes
PYBIND11_INCLUDES := $(shell python3 -m pybind11 --includes)

# Python extension suffix
PYTHON_EXT_SUFFIX := $(shell python3-config --extension-suffix)

# Compiler flags
CXXFLAGS := -std=c++14 -fPIC -O2

.PHONY: all clean test help

all: activity_trace$(PYTHON_EXT_SUFFIX)

# Build the Python module
activity_trace$(PYTHON_EXT_SUFFIX): src/activity_trace_core.cpp src/activity_trace_binding.cpp
	@echo "Building activity_trace module..."
	$(NVCC) -shared -o $@ \
		src/activity_trace_core.cpp \
		src/activity_trace_binding.cpp \
		$(INCLUDES) $(PYBIND11_INCLUDES) \
		$(LIBS) \
		-Xcompiler "$(CXXFLAGS)"
	@echo "Successfully built $@"

clean:
	rm -f activity_trace$(PYTHON_EXT_SUFFIX) activity_trace.so
	@echo "Cleaned activity_trace module"

test: all
	@echo "Testing activity_trace module..."
	python3 -c "import activity_trace; print('Module imported successfully'); print('Version:', activity_trace.__version__)"

help:
	@echo "Makefile for activity_trace module"
	@echo ""
	@echo "Targets:"
	@echo "  all                  - Build the activity_trace Python module (default)"
	@echo "  clean                - Remove built files"
	@echo "  test                 - Build and test import of the module"
	@echo "  help                 - Show this help message"
	@echo ""
	@echo "Variables:"
	@echo "  CUDA_INSTALL_PATH    - Path to CUDA installation (default: /usr/local/cuda)"
