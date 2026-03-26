CUDA_INSTALL_PATH ?= /usr/local/cuda
NVCC := $(CUDA_INSTALL_PATH)/bin/nvcc

# Include paths
INCLUDES := -I$(CUDA_INSTALL_PATH)/include \
            -I$(CUDA_INSTALL_PATH)/extras/CUPTI/include \
            -Isrc

# Library paths
LIBS := -L$(CUDA_INSTALL_PATH)/lib64 \
        -L$(CUDA_INSTALL_PATH)/extras/CUPTI/lib64 \
        -lcuda -lcupti

# Pybind11 includes
PYBIND11_INCLUDES := $(shell python3 -m pybind11 --includes)

# Python extension suffix
PYTHON_EXT_SUFFIX := $(shell python3-config --extension-suffix)

# Target architectures (sm_80 and above)
SMS := 80 86 89 90
GENCODE_FLAGS := $(foreach sm,$(SMS),-gencode arch=compute_$(sm),code=sm_$(sm))

# Compiler flags
CXXFLAGS := -std=c++14 -fPIC -O2

.PHONY: all clean test

all: pc_sampling$(PYTHON_EXT_SUFFIX)

# Build the Python module
pc_sampling$(PYTHON_EXT_SUFFIX): src/pc_sampler_core.cpp src/pc_sampler_binding.cpp
	@echo "Building pc_sampling module..."
	$(NVCC) -shared -o $@ \
		src/pc_sampler_core.cpp \
		src/pc_sampler_binding.cpp \
		$(INCLUDES) $(PYBIND11_INCLUDES) \
		$(LIBS) \
		-Xcompiler "$(CXXFLAGS)" \
		$(GENCODE_FLAGS)
	@echo "Successfully built $@"

clean:
	rm -f pc_sampling$(PYTHON_EXT_SUFFIX) pc_sampling.so
	@echo "Cleaned pc_sampling module"

test: all
	@echo "Testing pc_sampling module..."
	python3 -c "import pc_sampling; print('Module imported successfully'); print('Version:', pc_sampling.__version__); print('SAMPLING_PERIOD_MIN:', pc_sampling.SAMPLING_PERIOD_MIN); print('SAMPLING_PERIOD_MAX:', pc_sampling.SAMPLING_PERIOD_MAX)"

.PHONY: help
help:
	@echo "Makefile for pc_sampling module"
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build the pc_sampling Python module (default)"
	@echo "  clean   - Remove built files"
	@echo "  test    - Build and test import of the module"
	@echo "  help    - Show this help message"
	@echo ""
	@echo "Variables:"
	@echo "  CUDA_INSTALL_PATH - Path to CUDA installation (default: /usr/local/cuda)"
	@echo ""
	@echo "Requirements:"
	@echo "  - CUDA Toolkit 11.0+"
	@echo "  - GPU with compute capability 5.2 or 6.0-9.0"
	@echo "  - Python 3.6+"
	@echo "  - pybind11 (pip install pybind11)"
