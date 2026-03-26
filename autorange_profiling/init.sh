#!/bin/bash
# init.sh - Build and install autorange_profiling package

set -e  # Exit on error

echo "=========================================="
echo "Autorange Profiling Package Installation"
echo "=========================================="
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if CUDA is available
if [ -z "$CUDA_INSTALL_PATH" ]; then
    CUDA_INSTALL_PATH="/usr/local/cuda"
    echo "CUDA_INSTALL_PATH not set, using default: $CUDA_INSTALL_PATH"
fi

if [ ! -d "$CUDA_INSTALL_PATH" ]; then
    echo "ERROR: CUDA not found at $CUDA_INSTALL_PATH"
    echo "Please set CUDA_INSTALL_PATH environment variable to your CUDA installation path"
    exit 1
fi

echo "Using CUDA from: $CUDA_INSTALL_PATH"
echo ""

# Check if pybind11 is installed
echo "Checking dependencies..."
if ! python3 -c "import pybind11" 2>/dev/null; then
    echo "pybind11 not found. Installing..."
    pip install pybind11
else
    echo "pybind11 is already installed"
fi
echo ""

# Clean previous builds
echo "Cleaning previous builds..."
make clean 2>/dev/null || true
rm -rf build/ dist/ *.egg-info
echo ""

# Option 1: Development install (editable)
# This allows you to modify the code without reinstalling
# Using --no-build-isolation to use packages from your current environment
echo "Installing in development mode (editable)..."
pip install -e . --no-build-isolation

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "You can now import autorange_profiling from anywhere:"
echo "  python3 -c 'import autorange_profiling; print(\"autorange_profiling loaded successfully\")'"
echo ""
echo "To uninstall:"
echo "  pip uninstall autorange_profiling"
echo ""
echo "To reinstall after making changes:"
echo "  ./init.sh"
echo ""
