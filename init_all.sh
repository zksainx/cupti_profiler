#!/bin/bash
# init_all.sh - Install all CUPTI profiler packages

set -e  # Exit on error

echo "=========================================="
echo "CUPTI Profiler - Install All Packages"
echo "=========================================="
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# List of modules to install
MODULES=("activity_trace" "autorange_profiling" "pc_sampling")

# Install each module
for module in "${MODULES[@]}"; do
    echo ""
    echo "=========================================="
    echo "Installing: $module"
    echo "=========================================="

    if [ ! -d "$module" ]; then
        echo "ERROR: Module directory '$module' not found"
        exit 1
    fi

    if [ ! -f "$module/init.sh" ]; then
        echo "ERROR: init.sh not found in '$module' directory"
        exit 1
    fi

    # Enter module directory and run init.sh
    cd "$module"
    ./init.sh
    cd "$SCRIPT_DIR"

    echo ""
    echo "✓ $module installed successfully"
done

echo ""
echo "=========================================="
echo "All Packages Installed Successfully!"
echo "=========================================="
echo ""
echo "Installed packages:"
echo "  - activity_trace"
echo "  - autorange_profiling"
echo "  - pc_sampling"
echo ""
echo "You can now import these packages from anywhere:"
echo "  python3 -c 'import activity_trace'"
echo "  python3 -c 'import autorange_profiling'"
echo "  python3 -c 'import pc_sampling'"
echo ""
echo "To uninstall all packages:"
echo "  pip uninstall activity_trace autorange_profiling pc_sampling"
echo ""
