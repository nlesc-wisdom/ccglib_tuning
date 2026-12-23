#!/bin/bash
# Build the Power Measurement Toolkit (PMT) with Python support, for the
# `pmt` observer of Kernel Tuner.
#
# PMT is not on PyPI (the package `pmt` there is a different project) and it
# has no Python packaging, so uv cannot install it. This script builds a fixed
# version of PMT into .pmt/ in this repository.
#
# Usage:
#   ./build_pmt.sh nvidia    # NVIDIA GPU, needs the CUDA toolkit (nvcc)
#   ./build_pmt.sh rocm      # AMD GPU, needs ROCm with ROCm-SMI
#   ./build_pmt.sh amdsmi    # AMD GPU, needs ROCm with AMD SMI (ROCm 10.1 has no ROCm-SMI)
#
# Run it on a machine with internet access (the login node on a cluster). The
# build downloads PMT and some of its dependencies. Load the CUDA module first
# on a cluster. Run `uv sync` first, because the build uses the Python of .venv.
#
# To use another version of PMT, set PMT_COMMIT. To use another Python, set
# PMT_PYTHON. It must have the same version as the Python in .venv, and it must
# have Python.h.

set -eu

# PMT 1.4.0
PMT_COMMIT="${PMT_COMMIT:-e07b5374c7568469b1560bb85483cc9a016a3f25}"
PMT_URL="https://git.astron.nl/RD/pmt.git"

# This script is in the root of the repository
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$PWD"
PMT_DIR="${PMT_DIR:-$ROOT/.pmt}"
PMT_PYTHON="${PMT_PYTHON:-$ROOT/.venv/bin/python}"

# CMake keeps the options of an earlier build in its cache. Set all the sensor
# options each time, so that a new build does not keep a sensor of an old build.
NVML=OFF
ROCM=OFF
AMDSMI=OFF
case "${1:-}" in
    nvidia) NVML=ON ;;
    rocm) ROCM=ON ;;
    amdsmi) AMDSMI=ON ;;
    *)
        echo "Usage: $0 nvidia|rocm|amdsmi" >&2
        exit 1
        ;;
esac

for tool in git cmake g++; do
    command -v "$tool" > /dev/null || {
        echo "$tool not found. Install it, or load its module." >&2
        exit 1
    }
done

if [ ! -x "$PMT_PYTHON" ]; then
    echo "Python not found: $PMT_PYTHON. Run 'uv sync' first." >&2
    exit 1
fi

# PMT needs the headers of Python (Python.h). The system Python on a cluster
# often has none. A Python that uv manages always has them.
"$PMT_PYTHON" -c "import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')))" || {
    echo "$PMT_PYTHON has no Python.h (it is probably the system Python)." >&2
    echo "Install a Python from uv and use it for the build:" >&2
    echo "  uv python install 3.12" >&2
    echo "  PMT_PYTHON=\$(uv python find --managed-python 3.12) $0 $1" >&2
    echo "The Python version must be the same as the version in .venv." >&2
    exit 1
}

if [ ! -d "$PMT_DIR/.git" ]; then
    git clone "$PMT_URL" "$PMT_DIR"
fi
git -C "$PMT_DIR" fetch --tags
git -C "$PMT_DIR" checkout --detach "$PMT_COMMIT"
git -C "$PMT_DIR" submodule update --init --recursive

# The Python module must match the Python of the environment that imports it
cmake -S "$PMT_DIR" -B "$PMT_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPMT_BUILD_PYTHON=ON \
    -DPMT_BUILD_NVML="$NVML" \
    -DPMT_BUILD_ROCM="$ROCM" \
    -DPMT_BUILD_AMDSMI="$AMDSMI" \
    -DPython_EXECUTABLE="$PMT_PYTHON"
cmake --build "$PMT_DIR/build" --parallel

PYTHONPATH_PMT="$PMT_DIR/build/python/site-packages"
LD_LIBRARY_PATH_PMT="$(find "$PMT_DIR/build" -name 'lib*.so*' -printf '%h\n' | sort -u | paste -sd:)"

# Check that the module loads. A machine without a GPU driver (the login node
# of a cluster) cannot load a sensor library such as libcuda.so.1. This is not
# an error of the build, so only warn.
PYTHONPATH="$PYTHONPATH_PMT" LD_LIBRARY_PATH="$LD_LIBRARY_PATH_PMT:${LD_LIBRARY_PATH:-}" \
    "$PMT_PYTHON" -c "import pmt; print('PMT module:', pmt.__file__)" ||
    echo "Warning: the PMT module does not load here. The build is complete. If a GPU driver library is missing, this machine has no GPU driver: run the check on a GPU node." >&2

echo
echo "Built PMT $(git -C "$PMT_DIR" rev-parse HEAD)."
echo "To use it, run these commands in the shell (or set PMT_DIR=$PMT_DIR for the job scripts):"
echo "  export PYTHONPATH=$PYTHONPATH_PMT:\${PYTHONPATH:-}"
echo "  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH_PMT:\${LD_LIBRARY_PATH:-}"
