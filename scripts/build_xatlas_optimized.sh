#!/usr/bin/env bash
# Build xatlas from source with optimization flags.
# This can give ~10-30% speedup over the default pip wheel.
#
# Requirements: git, pip, C++ compiler (g++ or clang)
#
# Usage:
#   ./scripts/build_xatlas_optimized.sh
#   # or from project root:
#   bash scripts/build_xatlas_optimized.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$PROJECT_ROOT/.xatlas_build"
XATLAS_REPO="https://github.com/mworchel/xatlas-python.git"

echo "Building xatlas from source with -O3 -march=native..."

pip uninstall xatlas -y 2>/dev/null || true

# Clone and build from source so we control compiler flags.
if [ ! -d "$BUILD_DIR" ]; then
    git clone --recursive "$XATLAS_REPO" "$BUILD_DIR"
fi
cd "$BUILD_DIR"
git pull 2>/dev/null || true

export CFLAGS="-O3 -march=native -DNDEBUG"
export CXXFLAGS="-O3 -march=native -DNDEBUG"

pip install -e . --no-build-isolation 2>/dev/null || pip install .

echo "Done. Verify with: python -c \"import xatlas; print(xatlas.__version__)\""
