#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Set CUDA_ARCH=sm_89 for an offline build targeting Ada.
nvcc -std=c++17 -O3 -Xcompiler=-fPIC -shared -arch="${CUDA_ARCH:-native}" reader.cu matching.cu loss.cu scan.cu -o reader.so.new
mv reader.so.new reader.so
