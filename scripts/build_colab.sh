#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
cuda_root="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')"
flags=(-std=c++17 -O3 -fno-fast-math -ffp-contract=off -fopenmp -fPIC -shared)
set -x
g++ "${flags[@]}" native/cpu.cpp -o build/libhpc_cpu.so
nvcc --version
nvcc --std=c++17 --fmad=false --gpu-architecture="compute_$capability" -ptx native/logistic.cu -o build/logistic.ptx
g++ "${flags[@]}" -I"$cuda_root/include" native/gpu.cpp -L"$cuda_root/lib64" -Wl,-rpath,"$cuda_root/lib64" -lcudart -o build/libhpc_gpu.so
