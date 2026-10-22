// ============================================================================
// File:        cuda_utils.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18
// Description: CUDA utility macros, CpuTimer (for V0), and GpuTimer (for V1+)
// ============================================================================

#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

inline void printGpuInfo() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        printf("GPU Device: None (or CUDA driver not initialized)\n");
        return;
    }
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU Device: %s (Compute Capability %d.%d)\n", prop.name, prop.major, prop.minor);
}

// NOTE: High-resolution CPU timer for V0 sequential baseline (Section 4.2)
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point start_tp;
    std::chrono::high_resolution_clock::time_point stop_tp;

    void Start() { start_tp = std::chrono::high_resolution_clock::now(); }

    void Stop() { stop_tp = std::chrono::high_resolution_clock::now(); }

    double Elapsed() const {
        return std::chrono::duration<double, std::milli>(stop_tp - start_tp).count();
    }
};

// NOTE: CUDA Event timer for GPU versions V1+ (Section 4.2)
struct GpuTimer {
    cudaEvent_t start;
    cudaEvent_t stop;

    GpuTimer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }

    ~GpuTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void Start() { cudaEventRecord(start, 0); }

    void Stop() { cudaEventRecord(stop, 0); }

    float Elapsed() {
        float elapsed;
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsed, start, stop);
        return elapsed;
    }
};

#endif  // CUDA_UTILS_CUH
