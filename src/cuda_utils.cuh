// ============================================================================
// File:        cuda_utils.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: CUDA error check, GPU info, and timers.
// ============================================================================

#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace std;
using namespace std::chrono;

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
    printf("GPU Device           : %s (Compute Capability %d.%d)\n", prop.name, prop.major,
           prop.minor);
    printf("SM Count             : %d SMs | Warp Size: %d | Max Threads/Block: %d\n",
           prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerBlock);
    printf("Memory               : %.2f GB Global | %zu KB Shared/Block | %zu KB Constant\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.sharedMemPerBlock / 1024,
           prop.totalConstMem / 1024);
    printf("Async Engine Count   : %d copy engine(s) | Device Overlap: %s | Concurrent Kernels: %s\n",
           prop.asyncEngineCount, (prop.asyncEngineCount > 0) ? "Yes" : "No",
           prop.concurrentKernels ? "Yes" : "No");
}

struct CpuTimer {
    high_resolution_clock::time_point start_tp;
    high_resolution_clock::time_point stop_tp;

    void Start() { start_tp = high_resolution_clock::now(); }

    void Stop() { stop_tp = high_resolution_clock::now(); }

    double Elapsed() const {
        return duration<double, milli>(stop_tp - start_tp).count();
    }
};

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

#endif
