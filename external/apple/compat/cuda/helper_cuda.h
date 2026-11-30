#pragma once

// Apple build: the project only uses checkCudaErrors and DEVICE_RESET from NVIDIA's helper.

#include <cstdio>
#include <cstdlib>

#include <cuda_to_apple.h>

template <typename T>
inline void check(T result, char const* func, char const* file, int line)
{
    if (result) {
        fprintf(stderr, "CUDA compat error at %s:%d code=%d \"%s\" \"%s\"\n", file, line, static_cast<int>(result), cudaGetErrorString(result), func);
        exit(EXIT_FAILURE);
    }
}

#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)

#ifndef DEVICE_RESET
#define DEVICE_RESET cudaDeviceReset();
#endif
