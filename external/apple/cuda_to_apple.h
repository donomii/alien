#pragma once

// CUDA compatibility layer for the Apple Silicon build (ALIEN_APPLE).
//
// Force-included on every C++ translation unit of the Apple build. The .cu
// sources are compiled as ordinary C++; this header supplies the CUDA language
// extensions, builtin variables, intrinsics, atomics and the runtime API the
// project uses. Kernels run on the CPU cores: each block runs on one worker
// thread, each CUDA thread of a block runs in a fiber so that block barriers
// (__syncthreads, block.sync()) and warp-tile collectives work. See
// external/apple/runtime/AppleCudaRuntime.cpp.
//
// Project identifiers that look like CUDA names (cudaSimulationParameters,
// cudaTO*, the cudaNextTimestep_* kernels) are not touched.

#if defined(ALIEN_APPLE)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>

#include "ranges_backport.h"
#include "vector_types_apple.h"

// --- language extensions ---
#define __host__
#define __device__
#define __global__
#define __constant__
#define __managed__
// Shared memory is per block. A block runs entirely on one worker thread (all its fibers share that thread), and a worker
// runs one block at a time, so a thread_local static is exactly one instance per running block.
#define __shared__ static thread_local
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

namespace alien_apple
{
    struct ThreadContext
    {
        uint3 index = {0, 0, 0};
        unsigned int flatRank = 0;
    };

    struct BlockContext
    {
        uint3 index = {0, 0, 0};
        dim3 size = {1, 1, 1};
        dim3 gridSize = {1, 1, 1};
    };

    ThreadContext& currentThread();
    BlockContext& currentBlock();

    // Block barrier over all not yet exited threads of the block.
    void syncBlock();

    // Barrier over the threads [tileBase, tileBase + tileCount) of the block.
    void syncTile(unsigned int tileBase, unsigned int tileCount);

    // Per-thread exchange slot of the current block for warp collectives (16 bytes per thread).
    void* exchangeSlot(unsigned int flatRank);

    // Lets the other threads of the current block run; used in spin loops.
    void yieldThread();

    int numWorkers();
}

#define threadIdx (::alien_apple::currentThread().index)
#define blockIdx (::alien_apple::currentBlock().index)
#define blockDim (::alien_apple::currentBlock().size)
#define gridDim (::alien_apple::currentBlock().gridSize)
inline constexpr int warpSize = 32;

// --- barriers and fences ---
inline void __syncthreads()
{
    ::alien_apple::syncBlock();
}
inline void __threadfence()
{
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
inline void __threadfence_block()
{
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
inline void __threadfence_system()
{
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
[[noreturn]] inline void __trap()
{
    fflush(stdout);
    abort();
}

// --- min / max (CUDA provides these as global overloads for all arithmetic types) ---
template <typename A, typename B>
    requires(std::is_arithmetic_v<A> && std::is_arithmetic_v<B>)
__forceinline__ std::common_type_t<A, B> min(A a, B b)
{
    using C = std::common_type_t<A, B>;
    return static_cast<C>(a) < static_cast<C>(b) ? static_cast<C>(a) : static_cast<C>(b);
}
template <typename A, typename B>
    requires(std::is_arithmetic_v<A> && std::is_arithmetic_v<B>)
__forceinline__ std::common_type_t<A, B> max(A a, B b)
{
    using C = std::common_type_t<A, B>;
    return static_cast<C>(a) > static_cast<C>(b) ? static_cast<C>(a) : static_cast<C>(b);
}

// --- float intrinsics ---
__forceinline__ float __sinf(float x)
{
    return sinf(x);
}
__forceinline__ float __cosf(float x)
{
    return cosf(x);
}
__forceinline__ float __expf(float x)
{
    return expf(x);
}
__forceinline__ float __logf(float x)
{
    return logf(x);
}
__forceinline__ float __powf(float x, float y)
{
    return powf(x, y);
}
__forceinline__ float __fdividef(float x, float y)
{
    return x / y;
}
__forceinline__ float __saturatef(float x)
{
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}
__forceinline__ void sincosf(float x, float* sine, float* cosine)
{
    __sincosf(x, sine, cosine);
}
__forceinline__ void sincos(double x, double* sine, double* cosine)
{
    __sincos(x, sine, cosine);
}
__forceinline__ float rsqrtf(float x)
{
    return 1.0f / sqrtf(x);
}
__forceinline__ int __float2int_rd(float x)
{
    return static_cast<int>(floorf(x));
}
__forceinline__ int __float2int_rn(float x)
{
    return static_cast<int>(rintf(x));
}
__forceinline__ int __float2int_rz(float x)
{
    return static_cast<int>(x);
}
__forceinline__ int __float2int_ru(float x)
{
    return static_cast<int>(ceilf(x));
}
__forceinline__ int __float_as_int(float x)
{
    return std::bit_cast<int>(x);
}
__forceinline__ unsigned int __float_as_uint(float x)
{
    return std::bit_cast<unsigned int>(x);
}
__forceinline__ float __int_as_float(int x)
{
    return std::bit_cast<float>(x);
}
__forceinline__ float __uint_as_float(unsigned int x)
{
    return std::bit_cast<float>(x);
}

// --- integer intrinsics ---
__forceinline__ int __popc(unsigned int x)
{
    return std::popcount(x);
}
__forceinline__ int __popcll(unsigned long long x)
{
    return std::popcount(x);
}
__forceinline__ int __ffs(int x)
{
    return __builtin_ffs(x);
}
__forceinline__ int __ffsll(long long x)
{
    return __builtin_ffsll(x);
}
__forceinline__ int __clz(int x)
{
    return std::countl_zero(static_cast<unsigned int>(x));
}
__forceinline__ int __clzll(long long x)
{
    return std::countl_zero(static_cast<unsigned long long>(x));
}

// --- atomics (sequentially consistent, device scope; the block-scoped variants are the same on the CPU) ---
namespace alien_apple
{
    template <typename T>
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;

    template <typename T, typename Op>
    __forceinline__ T atomicFloatOp(T* address, Op op)
    {
        static_assert(std::is_floating_point_v<T>);
        auto* bits = reinterpret_cast<Bits<T>*>(address);
        auto expected = __atomic_load_n(bits, __ATOMIC_RELAXED);
        while (true) {
            auto const newValue = std::bit_cast<Bits<T>>(op(std::bit_cast<T>(expected)));
            if (__atomic_compare_exchange_n(bits, &expected, newValue, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
                return std::bit_cast<T>(expected);
            }
        }
    }
}

template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicAdd(T* address, T value)
{
    return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST);
}
__forceinline__ float atomicAdd(float* address, float value)
{
    return alien_apple::atomicFloatOp(address, [value](float old) { return old + value; });
}
__forceinline__ double atomicAdd(double* address, double value)
{
    return alien_apple::atomicFloatOp(address, [value](double old) { return old + value; });
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicSub(T* address, T value)
{
    return __atomic_fetch_sub(address, value, __ATOMIC_SEQ_CST);
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicExch(T* address, T value)
{
    return __atomic_exchange_n(address, value, __ATOMIC_SEQ_CST);
}
__forceinline__ float atomicExch(float* address, float value)
{
    return std::bit_cast<float>(__atomic_exchange_n(reinterpret_cast<uint32_t*>(address), std::bit_cast<uint32_t>(value), __ATOMIC_SEQ_CST));
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicCAS(T* address, T compare, T value)
{
    __atomic_compare_exchange_n(address, &compare, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return compare;
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicMin(T* address, T value)
{
    return __atomic_fetch_min(address, value, __ATOMIC_SEQ_CST);
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicMax(T* address, T value)
{
    return __atomic_fetch_max(address, value, __ATOMIC_SEQ_CST);
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicOr(T* address, T value)
{
    return __atomic_fetch_or(address, value, __ATOMIC_SEQ_CST);
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicAnd(T* address, T value)
{
    return __atomic_fetch_and(address, value, __ATOMIC_SEQ_CST);
}
template <typename T>
    requires std::is_integral_v<T>
__forceinline__ T atomicXor(T* address, T value)
{
    return __atomic_fetch_xor(address, value, __ATOMIC_SEQ_CST);
}

// The integral templates above deduce T from both arguments; CUDA call sites mix types (atomicAdd(unsigned*, 1)), so
// these forward a differently typed value to the pointee type.
#define ALIEN_APPLE_ATOMIC_CONVERTING(name) \
    template <typename T, typename V> \
        requires(std::is_arithmetic_v<T> && (std::is_arithmetic_v<V> || std::is_enum_v<V>) && !std::is_same_v<T, V>) \
    __forceinline__ T name(T* address, V value) \
    { \
        return name(address, static_cast<T>(value)); \
    }
ALIEN_APPLE_ATOMIC_CONVERTING(atomicAdd)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicSub)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicExch)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicMin)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicMax)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicOr)
ALIEN_APPLE_ATOMIC_CONVERTING(atomicAnd)
#undef ALIEN_APPLE_ATOMIC_CONVERTING

template <typename T, typename C, typename V>
    requires(std::is_integral_v<T> && !(std::is_same_v<T, C> && std::is_same_v<T, V>))
__forceinline__ T atomicCAS(T* address, C compare, V value)
{
    return atomicCAS(address, static_cast<T>(compare), static_cast<T>(value));
}

#define atomicAdd_block atomicAdd
#define atomicExch_block atomicExch
#define atomicAdd_system atomicAdd
#define atomicExch_system atomicExch

// --- runtime API ---
enum cudaError
{
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorLaunchFailure = 719,
    cudaErrorInsufficientDriver = 35,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorNoKernelImageForDevice = 209,
    cudaErrorInvalidPtx = 218,
    cudaErrorUnsupportedPtxVersion = 222,
    cudaErrorOperatingSystem = 304,
    cudaErrorIllegalAddress = 700,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNotSupported = 801,
    cudaErrorStreamCaptureUnsupported = 900,
};
using cudaError_t = cudaError;

enum cudaMemcpyKind
{
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

enum cudaStreamCaptureMode
{
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
};

struct cudaUUID_t
{
    char bytes[16];
};

struct cudaDeviceProp
{
    char name[256];
    cudaUUID_t uuid;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    int maxThreadsPerBlock;
    int major;
    int minor;
    int multiProcessorCount;
    int integrated;
    int maxThreadsPerMultiProcessor;
    int maxBlocksPerMultiProcessor;
    int regsPerMultiprocessor;
    size_t sharedMemPerMultiprocessor;
    size_t reservedSharedMemPerBlock;
    char gcnArchName[256];
};

struct cudaFuncAttributes
{
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
};

namespace alien_apple
{
    struct Stream;
    struct Graph;
    struct GraphExec;
    struct ExternalMemory;

    // Runs body() for every thread of every block; blocks are spread over the worker threads. kernelKey identifies the
    // kernel for the runtime's measurements. On a capturing stream the launch is recorded instead.
    void launch(Stream* stream, void const* kernelKey, dim3 gridSize, dim3 blockSize, std::function<void()> body);

    void recordOrRun(Stream* stream, std::function<void()> operation);

    // For operations that only queue Metal dispatches (see metal_backend.h)
    void recordOrRunOnGpu(Stream* stream, std::function<void()> operation);

    // Copies to or from host memory in device order: after the running kernels, as the legacy default stream of CUDA
    // orders them
    void copyInDeviceOrder(void* target, void const* source, size_t size);
}

using cudaStream_t = alien_apple::Stream*;
using cudaGraph_t = alien_apple::Graph*;
using cudaGraphExec_t = alien_apple::GraphExec*;
using cudaExternalMemory_t = alien_apple::ExternalMemory*;

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceReset();
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
char const* cudaGetErrorString(cudaError_t error);
char const* cudaGetErrorName(cudaError_t error);
cudaError_t cudaMemGetInfo(size_t* freeMemory, size_t* totalMemory);

cudaError_t cudaMalloc(void** pointer, size_t size);
template <typename T>
inline cudaError_t cudaMalloc(T** pointer, size_t size)
{
    return cudaMalloc(reinterpret_cast<void**>(pointer), size);
}
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* target, void const* source, size_t size, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* target, void const* source, size_t size, cudaMemcpyKind kind, cudaStream_t stream = nullptr);
cudaError_t cudaMemset(void* target, int value, size_t size);
cudaError_t cudaMemsetAsync(void* target, int value, size_t size, cudaStream_t stream = nullptr);
cudaError_t cudaMemset2D(void* target, size_t pitch, int value, size_t width, size_t height);

template <typename T>
inline cudaError_t cudaMemcpyToSymbol(T& symbol, void const* source, size_t size, size_t offset = 0, cudaMemcpyKind = cudaMemcpyHostToDevice)
{
    alien_apple::copyInDeviceOrder(reinterpret_cast<char*>(&symbol) + offset, source, size);
    return cudaSuccess;
}
template <typename T>
inline cudaError_t cudaMemcpyFromSymbol(void* target, T const& symbol, size_t size, size_t offset = 0, cudaMemcpyKind = cudaMemcpyDeviceToHost)
{
    alien_apple::copyInDeviceOrder(target, reinterpret_cast<char const*>(&symbol) + offset, size);
    return cudaSuccess;
}

cudaError_t cudaStreamCreate(cudaStream_t* stream);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* graphExec, cudaGraph_t graph, void* = nullptr, void* = nullptr, size_t = 0);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* graphExec, cudaGraph_t graph, unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);

template <typename Kernel>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, Kernel, int blockSize, size_t)
{
    *numBlocks = std::max(1, 1024 / std::max(1, blockSize));
    return cudaSuccess;
}
template <typename Kernel>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, Kernel)
{
    *attributes = {};
    return cudaSuccess;
}

// Vulkan interop does not exist here; the geometry buffers fall back to copies through host memory.
enum cudaExternalMemoryHandleType
{
    cudaExternalMemoryHandleTypeOpaqueFd = 1,
    cudaExternalMemoryHandleTypeOpaqueWin32 = 2,
};
#define cudaExternalMemoryDedicated 0x1
struct cudaExternalMemoryHandleDesc
{
    cudaExternalMemoryHandleType type;
    union
    {
        int fd;
        struct
        {
            void* handle;
            void const* name;
        } win32;
    } handle;
    unsigned long long size;
    unsigned int flags;
};
struct cudaExternalMemoryBufferDesc
{
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
};
cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* memory, cudaExternalMemoryHandleDesc const* description);
cudaError_t cudaExternalMemoryGetMappedBuffer(void** pointer, cudaExternalMemory_t memory, cudaExternalMemoryBufferDesc const* description);
cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t memory);

#endif
