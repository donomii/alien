#pragma once

// GPU backend of the Apple build: kernels ported to Metal run on the GPU, in place on the engine's memory.
//
// All memory of cudaMalloc comes from one arena that is wrapped by a single Metal buffer, so the GPU sees the engine's
// data where the CPU kernels left it. Pointers inside that data are CPU addresses; a Metal kernel adds cpuToGpuDelta()
// to obtain the GPU address. GPU dispatches are queued; every CPU operation of the runtime first waits for them.

#include <cstddef>
#include <cstdint>

namespace alien_apple::metal
{
    // Whether Metal kernels can run: a Metal device exists, the arena is wrapped and ALIEN_METAL is not 0
    bool isAvailable();

    int64_t cpuToGpuDelta();

    // Queues a dispatch of numThreads threads of the kernel function of the library (compiled once from its source on
    // first use). The arguments are copied.
    void dispatch(char const* librarySource, char const* function, uint32_t numThreads, void const* arguments, size_t argumentsSize);

    // Waits for the queued dispatches
    void synchronize();

    // Called by the runtime once the arena is reserved
    void registerArena(void* base, size_t size);

    // Lets Metal allocate the arena, which the GPU accesses faster than memory wrapped afterwards; nullptr without Metal
    void* allocateArena(size_t size);
}
