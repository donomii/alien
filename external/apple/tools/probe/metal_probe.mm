// Probe of the Metal features a GPU backend of the engine relies on:
// - shader compilation at run time (without Xcode)
// - a buffer around existing page-aligned memory (no copy)
// - the GPU address of such a buffer compared with its CPU address
// - dereferencing a pointer stored in the buffer, translated by the difference of both addresses

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>

static char const* const Source = R"(
#include <metal_stdlib>
using namespace metal;

struct Node
{
    ulong next;   // CPU address of the next node
    float value;
};

kernel void sumList(device uchar* arena [[buffer(0)]], constant long& cpuToGpu [[buffer(1)]], device float* result [[buffer(2)]],
                    constant ulong& head [[buffer(3)]], uint id [[thread_position_in_grid]])
{
    if (id >= 2) {
        return;
    }
    float sum = 0;
    ulong address = head;
    int steps = 0;
    while (address != 0 && steps < 10) {
        device Node* node = id == 0 ? reinterpret_cast<device Node*>(address + cpuToGpu)  // GPU address arithmetic
                                    : reinterpret_cast<device Node*>(arena + (address - (head - 64)));  // relative to the bound buffer
        sum += node->value;
        address = node->next;
        ++steps;
    }
    result[id] = sum;
}
)";

int main()
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        printf("device: %s, maxBufferLength %.1f GB, unified %d, recommendedMaxWorkingSet %.1f GB\n",
               device.name.UTF8String,
               device.maxBufferLength / 1e9,
               device.hasUnifiedMemory,
               device.recommendedMaxWorkingSetSize / 1e9);

        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(Source) options:nil error:&error];
        if (!library) {
            printf("compile failed: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"sumList"] error:&error];
        if (!pipeline) {
            printf("pipeline failed: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        size_t const arenaSize = size_t(8) << 30;  // 8 GB reserved, only touched pages are committed
        void* arena = mmap(nullptr, arenaSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:arena length:arenaSize options:MTLResourceStorageModeShared deallocator:nil];
        if (!buffer) {
            printf("no-copy buffer of %zu bytes failed\n", arenaSize);
            return 1;
        }
        auto cpuBase = reinterpret_cast<uint64_t>(arena);
        auto gpuBase = buffer.gpuAddress;
        printf("cpu base 0x%llx, gpu base 0x%llx, equal %d\n", cpuBase, gpuBase, cpuBase == gpuBase);

        // A linked list spread over the arena, linked by CPU addresses
        struct Node
        {
            uint64_t next;
            float value;
        };
        auto bytes = static_cast<char*>(arena);
        size_t offsets[] = {64, size_t(1) << 20, size_t(3) << 30, size_t(7) << 30};
        for (int i = 0; i < 4; ++i) {
            auto node = reinterpret_cast<Node*>(bytes + offsets[i]);
            node->value = float(i + 1);
            node->next = i < 3 ? cpuBase + offsets[i + 1] : 0;
        }
        uint64_t head = cpuBase + offsets[0];
        int64_t cpuToGpu = int64_t(gpuBase) - int64_t(cpuBase);

        id<MTLBuffer> result = [device newBufferWithLength:sizeof(float) * 64 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder setBytes:&cpuToGpu length:sizeof(cpuToGpu) atIndex:1];
        [encoder setBuffer:result offset:0 atIndex:2];
        [encoder setBytes:&head length:sizeof(head) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encoder endEncoding];
        auto start = [NSDate date];
        [commands commit];
        [commands waitUntilCompleted];
        printf("kernel status %ld, %.3f ms, error %s\n",
               (long)commands.status,
               -[start timeIntervalSinceNow] * 1000,
               commands.error ? commands.error.localizedDescription.UTF8String : "none");
        printf("sum over the list on the GPU: via gpu address %.1f, via buffer pointer %.1f (expected 10.0)\n",
               static_cast<float*>(result.contents)[0],
               static_cast<float*>(result.contents)[1]);

        // Round trip latency of an empty command buffer
        auto latencyStart = [NSDate date];
        for (int i = 0; i < 100; ++i) {
            id<MTLCommandBuffer> empty = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [empty computeCommandEncoder];
            [e setComputePipelineState:pipeline];
            [e setBuffer:buffer offset:0 atIndex:0];
            [e setBytes:&cpuToGpu length:sizeof(cpuToGpu) atIndex:1];
            [e setBuffer:result offset:0 atIndex:2];
            uint64_t zero = 0;
            [e setBytes:&zero length:sizeof(zero) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            [empty commit];
            [empty waitUntilCompleted];
        }
        printf("submit-and-wait latency: %.1f us per command buffer\n", -[latencyStart timeIntervalSinceNow] * 1e6 / 100);

        // The same without the arena, to see whether its size costs latency
        auto smallStart = [NSDate date];
        for (int i = 0; i < 100; ++i) {
            id<MTLCommandBuffer> empty = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [empty computeCommandEncoder];
            [e setComputePipelineState:pipeline];
            [e setBuffer:result offset:0 atIndex:0];
            [e setBytes:&cpuToGpu length:sizeof(cpuToGpu) atIndex:1];
            [e setBuffer:result offset:0 atIndex:2];
            uint64_t zero = 0;
            [e setBytes:&zero length:sizeof(zero) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            [empty commit];
            [empty waitUntilCompleted];
        }
        printf("submit-and-wait latency without the arena: %.1f us per command buffer\n", -[smallStart timeIntervalSinceNow] * 1e6 / 100);

        // Many dispatches in one command buffer, as a timestep of kernels would be
        auto batchStart = [NSDate date];
        id<MTLCommandBuffer> batch = [queue commandBuffer];
        id<MTLComputeCommandEncoder> be = [batch computeCommandEncoder];
        for (int i = 0; i < 50; ++i) {
            [be setComputePipelineState:pipeline];
            [be setBuffer:buffer offset:0 atIndex:0];
            [be setBytes:&cpuToGpu length:sizeof(cpuToGpu) atIndex:1];
            [be setBuffer:result offset:0 atIndex:2];
            [be setBytes:&head length:sizeof(head) atIndex:3];
            [be dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [be memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [be endEncoding];
        [batch commit];
        [batch waitUntilCompleted];
        printf("50 dependent dispatches in one command buffer: %.1f us\n", -[batchStart timeIntervalSinceNow] * 1e6);
    }
    return 0;
}
