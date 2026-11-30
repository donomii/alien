// GPU time of the access pattern of the engine's simple object kernels: each thread loads a pointer from an array and
// updates a few fields of the object it points to, the objects scattered over a large heap. Compares a single dispatch per
// command buffer with 20 dispatches in one command buffer (GPU clock ramp).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static char const* const Source = R"(
#include <metal_stdlib>
using namespace metal;

kernel void update(device uchar* heap [[buffer(0)]], device ulong* objects [[buffer(1)]], constant uint& count [[buffer(2)]],
                   uint index [[thread_position_in_grid]])
{
    if (index >= count) {
        return;
    }
    device uchar* object = heap + objects[index];
    device float2& vel = *reinterpret_cast<device float2*>(object + 8);
    float2 t1 = *reinterpret_cast<device float2*>(object + 32);
    float2 t2 = *reinterpret_cast<device float2*>(object + 40);
    vel += (t1 + t2) * 0.5f;
}
)";

int main()
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(Source) options:nil error:&error];
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"update"] error:&error];

        uint32_t const count = 362000;
        size_t const objectSize = 512;
        size_t const heapSize = size_t(count) * objectSize * 2;
        id<MTLBuffer> heap = [device newBufferWithLength:heapSize options:MTLResourceStorageModeShared];
        id<MTLBuffer> objects = [device newBufferWithLength:count * sizeof(uint64_t) options:MTLResourceStorageModeShared];

        for (auto shuffled : {false, true}) {
            std::vector<uint64_t> offsets(count);
            for (uint32_t i = 0; i < count; ++i) {
                offsets[i] = uint64_t(i) * objectSize * 2;
            }
            if (shuffled) {
                std::shuffle(offsets.begin(), offsets.end(), std::mt19937(1));
            }
            memcpy(objects.contents, offsets.data(), count * sizeof(uint64_t));
            memset(heap.contents, 0, heapSize);

            id<MTLCommandQueue> queue = [device newCommandQueue];
            auto run = [&](int dispatches) {
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                for (int i = 0; i < dispatches; ++i) {
                    [encoder setComputePipelineState:pipeline];
                    [encoder setBuffer:heap offset:0 atIndex:0];
                    [encoder setBuffer:objects offset:0 atIndex:1];
                    [encoder setBytes:&count length:sizeof(count) atIndex:2];
                    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [encoder endEncoding];
                [commands commit];
                [commands waitUntilCompleted];
                return (commands.GPUEndTime - commands.GPUStartTime) * 1000 / dispatches;
            };
            run(1);
            printf("%s objects: single dispatch %.3f ms, in a batch of 20 %.3f ms per dispatch\n", shuffled ? "scattered" : "ordered", run(1), run(20));
        }
    }
    return 0;
}
