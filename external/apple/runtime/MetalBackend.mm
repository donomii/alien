// Metal side of the Apple build's GPU backend, see metal_backend.h.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include <metal_backend.h>

namespace alien_apple::metal
{
    namespace
    {
        class Backend
        {
        public:
            static Backend& get()
            {
                static Backend instance;
                return instance;
            }

            bool isAvailable() const { return _arenaBuffer != nil; }
            int64_t cpuToGpuDelta() const { return _cpuToGpuDelta; }

            void registerArena(void* base, size_t size)
            {
                std::lock_guard lock(_mutex);
                auto setting = getenv("ALIEN_METAL");
                if (setting != nullptr && std::strcmp(setting, "0") == 0) {
                    fprintf(stderr, "alien apple runtime: Metal kernels disabled by ALIEN_METAL=0\n");
                    return;
                }
                @autoreleasepool {
                    _device = MTLCreateSystemDefaultDevice();
                    if (_device == nil) {
                        return;
                    }
                    if (size > _device.maxBufferLength) {
                        fprintf(stderr, "alien apple runtime: the arena exceeds the maximum Metal buffer length, kernels run on the CPU\n");
                        _device = nil;
                        return;
                    }
                    _arenaBuffer = [_device newBufferWithBytesNoCopy:base length:size options:MTLResourceStorageModeShared deallocator:nil];
                    if (_arenaBuffer == nil) {
                        _device = nil;
                        return;
                    }
                    _cpuToGpuDelta = static_cast<int64_t>(_arenaBuffer.gpuAddress) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(base));
                    _queue = [_device newCommandQueue];

                    // Keeps the arena resident instead of making it resident for each command buffer
                    auto residencySetting = getenv("ALIEN_METAL_RESIDENCY_SET");
                    auto useResidencySet = residencySetting == nullptr || std::strcmp(residencySetting, "0") != 0;
                    if (!useResidencySet) {
                    } else if (@available(macOS 15.0, *)) {
                        auto descriptor = [MTLResidencySetDescriptor new];
                        descriptor.initialCapacity = 1;
                        NSError* error = nil;
                        _residencySet = [_device newResidencySetWithDescriptor:descriptor error:&error];
                        if (_residencySet != nil) {
                            [_residencySet addAllocation:_arenaBuffer];
                            [_residencySet commit];
                            [_residencySet requestResidency];
                            [_queue addResidencySet:_residencySet];
                        }
                    }
                }
            }

            void dispatch(char const* librarySource, char const* function, uint32_t numThreads, void const* arguments, size_t argumentsSize)
            {
                std::lock_guard lock(_mutex);
                if (numThreads == 0) {
                    return;
                }
                @autoreleasepool {
                    auto pipeline = getPipeline(librarySource, function);
                    if (_encoder == nil) {
                        _commandBuffer = [_queue commandBufferWithUnretainedReferences];
                        _encoder = [_commandBuffer computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                        if (_residencySet == nil) {
                            [_encoder useResource:_arenaBuffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                        }
                    }
                    [_encoder setComputePipelineState:pipeline];
                    [_encoder setBytes:arguments length:argumentsSize atIndex:0];
                    [_encoder setBuffer:_arenaBuffer offset:0 atIndex:1];
                    auto threadsPerGroup = std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup, 256);
                    [_encoder dispatchThreads:MTLSizeMake(numThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadsPerGroup, 1, 1)];
                }
            }

            void synchronize()
            {
                std::lock_guard lock(_mutex);
                if (_encoder == nil) {
                    return;
                }
                @autoreleasepool {
                    [_encoder endEncoding];
                    [_commandBuffer commit];
                    [_commandBuffer waitUntilCompleted];
                    if (_commandBuffer.status == MTLCommandBufferStatusError) {
                        fprintf(stderr, "alien apple runtime: Metal command buffer failed: %s\n", _commandBuffer.error.localizedDescription.UTF8String);
                        abort();
                    }
                    _encoder = nil;
                    _commandBuffer = nil;
                }
            }

        private:
            id<MTLComputePipelineState> getPipeline(char const* librarySource, char const* function)
            {
                auto key = std::string(function) + "@" + std::to_string(reinterpret_cast<uintptr_t>(librarySource));
                if (auto found = _pipelines.find(key); found != _pipelines.end()) {
                    return found->second;
                }
                auto library = _libraries[librarySource];
                if (library == nil) {
                    NSError* error = nil;
                    auto options = [MTLCompileOptions new];
                    options.mathMode = MTLMathModeSafe;
                    library = [_device newLibraryWithSource:@(librarySource) options:options error:&error];
                    if (library == nil) {
                        fprintf(stderr, "alien apple runtime: Metal kernels do not compile: %s\n", error.localizedDescription.UTF8String);
                        abort();
                    }
                    _libraries[librarySource] = library;
                }
                NSError* error = nil;
                auto pipeline = [_device newComputePipelineStateWithFunction:[library newFunctionWithName:@(function)] error:&error];
                if (pipeline == nil) {
                    fprintf(stderr, "alien apple runtime: Metal kernel %s not available: %s\n", function, error.localizedDescription.UTF8String);
                    abort();
                }
                _pipelines[key] = pipeline;
                return pipeline;
            }

            std::recursive_mutex _mutex;
            id<MTLDevice> _device = nil;
            id<MTLBuffer> _arenaBuffer = nil;
            id<MTLCommandQueue> _queue = nil;
            id<MTLResidencySet> _residencySet = nil;
            id<MTLCommandBuffer> _commandBuffer = nil;
            id<MTLComputeCommandEncoder> _encoder = nil;
            int64_t _cpuToGpuDelta = 0;
            std::unordered_map<char const*, id<MTLLibrary>> _libraries;
            std::unordered_map<std::string, id<MTLComputePipelineState>> _pipelines;
        };
    }

    bool isAvailable()
    {
        return Backend::get().isAvailable();
    }

    int64_t cpuToGpuDelta()
    {
        return Backend::get().cpuToGpuDelta();
    }

    void dispatch(char const* librarySource, char const* function, uint32_t numThreads, void const* arguments, size_t argumentsSize)
    {
        Backend::get().dispatch(librarySource, function, numThreads, arguments, argumentsSize);
    }

    void synchronize()
    {
        Backend::get().synchronize();
    }

    void registerArena(void* base, size_t size)
    {
        Backend::get().registerArena(base, size);
    }
}
