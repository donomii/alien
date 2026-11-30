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

            void* allocateArena(size_t size)
            {
                std::lock_guard lock(_mutex);
                auto setting = getenv("ALIEN_METAL");
                if (setting != nullptr && std::strcmp(setting, "0") == 0) {
                    fprintf(stderr, "alien apple runtime: Metal kernels disabled by ALIEN_METAL=0\n");
                    return nullptr;
                }
                @autoreleasepool {
                    _device = MTLCreateSystemDefaultDevice();
                    if (_device == nil) {
                        return nullptr;
                    }
                    if (size > _device.maxBufferLength) {
                        fprintf(stderr, "alien apple runtime: the arena exceeds the maximum Metal buffer length, kernels run on the CPU\n");
                        _device = nil;
                        return nullptr;
                    }
                    _arenaBuffer = [_device newBufferWithLength:size options:MTLResourceStorageModeShared];
                    if (_arenaBuffer == nil) {
                        _device = nil;
                        return nullptr;
                    }
                    auto base = _arenaBuffer.contents;
                    _cpuToGpuDelta = static_cast<int64_t>(_arenaBuffer.gpuAddress) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(base));
                    setUpQueue();
                    return base;
                }
            }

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
                    setUpQueue();
                }
            }

            void setUpQueue()
            {
                @autoreleasepool {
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

                // ALIEN_METAL_TIMING=kernels runs each dispatch alone and prints the GPU time per kernel every 100 dispatches
                static bool const perKernel = [] {
                    auto setting = getenv("ALIEN_METAL_TIMING");
                    return setting != nullptr && std::strcmp(setting, "kernels") == 0;
                }();
                if (perKernel) {
                    @autoreleasepool {
                        [_encoder endEncoding];
                        [_commandBuffer commit];
                        [_commandBuffer waitUntilCompleted];
                        auto& entry = _kernelTimes[function];
                        entry.first += _commandBuffer.GPUEndTime - _commandBuffer.GPUStartTime;
                        ++entry.second;
                        _encoder = nil;
                        _commandBuffer = nil;
                        if (++_numTimedDispatches % 100 == 0) {
                            for (auto const& [name, time] : _kernelTimes) {
                                fprintf(stderr, "alien apple runtime: %-32s %6d dispatches, %8.3f ms GPU each, %u threads\n", name.c_str(), time.second, time.first * 1000 / time.second, numThreads);
                            }
                        }
                    }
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
                    _commitTime = [NSDate timeIntervalSinceReferenceDate];
                    [_commandBuffer commit];
                    [_commandBuffer waitUntilCompleted];
                    if (_commandBuffer.status == MTLCommandBufferStatusError) {
                        fprintf(stderr, "alien apple runtime: Metal command buffer failed: %s\n", _commandBuffer.error.localizedDescription.UTF8String);
                        abort();
                    }
                    // ALIEN_METAL_TIMING=1 prints the GPU time of the command buffers against the time waited for them
                    static bool const timing = getenv("ALIEN_METAL_TIMING") != nullptr;
                    if (timing) {
                        _gpuSeconds += _commandBuffer.GPUEndTime - _commandBuffer.GPUStartTime;
                        _waitedSeconds += [NSDate timeIntervalSinceReferenceDate] - _commitTime;
                        if (++_numCommandBuffers % 200 == 0) {
                            fprintf(stderr, "alien apple runtime: %d command buffers, GPU %.1f ms, waited %.1f ms per buffer\n",
                                    _numCommandBuffers, _gpuSeconds * 1000 / 200, _waitedSeconds * 1000 / 200);
                            _gpuSeconds = 0;
                            _waitedSeconds = 0;
                        }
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
            double _commitTime = 0;
            double _gpuSeconds = 0;
            double _waitedSeconds = 0;
            int _numCommandBuffers = 0;
            int _numTimedDispatches = 0;
            std::unordered_map<std::string, std::pair<double, int>> _kernelTimes;  // GPU seconds, dispatches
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

    void* allocateArena(size_t size)
    {
        return Backend::get().allocateArena(size);
    }
}
