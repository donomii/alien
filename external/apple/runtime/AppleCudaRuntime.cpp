// CUDA compat runtime for the Apple Silicon build.
//
// Execution model
// - A kernel launch spreads its blocks over a pool of worker threads (one per performance or efficiency core, the
//   launching thread included). Blocks are taken from a shared counter, so they run in any order and in parallel, as on
//   a GPU.
// - Within a block, the CUDA threads run in fibers on the worker that owns the block. A fiber runs threads one after
//   another until one of them waits at a barrier; only then does the worker switch to another fiber, which starts the
//   next thread. Kernels without barriers therefore run every thread of a block in one fiber without a context switch.
// - A barrier releases once all threads of its range that have not exited have arrived, as on the GPU, where exited
//   threads no longer take part in __syncthreads.
// - Streams execute in order on the calling thread. Capturing a stream records its launches; a graph launch replays them.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <map>
#include <unordered_map>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <mach/mach_time.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <cuda_to_apple.h>
#include <metal_backend.h>

extern "C" void alien_apple_switch_context(void** saveStackPointer, void* newStackPointer);
extern "C" void alien_apple_fiber_entry();

namespace alien_apple
{
    namespace
    {
        // Ample for device code, whose stack is 1 KB per thread by default on NVIDIA GPUs. Only touched pages are committed.
        size_t constexpr FiberStackSize = 512 * 1024;
        size_t constexpr ExchangeSlotSize = 16;

        size_t pageSize()
        {
            static size_t const result = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            return result;
        }

        struct Fiber
        {
            void* stackPointer = nullptr;
            void* mapping = nullptr;
            size_t mappingSize = 0;

            int thread = -1;              // CUDA thread currently executed, -1 if idle
            uint32_t const* waitGeneration = nullptr;  // barrier generation awaited, nullptr if runnable
            uint32_t waitObserved = 0;

            ~Fiber()
            {
                if (mapping) {
                    munmap(mapping, mappingSize);
                }
            }
        };

        struct Barrier
        {
            uint32_t arrived = 0;
            uint32_t generation = 0;
        };

        class Worker
        {
        public:
            ThreadContext hostThread;
            ThreadContext* currentThread = &hostThread;
            BlockContext block;

            void runBlock(std::function<void()> const& body, dim3 const& gridSize, dim3 const& blockSize, unsigned int linearBlockIndex);

            void syncBlock();
            void syncTile(unsigned int tileBase, unsigned int tileCount);
            void* exchangeSlot(unsigned int flatRank) { return _exchange.data() + flatRank * ExchangeSlotSize; }
            void yieldThread();

        private:
            static void fiberMain(void* argument);
            void runThreads(Fiber* fiber);

            Fiber* acquireFiber();
            void resume(Fiber* fiber);
            void suspend(Fiber* fiber);  // returns once the scheduler resumes the fiber

            void wait(Barrier& barrier, uint32_t expected);
            void onThreadExit(unsigned int thread);
            uint32_t expectedInRange(unsigned int base, unsigned int count) const;

            std::function<void()> const* _body = nullptr;
            unsigned int _numThreads = 0;
            unsigned int _nextThread = 0;
            unsigned int _numExited = 0;
            bool _fiberMode = false;
            bool _tilesUsed = false;

            std::vector<ThreadContext> _threads;
            std::vector<uint8_t> _exited;
            std::vector<uint8_t> _exchange;
            Barrier _blockBarrier;
            std::vector<Barrier> _tileBarriers;  // indexed by the first thread of the tile
            std::vector<uint32_t> _tileCounts;

            void* _schedulerStackPointer = nullptr;
            Fiber* _runningFiber = nullptr;
            std::vector<std::unique_ptr<Fiber>> _fibers;
            std::vector<Fiber*> _idleFibers;
            std::vector<Fiber*> _liveFibers;
        };

        thread_local Worker tl_worker;

        void Worker::runBlock(std::function<void()> const& body, dim3 const& gridSize, dim3 const& blockSize, unsigned int linearBlockIndex)
        {
            block.gridSize = gridSize;
            block.size = blockSize;
            block.index = {
                linearBlockIndex % gridSize.x, (linearBlockIndex / gridSize.x) % gridSize.y, linearBlockIndex / (gridSize.x * gridSize.y)};

            _body = &body;
            _numThreads = blockSize.x * blockSize.y * blockSize.z;
            _nextThread = 0;
            _numExited = 0;
            _tilesUsed = false;
            _blockBarrier = {};

            if (_threads.size() < _numThreads) {
                _threads.resize(_numThreads);
                _exited.resize(_numThreads);
                _exchange.resize(_numThreads * ExchangeSlotSize);
                _tileBarriers.resize(_numThreads);
                _tileCounts.resize(_numThreads);
            }
            for (unsigned int t = 0; t < _numThreads; ++t) {
                auto& context = _threads[t];
                context.flatRank = t;
                context.index = {t % blockSize.x, (t / blockSize.x) % blockSize.y, t / (blockSize.x * blockSize.y)};
                _exited[t] = 0;
                _tileBarriers[t] = {};
            }

            // A single thread needs no fiber: every barrier it reaches is complete with itself.
            if (_numThreads == 1) {
                _fiberMode = false;
                currentThread = &_threads[0];
                body();
                currentThread = &hostThread;
                return;
            }

            _fiberMode = true;
            while (true) {
                bool resumed = false;
                for (size_t i = 0; i < _liveFibers.size();) {
                    auto fiber = _liveFibers[i];
                    if (fiber->waitGeneration == nullptr || *fiber->waitGeneration != fiber->waitObserved) {
                        resume(fiber);
                        resumed = true;
                    }
                    if (fiber->thread == -1) {
                        _liveFibers[i] = _liveFibers.back();
                        _liveFibers.pop_back();
                        _idleFibers.push_back(fiber);
                    } else {
                        ++i;
                    }
                }
                if (_nextThread < _numThreads) {
                    auto fiber = acquireFiber();
                    resume(fiber);
                    if (fiber->thread == -1) {
                        _idleFibers.push_back(fiber);
                    } else {
                        _liveFibers.push_back(fiber);
                    }
                    continue;
                }
                if (_liveFibers.empty()) {
                    break;
                }
                if (!resumed) {
                    fprintf(
                        stderr,
                        "alien apple runtime: deadlock in block (%u,%u,%u): %zu threads wait at barriers that cannot complete\n",
                        block.index.x,
                        block.index.y,
                        block.index.z,
                        _liveFibers.size());
                    abort();
                }
            }
            _fiberMode = false;
            currentThread = &hostThread;
        }

        Fiber* Worker::acquireFiber()
        {
            if (!_idleFibers.empty()) {
                auto result = _idleFibers.back();
                _idleFibers.pop_back();
                result->waitGeneration = nullptr;
                return result;
            }
            auto fiber = std::make_unique<Fiber>();
            auto const guard = pageSize();
            fiber->mappingSize = FiberStackSize + guard;
            fiber->mapping = mmap(nullptr, fiber->mappingSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (fiber->mapping == MAP_FAILED) {
                fprintf(stderr, "alien apple runtime: could not allocate a fiber stack\n");
                abort();
            }
            mprotect(fiber->mapping, guard, PROT_NONE);

            // Initial frame as alien_apple_switch_context restores it: x19 = entry function, x20 = argument, x30 = entry stub
            auto top = reinterpret_cast<uintptr_t>(fiber->mapping) + fiber->mappingSize;
            top &= ~static_cast<uintptr_t>(15);
            auto frame = reinterpret_cast<uint64_t*>(top - 176);
            std::memset(frame, 0, 176);
            frame[0] = reinterpret_cast<uint64_t>(&Worker::fiberMain);
            frame[1] = reinterpret_cast<uint64_t>(fiber.get());
            frame[10] = 0;
            frame[11] = reinterpret_cast<uint64_t>(&alien_apple_fiber_entry);
            fiber->stackPointer = frame;

            auto result = fiber.get();
            _fibers.emplace_back(std::move(fiber));
            return result;
        }

        void Worker::fiberMain(void* argument)
        {
            auto fiber = static_cast<Fiber*>(argument);
            while (true) {
                tl_worker.runThreads(fiber);
                tl_worker.suspend(fiber);
            }
        }

        void Worker::runThreads(Fiber* fiber)
        {
            while (_nextThread < _numThreads) {
                auto const thread = _nextThread++;
                fiber->thread = static_cast<int>(thread);
                currentThread = &_threads[thread];
                (*_body)();
                onThreadExit(thread);
            }
            fiber->thread = -1;
            fiber->waitGeneration = nullptr;
        }

        void Worker::resume(Fiber* fiber)
        {
            _runningFiber = fiber;
            alien_apple_switch_context(&_schedulerStackPointer, fiber->stackPointer);
            _runningFiber = nullptr;
            currentThread = &hostThread;
        }

        void Worker::suspend(Fiber* fiber)
        {
            alien_apple_switch_context(&fiber->stackPointer, _schedulerStackPointer);
            if (fiber->thread >= 0) {
                currentThread = &_threads[fiber->thread];
            }
        }

        void Worker::wait(Barrier& barrier, uint32_t expected)
        {
            auto const generation = barrier.generation;
            if (++barrier.arrived >= expected) {
                barrier.arrived = 0;
                ++barrier.generation;
                return;
            }
            auto fiber = _runningFiber;
            fiber->waitGeneration = &barrier.generation;
            fiber->waitObserved = generation;
            suspend(fiber);
            fiber->waitGeneration = nullptr;
        }

        uint32_t Worker::expectedInRange(unsigned int base, unsigned int count) const
        {
            uint32_t result = 0;
            for (unsigned int t = base; t < base + count; ++t) {
                result += _exited[t] ? 0 : 1;
            }
            return result;
        }

        void Worker::onThreadExit(unsigned int thread)
        {
            _exited[thread] = 1;
            ++_numExited;

            // The exit may complete a barrier the remaining threads wait at
            auto const expectedInBlock = _numThreads - _numExited;
            if (_blockBarrier.arrived > 0 && _blockBarrier.arrived >= expectedInBlock) {
                _blockBarrier.arrived = 0;
                ++_blockBarrier.generation;
            }
            if (!_tilesUsed) {
                return;
            }
            for (unsigned int base = 0; base < _numThreads; ++base) {
                auto& barrier = _tileBarriers[base];
                if (barrier.arrived > 0 && thread >= base && thread < base + _tileCounts[base]
                    && barrier.arrived >= expectedInRange(base, _tileCounts[base])) {
                    barrier.arrived = 0;
                    ++barrier.generation;
                }
            }
        }

        void Worker::syncBlock()
        {
            if (!_fiberMode) {
                return;
            }
            wait(_blockBarrier, _numThreads - _numExited);
        }

        void Worker::syncTile(unsigned int tileBase, unsigned int tileCount)
        {
            if (!_fiberMode || tileCount <= 1) {
                return;
            }
            _tilesUsed = true;
            _tileCounts[tileBase] = tileCount;
            wait(_tileBarriers[tileBase], expectedInRange(tileBase, tileCount));
        }

        void Worker::yieldThread()
        {
            if (!_fiberMode || _runningFiber == nullptr) {
                std::this_thread::yield();
                return;
            }
            auto fiber = _runningFiber;
            fiber->waitGeneration = nullptr;
            suspend(fiber);
        }

        // ---- worker pool ----

        int queryNumCores()
        {
            int result = 0;
            size_t size = sizeof(result);
            if (sysctlbyname("hw.activecpu", &result, &size, nullptr, 0) != 0 || result < 1) {
                result = static_cast<int>(std::thread::hardware_concurrency());
            }
            return std::max(1, result);
        }

        class Pool
        {
        public:
            static Pool& get()
            {
                static Pool instance;
                return instance;
            }

            int numWorkers() const { return static_cast<int>(_threads.size()) + 1; }

            // Waking the workers costs some microseconds, more than many kernels take when they find little to do. The
            // work of each kernel is measured (summed over its blocks); kernels with little work run on the calling thread.
            void run(void const* kernelKey, dim3 const& gridSize, dim3 const& blockSize, std::function<void()> const& body)
            {
                auto const numBlocks = gridSize.x * gridSize.y * gridSize.z;
                if (numBlocks == 0) {
                    return;
                }
                if (numBlocks == 1 || _threads.empty() || _insideLaunch) {
                    runSerially(gridSize, blockSize, body);
                    return;
                }

                auto& stats = getStats(kernelKey);
                // Every 32nd launch of a serial kernel runs in parallel nonetheless, so that a kernel whose work grows is noticed
                // also when its serial measurement is distorted.
                if (stats.workTicks < serialWorkLimitTicks() && (++stats.serialRuns % 32) != 0) {
                    auto const start = mach_absolute_time();
                    runSerially(gridSize, blockSize, body);
                    stats.update(static_cast<int64_t>(mach_absolute_time() - start));
                    return;
                }
                stats.update(runInParallel(gridSize, blockSize, body));
            }

        private:
            static double serialWorkLimitTicks()
            {
                static double const result = [] {
                    mach_timebase_info_data_t timebase;
                    mach_timebase_info(&timebase);
                    return 40000.0 * timebase.denom / timebase.numer;  // 40 µs
                }();
                return result;
            }

            struct KernelStats
            {
                double workTicks = 0;  // moving average of the summed block durations in mach_absolute_time ticks
                uint32_t serialRuns = 0;

                void update(int64_t measured)
                {
                    workTicks = workTicks == 0 ? static_cast<double>(measured) : workTicks * 0.8 + static_cast<double>(measured) * 0.2;
                }
            };

            KernelStats& getStats(void const* kernelKey)
            {
                std::lock_guard lock(_statsMutex);
                return _stats[kernelKey];
            }

            static void runSerially(dim3 const& gridSize, dim3 const& blockSize, std::function<void()> const& body)
            {
                auto const numBlocks = gridSize.x * gridSize.y * gridSize.z;
                for (unsigned int b = 0; b < numBlocks; ++b) {
                    tl_worker.runBlock(body, gridSize, blockSize, b);
                }
            }

            // Returns the summed durations of the blocks
            int64_t runInParallel(dim3 const& gridSize, dim3 const& blockSize, std::function<void()> const& body)
            {
                auto const numBlocks = gridSize.x * gridSize.y * gridSize.z;
                std::lock_guard launchLock(_launchMutex);
                auto job = std::make_shared<Job>();
                job->body = &body;
                job->gridSize = gridSize;
                job->blockSize = blockSize;
                job->numBlocks = numBlocks;
                {
                    std::lock_guard lock(_mutex);
                    _currentJob = job;
                    _generation.fetch_add(1, std::memory_order_release);
                    if (_numSleeping > 0) {
                        _wakeup.notify_all();
                    }
                }

                _insideLaunch = true;
                processBlocks(*job);
                _insideLaunch = false;

                // Blocks other workers took may still run. A worker that comes late finds no block left and does not touch
                // the body; the job itself stays alive through its shared pointer.
                for (int spins = 0; job->doneBlocks.load(std::memory_order_acquire) < numBlocks; ++spins) {
                    if (spins < 1000) {
                        __builtin_arm_yield();
                    } else {
                        std::this_thread::yield();
                    }
                }
                return job->workTicks.load(std::memory_order_relaxed);
            }

            struct Job
            {
                std::function<void()> const* body = nullptr;
                dim3 gridSize;
                dim3 blockSize;
                unsigned int numBlocks = 0;
                std::atomic<unsigned int> nextBlock{0};
                std::atomic<unsigned int> doneBlocks{0};
                std::atomic<int64_t> workTicks{0};
            };

            Pool()
            {
                // The engine's worker thread polls for jobs and the GUI renders while kernels run: two cores stay free for
                // them, since a pool thread descheduled in the middle of a block stalls the whole launch.
                auto const numCores = std::max(1, queryNumCores() - 2);
                for (int i = 1; i < numCores; ++i) {
                    _threads.emplace_back([this] { workerLoop(); });
                }
            }

            ~Pool()
            {
                {
                    std::lock_guard lock(_mutex);
                    _shutdown = true;
                    _generation.fetch_add(1, std::memory_order_release);
                }
                _wakeup.notify_all();
                for (auto& thread : _threads) {
                    thread.join();
                }
            }

            static void processBlocks(Job& job)
            {
                while (true) {
                    auto const block = job.nextBlock.fetch_add(1, std::memory_order_relaxed);
                    if (block >= job.numBlocks) {
                        return;
                    }
                    auto const start = mach_absolute_time();
                    tl_worker.runBlock(*job.body, job.gridSize, job.blockSize, block);
                    // Added before the block counts as done, so the launching thread reads the complete sum
                    job.workTicks.fetch_add(static_cast<int64_t>(mach_absolute_time() - start), std::memory_order_relaxed);
                    job.doneBlocks.fetch_add(1, std::memory_order_release);
                }
            }

            void workerLoop()
            {
                uint64_t seenGeneration = 0;
                while (true) {
                    // Kernels follow each other closely; spin a while before sleeping
                    for (int spins = 0; _generation.load(std::memory_order_acquire) == seenGeneration && spins < 20000; ++spins) {
                        if (spins < 2000) {
                            __builtin_arm_yield();
                        } else {
                            std::this_thread::yield();
                        }
                    }
                    std::shared_ptr<Job> job;
                    {
                        std::unique_lock lock(_mutex);
                        if (_generation.load(std::memory_order_relaxed) == seenGeneration) {
                            ++_numSleeping;
                            _wakeup.wait(lock, [&] { return _generation.load(std::memory_order_relaxed) != seenGeneration; });
                            --_numSleeping;
                        }
                        seenGeneration = _generation.load(std::memory_order_relaxed);
                        if (_shutdown) {
                            return;
                        }
                        job = _currentJob;
                    }
                    if (job) {
                        _insideLaunch = true;
                        processBlocks(*job);
                        _insideLaunch = false;
                    }
                }
            }

            std::vector<std::thread> _threads;
            std::mutex _launchMutex;
            std::mutex _mutex;
            std::condition_variable _wakeup;
            std::atomic<uint64_t> _generation{0};
            int _numSleeping = 0;
            bool _shutdown = false;
            std::shared_ptr<Job> _currentJob;
            std::mutex _statsMutex;
            std::unordered_map<void const*, KernelStats> _stats;

            static thread_local bool _insideLaunch;
        };

        thread_local bool Pool::_insideLaunch = false;
    }

    ThreadContext& currentThread()
    {
        return *tl_worker.currentThread;
    }

    BlockContext& currentBlock()
    {
        return tl_worker.block;
    }

    void syncBlock()
    {
        tl_worker.syncBlock();
    }

    void syncTile(unsigned int tileBase, unsigned int tileCount)
    {
        tl_worker.syncTile(tileBase, tileCount);
    }

    void* exchangeSlot(unsigned int flatRank)
    {
        return tl_worker.exchangeSlot(flatRank);
    }

    void yieldThread()
    {
        tl_worker.yieldThread();
    }

    int numWorkers()
    {
        return Pool::get().numWorkers();
    }

    // ---- streams and graphs ----

    struct Graph
    {
        std::vector<std::function<void()>> operations;
    };

    struct GraphExec
    {
        std::vector<std::function<void()>> operations;
    };

    struct Stream
    {
        Graph* capture = nullptr;
    };

    struct ExternalMemory
    {};

    // The device executes one operation at a time, whichever host thread issues it. CUDA's legacy default stream, with which
    // the engine's blocking streams synchronize, gives the same order on the GPU: a copy from the GUI thread waits for the
    // kernels of the simulation thread, and a kernel waits for running copies.
    std::recursive_mutex& deviceMutex()
    {
        static std::recursive_mutex result;
        return result;
    }

    // Runs a CPU operation after the queued GPU dispatches, which it may depend on
    void recordOrRun(Stream* stream, std::function<void()> operation)
    {
        if (stream != nullptr && stream->capture != nullptr) {
            stream->capture->operations.emplace_back(std::move(operation));
        } else {
            std::lock_guard lock(deviceMutex());
            metal::synchronize();
            operation();
        }
    }

    // Queues GPU dispatches without waiting for the ones before, which run in order on the GPU anyway
    void recordOrRunOnGpu(Stream* stream, std::function<void()> operation)
    {
        if (stream != nullptr && stream->capture != nullptr) {
            stream->capture->operations.emplace_back(std::move(operation));
        } else {
            std::lock_guard lock(deviceMutex());
            operation();
        }
    }

    void copyInDeviceOrder(void* target, void const* source, size_t size)
    {
        std::lock_guard lock(deviceMutex());
        metal::synchronize();
        if (size > 0) {
            std::memmove(target, source, size);
        }
    }

    void launch(Stream* stream, void const* kernelKey, dim3 gridSize, dim3 blockSize, std::function<void()> body)
    {
        recordOrRun(stream, [kernelKey, gridSize, blockSize, body = std::move(body)] { Pool::get().run(kernelKey, gridSize, blockSize, body); });
    }
}

namespace
{
    thread_local cudaError_t tl_lastError = cudaSuccess;

    uint64_t physicalMemory()
    {
        uint64_t result = 0;
        size_t size = sizeof(result);
        sysctlbyname("hw.memsize", &result, &size, nullptr, 0);
        return result;
    }

    std::atomic<uint64_t> g_allocatedBytes{0};
}

cudaError_t cudaGetDeviceCount(int* count)
{
    *count = 1;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device)
{
    if (device != 0) {
        return cudaErrorInvalidDevice;
    }
    std::memset(prop, 0, sizeof(*prop));
    char brand[200] = {};
    size_t size = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) != 0) {
        std::strcpy(brand, "Apple Silicon");
    }
    std::snprintf(prop->name, sizeof(prop->name), "%s (%d CPU cores)", brand, alien_apple::numWorkers());
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "arm64");
    std::memcpy(prop->uuid.bytes, "alien-apple-cpu0", 16);
    prop->totalGlobalMem = physicalMemory();
    prop->sharedMemPerBlock = 48 * 1024;
    prop->regsPerBlock = 65536;
    prop->warpSize = warpSize;
    prop->maxThreadsPerBlock = 1024;
    // Reported as compute capability 7.5, the engine's minimum, since the CPU provides every feature the kernels use
    prop->major = 7;
    prop->minor = 5;
    prop->multiProcessorCount = alien_apple::numWorkers();
    prop->integrated = 1;
    prop->maxThreadsPerMultiProcessor = 1024;
    prop->maxBlocksPerMultiProcessor = 16;
    prop->regsPerMultiprocessor = 65536;
    prop->sharedMemPerMultiprocessor = 64 * 1024;
    prop->reservedSharedMemPerBlock = 0;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device)
{
    return device == 0 ? cudaSuccess : cudaErrorInvalidDevice;
}

cudaError_t cudaGetDevice(int* device)
{
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize()
{
    std::lock_guard lock(alien_apple::deviceMutex());
    alien_apple::metal::synchronize();
    return cudaSuccess;
}

cudaError_t cudaDeviceReset()
{
    return cudaSuccess;
}

cudaError_t cudaGetLastError()
{
    auto result = tl_lastError;
    tl_lastError = cudaSuccess;
    return result;
}

cudaError_t cudaPeekAtLastError()
{
    return tl_lastError;
}

char const* cudaGetErrorName(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:
        return "cudaSuccess";
    case cudaErrorMemoryAllocation:
        return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidValue:
        return "cudaErrorInvalidValue";
    case cudaErrorInvalidDevice:
        return "cudaErrorInvalidDevice";
    case cudaErrorNotSupported:
        return "cudaErrorNotSupported";
    default:
        return "cudaError";
    }
}

char const* cudaGetErrorString(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:
        return "no error";
    case cudaErrorMemoryAllocation:
        return "out of memory";
    case cudaErrorInvalidValue:
        return "invalid argument";
    case cudaErrorInvalidDevice:
        return "invalid device ordinal";
    case cudaErrorNotSupported:
        return "operation not supported";
    default:
        return "unknown error";
    }
}

cudaError_t cudaMemGetInfo(size_t* freeMemory, size_t* totalMemory)
{
    auto const total = physicalMemory();
    auto const allocated = g_allocatedBytes.load();
    *totalMemory = total;
    // Leave half of the memory to the system and the other processes
    *freeMemory = total / 2 > allocated ? total / 2 - allocated : 0;
    return cudaSuccess;
}

namespace
{
    // Device memory: one reserved address range, so that a single Metal buffer covers all of it (see metal_backend.h).
    // Only touched pages are committed. Blocks are handed out first fit and merged with their neighbors when freed.
    class Arena
    {
    public:
        static Arena& get()
        {
            static Arena instance;
            return instance;
        }

        void* allocate(size_t size)
        {
            size = (size + Alignment - 1) / Alignment * Alignment;
            if (size == 0) {
                size = Alignment;
            }
            std::lock_guard lock(_mutex);
            for (auto it = _freeBlocks.begin(); it != _freeBlocks.end(); ++it) {
                auto [offset, blockSize] = *it;
                if (blockSize < size) {
                    continue;
                }
                _freeBlocks.erase(it);
                if (blockSize > size) {
                    _freeBlocks.emplace(offset + size, blockSize - size);
                }
                _usedBlocks.emplace(offset, size);
                return _base + offset;
            }
            return nullptr;
        }

        // Returns the size of the freed block
        size_t free(void* pointer)
        {
            std::lock_guard lock(_mutex);
            auto offset = static_cast<size_t>(static_cast<char*>(pointer) - _base);
            auto used = _usedBlocks.find(offset);
            if (used == _usedBlocks.end()) {
                fprintf(stderr, "alien apple runtime: cudaFree of memory not from cudaMalloc\n");
                abort();
            }
            auto size = used->second;
            _usedBlocks.erase(used);

            // The pages go back to the system; a later allocation gets zeroed pages again
            madvise(_base + offset, size, MADV_FREE);

            auto [it, inserted] = _freeBlocks.emplace(offset, size);
            if (auto next = std::next(it); next != _freeBlocks.end() && it->first + it->second == next->first) {
                it->second += next->second;
                _freeBlocks.erase(next);
            }
            if (it != _freeBlocks.begin()) {
                if (auto previous = std::prev(it); previous->first + previous->second == it->first) {
                    previous->second += it->second;
                    _freeBlocks.erase(it);
                }
            }
            return size;
        }

    private:
        static size_t constexpr Alignment = 256;

        Arena()
        {
            // A third of the physical memory, as far as one Metal buffer may cover it
            _size = std::max<size_t>(size_t(4) << 30, physicalMemory() / 3);
            _size = std::min<size_t>(_size, size_t(28) << 30);
            auto arenaSetting = getenv("ALIEN_METAL_ARENA");
            if (arenaSetting == nullptr || std::strcmp(arenaSetting, "mmap") != 0) {
                _base = static_cast<char*>(alien_apple::metal::allocateArena(_size));
            }
            if (_base == nullptr) {
                auto mapping = mmap(nullptr, _size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (mapping == MAP_FAILED) {
                    fprintf(stderr, "alien apple runtime: could not reserve %zu bytes of device memory\n", _size);
                    abort();
                }
                _base = static_cast<char*>(mapping);
                alien_apple::metal::registerArena(_base, _size);
            }
            _freeBlocks.emplace(0, _size);
        }

        std::mutex _mutex;
        char* _base = nullptr;
        size_t _size = 0;
        std::map<size_t, size_t> _freeBlocks;  // offset -> size
        std::unordered_map<size_t, size_t> _usedBlocks;
    };
}

cudaError_t cudaMalloc(void** pointer, size_t size)
{
    *pointer = Arena::get().allocate(size);
    if (*pointer == nullptr) {
        tl_lastError = cudaErrorMemoryAllocation;
        return cudaErrorMemoryAllocation;
    }
    g_allocatedBytes += (size + 255) / 256 * 256;
    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer)
{
    if (pointer == nullptr) {
        return cudaSuccess;
    }
    // Like on the GPU, freeing waits for the running operations, which may still use the memory
    std::lock_guard lock(alien_apple::deviceMutex());
    alien_apple::metal::synchronize();
    g_allocatedBytes -= Arena::get().free(pointer);
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* target, void const* source, size_t size, cudaMemcpyKind)
{
    alien_apple::copyInDeviceOrder(target, source, size);
    return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void* target, void const* source, size_t size, cudaMemcpyKind kind, cudaStream_t stream)
{
    alien_apple::recordOrRun(stream, [=] { cudaMemcpy(target, source, size, kind); });
    return cudaSuccess;
}

cudaError_t cudaMemset(void* target, int value, size_t size)
{
    std::lock_guard lock(alien_apple::deviceMutex());
    alien_apple::metal::synchronize();
    if (size > 0) {
        std::memset(target, value, size);
    }
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void* target, int value, size_t size, cudaStream_t stream)
{
    alien_apple::recordOrRun(stream, [=] { cudaMemset(target, value, size); });
    return cudaSuccess;
}

cudaError_t cudaMemset2D(void* target, size_t pitch, int value, size_t width, size_t height)
{
    std::lock_guard lock(alien_apple::deviceMutex());
    alien_apple::metal::synchronize();
    auto row = static_cast<char*>(target);
    for (size_t y = 0; y < height; ++y, row += pitch) {
        std::memset(row, value, width);
    }
    return cudaSuccess;
}

cudaError_t cudaStreamCreate(cudaStream_t* stream)
{
    *stream = new alien_apple::Stream();
    return cudaSuccess;
}

cudaError_t cudaStreamDestroy(cudaStream_t stream)
{
    delete stream;
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t)
{
    std::lock_guard lock(alien_apple::deviceMutex());
    alien_apple::metal::synchronize();
    return cudaSuccess;
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode)
{
    if (stream == nullptr || stream->capture != nullptr) {
        return cudaErrorStreamCaptureUnsupported;
    }
    stream->capture = new alien_apple::Graph();
    return cudaSuccess;
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph)
{
    if (stream == nullptr || stream->capture == nullptr) {
        return cudaErrorStreamCaptureUnsupported;
    }
    *graph = stream->capture;
    stream->capture = nullptr;
    return cudaSuccess;
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* graphExec, cudaGraph_t graph, void*, void*, size_t)
{
    *graphExec = new alien_apple::GraphExec{graph->operations};
    return cudaSuccess;
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* graphExec, cudaGraph_t graph, unsigned long long)
{
    return cudaGraphInstantiate(graphExec, graph, nullptr, nullptr, 0);
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream)
{
    // A graph runs as a whole before operations of other host threads, as on the GPU
    std::lock_guard lock(alien_apple::deviceMutex());
    for (auto const& operation : graphExec->operations) {
        alien_apple::recordOrRun(stream, operation);
    }
    return cudaSuccess;
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph)
{
    delete graph;
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec)
{
    delete graphExec;
    return cudaSuccess;
}

cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* memory, cudaExternalMemoryHandleDesc const*)
{
    *memory = nullptr;
    return cudaErrorNotSupported;
}

cudaError_t cudaExternalMemoryGetMappedBuffer(void** pointer, cudaExternalMemory_t, cudaExternalMemoryBufferDesc const*)
{
    *pointer = nullptr;
    return cudaErrorNotSupported;
}

cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t)
{
    return cudaSuccess;
}
