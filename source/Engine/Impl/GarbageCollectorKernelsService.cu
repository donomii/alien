#include "GarbageCollectorKernelsService.cuh"

#include <Engine/Impl/Kernels/DebugKernels.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>

#if defined(ALIEN_APPLE)
#include <algorithm>
#include <utility>
#include <vector>

namespace
{
    // On the Apple build, device memory is host memory and the kernels run on the CPU cores or as Metal kernels. Both
    // access objects through pointers, and objects that lie close together in the world are processed together (grid
    // scans, connections, partitions of the object array). Copying the objects in the order of a Z-order curve over their
    // positions makes those accesses mostly sequential.
    auto constexpr SpatialCompactionInterval = 200;

    uint32_t spreadBits(uint32_t value)
    {
        value &= 0xffff;
        value = (value | (value << 8)) & 0x00ff00ff;
        value = (value | (value << 4)) & 0x0f0f0f0f;
        value = (value | (value << 2)) & 0x33333333;
        value = (value | (value << 1)) & 0x55555555;
        return value;
    }

    uint32_t zOrderKey(float2 const& pos)
    {
        auto x = static_cast<uint32_t>(std::max(0, floorInt(pos.x)));
        auto y = static_cast<uint32_t>(std::max(0, floorInt(pos.y)));
        return spreadBits(x) | (spreadBits(y) << 1);
    }

    // Replaces cudaCleanupCellsStep1: sorts the object pointers by the Z-order key and copies the objects in that order to
    // one block of the new heap. Like cudaCleanupCellsStep1, it leaves the offset of the copy in tempValue1 of the old
    // object for cudaCleanupCellsStep2, which redirects the connections.
    void copyObjectsInSpatialOrder(SimulationData const& data)
    {
        auto& objects = const_cast<SimulationData&>(data).entities.objects;
        auto& newHeap = const_cast<SimulationData&>(data).tempEntities.heap;
        auto numObjects = objects.getNumEntries();
        if (numObjects == 0) {
            return;
        }
        auto objectArray = objects.getArray();

        std::vector<std::pair<uint32_t, Object*>> keyedObjects(numObjects);
        for (uint64_t i = 0; i < numObjects; ++i) {
            keyedObjects[i] = {zOrderKey(objectArray[i]->pos), objectArray[i]};
        }
        std::sort(keyedObjects.begin(), keyedObjects.end(), [](auto const& a, auto const& b) { return a.first < b.first; });

        auto newObjects = newHeap.getTypedSubArray<Object>(numObjects);
        auto newHeapStart = newHeap.getArray();
        for (uint64_t i = 0; i < numObjects; ++i) {
            auto object = keyedObjects[i].second;
            auto newObject = &newObjects[i];
            *newObject = *object;
            object->tempValue1.as_uint64 = reinterpret_cast<uint8_t*>(newObject) - newHeapStart;
            objectArray[i] = newObject;
        }
    }
}
#endif

void GarbageCollectorKernelsService::init()
{
    CudaMemoryManager::getInstance().acquireMemory<bool>(1, _cudaBool);
}

void GarbageCollectorKernelsService::shutdown()
{
    CudaMemoryManager::getInstance().freeMemory(_cudaBool);
}

void GarbageCollectorKernelsService::cleanupAfterTimestep(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaCleanupGrids), LaunchConfig{launchSettings.numBlocks, 8}, data);

    launchKernelOnDefaultStream(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Energy*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.energies, data.tempEntities.energies);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Object*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.objects);
    launchKernelOnDefaultStream(KERNEL(cudaSwapPointerArrays), LaunchConfig{1, 1}, data);

    launchKernelOnDefaultStream(KERNEL(cudaCheckIfCleanupIsNecessary), LaunchConfig{1, 1}, data, _cudaBool);
    cudaDeviceSynchronize();
    auto cleanup = copyToHost(_cudaBool);
#if defined(ALIEN_APPLE)
    // The first time step compacts as well, so that a loaded simulation starts in spatial order. ALIEN_SPATIAL_COMPACTION=0
    // switches it off, for comparisons.
    static bool const spatialCompaction = getenv("ALIEN_SPATIAL_COMPACTION") == nullptr || std::string(getenv("ALIEN_SPATIAL_COMPACTION")) != "0";
    if (spatialCompaction && _timestepsSinceSpatialCompaction++ % SpatialCompactionInterval == 0) {
        cleanup = true;
    }
#endif
    if (cleanup) {
        launchKernelOnDefaultStream(KERNEL(cudaPrepareHeapForCleanup), LaunchConfig{1, 1}, data);
        launchKernelOnDefaultStream(KERNEL(cudaCleanupParticles), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.energies, data.tempEntities.heap);
        launchKernelOnDefaultStream(KERNEL(cudaPrepareCleanupCreaturesAndGenomes), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects);
        launchKernelOnDefaultStream(KERNEL(cudaCleanupGenomesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
        launchKernelOnDefaultStream(KERNEL(cudacudaCleanupGenomesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
        launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
        launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
#if defined(ALIEN_APPLE)
        alien_apple::recordOrRun(nullptr, [data] { copyObjectsInSpatialOrder(data); });
#else
        launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
#endif
        launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
        launchKernelOnDefaultStream(
            KERNEL(cudaCleanupDependentCellData), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
        launchKernelOnDefaultStream(KERNEL(cudaSwapHeaps), LaunchConfig{1, 1}, data);
    }
}

void GarbageCollectorKernelsService::launchCleanupForPreviewInGraph(cudaStream_t stream, int numBlocks, SimulationData const& data)
{
    launchKernel(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, stream, data);
    ;
    launchKernel(KERNEL(cudaCleanupPointerArray<Energy*>), LaunchConfig{numBlocks, 8}, stream, data.entities.energies, data.tempEntities.energies);
    ;
    launchKernel(KERNEL(cudaCleanupPointerArray<Object*>), LaunchConfig{numBlocks, 8}, stream, data.entities.objects, data.tempEntities.objects);
    ;
    launchKernel(KERNEL(cudaSwapPointerArrays), LaunchConfig{1, 1}, stream, data);
    ;
    launchKernel(KERNEL(cudaCleanupGrids), LaunchConfig{numBlocks, 8}, stream, data);
    ;
}


void GarbageCollectorKernelsService::cleanupAfterDataManipulation(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Energy*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.energies, data.tempEntities.energies);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Object*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.objects);
    launchKernelOnDefaultStream(KERNEL(cudaSwapPointerArrays), LaunchConfig{1, 1}, data);

    launchKernelOnDefaultStream(KERNEL(cudaPrepareHeapForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupParticles), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.energies, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaPrepareCleanupCreaturesAndGenomes), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupGenomesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudacudaCleanupGenomesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupDependentCellData), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaSwapHeaps), LaunchConfig{1, 1}, data);
}

void GarbageCollectorKernelsService::copyArrays(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Energy*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.energies, data.tempEntities.energies);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupPointerArray<Object*>), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.objects);

    launchKernelOnDefaultStream(KERNEL(cudaPrepareHeapForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupParticles), LaunchConfig{launchSettings.numBlocks, 8}, data.tempEntities.energies, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaPrepareCleanupCreaturesAndGenomes), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupGenomesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudacudaCleanupGenomesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCreaturesStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.entities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep1), LaunchConfig{launchSettings.numBlocks, 8}, data.tempEntities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupCellsStep2), LaunchConfig{launchSettings.numBlocks, 8}, data.tempEntities.objects, data.tempEntities.heap);
    launchKernelOnDefaultStream(
        KERNEL(cudaCleanupDependentCellData), LaunchConfig{launchSettings.numBlocks, 8}, data.tempEntities.objects, data.tempEntities.heap);
}

void GarbageCollectorKernelsService::swapArrays(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaSwapPointerArrays), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaSwapHeaps), LaunchConfig{1, 1}, data);
}
