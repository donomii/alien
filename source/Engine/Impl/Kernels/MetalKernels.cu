// Kernels of the Apple build that run on the GPU through Metal (see external/apple/metal_backend.h).
//
// They work in place on the engine's memory: the host passes the CPU addresses of the data and the layout of the
// structures, the Metal kernels add the CPU-to-GPU delta when they dereference. Each Metal kernel computes the same as
// its CUDA counterpart with one thread per object (FLUID_LANES == 1).

#if defined(ALIEN_APPLE)

#include <cstddef>

#include <metal_backend.h>

#include <Engine/Interface/PerlinNoiseSource.h>

#include "ConstantMemory.cuh"
#include "ForceFieldKernels.cuh"
#include "KernelLauncher.cuh"
#include "SimulationData.cuh"
#include "SimulationKernels.cuh"

namespace
{
    // Identical in the Metal source below: 8-byte fields first, then 4-byte fields, no implicit padding
    struct MetalLayer
    {
        float value;
        float posX;
        float posY;
        int shape;
        float coreRadius;
        float fadeoutRadius;
        float opacity;
        float coreRectX;
        float coreRectY;
        int enabled;
    };
    static_assert(sizeof(MetalLayer) == 40);

    struct MetalFluidArgs
    {
        int64_t cpuToGpu;
        uint64_t objects;          // Object** array
        uint64_t records;          // LightObject array
        uint64_t mapHead;          // int array
        uint64_t operations;       // StructuralOperation array
        uint64_t numOperations;    // int*
        int operationCapacity;
        uint32_t numObjects;

        int worldSizeX;
        int worldSizeY;
        float worldSizeFloatX;
        float worldSizeFloatY;
        float invWorldSizeX;
        float invWorldSizeY;

        float smoothingLength;
        float pressureStrength;
        float viscosityStrength;
        float minObjectDistance;
        float fusionVelocity;
        int numLayers;

        // Object
        int objPos, objVel, objDensity, objType, objNumConnections, objFlags, objTemp1, objTemp2, objConnections, connectionStride;
        int objCellCreature, objCellConstructionId, creatureId;
        // LightObject
        int recordStride, recPos, recVel, recDensity, recType, recSelf, recNext, recNumConnections, recFlags;
        // StructuralOperation
        int operationStride, opType, opAddTokens, opObject, opOtherObject, opTypeAddConnectionPair;

        int typeSolid, typeFluid, typeCell;
        int maxObjectConnections;
        int padding;

        MetalLayer layers[MAX_LAYERS];
    };
    static_assert(sizeof(MetalFluidArgs) % 8 == 0);
    static_assert(sizeof(LightObject) == 40);

    struct MetalForceField
    {
        int type;  // ForceField_None if the layer has no enabled force field
        float posX;
        float posY;
        int orientation;
        float radialStrength;
        float radialDriftAngle;
        float centralStrength;
        float linearAngle;
        float linearStrength;
        float perlinStrength;
        float perlinSpatialSize;
        float perlinTemporalSize;
    };
    static_assert(sizeof(MetalForceField) == 48);

    struct MetalForceFieldArgs
    {
        int64_t cpuToGpu;
        uint64_t objects;   // Object** array
        uint64_t energies;  // Energy** array
        uint64_t timestep;
        uint32_t numObjects;
        uint32_t numEnergies;

        int worldSizeX;
        int worldSizeY;
        float worldSizeFloatX;
        float worldSizeFloatY;
        float invWorldSizeX;
        float invWorldSizeY;
        int numLayers;

        int objPos, objVel, objType, objFlags;
        int energyPos, energyVel;
        int typeSolid, typeFluid;
        int padding;

        MetalLayer layers[MAX_LAYERS];  // for the blending weights; value and enabled are unused
        MetalForceField forceFields[MAX_LAYERS];
    };
    static_assert(sizeof(MetalForceFieldArgs) % 8 == 0);

    // Arguments of the per-object physics kernels (connection forces, Verlet integration, tearing, friction)
    struct MetalPhysicsArgs
    {
        int64_t cpuToGpu;
        uint64_t objects;        // Object** array
        uint64_t operations;     // StructuralOperation array
        uint64_t numOperations;  // int*
        int operationCapacity;
        uint32_t numObjects;

        int worldSizeX;
        int worldSizeY;
        float worldSizeFloatX;
        float worldSizeFloatY;
        float invWorldSizeX;
        float invWorldSizeY;

        float timestepSize;
        float friction;
        int numLayers;
        int calcAngularForces;
        float maxBindingDistance[MAX_COLORS];

        int objPos, objVel, objStiffness, objNumConnections, objFlags, objColor, objTemp1, objTemp2;
        int objConnections, connectionStride, connectionDistance, connectionAngle;
        int operationStride, opType, opObject1, opObject2, opTypeDelConnection;
        int padding;

        MetalLayer layers[MAX_LAYERS];  // value and enabled: friction
    };
    static_assert(sizeof(MetalPhysicsArgs) % 8 == 0);

    char const* const MetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant float NearZero = 1.0e-4f;
constant float Pi = 3.14159265358979f;
constant float RadToDeg = 57.295779513f;
constant int MaxFixedObjectsForCollision = 10;
constant int MaxLayers = 20;

struct MetalLayer
{
    float value;
    float posX;
    float posY;
    int shape;
    float coreRadius;
    float fadeoutRadius;
    float opacity;
    float coreRectX;
    float coreRectY;
    int enabled;
};

struct MetalFluidArgs
{
    long cpuToGpu;
    ulong objects;
    ulong records;
    ulong mapHead;
    ulong operations;
    ulong numOperations;
    int operationCapacity;
    uint numObjects;

    int worldSizeX;
    int worldSizeY;
    float worldSizeFloatX;
    float worldSizeFloatY;
    float invWorldSizeX;
    float invWorldSizeY;

    float smoothingLength;
    float pressureStrength;
    float viscosityStrength;
    float minObjectDistance;
    float fusionVelocity;
    int numLayers;

    int objPos, objVel, objDensity, objType, objNumConnections, objFlags, objTemp1, objTemp2, objConnections, connectionStride;
    int objCellCreature, objCellConstructionId, creatureId;
    int recordStride, recPos, recVel, recDensity, recType, recSelf, recNext, recNumConnections, recFlags;
    int operationStride, opType, opAddTokens, opObject, opOtherObject, opTypeAddConnectionPair;

    int typeSolid, typeFluid, typeCell;
    int maxObjectConnections;
    int padding;

    MetalLayer layers[MaxLayers];
};

// Engine data is addressed by CPU addresses
template <typename T, typename Args>
inline device T& at(constant Args& a, ulong address)
{
    return *reinterpret_cast<device T*>(address + ulong(a.cpuToGpu));
}

inline int floorInt(float v)
{
    return int(floor(v));
}

inline float vectorLength(float2 v)
{
    return sqrt(v.x * v.x + v.y * v.y);
}

inline int wrapCoordinate(int value, int size)
{
    if (value < 0) {
        value += size;
        return value >= 0 ? value : ((value % size) + size) % size;
    }
    if (value >= size) {
        value -= size;
        return value < size ? value : value % size;
    }
    return value;
}

inline int2 correctPosition(constant MetalFluidArgs& a, int2 pos)
{
    return int2(wrapCoordinate(pos.x, a.worldSizeX), wrapCoordinate(pos.y, a.worldSizeY));
}

inline float wrapDisplacement(float disp, float size, float invSize)
{
    return fma(-size, rint(disp * invSize), disp);
}

template <typename Args>
inline float2 correctedDirection(constant Args& a, float2 disp)
{
    return float2(wrapDisplacement(disp.x, a.worldSizeFloatX, a.invWorldSizeX), wrapDisplacement(disp.y, a.worldSizeFloatY, a.invWorldSizeY));
}

inline float calcKernel(float q)
{
    float result;
    if (q < 1) {
        result = 2.0f / 3.0f - q * q + 0.5f * q * q * q;
    } else if (q < 2) {
        result = 2.0f - q;
        result = result * result * result / 6;
    } else {
        result = 0;
    }
    return result * (3.0f / (2.0f * Pi));
}

inline float calcKernel_d(float q)
{
    float result;
    if (q < 1) {
        result = -2 * q + 3.0f / 2.0f * q * q;
    } else if (q < 2) {
        result = -0.5f * (2.0f - q) * (2.0f - q);
    } else {
        result = 0;
    }
    return result * (3.0f / (2.0f * Pi));
}

inline bool isCellInRange(float2 pos, int cellPosX, int cellPosY, float cutoffSquared)
{
    float deltaX = fmax(fmax(float(cellPosX) - pos.x, pos.x - float(cellPosX + 1)), 0.0f);
    float deltaY = fmax(fmax(float(cellPosY) - pos.y, pos.y - float(cellPosY + 1)), 0.0f);
    return deltaX * deltaX + deltaY * deltaY <= cutoffSquared;
}

inline int2 calcScanPos(int2 scanOrigin, int scanIndex, int scanLength, float invScanLength)
{
    int row = int(float(scanIndex) * invScanLength);
    int column = scanIndex - row * scanLength;
    if (column < 0) {
        --row;
        column += scanLength;
    } else if (column >= scanLength) {
        ++row;
        column -= scanLength;
    }
    return int2(scanOrigin.x + column, scanOrigin.y + row);
}

inline float massForSPH(constant MetalFluidArgs& a, int type)
{
    if (type == a.typeFluid) {
        return 0.1f;
    } else if (type == a.typeSolid) {
        return 2.0f;
    } else {
        return 1.0f;
    }
}

inline float angleOfVector(float2 v)
{
    float lengthOfVector = vectorLength(v);
    if (lengthOfVector < NearZero) {
        return 0;
    }
    float normalizedVy = -v.y / lengthOfVector;
    normalizedVy = max(-1.0f, min(1.0f, normalizedVy));
    float angleSin = asin(normalizedVy) * RadToDeg;
    if (v.x >= 0.0f) {
        return 90.0f - angleSin;
    } else {
        return angleSin + 270.0f;
    }
}

inline bool isAngleInBetween(float angle1, float angle2, float angleBetweenCandidate)
{
    if (angle1 == angle2 && angle1 != angleBetweenCandidate) {
        return false;
    }
    if (angleBetweenCandidate < angle1) {
        angleBetweenCandidate += 360.0f;
        angle2 += 360.0f;
    }
    if (angle2 < angleBetweenCandidate) {
        angle2 += 360.0f;
    }
    return angle2 - angle1 < 360.0f;
}

inline float layerWeight(constant MetalLayer& layer, float2 delta)
{
    if (layer.shape == 1) {  // LayerShapeType_Rectangular
        if (abs(delta.x) > layer.coreRectX / 2 || abs(delta.y) > layer.coreRectY / 2) {
            float2 distanceFromRect = float2(max(0.0f, abs(delta.x) - layer.coreRectX / 2), max(0.0f, abs(delta.y) - layer.coreRectY / 2));
            return min(1.0f, 1.0f - layer.opacity + vectorLength(distanceFromRect) / (layer.fadeoutRadius + 1));
        }
        return 1.0f - layer.opacity;
    }
    float distance = vectorLength(delta);
    float fadeoutRadius = layer.fadeoutRadius + 1;
    return distance < layer.coreRadius ? 1.0f - layer.opacity : min(1.0f, 1.0f - layer.opacity + (distance - layer.coreRadius) / fadeoutRadius);
}

inline float fusionVelocity(constant MetalFluidArgs& a, float2 worldPos)
{
    float result = a.fusionVelocity;
    for (int i = 0; i < a.numLayers; ++i) {
        constant MetalLayer& layer = a.layers[i];
        if (layer.enabled != 0) {
            float2 delta = correctedDirection(a, float2(layer.posX, layer.posY) - worldPos);
            float weight = layerWeight(layer, delta);
            result = result * weight + layer.value * (1.0f - weight);
        }
    }
    return result;
}

inline ulong connectedObject(constant MetalFluidArgs& a, ulong object, int index)
{
    return at<ulong>(a, object + ulong(a.objConnections + index * a.connectionStride));
}

inline bool isSameCreature(constant MetalFluidArgs& a, ulong object, ulong otherObject)
{
    ulong creature = at<ulong>(a, object + ulong(a.objCellCreature));
    ulong otherCreature = at<ulong>(a, otherObject + ulong(a.objCellCreature));
    return at<ulong>(a, otherCreature + ulong(a.creatureId)) == at<ulong>(a, creature + ulong(a.creatureId));
}

inline void scheduleAddConnectionPair(constant MetalFluidArgs& a, ulong object, int objectType, ulong otherObject, int otherType)
{
    if (objectType == a.typeFluid || otherType == a.typeFluid) {
        return;
    }
    device atomic_int* numOperations = reinterpret_cast<device atomic_int*>(a.numOperations + ulong(a.cpuToGpu));
    int index = atomic_fetch_add_explicit(numOperations, 1, memory_order_relaxed);
    if (index < a.operationCapacity) {
        ulong operation = a.operations + ulong(index) * ulong(a.operationStride);
        at<uchar>(a, operation + ulong(a.opType)) = uchar(a.opTypeAddConnectionPair);
        at<bool>(a, operation + ulong(a.opAddTokens)) = false;
        at<ulong>(a, operation + ulong(a.opObject)) = object;
        at<ulong>(a, operation + ulong(a.opOtherObject)) = otherObject;
    } else {
        atomic_fetch_sub_explicit(numOperations, 1, memory_order_relaxed);
    }
}

kernel void calcFluidForces(constant MetalFluidArgs& a [[buffer(0)]], uint objectIndex [[thread_position_in_grid]])
{
    if (objectIndex >= a.numObjects) {
        return;
    }
    ulong object = at<ulong>(a, a.objects + ulong(objectIndex) * 8);

    float2 objectPos = at<float2>(a, object + ulong(a.objPos));
    float2 objectVel = at<float2>(a, object + ulong(a.objVel));
    float objectDensity = at<float>(a, object + ulong(a.objDensity));
    int objectType = at<int>(a, object + ulong(a.objType));
    int objectNumConnections = int(at<uchar>(a, object + ulong(a.objNumConnections)));
    uchar objectFlags = at<uchar>(a, object + ulong(a.objFlags));
    bool objectIsStatic = (objectFlags & 1) != 0;
    int objectDetached = (objectFlags >> 1) & 1;
    bool objectIsSticky = (objectFlags & 4) != 0;

    bool isObjectFluid = objectType == a.typeFluid;
    float smoothingLength = isObjectFluid ? a.smoothingLength * 2.0f : a.smoothingLength;
    float cellFusionVelocity = fusionVelocity(a, objectPos);

    ulong fixedCells[MaxFixedObjectsForCollision];
    int numFixedObjects = 0;

    float2 localF_pressure = float2(0, 0);
    float2 localF_viscosity = float2(0, 0);
    float2 localCellPosDelta = float2(0, 0);
    float localDensity = 0;

    int radiusInt = int(ceil(smoothingLength * 2));
    int scanLength = radiusInt * 2 + 1;
    int2 scanOrigin = int2(floorInt(objectPos.x) - radiusInt, floorInt(objectPos.y) - radiusInt);
    float cutoffSquared = smoothingLength * smoothingLength * 4;
    float cutoff = smoothingLength * 2;
    float invScanLength = 1.0f / float(scanLength);

    for (int scanIndex = 0; scanIndex < scanLength * scanLength; ++scanIndex) {
        int2 scanPos = calcScanPos(scanOrigin, scanIndex, scanLength, invScanLength);
        if (!isCellInRange(objectPos, scanPos.x, scanPos.y, cutoffSquared)) {
            continue;
        }
        scanPos = correctPosition(a, scanPos);
        int otherIndex = at<int>(a, a.mapHead + ulong(scanPos.x + scanPos.y * a.worldSizeX) * 4);
        for (int level = 0; level < MaxFixedObjectsForCollision; ++level) {
            if (otherIndex < 0) {
                break;
            }
            ulong record = a.records + ulong(otherIndex) * ulong(a.recordStride);
            float2 otherPos = at<float2>(a, record + ulong(a.recPos));
            float2 otherVel = at<float2>(a, record + ulong(a.recVel));
            float otherDensity = at<float>(a, record + ulong(a.recDensity));
            int otherType = at<int>(a, record + ulong(a.recType));
            ulong otherSelf = at<ulong>(a, record + ulong(a.recSelf));
            int otherNumConnections = int(at<uchar>(a, record + ulong(a.recNumConnections)));
            uchar otherFlags = at<uchar>(a, record + ulong(a.recFlags));
            otherIndex = at<int>(a, record + ulong(a.recNext));

            if ((isObjectFluid && otherType == a.typeFluid) || (!isObjectFluid && otherType != a.typeFluid)) {
                float2 posDelta = correctedDirection(a, objectPos - otherPos);
                float adaptedDistance = vectorLength(posDelta);
                float origDistance = adaptedDistance;
                if ((objectNumConnections < 3 || otherNumConnections < 3) && objectType == a.typeCell && otherType == a.typeCell
                    && isSameCreature(a, object, otherSelf)
                    && at<ushort>(a, object + ulong(a.objCellConstructionId)) != at<ushort>(a, otherSelf + ulong(a.objCellConstructionId))) {
                    adaptedDistance *= 2.0f;
                }
                int otherDetached = (otherFlags >> 1) & 1;
                if (adaptedDistance > cutoff || objectDetached + otherDetached == 1) {
                    continue;
                }

                if ((otherFlags & 1) != 0) {
                    if (numFixedObjects < MaxFixedObjectsForCollision) {
                        fixedCells[numFixedObjects] = otherSelf;
                    }
                    ++numFixedObjects;
                } else {
                    float otherMass = massForSPH(a, otherType);
                    localDensity += otherMass * calcKernel(adaptedDistance / smoothingLength) / (smoothingLength * smoothingLength);

                    if (object != otherSelf) {
                        if (!objectIsStatic && origDistance < a.minObjectDistance) {
                            localCellPosDelta.x += posDelta.x * a.minObjectDistance / 5;
                            localCellPosDelta.y += posDelta.y * a.minObjectDistance / 5;
                        }

                        float2 velDelta = objectVel - otherVel;
                        bool isConnected = false;
                        for (int i = 0; i < objectNumConnections; ++i) {
                            if (connectedObject(a, object, i) == otherSelf) {
                                isConnected = true;
                            }
                        }
                        if (!isConnected) {
                            float factor = objectDensity / max(NearZero, objectDensity * objectDensity) + otherDensity / (otherDensity * otherDensity);
                            if (adaptedDistance > NearZero) {
                                float kernel_d = calcKernel_d(adaptedDistance / smoothingLength) / (smoothingLength * smoothingLength * smoothingLength);
                                float2 F_pressureDelta = posDelta / (-adaptedDistance) * factor * kernel_d * otherMass;
                                localF_pressure += F_pressureDelta;
                                float2 F_viscosityDelta = velDelta / otherDensity * adaptedDistance * kernel_d / (adaptedDistance * adaptedDistance + 0.25f) * otherMass;
                                localF_viscosity += F_viscosityDelta;
                            }
                        }

                        if (vectorLength(velDelta) >= cellFusionVelocity && objectNumConnections < a.maxObjectConnections
                            && otherNumConnections < a.maxObjectConnections && (objectIsSticky || (otherFlags & 4) != 0) && !objectIsStatic) {
                            scheduleAddConnectionPair(a, object, objectType, otherSelf, otherType);
                        }
                    }
                }
            }
        }
    }

    device float2& tempValue1 = at<float2>(a, object + ulong(a.objTemp1));

    // Forces from the closest fixed object
    int numFixed = min(MaxFixedObjectsForCollision, numFixedObjects);
    if (numFixed > 0) {
        ulong closest = 0;
        float closestDistance = 0;
        for (int i = 0; i < numFixed; ++i) {
            ulong fixedCell = fixedCells[i];
            float distance = vectorLength(correctedDirection(a, objectPos - at<float2>(a, fixedCell + ulong(a.objPos))));
            if (closest == 0 || distance < closestDistance) {
                closest = fixedCell;
                closestDistance = distance;
            }
        }
        float2 closestPos = at<float2>(a, closest + ulong(a.objPos));
        float2 closestVel = at<float2>(a, closest + ulong(a.objVel));
        int numConnections = int(at<uchar>(a, closest + ulong(a.objNumConnections)));
        bool connectedToObject = false;
        for (int i = 0; i < numConnections; ++i) {
            if (connectedObject(a, closest, i) == object) {
                connectedToObject = true;
                break;
            }
        }
        if (!connectedToObject) {
            float2 r = float2(0, 0);
            if (numConnections <= 1) {
                r = correctedDirection(a, objectPos - closestPos);
            } else {
                float angleToObject = angleOfVector(correctedDirection(a, objectPos - closestPos));
                for (int i = 0; i < numConnections; ++i) {
                    ulong otherObject1 = connectedObject(a, closest, i);
                    ulong otherObject2 = connectedObject(a, closest, (i + 1) % numConnections);
                    float2 pos1 = at<float2>(a, otherObject1 + ulong(a.objPos));
                    float2 pos2 = at<float2>(a, otherObject2 + ulong(a.objPos));
                    float angleToOtherObject1 = angleOfVector(correctedDirection(a, pos1 - closestPos));
                    float angleToOtherObject2 = angleOfVector(correctedDirection(a, pos2 - closestPos));
                    if (isAngleInBetween(angleToOtherObject1, angleToOtherObject2, angleToObject)) {
                        r = pos2 - pos1;
                        r = float2(r.y, -r.x);
                        break;
                    }
                }
            }
            float2 vr = objectVel - closestVel;
            float dot_vr_r = vr.x * r.x + vr.y * r.y;
            if (dot_vr_r < 0) {
                float truncated_r_squared = max(0.05f, r.x * r.x + r.y * r.y);
                float truncated_distance = max(0.05f, closestDistance);
                tempValue1 += (vr - r * 2.0f * dot_vr_r / truncated_r_squared + closestVel - objectVel) / truncated_distance;
            }
        }
    }

    at<float2>(a, object + ulong(a.objPos)) = objectPos + localCellPosDelta;
    tempValue1 += (localF_pressure * a.pressureStrength * localDensity + localF_viscosity * a.viscosityStrength) * 2.0f;
    at<float>(a, object + ulong(a.objTemp2)) = localDensity;
}

kernel void calcFluidBoundaryForces(constant MetalFluidArgs& a [[buffer(0)]], uint objectIndex [[thread_position_in_grid]])
{
    if (objectIndex >= a.numObjects) {
        return;
    }
    ulong object = at<ulong>(a, a.objects + ulong(objectIndex) * 8);
    if (at<int>(a, object + ulong(a.objType)) != a.typeFluid) {
        return;
    }

    float smoothingLength = a.smoothingLength * 2.0f;
    int radiusInt = int(ceil(smoothingLength * 2));
    int scanLength = radiusInt * 2 + 1;
    float invScanLength = 1.0f / float(scanLength);
    float cutoff = smoothingLength * 2;
    float cutoffSquared = cutoff * cutoff;

    float2 objectPos = at<float2>(a, object + ulong(a.objPos));
    int objectDetached = (at<uchar>(a, object + ulong(a.objFlags)) >> 1) & 1;
    float symmetricPressureFactor = 2.0f / max(NearZero, at<float>(a, object + ulong(a.objDensity)));
    int2 scanOrigin = int2(floorInt(objectPos.x) - radiusInt, floorInt(objectPos.y) - radiusInt);

    float2 localF_boundary = float2(0, 0);
    for (int scanIndex = 0; scanIndex < scanLength * scanLength; ++scanIndex) {
        int2 scanPos = calcScanPos(scanOrigin, scanIndex, scanLength, invScanLength);
        if (!isCellInRange(objectPos, scanPos.x, scanPos.y, cutoffSquared)) {
            continue;
        }
        scanPos = correctPosition(a, scanPos);
        int otherIndex = at<int>(a, a.mapHead + ulong(scanPos.x + scanPos.y * a.worldSizeX) * 4);
        for (int level = 0; level < MaxFixedObjectsForCollision; ++level) {
            if (otherIndex < 0) {
                break;
            }
            ulong record = a.records + ulong(otherIndex) * ulong(a.recordStride);
            int otherType = at<int>(a, record + ulong(a.recType));
            ulong otherObject = at<ulong>(a, record + ulong(a.recSelf));
            otherIndex = at<int>(a, record + ulong(a.recNext));

            // Fields of the neighbor are read live: this runs after calcFluidForces nudged positions
            if (otherType != a.typeFluid && otherObject != object && objectDetached + ((at<uchar>(a, otherObject + ulong(a.objFlags)) >> 1) & 1) != 1) {
                float2 posDelta = correctedDirection(a, objectPos - at<float2>(a, otherObject + ulong(a.objPos)));
                float adaptedDistance = vectorLength(posDelta);
                if (adaptedDistance <= cutoff && adaptedDistance > NearZero) {
                    float solidMass = massForSPH(a, otherType);
                    float kernel_d_val = calcKernel_d(adaptedDistance / smoothingLength) / (smoothingLength * smoothingLength * smoothingLength);
                    float2 F_on_fluid = posDelta / (-adaptedDistance) * symmetricPressureFactor * kernel_d_val * solidMass * 0.3f;
                    localF_boundary += F_on_fluid;

                    device atomic_float* otherForce = reinterpret_cast<device atomic_float*>(otherObject + ulong(a.objTemp1) + ulong(a.cpuToGpu));
                    atomic_fetch_add_explicit(otherForce, -F_on_fluid.x * a.pressureStrength, memory_order_relaxed);
                    atomic_fetch_add_explicit(otherForce + 1, -F_on_fluid.y * a.pressureStrength, memory_order_relaxed);
                }
            }
        }
    }
    at<float2>(a, object + ulong(a.objTemp1)) += localF_boundary * a.pressureStrength;
}

struct MetalForceField
{
    int type;
    float posX;
    float posY;
    int orientation;
    float radialStrength;
    float radialDriftAngle;
    float centralStrength;
    float linearAngle;
    float linearStrength;
    float perlinStrength;
    float perlinSpatialSize;
    float perlinTemporalSize;
};

struct MetalForceFieldArgs
{
    long cpuToGpu;
    ulong objects;
    ulong energies;
    ulong timestep;
    uint numObjects;
    uint numEnergies;

    int worldSizeX;
    int worldSizeY;
    float worldSizeFloatX;
    float worldSizeFloatY;
    float invWorldSizeX;
    float invWorldSizeY;
    int numLayers;

    int objPos, objVel, objType, objFlags;
    int energyPos, energyVel;
    int typeSolid, typeFluid;
    int padding;

    MetalLayer layers[MaxLayers];
    MetalForceField forceFields[MaxLayers];
};
)METAL" PERLIN_NOISE_GLSL R"METAL(

constant float DegToRad = 0.0174532925f;

inline float forceFieldHeight(constant MetalForceFieldArgs& a, float2 pos, constant MetalForceField& field)
{
    float dist = vectorLength(correctedDirection(a, pos - float2(field.posX, field.posY)));
    return field.orientation == 0 ? sqrt(dist) * field.radialStrength : -sqrt(dist) * field.radialStrength;
}

inline float2 forceFieldAcceleration(constant MetalForceFieldArgs& a, float2 pos, float mass, constant MetalForceField& field, ulong timestep)
{
    switch (field.type) {
    case 1: {  // ForceField_Radial
        float baseValue = forceFieldHeight(a, pos, field);
        float downValue = forceFieldHeight(a, pos + float2(0, 1), field);
        float rightValue = forceFieldHeight(a, pos + float2(1, 0), field);
        float2 v = float2(rightValue - baseValue, downValue - baseValue);
        float angle = (90.0f + field.radialDriftAngle) * DegToRad;
        float sinAngle = sin(angle);
        float cosAngle = cos(angle);
        return float2(v.x * cosAngle - v.y * sinAngle, v.x * sinAngle + v.y * cosAngle);
    }
    case 2: {  // ForceField_Central
        float2 centerDirection = correctedDirection(a, float2(field.posX, field.posY) - pos);
        return centerDirection * field.centralStrength / (centerDirection.x * centerDirection.x + centerDirection.y * centerDirection.y + 50.0f);
    }
    case 3: {  // ForceField_Linear
        float angle = field.linearAngle * DegToRad;
        return float2(sin(angle), -cos(angle)) * field.linearStrength;
    }
    case 4: {  // ForceField_PerlinNoise
        float2 relPos = correctedDirection(a, pos - float2(field.posX, field.posY));
        float scale = 1.0f / max(field.perlinSpatialSize, 0.1f);
        float sx = relPos.x * scale;
        float sy = relPos.y * scale;
        float t = float(timestep) / max(field.perlinTemporalSize, 1.0f);
        int tIndex = int(floor(t));
        float tFrac = t - float(tIndex);
        int seed0 = perlinHash(tIndex);
        int seed1 = perlinHash(tIndex + 1);
        float baseValue0 = perlinNoise(sx, sy, seed0);
        float rightValue0 = perlinNoise(sx + scale, sy, seed0);
        float downValue0 = perlinNoise(sx, sy + scale, seed0);
        float baseValue1 = perlinNoise(sx, sy, seed1);
        float rightValue1 = perlinNoise(sx + scale, sy, seed1);
        float downValue1 = perlinNoise(sx, sy + scale, seed1);
        float baseValue = baseValue0 + tFrac * (baseValue1 - baseValue0);
        float rightValue = rightValue0 + tFrac * (rightValue1 - rightValue0);
        float downValue = downValue0 + tFrac * (downValue1 - downValue0);
        float2 force = float2(rightValue - baseValue, downValue - baseValue) * field.perlinStrength;
        force = float2(-force.y, force.x);
        return force / mass;
    }
    default:
        return float2(0, 0);
    }
}

inline float2 resultingAcceleration(constant MetalForceFieldArgs& a, float2 pos, float mass, ulong timestep)
{
    float2 result = float2(0, 0);
    for (int i = 0; i < a.numLayers; ++i) {
        constant MetalForceField& field = a.forceFields[i];
        if (field.type == 0) {
            continue;
        }
        float2 acceleration = forceFieldAcceleration(a, pos, mass, field, timestep);
        float2 delta = correctedDirection(a, float2(field.posX, field.posY) - pos);
        float weight = layerWeight(a.layers[i], delta);
        result = result * weight + acceleration * (1.0f - weight);
    }
    return result;
}

kernel void applyForceFields(constant MetalForceFieldArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    ulong timestep = at<ulong>(a, a.timestep);
    if (index < a.numObjects) {
        ulong object = at<ulong>(a, a.objects + ulong(index) * 8);
        if ((at<uchar>(a, object + ulong(a.objFlags)) & 1) != 0) {
            return;
        }
        int type = at<int>(a, object + ulong(a.objType));
        float mass = type == a.typeFluid ? 0.1f : (type == a.typeSolid ? 2.0f : 1.0f);
        float2 pos = at<float2>(a, object + ulong(a.objPos));
        at<float2>(a, object + ulong(a.objVel)) += resultingAcceleration(a, pos, mass, timestep);
    } else if (index < a.numObjects + a.numEnergies) {
        ulong energy = at<ulong>(a, a.energies + ulong(index - a.numObjects) * 8);
        float2 pos = at<float2>(a, energy + ulong(a.energyPos));
        at<float2>(a, energy + ulong(a.energyVel)) += resultingAcceleration(a, pos, 1.0f, timestep);
    }
}

constant int MaxColors = 10;

struct MetalPhysicsArgs
{
    long cpuToGpu;
    ulong objects;
    ulong operations;
    ulong numOperations;
    int operationCapacity;
    uint numObjects;

    int worldSizeX;
    int worldSizeY;
    float worldSizeFloatX;
    float worldSizeFloatY;
    float invWorldSizeX;
    float invWorldSizeY;

    float timestepSize;
    float friction;
    int numLayers;
    int calcAngularForces;
    float maxBindingDistance[MaxColors];

    int objPos, objVel, objStiffness, objNumConnections, objFlags, objColor, objTemp1, objTemp2;
    int objConnections, connectionStride, connectionDistance, connectionAngle;
    int operationStride, opType, opObject1, opObject2, opTypeDelConnection;
    int padding;

    MetalLayer layers[MaxLayers];
};

inline float modulo(float value, float boundary)
{
    float result = value - boundary * floor(value / boundary);
    if (result < 0.0f) {
        result += boundary;
    } else if (result >= boundary) {
        result -= boundary;
    }
    return result;
}

inline float normalizedAngle(float angle, float base)
{
    angle = modulo(angle, 360.0f);
    if (angle < base) {
        angle += 360.0f;
    }
    if (angle >= base + 360.0f) {
        angle -= 360.0f;
    }
    return angle;
}

template <typename Args>
inline float2 correctPositionF(constant Args& a, float2 pos)
{
    int2 intPart = int2(floorInt(pos.x), floorInt(pos.y));
    float2 fracPart = pos - float2(intPart);
    intPart = int2(wrapCoordinate(intPart.x, a.worldSizeX), wrapCoordinate(intPart.y, a.worldSizeY));
    return float2(intPart) + fracPart;
}

inline ulong physicsObject(constant MetalPhysicsArgs& a, uint index)
{
    return at<ulong>(a, a.objects + ulong(index) * 8);
}

inline ulong connectionField(constant MetalPhysicsArgs& a, ulong object, int index, int fieldOffset)
{
    return object + ulong(a.objConnections + index * a.connectionStride + fieldOffset);
}

inline void atomicAddFloat2(constant MetalPhysicsArgs& a, ulong address, float2 value)
{
    device atomic_float* target = reinterpret_cast<device atomic_float*>(address + ulong(a.cpuToGpu));
    atomic_fetch_add_explicit(target, value.x, memory_order_relaxed);
    atomic_fetch_add_explicit(target + 1, value.y, memory_order_relaxed);
}

kernel void calcConnectionForces(constant MetalPhysicsArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index >= a.numObjects) {
        return;
    }
    ulong object = physicsObject(a, index);
    int numConnections = int(at<uchar>(a, object + ulong(a.objNumConnections)));
    if (numConnections == 0) {
        return;
    }
    float2 objectPos = at<float2>(a, object + ulong(a.objPos));
    float stiffness = at<float>(a, object + ulong(a.objStiffness));
    float cellStiffnessSquared = stiffness * stiffness;
    bool calcAngularForces = a.calcAngularForces != 0;

    float2 force = float2(0, 0);
    ulong lastObject = at<ulong>(a, connectionField(a, object, numConnections - 1, 0));
    float2 prevDisplacement = correctedDirection(a, at<float2>(a, lastObject + ulong(a.objPos)) - objectPos);
    float prevAngle = calcAngularForces ? angleOfVector(prevDisplacement) : 0.0f;

    for (int i = 0; i < numConnections; ++i) {
        ulong connectedObject = at<ulong>(a, connectionField(a, object, i, 0));
        float connectedStiffness = at<float>(a, connectedObject + ulong(a.objStiffness));
        float connectedObjectStiffnessSquared = connectedStiffness * connectedStiffness;

        float2 displacement = correctedDirection(a, at<float2>(a, connectedObject + ulong(a.objPos)) - objectPos);
        float actualDistance = vectorLength(displacement);
        float bondDistance = at<float>(a, connectionField(a, object, i, a.connectionDistance));
        float deviation = actualDistance - bondDistance;
        float2 direction = actualDistance > NearZero ? displacement / actualDistance : float2(1.0f, 0.0f);
        force = force + direction * deviation * (cellStiffnessSquared + connectedObjectStiffnessSquared) / 6;

        if (calcAngularForces) {
            int lastIndex = (i + numConnections - 1) % numConnections;
            ulong lastConnectedObject = at<ulong>(a, connectionField(a, object, lastIndex, 0));
            float referenceAngleFromPrevious = at<float>(a, connectionField(a, object, i, a.connectionAngle));

            float2 r1 = float2(-prevDisplacement.y, prevDisplacement.x);  // quarter clockwise
            float2 r2 = float2(displacement.y, -displacement.x);          // quarter counterclockwise

            float angle = angleOfVector(displacement);
            float theta = normalizedAngle(angle - prevAngle, 0.0f);
            prevAngle = angle;

            if (theta < referenceAngleFromPrevious) {
                r1 *= -1.0f;
                r2 *= -1.0f;
            }
            float g = 5e-4f * abs(normalizedAngle(theta - referenceAngleFromPrevious, -180.0f)) * cellStiffnessSquared;
            float strength1 = g / max(r1.x * r1.x + r1.y * r1.y, 0.1f);
            float strength2 = g / max(r2.x * r2.x + r2.y * r2.y, 0.1f);
            float2 force2 = r1 * strength1;
            float2 force1 = r2 * strength2;

            atomicAddFloat2(a, connectedObject + ulong(a.objTemp1), force1);
            atomicAddFloat2(a, lastConnectedObject + ulong(a.objTemp1), force2);
            force -= force1 + force2;
        }
        prevDisplacement = displacement;
    }
    atomicAddFloat2(a, object + ulong(a.objTemp1), force);
}

kernel void verletPositionUpdate(constant MetalPhysicsArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index >= a.numObjects) {
        return;
    }
    ulong object = physicsObject(a, index);
    device float2& pos = at<float2>(a, object + ulong(a.objPos));
    float2 vel = at<float2>(a, object + ulong(a.objVel));
    if ((at<uchar>(a, object + ulong(a.objFlags)) & 1) != 0) {
        pos = correctPositionF(a, pos + vel * a.timestepSize);
    } else {
        device float2& temp1 = at<float2>(a, object + ulong(a.objTemp1));
        pos = correctPositionF(a, pos + vel * a.timestepSize + temp1 * a.timestepSize * a.timestepSize / 2);
        at<float2>(a, object + ulong(a.objTemp2)) = temp1;  // forces of the first step, for averaging
        temp1 = float2(0, 0);
    }
}

kernel void tearOverstretchedConnections(constant MetalPhysicsArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index >= a.numObjects) {
        return;
    }
    ulong object = physicsObject(a, index);
    int numConnections = int(at<uchar>(a, object + ulong(a.objNumConnections)));
    float2 objectPos = at<float2>(a, object + ulong(a.objPos));
    int color = int(at<uchar>(a, object + ulong(a.objColor)));
    for (int i = 0; i < numConnections; ++i) {
        ulong connectedObject = at<ulong>(a, connectionField(a, object, i, 0));
        if (connectedObject < object) {
            continue;
        }
        float2 displacement = correctedDirection(a, at<float2>(a, connectedObject + ulong(a.objPos)) - objectPos);
        int connectedColor = int(at<uchar>(a, connectedObject + ulong(a.objColor)));
        float maxDistance = min(a.maxBindingDistance[color], a.maxBindingDistance[connectedColor]);
        if (vectorLength(displacement) > maxDistance) {
            device atomic_int* numOperations = reinterpret_cast<device atomic_int*>(a.numOperations + ulong(a.cpuToGpu));
            int operationIndex = atomic_fetch_add_explicit(numOperations, 1, memory_order_relaxed);
            if (operationIndex <= a.operationCapacity - 1) {
                ulong operation = a.operations + ulong(operationIndex) * ulong(a.operationStride);
                at<uchar>(a, operation + ulong(a.opType)) = uchar(a.opTypeDelConnection);
                at<ulong>(a, operation + ulong(a.opObject1)) = object;
                at<ulong>(a, operation + ulong(a.opObject2)) = connectedObject;
            } else {
                atomic_fetch_sub_explicit(numOperations, 1, memory_order_relaxed);
            }
        }
    }
}

kernel void verletVelocityUpdate(constant MetalPhysicsArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index >= a.numObjects) {
        return;
    }
    ulong object = physicsObject(a, index);
    if ((at<uchar>(a, object + ulong(a.objFlags)) & 1) != 0) {
        return;
    }
    float2 acceleration = (at<float2>(a, object + ulong(a.objTemp1)) + at<float2>(a, object + ulong(a.objTemp2))) / 2;
    at<float2>(a, object + ulong(a.objVel)) += acceleration * a.timestepSize;
}

kernel void applyFriction(constant MetalPhysicsArgs& a [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index >= a.numObjects) {
        return;
    }
    ulong object = physicsObject(a, index);
    if ((at<uchar>(a, object + ulong(a.objFlags)) & 1) != 0) {
        return;
    }
    float2 pos = at<float2>(a, object + ulong(a.objPos));
    float friction = a.friction;
    for (int i = 0; i < a.numLayers; ++i) {
        constant MetalLayer& layer = a.layers[i];
        if (layer.enabled != 0) {
            float2 delta = correctedDirection(a, float2(layer.posX, layer.posY) - pos);
            float weight = layerWeight(layer, delta);
            friction = friction * weight + layer.value * (1.0f - weight);
        }
    }
    device float2& vel = at<float2>(a, object + ulong(a.objVel));
    vel = vel * (1.0f - friction);
}
)METAL";

    void fillLayers(MetalLayer* layers, SimulationParameters const& parameters);

    MetalFluidArgs createFluidArgs(SimulationData const& data)
    {
        MetalFluidArgs result{};
        result.cpuToGpu = alien_apple::metal::cpuToGpuDelta();

        auto& objects = const_cast<SimulationData&>(data).entities.objects;
        result.objects = reinterpret_cast<uint64_t>(objects.getArray());
        result.numObjects = static_cast<uint32_t>(objects.getNumEntries());
        result.records = reinterpret_cast<uint64_t>(data.objectGrid.getRecords());
        result.mapHead = reinterpret_cast<uint64_t>(data.objectGrid.getMapHead());

        auto const& operations = data.structuralOperations;
        result.operations = reinterpret_cast<uint64_t>(*operations.getDataPointer());
        result.numOperations = reinterpret_cast<uint64_t>(operations.getNumEntriesPointer());
        result.operationCapacity = *operations.getSizePointer();

        auto worldSize = data.world.getSize();
        result.worldSizeX = worldSize.x;
        result.worldSizeY = worldSize.y;
        result.worldSizeFloatX = toFloat(worldSize.x);
        result.worldSizeFloatY = toFloat(worldSize.y);
        result.invWorldSizeX = 1.0f / result.worldSizeFloatX;
        result.invWorldSizeY = 1.0f / result.worldSizeFloatY;

        auto const& parameters = cudaSimulationParameters;
        result.smoothingLength = parameters.smoothingLength.value;
        result.pressureStrength = parameters.pressureStrength.value;
        result.viscosityStrength = parameters.viscosityStrength.value;
        result.minObjectDistance = parameters.minObjectDistance.value;
        result.fusionVelocity = parameters.objectFusionVelocity.baseValue;
        result.numLayers = std::min(parameters.numLayers, MAX_LAYERS);
        fillLayers(result.layers, parameters);
        for (int i = 0; i < result.numLayers; ++i) {
            result.layers[i].value = parameters.objectFusionVelocity.layerValues[i].value;
            result.layers[i].enabled = parameters.objectFusionVelocity.layerValues[i].enabled ? 1 : 0;
        }

        result.objPos = offsetof(Object, pos);
        result.objVel = offsetof(Object, vel);
        result.objDensity = offsetof(Object, density);
        result.objType = offsetof(Object, type);
        result.objNumConnections = offsetof(Object, numConnections);
        result.objFlags = offsetof(Object, flags);
        result.objTemp1 = offsetof(Object, tempValue1);
        result.objTemp2 = offsetof(Object, tempValue2);
        result.objConnections = offsetof(Object, connections) + offsetof(ObjectConnection, object);
        result.connectionStride = sizeof(ObjectConnection);
        result.objCellCreature = offsetof(Object, typeData) + offsetof(Cell, creature);
        result.objCellConstructionId = offsetof(Object, typeData) + offsetof(Cell, constructionId);
        result.creatureId = offsetof(Creature, id);

        result.recordStride = sizeof(LightObject);
        result.recPos = offsetof(LightObject, pos);
        result.recVel = offsetof(LightObject, vel);
        result.recDensity = offsetof(LightObject, density);
        result.recType = offsetof(LightObject, type);
        result.recSelf = offsetof(LightObject, self);
        result.recNext = offsetof(LightObject, nextObjectIndex);
        result.recNumConnections = offsetof(LightObject, numConnections);
        result.recFlags = offsetof(LightObject, flags);

        result.operationStride = sizeof(StructuralOperation);
        result.opType = offsetof(StructuralOperation, type);
        result.opAddTokens = offsetof(StructuralOperation, data) + offsetof(AddConnectionPairOperation, addTokens);
        result.opObject = offsetof(StructuralOperation, data) + offsetof(AddConnectionPairOperation, object);
        result.opOtherObject = offsetof(StructuralOperation, data) + offsetof(AddConnectionPairOperation, otherObject);
        result.opTypeAddConnectionPair = static_cast<int>(StructuralOperation::Type::AddConnectionPair);

        result.typeSolid = ObjectType_Solid;
        result.typeFluid = ObjectType_Fluid;
        result.typeCell = ObjectType_Cell;
        result.maxObjectConnections = MAX_OBJECT_CONNECTIONS;
        return result;
    }
}

namespace
{
    void fillLayers(MetalLayer* layers, SimulationParameters const& parameters)
    {
        for (int i = 0; i < parameters.numLayers && i < MAX_LAYERS; ++i) {
            auto& layer = layers[i];
            layer.posX = parameters.layerPosition.layerValues[i].x;
            layer.posY = parameters.layerPosition.layerValues[i].y;
            layer.shape = parameters.layerShape.layerValues[i];
            layer.coreRadius = parameters.layerCoreRadius.layerValues[i];
            layer.fadeoutRadius = parameters.layerFadeoutRadius.layerValues[i];
            layer.opacity = parameters.layerOpacity.layerValues[i];
            layer.coreRectX = parameters.layerCoreRect.layerValues[i].x;
            layer.coreRectY = parameters.layerCoreRect.layerValues[i].y;
        }
    }

    MetalForceFieldArgs createForceFieldArgs(SimulationData const& data)
    {
        MetalForceFieldArgs result{};
        result.cpuToGpu = alien_apple::metal::cpuToGpuDelta();

        auto& entities = const_cast<SimulationData&>(data).entities;
        result.objects = reinterpret_cast<uint64_t>(entities.objects.getArray());
        result.numObjects = static_cast<uint32_t>(entities.objects.getNumEntries());
        result.energies = reinterpret_cast<uint64_t>(entities.energies.getArray());
        result.numEnergies = static_cast<uint32_t>(entities.energies.getNumEntries());
        result.timestep = reinterpret_cast<uint64_t>(data.timestep);

        auto worldSize = data.world.getSize();
        result.worldSizeX = worldSize.x;
        result.worldSizeY = worldSize.y;
        result.worldSizeFloatX = toFloat(worldSize.x);
        result.worldSizeFloatY = toFloat(worldSize.y);
        result.invWorldSizeX = 1.0f / result.worldSizeFloatX;
        result.invWorldSizeY = 1.0f / result.worldSizeFloatY;

        auto const& parameters = cudaSimulationParameters;
        result.numLayers = std::min(parameters.numLayers, MAX_LAYERS);
        fillLayers(result.layers, parameters);
        for (int i = 0; i < result.numLayers; ++i) {
            auto& field = result.forceFields[i];
            auto const& type = parameters.layerForceFieldType.layerValues[i];
            field.type = type.enabled ? type.value : ForceField_None;
            field.posX = parameters.layerPosition.layerValues[i].x;
            field.posY = parameters.layerPosition.layerValues[i].y;
            field.orientation = parameters.layerRadialForceFieldOrientation.layerValues[i];
            field.radialStrength = parameters.layerRadialForceFieldStrength.layerValues[i];
            field.radialDriftAngle = parameters.layerRadialForceFieldDriftAngle.layerValues[i];
            field.centralStrength = parameters.layerCentralForceFieldStrength.layerValues[i];
            field.linearAngle = parameters.layerLinearForceFieldAngle.layerValues[i];
            field.linearStrength = parameters.layerLinearForceFieldStrength.layerValues[i];
            field.perlinStrength = parameters.layerPerlinNoiseForceFieldStrength.layerValues[i];
            field.perlinSpatialSize = parameters.layerPerlinNoiseForceFieldSpatialSize.layerValues[i];
            field.perlinTemporalSize = parameters.layerPerlinNoiseForceFieldTemporalSize.layerValues[i];
        }

        result.objPos = offsetof(Object, pos);
        result.objVel = offsetof(Object, vel);
        result.objType = offsetof(Object, type);
        result.objFlags = offsetof(Object, flags);
        result.energyPos = offsetof(Energy, pos);
        result.energyVel = offsetof(Energy, vel);
        result.typeSolid = ObjectType_Solid;
        result.typeFluid = ObjectType_Fluid;
        return result;
    }
}

namespace
{
    // Waiting for the GPU costs a fraction of a millisecond per timestep and phase, more than the CPU cores need for small
    // worlds. Kernels with fewer entities run on the CPU. ALIEN_METAL_MIN_ENTITIES overrides the limit, e.g. 0 for tests.
    uint32_t minEntitiesForGpu()
    {
        static uint32_t const result = [] {
            auto setting = getenv("ALIEN_METAL_MIN_ENTITIES");
            return setting != nullptr ? static_cast<uint32_t>(std::strtoul(setting, nullptr, 10)) : 10000u;
        }();
        return result;
    }

    void runOnCpu(void (*kernel)(SimulationData), dim3 gridSize, dim3 blockSize, SimulationData const& data)
    {
        alien_apple::launch(nullptr, reinterpret_cast<void const*>(kernel), gridSize, blockSize, [kernel, data] { kernel(data); });
    }

    void runOnCpu(void (*kernel)(SimulationData, bool), dim3 gridSize, dim3 blockSize, SimulationData const& data, bool flag)
    {
        alien_apple::launch(nullptr, reinterpret_cast<void const*>(kernel), gridSize, blockSize, [kernel, data, flag] { kernel(data, flag); });
    }

    MetalPhysicsArgs createPhysicsArgs(SimulationData const& data, bool calcAngularForces)
    {
        MetalPhysicsArgs result{};
        result.cpuToGpu = alien_apple::metal::cpuToGpuDelta();

        auto& objects = const_cast<SimulationData&>(data).entities.objects;
        result.objects = reinterpret_cast<uint64_t>(objects.getArray());
        result.numObjects = static_cast<uint32_t>(objects.getNumEntries());

        auto const& operations = data.structuralOperations;
        result.operations = reinterpret_cast<uint64_t>(*operations.getDataPointer());
        result.numOperations = reinterpret_cast<uint64_t>(operations.getNumEntriesPointer());
        result.operationCapacity = *operations.getSizePointer();

        auto worldSize = data.world.getSize();
        result.worldSizeX = worldSize.x;
        result.worldSizeY = worldSize.y;
        result.worldSizeFloatX = toFloat(worldSize.x);
        result.worldSizeFloatY = toFloat(worldSize.y);
        result.invWorldSizeX = 1.0f / result.worldSizeFloatX;
        result.invWorldSizeY = 1.0f / result.worldSizeFloatY;

        auto const& parameters = cudaSimulationParameters;
        result.timestepSize = parameters.timestepSize.value;
        result.friction = parameters.friction.baseValue;
        result.numLayers = std::min(parameters.numLayers, MAX_LAYERS);
        result.calcAngularForces = calcAngularForces ? 1 : 0;
        for (int i = 0; i < MAX_COLORS; ++i) {
            result.maxBindingDistance[i] = parameters.maxBindingDistance.value[i];
        }
        fillLayers(result.layers, parameters);
        for (int i = 0; i < result.numLayers; ++i) {
            result.layers[i].value = parameters.friction.layerValues[i].value;
            result.layers[i].enabled = parameters.friction.layerValues[i].enabled ? 1 : 0;
        }

        result.objPos = offsetof(Object, pos);
        result.objVel = offsetof(Object, vel);
        result.objStiffness = offsetof(Object, stiffness);
        result.objNumConnections = offsetof(Object, numConnections);
        result.objFlags = offsetof(Object, flags);
        result.objColor = offsetof(Object, color);
        result.objTemp1 = offsetof(Object, tempValue1);
        result.objTemp2 = offsetof(Object, tempValue2);
        result.objConnections = offsetof(Object, connections);
        result.connectionStride = sizeof(ObjectConnection);
        result.connectionDistance = offsetof(ObjectConnection, distance);
        result.connectionAngle = offsetof(ObjectConnection, angleFromPrevious);

        result.operationStride = sizeof(StructuralOperation);
        result.opType = offsetof(StructuralOperation, type);
        result.opObject1 = offsetof(StructuralOperation, data) + offsetof(DelConnectionOperation, object1);
        result.opObject2 = offsetof(StructuralOperation, data) + offsetof(DelConnectionOperation, object2);
        result.opTypeDelConnection = static_cast<int>(StructuralOperation::Type::DelConnection);
        return result;
    }
}

bool alienTryLaunchOnGpu(void const* kernel, dim3 gridSize, dim3 blockSize, cudaStream_t stream, SimulationData const& data, bool const& flag)
{
    if (!alien_apple::metal::isAvailable() || getenv("ALIEN_METAL_KERNELS") != nullptr && std::strcmp(getenv("ALIEN_METAL_KERNELS"), "0") == 0) {
        return false;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_calcConnectionForces)) {
        alien_apple::recordOrRunOnGpu(stream, [data, flag, gridSize, blockSize] {
            auto arguments = createPhysicsArgs(data, flag);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_calcConnectionForces, gridSize, blockSize, data, flag);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "calcConnectionForces", arguments.numObjects, &arguments, sizeof(arguments));
        });
        return true;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_applyFriction)) {
        alien_apple::recordOrRunOnGpu(stream, [data, flag, gridSize, blockSize] {
            auto arguments = createPhysicsArgs(data, false);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_applyFriction, gridSize, blockSize, data, flag);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "applyFriction", arguments.numObjects, &arguments, sizeof(arguments));
            // The rest of the CUDA kernel runs on the CPU cores afterwards
            runOnCpu(cudaNextTimestep_cellDecay, gridSize, blockSize, data, flag);
        });
        return true;
    }
    return false;
}

bool alienTryLaunchOnGpu(void const* kernel, dim3 gridSize, dim3 blockSize, cudaStream_t stream, SimulationData const& data)
{
    // ALIEN_METAL_KERNELS=0 keeps every kernel on the CPU while the memory stays shared with the GPU, for measurements
    static bool const kernelsEnabled = [] {
        auto setting = getenv("ALIEN_METAL_KERNELS");
        return setting == nullptr || std::strcmp(setting, "0") != 0;
    }();
    if (!kernelsEnabled || !alien_apple::metal::isAvailable()) {
        return false;
    }

    // The arguments are read and the processor is chosen when the operation runs, since a captured graph replays it with the
    // then current entities
    if (kernel == reinterpret_cast<void const*>(cudaApplyForceFields)) {
        alien_apple::recordOrRunOnGpu(stream, [data, gridSize, blockSize] {
            auto arguments = createForceFieldArgs(data);
            auto numEntities = arguments.numObjects + arguments.numEnergies;
            if (numEntities < minEntitiesForGpu()) {
                runOnCpu(cudaApplyForceFields, gridSize, blockSize, data);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "applyForceFields", numEntities, &arguments, sizeof(arguments));
        });
        return true;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_calcFluidForces)) {
        alien_apple::recordOrRunOnGpu(stream, [data, gridSize, blockSize] {
            auto arguments = createFluidArgs(data);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_calcFluidForces, gridSize, blockSize, data);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "calcFluidForces", arguments.numObjects, &arguments, sizeof(arguments));
            // The rest of the CUDA kernel runs on the CPU cores afterwards
            runOnCpu(cudaNextTimestep_physics_fillDensityGrids, gridSize, blockSize, data);
        });
        return true;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_verletPositionUpdate)) {
        alien_apple::recordOrRunOnGpu(stream, [data, gridSize, blockSize] {
            auto arguments = createPhysicsArgs(data, false);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_verletPositionUpdate, gridSize, blockSize, data);
                return;
            }
            // Tearing reads the updated positions of the neighbors, so it is a dispatch of its own; dispatches run in order
            alien_apple::metal::dispatch(MetalSource, "verletPositionUpdate", arguments.numObjects, &arguments, sizeof(arguments));
            alien_apple::metal::dispatch(MetalSource, "tearOverstretchedConnections", arguments.numObjects, &arguments, sizeof(arguments));
            // The rest of the CUDA kernel, on energy particles, runs on the CPU cores afterwards
            runOnCpu(cudaNextTimestep_physics_splitHighEnergyParticles, gridSize, blockSize, data);
        });
        return true;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_verletVelocityUpdate)) {
        alien_apple::recordOrRunOnGpu(stream, [data, gridSize, blockSize] {
            auto arguments = createPhysicsArgs(data, false);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_verletVelocityUpdate, gridSize, blockSize, data);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "verletVelocityUpdate", arguments.numObjects, &arguments, sizeof(arguments));
        });
        return true;
    }
    if (kernel == reinterpret_cast<void const*>(cudaNextTimestep_physics_calcFluidBoundaryForces)) {
        alien_apple::recordOrRunOnGpu(stream, [data, gridSize, blockSize] {
            auto arguments = createFluidArgs(data);
            if (arguments.numObjects < minEntitiesForGpu()) {
                runOnCpu(cudaNextTimestep_physics_calcFluidBoundaryForces, gridSize, blockSize, data);
                return;
            }
            alien_apple::metal::dispatch(MetalSource, "calcFluidBoundaryForces", arguments.numObjects, &arguments, sizeof(arguments));
        });
        return true;
    }
    return false;
}

#endif
