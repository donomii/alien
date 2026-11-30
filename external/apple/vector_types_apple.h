#pragma once

// CUDA builtin vector types for the Apple build: aggregates with CUDA's member names and alignment, so brace
// initialization and the project's own operators work unchanged.

#define ALIEN_APPLE_VECTOR2(name, type, align) \
    struct __attribute__((aligned(align))) name \
    { \
        type x, y; \
    }; \
    inline name make_##name(type x, type y) \
    { \
        return name{x, y}; \
    }
#define ALIEN_APPLE_VECTOR3(name, type) \
    struct name \
    { \
        type x, y, z; \
    }; \
    inline name make_##name(type x, type y, type z) \
    { \
        return name{x, y, z}; \
    }
#define ALIEN_APPLE_VECTOR4(name, type, align) \
    struct __attribute__((aligned(align))) name \
    { \
        type x, y, z, w; \
    }; \
    inline name make_##name(type x, type y, type z, type w) \
    { \
        return name{x, y, z, w}; \
    }

ALIEN_APPLE_VECTOR2(char2, signed char, 2)
ALIEN_APPLE_VECTOR2(uchar2, unsigned char, 2)
ALIEN_APPLE_VECTOR2(short2, short, 4)
ALIEN_APPLE_VECTOR2(ushort2, unsigned short, 4)
ALIEN_APPLE_VECTOR2(int2, int, 8)
ALIEN_APPLE_VECTOR2(uint2, unsigned int, 8)
ALIEN_APPLE_VECTOR2(float2, float, 8)
ALIEN_APPLE_VECTOR2(longlong2, long long, 16)
ALIEN_APPLE_VECTOR2(ulonglong2, unsigned long long, 16)
ALIEN_APPLE_VECTOR2(double2, double, 16)

ALIEN_APPLE_VECTOR3(char3, signed char)
ALIEN_APPLE_VECTOR3(uchar3, unsigned char)
ALIEN_APPLE_VECTOR3(short3, short)
ALIEN_APPLE_VECTOR3(int3, int)
ALIEN_APPLE_VECTOR3(uint3, unsigned int)
ALIEN_APPLE_VECTOR3(float3, float)
ALIEN_APPLE_VECTOR3(double3, double)

ALIEN_APPLE_VECTOR4(char4, signed char, 4)
ALIEN_APPLE_VECTOR4(uchar4, unsigned char, 4)
ALIEN_APPLE_VECTOR4(short4, short, 8)
ALIEN_APPLE_VECTOR4(ushort4, unsigned short, 8)
ALIEN_APPLE_VECTOR4(int4, int, 16)
ALIEN_APPLE_VECTOR4(uint4, unsigned int, 16)
ALIEN_APPLE_VECTOR4(float4, float, 16)
ALIEN_APPLE_VECTOR4(double4, double, 16)

#undef ALIEN_APPLE_VECTOR2
#undef ALIEN_APPLE_VECTOR3
#undef ALIEN_APPLE_VECTOR4

struct dim3
{
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx)
        , y(vy)
        , z(vz)
    {}
    constexpr dim3(uint3 v)
        : x(v.x)
        , y(v.y)
        , z(v.z)
    {}
};
