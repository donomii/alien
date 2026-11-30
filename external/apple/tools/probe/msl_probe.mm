// Which C++ features of the CUDA sources the Metal shading language accepts, compiled at run time.
// Each snippet is compiled on its own with the newest language version; prints OK or the first error line.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <string>
#include <vector>

int main()
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        std::string const prelude = "#include <metal_stdlib>\nusing namespace metal;\n";
        std::vector<std::pair<char const*, std::string>> snippets = {
            {"unqualified pointer parameter", "struct O { float x; }; void f(O* o) { o->x = 1; } kernel void k(device O* o [[buffer(0)]]) { f(o); }"},
            {"device pointer parameter", "struct O { float x; }; void f(device O* o) { o->x = 1; } kernel void k(device O* o [[buffer(0)]]) { f(o); }"},
            {"pointer member in device struct", "struct O { device O* next; float x; }; kernel void k(device O* o [[buffer(0)]]) { o->next->x = 2; }"},
            {"unqualified pointer member", "struct O { O* next; float x; }; kernel void k(device O* o [[buffer(0)]]) { o->next->x = 2; }"},
            {"lambda", "kernel void k(device float* o [[buffer(0)]]) { auto f = [&](float v) { o[0] = v; }; f(1); }"},
            {"template function", "template <typename T> T twice(T v) { return v + v; } kernel void k(device float* o [[buffer(0)]]) { o[0] = twice(o[1]); }"},
            {"reference to device data", "struct O { float x; }; void f(device O& o) { o.x = 1; } kernel void k(device O* o [[buffer(0)]]) { f(*o); }"},
            {"atomic on plain int via cast",
             "kernel void k(device int* o [[buffer(0)]]) { atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(o), 1, memory_order_relaxed); }"},
            {"64-bit atomic min",
             "kernel void k(device ulong* o [[buffer(0)]]) { atomic_min_explicit(reinterpret_cast<device atomic_ulong*>(o), 1ul, memory_order_relaxed); }"},
            {"float atomic add", "kernel void k(device float* o [[buffer(0)]]) { atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(o), 1.0f, memory_order_relaxed); }"},
            {"constexpr if and auto", "template <int N> int g() { if constexpr (N > 1) { return N; } else { return 0; } } kernel void k(device int* o [[buffer(0)]]) { auto v = g<3>(); o[0] = v; }"},
            {"static member function", "struct P { static float f(device float* p) { return p[0]; } }; kernel void k(device float* o [[buffer(0)]]) { o[1] = P::f(o); }"},
            {"threadgroup barrier and simd sum", "kernel void k(device float* o [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) { threadgroup float s[32]; s[t] = o[t]; threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = simd_sum(s[t]); }"},
            {"designated initializer", "struct P { int a; int b; }; kernel void k(device int* o [[buffer(0)]]) { P p{.a = 1, .b = 2}; o[0] = p.a + p.b; }"},
        };
        auto options = [MTLCompileOptions new];
        for (auto version : {MTLLanguageVersion3_2, (MTLLanguageVersion)((4 << 16) + 0)}) {
            options.languageVersion = version;
            printf("--- language version %d.%d\n", version >> 16, version & 0xffff);
            for (auto const& [name, body] : snippets) {
                NSError* error = nil;
                auto source = prelude + body;
                id<MTLLibrary> library = [device newLibraryWithSource:@(source.c_str()) options:options error:&error];
                if (library) {
                    printf("OK    %s\n", name);
                } else {
                    std::string message = error.localizedDescription.UTF8String;
                    auto position = message.find("error:");
                    auto line = position != std::string::npos ? message.substr(position, 150) : message.substr(0, 150);
                    for (auto& c : line) {
                        if (c == '\n') {
                            c = ' ';
                        }
                    }
                    printf("FAIL  %s: %s\n", name, line.c_str());
                }
            }
        }
    }
    return 0;
}
