#pragma once

// Apple build: cooperative_groups::reduce and its operators.

#include <cooperative_groups.h>

namespace cooperative_groups
{
    template <typename T>
    struct plus
    {
        __forceinline__ T operator()(T const& a, T const& b) const { return a + b; }
    };

    template <typename T>
    struct less
    {
        __forceinline__ T operator()(T const& a, T const& b) const { return a < b ? a : b; }
    };

    template <typename T>
    struct greater
    {
        __forceinline__ T operator()(T const& a, T const& b) const { return a > b ? a : b; }
    };

    template <typename T>
    struct bit_and
    {
        __forceinline__ T operator()(T const& a, T const& b) const { return a & b; }
    };

    template <typename T>
    struct bit_or
    {
        __forceinline__ T operator()(T const& a, T const& b) const { return a | b; }
    };

    template <unsigned int Size, typename ParentT, typename T, typename Op>
    T reduce(thread_block_tile<Size, ParentT> const& tile, T value, Op op)
    {
        return tile.reduceAll(value, op);
    }

    template <typename T, typename Op>
    __forceinline__ T reduce(coalesced_group const&, T value, Op)
    {
        return value;
    }
}
