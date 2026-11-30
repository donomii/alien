#pragma once

// Apple build: the subset of CUDA cooperative groups the engine uses.
//
// thread_block           the whole block; sync() is a block barrier.
// thread_block_tile<N>   consecutive groups of N threads of the block. The last tile of a block whose size is not a
//                        multiple of N is partial; its collectives span only its resident threads.
// coalesced_group        CUDA leaves the set of converged threads to the hardware. Every thread forms a group of its own
//                        here, a valid instance of that contract: rank 0, size 1, ballot/shfl/reduce over itself.

#include <cstring>
#include <type_traits>

#include <cuda_to_apple.h>

namespace cooperative_groups
{
    class thread_block
    {
    public:
        __forceinline__ void sync() const { ::alien_apple::syncBlock(); }
        __forceinline__ unsigned int thread_rank() const { return ::alien_apple::currentThread().flatRank; }
        __forceinline__ unsigned int size() const
        {
            auto const& dim = blockDim;
            return dim.x * dim.y * dim.z;
        }
        __forceinline__ unsigned int num_threads() const { return size(); }
        __forceinline__ dim3 group_index() const
        {
            auto const& index = blockIdx;
            return dim3{index.x, index.y, index.z};
        }
        __forceinline__ dim3 thread_index() const
        {
            auto const& index = threadIdx;
            return dim3{index.x, index.y, index.z};
        }
    };

    __forceinline__ thread_block this_thread_block()
    {
        return thread_block{};
    }

    template <unsigned int Size, typename ParentT = void>
    class thread_block_tile
    {
        static_assert(Size >= 1 && Size <= 32 && (Size & (Size - 1)) == 0, "tile size must be a power of two up to 32");

    public:
        thread_block_tile()
        {
            auto const blockSize = blockDim.x * blockDim.y * blockDim.z;
            _flatRank = ::alien_apple::currentThread().flatRank;
            _base = (_flatRank / Size) * Size;
            _count = std::min(Size, blockSize - _base);
        }

        __forceinline__ unsigned int thread_rank() const { return _flatRank - _base; }
        __forceinline__ unsigned int size() const { return Size; }
        __forceinline__ unsigned int num_threads() const { return Size; }
        __forceinline__ unsigned int meta_group_rank() const { return _base / Size; }
        __forceinline__ void sync() const { ::alien_apple::syncTile(_base, _count); }

        template <typename T>
        T shfl(T value, int srcRank) const
        {
            publish(value);
            T result = read<T>(static_cast<unsigned int>(srcRank) % Size);
            sync();
            return result;
        }

        template <typename T>
        T shfl_down(T value, unsigned int delta) const
        {
            publish(value);
            auto const src = thread_rank() + delta;
            T result = src < _count ? read<T>(src) : value;
            sync();
            return result;
        }

        template <typename T>
        T shfl_up(T value, unsigned int delta) const
        {
            publish(value);
            auto const rank = thread_rank();
            T result = rank >= delta ? read<T>(rank - delta) : value;
            sync();
            return result;
        }

        template <typename T>
        T shfl_xor(T value, unsigned int mask) const
        {
            publish(value);
            auto const src = thread_rank() ^ mask;
            T result = src < _count ? read<T>(src) : value;
            sync();
            return result;
        }

        unsigned int ballot(bool predicate) const
        {
            publish(static_cast<unsigned int>(predicate ? 1u : 0u));
            unsigned int result = 0;
            for (unsigned int lane = 0; lane < _count; ++lane) {
                result |= read<unsigned int>(lane) << lane;
            }
            sync();
            return result;
        }

        bool any(bool predicate) const { return ballot(predicate) != 0; }
        bool all(bool predicate) const { return ballot(predicate) == (_count == 32 ? 0xffffffffu : ((1u << _count) - 1)); }

        // All-reduce over the resident threads of the tile; every thread gets the result.
        template <typename T, typename Op>
        T reduceAll(T value, Op op) const
        {
            publish(value);
            T result = read<T>(0);
            for (unsigned int lane = 1; lane < _count; ++lane) {
                result = op(result, read<T>(lane));
            }
            sync();
            return result;
        }

    private:
        template <typename T>
        void publish(T const& value) const
        {
            static_assert(sizeof(T) <= 16 && std::is_trivially_copyable_v<T>);
            std::memcpy(::alien_apple::exchangeSlot(_flatRank), &value, sizeof(T));
            sync();
        }

        template <typename T>
        T read(unsigned int lane) const
        {
            T result;
            std::memcpy(&result, ::alien_apple::exchangeSlot(_base + lane), sizeof(T));
            return result;
        }

        unsigned int _flatRank;
        unsigned int _base;
        unsigned int _count;
    };

    template <unsigned int Size, typename ParentT>
    thread_block_tile<Size> tiled_partition(ParentT const&)
    {
        return thread_block_tile<Size>{};
    }

    class coalesced_group
    {
    public:
        __forceinline__ unsigned int thread_rank() const { return 0; }
        __forceinline__ unsigned int size() const { return 1; }
        __forceinline__ unsigned int num_threads() const { return 1; }
        __forceinline__ void sync() const {}
        template <typename T>
        __forceinline__ T shfl(T value, int) const
        {
            return value;
        }
        template <typename T>
        __forceinline__ T shfl_down(T value, unsigned int) const
        {
            return value;
        }
        template <typename T>
        __forceinline__ T shfl_up(T value, unsigned int) const
        {
            return value;
        }
        __forceinline__ unsigned int ballot(bool predicate) const { return predicate ? 1u : 0u; }
        __forceinline__ bool any(bool predicate) const { return predicate; }
        __forceinline__ bool all(bool predicate) const { return predicate; }
    };

    __forceinline__ coalesced_group coalesced_threads()
    {
        return coalesced_group{};
    }
}
