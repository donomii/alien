#pragma once

// C++23 range adaptors the project uses that Apple's libc++ does not ship yet: std::views::enumerate and
// std::views::chunk. Defined only when the standard library lacks them.

#include <cstddef>
#include <iterator>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

#if !defined(__cpp_lib_ranges_enumerate) || !defined(__cpp_lib_ranges_chunk)

namespace alien_backport
{
    template <typename Fn>
    struct RangeAdaptorClosure
    {
        Fn fn;

        template <std::ranges::viewable_range R>
        friend auto operator|(R&& range, RangeAdaptorClosure const& closure)
        {
            return closure.fn(std::forward<R>(range));
        }

        template <std::ranges::viewable_range R>
        auto operator()(R&& range) const
        {
            return fn(std::forward<R>(range));
        }
    };
}

#endif

#if !defined(__cpp_lib_ranges_enumerate)

namespace alien_backport
{
    template <std::ranges::view V>
    class EnumerateView : public std::ranges::view_interface<EnumerateView<V>>
    {
        V _base = V();

        template <bool Const>
        class Iterator
        {
            using Base = std::conditional_t<Const, V const, V>;

        public:
            using iterator_concept = std::conditional_t<std::ranges::forward_range<Base>, std::forward_iterator_tag, std::input_iterator_tag>;
            using iterator_category = std::input_iterator_tag;
            using difference_type = std::ranges::range_difference_t<Base>;
            using value_type = std::tuple<difference_type, std::ranges::range_value_t<Base>>;
            using reference = std::tuple<difference_type, std::ranges::range_reference_t<Base>>;

            Iterator() = default;
            Iterator(std::ranges::iterator_t<Base> current, difference_type position)
                : _current(std::move(current))
                , _position(position)
            {}

            reference operator*() const { return reference(_position, *_current); }

            Iterator& operator++()
            {
                ++_current;
                ++_position;
                return *this;
            }

            Iterator operator++(int)
            {
                auto result = *this;
                ++*this;
                return result;
            }

            friend bool operator==(Iterator const& a, Iterator const& b) { return a._current == b._current; }

            std::ranges::iterator_t<Base> const& base() const { return _current; }

        private:
            std::ranges::iterator_t<Base> _current = std::ranges::iterator_t<Base>();
            difference_type _position = 0;
        };

        template <bool Const>
        class Sentinel
        {
            using Base = std::conditional_t<Const, V const, V>;

        public:
            Sentinel() = default;
            explicit Sentinel(std::ranges::sentinel_t<Base> end)
                : _end(std::move(end))
            {}

            friend bool operator==(Iterator<Const> const& iterator, Sentinel const& sentinel) { return iterator.base() == sentinel._end; }

        private:
            std::ranges::sentinel_t<Base> _end = std::ranges::sentinel_t<Base>();
        };

    public:
        EnumerateView()
            requires std::default_initializable<V>
        = default;
        explicit EnumerateView(V base)
            : _base(std::move(base))
        {}

        auto begin() { return Iterator<false>(std::ranges::begin(_base), 0); }
        auto begin() const
            requires std::ranges::range<V const>
        {
            return Iterator<true>(std::ranges::begin(_base), 0);
        }
        auto end() { return Sentinel<false>(std::ranges::end(_base)); }
        auto end() const
            requires std::ranges::range<V const>
        {
            return Sentinel<true>(std::ranges::end(_base));
        }

        auto size()
            requires std::ranges::sized_range<V>
        {
            return std::ranges::size(_base);
        }
        auto size() const
            requires std::ranges::sized_range<V const>
        {
            return std::ranges::size(_base);
        }
    };

    template <typename R>
    EnumerateView(R&&) -> EnumerateView<std::views::all_t<R>>;

    struct EnumerateFn
    {
        template <std::ranges::viewable_range R>
        auto operator()(R&& range) const
        {
            return EnumerateView(std::views::all(std::forward<R>(range)));
        }
    };
}

namespace std::ranges::views
{
    inline constexpr alien_backport::RangeAdaptorClosure<alien_backport::EnumerateFn> enumerate{};
}

#endif

#if !defined(__cpp_lib_ranges_chunk)

namespace alien_backport
{
    // Chunks of a sized random-access range, each a subrange of the underlying iterators
    template <std::ranges::view V>
        requires std::ranges::random_access_range<V> && std::ranges::sized_range<V>
    class ChunkView : public std::ranges::view_interface<ChunkView<V>>
    {
        V _base = V();
        std::ranges::range_difference_t<V> _size = 1;

        template <bool Const>
        class Iterator
        {
            using Base = std::conditional_t<Const, V const, V>;
            using BaseIterator = std::ranges::iterator_t<Base>;

        public:
            using iterator_concept = std::forward_iterator_tag;
            using iterator_category = std::input_iterator_tag;
            using difference_type = std::ranges::range_difference_t<Base>;
            using value_type = std::ranges::subrange<BaseIterator>;
            using reference = value_type;

            Iterator() = default;
            Iterator(BaseIterator current, BaseIterator end, difference_type size)
                : _current(current)
                , _end(end)
                , _size(size)
            {}

            reference operator*() const { return value_type(_current, _current + std::min(_size, static_cast<difference_type>(_end - _current))); }

            Iterator& operator++()
            {
                _current += std::min(_size, static_cast<difference_type>(_end - _current));
                return *this;
            }

            Iterator operator++(int)
            {
                auto result = *this;
                ++*this;
                return result;
            }

            friend bool operator==(Iterator const& a, Iterator const& b) { return a._current == b._current; }

        private:
            BaseIterator _current = BaseIterator();
            BaseIterator _end = BaseIterator();
            difference_type _size = 1;
        };

    public:
        ChunkView()
            requires std::default_initializable<V>
        = default;
        ChunkView(V base, std::ranges::range_difference_t<V> size)
            : _base(std::move(base))
            , _size(size)
        {}

        auto begin() { return Iterator<false>(std::ranges::begin(_base), std::ranges::begin(_base) + std::ranges::distance(_base), _size); }
        auto begin() const
            requires std::ranges::random_access_range<V const>
        {
            return Iterator<true>(std::ranges::begin(_base), std::ranges::begin(_base) + std::ranges::distance(_base), _size);
        }
        auto end()
        {
            auto const last = std::ranges::begin(_base) + std::ranges::distance(_base);
            return Iterator<false>(last, last, _size);
        }
        auto end() const
            requires std::ranges::random_access_range<V const>
        {
            auto const last = std::ranges::begin(_base) + std::ranges::distance(_base);
            return Iterator<true>(last, last, _size);
        }

        auto size() const { return (std::ranges::size(_base) + _size - 1) / _size; }
    };

    template <typename R>
    ChunkView(R&&, std::ranges::range_difference_t<R>) -> ChunkView<std::views::all_t<R>>;

    struct ChunkFn
    {
        template <std::ranges::viewable_range R>
        auto operator()(R&& range, std::ranges::range_difference_t<R> size) const
        {
            return ChunkView(std::views::all(std::forward<R>(range)), size);
        }

        template <typename Size>
            requires std::is_integral_v<Size>
        auto operator()(Size size) const
        {
            auto fn = [size](auto&& range) { return ChunkView(std::views::all(std::forward<decltype(range)>(range)), size); };
            return RangeAdaptorClosure<decltype(fn)>{fn};
        }
    };
}

namespace std::ranges::views
{
    inline constexpr alien_backport::ChunkFn chunk{};
}

#endif
