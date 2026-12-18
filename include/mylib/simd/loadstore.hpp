#pragma once
#ifndef MYLIB_SIMD_LOADSTORE_HPP
#define MYLIB_SIMD_LOADSTORE_HPP 1

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <type_traits>

#include <mylib/simd/vec.hpp>

namespace mylib {

namespace detail {

template<class R>
concept sized_contiguous_range_c =
    std::ranges::contiguous_range<std::remove_cvref_t<R>> &&
    std::ranges::sized_range<std::remove_cvref_t<R>>;

template<class I>
concept load_iterator_c = std::contiguous_iterator<I>;

template<class R>
using load_range_value_t = std::remove_cv_t<std::ranges::range_value_t<std::remove_cvref_t<R>>>;

template<class I>
using load_iter_value_t = std::remove_cv_t<std::iter_value_t<I>>;

template<class V, class T>
using load_result_t = std::conditional_t<std::is_void_v<V>, vec<T>, V>;

template<class R>
concept writable_range_c =
    sized_contiguous_range_c<R> &&
    std::indirectly_writable<std::ranges::iterator_t<std::remove_cvref_t<R>>,
                             std::ranges::range_value_t<std::remove_cvref_t<R>>>;

template<class V>
concept valid_load_result = simd_vec_type<load_result_t<V, typename std::remove_cvref_t<V>::value_type>>;

// Range -> vector, with an explicit mask.
template<class V, class R, class... Flags>
constexpr V load_range_impl(R&& r, const typename V::mask_type& mask, flags<Flags...>) {
    using T = typename V::value_type;
    using U = load_range_value_t<R>;
    const std::size_t n = static_cast<std::size_t>(std::ranges::size(r));
    const U* ptr = std::ranges::data(r);
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            if (!mask[i]) return T();
            if (static_cast<std::size_t>(i) >= n) return T();
            return static_cast<T>(ptr[i]);
        });
    }
#if MYLIB_HAS_INTRINSICS
    if constexpr (intrin_supported_v<T>) {
        constexpr std::size_t width = V::width;
        constexpr std::size_t padded = V::padded;
        if constexpr (std::is_same_v<std::remove_cv_t<U>, T>) {
            auto storage = intrin::load_lanes<T, padded>(ptr, std::min(n, width));
            if (!all_of(mask)) {
                const vector_t<T, padded> zero{};
                storage = store_bitselect(
                    mask_access<typename V::mask_type>::raw(mask), storage, zero);
            }
            return make_vec<V>(storage);
        } else {
            std::array<T, padded> arr{};
            const std::size_t count = std::min(n, width);
            for (std::size_t i = 0; i < count; ++i)
                if (mask[static_cast<simd_size_type>(i)])
                    arr[i] = static_cast<T>(ptr[i]);
            return make_vec<V>(intrin::load_lanes<T, padded>(arr.data(), width));
        }
    }
#endif
    // Runtime path for element types outside the intrinsic backend.
    std::array<T, V::padded> arr{};
    const std::size_t count = std::min(n, V::width);
    for (std::size_t i = 0; i < count; ++i)
        if (mask[static_cast<simd_size_type>(i)]) arr[i] = static_cast<T>(ptr[i]);
    return make_vec<V>(vector_from_array<typename V::storage_type>(arr));
}

template<class V, class R, class... Flags>
constexpr V load_range_impl(R&& r, flags<Flags...> f) {
    using mask_type = typename V::mask_type;
    return load_range_impl<V>(std::forward<R>(r), mask_type(true), f);
}

template<class T, class Abi, class R, class... Flags>
constexpr void store_range_impl(const basic_vec<T, Abi>& v, R&& r,
                                const typename basic_vec<T, Abi>::mask_type& mask,
                                flags<Flags...>) {
    using V = basic_vec<T, Abi>;
    using U = load_range_value_t<R>;
    const std::size_t n = static_cast<std::size_t>(std::ranges::size(r));
    auto ptr = std::ranges::data(r);
    if (!std::is_constant_evaluated()) {
#if MYLIB_HAS_INTRINSICS
        if constexpr (intrin_supported_v<T>) {
            constexpr std::size_t width = V::width;
            constexpr std::size_t padded = V::padded;
            const std::size_t count = std::min(n, width);
            if constexpr (std::is_same_v<std::remove_cv_t<U>, T>) {
                if (all_of(mask)) {
                    intrin::store_lanes<T, padded>(vec_access<V>::raw(v), ptr, count);
                    return;
                }
            }
            std::array<T, padded> tmp{};
            intrin::store_lanes<T, padded>(vec_access<V>::raw(v), tmp.data(), width);
            for (std::size_t i = 0; i < count; ++i) {
                if (!mask[static_cast<simd_size_type>(i)]) continue;
                ptr[i] = static_cast<U>(tmp[i]);
            }
            return;
        }
#endif
    }
    for (std::size_t i = 0; i < V::width; ++i) {
        if (!mask[static_cast<simd_size_type>(i)]) continue;
        if (i >= n) continue;
        ptr[i] = static_cast<U>(v[static_cast<simd_size_type>(i)]);
    }
}

template<class T, class Abi, class R, class... Flags>
constexpr void store_range_impl(const basic_vec<T, Abi>& v, R&& r, flags<Flags...> f) {
    using mask_type = typename basic_vec<T, Abi>::mask_type;
    store_range_impl(v, std::forward<R>(r), mask_type(true), f);
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.loadstore] load functions
// ---------------------------------------------------------------------------
template<class V = void, class R, class... Flags>
    requires (detail::sized_contiguous_range_c<R> &&
              simd_vec_type<detail::load_result_t<V, detail::load_range_value_t<R>>> &&
              std::convertible_to<detail::load_range_value_t<R>,
                                  typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_range_value_t<R>,
                   typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type>))
constexpr auto unchecked_load(R&& r, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_range_value_t<R>> {
    using VV = detail::load_result_t<V, detail::load_range_value_t<R>>;
    return detail::load_range_impl<VV>(std::forward<R>(r), f);
}

template<class V = void, class R, class... Flags>
    requires (detail::sized_contiguous_range_c<R> &&
              simd_vec_type<detail::load_result_t<V, detail::load_range_value_t<R>>> &&
              std::convertible_to<detail::load_range_value_t<R>,
                                  typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_range_value_t<R>,
                   typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type>))
constexpr auto unchecked_load(R&& r,
                              const typename detail::load_result_t<V, detail::load_range_value_t<R>>::mask_type& mask,
                              flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_range_value_t<R>> {
    using VV = detail::load_result_t<V, detail::load_range_value_t<R>>;
    return detail::load_range_impl<VV>(std::forward<R>(r), mask, f);
}

template<class V = void, std::contiguous_iterator I, class... Flags>
    requires (std::convertible_to<detail::load_iter_value_t<I>,
                                  typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type> &&
              simd_vec_type<detail::load_result_t<V, detail::load_iter_value_t<I>>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_iter_value_t<I>,
                   typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type>))
constexpr auto unchecked_load(I first, std::iter_difference_t<I> n, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, n), f);
}

template<class V = void, std::contiguous_iterator I, class... Flags>
    requires (std::convertible_to<detail::load_iter_value_t<I>,
                                  typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type> &&
              simd_vec_type<detail::load_result_t<V, detail::load_iter_value_t<I>>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_iter_value_t<I>,
                   typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type>))
constexpr auto unchecked_load(I first, std::iter_difference_t<I> n,
                              const typename detail::load_result_t<V, detail::load_iter_value_t<I>>::mask_type& mask,
                              flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, n), mask, f);
}

template<class V = void, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
    requires (std::convertible_to<detail::load_iter_value_t<I>,
                                  typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type> &&
              simd_vec_type<detail::load_result_t<V, detail::load_iter_value_t<I>>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_iter_value_t<I>,
                   typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type>))
constexpr auto unchecked_load(I first, S last, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, last), f);
}

template<class V = void, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
    requires (std::convertible_to<detail::load_iter_value_t<I>,
                                  typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type> &&
              simd_vec_type<detail::load_result_t<V, detail::load_iter_value_t<I>>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_iter_value_t<I>,
                   typename detail::load_result_t<V, detail::load_iter_value_t<I>>::value_type>))
constexpr auto unchecked_load(I first, S last,
                              const typename detail::load_result_t<V, detail::load_iter_value_t<I>>::mask_type& mask,
                              flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, last), mask, f);
}

// partial_load mirrors unchecked_load but allows the range to be shorter than
// the vector width.
template<class V = void, class R, class... Flags>
    requires (detail::sized_contiguous_range_c<R> &&
              simd_vec_type<detail::load_result_t<V, detail::load_range_value_t<R>>> &&
              std::convertible_to<detail::load_range_value_t<R>,
                                  typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_range_value_t<R>,
                   typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type>))
constexpr auto partial_load(R&& r, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_range_value_t<R>> {
    return unchecked_load<V>(std::forward<R>(r), f);
}

template<class V = void, class R, class... Flags>
    requires (detail::sized_contiguous_range_c<R> &&
              simd_vec_type<detail::load_result_t<V, detail::load_range_value_t<R>>> &&
              std::convertible_to<detail::load_range_value_t<R>,
                                  typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::load_range_value_t<R>,
                   typename detail::load_result_t<V, detail::load_range_value_t<R>>::value_type>))
constexpr auto partial_load(R&& r,
                            const typename detail::load_result_t<V, detail::load_range_value_t<R>>::mask_type& mask,
                            flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_range_value_t<R>> {
    return unchecked_load<V>(std::forward<R>(r), mask, f);
}

template<class V = void, std::contiguous_iterator I, class... Flags>
constexpr auto partial_load(I first, std::iter_difference_t<I> n, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, n), f);
}

template<class V = void, std::contiguous_iterator I, class... Flags>
constexpr auto partial_load(I first, std::iter_difference_t<I> n,
                            const typename detail::load_result_t<V, detail::load_iter_value_t<I>>::mask_type& mask,
                            flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, n), mask, f);
}

template<class V = void, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr auto partial_load(I first, S last, flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, last), f);
}

template<class V = void, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr auto partial_load(I first, S last,
                            const typename detail::load_result_t<V, detail::load_iter_value_t<I>>::mask_type& mask,
                            flags<Flags...> f = {})
    -> detail::load_result_t<V, detail::load_iter_value_t<I>> {
    using T = detail::load_iter_value_t<I>;
    return unchecked_load<V>(std::span<const T>(first, last), mask, f);
}

// ---------------------------------------------------------------------------
// [simd.loadstore] store functions
// ---------------------------------------------------------------------------
template<class T, class Abi, class R, class... Flags>
    requires (detail::writable_range_c<R> &&
              std::convertible_to<T, detail::load_range_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<T, detail::load_range_value_t<R>>))
constexpr void unchecked_store(const basic_vec<T, Abi>& v, R&& r, flags<Flags...> f = {}) {
    detail::store_range_impl(v, std::forward<R>(r), f);
}

template<class T, class Abi, class R, class... Flags>
    requires (detail::writable_range_c<R> &&
              std::convertible_to<T, detail::load_range_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<T, detail::load_range_value_t<R>>))
constexpr void unchecked_store(const basic_vec<T, Abi>& v, R&& r,
                               const typename basic_vec<T, Abi>::mask_type& mask,
                               flags<Flags...> f = {}) {
    detail::store_range_impl(v, std::forward<R>(r), mask, f);
}

template<class T, class Abi, std::contiguous_iterator I, class... Flags>
constexpr void unchecked_store(const basic_vec<T, Abi>& v, I first, std::iter_difference_t<I> n,
                               flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    unchecked_store(v, std::span<U>(first, n), f);
}

template<class T, class Abi, std::contiguous_iterator I, class... Flags>
constexpr void unchecked_store(const basic_vec<T, Abi>& v, I first, std::iter_difference_t<I> n,
                               const typename basic_vec<T, Abi>::mask_type& mask,
                               flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    unchecked_store(v, std::span<U>(first, n), mask, f);
}

template<class T, class Abi, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr void unchecked_store(const basic_vec<T, Abi>& v, I first, S last,
                               flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    unchecked_store(v, std::span<U>(first, last), f);
}

template<class T, class Abi, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr void unchecked_store(const basic_vec<T, Abi>& v, I first, S last,
                               const typename basic_vec<T, Abi>::mask_type& mask,
                               flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    unchecked_store(v, std::span<U>(first, last), mask, f);
}

template<class T, class Abi, class R, class... Flags>
    requires (detail::writable_range_c<R> &&
              std::convertible_to<T, detail::load_range_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<T, detail::load_range_value_t<R>>))
constexpr void partial_store(const basic_vec<T, Abi>& v, R&& r, flags<Flags...> f = {}) {
    detail::store_range_impl(v, std::forward<R>(r), f);
}

template<class T, class Abi, class R, class... Flags>
    requires (detail::writable_range_c<R> &&
              std::convertible_to<T, detail::load_range_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<T, detail::load_range_value_t<R>>))
constexpr void partial_store(const basic_vec<T, Abi>& v, R&& r,
                             const typename basic_vec<T, Abi>::mask_type& mask,
                             flags<Flags...> f = {}) {
    detail::store_range_impl(v, std::forward<R>(r), mask, f);
}

template<class T, class Abi, std::contiguous_iterator I, class... Flags>
constexpr void partial_store(const basic_vec<T, Abi>& v, I first, std::iter_difference_t<I> n,
                             flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    partial_store(v, std::span<U>(first, n), f);
}

template<class T, class Abi, std::contiguous_iterator I, class... Flags>
constexpr void partial_store(const basic_vec<T, Abi>& v, I first, std::iter_difference_t<I> n,
                             const typename basic_vec<T, Abi>::mask_type& mask,
                             flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    partial_store(v, std::span<U>(first, n), mask, f);
}

template<class T, class Abi, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr void partial_store(const basic_vec<T, Abi>& v, I first, S last,
                             flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    partial_store(v, std::span<U>(first, last), f);
}

template<class T, class Abi, std::contiguous_iterator I, std::sized_sentinel_for<I> S, class... Flags>
constexpr void partial_store(const basic_vec<T, Abi>& v, I first, S last,
                             const typename basic_vec<T, Abi>::mask_type& mask,
                             flags<Flags...> f = {}) {
    using U = std::iter_value_t<I>;
    partial_store(v, std::span<U>(first, last), mask, f);
}

} // namespace mylib

#endif // MYLIB_SIMD_LOADSTORE_HPP
