#pragma once
#ifndef MYLIB_SIMD_PERMUTE_HPP
#define MYLIB_SIMD_PERMUTE_HPP 1

#include <array>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mylib/simd/vec.hpp>
#include <mylib/simd/loadstore.hpp>

namespace mylib {

namespace detail {

template<class... Ts>
struct first_type;
template<class T, class... Ts>
struct first_type<T, Ts...> {
    using type = T;
};

// Calls idxmap with (integral_constant<i>, V::size()) when that is well-formed,
// otherwise with just (integral_constant<i>), as required by [simd.permute.static].
template<class V, class IdxMap, class IC>
constexpr auto invoke_static_idxmap(IdxMap& idxmap) {
    if constexpr (requires {
                      { idxmap(IC{}, V::size) } -> std::convertible_to<simd_size_type>;
                  }) {
        return static_cast<simd_size_type>(idxmap(IC{}, V::size));
    } else if constexpr (requires {
                             { idxmap(IC{}) } -> std::convertible_to<simd_size_type>;
                         }) {
        return static_cast<simd_size_type>(idxmap(IC{}));
    } else {
        static_assert(sizeof(V) == 0, "static permute index map is not invocable");
        return simd_size_type(0);
    }
}

// Stateless index maps can be reconstructed from their type, which lets older
// compilers (GCC 13, Clang 18, ...) accept the index map in a constant
// expression without having to treat the function parameter as constant.
template<simd_size_type I, class V, class IdxMap>
consteval simd_size_type static_source_index_type() {
    using IC = std::integral_constant<simd_size_type, I>;
    IdxMap map{};
    return invoke_static_idxmap<V, IdxMap, IC>(map);
}

// Stateful index maps are evaluated through the actual parameter; this is
// accepted by newer GCC/Clang implementations.
template<simd_size_type I, class V, class IdxMap>
consteval simd_size_type static_source_index(const IdxMap& idxmap) {
    using IC = std::integral_constant<simd_size_type, I>;
    return invoke_static_idxmap<V, const IdxMap, IC>(idxmap);
}

template<class IdxMap>
inline constexpr bool is_stateless_idxmap_v =
    std::is_empty_v<std::remove_cvref_t<IdxMap>> &&
    std::is_default_constructible_v<std::remove_cvref_t<IdxMap>>;

template<class V, class IdxMap>
constexpr typename V::value_type static_permute_lane(const V& v, IdxMap& idxmap,
                                                     simd_size_type i) {
    // Never called; actual dispatch happens in the constexpr lambda below.
    (void)v;
    (void)idxmap;
    (void)i;
    return typename V::value_type{};
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.permute.static] static permute
// ---------------------------------------------------------------------------
template<simd_size_type N = 0, class V, class IdxMap>
    requires ((simd_vec_type<V> || simd_mask_type<V>) &&
              !simd_integral_vec<std::remove_cvref_t<IdxMap>>)
constexpr auto permute(const V& v, IdxMap&& idxmap)
    -> resize_t<(N == 0 ? static_cast<simd_size_type>(V::size()) : N), V> {
    using R = resize_t<(N == 0 ? static_cast<simd_size_type>(V::size()) : N), V>;
    using M = std::remove_cvref_t<IdxMap>;
    if constexpr (detail::is_stateless_idxmap_v<IdxMap>) {
        // Reconstruct the stateless index map from its type so that the
        // source index is a constant expression even on GCC 13 / Clang 18.
        return R([&v](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            constexpr simd_size_type src = detail::static_source_index_type<i, V, M>();
            if constexpr (src == zero_element) {
                return typename V::value_type{};
            } else if constexpr (src == uninit_element) {
                return typename V::value_type{};
            } else {
                static_assert(src >= 0 && src < static_cast<simd_size_type>(V::size()),
                              "static permute source index out of range");
                return v[src];
            }
        });
    } else {
        return R([&v, &idxmap](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            constexpr simd_size_type src = detail::static_source_index<i, V>(idxmap);
            if constexpr (src == zero_element) {
                return typename V::value_type{};
            } else if constexpr (src == uninit_element) {
                return typename V::value_type{};
            } else {
                static_assert(src >= 0 && src < static_cast<simd_size_type>(V::size()),
                              "static permute source index out of range");
                return v[src];
            }
        });
    }
}

// ---------------------------------------------------------------------------
// [simd.permute.dynamic] dynamic permute
// ---------------------------------------------------------------------------
template<class V, class I>
    requires ((simd_vec_type<V> || simd_mask_type<V>) && simd_integral_vec<I> && !std::is_void_v<V>)
constexpr auto permute(const V& v, const I& indices)
    -> resize_t<static_cast<simd_size_type>(I::size()), V> {
    using R = resize_t<static_cast<simd_size_type>(I::size()), V>;
    return R([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return v[static_cast<simd_size_type>(indices[i])];
    });
}

// ---------------------------------------------------------------------------
// [simd.permute.mask] compress / expand
// ---------------------------------------------------------------------------
template<simd_vec_type V>
constexpr V compress(const V& v, const typename V::mask_type& selector) {
    using T = typename V::value_type;
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        simd_size_type seen = 0;
        for (simd_size_type j = 0; j < static_cast<simd_size_type>(V::size()); ++j) {
            if (!selector[j]) continue;
            if (seen == i) return v[j];
            ++seen;
        }
        return T();
    });
}

template<simd_vec_type V>
constexpr V compress(const V& v, const typename V::mask_type& selector,
                     const typename V::value_type& fill_value) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        simd_size_type seen = 0;
        for (simd_size_type j = 0; j < static_cast<simd_size_type>(V::size()); ++j) {
            if (!selector[j]) continue;
            if (seen == i) return v[j];
            ++seen;
        }
        return fill_value;
    });
}

template<simd_mask_type V>
constexpr V compress(const V& v, const std::type_identity_t<V>& selector) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        simd_size_type seen = 0;
        for (simd_size_type j = 0; j < static_cast<simd_size_type>(V::size()); ++j) {
            if (!selector[j]) continue;
            if (seen == i) return v[j];
            ++seen;
        }
        return false;
    });
}

template<simd_mask_type V>
constexpr V compress(const V& v, const std::type_identity_t<V>& selector,
                     const typename V::value_type& fill_value) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        simd_size_type seen = 0;
        for (simd_size_type j = 0; j < static_cast<simd_size_type>(V::size()); ++j) {
            if (!selector[j]) continue;
            if (seen == i) return v[j];
            ++seen;
        }
        return fill_value;
    });
}

template<simd_vec_type V>
constexpr V expand(const V& v, const typename V::mask_type& selector, const V& original = {}) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        if (!selector[i]) return original[i];
        simd_size_type rank = 0;
        for (simd_size_type j = 0; j < i; ++j)
            if (selector[j]) ++rank;
        return v[rank];
    });
}

template<simd_mask_type V>
constexpr V expand(const V& v, const std::type_identity_t<V>& selector,
                   const V& original = {}) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        if (!selector[i]) return original[i];
        simd_size_type rank = 0;
        for (simd_size_type j = 0; j < i; ++j)
            if (selector[j]) ++rank;
        return v[rank];
    });
}

// ---------------------------------------------------------------------------
// [simd.permute.memory] gather / scatter
// ---------------------------------------------------------------------------
namespace detail {

template<class V, class R, class I>
using gather_result_t = std::conditional_t<
    std::is_void_v<V>,
    basic_vec<range_raw_value_t<R>,
              deduce_abi_t<range_raw_value_t<R>, static_cast<simd_size_type>(I::size())>>,
    V>;

template<class V, class I, class R, class... Flags>
constexpr V gather_impl(R&& in, const typename I::mask_type& mask, const I& indices,
                        flags<Flags...>) {
    using T = typename V::value_type;
    using U = range_raw_value_t<R>;
    using index_type = typename I::value_type;
    const U* ptr = std::ranges::data(in);
    const std::size_t n = static_cast<std::size_t>(std::ranges::size(in));
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        if (!mask[i]) return T();
        index_type idx = indices[i];
        if constexpr (std::is_signed_v<index_type>) {
            if (idx < 0) return T();
        }
        if (static_cast<std::size_t>(idx) >= n) return T();
        return static_cast<T>(ptr[static_cast<std::size_t>(idx)]);
    });
}

template<class V, class I, class R, class... Flags>
constexpr V gather_impl(R&& in, const I& indices, flags<Flags...> f) {
    return gather_impl<V, I>(std::forward<R>(in), typename I::mask_type(true), indices, f);
}

template<class V, class I, class R, class... Flags>
constexpr void scatter_impl(const V& v, R&& out, const typename I::mask_type& mask,
                            const I& indices, flags<Flags...>) {
    using U = range_raw_value_t<R>;
    using index_type = typename I::value_type;
    auto ptr = std::ranges::data(out);
    const std::size_t n = static_cast<std::size_t>(std::ranges::size(out));
    for (std::size_t lane = 0; lane < V::width; ++lane) {
        const simd_size_type i = static_cast<simd_size_type>(lane);
        if (!mask[i]) continue;
        index_type idx = indices[i];
        if constexpr (std::is_signed_v<index_type>) {
            if (idx < 0) continue;
        }
        if (static_cast<std::size_t>(idx) >= n) continue;
        ptr[static_cast<std::size_t>(idx)] = static_cast<U>(v[i]);
    }
}

template<class V, class I, class R, class... Flags>
constexpr void scatter_impl(const V& v, R&& out, const I& indices, flags<Flags...> f) {
    scatter_impl<V, I>(v, std::forward<R>(out), typename I::mask_type(true), indices, f);
}

} // namespace detail

template<class V = void, class R, class I, class... Flags>
    requires (detail::sized_contiguous_range_c<R> && simd_integral<I> &&
              simd_vec_type<detail::gather_result_t<V, R, I>> &&
              std::convertible_to<detail::range_raw_value_t<R>,
                                  typename detail::gather_result_t<V, R, I>::value_type> &&
              static_cast<simd_size_type>(detail::gather_result_t<V, R, I>::width) ==
                  static_cast<simd_size_type>(I::size()) &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::range_raw_value_t<R>,
                   typename detail::gather_result_t<V, R, I>::value_type>))
constexpr auto unchecked_gather_from(R&& in, const I& indices, flags<Flags...> f = {})
    -> detail::gather_result_t<V, R, I> {
    using VV = detail::gather_result_t<V, R, I>;
    return detail::gather_impl<VV, I>(std::forward<R>(in), indices, f);
}

template<class V = void, class R, class I, class... Flags>
    requires (detail::sized_contiguous_range_c<R> && simd_integral<I> &&
              simd_vec_type<detail::gather_result_t<V, R, I>> &&
              std::convertible_to<detail::range_raw_value_t<R>,
                                  typename detail::gather_result_t<V, R, I>::value_type> &&
              static_cast<simd_size_type>(detail::gather_result_t<V, R, I>::width) ==
                  static_cast<simd_size_type>(I::size()) &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::range_raw_value_t<R>,
                   typename detail::gather_result_t<V, R, I>::value_type>))
constexpr auto unchecked_gather_from(R&& in, const typename I::mask_type& mask, const I& indices,
                                     flags<Flags...> f = {})
    -> detail::gather_result_t<V, R, I> {
    using VV = detail::gather_result_t<V, R, I>;
    return detail::gather_impl<VV, I>(std::forward<R>(in), mask, indices, f);
}

template<class V = void, class R, class I, class... Flags>
    requires (detail::sized_contiguous_range_c<R> && simd_integral<I> &&
              simd_vec_type<detail::gather_result_t<V, R, I>> &&
              std::convertible_to<detail::range_raw_value_t<R>,
                                  typename detail::gather_result_t<V, R, I>::value_type> &&
              static_cast<simd_size_type>(detail::gather_result_t<V, R, I>::width) ==
                  static_cast<simd_size_type>(I::size()) &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::range_raw_value_t<R>,
                   typename detail::gather_result_t<V, R, I>::value_type>))
constexpr auto partial_gather_from(R&& in, const I& indices, flags<Flags...> f = {})
    -> detail::gather_result_t<V, R, I> {
    return unchecked_gather_from<V>(std::forward<R>(in), indices, f);
}

template<class V = void, class R, class I, class... Flags>
    requires (detail::sized_contiguous_range_c<R> && simd_integral<I> &&
              simd_vec_type<detail::gather_result_t<V, R, I>> &&
              std::convertible_to<detail::range_raw_value_t<R>,
                                  typename detail::gather_result_t<V, R, I>::value_type> &&
              static_cast<simd_size_type>(detail::gather_result_t<V, R, I>::width) ==
                  static_cast<simd_size_type>(I::size()) &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<
                   detail::range_raw_value_t<R>,
                   typename detail::gather_result_t<V, R, I>::value_type>))
constexpr auto partial_gather_from(R&& in, const typename I::mask_type& mask, const I& indices,
                                   flags<Flags...> f = {})
    -> detail::gather_result_t<V, R, I> {
    return unchecked_gather_from<V>(std::forward<R>(in), mask, indices, f);
}

template<simd_vec_type V, class R, class I, class... Flags>
    requires (detail::writable_range_c<R> && simd_integral<I> &&
              static_cast<simd_size_type>(V::width) == static_cast<simd_size_type>(I::size()) &&
              std::convertible_to<typename V::value_type, detail::range_raw_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<typename V::value_type,
                                             detail::range_raw_value_t<R>>))
constexpr void unchecked_scatter_to(const V& v, R&& out, const I& indices,
                                    flags<Flags...> f = {}) {
    detail::scatter_impl<V, I>(v, std::forward<R>(out), indices, f);
}

template<simd_vec_type V, class R, class I, class... Flags>
    requires (detail::writable_range_c<R> && simd_integral<I> &&
              static_cast<simd_size_type>(V::width) == static_cast<simd_size_type>(I::size()) &&
              std::convertible_to<typename V::value_type, detail::range_raw_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<typename V::value_type,
                                             detail::range_raw_value_t<R>>))
constexpr void unchecked_scatter_to(const V& v, R&& out, const typename I::mask_type& mask,
                                    const I& indices, flags<Flags...> f = {}) {
    detail::scatter_impl<V, I>(v, std::forward<R>(out), mask, indices, f);
}

template<simd_vec_type V, class R, class I, class... Flags>
    requires (detail::writable_range_c<R> && simd_integral<I> &&
              static_cast<simd_size_type>(V::width) == static_cast<simd_size_type>(I::size()) &&
              std::convertible_to<typename V::value_type, detail::range_raw_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<typename V::value_type,
                                             detail::range_raw_value_t<R>>))
constexpr void partial_scatter_to(const V& v, R&& out, const I& indices,
                                  flags<Flags...> f = {}) {
    detail::scatter_impl<V, I>(v, std::forward<R>(out), indices, f);
}

template<simd_vec_type V, class R, class I, class... Flags>
    requires (detail::writable_range_c<R> && simd_integral<I> &&
              static_cast<simd_size_type>(V::width) == static_cast<simd_size_type>(I::size()) &&
              std::convertible_to<typename V::value_type, detail::range_raw_value_t<R>> &&
              (detail::has_convert_flag_v<flags<Flags...>> ||
               detail::is_value_preserving_v<typename V::value_type,
                                             detail::range_raw_value_t<R>>))
constexpr void partial_scatter_to(const V& v, R&& out, const typename I::mask_type& mask,
                                  const I& indices, flags<Flags...> f = {}) {
    detail::scatter_impl<V, I>(v, std::forward<R>(out), mask, indices, f);
}

// ---------------------------------------------------------------------------
// [simd.creation] chunk, cat, iota
// ---------------------------------------------------------------------------
namespace detail {

template<class Target, class Source>
constexpr Target chunk_element(const Source& x, std::size_t base) {
    return Target([&](auto ic) {
        constexpr std::size_t i = decltype(ic)::value;
        return x[static_cast<simd_size_type>(base + i)];
    });
}

} // namespace detail

template<class Target, class T, class Abi>
    requires (simd_vec_type<Target> &&
              std::is_same_v<typename Target::value_type, T> &&
              static_cast<std::size_t>(Target::width) <= basic_vec<T, Abi>::width)
constexpr auto chunk(const basic_vec<T, Abi>& x) noexcept {
    constexpr std::size_t tw = static_cast<std::size_t>(Target::width);
    constexpr std::size_t sw = basic_vec<T, Abi>::width;
    constexpr std::size_t N = sw / tw;
    constexpr std::size_t R = sw % tw;
    if constexpr (R == 0) {
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            return std::array<Target, N>{
                detail::chunk_element<Target>(x, K * tw)...};
        }(std::make_index_sequence<N>{});
    } else {
        using Rem = resize_t<static_cast<simd_size_type>(R), Target>;
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            return std::tuple_cat(
                std::make_tuple(detail::chunk_element<Target>(x, K * tw)...),
                std::make_tuple(detail::chunk_element<Rem>(x, N * tw)));
        }(std::make_index_sequence<N>{});
    }
}

template<class Target, std::size_t Bytes, class Abi>
    requires (simd_mask_type<Target>)
constexpr auto chunk(const basic_mask<Bytes, Abi>& x) noexcept {
    static_assert(mask_element_size<Target> == Bytes,
                  "chunk target mask must have the same element size");
    constexpr std::size_t tw = static_cast<std::size_t>(Target::width);
    constexpr std::size_t sw = basic_mask<Bytes, Abi>::width;
    constexpr std::size_t N = sw / tw;
    constexpr std::size_t R = sw % tw;
    if constexpr (R == 0) {
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            return std::array<Target, N>{
                detail::chunk_element<Target>(x, K * tw)...};
        }(std::make_index_sequence<N>{});
    } else {
        using Rem = resize_t<static_cast<simd_size_type>(R), Target>;
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            return std::tuple_cat(
                std::make_tuple(detail::chunk_element<Target>(x, K * tw)...),
                std::make_tuple(detail::chunk_element<Rem>(x, N * tw)));
        }(std::make_index_sequence<N>{});
    }
}

template<simd_size_type N, class T, class Abi>
constexpr auto chunk(const basic_vec<T, Abi>& x) noexcept
    -> decltype(chunk<resize_t<N, basic_vec<T, Abi>>>(x)) {
    return chunk<resize_t<N, basic_vec<T, Abi>>>(x);
}

template<simd_size_type N, std::size_t Bytes, class Abi>
constexpr auto chunk(const basic_mask<Bytes, Abi>& x) noexcept
    -> decltype(chunk<resize_t<N, basic_mask<Bytes, Abi>>>(x)) {
    return chunk<resize_t<N, basic_mask<Bytes, Abi>>>(x);
}

template<class T, class... Abis>
    requires (sizeof...(Abis) > 0)
constexpr auto cat(const basic_vec<T, Abis>&... xs) noexcept
    -> resize_t<(basic_vec<T, Abis>::width + ...), basic_vec<T, typename detail::first_type<Abis...>::type>> {
    using FirstAbi = typename detail::first_type<Abis...>::type;
    using R = resize_t<(basic_vec<T, Abis>::width + ...), basic_vec<T, FirstAbi>>;
    constexpr std::size_t total = (basic_vec<T, Abis>::width + ...);
    std::array<T, total> arr{};
    std::size_t offset = 0;
    auto copy_one = [&](const auto& x) {
        using XT = std::remove_cvref_t<decltype(x)>;
        for (std::size_t i = 0; i < XT::width; ++i)
            arr[offset + i] = x[static_cast<simd_size_type>(i)];
        offset += XT::width;
    };
    (copy_one(xs), ...);
    return R([&arr](auto ic) {
        constexpr std::size_t i = decltype(ic)::value;
        return arr[i];
    });
}

template<std::size_t Bytes, class... Abis>
    requires (sizeof...(Abis) > 0)
constexpr auto cat(const basic_mask<Bytes, Abis>&... xs) noexcept
    -> resize_t<(basic_mask<Bytes, Abis>::width + ...),
                basic_mask<Bytes, typename detail::first_type<Abis...>::type>> {
    using FirstAbi = typename detail::first_type<Abis...>::type;
    using R = resize_t<(basic_mask<Bytes, Abis>::width + ...),
                       basic_mask<Bytes, FirstAbi>>;
    constexpr std::size_t total = (basic_mask<Bytes, Abis>::width + ...);
    std::array<bool, total> arr{};
    std::size_t offset = 0;
    auto copy_one = [&](const auto& x) {
        using XT = std::remove_cvref_t<decltype(x)>;
        for (std::size_t i = 0; i < XT::width; ++i)
            arr[offset + i] = x[static_cast<simd_size_type>(i)];
        offset += XT::width;
    };
    (copy_one(xs), ...);
    return R([&arr](auto ic) {
        constexpr std::size_t i = decltype(ic)::value;
        return arr[i];
    });
}

template<class T>
struct iota_helper;

template<class T>
    requires (std::is_arithmetic_v<T>)
struct iota_helper<T> {
    static constexpr T value = T();
};

template<class T>
    requires (simd_vec_type<T>)
struct iota_helper<T> {
    static constexpr T value = T([](typename T::value_type i) { return i; });
};

template<class T>
inline constexpr T iota = iota_helper<T>::value;

// ---------------------------------------------------------------------------
// Deferred subscript operators
// ---------------------------------------------------------------------------
template<class T, class Abi>
template<simd_integral_vec I>
constexpr auto basic_vec<T, Abi>::operator[](const I& indices) const
    -> resize_t<static_cast<simd_size_type>(I::size()), basic_vec> {
    return permute(*this, indices);
}

template<std::size_t Bytes, class Abi>
template<class I>
    requires (detail::is_integral_vec_v<I>)
constexpr auto basic_mask<Bytes, Abi>::operator[](const I& indices) const
    -> resize_t<static_cast<simd_size_type>(I::size()), basic_mask> {
    return permute(*this, indices);
}

} // namespace mylib

#endif // MYLIB_SIMD_PERMUTE_HPP