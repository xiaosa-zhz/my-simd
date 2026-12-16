#pragma once
#ifndef MYLIB_SIMD_TRAITS_HPP
#define MYLIB_SIMD_TRAITS_HPP 1

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <mylib/simd/config.hpp>

namespace mylib {

// ---------------------------------------------------------------------------
// Traits and concepts
// ---------------------------------------------------------------------------
namespace detail {
template<class G, class T, class Arg, class = void>
struct generator_callable : std::false_type {};
template<class G, class T, class Arg>
struct generator_callable<
    G, T, Arg,
    std::void_t<decltype(static_cast<T>(std::declval<G&>()(std::declval<Arg>())))>>
    : std::true_type {};

template<class G, class T, std::size_t... I>
consteval bool generator_ok_impl(std::index_sequence<I...>) {
    return (generator_callable<
                std::remove_cvref_t<G>, T,
                std::integral_constant<simd_size_type, static_cast<simd_size_type>(I)>>::value &&
            ...);
}

template<class G, class T, std::size_t N>
concept valid_vec_generator = generator_ok_impl<G, T>(std::make_index_sequence<N>{});

template<class G, class Arg, class = void>
struct mask_generator_callable : std::false_type {};
template<class G, class Arg>
struct mask_generator_callable<
    G, Arg,
    std::void_t<decltype(std::declval<G&>()(std::declval<Arg>()))>>
    : std::bool_constant<std::convertible_to<
          decltype(std::declval<G&>()(std::declval<Arg>())), bool>> {};

template<class G, std::size_t... I>
consteval bool mask_generator_ok_impl(std::index_sequence<I...>) {
    return (mask_generator_callable<
                std::remove_cvref_t<G>,
                std::integral_constant<simd_size_type, static_cast<simd_size_type>(I)>>::value &&
            ...);
}

template<class G, std::size_t N>
concept valid_mask_generator = mask_generator_ok_impl<G>(std::make_index_sequence<N>{});
} // namespace detail

namespace detail {
template<class V>
struct simd_vec_traits : std::false_type {};
template<class T, class Abi>
struct simd_vec_traits<basic_vec<T, Abi>>
    : std::bool_constant<is_enabled_vec_v<T, Abi>> {};

template<class V>
struct simd_mask_traits : std::false_type {};
template<std::size_t Bytes, class Abi>
struct simd_mask_traits<basic_mask<Bytes, Abi>>
    : std::bool_constant<is_enabled_mask_v<Bytes, Abi>> {};

template<class V>
struct simd_float_traits : std::false_type {};
template<class T, class Abi>
struct simd_float_traits<basic_vec<T, Abi>>
    : std::bool_constant<is_enabled_vec_v<T, Abi> && std::is_floating_point_v<T>> {};

template<class V>
struct simd_integral_traits : std::false_type {};
template<class T, class Abi>
struct simd_integral_traits<basic_vec<T, Abi>>
    : std::bool_constant<is_enabled_vec_v<T, Abi> && std::is_integral_v<T> &&
                         !std::is_same_v<T, bool>> {};
} // namespace detail

template<class V>
concept simd_vec_type = detail::simd_vec_traits<std::remove_cvref_t<V>>::value;

template<class V>
concept simd_mask_type = detail::simd_mask_traits<std::remove_cvref_t<V>>::value;

template<class V>
concept simd_floating_point = detail::simd_float_traits<std::remove_cvref_t<V>>::value;

template<class V>
concept simd_integral = detail::simd_integral_traits<std::remove_cvref_t<V>>::value;

namespace detail {
template<class I>
inline constexpr bool is_integral_vec_v =
    simd_integral_traits<std::remove_cvref_t<I>>::value;
} // namespace detail

template<class I>
concept simd_integral_vec = detail::is_integral_vec_v<I>;

// [simd.traits] resize / rebind
template<simd_size_type N, class V>
struct resize;

template<simd_size_type N, class T, class Abi>
struct resize<N, basic_vec<T, Abi>> {
    static_assert(N >= 1 && N <= 64, "resize width out of range");
    using type = basic_vec<T, deduce_abi_t<T, N>>;
};

template<simd_size_type N, std::size_t Bytes, class Abi>
struct resize<N, basic_mask<Bytes, Abi>> {
    static_assert(N >= 1 && N <= 64, "resize width out of range");
    using type = basic_mask<Bytes, typename detail::deduce_abi_for_bytes_impl<Bytes, N>::type>;
};

template<simd_size_type N, class V>
using resize_t = typename resize<N, V>::type;

template<class T, class V>
struct rebind;

template<class T, class U, class Abi>
struct rebind<T, basic_vec<U, Abi>> {
    using type = basic_vec<T, deduce_abi_t<T, static_cast<simd_size_type>(simd_size_v<U, Abi>)>>;
};

template<class T, std::size_t Bytes, class Abi>
struct rebind<T, basic_mask<Bytes, Abi>> {
    using type = basic_mask<sizeof(T),
                            deduce_abi_t<T, static_cast<simd_size_type>(mask_size_v<Bytes, Abi>)>>;
};

template<class T, class V>
using rebind_t = typename rebind<T, V>::type;

template<class T, class U = typename T::value_type>
struct alignment {};

template<class T, class Abi, class U>
    requires (detail::is_vectorizable_v<U>)
struct alignment<basic_vec<T, Abi>, U> {
    static constexpr std::size_t value = alignof(
        detail::vector_t<U, detail::bit_ceil(static_cast<std::size_t>(simd_size_v<T, Abi>))>);
};

template<class T, class U = typename T::value_type>
inline constexpr std::size_t alignment_v = alignment<T, U>::value;

template<class T>
using deduced_vec_t = decltype(std::declval<const T&>() + std::declval<const T&>());


} // namespace mylib

#endif // MYLIB_SIMD_TRAITS_HPP