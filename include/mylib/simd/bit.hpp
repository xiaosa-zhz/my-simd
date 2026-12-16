#pragma once
#ifndef MYLIB_SIMD_BIT_HPP
#define MYLIB_SIMD_BIT_HPP 1

#include <bit>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <mylib/simd/permute.hpp>

namespace mylib {

namespace detail {

template<class T>
using unsigned_t = std::make_unsigned_t<T>;

template<class T>
using signed_t = std::make_signed_t<T>;

// floor(x * 2^s) for whichever direction is requested.
template<class T, class S>
constexpr T shift_floor(T x, S s, bool invert) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;

    bool s_negative = false;
    unsigned long long magnitude = 0;
    if constexpr (std::is_signed_v<S>) {
        if (s < 0) {
            s_negative = true;
            magnitude = static_cast<unsigned long long>(-(s + 1)) + 1;
        } else {
            magnitude = static_cast<unsigned long long>(s);
        }
    } else {
        magnitude = static_cast<unsigned long long>(s);
    }
    const bool negative_exponent = invert ? !s_negative : s_negative;
    if (magnitude >= static_cast<unsigned long long>(N))
        magnitude = static_cast<unsigned long long>(N);

    if (!negative_exponent) {
        if (magnitude >= static_cast<unsigned long long>(N)) return static_cast<T>(0);
        return static_cast<T>(static_cast<U>(x) << static_cast<unsigned>(magnitude));
    }
    if (magnitude >= static_cast<unsigned long long>(N)) {
        if constexpr (std::is_signed_v<T>) return x < 0 ? static_cast<T>(-1) : static_cast<T>(0);
        else return static_cast<T>(0);
    }
    if (magnitude == 0) return x;
    const unsigned k = static_cast<unsigned>(magnitude);
    U u = static_cast<U>(x);
    U shifted = static_cast<U>(u >> k);
    if constexpr (std::is_signed_v<T>) {
        if (x < 0) shifted |= static_cast<U>(~U(0) << (N - k));
    }
    return static_cast<T>(shifted);
}

template<class T, class S>
constexpr T scalar_shl(T x, S s) noexcept {
    return shift_floor(x, s, false);
}

template<class T, class S>
constexpr T scalar_shr(T x, S s) noexcept {
    return shift_floor(x, s, true);
}

template<class T>
constexpr T scalar_bit_reverse(T x) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    U u = static_cast<U>(x);
    U r = 0;
    for (int i = 0; i < N; ++i) {
        r = static_cast<U>((r << 1) | (u & U(1)));
        u = static_cast<U>(u >> 1);
    }
    return static_cast<T>(r);
}

template<class T>
constexpr T scalar_rotl(T x, int s) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    U u = static_cast<U>(x);
    int r = s % N;
    if (r == 0) return static_cast<T>(u);
    if (r > 0) return static_cast<T>((u << r) | (u >> (N - r)));
    r = -r;
    return static_cast<T>((u >> r) | (u << (N - r)));
}

template<class T>
constexpr T scalar_rotr(T x, int s) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    U u = static_cast<U>(x);
    int r = s % N;
    if (r == 0) return static_cast<T>(u);
    if (r > 0) return static_cast<T>((u >> r) | (u << (N - r)));
    r = -r;
    return static_cast<T>((u << r) | (u >> (N - r)));
}

template<class T>
constexpr T scalar_bit_repeat(T x, int l) {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    if (l <= 0) return static_cast<T>(0);
    U u = static_cast<U>(x);
    U r = 0;
    for (int n = 0; n < N; ++n) {
        int src = n % l;
        if (src < N && ((u >> src) & U(1)) != 0)
            r = static_cast<U>(r | (U(1) << n));
    }
    return static_cast<T>(r);
}

template<class T>
constexpr T scalar_bit_compress(T x, T m) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    U ux = static_cast<U>(x);
    U um = static_cast<U>(m);
    U r = 0;
    int k = 0;
    for (int n = 0; n < N; ++n) {
        if (((um >> n) & U(1)) == 0) continue;
        if (((ux >> n) & U(1)) != 0)
            r = static_cast<U>(r | (U(1) << k));
        ++k;
    }
    return static_cast<T>(r);
}

template<class T>
constexpr T scalar_bit_expand(T x, T m) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr int N = std::numeric_limits<U>::digits;
    U ux = static_cast<U>(x);
    U um = static_cast<U>(m);
    U r = 0;
    int k = 0;
    for (int n = 0; n < N; ++n) {
        if (((um >> n) & U(1)) == 0) continue;
        if (((ux >> k) & U(1)) != 0)
            r = static_cast<U>(r | (U(1) << n));
        ++k;
    }
    return static_cast<T>(r);
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.bit] bit manipulation
// ---------------------------------------------------------------------------
template<simd_integral V>
constexpr V byteswap(const V& v) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return std::byteswap(v[i]);
    });
}

template<simd_integral V>
constexpr V bit_reverse(const V& v) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_reverse(v[i]);
    });
}

template<simd_integral V>
constexpr V bit_ceil(const V& v) {
    using T = typename V::value_type;
    using U = std::make_unsigned_t<T>;
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return static_cast<T>(std::bit_ceil(static_cast<U>(v[i])));
    });
}

template<simd_integral V>
constexpr V bit_floor(const V& v) noexcept {
    using T = typename V::value_type;
    using U = std::make_unsigned_t<T>;
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return static_cast<T>(std::bit_floor(static_cast<U>(v[i])));
    });
}

template<simd_integral V>
constexpr typename V::mask_type has_single_bit(const V& v) noexcept {
    using T = typename V::value_type;
    using U = std::make_unsigned_t<T>;
    return typename V::mask_type([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return std::has_single_bit(static_cast<U>(v[i]));
    });
}

template<simd_integral VX, simd_integral VS>
    requires (VX::width == VS::width &&
              sizeof(typename VX::value_type) == sizeof(typename VS::value_type))
constexpr VX shl(const VX& x, const VS& s) noexcept {
    return VX([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_shl(x[i], s[i]);
    });
}

template<simd_integral V, class S>
    requires (std::is_integral_v<S>)
constexpr V shl(const V& x, S s) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_shl(x[i], s);
    });
}

template<simd_integral VX, simd_integral VS>
    requires (VX::width == VS::width &&
              sizeof(typename VX::value_type) == sizeof(typename VS::value_type))
constexpr VX shr(const VX& x, const VS& s) noexcept {
    return VX([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_shr(x[i], s[i]);
    });
}

template<simd_integral V, class S>
    requires (std::is_integral_v<S>)
constexpr V shr(const V& x, S s) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_shr(x[i], s);
    });
}

template<simd_integral V>
constexpr V rotl(const V& v, int s) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_rotl(v[i], s);
    });
}

template<simd_integral V>
constexpr V rotr(const V& v, int s) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_rotr(v[i], s);
    });
}

template<simd_integral V0, simd_integral V1>
    requires (V0::width == V1::width)
constexpr V0 rotl(const V0& v, const V1& s) noexcept {
    return V0([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_rotl(v[i], static_cast<int>(s[i]));
    });
}

template<simd_integral V0, simd_integral V1>
    requires (V0::width == V1::width)
constexpr V0 rotr(const V0& v, const V1& s) noexcept {
    return V0([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_rotr(v[i], static_cast<int>(s[i]));
    });
}

template<simd_integral V0, simd_integral V1>
    requires (std::is_unsigned_v<typename V0::value_type> &&
              V0::width == V1::width &&
              sizeof(typename V0::value_type) == sizeof(typename V1::value_type))
constexpr V0 bit_repeat(const V0& v, const V1& l) {
    return V0([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_repeat(v[i], static_cast<int>(l[i]));
    });
}

template<simd_integral V>
    requires (std::is_unsigned_v<typename V::value_type>)
constexpr V bit_repeat(const V& v, int l) {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_repeat(v[i], l);
    });
}

#define MYLIB_SIMD_DEFINE_COUNT_FN(NAME, EXPR) \
    template<simd_integral V> \
    constexpr rebind_t<detail::signed_t<typename V::value_type>, V> NAME(const V& v) noexcept { \
        using R = rebind_t<detail::signed_t<typename V::value_type>, V>; \
        using U = detail::unsigned_t<typename V::value_type>; \
        using RT = typename R::value_type; \
        return R([&](auto ic) { \
            constexpr simd_size_type i = decltype(ic)::value; \
            U u = static_cast<U>(v[i]); \
            (void)u; \
            return static_cast<RT>(EXPR); \
        }); \
    }

MYLIB_SIMD_DEFINE_COUNT_FN(bit_width, std::bit_width(u))
MYLIB_SIMD_DEFINE_COUNT_FN(countl_zero, std::countl_zero(u))
MYLIB_SIMD_DEFINE_COUNT_FN(countl_one, std::countl_one(u))
MYLIB_SIMD_DEFINE_COUNT_FN(countr_zero, std::countr_zero(u))
MYLIB_SIMD_DEFINE_COUNT_FN(countr_one, std::countr_one(u))
MYLIB_SIMD_DEFINE_COUNT_FN(popcount, std::popcount(u))

#undef MYLIB_SIMD_DEFINE_COUNT_FN

template<simd_integral V>
requires (std::is_unsigned_v<typename V::value_type>)
constexpr V bit_compress(const V& v, const V& m) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_compress(v[i], m[i]);
    });
}

template<simd_integral V>
requires (std::is_unsigned_v<typename V::value_type>)
constexpr V bit_expand(const V& v, const V& m) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_expand(v[i], m[i]);
    });
}

template<simd_integral V>
requires (std::is_unsigned_v<typename V::value_type>)
constexpr V bit_compress(const V& v, typename V::value_type m) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_compress(v[i], m);
    });
}

template<simd_integral V>
requires (std::is_unsigned_v<typename V::value_type>)
constexpr V bit_expand(const V& v, typename V::value_type m) noexcept {
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_bit_expand(v[i], m);
    });
}

} // namespace mylib

#endif // MYLIB_SIMD_BIT_HPP
