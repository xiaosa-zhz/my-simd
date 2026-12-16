#pragma once
#ifndef MYLIB_SIMD_MATH_HPP
#define MYLIB_SIMD_MATH_HPP 1

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include <mylib/simd/vec.hpp>

namespace mylib {

namespace detail {

template<class T>
struct float_bits_type;
template<> struct float_bits_type<float> { using type = std::uint32_t; };
template<> struct float_bits_type<double> { using type = std::uint64_t; };
template<class T> using float_bits_t = typename float_bits_type<T>::type;

template<class T>
inline constexpr bool is_math_arg_v =
    std::is_arithmetic_v<std::remove_cvref_t<T>> ||
    simd_floating_point<std::remove_cvref_t<T>>;

template<class... Args>
struct first_math_vec;
template<>
struct first_math_vec<> {
    using type = void;
};
template<class A, class... Rest>
struct first_math_vec<A, Rest...> {
    using type = std::conditional_t<simd_floating_point<std::remove_cvref_t<A>>,
                                    std::remove_cvref_t<A>,
                                    typename first_math_vec<Rest...>::type>;
};
template<class... Args>
using first_math_vec_t = typename first_math_vec<Args...>::type;

template<class A, class V>
inline constexpr bool math_arg_compatible_v =
    !simd_floating_point<std::remove_cvref_t<A>> ||
    std::is_same_v<std::remove_cvref_t<A>, V>;

template<class... Args>
concept math_args_ok = (is_math_arg_v<Args> && ...) &&
                       (!std::is_void_v<first_math_vec_t<Args...>>) &&
                       (math_arg_compatible_v<Args, first_math_vec_t<Args...>> && ...);

template<class V, class X>
constexpr V to_math_vec(const X& x) {
    if constexpr (simd_floating_point<std::remove_cvref_t<X>>) {
        return x;
    } else {
        return V(static_cast<typename V::value_type>(x));
    }
}

template<class V, class Kernel, class CFn>
constexpr V math_unary(const V& x, Kernel kernel, CFn cfn) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(cfn(x[i]));
        });
    }
    auto in = vector_to_array<S, T, N>(vec_access<V>::raw(x));
    std::array<T, N> out{};
    kernel(in.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<class V, class Kernel, class CFn>
constexpr V math_binary(const V& a, const V& b, Kernel kernel, CFn cfn) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(cfn(a[i], b[i]));
        });
    }
    auto in_a = vector_to_array<S, T, N>(vec_access<V>::raw(a));
    auto in_b = vector_to_array<S, T, N>(vec_access<V>::raw(b));
    std::array<T, N> out{};
    kernel(in_a.data(), in_b.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<class V, class Kernel, class CFn>
constexpr V math_ternary(const V& a, const V& b, const V& c, Kernel kernel, CFn cfn) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(cfn(a[i], b[i], c[i]));
        });
    }
    auto in_a = vector_to_array<S, T, N>(vec_access<V>::raw(a));
    auto in_b = vector_to_array<S, T, N>(vec_access<V>::raw(b));
    auto in_c = vector_to_array<S, T, N>(vec_access<V>::raw(c));
    std::array<T, N> out{};
    kernel(in_a.data(), in_b.data(), in_c.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<class T>
constexpr T round_value(T x) noexcept {
    const T t = x < T(0) ? -std::floor(-x) : std::floor(x);
    const T frac = x - t;
    if (frac >= T(0.5)) return t + T(1);
    if (frac <= T(-0.5)) return t - T(1);
    return t;
}

template<class T>
constexpr int scalar_fpclassify(T x) noexcept {
    if (x != x) return FP_NAN;
    if (x == T(0)) return FP_ZERO;
    T ax = x < T(0) ? static_cast<T>(-x) : x;
    if (ax > (std::numeric_limits<T>::max)()) return FP_INFINITE;
    if (ax < (std::numeric_limits<T>::min)()) return FP_SUBNORMAL;
    return FP_NORMAL;
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.math] unary mathematical functions
// ---------------------------------------------------------------------------
#define MYLIB_SIMD_MATH_UNARY(NAME) \
    template<simd_floating_point V> \
    constexpr V NAME(const V& x) { \
        return detail::math_unary( \
            x, \
            [](const auto* in, auto* out, std::size_t n) { scalar::NAME(in, out, n); }, \
            [](auto value) { return std::NAME(value); }); \
    }

MYLIB_SIMD_MATH_UNARY(acos)
MYLIB_SIMD_MATH_UNARY(asin)
MYLIB_SIMD_MATH_UNARY(atan)
MYLIB_SIMD_MATH_UNARY(acosh)
MYLIB_SIMD_MATH_UNARY(asinh)
MYLIB_SIMD_MATH_UNARY(atanh)
MYLIB_SIMD_MATH_UNARY(cos)
MYLIB_SIMD_MATH_UNARY(sin)
MYLIB_SIMD_MATH_UNARY(tan)
MYLIB_SIMD_MATH_UNARY(cosh)
MYLIB_SIMD_MATH_UNARY(sinh)
MYLIB_SIMD_MATH_UNARY(tanh)
MYLIB_SIMD_MATH_UNARY(exp)
MYLIB_SIMD_MATH_UNARY(exp2)
MYLIB_SIMD_MATH_UNARY(expm1)
MYLIB_SIMD_MATH_UNARY(log)
MYLIB_SIMD_MATH_UNARY(log10)
MYLIB_SIMD_MATH_UNARY(log1p)
MYLIB_SIMD_MATH_UNARY(log2)
MYLIB_SIMD_MATH_UNARY(logb)
MYLIB_SIMD_MATH_UNARY(cbrt)
MYLIB_SIMD_MATH_UNARY(erf)
MYLIB_SIMD_MATH_UNARY(erfc)
MYLIB_SIMD_MATH_UNARY(lgamma)
MYLIB_SIMD_MATH_UNARY(tgamma)
MYLIB_SIMD_MATH_UNARY(ceil)
MYLIB_SIMD_MATH_UNARY(floor)
MYLIB_SIMD_MATH_UNARY(nearbyint)
MYLIB_SIMD_MATH_UNARY(rint)
MYLIB_SIMD_MATH_UNARY(trunc)
MYLIB_SIMD_MATH_UNARY(fabs)

// round() is implemented without relying on the C runtime's round().
template<simd_floating_point V>
constexpr V round(const V& x) {
    return detail::math_unary(
        x,
        [](const auto* in, auto* out, std::size_t n) { scalar::round(in, out, n); },
        [](auto value) { return detail::round_value(value); });
}
MYLIB_SIMD_MATH_UNARY(sqrt)

#undef MYLIB_SIMD_MATH_UNARY

// ---------------------------------------------------------------------------
// [simd.math] binary mathematical functions (vector / scalar combinations)
// ---------------------------------------------------------------------------
#define MYLIB_SIMD_MATH_BINARY(NAME) \
    template<class A, class B> \
        requires (detail::math_args_ok<A, B>) \
    constexpr detail::first_math_vec_t<A, B> NAME(const A& a, const B& b) { \
        using V = detail::first_math_vec_t<A, B>; \
        return detail::math_binary( \
            detail::to_math_vec<V>(a), detail::to_math_vec<V>(b), \
            [](const auto* x, const auto* y, auto* out, std::size_t n) { \
                scalar::NAME(x, y, out, n); \
            }, \
            [](auto x, auto y) { return std::NAME(x, y); }); \
    }

MYLIB_SIMD_MATH_BINARY(atan2)
MYLIB_SIMD_MATH_BINARY(pow)
MYLIB_SIMD_MATH_BINARY(hypot)
MYLIB_SIMD_MATH_BINARY(fmod)
MYLIB_SIMD_MATH_BINARY(remainder)
MYLIB_SIMD_MATH_BINARY(copysign)
MYLIB_SIMD_MATH_BINARY(nextafter)
MYLIB_SIMD_MATH_BINARY(fdim)
MYLIB_SIMD_MATH_BINARY(fmax)
MYLIB_SIMD_MATH_BINARY(fmin)

#undef MYLIB_SIMD_MATH_BINARY

// ---------------------------------------------------------------------------
// [simd.math] ternary mathematical functions
// ---------------------------------------------------------------------------
template<class A, class B, class C>
    requires (detail::math_args_ok<A, B, C>)
constexpr detail::first_math_vec_t<A, B, C> fma(const A& a, const B& b, const C& c) {
    using V = detail::first_math_vec_t<A, B, C>;
    return detail::math_ternary(
        detail::to_math_vec<V>(a), detail::to_math_vec<V>(b), detail::to_math_vec<V>(c),
        [](const auto* x, const auto* y, const auto* z, auto* out, std::size_t n) {
            scalar::fma(x, y, z, out, n);
        },
        [](auto x, auto y, auto z) { return std::fma(x, y, z); });
}

template<class A, class B, class C>
    requires (detail::math_args_ok<A, B, C>)
constexpr detail::first_math_vec_t<A, B, C> lerp(const A& a, const B& b, const C& c) {
    using V = detail::first_math_vec_t<A, B, C>;
    return detail::math_ternary(
        detail::to_math_vec<V>(a), detail::to_math_vec<V>(b), detail::to_math_vec<V>(c),
        [](const auto* x, const auto* y, const auto* z, auto* out, std::size_t n) {
            scalar::lerp(x, y, z, out, n);
        },
        [](auto x, auto y, auto z) { return std::lerp(x, y, z); });
}

template<class A, class B, class C>
    requires (detail::math_args_ok<A, B, C>)
constexpr detail::first_math_vec_t<A, B, C> hypot(const A& a, const B& b, const C& c) {
    using V = detail::first_math_vec_t<A, B, C>;
    return detail::math_ternary(
        detail::to_math_vec<V>(a), detail::to_math_vec<V>(b), detail::to_math_vec<V>(c),
        [](const auto* x, const auto* y, const auto* z, auto* out, std::size_t n) {
            scalar::hypot3(x, y, z, out, n);
        },
        [](auto x, auto y, auto z) { return std::hypot(x, y, z); });
}

// ---------------------------------------------------------------------------
// [simd.math] integer-result functions
// ---------------------------------------------------------------------------
#define MYLIB_SIMD_MATH_TO_INT(NAME, RET, STDNAME) \
    template<simd_floating_point V> \
    constexpr rebind_t<RET, V> NAME(const V& x) { \
        using T = typename V::value_type; \
        using R = rebind_t<RET, V>; \
        using RT = typename R::value_type; \
        using S = typename V::storage_type; \
        constexpr std::size_t N = V::padded; \
        if (std::is_constant_evaluated()) { \
            return R([&](auto ic) { \
                constexpr simd_size_type i = decltype(ic)::value; \
                return static_cast<RT>(STDNAME(x[i])); \
            }); \
        } \
        auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(x)); \
        std::array<RT, N> out{}; \
        scalar::NAME(in.data(), out.data(), V::width); \
        return R([&](auto ic) { \
            constexpr simd_size_type i = decltype(ic)::value; \
            return out[i]; \
        }); \
    }

MYLIB_SIMD_MATH_TO_INT(ilogb, int, std::ilogb)
MYLIB_SIMD_MATH_TO_INT(lrint, long, std::lrint)
MYLIB_SIMD_MATH_TO_INT(llrint, long long, std::llrint)
MYLIB_SIMD_MATH_TO_INT(lround, long, std::lround)
MYLIB_SIMD_MATH_TO_INT(llround, long long, std::llround)

#undef MYLIB_SIMD_MATH_TO_INT

template<simd_floating_point V>
constexpr rebind_t<int, V> fpclassify(const V& x) {
    using R = rebind_t<int, V>;
    return R([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return detail::scalar_fpclassify(x[i]);
    });
}

template<simd_floating_point V>
constexpr V frexp(const V& value, rebind_t<int, V>* exp) {
    using T = typename V::value_type;
    using R = rebind_t<int, V>;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        if (exp) {
            *exp = R([&](auto ic) {
                constexpr simd_size_type i = decltype(ic)::value;
                int e = 0;
                (void)std::frexp(value[i], &e);
                return e;
            });
        }
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            int e = 0;
            return static_cast<T>(std::frexp(value[i], &e));
        });
    }
    auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(value));
    std::array<T, N> out{};
    std::array<int, N> eout{};
    scalar::frexp(in.data(), out.data(), eout.data(), V::width);
    if (exp) {
        *exp = R([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return eout[i];
        });
    }
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<simd_floating_point V>
constexpr V modf(const V& value, V* iptr) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        if (iptr) {
            *iptr = V([&](auto ic) {
                constexpr simd_size_type i = decltype(ic)::value;
                T ip = T(0);
                (void)std::modf(value[i], &ip);
                return ip;
            });
        }
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            T ip = T(0);
            return static_cast<T>(std::modf(value[i], &ip));
        });
    }
    auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(value));
    std::array<T, N> frac{};
    std::array<T, N> whole{};
    scalar::modf(in.data(), frac.data(), whole.data(), V::width);
    if (iptr) {
        *iptr = V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return whole[i];
        });
    }
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return frac[i];
    });
}

template<simd_floating_point V>
constexpr V ldexp(const V& x, const rebind_t<int, V>& exp) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(std::ldexp(x[i], static_cast<int>(exp[i])));
        });
    }
    auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(x));
    std::array<int, N> e{};
    for (std::size_t i = 0; i < V::width; ++i)
        e[i] = static_cast<int>(exp[static_cast<simd_size_type>(i)]);
    std::array<T, N> out{};
    scalar::ldexp(in.data(), e.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<simd_floating_point V>
constexpr V scalbn(const V& x, const rebind_t<int, V>& exp) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(std::scalbn(x[i], static_cast<int>(exp[i])));
        });
    }
    auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(x));
    std::array<int, N> e{};
    for (std::size_t i = 0; i < V::width; ++i)
        e[i] = static_cast<int>(exp[static_cast<simd_size_type>(i)]);
    std::array<T, N> out{};
    scalar::scalbn(in.data(), e.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<simd_floating_point V>
constexpr V scalbln(const V& x, const rebind_t<long, V>& exp) {
    using T = typename V::value_type;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    if (std::is_constant_evaluated()) {
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return static_cast<T>(std::scalbln(x[i], static_cast<long>(exp[i])));
        });
    }
    auto in = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(x));
    std::array<long, N> e{};
    for (std::size_t i = 0; i < V::width; ++i)
        e[i] = static_cast<long>(exp[static_cast<simd_size_type>(i)]);
    std::array<T, N> out{};
    scalar::scalbln(in.data(), e.data(), out.data(), V::width);
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

template<class A, class B>
    requires (detail::math_args_ok<A, B>)
constexpr detail::first_math_vec_t<A, B>
remquo(const A& a, const B& b,
       rebind_t<int, detail::first_math_vec_t<A, B>>* quo) {
    using V = detail::first_math_vec_t<A, B>;
    using T = typename V::value_type;
    using R = rebind_t<int, V>;
    using S = typename V::storage_type;
    constexpr std::size_t N = V::padded;
    V va = detail::to_math_vec<V>(a);
    V vb = detail::to_math_vec<V>(b);
    if (std::is_constant_evaluated()) {
        if (quo) {
            *quo = R([&](auto ic) {
                constexpr simd_size_type i = decltype(ic)::value;
                int q = 0;
                (void)std::remquo(va[i], vb[i], &q);
                return q;
            });
        }
        return V([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            int q = 0;
            return static_cast<T>(std::remquo(va[i], vb[i], &q));
        });
    }
    auto in_a = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(va));
    auto in_b = detail::vector_to_array<S, T, N>(detail::vec_access<V>::raw(vb));
    std::array<T, N> out{};
    std::array<int, N> qout{};
    scalar::remquo(in_a.data(), in_b.data(), out.data(), qout.data(), V::width);
    if (quo) {
        *quo = R([&](auto ic) {
            constexpr simd_size_type i = decltype(ic)::value;
            return qout[i];
        });
    }
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        return out[i];
    });
}

// ---------------------------------------------------------------------------
// [simd.math] abs / fabs
// ---------------------------------------------------------------------------
template<simd_integral V>
    requires (std::is_signed_v<typename V::value_type>)
constexpr V abs(const V& x) {
    using T = typename V::value_type;
    return V([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        T v = x[i];
        return v < T(0) ? static_cast<T>(-v) : v;
    });
}

template<simd_floating_point V>
constexpr V abs(const V& x) {
    return fabs(x);
}

// ---------------------------------------------------------------------------
// [simd.math] classification and comparison predicates
// ---------------------------------------------------------------------------
template<simd_floating_point V>
constexpr typename V::mask_type isnan(const V& x) noexcept {
    return x != x;
}

template<simd_floating_point V>
constexpr typename V::mask_type isinf(const V& x) noexcept {
    using T = typename V::value_type;
    const T mx = (std::numeric_limits<T>::max)();
    return (x > V(mx)) | (x < V(-mx));
}

template<simd_floating_point V>
constexpr typename V::mask_type isfinite(const V& x) noexcept {
    using T = typename V::value_type;
    const T mx = (std::numeric_limits<T>::max)();
    return (x <= V(mx)) & (x >= V(-mx));
}

template<simd_floating_point V>
constexpr typename V::mask_type isnormal(const V& x) noexcept {
    using T = typename V::value_type;
    const T mn = (std::numeric_limits<T>::min)();
    const T mx = (std::numeric_limits<T>::max)();
    V ax = abs(x);
    return (ax >= V(mn)) & (ax <= V(mx));
}

template<simd_floating_point V>
constexpr typename V::mask_type signbit(const V& x) noexcept {
    using T = typename V::value_type;
    using U = detail::float_bits_t<T>;
    return typename V::mask_type([&](auto ic) {
        constexpr simd_size_type i = decltype(ic)::value;
        const U bits = std::bit_cast<U>(x[i]);
        return (bits & (U(1) << (sizeof(T) * 8 - 1))) != U(0);
    });
}

#define MYLIB_SIMD_MATH_PRED(NAME, OP) \
    template<class A, class B> \
        requires (detail::math_args_ok<A, B>) \
    constexpr typename detail::first_math_vec_t<A, B>::mask_type NAME(const A& a, const B& b) noexcept { \
        using V = detail::first_math_vec_t<A, B>; \
        V va = detail::to_math_vec<V>(a); \
        V vb = detail::to_math_vec<V>(b); \
        return va OP vb; \
    }

MYLIB_SIMD_MATH_PRED(isgreater, >)
MYLIB_SIMD_MATH_PRED(isgreaterequal, >=)
MYLIB_SIMD_MATH_PRED(isless, <)
MYLIB_SIMD_MATH_PRED(islessequal, <=)

#undef MYLIB_SIMD_MATH_PRED

template<class A, class B>
    requires (detail::math_args_ok<A, B>)
constexpr typename detail::first_math_vec_t<A, B>::mask_type
islessgreater(const A& a, const B& b) noexcept {
    using V = detail::first_math_vec_t<A, B>;
    V va = detail::to_math_vec<V>(a);
    V vb = detail::to_math_vec<V>(b);
    return (va < vb) | (vb < va);
}

template<class A, class B>
    requires (detail::math_args_ok<A, B>)
constexpr typename detail::first_math_vec_t<A, B>::mask_type
isunordered(const A& a, const B& b) noexcept {
    using V = detail::first_math_vec_t<A, B>;
    V va = detail::to_math_vec<V>(a);
    V vb = detail::to_math_vec<V>(b);
    return isnan(va) | isnan(vb);
}

} // namespace mylib

#endif // MYLIB_SIMD_MATH_HPP