// Scalar fallback library (mylib_scalar).
//
// This translation unit contains every operation that is deliberately kept
// out of the SIMD headers: transcendental math, integer division/modulo and
// the few <cmath> helpers that have no element-wise vector equivalent.  The
// functions are explicitly instantiated here so the header can call them
// through the declarations in <mylib/simd/scalar_api.hpp>.

#include <mylib/simd/scalar_api.hpp>

#include <cmath>
#include <cstddef>
#include <limits>

namespace mylib::scalar {

namespace {

template<class T>
inline T from_double(double v) noexcept { return static_cast<T>(v); }

// Avoid depending on the C runtime's round() implementation (MSVC on ARM64
// miscompiles std::round for halfway cases in some builds).
template<class T>
inline T scalar_round_impl(T x) noexcept {
    const T t = std::trunc(x);
    const T frac = x - t;
    if (frac >= T(0.5)) return t + T(1);
    if (frac <= T(-0.5)) return t - T(1);
    return t;
}

} // namespace

// ---------------------------------------------------------------------------
// Integer division / modulo
// ---------------------------------------------------------------------------
template<class T>
void divide(const T* a, const T* b, T* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = static_cast<T>(a[i] / b[i]);
}

template<class T>
void modulo(const T* a, const T* b, T* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = static_cast<T>(a[i] % b[i]);
}

#define MYLIB_SCALAR_INSTANTIATE_INT(NAME, T) \
    template void NAME<T>(const T*, const T*, T*, std::size_t) noexcept;

#define MYLIB_SCALAR_INSTANTIATE_INT_TYPES(NAME) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, char) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, signed char) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, unsigned char) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, short) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, unsigned short) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, int) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, unsigned int) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, long) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, unsigned long) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, long long) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, unsigned long long) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, wchar_t) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, char8_t) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, char16_t) \
    MYLIB_SCALAR_INSTANTIATE_INT(NAME, char32_t)

MYLIB_SCALAR_INSTANTIATE_INT_TYPES(divide)
MYLIB_SCALAR_INSTANTIATE_INT_TYPES(modulo)

#undef MYLIB_SCALAR_INSTANTIATE_INT_TYPES
#undef MYLIB_SCALAR_INSTANTIATE_INT

// ---------------------------------------------------------------------------
// Math functions
// ---------------------------------------------------------------------------
#define MYLIB_SCALAR_INSTANTIATE_FP(NAME, T) \
    template void NAME<T>(const T*, T*, std::size_t) noexcept;

#define MYLIB_SCALAR_UNARY_IMPL(NAME, EXPR) \
    template<class T> \
    void NAME(const T* in, T* out, std::size_t n) noexcept { \
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<T>(EXPR); \
    } \
    MYLIB_SCALAR_INSTANTIATE_FP(NAME, float) \
    MYLIB_SCALAR_INSTANTIATE_FP(NAME, double)

MYLIB_SCALAR_UNARY_IMPL(acos, std::acos(in[i]))
MYLIB_SCALAR_UNARY_IMPL(asin, std::asin(in[i]))
MYLIB_SCALAR_UNARY_IMPL(atan, std::atan(in[i]))
MYLIB_SCALAR_UNARY_IMPL(acosh, std::acosh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(asinh, std::asinh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(atanh, std::atanh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(cos, std::cos(in[i]))
MYLIB_SCALAR_UNARY_IMPL(sin, std::sin(in[i]))
MYLIB_SCALAR_UNARY_IMPL(tan, std::tan(in[i]))
MYLIB_SCALAR_UNARY_IMPL(cosh, std::cosh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(sinh, std::sinh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(tanh, std::tanh(in[i]))
MYLIB_SCALAR_UNARY_IMPL(exp, std::exp(in[i]))
MYLIB_SCALAR_UNARY_IMPL(exp2, std::exp2(in[i]))
MYLIB_SCALAR_UNARY_IMPL(expm1, std::expm1(in[i]))
MYLIB_SCALAR_UNARY_IMPL(log, std::log(in[i]))
MYLIB_SCALAR_UNARY_IMPL(log10, std::log10(in[i]))
MYLIB_SCALAR_UNARY_IMPL(log1p, std::log1p(in[i]))
MYLIB_SCALAR_UNARY_IMPL(log2, std::log2(in[i]))
MYLIB_SCALAR_UNARY_IMPL(logb, std::logb(in[i]))
MYLIB_SCALAR_UNARY_IMPL(cbrt, std::cbrt(in[i]))
MYLIB_SCALAR_UNARY_IMPL(erf, std::erf(in[i]))
MYLIB_SCALAR_UNARY_IMPL(erfc, std::erfc(in[i]))
MYLIB_SCALAR_UNARY_IMPL(lgamma, std::lgamma(in[i]))
MYLIB_SCALAR_UNARY_IMPL(tgamma, std::tgamma(in[i]))
MYLIB_SCALAR_UNARY_IMPL(ceil, std::ceil(in[i]))
MYLIB_SCALAR_UNARY_IMPL(floor, std::floor(in[i]))
MYLIB_SCALAR_UNARY_IMPL(nearbyint, std::nearbyint(in[i]))
MYLIB_SCALAR_UNARY_IMPL(rint, std::rint(in[i]))
MYLIB_SCALAR_UNARY_IMPL(round, scalar_round_impl(in[i]))
MYLIB_SCALAR_UNARY_IMPL(trunc, std::trunc(in[i]))
MYLIB_SCALAR_UNARY_IMPL(fabs, std::fabs(in[i]))
MYLIB_SCALAR_UNARY_IMPL(sqrt, std::sqrt(in[i]))

#undef MYLIB_SCALAR_UNARY_IMPL

#define MYLIB_SCALAR_BINARY_IMPL(NAME, EXPR) \
    template<class T> \
    void NAME(const T* a, const T* b, T* out, std::size_t n) noexcept { \
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<T>(EXPR); \
    } \
    template void NAME<float>(const float*, const float*, float*, std::size_t) noexcept; \
    template void NAME<double>(const double*, const double*, double*, std::size_t) noexcept;

MYLIB_SCALAR_BINARY_IMPL(atan2, std::atan2(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(pow, std::pow(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(hypot, std::hypot(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(fmod, std::fmod(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(remainder, std::remainder(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(copysign, std::copysign(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(nextafter, std::nextafter(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(fdim, std::fdim(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(fmax, std::fmax(a[i], b[i]))
MYLIB_SCALAR_BINARY_IMPL(fmin, std::fmin(a[i], b[i]))

#undef MYLIB_SCALAR_BINARY_IMPL

#define MYLIB_SCALAR_TERNARY_IMPL(NAME, EXPR) \
    template<class T> \
    void NAME(const T* a, const T* b, const T* c, T* out, std::size_t n) noexcept { \
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<T>(EXPR); \
    } \
    template void NAME<float>(const float*, const float*, const float*, float*, std::size_t) noexcept; \
    template void NAME<double>(const double*, const double*, const double*, double*, std::size_t) noexcept;

MYLIB_SCALAR_TERNARY_IMPL(fma, std::fma(a[i], b[i], c[i]))
MYLIB_SCALAR_TERNARY_IMPL(lerp, std::lerp(a[i], b[i], c[i]))
MYLIB_SCALAR_TERNARY_IMPL(hypot3, std::hypot(a[i], b[i], c[i]))

#undef MYLIB_SCALAR_TERNARY_IMPL

// ---------------------------------------------------------------------------
// Functions with side results / integer results
// ---------------------------------------------------------------------------
#define MYLIB_SCALAR_SIDE_IMPL(NAME, OUTT, EXPR) \
    template<class T> \
    void NAME(const T* in, OUTT* out, std::size_t n) noexcept { \
        for (std::size_t i = 0; i < n; ++i) out[i] = EXPR; \
    } \
    template void NAME<float>(const float*, OUTT*, std::size_t) noexcept; \
    template void NAME<double>(const double*, OUTT*, std::size_t) noexcept;

MYLIB_SCALAR_SIDE_IMPL(ilogb, int, std::ilogb(in[i]))
MYLIB_SCALAR_SIDE_IMPL(lrint, long, std::lrint(in[i]))
MYLIB_SCALAR_SIDE_IMPL(llrint, long long, std::llrint(in[i]))
MYLIB_SCALAR_SIDE_IMPL(lround, long, static_cast<long>(scalar_round_impl(in[i])))
MYLIB_SCALAR_SIDE_IMPL(llround, long long, static_cast<long long>(scalar_round_impl(in[i])))
MYLIB_SCALAR_SIDE_IMPL(fpclassify, int, std::fpclassify(in[i]))

#undef MYLIB_SCALAR_SIDE_IMPL

#define MYLIB_SCALAR_INSTANTIATE_FREXP(T) \
    template void frexp<T>(const T*, T*, int*, std::size_t) noexcept;
#define MYLIB_SCALAR_INSTANTIATE_MODF(T) \
    template void modf<T>(const T*, T*, T*, std::size_t) noexcept;
#define MYLIB_SCALAR_INSTANTIATE_REMQUO(T) \
    template void remquo<T>(const T*, const T*, T*, int*, std::size_t) noexcept;

template<class T>
void frexp(const T* in, T* out, int* exp_out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        int e = 0;
        out[i] = static_cast<T>(std::frexp(in[i], &e));
        exp_out[i] = e;
    }
}
template<class T>
void modf(const T* in, T* out_frac, T* out_int, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        T ip = T(0);
        out_frac[i] = static_cast<T>(std::modf(in[i], &ip));
        out_int[i] = ip;
    }
}
template<class T>
void remquo(const T* a, const T* b, T* out, int* quo_out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        int q = 0;
        out[i] = static_cast<T>(std::remquo(a[i], b[i], &q));
        quo_out[i] = q;
    }
}

MYLIB_SCALAR_INSTANTIATE_FREXP(float)
MYLIB_SCALAR_INSTANTIATE_FREXP(double)
MYLIB_SCALAR_INSTANTIATE_MODF(float)
MYLIB_SCALAR_INSTANTIATE_MODF(double)
MYLIB_SCALAR_INSTANTIATE_REMQUO(float)
MYLIB_SCALAR_INSTANTIATE_REMQUO(double)

#undef MYLIB_SCALAR_INSTANTIATE_FREXP
#undef MYLIB_SCALAR_INSTANTIATE_MODF
#undef MYLIB_SCALAR_INSTANTIATE_REMQUO

// x * 2^n family.
#define MYLIB_SCALAR_EXP_IMPL(NAME, CALL) \
    template<class T, class I> \
    void NAME(const T* in, const I* e, T* out, std::size_t n) noexcept { \
        for (std::size_t i = 0; i < n; ++i) \
            out[i] = static_cast<T>(CALL(in[i], e[i])); \
    } \
    template void NAME<float, int>(const float*, const int*, float*, std::size_t) noexcept; \
    template void NAME<double, int>(const double*, const int*, double*, std::size_t) noexcept; \
    template void NAME<float, long>(const float*, const long*, float*, std::size_t) noexcept; \
    template void NAME<double, long>(const double*, const long*, double*, std::size_t) noexcept;

MYLIB_SCALAR_EXP_IMPL(ldexp, std::ldexp)
MYLIB_SCALAR_EXP_IMPL(scalbn, std::scalbn)
MYLIB_SCALAR_EXP_IMPL(scalbln, std::scalbln)

#undef MYLIB_SCALAR_EXP_IMPL

#undef MYLIB_SCALAR_INSTANTIATE_FP

} // namespace mylib::scalar