#pragma once
#ifndef MYLIB_SIMD_SCALAR_API_HPP
#define MYLIB_SIMD_SCALAR_API_HPP 1

// Scalar fallback kernels.
//
// Everything that cannot be expressed as a data-parallel element-wise
// operation on a vector register lives in the separate "mylib_scalar"
// library (see src/scalar.cpp).  The header only declares the kernels;
// the definitions are linked in from libmylib_scalar.
//
// The kernels are function templates explicitly instantiated for every
// supported element type in src/scalar.cpp, so callers never need to see
// the definitions.

#include <cstddef>

namespace mylib::scalar {

// Integer division and modulo (no SIMD instruction on x86-64 / AArch64).
template<class T>
void divide(const T* a, const T* b, T* out, std::size_t n) noexcept;
template<class T>
void modulo(const T* a, const T* b, T* out, std::size_t n) noexcept;

// Element-wise <cmath> functions for floating point types.
#define MYLIB_SCALAR_UNARY_FN(NAME) \
    template<class T> \
    void NAME(const T* in, T* out, std::size_t n) noexcept;
#define MYLIB_SCALAR_BINARY_FN(NAME) \
    template<class T> \
    void NAME(const T* a, const T* b, T* out, std::size_t n) noexcept;
#define MYLIB_SCALAR_TERNARY_FN(NAME) \
    template<class T> \
    void NAME(const T* a, const T* b, const T* c, T* out, std::size_t n) noexcept;

MYLIB_SCALAR_UNARY_FN(acos)
MYLIB_SCALAR_UNARY_FN(asin)
MYLIB_SCALAR_UNARY_FN(atan)
MYLIB_SCALAR_UNARY_FN(acosh)
MYLIB_SCALAR_UNARY_FN(asinh)
MYLIB_SCALAR_UNARY_FN(atanh)
MYLIB_SCALAR_UNARY_FN(cos)
MYLIB_SCALAR_UNARY_FN(sin)
MYLIB_SCALAR_UNARY_FN(tan)
MYLIB_SCALAR_UNARY_FN(cosh)
MYLIB_SCALAR_UNARY_FN(sinh)
MYLIB_SCALAR_UNARY_FN(tanh)
MYLIB_SCALAR_UNARY_FN(exp)
MYLIB_SCALAR_UNARY_FN(exp2)
MYLIB_SCALAR_UNARY_FN(expm1)
MYLIB_SCALAR_UNARY_FN(log)
MYLIB_SCALAR_UNARY_FN(log10)
MYLIB_SCALAR_UNARY_FN(log1p)
MYLIB_SCALAR_UNARY_FN(log2)
MYLIB_SCALAR_UNARY_FN(logb)
MYLIB_SCALAR_UNARY_FN(cbrt)
MYLIB_SCALAR_UNARY_FN(erf)
MYLIB_SCALAR_UNARY_FN(erfc)
MYLIB_SCALAR_UNARY_FN(lgamma)
MYLIB_SCALAR_UNARY_FN(tgamma)
MYLIB_SCALAR_UNARY_FN(ceil)
MYLIB_SCALAR_UNARY_FN(floor)
MYLIB_SCALAR_UNARY_FN(nearbyint)
MYLIB_SCALAR_UNARY_FN(rint)
MYLIB_SCALAR_UNARY_FN(round)
MYLIB_SCALAR_UNARY_FN(trunc)
MYLIB_SCALAR_UNARY_FN(fabs)
MYLIB_SCALAR_UNARY_FN(sqrt)

MYLIB_SCALAR_BINARY_FN(atan2)
MYLIB_SCALAR_BINARY_FN(pow)
MYLIB_SCALAR_BINARY_FN(hypot)
MYLIB_SCALAR_BINARY_FN(fmod)
MYLIB_SCALAR_BINARY_FN(remainder)
MYLIB_SCALAR_BINARY_FN(copysign)
MYLIB_SCALAR_BINARY_FN(nextafter)
MYLIB_SCALAR_BINARY_FN(fdim)
MYLIB_SCALAR_BINARY_FN(fmax)
MYLIB_SCALAR_BINARY_FN(fmin)

MYLIB_SCALAR_TERNARY_FN(fma)
MYLIB_SCALAR_TERNARY_FN(lerp)
MYLIB_SCALAR_TERNARY_FN(hypot3)

#undef MYLIB_SCALAR_UNARY_FN
#undef MYLIB_SCALAR_BINARY_FN
#undef MYLIB_SCALAR_TERNARY_FN

// Unary functions with a scalar (non element type) result or side result.
template<class T>
void ilogb(const T* in, int* out, std::size_t n) noexcept;
template<class T>
void lrint(const T* in, long* out, std::size_t n) noexcept;
template<class T>
void llrint(const T* in, long long* out, std::size_t n) noexcept;
template<class T>
void lround(const T* in, long* out, std::size_t n) noexcept;
template<class T>
void llround(const T* in, long long* out, std::size_t n) noexcept;
template<class T>
void fpclassify(const T* in, int* out, std::size_t n) noexcept;
template<class T>
void frexp(const T* in, T* out, int* exp_out, std::size_t n) noexcept;
template<class T>
void modf(const T* in, T* out_frac, T* out_int, std::size_t n) noexcept;
template<class T>
void remquo(const T* a, const T* b, T* out, int* quo_out, std::size_t n) noexcept;

// x with an integer exponent / amount.
template<class T, class I>
void ldexp(const T* in, const I* exp_in, T* out, std::size_t n) noexcept;
template<class T, class I>
void scalbn(const T* in, const I* exp_in, T* out, std::size_t n) noexcept;
template<class T, class I>
void scalbln(const T* in, const I* exp_in, T* out, std::size_t n) noexcept;

} // namespace mylib::scalar

#endif // MYLIB_SIMD_SCALAR_API_HPP
