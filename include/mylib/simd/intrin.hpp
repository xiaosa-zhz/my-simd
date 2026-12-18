#pragma once
#ifndef MYLIB_SIMD_INTRIN_HPP
#define MYLIB_SIMD_INTRIN_HPP 1

// Low-level SIMD storage and intrinsic backend.
//
// The library never uses compiler vector-extension types.  Element-wise
// operations are implemented with the hardware intrinsics available on x86
// (SSE2 / AVX / AVX2 / AVX-512F) and AArch64 (NEON).  Operations for which
// the target has no usable instruction (for example integer division) are
// implemented by the scalar fallback library or scalar loops.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(MYLIB_NO_INTRINSICS) || defined(MYLIB_NO_GCC_VECTOR_EXT)
#  define MYLIB_HAS_INTRINSICS 0
#  define MYLIB_INTRIN_X86 0
#  define MYLIB_INTRIN_NEON 0
#elif defined(__x86_64__) || defined(_M_X64) || \
    (defined(__i386__) && defined(__SSE2__)) || \
    (defined(_M_IX86_FP) && (_M_IX86_FP >= 2))
#  define MYLIB_HAS_INTRINSICS 1
#  define MYLIB_INTRIN_X86 1
#  define MYLIB_INTRIN_NEON 0
#  include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define MYLIB_HAS_INTRINSICS 1
#  define MYLIB_INTRIN_X86 0
#  define MYLIB_INTRIN_NEON 1
#  include <arm_neon.h>
#else
#  define MYLIB_HAS_INTRINSICS 0
#  define MYLIB_INTRIN_X86 0
#  define MYLIB_INTRIN_NEON 0
#endif

namespace mylib {
namespace detail {

template<class T, std::size_t N>
inline constexpr std::size_t vector_alignment_v =
    sizeof(T) * N > 64 ? 64 : sizeof(T) * N;

// Storage for N lanes of T.  It is an ordinary trivially-copyable object with
// exactly the ABI-requested size; intrinsic operations load/store whole
// chunks of it and keep any padding lanes zero.
template<class T, std::size_t N>
struct alignas(vector_alignment_v<T, N>) vector_t {
    using value_type = T;
    static constexpr std::size_t size = N;
    std::array<T, N> lanes{};

    constexpr T& operator[](std::size_t i) noexcept { return lanes[i]; }
    constexpr const T& operator[](std::size_t i) const noexcept { return lanes[i]; }
};

template<class V, class T, std::size_t N>
constexpr V vector_from_array(const std::array<T, N>& a) noexcept {
    V v{};
    v.lanes = a;
    return v;
}

template<class V, class T, std::size_t N>
constexpr std::array<T, N> vector_to_array(const V& v) noexcept {
    return v.lanes;
}

#if MYLIB_HAS_INTRINSICS

// Types handled by the intrinsic backend.  _Float16 and other exotic element
// types use the portable scalar path.
template<class T>
inline constexpr bool intrin_supported_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
     (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8));

namespace intrin {

#if MYLIB_INTRIN_X86

template<class T>
inline constexpr bool is_f32_v = std::is_same_v<T, float>;
template<class T>
inline constexpr bool is_f64_v = std::is_same_v<T, double>;

template<class T>
inline constexpr bool is_i32_v =
    std::is_integral_v<T> && sizeof(T) == 4;
template<class T>
inline constexpr bool is_i64_v =
    std::is_integral_v<T> && sizeof(T) == 8;

template<class T>
struct x86_chunk128 {
    using ireg = __m128i;
    static constexpr std::size_t bytes = 16;
    static constexpr std::size_t lanes = bytes / sizeof(T);

    static ireg zero() noexcept { return _mm_setzero_si128(); }
    static ireg ones() noexcept { return _mm_set1_epi32(-1); }

    static ireg load(const void* p) noexcept {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    }
    static void store(ireg v, void* p) noexcept {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    }

    static ireg splat(T value) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_set1_ps(value));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_set1_pd(value));
        } else if constexpr (sizeof(T) == 1) {
            return _mm_set1_epi8(std::bit_cast<std::int8_t>(value));
        } else if constexpr (sizeof(T) == 2) {
            return _mm_set1_epi16(std::bit_cast<std::int16_t>(value));
        } else if constexpr (sizeof(T) == 4) {
            return _mm_set1_epi32(std::bit_cast<std::int32_t>(value));
        } else {
            return _mm_set1_epi64x(std::bit_cast<std::int64_t>(value));
        }
    }

    static ireg add(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_add_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_add_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else if constexpr (sizeof(T) == 1) {
            return _mm_add_epi8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return _mm_add_epi16(a, b);
        } else if constexpr (sizeof(T) == 4) {
            return _mm_add_epi32(a, b);
        } else {
            return _mm_add_epi64(a, b);
        }
    }

    static ireg sub(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_sub_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_sub_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else if constexpr (sizeof(T) == 1) {
            return _mm_sub_epi8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return _mm_sub_epi16(a, b);
        } else if constexpr (sizeof(T) == 4) {
            return _mm_sub_epi32(a, b);
        } else {
            return _mm_sub_epi64(a, b);
        }
    }

    static ireg mul8(ireg a, ireg b) noexcept {
        const ireg z = zero();
        const ireg al = _mm_unpacklo_epi8(a, z);
        const ireg bl = _mm_unpacklo_epi8(b, z);
        const ireg ah = _mm_unpackhi_epi8(a, z);
        const ireg bh = _mm_unpackhi_epi8(b, z);
        ireg pl = _mm_mullo_epi16(al, bl);
        ireg ph = _mm_mullo_epi16(ah, bh);
        const ireg mask = _mm_set1_epi16(0x00ff);
        pl = _mm_and_si128(pl, mask);
        ph = _mm_and_si128(ph, mask);
        return _mm_packus_epi16(pl, ph);
    }

    static ireg mul32(ireg a, ireg b) noexcept {
        const ireg ev = _mm_mul_epu32(a, b);
        const ireg od = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
        const ireg t0 = _mm_unpacklo_epi32(ev, od);
        const ireg t1 = _mm_unpackhi_epi32(ev, od);
        return _mm_unpacklo_epi64(t0, t1);
    }

    static ireg mul64(ireg a, ireg b) noexcept {
        const ireg ah = _mm_srli_epi64(a, 32);
        const ireg bh = _mm_srli_epi64(b, 32);
        const ireg lo = _mm_mul_epu32(a, b);
        const ireg c1 = _mm_mul_epu32(a, bh);
        const ireg c2 = _mm_mul_epu32(ah, b);
        const ireg cross = _mm_add_epi64(c1, c2);
        return _mm_add_epi64(lo, _mm_slli_epi64(cross, 32));
    }

    static ireg mul(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_mul_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_mul_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else if constexpr (sizeof(T) == 1) {
            return mul8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return _mm_mullo_epi16(a, b);
        } else if constexpr (sizeof(T) == 4) {
            return mul32(a, b);
        } else {
            return mul64(a, b);
        }
    }

    static ireg div(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_div_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_div_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else {
            return a;
        }
    }

    static ireg neg(ireg a) noexcept {
        if constexpr (is_f32_v<T>) {
            const ireg sign = _mm_set1_epi32(std::numeric_limits<std::int32_t>::min());
            return _mm_xor_si128(a, sign);
        } else if constexpr (is_f64_v<T>) {
            const ireg sign = _mm_set1_epi64x(std::numeric_limits<std::int64_t>::min());
            return _mm_xor_si128(a, sign);
        } else {
            return sub(zero(), a);
        }
    }

    static ireg bit_and(ireg a, ireg b) noexcept { return _mm_and_si128(a, b); }
    static ireg bit_or(ireg a, ireg b) noexcept { return _mm_or_si128(a, b); }
    static ireg bit_xor(ireg a, ireg b) noexcept { return _mm_xor_si128(a, b); }
    static ireg bit_not(ireg a) noexcept { return _mm_xor_si128(a, ones()); }

    static ireg select(ireg mask, ireg a, ireg b) noexcept {
        return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
    }

    static ireg not_mask(ireg m) noexcept { return _mm_xor_si128(m, ones()); }

    static ireg eq64(ireg a, ireg b) noexcept {
        const ireg eq = _mm_cmpeq_epi32(a, b);
        const ireg lo = _mm_shuffle_epi32(eq, _MM_SHUFFLE(2, 2, 0, 0));
        const ireg hi = _mm_shuffle_epi32(eq, _MM_SHUFFLE(3, 3, 1, 1));
        return _mm_and_si128(lo, hi);
    }

    static ireg gt64(ireg a, ireg b) noexcept {
        const ireg lo_a = _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 2, 0, 0));
        const ireg lo_b = _mm_shuffle_epi32(b, _MM_SHUFFLE(2, 2, 0, 0));
        const ireg hi_a = _mm_srli_epi64(a, 32);
        const ireg hi_b = _mm_srli_epi64(b, 32);
        const ireg s = _mm_set1_epi32(std::numeric_limits<std::int32_t>::min());
        ireg hi_gt;
        ireg hi_eq;
        if constexpr (std::is_signed_v<T>) {
            hi_gt = _mm_cmpgt_epi32(hi_a, hi_b);
            hi_eq = _mm_cmpeq_epi32(hi_a, hi_b);
        } else {
            const ireg ha = _mm_xor_si128(hi_a, s);
            const ireg hb = _mm_xor_si128(hi_b, s);
            hi_gt = _mm_cmpgt_epi32(ha, hb);
            hi_eq = _mm_cmpeq_epi32(ha, hb);
        }
        const ireg lo_gt = _mm_cmpgt_epi32(_mm_xor_si128(lo_a, s), _mm_xor_si128(lo_b, s));
        const ireg even = _mm_set_epi32(0, -1, 0, -1);
        ireg r = _mm_or_si128(hi_gt, _mm_and_si128(hi_eq, lo_gt));
        r = _mm_and_si128(r, even);
        return _mm_shuffle_epi32(r, _MM_SHUFFLE(2, 2, 0, 0));
    }

    static ireg eqv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmpeq_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmpeq_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else if constexpr (sizeof(T) == 4) {
            return _mm_cmpeq_epi32(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return _mm_cmpeq_epi16(a, b);
        } else if constexpr (sizeof(T) == 1) {
            return _mm_cmpeq_epi8(a, b);
        } else {
            return eq64(a, b);
        }
    }

    static ireg gtv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmpgt_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmpgt_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (!std::is_signed_v<T>) {
                const ireg s = _mm_set1_epi32(std::numeric_limits<std::int32_t>::min());
                return _mm_cmpgt_epi32(_mm_xor_si128(a, s), _mm_xor_si128(b, s));
            }
            return _mm_cmpgt_epi32(a, b);
        } else if constexpr (sizeof(T) == 2) {
            if constexpr (!std::is_signed_v<T>) {
                const ireg s = _mm_set1_epi16(std::numeric_limits<std::int16_t>::min());
                return _mm_cmpgt_epi16(_mm_xor_si128(a, s), _mm_xor_si128(b, s));
            }
            return _mm_cmpgt_epi16(a, b);
        } else if constexpr (sizeof(T) == 1) {
            if constexpr (!std::is_signed_v<T>) {
                const ireg s = _mm_set1_epi8(std::numeric_limits<std::int8_t>::min());
                return _mm_cmpgt_epi8(_mm_xor_si128(a, s), _mm_xor_si128(b, s));
            }
            return _mm_cmpgt_epi8(a, b);
        } else {
            return gt64(a, b);
        }
    }

    static ireg ltv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmplt_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmplt_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else {
            return gtv(b, a);
        }
    }

    static ireg lev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmple_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmple_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else {
            return not_mask(gtv(a, b));
        }
    }

    static ireg gev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmpge_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmpge_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else {
            return not_mask(ltv(a, b));
        }
    }

    static ireg nev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm_castps_si128(_mm_cmpneq_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm_castpd_si128(_mm_cmpneq_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)));
        } else {
            return not_mask(eqv(a, b));
        }
    }

    static ireg cmp_lt(ireg a, ireg b) noexcept { return ltv(a, b); }
    static ireg cmp_le(ireg a, ireg b) noexcept { return lev(a, b); }
    static ireg cmp_gt(ireg a, ireg b) noexcept { return gtv(a, b); }
    static ireg cmp_ge(ireg a, ireg b) noexcept { return gev(a, b); }
    static ireg cmp_eq(ireg a, ireg b) noexcept { return eqv(a, b); }
    static ireg cmp_ne(ireg a, ireg b) noexcept { return nev(a, b); }

    static ireg shl_uniform(ireg a, unsigned count) noexcept {
        const ireg cnt = _mm_cvtsi32_si128(static_cast<int>(count));
        if constexpr (sizeof(T) == 2) {
            return _mm_sll_epi16(a, cnt);
        } else if constexpr (sizeof(T) == 4) {
            return _mm_sll_epi32(a, cnt);
        } else if constexpr (sizeof(T) == 8) {
            return _mm_sll_epi64(a, cnt);
        } else {
            return a;
        }
    }

    static ireg shr_uniform(ireg a, unsigned count) noexcept {
        const ireg cnt = _mm_cvtsi32_si128(static_cast<int>(count));
        if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_signed_v<T>) return _mm_sra_epi16(a, cnt);
            else return _mm_srl_epi16(a, cnt);
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>) return _mm_sra_epi32(a, cnt);
            else return _mm_srl_epi32(a, cnt);
        } else if constexpr (sizeof(T) == 8) {
            if constexpr (!std::is_signed_v<T>) {
                return _mm_srl_epi64(a, cnt);
            } else {
                const ireg logical = _mm_srl_epi64(a, cnt);
                const ireg sign = gt64(zero(), a);
                const ireg top = _mm_sll_epi64(ones(), _mm_cvtsi32_si128(static_cast<int>(64 - count)));
                return _mm_or_si128(logical, _mm_and_si128(sign, top));
            }
        } else {
            return a;
        }
    }

    static ireg shift_scalar(ireg a, ireg counts, bool left) noexcept {
        alignas(16) T va[lanes];
        alignas(16) T vc[lanes];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(va), a);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(vc), counts);
        for (std::size_t i = 0; i < lanes; ++i) {
            if (left) va[i] = static_cast<T>(va[i] << vc[i]);
            else va[i] = static_cast<T>(va[i] >> vc[i]);
        }
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(va));
    }

    static bool uniform_counts(ireg counts, T* out) noexcept {
        alignas(16) T vc[lanes];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(vc), counts);
        out[0] = vc[0];
        for (std::size_t i = 1; i < lanes; ++i) {
            if (vc[i] != vc[0]) return false;
        }
        return true;
    }

    static ireg shl(ireg a, ireg counts) noexcept {
        if constexpr (!std::is_integral_v<T> || sizeof(T) == 1) {
            return shift_scalar(a, counts, true);
        } else {
            T c{};
            if (uniform_counts(counts, &c)) return shl_uniform(a, static_cast<unsigned>(c));
            return shift_scalar(a, counts, true);
        }
    }

    static ireg shr(ireg a, ireg counts) noexcept {
        if constexpr (!std::is_integral_v<T> || sizeof(T) == 1) {
            return shift_scalar(a, counts, false);
        } else {
            T c{};
            if (uniform_counts(counts, &c)) return shr_uniform(a, static_cast<unsigned>(c));
            return shift_scalar(a, counts, false);
        }
    }
};

#if defined(__AVX__) || defined(__AVX2__)
template<class T>
struct x86_chunk256 {
    using ireg = __m256i;
    static constexpr std::size_t bytes = 32;
    static constexpr std::size_t lanes = bytes / sizeof(T);

    static ireg zero() noexcept { return _mm256_setzero_si256(); }
    static ireg load(const void* p) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store(ireg v, void* p) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    }

    static ireg splat(T value) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_set1_ps(value));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_set1_pd(value));
        } else {
            return _mm256_set1_epi32(std::bit_cast<std::int32_t>(value));
        }
    }

    static ireg add(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_add_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_add_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_add_epi32(a, b);
        }
    }

    static ireg sub(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_sub_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_sub_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_sub_epi32(a, b);
        }
    }

    static ireg mul(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_mul_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_mul_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_mullo_epi32(a, b);
        }
    }

    static ireg div(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_div_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_div_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return a;
        }
    }

    static ireg neg(ireg a) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_xor_ps(_mm256_castsi256_ps(a), _mm256_set1_ps(-0.0f)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_xor_pd(_mm256_castsi256_pd(a), _mm256_set1_pd(-0.0)));
        } else {
            return _mm256_sub_epi32(zero(), a);
        }
    }

    static ireg bit_and(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_and_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_and_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_and_si256(a, b);
        }
    }
    static ireg bit_or(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_or_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_or_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_or_si256(a, b);
        }
    }
    static ireg bit_xor(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_xor_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_xor_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
        } else {
            return _mm256_xor_si256(a, b);
        }
    }
    static ireg bit_not(ireg a) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_xor_ps(_mm256_castsi256_ps(a),
                _mm256_castsi256_ps(_mm256_set1_epi32(-1))));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_xor_pd(_mm256_castsi256_pd(a),
                _mm256_castsi256_pd(_mm256_set1_epi32(-1))));
        } else {
            return _mm256_xor_si256(a, _mm256_set1_epi32(-1));
        }
    }

    static ireg select(ireg mask, ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            const __m256 m = _mm256_castsi256_ps(mask);
            return _mm256_castps_si256(_mm256_or_ps(
                _mm256_and_ps(m, _mm256_castsi256_ps(a)),
                _mm256_andnot_ps(m, _mm256_castsi256_ps(b))));
        } else if constexpr (is_f64_v<T>) {
            const __m256d m = _mm256_castsi256_pd(mask);
            return _mm256_castpd_si256(_mm256_or_pd(
                _mm256_and_pd(m, _mm256_castsi256_pd(a)),
                _mm256_andnot_pd(m, _mm256_castsi256_pd(b))));
        } else {
            return _mm256_or_si256(_mm256_and_si256(mask, a),
                                   _mm256_andnot_si256(mask, b));
        }
    }

    static ireg not_mask(ireg m) noexcept { return _mm256_xor_si256(m, _mm256_set1_epi32(-1)); }

    static ireg eqv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_EQ_OQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_EQ_OQ));
        } else {
            return _mm256_cmpeq_epi32(a, b);
        }
    }

    static ireg gtv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_GT_OQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_GT_OQ));
        } else {
            if constexpr (!std::is_signed_v<T>) {
                const ireg s = _mm256_set1_epi32(std::numeric_limits<std::int32_t>::min());
                return _mm256_cmpgt_epi32(_mm256_xor_si256(a, s), _mm256_xor_si256(b, s));
            }
            return _mm256_cmpgt_epi32(a, b);
        }
    }

    static ireg ltv(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_LT_OQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_LT_OQ));
        } else {
            return gtv(b, a);
        }
    }

    static ireg lev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_LE_OQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_LE_OQ));
        } else {
            return not_mask(gtv(a, b));
        }
    }

    static ireg gev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_GE_OQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_GE_OQ));
        } else {
            return not_mask(ltv(a, b));
        }
    }

    static ireg nev(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm256_castps_si256(_mm256_cmp_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _CMP_NEQ_UQ));
        } else if constexpr (is_f64_v<T>) {
            return _mm256_castpd_si256(_mm256_cmp_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _CMP_NEQ_UQ));
        } else {
            return not_mask(eqv(a, b));
        }
    }

    static ireg cmp_lt(ireg a, ireg b) noexcept { return ltv(a, b); }
    static ireg cmp_le(ireg a, ireg b) noexcept { return lev(a, b); }
    static ireg cmp_gt(ireg a, ireg b) noexcept { return gtv(a, b); }
    static ireg cmp_ge(ireg a, ireg b) noexcept { return gev(a, b); }
    static ireg cmp_eq(ireg a, ireg b) noexcept { return eqv(a, b); }
    static ireg cmp_ne(ireg a, ireg b) noexcept { return nev(a, b); }

    static ireg shl(ireg a, ireg counts) noexcept {
        if constexpr (is_i32_v<T>) {
            return _mm256_sllv_epi32(a, counts);
        } else {
            return a;
        }
    }
    static ireg shr(ireg a, ireg counts) noexcept {
        if constexpr (is_i32_v<T>) {
            if constexpr (std::is_signed_v<T>) return _mm256_srav_epi32(a, counts);
            else return _mm256_srlv_epi32(a, counts);
        } else {
            return a;
        }
    }
};
#endif // __AVX__ || __AVX2__

#if defined(__AVX512F__)
template<class T>
struct x86_chunk512 {
    using ireg = __m512i;
    static constexpr std::size_t bytes = 64;
    static constexpr std::size_t lanes = bytes / sizeof(T);

    static ireg zero() noexcept { return _mm512_setzero_si512(); }
    static ireg ones32() noexcept { return _mm512_set1_epi32(-1); }
    static ireg load(const void* p) noexcept { return _mm512_loadu_si512(p); }
    static void store(ireg v, void* p) noexcept { _mm512_storeu_si512(p, v); }

    static ireg splat(T value) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm512_castps_si512(_mm512_set1_ps(value));
        } else if constexpr (is_f64_v<T>) {
            return _mm512_castpd_si512(_mm512_set1_pd(value));
        } else {
            return _mm512_set1_epi32(std::bit_cast<std::int32_t>(value));
        }
    }

    static ireg add(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm512_castps_si512(_mm512_add_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm512_castpd_si512(_mm512_add_pd(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b)));
        } else {
            return _mm512_add_epi32(a, b);
        }
    }

    static ireg sub(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm512_castps_si512(_mm512_sub_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm512_castpd_si512(_mm512_sub_pd(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b)));
        } else {
            return _mm512_sub_epi32(a, b);
        }
    }

    static ireg mul(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm512_castps_si512(_mm512_mul_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm512_castpd_si512(_mm512_mul_pd(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b)));
        } else {
            return _mm512_mullo_epi32(a, b);
        }
    }

    static ireg div(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return _mm512_castps_si512(_mm512_div_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b)));
        } else if constexpr (is_f64_v<T>) {
            return _mm512_castpd_si512(_mm512_div_pd(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b)));
        } else {
            return a;
        }
    }

    static ireg neg(ireg a) noexcept {
        if constexpr (is_f32_v<T>) {
            const ireg sign = _mm512_set1_epi32(std::numeric_limits<std::int32_t>::min());
            return _mm512_xor_si512(a, sign);
        } else if constexpr (is_f64_v<T>) {
            const ireg sign = _mm512_set1_epi64(std::numeric_limits<std::int64_t>::min());
            return _mm512_xor_si512(a, sign);
        } else {
            return _mm512_sub_epi32(zero(), a);
        }
    }

    static ireg bit_and(ireg a, ireg b) noexcept { return _mm512_and_si512(a, b); }
    static ireg bit_or(ireg a, ireg b) noexcept { return _mm512_or_si512(a, b); }
    static ireg bit_xor(ireg a, ireg b) noexcept { return _mm512_xor_si512(a, b); }
    static ireg bit_not(ireg a) noexcept { return _mm512_xor_si512(a, ones32()); }

    static ireg select(ireg mask, ireg a, ireg b) noexcept {
        return _mm512_or_si512(_mm512_and_si512(mask, a), _mm512_andnot_si512(mask, b));
    }

    static ireg from_mask32(__mmask16 k) noexcept {
        return _mm512_mask_blend_epi32(k, zero(), ones32());
    }
    static ireg from_mask64(__mmask8 k) noexcept {
        const ireg ones = _mm512_set1_epi64(static_cast<std::int64_t>(-1));
        return _mm512_mask_blend_epi64(k, zero(), ones);
    }

    static ireg cmp_lt(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_LT_OQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_LT_OQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmplt_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmplt_epu32_mask(a, b));
        }
    }
    static ireg cmp_le(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_LE_OQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_LE_OQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmple_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmple_epu32_mask(a, b));
        }
    }
    static ireg cmp_gt(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_GT_OQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_GT_OQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmpgt_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmpgt_epu32_mask(a, b));
        }
    }
    static ireg cmp_ge(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_GE_OQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_GE_OQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmpge_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmpge_epu32_mask(a, b));
        }
    }
    static ireg cmp_eq(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_EQ_OQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_EQ_OQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmpeq_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmpeq_epu32_mask(a, b));
        }
    }
    static ireg cmp_ne(ireg a, ireg b) noexcept {
        if constexpr (is_f32_v<T>) {
            return from_mask32(_mm512_cmp_ps_mask(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), _CMP_NEQ_UQ));
        } else if constexpr (is_f64_v<T>) {
            return from_mask64(_mm512_cmp_pd_mask(_mm512_castsi512_pd(a), _mm512_castsi512_pd(b), _CMP_NEQ_UQ));
        } else if constexpr (std::is_signed_v<T>) {
            return from_mask32(_mm512_cmpneq_epi32_mask(a, b));
        } else {
            return from_mask32(_mm512_cmpneq_epu32_mask(a, b));
        }
    }

    static ireg shl(ireg a, ireg counts) noexcept {
        if constexpr (is_i32_v<T>) return _mm512_sllv_epi32(a, counts);
        else return a;
    }
    static ireg shr(ireg a, ireg counts) noexcept {
        if constexpr (is_i32_v<T>) {
            if constexpr (std::is_signed_v<T>) return _mm512_srav_epi32(a, counts);
            else return _mm512_srlv_epi32(a, counts);
        } else {
            return a;
        }
    }
};
#endif // __AVX512F__

template<class T>
struct x86_chunk_selector {
#if defined(__AVX512F__)
    using type = std::conditional_t<
        is_f32_v<T> || is_f64_v<T> || is_i32_v<T>,
        x86_chunk512<T>, x86_chunk128<T>>;
#elif defined(__AVX2__)
    using type = std::conditional_t<
        is_f32_v<T> || is_f64_v<T> || is_i32_v<T>,
        x86_chunk256<T>, x86_chunk128<T>>;
#elif defined(__AVX__)
    using type = std::conditional_t<
        is_f32_v<T> || is_f64_v<T>,
        x86_chunk256<T>, x86_chunk128<T>>;
#else
    using type = x86_chunk128<T>;
#endif
};

#endif // MYLIB_INTRIN_X86

#if MYLIB_INTRIN_NEON

template<class T>
struct neon_chunk {
    using ireg = uint8x16_t;
    static constexpr std::size_t bytes = 16;
    static constexpr std::size_t lanes = bytes / sizeof(T);

    static ireg zero() noexcept { return vdupq_n_u8(0); }
    static ireg load(const void* p) noexcept {
        return vld1q_u8(reinterpret_cast<const std::uint8_t*>(p));
    }
    static void store(ireg v, void* p) noexcept {
        vst1q_u8(reinterpret_cast<std::uint8_t*>(p), v);
    }

    static ireg splat(T value) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vdupq_n_f32(value));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vdupq_n_f64(value));
        } else if constexpr (sizeof(T) == 1) {
            return vdupq_n_u8(std::bit_cast<std::uint8_t>(value));
        } else if constexpr (sizeof(T) == 2) {
            return vreinterpretq_u8_u16(vdupq_n_u16(std::bit_cast<std::uint16_t>(value)));
        } else if constexpr (sizeof(T) == 4) {
            return vreinterpretq_u8_u32(vdupq_n_u32(std::bit_cast<std::uint32_t>(value)));
        } else {
            return vreinterpretq_u8_u64(vdupq_n_u64(std::bit_cast<std::uint64_t>(value)));
        }
    }

    static ireg add(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vaddq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vaddq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        } else if constexpr (sizeof(T) == 1) {
            return vaddq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return vreinterpretq_u8_u16(vaddq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            return vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            return vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg sub(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vsubq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vsubq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        } else if constexpr (sizeof(T) == 1) {
            return vsubq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return vreinterpretq_u8_u16(vsubq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            return vreinterpretq_u8_u32(vsubq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            return vreinterpretq_u8_u64(vsubq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg mul64(ireg a, ireg b) noexcept {
        const uint32x4_t x = vreinterpretq_u32_u8(a);
        const uint32x4_t y = vreinterpretq_u32_u8(b);
        const uint32x2_t xl = vget_low_u32(vuzp1q_u32(x, x));
        const uint32x2_t xh = vget_low_u32(vuzp2q_u32(x, x));
        const uint32x2_t yl = vget_low_u32(vuzp1q_u32(y, y));
        const uint32x2_t yh = vget_low_u32(vuzp2q_u32(y, y));
        const uint64x2_t lo = vmull_u32(xl, yl);
        const uint64x2_t c1 = vmull_u32(xl, yh);
        const uint64x2_t c2 = vmull_u32(xh, yl);
        const uint64x2_t cross = vaddq_u64(c1, c2);
        const uint64x2_t res = vaddq_u64(lo, vshlq_n_u64(cross, 32));
        return vreinterpretq_u8_u64(res);
    }

    static ireg mul(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vmulq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vmulq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        } else if constexpr (sizeof(T) == 1) {
            return vmulq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            return vreinterpretq_u8_u16(vmulq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            return vreinterpretq_u8_u32(vmulq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            return mul64(a, b);
        }
    }

    static ireg div(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vdivq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vdivq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        } else {
            return a;
        }
    }

    static ireg neg(ireg a) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return vreinterpretq_u8_f32(vnegq_f32(vreinterpretq_f32_u8(a)));
        } else if constexpr (std::is_same_v<T, double>) {
            return vreinterpretq_u8_f64(vnegq_f64(vreinterpretq_f64_u8(a)));
        } else if constexpr (sizeof(T) == 1) {
            return vsubq_u8(zero(), a);
        } else if constexpr (sizeof(T) == 2) {
            return vreinterpretq_u8_u16(vsubq_u16(vdupq_n_u16(0), vreinterpretq_u16_u8(a)));
        } else if constexpr (sizeof(T) == 4) {
            return vreinterpretq_u8_u32(vsubq_u32(vdupq_n_u32(0), vreinterpretq_u32_u8(a)));
        } else {
            return vreinterpretq_u8_u64(vsubq_u64(vdupq_n_u64(0), vreinterpretq_u64_u8(a)));
        }
    }

    static ireg bit_and(ireg a, ireg b) noexcept { return vandq_u8(a, b); }
    static ireg bit_or(ireg a, ireg b) noexcept { return vorrq_u8(a, b); }
    static ireg bit_xor(ireg a, ireg b) noexcept { return veorq_u8(a, b); }
    static ireg bit_not(ireg a) noexcept { return vmvnq_u8(a); }

    static ireg select(ireg mask, ireg a, ireg b) noexcept {
        return vbslq_u8(mask, a, b);
    }

    static ireg cmp_lt(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>)
            return vreinterpretq_u8_u32(vcltq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        else if constexpr (std::is_same_v<T, double>)
            return vreinterpretq_u8_u64(vcltq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        else if constexpr (sizeof(T) == 1) {
            if constexpr (std::is_signed_v<T>)
                return vcltq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
            else return vcltq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u16(vcltq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
            else return vreinterpretq_u8_u16(vcltq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u32(vcltq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
            else return vreinterpretq_u8_u32(vcltq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u64(vcltq_s64(vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)));
            else return vreinterpretq_u8_u64(vcltq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg cmp_le(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>)
            return vreinterpretq_u8_u32(vcleq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        else if constexpr (std::is_same_v<T, double>)
            return vreinterpretq_u8_u64(vcleq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        else if constexpr (sizeof(T) == 1) {
            if constexpr (std::is_signed_v<T>)
                return vcleq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
            else return vcleq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u16(vcleq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
            else return vreinterpretq_u8_u16(vcleq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u32(vcleq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
            else return vreinterpretq_u8_u32(vcleq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u64(vcleq_s64(vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)));
            else return vreinterpretq_u8_u64(vcleq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg cmp_gt(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>)
            return vreinterpretq_u8_u32(vcgtq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        else if constexpr (std::is_same_v<T, double>)
            return vreinterpretq_u8_u64(vcgtq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        else if constexpr (sizeof(T) == 1) {
            if constexpr (std::is_signed_v<T>)
                return vcgtq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
            else return vcgtq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u16(vcgtq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
            else return vreinterpretq_u8_u16(vcgtq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u32(vcgtq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
            else return vreinterpretq_u8_u32(vcgtq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u64(vcgtq_s64(vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)));
            else return vreinterpretq_u8_u64(vcgtq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg cmp_ge(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>)
            return vreinterpretq_u8_u32(vcgeq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        else if constexpr (std::is_same_v<T, double>)
            return vreinterpretq_u8_u64(vcgeq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        else if constexpr (sizeof(T) == 1) {
            if constexpr (std::is_signed_v<T>)
                return vcgeq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
            else return vcgeq_u8(a, b);
        } else if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u16(vcgeq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
            else return vreinterpretq_u8_u16(vcgeq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u32(vcgeq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
            else return vreinterpretq_u8_u32(vcgeq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        } else {
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_u64(vcgeq_s64(vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)));
            else return vreinterpretq_u8_u64(vcgeq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        }
    }

    static ireg cmp_eq(ireg a, ireg b) noexcept {
        if constexpr (std::is_same_v<T, float>)
            return vreinterpretq_u8_u32(vceqq_f32(vreinterpretq_f32_u8(a), vreinterpretq_f32_u8(b)));
        else if constexpr (std::is_same_v<T, double>)
            return vreinterpretq_u8_u64(vceqq_f64(vreinterpretq_f64_u8(a), vreinterpretq_f64_u8(b)));
        else if constexpr (sizeof(T) == 1) return vceqq_u8(a, b);
        else if constexpr (sizeof(T) == 2)
            return vreinterpretq_u8_u16(vceqq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        else if constexpr (sizeof(T) == 4)
            return vreinterpretq_u8_u32(vceqq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        else return vreinterpretq_u8_u64(vceqq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
    }

    static ireg cmp_ne(ireg a, ireg b) noexcept { return bit_not(cmp_eq(a, b)); }

    static ireg shift_left(ireg a, ireg counts) noexcept {
        if constexpr (sizeof(T) == 1) {
            const int8x16_t c = vreinterpretq_s8_u8(counts);
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s8(vshlq_s8(vreinterpretq_s8_u8(a), c));
            else return vshlq_u8(a, c);
        } else if constexpr (sizeof(T) == 2) {
            const int16x8_t c = vreinterpretq_s16_u8(counts);
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s16(vshlq_s16(vreinterpretq_s16_u8(a), c));
            else return vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(a), c));
        } else if constexpr (sizeof(T) == 4) {
            const int32x4_t c = vreinterpretq_s32_u8(counts);
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s32(vshlq_s32(vreinterpretq_s32_u8(a), c));
            else return vreinterpretq_u8_u32(vshlq_u32(vreinterpretq_u32_u8(a), c));
        } else {
            const int64x2_t c = vreinterpretq_s64_u8(counts);
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s64(vshlq_s64(vreinterpretq_s64_u8(a), c));
            else return vreinterpretq_u8_u64(vshlq_u64(vreinterpretq_u64_u8(a), c));
        }
    }

    static ireg shift_right(ireg a, ireg counts) noexcept {
        if constexpr (sizeof(T) == 1) {
            const int8x16_t c = vsubq_s8(vdupq_n_s8(0), vreinterpretq_s8_u8(counts));
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s8(vshlq_s8(vreinterpretq_s8_u8(a), c));
            else return vshlq_u8(a, c);
        } else if constexpr (sizeof(T) == 2) {
            const int16x8_t c = vsubq_s16(vdupq_n_s16(0), vreinterpretq_s16_u8(counts));
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s16(vshlq_s16(vreinterpretq_s16_u8(a), c));
            else return vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(a), c));
        } else if constexpr (sizeof(T) == 4) {
            const int32x4_t c = vsubq_s32(vdupq_n_s32(0), vreinterpretq_s32_u8(counts));
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s32(vshlq_s32(vreinterpretq_s32_u8(a), c));
            else return vreinterpretq_u8_u32(vshlq_u32(vreinterpretq_u32_u8(a), c));
        } else {
            const int64x2_t c = vsubq_s64(vdupq_n_s64(0), vreinterpretq_s64_u8(counts));
            if constexpr (std::is_signed_v<T>)
                return vreinterpretq_u8_s64(vshlq_s64(vreinterpretq_s64_u8(a), c));
            else return vreinterpretq_u8_u64(vshlq_u64(vreinterpretq_u64_u8(a), c));
        }
    }

    static ireg shl(ireg a, ireg counts) noexcept {
        if constexpr (std::is_integral_v<T>) return shift_left(a, counts);
        else return a;
    }
    static ireg shr(ireg a, ireg counts) noexcept {
        if constexpr (std::is_integral_v<T>) return shift_right(a, counts);
        else return a;
    }
};

#endif // MYLIB_INTRIN_NEON

template<class T>
struct chunk_selector;

#if MYLIB_INTRIN_X86
template<class T>
struct chunk_selector { using type = typename x86_chunk_selector<T>::type; };
#elif MYLIB_INTRIN_NEON
template<class T>
struct chunk_selector { using type = neon_chunk<T>; };
#endif

// Generic chunk traversal.  Full chunks are loaded, transformed and stored
// directly; vectors narrower than one hardware register are processed in a
// zero-padded temporary chunk of exactly one register width.
template<class C, class T, std::size_t N, class F>
vector_t<T, N> chunk_binary(const T* ap, const T* bp, F f) noexcept {
    vector_t<T, N> r{};
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes)
            C::store(f(C::load(ap + off), C::load(bp + off)), r.lanes.data() + off);
    } else {
        alignas(C::bytes) T pa[lanes]{};
        alignas(C::bytes) T pb[lanes]{};
        alignas(C::bytes) T pr[lanes]{};
        for (std::size_t i = 0; i < N; ++i) { pa[i] = ap[i]; pb[i] = bp[i]; }
        C::store(f(C::load(pa), C::load(pb)), pr);
        for (std::size_t i = 0; i < N; ++i) r.lanes[i] = pr[i];
    }
    return r;
}

template<class C, class T, std::size_t N, class F>
vector_t<T, N> chunk_unary(const T* ap, F f) noexcept {
    vector_t<T, N> r{};
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes)
            C::store(f(C::load(ap + off)), r.lanes.data() + off);
    } else {
        alignas(C::bytes) T pa[lanes]{};
        alignas(C::bytes) T pr[lanes]{};
        for (std::size_t i = 0; i < N; ++i) pa[i] = ap[i];
        C::store(f(C::load(pa)), pr);
        for (std::size_t i = 0; i < N; ++i) r.lanes[i] = pr[i];
    }
    return r;
}

template<class C, class T, std::size_t N, class M, class F>
vector_t<T, N> chunk_select_bytes(const T* ap, const T* bp, const M* mp, F f) noexcept {
    static_assert(sizeof(M) == sizeof(T));
    vector_t<T, N> r{};
    constexpr std::size_t lanes = C::lanes;
    const auto* mbytes = reinterpret_cast<const unsigned char*>(mp);
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes)
            C::store(f(C::load(mbytes + off * sizeof(T)), C::load(ap + off), C::load(bp + off)),
                     r.lanes.data() + off);
    } else {
        alignas(C::bytes) unsigned char pm[C::bytes]{};
        alignas(C::bytes) T pa[lanes]{};
        alignas(C::bytes) T pb[lanes]{};
        alignas(C::bytes) T pr[lanes]{};
        std::memcpy(pm, mp, N * sizeof(T));
        for (std::size_t i = 0; i < N; ++i) { pa[i] = ap[i]; pb[i] = bp[i]; }
        C::store(f(C::load(pm), C::load(pa), C::load(pb)), pr);
        for (std::size_t i = 0; i < N; ++i) r.lanes[i] = pr[i];
    }
    return r;
}

template<class C, class T, std::size_t N, class MaskStorage, class F>
MaskStorage chunk_cmp(const T* ap, const T* bp, F f) noexcept {
    static_assert(sizeof(MaskStorage) == N * sizeof(T));
    MaskStorage r{};
    auto* out = reinterpret_cast<unsigned char*>(r.lanes.data());
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes)
            C::store(f(C::load(ap + off), C::load(bp + off)), out + off * sizeof(T));
    } else {
        alignas(C::bytes) T pa[lanes]{};
        alignas(C::bytes) T pb[lanes]{};
        for (std::size_t i = 0; i < N; ++i) { pa[i] = ap[i]; pb[i] = bp[i]; }
        alignas(C::bytes) unsigned char buf[C::bytes]{};
        C::store(f(C::load(pa), C::load(pb)), buf);
        std::memcpy(out, buf, N * sizeof(T));
    }
    return r;
}

template<class C, class T, std::size_t N>
vector_t<T, N> chunk_splat(T value) noexcept {
    vector_t<T, N> r{};
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes)
            C::store(C::splat(value), r.lanes.data() + off);
    } else {
        alignas(C::bytes) T pr[lanes]{};
        C::store(C::splat(value), pr);
        for (std::size_t i = 0; i < N; ++i) r.lanes[i] = pr[i];
    }
    return r;
}

template<class C, class T, std::size_t N>
vector_t<T, N> chunk_load_lanes(const void* src, std::size_t count) noexcept {
    vector_t<T, N> r{};
    const auto* p = reinterpret_cast<const unsigned char*>(src);
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes) {
            const std::size_t avail =
                count > off ? std::min<std::size_t>(count - off, lanes) : 0;
            if (avail == lanes) {
                C::store(C::load(p + off * sizeof(T)), r.lanes.data() + off);
            } else if (avail != 0) {
                alignas(C::bytes) unsigned char tmp[C::bytes]{};
                std::memcpy(tmp, p + off * sizeof(T), avail * sizeof(T));
                C::store(C::load(tmp), r.lanes.data() + off);
            }
        }
    } else {
        alignas(C::bytes) unsigned char tmp[C::bytes]{};
        alignas(C::bytes) unsigned char out[C::bytes]{};
        const std::size_t avail = std::min<std::size_t>(count, N);
        if (avail != 0) std::memcpy(tmp, p, avail * sizeof(T));
        C::store(C::load(tmp), out);
        std::memcpy(r.lanes.data(), out, N * sizeof(T));
    }
    return r;
}

template<class C, class T, std::size_t N>
void chunk_store_lanes(const vector_t<T, N>& v, void* dst, std::size_t count) noexcept {
    auto* p = reinterpret_cast<unsigned char*>(dst);
    constexpr std::size_t lanes = C::lanes;
    if constexpr (N >= lanes) {
        for (std::size_t off = 0; off < N; off += lanes) {
            const std::size_t avail =
                count > off ? std::min<std::size_t>(count - off, lanes) : 0;
            if (avail == lanes) {
                C::store(C::load(v.lanes.data() + off), p + off * sizeof(T));
            } else if (avail != 0) {
                alignas(C::bytes) unsigned char tmp[C::bytes]{};
                C::store(C::load(v.lanes.data() + off), tmp);
                std::memcpy(p + off * sizeof(T), tmp, avail * sizeof(T));
            }
        }
    } else {
        const std::size_t avail = std::min<std::size_t>(count, N);
        if (avail == 0) return;
        alignas(C::bytes) unsigned char tmp[C::bytes]{};
        alignas(C::bytes) unsigned char out[C::bytes]{};
        std::memcpy(tmp, v.lanes.data(), N * sizeof(T));
        C::store(C::load(tmp), out);
        std::memcpy(p, out, avail * sizeof(T));
    }
}

#define MYLIB_INTRIN_BINARY(NAME, METHOD) \
    template<class T, std::size_t N> \
    vector_t<T, N> NAME(const vector_t<T, N>& a, const vector_t<T, N>& b) noexcept { \
        using C = typename chunk_selector<T>::type; \
        return chunk_binary<C, T, N>(a.lanes.data(), b.lanes.data(), \
            [](typename C::ireg x, typename C::ireg y) noexcept { return C::METHOD(x, y); }); \
    }

MYLIB_INTRIN_BINARY(add, add)
MYLIB_INTRIN_BINARY(sub, sub)
MYLIB_INTRIN_BINARY(mul, mul)
MYLIB_INTRIN_BINARY(div, div)
MYLIB_INTRIN_BINARY(bit_and, bit_and)
MYLIB_INTRIN_BINARY(bit_or, bit_or)
MYLIB_INTRIN_BINARY(bit_xor, bit_xor)
MYLIB_INTRIN_BINARY(shl, shl)
MYLIB_INTRIN_BINARY(shr, shr)
#undef MYLIB_INTRIN_BINARY

template<class T, std::size_t N>
vector_t<T, N> bit_not(const vector_t<T, N>& a) noexcept {
    using C = typename chunk_selector<T>::type;
    return chunk_unary<C, T, N>(a.lanes.data(),
        [](typename C::ireg x) noexcept { return C::bit_not(x); });
}

template<class T, std::size_t N>
vector_t<T, N> neg(const vector_t<T, N>& a) noexcept {
    using C = typename chunk_selector<T>::type;
    return chunk_unary<C, T, N>(a.lanes.data(),
        [](typename C::ireg x) noexcept { return C::neg(x); });
}

template<class M, class T, std::size_t N>
vector_t<T, N> select_storage(const vector_t<M, N>& mask, const vector_t<T, N>& a,
                              const vector_t<T, N>& b) noexcept {
    using C = typename chunk_selector<T>::type;
    return chunk_select_bytes<C, T, N, M>(a.lanes.data(), b.lanes.data(), mask.lanes.data(),
        [](typename C::ireg m, typename C::ireg x, typename C::ireg y) noexcept {
            return C::select(m, x, y);
        });
}

#define MYLIB_INTRIN_CMP(NAME, METHOD) \
    template<class T, std::size_t N, class MaskStorage> \
    MaskStorage NAME(const vector_t<T, N>& a, const vector_t<T, N>& b) noexcept { \
        using C = typename chunk_selector<T>::type; \
        return chunk_cmp<C, T, N, MaskStorage>(a.lanes.data(), b.lanes.data(), \
            [](typename C::ireg x, typename C::ireg y) noexcept { return C::METHOD(x, y); }); \
    }

MYLIB_INTRIN_CMP(cmp_lt, cmp_lt)
MYLIB_INTRIN_CMP(cmp_le, cmp_le)
MYLIB_INTRIN_CMP(cmp_gt, cmp_gt)
MYLIB_INTRIN_CMP(cmp_ge, cmp_ge)
MYLIB_INTRIN_CMP(cmp_eq, cmp_eq)
MYLIB_INTRIN_CMP(cmp_ne, cmp_ne)
#undef MYLIB_INTRIN_CMP

template<class T, std::size_t N>
vector_t<T, N> splat_storage(T value) noexcept {
    using C = typename chunk_selector<T>::type;
    return chunk_splat<C, T, N>(value);
}

template<class T, std::size_t N>
vector_t<T, N> load_lanes(const void* src, std::size_t count) noexcept {
    using C = typename chunk_selector<T>::type;
    return chunk_load_lanes<C, T, N>(src, count);
}

template<class T, std::size_t N>
void store_lanes(const vector_t<T, N>& v, void* dst, std::size_t count) noexcept {
    using C = typename chunk_selector<T>::type;
    chunk_store_lanes<C, T, N>(v, dst, count);
}

} // namespace intrin

#endif // MYLIB_HAS_INTRINSICS

#if !MYLIB_HAS_INTRINSICS
template<class T>
inline constexpr bool intrin_supported_v = false;

// Never-instantiated declarations keep the portable wrappers below parsable
// when the intrinsic backend is disabled or unavailable.
namespace intrin {
template<class T, std::size_t N>
vector_t<T, N> add(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> sub(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> mul(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> div(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> bit_and(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> bit_or(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> bit_xor(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> shl(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> shr(const vector_t<T, N>& a, const vector_t<T, N>&) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> bit_not(const vector_t<T, N>& a) noexcept { return a; }
template<class T, std::size_t N>
vector_t<T, N> neg(const vector_t<T, N>& a) noexcept { return a; }
template<class M, class T, std::size_t N>
vector_t<T, N> select_storage(const vector_t<M, N>&, const vector_t<T, N>&,
                              const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_lt(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_le(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_gt(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_ge(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_eq(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N, class MaskStorage>
MaskStorage cmp_ne(const vector_t<T, N>&, const vector_t<T, N>&) noexcept { return {}; }
template<class T, std::size_t N>
vector_t<T, N> splat_storage(T) noexcept { return {}; }
template<class T, std::size_t N>
vector_t<T, N> load_lanes(const void*, std::size_t) noexcept { return {}; }
template<class T, std::size_t N>
void store_lanes(const vector_t<T, N>&, void*, std::size_t) noexcept {}
} // namespace intrin
#endif

// ---------------------------------------------------------------------------
// Portable scalar fallbacks and public internal operations
// ---------------------------------------------------------------------------
template<class T, std::size_t N, class F>
constexpr vector_t<T, N> scalar_binary(const vector_t<T, N>& a,
                                       const vector_t<T, N>& b, F f) noexcept {
    vector_t<T, N> r{};
    for (std::size_t i = 0; i < N; ++i) r.lanes[i] = f(a.lanes[i], b.lanes[i]);
    return r;
}

template<class T, std::size_t N, class F>
constexpr vector_t<T, N> scalar_unary(const vector_t<T, N>& a, F f) noexcept {
    vector_t<T, N> r{};
    for (std::size_t i = 0; i < N; ++i) r.lanes[i] = f(a.lanes[i]);
    return r;
}

template<class T, std::size_t N, class MaskStorage, class F>
constexpr MaskStorage scalar_cmp(const vector_t<T, N>& a, const vector_t<T, N>& b,
                                 F f) noexcept {
    using lane = typename MaskStorage::value_type;
    MaskStorage r{};
    for (std::size_t i = 0; i < N; ++i)
        r.lanes[i] = f(a.lanes[i], b.lanes[i])
                         ? static_cast<lane>(~lane(0))
                         : lane(0);
    return r;
}

#define MYLIB_SIMD_DEFINE_BINARY(NAME, INTRIN_NAME, EXPR) \
    template<class T, std::size_t N> \
    constexpr vector_t<T, N> NAME(const vector_t<T, N>& a, \
                                  const vector_t<T, N>& b) noexcept { \
        if constexpr (intrin_supported_v<T>) { \
            if (!std::is_constant_evaluated()) return intrin::INTRIN_NAME(a, b); \
        } \
        return scalar_binary<T, N>(a, b, [](T x, T y) -> T { return static_cast<T>(x EXPR y); }); \
    }

MYLIB_SIMD_DEFINE_BINARY(store_add, add, +)
MYLIB_SIMD_DEFINE_BINARY(store_sub, sub, -)
MYLIB_SIMD_DEFINE_BINARY(store_mul, mul, *)
MYLIB_SIMD_DEFINE_BINARY(store_div, div, /)
#undef MYLIB_SIMD_DEFINE_BINARY

#define MYLIB_SIMD_DEFINE_BITBINARY(NAME, INTRIN_NAME, EXPR) \
    template<class T, std::size_t N> \
    constexpr vector_t<T, N> NAME(const vector_t<T, N>& a, \
                                  const vector_t<T, N>& b) noexcept { \
        if constexpr (intrin_supported_v<T>) { \
            if (!std::is_constant_evaluated()) return intrin::INTRIN_NAME(a, b); \
        } \
        return scalar_binary<T, N>(a, b, [](T x, T y) -> T { return static_cast<T>(x EXPR y); }); \
    }

MYLIB_SIMD_DEFINE_BITBINARY(store_bit_and, bit_and, &)
MYLIB_SIMD_DEFINE_BITBINARY(store_bit_or, bit_or, |)
MYLIB_SIMD_DEFINE_BITBINARY(store_bit_xor, bit_xor, ^)
MYLIB_SIMD_DEFINE_BITBINARY(store_shl, shl, <<)
MYLIB_SIMD_DEFINE_BITBINARY(store_shr, shr, >>)
#undef MYLIB_SIMD_DEFINE_BITBINARY

template<class T, std::size_t N>
constexpr vector_t<T, N> store_not(const vector_t<T, N>& a) noexcept {
    if constexpr (intrin_supported_v<T>) {
        if (!std::is_constant_evaluated()) return intrin::bit_not(a);
    }
    return scalar_unary<T, N>(a, [](T x) -> T { return static_cast<T>(~x); });
}

template<class T, std::size_t N>
constexpr vector_t<T, N> store_neg(const vector_t<T, N>& a) noexcept {
    if constexpr (intrin_supported_v<T>) {
        if (!std::is_constant_evaluated()) return intrin::neg(a);
    }
    return scalar_unary<T, N>(a, [](T x) -> T { return static_cast<T>(-x); });
}

#define MYLIB_SIMD_DEFINE_CMP(NAME, INTRIN_NAME, OP) \
    template<class T, std::size_t N, class MaskStorage> \
    constexpr MaskStorage NAME(const vector_t<T, N>& a, \
                               const vector_t<T, N>& b) noexcept { \
        if constexpr (intrin_supported_v<T>) { \
            if (!std::is_constant_evaluated()) \
                return intrin::INTRIN_NAME<T, N, MaskStorage>(a, b); \
        } \
        return scalar_cmp<T, N, MaskStorage>(a, b, \
            [](T x, T y) { return x OP y; }); \
    }

MYLIB_SIMD_DEFINE_CMP(cmp_lt, cmp_lt, <)
MYLIB_SIMD_DEFINE_CMP(cmp_le, cmp_le, <=)
MYLIB_SIMD_DEFINE_CMP(cmp_gt, cmp_gt, >)
MYLIB_SIMD_DEFINE_CMP(cmp_ge, cmp_ge, >=)
MYLIB_SIMD_DEFINE_CMP(cmp_eq, cmp_eq, ==)
MYLIB_SIMD_DEFINE_CMP(cmp_ne, cmp_ne, !=)
#undef MYLIB_SIMD_DEFINE_CMP

template<class M, class T, std::size_t N>
constexpr vector_t<T, N> store_bitselect(const vector_t<M, N>& mask,
                                         const vector_t<T, N>& a,
                                         const vector_t<T, N>& b) noexcept {
    static_assert(sizeof(M) == sizeof(T));
    if constexpr (intrin_supported_v<T>) {
        if (!std::is_constant_evaluated()) return intrin::select_storage(mask, a, b);
    }
    vector_t<T, N> r{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto mb = std::bit_cast<std::array<unsigned char, sizeof(M)>>(mask.lanes[i]);
        const auto ab = std::bit_cast<std::array<unsigned char, sizeof(T)>>(a.lanes[i]);
        const auto bb = std::bit_cast<std::array<unsigned char, sizeof(T)>>(b.lanes[i]);
        std::array<unsigned char, sizeof(T)> rb{};
        for (std::size_t j = 0; j < sizeof(T); ++j) {
            rb[j] = static_cast<unsigned char>((mb[j] & ab[j]) |
                (static_cast<unsigned char>(~mb[j]) & bb[j]));
        }
        r.lanes[i] = std::bit_cast<T>(rb);
    }
    return r;
}

template<class V, class T, std::size_t N>
constexpr V splat(T value) noexcept {
    if constexpr (intrin_supported_v<T>) {
        if (!std::is_constant_evaluated()) return intrin::splat_storage<T, N>(value);
    }
    std::array<T, N> a{};
    for (std::size_t i = 0; i < N; ++i) a[i] = value;
    return vector_from_array<V>(a);
}

} // namespace detail
} // namespace mylib

#endif // MYLIB_SIMD_INTRIN_HPP
