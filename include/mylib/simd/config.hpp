#pragma once
#ifndef MYLIB_SIMD_CONFIG_HPP

#if defined(__GNUC__) || defined(__clang__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wpsabi"
#endif
#define MYLIB_SIMD_CONFIG_HPP 1

#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mylib/simd/scalar_api.hpp>

// GCC/Clang expose GNU vector extensions; MSVC cl.exe does not.  On MSVC the
// storage types fall back to std::array and element-wise operations are
// implemented as inline loops (which MSVC auto-vectorizes).
#if (defined(_MSC_VER) && !defined(__clang__)) || defined(MYLIB_NO_GCC_VECTOR_EXT)
#  define MYLIB_HAS_GCC_VECTOR_EXT 0
#else
#  define MYLIB_HAS_GCC_VECTOR_EXT 1
#endif

namespace mylib {

template<class T, class Abi>
class basic_vec;
template<std::size_t Bytes, class Abi>
class basic_mask;
template<class V>
class simd_iterator;

template<class T>
struct is_basic_vec : std::false_type {};
template<class T, class Abi>
struct is_basic_vec<basic_vec<T, Abi>> : std::true_type {};
template<class T>
inline constexpr bool is_basic_vec_v = is_basic_vec<std::remove_cvref_t<T>>::value;

template<class T>
struct is_basic_mask : std::false_type {};
template<std::size_t Bytes, class Abi>
struct is_basic_mask<basic_mask<Bytes, Abi>> : std::true_type {};
template<class T>
inline constexpr bool is_basic_mask_v = is_basic_mask<std::remove_cvref_t<T>>::value;

// The signed integer type used for element counts / indices.
using simd_size_type = int;

// Special marker values returned by static permute index maps.
inline constexpr simd_size_type zero_element = std::numeric_limits<simd_size_type>::min();
inline constexpr simd_size_type uninit_element = zero_element + 1;

// integer_from<Bytes> is a signed integer type whose size is Bytes bytes.
template<std::size_t Bytes>
struct integer_from_impl {
    using type = std::int8_t;
};
template<>
struct integer_from_impl<1> { using type = std::int8_t; };
template<>
struct integer_from_impl<2> { using type = std::int16_t; };
template<>
struct integer_from_impl<4> { using type = std::int32_t; };
template<>
struct integer_from_impl<8> { using type = std::int64_t; };
template<std::size_t Bytes>
using integer_from = typename integer_from_impl<Bytes>::type;

// ---------------------------------------------------------------------------
// ABI tags
// ---------------------------------------------------------------------------
// An ABI tag describes the size and binary representation of data-parallel
// objects.
//
//   abi_bytes<Bytes>  : fixed storage of Bytes bytes (power of two).  The
//                       width is Bytes / sizeof(value_type).
//   abi_lanes<Lanes>  : fixed width of Lanes elements (1 <= Lanes <= 64).
//                       Non power-of-two widths are padded internally, the
//                       padding lanes are never observable.
//
// The concrete tags are implementation-defined, as are the tags produced by
// deduce_abi_t / native_abi.
template<std::size_t Bytes>
struct abi_bytes {
    static constexpr std::size_t bytes = Bytes;
};

template<std::size_t Lanes>
struct abi_lanes {
    static constexpr std::size_t lanes = Lanes;
};

// Tag used for invalid deductions (N == 0 or N > 64); it never enables a
// specialization.
struct abi_disabled {};

namespace detail {

inline constexpr std::size_t max_lanes = 64;

constexpr bool is_power_of_two(std::size_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

constexpr std::size_t bit_ceil(std::size_t x) noexcept {
    if (x <= 1) return 1;
    std::size_t r = 1;
    while (r < x) r <<= 1;
    return r;
}

// Vector register width used for native_abi.
#ifndef MYLIB_NATIVE_VECTOR_BYTES
#  if defined(__AVX512F__)
inline constexpr std::size_t native_vector_bytes = 64;
#  elif defined(__AVX__) || defined(__AVX2__)
inline constexpr std::size_t native_vector_bytes = 32;
#  elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON) || defined(__SSE2__) || defined(_M_X64)
inline constexpr std::size_t native_vector_bytes = 16;
#  else
inline constexpr std::size_t native_vector_bytes = 16;
#  endif
#else
inline constexpr std::size_t native_vector_bytes = MYLIB_NATIVE_VECTOR_BYTES;
#endif

template<class T>
inline constexpr bool is_float16_v =
#if defined(__FLT16_MANT_DIG__)
    std::is_same_v<T, _Float16>;
#else
    false;
#endif

// Vectorizable element types: (signed / unsigned) integers of 1, 2, 4 or 8
// bytes and the IEEE floating point types float and double (plus _Float16
// when the compiler provides it).
template<class T>
inline constexpr bool is_vectorizable_v =
    (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
     (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8)) ||
    std::is_same_v<T, float> || std::is_same_v<T, double> || is_float16_v<T>;

template<std::size_t Bytes>
using integer_from_fallback = typename integer_from_impl<Bytes>::type;

// Storage type for N lanes of T.  N must be a power of two.
//   GCC/Clang: a GNU vector extension type (true SIMD registers).
//   MSVC:      std::array<T, N> (element-wise operations are inline loops).
#if MYLIB_HAS_GCC_VECTOR_EXT
template<class T, std::size_t N>
struct vector_of {
    // Note: GCC ignores vector_size on a dependent type alias (using), but
    // honours it on this class-scope typedef.
    typedef T type __attribute__((vector_size(sizeof(T) * N)));
};
template<class T, std::size_t N>
using vector_t = typename vector_of<T, N>::type;
#else
template<class T, std::size_t N>
using vector_t = std::array<T, N>;
#endif

// Convert between vector registers and arrays; both are used to keep all
// operations constexpr-friendly and free of uninitialised padding lanes.
template<class V, class T, std::size_t N>
constexpr V vector_from_array(const std::array<T, N>& a) noexcept {
    if constexpr (std::is_same_v<V, std::array<T, N>>) {
        return a;
    } else {
        return std::bit_cast<V>(a);
    }
}
template<class V, class T, std::size_t N>
constexpr std::array<T, N> vector_to_array(const V& v) noexcept {
    if constexpr (std::is_same_v<V, std::array<T, N>>) {
        return v;
    } else {
        return std::bit_cast<std::array<T, N>>(v);
    }
}
template<class V, class T, std::size_t N>
constexpr V splat(T value) noexcept {
    std::array<T, N> a{};
    for (std::size_t i = 0; i < N; ++i) a[i] = value;
    return vector_from_array<V>(a);
}

// ---------------------------------------------------------------------------
// Element-wise storage operations
// ---------------------------------------------------------------------------
#if MYLIB_HAS_GCC_VECTOR_EXT
// Raw GNU vector types are aliases through a dependent type, so parameter
// deduction through vector_t<T, N> does not work; deduce the storage type
// itself instead.
#define MYLIB_SIMD_STORAGE_BINARY(NAME, OP) \
    template<class V> \
    constexpr V NAME(const V& a, const V& b) noexcept { \
        return a OP b; \
    }
#else
#define MYLIB_SIMD_STORAGE_BINARY(NAME, OP) \
    template<class T, std::size_t N> \
    constexpr std::array<T, N> NAME(const std::array<T, N>& a, \
                                    const std::array<T, N>& b) noexcept { \
        std::array<T, N> r{}; \
        for (std::size_t i = 0; i < N; ++i) r[i] = static_cast<T>(a[i] OP b[i]); \
        return r; \
    }
#endif

MYLIB_SIMD_STORAGE_BINARY(store_add, +)
MYLIB_SIMD_STORAGE_BINARY(store_sub, -)
MYLIB_SIMD_STORAGE_BINARY(store_mul, *)
MYLIB_SIMD_STORAGE_BINARY(store_div, /)
MYLIB_SIMD_STORAGE_BINARY(store_bit_and, &)
MYLIB_SIMD_STORAGE_BINARY(store_bit_or, |)
MYLIB_SIMD_STORAGE_BINARY(store_bit_xor, ^)
MYLIB_SIMD_STORAGE_BINARY(store_shl, <<)
MYLIB_SIMD_STORAGE_BINARY(store_shr, >>)

#undef MYLIB_SIMD_STORAGE_BINARY

#if MYLIB_HAS_GCC_VECTOR_EXT
template<class V>
constexpr V store_not(const V& a) noexcept {
    return ~a;
}
template<class V>
constexpr V store_neg(const V& a) noexcept {
    return -a;
}
#else
template<class T, std::size_t N>
constexpr std::array<T, N> store_not(const std::array<T, N>& a) noexcept {
    std::array<T, N> r{};
    for (std::size_t i = 0; i < N; ++i) r[i] = static_cast<T>(~a[i]);
    return r;
}
template<class T, std::size_t N>
constexpr std::array<T, N> store_neg(const std::array<T, N>& a) noexcept {
    std::array<T, N> r{};
    for (std::size_t i = 0; i < N; ++i) r[i] = static_cast<T>(-a[i]);
    return r;
}
#endif

template<class Abi>
inline constexpr bool is_abi_bytes_v = false;
template<std::size_t Bytes>
inline constexpr bool is_abi_bytes_v<abi_bytes<Bytes>> = true;
template<class Abi>
inline constexpr bool is_abi_lanes_v = false;
template<std::size_t Lanes>
inline constexpr bool is_abi_lanes_v<abi_lanes<Lanes>> = true;

template<class T, class Abi>
inline constexpr std::size_t vec_width_v = 0;

template<class T, std::size_t Bytes>
    requires (is_vectorizable_v<T> && is_power_of_two(Bytes) && Bytes >= sizeof(T) &&
              Bytes % sizeof(T) == 0 && (Bytes / sizeof(T)) <= max_lanes)
inline constexpr std::size_t vec_width_v<T, abi_bytes<Bytes>> = Bytes / sizeof(T);

template<class T, std::size_t Lanes>
    requires (is_vectorizable_v<T> && Lanes >= 1 && Lanes <= max_lanes)
inline constexpr std::size_t vec_width_v<T, abi_lanes<Lanes>> = Lanes;

template<class T, class Abi>
inline constexpr bool is_enabled_vec_v = (vec_width_v<T, Abi> != 0);

template<class T, class Abi>
inline constexpr std::size_t vec_padded_v =
    (vec_width_v<T, Abi> == 0 ? 1 : bit_ceil(vec_width_v<T, Abi>));

template<class T, class Abi>
using vec_storage_t = vector_t<T, vec_padded_v<T, Abi>>;

template<std::size_t Bytes, class Abi>
inline constexpr std::size_t mask_width_v = 0;

template<std::size_t Bytes, std::size_t AbiBytes>
    requires ((Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8) &&
              is_power_of_two(AbiBytes) && AbiBytes >= Bytes &&
              AbiBytes % Bytes == 0 && (AbiBytes / Bytes) <= max_lanes)
inline constexpr std::size_t mask_width_v<Bytes, abi_bytes<AbiBytes>> = AbiBytes / Bytes;

template<std::size_t Bytes, std::size_t Lanes>
    requires ((Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8) &&
              Lanes >= 1 && Lanes <= max_lanes)
inline constexpr std::size_t mask_width_v<Bytes, abi_lanes<Lanes>> = Lanes;

template<std::size_t Bytes, class Abi>
inline constexpr bool is_enabled_mask_v = (mask_width_v<Bytes, Abi> != 0);

template<std::size_t Bytes, class Abi>
inline constexpr std::size_t mask_padded_v =
    (mask_width_v<Bytes, Abi> == 0 ? 1 : bit_ceil(mask_width_v<Bytes, Abi>));

template<std::size_t Bytes, class Abi>
using mask_storage_t =
    vector_t<integer_from_fallback<Bytes>, mask_padded_v<Bytes, Abi>>;

// Comparison of storage elements.  On GCC/Clang the vector comparison
// produces a mask with all bits set in matching lanes; on MSVC the loop
// writes the same all-ones / zero representation.
#if MYLIB_HAS_GCC_VECTOR_EXT
#define MYLIB_SIMD_DEFINE_CMP(NAME, OP) \
    template<class T, std::size_t N, class MaskStorage> \
    constexpr MaskStorage NAME(const vector_t<T, N>& a, \
                               const vector_t<T, N>& b) noexcept { \
        return std::bit_cast<MaskStorage>(a OP b); \
    }
#else
#define MYLIB_SIMD_DEFINE_CMP(NAME, OP) \
    template<class T, std::size_t N, class MaskStorage> \
    constexpr MaskStorage NAME(const vector_t<T, N>& a, \
                               const vector_t<T, N>& b) noexcept { \
        using lane = typename MaskStorage::value_type; \
        MaskStorage r{}; \
        for (std::size_t i = 0; i < N; ++i) \
            r[i] = (a[i] OP b[i]) ? static_cast<lane>(~lane(0)) : lane(0); \
        return r; \
    }
#endif

MYLIB_SIMD_DEFINE_CMP(cmp_lt, <)
MYLIB_SIMD_DEFINE_CMP(cmp_le, <=)
MYLIB_SIMD_DEFINE_CMP(cmp_gt, >)
MYLIB_SIMD_DEFINE_CMP(cmp_ge, >=)
MYLIB_SIMD_DEFINE_CMP(cmp_eq, ==)
MYLIB_SIMD_DEFINE_CMP(cmp_ne, !=)

#undef MYLIB_SIMD_DEFINE_CMP

// Value-preserving conversion, as defined in [simd.general].
template<class From, class To>
inline constexpr bool is_value_preserving_v = false;

template<class T>
inline constexpr bool is_value_preserving_v<T, T> = true;

template<class From, class To>
    requires (std::is_arithmetic_v<From> && std::is_arithmetic_v<To> &&
              !std::is_same_v<From, To>)
inline constexpr bool is_value_preserving_v<From, To> = [] {
    if constexpr (std::is_same_v<From, bool>) {
        return true;
    } else if constexpr (std::is_integral_v<From> && std::is_integral_v<To>) {
        if constexpr (std::is_signed_v<From> && std::is_signed_v<To>) {
            return std::numeric_limits<To>::digits >= std::numeric_limits<From>::digits;
        } else if constexpr (std::is_signed_v<From> && std::is_unsigned_v<To>) {
            return std::numeric_limits<To>::digits > std::numeric_limits<From>::digits;
        } else if constexpr (std::is_unsigned_v<From> && std::is_signed_v<To>) {
            return std::numeric_limits<To>::digits > std::numeric_limits<From>::digits;
        } else {
            return std::numeric_limits<To>::digits >= std::numeric_limits<From>::digits;
        }
    } else if constexpr (std::is_floating_point_v<From> && std::is_floating_point_v<To>) {
        return std::numeric_limits<To>::digits >= std::numeric_limits<From>::digits;
    } else if constexpr (std::is_integral_v<From> && std::is_floating_point_v<To>) {
        return std::numeric_limits<To>::digits >= std::numeric_limits<From>::digits;
    } else {
        return false; // floating point -> integral is never value-preserving
    }
}();

// Per-lane access to private storage, used by the implementation.
template<class V>
struct vec_access;
template<class V>
struct mask_access;

} // namespace detail

// ---------------------------------------------------------------------------
// ABI selection
// ---------------------------------------------------------------------------
template<class T>
using native_abi = std::conditional_t<
    (detail::is_vectorizable_v<T> &&
     (detail::native_vector_bytes % sizeof(T) == 0)),
    abi_bytes<detail::native_vector_bytes>, abi_lanes<1>>;

namespace detail {
template<std::size_t Bytes, simd_size_type N>
struct deduce_abi_for_bytes_impl {
    using type = abi_disabled;
};
template<std::size_t Bytes, simd_size_type N>
    requires (N >= 1 && N <= static_cast<simd_size_type>(max_lanes))
struct deduce_abi_for_bytes_impl<Bytes, N> {
    using type = std::conditional_t<is_power_of_two(static_cast<std::size_t>(N)),
                                    abi_bytes<static_cast<std::size_t>(N) * Bytes>,
                                    abi_lanes<static_cast<std::size_t>(N)>>;
};
} // namespace detail

template<class T, simd_size_type N>
using deduce_abi_t = typename detail::deduce_abi_for_bytes_impl<sizeof(T), N>::type;

template<class T, class Abi>
constexpr simd_size_type simd_size_v = static_cast<simd_size_type>(detail::vec_width_v<T, Abi>);

template<std::size_t Bytes, class Abi>
constexpr simd_size_type mask_size_v =
    static_cast<simd_size_type>(detail::mask_width_v<Bytes, Abi>);

template<class T>
constexpr std::size_t mask_element_size = 0;

// ---------------------------------------------------------------------------
// Load / store flags
// ---------------------------------------------------------------------------
template<class... Flags>
struct flags;

struct convert_flag {};
struct aligned_flag {};
template<std::size_t N>
struct overaligned_flag {
    static constexpr std::size_t value = N;
};

namespace detail {
template<class... Ts>
struct type_list {};

template<class L1, class L2>
struct concat_lists;
template<class... A, class... B>
struct concat_lists<type_list<A...>, type_list<B...>> {
    using type = type_list<A..., B...>;
};

template<class T, class L>
struct prepend_list;
template<class T, class... Ts>
struct prepend_list<T, type_list<Ts...>> {
    using type = type_list<T, Ts...>;
};

template<class... Ts>
struct unique_list;
template<>
struct unique_list<> {
    using type = type_list<>;
};
template<class T, class... Ts>
struct unique_list<T, Ts...> {
    using tail = typename unique_list<Ts...>::type;
    using type = std::conditional_t<
        (std::is_same_v<T, Ts> || ...), tail,
        typename prepend_list<T, tail>::type>;
};

template<class L>
struct dedupe_list;
template<class... Ts>
struct dedupe_list<type_list<Ts...>> {
    using type = typename unique_list<Ts...>::type;
};

template<class L>
struct flags_from_list;
template<class... Ts>
struct flags_from_list<type_list<Ts...>> {
    using type = ::mylib::flags<Ts...>;
};

} // namespace detail

template<class... Flags>
struct flags {
    static constexpr std::size_t count = sizeof...(Flags);
};

namespace detail {
template<class Flag, class... Flags>
inline constexpr bool contains_flag_v = (std::is_same_v<Flag, Flags> || ...);
}

template<class Flag, class... Flags>
concept flag_present = detail::contains_flag_v<Flag, Flags...>;

namespace detail {
template<class L1, class L2>
struct flags_or_impl;

template<class... A, class... B>
struct flags_or_impl<flags<A...>, flags<B...>> {
    using merged = typename dedupe_list<
        typename concat_lists<type_list<A...>, type_list<B...>>::type>::type;
    using type = typename flags_from_list<merged>::type;
};
} // namespace detail

template<class... F1, class... F2>
consteval auto operator|(flags<F1...>, flags<F2...>) {
    using result = typename detail::flags_or_impl<flags<F1...>, flags<F2...>>::type;
    return result{};
}

inline constexpr flags<> flag_default{};
inline constexpr flags<convert_flag> flag_convert{};
inline constexpr flags<aligned_flag> flag_aligned{};
template<std::size_t N>
    requires (std::has_single_bit(N))
inline constexpr flags<overaligned_flag<N>> flag_overaligned{};

namespace detail {
template<class F>
inline constexpr bool has_convert_flag_v = false;
template<class... Fs>
inline constexpr bool has_convert_flag_v<flags<Fs...>> =
    (std::is_same_v<Fs, convert_flag> || ...);

template<class F>
inline constexpr bool has_aligned_flag_v = false;
template<class... Fs>
inline constexpr bool has_aligned_flag_v<flags<Fs...>> =
    (std::is_same_v<Fs, aligned_flag> || ...);

template<class F>
inline constexpr std::size_t flag_overalign_v = 0;
template<std::size_t N>
inline constexpr std::size_t flag_overalign_v<overaligned_flag<N>> = N;

template<class... Fs>
constexpr std::size_t max_overaligned() noexcept {
    std::size_t result = 0;
    ((result = (flag_overalign_v<Fs> > result ? flag_overalign_v<Fs> : result)), ...);
    return result;
}

template<class F>
inline constexpr std::size_t overaligned_v = 0;
template<class... Fs>
inline constexpr std::size_t overaligned_v<flags<Fs...>> = max_overaligned<Fs...>();
} // namespace detail

} // namespace mylib

#endif // MYLIB_SIMD_CONFIG_HPP