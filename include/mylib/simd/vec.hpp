#pragma once
#ifndef MYLIB_SIMD_VEC_HPP
#define MYLIB_SIMD_VEC_HPP 1

#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mylib/simd/config.hpp>
#include <mylib/simd/iterator.hpp>
#include <mylib/simd/traits.hpp>
#include <mylib/simd/mask.hpp>

namespace mylib {

// ---------------------------------------------------------------------------
// Implementation details
// ---------------------------------------------------------------------------
namespace detail {

template<class M>
constexpr M make_mask(typename M::storage_type s) noexcept {
    M m{};
    mask_access<M>::raw(m) = s;
    return m;
}

template<class G, class T, std::size_t... I>
consteval bool generator_ok_impl(std::index_sequence<I...>) {
    return (requires(std::remove_cvref_t<G>& g) {
        { static_cast<T>(g(std::integral_constant<simd_size_type,
                                                  static_cast<simd_size_type>(I)>{})) };
    } && ...);
}

template<class G, class T, std::size_t N>
concept valid_vec_generator = generator_ok_impl<G, T>(std::make_index_sequence<N>{});

template<class G, class T, std::size_t... I>
consteval bool mask_generator_ok_impl(std::index_sequence<I...>) {
    return (requires(std::remove_cvref_t<G>& g) {
        { g(std::integral_constant<simd_size_type, static_cast<simd_size_type>(I)>{}) } ->
            std::convertible_to<bool>;
    } && ...);
}

template<class G, std::size_t N>
concept valid_mask_generator = mask_generator_ok_impl<G>(std::make_index_sequence<N>{});

template<class V, class G, std::size_t... I>
constexpr typename V::storage_type build_vec_ci_impl(G& gen, std::index_sequence<I...>) {
    using T = typename V::value_type;
    std::array<T, V::padded> arr{};
    ((arr[I] = static_cast<T>(gen(
          std::integral_constant<simd_size_type, static_cast<simd_size_type>(I)>{}))),
     ...);
    return vector_from_array<typename V::storage_type>(arr);
}

template<class V, class G>
constexpr typename V::storage_type build_vec_ci(G&& gen) {
    return build_vec_ci_impl<V>(gen, std::make_index_sequence<V::width>{});
}

template<class V, class Fn>
constexpr typename V::storage_type build_vec_rt(Fn&& fn) {
    using T = typename V::value_type;
    std::array<T, V::padded> arr{};
    for (std::size_t i = 0; i < V::width; ++i) arr[i] = static_cast<T>(fn(i));
    return vector_from_array<typename V::storage_type>(arr);
}

// Contiguous, sized range usable as a vector source.
template<class R>
concept contiguous_sized_range_c =
    std::ranges::contiguous_range<std::remove_cvref_t<R>> &&
    std::ranges::sized_range<std::remove_cvref_t<R>>;

// Is the size of R a compile-time constant expression?
template<class R>
concept has_static_range_size =
    std::is_array_v<std::remove_cvref_t<R>> ||
    requires {
        typename std::integral_constant<
            std::size_t, std::ranges::size(std::remove_cvref_t<R>{})>;
    };

template<class R>
constexpr std::size_t static_range_size_v = [] {
    using B = std::remove_cvref_t<R>;
    if constexpr (std::is_array_v<B>) {
        return static_cast<std::size_t>(std::extent_v<B>);
    } else {
        return static_cast<std::size_t>(std::ranges::size(B{}));
    }
}();

// Kept for compatibility with internal callers: R with static size equal to W.
template<class R, std::size_t W>
concept constant_sized_contiguous_range =
    contiguous_sized_range_c<R> && has_static_range_size<R> && (static_range_size_v<R> == W);

template<class R>
using range_raw_value_t = std::remove_cv_t<std::ranges::range_value_t<std::remove_cvref_t<R>>>;

// Element type conversion rank helper for explicit converting constructors.
template<class T>
constexpr int int_rank_of() noexcept {
    if constexpr (std::is_same_v<T, bool>) return 0;
    else if constexpr (std::is_same_v<T, char> || std::is_same_v<T, signed char> ||
                       std::is_same_v<T, unsigned char> || std::is_same_v<T, char8_t>) return 1;
    else if constexpr (std::is_same_v<T, short> || std::is_same_v<T, unsigned short> ||
                       std::is_same_v<T, char16_t>) return 2;
    else if constexpr (std::is_same_v<T, int> || std::is_same_v<T, unsigned int> ||
                       std::is_same_v<T, char32_t> || std::is_same_v<T, wchar_t>) return 3;
    else if constexpr (std::is_same_v<T, long> || std::is_same_v<T, unsigned long>) return 4;
    else if constexpr (std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long>) return 5;
    else return 0;
}
template<class T>
inline constexpr int int_rank_v = int_rank_of<T>();

template<class T>
constexpr int float_rank_of() noexcept {
    if constexpr (std::is_same_v<T, float>) return 1;
    else if constexpr (std::is_same_v<T, double>) return 2;
    else return 0;
}
template<class T>
inline constexpr int float_rank_v = float_rank_of<T>();

template<class From, class To>
inline constexpr bool conversion_explicit_v = [] {
    if constexpr (!std::is_arithmetic_v<From> || !std::is_arithmetic_v<To>) {
        return false;
    } else if (!is_value_preserving_v<From, To>) {
        return true;
    } else if constexpr (std::is_integral_v<From> && std::is_integral_v<To>) {
        return int_rank_v<From> > int_rank_v<To>;
    } else if constexpr (std::is_floating_point_v<From> && std::is_floating_point_v<To>) {
        return float_rank_v<From> > float_rank_v<To>;
    } else {
        return false;
    }
}();

template<class V, class G, std::size_t... I>
constexpr typename V::storage_type convert_vec_ci(const G& src, std::index_sequence<I...>) {
    using T = typename V::value_type;
    std::array<T, V::padded> arr{};
    ((arr[I] = static_cast<T>(src[static_cast<simd_size_type>(I)])), ...);
    return vector_from_array<typename V::storage_type>(arr);
}

// Integer division / modulo are delegated to the scalar fallback library.
template<class T, std::size_t W, std::size_t N>
constexpr vector_t<T, N> scalar_divmod(const vector_t<T, N>& a, const vector_t<T, N>& b,
                                       bool want_mod) noexcept {
    auto aa = vector_to_array<vector_t<T, N>, T, N>(a);
    auto bb = vector_to_array<vector_t<T, N>, T, N>(b);
    std::array<T, N> rr{};
    if (std::is_constant_evaluated()) {
        for (std::size_t i = 0; i < W; ++i)
            rr[i] = want_mod ? static_cast<T>(aa[i] % bb[i]) : static_cast<T>(aa[i] / bb[i]);
    } else {
        if (want_mod)
            scalar::modulo(aa.data(), bb.data(), rr.data(), W);
        else
            scalar::divide(aa.data(), bb.data(), rr.data(), W);
    }
    return vector_from_array<vector_t<T, N>>(rr);
}

template<class T, class Abi>
constexpr vec_storage_t<T, Abi> bitselect_vec(
    typename basic_mask<sizeof(T), Abi>::storage_type mask, vec_storage_t<T, Abi> a,
    vec_storage_t<T, Abi> b) noexcept {
#if MYLIB_HAS_GCC_VECTOR_EXT
    using MS = typename basic_mask<sizeof(T), Abi>::storage_type;
    auto ma = std::bit_cast<MS>(a);
    auto mb = std::bit_cast<MS>(b);
    MS r = (mask & ma) | (~mask & mb);
    return std::bit_cast<vec_storage_t<T, Abi>>(r);
#else
    using VS = vec_storage_t<T, Abi>;
    constexpr std::size_t bytes = sizeof(VS);
    auto mb = std::bit_cast<std::array<unsigned char, bytes>>(mask);
    auto ab = std::bit_cast<std::array<unsigned char, bytes>>(a);
    auto bb = std::bit_cast<std::array<unsigned char, bytes>>(b);
    std::array<unsigned char, bytes> r{};
    for (std::size_t i = 0; i < bytes; ++i) {
        r[i] = static_cast<unsigned char>((mb[i] & ab[i]) |
                                          (static_cast<unsigned char>(~mb[i]) & bb[i]));
    }
    return std::bit_cast<VS>(r);
#endif
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.class] basic_vec
// ---------------------------------------------------------------------------
template<class T, class Abi>
class basic_vec {
    static_assert(detail::is_enabled_vec_v<T, Abi>,
                  "basic_vec<T, Abi> is not an enabled specialization");

public:
    using value_type = T;
    using mask_type = basic_mask<sizeof(T), Abi>;
    using abi_type = Abi;
    using iterator = simd_iterator<basic_vec>;
    using const_iterator = simd_iterator<const basic_vec>;

    using storage_type = detail::vec_storage_t<T, Abi>;
    static constexpr std::size_t width = detail::vec_width_v<T, Abi>;
    static constexpr std::size_t padded = detail::vec_padded_v<T, Abi>;
    static constexpr std::integral_constant<simd_size_type,
                                            static_cast<simd_size_type>(width)> size{};

    constexpr iterator begin() noexcept { return {*this, 0}; }
    constexpr const_iterator begin() const noexcept { return {*this, 0}; }
    constexpr const_iterator cbegin() const noexcept { return {*this, 0}; }
    constexpr std::default_sentinel_t end() const noexcept { return {}; }
    constexpr std::default_sentinel_t cend() const noexcept { return {}; }

    constexpr basic_vec() noexcept = default;

    // [simd.ctor] broadcast constructor
    template<class U>
        requires (!is_basic_vec_v<U> && !is_basic_mask_v<U> &&
                  std::convertible_to<U, T> &&
                  (std::is_arithmetic_v<std::remove_cvref_t<U>>
                       ? detail::is_value_preserving_v<std::remove_cvref_t<U>, T>
                       : true))
    constexpr basic_vec(U&& value) noexcept
        : data_(detail::splat<storage_type, T, padded>(static_cast<T>(value))) {}

    // [simd.ctor] converting constructor
    template<class U, class UAbi>
        requires (detail::is_enabled_vec_v<U, UAbi> &&
                  detail::vec_width_v<U, UAbi> == width)
    constexpr explicit(detail::conversion_explicit_v<U, T>)
        basic_vec(const basic_vec<U, UAbi>& x) noexcept
        : data_(detail::convert_vec_ci<basic_vec>(
              x, std::make_index_sequence<width>{})) {}

    // [simd.ctor] generator constructor
    template<class G>
        requires (detail::valid_vec_generator<G, T, width>)
    constexpr explicit basic_vec(G&& gen)
        : data_(detail::build_vec_ci<basic_vec>(gen)) {}

    // [simd.ctor] range constructors
    template<class R, class... Flags>
        requires (detail::contiguous_sized_range_c<R> &&
                  std::convertible_to<detail::range_raw_value_t<R>, T> &&
                  (detail::has_convert_flag_v<flags<Flags...>> ||
                   detail::is_value_preserving_v<detail::range_raw_value_t<R>, T>))
    constexpr basic_vec(R&& range, flags<Flags...> = {})
        : data_(detail::build_vec_ci<basic_vec>([&range](auto ic) {
              constexpr auto i = decltype(ic)::value;
              const std::size_t n = static_cast<std::size_t>(std::ranges::size(range));
              if (static_cast<std::size_t>(i) >= n) return T();
              return static_cast<T>(std::ranges::data(range)[i]);
          })) {}

    template<class R, class... Flags>
        requires (detail::contiguous_sized_range_c<R> &&
                  std::convertible_to<detail::range_raw_value_t<R>, T> &&
                  (detail::has_convert_flag_v<flags<Flags...>> ||
                   detail::is_value_preserving_v<detail::range_raw_value_t<R>, T>))
    constexpr basic_vec(R&& range, const mask_type& mask, flags<Flags...> = {})
        : data_(detail::build_vec_ci<basic_vec>([&range, &mask](auto ic) {
              constexpr auto i = decltype(ic)::value;
              const std::size_t n = static_cast<std::size_t>(std::ranges::size(range));
              if (static_cast<std::size_t>(i) >= n || !mask[i]) return T();
              return static_cast<T>(std::ranges::data(range)[i]);
          })) {}

    // [simd.subscr]
    constexpr value_type operator[](simd_size_type i) const {
        return detail::vector_to_array<storage_type, T, padded>(data_)[static_cast<std::size_t>(i)];
    }

    template<simd_integral_vec I>
    constexpr auto operator[](const I& indices) const
        -> resize_t<static_cast<simd_size_type>(I::size()), basic_vec>;

    // [simd.unary]
    constexpr basic_vec& operator++() noexcept
        requires requires(T a) { ++a; }
    {
        data_ = detail::store_add(data_, detail::splat<storage_type, T, padded>(T(1)));
        return *this;
    }
    constexpr basic_vec operator++(int) noexcept
        requires requires(T a) { a++; }
    {
        basic_vec tmp = *this;
        ++*this;
        return tmp;
    }
    constexpr basic_vec& operator--() noexcept
        requires requires(T a) { --a; }
    {
        data_ = detail::store_sub(data_, detail::splat<storage_type, T, padded>(T(1)));
        return *this;
    }
    constexpr basic_vec operator--(int) noexcept
        requires requires(T a) { a--; }
    {
        basic_vec tmp = *this;
        --*this;
        return tmp;
    }
    constexpr mask_type operator!() const noexcept
        requires requires(const T a) { !a; }
    {
        return *this == basic_vec();
    }
    constexpr basic_vec operator~() const noexcept
        requires requires(const T a) { ~a; }
    {
        return from_storage(detail::store_not(data_));
    }
    constexpr basic_vec operator+() const noexcept
        requires requires(const T a) { +a; }
    {
        return *this;
    }
    constexpr basic_vec operator-() const noexcept
        requires requires(const T a) { -a; }
    {
        return from_storage(detail::store_neg(data_));
    }

    // [simd.binary] binary operators
    friend constexpr basic_vec operator+(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a + b; }
    {
        return from_storage(detail::store_add(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator-(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a - b; }
    {
        return from_storage(detail::store_sub(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator*(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a * b; }
    {
        return from_storage(detail::store_mul(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator/(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a / b; }
    {
        if constexpr (std::is_integral_v<T>) {
            return from_storage(detail::scalar_divmod<T, width, padded>(lhs.data_, rhs.data_, false));
        } else {
            return from_storage(detail::store_div(lhs.data_, rhs.data_));
        }
    }
    friend constexpr basic_vec operator%(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a % b; }
    {
        if constexpr (std::is_integral_v<T>) {
            return from_storage(detail::scalar_divmod<T, width, padded>(lhs.data_, rhs.data_, true));
        } else {
            return from_storage(lhs.data_ % rhs.data_);
        }
    }
    friend constexpr basic_vec operator&(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a & b; }
    {
        return from_storage(detail::store_bit_and(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator|(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a | b; }
    {
        return from_storage(detail::store_bit_or(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator^(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a ^ b; }
    {
        return from_storage(detail::store_bit_xor(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator<<(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a << b; }
    {
        return from_storage(detail::store_shl(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator>>(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a >> b; }
    {
        return from_storage(detail::store_shr(lhs.data_, rhs.data_));
    }
    friend constexpr basic_vec operator<<(const basic_vec& lhs, simd_size_type n) noexcept
        requires requires(T a, simd_size_type b) { a << b; }
    {
        return from_storage(detail::store_shl(lhs.data_, detail::splat<storage_type, T, padded>(static_cast<T>(n))));
    }
    friend constexpr basic_vec operator>>(const basic_vec& lhs, simd_size_type n) noexcept
        requires requires(T a, simd_size_type b) { a >> b; }
    {
        return from_storage(detail::store_shr(lhs.data_, detail::splat<storage_type, T, padded>(static_cast<T>(n))));
    }

    // [simd.cassign]
    friend constexpr basic_vec& operator+=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a += b; }
    {
        lhs = lhs + rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator-=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a -= b; }
    {
        lhs = lhs - rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator*=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a *= b; }
    {
        lhs = lhs * rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator/=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a /= b; }
    {
        lhs = lhs / rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator%=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a %= b; }
    {
        lhs = lhs % rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator&=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a &= b; }
    {
        lhs = lhs & rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator|=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a |= b; }
    {
        lhs = lhs | rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator^=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a ^= b; }
    {
        lhs = lhs ^ rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator<<=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a <<= b; }
    {
        lhs = lhs << rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator>>=(basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a >>= b; }
    {
        lhs = lhs >> rhs;
        return lhs;
    }
    friend constexpr basic_vec& operator<<=(basic_vec& lhs, simd_size_type n) noexcept
        requires requires(T a, simd_size_type b) { a <<= b; }
    {
        lhs = lhs << n;
        return lhs;
    }
    friend constexpr basic_vec& operator>>=(basic_vec& lhs, simd_size_type n) noexcept
        requires requires(T a, simd_size_type b) { a >>= b; }
    {
        lhs = lhs >> n;
        return lhs;
    }

    // [simd.comparison]
    friend constexpr mask_type operator==(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a == b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_eq<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }
    friend constexpr mask_type operator!=(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a != b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_ne<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }
    friend constexpr mask_type operator<(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a < b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_lt<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }
    friend constexpr mask_type operator<=(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a <= b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_le<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }
    friend constexpr mask_type operator>(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a > b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_gt<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }
    friend constexpr mask_type operator>=(const basic_vec& lhs, const basic_vec& rhs) noexcept
        requires requires(T a, T b) { a >= b; }
    {
        return detail::make_mask<mask_type>(
            detail::cmp_ge<T, padded, typename mask_type::storage_type>(lhs.data_, rhs.data_));
    }

    // [simd.cond]
    friend constexpr basic_vec simd_select_impl(const mask_type& mask, const basic_vec& a,
                                                const basic_vec& b) noexcept {
        return from_storage(detail::bitselect_vec<T, Abi>(
            detail::mask_access<mask_type>::raw(mask), a.data_, b.data_));
    }

private:
    storage_type data_{};

    static constexpr basic_vec from_storage(storage_type s) noexcept {
        basic_vec v;
        v.data_ = s;
        return v;
    }

    friend struct detail::vec_access<basic_vec>;
};

namespace detail {
template<class T, class Abi>
struct vec_access<basic_vec<T, Abi>> {
    using V = basic_vec<T, Abi>;
    using storage_type = typename V::storage_type;
    static constexpr storage_type& raw(V& v) noexcept { return v.data_; }
    static constexpr const storage_type& raw(const V& v) noexcept { return v.data_; }
};
} // namespace detail

// CTAD guides
template<class R, class... Ts>
    requires (detail::contiguous_sized_range_c<R> && detail::has_static_range_size<R>)
basic_vec(R&&, Ts...) -> basic_vec<
    detail::range_raw_value_t<R>,
    deduce_abi_t<detail::range_raw_value_t<R>,
                 static_cast<simd_size_type>(detail::static_range_size_v<R>)>>;

template<std::size_t Bytes, class Abi>
basic_vec(basic_mask<Bytes, Abi>) -> basic_vec<integer_from<Bytes>, Abi>;

// Aliases
template<class T, simd_size_type N = simd_size_v<T, native_abi<T>>>
using vec = basic_vec<T, deduce_abi_t<T, N>>;

template<class T, simd_size_type N = simd_size_v<T, native_abi<T>>>
using mask = typename vec<T, N>::mask_type;

// ---------------------------------------------------------------------------
// basic_mask out-of-class definitions that need basic_vec
// ---------------------------------------------------------------------------
template<std::size_t Bytes, class Abi>
constexpr basic_vec<integer_from<Bytes>, Abi>
basic_mask<Bytes, Abi>::operator+() const noexcept {
    return basic_vec<integer_from<Bytes>, Abi>([this](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return (*this)[i] ? integer_from<Bytes>(1) : integer_from<Bytes>(0);
    });
}

template<std::size_t Bytes, class Abi>
constexpr basic_vec<integer_from<Bytes>, Abi>
basic_mask<Bytes, Abi>::operator-() const noexcept {
    return basic_vec<integer_from<Bytes>, Abi>([this](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return (*this)[i] ? integer_from<Bytes>(-1) : integer_from<Bytes>(0);
    });
}

template<std::size_t Bytes, class Abi>
constexpr basic_vec<integer_from<Bytes>, Abi>
basic_mask<Bytes, Abi>::operator~() const noexcept {
    return basic_vec<integer_from<Bytes>, Abi>([this](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return (*this)[i] ? integer_from<Bytes>(-2) : integer_from<Bytes>(-1);
    });
}

template<std::size_t Bytes, class Abi>
template<class U, class A>
    requires (simd_size_v<U, A> == mask_size_v<Bytes, Abi>)
constexpr basic_mask<Bytes, Abi>::operator basic_vec<U, A>() const noexcept {
    return basic_vec<U, A>([this](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return (*this)[i] ? U(1) : U(0);
    });
}

// ---------------------------------------------------------------------------
// Exposition-only helpers for reductions / select
// ---------------------------------------------------------------------------
namespace detail {

template<class BinaryOperation, class T>
constexpr T default_identity() noexcept {
    if constexpr (std::is_same_v<BinaryOperation, std::plus<>>) {
        return T();
    } else if constexpr (std::is_same_v<BinaryOperation, std::multiplies<>>) {
        return T(1);
    } else if constexpr (std::is_same_v<BinaryOperation, std::bit_and<>>) {
        return static_cast<T>(~T());
    } else if constexpr (std::is_same_v<BinaryOperation, std::bit_or<>> ||
                         std::is_same_v<BinaryOperation, std::bit_xor<>>) {
        return T();
    } else {
        return T();
    }
}

} // namespace detail

// ---------------------------------------------------------------------------
// [simd.reductions]
// ---------------------------------------------------------------------------
template<class BinaryOperation, class T>
concept reduction_binary_operation = requires(const BinaryOperation op,
                                              const basic_vec<T, deduce_abi_t<T, 1>>& v) {
    { op(v, v) } -> std::same_as<basic_vec<T, deduce_abi_t<T, 1>>>;
};

template<class T, class Abi, class BinaryOperation = std::plus<>>
    requires (reduction_binary_operation<BinaryOperation, T>)
constexpr T reduce(const basic_vec<T, Abi>& x, BinaryOperation binary_op = {}) {
    using V1 = basic_vec<T, deduce_abi_t<T, 1>>;
    T result = x[0];
    for (simd_size_type i = 1; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i)
        result = binary_op(V1(result), V1(x[i]))[0];
    return result;
}

template<class T, class Abi, class BinaryOperation = std::plus<>>
    requires (reduction_binary_operation<BinaryOperation, T>)
constexpr T reduce(const basic_vec<T, Abi>& x, const typename basic_vec<T, Abi>::mask_type& mask,
                   BinaryOperation binary_op = {},
                   std::type_identity_t<T> identity_element =
                       detail::default_identity<BinaryOperation, T>()) {
    using V1 = basic_vec<T, deduce_abi_t<T, 1>>;
    bool initialized = false;
    T result = identity_element;
    for (simd_size_type i = 0; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i) {
        if (!mask[i]) continue;
        if (!initialized) {
            result = x[i];
            initialized = true;
        } else {
            result = binary_op(V1(result), V1(x[i]))[0];
        }
    }
    return initialized ? result : identity_element;
}

template<class T, class BinaryOperation = std::plus<>>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T> &&
              !std::is_same_v<std::remove_cvref_t<BinaryOperation>, bool>)
constexpr T reduce(const T& x, BinaryOperation = {}) {
    return x;
}

template<class T, class BinaryOperation = std::plus<>>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T>)
constexpr T reduce(const T& x, std::same_as<bool> auto mask, BinaryOperation binary_op = {},
                   std::type_identity_t<T> identity_element =
                       detail::default_identity<BinaryOperation, T>()) {
    (void)binary_op;
    if (mask) return x;
    return identity_element;
}

template<class T, class Abi>
constexpr T reduce_min(const basic_vec<T, Abi>& x) noexcept {
    T result = x[0];
    for (simd_size_type i = 1; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i)
        if (x[i] < result) result = x[i];
    return result;
}

template<class T, class Abi>
constexpr T reduce_min(const basic_vec<T, Abi>& x,
                       const typename basic_vec<T, Abi>::mask_type& mask) noexcept {
    bool initialized = false;
    T result = std::numeric_limits<T>::max();
    for (simd_size_type i = 0; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i) {
        if (!mask[i]) continue;
        if (!initialized) {
            result = x[i];
            initialized = true;
        } else if (x[i] < result) {
            result = x[i];
        }
    }
    return result;
}

template<class T, class Abi>
constexpr T reduce_max(const basic_vec<T, Abi>& x) noexcept {
    T result = x[0];
    for (simd_size_type i = 1; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i)
        if (result < x[i]) result = x[i];
    return result;
}

template<class T, class Abi>
constexpr T reduce_max(const basic_vec<T, Abi>& x,
                       const typename basic_vec<T, Abi>::mask_type& mask) noexcept {
    bool initialized = false;
    T result = std::numeric_limits<T>::lowest();
    for (simd_size_type i = 0; i < static_cast<simd_size_type>(basic_vec<T, Abi>::width); ++i) {
        if (!mask[i]) continue;
        if (!initialized) {
            result = x[i];
            initialized = true;
        } else if (result < x[i]) {
            result = x[i];
        }
    }
    return result;
}

template<class T>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T>)
constexpr T reduce_min(const T& x) noexcept {
    return x;
}
template<class T>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T>)
constexpr T reduce_min(const T& x, std::same_as<bool> auto mask) noexcept {
    return mask ? x : std::numeric_limits<T>::max();
}
template<class T>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T>)
constexpr T reduce_max(const T& x) noexcept {
    return x;
}
template<class T>
    requires (!is_basic_vec_v<T> && !is_basic_mask_v<T>)
constexpr T reduce_max(const T& x, std::same_as<bool> auto mask) noexcept {
    return mask ? x : std::numeric_limits<T>::lowest();
}

// ---------------------------------------------------------------------------
// [simd.alg] select, min, max, minmax, clamp
// ---------------------------------------------------------------------------
template<class T, class U>
constexpr auto select(bool c, const T& a, const U& b)
    -> std::remove_cvref_t<decltype(c ? a : b)> {
    return c ? a : b;
}

template<std::size_t Bytes, class Abi, class T, class U>
constexpr auto select(const basic_mask<Bytes, Abi>& c, const T& a, const U& b) noexcept
    -> decltype(simd_select_impl(c, a, b)) {
    return simd_select_impl(c, a, b);
}

// Extensions: select between a vector and a broadcast scalar (and vice versa).
template<class T, class Abi, class S>
    requires (std::is_arithmetic_v<std::remove_cvref_t<S>>)
constexpr basic_vec<T, Abi> simd_select_impl(const basic_mask<sizeof(T), Abi>& mask,
                                             const basic_vec<T, Abi>& a, const S& b) noexcept {
    return basic_vec<T, Abi>([&](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return mask[i] ? a[i] : static_cast<T>(b);
    });
}

template<class T, class Abi, class S>
    requires (std::is_arithmetic_v<std::remove_cvref_t<S>>)
constexpr basic_vec<T, Abi> simd_select_impl(const basic_mask<sizeof(T), Abi>& mask, const S& a,
                                             const basic_vec<T, Abi>& b) noexcept {
    return basic_vec<T, Abi>([&](auto ic) {
        constexpr auto i = decltype(ic)::value;
        return mask[i] ? static_cast<T>(a) : b[i];
    });
}

template<class T, class Abi>
constexpr basic_vec<T, Abi> min(const basic_vec<T, Abi>& a, const basic_vec<T, Abi>& b) noexcept {
    // std::min semantics: (b < a) ? b : a
    return select(b < a, b, a);
}

template<class T, class Abi>
constexpr basic_vec<T, Abi> max(const basic_vec<T, Abi>& a, const basic_vec<T, Abi>& b) noexcept {
    // std::max semantics: (a < b) ? b : a
    return select(a < b, b, a);
}

template<class T, class Abi>
constexpr std::pair<basic_vec<T, Abi>, basic_vec<T, Abi>> minmax(const basic_vec<T, Abi>& a,
                                                                 const basic_vec<T, Abi>& b) noexcept {
    return {min(a, b), max(a, b)};
}

template<class T, class Abi>
constexpr basic_vec<T, Abi> clamp(const basic_vec<T, Abi>& v, const basic_vec<T, Abi>& lo,
                                  const basic_vec<T, Abi>& hi) {
    return select(v < lo, lo, select(hi < v, hi, v));
}

} // namespace mylib

#endif // MYLIB_SIMD_VEC_HPP