#pragma once
#ifndef MYLIB_SIMD_MASK_HPP
#define MYLIB_SIMD_MASK_HPP 1

#include <array>
#include <bitset>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <mylib/simd/config.hpp>
#include <mylib/simd/iterator.hpp>
#include <mylib/simd/traits.hpp>

namespace mylib {

template<class T, class Abi>
class basic_vec;

namespace detail {

template<class M>
struct mask_access {
    using storage_type = typename M::storage_type;
    static constexpr storage_type& raw(M& m) noexcept { return m.data_; }
    static constexpr const storage_type& raw(const M& m) noexcept { return m.data_; }
};

template<class M, class Fn>
constexpr typename M::storage_type build_mask_rt(Fn&& fn) noexcept {
    using lane = typename M::lane_type;
    std::array<lane, M::padded> arr{};
    for (std::size_t i = 0; i < M::width; ++i)
        arr[i] = fn(i) ? lane(-1) : lane(0);
    return vector_from_array<typename M::storage_type>(arr);
}

template<class M, class Fn, std::size_t... I>
constexpr typename M::storage_type build_mask_ci_impl(Fn&& fn,
                                                      std::index_sequence<I...>) noexcept {
    using lane = typename M::lane_type;
    std::array<lane, M::padded> arr{};
    ((arr[I] = fn(std::integral_constant<simd_size_type, static_cast<simd_size_type>(I)>{} )
                     ? lane(-1)
                     : lane(0)),
     ...);
    return vector_from_array<typename M::storage_type>(arr);
}

template<class M, class Fn>
constexpr typename M::storage_type build_mask_ci(Fn&& fn) noexcept {
    return build_mask_ci_impl<M>(std::forward<Fn>(fn), std::make_index_sequence<M::width>{});
}

template<class M>
constexpr bool mask_lane(const M& m, std::size_t i) noexcept {
    using lane = typename M::lane_type;
    auto arr = vector_to_array<typename M::storage_type, lane, M::padded>(mask_access<M>::raw(m));
    return arr[i] != lane(0);
}

} // namespace detail

// [simd.mask.class] basic_mask
template<std::size_t Bytes, class Abi>
class basic_mask {
    static_assert(detail::is_enabled_mask_v<Bytes, Abi>,
                  "basic_mask<Bytes, Abi> is not an enabled specialization");

public:
    using value_type = bool;
    using abi_type = Abi;
    using lane_type = mylib::integer_from<Bytes>;
    using storage_type = detail::mask_storage_t<Bytes, Abi>;
    using iterator = simd_iterator<basic_mask>;
    using const_iterator = simd_iterator<const basic_mask>;

    static constexpr std::size_t width = detail::mask_width_v<Bytes, Abi>;
    static constexpr std::size_t padded = detail::mask_padded_v<Bytes, Abi>;
    static constexpr std::integral_constant<simd_size_type,
                                            static_cast<simd_size_type>(width)> size{};

    constexpr iterator begin() noexcept { return {*this, 0}; }
    constexpr const_iterator begin() const noexcept { return {*this, 0}; }
    constexpr const_iterator cbegin() const noexcept { return {*this, 0}; }
    constexpr std::default_sentinel_t end() const noexcept { return {}; }
    constexpr std::default_sentinel_t cend() const noexcept { return {}; }

    constexpr basic_mask() noexcept = default;

    constexpr explicit basic_mask(bool x) noexcept
        : data_(detail::build_mask_rt<basic_mask>([x](std::size_t) { return x; })) {}

    template<std::size_t UBytes, class UAbi>
        requires (detail::mask_width_v<UBytes, UAbi> == width)
    constexpr explicit basic_mask(const basic_mask<UBytes, UAbi>& x) noexcept
        : data_(detail::build_mask_rt<basic_mask>(
              [&x](std::size_t i) { return x[static_cast<simd_size_type>(i)]; })) {}

    template<class G>
        requires requires(G& g, std::integral_constant<simd_size_type, 0> i) {
            { g(i) } -> std::convertible_to<bool>;
        }
    constexpr explicit basic_mask(G&& gen)
        : data_(detail::build_mask_ci<basic_mask>(
              [&gen](auto i) { return static_cast<bool>(gen(i)); })) {}

    constexpr basic_mask(const std::bitset<width>& b) noexcept
        : data_(detail::build_mask_rt<basic_mask>(
              [&b](std::size_t i) { return b[i]; })) {}

    template<std::unsigned_integral T>
        requires (!std::is_same_v<T, bool>)
    constexpr explicit basic_mask(T val) noexcept
        : data_(detail::build_mask_rt<basic_mask>([val](std::size_t i) {
              return i < sizeof(T) * 8 && ((val >> i) & T(1)) != T(0);
          })) {}

    // [simd.mask.subscr]
    constexpr bool operator[](simd_size_type i) const {
        return detail::mask_lane(*this, static_cast<std::size_t>(i));
    }

    template<class I>
        requires (detail::is_integral_vec_v<I>)
    constexpr auto operator[](const I& indices) const
        -> resize_t<static_cast<simd_size_type>(I::size()), basic_mask>;

    // [simd.mask.unary]
    constexpr basic_mask operator!() const noexcept {
        return from_storage(detail::store_not(detail::mask_access<basic_mask>::raw(*this)));
    }
    constexpr basic_vec<mylib::integer_from<Bytes>, Abi> operator+() const noexcept;
    constexpr basic_vec<mylib::integer_from<Bytes>, Abi> operator-() const noexcept;
    constexpr basic_vec<mylib::integer_from<Bytes>, Abi> operator~() const noexcept;

    // [simd.mask.conv]
    template<class U, class A>
        requires (simd_size_v<U, A> == mask_size_v<Bytes, Abi>)
    constexpr explicit(sizeof(U) != Bytes) operator basic_vec<U, A>() const noexcept;

    constexpr std::bitset<width> to_bitset() const noexcept {
        std::bitset<width> b;
        for (std::size_t i = 0; i < width; ++i)
            if ((*this)[static_cast<simd_size_type>(i)]) b.set(i);
        return b;
    }

    constexpr unsigned long long to_ullong() const {
        unsigned long long result = 0;
        for (std::size_t i = 0; i < width; ++i)
            if ((*this)[static_cast<simd_size_type>(i)])
                result |= (1ULL << i);
        return result;
    }

    // [simd.mask.binary]
    friend constexpr basic_mask operator&&(const basic_mask& a, const basic_mask& b) noexcept {
        return a & b;
    }
    friend constexpr basic_mask operator||(const basic_mask& a, const basic_mask& b) noexcept {
        return a | b;
    }
    friend constexpr basic_mask operator&(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_and(ra, rb));
    }
    friend constexpr basic_mask operator|(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_or(ra, rb));
    }
    friend constexpr basic_mask operator^(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_xor(ra, rb));
    }

    // [simd.mask.cassign]
    friend constexpr basic_mask& operator&=(basic_mask& a, const basic_mask& b) noexcept {
        a = a & b;
        return a;
    }
    friend constexpr basic_mask& operator|=(basic_mask& a, const basic_mask& b) noexcept {
        a = a | b;
        return a;
    }
    friend constexpr basic_mask& operator^=(basic_mask& a, const basic_mask& b) noexcept {
        a = a ^ b;
        return a;
    }

    // [simd.mask.comparison]
    friend constexpr basic_mask operator==(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_not(detail::store_bit_xor(ra, rb)));
    }
    friend constexpr basic_mask operator!=(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_xor(ra, rb));
    }
    friend constexpr basic_mask operator<(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_and(detail::store_not(ra), rb));
    }
    friend constexpr basic_mask operator<=(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_or(detail::store_not(ra), rb));
    }
    friend constexpr basic_mask operator>(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_and(ra, detail::store_not(rb)));
    }
    friend constexpr basic_mask operator>=(const basic_mask& a, const basic_mask& b) noexcept {
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_or(ra, detail::store_not(rb)));
    }

    // [simd.mask.cond]
    friend constexpr basic_mask simd_select_impl(const basic_mask& mask, const basic_mask& a,
                                                 const basic_mask& b) noexcept {
        const auto& rm = detail::mask_access<basic_mask>::raw(mask);
        const auto& ra = detail::mask_access<basic_mask>::raw(a);
        const auto& rb = detail::mask_access<basic_mask>::raw(b);
        return from_storage(detail::store_bit_or(detail::store_bit_and(rm, ra),
                                                 detail::store_bit_and(detail::store_not(rm), rb)));
    }
    friend constexpr basic_mask simd_select_impl(const basic_mask& mask, bool a, bool b) noexcept {
        const auto& rm = detail::mask_access<basic_mask>::raw(mask);
        using lane = lane_type;
        const auto ones = detail::splat<storage_type, lane, padded>(lane(-1));
        return from_storage(detail::store_bit_or(
            detail::store_bit_and(rm, a ? ones : storage_type{}),
            detail::store_bit_and(detail::store_not(rm), b ? ones : storage_type{})));
    }

    template<class T0, class T1>
        requires (std::same_as<std::remove_cvref_t<T0>, std::remove_cvref_t<T1>> &&
                  detail::is_vectorizable_v<std::remove_cvref_t<T0>> &&
                  sizeof(std::remove_cvref_t<T0>) == Bytes)
    friend constexpr basic_vec<std::remove_cvref_t<T0>,
                               deduce_abi_t<std::remove_cvref_t<T0>,
                                            static_cast<simd_size_type>(width)>>
    simd_select_impl(const basic_mask& mask, const T0& a, const T1& b) noexcept {
        using T = std::remove_cvref_t<T0>;
        using V = basic_vec<T, deduce_abi_t<T, static_cast<simd_size_type>(width)>>;
        return V([&mask, &a, &b](auto ic) {
            constexpr auto i = decltype(ic)::value;
            return mask[i] ? static_cast<T>(a) : static_cast<T>(b);
        });
    }

private:
    storage_type data_{};

    static constexpr basic_mask from_storage(const storage_type& s) noexcept {
        basic_mask m;
        m.data_ = s;
        return m;
    }

    friend struct detail::mask_access<basic_mask>;
};

template<std::size_t Bytes, class Abi>
constexpr std::size_t mask_element_size<basic_mask<Bytes, Abi>> = Bytes;

// ---------------------------------------------------------------------------
// basic_mask reductions
// ---------------------------------------------------------------------------
template<std::size_t Bytes, class Abi>
constexpr bool all_of(const basic_mask<Bytes, Abi>& k) noexcept {
    for (std::size_t i = 0; i < k.width; ++i)
        if (!k[static_cast<simd_size_type>(i)]) return false;
    return true;
}

template<std::size_t Bytes, class Abi>
constexpr bool any_of(const basic_mask<Bytes, Abi>& k) noexcept {
    for (std::size_t i = 0; i < k.width; ++i)
        if (k[static_cast<simd_size_type>(i)]) return true;
    return false;
}

template<std::size_t Bytes, class Abi>
constexpr bool none_of(const basic_mask<Bytes, Abi>& k) noexcept {
    return !any_of(k);
}

template<std::size_t Bytes, class Abi>
constexpr simd_size_type reduce_count(const basic_mask<Bytes, Abi>& k) noexcept {
    simd_size_type count = 0;
    for (std::size_t i = 0; i < k.width; ++i)
        if (k[static_cast<simd_size_type>(i)]) ++count;
    return count;
}

template<std::size_t Bytes, class Abi>
constexpr simd_size_type reduce_min_index(const basic_mask<Bytes, Abi>& k) {
    for (std::size_t i = 0; i < k.width; ++i)
        if (k[static_cast<simd_size_type>(i)]) return static_cast<simd_size_type>(i);
    return -1;
}

template<std::size_t Bytes, class Abi>
constexpr simd_size_type reduce_max_index(const basic_mask<Bytes, Abi>& k) {
    for (std::size_t i = k.width; i-- > 0;)
        if (k[static_cast<simd_size_type>(i)]) return static_cast<simd_size_type>(i);
    return -1;
}

constexpr bool all_of(bool x) noexcept { return x; }
constexpr bool any_of(bool x) noexcept { return x; }
constexpr bool none_of(bool x) noexcept { return !x; }
constexpr simd_size_type reduce_count(bool x) noexcept { return x ? 1 : 0; }
constexpr simd_size_type reduce_min_index(bool x) { return x ? 0 : -1; }
constexpr simd_size_type reduce_max_index(bool x) { return x ? 0 : -1; }

} // namespace mylib

#endif // MYLIB_SIMD_MASK_HPP