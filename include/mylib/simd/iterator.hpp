#pragma once
#ifndef MYLIB_SIMD_ITERATOR_HPP
#define MYLIB_SIMD_ITERATOR_HPP 1

#include <compare>
#include <cstddef>
#include <iterator>
#include <type_traits>

#include <mylib/simd/config.hpp>

namespace mylib {

// Implementation-defined iterator over the elements of a data-parallel
// object, as described in [simd.iterator].
template<class V>
class simd_iterator {
public:
    using value_type = typename V::value_type;
    using iterator_category = std::input_iterator_tag;
    using iterator_concept = std::random_access_iterator_tag;
    using difference_type = simd_size_type;

    constexpr simd_iterator() = default;
    constexpr simd_iterator(const simd_iterator&) = default;
    constexpr simd_iterator& operator=(const simd_iterator&) = default;

    template<class U>
        requires (std::is_const_v<V> && !std::is_const_v<U> &&
                  std::is_same_v<std::remove_const_t<V>, U>)
    constexpr simd_iterator(const simd_iterator<U>& other) noexcept
        : data_(other.data_), offset_(other.offset_) {}

    constexpr simd_iterator(V& d, simd_size_type off) noexcept
        : data_(&d), offset_(off) {}

    constexpr value_type operator*() const {
        return (*data_)[offset_];
    }

    constexpr simd_iterator& operator++() {
        return *this += 1;
    }
    constexpr simd_iterator operator++(int) {
        simd_iterator tmp = *this;
        *this += 1;
        return tmp;
    }
    constexpr simd_iterator& operator--() {
        return *this -= 1;
    }
    constexpr simd_iterator operator--(int) {
        simd_iterator tmp = *this;
        *this -= 1;
        return tmp;
    }
    constexpr simd_iterator& operator+=(difference_type n) {
        offset_ += n;
        return *this;
    }
    constexpr simd_iterator& operator-=(difference_type n) {
        offset_ -= n;
        return *this;
    }
    constexpr value_type operator[](difference_type n) const {
        return (*data_)[offset_ + n];
    }

    friend constexpr bool operator==(simd_iterator a, simd_iterator b) = default;
    friend constexpr bool operator==(simd_iterator i, std::default_sentinel_t) noexcept {
        return i.offset_ == static_cast<difference_type>(std::remove_const_t<V>::size());
    }
    friend constexpr auto operator<=>(simd_iterator a, simd_iterator b) {
        return a.offset_ <=> b.offset_;
    }
    friend constexpr simd_iterator operator+(simd_iterator i, difference_type n) {
        i += n;
        return i;
    }
    friend constexpr simd_iterator operator+(difference_type n, simd_iterator i) {
        i += n;
        return i;
    }
    friend constexpr simd_iterator operator-(simd_iterator i, difference_type n) {
        i -= n;
        return i;
    }
    friend constexpr difference_type operator-(simd_iterator a, simd_iterator b) {
        return a.offset_ - b.offset_;
    }
    friend constexpr difference_type operator-(simd_iterator i, std::default_sentinel_t) noexcept {
        return i.offset_ - static_cast<difference_type>(std::remove_const_t<V>::size());
    }
    friend constexpr difference_type operator-(std::default_sentinel_t, simd_iterator i) noexcept {
        return static_cast<difference_type>(std::remove_const_t<V>::size()) - i.offset_;
    }

    template<class>
    friend class simd_iterator;

private:
    V* data_ = nullptr;
    simd_size_type offset_ = 0;
};

} // namespace mylib

#endif // MYLIB_SIMD_ITERATOR_HPP