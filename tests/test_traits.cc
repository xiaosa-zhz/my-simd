#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>
#include <type_traits>
#include <utility>

namespace {

using F4 = mylib::basic_vec<float, mylib::abi_bytes<16>>;
using F3 = mylib::vec<float, 3>;
using I4 = mylib::vec<int, 4>;
using D2 = mylib::vec<double, 2>;
using M4 = F4::mask_type;

static_assert(mylib::simd_size_v<float, mylib::abi_bytes<16>> == 4);
static_assert(mylib::vec<float, 4>::size() == 4);
static_assert(mylib::vec<float, 4>::size == 4);
static_assert(F4::width == 4);
static_assert(F3::width == 3);
static_assert(mylib::simd_size_v<float, mylib::deduce_abi_t<float, 1>> == 1);
static_assert(mylib::simd_size_v<float, mylib::deduce_abi_t<float, 2>> == 2);
static_assert(mylib::simd_size_v<float, mylib::deduce_abi_t<float, 3>> == 3);
static_assert(mylib::simd_size_v<float, mylib::deduce_abi_t<float, 5>> == 5);
static_assert(mylib::simd_size_v<double, mylib::deduce_abi_t<double, 64>> == 64);
static_assert(mylib::simd_size_v<unsigned char, mylib::deduce_abi_t<unsigned char, 17>> == 17);
static_assert(mylib::mask_size_v<4, mylib::abi_bytes<16>> == 4);
static_assert(mylib::mask_size_v<1, mylib::abi_bytes<16>> == 16);
static_assert(mylib::mask_element_size<M4> == 4);
static_assert(mylib::mask_element_size<mylib::mask<double, 4>> == 8);

static_assert(mylib::simd_vec_type<F4>);
static_assert(mylib::simd_vec_type<F3>);
static_assert(mylib::simd_floating_point<F4>);
static_assert(!mylib::simd_floating_point<I4>);
static_assert(mylib::simd_integral<I4>);
static_assert(!mylib::simd_integral<F4>);
static_assert(mylib::simd_mask_type<M4>);
static_assert(mylib::simd_mask_type<mylib::mask<float, 3>>);

static_assert(std::is_trivially_copyable_v<F4>);
static_assert(std::is_trivially_copyable_v<M4>);
static_assert(std::is_default_constructible_v<F4>);
static_assert(sizeof(F4) == 16);
static_assert(sizeof(F3) == 16); // padded to the next power of two lanes
static_assert(sizeof(M4) == 16);
static_assert(sizeof(mylib::vec<unsigned char, 4>) == 4);

// resize / rebind
static_assert(std::is_same_v<mylib::resize_t<2, F4>, mylib::vec<float, 2>>);
static_assert(std::is_same_v<mylib::resize_t<3, F4>, mylib::vec<float, 3>>);
static_assert(std::is_same_v<mylib::resize_t<8, F4>, mylib::vec<float, 8>>);
static_assert(mylib::resize_t<3, F4>::width == 3);
static_assert(mylib::resize_t<3, M4>::width == 3);
static_assert(mylib::mask_element_size<mylib::resize_t<3, M4>> == 4);
static_assert(std::is_same_v<mylib::rebind_t<double, F4>, mylib::vec<double, 4>>);
static_assert(std::is_same_v<mylib::rebind_t<int, F4>, mylib::vec<int, 4>>);
static_assert(std::is_same_v<mylib::rebind_t<int, F3>, mylib::vec<int, 3>>);
static_assert(std::is_same_v<mylib::rebind_t<double, M4>, mylib::mask<double, 4>>);
static_assert(mylib::rebind_t<int, M4>::size() == 4);

static_assert(mylib::alignment_v<F4, float> >= alignof(float));
static_assert(mylib::alignment_v<F4, float> * 0 == 0);

// conversion explicit-ness follows [simd.ctor]
static_assert(std::is_convertible_v<mylib::vec<float, 4>, mylib::vec<double, 4>>);
static_assert(!std::is_convertible_v<mylib::vec<double, 4>, mylib::vec<float, 4>>);
static_assert(std::is_constructible_v<mylib::vec<float, 4>, mylib::vec<double, 4>>);
static_assert(std::is_convertible_v<mylib::vec<short, 4>, mylib::vec<int, 4>>);
static_assert(!std::is_convertible_v<mylib::vec<int, 4>, mylib::vec<short, 4>>);
static_assert(std::is_constructible_v<mylib::vec<short, 4>, mylib::vec<int, 4>>);
// narrowing broadcasts are not value-preserving
static_assert(!std::is_constructible_v<mylib::vec<float, 4>, double>);
static_assert(std::is_constructible_v<mylib::vec<double, 4>, float>);
static_assert(!std::is_constructible_v<mylib::vec<int, 4>, long long>);
static_assert(std::is_constructible_v<mylib::vec<long long, 4>, int>);

// flags
static_assert(std::is_same_v<decltype(mylib::flag_aligned | mylib::flag_convert),
                             mylib::flags<mylib::aligned_flag, mylib::convert_flag>>);
static_assert(std::is_same_v<decltype(mylib::flag_convert | mylib::flag_aligned),
                             mylib::flags<mylib::convert_flag, mylib::aligned_flag>>);
static_assert(decltype(mylib::flag_overaligned<64> | mylib::flag_default)::count == 1);

// native ABI is the widest vector of the target
static_assert(mylib::vec<float>::width ==
              mylib::detail::native_vector_bytes / sizeof(float));
static_assert(mylib::vec<double>::width ==
              mylib::detail::native_vector_bytes / sizeof(double));
static_assert(mylib::vec<int>::width == mylib::detail::native_vector_bytes / sizeof(int));

} // namespace

TEST_CASE(traits_native_abi_sizes) {
    CHECK_EQ(mylib::vec<float>::size(), static_cast<int>(mylib::detail::native_vector_bytes / sizeof(float)));
    CHECK_EQ(static_cast<std::size_t>(mylib::vec<float>::size()) * sizeof(float),
             mylib::detail::native_vector_bytes);
    CHECK_EQ(static_cast<std::size_t>(mylib::vec<double>::size()) * sizeof(double),
             mylib::detail::native_vector_bytes);
    CHECK_EQ(static_cast<std::size_t>(mylib::vec<unsigned char>::size()),
             mylib::detail::native_vector_bytes);
}

namespace {
template<int N>
void check_deduced_widths() {
    if constexpr (N > 0) {
        CHECK_EQ((mylib::vec<int, N>::size()), N);
        CHECK_EQ((mylib::vec<double, N>::size()), N);
        CHECK_EQ((mylib::vec<unsigned char, N>::size()), N);
    }
}
template<int... Ns>
void check_deduced_widths_impl(std::integer_sequence<int, Ns...>) {
    (check_deduced_widths<Ns>(), ...);
}
} // namespace

TEST_CASE(traits_deduce_abi_widths) {
    check_deduced_widths_impl(std::make_integer_sequence<int, 17>{});
    CHECK_EQ((mylib::vec<int, 64>::size()), 64);
}

TEST_CASE(flags_union_is_deduplicated) {
    constexpr auto f = mylib::flag_convert | mylib::flag_convert | mylib::flag_aligned;
    static_assert(std::remove_cvref_t<decltype(f)>::count == 2);
    CHECK_EQ(decltype(f)::count, 2u);
}