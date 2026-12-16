#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>
#include <vector>

namespace {

using F4 = mylib::vec<float, 4>;
using F3 = mylib::vec<float, 3>;
using F2 = mylib::vec<float, 2>;

template<class V, class R>
concept can_load_without_convert = requires(R r) { mylib::unchecked_load<V>(r); };

template<class V, class R>
concept can_store_without_convert = requires(V v, R r) { mylib::unchecked_store(v, r); };

} // namespace

TEST_CASE(load_basic_range_and_default) {
    constexpr std::array<float, 4> src{1.0f, 2.0f, 3.0f, 4.0f};
    F4 v = mylib::unchecked_load<F4>(src);
    for (int i = 0; i < 4; ++i) CHECK_EQ(v[i], src[static_cast<std::size_t>(i)]);

    // default V is the native vector type
    constexpr std::size_t native = static_cast<std::size_t>(mylib::vec<float>::size());
    std::array<float, native> native_src{};
    for (std::size_t i = 0; i < native; ++i) native_src[i] = static_cast<float>(i + 1);
    auto vn = mylib::unchecked_load(native_src);
    static_assert(std::is_same_v<decltype(vn), mylib::vec<float>>);
    CHECK_EQ(vn[0], 1.0f);
    CHECK_EQ(vn[static_cast<int>(native) - 1], static_cast<float>(native));

    // plain C array
    float carr[4] = {5, 6, 7, 8};
    F4 vc = mylib::unchecked_load<F4>(carr);
    CHECK_EQ(vc[2], 7.0f);

    // runtime-sized contiguous range (extension: size need not be constant)
    std::vector<float> vec{9, 10, 11, 12};
    F4 vv = mylib::unchecked_load<F4>(vec);
    CHECK_EQ(vv[3], 12.0f);
}

TEST_CASE(load_pointer_iterator_and_sentinel) {
    std::array<float, 4> src{1, 2, 3, 4};
    F4 v1 = mylib::unchecked_load<F4>(src.data(), 4);
    CHECK_EQ(v1[2], 3.0f);
    F4 v2 = mylib::unchecked_load<F4>(src.begin(), src.end());
    CHECK_EQ(v2[3], 4.0f);
    F4 v3 = mylib::partial_load<F4>(src.data(), 2);
    CHECK_EQ(v3[0], 1.0f);
    CHECK_EQ(v3[1], 2.0f);
    CHECK_EQ(v3[2], 0.0f);
    CHECK_EQ(v3[3], 0.0f);
    F4 v4 = mylib::partial_load<F4>(src.begin(), src.begin() + 3);
    CHECK_EQ(v4[2], 3.0f);
    CHECK_EQ(v4[3], 0.0f);
}

TEST_CASE(load_partial_and_mask) {
    constexpr std::array<float, 2> small{7, 8};
    F4 v = mylib::partial_load<F4>(small);
    CHECK_EQ(v[0], 7.0f);
    CHECK_EQ(v[1], 8.0f);
    CHECK_EQ(v[2], 0.0f);
    CHECK_EQ(v[3], 0.0f);

    F4::mask_type mask([](auto ic) { constexpr int i = decltype(ic)::value; return i != 1; });
    F4 vm = mylib::partial_load<F4>(small, mask);
    CHECK_EQ(vm[0], 7.0f);
    CHECK_EQ(vm[1], 0.0f);
    CHECK_EQ(vm[2], 0.0f);
    CHECK_EQ(vm[3], 0.0f);

    constexpr std::array<float, 4> full{1, 2, 3, 4};
    F4::mask_type odd([](auto ic) { return decltype(ic)::value % 2 == 1; });
    F4 vmasked = mylib::unchecked_load<F4>(full, odd);
    CHECK_EQ(vmasked[0], 0.0f);
    CHECK_EQ(vmasked[1], 2.0f);
    CHECK_EQ(vmasked[2], 0.0f);
    CHECK_EQ(vmasked[3], 4.0f);

    // pointer + count + mask
    F4 vptr = mylib::partial_load<F4>(full.data(), 4, odd);
    CHECK_EQ(vptr[1], 2.0f);
    CHECK_EQ(vptr[3], 4.0f);
    CHECK_EQ(vptr[0], 0.0f);
}

TEST_CASE(load_non_power_of_two_width) {
    constexpr std::array<float, 3> src{1, 2, 3};
    F3 v = mylib::unchecked_load<F3>(src);
    CHECK_EQ(v[0], 1.0f);
    CHECK_EQ(v[1], 2.0f);
    CHECK_EQ(v[2], 3.0f);
    constexpr std::array<float, 5> src5{1, 2, 3, 4, 5};
    mylib::vec<float, 5> v5 = mylib::unchecked_load<mylib::vec<float, 5>>(src5);
    CHECK_EQ(v5[4], 5.0f);
    F3 low = mylib::partial_load<F3>(src5);
    CHECK_EQ(low[2], 3.0f);
}

TEST_CASE(store_basic_range_and_mask) {
    F4 v([](auto ic) { return static_cast<float>(decltype(ic)::value + 1); });
    std::array<float, 4> dst{};
    mylib::unchecked_store(v, dst);
    for (int i = 0; i < 4; ++i) CHECK_EQ(dst[static_cast<std::size_t>(i)], static_cast<float>(i + 1));

    std::array<float, 4> dst2{-1, -1, -1, -1};
    F4::mask_type mask([](auto ic) { constexpr int i = decltype(ic)::value; return i >= 2; });
    mylib::unchecked_store(v, dst2, mask);
    CHECK_EQ(dst2[0], -1.0f);
    CHECK_EQ(dst2[1], -1.0f);
    CHECK_EQ(dst2[2], 3.0f);
    CHECK_EQ(dst2[3], 4.0f);

    float carr[4] = {};
    mylib::unchecked_store(v, carr);
    CHECK_EQ(carr[3], 4.0f);

    std::array<float, 2> small{};
    mylib::partial_store(v, small);
    CHECK_EQ(small[0], 1.0f);
    CHECK_EQ(small[1], 2.0f);

    // pointer + count / iterators / sentinel
    std::array<float, 4> dst3{};
    mylib::unchecked_store(v, dst3.data(), 4);
    CHECK_EQ(dst3[2], 3.0f);
    std::array<float, 4> dst4{};
    mylib::unchecked_store(v, dst4.begin(), dst4.end());
    CHECK_EQ(dst4[3], 4.0f);
    std::array<float, 4> dst5{};
    mylib::partial_store(v, dst5.begin(), 2);
    CHECK_EQ(dst5[1], 2.0f);
    CHECK_EQ(dst5[2], 0.0f);
}

TEST_CASE(load_store_conversions_and_flags) {
    constexpr std::array<double, 4> srcd{1, 2, 3, 4};
    static_assert(!can_load_without_convert<F4, const std::array<double, 4>&>);
    F4 vf = mylib::unchecked_load<F4>(srcd, mylib::flag_convert);
    CHECK_EQ(vf[3], 4.0f);

    auto flags = mylib::flag_convert | mylib::flag_aligned | mylib::flag_overaligned<64>;
    F4 vf2 = mylib::unchecked_load<F4>(srcd, flags);
    CHECK_EQ(vf2[1], 2.0f);

    std::array<double, 4> dstd{};
    mylib::unchecked_store(vf, dstd, mylib::flag_convert);
    CHECK_EQ(dstd[3], 4.0);
    static_assert(can_store_without_convert<F4, std::array<double, 4>&>);
    static_assert(!can_store_without_convert<F4, std::array<int, 4>&>);

    // Value-preserving widening does not need the convert flag.
    constexpr std::array<int, 4> srci{10, 20, 30, 40};
    auto vi = mylib::unchecked_load<mylib::vec<int, 4>>(srci);
    CHECK_EQ(vi[1], 20);
    static_assert(can_load_without_convert<mylib::vec<long long, 4>,
                                           const std::array<int, 4>&>);
    auto vl = mylib::unchecked_load<mylib::vec<long long, 4>>(srci);
    CHECK_EQ(vl[1], 20);
}

TEST_CASE(load_store_mask_non_power_of_two) {
    using V = mylib::vec<int, 5>;
    std::array<int, 5> src{1, 2, 3, 4, 5};
    V v = mylib::unchecked_load<V>(src);
    CHECK_EQ(v[4], 5);
    V::mask_type mask([](auto ic) { return decltype(ic)::value % 2 == 0; });
    std::array<int, 5> dst{};
    mylib::unchecked_store(v, dst, mask);
    for (int i = 0; i < 5; ++i)
        CHECK_EQ(dst[static_cast<std::size_t>(i)], (i % 2 == 0) ? i + 1 : 0);
    // out of range mask index does not touch memory
    std::array<int, 5> dst2{};
    mylib::unchecked_store(v, dst2, mask);
    CHECK_EQ(dst2[4], 5);
}