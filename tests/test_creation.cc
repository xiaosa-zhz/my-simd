#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>
#include <tuple>

namespace {

using V = mylib::vec<int, 4>;
using V8 = mylib::vec<int, 8>;
using M = mylib::mask<int, 4>;
using M8 = mylib::mask<int, 8>;

} // namespace

TEST_CASE(chunk_vec_divisible) {
    V8 x([](auto ic) { return static_cast<int>(decltype(ic)::value); }); // 0..7
    auto chunks = mylib::chunk<V>(x);
    static_assert(std::is_same_v<decltype(chunks), std::array<V, 2>>);
    CHECK_EQ(chunks[0][0], 0);
    CHECK_EQ(chunks[0][3], 3);
    CHECK_EQ(chunks[1][0], 4);
    CHECK_EQ(chunks[1][3], 7);

    auto via_n = mylib::chunk<4>(x);
    static_assert(std::is_same_v<decltype(via_n), std::array<V, 2>>);
    CHECK_EQ(via_n[1][2], 6);

    // narrowing target by size
    auto chunks2 = mylib::chunk<mylib::vec<int, 2>>(x);
    static_assert(std::is_same_v<decltype(chunks2), std::array<mylib::vec<int, 2>, 4>>);
    CHECK_EQ(chunks2[3][1], 7);
}

TEST_CASE(chunk_vec_remainder) {
    using V3 = mylib::vec<int, 3>;
    V8 x([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; }); // 1..8
    auto chunks = mylib::chunk<V3>(x);
    using Rem = mylib::vec<int, 2>;
    static_assert(std::is_same_v<decltype(chunks), std::tuple<V3, V3, Rem>>);
    CHECK_EQ(std::get<0>(chunks)[0], 1);
    CHECK_EQ(std::get<0>(chunks)[2], 3);
    CHECK_EQ(std::get<1>(chunks)[0], 4);
    CHECK_EQ(std::get<1>(chunks)[2], 6);
    CHECK_EQ(std::get<2>(chunks)[0], 7);
    CHECK_EQ(std::get<2>(chunks)[1], 8);

    auto via_n = mylib::chunk<3>(x);
    CHECK_EQ(std::get<2>(via_n)[1], 8);

    // non-power-of-two source with remainder
    using V5 = mylib::vec<int, 5>;
    V5 y([](auto ic) { return static_cast<int>(decltype(ic)::value); });
    auto cy = mylib::chunk<mylib::vec<int, 2>>(y);
    using Rem5 = mylib::vec<int, 1>;
    static_assert(std::is_same_v<decltype(cy), std::tuple<mylib::vec<int, 2>, mylib::vec<int, 2>, Rem5>>);
    CHECK_EQ(std::get<2>(cy)[0], 4);
}

TEST_CASE(chunk_mask) {
    M8 m([](auto ic) { constexpr int i = decltype(ic)::value; return i % 2 == 0; });
    auto chunks = mylib::chunk<M>(m);
    static_assert(std::is_same_v<decltype(chunks), std::array<M, 2>>);
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(chunks[0][i], m[i]);
        CHECK_EQ(chunks[1][i], m[i + 4]);
    }
    using M3 = mylib::mask<int, 3>;
    auto rem = mylib::chunk<M3>(m);
    using RemM = mylib::mask<int, 2>;
    static_assert(std::is_same_v<decltype(rem), std::tuple<M3, M3, RemM>>);
    CHECK_EQ(std::get<0>(rem)[2], m[2]);
    CHECK_EQ(std::get<1>(rem)[0], m[3]);
    CHECK_EQ(std::get<2>(rem)[1], m[7]);
    auto via_n = mylib::chunk<3>(m);
    CHECK(std::get<2>(via_n)[1] == m[7]);
}

TEST_CASE(cat_vec_and_mask) {
    using V2 = mylib::vec<int, 2>;
    V2 a([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; }); // 1,2
    V2 b([](auto ic) { return static_cast<int>(decltype(ic)::value) + 3; }); // 3,4
    auto c = mylib::cat(a, b);
    static_assert(std::is_same_v<decltype(c), V>);
    CHECK_EQ(c[0], 1);
    CHECK_EQ(c[1], 2);
    CHECK_EQ(c[2], 3);
    CHECK_EQ(c[3], 4);

    mylib::vec<int, 3> d([](auto ic) { return static_cast<int>(decltype(ic)::value) + 10; });
    auto c2 = mylib::cat(a, d);
    static_assert(std::is_same_v<decltype(c2), mylib::vec<int, 5>>);
    CHECK_EQ(c2[1], 2);
    CHECK_EQ(c2[2], 10);
    CHECK_EQ(c2[4], 12);

    using M2 = mylib::mask<int, 2>;
    M2 ma([](auto ic) { return decltype(ic)::value == 0; });
    M2 mb([](auto ic) { return decltype(ic)::value == 1; });
    M mc = mylib::cat(ma, mb);
    CHECK_EQ(mc.to_ullong(), 0b1001ull);
    auto mc2 = mylib::cat(ma, mc);
    static_assert(std::is_same_v<decltype(mc2), mylib::mask<int, 6>>);
    CHECK_EQ(mc2[0], true);
    CHECK_EQ(mc2[1], false);
    CHECK_EQ(mc2[2], true);
    CHECK_EQ(mc2[3], false);
}

TEST_CASE(iota_objects) {
    V i = mylib::iota<V>;
    for (int k = 0; k < 4; ++k) CHECK_EQ(i[k], k);
    static_assert(mylib::iota<int> == 0);
    static_assert(mylib::iota<unsigned> == 0u);
    static_assert(mylib::iota<float> == 0.0f);
    mylib::vec<float, 4> f = mylib::iota<mylib::vec<float, 4>>;
    CHECK_EQ(f[0], 0.0f);
    CHECK_EQ(f[3], 3.0f);
    mylib::vec<double, 3> d = mylib::iota<mylib::vec<double, 3>>;
    CHECK_EQ(d[2], 2.0);
    mylib::vec<unsigned char, 4> b = mylib::iota<mylib::vec<unsigned char, 4>>;
    CHECK_EQ(static_cast<int>(b[3]), 3);
}