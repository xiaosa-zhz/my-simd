#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>

namespace {

using V = mylib::vec<int, 4>;
using VD = mylib::vec<double, 4>;
using M = V::mask_type;

constexpr auto reverse_map = [](auto i) { return 3 - static_cast<int>(decltype(i)::value); };

} // namespace

TEST_CASE(static_permute_vec) {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; }); // 1,2,3,4
    V r = mylib::permute(v, reverse_map);
    CHECK_EQ(r[0], 4);
    CHECK_EQ(r[1], 3);
    CHECK_EQ(r[2], 2);
    CHECK_EQ(r[3], 1);

    // two-argument idxmap receives the source width
    V r2 = mylib::permute(v, [](auto i, auto n) {
        return static_cast<int>(decltype(i)::value) < static_cast<int>(n) ? static_cast<int>(decltype(i)::value) : 0;
    });
    CHECK_EQ(r2[0], 1);
    CHECK_EQ(r2[3], 4);

    // resize result
    auto r3 = mylib::permute<2>(v, reverse_map);
    static_assert(std::is_same_v<decltype(r3), mylib::vec<int, 2>>);
    CHECK_EQ(r3[0], 4);
    CHECK_EQ(r3[1], 3);

    auto r6 = mylib::permute<6>(v, [](auto i, auto n) {
        (void)n;
        constexpr int k = decltype(i)::value;
        if constexpr (k < 4) return k;
        else return mylib::zero_element;
    });
    static_assert(std::is_same_v<decltype(r6), mylib::vec<int, 6>>);
    CHECK_EQ(r6[0], 1);
    CHECK_EQ(r6[3], 4);
    CHECK_EQ(r6[4], 0);
    CHECK_EQ(r6[5], 0);

    auto rfallback = mylib::permute(v, [](auto i) {
        constexpr int k = decltype(i)::value;
        if constexpr (k == 0) return mylib::uninit_element;
        else return k;
    });
    CHECK_EQ(rfallback[1], 2);

    // narrowing static permute
    auto rn = mylib::permute<2>(v, [](auto i) { return 2 * static_cast<int>(decltype(i)::value); });
    CHECK_EQ(rn[0], 1);
    CHECK_EQ(rn[1], 3);
}

TEST_CASE(static_permute_mask) {
    M m([](auto ic) { constexpr int i = decltype(ic)::value; return i == 0 || i == 2; });
    M r = mylib::permute(m, reverse_map);
    for (int i = 0; i < 4; ++i) CHECK_EQ(r[i], m[3 - i]);
    auto r2 = mylib::permute<2>(m, [](auto i) { return 3 - static_cast<int>(decltype(i)::value); });
    static_assert(std::is_same_v<decltype(r2), mylib::mask<int, 2>>);
    CHECK_EQ(r2[0], m[3]);
    CHECK_EQ(r2[1], m[2]);
}

TEST_CASE(dynamic_permute_and_subscript) {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value) * 10; }); // 0,10,20,30
    V idx([](auto ic) { return 3 - static_cast<int>(decltype(ic)::value); });
    V r = mylib::permute(v, idx);
    CHECK_EQ(r[0], 30);
    CHECK_EQ(r[3], 0);
    V sub = v[idx];
    CHECK_EQ(sub[0], 30);
    CHECK_EQ(sub[2], 10);

    mylib::vec<int, 2> idx2([](auto ic) { return static_cast<int>(decltype(ic)::value) * 2; });
    auto r2 = v[idx2];
    static_assert(std::is_same_v<decltype(r2), mylib::vec<int, 2>>);
    CHECK_EQ(r2[0], 0);
    CHECK_EQ(r2[1], 20);

    M m([](auto ic) { constexpr int i = decltype(ic)::value; return i != 1; });
    M mr = mylib::permute(m, idx);
    for (int i = 0; i < 4; ++i) CHECK_EQ(mr[i], m[3 - i]);
    mylib::mask<int, 2> ms = m[idx2];
    CHECK_EQ(ms[0], m[0]);
    CHECK_EQ(ms[1], m[2]);
    CHECK_EQ(mylib::reduce_count(ms), 2);
}

TEST_CASE(compress_expand_vec_and_mask) {
    V v(0);
    v = V([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; });
    M sel([](auto ic) { constexpr int i = decltype(ic)::value; return i == 0 || i == 3; });
    V c = mylib::compress(v, sel, -1);
    CHECK_EQ(c[0], 1);
    CHECK_EQ(c[1], 4);
    CHECK_EQ(c[2], -1);
    CHECK_EQ(c[3], -1);
    V cshape = mylib::compress(v, sel);
    CHECK_EQ(cshape[0], 1);
    CHECK_EQ(cshape[1], 4);

    V orig([](auto ic) { return static_cast<int>(decltype(ic)::value) + 100; });
    V comp = mylib::compress(v, sel, 0);
    V e = mylib::expand(comp, sel, orig);
    CHECK_EQ(e[0], 1);
    CHECK_EQ(e[1], 101);
    CHECK_EQ(e[2], 102);
    CHECK_EQ(e[3], 4);
    V e2 = mylib::expand(comp, sel);
    CHECK_EQ(e2[1], 0);
    CHECK_EQ(e2[0], 1);

    M all([](auto ic) { return decltype(ic)::value < 2; });
    M csel([](auto ic) { constexpr int i = decltype(ic)::value; return i == 1; });
    M mc = mylib::compress(all, csel, true);
    CHECK_EQ(mc[0], all[1]);
    CHECK_EQ(mc[1], true);
    M orig_m([](auto ic) { return decltype(ic)::value == 3; });
    M me = mylib::expand(mc, csel, orig_m);
    CHECK_EQ(me[1], mc[0]);
    CHECK_EQ(me[0], orig_m[0]);
    CHECK_EQ(me[3], orig_m[3]);
}

TEST_CASE(gather_scatter) {
    std::array<int, 8> data{10, 11, 12, 13, 14, 15, 16, 17};
    V idx([](auto ic) { return 3 - static_cast<int>(decltype(ic)::value) + 2; }); // 5,4,3,2
    V g = mylib::unchecked_gather_from<V>(data, idx);
    CHECK_EQ(g[0], data[5]);
    CHECK_EQ(g[3], data[2]);

    // default result type takes its width from the indices
    auto g_default = mylib::unchecked_gather_from(data, idx);
    static_assert(std::is_same_v<decltype(g_default), V>);
    CHECK_EQ(g_default[1], 14);

    M mask([](auto ic) { return decltype(ic)::value < 2; });
    V g_masked = mylib::partial_gather_from<V>(data, mask, idx);
    CHECK_EQ(g_masked[0], data[5]);
    CHECK_EQ(g_masked[1], data[4]);
    CHECK_EQ(g_masked[2], 0);
    CHECK_EQ(g_masked[3], 0);

    V out_of_range_idx([](auto ic) -> int {
        return decltype(ic)::value == 0 ? 100 : static_cast<int>(decltype(ic)::value);
    });
    V g_oob = mylib::partial_gather_from<V>(data, out_of_range_idx);
    CHECK_EQ(g_oob[0], 0);
    CHECK_EQ(g_oob[1], data[1]);

    std::array<int, 8> out{};
    mylib::unchecked_scatter_to(g, out, idx);
    CHECK_EQ(out[5], data[5]);
    CHECK_EQ(out[2], data[2]);

    std::array<int, 8> out2{};
    mylib::partial_scatter_to(g, out2, mask, idx);
    CHECK_EQ(out2[5], data[5]);
    CHECK_EQ(out2[4], data[4]);
    CHECK_EQ(out2[3], 0);

    // non-power-of-two indices
    mylib::vec<int, 3> idx3([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; });
    auto g3 = mylib::partial_gather_from(data, idx3);
    static_assert(std::is_same_v<decltype(g3), mylib::vec<int, 3>>);
    CHECK_EQ(g3[0], data[1]);
    CHECK_EQ(g3[2], data[3]);
}

TEST_CASE(permute_non_power_of_two_source) {
    using V5 = mylib::vec<int, 5>;
    V5 v([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; });
    auto r = mylib::permute<3>(v, [](auto i) { return static_cast<int>(decltype(i)::value) * 2; });
    static_assert(std::is_same_v<decltype(r), mylib::vec<int, 3>>);
    CHECK_EQ(r[0], 1);
    CHECK_EQ(r[1], 3);
    CHECK_EQ(r[2], 5);
    using I3 = mylib::vec<int, 3>;
    I3 idx([](auto ic) { return 4 - static_cast<int>(decltype(ic)::value); });
    auto rd = mylib::permute(v, idx);
    CHECK_EQ(rd[0], 5);
    CHECK_EQ(rd[2], 3);
}