#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <bitset>

namespace {

using V = mylib::vec<float, 4>;
using M = V::mask_type;

static_assert(M::size() == 4);
static_assert(M::size == 4);
static_assert(sizeof(M) == 16);

} // namespace

TEST_CASE(mask_constructors) {
    M all_true(true);
    M all_false(false);
    CHECK(mylib::all_of(all_true));
    CHECK(mylib::none_of(all_false));
    CHECK_EQ(all_true.to_ullong(), 0b1111ull);
    CHECK_EQ(all_false.to_ullong(), 0ull);

    M gen([](auto ic) { constexpr int i = decltype(ic)::value; return i % 2 == 0; });
    CHECK(gen[0]);
    CHECK(!gen[1]);
    CHECK(gen[2]);
    CHECK(!gen[3]);
    CHECK_EQ(gen.to_ullong(), 0b0101ull);

    std::bitset<4> bs;
    bs.set(1);
    bs.set(3);
    M from_bs(bs);
    CHECK_EQ(from_bs.to_ullong(), 0b1010ull);
    CHECK(from_bs.to_bitset() == bs);

    M from_ull(0b0110u);
    CHECK_EQ(from_ull.to_ullong(), 0b0110ull);
    CHECK(!from_ull[0]);
    CHECK(from_ull[1]);
    CHECK(from_ull[2]);
    CHECK(!from_ull[3]);

    // converting mask with a different element size but the same width
    mylib::basic_mask<2, mylib::abi_bytes<8>> narrow_true(true);
    static_assert(narrow_true.size() == 4);
    M converted(narrow_true);
    CHECK(mylib::all_of(converted));
}

TEST_CASE(mask_unary_and_binary) {
    M a([](auto ic) { return decltype(ic)::value < 2; });   // 0011
    M b([](auto ic) { return decltype(ic)::value % 2 == 0; }); // 0101
    M not_a = !a;
    CHECK_EQ(not_a.to_ullong(), 0b1100ull);
    M and_ab = a & b;
    M or_ab = a | b;
    M xor_ab = a ^ b;
    CHECK_EQ(and_ab.to_ullong(), 0b0001ull);
    CHECK_EQ(or_ab.to_ullong(), 0b0111ull);
    CHECK_EQ(xor_ab.to_ullong(), 0b0110ull);
    CHECK_EQ((a && b).to_ullong(), and_ab.to_ullong());
    CHECK_EQ((a || b).to_ullong(), or_ab.to_ullong());
    M c = a;
    c &= b;
    CHECK_EQ(c.to_ullong(), 0b0001ull);
    c |= b;
    CHECK_EQ(c.to_ullong(), 0b0101ull);
    c ^= a;
    CHECK_EQ(c.to_ullong(), 0b0110ull);

    // comparisons (lane-wise on bool values)
    CHECK_EQ((a == b).to_ullong(), 0b1001ull);
    CHECK_EQ((a != b).to_ullong(), 0b0110ull);
    CHECK_EQ((a < b).to_ullong(), 0b0100ull);
    CHECK_EQ((a <= b).to_ullong(), 0b1101ull);
    CHECK_EQ((a > b).to_ullong(), 0b0010ull);
    CHECK_EQ((a >= b).to_ullong(), 0b1011ull);

    // unary +, -, ~ produce signed integer vectors matching the mask
    auto plus = +a;
    auto minus = -a;
    auto tilde = ~a;
    static_assert(std::is_same_v<decltype(plus), mylib::vec<int, 4>>);
    for (int i = 0; i < 4; ++i) {
        const bool bit = a[i];
        CHECK_EQ(plus[i], bit ? 1 : 0);
        CHECK_EQ(minus[i], bit ? -1 : 0);
        CHECK_EQ(tilde[i], bit ? -2 : -1);
    }
}

TEST_CASE(mask_conversions) {
    M m([](auto ic) { return decltype(ic)::value % 2 == 0; });
    V v = static_cast<V>(m);
    CHECK_EQ(v[0], 1.0f);
    CHECK_EQ(v[1], 0.0f);
    CHECK_EQ(v[2], 1.0f);
    CHECK_EQ(v[3], 0.0f);
    V implicit = m; // sizeof(float) == 4 == Bytes, so conversion is implicit
    CHECK_EQ(implicit[2], 1.0f);

    using I = mylib::vec<int, 4>;
    I i = static_cast<I>(m);
    CHECK_EQ(i[0], 1);
    CHECK_EQ(i[1], 0);

    // different width ABI with same element size
    mylib::basic_mask<4, mylib::abi_lanes<4>> other(m);
    CHECK(other.to_ullong() == m.to_ullong());
}

TEST_CASE(mask_reductions_and_bool_overloads) {
    M empty(false);
    M some([](auto ic) { constexpr int i = decltype(ic)::value; return i == 1 || i == 3; });
    CHECK(!mylib::all_of(some));
    CHECK(mylib::any_of(some));
    CHECK(!mylib::none_of(some));
    CHECK_EQ(mylib::reduce_count(some), 2);
    CHECK_EQ(mylib::reduce_min_index(some), 1);
    CHECK_EQ(mylib::reduce_max_index(some), 3);
    CHECK(mylib::none_of(empty));
    CHECK_EQ(mylib::reduce_count(empty), 0);
    CHECK_EQ(mylib::all_of(true), true);
    CHECK_EQ(mylib::any_of(false), false);
    CHECK_EQ(mylib::none_of(false), true);
    CHECK_EQ(mylib::reduce_count(true), 1);
    CHECK_EQ(mylib::reduce_min_index(true), 0);
    CHECK_EQ(mylib::reduce_max_index(true), 0);
}

TEST_CASE(mask_select) {
    M cond([](auto ic) { return decltype(ic)::value % 2 == 0; });
    M a([](auto ic) { return decltype(ic)::value < 2; });
    M b([](auto ic) { return decltype(ic)::value == 3; });
    M sel = mylib::select(cond, a, b);
    for (int i = 0; i < 4; ++i)
        CHECK_EQ(sel[i], cond[i] ? a[i] : b[i]);
    M sel_bool = mylib::select(cond, true, false);
    CHECK_EQ(sel_bool.to_ullong(), 0b0101ull);
    M sel_bool2 = mylib::select(cond, false, true);
    CHECK_EQ(sel_bool2.to_ullong(), 0b1010ull);
    V vs = mylib::select(cond, 3.0f, 7.0f);
    CHECK_EQ(vs[0], 3.0f);
    CHECK_EQ(vs[1], 7.0f);
    V va(1.0f), vb(2.0f);
    V vsel = mylib::select(cond, va, vb);
    CHECK_EQ(vsel[2], 1.0f);
    CHECK_EQ(vsel[3], 2.0f);
}

TEST_CASE(mask_iterators) {
    M m([](auto ic) { return decltype(ic)::value >= 2; });
    int index = 0;
    for (bool value : m) {
        CHECK_EQ(value, index >= 2);
        ++index;
    }
    CHECK_EQ(index, 4);
    CHECK_EQ(m.begin()[3], true);
    CHECK_EQ(m.cbegin()[0], false);
}

TEST_CASE(mask_non_power_of_two_width) {
    using M3 = mylib::mask<float, 3>;
    M3 m([](auto ic) { return decltype(ic)::value == 2; });
    CHECK(!m[0]);
    CHECK(m[2]);
    CHECK_EQ(mylib::reduce_count(m), 1);
    CHECK_EQ(m.to_ullong(), 0b100ull);
    M3 n = !m;
    CHECK(n[0]);
    CHECK(!n[2]);
    CHECK_EQ(mylib::reduce_count(n), 2);
}