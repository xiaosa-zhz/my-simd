#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <iterator>
#include <ranges>

namespace {

using V = mylib::vec<int, 4>;
using M = V::mask_type;

} // namespace

TEST_CASE(vec_iterators_basic) {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value) * 2; }); // 0,2,4,6
    int expected = 0;
    int sum = 0;
    for (int value : v) {
        CHECK_EQ(value, expected);
        expected += 2;
        sum += value;
    }
    CHECK_EQ(sum, 12);

    auto it = v.begin();
    CHECK_EQ(*it, 0);
    ++it;
    CHECK_EQ(*it, 2);
    it++;
    CHECK_EQ(*it, 4);
    --it;
    CHECK_EQ(*it, 2);
    auto old = it--;
    CHECK_EQ(*old, 2);
    CHECK_EQ(*it, 0);
    it += 3;
    CHECK_EQ(*it, 6);
    it -= 2;
    CHECK_EQ(*it, 2);
    CHECK_EQ(it[1], 4);
    CHECK_EQ(*(it + 2), 6);
    CHECK_EQ(*(2 + it), 6);
    CHECK_EQ(*(it - 1), 0);

    auto e = v.end();
    CHECK(it != e);
    CHECK_EQ(e - it, 3);
    CHECK_EQ(it - e, -3);
    CHECK_EQ(it - v.begin(), 1);
    CHECK_EQ(v.begin() + 4, v.end());
    CHECK_EQ(v.end() - v.begin(), 4);
    CHECK(v.begin() < v.begin() + 1);
    CHECK((v.begin() + 2) > v.begin());
    CHECK(v.begin() <= v.begin());
}

TEST_CASE(vec_const_iterators) {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value); });
    const V& cv = v;
    V::const_iterator cit = cv.begin();
    CHECK_EQ(*cit, 0);
    ++cit;
    CHECK_EQ(*cit, 1);
    V::const_iterator from_mutable = v.begin();
    CHECK_EQ(*from_mutable, 0);
    V::const_iterator cb = cv.cbegin();
    auto ce = cv.cend();
    CHECK(cb == cv.cbegin());
    CHECK(cb != ce);
    CHECK_EQ(ce - cb, 4);
    int total = 0;
    for (auto x : cv) total += x;
    CHECK_EQ(total, 6);
    CHECK(cv.begin() != cv.end());
}

TEST_CASE(mask_iterators_basic) {
    M m([](auto ic) { return decltype(ic)::value >= 2; });
    bool expected[] = {false, false, true, true};
    int idx = 0;
    for (bool b : m) {
        CHECK_EQ(b, expected[idx]);
        ++idx;
    }
    CHECK_EQ(idx, 4);
    auto it = m.begin();
    CHECK(!*it);
    it += 2;
    CHECK(*it);
    CHECK_EQ(it[1], true);
    CHECK_EQ(m.end() - m.begin(), 4);
    CHECK(M::const_iterator(m.begin()) == m.cbegin());
    const M& cm = m;
    CHECK_EQ(*cm.cbegin(), false);
}