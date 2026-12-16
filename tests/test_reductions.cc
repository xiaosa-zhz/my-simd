#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <functional>
#include <limits>

namespace {

using VI = mylib::vec<int, 4>;
using VF = mylib::vec<float, 4>;

static_assert(requires(VI v) { mylib::reduce(v); });
static_assert(requires(VF v) { mylib::reduce(v); });
static_assert(requires(int x) { mylib::reduce(x); });
static_assert(requires(VF v) { mylib::reduce_min(v); });

} // namespace

TEST_CASE(reduce_default_and_masked) {
    VI v([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; }); // 1,2,3,4
    CHECK_EQ(mylib::reduce(v), 10);
    CHECK_EQ(mylib::reduce(v, std::multiplies<>{}), 24);
    VI bits = VI([](auto ic) { return 1 << static_cast<int>(decltype(ic)::value); }); // 1,2,4,8
    CHECK_EQ(mylib::reduce(bits, std::bit_and<>{}), 0);
    CHECK_EQ(mylib::reduce(bits, std::bit_or<>{}), 15);
    CHECK_EQ(mylib::reduce(bits, std::bit_xor<>{}), 15);
    VI::mask_type m([](auto ic) { return decltype(ic)::value % 2 == 0; });
    CHECK_EQ(mylib::reduce(v, m), 1 + 3);
    CHECK_EQ(mylib::reduce(v, m, std::multiplies<>{}), 3);
    VI::mask_type none(false);
    CHECK_EQ(mylib::reduce(v, none), 0);
    CHECK_EQ(mylib::reduce(v, none, std::multiplies<>{}), 1);
    CHECK_EQ(mylib::reduce(v, none, std::bit_and<>{}), ~0);
    // identity_element is only returned when the mask selects nothing
    CHECK_EQ(mylib::reduce(v, m, std::plus<>{}, 100), 4);

    // custom binary operation invoked on width-1 vectors
    auto sub = [](auto a, auto b) { return a - b; };
    CHECK_EQ(mylib::reduce(v, sub), ((1 - 2) - 3) - 4);
    CHECK_EQ(mylib::reduce(v, m, sub, 0), 1 - 3);
}

TEST_CASE(reduce_float_values) {
    VF v([](auto ic) { return static_cast<float>(decltype(ic)::value) + 0.5f; });
    CHECK_NEAR(mylib::reduce(v), 0.5f + 1.5f + 2.5f + 3.5f, 1e-6);
    VF::mask_type m([](auto ic) { return decltype(ic)::value >= 2; });
    CHECK_NEAR(mylib::reduce(v, m), 2.5f + 3.5f, 1e-6);
    CHECK_EQ(mylib::reduce(v, VF::mask_type(false), std::plus<>{}, -1.0f), -1.0f);
}

TEST_CASE(reduce_scalar_overloads) {
    CHECK_EQ(mylib::reduce(5), 5);
    CHECK_EQ(mylib::reduce(5, true), 5);
    CHECK_EQ(mylib::reduce(5, false), 0);
    CHECK_EQ(mylib::reduce(5, false, std::plus<>{}, 42), 42);
    CHECK_EQ(mylib::reduce_min(5), 5);
    CHECK_EQ(mylib::reduce_max(5), 5);
    CHECK_EQ(mylib::reduce_min(5, false), std::numeric_limits<int>::max());
    CHECK_EQ(mylib::reduce_max(5, false), std::numeric_limits<int>::lowest());
    CHECK_EQ(mylib::reduce_min(5, true), 5);
    CHECK_EQ(mylib::reduce_max(5, true), 5);
}

TEST_CASE(reduce_min_max) {
    VI v([](auto ic) {
        constexpr int i = decltype(ic)::value;
        return i == 0 ? 7 : (i == 1 ? -2 : (i == 2 ? 9 : 3));
    });
    CHECK_EQ(mylib::reduce_min(v), -2);
    CHECK_EQ(mylib::reduce_max(v), 9);
    VI::mask_type m([](auto ic) { return decltype(ic)::value != 2; });
    CHECK_EQ(mylib::reduce_min(v, m), -2);
    CHECK_EQ(mylib::reduce_max(v, m), 7);
    CHECK_EQ(mylib::reduce_min(v, VI::mask_type(false)), std::numeric_limits<int>::max());
    CHECK_EQ(mylib::reduce_max(v, VI::mask_type(false)), std::numeric_limits<int>::lowest());
    VF f([](auto ic) {
        constexpr int i = decltype(ic)::value;
        return i == 0 ? 1.5f : (i == 1 ? -4.0f : (i == 2 ? 8.5f : 0.0f));
    });
    CHECK_NEAR(mylib::reduce_min(f), -4.0f, 1e-6);
    CHECK_NEAR(mylib::reduce_max(f), 8.5f, 1e-6);
    CHECK_EQ(mylib::reduce_min(f, VF::mask_type(false)), std::numeric_limits<float>::max());
    CHECK_EQ(mylib::reduce_max(f, VF::mask_type(false)), std::numeric_limits<float>::lowest());
}

TEST_CASE(reduce_odd_widths) {
    mylib::vec<int, 3> v([](auto ic) { return static_cast<int>(decltype(ic)::value) + 2; });
    CHECK_EQ(mylib::reduce(v), 9);
    CHECK_EQ(mylib::reduce_min(v), 2);
    CHECK_EQ(mylib::reduce_max(v), 4);
    mylib::vec<int, 1> one(7);
    CHECK_EQ(mylib::reduce(one), 7);
    CHECK_EQ(mylib::reduce_min(one), 7);
    CHECK_EQ(mylib::reduce_max(one), 7);
}