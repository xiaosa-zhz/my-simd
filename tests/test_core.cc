#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>
#include <cstdint>
#include <utility>

namespace {

template<class T>
void test_arithmetic_type() {
    using V = mylib::vec<T, 4>;
    using M = typename V::mask_type;
    V a = V([](auto ic) -> T { return static_cast<T>(decltype(ic)::value + 1); });
    V b = V([](auto ic) -> T { return static_cast<T>(decltype(ic)::value + 2); });
    V sum = a + b;
    V diff = b - a;
    V prod = a * b;
    for (mylib::simd_size_type i = 0; i < 4; ++i) {
        CHECK_EQ(sum[i], static_cast<T>(2 * i + 3));
        CHECK_EQ(diff[i], T(1));
        CHECK_EQ(prod[i], static_cast<T>((i + 1) * (i + 2)));
    }
    V c = a;
    c += b;
    CHECK_EQ(c[0], T(3));
    c -= b;
    CHECK_EQ(c[0], T(1));
    c *= b;
    CHECK_EQ(c[3], T(20));
    c /= b;
    CHECK_EQ(c[3], T(4));
    CHECK_EQ((a / b)[0], static_cast<T>(T(1) / T(2)));
    // comparisons
    M lt = a < b;
    M eq = a == a;
    M ne = a != b;
    CHECK(mylib::all_of(lt));
    CHECK(mylib::all_of(eq));
    CHECK(mylib::all_of(ne));
    auto sel = mylib::select(lt, a, b);
    CHECK_EQ(sel[2], a[2]);
    auto sel2 = mylib::select(a < a, a, b);
    CHECK_EQ(sel2[2], b[2]);
    // unary
    V neg = -a;
    CHECK_EQ(neg[0], static_cast<T>(-1));
    V pre = a;
    V post = pre++;
    CHECK_EQ(post[0], T(1));
    CHECK_EQ(pre[0], T(2));
    V pre2 = a;
    V post2 = pre2--;
    CHECK_EQ(post2[1], T(2));
    CHECK_EQ(pre2[1], T(1));
    V notz = !V(T(0));
    CHECK(notz[0]);
    // conversion
    using DV = mylib::vec<double, 4>;
    DV d(a);
    CHECK_EQ(d[3], static_cast<double>(a[3]));
    // min / max / minmax / clamp
    V mn = mylib::min(a, b);
    V mx = mylib::max(a, b);
    CHECK_EQ(mn[2], a[2]);
    CHECK_EQ(mx[2], b[2]);
    auto mm = mylib::minmax(b, a);
    CHECK_EQ(mm.first[2], a[2]);
    CHECK_EQ(mm.second[2], b[2]);
    V cl = mylib::clamp(V(T(5)), V(T(2)), V(T(4)));
    CHECK_EQ(cl[0], T(4));
    // select with scalar broadcasts
    V sc = mylib::select(lt, T(9), T(8));
    CHECK_EQ(sc[0], T(9));
    V mixed = mylib::select(lt, T(9), b);
    CHECK_EQ(mixed[1], T(9));
    V mixed2 = mylib::select(lt, b, T(9));
    CHECK_EQ(mixed2[1], T(3));
}

template<class T>
void test_integral_type() {
    using V = mylib::vec<T, 4>;
    using M = typename V::mask_type;
    V a = V([](auto ic) -> T { return static_cast<T>(decltype(ic)::value + 10); });
    V b = V([](auto ic) -> T { return static_cast<T>(decltype(ic)::value + 3); });
    V q = a / b;
    V r = a % b;
    for (mylib::simd_size_type i = 0; i < 4; ++i) {
        CHECK_EQ(q[i], static_cast<T>((i + 10) / (i + 3)));
        CHECK_EQ(r[i], static_cast<T>((i + 10) % (i + 3)));
    }
    V band = a & b;
    V bor = a | b;
    V bxor = a ^ b;
    V bnot = ~a;
    for (mylib::simd_size_type i = 0; i < 4; ++i) {
        CHECK_EQ(band[i], static_cast<T>(a[i] & b[i]));
        CHECK_EQ(bor[i], static_cast<T>(a[i] | b[i]));
        CHECK_EQ(bxor[i], static_cast<T>(a[i] ^ b[i]));
        CHECK_EQ(bnot[i], static_cast<T>(~a[i]));
    }
    // shifts with vector and scalar counts
    V shifts = V([](auto ic) -> T { return static_cast<T>(decltype(ic)::value); });
    V sh = a << shifts;
    for (mylib::simd_size_type i = 0; i < 4; ++i)
        CHECK_EQ(sh[i], static_cast<T>(a[i] << i));
    V shl_scalar = mylib::shl(a, 1);
    for (mylib::simd_size_type i = 0; i < 4; ++i)
        CHECK_EQ(shl_scalar[i], static_cast<T>(a[i] << 1));
    V sh_scalar = a >> 1;
    CHECK_EQ(sh_scalar[1], static_cast<T>(a[1] >> 1));
    V sh_assign = a;
    sh_assign <<= 1;
    CHECK_EQ(sh_assign[0], static_cast<T>(a[0] << 1));
    // compound bitwise
    V bc = a;
    bc &= b;
    CHECK_EQ(bc[0], band[0]);
    bc |= b;
    CHECK_EQ(bc[0], static_cast<T>(band[0] | b[0]));
    bc ^= b;
    CHECK_EQ(bc[0], static_cast<T>((band[0] | b[0]) ^ b[0]));
    M m = mylib::has_single_bit(V(T(1)));
    CHECK(mylib::all_of(m));
}

} // namespace

TEST_CASE(core_arithmetic_floats) {
    test_arithmetic_type<float>();
    test_arithmetic_type<double>();
}

TEST_CASE(core_arithmetic_integrals) {
    test_arithmetic_type<int>();
    test_arithmetic_type<long long>();
    test_arithmetic_type<unsigned int>();
}

TEST_CASE(core_integral_operations) {
    test_integral_type<int>();
    test_integral_type<long long>();
    test_integral_type<unsigned int>();
    test_integral_type<unsigned char>();
    test_integral_type<short>();
}

TEST_CASE(core_shift_mixed_vector_types) {
    using I = mylib::vec<int, 4>;
    using U = mylib::vec<unsigned, 4>;
    I x([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; });
    U s([](auto ic) { return static_cast<unsigned>(decltype(ic)::value); });
    I shifted = mylib::shl(x, s);
    for (int i = 0; i < 4; ++i)
        CHECK_EQ(shifted[i], x[i] << i);
    I back = mylib::shr(shifted, s);
    for (int i = 0; i < 4; ++i)
        CHECK_EQ(back[i], x[i]);
}

TEST_CASE(core_signed_division_truncates_toward_zero) {
    using V = mylib::vec<int, 4>;
    V a([](auto ic) -> int { return decltype(ic)::value == 0 ? -7 : (decltype(ic)::value == 1 ? 7 : (decltype(ic)::value == 2 ? -8 : 8)); });
    V b(3);
    V q = a / b;
    V r = a % b;
    CHECK_EQ(q[0], -2);
    CHECK_EQ(q[1], 2);
    CHECK_EQ(q[2], -2);
    CHECK_EQ(q[3], 2);
    CHECK_EQ(r[0], -1);
    CHECK_EQ(r[1], 1);
    CHECK_EQ(r[2], -2);
    CHECK_EQ(r[3], 2);
}

TEST_CASE(core_source_constructor_and_subscript) {
    using V = mylib::vec<float, 3>;
    constexpr std::array<float, 3> arr{1.5f, 2.5f, 3.5f};
    V v(arr);
    CHECK_EQ(v[0], 1.5f);
    CHECK_EQ(v[1], 2.5f);
    CHECK_EQ(v[2], 3.5f);

    V gen([](auto ic) { return static_cast<float>(decltype(ic)::value + 1); });
    CHECK_EQ(gen[2], 3.0f);

    // masked range constructor
    V::mask_type mask([](auto ic) { return decltype(ic)::value != 1; });
    V masked(arr, mask);
    CHECK_EQ(masked[0], 1.5f);
    CHECK_EQ(masked[1], 0.0f);
    CHECK_EQ(masked[2], 3.5f);

    // non-power-of-two source copy
    V copy = gen;
    CHECK_EQ(copy[2], 3.0f);
}

TEST_CASE(core_converting_constructor_preserves_width) {
    using F = mylib::vec<float, 3>;
    using D = mylib::vec<double, 3>;
    F f([](auto ic) { return static_cast<float>(decltype(ic)::value) + 0.25f; });
    D d(f);
    CHECK_EQ(d[0], 0.25);
    CHECK_EQ(d[2], 2.25);
    F back(d); // explicit narrowing conversion is allowed to compile
    CHECK_EQ(back[2], 2.25f);
    using I = mylib::vec<int, 3>;
    I i(f); // explicit constructor
    CHECK_EQ(i[0], 0);
    CHECK_EQ(i[2], 2);
}

TEST_CASE(core_ctad) {
    std::array<float, 4> a{1, 2, 3, 4};
    mylib::basic_vec v(a);
    static_assert(std::is_same_v<decltype(v), mylib::vec<float, 4>>);
    CHECK_EQ(v[3], 4.0f);
    mylib::vec<float, 4>::mask_type m(true);
    mylib::basic_vec vm(m);
    static_assert(std::is_same_v<decltype(vm), mylib::vec<int, 4>>);
    CHECK_EQ(vm[0], 1);
}

namespace {
template<class V> concept has_bitand = requires(V a) { a & a; };
template<class V> concept has_mod = requires(V a) { a % a; };
template<class V> concept has_bitnot = requires(V a) { ~a; };
} // namespace

TEST_CASE(core_shift_and_bitwise_operators_illegal_for_float) {
    static_assert(!has_bitand<mylib::vec<float, 4>>);
    static_assert(!has_mod<mylib::vec<float, 4>>);
    static_assert(!has_bitnot<mylib::vec<float, 4>>);
    static_assert(has_bitand<mylib::vec<int, 4>>);
    CHECK(true);
}