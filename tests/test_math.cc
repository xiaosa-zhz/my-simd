#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <cmath>
#include <limits>

namespace {

using F = mylib::vec<float, 4>;
using D = mylib::vec<double, 4>;

template<class V, class X>
V make_vec(X a, X b, X c, X d) {
    return V([=](auto ic) {
        constexpr int i = decltype(ic)::value;
        return static_cast<typename V::value_type>(i == 0 ? a : (i == 1 ? b : (i == 2 ? c : d)));
    });
}

#define CHECK_UNARY(NAME, X, TOL)                                                       \
    do {                                                                                \
        auto&& check_x = (X);                                                           \
        auto check_r = mylib::NAME(check_x);                                            \
        for (int check_i = 0; check_i < 4; ++check_i)                                   \
            CHECK_NEAR(check_r[check_i], std::NAME(check_x[check_i]), TOL);             \
    } while (false)

#define CHECK_BINARY(NAME, X, Y, TOL)                                                   \
    do {                                                                                \
        auto&& check_x = (X);                                                           \
        auto&& check_y = (Y);                                                           \
        auto check_r = mylib::NAME(check_x, check_y);                                   \
        for (int check_i = 0; check_i < 4; ++check_i)                                   \
            CHECK_NEAR(check_r[check_i], std::NAME(check_x[check_i], check_y[check_i]), TOL); \
    } while (false)

} // namespace

TEST_CASE(math_unary_float) {
    F x = make_vec<F>(-1.0f, -0.5f, 0.25f, 1.0f);
    F x2 = make_vec<F>(-1.5f, -0.25f, 0.5f, 1.5f);
    F pos = make_vec<F>(0.25f, 0.5f, 1.0f, 4.0f);
    F gt1 = make_vec<F>(1.0f, 1.5f, 2.0f, 10.0f);
    F unit = make_vec<F>(-0.75f, -0.25f, 0.25f, 0.5f);
    constexpr float tol = 1e-5f;
    CHECK_UNARY(acos, x, tol);
    CHECK_UNARY(asin, x, tol);
    CHECK_UNARY(atan, x, tol);
    CHECK_UNARY(acosh, gt1, tol);
    CHECK_UNARY(asinh, x, tol);
    CHECK_UNARY(atanh, unit, tol);
    CHECK_UNARY(cos, x2, tol);
    CHECK_UNARY(sin, x2, tol);
    CHECK_UNARY(tan, x2, tol);
    CHECK_UNARY(cosh, x, tol);
    CHECK_UNARY(sinh, x, tol);
    CHECK_UNARY(tanh, x, tol);
    CHECK_UNARY(exp, x, tol);
    CHECK_UNARY(exp2, x, tol);
    CHECK_UNARY(expm1, x, tol);
    CHECK_UNARY(log, pos, tol);
    CHECK_UNARY(log10, pos, tol);
    CHECK_UNARY(log1p, unit, tol);
    CHECK_UNARY(log2, pos, tol);
    CHECK_UNARY(logb, pos, tol);
    CHECK_UNARY(cbrt, x, tol);
    CHECK_UNARY(erf, x, tol);
    CHECK_UNARY(erfc, x, tol);
    CHECK_UNARY(lgamma, pos, tol);
    CHECK_UNARY(tgamma, pos, tol);
    CHECK_UNARY(ceil, x2, 0.0f);
    CHECK_UNARY(floor, x2, 0.0f);
    CHECK_UNARY(nearbyint, x2, 0.0f);
    CHECK_UNARY(rint, x2, 0.0f);
    CHECK_UNARY(round, x2, 0.0f);
    CHECK_UNARY(trunc, x2, 0.0f);
    CHECK_UNARY(fabs, x, 0.0f);
    CHECK_UNARY(sqrt, pos, tol);
}

TEST_CASE(math_unary_double) {
    D x = make_vec<D>(-1.0, -0.5, 0.25, 1.0);
    D x2 = make_vec<D>(-1.5, -0.25, 0.5, 1.5);
    D pos = make_vec<D>(0.25, 0.5, 1.0, 4.0);
    D gt1 = make_vec<D>(1.0, 1.5, 2.0, 10.0);
    D unit = make_vec<D>(-0.75, -0.25, 0.25, 0.5);
    constexpr double tol = 1e-12;
    CHECK_UNARY(acos, x, tol);
    CHECK_UNARY(asin, x, tol);
    CHECK_UNARY(atan, x, tol);
    CHECK_UNARY(acosh, gt1, tol);
    CHECK_UNARY(asinh, x, tol);
    CHECK_UNARY(atanh, unit, tol);
    CHECK_UNARY(cos, x2, tol);
    CHECK_UNARY(sin, x2, tol);
    CHECK_UNARY(tan, x2, tol);
    CHECK_UNARY(cosh, x, tol);
    CHECK_UNARY(sinh, x, tol);
    CHECK_UNARY(tanh, x, tol);
    CHECK_UNARY(exp, x, tol);
    CHECK_UNARY(exp2, x, tol);
    CHECK_UNARY(expm1, x, tol);
    CHECK_UNARY(log, pos, tol);
    CHECK_UNARY(log10, pos, tol);
    CHECK_UNARY(log1p, unit, tol);
    CHECK_UNARY(log2, pos, tol);
    CHECK_UNARY(logb, pos, tol);
    CHECK_UNARY(cbrt, x, tol);
    CHECK_UNARY(erf, x, tol);
    CHECK_UNARY(erfc, x, tol);
    CHECK_UNARY(lgamma, pos, tol);
    CHECK_UNARY(tgamma, pos, tol);
    CHECK_UNARY(ceil, x2, 0.0);
    CHECK_UNARY(floor, x2, 0.0);
    CHECK_UNARY(round, x2, 0.0);
    CHECK_UNARY(trunc, x2, 0.0);
    CHECK_UNARY(fabs, x, 0.0);
    CHECK_UNARY(sqrt, pos, tol);
}

TEST_CASE(math_binary_vector_and_scalar) {
    F x = make_vec<F>(0.5f, 1.0f, 2.0f, 4.0f);
    F y = make_vec<F>(-1.0f, 0.5f, 1.5f, 3.0f);
    constexpr float tol = 1e-5f;
    CHECK_BINARY(atan2, y, x, tol);
    CHECK_BINARY(pow, x, y, tol);
    CHECK_BINARY(hypot, x, y, tol);
    CHECK_BINARY(fmod, x, y, tol);
    CHECK_BINARY(remainder, x, y, tol);
    CHECK_BINARY(copysign, x, y, 0.0f);
    CHECK_BINARY(nextafter, x, y, 0.0f);
    CHECK_BINARY(fdim, x, y, 0.0f);
    CHECK_BINARY(fmax, x, y, 0.0f);
    CHECK_BINARY(fmin, x, y, 0.0f);

    // scalar on either side
    auto p1 = mylib::pow(x, 2.0f);
    auto p2 = mylib::pow(2.0f, x);
    auto a1 = mylib::atan2(y, 1.5f);
    auto a2 = mylib::atan2(1.5f, x);
    auto h1 = mylib::hypot(x, 1.0f);
    auto h2 = mylib::hypot(1.0f, x);
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(p1[i], std::pow(x[i], 2.0f), tol);
        CHECK_NEAR(p2[i], std::pow(2.0f, x[i]), tol);
        CHECK_NEAR(a1[i], std::atan2(y[i], 1.5f), tol);
        CHECK_NEAR(a2[i], std::atan2(1.5f, x[i]), tol);
        CHECK_NEAR(h1[i], std::hypot(x[i], 1.0f), tol);
        CHECK_NEAR(h2[i], std::hypot(1.0f, x[i]), tol);
    }
    auto d = mylib::pow(make_vec<D>(0.5, 1.0, 2.0, 4.0), 2.0);
    CHECK_NEAR(d[3], 16.0, 1e-12);
}

TEST_CASE(math_ternary) {
    F x = make_vec<F>(0.5f, 1.0f, 2.0f, 4.0f);
    F y = make_vec<F>(-1.0f, 0.5f, 1.5f, 3.0f);
    F z = make_vec<F>(0.1f, 0.2f, 0.3f, 0.4f);
    auto f = mylib::fma(x, y, z);
    auto l = mylib::lerp(x, y, z);
    auto h = mylib::hypot(x, y, z);
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(f[i], std::fma(x[i], y[i], z[i]), 1e-6f);
        CHECK_NEAR(l[i], std::lerp(x[i], y[i], z[i]), 1e-6f);
        CHECK_NEAR(h[i], std::hypot(x[i], y[i], z[i]), 1e-5f);
    }
    auto mixed = mylib::fma(x, 2.0f, z);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(mixed[i], std::fma(x[i], 2.0f, z[i]), 1e-6f);
    auto mixed3 = mylib::lerp(x, 2.0f, z);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(mixed3[i], std::lerp(x[i], 2.0f, z[i]), 1e-6f);
    auto mixed4 = mylib::hypot(3.0f, y, x);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(mixed4[i], std::hypot(3.0f, y[i], x[i]), 1e-5f);
}

TEST_CASE(math_conversion_functions) {
    F x = make_vec<F>(2.6f, -2.6f, 1.25f, 8.0f);
    auto lr = mylib::lrint(x);
    auto llr = mylib::llrint(x);
    auto lround = mylib::lround(x);
    auto llround = mylib::llround(x);
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(lr[i], std::lrint(x[i]));
        CHECK_EQ(llr[i], std::llrint(x[i]));
        CHECK_EQ(lround[i], std::lround(x[i]));
        CHECK_EQ(llround[i], std::llround(x[i]));
    }
    auto il = mylib::ilogb(make_vec<F>(1.0f, 2.0f, 8.0f, 1024.0f));
    CHECK_EQ(il[0], 0);
    CHECK_EQ(il[2], 3);
    CHECK_EQ(il[3], 10);

    auto ex = mylib::frexp(F(8.0f), nullptr);
    CHECK_NEAR(ex[0], 0.5f, 0.0f);
    mylib::rebind_t<int, F> exponents;
    auto mant = mylib::frexp(F(8.0f), &exponents);
    CHECK_NEAR(mant[1], 0.5f, 0.0f);
    CHECK_EQ(exponents[0], 4);

    F ip;
    F frac = mylib::modf(make_vec<F>(2.75f, -2.75f, 0.5f, 10.0f), &ip);
    CHECK_NEAR(frac[0], 0.75f, 0.0f);
    CHECK_NEAR(ip[0], 2.0f, 0.0f);
    CHECK_NEAR(frac[1], -0.75f, 0.0f);
    CHECK_NEAR(ip[1], -2.0f, 0.0f);

    F xv = make_vec<F>(0.5f, 1.0f, 2.0f, 4.0f);
    mylib::rebind_t<int, F> ie = make_vec<mylib::rebind_t<int, F>>(1, 2, 3, -1);
    auto scaled = mylib::ldexp(xv, ie);
    CHECK_NEAR(scaled[0], 1.0f, 0.0f);
    CHECK_NEAR(scaled[2], 16.0f, 0.0f);
    CHECK_NEAR(scaled[3], 2.0f, 0.0f);
    auto scaled2 = mylib::scalbn(xv, ie);
    CHECK_NEAR(scaled2[1], 4.0f, 0.0f);
    mylib::rebind_t<long, F> le = make_vec<mylib::rebind_t<long, F>>(1L, 2L, 3L, -1L);
    auto scaled3 = mylib::scalbln(xv, le);
    CHECK_NEAR(scaled3[2], 16.0f, 0.0f);

    mylib::rebind_t<int, F> q;
    F numer = make_vec<F>(7.5f, -7.5f, 1.0f, 5.0f);
    F denom = make_vec<F>(2.0f, 2.0f, 3.0f, 2.0f);
    auto r = mylib::remquo(numer, denom, &q);
    for (int i = 0; i < 4; ++i) {
        int qi = 0;
        float expected = std::remquo(numer[i], denom[i], &qi);
        CHECK_NEAR(r[i], expected, 1e-5f);
        CHECK_EQ(q[i], qi);
    }
    auto rq = mylib::remquo(F(7.5f), 2.0f, &q);
    int q0 = 0;
    CHECK_NEAR(rq[0], std::remquo(7.5f, 2.0f, &q0), 1e-5f);
    CHECK_EQ(q[0], q0);
}

TEST_CASE(math_abs_and_classification) {
    D x = make_vec<D>(-0.0, 0.0, -2.5, 3.5);
    auto sb = mylib::signbit(x);
    CHECK(sb[0]);
    CHECK(!sb[1]);
    CHECK(sb[2]);
    CHECK(!sb[3]);
    auto ax = mylib::abs(x);
    CHECK_NEAR(ax[0], 0.0, 0.0);
    CHECK_NEAR(ax[2], 2.5, 0.0);
    auto fx = mylib::fabs(x);
    CHECK_NEAR(fx[2], 2.5, 0.0);

    using I = mylib::vec<int, 4>;
    I iv = make_vec<I>(5, -5, 0, -1);
    auto ia = mylib::abs(iv);
    CHECK_EQ(ia[0], 5);
    CHECK_EQ(ia[1], 5);
    CHECK_EQ(ia[2], 0);
    CHECK_EQ(ia[3], 1);

    F special = make_vec<F>(0.0f, std::numeric_limits<float>::denorm_min(),
                            std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN());
    auto nan_m = mylib::isnan(special);
    CHECK(!nan_m[0]);
    CHECK(!nan_m[1]);
    CHECK(!nan_m[2]);
    CHECK(nan_m[3]);
    auto inf_m = mylib::isinf(special);
    CHECK(!inf_m[0]);
    CHECK(!inf_m[1]);
    CHECK(inf_m[2]);
    CHECK(!inf_m[3]);
    auto fin_m = mylib::isfinite(special);
    CHECK(fin_m[0]);
    CHECK(fin_m[1]);
    CHECK(!fin_m[2]);
    CHECK(!fin_m[3]);
    auto norm_m = mylib::isnormal(special);
    CHECK(!norm_m[0]);
    CHECK(!norm_m[1]);
    CHECK(!norm_m[2]);
    CHECK(!norm_m[3]);
    auto normal = mylib::isnormal(F(2.0f));
    CHECK(mylib::all_of(normal));

    auto cls = mylib::fpclassify(special);
    CHECK_EQ(cls[0], FP_ZERO);
    CHECK_EQ(cls[1], FP_SUBNORMAL);
    CHECK_EQ(cls[2], FP_INFINITE);
    CHECK_EQ(cls[3], FP_NAN);
    CHECK_EQ(mylib::fpclassify(F(3.0f))[0], FP_NORMAL);

    F a = make_vec<F>(1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f);
    F b = make_vec<F>(2.0f, 2.0f, 3.0f, 5.0f);
    auto greater = mylib::isgreater(a, b);
    CHECK(!greater[0]);
    CHECK(!greater[1]);
    CHECK(!greater[2]);
    CHECK(!greater[3]);
    auto less = mylib::isless(a, b);
    CHECK(less[0]);
    CHECK(!less[1]);
    auto ge = mylib::isgreaterequal(a, b);
    CHECK(ge[2]);
    auto le = mylib::islessequal(a, b);
    CHECK(le[0]);
    CHECK(le[2]);
    CHECK(le[3]);
    auto lg = mylib::islessgreater(a, b);
    CHECK(lg[0]);
    CHECK(!lg[1]);
    CHECK(!lg[2]);
    auto un = mylib::isunordered(a, b);
    CHECK(un[1]);
    CHECK(!un[0]);
    // scalar broadcast arguments
    auto gt = mylib::isgreater(b, 2.5f);
    CHECK(gt[3]);
    CHECK(!gt[0]);
    auto lt = mylib::isless(2.5f, b);
    CHECK(lt[2]);
}

TEST_CASE(math_non_power_of_two_width) {
    using F3 = mylib::vec<float, 3>;
    F3 x = make_vec<F3>(0.5f, 1.0f, 2.0f, 0.0f);
    auto r = mylib::sin(x);
    CHECK_NEAR(r[0], std::sin(0.5f), 1e-6f);
    CHECK_NEAR(r[2], std::sin(2.0f), 1e-6f);
    auto p = mylib::pow(x, F3(2.0f));
    CHECK_NEAR(p[1], 1.0f, 1e-6f);
    CHECK_NEAR(p[2], 4.0f, 1e-6f);
}