#include "test_harness.hpp"

#include <mylib/simd/scalar_api.hpp>

#include <array>
#include <cmath>
#include <cstdint>

TEST_CASE(scalar_divide_and_modulo) {
    std::array<int, 5> a{10, -7, 7, 100, -100};
    std::array<int, 5> b{3, 3, -3, 7, 9};
    std::array<int, 5> q{}, r{};
    mylib::scalar::divide(a.data(), b.data(), q.data(), a.size());
    mylib::scalar::modulo(a.data(), b.data(), r.data(), a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK_EQ(q[i], a[i] / b[i]);
        CHECK_EQ(r[i], a[i] % b[i]);
    }
    std::array<unsigned char, 4> ua{200, 100, 33, 255};
    std::array<unsigned char, 4> ub{7, 6, 5, 16};
    std::array<unsigned char, 4> uq{}, ur{};
    mylib::scalar::divide(ua.data(), ub.data(), uq.data(), ua.size());
    mylib::scalar::modulo(ua.data(), ub.data(), ur.data(), ua.size());
    for (std::size_t i = 0; i < ua.size(); ++i) {
        CHECK_EQ(static_cast<int>(uq[i]), static_cast<int>(ua[i] / ub[i]));
        CHECK_EQ(static_cast<int>(ur[i]), static_cast<int>(ua[i] % ub[i]));
    }
}

TEST_CASE(scalar_math_kernels) {
    std::array<double, 4> x{-1.0, -0.5, 0.5, 1.0};
    std::array<double, 4> out{};
    mylib::scalar::sin(x.data(), out.data(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i) CHECK_NEAR(out[i], std::sin(x[i]), 1e-15);
    mylib::scalar::exp(x.data(), out.data(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i) CHECK_NEAR(out[i], std::exp(x[i]), 1e-14);
    mylib::scalar::erf(x.data(), out.data(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i) CHECK_NEAR(out[i], std::erf(x[i]), 1e-15);
    std::array<float, 3> xf{0.25f, 1.5f, 4.0f};
    std::array<float, 3> outf{};
    mylib::scalar::sqrt(xf.data(), outf.data(), xf.size());
    for (std::size_t i = 0; i < xf.size(); ++i) CHECK_NEAR(outf[i], std::sqrt(xf[i]), 1e-6);

    std::array<double, 3> y{2.0, 3.0, 4.0};
    std::array<double, 3> binary{};
    mylib::scalar::pow(x.data(), y.data(), binary.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(binary[i], std::pow(x[i], y[i]), 1e-14);
    std::array<double, 3> z{1.0, 2.0, 3.0};
    std::array<double, 3> ternary{};
    mylib::scalar::fma(x.data(), y.data(), z.data(), ternary.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(ternary[i], std::fma(x[i], y[i], z[i]), 1e-15);
    mylib::scalar::lerp(x.data(), y.data(), z.data(), ternary.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(ternary[i], std::lerp(x[i], y[i], z[i]), 1e-15);
    std::array<double, 3> h3{};
    mylib::scalar::hypot3(x.data(), y.data(), z.data(), h3.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(h3[i], std::hypot(x[i], y[i], z[i]), 1e-14);
    std::array<double, 4> remain{};
    mylib::scalar::remainder(x.data(), y.data(), remain.data(), 3);
    // just make sure a few functions can be called through the library
    mylib::scalar::atan2(y.data(), x.data(), remain.data(), 3);
    mylib::scalar::fmax(x.data(), y.data(), remain.data(), 3);
    CHECK(true);
}

TEST_CASE(scalar_math_side_results) {
    std::array<double, 3> x{8.0, -3.5, 1.25};
    std::array<double, 3> mant{}, frac{}, intpart{};
    std::array<int, 3> expv{}, qv{};
    mylib::scalar::frexp(x.data(), mant.data(), expv.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) {
        int e = 0;
        double m = std::frexp(x[i], &e);
        CHECK_NEAR(mant[i], m, 0.0);
        CHECK_EQ(expv[i], e);
    }
    mylib::scalar::modf(x.data(), frac.data(), intpart.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) {
        double ip = 0;
        double fp = std::modf(x[i], &ip);
        CHECK_NEAR(frac[i], fp, 0.0);
        CHECK_NEAR(intpart[i], ip, 0.0);
    }
    std::array<double, 3> numer{7.5, -7.5, 1.0};
    std::array<double, 3> denom{2.0, 2.0, 3.0};
    std::array<double, 3> rem{};
    mylib::scalar::remquo(numer.data(), denom.data(), rem.data(), qv.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) {
        int q = 0;
        double r = std::remquo(numer[i], denom[i], &q);
        CHECK_NEAR(rem[i], r, 0.0);
        CHECK_EQ(qv[i], q);
    }
    std::array<int, 3> e2{2, -1, 0};
    std::array<double, 3> scaled{};
    mylib::scalar::ldexp(x.data(), e2.data(), scaled.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(scaled[i], std::ldexp(x[i], e2[i]), 0.0);
    mylib::scalar::scalbn(x.data(), e2.data(), scaled.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(scaled[i], std::scalbn(x[i], e2[i]), 0.0);
    std::array<long, 3> e3{2, -1, 0};
    mylib::scalar::scalbln(x.data(), e3.data(), scaled.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_NEAR(scaled[i], std::scalbln(x[i], e3[i]), 0.0);

    std::array<long, 3> lr{};
    std::array<long long, 3> llr{};
    std::array<int, 3> ilog{};
    mylib::scalar::lrint(x.data(), lr.data(), 3);
    mylib::scalar::llrint(x.data(), llr.data(), 3);
    mylib::scalar::lround(x.data(), lr.data(), 3);
    mylib::scalar::llround(x.data(), llr.data(), 3);
    mylib::scalar::ilogb(x.data(), ilog.data(), 3);
    mylib::scalar::fpclassify(x.data(), ilog.data(), 3);
    CHECK(ilog[0] == FP_NORMAL || ilog[0] == FP_SUBNORMAL);
}
