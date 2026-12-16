#pragma once
#ifndef MYLIB_TEST_HARNESS_HPP
#define MYLIB_TEST_HARNESS_HPP

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace test {

inline int& checks() {
    static int value = 0;
    return value;
}
inline int& failures() {
    static int value = 0;
    return value;
}

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

inline void fail(const char* file, int line, const char* expr) {
    ++failures();
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, expr);
}

inline void fail_near(const char* file, int line, double a, double b, double eps) {
    ++failures();
    std::fprintf(stderr, "  FAIL %s:%d: |%g - %g| > %g\n", file, line, a, b, eps);
}

} // namespace test

#define TEST_CASE(NAME)                                                        \
    static void test_##NAME();                                                 \
    static ::test::Registrar test_registrar_##NAME(#NAME, &test_##NAME);       \
    static void test_##NAME()

#define CHECK(EXPR)                                                            \
    do {                                                                       \
        ++::test::checks();                                                    \
        if (!(EXPR)) ::test::fail(__FILE__, __LINE__, #EXPR);                  \
    } while (false)

#define CHECK_EQ(A, B)                                                         \
    do {                                                                       \
        ++::test::checks();                                                    \
        auto&& test_a = (A);                                                   \
        auto&& test_b = (B);                                                   \
        if (!(test_a == test_b))                                               \
            ::test::fail(__FILE__, __LINE__, #A " == " #B);                    \
    } while (false)

#define CHECK_NEAR(A, B, EPS)                                                  \
    do {                                                                       \
        ++::test::checks();                                                    \
        double test_a = static_cast<double>(A);                                \
        double test_b = static_cast<double>(B);                                \
        if (!(std::fabs(test_a - test_b) <= (EPS)))                            \
            ::test::fail_near(__FILE__, __LINE__, test_a, test_b, (EPS));      \
    } while (false)

#endif // MYLIB_TEST_HARNESS_HPP
