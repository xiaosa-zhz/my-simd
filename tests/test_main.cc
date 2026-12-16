#include "test_harness.hpp"

int main() {
    int case_count = 0;
    for (const auto& c : test::registry()) {
        ++case_count;
        const int before = test::failures();
        c.fn();
        if (test::failures() != before)
            std::fprintf(stderr, "[FAILED] %s\n", c.name);
    }
    std::printf("%d test cases, %d checks, %d failures\n", case_count, test::checks(),
                test::failures());
    return test::failures() == 0 ? 0 : 1;
}
