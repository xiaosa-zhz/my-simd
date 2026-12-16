// Small demonstration program for the mylib simd library.
//
// Build and run with:
//   xmake build && xmake run my-simd

#include <mylib/simd.hpp>

#include <array>
#include <cstdio>

int main() {
    using Vec = mylib::vec<float>;
    constexpr mylib::simd_size_type width = Vec::size();

    std::array<float, static_cast<std::size_t>(width)> input{};
    for (mylib::simd_size_type i = 0; i < width; ++i)
        input[static_cast<std::size_t>(i)] = static_cast<float>(i + 1);

    const Vec x = mylib::unchecked_load<Vec>(input);
    const Vec y = x * x + Vec(1.0f);
    const Vec root = mylib::sqrt(y);

    std::array<float, static_cast<std::size_t>(width)> output{};
    mylib::unchecked_store(root, output);

    std::printf("mylib simd demo (width = %d, native vector bytes = %zu)\n", width,
                static_cast<std::size_t>(width) * sizeof(float));
    for (mylib::simd_size_type i = 0; i < width; ++i)
        std::printf("  sqrt(%g^2 + 1) = %g\n",
                    static_cast<double>(input[static_cast<std::size_t>(i)]),
                    static_cast<double>(output[static_cast<std::size_t>(i)]));
    return 0;
}
