#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>

namespace {

template<class T>
using unsigned_t = std::make_unsigned_t<T>;

template<class T>
std::array<std::uint64_t, 4> a_pattern() {
    using U = unsigned_t<T>;
    constexpr int bits = static_cast<int>(sizeof(T) * 8);
    const U max = static_cast<U>(~U(0));
    const U high = static_cast<U>(U(1) << (bits - 1));
    return {0, static_cast<std::uint64_t>(max), 1, static_cast<std::uint64_t>(high)};
}

template<class T>
std::array<std::uint64_t, 4> b_pattern() {
    using U = unsigned_t<T>;
    constexpr int bits = static_cast<int>(sizeof(T) * 8);
    const U max = static_cast<U>(~U(0));
    const U high = static_cast<U>(U(1) << (bits - 1));
    return {1, static_cast<std::uint64_t>(max - 1),
            static_cast<std::uint64_t>(max), static_cast<std::uint64_t>(high)};
}

template<class T, std::size_t N>
std::array<T, N> from_bits(const std::array<std::uint64_t, 4>& bits) {
    using U = unsigned_t<T>;
    std::array<T, N> out{};
    for (std::size_t i = 0; i < N; ++i)
        out[i] = std::bit_cast<T>(static_cast<U>(bits[i]));
    return out;
}

template<class T, std::size_t N>
void test_unsigned_backend() {
    using U = unsigned_t<T>;
    using V = mylib::vec<T, N>;
    const auto aa = from_bits<T, N>(a_pattern<T>());
    const auto bb = from_bits<T, N>(b_pattern<T>());
    const V a(aa), b(bb);
    const V sum = a + b;
    const V diff = a - b;
    const V prod = a * b;
    const V band = a & b;
    const V bor = a | b;
    const V bxor = a ^ b;
    const V bnot = ~a;
    const V neg = -a;
    for (std::size_t i = 0; i < N; ++i) {
        const U ua = std::bit_cast<U>(a[static_cast<mylib::simd_size_type>(i)]);
        const U ub = std::bit_cast<U>(b[static_cast<mylib::simd_size_type>(i)]);
        CHECK_EQ(std::bit_cast<U>(sum[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua + ub));
        CHECK_EQ(std::bit_cast<U>(diff[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua - ub));
        CHECK_EQ(std::bit_cast<U>(prod[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua * ub));
        CHECK_EQ(std::bit_cast<U>(band[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua & ub));
        CHECK_EQ(std::bit_cast<U>(bor[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua | ub));
        CHECK_EQ(std::bit_cast<U>(bxor[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(ua ^ ub));
        CHECK_EQ(std::bit_cast<U>(bnot[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(~ua));
        CHECK_EQ(std::bit_cast<U>(neg[static_cast<mylib::simd_size_type>(i)]),
                 static_cast<U>(U(0) - ua));
    }
    // Valid per-lane shift counts, including varying and broadcast counts.
    constexpr int bits = static_cast<int>(sizeof(T) * 8);
    std::array<T, N> counts{};
    for (std::size_t i = 0; i < N; ++i) counts[i] = static_cast<T>(i % bits);
    const V vc(counts);
    const V shl_v = a << vc;
    const V shr_v = a >> vc;
    const V shl_u = a << V(static_cast<T>(bits - 1));
    const V shr_u = a >> V(static_cast<T>(bits - 1));
    for (std::size_t i = 0; i < N; ++i) {
        const auto k = static_cast<mylib::simd_size_type>(i);
        const U ua = std::bit_cast<U>(a[k]);
        CHECK_EQ(std::bit_cast<U>(shl_v[k]), static_cast<U>(ua << counts[i]));
        CHECK_EQ(std::bit_cast<U>(shr_v[k]), static_cast<U>(ua >> counts[i]));
        CHECK_EQ(std::bit_cast<U>(shl_u[k]), static_cast<U>(ua << (bits - 1)));
        CHECK_EQ(std::bit_cast<U>(shr_u[k]), static_cast<U>(ua >> (bits - 1)));
    }
    const auto lt = a < b;
    const auto le = a <= b;
    const auto gt = a > b;
    const auto ge = a >= b;
    const auto eq = a == b;
    const auto ne = a != b;
    for (std::size_t i = 0; i < N; ++i) {
        const auto k = static_cast<mylib::simd_size_type>(i);
        CHECK_EQ(lt[k], aa[i] < bb[i]);
        CHECK_EQ(le[k], aa[i] <= bb[i]);
        CHECK_EQ(gt[k], aa[i] > bb[i]);
        CHECK_EQ(ge[k], aa[i] >= bb[i]);
        CHECK_EQ(eq[k], aa[i] == bb[i]);
        CHECK_EQ(ne[k], aa[i] != bb[i]);
    }
}

template<class T, std::size_t N>
void test_signed_backend() {
    using U = unsigned_t<T>;
    using V = mylib::vec<T, N>;
    const auto aa = from_bits<T, N>(a_pattern<T>());
    const auto bb = from_bits<T, N>(b_pattern<T>());
    const V a(aa), b(bb);
    const V sum = a + b;
    const V diff = a - b;
    const V prod = a * b;
    const V band = a & b;
    const V bor = a | b;
    const V bxor = a ^ b;
    const V bnot = ~a;
    const V neg = -a;
    for (std::size_t i = 0; i < N; ++i) {
        const auto k = static_cast<mylib::simd_size_type>(i);
        const U ua = std::bit_cast<U>(a[k]);
        const U ub = std::bit_cast<U>(b[k]);
        CHECK_EQ(std::bit_cast<U>(sum[k]), static_cast<U>(ua + ub));
        CHECK_EQ(std::bit_cast<U>(diff[k]), static_cast<U>(ua - ub));
        CHECK_EQ(std::bit_cast<U>(prod[k]), static_cast<U>(ua * ub));
        CHECK_EQ(std::bit_cast<U>(band[k]), static_cast<U>(ua & ub));
        CHECK_EQ(std::bit_cast<U>(bor[k]), static_cast<U>(ua | ub));
        CHECK_EQ(std::bit_cast<U>(bxor[k]), static_cast<U>(ua ^ ub));
        CHECK_EQ(std::bit_cast<U>(bnot[k]), static_cast<U>(~ua));
        CHECK_EQ(std::bit_cast<U>(neg[k]), static_cast<U>(U(0) - ua));
    }
    const auto lt = a < b;
    const auto le = a <= b;
    const auto gt = a > b;
    const auto ge = a >= b;
    const auto eq = a == b;
    const auto ne = a != b;
    for (std::size_t i = 0; i < N; ++i) {
        const auto k = static_cast<mylib::simd_size_type>(i);
        CHECK_EQ(lt[k], aa[i] < bb[i]);
        CHECK_EQ(le[k], aa[i] <= bb[i]);
        CHECK_EQ(gt[k], aa[i] > bb[i]);
        CHECK_EQ(ge[k], aa[i] >= bb[i]);
        CHECK_EQ(eq[k], aa[i] == bb[i]);
        CHECK_EQ(ne[k], aa[i] != bb[i]);
    }
    // Signed arithmetic right shifts of negative lanes.
    constexpr int bits = static_cast<int>(sizeof(T) * 8);
    const V rc = V(static_cast<T>(1));
    const V sh = a >> rc;
    const V shv = a >> V(static_cast<T>(bits - 1));
    for (std::size_t i = 0; i < N; ++i) {
        const auto k = static_cast<mylib::simd_size_type>(i);
        CHECK_EQ(sh[k], static_cast<T>(aa[i] >> 1));
        CHECK_EQ(shv[k], static_cast<T>(aa[i] >> (bits - 1)));
    }
}

template<class T>
void test_backend_widths_unsigned() {
    test_unsigned_backend<T, 3>();
    test_unsigned_backend<T, 4>();
}

template<class T>
void test_backend_widths_signed() {
    test_signed_backend<T, 3>();
    test_signed_backend<T, 4>();
}

} // namespace

TEST_CASE(intrin_unsigned_backend) {
    test_backend_widths_unsigned<std::uint8_t>();
    test_backend_widths_unsigned<std::uint16_t>();
    test_backend_widths_unsigned<std::uint32_t>();
    test_backend_widths_unsigned<std::uint64_t>();
}

TEST_CASE(intrin_signed_backend) {
    test_backend_widths_signed<std::int8_t>();
    test_backend_widths_signed<std::int16_t>();
    test_backend_widths_signed<std::int32_t>();
    test_backend_widths_signed<std::int64_t>();
}

TEST_CASE(intrin_load_store_non_power_of_two) {
    std::array<std::uint8_t, 9> src{1, 2, 3, 4, 5, 6, 7, 8, 9};
    using V8 = mylib::vec<std::uint8_t, 5>;
    V8 v = mylib::unchecked_load<V8>(src.data() + 1, 5);
    for (int i = 0; i < 5; ++i) CHECK_EQ(v[i], static_cast<std::uint8_t>(i + 2));
    V8::mask_type mask([](auto ic) { return decltype(ic)::value % 2 == 0; });
    std::array<std::uint8_t, 5> dst{0, 0, 0, 0, 0};
    mylib::unchecked_store(v, dst, mask);
    CHECK_EQ(dst[0], 2);
    CHECK_EQ(dst[1], 0);
    CHECK_EQ(dst[2], 4);
    CHECK_EQ(dst[3], 0);
    CHECK_EQ(dst[4], 6);

    using V64 = mylib::vec<std::uint64_t, 3>;
    const std::array<std::uint64_t, 2> short_src{0x1122334455667788ull,
                                                0x99aabbccddeeff00ull};
    V64 part = mylib::partial_load<V64>(short_src);
    CHECK_EQ(part[0], short_src[0]);
    CHECK_EQ(part[1], short_src[1]);
    CHECK_EQ(part[2], 0ull);
    std::array<std::uint64_t, 3> out{};
    mylib::partial_store(part, out.data(), 2);
    CHECK_EQ(out[0], short_src[0]);
    CHECK_EQ(out[1], short_src[1]);
    CHECK_EQ(out[2], 0ull);
}
