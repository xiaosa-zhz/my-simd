#include "test_harness.hpp"

#include <mylib/simd.hpp>

#include <bit>
#include <cstdint>
#include <limits>

namespace {

using U = mylib::vec<std::uint32_t, 4>;
using I = mylib::vec<std::int32_t, 4>;

template<class T>
constexpr T ref_bit_reverse(T x) {
    using UT = std::make_unsigned_t<T>;
    UT u = static_cast<UT>(x);
    UT r = 0;
    int bits = static_cast<int>(sizeof(UT) * 8);
    for (int i = 0; i < bits; ++i) {
        r = static_cast<UT>((r << 1) | (u & 1));
        u >>= 1;
    }
    return static_cast<T>(r);
}

template<class T>
constexpr T ref_bit_repeat(T x, int l) {
    using UT = std::make_unsigned_t<T>;
    UT u = static_cast<UT>(x);
    UT r = 0;
    constexpr int bits = static_cast<int>(sizeof(UT) * 8);
    for (int n = 0; n < bits; ++n)
        if ((u >> (n % l)) & 1) r = static_cast<UT>(r | (UT(1) << n));
    return static_cast<T>(r);
}

template<class T>
constexpr T ref_bit_compress(T x, T m) {
    using UT = std::make_unsigned_t<T>;
    UT ux = static_cast<UT>(x), um = static_cast<UT>(m), r = 0;
    int k = 0;
    constexpr int bits = static_cast<int>(sizeof(UT) * 8);
    for (int n = 0; n < bits; ++n) {
        if (!((um >> n) & 1)) continue;
        if ((ux >> n) & 1) r = static_cast<UT>(r | (UT(1) << k));
        ++k;
    }
    return static_cast<T>(r);
}

template<class T>
constexpr T ref_bit_expand(T x, T m) {
    using UT = std::make_unsigned_t<T>;
    UT ux = static_cast<UT>(x), um = static_cast<UT>(m), r = 0;
    int k = 0;
    constexpr int bits = static_cast<int>(sizeof(UT) * 8);
    for (int n = 0; n < bits; ++n) {
        if (!((um >> n) & 1)) continue;
        if ((ux >> k) & 1) r = static_cast<UT>(r | (UT(1) << n));
        ++k;
    }
    return static_cast<T>(r);
}

} // namespace

TEST_CASE(bit_counts_and_byteswap) {
    U x([](auto ic) {
        constexpr int i = decltype(ic)::value;
        return i == 0 ? 0u : (i == 1 ? 1u : (i == 2 ? 0x80000000u : 0xffffffffu));
    });
    auto width = mylib::bit_width(x);
    CHECK_EQ(width[0], 0);
    CHECK_EQ(width[1], 1);
    CHECK_EQ(width[2], 32);
    CHECK_EQ(width[3], 32);
    auto lz = mylib::countl_zero(x);
    CHECK_EQ(lz[0], 32);
    CHECK_EQ(lz[1], 31);
    CHECK_EQ(lz[2], 0);
    auto lo = mylib::countl_one(x);
    CHECK_EQ(lo[0], 0);
    CHECK_EQ(lo[3], 32);
    auto rz = mylib::countr_zero(x);
    CHECK_EQ(rz[0], 32);
    CHECK_EQ(rz[1], 0);
    CHECK_EQ(rz[2], 31);
    auto ro = mylib::countr_one(x);
    CHECK_EQ(ro[3], 32);
    CHECK_EQ(ro[1], 1);
    auto pc = mylib::popcount(x);
    CHECK_EQ(pc[0], 0);
    CHECK_EQ(pc[1], 1);
    CHECK_EQ(pc[2], 1);
    CHECK_EQ(pc[3], 32);

    U bs = mylib::byteswap(U(0x12345678u));
    CHECK_EQ(bs[0], 0x78563412u);
    mylib::vec<std::uint16_t, 4> b16(std::uint16_t(0x1234));
    auto bs16 = mylib::byteswap(b16);
    CHECK_EQ(bs16[0], std::uint16_t(0x3412));
    mylib::vec<std::uint8_t, 4> b8(std::uint8_t(0x12));
    CHECK_EQ(mylib::byteswap(b8)[0], std::uint8_t(0x12));
}

TEST_CASE(bit_reverse_ceil_floor_single) {
    U v([](auto ic) {
        constexpr int i = decltype(ic)::value;
        return i == 0 ? 0u : (i == 1 ? 1u : (i == 2 ? 0x0000f0f0u : 0x12345678u));
    });
    auto r = mylib::bit_reverse(v);
    for (int i = 0; i < 4; ++i)
        CHECK_EQ(r[i], ref_bit_reverse(v[i]));
    auto c = mylib::bit_ceil(U(5u));
    CHECK_EQ(c[0], 8u);
    auto c0 = mylib::bit_ceil(U(0u));
    CHECK_EQ(c0[0], 1u);
    auto c16 = mylib::bit_ceil(U(16u));
    CHECK_EQ(c16[0], 16u);
    auto f = mylib::bit_floor(U(7u));
    CHECK_EQ(f[0], 4u);
    CHECK_EQ(mylib::bit_floor(U(0u))[0], 0u);
    auto single = mylib::has_single_bit(U(16u));
    CHECK(single[0]);
    auto not_single = mylib::has_single_bit(U(0u));
    CHECK(!not_single[0]);
    auto not_single2 = mylib::has_single_bit(U(6u));
    CHECK(!not_single2[0]);
}

TEST_CASE(bit_rotate_and_repeat) {
    U v(0x80000001u);
    auto rl = mylib::rotl(v, 1);
    CHECK_EQ(rl[0], 0x00000003u);
    auto rr = mylib::rotr(v, 1);
    CHECK_EQ(rr[0], 0xC0000000u);
    auto rl_neg = mylib::rotl(v, -1);
    CHECK_EQ(rl_neg[0], rr[0]);
    auto rr_neg = mylib::rotr(v, -1);
    CHECK_EQ(rr_neg[0], rl[0]);
    auto rl_big = mylib::rotl(v, 33);
    CHECK_EQ(rl_big[0], rl[0]);
    auto rr_big = mylib::rotr(v, 33);
    CHECK_EQ(rr_big[0], rr[0]);

    U s(1u);
    auto rlv = mylib::rotl(v, s);
    CHECK_EQ(rlv[0], rl[0]);
    auto rrv = mylib::rotr(v, s);
    CHECK_EQ(rrv[0], rr[0]);

    auto rep = mylib::bit_repeat(U(0xCu), 4);
    CHECK_EQ(rep[0], 0xCCCCCCCCu);
    CHECK_EQ(rep[0], ref_bit_repeat(0xCu, 4));
    mylib::vec<std::uint8_t, 4> rep8(std::uint8_t(0x0A));
    auto rep8v = mylib::bit_repeat(rep8, 4);
    CHECK_EQ(rep8v[0], std::uint8_t(0xAA));
    U repv = mylib::bit_repeat(U(0xAAu), U(8u));
    CHECK_EQ(repv[0], 0xAAAAAAAAu);
}

TEST_CASE(bit_compress_expand) {
    U x(0b1010u);
    U m(0b1100u);
    auto c = mylib::bit_compress(x, m);
    CHECK_EQ(c[0], 0b10u);
    CHECK_EQ(c[0], ref_bit_compress(0b1010u, 0b1100u));
    auto e = mylib::bit_expand(U(0b10u), m);
    CHECK_EQ(e[0], 0b1000u);
    auto cs = mylib::bit_compress(x, 0b1100u);
    CHECK_EQ(cs[0], 0b10u);
    auto es = mylib::bit_expand(U(0b10u), 0b1100u);
    CHECK_EQ(es[0], 0b1000u);
    for (std::uint32_t mask = 0; mask < 16; ++mask) {
        U vx(0b1101u | (mask << 8));
        U mm(mask);
        auto cc = mylib::bit_compress(vx, mm);
        auto ee = mylib::bit_expand(vx, mm);
        CHECK_EQ(cc[0], ref_bit_compress(std::uint32_t(0b1101u | (mask << 8)), mask));
        CHECK_EQ(ee[0], ref_bit_expand(std::uint32_t(0b1101u | (mask << 8)), mask));
    }
}

TEST_CASE(bit_shift_edge_cases) {
    I i(5);
    CHECK_EQ(mylib::shl(i, 2)[0], 20);
    CHECK_EQ(mylib::shl(I(-5), 2)[0], -20);
    CHECK_EQ(mylib::shl(I(-5), -1)[0], -3); // floor(-2.5)
    CHECK_EQ(mylib::shl(I(5), -1)[0], 2);
    CHECK_EQ(mylib::shl(I(5), 40)[0], 0);
    CHECK_EQ(mylib::shl(I(-5), 40)[0], 0);
    CHECK_EQ(mylib::shr(I(5), 2)[0], 1);
    CHECK_EQ(mylib::shr(I(-5), 2)[0], -2); // floor(-1.25)
    CHECK_EQ(mylib::shr(I(5), -2)[0], 20);
    CHECK_EQ(mylib::shr(I(-5), -2)[0], -20);
    CHECK_EQ(mylib::shr(I(-5), 40)[0], -1);
    CHECK_EQ(mylib::shr(I(5), 40)[0], 0);
    CHECK_EQ(mylib::shl(I(5), 0)[0], 5);

    using UI = mylib::vec<std::uint32_t, 4>;
    CHECK_EQ(mylib::shl(UI(0x80000000u), 1)[0], 0u);
    CHECK_EQ(mylib::shr(UI(0x80000000u), 1)[0], 0x40000000u);
    CHECK_EQ(mylib::shr(UI(1u), 40)[0], 0u);
    CHECK_EQ(mylib::shl(UI(1u), -1)[0], 0u);
    CHECK_EQ(mylib::shr(UI(8u), -1)[0], 16u);

    // vector shift with negative and large counts
    I counts([](auto ic) {
        constexpr int k = decltype(ic)::value;
        return k == 0 ? 1 : (k == 1 ? -1 : (k == 2 ? 40 : 0));
    });
    I vals(16);
    auto sh = mylib::shl(vals, counts);
    CHECK_EQ(sh[0], 32);
    CHECK_EQ(sh[1], 8);
    CHECK_EQ(sh[2], 0);
    CHECK_EQ(sh[3], 16);
    auto shr = mylib::shr(vals, counts);
    CHECK_EQ(shr[0], 8);
    CHECK_EQ(shr[1], 32);
    CHECK_EQ(shr[2], 0);
    CHECK_EQ(shr[3], 16);
}

TEST_CASE(bit_other_widths) {
    using U8 = mylib::vec<std::uint8_t, 4>;
    auto pc = mylib::popcount(U8(std::uint8_t(0xFF)));
    CHECK_EQ(pc[0], 8);
    auto bw = mylib::bit_width(U8(std::uint8_t(255)));
    CHECK_EQ(static_cast<int>(bw[0]), 8);
    auto lz = mylib::countl_zero(U8(std::uint8_t(1)));
    CHECK_EQ(static_cast<int>(lz[0]), 7);
    using U64 = mylib::vec<std::uint64_t, 2>;
    auto rev = mylib::bit_reverse(U64(1ull));
    CHECK_EQ(rev[0], 0x8000000000000000ull);
    auto lz64 = mylib::countl_zero(U64(1ull));
    CHECK_EQ(static_cast<int>(lz64[0]), 63);
    auto rep = mylib::bit_repeat(U64(0xFull), 4);
    CHECK_EQ(rep[0], 0xFFFFFFFFFFFFFFFFull);
}