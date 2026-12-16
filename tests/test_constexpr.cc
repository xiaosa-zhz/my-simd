#include <mylib/simd.hpp>

#include <array>

namespace {

using V = mylib::vec<int, 4>;
using F = mylib::vec<float, 4>;
using M = V::mask_type;

constexpr bool test_arithmetic() {
    V a(2), b(3);
    V c = a * b + V(1);
    V d = c / V(2);
    V e = c % V(3);
    auto m = c > V(5);
    V sel = mylib::select(m, c, V(0));
    return d[0] == 3 && e[0] == 1 && sel[0] == 7 && sel[3] == 7 &&
           (a + b)[1] == 5 && (a - b)[2] == -1 && (-a)[0] == -2 &&
           (~a)[0] == ~2 && (a << 2)[0] == 8 && (a >> 1)[0] == 1;
}
static_assert(test_arithmetic());

constexpr bool test_masks() {
    M m([](auto ic) { constexpr int i = decltype(ic)::value; return i != 1; });
    M n([](auto ic) { return decltype(ic)::value < 2; });
    M both = m & n;
    M either = m | n;
    M x = m ^ n;
    M not_m = !m;
    return both[0] && !both[1] && !both[2] && either[2] && either[3] &&
           x[3] && !x[0] && !not_m[0] && not_m[1] &&
           m.to_ullong() == 0b1101ull && mylib::reduce_count(m) == 3 &&
           mylib::all_of(M(true)) && mylib::none_of(M(false)) &&
           mylib::any_of(m) && mylib::reduce_min_index(m) == 0 &&
           mylib::reduce_max_index(m) == 3 && (+m)[0] == 1 && (-m)[1] == 0 &&
           (~m)[1] == -1 && m[2] && !m[1];
}
static_assert(test_masks());

constexpr bool test_reductions_and_algorithms() {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value) + 1; });
    M m([](auto ic) { return decltype(ic)::value % 2 == 0; });
    auto mm = mylib::minmax(v, V(3));
    return mylib::reduce(v) == 10 && mylib::reduce(v, m) == 4 &&
           mylib::reduce_min(v) == 1 && mylib::reduce_max(v) == 4 &&
           mylib::reduce_min(v, m) == 1 && mylib::reduce_max(v, m) == 3 &&
           mylib::reduce(v, M(false), std::plus<>{}, 42) == 42 &&
           mm.first[0] == 1 && mm.second[3] == 4 &&
           mylib::clamp(V(5), V(1), V(3))[0] == 3 &&
           mylib::select(true, 1, 2) == 1;
}
static_assert(test_reductions_and_algorithms());

constexpr bool test_load_store() {
    constexpr std::array<float, 4> src{1.0f, 2.0f, 3.0f, 4.0f};
    F v = mylib::unchecked_load<F>(src);
    F w = v * F(2.0f);
    std::array<float, 4> dst{};
    mylib::unchecked_store(w, dst);
    std::array<float, 4> dst2{};
    F::mask_type m([](auto ic) { constexpr int i = decltype(ic)::value; return i >= 2; });
    mylib::partial_store(w, dst2, m);
    constexpr std::array<float, 2> short_src{5.0f, 6.0f};
    F part = mylib::partial_load<F>(short_src);
    return dst[0] == 2.0f && dst[3] == 8.0f && dst2[0] == 0.0f &&
           dst2[2] == 6.0f && part[0] == 5.0f && part[1] == 6.0f &&
           part[2] == 0.0f && part[3] == 0.0f;
}
static_assert(test_load_store());

constexpr bool test_permute_creation() {
    V v([](auto ic) { return static_cast<int>(decltype(ic)::value) * 2; });
    auto r = mylib::permute(v, [](auto i) { return 3 - static_cast<int>(decltype(i)::value); });
    auto r2 = mylib::permute<2>(v, [](auto i) { return static_cast<int>(decltype(i)::value) + 1; });
    V idx([](auto ic) { return 3 - static_cast<int>(decltype(ic)::value); });
    V rd = mylib::permute(v, idx);
    V sub = v[idx];
    V iot = mylib::iota<V>;
    M sel([](auto ic) { constexpr int i = decltype(ic)::value; return i == 1 || i == 3; });
    V comp = mylib::compress(v, sel, -1);
    V exp = mylib::expand(comp, sel, V(0));
    using V2 = mylib::vec<int, 2>;
    V2 a(1), b(2);
    auto c = mylib::cat(a, b);
    auto chunks = mylib::chunk<V2>(v);
    return r[0] == 6 && r[3] == 0 && r2[0] == 2 && r2[1] == 4 &&
           rd[0] == 6 && sub[1] == 4 && iot[3] == 3 &&
           comp[0] == 2 && comp[1] == 6 && comp[2] == -1 &&
           exp[0] == 0 && exp[1] == 2 && exp[3] == 6 &&
           c[0] == 1 && c[2] == 2 && chunks[0][0] == 0 && chunks[1][1] == 6;
}
static_assert(test_permute_creation());

constexpr bool test_bit_operations() {
    using U = mylib::vec<unsigned, 4>;
    U x(0x80000000u);
    U y(0x12345678u);
    auto r = mylib::bit_reverse(U(1u));
    auto b = mylib::byteswap(y);
    auto ce = mylib::bit_ceil(U(5u));
    auto fl = mylib::bit_floor(U(7u));
    auto hs = mylib::has_single_bit(x);
    auto pc = mylib::popcount(y);
    auto lz = mylib::countl_zero(x);
    auto sh = mylib::shl(U(3u), 2);
    auto sr = mylib::shr(U(8u), 3);
    auto rl = mylib::rotl(x, 1);
    auto rr = mylib::rotr(x, 1);
    auto comp = mylib::bit_compress(U(0b1010u), U(0b1100u));
    auto exp = mylib::bit_expand(U(0b10u), U(0b1100u));
    auto rep = mylib::bit_repeat(U(0xAAu), 8);
    auto iabs = mylib::abs(V(-5));
    return r[0] == 0x80000000u && b[0] == 0x78563412u && ce[0] == 8u &&
           fl[0] == 4u && hs[0] && pc[0] == 13 && lz[0] == 0 &&
           sh[0] == 12u && sr[0] == 1u && rl[0] == 1u && rr[0] == 0x40000000u &&
           comp[0] == 0b10u && exp[0] == 0b1000u && rep[0] == 0xAAAAAAAAu &&
           iabs[0] == 5;
}
static_assert(test_bit_operations());

constexpr bool test_gather_scatter() {
    constexpr std::array<int, 6> data{10, 11, 12, 13, 14, 15};
    V idx([](auto ic) { return 5 - static_cast<int>(decltype(ic)::value); });
    V g = mylib::unchecked_gather_from<V>(data, idx);
    std::array<int, 6> out{};
    mylib::unchecked_scatter_to(g, out, idx);
    return g[0] == 15 && g[3] == 12 && out[5] == 15 && out[2] == 12;
}
static_assert(test_gather_scatter());

} // namespace