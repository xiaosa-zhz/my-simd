# my-simd

一个按照 C++26 草案 [[simd]](https://eel.is/c++draft/simd) 所规定 API 编写的 SIMD 库。
所有公开名称直接放在顶层命名空间 `mylib` 中（不向 `std` 添加任何内容）；
此外提供了 `mylib::simd` 便捷命名空间，方便对照草案中的 `std::simd` 名称。

## 特性

- **目标平台**：x86_64 与 AArch64，支持 GCC、Clang 与 MSVC（Windows x64 / WoA）。
  本地 x86_64 GCC 16 / Clang 23 以及 AArch64 GCC 15 + QEMU 下全部测试通过；
  CI 另含原生 ARM64 runner 与 Windows x64 / Windows on Arm runner。
- **构建系统**：[xmake](https://xmake.io)。头文件库目标为 `mylib_simd`，
  scalar fallback 静态库目标为 `mylib_scalar`，示例程序为 `my-simd`，
  测试程序为 `my-simd-tests`。
- **命名空间**：所有 API 位于 `mylib`（例如 `mylib::vec<float>`、
  `mylib::basic_vec`、`mylib::basic_mask`、`mylib::select`）。
- **intrinsic 后端 + 标量回退分离**：
  - 可 SIMD 化的逐元素运算（算术、位运算、移位、比较、select、mask 运算、
    broadcast 与 load/store）全部在头文件中内联实现，底层使用硬件 intrinsic
    函数而非编译器向量扩展：x86_64 上使用 SSE2，启用编译选项时自动使用
    AVX/AVX2 与 AVX-512F；AArch64 与 Windows on Arm 上使用 NEON。
    没有对应向量指令的元素类型或运算走可移植标量循环。
    也可定义 `MYLIB_NO_INTRINSICS`（旧的 `MYLIB_NO_GCC_VECTOR_EXT` 仍作为别名）
    强制使用该标量后端。
  - 无法用 SIMD 指令表达的部分放在独立静态库 `libmylib_scalar.a`
    （`src/scalar.cpp`，接口见 `include/mylib/simd/scalar_api.hpp`）：
    超越函数（`sin`/`cos`/`exp`/`log`/`pow`/`erf`/... ）、
    整数除法/取模、部分 `<cmath>` 辅助函数与 `remquo`/`frexp`/`modf` 等。
    头文件中的数学函数在运行时把数据交给该库处理；测试程序必须链接
    `mylib_scalar`。
- **编译器要求**：支持 GCC/Clang（C++23 模式即可，C++26 下同样可用）。
  需要 GCC 13+ 或 Clang 16+ 左右对概念、`std::ranges`、`std::byteswap`
  等特性的支持。
- **ABI**：使用实现定义的 ABI 标签 `abi_bytes<Bytes>` 与 `abi_lanes<N>`。
  `native_abi<T>` 在 x86_64 上根据 `__SSE2__` / `__AVX__` / `__AVX512F__`
  选择 16/32/64 字节向量，在 AArch64 上使用 16 字节 NEON 向量。
  可通过 `MYLIB_NATIVE_VECTOR_BYTES` 覆盖原生向量宽度。
  非 2 的幂宽度（如 `vec<float, 3>`、`vec<int, 5>`）会被内部填充到
  2 的幂，填充 lane 永远不可观测。

## 构建与测试

```sh
export PATH="$HOME/.local/bin:$PATH"   # 如果 xmake 安装在 $HOME/.local
xmake f -c -y -m release
xmake build
xmake test
xmake run my-simd
```

切换编译器：

```sh
xmake f -c -y -m release --toolchain=clang
xmake build && xmake test
```

交叉编译 AArch64（宿主机需要 `g++-aarch64-linux-gnu`、`qemu-user`）：

```sh
xmake f -c -y -m release -p cross -a arm64 --cross=aarch64-linux-gnu-
xmake build
qemu-aarch64 -L /usr/aarch64-linux-gnu build/cross/arm64/release/my-simd-tests
```

## 使用示例

```cpp
#include <mylib/simd.hpp>
#include <array>

int main() {
    using Vec = mylib::vec<float>;          // 原生宽度的 float 向量
    std::array<float, Vec::size()> in{};
    // ... 填充 in ...
    Vec x = mylib::unchecked_load<Vec>(in);
    Vec y = mylib::sqrt(x * x + Vec(1.0f));
    auto mask = y > Vec(2.0f);
    Vec z = mylib::select(mask, y, Vec(0.0f));
    std::array<float, Vec::size()> out{};
    mylib::unchecked_store(z, out);
}
```

## API 覆盖范围

已实现草案 [[simd]](https://eel.is/c++draft/simd) 的主要部分：

- `basic_vec` / `vec` / `basic_mask` / `mask`、`simd_size_v`、
  `mask_size_v`、`abi_type`、`size()`、`begin()/end()` 与
  `simd-iterator`。
- 构造：广播、转换构造（含 explicit 规则与值保持检查）、生成器、
  contiguous range / 带 mask 的 range 构造、CTAD。
- 下标、动态/静态 `permute`、`compress`/`expand`、`gather`/`scatter`。
- 一元/二元/复合赋值运算符、比较、`select`、`min`/`max`/`minmax`/
  `clamp`。
- `reduce`（含 mask、自定义二元运算）、`reduce_min`/`reduce_max`。
- `unchecked_load`/`partial_load`/`unchecked_store`/`partial_store`
  （range、指针+长度、迭代器+哨兵、mask、flags：`flag_convert`、
  `flag_aligned`、`flag_overaligned<N>`）。
- `chunk`、`cat`、`iota`。
- `flags` 及其 `operator|`；`alignment`、`rebind`、`resize`。
- 位操作：`byteswap`、`bit_reverse`、`bit_ceil`、`bit_floor`、
  `has_single_bit`、`shl`/`shr`、`rotl`/`rotr`、`bit_repeat`、
  `countl_zero`/`countl_one`/`countr_zero`/`countr_one`/`popcount`、
  `bit_width`、`bit_compress`/`bit_expand`。
- 数学函数：`<cmath>` 中的常用一元/二元/三元函数（含标量广播重载）、
  `abs`/`fabs`、`frexp`/`ldexp`/`modf`/`remquo`/`logb`/`ilogb`/
  `scalbn`/`scalbln`、`rint`/`lrint`/`llrint`/`round`/`lround`/
  `llround`、`fpclassify`、`isfinite`/`isinf`/`isnan`/`isnormal`/
  `signbit`，以及 `isgreater` 等比较谓词。

### 尚未实现 / 说明

- 复数向量（草案中的 `complex<T>` 重载、`real/imag`、复数数学）尚未实现。
- 草案 `[simd.math]` 末尾的特殊函数（`assoc_laguerre`、`beta`、
  `cyl_bessel_*`、`ellint_*` 等）尚未实现。
- `_Float16`/`std::float16_t` 作为元素类型尚未支持（`float` 与 `double`
  已支持）。
- `constexpr` 支持覆盖核心运算、mask、load/store、permute、创建、位操作等；
  数学函数在 GCC 16 C++26 的 `std::` 数学函数为 `constexpr` 时可常量求值，
  其他编译器上只在运行期通过 scalar 库求值。
- 对齐相关的 flags 会被接受并检查约束，但实现不依赖它们生成对齐加载指令，
  因此不会因为未对齐而发生未定义行为。

## 目录结构

```
include/mylib/simd.hpp            总入口
include/mylib/simd/config.hpp     类型、ABI 标签、flags、traits
include/mylib/simd/intrin.hpp     intrinsic 后端（x86 SSE2/AVX/AVX-512 与 AArch64 NEON）
include/mylib/simd/traits.hpp     概念与 resize/rebind/alignment
include/mylib/simd/iterator.hpp   simd_iterator
include/mylib/simd/mask.hpp       basic_mask
include/mylib/simd/vec.hpp        basic_vec 与核心非成员运算
include/mylib/simd/loadstore.hpp  load/store
include/mylib/simd/permute.hpp    permute/compress/expand/gather/scatter/chunk/cat/iota
include/mylib/simd/bit.hpp        位操作
include/mylib/simd/math.hpp       数学函数
include/mylib/simd/scalar_api.hpp scalar 库接口
src/scalar.cpp                    scalar fallback 静态库实现
src/main.cc                       示例程序
tests/                            自研轻量测试框架与测试集
.github/workflows/ci.yml          GitHub Actions：x86_64 / aarch64 原生 / aarch64 交叉 + QEMU
```

## GitHub Actions

`.github/workflows/ci.yml` 中包含以下组合：

| Job | 运行环境 | 编译器 / 工具 |
| --- | --- | --- |
| `linux-x86_64` | ubuntu-latest (x86_64) | GCC baseline / AVX2 / AVX-512（仅编译）/ 标量后端、Clang baseline |
| `linux-aarch64-native` | ubuntu-24.04-arm (AArch64) | GCC、Clang |
| `linux-aarch64-cross` | ubuntu-latest (x86_64) | `aarch64-linux-gnu-g++` 交叉编译 + `qemu-aarch64` 运行 |
| `windows` | windows-latest / windows-11-arm | MSVC，x64 与 ARM64（WoA） |

## 测试

测试使用 `tests/test_harness.hpp` 中的轻量框架（无第三方依赖）。
运行 `xmake test` 或直接执行生成的测试二进制；当前共 60+ 个测试用例、
2400+ 个断言，覆盖核心运算、mask、归约、load/store、permute、创建、
位操作、数学函数、迭代器、constexpr 求值以及 scalar 库本身。
