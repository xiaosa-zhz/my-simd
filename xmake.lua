set_project("my-simd")
set_version("0.1.0")

add_rules("mode.debug", "mode.release")

-- The library targets C++23 so that it also works with compilers that do not
-- yet implement all of C++26, while exposing the C++26 <simd> API.
set_languages("c++23")

local warning_flags = {"-Wall", "-Wextra"}
if is_plat("windows") then
    -- MSVC (and clang-cl) syntax.
    warning_flags = {"/W4", "/permissive-"}
elseif is_plat("linux") or is_plat("macosx") then
    -- Over-aligned SIMD storage objects are passed by value internally; the
    -- ABI notes GCC emits for them are harmless.
    table.insert(warning_flags, "-Wno-psabi")
end

-- Scalar fallback kernel library.  Everything that cannot be expressed as
-- an element-wise vector operation lives here (see src/scalar.cpp).
target("mylib_scalar")
    set_kind("static")
    add_includedirs("include", {public = true})
    add_headerfiles("include/(mylib/simd/scalar_api.hpp)")
    add_files("src/scalar.cpp")
    set_languages("c++23")
    add_cxxflags(table.unpack(warning_flags))

-- Header-only, inline SIMD implementation.
target("mylib_simd")
    set_kind("headeronly")
    add_includedirs("include", {public = true})
    add_headerfiles("include/(mylib/**.hpp)")

-- Example / demo program.
target("my-simd")
    set_kind("binary")
    add_deps("mylib_simd", "mylib_scalar")
    add_files("src/main.cc")
    set_languages("c++23")
    add_cxxflags(table.unpack(warning_flags))

-- Test suite.
target("my-simd-tests")
    set_kind("binary")
    add_deps("mylib_simd", "mylib_scalar")
    add_includedirs("tests")
    add_files("tests/*.cc")
    set_languages("c++23")
    add_cxxflags(table.unpack(warning_flags))
    add_tests("run")
