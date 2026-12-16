#pragma once
#ifndef MYLIB_SIMD_HPP
#define MYLIB_SIMD_HPP 1

// Umbrella header for the mylib data-parallel (simd) library.
#include <mylib/simd/config.hpp>
#include <mylib/simd/traits.hpp>
#include <mylib/simd/iterator.hpp>
#include <mylib/simd/mask.hpp>
#include <mylib/simd/vec.hpp>
#include <mylib/simd/loadstore.hpp>
#include <mylib/simd/permute.hpp>
#include <mylib/simd/bit.hpp>
#include <mylib/simd/math.hpp>

// Convenience alias namespace: the API lives directly in namespace mylib, and
// mylib::simd makes the draft's std::simd spelling easy to translate.
namespace mylib::simd {
using namespace ::mylib;
}

#if defined(__GNUC__) || defined(__clang__)
#  pragma GCC diagnostic pop
#endif

#endif // MYLIB_SIMD_HPP