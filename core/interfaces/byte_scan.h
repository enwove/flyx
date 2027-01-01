// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The next byte of a kind in a text, looked for sixteen bytes at a time where the CPU has SSE2 (every x86-64 has).  A
// kind is a type with at(char), whether the byte is one, and with SSE2 at(__m128i): the bytes that are, all bits set.
#pragma once

#include <bit>
#include <cstddef>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_BYTE_SCAN_SSE2 1
#else
#define FLYX_BYTE_SCAN_SSE2 0
#endif

namespace flyx::interfaces {

// One of the characters named.
template <char... Of>
struct AnyOf {
  static constexpr bool at(char c) noexcept { return ((c == Of) || ...); }
#if FLYX_BYTE_SCAN_SSE2
  static __m128i at(__m128i v) noexcept {
    __m128i is = _mm_setzero_si128();
    ((is = _mm_or_si128(is, _mm_cmpeq_epi8(v, _mm_set1_epi8(Of)))), ...);
    return is;
  }
#endif
};

// A control character: below the space.
struct Control {
  static constexpr bool at(char c) noexcept { return static_cast<unsigned char>(c) < 0x20; }
#if FLYX_BYTE_SCAN_SSE2
  static __m128i at(__m128i v) noexcept { return _mm_cmpeq_epi8(_mm_min_epu8(v, _mm_set1_epi8(0x1f)), v); }
#endif
};

// A control character or a byte of a character past ASCII: below the space as a signed number.
struct ControlOrPastAscii {
  static constexpr bool at(char c) noexcept { return static_cast<signed char>(c) < 0x20; }
#if FLYX_BYTE_SCAN_SSE2
  static __m128i at(__m128i v) noexcept { return _mm_cmpgt_epi8(_mm_set1_epi8(0x20), v); }
#endif
};

template <class... Kinds>
struct Either {
  static constexpr bool at(char c) noexcept { return (Kinds::at(c) || ...); }
#if FLYX_BYTE_SCAN_SSE2
  static __m128i at(__m128i v) noexcept {
    __m128i is = _mm_setzero_si128();
    ((is = _mm_or_si128(is, Kinds::at(v))), ...);
    return is;
  }
#endif
};

// What a JSON string's bytes are not copied as they are for: escaped, or part of a character to be checked.
using JsonSpecial = Either<ControlOrPastAscii, AnyOf<'"', '\\'>>;

#if FLYX_BYTE_SCAN_SSE2
// Bit i set where p[i] is of the kind, of sixteen bytes.
template <class Kind>
unsigned kind_mask(const char* p) noexcept {
  return unsigned(_mm_movemask_epi8(Kind::at(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))));
}
#endif

// The first byte of the kind in p[i, n); n where there is none.
template <class Kind>
size_t find_byte(const char* p, size_t i, size_t n) noexcept {
#if FLYX_BYTE_SCAN_SSE2
  for (; i + 16 <= n; i += 16)
    if (const unsigned mask = kind_mask<Kind>(p + i)) return i + size_t(std::countr_zero(mask));
#endif
  while (i < n && !Kind::at(p[i])) ++i;
  return i;
}

// fn(i) for every byte of the kind in p[0, n), first to last.
template <class Kind, class Fn>
void each_byte(const char* p, size_t n, Fn&& fn) {
  size_t i = 0;
#if FLYX_BYTE_SCAN_SSE2
  for (; i + 16 <= n; i += 16)
    for (unsigned mask = kind_mask<Kind>(p + i); mask; mask &= mask - 1) fn(i + size_t(std::countr_zero(mask)));
#endif
  for (; i < n; ++i)
    if (Kind::at(p[i])) fn(i);
}

#undef FLYX_BYTE_SCAN_SSE2

}  // namespace flyx::interfaces
