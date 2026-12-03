// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The round's raw gate and up projections (cpu_gate_up.h). The scalar implementation decodes one weight row at a
// time. SIMD decodes eight dp4a groups together and reuses the resulting block for a tile of input rows.
#include "backends/cuda/runtime/offload/cpu_gate_up.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "ops/dtype/ggml.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_GU_INLINE __forceinline
#define FLYX_GU_AVX2 __declspec(noinline)
#define FLYX_GU_VNNI __declspec(noinline)
#define FLYX_GU_AVX2_HELPER
#define FLYX_GU_VNNI_HELPER
#define FLYX_GU_XSAVE __declspec(noinline)
#else
#define FLYX_GU_INLINE __attribute__((always_inline)) inline
#define FLYX_GU_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_GU_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")))
#define FLYX_GU_AVX2_HELPER __attribute__((target("avx2,fma")))
#define FLYX_GU_VNNI_HELPER __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")))
#define FLYX_GU_XSAVE __attribute__((target("xsave")))
#endif
#define FLYX_GU_X86 1
#endif

namespace flyx::cuda {
namespace {

using namespace ops::ggml;

constexpr int kBlock = 256, kGroups = kBlock / 32, kLanes = 32;
constexpr int kMaxK = kCpuGateUpMaxK, kMaxUnits = kMaxK / 32;

// Bit j of a sign byte as byte j of a word: 0xFF where weight j is negative.
const std::array<uint64_t, 256>& sign_bytes() {
  static const auto table = [] {
    std::array<uint64_t, 256> t{};
    for (int b = 0; b < 256; ++b)
      for (int j = 0; j < 8; ++j)
        if ((b >> j) & 1) t[size_t(b)] |= uint64_t(0xFF) << (8 * j);
    return t;
  }();
  return table;
}

// IQ1_S rows of -1, 0, 1 as the GPU's codes 8 w + shift (shift +1, or -1 where the group's top bit is set).
const std::array<std::array<uint64_t, NGRID_IQ1S>, 2>& iq1_codes() {
  static const auto table = [] {
    std::array<std::array<uint64_t, NGRID_IQ1S>, 2> t{};
    for (int down = 0; down < 2; ++down)
      for (int r = 0; r < NGRID_IQ1S; ++r)
        for (int j = 0; j < 8; ++j) {
          const int w = int(int8_t((iq1s_grid[r] >> (8 * j)) & 0xFF));
          t[size_t(down)][size_t(r)] |= uint64_t(uint8_t(int8_t(8 * w + (down ? -1 : 1)))) << (8 * j);
        }
    return t;
  }();
  return table;
}

const std::array<float, 65536>& half_floats() {
  static const auto table = [] {
    std::array<float, 65536> t{};
    for (size_t i = 0; i < t.size(); ++i) t[i] = float(half(uint16_t(i)));
    return t;
  }();
  return table;
}

uint32_t load32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
uint32_t load16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
// Eight magnitudes with their signs applied: byte j negated where byte j of `negative` is 0xFF.
void put_signed(int8_t* out, uint64_t magnitudes, uint64_t negative) {
  for (int j = 0; j < 8; ++j) {
    const int m = int((magnitudes >> (8 * j)) & 0xFF);
    out[j] = int8_t(((negative >> (8 * j)) & 1) ? -m : m);
  }
}

bool sixteen(int dtype) { return dtype == FLYX_DT_GGML_IQ2_XS || dtype == FLYX_DT_GGML_IQ2_S; }

// One weight row: its K codes and its groups' factors (f1 for the second 16 weights where sub-groups are 16).
void decode_row(int dtype, const uint8_t* row, const uint16_t* scales, int K, int8_t* codes, float* f0, float* f1) {
  const auto& signs = sign_bytes();
  const auto& halves = half_floats();
  const int stride = cpu_gate_up_stride(dtype), blocks = K / kBlock;
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* p = row + size_t(b) * stride;
    const float d = halves[scales[b]];
    for (int G = 0; G < kGroups; ++G) {
      const int u = b * kGroups + G;
      int8_t* c = codes + size_t(u) * 32;
      switch (dtype) {
        case FLYX_DT_GGML_IQ2_XXS: {
          const uint32_t rows = load32(p + 8 * G), aux = load32(p + 8 * G + 4);
          for (int j = 0; j < 4; ++j)
            put_signed(c + 8 * j, iq2xxs_grid[(rows >> (8 * j)) & 255u], signs[ksigns_iq2xs[(aux >> (7 * j)) & 127u]]);
          f0[u] = 0.125f * d * float(2 * (aux >> 28) + 1);
          f1[u] = 0.f;
          break;
        }
        case FLYX_DT_GGML_IQ2_XS: {
          const uint32_t code[2] = {load32(p + 8 * G), load32(p + 8 * G + 4)};
          const uint32_t s = p[64 + G];
          for (int j = 0; j < 4; ++j) {
            const uint32_t v = (code[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
            put_signed(c + 8 * j, iq2xs_grid[v & 511u], signs[ksigns_iq2xs[v >> 9]]);
          }
          f0[u] = 0.125f * d * float(2 * (s & 15u) + 1);
          f1[u] = 0.125f * d * float(2 * ((s >> 4) & 15u) + 1);
          break;
        }
        case FLYX_DT_GGML_IQ2_S: {
          const uint32_t rows = load32(p + 4 * G), sg = load32(p + 32 + 4 * G), more = p[64 + G], s = p[72 + G];
          for (int j = 0; j < 4; ++j) {
            const uint32_t row_index = ((rows >> (8 * j)) & 255u) | ((more >> (2 * j)) & 3u) << 8;
            put_signed(c + 8 * j, iq2s_grid[row_index], signs[(sg >> (8 * j)) & 255u]);
          }
          f0[u] = 0.125f * d * float(2 * (s & 15u) + 1);
          f1[u] = 0.125f * d * float(2 * ((s >> 4) & 15u) + 1);
          break;
        }
        case FLYX_DT_GGML_IQ3_XXS: {
          const uint32_t rows[2] = {load32(p + 8 * G), load32(p + 8 * G + 4)}, aux = load32(p + 64 + 4 * G);
          for (int j = 0; j < 4; ++j) {
            const uint32_t r = rows[j >> 1] >> (16 * (j & 1));
            const uint64_t magnitudes = uint64_t(iq3xxs_grid[r & 255u]) | uint64_t(iq3xxs_grid[(r >> 8) & 255u]) << 32;
            put_signed(c + 8 * j, magnitudes, signs[ksigns_iq2xs[(aux >> (7 * j)) & 127u]]);
          }
          f0[u] = 0.25f * d * float(2 * (aux >> 28) + 1);
          f1[u] = 0.f;
          break;
        }
        case FLYX_DT_GGML_IQ1_S: {
          const uint32_t rows = load32(p + 4 * G), more = load16(p + 32 + 2 * G);
          const auto& table = iq1_codes()[more >> 15];
          for (int j = 0; j < 4; ++j) {
            const uint64_t v = table[((rows >> (8 * j)) & 255u) | ((more >> (3 * j)) & 7u) << 8];
            std::memcpy(c + 8 * j, &v, 8);
          }
          f0[u] = 0.125f * d * float(2 * ((more >> 12) & 7u) + 1);
          f1[u] = 0.f;
          break;
        }
        default:
          throw std::logic_error("cpu_gate_up: block type " + std::to_string(dtype));
      }
    }
  }
}

// The warp's sum of its 32 lanes: xor 1, 2, 4, 8, 16, each lane adding its partner's value to its own.
float tree(float* v) {
  for (int o = 1; o < kLanes; o <<= 1) {
    float t[kLanes];
    for (int s = 0; s < kLanes; ++s) t[s] = v[s] + v[s ^ o];
    std::copy(t, t + kLanes, v);
  }
  return v[0];
}

// Scalar: integer products and the lanes' fused multiply-adds as written.
void rows_scalar(const CpuGateUpJob& job, const int8_t* codes, const float* f0, const float* f1, int units,
                 int column) {
  const bool sub16 = sixteen(job.dtype);
  for (int r = 0; r < job.rows; ++r) {
    const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
    const int8_t* x = job.x + xr * job.K;
    const float* dx = job.dx + xr * units;
    float acc[kLanes] = {};
    for (int u = 0; u < units; ++u) {
      int s0 = 0, s1 = 0;
      for (int i = 0; i < 16; ++i) s0 += int(codes[32 * u + i]) * int(x[32 * u + i]);
      for (int i = 16; i < 32; ++i) s1 += int(codes[32 * u + i]) * int(x[32 * u + i]);
      float& a = acc[u % kLanes];
      if (sub16) {
        a = std::fmaf(float(s0), dx[u] * f0[u], a);
        a = std::fmaf(float(s1), dx[u] * f1[u], a);
      } else {
        a = std::fmaf(float(s0 + s1), dx[u] * f0[u], a);
      }
    }
    job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + column] = tree(acc) * job.gain;
  }
}

#ifdef FLYX_GU_X86
// Transpose four 8-byte words of each activation group across the eight groups in a block.
// A codebook lookup then fills eight independent warp lanes, and all rows reuse it.
// Bias the signed weight by 64 so both dot instructions take an unsigned first operand.
// Even IQ3_XXS (largest magnitude 62) fits: maddubs' two-product int16 sums cannot saturate.
struct alignas(64) InputBlock {
  uint64_t words[4][8];
  int correction[2][8];
};

void pack_input(InputBlock& block, const int8_t* x, bool sub16) {
  for (int g = 0; g < 8; ++g) {
    for (int half = 0; half < 2; ++half) {
      const int8_t* v = x + 32 * g + 16 * half;
      int sum = 0;
      for (int i = 0; i < 16; ++i) sum += v[i];
      block.correction[half][g] = 64 * sum;
      for (int j = 0; j < 2; ++j) std::memcpy(&block.words[2 * half + j][g], v + 8 * j, 8);
    }
    if (!sub16) block.correction[0][g] += block.correction[1][g];
  }
}

struct alignas(64) WeightBlock {
  uint64_t words[4][8];
  __m256 f0, f1;
};

FLYX_GU_AVX2_HELPER inline __m256i bytes8(const uint8_t* p) {
  return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}
FLYX_GU_AVX2_HELPER inline __m256i load8(const uint8_t* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
FLYX_GU_AVX2_HELPER inline __m256i field(__m256i v, int shift, unsigned mask) {
  return _mm256_and_si256(_mm256_srli_epi32(v, shift), _mm256_set1_epi32(mask));
}

// Lo and hi are the two consecutive words belonging to each group in the interleaved formats.
FLYX_GU_AVX2_HELPER inline void deinterleave(const uint8_t* p, __m256i& lo, __m256i& hi) {
  __m256i a = load8(p), b = load8(p + 32);
  __m256i i = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  a = _mm256_permutevar8x32_epi32(a, i);
  b = _mm256_permutevar8x32_epi32(b, i);
  lo = _mm256_permute2x128_si256(a, b, 0x20);
  hi = _mm256_permute2x128_si256(a, b, 0x31);
}

template <int Type>
FLYX_GU_AVX2_HELPER inline void lookup4(uint64_t* out, __m128i index, __m128i second, __m128i sign,
                                        const uint64_t* grid) {
  __m256i w;
  if constexpr (Type == FLYX_DT_GGML_IQ3_XXS) {
    const auto a = _mm_i32gather_epi32(reinterpret_cast<const int*>(iq3xxs_grid), index, 4);
    const auto b = _mm_i32gather_epi32(reinterpret_cast<const int*>(iq3xxs_grid), second, 4);
    w = _mm256_set_m128i(_mm_unpackhi_epi32(a, b), _mm_unpacklo_epi32(a, b));
  } else {
    w = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(grid), index, 8);
  }
  if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
    const auto down = _mm256_cvtepi32_epi64(sign);
    w = _mm256_sub_epi8(w, _mm256_and_si256(down, _mm256_set1_epi8(2)));
  } else {
    const uint64_t* table = Type == FLYX_DT_GGML_IQ2_S ? sign_bytes().data() : ksigns64;
    const auto s = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(table), sign, 8);
    w = _mm256_sub_epi8(_mm256_xor_si256(w, s), s);
  }
  _mm256_store_si256(reinterpret_cast<__m256i*>(out), _mm256_add_epi8(w, _mm256_set1_epi8(64)));
}

template <int Type>
FLYX_GU_VNNI_HELPER inline void lookup8(uint64_t* out, __m256i index, __m256i second, __m256i sign,
                                        const uint64_t* grid) {
  __m512i w;
  if constexpr (Type == FLYX_DT_GGML_IQ3_XXS) {
    const auto i = _mm512_or_si512(_mm512_cvtepu32_epi64(index), _mm512_slli_epi64(_mm512_cvtepu32_epi64(second), 32));
    w = _mm512_i32gather_epi32(i, iq3xxs_grid, 4);
  } else {
    w = _mm512_i32gather_epi64(index, grid, 8);
  }
  uint64_t bits = uint64_t(_mm_cvtsi128_si64(_mm256_cvtepi32_epi8(sign)));
  if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
    w = _mm512_mask_sub_epi8(w, bits, w, _mm512_set1_epi8(2));
  } else {
    if constexpr (Type != FLYX_DT_GGML_IQ2_S) {
      // ksigns appends the parity of the low seven bits as the high bit of each byte.
      uint64_t parity = bits ^ (bits << 4);
      parity ^= parity << 2;
      parity ^= parity << 1;
      bits |= parity & 0x8080808080808080ull;
    }
    w = _mm512_mask_sub_epi8(w, bits, _mm512_setzero_si512(), w);
  }
  _mm512_store_si512(out, _mm512_add_epi8(w, _mm512_set1_epi8(64)));
}

template <int Type, bool Vnni>
FLYX_GU_AVX2_HELPER FLYX_GU_INLINE void unpack(const uint8_t* p, float d, WeightBlock& w) {
  __m256i lo{}, hi{}, extra{}, signs{}, scale;
  const uint64_t* grid = nullptr;
  if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
    lo = load8(p);
    extra = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)));
    scale = field(extra, 12, 7);
    // The two IQ1 codebooks differ by 2 in every byte. Keep only the +1 table in the SIMD working set.
    grid = iq1_codes()[0].data();
  } else if constexpr (Type == FLYX_DT_GGML_IQ2_S) {
    lo = load8(p);
    extra = bytes8(p + 64);
    signs = load8(p + 32);
    scale = bytes8(p + 72);
    grid = iq2s_grid;
  } else {
    deinterleave(p, lo, hi);
    if constexpr (Type == FLYX_DT_GGML_IQ2_XS) {
      scale = bytes8(p + 64);
      grid = iq2xs_grid;
    } else {
      signs = Type == FLYX_DT_GGML_IQ2_XXS ? hi : load8(p + 64);
      scale = field(signs, 28, 15);
      grid = iq2xxs_grid;
    }
  }
  const auto base = _mm256_set1_ps(d * (Type == FLYX_DT_GGML_IQ3_XXS ? 0.25f : 0.125f));
  const auto one = _mm256_set1_epi32(1);
  if constexpr (Type == FLYX_DT_GGML_IQ2_XS || Type == FLYX_DT_GGML_IQ2_S) {
    auto high = _mm256_or_si256(_mm256_slli_epi32(field(scale, 4, 15), 1), one);
    w.f1 = _mm256_mul_ps(base, _mm256_cvtepi32_ps(high));
    scale = field(scale, 0, 15);
  }
  w.f0 = _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(scale, 1), one)));
  for (int j = 0; j < 4; ++j) {
    __m256i i, second{}, sign{};
    if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
      i = _mm256_or_si256(field(lo, 8 * j, 255), _mm256_slli_epi32(field(extra, 3 * j, 7), 8));
      sign = _mm256_sub_epi32(_mm256_setzero_si256(), field(extra, 15, 1));
    } else if constexpr (Type == FLYX_DT_GGML_IQ2_S) {
      i = _mm256_or_si256(field(lo, 8 * j, 255), _mm256_slli_epi32(field(extra, 2 * j, 3), 8));
      sign = field(signs, 8 * j, 255);
    } else if constexpr (Type == FLYX_DT_GGML_IQ2_XXS) {
      i = field(lo, 8 * j, 255);
      sign = field(signs, 7 * j, 127);
    } else {
      const auto pair = j < 2 ? lo : hi;
      const int shift = 16 * (j % 2);
      if constexpr (Type == FLYX_DT_GGML_IQ2_XS) {
        i = field(pair, shift, 511);
        sign = field(pair, shift + 9, 127);
      } else {
        i = field(pair, shift, 255);
        second = field(pair, shift + 8, 255);
        sign = field(signs, 7 * j, 127);
      }
    }
    if constexpr (Vnni) lookup8<Type>(w.words[j], i, second, sign, grid);
    else {
      lookup4<Type>(w.words[j], _mm256_castsi256_si128(i), _mm256_castsi256_si128(second),
                    _mm256_castsi256_si128(sign), grid);
      lookup4<Type>(w.words[j] + 4, _mm256_extracti128_si256(i, 1), _mm256_extracti128_si256(second, 1),
                    _mm256_extracti128_si256(sign, 1), grid);
    }
  }
}

template <int Words>
FLYX_GU_VNNI_HELPER inline __m256i dot_vnni(const WeightBlock& w, const InputBlock& x, int h) {
  __m512i s = _mm512_setzero_si512();
  for (int j = 2 * h; j < 2 * h + Words; ++j)
    s = _mm512_dpbusd_epi32(s, _mm512_load_si512(w.words[j]), _mm512_load_si512(x.words[j]));
  return _mm256_sub_epi32(_mm512_cvtepi64_epi32(_mm512_add_epi32(s, _mm512_srli_epi64(s, 32))),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(x.correction[h])));
}

template <int Words>
FLYX_GU_AVX2_HELPER inline __m256i dot_avx2(const WeightBlock& w, const InputBlock& x, int h) {
  __m256i part[2];
  for (int q = 0; q < 2; ++q) {
    __m256i s = _mm256_setzero_si256();
    for (int j = 2 * h; j < 2 * h + Words; ++j) {
      const auto a = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.words[j] + 4 * q));
      const auto b = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.words[j] + 4 * q));
      s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)));
    }
    part[q] = s;
  }
  const auto sums = _mm256_permute4x64_epi64(_mm256_hadd_epi32(part[0], part[1]), 0xd8);
  return _mm256_sub_epi32(sums, _mm256_load_si256(reinterpret_cast<const __m256i*>(x.correction[h])));
}

using Accumulators = __m256[4];
constexpr int kTileRows = 8;
struct RowTile {
  const InputBlock* inputs;
  int rows;
  const float* dx[kTileRows];
  float* out[kTileRows];
};
using Compute = void (*)(const CpuGateUpJob&, const RowTile&, int, int, int);

template <int Type, bool Vnni>
FLYX_GU_AVX2_HELPER FLYX_GU_INLINE void compute_block(const uint8_t* p, float scale, const InputBlock* inputs,
                                                      const float* const* dx, int b, int rows, Accumulators* acc) {
  WeightBlock weights;
  unpack<Type, Vnni>(p, scale, weights);
  for (int r = 0; r < rows; ++r) {
    const auto& x = inputs[r];
    constexpr bool split = Type == FLYX_DT_GGML_IQ2_S || Type == FLYX_DT_GGML_IQ2_XS;
    constexpr int words = split ? 2 : 4;
    const auto lo = Vnni ? dot_vnni<words>(weights, x, 0) : dot_avx2<words>(weights, x, 0);
    __m256& a = acc[r][b % 4];
    const __m256 d = _mm256_loadu_ps(dx[r] + 8 * b);
    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), _mm256_mul_ps(d, weights.f0), a);
    if constexpr (split) {
      const auto hi = Vnni ? dot_vnni<2>(weights, x, 1) : dot_avx2<2>(weights, x, 1);
      a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_mul_ps(d, weights.f1), a);
    }
  }
}

FLYX_GU_AVX2_HELPER inline float warp_sum(const __m256* acc) {
  __m128 partial[4];
  for (int q = 0; q < 4; ++q) {
    auto v = _mm256_hadd_ps(acc[q], acc[q]);
    v = _mm256_hadd_ps(v, v);
    partial[q] = _mm_add_ss(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  }
  return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(partial[0], partial[1]), _mm_add_ss(partial[2], partial[3])));
}

template <int Type, bool Vnni>
FLYX_GU_AVX2_HELPER FLYX_GU_INLINE void columns(const CpuGateUpJob& job, const RowTile& tile, int first, int last,
                                                int stride) {
  const int blocks = job.K / kBlock;
  const auto& halves = half_floats();
  for (int n = first; n < last; ++n) {
    Accumulators acc[kTileRows];
    for (int r = 0; r < tile.rows; ++r)
      for (auto& a : acc[r]) a = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
      const size_t index = size_t(n) * blocks + b;
      compute_block<Type, Vnni>(job.payload + index * stride, halves[static_cast<const uint16_t*>(job.scales)[index]],
                                tile.inputs + b * tile.rows, tile.dx, b, tile.rows, acc);
    }
    for (int r = 0; r < tile.rows; ++r) tile.out[r][n] = warp_sum(acc[r]) * job.gain;
  }
}

template <int Type>
FLYX_GU_VNNI void compute_vnni(const CpuGateUpJob& job, const RowTile& tile, int first, int last, int stride) {
  columns<Type, true>(job, tile, first, last, stride);
}

template <int Type>
FLYX_GU_AVX2 void compute_avx2(const CpuGateUpJob& job, const RowTile& tile, int first, int last, int stride) {
  columns<Type, false>(job, tile, first, last, stride);
}

template <int Type>
Compute choose(CpuIsa isa) {
  return isa == CpuIsa::avx512 ? compute_vnni<Type> : compute_avx2<Type>;
}

Compute compute_for(int dtype, CpuIsa isa) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return choose<FLYX_DT_GGML_IQ1_S>(isa);
    case FLYX_DT_GGML_IQ2_XXS: return choose<FLYX_DT_GGML_IQ2_XXS>(isa);
    case FLYX_DT_GGML_IQ2_XS: return choose<FLYX_DT_GGML_IQ2_XS>(isa);
    case FLYX_DT_GGML_IQ2_S: return choose<FLYX_DT_GGML_IQ2_S>(isa);
    case FLYX_DT_GGML_IQ3_XXS: return choose<FLYX_DT_GGML_IQ3_XXS>(isa);
    default: return nullptr;
  }
}

void rows_simd(const CpuGateUpJob& job, int first, int last, int stride, CpuIsa isa) {
  // Bound the worker's scratch to 40 KiB even for K=32768.
  constexpr int capacity = kMaxK / kBlock;
  InputBlock inputs[capacity];
  const int blocks = job.K / kBlock;
  const int rows_per_tile = std::min(kTileRows, capacity / blocks);
  const auto compute = compute_for(job.dtype, isa);
  const bool sub16 = sixteen(job.dtype);
  for (int start = 0; start < job.rows; start += rows_per_tile) {
    RowTile tile{inputs, std::min(job.rows - start, rows_per_tile), {}, {}};
    for (int r = 0; r < tile.rows; ++r) {
      const int src = job.x_rows ? job.x_rows[start + r] : start + r;
      const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
      tile.dx[r] = job.dx + size_t(src) * blocks * kGroups;
      tile.out[r] = job.out + size_t(dst) * job.ld_out;
      for (int b = 0; b < blocks; ++b)
        pack_input(inputs[b * tile.rows + r], job.x + size_t(src) * job.K + b * kBlock, sub16);
    }
    compute(job, tile, first, last, stride);
  }
}

#ifdef _MSC_VER
FLYX_GU_XSAVE uint64_t enabled_xstate() { return _xgetbv(0); }
#endif
bool x86_avx2() {
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  constexpr int flags = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
  if ((r[2] & flags) != flags || (enabled_xstate() & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (r[1] & (1 << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
bool x86_vnni() {
#if defined(_MSC_VER)
  if (!x86_avx2() || (enabled_xstate() & 0xe6) != 0xe6) return false;
  int r[4];
  __cpuidex(r, 7, 0);
  constexpr unsigned ebx = (1u << 16) | (1u << 30) | (1u << 31);  // AVX-512 F, BW, VL
  return (unsigned(r[1]) & ebx) == ebx && (r[2] & (1 << 11));      // VNNI
#else
  return x86_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#endif
}
#endif


// ---- NVFP4 (the rounds' k_moe_nvfp4_vec) and Q8_0 (moe_dp4a_tile) -------------------------------------------------
// e2m1 codes as fp4x8_to_bf16 decodes them: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign (code 8 is -0).
const std::array<float, 16>& fp4_values() {
  static const auto table = [] {
    constexpr float magnitude[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    std::array<float, 16> t{};
    for (int c = 0; c < 16; ++c) t[size_t(c)] = c & 8 ? -magnitude[c & 7] : magnitude[c & 7];
    return t;
  }();
  return table;
}

// e4m3 scales as e4m3_bf16x2 decodes them: a normal byte's exponent and mantissa as bfloat16's (0x7F and 0xFF read
// as 480, not NaN), a subnormal one m 2^-9, then the sign bit.
const std::array<float, 256>& e4m3_values() {
  static const auto table = [] {
    std::array<float, 256> t{};
    for (uint32_t b = 0; b < 256; ++b) {
      uint32_t h;
      if (b & 0x78u) {
        h = ((b & 0x7Fu) << 4) + (120u << 7);
      } else {
        const float v = float(b & 7u) * 0.001953125f;  // exact, and exact in bfloat16
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        h = bits >> 16;
      }
      h |= (b & 0x80u) << 8;
      const uint32_t bits = h << 16;
      std::memcpy(&t[b], &bits, 4);
    }
    return t;
  }();
  return table;
}

uint64_t load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

// One input row's 32 lanes of an NVFP4 weight row: lane l the groups l, l + 32, ..., each group's chain in value
// order (value v of a group is nibble v of its 8 bytes, little-endian), then its scale.
void nvfp4_scalar(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, groups = K / 16;
  const auto& fp4 = fp4_values();
  const auto& e4m3 = e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  for (int n = c0; n < c1; ++n) {
    const uint8_t* q = job.payload + size_t(n) * (K / 2);
    const uint8_t* sc = S + size_t(n) * groups;
    for (int r = 0; r < job.rows; ++r) {
      const float* x = job.xf + size_t(job.x_rows ? job.x_rows[r] : r) * K;
      float acc[kLanes] = {};
      for (int g = 0; g < groups; ++g) {
        const uint64_t w = load64(q + 8 * size_t(g));
        float sum = 0.f;
        for (int v = 0; v < 16; ++v) sum = std::fmaf(fp4[(w >> (4 * v)) & 15u], x[16 * g + v], sum);
        acc[g % kLanes] = std::fmaf(sum, e4m3[sc[g]], acc[g % kLanes]);
      }
      job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + n] = tree(acc) * job.gain;
    }
  }
}

// Q8_0: a 32-weight block a group, its exact integer product, fmaf(float(dot), dx * d, acc) into lane u % 32.
void q8_0_scalar(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, units = K / 32;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  for (int n = c0; n < c1; ++n) {
    const auto* w = reinterpret_cast<const int8_t*>(job.payload) + size_t(n) * K;
    const uint16_t* d = D + size_t(n) * units;
    for (int r = 0; r < job.rows; ++r) {
      const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
      const int8_t* x = job.x + xr * K;
      const float* dx = job.dx + xr * units;
      float acc[kLanes] = {};
      for (int u = 0; u < units; ++u) {
        int dot = 0;
        for (int i = 0; i < 32; ++i) dot += int(w[32 * u + i]) * int(x[32 * u + i]);
        acc[u % kLanes] = std::fmaf(float(dot), dx[u] * halves[d[u]], acc[u % kLanes]);
      }
      job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + n] = tree(acc) * job.gain;
    }
  }
}

// NVFP4 planes on 8-bit inputs (the q8 rounds' dp4a tile): a 32-value group's 16 code bytes (byte j: values 2 j and
// 2 j + 1, low nibble first) as doubled e2m1 integers, each 16-value half's exact integer product, then
// fmaf(float(sum), dx * (e4m3 / 2), acc) into lane u % 32, the low half before the high.
const std::array<int8_t, 16>& fp4_doubled() {
  static const std::array<int8_t, 16> table = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  return table;
}

void nvfp4_q8_scalar(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, units = K / 32;
  const auto& codes = fp4_doubled();
  const auto& e4m3 = e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  for (int n = c0; n < c1; ++n) {
    const uint8_t* q = job.payload + size_t(n) * (K / 2);
    const uint8_t* sc = S + size_t(n) * (K / 16);
    for (int r = 0; r < job.rows; ++r) {
      const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
      const int8_t* x = job.x + xr * K;
      const float* dx = job.dx + xr * units;
      float acc[kLanes] = {};
      for (int u = 0; u < units; ++u) {
        int sum[2] = {0, 0};
        for (int i = 0; i < 32; ++i) {
          const uint8_t byte = q[16 * size_t(u) + size_t(i / 2)];
          sum[i / 16] += int(codes[(i & 1) ? byte >> 4 : byte & 15u]) * int(x[32 * u + i]);
        }
        float& a = acc[u % kLanes];
        for (int h = 0; h < 2; ++h) a = std::fmaf(float(sum[h]), dx[u] * (0.5f * e4m3[sc[2 * u + h]]), a);
      }
      job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + n] = tree(acc) * job.gain;
    }
  }
}

#ifdef FLYX_GU_X86
// A worker's scratch for transposed or widened inputs (K up to kMaxK: 128 KiB a row), its own across jobs.
float* scratch_floats(size_t n) {
  thread_local std::vector<float> buffer;
  if (buffer.size() < n) buffer.resize(n);
  return buffer.data();
}

// NVFP4 on AVX2: 8 groups a span (h), lane set h % 4 of the warp's 32; inputs transposed to [span][value][8 lanes].
constexpr int kFp4Rows = 4;
void nvfp4_transpose8(const float* x, int groups, float* xt) {
  const int spans = (groups + 7) / 8;
  for (int h = 0; h < spans; ++h)
    for (int v = 0; v < 16; ++v)
      for (int j = 0; j < 8; ++j) {
        const int g = 8 * h + j;
        xt[(size_t(h) * 16 + v) * 8 + j] = g < groups ? x[16 * size_t(g) + v] : 0.f;
      }
}

template <int CT, int RT>
FLYX_GU_AVX2 void nvfp4_avx2_tile(const CpuGateUpJob& job, int n0, const float* const* xt, float* const* out) {
  const int K = job.K, groups = K / 16, spans = (groups + 7) / 8;
  const auto& e4m3 = e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  const __m256 magnitudes = _mm256_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f);
  __m256 acc[CT][RT][4];
  for (int c = 0; c < CT; ++c)
    for (int r = 0; r < RT; ++r)
      for (auto& a : acc[c][r]) a = _mm256_setzero_ps();
  for (int h = 0; h < spans; ++h) {
    const int valid = std::min(8, groups - 8 * h);
    __m256i lo[CT], hi[CT];
    __m256 scale[CT];
    for (int c = 0; c < CT; ++c) {
      const uint8_t* q = job.payload + size_t(n0 + c) * (K / 2) + 64 * size_t(h);
      const uint8_t* sc = S + size_t(n0 + c) * groups + 8 * size_t(h);
      alignas(32) uint8_t codes[64] = {};
      alignas(32) float scales[8] = {};
      std::memcpy(codes, q, 8 * size_t(valid));
      for (int j = 0; j < valid; ++j) scales[j] = e4m3[sc[j]];
      deinterleave(codes, lo[c], hi[c]);
      scale[c] = _mm256_load_ps(scales);
    }
    __m256 sum[CT][RT];
    for (int c = 0; c < CT; ++c)
      for (int r = 0; r < RT; ++r) sum[c][r] = _mm256_setzero_ps();
    for (int v = 0; v < 16; ++v) {
      for (int c = 0; c < CT; ++c) {
        const __m256i word = _mm256_srl_epi32(v < 8 ? lo[c] : hi[c], _mm_cvtsi32_si128(4 * (v & 7)));
        const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_srli_epi32(word, 3), 31));
        const __m256 w = _mm256_xor_ps(_mm256_permutevar8x32_ps(magnitudes, word), sign);
        for (int r = 0; r < RT; ++r)
          sum[c][r] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xt[r] + (size_t(h) * 16 + v) * 8), sum[c][r]);
      }
    }
    const __m256 keep = _mm256_castsi256_ps(
        _mm256_cmpgt_epi32(_mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
    for (int c = 0; c < CT; ++c)
      for (int r = 0; r < RT; ++r) {
        __m256& a = acc[c][r][h % 4];
        a = _mm256_blendv_ps(a, _mm256_fmadd_ps(sum[c][r], scale[c], a), keep);
      }
  }
  for (int c = 0; c < CT; ++c)
    for (int r = 0; r < RT; ++r)
      out[r][n0 + c] = warp_sum(acc[c][r]) * job.gain;
}

// NVFP4 on AVX-512: 16 groups a span (h), lanes 0..15 for even spans and 16..31 for odd ones; inputs transposed to
// [span][value][16 lanes].
void nvfp4_transpose16(const float* x, int groups, float* xt) {
  const int spans = (groups + 15) / 16;
  for (int h = 0; h < spans; ++h)
    for (int v = 0; v < 16; ++v)
      for (int j = 0; j < 16; ++j) {
        const int g = 16 * h + j;
        xt[(size_t(h) * 16 + v) * 16 + j] = g < groups ? x[16 * size_t(g) + v] : 0.f;
      }
}

// Lanes 8..15 of a 16-lane vector (an intrinsic GCC inlines only under the caller's own target, not in a lambda).
FLYX_GU_VNNI_HELPER inline __m256 upper8(__m512 v) {
  return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
}

template <int CT, int RT>
FLYX_GU_VNNI void nvfp4_avx512_tile(const CpuGateUpJob& job, int n0, const float* const* xt, float* const* out) {
  const int K = job.K, groups = K / 16, spans = (groups + 15) / 16;
  const auto& e4m3 = e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  const __m512 values = _mm512_loadu_ps(fp4_values().data());
  const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
  __m512 acc[CT][RT][2];
  for (int c = 0; c < CT; ++c)
    for (int r = 0; r < RT; ++r) acc[c][r][0] = acc[c][r][1] = _mm512_setzero_ps();
  for (int h = 0; h < spans; ++h) {
    const int valid = std::min(16, groups - 16 * h);
    const __mmask16 keep = __mmask16(valid == 16 ? 0xFFFFu : (1u << valid) - 1u);
    __m512i lo[CT], hi[CT];
    __m512 scale[CT];
    for (int c = 0; c < CT; ++c) {
      const uint8_t* q = job.payload + size_t(n0 + c) * (K / 2) + 128 * size_t(h);
      const uint8_t* sc = S + size_t(n0 + c) * groups + 16 * size_t(h);
      const __m512i a = _mm512_maskz_loadu_epi64(__mmask8(keep & 0xFF), q);
      const __m512i b = _mm512_maskz_loadu_epi64(__mmask8(keep >> 8), q + 64);
      lo[c] = _mm512_permutex2var_epi32(a, even, b);
      hi[c] = _mm512_permutex2var_epi32(a, odd, b);
      const __m512i codes = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(keep, sc));
      scale[c] = _mm512_i32gather_ps(codes, e4m3.data(), 4);
    }
    __m512 sum[CT][RT];
    for (int c = 0; c < CT; ++c)
      for (int r = 0; r < RT; ++r) sum[c][r] = _mm512_setzero_ps();
    for (int v = 0; v < 16; ++v) {
      for (int c = 0; c < CT; ++c) {
        const __m512i word = _mm512_srl_epi32(v < 8 ? lo[c] : hi[c], _mm_cvtsi32_si128(4 * (v & 7)));
        const __m512 w = _mm512_permutexvar_ps(word, values);
        for (int r = 0; r < RT; ++r)
          sum[c][r] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xt[r] + (size_t(h) * 16 + v) * 16), sum[c][r]);
      }
    }
    for (int c = 0; c < CT; ++c)
      for (int r = 0; r < RT; ++r) {
        __m512& a = acc[c][r][h & 1];
        a = _mm512_mask3_fmadd_ps(sum[c][r], scale[c], a, keep);
      }
  }
  for (int c = 0; c < CT; ++c)
    for (int r = 0; r < RT; ++r) {
      const __m256 parts[4] = {_mm512_castps512_ps256(acc[c][r][0]), upper8(acc[c][r][0]),
                               _mm512_castps512_ps256(acc[c][r][1]), upper8(acc[c][r][1])};
      out[r][n0 + c] = warp_sum(parts) * job.gain;
    }
}

// Columns [c0, c1) for a tile of up to kFp4Rows rows, its row count a template's (every loop over the tile's rows and
// columns unrolls, and their sums stay in registers): four columns at once for one row, two for two, else one, so a
// span's chains are independent enough to hide the fused multiply-adds' latency.
template <bool Wide, int CT, int RT>
void nvfp4_tile(const CpuGateUpJob& job, int n, const float* const* xt, float* const* out) {
  if constexpr (Wide) nvfp4_avx512_tile<CT, RT>(job, n, xt, out);
  else nvfp4_avx2_tile<CT, RT>(job, n, xt, out);
}

template <bool Wide, int RT>
void nvfp4_rows_of(const CpuGateUpJob& job, int c0, int c1, const float* const* xt, float* const* out) {
  constexpr int CT = RT == 1 ? 4 : RT == 2 ? 2 : 1;
  int n = c0;
  for (; n + CT <= c1; n += CT) nvfp4_tile<Wide, CT, RT>(job, n, xt, out);
  for (; n < c1; ++n) nvfp4_tile<Wide, 1, RT>(job, n, xt, out);
}

template <bool Wide>
void nvfp4_columns(const CpuGateUpJob& job, int c0, int c1, int rows, const float* const* xt, float* const* out) {
  switch (rows) {
    case 1: return nvfp4_rows_of<Wide, 1>(job, c0, c1, xt, out);
    case 2: return nvfp4_rows_of<Wide, 2>(job, c0, c1, xt, out);
    case 3: return nvfp4_rows_of<Wide, 3>(job, c0, c1, xt, out);
    default: return nvfp4_rows_of<Wide, kFp4Rows>(job, c0, c1, xt, out);
  }
}

void nvfp4_simd(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
  const int groups = job.K / 16;
  const bool wide = isa >= CpuIsa::avx512;
  const size_t per_row = size_t((groups + 15) / 16) * 16 * 16;  // floats: either layout fits
  float* scratch = scratch_floats(per_row * kFp4Rows);
  for (int start = 0; start < job.rows; start += kFp4Rows) {
    const int rows = std::min(kFp4Rows, job.rows - start);
    const float* xt[kFp4Rows] = {};
    float* out[kFp4Rows] = {};
    for (int r = 0; r < rows; ++r) {
      const int src = job.x_rows ? job.x_rows[start + r] : start + r;
      const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
      float* t = scratch + per_row * r;
      if (wide) nvfp4_transpose16(job.xf + size_t(src) * job.K, groups, t);
      else nvfp4_transpose8(job.xf + size_t(src) * job.K, groups, t);
      xt[r] = t;
      out[r] = job.out + size_t(dst) * job.ld_out;
    }
    if (wide) nvfp4_columns<true>(job, c0, c1, rows, xt, out);
    else nvfp4_columns<false>(job, c0, c1, rows, xt, out);
  }
}

// Doubled e2m1 codes shifted by +12 (unsigned 0..24) so vpdpbusd and AVX2 maddubs run directly on signed int8 inputs
// (-128 too) without per-row sign flips; each 16-value group subtracts 12 * sum(x) precomputed once for the column range.
const std::array<uint8_t, 16>& fp4_biased() {
  static const std::array<uint8_t, 16> table = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
  return table;
}
const std::array<float, 256>& half_e4m3_values() {
  static const auto table = [] {
    const auto& e4m3 = e4m3_values();
    std::array<float, 256> t{};
    for (size_t i = 0; i < 256; ++i) t[i] = 0.5f * e4m3[i];
    return t;
  }();
  return table;
}

FLYX_GU_AVX2_HELPER FLYX_GU_INLINE float warp_sum_sse(const __m128 acc[8]) {
  const __m256 v[4] = {_mm256_insertf128_ps(_mm256_castps128_ps256(acc[0]), acc[1], 1),
                       _mm256_insertf128_ps(_mm256_castps128_ps256(acc[2]), acc[3], 1),
                       _mm256_insertf128_ps(_mm256_castps128_ps256(acc[4]), acc[5], 1),
                       _mm256_insertf128_ps(_mm256_castps128_ps256(acc[6]), acc[7], 1)};
  return warp_sum(v);
}

// Q8_0 on AVX2: 4-unit spans, weights and inputs widened to 16 bits so the integer products stay exact for every byte
// (-128 too), reduced by unpack+add instead of hadd, then each lane's fused multiply-add.
FLYX_GU_AVX2 void q8_0_avx2_rows(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, units = K / 32, spans4 = units / 4;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  constexpr int RT = 4;
  auto* wide = reinterpret_cast<int16_t*>(scratch_floats(size_t(K) * RT / 2 + 16));
  for (int start = 0; start < job.rows; start += RT) {
    const int rows = std::min(RT, job.rows - start);
    const float* dx[RT] = {};
    float* out[RT] = {};
    for (int r = 0; r < rows; ++r) {
      const int src = job.x_rows ? job.x_rows[start + r] : start + r;
      const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
      const int8_t* x = job.x + size_t(src) * K;
      for (int i = 0; i < K; ++i) wide[size_t(r) * K + i] = x[i];
      dx[r] = job.dx + size_t(src) * units;
      out[r] = job.out + size_t(dst) * job.ld_out;
    }
    for (int n = c0; n < c1; ++n) {
      const auto* w = reinterpret_cast<const int8_t*>(job.payload) + size_t(n) * K;
      const uint16_t* d = D + size_t(n) * units;
      __m128 acc[RT][8];
      for (int r = 0; r < RT; ++r)
        for (auto& a : acc[r]) a = _mm_setzero_ps();
      for (int s = 0; s < spans4; ++s) {
        __m256i lo[4], hi[4];
        alignas(16) float scale[4];
        for (int g = 0; g < 4; ++g) {
          const int u = 4 * s + g;
          const int8_t* p = w + 32 * size_t(u);
          lo[g] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
          hi[g] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
          scale[g] = halves[d[u]];
        }
        const __m128 f = _mm_load_ps(scale);
        for (int r = 0; r < rows; ++r) {
          const int16_t* x = wide + size_t(r) * K + 128 * size_t(s);
          __m256i p[4];
          for (int g = 0; g < 4; ++g) {
            const auto* xp = reinterpret_cast<const __m256i*>(x + 32 * g);
            p[g] = _mm256_add_epi32(_mm256_madd_epi16(lo[g], _mm256_loadu_si256(xp)),
                                    _mm256_madd_epi16(hi[g], _mm256_loadu_si256(xp + 1)));
          }
          const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
          const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
          const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
          const __m128i dots = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
          __m128& lane = acc[r][s & 7];
          lane = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(_mm_loadu_ps(dx[r] + 4 * s), f), lane);
        }
      }
      for (int r = 0; r < rows; ++r) out[r][n] = warp_sum_sse(acc[r]) * job.gain;
    }
  }
}

// NVFP4 planes on 8-bit inputs on AVX2: 4-unit spans with biased codes (0..24, vpmaddubsw product <= 24*128, exact for
// every int8 including -128), subtracting precomputed 12 * sum(x) per 16-value half; reduced by unpack+add.
FLYX_GU_AVX2 void nvfp4_q8_avx2_rows(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, units = K / 32, spans4 = units / 4;
  const auto& half_e4m3 = half_e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  const __m256i table = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(fp4_biased().data())));
  const __m128i nibble = _mm_set1_epi8(0x0F);
  const __m256i ones = _mm256_set1_epi16(1);
  constexpr int RT = 4;
  float* sc_buf = scratch_floats(2 * size_t(RT) * units);
  auto* bias_lo = reinterpret_cast<int32_t*>(sc_buf);
  auto* bias_hi = reinterpret_cast<int32_t*>(sc_buf + size_t(RT) * units);
  for (int start = 0; start < job.rows; start += RT) {
    const int rows = std::min(RT, job.rows - start);
    const int8_t* x[RT] = {};
    const float* dx[RT] = {};
    float* out[RT] = {};
    for (int r = 0; r < rows; ++r) {
      const int src = job.x_rows ? job.x_rows[start + r] : start + r;
      const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
      x[r] = job.x + size_t(src) * K;
      dx[r] = job.dx + size_t(src) * units;
      out[r] = job.out + size_t(dst) * job.ld_out;
      int32_t* blo = bias_lo + size_t(r) * units;
      int32_t* bhi = bias_hi + size_t(r) * units;
      for (int u = 0; u < units; ++u) {
        const int8_t* p = x[r] + 32 * size_t(u);
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 16; ++i) s0 += int(p[i]);
        for (int i = 16; i < 32; ++i) s1 += int(p[i]);
        blo[u] = s0 * 12;
        bhi[u] = s1 * 12;
      }
    }
    for (int n = c0; n < c1; ++n) {
      const uint8_t* q = job.payload + size_t(n) * (K / 2);
      const uint8_t* sc = S + size_t(n) * (K / 16);
      __m128 acc[RT][8];
      for (int r = 0; r < RT; ++r)
        for (auto& a : acc[r]) a = _mm_setzero_ps();
      for (int s = 0; s < spans4; ++s) {
        __m256i w[4];
        alignas(16) float lo_f[4], hi_f[4];
        for (int g = 0; g < 4; ++g) {
          const int u = 4 * s + g;
          const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16 * size_t(u)));
          const __m128i lo = _mm_and_si128(bytes, nibble);
          const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble);
          const __m256i ordered = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
          w[g] = _mm256_shuffle_epi8(table, ordered);
          lo_f[g] = half_e4m3[sc[2 * u]];
          hi_f[g] = half_e4m3[sc[2 * u + 1]];
        }
        const __m128 f_lo = _mm_load_ps(lo_f), f_hi = _mm_load_ps(hi_f);
        for (int r = 0; r < rows; ++r) {
          __m256i p[4];
          const int8_t* xr = x[r] + 128 * size_t(s);
          for (int g = 0; g < 4; ++g) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + 32 * g));
            p[g] = _mm256_madd_epi16(_mm256_maddubs_epi16(w[g], xv), ones);
          }
          const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
          const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
          const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
          const __m128i lo = _mm_sub_epi32(
              _mm256_castsi256_si128(s0123),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_lo + size_t(r) * units + 4 * s)));
          const __m128i hi = _mm_sub_epi32(
              _mm256_extracti128_si256(s0123, 1),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_hi + size_t(r) * units + 4 * s)));
          const __m128 d = _mm_loadu_ps(dx[r] + 4 * s);
          __m128& lane = acc[r][s & 7];
          lane = _mm_fmadd_ps(_mm_cvtepi32_ps(lo), _mm_mul_ps(d, f_lo), lane);
          lane = _mm_fmadd_ps(_mm_cvtepi32_ps(hi), _mm_mul_ps(d, f_hi), lane);
        }
      }
      for (int r = 0; r < rows; ++r) out[r][n] = warp_sum_sse(acc[r]) * job.gain;
    }
  }
}

// tree (xor 1, 2, 4, 8, 16) on two 16-lane accumulators in [0,2,4,6, 1,3,5,7, 8,10,12,14, 9,11,13,15] order.
FLYX_GU_VNNI_HELPER FLYX_GU_INLINE float tree32_512_evodd(__m512 v0, __m512 v1) {
  const __m512 even = _mm512_shuffle_f32x4(v0, v1, 0x88);
  const __m512 odd = _mm512_shuffle_f32x4(v0, v1, 0xDD);
  const __m512 a = _mm512_add_ps(even, odd);
  const __m512 b = _mm512_add_ps(a, _mm512_movehdup_ps(a));
  const __m512 c = _mm512_add_ps(b, _mm512_permute_ps(b, 0x0E));
  const __m256 c_lo = _mm512_castps512_ps256(c), c_hi = upper8(c);
  const __m128 d0 = _mm_add_ss(_mm256_castps256_ps128(c_lo), _mm256_extractf128_ps(c_lo, 1));
  const __m128 d1 = _mm_add_ss(_mm256_castps256_ps128(c_hi), _mm256_extractf128_ps(c_hi, 1));
  return _mm_cvtss_f32(_mm_add_ss(d0, d1));
}

// Q8_0 on AVX-512 VNNI: weights shifted by +128 (w ^ 0x80, unsigned 0..255) so vpdpbusd stays exact for every byte
// (-128 too); 128 * sum(x) per 32-value unit and the reordered input scales are precomputed once per row tile.
template <int RT>
FLYX_GU_VNNI void q8_0_avx512_tile(const CpuGateUpJob& job, int c0, int c1, int start) {
  const int K = job.K, units = K / 32, spans16 = units / 16, rem = units % 16;
  const bool has_tail8 = (rem & 8) != 0, has_tail4 = (rem & 4) != 0;
  const size_t stride_u = size_t(spans16 + ((has_tail8 || has_tail4) ? 1 : 0)) * 16;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  const __m512i sign_bit = _mm512_set1_epi8(char(0x80)), zero = _mm512_setzero_si512();
  float* sc_buf = scratch_floats(2 * size_t(RT) * stride_u);
  float* dx_ord = sc_buf;
  auto* bias = reinterpret_cast<int32_t*>(sc_buf + size_t(RT) * stride_u);
  const int8_t* x[RT];
  float* out[RT];
  for (int r = 0; r < RT; ++r) {
    const int src = job.x_rows ? job.x_rows[start + r] : start + r;
    const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
    x[r] = job.x + size_t(src) * K;
    const float* dx = job.dx + size_t(src) * units;
    out[r] = job.out + size_t(dst) * job.ld_out;
    float* d_dst = dx_ord + size_t(r) * stride_u;
    int32_t* b_dst = bias + size_t(r) * stride_u;
    auto unit_bias = [&](int u) {
      int sum = 0;
      const int8_t* p = x[r] + 32 * size_t(u);
      for (int i = 0; i < 32; ++i) sum += int(p[i]);
      return sum * 128;
    };
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      for (int k = 0; k < 8; ++k) {
        const int slot = ((k & 4) << 1) + (k & 3);
        d_dst[u0 + slot] = dx[u0 + 2 * k];
        d_dst[u0 + slot + 4] = dx[u0 + 2 * k + 1];
        b_dst[u0 + slot] = unit_bias(u0 + 2 * k);
        b_dst[u0 + slot + 4] = unit_bias(u0 + 2 * k + 1);
      }
    }
    if (has_tail8 || has_tail4) {
      const int u0 = 16 * spans16;
      std::fill_n(d_dst + u0, 16, 0.f);
      std::fill_n(b_dst + u0, 16, 0);
      if (has_tail8) {
        for (int k = 0; k < 4; ++k) {
          d_dst[u0 + k] = dx[u0 + 2 * k];
          d_dst[u0 + k + 4] = dx[u0 + 2 * k + 1];
          b_dst[u0 + k] = unit_bias(u0 + 2 * k);
          b_dst[u0 + k + 4] = unit_bias(u0 + 2 * k + 1);
        }
      }
      if (has_tail4) {
        const int base = has_tail8 ? 8 : 0;
        const int u4 = u0 + base;
        for (int k = 0; k < 2; ++k) {
          d_dst[u0 + base + k] = dx[u4 + 2 * k];
          d_dst[u0 + base + k + 4] = dx[u4 + 2 * k + 1];
          b_dst[u0 + base + k] = unit_bias(u4 + 2 * k);
          b_dst[u0 + base + k + 4] = unit_bias(u4 + 2 * k + 1);
        }
      }
    }
  }
  for (int n = c0; n < c1; ++n) {
    const auto* w = job.payload + size_t(n) * K;
    const uint16_t* d = D + size_t(n) * units;
    __m512 acc[RT][2];
    for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      __m512i u[8];
      alignas(64) float f0[16];
      for (int k = 0; k < 8; ++k) {
        u[k] = _mm512_xor_si512(_mm512_loadu_si512(w + 32 * size_t(u0 + 2 * k)), sign_bit);
        const int slot = ((k & 4) << 1) + (k & 3);
        f0[slot] = halves[d[u0 + 2 * k]];
        f0[slot + 4] = halves[d[u0 + 2 * k + 1]];
      }
      const __m512 v0 = _mm512_load_ps(f0);
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i p[8];
        for (int k = 0; k < 8; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[4], p[5]), _mm512_unpackhi_epi32(p[4], p[5]));
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[6], p[7]), _mm512_unpackhi_epi32(p[6], p[7]));
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
        const __m512i dots = _mm512_sub_epi32(
            _mm512_add_epi32(_mm512_shuffle_i32x4(sA, sB, 0x88), _mm512_shuffle_i32x4(sA, sB, 0xDD)),
            _mm512_loadu_si512(bias + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        acc[r][s & 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(dv, v0), acc[r][s & 1]);
      }
    }
    if (has_tail8) {
      const int u0 = 16 * spans16;
      __m512i u[4];
      alignas(64) float f0[16] = {};
      for (int k = 0; k < 4; ++k) {
        u[k] = _mm512_xor_si512(_mm512_loadu_si512(w + 32 * size_t(u0 + 2 * k)), sign_bit);
        f0[k] = halves[d[u0 + 2 * k]];
        f0[k + 4] = halves[d[u0 + 2 * k + 1]];
      }
      const __m512 v0 = _mm512_load_ps(f0);
      constexpr __mmask16 kLow8 = 0x00FF;
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i p[4];
        for (int k = 0; k < 4; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i dots = _mm512_sub_epi32(
            _mm512_add_epi32(_mm512_shuffle_i32x4(sA, sA, 0x88), _mm512_shuffle_i32x4(sA, sA, 0xDD)),
            _mm512_loadu_si512(bias + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        acc[r][spans16 & 1] =
            _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(dv, v0), acc[r][spans16 & 1], kLow8);
      }
    }
    if (has_tail4) {
      const int u0 = 16 * spans16;
      const int base = has_tail8 ? 8 : 0;
      const int u4 = u0 + base;
      __m512i u[2];
      alignas(64) float f0[16] = {};
      for (int k = 0; k < 2; ++k) {
        u[k] = _mm512_xor_si512(_mm512_loadu_si512(w + 32 * size_t(u4 + 2 * k)), sign_bit);
        f0[base + k] = halves[d[u4 + 2 * k]];
        f0[base + k + 4] = halves[d[u4 + 2 * k + 1]];
      }
      const __m512 v0 = _mm512_load_ps(f0);
      const __mmask16 mask4 = has_tail8 ? __mmask16(0x3300) : __mmask16(0x0033);
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u4);
        __m512i p[2];
        for (int k = 0; k < 2; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));
        const __m512i dots = _mm512_sub_epi32(
            _mm512_add_epi32(_mm512_shuffle_i32x4(sA, sA, 0x88), _mm512_shuffle_i32x4(sA, sA, 0xDD)),
            _mm512_loadu_si512(bias + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        acc[r][spans16 & 1] =
            _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(dv, v0), acc[r][spans16 & 1], mask4);
      }
    }
    for (int r = 0; r < RT; ++r) out[r][n] = tree32_512_evodd(acc[r][0], acc[r][1]) * job.gain;
  }
}

void q8_0_avx512_rows(const CpuGateUpJob& job, int c0, int c1) {
  for (int start = 0; start < job.rows; start += 8) {
    switch (std::min(8, job.rows - start)) {
      case 1: q8_0_avx512_tile<1>(job, c0, c1, start); break;
      case 2: q8_0_avx512_tile<2>(job, c0, c1, start); break;
      case 3: q8_0_avx512_tile<3>(job, c0, c1, start); break;
      case 4: q8_0_avx512_tile<4>(job, c0, c1, start); break;
      case 5: q8_0_avx512_tile<5>(job, c0, c1, start); break;
      case 6: q8_0_avx512_tile<6>(job, c0, c1, start); break;
      case 7: q8_0_avx512_tile<7>(job, c0, c1, start); break;
      default: q8_0_avx512_tile<8>(job, c0, c1, start); break;
    }
  }
}

// NVFP4 planes on 8-bit inputs on AVX-512 VNNI: codes mapped through fp4_biased (unsigned 0..24) into 16-unit spans
// of vpdpbusd, subtracting precomputed 12 * sum(x) per 16-value half; up to eight input rows share one weight decode.
template <int RT>
FLYX_GU_VNNI void nvfp4_q8_avx512_tile(const CpuGateUpJob& job, int c0, int c1, int start) {
  const int K = job.K, units = K / 32, spans16 = units / 16, rem = units % 16;
  const bool has_tail8 = (rem & 8) != 0, has_tail4 = (rem & 4) != 0;
  const size_t stride_u = size_t(spans16 + ((has_tail8 || has_tail4) ? 1 : 0)) * 16;
  const auto& half_e4m3 = half_e4m3_values();
  const auto* S = static_cast<const uint8_t*>(job.scales);
  const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fp4_biased().data())));
  const __m512i zero = _mm512_setzero_si512();
  const __m256i nibble = _mm256_set1_epi8(0x0F);
  float* sc_buf = scratch_floats(3 * size_t(RT) * stride_u);
  float* dx_ord = sc_buf;
  auto* bias_lo = reinterpret_cast<int32_t*>(sc_buf + size_t(RT) * stride_u);
  auto* bias_hi = reinterpret_cast<int32_t*>(sc_buf + 2 * size_t(RT) * stride_u);
  const int8_t* x[RT];
  float* out[RT];
  for (int r = 0; r < RT; ++r) {
    const int src = job.x_rows ? job.x_rows[start + r] : start + r;
    const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
    x[r] = job.x + size_t(src) * K;
    const float* dx = job.dx + size_t(src) * units;
    out[r] = job.out + size_t(dst) * job.ld_out;
    float* d_dst = dx_ord + size_t(r) * stride_u;
    int32_t* lo_dst = bias_lo + size_t(r) * stride_u;
    int32_t* hi_dst = bias_hi + size_t(r) * stride_u;
    auto half_bias = [&](int u, int h) {
      int sum = 0;
      const int8_t* p = x[r] + 32 * size_t(u) + 16 * h;
      for (int i = 0; i < 16; ++i) sum += int(p[i]);
      return sum * 12;
    };
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      for (int k = 0; k < 8; ++k) {
        const int slot = ((k & 4) << 1) + (k & 3);
        d_dst[u0 + slot] = dx[u0 + 2 * k];
        d_dst[u0 + slot + 4] = dx[u0 + 2 * k + 1];
        lo_dst[u0 + slot] = half_bias(u0 + 2 * k, 0);
        hi_dst[u0 + slot] = half_bias(u0 + 2 * k, 1);
        lo_dst[u0 + slot + 4] = half_bias(u0 + 2 * k + 1, 0);
        hi_dst[u0 + slot + 4] = half_bias(u0 + 2 * k + 1, 1);
      }
    }
    if (has_tail8 || has_tail4) {
      const int u0 = 16 * spans16;
      std::fill_n(d_dst + u0, 16, 0.f);
      std::fill_n(lo_dst + u0, 16, 0);
      std::fill_n(hi_dst + u0, 16, 0);
      if (has_tail8) {
        for (int k = 0; k < 4; ++k) {
          d_dst[u0 + k] = dx[u0 + 2 * k];
          d_dst[u0 + k + 4] = dx[u0 + 2 * k + 1];
          lo_dst[u0 + k] = half_bias(u0 + 2 * k, 0);
          hi_dst[u0 + k] = half_bias(u0 + 2 * k, 1);
          lo_dst[u0 + k + 4] = half_bias(u0 + 2 * k + 1, 0);
          hi_dst[u0 + k + 4] = half_bias(u0 + 2 * k + 1, 1);
        }
      }
      if (has_tail4) {
        const int base = has_tail8 ? 8 : 0;
        const int u4 = u0 + base;
        for (int k = 0; k < 2; ++k) {
          d_dst[u0 + base + k] = dx[u4 + 2 * k];
          d_dst[u0 + base + k + 4] = dx[u4 + 2 * k + 1];
          lo_dst[u0 + base + k] = half_bias(u4 + 2 * k, 0);
          hi_dst[u0 + base + k] = half_bias(u4 + 2 * k, 1);
          lo_dst[u0 + base + k + 4] = half_bias(u4 + 2 * k + 1, 0);
          hi_dst[u0 + base + k + 4] = half_bias(u4 + 2 * k + 1, 1);
        }
      }
    }
  }
  for (int n = c0; n < c1; ++n) {
    const uint8_t* q = job.payload + size_t(n) * (K / 2);
    const uint8_t* sc = S + size_t(n) * (K / 16);
    __m512 acc[RT][2];
    for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      __m512i u[8];
      alignas(64) float f0[16], f1[16];
      for (int k = 0; k < 8; ++k) {
        const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 16 * size_t(u0 + 2 * k)));
        const __m256i lo = _mm256_and_si256(bytes, nibble);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(lo, hi), c = _mm256_unpackhi_epi8(lo, hi);
        const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
        u[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));
        const int slot = ((k & 4) << 1) + (k & 3);
        const uint8_t* sk = sc + 2 * size_t(u0 + 2 * k);
        f0[slot] = half_e4m3[sk[0]];
        f1[slot] = half_e4m3[sk[1]];
        f0[slot + 4] = half_e4m3[sk[2]];
        f1[slot + 4] = half_e4m3[sk[3]];
      }
      const __m512 v0 = _mm512_load_ps(f0), v1 = _mm512_load_ps(f1);
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i p[8];
        for (int k = 0; k < 8; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[4], p[5]), _mm512_unpackhi_epi32(p[4], p[5]));
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[6], p[7]), _mm512_unpackhi_epi32(p[6], p[7]));
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
        const __m512i lo = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sB, 0x88),
                                            _mm512_loadu_si512(bias_lo + size_t(r) * stride_u + u0));
        const __m512i hi = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sB, 0xDD),
                                            _mm512_loadu_si512(bias_hi + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        __m512& lane = acc[r][s & 1];
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane);
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane);
      }
    }
    if (has_tail8) {
      const int u0 = 16 * spans16;
      __m512i u[4];
      alignas(64) float f0[16] = {}, f1[16] = {};
      for (int k = 0; k < 4; ++k) {
        const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 16 * size_t(u0 + 2 * k)));
        const __m256i lo = _mm256_and_si256(bytes, nibble);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(lo, hi), c = _mm256_unpackhi_epi8(lo, hi);
        const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
        u[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));
        const uint8_t* sk = sc + 2 * size_t(u0 + 2 * k);
        f0[k] = half_e4m3[sk[0]];
        f1[k] = half_e4m3[sk[1]];
        f0[k + 4] = half_e4m3[sk[2]];
        f1[k + 4] = half_e4m3[sk[3]];
      }
      const __m512 v0 = _mm512_load_ps(f0), v1 = _mm512_load_ps(f1);
      constexpr __mmask16 kLow8 = 0x00FF;
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i p[4];
        for (int k = 0; k < 4; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i lo = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sA, 0x88),
                                            _mm512_loadu_si512(bias_lo + size_t(r) * stride_u + u0));
        const __m512i hi = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sA, 0xDD),
                                            _mm512_loadu_si512(bias_hi + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        __m512& lane = acc[r][spans16 & 1];
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, kLow8);
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, kLow8);
      }
    }
    if (has_tail4) {
      const int u0 = 16 * spans16;
      const int base = has_tail8 ? 8 : 0;
      const int u4 = u0 + base;
      __m512i u[2];
      alignas(64) float f0[16] = {}, f1[16] = {};
      for (int k = 0; k < 2; ++k) {
        const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 16 * size_t(u4 + 2 * k)));
        const __m256i lo = _mm256_and_si256(bytes, nibble);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(lo, hi), c = _mm256_unpackhi_epi8(lo, hi);
        const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
        u[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));
        const uint8_t* sk = sc + 2 * size_t(u4 + 2 * k);
        f0[base + k] = half_e4m3[sk[0]];
        f1[base + k] = half_e4m3[sk[1]];
        f0[base + k + 4] = half_e4m3[sk[2]];
        f1[base + k + 4] = half_e4m3[sk[3]];
      }
      const __m512 v0 = _mm512_load_ps(f0), v1 = _mm512_load_ps(f1);
      const __mmask16 mask4 = has_tail8 ? __mmask16(0x3300) : __mmask16(0x0033);
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u4);
        __m512i p[2];
        for (int k = 0; k < 2; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));
        const __m512i lo = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sA, 0x88),
                                            _mm512_loadu_si512(bias_lo + size_t(r) * stride_u + u0));
        const __m512i hi = _mm512_sub_epi32(_mm512_shuffle_i32x4(sA, sA, 0xDD),
                                            _mm512_loadu_si512(bias_hi + size_t(r) * stride_u + u0));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        __m512& lane = acc[r][spans16 & 1];
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, mask4);
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, mask4);
      }
    }
    for (int r = 0; r < RT; ++r) out[r][n] = tree32_512_evodd(acc[r][0], acc[r][1]) * job.gain;
  }
}

void nvfp4_q8_avx512_rows(const CpuGateUpJob& job, int c0, int c1) {
  for (int start = 0; start < job.rows; start += 8) {
    switch (std::min(8, job.rows - start)) {
      case 1: nvfp4_q8_avx512_tile<1>(job, c0, c1, start); break;
      case 2: nvfp4_q8_avx512_tile<2>(job, c0, c1, start); break;
      case 3: nvfp4_q8_avx512_tile<3>(job, c0, c1, start); break;
      case 4: nvfp4_q8_avx512_tile<4>(job, c0, c1, start); break;
      case 5: nvfp4_q8_avx512_tile<5>(job, c0, c1, start); break;
      case 6: nvfp4_q8_avx512_tile<6>(job, c0, c1, start); break;
      case 7: nvfp4_q8_avx512_tile<7>(job, c0, c1, start); break;
      default: nvfp4_q8_avx512_tile<8>(job, c0, c1, start); break;
    }
  }
}

// Q4_K: 256-weight blocks of eight 32-weight groups, 4-bit unsigned codes (0..15), 6-bit scale and minimum per group,
// and two binary16 super-scales (d0, d1).  GPU k_moe_stage_q8<true> stores ds.x = dx * sum(x[0..15]) and
// ds.y = dx * sum(x[16..31]) separately, and moe_dp4a_tile adds fmaf(float(dot), dx * f, acc) then
// fmaf(ds.x + ds.y, m, acc).  Keep the two products uncontracted so CPU reproduces ds.x + ds.y bit-for-bit.
inline float q4_k_ds(const int8_t* p, float d) {
  int s0 = 0, s1 = 0;
  for (int i = 0; i < 16; ++i) s0 += int(p[i]);
  for (int i = 16; i < 32; ++i) s1 += int(p[i]);
  const volatile float d0 = d * float(s0);
  const volatile float d1 = d * float(s1);
  return d0 + d1;
}

// Q4_K on AVX2: 4-unit spans (two per 256-weight block).  Unsigned 4-bit codes (0..15) multiply signed int8 inputs
// (-128..127) via maddubs without bias or int16 saturation (max pair sum magnitude 2 * 15 * 128 = 3840).
FLYX_GU_AVX2 void q4_k_avx2_rows(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, blocks = K / kBlock, units = K / 32;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  const __m256i nibble = _mm256_set1_epi8(0x0F);
  const __m256i ones = _mm256_set1_epi16(1);
  constexpr int RT = 4;
  float* ds_buf = scratch_floats(size_t(RT) * units);
  for (int start = 0; start < job.rows; start += RT) {
    const int rows = std::min(RT, job.rows - start);
    const int8_t* x[RT] = {};
    const float* dx[RT] = {};
    float* out[RT] = {};
    for (int r = 0; r < rows; ++r) {
      const int src = job.x_rows ? job.x_rows[start + r] : start + r;
      const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
      x[r] = job.x + size_t(src) * K;
      dx[r] = job.dx + size_t(src) * units;
      out[r] = job.out + size_t(dst) * job.ld_out;
      float* ds_dst = ds_buf + size_t(r) * units;
      for (int u = 0; u < units; ++u) ds_dst[u] = q4_k_ds(x[r] + 32 * size_t(u), dx[r][u]);
    }
    for (int n = c0; n < c1; ++n) {
      const uint8_t* row_p = job.payload + size_t(n) * blocks * 144;
      const uint16_t* row_s = D + size_t(n) * blocks * 2;
      __m128 acc[RT][8];
      for (int r = 0; r < RT; ++r)
        for (auto& a : acc[r]) a = _mm_setzero_ps();
      for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row_p + size_t(b) * 144;
        const float d0 = halves[row_s[2 * b]], nd1 = -halves[row_s[2 * b + 1]];
        alignas(16) float f[8], m[8];
        for (int g = 0; g < 4; ++g) {
          f[g] = d0 * float(p[4 + g] & 63u);
          m[g] = nd1 * float(p[8 + g] & 63u);
          f[4 + g] = d0 * float((p[12 + g] & 15u) | ((p[4 + g] >> 6) << 4));
          m[4 + g] = nd1 * float((p[12 + g] >> 4) | ((p[8 + g] >> 6) << 4));
        }
        for (int h = 0; h < 2; ++h) {
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + 64 * h));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + 64 * h + 32));
          const __m256i w[4] = {_mm256_and_si256(q0, nibble), _mm256_and_si256(_mm256_srli_epi16(q0, 4), nibble),
                                _mm256_and_si256(q1, nibble), _mm256_and_si256(_mm256_srli_epi16(q1, 4), nibble)};
          const __m128 fv = _mm_load_ps(f + 4 * h);
          const __m128 mv = _mm_load_ps(m + 4 * h);
          const int s = 2 * b + h;
          for (int r = 0; r < rows; ++r) {
            const int8_t* xr = x[r] + 128 * size_t(s);
            __m256i dp[4];
            for (int g = 0; g < 4; ++g) {
              const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + 32 * g));
              dp[g] = _mm256_madd_epi16(_mm256_maddubs_epi16(w[g], xv), ones);
            }
            const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(dp[0], dp[1]), _mm256_unpackhi_epi32(dp[0], dp[1]));
            const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(dp[2], dp[3]), _mm256_unpackhi_epi32(dp[2], dp[3]));
            const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
            const __m128i dots = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
            const __m128 dv = _mm_loadu_ps(dx[r] + 4 * s);
            const __m128 dsv = _mm_loadu_ps(ds_buf + size_t(r) * units + 4 * s);
            __m128& lane = acc[r][s & 7];
            lane = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(dv, fv), lane);
            lane = _mm_fmadd_ps(dsv, mv, lane);
          }
        }
      }
      for (int r = 0; r < rows; ++r) out[r][n] = warp_sum_sse(acc[r]) * job.gain;
    }
  }
}

// Q4_K on AVX-512 VNNI: 16-unit spans (two 256-weight blocks), each 32-byte nibble chunk unpacked directly into one
// 512-bit register (even group low 256 bits, odd group high 256 bits) for vpdpbusd; up to eight input rows share one
// weight decode.
template <int RT>
FLYX_GU_VNNI void q4_k_avx512_tile(const CpuGateUpJob& job, int c0, int c1, int start) {
  const int K = job.K, blocks = K / kBlock, units = K / 32;
  const int spans16 = blocks / 2;
  const bool has_tail8 = (blocks & 1) != 0;
  const size_t stride_u = size_t(spans16 + (has_tail8 ? 1 : 0)) * 16;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  const __m512i zero = _mm512_setzero_si512();
  const __m256i nibble = _mm256_set1_epi8(0x0F);
  float* sc_buf = scratch_floats(2 * size_t(RT) * stride_u);
  float* dx_ord = sc_buf;
  float* ds_ord = sc_buf + size_t(RT) * stride_u;
  const int8_t* x[RT];
  float* out[RT];
  for (int r = 0; r < RT; ++r) {
    const int src = job.x_rows ? job.x_rows[start + r] : start + r;
    const int dst = job.out_rows ? job.out_rows[start + r] : start + r;
    x[r] = job.x + size_t(src) * K;
    const float* dx = job.dx + size_t(src) * units;
    out[r] = job.out + size_t(dst) * job.ld_out;
    float* d_dst = dx_ord + size_t(r) * stride_u;
    float* ds_dst = ds_ord + size_t(r) * stride_u;
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      for (int k = 0; k < 8; ++k) {
        const int slot = ((k & 4) << 1) + (k & 3);
        const int ue = u0 + 2 * k, uo = ue + 1;
        d_dst[u0 + slot] = dx[ue];
        d_dst[u0 + slot + 4] = dx[uo];
        ds_dst[u0 + slot] = q4_k_ds(x[r] + 32 * size_t(ue), dx[ue]);
        ds_dst[u0 + slot + 4] = q4_k_ds(x[r] + 32 * size_t(uo), dx[uo]);
      }
    }
    if (has_tail8) {
      const int u0 = 16 * spans16;
      std::fill_n(d_dst + u0, 16, 0.f);
      std::fill_n(ds_dst + u0, 16, 0.f);
      for (int k = 0; k < 4; ++k) {
        const int ue = u0 + 2 * k, uo = ue + 1;
        d_dst[u0 + k] = dx[ue];
        d_dst[u0 + k + 4] = dx[uo];
        ds_dst[u0 + k] = q4_k_ds(x[r] + 32 * size_t(ue), dx[ue]);
        ds_dst[u0 + k + 4] = q4_k_ds(x[r] + 32 * size_t(uo), dx[uo]);
      }
    }
  }
  for (int n = c0; n < c1; ++n) {
    const uint8_t* row_p = job.payload + size_t(n) * blocks * 144;
    const uint16_t* row_s = D + size_t(n) * blocks * 2;
    __m512 acc[RT][2];
    for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
    for (int s = 0; s < spans16; ++s) {
      const int u0 = 16 * s;
      __m512i u[8];
      alignas(64) float f0[16], m0[16];
      for (int blk = 0; blk < 2; ++blk) {
        const int b = 2 * s + blk;
        const uint8_t* p = row_p + size_t(b) * 144;
        const float d0 = halves[row_s[2 * b]], nd1 = -halves[row_s[2 * b + 1]];
        float bf[8], bm[8];
        for (int g = 0; g < 4; ++g) {
          bf[g] = d0 * float(p[4 + g] & 63u);
          bm[g] = nd1 * float(p[8 + g] & 63u);
          bf[4 + g] = d0 * float((p[12 + g] & 15u) | ((p[4 + g] >> 6) << 4));
          bm[4 + g] = nd1 * float((p[12 + g] >> 4) | ((p[8 + g] >> 6) << 4));
        }
        const int base = 8 * blk;
        for (int c = 0; c < 4; ++c) {
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + 32 * c));
          const __m256i lo = _mm256_and_si256(q, nibble);
          const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
          u[4 * blk + c] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
          f0[base + c] = bf[2 * c];
          f0[base + c + 4] = bf[2 * c + 1];
          m0[base + c] = bm[2 * c];
          m0[base + c + 4] = bm[2 * c + 1];
        }
      }
      const __m512 vf = _mm512_load_ps(f0), vm = _mm512_load_ps(m0);
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i p[8];
        for (int k = 0; k < 8; ++k) p[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[4], p[5]), _mm512_unpackhi_epi32(p[4], p[5]));
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[6], p[7]), _mm512_unpackhi_epi32(p[6], p[7]));
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
        const __m512i dots =
            _mm512_add_epi32(_mm512_shuffle_i32x4(sA, sB, 0x88), _mm512_shuffle_i32x4(sA, sB, 0xDD));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        const __m512 dsv = _mm512_loadu_ps(ds_ord + size_t(r) * stride_u + u0);
        __m512& lane = acc[r][s & 1];
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(dv, vf), lane);
        lane = _mm512_fmadd_ps(dsv, vm, lane);
      }
    }
    if (has_tail8) {
      const int u0 = 16 * spans16, b = 2 * spans16;
      const uint8_t* p = row_p + size_t(b) * 144;
      const float d0 = halves[row_s[2 * b]], nd1 = -halves[row_s[2 * b + 1]];
      float bf[8], bm[8];
      for (int g = 0; g < 4; ++g) {
        bf[g] = d0 * float(p[4 + g] & 63u);
        bm[g] = nd1 * float(p[8 + g] & 63u);
        bf[4 + g] = d0 * float((p[12 + g] & 15u) | ((p[4 + g] >> 6) << 4));
        bm[4 + g] = nd1 * float((p[12 + g] >> 4) | ((p[8 + g] >> 6) << 4));
      }
      __m512i u[4];
      alignas(64) float f0[16] = {}, m0[16] = {};
      for (int c = 0; c < 4; ++c) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + 32 * c));
        const __m256i lo = _mm256_and_si256(q, nibble);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
        u[c] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        f0[c] = bf[2 * c];
        f0[c + 4] = bf[2 * c + 1];
        m0[c] = bm[2 * c];
        m0[c + 4] = bm[2 * c + 1];
      }
      const __m512 vf = _mm512_load_ps(f0), vm = _mm512_load_ps(m0);
      constexpr __mmask16 kLow8 = 0x00FF;
      for (int r = 0; r < RT; ++r) {
        const int8_t* xr = x[r] + 32 * size_t(u0);
        __m512i dp[4];
        for (int k = 0; k < 4; ++k) dp[k] = _mm512_dpbusd_epi32(zero, u[k], _mm512_loadu_si512(xr + 64 * k));
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(dp[0], dp[1]), _mm512_unpackhi_epi32(dp[0], dp[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(dp[2], dp[3]), _mm512_unpackhi_epi32(dp[2], dp[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i dots =
            _mm512_add_epi32(_mm512_shuffle_i32x4(sA, sA, 0x88), _mm512_shuffle_i32x4(sA, sA, 0xDD));
        const __m512 dv = _mm512_loadu_ps(dx_ord + size_t(r) * stride_u + u0);
        const __m512 dsv = _mm512_loadu_ps(ds_ord + size_t(r) * stride_u + u0);
        __m512& lane = acc[r][spans16 & 1];
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(dv, vf), lane, kLow8);
        lane = _mm512_mask3_fmadd_ps(dsv, vm, lane, kLow8);
      }
    }
    for (int r = 0; r < RT; ++r) out[r][n] = tree32_512_evodd(acc[r][0], acc[r][1]) * job.gain;
  }
}

void q4_k_avx512_rows(const CpuGateUpJob& job, int c0, int c1) {
  for (int start = 0; start < job.rows; start += 8) {
    switch (std::min(8, job.rows - start)) {
      case 1: q4_k_avx512_tile<1>(job, c0, c1, start); break;
      case 2: q4_k_avx512_tile<2>(job, c0, c1, start); break;
      case 3: q4_k_avx512_tile<3>(job, c0, c1, start); break;
      case 4: q4_k_avx512_tile<4>(job, c0, c1, start); break;
      case 5: q4_k_avx512_tile<5>(job, c0, c1, start); break;
      case 6: q4_k_avx512_tile<6>(job, c0, c1, start); break;
      case 7: q4_k_avx512_tile<7>(job, c0, c1, start); break;
      default: q4_k_avx512_tile<8>(job, c0, c1, start); break;
    }
  }
}
#else
inline float q4_k_ds(const int8_t* p, float d) {
  int s0 = 0, s1 = 0;
  for (int i = 0; i < 16; ++i) s0 += int(p[i]);
  for (int i = 16; i < 32; ++i) s1 += int(p[i]);
  const volatile float d0 = d * float(s0);
  const volatile float d1 = d * float(s1);
  return d0 + d1;
}
#endif

void q4_k_scalar(const CpuGateUpJob& job, int c0, int c1) {
  const int K = job.K, blocks = K / kBlock, units = K / 32;
  const auto& halves = half_floats();
  const auto* D = static_cast<const uint16_t*>(job.scales);
  for (int n = c0; n < c1; ++n) {
    const uint8_t* row_p = job.payload + size_t(n) * blocks * 144;
    const uint16_t* row_s = D + size_t(n) * blocks * 2;
    for (int r = 0; r < job.rows; ++r) {
      const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
      const int8_t* x = job.x + xr * K;
      const float* dx = job.dx + xr * units;
      float acc[kLanes] = {};
      for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row_p + size_t(b) * 144;
        const float d0 = halves[row_s[2 * b]], nd1 = -halves[row_s[2 * b + 1]];
        for (int G = 0; G < kGroups; ++G) {
          const int g = G & 3;
          const uint32_t sc = G < 4 ? (p[4 + g] & 63u) : ((p[12 + g] & 15u) | ((p[4 + g] >> 6) << 4));
          const uint32_t mn = G < 4 ? (p[8 + g] & 63u) : ((p[12 + g] >> 4) | ((p[8 + g] >> 6) << 4));
          const float f0 = d0 * float(sc), m0 = nd1 * float(mn);
          const uint8_t* q = p + 16 + 32 * (G >> 1);
          const int shift = 4 * (G & 1);
          const int u = b * kGroups + G;
          const int8_t* xu = x + 32 * size_t(u);
          int dot = 0;
          for (int i = 0; i < 32; ++i) dot += int((q[i] >> shift) & 0x0Fu) * int(xu[i]);
          float& a = acc[u % kLanes];
          a = std::fmaf(float(dot), dx[u] * f0, a);
          a = std::fmaf(q4_k_ds(xu, dx[u]), m0, a);
        }
      }
      job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + n] = tree(acc) * job.gain;
    }
  }
}

void q4_k_rows(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
#ifdef FLYX_GU_X86
  if (isa >= CpuIsa::avx512) return q4_k_avx512_rows(job, c0, c1);
  if (isa >= CpuIsa::avx2) return q4_k_avx2_rows(job, c0, c1);
#endif
  q4_k_scalar(job, c0, c1);
}

void nvfp4_q8_rows(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
#ifdef FLYX_GU_X86
  if ((job.K / 32) % 4 == 0) {
    if (isa >= CpuIsa::avx512) return nvfp4_q8_avx512_rows(job, c0, c1);
    if (isa >= CpuIsa::avx2) return nvfp4_q8_avx2_rows(job, c0, c1);
  }
#endif
  nvfp4_q8_scalar(job, c0, c1);
}

void nvfp4_rows(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
#ifdef FLYX_GU_X86
  if (isa >= CpuIsa::avx2) return nvfp4_simd(job, c0, c1, isa);
#endif
  nvfp4_scalar(job, c0, c1);
}

void q8_0_rows(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
#ifdef FLYX_GU_X86
  if ((job.K / 32) % 4 == 0) {
    if (isa >= CpuIsa::avx512) return q8_0_avx512_rows(job, c0, c1);
    if (isa >= CpuIsa::avx2) return q8_0_avx2_rows(job, c0, c1);
  }
#endif
  q8_0_scalar(job, c0, c1);
}

}  // namespace

bool cpu_gate_up_type(int dtype) { return cpu_gate_up_stride(dtype) > 0; }

int cpu_gate_up_stride(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return 48;
    case FLYX_DT_GGML_IQ2_XXS: return 64;
    case FLYX_DT_GGML_IQ2_XS: return 72;
    case FLYX_DT_GGML_IQ2_S: return 80;
    case FLYX_DT_GGML_IQ3_XXS: return 96;
    case FLYX_DT_GGML_Q4_K: return 144;
    case FLYX_DT_GGML_Q8_0: return 256;
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_NVFP4: return 128;
    default: return 0;
  }
}

int cpu_gate_up_scale_bytes(int dtype) {
  if (!cpu_gate_up_type(dtype)) return 0;
  if (dtype == FLYX_DT_GGML_Q4_K) return 4;
  return dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4 ? 16 : 2;
}

bool cpu_gate_up_f32(int dtype) { return dtype == FLYX_DT_NVFP4; }

CpuIsa cpu_gate_up_isa() {
#ifdef FLYX_GU_X86
  static const CpuIsa isa = x86_vnni() ? CpuIsa::avx512 : x86_avx2() ? CpuIsa::avx2 : CpuIsa::scalar;
  return isa;
#else
  return CpuIsa::scalar;
#endif
}

void cpu_situ_exact_stage_q8(const float* gu, int I, float beta, float linear_beta, int8_t* x_q8, float* x_dx) {
  const int units = I / 32;
  for (int u = 0; u < units; ++u) {
    float v[32];
    float m = 0.f;
    for (int i = 0; i < 32; ++i) {
      const int idx = 32 * u + i;
      v[i] = situ_exact::situ(gu[idx], gu[I + idx], beta, linear_beta);
      m = std::fmax(m, std::fabs(v[i]));
    }
    const float dg = m / 127.f;
    x_dx[u] = dg;
    const bool valid = dg > 0.f && dg <= 3.402823466e38f;
    for (int i = 0; i < 32; ++i) {
      const float r = valid && std::isfinite(v[i]) ? std::nearbyint(v[i] / dg) : 0.f;
      x_q8[32 * u + i] = static_cast<int8_t>(std::clamp(r, -127.f, 127.f));
    }
  }
}

void cpu_gate_up(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
  const int stride = cpu_gate_up_stride(job.dtype);
  const int k_align = (job.dtype == FLYX_DT_GGML_NVFP4 || job.dtype == FLYX_DT_GGML_Q8_0) ? 32 : kBlock;
  if (!stride || job.K <= 0 || job.K % k_align || job.K > kMaxK || job.rows < 0 || c0 < 0 || c1 < c0 ||
      (cpu_gate_up_f32(job.dtype) ? !job.xf : !job.x || !job.dx))
    throw std::invalid_argument("cpu_gate_up: unsupported job");
  if (c0 == c1 || job.rows == 0) return;
  isa = std::min(isa, cpu_gate_up_isa());
  if (job.dtype == FLYX_DT_NVFP4) return nvfp4_rows(job, c0, c1, isa);
  if (job.dtype == FLYX_DT_GGML_NVFP4) return nvfp4_q8_rows(job, c0, c1, isa);
  if (job.dtype == FLYX_DT_GGML_Q8_0) return q8_0_rows(job, c0, c1, isa);
  if (job.dtype == FLYX_DT_GGML_Q4_K) return q4_k_rows(job, c0, c1, isa);
#ifdef FLYX_GU_X86
  if (isa >= CpuIsa::avx2) return rows_simd(job, c0, c1, stride, isa);
#endif
  const int units = job.K / 32, blocks = job.K / kBlock;
  alignas(64) int8_t codes[kMaxK + 64];
  alignas(64) float f0[kMaxUnits], f1[kMaxUnits];
  const auto* scales = static_cast<const uint16_t*>(job.scales);
  for (int n = c0; n < c1; ++n) {
    decode_row(job.dtype, job.payload + size_t(n) * blocks * stride, scales + size_t(n) * blocks, job.K, codes, f0, f1);
    rows_scalar(job, codes, f0, f1, units, n);
  }
}

}  // namespace flyx::cuda
