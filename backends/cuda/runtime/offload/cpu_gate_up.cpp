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

#include "ops/dtype/ggml.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_GU_INLINE __forceinline
#define FLYX_GU_AVX2
#define FLYX_GU_VNNI
#else
#define FLYX_GU_INLINE __attribute__((always_inline)) inline
#define FLYX_GU_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_GU_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")))
#endif
#define FLYX_GU_X86 1
#endif

namespace flyx::cuda {
namespace {

using namespace ops::ggml;

constexpr int kBlock = 256, kGroups = kBlock / 32, kLanes = 32;
constexpr int kMaxK = 32768, kMaxUnits = kMaxK / 32;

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

FLYX_GU_AVX2 inline __m256i bytes8(const uint8_t* p) {
  return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}
FLYX_GU_AVX2 inline __m256i load8(const uint8_t* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
FLYX_GU_AVX2 inline __m256i field(__m256i v, int shift, unsigned mask) {
  return _mm256_and_si256(_mm256_srli_epi32(v, shift), _mm256_set1_epi32(mask));
}

// Lo and hi are the two consecutive words belonging to each group in the interleaved formats.
FLYX_GU_AVX2 inline void deinterleave(const uint8_t* p, __m256i& lo, __m256i& hi) {
  __m256i a = load8(p), b = load8(p + 32);
  __m256i i = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  a = _mm256_permutevar8x32_epi32(a, i);
  b = _mm256_permutevar8x32_epi32(b, i);
  lo = _mm256_permute2x128_si256(a, b, 0x20);
  hi = _mm256_permute2x128_si256(a, b, 0x31);
}

template <int Type>
FLYX_GU_AVX2 void lookup4(uint64_t* out, __m128i index, __m128i second, __m128i sign, const uint64_t* grid) {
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
FLYX_GU_VNNI void lookup8(uint64_t* out, __m256i index, __m256i second, __m256i sign, const uint64_t* grid) {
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
FLYX_GU_AVX2 FLYX_GU_INLINE void unpack(const uint8_t* p, float d, WeightBlock& w) {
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
FLYX_GU_VNNI inline __m256i dot_vnni(const WeightBlock& w, const InputBlock& x, int h) {
  __m512i s = _mm512_setzero_si512();
  for (int j = 2 * h; j < 2 * h + Words; ++j)
    s = _mm512_dpbusd_epi32(s, _mm512_load_si512(w.words[j]), _mm512_load_si512(x.words[j]));
  return _mm256_sub_epi32(_mm512_cvtepi64_epi32(_mm512_add_epi32(s, _mm512_srli_epi64(s, 32))),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(x.correction[h])));
}

template <int Words>
FLYX_GU_AVX2 inline __m256i dot_avx2(const WeightBlock& w, const InputBlock& x, int h) {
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
FLYX_GU_AVX2 FLYX_GU_INLINE void compute_block(const uint8_t* p, float scale, const InputBlock* inputs,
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

FLYX_GU_AVX2 float warp_sum(const __m256* acc) {
  __m128 partial[4];
  for (int q = 0; q < 4; ++q) {
    auto v = _mm256_hadd_ps(acc[q], acc[q]);
    v = _mm256_hadd_ps(v, v);
    partial[q] = _mm_add_ss(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  }
  return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(partial[0], partial[1]), _mm_add_ss(partial[2], partial[3])));
}

template <int Type, bool Vnni>
FLYX_GU_AVX2 FLYX_GU_INLINE void columns(const CpuGateUpJob& job, const RowTile& tile, int first, int last, int stride) {
  const int blocks = job.K / kBlock;
  const auto& halves = half_floats();
  for (int n = first; n < last; ++n) {
    Accumulators acc[kTileRows];
    for (int r = 0; r < tile.rows; ++r)
      for (auto& a : acc[r]) a = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
      const size_t index = size_t(n) * blocks + b;
      compute_block<Type, Vnni>(job.payload + index * stride, halves[job.scales[index]], tile.inputs + b * tile.rows,
                                tile.dx, b, tile.rows, acc);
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
uint64_t enabled_xstate() { return _xgetbv(0); }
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

}  // namespace

bool cpu_gate_up_type(int dtype) { return cpu_gate_up_stride(dtype) > 0; }

int cpu_gate_up_stride(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return 48;
    case FLYX_DT_GGML_IQ2_XXS: return 64;
    case FLYX_DT_GGML_IQ2_XS: return 72;
    case FLYX_DT_GGML_IQ2_S: return 80;
    case FLYX_DT_GGML_IQ3_XXS: return 96;
    default: return 0;
  }
}

CpuIsa cpu_gate_up_isa() {
#ifdef FLYX_GU_X86
  static const CpuIsa isa = x86_vnni() ? CpuIsa::avx512 : x86_avx2() ? CpuIsa::avx2 : CpuIsa::scalar;
  return isa;
#else
  return CpuIsa::scalar;
#endif
}

void cpu_gate_up(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa) {
  const int stride = cpu_gate_up_stride(job.dtype);
  if (!stride || job.K <= 0 || job.K % kBlock || job.K > kMaxK || job.rows < 0 || c0 < 0 || c1 < c0)
    throw std::invalid_argument("cpu_gate_up: unsupported job");
  if (c0 == c1 || job.rows == 0) return;
  isa = std::min(isa, cpu_gate_up_isa());
#ifdef FLYX_GU_X86
  if (isa >= CpuIsa::avx2) return rows_simd(job, c0, c1, stride, isa);
#endif
  const int units = job.K / 32, blocks = job.K / kBlock;
  alignas(64) int8_t codes[kMaxK + 64];
  alignas(64) float f0[kMaxUnits], f1[kMaxUnits];
  for (int n = c0; n < c1; ++n) {
    decode_row(job.dtype, job.payload + size_t(n) * blocks * stride, job.scales + size_t(n) * blocks, job.K, codes,
               f0, f1);
    rows_scalar(job, codes, f0, f1, units, n);
  }
}

}  // namespace flyx::cuda
