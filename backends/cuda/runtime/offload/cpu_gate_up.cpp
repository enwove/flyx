// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rounds' gate|up of a cold expert on the CPU with the GPU's bits (cpu_gate_up.h).  A weight row is decoded once
// into its 8-bit codes and its groups' factors exactly as the GPU's unit_codes and unit_factors give them
// (gemm_blocks_types.cuh: ggml's codebook magnitudes, their signs, and 0.125 d (2 s + 1) or 0.25 d (2 s + 1)), then
// every input row takes the integer products of its groups, the 32 lanes' fused multiply-adds in ascending K, and the
// warp's tree of sums.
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
#define FLYX_GU_AVX2
#define FLYX_GU_VNNI
#else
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
// The products' sums of four groups' 8 lanes (lane k: weights 4 k .. 4 k + 3): [sums of weights 0..15 | 16..31].
FLYX_GU_AVX2 inline __m256i halves_of_four(__m256i a, __m256i b, __m256i c, __m256i d) {
  return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

// The lanes' accumulation and tree with eight lanes a vector (lanes 8 q .. 8 q + 7 in acc[q]), after the integer
// sums: dot0 (and dot1) a group, padded with zeros to a whole number of 32 groups, as are dxf0 and dxf1.
FLYX_GU_AVX2 float lanes_avx2(const int* dot0, const int* dot1, const float* dxf0, const float* dxf1, int padded,
                              bool sub16) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (int j = 0; j < padded; j += kLanes)
    for (int q = 0; q < 4; ++q) {
      const int u = j + 8 * q;
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dot0 + u));
      acc[q] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_loadu_ps(dxf0 + u), acc[q]);
      if (sub16) {
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dot1 + u));
        acc[q] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b), _mm256_loadu_ps(dxf1 + u), acc[q]);
      }
    }
  for (int q = 0; q < 4; ++q) {
    acc[q] = _mm256_add_ps(acc[q], _mm256_permute_ps(acc[q], 0xB1));                // xor 1
    acc[q] = _mm256_add_ps(acc[q], _mm256_permute_ps(acc[q], 0x4E));                // xor 2
    acc[q] = _mm256_add_ps(acc[q], _mm256_permute2f128_ps(acc[q], acc[q], 0x01));  // xor 4
  }
  const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));  // xor 8, then 16
  return _mm256_cvtss_f32(sum);
}

// The integer sums of one row's groups: groups 4 at a time, the products by maddubs (or VNNI's dpbusd) of |code| and
// the input with the code's sign; every sum is exact, however it is formed.
FLYX_GU_VNNI void sums_vnni(const int8_t* codes, const int8_t* x, int units, int* dot0, int* dot1, bool sub16) {
  const __m512i zero = _mm512_setzero_si512();
  for (int u = 0; u < units; u += 4) {
    __m256i p[4];
    for (int t = 0; t < 4; t += 2) {
      if (u + t >= units) {
        p[t] = p[t + 1] = _mm256_setzero_si256();
        continue;
      }
      // A last odd group reads its own 32 bytes only (the inputs end there).
      const __mmask64 bytes = u + t + 1 < units ? ~__mmask64(0) : __mmask64(0xFFFFFFFFull);
      const __m512i c = _mm512_maskz_loadu_epi8(bytes, codes + 32 * (u + t));
      const __m512i v = _mm512_maskz_loadu_epi8(bytes, x + 32 * (u + t));
      const __m512i signed_v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
      const __m512i s = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(c), signed_v);
      p[t] = _mm512_castsi512_si256(s);
      p[t + 1] = u + t + 1 < units ? _mm512_extracti64x4_epi64(s, 1) : _mm256_setzero_si256();
    }
    const __m256i h = halves_of_four(p[0], p[1], p[2], p[3]);
    if (sub16) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot0 + u), _mm256_castsi256_si128(h));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot1 + u), _mm256_extracti128_si256(h, 1));
    } else {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot0 + u),
                       _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
  }
}

FLYX_GU_AVX2 void sums_avx2(const int8_t* codes, const int8_t* x, int units, int* dot0, int* dot1, bool sub16) {
  const __m256i ones = _mm256_set1_epi16(1);
  for (int u = 0; u < units; u += 4) {
    __m256i p[4];
    for (int t = 0; t < 4; ++t) {
      if (u + t >= units) {
        p[t] = _mm256_setzero_si256();
        continue;
      }
      const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + 32 * (u + t)));
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * (u + t)));
      p[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(c, c), _mm256_sign_epi8(v, c)), ones);
    }
    const __m256i h = halves_of_four(p[0], p[1], p[2], p[3]);
    if (sub16) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot0 + u), _mm256_castsi256_si128(h));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot1 + u), _mm256_extracti128_si256(h, 1));
    } else {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dot0 + u),
                       _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
  }
}

template <bool Vnni>
void rows_simd(const CpuGateUpJob& job, const int8_t* codes, const float* f0, const float* f1, int units, int column) {
  const bool sub16 = sixteen(job.dtype);
  const int padded = (units + kLanes - 1) / kLanes * kLanes;
  alignas(64) int dot0[kMaxUnits + 4], dot1[kMaxUnits + 4];
  alignas(64) float dxf0[kMaxUnits], dxf1[kMaxUnits];
  for (int r = 0; r < job.rows; ++r) {
    const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
    const int8_t* x = job.x + xr * job.K;
    const float* dx = job.dx + xr * units;
    if constexpr (Vnni) sums_vnni(codes, x, units, dot0, dot1, sub16);
    else sums_avx2(codes, x, units, dot0, dot1, sub16);
    for (int u = 0; u < units; ++u) {
      dxf0[u] = dx[u] * f0[u];
      dxf1[u] = dx[u] * f1[u];
    }
    for (int u = units; u < padded; ++u) dot0[u] = dot1[u] = 0, dxf0[u] = dxf1[u] = 0.f;
    job.out[size_t(job.out_rows ? job.out_rows[r] : r) * job.ld_out + column] =
        lanes_avx2(dot0, dot1, dxf0, dxf1, padded, sub16) * job.gain;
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
  isa = std::min(isa, cpu_gate_up_isa());
  const int units = job.K / 32, blocks = job.K / kBlock;
  alignas(64) int8_t codes[kMaxK + 64];
  alignas(64) float f0[kMaxUnits], f1[kMaxUnits];
  for (int n = c0; n < c1; ++n) {
    decode_row(job.dtype, job.payload + size_t(n) * blocks * stride, job.scales + size_t(n) * blocks, job.K, codes,
               f0, f1);
#ifdef FLYX_GU_X86
    if (isa == CpuIsa::avx512) {
      rows_simd<true>(job, codes, f0, f1, units, n);
      continue;
    }
    if (isa == CpuIsa::avx2) {
      rows_simd<false>(job, codes, f0, f1, units, n);
      continue;
    }
#endif
    rows_scalar(job, codes, f0, f1, units, n);
  }
}

}  // namespace flyx::cuda
