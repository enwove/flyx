// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU cold-expert path's NVFP4 and Q8_0 dots in llama.cpp's CPU arithmetic (expert_cpu_kernels, the default),
// as Basalt runs its RAM experts: each input row rounded to ggml's Q8_0 blocks, exact integer products of four values a
// lane, and float32 sums in the order of ggml's AVX-512 NVFP4 x Q8_0 dot and of its Q8_0 x Q8_0 dot.  The scalar
// functions define the bits; the AVX2 and AVX-512 kernels compute the same operations in the same order, for any
// number of input rows sharing a weight row's decode (docs/design/numerics.md, cold_expert_dot).
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FLYX_Q8_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_Q8_AVX2 __declspec(noinline)
#define FLYX_Q8_AVX_VNNI __declspec(noinline)
#define FLYX_Q8_512 __declspec(noinline)
#define FLYX_Q8_VNNI __declspec(noinline)
#define FLYX_Q8_IN2 __forceinline
#define FLYX_Q8_IN512 __forceinline
#if _MSC_VER >= 1930
#define FLYX_Q8_HAS_AVX_VNNI 1
#endif
#else
#define FLYX_Q8_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_Q8_AVX_VNNI __attribute__((target("avx2,fma,avxvnni")))
#define FLYX_Q8_512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq")))
#define FLYX_Q8_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq,avx512vnni")))
#define FLYX_Q8_IN2 inline __attribute__((target("avx2,fma"), always_inline))
#define FLYX_Q8_IN512 inline __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq"), always_inline))
#if (defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define FLYX_Q8_HAS_AVX_VNNI 1
#endif
#endif
#endif

namespace flyx::cuda {
using ops::ggml::kvalues_mxfp4;  // the e2m1 values doubled, as integers (ggml's kvalues_fp4)

namespace {
constexpr int kMaxTile = 8;  // input rows that share one decode of a weight block
// kvalues_mxfp4 shifted by +12 into [0, 24] unsigned: eliminates per-row sign negation in AVX-512 GPU-order dots.
alignas(16) constexpr uint8_t kFp4Biased[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

// NVFP4's e4m3 scale as ggml's dot reads it: half its value (the e2m1 codes are doubled), bit 7 ignored, 0x7F as
// zero.  Every entry is exact in float32.
const auto kHalfE4m3 = [] {
  std::array<float, 256> t{};
  for (int i = 0; i < 256; ++i) {
    const int v = i & 127, e = v >> 3, m = v & 7;
    t[size_t(i)] = v == 127 ? 0.f : e == 0 ? std::ldexp(float(m), -10) : std::ldexp(float(8 + m), e - 11);
  }
  return t;
}();

// The row's Q8_0 groups: m the largest magnitude of 32 values, d = m / 127 rounded to binary16 (kept as its float32
// value), q = the nearest integer (ties to even) of value * (127 / m).  ggml leaves non-finite inputs undefined: here
// a group whose largest magnitude is not finite is all zeros, and a NaN value quantizes to 0.
void quantize_group_scalar(const float* x, ColdQ8& out) {
  float m = 0.f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(x[i]);
    if (a > m) m = a;  // a NaN never wins
  }
  out = {};
  if (!(m > 0.f) || !std::isfinite(m)) return;
  out.d = cold_half_values()[ops::float_to_f16_bits(m / 127.f)];
  const float id = 127.f / m;
  for (int i = 0; i < 32; ++i) {
    const float v = x[i] * id;
    out.q[i] = std::isnan(v) ? int8_t(0) : int8_t(std::clamp(std::nearbyint(v), -128.f, 127.f));
  }
}

// Value j (0..15) of an NVFP4 block's group g: the low nibbles of bytes 8g..8g+7 are values 0..7, their high
// nibbles 8..15.
int nvfp4_code(const uint8_t* codes, int g, int j) {
  const uint8_t byte = codes[8 * g + (j & 7)];
  return j < 8 ? byte & 15 : byte >> 4;
}

// ggml's final reductions: 16 lanes add as (i, i + 8), then (i, i + 4), (i, i + 2) and (0, 1); 8 lanes from the second
// step on.
float tree16(const float* l) {
  float h[8], q[4];
  for (int i = 0; i < 8; ++i) h[i] = l[i] + l[i + 8];
  for (int i = 0; i < 4; ++i) q[i] = h[i] + h[i + 4];
  return (q[0] + q[2]) + (q[1] + q[3]);
}
float tree8(const float* l) {
  float q[4];
  for (int i = 0; i < 4; ++i) q[i] = l[i] + l[i + 4];
  return (q[0] + q[2]) + (q[1] + q[3]);
}

// NVFP4 (64-value blocks: four e4m3 scales, then 32 code bytes) against Q8_0 inputs.  Lane 4g + p of 16 takes, block by
// block, the exact integer sum of group g's values 4p..4p+3 times their inputs, as fmaf(input d * half scale, sum,
// lane); the lanes reduce by tree16.  This is ggml_vec_dot_nvfp4_q8_0's AVX-512 branch, operation for operation.
float nvfp4_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[16] = {};
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* block = row + size_t(b) * 36;
    for (int g = 0; g < 4; ++g) {
      const ColdQ8& in = x[2 * b + g / 2];
      const float scale = in.d * kHalfE4m3[block[g]];
      for (int p = 0; p < 4; ++p) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
          const int j = 4 * p + i;
          sum += kvalues_mxfp4[nvfp4_code(block + 4, g, j)] * in.q[16 * (g & 1) + j];
        }
        lane[4 * g + p] = std::fma(scale, float(sum), lane[4 * g + p]);
      }
    }
  }
  return tree16(lane);
}

// Q8_0 (32-value blocks: a binary16 scale, then 32 signed bytes) against Q8_0 inputs: lane l of 8 takes the exact sum of
// values 4l..4l+3 times their inputs as fmaf(weight d * input d, sum, lane), block by block; then tree8
// (ggml_vec_dot_q8_0_q8_0).
float q8_0_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[8] = {};
  for (int b = 0; b < cols / 32; ++b) {
    const uint8_t* block = row + size_t(b) * 34;
    uint16_t bits;
    std::memcpy(&bits, block, 2);
    const float scale = half[bits] * x[b].d;
    const auto* w = reinterpret_cast<const int8_t*>(block + 2);
    for (int l = 0; l < 8; ++l) {
      int sum = 0;
      for (int i = 0; i < 4; ++i) sum += int(w[4 * l + i]) * x[b].q[4 * l + i];
      lane[l] = std::fma(scale, float(sum), lane[l]);
    }
  }
  return tree8(lane);
}

template <float (*Dot)(const uint8_t*, const ColdQ8*, int), int M>
void scalar_tile(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  for (int r = 0; r < M; ++r) out[r] = Dot(row, in[r], cols);
}

// ---- The GPU's q8 rounds' order (expert_cpu_order=gpu) ------------------------------------------------------------
// The inputs are the GPU's 8-bit groups (prepare_cold_q8: d = m / 127, q = the nearest integer of value / d); lane u %
// 32 of a warp's 32 adds unit u's (32 values') exact integer sums in ascending K, NVFP4 as its two 16-value groups'
// fmaf(float(sum), d * (e4m3 / 2), lane) low group first, Q8_0 as one fmaf(float(sum), d * weight d, lane); then the
// lanes by xor 1, 2, 4, 8, 16, each lane adding its partner to itself: moe_dp4a_tile's operations (moe_blocks_nvfp4.cu,
// the Q8_0 block type), on the file's blocks.
float tree32(const float* l) {
  float v[32];
  std::copy(l, l + 32, v);
  for (int o = 1; o < 32; o <<= 1) {
    float t[32];
    for (int s = 0; s < 32; ++s) t[s] = v[s] + v[s ^ o];
    std::copy(t, t + 32, v);
  }
  return v[0];
}

// Unit u of an NVFP4 row: groups 2 (u % 2) and 2 (u % 2) + 1 of block u / 2.
void nvfp4_gpu_unit(const uint8_t* row, const ColdQ8& in, int u, float& lane) {
  const uint8_t* block = row + size_t(u / 2) * 36;
  for (int h = 0; h < 2; ++h) {
    const int g = 2 * (u % 2) + h;
    int sum = 0;
    for (int j = 0; j < 16; ++j) sum += kvalues_mxfp4[nvfp4_code(block + 4, g, j)] * in.q[16 * h + j];
    lane = std::fma(float(sum), in.d * kHalfE4m3[block[g]], lane);
  }
}
void q8_0_gpu_unit(const uint8_t* row, const ColdQ8& in, int u, float& lane) {
  const uint8_t* block = row + size_t(u) * 34;
  uint16_t bits;
  std::memcpy(&bits, block, 2);
  const auto* w = reinterpret_cast<const int8_t*>(block + 2);
  int sum = 0;
  for (int i = 0; i < 32; ++i) sum += int(w[i]) * in.q[i];
  lane = std::fma(float(sum), in.d * cold_half_values()[bits], lane);
}
template <bool Nv>
float gpu_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[32] = {};
  for (int u = 0; u < cols / 32; ++u) {
    if constexpr (Nv) nvfp4_gpu_unit(row, x[u], u, lane[u % 32]);
    else q8_0_gpu_unit(row, x[u], u, lane[u % 32]);
  }
  return tree32(lane);
}

// Plane-reading GPU-order scalar reference (identical bits to gpu_scalar): NVFP4 payload stores packed nibble pairs in
// value order (cols/2 bytes/row) and sanitized e4m3 scales (cols/16 bytes/row); Q8_0 payload stores signed int8 bytes
// (cols bytes/row) and binary16 scales ((cols/32)*2 bytes/row).
void nvfp4_gpu_plane_unit(const uint8_t* payload, const uint8_t* scales, const ColdQ8& in, int u, float& lane) {
  const uint8_t* q = payload + size_t(u) * 16;
  const uint8_t* sc = scales + size_t(u) * 2;
  for (int h = 0; h < 2; ++h) {
    int sum = 0;
    for (int i = 0; i < 8; ++i) {
      const uint8_t byte = q[8 * h + i];
      sum += kvalues_mxfp4[byte & 15] * in.q[16 * h + 2 * i];
      sum += kvalues_mxfp4[byte >> 4] * in.q[16 * h + 2 * i + 1];
    }
    lane = std::fma(float(sum), in.d * kHalfE4m3[sc[h]], lane);
  }
}
void q8_0_gpu_plane_unit(const uint8_t* payload, const uint8_t* scales, const ColdQ8& in, int u, float& lane) {
  const auto* w = reinterpret_cast<const int8_t*>(payload + size_t(u) * 32);
  uint16_t bits;
  std::memcpy(&bits, scales + size_t(u) * 2, 2);
  int sum = 0;
  for (int i = 0; i < 32; ++i) sum += int(w[i]) * in.q[i];
  lane = std::fma(float(sum), in.d * cold_half_values()[bits], lane);
}
template <bool Nv>
float gpu_plane_scalar(const uint8_t* payload, const uint8_t* scales, const ColdQ8* x, int cols) {
  float lane[32] = {};
  for (int u = 0; u < cols / 32; ++u) {
    if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, x[u], u, lane[u % 32]);
    else q8_0_gpu_plane_unit(payload, scales, x[u], u, lane[u % 32]);
  }
  return tree32(lane);
}
template <bool Nv>
void project_plane_scalar(const uint8_t* payload, size_t p_stride, const uint8_t* scales, size_t s_stride, int begin,
                          int end, const ActRows& x, float* out, size_t ld_out) {
  for (int r = 0; r < x.n_rows; ++r) {
    const ColdQ8* in = x.quant + size_t(x.slots[r] / x.divisor) * size_t(x.cols / 32);
    for (int j = begin; j < end; ++j)
      out[size_t(r) * ld_out + size_t(j - begin)] =
          x.gain * gpu_plane_scalar<Nv>(payload + size_t(j) * p_stride, scales + size_t(j) * s_stride, in, x.cols);
  }
}

#ifdef FLYX_Q8_X86
FLYX_Q8_AVX2 void quantize_avx2(const float* x, ColdQ8* out, int groups) {
  const float* half = cold_half_values();
  const __m256 sign = _mm256_set1_ps(-0.f);
  for (int g = 0; g < groups; ++g, x += 32) {
    __m256 v[4], m = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
      v[j] = _mm256_loadu_ps(x + 8 * j);
      m = _mm256_max_ps(_mm256_andnot_ps(sign, v[j]), m);  // a NaN magnitude selects m
    }
    __m128 p = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    p = _mm_max_ps(p, _mm_movehl_ps(p, p));
    p = _mm_max_ss(p, _mm_movehdup_ps(p));
    const float peak = _mm_cvtss_f32(p);
    ColdQ8& o = out[g];
    if (!(peak > 0.f) || !std::isfinite(peak)) {
      o = {};
      continue;
    }
    o.d = half[ops::float_to_f16_bits(peak / 127.f)];
    const __m256 id = _mm256_set1_ps(127.f / peak);
    for (int j = 0; j < 4; ++j) {
      __m256 t = _mm256_mul_ps(v[j], id);
      t = _mm256_and_ps(t, _mm256_cmp_ps(t, t, _CMP_ORD_Q));
      t = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      const __m256i i = _mm256_cvtps_epi32(t);
      const __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(o.q + 8 * j), _mm_packs_epi16(s, s));
    }
  }
}

FLYX_Q8_IN2 float tree8_avx2(__m256 v) {
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// Lanes 0..7 (groups 0 and 1) in lo, 8..15 (groups 2 and 3) in hi: tree16's first step is lo + hi.
template <int M>
FLYX_Q8_AVX2 void nvfp4_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  __m256 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* block = row + size_t(b) * 36;
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);  // [g0 g2], [g1 g3]
    const __m256i w01 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    const __m256i w23 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    const __m256i m01 = _mm256_abs_epi8(w01), m23 = _mm256_abs_epi8(w23);
    const __m256 s01 = _mm256_setr_m128(_mm_set1_ps(kHalfE4m3[block[0]]), _mm_set1_ps(kHalfE4m3[block[1]]));
    const __m256 s23 = _mm256_setr_m128(_mm_set1_ps(kHalfE4m3[block[2]]), _mm_set1_ps(kHalfE4m3[block[3]]));
    for (int r = 0; r < M; ++r) {
      const ColdQ8* y = in[r] + 2 * b;
      const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q));
      const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q));
      const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(m01, _mm256_sign_epi8(y0, w01)), ones);
      const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(m23, _mm256_sign_epi8(y1, w23)), ones);
      lo[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[0].d), s01), _mm256_cvtepi32_ps(p01), lo[r]);
      hi[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[1].d), s23), _mm256_cvtepi32_ps(p23), hi[r]);
    }
  }
  for (int r = 0; r < M; ++r) out[r] = tree8_avx2(_mm256_add_ps(lo[r], hi[r]));
}

// One Q8_0 block's eight lanes into acc (block b of the inputs).
template <int M>
FLYX_Q8_IN2 void q8_0_block_avx2(const uint8_t* block, const ColdQ8* const* in, int b, const float* half, __m256* acc) {
  uint16_t bits;
  std::memcpy(&bits, block, 2);
  const float dw = half[bits];
  const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
  const __m256i magnitude = _mm256_abs_epi8(w), ones = _mm256_set1_epi16(1);  // -128 reads as 128 unsigned: exact
  for (int r = 0; r < M; ++r) {
    const ColdQ8& y = in[r][b];
    const __m256i v = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.q)), w);
    const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, v), ones);
    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y.d), _mm256_cvtepi32_ps(sum), acc[r]);
  }
}

template <int M>
FLYX_Q8_AVX2 void q8_0_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const float* half = cold_half_values();
  __m256 acc[M];
  for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();
  for (int b = 0; b < cols / 32; ++b) q8_0_block_avx2<M>(row + size_t(b) * 34, in, b, half, acc);
  for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);
}

inline float q8_scale_f(const float* half, const uint8_t* b) {
  uint16_t bits;
  std::memcpy(&bits, b, 2);
  return half[bits];
}

// Pre-packed tile inputs for AVX2 GPU-order dots (4-unit spans): contiguous 32-byte aligned int8 activations, 16-byte
// aligned scales, and (for NVFP4) precomputed 12 * sum16 bias terms so inner loops avoid sign flips and spills.
struct ColdGpuAvx2Prep {
  static constexpr int kStackUnits = 128;  // cols <= 4096 on stack (covers Inkling 2304 / 1152 without heap alloc)
  alignas(32) int8_t xq_buf[kMaxTile * kStackUnits * 32];
  alignas(32) float d_buf[kMaxTile * kStackUnits];
  alignas(32) int32_t blo_buf[kMaxTile * kStackUnits];
  alignas(32) int32_t bhi_buf[kMaxTile * kStackUnits];
  std::vector<uint8_t> heap;
  const int8_t* xq[kMaxTile]{};
  const float* d[kMaxTile]{};
  const int32_t* blo[kMaxTile]{};
  const int32_t* bhi[kMaxTile]{};
  const ColdQ8* const* raw = nullptr;
  int cols = 0;

  FLYX_Q8_AVX2 void prepare(const ColdQ8* const* in, int n, int c, bool nv, bool bias_q8 = false) {
    raw = in;
    cols = c;
    const bool need_blo = nv || bias_q8;
    const int units = c / 32, spans4 = units / 4;
    int8_t* xq_base = xq_buf;
    float* d_base = d_buf;
    int32_t* blo_base = blo_buf;
    int32_t* bhi_base = bhi_buf;
    const size_t xq_stride = size_t((units * 32 + 31) & ~31);
    const size_t sl_stride = size_t((units + 7) & ~7);
    if (units > kStackUnits) {
      const size_t xq_bytes = size_t(n) * xq_stride;
      const size_t sl_bytes = size_t(n) * sl_stride * sizeof(float);
      heap.resize(xq_bytes + (nv ? 3 : need_blo ? 2 : 1) * sl_bytes + 32);
      const uintptr_t addr = (reinterpret_cast<uintptr_t>(heap.data()) + 31) & ~uintptr_t(31);
      uint8_t* p = reinterpret_cast<uint8_t*>(addr);
      xq_base = reinterpret_cast<int8_t*>(p);
      d_base = reinterpret_cast<float*>(p + xq_bytes);
      blo_base = need_blo ? reinterpret_cast<int32_t*>(p + xq_bytes + sl_bytes) : nullptr;
      bhi_base = nv ? reinterpret_cast<int32_t*>(p + xq_bytes + 2 * sl_bytes) : nullptr;
    }
    const __m256i ones_u8 = _mm256_set1_epi8(1), ones_i16 = _mm256_set1_epi16(1);
    for (int r = 0; r < n; ++r) {
      int8_t* xqr = xq_base + size_t(r) * xq_stride;
      float* dr = d_base + size_t(r) * sl_stride;
      int32_t* blr = blo_base ? blo_base + size_t(r) * sl_stride : nullptr;
      int32_t* bhr = bhi_base ? bhi_base + size_t(r) * sl_stride : nullptr;
      xq[r] = xqr;
      d[r] = dr;
      blo[r] = blr;
      bhi[r] = bhr;
      const ColdQ8* yr = in[r];
      for (int s = 0; s < spans4; ++s) {
        const int u0 = 4 * s;
        const ColdQ8* xu = yr + u0;
        __m256i p[4];
        for (int k = 0; k < 4; ++k) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[k].q));
          _mm256_store_si256(reinterpret_cast<__m256i*>(xqr + size_t(u0 + k) * 32), xv);
          if (need_blo) p[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xv), ones_i16);
        }
        _mm_store_ps(dr + u0, _mm_setr_ps(xu[0].d, xu[1].d, xu[2].d, xu[3].d));
        if (need_blo) {
          const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
          const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
          const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
          const __m128i lo = _mm256_castsi256_si128(sv), hi = _mm256_extracti128_si256(sv, 1);
          if (nv) {
            _mm_store_si128(reinterpret_cast<__m128i*>(blr + u0),
                            _mm_add_epi32(_mm_slli_epi32(lo, 3), _mm_slli_epi32(lo, 2)));
            _mm_store_si128(reinterpret_cast<__m128i*>(bhr + u0),
                            _mm_add_epi32(_mm_slli_epi32(hi, 3), _mm_slli_epi32(hi, 2)));
          } else {
            _mm_store_si128(reinterpret_cast<__m128i*>(blr + u0), _mm_slli_epi32(_mm_add_epi32(lo, hi), 7));
          }
        }
      }
    }
  }
};

FLYX_Q8_IN2 float tree32_avx2(const float* l) {
  const __m256 a0 = _mm256_load_ps(l), a1 = _mm256_load_ps(l + 8);
  const __m256 a2 = _mm256_load_ps(l + 16), a3 = _mm256_load_ps(l + 24);
  const __m256 q = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
  const __m128 r = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
  const __m128 s = _mm_add_ps(r, _mm_movehdup_ps(r));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
}

// The GPU order on AVX2 in 4-unit spans (zero tail on K = 1152 / 1408 / 2304 / 4352): NVFP4 decodes two 64-value blocks
// into 4 biased [0, 24] unsigned registers (no sign flip, no vpmaddubsw saturation since 2 * 24 * 128 = 6144 < 32767)
// and reduces groups via unpacks; Q8_0 keeps |w| * sign(q, w) in the same 4-unit span to stay within 16 YMM registers.
template <int M>
FLYX_Q8_AVX2 void nvfp4_gpu_avx2_prep(const uint8_t* row, const ColdGpuAvx2Prep& P, float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Biased)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const int units = P.cols / 32, spans4 = units / 4;
  alignas(32) float acc[M][32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const uint8_t* b0 = row + size_t(2 * s) * 36;
    const uint8_t* b1 = b0 + 36;
    __m256i wb[4];
    for (int bk = 0; bk < 2; ++bk) {
      const uint8_t* b = bk == 0 ? b0 : b1;
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
      const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
      const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);
      wb[2 * bk + 0] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
      wb[2 * bk + 1] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    }
    const __m128 v0 = _mm_setr_ps(kHalfE4m3[b0[0]], kHalfE4m3[b0[2]], kHalfE4m3[b1[0]], kHalfE4m3[b1[2]]);
    const __m128 v1 = _mm_setr_ps(kHalfE4m3[b0[1]], kHalfE4m3[b0[3]], kHalfE4m3[b1[1]], kHalfE4m3[b1[3]]);
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      const __m256i p0 =
          _mm256_madd_epi16(_mm256_maddubs_epi16(wb[0], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq))), ones);
      const __m256i p1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[1], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 32))), ones);
      const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
      const __m256i p2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[2], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 64))), ones);
      const __m256i p3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[3], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 96))), ones);
      const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
      const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
      const __m128i lo = _mm_sub_epi32(_mm256_castsi256_si128(sv),
                                       _mm_load_si128(reinterpret_cast<const __m128i*>(P.blo[r] + u0)));
      const __m128i hi = _mm_sub_epi32(_mm256_extracti128_si256(sv, 1),
                                       _mm_load_si128(reinterpret_cast<const __m128i*>(P.bhi[r] + u0)));
      const __m128 dv = _mm_load_ps(P.d[r] + u0);
      __m128 a = _mm_load_ps(acc[r] + slot);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(lo), _mm_mul_ps(dv, v0), a);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(hi), _mm_mul_ps(dv, v1), a);
      _mm_store_ps(acc[r] + slot, a);
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int u = 4 * spans4; u < units; ++u) nvfp4_gpu_unit(row, P.raw[r][u], u, acc[r][u % 32]);
    out[r] = tree32_avx2(acc[r]);
  }
}

template <int M>
FLYX_Q8_AVX2 void q8_0_gpu_avx2_prep(const uint8_t* row, const ColdGpuAvx2Prep& P, float* out) {
  const __m256i ones = _mm256_set1_epi16(1);
  const float* half = cold_half_values();
  const int units = P.cols / 32, spans4 = units / 4;
  alignas(32) float acc[M][32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const uint8_t* b = row + size_t(u0) * 34;
    __m256i w[4], m[4];
    for (int k = 0; k < 4; ++k) {
      w[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 34 + 2));
      m[k] = _mm256_abs_epi8(w[k]);
    }
    const __m128 v0 =
        _mm_setr_ps(q8_scale_f(half, b), q8_scale_f(half, b + 34), q8_scale_f(half, b + 68), q8_scale_f(half, b + 102));
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      const __m256i p0 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[0], _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq)), w[0])),
          ones);
      const __m256i p1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[1],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 32)), w[1])),
          ones);
      const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
      const __m256i p2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[2],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 64)), w[2])),
          ones);
      const __m256i p3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[3],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 96)), w[3])),
          ones);
      const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
      const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
      const __m128 dv = _mm_load_ps(P.d[r] + u0);
      __m128 a = _mm_load_ps(acc[r] + slot);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
      _mm_store_ps(acc[r] + slot, a);
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int u = 4 * spans4; u < units; ++u) q8_0_gpu_unit(row, P.raw[r][u], u, acc[r][u % 32]);
    out[r] = tree32_avx2(acc[r]);
  }
}

template <bool Nv>
FLYX_Q8_AVX2 float gpu_avx2_r1(const uint8_t* row, const ColdQ8* x, int cols) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const float* half = cold_half_values();
  const int units = cols / 32, spans4 = units / 4;
  alignas(32) float acc[32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const ColdQ8* xu = x + u0;
    __m256i p[4];
    __m128 v0, v1;
    if constexpr (Nv) {
      const uint8_t* b0 = row + size_t(2 * s) * 36;
      const uint8_t* b1 = b0 + 36;
      for (int bk = 0; bk < 2; ++bk) {
        const uint8_t* b = bk == 0 ? b0 : b1;
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
        const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);
        const __m256i w0 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
        const __m256i w1 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk].q));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk + 1].q));
        p[2 * bk] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0)), ones);
        p[2 * bk + 1] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1)), ones);
      }
      v0 = _mm_setr_ps(kHalfE4m3[b0[0]], kHalfE4m3[b0[2]], kHalfE4m3[b1[0]], kHalfE4m3[b1[2]]);
      v1 = _mm_setr_ps(kHalfE4m3[b0[1]], kHalfE4m3[b0[3]], kHalfE4m3[b1[1]], kHalfE4m3[b1[3]]);
    } else {
      const uint8_t* b = row + size_t(u0) * 34;
      for (int k = 0; k < 4; ++k) {
        const __m256i wk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 34 + 2));
        const __m256i xk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[k].q));
        p[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wk), _mm256_sign_epi8(xk, wk)), ones);
      }
      v0 = _mm_setr_ps(q8_scale_f(half, b), q8_scale_f(half, b + 34), q8_scale_f(half, b + 68),
                       q8_scale_f(half, b + 102));
      v1 = _mm_setzero_ps();
    }
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
    const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    const __m128 dv = _mm_setr_ps(xu[0].d, xu[1].d, xu[2].d, xu[3].d);
    __m128 a = _mm_load_ps(acc + slot);
    if constexpr (Nv) {
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_castsi256_si128(sv)), _mm_mul_ps(dv, v0), a);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_extracti128_si256(sv, 1)), _mm_mul_ps(dv, v1), a);
    } else {
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
    }
    _mm_store_ps(acc + slot, a);
  }
  for (int u = 4 * spans4; u < units; ++u) {
    if constexpr (Nv) nvfp4_gpu_unit(row, x[u], u, acc[u % 32]);
    else q8_0_gpu_unit(row, x[u], u, acc[u % 32]);
  }
  return tree32_avx2(acc);
}

using PrepTileAvx2 = void (*)(const uint8_t*, const ColdGpuAvx2Prep&, float*);
template <template <int> class K>
constexpr std::array<PrepTileAvx2, kMaxTile> prep_tiles_avx2() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
template <int M> struct NvfpGpuAvx2Prep { static constexpr PrepTileAvx2 f = nvfp4_gpu_avx2_prep<M>; };
template <int M> struct Q80GpuAvx2Prep { static constexpr PrepTileAvx2 f = q8_0_gpu_avx2_prep<M>; };
constexpr auto kNvfpGpuAvx2Prep = prep_tiles_avx2<NvfpGpuAvx2Prep>();
constexpr auto kQ80GpuAvx2Prep = prep_tiles_avx2<Q80GpuAvx2Prep>();

template <const std::array<PrepTileAvx2, kMaxTile>& T, bool Nv, QuantDot R1>
void project_tiles_prep_avx2(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                             size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  ColdGpuAvx2Prep prep;
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    if constexpr (!Nv) {
      if (n == 1) {
        for (int j = begin; j < end; ++j)
          out[size_t(r) * ld_out + size_t(j - begin)] = x.gain * R1(weights + size_t(j) * stride, in[0], x.cols);
        continue;
      }
    }
    prep.prepare(in, n, x.cols, Nv);
    const PrepTileAvx2 tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(weights + size_t(j) * stride, prep, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

template <const std::array<PrepTileAvx2, kMaxTile>& T, bool Nv, QuantDot R1>
QuantDot pick_prep_avx2(ExpertKernel* shared) {
  if (shared) *shared = project_tiles_prep_avx2<T, Nv, R1>;
  return R1;
}

// Plane-reading GPU-order dots on AVX2 (4-unit spans): NVFP4 reads contiguous packed value-order nibble pairs and
// sanitized e4m3 scales from the bank planes; Q8_0 reads contiguous int8 payloads and binary16 scales.
template <int M>
FLYX_Q8_AVX2 void nvfp4_gpu_plane_avx2_prep(const uint8_t* payload, const uint8_t* scales, const ColdGpuAvx2Prep& P,
                                            float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Biased)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const int units = P.cols / 32, spans4 = units / 4;
  alignas(32) float acc[M][32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const uint8_t* qp = payload + size_t(u0) * 16;
    const uint8_t* sp = scales + size_t(u0) * 2;
    __m256i wb[4];
    for (int bk = 0; bk < 2; ++bk) {
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * bk));
      const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
      const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
      wb[2 * bk + 0] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
      wb[2 * bk + 1] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    }
    const __m128 v0 = _mm_setr_ps(kHalfE4m3[sp[0]], kHalfE4m3[sp[2]], kHalfE4m3[sp[4]], kHalfE4m3[sp[6]]);
    const __m128 v1 = _mm_setr_ps(kHalfE4m3[sp[1]], kHalfE4m3[sp[3]], kHalfE4m3[sp[5]], kHalfE4m3[sp[7]]);
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      const __m256i p0 =
          _mm256_madd_epi16(_mm256_maddubs_epi16(wb[0], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq))), ones);
      const __m256i p1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[1], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 32))), ones);
      const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
      const __m256i p2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[2], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 64))), ones);
      const __m256i p3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(wb[3], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 96))), ones);
      const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
      const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
      const __m128i lo = _mm_sub_epi32(_mm256_castsi256_si128(sv),
                                       _mm_load_si128(reinterpret_cast<const __m128i*>(P.blo[r] + u0)));
      const __m128i hi = _mm_sub_epi32(_mm256_extracti128_si256(sv, 1),
                                       _mm_load_si128(reinterpret_cast<const __m128i*>(P.bhi[r] + u0)));
      const __m128 dv = _mm_load_ps(P.d[r] + u0);
      __m128 a = _mm_load_ps(acc[r] + slot);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(lo), _mm_mul_ps(dv, v0), a);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(hi), _mm_mul_ps(dv, v1), a);
      _mm_store_ps(acc[r] + slot, a);
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int u = 4 * spans4; u < units; ++u) nvfp4_gpu_plane_unit(payload, scales, P.raw[r][u], u, acc[r][u % 32]);
    out[r] = tree32_avx2(acc[r]);
  }
}

template <int M>
FLYX_Q8_AVX2 void q8_0_gpu_plane_avx2_prep(const uint8_t* payload, const uint8_t* scales, const ColdGpuAvx2Prep& P,
                                           float* out) {
  const __m256i ones = _mm256_set1_epi16(1);
  const float* half = cold_half_values();
  const int units = P.cols / 32, spans4 = units / 4;
  alignas(32) float acc[M][32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const uint8_t* qp = payload + size_t(u0) * 32;
    const uint8_t* sp = scales + size_t(u0) * 2;
    __m256i w[4], m[4];
    for (int k = 0; k < 4; ++k) {
      w[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * k));
      m[k] = _mm256_abs_epi8(w[k]);
    }
    const __m128 v0 =
        _mm_setr_ps(q8_scale_f(half, sp), q8_scale_f(half, sp + 2), q8_scale_f(half, sp + 4), q8_scale_f(half, sp + 6));
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      const __m256i p0 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[0], _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq)), w[0])),
          ones);
      const __m256i p1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[1],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 32)), w[1])),
          ones);
      const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
      const __m256i p2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[2],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 64)), w[2])),
          ones);
      const __m256i p3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(m[3],
                               _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 96)), w[3])),
          ones);
      const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
      const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
      const __m128 dv = _mm_load_ps(P.d[r] + u0);
      __m128 a = _mm_load_ps(acc[r] + slot);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
      _mm_store_ps(acc[r] + slot, a);
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int u = 4 * spans4; u < units; ++u) q8_0_gpu_plane_unit(payload, scales, P.raw[r][u], u, acc[r][u % 32]);
    out[r] = tree32_avx2(acc[r]);
  }
}

template <bool Nv>
FLYX_Q8_AVX2 float gpu_plane_avx2_r1(const uint8_t* payload, const uint8_t* scales, const ColdQ8* x, int cols) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const float* half = cold_half_values();
  const int units = cols / 32, spans4 = units / 4;
  alignas(32) float acc[32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const ColdQ8* xu = x + u0;
    const uint8_t* sp = scales + size_t(u0) * 2;
    __m256i p[4];
    __m128 v0, v1;
    if constexpr (Nv) {
      const uint8_t* qp = payload + size_t(u0) * 16;
      for (int bk = 0; bk < 2; ++bk) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * bk));
        const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
        const __m256i w0 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
        const __m256i w1 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk].q));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk + 1].q));
        p[2 * bk] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0)), ones);
        p[2 * bk + 1] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1)), ones);
      }
      v0 = _mm_setr_ps(kHalfE4m3[sp[0]], kHalfE4m3[sp[2]], kHalfE4m3[sp[4]], kHalfE4m3[sp[6]]);
      v1 = _mm_setr_ps(kHalfE4m3[sp[1]], kHalfE4m3[sp[3]], kHalfE4m3[sp[5]], kHalfE4m3[sp[7]]);
    } else {
      const uint8_t* qp = payload + size_t(u0) * 32;
      for (int k = 0; k < 4; ++k) {
        const __m256i wk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * k));
        const __m256i xk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[k].q));
        p[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wk), _mm256_sign_epi8(xk, wk)), ones);
      }
      v0 = _mm_setr_ps(q8_scale_f(half, sp), q8_scale_f(half, sp + 2), q8_scale_f(half, sp + 4),
                       q8_scale_f(half, sp + 6));
      v1 = _mm_setzero_ps();
    }
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
    const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    const __m128 dv = _mm_setr_ps(xu[0].d, xu[1].d, xu[2].d, xu[3].d);
    __m128 a = _mm_load_ps(acc + slot);
    if constexpr (Nv) {
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_castsi256_si128(sv)), _mm_mul_ps(dv, v0), a);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_extracti128_si256(sv, 1)), _mm_mul_ps(dv, v1), a);
    } else {
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
    }
    _mm_store_ps(acc + slot, a);
  }
  for (int u = 4 * spans4; u < units; ++u) {
    if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, x[u], u, acc[u % 32]);
    else q8_0_gpu_plane_unit(payload, scales, x[u], u, acc[u % 32]);
  }
  return tree32_avx2(acc);
}

#ifdef FLYX_Q8_HAS_AVX_VNNI
// VEX-encoded AVX-VNNI (256-bit vpdpbusd, no AVX-512 required): biased unsigned weights (+12 for NVFP4, ^0x80 for
// Q8_0) eliminate abs/sign and replace vpmaddubsw + vpmaddwd with a single vpdpbusd.
template <bool Nv, int M>
FLYX_Q8_AVX_VNNI void gpu_plane_avx_vnni_prep(const uint8_t* payload, const uint8_t* scales, const ColdGpuAvx2Prep& P,
                                              float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Biased)));
  const __m256i signbit = _mm256_set1_epi8(static_cast<char>(0x80));
  const __m256i nibble = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
  const float* half = cold_half_values();
  const int units = P.cols / 32, spans4 = units / 4;
  alignas(32) float acc[M][32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const uint8_t* sp = scales + size_t(u0) * 2;
    __m256i wu[4];
    __m128 v0, v1;
    if constexpr (Nv) {
      const uint8_t* qp = payload + size_t(u0) * 16;
      for (int bk = 0; bk < 2; ++bk) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * bk));
        const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
        wu[2 * bk + 0] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
        wu[2 * bk + 1] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
      }
      v0 = _mm_setr_ps(kHalfE4m3[sp[0]], kHalfE4m3[sp[2]], kHalfE4m3[sp[4]], kHalfE4m3[sp[6]]);
      v1 = _mm_setr_ps(kHalfE4m3[sp[1]], kHalfE4m3[sp[3]], kHalfE4m3[sp[5]], kHalfE4m3[sp[7]]);
    } else {
      const uint8_t* qp = payload + size_t(u0) * 32;
      for (int k = 0; k < 4; ++k)
        wu[k] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * k)), signbit);
      v0 = _mm_setr_ps(q8_scale_f(half, sp), q8_scale_f(half, sp + 2), q8_scale_f(half, sp + 4),
                       q8_scale_f(half, sp + 6));
      v1 = _mm_setzero_ps();
    }
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      const __m256i p0 = _mm256_dpbusd_avx_epi32(zero, wu[0], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq)));
      const __m256i p1 =
          _mm256_dpbusd_avx_epi32(zero, wu[1], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 32)));
      const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
      const __m256i p2 =
          _mm256_dpbusd_avx_epi32(zero, wu[2], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 64)));
      const __m256i p3 =
          _mm256_dpbusd_avx_epi32(zero, wu[3], _mm256_load_si256(reinterpret_cast<const __m256i*>(xq + 96)));
      const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
      const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
      const __m128 dv = _mm_load_ps(P.d[r] + u0);
      __m128 a = _mm_load_ps(acc[r] + slot);
      if constexpr (Nv) {
        const __m128i lo = _mm_sub_epi32(_mm256_castsi256_si128(sv),
                                         _mm_load_si128(reinterpret_cast<const __m128i*>(P.blo[r] + u0)));
        const __m128i hi = _mm_sub_epi32(_mm256_extracti128_si256(sv, 1),
                                         _mm_load_si128(reinterpret_cast<const __m128i*>(P.bhi[r] + u0)));
        a = _mm_fmadd_ps(_mm_cvtepi32_ps(lo), _mm_mul_ps(dv, v0), a);
        a = _mm_fmadd_ps(_mm_cvtepi32_ps(hi), _mm_mul_ps(dv, v1), a);
      } else {
        const __m128i sum4 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1)),
                                           _mm_load_si128(reinterpret_cast<const __m128i*>(P.blo[r] + u0)));
        a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
      }
      _mm_store_ps(acc[r] + slot, a);
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int u = 4 * spans4; u < units; ++u) {
      if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, P.raw[r][u], u, acc[r][u % 32]);
      else q8_0_gpu_plane_unit(payload, scales, P.raw[r][u], u, acc[r][u % 32]);
    }
    out[r] = tree32_avx2(acc[r]);
  }
}

template <bool Nv>
FLYX_Q8_AVX_VNNI float gpu_plane_avx_vnni_r1(const uint8_t* payload, const uint8_t* scales, const ColdQ8* x, int cols) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
  const float* half = cold_half_values();
  const int units = cols / 32, spans4 = units / 4;
  alignas(32) float acc[32] = {};
  for (int s = 0; s < spans4; ++s) {
    const int u0 = 4 * s, slot = 4 * (s & 7);
    const ColdQ8* xu = x + u0;
    const uint8_t* sp = scales + size_t(u0) * 2;
    __m256i p[4];
    __m128 v0, v1;
    if constexpr (Nv) {
      const uint8_t* qp = payload + size_t(u0) * 16;
      for (int bk = 0; bk < 2; ++bk) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * bk));
        const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
        const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
        const __m256i w0 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
        const __m256i w1 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk].q));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * bk + 1].q));
        p[2 * bk] = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0));
        p[2 * bk + 1] = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1));
      }
      v0 = _mm_setr_ps(kHalfE4m3[sp[0]], kHalfE4m3[sp[2]], kHalfE4m3[sp[4]], kHalfE4m3[sp[6]]);
      v1 = _mm_setr_ps(kHalfE4m3[sp[1]], kHalfE4m3[sp[3]], kHalfE4m3[sp[5]], kHalfE4m3[sp[7]]);
    } else {
      const uint8_t* qp = payload + size_t(u0) * 32;
      for (int k = 0; k < 4; ++k) {
        const __m256i wk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32 * k));
        const __m256i xk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[k].q));
        p[k] = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(wk), _mm256_sign_epi8(xk, wk));
      }
      v0 = _mm_setr_ps(q8_scale_f(half, sp), q8_scale_f(half, sp + 2), q8_scale_f(half, sp + 4),
                       q8_scale_f(half, sp + 6));
      v1 = _mm_setzero_ps();
    }
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
    const __m256i sv = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    const __m128 dv = _mm_setr_ps(xu[0].d, xu[1].d, xu[2].d, xu[3].d);
    __m128 a = _mm_load_ps(acc + slot);
    if constexpr (Nv) {
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_castsi256_si128(sv)), _mm_mul_ps(dv, v0), a);
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm256_extracti128_si256(sv, 1)), _mm_mul_ps(dv, v1), a);
    } else {
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
      a = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(dv, v0), a);
    }
    _mm_store_ps(acc + slot, a);
  }
  for (int u = 4 * spans4; u < units; ++u) {
    if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, x[u], u, acc[u % 32]);
    else q8_0_gpu_plane_unit(payload, scales, x[u], u, acc[u % 32]);
  }
  return tree32_avx2(acc);
}
#endif

using PlanePrepTileAvx2 = void (*)(const uint8_t*, const uint8_t*, const ColdGpuAvx2Prep&, float*);
template <template <int> class K>
constexpr std::array<PlanePrepTileAvx2, kMaxTile> plane_prep_tiles_avx2() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
template <int M> struct NvfpGpuPlaneAvx2Prep { static constexpr PlanePrepTileAvx2 f = nvfp4_gpu_plane_avx2_prep<M>; };
template <int M> struct Q80GpuPlaneAvx2Prep { static constexpr PlanePrepTileAvx2 f = q8_0_gpu_plane_avx2_prep<M>; };
constexpr auto kNvfpGpuPlaneAvx2Prep = plane_prep_tiles_avx2<NvfpGpuPlaneAvx2Prep>();
constexpr auto kQ80GpuPlaneAvx2Prep = plane_prep_tiles_avx2<Q80GpuPlaneAvx2Prep>();
#ifdef FLYX_Q8_HAS_AVX_VNNI
template <int M> struct NvfpGpuPlaneAvxVnniPrep { static constexpr PlanePrepTileAvx2 f = gpu_plane_avx_vnni_prep<true, M>; };
template <int M> struct Q80GpuPlaneAvxVnniPrep { static constexpr PlanePrepTileAvx2 f = gpu_plane_avx_vnni_prep<false, M>; };
constexpr auto kNvfpGpuPlaneAvxVnniPrep = plane_prep_tiles_avx2<NvfpGpuPlaneAvxVnniPrep>();
constexpr auto kQ80GpuPlaneAvxVnniPrep = plane_prep_tiles_avx2<Q80GpuPlaneAvxVnniPrep>();
#endif

template <const std::array<PlanePrepTileAvx2, kMaxTile>& T, bool Nv, bool BiasQ8, PlaneQuantDot R1>
void project_plane_tiles_prep_avx2(const uint8_t* payload, size_t p_stride, const uint8_t* scales, size_t s_stride,
                                   int begin, int end, const ActRows& x, float* out, size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  ColdGpuAvx2Prep prep;
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    if (n == 1 && end - begin < 8) {
      for (int j = begin; j < end; ++j)
        out[size_t(r) * ld_out + size_t(j - begin)] =
            x.gain * R1(payload + size_t(j) * p_stride, scales + size_t(j) * s_stride, in[0], x.cols);
      continue;
    }
    prep.prepare(in, n, x.cols, Nv, BiasQ8);
    const PlanePrepTileAvx2 tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(payload + size_t(j) * p_stride, scales + size_t(j) * s_stride, prep, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

template <const std::array<PlanePrepTileAvx2, kMaxTile>& T, bool Nv, bool BiasQ8, PlaneQuantDot R1>
PlaneQuantDot pick_plane_prep_avx2(PlaneExpertKernel* shared) {
  if (shared) *shared = project_plane_tiles_prep_avx2<T, Nv, BiasQ8, R1>;
  return R1;
}

FLYX_Q8_IN512 float tree16_512(__m512 v) {
  const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// The four groups' 16 bytes each in one register, group g in 128-bit lane g: the 16-lane order itself.  The exact
// sums of four products a lane come from vpdpbusd (VNNI) or from vpmaddubsw and vpmaddwd (|code| at most 12 and |input|
// at most 127: no pair saturates).  GCC and Clang inline an intrinsic only into a function built for its instruction
// set, so each body is written once and compiled for both.
#define FLYX_Q8_SUM_BW(m, s) _mm512_madd_epi16(_mm512_maddubs_epi16(m, s), _mm512_set1_epi16(1))
#define FLYX_Q8_SUM_VNNI(m, s) _mm512_dpbusd_epi32(_mm512_setzero_si512(), m, s)
#define FLYX_Q8_NVFP4_512(NAME, TARGET, SUM)                                                                         \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                               \
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));  \
    const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);                          \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    __m512 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm512_setzero_ps();                                                          \
    for (int b = 0; b < cols / 64; ++b) {                                                                              \
      const uint8_t* block = row + size_t(b) * 36;                                                                     \
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));                               \
      const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);      \
      const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high); /* [g0 g2] [g1 g3] */ \
      const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),         \
                                               _mm256_permute2x128_si256(a, c, 0x31), 1);                              \
      const __m512i w = _mm512_shuffle_epi8(table, codes);                                                             \
      const __m512i magnitude = _mm512_abs_epi8(w);                                                                    \
      const __mmask64 negative = _mm512_movepi8_mask(w);                                                               \
      const __m128 s4 =                                                                                                \
          _mm_setr_ps(kHalfE4m3[block[0]], kHalfE4m3[block[1]], kHalfE4m3[block[2]], kHalfE4m3[block[3]]);            \
      const __m512 scales = _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(s4));                                  \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + 2 * b;                                                                               \
        const __m512i v = _mm512_inserti64x4(                                                                          \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q))),                      \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q)), 1);                                          \
        const __m512i sum = SUM(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v));                                \
        const __m512 d = _mm512_insertf32x8(_mm512_set1_ps(y[0].d), _mm256_set1_ps(y[1].d), 1);                       \
        acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(d, scales), _mm512_cvtepi32_ps(sum), acc[r]);                           \
      }                                                                                                                \
    }                                                                                                                  \
    for (int r = 0; r < M; ++r) out[r] = tree16_512(acc[r]);                                                           \
  }

// Two Q8_0 blocks a 512-bit product; each block's eight lanes then add into the one 8-lane sum in block order.
#define FLYX_Q8_Q80_512(NAME, TARGET, SUM)                                                                           \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                               \
    const float* half = cold_half_values();                                                                            \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    __m256 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();                                                          \
    const int blocks = cols / 32;                                                                                      \
    int b = 0;                                                                                                         \
    for (; b + 2 <= blocks; b += 2) {                                                                                  \
      const uint8_t* b0 = row + size_t(b) * 34;                                                                        \
      const uint8_t* b1 = b0 + 34;                                                                                     \
      uint16_t d0, d1;                                                                                                 \
      std::memcpy(&d0, b0, 2);                                                                                         \
      std::memcpy(&d1, b1, 2);                                                                                         \
      const float w0 = half[d0], w1 = half[d1];                                                                        \
      const __m512i w = _mm512_inserti64x4(                                                                            \
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                        \
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2)), 1);                                            \
      const __m512i magnitude = _mm512_abs_epi8(w); /* -128 reads as 128 unsigned: exact */                           \
      const __mmask64 negative = _mm512_movepi8_mask(w);                                                               \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + b;                                                                                   \
        const __m512i v = _mm512_inserti64x4(                                                                          \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q))),                      \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q)), 1);                                          \
        const __m512 f = _mm512_cvtepi32_ps(SUM(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v)));              \
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(w0 * y[0].d), _mm512_castps512_ps256(f), acc[r]);                      \
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(w1 * y[1].d), _mm512_extractf32x8_ps(f, 1), acc[r]);                   \
      }                                                                                                                \
    }                                                                                                                  \
    if (b < blocks) q8_0_block_avx2<M>(row + size_t(b) * 34, in, b, half, acc);                                       \
    for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);                                                           \
  }

FLYX_Q8_NVFP4_512(nvfp4_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_NVFP4_512(nvfp4_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_Q80_512(q8_0_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_Q80_512(q8_0_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)

// tree32 (xor 1, 2, 4, 8, 16) on two 16-lane accumulators holding lanes in [0,2,4,6, 1,3,5,7, 8,10,12,14, 9,11,13,15]
// and [16,18,...,31] order: explicit shuffles and adds so every compiler gives the same bits.
FLYX_Q8_IN512 float tree32_512_evodd(__m512 v0, __m512 v1) {
  const __m512 even = _mm512_shuffle_f32x4(v0, v1, 0x88);
  const __m512 odd = _mm512_shuffle_f32x4(v0, v1, 0xDD);
  const __m512 a = _mm512_add_ps(even, odd);
  const __m512 b = _mm512_add_ps(a, _mm512_movehdup_ps(a));
  const __m512 c = _mm512_add_ps(b, _mm512_permute_ps(b, 0x0E));
  const __m256 c_lo = _mm512_castps512_ps256(c), c_hi = _mm512_extractf32x8_ps(c, 1);
  const __m128 d0 = _mm_add_ss(_mm256_castps256_ps128(c_lo), _mm256_extractf128_ps(c_lo, 1));
  const __m128 d1 = _mm_add_ss(_mm256_castps256_ps128(c_hi), _mm256_extractf128_ps(c_hi, 1));
  return _mm_cvtss_f32(_mm_add_ss(d0, d1));
}

// Pre-packed tile inputs for AVX-512 GPU-order dots: contiguous 64-byte aligned int8 activations (one aligned load
// per pair of units), unit scales in slot order (eliminating per-row scalar store-to-load stalls), and precomputed
// bias terms (12 * sum16 for NVFP4, 128 * sum32 for Q8_0 VNNI) so inner loops need zero per-row sign flips or masks.
struct ColdGpu512Prep {
  static constexpr int kStackUnits = 128;  // cols <= 4096 on stack (covers Inkling 2304 / 1152 without heap alloc)
  static constexpr int kStackSlots = kStackUnits + 32;
  alignas(64) int8_t xq_buf[kMaxTile * kStackUnits * 32];
  alignas(64) float d_buf[kMaxTile * kStackSlots];
  alignas(64) int32_t blo_buf[kMaxTile * kStackSlots];
  alignas(64) int32_t bhi_buf[kMaxTile * kStackSlots];
  std::vector<uint8_t> heap;
  const int8_t* xq[kMaxTile]{};
  const float* d[kMaxTile]{};
  const int32_t* blo[kMaxTile]{};
  const int32_t* bhi[kMaxTile]{};
  const ColdQ8* const* raw = nullptr;
  int cols = 0;

  FLYX_Q8_512 void prepare(const ColdQ8* const* in, int n, int c, bool nv) {
    raw = in;
    cols = c;
    const int units = c / 32, spans16 = units / 16, rem = units - 16 * spans16;
    const int slots = 16 * spans16 + (rem >= 8 ? 16 : 0) + ((rem & 7) >= 4 ? 16 : 0);
    int8_t* xq_base = xq_buf;
    float* d_base = d_buf;
    int32_t* blo_base = blo_buf;
    int32_t* bhi_base = bhi_buf;
    const size_t xq_stride = size_t((units * 32 + 63) & ~63);
    const size_t sl_stride = size_t((slots + 15) & ~15);
    if (units > kStackUnits) {
      const size_t xq_bytes = size_t(n) * xq_stride;
      const size_t sl_bytes = size_t(n) * sl_stride * sizeof(float);
      heap.resize(xq_bytes + 3 * sl_bytes + 64);
      const uintptr_t addr = (reinterpret_cast<uintptr_t>(heap.data()) + 63) & ~uintptr_t(63);
      uint8_t* p = reinterpret_cast<uint8_t*>(addr);
      xq_base = reinterpret_cast<int8_t*>(p);
      d_base = reinterpret_cast<float*>(p + xq_bytes);
      blo_base = reinterpret_cast<int32_t*>(p + xq_bytes + sl_bytes);
      bhi_base = reinterpret_cast<int32_t*>(p + xq_bytes + 2 * sl_bytes);
    }
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const __m512i twelve = _mm512_set1_epi32(12);
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < n; ++r) {
      int8_t* xqr = xq_base + size_t(r) * xq_stride;
      float* dr = d_base + size_t(r) * sl_stride;
      int32_t* blr = blo_base + size_t(r) * sl_stride;
      int32_t* bhr = bhi_base + size_t(r) * sl_stride;
      xq[r] = xqr;
      d[r] = dr;
      blo[r] = blr;
      bhi[r] = bhr;
      const ColdQ8* yr = in[r];
      for (int s = 0; s < spans16; ++s) {
        const int u0 = 16 * s;
        const ColdQ8* xu = yr + u0;
        __m512i p[4];
        for (int k = 0; k < 4; ++k) {
          const __m512i xv = _mm512_inserti64x4(
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);
          _mm512_store_si512(reinterpret_cast<__m512i*>(xqr + size_t(u0) * 32 + 64 * k), xv);
          p[k] = FLYX_Q8_SUM_BW(ones_u8, xv);
        }
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        for (int k = 0; k < 4; ++k) {
          const __m512i xv = _mm512_inserti64x4(
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k].q))),
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k + 1].q)), 1);
          _mm512_store_si512(reinterpret_cast<__m512i*>(xqr + size_t(u0) * 32 + 256 + 64 * k), xv);
          p[k] = FLYX_Q8_SUM_BW(ones_u8, xv);
        }
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
        const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);
        const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d,
                                         xu[8].d, xu[10].d, xu[12].d, xu[14].d, xu[9].d, xu[11].d, xu[13].d, xu[15].d);
        _mm512_store_ps(dr + u0, dv);
        if (nv) {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + u0), _mm512_mullo_epi32(lo, twelve));
          _mm512_store_si512(reinterpret_cast<__m512i*>(bhr + u0), _mm512_mullo_epi32(hi, twelve));
        } else {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + u0), _mm512_slli_epi32(_mm512_add_epi32(lo, hi), 7));
        }
      }
      int tail_u = 16 * spans16, slot_off = 16 * spans16;
      if (units - tail_u >= 8) {
        const ColdQ8* xu = yr + tail_u;
        __m512i p[4];
        for (int k = 0; k < 4; ++k) {
          const __m512i xv = _mm512_inserti64x4(
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);
          _mm512_store_si512(reinterpret_cast<__m512i*>(xqr + size_t(tail_u) * 32 + 64 * k), xv);
          p[k] = FLYX_Q8_SUM_BW(ones_u8, xv);
        }
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
        const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d, 0.f,
                                         0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
        _mm512_store_ps(dr + slot_off, dv);
        if (nv) {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + slot_off), _mm512_mullo_epi32(lo, twelve));
          _mm512_store_si512(reinterpret_cast<__m512i*>(bhr + slot_off), _mm512_mullo_epi32(hi, twelve));
        } else {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + slot_off),
                             _mm512_slli_epi32(_mm512_add_epi32(lo, hi), 7));
        }
        tail_u += 8;
        slot_off += 16;
      }
      if (units - tail_u >= 4) {
        const ColdQ8* xu = yr + tail_u;
        __m512i p[2];
        for (int k = 0; k < 2; ++k) {
          const __m512i xv = _mm512_inserti64x4(
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);
          _mm512_store_si512(reinterpret_cast<__m512i*>(xqr + size_t(tail_u) * 32 + 64 * k), xv);
          p[k] = FLYX_Q8_SUM_BW(ones_u8, xv);
        }
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
        const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, 0.f, 0.f, xu[1].d, xu[3].d, 0.f, 0.f, xu[0].d, xu[2].d, 0.f,
                                         0.f, xu[1].d, xu[3].d, 0.f, 0.f);
        _mm512_store_ps(dr + slot_off, dv);
        if (nv) {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + slot_off), _mm512_mullo_epi32(lo, twelve));
          _mm512_store_si512(reinterpret_cast<__m512i*>(bhr + slot_off), _mm512_mullo_epi32(hi, twelve));
        } else {
          _mm512_store_si512(reinterpret_cast<__m512i*>(blr + slot_off),
                             _mm512_slli_epi32(_mm512_add_epi32(lo, hi), 7));
        }
      }
    }
  }
};

// The GPU order on AVX-512 with biased unsigned weights (NVFP4 BW/VNNI: +12 into [0,24], exact in both vpmaddubsw and
// vpdpbusd; Q8_0 VNNI: ^0x80 into [0,255], exact in vpdpbusd): zero k-registers, zero per-row sign negation, aligned
// 64-byte loads from ColdGpu512Prep, and register-built scale vectors.
#define FLYX_Q8_GPU_512_BIASED(NAME, TARGET, SUM)                                                                      \
  template <bool Nv, int M>                                                                                            \
  TARGET void NAME(const uint8_t* row, const ColdGpu512Prep& P, float* out) {                                          \
    const __m512i table = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Biased)));        \
    const __m512i signbit = _mm512_set1_epi8(static_cast<char>(0x80));                                                 \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    const float* half = cold_half_values();                                                                            \
    const int units = P.cols / 32, spans16 = units / 16;                                                               \
    __m512 acc[M][2];                                                                                                  \
    for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();                                           \
    for (int s = 0; s < spans16; ++s) {                                                                                \
      const int u0 = 16 * s;                                                                                           \
      __m512i wu[8];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 8; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          wu[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));                                      \
        }                                                                                                              \
        v0 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 0]], kHalfE4m3[b[1 * 36 + 0]], kHalfE4m3[b[2 * 36 + 0]],              \
                            kHalfE4m3[b[3 * 36 + 0]], kHalfE4m3[b[0 * 36 + 2]], kHalfE4m3[b[1 * 36 + 2]],              \
                            kHalfE4m3[b[2 * 36 + 2]], kHalfE4m3[b[3 * 36 + 2]], kHalfE4m3[b[4 * 36 + 0]],              \
                            kHalfE4m3[b[5 * 36 + 0]], kHalfE4m3[b[6 * 36 + 0]], kHalfE4m3[b[7 * 36 + 0]],              \
                            kHalfE4m3[b[4 * 36 + 2]], kHalfE4m3[b[5 * 36 + 2]], kHalfE4m3[b[6 * 36 + 2]],              \
                            kHalfE4m3[b[7 * 36 + 2]]);                                                                 \
        v1 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 1]], kHalfE4m3[b[1 * 36 + 1]], kHalfE4m3[b[2 * 36 + 1]],              \
                            kHalfE4m3[b[3 * 36 + 1]], kHalfE4m3[b[0 * 36 + 3]], kHalfE4m3[b[1 * 36 + 3]],              \
                            kHalfE4m3[b[2 * 36 + 3]], kHalfE4m3[b[3 * 36 + 3]], kHalfE4m3[b[4 * 36 + 1]],              \
                            kHalfE4m3[b[5 * 36 + 1]], kHalfE4m3[b[6 * 36 + 1]], kHalfE4m3[b[7 * 36 + 1]],              \
                            kHalfE4m3[b[4 * 36 + 3]], kHalfE4m3[b[5 * 36 + 3]], kHalfE4m3[b[6 * 36 + 3]],              \
                            kHalfE4m3[b[7 * 36 + 3]]);                                                                 \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 8; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          wu[k] = _mm512_xor_si512(w, signbit);                                                                        \
        }                                                                                                              \
        v0 = _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),  \
                            q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),  \
                            q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), q8_scale_f(half, b + 8 * 34),  \
                            q8_scale_f(half, b + 10 * 34), q8_scale_f(half, b + 12 * 34),                              \
                            q8_scale_f(half, b + 14 * 34), q8_scale_f(half, b + 9 * 34), q8_scale_f(half, b + 11 * 34),\
                            q8_scale_f(half, b + 13 * 34), q8_scale_f(half, b + 15 * 34));                             \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[4];                                                                                                  \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));         \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[4 + k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 256 + 64 * k)));               \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));         \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + u0);                                                                 \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + u0));                         \
        __m512& lane = acc[r][s & 1];                                                                                  \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + u0));                       \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane);           \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane);           \
        } else {                                                                                                       \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),                   \
                                 _mm512_mul_ps(dv, v0), lane);                                                         \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
    int tail_u = 16 * spans16, slot_off = 16 * spans16;                                                                \
    if (units - tail_u >= 8) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      __m512i wu[4];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          wu[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));                                      \
        }                                                                                                              \
        v0 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 0]], kHalfE4m3[b[1 * 36 + 0]], kHalfE4m3[b[2 * 36 + 0]],              \
                            kHalfE4m3[b[3 * 36 + 0]], kHalfE4m3[b[0 * 36 + 2]], kHalfE4m3[b[1 * 36 + 2]],              \
                            kHalfE4m3[b[2 * 36 + 2]], kHalfE4m3[b[3 * 36 + 2]], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,     \
                            0.f);                                                                                      \
        v1 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 1]], kHalfE4m3[b[1 * 36 + 1]], kHalfE4m3[b[2 * 36 + 1]],              \
                            kHalfE4m3[b[3 * 36 + 1]], kHalfE4m3[b[0 * 36 + 3]], kHalfE4m3[b[1 * 36 + 3]],              \
                            kHalfE4m3[b[2 * 36 + 3]], kHalfE4m3[b[3 * 36 + 3]], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,     \
                            0.f);                                                                                      \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          wu[k] = _mm512_xor_si512(w, signbit);                                                                        \
        }                                                                                                              \
        v0 = _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),  \
                            q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),  \
                            q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,  \
                            0.f, 0.f);                                                                                 \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      constexpr __mmask16 kLow8 = 0x00FF;                                                                              \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[4];                                                                                                  \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));         \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);                                                           \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + slot_off));                   \
        __m512& lane = acc[r][spans16 & 1];                                                                            \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + slot_off));                 \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane,      \
                                       kLow8);                                                                         \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane,      \
                                       kLow8);                                                                         \
        } else {                                                                                                       \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),             \
                                       _mm512_mul_ps(dv, v0), lane, kLow8);                                            \
        }                                                                                                              \
      }                                                                                                                \
      tail_u += 8;                                                                                                     \
      slot_off += 16;                                                                                                  \
    }                                                                                                                  \
    if (units - tail_u >= 4) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      __m512i wu[2];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          wu[k] = _mm512_shuffle_epi8(table, _mm512_shuffle_i32x4(ac, ac, 0xD8));                                      \
        }                                                                                                              \
        const float s00 = kHalfE4m3[b[0]], s10 = kHalfE4m3[b[36]], s02 = kHalfE4m3[b[2]], s12 = kHalfE4m3[b[38]];      \
        const float s01 = kHalfE4m3[b[1]], s11 = kHalfE4m3[b[37]], s03 = kHalfE4m3[b[3]], s13 = kHalfE4m3[b[39]];      \
        v0 = _mm512_setr_ps(s00, s10, 0.f, 0.f, s02, s12, 0.f, 0.f, s00, s10, 0.f, 0.f, s02, s12, 0.f, 0.f);           \
        v1 = _mm512_setr_ps(s01, s11, 0.f, 0.f, s03, s13, 0.f, 0.f, s01, s11, 0.f, 0.f, s03, s13, 0.f, 0.f);           \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          wu[k] = _mm512_xor_si512(w, signbit);                                                                        \
        }                                                                                                              \
        const float q0 = q8_scale_f(half, b + 0 * 34), q2 = q8_scale_f(half, b + 2 * 34);                              \
        const float q1 = q8_scale_f(half, b + 1 * 34), q3 = q8_scale_f(half, b + 3 * 34);                              \
        v0 = _mm512_setr_ps(q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f, q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f);                   \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i zero = _mm512_setzero_si512();                                                                     \
      const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);                                        \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[2];                                                                                                  \
        for (int k = 0; k < 2; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));       \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);                                                           \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + slot_off));                   \
        __m512& lane = acc[r][spans16 & 1];                                                                            \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + slot_off));                 \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane,      \
                                       mask4);                                                                         \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane,      \
                                       mask4);                                                                         \
        } else {                                                                                                       \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),             \
                                       _mm512_mul_ps(dv, v0), lane, mask4);                                            \
        }                                                                                                              \
      }                                                                                                                \
      tail_u += 4;                                                                                                     \
    }                                                                                                                  \
    if (tail_u == units) {                                                                                             \
      for (int r = 0; r < M; ++r) out[r] = tree32_512_evodd(acc[r][0], acc[r][1]);                                     \
    } else {                                                                                                           \
      const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);                  \
      for (int r = 0; r < M; ++r) {                                                                                    \
        alignas(64) float lane[32];                                                                                    \
        _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc[r][0]));                                               \
        _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc[r][1]));                                          \
        for (int u = tail_u; u < units; ++u) {                                                                         \
          if constexpr (Nv) nvfp4_gpu_unit(row, P.raw[r][u], u, lane[u % 32]);                                         \
          else q8_0_gpu_unit(row, P.raw[r][u], u, lane[u % 32]);                                                       \
        }                                                                                                              \
        out[r] = tree32(lane);                                                                                         \
      }                                                                                                                \
    }                                                                                                                  \
  }

// Q8_0 on AVX-512 BW without VNNI: vpmaddubsw saturates int16 if weights are biased to [0,255], so keep abs(w) and
// masked negate on x, still using aligned 64-byte loads from ColdGpu512Prep and register-built scales.
template <int M>
FLYX_Q8_512 void q8_0_gpu_bw_prep(const uint8_t* row, const ColdGpu512Prep& P, float* out) {
  const __m512i zero = _mm512_setzero_si512();
  const float* half = cold_half_values();
  const int units = P.cols / 32, spans16 = units / 16;
  __m512 acc[M][2];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  for (int s = 0; s < spans16; ++s) {
    const int u0 = 16 * s;
    const uint8_t* b = row + size_t(u0) * 34;
    __m512i mag[8];
    __mmask64 neg[8];
    for (int k = 0; k < 8; ++k) {
      const uint8_t* b0 = b + size_t(2 * k) * 34;
      const __m512i w = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const __m512 v0 =
        _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),
                       q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),
                       q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), q8_scale_f(half, b + 8 * 34),
                       q8_scale_f(half, b + 10 * 34), q8_scale_f(half, b + 12 * 34), q8_scale_f(half, b + 14 * 34),
                       q8_scale_f(half, b + 9 * 34), q8_scale_f(half, b + 11 * 34), q8_scale_f(half, b + 13 * 34),
                       q8_scale_f(half, b + 15 * 34));
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[4];
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 256 + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[4 + k], _mm512_mask_sub_epi8(xv, neg[4 + k], zero, xv));
      }
      const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + u0);
      __m512& lane = acc[r][s & 1];
      lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane);
    }
  }
  int tail_u = 16 * spans16, slot_off = 16 * spans16;
  if (units - tail_u >= 8) {
    const int u0 = tail_u;
    const uint8_t* b = row + size_t(u0) * 34;
    __m512i mag[4];
    __mmask64 neg[4];
    for (int k = 0; k < 4; ++k) {
      const uint8_t* b0 = b + size_t(2 * k) * 34;
      const __m512i w = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const __m512 v0 =
        _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),
                       q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),
                       q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                       0.f);
    constexpr __mmask16 kLow8 = 0x00FF;
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[4];
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);
      __m512& lane = acc[r][spans16 & 1];
      lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, kLow8);
    }
    tail_u += 8;
    slot_off += 16;
  }
  if (units - tail_u >= 4) {
    const int u0 = tail_u;
    const uint8_t* b = row + size_t(u0) * 34;
    __m512i mag[2];
    __mmask64 neg[2];
    for (int k = 0; k < 2; ++k) {
      const uint8_t* b0 = b + size_t(2 * k) * 34;
      const __m512i w = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const float q0 = q8_scale_f(half, b + 0 * 34), q2 = q8_scale_f(half, b + 2 * 34);
    const float q1 = q8_scale_f(half, b + 1 * 34), q3 = q8_scale_f(half, b + 3 * 34);
    const __m512 v0 = _mm512_setr_ps(q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f, q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f);
    const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[2];
      for (int k = 0; k < 2; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);
      __m512& lane = acc[r][spans16 & 1];
      lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, mask4);
    }
    tail_u += 4;
  }
  if (tail_u == units) {
    for (int r = 0; r < M; ++r) out[r] = tree32_512_evodd(acc[r][0], acc[r][1]);
  } else {
    const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
    for (int r = 0; r < M; ++r) {
      alignas(64) float lane[32];
      _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc[r][0]));
      _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc[r][1]));
      for (int u = tail_u; u < units; ++u) q8_0_gpu_unit(row, P.raw[r][u], u, lane[u % 32]);
      out[r] = tree32(lane);
    }
  }
}

// Direct single-row AVX-512 GPU-order dot (zero prep, 1 live k-register, register-built scales) for QuantDot and n==1.
alignas(16) constexpr uint8_t kFp4Abs[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

#define FLYX_Q8_GPU_512_R1(NAME, TARGET, SUM)                                                                          \
  template <bool Nv>                                                                                                   \
  TARGET float NAME(const uint8_t* row, const ColdQ8* x, int cols) {                                                   \
    const __m512i abs_tbl = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Abs)));         \
    const __m512i eight = _mm512_set1_epi8(8);                                                                         \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    const float* half = cold_half_values();                                                                            \
    const int units = cols / 32, spans16 = units / 16;                                                                 \
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();                                                     \
    for (int s = 0; s < spans16; ++s) {                                                                                \
      const int u0 = 16 * s;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      __m512i p[4];                                                                                                    \
      __m512i sA, sB;                                                                                                  \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          const __m512i codes = _mm512_shuffle_i32x4(ac, ac, 0xD8);                                                    \
          const __m512i mag = _mm512_shuffle_epi8(abs_tbl, codes);                                                     \
          const __mmask64 neg = _mm512_cmpgt_epi8_mask(codes, eight);                                                  \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));                       \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(4 + k) * 36 + 4));          \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          const __m512i codes = _mm512_shuffle_i32x4(ac, ac, 0xD8);                                                    \
          const __m512i mag = _mm512_shuffle_epi8(abs_tbl, codes);                                                     \
          const __mmask64 neg = _mm512_cmpgt_epi8_mask(codes, eight);                                                  \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k + 1].q)), 1);                           \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));                       \
        v0 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 0]], kHalfE4m3[b[1 * 36 + 0]], kHalfE4m3[b[2 * 36 + 0]],              \
                            kHalfE4m3[b[3 * 36 + 0]], kHalfE4m3[b[0 * 36 + 2]], kHalfE4m3[b[1 * 36 + 2]],              \
                            kHalfE4m3[b[2 * 36 + 2]], kHalfE4m3[b[3 * 36 + 2]], kHalfE4m3[b[4 * 36 + 0]],              \
                            kHalfE4m3[b[5 * 36 + 0]], kHalfE4m3[b[6 * 36 + 0]], kHalfE4m3[b[7 * 36 + 0]],              \
                            kHalfE4m3[b[4 * 36 + 2]], kHalfE4m3[b[5 * 36 + 2]], kHalfE4m3[b[6 * 36 + 2]],              \
                            kHalfE4m3[b[7 * 36 + 2]]);                                                                 \
        v1 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 1]], kHalfE4m3[b[1 * 36 + 1]], kHalfE4m3[b[2 * 36 + 1]],              \
                            kHalfE4m3[b[3 * 36 + 1]], kHalfE4m3[b[0 * 36 + 3]], kHalfE4m3[b[1 * 36 + 3]],              \
                            kHalfE4m3[b[2 * 36 + 3]], kHalfE4m3[b[3 * 36 + 3]], kHalfE4m3[b[4 * 36 + 1]],              \
                            kHalfE4m3[b[5 * 36 + 1]], kHalfE4m3[b[6 * 36 + 1]], kHalfE4m3[b[7 * 36 + 1]],              \
                            kHalfE4m3[b[4 * 36 + 3]], kHalfE4m3[b[5 * 36 + 3]], kHalfE4m3[b[6 * 36 + 3]],              \
                            kHalfE4m3[b[7 * 36 + 3]]);                                                                 \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          const __m512i mag = _mm512_abs_epi8(w);                                                                      \
          const __mmask64 neg = _mm512_movepi8_mask(w);                                                                \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));                       \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(8 + 2 * k) * 34;                                                              \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          const __m512i mag = _mm512_abs_epi8(w);                                                                      \
          const __mmask64 neg = _mm512_movepi8_mask(w);                                                                \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k + 1].q)), 1);                           \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));                       \
        v0 = _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),  \
                            q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),  \
                            q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), q8_scale_f(half, b + 8 * 34),  \
                            q8_scale_f(half, b + 10 * 34), q8_scale_f(half, b + 12 * 34),                              \
                            q8_scale_f(half, b + 14 * 34), q8_scale_f(half, b + 9 * 34), q8_scale_f(half, b + 11 * 34),\
                            q8_scale_f(half, b + 13 * 34), q8_scale_f(half, b + 15 * 34));                             \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d,         \
                                       xu[8].d, xu[10].d, xu[12].d, xu[14].d, xu[9].d, xu[11].d, xu[13].d, xu[15].d);  \
      __m512& lane = (s & 1) ? acc1 : acc0;                                                                            \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane);                                   \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane);                                   \
      } else {                                                                                                         \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane);             \
      }                                                                                                                \
    }                                                                                                                  \
    int tail_u = 16 * spans16;                                                                                         \
    if (units - tail_u >= 8) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      __m512i p[4];                                                                                                    \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          const __m512i codes = _mm512_shuffle_i32x4(ac, ac, 0xD8);                                                    \
          const __m512i mag = _mm512_shuffle_epi8(abs_tbl, codes);                                                     \
          const __mmask64 neg = _mm512_cmpgt_epi8_mask(codes, eight);                                                  \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        v0 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 0]], kHalfE4m3[b[1 * 36 + 0]], kHalfE4m3[b[2 * 36 + 0]],              \
                            kHalfE4m3[b[3 * 36 + 0]], kHalfE4m3[b[0 * 36 + 2]], kHalfE4m3[b[1 * 36 + 2]],              \
                            kHalfE4m3[b[2 * 36 + 2]], kHalfE4m3[b[3 * 36 + 2]], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,     \
                            0.f);                                                                                      \
        v1 = _mm512_setr_ps(kHalfE4m3[b[0 * 36 + 1]], kHalfE4m3[b[1 * 36 + 1]], kHalfE4m3[b[2 * 36 + 1]],              \
                            kHalfE4m3[b[3 * 36 + 1]], kHalfE4m3[b[0 * 36 + 3]], kHalfE4m3[b[1 * 36 + 3]],              \
                            kHalfE4m3[b[2 * 36 + 3]], kHalfE4m3[b[3 * 36 + 3]], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,     \
                            0.f);                                                                                      \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          const __m512i mag = _mm512_abs_epi8(w);                                                                      \
          const __mmask64 neg = _mm512_movepi8_mask(w);                                                                \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        v0 = _mm512_setr_ps(q8_scale_f(half, b + 0 * 34), q8_scale_f(half, b + 2 * 34), q8_scale_f(half, b + 4 * 34),  \
                            q8_scale_f(half, b + 6 * 34), q8_scale_f(half, b + 1 * 34), q8_scale_f(half, b + 3 * 34),  \
                            q8_scale_f(half, b + 5 * 34), q8_scale_f(half, b + 7 * 34), 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,  \
                            0.f, 0.f);                                                                                 \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));      \
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));      \
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));           \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d, 0.f,    \
                                       0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);                                             \
      constexpr __mmask16 kLow8 = 0x00FF;                                                                              \
      __m512& lane = (spans16 & 1) ? acc1 : acc0;                                                                      \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, kLow8);                      \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, kLow8);                      \
      } else {                                                                                                         \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, kLow8);\
      }                                                                                                                \
      tail_u += 8;                                                                                                     \
    }                                                                                                                  \
    if (units - tail_u >= 4) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      __m512i p[2];                                                                                                    \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* b = row + size_t(u0 / 2) * 36;                                                                  \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(k) * 36 + 4));              \
          const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);   \
          const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);                    \
          const __m512i ac = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);                                      \
          const __m512i codes = _mm512_shuffle_i32x4(ac, ac, 0xD8);                                                    \
          const __m512i mag = _mm512_shuffle_epi8(abs_tbl, codes);                                                     \
          const __mmask64 neg = _mm512_cmpgt_epi8_mask(codes, eight);                                                  \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const float e00 = kHalfE4m3[b[0 * 36 + 0]], e10 = kHalfE4m3[b[1 * 36 + 0]];                                    \
        const float e02 = kHalfE4m3[b[0 * 36 + 2]], e12 = kHalfE4m3[b[1 * 36 + 2]];                                    \
        const float e01 = kHalfE4m3[b[0 * 36 + 1]], e11 = kHalfE4m3[b[1 * 36 + 1]];                                    \
        const float e03 = kHalfE4m3[b[0 * 36 + 3]], e13 = kHalfE4m3[b[1 * 36 + 3]];                                    \
        v0 = _mm512_setr_ps(e00, e10, 0.f, 0.f, e02, e12, 0.f, 0.f, e00, e10, 0.f, 0.f, e02, e12, 0.f, 0.f);           \
        v1 = _mm512_setr_ps(e01, e11, 0.f, 0.f, e03, e13, 0.f, 0.f, e01, e11, 0.f, 0.f, e03, e13, 0.f, 0.f);           \
      } else {                                                                                                         \
        const uint8_t* b = row + size_t(u0) * 34;                                                                      \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          const uint8_t* b0 = b + size_t(2 * k) * 34;                                                                  \
          const __m512i w = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                    \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 36)), 1);                                       \
          const __m512i mag = _mm512_abs_epi8(w);                                                                      \
          const __mmask64 neg = _mm512_movepi8_mask(w);                                                                \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(mag, _mm512_mask_sub_epi8(xv, neg, zero, xv));                                                    \
        }                                                                                                              \
        const float q0 = q8_scale_f(half, b + 0 * 34), q2 = q8_scale_f(half, b + 2 * 34);                              \
        const float q1 = q8_scale_f(half, b + 1 * 34), q3 = q8_scale_f(half, b + 3 * 34);                              \
        v0 = _mm512_setr_ps(q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f, q0, q2, 0.f, 0.f, q1, q3, 0.f, 0.f);                   \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));      \
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));         \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, 0.f, 0.f, xu[1].d, xu[3].d, 0.f, 0.f, xu[0].d, xu[2].d, 0.f,  \
                                       0.f, xu[1].d, xu[3].d, 0.f, 0.f);                                               \
      const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);                                        \
      __m512& lane = (spans16 & 1) ? acc1 : acc0;                                                                      \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, mask4);                      \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, mask4);                      \
      } else {                                                                                                         \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, mask4);\
      }                                                                                                                \
      tail_u += 4;                                                                                                     \
    }                                                                                                                  \
    if (tail_u == units) return tree32_512_evodd(acc0, acc1);                                                          \
    const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);                    \
    alignas(64) float lane[32];                                                                                        \
    _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc0));                                                        \
    _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc1));                                                   \
    for (int u = tail_u; u < units; ++u) {                                                                             \
      if constexpr (Nv) nvfp4_gpu_unit(row, x[u], u, lane[u % 32]);                                                    \
      else q8_0_gpu_unit(row, x[u], u, lane[u % 32]);                                                                  \
    }                                                                                                                  \
    return tree32(lane);                                                                                               \
  }

FLYX_Q8_GPU_512_R1(gpu_512_r1, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_GPU_512_R1(gpu_vnni_r1, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_GPU_512_BIASED(gpu_512_biased, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_GPU_512_BIASED(gpu_vnni_biased, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)

using PrepTile = void (*)(const uint8_t*, const ColdGpu512Prep&, float*);
template <template <int> class K>
constexpr std::array<PrepTile, kMaxTile> prep_tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
template <int M> struct NvfpGpuBwPrep { static constexpr PrepTile f = gpu_512_biased<true, M>; };
template <int M> struct NvfpGpuVnniPrep { static constexpr PrepTile f = gpu_vnni_biased<true, M>; };
template <int M> struct Q80GpuBwPrep { static constexpr PrepTile f = q8_0_gpu_bw_prep<M>; };
template <int M> struct Q80GpuVnniPrep { static constexpr PrepTile f = gpu_vnni_biased<false, M>; };

constexpr auto kNvfpGpuBwPrep = prep_tiles<NvfpGpuBwPrep>();
constexpr auto kNvfpGpuVnniPrep = prep_tiles<NvfpGpuVnniPrep>();
constexpr auto kQ80GpuBwPrep = prep_tiles<Q80GpuBwPrep>();
constexpr auto kQ80GpuVnniPrep = prep_tiles<Q80GpuVnniPrep>();

template <const std::array<PrepTile, kMaxTile>& T, bool Nv, QuantDot R1>
void project_tiles_prep(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                        size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  ColdGpu512Prep prep;
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    if (n == 1) {
      for (int j = begin; j < end; ++j)
        out[size_t(r) * ld_out + size_t(j - begin)] = x.gain * R1(weights + size_t(j) * stride, in[0], x.cols);
      continue;
    }
    prep.prepare(in, n, x.cols, Nv);
    const PrepTile tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(weights + size_t(j) * stride, prep, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

template <const std::array<PrepTile, kMaxTile>& T, bool Nv, QuantDot R1>
QuantDot pick_prep(ExpertKernel* shared) {
  if (shared) *shared = project_tiles_prep<T, Nv, R1>;
  return R1;
}

// Plane-reading GPU-order dots on AVX-512: decode 4 NVFP4 units (64 packed bytes -> 2 ZMMs) in one 512-bit load and
// convert contiguous e4m3 / binary16 scale slices in SIMD; Q8_0 loads 2 units directly in one 512-bit load.
FLYX_Q8_IN512 void nvfp4_plane_codes4_512(const uint8_t* qp, __m512i nibble, __m512i& c0, __m512i& c1) {
  const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp));
  const __m512i low = _mm512_and_si512(q, nibble);
  const __m512i high = _mm512_and_si512(_mm512_srli_epi16(q, 4), nibble);
  const __m512i a = _mm512_unpacklo_epi8(low, high);
  const __m512i c = _mm512_unpackhi_epi8(low, high);
  const __m512i t0 = _mm512_shuffle_i32x4(a, c, 0x44);
  const __m512i t1 = _mm512_shuffle_i32x4(a, c, 0xEE);
  c0 = _mm512_shuffle_i32x4(t0, t0, 0xD8);
  c1 = _mm512_shuffle_i32x4(t1, t1, 0xD8);
}

FLYX_Q8_IN512 __m512 e4m3_half_to_ps_512(__m128i b16) {
  const __m512i v = _mm512_and_si512(_mm512_cvtepu8_epi32(b16), _mm512_set1_epi32(0x7F));
  const __mmask16 sub = _mm512_cmplt_epi32_mask(v, _mm512_set1_epi32(8));
  const __mmask16 ok = _mm512_cmpneq_epi32_mask(v, _mm512_set1_epi32(127));
  const __m512 norm = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(v, 20), _mm512_set1_epi32(119 << 23)));
  const __m512 sub_v = _mm512_mul_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(1.f / 1024.f));
  return _mm512_maskz_mov_ps(ok, _mm512_mask_mov_ps(norm, sub, sub_v));
}

FLYX_Q8_IN512 void nvfp4_plane_scales_16(const uint8_t* sp, __m512& v0, __m512& v1) {
  const __m256i shuf = _mm256_setr_epi8(0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15,
                                        0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15);
  const __m256i s = _mm256_permute4x64_epi64(
      _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), shuf), 0xD8);
  v0 = e4m3_half_to_ps_512(_mm256_castsi256_si128(s));
  v1 = e4m3_half_to_ps_512(_mm256_extracti128_si256(s, 1));
}

FLYX_Q8_IN512 void nvfp4_plane_scales_8(const uint8_t* sp, __m512& v0, __m512& v1) {
  const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15);
  const __m128i s = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)), shuf);
  v0 = e4m3_half_to_ps_512(_mm_unpacklo_epi64(s, _mm_setzero_si128()));
  v1 = e4m3_half_to_ps_512(_mm_unpackhi_epi64(s, _mm_setzero_si128()));
}

FLYX_Q8_IN512 void nvfp4_plane_scales_4(const uint8_t* sp, __m512& v0, __m512& v1) {
  const float s00 = kHalfE4m3[sp[0]], s20 = kHalfE4m3[sp[4]], s10 = kHalfE4m3[sp[2]], s30 = kHalfE4m3[sp[6]];
  const float s01 = kHalfE4m3[sp[1]], s21 = kHalfE4m3[sp[5]], s11 = kHalfE4m3[sp[3]], s31 = kHalfE4m3[sp[7]];
  v0 = _mm512_setr_ps(s00, s20, 0.f, 0.f, s10, s30, 0.f, 0.f, s00, s20, 0.f, 0.f, s10, s30, 0.f, 0.f);
  v1 = _mm512_setr_ps(s01, s21, 0.f, 0.f, s11, s31, 0.f, 0.f, s01, s21, 0.f, 0.f, s11, s31, 0.f, 0.f);
}

FLYX_Q8_IN512 __m512 q8_plane_scales_16(const uint8_t* sp) {
  const __m512i perm = _mm512_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);
  return _mm512_permutexvar_ps(perm, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp))));
}

FLYX_Q8_IN512 __m512 q8_plane_scales_8(const uint8_t* sp) {
  const __m512i perm = _mm512_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8);
  return _mm512_permutexvar_ps(
      perm, _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)))));
}

FLYX_Q8_IN512 __m512 q8_plane_scales_4(const uint8_t* sp) {
  const __m512i perm = _mm512_setr_epi32(0, 2, 4, 4, 1, 3, 4, 4, 0, 2, 4, 4, 1, 3, 4, 4);
  return _mm512_permutexvar_ps(
      perm, _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp)))));
}

#define FLYX_Q8_GPU_PLANE_512_BIASED(NAME, TARGET, SUM)                                                                \
  template <bool Nv, int M>                                                                                            \
  TARGET void NAME(const uint8_t* payload, const uint8_t* scales, const ColdGpu512Prep& P, float* out) {               \
    const __m512i table = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Biased)));        \
    const __m512i signbit = _mm512_set1_epi8(static_cast<char>(0x80));                                                 \
    const __m512i nibble = _mm512_set1_epi8(15);                                                                       \
    const int units = P.cols / 32, spans16 = units / 16;                                                               \
    __m512 acc[M][2];                                                                                                  \
    for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();                                           \
    for (int s = 0; s < spans16; ++s) {                                                                                \
      const int u0 = 16 * s;                                                                                           \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i wu[8];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* qp = payload + size_t(u0) * 16;                                                                 \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          __m512i c0, c1;                                                                                              \
          nvfp4_plane_codes4_512(qp + 64 * k, nibble, c0, c1);                                                         \
          wu[2 * k + 0] = _mm512_shuffle_epi8(table, c0);                                                              \
          wu[2 * k + 1] = _mm512_shuffle_epi8(table, c1);                                                              \
        }                                                                                                              \
        nvfp4_plane_scales_16(sp, v0, v1);                                                                             \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 8; ++k)                                                                                    \
          wu[k] = _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k)), signbit);        \
        v0 = q8_plane_scales_16(sp);                                                                                   \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[4];                                                                                                  \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));         \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[4 + k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 256 + 64 * k)));               \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));         \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + u0);                                                                 \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + u0));                         \
        __m512& lane = acc[r][s & 1];                                                                                  \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + u0));                       \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane);           \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane);           \
        } else {                                                                                                       \
          lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),                   \
                                 _mm512_mul_ps(dv, v0), lane);                                                         \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
    int tail_u = 16 * spans16, slot_off = 16 * spans16;                                                                \
    if (units - tail_u >= 8) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i wu[4];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* qp = payload + size_t(u0) * 16;                                                                 \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          __m512i c0, c1;                                                                                              \
          nvfp4_plane_codes4_512(qp + 64 * k, nibble, c0, c1);                                                         \
          wu[2 * k + 0] = _mm512_shuffle_epi8(table, c0);                                                              \
          wu[2 * k + 1] = _mm512_shuffle_epi8(table, c1);                                                              \
        }                                                                                                              \
        nvfp4_plane_scales_8(sp, v0, v1);                                                                              \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 4; ++k)                                                                                    \
          wu[k] = _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k)), signbit);        \
        v0 = q8_plane_scales_8(sp);                                                                                    \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      constexpr __mmask16 kLow8 = 0x00FF;                                                                              \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[4];                                                                                                  \
        for (int k = 0; k < 4; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));         \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);                                                           \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + slot_off));                   \
        __m512& lane = acc[r][spans16 & 1];                                                                            \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + slot_off));                 \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane,      \
                                       kLow8);                                                                         \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane,      \
                                       kLow8);                                                                         \
        } else {                                                                                                       \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),             \
                                       _mm512_mul_ps(dv, v0), lane, kLow8);                                            \
        }                                                                                                              \
      }                                                                                                                \
      tail_u += 8;                                                                                                     \
      slot_off += 16;                                                                                                  \
    }                                                                                                                  \
    if (units - tail_u >= 4) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i wu[2];                                                                                                   \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        __m512i c0, c1;                                                                                                \
        nvfp4_plane_codes4_512(payload + size_t(u0) * 16, nibble, c0, c1);                                             \
        wu[0] = _mm512_shuffle_epi8(table, c0);                                                                        \
        wu[1] = _mm512_shuffle_epi8(table, c1);                                                                        \
        nvfp4_plane_scales_4(sp, v0, v1);                                                                              \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 2; ++k)                                                                                    \
          wu[k] = _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k)), signbit);        \
        v0 = q8_plane_scales_4(sp);                                                                                    \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i zero = _mm512_setzero_si512();                                                                     \
      const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);                                        \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const int8_t* xq = P.xq[r] + size_t(u0) * 32;                                                                  \
        __m512i p[2];                                                                                                  \
        for (int k = 0; k < 2; ++k)                                                                                    \
          p[k] = SUM(wu[k], _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k)));                         \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));       \
        const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                \
        const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);                                                           \
        const __m512i bl = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.blo[r] + slot_off));                   \
        __m512& lane = acc[r][spans16 & 1];                                                                            \
        if constexpr (Nv) {                                                                                            \
          const __m512i bh = _mm512_load_si512(reinterpret_cast<const __m512i*>(P.bhi[r] + slot_off));                 \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(lo, bl)), _mm512_mul_ps(dv, v0), lane,      \
                                       mask4);                                                                         \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hi, bh)), _mm512_mul_ps(dv, v1), lane,      \
                                       mask4);                                                                         \
        } else {                                                                                                       \
          lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(lo, hi), bl)),             \
                                       _mm512_mul_ps(dv, v0), lane, mask4);                                            \
        }                                                                                                              \
      }                                                                                                                \
      tail_u += 4;                                                                                                     \
    }                                                                                                                  \
    if (tail_u == units) {                                                                                             \
      for (int r = 0; r < M; ++r) out[r] = tree32_512_evodd(acc[r][0], acc[r][1]);                                     \
    } else {                                                                                                           \
      const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);                  \
      for (int r = 0; r < M; ++r) {                                                                                    \
        alignas(64) float lane[32];                                                                                    \
        _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc[r][0]));                                               \
        _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc[r][1]));                                          \
        for (int u = tail_u; u < units; ++u) {                                                                         \
          if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, P.raw[r][u], u, lane[u % 32]);                       \
          else q8_0_gpu_plane_unit(payload, scales, P.raw[r][u], u, lane[u % 32]);                                     \
        }                                                                                                              \
        out[r] = tree32(lane);                                                                                         \
      }                                                                                                                \
    }                                                                                                                  \
  }

template <int M>
FLYX_Q8_512 void q8_0_gpu_plane_bw_prep(const uint8_t* payload, const uint8_t* scales, const ColdGpu512Prep& P,
                                        float* out) {
  const __m512i zero = _mm512_setzero_si512();
  const int units = P.cols / 32, spans16 = units / 16;
  __m512 acc[M][2];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  for (int s = 0; s < spans16; ++s) {
    const int u0 = 16 * s;
    const uint8_t* qp = payload + size_t(u0) * 32;
    __m512i mag[8];
    __mmask64 neg[8];
    for (int k = 0; k < 8; ++k) {
      const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const __m512 v0 = q8_plane_scales_16(scales + size_t(u0) * 2);
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[4];
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 256 + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[4 + k], _mm512_mask_sub_epi8(xv, neg[4 + k], zero, xv));
      }
      const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + u0);
      __m512& lane = acc[r][s & 1];
      lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane);
    }
  }
  int tail_u = 16 * spans16, slot_off = 16 * spans16;
  if (units - tail_u >= 8) {
    const int u0 = tail_u;
    const uint8_t* qp = payload + size_t(u0) * 32;
    __m512i mag[4];
    __mmask64 neg[4];
    for (int k = 0; k < 4; ++k) {
      const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const __m512 v0 = q8_plane_scales_8(scales + size_t(u0) * 2);
    constexpr __mmask16 kLow8 = 0x00FF;
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[4];
      for (int k = 0; k < 4; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);
      __m512& lane = acc[r][spans16 & 1];
      lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, kLow8);
    }
    tail_u += 8;
    slot_off += 16;
  }
  if (units - tail_u >= 4) {
    const int u0 = tail_u;
    const uint8_t* qp = payload + size_t(u0) * 32;
    __m512i mag[2];
    __mmask64 neg[2];
    for (int k = 0; k < 2; ++k) {
      const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));
      mag[k] = _mm512_abs_epi8(w);
      neg[k] = _mm512_movepi8_mask(w);
    }
    const __m512 v0 = q8_plane_scales_4(scales + size_t(u0) * 2);
    const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);
    for (int r = 0; r < M; ++r) {
      const int8_t* xq = P.xq[r] + size_t(u0) * 32;
      __m512i p[2];
      for (int k = 0; k < 2; ++k) {
        const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq + 64 * k));
        p[k] = FLYX_Q8_SUM_BW(mag[k], _mm512_mask_sub_epi8(xv, neg[k], zero, xv));
      }
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);
      const __m512 dv = _mm512_load_ps(P.d[r] + slot_off);
      __m512& lane = acc[r][spans16 & 1];
      lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, mask4);
    }
    tail_u += 4;
  }
  if (tail_u == units) {
    for (int r = 0; r < M; ++r) out[r] = tree32_512_evodd(acc[r][0], acc[r][1]);
  } else {
    const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
    for (int r = 0; r < M; ++r) {
      alignas(64) float lane[32];
      _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc[r][0]));
      _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc[r][1]));
      for (int u = tail_u; u < units; ++u) q8_0_gpu_plane_unit(payload, scales, P.raw[r][u], u, lane[u % 32]);
      out[r] = tree32(lane);
    }
  }
}

#define FLYX_Q8_GPU_PLANE_512_R1(NAME, TARGET, SUM)                                                                    \
  template <bool Nv>                                                                                                   \
  TARGET float NAME(const uint8_t* payload, const uint8_t* scales, const ColdQ8* x, int cols) {                        \
    const __m512i abs_tbl = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kFp4Abs)));         \
    const __m512i eight = _mm512_set1_epi8(8);                                                                         \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m512i nibble = _mm512_set1_epi8(15);                                                                       \
    const int units = cols / 32, spans16 = units / 16;                                                                 \
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();                                                     \
    for (int s = 0; s < spans16; ++s) {                                                                                \
      const int u0 = 16 * s;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i p[4];                                                                                                    \
      __m512i sA, sB;                                                                                                  \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* qp = payload + size_t(u0) * 16;                                                                 \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          __m512i c0, c1;                                                                                              \
          nvfp4_plane_codes4_512(qp + 64 * k, nibble, c0, c1);                                                         \
          const __m512i xv0 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 0].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 1].q)), 1);                               \
          p[2 * k + 0] = SUM(_mm512_shuffle_epi8(abs_tbl, c0),                                                         \
                             _mm512_mask_sub_epi8(xv0, _mm512_cmpgt_epi8_mask(c0, eight), zero, xv0));                 \
          const __m512i xv1 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 2].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 3].q)), 1);                               \
          p[2 * k + 1] = SUM(_mm512_shuffle_epi8(abs_tbl, c1),                                                         \
                             _mm512_mask_sub_epi8(xv1, _mm512_cmpgt_epi8_mask(c1, eight), zero, xv1));                 \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));                       \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          __m512i c0, c1;                                                                                              \
          nvfp4_plane_codes4_512(qp + 128 + 64 * k, nibble, c0, c1);                                                   \
          const __m512i xv0 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 4 * k + 0].q))),       \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 4 * k + 1].q)), 1);                           \
          p[2 * k + 0] = SUM(_mm512_shuffle_epi8(abs_tbl, c0),                                                         \
                             _mm512_mask_sub_epi8(xv0, _mm512_cmpgt_epi8_mask(c0, eight), zero, xv0));                 \
          const __m512i xv1 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 4 * k + 2].q))),       \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 4 * k + 3].q)), 1);                           \
          p[2 * k + 1] = SUM(_mm512_shuffle_epi8(abs_tbl, c1),                                                         \
                             _mm512_mask_sub_epi8(xv1, _mm512_cmpgt_epi8_mask(c1, eight), zero, xv1));                 \
        }                                                                                                              \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));                       \
        nvfp4_plane_scales_16(sp, v0, v1);                                                                             \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));                         \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(_mm512_abs_epi8(w), _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), zero, xv));                  \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));                       \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 256 + 64 * k));                   \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[8 + 2 * k + 1].q)), 1);                           \
          p[k] = SUM(_mm512_abs_epi8(w), _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), zero, xv));                  \
        }                                                                                                              \
        const __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));    \
        const __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));    \
        sB = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67), _mm512_unpackhi_epi64(s45, s67));                       \
        v0 = q8_plane_scales_16(sp);                                                                                   \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sB, 0x88), hi = _mm512_shuffle_i32x4(sA, sB, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d,         \
                                       xu[8].d, xu[10].d, xu[12].d, xu[14].d, xu[9].d, xu[11].d, xu[13].d, xu[15].d);  \
      __m512& lane = (s & 1) ? acc1 : acc0;                                                                            \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane);                                   \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane);                                   \
      } else {                                                                                                         \
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane);             \
      }                                                                                                                \
    }                                                                                                                  \
    int tail_u = 16 * spans16;                                                                                         \
    if (units - tail_u >= 8) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i p[4];                                                                                                    \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        const uint8_t* qp = payload + size_t(u0) * 16;                                                                 \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          __m512i c0, c1;                                                                                              \
          nvfp4_plane_codes4_512(qp + 64 * k, nibble, c0, c1);                                                         \
          const __m512i xv0 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 0].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 1].q)), 1);                               \
          p[2 * k + 0] = SUM(_mm512_shuffle_epi8(abs_tbl, c0),                                                         \
                             _mm512_mask_sub_epi8(xv0, _mm512_cmpgt_epi8_mask(c0, eight), zero, xv0));                 \
          const __m512i xv1 = _mm512_inserti64x4(                                                                      \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 2].q))),           \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[4 * k + 3].q)), 1);                               \
          p[2 * k + 1] = SUM(_mm512_shuffle_epi8(abs_tbl, c1),                                                         \
                             _mm512_mask_sub_epi8(xv1, _mm512_cmpgt_epi8_mask(c1, eight), zero, xv1));                 \
        }                                                                                                              \
        nvfp4_plane_scales_8(sp, v0, v1);                                                                              \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 4; ++k) {                                                                                  \
          const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));                         \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(_mm512_abs_epi8(w), _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), zero, xv));                  \
        }                                                                                                              \
        v0 = q8_plane_scales_8(sp);                                                                                    \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));      \
      const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));      \
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));           \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, xu[4].d, xu[6].d, xu[1].d, xu[3].d, xu[5].d, xu[7].d, 0.f,    \
                                       0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);                                             \
      constexpr __mmask16 kLow8 = 0x00FF;                                                                              \
      __m512& lane = (spans16 & 1) ? acc1 : acc0;                                                                      \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, kLow8);                      \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, kLow8);                      \
      } else {                                                                                                         \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, kLow8);\
      }                                                                                                                \
      tail_u += 8;                                                                                                     \
    }                                                                                                                  \
    if (units - tail_u >= 4) {                                                                                         \
      const int u0 = tail_u;                                                                                           \
      const ColdQ8* xu = x + u0;                                                                                       \
      const uint8_t* sp = scales + size_t(u0) * 2;                                                                     \
      __m512i p[2];                                                                                                    \
      __m512 v0, v1;                                                                                                   \
      if constexpr (Nv) {                                                                                              \
        __m512i c0, c1;                                                                                                \
        nvfp4_plane_codes4_512(payload + size_t(u0) * 16, nibble, c0, c1);                                             \
        const __m512i xv0 = _mm512_inserti64x4(                                                                        \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[0].q))),                     \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[1].q)), 1);                                         \
        p[0] = SUM(_mm512_shuffle_epi8(abs_tbl, c0),                                                                   \
                   _mm512_mask_sub_epi8(xv0, _mm512_cmpgt_epi8_mask(c0, eight), zero, xv0));                           \
        const __m512i xv1 = _mm512_inserti64x4(                                                                        \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2].q))),                     \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[3].q)), 1);                                         \
        p[1] = SUM(_mm512_shuffle_epi8(abs_tbl, c1),                                                                   \
                   _mm512_mask_sub_epi8(xv1, _mm512_cmpgt_epi8_mask(c1, eight), zero, xv1));                           \
        nvfp4_plane_scales_4(sp, v0, v1);                                                                              \
      } else {                                                                                                         \
        const uint8_t* qp = payload + size_t(u0) * 32;                                                                 \
        for (int k = 0; k < 2; ++k) {                                                                                  \
          const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qp + 64 * k));                         \
          const __m512i xv = _mm512_inserti64x4(                                                                       \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k].q))),               \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xu[2 * k + 1].q)), 1);                               \
          p[k] = SUM(_mm512_abs_epi8(w), _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), zero, xv));                  \
        }                                                                                                              \
        v0 = q8_plane_scales_4(sp);                                                                                    \
        v1 = _mm512_setzero_ps();                                                                                      \
      }                                                                                                                \
      const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));      \
      const __m512i sA = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, zero), _mm512_unpackhi_epi64(s01, zero));         \
      const __m512i lo = _mm512_shuffle_i32x4(sA, sA, 0x88), hi = _mm512_shuffle_i32x4(sA, sA, 0xDD);                  \
      const __m512 dv = _mm512_setr_ps(xu[0].d, xu[2].d, 0.f, 0.f, xu[1].d, xu[3].d, 0.f, 0.f, xu[0].d, xu[2].d, 0.f,  \
                                       0.f, xu[1].d, xu[3].d, 0.f, 0.f);                                               \
      const __mmask16 mask4 = (u0 & 8) ? __mmask16(0x3300) : __mmask16(0x0033);                                        \
      __m512& lane = (spans16 & 1) ? acc1 : acc0;                                                                      \
      if constexpr (Nv) {                                                                                              \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(lo), _mm512_mul_ps(dv, v0), lane, mask4);                      \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_mul_ps(dv, v1), lane, mask4);                      \
      } else {                                                                                                         \
        lane = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi)), _mm512_mul_ps(dv, v0), lane, mask4);\
      }                                                                                                                \
      tail_u += 4;                                                                                                     \
    }                                                                                                                  \
    if (tail_u == units) return tree32_512_evodd(acc0, acc1);                                                          \
    const __m512i unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);                    \
    alignas(64) float lane[32];                                                                                        \
    _mm512_store_ps(lane, _mm512_permutexvar_ps(unperm, acc0));                                                        \
    _mm512_store_ps(lane + 16, _mm512_permutexvar_ps(unperm, acc1));                                                   \
    for (int u = tail_u; u < units; ++u) {                                                                             \
      if constexpr (Nv) nvfp4_gpu_plane_unit(payload, scales, x[u], u, lane[u % 32]);                                  \
      else q8_0_gpu_plane_unit(payload, scales, x[u], u, lane[u % 32]);                                                \
    }                                                                                                                  \
    return tree32(lane);                                                                                               \
  }

FLYX_Q8_GPU_PLANE_512_R1(gpu_plane_512_r1, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_GPU_PLANE_512_R1(gpu_plane_vnni_r1, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_GPU_PLANE_512_BIASED(gpu_plane_512_biased, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_GPU_PLANE_512_BIASED(gpu_plane_vnni_biased, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)

using PlanePrepTile = void (*)(const uint8_t*, const uint8_t*, const ColdGpu512Prep&, float*);
template <template <int> class K>
constexpr std::array<PlanePrepTile, kMaxTile> plane_prep_tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
template <int M> struct NvfpGpuPlaneBwPrep { static constexpr PlanePrepTile f = gpu_plane_512_biased<true, M>; };
template <int M> struct NvfpGpuPlaneVnniPrep { static constexpr PlanePrepTile f = gpu_plane_vnni_biased<true, M>; };
template <int M> struct Q80GpuPlaneBwPrep { static constexpr PlanePrepTile f = q8_0_gpu_plane_bw_prep<M>; };
template <int M> struct Q80GpuPlaneVnniPrep { static constexpr PlanePrepTile f = gpu_plane_vnni_biased<false, M>; };

constexpr auto kNvfpGpuPlaneBwPrep = plane_prep_tiles<NvfpGpuPlaneBwPrep>();
constexpr auto kNvfpGpuPlaneVnniPrep = plane_prep_tiles<NvfpGpuPlaneVnniPrep>();
constexpr auto kQ80GpuPlaneBwPrep = plane_prep_tiles<Q80GpuPlaneBwPrep>();
constexpr auto kQ80GpuPlaneVnniPrep = plane_prep_tiles<Q80GpuPlaneVnniPrep>();

template <const std::array<PlanePrepTile, kMaxTile>& T, bool Nv, PlaneQuantDot R1>
void project_plane_tiles_prep(const uint8_t* payload, size_t p_stride, const uint8_t* scales, size_t s_stride,
                              int begin, int end, const ActRows& x, float* out, size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  ColdGpu512Prep prep;
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    if (n == 1 && end - begin < 8) {
      for (int j = begin; j < end; ++j)
        out[size_t(r) * ld_out + size_t(j - begin)] =
            x.gain * R1(payload + size_t(j) * p_stride, scales + size_t(j) * s_stride, in[0], x.cols);
      continue;
    }
    prep.prepare(in, n, x.cols, Nv);
    const PlanePrepTile tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(payload + size_t(j) * p_stride, scales + size_t(j) * s_stride, prep, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

template <const std::array<PlanePrepTile, kMaxTile>& T, bool Nv, PlaneQuantDot R1>
PlaneQuantDot pick_plane_prep(PlaneExpertKernel* shared) {
  if (shared) *shared = project_plane_tiles_prep<T, Nv, R1>;
  return R1;
}
#undef FLYX_Q8_GPU_PLANE_512_R1
#undef FLYX_Q8_GPU_PLANE_512_BIASED
#undef FLYX_Q8_GPU_512_R1
#undef FLYX_Q8_GPU_512_BIASED
#undef FLYX_Q8_NVFP4_512
#undef FLYX_Q8_Q80_512
#undef FLYX_Q8_SUM_BW
#undef FLYX_Q8_SUM_VNNI
#endif

using Tile = void (*)(const uint8_t*, const ColdQ8* const*, int, float*);
template <template <int> class K>
constexpr std::array<Tile, kMaxTile> tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
#define FLYX_Q8_TILES(NAME, FN)                                                                                        \
  template <int M> struct NAME {                                                                                       \
    static constexpr Tile f = FN<M>;                                                                                   \
  };
template <int M> void nvfp4_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<nvfp4_q8_0_scalar, M>(w, x, k, o);
}
template <int M> void q8_0_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<q8_0_q8_0_scalar, M>(w, x, k, o);
}
template <int M> void nvfp4_gpu_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<gpu_scalar<true>, M>(w, x, k, o);
}
template <int M> void q8_0_gpu_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<gpu_scalar<false>, M>(w, x, k, o);
}
FLYX_Q8_TILES(NvfpScalarTiles, nvfp4_scalar_tile)
FLYX_Q8_TILES(Q80ScalarTiles, q8_0_scalar_tile)
FLYX_Q8_TILES(NvfpGpuScalarTiles, nvfp4_gpu_scalar_tile)
FLYX_Q8_TILES(Q80GpuScalarTiles, q8_0_gpu_scalar_tile)
#ifdef FLYX_Q8_X86
FLYX_Q8_TILES(NvfpAvx2Tiles, nvfp4_avx2)
FLYX_Q8_TILES(NvfpBwTiles, nvfp4_512)
FLYX_Q8_TILES(NvfpVnniTiles, nvfp4_vnni)
FLYX_Q8_TILES(Q80Avx2Tiles, q8_0_avx2)
FLYX_Q8_TILES(Q80BwTiles, q8_0_512)
FLYX_Q8_TILES(Q80VnniTiles, q8_0_vnni)
#endif
#undef FLYX_Q8_TILES

// One table of tile kernels a type and instruction set; the single-row dot is the table's first entry.
template <const std::array<Tile, kMaxTile>& T>
float single_row(const uint8_t* row, const ColdQ8* x, int cols) {
  float out;
  T[0](row, &x, cols, &out);
  return out;
}

// The input rows (up to kMaxTile at a time) that share each weight row's decode: every row's sum is its single-row bits.
template <const std::array<Tile, kMaxTile>& T>
void project_tiles(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                   size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    const Tile tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(weights + size_t(j) * stride, in, x.cols, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

constexpr auto kNvfpScalar = tiles<NvfpScalarTiles>();
constexpr auto kQ80Scalar = tiles<Q80ScalarTiles>();
constexpr auto kNvfpGpuScalar = tiles<NvfpGpuScalarTiles>();
constexpr auto kQ80GpuScalar = tiles<Q80GpuScalarTiles>();
#ifdef FLYX_Q8_X86
constexpr auto kNvfpAvx2 = tiles<NvfpAvx2Tiles>();
constexpr auto kNvfpBw = tiles<NvfpBwTiles>();
constexpr auto kNvfpVnni = tiles<NvfpVnniTiles>();
constexpr auto kQ80Avx2 = tiles<Q80Avx2Tiles>();
constexpr auto kQ80Bw = tiles<Q80BwTiles>();
constexpr auto kQ80Vnni = tiles<Q80VnniTiles>();
#endif

template <const std::array<Tile, kMaxTile>& T>
QuantDot pick(ExpertKernel* shared) {
  if (shared) *shared = project_tiles<T>;
  return single_row<T>;
}
}  // namespace

void quantize_ggml_q8_0(const float* input, ColdQ8* out, int cols, CpuIsa limit) {
  if (cols % 32) throw std::invalid_argument("ggml Q8_0 inputs need whole groups of 32");
#ifdef FLYX_Q8_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) return quantize_avx2(input, out, cols / 32);
#endif
  (void)limit;
  for (int g = 0; g < cols / 32; ++g) quantize_group_scalar(input + 32 * g, out[g]);
}

float cold_ggml_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? nvfp4_q8_0_scalar(row, x, cols) : q8_0_q8_0_scalar(row, x, cols);
}

QuantDot cold_ggml_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared, bool vnni) {
  if (shared) *shared = nullptr;
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
#ifdef FLYX_Q8_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    if (cpu.vnni && vnni) return nv ? pick<kNvfpVnni>(shared) : pick<kQ80Vnni>(shared);
    return nv ? pick<kNvfpBw>(shared) : pick<kQ80Bw>(shared);
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2) return nv ? pick<kNvfpAvx2>(shared) : pick<kQ80Avx2>(shared);
#endif
  (void)limit;
  (void)vnni;
  return nv ? pick<kNvfpScalar>(shared) : pick<kQ80Scalar>(shared);
}

float cold_gpu_q8_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? gpu_scalar<true>(row, x, cols) : gpu_scalar<false>(row, x, cols);
}

QuantDot cold_gpu_q8_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared, bool vnni) {
  if (shared) *shared = nullptr;
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
#ifdef FLYX_Q8_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    if (cpu.vnni && vnni)
      return nv ? pick_prep<kNvfpGpuVnniPrep, true, gpu_vnni_r1<true>>(shared)
                : pick_prep<kQ80GpuVnniPrep, false, gpu_vnni_r1<false>>(shared);
    return nv ? pick_prep<kNvfpGpuBwPrep, true, gpu_512_r1<true>>(shared)
              : pick_prep<kQ80GpuBwPrep, false, gpu_512_r1<false>>(shared);
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2)
    return nv ? pick_prep_avx2<kNvfpGpuAvx2Prep, true, gpu_avx2_r1<true>>(shared)
              : pick_prep_avx2<kQ80GpuAvx2Prep, false, gpu_avx2_r1<false>>(shared);
#endif
  (void)limit;
  (void)vnni;
  return nv ? pick<kNvfpGpuScalar>(shared) : pick<kQ80GpuScalar>(shared);
}

float cold_gpu_q8_plane_dot_scalar(int dtype, const uint8_t* payload, const uint8_t* scales, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? gpu_plane_scalar<true>(payload, scales, x, cols)
                                     : gpu_plane_scalar<false>(payload, scales, x, cols);
}

PlaneQuantDot cold_gpu_q8_plane_kernel(int dtype, int cols, CpuIsa limit, PlaneExpertKernel* shared, bool vnni) {
  if (shared) *shared = nullptr;
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
#ifdef FLYX_Q8_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    if (cpu.vnni && vnni)
      return nv ? pick_plane_prep<kNvfpGpuPlaneVnniPrep, true, gpu_plane_vnni_r1<true>>(shared)
                : pick_plane_prep<kQ80GpuPlaneVnniPrep, false, gpu_plane_vnni_r1<false>>(shared);
    return nv ? pick_plane_prep<kNvfpGpuPlaneBwPrep, true, gpu_plane_512_r1<true>>(shared)
              : pick_plane_prep<kQ80GpuPlaneBwPrep, false, gpu_plane_512_r1<false>>(shared);
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2) {
#ifdef FLYX_Q8_HAS_AVX_VNNI
    if (cpu.avx_vnni && vnni)
      return nv ? pick_plane_prep_avx2<kNvfpGpuPlaneAvxVnniPrep, true, false, gpu_plane_avx_vnni_r1<true>>(shared)
                : pick_plane_prep_avx2<kQ80GpuPlaneAvxVnniPrep, false, true, gpu_plane_avx_vnni_r1<false>>(shared);
#endif
    return nv ? pick_plane_prep_avx2<kNvfpGpuPlaneAvx2Prep, true, false, gpu_plane_avx2_r1<true>>(shared)
              : pick_plane_prep_avx2<kQ80GpuPlaneAvx2Prep, false, false, gpu_plane_avx2_r1<false>>(shared);
  }
#endif
  (void)limit;
  (void)vnni;
  if (shared) *shared = nv ? project_plane_scalar<true> : project_plane_scalar<false>;
  return nv ? gpu_plane_scalar<true> : gpu_plane_scalar<false>;
}

void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out) {
  for (int i = 0; i < n; ++i) out[i] = situ_exact::situ(gate[i], up[i], beta, linear_beta);
}
}  // namespace flyx::cuda
