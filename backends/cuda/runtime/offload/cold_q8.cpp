// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU cold-expert path's NVFP4 and Q8_0 dots in llama.cpp's CPU arithmetic (expert_cpu_kernels, the default),
// as Basalt runs its RAM experts: each input row rounded to ggml's Q8_0 blocks, exact integer products of four values a
// lane, and float32 sums in the order of ggml's AVX-512 NVFP4 x Q8_0 dot and of its Q8_0 x Q8_0 dot.  The scalar
// functions define the bits; the AVX2, AVX-VNNI, AVX-512 and AVX-512 VNNI kernels (cold_q8_*.cpp, each built for its
// instruction set: cold_simd.h) compute the same operations in the same order, for any number of input rows sharing a
// weight row's decode (docs/design/numerics.md, cold_expert_dot).  This file is built for baseline x86-64 (or any other
// CPU) and picks a set only where cold_cpu() found it.  The hybrid workers' split-plane dots (NVFP4, Q8_0, MXFP4) and
// activations here take the GPU's round kernels' operations and order instead, for the GPU's bits.
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flyx::cuda {
using ops::ggml::kvalues_mxfp4;  // the e2m1 values doubled, as integers (ggml's kvalues_fp4)

using cold_simd::kMaxTile;
using cold_simd::Q8Set;

namespace {

// NVFP4's e4m3 scale as ggml's dot reads it: half its value (the e2m1 codes are doubled), 0x7F as zero. When
// GpuSplit is true (mapped/paged split planes), matches GPU FNvfp4Planes::e4m3_half_f32 bit-for-bit across all
// 256 byte values (preserving sign bit 7 and 0x7F/0xFF -> +/-240.f).
inline std::array<float, 256> make_half_e4m3(bool gpu_split) {
  std::array<float, 256> t{};
  for (int i = 0; i < 256; ++i) {
    if (gpu_split) {
      const uint32_t mag = uint32_t(i & 127);
      uint32_t u = 0;
      if (mag >= 8u) {
        u = (mag << 20) + (119u << 23);
      } else {
        const float f = float(mag) * 0.0009765625f;
        std::memcpy(&u, &f, 4);
      }
      u |= (uint32_t(i & 128) << 24);
      float res = 0.f;
      std::memcpy(&res, &u, 4);
      t[size_t(i)] = res;
    } else {
      const int v = i & 127, e = v >> 3, m = v & 7;
      t[size_t(i)] = v == 127 ? 0.f : e == 0 ? std::ldexp(float(m), -10) : std::ldexp(float(8 + m), e - 11);
    }
  }
  return t;
}
const auto kHalfE4m3 = make_half_e4m3(false);
const auto kHalfE4m3Gpu = make_half_e4m3(true);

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

// Value j (0..15) of an NVFP4 block's group g: GGML blocks store (j, j+8) split halves; mapped split planes store
// consecutive weights (2j, 2j+1) in low/high nibbles.
template <bool Split>
int nvfp4_code(const uint8_t* codes, int g, int j) {
  if constexpr (Split) {
    const uint8_t byte = codes[8 * g + (j >> 1)];
    return (j & 1) ? (byte >> 4) : (byte & 15);
  } else {
    const uint8_t byte = codes[8 * g + (j & 7)];
    return j < 8 ? byte & 15 : byte >> 4;
  }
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
// Fixed balanced binary tree over 32 warp-lane streams: xor 1, 2, 4, 8, 16 (matches GPU warp_tree_sum bit-for-bit).
float tree32_warp(const float* l) {
  float p[16], q[8], r[4], s[2];
  for (int i = 0; i < 16; ++i) p[i] = l[2 * i] + l[2 * i + 1];
  for (int i = 0; i < 8; ++i) q[i] = p[2 * i] + p[2 * i + 1];
  for (int i = 0; i < 4; ++i) r[i] = q[2 * i] + q[2 * i + 1];
  for (int i = 0; i < 2; ++i) s[i] = r[2 * i] + r[2 * i + 1];
  return s[0] + s[1];
}

// NVFP4 (64-value blocks) against Q8_0 inputs: GGML file blocks (16-lane ggml order).
float nvfp4_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[16] = {};
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 36;
    const uint8_t* c_ptr = row + size_t(b) * 36 + 4;
    for (int g = 0; g < 4; ++g) {
      const ColdQ8& in = x[2 * b + g / 2];
      const float scale = in.d * kHalfE4m3[s_ptr[g]];
      for (int p = 0; p < 4; ++p) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
          const int j = 4 * p + i;
          sum += kvalues_mxfp4[nvfp4_code<false>(c_ptr, g, j)] * in.q[16 * (g & 1) + j];
        }
        lane[4 * g + p] = std::fma(scale, float(sum), lane[4 * g + p]);
      }
    }
  }
  return tree16(lane);
}

// Mapped/paged NVFP4 split planes against staged Q8 inputs: exact 32-stream GPU FNvfp4Planes order (0 ULP).
float nvfp4_split_scalar(const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols) {
  float lane[32] = {};
  const int units = cols / 32;
  for (int u = 0; u < units; ++u) {
    const uint8_t* c_ptr = codes + size_t(u) * 16;
    const uint8_t* s_ptr = scales + size_t(u) * 2;
    const ColdQ8& in = x[u];
    int s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = c_ptr[j >> 1];
      const int code = (j & 1) ? (byte >> 4) : (byte & 15);
      s0 += kvalues_mxfp4[code] * int(in.q[j]);
    }
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = c_ptr[8 + (j >> 1)];
      const int code = (j & 1) ? (byte >> 4) : (byte & 15);
      s1 += kvalues_mxfp4[code] * int(in.q[16 + j]);
    }
    float& ac = lane[u & 31];
    ac = std::fma(float(s0), in.d * kHalfE4m3Gpu[s_ptr[0]], ac);
    ac = std::fma(float(s1), in.d * kHalfE4m3Gpu[s_ptr[1]], ac);
  }
  return tree32_warp(lane);
}

// Q8_0 (32-value blocks) against Q8_0 inputs: GGML file blocks (8-lane ggml order).
float q8_0_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[8] = {};
  for (int b = 0; b < cols / 32; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 34;
    const uint8_t* c_ptr = row + size_t(b) * 34 + 2;
    uint16_t bits;
    std::memcpy(&bits, s_ptr, 2);
    const float scale = half[bits] * x[b].d;
    const auto* w = reinterpret_cast<const int8_t*>(c_ptr);
    for (int l = 0; l < 8; ++l) {
      int sum = 0;
      for (int i = 0; i < 4; ++i) sum += int(w[4 * l + i]) * x[b].q[4 * l + i];
      lane[l] = std::fma(scale, float(sum), lane[l]);
    }
  }
  return tree8(lane);
}

// Mapped/paged Q8_0 split planes against staged Q8 inputs: exact 32-stream GPU FQ8_0 order (0 ULP).
float q8_0_split_scalar(const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[32] = {};
  const int units = cols / 32;
  for (int u = 0; u < units; ++u) {
    uint16_t bits;
    std::memcpy(&bits, scales + size_t(u) * 2, 2);
    const auto* w = reinterpret_cast<const int8_t*>(codes + size_t(u) * 32);
    const ColdQ8& in = x[u];
    int s0 = 0;
    for (int j = 0; j < 32; ++j) s0 += int(w[j]) * int(in.q[j]);
    float& ac = lane[u & 31];
    ac = std::fma(float(s0), in.d * half[bits], ac);
  }
  return tree32_warp(lane);
}

// Mapped/paged MXFP4 split planes against staged Q8 inputs: the GPU's FMXFP4 order (0 ULP).  A group of 32 weights is
// 16 code bytes, value j in byte j's low nibble and value 16 + j in its high one, and one bfloat16 scale (half the
// block's 2^(e - 127), the codes being doubled: positive and finite for every e), one exact integer sum, one FMA.
float mxfp4_split_scalar(const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols) {
  float lane[32] = {};
  const int units = cols / 32;
  for (int u = 0; u < units; ++u) {
    const uint8_t* c_ptr = codes + size_t(u) * 16;
    uint16_t bits;
    std::memcpy(&bits, scales + size_t(u) * 2, 2);
    const uint32_t wide = uint32_t(bits) << 16;
    float scale;
    std::memcpy(&scale, &wide, 4);
    const ColdQ8& in = x[u];
    int s = 0;
    for (int j = 0; j < 16; ++j)
      s += kvalues_mxfp4[c_ptr[j] & 15] * int(in.q[j]) + kvalues_mxfp4[c_ptr[j] >> 4] * int(in.q[16 + j]);
    float& ac = lane[u & 31];
    ac = std::fma(float(s), in.d * scale, ac);
  }
  return tree32_warp(lane);
}

bool relu2_scalar(const float* v, int n, float limit, float* out) {
  bool finite = true;
  for (int i = 0; i < n; ++i) {
    out[i] = situ_exact::relu2(v[i], limit);
    finite = finite && std::isfinite(out[i]);
  }
  return finite;
}

template <float (*Dot)(const uint8_t*, const uint8_t*, const ColdQ8*, int), int M>
void split_scalar_tile(const uint8_t* codes, const uint8_t* scales, const ColdQ8* const* in, int cols, float* out) {
  for (int r = 0; r < M; ++r) out[r] = Dot(codes, scales, in[r], cols);
}

using SplitScalarTile = void (*)(const uint8_t*, const uint8_t*, const ColdQ8* const*, int, float*);
template <float (*Dot)(const uint8_t*, const uint8_t*, const ColdQ8*, int), size_t... I>
constexpr std::array<SplitScalarTile, kMaxTile> split_scalar_tiles(std::index_sequence<I...>) {
  return {&split_scalar_tile<Dot, int(I) + 1>...};
}
constexpr auto kNvfpSplitScalar = split_scalar_tiles<nvfp4_split_scalar>(std::make_index_sequence<kMaxTile>());
constexpr auto kQ80SplitScalar = split_scalar_tiles<q8_0_split_scalar>(std::make_index_sequence<kMaxTile>());
constexpr auto kMxfpSplitScalar = split_scalar_tiles<mxfp4_split_scalar>(std::make_index_sequence<kMaxTile>());

// A split_type's tiles, scalar or of one instruction set.
const std::array<SplitScalarTile, kMaxTile>& split_tiles(int dtype) {
  if (dtype == FLYX_DT_GGML_NVFP4) return kNvfpSplitScalar;
  return dtype == FLYX_DT_GGML_Q8_0 ? kQ80SplitScalar : kMxfpSplitScalar;
}
const cold_simd::SplitTiles& split_tiles(const Q8Set& set, int dtype) {
  if (dtype == FLYX_DT_GGML_NVFP4) return *set.nvfp4_split;
  return dtype == FLYX_DT_GGML_Q8_0 ? *set.q8_0_split : *set.mxfp4_split;
}

// The instruction set the dots use: the widest the CPU has up to limit; vnni = false keeps VNNI CPUs on the
// vpmaddubsw + vpmaddwd kernels (the tests compare both).  Null: scalar.
const Q8Set* simd_set(CpuIsa limit, bool vnni) {
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    const Q8Set* wide = cpu.vnni && vnni ? cold_simd::q8_avx512_vnni() : nullptr;
    return wide ? wide : cold_simd::q8_avx512();
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2) {
    const Q8Set* narrow = cpu.avx_vnni && vnni ? cold_simd::q8_avxvnni() : nullptr;
    return narrow ? narrow : cold_simd::q8_avx2();
  }
#endif
  (void)limit;
  (void)vnni;
  return nullptr;
}

bool split_type(int dtype, int cols) {
  return cols > 0 && ((dtype == FLYX_DT_GGML_NVFP4 && cols % 64 == 0) ||
                      ((dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_MXFP4) && cols % 32 == 0));
}

// A worker's packed input rows (cold_simd.h Packed), kept between calls: 64-byte aligned, grown when a call needs more.
uint8_t* pack_buffer(size_t bytes) {
  thread_local std::vector<uint8_t> buffer;
  if (buffer.size() < bytes + 64) buffer.resize(bytes + 64);
  return buffer.data() + (64 - reinterpret_cast<uintptr_t>(buffer.data()) % 64) % 64;
}
}  // namespace

const float* cold_simd::half_e4m3() { return kHalfE4m3.data(); }

void quantize_ggml_q8_0(const float* input, ColdQ8* out, int cols, CpuIsa limit) {
  if (cols % 32) throw std::invalid_argument("ggml Q8_0 inputs need whole groups of 32");
#ifdef FLYX_COLD_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) return cold_simd::quantize_q8_0_avx2(input, out, cols / 32);
#endif
  (void)limit;
  for (int g = 0; g < cols / 32; ++g) quantize_group_scalar(input + 32 * g, out[g]);
}

float cold_ggml_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? nvfp4_q8_0_scalar(row, x, cols) : q8_0_q8_0_scalar(row, x, cols);
}

QuantDot cold_ggml_kernel(int dtype, int cols, CpuIsa limit, bool vnni) {
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
  if (const Q8Set* set = simd_set(limit, vnni)) return nv ? set->nvfp4 : set->q8_0;
  return nv ? nvfp4_q8_0_scalar : q8_0_q8_0_scalar;
}

bool cold_split_q8_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                           size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows,
                           int n_rows, float gain, float* out, size_t ld_out, CpuIsa limit, bool vnni) {
  if (!split_type(dtype, cols)) return false;
  if (n_rows <= 0 || c1 <= c0) return true;
  const Q8Set* set = simd_set(limit, vnni);
  const int strip = n_rows > kMaxTile ? cold_simd::l2_strip_rows(payload_stride + scale_stride) : c1 - c0;
  if (!set) {
    const auto& tiles = split_tiles(dtype);
    for (int j0 = c0; j0 < c1; j0 += strip)
      for (int r = 0; r < n_rows; r += kMaxTile) {
        const int n = std::min(kMaxTile, n_rows - r);
        for (int c = j0; c < std::min(c1, j0 + strip); ++c) {
          float sums[kMaxTile];
          tiles[size_t(n - 1)](payload + size_t(c) * payload_stride, scales + size_t(c) * scale_stride, in + r, cols,
                               sums);
          for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
        }
      }
    return true;
  }
  // The rows packed once (up to 8 tiles at a time), then every weight row of a strip against every tile.
  const cold_simd::SplitTiles& tiles = split_tiles(*set, dtype);
  constexpr int kTiles = 8;
  const size_t row_bytes = cold_simd::packed_row_bytes(cols);
  if (n_rows == 1 && dtype == FLYX_DT_GGML_MXFP4 && set->mxfp4_nonnegative && cols % 256 == 0 &&
      set->mxfp4_nonnegative(payload + size_t(c0) * payload_stride, payload_stride, scales + size_t(c0) * scale_stride,
                             scale_stride, c1 - c0, in[0], cols, pack_buffer(row_bytes), gain,
                             out + size_t(out_rows[0]) * ld_out + size_t(c0)))
    return true;
  for (int r0 = 0; r0 < n_rows; r0 += kTiles * kMaxTile) {
    const int rows = std::min(kTiles * kMaxTile, n_rows - r0), n_tiles = (rows + kMaxTile - 1) / kMaxTile;
    uint8_t* buffer = pack_buffer(size_t(rows) * row_bytes);
    cold_simd::Packed packed[kTiles];
    for (int t = 0; t < n_tiles; ++t)
      set->pack(in + r0 + kMaxTile * t, std::min(kMaxTile, rows - kMaxTile * t), cols,
                buffer + size_t(kMaxTile * t) * row_bytes, &packed[t]);
    for (int j0 = c0; j0 < c1; j0 += strip) {
      const int j1 = std::min(c1, j0 + strip);
      for (int t = 0; t < n_tiles; ++t) {
        const int r = r0 + kMaxTile * t, n = std::min(kMaxTile, n_rows - r);
        const cold_simd::SplitTile tile = tiles[size_t(n - 1)];
        for (int c = j0; c < j1; ++c) {
          float sums[kMaxTile];
          tile(payload + size_t(c) * payload_stride, scales + size_t(c) * scale_stride, packed[t], cols, sums);
          for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
        }
      }
    }
  }
  return true;
}

float cold_split_q8_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols,
                        CpuIsa limit, bool vnni) {
  if (!split_type(dtype, cols)) return 0.f;
  float sum = 0.f;
  if (const Q8Set* set = simd_set(limit, vnni)) {
    cold_simd::Packed packed;
    set->pack(&x, 1, cols, pack_buffer(cold_simd::packed_row_bytes(cols)), &packed);
    split_tiles(*set, dtype)[0](codes, scales, packed, cols, &sum);
  } else {
    split_tiles(dtype)[0](codes, scales, &x, cols, &sum);
  }
  return sum;
}

void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out,
                     CpuIsa isa) {
  const Q8Set* set = simd_set(isa, true);
  const int whole = set ? n / 8 * 8 : 0;
  if (whole) set->situ(gate, up, whole, beta, linear_beta, out);
  for (int i = whole; i < n; ++i) out[i] = situ_exact::situ(gate[i], up[i], beta, linear_beta);
}

bool cold_relu2(const float* up, int n, float limit, float* out, CpuIsa isa) {
  const Q8Set* set = simd_set(isa, true);
  const int whole = set ? n / 8 * 8 : 0;
  const bool finite = !whole || set->relu2(up, whole, limit, out);
  return relu2_scalar(up + whole, n - whole, limit, out + whole) && finite;
}
}  // namespace flyx::cuda
