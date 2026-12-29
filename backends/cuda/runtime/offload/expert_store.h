// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <functional>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/loader/layout.h"

struct flyx_bmodel;
namespace flyx::cuda {

struct ColdQ8 {
  int8_t q[32];
  float d;
};

enum class CpuIsa { scalar, avx2, avx512 };
inline CpuIsa cpu_isa_limit(int bits) {
  return bits >= 512 ? CpuIsa::avx512 : bits >= 256 ? CpuIsa::avx2 : CpuIsa::scalar;
}

using QuantDot = float (*)(const uint8_t*, const ColdQ8*, int);
void prepare_cold_q8(const float* input, ColdQ8* out, int cols, CpuIsa limit = CpuIsa::avx512);

using FloatDot = float (*)(const uint8_t*, const float*, int);

// The cold dots' CPU: AVX2 with FMA and F16C; VEX AVX-VNNI; AVX-512 F, BW, DQ and VL; AVX-512 VNNI; each with the
// operating system's vector state.
struct ColdCpu {
  bool avx2 = false, avx_vnni = false, avx512 = false, vnni = false;
};
const ColdCpu& cold_cpu();
const float* cold_half_values();  // every binary16 bit pattern's value as float32

// The widest SIMD the fast dots use here (cold_dot.cpp picks the kernels; scalar where the CPU has none).
inline CpuIsa cold_fast_isa() {
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx512 || cpu.vnni) return CpuIsa::avx512;
  if (cpu.avx2) return CpuIsa::avx2;
  return CpuIsa::scalar;
}

struct ActRows {
  const int* slots;
  int n_rows, divisor, cols, dtype;
  const float* values;
  const ColdQ8* quant;
  float gain;
  FloatDot float_dot;
  QuantDot quant_dot;
};
using ExpertKernel = void (*)(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                              size_t ld_out);

QuantDot cold_q8_kernel(int dtype, CpuIsa max_isa = CpuIsa::avx512, ExpertKernel* shared = nullptr);
FloatDot cold_float_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared = nullptr);

// expert_cpu_kernels=1 (cold_q8.cpp): GGUF NVFP4 and Q8_0 in llama.cpp's CPU arithmetic.  The inputs are ggml's Q8_0
// blocks (quantize_ggml_q8_0: per 32 values d = binary16(m / 127), q = the nearest integer, ties to even, of
// value * (127 / m)); the dots are ggml's NVFP4 x Q8_0 (AVX-512 order) and Q8_0 x Q8_0 sums.  The scalar function
// defines the bits, which every instruction set and every tile of up to eight input rows give.  Null for another type,
// or a row that is not whole blocks.  vnni = false keeps CPUs with AVX-512 VNNI or AVX-VNNI on the vpmaddubsw kernels
// (tests).
void quantize_ggml_q8_0(const float* input, ColdQ8* out, int cols, CpuIsa limit = CpuIsa::avx512);
QuantDot cold_ggml_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared = nullptr, bool vnni = true);
float cold_ggml_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols);
// One hybrid worker's dot (cold_dot.cpp): the row's split planes (payload codes, then their scales) interleaved into
// file blocks in `scratch` (at least cold_split_scratch_bytes(cols)), then dotted against float `input` in float32, in
// a fixed ascending K order. Only cold_split_dot_type dtypes (whole 32/64-value blocks); 0.f otherwise (the pool
// refuses such visits, so the GPU computes them). `limit` caps the SIMD used (the pool's expert_simd).
// The hybrid workers' fast integer split-plane kernels (cold_q8.cpp): read Q8_0 and mapped GGML_NVFP4 split planes
// directly with zero per-column copy or float32 dequantize, tiled across up to 8 ColdQ8 input rows at a time (packed
// once a call), past 8 rows in L2-sized strips of weight rows.  vnni = false keeps VNNI CPUs on the vpmaddubsw kernels.
bool cold_split_q8_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                           size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows,
                           int n_rows, float gain, float* out, size_t ld_out, CpuIsa limit = CpuIsa::avx512,
                           bool vnni = true);
float cold_split_q8_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols,
                        CpuIsa limit = CpuIsa::avx512, bool vnni = true);
// The hybrid workers' fast split-plane kernels for the remaining hybrid dtypes (cold_dot.cpp): Q4_K (zero-copy),
// IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (ColdQ8 SIMD or scalar), and FLYX_DT_NVFP4 (float32 vector SIMD).
bool cold_split_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                             size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* q8_in,
                             const float* const* f32_in, const int* out_rows, int n_rows, float gain, float* out,
                             size_t ld_out, uint8_t* scratch, CpuIsa limit = CpuIsa::avx512);
// One hybrid worker's float-input split-plane dot (cold_dot.cpp): supports every cold_split_dot_type block type over
// mapped split planes (payload codes, then scales) in ascending K order; returns 0.f on another type (kColdBf16Rows among
// them) or unaligned cols.
float cold_split_f32_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const float* input, int cols,
                    uint8_t* scratch, CpuIsa limit = CpuIsa::avx512);
// The hybrid workers' kernel for rows held as bfloat16 (cold_bf16.cpp): rows [c0, c1) of `rows`, `stride` bytes apart,
// against n_rows float32 input rows, to out[out_rows[i] * ld_out + c], with the bits of the GPU's round kernels on every
// instruction set.  The input rows are packed first, for the same `limit` they are then read with: cold_bf16_pack
// writes cold_bf16_packed_values(cols) floats.
inline size_t cold_bf16_packed_values(int cols) { return size_t(cols + 255) / 256 * 256; }
void cold_bf16_pack(const float* x, int cols, float* out, CpuIsa limit = CpuIsa::avx512);
void cold_bf16_project(const uint8_t* rows, size_t stride, int c0, int c1, int cols, const float* const* packed,
                       const int* out_rows, int n_rows, float gain, float* out, size_t ld_out,
                       CpuIsa limit = CpuIsa::avx512);
inline size_t cold_split_scratch_bytes(int cols) { return size_t((cols + 31) / 32) * 34 + 32; }
// The CPU path's gate|up activation of n columns as situ_exact.h computes it (moe_situ=exact: within 8 ulp of float64);
// built where nothing fuses its roundings (cold_q8.cpp).
void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out);

float cold_dot_limited(int dtype, const uint8_t* row, const float* input, int cols, CpuIsa max_isa);
float cold_dot_scalar(int dtype, const uint8_t* row, const float* input, int cols);

}  // namespace flyx::cuda
