// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cold experts' CPU dots: scalar forms, the CPU's instruction sets, and the choice of kernel.  The AVX2 and AVX-512
// kernels live in cold_dot_avx2.cpp and cold_dot_avx512.cpp, each built for its set (cold_simd.h); this file is built for
// baseline x86-64 (or any other CPU) and enters a set only where cold_cpu() found it.
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "ops/dtype/ref.h"

#include <array>
#include <type_traits>

#ifdef FLYX_COLD_X86
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace flyx::cuda {
using namespace ops::ggml;

float cold_dot_scalar(int dtype, const uint8_t* row, const float* x, int cols) {
  flyx_tensor_view v{};
  v.dtype = dtype;
  v.data = row;
  float sum = 0;
  for (int i = 0; i < cols; ++i) sum = std::fma(float(ops::load(&v, i)), x[i], sum);
  return sum;
}

namespace {
const auto kFp4Codes = [] {
  std::array<float, 16> codes{};
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = .5f * kvalues_mxfp4[i];
  return codes;
}();

const auto kFullE4m3Signed = [] {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i) {
    const int v = i & 127;
    const float mag =
        v == 127 ? 0.f : v < 8 ? std::ldexp(float(v), -9) : std::ldexp(float(8 + (v & 7)), (v >> 3) - 10);
    table[size_t(i)] = (i & 128) && v != 127 ? -mag : mag;
  }
  return table;
}();

template <bool Nv>
std::array<float, 256> make_fp4_scales() {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i) {
    const int v = i & 127;
    if constexpr (Nv)
      table[size_t(i)] = v == 127 ? 0.f : v < 8 ? std::ldexp(float(v), -9) : std::ldexp(float(8 + (v & 7)), (v >> 3) - 10);
    else
      table[size_t(i)] = std::ldexp(1.f, i - 128);  // half scale keeps exponent 255 representable
  }
  return table;
}
const auto kFp4ScalesNv = make_fp4_scales<true>();
const auto kFp4ScalesMx = make_fp4_scales<false>();

}  // namespace

const float* cold_simd::fp4_codes() { return kFp4Codes.data(); }
const float* cold_simd::e4m3_signed() { return kFullE4m3Signed.data(); }
const float* cold_simd::fp4_scales_nv() { return kFp4ScalesNv.data(); }
const float* cold_simd::fp4_scales_mx() { return kFp4ScalesMx.data(); }

float nvfp4_split_f32_scalar(const uint8_t* codes, const uint8_t* scales, const float* x, int cols) {
  float sum = 0.f;
  for (int k = 0; k < cols; k += 16) {
    const float scale = kFullE4m3Signed[scales[k / 16]];
    const uint8_t* q = codes + k / 2;
    for (int i = 0; i < 8; ++i) {
      const uint8_t b = q[i];
      sum = std::fma(kFp4Codes[b & 15] * scale, x[k + 2 * i], sum);
      sum = std::fma(kFp4Codes[b >> 4] * scale, x[k + 2 * i + 1], sum);
    }
  }
  return sum;
}

float iq_q8_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  flyx_tensor_view v{};
  v.dtype = dtype;
  v.data = row;
  float sum = 0.f;
  for (int i = 0; i < cols; ++i) sum = std::fma(float(ops::load(&v, i)), x[i / 32].d * x[i / 32].q[i % 32], sum);
  return sum;
}

#ifdef FLYX_COLD_X86
namespace {
#ifdef _MSC_VER
#if defined(__clang__)
__attribute__((target("xsave")))
#endif
uint64_t
enabled_xstate() {
  return _xgetbv(0);
}
#endif

void cpuid(int leaf, int sub, unsigned r[4]) {
#ifdef _MSC_VER
  int v[4];
  __cpuidex(v, leaf, sub);
  for (int i = 0; i < 4; ++i) r[i] = unsigned(v[i]);
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

// AVX2 with FMA and F16C (the kernels' set: every AVX2 CPU has the other two), with the OS saving the YMM state.
bool has_avx2() {
  unsigned r[4];
  cpuid(0, 0, r);
  if (r[0] < 7) return false;
  cpuid(1, 0, r);
  constexpr unsigned fma = 1u << 12, osxsave = 1u << 27, avx = 1u << 28, f16c = 1u << 29;
  if ((r[2] & (fma | osxsave | avx | f16c)) != (fma | osxsave | avx | f16c)) return false;
#ifdef _MSC_VER
  if ((enabled_xstate() & 6) != 6) return false;
  cpuid(7, 0, r);
  return (r[1] & (1u << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

// AVX-512 F, BW, DQ and VL (the sets' files are built for all four), with the OS saving the ZMM and mask state.
bool has_avx512() {
  if (!has_avx2()) return false;
#ifdef _MSC_VER
  if ((enabled_xstate() & 0xe6) != 0xe6) return false;
  unsigned r[4];
  cpuid(7, 0, r);
  constexpr unsigned needed = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
  return (r[1] & needed) == needed;
#else
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#endif
}

bool has_vnni() {
  if (!has_avx512()) return false;
  unsigned r[4];
  cpuid(7, 0, r);
  return (r[2] & (1u << 11)) != 0;
}

bool has_avx_vnni() {
  if (!has_avx2()) return false;
  unsigned r[4];
  cpuid(7, 0, r);
  if (r[0] < 1) return false;
  cpuid(7, 1, r);
  return (r[0] & (1u << 4)) != 0;
}
}  // namespace
#endif

namespace {
template <bool Bytes>
void round_groups(const float* input, ColdQ8* bytes, float* floats, int cols, CpuIsa limit) {
#ifdef FLYX_COLD_X86
  if (cold_cpu().avx2 && limit >= CpuIsa::avx2 && cols % 32 == 0)
    return cold_simd::round_groups_avx2(input, Bytes ? bytes : nullptr, Bytes ? nullptr : floats, cols);
#endif
  (void)limit;
  for (int i = 0; i < cols; i += 32) {
    ColdQ8 packed{};
    const int count = std::min(32, cols - i);
    ops::round_q8_group(input + i, count, packed.q, packed.d);
    if constexpr (Bytes)
      bytes[i / 32] = packed;
    else
      for (int j = 0; j < count; ++j) floats[i + j] = packed.q[j] * packed.d;
  }
}
}  // namespace

const ColdCpu& cold_cpu() {
  static const ColdCpu cpu = [] {
    ColdCpu c;
#ifdef FLYX_COLD_X86
    c.avx2 = has_avx2();
    c.avx_vnni = has_avx_vnni();
    c.avx512 = has_avx512();
    c.vnni = has_vnni();
#endif
    return c;
  }();
  return cpu;
}

const float* cold_half_values() {
  static const std::vector<float> table = [] {
    std::vector<float> values(65536);
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(half(uint16_t(i)));
    return values;
  }();
  return table.data();
}

void prepare_cold_q8(const float* input, ColdQ8* out, int cols, CpuIsa limit) {
  round_groups<true>(input, out, nullptr, cols, limit);
}
void round_cold_q8(float* input, int cols, CpuIsa limit) { round_groups<false>(input, nullptr, input, cols, limit); }

QuantDot cold_q8_kernel(int dtype, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx2 && max_isa >= CpuIsa::avx2) {
    const cold_simd::QuantKernels k =
        cpu.vnni && max_isa >= CpuIsa::avx512 ? cold_simd::iq_avx512_vnni(dtype) : cold_simd::iq_avx2(dtype);
    if (k.one && shared) *shared = k.shared;
    return k.one;
  }
#endif
  (void)dtype;
  (void)max_isa;
  (void)shared;
  return nullptr;
}

FloatDot cold_float_kernel(int dtype, int cols, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx512 && max_isa >= CpuIsa::avx512 && cols % 64 == 0) {
    const cold_simd::FloatKernels k = cold_simd::float_avx512(dtype);
    if (k.one) {
      if (shared) *shared = k.shared;
      return k.one;
    }
  }
  if (cpu.avx2 && max_isa >= CpuIsa::avx2 && cols % 8 == 0) {
    const cold_simd::FloatKernels k = cold_simd::float_avx2(dtype);
    if (k.one && shared) *shared = k.shared;
    return k.one;
  }
#endif
  (void)dtype;
  (void)cols;
  (void)max_isa;
  (void)shared;
  return nullptr;
}
float cold_dot_limited(int dtype, const uint8_t* row, const float* input, int cols, CpuIsa limit) {
  const auto dot = cold_float_kernel(dtype, cols, limit);
  return dot ? dot(row, input, cols) : cold_dot_scalar(dtype, row, input, cols);
}
float cold_dot(int dtype, const uint8_t* row, const float* input, int cols) {
  return cold_dot_limited(dtype, row, input, cols, CpuIsa::avx512);
}

namespace {

// The NVFP4 split-plane float dots of the widest set up to limit: 1, 2, 4 and 8 rows; none (scalar) without one.
cold_simd::SplitF32Kernels nvfp4_split_f32_kernels(CpuIsa limit) {
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx512 && limit >= CpuIsa::avx512) return cold_simd::nvfp4_split_f32_avx512();
  if (cpu.avx2 && limit >= CpuIsa::avx2) return cold_simd::nvfp4_split_f32_avx2();
#endif
  (void)limit;
  return {};
}

float nvfp4_split_f32_dot(const uint8_t* codes, const uint8_t* scales, const float* input, int cols, CpuIsa limit) {
  if (const auto one = nvfp4_split_f32_kernels(limit).rows[0]) {
    float sum = 0.f;
    one(codes, scales, &input, cols, &sum);
    return sum;
  }
  return nvfp4_split_f32_scalar(codes, scales, input, cols);
}

void interleave_iq_or_q8_row(int dtype, const uint8_t* codes, const uint8_t* scales, int cols, uint8_t* dst) {
  const int align = cold_split_block_align(dtype);
  const size_t p_blk = cold_row_payload_bytes(dtype, align);
  const size_t s_blk = cold_row_scale_bytes(dtype, align);
  const size_t blk_bytes = s_blk + p_blk;
  const int blocks = cols / align;
  for (int b = 0; b < blocks; ++b) {
    std::memcpy(dst + size_t(b) * blk_bytes, scales + size_t(b) * s_blk, s_blk);
    std::memcpy(dst + size_t(b) * blk_bytes + s_blk, codes + size_t(b) * p_blk, p_blk);
  }
}

bool project_nvfp4_f32(const uint8_t* payload, size_t payload_stride, const uint8_t* scales, size_t scale_stride, int c0,
                       int c1, int cols, const float* const* in, const int* out_rows, int n_rows, float gain,
                       float* out, size_t ld_out, CpuIsa limit) {
  const cold_simd::SplitF32Kernels k = nvfp4_split_f32_kernels(limit);
  const int strip = n_rows > 8 ? cold_simd::l2_strip_rows(payload_stride + scale_stride) : c1 - c0;
  for (int j0 = c0; j0 < c1; j0 += strip) {
    const int j1 = std::min(c1, j0 + strip);
    for (int r = 0; r < n_rows;) {
      const int left = n_rows - r;
      const int n = k.rows[3] ? (left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1) : 1;
      const cold_simd::SplitF32 fn = k.rows[n == 8 ? 3 : n == 4 ? 2 : n == 2 ? 1 : 0];
      for (int c = j0; c < j1; ++c) {
        const uint8_t* c_ptr = payload + size_t(c) * payload_stride;
        const uint8_t* s_ptr = scales + size_t(c) * scale_stride;
        float sums[8];
        if (fn)
          fn(c_ptr, s_ptr, in + r, cols, sums);
        else
          sums[0] = nvfp4_split_f32_scalar(c_ptr, s_ptr, in[r], cols);
        for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
      }
      r += n;
    }
  }
  return true;
}

bool project_iq_or_q4k(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                       size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* q8_in,
                       const float* const* f32_in, const int* out_rows, int n_rows, float gain, float* out,
                       size_t ld_out, uint8_t* scratch, CpuIsa limit) {
  const bool q4k = dtype == FLYX_DT_GGML_Q4_K;
  cold_simd::RowsQ8 q2 = nullptr, q4 = nullptr, q8 = nullptr;
  QuantDot q1 = nullptr;
  cold_simd::RowsF32 f2 = nullptr, f4 = nullptr, f8 = nullptr;
  FloatDot f1 = nullptr;
  (void)limit;
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (!q4k && q8_in && cpu.avx2 && limit >= CpuIsa::avx2) {
    const cold_simd::QuantKernels k =
        cpu.vnni && limit >= CpuIsa::avx512 ? cold_simd::iq_avx512_vnni(dtype) : cold_simd::iq_avx2(dtype);
    q1 = k.one;
    q2 = k.rows[0], q4 = k.rows[1], q8 = k.rows[2];
  } else if (f32_in && cpu.avx2 && limit >= CpuIsa::avx2) {
    if (q4k) {
      const cold_simd::FloatKernels k = cold_simd::float_avx2(dtype);
      f1 = k.one;
      f2 = k.rows[0], f4 = k.rows[1], f8 = k.rows[2];
    } else {
      f1 = cold_float_kernel(dtype, cols, limit);
    }
  }
#endif
  if (!q4k && !scratch) return false;
  for (int r = 0; r < n_rows;) {
    const int left = n_rows - r;
    int n = 1;
    if (q8)
      n = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
    else if (f8)
      n = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
    for (int c = c0; c < c1; ++c) {
      const uint8_t* p_col = payload + size_t(c) * payload_stride;
      const uint8_t* row_ptr = p_col;
      if (!q4k) {
        interleave_iq_or_q8_row(dtype, p_col, scales + size_t(c) * scale_stride, cols, scratch);
        row_ptr = scratch;
      }
      float sums[8];
      if (!q4k && q8_in) {
        if (n > 1)
          (n == 8 ? q8 : n == 4 ? q4 : q2)(row_ptr, q8_in + r, cols, sums);
        else
          sums[0] = q1 ? q1(row_ptr, q8_in[r], cols) : iq_q8_dot_scalar(dtype, row_ptr, q8_in[r], cols);
      } else if (f32_in) {
        if (n > 1)
          (n == 8 ? f8 : n == 4 ? f4 : f2)(row_ptr, f32_in + r, cols, sums);
        else
          sums[0] = f1 ? f1(row_ptr, f32_in[r], cols) : cold_dot_scalar(dtype, row_ptr, f32_in[r], cols);
      } else {
        return false;
      }
      for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
    }
    r += n;
  }
  return true;
}

}  // namespace

bool cold_split_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                             size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* q8_in,
                             const float* const* f32_in, const int* out_rows, int n_rows, float gain, float* out,
                             size_t ld_out, uint8_t* scratch, CpuIsa limit) {
  if (!cold_split_dot_type(dtype) || cols <= 0 || cols % cold_split_block_align(dtype) != 0) return false;
  if (n_rows <= 0 || c1 <= c0) return true;
  if (dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4) {
    if (!f32_in) return false;
    return project_nvfp4_f32(payload, payload_stride, scales, scale_stride, c0, c1, cols, f32_in, out_rows, n_rows,
                             gain, out, ld_out, limit);
  }
  if (dtype == FLYX_DT_GGML_Q8_0) {
    if (q8_in)
      return cold_split_q8_project(dtype, payload, payload_stride, scales, scale_stride, c0, c1, cols, q8_in, out_rows,
                                   n_rows, gain, out, ld_out, limit);
    return false;
  }
  return project_iq_or_q4k(dtype, payload, payload_stride, scales, scale_stride, c0, c1, cols, q8_in, f32_in, out_rows,
                           n_rows, gain, out, ld_out, scratch, limit);
}

// The hybrid workers' fast float-input dot over split planes (payload codes, then scales) for all 9 fast hybrid
// dtypes in fixed ascending K order; returns 0.f on unsupported dtypes or unaligned column counts.
float cold_split_f32_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const float* input, int cols,
                    uint8_t* scratch, CpuIsa limit) {
  if (!cold_split_dot_type(dtype) || cols <= 0 || cols % cold_split_block_align(dtype) != 0) return 0.f;
  if (dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4)
    return nvfp4_split_f32_dot(codes, scales, input, cols, limit);
  if (dtype == FLYX_DT_GGML_Q4_K) return cold_dot_limited(dtype, codes, input, cols, limit);
  interleave_iq_or_q8_row(dtype, codes, scales, cols, scratch);
  return cold_dot_limited(dtype, scratch, input, cols, limit);
}
}  // namespace flyx::cuda
