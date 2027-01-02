// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cold experts' CPU dots: scalar forms, the CPU's instruction sets, and the choice of kernel.  The AVX2 and AVX-512
// kernels live in cold_dot_avx2.cpp and cold_dot_avx512.cpp, each built for its set (cold_simd.h); this file is built for
// baseline x86-64 (or any other CPU) and enters a set only where cold_cpu() found it.
#include "backends/cuda/runtime/offload/cold_rates.h"
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#ifdef FLYX_COLD_X86
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace flyx::cuda {
using namespace ops::ggml;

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
void round_groups(const float* input, ColdQ8* bytes, int cols, CpuIsa limit) {
#ifdef FLYX_COLD_X86
  if (cold_cpu().avx2 && limit >= CpuIsa::avx2 && cols % 32 == 0)
    return cold_simd::round_groups_avx2(input, bytes, cols);
#endif
  (void)limit;
  for (int i = 0; i < cols; i += 32) {
    ColdQ8 packed{};
    const int count = std::min(32, cols - i);
    ops::round_q8_group(input + i, count, packed.q, packed.d);
    bytes[i / 32] = packed;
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

float cold_tree32(const float* l) {
  float p[16], q[8], r[4], s[2];
  for (int i = 0; i < 16; ++i) p[i] = l[2 * i] + l[2 * i + 1];
  for (int i = 0; i < 8; ++i) q[i] = p[2 * i] + p[2 * i + 1];
  for (int i = 0; i < 4; ++i) r[i] = q[2 * i] + q[2 * i + 1];
  for (int i = 0; i < 2; ++i) s[i] = r[2 * i] + r[2 * i + 1];
  return s[0] + s[1];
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
  round_groups(input, out, cols, limit);
}

namespace {

void interleave_iq_row(int dtype, const uint8_t* codes, const uint8_t* scales, int cols, uint8_t* dst) {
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

bool project_iq(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales, size_t scale_stride,
                int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows, int n_rows, float gain,
                float* out, size_t ld_out, uint8_t* scratch, CpuIsa limit) {
  if (!scratch) return false;
  cold_simd::QuantKernels k;  // none: the scalar form, a row at a time
  (void)limit;
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx2 && limit >= CpuIsa::avx2)
    k = cpu.vnni && limit >= CpuIsa::avx512 ? cold_simd::iq_avx512_vnni(dtype) : cold_simd::iq_avx2(dtype);
#endif
  for (int r = 0; r < n_rows;) {
    const int left = n_rows - r;
    const int n = !k.one ? 1 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
    for (int c = c0; c < c1; ++c) {
      interleave_iq_row(dtype, payload + size_t(c) * payload_stride, scales + size_t(c) * scale_stride, cols, scratch);
      float sums[8];
      if (n > 1)
        k.rows[n == 8 ? 2 : n == 4 ? 1 : 0](scratch, in + r, cols, sums);
      else
        sums[0] = k.one ? k.one(scratch, in[r], cols) : iq_q8_dot_scalar(dtype, scratch, in[r], cols);
      for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
    }
    r += n;
  }
  return true;
}

}  // namespace

bool cold_split_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                        size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows,
                        int n_rows, float gain, float* out, size_t ld_out, uint8_t* scratch, CpuIsa limit) {
  // Q4_K's rows are q4k_panel.h's kernels' and bf16 rows cold_bf16_project's, each with inputs of its own.
  if (!cold_split_dot_type(dtype) || dtype == FLYX_DT_GGML_Q4_K || dtype == kColdBf16Rows) return false;
  if (cols <= 0 || cols % cold_split_block_align(dtype) != 0) return false;
  if (n_rows <= 0 || c1 <= c0) return true;
  if (dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_NVFP4 || dtype == FLYX_DT_GGML_MXFP4)
    return cold_split_q8_project(dtype, payload, payload_stride, scales, scale_stride, c0, c1, cols, in, out_rows,
                                 n_rows, gain, out, ld_out, limit);
  return project_iq(dtype, payload, payload_stride, scales, scale_stride, c0, c1, cols, in, out_rows, n_rows, gain, out,
                    ld_out, scratch, limit);
}

namespace {
// One projection's rates; `least`: the inputs' least value of 16 in turn (0: none below zero).
Q4KPanelRates split_rates(int dtype, int threads, CpuIsa limit, size_t stream_bytes, int least) {
  constexpr int kHidden = 2048, kBatch = cold_simd::kMaxTile, kGroups = kHidden / 32;
  const size_t p_row = cold_row_payload_bytes(dtype, kHidden), s_row = cold_row_scale_bytes(dtype, kHidden);
  std::vector<ColdQ8> x(size_t(kBatch) * kGroups);
  const ColdQ8* in[kBatch];
  int out_rows[kBatch];
  for (int r = 0; r < kBatch; ++r) {
    float row[kHidden];
    for (int k = 0; k < kHidden; ++k) row[k] = 0.0625f * float(((r * 7 + k) & 15) + least);
    prepare_cold_q8(row, x.data() + size_t(r) * kGroups, kHidden, limit);
    in[r] = x.data() + size_t(r) * kGroups;
    out_rows[r] = r;
  }
  return cold_rows_rates(
      threads, p_row + s_row, kHidden, kBatch, stream_bytes,
      [&](uint8_t* planes, int rows, int c0, int c1) {
        // Codes of every value, for the types that look theirs up; scales of ordinary size (0x38, 0x3838 as binary16).
        std::mt19937 rng(static_cast<unsigned>(c0) + 1u);
        for (size_t at = size_t(c0) * p_row; at < size_t(c1) * p_row; at += 4) {
          const uint32_t codes = rng();
          std::memcpy(planes + at, &codes, 4);
        }
        std::memset(planes + size_t(rows) * p_row + size_t(c0) * s_row, 0x38, size_t(c1 - c0) * s_row);
      },
      [&](const uint8_t* planes, int rows, int c0, int c1, int M, float* y) {
        uint8_t scratch[cold_split_scratch_bytes(kHidden)];
        cold_split_project(dtype, planes, p_row, planes + size_t(rows) * p_row, s_row, c0, c1, kHidden, in, out_rows, M,
                           1.f, y, size_t(rows), scratch, limit);
      });
}
}  // namespace

Q4KPanelRates measure_cold_split_rates(int dtype, int threads, CpuIsa limit, size_t stream_bytes) {
  Q4KPanelRates r = split_rates(dtype, threads, limit, stream_bytes, -8);
  if (dtype != FLYX_DT_GGML_MXFP4) return r;
  // Squared ReLU leaves nonnegative inputs to the down, so the single-row kernel can drop the integer
  // offset there. The up and down have the same weight bytes: take the mean time of the two.
  const Q4KPanelRates down = split_rates(dtype, threads, limit, stream_bytes, 0);
  const auto mean = [](double a, double b) { return a > 0 && b > 0 ? 2 / (1 / a + 1 / b) : 0; };
  r.bw_gbs = mean(r.bw_gbs, down.bw_gbs), r.gflops = mean(r.gflops, down.gflops);
  return r;
}
}  // namespace flyx::cuda
