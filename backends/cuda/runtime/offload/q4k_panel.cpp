// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Baseline x86-64 (and portable scalar) implementation and runtime ISA dispatcher for CPU Q4_K 16-row panel SIMD.
// Compiled without AVX2/AVX-512 flags; enters a per-ISA set only after cold_cpu() confirms host support.
#include "backends/cuda/runtime/offload/q4k_panel_simd.h"
#include "backends/cuda/runtime/offload/cold_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "ops/dtype/ggml.h"

namespace flyx::cuda {
namespace {

using q4k_simd::IsaSet;
using q4k_simd::PanelCudaTable;
using q4k_simd::PanelQ8KTable;
using q4k_simd::UnrepackedQ8KTable;

inline float f16_to_f32(uint16_t bits) { return cold_half_values()[bits]; }

// Fixed balanced binary tree over 32 warp-lane streams: xor 1, 2, 4, 8, 16 (matches CUDA warp_tree_sum bit-for-bit).
inline float tree32_warp(const float* l) {
  float p[16], q[8], r[4], s[2];
  for (int i = 0; i < 16; ++i) p[i] = l[2 * i] + l[2 * i + 1];
  for (int i = 0; i < 8; ++i) q[i] = p[2 * i] + p[2 * i + 1];
  for (int i = 0; i < 4; ++i) r[i] = q[2 * i] + q[2 * i + 1];
  for (int i = 0; i < 2; ++i) s[i] = r[2 * i] + r[2 * i + 1];
  return s[0] + s[1];
}

void quantize_q8k_sb_scalar(const float* x, Q8KBlock& out) {
  float peak = 0.f;
  for (int i = 0; i < 256; ++i) {
    const float a = std::fabs(x[i]);
    if (a > peak) peak = a;  // NaN never wins
  }
  const float d = peak / 127.f;
  out = {};
  if (!(d > 0.f) || !std::isfinite(d)) return;
  out.d = d;
  for (int g = 0; g < 8; ++g) {
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) {
      const float v = x[32 * g + i];
      const float qf = std::isfinite(v) ? std::nearbyint(v / d) : 0.f;
      const int8_t qi = static_cast<int8_t>(std::clamp(qf, -127.f, 127.f));
      out.qs[32 * g + i] = qi;
      sum += int32_t(qi);
    }
    out.bsum32[g] = static_cast<int16_t>(sum);
  }
}

void quantize_q8_cuda_sb_scalar(const float* x, Q8CudaSB& out) {
  out = {};
  for (int g = 0; g < 8; ++g) {
    const float* xg = x + 32 * g;
    float peak = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(xg[i]);
      if (a > peak) peak = a;
    }
    const float d = peak / 127.f;
    if (!(d > 0.f) || !std::isfinite(d)) continue;
    out.d[g] = d;
    int32_t s16_0 = 0, s16_1 = 0;
    for (int i = 0; i < 32; ++i) {
      const float v = xg[i];
      const float qf = std::isfinite(v) ? std::nearbyint(v / d) : 0.f;
      const int8_t qi = static_cast<int8_t>(std::clamp(qf, -127.f, 127.f));
      out.q[g][i] = qi;
      if (i < 16)
        s16_0 += int32_t(qi);
      else
        s16_1 += int32_t(qi);
    }
    out.ds_sum[g] = (d * float(s16_0)) + (d * float(s16_1));
  }
}

void repack_one_panel_split(const uint8_t* payload, size_t payload_stride, const uint8_t* scales, size_t scale_stride,
                            int n_sb, int p, int r_lo, int r_hi, Q4KPanelSB* dst_panel) {
  const int r0 = p * kQ4KPanelRows;
  for (int sb = 0; sb < n_sb; ++sb) {
    Q4KPanelSB& dst = dst_panel[sb];
    std::memset(&dst, 0, sizeof(Q4KPanelSB));
    for (int r = r_lo; r < r_hi; ++r) {
      ops::ggml::block_q4_K b;
      std::memcpy(&b, payload + size_t(r0 + r) * payload_stride + size_t(sb) * sizeof(ops::ggml::block_q4_K),
                  sizeof(b));
      if (scales) {
        const uint8_t* sp = scales + size_t(r0 + r) * scale_stride + size_t(sb) * 4;
        std::memcpy(&dst.d[r], sp, 2);
        std::memcpy(&dst.dmin[r], sp + 2, 2);
      } else {
        dst.d[r] = b.data.data.d;
        dst.dmin[r] = b.data.data.dmin;
      }
      for (int g = 0; g < 8; ++g) {
        int sc = 0, mn = 0;
        ops::ggml::k_scale_min(b.scales, g, &sc, &mn);
        dst.scales[g][r] = static_cast<uint8_t>(sc);
        dst.mins[g][r] = static_cast<uint8_t>(mn);
        const uint8_t* src_q = b.qs + (g >> 1) * 32;
        const int shift = (g & 1) * 4;
        for (int c = 0; c < 4; ++c) {
          for (int k = 0; k < 4; ++k) {
            const uint8_t lo = static_cast<uint8_t>((src_q[8 * c + k] >> shift) & 0x0F);
            const uint8_t hi = static_cast<uint8_t>((src_q[8 * c + 4 + k] >> shift) & 0x0F);
            dst.qs[g][c][4 * r + k] = static_cast<uint8_t>(lo | (hi << 4));
          }
        }
      }
    }
  }
}

// Scalar reference for repacked 16-row panel (q8k_fast): defines exact bits for every SIMD ISA.
template <int M>
void panel_q8k_scalar(const Q4KPanelSB* panel, int n_sb, const Q8KBlock* const* A, float* Y_base, int ld_y,
                      int valid_rows) {
  float acc[M][kQ4KPanelRows]{};
  for (int sb_idx = 0; sb_idx < n_sb; ++sb_idx) {
    const Q4KPanelSB& sb = panel[sb_idx];
    int32_t super_q[M][kQ4KPanelRows]{};
    int32_t super_m[M][kQ4KPanelRows]{};
    for (int g = 0; g < 8; ++g) {
      int32_t dot[M][kQ4KPanelRows]{};
      for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < valid_rows; ++r) {
          for (int k = 0; k < 4; ++k) {
            const uint8_t byte = sb.qs[g][c][4 * r + k];
            const int32_t w_lo = int32_t(byte & 0x0F);
            const int32_t w_hi = int32_t(byte >> 4);
            for (int m = 0; m < M; ++m) {
              const int8_t* ax = A[m][sb_idx].qs + 32 * g + 8 * c;
              dot[m][r] += w_lo * int32_t(ax[k]) + w_hi * int32_t(ax[4 + k]);
            }
          }
        }
      }
      for (int r = 0; r < valid_rows; ++r) {
        const int32_t sc = int32_t(sb.scales[g][r]);
        const int32_t mn = int32_t(sb.mins[g][r]);
        for (int m = 0; m < M; ++m) {
          super_q[m][r] += sc * dot[m][r];
          super_m[m][r] += mn * int32_t(A[m][sb_idx].bsum32[g]);
        }
      }
    }
    for (int r = 0; r < valid_rows; ++r) {
      const float dw = f16_to_f32(sb.d[r]);
      const float neg_dm = -f16_to_f32(sb.dmin[r]);
      for (int m = 0; m < M; ++m) {
        const float da = A[m][sb_idx].d;
        acc[m][r] = std::fma(float(super_q[m][r]), dw * da, acc[m][r]);
        acc[m][r] = std::fma(float(super_m[m][r]), neg_dm * da, acc[m][r]);
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    float* row_out = Y_base + size_t(m) * size_t(ld_y);
    for (int r = 0; r < valid_rows; ++r) row_out[r] = acc[m][r];
  }
}

// Scalar reference for repacked 16-row panel (cuda_exact): exact 32-stream FQ4_K + tree32_warp (0 ULP vs CUDA).
template <int M>
void panel_cuda_scalar(const Q4KPanelSB* panel, int n_sb, const Q8CudaSB* const* A, float* Y_base, int ld_y,
                       int valid_rows) {
  float streams[M][kQ4KPanelRows][32]{};
  for (int sb_idx = 0; sb_idx < n_sb; ++sb_idx) {
    const Q4KPanelSB& sb = panel[sb_idx];
    const int s_base = (sb_idx & 3) << 3;
    for (int r = 0; r < valid_rows; ++r) {
      const float d0 = f16_to_f32(sb.d[r]);
      const float neg_d1 = -f16_to_f32(sb.dmin[r]);
      for (int g = 0; g < 8; ++g) {
        const float f_coef = d0 * float(sb.scales[g][r]);
        const float m_coef = neg_d1 * float(sb.mins[g][r]);
        const int l = s_base + g;
        for (int m = 0; m < M; ++m) {
          int32_t dot = 0;
          const int8_t* ax = A[m][sb_idx].q[g];
          for (int c = 0; c < 4; ++c) {
            for (int k = 0; k < 4; ++k) {
              const uint8_t byte = sb.qs[g][c][4 * r + k];
              dot += int32_t(byte & 0x0F) * int32_t(ax[8 * c + k]) +
                     int32_t(byte >> 4) * int32_t(ax[8 * c + 4 + k]);
            }
          }
          float& st = streams[m][r][l];
          st = std::fma(float(dot), A[m][sb_idx].d[g] * f_coef, st);
          st = std::fma(A[m][sb_idx].ds_sum[g], m_coef, st);
        }
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    float* row_out = Y_base + size_t(m) * size_t(ld_y);
    for (int r = 0; r < valid_rows; ++r) row_out[r] = tree32_warp(streams[m][r]);
  }
}

template <int M>
void unrepacked_q8k_scalar_tile(const uint8_t* raw_row, const Q8KBlock* const* A, int n_sb, float* out) {
  for (int m = 0; m < M; ++m) out[m] = q4k_unrepacked_q8k_dot_scalar(raw_row, A[m], n_sb * 256);
}

template <size_t... I>
constexpr PanelQ8KTable make_panel_q8k_scalar(std::index_sequence<I...>) {
  return {&panel_q8k_scalar<int(I) + 1>...};
}
template <size_t... I>
constexpr PanelCudaTable make_panel_cuda_scalar(std::index_sequence<I...>) {
  return {&panel_cuda_scalar<int(I) + 1>...};
}
template <size_t... I>
constexpr UnrepackedQ8KTable make_unrepacked_q8k_scalar(std::index_sequence<I...>) {
  return {&unrepacked_q8k_scalar_tile<int(I) + 1>...};
}

constexpr PanelQ8KTable kPanelQ8KScalar = make_panel_q8k_scalar(std::make_index_sequence<kQ4KPanelMaxM>());
constexpr PanelCudaTable kPanelCudaScalar = make_panel_cuda_scalar(std::make_index_sequence<kQ4KPanelMaxM>());
constexpr UnrepackedQ8KTable kUnrepackedQ8KScalar =
    make_unrepacked_q8k_scalar(std::make_index_sequence<kQ4KPanelMaxM>());
constexpr IsaSet kScalarSet{&kPanelQ8KScalar, &kPanelCudaScalar, &kUnrepackedQ8KScalar};

const IsaSet* select_set(Q4KPanelIsa isa) {
  const Q4KPanelIsa resolved = q4k_panel_resolve_isa(isa);
#ifdef FLYX_COLD_X86
  switch (resolved) {
    case Q4KPanelIsa::avx512_vnni: return q4k_simd::avx512vnni_set();
    case Q4KPanelIsa::avx512: return q4k_simd::avx512_set();
    case Q4KPanelIsa::avx_vnni: return q4k_simd::avxvnni_set();
    case Q4KPanelIsa::avx2: return q4k_simd::avx2_set();
    default: break;
  }
#endif
  (void)resolved;
  return &kScalarSet;
}

}  // namespace

bool q4k_panel_isa_available(Q4KPanelIsa isa) {
  if (isa == Q4KPanelIsa::auto_best || isa == Q4KPanelIsa::scalar) return true;
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  switch (isa) {
    case Q4KPanelIsa::avx2: return cpu.avx2;
    case Q4KPanelIsa::avx_vnni: return cpu.avx_vnni && q4k_simd::avxvnni_set() != nullptr;
    case Q4KPanelIsa::avx512: return cpu.avx512;
    case Q4KPanelIsa::avx512_vnni: return cpu.vnni && q4k_simd::avx512vnni_set() != nullptr;
    default: break;
  }
#endif
  return false;
}

Q4KPanelIsa q4k_panel_resolve_isa(Q4KPanelIsa isa) {
  if (isa != Q4KPanelIsa::auto_best) {
    if (q4k_panel_isa_available(isa)) return isa;
    // Fallback ladder when an unavailable ISA is explicitly requested.
    if (isa == Q4KPanelIsa::avx512_vnni && q4k_panel_isa_available(Q4KPanelIsa::avx512)) return Q4KPanelIsa::avx512;
    if ((isa == Q4KPanelIsa::avx512_vnni || isa == Q4KPanelIsa::avx512 || isa == Q4KPanelIsa::avx_vnni) &&
        q4k_panel_isa_available(Q4KPanelIsa::avx_vnni))
      return Q4KPanelIsa::avx_vnni;
    if (q4k_panel_isa_available(Q4KPanelIsa::avx2)) return Q4KPanelIsa::avx2;
    return Q4KPanelIsa::scalar;
  }
  if (q4k_panel_isa_available(Q4KPanelIsa::avx512_vnni)) return Q4KPanelIsa::avx512_vnni;
  if (q4k_panel_isa_available(Q4KPanelIsa::avx512)) return Q4KPanelIsa::avx512;
  if (q4k_panel_isa_available(Q4KPanelIsa::avx_vnni)) return Q4KPanelIsa::avx_vnni;
  if (q4k_panel_isa_available(Q4KPanelIsa::avx2)) return Q4KPanelIsa::avx2;
  return Q4KPanelIsa::scalar;
}

Q4KPanelIsa q4k_panel_isa_from_cpu_isa(CpuIsa limit) {
  if (limit == CpuIsa::scalar) return Q4KPanelIsa::scalar;
  if (limit == CpuIsa::avx2) {
    if (q4k_panel_isa_available(Q4KPanelIsa::avx_vnni)) return Q4KPanelIsa::avx_vnni;
    if (q4k_panel_isa_available(Q4KPanelIsa::avx2)) return Q4KPanelIsa::avx2;
    return Q4KPanelIsa::scalar;
  }
  return q4k_panel_resolve_isa(Q4KPanelIsa::auto_best);
}

const char* q4k_panel_isa_name(Q4KPanelIsa isa) {
  switch (isa) {
    case Q4KPanelIsa::auto_best: return "auto";
    case Q4KPanelIsa::scalar: return "scalar";
    case Q4KPanelIsa::avx2: return "avx2";
    case Q4KPanelIsa::avx_vnni: return "avx_vnni";
    case Q4KPanelIsa::avx512: return "avx512";
    case Q4KPanelIsa::avx512_vnni: return "avx512_vnni";
  }
  return "unknown";
}

Q4KPanelIsa q4k_panel_isa_limit(int simd_bits) {
  if (simd_bits >= 512) return q4k_panel_isa_from_cpu_isa(CpuIsa::avx512);
  if (simd_bits >= 256) return q4k_panel_isa_from_cpu_isa(CpuIsa::avx2);
  return Q4KPanelIsa::scalar;
}

Q4KPanelMatrix repack_q4k_panels_split(const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                                       size_t scale_stride, int rows, int cols, ColdPool* pool) {
  if (rows < 0 || cols <= 0 || cols % 256 != 0)
    throw std::invalid_argument("repack_q4k_panels_split: rows must be >= 0 and cols a positive multiple of 256");
  Q4KPanelMatrix mat;
  mat.rows = rows;
  mat.cols = cols;
  mat.n_sb = cols / 256;
  mat.n_panels = (rows + kQ4KPanelRows - 1) / kQ4KPanelRows;
  if (mat.n_panels == 0) return mat;
  const size_t total_bytes = size_t(mat.n_panels) * size_t(mat.n_sb) * sizeof(Q4KPanelSB);
  mat.storage.resize(total_bytes + 64);
  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(mat.storage.data());
  const size_t pad = (64 - (raw_addr & 63u)) & 63u;
  mat.panels = reinterpret_cast<Q4KPanelSB*>(mat.storage.data() + pad);

  auto pack_p = [&](int p) {
    const int n_valid = std::min(kQ4KPanelRows, rows - p * kQ4KPanelRows);
    repack_one_panel_split(payload, payload_stride, scales, scale_stride, mat.n_sb, p, 0, n_valid,
                           mat.panels + size_t(p) * size_t(mat.n_sb));
  };
  if (pool && pool->threads() > 1 && mat.n_panels > 1) {
    const int chunk = std::max(1, std::min(8, mat.n_panels / (pool->threads() * 4)));
    const int tasks = (mat.n_panels + chunk - 1) / chunk;
    pool->run(tasks, [&](int t) {
      const int p0 = t * chunk;
      const int p1 = std::min(mat.n_panels, p0 + chunk);
      for (int p = p0; p < p1; ++p) pack_p(p);
    });
  } else {
    for (int p = 0; p < mat.n_panels; ++p) pack_p(p);
  }
  return mat;
}

Q4KPanelMatrix repack_q4k_panels(const uint8_t* raw_q4k, int rows, int cols, ColdPool* pool) {
  if (rows < 0 || cols <= 0 || cols % 256 != 0)
    throw std::invalid_argument("repack_q4k_panels: rows must be >= 0 and cols a positive multiple of 256");
  const size_t row_bytes = size_t(cols / 256) * sizeof(ops::ggml::block_q4_K);
  return repack_q4k_panels_split(raw_q4k, row_bytes, nullptr, 0, rows, cols, pool);
}

void quantize_q8k(const float* x, Q8KBlock* out, int cols, CpuIsa limit) {
  if (cols <= 0 || cols % 256 != 0) throw std::invalid_argument("quantize_q8k: cols must be a positive multiple of 256");
  const int n_sb = cols / 256;
#ifdef FLYX_COLD_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) {
    q4k_simd::quantize_q8k_avx2(x, out, n_sb);
    return;
  }
#endif
  (void)limit;
  for (int sb = 0; sb < n_sb; ++sb) quantize_q8k_sb_scalar(x + size_t(sb) * 256, out[sb]);
}

void quantize_q8_cuda(const float* x, Q8CudaSB* out, int cols, CpuIsa limit) {
  if (cols <= 0 || cols % 256 != 0)
    throw std::invalid_argument("quantize_q8_cuda: cols must be a positive multiple of 256");
  const int n_sb = cols / 256;
#ifdef FLYX_COLD_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) {
    q4k_simd::quantize_q8_cuda_avx2(x, out, n_sb);
    return;
  }
#endif
  (void)limit;
  for (int sb = 0; sb < n_sb; ++sb) quantize_q8_cuda_sb_scalar(x + size_t(sb) * 256, out[sb]);
}

void pack_q8_cuda_from_staged(const int8_t* q8_a, const float* q8_d, Q8CudaSB* out, int cols) {
  if (cols <= 0 || cols % 256 != 0)
    throw std::invalid_argument("pack_q8_cuda_from_staged: cols must be a positive multiple of 256");
  const int n_sb = cols / 256;
  for (int sb = 0; sb < n_sb; ++sb) {
    Q8CudaSB& dst = out[sb];
    for (int g = 0; g < 8; ++g) {
      const int grp = sb * 8 + g;
      const int8_t* src_q = q8_a + size_t(grp) * 32;
      const float d = q8_d[grp];
      std::memcpy(dst.q[g], src_q, 32);
      dst.d[g] = d;
      int32_t s16_0 = 0, s16_1 = 0;
      for (int i = 0; i < 16; ++i) s16_0 += int32_t(src_q[i]);
      for (int i = 16; i < 32; ++i) s16_1 += int32_t(src_q[i]);
      // Compiled with -ffp-contract=off (/fp:precise on MSVC): matches CUDA k_moe_stage_q8<true> + (ds.x + ds.y) 0 ULP.
      dst.ds_sum[g] = (d * float(s16_0)) + (d * float(s16_1));
    }
  }
}

void q4k_panel_gemm_q8k(const Q4KPanelMatrix& W, const Q8KBlock* const* A, int M, float* Y, int ld_y,
                        int panel_begin, int panel_end, Q4KPanelIsa isa) {
  if (M <= 0 || panel_end <= panel_begin) return;
  const IsaSet* set = select_set(isa);
  const PanelQ8KTable& tbl = *set->panel_q8k;
  const int p0 = std::max(0, panel_begin);
  const int p1 = std::min(W.n_panels, panel_end);
  for (int m0 = 0; m0 < M; m0 += kQ4KPanelMaxM) {
    const int tile_m = std::min(kQ4KPanelMaxM, M - m0);
    const q4k_simd::PanelQ8KFn fn = tbl[size_t(tile_m - 1)];
    for (int p = p0; p < p1; ++p) {
      const int row_base = p * kQ4KPanelRows;
      const int valid = std::min(kQ4KPanelRows, W.rows - row_base);
      fn(W.panel(p), W.n_sb, A + m0, Y + size_t(m0) * size_t(ld_y) + size_t(row_base), ld_y, valid);
    }
  }
}

void q4k_panel_gemm_cuda_exact(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                               int panel_begin, int panel_end, Q4KPanelIsa isa) {
  if (M <= 0 || panel_end <= panel_begin) return;
  const IsaSet* set = select_set(isa);
  const PanelCudaTable& tbl = *set->panel_cuda;
  const int p0 = std::max(0, panel_begin);
  const int p1 = std::min(W.n_panels, panel_end);
  for (int m0 = 0; m0 < M; m0 += kQ4KPanelMaxM) {
    const int tile_m = std::min(kQ4KPanelMaxM, M - m0);
    const q4k_simd::PanelCudaFn fn = tbl[size_t(tile_m - 1)];
    for (int p = p0; p < p1; ++p) {
      const int row_base = p * kQ4KPanelRows;
      const int valid = std::min(kQ4KPanelRows, W.rows - row_base);
      fn(W.panel(p), W.n_sb, A + m0, Y + size_t(m0) * size_t(ld_y) + size_t(row_base), ld_y, valid);
    }
  }
}

void q4k_panel_project_cuda_exact(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, const int* out_rows, int M,
                                  float gain, float* out, size_t ld_out, int c0, int c1, Q4KPanelIsa isa) {
  if (M <= 0 || W.rows <= 0 || W.n_sb <= 0) return;
  c0 = std::max(0, c0);
  c1 = std::min(W.rows, c1);
  if (c1 <= c0) return;
  const IsaSet* set = select_set(isa);
  const PanelCudaTable& tbl = *set->panel_cuda;
  const int p_begin = c0 / kQ4KPanelRows;
  const int p_end = (c1 + kQ4KPanelRows - 1) / kQ4KPanelRows;
  // L2 strip tiling across panels so M > 8 reuses L2-resident panel weights while keeping row-count invariance.
  constexpr int kStripPanels = 8;
  for (int ps = p_begin; ps < p_end; ps += kStripPanels) {
    const int pe = std::min(p_end, ps + kStripPanels);
    for (int m0 = 0; m0 < M; m0 += kQ4KPanelMaxM) {
      const int tile_m = std::min(kQ4KPanelMaxM, M - m0);
      const q4k_simd::PanelCudaFn fn = tbl[size_t(tile_m - 1)];
      for (int p = ps; p < pe; ++p) {
        const int row_base = p * kQ4KPanelRows;
        const int r_lo = std::max(0, c0 - row_base);
        const int r_hi = std::min(kQ4KPanelRows, c1 - row_base);
        alignas(64) float tile_buf[kQ4KPanelMaxM * kQ4KPanelRows];
        fn(W.panel(p), W.n_sb, A + m0, tile_buf, kQ4KPanelRows, r_hi);
        for (int i = 0; i < tile_m; ++i) {
          float* dst = out + size_t(out_rows[m0 + i]) * ld_out + size_t(row_base);
          const float* src = tile_buf + size_t(i) * kQ4KPanelRows;
          for (int r = r_lo; r < r_hi; ++r) dst[r] = gain * src[r];
        }
      }
    }
  }
}

bool q4k_split_project_cuda_exact(const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                                  size_t scale_stride, int rows, int cols, const Q8CudaSB* const* A,
                                  const int* out_rows, int M, float gain, float* out, size_t ld_out, int c0, int c1,
                                  Q4KPanelIsa isa) {
  if (!payload || cols <= 0 || (cols % 256) != 0) return false;
  if (M <= 0 || rows <= 0) return true;
  c0 = std::max(0, c0);
  c1 = std::min(rows, c1);
  if (c1 <= c0) return true;
  const int n_sb = cols / 256;
  const int p_begin = c0 / kQ4KPanelRows;
  const int p_end = (c1 + kQ4KPanelRows - 1) / kQ4KPanelRows;
  const IsaSet* set = select_set(isa);
  const PanelCudaTable& tbl = *set->panel_cuda;

  constexpr int kStackMaxSB = 16;  // covers cols <= 4096 with zero heap allocation (~37.9 KB on stack)
  alignas(64) Q4KPanelSB stack_panel[kStackMaxSB];
  std::vector<uint8_t> dyn_storage;
  Q4KPanelSB* panel_buf = stack_panel;
  if (n_sb > kStackMaxSB) {
    try {
      dyn_storage.resize(size_t(n_sb) * sizeof(Q4KPanelSB) + 64);
      const uintptr_t addr = reinterpret_cast<uintptr_t>(dyn_storage.data());
      const size_t pad = (64 - (addr & 63u)) & 63u;
      panel_buf = reinterpret_cast<Q4KPanelSB*>(dyn_storage.data() + pad);
    } catch (const std::bad_alloc&) {
      // Zero-allocation OOM fallback: exact scalar split-plane 32-stream FQ4_K dot (0-ULP identical).
      for (int c = c0; c < c1; ++c) {
        const uint8_t* pr = payload + size_t(c) * payload_stride;
        const uint8_t* sr = scales ? (scales + size_t(c) * scale_stride) : nullptr;
        for (int m = 0; m < M; ++m) {
          out[size_t(out_rows[m]) * ld_out + size_t(c)] =
              gain * q4k_unrepacked_cuda_exact_dot_scalar_split(pr, sr, A[m], cols);
        }
      }
      return true;
    }
  }

  for (int p = p_begin; p < p_end; ++p) {
    const int row_base = p * kQ4KPanelRows;
    const int r_lo = std::max(0, c0 - row_base);
    const int r_hi = std::min(kQ4KPanelRows, c1 - row_base);
    repack_one_panel_split(payload, payload_stride, scales, scale_stride, n_sb, p, r_lo, r_hi, panel_buf);
    for (int m0 = 0; m0 < M; m0 += kQ4KPanelMaxM) {
      const int tile_m = std::min(kQ4KPanelMaxM, M - m0);
      const q4k_simd::PanelCudaFn fn = tbl[size_t(tile_m - 1)];
      alignas(64) float tile_buf[kQ4KPanelMaxM * kQ4KPanelRows];
      fn(panel_buf, n_sb, A + m0, tile_buf, kQ4KPanelRows, r_hi);
      for (int i = 0; i < tile_m; ++i) {
        float* dst = out + size_t(out_rows[m0 + i]) * ld_out + size_t(row_base);
        const float* src = tile_buf + size_t(i) * kQ4KPanelRows;
        for (int r = r_lo; r < r_hi; ++r) dst[r] = gain * src[r];
      }
    }
  }
  return true;
}

void q4k_panel_gemm_q8k_mt(const Q4KPanelMatrix& W, const Q8KBlock* const* A, int M, float* Y, int ld_y,
                           ColdPool* pool, Q4KPanelIsa isa) {
  if (M <= 0 || W.n_panels <= 0) return;
  if (!pool || pool->threads() <= 1 || W.n_panels <= 1) {
    q4k_panel_gemm_q8k(W, A, M, Y, ld_y, 0, W.n_panels, isa);
    return;
  }
  const int chunk = std::max(1, std::min(16, W.n_panels / (pool->threads() * 4)));
  const int tasks = (W.n_panels + chunk - 1) / chunk;
  pool->run(tasks, [&](int t) {
    const int p0 = t * chunk;
    const int p1 = std::min(W.n_panels, p0 + chunk);
    q4k_panel_gemm_q8k(W, A, M, Y, ld_y, p0, p1, isa);
  });
}

void q4k_panel_gemm_cuda_exact_mt(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                                  ColdPool* pool, Q4KPanelIsa isa) {
  if (M <= 0 || W.n_panels <= 0) return;
  if (!pool || pool->threads() <= 1 || W.n_panels <= 1) {
    q4k_panel_gemm_cuda_exact(W, A, M, Y, ld_y, 0, W.n_panels, isa);
    return;
  }
  const int chunk = std::max(1, std::min(16, W.n_panels / (pool->threads() * 4)));
  const int tasks = (W.n_panels + chunk - 1) / chunk;
  pool->run(tasks, [&](int t) {
    const int p0 = t * chunk;
    const int p1 = std::min(W.n_panels, p0 + chunk);
    q4k_panel_gemm_cuda_exact(W, A, M, Y, ld_y, p0, p1, isa);
  });
}

float q4k_unrepacked_q8k_dot_scalar(const uint8_t* raw_row, const Q8KBlock* a, int cols) {
  const int n_sb = cols / 256;
  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    ops::ggml::block_q4_K b;
    std::memcpy(&b, raw_row + size_t(sb) * sizeof(b), sizeof(b));
    const float dw = f16_to_f32(b.data.data.d);
    const float neg_dm = -f16_to_f32(b.data.data.dmin);
    int32_t sq = 0, sm = 0;
    for (int g = 0; g < 8; ++g) {
      int sc = 0, mn = 0;
      ops::ggml::k_scale_min(b.scales, g, &sc, &mn);
      const uint8_t* src_q = b.qs + (g >> 1) * 32;
      const int shift = (g & 1) * 4;
      const int8_t* ax = a[sb].qs + 32 * g;
      int32_t dot = 0;
      for (int i = 0; i < 32; ++i) dot += int32_t((src_q[i] >> shift) & 0x0F) * int32_t(ax[i]);
      sq += sc * dot;
      sm += mn * int32_t(a[sb].bsum32[g]);
    }
    const float da = a[sb].d;
    acc = std::fma(float(sq), dw * da, acc);
    acc = std::fma(float(sm), neg_dm * da, acc);
  }
  return acc;
}

Q4KPanelRates measure_q4k_panel_rates(int threads, CpuIsa limit, size_t stream_bytes) {
  Q4KPanelRates out{};
  threads = std::max(1, threads);
  const Q4KPanelIsa isa = q4k_panel_isa_from_cpu_isa(limit);
  constexpr int kHidden = 2048;
  constexpr int kNSB = kHidden / 256;
  constexpr size_t kPanelBytes = size_t(kNSB) * sizeof(Q4KPanelSB);
  const int n_panels = std::max(64, int((stream_bytes + kPanelBytes - 1) / kPanelBytes));

  Q4KPanelMatrix mat;
  mat.rows = n_panels * kQ4KPanelRows;
  mat.cols = kHidden;
  mat.n_sb = kNSB;
  mat.n_panels = n_panels;
  try {
    mat.storage.resize(size_t(n_panels) * kPanelBytes + 64);
  } catch (const std::bad_alloc&) {
    return out;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(mat.storage.data());
  const size_t pad = (64 - (addr & 63u)) & 63u;
  mat.panels = reinterpret_cast<Q4KPanelSB*>(mat.storage.data() + pad);

  ColdPool pool(threads, 200);
  // Populate panels in parallel so pages are faulted and non-zero (avoids OS zero-page sharing).
  {
    const int init_tasks = std::min(n_panels, threads * 4);
    auto init_range = [&](int t) {
      const int p0 = int(size_t(n_panels) * size_t(t) / size_t(init_tasks));
      const int p1 = int(size_t(n_panels) * size_t(t + 1) / size_t(init_tasks));
      for (int p = p0; p < p1; ++p) {
        Q4KPanelSB* pan = mat.panels + size_t(p) * size_t(kNSB);
        for (int sb = 0; sb < kNSB; ++sb) {
          Q4KPanelSB& b = pan[sb];
          for (int r = 0; r < kQ4KPanelRows; ++r) {
            b.d[r] = uint16_t(0x2800u | ((p + r + sb) & 0x01FFu));
            b.dmin[r] = uint16_t(0x2400u | ((p * 3 + r + sb) & 0x01FFu));
          }
          std::memset(b.scales, 17, sizeof(b.scales));
          std::memset(b.mins, 9, sizeof(b.mins));
          std::memset(b.qs, 0x5a, sizeof(b.qs));
        }
      }
    };
    if (threads > 1 && init_tasks > 1) pool.run(init_tasks, init_range);
    else init_range(0);
  }

  constexpr int kBatch = kQ4KPanelMaxM;
  std::vector<float> xs(size_t(kBatch) * kHidden);
  for (int m = 0; m < kBatch; ++m)
    for (int k = 0; k < kHidden; ++k) xs[size_t(m) * kHidden + size_t(k)] = 0.0625f * float(((m * 7 + k) & 15) - 8);
  std::vector<Q8CudaSB> a_buf(size_t(kBatch) * kNSB);
  const Q8CudaSB* a_ptrs[kBatch];
  for (int m = 0; m < kBatch; ++m) {
    quantize_q8_cuda(xs.data() + size_t(m) * kHidden, a_buf.data() + size_t(m) * kNSB, kHidden, limit);
    a_ptrs[m] = a_buf.data() + size_t(m) * kNSB;
  }

  // 1. Cold-DRAM M=1 raw Q4_K streaming bandwidth (GB/s): best of 3 timed passes after 1 warmup.
  std::vector<float> y(size_t(mat.rows), 0.f);
  double best_bw_s = 0.0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto t0 = std::chrono::steady_clock::now();
    q4k_panel_gemm_cuda_exact_mt(mat, a_ptrs, 1, y.data(), mat.rows, &pool, isa);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass > 0 && (best_bw_s == 0.0 || s < best_bw_s)) best_bw_s = s;
  }
  if (best_bw_s > 0.0) out.bw_gbs = double(mat.raw_bytes()) / best_bw_s / 1e9;

  // 2. L2-resident M=8 compute ceiling (GFLOP/s): 16 panels (~303 KB) hot in L2, best of 3 passes after 1 warmup.
  constexpr int kL2Panels = 16;
  constexpr int kTaskPanels = 4;
  const int n_tasks = std::max(64, threads * 32);
  const IsaSet* set = select_set(isa);
  const q4k_simd::PanelCudaFn fn8 = (*set->panel_cuda)[kBatch - 1];
  std::atomic<float> sink{0.f};
  double best_comp_s = 0.0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto t0 = std::chrono::steady_clock::now();
    auto work = [&](int t) {
      alignas(64) float tile[kBatch * kQ4KPanelRows];
      float local = 0.f;
      const int p_start = (t * kTaskPanels) & (kL2Panels - 1);
      for (int i = 0; i < kTaskPanels; ++i) {
        const int p = (p_start + i) & (kL2Panels - 1);
        fn8(mat.panel(p), kNSB, a_ptrs, tile, kQ4KPanelRows, kQ4KPanelRows);
        local += tile[0];
      }
      sink.store(local, std::memory_order_relaxed);
    };
    if (threads > 1) pool.run(n_tasks, work);
    else
      for (int t = 0; t < n_tasks; ++t) work(t);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass > 0 && (best_comp_s == 0.0 || s < best_comp_s)) best_comp_s = s;
  }
  const double total_flops = 2.0 * double(n_tasks) * double(kTaskPanels) * double(kQ4KPanelRows) * double(kBatch) *
                             double(kHidden);
  if (best_comp_s > 0.0) out.gflops = total_flops / best_comp_s / 1e9;
  volatile float keep = y[0] + sink.load(std::memory_order_relaxed);
  (void)keep;
  return out;
}

Q4KPanelRates measure_q4k_rows_rates(int threads, CpuIsa limit, size_t stream_bytes) {
  Q4KPanelRates out{};
  threads = std::max(1, threads);
  const Q4KPanelIsa isa = q4k_panel_isa_from_cpu_isa(limit);
  constexpr int kHidden = 2048;
  constexpr int kNSB = kHidden / 256;
  constexpr size_t kRowBytes = size_t(kNSB) * sizeof(ops::ggml::block_q4_K);
  constexpr int kPiece = 64;  // rows a task
  const int n_rows = std::max(16 * kPiece, int((stream_bytes + kRowBytes - 1) / kRowBytes));
  const int n_pieces = (n_rows + kPiece - 1) / kPiece;
  std::vector<uint8_t> W;
  try {
    W.resize(size_t(n_rows) * kRowBytes);
  } catch (const std::bad_alloc&) {
    return out;
  }
  ColdPool pool(threads, 200);
  const auto run = [&](int n, const std::function<void(int)>& fn) {
    if (threads > 1) pool.run(n, fn);
    else
      for (int i = 0; i < n; ++i) fn(i);
  };
  // Rows written in parallel so pages are faulted and non-zero (avoids OS zero-page sharing).
  run(n_pieces, [&](int p) {
    for (int r = p * kPiece; r < std::min(n_rows, (p + 1) * kPiece); ++r)
      for (int sb = 0; sb < kNSB; ++sb) {
        ops::ggml::block_q4_K b{};
        b.data.data.d = uint16_t(0x2800u | ((r + sb) & 0x01FFu));
        b.data.data.dmin = uint16_t(0x2400u | ((r * 3 + sb) & 0x01FFu));
        std::memset(b.scales, 17, sizeof(b.scales));
        std::memset(b.qs, 0x5a, sizeof(b.qs));
        std::memcpy(W.data() + size_t(r) * kRowBytes + size_t(sb) * sizeof(b), &b, sizeof(b));
      }
  });

  constexpr int kBatch = 16;
  std::vector<float> xs(size_t(kBatch) * kHidden);
  for (int m = 0; m < kBatch; ++m)
    for (int k = 0; k < kHidden; ++k) xs[size_t(m) * kHidden + size_t(k)] = 0.0625f * float(((m * 7 + k) & 15) - 8);
  std::vector<Q8CudaSB> a_buf(size_t(kBatch) * kNSB);
  const Q8CudaSB* a_ptrs[kBatch];
  for (int m = 0; m < kBatch; ++m) {
    quantize_q8_cuda(xs.data() + size_t(m) * kHidden, a_buf.data() + size_t(m) * kNSB, kHidden, limit);
    a_ptrs[m] = a_buf.data() + size_t(m) * kNSB;
  }
  std::vector<Q8CudaT8> t_buf(q4k_rows_transposed_blocks(kBatch, kHidden));
  q4k_rows_transpose(a_ptrs, kBatch, kHidden, t_buf.data());

  // 1. Cold-DRAM M=1 raw Q4_K streaming bandwidth (GB/s): best of 3 timed passes after 1 warmup.
  std::vector<float> y(size_t(n_rows), 0.f);
  double best_bw_s = 0.0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto t0 = std::chrono::steady_clock::now();
    run(n_pieces, [&](int p) {
      const int r0 = p * kPiece;
      q4k_rows_cuda_exact(W.data(), kRowBytes, kHidden, a_ptrs, nullptr, 1, y.data(), size_t(n_rows), r0,
                          std::min(n_rows, r0 + kPiece), isa);
    });
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass > 0 && (best_bw_s == 0.0 || s < best_bw_s)) best_bw_s = s;
  }
  if (best_bw_s > 0.0) out.bw_gbs = double(W.size()) / best_bw_s / 1e9;

  // 2. L2-resident M=16 compute ceiling (GFLOP/s): 64 rows (~74 KB) hot in L2, 16 of them a task, best of 3 passes
  //    after 1 warmup.
  constexpr int kL2Rows = 64;
  constexpr int kTaskRows = 16;
  const int n_tasks = std::max(64, threads * 32);
  std::atomic<float> sink{0.f};
  double best_comp_s = 0.0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto t0 = std::chrono::steady_clock::now();
    run(n_tasks, [&](int t) {
      alignas(64) float tile[kBatch * kTaskRows];
      const int r0 = (t * kTaskRows) & (kL2Rows - 1);
      q4k_rows_cuda_exact(W.data() + size_t(r0) * kRowBytes, kRowBytes, kHidden, a_ptrs, t_buf.data(), kBatch, tile,
                          kTaskRows, 0, kTaskRows, isa);
      sink.store(tile[0], std::memory_order_relaxed);
    });
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass > 0 && (best_comp_s == 0.0 || s < best_comp_s)) best_comp_s = s;
  }
  const double total_flops = 2.0 * double(n_tasks) * double(kTaskRows) * double(kBatch) * double(kHidden);
  if (best_comp_s > 0.0) out.gflops = total_flops / best_comp_s / 1e9;
  volatile float keep = y[0] + sink.load(std::memory_order_relaxed);
  (void)keep;
  return out;
}

float q4k_unrepacked_cuda_exact_dot_scalar_split(const uint8_t* payload_row, const uint8_t* scales_row,
                                                 const Q8CudaSB* a, int cols) {
  const int n_sb = cols / 256;
  float streams[32]{};
  for (int sb = 0; sb < n_sb; ++sb) {
    ops::ggml::block_q4_K b;
    std::memcpy(&b, payload_row + size_t(sb) * sizeof(b), sizeof(b));
    uint16_t d_bits = b.data.data.d;
    uint16_t dmin_bits = b.data.data.dmin;
    if (scales_row) {
      std::memcpy(&d_bits, scales_row + size_t(sb) * 4, 2);
      std::memcpy(&dmin_bits, scales_row + size_t(sb) * 4 + 2, 2);
    }
    const float d0 = f16_to_f32(d_bits);
    const float neg_d1 = -f16_to_f32(dmin_bits);
    const int s_base = (sb & 3) << 3;
    for (int g = 0; g < 8; ++g) {
      int sc = 0, mn = 0;
      ops::ggml::k_scale_min(b.scales, g, &sc, &mn);
      const float f_coef = d0 * float(sc);
      const float m_coef = neg_d1 * float(mn);
      const uint8_t* src_q = b.qs + (g >> 1) * 32;
      const int shift = (g & 1) * 4;
      const int8_t* ax = a[sb].q[g];
      int32_t dot = 0;
      for (int i = 0; i < 32; ++i) dot += int32_t((src_q[i] >> shift) & 0x0F) * int32_t(ax[i]);
      float& st = streams[s_base + g];
      st = std::fma(float(dot), a[sb].d[g] * f_coef, st);
      st = std::fma(a[sb].ds_sum[g], m_coef, st);
    }
  }
  return tree32_warp(streams);
}

float q4k_unrepacked_cuda_exact_dot_scalar(const uint8_t* raw_row, const Q8CudaSB* a, int cols) {
  return q4k_unrepacked_cuda_exact_dot_scalar_split(raw_row, nullptr, a, cols);
}

void q4k_rows_transpose_row(const Q8CudaSB& a, int m, Q8CudaT8& t) {
  for (int g = 0; g < 8; ++g) {
    for (int k = 0; k < 8; ++k) std::memcpy(&t.q[g][k][m], a.q[g] + 4 * k, 4);
    t.d[g][m] = a.d[g];
    t.ds_sum[g][m] = a.ds_sum[g];
  }
}

void q4k_rows_transpose(const Q8CudaSB* const* A, int M, int K, Q8CudaT8* T) {
  const int n_sb = K / 256;
  for (int s = 0; s * 8 < M; ++s)
    for (int sb = 0; sb < n_sb; ++sb) {
      Q8CudaT8& t = T[size_t(s) * size_t(n_sb) + size_t(sb)];
      std::memset(&t, 0, sizeof(t));
      for (int m = 0; m < 8 && 8 * s + m < M; ++m) q4k_rows_transpose_row(A[8 * s + m][sb], m, t);
    }
}

void q4k_rows_cuda_exact(const uint8_t* W, size_t row_bytes, int K, const Q8CudaSB* const* A, const Q8CudaT8* T,
                         int M, float* Y, size_t ldy, int r0, int r1, Q4KPanelIsa isa) {
  if (M <= 0 || r1 <= r0) return;
  const int n_sb = K / 256;
  const IsaSet* set = select_set(isa);
#ifdef FLYX_COLD_X86
  // The AVX-512 sets take the 256-bit kernels: a row's eight groups, or eight input rows, fill one 256-bit vector.
  if (!set->rows_cuda && set != &kScalarSet)
    set = q4k_panel_isa_available(Q4KPanelIsa::avx_vnni) ? q4k_simd::avxvnni_set() : q4k_simd::avx2_set();
#endif
  if (M >= kQ4KRowsSideBySide && T && set->rows8_cuda) {
    set->rows8_cuda(W + size_t(r0) * row_bytes, row_bytes, r1 - r0, T, M, n_sb, Y + r0, ldy);
    return;
  }
  if (set->rows_cuda) {
    set->rows_cuda(W + size_t(r0) * row_bytes, row_bytes, r1 - r0, A, M, n_sb, Y + r0, ldy);
    return;
  }
  for (int r = r0; r < r1; ++r)
    for (int m = 0; m < M; ++m)
      Y[size_t(m) * ldy + size_t(r)] = q4k_unrepacked_cuda_exact_dot_scalar(W + size_t(r) * row_bytes, A[m], K);
}

void q4k_unrepacked_q8k_gemm(const uint8_t* raw_q4k, int rows, int cols, const Q8KBlock* const* A, int M, float* Y,
                             int ld_y, int row_begin, int row_end, Q4KPanelIsa isa) {
  if (M <= 0 || row_end <= row_begin) return;
  const int n_sb = cols / 256;
  const size_t row_bytes = size_t(n_sb) * sizeof(ops::ggml::block_q4_K);
  const IsaSet* set = select_set(isa);
  const UnrepackedQ8KTable& tbl = *set->unrepacked_q8k;
  const int r0 = std::max(0, row_begin);
  const int r1 = std::min(rows, row_end);
  for (int m0 = 0; m0 < M; m0 += kQ4KPanelMaxM) {
    const int tile_m = std::min(kQ4KPanelMaxM, M - m0);
    const q4k_simd::UnrepackedQ8KFn fn = tbl[size_t(tile_m - 1)];
    for (int r = r0; r < r1; ++r) {
      float sums[kQ4KPanelMaxM];
      fn(raw_q4k + size_t(r) * row_bytes, A + m0, n_sb, sums);
      for (int i = 0; i < tile_m; ++i) Y[size_t(m0 + i) * size_t(ld_y) + size_t(r)] = sums[i];
    }
  }
}

}  // namespace flyx::cuda
