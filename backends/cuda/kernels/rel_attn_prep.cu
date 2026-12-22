// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative attention's inputs: Q, K, V and R clipped, scaled and normed, K and V into the cache (and its low-bit copy),
// and the relative-position bias table.
#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/shortconv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/rel_seqs.cuh"
#include "backends/cuda/kernels/strata_pack.cuh"

namespace flyx::cuda {
namespace {

// Lazy on-demand Strata materialization: reads exact K/V for [pos_begin, pos_end) from resident GPU or
// GPU-accessible pinned host memory and packs Strata codes + grids via write_strata_codes.
// grid: (pos_end - pos_begin, nkv) so arbitrarily long contexts (> 65535 tokens) launch in one call.
template <bool Compact = false>
__global__ void __launch_bounds__(256)
    k_materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int src_base) {
  extern __shared__ float sh[];
  const int pos = pos_begin + int(blockIdx.x);
  const int kh = int(blockIdx.y);
  const int d = int(threadIdx.x);
  const int cell = kv.slot_of(pos - src_base);
  const size_t at = (size_t(cell) * nkv + kh) * hd + d;
  float ko = 0.f, vo = 0.f;
  if (d < hd) {
    if (kv.nvfp4()) {
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, hd));
      const size_t code_off = size_t(cell) * pr + size_t(kh) * size_t(hd >> 1) + size_t(d >> 1);
      const size_t bs_off =
          size_t(cell) * pr + size_t(nkv) * size_t(hd >> 1) + size_t(kh) * size_t(hd >> 4) + size_t(d >> 4);
      const uint8_t* kbase = static_cast<const uint8_t*>(kv.k);
      const uint8_t* vbase = static_cast<const uint8_t*>(kv.v);
      const uint8_t kb = kbase[code_off], vb = vbase[code_off];
      const uint8_t kc = (d & 1) ? uint8_t(kb >> 4) : uint8_t(kb & 0xFu);
      const uint8_t vc = (d & 1) ? uint8_t(vb >> 4) : uint8_t(vb & 0xFu);
      const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kh];
      const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kh];
      ko = __fmul_rn(__fmul_rn(e2m1_to_float(kc), e4m3_to_float(kbase[bs_off])), ksc);
      vo = __fmul_rn(__fmul_rn(e2m1_to_float(vc), e4m3_to_float(vbase[bs_off])), vsc);
    } else if (kv.fp8()) {
      const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kh];
      const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kh];
      ko = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<const uint8_t*>(kv.k)[at], __NV_E4M3)) * ksc;
      vo = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<const uint8_t*>(kv.v)[at], __NV_E4M3)) * vsc;
    } else {
      ko = __half2float(static_cast<const kv16*>(kv.k)[at]);
      vo = __half2float(static_cast<const kv16*>(kv.v)[at]);
    }
  }
  write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, 0, ko, vo, sh);
  if (kv.host_writes) host_writes_done();
}

// Tile-vectorized lazy Strata materialization: one block owns a 16-position Strata tile across all nkv heads,
// bulk-streaming exact K/V from pinned host RAM (or GPU VRAM) with coalesced 128-bit uint4 loads into shared
// memory and loading tile scales once per tile (saturates PCIe Gen5 x16 and avoids cross-block tile writes).
// Preconditions (enforced by caller): kv.ring == 0, blockDim.x == hd (hd % 32 == 0), row_bytes % 16 == 0,
// kv.k & kv.v 16-byte aligned, and [pos_begin, pos_end) does not straddle kv.split.
template <bool Compact = false>
__global__ void __launch_bounds__(256)
    k_materialize_strata_from_kv_tiled(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, int chunk_pos,
                                       int src_base) {
  extern __shared__ uint4 sh_raw[];
  const int d = int(threadIdx.x);
  const int tile_pos = pos_begin + int(blockIdx.x) * 16;
  const int tile_len = min(16, pos_end - tile_pos);
  if (tile_len <= 0) return;

  const int src_tile = tile_pos - src_base;
  const bool is_nvfp4 = kv.nvfp4();
  const bool is_fp8 = kv.fp8();
  const bool is_scaled = kv.scaled();
  const size_t row_bytes = size_t(kv_storage::row_bytes(nkv, hd, kv.format()));
  const size_t row_u4 = row_bytes >> 4;
  uint4* sh_k = sh_raw;
  uint4* sh_v = sh_k + size_t(chunk_pos) * row_u4;
  float* sh_fwht = reinterpret_cast<float*>(sh_v + size_t(chunk_pos) * row_u4);
  float* sh_ks = sh_fwht + 2 * hd;
  float* sh_vs = sh_ks + 16 * nkv;

  if (is_scaled) {
    const int n_sc = tile_len * nkv;
    const float* ks_src = kv.kscales(src_tile) + size_t(src_tile) * nkv;
    const float* vs_src = kv.vscales(src_tile) + size_t(src_tile) * nkv;
    for (int i = d; i < n_sc; i += blockDim.x) {
      sh_ks[i] = ks_src[i];
      sh_vs[i] = vs_src[i];
    }
  }

  for (int t0 = 0; t0 < tile_len; t0 += chunk_pos) {
    const int cur_p = min(chunk_pos, tile_len - t0);
    const size_t total_u4 = size_t(cur_p) * row_u4;
    const uint4* k_src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) +
                                                        size_t(src_tile + t0) * row_bytes);
    const uint4* v_src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) +
                                                        size_t(src_tile + t0) * row_bytes);
    for (size_t i = size_t(d); i < total_u4; i += size_t(blockDim.x)) {
      sh_k[i] = k_src[i];
      sh_v[i] = v_src[i];
    }
    __syncthreads();

    for (int dt = 0; dt < cur_p; ++dt) {
      const int pos = tile_pos + t0 + dt;
      for (int kh = 0; kh < nkv; ++kh) {
        float ko, vo;
        if (is_nvfp4) {
          const uint8_t* krow = reinterpret_cast<const uint8_t*>(sh_k) + size_t(dt) * row_bytes;
          const uint8_t* vrow = reinterpret_cast<const uint8_t*>(sh_v) + size_t(dt) * row_bytes;
          const size_t code_off = size_t(kh) * size_t(hd >> 1) + size_t(d >> 1);
          const size_t bs_off = size_t(nkv) * size_t(hd >> 1) + size_t(kh) * size_t(hd >> 4) + size_t(d >> 4);
          const uint8_t kb = krow[code_off], vb = vrow[code_off];
          const uint8_t kc = (d & 1) ? uint8_t(kb >> 4) : uint8_t(kb & 0xFu);
          const uint8_t vc = (d & 1) ? uint8_t(vb >> 4) : uint8_t(vb & 0xFu);
          const float ksc = sh_ks[(t0 + dt) * nkv + kh];
          const float vsc = sh_vs[(t0 + dt) * nkv + kh];
          ko = __fmul_rn(__fmul_rn(e2m1_to_float(kc), e4m3_to_float(krow[bs_off])), ksc);
          vo = __fmul_rn(__fmul_rn(e2m1_to_float(vc), e4m3_to_float(vrow[bs_off])), vsc);
        } else if (is_fp8) {
          const size_t idx = (size_t(dt) * nkv + kh) * hd + d;
          const float ksc = sh_ks[(t0 + dt) * nkv + kh];
          const float vsc = sh_vs[(t0 + dt) * nkv + kh];
          ko = __half2float(__nv_cvt_fp8_to_halfraw(reinterpret_cast<const uint8_t*>(sh_k)[idx], __NV_E4M3)) * ksc;
          vo = __half2float(__nv_cvt_fp8_to_halfraw(reinterpret_cast<const uint8_t*>(sh_v)[idx], __NV_E4M3)) * vsc;
        } else {
          const size_t idx = (size_t(dt) * nkv + kh) * hd + d;
          ko = __half2float(reinterpret_cast<const kv16*>(sh_k)[idx]);
          vo = __half2float(reinterpret_cast<const kv16*>(sh_v)[idx]);
        }
        write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, 0, ko, vo, sh_fwht);
        __syncthreads();
      }
    }
  }
  if (kv.host_writes) host_writes_done();
}

// ---- rel_attn_prep ------------------------------------------------------------------------
// grid (nh + nkv, rows); block size = round_up_32(max(hd, d_rel)).
// When HasKvSc is true (rounds), KV blocks run exact K & V ShortConv (static + optional dynamic taps)
// on k_in/v_in, update replay/win_out, and immediately perform K L2 clip, V RMSNorm, and KV cache write.
// A block's work for head hidx (the q heads, then the k heads) of row r of nrows: k_rel_attn_prep's, and
// k_rel_attn_prep_seqs' for its sequence (the same code in both kernels).
template <bool Compact, bool HasKvSc>
__device__ __forceinline__ void rel_attn_prep_block(
    const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in,
    int ldv, const float* __restrict__ r_in, int ldr, const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor, float log_alpha,
    int nh, int nkv, int hd, int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
    float* __restrict__ r_out, const KvRef& kv, int pos_add, int strata_base, const KvShortConv& kv_sc, int hidx, int r,
    int nrows) {
  pdl_trigger();
  extern __shared__ float sh[];
  const int d = threadIdx.x;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int pos = base + r;

  if (hidx < nh) {
    const int hh = hidx;
    __shared__ float sm_tau;
    if (d == 0) {
      sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                   ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                   : 1.f;
    }
    __syncthreads();
    const float tau = sm_tau;
    // Q head: L2 clip with q_clip_w, then * tau.
    const float qv = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
    const float qsq = block_sum(qv * qv);
    const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(qsq) + 1e-6f))) * tau;
    if (d < hd) q_out[(size_t(r) * nh + hh) * hd + d] = qv * qfac;

    // R head: L2 clip with r_clip_w, then * tau.
    const float rv = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
    const float rsq = block_sum(rv * rv);
    const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(rsq) + 1e-6f))) * tau;
    if (d < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + d] = rv * rfac;
    return;
  }

  // KV head: optional fused K/V ShortConv, then K L2 clip (no scale), V no-gamma RMSNorm, write to kv.slot_of(pos).
  const int kh = hidx - nh;
  float kv_val = 0.f, vv_val = 0.f;
  if constexpr (HasKvSc) {
    if (d < hd) {
      const int c = kh * hd + d;
      const int kv_dim = nkv * hd;
      const int hist = kv_sc.conv - 1;
      const bool skip_sc = (kv_sc.skip == kSkipIfStopped && P->stopped) || (kv_sc.skip == kSkipIfNoop && P->noop);
      const float* win_in = kv_sc.win + size_t(slot_of(P, kv_sc.in_sel)) * kv_sc.win_stride;
      float* rep_base =
          kv_sc.replay ? (kv_sc.replay + size_t(replay_slot_of(P, kv_sc.replay_sel)) * kv_sc.replay_stride) : nullptr;
      if (kv_sc.conv == 4) {
        // conv 4 (Inkling-2's): K's and V's loads all go out before any of their sums (one memory latency, where the
        // loops below wait for each tap in turn); the same products in the same order, the dynamic taps' window
        // values the static taps' (lag l is tap 3 - l).
        const float* kd = kv_sc.k_dyn ? kv_sc.k_dyn + (size_t(r) * nkv + kh) * 4 : nullptr;
        const float* vd = kv_sc.v_dyn ? kv_sc.v_dyn + (size_t(r) * nkv + kh) * 4 : nullptr;
        float kx[4], vx[4], kw[4], vw[4], kdv[4] = {0.f, 0.f, 0.f, 0.f}, vdv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int t = r - 3 + k;
          kx[k] = t < 0 ? win_in[size_t(3 + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
          vx[k] = t < 0 ? win_in[size_t(3 + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
        }
        kx[3] = k_in[size_t(r) * ldk + c];
        vx[3] = v_in[size_t(r) * ldv + c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          kw[k] = __ldg(kv_sc.k_w + size_t(c) * 4 + k);
          vw[k] = __ldg(kv_sc.v_w + size_t(c) * 4 + k);
          if (kd) kdv[k] = kd[k];
          if (vd) vdv[k] = vd[k];
        }
        if (!skip_sc && rep_base) {
          rep_base[size_t(r) * kv_sc.ch_total + c] = kx[3];
          rep_base[size_t(r) * kv_sc.ch_total + kv_dim + c] = vx[3];
        }
        auto conv4 = [](const float (&x)[4], const float (&w)[4], const float* dyn, const float (&dv)[4]) {
          float acc = 0.f;
#pragma unroll
          for (int k = 0; k < 3; ++k) acc = __fmaf_rn(x[k], w[k], acc);
          acc = __fmaf_rn(x[3], w[3], acc);
          if (dyn) {
            acc = __fmaf_rn(x[3], dv[0], acc);
#pragma unroll
            for (int lag = 1; lag < 4; ++lag) acc = __fmaf_rn(x[3 - lag], dv[lag], acc);
          }
          return (x[3] + acc) * rsqrtf(float((dyn ? 2 : 1) * 4 + 1));
        };
        kv_val = conv4(kx, kw, kd, kdv);
        vv_val = conv4(vx, vw, vd, vdv);
      } else {
        // K ShortConv (ch_off = 0)
        {
          const float xr = k_in[size_t(r) * ldk + c];
          if (!skip_sc && rep_base) rep_base[size_t(r) * kv_sc.ch_total + c] = xr;
          const float* wrow = kv_sc.k_w + size_t(c) * kv_sc.conv;
          float acc = 0.f;
          for (int k = 0; k < hist; ++k) {
            const int t = r - hist + k;
            const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
            acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
          }
          acc = __fmaf_rn(xr, __ldg(wrow + hist), acc);
          if (kv_sc.k_dyn) {
            const float* dh = kv_sc.k_dyn + (size_t(r) * nkv + kh) * kv_sc.conv;
            acc = __fmaf_rn(xr, dh[0], acc);
            for (int lag = 1; lag < kv_sc.conv; ++lag) {
              const int t = r - lag;
              const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
              acc = __fmaf_rn(hv, dh[lag], acc);
            }
          }
          kv_val = (xr + acc) * rsqrtf(float((kv_sc.k_dyn ? 2 : 1) * kv_sc.conv + 1));
        }
        // V ShortConv (ch_off = kv_dim)
        {
          const float xr = v_in[size_t(r) * ldv + c];
          if (!skip_sc && rep_base) rep_base[size_t(r) * kv_sc.ch_total + kv_dim + c] = xr;
          const float* wrow = kv_sc.v_w + size_t(c) * kv_sc.conv;
          float acc = 0.f;
          for (int k = 0; k < hist; ++k) {
            const int t = r - hist + k;
            const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
            acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
          }
          acc = __fmaf_rn(xr, __ldg(wrow + hist), acc);
          if (kv_sc.v_dyn) {
            const float* dh = kv_sc.v_dyn + (size_t(r) * nkv + kh) * kv_sc.conv;
            acc = __fmaf_rn(xr, dh[0], acc);
            for (int lag = 1; lag < kv_sc.conv; ++lag) {
              const int t = r - lag;
              const float hv =
                  t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
              acc = __fmaf_rn(hv, dh[lag], acc);
            }
          }
          vv_val = (xr + acc) * rsqrtf(float((kv_sc.v_dyn ? 2 : 1) * kv_sc.conv + 1));
        }
      }
      // Ascending k guarantees hist + src_r = k + 1 > k when nrows == 1 (race-free even if next_sel == in_sel;
      // launcher rejects next_sel == in_sel when nrows > 1).
      if (!skip_sc && kv_sc.next_sel >= 0 && r == 0) {
        float* win_out = kv_sc.win + size_t(slot_of(P, kv_sc.next_sel)) * kv_sc.win_stride;
        for (int k = 0; k < hist; ++k) {
          const int src_r = nrows - hist + k;
          win_out[size_t(k) * kv_sc.ch_total + c] =
              src_r < 0 ? win_in[size_t(hist + src_r) * kv_sc.ch_total + c] : k_in[size_t(src_r) * ldk + c];
          win_out[size_t(k) * kv_sc.ch_total + kv_dim + c] =
              src_r < 0 ? win_in[size_t(hist + src_r) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(src_r) * ldv + c];
        }
      }
    }
    if (pos < 0) return;
  } else {
    if (pos < 0) return;
    kv_val = d < hd ? k_in[size_t(r) * ldk + kh * hd + d] : 0.f;
    vv_val = d < hd ? v_in[size_t(r) * ldv + kh * hd + d] : 0.f;
  }
  float sq[2] = {kv_val * kv_val, vv_val * vv_val};
  block_sum_n(sq);
  const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(sq[0]) + 1e-6f)));
  const float vinv = rsqrtf(sq[1] / float(hd) + v_eps);
  const float ko = kv_val * kfac;
  const float vo = vv_val * vinv;

  const int cell = kv.slot_of(pos);
  const size_t at = (size_t(cell) * nkv + kh) * hd + d;
  float ko_s = ko, vo_s = vo;
  if (kv.fp8()) {
    float amax[2] = {d < hd ? fabsf(ko) : 0.f, d < hd ? fabsf(vo) : 0.f};
    block_max_n(amax);
    const float ksc = amax[0] / 448.f, vsc = amax[1] / 448.f;
    if (d < hd) {
      const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
      const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
      static_cast<uint8_t*>(kv.k)[at] = kc;
      static_cast<uint8_t*>(kv.v)[at] = vc;
      ko_s = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
      vo_s = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
    }
    if (d == 0) {
      kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
      kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
    }
  } else if (d < hd) {
    const kv16 kh16 = __float2half_rn(ko);
    const kv16 vh16 = __float2half_rn(vo);
    static_cast<kv16*>(kv.k)[at] = kh16;
    static_cast<kv16*>(kv.v)[at] = vh16;
    ko_s = __half2float(kh16);
    vo_s = __half2float(vh16);
  }

  // Low-bit Strata copy (FWHT + uniform quantization + StrataLayout packing on the exact stored K/V value so eager
  // rel_attn_prep and lazy materialize_strata_from_kv produce bit-identical Strata codes and grids).
  if (kv.kq) {
    write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, strata_base, ko_s, vo_s, sh);
  }
  if (kv.host_writes) host_writes_done();  // as k_attn_prep
}

template <bool Compact = false, bool HasKvSc = false>
__global__ void k_rel_attn_prep(const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk,
                                const float* __restrict__ v_in, int ldv, const float* __restrict__ r_in, int ldr,
                                const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                                float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd,
                                int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                                float* __restrict__ r_out, KvRef kv, int pos_add, int strata_base, KvShortConv kv_sc) {
  rel_attn_prep_block<Compact, HasKvSc>(q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip,
                                        rel_clip, v_eps, log_floor, log_alpha, nh, nkv, hd, d_rel, P, pos_sel, is_swa,
                                        q_out, r_out, kv, pos_add, strata_base, kv_sc, blockIdx.x, blockIdx.y,
                                        int(gridDim.y));
}

// rel_attn_prep_seqs: grid (nh + nkv, the launch's rows); a row's blocks k_rel_attn_prep's of its sequence's own
// launch: its sequence's rows of the row buffers from the sequence's first, the row's index among them, the
// sequence's position, cache, K/V ShortConv window and replay (a round's rows: positions from P->position).
template <bool Compact, bool HasKvSc>
__global__ void k_rel_attn_prep_seqs(const RelSeq* seqs, const float* __restrict__ q_in, int ldq,
                                     const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in, int ldv,
                                     const float* __restrict__ r_in, int ldr, const float* __restrict__ q_clip_w,
                                     const float* __restrict__ r_clip_w, float qk_clip, float rel_clip, float v_eps,
                                     int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel, int is_swa,
                                     float* __restrict__ q_out, float* __restrict__ r_out, KvShortConv kv_sc) {
  const RelSeq s = seqs[blockIdx.y];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  const size_t first = size_t(s.first);
  kv_sc.win = s.win;
  kv_sc.replay = s.replay;
  kv_sc.next_sel = s.next_sel;
  kv_sc.skip = s.skip;
  if (kv_sc.k_dyn) kv_sc.k_dyn += first * nkv * kv_sc.conv;
  if (kv_sc.v_dyn) kv_sc.v_dyn += first * nkv * kv_sc.conv;
  rel_attn_prep_block<Compact, HasKvSc>(q_in + first * ldq, ldq, k_in + first * ldk, ldk, v_in + first * ldv, ldv,
                                        r_in + first * ldr, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps,
                                        log_floor, log_alpha, nh, nkv, hd, d_rel, s.P, kPosPosition, is_swa,
                                        q_out + first * nh * hd, r_out + first * nh * d_rel, s.kv, 0, 0, kv_sc,
                                        blockIdx.x, int(blockIdx.y) - s.first, s.rows);
}

// ---- rel_bias_table -----------------------------------------------------------------------
// Precomputes out[(r * nh + h) * extent + dist] = dot(rel_bias[dist], r_q[r, h]).
__global__ void __launch_bounds__(128) k_rel_bias_table(const float* __restrict__ r_q,
                                                        const float* __restrict__ rel_bias, int nh, int d_rel,
                                                        int rel_extent, float* __restrict__ out) {
  pdl_trigger();
  const int dist = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y, r = blockIdx.z;
  extern __shared__ float sr[];
  const float* rq = r_q + (size_t(r) * nh + h) * d_rel;
  for (int m = threadIdx.x; m < d_rel; m += blockDim.x) sr[m] = rq[m];
  __syncthreads();
  if (dist >= rel_extent) return;
  const float* br = rel_bias + size_t(dist) * d_rel;
  float acc = 0.f;
  for (int m = 0; m < d_rel; ++m) acc = __fmaf_rn(__ldg(br + m), sr[m], acc);
  out[(size_t(r) * nh + h) * rel_extent + dist] = acc;
}

// Option attn_prep_warp (prompt passes; head dim 128, d_rel <= 128, no fused K/V ShortConv): a warp per (row, head),
// four heads a block, lane l holding a head's values l, l + 32, l + 64 and l + 96, and no cross-warp barrier.
// Its sums are k_rel_attn_prep's block sums over 128 threads to the bit: each 32-value quarter by warp_sum's xor tree
// (as each warp there), then the quarters as block_sum's second level adds them, (s0 + s2) + (s1 + s3); maxima are
// exact in any order.  When WriteStrata is true (hd == 128, non-compact low-bit K/V copy), the 128-point FWHT runs
// purely in registers (5 in-warp xor stages + 2 cross-quarter register butterflies, bit-identical to write_strata_codes)
// and packs codes through per-warp scratch with __syncwarp() only.  Every sum, difference, product and quotient of
// the low-bit copy rounds on its own, as in write_strata_codes: no fused multiply-add can tell the two apart.
__device__ __forceinline__ float prep_quarter_sum(const float (&x)[4]) {
  float s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) s[j] = warp_sum(x[j]);
  return (s[0] + s[2]) + (s[1] + s[3]);
}

__device__ __forceinline__ void write_strata_codes_warp128(KvRef kv, int nkv, int pos, int kh, int lane,
                                                           int strata_base, const float (&ko)[4], const float (&vo)[4],
                                                           uint8_t* codes_k, uint8_t* codes_v,
                                                           uint32_t* kq_tile = nullptr, uint32_t* vq_tile = nullptr) {
  float fk[4] = {ko[0], ko[1], ko[2], ko[3]};
  float fv[4] = {vo[0], vo[1], vo[2], vo[3]};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
      const float ok = __shfl_xor_sync(0xffffffffu, fk[j], len);
      const float ov = __shfl_xor_sync(0xffffffffu, fv[j], len);
      fk[j] = (lane & len) ? __fsub_rn(ok, fk[j]) : __fadd_rn(fk[j], ok);
      fv[j] = (lane & len) ? __fsub_rn(ov, fv[j]) : __fadd_rn(fv[j], ov);
    }
  }
  // Cross-quarter stages len = 32 and len = 64 in registers (exact match to write_strata_codes for hd = 128).
  const float k01p = __fadd_rn(fk[0], fk[1]), k01m = __fsub_rn(fk[0], fk[1]);
  const float k23p = __fadd_rn(fk[2], fk[3]), k23m = __fsub_rn(fk[2], fk[3]);
  const float v01p = __fadd_rn(fv[0], fv[1]), v01m = __fsub_rn(fv[0], fv[1]);
  const float v23p = __fadd_rn(fv[2], fv[3]), v23m = __fsub_rn(fv[2], fv[3]);
  fk[0] = __fadd_rn(k01p, k23p), fk[2] = __fsub_rn(k01p, k23p);
  fk[1] = __fadd_rn(k01m, k23m), fk[3] = __fsub_rn(k01m, k23m);
  fv[0] = __fadd_rn(v01p, v23p), fv[2] = __fsub_rn(v01p, v23p);
  fv[1] = __fadd_rn(v01m, v23m), fv[3] = __fsub_rn(v01m, v23m);

  const float inv_s = __fdiv_rn(1.f, __fsqrt_rn(128.f));  // write_strata_codes' scale, folded or not: same bits
  float xrk[4], xrv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xrk[j] = __fmul_rn(fk[j], inv_s), xrv[j] = __fmul_rn(fv[j], inv_s);

  const int top = (1 << kv.bits) - 1;
  float lok, stepk, lov, stepv;
  if (kv.grid) {
    const float mk = __fdiv_rn(prep_quarter_sum(xrk), 128.f);
    const float mv = __fdiv_rn(prep_quarter_sum(xrv), 128.f);
    float vk[4], vv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float ek = __fsub_rn(xrk[j], mk), ev = __fsub_rn(xrv[j], mv);
      vk[j] = __fmul_rn(ek, ek), vv[j] = __fmul_rn(ev, ev);
    }
    const float c = kv.bits == 2 ? 0.9957f : kv.bits == 3 ? 0.5860f : 0.3352f;
    stepk = __fmul_rn(c, sqrtf(__fdiv_rn(prep_quarter_sum(vk), 128.f)));
    stepv = __fmul_rn(c, sqrtf(__fdiv_rn(prep_quarter_sum(vv), 128.f)));
    lok = __fsub_rn(mk, __fmul_rn(float((top + 1) / 2), stepk));
    lov = __fsub_rn(mv, __fmul_rn(float((top + 1) / 2), stepv));
  } else {
    float kmax = -INFINITY, knmax = -INFINITY, vmax = -INFINITY, vnmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kmax = fmaxf(kmax, xrk[j]), knmax = fmaxf(knmax, -xrk[j]);
      vmax = fmaxf(vmax, xrv[j]), vnmax = fmaxf(vnmax, -xrv[j]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, o));
      knmax = fmaxf(knmax, __shfl_xor_sync(0xffffffffu, knmax, o));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
      vnmax = fmaxf(vnmax, __shfl_xor_sync(0xffffffffu, vnmax, o));
    }
    lok = -knmax;
    stepk = __fdiv_rn(__fsub_rn(kmax, lok), float(top + 1));
    lov = -vnmax;
    stepv = __fdiv_rn(__fsub_rn(vmax, lov), float(top + 1));
  }
  const __half2 gridk = __floats2half2_rn(lok, stepk);
  const __half2 gridv = __floats2half2_rn(lov, stepv);
  lok = __low2float(gridk);
  stepk = __high2float(gridk);
  lov = __low2float(gridv);
  stepv = __high2float(gridv);

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    codes_k[lane + 32 * j] =
        uint8_t(stepk > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrk[j], lok), stepk))))) : 0);
    codes_v[lane + 32 * j] =
        uint8_t(stepv > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrv[j], lov), stepv))))) : 0);
  }
  __syncwarp();

  const StrataLayout L(128, kv.bits);
  const int sslot = pos - strata_base;
  const size_t woff = strata_words_at(sslot, kh, nkv, kv.words);
  uint32_t* kq_dst = kq_tile ? kq_tile : (kv.kq + woff);
  uint32_t* vq_dst = vq_tile ? vq_tile : (kv.vq + woff);
  pack_strata_words<false>(L, kv.words, sslot & 15, lane, 16, codes_k, codes_v, kq_dst, vq_dst);
  if (lane == 0) {
    kv.kqs[size_t(sslot) * nkv + kh] = gridk;
    kv.vqs[size_t(sslot) * nkv + kh] = gridv;
  }
}

// Q/R-only warp kernel for Strata passes: avoids compiling Strata FWHT register state into the 75% Q/R CTAs.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_qr_warp(const float* __restrict__ q_in, int ldq, const float* __restrict__ r_in, int ldr,
                            const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                            float rel_clip, int log_floor, float log_alpha, int nh, int hd, int d_rel,
                            const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                            float* __restrict__ r_out, int pos_add) {
  pdl_trigger();
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = blockIdx.x * 4 + warp, r = blockIdx.y;
  if (threadIdx.x == 0) {
    const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
    const int pos = base + r;
    sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                 ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                 : 1.f;
  }
  __syncthreads();
  if (hh >= nh) return;
  const float tau = sm_tau;
  float x[4], sq[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    x[j] = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
    sq[j] = x[j] * x[j];
  }
  const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (lane + 32 * j < hd) q_out[(size_t(r) * nh + hh) * hd + lane + 32 * j] = x[j] * qfac;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    x[j] = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
    sq[j] = x[j] * x[j];
  }
  const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (lane + 32 * j < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + lane + 32 * j] = x[j] * rfac;
}

// 16-position Strata-aligned K/V prep kernel: each 4-warp CTA owns one (kh, 16-pos strata block), stages full tiles
// in 2 KiB SMEM, and flushes kv.kq / kv.vq in contiguous coalesced writes instead of 16-way 64-byte scattered sectors.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_kv_strata16(const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in, int ldv,
                                float qk_clip, float v_eps, int nkv, int hd, int rows, const DevParams* P, int pos_sel,
                                KvRef kv, int pos_add, int strata_base) {
  pdl_trigger();
  __shared__ uint8_t strata_codes[4][2][128];
  __shared__ uint32_t sm_kq[256], sm_vq[256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = blockIdx.x;
  if (kh >= nkv) return;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int s0 = base - strata_base;
  const int first_blk = s0 >= 0 ? (s0 >> 4) : -((-s0 + 15) >> 4);
  const int s_tile0 = (first_blk + int(blockIdx.y)) << 4;
  const int r_tile0 = s_tile0 - s0;
  if (r_tile0 >= rows || r_tile0 + 16 <= 0) return;
  const bool full_tile = (r_tile0 >= 0) && (r_tile0 + 16 <= rows) && (s_tile0 >= 0) && (s_tile0 + strata_base >= 0);

  for (int g = 0; g < 4; ++g) {
    const int p16 = g * 4 + warp;
    const int r = r_tile0 + p16;
    if (r < 0 || r >= rows) continue;
    const int pos = base + r;
    if (pos < 0) continue;
    float kx[4], vx[4], ks[4], vs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + 32 * j;
      kx[j] = k_in[size_t(r) * ldk + kh * hd + d];
      vx[j] = v_in[size_t(r) * ldv + kh * hd + d];
      ks[j] = kx[j] * kx[j];
      vs[j] = vx[j] * vx[j];
    }
    const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(ks)) + 1e-6f)));
    const float vinv = rsqrtf(prep_quarter_sum(vs) / float(hd) + v_eps);
    float ko[4], vo[4], ko_s[4], vo_s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) ko[j] = kx[j] * kfac, vo[j] = vx[j] * vinv;
    const int cell = kv.slot_of(pos);
    const size_t at = (size_t(cell) * nkv + kh) * hd + lane;
    if (kv.fp8()) {
      float ka = 0.f, va = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) ka = fmaxf(ka, fabsf(ko[j])), va = fmaxf(va, fabsf(vo[j]));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
        va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
      }
      const float ksc = ka / 448.f, vsc = va / 448.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko[j] / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
        const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo[j] / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
        static_cast<uint8_t*>(kv.k)[at + 32 * j] = kc;
        static_cast<uint8_t*>(kv.v)[at + 32 * j] = vc;
        ko_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
        vo_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
      }
      if (lane == 0) {
        kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
        kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const kv16 kh16 = __float2half_rn(ko[j]);
        const kv16 vh16 = __float2half_rn(vo[j]);
        static_cast<kv16*>(kv.k)[at + 32 * j] = kh16;
        static_cast<kv16*>(kv.v)[at + 32 * j] = vh16;
        ko_s[j] = __half2float(kh16);
        vo_s[j] = __half2float(vh16);
      }
    }
    write_strata_codes_warp128(kv, nkv, pos, kh, lane, strata_base, ko_s, vo_s, strata_codes[warp][0],
                               strata_codes[warp][1], full_tile ? sm_kq : nullptr, full_tile ? sm_vq : nullptr);
  }
  if (full_tile) {
    __syncthreads();
    const size_t woff = strata_words_at(s_tile0, kh, nkv, kv.words);
    const int total_words = kv.words * 16;
    for (int i = tid; i < total_words; i += 128) {
      kv.kq[woff + i] = sm_kq[i];
      kv.vq[woff + i] = sm_vq[i];
    }
  }
  if (kv.host_writes) host_writes_done();
}

template <bool WriteStrata = false>
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_warp(const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk,
                         const float* __restrict__ v_in, int ldv, const float* __restrict__ r_in, int ldr,
                         const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                         float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd,
                         int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                         float* __restrict__ r_out, KvRef kv, int pos_add, int strata_base) {
  pdl_trigger();
  __shared__ uint8_t strata_codes[WriteStrata ? 4 : 1][2][WriteStrata ? 128 : 1];
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hidx = blockIdx.x * 4 + warp, r = blockIdx.y;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int pos = base + r;
  if (threadIdx.x == 0) {
    sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                 ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                 : 1.f;
  }
  __syncthreads();
  if (hidx >= nh + nkv) return;

  if (hidx < nh) {
    const int hh = hidx;
    const float tau = sm_tau;
    float x[4], sq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // Q: L2 clip with q_clip_w, then * tau
      const int d = lane + 32 * j;
      x[j] = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
      sq[j] = x[j] * x[j];
    }
    const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < hd) q_out[(size_t(r) * nh + hh) * hd + lane + 32 * j] = x[j] * qfac;
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // R: L2 clip with r_clip_w, then * tau
      const int d = lane + 32 * j;
      x[j] = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
      sq[j] = x[j] * x[j];
    }
    const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + lane + 32 * j] = x[j] * rfac;
    return;
  }

  // K and V of a key/value head: K L2 clip (no scale), V no-gamma RMSNorm, written to kv.slot_of(pos)
  if (pos < 0) return;
  const int kh = hidx - nh;
  float kx[4], vx[4], ks[4], vs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    kx[j] = d < hd ? k_in[size_t(r) * ldk + kh * hd + d] : 0.f;
    vx[j] = d < hd ? v_in[size_t(r) * ldv + kh * hd + d] : 0.f;
    ks[j] = kx[j] * kx[j];
    vs[j] = vx[j] * vx[j];
  }
  const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(ks)) + 1e-6f)));
  const float vinv = rsqrtf(prep_quarter_sum(vs) / float(hd) + v_eps);
  float ko[4], vo[4], ko_s[4], vo_s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ko[j] = kx[j] * kfac, vo[j] = vx[j] * vinv;
  const int cell = kv.slot_of(pos);
  const size_t at = (size_t(cell) * nkv + kh) * hd + lane;
  if (kv.fp8()) {
    float ka = 0.f, va = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < hd) ka = fmaxf(ka, fabsf(ko[j])), va = fmaxf(va, fabsf(vo[j]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
      va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
    }
    const float ksc = ka / 448.f, vsc = va / 448.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + 32 * j >= hd) {
        ko_s[j] = 0.f, vo_s[j] = 0.f;
        continue;
      }
      const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko[j] / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
      const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo[j] / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
      static_cast<uint8_t*>(kv.k)[at + 32 * j] = kc;
      static_cast<uint8_t*>(kv.v)[at + 32 * j] = vc;
      if constexpr (WriteStrata) {
        ko_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
        vo_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
      }
    }
    if (lane == 0) {
      kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
      kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + 32 * j >= hd) {
        ko_s[j] = 0.f, vo_s[j] = 0.f;
        continue;
      }
      const kv16 kh16 = __float2half_rn(ko[j]);
      const kv16 vh16 = __float2half_rn(vo[j]);
      static_cast<kv16*>(kv.k)[at + 32 * j] = kh16;
      static_cast<kv16*>(kv.v)[at + 32 * j] = vh16;
      if constexpr (WriteStrata) {
        ko_s[j] = __half2float(kh16);
        vo_s[j] = __half2float(vh16);
      }
    }
  }
  if constexpr (WriteStrata) {
    write_strata_codes_warp128(kv, nkv, pos, kh, lane, strata_base, ko_s, vo_s, strata_codes[warp][0],
                               strata_codes[warp][1]);
  }
  if (kv.host_writes) host_writes_done();
}

// The instance <Compact, HasKvSc> of k_rel_attn_prep and k_rel_attn_prep_seqs a launch takes: launch(compact, has_sc)
// with the two as std::bool_constant.
template <class F>
void rel_prep_kernel(bool compact, bool has_sc, F launch) {
  if (compact && has_sc) launch(std::true_type{}, std::true_type{});
  else if (compact) launch(std::true_type{}, std::false_type{});
  else if (has_sc) launch(std::false_type{}, std::true_type{});
  else launch(std::false_type{}, std::false_type{});
}

}  // namespace

void rel_attn_prep(const float* q_in, int ldq, const float* k_in, int ldk, const float* v_in, int ldv,
                   const float* r_in, int ldr, const float* q_clip_w, const float* r_clip_w, float qk_clip,
                   float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel,
                   int rows, const DevParams* P, int pos_sel, bool is_swa, float* q_out, float* r_out, KvRef kv,
                   cudaStream_t st, int pos_add, int strata_base, const KvShortConv* kv_sc, bool warp_heads) {
  if (kv.nvfp4()) throw std::logic_error("flyx-cuda: relative attention does not support NVFP4 K/V caches");
  const int threads = std::max(32, ((std::max(hd, d_rel) + 31) / 32) * 32);
  const bool has_sc = kv_sc && kv_sc->k_w && kv_sc->v_w;
  if (warp_heads && threads == 128 && !has_sc) {  // option attn_prep_warp
    if (!kv.kq) {
      k_rel_attn_prep_warp<false><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base);
      return;
    }
    if (hd == 128 && kv.words > 0 && kv.words <= 16) {
      if (rows >= 16) {
        k_rel_attn_prep_qr_warp<<<dim3(ceil_div(nh, 4), rows), 128, 0, st>>>(
            q_in, ldq, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, log_floor, log_alpha, nh, hd, d_rel, P,
            pos_sel, int(is_swa), q_out, r_out, pos_add);
        k_rel_attn_prep_kv_strata16<<<dim3(nkv, ceil_div(rows, 16) + 1), 128, 0, st>>>(
            k_in, ldk, v_in, ldv, qk_clip, v_eps, nkv, hd, rows, P, pos_sel, kv, pos_add, strata_base);
      } else {
        k_rel_attn_prep_warp<true><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
            q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
            log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base);
      }
      return;
    }
  }
  const size_t smem = kv.kq ? size_t(2) * size_t(hd) * sizeof(float) : 0;
  const bool compact = kv.kq && kv.compact(hd);
  KvShortConv sc{};
  if (has_sc) {
    sc = *kv_sc;
    if (sc.conv < 2 || sc.conv > kMaxShortConv) throw std::invalid_argument("rel_attn_prep: kv_sc conv out of range");
    if (sc.next_sel >= 0 && sc.next_sel == sc.in_sel && rows > 1)
      throw std::invalid_argument("rel_attn_prep: kv_sc next_sel aliases in_sel for multi-row launch");
  }
  const dim3 grid(nh + nkv, rows);
  rel_prep_kernel(compact, has_sc, [&](auto compact_tag, auto sc_tag) {
    k_rel_attn_prep<decltype(compact_tag)::value, decltype(sc_tag)::value><<<grid, threads, smem, st>>>(
        q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
        log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base, sc);
  });
}

void materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, cudaStream_t st, int src_base) {
  if (!kv.kq || !kv.k || !kv.v || nkv <= 0 || hd <= 0 || pos_end <= pos_begin) return;
  const int count = pos_end - pos_begin;
  const int threads = std::max(32, ((hd + 31) / 32) * 32);
  const bool compact = kv.compact(hd);
  const size_t row_bytes = size_t(kv_storage::row_bytes(nkv, hd, kv.format()));
  const bool aligned16 = (row_bytes % 16u) == 0u &&
                         (reinterpret_cast<uintptr_t>(kv.k) & 15u) == 0u &&
                         (reinterpret_cast<uintptr_t>(kv.v) & 15u) == 0u;
  const int src_begin = pos_begin - src_base;
  const int src_end = pos_end - src_base;
  const bool no_split_cross = (!kv.scaled()) || (kv.scale_split <= 0) || (src_end <= kv.scale_split) ||
                              (src_begin >= kv.scale_split);
  const bool can_tile = (kv.ring == 0) && (hd == threads) && (hd <= 256) && (nkv <= 32) && aligned16 && no_split_cross;
  if (can_tile) {
    int chunk_pos = 8;
    while (chunk_pos > 1 && size_t(2) * size_t(chunk_pos) * row_bytes > 16384u) chunk_pos >>= 1;
    const size_t kv_stage = size_t(2) * size_t(chunk_pos) * row_bytes;
    const size_t fwht_b = size_t(2) * size_t(hd) * sizeof(float);
    const size_t sc_b = kv.scaled() ? size_t(2) * 16u * size_t(nkv) * sizeof(float) : 0u;
    const size_t smem = kv_stage + fwht_b + sc_b;
    if (smem <= 32768u) {
      const dim3 grid(ceil_div(count, 16));
      if (compact)
        k_materialize_strata_from_kv_tiled<true><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, pos_end, chunk_pos,
                                                                              src_base);
      else
        k_materialize_strata_from_kv_tiled<false><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, pos_end, chunk_pos,
                                                                               src_base);
      return;
    }
  }
  const size_t smem = size_t(2) * size_t(hd) * sizeof(float);
  const dim3 grid(count, nkv);
  if (compact)
    k_materialize_strata_from_kv<true><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, src_base);
  else
    k_materialize_strata_from_kv<false><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, src_base);
}

void rel_bias_table(const float* r_q, const float* rel_bias, int nh, int d_rel, int rel_extent, int rows, float* out,
                    cudaStream_t st) {
  if (rows <= 0 || nh <= 0 || rel_extent <= 0) return;
  k_rel_bias_table<<<dim3(ceil_div(rel_extent, 128), nh, rows), 128, size_t(d_rel) * sizeof(float), st>>>(
      r_q, rel_bias, nh, d_rel, rel_extent, out);
}

bool rel_attn_prep_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q_in, int ldq, const float* k_in,
                        int ldk, const float* v_in, int ldv, const float* r_in, int ldr, const float* q_clip_w,
                        const float* r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor,
                        float log_alpha, int nh, int nkv, int hd, int d_rel, bool is_swa, float* q_out, float* r_out,
                        cudaStream_t st, const KvShortConv* kv_sc) {
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_attn_prep_seqs");
  if (kind.mixed_fp8 || kind.mixed_copy) return false;
  if (!kind.any) return true;
  const int threads = std::max(32, ((std::max(hd, d_rel) + 31) / 32) * 32);
  const size_t smem = kind.copy ? size_t(2) * size_t(hd) * sizeof(float) : 0;
  const bool has_sc = kv_sc && kv_sc->k_w && kv_sc->v_w;
  KvShortConv sc{};
  if (has_sc) {
    sc = *kv_sc;
    if (sc.conv < 2 || sc.conv > kMaxShortConv)
      throw std::invalid_argument("rel_attn_prep_seqs: kv_sc conv out of range");
    for (int r = 0; r < rows; ++r) {
      const RelSeq& e = seqs[r];
      if (e.rows <= 0) continue;
      if (!e.win) throw std::invalid_argument("rel_attn_prep_seqs: a sequence without a K/V ShortConv window");
      if (e.next_sel >= 0 && e.next_sel == sc.in_sel && e.rows > 1)
        throw std::invalid_argument("rel_attn_prep_seqs: next_sel aliases in_sel for a sequence of several rows");
    }
  }
  const dim3 grid(nh + nkv, rows);
  rel_prep_kernel(kind.compact, has_sc, [&](auto compact_tag, auto sc_tag) {
    k_rel_attn_prep_seqs<decltype(compact_tag)::value, decltype(sc_tag)::value><<<grid, threads, smem, st>>>(
        dev, q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
        log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out, sc);
  });
  return true;
}

}  // namespace flyx::cuda
