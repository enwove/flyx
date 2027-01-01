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

// Value d of head kh as the cache holds it at position `cell` of `rows`, K's or V's, and under its head's scale.
__device__ __forceinline__ float stored_value(const KvRef& kv, const void* rows, size_t cell, int nkv, int hd, int kh,
                                              int d, float scale) {
  const uint8_t* bytes = static_cast<const uint8_t*>(rows);
  if (kv.nvfp4()) {
    const uint8_t* row = bytes + cell * size_t(KvRef::nvfp4_row(nkv, hd));
    const uint8_t pair = row[size_t(kh) * size_t(hd >> 1) + size_t(d >> 1)];
    const uint8_t block = row[size_t(nkv) * size_t(hd >> 1) + size_t(kh) * size_t(hd >> 4) + size_t(d >> 4)];
    return __fmul_rn(__fmul_rn(e2m1_to_float((d & 1) ? uint8_t(pair >> 4) : uint8_t(pair & 0xFu)),
                               e4m3_to_float(block)), scale);
  }
  const size_t at = (cell * nkv + kh) * hd + d;
  if (kv.fp8()) return __half2float(__nv_cvt_fp8_to_halfraw(bytes[at], __NV_E4M3)) * scale;
  return __half2float(static_cast<const kv16*>(rows)[at]);
}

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
  float ko = 0.f, vo = 0.f;
  if (d < hd) {
    const size_t head = size_t(cell) * nkv + kh;
    ko = stored_value(kv, kv.k, cell, nkv, hd, kh, d, kv.scaled() ? kv.kscales(cell)[head] : 1.f);
    vo = stored_value(kv, kv.v, cell, nkv, hd, kh, d, kv.scaled() ? kv.vscales(cell)[head] : 1.f);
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
        const int head = (t0 + dt) * nkv + kh;
        const float ko = stored_value(kv, sh_k, dt, nkv, hd, kh, d, is_scaled ? sh_ks[head] : 1.f);
        const float vo = stored_value(kv, sh_v, dt, nkv, hd, kh, d, is_scaled ? sh_vs[head] : 1.f);
        write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, 0, ko, vo, sh_fwht);
        __syncthreads();
      }
    }
  }
  if (kv.host_writes) host_writes_done();
}

// ---- rel_attn_prep ------------------------------------------------------------------------
// The rows a launch prepares, and how: their queries, keys, values and relative-position factors (ld floats a row),
// what clips each, and where the queries and factors go (K and V go into the cache).
struct RelPrep {
  const float *q, *k, *v, *r;
  int ldq, ldk, ldv, ldr;
  const float *q_clip_w, *r_clip_w;
  float qk_clip, rel_clip, v_eps;
  int log_floor;
  float log_alpha;
  int nh, nkv, hd, d_rel, is_swa;
  float *q_out, *r_out;
};
// The position of a launch's first row.
__device__ __forceinline__ int prep_base(const DevParams* P, int pos_sel, int pos_add) {
  return (pos_sel == kPosStart ? P->start : P->position) + pos_add;
}
// What a query and its factors are scaled by at a position: it grows with the log of the position past log_floor.
__device__ __forceinline__ float prep_tau(const RelPrep& in, int pos) {
  return (!in.is_swa && in.log_floor > 0 && in.log_alpha > 0.f && pos + 1 > in.log_floor)
             ? float(1.0 + double(in.log_alpha) * log(double(pos + 1) / double(in.log_floor)))
             : 1.f;
}
// The factor that brings a vector of squared length sq to length `clip` where it is longer.
__device__ __forceinline__ float prep_clip(float sq, float clip) {
  return fminf(1.f, fmaxf(0.f, clip / (sqrtf(sq) + 1e-6f)));
}
// Value x into a cache's K or V at `at`, as E4M3 times its head's scale (fp8) or in binary16; returns it as stored.
__device__ __forceinline__ float prep_store(void* to, size_t at, float x, bool fp8, float scale) {
  if (fp8) {
    const uint8_t code = scale > 0.f ? __nv_cvt_float_to_fp8(x / scale, __NV_SATFINITE, __NV_E4M3) : 0;
    static_cast<uint8_t*>(to)[at] = code;
    return __half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)) * scale;
  }
  const kv16 half = __float2half_rn(x);
  static_cast<kv16*>(to)[at] = half;
  return __half2float(half);
}

// grid (nh + nkv, rows); block size = round_up_32(max(hd, d_rel)).
// When HasKvSc is true (rounds), KV blocks run exact K & V ShortConv (static + optional dynamic taps)
// on k_in/v_in, update replay/win_out, and immediately perform K L2 clip, V RMSNorm, and KV cache write.
// A block's work for head hidx (the q heads, then the k heads) of row r of nrows: k_rel_attn_prep's, and
// k_rel_attn_prep_seqs' for its sequence (the same code in both kernels).
template <bool Compact, bool HasKvSc>
__device__ __forceinline__ void rel_attn_prep_block(const RelPrep& in, const DevParams* P, int base, const KvRef& kv,
                                                    int strata_base, const KvShortConv& kv_sc, int hidx, int r,
                                                    int nrows) {
  pdl_trigger();
  extern __shared__ float sh[];
  const int d = threadIdx.x, nkv = in.nkv, hd = in.hd;
  const int pos = base + r;

  if (hidx < in.nh) {
    __shared__ float sm_tau;
    if (d == 0) sm_tau = prep_tau(in, pos);
    __syncthreads();
    const float tau = sm_tau;
    auto head = [&](const float* x, int ld, const float* w, int n, float clip, float* out) {  // clipped, then * tau
      const float v = d < n ? x[size_t(r) * ld + hidx * n + d] * w[size_t(hidx) * n + d] : 0.f;
      const float f = prep_clip(block_sum(v * v), clip) * tau;
      if (d < n) out[(size_t(r) * in.nh + hidx) * n + d] = v * f;
    };
    head(in.q, in.ldq, in.q_clip_w, hd, in.qk_clip, in.q_out);
    head(in.r, in.ldr, in.r_clip_w, in.d_rel, in.rel_clip, in.r_out);
    return;
  }

  // KV head: optional fused K/V ShortConv, then K L2 clip (no scale), V no-gamma RMSNorm, write to kv.slot_of(pos).
  const int kh = hidx - in.nh;
  float kx = 0.f, vx = 0.f;
  if constexpr (HasKvSc) {
    if (d < hd) {
      const int c = kh * hd + d, hist = kv_sc.conv - 1;
      const bool skip_sc = (kv_sc.skip == kSkipIfStopped && P->stopped) || (kv_sc.skip == kSkipIfNoop && P->noop);
      const float* win_in = kv_sc.win + size_t(slot_of(P, kv_sc.in_sel)) * kv_sc.win_stride;
      float* replay =
          kv_sc.replay && !skip_sc
              ? kv_sc.replay + size_t(replay_slot_of(P, kv_sc.replay_sel)) * kv_sc.replay_stride +
                    size_t(r) * kv_sc.ch_total + c
              : nullptr;
      // Channel c of K, and of V (the window's channels from nkv hd on), at row t, or before the rows in the window.
      const int of_v = nkv * hd;
      auto k_at = [&](int t) {
        return t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + c] : in.k[size_t(t) * in.ldk + c];
      };
      auto v_at = [&](int t) {
        return t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + of_v + c] : in.v[size_t(t) * in.ldv + c];
      };
      const float* k_w = kv_sc.k_w + size_t(c) * kv_sc.conv;
      const float* v_w = kv_sc.v_w + size_t(c) * kv_sc.conv;
      const float* k_dyn = kv_sc.k_dyn ? kv_sc.k_dyn + (size_t(r) * nkv + kh) * kv_sc.conv : nullptr;
      const float* v_dyn = kv_sc.v_dyn ? kv_sc.v_dyn + (size_t(r) * nkv + kh) * kv_sc.conv : nullptr;
      if (kv_sc.conv == 4) {
        // conv 4 (Inkling-2's): K's and V's loads all go out before any of their sums (one memory latency, where the
        // loops below wait for each tap in turn); the same products in the same order.
        float ks[4], vs[4], kw[4], vw[4], kd[4] = {0.f, 0.f, 0.f, 0.f}, vd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) ks[k] = k_at(r - 3 + k), vs[k] = v_at(r - 3 + k);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          kw[k] = __ldg(k_w + k), vw[k] = __ldg(v_w + k);
          if (k_dyn) kd[k] = k_dyn[k];
          if (v_dyn) vd[k] = v_dyn[k];
        }
        if (replay) replay[0] = ks[3], replay[of_v] = vs[3];
        auto conv4 = [&](const float (&x)[4], const float (&w)[4], bool dynamic, const float (&dyn)[4]) {
          float acc = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) acc = __fmaf_rn(x[k], w[k], acc);
          if (dynamic) {
#pragma unroll
            for (int lag = 0; lag < 4; ++lag) acc = __fmaf_rn(x[3 - lag], dyn[lag], acc);
          }
          return (x[3] + acc) * rsqrtf(float((dynamic ? 2 : 1) * 4 + 1));
        };
        kx = conv4(ks, kw, k_dyn, kd);
        vx = conv4(vs, vw, v_dyn, vd);
      } else {
        auto conv = [&](auto at, const float* w, const float* dyn, float* keep) {
          const float x = at(r);
          if (keep) *keep = x;
          float acc = 0.f;
          for (int k = 0; k < hist; ++k) acc = __fmaf_rn(at(r - hist + k), __ldg(w + k), acc);
          acc = __fmaf_rn(x, __ldg(w + hist), acc);
          if (dyn) {
            acc = __fmaf_rn(x, dyn[0], acc);
            for (int lag = 1; lag < kv_sc.conv; ++lag) acc = __fmaf_rn(at(r - lag), dyn[lag], acc);
          }
          return (x + acc) * rsqrtf(float((dyn ? 2 : 1) * kv_sc.conv + 1));
        };
        kx = conv(k_at, k_w, k_dyn, replay);
        vx = conv(v_at, v_w, v_dyn, replay ? replay + of_v : nullptr);
      }
      // Ascending k guarantees hist + src_r = k + 1 > k when nrows == 1 (race-free even if next_sel == in_sel;
      // launcher rejects next_sel == in_sel when nrows > 1).
      if (!skip_sc && kv_sc.next_sel >= 0 && r == 0) {
        float* win_out = kv_sc.win + size_t(slot_of(P, kv_sc.next_sel)) * kv_sc.win_stride;
        for (int k = 0; k < hist; ++k) {
          win_out[size_t(k) * kv_sc.ch_total + c] = k_at(nrows - hist + k);
          win_out[size_t(k) * kv_sc.ch_total + of_v + c] = v_at(nrows - hist + k);
        }
      }
    }
  } else if (d < hd) {
    kx = in.k[size_t(r) * in.ldk + kh * hd + d];
    vx = in.v[size_t(r) * in.ldv + kh * hd + d];
  }
  if (pos < 0) return;
  float sq[2] = {kx * kx, vx * vx};
  block_sum_n(sq);
  const float ko = kx * prep_clip(sq[0], in.qk_clip);
  const float vo = vx * rsqrtf(sq[1] / float(hd) + in.v_eps);

  const int cell = kv.slot_of(pos);
  const size_t head = size_t(cell) * nkv + kh;
  float ko_s = ko, vo_s = vo, amax[2] = {0.f, 0.f};
  if (kv.fp8()) {
    if (d < hd) amax[0] = fabsf(ko), amax[1] = fabsf(vo);
    block_max_n(amax);
    amax[0] /= 448.f, amax[1] /= 448.f;
    if (d == 0) kv.kscales(cell)[head] = amax[0], kv.vscales(cell)[head] = amax[1];
  }
  if (d < hd) {
    ko_s = prep_store(kv.k, head * hd + d, ko, kv.fp8(), amax[0]);
    vo_s = prep_store(kv.v, head * hd + d, vo, kv.fp8(), amax[1]);
  }

  // Low-bit Strata copy (FWHT + uniform quantization + StrataLayout packing on the exact stored K/V value so eager
  // rel_attn_prep and lazy materialize_strata_from_kv produce bit-identical Strata codes and grids).
  if (kv.kq) {
    write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, strata_base, ko_s, vo_s, sh);
  }
  if (kv.host_writes) host_writes_done();  // as k_attn_prep
}

template <bool Compact = false, bool HasKvSc = false>
__global__ void k_rel_attn_prep(RelPrep in, const DevParams* P, int pos_sel, KvRef kv, int pos_add, int strata_base,
                                KvShortConv kv_sc) {
  rel_attn_prep_block<Compact, HasKvSc>(in, P, prep_base(P, pos_sel, pos_add), kv, strata_base, kv_sc, blockIdx.x,
                                        blockIdx.y, int(gridDim.y));
}

// rel_attn_prep_seqs: grid (nh + nkv, the launch's rows); a row's blocks k_rel_attn_prep's of its sequence's own
// launch: its sequence's rows of the row buffers from the sequence's first, the row's index among them, the
// sequence's position, cache, K/V ShortConv window and replay (a round's rows: positions from P->position).
template <bool Compact, bool HasKvSc>
__global__ void k_rel_attn_prep_seqs(const RelSeq* seqs, RelPrep in, KvShortConv kv_sc) {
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
  if (kv_sc.k_dyn) kv_sc.k_dyn += first * in.nkv * kv_sc.conv;
  if (kv_sc.v_dyn) kv_sc.v_dyn += first * in.nkv * kv_sc.conv;
  in.q += first * in.ldq, in.k += first * in.ldk, in.v += first * in.ldv, in.r += first * in.ldr;
  in.q_out += first * in.nh * in.hd, in.r_out += first * in.nh * in.d_rel;
  rel_attn_prep_block<Compact, HasKvSc>(in, s.P, s.P->position, s.kv, 0, kv_sc, blockIdx.x, int(blockIdx.y) - s.first,
                                        s.rows);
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
  float lok = -knmax;
  float stepk = __fdiv_rn(__fsub_rn(kmax, lok), float(top + 1));
  float lov = -vnmax;
  float stepv = __fdiv_rn(__fsub_rn(vmax, lov), float(top + 1));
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

// A query head's row and its factors, each clipped, then * tau: a warp of k_rel_attn_prep_warp's.
__device__ __forceinline__ void prep_qr_warp(const RelPrep& in, int r, int hh, int lane, float tau) {
  auto head = [&](const float* x, int ld, const float* w, int n, float clip, float* out) {
    float v[4], sq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + 32 * j;
      v[j] = d < n ? x[size_t(r) * ld + hh * n + d] * w[size_t(hh) * n + d] : 0.f;
      sq[j] = v[j] * v[j];
    }
    const float f = prep_clip(prep_quarter_sum(sq), clip) * tau;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < n) out[(size_t(r) * in.nh + hh) * n + lane + 32 * j] = v[j] * f;
  };
  head(in.q, in.ldq, in.q_clip_w, in.hd, in.qk_clip, in.q_out);
  head(in.r, in.ldr, in.r_clip_w, in.d_rel, in.rel_clip, in.r_out);
}
// A key/value head's row: K clipped, V normed (no gamma), into the cache at position pos; ko and vo: as stored.  hd:
// the head dim, a constant where the kernel knows it.
__device__ __forceinline__ void prep_kv_warp(const RelPrep& in, const KvRef& kv, int r, int pos, int kh, int hd,
                                             int lane, float (&ko)[4], float (&vo)[4]) {
  float ks[4], vs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    ko[j] = d < hd ? in.k[size_t(r) * in.ldk + kh * hd + d] : 0.f;
    vo[j] = d < hd ? in.v[size_t(r) * in.ldv + kh * hd + d] : 0.f;
    ks[j] = ko[j] * ko[j];
    vs[j] = vo[j] * vo[j];
  }
  const float kfac = prep_clip(prep_quarter_sum(ks), in.qk_clip);
  const float vinv = rsqrtf(prep_quarter_sum(vs) / float(hd) + in.v_eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) ko[j] *= kfac, vo[j] *= vinv;
  const int cell = kv.slot_of(pos);
  const size_t head = size_t(cell) * in.nkv + kh;
  float ksc = 0.f, vsc = 0.f;
  if (kv.fp8()) {
#pragma unroll
    for (int j = 0; j < 4; ++j) ksc = fmaxf(ksc, fabsf(ko[j])), vsc = fmaxf(vsc, fabsf(vo[j]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ksc = fmaxf(ksc, __shfl_xor_sync(0xffffffffu, ksc, o));
      vsc = fmaxf(vsc, __shfl_xor_sync(0xffffffffu, vsc, o));
    }
    ksc /= 448.f, vsc /= 448.f;
    if (lane == 0) kv.kscales(cell)[head] = ksc, kv.vscales(cell)[head] = vsc;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    if (d >= hd) continue;
    ko[j] = prep_store(kv.k, head * hd + d, ko[j], kv.fp8(), ksc);
    vo[j] = prep_store(kv.v, head * hd + d, vo[j], kv.fp8(), vsc);
  }
}

// Q/R-only warp kernel for Strata passes: avoids compiling Strata FWHT register state into the 75% Q/R CTAs.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_qr_warp(RelPrep in, const DevParams* P, int pos_sel, int pos_add) {
  pdl_trigger();
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = blockIdx.x * 4 + warp, r = blockIdx.y;
  if (threadIdx.x == 0) sm_tau = prep_tau(in, prep_base(P, pos_sel, pos_add) + r);
  __syncthreads();
  if (hh < in.nh) prep_qr_warp(in, r, hh, lane, sm_tau);
}

// 16-position Strata-aligned K/V prep kernel: each 4-warp CTA owns one (kh, 16-pos strata block), stages full tiles
// in 2 KiB SMEM, and flushes kv.kq / kv.vq in contiguous coalesced writes instead of 16-way 64-byte scattered sectors.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_kv_strata16(RelPrep in, int rows, const DevParams* P, int pos_sel, KvRef kv, int pos_add,
                                int strata_base) {
  constexpr int HD = 128;
  const int nkv = in.nkv;
  pdl_trigger();
  __shared__ uint8_t strata_codes[4][2][128];
  __shared__ uint32_t sm_kq[256], sm_vq[256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = blockIdx.x;
  if (kh >= nkv) return;
  const int base = prep_base(P, pos_sel, pos_add);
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
    float ko[4], vo[4];
    prep_kv_warp(in, kv, r, pos, kh, HD, lane, ko, vo);
    write_strata_codes_warp128(kv, nkv, pos, kh, lane, strata_base, ko, vo, strata_codes[warp][0],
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
    k_rel_attn_prep_warp(RelPrep in, const DevParams* P, int pos_sel, KvRef kv, int pos_add, int strata_base) {
  pdl_trigger();
  __shared__ uint8_t strata_codes[WriteStrata ? 4 : 1][2][WriteStrata ? 128 : 1];
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hidx = blockIdx.x * 4 + warp, r = blockIdx.y;
  const int pos = prep_base(P, pos_sel, pos_add) + r;
  if (threadIdx.x == 0) sm_tau = prep_tau(in, pos);
  __syncthreads();
  if (hidx >= in.nh + in.nkv) return;
  if (hidx < in.nh) {
    prep_qr_warp(in, r, hidx, lane, sm_tau);
    return;
  }
  if (pos < 0) return;
  const int kh = hidx - in.nh;
  float ko[4], vo[4];
  prep_kv_warp(in, kv, r, pos, kh, in.hd, lane, ko, vo);
  if constexpr (WriteStrata)
    write_strata_codes_warp128(kv, in.nkv, pos, kh, lane, strata_base, ko, vo, strata_codes[warp][0],
                               strata_codes[warp][1]);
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
  const RelPrep in{q_in, k_in, v_in, r_in, ldq, ldk, ldv, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
                   log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out};
  if (warp_heads && threads == 128 && !has_sc) {  // option attn_prep_warp
    if (!kv.kq) {
      k_rel_attn_prep_warp<false><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
          in, P, pos_sel, kv, pos_add, strata_base);
      return;
    }
    if (hd == 128 && kv.words > 0 && kv.words <= 16) {
      if (rows >= 16) {
        k_rel_attn_prep_qr_warp<<<dim3(ceil_div(nh, 4), rows), 128, 0, st>>>(in, P, pos_sel, pos_add);
        k_rel_attn_prep_kv_strata16<<<dim3(nkv, ceil_div(rows, 16) + 1), 128, 0, st>>>(
            in, rows, P, pos_sel, kv, pos_add, strata_base);
      } else {
        k_rel_attn_prep_warp<true><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
            in, P, pos_sel, kv, pos_add, strata_base);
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
        in, P, pos_sel, kv, pos_add, strata_base, sc);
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
  const RelPrep in{q_in, k_in, v_in, r_in, ldq, ldk, ldv, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
                   log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out};
  const dim3 grid(nh + nkv, rows);
  rel_prep_kernel(kind.compact, has_sc, [&](auto compact_tag, auto sc_tag) {
    k_rel_attn_prep_seqs<decltype(compact_tag)::value, decltype(sc_tag)::value><<<grid, threads, smem, st>>>(
        dev, in, sc);
  });
  return true;
}

}  // namespace flyx::cuda
