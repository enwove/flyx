// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention for decode, verification and drafting: K/V prep, split-K (per head or per KV-head group), combine; the dispatch to prefill attention.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "backends/cuda/kernels/attn_prep.cuh"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/strata_pack.cuh"
#include "backends/cuda/variants/attention_rows.h"
#include <climits>

namespace flyx::cuda {
namespace {

// ---- attention ---------------------------------------------------------------------------
// grid (ceil((nh + nkv) / hpb), rows); block = hd threads, heads hpb * blockIdx.x .. of row blockIdx.y
// (the q heads, then the k heads).  The rotation of pair i (dims i and i + half)
// is computed once per block: rope_cs is double pow and fmod, slow on this GPU
// (1/64-rate float64), so many rows give a block several heads; decode keeps one
// per block.  The barriers of block_sum separate a head's reads of sh from the
// next head's writes.
// M-RoPE (mrope.active()) and the q/k/v bias (bias set) are read at run time: a launch's few uniform branches, one
// kernel's code for every model's prep (the same values as a kernel compiled for them).
// attn_prep_block: the block of row r (its heads by blockIdx.x), for k_attn_prep (r its blockIdx.y) and for
// k_attn_prep_seqs.
template <bool Compact, bool NoPE>
__device__ __forceinline__ void attn_prep_block(const float* qkv, int ld, int q_off, int k_off, int v_off,
                                                const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                                float norm_offset, float eps, double theta, int rot_dim, int nh,
                                                int nkv, int hd, const DevParams* P, int pos_sel, int skip_if_noop,
                                                float* q_out, KvRef kv, int pos_add, int hpb, const TreeRows* tree,
                                                const double* __restrict__ rope, int strata_base, MRoPE mrope,
                                                const float* __restrict__ bias, float v_eps, int r) {
  extern __shared__ float sh[];
  const int d = threadIdx.x;
  const int h0 = blockIdx.x * hpb;
  const int h_end = min(nh + nkv, h0 + hpb);

  // Preload static model weights and rotary inverse frequencies ahead of pdl_wait() (numerics.md rule 5):
  // qkv, P, tree, and mrope.pos_3d may be written by the preceding kernel and are never touched before pdl_wait().
  const float qn_w = (q_norm && h0 < nh) ? q_norm[d] : 0.f;
  const float kn_w = (k_norm && h_end > nh) ? k_norm[d] : 0.f;
  float b_qk0 = 0.f, b_v0 = 0.f;
  if (bias && hpb == 1) {
    const bool is_q0 = h0 < nh;
    const int head0 = is_q0 ? h0 : h0 - nh;
    b_qk0 = bias[(is_q0 ? q_off : k_off) + head0 * hd + d];
    if (!is_q0) b_v0 = bias[v_off + head0 * hd + d];
  }
  double inv_freq = 0.0;
  if constexpr (!NoPE) {
    const int half = rot_dim / 2;
    if (d < half) inv_freq = rope ? rope[d] : rope_inv(d, rot_dim, theta, mrope.yarn);
  }

  // Wait for preceding producer (e.g. w_in GEMM or shift_params) to complete all writes (including gate in proj)
  // before touching producer-written inputs or releasing dependent attention kernels.
  pdl_wait();
  pdl_trigger();

  if (skip_if_noop && P->noop) return;
  // A tree's row is rotated to its depth's position and written to its own row's slot.
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int slot = base + r;
  float* cs = NoPE ? nullptr : (sh + hd);
  float* strata_sh = NoPE ? sh : (sh + hd + rot_dim);
  if constexpr (!NoPE) {
    const int half = rot_dim / 2;
    if (d < half) {  // the pair's factor from rope_table, or its pow (a pair never registered)
      const int pos = base + tree_depth(tree, r);
      int rpos = pos;
      if (mrope.active()) {
        int pt, ph, pw;
        if (mrope.pos_3d) {
          pt = mrope.pos_3d[3 * r + 0];
          ph = mrope.pos_3d[3 * r + 1];
          pw = mrope.pos_3d[3 * r + 2];
        } else {
          pt = ph = pw = pos + P->rope_delta;
        }
        int ax = 0;
        if (mrope.interleaved) {
          if (d % 3 == 1 && d < 3 * mrope.sec[1]) ax = 1;
          else if (d % 3 == 2 && d < 3 * mrope.sec[2]) ax = 2;
        } else {
          if (d < mrope.sec[0]) ax = 0;
          else if (d < mrope.sec[0] + mrope.sec[1]) ax = 1;
          else ax = 2;
        }
        rpos = ax == 0 ? pt : (ax == 1 ? ph : pw);
      }
      rope_cs_inv(rpos, inv_freq, &cs[d], &cs[half + d], mrope.yarn.mscale());
    }
  } else {
    (void)inv_freq;
  }
  for (int hidx = h0; hidx < h_end; ++hidx) {
    const bool is_q = hidx < nh;
    const int head = is_q ? hidx : hidx - nh;
    const float* src = qkv + size_t(r) * ld + (is_q ? q_off : k_off) + head * hd;
    const bool has_norm = is_q ? (q_norm != nullptr) : (k_norm != nullptr);  // block-uniform, like is_q
    const float nw = is_q ? qn_w : kn_w;
    float nv = src[d];
    if (bias) nv += (hpb == 1) ? b_qk0 : bias[(is_q ? q_off : k_off) + head * hd + d];  // the row's q or k bias
    const float out =
        attn_prep_head_w<NoPE>(nv, d, has_norm, nw, norm_offset, eps, hd, rot_dim, cs, sh, hidx > h0);
    if (is_q) {
      q_out[(size_t(r) * nh + head) * hd + d] = out;
    } else if (slot >= 0) {  // block-uniform, like is_q
      const int cell = kv.slot_of(slot);  // a ring's slot
      const size_t at = (size_t(cell) * nkv + head) * hd + d;
      float vv = qkv[size_t(r) * ld + v_off + head * hd + d];
      if (bias) vv += (hpb == 1) ? b_v0 : bias[v_off + head * hd + d];
      if (v_eps > 0.f) vv *= rsqrtf(block_sum(vv * vv) / hd + v_eps);  // v normed without a weight (Gemma 4)
      if (kv.fp8()) {  // e4m3 with the row's scale amax / 448
        float amax[2] = {fabsf(out), fabsf(vv)};
        block_max_n(amax);
        const float ksc = amax[0] / 448.f, vsc = amax[1] / 448.f;
        static_cast<uint8_t*>(kv.k)[at] = ksc > 0.f ? __nv_cvt_float_to_fp8(out / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
        static_cast<uint8_t*>(kv.v)[at] = vsc > 0.f ? __nv_cvt_float_to_fp8(vv / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
        if (d == 0) {
          kv.kscales(cell)[size_t(cell) * nkv + head] = ksc;
          kv.vscales(cell)[size_t(cell) * nkv + head] = vsc;
        }
      } else if (kv.nvfp4()) {  // three-level NVFP4: packed 32-bit e2m1 codes + e4m3 scale per 16 + fp32 row inv
        const size_t pr = size_t(KvRef::nvfp4_row(nkv, hd));
        uint8_t* krow = static_cast<uint8_t*>(kv.k) + size_t(cell) * pr;
        uint8_t* vrow = static_cast<uint8_t*>(kv.v) + size_t(cell) * pr;
        attn_prep_kv_nvfp4(krow, vrow, kv.kscales(cell) + size_t(cell) * nkv + head,
                           kv.vscales(cell) + size_t(cell) * nkv + head, nkv, hd, head, d, out, vv);
      } else {
        attn_prep_kv16(static_cast<kv16*>(kv.k), static_cast<kv16*>(kv.v), at, out, vv, kv.saturate);
      }
      if (kv.kq) {
        write_strata_codes<Compact, false>(kv, nkv, hd, slot, head, d, strata_base, out, vv, strata_sh);
        if (hidx + 1 < h_end) __syncthreads();  // keep pack_strata_words reads ahead of the next head's writes
      }
    }
  }
  if (kv.host_writes) host_writes_done();  // the row and its copy where the kernel after reads them
}
template <bool Compact, bool NoPE>
__global__ void k_attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm, float norm_offset,
                            float eps, double theta, int rot_dim, int nh, int nkv, int hd, const DevParams* P,
                            int pos_sel, int skip_if_noop, float* q_out, KvRef kv, int pos_add, int hpb,
                            const TreeRows* tree, const double* __restrict__ rope, int strata_base,
                            MRoPE mrope = {}, const float* __restrict__ bias = nullptr, float v_eps = 0.f) {
  attn_prep_block<Compact, NoPE>(qkv, ld, q_off, k_off, v_off, q_norm, k_norm, norm_offset, eps, theta, rot_dim, nh,
                                 nkv, hd, P, pos_sel, skip_if_noop, q_out, kv, pos_add, hpb, tree, rope, strata_base,
                                 mrope, bias, v_eps, blockIdx.y);
}
// attn_prep_seqs: grid (ceil((nh + nkv) / hpb), the sequences' rows); a block is k_attn_prep's for its row r of the
// launch's rows (qkv and q_out: the launch's) on that row's sequence: its cache, and the position its base (pos_sel)
// + the launch's pos_add + r - first.
template <bool NoPE>
__global__ void k_attn_prep_seqs(const __grid_constant__ AttnSeqs t, const float* qkv, int ld, int q_off, int k_off,
                                 int v_off, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                 float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd,
                                 int pos_sel, int skip_if_noop, float* q_out, int hpb,
                                 const double* __restrict__ rope, MRoPE mrope, const float* __restrict__ bias,
                                 float v_eps) {
  int r;
  const int i = t.of_block(1, blockIdx.y, &r);
  attn_prep_block<false, NoPE>(qkv, ld, q_off, k_off, v_off, q_norm, k_norm, norm_offset, eps, theta, rot_dim, nh, nkv,
                               hd, t.e[i].P, pos_sel, skip_if_noop, q_out, t.kv(i), t.shift(i), hpb, nullptr, rope, 0,
                               mrope, bias, v_eps, r);
}

// k_attn_prep for a prefill pass's rows whose heads take no norm and are rotated whole (rot_dim == HD) into a
// binary16 cache with no low-bit copy: a block a row, a warp a head at a time (lane i its pairs i + 32 j and their
// partners i + 32 j + HD / 2), so no barrier between heads; each warp's loads of all its heads issued before the
// row's rotary factors are ready (one barrier).  The same values: k_attn_prep's sums and rotation (fma(a, c, -(b s))
// and fma(b, c, a s)), the same roundings.  rope_cs: the k heads alone, and the row's factors there for the attention
// to rotate q itself (FlashForms::cs).  RTX PRO 6000, gpt-oss-20b's passes of 8192 rows: 215 us (k_attn_prep's 229),
// 24 us with rope_cs.
constexpr int kPrepPassWarps = 8, kPrepPassHeads = 12;  // a block's warps; the most heads (q and k) a warp takes
template <int HD>
__global__ void __launch_bounds__(32 * kPrepPassWarps)
    k_attn_prep_pass(const float* qkv, int ld, int q_off, int k_off, int v_off, int nh, int nkv, const DevParams* P,
                     int pos_sel, int skip_if_noop, float* q_out, KvRef kv, int pos_add,
                     const double* __restrict__ rope, float mscale, const float* __restrict__ bias, float* rope_cs) {
  constexpr int HALF = HD / 2, PL = HALF / 32;  // pairs a lane
  static_assert(HALF <= 32 * kPrepPassWarps, "one thread per rotary pair for static inv_freq preload");
  __shared__ float cs[2][HALF];
  const double inv_freq = int(threadIdx.x) < HALF ? rope[threadIdx.x] : 0.0;
  pdl_wait();
  pdl_trigger();
  if (skip_if_noop && P->noop) return;
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add, pos = base + r;
  const int first = rope_cs ? nh : 0;  // the heads this launch writes: q's (unless rope_cs) and k's
  const float* row = qkv + size_t(r) * ld;
  float lo[kPrepPassHeads][PL], hi[kPrepPassHeads][PL], vlo[kPrepPassHeads][PL], vhi[kPrepPassHeads][PL];
#pragma unroll
  for (int j = 0; j < kPrepPassHeads; ++j) {
    const int hidx = first + warp + kPrepPassWarps * j;
    if (hidx >= nh + nkv) break;
    const int off = hidx < nh ? q_off + hidx * HD : k_off + (hidx - nh) * HD, voff = v_off + (hidx - nh) * HD;
#pragma unroll
    for (int p = 0; p < PL; ++p) {
      const int i = lane + 32 * p;
      lo[j][p] = row[off + i] + (bias ? bias[off + i] : 0.f);
      hi[j][p] = row[off + i + HALF] + (bias ? bias[off + i + HALF] : 0.f);
      if (hidx >= nh) {  // a k head's v
        vlo[j][p] = row[voff + i] + (bias ? bias[voff + i] : 0.f);
        vhi[j][p] = row[voff + i + HALF] + (bias ? bias[voff + i + HALF] : 0.f);
      }
    }
  }
  // each pair's cosine and sine as k_attn_prep takes them: the table's factor, and the block's YaRN mscale on both
  if (int(threadIdx.x) < HALF) {
    const int i = int(threadIdx.x);
    rope_cs_inv(pos, inv_freq, &cs[0][i], &cs[1][i], mscale);
    if (rope_cs) rope_cs[size_t(r) * HD + i] = cs[0][i], rope_cs[size_t(r) * HD + HALF + i] = cs[1][i];
  }
  __syncthreads();
  const int cell = kv.slot_of(pos);
#pragma unroll
  for (int j = 0; j < kPrepPassHeads; ++j) {
    const int hidx = first + warp + kPrepPassWarps * j;
    if (hidx >= nh + nkv) break;
    const bool is_q = hidx < nh;
    const int head = is_q ? hidx : hidx - nh;
#pragma unroll
    for (int p = 0; p < PL; ++p) {
      const int i = lane + 32 * p;
      const float c = cs[0][i], s = cs[1][i], a = lo[j][p], b = hi[j][p];
      const float out_lo = __fmaf_rn(a, c, -__fmul_rn(b, s)), out_hi = __fmaf_rn(b, c, __fmul_rn(a, s));
      if (is_q) {
        float* q = q_out + (size_t(r) * nh + head) * HD;
        q[i] = out_lo;
        q[i + HALF] = out_hi;
      } else if (pos >= 0) {
        const size_t at = (size_t(cell) * nkv + head) * HD + i;
        kv16* K = static_cast<kv16*>(kv.k);
        kv16* V = static_cast<kv16*>(kv.v);
        K[at] = kv.saturate ? kv16_of(out_lo) : __float2half_rn(out_lo);
        K[at + HALF] = kv.saturate ? kv16_of(out_hi) : __float2half_rn(out_hi);
        V[at] = kv.saturate ? kv16_of(vlo[j][p]) : __float2half_rn(vlo[j][p]);
        V[at + HALF] = kv.saturate ? kv16_of(vhi[j][p]) : __float2half_rn(vhi[j][p]);
      }
    }
  }
  if (kv.host_writes) host_writes_done();
}

// Partial attention over one split of the keys for up to RT rows of one head.
// grid (nh, splits, ceil(rows / RT)); block 128 (4 warps; warp w takes the keys
// j with j % 4 == w).  A row's keys are split by its own position (causal:
// position + 1 keys), never by the rows it shares the launch with, so
// verifying k rows gives each row the bits that decoding it alone gives.
// window > 0: a row at position p sees only the keys j with |p - j| < window.
// mma_from: a row of this many active keys or more is attention_rows_mma's (head dim 512 or sliding window): it
// neither reads nor writes it.  Launched as that kernel's dependent (attention_split): a block with none of the rows
// leaves while it runs, but the first one, which waits for it first, so the combine after waits for both through this
// kernel's end.
// RT = 1 only for a tree round (its rows' round keys read from their ancestors' slots, tree_slot); RT = 4 has none of
// that code.
// attention_head_block: the block of the rows from r0 (head blockIdx.x, split blockIdx.y), for k_attention (r0 its
// blockIdx.z's) and for k_attention_seqs.
template <int HD, int RT>
__device__ __forceinline__ void attention_head_block(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv,
                                                     int rows, int causal, int extra, float scale, const DevParams* P,
                                                     float* part, int pos_add, int window, int slots,
                                                     const TreeRows* tree, SplitWindow sw, int ring, int mma_from,
                                                     int r0) {
  constexpr int DPL = HD / 32;
  __shared__ float s_m[4][RT], s_l[4][RT];
  __shared__ float s_acc[4][RT][HD];
  const int h = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int nrows = min(RT, rows - r0);
  int ks[RT], ke[RT], lo = INT_MAX, hi = 0;  // row i: keys [ks, ke) of this split; the block walks [lo, hi)
  unsigned mine = 0;  // bit i: row i is this kernel's (a mask: the write loop indexes it by a runtime row)
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    const int p = base + (RT == 1 ? tree_depth(tree, r0 + i) : r0 + i), all = causal ? p + 1 : base + extra;
    const int first = window > 0 ? max(0, p - window + 1) : 0, total = window > 0 ? min(all, p + window) : all;
    const int len = max(0, total - first);
    const int chunk = (len + splits - 1) / splits;
    const bool own = i < nrows && len < mma_from;
    mine |= unsigned(own) << i;
    ks[i] = own ? min(total, first + split * chunk) : 0;
    ke[i] = own ? min(total, ks[i] + chunk) : 0;
    if (own && ks[i] < ke[i]) {
      lo = min(lo, ks[i]);
      hi = max(hi, ke[i]);
    }
  }
  if (!mine) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) pdl_wait();
    return;
  }
  pdl_wait();  // q and the round's keys come from the kernels before
  const int orig_ks = ks[0], orig_ke = ke[0];
  if constexpr (RT == 1) {
    if (sw.state) {
      if (nrows <= 0 || !(mine & 1u)) return;
      if (orig_ks >= orig_ke) {
        if (sw.first) {
          float* pr = part + ((size_t(r0) * nh + h) * slots + split) * (HD + 2);
          for (int idx = threadIdx.x; idx < HD + 2; idx += blockDim.x) pr[idx] = idx == 0 ? -INFINITY : 0.f;
        }
        return;
      }
      ks[0] = max(orig_ks, sw.k_lo);
      ke[0] = min(orig_ke, sw.k_hi);
      lo = ks[0];
      hi = ke[0];
      if (lo >= hi) return;
    }
  }

  float qv[RT][DPL], acc[RT][DPL], m[RT], l[RT];
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[i][e] = 0.f;
      qv[i][e] = i < nrows ? q[(size_t(r0 + i) * nh + h) * HD + lane * DPL + e] : 0.f;
    }
  }
  if constexpr (RT == 1) {
    if (sw.state && orig_ks < sw.k_lo) {
      const float* wp = sw.carry + (size_t(r0) * nh + h) * kSplitStateFloats(HD) + warp * (HD + 40);
      m[0] = wp[0];
      l[0] = wp[1];
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[0][e] = wp[2 + lane * DPL + e];
    }
  }
  for (int j = lo < hi ? lo + ((warp - lo) & 3) : hi; j < hi; j += 4) {
    float kf[DPL], vf[DPL];
    const int key = RT == 1 ? tree_slot(tree, r0, base, j) : j;
    const int cell = ring > 0 ? key % ring : key;
    const size_t at = (size_t(cell) * nkv + kvh) * HD + lane * DPL;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      kf[e] = __half2float(Kc[at + e]);
      vf[e] = __half2float(Vc[at + e]);
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      if (j < ks[i] || j >= ke[i]) continue;  // uniform across the warp
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d += qv[i][e] * kf[e];
      const float sc = warp_sum(d) * scale;
      const float mn = fmaxf(m[i], sc);
      const float corr = __expf(m[i] - mn), p = __expf(sc - mn);
      l[i] = l[i] * corr + p;
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[i][e] = acc[i][e] * corr + p * vf[e];
      m[i] = mn;
    }
  }
  if constexpr (RT == 1) {
    if (sw.state && orig_ke > sw.k_hi) {
      float* wp = sw.state + (size_t(r0) * nh + h) * kSplitStateFloats(HD) + warp * (HD + 40);
      if (lane == 0) {
        wp[0] = m[0];
        wp[1] = l[0];
      }
#pragma unroll
      for (int e = 0; e < DPL; ++e) wp[2 + lane * DPL + e] = acc[0][e];
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    if (lane == 0) {
      s_m[warp][i] = m[i];
      s_l[warp][i] = l[i];
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][i][lane * DPL + e] = acc[i][e];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < RT * HD; idx += blockDim.x) {
    const int i = idx / HD, d = idx - i * HD;
    if (i >= nrows || !((mine >> i) & 1u)) continue;
    float M = -INFINITY;
    for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][i]);
    float L = 0.f, A = 0.f;
    if (M != -INFINITY)
      for (int w = 0; w < 4; ++w) {
        const float f = __expf(s_m[w][i] - M);
        L += s_l[w][i] * f;
        A += s_acc[w][i][d] * f;
      }
    float* pr = part + ((size_t(r0 + i) * nh + h) * slots + split) * (HD + 2);
    if (d == 0) {
      pr[0] = M;
      pr[1] = L;
    }
    pr[2 + d] = A;
  }
}
template <int HD, int RT>
__global__ void __launch_bounds__(128) k_attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv,
                                                   int rows, int causal, int extra, float scale, const DevParams* P,
                                                   float* part, int pos_add, int window, int slots,
                                                   const TreeRows* tree, SplitWindow sw = {},
                                                   int ring = 0, int mma_from = INT_MAX) {
  pdl_trigger();
  attention_head_block<HD, RT>(q, Kc, Vc, nh, nkv, rows, causal, extra, scale, P, part, pos_add, window, slots, tree,
                               sw, ring, mma_from, int(blockIdx.z) * RT);
}
// attention_seqs' kernels (this one, k_attention_gqa_seqs, k_attention_combine_seqs): the grids of k_attention,
// k_attention_gqa and k_attention_combine with the sequences' row blocks (AttnSeqs::blocks) where those have one
// sequence's; a block is that kernel's for its rows of the launch's (q, the partials, gate and out: the launch's rows)
// on their sequence: its cache, and its positions P->position + the launch's pos_add + r - first (causal, no tree).
template <int HD>
__global__ void __launch_bounds__(128) k_attention_seqs(const __grid_constant__ AttnSeqs t, const float* q, int nh,
                                                        int nkv, float scale, float* part, int window, int slots,
                                                        int mma_from) {
  pdl_trigger();
  int r0;
  const int i = t.of_block(4, blockIdx.z, &r0);
  const AttnSeqs::Seq& s = t.e[i];
  attention_head_block<HD, 4>(q, static_cast<const kv16*>(s.k), static_cast<const kv16*>(s.v), nh, nkv,
                              s.first + s.rows, 1, 0, scale, s.P, part, t.shift(i), window, slots, nullptr,
                              SplitWindow{}, window > 0 ? s.ring : 0, mma_from, r0);
}

// Split attention for decode and verification, by KV head: a block takes the
// G query heads that share one KV head (G = 4 for Qwen3.5-4B) and RT rows, so
// every key and value is read once for all of them.  For the scores a lane
// owns whole keys (the dot products need no shuffles); for the values a lane
// owns HD/32 dimensions.  Keys go to warps by 32-key tile (tile t to warp
// t % 4) and a row's keys are split by its own position: a tile with none of
// a row's keys leaves that row's state exactly as it was, so verifying k rows
// gives each row the bits that decoding it alone gives.
// grid (ceil(rows / RT), nkv, splits): the blocks of a round's rows for one
// split run next to each other and share its keys and values through L2 (with
// the rows last, a round deep in a long prompt read the whole cache from DRAM
// again for every few rows).  block 128.  Same partials as k_attention.
// A tree round's row (RT == 1, tree != nullptr) reads its round keys through s_path; RT == 2 has none of that code.
// attention_gqa_block: the block of the rows from r0 (KV head blockIdx.y, split blockIdx.z), for k_attention_gqa (r0
// its blockIdx.x's) and for k_attention_gqa_seqs.
template <int HD, int G, int RT, kv_storage::KvFormat F>
__device__ __forceinline__ void attention_gqa_block(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows,
                                                    int causal, int extra, float scale, const DevParams* P,
                                                    float* __restrict__ part, int pos_add, int below, int slots,
                                                    const TreeRows* __restrict__ tree, SplitWindow sw, int r0) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SCALED = FP8 || NV;
  constexpr int QN = G * RT, DPL = HD / 32, CH = HD / 8;
  __shared__ __align__(16) float Qs[QN][HD];
  __shared__ float s_m[4][QN], s_l[4][QN];
  __shared__ float s_acc[4][QN][HD];
  const int kvh = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int base = P->position + pos_add;
  const int nrows = min(RT, rows - r0);
  // A tree's row (RT == 1): its path's slots in shared memory (filled with Qs below), so a key's slot is no global load.
  __shared__ unsigned char s_path[RT == 1 ? FLYX_MAX_WIDE_ROWS : 1];
  auto slot = [&](int j) {  // where key j of the block's row is
    if constexpr (RT == 1) return (tree && j >= base) ? base + int(s_path[j - base]) : j;
    else return j;
  };
  int ks[RT], ke[RT], lo = INT_MAX, hi = 0;  // row i: keys [ks, ke) of this split; the block walks [lo, hi)
  bool own[RT];  // rows of fewer than `below` keys (the others are attention_rows_mma's)
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    // A row uses as many splits as its keys fill (short contexts do not pay for 32 splits), on 32-key tile
    // boundaries (each warp one tile per 128 keys).
    const int total = causal ? base + (RT == 1 && tree ? tree_depth(tree, r0 + i) : r0 + i) + 1 : base + extra;
    own[i] = i < nrows && total < below;
    attn_split_range(total, split, splits, &ks[i], &ke[i]);
    if (!own[i]) ks[i] = ke[i] = 0;
    if (own[i] && ks[i] < ke[i]) {
      lo = min(lo, ks[i]);
      hi = max(hi, ke[i]);
    }
  }
  const int orig_ks = ks[0], orig_ke = ke[0];
  if constexpr (RT == 1) {
    if (sw.state) {
      if (!own[0]) return;
      if (orig_ks >= orig_ke) {
        if (sw.first) {
          for (int idx = threadIdx.x; idx < QN * (HD + 2); idx += blockDim.x) {
            const int qi = idx / (HD + 2), e = idx - qi * (HD + 2);
            part[((size_t(r0) * nh + kvh * G + qi) * slots + split) * (HD + 2) + e] = e == 0 ? -INFINITY : 0.f;
          }
        }
        return;
      }
      ks[0] = max(orig_ks, sw.k_lo);
      ke[0] = min(orig_ke, sw.k_hi);
      lo = ks[0];
      hi = ke[0];
      if (lo >= hi) return;
    }
  }
  if (lo >= hi) {  // no keys for any of the block's rows in this split: empty partials
    for (int idx = threadIdx.x; idx < QN * (HD + 2); idx += blockDim.x) {
      const int qi = idx / (HD + 2), e = idx - qi * (HD + 2), i = qi / G, g = qi - i * G;
      if (!own[i]) continue;
      part[((size_t(r0 + i) * nh + kvh * G + g) * slots + split) * (HD + 2) + e] = e == 0 ? -INFINITY : 0.f;
    }
    return;
  }
  {  // the queries, 4 floats a load and every load before the first store (one at a time: 12 round trips, 2 us)
    constexpr int Q4 = QN * HD / 4, PER = (Q4 + 127) / 128;
    float4 qv[PER];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int idx = int(threadIdx.x) + 128 * u, qi = 4 * idx / HD, d = 4 * idx - qi * HD, i = qi / G, g = qi - i * G;
      qv[u] = idx < Q4 && i < nrows
                  ? *reinterpret_cast<const float4*>(q + (size_t(r0 + i) * nh + kvh * G + g) * HD + d)
                  : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int idx = int(threadIdx.x) + 128 * u, qi = 4 * idx / HD, d = 4 * idx - qi * HD;
      if (idx < Q4) *reinterpret_cast<float4*>(&Qs[qi][d]) = qv[u];
    }
  }
  static_assert(FLYX_MAX_WIDE_ROWS <= 128, "a thread of the block a path entry");
  if constexpr (RT == 1)
    if (tree && threadIdx.x < FLYX_MAX_WIDE_ROWS) s_path[threadIdx.x] = tree->path[r0][threadIdx.x];
  __syncthreads();

  float acc[QN][DPL], m[QN], lp[QN];
#pragma unroll
  for (int qi = 0; qi < QN; ++qi) {
    m[qi] = -INFINITY;
    lp[qi] = 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) acc[qi][e] = 0.f;
  }
  if constexpr (RT == 1) {
    if (sw.state && orig_ks < sw.k_lo) {
#pragma unroll
      for (int qi = 0; qi < QN; ++qi) {
        const float* wp = sw.carry + (size_t(r0) * nh + kvh * G + qi) * kSplitStateFloats(HD) + warp * (HD + 40);
        m[qi] = wp[0];
        lp[qi] = wp[1 + lane];
#pragma unroll
        for (int e = 0; e < DPL; ++e) acc[qi][e] = wp[33 + lane * DPL + e];
      }
    }
  }
  if (lo < hi) {
    const int t0 = lo >> 5, t1 = (hi - 1) >> 5;
    // A lane's value slice of one key: VW 32-bit words; VB keys per batch.
    // Every load of a key row (scores) or of a batch of value slices is issued
    // before the first use, so a tile waits three round trips to DRAM (the
    // key row, two batches of values) where loads issued 8 at a time waited
    // eight; the sums run in the same order.  (32 keys per batch: slower, the
    // compiler no longer keeps them all in flight.)
    constexpr int VBYTES = NV ? (DPL > 1 ? DPL / 2 : 1) : DPL * (FP8 ? 1 : 2);
    constexpr int VW = VBYTES >= 4 ? VBYTES / 4 : 1, VB = 16;
    for (int t = t0 + ((warp - t0) & 3); t <= t1; t += 4) {
      const int j = (t << 5) + lane;
      const int kn = min(32, hi - (t << 5));  // keys of the tile below hi (the same for the whole warp)
      // The first batch of value slices loads while the softmax runs.
      uint32_t vw[VB][VW];
      uint8_t vbs[NV ? VB : 1];
      float vsc[SCALED ? VB : 1];
      auto load_values = [&](int k0) {
#pragma unroll
        for (int b = 0; b < VB; ++b) {
          const int kk = min(k0 + b, kn - 1);  // past kn: a valid row whose p is never used
          const int key = slot((t << 5) + kk);
          if constexpr (NV) {
            const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
            const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
            const uint8_t* vrow = static_cast<const uint8_t*>(kv.v) + size_t(key) * pr;
            const uint8_t* vc = vrow + size_t(kvh) * size_t(HD / 2) + ((lane * DPL) >> 1);
            if constexpr (DPL == 8) {
              vw[b][0] = __ldg(reinterpret_cast<const unsigned int*>(vc));
            } else if constexpr (DPL == 4) {
              vw[b][0] = __ldg(reinterpret_cast<const unsigned short*>(vc));
            } else {
              vw[b][0] = __ldg(vc);
            }
            vbs[b] = __ldg(vrow + code_bytes + size_t(kvh) * size_t(HD / 16) + ((lane * DPL) >> 4));
            vsc[b] = __ldg(kv.vscales(key) + size_t(key) * nkv + kvh);
          } else {
            const size_t row = (size_t(key) * nkv + kvh) * HD + lane * DPL;
            const void* src = FP8 ? static_cast<const void*>(static_cast<const uint8_t*>(kv.v) + row)
                                  : static_cast<const void*>(static_cast<const kv16*>(kv.v) + row);
            if constexpr (VBYTES == 16) {
              const uint4 x = __ldg(reinterpret_cast<const uint4*>(src));
              vw[b][0] = x.x, vw[b][1] = x.y, vw[b][2] = x.z, vw[b][3] = x.w;
            } else if constexpr (VBYTES == 8) {
              const uint2 x = __ldg(reinterpret_cast<const uint2*>(src));
              vw[b][0] = x.x, vw[b][1] = x.y;
            } else if constexpr (VBYTES == 4) {
              vw[b][0] = __ldg(reinterpret_cast<const unsigned int*>(src));
            } else if constexpr (VBYTES == 2) {
              vw[b][0] = __ldg(reinterpret_cast<const unsigned short*>(src));
            } else {
              vw[b][0] = __ldg(reinterpret_cast<const unsigned char*>(src));
            }
            if constexpr (FP8) vsc[b] = __ldg(kv.vscales(key) + size_t(key) * nkv + kvh);
          }
        }
      };
      float sc[QN], ksj = 1.f;
#pragma unroll
      for (int qi = 0; qi < QN; ++qi) sc[qi] = 0.f;
      const int jslot = j < hi ? slot(j) : j;
      if constexpr (NV) {
        if (j < hi) {
          const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
          const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
          const uint8_t* krow = static_cast<const uint8_t*>(kv.k) + size_t(jslot) * pr;
          const uint4* kr = reinterpret_cast<const uint4*>(krow + size_t(kvh) * size_t(HD / 2));
          ksj = __ldg(kv.kscales(jslot) + size_t(jslot) * nkv + kvh);
          uint4 kc[HD / 32];
#pragma unroll
          for (int u = 0; u < HD / 32; ++u) kc[u] = __ldg(kr + u);
          const size_t soff = size_t(kvh) * size_t(HD / 16);
          const uint4 ks_chunk = __ldg(reinterpret_cast<const uint4*>(krow + code_bytes + (soff & ~size_t(15))));
          const int sbase = int(soff & size_t(15));
          const uint32_t ksw[4] = {ks_chunk.x, ks_chunk.y, ks_chunk.z, ks_chunk.w};
#pragma unroll
          for (int c = 0; c < HD / 16; ++c) {
            const int idx = sbase + c;
            const uint8_t scb = uint8_t((ksw[idx >> 2] >> (8 * (idx & 3))) & 0xFFu);
            const float sv = e4m3_to_float(scb);
            const uint32_t w0 = (c & 1) ? kc[c >> 1].z : kc[c >> 1].x;
            const uint32_t w1 = (c & 1) ? kc[c >> 1].w : kc[c >> 1].y;
            float kf[16];
            e2m1x8_to_float(w0, kf);
            e2m1x8_to_float(w1, kf + 8);
#pragma unroll
            for (int e = 0; e < 16; ++e) kf[e] = __fmul_rn(kf[e], sv);
#pragma unroll
            for (int qi = 0; qi < QN; ++qi) {
              float s = sc[qi];
#pragma unroll
              for (int h4 = 0; h4 < 4; ++h4) {
                const float4 a = *reinterpret_cast<const float4*>(&Qs[qi][16 * c + 4 * h4]);
                s = __fmaf_rn(a.x, kf[4 * h4], s);
                s = __fmaf_rn(a.y, kf[4 * h4 + 1], s);
                s = __fmaf_rn(a.z, kf[4 * h4 + 2], s);
                s = __fmaf_rn(a.w, kf[4 * h4 + 3], s);
              }
              sc[qi] = s;
            }
          }
        }
      } else if constexpr (FP8) {
        if (j < hi) {  // the codes' dot product, times the key's scale below
          const uint4* kr =
              reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + (size_t(jslot) * nkv + kvh) * HD);
          ksj = __ldg(kv.kscales(jslot) + size_t(jslot) * nkv + kvh);
          uint4 kq[HD / 16];
#pragma unroll
          for (int c = 0; c < HD / 16; ++c) kq[c] = __ldg(kr + c);
#pragma unroll
          for (int c = 0; c < HD / 16; ++c) {
            float kf[16];
            e4m3x4_to_float(kq[c].x, kf);
            e4m3x4_to_float(kq[c].y, kf + 4);
            e4m3x4_to_float(kq[c].z, kf + 8);
            e4m3x4_to_float(kq[c].w, kf + 12);
#pragma unroll
            for (int qi = 0; qi < QN; ++qi) {
              float s = sc[qi];
#pragma unroll
              for (int h4 = 0; h4 < 4; ++h4) {
                const float4 a = *reinterpret_cast<const float4*>(&Qs[qi][16 * c + 4 * h4]);
                s = __fmaf_rn(a.x, kf[4 * h4], s);
                s = __fmaf_rn(a.y, kf[4 * h4 + 1], s);
                s = __fmaf_rn(a.z, kf[4 * h4 + 2], s);
                s = __fmaf_rn(a.w, kf[4 * h4 + 3], s);
              }
              sc[qi] = s;
            }
          }
        }
      } else {
        if (j < hi) {
          const uint4* kr =
              reinterpret_cast<const uint4*>(static_cast<const kv16*>(kv.k) + (size_t(jslot) * nkv + kvh) * HD);
          uint4 kq[CH];
#pragma unroll
          for (int c = 0; c < CH; ++c) kq[c] = __ldg(kr + c);
#pragma unroll
          for (int c = 0; c < CH; ++c) {
            const uint32_t w[4] = {kq[c].x, kq[c].y, kq[c].z, kq[c].w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
              kf[2 * e] = f.x;
              kf[2 * e + 1] = f.y;
            }
#pragma unroll
            for (int qi = 0; qi < QN; ++qi) {
              const float4 a = *reinterpret_cast<const float4*>(&Qs[qi][8 * c]);
              const float4 b = *reinterpret_cast<const float4*>(&Qs[qi][8 * c + 4]);
              float s = sc[qi];
              s = __fmaf_rn(a.x, kf[0], s);
              s = __fmaf_rn(a.y, kf[1], s);
              s = __fmaf_rn(a.z, kf[2], s);
              s = __fmaf_rn(a.w, kf[3], s);
              s = __fmaf_rn(b.x, kf[4], s);
              s = __fmaf_rn(b.y, kf[5], s);
              s = __fmaf_rn(b.z, kf[6], s);
              s = __fmaf_rn(b.w, kf[7], s);
              sc[qi] = s;
            }
          }
        }
      }
      load_values(0);
      float pj[QN];
#pragma unroll
      for (int qi = 0; qi < QN; ++qi) {
        const int i = qi / G;
        const bool ok = i < nrows && j >= ks[i] && j < ke[i];
        const float v = ok ? __fmul_rn(SCALED ? __fmul_rn(sc[qi], ksj) : sc[qi], scale) : -INFINITY;
        float mt = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float mn = fmaxf(m[qi], mt);
        const float corr = mn == m[qi] ? 1.f : __expf(m[qi] - mn);  // exactly 1 when nothing changed
        pj[qi] = ok ? __expf(v - mn) : 0.f;
        lp[qi] = __fmaf_rn(lp[qi], corr, pj[qi]);
#pragma unroll
        for (int e = 0; e < DPL; ++e) acc[qi][e] = __fmul_rn(acc[qi][e], corr);
        m[qi] = mn;
      }
      for (int k0 = 0; k0 < kn; k0 += VB) {
        if (k0 > 0) load_values(k0);
#pragma unroll
        for (int b = 0; b < VB; ++b) {
          if (k0 + b >= kn) break;  // uniform across the warp
          float vf[DPL];
          if constexpr (NV) {
            const float sv = e4m3_to_float(vbs[b]);
            if constexpr (DPL == 8) {
              e2m1x8_to_float(vw[b][0], vf);
#pragma unroll
              for (int e = 0; e < 8; ++e) vf[e] = __fmul_rn(vf[e], sv);
            } else if constexpr (DPL == 4) {
#pragma unroll
              for (int e = 0; e < 4; ++e)
                vf[e] = __fmul_rn(e2m1_to_float(uint8_t((vw[b][0] >> (4 * e)) & 0xFu)), sv);
            } else if constexpr (DPL == 2) {
              vf[0] = __fmul_rn(e2m1_to_float(uint8_t(vw[b][0] & 0xFu)), sv);
              vf[1] = __fmul_rn(e2m1_to_float(uint8_t((vw[b][0] >> 4) & 0xFu)), sv);
            } else {
              const uint8_t nib = uint8_t((vw[b][0] >> ((lane & 1) * 4)) & 0xFu);
              vf[0] = __fmul_rn(e2m1_to_float(nib), sv);
            }
          } else if constexpr (FP8 && VBYTES >= 4) {
#pragma unroll
            for (int w = 0; w < VW; ++w) e4m3x4_to_float(vw[b][w], vf + 4 * w);
          } else if constexpr (FP8) {
#pragma unroll
            for (int e = 0; e < DPL; ++e) vf[e] = e4m3_to_float(uint8_t(vw[b][0] >> (8 * e)));
          } else if constexpr (VBYTES >= 4) {
#pragma unroll
            for (int w = 0; w < VW; ++w) {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&vw[b][w]));
              vf[2 * w] = f.x;
              vf[2 * w + 1] = f.y;
            }
          } else {
            vf[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(vw[b][0])));  // one binary16
          }
#pragma unroll
          for (int qi = 0; qi < QN; ++qi) {
            const float p = __shfl_sync(0xffffffffu, pj[qi], k0 + b);
            const float pv = SCALED ? __fmul_rn(p, vsc[b]) : p;  // the value's scale folded into p
#pragma unroll
            for (int e = 0; e < DPL; ++e) acc[qi][e] = __fmaf_rn(pv, vf[e], acc[qi][e]);
          }
        }
      }
    }
  }
  if constexpr (RT == 1) {
    if (sw.state && orig_ke > sw.k_hi) {
#pragma unroll
      for (int qi = 0; qi < QN; ++qi) {
        float* wp = sw.state + (size_t(r0) * nh + kvh * G + qi) * kSplitStateFloats(HD) + warp * (HD + 40);
        if (lane == 0) wp[0] = m[qi];
        wp[1 + lane] = lp[qi];
#pragma unroll
        for (int e = 0; e < DPL; ++e) wp[33 + lane * DPL + e] = acc[qi][e];
      }
      return;
    }
  }
  // per-lane partial sums of p -> the warp's (fixed tree), then the four warps in order
#pragma unroll
  for (int qi = 0; qi < QN; ++qi) {
    float l = lp[qi];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) {
      s_m[warp][qi] = m[qi];
      s_l[warp][qi] = l;
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][qi][lane * DPL + e] = acc[qi][e];
  }
  __syncthreads();
  // The four warps' factors once a query (each value's loop below took them again: 2 us at short contexts), then
  // every value with the same products in the same order.
  __shared__ float s_f[4][QN], s_M[QN], s_L[QN];
  if (threadIdx.x < QN) {
    const int qi = threadIdx.x;
    float M = -INFINITY;
    for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][qi]);
    float L = 0.f;
    for (int w = 0; w < 4; ++w) {
      float f = 0.f;
      if (M != -INFINITY) {
        f = __expf(s_m[w][qi] - M);
        L += s_l[w][qi] * f;
      }
      s_f[w][qi] = f;
    }
    s_M[qi] = M;
    s_L[qi] = L;
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < QN * HD; idx += blockDim.x) {
    const int qi = idx / HD, d = idx - qi * HD, i = qi / G, g = qi - i * G;
    if (!own[i]) continue;
    const float M = s_M[qi];
    float A = 0.f;
    if (M != -INFINITY)
      for (int w = 0; w < 4; ++w) {
        const float f = s_f[w][qi];
        A += s_acc[w][qi][d] * f;
      }
    float* pr = part + ((size_t(r0 + i) * nh + kvh * G + g) * slots + split) * (HD + 2);
    if (d == 0) {
      pr[0] = M;
      pr[1] = s_L[qi];
    }
    pr[2 + d] = A;
  }
}
template <int HD, int G, int RT, kv_storage::KvFormat F>
__global__ void __launch_bounds__(128) k_attention_gqa(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows,
                                                       int causal, int extra, float scale, const DevParams* P,
                                                       float* __restrict__ part, int pos_add, int below,
                                                       int slots, const TreeRows* __restrict__ tree,
                                                       SplitWindow sw = {}) {
  pdl_trigger();
  attention_gqa_block<HD, G, RT, F>(q, kv, nh, nkv, rows, causal, extra, scale, P, part, pos_add, below, slots, tree,
                                    sw, int(blockIdx.x) * RT);
}
template <int HD, int G, int RT, kv_storage::KvFormat F>
__global__ void __launch_bounds__(128) k_attention_gqa_seqs(const __grid_constant__ AttnSeqs t,
                                                            const float* __restrict__ q, int nh, int nkv, float scale,
                                                            float* __restrict__ part, int below, int slots) {
  pdl_trigger();
  int r0;
  const int i = t.of_block(RT, blockIdx.x, &r0);
  attention_gqa_block<HD, G, RT, F>(q, t.kv(i), nh, nkv, t.e[i].first + t.e[i].rows, 1, 0, scale, t.e[i].P, part,
                                    t.shift(i), below, slots, nullptr, SplitWindow{}, r0);
}

// grid (nh, rows); block HD.
// The slots [0, used) a row's kernel filled: from >= 0: attention_rows_mma for rows of `from` keys or more, up to every
// slot, as their keys fill them; the others the float32 grouped kernel's, as their keys fill up to kAttnCoresSplits
// (short_per_head: the per-head kernel's, every one of its grid's); from < 0: the per-head kernel, every one of its
// grid's.  The slots past are not read (they may hold an earlier round's).
// attention_combine_block: the block of row r (head blockIdx.x), for k_attention_combine (r its blockIdx.y) and for
// k_attention_combine_seqs.
template <bool TREE, bool SINKS>
__device__ __forceinline__ void attention_combine_block(const float* part, int nh, int hd, int splits,
                                                        const float* gate, int ld_gate, Out out, int ld_out,
                                                        const DevParams* P, int causal, int extra, int pos_add,
                                                        int from, const TreeRows* tree, const float* sinks,
                                                        int short_per_head, int window, int r) {
  constexpr int kFastSplits = 128;
  __shared__ float s_m[kFastSplits], s_l[kFastSplits], s_f[kFastSplits];
  __shared__ float s_M, s_L;
  const int h = blockIdx.x, d = threadIdx.x;
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  const float g = gate ? gate[size_t(r) * ld_gate + h * hd + d] : 0.f;  // loads with the partials
  const float sink = SINKS ? sinks[h] : -INFINITY;  // the head's sink: in the denominator, nowhere else
  const int cores = min(splits, kAttnCoresSplits);
  int used = cores;
  if (from >= 0) {
    const int p = P->position + pos_add + (TREE ? tree_depth(tree, r) : r);
    const int all = causal ? p + 1 : P->position + pos_add + extra;
    const int first = window > 0 ? max(0, p - window + 1) : 0;
    const int end = window > 0 ? min(all, p + window) : all;
    const int len = max(0, end - first);
    used = len >= from ? attn_split_used(len, splits) : short_per_head ? cores : attn_split_used(len, cores);
  }
  pdl_wait();
  float L = 0.f, A = 0.f;
  if (used > 16 && used <= kFastSplits && blockDim.x >= 32) {
    // Load every split's (m, l) in parallel across the block, then compute M and exp factors once in warp 0.
    for (int s = d; s < used; s += blockDim.x) {
      s_m[s] = pr[s * (hd + 2)];
      s_l[s] = pr[s * (hd + 2) + 1];
    }
    __syncthreads();
    if (d < 32) {
      float M = -INFINITY;
      for (int s = d; s < used; s += 32) M = fmaxf(M, s_m[s]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      if constexpr (SINKS) M = fmaxf(M, sink);
      if (d == 0) s_M = M;
      if (M != -INFINITY) {
        for (int s = d; s < used; s += 32) s_f[s] = s_m[s] == -INFINITY ? 0.f : __expf(s_m[s] - M);
        __syncwarp();
        if (d == 0) {
          float ls = 0.f;
          if constexpr (SINKS) ls = sink == -INFINITY ? 0.f : __expf(sink - M);
          for (int s = 0; s < used; ++s)
            if (s_m[s] != -INFINITY) ls += s_l[s] * s_f[s];
          s_L = ls;
        }
      }
    }
    __syncthreads();
    const float M = s_M;
    if (M != -INFINITY) {
      L = s_L;
#pragma unroll 4
      for (int s = 0; s < used; ++s) {
        if (s_m[s] != -INFINITY) A += pr[s * (hd + 2) + 2 + d] * s_f[s];
      }
    }
  } else {
    float M = SINKS ? sink : -INFINITY;
    for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
    if constexpr (SINKS)
      if (sink != -INFINITY) L = __expf(sink - M);
    if (M != -INFINITY)
      for (int s = 0; s < used; ++s) {
        if (pr[s * (hd + 2)] == -INFINITY) continue;  // an empty split adds zeros: not read
        const float f = __expf(pr[s * (hd + 2)] - M);
        L += pr[s * (hd + 2) + 1] * f;
        A += pr[s * (hd + 2) + 2 + d] * f;
      }
  }
  float o = L > 0.f ? A / L : 0.f;
  if (gate) o *= sigm(g);
  if (out.q8) put_q8<false, true>(out, r, (h * hd + d) >> 5, o);
  else put<true>(out, size_t(r) * ld_out + h * hd + d, size_t(r) * nh * hd + h * hd + d, o);
}
template <bool TREE, bool SINKS>
__global__ void k_attention_combine(const float* part, int nh, int hd, int splits, const float* gate, int ld_gate,
                                    Out out, int ld_out, const DevParams* P, int causal, int extra, int pos_add,
                                    int from, const TreeRows* tree, const float* sinks, int short_per_head,
                                    int window) {
  pdl_trigger();
  attention_combine_block<TREE, SINKS>(part, nh, hd, splits, gate, ld_gate, out, ld_out, P, causal, extra, pos_add,
                                       from, tree, sinks, short_per_head, window, blockIdx.y);
}
template <bool SINKS>
__global__ void k_attention_combine_seqs(const __grid_constant__ AttnSeqs t, const float* part, int nh, int hd,
                                         int splits, const float* gate, int ld_gate, Out out, int ld_out, int from,
                                         const float* sinks, int short_per_head, int window) {
  pdl_trigger();
  int r;
  const int i = t.of_block(1, blockIdx.y, &r);
  attention_combine_block<false, SINKS>(part, nh, hd, splits, gate, ld_gate, out, ld_out, t.e[i].P, 1, 0, t.shift(i),
                                        from, nullptr, sinks, short_per_head, window, r);
}

// The table of a launch of several sequences: the sequences that have rows, in their order (one of none has no part
// in the launch); *rows: where the last one's end.  false: sequences or caches the table does not hold (AttnSeqs).
bool attn_seqs_table(const AttnSeq* seqs, int n, AttnSeqs* table, int* rows) {
  if (n > kRoundSeqs) return false;
  AttnSeqs t{};
  int count = 0, end = 0;
  for (int i = 0; i < n; ++i) {
    const AttnSeq& s = seqs[i];
    if (s.rows <= 0) continue;
    const KvRef& kv = s.kv;
    if (s.rows > FLYX_MAX_ROWS || s.first < end || s.first > UINT8_MAX) return false;
    if (kv.kq || kv.host_writes || kv.page_ctx || kv.host_from != INT32_MAX || kv.scale_split != INT32_MAX)
      return false;
    if (!count) t.sink = kv.sink, t.ring_pad = kv.ring_pad, t.fmt = kv.format(), t.saturate = kv.saturate;
    if (kv.sink != t.sink || kv.ring_pad != t.ring_pad || kv.format() != t.fmt || kv.saturate != t.saturate)
      return false;
    end = s.first + s.rows;
    t.e[count++] = AttnSeqs::Seq{kv.k, kv.v, kv.ks, kv.vs, s.P, kv.ring, uint8_t(s.first), uint8_t(s.rows)};
  }
  *table = t;
  *rows = end;
  return true;
}

}  // namespace

bool attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, KvRef kv, cudaStream_t st,
               int pos_add, const TreeRows* tree, int strata_base, MRoPE mrope, const float* bias, float* rope_cs,
               float v_eps, const double* rope, const Launch* L) {
  if (rows <= 0 || nh + nkv <= 0) return false;
  // Heads per block: enough blocks to fill the GPU (about 512), else fewer rotations.  Every
  // grouping gives the same bits.  A 5760-token prefill: one head per block 11.5 ms of
  // attn_prep, all 20 of a row 2.9 ms (bench/trace).
  const int H = nh + nkv, hpb = std::clamp(H * rows / 512, 1, H);
  dim3 grid((H + hpb - 1) / hpb, rows);
  const bool nope = rot_dim <= 0;
  const size_t shared = ((nope ? 0 : (hd + rot_dim)) + (kv.kq ? 2 * hd : 0)) * sizeof(float);
  const bool use_mrope = mrope.active();
  const double* rtab = nope ? nullptr : (rope ? rope : rope_table(theta, rot_dim, mrope.yarn));
  const bool dep = L && pdl_on(*L);
  // A pass's heads of 64 with no norm (of q, k or v), rotated whole into a binary16 cache from a registered table
  // (gpt-oss's): a warp a head.  Not a tree's round (tree, a device pointer, holds its rows' depths: k_attn_prep's).
  if (rows > FLYX_MAX_ROWS && hd == 64 && rot_dim == hd && !q_norm && !k_norm && !(v_eps > 0.f) && !kv.scaled() &&
      !kv.kq && !tree && rtab && !use_mrope && nh + nkv <= kPrepPassWarps * kPrepPassHeads) {
    launch_dependent_if(dep, k_attn_prep_pass<64>, dim3(rows), dim3(32 * kPrepPassWarps), 0, -1, st, qkv, ld, q_off,
                        k_off, v_off, nh, nkv, P, pos_sel, int(skip_if_noop), q_out, kv, pos_add, rtab,
                        mrope.yarn.mscale(), bias, rope_cs);
    return rope_cs != nullptr;
  }
  auto run = [&](auto compact_tag, auto nope_tag) {
    launch_dependent_if(dep, k_attn_prep<decltype(compact_tag)::value, decltype(nope_tag)::value>, grid, dim3(hd),
                        shared, -1, st, qkv, ld, q_off, k_off, v_off, q_norm, k_norm, norm_offset, eps, theta, rot_dim,
                        nh, nkv, hd, P, pos_sel, int(skip_if_noop), q_out, kv, pos_add, hpb, tree, rtab, strata_base,
                        mrope, bias, v_eps);
  };
  if (kv.compact(hd)) {
    if (nope) run(std::true_type{}, std::true_type{});
    else run(std::true_type{}, std::false_type{});
  } else {
    if (nope) run(std::false_type{}, std::true_type{});
    else run(std::false_type{}, std::false_type{});
  }
  return false;
}

void attn_prep_seqs(const AttnSeq* seqs, int n, const float* qkv, int ld, int q_off, int k_off, int v_off,
                    const float* q_norm, const float* k_norm, float norm_offset, float eps, double theta, int rot_dim,
                    int nh, int nkv, int hd, float* q_out, cudaStream_t st, MRoPE mrope, const float* bias,
                    float v_eps, const double* rope, int pos_sel, bool skip_if_noop, int pos_add) {
  AttnSeqs t{};
  int rows = 0;
  if (!attn_seqs_table(seqs, n, &t, &rows))
    throw std::invalid_argument("attn_prep_seqs: sequences or caches the launch's table does not hold (AttnSeqs)");
  if (mrope.pos_3d) throw std::invalid_argument("attn_prep_seqs: rows with M-RoPE positions of their own");
  t.pos_add = pos_add;
  const int total = t.blocks(1);
  if (!total) return;
  // Heads per block as attn_prep's for the launch's rows (every grouping gives the same bits); the kernel's instance,
  // its shared memory and the factors' table as attn_prep's for a cache with no low-bit copy.
  const int H = nh + nkv, hpb = std::clamp(H * total / 512, 1, H);
  const bool nope = rot_dim <= 0;
  const size_t shared = (nope ? 0 : hd + rot_dim) * sizeof(float);
  const double* rtab = nope ? nullptr : (rope ? rope : rope_table(theta, rot_dim, mrope.yarn));
  auto run = [&](auto nope_tag) {
    k_attn_prep_seqs<decltype(nope_tag)::value><<<dim3((H + hpb - 1) / hpb, total), hd, shared, st>>>(
        t, qkv, ld, q_off, k_off, v_off, q_norm, k_norm, norm_offset, eps, theta, rot_dim, nh, nkv, hd, pos_sel,
        skip_if_noop, q_out, hpb, rtab, mrope, bias, v_eps);
  };
  if (nope) run(std::true_type{});
  else run(std::false_type{});
}

namespace {

__global__ void k_kv_window(KvRef src, KvRef dst, int nkv, size_t row16, int window, const DevParams* P,
                            DevParams* P_out, int pos_add) {
  pdl_trigger();
  // positions [0, head) and [from, q]: the first sink apart when the window starts past them
  const int q = P->position + pos_add, first = max(0, q - window + 1);
  const int head = first > src.sink ? src.sink : 0, from = first > src.sink ? first : 0;
  const int n = max(0, head + q - from + 1);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    DevParams p = *P;
    p.position = n - 1 - pos_add;  // the attention's row then sees keys [0, n)
    *P_out = p;
  }
  auto cell = [&](int r) { return src.slot_of(r < head ? r : from + (r - head)); };
  const size_t stride = size_t(gridDim.x) * blockDim.x, at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = at; i < size_t(n) * row16; i += stride) {
    const size_t from = size_t(cell(int(i / row16))) * row16 + i % row16;
    static_cast<uint4*>(dst.k)[i] = static_cast<const uint4*>(src.k)[from];
    static_cast<uint4*>(dst.v)[i] = static_cast<const uint4*>(src.v)[from];
  }
  if (src.ks)
    for (size_t i = at; i < size_t(n) * nkv; i += stride) {
      const size_t from = size_t(cell(int(i / nkv))) * nkv + i % nkv;
      dst.ks[i] = src.ks[from];
      dst.vs[i] = src.vs[from];
    }
}

}  // namespace

namespace {
__global__ void k_params_at(const DevParams* P, DevParams* P_out, int pos_add, int pos_sel, bool skip_if_noop) {
  pdl_trigger();
  DevParams p = *P;
  p.position = skip_if_noop && P->noop ? INT_MIN / 2 : (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  *P_out = p;
}
}  // namespace

void params_at(const DevParams* P, DevParams* P_out, int pos_add, cudaStream_t st, int pos_sel, bool skip_if_noop) {
  k_params_at<<<1, 1, 0, st>>>(P, P_out, pos_add, pos_sel, skip_if_noop);
}

void kv_window(const KvRef& src, const KvRef& dst, int nkv, int hd, int window, const DevParams* P, DevParams* P_out,
               int pos_add, cudaStream_t st) {
  const size_t row16 = size_t(kv_storage::row_bytes(nkv, hd, src.format())) / 16;
  k_kv_window<<<128, 256, 0, st>>>(src, dst, nkv, row16, window, P, P_out, pos_add);
}

void attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, kv16* Kc, kv16* Vc,
               cudaStream_t st, int pos_add, const Launch* L) {
  KvRef kv{Kc, Vc, nullptr, nullptr};
  kv.saturate = true;  // a block drafter's cache
  attn_prep(qkv, ld, q_off, k_off, v_off, q_norm, k_norm, norm_offset, eps, theta, rot_dim, nh, nkv, hd, rows, P,
            pos_sel, skip_if_noop, q_out, kv, st, pos_add, nullptr, 0, MRoPE{}, nullptr, nullptr, 0.f, nullptr, L);
}

// ---- the rotary factors (rope_table) ---------------------------------------------------------------------
// A (theta, rot_dim, yarn) tuple's factors in a slot of a table in device memory, made by the kernels' own rope_inv: a
// float64 pow takes about 3 us of a launch on this GPU (k_attn_prep at one row 5.5 -> 2.5 us a layer).
constexpr int kRopeSlots = 32, kRopePairs = 128;  // 32 KB; a model registers one or two pairs, the tests more
__device__ double g_rope[kRopeSlots][kRopePairs];
namespace {
struct RopeSlot {
  int dev = 0;
  double theta = 0;
  int rot = 0;
  RopeYaRN yarn{};
  const double* ptr = nullptr;
};
std::mutex g_rope_mu;
RopeSlot g_rope_slots[kRopeSlots];
std::atomic<int> g_rope_used{0};
__global__ void k_rope_fill(double* out, double theta, int rot_dim, RopeYaRN yarn) {
  for (int i = threadIdx.x; i < rot_dim / 2; i += blockDim.x) out[i] = rope_inv(i, rot_dim, theta, yarn);
}
}  // namespace

void rope_register(double theta, int rot_dim, RopeYaRN yarn) {
  if (rot_dim <= 0 || rot_dim % 2 || rot_dim / 2 > kRopePairs) return;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  std::lock_guard<std::mutex> lock(g_rope_mu);
  const int used = g_rope_used.load(std::memory_order_relaxed);
  for (int i = 0; i < used; ++i)
    if (g_rope_slots[i].dev == dev && g_rope_slots[i].theta == theta && g_rope_slots[i].rot == rot_dim &&
        g_rope_slots[i].yarn == yarn)
      return;
  if (used == kRopeSlots) return;  // the kernels take the pow themselves
  double* base = nullptr;
  if (cudaGetSymbolAddress(reinterpret_cast<void**>(&base), g_rope) != cudaSuccess) return;
  double* slot_ptr = base + size_t(used) * kRopePairs;
  k_rope_fill<<<1, kRopePairs>>>(slot_ptr, theta, rot_dim, yarn);
  if (cudaDeviceSynchronize() != cudaSuccess) return;
  g_rope_slots[used] = {dev, theta, rot_dim, yarn, slot_ptr};
  g_rope_used.store(used + 1, std::memory_order_release);
}

const double* rope_table(double theta, int rot_dim, RopeYaRN yarn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
  const int used = g_rope_used.load(std::memory_order_acquire);
  for (int i = 0; i < used; ++i)
    if (g_rope_slots[i].dev == dev && g_rope_slots[i].theta == theta && g_rope_slots[i].rot == rot_dim &&
        g_rope_slots[i].yarn == yarn)
      return g_rope_slots[i].ptr;
  return nullptr;
}

size_t attention_partial_floats(int rows, int nh, int hd, int splits) {
  return size_t(rows) * nh * splits * (hd + 2);
}

// Every attention kernel (split, grouped, flash; binary16 or FP8 caches) has an instance for each of these: a block
// with another head dim is refused at load (regions/plan.cpp), never run on the wrong strides.
bool attention_head_dim(int hd) { return hd == 32 || hd == 64 || hd == 128 || hd == 256; }
// An attention block's may be 512 too (binary16 caches): the per-head kernel, attention_rows_mma and
// k_flash_prefill512 have its instances, no grouped kernel.
bool attention_block_head_dim(int hd) { return attention_head_dim(hd) || hd == 512; }

void attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
               int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
               float* partial, int splits, const Launch& L, int pos_add, int window, bool q8, float* also) {
  attention(q, KvRef{const_cast<kv16*>(Kc), const_cast<kv16*>(Vc), nullptr, nullptr}, nh, nkv, hd, rows, causal, extra,
            scale, P, gate, ld_gate, out, ld_out, partial, splits, L, pos_add, window, nullptr, nullptr, FlashForms{},
            q8, also);
}

// The rows attention() gives the tensor-core prefill kernels: more causal rows than a round has,
// unless the options ask for the float32 kernel, of a shape attention_flash takes (it declines the others): a sliding
// window's on a binary16 cache with no first positions kept for good, at every head dim; at head dim 512
// (k_flash_prefill512) binary16 caches only.
bool attention_flash_takes(const KvRef& kv, int hd, int rows, int window, const Launch& L) {
  if (rows <= FLYX_MAX_ROWS || L.round_rows || opts(L).attention == kAttnSplit) return false;
  if (hd != 512 && !attention_head_dim(hd)) return false;
  if (hd == 512 && kv.scaled()) return false;
  return window == 0 || (kv.sink == 0 && !kv.scaled());
}

bool attention_takes_forms(const KvRef& kv, int hd, int rows, int window, const Launch& L) {
  return attention_flash_takes(kv, hd, rows, window, L) && hd == 64 && !kv.scaled();
}

void attention(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
               const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial, int splits,
               const Launch& L, int pos_add, int window, const TreeRows* tree, const float* sinks,
               FlashForms forms, bool q8, float* also) {
  // Prefill (more causal rows than a round has): tensor cores, unless the options ask for the float32 kernel, a
  // sliding window's too (gpt-oss's even layers at 145 rows, RTX PRO 6000: 10 us a layer, against 58 on the float32
  // kernel).
  FlashWindow one;
  one.sinks = sinks;
  one.sliding = window;
  one.ring = window > 0 ? kv.ring : 0;
  if (!q8 && !also && causal && attention_flash_takes(kv, hd, rows, window, L) &&
      attention_flash(q, kv, nh, nkv, hd, rows, scale, P, gate, ld_gate, out, ld_out, L, pos_add, one, forms))
    return;
  if (forms.cs || forms.q8) throw std::logic_error("attention: FlashForms on the tensor-core prefill kernel alone");
  if (causal && rows > FLYX_MAX_ROWS && !L.round_rows && !attention_head_dim(hd)) {
    // A prefill pass at head dim 512 that the tensor-core kernel does not take (option attention=split; a sliding
    // window over a cache with first positions kept for good (KvRef::sink), whose slots k_flash_prefill512 does not
    // map; FP8 caches are refused there at load): attention_split 16 rows at a
    // time, as many as the prefill partials hold where that kernel is on (alloc_rows), each row the bits it has alone
    // at the pass's splits, into float32 rows (the caller's: attention_flash_takes tells it where).  A wide round's
    // rows take attention_split together below, as at every head dim.
    if (!out || tree)
      throw std::logic_error("flyx-cuda: a prefill pass of head dim " + std::to_string(hd) +
                             " writes float32 rows (no staged output or tree)");
    for (int r0 = 0; r0 < rows; r0 += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, rows - r0);
      attention_split(q + size_t(r0) * nh * hd, kv, nh, nkv, hd, k, causal, extra, scale, P,
                      gate ? gate + size_t(r0) * ld_gate : nullptr, ld_gate, out + size_t(r0) * ld_out, ld_out,
                      partial, splits, L, pos_add + r0, window, nullptr, SplitWindow{}, sinks);
    }
    return;
  }
  attention_split(q, kv, nh, nkv, hd, rows, causal, extra, scale, P, gate, ld_gate, out, ld_out, partial, splits, L,
                  pos_add, window, tree, SplitWindow{}, sinks, q8, also);
}

template <int HD, int G, kv_storage::KvFormat F>
void launch_gqa(const float* q, KvRef kv, int nh, int nkv, int rows, bool causal, int extra, float scale,
                const DevParams* P, float* partial, int splits, cudaStream_t st, int pos_add, int below,
                const TreeRows* tree, const SplitWindow& sw) {
  // Two rows a block where their queries fit the 48 KB of static shared memory (Qs and the four warps' s_acc: five
  // floats a query and dim); else one (the 27B's 6 query heads of 256 dims a KV head), and one for a tree (rows of
  // other branches read other keys of the round) or a split window.  A row's result does not depend on RT.
  constexpr bool kTwoRows = size_t(5) * 2 * G * HD * sizeof(float) <= 48 * 1024;
  if (tree || sw.state || rows == 1 || !kTwoRows) {
    k_attention_gqa<HD, G, 1, F><<<dim3(rows, nkv, std::min(splits, kAttnCoresSplits)), 128, 0, st>>>(
        q, kv, nh, nkv, rows, causal, extra, scale, P, partial, pos_add, below, splits, tree, sw);
  } else if constexpr (kTwoRows) {
    k_attention_gqa<HD, G, 2, F><<<dim3(ceil_div(rows, 2), nkv, std::min(splits, kAttnCoresSplits)), 128, 0, st>>>(
        q, kv, nh, nkv, rows, causal, extra, scale, P, partial, pos_add, below, splits, nullptr);
  }
}

// launch_gqa for the sequences' rows: two rows a block where launch_gqa has two for the sequence of the most rows,
// each sequence's blocks from its own first row (a row's result does not depend on RT).
template <int HD, int G, kv_storage::KvFormat F>
void launch_gqa_seqs(const AttnSeqs& t, const float* q, int nh, int nkv, float scale, float* partial, int splits,
                     cudaStream_t st, int below) {
  constexpr bool kTwoRows = size_t(5) * 2 * G * HD * sizeof(float) <= 48 * 1024;
  if (t.most() == 1 || !kTwoRows) {
    k_attention_gqa_seqs<HD, G, 1, F><<<dim3(t.blocks(1), nkv, std::min(splits, kAttnCoresSplits)), 128, 0, st>>>(
        t, q, nh, nkv, scale, partial, below, splits);
  } else if constexpr (kTwoRows) {
    k_attention_gqa_seqs<HD, G, 2, F><<<dim3(t.blocks(2), nkv, std::min(splits, kAttnCoresSplits)), 128, 0, st>>>(
        t, q, nh, nkv, scale, partial, below, splits);
  }
}

namespace {
// The query heads a KV head has that the grouped kernel is compiled for: 1, 2 and 4 at every head dim; 6 (Qwen3.5's
// 27B: 24 over 4), 8 (Qwen3's 32B: 64 over 8; gpt-oss: 64 over 8 of 64 dims) and 16 (Muse Glimmer 1.5 30B: 32 over 2
// of 128 dims) at the head dims of real models.
bool gqa_compiled(int hd, int g) {
  if (g == 1 || g == 2 || g == 4) return attention_head_dim(hd);
  return (g == 6 && (hd == 128 || hd == 256)) || (g == 8 && (hd == 64 || hd == 128 || hd == 256)) ||
         (g == 16 && hd == 128);
}
// Head dim 512, which no float32 grouped kernel takes: a round's rows of fewer keys than this go to the per-head
// kernel, which reads a row's keys once a query head, the others to the tensor-core one, which reads them once a KV
// head after a fixed cost of its own.  RTX PRO 6000 (cuda_bench attn, the cache from DRAM, one row): at 64 keys
// per-head 10-20 us a layer, tensor cores 25-34; they cross near 16384 / nh keys (E2B's 8 heads over one KV head 2.3K,
// 26B-A4B's 16 over 2 1.1K, 12B's 16 over 4 0.8K, 31B's 32 over 4 0.55K).  The layer's: one for every round.
int per_head_keys_512(int nh) { return std::max(1, 16384 / std::max(nh, 1)); }
// Sliding-window layers (hd <= 256): for G <= 8 shapes (where attention_rows_mma_from > 0), below 512 active keys
// per-head k_attention beats k_attention_rows_mma (narrow windows such as window = 128 stay on k_attention; long
// windows switch to k_attention_rows_mma at 512).  G > 8 shapes (e.g. G = 16, hd = 128) have base_from == 0 and run
// k_attention_rows_mma directly at every active key count without launching k_attention.
constexpr int kSwaRowsMmaFrom = 512;
}  // namespace

int attention_rows_mma_from(const KernelOptions& opt, int nh, int nkv, int hd) {
  if (nkv > 0 && nh % nkv == 0 && nh / nkv <= 8 && gqa_compiled(hd, nh / nkv)) return opt.rows_mma_from;
  return hd > 256 ? std::min(opt.rows_mma_from, per_head_keys_512(nh)) : 0;
}

int round_splits(const KernelOptions& o, int nh, int nkv, int hd) {
  if (const int named = round_splits_rule(own_table(o), nh, nkv, hd)) return named;
  return hd <= 256 || nkv < 1 ? kRoundSplits : std::max(1, std::min(kRoundSplitsWide, device_sm_count() / nkv));
}

bool kv_fp8_supported(const KernelOptions& opt, int nh, int nkv, int hd) {
  if (opt.attention == kAttnPerHead || nkv <= 0 || nh % nkv != 0) return false;
  return gqa_compiled(hd, nh / nkv);
}

bool kv_nvfp4_supported(const KernelOptions& opt, int nh, int nkv, int hd) {
  if (opt.attention == kAttnPerHead || nkv <= 0 || nh % nkv != 0) return false;
  return gqa_compiled(hd, nh / nkv);
}

namespace {
// The (head dim, G) pairs the grouped kernel is compiled for, as gqa_compiled names them.
#define FLYX_GQA_SHAPES(X)                                     \
  X(32, 1) X(32, 2) X(32, 4)                                   \
  X(64, 1) X(64, 2) X(64, 4) X(64, 8)                          \
  X(128, 1) X(128, 2) X(128, 4) X(128, 6) X(128, 8) X(128, 16) \
  X(256, 1) X(256, 2) X(256, 4) X(256, 6) X(256, 8)
// The KV-head-grouped kernel for the G = nh / nkv and head dims gqa_compiled names.
bool attention_gqa(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
                   const DevParams* P, float* partial, int splits, cudaStream_t st, int pos_add,
                   const KernelOptions& opt, int below, const TreeRows* tree, const SplitWindow& sw) {
  const bool ok = kv.nvfp4() ? kv_nvfp4_supported(opt, nh, nkv, hd) : kv_fp8_supported(opt, nh, nkv, hd);
  if (!ok) return false;
  const int g = nh / nkv;
#define FLYX_GQA(HD_, G_)                                                                                     \
  if (hd == HD_ && g == G_) {                                                                                 \
    if (kv.nvfp4())                                                                                           \
      launch_gqa<HD_, G_, kv_storage::KvFormat::nvfp4>(q, kv, nh, nkv, rows, causal, extra, scale, P,         \
                                                       partial, splits, st, pos_add, below, tree, sw);        \
    else if (kv.fp8())                                                                                        \
      launch_gqa<HD_, G_, kv_storage::KvFormat::fp8>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial,  \
                                                     splits, st, pos_add, below, tree, sw);                   \
    else                                                                                                      \
      launch_gqa<HD_, G_, kv_storage::KvFormat::binary16>(q, kv, nh, nkv, rows, causal, extra, scale, P,      \
                                                          partial, splits, st, pos_add, below, tree, sw);     \
    return true;                                                                                              \
  }
  FLYX_GQA_SHAPES(FLYX_GQA)
#undef FLYX_GQA
  return false;
}

// attention_gqa for the sequences' rows, their caches of the first one's format.
bool attention_gqa_seqs(const AttnSeqs& t, const float* q, int nh, int nkv, int hd, float scale, float* partial,
                        int splits, cudaStream_t st, const KernelOptions& opt, int below) {
  const KvRef kv = t.kv(0);
  const bool ok = kv.nvfp4() ? kv_nvfp4_supported(opt, nh, nkv, hd) : kv_fp8_supported(opt, nh, nkv, hd);
  if (!ok) return false;
  const int g = nh / nkv;
#define FLYX_GQA_SEQS(HD_, G_)                                                                                \
  if (hd == HD_ && g == G_) {                                                                                 \
    if (kv.nvfp4())                                                                                           \
      launch_gqa_seqs<HD_, G_, kv_storage::KvFormat::nvfp4>(t, q, nh, nkv, scale, partial, splits, st, below); \
    else if (kv.fp8())                                                                                        \
      launch_gqa_seqs<HD_, G_, kv_storage::KvFormat::fp8>(t, q, nh, nkv, scale, partial, splits, st, below);  \
    else                                                                                                      \
      launch_gqa_seqs<HD_, G_, kv_storage::KvFormat::binary16>(t, q, nh, nkv, scale, partial, splits, st,     \
                                                               below);                                        \
    return true;                                                                                              \
  }
  FLYX_GQA_SHAPES(FLYX_GQA_SEQS)
#undef FLYX_GQA_SEQS
  return false;
}
#undef FLYX_GQA_SHAPES

// The active keys from which attention_split gives a cache's rows to the tensor-core rows kernel (INT_MAX: none of
// them): where the options have it on and it takes the shape and the cache; sliding-window layers at head dim <= 256
// switch at min(attention_rows_mma_from(...), 512) active keys per row, so G <= 8 narrow windows and short prompts
// stay on per-head k_attention while long windows and G > 8 shapes (base_from == 0) run k_attention_rows_mma without
// launching k_attention, and only where a row of the window can reach that many.
int split_rows_from(const KvRef& kv, int nh, int nkv, int hd, bool causal, int window, const KernelOptions& opt) {
  if (!opt.rows_mma || opt.attention == kAttnPerHead) return INT_MAX;
  const int base_from = attention_rows_mma_from(opt, nh, nkv, hd);
  const int want = (window > 0 && hd <= 256) ? (kv.scaled() ? 0 : std::min(base_from, kSwaRowsMmaFrom)) : base_from;
  const bool swa_unreachable = window > 0 && (causal ? window : 2 * window - 1) < want;
  return !swa_unreachable && attention_rows_mma_takes(kv, nh, nkv, hd, window) ? want : INT_MAX;
}
}  // namespace

void attention_split(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
                     int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out,
                     int ld_out, float* partial, int splits, const Launch& L, int pos_add, int window, bool q8,
                     float* also) {
  attention_split(q, KvRef{const_cast<kv16*>(Kc), const_cast<kv16*>(Vc), nullptr, nullptr}, nh, nkv, hd, rows, causal,
                  extra, scale, P, gate, ld_gate, out, ld_out, partial, splits, L, pos_add, window, nullptr,
                  SplitWindow{}, nullptr, q8, also);
}

void attention_split(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial,
                     int splits, const Launch& L, int pos_add, int window, const TreeRows* tree,
                     const SplitWindow& sw, const float* sinks, bool q8, float* also) {
  if (q8 && (out || hd % 32 != 0))
    throw std::logic_error("attention_split: 8-bit staged output needs null out and hd % 32 == 0");
  if (also && out)
    throw std::logic_error("attention_split: also requires staged output (null out)");
  const cudaStream_t st = L.st;
  const int rt = (tree || sw.state) ? 1 : 4;  // the per-head kernel's rows a block
  dim3 grid(nh, std::min(splits, kAttnCoresSplits), ceil_div(rows, rt));
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  // A row of `from` active keys or more takes the tensor-core kernel (binary16 and FP8 caches; split_rows_from), the
  // others the float32 ones: by its own active key count, so decoding it alone and verifying it with others take the
  // same kernel.  Both launch only when from > 0 (and only when a row of the window can reach `from`); each skips the
  // other's rows.  When from == 0, k_attention_combine launches directly as k_attention_rows_mma's programmatic
  // dependent (safe even with gate != nullptr because every caller produces gate before attn_prep, and attn_prep waits
  // on pdl_wait() before calling pdl_trigger(), so gate is committed before k_attention_rows_mma — and therefore
  // k_attention_combine — can start).  FP8 caches take only the shapes the grouped kernel has (kv_fp8_supported).
  const int from = split_rows_from(kv, nh, nkv, hd, causal, window, opts(L));
  if (from != INT_MAX)
    attention_rows_mma(q, kv, nh, nkv, hd, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw,
                       window);
  bool short_per_head = false;  // rows below `from` on the per-head kernel (head dim 512 or sliding window)
  if (from > 0 && (window > 0 || !attention_gqa(q, kv, nh, nkv, hd, rows, causal, extra, scale, P, partial, splits,
                                                st, pos_add, opts(L), from, tree, sw))) {
    short_per_head = true;
    if (kv.scaled())  // the backend refuses scaled caches of other shapes at load
      throw std::runtime_error(kv.nvfp4() ? "flyx-cuda: NVFP4 KV cache with an unsupported attention shape"
                                          : "flyx-cuda: FP8 KV cache with an unsupported attention shape");
    const int ring = window > 0 ? kv.ring : 0;
    if (ring > 0 && kv.sink > 0)
      throw std::logic_error("flyx-cuda: sliding-window ring attention expects sink == 0");
    // After the tensor-core kernel, as its dependent (k_attention), where no gate is read: the combine reads the gate
    // before it waits, so its writer is done before a plain launch here starts.
    const bool dependent = from != INT_MAX && !gate && pdl_on(L);
    auto per_head = [&](auto kernel1, auto kernel4) {
      if (tree || sw.state) kernel1<<<grid, 128, 0, st>>>(q, Kc, Vc, nh, nkv, rows, causal, extra, scale, P, partial,
                                                          pos_add, window, splits, tree, sw, ring, from);
      else launch_dependent_if(dependent, kernel4, grid, dim3(128), 0, -1, st, q, Kc, Vc, nh, nkv, rows, causal, extra,
                               scale, P, partial, pos_add, window, splits, static_cast<const TreeRows*>(nullptr),
                               SplitWindow{}, ring, from);
    };
    switch (hd) {
    case 32: per_head(k_attention<32, 1>, k_attention<32, 4>); break;
    case 64: per_head(k_attention<64, 1>, k_attention<64, 4>); break;
    case 128: per_head(k_attention<128, 1>, k_attention<128, 4>); break;
    case 256: per_head(k_attention<256, 1>, k_attention<256, 4>); break;
    case 512: per_head(k_attention<512, 1>, k_attention<512, 4>); break;
    default:  // the backend refuses other head dims at load (attention_block_head_dim)
      throw std::runtime_error("flyx-cuda: attention with head dim " + std::to_string(hd));
    }
  }
  if (sw.state && !sw.last) return;
  Out o = out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * hd, q8);
  if (!out) o.also = also;
  const int used_from = from == INT_MAX ? -1 : from;
  auto combine = [&](auto tree_tag, auto sinks_tag) {
    launch_dependent(k_attention_combine<decltype(tree_tag)::value, decltype(sinks_tag)::value>, dim3(nh, rows),
                     dim3(hd), L, partial, nh, hd, splits, gate, ld_gate, o, ld_out, P, causal, extra, pos_add,
                     used_from, tree, sinks, int(short_per_head), window);
  };
  if (tree && sinks) combine(std::true_type{}, std::true_type{});
  else if (tree) combine(std::true_type{}, std::false_type{});
  else if (sinks) combine(std::false_type{}, std::true_type{});
  else combine(std::false_type{}, std::false_type{});
}

namespace {
// attention_seqs_takes, with the launch's table, where its rows end and the kernels' `from` (split_rows_from).
bool attn_seqs_plan(const AttnSeq* seqs, int n, int nh, int nkv, int hd, int window, const Launch& L, AttnSeqs* t,
                    int* rows, int* from) {
  if (!attention_block_head_dim(hd) || !attn_seqs_table(seqs, n, t, rows)) return false;
  for (int i = 0; i < kRoundSeqs && t->e[i].rows > 0; ++i) {
    // attention_split's kernels for the cache: the rows kernel from `own` keys, below it the grouped one, or the
    // per-head one, which takes binary16 caches whose ring keeps no first positions.  Every sequence's: the first's.
    const KvRef kv = t->kv(i);
    const int own = split_rows_from(kv, nh, nkv, hd, true, window, opts(L));
    const bool grouped = window == 0 && (kv.nvfp4() ? kv_nvfp4_supported(opts(L), nh, nkv, hd)
                                                    : kv_fp8_supported(opts(L), nh, nkv, hd));
    if (own > 0 && !grouped && (kv.scaled() || (window > 0 && kv.ring > 0 && kv.sink > 0))) return false;
    if (i && own != *from) return false;
    *from = own;
  }
  // The rows kernel of one launch runs the default configuration: where the option or a GPU's table gives a
  // sequence's own launch of it another, they keep deciding, and the sequences are a launch each.
  return *from == INT_MAX || attention_rows_mma_seqs_takes(*t, nh, nkv, hd, window, L);
}
}  // namespace

bool attention_seqs_takes(const AttnSeq* seqs, int n, int nh, int nkv, int hd, int window, const Launch& L) {
  AttnSeqs t{};
  int rows = 0, from = INT_MAX;
  return attn_seqs_plan(seqs, n, nh, nkv, hd, window, L, &t, &rows, &from);
}

void attention_seqs(const AttnSeq* seqs, int n, const float* q, int nh, int nkv, int hd, float scale,
                    const float* gate, int ld_gate, float* out, int ld_out, float* partial, int splits,
                    const Launch& L, int window, const float* sinks, bool q8, int pos_add, float* also) {
  AttnSeqs t{};
  int rows = 0, from = INT_MAX;
  if (!attn_seqs_plan(seqs, n, nh, nkv, hd, window, L, &t, &rows, &from))
    throw std::invalid_argument("attention_seqs: sequences one launch does not take (attention_seqs_takes)");
  if (!rows) return;
  t.pos_add = pos_add;
  if (q8 && (out || hd % 32 != 0))
    throw std::logic_error("attention_seqs: 8-bit staged output needs null out and hd % 32 == 0");
  if (also && out) throw std::logic_error("attention_seqs: also requires staged output (null out)");
  if (!out && rows > FLYX_MAX_ROWS)
    throw std::invalid_argument("attention_seqs: more than " + std::to_string(FLYX_MAX_ROWS) +
                                " rows in all go to float32 rows");
  const cudaStream_t st = L.st;
  // The kernels are attention_split's for the first sequence's cache, which every sequence's picks too.
  if (from != INT_MAX) attention_rows_mma_seqs(t, q, nh, nkv, hd, scale, partial, splits, L, from, window);
  bool short_per_head = false;
  if (from > 0 &&
      (window > 0 || !attention_gqa_seqs(t, q, nh, nkv, hd, scale, partial, splits, st, opts(L), from))) {
    short_per_head = true;
    const dim3 grid(nh, std::min(splits, kAttnCoresSplits), t.blocks(4));
    switch (hd) {
    case 32: k_attention_seqs<32><<<grid, 128, 0, st>>>(t, q, nh, nkv, scale, partial, window, splits, from); break;
    case 64: k_attention_seqs<64><<<grid, 128, 0, st>>>(t, q, nh, nkv, scale, partial, window, splits, from); break;
    case 128: k_attention_seqs<128><<<grid, 128, 0, st>>>(t, q, nh, nkv, scale, partial, window, splits, from); break;
    case 256: k_attention_seqs<256><<<grid, 128, 0, st>>>(t, q, nh, nkv, scale, partial, window, splits, from); break;
    case 512: k_attention_seqs<512><<<grid, 128, 0, st>>>(t, q, nh, nkv, scale, partial, window, splits, from); break;
    }
  }
  Out o = out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * hd, q8);
  if (!out) o.also = also;
  const int used_from = from == INT_MAX ? -1 : from;
  auto combine = [&](auto sinks_tag) {
    launch_dependent(k_attention_combine_seqs<decltype(sinks_tag)::value>, dim3(nh, t.blocks(1)), dim3(hd), L, t,
                     partial, nh, hd, splits, gate, ld_gate, o, ld_out, used_from, sinks, int(short_per_head), window);
  };
  if (sinks) combine(std::true_type{});
  else combine(std::false_type{});
}

}  // namespace flyx::cuda
