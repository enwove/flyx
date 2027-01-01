// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative-position-bias attention of prompt passes: FlashAttention on tensor cores, and its far key tiles.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mma_e4m3.cuh"
#include "backends/cuda/kernels/flash_warp.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/rel_attention_impl.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {

bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window, bool e4m3) {
  const KernelOptions& o = opts(L);
  const long long far_keys = (long long)position + rows - rel_extent;
  const long long pairs = e4m3 && o.attn_far_tiles ? 1 : o.attn_far_pairs;
  return window <= 0 && rel_extent > 0 && far_keys > 0 && pairs > 0 && rows * far_keys >= pairs;
}

namespace {

template <int HD>
__host__ __device__ constexpr int rel_flash_kt() {
  return HD >= 128 ? 32 : 64;
}

// The far keys of pass row `row` (the pass's first row at position base): the keys [0, rel_far_keys), a multiple of
// the key tile KT, each at least the bias extent before the row, so none of their pairs takes a bias or a mask.  A
// group of 16 rows has its first row's (every later row has them, and up to a tile more): the far kernel
// (k_rel_flash_prefill_far) computes a group's and the pass's other kernel the rest, both by this one rule; on FP8
// tensor cores (k_rel_flash_prefill_far_fp8, far_on 2) each row takes its own.
__device__ __forceinline__ int rel_far_keys(int base, int row, int rel_extent, int KT) {
  return max(0, (base + row - rel_extent + 1) & ~(KT - 1));
}

// Option attn_rb_stage: a key tile's relative-bias rows (d_rel 16) staged in shared memory, one row a distance the
// tile's 64 queries and KT keys span, padded to 20 floats so a quarter warp's eight distances fall in distinct banks.
constexpr int kRelRbLd = 20;
template <int HD>
constexpr size_t rel_flash_smem(int d_rel, bool rb_stage = false) {
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  return size_t(64 + 2 * rel_flash_kt<HD>()) * (HD + 8) * sizeof(kv16) + size_t(64) * rs_ld * sizeof(float) +
         (rb_stage ? size_t(64 + rel_flash_kt<HD>() - 1) * kRelRbLd * sizeof(float) : 0);
}

// What a block's rows, block_rows from r0 on, and its warp's 16 from warp_row0 on see of the cache, in tiles of KT keys
// on absolute positions: a row moved to another block keeps its online softmax's groups.
template <int KT>
struct RelKeys {
  int base, window, extent;   // the first row's position; a sliding window (0: none); the distances with a bias
  bool far_rows;              // the far kernel took each row's own far keys (far_on 2), not each warp's
  bool live;                  // the warp has a row in the pass
  int first, last;            // the positions of the warp's first row, and of its last one in the pass
  int far, far_last;          // the first key past the far tiles of the warp's first row, and past its last one's
  int w_first, kstart, kwin;  // the block's keys, [w_first, kwin), and its first tile's first

  __device__ __forceinline__ RelKeys(int base, int rows, int r0, int block_rows, int warp_row0, int window, int extent,
                                     int far_on, int k_lo, int k_hi)
      : base(base), window(window), extent(extent), far_rows(far_on == 2), live(warp_row0 < rows),
        first(base + warp_row0), last(base + min(warp_row0 + 15, rows - 1)) {
    far = far_on ? rel_far_keys(base, warp_row0, extent, KT) : 0;
    // far_on 2: a warp's later rows have up to a tile more, which the tile from `far` masks for them (whole: a fully
    // masked tile changes no sum)
    far_last = far_rows ? rel_far_keys(base, last - base, extent, KT) : far;
    w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
    kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, extent, KT) : 0);
    kwin = min(base + min(rows, r0 + block_rows), k_hi);
  }
  __device__ __forceinline__ int tiles() const { return kstart < kwin ? (kwin - kstart + KT - 1) / KT : 0; }
  __device__ __forceinline__ bool has(int key) const { return key >= w_first && key < kwin; }
  // Of the tile at k0: whether a row of the warp sees a key of it; whether every one sees all; whether some pair has a
  // bias; whether all do (of a tile every row sees all of).
  __device__ __forceinline__ bool sees(int k0) const {
    return live && k0 >= far && first + 15 >= k0 && (window <= 0 || k0 + KT - 1 >= first - window + 1);
  }
  __device__ __forceinline__ bool sees_all(int k0) const {
    return k0 + KT - 1 <= first && k0 + KT <= kwin && (window <= 0 || k0 >= last - window + 1) && k0 >= far_last;
  }
  __device__ __forceinline__ bool biased(int k0) const {
    return extent > 0 && first < k0 + KT - 1 + extent && first + 15 >= k0;
  }
  __device__ __forceinline__ bool all_biased(int k0) const { return first + 15 - k0 < extent; }
  // The first key the row at position qpos sees here.
  __device__ __forceinline__ int row_first(int qpos) const {
    return max(window > 0 ? max(0, qpos - window + 1) : 0, far_rows ? rel_far_keys(0, qpos, extent, KT) : 0);
  }
};

// The online softmax of the rows at their start, a virtual 0 sink: logit 0 with value 0, whose exp2(0 - 0) = 1 the lane
// t = 0 of a row's four holds.
template <int NT>
__device__ __forceinline__ void rel_flash_start(float (&o)[NT][4], float (&m)[2], float (&l)[2], int t) {
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  m[0] = m[1] = 0.f;
  l[0] = l[1] = t == 0 ? 1.f : 0.f;
}
// The lane's rows' sink logits (0 past the pass).
__device__ __forceinline__ void rel_sinks(float (&to)[2], const float* sink, int ld_sink, const FlashLane& at,
                                          int rows) {
#pragma unroll
  for (int half = 0; half < 2; ++half)
    to[half] = at.row(half) < rows ? sink[size_t(at.row(half)) * ld_sink + at.h] : 0.f;
}
// The factors r_q of R rows from row0 on, of `heads` heads from h on one after the other, into shared memory (zeros
// past the pass), ld floats a row.
__device__ __forceinline__ void rel_stage_factors(float* to, int ld, int R, int heads, const float* r_q, int d_rel,
                                                  int nh, int h, int row0, int rows, int tid, int threads) {
  for (int i = tid; i < heads * R * d_rel; i += threads) {
    const int at = i / d_rel, dm = i - at * d_rel, slot = heads > 1 ? at / R : 0, r = at - slot * R;
    to[at * ld + dm] = row0 + r < rows ? r_q[(size_t(row0 + r) * nh + h + slot) * d_rel + dm] : 0.f;
  }
}

// Option attn_kv_prefetch (FP8 caches): a key tile's FP8 rows and scales, read into registers while the tile before it
// is computed (thread tid holds the tile's 8-value pieces tid, tid + 128, ...; zeros where the key is out of range).
template <int PER>
struct RelKvRegs {
  uint2 k[PER], v[PER];
  float ks[PER], vs[PER];
};

// The 16 relative-position factors (d_rel 16) of a query row, or of a distance's bias row, in registers.
struct RelRow {
  float4 f[4];
};
__device__ __forceinline__ RelRow rel_row(const float* p) {  // (on 16 bytes, in any memory)
  const float4* f = reinterpret_cast<const float4*>(p);
  return {{f[0], f[1], f[2], f[3]}};
}

// N relative biases, each a query's factors q dotted with a distance's b in one order of roundings, which every prefill
// path takes; the N chains side by side, as each waits for its last FMA.
template <int N>
__device__ __forceinline__ void rel_bias_dots(const RelRow* const (&q)[N], const RelRow* const (&b)[N],
                                              float (&dot)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) dot[i] = __fmul_rn(q[i]->f[0].w, b[i]->f[0].w);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
#pragma unroll
    for (int i = 0; i < N; ++i)
      if (p > 0) dot[i] = __fmaf_rn(q[i]->f[p].w, b[i]->f[p].w, dot[i]);
#pragma unroll
    for (int i = 0; i < N; ++i) dot[i] = __fmaf_rn(q[i]->f[p].z, b[i]->f[p].z, dot[i]);
#pragma unroll
    for (int i = 0; i < N; ++i) dot[i] = __fmaf_rn(q[i]->f[p].y, b[i]->f[p].y, dot[i]);
#pragma unroll
    for (int i = 0; i < N; ++i) dot[i] = __fmaf_rn(q[i]->f[p].x, b[i]->f[p].x, dot[i]);
  }
}
__device__ __forceinline__ float rel_bias_dot(const RelRow& q, const RelRow& b) {
  float dot[1];
  rel_bias_dots<1>({&q}, {&b}, dot);
  return dot[0];
}
// ... of any number of factors, the bias row in global memory.
__device__ __forceinline__ float rel_bias_dot(const float* q, const float* b, int d_rel) {
  float dot = 0.f;
  for (int i = 0; i < d_rel; ++i) dot = __fmaf_rn(q[i], __ldg(b + i), dot);
  return dot;
}

// A pair's logit from its q k, in log2 units: scaled, with its relative bias, less its row's sink logit.
__device__ __forceinline__ float rel_logit(float qk, float scale, float bias, float sink) {
  return __fmul_rn(__fsub_rn(__fmaf_rn(qk, scale, bias), sink), 1.4426950408889634f);
}
// The logits of a half's row over a tile of 8 ST keys from k0 on, where it sees the key (else -inf), and the largest.
template <int ST, class Sees, class Bias>
__device__ __forceinline__ float rel_flash_logits(float (&s)[ST][4], int half, int k0, int t, float scale, float sink,
                                                  Sees sees, Bias bias) {
  float mx = -INFINITY;
  const int key0 = k0 + 2 * t;
#pragma unroll
  for (int j = 0; j < ST; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int key = key0 + (j * 8 + e);
      float& v = s[j][2 * half + e];
      v = sees(key) ? rel_logit(v, scale, bias(key), sink) : -INFINITY;
      mx = fmaxf(mx, v);
    }
  return mx;
}
// ... of a row that sees every key of the tile, none with a bias.
template <int ST>
__device__ __forceinline__ float rel_flash_logits(float (&s)[ST][4], int half, float scale, float sink) {
  return rel_flash_logits(s, half, 0, 0, scale, sink, [](int) { return true; }, [](int) { return 0.f; });
}

template <int NT>
__device__ __forceinline__ float rel_flash_rescale(int half, float mx, float (&o)[NT][4], float (&m)[2],
                                                    float (&l)[2]) {
  const float mnew = fmaxf(m[half], mx);
  if (mnew > m[half]) {
    const float alpha = exp2f(__fsub_rn(m[half], mnew));
    m[half] = mnew;
    l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
      o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
    }
  }
  return mnew;
}

template <int ST, int NT>
__device__ __forceinline__ void rel_flash_softmax(int half, float mx, bool tile_full_causal, float (&s)[ST][4],
                                                  float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float mnew = rel_flash_rescale(half, mx, o, m, l);
  if (tile_full_causal) {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& v = s[j][2 * half + e];
        v = exp2f(__fsub_rn(v, mnew));
        l[half] = __fadd_rn(l[half], v);
      }
  } else {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& v = s[j][2 * half + e];
        v = v == -INFINITY ? 0.f : exp2f(__fsub_rn(v, mnew));
        l[half] = __fadd_rn(l[half], v);
      }
  }
}

// The pairs' relative biases: a row's factors r_q (shared memory, d_rel a row: `factors` the lane's first half's row,
// `next` floats before the second's) dotted with the row of `table` at their distance.  by16: d_rel 16, in RelRow's
// order; then the distances' rows may be staged in shared memory, distance staged_first's at `staged`, ld apart, and
// the lane's own factors be in registers, `held`.
struct RelBias {
  const float* table;
  int d_rel;
  bool by16;
  const float* factors;
  int next;
  const float* staged;
  int staged_first, ld;
  const RelRow* held = nullptr;
};

// The logits of a tile every row of the warp sees whole, every pair with a staged bias, and each half's largest: `top`
// is the row of the distance from the lane's second row to its first key, each distance less ld floats before it.  The
// halves' rows are eight apart, so the second's distances to a group of keys are the first's to the group before: each
// pair of bias rows serves both, its four dots side by side.
template <int ST>
__device__ __forceinline__ void rel_flash_biased_logits(float (&s)[ST][4], float (&mx)[2], float scale,
                                                        const float (&sinks)[2], const RelRow (&factors)[2],
                                                        const float* top, int ld) {
  mx[0] = mx[1] = -INFINITY;
  auto logit = [&](int j, int half, int e, float bias) {
    float& v = s[j][2 * half + e];
    v = rel_logit(v, scale, bias, sinks[half]);
    mx[half] = fmaxf(mx[half], v);
  };
#pragma unroll
  for (int step = 0; step <= ST; ++step) {
    const RelRow b0 = rel_row(top - step * 8 * ld), b1 = rel_row(top - (step * 8 + 1) * ld);
    if (step > 0 && step < ST) {
      float dot[4];
      rel_bias_dots<4>({&factors[1], &factors[1], &factors[0], &factors[0]}, {&b0, &b1, &b0, &b1}, dot);
      logit(step, 1, 0, dot[0]), logit(step, 1, 1, dot[1]);
      logit(step - 1, 0, 0, dot[2]), logit(step - 1, 0, 1, dot[3]);
    } else {  // the first group of the second row, the last of the first
      const int half = step == 0 ? 1 : 0, j = step == 0 ? 0 : ST - 1;
      float dot[2];
      rel_bias_dots<2>({&factors[half], &factors[half]}, {&b0, &b1}, dot);
      logit(j, half, 0, dot[0]), logit(j, half, 1, dot[1]);
    }
  }
}

// The online softmax over the tile at k0 of the warp's rows, whose q k the scores s are.
template <int KT, int ST, int NT>
__device__ __forceinline__ void rel_flash_tile(float (&s)[ST][4], float (&o)[NT][4], float (&m)[2], float (&l)[2],
                                               const RelKeys<KT>& keys, const FlashLane& at, int k0, float scale,
                                               const float (&sinks)[2], const RelBias& bias) {
  const bool full = keys.sees_all(k0), biased = keys.biased(k0);
  const float* staged = bias.staged - bias.staged_first * bias.ld;  // distance 0's row, were it staged
  // (read on the paths that take them: a block of 384 threads has no registers left for them on the plain one)
  auto held_factors = [&](int half) { return bias.held ? bias.held[half] : rel_row(bias.factors + half * bias.next); };
  float mx[2];
  if (full && biased && bias.staged && keys.all_biased(k0)) {
    const int top = keys.base + at.row(1) - (k0 + 2 * at.t);
    rel_flash_biased_logits(s, mx, scale, sinks, {held_factors(0), held_factors(1)}, staged + top * bias.ld, bias.ld);
  } else {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (full && !biased) {
        mx[half] = rel_flash_logits(s, half, scale, sinks[half]);
        continue;
      }
      const int qpos = keys.base + at.row(half), row_first = keys.row_first(qpos);
      RelRow factors;
      if (biased && bias.by16) factors = held_factors(half);
      auto sees = [&](int key) { return full || (key >= row_first && key <= qpos && key < keys.kwin); };
      auto of_pair = [&](int key) {
        const int dist = qpos - key;
        if (!biased || dist < 0 || dist >= keys.extent) return 0.f;
        const float* row = bias.table + size_t(dist) * bias.d_rel;
        if (!bias.by16) return rel_bias_dot(bias.factors + half * bias.next, row, bias.d_rel);
        return rel_bias_dot(factors, rel_row(bias.staged ? staged + dist * bias.ld : row));
      };
      mx[half] = rel_flash_logits(s, half, k0, at.t, scale, sinks[half], sees, of_pair);
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) rel_flash_softmax(half, mx[half], full, s, o, m, l);
}

// The unmasked HD128 path interleaves the two half-rows after rescaling both.
template <int ST, int NT>
__device__ __forceinline__ void rel_flash_plain_softmax(float scale, const float (&sv_half)[2], float (&s)[ST][4],
                                                        float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
  float mx_h[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    mx_h[half] = rel_flash_logits(s, half, scale, sv_half[half]);
    mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 1));
    mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 2));
  }
  float mnew_h[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) mnew_h[half] = rel_flash_rescale(half, mx_h[half], o, m, l);
#pragma unroll
  for (int j = 0; j < ST; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[j][e] = exp2f(__fsub_rn(s[j][e], mnew_h[0]));
      l[0] = __fadd_rn(l[0], s[j][e]);
      s[j][2 + e] = exp2f(__fsub_rn(s[j][2 + e], mnew_h[1]));
      l[1] = __fadd_rn(l[1], s[j][2 + e]);
    }
  }
}

// Prefill relative-position-bias attention on tensor cores (mma.m16n8k16 binary16 in, fp32 accumulate).
// Supports linear and SWA ring caches (kv.slot_of), binary16 and FP8 caches, windowed prefill (RelWindow),
// exact fp32 relative-bias dot products, virtual 0 sink (m=0, l=(t==0?1:0)), and output sigmoid gate.
// A block takes 64 positions of one query head (4 warps x 16 rows).  A pair's logit and the online softmax round each
// operation on its own (__fmaf_rn, __fsub_rn, __fmul_rn, __fadd_rn: the compiler fuses no product into a sum), the
// one sequence that k_rel_flash_prefill_gqa3, k_rel_flash_prefill_hd128_fast and k_rel_flash_prefill_far compute too,
// whatever the compiler and the architecture.  far_on 1: the far kernel took each 16-row group's far key tiles
// (rel_far_keys of its first row) and left the group's softmax state in `state`: a group that has such tiles starts
// from that state at its first key past them.  far_on 2: the far kernel took each row's own on FP8 tensor cores
// (k_rel_flash_prefill_far_fp8) and left each row's state: a group starts past its first row's and masks each later
// row's keys below its own.
template <int HD, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_flash_prefill(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                        const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                        const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                        int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                        int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                        int rb_stage, int kv_prefetch, int far_on) {
  pdl_trigger();
  constexpr int KT = rel_flash_kt<HD>(), LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = 128, kRows = 64;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows) * LD * sizeof(kv16));
  kv16(*Vs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows + KT) * LD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + size_t(kRows + 2 * KT) * LD * sizeof(kv16));

  const int r0 = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x;
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;

  flash_stage_queries<HD>(Qs, kRows, q, nh, h, r0, rows, tid, kThreads);
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) rel_stage_factors(Rs, rs_ld, kRows, 1, r_q, d_rel, nh, h, r0, rows, tid, kThreads);

  const int wrow0 = r0 + warp * 16;
  const FlashLane at{wrow0, h, g, t};
  const RelKeys<KT> keys(base, rows, r0, kRows, wrow0, window, use_rel ? rel_extent : 0, far_on, k_lo, k_hi);
  const int kstart = keys.kstart, kwin = keys.kwin;

  float o[NT][4], m[2], l[2], sv_half[2];
  rel_flash_start(o, m, l, t);
  if (state && (far_on ? keys.far_last > 0 : !first_win)) flash_state(false, state, nh, HD, rows, at, o, m, l);
  rel_sinks(sv_half, sink, ld_sink, at, rows);
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  // rb_stage (option attn_rb_stage, the launcher's smem has room): each key tile's bias rows read once into RBs, the
  // same values the global loads read, so the same FMAs.
  const bool stage_rb = rb_stage && rb_aligned16;
  float* RBs = Rs + size_t(kRows) * rs_ld;

  // kv_prefetch: the FP8 tile's loads for k0 + KT go out before tile k0 is computed, and are converted and stored at
  // the top of their own turn, as the direct loads below convert them (an out-of-range key reads as zeros either way).
  constexpr int kPieces = KT * HD / 8, kPer = (kPieces + kThreads - 1) / kThreads;
  RelKvRegs<kPer> nx;
  auto fetch_kv = [&](int kn) {
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = kn + r;
      nx.k[u] = nx.v[u] = make_uint2(0, 0);
      nx.ks[u] = nx.vs[u] = 0.f;
      if (i < kPieces && keys.has(pos)) {
        const int cell = kv.slot_of(pos);
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        nx.k[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
        nx.v[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
        nx.ks[u] = kv.kscales(cell)[size_t(cell) * nkv + kvh];
        nx.vs[u] = kv.vscales(cell)[size_t(cell) * nkv + kvh];
      }
    }
  };
  if (FP8 && kv_prefetch && kstart < kwin) fetch_kv(kstart);

  for (int k0 = kstart; k0 < kwin; k0 += KT) {
    __syncthreads();
    if (FP8 && kv_prefetch) {
#pragma unroll
      for (int u = 0; u < kPer; ++u) {
        const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8));
        if (i >= kPieces) break;
        *reinterpret_cast<uint4*>(&Ks[r][c]) = fp8x8_to_f16(nx.k[u].x, nx.k[u].y, nx.ks[u]);
        *reinterpret_cast<uint4*>(&Vs[r][c]) = fp8x8_to_f16(nx.v[u].x, nx.v[u].y, nx.vs[u]);
      }
      if (k0 + KT < kwin) fetch_kv(k0 + KT);
    } else if constexpr (FP8) {
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        uint4 kb = make_uint4(0, 0, 0, 0), vb = kb;
        if (keys.has(pos)) {
          const int cell = kv.slot_of(pos);
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          const uint2 kq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
          const uint2 vq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
          kb = fp8x8_to_f16(kq.x, kq.y, kv.kscales(cell)[size_t(cell) * nkv + kvh]);
          vb = fp8x8_to_f16(vq.x, vq.y, kv.vscales(cell)[size_t(cell) * nkv + kvh]);
        }
        *reinterpret_cast<uint4*>(&Ks[r][c]) = kb;
        *reinterpret_cast<uint4*>(&Vs[r][c]) = vb;
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        const bool ok = keys.has(pos);
        const int cell = ok ? kv.slot_of(pos) : 0;
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        cp_async16(&Ks[r][c], Kc + at, ok);
        cp_async16(&Vs[r][c], Vc + at, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    }
    // The tile's distances qpos - key run from d_lo (the first query, the last key) over 64 + KT - 1 values.
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (stage_rb) {
      for (int i = tid; i < (64 + KT - 1) * 4; i += kThreads) {
        const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (dist >= 0 && dist < rel_extent)
          v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
        *reinterpret_cast<float4*>(RBs + dd * kRelRbLd + 4 * c4) = v;
      }
    }
    __syncthreads();
    if (!keys.sees(k0)) continue;

    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t a[4];
      ldmatrix_x4(a, &Qs[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
      flash_add_scores(s, a, Ks, kk, lane);
    }
    rel_flash_tile(s, o, m, l, keys, at, k0, scale, sv_half,
                   RelBias{rel_bias, d_rel, rb_aligned16, Rs + (warp * 16 + g) * rs_ld, 8 * rs_ld,
                           stage_rb ? RBs : nullptr, d_lo, kRelRbLd});
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      uint32_t a[4];
      flash_prob_fragment(a, s, kk / 8);
      flash_add_values(o, a, Vs, kk, lane);
    }
  }

  if (state && !last_win) {
    flash_state(true, state, nh, HD, rows, at, o, m, l);
    return;
  }
  flash_out<FP8 && HD % 32 == 0>(FlashOut{out, ld_out, rows, nh * HD, h * HD, gate, ld_gate}, at, o, l, m);
}

// Bank-conflict-free 16-byte chunk swizzle for HD=128 KV tiles (16 chunks/row).
__device__ __forceinline__ int rel_swz_kv(int r, int c8) { return (c8 ^ (r & 7)) << 3; }

template <int WARPS>
constexpr size_t rel_flash_hd128_fast_smem(int d_rel, bool rb_stage) {
  constexpr int kRows = WARPS * 16;
  constexpr int kRbRows = kRows + 32;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  constexpr size_t kv_p1 = size_t(WARPS == 8 ? 8 * 32 : 4 * 32) * 128 * sizeof(kv16);  // 64 KiB (W8) or 32 KiB (W4)
  constexpr size_t kv_p2 = size_t(4 * 32) * 128 * sizeof(kv16);                        // 32 KiB
  if (rb_stage) {
    // When rb_stage is active (d_rel == 16), r_q is hoisted to registers during prolog so Rs aliases Ks/Vs.
    // Padded stride kRelRbLd (20 floats) eliminates all SMEM bank conflicts on RBs reads.
    const size_t p2 = kv_p2 + size_t(2 * kRbRows) * kRelRbLd * sizeof(float);
    return kv_p1 > p2 ? kv_p1 : p2;
  }
  return kv_p1 + size_t(kRows) * size_t(rs_ld) * sizeof(float);
}

// Fast HD=128, 1-head-per-block FlashAttention for attn_full_tiles:
// - WARPS=8 (128 Q-rows, 256 threads, 1 CTA/SM, 64 KiB SMEM): full-context prefill. Stages 64 keys (2x32 sub-tiles)
//   per __syncthreads() in Phase 1 to halve barrier overhead and overlap warp softmax with Tensor Core MMA, with
//   1 FP8 chunk/thread interleaved directly inside Q@K^T and P@V.
// - WARPS=4 (64 Q-rows, 128 threads, 2 CTAs/SM, 47 KiB SMEM): SWA (window <= 1024) and short prompts. Hoists r_q into
//   registers so Rs aliases prolog SMEM, leaving room for bank-conflict-free kRelRbLd=20 double-buffered RBs[2],
//   4-way interleaved rel_bias_dot16 inside Q@K^T, and overlapped V dequant inside P@V.
// Produces bit-identical outputs to k_rel_flash_prefill<128, FP8>: a pair's logit and the online softmax round each
// operation on its own as there.  far_on: as k_rel_flash_prefill's; each warp skips the compute of its own 16 rows'
// far tiles while the block's loads and barriers stay as they are.
template <bool FP8, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 2 : 1)
    k_rel_flash_prefill_hd128_fast(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                                   const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                                   const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel,
                                   int rel_extent, int window, int rows, float scale, const DevParams* P, int pos_add,
                                   int k_lo, int k_hi, int first_win, int last_win, float* __restrict__ state, Out out,
                                   int ld_out, int rb_stage, int kv_prefetch, int far_on) {
  static_assert(WARPS == 4 || WARPS == 8);
  pdl_trigger();
  constexpr int HD = 128, KT = 32, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = WARPS * 32, kRows = WARPS * 16, kRbRows = kRows + KT;
  constexpr int kFp8Chunks = 256 / kThreads;  // 1 for WARPS=8, 2 for WARPS=4
  constexpr bool kStage64 = (WARPS == 8);
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  const bool stage_rb = rb_stage && rb_aligned16;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  // Prolog layout: Qs_tmp[kRows][128] at offset 0 (<= 32 KiB).
  // If stage_rb (d_rel == 16), Rs_prolog sits at 32 KiB (or 16 KiB for W4) and is hoisted to registers before K-loop.
  // Otherwise Rs persists past Phase 1 KV buffers (64 KiB for W8, 32 KiB for W4).
  constexpr size_t kP1KvBytes = size_t(kStage64 ? 8 * KT : 4 * KT) * HD * sizeof(kv16);
  kv16(*Qs_tmp)[HD] = reinterpret_cast<kv16(*)[HD]>(sm_raw);
  // Phase 1 (WARPS=8 uses 64-key stages: Ks64[2][64][128], Vs64[2][64][128]; WARPS=4 uses 32-key stages).
  kv16(*Ks64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw);
  kv16(*Vs64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  // Phase 2 (and WARPS=4 Phase 1): 32-key double-buffered Ks, Vs, and bank-conflict-free RBs[2][kRbRows][kRelRbLd].
  kv16(*Ks)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw);
  kv16(*Vs)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw + size_t(2 * KT) * HD * sizeof(kv16));
  float(*RBs)[kRbRows][kRelRbLd] =
      reinterpret_cast<float(*)[kRbRows][kRelRbLd]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + (stage_rb ? size_t(kRows) * HD * sizeof(kv16) : kP1KvBytes));

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int h = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * kRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int wrow0 = r0 + warp * 16;
  const FlashLane at{wrow0, h, g, t};

  // Stage Q rows into swizzled Qs_tmp (and r_q into Rs when d_rel != 16), then load Q permanently into registers.
  for (int i = tid; i < kRows * (HD / 2); i += kThreads) {
    const int r = i >> 6, c = (i & 63) << 1;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[r][rel_swz_kv(r, c >> 3) + (c & 7)]) = __floats2half2_rn(v.x, v.y);
  }
  if (use_rel && !rb_aligned16) rel_stage_factors(Rs, rs_ld, kRows, 1, r_q, d_rel, nh, h, r0, rows, tid, kThreads);
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    const int qr = warp * 16 + (lane & 15);
    const int qc8 = (kk >> 3) + (lane >> 4);
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[qr][rel_swz_kv(qr, qc8)]);
  }
  __syncthreads();

  const RelKeys<KT> keys(base, rows, r0, kRows, wrow0, window, use_rel ? rel_extent : 0, far_on, k_lo, k_hi);
  const int kstart = keys.kstart, kwin = keys.kwin, n_tiles = keys.tiles();

  // Leading tiles where every row in the CTA is strictly causal, inside window, and beyond rel_extent (zero bias/mask).
  // far_on: none (the far kernel took the first group's, and kstart ends within a tile of plain_k_limit), so every
  // tile goes through compute_general_tile, which skips a warp's own far tiles.
  const int plain_k_limit = min(kwin, base + r0 + 1 - keys.extent);
  const int n_plain_raw =
      (window <= 0 && !far_on && plain_k_limit > kstart) ? min(n_tiles, (plain_k_limit - kstart) / KT) : 0;
  const int n_plain = kStage64 ? (n_plain_raw & ~1) : n_plain_raw;

  float o[NT][4], m[2], l[2], sv_half[2];
  rel_flash_start(o, m, l, t);
  if (state && (far_on ? keys.far_last > 0 : !first_win)) flash_state(false, state, nh, HD, rows, at, o, m, l);
  rel_sinks(sv_half, sink, ld_sink, at, rows);

  auto load_rb_tile = [&](int k0, int buf) {
    if (!stage_rb) return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (d_lo >= rel_extent || d_lo + kRows + KT - 2 < 0) return;
    for (int i = tid; i < (kRows + KT - 1) * 4; i += kThreads) {
      const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (dist >= 0 && dist < rel_extent)
        v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
      *reinterpret_cast<float4*>(&RBs[buf][dd][c4 << 2]) = v;
    }
  };

  // O += P V over a tile, each fragment of V loaded an MMA ahead (no wait on shared memory).  after(key, n) runs behind
  // the MMA of the keys from `key` and column tile n: the next tile's loads and stores, in the time the tensor cores take.
  auto compute_pv = [&](const kv16 (*V_tile)[HD], const float (&s)[ST][4], auto after) {
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      uint32_t a[4];
      flash_prob_fragment(a, s, kk / 8);
      const int vr = kk + (lane & 15);
      uint32_t b_cur[2], b_nxt[2];
      ldmatrix_x2_trans(b_cur, &V_tile[vr][rel_swz_kv(vr, 0)]);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n + 1 < NT) ldmatrix_x2_trans(b_nxt, &V_tile[vr][rel_swz_kv(vr, n + 1)]);
        mma_f16(o[n], a, b_cur);
        after(kk, n);
        b_cur[0] = b_nxt[0];
        b_cur[1] = b_nxt[1];
      }
    }
  };

  // S = Q K^T over a tile, the fragments of K for 16 dims loaded ahead of the MMAs of the 16 before.  after(dim): as
  // compute_pv's, behind the MMAs of the dims from `dim`.
  auto compute_qk = [&](const kv16 (*K_tile)[HD], float (&s)[ST][4], auto after) {
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    auto load_k = [&](uint32_t (&b)[ST][2], int dim) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        const int kr = j * 8 + (lane & 7);
        ldmatrix_x2(b[j], &K_tile[kr][rel_swz_kv(kr, (dim >> 3) + ((lane >> 3) & 1))]);
      }
    };
    uint32_t b_cur[ST][2];
    load_k(b_cur, 0);
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t b_nxt[ST][2];
      if (kk + 16 < HD) load_k(b_nxt, kk + 16);
#pragma unroll
      for (int j = 0; j < ST; ++j) mma_f16(s[j], q_reg[kk / 16], b_cur[j]);
      after(kk);
      if (kk + 16 < HD) {
#pragma unroll
        for (int j = 0; j < ST; ++j) b_cur[j][0] = b_nxt[j][0], b_cur[j][1] = b_nxt[j][1];
      }
    }
  };
  // A tile no row of the block masks or has a bias for.
  auto compute_plain_tile = [&](const kv16 (*K_tile)[HD], const kv16 (*V_tile)[HD], auto after_qk, auto after_pv) {
    float s[ST][4];
    compute_qk(K_tile, s, after_qk);
    rel_flash_plain_softmax(scale, sv_half, s, o, m, l);
    compute_pv(V_tile, s, after_pv);
  };

  auto compute_general_tile = [&](int k0, int buf, const RelRow (&rq)[2]) {
    if (!keys.sees(k0)) return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    float s[ST][4];
    compute_qk(Ks[buf], s, [](int) {});
    rel_flash_tile(s, o, m, l, keys, at, k0, scale, sv_half,
                   RelBias{rel_bias, d_rel, rb_aligned16, Rs + (warp * 16 + g) * rs_ld, 8 * rs_ld,
                           stage_rb ? RBs[buf][0] : nullptr, d_lo, kRelRbLd, rq});
    compute_pv(Vs[buf], s, [](int, int) {});
  };

  // The lane's two rows' factors (zeros past the pass).
  auto load_rq = [&](RelRow (&rq)[2]) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      rq[half] = RelRow{};
      const int row = at.row(half);
      if (!rb_aligned16 || row >= rows) continue;
      const float* p = r_q + (size_t(row) * nh + h) * 16;
      if ((reinterpret_cast<uintptr_t>(r_q) & 15u) == 0) {
        rq[half] = rel_row(p);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) rq[half].f[i] = make_float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
      }
    }
  };

  // n stages in turn over two buffers: load(i, buf) brings stage i into one while run(i, buf), which comes after it,
  // computes the stage before in the other.
  auto stages = [&](int n, auto load, auto run) {
    for (int i = 0; i < n; ++i) {
      if (i == 0) load(0, 0);
      if constexpr (!FP8) cp_async_wait<0>();
      __syncthreads();
      if (i + 1 < n) load(i + 1, (i + 1) & 1);
      run(i, i & 1);
    }
  };
  // First the plain tiles, SUB of them a stage (64 keys: half the barriers, and one warp's softmax may overlap
  // another's MMAs on the other tile), then the tiles some row masks or has a bias for, one a stage.
  constexpr int SUB = kStage64 ? 2 : 1;
  auto plain_k = [&](int tile) { return kStage64 ? Ks64[(tile >> 1) & 1] + (tile & 1) * KT : Ks[tile & 1]; };
  auto plain_v = [&](int tile) { return kStage64 ? Vs64[(tile >> 1) & 1] + (tile & 1) * KT : Vs[tile & 1]; };
  const int n_general = n_tiles - n_plain, general_k0 = kstart + n_plain * KT;
  auto run_general = [&](auto load) {
    if (n_general <= 0) return;
    if (n_plain > 0) __syncthreads();  // the plain tiles' buffers become the bias rows' too
    RelRow rq[2];
    load_rq(rq);
    stages(
        n_general,
        [&](int i, int buf) {
          load(i, buf);
          load_rb_tile(general_k0 + i * KT, buf);
        },
        [&](int i, int buf) { compute_general_tile(general_k0 + i * KT, buf, rq); });
  };

  if constexpr (FP8) {
    // A tile's 256 pieces of 16 bytes of K and of V, kFp8Chunks a thread; `inside`: the block has all its keys.
    using Pieces = RelFarPiece[kFp8Chunks];
    auto fetch_k = [&](int k0, Pieces& c, bool unchecked) {
#pragma unroll
      for (int u = 0; u < kFp8Chunks; ++u) {
        const int i = tid + u * kThreads, pos = k0 + (i >> 3);
        rel_fetch<HD>(kv, 0, nkv, kvh, pos, (i & 7) << 4, unchecked || keys.has(pos), c[u].k, c[u].ks);
      }
    };
    auto fetch_v = [&](int k0, Pieces& c, bool unchecked) {
#pragma unroll
      for (int u = 0; u < kFp8Chunks; ++u) {
        const int i = tid + u * kThreads, pos = k0 + (i >> 3);
        rel_fetch<HD>(kv, 1, nkv, kvh, pos, (i & 7) << 4, unchecked || keys.has(pos), c[u].v, c[u].vs);
      }
    };
    auto fetch = [&](int k0, Pieces& c, bool unchecked) {
      fetch_k(k0, c, unchecked);
      fetch_v(k0, c, unchecked);
    };
    // The first 8 values of a piece (part 0), or its last 8.
    auto store = [&](kv16 (*to)[HD], uint4 x, float scale, int u, int part) {
      const int i = tid + u * kThreads, r = i >> 3;
      *reinterpret_cast<uint4*>(&to[r][rel_swz_kv(r, ((i & 7) << 1) + part)]) =
          part == 0 ? fp8x8_to_f16(x.x, x.y, scale) : fp8x8_to_f16(x.z, x.w, scale);
    };
    auto store_k = [&](kv16 (*to)[HD], const Pieces& c, int part) {
#pragma unroll
      for (int u = 0; u < kFp8Chunks; ++u) store(to, c[u].k, c[u].ks, u, part);
    };
    auto store_v = [&](kv16 (*to)[HD], const Pieces& c, int part) {
#pragma unroll
      for (int u = 0; u < kFp8Chunks; ++u) store(to, c[u].v, c[u].vs, u, part);
    };
    auto store_tile = [&](kv16 (*K_to)[HD], kv16 (*V_to)[HD], const Pieces& c) {
      store_k(K_to, c, 0), store_k(K_to, c, 1);
      store_v(V_to, c, 0), store_v(V_to, c, 1);
    };
    // kv_prefetch: a tile's pieces are in registers a stage before they are stored, so fetching tile i + 1 follows
    // storing tile i.
    Pieces c;
    if (n_plain > 0) {
      // The next stage's conversions, stores and fetches run between the tensor cores' products of this one.
      const bool mine = wrow0 < rows;
#pragma unroll
      for (int u = 0; u < SUB; ++u) {
        fetch(kstart + u * KT, c, true);
        store_tile(plain_k(u), plain_v(u), c);
      }
      if (kv_prefetch && n_plain > SUB) fetch(kstart + SUB * KT, c, true);
      for (int first = 0; first < n_plain; first += SUB) {
        __syncthreads();
        const bool more = first + SUB < n_plain;
#pragma unroll
        for (int u = 0; u < SUB; ++u) {
          const int tile = first + u, next = tile + SUB, after = next + 1;
          const bool prefetch = more && kv_prefetch && after < n_plain;
          if (more && !kv_prefetch) fetch(kstart + next * KT, c, true);
          auto behind_qk = [&](int dim) {
            if (!more) return;
            if (dim == 0) store_k(plain_k(next), c, 0);
            else if (dim == 32) store_k(plain_k(next), c, 1);
            else if (dim == 64 && prefetch) fetch_k(kstart + after * KT, c, true);
          };
          auto behind_pv = [&](int key, int n) {
            if (!more) return;
            if (key == 0 && n == 0) store_v(plain_v(next), c, 0);
            else if (key == 0 && n == 8) store_v(plain_v(next), c, 1);
            else if (key == 16 && n == 0 && prefetch) fetch_v(kstart + after * KT, c, true);
          };
          if (mine) {
            compute_plain_tile(plain_k(tile), plain_v(tile), behind_qk, behind_pv);
          } else if (more) {
            store_tile(plain_k(next), plain_v(next), c);
            if (prefetch) fetch(kstart + after * KT, c, true);
          }
        }
      }
    }
    run_general([&](int i, int buf) {
      const int k0 = general_k0 + i * KT;
      if (i == 0 || !kv_prefetch) fetch(k0, c, false);
      store_tile(Ks[buf], Vs[buf], c);
      if (kv_prefetch && i + 1 < n_general) fetch(k0 + KT, c, false);
    });
  } else {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    auto issue = [&](kv16 (*K_to)[HD], kv16 (*V_to)[HD], int k0) {
      for (int i = tid; i < KT * (HD / 8); i += kThreads) {
        const int r = i >> 4, c8 = i & 15, pos = k0 + r;
        const bool ok = keys.has(pos);
        const int cell = ok ? kv.slot_of(pos) : 0;
        const size_t at = (size_t(cell) * nkv + kvh) * HD + (c8 << 3);
        cp_async16(&K_to[r][rel_swz_kv(r, c8)], Kc + at, ok);
        cp_async16(&V_to[r][rel_swz_kv(r, c8)], Vc + at, ok);
      }
      cp_async_commit();
    };
    stages(
        n_plain / SUB,
        [&](int i, int) {
#pragma unroll
          for (int u = 0; u < SUB; ++u) issue(plain_k(i * SUB + u), plain_v(i * SUB + u), kstart + (i * SUB + u) * KT);
        },
        [&](int i, int) {
          if (wrow0 >= rows) return;
#pragma unroll
          for (int u = 0; u < SUB; ++u)
            compute_plain_tile(plain_k(i * SUB + u), plain_v(i * SUB + u), [](int) {}, [](int, int) {});
        });
    run_general([&](int i, int buf) { issue(Ks[buf], Vs[buf], general_k0 + i * KT); });
  }

  if (state && !last_win) {
    flash_state(true, state, nh, HD, rows, at, o, m, l);
    return;
  }
  flash_out<FP8 && HD % 32 == 0>(FlashOut{out, ld_out, rows, nh * HD, h * HD, gate, ld_gate}, at, o, l, m);
}

template <int ROW_WARPS = 2>
constexpr size_t rel_flash_gqa3_smem(int d_rel) {
  constexpr int HD = 128, KT = 32, LD = HD + 8, Q_ROWS = ROW_WARPS * 16;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  // Double-buffered Ks[2] + Vs[2] (34.8 KB) + optional double-buffered RBs[2][Q_ROWS+KT][16] (<= 12.3 KB),
  // aliased by Qs_tmp[3 * Q_ROWS][LD] in prolog, followed by Rs[3 * Q_ROWS][rs_ld].
  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * (Q_ROWS + KT)) * 16 * sizeof(float) : 0;
  const size_t kv_rb_bytes = kv_bytes + rb_bytes;
  const size_t base_bytes = q_bytes > kv_rb_bytes ? q_bytes : kv_rb_bytes;
  return base_bytes + size_t(3 * Q_ROWS) * rs_ld * sizeof(float);
}

// GQA-3 (nh == 3 * nkv, HD == 128) prefill FlashAttention: shares one double-buffered KV load across all 3 Q-heads
// and ROW_WARPS*16 Q-rows (Q held in registers via prolog SMEM alias, bit-identical to k_rel_flash_prefill).
// ROW_WARPS=4 (12 warps = 384 threads, 64 Q-rows) doubles SM occupancy, halves KV/FP8-unpack traffic per Q-row,
// drops per-thread FP8 prefetch state to 1 chunk, stages double-buffered rel_bias in SMEM, and schedules longest
// causal tiles first (reverse blockIdx.y) to eliminate tail-wave imbalance.  far_on: as k_rel_flash_prefill's.
template <bool FP8, int ROW_WARPS = 2>
__global__ void __launch_bounds__(3 * ROW_WARPS * 32, 1)
    k_rel_flash_prefill_gqa3(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                             const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                             const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                             int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                             int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                             int far_on) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int Q_ROWS = ROW_WARPS * 16;
  constexpr int kThreads = 3 * ROW_WARPS * 32;
  constexpr int kFp8Chunks = (256 + kThreads - 1) / kThreads;
  constexpr int kRbRows = Q_ROWS + KT;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * kRbRows) * 16 * sizeof(float) : 0;
  const size_t rs_off = (q_bytes > kv_bytes + rb_bytes) ? q_bytes : (kv_bytes + rb_bytes);

  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * KT) * LD * sizeof(kv16));
  float(*RBs)[kRbRows][16] = reinterpret_cast<float(*)[kRbRows][16]>(sm_raw + kv_bytes);
  float* Rs = reinterpret_cast<float*>(sm_raw + rs_off);

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int kvh = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * Q_ROWS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_head = warp / ROW_WARPS, w_row = warp - g_head * ROW_WARPS, h = kvh * 3 + g_head;
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;

  // Stage 3 * Q_ROWS Q rows into Qs_tmp (aliasing Ks/Vs/RBs before KV loads), then pull into per-warp MMA registers.
  flash_stage_queries<HD>(Qs_tmp, Q_ROWS, q, nh, kvh * 3, r0, rows, tid, kThreads, 3);
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) rel_stage_factors(Rs, rs_ld, Q_ROWS, 3, r_q, d_rel, nh, kvh * 3, r0, rows, tid, kThreads);
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  const int wrow0 = r0 + w_row * 16;
  const FlashLane at{wrow0, h, g, t};
  const RelKeys<KT> keys(base, rows, r0, Q_ROWS, wrow0, window, use_rel ? rel_extent : 0, far_on, k_lo, k_hi);
  const int kstart = keys.kstart, n_tiles = keys.tiles();

  float o[NT][4], m[2], l[2], sv_half[2];
  rel_flash_start(o, m, l, t);
  if (state && (far_on ? keys.far_last > 0 : !first_win)) flash_state(false, state, nh, HD, rows, at, o, m, l);
  rel_sinks(sv_half, sink, ld_sink, at, rows);
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  auto load_rb_tile = [&](int k0, int buf) {
    if (!rb_aligned16) return;
    const int d_lo = max(0, base + r0 - (k0 + KT - 1));
    const int d_hi = min(rel_extent - 1, base + min(rows, r0 + Q_ROWS) - 1 - k0);
    if (d_lo > d_hi) return;
    const int n_rows = d_hi - d_lo + 1;
    for (int i = tid; i < n_rows * 4; i += kThreads) {
      const int rr = i >> 2, c4 = (i & 3) << 2;
      *reinterpret_cast<float4*>(&RBs[buf][rr][c4]) =
          __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(d_lo + rr) * 16 + c4));
    }
  };

  auto run_tile = [&](int k0, int buf) {
    if (!keys.sees(k0)) return;
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) flash_add_scores(s, q_reg[kk / 16], Ks[buf], kk, lane);
    rel_flash_tile(s, o, m, l, keys, at, k0, scale, sv_half,
                   RelBias{rel_bias, d_rel, rb_aligned16, Rs + (warp * 16 + g) * rs_ld, 8 * rs_ld,
                           rb_aligned16 ? RBs[buf][0] : nullptr, max(0, base + r0 - (k0 + KT - 1)), 16});
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      uint32_t a[4];
      flash_prob_fragment(a, s, kk / 8);
      flash_add_values(o, a, Vs[buf], kk, lane);
    }
  };

  if (n_tiles > 0) {
    if constexpr (FP8) {
      using Pieces = RelFarPiece[kFp8Chunks];
      auto prefetch_fp8 = [&](int k0, Pieces& c) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads, pos = k0 + (i >> 3), col = (i & 7) << 4;
          if (i >= 256) break;
          rel_fetch<HD>(kv, 0, nkv, kvh, pos, col, keys.has(pos), c[u].k, c[u].ks);
          rel_fetch<HD>(kv, 1, nkv, kvh, pos, col, keys.has(pos), c[u].v, c[u].vs);
        }
      };
      auto unpack_fp8 = [&](const Pieces& c, int buf) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          if (i < 256) rel_far_store(c[u], Ks, Vs, buf, i >> 3, (i & 7) << 4);
        }
      };
      {
        Pieces first_c;
        prefetch_fp8(kstart, first_c);
        load_rb_tile(kstart, 0);
        unpack_fp8(first_c, 0);
      }
      __syncthreads();
      Pieces nxt_c;
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) prefetch_fp8(k0 + KT, nxt_c);
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          unpack_fp8(nxt_c, nxt);
          __syncthreads();
        }
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      auto issue_f16 = [&](int k0, int buf) {
        for (int i = tid; i < KT * (HD / 8); i += kThreads) {
          const int r = i >> 4, c = (i & 15) << 3, pos = k0 + r;
          const bool ok = keys.has(pos);
          const int cell = ok ? kv.slot_of(pos) : 0;
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          cp_async16(&Ks[buf][r][c], Kc + at, ok);
          cp_async16(&Vs[buf][r][c], Vc + at, ok);
        }
        cp_async_commit();
      };
      issue_f16(kstart, 0);
      load_rb_tile(kstart, 0);
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) {
          issue_f16(k0 + KT, nxt);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          __syncthreads();
        }
      }
    }
  }

  if (state && !last_win) {
    flash_state(true, state, nh, HD, rows, at, o, m, l);
    return;
  }
  flash_out<FP8 && HD % 32 == 0>(FlashOut{out, ld_out, rows, nh * HD, h * HD, gate, ld_gate}, at, o, l, m);
}

// A block of the far kernel: a KV head's three query heads, 64 rows each, a warp a head's 16 rows.
constexpr int kRelFarRows = 64, kRelFarThreads = 3 * 2 * kRelFarRows;

// The key tiles the far kernel computes between two barriers: two of a binary16 cache; one of an FP8 cache, whose
// next tile's bytes wait in registers.
__host__ __device__ constexpr int rel_far_tiles(bool fp8) { return fp8 ? 1 : 2; }

constexpr size_t rel_flash_far_smem(bool fp8) {
  constexpr int HD = 128, KT = 32, LD = HD + 8;
  // The queries' staging (read into registers before the first key tile) lies over the K and V tiles' buffers.
  const size_t queries = size_t(3 * kRelFarRows) * LD * sizeof(kv16);
  const size_t tiles = size_t(4 * rel_far_tiles(fp8) * KT) * LD * sizeof(kv16);
  return queries > tiles ? queries : tiles;
}

// The far key tiles of a prompt pass (option attn_far_tiles; head dim 128, three query heads a KV head, no sliding
// window, a cache of a slot a position): for each group of 16 rows the key tiles rel_far_keys names, which take no
// bias and no mask.  The tiles, their order and every operation on a row are k_rel_flash_prefill's on such a tile
// (each rounding written out: the compiler fuses no product into a sum), so the softmax state this kernel leaves in
// `state` (flash_state's layout) is to the bit what that kernel holds after them, and the pass's other kernel
// goes on from it (its `far_on`).
// Without the bias a thread keeps within the 170 registers a block of 12 warps leaves it (the queries in
// registers), on every architecture, where a kernel that carries the bias has the warps its registers allow (on
// sm_100 and sm_120 6 to 8 an SM; on sm_80 to sm_90 the group kernel 6, the per-head kernel over binary16 caches
// up to 12): a warp scheduler's tensor cores take one MMA every 16 cycles (`cuda_bench relflash ROWS CTX probe`),
// and a warp's 64 MMAs a tile leave them idle most of the tile unless other warps of its scheduler have theirs
// ready.  One barrier every TS tiles (rel_far_tiles): K and V of the next TS tiles arrive (cp.async; an FP8 tile's
// bytes through registers, converted as the other kernels convert them) while the warps compute these.
template <bool FP8>
__global__ void __launch_bounds__(kRelFarThreads)
    k_rel_flash_prefill_far(const float* __restrict__ q, KvRef kv, const float* __restrict__ sink, int ld_sink,
                            int nh, int nkv, int rel_extent, int rows, float scale, const DevParams* P, int pos_add,
                            float* __restrict__ state) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8, TS = rel_far_tiles(FP8);
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  // Two sets of TS tiles each of K and V: tile i in set (i / TS) & 1.
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * TS * KT) * LD * sizeof(kv16));

  const int kvh = blockIdx.x, r0 = blockIdx.y * kRelFarRows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kvh * 3 + (warp >> 2), wrow0 = r0 + (warp & 3) * 16;
  const FlashLane at{wrow0, h, lane >> 2, lane & 3};
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;
  // This warp's far key tiles, and the block's: its last group of rows has the most.
  const int wn = wrow0 < rows ? rel_far_keys(base, wrow0, rel_extent, KT) / KT : 0;
  const int n = rel_far_keys(base, min(r0 + kRelFarRows - 16, (rows - 1) & ~15), rel_extent, KT) / KT;
  if (n <= 0) return;

  // The block's queries in binary16, head after head, then each warp's 16 rows into its registers.
  flash_stage_queries<HD>(Qs_tmp, kRelFarRows, q, nh, kvh * 3, r0, rows, tid, kRelFarThreads, 3);
  __syncthreads();
  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  float o[NT][4], m[2], l[2], sv_half[2];
  rel_flash_start(o, m, l, t);
  rel_sinks(sv_half, sink, ld_sink, at, rows);

  auto tile_set = [](int ti) { return ((ti / TS) & 1) * TS + ti % TS; };
  // One key tile for this warp's 16 rows: QK^T, the online softmax, PV.
  auto run_tile = [&](int ti) {
    const int buf = tile_set(ti);
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) flash_add_scores(s, q_reg[kk / 16], Ks[buf], kk, lane);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float mx = rel_flash_logits(s, half, scale, sv_half[half]);
      rel_flash_softmax(half, mx, true, s, o, m, l);
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      uint32_t a[4];
      flash_prob_fragment(a, s, kk / 8);
      flash_add_values(o, a, Vs[buf], kk, lane);
    }
  };

  if constexpr (FP8) {
    // A tile's bytes: 256 pieces of 16 dims of K and of V, a piece a thread.
    auto fetch = [&](int ti, RelFarPiece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int pos = ti * KT + (tid >> 3);
      rel_fetch<HD>(kv, 0, nkv, kvh, pos, (tid & 7) << 4, true, c.k, c.ks);
      rel_fetch<HD>(kv, 1, nkv, kvh, pos, (tid & 7) << 4, true, c.v, c.vs);
    };
    auto unpack = [&](int ti, const RelFarPiece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int buf = tile_set(ti), r = tid >> 3, col = (tid & 7) << 4;
      rel_far_store(c, Ks, Vs, buf, r, col);
    };
    RelFarPiece next;
    fetch(0, next);
    unpack(0, next);
    for (int ti = 0; ti < n; ++ti) {
      __syncthreads();  // tile ti is in its set, and no warp reads the other set any more
      if (ti + 1 < n) fetch(ti + 1, next);
      if (ti < wn) run_tile(ti);
      if (ti + 1 < n) unpack(ti + 1, next);
    }
  } else {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    auto issue = [&](int first) {  // the TS tiles from `first` on, those the block has
      for (int i = tid; i < TS * KT * (HD / 8); i += kRelFarThreads) {
        const int ti = first + i / (KT * (HD / 8)), r = (i >> 4) % KT, c = (i & 15) << 3;
        if (ti >= n) break;
        const size_t at = (size_t(ti * KT + r) * nkv + kvh) * HD + c;
        cp_async16(&Ks[tile_set(ti)][r][c], Kc + at);
        cp_async16(&Vs[tile_set(ti)][r][c], Vc + at);
      }
      cp_async_commit();
    };
    issue(0);
    for (int first = 0; first < n; first += TS) {
      cp_async_wait<0>();
      __syncthreads();  // these TS tiles are in their set, and no warp reads the other set any more
      if (first + TS < n) issue(first + TS);
#pragma unroll
      for (int u = 0; u < TS; ++u)
        if (first + u < wn) run_tile(first + u);
    }
  }

  if (wn > 0) flash_state(true, state, nh, HD, rows, at, o, m, l);
}

// The far key tiles of a prompt pass on FP8 tensor cores (KernelOptions::flash_fp8, an FP8 cache): the far kernel's
// blocks and softmax state, k_flash_gqa_fp8's arithmetic.  The cache's e4m3 bytes go into mma.m16n8k32 as they are,
// each query times its power of two rounded to e4m3 (e4m3_query_fit), a score one binary16 sum moved into float32
// once; P times the value scales, scaled to kE4m3ProbSum a row over a tile, rounded to e4m3, and a tile's P V one
// binary16 sum.  Each row takes its own far keys (rel_far_keys of the row: its position alone gives them, a multiple
// of 32) in key tiles of 64 on absolute positions, the keys past them masked, so a row's bits depend neither on its
// pass's rows nor on where they start.  The virtual 0 sink and each row's sink logit as the far kernel's: a pair's
// log2 logit is q k scale log2(e) less the sink's, so the state it leaves (flash_state's layout, m in those units,
// l a lane's share; every row of a warp that has far keys) is one the pass's other kernel goes on from (far_on 2).
constexpr int kRelFarFp8Keys = 64;
constexpr size_t kRelFarFp8Smem = size_t(2) * 2 * kRelFarFp8Keys * 128 + size_t(2) * 2 * kRelFarFp8Keys * sizeof(float);

__global__ void __launch_bounds__(kRelFarThreads)
    k_rel_flash_prefill_far_fp8(const float* __restrict__ q, KvRef kv, const float* __restrict__ sink, int ld_sink,
                                int nh, int nkv, int rel_extent, int rows, float scale, const DevParams* P,
                                int pos_add, float* __restrict__ state) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  __trap();
#else
  constexpr int HD = 128, KT = 32, KEYS = kRelFarFp8Keys, KS = HD / 32, CH = HD / 16, SG = KEYS / 8;
  constexpr float kLog2e = 1.4426950408889634f;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* const raw = smem;  // [buffer][K, V][key][HD], chunk c of key r at 16 (c ^ (r & 7))
  auto row_scales = reinterpret_cast<float (*)[2][KEYS]>(smem + size_t(2) * 2 * KEYS * HD);  // [buffer][K, V][key]
  // The last rows have the most far keys: they start first, the short blocks fill the tail.
  const int kvh = blockIdx.x, r0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * kRelFarRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int h = kvh * 3 + (warp >> 2), wrow0 = r0 + (warp & 3) * 16;
  const FlashLane at{wrow0, h, g, t};
  const int base = P->position + pos_add;
  // This warp's far keys (its last row has the most), and the block's.
  const int wn = wrow0 < rows ? rel_far_keys(base, min(wrow0 + 15, rows - 1), rel_extent, KT) : 0;
  const int n = rel_far_keys(base, min(r0 + kRelFarRows, rows) - 1, rel_extent, KT);
  if (n <= 0) return;

  const int pitch = nkv * HD;
  const uint8_t* const codes[2] = {static_cast<const uint8_t*>(kv.k) + size_t(kvh) * HD,
                                   static_cast<const uint8_t*>(kv.v) + size_t(kvh) * HD};
  auto load = [&](int buf, int k0) {  // keys from n on: zeros
    unsigned char* to = raw + size_t(buf) * 2 * KEYS * HD;
    for (int i = tid; i < 2 * KEYS * CH; i += kRelFarThreads) {
      const int v = i / (KEYS * CH), r = (i / CH) % KEYS, c = i % CH;
      const bool ok = k0 + r < n;
      cp_async16(to + (v * KEYS + r) * HD + 16 * (c ^ (r & 7)), codes[v] + size_t(ok ? k0 + r : k0) * pitch + 16 * c,
                 ok);
    }
    if (tid < 2 * KEYS) {
      const int v = tid / KEYS, r = tid % KEYS;
      const bool ok = k0 + r < n;
      const int key = ok ? k0 + r : k0;
      cp_async4(&row_scales[buf][v][r], (v ? kv.vscales(key) : kv.kscales(key)) + size_t(key) * nkv + kvh, ok);
    }
    cp_async_commit();
  };
  load(0, 0);

  // The rows' A fragments: words 0, 1 dims 32 s + 4 t .. + 3 of rows g, g + 8; words 2, 3 the same + 16.
  uint32_t qa[KS][4];
  float unit[2], sink2[2];  // what a product times its key's scale is multiplied by; the sink's log2 logit
  int far[2];               // the row's far keys
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    far[half] = row < rows ? rel_far_keys(base, row, rel_extent, KT) : 0;
    float fit;
    e4m3_query_fragments<CH>(row < rows ? q + (size_t(row) * nh + h) * HD + 4 * t : nullptr, half, scale,
                             [&](int s) { return qa[s]; }, &fit, &unit[half]);
    sink2[half] = row < rows ? __fmul_rn(sink[size_t(row) * ld_sink + h], kLog2e) : 0.f;
  }
  // The online softmax from the virtual 0 sink: o[c][half][i] is dim 16 c + 4 t + i of row g (half 0) or g + 8.
  float o[CH][2][4], m[2] = {0.f, 0.f}, l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int half = 0; half < 2; ++half) o[c][half][0] = o[c][half][1] = o[c][half][2] = o[c][half][3] = 0.f;

  for (int k0 = 0; k0 < n; k0 += KEYS) {
    const int buf = (k0 / KEYS) & 1;
    cp_async_wait<0>();
    __syncthreads();  // the tile landed, and every warp is done with the other buffer
    if (k0 + KEYS < n) load(buf ^ 1, k0 + KEYS);
    if (k0 >= wn) continue;
    const unsigned char* const kt = raw + size_t(buf) * 2 * KEYS * HD;
    const unsigned char* const vt = kt + KEYS * HD;

    // S = Q K^T: s[j] holds keys 8 j + 2 t (+1) of rows g (0, 1) and g + 8 (2, 3), times the keys' scales.
    float s[SG][4];
    {
      uint32_t c16[SG][2];
#pragma unroll
      for (int j = 0; j < SG; ++j) c16[j][0] = c16[j][1] = 0u;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) e4m3_add_key_products<HD>(c16, qa[ks], kt, ks, lane);
      e4m3_products_to_f32(s, c16);
    }
    auto row_scale = [&](int v, int j, int e) { return row_scales[buf][v][j * 8 + 2 * t + e]; };

    // The online softmax, then P times the value scales, scaled to kE4m3ProbSum a row, as e4m3.  All: every key of
    // the tile is a far key of every row of the warp, the same operations without the mask's tests.
    float alpha[2], undo[2];
    auto softmax = [&](auto all) {
      constexpr bool All = decltype(all)::value;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float most = -INFINITY;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            x = !All && k0 + j * 8 + 2 * t + e >= far[half]
                    ? -INFINITY
                    : __fsub_rn(__fmul_rn(__fmul_rn(x, row_scale(0, j, e)), unit[half]), sink2[half]);
            most = fmaxf(most, x);
          }
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
        const float mnew = fmaxf(m[half], most);
        alpha[half] = mnew == m[half] ? 1.f : ex2_ftz(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        float sum = 0.f, mass = 0.f;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            const float p = !All && x == -INFINITY ? 0.f : ex2_ftz(__fsub_rn(x, mnew));
            sum = __fadd_rn(sum, p);
            x = __fmul_rn(p, row_scale(1, j, e));
            mass = __fadd_rn(mass, fabsf(x));
          }
        l[half] = __fadd_rn(__fmul_rn(l[half], alpha[half]), sum);
        undo[half] = e4m3_fit_probs(s, half, mass, 1.f);
      }
    };
    if (k0 + KEYS <= rel_far_keys(base, wrow0, rel_extent, KT)) softmax(std::true_type{});
    else softmax(std::false_type{});
    uint32_t pa[KEYS / 32][4];
    e4m3_prob_fragments(pa, s);
    flash_rescale(at, o, alpha);
    e4m3_add_values<HD>(o, pa, vt, undo, lane);
  }
  if (wn > 0) flash_state(true, state, nh, HD, rows, at, o, m, l);
#endif
}

}  // namespace

template <int HD, bool FP8>
bool launch_rel_flash(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                      const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
                      float scale, const DevParams* P, float* out, int ld_out, const Launch& L, int pos_add,
                      const RelWindow& win, bool q8) {
  if (d_rel > 64 || (q8 && (out || win.state || HD % 32 || !FP8))) return false;
  // Option attn_far_tiles: where the caller lends the pass a softmax state (RelWindow::far_state), the far kernel
  // takes the key tiles beyond the bias extent first, and the pass's other kernel goes on from the state it leaves:
  // each 16-row group's tiles in binary16 (far_on 1), or under RelWindow::far_e4m3 each row's own on FP8 tensor
  // cores (far_on 2).
  float* state = win.state;
  int far_on = 0;
  if constexpr (HD == 128) {
    if (win.far_state && !win.state && opts(L).attn_far_tiles && nkv > 0 && nh == 3 * nkv && window <= 0 &&
        kv.ring <= 0 && rel_bias && d_rel > 0 && rel_extent > 0) {
      const dim3 grid(nkv, ceil_div(rows, kRelFarRows));
      static const bool ready_far = set_dynamic_smem(k_rel_flash_prefill_far<FP8>, rel_flash_far_smem(FP8));
      if (FP8 && win.far_e4m3) {
        k_rel_flash_prefill_far_fp8<<<grid, kRelFarThreads, kRelFarFp8Smem, L.st>>>(
            q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add, win.far_state);
        state = win.far_state;
        far_on = 2;
      } else if (ready_far) {
        k_rel_flash_prefill_far<FP8><<<grid, kRelFarThreads, rel_flash_far_smem(FP8), L.st>>>(
            q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add, win.far_state);
        state = win.far_state;
        far_on = 1;
      }
    }
  }
  const int k_lo = win.state ? win.k_lo : 0;
  const int k_hi = win.state ? win.k_hi : INT_MAX;
  const int first_win = win.state ? int(win.first) : 1;
  const int last_win = win.state ? int(win.last) : 1;
  const Out dst = (!win.state || win.last) ? (out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * HD, q8))
                                           : Out{nullptr, nullptr, nullptr};
  if constexpr (HD == 128) {
    // The pass's block, as option attn_gqa_block names them: 0 a head (the kernels below), 1 a KV head's query group.
    // The option's default (-1) takes the block this GPU's table gives the pass (rel_flash_block: the group without a
    // rule).  The group's 64 rows of each head run where their shared memory holds the bias rows (d_rel <= 32) and the
    // pass has more than 32 rows; elsewhere the group takes 32 rows of each head.
    const KernelOptions& o = opts(L);
    const int block = !(nkv > 0 && nh == 3 * nkv) ? 0
                      : o.attn_gqa_block >= 0     ? o.attn_gqa_block
                      : rel_flash_block(o.tuning, own_table(o), nh, nkv, HD, FP8, d_rel, rel_extent, window, rows);
    if (block == 1) {
      static const bool ready_gqa3_w4 =
          set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 4>, rel_flash_gqa3_smem<4>(32));
      if (ready_gqa3_w4 && d_rel <= 32 && rows > 32) {
        const size_t smem = rel_flash_gqa3_smem<4>(d_rel);
        k_rel_flash_prefill_gqa3<FP8, 4><<<dim3(nkv, ceil_div(rows, 64)), 384, smem, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
        return true;
      }
      const size_t smem = rel_flash_gqa3_smem<2>(d_rel);
      static const bool ready_gqa3 = set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 2>, rel_flash_gqa3_smem<2>(64));
      (void)ready_gqa3;
      k_rel_flash_prefill_gqa3<FP8, 2><<<dim3(nkv, ceil_div(rows, 32)), 192, smem, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
          k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
      return true;
    }
  }
  const bool rb_stage = opts(L).attn_rb_stage && d_rel == 16;
  const bool kv_prefetch = FP8 && opts(L).attn_kv_prefetch;
  if constexpr (HD == 128) {
    if (opts(L).attn_full_tiles || !FLYX_TUNE_CANDIDATES) {
      const bool rb_stage_eff =
          rb_stage && d_rel == 16 && rel_extent > 0 && rel_bias != nullptr &&
          (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
      if (rows > 64 && (window <= 0 || window > 1024)) {
        static const bool ready_w8 = set_dynamic_smem(
            k_rel_flash_prefill_hd128_fast<FP8, 8>,
            std::max(rel_flash_hd128_fast_smem<8>(64, false), rel_flash_hd128_fast_smem<8>(16, true)));
        const size_t smem8 = rel_flash_hd128_fast_smem<8>(d_rel, rb_stage_eff);
        if (ready_w8) {
          k_rel_flash_prefill_hd128_fast<FP8, 8><<<dim3(nh, ceil_div(rows, 128)), 256, smem8, L.st>>>(
              q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
              pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch),
              far_on);
          return true;
        }
      }
      static const bool ready_w4 = set_dynamic_smem(
          k_rel_flash_prefill_hd128_fast<FP8, 4>,
          std::max(rel_flash_hd128_fast_smem<4>(64, false), rel_flash_hd128_fast_smem<4>(16, true)));
      const size_t smem4 = rel_flash_hd128_fast_smem<4>(d_rel, rb_stage_eff);
      if (ready_w4) {
        k_rel_flash_prefill_hd128_fast<FP8, 4><<<dim3(nh, ceil_div(rows, 64)), 128, smem4, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch), far_on);
        return true;
      }
    }
  }
  if constexpr (HD != 128 || FLYX_TUNE_CANDIDATES) {  // at 128 dims: with attn_full_tiles=0 alone
    static const bool ready = set_dynamic_smem(k_rel_flash_prefill<HD, FP8>, rel_flash_smem<HD>(64, true));
    (void)ready;
    k_rel_flash_prefill<HD, FP8><<<dim3(nh, ceil_div(rows, 64)), 128, rel_flash_smem<HD>(d_rel, rb_stage), L.st>>>(
        q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
        k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage), int(kv_prefetch), far_on);
    return true;
  } else {
    throw std::runtime_error("flyx-cuda: relative attention's prompt kernels need " +
                             std::to_string(rel_flash_hd128_fast_smem<4>(64, false)) +
                             " bytes of shared memory a block");
  }
}

#if FLYX_TUNE_CANDIDATES  // a release build's relative attention has heads of 128 dims alone (rel_attention_fits)
template bool launch_rel_flash<32, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<32, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<64, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<64, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#endif
template bool launch_rel_flash<128, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<128, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#if FLYX_TUNE_CANDIDATES
template bool launch_rel_flash<256, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<256, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#endif

}  // namespace flyx::cuda
