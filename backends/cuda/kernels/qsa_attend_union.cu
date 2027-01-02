// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's sparse attention (QSA) 8 rows a block, on the union of their keys: head dim 256, at most 8 query
// heads a KV head, FP8 K/V, groups of 4, on the e4m3 tensor cores (code for sm_90 or later: sm_89's e4m3 sums are not
// float32's, KernelOptions::fp8_mma).
//
// A block takes the rows at positions 8 b .. 8 b + 7, warp w row w.  Adjacent rows select mostly the same groups, so
// the block walks the ascending union of its rows' groups once and copies each tile of 32 keys (8 groups) into shared
// memory a single time for all 8 warps; a warp masks to -inf the keys its row did not select.  The rows' trailing
// partial groups (at most 10 consecutive positions over 8 rows) are one last tile, each key kept for exactly the rows
// whose tail holds it.
//
// A row's tiles, the order of its sums and its probabilities' scales follow the rows beside it.  Contract K holds all
// the same: those rows are the same 8 positions in every pass that has them all, and a model with these layers starts
// its passes and keeps their states at multiples of its GDN's chunk (gdn_chunk_align: 32).  So every prompt pass takes
// these blocks, however few its rows.

#include <climits>
#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_attend.cuh"

namespace flyx::cuda {
namespace {

constexpr unsigned kLanes = 0xffffffffu;
constexpr int kDim = 256;            // a head's columns
constexpr int kSpans = kDim / 16;    // 16-byte spans of a key's row, and 16-column tiles of the output
constexpr int kRows = 8;             // a block's rows, a warp each
constexpr int kThreads = kRows * 32;
constexpr int kGroup = 4;            // positions a group
constexpr int kKeys = 32;            // keys a tile
constexpr int kEntries = kKeys / kGroup;  // union entries a tile
constexpr int kHalves = kKeys / 16;  // the 16-key halves of a tile, a score product each
constexpr int kWindow = 256;         // group IDs a merge window spans (a bitmap word, two groups, a thread)
constexpr int kRing = 1024;          // union entries kept: a window's 2 * 256 past the tile being resolved
constexpr float kFloor = 1e-30f;     // a largest |value| below it scales as zero (its inverse stays finite)
constexpr float kTop = 448.f;        // e4m3's largest
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kQsaCacheTile % kRows == 0, "a hosted pass's tiles of kQsaCacheTile rows hold whole blocks");
static_assert(kWindow / 2 <= kThreads, "a thread compacts at most one bitmap word");
static_assert((kRing & (kRing - 1)) == 0 && kRing >= 2 * kWindow + 2 * kEntries, "entry ring");

// 2^x on the SFU (ex2.approx.ftz: relative error near 2^-22, far below the e4m3 rounding of the probabilities it
// feeds; -inf gives 0).  exp2f's range handling costs the kernel registers it spills at 2 blocks an SM.
__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fast_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// A special register read afresh (asm volatile: never merged with an earlier read), so that values the epilogue
// derives from it are not held in registers over the kernel's loop.
__device__ __forceinline__ int read_ctaid_y() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(v));
  return v;
}
// A float from global into shared memory through the current cp.async group (no register held while it flies).
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ uint32_t to_e4m3x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
// The largest of the values of a head pair's 8 lanes (lanes of one t), and their sum.
__device__ __forceinline__ float max_over_heads_lanes(float x) {
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) x = fmaxf(x, __shfl_xor_sync(kLanes, x, o));
  return x;
}
__device__ __forceinline__ float sum_over_heads_lanes(float x) {
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) x += __shfl_xor_sync(kLanes, x, o);
  return x;
}

// The block's shared memory.  What the loop reads rarely is here rather than in registers (the loop holds 64 sums).
struct Shared {
  // Three rotating copy buffers: tile T's K in kv[(2 T) % 3], its V in kv[(2 T + 1) % 3]; T + 1's K takes T - 1's
  // V buffer (free after the top barrier), T + 1's V takes T's K buffer (free after the middle barrier).
  uint8_t kv[3][kKeys][kDim];       // a tile's bytes: span c of key j at span c ^ (j & 7)
  uint2 q[kRows][kDim / 32][32];    // warp w, 32-column step, lane: its B fragment, which that lane alone reads
  int entry[kRing];                 // the union: group (| INT_MIN: rows reading it in place)
  uint8_t entry_rows[kRing];        //   and the rows reading it
  uint32_t marks[kWindow / 2];      // group g0 + 2 i + h: word i, bits 16 h + w (via the map), 16 h + 8 + w
  // Tiles T .. T + 2 in slots T & 3.
  int cell[4][kKeys];               // a key's cell (-1 - cell: far's)
  float2 scale[4][kKeys];           //   its K and V scales
  uint8_t key_rows[4][kKeys];       //   and the rows reading it
  float2 score_scale[kRows][4];     // warp w, lane (g, t): its heads' (log2 domain)
  // Row w's selection, its length (~length: read in place), the groups taken of it and the next one.
  const int* selected[kRows];
  int count[kRows];
  int taken[kRows];
  int next[kRows];
  int made[kRows];                  // warp w's entries of a window
  int base, pos0;                   // the pass's first position, and row 0's
  int held;                         // the rows the launch holds (a bit each)
  int has_tail;
};

// Where a launch's K/V is.  References to the kernel's parameters: what they hold is read where it is used, not kept in
// registers over the loop.
struct Cells {
  const KvRef &kv, &far;
  const int* map;  // group_to_slot
  int nkv, kvh;
};

// Row `warp`'s selection; row 0's position is `pos0`, and the launch holds rows [first, first + n) of the pass.
__device__ __forceinline__ void start_rows(Shared& sm, const SparseIndex& ix, const int* selected, int base, int pos0,
                                           int first, int n) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = pos0 - base + warp - first;
  const bool mine = row >= 0 && row < n;
  const int groups = (pos0 + warp + 1) / kGroup;
  const bool in_place = groups <= ix.keep;
  const int count = mine ? min(groups, ix.keep) : 0;
  const int* const list = selected + size_t(mine ? row : 0) * ix.keep;
  if (lane == 0) {
    sm.selected[warp] = list;
    sm.count[warp] = in_place ? ~count : count;
    sm.taken[warp] = 0;
    sm.next[warp] = count > 0 ? (in_place ? 0 : __ldg(list)) : INT_MAX;
  }
  if (tid == 0) {
    const int from = max(base + first - pos0, 0), to = min(base + first + n - pos0, kRows);
    int held = 0;
    bool has_tail = false;
#pragma unroll
    for (int w = 0; w < kRows; ++w) {
      const bool here = w >= from && w < to;
      held |= int(here) << w;
      has_tail |= here && (pos0 + w + 1) % kGroup != 0;
    }
    sm.base = base;
    sm.pos0 = pos0;
    sm.held = held;
    sm.has_tail = has_tail;
  }
  if (tid < kWindow / 2) sm.marks[tid] = 0u;  // ordered before the first marks by the first window's barrier
}

// The row's query heads in e4m3 with a scale a head (its largest |q| maps to 448), as Q^T's B fragments: lane (g, t)
// holds head g, columns 16 s + 4 t .. + 3; b0 is rows 4 t .. + 3, b1 rows 16 + 4 t .. + 3 of a 32-column step.  And its
// heads' score scales, for softmax by exp2.  `q`: lane g's head, from column 4 t on; `ok`: there is one.
__device__ __forceinline__ void load_query(Shared& sm, const float* q, bool ok) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float x[kSpans][4];
  float top = 0.f;
#pragma unroll
  for (int s = 0; s < kSpans; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[s][i] = ok ? __ldg(q + 16 * s + i) : 0.f;
      top = fmaxf(top, fabsf(x[s][i]));
    }
  top = fmaxf(top, __shfl_xor_sync(kLanes, top, 1));
  top = fmaxf(top, __shfl_xor_sync(kLanes, top, 2));
  // A largest |q| near the float32 floor counts as zero: 448 / top must stay finite (0 * inf in the zeros).
  const float inv = top > kFloor ? kTop / top : 0.f;
#pragma unroll
  for (int s = 0; s < kSpans; ++s) {
    const uint32_t lo = to_e4m3x2(x[s][0] * inv, x[s][1] * inv), hi = to_e4m3x2(x[s][2] * inv, x[s][3] * inv);
    reinterpret_cast<uint32_t*>(&sm.q[warp][s >> 1][lane])[s & 1] = (lo & 0xffffu) | (hi << 16);
  }
  const float unscale = top * (1.f / kTop);
  float scale[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    scale[j] = __shfl_sync(kLanes, unscale, 4 * (2 * t + j)) * (rsqrtf(float(kDim)) * kLog2e);
  if (g == 0) sm.score_scale[warp][t] = make_float2(scale[0], scale[1]);
}

// The union of the rows' groups, ascending.  A row's groups are ascending (the select emits them in group order; a row
// that sees no more groups than kept takes 0 .. groups - 1).  They are merged in windows of kWindow group IDs from the
// smallest not yet taken: each warp marks its row's in a shared bitmap (a bit a row), then the block compacts the
// bitmap into a ring of entries (group, rows reading it), which keeps them until their tile's cells are resolved.  No
// hash table, no capacity to overflow and no global scratch: a window makes at most 2 * kWindow entries.  The windows
// run in parallel over the block's threads, so no group's merge waits on a load of the group before it.  A row past
// keep reads a group below `base` through group_to_slot, one within keep reads its keys in place (KvRef::slot_of), as
// QsaRow::cell says; where both kinds share a block (one block a pass at most) they read the group as two entries.
struct Union {
  Shared& sm;
  int made = 0;         // entries made
  bool merged = false;  // every row's groups made

  // Entries through tile X's made (or every one): its cells can be resolved.
  __device__ __forceinline__ void make_through(int X) {
    while (!merged && made < kEntries * (X + 1)) window();
  }
  // Tiles: the union's, then the tails' (once every entry is made).
  __device__ __forceinline__ bool exists(int X) const {
    const int u = (made + kEntries - 1) / kEntries;
    return X < u || (merged && X == u && sm.has_tail);
  }

  __device__ __forceinline__ void window() {
    const int warp = threadIdx.x >> 5;
    __syncthreads();  // the rows' next groups written
    int g0 = INT_MAX;
#pragma unroll
    for (int w = 0; w < kRows; ++w) g0 = min(g0, sm.next[w]);
    if (g0 == INT_MAX) {
      merged = true;
      return;
    }
    const int next = mark(g0);
    __syncthreads();  // marks done, and every thread's g0 read
    if ((threadIdx.x & 31) == 0) sm.next[warp] = next;
    compact(g0);
  }

 private:
  // Marks the row's groups below g0 + kWindow; its first group past them.
  __device__ __forceinline__ int mark(int g0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int end = g0 + kWindow;
    int next = sm.next[warp];
    if (next >= end) return next;
    const int count = sm.count[warp];
    const bool in_place = count < 0;
    const int len = in_place ? ~count : count;
    const int* const list = sm.selected[warp];
    int taken = sm.taken[warp];
    const int bit = (in_place ? 8 : 0) + warp;
    for (;;) {
      const int i = taken + lane;
      const int v = i < len ? (in_place ? i : __ldg(list + i)) : INT_MAX;
      const bool in = v < end;  // and >= g0: ascending from next
      if (in) atomicOr(&sm.marks[(v - g0) >> 1], 1u << ((((v - g0) & 1) << 4) + bit));
      const unsigned took = __ballot_sync(kLanes, in);
      taken += __popc(took);
      if (took != kLanes) {
        next = __shfl_sync(kLanes, v, __ffs(~took) - 1);
        break;
      }
    }
    if (lane == 0) sm.taken[warp] = taken;  // the warp's alone
    return next;
  }

  // The marks as entries behind those made, in ascending order.
  __device__ __forceinline__ void compact(int g0) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint32_t word = 0u;
    if (tid < kWindow / 2) {
      word = sm.marks[tid];
      sm.marks[tid] = 0u;  // the next window marks after its first barrier
    }
    const int mine = int((word & 0xffu) != 0) + int((word & 0xff00u) != 0) + int((word & 0xff0000u) != 0) +
                     int((word >> 24) != 0);
    int through = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kLanes, through, o);
      if (lane >= o) through += u;
    }
    if (lane == 31) sm.made[warp] = through;
    __syncthreads();
    int at = made + through - mine, total = 0;
#pragma unroll
    for (int w = 0; w < kRows; ++w) {
      const int c = sm.made[w];
      if (w < warp) at += c;
      total += c;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {  // group g0 + 2 tid through group_to_slot, in place; g0 + 2 tid + 1 likewise
      const uint32_t rows = (word >> (8 * b)) & 0xffu;
      if (rows) {
        sm.entry[at & (kRing - 1)] = (g0 + 2 * tid + (b >> 1)) | ((b & 1) ? INT_MIN : 0);
        sm.entry_rows[at & (kRing - 1)] = uint8_t(rows);
        ++at;
      }
    }
    made += total;
  }
};

// A tile's keys, a lane a key: cells, scales, rows; resolved over an iteration, published by a barrier.  find() loads
// the entry and its group_to_slot word; publish() writes the cell and rows to the tile's slot and sends the K and V
// scales there by cp.async, in the group V(T + 1)'s copy commits (landed before the tile's top barrier).
struct Key {
  int at = -1, pos = 0;
  uint32_t rows = 0;

  __device__ __forceinline__ void find(const Shared& sm, const Union& groups, int X, const int* map) {
    const int lane = threadIdx.x & 31;
    if (X * kEntries < groups.made) {
      const int e = X * kEntries + (lane >> 2);
      if (e < groups.made) {
        const int id = sm.entry[e & (kRing - 1)];
        const int g = id & INT_MAX;
        rows = sm.entry_rows[e & (kRing - 1)];
        pos = g * kGroup + (lane & 3);
        if (id >= 0 && map && pos < sm.base) at = __ldg(map + g);
      }
    } else {
      const int pos0 = sm.pos0, held = sm.held;
      pos = (pos0 + 1) / kGroup * kGroup + lane;
#pragma unroll
      for (int w = 0; w < kRows; ++w) {
        const int last = pos0 + w;
        if (pos >= (last + 1) / kGroup * kGroup && pos <= last) rows |= uint32_t(held) & (1u << w);
      }
    }
  }

  __device__ __forceinline__ void publish(Shared& sm, int X, const Cells& c) const {
    const int s = X & 3, lane = threadIdx.x & 31;
    int cell = 0;
    if (rows) {
      const int off = lane & 3;  // a tail key's at is -1: off unused
      cell = at >= 0 ? at + off : at <= -2 ? -1 - (-2 - at + off) : c.kv.slot_of(pos);
      const size_t i = size_t(cell >= 0 ? cell : -1 - cell) * c.nkv + c.kvh;
      const KvRef& from = cell >= 0 ? c.kv : c.far;
      cp_async4(&sm.scale[s][lane].x, from.ks + i);
      cp_async4(&sm.scale[s][lane].y, from.vs + i);
    } else {
      sm.scale[s][lane] = make_float2(0.f, 0.f);
    }
    sm.cell[s][lane] = cell;
    sm.key_rows[s][lane] = uint8_t(rows);
  }
};

// Tile X's K (V: is_v) bytes into buffer `buf` (zeros for a key no row reads), then a commit group, empty when the tile
// does not exist: every iteration commits two groups, so each wait keeps exactly one group in flight.
__device__ __forceinline__ void copy_tile(Shared& sm, const Union& groups, int X, bool is_v, int buf, const Cells& c) {
  static_assert(kKeys * kSpans % kThreads == 0, "whole copy steps");
  if (groups.exists(X)) {
    const int s = X & 3;
#pragma unroll
    for (int it = 0; it < kKeys * kSpans / kThreads; ++it) {
      const int i = int(threadIdx.x) + kThreads * it, key = i / kSpans, span = i % kSpans;
      const int cell = sm.cell[s][key];
      const bool ok = sm.key_rows[s][key] != 0;
      const KvRef& from = cell >= 0 ? c.kv : c.far;
      const size_t at = (size_t(cell >= 0 ? cell : -1 - cell) * c.nkv + c.kvh) * kDim + 16 * span;
      cp_async16(&sm.kv[buf][key][16 * (span ^ (key & 7))], static_cast<const uint8_t*>(is_v ? from.v : from.k) + at,
                 ok);
    }
  }
  cp_async_commit();
}

// A tile's probabilities times its keys' V scales, as P^T's B fragment in e4m3, and the scale a head they are at.
struct Weights {
  float scale[2] = {0.f, 0.f};
  uint32_t b[kHalves] = {0u, 0u};
};

// A warp's row: its output so far, the online softmax's.  Lane (g, t) holds of heads 2 t and 2 t + 1 (j) the columns
// 16 i + 2 g and 2 g + 1 (half), out[i][2 half + j].
struct Row {
  float out[kSpans][4];
  float top[2] = {-INFINITY, -INFINITY};  // the largest score
  float sum[2] = {0.f, 0.f};              // the lane's keys' exp(score - top)

  __device__ __forceinline__ Row() {
#pragma unroll
    for (int i = 0; i < kSpans; ++i) out[i][0] = out[i][1] = out[i][2] = out[i][3] = 0.f;
  }

  // S^T = K Q^T, straight from the cache's bytes: lane (g, t) has keys 16 m + g (+ 8 h) x heads 2 t (+ j), s[m][2 h +
  // j].
  __device__ __forceinline__ static void score(const Shared& sm, int buf, float (&s)[kHalves][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int step = 0; step < kDim / 32; ++step) {
      const int span = 2 * step + (lane >> 4);
      const uint2 q = sm.q[warp][step][lane];
      const uint32_t b[2] = {q.x, q.y};
#pragma unroll
      for (int m = 0; m < kHalves; ++m) {
        const int key = 16 * m + (lane & 15);
        uint32_t a[4];
        ldmatrix_x4(a, &sm.kv[buf][key][16 * (span ^ (key & 7))]);
        mma_e4m3(s[m], a, b);
      }
    }
  }

  // Online softmax over the keys of tile slot `slot` that the warp's row reads; the scores become the weights.
  __device__ __forceinline__ Weights softmax(const Shared& sm, int slot, float (&s)[kHalves][4]) {
    const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    Weights w;
    float high[2] = {-INFINITY, -INFINITY};
    const float2 scale = sm.score_scale[warp][t];
#pragma unroll
    for (int m = 0; m < kHalves; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int key = 16 * m + g + 8 * h;
        const bool mine = (sm.key_rows[slot][key] >> warp) & 1u;
        const float key_scale = sm.scale[slot][key].x;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float x = mine ? s[m][2 * h + j] * (j ? scale.y : scale.x) * key_scale : -INFINITY;
          s[m][2 * h + j] = x;
          high[j] = fmaxf(high[j], x);
        }
      }
    float alpha[2], inv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      high[j] = max_over_heads_lanes(high[j]);
      const float now = fmaxf(top[j], high[j]);
      alpha[j] = top[j] == now ? 1.f : fast_exp2(top[j] - now);  // top -inf, now finite: 0
      top[j] = now;
      float added = 0.f, big = 0.f;
#pragma unroll
      for (int m = 0; m < kHalves; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float x = s[m][2 * h + j];
          const float e = x == -INFINITY ? 0.f : fast_exp2(x - now);
          added += e;
          const float pv = e * sm.scale[slot][16 * m + g + 8 * h].y;
          s[m][2 * h + j] = pv;
          big = fmaxf(big, pv);
        }
      sum[j] = fmaf(sum[j], alpha[j], added);
      big = max_over_heads_lanes(big);
      // A tile whose largest weight is below kFloor is dropped (beside the row's largest key, p = 1, it is nothing):
      // its inverse scale stays finite.
      inv[j] = big > kFloor ? kTop / big : 0.f;
      w.scale[j] = big * (1.f / kTop);
    }
    // An 8 x 8 transpose of (key, head) pairs.  Lane (g, t): keys (g, g + 8) x heads 2 t, 2 t + 1 -> after movmatrix
    // head g, bytes keys (2 t, 2 t + 8, 2 t + 1, 2 t + 9): b0 for keys 0..15, b1 for 16..31.
#pragma unroll
    for (int m = 0; m < kHalves; ++m) {
      const uint32_t lo = to_e4m3x2(s[m][0] * inv[0], s[m][2] * inv[0]);
      const uint32_t hi = to_e4m3x2(s[m][1] * inv[1], s[m][3] * inv[1]);
      w.b[m] = movmatrix_trans((lo & 0xffffu) | (hi << 16));
    }
    // out * alpha, skipped (exactly) when no head's maximum moved: out * 1 is out.
    if (__any_sync(kLanes, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int i = 0; i < kSpans; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) out[i][e] *= alpha[e & 1];
    }
    return w;
  }

  // O^T += V^T P^T, straight from the cache's bytes; a tile's sums folded in at the tile's scale.  The A fragment's
  // rows g and g + 8 are columns 2 g and 2 g + 1 of a 16-column tile, undone by the store, and it reads the keys as the
  // weights' B fragment has them.
  __device__ __forceinline__ void add_values(const Shared& sm, int buf, const Weights& w) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kSpans; ++i) {
      // ldmatrix.trans of keys 8 k .. 8 k + 7 (lanes 8 k ..), columns 16 i ..: word k bytes
      // (key 8 k + 2 t, cols 2 g, 2 g + 1), (key 8 k + 2 t + 1, cols 2 g, 2 g + 1).
      uint32_t v[4];
      ldmatrix_x4_t(v, &sm.kv[buf][lane][16 * (i ^ (lane & 7))]);
      const uint32_t a[4] = {__byte_perm(v[0], v[1], 0x6240u), __byte_perm(v[0], v[1], 0x7351u),
                             __byte_perm(v[2], v[3], 0x6240u), __byte_perm(v[2], v[3], 0x7351u)};
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      mma_e4m3(c, a, w.b);
#pragma unroll
      for (int e = 0; e < 4; ++e) out[i][e] = fmaf(c[e], w.scale[e & 1], out[i][e]);
      // ptxas would otherwise hoist up to 7 tiles' ldmatrix and sums ahead of their folds (about 56 registers)
      // and spill `out` for them; a warp barrier orders the warp's shared reads, so it caps that run at 4.
      if (i % 4 == 3) __syncwarp();
    }
  }

  // Head 2 t + j's value at column 16 i + 2 g + half: over its sum (`inv`: that sum's inverse), times its gate.
  __device__ __forceinline__ float value(int i, int half, int j, float inv, const float* gate) const {
    const float v = out[i][2 * half + j] * inv;
    if (!gate) return v;
    const int g = (threadIdx.x & 31) >> 2;
    return v * fast_rcp(1.f + fast_exp2(-gate[16 * i + 2 * g + half] * kLog2e));
  }
};

// Row r of the pass as `out`'s floats, or, where q8 takes them, as the out projection's 8-bit inputs (GGML block
// weights): k_stage_q8's bits from the same float32 values.  A group of 32 columns of a head is columns 2 g and 2 g + 1
// of two 16-column tiles in the 8 lanes of one t, so its largest magnitude is theirs, shuffled.
template <bool Q8>
__device__ __forceinline__ void store(const Row& row, int r, int kvh, int nh, int nkv, const float* gate, int ld,
                                      float* out, const Out& q8) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int G = nh / nkv;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const bool ok = 2 * t + j < G;
    if (!Q8 && !ok) continue;  // in 8 bits every lane shuffles; a head past G stores nothing of its own
    const int h = kvh * G + (ok ? 2 * t + j : 0);
    const float inv = row.sum[j] > 0.f ? 1.f / row.sum[j] : 0.f;
    // Unsigned widening (every value here is >= 0): a signed one would reuse the prologue's sign words.
    const size_t head = size_t(unsigned(h)) * kDim;
    const float* const gates = gate ? gate + size_t(unsigned(r)) * unsigned(ld) + head : nullptr;
    if constexpr (Q8) {
      const size_t at = size_t(unsigned(r)) * unsigned(nh) * kDim + head;
#pragma unroll
      for (int k = 0; k < kSpans / 2; ++k) {
        float v[2][2];
        float top = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            v[u][half] = row.value(2 * k + u, half, j, inv, gates);
            top = fmaxf(top, fabsf(v[u][half]));
          }
        top = max_over_heads_lanes(top);
        if (!ok) continue;
        const float scale = top / 127.f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t b0 = uint8_t(int8_t(q8_of(v[u][0], scale))), b1 = uint8_t(int8_t(q8_of(v[u][1], scale)));
          *reinterpret_cast<uint16_t*>(q8.q8 + at + 16 * (2 * k + u) + 2 * g) = uint16_t(b0 | (b1 << 8));
        }
        if (g == 0) q8.q8_d[at / 32 + k] = scale;
      }
    } else {
      float* const to = out + (size_t(unsigned(r)) * unsigned(nh) + unsigned(h)) * kDim;
#pragma unroll
      for (int i = 0; i < kSpans; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half)
          to[16 * i + 2 * g + half] = row.value(i, half, j, inv, gates);
    }
  }
}

// Never launched from code below sm_90 (union_loaded): a trap there.
template <bool Q8>
__global__ void __launch_bounds__(kThreads, 2) k_qsa_attend_prefill_union(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, int first, int n, const DevParams* p, Out q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  __trap();
#else
  __shared__ __align__(16) Shared sm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const Cells cells{kv, far, group_to_slot, nkv, int(blockIdx.y)};
  {
    const int base = p->position, G = nh / nkv;
    // Blocks lie at multiples of 8 positions, so the launch's first may start before it.
    const int pos0 = (base + first) / kRows * kRows + int(blockIdx.x) * kRows;
    start_rows(sm, ix, selected, base, pos0, first, n);
    const int r = pos0 - base + warp;
    const bool ok = r >= first && r - first < n && (lane >> 2) < G;
    load_query(sm, q + (size_t(ok ? r : 0) * nh + cells.kvh * G + (ok ? lane >> 2 : 0)) * kDim + 4 * (lane & 3), ok);
  }

  Union groups{sm};
  Row row;
  groups.make_through(1);
  __syncthreads();
  if (warp < 2 && groups.exists(warp)) {
    Key key;
    key.find(sm, groups, warp, group_to_slot);
    key.publish(sm, warp, cells);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  copy_tile(sm, groups, 0, false, 0, cells);
  copy_tile(sm, groups, 0, true, 1, cells);

  // Iteration T: tile T's cells in slot T & 3, its K in buffer kb and its V in kb + 1 (mod 3), both issued an
  // iteration ago (K before V); T + 1's cells published.  The top barrier (K(T) landed) frees T - 1's V buffer for
  // K(T + 1); the middle one (V(T) landed) frees K(T)'s for V(T + 1).  T + 2 is resolved by warp T % 8 and published
  // by the next top barrier.
  int kb = 0;
  for (int T = 0; groups.exists(T); ++T) {
    const int vb = kb == 2 ? 0 : kb + 1, nb = kb == 0 ? 2 : kb - 1;
    groups.make_through(T + 2);
    cp_async_wait<1>();  // K(T) landed; V(T) may still be in flight
    __syncthreads();
    copy_tile(sm, groups, T + 1, false, nb, cells);
    const bool resolver = warp == (T & (kRows - 1)) && groups.exists(T + 2);
    Key key;
    if (resolver) key.find(sm, groups, T + 2, group_to_slot);
    // A row that reads none of the tile's keys skips it: its sums would come out unchanged bit for bit (alpha 1, p 0,
    // out + 0), and the warp is its row.
    const int slot = T & 3;
    const bool reads = __any_sync(kLanes, (sm.key_rows[slot][lane] >> warp) & 1u);
    float s[kHalves][4];
#pragma unroll
    for (int m = 0; m < kHalves; ++m) s[m][0] = s[m][1] = s[m][2] = s[m][3] = 0.f;
    if (reads) Row::score(sm, kb, s);
    if (resolver) key.publish(sm, T + 2, cells);
    Weights w;
    if (reads) w = row.softmax(sm, slot, s);
    cp_async_wait<1>();  // V(T) landed; K(T + 1) may still be in flight
    __syncthreads();     // and every warp's reads of K(T) are done
    copy_tile(sm, groups, T + 1, true, kb, cells);
    if (reads) row.add_values(sm, vb, w);
    kb = nb;
  }
  row.sum[0] = sum_over_heads_lanes(row.sum[0]);
  row.sum[1] = sum_over_heads_lanes(row.sum[1]);
  // The row, its heads and their gate, from the block's indices read again (not held over the loop).
  const int r = sm.pos0 - sm.base + warp;
  if (r < first || r - first >= n) return;
  store<Q8>(row, r, read_ctaid_y(), nh, nkv, gate, ld, out, q8);
#endif
}

// Whether the loaded code is the kernel's (sm_90's or later).  Queried once (single-GPU backend).
bool union_loaded() {
  static const bool loaded = [] {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, k_qsa_attend_prefill_union<true>) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return fa.ptxVersion >= 90;
  }();
  return loaded;
}

}  // namespace

bool qsa_attend_union(const QsaAttendCall& c, const Out& q8) {
  const QsaHeads& h = c.h;
  if (h.hd != kDim || h.kv.format() != kv_storage::KvFormat::fp8 || h.nh > 8 * h.nkv || c.ix.group != kGroup ||
      c.host.exact.host_store || !opts(c.L).qsa_union || !union_loaded())
    return false;
  // The blocks of n rows from any position (one of them may hold none: only the device knows where they start).
  const dim3 grid(ceil_div(c.n + kRows - 1, kRows), h.nkv);
  launch_dependent_if(false, q8.q8 ? k_qsa_attend_prefill_union<true> : k_qsa_attend_prefill_union<false>, grid,
                      dim3(kThreads), 0, -1, c.L.st, c.ix, c.selected, h.q, h.kv, c.host.map, c.host.spill, h.nh, h.nkv,
                      h.gate, h.ld_gate, h.out, c.first, c.n, c.p, q8);
  return true;
}

}  // namespace flyx::cuda
