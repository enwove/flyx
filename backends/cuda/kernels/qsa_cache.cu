// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A QSA layer's K/V in host memory, read by selection (kernels.cuh: QsaCache).  The layer writes its positions to the
// device cells (positions below sink in place, the others in a ring); qsa_flush copies them to host memory once they
// are final.  A tile's selected groups that are neither below sink nor in the ring's window come from host memory into
// slots of the cache before its attention reads them: a slot this tile reads stays, the others go round a hand (and,
// with `protect`, a slot read in the last `protect` tiles is passed over once round).  A group no slot is left for
// (a tile's groups outnumbering the slots) comes into the session's spill cells for this tile alone (map: -2 - its
// first cell there).  Which cells hold a group changes no value: the attention reads the same bytes.
#include <climits>

#include <cuda_fp8.h>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kStampFree = INT_MIN / 2;  // a slot no tile has read (now - kStampFree never overflows)

// The orthonormal Walsh-Hadamard transform of a row of 32 E values held E a lane (value i * 32 + lane in x[i]): its
// own inverse, and it keeps every inner product (<Hq, Hk> = <q, k>).
template <int E>
__device__ void walsh_hadamard(float (&x)[E], int lane) {
#pragma unroll
  for (int b = 1; b < 32; b <<= 1)
#pragma unroll
    for (int i = 0; i < E; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, x[i], b);
      x[i] = (lane & b) ? o - x[i] : x[i] + o;
    }
#pragma unroll
  for (int s = 1; s < E; s <<= 1)
#pragma unroll
    for (int i = 0; i < E; ++i)
      if (!(i & s)) {
        const float u = x[i], w = x[i + s];
        x[i] = u + w, x[i + s] = u - w;
      }
  const float scale = rsqrtf(32.f * E);
#pragma unroll
  for (int i = 0; i < E; ++i) x[i] *= scale;
}

__device__ float warp_max_abs(float v) {
  v = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// The nearest E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives; ties to the even code).
__device__ float e2m1_nearest(float v) {
  const float a = fabsf(v);
  const float m = a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f : a < 1.75f ? 1.5f
                : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
  return copysignf(m, v);
}

// A row as a store of `mode` (QsaCache::host_store) would give it back, each block of 32 values a lane's x[i] across
// the warp.  sym4: amax / 7 a block, the nearest code.  q4_0: ggml's Q4_0 (d = the block's value of largest magnitude
// / -8, codes trunc(x / d + 8.5) in [0, 15], decoded (code - 8) d with d in binary16) of the row's Walsh-Hadamard
// transform, transformed back (the stored codes then score a transformed query exactly so).  k8v4: K in 8 bits, 64
// values a binary16 scale (amax / 127, the nearest code), not transformed; V as q4_0.  nvfp4: 16 values an E4M3 scale
// (amax / 6, at least 2^-9) and E2M1 codes, K transformed, V not.
template <int E>
__device__ void store_round(float (&x)[E], int mode, bool v_part, int lane) {
  const bool q4 = mode == kQsaStoreQ4_0 || (mode == kQsaStoreK8V4 && v_part);
  const bool turn = q4 || (mode == kQsaStoreNvfp4 && !v_part);
  if (turn) walsh_hadamard<E>(x, lane);
  if (mode == kQsaStoreSym4) {
#pragma unroll
    for (int i = 0; i < E; ++i) {
      const float q = warp_max_abs(x[i]) / 7.f;
      x[i] = q > 0.f ? rintf(x[i] / q) * q : 0.f;
    }
  } else if (q4) {
#pragma unroll
    for (int i = 0; i < E; ++i) {
      float big = fabsf(x[i]), value = x[i];  // the largest magnitude's value; between equal magnitudes the larger
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float b = __shfl_xor_sync(0xffffffffu, big, o), v = __shfl_xor_sync(0xffffffffu, value, o);
        if (b > big || (b == big && v > value)) big = b, value = v;
      }
      const float d = value / -8.f, id = d != 0.f ? 1.f / d : 0.f;
      const int code = min(15, max(0, __float2int_rz(x[i] * id + 8.5f)));
      x[i] = float(code - 8) * __half2float(__float2half_rn(d));
    }
  } else if (mode == kQsaStoreK8V4) {  // K: 64 values (two of a lane's blocks) a scale
#pragma unroll
    for (int i = 0; i < E; i += 2) {
      const float second = i + 1 < E ? x[i + 1] : 0.f;
      const float s = __half2float(__float2half_rn(fmaxf(warp_max_abs(x[i]), warp_max_abs(second)) / 127.f));
#pragma unroll
      for (int k = i; k < i + 2 && k < E; ++k) x[k] = s > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(x[k] / s))) * s : 0.f;
    }
  } else if (mode == kQsaStoreNvfp4) {  // a block of 16: half a warp's lanes
#pragma unroll
    for (int i = 0; i < E; ++i) {
      float amax = fabsf(x[i]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
      const float s = e4m3_to_float(__nv_cvt_float_to_fp8(fmaxf(amax, 6.f / 512.f) / 6.f, __NV_SATFINITE, __NV_E4M3));
      x[i] = e2m1_nearest(fminf(6.f, fmaxf(-6.f, x[i] / s))) * s;
    }
  }
  if (turn) walsh_hadamard<E>(x, lane);
}

// Position-only host store rule: round the pass's rows with logical position >= c.sink in place in their device cells
// (kv.slot_of(P->position + r)), leaving positions < c.sink exact.  Every subsequent read (this pass, ring window,
// host flush, cache slot, spill) sees the same values for a given position.  A warp a row (a row's K or V of a head).
template <int E>
__global__ void k_qsa_round_rows(QsaCache c, KvRef kv, const DevParams* P, int rows, const TreeRows* tree) {
  const bool fp8 = kv.ks != nullptr;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31, base = P->position;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32, total = size_t(rows) * c.nkv * 2;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = int(idx % 2), head = int(idx / 2 % c.nkv), r = int(idx / 2 / c.nkv);
    if (base + tree_depth(tree, r) < c.sink) continue;
    const size_t cell = size_t(kv.slot_of(base + r)) * c.nkv + head, at = cell * hd;
    const float rs = fp8 ? (v_part ? kv.vs : kv.ks)[cell] : 1.f;
    float x[E];
#pragma unroll
    for (int i = 0; i < E; ++i)
      x[i] = fp8 ? e4m3_to_float(static_cast<const uint8_t*>(v_part ? kv.v : kv.k)[at + i * 32 + lane]) * rs
                 : __half2float(static_cast<const kv16*>(v_part ? kv.v : kv.k)[at + i * 32 + lane]);
    store_round<E>(x, c.host_store, v_part, lane);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      if (fp8)
        static_cast<uint8_t*>(v_part ? kv.v : kv.k)[at + i * 32 + lane] =
            rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
      else
        static_cast<kv16*>(v_part ? kv.v : kv.k)[at + i * 32 + lane] = __float2half_rn(x[i]);
    }
  }
}

// Positions [lo, hi) between their device cells and host memory, 16 bytes a thread; FP8 scales a float a thread.
__device__ void copy_positions(const QsaCache& c, const KvRef& kv, int lo, int hi, bool to_host) {
  if (hi <= lo) return;
  const int words = c.row / 16;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  const size_t n = size_t(hi - lo) * words;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += stride) {
    const int p = lo + int(i / words), w = int(i % words);
    const size_t d = size_t(kv.slot_of(p)) * words + w, h = size_t(p) * words + w;
    uint4* dk = static_cast<uint4*>(kv.k) + d;
    uint4* dv = static_cast<uint4*>(kv.v) + d;
    uint4* hk = static_cast<uint4*>(c.host_k) + h;
    uint4* hv = static_cast<uint4*>(c.host_v) + h;
    if (to_host) *hk = *dk, *hv = *dv;
    else *dk = *hk, *dv = *hv;
  }
  if (!c.host_ks) return;
  const size_t ns = size_t(hi - lo) * c.nkv;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < ns; i += stride) {
    const int p = lo + int(i / c.nkv), head = int(i % c.nkv);
    const size_t d = size_t(kv.slot_of(p)) * c.nkv + head, h = size_t(p) * c.nkv + head;
    if (to_host) c.host_ks[h] = kv.ks[d], c.host_vs[h] = kv.vs[d];
    else kv.ks[d] = c.host_ks[h], kv.vs[d] = c.host_vs[h];
  }
}

// The cached groups from position `from` on forgotten (their positions are written again).
__device__ void forget_from(const QsaCache& c, int from) {
  const int stride = gridDim.x * blockDim.x;
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < c.slots; s += stride) {
    const int g = c.owner[s];
    if (g >= 0 && (g + 1) * c.group > from) {
      c.map[g] = -1;
      c.owner[s] = -1;
      c.stamp[s] = kStampFree;
    }
  }
}

// The last block of a grid to get here, once every block has passed its reads of the control block.
__device__ bool last_block(const QsaCache& c) {
  __syncthreads();
  __shared__ bool last;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&c.ctl->done, 1) == int(gridDim.x) - 1;
  }
  __syncthreads();
  return last;
}

__global__ void k_qsa_flush(QsaCache c, KvRef kv, const DevParams* P, int add, int coming) {
  const int base = P->position, hi = base + add, old = c.ctl->host_hi, lo = min(old, base);
  if (old > base) forget_from(c, base);
  copy_positions(c, kv, lo, hi, true);
  host_writes_done();  // host memory a later kernel reads (qsa_prepare's fetch)
  if (last_block(c) && threadIdx.x == 0) {
    c.ctl->host_hi = hi + coming;
    c.ctl->flushed += unsigned(max(0, hi - lo) + coming);
    c.ctl->done = 0;
  }
}

__global__ void k_qsa_sync(QsaCache c, KvRef kv, int committed, int pos) {
  const int old = c.ctl->host_hi;
  copy_positions(c, kv, old, committed, true);
  forget_from(c, min(committed, pos));
  host_writes_done();
  if (last_block(c) && threadIdx.x == 0) {
    c.ctl->host_hi = pos;
    c.ctl->done = 0;
  }
}

// A block a row of the tile: its selected groups found (their slots stamped: kept this tile) or claimed as misses.
__global__ void k_qsa_mark(QsaCache c, const int* selected, int first, int reach, const DevParams* P,
                           const TreeRows* tree) {
  const int r = first + blockIdx.x, base = P->position;
  if ((base + tree_depth(tree, r) + 1) / c.group <= c.keep) return;  // it reads every position: none selected
  const int ring_lo = max(c.sink, base - c.ring_window(reach)), now = c.ctl->now;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    c.ctl->round = reach <= c.wide_rows;
    if (reach <= c.wide_rows) ++c.ctl->round_tiles;
    else ++c.ctl->prompt_tiles, c.ctl->prompt_rows += gridDim.x;
  }
  if (c.trace && blockIdx.x == 0) {  // qsa_trace: the tile's first row
    int* t = c.trace + size_t((now - 1) % c.trace_cap) * (c.keep + 1);
    if (threadIdx.x == 0) t[0] = base + tree_depth(tree, r);
    for (int k = threadIdx.x; k < c.keep; k += blockDim.x) t[1 + k] = selected[k];
  }
  __shared__ unsigned reuse[kQsaReuseBuckets + 1];  // the last one: cold
  for (int b = threadIdx.x; b <= kQsaReuseBuckets; b += blockDim.x) reuse[b] = 0;
  __syncthreads();
  const bool round = reach <= c.wide_rows;
  unsigned hits = 0;
  for (int k = threadIdx.x; k < c.keep; k += blockDim.x) {
    const int g = selected[size_t(blockIdx.x) * c.keep + k];
    if ((g + 1) * c.group <= c.sink || g * c.group >= ring_lo) continue;
    if (const int before = c.last ? atomicExch(c.last + g, now) : now; before != now)  // once a tile
      atomicAdd(reuse + (before ? min(31 - __clz(now - before), kQsaReuseBuckets - 1) : kQsaReuseBuckets), 1u);
    const int m = c.map[g];
    if (m >= 0) hits += atomicExch(c.stamp + (m - c.sink) / c.group, now) != now;  // a group once a tile
    else if (m == -1 && atomicCAS(c.map + g, -1, -2) == -1) c.misses[atomicAdd(&c.ctl->n_miss, 1)] = g;
  }
  hits = block_sum(float(hits));  // its barriers order reuse[]'s adds before the reads below
  if (threadIdx.x == 0 && hits) atomicAdd(&c.ctl->hits, (unsigned long long)hits);
  for (int b = threadIdx.x; b <= kQsaReuseBuckets; b += blockDim.x)
    if (reuse[b]) {
      unsigned long long* to = round ? (b < kQsaReuseBuckets ? c.ctl->reuse + b : &c.ctl->reuse_cold)
                                     : (b < kQsaReuseBuckets ? c.ctl->prompt_reuse + b : &c.ctl->prompt_cold);
      atomicAdd(to, (unsigned long long)reuse[b]);
      atomicAdd(round ? &c.ctl->reuse_n : &c.ctl->prompt_n, (unsigned long long)reuse[b]);
    }
}

constexpr int kPlaceThreads = 1024;

// One block: the slots round the hand from where it stopped that this tile does not read (with protect, first those
// not read in the last protect tiles), in the hand's order, one for each missed group while they last; the hand stops
// past the last slot taken.  The groups left come into spill.  Each pass over the slots finds a chunk's free ones at
// once (a ballot a warp, a scan of the warps), so no thread waits on another's claim.
__global__ void __launch_bounds__(kPlaceThreads) k_qsa_place(QsaCache c) {
  __shared__ int warps[kPlaceThreads / 32], found, scanned;
  const int n = c.ctl->n_miss, now = c.ctl->now, round = c.ctl->round, start = c.ctl->hand;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) found = 0, scanned = 0;
  __syncthreads();
  for (int strict = c.protect > 0 ? 1 : 0; strict >= 0; --strict) {
    for (int at = 0; at < c.slots && found < n; at += kPlaceThreads) {
      const int k = at + int(threadIdx.x), s = (start + k) % c.slots;
      const int stamp = k < c.slots ? c.stamp[s] : now;
      const bool free = stamp != now && (!strict || now - stamp >= c.protect);
      const unsigned mask = __ballot_sync(0xffffffffu, free);
      if (lane == 0) warps[warp] = __popc(mask);
      __syncthreads();
      if (warp == 0) {  // an exclusive scan of the warps' counts
        int v = lane < kPlaceThreads / 32 ? warps[lane] : 0;
        const int own = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int u = __shfl_up_sync(0xffffffffu, v, o);
          if (lane >= o) v += u;
        }
        if (lane < kPlaceThreads / 32) warps[lane] = v - own;
      }
      __syncthreads();
      const int i = found + warps[warp] + __popc(mask & ((1u << lane) - 1));
      if (free && i < n) {
        const int g = c.misses[i], old = c.owner[s];
        if (old >= 0) c.map[old] = -1;
        c.owner[s] = g;
        c.stamp[s] = now;
        c.placed[i] = s;
        c.map[g] = c.sink + s * c.group;
        atomicMax(&scanned, k + 1);
      }
      __syncthreads();
      if (threadIdx.x == kPlaceThreads - 1) found = min(n, i + int(free));
      __syncthreads();
    }
  }
  for (int i = found + int(threadIdx.x); i < n; i += kPlaceThreads) {  // the rest into spill
    const int g = c.misses[i], at = i - found;
    c.placed[i] = -2 - at;
    c.map[g] = -2 - at * c.group;
  }
  if (threadIdx.x == 0) {
    c.ctl->hand = (start + scanned) % c.slots;
    c.ctl->n_spill = n - found;
    c.ctl->missed += unsigned(n);
    c.ctl->overflow += unsigned(n - found);
    if (round) c.ctl->round_missed += unsigned(n), c.ctl->round_overflow += unsigned(n - found);
  }
}

__global__ void k_qsa_fetch(QsaCache c, KvRef kv) {
  const int n = c.ctl->n_miss, words = c.row / 16, per = c.group * words;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size_t(n) * per; i += stride) {
    const int m = int(i / per), rest = int(i % per), j = rest / words, w = rest % words, at = c.placed[m];
    const KvRef& to = at >= 0 ? kv : c.spill;
    const size_t pos = size_t(c.misses[m]) * c.group + j;
    const size_t cell = (at >= 0 ? size_t(c.sink) + size_t(at) * c.group : size_t(-2 - at) * c.group) + j;
    static_cast<uint4*>(to.k)[cell * words + w] = static_cast<const uint4*>(c.host_k)[pos * words + w];
    static_cast<uint4*>(to.v)[cell * words + w] = static_cast<const uint4*>(c.host_v)[pos * words + w];
  }
  if (!c.host_ks) return;
  const int sper = c.group * c.nkv;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size_t(n) * sper; i += stride) {
    const int m = int(i / sper), rest = int(i % sper), at = c.placed[m];
    const KvRef& to = at >= 0 ? kv : c.spill;
    const size_t pos = size_t(c.misses[m]) * c.group * c.nkv + rest;
    const size_t cell = (at >= 0 ? size_t(c.sink) + size_t(at) * c.group : size_t(-2 - at) * c.group) * c.nkv + rest;
    to.ks[cell] = c.host_ks[pos];
    to.vs[cell] = c.host_vs[pos];
  }
}

// Before a tile: the last tile's groups in spill forgotten, its misses cleared, the next tile's number.
__global__ void k_qsa_begin(QsaCache c) {
  const int n = c.ctl->n_miss;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    if (c.placed[i] < 0) c.map[c.misses[i]] = -1;
  if (last_block(c) && threadIdx.x == 0) {
    c.ctl->n_miss = 0;
    c.ctl->n_spill = 0;
    ++c.ctl->now;
    c.ctl->done = 0;
  }
}

__global__ void k_qsa_init(QsaCache c, int groups) {
  const int stride = gridDim.x * blockDim.x;
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += stride) {
    c.map[g] = (g + 1) * c.group <= c.sink ? g * c.group : -1;
    if (c.last) c.last[g] = 0;
  }
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < c.slots; s += stride) {
    c.owner[s] = -1;
    c.stamp[s] = kStampFree;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) *c.ctl = QsaCtl{};
}

__global__ void k_qsa_stage_map(int* map, int sink, int groups, int group) {
  const int stride = gridDim.x * blockDim.x;
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += stride)
    map[g] = (g + 1) * group <= sink ? g * group : -2 - (g * group - sink);
}

int blocks_for(size_t work) { return int(std::min<size_t>(std::max<size_t>((work + kThreads - 1) / kThreads, 1), 512)); }

}  // namespace

void qsa_round_rows(const QsaCache& c, const KvRef& kv, const DevParams* p, int rows, const TreeRows* tree,
                    cudaStream_t st) {
  if (rows <= 0 || !c.host_store) return;
  const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
  const size_t warps = size_t(rows) * c.nkv * 2;
  const int blocks = int(std::min<size_t>(std::max<size_t>((warps * 32 + kThreads - 1) / kThreads, 1), 128));
  if (hd == 256) k_qsa_round_rows<8><<<blocks, kThreads, 0, st>>>(c, kv, p, rows, tree);
  else if (hd == 128) k_qsa_round_rows<4><<<blocks, kThreads, 0, st>>>(c, kv, p, rows, tree);
  else if (hd == 64) k_qsa_round_rows<2><<<blocks, kThreads, 0, st>>>(c, kv, p, rows, tree);
  else k_qsa_round_rows<1><<<blocks, kThreads, 0, st>>>(c, kv, p, rows, tree);
}

void qsa_flush(const QsaCache& c, const KvRef& kv, const DevParams* p, int add, int coming, cudaStream_t st) {
  // Enough threads for a pass's rows (a round's, or a prompt pass's add); more positions take a thread in turn.
  const size_t rows = size_t(std::max(add, FLYX_MAX_ROWS));
  k_qsa_flush<<<blocks_for(rows * size_t(c.row / 16)), kThreads, 0, st>>>(c, kv, p, add, coming);
}

void qsa_prepare(const QsaCache& c, const int* selected, int first, int n, int reach, const KvRef& kv,
                 const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  k_qsa_begin<<<ceil_div(kQsaCacheTile * c.keep, kThreads), kThreads, 0, st>>>(c);
  k_qsa_mark<<<n, kThreads, 0, st>>>(c, selected, first, reach, p, tree);
  k_qsa_place<<<1, kPlaceThreads, 0, st>>>(c);
  k_qsa_fetch<<<blocks_for(size_t(n) * c.keep * c.group * (c.row / 16)), kThreads, 0, st>>>(c, kv);
}

void qsa_sync(const QsaCache& c, const KvRef& kv, int committed, int pos, cudaStream_t st) {
  k_qsa_sync<<<blocks_for(std::max<size_t>(size_t(c.slots), size_t(FLYX_MAX_WIDE_ROWS) * (c.row / 16))), kThreads,
               0, st>>>(c, kv, committed, pos);
}

void qsa_init(const QsaCache& c, int groups, cudaStream_t st) {
  k_qsa_init<<<blocks_for(size_t(std::max(groups, c.slots))), kThreads, 0, st>>>(c, groups);
}

void qsa_stage_map(int* map, int sink, int base, int group, cudaStream_t st) {
  if (!map || base <= 0 || group <= 0) return;
  const int groups = (base + group - 1) / group;
  k_qsa_stage_map<<<blocks_for(size_t(groups)), kThreads, 0, st>>>(map, sink, groups, group);
}

}  // namespace flyx::cuda
