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
#include "backends/cuda/kernels/qsa_store.cuh"

namespace flyx::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kStampFree = INT_MIN / 2;  // a slot no tile has read (now - kStampFree never overflows)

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

// Encode positions [max(lo, c.sink), hi) from device cells into packed host storage (q4_0 / k8v4).
// For k8v4 + fp8, K is copied as native FP8 E4M3 (zero extra quantization error, smaller than INT8).
template <int E>
__device__ void copy_positions_packed(const QsaCache& c, const KvRef& kv, int lo, int hi) {
  lo = max(lo, c.sink);
  if (hi <= lo) return;
  const bool fp8 = kv.ks != nullptr;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(hi - lo) * c.nkv * 2;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = int(idx % 2);
    const size_t t0 = idx / 2;
    const int head = int(t0 % c.nkv);
    const int p = lo + int(t0 / c.nkv);
    const size_t src_row = size_t(kv.slot_of(p));
    const size_t src_cell = src_row * c.nkv + head;
    const size_t src_at = src_cell * hd;
    const size_t row_bytes = size_t(v_part ? c.host_v_row : c.host_k_row);
    const size_t head_bytes = row_bytes / size_t(c.nkv);
    uint8_t* dst = static_cast<uint8_t*>(v_part ? c.host_v : c.host_k) + size_t(p) * row_bytes + size_t(head) * head_bytes;
    if (fp8 && lane == 0) (v_part ? c.host_vs : c.host_ks)[size_t(p) * c.nkv + head] = (v_part ? kv.vs : kv.ks)[src_cell];
    if (c.host_store == kQsaStoreK8V4 && !v_part && fp8) {
      const uint8_t* src_k = static_cast<const uint8_t*>(kv.k) + src_at;
#pragma unroll
      for (int i = 0; i < E; ++i) dst[i * 32 + lane] = src_k[i * 32 + lane];
      continue;
    }
    const float rs = fp8 ? (v_part ? kv.vs : kv.ks)[src_cell] : 1.f;
    const void* src_ptr = v_part ? kv.v : kv.k;
    float x[E];
#pragma unroll
    for (int i = 0; i < E; ++i)
      x[i] = fp8 ? __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane]), rs)
                 : __half2float(static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane]);
    if (c.host_store == kQsaStoreQ4_0 || v_part) qsa_pack_q4<E>(x, dst, lane);
    else qsa_pack_k8<E>(x, dst, lane);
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

template <int E>
__global__ void k_qsa_flush_packed(QsaCache c, KvRef kv, const DevParams* P, int add, int coming) {
  const int base = P->position, hi = base + add, old = c.ctl->host_hi, lo = min(old, base);
  if (old > base) forget_from(c, base);
  copy_positions_packed<E>(c, kv, lo, hi);
  host_writes_done();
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

template <int E>
__global__ void k_qsa_sync_packed(QsaCache c, KvRef kv, int committed, int pos) {
  const int old = c.ctl->host_hi;
  copy_positions_packed<E>(c, kv, old, committed);
  forget_from(c, min(committed, pos));
  host_writes_done();
  if (last_block(c) && threadIdx.x == 0) {
    c.ctl->host_hi = pos;
    c.ctl->done = 0;
  }
}

// Encode exact GPU ring rows [max(pos_lo, c.sink), pos_hi) into contiguous device staging buffers (enc_k, enc_v)
// for async D2H DMA on qsa_side.st.  Skips K when k8v4 + fp8 (K is DMA'd directly from kv.k).
template <int E>
__global__ void k_qsa_encode(QsaCache c, KvRef kv, void* enc_k, void* enc_v, int pos_lo, int pos_hi) {
  const int lo = max(pos_lo, c.sink);
  const int count = pos_hi - lo;
  if (count <= 0) return;
  const bool fp8 = kv.ks != nullptr;
  const bool skip_k = c.host_store == kQsaStoreK8V4 && fp8;
  const int parts = skip_k ? 1 : 2;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(count) * c.nkv * parts;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = skip_k ? 1 : int(idx % 2);
    const size_t t0 = skip_k ? idx : idx / 2;
    const int head = int(t0 % c.nkv);
    const int row_i = int(t0 / c.nkv);
    const int p = lo + row_i;
    const size_t src_row = size_t(kv.slot_of(p));
    const size_t src_cell = src_row * c.nkv + head;
    const size_t src_at = src_cell * hd;
    const size_t row_bytes = size_t(v_part ? c.host_v_row : c.host_k_row);
    const size_t head_bytes = row_bytes / size_t(c.nkv);
    uint8_t* dst = static_cast<uint8_t*>(v_part ? enc_v : enc_k) + size_t(row_i) * row_bytes + size_t(head) * head_bytes;
    const float rs = fp8 ? (v_part ? kv.vs : kv.ks)[src_cell] : 1.f;
    const void* src_ptr = v_part ? kv.v : kv.k;
    float x[E];
#pragma unroll
    for (int i = 0; i < E; ++i)
      x[i] = fp8 ? __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane]), rs)
                 : __half2float(static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane]);
    if (c.host_store == kQsaStoreQ4_0 || v_part) qsa_pack_q4<E>(x, dst, lane);
    else qsa_pack_k8<E>(x, dst, lane);
  }
}

// A block a row of the tile: its selected groups found (their slots stamped: kept this tile) or claimed as misses.
__global__ void k_qsa_mark(QsaCache c, const int* selected, int first, int reach, const DevParams* P,
                           const TreeRows* tree) {
  const int r = first + blockIdx.x, base = P->position;
  const int q = base + tree_depth(tree, r);
  if ((q + 1) / c.group <= c.keep) return;  // it reads every position: none selected
  const int now = c.ctl->now;
  const int cutoff = c.host_store ? (q - c.exact_window) : max(c.sink, base - c.ring_window(reach));
  const int cache_hi = c.host_store ? max(base, c.ctl->host_hi) : INT_MAX;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    c.ctl->round = reach <= c.wide_rows;
    if (reach <= c.wide_rows) ++c.ctl->round_tiles;
    else ++c.ctl->prompt_tiles, c.ctl->prompt_rows += gridDim.x;
  }
  if (c.trace && blockIdx.x == 0) {  // qsa_trace: the tile's first row
    int* t = c.trace + size_t((now - 1) % c.trace_cap) * (c.keep + 1);
    if (threadIdx.x == 0) t[0] = q;
    for (int k = threadIdx.x; k < c.keep; k += blockDim.x) t[1 + k] = selected[k];
  }
  __shared__ unsigned reuse[kQsaReuseBuckets + 1];  // the last one: cold
  for (int b = threadIdx.x; b <= kQsaReuseBuckets; b += blockDim.x) reuse[b] = 0;
  __syncthreads();
  const bool round = reach <= c.wide_rows;
  unsigned hits = 0;
  for (int k = threadIdx.x; k < c.keep; k += blockDim.x) {
    const int g = selected[size_t(blockIdx.x) * c.keep + k];
    if ((g + 1) * c.group <= c.sink || g * c.group >= cutoff || (g + 1) * c.group > cache_hi) continue;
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

// Fetch missed groups into cache slots / spill cells while applying qsa_store_round for emulated modes (sym4 / nvfp4).
// Committed positions (< P->position) are read from exact host memory; same-pass prefill positions (>= P->position)
// are read directly from the exact GPU ring kv.slot_of(pos) so concurrent async D2H DMA on qsa_side never races.
template <int E>
__global__ void k_qsa_fetch_store(QsaCache c, KvRef kv, const DevParams* P) {
  const int n = c.ctl->n_miss;
  if (n <= 0) return;
  const bool fp8 = kv.ks != nullptr;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31, base = P->position;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(n) * c.group * c.nkv * 2;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = int(idx % 2);
    const size_t t0 = idx / 2;
    const int head = int(t0 % c.nkv);
    const size_t t1 = t0 / c.nkv;
    const int j = int(t1 % c.group);
    const int m = int(t1 / c.group);
    const int at = c.placed[m];
    const KvRef& to = at >= 0 ? kv : c.spill;
    const int pos = c.misses[m] * c.group + j;
    const size_t dst_row = (at >= 0 ? size_t(c.sink) + size_t(at) * c.group : size_t(-2 - at) * c.group) + j;
    const size_t dst_cell = dst_row * c.nkv + head;
    const size_t dst_at = dst_cell * hd;
    const bool from_dev = pos >= base;
    const size_t src_row = from_dev ? size_t(kv.slot_of(pos)) : size_t(pos);
    const size_t src_cell = src_row * c.nkv + head;
    const size_t src_at = src_cell * hd;
    const void* src_ptr = from_dev ? (v_part ? kv.v : kv.k) : (v_part ? c.host_v : c.host_k);
    const float rs = fp8 ? (from_dev ? (v_part ? kv.vs : kv.ks) : (v_part ? c.host_vs : c.host_ks))[src_cell] : 1.f;
    if (fp8 && lane == 0) (v_part ? to.vs : to.ks)[dst_cell] = rs;
    if (pos < c.sink || (c.host_store == kQsaStoreK8V4 && !v_part && fp8)) {
#pragma unroll
      for (int i = 0; i < E; ++i) {
        if (fp8)
          static_cast<uint8_t*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
              static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane];
        else
          static_cast<kv16*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
              static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane];
      }
      continue;
    }
    float x[E];
#pragma unroll
    for (int i = 0; i < E; ++i)
      x[i] = fp8 ? __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane]), rs)
                 : __half2float(static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane]);
    qsa_store_round<E>(x, c.host_store, v_part, lane, fp8);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      if (fp8)
        static_cast<uint8_t*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
            rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
      else
        static_cast<kv16*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] = __float2half_rn(x[i]);
    }
  }
}

// Fetch missed groups from packed host storage (q4_0 / k8v4) into cache slots / spill cells.
// Same-pass prefill positions (>= P->position) are read from the exact GPU ring and rounded with qsa_store_round
// (bit-identical to pack + unpack) so concurrent async D2H DMA on qsa_side never races.
template <int E>
__global__ void k_qsa_fetch_packed(QsaCache c, KvRef kv, const DevParams* P) {
  const int n = c.ctl->n_miss;
  if (n <= 0) return;
  const bool fp8 = kv.ks != nullptr;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31, base = P->position;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(n) * c.group * c.nkv * 2;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = int(idx % 2);
    const size_t t0 = idx / 2;
    const int head = int(t0 % c.nkv);
    const size_t t1 = t0 / c.nkv;
    const int j = int(t1 % c.group);
    const int m = int(t1 / c.group);
    const int at = c.placed[m];
    const KvRef& to = at >= 0 ? kv : c.spill;
    const int pos = c.misses[m] * c.group + j;
    const size_t dst_row = (at >= 0 ? size_t(c.sink) + size_t(at) * c.group : size_t(-2 - at) * c.group) + j;
    const size_t dst_cell = dst_row * c.nkv + head;
    const size_t dst_at = dst_cell * hd;
    if (pos < c.sink || pos >= base) {
      const size_t src_row = size_t(kv.slot_of(pos));
      const size_t src_cell = src_row * c.nkv + head;
      const size_t src_at = src_cell * hd;
      const void* src_ptr = v_part ? kv.v : kv.k;
      const float rs = fp8 ? (v_part ? kv.vs : kv.ks)[src_cell] : 1.f;
      if (fp8 && lane == 0) (v_part ? to.vs : to.ks)[dst_cell] = rs;
      if (pos < c.sink || (c.host_store == kQsaStoreK8V4 && !v_part && fp8)) {
#pragma unroll
        for (int i = 0; i < E; ++i) {
          if (fp8)
            static_cast<uint8_t*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
                static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane];
          else
            static_cast<kv16*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
                static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane];
        }
        continue;
      }
      float x[E];
#pragma unroll
      for (int i = 0; i < E; ++i)
        x[i] = fp8 ? __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane]), rs)
                   : __half2float(static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane]);
      qsa_store_round<E>(x, c.host_store, v_part, lane, fp8);
#pragma unroll
      for (int i = 0; i < E; ++i) {
        if (fp8)
          static_cast<uint8_t*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
              rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
        else
          static_cast<kv16*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] = __float2half_rn(x[i]);
      }
      continue;
    }
    const float rs = fp8 ? (v_part ? c.host_vs : c.host_ks)[size_t(pos) * c.nkv + head] : 1.f;
    if (fp8 && lane == 0) (v_part ? to.vs : to.ks)[dst_cell] = rs;
    const size_t row_bytes = size_t(v_part ? c.host_v_row : c.host_k_row);
    const size_t head_bytes = row_bytes / size_t(c.nkv);
    const uint8_t* src_blk =
        static_cast<const uint8_t*>(v_part ? c.host_v : c.host_k) + size_t(pos) * row_bytes + size_t(head) * head_bytes;
    if (c.host_store == kQsaStoreK8V4 && !v_part && fp8) {
#pragma unroll
      for (int i = 0; i < E; ++i) static_cast<uint8_t*>(to.k)[dst_at + i * 32 + lane] = src_blk[i * 32 + lane];
      continue;
    }
    float x[E];
    if (c.host_store == kQsaStoreQ4_0 || v_part) qsa_unpack_q4<E>(src_blk, x, lane);
    else qsa_unpack_k8<E>(src_blk, x, lane);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      if (fp8)
        static_cast<uint8_t*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] =
            rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
      else
        static_cast<kv16*>(v_part ? to.v : to.k)[dst_at + i * 32 + lane] = __float2half_rn(x[i]);
    }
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

template <int E>
__global__ void k_qsa_stage_round(QsaCache c, KvRef dst, KvRef src_kv, int pos_lo, int pos_hi, bool from_ring) {
  const int count = pos_hi - pos_lo;
  if (count <= 0) return;
  const bool fp8 = dst.ks != nullptr;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(count) * c.nkv * 2;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = int(idx % 2);
    const size_t t0 = idx / 2;
    const int head = int(t0 % c.nkv);
    const int pos = pos_lo + int(t0 / c.nkv);
    const size_t dst_row = size_t(pos - c.sink);
    const size_t dst_cell = dst_row * c.nkv + head;
    const size_t dst_at = dst_cell * hd;
    const size_t src_row = from_ring ? size_t(src_kv.slot_of(pos)) : dst_row;
    const size_t src_cell = src_row * c.nkv + head;
    const size_t src_at = src_cell * hd;
    const void* src_ptr = from_ring ? (v_part ? src_kv.v : src_kv.k) : (v_part ? dst.v : dst.k);
    const float rs = fp8 ? (from_ring ? (v_part ? src_kv.vs : src_kv.ks) : (v_part ? dst.vs : dst.ks))[src_cell] : 1.f;
    if (fp8 && from_ring && lane == 0) (v_part ? dst.vs : dst.ks)[dst_cell] = rs;
    if (c.host_store == kQsaStoreK8V4 && !v_part && fp8) {
      if (from_ring) {
#pragma unroll
        for (int i = 0; i < E; ++i)
          static_cast<uint8_t*>(dst.k)[dst_at + i * 32 + lane] =
              static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane];
      }
      continue;
    }
    float x[E];
#pragma unroll
    for (int i = 0; i < E; ++i)
      x[i] = fp8 ? __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(src_ptr)[src_at + i * 32 + lane]), rs)
                 : __half2float(static_cast<const kv16*>(src_ptr)[src_at + i * 32 + lane]);
    qsa_store_round<E>(x, c.host_store, v_part, lane, fp8);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      if (fp8)
        static_cast<uint8_t*>(v_part ? dst.v : dst.k)[dst_at + i * 32 + lane] =
            rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
      else
        static_cast<kv16*>(v_part ? dst.v : dst.k)[dst_at + i * 32 + lane] = __float2half_rn(x[i]);
    }
  }
}

template <int E>
__global__ void k_qsa_stage_decode(QsaCache c, KvRef dst, const void* src_k, const void* src_v, int dst_row_off,
                                   int count, bool skip_k) {
  if (count <= 0) return;
  const bool fp8 = dst.ks != nullptr;
  const int parts = skip_k ? 1 : 2;
  constexpr int hd = 32 * E;
  const int lane = threadIdx.x & 31;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  const size_t total = size_t(count) * c.nkv * parts;
  for (size_t idx = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; idx < total; idx += warps) {
    const int v_part = skip_k ? 1 : int(idx % 2);
    const size_t t0 = skip_k ? idx : idx / 2;
    const int head = int(t0 % c.nkv);
    const int row_i = int(t0 / c.nkv);
    const size_t dst_row = size_t(dst_row_off + row_i);
    const size_t dst_cell = dst_row * c.nkv + head;
    const size_t dst_at = dst_cell * hd;
    const float rs = fp8 ? (v_part ? dst.vs : dst.ks)[dst_cell] : 1.f;
    const size_t row_bytes = size_t(v_part ? c.host_v_row : c.host_k_row);
    const size_t head_bytes = row_bytes / size_t(c.nkv);
    const uint8_t* src_blk =
        static_cast<const uint8_t*>(v_part ? src_v : src_k) + size_t(row_i) * row_bytes + size_t(head) * head_bytes;
    float x[E];
    if (c.host_store == kQsaStoreQ4_0 || v_part) qsa_unpack_q4<E>(src_blk, x, lane);
    else qsa_unpack_k8<E>(src_blk, x, lane);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      if (fp8)
        static_cast<uint8_t*>(v_part ? dst.v : dst.k)[dst_at + i * 32 + lane] =
            rs > 0.f ? __nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3) : 0;
      else
        static_cast<kv16*>(v_part ? dst.v : dst.k)[dst_at + i * 32 + lane] = __float2half_rn(x[i]);
    }
  }
}

int blocks_for(size_t work) { return int(std::min<size_t>(std::max<size_t>((work + kThreads - 1) / kThreads, 1), 512)); }

// A warp a row of row_bytes bytes, read from host + rows[w] * row_bytes with its lanes on consecutive elements of
// lane_bytes (2: binary16, 1: FP8 and the packed stores: how the fetch kernels above read a position's K or V of one
// KV head), written to dst + w * row_bytes.
__global__ void k_qsa_fetch_probe(const uint8_t* host, uint8_t* dst, const int* rows, int n, int row_bytes,
                                  int lane_bytes) {
  const int lane = threadIdx.x & 31;
  const size_t warps = size_t(gridDim.x) * blockDim.x / 32;
  for (size_t w = (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / 32; w < size_t(n); w += warps) {
    const uint8_t* src = host + size_t(rows[w]) * row_bytes;
    uint8_t* out = dst + w * row_bytes;
    if (lane_bytes == 2) {
      for (int i = lane; i < row_bytes / 2; i += 32)
        reinterpret_cast<uint16_t*>(out)[i] = reinterpret_cast<const uint16_t*>(src)[i];
    } else {
      for (int i = lane; i < row_bytes; i += 32) out[i] = src[i];
    }
  }
}

}  // namespace

void qsa_fetch_probe(const void* host, void* dst, const int* rows, int n, int row_bytes, int lane_bytes,
                     cudaStream_t st) {
  if (n <= 0 || row_bytes <= 0) return;
  k_qsa_fetch_probe<<<blocks_for(size_t(n) * 32), kThreads, 0, st>>>(static_cast<const uint8_t*>(host),
                                                                      static_cast<uint8_t*>(dst), rows, n, row_bytes,
                                                                      lane_bytes);
}

void qsa_flush(const QsaCache& c, const KvRef& kv, const DevParams* p, int add, int coming, cudaStream_t st) {
  // Enough threads for a pass's rows (a round's, or a prompt pass's add); more positions take a thread in turn.
  const size_t rows = size_t(std::max(add, FLYX_MAX_ROWS));
  if (c.packed_host()) {
    const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
    const int blocks = blocks_for(rows * size_t(c.nkv) * 2 * 32);
    if (hd == 256) k_qsa_flush_packed<8><<<blocks, kThreads, 0, st>>>(c, kv, p, add, coming);
    else if (hd == 128) k_qsa_flush_packed<4><<<blocks, kThreads, 0, st>>>(c, kv, p, add, coming);
    else if (hd == 64) k_qsa_flush_packed<2><<<blocks, kThreads, 0, st>>>(c, kv, p, add, coming);
    else k_qsa_flush_packed<1><<<blocks, kThreads, 0, st>>>(c, kv, p, add, coming);
  } else {
    k_qsa_flush<<<blocks_for(rows * size_t(c.row / 16)), kThreads, 0, st>>>(c, kv, p, add, coming);
  }
}

void qsa_prepare(const QsaCache& c, const int* selected, int first, int n, int reach, const KvRef& kv,
                 const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  k_qsa_begin<<<ceil_div(kQsaCacheTile * c.keep, kThreads), kThreads, 0, st>>>(c);
  k_qsa_mark<<<n, kThreads, 0, st>>>(c, selected, first, reach, p, tree);
  k_qsa_place<<<1, kPlaceThreads, 0, st>>>(c);
  if (c.packed_host()) {
    const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
    const size_t warps = size_t(n) * c.keep * c.group * c.nkv * 2;
    const int blocks = blocks_for(warps * 32);
    if (hd == 256) k_qsa_fetch_packed<8><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else if (hd == 128) k_qsa_fetch_packed<4><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else if (hd == 64) k_qsa_fetch_packed<2><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else k_qsa_fetch_packed<1><<<blocks, kThreads, 0, st>>>(c, kv, p);
  } else if (c.host_store) {
    const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
    const size_t warps = size_t(n) * c.keep * c.group * c.nkv * 2;
    const int blocks = blocks_for(warps * 32);
    if (hd == 256) k_qsa_fetch_store<8><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else if (hd == 128) k_qsa_fetch_store<4><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else if (hd == 64) k_qsa_fetch_store<2><<<blocks, kThreads, 0, st>>>(c, kv, p);
    else k_qsa_fetch_store<1><<<blocks, kThreads, 0, st>>>(c, kv, p);
  } else {
    k_qsa_fetch<<<blocks_for(size_t(n) * c.keep * c.group * (c.row / 16)), kThreads, 0, st>>>(c, kv);
  }
}

void qsa_sync(const QsaCache& c, const KvRef& kv, int committed, int pos, cudaStream_t st) {
  if (c.packed_host()) {
    const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
    const int blocks =
        blocks_for(std::max<size_t>(size_t(c.slots), size_t(FLYX_MAX_WIDE_ROWS) * size_t(c.nkv) * 2 * 32));
    if (hd == 256) k_qsa_sync_packed<8><<<blocks, kThreads, 0, st>>>(c, kv, committed, pos);
    else if (hd == 128) k_qsa_sync_packed<4><<<blocks, kThreads, 0, st>>>(c, kv, committed, pos);
    else if (hd == 64) k_qsa_sync_packed<2><<<blocks, kThreads, 0, st>>>(c, kv, committed, pos);
    else k_qsa_sync_packed<1><<<blocks, kThreads, 0, st>>>(c, kv, committed, pos);
  } else {
    k_qsa_sync<<<blocks_for(std::max<size_t>(size_t(c.slots), size_t(FLYX_MAX_WIDE_ROWS) * (c.row / 16))), kThreads,
                 0, st>>>(c, kv, committed, pos);
  }
}

void qsa_init(const QsaCache& c, int groups, cudaStream_t st) {
  k_qsa_init<<<blocks_for(size_t(std::max(groups, c.slots))), kThreads, 0, st>>>(c, groups);
}

void qsa_stage_map(int* map, int sink, int base, int group, cudaStream_t st) {
  if (!map || base <= 0 || group <= 0) return;
  const int groups = (base + group - 1) / group;
  k_qsa_stage_map<<<blocks_for(size_t(groups)), kThreads, 0, st>>>(map, sink, groups, group);
}

void qsa_stage_round(const QsaCache& c, const KvRef& dst, const KvRef& src_kv, int pos_lo, int pos_hi, bool from_ring,
                     cudaStream_t st) {
  if (!c.host_store || pos_hi <= pos_lo) return;
  const int hd = c.row / c.nkv / (dst.ks ? 1 : 2);
  const size_t warps = size_t(pos_hi - pos_lo) * c.nkv * 2;
  const int blocks = blocks_for(warps * 32);
  if (hd == 256) k_qsa_stage_round<8><<<blocks, kThreads, 0, st>>>(c, dst, src_kv, pos_lo, pos_hi, from_ring);
  else if (hd == 128) k_qsa_stage_round<4><<<blocks, kThreads, 0, st>>>(c, dst, src_kv, pos_lo, pos_hi, from_ring);
  else if (hd == 64) k_qsa_stage_round<2><<<blocks, kThreads, 0, st>>>(c, dst, src_kv, pos_lo, pos_hi, from_ring);
  else k_qsa_stage_round<1><<<blocks, kThreads, 0, st>>>(c, dst, src_kv, pos_lo, pos_hi, from_ring);
}

void qsa_encode(const QsaCache& c, const KvRef& kv, void* enc_k, void* enc_v, int pos_lo, int pos_hi, cudaStream_t st) {
  if (!c.packed_host() || pos_hi <= std::max(pos_lo, c.sink)) return;
  const int hd = c.row / c.nkv / (kv.ks ? 1 : 2);
  const int count = pos_hi - std::max(pos_lo, c.sink);
  const int parts = (c.host_store == kQsaStoreK8V4 && kv.ks != nullptr) ? 1 : 2;
  const int blocks = blocks_for(size_t(count) * size_t(c.nkv) * size_t(parts) * 32);
  if (hd == 256) k_qsa_encode<8><<<blocks, kThreads, 0, st>>>(c, kv, enc_k, enc_v, pos_lo, pos_hi);
  else if (hd == 128) k_qsa_encode<4><<<blocks, kThreads, 0, st>>>(c, kv, enc_k, enc_v, pos_lo, pos_hi);
  else if (hd == 64) k_qsa_encode<2><<<blocks, kThreads, 0, st>>>(c, kv, enc_k, enc_v, pos_lo, pos_hi);
  else k_qsa_encode<1><<<blocks, kThreads, 0, st>>>(c, kv, enc_k, enc_v, pos_lo, pos_hi);
}

void qsa_stage_decode(const QsaCache& c, const KvRef& dst, const void* src_k, const void* src_v, int dst_row_off,
                      int count, bool skip_k, cudaStream_t st) {
  if (!c.packed_host() || count <= 0) return;
  const int hd = c.row / c.nkv / (dst.ks ? 1 : 2);
  const int parts = skip_k ? 1 : 2;
  const int blocks = blocks_for(size_t(count) * size_t(c.nkv) * size_t(parts) * 32);
  if (hd == 256) k_qsa_stage_decode<8><<<blocks, kThreads, 0, st>>>(c, dst, src_k, src_v, dst_row_off, count, skip_k);
  else if (hd == 128)
    k_qsa_stage_decode<4><<<blocks, kThreads, 0, st>>>(c, dst, src_k, src_v, dst_row_off, count, skip_k);
  else if (hd == 64)
    k_qsa_stage_decode<2><<<blocks, kThreads, 0, st>>>(c, dst, src_k, src_v, dst_row_off, count, skip_k);
  else k_qsa_stage_decode<1><<<blocks, kThreads, 0, st>>>(c, dst, src_k, src_v, dst_row_off, count, skip_k);
}

}  // namespace flyx::cuda
