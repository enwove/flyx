// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A QSA layer's K/V in host memory, read by selection (kernels.cuh: QsaCache).  The layer writes its positions to the
// device cells (positions below sink in place, the others in a ring); qsa_flush copies them to host memory once they
// are final.  A tile's selected groups that are neither below sink nor in the ring's window come from host memory into
// slots of the cache before its attention reads them: a slot this tile reads stays, the others go round a hand (and,
// with `protect`, a slot read in the last `protect` tiles is passed over once round).  A group no slot is left for
// (a tile's groups outnumbering the slots) comes into the session's spill cells for this tile alone (map: -2 - its
// first cell there).  Which cells hold a group changes no value: the attention reads the same bytes.
#include <climits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"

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

__global__ void k_qsa_flush(QsaCache c, KvRef kv, const DevParams* P, int add) {
  const int base = P->position, hi = base + add, old = c.ctl->host_hi, lo = min(old, base);
  if (old > base) forget_from(c, base);
  copy_positions(c, kv, lo, hi, true);
  host_writes_done();  // host memory a later kernel reads (qsa_prepare's fetch)
  if (last_block(c) && threadIdx.x == 0) {
    c.ctl->host_hi = hi;
    c.ctl->flushed += unsigned(max(0, hi - lo));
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
  }
  if (c.trace && blockIdx.x == 0) {  // qsa_trace: the tile's first row
    int* t = c.trace + size_t((now - 1) % c.trace_cap) * (c.keep + 1);
    if (threadIdx.x == 0) t[0] = base + tree_depth(tree, r);
    for (int k = threadIdx.x; k < c.keep; k += blockDim.x) t[1 + k] = selected[k];
  }
  unsigned hits = 0;
  for (int k = threadIdx.x; k < c.keep; k += blockDim.x) {
    const int g = selected[size_t(blockIdx.x) * c.keep + k];
    if ((g + 1) * c.group <= c.sink || g * c.group >= ring_lo) continue;
    const int m = c.map[g];
    if (m >= 0) hits += atomicExch(c.stamp + (m - c.sink) / c.group, now) != now;  // a group once a tile
    else if (m == -1 && atomicCAS(c.map + g, -1, -2) == -1) c.misses[atomicAdd(&c.ctl->n_miss, 1)] = g;
  }
  hits = block_sum(float(hits));
  if (threadIdx.x == 0 && hits) atomicAdd(&c.ctl->hits, (unsigned long long)hits);
}

// A thread a missed group: the next slot round the hand that this tile does not read (nor, with protect, one read in
// the last protect tiles, the first time round); none after the hand has gone round twice (this tile reads them all):
// the next place in spill (as many as a tile's rows keep: always one).
__global__ void k_qsa_place(QsaCache c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= c.ctl->n_miss) return;
  const int g = c.misses[i], now = c.ctl->now, round = c.ctl->round;
  atomicAdd(&c.ctl->missed, 1ull);
  if (round) atomicAdd(&c.ctl->round_missed, 1ull);
  for (int tries = 0; tries < 2 * c.slots; ++tries) {
    const int h = int(unsigned(atomicAdd(&c.ctl->hand, 1)) % unsigned(c.slots));
    const int s = *static_cast<volatile int*>(c.stamp + h);
    if (s == now || (c.protect > 0 && tries < c.slots && now - s < c.protect)) continue;
    if (atomicCAS(c.stamp + h, s, now) != s) continue;
    const int old = c.owner[h];
    if (old >= 0) c.map[old] = -1;
    c.owner[h] = g;
    c.placed[i] = h;
    c.map[g] = c.sink + h * c.group;
    return;
  }
  const int at = atomicAdd(&c.ctl->n_spill, 1);
  c.placed[i] = -2 - at;
  c.map[g] = -2 - at * c.group;
  atomicAdd(&c.ctl->overflow, 1ull);
  if (round) atomicAdd(&c.ctl->round_overflow, 1ull);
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
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += stride)
    c.map[g] = (g + 1) * c.group <= c.sink ? g * c.group : -1;
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < c.slots; s += stride) {
    c.owner[s] = -1;
    c.stamp[s] = kStampFree;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) *c.ctl = QsaCtl{};
}

int blocks_for(size_t work) { return int(std::min<size_t>(std::max<size_t>((work + kThreads - 1) / kThreads, 1), 512)); }

}  // namespace

void qsa_flush(const QsaCache& c, const KvRef& kv, const DevParams* p, int add, cudaStream_t st) {
  // Enough threads for a pass's rows (a round's, or a prompt pass's add); more positions take a thread in turn.
  const size_t rows = size_t(std::max(add, FLYX_MAX_ROWS));
  k_qsa_flush<<<blocks_for(rows * size_t(c.row / 16)), kThreads, 0, st>>>(c, kv, p, add);
}

void qsa_prepare(const QsaCache& c, const int* selected, int first, int n, int reach, const KvRef& kv,
                 const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  k_qsa_begin<<<ceil_div(kIndexTile * c.keep, kThreads), kThreads, 0, st>>>(c);
  k_qsa_mark<<<n, kThreads, 0, st>>>(c, selected, first, reach, p, tree);
  k_qsa_place<<<ceil_div(n * c.keep, kThreads), kThreads, 0, st>>>(c);
  k_qsa_fetch<<<blocks_for(size_t(n) * c.keep * c.group * (c.row / 16)), kThreads, 0, st>>>(c, kv);
}

void qsa_sync(const QsaCache& c, const KvRef& kv, int committed, int pos, cudaStream_t st) {
  k_qsa_sync<<<blocks_for(std::max<size_t>(size_t(c.slots), size_t(FLYX_MAX_WIDE_ROWS) * (c.row / 16))), kThreads,
               0, st>>>(c, kv, committed, pos);
}

void qsa_init(const QsaCache& c, int groups, cudaStream_t st) {
  k_qsa_init<<<blocks_for(size_t(std::max(groups, c.slots))), kThreads, 0, st>>>(c, groups);
}

}  // namespace flyx::cuda
