// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The groups a row attends to: the `keep` largest of its scores, in one block, in two stages for more groups than a
// block holds, or a long row's between brackets (k_select_long).

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/indexer_fp8.h"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_keys.cuh"

namespace flyx::cuda {
namespace {

constexpr int kSelectThreads = 512;

// A score's select key (Key::of: the larger key is kept first) and the radix passes over it: bits kShift0 and up
// (pass 0, 2048 bins), kShift1 .. kShift0 - 1 (pass 1) and 9 .. 0 (pass 2, 1024 bins).  kNoKey fills a lane's slots
// past the row's end; kFixed is the mask the select starts from (the bits no key sets).
//
// QSA: a ReLU'd score's bits where positive, else 0 (NaN too): 31 bits.  kNoKey sets bit 31, which no key sets, so
// it never matches a radix prefix and, compared as a signed int, is below every key.
struct QsaKey {
  static constexpr unsigned kNoKey = 0x80000000u, kFixed = kNoKey;
  static constexpr int kShift0 = 20, kShift1 = 10;
  static constexpr bool kSigned = true;
  __device__ static __forceinline__ unsigned of(float v) { return v > 0.f ? __float_as_uint(v) : 0u; }
};

// DSA: a signed score's 32-bit order-preserving key, of s + 0.0f (-0 takes +0's key): a negative float's
// bits inverted, any other's with bit 31 set.  A NaN takes 0, below -inf's 0x007fffff, which is also kNoKey: a slot
// past the row's end counts in pass 0's bin 0 beside the NaNs but is never kept, since a row selects fewer keys than
// it has and its equal keys are kept earliest first (every slot past the end after every key).
struct DsaKey {
  static constexpr unsigned kNoKey = 0u, kFixed = 0u;
  static constexpr int kShift0 = 21, kShift1 = 10;
  static constexpr bool kSigned = false;
  __device__ static __forceinline__ unsigned of(float v) {
    const unsigned b = __float_as_uint(__fadd_rn(v, 0.f));
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  }
};

// Steps a sweep reads at once where a row's keys do not fit in registers: kSweepBatch, or kSweepBatchLong in
// k_select_long (one block an SM, its rows' sweeps twice the reads in flight).
constexpr int kSweepBatch = 8;
constexpr int kSweepBatchLong = 16;

// Select the `want` largest of `n` keys (fetch(i): key i, of Key's encoding), ties to the earliest index, and emit
// them in ascending index order: emit(out_i, i) for the out_i-th kept index i.
//
// Warp w of the block takes the contiguous run of 32 * steps keys from w * 32 * steps (steps = ceil(n / THREADS)),
// its lanes reading 32 consecutive keys at a time: every read is coalesced, and a warp's ballots rank its keys in the
// block's ascending order without shared memory.  Where steps <= MAXJ each lane reads its keys once into registers
// and every sweep after that runs out of them; otherwise every sweep reads them again, BATCH steps' reads issued
// before the first of them is used (a sweep that waits on each read in turn is bound by L2 latency, not bandwidth).
//
// The kth key comes from a radix select over Key's three runs of bits (QsaKey: 30..20, 19..10, 9..0; DsaKey:
// 31..21, 20..10, 9..0) on shared-memory histograms (the bins scanned by every thread, descending).  It stops early
// once the keys left in the chosen bin are either all kept (the bin's count is the rank still wanted) or all equal
// (bin 0 with no key setting a lower bit): every key outside the kept set is then below every key in the bin, so the
// compare on the bits chosen so far keeps exactly the keys a full select keeps (the keys above the kth and its
// earliest equals).
template <int THREADS, int MAXJ, class Key, int BATCH = kSweepBatch, class FetchKey, class Emit>
__device__ void select_top_ordered(int n, int want, FetchKey fetch, Emit emit) {
  static_assert(THREADS % 32 == 0 && 1024 % THREADS == 0 && 2048 % THREADS == 0 && THREADS >= 64);
  static_assert(Key::kShift1 == 10 && Key::kShift0 - Key::kShift1 <= 11 && (~Key::kFixed >> Key::kShift0) <= 0x7ffu);
  constexpr int NW = THREADS / 32, BINS1 = 1 << (Key::kShift0 - Key::kShift1);
  constexpr unsigned kAll = 0xffffffffu;
  __shared__ unsigned hist0[2048], hist1[BINS1], warp_a[NW], warp_b[NW];
  __shared__ unsigned s_prefix, s_mask, s_rank, s_done, s_low[3];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int steps = (n + THREADS - 1) / THREADS;
  const int first_i = warp * 32 * steps + lane;
  const bool in_regs = steps <= MAXJ;
  unsigned keys[MAXJ];
  if (in_regs) {
    // Unconditional reads, all in flight at once (an index past the row reads its last key, then dropped): a read
    // under a branch waits for the one before it.
#pragma unroll
    for (int j = 0; j < MAXJ; ++j) keys[j] = fetch(min(first_i + 32 * j, n - 1));
#pragma unroll
    for (int j = 0; j < MAXJ; ++j)
      if (j >= steps || first_i + 32 * j >= n) keys[j] = Key::kNoKey;
  }
  // body(i, key) for each of the lane's keys in ascending order; warp-uniform (every lane takes every step).
  auto sweep = [&](auto&& body) {
    if (in_regs) {
#pragma unroll
      for (int j = 0; j < MAXJ; ++j)
        if (j < steps) body(first_i + 32 * j, keys[j]);
    } else {
      for (int j0 = 0; j0 < steps; j0 += BATCH) {
        // Unconditional reads (an index past the row reads its last key, then dropped): a read under a branch waits
        // for the one before it.
        unsigned batch[BATCH];
#pragma unroll
        for (int u = 0; u < BATCH; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
#pragma unroll
        for (int u = 0; u < BATCH; ++u) {
          const int i = first_i + 32 * (j0 + u);
          if (j0 + u < steps) body(i, i < n ? batch[u] : Key::kNoKey);
        }
      }
    }
  };

  for (int i = t; i < 2048; i += THREADS) hist0[i] = 0u;
  for (int i = t; i < BINS1; i += THREADS) hist1[i] = 0u;
  if (!t) {
    s_prefix = 0u;
    s_mask = Key::kFixed;
    s_rank = unsigned(want);
    s_done = 0u;
    s_low[0] = s_low[1] = s_low[2] = 0u;
  }
  __syncthreads();

  // Pass 0 counts into hist0, pass 1 into hist1 (clearing hist0 for pass 2: pass 0's scan is over), pass 2 into hist0.
  auto radix_pass = [&](auto pass_tag) {
    constexpr int PASS = decltype(pass_tag)::value;
    constexpr int SHIFT = PASS == 0 ? Key::kShift0 : PASS == 1 ? Key::kShift1 : 0;
    constexpr int NBINS = PASS == 0 ? 2048 : PASS == 1 ? BINS1 : 1024;
    constexpr int PER = NBINS / THREADS;
    constexpr unsigned BMASK = unsigned(NBINS - 1), LOW = (1u << SHIFT) - 1u;
    unsigned* hist = PASS == 1 ? hist1 : hist0;
    const unsigned prefix = s_prefix, mask = s_mask, need = s_rank;
    if (PASS == 1)
      for (int i = t; i < 1024; i += THREADS) hist0[i] = 0u;
    unsigned zeros = 0;
    bool low = false;
    sweep([&](int, unsigned key) {
      if ((key & mask) == prefix) {
        const unsigned b = (key >> SHIFT) & BMASK;
        if (b) {
          atomicAdd(hist + b, 1u);
        } else {
          ++zeros;
          low |= (key & LOW) != 0u;
        }
      }
    });
    // Bin 0 (QSA: ReLU's zeros; DSA: the NaNs and the slots past the end) a warp at a time: no atomic storm on one
    // address.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zeros += __shfl_xor_sync(kAll, zeros, o);
    if (!lane && zeros) atomicAdd(hist, zeros);
    if (__any_sync(kAll, low) && !lane) s_low[PASS] = 1u;
    __syncthreads();

    // Thread t holds bins top .. top - PER + 1 (top = NBINS - 1 - t * PER): a block scan from the highest bin.
    const int top = NBINS - 1 - t * PER;
    unsigned c[PER], lsum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) lsum += c[k] = hist[top - k];
    unsigned incl = lsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) warp_a[warp] = incl;
    __syncthreads();
    unsigned w = lane < NW ? warp_a[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, w, o);
      if (lane >= o) w += u;
    }
    const unsigned before = __shfl_sync(kAll, w, (warp + 31) & 31);
    const unsigned excl = (warp ? before : 0u) + incl - lsum;
    if (excl < need && excl + lsum >= need) {  // exactly one thread: its bins hold the need-th key
      unsigned left = need - excl, count = 0;
      int chosen = top;
      bool found = false;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        if (!found) {
          if (left > c[k]) {
            left -= c[k];
          } else {
            found = true;
            chosen = top - k;
            count = c[k];
          }
        }
      }
      unsigned next_mask = mask | (BMASK << SHIFT);
      bool done = PASS == 2 || left == count;
      if (chosen == 0 && !s_low[PASS]) {  // every key left is the prefix itself
        next_mask = kAll;
        done = true;
      }
      s_prefix = prefix | (unsigned(chosen) << SHIFT);
      s_mask = next_mask;
      s_rank = left;
      s_done = done;
    }
    __syncthreads();
  };
  radix_pass(std::integral_constant<int, 0>{});
  if (!s_done) radix_pass(std::integral_constant<int, 1>{});
  if (!s_done) radix_pass(std::integral_constant<int, 2>{});

  // Emit: a key is kept when its chosen bits are above the prefix, or equal and among the first ties_kept such
  // (QsaKey's bits compared as signed ints: kNoKey below every key).
  const unsigned prefix = s_prefix, mask = s_mask;
  const int ties_kept = int(s_rank);
  auto above_prefix = [&](unsigned key) {
    if constexpr (Key::kSigned) return int(key & mask) > int(prefix);
    else return (key & mask) > prefix;
  };
  unsigned above = 0, ties = 0;
  sweep([&](int, unsigned key) {
    above += __popc(__ballot_sync(kAll, above_prefix(key)));
    ties += __popc(__ballot_sync(kAll, (key & mask) == prefix));
  });
  if (!lane) warp_a[warp] = above, warp_b[warp] = ties;
  __syncthreads();
  unsigned a = lane < NW ? warp_a[lane] : 0u, b = lane < NW ? warp_b[lane] : 0u;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned x = __shfl_up_sync(kAll, a, o), y = __shfl_up_sync(kAll, b, o);
    if (lane >= o) a += x, b += y;
  }
  const unsigned a_prev = __shfl_sync(kAll, a, (warp + 31) & 31), b_prev = __shfl_sync(kAll, b, (warp + 31) & 31);
  int above_before = warp ? int(a_prev) : 0, ties_before = warp ? int(b_prev) : 0;
  const unsigned lower = (1u << lane) - 1u;
  sweep([&](int i, unsigned key) {
    const bool gt = above_prefix(key), eq = (key & mask) == prefix;
    const unsigned bg = __ballot_sync(kAll, gt), be = __ballot_sync(kAll, eq);
    const int a_at = above_before + __popc(bg & lower), t_at = ties_before + __popc(be & lower);
    if (gt) emit(a_at + min(t_at, ties_kept), i);
    else if (eq && t_at < ties_kept) emit(a_at + t_at, i);
    above_before += __popc(bg);
    ties_before += __popc(be);
  });
}

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectThreads, 2)
    k_select_groups_1stage(SparseIndex ix, const float* scores, int stride, int* __restrict__ selected, int first,
                           const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(blockIdx.x) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectThreads) selected[i] = i;
    return;
  }
  scores += size_t(blockIdx.x) * stride;
  select_top_ordered<kSelectThreads, MAXJ, Key>(
      n, ix.keep, [&](int i) { return Key::of(scores[i]); }, [&](int out_i, int i) { selected[out_i] = i; });
}

constexpr int kSelectStage2Threads = 1024;
constexpr int kSelectMaxSlots = 32;

// Use as many chunks as the merge can hold in registers, more only when the first stage needs them.
// A captured graph has a fixed score stride but the number of groups it sees varies on every replay.
__host__ __device__ int select_chunks(int groups, int keep) {
  const int fit = kSelectStage2Threads * kSelectMaxSlots / keep;
  const int need = 1 + (groups - 1) / (kSelectThreads * kSelectMaxSlots);
  return min(kQsaSelectChunks, max(need, fit));
}

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectThreads, 2)
    k_select_groups_stage1(SparseIndex ix, const float* scores, int stride, float* __restrict__ cand_scores,
                           int* __restrict__ cand_ids, int first, const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int c = blockIdx.x, lr = blockIdx.y;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  if (n <= ix.keep) return;
  const int chunks = select_chunks(n, ix.keep);
  if (c >= chunks) return;
  // Lengths differ by at most one: either every chunk fits, or every chunk emits keep candidates.
  // Both pack without gaps, in group order, so the merge's earliest tie is the row's earliest tie.
  const int width = n / chunks, extra = n % chunks;
  const int lo = c * width + min(c, extra), len = width + (c < extra);
  const size_t base = size_t(lr) * kQsaSelectChunks * ix.keep + min(lo, c * ix.keep);
  float* cs = cand_scores + base;
  int* ci = cand_ids + base;
  const float* row_scores = scores + size_t(lr) * stride + lo;
  if (len <= ix.keep) {
    for (int i = threadIdx.x; i < len; i += kSelectThreads) {
      cs[i] = row_scores[i];
      ci[i] = lo + i;
    }
    return;
  }
  select_top_ordered<kSelectThreads, MAXJ, Key>(
      len, ix.keep, [&](int i) { return Key::of(row_scores[i]); },
      [&](int out_i, int i) {
        cs[out_i] = row_scores[i];
        ci[out_i] = lo + i;
      });
}

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectStage2Threads, 1)
    k_select_groups_stage2(SparseIndex ix, const float* cand_scores, const int* cand_ids, int* __restrict__ selected,
                           int first, const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int lr = blockIdx.x;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(lr) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectStage2Threads) selected[i] = i;
    return;
  }
  const int total = min(n, select_chunks(n, ix.keep) * ix.keep);
  const size_t base = size_t(lr) * kQsaSelectChunks * ix.keep;
  select_top_ordered<kSelectStage2Threads, MAXJ, Key>(
      total, ix.keep, [&](int i) { return Key::of(cand_scores[base + i]); },
      [&](int out_i, int i) { selected[out_i] = cand_ids[base + i]; });
}

// ---- A long row's select (k_select_long) ----------------------------------------------------------------------
// select_top_ordered re-reads a row longer than its registers hold in each of its radix passes and in both emit
// sweeps, with an atomic a key into a shared histogram.  k_select_long brackets the want-th key first: a sample of
// the row's keys at fixed, evenly spaced indices gives lo and hi, keys at or below and at or above the sample's order
// statistics on either side of the rank the want-th key is expected to have in it; one sweep counts the keys above hi
// and gathers the keys in [lo, hi] with their indices into shared memory.  Where fewer than want keys are above hi,
// at least want are at lo or above and every gathered key fits, the want-th key is a gathered one: the gathered keys'
// radix select gives it and the ties kept, and one sweep emits as select_top_ordered does.  Otherwise
// select_top_ordered selects.  Either way the want largest keys, ties to the earliest index, in ascending index
// order: the same indices as select_top_ordered's whatever the sample, the bracket or the path taken.
constexpr int kLongThreads = 1024;
constexpr int kLongSample = 4096;
constexpr int kLongGather = 6144;  // keys gathered at most: (key, index) pairs, 48 KB
constexpr size_t kLongSmem = size_t(2) * kLongGather * sizeof(unsigned);
static_assert(kLongSample <= 2 * kLongGather, "k_select_long: the sample's keys share the gathered keys' memory");

// Whether key a is above key b in Key's order (a is kept first).
template <class Key>
__device__ __forceinline__ bool key_above(unsigned a, unsigned b) {
  if constexpr (Key::kSigned) return int(a) > int(b);
  else return a > b;
}

// What the first `passes` (1 .. 3) of select_top_ordered's radix passes fix of the want-th largest of the m keys in
// shared memory at keys (1 <= want <= m): its bits under mask (prefix) and its rank among the keys with them.  After
// three passes mask is every bit: prefix is the want-th largest key itself and rank the ties of it kept.  Every
// thread of the block calls it.
struct RadixFix {
  unsigned prefix, mask;
  int rank;
};
template <int THREADS, class Key>
__device__ RadixFix radix_fix(int m, int want, int passes, const unsigned* keys) {
  static_assert(THREADS % 32 == 0 && THREADS <= 1024 && 1024 % THREADS == 0);
  constexpr int NW = THREADS / 32, BINS1 = 1 << (Key::kShift0 - Key::kShift1);
  constexpr unsigned kAll = 0xffffffffu;
  __shared__ unsigned hist[2048], warp_c[NW];
  __shared__ unsigned s_prefix, s_mask, s_rank;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (!t) {
    s_prefix = 0u;
    s_mask = Key::kFixed;
    s_rank = unsigned(want);
  }
  auto pass = [&](auto pass_tag) {
    constexpr int PASS = decltype(pass_tag)::value;
    constexpr int SHIFT = PASS == 0 ? Key::kShift0 : PASS == 1 ? Key::kShift1 : 0;
    constexpr int NBINS = PASS == 0 ? 2048 : PASS == 1 ? BINS1 : 1024;
    constexpr int PER = NBINS / THREADS;
    constexpr unsigned BMASK = unsigned(NBINS - 1);
    for (int i = t; i < NBINS; i += THREADS) hist[i] = 0u;
    __syncthreads();
    const unsigned prefix = s_prefix, mask = s_mask, need = s_rank;
    // The keys of a narrow range share a bin: a warp's lanes of one bin add once.
    for (int i0 = warp * 32; i0 < m; i0 += THREADS) {
      const int i = i0 + lane;
      const unsigned k = i < m ? keys[i] : 0u;
      const bool in = i < m && (k & mask) == prefix;
      const unsigned bin = in ? (k >> SHIFT) & BMASK : 0xffffffffu;
      const unsigned peers = __match_any_sync(kAll, bin);
      if (in && lane == __ffs(peers) - 1) atomicAdd(hist + bin, unsigned(__popc(peers)));
    }
    __syncthreads();
    // Thread t holds bins top .. top - PER + 1 (top = NBINS - 1 - t * PER): a block scan from the highest bin.
    const int top = NBINS - 1 - t * PER;
    unsigned c[PER], lsum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) lsum += c[k] = hist[top - k];
    unsigned incl = lsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) warp_c[warp] = incl;
    __syncthreads();
    unsigned w = lane < NW ? warp_c[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, w, o);
      if (lane >= o) w += u;
    }
    const unsigned before = __shfl_sync(kAll, w, (warp + 31) & 31);
    const unsigned excl = (warp ? before : 0u) + incl - lsum;
    if (excl < need && excl + lsum >= need) {  // exactly one thread: its bins hold the need-th key
      unsigned left = need - excl;
      int chosen = top;
      bool found = false;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        if (!found) {
          if (left > c[k]) {
            left -= c[k];
          } else {
            found = true;
            chosen = top - k;
          }
        }
      }
      s_prefix = prefix | (unsigned(chosen) << SHIFT);
      s_mask = mask | (BMASK << SHIFT);
      s_rank = left;
    }
    __syncthreads();
  };
  pass(std::integral_constant<int, 0>{});
  if (passes >= 2) pass(std::integral_constant<int, 1>{});
  if (passes >= 3) pass(std::integral_constant<int, 2>{});
  const RadixFix fix{s_prefix, s_mask, int(s_rank)};
  __syncthreads();  // every thread has read them before another call sets them
  return fix;
}

template <class Key>
__global__ void __launch_bounds__(kLongThreads, 1)
    k_select_long(SparseIndex ix, const float* scores, int stride, int* __restrict__ selected, int first,
                  const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  constexpr int NW = kLongThreads / 32;
  constexpr unsigned kAll = 0xffffffffu;
  extern __shared__ unsigned long_smem[];
  unsigned* const gkeys = long_smem;                // the sample's keys, then the gathered keys
  unsigned* const gidx = long_smem + kLongGather;  // the gathered keys' indices
  __shared__ unsigned s_count, s_above[NW], s_ties[NW];
  const int r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  const int want = ix.keep;
  selected += size_t(blockIdx.x) * want;
  if (n <= want) {
    for (int i = threadIdx.x; i < n; i += kLongThreads) selected[i] = i;
    return;
  }
  scores += size_t(blockIdx.x) * stride;
  auto fetch = [&](int i) { return Key::of(scores[i]); };
  auto emit = [&](int out_i, int i) { selected[out_i] = i; };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const unsigned lower = (1u << lane) - 1u;
  if (t < NW) s_above[t] = s_ties[t] = 0u;
  if (!t) s_count = 0u;

  // The bracket: the sample's keys at ranks hi_rank and lo_rank, their low bits past two radix passes widening it.
  const int S = min(n, kLongSample);
  for (int j = t; j < S; j += kLongThreads) gkeys[j] = fetch(int(int64_t(j) * n / S));
  __syncthreads();
  const float expect = float(want) * float(S) / float(n), margin = 4.f * sqrtf(expect) + 8.f;
  const int hi_rank = int(floorf(expect - margin)), lo_rank = int(ceilf(expect + margin));
  const bool has_hi = hi_rank >= 1, has_lo = lo_rank <= S;
  unsigned hi = 0u, lo = 0u;
  if (has_hi) {
    const RadixFix f = radix_fix<kLongThreads, Key>(S, hi_rank, 2, gkeys);
    hi = f.prefix | ~f.mask;
  }
  if (has_lo) lo = radix_fix<kLongThreads, Key>(S, lo_rank, 2, gkeys).prefix;
  __syncthreads();  // the sample's keys read before the gather writes over them

  // Warp w sweeps the keys [w * 32 * steps, (w + 1) * 32 * steps) as select_top_ordered's warp w does: its lanes 32
  // consecutive keys at a time, kSweepBatchLong steps' reads issued at once.
  const int steps = (n + kLongThreads - 1) / kLongThreads;
  const int first_i = warp * 32 * steps + lane;
  auto sweep = [&](auto&& body) {
    for (int j0 = 0; j0 < steps; j0 += kSweepBatchLong) {
      unsigned batch[kSweepBatchLong];
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) {
        const int i = first_i + 32 * (j0 + u);
        if (j0 + u < steps) body(i, i < n ? batch[u] : Key::kNoKey);
      }
    }
  };
  // The count and gather sweep: a batch's keys in the bracket take one atomic a warp.
  unsigned above_hi = 0;
  for (int j0 = 0; j0 < steps; j0 += kSweepBatchLong) {
    unsigned batch[kSweepBatchLong], mid_lanes[kSweepBatchLong];
#pragma unroll
    for (int u = 0; u < kSweepBatchLong; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
    unsigned mids = 0u;
#pragma unroll
    for (int u = 0; u < kSweepBatchLong; ++u) {
      const bool real = j0 + u < steps && first_i + 32 * (j0 + u) < n;
      const bool up = real && has_hi && key_above<Key>(batch[u], hi);
      const bool mid = real && !up && (!has_lo || !key_above<Key>(lo, batch[u]));
      above_hi += __popc(__ballot_sync(kAll, up));
      mid_lanes[u] = __ballot_sync(kAll, mid);
      mids += __popc(mid_lanes[u]);
    }
    if (mids) {
      unsigned at = 0u;
      if (!lane) at = atomicAdd(&s_count, mids);
      at = __shfl_sync(kAll, at, 0);
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) {
        const unsigned mine = at + __popc(mid_lanes[u] & lower);
        if ((mid_lanes[u] >> lane & 1u) && mine < unsigned(kLongGather)) {
          gkeys[mine] = batch[u];
          gidx[mine] = unsigned(first_i + 32 * (j0 + u));
        }
        at += __popc(mid_lanes[u]);
      }
    }
  }
  if (!lane) s_above[warp] = above_hi;
  __syncthreads();
  unsigned total_above = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) total_above += s_above[w];
  const unsigned count = s_count;
  if (total_above >= unsigned(want) || total_above + count < unsigned(want) || count > unsigned(kLongGather)) {
    select_top_ordered<kLongThreads, 1, Key, kSweepBatchLong>(n, want, fetch, emit);
    return;
  }

  // The want-th key and the ties of it kept, from the gathered keys; then each warp's keys above it and equal to it.
  const RadixFix kth = radix_fix<kLongThreads, Key>(int(count), want - int(total_above), 3, gkeys);
  const unsigned kth_key = kth.prefix;
  const int ties_kept = kth.rank;
  const unsigned run = 32u * unsigned(steps);
  for (int c = t; c < int(count); c += kLongThreads) {
    const unsigned key = gkeys[c], w = gidx[c] / run;
    if (key_above<Key>(key, kth_key)) atomicAdd(&s_above[w], 1u);
    else if (key == kth_key) atomicAdd(&s_ties[w], 1u);
  }
  __syncthreads();
  unsigned a = s_above[lane], b = s_ties[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned x = __shfl_up_sync(kAll, a, o), y = __shfl_up_sync(kAll, b, o);
    if (lane >= o) a += x, b += y;
  }
  const unsigned a_prev = __shfl_sync(kAll, a, (warp + 31) & 31), b_prev = __shfl_sync(kAll, b, (warp + 31) & 31);
  int above_before = warp ? int(a_prev) : 0, ties_before = warp ? int(b_prev) : 0;
  sweep([&](int i, unsigned key) {
    const bool gt = key_above<Key>(key, kth_key), eq = key == kth_key;
    const unsigned bg = __ballot_sync(kAll, gt), be = __ballot_sync(kAll, eq);
    const int a_at = above_before + __popc(bg & lower), t_at = ties_before + __popc(be & lower);
    if (gt) emit(a_at + min(t_at, ties_kept), i);
    else if (eq && t_at < ties_kept) emit(a_at + t_at, i);
    above_before += __popc(bg);
    ties_before += __popc(be);
  });
}

// The register slots a select lane of a THREADS-thread block takes for a row of up to `keys` keys (THREADS * slots of
// them): the fewest that hold them, at most 32 (past that the select reads its keys again each sweep).
template <int THREADS = kSelectThreads, class Launch>
void with_select_slots(int keys, Launch launch) {
  if (keys <= THREADS * 8) launch(std::integral_constant<int, 8>{});
  else if (keys <= THREADS * 16) launch(std::integral_constant<int, 16>{});
  else launch(std::integral_constant<int, kSelectMaxSlots>{});
}

template <class Key>
void select_groups(const SparseIndex& ix, const float* scores, int stride, int* selected, const QsaRows& rows,
                   const Launch& L, void* scratch) {
  const int n = rows.n;
  // A row scores at most stride - 1 groups (its score row holds one past them): the stride sizes the select's
  // registers (a row past them still selects the same groups, reading its scores again a sweep).
  const int max_groups = std::max(1, stride - 1);
  if (stride > kQsaSelectSplitMin && n <= FLYX_MAX_ROWS && scratch != nullptr) {
    const size_t cand_elems = size_t(n) * kQsaSelectChunks * ix.keep;
    float* cand_scores = static_cast<float*>(scratch);
    int* cand_ids = reinterpret_cast<int*>(cand_scores + cand_elems);
    // Cover even a tightly packed score row. A replay with fewer groups skips its spare blocks.
    const int chunks = select_chunks(stride, ix.keep);
    with_select_slots(ceil_div(stride, chunks), [&](auto slots) {
      launch_dependent(k_select_groups_stage1<decltype(slots)::value, Key>, dim3(chunks, n), dim3(kSelectThreads), L, ix,
                       scores, stride, cand_scores, cand_ids, rows.first, rows.p, rows.tree);
    });
    with_select_slots<kSelectStage2Threads>(chunks * ix.keep, [&](auto slots) {
      launch_dependent(k_select_groups_stage2<decltype(slots)::value, Key>, dim3(n), dim3(kSelectStage2Threads), L, ix,
                       cand_scores, cand_ids, selected, rows.first, rows.p, rows.tree);
    });
  } else if (max_groups > kSelectThreads * kSelectMaxSlots) {
    // Rows past the registers of k_select_groups_1stage's block: k_select_long's bracket and two sweeps.
    static const bool smem_set = set_dynamic_smem(k_select_long<Key>, kLongSmem);
    if (!smem_set) throw std::runtime_error("k_select_long: its shared memory");
    launch_dependent_smem(k_select_long<Key>, dim3(n), dim3(kLongThreads), kLongSmem, L, ix, scores, stride, selected,
                          rows.first, rows.p, rows.tree);
  } else {
    with_select_slots(max_groups, [&](auto slots) {
      launch_dependent(k_select_groups_1stage<decltype(slots)::value, Key>, dim3(n), dim3(kSelectThreads), L, ix, scores,
                       stride, selected, rows.first, rows.p, rows.tree);
    });
  }
}

}  // namespace

void qsa_select_groups(const SparseIndex& ix, const float* scores, int stride, int* selected, const QsaRows& rows,
                       const Launch& L, void* scratch) {
  if (rows.n <= 0) return;
  if (ix.mode == FLYX_INDEX_DSA) select_groups<DsaKey>(ix, scores, stride, selected, rows, L, scratch);
  else select_groups<QsaKey>(ix, scores, stride, selected, rows, L, scratch);
}

void qsa_score_and_select(const SparseIndex& ix, const float* proj, const IndexCache& cache, const QsaRows& rows,
                          const QsaPicks& to, const Launch& L, bool tensor_cores) {
  if (rows.n <= 0) return;
  const int tile = to.tile > 0 ? to.tile : rows.n;
  // Rows that fit the registers of k_select_groups_1stage's block are read from memory once: scored whole.
  if (to.stride - 1 > kSelectThreads * kSelectMaxSlots && dsa_fp8_takes(ix, proj, cache, rows.tree, tensor_cores, L) &&
      dsa_fp8_select(ix, proj, cache, rows, to, size_t(tile) * to.stride, L.st))
    return;
  for (int at = 0; at < rows.n; at += tile) {
    const QsaRows part{rows.first + at, std::min(tile, rows.n - at), rows.p, rows.tree, rows.rows};
    qsa_score_groups(ix, proj, cache, part, to.scores, to.stride, L, tensor_cores);
    qsa_select_groups(ix, to.scores, to.stride, to.selected + size_t(at) * ix.keep, part, L, to.scratch);
  }
}

}  // namespace flyx::cuda
