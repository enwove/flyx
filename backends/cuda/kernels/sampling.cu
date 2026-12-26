// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Token choice (argmax, sampling as ops/sampling/sampling.h defines it, top-k) and round bookkeeping (accept, ring entries).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/sampling.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {
namespace {

// ---- head, drafter, bookkeeping -----------------------------------------------------------
// choose_rows' kernels and k_accept wait (pdl_wait) before their first read, G's too: a launch may make each a
// programmatic dependent of the kernel before it (`dependent`), which then starts while that one runs.
constexpr int kArgChunk = 4096;

// grid (rows, chunks); block 256.  screened: a screen of the head chose where G screens (head_screen_pick).
__global__ void k_argmax_partial(const float* logits, int ld, int V, float* pv, int* pi, const DevGen* G,
                                 const uint32_t* mask, int screened) {
  pdl_trigger();
  pdl_wait();
  if (G && (G->temperature > 0.f || (screened && screens(G)))) return;  // sampling: k_sample chooses
  __shared__ float sv[256];
  __shared__ int si[256];
  const int r = blockIdx.x, b = blockIdx.y;
  const uint32_t* mk = (G && G->mask && r == 0) ? mask : nullptr;
  const int lo = b * kArgChunk, hi = min(V, lo + kArgChunk);
  float bv = -INFINITY;
  int bi = INT32_MAX;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    if (!ops::allowed(mk, i)) continue;
    const float v = logits[size_t(r) * ld + i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float v = sv[threadIdx.x + s];
      const int i = si[threadIdx.x + s];
      if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) {
        sv[threadIdx.x] = v;
        si[threadIdx.x] = i;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    pv[r * gridDim.y + b] = sv[0];
    pi[r * gridDim.y + b] = si[0];
  }
}

__global__ void k_argmax_final(const float* pv, const int* pi, int chunks, int* out, const DevGen* G, int screened) {
  pdl_trigger();
  pdl_wait();
  if (G && (G->temperature > 0.f || (screened && screens(G)))) return;
  const int r = blockIdx.x;
  if (threadIdx.x != 0) return;
  float bv = -INFINITY;
  int bi = INT32_MAX;
  for (int b = 0; b < chunks; ++b) {
    const float v = pv[r * chunks + b];
    const int i = pi[r * chunks + b];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  out[r] = bi == INT32_MAX ? 0 : bi;
}

// ---- sampling (ops/sampling/sampling.h) -------------------------------------------------------------
constexpr int kSampleThreads = 1024;
constexpr int kSamplePartThreads = 256;
constexpr int kSampleBins = 256;
// Per-row scratch layout in cz/ci:
//   [0..63]     part_max (Kernel 1 -> 2,3), then scalar metadata Z[0]=m, Z_u32[2..5]=masses, I[0..3]
//   [4..68]     I[4..4+parts]: exclusive per-part compaction offsets (Kernel 3 -> 4)
//   [128..191]  per-part Gumbel-max (best, id) for kSampleDirect / kSampleSplitTopP (disjoint from [0..68])
//   [192..V)    per-part histograms (Kernel 2 -> 3) and compacted survivors (Kernel 4 -> 5)
constexpr int kSampleMetaOff = 192;
constexpr int kSamplePartBestOff = 128;
constexpr int kSampleMultiMinV = 16384;
// Exact power-of-two fixed-point scale (2^40) for deterministic order-independent exp(z) mass sums:
// supports vocabularies up to 16M tokens at z = 0 without uint64_t overflow and keeps 16 bits past float32.
constexpr float kSampleMassScale = 1099511627776.0f;

enum SampleMode : int {
  kSampleDirect = 0,     // top_k <= 0 && top_p >= 1.f: per-part Gumbel-max already computed in k_sample_hist
  kSampleEmpty = 1,      // no candidate with z > kSampleZMin
  kSampleCompact = 2,    // coarse-bin survivors (bins 0..b_cut) fit in [kSampleMetaOff, V)
  kSampleSplitTopP = 3,  // top_k <= 0 && top_p < 1.f with wide tail: bins < b_cut Gumbel-maxed in parallel, only b_cut compacted
  kSampleOverflow = 4,   // pathological: compacted set > V - kSampleMetaOff, handled in k_sample_final
};

inline int sample_parts_for(int V) {
  // Depends only on V (never on rows, preserving Gate 4 row independence).
  // Guarantees kSampleMetaOff + parts * kSampleBins * 2 <= V so uint64_t mass histograms fit in cz.
  if (V >= 65536) return 64;
  if (V >= 32768) return 32;
  return 16;
}

// Exclusive prefix sum of one int per thread, in thread order.  *total = sum.
__device__ int block_excl_scan(int v, int* total) {
  __shared__ int sh[32];
  __shared__ int tot;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  __syncthreads();
  if (lane == 31) sh[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const int w = lane < int(blockDim.x >> 5) ? sh[lane] : 0;
    int wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += n;
    }
    sh[lane] = wi - w;  // exclusive offset of each warp
    if (lane == 31) tot = wi;
  }
  __syncthreads();
  *total = tot;
  return sh[warp] + incl - v;
}

__device__ int block_incl_scan_int(int v) {
  __shared__ int sh[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  __syncthreads();
  if (lane == 31) sh[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const int w = lane < nw ? sh[lane] : 0;
    int wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += n;
    }
    sh[lane] = wi - w;
  }
  __syncthreads();
  return sh[warp] + incl;
}

__device__ uint64_t block_incl_scan_u64(uint64_t v) {
  __shared__ unsigned long long sh[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
  unsigned long long incl = static_cast<unsigned long long>(v);
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  __syncthreads();
  if (lane == 31) sh[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const unsigned long long w = lane < nw ? sh[lane] : 0ULL;
    unsigned long long wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned long long n = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += n;
    }
    sh[lane] = wi - w;
  }
  __syncthreads();
  return static_cast<uint64_t>(sh[warp] + incl);
}

__device__ uint64_t block_sum_u64(uint64_t v) {
  __shared__ unsigned long long sh[32];
  __shared__ unsigned long long res;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
  unsigned long long acc = static_cast<unsigned long long>(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  __syncthreads();
  if (lane == 0) sh[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    unsigned long long t = lane < nw ? sh[lane] : 0ULL;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) res = t;
  }
  __syncthreads();
  return static_cast<uint64_t>(res);
}

__device__ int block_min_int(int v) {
  __shared__ int sh[32];
  __shared__ int res;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int t = lane < nw ? sh[lane] : INT32_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = min(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) res = t;
  }
  __syncthreads();
  return res;
}

__device__ __forceinline__ uint32_t zkey(float z) { return ops::float_key(__float_as_uint(z)); }

// Keep a precomputed reciprocal on ordinary rows. Subnormal temperatures can have an infinite reciprocal,
// even when the centered logit is zero or just one temperature below the maximum.
__device__ __forceinline__ float scaled_logit(float delta, float temperature, float inverse) {
  return isinf(inverse) ? __fdiv_rn(delta, temperature) : delta * inverse;
}

// Explicit non-contracted rounding so k_sample_hist and k_sample_collect classify every element identically.
__device__ __forceinline__ float scaled_logit_diff(float l, float m, float temperature, float inverse) {
  const float delta = __fsub_rn(l, m);
  return isinf(inverse) ? __fdiv_rn(delta, temperature) : __fmul_rn(delta, inverse);
}

// Non-increasing map from z in (kSampleZMin, 0] to [0, kSampleBins - 1]:
// zkey(a) >= zkey(b) ==> sample_bin(a) <= sample_bin(b); both signs of zero map to bin 0.
__device__ __forceinline__ int sample_bin(float z) {
  if (z >= 0.f) return 0;
  const float az = -z;
  if (az < 0.25f) return 1 + int(__fmul_rn(az, 64.f));
  if (az < 4.0f) return 17 + int(__fmul_rn(__fsub_rn(az, 0.25f), 32.f));
  const int b = 137 + int(__fmul_rn(__fsub_rn(az, 4.0f), 118.f / 26.f));
  return b < kSampleBins ? b : (kSampleBins - 1);
}

__device__ __forceinline__ uint64_t mass_q(float z) {
  const float e = fminf(__expf(z), 1.f);
  return static_cast<uint64_t>(__float2ull_rn(__fmul_rn(e, kSampleMassScale)));
}

// Warp-aggregated 64-bit shared-memory atomicAdd: collapses same-bin collisions within a warp into one atomic.
__device__ __forceinline__ void atomic_add_u64_agg(unsigned long long* arr, int bin, uint64_t val) {
  const unsigned active = __activemask();
  const unsigned peers = __match_any_sync(active, bin);
  const int lane = threadIdx.x & 31;
  if (peers == (1u << lane)) {
    atomicAdd(&arr[bin], static_cast<unsigned long long>(val));
    return;
  }
  unsigned long long sum = static_cast<unsigned long long>(val);
  if (peers == 0xffffffffu) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) atomicAdd(&arr[bin], sum);
    return;
  }
  const int leader = __ffs(peers) - 1;
  unsigned rest = peers & ~(1u << leader);
  while (rest) {
    const int p = __ffs(rest) - 1;
    const unsigned long long pv = __shfl_sync(peers, sum, p);
    if (lane == leader) sum += pv;
    rest &= rest - 1;
  }
  if (lane == leader) atomicAdd(&arr[bin], sum);
}

__device__ uint32_t block_min_u32(uint32_t v) {
  __shared__ uint32_t sh[32];
  __shared__ uint32_t res;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  if (warp == 0) {
    uint32_t t = lane < nw ? sh[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = min(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) res = t;
  }
  __syncthreads();
  return res;
}

__device__ uint32_t block_max_u32(uint32_t v) {
  __shared__ uint32_t sh[32];
  __shared__ uint32_t res;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = int(blockDim.x >> 5);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  if (warp == 0) {
    uint32_t t = lane < nw ? sh[lane] : 0u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) res = t;
  }
  __syncthreads();
  return res;
}

// The block's best (score, index) pair: larger score, lower index on ties; every thread gets it.
__device__ void block_best(float* best, int* bi) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ float rv;
  __shared__ int ri;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float b = *best;
  int i = *bi;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > b || (ov == b && oi < i)) {
      b = ov;
      i = oi;
    }
  }
  __syncthreads();
  if (lane == 0) {
    sv[warp] = b;
    si[warp] = i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < int(blockDim.x) / 32; ++w)
      if (sv[w] > b || (sv[w] == b && si[w] < i)) {
        b = sv[w];
        i = si[w];
      }
    rv = b;
    ri = i;
  }
  __syncthreads();
  *best = rv;
  *bi = ri;
}

// Four-pass 8-bit radix top-p threshold search over Z[0..n) with zkey(Z[i]) >= min_key.
// Returns the largest uint32_t key x >= min_key whose exact integer mass_q sum (plus init_above) reaches
// top_p * total_q. Skips leading bytes shared by all active elements to avoid single-bin atomic contention.
__device__ uint32_t block_radix_top_p(const float* Z, int n, uint32_t min_key, uint64_t total_q, float top_p,
                                      unsigned long long* hist, uint64_t init_above = 0ULL) {
  __shared__ int s_digit;
  __shared__ uint64_t s_above;
  const int tid = threadIdx.x;
  const double target = fmax(double(top_p) * double(total_q), 1.0);
  uint32_t lo_k = 0xFFFFFFFFu, hi_k = 0u;
  for (int i = tid; i < n; i += blockDim.x) {
    const uint32_t ky = zkey(Z[i]);
    if (ky >= min_key) {
      lo_k = min(lo_k, ky);
      hi_k = max(hi_k, ky);
    }
  }
  lo_k = block_min_u32(lo_k);
  hi_k = block_max_u32(hi_k);
  if (lo_k > hi_k) return min_key;
  if (lo_k == hi_k) return lo_k > min_key ? lo_k : min_key;

  uint32_t prefix = 0u, mask = 0u;
  if (tid == 0) s_above = init_above;
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    const uint32_t byte_mask = 255u << shift;
    if ((lo_k & byte_mask) == (hi_k & byte_mask) && (lo_k & mask) == prefix && (hi_k & mask) == prefix) {
      prefix |= lo_k & byte_mask;
      mask |= byte_mask;
      continue;
    }
    if (tid < 256) hist[tid] = 0ULL;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
      const float z = Z[i];
      const uint32_t ky = zkey(z);
      if (ky >= min_key && (ky & mask) == prefix)
        atomic_add_u64_agg(hist, int((ky >> shift) & 255u), mass_q(z));
    }
    __syncthreads();
    if (tid == 0) {
      uint64_t above = s_above;
      int chosen = 0;
      for (int d = 255; d >= 0; --d) {
        const uint64_t next = above + static_cast<uint64_t>(hist[d]);
        if (double(next) >= target) {
          chosen = d;
          break;
        }
        above = next;
      }
      s_digit = chosen;
      s_above = above;
    }
    __syncthreads();
    prefix |= uint32_t(s_digit) << shift;
    mask |= byte_mask;
  }
  return prefix > min_key ? prefix : min_key;
}

__device__ void sample_mask_fallback(const float* L, int V, float T, float invT, const DevGen* G, int64_t pos,
                                     const uint32_t* mk, float* best, int* bi) {
  const int tid = threadIdx.x;
  float allowed_max = -INFINITY;
  for (int v = tid; v < V; v += blockDim.x)
    if (ops::allowed(mk, v)) allowed_max = fmaxf(allowed_max, L[v]);
  allowed_max = block_max(allowed_max);
  float b = -INFINITY;
  int idx = INT32_MAX;
  for (int v = tid; v < V; v += blockDim.x) {
    if (!ops::allowed(mk, v)) continue;
    const float u = ops::sample_uniform(G->seed, pos, v);
    const float s = scaled_logit_diff(L[v], allowed_max, T, invT) - __logf(-__logf(u));
    if (s > b || (s == b && v < idx)) {
      b = s;
      idx = v;
    }
  }
  block_best(&b, &idx);
  *best = b;
  *bi = idx;
}

// Single-block sampling for small vocabularies (V < kSampleMultiMinV): 4-pass radix top-k / top-p instead of
// 64 binary-search passes.
__global__ void __launch_bounds__(kSamplePartThreads) k_sample_small(const float* logits, int ld, int V,
                                                                     const DevParams* P, int base_add, const DevGen* G,
                                                                     const uint32_t* mask, float* cz, int* ci, int* out,
                                                                     const TreeRows* tree, int tree_from) {
  pdl_trigger();
  pdl_wait();
  const float T = G->temperature;
  if (!(T > 0.f)) return;
  __shared__ unsigned long long sh_hist[256];
  const int r = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const uint32_t* mk = (G->mask && r == 0) ? mask : nullptr;
  const float* L = logits + size_t(r) * ld;
  float m = -INFINITY;
  for (int v = tid; v < V; v += nt) m = fmaxf(m, L[v]);
  m = block_max(m);
  const float invT = 1.f / T;
  const int64_t pos = int64_t(P->position) + base_add + tree_depth(tree, tree_from + r) - tree_from;
  float best = -INFINITY;
  int bi = INT32_MAX;
  if (G->top_k <= 0 && G->top_p >= 1.f) {
    for (int v = tid; v < V; v += nt) {
      const float z = scaled_logit_diff(L[v], m, T, invT);
      if (z > ops::kSampleZMin && ops::allowed(mk, v)) {
        const float u = ops::sample_uniform(G->seed, pos, v);
        const float s = z - __logf(-__logf(u));
        if (s > best || (s == best && v < bi)) best = s, bi = v;
      }
    }
    block_best(&best, &bi);
  } else {
    int cnt = 0;
    for (int v = tid; v < V; v += nt) cnt += (scaled_logit_diff(L[v], m, T, invT) > ops::kSampleZMin) ? 1 : 0;
    int nc = 0;
    int off = block_excl_scan(cnt, &nc);
    float* Z = cz + size_t(r) * V;
    int* I = ci + size_t(r) * V;
    for (int v = tid; v < V; v += nt) {
      const float z = scaled_logit_diff(L[v], m, T, invT);
      if (z > ops::kSampleZMin) {
        Z[off] = z;
        I[off] = v;
        ++off;
      }
    }
    __syncthreads();
    uint32_t thr = 0u;
    const int k = G->top_k;
    if (k > 0 && k < nc) {
      int ties = 0;
      const auto key_fn = [&](int i, uint32_t* out_k) {
        *out_k = zkey(Z[i]);
        return true;
      };
      thr = block_radix_kth(nc, k, key_fn, &ties);
    }
    if (G->top_p < 1.f && nc > 0) {
      uint64_t q = 0ULL;
      for (int i = tid; i < nc; i += nt)
        if (zkey(Z[i]) >= thr) q += mass_q(Z[i]);
      const uint64_t total_q = block_sum_u64(q);
      if (total_q > 0ULL) thr = block_radix_top_p(Z, nc, thr, total_q, G->top_p, sh_hist);
    }
    for (int i = tid; i < nc; i += nt) {
      if (zkey(Z[i]) < thr || !ops::allowed(mk, I[i])) continue;
      const float u = ops::sample_uniform(G->seed, pos, I[i]);
      const float s = Z[i] - __logf(-__logf(u));
      if (s > best || (s == best && I[i] < bi)) best = s, bi = I[i];
    }
    block_best(&best, &bi);
  }
  if (bi == INT32_MAX && mk) sample_mask_fallback(L, V, T, invT, G, pos, mk, &best, &bi);
  if (tid == 0) out[r] = bi == INT32_MAX ? 0 : bi;
}

// Multi-CTA sampling for V >= kSampleMultiMinV:
//   1. k_sample_max     (parts x rows): per-slice maximum logit into cz[0..parts).
//   2. k_sample_hist    (parts x rows): global max, then either direct per-slice Gumbel-max (top_k<=0 && top_p>=1)
//                                       or 256-bin coarse histogram of z in (kSampleZMin, 0] (+ exact uint64_t mass
//                                       when top_k<=0 && top_p<1).
//   3. k_sample_bins    (rows):         reduces histograms across parts, picks cutoff bin b_cut, computes per-part
//                                       compaction offsets.
//   4. k_sample_collect (parts x rows): compacts only survivors with bin <= b_cut (skipping empty parts).
//   5. k_sample_final   (rows):         exact top-k / top-p (in-SMEM sort for <=256 survivors, 4-pass radix above)
//                                       and Gumbel-max (+ mask fallback if needed).

__global__ void __launch_bounds__(kSamplePartThreads) k_sample_max(const float* logits, int ld, int V, int parts,
                                                                   const DevGen* G, float* cz) {
  pdl_trigger();
  pdl_wait();
  if (!(G->temperature > 0.f)) return;
  const int p = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int span = (V + parts - 1) / parts;
  const int lo = p * span, hi = min(V, lo + span);
  const float* L = logits + size_t(r) * ld;
  float m = -INFINITY;
  for (int v = lo + tid; v < hi; v += kSamplePartThreads) m = fmaxf(m, L[v]);
  m = block_max(m);
  if (tid == 0) cz[size_t(r) * V + p] = m;
}

__global__ void __launch_bounds__(kSamplePartThreads) k_sample_hist(const float* logits, int ld, int V, int parts,
                                                                    const DevParams* P, int base_add, const DevGen* G,
                                                                    const uint32_t* mask, float* cz, int* ci,
                                                                    const TreeRows* tree, int tree_from) {
  pdl_trigger();
  pdl_wait();
  const float T = G->temperature;
  if (!(T > 0.f)) return;
  __shared__ int sh_cnt[kSampleBins];
  __shared__ unsigned long long sh_mass[kSampleBins];
  const int p = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  float* Z = cz + size_t(r) * V;
  int* I = ci + size_t(r) * V;
  const float m = block_max(tid < parts ? Z[tid] : -INFINITY);
  const float invT = 1.f / T;
  const int span = (V + parts - 1) / parts;
  const int lo = p * span, hi = min(V, lo + span);
  const float* L = logits + size_t(r) * ld;

  if (G->top_k <= 0 && G->top_p >= 1.f) {
    const uint32_t* mk = (G->mask && r == 0) ? mask : nullptr;
    const int64_t pos = int64_t(P->position) + base_add + tree_depth(tree, tree_from + r) - tree_from;
    float best = -INFINITY;
    int bi = INT32_MAX;
    for (int v = lo + tid; v < hi; v += kSamplePartThreads) {
      const float z = scaled_logit_diff(L[v], m, T, invT);
      if (z > ops::kSampleZMin && ops::allowed(mk, v)) {
        const float u = ops::sample_uniform(G->seed, pos, v);
        const float s = z - __logf(-__logf(u));
        if (s > best || (s == best && v < bi)) best = s, bi = v;
      }
    }
    block_best(&best, &bi);
    if (tid == 0) {
      Z[kSamplePartBestOff + p] = best;
      I[kSamplePartBestOff + p] = bi;
    }
    return;
  }

  const bool need_mass = (G->top_k <= 0 && G->top_p < 1.f);
  sh_cnt[tid] = 0;
  if (need_mass) sh_mass[tid] = 0ULL;
  __syncthreads();

  for (int v = lo + tid; v < hi; v += kSamplePartThreads) {
    const float z = scaled_logit_diff(L[v], m, T, invT);
    if (z > ops::kSampleZMin) {
      const int b = sample_bin(z);
      atomicAdd(&sh_cnt[b], 1);
      if (need_mass) atomic_add_u64_agg(sh_mass, b, mass_q(z));
    }
  }
  __syncthreads();

  I[kSampleMetaOff + p * kSampleBins + tid] = sh_cnt[tid];
  if (need_mass) {
    uint32_t* Z_u32 = reinterpret_cast<uint32_t*>(Z);
    const uint64_t q = static_cast<uint64_t>(sh_mass[tid]);
    const int base = kSampleMetaOff + p * (2 * kSampleBins);
    Z_u32[base + tid] = static_cast<uint32_t>(q);
    Z_u32[base + kSampleBins + tid] = static_cast<uint32_t>(q >> 32);
  }
}

__global__ void __launch_bounds__(kSampleBins) k_sample_bins(int V, int parts, const DevGen* G, float* cz, int* ci) {
  pdl_trigger();
  pdl_wait();
  if (!(G->temperature > 0.f)) return;
  __shared__ int sh_pref_cnt[kSampleBins];
  __shared__ uint64_t sh_pref_mass[kSampleBins];
  __shared__ int sh_poff[65];
  __shared__ int sh_mode, sh_bcut, sh_nsurv;
  const int r = blockIdx.x, tid = threadIdx.x;
  float* Z = cz + size_t(r) * V;
  int* I = ci + size_t(r) * V;
  const float m = block_max(tid < parts ? Z[tid] : -INFINITY);
  if (G->top_k <= 0 && G->top_p >= 1.f) {
    if (tid == 0) {
      Z[0] = m;
      I[0] = kSampleDirect;
    }
    return;
  }

  const bool need_mass = (G->top_k <= 0 && G->top_p < 1.f);
  int cnt = 0;
  uint64_t mass = 0ULL;
  const uint32_t* Z_u32_r = reinterpret_cast<const uint32_t*>(Z);
  for (int p = 0; p < parts; ++p) {
    cnt += I[kSampleMetaOff + p * kSampleBins + tid];
    if (need_mass) {
      const int base = kSampleMetaOff + p * (2 * kSampleBins);
      const uint64_t lo32 = Z_u32_r[base + tid];
      const uint64_t hi32 = Z_u32_r[base + kSampleBins + tid];
      mass += lo32 | (hi32 << 32);
    }
  }
  sh_pref_cnt[tid] = block_incl_scan_int(cnt);
  if (need_mass) sh_pref_mass[tid] = block_incl_scan_u64(mass);
  __syncthreads();

  if (tid == 0) {
    const int total_nc = sh_pref_cnt[kSampleBins - 1];
    int mode = kSampleCompact;
    int b_cut = kSampleBins - 1;
    if (total_nc == 0) {
      mode = kSampleEmpty;
      b_cut = 0;
    } else if (G->top_k > 0 && G->top_k < total_nc) {
      int lo = 0, hi = kSampleBins - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh_pref_cnt[mid] >= G->top_k) hi = mid;
        else lo = mid + 1;
      }
      b_cut = lo;
    } else if (need_mass) {
      const uint64_t tot_m = sh_pref_mass[kSampleBins - 1];
      if (tot_m > 0ULL) {
        const double target = fmax(double(G->top_p) * double(tot_m), 1.0);
        int lo = 0, hi = kSampleBins - 1;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if (double(sh_pref_mass[mid]) >= target) hi = mid;
          else lo = mid + 1;
        }
        b_cut = lo;
      }
    }
    int n_surv = (mode == kSampleEmpty) ? 0 : sh_pref_cnt[b_cut];
    if (mode == kSampleCompact && need_mass && b_cut > 0 && n_surv > kSamplePartThreads) {
      // Wide pure-top_p tail: bins 0..b_cut-1 are unconditionally kept (Gumbel-maxed in parallel across
      // parts), so only boundary bin b_cut needs compaction and threshold refinement.
      n_surv = sh_pref_cnt[b_cut] - sh_pref_cnt[b_cut - 1];
      mode = (n_surv > V - kSampleMetaOff) ? kSampleOverflow : kSampleSplitTopP;
    } else if (mode == kSampleCompact && n_surv > V - kSampleMetaOff) {
      mode = kSampleOverflow;
    }
    sh_mode = mode;
    sh_bcut = b_cut;
    sh_nsurv = n_surv;
  }
  __syncthreads();

  if (sh_mode == kSampleCompact || sh_mode == kSampleSplitTopP) {
    int pc = 0;
    if (tid < parts) {
      const int pbase = kSampleMetaOff + tid * kSampleBins;
      if (sh_mode == kSampleSplitTopP) {
        pc = I[pbase + sh_bcut];
      } else {
        for (int b = 0; b <= sh_bcut; ++b) pc += I[pbase + b];
      }
    }
    int tot = 0;
    const int excl = block_excl_scan(pc, &tot);
    if (tid < parts) sh_poff[tid] = excl;
    if (tid == 0) sh_poff[parts] = sh_nsurv;
    __syncthreads();
    if (tid <= parts) I[4 + tid] = sh_poff[tid];
  }
  if (tid == 0) {
    Z[0] = m;
    uint32_t* Z_u32 = reinterpret_cast<uint32_t*>(Z);
    const uint64_t tm = need_mass ? sh_pref_mass[kSampleBins - 1] : 0ULL;
    const uint64_t ma = (sh_mode == kSampleSplitTopP && sh_bcut > 0) ? sh_pref_mass[sh_bcut - 1] : 0ULL;
    Z_u32[2] = static_cast<uint32_t>(tm);
    Z_u32[3] = static_cast<uint32_t>(tm >> 32);
    Z_u32[4] = static_cast<uint32_t>(ma);
    Z_u32[5] = static_cast<uint32_t>(ma >> 32);
    I[0] = sh_mode;
    I[1] = sh_bcut;
    I[2] = sh_nsurv;
    I[3] = sh_pref_cnt[kSampleBins - 1];
  }
}

__global__ void __launch_bounds__(kSamplePartThreads) k_sample_collect(const float* logits, int ld, int V, int parts,
                                                                       const DevParams* P, int base_add,
                                                                       const DevGen* G, const uint32_t* mask, float* cz,
                                                                       int* ci, const TreeRows* tree, int tree_from) {
  pdl_trigger();
  pdl_wait();
  const float T = G->temperature;
  if (!(T > 0.f)) return;
  const int p = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  float* Z = cz + size_t(r) * V;
  int* I = ci + size_t(r) * V;
  const int mode = I[0];
  if (mode != kSampleCompact && mode != kSampleSplitTopP) return;
  const int base_off = I[4 + p];
  const int end_off = I[4 + p + 1];
  if (mode == kSampleCompact && base_off == end_off) return;
  __shared__ int sh_pos;
  if (tid == 0) sh_pos = 0;
  __syncthreads();
  const float m = Z[0], invT = 1.f / T;
  const int b_cut = I[1];
  const int span = (V + parts - 1) / parts;
  const int lo = p * span, hi = min(V, lo + span);
  const float* L = logits + size_t(r) * ld;

  if (mode == kSampleSplitTopP) {
    const uint32_t* mk = (G->mask && r == 0) ? mask : nullptr;
    const int64_t pos = int64_t(P->position) + base_add + tree_depth(tree, tree_from + r) - tree_from;
    float best = -INFINITY;
    int bi = INT32_MAX;
    for (int v = lo + tid; v < hi; v += kSamplePartThreads) {
      const float z = scaled_logit_diff(L[v], m, T, invT);
      if (z <= ops::kSampleZMin) continue;
      const int b = sample_bin(z);
      if (b < b_cut) {
        if (ops::allowed(mk, v)) {
          const float u = ops::sample_uniform(G->seed, pos, v);
          const float s = z - __logf(-__logf(u));
          if (s > best || (s == best && v < bi)) best = s, bi = v;
        }
      } else if (b == b_cut) {
        const int slot = atomicAdd(&sh_pos, 1);
        Z[kSampleMetaOff + base_off + slot] = z;
        I[kSampleMetaOff + base_off + slot] = v;
      }
    }
    block_best(&best, &bi);
    if (tid == 0) {
      Z[kSamplePartBestOff + p] = best;
      I[kSamplePartBestOff + p] = bi;
    }
    return;
  }

  for (int v = lo + tid; v < hi; v += kSamplePartThreads) {
    const float z = scaled_logit_diff(L[v], m, T, invT);
    if (z > ops::kSampleZMin && sample_bin(z) <= b_cut) {
      const int slot = atomicAdd(&sh_pos, 1);
      Z[kSampleMetaOff + base_off + slot] = z;
      I[kSampleMetaOff + base_off + slot] = v;
    }
  }
}

__global__ void __launch_bounds__(kSamplePartThreads) k_sample_final(const float* logits, int ld, int V, int parts,
                                                                     const DevParams* P, int base_add, const DevGen* G,
                                                                     const uint32_t* mask, float* cz, int* ci, int* out,
                                                                     const TreeRows* tree, int tree_from) {
  pdl_trigger();
  pdl_wait();
  const float T = G->temperature;
  if (!(T > 0.f)) return;
  __shared__ uint32_t sh_k[kSamplePartThreads];
  __shared__ float sh_z[kSamplePartThreads];
  __shared__ int sh_i[kSamplePartThreads];
  __shared__ unsigned long long sh_q[kSamplePartThreads];

  const int r = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const uint32_t* mk = (G->mask && r == 0) ? mask : nullptr;
  const float* L = logits + size_t(r) * ld;
  float* Z = cz + size_t(r) * V;
  int* I = ci + size_t(r) * V;
  const float m = Z[0];
  const float invT = 1.f / T;
  const int mode = I[0];
  const int64_t pos = int64_t(P->position) + base_add + tree_depth(tree, tree_from + r) - tree_from;

  float best = -INFINITY;
  int bi = INT32_MAX;

  if (mode == kSampleDirect) {
    if (tid < parts) {
      best = Z[kSamplePartBestOff + tid];
      bi = I[kSamplePartBestOff + tid];
    }
    block_best(&best, &bi);
  } else if (mode != kSampleEmpty) {
    const int b_cut = I[1];
    const int n_surv = I[2];
    const int total_nc = I[3];
    const uint32_t* Z_u32 = reinterpret_cast<const uint32_t*>(Z);
    const uint64_t full_total_mass_q = uint64_t(Z_u32[2]) | (uint64_t(Z_u32[3]) << 32);
    const uint64_t mass_above_bcut = uint64_t(Z_u32[4]) | (uint64_t(Z_u32[5]) << 32);
    const int k = G->top_k;

    if ((mode == kSampleCompact || mode == kSampleSplitTopP) && n_surv <= kSamplePartThreads) {
      int n_sort = 1;
      while (n_sort < n_surv) n_sort <<= 1;
      if (tid < n_surv) {
        const float z = Z[kSampleMetaOff + tid];
        sh_z[tid] = z;
        sh_i[tid] = I[kSampleMetaOff + tid];
        sh_k[tid] = zkey(z);
      } else if (tid < n_sort) {
        sh_z[tid] = -INFINITY;
        sh_i[tid] = INT32_MAX;
        sh_k[tid] = 0u;
      }
      __syncthreads();
      for (int size = 2; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          if (tid < n_sort) {
            const int b = tid ^ stride;
            if (b > tid) {
              const uint32_t ka = sh_k[tid], kb = sh_k[b];
              const int ia = sh_i[tid], ib = sh_i[b];
              const bool b_first = kb > ka || (kb == ka && ib < ia);
              if ((tid & size) == 0 ? b_first : !b_first) {
                const float tz = sh_z[tid];
                sh_k[tid] = kb;
                sh_k[b] = ka;
                sh_z[tid] = sh_z[b];
                sh_z[b] = tz;
                sh_i[tid] = ib;
                sh_i[b] = ia;
              }
            }
          }
          __syncthreads();
        }
      }
      uint32_t thr = 0u;
      if (mode == kSampleCompact && k > 0 && k < total_nc) thr = sh_k[k - 1];
      if (G->top_p < 1.f) {
        const bool keep_k = (tid < n_surv) && (sh_k[tid] >= thr);
        const uint64_t q = keep_k ? mass_q(sh_z[tid]) : 0ULL;
        const uint64_t pref = (mode == kSampleSplitTopP ? mass_above_bcut : 0ULL) + block_incl_scan_u64(q);
        sh_q[tid] = static_cast<unsigned long long>(pref);
        __syncthreads();
        const uint64_t total_q =
            (k <= 0 || mode == kSampleSplitTopP) ? full_total_mass_q : static_cast<uint64_t>(sh_q[kSamplePartThreads - 1]);
        if (total_q > 0ULL) {
          const double target = fmax(double(G->top_p) * double(total_q), 1.0);
          const int hit = block_min_int((keep_k && double(pref) >= target) ? tid : INT32_MAX);
          if (hit < n_surv) thr = sh_k[hit];
        }
      }
      if (mode == kSampleSplitTopP && tid < parts) {
        best = Z[kSamplePartBestOff + tid];
        bi = I[kSamplePartBestOff + tid];
      }
      if (tid < n_surv && sh_k[tid] >= thr && ops::allowed(mk, sh_i[tid])) {
        const float u = ops::sample_uniform(G->seed, pos, sh_i[tid]);
        const float s = sh_z[tid] - __logf(-__logf(u));
        if (s > best || (s == best && sh_i[tid] < bi)) best = s, bi = sh_i[tid];
      }
      block_best(&best, &bi);
    } else if (mode == kSampleOverflow && b_cut == 0) {
      // Every survivor has z == +-0.0f (bin 0): all tie at both top_k and top_p.
      for (int v = tid; v < V; v += nt) {
        const float z = scaled_logit_diff(L[v], m, T, invT);
        if (z >= 0.f && ops::allowed(mk, v)) {
          const float u = ops::sample_uniform(G->seed, pos, v);
          const float s = z - __logf(-__logf(u));
          if (s > best || (s == best && v < bi)) best = s, bi = v;
        }
      }
      block_best(&best, &bi);
    } else {
      float* Z_cur = Z + kSampleMetaOff;
      int* I_cur = I + kSampleMetaOff;
      int n_cur = n_surv;
      bool use_full_mass = (k <= 0 || mode == kSampleSplitTopP);
      const uint64_t init_above = (mode == kSampleSplitTopP) ? mass_above_bcut : 0ULL;
      if (mode == kSampleOverflow) {
        __syncthreads();  // finish reading Z/I metadata before reusing Z[0..V) / I[0..V)
        int cnt = 0;
        for (int v = tid; v < V; v += nt) cnt += (scaled_logit_diff(L[v], m, T, invT) > ops::kSampleZMin) ? 1 : 0;
        int nc = 0;
        int off = block_excl_scan(cnt, &nc);
        for (int v = tid; v < V; v += nt) {
          const float z = scaled_logit_diff(L[v], m, T, invT);
          if (z > ops::kSampleZMin) {
            Z[off] = z;
            I[off] = v;
            ++off;
          }
        }
        __syncthreads();
        Z_cur = Z;
        I_cur = I;
        n_cur = nc;
        use_full_mass = false;
      }
      uint32_t thr = 0u;
      if (mode != kSampleSplitTopP && k > 0 && k < n_cur) {
        int ties = 0;
        const auto key_fn = [&](int i, uint32_t* out_k) {
          *out_k = zkey(Z_cur[i]);
          return true;
        };
        thr = block_radix_kth(n_cur, k, key_fn, &ties);
      }
      if (G->top_p < 1.f && n_cur > 0) {
        uint64_t total_q = full_total_mass_q;
        if (!use_full_mass) {
          uint64_t q = 0ULL;
          for (int i = tid; i < n_cur; i += nt)
            if (zkey(Z_cur[i]) >= thr) q += mass_q(Z_cur[i]);
          total_q = block_sum_u64(q);
        }
        if (total_q > 0ULL) thr = block_radix_top_p(Z_cur, n_cur, thr, total_q, G->top_p, sh_q, init_above);
      }
      if (mode == kSampleSplitTopP && tid < parts) {
        best = Z[kSamplePartBestOff + tid];
        bi = I[kSamplePartBestOff + tid];
      }
      for (int i = tid; i < n_cur; i += nt) {
        if (zkey(Z_cur[i]) < thr || !ops::allowed(mk, I_cur[i])) continue;
        const float u = ops::sample_uniform(G->seed, pos, I_cur[i]);
        const float s = Z_cur[i] - __logf(-__logf(u));
        if (s > best || (s == best && I_cur[i] < bi)) best = s, bi = I_cur[i];
      }
      block_best(&best, &bi);
    }
  }

  if (bi == INT32_MAX && mk) sample_mask_fallback(L, V, T, invT, G, pos, mk, &best, &bi);
  if (tid == 0) out[r] = bi == INT32_MAX ? 0 : bi;
}

void launch_sample(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                   const uint32_t* mask, float* cz, int* ci, int* out, cudaStream_t st, const TreeRows* tree,
                   int tree_from, bool dependent) {
  const dim3 threads(kSamplePartThreads);
  if (V < kSampleMultiMinV) {
    launch_dependent_if(dependent, k_sample_small, dim3(rows), threads, 0, -1, st, logits, ld, V, P, base_add, G, mask,
                        cz, ci, out, tree, tree_from);
    return;
  }
  const int parts = sample_parts_for(V);
  const dim3 grid(parts, rows);
  launch_dependent_if(dependent, k_sample_max, grid, threads, 0, -1, st, logits, ld, V, parts, G, cz);
  launch_dependent_if(dependent, k_sample_hist, grid, threads, 0, -1, st, logits, ld, V, parts, P, base_add, G, mask,
                      cz, ci, tree, tree_from);
  launch_dependent_if(dependent, k_sample_bins, dim3(rows), dim3(kSampleBins), 0, -1, st, V, parts, G, cz, ci);
  launch_dependent_if(dependent, k_sample_collect, grid, threads, 0, -1, st, logits, ld, V, parts, P, base_add, G,
                      mask, cz, ci, tree, tree_from);
  launch_dependent_if(dependent, k_sample_final, dim3(rows), threads, 0, -1, st, logits, ld, V, parts, P, base_add, G,
                      mask, cz, ci, out, tree, tree_from);
}

// The best (value, index) of a block's candidates, one a thread (score_better's order), and the thread holding it.
template <int NT>
__device__ __forceinline__ void block_best_of(float* v, int* i, int* who, float (*sv)[3]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int w = threadIdx.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, *v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, *i, o), ow = __shfl_xor_sync(0xffffffffu, w, o);
    if (score_better(ov, oi, *v, *i)) *v = ov, *i = oi, w = ow;
  }
  if (lane == 0) sv[warp][0] = *v, sv[warp][1] = __int_as_float(*i), sv[warp][2] = __int_as_float(w);
  __syncthreads();
  float bv = sv[0][0];
  int bi = __float_as_int(sv[0][1]), bw = __float_as_int(sv[0][2]);
#pragma unroll
  for (int q = 1; q < NT / 32; ++q)
    if (score_better(sv[q][0], __float_as_int(sv[q][1]), bv, bi))
      bv = sv[q][0], bi = __float_as_int(sv[q][1]), bw = __float_as_int(sv[q][2]);
  __syncthreads();  // sv is rewritten by the next round
  *v = bv, *i = bi, *who = bw;
}

// topk_rows in parallel: grid (kTopkParts, rows).  A block takes a slice of its row: each thread keeps its sorted
// top-16 in registers (compare-and-swap down the list), then 16 rounds of block argmax give the slice's top-16.
constexpr int kTopkPartThreads = 256;
__global__ void __launch_bounds__(kTopkPartThreads) k_topk_part(const float* logits, int ld, int V, float* pv,
                                                                 int* pi) {
  pdl_trigger();
  __shared__ float sv[kTopkPartThreads / 32][3];
  const int r = blockIdx.y, part = blockIdx.x, span = (V + kTopkParts - 1) / kTopkParts;
  const int lo = part * span, hi = min(V, lo + span);
  float lv[kTopMax];
  int li[kTopMax];
#pragma unroll
  for (int q = 0; q < kTopMax; ++q) lv[q] = -INFINITY, li[q] = INT32_MAX;
  const float* L = logits + size_t(r) * ld;
  for (int i = lo + threadIdx.x; i < hi; i += kTopkPartThreads) {
    float cv = L[i];
    int ci = i;
    if (!score_better(cv, ci, lv[kTopMax - 1], li[kTopMax - 1])) continue;
#pragma unroll
    for (int q = 0; q < kTopMax; ++q)
      if (score_better(cv, ci, lv[q], li[q])) {
        const float tv = lv[q];
        const int ti = li[q];
        lv[q] = cv, li[q] = ci, cv = tv, ci = ti;
      }
  }
  float* ov = pv + (size_t(r) * kTopkParts + part) * kTopMax;
  int* oi = pi + (size_t(r) * kTopkParts + part) * kTopMax;
  for (int out = 0; out < kTopMax; ++out) {
    float bv = lv[0];
    int bi = li[0], who;
    block_best_of<kTopkPartThreads>(&bv, &bi, &who, sv);
    if (threadIdx.x == 0) ov[out] = bv, oi[out] = bi;
    if (threadIdx.x == who) {  // its head is taken: the list moves up
#pragma unroll
      for (int q = 0; q + 1 < kTopMax; ++q) lv[q] = lv[q + 1], li[q] = li[q + 1];
      lv[kTopMax - 1] = -INFINITY, li[kTopMax - 1] = INT32_MAX;
    }
  }
}

// Slot `out` of a row's top-k when no score is left (the others NaN): the smallest id its first `out` slots do not
// hold, from *fill up, so a row's ids stay distinct (a row without a score: 0..k-1, as argmax_rows gives 0).
__device__ int unscored_id(const int* ids, int out, int* fill) {
  for (;; ++*fill) {
    bool taken = false;
    for (int q = 0; q < out; ++q) taken |= ids[q] == *fill;
    if (!taken) return (*fill)++;
  }
}

// The slices' candidates of a row (block of kTopkParts * 16 threads, one each): k rounds of block argmax,
// plus optional truncated softmax p_max and top-1/top-2 margin across all kTopkParts * 16 candidates.
__global__ void __launch_bounds__(kTopkParts * kTopMax) k_topk_merge(const float* pv, const int* pi, int k, int* idx,
                                                                      float* val, float* prob, float* margin) {
  pdl_trigger();
  __shared__ float sv[kTopkParts * kTopMax / 32][3];
  __shared__ float sh_m1;
  const int r = blockIdx.x, t = threadIdx.x;
  float v = pv[size_t(r) * kTopkParts * kTopMax + t];
  int i = pi[size_t(r) * kTopkParts * kTopMax + t];
  const float v_orig = v;
  const int i_orig = i;
  const int rounds = (prob || margin) ? max(k, 2) : k;
  float m1 = -INFINITY, m2 = -INFINITY;
  int fill = 0;
  for (int out = 0; out < rounds; ++out) {
    float bv = v;
    int bi = i, who;
    block_best_of<kTopkParts * kTopMax>(&bv, &bi, &who, sv);
    if (out == 0) {
      m1 = bv;
      if (t == 0) sh_m1 = bv;
    } else if (out == 1) {
      m2 = bv;
    }
    if (t == 0 && out < k) {
      idx[r * k + out] = bi == INT32_MAX ? unscored_id(idx + r * k, out, &fill) : bi;
      if (val) val[r * k + out] = bv;
    }
    if (t == who) v = -INFINITY, i = INT32_MAX;
  }
  if (prob) {
    __syncthreads();
    const float z = block_sum((i_orig != INT32_MAX && isfinite(v_orig)) ? expf(v_orig - sh_m1) : 0.f);
    if (t == 0) prob[r] = z > 0.f ? 1.f / z : 0.f;
  }
  if (margin && t == 0) margin[r] = (isfinite(m1) && isfinite(m2)) ? (m1 - m2) : 0.f;
}

// One block per row: per-thread sorted top-16 over a strided slice, then k rounds of block argmax.

__global__ void __launch_bounds__(512) k_topk(const float* logits, int ld, int V, int k, int* idx, float* val,
                                              float* prob, float* margin) {
  pdl_trigger();
  __shared__ float sv[512];
  __shared__ int si[512], st[512];
  __shared__ float sh_m1;
  const int r = blockIdx.x, tid = threadIdx.x;
  const int need = (prob || margin) ? min(V, max(k, 2)) : k;
  float lv[kTopMax];
  int li[kTopMax];
#pragma unroll
  for (int i = 0; i < kTopMax; ++i) {
    lv[i] = -INFINITY;
    li[i] = INT32_MAX;
  }
  for (int i = tid; i < V; i += blockDim.x) {
    const float v = logits[size_t(r) * ld + i];
    if (!score_better(v, i, lv[need - 1], li[need - 1])) continue;
    int p = need - 1;
    while (p > 0 && score_better(v, i, lv[p - 1], li[p - 1])) {
      lv[p] = lv[p - 1];
      li[p] = li[p - 1];
      --p;
    }
    lv[p] = v;
    li[p] = i;
  }
  int head = 0, fill = 0;
  float m1 = -INFINITY, m2 = -INFINITY;
  for (int out = 0; out < need; ++out) {
    sv[tid] = head < need ? lv[head] : -INFINITY;
    si[tid] = head < need ? li[head] : INT32_MAX;
    st[tid] = tid;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
      if (tid < s && score_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
        sv[tid] = sv[tid + s];
        si[tid] = si[tid + s];
        st[tid] = st[tid + s];
      }
      __syncthreads();
    }
    if (tid == 0) {
      if (out == 0) {
        m1 = sv[0];
        sh_m1 = sv[0];
      } else if (out == 1) {
        m2 = sv[0];
      }
      if (out < k) {
        idx[r * k + out] = si[0] == INT32_MAX ? unscored_id(idx + r * k, out, &fill) : si[0];
        if (val) val[r * k + out] = sv[0];
      }
    }
    if (tid == st[0]) ++head;
    __syncthreads();
  }
  if (prob) {
    float ez = 0.f;
    for (int i = tid; i < V; i += blockDim.x) ez += expf(logits[size_t(r) * ld + i] - sh_m1);
    const float z = block_sum(ez);
    if (tid == 0) prob[r] = z > 0.f ? 1.f / z : 0.f;
  }
  if (margin && tid == 0) margin[r] = (isfinite(m1) && isfinite(m2)) ? (m1 - m2) : 0.f;
}

// topk_rows past kTopMax: one block of 1024 threads a row.  A radix select (block_radix_kth, on float_order_u32
// keys) finds the k-th largest value's key T and how many of the values equal to it the top k takes (the lowest
// indices: each thread takes a contiguous slice, so a scan of their counts orders them); the k are then sorted best
// first (block_sort_best_first).
constexpr int kTopWideThreads = 1024;
__global__ void __launch_bounds__(kTopWideThreads) k_topk_wide(const float* logits, int ld, int V, int k, int* idx,
                                                                float* val, float* prob, float* margin) {
  pdl_trigger();
  constexpr int kSort = kWalkMax;  // a power of two
  __shared__ int scan[kTopWideThreads];
  __shared__ float sv[kSort];
  __shared__ int si[kSort];
  __shared__ int n_gt;
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* L = logits + size_t(r) * ld;
  if (tid == 0) n_gt = 0;
  int eq_take;
  const auto key = [&](int i, uint32_t* k) {
    *k = float_order_u32(L[i]);
    return true;
  };
  const uint32_t T = block_radix_kth(V, k, key, &eq_take);
  const int gt = k - eq_take;
  const int span = (V + blockDim.x - 1) / blockDim.x, lo = min(V, tid * span), hi = min(V, lo + span);
  int eq = 0;
  for (int i = lo; i < hi; ++i) eq += float_order_u32(L[i]) == T;
  scan[tid] = eq;
  __syncthreads();
  for (int off = 1; off < int(blockDim.x); off <<= 1) {
    const int add = tid >= off ? scan[tid - off] : 0;
    __syncthreads();
    scan[tid] += add;
    __syncthreads();
  }
  int rank = scan[tid] - eq;
  for (int i = lo; i < hi; ++i) {
    const uint32_t key = float_order_u32(L[i]);
    if (key > T) {
      const int slot = atomicAdd(&n_gt, 1);
      sv[slot] = L[i], si[slot] = i;
    } else if (key == T) {
      if (rank < eq_take) sv[gt + rank] = L[i], si[gt + rank] = i;
      ++rank;
    }
  }
  for (int i = k + tid; i < kSort; i += blockDim.x) sv[i] = -INFINITY, si[i] = INT32_MAX;  // after every value
  __syncthreads();
  block_sort_best_first(sv, si, kSort);
  for (int o = tid; o < k; o += blockDim.x) {
    idx[size_t(r) * k + o] = si[o];
    if (val) val[size_t(r) * k + o] = sv[o];
  }
  if (prob) {
    float ez = 0.f;
    for (int i = tid; i < V; i += blockDim.x) ez += expf(L[i] - sv[0]);
    const float z = block_sum(ez);
    if (tid == 0) prob[r] = z > 0.f ? 1.f / z : 0.f;
  }
  if (margin && tid == 0) margin[r] = sv[0] - sv[1];
}

// ---- penalties (ops/sampling/sampling.h) -------------------------------------------------------
// grid: rows; block 256.  The tokens the reply has are spread over the
// threads; the drafts before the row that the reply does not have are few
// (at most 63, a tree's depth) and go to thread 0.  The two sets are disjoint, so no logit is
// written twice, and each gets ops::penalty of its whole count in one step.
// The drafts before row r: rows 1 .. r of a chain, a tree's row's ancestors.
__global__ void k_penalize(float* logits, int ld, int V, const DevGen* G, const int* count,
                           const int* seen, const int* n_seen, const int* round_drafts, const TreeRows* tree,
                           int tree_from) {
  pdl_trigger();
  const float presence = G->presence, frequency = G->frequency;
  if (presence == 0.f && frequency == 0.f) return;
  const int r = tree_from + int(blockIdx.x), nd = round_drafts ? tree_depth(tree, r) : 0, ns = *n_seen;
  int drafts[FLYX_MAX_WIDE_ROWS];
  for (int j = 0; j < nd; ++j) drafts[j] = round_drafts[tree_row(tree, r, j + 1) - 1];
  float* L = logits + size_t(blockIdx.x) * ld;
  for (int i = threadIdx.x; i < ns; i += blockDim.x) {
    const int v = seen[i];
    int c = count[v];
    for (int j = 0; j < nd; ++j) c += drafts[j] == v ? 1 : 0;
    L[v] -= ops::penalty(presence, frequency, c);
  }
  if (threadIdx.x != 0) return;
  for (int j = 0; j < nd; ++j) {
    const int d = drafts[j];
    if (d < 0 || d >= V || count[d] > 0) continue;
    int c = 0;
    bool first = true;
    for (int k = 0; k < nd; ++k)
      if (drafts[k] == d) {
        first = first && k >= j;
        ++c;
      }
    if (first) L[d] -= ops::penalty(presence, frequency, c);
  }
}

// A token the reply now has.
__device__ void count_token(const DevGen* G, Reply reply, int t) {
  if (G->presence == 0.f && G->frequency == 0.f) return;
  if (reply.count[t]++ == 0) reply.seen[(*reply.n_seen)++] = t;
}

__device__ flyx_round_result* new_entry(DevParams* P, flyx_round_result* ring) {
  const unsigned long long seq = ++P->seq_no;
  flyx_round_result* e = ring + (seq % kRing);
  memset(e, 0, sizeof(*e));
  e->seq_no = seq;
  return e;
}

// A sequence's accept of a chain round by one warp: k_accept's, and k_accept_seqs' for its sequence (the same code in
// both).  ops::accepted_drafts' count from every draft's test at once (lane i drafts i and i + 32: a ballot, its first
// miss), the entry new_entry's (zeroed, then its fields), and on lane 0 what goes in order: the reply's counts
// (count_token), then the parameters (fold_due: P->fold_due, a round that accepts leaving its fold to the next round's
// start).  The bytes of P, the ring and the reply are those one thread gives.  The reads that wait on nothing go out
// together before the entry's first store (P's fields, the request's, the first kAcceptThreads choices (the round's
// width + 1) and drafts a lane each, the drafts' confidences): the accept is a few round trips to memory, not one a
// field.
constexpr int kAcceptThreads = 32;
__device__ __forceinline__ void accept_round(DevParams* P, const DevGen* G, const int* drafts, const int* choice,
                                             int width, flyx_round_result* ring, Reply reply,
                                             const float* draft_prob, const float* draft_margin, int fold_due) {
  const int lane = int(threadIdx.x);
  const unsigned long long seq = P->seq_no + 1;
  const int stopped = P->stopped, position = P->position, round = P->round;
  const int n_stop = G->n_stop, limit = G->limit, max_ctx = G->max_ctx;
  const int nc = width < FLYX_MAX_ROWS ? width : FLYX_MAX_ROWS;
  static_assert(FLYX_MAX_ROWS <= kAcceptThreads, "a lane a draft's confidence");
  const int c0 = lane <= width ? choice[lane] : 0, d0 = lane < width ? drafts[lane] : 0;
  const float prob = draft_prob && lane < nc ? draft_prob[lane] : 0.f;
  const float margin = draft_margin && lane < nc ? draft_margin[lane] : 0.f;
  flyx_round_result* e = ring + (seq % kRing);
  uint32_t* words = reinterpret_cast<uint32_t*>(e);
  for (int i = lane; i < int(sizeof(flyx_round_result) / sizeof(uint32_t)); i += kAcceptThreads) words[i] = 0;
  __syncwarp();  // the zeros before the fields, and every lane's reads of P before lane 0 writes it
  if (stopped) {
    if (lane == 0) {
      P->seq_no = seq;
      P->noop = 1;
      e->seq_no = seq;
      e->stopped = 1;
      e->position = position;
    }
    return;
  }
  int n = width;
  for (int base = 0; base < width; base += kAcceptThreads) {
    const int i = base + lane;
    bool miss = false;
    if (i < width) {
      const int c = base == 0 ? c0 : choice[i];
      miss = (base == 0 ? d0 : drafts[i]) != c || ops::stop_token(G->stop, n_stop, c);
    }
    const unsigned misses = __ballot_sync(0xffffffffu, miss);
    if (misses) {
      n = base + __ffs(int(misses)) - 1;
      break;
    }
  }
  for (int i = lane; i <= n; i += kAcceptThreads) e->tokens[i] = i < kAcceptThreads ? c0 : choice[i];
  for (int i = lane; i < width; i += kAcceptThreads)
    e->drafts[i] = i < kAcceptThreads ? d0 : drafts[i], e->parents[i] = i - 1;
  if (draft_prob && lane < nc) e->draft_prob[lane] = prob;
  if (draft_margin && lane < nc) e->draft_margin[lane] = margin;
  const int held = __shfl_sync(0xffffffffu, c0, n % kAcceptThreads);  // choice[n] where n < kAcceptThreads
  if (lane != 0) return;
  e->seq_no = seq;
  e->n_tokens = n + 1;
  e->n_accepted = n;
  e->n_drafts = width;
  for (int i = 0; i <= n; ++i) count_token(G, reply, choice[i]);
  const int last = n < kAcceptThreads ? held : choice[n], at = position + n + 1;
  const int ends = ops::reply_ends(last, at, limit, max_ctx, G->stop, n_stop);
  P->seq_no = seq;
  P->noop = 0;
  P->last_n = n;
  P->last_slot = flyx_round_slot(round);
  P->last_round = round;
  P->start = position;
  P->position = at;
  P->anchor = last;
  P->round = round + 1;
  P->stopped = ends;
  P->fold_due = fold_due;
  e->stopped = ends;
  e->position = at;
}

// block kAcceptThreads.
__global__ void k_accept(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                         flyx_round_result* ring, Reply reply, const float* draft_prob, const float* draft_margin,
                         int fold_due) {
  pdl_trigger();
  pdl_wait();
  accept_round(P, G, drafts, choice, width, ring, reply, draft_prob, draft_margin, fold_due);
}

// grid: sequences; block kAcceptThreads.  Sequence blockIdx.x's accept (accept_seqs: sequences without a gated delta
// net).
__global__ void k_accept_seqs(const __grid_constant__ AcceptSeqs t) {
  pdl_trigger();
  const AcceptSeq& q = t.e[blockIdx.x];
  accept_round(q.P, q.G, q.drafts, q.choice, q.width, q.ring, q.reply, q.draft_prob, q.draft_margin, 0);
}

// grid: rows; block 1024.  A row's distribution for the relaxed acceptance rules (ops::relaxed_qualifies): with
// z = (logit - max) / T (T = 1 when greedy), stats[3 r ..] = {max, Z = sum exp(z), H = log Z - sum(exp(z) z) / Z}.
// Off (both rules 0): nothing.
__global__ void __launch_bounds__(kSampleThreads) k_row_stats(const float* logits, int ld, int V, const DevGen* G,
                                                              float* stats) {
  pdl_trigger();
  if (!(G->accept_min_p > 0.f) && !(G->accept_typical > 0.f)) return;
  const int r = blockIdx.x;
  const float* L = logits + size_t(r) * ld;
  const float invT = G->temperature > 0.f ? 1.f / G->temperature : 1.f;
  float m = -INFINITY;
  for (int v = threadIdx.x; v < V; v += blockDim.x) m = fmaxf(m, L[v]);
  m = block_max(m);
  float z0 = 0.f, z1 = 0.f;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    const float z = scaled_logit(L[v] - m, G->temperature, invT), e = __expf(z);
    z0 += e;
    if (e > 0.f) z1 += e * z;  // a zero-probability token contributes zero, including when z is -infinity
  }
  z0 = block_sum(z0);
  z1 = block_sum(z1);
  if (threadIdx.x == 0) {
    stats[3 * r] = m;
    stats[3 * r + 1] = z0;
    stats[3 * r + 2] = __logf(z0) - z1 / z0;
  }
}

// A thread a draft: each draft's logit in its parent's row, for the parents among the rows the logits hold (child_logits).
__global__ void k_child_logits(const float* logits, int ld, int from, int rows, const int* drafts, int width,
                               const TreeRows* tree, float* z) {
  pdl_trigger();
  const bool on = tree_on(tree);
  for (int c = 1 + int(threadIdx.x); c <= width; c += blockDim.x) {
    const int at = on ? int(tree->path[c][tree->depth[c] - 1]) : c - 1;
    if (at >= from && at < from + rows) z[c - 1] = logits[size_t(at - from) * ld + drafts[c - 1]];
  }
}

// A round's accept by ops::accept_tree: a tree's rows (tree non-null), else a chain; exact matching unless the
// request asks for relaxed rules (stats from k_row_stats, the logits the head chose from).
__global__ void k_accept_tree(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                              flyx_round_result* ring, Reply reply, TreeRows* tree, const float* logits, int ld,
                              const float* stats, const float* draft_prob, const float* draft_margin) {
  pdl_trigger();
  flyx_round_result* e = new_entry(P, ring);
  if (tree) tree->n_taken = 0;
  if (P->stopped) {
    P->noop = 1;
    e->stopped = 1;
    e->position = P->position;
    return;
  }
  P->noop = 0;
  const bool relaxed = logits && (G->accept_min_p > 0.f || G->accept_typical > 0.f);
  const bool on = tree_on(tree);
  auto parent = [&](int c) { return on ? int(tree->path[c][tree->depth[c] - 1]) : c - 1; };
  const float invT = G->temperature > 0.f ? 1.f / G->temperature : 1.f;
  auto prob_z = [&](int at, int c) {  // ld 0: a wide round's, the child's logit gathered (child_logits)
    const float l = ld ? logits[size_t(at) * ld + drafts[c - 1]] : logits[c - 1];
    return scaled_logit(l - stats[3 * at], G->temperature, invT);
  };
  auto qualifies = [&](int at, int c) {
    return ops::relaxed_qualifies(prob_z(at, c), stats[3 * at + 1], stats[3 * at + 2], G->accept_min_p,
                                  G->accept_typical);
  };
  int taken[FLYX_MAX_WIDE_ROWS];
  int32_t tokens[FLYX_MAX_WIDE_ROWS];
  // Not past the context's end (a round of more than FLYX_MAX_ROWS rows; a round of 16 started where flyx_room holds
  // never reaches it): the round in flight behind it then writes its rows inside the K/V cap.
  const int n = ops::accept_tree(width + 1, parent, drafts, choice, relaxed, qualifies, prob_z, G->stop, G->n_stop,
                                 taken, tokens, G->max_ctx - P->position);
  e->n_tokens = n + 1;
  e->n_accepted = n;
  for (int i = 0; i <= n; ++i) {
    e->tokens[i] = tokens[i];
    count_token(G, reply, tokens[i]);
  }
  e->n_drafts = width;
  for (int i = 0; i < width; ++i) e->drafts[i] = drafts[i], e->parents[i] = parent(i + 1) - 1;
  const int nc = width < FLYX_MAX_ROWS ? width : FLYX_MAX_ROWS;
  if (draft_prob)
    for (int i = 0; i < nc; ++i) e->draft_prob[i] = draft_prob[i];
  if (draft_margin)
    for (int i = 0; i < nc; ++i) e->draft_margin[i] = draft_margin[i];
  if (tree) {
    for (int i = 0; i <= n; ++i) tree->taken[i] = taken[i];
    tree->n_taken = n;
  }
  P->last_n = n;
  P->last_slot = flyx_round_slot(P->round);
  P->last_round = P->round;
  P->start = P->position;
  P->position += n + 1;
  P->anchor = tokens[n];
  P->round += 1;
  P->stopped = ops::reply_ends(tokens[n], P->position, G->limit, G->max_ctx, G->stop, G->n_stop);
  e->stopped = P->stopped;
  e->position = P->position;
}

__global__ void k_prefill_done(DevParams* P, int n, const int* choice, int sample, flyx_round_result* ring,
                               const DevGen* G, Reply reply) {
  pdl_trigger();
  P->position += n;
  P->context_end = P->position;  // the pass ran its block drafter's context step on its rows (flyx_seq::KeptTaps)
  P->stopped = 0;
  P->noop = 0;
  if (sample) {
    P->anchor = choice[0];
    count_token(G, reply, choice[0]);
    flyx_round_result* e = new_entry(P, ring);
    e->n_tokens = 1;
    e->tokens[0] = P->anchor;
    e->position = P->position;
  }
}

// ---- exact logprobs + deterministic top-K (ABI 145) --------------------------------------------------
constexpr int kLogprobsThreads = 256;
static_assert(sizeof(flyx_token_logprob) % sizeof(uint32_t) == 0,
              "flyx_token_logprob size must be a multiple of 4 bytes");
constexpr int kLogprobWords = int(sizeof(flyx_token_logprob) / sizeof(uint32_t));

__device__ inline bool lp_better(float va, int ia, float vb, int ib) {
  if (ia == INT32_MAX) return false;
  if (ib == INT32_MAX) return true;
  const bool na = isnan(va), nb = isnan(vb);
  if (na && nb) return ia < ib;
  if (na != nb) return !na;
  if (va != vb) return va > vb;
  return ia < ib;
}

__global__ void k_logprobs_rows(const float* __restrict__ logits, int ld, int V,
                                const int32_t* __restrict__ target_ids, int top_k_arg,
                                flyx_token_logprob* __restrict__ out, const DevGen* G) {
  pdl_trigger();
  if (G && !G->want_logprobs) return;
  const int r = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_warps = kLogprobsThreads >> 5;

  const int32_t target = target_ids ? target_ids[r] : -1;
  if (!G && target_ids && target < 0) return;

  const int raw_k = G ? G->top_logprobs : top_k_arg;
  int K = raw_k < 0 ? 0 : raw_k;
  if (K > FLYX_MAX_TOP_LOGPROBS) K = FLYX_MAX_TOP_LOGPROBS;
  if (K > V) K = V;

  const float* __restrict__ L = logits + size_t(r) * size_t(ld);

  __shared__ float sh_f[8];
  __shared__ int sh_has[8];
  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  __shared__ float sh_max;
  __shared__ float sh_log_ws;
  __shared__ int sh_win;
  __shared__ int sh_finite;
  __shared__ int sh_any;

  // Pass 1: exact row max (ignoring NaN unless every logit is NaN).
  float local_max = -INFINITY;
  int local_has = 0;
  for (int v = tid; v < V; v += kLogprobsThreads) {
    const float z = L[v];
    if (!isnan(z)) {
      if (!local_has || z > local_max) local_max = z;
      local_has = 1;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_down_sync(0xffffffffu, local_max, o);
    const int oh = __shfl_down_sync(0xffffffffu, local_has, o);
    if (oh && (!local_has || om > local_max)) {
      local_max = om;
      local_has = 1;
    }
  }
  if (lane == 0) {
    sh_f[warp] = local_max;
    sh_has[warp] = local_has;
  }
  __syncthreads();
  if (warp == 0) {
    float wm = lane < n_warps ? sh_f[lane] : -INFINITY;
    int wh = lane < n_warps ? sh_has[lane] : 0;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float om = __shfl_down_sync(0xffffffffu, wm, o);
      const int oh = __shfl_down_sync(0xffffffffu, wh, o);
      if (oh && (!wh || om > wm)) {
        wm = om;
        wh = 1;
      }
    }
    if (lane == 0) {
      sh_max = wm;
      sh_any = wh;
      sh_finite = (wh && isfinite(wm)) ? 1 : 0;
    }
  }
  __syncthreads();
  const float m = sh_max;
  const bool any_non_nan = sh_any != 0;
  const bool finite_m = sh_finite != 0;

  // Pass 2: sum(exp(z - m)) and per-thread sorted top-K in registers (zero modification of logits).
  float local_v[FLYX_MAX_TOP_LOGPROBS];
  int local_i[FLYX_MAX_TOP_LOGPROBS];
  int local_n = 0;
  float local_sum = 0.f;

  for (int v = tid; v < V; v += kLogprobsThreads) {
    const float z = L[v];
    if (finite_m && !isnan(z)) local_sum += expf(z - m);
    if (K > 0) {
      if (local_n < K) {
        int pos = local_n++;
        while (pos > 0 && lp_better(z, v, local_v[pos - 1], local_i[pos - 1])) {
          local_v[pos] = local_v[pos - 1];
          local_i[pos] = local_i[pos - 1];
          --pos;
        }
        local_v[pos] = z;
        local_i[pos] = v;
      } else if (lp_better(z, v, local_v[K - 1], local_i[K - 1])) {
        int pos = K - 1;
        while (pos > 0 && lp_better(z, v, local_v[pos - 1], local_i[pos - 1])) {
          local_v[pos] = local_v[pos - 1];
          local_i[pos] = local_i[pos - 1];
          --pos;
        }
        local_v[pos] = z;
        local_i[pos] = v;
      }
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, o);
  if (lane == 0) sh_f[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float ws = lane < n_warps ? sh_f[lane] : 0.f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) ws += __shfl_down_sync(0xffffffffu, ws, o);
    if (lane == 0) {
      const float qnan = __int_as_float(0x7fc00000);
      const float log_ws_val = finite_m ? logf(ws) : 0.f;
      sh_log_ws = log_ws_val;
      flyx_token_logprob* dst = out + r;
      if (target >= 0 && target < V) {
        const float zt = L[target];
        if (isnan(zt)) {
          dst->logprob = qnan;
        } else if (finite_m) {
          dst->logprob = (zt - m) - log_ws_val;
        } else if (any_non_nan && m == -INFINITY) {
          dst->logprob = -INFINITY;
        } else {
          dst->logprob = qnan;
        }
      } else {
        dst->logprob = 0.f;
      }
      dst->n_top = K;
      for (int j = K; j < FLYX_MAX_TOP_LOGPROBS; ++j) {
        dst->top_ids[j] = 0;
        dst->top_logprobs[j] = 0.f;
      }
    }
  }
  __syncthreads();
  const float log_ws = sh_log_ws;

  // Pass 3: K rounds of deterministic block-wide best extraction (descending logit, ascending ID tie-break).
  int cur = 0;
  for (int j = 0; j < K; ++j) {
    float bv = cur < local_n ? local_v[cur] : -INFINITY;
    int bi = cur < local_n ? local_i[cur] : INT32_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, o);
      const int oi = __shfl_down_sync(0xffffffffu, bi, o);
      if (lp_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      sh_v[warp] = bv;
      sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float wv = lane < n_warps ? sh_v[lane] : -INFINITY;
      int wi = lane < n_warps ? sh_i[lane] : INT32_MAX;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, wv, o);
        const int oi = __shfl_down_sync(0xffffffffu, wi, o);
        if (lp_better(ov, oi, wv, wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        const float qnan = __int_as_float(0x7fc00000);
        sh_win = wi;
        flyx_token_logprob* dst = out + r;
        dst->top_ids[j] = wi;
        if (isnan(wv)) {
          dst->top_logprobs[j] = qnan;
        } else if (finite_m) {
          dst->top_logprobs[j] = (wv - m) - log_ws;
        } else if (any_non_nan && m == -INFINITY) {
          dst->top_logprobs[j] = -INFINITY;
        } else {
          dst->top_logprobs[j] = qnan;
        }
      }
    }
    __syncthreads();
    if (cur < local_n && local_i[cur] == sh_win) ++cur;
  }
}

__global__ void k_gather_accepted_logprobs(const DevParams* P, const DevGen* G, const flyx_round_result* ring_dev,
                                           const TreeRows* tree, const flyx_token_logprob* __restrict__ row_lp,
                                           flyx_token_logprob* __restrict__ ring_lp_dev,
                                           flyx_token_logprob* __restrict__ ring_lp_host_dev, int stride,
                                           int single_row) {
  pdl_trigger();
  if (G && !G->want_logprobs) return;
  const size_t slot = size_t(P->seq_no % kRing);
  const flyx_round_result* e = ring_dev + slot;
  const int n = e->n_tokens;
  if (n <= 0) return;
  const int cap = n < stride ? n : stride;
  const bool use_tree = !single_row && tree_on(tree);
  uint32_t* dev_base = ring_lp_dev ? reinterpret_cast<uint32_t*>(ring_lp_dev + slot * size_t(stride)) : nullptr;
  uint32_t* host_base =
      ring_lp_host_dev ? reinterpret_cast<uint32_t*>(ring_lp_host_dev + slot * size_t(stride)) : nullptr;
  for (int i = 0; i < cap; ++i) {
    const int src_row = single_row ? 0 : (use_tree ? int(tree->taken[i]) : i);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(row_lp + src_row);
    uint32_t* d_dst = dev_base ? dev_base + size_t(i) * kLogprobWords : nullptr;
    uint32_t* h_dst = host_base ? host_base + size_t(i) * kLogprobWords : nullptr;
    for (int w = int(threadIdx.x); w < kLogprobWords; w += int(blockDim.x)) {
      const uint32_t v = src[w];
      if (d_dst) d_dst[w] = v;
      if (h_dst) h_dst[w] = v;
    }
  }
  if (host_base) __threadfence_system();
}

}  // namespace

void argmax_rows(const float* logits, int ld, int V, int* out, int rows, float* scratch, int* iscratch,
                 cudaStream_t st) {
  const int chunks = ceil_div(V, kArgChunk);
  k_argmax_partial<<<dim3(rows, chunks), 256, 0, st>>>(logits, ld, V, scratch, iscratch, nullptr, nullptr, 0);
  k_argmax_final<<<rows, 32, 0, st>>>(scratch, iscratch, chunks, out, nullptr, 0);
}

void choose_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, float* scratch, int* iscratch, int* out, cudaStream_t st,
                 const TreeRows* tree, int tree_from, ChooseBy by, bool screened, bool dependent) {
  // Each kernel reads G and returns early where it is not the way G chooses, the argmax also where the head's screen
  // chose (screened).
  if (by != ChooseBy::sampled) {
    const int chunks = ceil_div(V, kArgChunk);
    launch_dependent_if(dependent, k_argmax_partial, dim3(rows, chunks), dim3(256), 0, -1, st, logits, ld, V, scratch,
                        iscratch, G, mask, int(screened));
    launch_dependent_if(dependent, k_argmax_final, dim3(rows), dim3(32), 0, -1, st, scratch, iscratch, chunks, out, G,
                        int(screened));
  }
  if (by != ChooseBy::greedy)
    launch_sample(logits, ld, V, rows, P, base_add, G, mask, cz, ci, out, st, tree, tree_from, dependent);
}

void sample_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, int* out, cudaStream_t st, const TreeRows* tree,
                 int tree_from) {
  if (rows <= 0 || !G || !P) return;
  launch_sample(logits, ld, V, rows, P, base_add, G, mask, cz, ci, out, st, tree, tree_from, false);
}

void penalize_rows(float* logits, int ld, int V, int rows, const DevGen* G, Reply reply, const int* drafts,
                   cudaStream_t st, const TreeRows* tree, int tree_from) {
  k_penalize<<<rows, 256, 0, st>>>(logits, ld, V, G, reply.count, reply.seen, reply.n_seen, drafts, tree, tree_from);
}

void row_stats(const float* logits, int ld, int V, int rows, const DevGen* G, float* stats, cudaStream_t st) {
  k_row_stats<<<rows, kSampleThreads, 0, st>>>(logits, ld, V, G, stats);
}

void child_logits(const float* logits, int ld, int from, int rows, const int* drafts, int width, const TreeRows* tree,
                  float* z, cudaStream_t st) {
  k_child_logits<<<1, FLYX_MAX_WIDE_ROWS, 0, st>>>(logits, ld, from, rows, drafts, width, tree, z);
}

void topk_rows(const float* logits, int ld, int V, int k, int* idx, float* val, int rows, cudaStream_t st,
               float* part_v, int* part_i, int part_rows, float* prob, float* margin) {
  if (k > kTopMax) {
    if (k > kWalkMax || k > V) throw std::runtime_error("topk_rows: k out of range");
    k_topk_wide<<<rows, kTopWideThreads, 0, st>>>(logits, ld, V, k, idx, val, prob, margin);
    return;
  }
  if (part_v && part_i && rows <= part_rows && k <= kTopMax && V >= kTopkParts * kTopMax) {
    k_topk_part<<<dim3(kTopkParts, rows), kTopkPartThreads, 0, st>>>(logits, ld, V, part_v, part_i);
    k_topk_merge<<<rows, kTopkParts * kTopMax, 0, st>>>(part_v, part_i, k, idx, val, prob, margin);
    return;
  }
  k_topk<<<rows, 512, 0, st>>>(logits, ld, V, k, idx, val, prob, margin);
}

void accept(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
            flyx_round_result* ring, Reply reply, cudaStream_t st, const float* draft_prob,
            const float* draft_margin, bool fold_due, bool dependent) {
  launch_dependent_if(dependent, k_accept, dim3(1), dim3(kAcceptThreads), 0, -1, st, P, G, drafts, choice, width, ring,
                      reply, draft_prob, draft_margin, int(fold_due));
}

void accept_seqs(const AcceptSeq* seqs, int n, cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("accept_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  AcceptSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  k_accept_seqs<<<n, kAcceptThreads, 0, st>>>(t);
}

void accept_tree(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                 flyx_round_result* ring, Reply reply, TreeRows* tree, const float* logits, int ld,
                 const float* stats, cudaStream_t st, const float* draft_prob, const float* draft_margin) {
  k_accept_tree<<<1, 1, 0, st>>>(P, G, drafts, choice, width, ring, reply, tree, logits, ld, stats, draft_prob,
                                 draft_margin);
}

void prefill_done(DevParams* P, int n, const int* choice, int sample, flyx_round_result* ring, const DevGen* G,
                  Reply reply, cudaStream_t st) {
  k_prefill_done<<<1, 1, 0, st>>>(P, n, choice, sample, ring, G, reply);
}

void logprobs_rows(const float* logits, int ld, int V, int rows, const int32_t* target_ids, int top_k,
                   flyx_token_logprob* out, cudaStream_t st, const DevGen* G) {
  if (rows <= 0 || V <= 0 || !logits || !out) return;
  k_logprobs_rows<<<rows, kLogprobsThreads, 0, st>>>(logits, ld, V, target_ids, top_k, out, G);
}

void gather_accepted_logprobs(const DevParams* P, const DevGen* G, const flyx_round_result* ring_dev,
                              const TreeRows* tree, const flyx_token_logprob* row_lp,
                              flyx_token_logprob* ring_lp_dev, flyx_token_logprob* ring_lp_host_dev, int stride,
                              bool single_row, cudaStream_t st) {
  if (!P || !ring_dev || !row_lp || stride <= 0 || (!ring_lp_dev && !ring_lp_host_dev)) return;
  k_gather_accepted_logprobs<<<1, 64, 0, st>>>(P, G, ring_dev, tree, row_lp, ring_lp_dev, ring_lp_host_dev, stride,
                                               single_row ? 1 : 0);
}

}  // namespace flyx::cuda
