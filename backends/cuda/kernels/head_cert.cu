// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The certified output head. gemm_fp8_skinny scores the vocabulary with an e4m3 copy of the head.
// A column survives if its score interval reaches a row's key: a greedy row's largest lower bound, a
// sampled row's (below) at most the row's top_k-th largest exact score.
// gemm_skinny_cols scores those columns with gemm_skinny3's bits and the rest become -inf.
//
// For a weight row w_n and its scaled e4m3 copy q_n, let xs = bf16(x) on the sliced path and
// xs = x on the three-part path. In exact arithmetic x.w_n - xs.q_n = x.(w_n - q_n) + (x - xs).q_n.
// Cauchy-Schwarz on each term, with an allowance for the two GEMMs' arithmetic, gives
//   |gemm_skinny3(x, w_n) - gemm_fp8_skinny(x, q_n)|
//     <= ||x|| (||w_n - q_n|| + kHeadCertRounding (||w_n|| + ||q_n||)) + ||x - xs|| ||q_n||.
// The 1e-3 allowance covers split and float32 GEMM arithmetic at head widths (K * 2^-23 is
// about 6.1e-4 at K = 5120, even before partitioning K). On the sliced path accumulation uses
// xs, up to 1 + 2^-8 times the magnitude of x for normal inputs. The last term covers the
// actual loss of the activation residual and vanishes on the three-part path. What the allowance
// leaves over the GEMMs' arithmetic is far more than the rounding of a bound's own sum, so every
// exact score lies in [lower bound, upper bound] as k_cert_lower and k_cert_select compute them.
//
// A greedy row chooses its largest score: every column whose score can reach the row's largest lower
// bound is scored exactly, so the largest is too, and no other column can tie it.
//
// A sampled row (k_sample: z = (logit - max) / T as the kernels round it, the logits whose z has a key
// of at least that of L_k, the k-th largest logit, kept; the Gumbel-max over them) keeps its key at most
// L_k. Its first key: the k-th largest of its warps' largest lower bounds (k distinct warps hold one at
// least the key, each a column whose score is at least it). Then its candidates, the columns holding its
// 2k largest of those, are scored exactly, and the key rises to t_lo (below) of their k-th largest
// score L (k distinct columns score at least L, so L <= L_k, and t_lo of L is at most L): the lower
// bounds sit about a radius below the scores, L near L_k, and the columns that survive this key about a
// tenth as many on Qwen3.8-27B's head. Every column scoring at least the key survives, so the survivors
// hold the row's max m and L_k exactly, and every other column scores below the key. z can tie across
// different logits (fl(L - m) drops the low bits of an L smaller than L - m; the division a subnormal T
// takes), so a column below L_k may still be kept: k_cert_check computes, as k_sample does, t_lo, the
// least logit whose z has L_k's key, and holds the row certified where the key is at most t_lo (no
// column left out is kept: the kept logits and their z are the full head's, so is the token). Where it
// is not, or the row cannot be read (more scores at its top than a block lists, m not finite), the
// fallback scores every column of every row.
#include <cuda_fp8.h>

#include <climits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/sample_order.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

// Squares accumulate upwards in each thread. This margin covers the float32 block reduction and final norm arithmetic.
constexpr float kNormPadding = 1.0001f;

// Floats in an order atomicMax on int keeps: larger float, larger key.
__device__ __forceinline__ int order_key(float f) {
  const int i = __float_as_int(f);
  return i >= 0 ? i : i ^ 0x7FFFFFFF;
}
__device__ __forceinline__ float key_value(int k) { return __int_as_float(k >= 0 ? k : k ^ 0x7FFFFFFF); }

// grid V, block 256.
__global__ void k_head_cert_coef(const bf16* __restrict__ W, const uint8_t* __restrict__ Q,
                                 const float* __restrict__ RS, int K, float* __restrict__ coef,
                                 float* __restrict__ qn) {
  const int n = blockIdx.x;
  const float rs = RS[n];
  float e2 = 0.f, w2 = 0.f, q2 = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    const float w = __bfloat162float(W[size_t(n) * K + k]);
    const float q = e4m3_to_float(Q[size_t(n) * K + k]) * rs;
    const float e = w - q;
    e2 = __fmaf_ru(e, e, e2);
    w2 = __fmaf_ru(w, w, w2);
    q2 = __fmaf_ru(q, q, q2);
  }
  e2 = block_sum(e2);
  w2 = block_sum(w2);
  q2 = block_sum(q2);
  if (threadIdx.x == 0) {
    const float qnorm = sqrtf(q2);
    coef[n] = (sqrtf(e2) + kHeadCertRounding * (sqrtf(w2) + qnorm)) * kNormPadding;
    qn[n] = qnorm * kNormPadding;
  }
}

// grid rows, block 256. hn and dn bound ||x|| and ||x - xs|| for this row.
__global__ void k_cert_init(const float* __restrict__ x, int ldx, int K, float* __restrict__ hn,
                            float* __restrict__ dn, int* __restrict__ key, int* __restrict__ count, int* full,
                            int* cnum) {
  pdl_trigger();
  const int r = blockIdx.x;
  const bool rounds_input = gemm_fp8_skinny_rounds_input(K);
  float sums[2] = {};
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    const float v = x[size_t(r) * ldx + k];
    sums[0] = __fmaf_ru(v, v, sums[0]);
    if (rounds_input) {
      const float d = v - __bfloat162float(__float2bfloat16_rn(v));
      sums[1] = __fmaf_ru(d, d, sums[1]);
    }
  }
  block_sum_n(sums);
  if (threadIdx.x == 0) {
    hn[r] = sqrtf(sums[0]) * kNormPadding;
    dn[r] = sqrtf(sums[1]) * kNormPadding;
    key[r] = INT_MIN;
    if (r == 0) {
      *count = 0;
      if (full) *full = *cnum = 0;
    }
  }
}

__device__ __forceinline__ float score_error_bound(float hn, float coef, float dn, float qn) {
  const float radius = __fmaf_ru(dn, qn, __fmul_ru(hn, coef));
  // Squared norms can overflow for finite inputs. A zero factor times such a norm gives no basis for pruning.
  return isnan(radius) ? INFINITY : radius;
}

// grid ceil(V / 256), block 256. key[r] is the largest lower bound in row r (8 rows at a time); wmax (where not null)
// each warp's largest in each row, wmax[r * ceil(V / 32) + n / 32], and widx a column holding it (-1: none).
__global__ void k_cert_lower(const float* __restrict__ s, int lds, int V, int rows, const float* __restrict__ coef,
                             const float* __restrict__ qn, const float* __restrict__ hn, const float* __restrict__ dn,
                             int* __restrict__ key, float* __restrict__ wmax, int* __restrict__ widx) {
  pdl_trigger();
  constexpr int kRows = 8, kWarps = 256 / 32;
  __shared__ float sh[kRows][kWarps];
  const int n = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nw = (V + 31) / 32, w = blockIdx.x * kWarps + warp;
  const float c = n < V ? coef[n] : 0.f;
  const float q = n < V ? qn[n] : 0.f;
  for (int r0 = 0; r0 < rows; r0 += kRows) {
    float lb[kRows];
    int leader[kRows] = {};  // written where wmax is
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const int r = r0 + j;
      lb[j] = n < V && r < rows ? s[size_t(r) * lds + n] - score_error_bound(hn[r], c, dn[r], q) : -INFINITY;
      const float own = lb[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) lb[j] = fmaxf(lb[j], __shfl_xor_sync(0xffffffffu, lb[j], o));
      if (wmax) {  // the lanes holding the warp's largest
        const unsigned at = __ballot_sync(0xffffffffu, own == lb[j]);
        leader[j] = at && lb[j] > -INFINITY ? n - lane + __ffs(at) - 1 : -1;
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        sh[j][warp] = lb[j];
        if (wmax && r0 + j < rows && w < nw) {
          wmax[size_t(r0 + j) * nw + w] = lb[j];
          widx[size_t(r0 + j) * nw + w] = leader[j];
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        float t = lane < kWarps ? sh[j][lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (lane == 0 && r0 + j < rows) atomicMax(&key[r0 + j], order_key(t));
      }
    }
    __syncthreads();  // sh is written again for the next rows
  }
}

constexpr int kCertThreads = 1024;  // a sampled row's block (its key, its certificate)
constexpr int kCertList = 2048;     // the scores at a row's top a block lists

// Row r of the launch's sequences (block r in their order): the head's row, its sampling.
struct CertRow {
  const DevGen* G;
  int row;
};
__device__ __forceinline__ CertRow cert_row(const CertSeqs& t) {
  int i = 0, r = int(blockIdx.x);
  while (i + 1 < t.n && r >= t.s[i].rows) r -= t.s[i++].rows;
  return {t.s[i].G, t.s[i].first + r};
}

// The k-th largest (1 <= k <= kCertThreads) of n values v(0 .. n) at least `floor` (NaN: none), or -inf where fewer
// than k are; *top the largest.  Where `floor` is finite, the values at least it listed and sorted when they fit
// (kCertList); else each thread's largest of its v(j), j = tid, tid + nt, ...; tau the k-th largest of those (k
// threads hold a value at least tau, so the k-th largest is at least tau); the values at least tau listed and
// sorted.  False: more than kCertList of them (*kth = tau, at most the k-th largest).
template <class Value>
__device__ bool kth_largest(int n, int k, float floor, Value v, float* kth, float* top) {
  __shared__ float tmax[kCertThreads], list[kCertList];
  __shared__ int n_list;
  const int tid = threadIdx.x;
  auto list_from = [&](float at_least) {  // the values at least at_least, in any order; their number
    if (tid == 0) n_list = 0;
    __syncthreads();
    float mt = -INFINITY;
    for (int j = tid; j < n; j += kCertThreads) {
      const float x = v(j);
      if (x >= at_least) {
        mt = fmaxf(mt, x);
        const int at = atomicAdd(&n_list, 1);
        if (at < kCertList) list[at] = x;
      }
    }
    tmax[tid] = mt;
    __syncthreads();
    return n_list;
  };
  auto sorted_kth = [&](int listed) {  // listed <= kCertList
    int n2 = 1;
    while (n2 < listed) n2 <<= 1;
    for (int i = listed + tid; i < n2; i += kCertThreads) list[i] = -INFINITY;
    bitonic_desc(list, n2);
    *kth = k <= listed ? list[k - 1] : -INFINITY;
    *top = listed > 0 ? list[0] : -INFINITY;
  };
  if (floor > -INFINITY) {
    const int listed = list_from(floor);
    if (listed <= kCertList) {
      sorted_kth(listed);
      return true;
    }
  } else {
    float mt = -INFINITY;
    for (int j = tid; j < n; j += kCertThreads) mt = fmaxf(mt, v(j));
    tmax[tid] = mt;
  }
  bitonic_desc(tmax, kCertThreads);  // the threads' largest values at least the floor
  const float tau = fmaxf(tmax[k - 1], floor);
  *top = tmax[0];
  *kth = tau;
  const int listed = list_from(tau);
  if (listed > kCertList) return false;
  const float top_all = *top;
  sorted_kth(listed);
  *top = top_all;
  return true;
}

// Floats in an order unsigned compares keep (NaN aside): larger float, larger bits.
__device__ __forceinline__ uint32_t order_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float bits_value(uint32_t b) {
  return __uint_as_float((b & 0x80000000u) ? b & 0x7FFFFFFFu : ~b);
}

// Bitonic sort (descending) of n2 (a power of two) 64-bit keys in shared memory, by the block.
__device__ void bitonic_desc64(unsigned long long* a, int n2) {
  for (int size = 2; size <= n2; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      for (int i = threadIdx.x; i < n2 / 2; i += blockDim.x) {
        const int lo = 2 * i - (i & (stride - 1)), hi = lo + stride;
        const bool desc = (lo & size) == 0;
        const unsigned long long x = a[lo], y = a[hi];
        if ((x < y) == desc) a[lo] = y, a[hi] = x;
      }
    }
  __syncthreads();
}

// grid the sampled rows of t, block kCertThreads: a sampled row's key, the top_k-th largest of its warps' largest
// lower bounds (wmax, nw a row: k distinct columns score at least it), and its candidates, the columns holding its
// 2 top_k largest (widx), in cand[row] and, each column once, in clist (mark: the columns listed).  The largest are
// those at least tau, the 2 top_k-th largest of the threads' largest (each thread's a warp's), listed with their warps
// and sorted.  A greedy row keeps its largest lower bound.
__global__ void __launch_bounds__(kCertThreads) k_cert_key(const __grid_constant__ CertSeqs t, const float* wmax,
                                                          const int* widx, int nw, int* key, int* cand, int* clist,
                                                          int* cnum, int* mark) {
  pdl_trigger();
  __shared__ float tmax[kCertThreads];
  __shared__ unsigned long long list[kCertList];
  __shared__ int n_list;
  const CertRow c = cert_row(t);
  if (!(c.G->temperature > 0.f)) return;
  const int k = c.G->top_k, tid = threadIdx.x;
  int* own = cand + size_t(c.row) * kCertCands;
  for (int i = tid; i < kCertCands; i += kCertThreads) own[i] = -1;
  float kth = -INFINITY;
  if (k >= 1 && k <= kCertTopK) {  // else every column survives (the runner certifies no such row)
    const int C = 2 * k;
    const float* w = wmax + size_t(c.row) * nw;
    float mt = -INFINITY;
    for (int j = tid; j < nw; j += kCertThreads) mt = fmaxf(mt, w[j]);
    tmax[tid] = mt;
    if (tid == 0) n_list = 0;
    bitonic_desc(tmax, kCertThreads);
    const float tau = tmax[C - 1];  // -inf: fewer than C warps hold a finite bound, all of them listed
    for (int j = tid; j < nw; j += kCertThreads) {
      const float v = w[j];
      if (v >= tau && v > -INFINITY) {
        const int at = atomicAdd(&n_list, 1);
        if (at < kCertList) list[at] = (static_cast<unsigned long long>(order_bits(v)) << 32) | uint32_t(j);
      }
    }
    __syncthreads();
    const int listed = n_list;
    if (listed <= kCertList) {
      int n2 = 1;
      while (n2 < listed) n2 <<= 1;
      for (int i = listed + tid; i < n2; i += kCertThreads) list[i] = 0;  // below every bound
      bitonic_desc64(list, n2);
      kth = k <= listed ? bits_value(uint32_t(list[k - 1] >> 32)) : -INFINITY;
      for (int i = tid; i < C && i < listed; i += kCertThreads) {
        const int col = widx[size_t(c.row) * nw + int(list[i] & 0xFFFFFFFFu)];
        own[i] = col;
        if (col >= 0 && atomicExch(&mark[col], 1) == 0) clist[atomicAdd(cnum, 1)] = col;
      }
    } else {  // more bounds at tau than a block lists: the key alone, no candidates
      float top;
      kth_largest(nw, k, -INFINITY, [&](int j) { return w[j]; }, &kth, &top);
    }
  }
  if (tid == 0) key[c.row] = order_key(kth == kth ? kth : -INFINITY);
}

// grid the sampled rows of t, block kCertCands: a sampled row's candidates scored exactly by now, the key raised to
// t_lo of their top_k-th largest score L (L is at most L_k, the row's, and t_lo of it at most L): the least logit whose
// z has L's key, z taken from the candidates' largest score (where that is the row's max m and L is L_k, the
// certificate holds at that key).
__global__ void __launch_bounds__(kCertCands) k_cert_key2(const __grid_constant__ CertSeqs t, const float* logits,
                                                         int ldl, const int* cand, int* key) {
  pdl_trigger();
  __shared__ float v[kCertCands];
  const CertRow c = cert_row(t);
  const float T = c.G->temperature;
  if (!(T > 0.f)) return;
  const int k = c.G->top_k, tid = threadIdx.x;
  if (!(k >= 1 && k <= kCertTopK)) return;
  const int col = cand[size_t(c.row) * kCertCands + tid];
  const float x = col >= 0 ? logits[size_t(c.row) * ldl + col] : -INFINITY;
  v[tid] = x == x ? x : -INFINITY;
  bitonic_desc(v, kCertCands);
  const float lk = v[k - 1], m = v[0];
  if (tid == 0 && lk > -INFINITY && isfinite(m)) {
    const float invT = 1.f / T;
    const float zt = scaled_logit(lk - m, T, invT);
    const float floor_key = zt > ops::kSampleZMin ? least_logit_at(zkey(zt), lk, m, T, invT) : lk;
    key[c.row] = max(key[c.row], order_key(floor_key));
  }
}

// grid ceil(V / 256), block 256: column n survives when some row's upper bound
// reaches that row's key; survivors are listed (in any order),
// the others' scores become -inf in every row.  mark (where not null) is cleared.  A candidate's score is exact by
// now in every row: its bounds around that score hold too.
__global__ void k_cert_select(float* __restrict__ s, int lds, int V, int rows, const float* __restrict__ coef,
                              const float* __restrict__ qn, const float* __restrict__ hn, const float* __restrict__ dn,
                              const int* __restrict__ key, int* __restrict__ cols, int* __restrict__ count,
                              int* __restrict__ mark) {
  pdl_trigger();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= V) return;
  if (mark) mark[n] = 0;
  const float c = coef[n], q = qn[n];
  bool keep = false;
  for (int r = 0; r < rows; ++r)
    keep |= s[size_t(r) * lds + n] + score_error_bound(hn[r], c, dn[r], q) >= key_value(key[r]);
  if (keep) {
    cols[atomicAdd(count, 1)] = n;
  } else {
    for (int r = 0; r < rows; ++r) s[size_t(r) * lds + n] = -INFINITY;
  }
}

// grid the sampled rows of t, block kCertThreads: a sampled row's certificate on its survivors' exact scores (the
// listed columns; every column scoring at least the row's key is one of them): m and L_k from the listed scores at
// least the key, t_lo as k_sample cuts at L_k; certified where the key is at most t_lo or z(L_k) is not above
// kSampleZMin (no column below the key is a candidate then), else *full = V.
__global__ void __launch_bounds__(kCertThreads) k_cert_check(const __grid_constant__ CertSeqs t, const float* logits,
                                                            int ldl, int V, const int* key, const int* cols,
                                                            const int* count, int* full) {
  pdl_trigger();
  const CertRow c = cert_row(t);
  const float T = c.G->temperature;
  if (!(T > 0.f)) return;
  const int k = c.G->top_k, n = *count;
  const float floor_key = key_value(key[c.row]);
  if (n >= V || !(floor_key > -INFINITY)) return;  // every column listed: none left out
  bool ok = k >= 1 && k <= kCertTopK;
  if (ok) {
    const float* L = logits + size_t(c.row) * ldl;
    float lk, m;
    ok = kth_largest(n, k, floor_key, [&](int j) { return L[cols[j]]; }, &lk, &m);
    ok = ok && isfinite(m) && lk >= floor_key;  // k scores at least the key (NaN: none)
    if (ok) {
      const float invT = 1.f / T;
      const float zt = scaled_logit(lk - m, T, invT);
      ok = !(zt > ops::kSampleZMin) || floor_key <= least_logit_at(zkey(zt), lk, m, T, invT);
    }
  }
  if (!ok && threadIdx.x == 0) *full = V;
}

// The launches of a kernel over the sampled rows, kCertSeqs sequences at a time.
template <class Launch1>
void each_seqs(const CertSeq* seqs, int n, Launch1&& launch) {
  for (int i0 = 0; i0 < n; i0 += kCertSeqs) {
    CertSeqs t{};
    t.n = std::min(kCertSeqs, n - i0);
    int rows = 0;
    for (int j = 0; j < t.n; ++j) {
      t.s[j] = seqs[i0 + j];
      rows += t.s[j].rows;
    }
    if (rows > 0) launch(t, rows);
  }
}

}  // namespace

void head_cert_coef(const bf16* W, const uint8_t* Q, const float* RS, int V, int K, float* coef, cudaStream_t st) {
  k_head_cert_coef<<<V, 256, 0, st>>>(W, Q, RS, K, coef, coef + V);
}

void head_certify(const float* x, int ldx, const bf16* W, const float* coef, int V, int K, float* logits, int ldl,
                  int rows, const CertScratch& cs, const CertSeq* sampled, int n_sampled, const Launch& L) {
  float *hn = cs.norms, *dn = cs.norms + rows;
  const float* qn = coef + V;
  const int nw = ceil_div(V, 32);
  const bool samples = n_sampled > 0;
  k_cert_init<<<rows, 256, 0, L.st>>>(x, ldx, K, hn, dn, cs.key, cs.count, samples ? cs.full : nullptr, cs.cnum);
  k_cert_lower<<<ceil_div(V, 256), 256, 0, L.st>>>(logits, ldl, V, rows, coef, qn, hn, dn, cs.key,
                                                   samples ? cs.wmax : nullptr, cs.widx);
  if (samples) {  // the sampled rows' keys, then their candidates' exact scores and the keys they raise
    each_seqs(sampled, n_sampled, [&](const CertSeqs& t, int n) {
      k_cert_key<<<n, kCertThreads, 0, L.st>>>(t, cs.wmax, cs.widx, nw, cs.key, cs.cand, cs.clist, cs.cnum, cs.mark);
    });
    gemm_skinny_cols(x, ldx, W, K, cs.clist, cs.cnum, logits, ldl, rows, L);
    each_seqs(sampled, n_sampled, [&](const CertSeqs& t, int n) {
      k_cert_key2<<<n, kCertCands, 0, L.st>>>(t, logits, ldl, cs.cand, cs.key);
    });
  }
  k_cert_select<<<ceil_div(V, 256), 256, 0, L.st>>>(logits, ldl, V, rows, coef, qn, hn, dn, cs.key, cs.cols,
                                                    cs.count, samples ? cs.mark : nullptr);
  gemm_skinny_cols(x, ldx, W, K, cs.cols, cs.count, logits, ldl, rows, L);
  if (!samples) return;
  each_seqs(sampled, n_sampled, [&](const CertSeqs& t, int n) {
    k_cert_check<<<n, kCertThreads, 0, L.st>>>(t, logits, ldl, V, cs.key, cs.cols, cs.count, cs.full);
  });
  gemm_skinny_cols(x, ldx, W, K, nullptr, cs.full, logits, ldl, rows, L);  // the fallback: 0 or every column
}

}  // namespace flyx::cuda
