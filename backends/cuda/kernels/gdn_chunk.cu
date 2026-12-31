// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta net prefill in chunks: the chunkwise form of the delta rule
// (Yang et al., "Parallelizing Linear Transformers with the Delta Rule over
// Sequence Length", NeurIPS 2024; "Gated Delta Networks", ICLR 2025), on
// bf16 tensor cores with float32 sums and a float32 state.
//
// Per value head, a chunk of positions t (state S [dv][dk] at its start,
// gamma_t the cumulative log decay inside it, G_t = exp(gamma_t)):
//   L[t][s] = beta_t exp(gamma_t - gamma_s) (k_t . k_s)   s < t
//   T       = (I + L)^-1                                  (unit lower triangular)
//   U       = T (beta (V - G (K S^T)))                    the rows' deltas
//   O       = G (Q S^T) + A U,  A[t][s] = exp(gamma_t - gamma_s) (q_t . k_s), s <= t
//   S'      = G_last S + (f U)^T K,  f_t = exp(gamma_last - gamma_t)
// k_gdn_chunk_tri computes T and A for every (chunk, head) at once (one block
// per key head and chunk) and writes them in bf16 (the exact rounding the scan's
// products take); k_gdn_chunk_scan walks the chunks of one head and block of
// value columns.  Both read q and k in float32 (gdn_chunk: gdn_conv_prep's rows)
// or in bf16 (IN16, gdn_chunk_in16: gdn_conv_prep_out16's), and round float32
// ones to bf16 before every product, so the two give the same bits.  ALL16
// (gdn_chunk_all16) reads v in bf16 too and scans with k_gdn_chunk_scan_all16,
// whose warps each hold their value columns' state over every key dim and so
// compute a chunk's products without exchanging them (one barrier a chunk), and
// which writes O in bf16 (each float32 value rounded once), half the bytes for
// the gated norm to read.  A gated delta product's fused pass (gdp_chunk) has
// kernels of its own: an output a token, not a row.
//
// Precision (as vLLM's and SGLang's chunked kernels, FLA's chunk_gated_delta_rule):
// every product's inputs rounded to bf16, the sums in float32; T is solved in
// float32 and the state stays float32.
//
// Chunks cover absolute positions [32 c, 32 c + 32): a pass that starts at a
// multiple of 32 computes every chunk as a longer pass over the same positions
// does.  Positions outside the pass enter as zeros, and nothing a row computes
// reads a later row (T and A are lower triangular, and so is every block step
// of the inverse), so a row's output does not depend on where the pass ends.
#include <algorithm>
#include <cstdio>
#include <type_traits>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/gdn.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

constexpr int kChunk = kGdnChunkSize;  // positions per chunk
constexpr int kDK = 128;          // key dim (the only one the kernels take)
// Value columns per scan block: 32 gives the scan nv * dv / 32 blocks (Qwen3.5/4's 32 heads of 128: 128 blocks on a
// 70-SM GPU instead of 64), each value column's arithmetic the same whichever block takes it (a state row, its
// products' columns and the output's are the column's alone), so the bits do not depend on it.
constexpr int kBV = 32;
// The value dims gdn_chunk takes: whole 64s, as when a block took 64 columns (a shape it newly took would move from
// the float32 recurrence to bf16 products, a change of results).
constexpr int kTakesDv = 64;
static_assert(kTakesDv % kBV == 0, "every value dim taken is whole scan blocks");
constexpr int kLdK = kDK + 8;     // bf16 row strides in shared memory, padded so fragment loads spread over banks
constexpr int kLdF = kChunk + 1;  // float32 [32][32] matrices

// Swizzled bf16 tile (zero row padding, bank-conflict-free 16-byte ldmatrix / put2): 8-bf16 chunks XORed by row.
template <int R, int C>
struct SwizTile {
  static_assert(C == 32 || C == 128, "swizzle mask matches 32- or 128-element bf16 rows");
  static constexpr int kRowMask = C == 128 ? 7 : 3;
  bf16 v[R][C];
  __device__ __forceinline__ static int sw(int r, int c) { return c ^ ((r & kRowMask) << 3); }
  __device__ __forceinline__ void put2(int r, int c, float a, float b) {
    *reinterpret_cast<uint32_t*>(&v[r][sw(r, c)]) = pack_bf16(a, b);
  }
  __device__ __forceinline__ void put(int r, int c, float a) { v[r][sw(r, c)] = __float2bfloat16_rn(a); }
};

// The tri kernel's outputs, per (chunk, value head): T and A ([32][32], each value rounded to bf16 as the scan's
// products take it), gamma and beta (float32 [32]).
struct ChunkScratch {
  bf16 *T, *A;
  float *gam, *beta;
};

// A matrix in shared memory in bf16 (each value rounded to nearest), the products' operands.
template <int R, int LD>
struct Tile {
  bf16 v[R][LD];
  __device__ __forceinline__ void put2(int r, int c, float a, float b) {  // values (r, c) and (r, c + 1); c even
    *reinterpret_cast<uint32_t*>(&v[r][c]) = pack_bf16(a, b);
  }
  __device__ __forceinline__ void put(int r, int c, float a) { v[r][c] = __float2bfloat16_rn(a); }
};

// mma.m16n8k16 operands from shared memory: A row-major [m][k]; B n-major [n][k] (two n tiles at once).
__device__ __forceinline__ void frag_a(uint32_t a[4], const bf16* A, int lda, int row0, int k0, int lane) {
  ldmatrix_x4(a, A + (row0 + (lane & 15)) * lda + k0 + 8 * (lane >> 4));
}
__device__ __forceinline__ void frag_b2(uint32_t b[4], const bf16* Bn, int ldb, int n0, int k0, int lane) {
  ldmatrix_x4(b, Bn + (n0 + (lane & 7) + 8 * (lane >> 4)) * ldb + k0 + 8 * ((lane >> 3) & 1));
}

// acc (rows row0 .. row0 + 15, columns n0 .. n0 + 8 NT) += A B over k < K; NT even.
// Element e of acc[j]: row row0 + lane / 4 + 8 (e / 2), column n0 + 8 j + 2 (lane % 4) + e % 2.
template <int NT, int RA, int LDA, int RB, int LDB>
__device__ __forceinline__ void warp_mma(float (&acc)[NT][4], const Tile<RA, LDA>& A, int row0,
                                         const Tile<RB, LDB>& Bn, int n0, int K, int lane) {
  static_assert(NT % 2 == 0, "two n tiles per ldmatrix");
#pragma unroll 2
  for (int k0 = 0; k0 < K; k0 += 16) {
    uint32_t a[4];
    frag_a(a, &A.v[0][0], LDA, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t b[4];
      frag_b2(b, &Bn.v[0][0], LDB, n0 + 8 * j, k0, lane);
      mma_bf16(acc[j], a, b);
      mma_bf16(acc[j + 1], a, b + 2);
    }
  }
}

// Swizzled-tile MMA helpers (identical arithmetic order to warp_mma / warp_mma_kb / warp_mma_kq).
template <int RA, int CA>
__device__ __forceinline__ void frag_a_sw(uint32_t a[4], const SwizTile<RA, CA>& A, int row0, int k0, int lane) {
  const int r = row0 + (lane & 15), c = k0 + 8 * (lane >> 4);
  ldmatrix_x4(a, &A.v[r][SwizTile<RA, CA>::sw(r, c)]);
}
template <int RB, int CB>
__device__ __forceinline__ void frag_b2_sw(uint32_t b[4], const SwizTile<RB, CB>& Bn, int n0, int k0, int lane) {
  const int r = n0 + (lane & 7) + 8 * (lane >> 4), c = k0 + 8 * ((lane >> 3) & 1);
  ldmatrix_x4(b, &Bn.v[r][SwizTile<RB, CB>::sw(r, c)]);
}
template <int RB, int CB>
__device__ __forceinline__ void frag_b2_kmajor_sw(uint32_t b[4], const SwizTile<RB, CB>& Bk, int n0, int k0, int lane) {
  const int r = k0 + (lane & 7) + 8 * ((lane >> 3) & 1), c = n0 + 8 * (lane >> 4);
  ldmatrix_x4_t(b, &Bk.v[r][SwizTile<RB, CB>::sw(r, c)]);
}

template <int NT, int RA, int CA, int RB, int CB>
__device__ __forceinline__ void warp_mma(float (&acc)[NT][4], const SwizTile<RA, CA>& A, int row0,
                                         const SwizTile<RB, CB>& Bn, int n0, int K, int lane) {
  static_assert(NT % 2 == 0, "two n tiles per ldmatrix");
#pragma unroll 2
  for (int k0 = 0; k0 < K; k0 += 16) {
    uint32_t a[4];
    frag_a_sw(a, A, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t b[4];
      frag_b2_sw(b, Bn, n0 + 8 * j, k0, lane);
      mma_bf16(acc[j], a, b);
      mma_bf16(acc[j + 1], a, b + 2);
    }
  }
}

template <int NT, int RA, int CA, int RB, int CB>
__device__ __forceinline__ void warp_mma_kb(float (&acc)[NT][4], const SwizTile<RA, CA>& A, int row0,
                                            const SwizTile<RB, CB>& Bk, int n0, int K, int lane) {
  static_assert(NT % 2 == 0, "two n tiles per ldmatrix");
#pragma unroll 2
  for (int k0 = 0; k0 < K; k0 += 16) {
    uint32_t a[4];
    frag_a_sw(a, A, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t b[4];
      frag_b2_kmajor_sw(b, Bk, n0 + 8 * j, k0, lane);
      mma_bf16(acc[j], a, b);
      mma_bf16(acc[j + 1], a, b + 2);
    }
  }
}

// Two products over the 128 key dims with one B: p += K B and o += Q B, K and Q bf16 swizzled in shared memory
// [32][128] (ldmatrix gives Q's fragment the values pack_bf16 of Q's float32 rows would: the same rounding, staged).
template <int NT, int RB>
__device__ __forceinline__ void warp_mma_kq(float (&p)[NT][4], float (&o)[NT][4], const SwizTile<kChunk, kDK>& K,
                                            const SwizTile<kChunk, kDK>& Q, int row0, const SwizTile<RB, kDK>& Bn,
                                            int n0, int lane) {
  static_assert(NT % 2 == 0, "two n tiles per ldmatrix");
#pragma unroll 2
  for (int k0 = 0; k0 < kDK; k0 += 16) {
    uint32_t a[4], q[4];
    frag_a_sw(a, K, row0, k0, lane);
    frag_a_sw(q, Q, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t b[4];
      frag_b2_sw(b, Bn, n0 + 8 * j, k0, lane);
      mma_bf16(p[j], a, b);
      mma_bf16(p[j + 1], a, b + 2);
      mma_bf16(o[j], q, b);
      mma_bf16(o[j + 1], q, b + 2);
    }
  }
}

// Rows of chunk r0 .. r0 + 31 of key head kh (normalised q or k, float32) split into dst; positions outside
// rows [0, rows) are zero.
template <int NT>
__device__ __forceinline__ void stage_rows(Tile<kChunk, kLdK>& dst, const float* src, int nk, int kh, int r0,
                                           int rows, int tid) {
  for (int idx = tid; idx < kChunk * kDK / 4; idx += NT) {
    const int t = idx / (kDK / 4), i = (idx % (kDK / 4)) * 4, r = r0 + t;
    const float4 v = r >= 0 && r < rows ? *reinterpret_cast<const float4*>(src + (size_t(r) * nk + kh) * kDK + i)
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
    dst.put2(t, i, v.x, v.y);
    dst.put2(t, i + 2, v.z, v.w);
  }
}
// The same of bf16 rows (gdn_conv_prep_out16's: the values put2 would round to), eight a 16-byte copy.
template <int NT>
__device__ __forceinline__ void stage_rows(Tile<kChunk, kLdK>& dst, const bf16* src, int nk, int kh, int r0,
                                           int rows, int tid) {
  for (int idx = tid; idx < kChunk * kDK / 8; idx += NT) {
    const int t = idx / (kDK / 8), i = (idx % (kDK / 8)) * 8, r = r0 + t;
    const uint4 v = r >= 0 && r < rows ? *reinterpret_cast<const uint4*>(src + (size_t(r) * nk + kh) * kDK + i)
                                       : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&dst.v[t][i]) = v;
  }
}
// q or k of the prefill scratch (float32 rows, or IN16: bf16 rows in the first half of the float32 region).
template <bool IN16>
__device__ __forceinline__ std::conditional_t<IN16, const bf16*, const float*> qk_rows(const float* B, size_t at) {
  if constexpr (IN16) return reinterpret_cast<const bf16*>(B + at);
  else return B + at;
}

// gamma: the chunk's cumulative log decay, by one warp (lane l: position l; an inclusive scan over the lanes).
// Position t reads positions <= t only, so it does not depend on the pass end.
__device__ __forceinline__ void chunk_cumsum(float* g, int lane) {
  float p = g[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float q = __shfl_up_sync(0xffffffffu, p, o);
    if (lane >= o) p += q;
  }
  g[lane] = p;
}

static_assert(kChunk == 32, "a chunk is a warp's lanes (chunk_cumsum) and two 16-row blocks (the inverse)");

// L (strictly lower), its T, and the inverse's X = L10 T00.
struct TriMats {
  float l[kChunk][kLdF], t[kChunk][kLdF], x[16][17];
};
// m.t = (I + m.l)^-1 by a block's 128 threads: every thread's m.l is in place (a barrier behind it) at the call, and
// m.t at the return.
__device__ __forceinline__ void chunk_inverse(TriMats& m, int tid) {
  const int warp = tid >> 5, lane = tid & 31;
  // T = (I + L)^-1.  The diagonal blocks (warp b block b), by forward
  // substitution, lane s building column s in registers:
  // T[t][s] = -(L[t][s] + sum_{s < m < t} L[t][m] T[m][s]), m ascending.
  if (warp < 2) {
    const int b0 = 16 * warp, s = lane & 15;
    float col[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      float lrow[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) lrow[j] = m.l[b0 + t][b0 + j];
      float acc = m.l[b0 + t][b0 + s];
#pragma unroll
      for (int j = 1; j < 16; ++j)
        if (j < t && j > s) acc = __fmaf_rn(lrow[j], col[j], acc);
      col[t] = s < t ? -acc : (s == t ? 1.f : 0.f);
      if (lane < 16) {
        m.t[b0 + t][b0 + s] = col[t];
        if (warp == 0) m.t[s][16 + t] = 0.f;  // the block above the diagonal: zero
      }
    }
  }
  __syncthreads();
  // The block below: X = L10 T00, then T10 = -T11 X (float32, k ascending), two entries a thread.
  for (int idx = tid; idx < 256; idx += 128) {
    const int i = idx >> 4, j = idx & 15;
    float x = 0.f;
    for (int k = j; k < 16; ++k) x = __fmaf_rn(m.l[16 + i][k], m.t[k][j], x);
    m.x[i][j] = x;
  }
  __syncthreads();
  for (int idx = tid; idx < 256; idx += 128) {
    const int i = idx >> 4, j = idx & 15;
    float y = 0.f;
    for (int k = 0; k <= i; ++k) y = __fmaf_rn(m.t[16 + i][16 + k], m.x[k][j], y);
    m.t[16 + i][j] = -y;
  }
  __syncthreads();
}

// grid (chunks, nk); block 128: K K^T and Q K^T once per key head, then L, A
// and T for each of its value heads in turn.  Warp w: the products' rows
// 16 (w % 2) .. + 15, columns 16 (w / 2) .. + 15.
template <bool IN16>
__global__ void __launch_bounds__(128) k_gdn_chunk_tri(GdnBufs bufs, int rows, int off, ChunkScratch cs) {
  __shared__ __align__(16) union {
    struct {
      Tile<kChunk, kLdK> k, q;
    } in;
    TriMats m;  // once K and Q are used
  } u;
  __shared__ float sg[kChunk], sb[kChunk];
  const GdnDims d = bufs.d;
  const int c = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, pr = 16 * (warp & 1), pc = 16 * (warp >> 1);
  const int rep = d.rep(), r0 = c * kChunk - off;
  const float* B = bufs.base;
  stage_rows<128>(u.in.k, qk_rows<IN16>(B, bufs.o_kn()), d.nk, kh, r0, rows, tid);
  stage_rows<128>(u.in.q, qk_rows<IN16>(B, bufs.o_qn()), d.nk, kh, r0, rows, tid);
  __syncthreads();
  float kk[2][4] = {}, qk[2][4] = {};
  warp_mma<2>(kk, u.in.k, pr, u.in.k, pc, kDK, lane);
  warp_mma<2>(qk, u.in.q, pr, u.in.k, pc, kDK, lane);
  for (int hv = 0; hv < rep; ++hv) {
    const int h = d.value_head(kh, hv);
    const size_t at = size_t(c) * d.nv + h;
    __syncthreads();  // K and Q are read (their space becomes L and T); the last head's T is out
    if (tid < kChunk) {
      const int r = r0 + tid;
      const bool in = r >= 0 && r < rows;
      sg[tid] = in ? B[bufs.o_g() + size_t(r) * d.nv + h] : 0.f;
      sb[tid] = in ? B[bufs.o_beta() + size_t(r) * d.nv + h] : 0.f;
    }
    __syncthreads();
    if (warp == 0) chunk_cumsum(sg, lane);
    __syncthreads();
    bf16* A = cs.A + at * kChunk * kChunk;
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {  // (t, s) and (t, s + 1), s even: one bf16 pair
        float av[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int t = pr + g + 8 * (e >> 1), s = pc + 8 * n + 2 * tq + i;
          const float dts = expf(sg[t] - sg[s]);  // used where s <= t: <= 1
          u.m.l[t][s] = s < t ? sb[t] * dts * kk[n][e + i] : 0.f;
          av[i] = s <= t ? dts * qk[n][e + i] : 0.f;
        }
        const int t = pr + g + 8 * (e >> 1), s = pc + 8 * n + 2 * tq;
        *reinterpret_cast<uint32_t*>(A + t * kChunk + s) = pack_bf16(av[0], av[1]);
      }
    __syncthreads();
    chunk_inverse(u.m, tid);
    bf16* T = cs.T + at * kChunk * kChunk;
    for (int idx = tid; idx < kChunk * kChunk / 2; idx += 128) {
      const int t = idx / (kChunk / 2), s2 = 2 * (idx % (kChunk / 2));
      *reinterpret_cast<uint32_t*>(T + t * kChunk + s2) = pack_bf16(u.m.t[t][s2], u.m.t[t][s2 + 1]);
    }
    if (tid < kChunk) {
      cs.gam[at * kChunk + tid] = sg[tid];
      cs.beta[at * kChunk + tid] = sb[tid];
    }
  }
}

// Shared memory of the scan (30,976 B: swizzled bf16 tiles, s/uf in a union; three blocks fit a 100 KB SM).  Every
// member's size is a multiple of 16 bytes, so each starts 16-byte aligned for the 16-byte copies.
struct ScanSmem {
  SwizTile<kChunk, kDK> k;  // K of the chunk
  union {
    SwizTile<kBV, kDK> s;     // the state at the chunk's start (dead after warp_mma_kq, two barriers before uf)
    SwizTile<kBV, kChunk> uf; // (f U)^T, f_t = exp(gamma_last - gamma_t)
  };
  SwizTile<kChunk, kChunk> t;  // T
  SwizTile<kChunk, kChunk> a;  // A
  SwizTile<kBV, kChunk> yu;    // Y^T, then U^T
  SwizTile<kChunk, kDK> q;     // Q of the chunk (bf16: each value as pack_bf16 rounds it)
  float gam[kChunk], beta[kChunk];
};
static_assert(sizeof(ScanSmem) == 30976, "the scan's shared memory (three blocks an SM)");

constexpr int kScanWarps = 4;  // the products by chunk row and value column: warp w rows 16 (w % 2) .., columns
                               // 16 (w / 2) .. (2 x 2 tiles of 16 x 16 cover the chunk's 32 rows and kBV = 32
                               // columns); the state: warp w rows 16 (w % 2) .., columns 64 (w / 2) .. (32 x 128)
static_assert(kBV == 32 && kScanWarps == 4, "the warps' tiles below cover kBV = 32 columns with 4 warps");

// grid (nv, dv / kBV); block 32 kScanWarps.  The state (float32) stays in registers.  IN16: q and k in bf16 (the
// values the float32 instance rounds them to as it stages them), K and Q copied 16 bytes at a time.
template <bool IN16>
__global__ void __launch_bounds__(32 * kScanWarps, IN16 ? 3 : 2)
    k_gdn_chunk_scan(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, float* out, int rows,
                     int off, int chunks, ChunkScratch cs, int snap_sel, int snap_chunks) {
  constexpr int NT = 32 * kScanWarps;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  ScanSmem& sm = *reinterpret_cast<ScanSmem*>(smem_raw);
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, j0 = blockIdx.y * kBV, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, rw = 16 * (warp & 1), cw = warp >> 1;
  const int pr = 16 * (warp & 1), pc = 16 * (warp >> 1);
  const int kh = d.key_head(h), vd = d.nv * d.dv;
  const float* B = bufs.base;
  float* Sh = S + size_t(slot_of(P, sel)) * s_stride + size_t(h) * d.dv * kDK;
  float* Ssnap = snap_sel >= 0 ? S + size_t(slot_of(P, snap_sel)) * s_stride + size_t(h) * d.dv * kDK : nullptr;
  // state rows j = j0 + rw + g (+ 8), columns i = 64 cw + 8 n + 2 tq (+ 1): the C layout of (f U)^T K
  float st[kDK / 16][4];
  auto store_state = [&](float* dst) {
#pragma unroll
    for (int n = 0; n < kDK / 16; ++n) {
      const int j = j0 + rw + g, i = 64 * cw + 8 * n + 2 * tq;
      *reinterpret_cast<float2*>(dst + size_t(j) * kDK + i) = make_float2(st[n][0], st[n][1]);
      *reinterpret_cast<float2*>(dst + size_t(j + 8) * kDK + i) = make_float2(st[n][2], st[n][3]);
    }
  };
#pragma unroll
  for (int n = 0; n < kDK / 16; ++n) {
    const int j = j0 + rw + g, i = 64 * cw + 8 * n + 2 * tq;
    const float2 lo = *reinterpret_cast<const float2*>(Sh + size_t(j) * kDK + i);
    const float2 hi = *reinterpret_cast<const float2*>(Sh + size_t(j + 8) * kDK + i);
    st[n][0] = lo.x, st[n][1] = lo.y, st[n][2] = hi.x, st[n][3] = hi.y;
  }
  if (Ssnap && snap_chunks == 0) store_state(Ssnap);  // the pass starts at the boundary
  // A chunk's inputs (K, T, A, gamma, beta, V; and Q in float32) do not depend on the chunk before: the next chunk's
  // are read into registers while this one computes, so their latency leaves the chain of chunks (only the state
  // carries over).  The same values staged the same way: the same bits.
  constexpr int kPer = IN16 ? 8 : 4;                  // values of K (or Q) a load: a uint4 of bf16, a float4
  constexpr int KQ = kChunk * kDK / kPer / NT;        // a thread's loads of K (and of Q in float32)
  constexpr int TQ = kChunk * kChunk / 2 / NT;        // a thread's bf16 pairs of T (and A)
  static_assert(KQ * NT * kPer == kChunk * kDK && TQ * NT == kChunk * kChunk / 2,
                "the chunk's inputs over the threads");
  using Load = std::conditional_t<IN16, uint4, float4>;
  struct Ahead {
    Load k[KQ];
    float4 q[IN16 ? 1 : KQ];  // float32 Q (IN16: Q goes to shared memory by cp.async instead)
    uint32_t t[TQ], a[TQ];    // bf16 pairs, the tri kernel's (as put2 would round them)
    float gam, beta, vv[2][4];
  };
  const auto* ksrc = qk_rows<IN16>(B, bufs.o_kn());
  const auto* qsrc = qk_rows<IN16>(B, bufs.o_qn());
  // Element (row t, key dim i) of a chunk's K or Q: thread load idx covers kPer consecutive dims of a row.
  auto load_rows = [&](const auto* src, int r0, int idx) -> Load {
    const int t = idx / (kDK / kPer), i = (idx % (kDK / kPer)) * kPer, r = r0 + t;
    if (r < 0 || r >= rows) return Load{};
    return *reinterpret_cast<const Load*>(src + (size_t(r) * d.nk + kh) * kDK + i);
  };
  auto fetch_kt = [&](int c, Ahead& f) {
    const int r0 = c * kChunk - off;
    const size_t at = size_t(c) * d.nv + h;
#pragma unroll
    for (int q = 0; q < KQ; ++q) f.k[q] = load_rows(ksrc, r0, tid + q * NT);
    if constexpr (!IN16) {
#pragma unroll
      for (int q = 0; q < KQ; ++q) f.q[q] = load_rows(qsrc, r0, tid + q * NT);
    }
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
      const int idx = tid + q * NT, t = idx / (kChunk / 2), s2 = 2 * (idx % (kChunk / 2));
      f.t[q] = *reinterpret_cast<const uint32_t*>(cs.T + at * kChunk * kChunk + t * kChunk + s2);
      f.a[q] = *reinterpret_cast<const uint32_t*>(cs.A + at * kChunk * kChunk + t * kChunk + s2);
    }
    if (tid < kChunk) f.gam = cs.gam[at * kChunk + tid], f.beta = cs.beta[at * kChunk + tid];
  };
  auto fetch_v = [&](int c, Ahead& f) {
    const int r0 = c * kChunk - off;
    const float* vbase = B + bufs.o_v() + h * d.dv + j0;
    // this thread's V elements (Y below): rows pr + g (+ 8), columns pc + 8 n + 2 tq (+ 1)
    const int r_lo = r0 + pr + g, r_hi = r_lo + 8;
    const bool in_lo = r_lo >= 0 && r_lo < rows, in_hi = r_hi >= 0 && r_hi < rows;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int j = pc + 8 * n + 2 * tq;
      const float2 v0 = in_lo ? *reinterpret_cast<const float2*>(vbase + size_t(r_lo) * vd + j) : make_float2(0.f, 0.f);
      const float2 v1 = in_hi ? *reinterpret_cast<const float2*>(vbase + size_t(r_hi) * vd + j) : make_float2(0.f, 0.f);
      f.vv[n][0] = v0.x, f.vv[n][1] = v0.y, f.vv[n][2] = v1.x, f.vv[n][3] = v1.y;
    }
  };
  // IN16: Q (bf16) by cp.async straight into shared memory, the next chunk's once every warp has read this one's.
  auto fetch_q16 = [&](int c) {
    const int r0 = c * kChunk - off;
#pragma unroll
    for (int q = 0; q < KQ; ++q) {
      const int idx = tid + q * NT, t = idx / (kDK / 8), i = (idx % (kDK / 8)) * 8, r = r0 + t;
      const bool in = r >= 0 && r < rows;
      cp_async16(&sm.q.v[t][sm.q.sw(t, i)], in ? qsrc + (size_t(r) * d.nk + kh) * kDK + i : qsrc, in);  // outside: 0
    }
    cp_async_commit();
  };
  // A chunk's K (or float32 Q) from registers into its swizzled tile: bf16 copied, float32 rounded as put2 rounds.
  auto stage_rows_sw = [&](SwizTile<kChunk, kDK>& dst, const Load (&src)[KQ]) {
#pragma unroll
    for (int q = 0; q < KQ; ++q) {
      const int idx = tid + q * NT, t = idx / (kDK / kPer), i = (idx % (kDK / kPer)) * kPer;
      if constexpr (IN16) {
        *reinterpret_cast<uint4*>(&dst.v[t][dst.sw(t, i)]) = src[q];  // i % 8 == 0: the swizzle keeps the 8 together
      } else {
        dst.put2(t, i, src[q].x, src[q].y);
        dst.put2(t, i + 2, src[q].z, src[q].w);
      }
    }
  };
  Ahead cur;
  if (chunks > 0) {
    fetch_kt(0, cur), fetch_v(0, cur);
    if constexpr (IN16) fetch_q16(0);
  }
  for (int c = 0; c < chunks; ++c) {
    const int r0 = c * kChunk - off;
    // the chunk's inputs, split: K (and float32 Q), T, A; gamma and beta; the state
    stage_rows_sw(sm.k, cur.k);
    if constexpr (!IN16) stage_rows_sw(sm.q, cur.q);
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
      const int idx = tid + q * NT, t = idx / (kChunk / 2), s2 = 2 * (idx % (kChunk / 2));
      *reinterpret_cast<uint32_t*>(&sm.t.v[t][sm.t.sw(t, s2)]) = cur.t[q];
      *reinterpret_cast<uint32_t*>(&sm.a.v[t][sm.a.sw(t, s2)]) = cur.a[q];
    }
    if (tid < kChunk) sm.gam[tid] = cur.gam, sm.beta[tid] = cur.beta;
#pragma unroll
    for (int n = 0; n < kDK / 16; ++n) {
      const int j = rw + g, i = 64 * cw + 8 * n + 2 * tq;
      sm.s.put2(j, i, st[n][0], st[n][1]);
      sm.s.put2(j + 8, i, st[n][2], st[n][3]);
    }
    if (c + 1 < chunks) fetch_kt(c + 1, cur);
    if constexpr (IN16) cp_async_wait<0>();  // this chunk's Q
    __syncthreads();
    const float ga = expf(sm.gam[pr + g]), gb = expf(sm.gam[pr + g + 8]);
    // P = K S^T, then Y = beta (V - G P) -> Y^T; and G (Q S^T), the start of O
    float o[2][4] = {};
    {
      float p[2][4] = {};
      warp_mma_kq<2>(p, o, sm.k, sm.q, pr, sm.s, pc, lane);
      const float ba = sm.beta[pr + g], bb = sm.beta[pr + g + 8];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = pr + g + 8 * (e >> 1), j = pc + 8 * n + 2 * tq + (e & 1);
          sm.yu.put(j, t, (e < 2 ? ba : bb) * (cur.vv[n][e] - (e < 2 ? ga : gb) * p[n][e]));
        }
        o[n][0] *= ga, o[n][1] *= ga, o[n][2] *= gb, o[n][3] *= gb;
      }
      if (c + 1 < chunks) fetch_v(c + 1, cur);
    }
    __syncthreads();
    if constexpr (IN16) {
      if (c + 1 < chunks) fetch_q16(c + 1);  // every warp has read this chunk's Q
    }
    // U = T Y -> U^T and (f U)^T
    {
      float uu[2][4] = {};
      warp_mma<2>(uu, sm.t, pr, sm.yu, pc, kChunk, lane);
      __syncthreads();  // every warp has read Y^T
      const float glast = sm.gam[kChunk - 1];
      const float fa = expf(glast - sm.gam[pr + g]), fb = expf(glast - sm.gam[pr + g + 8]);
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = pr + g + 8 * (e >> 1), j = pc + 8 * n + 2 * tq + (e & 1);
          sm.yu.put(j, t, uu[n][e]);
          sm.uf.put(j, t, (e < 2 ? fa : fb) * uu[n][e]);
        }
    }
    __syncthreads();
    // O = G (Q S^T) + A U
    warp_mma<2>(o, sm.a, pr, sm.yu, pc, kChunk, lane);
    {
      const int r_lo = r0 + pr + g, r_hi = r_lo + 8;
      const bool in_lo = r_lo >= 0 && r_lo < rows, in_hi = r_hi >= 0 && r_hi < rows;
      float* obase = out + h * d.dv + j0;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int j = pc + 8 * n + 2 * tq;
        if (in_lo) *reinterpret_cast<float2*>(obase + size_t(r_lo) * vd + j) = make_float2(o[n][0], o[n][1]);
        if (in_hi) *reinterpret_cast<float2*>(obase + size_t(r_hi) * vd + j) = make_float2(o[n][2], o[n][3]);
      }
    }
    // S' = G_last S + (f U)^T K
    const float decay = expf(sm.gam[kChunk - 1]);
#pragma unroll
    for (int n = 0; n < kDK / 16; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) st[n][e] *= decay;
    warp_mma_kb<kDK / 16>(st, sm.uf, rw, sm.k, 64 * cw, kChunk, lane);
    if (Ssnap && c + 1 == snap_chunks) store_state(Ssnap);  // the state at the boundary
    __syncthreads();  // the next chunk restages every buffer
  }
  store_state(Sh);
}

// ---- The scan on bf16 q, k and v (gdn_chunk_all16): each warp owns its value columns' state ----
// Warp w of a block holds S^T [128 key dims][8 value columns] (the block's columns 8 w .. 8 w + 7) in float32
// registers, in the C layout of an m16n8 product over the key dims: st[m][e] is key dim 16 m + g + 8 (e / 2), value
// column 2 tq + e % 2 (g = lane / 4, tq = lane % 4).  Every product of a chunk is then the warp's own:
//   P   = K S^T     [32 x 128] [128 x 8]   A: K from shared memory, B: the state through movmatrix
//   O   = Q S^T     [32 x 128] [128 x 8]   A: Q, B: the same fragments
//   U   = T Y       [32 x 32]  [32 x 8]    A: T, B: Y (registers, through movmatrix)
//   O  += A U       [32 x 32]  [32 x 8]    A: A, B: U (registers, through movmatrix)
//   S^T = G_last S^T + K^T (f U)  [128 x 32] [32 x 8]   A: K transposed by ldmatrix, B: f U (through movmatrix)
// An m16n8 accumulator's 8 x 8 halves (rows g, columns 2 tq + e) transposed across the warp (movmatrix) are exactly
// the B fragment of the next product (rows 2 tq + e, column g), so nothing goes through shared memory but the
// chunk's inputs, and a chunk takes one barrier: its inputs (K, Q, T, A, V, gamma, beta) are copied by cp.async into
// one of two stages while the warps compute the chunk before.
constexpr int kAllCols = 8;                // value columns a warp owns (one n8 tile)
constexpr int kAllWarps = kBV / kAllCols;  // a block's warps
constexpr int kLdV = kBV + 8;              // V's bf16 row stride (80 bytes): a warp's 8 rows on distinct banks
struct AllStage {
  SwizTile<kChunk, kDK> k, q;     // K and Q of the chunk
  SwizTile<kChunk, kChunk> t, a;  // T and A (the tri kernel's bf16)
  bf16 v[kChunk][kLdV];           // V of the block's value columns
  float gam[kChunk], beta[kChunk];
};
static_assert(sizeof(AllStage) % 16 == 0, "each stage and member starts 16-byte aligned for the 16-byte copies");
struct AllSmem {
  AllStage s[2];
};
static_assert(sizeof(AllSmem) == 46592, "two stages of the all16 scan (two blocks an SM)");

// The A operand of an m16n8k16 product over rows k0 .. k0 + 15 of a swizzled tile, transposed: A[m][k] =
// tile[k0 + k][m0 + m].  Matrix q of the ldmatrix (lanes 8 q ..): tile rows k0 + 8 (q / 2) .., columns m0 + 8 (q % 2)
// .., which .trans gives as register q of the fragment (a0: m 0-7 k 0-7, a1: m 8-15, a2: k 8-15, a3: both).
template <int R, int C>
__device__ __forceinline__ void frag_a_t_sw(uint32_t a[4], const SwizTile<R, C>& A, int m0, int k0, int lane) {
  const int q = lane >> 3, r = k0 + (lane & 7) + 8 * (q >> 1), c = m0 + 8 * (q & 1);
  ldmatrix_x4_t(a, &A.v[r][SwizTile<R, C>::sw(r, c)]);
}

// An m16n8 accumulator (float32, rows g and g + 8, columns 2 tq + e) as the B fragment of a product whose k runs
// over its rows: b[0] = rows 0-7, b[1] = rows 8-15, each the bf16 pair (k 2 tq, 2 tq + 1; column g).
__device__ __forceinline__ void acc_to_b(uint32_t b[2], float c0, float c1, float c2, float c3) {
  b[0] = movmatrix_trans(pack_bf16(c0, c1));
  b[1] = movmatrix_trans(pack_bf16(c2, c3));
}

// grid (nv, dv / kBV); block 32 kAllWarps.  O as bf16 [rows][nv dv] (out16); the state and the snapshot float32.
__global__ void __launch_bounds__(32 * kAllWarps, 2)
    k_gdn_chunk_scan_all16(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, bf16* out16,
                           int rows, int off, int chunks, ChunkScratch cs, int snap_sel, int snap_chunks) {
  constexpr int NT = 32 * kAllWarps;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  AllSmem& sm = *reinterpret_cast<AllSmem*>(smem_raw);
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, j0 = blockIdx.y * kBV, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, jw = kAllCols * warp;
  const int kh = d.key_head(h), vd = d.nv * d.dv;
  const float* B = bufs.base;
  float* Sh = S + size_t(slot_of(P, sel)) * s_stride + size_t(h) * d.dv * kDK;
  float* Ssnap = snap_sel >= 0 ? S + size_t(slot_of(P, snap_sel)) * s_stride + size_t(h) * d.dv * kDK : nullptr;
  const bf16* ksrc = reinterpret_cast<const bf16*>(B + bufs.o_kn());
  const bf16* qsrc = reinterpret_cast<const bf16*>(B + bufs.o_qn());
  const bf16* vsrc = reinterpret_cast<const bf16*>(B + bufs.o_v()) + h * d.dv + j0;
  // A chunk's inputs into stage `sg` by cp.async (16 bytes a copy; rows outside [0, rows) zero), one commit group.
  constexpr int KQ = kChunk * kDK / 8 / NT, TA = kChunk * kChunk / 8 / NT, VC = kChunk * kBV / 8 / NT;
  static_assert(KQ * NT * 8 == kChunk * kDK && TA * NT * 8 == kChunk * kChunk && VC * NT * 8 == kChunk * kBV,
                "a chunk's copies spread evenly over the threads");
  auto fetch = [&](int c, AllStage& sg) {
    const int r0 = c * kChunk - off;
    const size_t at = size_t(c) * d.nv + h;
#pragma unroll
    for (int n = 0; n < KQ; ++n) {
      const int idx = tid + n * NT, t = idx / (kDK / 8), i = (idx % (kDK / 8)) * 8, r = r0 + t;
      const bool in = r >= 0 && r < rows;
      const size_t src = in ? (size_t(r) * d.nk + kh) * kDK + i : 0;
      cp_async16(&sg.k.v[t][sg.k.sw(t, i)], ksrc + src, in);
      cp_async16(&sg.q.v[t][sg.q.sw(t, i)], qsrc + src, in);
    }
    const bf16* tsrc = cs.T + at * kChunk * kChunk;
    const bf16* asrc = cs.A + at * kChunk * kChunk;
#pragma unroll
    for (int n = 0; n < TA; ++n) {
      const int idx = tid + n * NT, t = idx / (kChunk / 8), s = (idx % (kChunk / 8)) * 8;
      cp_async16(&sg.t.v[t][sg.t.sw(t, s)], tsrc + t * kChunk + s);
      cp_async16(&sg.a.v[t][sg.a.sw(t, s)], asrc + t * kChunk + s);
    }
#pragma unroll
    for (int n = 0; n < VC; ++n) {
      const int idx = tid + n * NT, t = idx / (kBV / 8), j = (idx % (kBV / 8)) * 8, r = r0 + t;
      const bool in = r >= 0 && r < rows;
      cp_async16(&sg.v[t][j], vsrc + (in ? size_t(r) * vd + j : 0), in);
    }
    if (tid < kChunk / 2) {  // gamma and beta: 8 copies each
      const int w = (tid % (kChunk / 4)) * 4;
      const bool gm = tid < kChunk / 4;
      cp_async16((gm ? sg.gam : sg.beta) + w, (gm ? cs.gam : cs.beta) + at * kChunk + w);
    }
    cp_async_commit();
  };

  if (chunks > 0) fetch(0, sm.s[0]);  // chunk 0's copies under the state's loads
  // The state in global memory is [dv][dk]: st[m][e] is S[j0 + jw + 2 tq + e % 2][16 m + g + 8 (e / 2)] (8 lanes of a
  // tq write 32 consecutive bytes of a value column's row).
  auto state_at = [&](int m, int e) {
    return size_t(j0 + jw + 2 * tq + (e & 1)) * kDK + 16 * m + g + 8 * (e >> 1);
  };
  float st[kDK / 16][4];
#pragma unroll
  for (int m = 0; m < kDK / 16; ++m)
#pragma unroll
    for (int e = 0; e < 4; ++e) st[m][e] = Sh[state_at(m, e)];
  auto store_state = [&](float* dst) {
#pragma unroll
    for (int m = 0; m < kDK / 16; ++m)
#pragma unroll
      for (int e = 0; e < 4; ++e) dst[state_at(m, e)] = st[m][e];
  };
  if (Ssnap && snap_chunks == 0) store_state(Ssnap);  // the pass starts at the boundary
  for (int c = 0; c < chunks; ++c) {
    const AllStage& sg = sm.s[c & 1];
    cp_async_wait<0>();  // this thread's copies of chunk c
    __syncthreads();     // every thread's, and every warp is past chunk c - 1 (whose stage the next copies fill)
    if (c + 1 < chunks) fetch(c + 1, sm.s[(c + 1) & 1]);
    const int r0 = c * kChunk - off;
    // Per row t = 16 m + g + 8 hf of this thread's accumulators: G_t, beta_t, f_t = exp(gamma_last - gamma_t).
    const float glast = sg.gam[kChunk - 1];
    float gr[2][2], br[2][2], fr[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int t = 16 * m + g + 8 * hf;
        gr[m][hf] = expf(sg.gam[t]);
        br[m][hf] = sg.beta[t];
        fr[m][hf] = expf(glast - sg.gam[t]);
      }
    // P = K S^T and Q S^T over the key dims (ascending), one B fragment of the state for both (a k step's four
    // fragments loaded before its four products)
    float p[2][4] = {}, o[2][4] = {};
#pragma unroll
    for (int kt = 0; kt < kDK / 16; ++kt) {
      uint32_t b[2], ka[2][4], qa[2][4];
      acc_to_b(b, st[kt][0], st[kt][1], st[kt][2], st[kt][3]);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        frag_a_sw(ka[m], sg.k, 16 * m, 16 * kt, lane);
        frag_a_sw(qa[m], sg.q, 16 * m, 16 * kt, lane);
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        mma_bf16(p[m], ka[m], b);
        mma_bf16(o[m], qa[m], b);
      }
    }
    // Y = beta (V - G P) as U's B operand; O starts as G (Q S^T)
    uint32_t yb[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const auto* vrow = reinterpret_cast<const __nv_bfloat162*>(&sg.v[16 * m + g][jw + 2 * tq]);
      const float2 vlo = __bfloat1622float2(vrow[0]), vhi = __bfloat1622float2(vrow[8 * kLdV / 2]);  // row + 8
      acc_to_b(yb[m], br[m][0] * (vlo.x - gr[m][0] * p[m][0]), br[m][0] * (vlo.y - gr[m][0] * p[m][1]),
               br[m][1] * (vhi.x - gr[m][1] * p[m][2]), br[m][1] * (vhi.y - gr[m][1] * p[m][3]));
      o[m][0] *= gr[m][0], o[m][1] *= gr[m][0], o[m][2] *= gr[m][1], o[m][3] *= gr[m][1];
    }
    // U = T Y (T lower triangular: its block above the diagonal, zero, left out)
    float u[2][4] = {};
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int kt = 0; kt <= m; ++kt) {
        uint32_t a[4];
        frag_a_sw(a, sg.t, 16 * m, 16 * kt, lane);
        mma_bf16(u[m], a, yb[kt]);
      }
    uint32_t ub[2][2], fb[2][2];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      acc_to_b(ub[kt], u[kt][0], u[kt][1], u[kt][2], u[kt][3]);
      acc_to_b(fb[kt], fr[kt][0] * u[kt][0], fr[kt][0] * u[kt][1], fr[kt][1] * u[kt][2], fr[kt][1] * u[kt][3]);
    }
    // O += A U (A lower triangular too), stored as bf16 pairs (columns 2 tq, 2 tq + 1: one 4-byte store)
    bf16* obase = out16 + h * d.dv + j0 + jw + 2 * tq;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int kt = 0; kt <= m; ++kt) {
        uint32_t a[4];
        frag_a_sw(a, sg.a, 16 * m, 16 * kt, lane);
        mma_bf16(o[m], a, ub[kt]);
      }
      const int r_lo = r0 + 16 * m + g, r_hi = r_lo + 8;
      if (r_lo >= 0 && r_lo < rows)
        *reinterpret_cast<uint32_t*>(obase + size_t(r_lo) * vd) = pack_bf16(o[m][0], o[m][1]);
      if (r_hi >= 0 && r_hi < rows)
        *reinterpret_cast<uint32_t*>(obase + size_t(r_hi) * vd) = pack_bf16(o[m][2], o[m][3]);
    }
    // S^T' = G_last S^T + K^T (f U), the chunk rows ascending (two key-dim tiles' fragments loaded at once)
    const float decay = expf(glast);
#pragma unroll
    for (int m = 0; m < kDK / 16; m += 2) {
      uint32_t ka[2][2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) frag_a_t_sw(ka[i][kt], sg.k, 16 * (m + i), 16 * kt, lane);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) st[m + i][e] *= decay;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) mma_bf16(st[m + i], ka[i][kt], fb[kt]);
      }
    }
    if (Ssnap && c + 1 == snap_chunks) store_state(Ssnap);  // the state at the boundary
  }
  store_state(Sh);
}

// ---- A gated delta product's chunks (gdp_chunk): kGdpUpdates rows a token, an output a token ----
// gdn_chunk's products on gdp_conv_prep's rows.  Only a token's last row has a q and an output that is read, so Q, A
// and O take a chunk's output rows alone: row i of them is the chunk's row t0 + u i (u = kGdpUpdates), at most 11 of
// its 32, one 16-row tile.  The scan is k_gdn_chunk_scan_all16's (each warp its value columns' state) with v in
// float32 and float32 outputs, so every sum adds k_gdn_chunk_scan's products in its order: its bits.
constexpr int kOutRows = 16;                                       // rows of Q's and A's tile
constexpr int kOutMost = (kChunk + kGdpUpdates - 1) / kGdpUpdates;  // output rows a chunk holds at most
static_assert(kOutMost <= kOutRows, "a chunk's output rows are one tile");
struct GdpChunkScratch {
  interfaces::op_sizing::GdpPackedLayout packed;
  bf16 *T, *A;  // per (chunk, value head): [32][32] and [16][32]
  float *gam, *beta;
};
// The output rows of the chunk whose row 0 is the pass's row r0 (< 0: before it): the first in the chunk, and its token.
__device__ __forceinline__ void out_rows(int r0, int& t0, int& token0) {
  t0 = (kGdpUpdates - 1 + kChunk * kGdpUpdates - r0 % kGdpUpdates) % kGdpUpdates;
  token0 = (r0 + t0 - (kGdpUpdates - 1)) / kGdpUpdates;  // exact
}

// k_gdn_chunk_tri with A's output rows alone.  grid (chunks, nk); block 128: warps 0, 1 and 3 K K^T's tiles (rows
// 16 (w % 2) .., columns 16 (w / 2) ..; the fourth is above L's diagonal), warp 2 Q K^T's two.
__global__ void __launch_bounds__(128) k_gdp_chunk_tri(GdnBufs bufs, int rows, int off, GdpChunkScratch cs) {
  __shared__ __align__(16) union {
    struct {
      Tile<kChunk, kLdK> k;
      Tile<kOutRows, kLdK> q;
    } in;
    TriMats m;  // once K and Q are used
  } u;
  __shared__ float sg[kChunk], sb[kChunk];
  const GdnDims d = bufs.d;
  const int c = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, pr = 16 * (warp & 1), pc = 16 * (warp >> 1);
  const int rep = d.rep(), r0 = c * kChunk - off, tokens = rows / kGdpUpdates;
  int t0, token0;
  out_rows(r0, t0, token0);
  const float* B = bufs.base;
  stage_rows<128>(u.in.k, qk_rows<true>(B, cs.packed.k), d.nk, kh, r0, rows, tid);
  const bf16* qsrc = qk_rows<true>(B, cs.packed.q);
  for (int idx = tid; idx < kOutRows * kDK / 8; idx += 128) {
    const int i = idx / (kDK / 8), e = (idx % (kDK / 8)) * 8, r = token0 + i;
    const bool in = t0 + kGdpUpdates * i < kChunk && r >= 0 && r < tokens;
    *reinterpret_cast<uint4*>(&u.in.q.v[i][e]) =
        in ? *reinterpret_cast<const uint4*>(qsrc + (size_t(r) * d.nk + kh) * kDK + e) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  float kk[2][4] = {}, qk[4][4] = {};
  if (warp == 2) warp_mma<4>(qk, u.in.q, 0, u.in.k, 0, kDK, lane);
  else warp_mma<2>(kk, u.in.k, pr, u.in.k, pc, kDK, lane);
  for (int hv = 0; hv < rep; ++hv) {
    const int h = d.value_head(kh, hv);
    const size_t at = size_t(c) * d.nv + h;
    __syncthreads();  // K and Q are read (their space becomes L and T); the last head's T is out
    if (tid < kChunk) {
      const int r = r0 + tid;
      const bool in = r >= 0 && r < rows;
      sg[tid] = in && r % kGdpUpdates == 0 ? B[cs.packed.g + size_t(r / kGdpUpdates) * d.nv + h] : 0.f;
      sb[tid] = in ? B[cs.packed.beta + size_t(r) * d.nv + h] : 0.f;
    }
    __syncthreads();
    if (warp == 0) chunk_cumsum(sg, lane);
    __syncthreads();
    if (warp == 2) {
      bf16* A = cs.A + at * kOutRows * kChunk;
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {  // (row i, s) and (i, s + 1), s even: one bf16 pair
          const int i = g + 8 * (e >> 1), t = min(t0 + kGdpUpdates * i, kChunk - 1), s = 8 * n + 2 * tq;
          *reinterpret_cast<uint32_t*>(A + i * kChunk + s) =
              pack_bf16(s <= t ? expf(sg[t] - sg[s]) * qk[n][e] : 0.f,
                        s + 1 <= t ? expf(sg[t] - sg[s + 1]) * qk[n][e + 1] : 0.f);
        }
    } else {
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = pr + g + 8 * (e >> 1), s = pc + 8 * n + 2 * tq + (e & 1);
          u.m.l[t][s] = s < t ? sb[t] * expf(sg[t] - sg[s]) * kk[n][e] : 0.f;
        }
    }
    __syncthreads();
    chunk_inverse(u.m, tid);
    bf16* T = cs.T + at * kChunk * kChunk;
    for (int idx = tid; idx < kChunk * kChunk / 2; idx += 128) {
      const int t = idx / (kChunk / 2), s2 = 2 * (idx % (kChunk / 2));
      *reinterpret_cast<uint32_t*>(T + t * kChunk + s2) = pack_bf16(u.m.t[t][s2], u.m.t[t][s2 + 1]);
    }
    if (tid < kChunk) {
      cs.gam[at * kChunk + tid] = sg[tid];
      cs.beta[at * kChunk + tid] = sb[tid];
    }
  }
}

constexpr int kLdV32 = kBV + 8;  // V's float32 row stride: a warp's 8 rows of 8 columns on every bank twice
struct GdpStage {
  SwizTile<kChunk, kDK> k;
  SwizTile<kOutRows, kDK> q;
  SwizTile<kChunk, kChunk> t;
  SwizTile<kOutRows, kChunk> a;
  float v[kChunk][kLdV32];
  float gam[kChunk], beta[kChunk];
};
static_assert(sizeof(GdpStage) == 20736, "each stage and member starts 16-byte aligned for the 16-byte copies");
// Stages of the scan's ring: the inputs of the next STAGES - 1 chunks are on their way while one computes.  Four (one
// block an SM) where the scan's blocks are no more than the SMs, else two (two blocks an SM): the same bits.
constexpr int kDeepStages = 4, kWideStages = 2;

// grid (nv, dv / kBV); block 32 kAllWarps.  O float32 [tokens][nv dv].
template <int STAGES>
__global__ void __launch_bounds__(32 * kAllWarps, STAGES == kDeepStages ? 1 : 2)
    k_gdp_chunk_scan(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, float* out, int rows,
                     int off, int chunks, GdpChunkScratch cs, int snap_sel, int snap_chunks) {
  constexpr int NT = 32 * kAllWarps, U = kGdpUpdates;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  GdpStage* const ring = reinterpret_cast<GdpStage*>(smem_raw);
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, j0 = blockIdx.y * kBV, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, jw = kAllCols * warp;
  const int kh = d.key_head(h), vd = d.nv * d.dv, tokens = rows / U;
  const float* B = bufs.base;
  float* Sh = S + size_t(slot_of(P, sel)) * s_stride + size_t(h) * d.dv * kDK;
  float* Ssnap = snap_sel >= 0 ? S + size_t(slot_of(P, snap_sel)) * s_stride + size_t(h) * d.dv * kDK : nullptr;
  const bf16* ksrc = qk_rows<true>(B, cs.packed.k);
  const bf16* qsrc = qk_rows<true>(B, cs.packed.q);
  const float* vsrc = B + cs.packed.v + h * d.dv + j0;
  constexpr int KC = kChunk * kDK / 8 / NT, VC = kChunk * kBV / 4 / NT, TC = kChunk * kChunk / 8 / NT;
  static_assert(KC * NT * 8 == kChunk * kDK && VC * NT * 4 == kChunk * kBV && TC * NT * 8 == kChunk * kChunk,
                "a chunk's copies spread evenly over the threads");
  // Chunk c's inputs into its stage by cp.async (rows outside the pass zero), one commit group (an empty one past the
  // last chunk, so that the groups behind chunk c's are always STAGES - 2).
  auto fetch = [&](int c) {
    if (c < chunks) {
      GdpStage& sg = ring[c % STAGES];
      const int r0 = c * kChunk - off;
      const size_t at = size_t(c) * d.nv + h;
#pragma unroll
      for (int n = 0; n < KC; ++n) {
        const int idx = tid + n * NT, t = idx / (kDK / 8), i = (idx % (kDK / 8)) * 8, r = r0 + t;
        const bool in = r >= 0 && r < rows;
        cp_async16(&sg.k.v[t][sg.k.sw(t, i)], ksrc + (in ? (size_t(r) * d.nk + kh) * kDK + i : 0), in);
      }
      int t0, token0;
      out_rows(r0, t0, token0);
      // ldmatrix reads the whole tile, including rows with no output in this chunk.
      for (int idx = tid; idx < kOutRows * kDK / 8; idx += NT) {
        const int i = idx / (kDK / 8), e = (idx % (kDK / 8)) * 8, r = token0 + i;
        const bool in = t0 + U * i < kChunk && r >= 0 && r < tokens;
        cp_async16(&sg.q.v[i][sg.q.sw(i, e)], qsrc + (in ? (size_t(r) * d.nk + kh) * kDK + e : 0), in);
      }
#pragma unroll
      for (int n = 0; n < VC; ++n) {
        const int idx = tid + n * NT, t = idx / (kBV / 4), j = (idx % (kBV / 4)) * 4, r = r0 + t;
        const bool in = r >= 0 && r < rows;
        cp_async16(&sg.v[t][j], vsrc + (in ? size_t(r) * vd + j : 0), in);
      }
#pragma unroll
      for (int n = 0; n < TC; ++n) {
        const int idx = tid + n * NT, t = idx / (kChunk / 8), s = (idx % (kChunk / 8)) * 8;
        cp_async16(&sg.t.v[t][sg.t.sw(t, s)], cs.T + (at * kChunk + t) * kChunk + s);
      }
      if (tid < kOutRows * kChunk / 8) {
        const int i = tid / (kChunk / 8), s = (tid % (kChunk / 8)) * 8;
        cp_async16(&sg.a.v[i][sg.a.sw(i, s)], cs.A + (at * kOutRows + i) * kChunk + s);
      } else if (tid >= NT - kChunk / 2) {  // gamma and beta: 8 copies each
        const int w = tid - (NT - kChunk / 2), e = (w % (kChunk / 4)) * 4;
        const bool gm = w < kChunk / 4;
        cp_async16((gm ? sg.gam : sg.beta) + e, (gm ? cs.gam : cs.beta) + at * kChunk + e);
      }
    }
    cp_async_commit();
  };
#pragma unroll
  for (int c = 0; c < STAGES - 1; ++c) fetch(c);
  // The state in global memory is [dv][dk]: st[m][e] is S[j0 + jw + 2 tq + e % 2][16 m + g + 8 (e / 2)].
  auto state_at = [&](int m, int e) {
    return size_t(j0 + jw + 2 * tq + (e & 1)) * kDK + 16 * m + g + 8 * (e >> 1);
  };
  float st[kDK / 16][4];
#pragma unroll
  for (int m = 0; m < kDK / 16; ++m)
#pragma unroll
    for (int e = 0; e < 4; ++e) st[m][e] = Sh[state_at(m, e)];
  auto store_state = [&](float* dst) {
#pragma unroll
    for (int m = 0; m < kDK / 16; ++m)
#pragma unroll
      for (int e = 0; e < 4; ++e) dst[state_at(m, e)] = st[m][e];
  };
  if (Ssnap && snap_chunks == 0) store_state(Ssnap);  // the pass starts at the boundary
  for (int c = 0; c < chunks; ++c) {
    const GdpStage& sg = ring[c % STAGES];
    cp_async_wait<STAGES - 2>();  // this thread's copies of chunk c
    __syncthreads();  // every thread's, and every warp is past chunk c - 1 (whose stage the next copies fill)
    fetch(c + STAGES - 1);
    const int r0 = c * kChunk - off;
    int t0, token0;
    out_rows(r0, t0, token0);
    // P = K S^T and Q S^T over the key dims (ascending), one B fragment of the state for both
    float p[2][4] = {}, o[4] = {};
#pragma unroll
    for (int kt = 0; kt < kDK / 16; ++kt) {
      uint32_t b[2], ka[2][4], qa[4];
      acc_to_b(b, st[kt][0], st[kt][1], st[kt][2], st[kt][3]);
      frag_a_sw(ka[0], sg.k, 0, 16 * kt, lane);
      frag_a_sw(ka[1], sg.k, 16, 16 * kt, lane);
      frag_a_sw(qa, sg.q, 0, 16 * kt, lane);
      mma_bf16(p[0], ka[0], b);
      mma_bf16(p[1], ka[1], b);
      mma_bf16(o, qa, b);
    }
    // Y = beta (V - G P) as U's B operand
    const float glast = sg.gam[kChunk - 1];
    uint32_t yb[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lo = 16 * m + g, hi = lo + 8;
      const float2 vlo = *reinterpret_cast<const float2*>(&sg.v[lo][jw + 2 * tq]);
      const float2 vhi = *reinterpret_cast<const float2*>(&sg.v[hi][jw + 2 * tq]);
      const float ga = expf(sg.gam[lo]), gb = expf(sg.gam[hi]), ba = sg.beta[lo], bb = sg.beta[hi];
      acc_to_b(yb[m], ba * (vlo.x - ga * p[m][0]), ba * (vlo.y - ga * p[m][1]), bb * (vhi.x - gb * p[m][2]),
               bb * (vhi.y - gb * p[m][3]));
    }
    // U = T Y (T lower triangular: its block above the diagonal, zero, left out)
    float u[2][4] = {};
    {
      uint32_t a[3][4];
      frag_a_sw(a[0], sg.t, 0, 0, lane);
      frag_a_sw(a[1], sg.t, 16, 0, lane);
      frag_a_sw(a[2], sg.t, 16, 16, lane);
      mma_bf16(u[0], a[0], yb[0]);
      mma_bf16(u[1], a[1], yb[0]);
      mma_bf16(u[1], a[2], yb[1]);
    }
    uint32_t ub[2][2], fb[2][2];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const float fa = expf(glast - sg.gam[16 * kt + g]), fc = expf(glast - sg.gam[16 * kt + g + 8]);
      acc_to_b(ub[kt], u[kt][0], u[kt][1], u[kt][2], u[kt][3]);
      acc_to_b(fb[kt], fa * u[kt][0], fa * u[kt][1], fc * u[kt][2], fc * u[kt][3]);
    }
    // O = G (Q S^T) + A U on the output rows
    {
      const int t_lo = t0 + U * g, t_hi = t_lo + U * 8;
      const bool in_lo = t_lo < kChunk && token0 + g >= 0 && token0 + g < tokens;
      const bool in_hi = t_hi < kChunk && token0 + g + 8 >= 0 && token0 + g + 8 < tokens;
      const float ga = expf(sg.gam[min(t_lo, kChunk - 1)]), gb = expf(sg.gam[min(t_hi, kChunk - 1)]);
      o[0] *= ga, o[1] *= ga, o[2] *= gb, o[3] *= gb;
      uint32_t a[2][4];
      frag_a_sw(a[0], sg.a, 0, 0, lane);
      frag_a_sw(a[1], sg.a, 0, 16, lane);
      mma_bf16(o, a[0], ub[0]);
      mma_bf16(o, a[1], ub[1]);
      float* at = out + h * d.dv + j0 + jw + 2 * tq;
      if (in_lo) *reinterpret_cast<float2*>(at + size_t(token0 + g) * vd) = make_float2(o[0], o[1]);
      if (in_hi) *reinterpret_cast<float2*>(at + size_t(token0 + g + 8) * vd) = make_float2(o[2], o[3]);
    }
    // S^T' = G_last S^T + K^T (f U), the chunk's rows ascending (four key-dim tiles' products in turn, so that none
    // waits for the one before it)
    const float decay = expf(glast);
#pragma unroll
    for (int m = 0; m < kDK / 16; m += 4) {
      uint32_t ka[2][4][4];
#pragma unroll
      for (int kt = 0; kt < 2; ++kt)
#pragma unroll
        for (int i = 0; i < 4; ++i) frag_a_t_sw(ka[kt][i], sg.k, 16 * (m + i), 16 * kt, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) st[m + i][e] *= decay;
#pragma unroll
      for (int kt = 0; kt < 2; ++kt)
#pragma unroll
        for (int i = 0; i < 4; ++i) mma_bf16(st[m + i], ka[kt][i], fb[kt]);
    }
    if (Ssnap && c + 1 == snap_chunks) store_state(Ssnap);  // the state at the boundary
  }
  store_state(Sh);
}

// ---- Mamba-2 (FLYX_GDN_RULE_SSM) chunked Structured State Space Duality (SSD) on TF32 tensor cores ----
// Mamba-2's B (K) and C (Q) are not L2-normalized, so naive bf16 MMA can drift on wide dynamic ranges; TF32 MMA
// (mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32, 10-bit mantissa + full 8-bit FP32 exponent, sm_80+) needs no
// manual rescaling and preserves tight Gate 5 precision.  Mamba-2 SSD has no triangular inverse (T = I):
//   gamma_t = sum_{u=0..t} g_u                     (g_u <= 0; gamma_t - gamma_s <= 0 for s <= t)
//   A[t][s] = (s <= t ? exp(gamma_t - gamma_s) * (Q_t . K_s) : 0)    (float32 [32][32], fits in [0, bufs.o_v()))
//   U_t     = dt_t * V_t
//   O_t     = exp(gamma_t) * (Q_t S^T) + sum_{s<=t} A[t][s] U_s + D_h * V_t
//   S'      = exp(gamma_{C-1}) * S + sum_{s=0..C-1} (exp(gamma_{C-1} - gamma_s) U_s) K_s^T
// Swizzled 32-bit TF32 tile (zero row padding, bank-conflict-free 16-byte ldmatrix_x4 AND K-major scalar reads):
// XORs bits 2..4 of column index by ((r & 3) << 3) ^ (r & 4), preserving 4-element (16-byte) contiguity.
template <int R, int C>
struct SwizTile32 {
  static_assert(C % 32 == 0, "swizzle mask matches multiples of 32 32-bit elements");
  uint32_t v[R][C];
  __device__ __forceinline__ static int sw(int r, int c) { return c ^ ((r & 3) << 3) ^ (r & 4); }
  __device__ __forceinline__ void put(int r, int c, float x) { v[r][sw(r, c)] = float_to_tf32(x); }
  __device__ __forceinline__ void put2(int r, int c, float a, float b) {
    *reinterpret_cast<uint2*>(&v[r][sw(r, c)]) = make_uint2(float_to_tf32(a), float_to_tf32(b));
  }
  __device__ __forceinline__ void put4(int r, int c, float4 x) {
    *reinterpret_cast<uint4*>(&v[r][sw(r, c)]) =
        make_uint4(float_to_tf32(x.x), float_to_tf32(x.y), float_to_tf32(x.z), float_to_tf32(x.w));
  }
};

template <int RA, int CA>
__device__ __forceinline__ void frag_a_tf32(uint32_t a[4], const SwizTile32<RA, CA>& A, int row0, int k0, int lane) {
  const int r = row0 + (lane & 15), c = k0 + 4 * (lane >> 4);
  ldmatrix_x4(a, &A.v[r][SwizTile32<RA, CA>::sw(r, c)]);
}
template <int RB, int CB>
__device__ __forceinline__ void frag_b2_tf32(uint32_t b[4], const SwizTile32<RB, CB>& Bn, int n0, int k0, int lane) {
  const int r = n0 + (lane & 7) + 8 * (lane >> 4), c = k0 + 4 * ((lane >> 3) & 1);
  ldmatrix_x4(b, &Bn.v[r][SwizTile32<RB, CB>::sw(r, c)]);
}
template <int RB, int CB>
__device__ __forceinline__ void frag_b_kmajor_tf32(uint32_t b[2], const SwizTile32<RB, CB>& Bk, int n0, int k0,
                                                   int lane) {
  const int g = lane >> 2, tq = lane & 3;
  const int r0 = k0 + tq, r1 = k0 + tq + 4, col = n0 + g;
  b[0] = Bk.v[r0][SwizTile32<RB, CB>::sw(r0, col)];
  b[1] = Bk.v[r1][SwizTile32<RB, CB>::sw(r1, col)];
}

template <int NT, int RA, int CA, int RB, int CB>
__device__ __forceinline__ void warp_mma_tf32(float (&acc)[NT][4], const SwizTile32<RA, CA>& A, int row0,
                                              const SwizTile32<RB, CB>& Bn, int n0, int K, int lane) {
  static_assert(NT % 2 == 0, "two n tiles per ldmatrix");
#pragma unroll 2
  for (int k0 = 0; k0 < K; k0 += 8) {
    uint32_t a[4];
    frag_a_tf32(a, A, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t b[4];
      frag_b2_tf32(b, Bn, n0 + 8 * j, k0, lane);
      mma_tf32(acc[j], a, b);
      mma_tf32(acc[j + 1], a, b + 2);
    }
  }
}

template <int NT, int RA, int CA, int RB, int CB>
__device__ __forceinline__ void warp_mma_kb_tf32(float (&acc)[NT][4], const SwizTile32<RA, CA>& A, int row0,
                                                 const SwizTile32<RB, CB>& Bk, int n0, int K, int lane) {
#pragma unroll 2
  for (int k0 = 0; k0 < K; k0 += 8) {
    uint32_t a[4];
    frag_a_tf32(a, A, row0, k0, lane);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      uint32_t b[2];
      frag_b_kmajor_tf32(b, Bk, n0 + 8 * j, k0, lane);
      mma_tf32(acc[j], a, b);
    }
  }
}

// Mamba-2 SSD tri outputs per (chunk, value head): A in float32 ([32][32], 1024 floats — same byte footprint as
// GDN's bf16 T + A), plus float32 gamma and dt ([32] each): 1088 floats total, fitting inside [0, bufs.o_v()).
struct SsmChunkScratch {
  float *A, *gam, *dt;
};

// grid (chunks, nk); block 128: Q K^T once per (chunk, key head) via TF32 MMA, then lower-triangular
// A[t][s] = (s <= t ? exp(gamma_t - gamma_s) * (Q_t . K_s) : 0) in float32 for each value head in the group.
template <int DK>
__global__ void __launch_bounds__(128) k_ssm_chunk_tri(GdnBufs bufs, int rows, int off, SsmChunkScratch cs) {
  pdl_trigger();
  __shared__ __align__(16) SwizTile32<kChunk, DK> sk, sq;
  __shared__ float sg[kChunk], sdt[kChunk];
  const GdnDims d = bufs.d;
  const int c = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, pr = 16 * (warp & 1), pc = 16 * (warp >> 1);
  const int rep = d.rep(), r0 = c * kChunk - off;
  const float* B = bufs.base;
  const float* ksrc = B + bufs.o_kn();
  const float* qsrc = B + bufs.o_qn();
  for (int idx = tid; idx < kChunk * DK / 4; idx += 128) {
    const int t = idx / (DK / 4), i = (idx % (DK / 4)) * 4, r = r0 + t;
    const bool in = r >= 0 && r < rows;
    const size_t at = in ? (size_t(r) * d.nk + kh) * DK + i : 0;
    sk.put4(t, i, in ? *reinterpret_cast<const float4*>(ksrc + at) : make_float4(0.f, 0.f, 0.f, 0.f));
    sq.put4(t, i, in ? *reinterpret_cast<const float4*>(qsrc + at) : make_float4(0.f, 0.f, 0.f, 0.f));
  }
  __syncthreads();
  float qk[2][4] = {};
  warp_mma_tf32<2>(qk, sq, pr, sk, pc, DK, lane);
  for (int hv = 0; hv < rep; ++hv) {
    const int h = d.value_head(kh, hv);
    const size_t at = size_t(c) * d.nv + h;
    if (tid < kChunk) {
      const int r = r0 + tid;
      const bool in = r >= 0 && r < rows;
      sg[tid] = in ? B[bufs.o_g() + size_t(r) * d.nv + h] : 0.f;
      sdt[tid] = in ? B[bufs.o_beta() + size_t(r) * d.nv + h] : 0.f;
    }
    __syncthreads();
    if (warp == 0) chunk_cumsum(sg, lane);
    __syncthreads();
    float* A = cs.A + at * kChunk * kChunk;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int s0 = pc + 8 * n + 2 * tq;
      const int t_lo = pr + g, t_hi = t_lo + 8;
      // Upper triangular entries (s > t) strictly zeroed before expf to avoid 0 * inf = NaN.
      const float a0 = s0 <= t_lo ? expf(sg[t_lo] - sg[s0]) * qk[n][0] : 0.f;
      const float a1 = (s0 + 1) <= t_lo ? expf(sg[t_lo] - sg[s0 + 1]) * qk[n][1] : 0.f;
      const float a2 = s0 <= t_hi ? expf(sg[t_hi] - sg[s0]) * qk[n][2] : 0.f;
      const float a3 = (s0 + 1) <= t_hi ? expf(sg[t_hi] - sg[s0 + 1]) * qk[n][3] : 0.f;
      *reinterpret_cast<float2*>(A + t_lo * kChunk + s0) = make_float2(a0, a1);
      *reinterpret_cast<float2*>(A + t_hi * kChunk + s0) = make_float2(a2, a3);
    }
    if (tid < kChunk) {
      cs.gam[at * kChunk + tid] = sg[tid];
      cs.dt[at * kChunk + tid] = sdt[tid];
    }
    __syncthreads();
  }
}

template <int DK>
struct SsmScanSmem {
  SwizTile32<kChunk, DK> qk;  // Q during GEMM 1, then K during GEMM 3
  union {
    SwizTile32<kBV, DK> s;  // S during GEMM 1 (dead before m is staged)
    struct {
      SwizTile32<kChunk, kChunk> a;  // A [32][32]
      SwizTile32<kBV, kChunk> u;     // U^T [32][32], U_t = dt_t * V_t
      SwizTile32<kBV, kChunk> uf;    // (f U)^T [32][32], f_t = exp(gam_last - gam_t)
    } m;
  };
  float gam[kChunk], dt[kChunk];
};
static_assert(sizeof(SsmScanSmem<128>) == 33024, "Mamba-2 TF32 scan shared memory (3 blocks per 100 KB SM)");
static_assert(sizeof(SsmScanSmem<64>) == 20736, "Mamba-2 TF32 scan shared memory (DK=64)");

// grid (nv, dv / kBV); block 128 (4 warps).  Float32 state stays in registers; 3 TF32 MMAs per 32-token chunk:
//   1. O = exp(gamma) * (Q S^T) + D * V
//   2. O += A U
//   3. S' = exp(gamma_last) * S + (f U)^T K
template <int DK>
__global__ void __launch_bounds__(32 * kScanWarps, 3)
    k_ssm_chunk_scan(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, float* out, int rows,
                     int off, int chunks, SsmChunkScratch cs, int snap_sel, int snap_chunks) {
  pdl_trigger();
  constexpr int NT = 32 * kScanWarps;
  constexpr int kHalfK = DK / 2;
  constexpr int kNTState = kHalfK / 8;
  __shared__ __align__(16) SsmScanSmem<DK> sm;
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, j0 = blockIdx.y * kBV, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3, rw = 16 * (warp & 1), cw = warp >> 1;
  const int pr = 16 * (warp & 1), pc = 16 * (warp >> 1);
  const int kh = d.key_head(h), vd = d.nv * d.dv;
  const float* B = bufs.base;
  const float* ksrc = B + bufs.o_kn();
  const float* qsrc = B + bufs.o_qn();
  const float* vbase = B + bufs.o_v() + h * d.dv + j0;
  const float skip_w = bufs.D ? bufs.D[h] : 0.f;
  float* Sh = S + size_t(slot_of(P, sel)) * s_stride + size_t(h) * d.dv * DK;
  float* Ssnap = snap_sel >= 0 ? S + size_t(slot_of(P, snap_sel)) * s_stride + size_t(h) * d.dv * DK : nullptr;

  float st[kNTState][4];
  auto store_state = [&](float* dst) {
#pragma unroll
    for (int n = 0; n < kNTState; ++n) {
      const int j = j0 + rw + g, i = kHalfK * cw + 8 * n + 2 * tq;
      *reinterpret_cast<float2*>(dst + size_t(j) * DK + i) = make_float2(st[n][0], st[n][1]);
      *reinterpret_cast<float2*>(dst + size_t(j + 8) * DK + i) = make_float2(st[n][2], st[n][3]);
    }
  };
#pragma unroll
  for (int n = 0; n < kNTState; ++n) {
    const int j = j0 + rw + g, i = kHalfK * cw + 8 * n + 2 * tq;
    const float2 lo = *reinterpret_cast<const float2*>(Sh + size_t(j) * DK + i);
    const float2 hi = *reinterpret_cast<const float2*>(Sh + size_t(j + 8) * DK + i);
    st[n][0] = lo.x, st[n][1] = lo.y, st[n][2] = hi.x, st[n][3] = hi.y;
  }
  if (Ssnap && snap_chunks == 0) store_state(Ssnap);

  constexpr int KQ = kChunk * DK / 4 / NT;
  constexpr int AQ = kChunk * kChunk / 4 / NT;
  static_assert(KQ * NT * 4 == kChunk * DK && AQ * NT * 4 == kChunk * kChunk,
                "chunk inputs spread evenly over threads");

  for (int c = 0; c < chunks; ++c) {
    const int r0 = c * kChunk - off;
    const size_t at = size_t(c) * d.nv + h;
#pragma unroll
    for (int q = 0; q < KQ; ++q) {
      const int idx = tid + q * NT, t = idx / (DK / 4), i = (idx % (DK / 4)) * 4, r = r0 + t;
      const bool in = r >= 0 && r < rows;
      const float4 qv = in ? *reinterpret_cast<const float4*>(qsrc + (size_t(r) * d.nk + kh) * DK + i)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
      sm.qk.put4(t, i, qv);
    }
#pragma unroll
    for (int n = 0; n < kNTState; ++n) {
      const int j = rw + g, i = kHalfK * cw + 8 * n + 2 * tq;
      sm.s.put2(j, i, st[n][0], st[n][1]);
      sm.s.put2(j + 8, i, st[n][2], st[n][3]);
    }
    if (tid < kChunk) {
      sm.gam[tid] = cs.gam[at * kChunk + tid];
      sm.dt[tid] = cs.dt[at * kChunk + tid];
    }
    float vv[2][4];
    const int r_lo = r0 + pr + g, r_hi = r_lo + 8;
    const bool in_lo = r_lo >= 0 && r_lo < rows, in_hi = r_hi >= 0 && r_hi < rows;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int j = pc + 8 * n + 2 * tq;
      const float2 v0 = in_lo ? *reinterpret_cast<const float2*>(vbase + size_t(r_lo) * vd + j) : make_float2(0.f, 0.f);
      const float2 v1 = in_hi ? *reinterpret_cast<const float2*>(vbase + size_t(r_hi) * vd + j) : make_float2(0.f, 0.f);
      vv[n][0] = v0.x, vv[n][1] = v0.y, vv[n][2] = v1.x, vv[n][3] = v1.y;
    }
    __syncthreads();

    float o[2][4] = {};
    warp_mma_tf32<2>(o, sm.qk, pr, sm.s, pc, DK, lane);
    const float ga = expf(sm.gam[pr + g]), gb = expf(sm.gam[pr + g + 8]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      o[n][0] = __fmaf_rn(skip_w, vv[n][0], __fmul_rn(ga, o[n][0]));
      o[n][1] = __fmaf_rn(skip_w, vv[n][1], __fmul_rn(ga, o[n][1]));
      o[n][2] = __fmaf_rn(skip_w, vv[n][2], __fmul_rn(gb, o[n][2]));
      o[n][3] = __fmaf_rn(skip_w, vv[n][3], __fmul_rn(gb, o[n][3]));
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < KQ; ++q) {
      const int idx = tid + q * NT, t = idx / (DK / 4), i = (idx % (DK / 4)) * 4, r = r0 + t;
      const bool in = r >= 0 && r < rows;
      const float4 kv = in ? *reinterpret_cast<const float4*>(ksrc + (size_t(r) * d.nk + kh) * DK + i)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
      sm.qk.put4(t, i, kv);
    }
    const float* asrc = cs.A + at * kChunk * kChunk;
#pragma unroll
    for (int q = 0; q < AQ; ++q) {
      const int idx = tid + q * NT, t = idx / (kChunk / 4), s4 = (idx % (kChunk / 4)) * 4;
      sm.m.a.put4(t, s4, *reinterpret_cast<const float4*>(asrc + t * kChunk + s4));
    }
    const float glast = sm.gam[kChunk - 1];
    const float dta = sm.dt[pr + g], dtb = sm.dt[pr + g + 8];
    const float fa = expf(glast - sm.gam[pr + g]), fb = expf(glast - sm.gam[pr + g + 8]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int t = pr + g + 8 * (e >> 1), j = pc + 8 * n + 2 * tq + (e & 1);
        const float uv = (e < 2 ? dta : dtb) * vv[n][e];
        sm.m.u.put(j, t, uv);
        sm.m.uf.put(j, t, (e < 2 ? fa : fb) * uv);
      }
    }
    __syncthreads();

    warp_mma_tf32<2>(o, sm.m.a, pr, sm.m.u, pc, pr == 0 ? 16 : kChunk, lane);
    float* obase = out + h * d.dv + j0;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int j = pc + 8 * n + 2 * tq;
      if (in_lo) *reinterpret_cast<float2*>(obase + size_t(r_lo) * vd + j) = make_float2(o[n][0], o[n][1]);
      if (in_hi) *reinterpret_cast<float2*>(obase + size_t(r_hi) * vd + j) = make_float2(o[n][2], o[n][3]);
    }

    const float decay = expf(glast);
#pragma unroll
    for (int n = 0; n < kNTState; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) st[n][e] *= decay;
    warp_mma_kb_tf32<kNTState>(st, sm.m.uf, rw, sm.qk, kHalfK * cw, kChunk, lane);
    if (Ssnap && c + 1 == snap_chunks) store_state(Ssnap);
    __syncthreads();
  }
  store_state(Sh);
}

template <int DK>
void ssm_chunk_carveout() {
  static const bool done = [&] {
    cudaFuncSetAttribute(k_ssm_chunk_tri<DK>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         int(cudaSharedmemCarveoutMaxShared));
    cudaFuncSetAttribute(k_ssm_chunk_scan<DK>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         int(cudaSharedmemCarveoutMaxShared));
    return true;
  }();
  (void)done;
}

bool scan_all16_smem_ok() {
  static const bool ok = set_dynamic_smem(k_gdn_chunk_scan_all16, sizeof(AllSmem), true);
  return ok;
}

// gdn_chunk's conditions (gdn_chunk_fits) and the shared memory its scan instance launches with, set once.
template <bool IN16>
bool scan_smem_ok() {
  static const bool ok = set_dynamic_smem(k_gdn_chunk_scan<IN16>, sizeof(ScanSmem), true);
  return ok;
}

template <int STAGES>
bool gdp_scan_smem_ok() {
  static const bool ok = set_dynamic_smem(k_gdp_chunk_scan<STAGES>, STAGES * sizeof(GdpStage), true);
  return ok;
}

// The intermediates go into [0, bufs.o_v()) (sized for max_chunks of this prefill buffer): T and A in bf16 (or
// Mamba-2's float32 A), gamma and beta/dt in float32, the floats 16-byte aligned (1088 floats a chunk and head).
bool chunk_fits(const float* S, size_t s_stride, const GdnBufs& bufs, const float* out, int rows) {
  const GdnDims& d = bufs.d;
  if (rows < 1 || bufs.slot_stride != 0 || !gdn_chunk_takes(d) || reinterpret_cast<uintptr_t>(S) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(out) % 8 != 0 || s_stride % 4 != 0 || reinterpret_cast<uintptr_t>(bufs.base) % 16)
    return false;
  if (rows > bufs.rows_cap) return false;
  auto need = [&](int nc) {
    return size_t(nc) * d.nv * (2 * kChunk * kChunk * sizeof(bf16) + 2 * kChunk * sizeof(float));
  };
  return need((kChunk - 1 + bufs.rows_cap + kChunk - 1) / kChunk) <= bufs.o_v() * sizeof(float);
}

// ALL16: bf16 v too (gdn_conv_prep_all16's rows) and bf16 O, the scan k_gdn_chunk_scan_all16 (IN16 with it).
template <bool IN16, bool ALL16 = false>
bool launch_chunk(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out, int rows,
                  cudaStream_t st, int snap_sel, int snap_row) {
  static_assert(!ALL16 || IN16, "the all16 scan reads bf16 q, k and v");
  const GdnDims& d = bufs.d;
  if (!chunk_fits(S, s_stride, bufs, out, rows)) return false;
  const int off = pos0 % kChunk, chunks = (off + rows + kChunk - 1) / kChunk;
  const size_t ph = size_t(chunks) * d.nv;
  const bool snap = snap_sel >= 0 && snap_row >= 0 && snap_row < rows && (pos0 + snap_row) % kChunk == 0;
  const int snap_slot = snap ? snap_sel : -1, snap_chunks = snap ? (off + snap_row) / kChunk : -1;
  if (d.ssm) {
    if constexpr (IN16) return false;
    else {
      SsmChunkScratch cs;
      cs.A = bufs.base;
      cs.gam = cs.A + ph * kChunk * kChunk;
      cs.dt = cs.gam + ph * kChunk;
      if (d.dk == 128) {
        ssm_chunk_carveout<128>();
        k_ssm_chunk_tri<128><<<dim3(chunks, d.nk), 128, 0, st>>>(bufs, rows, off, cs);
        k_ssm_chunk_scan<128><<<dim3(d.nv, d.dv / kBV), 32 * kScanWarps, 0, st>>>(
            S, s_stride, sel, bufs, P, out, rows, off, chunks, cs, snap_slot, snap_chunks);
      } else {
        ssm_chunk_carveout<64>();
        k_ssm_chunk_tri<64><<<dim3(chunks, d.nk), 128, 0, st>>>(bufs, rows, off, cs);
        k_ssm_chunk_scan<64><<<dim3(d.nv, d.dv / kBV), 32 * kScanWarps, 0, st>>>(
            S, s_stride, sel, bufs, P, out, rows, off, chunks, cs, snap_slot, snap_chunks);
      }
      return true;
    }
  }
  if (ALL16 ? !scan_all16_smem_ok() : !scan_smem_ok<IN16>()) return false;
  ChunkScratch cs;
  cs.T = reinterpret_cast<bf16*>(bufs.base);
  cs.A = cs.T + ph * kChunk * kChunk;
  cs.gam = reinterpret_cast<float*>(cs.A + ph * kChunk * kChunk);
  cs.beta = cs.gam + ph * kChunk;
  k_gdn_chunk_tri<IN16><<<dim3(chunks, d.nk), 128, 0, st>>>(bufs, rows, off, cs);
  // snap_row: a chunk boundary (pos0 + snap_row a multiple of kChunk) in [0, rows); its state goes to slot snap_sel.
  if constexpr (ALL16)
    k_gdn_chunk_scan_all16<<<dim3(d.nv, d.dv / kBV), 32 * kAllWarps, sizeof(AllSmem), st>>>(
        S, s_stride, sel, bufs, P, reinterpret_cast<bf16*>(out), rows, off, chunks, cs, snap_slot, snap_chunks);
  else
    k_gdn_chunk_scan<IN16><<<dim3(d.nv, d.dv / kBV), 32 * kScanWarps, sizeof(ScanSmem), st>>>(
        S, s_stride, sel, bufs, P, out, rows, off, chunks, cs, snap_slot, snap_chunks);
  return true;
}

}  // namespace

int gdn_chunk_align() { return kChunk; }
bool gdn_chunk_device() {
  static const bool yes = [&] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = 10 * major + minor;
    // match llama.cpp's chunked bf16 schedule (GA10X, Ada, consumer Blackwell, DGX Spark);
    // datacenter cards (A100/H100/B200) stay on the float32 recurrence to match llama.cpp precision.
    return cc == 86 || cc == 89 || cc == 120 || cc == 121;
  }();
  return yes;
}
bool gdn_chunk_takes(const GdnDims& d) {
  if (d.ssm) return ssm_takes(d) && (d.dk == 64 || d.dk == 128) && d.dv >= kBV && d.dv % kBV == 0;
  return d.updates <= 1 && d.dk == kDK && d.dv % kTakesDv == 0 && d.nk >= 1 && d.nv % d.nk == 0 &&
         gdn_chunk_device();
}
int gdn_chunk_rows() { return 2 * kChunk; }

bool gdn_chunk_fits(const float* S, size_t s_stride, const GdnBufs& bufs, const float* out, int rows) {
  if (bufs.d.ssm) return chunk_fits(S, s_stride, bufs, out, rows);
  return chunk_fits(S, s_stride, bufs, out, rows) && scan_smem_ok<true>() && scan_smem_ok<false>() &&
         scan_all16_smem_ok();
}

bool gdn_chunk(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out, int rows,
               cudaStream_t st, int snap_sel, int snap_row) {
  return launch_chunk<false>(S, s_stride, sel, bufs, P, pos0, out, rows, st, snap_sel, snap_row);
}

bool gdn_chunk_in16(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out,
                    int rows, cudaStream_t st, int snap_sel, int snap_row) {
  return launch_chunk<true>(S, s_stride, sel, bufs, P, pos0, out, rows, st, snap_sel, snap_row);
}

bool gdn_chunk_all16(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, bf16* out16,
                     int rows, cudaStream_t st, int snap_sel, int snap_row) {
  // v (bf16, gdn_conv_prep_all16's) sits where gdn_chunk reads float32 v: [rows][nv dv] from bufs.o_v(), each row
  // 2 nv dv bytes (a multiple of 128: dv % 64 == 0) and each block's columns 64-byte aligned, as its copies need.
  // out16 aliases a float32 buffer of the same rows (chunk_fits' 8-byte alignment holds for the 4-byte pair stores).
  return launch_chunk<true, true>(S, s_stride, sel, bufs, P, pos0, reinterpret_cast<float*>(out16), rows, st, snap_sel,
                                  snap_row);
}

bool gdp_chunk_fits(const float* S, size_t s_stride, const GdnBufs& bufs, const float* out, int tokens) {
  return !bufs.d.ssm && chunk_fits(S, s_stride, bufs, out, kGdpUpdates * tokens) && gdp_scan_smem_ok<kDeepStages>() &&
         gdp_scan_smem_ok<kWideStages>();
}

bool gdp_chunk(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out, int tokens,
               cudaStream_t st, int snap_sel, int snap_token) {
  if (!gdp_chunk_fits(S, s_stride, bufs, out, tokens)) return false;
  const GdnDims& d = bufs.d;
  // Rows from position kGdpUpdates pos0, whose place in its chunk is that of (kGdpUpdates (pos0 % kChunk)).
  const int rows = kGdpUpdates * tokens, first = kGdpUpdates * (pos0 % kChunk), off = first % kChunk;
  const int chunks = (off + rows + kChunk - 1) / kChunk;
  const int snap_row = kGdpUpdates * snap_token;
  const bool snap = snap_sel >= 0 && snap_token >= 0 && snap_token < tokens && (off + snap_row) % kChunk == 0;
  const int snap_slot = snap ? snap_sel : -1, snap_chunks = snap ? (off + snap_row) / kChunk : -1;
  const size_t ph = size_t(chunks) * d.nv;
  GdpChunkScratch cs;
  cs.packed = gdp_packed_rows(bufs);
  cs.T = reinterpret_cast<bf16*>(bufs.base);
  cs.A = cs.T + ph * kChunk * kChunk;
  cs.gam = reinterpret_cast<float*>(cs.A + ph * kOutRows * kChunk);
  cs.beta = cs.gam + ph * kChunk;
  k_gdp_chunk_tri<<<dim3(chunks, d.nk), 128, 0, st>>>(bufs, rows, off, cs);
  const dim3 grid(d.nv, d.dv / kBV);
  if (int(grid.x * grid.y) <= device_sm_count())
    k_gdp_chunk_scan<kDeepStages><<<grid, 32 * kAllWarps, kDeepStages * sizeof(GdpStage), st>>>(
        S, s_stride, sel, bufs, P, out, rows, off, chunks, cs, snap_slot, snap_chunks);
  else
    k_gdp_chunk_scan<kWideStages><<<grid, 32 * kAllWarps, kWideStages * sizeof(GdpStage), st>>>(
        S, s_stride, sel, bufs, P, out, rows, off, chunks, cs, snap_slot, snap_chunks);
  return true;
}

}  // namespace flyx::cuda
