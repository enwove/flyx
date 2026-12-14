// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MXFP4 experts with bf16 inputs (FLYX_ACT_BF16, gpt-oss's experts as vLLM runs them) on the bf16 tensor cores
// (mma.sync m16n8k16): the inputs rounded once to bf16 (k_moe_stage_mxfp4_bf16), the experts' e2m1 codes times their
// blocks' scales (exact in bf16), float32 sums.
//
// Rounds (1..16 rows, and wide rounds' 17..64: k_moe_mxfp4_bf16_mma), A the rows and B the weights: tasks of 16 or 32
// rows of one expert (moe_mxfp4_bm: 32 where the experts average more than 14 rows), column sets of 8 columns of 4
// warps; spans of 16 units of K (a unit a GGML block of 32 values), the rows, the weights and their scales staged in
// shared memory a span ahead (cp.async), warp wi of a set its units 4 wi .. 4 wi + 3 of each span: one float32 sum a
// lane, MMA after MMA in K's order, then the four warps' sums in a fixed tree.  Every row gets the same MMAs in the
// same order whatever other rows its task holds and whichever task size: the same bits at every row count.  Prefill
// passes (more than FLYX_MAX_ROWS rows) take the swap-AB kernels below (k_moe_mxfp4_bf16_pass), bits of their own.
//
// A unit's 16 bytes: byte b's low nibble value b, its high nibble value b + 16.  Lane t4 takes bytes 4 t4 .. 4 t4 + 3
// of its column's block, eight codes whose bf16 pairs (mxfp4x8_to_bf16) are values (4 t4 + i, 4 t4 + 16 + i),
// i = 0..3: B's pairs of K for two MMAs as they come.  The staged inputs hold each block's values in
// the same pairs (position 2 c and 2 c + 1: values c and c + 16), so a lane's 16 bytes of a row are A's pairs for those
// MMAs: a dot product of the same pairs.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/moe_act.cuh"

namespace flyx::cuda {
namespace {

constexpr int kSetWarps = 4;

// Rows of float32 values as bf16 (nearest), each block of 32 values interleaved: positions 2 c, 2 c + 1 values c,
// c + 16.  A block a row and 256 threads; a thread a pair.
__global__ void __launch_bounds__(256) k_moe_stage_mxfp4_bf16(const float* x, int ldx, int K,
                                                          bf16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int r = int(blockIdx.x);
  const float* src = x + size_t(r) * ldx;
  uint32_t* dst = reinterpret_cast<uint32_t*>(out + size_t(r) * K);
  for (int i = threadIdx.x; i < (K >> 1); i += blockDim.x) {
    const int b = i >> 4, c = i & 15;
    const __nv_bfloat162 v = __floats2bfloat162_rn(src[32 * b + c], src[32 * b + c + 16]);
    dst[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
}

// Eight e2m1 codes of a word (nibble i: value i) as bf16 pairs of twice their values (GGML's MXFP4 values: 2 e2m1),
// pair p values 2 p (low half), 2 p + 1: fp4x8_to_bf16 with tables of 0, 1, 2, 3, 4, 6, 8, 12.
__device__ __forceinline__ void mxfp4x8_to_bf16(uint32_t w, uint32_t out[4]) {
  constexpr uint32_t kHi0 = 0x40403F00u, kHi1 = 0x41414040u, kLo0 = 0x40008000u, kLo1 = 0x4000C080u;
  const uint32_t m = w & 0x77777777u;  // 3-bit selectors (bit 3 of a prmt selector would sign-extend)
  const uint32_t hb0 = __byte_perm(kHi0, kHi1, m & 0xFFFFu), lb0 = __byte_perm(kLo0, kLo1, m & 0xFFFFu);
  const uint32_t hb1 = __byte_perm(kHi0, kHi1, m >> 16), lb1 = __byte_perm(kLo0, kLo1, m >> 16);
  const uint32_t E = (w << 4) & 0x80808080u;  // byte b bit 7: sign of value 2b
  const uint32_t O = w & 0x80808080u;         // byte b bit 7: sign of value 2b + 1
  out[0] = __byte_perm(lb0, hb0, 0x5140) | (__byte_perm(E, O, 0x4000) & 0x80008000u);
  out[1] = __byte_perm(lb0, hb0, 0x7362) | (__byte_perm(E, O, 0x5010) & 0x80008000u);
  out[2] = __byte_perm(lb1, hb1, 0x5140) | (__byte_perm(E, O, 0x6020) & 0x80008000u);
  out[3] = __byte_perm(lb1, hb1, 0x7362) | (__byte_perm(E, O, 0x7030) & 0x80008000u);
}

// Spans of 16 units, the rows, the weights and their scales staged in shared memory a span ahead (cp.async): warp wi
// of a set takes units 4 wi .. 4 wi + 3 of each span.  BM rows a task (16, or 32: two tiles of 16 decoding each unit
// of weights once), SETS column sets of 8 columns a block (the bits do not depend on either: a column's MMAs and tree
// are the same).
constexpr int kSpan = 16;
constexpr int kRow = kSpan * 32 + 32;   // bf16 a row: rows 16 banks apart
constexpr int kWcol = kSpan * 16 + 16;  // bytes a column: 68 words, 4 banks apart (a warp's 8 columns x 4 lanes)
constexpr int kScol = kSpan + 4;        // scales a column (u16): 10 words
template <int BM, int SETS>
struct Smem {
  struct Stage {
    alignas(16) bf16 rows[BM][kRow];
    alignas(16) uint8_t w[8 * SETS][kWcol];
    alignas(16) uint16_t s[8 * SETS][kScol];
  };
  union {
    Stage st[2];
    float tree[SETS][kSetWarps][32][BM / 4];  // after a pass's spans
  };
  int pids[BM];
  int rids[BM];
};

template <bool FUSE_ACT, bool IS_DOWN, int BM, int SETS>
__global__ void __launch_bounds__(32 * kSetWarps * SETS)
    k_moe_mxfp4_bf16_mma(const bf16* xa, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                     const float* __restrict__ RS, int N_exp, int I_or_H, int K, const MoeTask* tasks,
                     const int* n_tasks, const int* pairs, int top_k, MoeAct mact,
                     float* __restrict__ out, int ld_out, ExpertGroupTable gt) {
  constexpr int T = BM / 16, NT = 32 * kSetWarps * SETS, NC = 8 * SETS;
  pdl_trigger();
  pdl_wait();  // the staged rows and the tasks: the kernels before
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  int e = tk.expert;
  const int e_global = e, nb = tk.nb;
  if (gt.group_base) {
    const int g = e / gt.group_experts;
    const uint8_t* gb = gt.group_base[g];
    W = gb + gt.data_off;
    D = reinterpret_cast<const uint16_t*>(gb + gt.scales_off);
    RS = gt.has_rs ? reinterpret_cast<const float*>(gb + gt.rs_off) : nullptr;
    e -= g * gt.group_experts;
  }
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem<BM, SETS>*>(smem_raw);
  const int tid = threadIdx.x;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    sm.pids[tid] = pid;
    sm.rids[tid] = IS_DOWN ? pid : (pid / top_k);
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5, wi = warp % kSetWarps, ct = warp / kSetWarps;
  const int g = lane >> 2, t4 = lane & 3;
  const int units = K >> 5, spans = (units + kSpan - 1) / kSpan;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int c0 = int(blockIdx.x) * NC;
  const float rs = RS ? RS[e] : 1.f;
  const bool two = T == 2 && nb > 16;    // the second tile holds rows
  const int rows_st = two ? 32 : 16;     // the rows staged

  // span j of the rows and of the block's columns starting at row0 of the expert (a short last span: its units alone,
  // the rest never read)
  auto stage = [&](int row0, int j) {
    auto& S = sm.st[j & 1];
    const int n_s = min(kSpan, units - kSpan * j);
    for (int i = tid; i < rows_st * 4 * kSpan; i += NT) {  // 16 bytes a thread
      const int r = i / (4 * kSpan), c = i % (4 * kSpan);
      const bool ok = r < nb && c < 4 * n_s;
      const size_t src = ok ? (size_t(sm.rids[r]) * K + size_t(j) * (kSpan * 32) + 8 * c) : 0;
      cp_async16(&S.rows[opaque(r)][8 * c], xa + src, ok);
    }
    for (int i = tid; i < NC * kSpan; i += NT) {  // a unit's 16 bytes a thread
      const int c = i / kSpan, u = i % kSpan;
      const size_t r = size_t(e) * N_exp + min(row0 + c0 + c, N_exp - 1);
      const bool ok = u < n_s;
      cp_async16(&S.w[c][16 * u], W + (r * size_t(units) + size_t(kSpan) * j + (ok ? u : 0)) * 16, ok);
    }
    if ((units & 1) == 0) {  // their scales two at a time (4 bytes, aligned where a row's units are even)
      for (int i = tid; i < NC * (kSpan / 2); i += NT) {
        const int c = i / (kSpan / 2), u = 2 * (i % (kSpan / 2));
        const size_t r = size_t(e) * N_exp + min(row0 + c0 + c, N_exp - 1);
        const bool ok = u < n_s;
        cp_async4(&S.s[c][u], D + r * size_t(units) + size_t(kSpan) * j + (ok ? u : 0), ok);
      }
    } else {
      for (int i = tid; i < NC * n_s; i += NT) {
        const int c = i / n_s, u = i - c * n_s;
        const size_t r = size_t(e) * N_exp + min(row0 + c0 + c, N_exp - 1);
        S.s[c][u] = D[r * size_t(units) + size_t(kSpan) * j + u];
      }
    }
    cp_async_commit();
  };
  float acc[T][4];
  auto mul = [&](int j) {
    const auto& S = sm.st[j & 1];
    const int cl = ct * 8 + g, n_w = min(4, units - kSpan * j - 4 * wi);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int ul = 4 * wi + s;
      if (s >= n_w) break;
      const uint32_t q = *reinterpret_cast<const uint32_t*>(&S.w[cl][16 * ul + 4 * t4]);
      // the stored scale 0.5 2^(e - 127) on both halves: times GGML's values, 2 e2m1
      const uint32_t sb = __byte_perm(uint32_t(S.s[cl][ul]), 0u, 0x1010);
      const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&sb);
      uint32_t bw[4];
      mxfp4x8_to_bf16(q, bw);
#pragma unroll
      for (int i = 0; i < 4; ++i) bw[i] = bf16x2_mul(bw[i], s2);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t == 1 && !two) break;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&S.rows[16 * t + g][32 * ul + 8 * t4]);
        const uint4 x8 = *reinterpret_cast<const uint4*>(&S.rows[16 * t + g + 8][32 * ul + 8 * t4]);
        const uint32_t a0[4] = {x0.x, x8.x, x0.y, x8.y}, b0[2] = {bw[0], bw[1]};
        mma_bf16(acc[t], a0, b0);
        const uint32_t a1[4] = {x0.z, x8.z, x0.w, x8.w}, b1[2] = {bw[2], bw[3]};
        mma_bf16(acc[t], a1, b1);
      }
    }
  };
  auto pass = [&](int row0) {
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    stage(row0, 0);
    for (int j = 0; j < spans; ++j) {
      cp_async_wait<0>();
      __syncthreads();
      if (j + 1 < spans) stage(row0, j + 1);
      mul(j);
    }
    __syncthreads();  // the stages free: the tree overlays them
  };
  auto to_tree = [&] {
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) sm.tree[ct][wi][lane][4 * t + e4] = acc[t][e4];
  };
  auto from_tree = [&](int k) {
    return ((sm.tree[ct][0][lane][k] + sm.tree[ct][1][lane][k]) + (sm.tree[ct][2][lane][k] + sm.tree[ct][3][lane][k])) *
           rs;
  };
  const int n0 = c0 + ct * 8;
  pass(0);
  to_tree();
  __syncthreads();
  float vg[4 * T];
  if (wi == 0)
#pragma unroll
    for (int k = 0; k < 4 * T; ++k) vg[k] = from_tree(k);
  if constexpr (FUSE_ACT) {
    __syncthreads();
    pass(I_or_H);
    to_tree();
    __syncthreads();
  }
  if (wi == 0) {
#pragma unroll
    for (int k = 0; k < 4 * T; ++k) {
      const int r = 16 * (k >> 2) + g + 8 * ((k & 3) >> 1), col = n0 + 2 * t4 + (k & 1);
      if (r >= nb || col >= N_work) continue;
      float v = vg[k];
      if constexpr (FUSE_ACT) v = moe_act_val(mact, v, from_tree(k), e_global, col, I_or_H);
      out[size_t(sm.pids[r]) * ld_out + col] = v;
    }
  }
}

// 16 rows a task: 8 column sets (1024 threads); 32: 6 (768 threads, the stages' larger rows in shared memory).
// gpt-oss-20b's experts on an RTX PRO 6000, us an expert GEMM (gate|up and down averaged), 16-row tasks / 32-row:
// 91 rows 172 / 181, 131 rows 199 / 188, 512 rows 526 / 435.
template <bool FUSE_ACT, bool IS_DOWN, int BM>
void launch(const bf16* xa, const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles,
            int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, const ExpertGroupTable* gt) {
  constexpr int SETS = BM == 32 ? 6 : 8;
  auto* kernel = k_moe_mxfp4_bf16_mma<FUSE_ACT, IS_DOWN, BM, SETS>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(Smem<BM, SETS>));
  if (!ready) throw std::runtime_error("moe_mxfp4_bf16_mma: the device refused its shared memory");
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  launch_dependent_smem(kernel, dim3(ceil_div(N_work, 8 * SETS), max_tiles), dim3(32 * kSetWarps * SETS),
                        sizeof(Smem<BM, SETS>), L, xa, W.blk.data, W.blk.scales, W.rs, W.N, I_or_H, K, sc.tasks,
                        sc.n_tasks, sc.pairs, top_k, mact, out, ld_out, gt_val);
}

// ---- Prefill passes (more than FLYX_MAX_ROWS rows): swap-AB tiles ----------------------------------------------
// A the experts' weight rows (their codes times the stored scale, exact in bf16), B the task's rows (bf16, staged in
// the blocks' pairs (c, c + 16)), C[weight row][row]: one float32 sum an output, MMA after MMA in K's order, so every
// tile shape gives the same bits (numerics.md K) and the shape follows the rows each expert has
// (moe_mxfp4_bf16_pass_plan).  Rounds take the K-split kernels above.  A block: 16 MT WM weight rows (fused gate|up:
// an m16 tile 8 columns' gate rows then their up rows) x 8 NT rows of one expert, WM warps of MT m16 x NT n8 tiles
// (every warp all the task's rows; the n8 tiles past them skipped in chunks of NT / 4, a block-uniform choice of the
// main loop), MINB blocks an SM; stages of SU units staged NS - 1 ahead (cp.async), a stage's units unrolled with no
// per-MMA branch.  The rows unpadded in shared memory, a row's 16-byte chunks XOR-swizzled by its parity; a weight
// row's two units (SU = 2) swizzled by bit 2 of its index (a warp's rows g and g + 4 apart in banks).
template <int BM, int BN, int NS, int SU>
struct PassSmem {
  static constexpr int kXrow = SU * 64;                      // bytes a row a stage
  static constexpr int kWrow = SU == 2 ? 32 : SU * 16 + 16;  // bytes a weight row a stage
  static constexpr int kSrow = SU + 2;                       // a weight row's scales a stage (u16): 4-byte pairs
  struct Stage {
    alignas(16) uint8_t x[BN * kXrow];
    alignas(16) uint8_t w[BM * kWrow];
    alignas(16) uint16_t s[BM * kSrow];
  };
  Stage st[NS];
  int pids[BN];
};

template <bool FUSE_ACT, bool IS_DOWN, int MT, int NT, int WM, int NS, int SU, int MINB>
__global__ void __launch_bounds__(32 * WM, MINB)
    k_moe_mxfp4_bf16_pass(const bf16* xa, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                          const float* __restrict__ RS, int N_exp, int I_or_H, int K, const MoeTask* tasks,
                          const int* n_tasks, const int* pairs, int top_k, MoeAct mact, float* __restrict__ out,
                          int ld_out, bf16* __restrict__ out16, ExpertGroupTable gt) {
  constexpr int BM = 16 * MT * WM, BN = 8 * NT, NTH = 32 * WM, COLS = FUSE_ACT ? BM / 2 : BM;
  using S_t = PassSmem<BM, BN, NS, SU>;
  constexpr int XR = S_t::kXrow, WR = S_t::kWrow, SR = S_t::kSrow;
  static_assert(SU % 2 == 0 && NT % 4 == 0, "stages of pairs of units (scales 4 bytes at a time), chunks of NT / 4");
  pdl_trigger();
  pdl_wait();  // the staged rows and the tasks: the kernels before
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  int e = tk.expert;
  const int e_global = e, nb = tk.nb;
  if (gt.group_base) {
    const int g = e / gt.group_experts;
    const uint8_t* gb = gt.group_base[g];
    W = gb + gt.data_off;
    D = reinterpret_cast<const uint16_t*>(gb + gt.scales_off);
    RS = gt.has_rs ? reinterpret_cast<const float*>(gb + gt.rs_off) : nullptr;
    e -= g * gt.group_experts;
  }
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, wm = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int units = K >> 5, stages = (units + SU - 1) / SU;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int c0 = int(blockIdx.x) * COLS;
  for (int i = tid; i < nb; i += NTH) sm.pids[i] = pairs[tk.p0 + i];
  __syncthreads();
  auto wrow = [&](int s) {
    if constexpr (FUSE_ACT) {
      const int col = min(c0 + 8 * (s >> 4) + (s & 7), N_work - 1);
      return (s & 8) ? I_or_H + col : col;
    } else {
      return min(c0 + s, N_exp - 1);
    }
  };
  // a thread's copies, the same every stage: chunk xc (16 bytes) of rows xr + q XRP (past nb: zeros); chunks
  // (weight row, unit) tid + q NTH; scale pairs tid + q NTH (4 bytes, where a row's units are even, else one by one)
  constexpr int XC = 4 * SU, XRP = NTH / XC, XQ = BN / XRP;
  static_assert(NTH % XC == 0 && BN % XRP == 0 && XRP % 2 == 0, "row copies");
  const int xc = tid % XC, xr = tid / XC;
  uint32_t xsrc[XQ];  // elements; ~0u: a row past nb
#pragma unroll
  for (int q = 0; q < XQ; ++q) {
    const int r = xr + q * XRP;
    const int pid = r < nb ? sm.pids[r] : 0;
    xsrc[q] = r < nb ? uint32_t(IS_DOWN ? pid : pid / top_k) * uint32_t(K) + 8u * uint32_t(xc) : ~0u;
  }
  const int xro = opaque(xr);  // xdst shares no intermediate with &sm.pids[xr + q XRP] (device.cuh: opaque)
  const uint32_t xdst = uint32_t(xro * XR + 16 * (xc ^ (4 * (xro & 1))));
  constexpr int WC = BM * SU, WQ = (WC + NTH - 1) / NTH;
  uint32_t wsrc[WQ], wdst[WQ];
  int wu[WQ];
#pragma unroll
  for (int q = 0; q < WQ; ++q) {
    const int i = min(tid + q * NTH, WC - 1), s = i / SU;
    wu[q] = i % SU;
    wsrc[q] = (uint32_t(e) * uint32_t(N_exp) + uint32_t(wrow(s))) * uint32_t(units) + uint32_t(wu[q]);
    wdst[q] = uint32_t(s * WR + 16 * (SU == 2 ? (wu[q] ^ ((s >> 2) & 1)) : wu[q]));
  }
  const bool s4 = (units & 1) == 0;
  constexpr int SC = BM * SU / 2, SQ = (SC + NTH - 1) / NTH;
  uint32_t ssrc[SQ], sdst[SQ];
  int su[SQ];
#pragma unroll
  for (int q = 0; q < SQ; ++q) {
    const int i = min(tid + q * NTH, SC - 1), s = i / (SU / 2);
    su[q] = 2 * (i % (SU / 2));
    ssrc[q] = (uint32_t(e) * uint32_t(N_exp) + uint32_t(wrow(s))) * uint32_t(units) + uint32_t(su[q]);
    sdst[q] = uint32_t(s * SR + su[q]);
  }
  auto stage = [&](int j) {
    if (j >= stages) {
      cp_async_commit();
      return;
    }
    auto& S = sm.st[j % NS];
    const int u0 = j * SU, n_s = min(SU, units - u0);
#pragma unroll
    for (int q = 0; q < XQ; ++q) {
      const bool ok = xsrc[q] != ~0u && (xc >> 2) < n_s;
      cp_async16(S.x + xdst + q * XRP * XR, xa + (ok ? xsrc[q] + uint32_t(u0) * 32u : 0u), ok);
    }
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
      if (WC % NTH == 0 || tid + q * NTH < WC) {
        const bool ok = wu[q] < n_s;
        cp_async16(S.w + wdst[q], W + size_t(ok ? wsrc[q] + uint32_t(u0) : wsrc[q] - uint32_t(wu[q])) * 16, ok);
      }
    }
    if (s4) {
#pragma unroll
      for (int q = 0; q < SQ; ++q) {
        if (SC % NTH == 0 || tid + q * NTH < SC) {
          const bool ok = su[q] < n_s;
          cp_async4(S.s + sdst[q], D + (ok ? ssrc[q] + uint32_t(u0) : ssrc[q] - uint32_t(su[q])), ok);
        }
      }
    } else {
      for (int i = tid; i < BM * n_s; i += NTH) {
        const int s = i / n_s, u = i - s * n_s;
        S.s[s * SR + u] = D[(size_t(e) * N_exp + wrow(s)) * size_t(units) + u0 + u];
      }
    }
    cp_async_commit();
  };
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  const bool active = (FUSE_ACT ? c0 + 8 * MT * wm : c0 + 16 * MT * wm) < N_work;
  // a lane's offsets in a stage: rows g (+ 8 nt), weight rows 16 (MT wm + mt) + g and + 8
  const int xl = g * XR, wl = (16 * MT * wm + g) * WR + 4 * t4, sl = (16 * MT * wm + g) * SR;
  const int xsw = 4 * (g & 1), wsw = SU == 2 ? (g >> 2) & 1 : 0;
  // stage j's units; NA n8 tiles (the rows' chunks)
  auto mul = [&](int j, auto na) {
    constexpr int NA = decltype(na)::value;
    const auto& S = sm.st[j % NS];
    const int n_s = min(SU, units - j * SU);
#pragma unroll
    for (int u = 0; u < SU; ++u) {
      if (u >= n_s) break;
      // weight rows 16 t + g and + 8: bytes 4 t4 .. 4 t4 + 3 of the block, pairs (4 t4 + i, 4 t4 + 16 + i) times the
      // scale; rows 8 t + g: their 16 bytes at 8 t4, the same pairs
      uint32_t a[MT][2][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int wo = wl + 16 * mt * WR + 16 * (SU == 2 ? u ^ wsw : u);
        const uint32_t qa = *reinterpret_cast<const uint32_t*>(S.w + wo);
        const uint32_t qb = *reinterpret_cast<const uint32_t*>(S.w + wo + 8 * WR);
        const uint32_t sel = (u & 1) ? 0x3232u : 0x1010u;  // the stored scale 0.5 2^(e - 127) on both halves
        const uint16_t* sp = S.s + sl + 16 * mt * SR + (u & ~1);
        const uint32_t sa = __byte_perm(*reinterpret_cast<const uint32_t*>(sp), 0u, sel);
        const uint32_t sb = __byte_perm(*reinterpret_cast<const uint32_t*>(sp + 8 * SR), 0u, sel);
        uint32_t pa[4], pb[4];
        mxfp4x8_to_bf16(qa, pa);
        mxfp4x8_to_bf16(qb, pb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          pa[i] = bf16x2_mul(pa[i], *reinterpret_cast<const __nv_bfloat162*>(&sa));
          pb[i] = bf16x2_mul(pb[i], *reinterpret_cast<const __nv_bfloat162*>(&sb));
        }
        // the unit's two MMAs: pairs 0, 1 then 2, 3 (A: rows g, g + 8 at k-slots 2 t4 and 2 t4 + 8)
        a[mt][0][0] = pa[0], a[mt][0][1] = pb[0], a[mt][0][2] = pa[1], a[mt][0][3] = pb[1];
        a[mt][1][0] = pa[2], a[mt][1][1] = pb[2], a[mt][1][2] = pa[3], a[mt][1][3] = pb[3];
      }
      // groups of up to 4 n8 tiles: the unit's first MMA of each, then its second, GRP MT - 1 MMAs between the two of
      // an accumulator (none where GRP MT is 1: the 32-row tasks' instance of one n8 tile); the same order an output
      constexpr int GRP = NA <= 4 ? NA : NA % 4 == 0 ? 4 : 3;
      const int xo = xl + 16 * ((4 * u + t4) ^ xsw);
#pragma unroll
      for (int n0 = 0; n0 < NA; n0 += GRP) {
        uint4 x[GRP];
#pragma unroll
        for (int i = 0; i < GRP; ++i) x[i] = *reinterpret_cast<const uint4*>(S.x + xo + (n0 + i) * 8 * XR);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < GRP; ++i)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const uint32_t b[2] = {h ? x[i].z : x[i].x, h ? x[i].w : x[i].y};
              mma_bf16(acc[mt][n0 + i], a[mt][h], b);
            }
      }
    }
  };
  auto run = [&](auto na) {
#pragma unroll
    for (int p = 0; p < NS - 1; ++p) stage(p);
    for (int j = 0; j < stages; ++j) {
      cp_async_wait<NS - 2>();
      __syncthreads();
      stage(j + NS - 1);
      if (active) mul(j, na);
    }
  };
  constexpr int CH = NT / 4;  // n8 tiles a chunk
  const int chunks = (nb + 8 * CH - 1) / (8 * CH);
  if (chunks >= 4) run(std::integral_constant<int, NT>{});
  else if (chunks == 3) run(std::integral_constant<int, 3 * CH>{});
  else if (chunks == 2) run(std::integral_constant<int, 2 * CH>{});
  else run(std::integral_constant<int, CH>{});
  const float rs = RS ? RS[e] : 1.f;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int tr = 8 * nt + 2 * t4 + (k & 1);
        if (tr >= nb) continue;
        if constexpr (FUSE_ACT) {
          if (k >= 2) continue;  // the up row's sum: k + 2
          const int col = c0 + 8 * (MT * wm + mt) + g;
          if (col >= N_work) continue;
          const float v = moe_act_val(mact, acc[mt][nt][k] * rs, acc[mt][nt][k + 2] * rs, e_global, col, I_or_H);
          // out16: the down GEMM's input as moe_mxfp4_bf16_stage would leave it (bf16, a block's values c, c + 16 at
          // 2 c, 2 c + 1)
          if (out16)
            out16[size_t(sm.pids[tr]) * ld_out + (col & ~31) + 2 * (col & 15) + ((col >> 4) & 1)] =
                __float2bfloat16_rn(v);
          else out[size_t(sm.pids[tr]) * ld_out + col] = v;
        } else {
          const int col = c0 + 16 * (MT * wm + mt) + g + 8 * (k >> 1);
          if (col >= N_work) continue;
          out[size_t(sm.pids[tr]) * ld_out + col] = acc[mt][nt][k] * rs;
        }
      }
}

// The three shapes, by the rows an expert has (RTX PRO 6000, gpt-oss-20b's experts, gate|up and down): 32 rows a task,
// 128 weight rows (8 warps, a warp 16 x 32), stages of 8 units (at 48 rows an expert 488 us against 520 with 4 warps of
// 32 x 32 and stages of 4); 64, 128 (4 warps, 32 x 64), stages of 2, 3 blocks an SM; 128, 128 (4 warps, 32 x 128),
// stages of 2, 2 blocks an SM (at 1,024 rows an expert 4,799 us against 5,209 with 4 warps of 32 x 64 in 3 blocks an
// SM, 5,699 with 4 warps of 64 x 64, 5,845 with 8 warps of 32 x 128 in one persistent block an SM).
//
// No other shape is faster at every length on an L40S, an L4 and an RTX PRO 6000 Server (Modal, driver 620.70.06,
// gpt-oss-20b's prefill, flyx bench --activations bf16 -n 1 --no-spec at 25 lengths of 256 to 4,096 tokens, 3 runs
// each, one kernel's shape changed at a time; over the lengths in all the best other shape 1.2%, 0.7% and 0.7% faster
// on the RTX PRO 6000, the L40S and the L4, each within the runs' spread): the 32-row gate|up in stages of 4 units is
// 2.8-9.3% faster on the RTX PRO 6000 at 576 to 896 tokens but 7.6% slower at 256, 0.8-9.2% slower on the L40S at 256
// to 704 and 1.4-3.3% on the L4 at 256 to 576; the 128-row down on 8 warps of 32 x 128, one block an SM, 1.1-2.2%
// faster on the L4 at 1,536 to 2,560 tokens, within 1.7% on the L40S, 1.8-4.3% slower on the RTX PRO 6000 from 1,536.
template <bool FUSE_ACT, bool IS_DOWN, int MT, int NT, int WM, int NS, int SU, int MINB>
void launch_pass_cfg(const bf16* xa, const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc,
                     int max_tiles, int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, bf16* out16,
                     const ExpertGroupTable* gt) {
  constexpr int BM = 16 * MT * WM, COLS = FUSE_ACT ? BM / 2 : BM;
  using S_t = PassSmem<BM, 8 * NT, NS, SU>;
  auto* kernel = k_moe_mxfp4_bf16_pass<FUSE_ACT, IS_DOWN, MT, NT, WM, NS, SU, MINB>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("moe_mxfp4_bf16_pass: the device refused its shared memory");
  // the copies' offsets in 32 bits: the experts' units, the staged rows' values (and a row past nb, ~0u), which a
  // load holds the model to (kernel_limits)
  if (!moe_mxfp4_pass_offsets_fit(gt ? gt->group_experts : W.n_experts, W.N, K, sc.chunk_rows, sc.max_top_k))
    throw std::logic_error("moe_mxfp4_bf16_pass: offsets past 32 bits, which a load refuses (kernel_limits)");
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  launch_dependent_smem(kernel, dim3(ceil_div(N_work, COLS), max_tiles), dim3(32 * WM), sizeof(S_t), L, xa,
                        W.blk.data, W.blk.scales, W.rs, W.N, I_or_H, K, sc.tasks, sc.n_tasks, sc.pairs, top_k, mact,
                        out, ld_out, out16, gt_val);
}

template <bool FUSE_ACT, bool IS_DOWN, int TOK>
void launch_pass(const bf16* xa, const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc,
                 int max_tiles, int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, bf16* out16,
                 const ExpertGroupTable* gt) {
  if constexpr (TOK == 32)
    launch_pass_cfg<FUSE_ACT, IS_DOWN, 1, 4, 8, 2, 8, 1>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                        ld_out, L, out16, gt);
  else if constexpr (TOK == 64)
    launch_pass_cfg<FUSE_ACT, IS_DOWN, 2, 8, 4, 2, 2, 3>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                        ld_out, L, out16, gt);
  else
    launch_pass_cfg<FUSE_ACT, IS_DOWN, 2, 16, 4, 2, 2, 2>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                         ld_out, L, out16, gt);
}

}  // namespace

void moe_mxfp4_bf16_stage(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L) {
  if (K % 32) throw std::runtime_error("moe_mxfp4_bf16_stage: K a multiple of 32 (whole MXFP4 blocks)");
  launch_dependent(k_moe_stage_mxfp4_bf16, dim3(rows), dim3(256), L, x, ldx, K, out);
}

// A round's K-split tasks: 32 rows where the experts average more than 14 rows, else 16 (gpt-oss-20b's rounds reach 8
// rows an expert: 64 rows, 4 of 32 experts).  us of the K-split kernels alone at a round's rows, 16-row / 32-row tasks
// (3 runs, driver 620.70.06): an RTX 5090, bf16 inputs (gpt-oss-20b's experts, uniform routing), 8 rows an expert 320 /
// 414, 14 349 / 433, 16 417 / 448, 20 539 / 474, MXFP8 inputs 8 rows 304 / 306, 12 314 / 312, 16 365 / 325; an RTX PRO
// 6000 Server bf16 8 rows 342 / 367, 14 365 / 390, 16 414 / 390, MXFP8 12 rows 357 / 342.  A round of gpt-oss-20b's
// experts (us an expert GEMM, gate|up and down averaged), the two timed call by call: the RTX PRO 6000 at 112 rows (14
// an expert) 175.6 / 184.5, 128 195.0 / 190.0; an L4 at 16 rows 946 / 1,047, 112 1,435 / 1,474, 128 1,742 / 1,491 (1 to
// 8 rows within 1.4%); an L40S faster with 32-row tasks at every size (1 row 39.1 / 34.7, 112 385.8 / 372.9, 512 1,134
// / 847).  gpt-oss-20b's bf16 decode with 32-row tasks throughout (flyx bench --activations bf16 on GSM8K's 30 prompts,
// -n 128 --no-spec, 4 runs alternating): 5.4% faster on the L40S (203.1 tok/s against 192.6), 0.9% on the L4 (71.8
// against 71.2), 13.2% slower on the RTX PRO 6000 (317.2 against 365.4).
int moe_mxfp4_bm(int pairs, int n_experts) { return pairs > 14 * n_experts ? 32 : 16; }

// A pass (moe_gate_up and moe_down): the gate|up kernel writes the activations in bf16, staged for the down kernel
bool moe_mxfp4_bf16_act_staged(const ExpertMat& W, int rows, const Launch& L) {
  return W.packed() && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.bf16 && rows > FLYX_MAX_ROWS && !L.round_rows;
}

// A bf16 pass's tasks by the GPU's tuning table (its mxfp4_bf16_pass rules, gemm_tuning_bf16_pass_tasks;
// candidates.toml and the GPUs' tables carry the measurements): one class of 32, 64 or 128 rows a task by the rows an
// expert averages, or two classes by the rows each expert has, up to 112 in tasks of 32 rows (8 warps of 16 weight
// rows, stages of 8 units: the most weights in flight where an expert's rows are few), more in tasks of 128, a launch
// each.  The 8-bit and MXFP8 passes keep one size: their two classes made no pass faster.  Either kernel gives every
// shape the same bits.

namespace {
MoeTaskPlan bf16_two_classes(int M, int E) {  // experts of up to 112 rows in tasks of 32, the others in tasks of 128
  const int k_max = std::min(E, M);
  MoeTaskPlan p;
  p.n = 2;
  p.hi[0] = 112, p.tok[0] = 32, p.cap[0] = std::min(4 * k_max, M / 32 + k_max);  // at most 4 tasks an expert
  p.hi[1] = INT_MAX, p.tok[1] = 128, p.cap[1] = M / 128 + std::min(E, M / 113);
  p.off[1] = p.cap[0];
  return p;
}
}  // namespace

MoeTaskPlan moe_mxfp4_bf16_pass_plan(int tuning, int pairs, int n_experts, int rows) {
  const int M = pairs, E = n_experts, k_max = std::min(E, M);
  const int tok = gemm_tuning_bf16_pass_tasks(tuning, M, E, rows);
  if (tok == 0) return bf16_two_classes(M, E);
  return moe_task_plan(tok, k_max + (M - k_max) / tok);
}
// One class's tasks number at most the pairs (k_max + (M - k_max) / tok); the two classes' caps grow with the pairs,
// so a pass of fewer pairs or rows needs no more than those at `pairs`.
int moe_task_room(int tuning, int pairs, int n_experts, int rows) {
  if (!gemm_tuning_bf16_pass_classes(tuning, rows)) return pairs;
  const MoeTaskPlan p = bf16_two_classes(pairs, n_experts);
  return std::max(pairs, p.off[1] + p.cap[1]);
}
// MXFP8 passes: tasks of 16 rows where the experts average 16 rows or fewer, of 64 up to 72, of 128 past.  us of the
// gate|up pass writing the down GEMM's inputs and the down pass (cuda_bench moe_pass mxfp8 32 N, gpt-oss-20b's experts,
// uniform routing, 4 runs), 16 / 64 / 128-row tasks, driver 620.70.06 but where named: an RTX PRO 6000 Server (188 SMs,
// 128 MB of L2) at 16 rows an expert 323 / 351 / 464, 24 344 / 357 / 466, 72 748 / 512 / 490, 80 824 / 536 / 497; two
// RTX 5090s (170 SMs, 96 MB of L2; drivers 620.70.06 and 595.112.07) at 16 rows 296 / 323 / 426 and 295 / 321 / 424, 72
// 772 / 505 / 461 and 760 / 506 / 466.  The routers' choices on real prompts move both crossovers: prefill ms (flyx
// bench --activations mxfp8 -n 1 --no-spec, the settings alternating) of lp.jsonl's 4K-token prompt cut to 15 to 22
// rows an expert, 16 / 64-row tasks: on the RTX 5090 of driver 595.112.07 (6 runs a setting) 9.96 / 10.09 at 15 rows,
// within the runs' spread at 16 to 18, 11.22 / 11.03 at 19, 11.44 / 11.03 at 20 (the other, 4 runs: 11.61 / 11.25); on
// the RTX PRO 6000 within the spread from 15 to 22 rows, and gpt-oss-120b's prompts of 17 to 20 rows an expert (544 to
// 640 tokens) 51.9-56.2 ms with 16 against 47.5-49.7 with 64 (16 rows: 48.8 against 45.4).  64 / 128-row tasks at 72
// rows (576 tokens): RTX PRO 6000 18.8 / 18.9, RTX 5090s 18.1 / 17.9 and 17.6 / 17.6.  The sets' prompts (GSM8K's
// prompts end to end cut at 560 tokens, 6 copies: 70 rows; docs/benchmarks.md section 3's six sets' 26 of 160 to 199
// tokens: 20 to 25 rows), ms in all: 560 tokens 113.0 with 64 against 113.1 with 128 on the RTX PRO 6000, 106.1 / 105.7
// and 104.5 / 104.3 on the RTX 5090s; the 26 prompts 324.9 with 64 against 333.8 with 16, 299.1 / 316.7 and 296.7 /
// 312.5.  Either kernel gives every shape the same bits.
int moe_mxfp4_mxfp8_pass_rows(int pairs, int n_experts) {
  return pairs <= 16 * n_experts ? 16 : pairs <= 72 * n_experts ? 64 : 128;
}

void moe_mxfp4_bf16_mma(bool fuse_act, bool is_down, int bm, const bf16* xa, const ExpertMat& W, int N_work, int I_or_H,
                    int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                    const Launch& L, const ExpertGroupTable* gt) {
  if (bm != 16 && bm != 32) throw std::runtime_error("moe_mxfp4_bf16_mma: tasks of 16 or 32 rows");
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_mxfp4_bf16_mma: invalid ExpertGroupTable");
  auto go = [&](auto bmc) {
    constexpr int B = decltype(bmc)::value;
    if (is_down) launch<false, true, B>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, gt);
    else if (fuse_act) launch<true, false, B>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, gt);
    else launch<false, false, B>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, gt);
  };
  if (bm == 32) go(std::integral_constant<int, 32>{});
  else go(std::integral_constant<int, 16>{});
}

void moe_mxfp4_bf16_pass(bool fuse_act, bool is_down, int tok, const bf16* xa, const ExpertMat& W, int N_work,
                         int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out,
                         int ld_out, const Launch& L, bf16* out16, const ExpertGroupTable* gt) {
  if (out16 && (!fuse_act || is_down)) throw std::runtime_error("moe_mxfp4_bf16_pass: bf16 output from gate|up alone");
  if (tok != 32 && tok != 64 && tok != 128)
    throw std::runtime_error("moe_mxfp4_bf16_pass: tasks of 32, 64 or 128 rows");
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_mxfp4_bf16_pass: invalid ExpertGroupTable");
  auto go = [&](auto tc) {
    constexpr int T = decltype(tc)::value;
    if (is_down)
      launch_pass<false, true, T>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, nullptr, gt);
    else if (fuse_act)
      launch_pass<true, false, T>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, out16, gt);
    else launch_pass<false, false, T>(xa, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, nullptr, gt);
  };
  if (tok == 128) go(std::integral_constant<int, 128>{});
  else if (tok == 64) go(std::integral_constant<int, 64>{});
  else go(std::integral_constant<int, 32>{});
}

}  // namespace flyx::cuda
