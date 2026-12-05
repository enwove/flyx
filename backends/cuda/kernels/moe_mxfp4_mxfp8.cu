// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MXFP4 experts with MXFP8 inputs (FLYX_ACT_MXFP8, gpt-oss's experts as SGLang runs them) on the block-scaled tensor
// cores of sm_120a: mma.sync m16n8k32 kind::mxf8f6f4, the inputs' e4m3 values with a ue8m0 scale per 32
// (k_moe_stage_mxfp8 in moe.cu), the experts' e2m1 codes (in the middle 4 bits of a byte each) with their blocks' E8M0
// exponents (BlockMat::e8, a byte a block as the file holds it), float32 sums.  Built for sm_120a only (its own
// library); a stub elsewhere.
//
// Rounds (1..16 rows, and wide rounds): moe_mxfp4_bf16.cu's tiles and pipeline (tasks of 16 or 32 rows of one expert,
// moe_mxfp4_bm; 64 columns a block of 8 column sets of 4 warps; spans of 16 units of K, the rows, their scales, the
// weights and their exponents staged in shared memory a span ahead; warp wi of a set its units 4 wi .. 4 wi + 3 of each
// span), its operand layouts (a lane's 8 bytes of a row at 8 t4 of a unit, the codes of its column at the same values
// of K), the scales in hardware: one float32 sum a lane, MMA after MMA in K's order, then the four warps' sums in a
// fixed tree.  Every row gets the same MMAs in the same order whatever other rows its task holds and whichever task
// size: the same bits at every row count.
//
// Scale operands (PTX ISA, block scaling for mma.sync, scale_vec::1X): thread-id-a 0, the scale of A's row g from lane
// 4 g, of row g + 8 from lane 4 g + 1; thread-id-b 0, the scale of B's column g from lane 4 g; byte-id the byte of the
// 32-bit operand (the rounds' kernel: 0, the low byte; the passes': the unit's of 4 units' exponents).
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/moe_act.cuh"

namespace flyx::cuda {
namespace {

constexpr int kSetWarps = 4, kSpan = 16;
constexpr int kRow = kSpan * 32 + 32;   // e4m3 bytes a row: rows 8 banks apart
constexpr int kXs = kSpan + 8;          // a row's scales of a span: from the 4-byte word holding its first one
constexpr int kWcol = kSpan * 16 + 16;  // bytes a column: 68 words, 4 banks apart (a warp's 8 columns x 4 lanes)

template <int BM, int SETS>
struct Smem {
  struct Stage {
    alignas(16) uint8_t rows[BM][kRow];
    alignas(16) uint8_t xs[BM][kXs];
    alignas(16) uint8_t w[8 * SETS][kWcol];
    alignas(16) uint8_t e8[8 * SETS][kSpan];  // a column's exponents of the span: a warp's 8 columns 4 banks apart
  };
  union {
    Stage st[2];
    float tree[SETS][kSetWarps][32][BM / 4];  // after a pass's spans
  };
  int pids[BM];
  int rids[BM];
  int xoff[BM];  // where a row's scales start in its 4-byte word
};

__device__ __forceinline__ void mma_mx8(float* c, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

template <bool FUSE_ACT, bool IS_DOWN, int BM, int SETS>
__global__ void __launch_bounds__(32 * kSetWarps * SETS)
    k_moe_mxfp4_mxfp8_mma(const uint8_t* xa, const uint8_t* xsc, const uint8_t* __restrict__ W,
                          const uint8_t* __restrict__ E8, int e8_pitch, const float* __restrict__ RS, int N_exp,
                          int I_or_H, int K, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
                          MoeAct mact, float* __restrict__ out, int ld_out) {
  constexpr int T = BM / 16, NT = 32 * kSetWarps * SETS, NC = 8 * SETS, RB = kSpan * 32;
  pdl_trigger();
  pdl_wait();  // the staged rows and the tasks: the kernels before
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb = tk.nb;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem<BM, SETS>*>(smem_raw);
  const int tid = threadIdx.x;
  const int units = K >> 5, spans = (units + kSpan - 1) / kSpan;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    sm.pids[tid] = pid;
    sm.rids[tid] = IS_DOWN ? pid : (pid / top_k);
    sm.xoff[tid] = int((size_t(sm.rids[tid]) * units) & 3);
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5, wi = warp % kSetWarps, ct = warp / kSetWarps;
  const int g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int c0 = int(blockIdx.x) * NC;
  const float rs = RS ? RS[e] : 1.f;
  const bool two = T == 2 && nb > 16;  // the second tile holds rows
  const int rows_st = two ? 32 : 16;   // the rows staged (past the task's rows: zeros, their scales never read)

  // span j of the rows and of the block's columns starting at row0 of the expert (a short last span: its units alone,
  // the rest never read)
  auto stage = [&](int row0, int j) {
    auto& S = sm.st[j & 1];
    const int n_s = min(kSpan, units - kSpan * j);
    for (int i = tid; i < rows_st * (RB / 16); i += NT) {  // 16 bytes a thread
      const int r = i / (RB / 16), c = i % (RB / 16);
      const bool ok = r < nb && c < 2 * n_s;
      const size_t src = ok ? (size_t(sm.rids[r]) * K + size_t(j) * RB + 16 * c) : 0;
      cp_async16(&S.rows[opaque(r)][16 * c], xa + src, ok);
    }
    // the rows' scales: the 4-byte words that hold a span's (K / 32 bytes a row, any alignment; a word or so past a
    // row's last scale stays inside the scratch, which holds 4 bytes a unit)
    for (int i = tid; i < nb * (kXs / 4); i += NT) {
      const int r = i / (kXs / 4), c = i % (kXs / 4);
      const size_t at = (size_t(sm.rids[r]) * units + size_t(kSpan) * j) & ~size_t(3);
      cp_async4(&S.xs[opaque(r)][4 * c], xsc + at + 4 * c);
    }
    for (int i = tid; i < NC * kSpan; i += NT) {  // a unit's 16 bytes a thread
      const int c = i / kSpan, u = i % kSpan;
      const size_t r = size_t(e) * N_exp + min(row0 + c0 + c, N_exp - 1);
      const bool ok = u < n_s;
      cp_async16(&S.w[c][16 * u], W + (r * size_t(units) + size_t(kSpan) * j + (ok ? u : 0)) * 16, ok);
    }
    // their exponents, a span's 16 bytes a column (a row's stride a multiple of 16: past a short span's units too)
    if (tid < NC) {
      const size_t r = size_t(e) * N_exp + min(row0 + c0 + tid, N_exp - 1);
      cp_async16(&S.e8[tid][0], E8 + r * size_t(e8_pitch) + size_t(kSpan) * j);
    }
    cp_async_commit();
  };
  float acc[T][4];
  auto mul = [&](int j) {
    const auto& S = sm.st[j & 1];
    const int cl = ct * 8 + g, n_w = min(4, units - kSpan * j - 4 * wi), sh = 4 * (t4 >> 1);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int ul = 4 * wi + s;
      if (s >= n_w) break;
      // the lane's 8 values of the block, 8 t4 .. 8 t4 + 7: bytes 8 (t4 & 1) on, their low nibbles for t4 < 2
      const uint2 q = *reinterpret_cast<const uint2*>(&S.w[cl][16 * ul + 8 * (t4 & 1)]);
      const uint32_t b[2] = {((q.x >> sh) & 0x0F0F0F0Fu) << 2, ((q.y >> sh) & 0x0F0F0F0Fu) << 2};
      const uint32_t sfb = S.e8[cl][ul];
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t == 1 && !two) break;
        const int ra = 16 * t + g, rb = ra + 8, rsf = (t4 & 1) ? rb : ra;
        const uint2 x0 = *reinterpret_cast<const uint2*>(&S.rows[ra][32 * ul + 8 * t4]);
        const uint2 x8 = *reinterpret_cast<const uint2*>(&S.rows[rb][32 * ul + 8 * t4]);
        const uint32_t a[4] = {x0.x, x8.x, x0.y, x8.y};
        // past the task's rows: no scales staged, their products never stored
        const uint32_t sfa = rsf < nb ? S.xs[rsf][sm.xoff[rsf] + ul] : 127u;
        mma_mx8(acc[t], a, b, sfa, sfb);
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
      if constexpr (FUSE_ACT) v = moe_act_val(mact, v, from_tree(k), e, col, I_or_H);
      out[size_t(sm.pids[r]) * ld_out + col] = v;
    }
  }
}

template <bool FUSE_ACT, bool IS_DOWN, int BM>
void launch(const uint8_t* xa, const uint8_t* xs, const ExpertMat& W, int N_work, int I_or_H, int K,
            const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out, const Launch& L) {
  constexpr int SETS = 8;
  auto* kernel = k_moe_mxfp4_mxfp8_mma<FUSE_ACT, IS_DOWN, BM, SETS>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(Smem<BM, SETS>));
  if (!ready) throw std::runtime_error("moe_mxfp4_mxfp8_mma: the device refused its shared memory");
  launch_dependent_smem(kernel, dim3(ceil_div(N_work, 8 * SETS), max_tiles), dim3(32 * kSetWarps * SETS),
                        sizeof(Smem<BM, SETS>), L, xa, xs, W.blk.data, W.blk.e8, mxfp4_e8_pitch(K), W.rs, W.N, I_or_H,
                        K, sc.tasks, sc.n_tasks, sc.pairs, top_k, mact, out, ld_out);
}

// ---- Prefill passes (more than FLYX_MAX_ROWS rows): swap-AB tiles ----------------------------------------------
// A the experts' weight rows (e2m1 codes, their blocks' E8M0 exponents: BlockMat::e8), B the task's rows (e4m3, ue8m0),
// C[weight row][row]: one float32 sum an output, MMA after MMA in K's order, so every tile shape gives the same bits (a
// pass's rows do not depend on the pass's length: numerics.md K) and the shape follows the rows an expert has
// (moe_mxfp4_mxfp8_pass_rows).  Rounds take the K-split kernels above (their own bits, these within float32 sums of
// them, as the dense GEMMs').
// A block: 16 MT WMW weight rows (fused gate|up: an m16 tile 8 columns' gate rows then their up rows, the activation's
// pair in one thread) x 8 NT WT rows of one expert; warps WMW x WT, warp w the weight rows of w % WMW and the rows of
// w / WMW, a warp MT m16 x NT n8 tiles.  A task short of rows leaves the warps of its empty n8 tiles without MMAs,
// WMW warps at a time: one of each scheduler where WMW is 4 (warp w on scheduler w % 4), unevenly where it is 3 (the
// 288-row tile: a task of up to 32 rows gives MMAs to schedulers 0 to 2 alone).  Spans of SU units, two stages: span
// j + 1's rows, weights and their scales go out (cp.async from 32-bit offsets made once a block: kernel_limits holds
// them to 32 bits at load) in four parts, one before each quarter of span j's units, while span j multiplies.  Both
// operands in K's own order inside a unit, by ldmatrix: a weight row's bytes 4 t4 .. 4 t4 + 3 hold values 4 t4 .. (low
// nibbles) and 16 + 4 t4 .. (high), a row's bytes 4 t4 .. and 16 + 4 t4 .. the same values.  The scales a span at a
// time: a weight row's 4 units' exponents a 32-bit word, a row's from the words holding them (a funnel shift a word),
// the MMA's byte-id the unit; the rows past the task's in its n8 tiles (zeros, their products never stored) scales of
// 1 (0x7F).  With oq and os the fused gate|up pass writes its activations as the down pass reads them, the bits
// k_moe_stage_mxfp8 makes of them (moe_act8_store; red: a block of 32 columns' largest magnitudes where its columns
// span warps).
template <int WROWS, int TOK, int SU, int RED>
struct PassSmem {
  static constexpr int XP = SU * 32 + 16, WP = SU * 16 + 16;  // row pitches: ldmatrix's 8 rows on distinct banks
  static constexpr int XW = SU / 4 + 1;                       // the words holding a row's span of scales
  struct Stage {
    alignas(16) uint8_t x[TOK][XP];          // rows
    alignas(16) uint8_t w[WROWS][WP];        // codes
    alignas(16) uint32_t xs[TOK][XW];        // a row's scales of the span, from the word holding its first
    alignas(16) uint32_t ws[WROWS][SU / 4];  // a weight row's exponents of the span, 4 units a word
  };
  Stage st[2];
  int pids[TOK];
  int rids[TOK];
  int xoff[TOK];  // where a row's scales start in its 4-byte word
  float red[RED > 0 ? RED : 1];
};

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t saddr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(saddr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, uint32_t saddr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(saddr));
}
// cp.async to a shared address: 4 or 8 bytes through L1, 16 around it (pred false: zeros, nothing read)
template <int N>
__device__ __forceinline__ void cp_async_s(uint32_t saddr, const void* gmem) {
  if constexpr (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem));
  else asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(saddr), "l"(gmem), "n"(N));
}
__device__ __forceinline__ void cp_async16_s(uint32_t saddr, const void* gmem, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem), "r"(pred ? 16 : 0));
}

// acc += A B, A 16 weight rows' e2m1 codes (in bits 5..2 of each byte), B 8 rows' e4m3 values, sfa and sfb 4 units'
// exponents (A's row g from lane 4 g, g + 8 from 4 g + 1; B's row g from lane 4 g), byte BYTE the unit's
template <int BYTE>
__device__ __forceinline__ void mma_e2m1_e4m3(float* acc, const uint32_t* a, const uint32_t* b, uint32_t sfa,
                                              uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "h"(uint16_t(BYTE)),
        "h"(uint16_t(0)));
}

// f(integral_constant<int, u>) for u = 0 .. n - 1 of U..., in order (n at least 1)
template <class F, int... U>
__device__ __forceinline__ void for_units(F&& f, int n, std::integer_sequence<int, U...>) {
  ((U == 0 || U < n ? f(std::integral_constant<int, U>{}) : void()), ...);
}

template <bool FUSE_ACT, bool IS_DOWN, int MT, int NT, int WMW, int WT, int SU, bool ACT8>
__global__ void __launch_bounds__(32 * WMW * WT)
    k_moe_mxfp4_mxfp8_pass(const uint8_t* xa, const uint8_t* xsc, const uint8_t* __restrict__ W,
                           const uint8_t* __restrict__ E8, int e8_pitch, const float* __restrict__ RS, int N_exp,
                           int I_or_H, int K, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
                           MoeAct mact, float* __restrict__ out, int ld_out, uint8_t* __restrict__ oq,
                           uint8_t* __restrict__ os) {
  constexpr int WROWS = 16 * MT * WMW, TOK = 8 * NT * WT, NTH = 32 * WMW * WT, SW = SU / 4;
  constexpr int COLS = FUSE_ACT ? WROWS / 2 : WROWS;  // output columns a block
  constexpr int RED = ACT8 && MT < 4 ? WMW * TOK : 0;
  using S_t = PassSmem<WROWS, TOK, SU, RED>;
  using Stage = typename S_t::Stage;
  constexpr int XP = S_t::XP, WP = S_t::WP, XW = S_t::XW;
  constexpr int XCH = TOK * SU * 2, WCH = WROWS * SU;  // 16-byte chunks of a span: the rows', the weights'
  constexpr int XPT = (XCH + NTH - 1) / NTH, WPT = WCH / NTH;
  static_assert(!ACT8 || FUSE_ACT);
  static_assert(SU % 4 == 0 && 16 % SU == 0 && NT % 2 == 0 && (MT == 1 || MT % 2 == 0));
  static_assert(WCH % NTH == 0 && NTH % (SU * 2) == 0 && WROWS <= NTH && 16 * XW <= NTH);
  pdl_trigger();
  pdl_wait();  // the staged rows and the tasks: the kernels before
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb = tk.nb;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const int tid = threadIdx.x;
  const int units = K >> 5, spans = (units + SU - 1) / SU;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    const int rid = IS_DOWN ? pid : (pid / top_k);
    sm.pids[tid] = pid;
    sm.rids[tid] = rid;
    sm.xoff[tid] = int((uint32_t(rid) * uint32_t(units)) & 3u);
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5, ww = warp % WMW, wt = warp / WMW;
  const int g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int c0 = int(blockIdx.x) * COLS;
  const int rows_st = min(TOK, (nb + 7) & ~7);  // the rows staged (past the task's rows: zeros)
  // smem weight row s -> the expert's row
  auto wrow = [&](int s) {
    if constexpr (FUSE_ACT) {
      const int col = min(c0 + 8 * (s >> 4) + (s & 7), N_work - 1);
      return (s & 8) ? I_or_H + col : col;
    } else {
      return min(c0 + s, N_exp - 1);
    }
  };
  // The sources' offsets in 32 bits (kernel_limits: the experts' codes and a prefill pass's staged rows under 4 GiB),
  // made once: the thread's chunks of a span, the rows' (row (tid + q NTH) / (2 SU), 16 bytes xc of the span's) and the
  // weights' (row (tid + q NTH) / SU, unit wu).  The destinations' rows are taken again where they are written, opaque
  // (device.cuh: opaque), not held over the spans.
  const uint32_t e_row = uint32_t(e) * uint32_t(N_exp);  // the expert's first row of W and E8
  uint32_t xsrc[XPT], wsrc[WPT];
#pragma unroll
  for (int q = 0; q < XPT; ++q) {
    const int r = (tid + q * NTH) / (SU * 2);  // past the chunks: TOK or more
    xsrc[q] = r < nb ? uint32_t(sm.rids[r]) * uint32_t(K) + 16u * uint32_t(tid % (SU * 2)) : 0u;
  }
#pragma unroll
  for (int q = 0; q < WPT; ++q)
    wsrc[q] = (e_row + uint32_t(wrow((tid + q * NTH) / SU))) * uint32_t(units * 16) + 16u * uint32_t(tid % SU);
  // the scales: weight row tid's exponents (tid < WROWS); a row's words (threads WROWS .., or 0 .. where too few)
  const uint32_t esrc = tid < WROWS ? (e_row + uint32_t(wrow(tid))) * uint32_t(e8_pitch) : 0u;
  constexpr int XS0 = NTH >= WROWS + TOK ? WROWS : 0;  // the first thread staging a row's scale words
  const bool xs_mine = tid >= XS0 && tid - XS0 < nb;
  const uint32_t ssrc = xs_mine ? (uint32_t(sm.rids[tid - XS0]) * uint32_t(units)) & ~3u : 0u;
  // the lane's rows' scale offsets in bits (0 to 24), n8 tile nt's in byte nt: the funnel shift takes its amount mod
  // 32, so one register holds them all; the warp's n8 tiles holding rows
  static_assert(NT <= 4);
  uint32_t sxo = 0;
  int nt_live = 0;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tr = 8 * (NT * wt + nt) + g;
    sxo |= tr < nb ? uint32_t(8 * sm.xoff[tr]) << (8 * nt) : 0u;
    nt_live += 8 * (NT * wt + nt) < nb ? 1 : 0;
  }
  // the rows past the task's in its last n8 tile (nb .. rows_st - 1), which no span stages: words of scales of 1 in
  // both stages
  if (tid < 2 * 8 * XW) {
    const int r = nb + (tid / XW) % 8;
    if (r < rows_st) sm.st[tid / (8 * XW)].xs[opaque(r)][tid % XW] = 0x7F7F7F7Fu;
  }
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  // span j's loads in four parts: the rows' chunks (0, 1), the weights' (2, 3) with their exponents (2), the rows'
  // scales and the commit (3); past the last span the commit alone
  auto stage_part = [&](int j, int part) {
    if (j < spans) {
      const uint32_t so = sbase + uint32_t((j & 1) * sizeof(Stage));
      const int n_s = min(SU, units - SU * j);  // a short last span: its units alone (the rest zeros, never read)
      const int xc = tid % (SU * 2), wu = tid % SU;
      if (part < 2) {
#pragma unroll
        for (int q = 0; q < XPT; ++q) {
          const int r = opaque((tid + q * NTH) / (SU * 2));
          if ((q * 2) / XPT != part || r >= rows_st) continue;
          const bool ok = r < nb && xc < 2 * n_s;
          cp_async16_s(so + uint32_t(offsetof(Stage, x) + r * XP + 16 * xc),
                       xa + (ok ? xsrc[q] + uint32_t(j) * (SU * 32) : 0u), ok);
        }
      } else {
#pragma unroll
        for (int q = 0; q < WPT; ++q) {
          if ((q * 2) / WPT != part - 2) continue;
          const int s = (tid + q * NTH) / SU;
          const bool ok = wu < n_s;
          cp_async16_s(so + uint32_t(offsetof(Stage, w) + s * WP + 16 * wu),
                       W + (ok ? wsrc[q] + uint32_t(j) * (SU * 16) : wsrc[q] - 16u * uint32_t(wu)), ok);
        }
        // a span's exponents lie inside the row's 16-byte stride, past its last unit too
        if (part == 2 && tid < WROWS)
          cp_async_s<SU>(so + uint32_t(offsetof(Stage, ws) + tid * SU), E8 + esrc + uint32_t(j) * SU);
        // XW words from the one holding the span's first scale: up to SU + 3 bytes past the last row's last scale,
        // inside the scratch's scales (4 bytes a unit) or the 20 bytes moe_gate_up's act8 holds past its (kernels.cuh)
        if (part == 3 && xs_mine) {
          const int r = opaque(tid - XS0);
#pragma unroll
          for (int w = 0; w < XW; ++w)
            cp_async_s<4>(so + uint32_t(offsetof(Stage, xs) + (r * XW + w) * 4), xsc + ssrc + uint32_t(j) * SU + 4 * w);
        }
      }
    }
    if (part == 3) cp_async_commit();
  };
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  // ldmatrix rows (stage 0, unit 0), lane l matrix l / 8's row l % 8: A two m16 tiles (rows 0..7, 8..15 of each),
  // B two n8 tiles (values 0..15, 16..31 of each)
  constexpr int AP = MT == 1 ? 1 : MT / 2;
  uint32_t aaddr[AP], baddr[NT / 2];
#pragma unroll
  for (int p = 0; p < AP; ++p) {
    const int row = 16 * (MT * ww + 2 * p + (MT == 1 ? 0 : lane >> 4)) + 8 * ((lane >> 3) & 1) + (lane & 7);
    aaddr[p] = sbase + uint32_t(offsetof(Stage, w) + row * WP);
  }
#pragma unroll
  for (int p = 0; p < NT / 2; ++p) {
    const int row = 8 * (NT * wt + 2 * p + (lane >> 4)) + (lane & 7);
    baddr[p] = sbase + uint32_t(offsetof(Stage, x) + row * XP + 16 * ((lane >> 3) & 1));
  }
  auto mul = [&](int j) {
    const Stage& S = sm.st[j & 1];
    const uint32_t so = uint32_t((j & 1) * sizeof(Stage));
    const int n_s = min(SU, units - SU * j);
    uint32_t sfa[MT][SW], sfb[NT][SW];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int w = 0; w < SW; ++w) sfa[mt][w] = S.ws[16 * (MT * ww + mt) + g + 8 * (t4 & 1)][w];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint32_t* xw = S.xs[8 * (NT * wt + nt) + g];
#pragma unroll
      for (int w = 0; w < SW; ++w) sfb[nt][w] = __funnelshift_r(xw[w], xw[w + 1], sxo >> (8 * nt));
    }
    auto unit = [&](auto ulc) {
      constexpr int ul = decltype(ulc)::value;
      if constexpr (ul % SW == 0) stage_part(j + 1, ul / SW);
      uint32_t a[MT][4], b[NT][2];
#pragma unroll
      for (int p = 0; p < AP; ++p) {
        uint32_t r[4];
        if constexpr (MT == 1) ldsm_x2(r, aaddr[p] + so + 16 * ul);
        else ldsm_x4(r, aaddr[p] + so + 16 * ul);
#pragma unroll
        for (int h = 0; h < (MT == 1 ? 1 : 2); ++h) {  // rows g, g + 8: values 4 t4 .. (low nibbles), 16 + 4 t4 ..
          a[2 * p + h][0] = (r[2 * h] << 2) & 0x3C3C3C3Cu;
          a[2 * p + h][1] = (r[2 * h + 1] << 2) & 0x3C3C3C3Cu;
          a[2 * p + h][2] = (r[2 * h] >> 2) & 0x3C3C3C3Cu;
          a[2 * p + h][3] = (r[2 * h + 1] >> 2) & 0x3C3C3C3Cu;
        }
      }
#pragma unroll
      for (int p = 0; p < NT / 2; ++p) {
        uint32_t r[4];
        ldsm_x4(r, baddr[p] + so + 32 * ul);
        b[2 * p][0] = r[0], b[2 * p][1] = r[1], b[2 * p + 1][0] = r[2], b[2 * p + 1][1] = r[3];
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt >= nt_live) break;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          mma_e2m1_e4m3<ul % 4>(acc[mt][nt], a[mt], b[nt], sfa[mt][ul / 4], sfb[nt][ul / 4]);
      }
    };
    for_units(unit, n_s, std::make_integer_sequence<int, SU>{});
    if (n_s <= 3 * SW) cp_async_commit();  // a short span, the last: no part 3 reached, no span after it to stage
  };
#pragma unroll
  for (int part = 0; part < 4; ++part) stage_part(0, part);
  for (int j = 0; j < spans; ++j) {
    cp_async_wait<0>();
    __syncthreads();  // span j staged; span j - 1's stage free
    mul(j);
  }
  // C[weight row][row]: the lane's weight rows 16 t + g (+ 8), rows 2 t4 (+ 1) of each n8 tile.  The expert, its scale
  // and the first column taken again here, not held in registers over the spans.
  const int ex = tasks[blockIdx.y].expert, cx = int(blockIdx.x) * COLS;
  const float rs = RS ? RS[ex] : 1.f;
  if constexpr (ACT8) {  // the down pass's inputs as k_moe_stage_mxfp8 stages the activations (past N_work: none)
    const int cw = cx + 8 * MT * ww;
    __syncthreads();  // every warp past its last span: the activations in the stages, as moe_act8_store reads them
    float* sa = reinterpret_cast<float*>(sm.st);
    static_assert(sizeof(sm.st) >= sizeof(float) * MT * NT * 2 * NTH);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 2; ++k)
          sa[((mt * NT + nt) * 2 + k) * NTH + tid] =
              moe_act_val(mact, acc[mt][nt][k] * rs, acc[mt][nt][k + 2] * rs, ex, min(cw + 8 * mt + g, N_work - 1),
                          I_or_H);
    moe_act8_store<true, MT, NT, TOK, NTH>(sa, cw, N_work, 8 * NT * wt, nb, sm.pids, sm.red, ww, oq, os);
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int tr = 8 * (NT * wt + nt) + 2 * t4 + (k & 1);
          if (tr >= nb) continue;
          if constexpr (FUSE_ACT) {
            if (k >= 2) continue;  // the up row's sum: k + 2
            const int col = cx + 8 * (MT * ww + mt) + g;
            if (col >= N_work) continue;
            out[size_t(sm.pids[tr]) * ld_out + col] =
                moe_act_val(mact, acc[mt][nt][k] * rs, acc[mt][nt][k + 2] * rs, ex, col, I_or_H);
          } else {
            const int col = cx + 16 * (MT * ww + mt) + g + 8 * (k >> 1);
            if (col >= N_work) continue;
            out[size_t(sm.pids[tr]) * ld_out + col] = acc[mt][nt][k] * rs;
          }
        }
  }
}

// The shapes, by the rows an expert has: 16 rows a task, 128 weight rows (8 warps 8 x 1, spans of 16); 64, 128 (8
// warps 4 x 2, spans of 8); 128, 256 for the fused gate|up (16 warps 4 x 4, spans of 4) and 288 for the others (12
// warps 3 x 4: gpt-oss's 2880 columns 10 blocks).  gpt-oss-20b's experts at 1024 rows an expert (8192 rows), RTX PRO
// 6000 Server: gate|up writing the down GEMM's inputs 1,978 us, down 1,039 (cuda_bench moe_pass mxfp8 32 1024).
template <bool FUSE_ACT, bool IS_DOWN, int TOK, bool ACT8>
void launch_pass_cfg(const uint8_t* xa, const uint8_t* xs, const ExpertMat& W, int N_work, int I_or_H, int K,
                     const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                     const Launch& L, uint8_t* oq, uint8_t* os) {
  constexpr bool W288 = TOK == 128 && !FUSE_ACT;
  constexpr int MT = TOK == 16 ? 1 : TOK == 64 ? 2 : W288 ? 6 : 4, NT = TOK == 16 ? 2 : 4;
  constexpr int WMW = TOK == 16 ? 8 : W288 ? 3 : 4, WT = TOK / (8 * NT);
  constexpr int SU = TOK == 16 ? 16 : TOK == 64 ? 8 : 4;
  constexpr int WROWS = 16 * MT * WMW, COLS = FUSE_ACT ? WROWS / 2 : WROWS;
  constexpr int RED = ACT8 && MT < 4 ? WMW * TOK : 0, GW = MT < 4 ? 4 / MT : 1;  // GW: warps a block of 32 columns
  static_assert(8 * NT * WT == TOK && (!ACT8 || (MT <= 4 && WMW % GW == 0)));
  using S_t = PassSmem<WROWS, TOK, SU, RED>;
  auto* kernel = k_moe_mxfp4_mxfp8_pass<FUSE_ACT, IS_DOWN, MT, NT, WMW, WT, SU, ACT8>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("moe_mxfp4_mxfp8_pass: the device refused its shared memory");
  launch_dependent_smem(kernel, dim3(ceil_div(N_work, COLS), max_tiles), dim3(32 * WMW * WT), sizeof(S_t), L, xa, xs,
                        W.blk.data, W.blk.e8, mxfp4_e8_pitch(K), W.rs, W.N, I_or_H, K, sc.tasks, sc.n_tasks, sc.pairs,
                        top_k, mact, out, ld_out, oq, os);
}

// oq: the staged epilogue's own kernel, which leaves the others' code as it is
template <bool FUSE_ACT, bool IS_DOWN, int TOK>
void launch_pass(const uint8_t* xa, const uint8_t* xs, const ExpertMat& W, int N_work, int I_or_H, int K,
                 const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out, const Launch& L,
                 uint8_t* oq, uint8_t* os) {
  if (FUSE_ACT && oq)
    launch_pass_cfg<FUSE_ACT, IS_DOWN, TOK, FUSE_ACT>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                      ld_out, L, oq, os);
  else
    launch_pass_cfg<FUSE_ACT, IS_DOWN, TOK, false>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                   ld_out, L, oq, os);
}

}  // namespace

bool moe_mxfp4_mxfp8_supported() {
  // The current device's answer, kept per device: on a host with an sm_120 card beside another architecture's, each
  // answers for itself.  0 not asked yet, 1 no, 2 yes; threads asking at once store the same answer.  A device past
  // the cache is asked every time.
  constexpr int kDevices = 64;
  static std::atomic<int8_t> known[kDevices] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    cudaGetLastError();
    return false;
  }
  if (dev < kDevices)
    if (const int8_t k = known[dev].load(std::memory_order_acquire)) return k == 2;
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const bool ok = major == 12 && minor == 0;  // the kernels are sm_120a machine code (strictly sm_120)
  if (dev < kDevices) known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

void moe_mxfp4_mxfp8_mma(bool fuse_act, bool is_down, int bm, const uint8_t* xa, const uint8_t* xs, const ExpertMat& W,
                         int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact,
                         float* out, int ld_out, const Launch& L) {
  if (!moe_mxfp4_mxfp8_supported())
    throw std::runtime_error("moe_mxfp4_mxfp8_mma: MXFP8 inputs need sm_120's tensor cores");
  if (bm != 16 && bm != 32) throw std::runtime_error("moe_mxfp4_mxfp8_mma: tasks of 16 or 32 rows");
  if (!W.blk.e8) throw std::runtime_error("moe_mxfp4_mxfp8_mma: the experts' E8M0 exponents (BlockMat::e8) missing");
  auto go = [&](auto bmc) {
    constexpr int B = decltype(bmc)::value;
    if (is_down) launch<false, true, B>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L);
    else if (fuse_act) launch<true, false, B>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L);
    else launch<false, false, B>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L);
  };
  if (bm == 32) go(std::integral_constant<int, 32>{});
  else go(std::integral_constant<int, 16>{});
}

void moe_mxfp4_mxfp8_pass(bool fuse_act, bool is_down, int tok, const uint8_t* xa, const uint8_t* xs,
                          const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles,
                          int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, uint8_t* oq, uint8_t* os) {
  if (!moe_mxfp4_mxfp8_supported())
    throw std::runtime_error("moe_mxfp4_mxfp8_pass: MXFP8 inputs need sm_120's tensor cores");
  if (tok != 16 && tok != 64 && tok != 128)
    throw std::runtime_error("moe_mxfp4_mxfp8_pass: tasks of 16, 64 or 128 rows");
  if ((oq || os) && (!fuse_act || is_down || !oq || !os || I_or_H % 32))
    throw std::runtime_error("moe_mxfp4_mxfp8_pass: the down GEMM's inputs from gate|up with its activation alone");
  if (!W.blk.e8) throw std::runtime_error("moe_mxfp4_mxfp8_pass: the experts' E8M0 exponents (BlockMat::e8) missing");
  auto go = [&](auto tc) {
    constexpr int T = decltype(tc)::value;
    if (is_down)
      launch_pass<false, true, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, nullptr,
                                  nullptr);
    else if (fuse_act)
      launch_pass<true, false, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, oq, os);
    else
      launch_pass<false, false, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out, ld_out, L, nullptr,
                                   nullptr);
  };
  if (tok == 128) go(std::integral_constant<int, 128>{});
  else if (tok == 64) go(std::integral_constant<int, 64>{});
  else go(std::integral_constant<int, 16>{});
}

}  // namespace flyx::cuda
