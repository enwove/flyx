// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MXFP4 experts with 8-bit inputs (FLYX_ACT_Q8, llama.cpp's) in prefill passes (more than FLYX_MAX_ROWS rows): the
// rows as k_moe_stage_q8 stages them (an int8 a value, a float32 scale a block of 32), the experts' GGML values (twice
// the e2m1 codes, int8) and their blocks' scales; mma.sync m16n8k32 s8 gives a unit's exact integer sum, and a float32
// sum an output takes it times the two scales, unit after unit in K's order (fmaf(sum, ws * xs, acc)).  So every tile
// shape gives the same bits (a pass's rows do not depend on its length: numerics.md K) and the shape follows the rows
// an expert has (moe_mxfp4_q8_pass_rows).  Rounds take moe_blocks_q8's kernels (their own bits; these within float32
// sums of them, as the dense prefill GEMMs and the 1..16-row ones).
//
// Swap-AB, as moe_mxfp4_bf16_pass: A the weight rows (fused gate|up: an m16 tile 8 columns' gate rows then their up
// rows, the activation's pair in one thread; a gateless expert's up: every weight row a column), B the task's rows,
// C[weight row][row].  A block: 16 MT WM weight rows x
// a task's 8 NT rows of one expert, WM warps of MT m16 x NT n8 tiles (every warp all the task's rows, the n8 tiles past
// them skipped in chunks of NT / 4: an unrolled main loop a chunk count, or at 128 rows one loop leaving each unit's
// tiles at a block-uniform branch; the float32 gate|up kernels' 32-row tasks one n8 tile or all four, their 64-row ones
// all eight), at least MINB blocks an SM (the launch bounds: some shapes fit more); stages of SU units staged NS - 1
// ahead (cp.async: the rows, their scales, the weights and theirs, issued between a stage's first units as CUTLASS's
// multistage loop issues a stage's copies between its MMAs), each thread's copies' offsets computed once, a stage's
// units unrolled with no per-MMA branch.  With oq and os the fused gate|up pass writes its activations as the down pass
// reads them, the bits k_moe_stage_q8 makes of them (moe_act8_store; red: a block of 32 columns' largest magnitudes
// where its columns span warps).  A gateless expert's up pass has twice a gate|up one's columns a block: it stores them
// in two halves of the task's rows, each through the shared memory one gate|up pass's activations take.
//
// A unit's 16 bytes: byte b's low nibble value b, its high nibble value b + 16.  The s8 MMA's A registers of rows g and
// g + 8 are values 4 t4 .. 4 t4 + 3 and 16 + 4 t4 .. 16 + 4 t4 + 3: the low and the high nibbles of bytes 4 t4 .. 4 t4
// + 3, a row's word of an ldmatrix (two units of rows g and g + 8 a load) decoded by mxfp4_s8_pair; its B registers of
// row g the same values of the row's 32 bytes (an ldmatrix two n8 tiles).
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_mxfp4.cuh"

namespace flyx::cuda {
namespace {

// A stage: the task's rows (int8, a row 16 bytes past its units' 32 each: ldmatrix's 8 rows in distinct banks), their
// scales [unit][row] (a lane's four of a pair of n8 tiles together: xs_pos), the weight rows' units (SU = 2: a row's
// two swizzled by bit 2 of its index, ldmatrix's rows i and i + 4 apart in banks; else a row 16 bytes past them) and
// their scales (bf16 bits, 4-byte pairs).  ACT8's activations (moe_act8_store's layout) take the stages' memory after
// the last one.
template <int BM, int BN, int NS, int SU, int RED, int ACTB>
struct Q8PassSmem {
  static constexpr int kXrow = SU * 32 + 16;                 // bytes a row a stage
  static constexpr int kWrow = SU == 2 ? 32 : SU * 16 + 16;  // bytes a weight row a stage
  static constexpr int kSrow = SU + 2;                       // a weight row's scales a stage (u16)
  struct Stage {
    alignas(16) int8_t x[BN * kXrow];
    alignas(16) float xs[SU * BN];
    alignas(16) uint8_t w[BM * kWrow];
    alignas(16) uint16_t s[BM * kSrow];
  };
  union {
    Stage st[NS];
    float act[ACTB];
  };
  int pids[BN];
  float red[RED > 0 ? RED : 1];
};

// The floats of moe_act8_store's red: none where a warp holds a block of 32 columns (CT eights of them).
template <bool ACT8, int CT, int WM, int BN>
constexpr int kAct8Red = ACT8 && CT < 4 ? WM * BN : 0;

// What a pass kernel does with its sums: nothing (the down GEMM, a gate|up GEMM's raw rows), the activation of a gate
// and an up row (MoeAct), or a gateless expert's, relu2 of an up row (FLYX_MOE_RELU2; staged for the down pass alone).
enum class PassAct { none, glu, relu2 };

// Row r's scale in a unit's: rows 2 t4, 2 t4 + 1 of n8 tiles 2 p and 2 p + 1 at 16 p + 4 t4 .. + 3.
__device__ __forceinline__ int xs_pos(int r) {
  return (r & ~15) | (((r >> 1) & 3) << 2) | (((r >> 3) & 1) << 1) | (r & 1);
}

template <PassAct ACT, bool IS_DOWN, int MT, int NT, int WM, int NS, int SU, int MINB, bool ACT8>
__global__ void __launch_bounds__(32 * WM, MINB)
    k_moe_mxfp4_q8_pass(const int8_t* xa, const float* xsc, const uint8_t* __restrict__ W,
                        const uint16_t* __restrict__ D, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                        const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k, MoeAct mact,
                        float* __restrict__ out, int ld_out, int8_t* __restrict__ oq, float* __restrict__ os,
                        ExpertGroupTable gt) {
  constexpr int BM = 16 * MT * WM, BN = 8 * NT, NTH = 32 * WM;
  constexpr bool GLU = ACT == PassAct::glu;
  constexpr int COLS = GLU ? BM / 2 : BM;  // output columns a block
  constexpr int CT = GLU ? MT : 2 * MT;    // a warp's output columns, in eights
  constexpr int RED = kAct8Red<ACT8, CT, WM, BN>, ACTB = ACT8 ? MT * NT * 2 * NTH : 1;
  static_assert(ACT8 ? ACT != PassAct::none : ACT != PassAct::relu2);
  static_assert(!ACT8 || (CT <= 4 && WM % (4 / CT) == 0),
                "ACT8: a block of 32 columns (4 / CT warps' columns) within one CTA");
  static_assert(SU % 2 == 0 && NT % 4 == 0, "pairs of units (ldmatrix, 4-byte scales), chunks of NT / 4 n8 tiles");
  using S_t = Q8PassSmem<BM, BN, NS, SU, RED, ACTB>;
  constexpr int XR = S_t::kXrow, WR = S_t::kWrow, SR = S_t::kSrow;
  pdl_trigger();
  pdl_wait();  // the staged rows and the tasks: the kernels before
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e_global = tk.expert, nb = tk.nb;
  const Mxfp4Expert expert = mxfp4_expert(e_global, gt, W, D, RS);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, wm = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int units = K >> 5, stages = (units + SU - 1) / SU;
  const int N_work = GLU ? I_or_H : N_exp;
  const int c0 = int(blockIdx.x) * COLS;
  for (int i = tid; i < nb; i += NTH) sm.pids[i] = pairs[tk.p0 + i];
  __syncthreads();
  auto rid = [&](int pid) { return IS_DOWN ? pid : pid / top_k; };
  // a thread's copies, the same every stage (past nb: zeros): chunk xc (16 bytes) of rows xr + q XRP; row scales
  // tid + q NTH (unit, row); chunks (weight row, unit) tid + q NTH; scale pairs tid + q NTH (4 bytes, where a row's
  // units are even, else one by one)
  constexpr int XC = 2 * SU, XRP = NTH / XC, XQ = BN / XRP;
  static_assert(NTH % XC == 0 && BN % XRP == 0, "row copies");
  const int xc = tid % XC, xr = tid / XC;
  uint32_t xsrc[XQ];  // elements; ~0u: a row past nb
#pragma unroll
  for (int q = 0; q < XQ; ++q) {
    const int r = xr + q * XRP;
    xsrc[q] = r < nb ? uint32_t(rid(sm.pids[r])) * uint32_t(K) + 16u * uint32_t(xc) : ~0u;
  }
  // the destinations share no intermediate with &sm.pids[row] (device.cuh: opaque)
  const uint32_t xdst = uint32_t(opaque(xr) * XR + 16 * xc);
  constexpr int XSC = SU * BN, XSQ = (XSC + NTH - 1) / NTH;
  uint32_t xssrc[XSQ], xsdst[XSQ];  // xssrc ~0u: a row past nb, or past the copies
  int xsu[XSQ];
#pragma unroll
  for (int q = 0; q < XSQ; ++q) {
    const int i = tid + q * NTH, r = i % BN;
    xsu[q] = i / BN;
    xssrc[q] = i < XSC && r < nb ? uint32_t(rid(sm.pids[r])) * uint32_t(units) + uint32_t(xsu[q]) : ~0u;
    xsdst[q] = uint32_t(xsu[q] * BN + xs_pos(opaque(r)));
  }
  const Mxfp4PassWeights<GLU, BM, SU, NTH, WR, SR> weights(expert.local, N_exp, units, c0, N_work);
  // stage j's copies in two parts (the rows; their scales, the weights and theirs, then the group's commit), issued
  // between the units of the stage before it: no burst of copies ahead of a unit's ldmatrix
  auto stage = [&](int j, int part) {
    if (j >= stages) {
      if (part) cp_async_commit();
      return;
    }
    auto& S = sm.st[j % NS];
    const int u0 = j * SU, n_s = min(SU, units - u0);
    if (part == 0) {
#pragma unroll
      for (int q = 0; q < XQ; ++q) {
        const bool ok = xsrc[q] != ~0u && (xc >> 1) < n_s;
        cp_async16(S.x + xdst + q * XRP * XR, xa + (ok ? xsrc[q] + uint32_t(u0) * 32u : 0u), ok);
      }
      return;
    }
#pragma unroll
    for (int q = 0; q < XSQ; ++q) {
      if (XSC % NTH == 0 || tid + q * NTH < XSC) {
        const bool ok = xssrc[q] != ~0u && xsu[q] < n_s;
        cp_async4(S.xs + xsdst[q], xsc + (ok ? xssrc[q] + uint32_t(u0) : 0u), ok);
      }
    }
    weights.copy(S, expert.codes, expert.scales, u0, n_s);
    cp_async_commit();
  };
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  const bool active = c0 + 8 * CT * wm < N_work;
  // a lane's offsets in a stage: its ldmatrix rows (lanes 8 m .. 8 m + 7: matrix m) of a pair of n8 tiles (m: tile
  // m / 2, values 16 (m % 2) ..) and of a warp's m16 tile (m: weight rows 8 (m % 2) .., unit m / 2 of a pair); the
  // scales of weight rows 16 (MT wm + mt) + g and + 8
  const int m4 = lane >> 3, i8 = lane & 7;
  const int xlm = (8 * (m4 >> 1) + i8) * XR + 16 * (m4 & 1);
  const int wlm = (16 * MT * wm + 8 * (m4 & 1) + i8) * WR + 16 * (SU == 2 ? (m4 >> 1) ^ ((i8 >> 2) & 1) : m4 >> 1);
  const int sl = (16 * MT * wm + g) * SR;
  // stage j's units; NA n8 tiles (the rows' chunks; 128-row tasks: up to the chunk of 4 at nrt); the next stage's
  // copies (stage jn's parts) after the first unit's weights and between its first two units
  auto mul = [&](int j, auto na, int jn, int nrt) {
    constexpr int NA = decltype(na)::value;
    const auto& S = sm.st[j % NS];
    const int n_s = min(SU, units - j * SU);
#pragma unroll
    for (int u2 = 0; u2 < SU; u2 += 2) {
      if (u2 >= n_s) break;
      // units u2 and u2 + 1: weight rows 16 t + g and + 8, bytes 4 t4 .. 4 t4 + 3; their scales
      uint32_t q[MT][4], pa[MT], pb[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldmatrix_x4(q[mt], S.w + wlm + 16 * mt * WR + (SU == 2 ? 0 : 16 * u2));
        const uint16_t* sp = S.s + sl + 16 * mt * SR + u2;
        pa[mt] = *reinterpret_cast<const uint32_t*>(sp);
        pb[mt] = *reinterpret_cast<const uint32_t*>(sp + 8 * SR);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int u = u2 + h;
        if (u2 == 0) stage(jn, h);
        if (h && u >= n_s) break;
        uint32_t a[MT][4];
        float wa[MT], wb[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mxfp4_s8_pair(q[mt][2 * h], a[mt][0], a[mt][2]);
          mxfp4_s8_pair(q[mt][2 * h + 1], a[mt][1], a[mt][3]);
          wa[mt] = __uint_as_float(h ? pa[mt] & 0xFFFF0000u : pa[mt] << 16);
          wb[mt] = __uint_as_float(h ? pb[mt] & 0xFFFF0000u : pb[mt] << 16);
        }
        // pairs of n8 tiles: rows 8 t + g's values 4 t4 .. + 3 and 16 + 4 t4 .. + 3 (ldmatrix), the scales of C's rows
        // 2 t4 and 2 t4 + 1; a lone last tile on its own
#pragma unroll
        for (int n0 = 0; n0 < NA; n0 += 2) {
          if (BN == 128 && n0 > 0 && n0 % 4 == 0 && n0 >= nrt) break;  // the chunks past a 128-row task's rows
          const bool two = n0 + 1 < NA;
          uint32_t b[4];
          float xs[4];
          if (two) {
            ldmatrix_x4(b, S.x + xlm + n0 * 8 * XR + 32 * u);
            const float4 v = *reinterpret_cast<const float4*>(S.xs + u * BN + 8 * n0 + 4 * t4);
            xs[0] = v.x, xs[1] = v.y, xs[2] = v.z, xs[3] = v.w;
          } else {
            ldmatrix_x2(b, S.x + xlm + n0 * 8 * XR + 32 * u);
            const float2 v = *reinterpret_cast<const float2*>(S.xs + u * BN + 8 * n0 + 4 * t4);
            xs[0] = v.x, xs[1] = v.y, xs[2] = xs[3] = 0.f;
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            if (i && !two) break;
            int c[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mma_s8_k32_zero(c[mt], a[mt], b + 2 * i);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              float* d = acc[mt][n0 + i];
              d[0] = __fmaf_rn(float(c[mt][0]), wa[mt] * xs[2 * i], d[0]);
              d[1] = __fmaf_rn(float(c[mt][1]), wa[mt] * xs[2 * i + 1], d[1]);
              d[2] = __fmaf_rn(float(c[mt][2]), wb[mt] * xs[2 * i], d[2]);
              d[3] = __fmaf_rn(float(c[mt][3]), wb[mt] * xs[2 * i + 1], d[3]);
            }
          }
        }
      }
    }
  };
  auto run = [&](auto na, int nrt) {
#pragma unroll
    for (int p = 0; p < NS - 1; ++p) stage(p, 0), stage(p, 1);
    for (int j = 0; j < stages; ++j) {
      cp_async_wait<NS - 2>();
      __syncthreads();
      if (active) {
        mul(j, na, j + NS - 1, nrt);
      } else {
        stage(j + NS - 1, 0);
        stage(j + NS - 1, 1);
      }
    }
  };
  // the n8 tiles the task's rows reach, in chunks of NT / 4 (the float32 gate|up kernels: at 32 rows one or all four,
  // at 64 all eight)
  constexpr int CH = NT / 4;
  const int chunks = (nb + 8 * CH - 1) / (8 * CH);
  if constexpr (!ACT8 && !IS_DOWN && BN == 64) {
    run(std::integral_constant<int, NT>{}, NT);
  } else if constexpr (!ACT8 && !IS_DOWN) {
    if (nb <= 8) run(std::integral_constant<int, 1>{}, 1);
    else run(std::integral_constant<int, 4>{}, 4);
  } else if constexpr (BN == 128) run(std::integral_constant<int, NT>{}, chunks * CH);
  else if (chunks >= 4) run(std::integral_constant<int, NT>{}, NT);
  else if (chunks == 3) run(std::integral_constant<int, 3 * CH>{}, 3 * CH);
  else if (chunks == 2) run(std::integral_constant<int, 2 * CH>{}, 2 * CH);
  else run(std::integral_constant<int, CH>{}, CH);
  const float rs = expert.gain();
  // C[weight row][row]: the lane's weight rows 16 t + g (+ 8), rows 2 t4 (+ 1) of each n8 tile
  if constexpr (ACT8) {  // the down pass's inputs as k_moe_stage_q8 stages the activations (past N_work: none)
    const int cw = c0 + 8 * CT * wm;
    __syncthreads();  // every warp past its last stage: the activations in the stages, as moe_act8_store reads them
    float* sa = sm.act;
    if constexpr (GLU) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int k = 0; k < 2; ++k)
            sa[((mt * NT + nt) * 2 + k) * NTH + tid] =
                moe_act_val(mact, acc[mt][nt][k] * rs, acc[mt][nt][k + 2] * rs, e_global,
                            min(cw + 8 * mt + g, N_work - 1), I_or_H);
      moe_act8_store<false, MT, NT, BN, NTH>(sa, cw, N_work, 0, nb, sm.pids, sm.red, wm,
                                             reinterpret_cast<uint8_t*>(oq), os);
    } else {
      // weight rows 16 mt + g and + 8: columns 8 (2 mt) + g and 8 (2 mt + 1) + g of the warp's.  Half the task's rows
      // at a time: a thread reads back only what it wrote, so the halves share sa.
      constexpr int HN = NT / 2;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (half * 8 * HN >= nb) break;  // (the block's every thread alike)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct)
#pragma unroll
          for (int nt = 0; nt < HN; ++nt)
#pragma unroll
            for (int k = 0; k < 2; ++k)
              sa[((ct * HN + nt) * 2 + k) * NTH + tid] =
                  relu2(__fmul_rn(acc[ct >> 1][half * HN + nt][k + 2 * (ct & 1)], rs), mact.b);
        moe_act8_store<false, CT, HN, BN, NTH>(sa, cw, N_work, half * 8 * HN, nb, sm.pids, sm.red, wm,
                                               reinterpret_cast<uint8_t*>(oq), os);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int tr = 8 * nt + 2 * t4 + (k & 1);
          if (tr >= nb) continue;
          if constexpr (GLU) {
            if (k >= 2) continue;  // the up row's sum: k + 2
            const int col = c0 + 8 * (MT * wm + mt) + g;
            if (col >= N_work) continue;
            out[size_t(sm.pids[tr]) * ld_out + col] =
                moe_act_val(mact, acc[mt][nt][k] * rs, acc[mt][nt][k + 2] * rs, e_global, col, I_or_H);
          } else {
            const int col = c0 + 16 * (MT * wm + mt) + g + 8 * (k >> 1);
            if (col >= N_work) continue;
            out[size_t(sm.pids[tr]) * ld_out + col] = acc[mt][nt][k] * rs;
          }
        }
  }
}

template <int TOK, PassAct ACT, bool IS_DOWN, int MT, int NT, int WM, int NS, int SU, int MINB, bool ACT8>
void launch_q8_pass_cfg(const int8_t* xa, const float* xs, const ExpertMat& W, int N_work, int I_or_H, int K,
                        const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                        const Launch& L, int8_t* oq, float* os, const ExpertGroupTable* gt) {
  constexpr int BM = 16 * MT * WM, BN = 8 * NT, NTH = 32 * WM, COLS = ACT == PassAct::glu ? BM / 2 : BM;
  constexpr int RED = kAct8Red<ACT8, ACT == PassAct::glu ? MT : 2 * MT, WM, BN>, ACTB = ACT8 ? MT * NT * 2 * NTH : 1;
  static_assert(BN == TOK, "a block's rows: its task's");
  using S_t = Q8PassSmem<BM, BN, NS, SU, RED, ACTB>;
  auto* kernel = k_moe_mxfp4_q8_pass<ACT, IS_DOWN, MT, NT, WM, NS, SU, MINB, ACT8>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("moe_mxfp4_q8_pass: the device refused its shared memory");
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  launch_dependent_smem(kernel, dim3(ceil_div(N_work, COLS), max_tiles), dim3(NTH), sizeof(S_t), L, xa, xs,
                        W.blk.data, W.blk.scales, W.rs, W.N, I_or_H, K, sc.tasks, sc.n_tasks, sc.pairs, top_k, mact,
                        out, ld_out, oq, os, gt_val);
}

// The shapes by the rows a task, the fastest of a sweep on an RTX PRO 6000 at gpt-oss-20b's experts: 128 rows, gate|up
// 4 warps of 32 weight rows x 128 rows, stages of 2 units, two blocks an SM; down 8 warps of 32 x 128, one block an
// SM; 64: gate|up 4 warps of 32 x 64, stages of 4, two blocks an SM; down 8 warps of 16 x 64, stages of 8; 32: 8 warps
// of 16 x 32, stages of 8.  The gate|up kernels that write float32 (unfused, or fused where the down GEMM is not on
// these kernels) have 32 and 64-row tasks alone (moe_mxfp4_q8_pass_rows).
//
// No other shape is faster at every length on an L40S, an L4 and an RTX PRO 6000 Server (Modal, driver 620.70.06,
// gpt-oss-20b's prefill, flyx bench --activations q8 -n 1 --no-spec at 25 lengths of 256 to 4,096 tokens, 3 runs each,
// one kernel's shape changed at a time; over the lengths in all the best other shape 1.2%, 0.8% and 0.1% faster, each
// within the runs' spread): the 64-row gate|up on the down's shape (8 warps of 16 x 64, stages of 8) is 2.8-7.9% faster
// on the L40S at 384 to 640 tokens and 1.1-2.6% on the L4 at 384 to 576, but 5.8-9.4% slower on the RTX PRO 6000 from
// 896 tokens and 0.8-4.1% on the L4 from 832; the 128-row down in stages of 4 units is 2.4-3.6% faster end to end on
// the RTX PRO 6000 from 2,048 tokens and within 2.2% on the L40S and the L4, but 3.0-5.7% slower alone from 256 rows an
// expert (cuda_bench moe_pass q8 32, uniform routing).
template <PassAct ACT, bool IS_DOWN, bool ACT8, int TOK>
void launch_q8_pass(const int8_t* xa, const float* xs, const ExpertMat& W, int N_work, int I_or_H, int K,
                    const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                    const Launch& L, int8_t* oq, float* os, const ExpertGroupTable* gt) {
  if constexpr (TOK == 32)
    launch_q8_pass_cfg<TOK, ACT, IS_DOWN, 1, 4, 8, 2, 8, 1, ACT8>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles,
                                                                  top_k, mact, out, ld_out, L, oq, os, gt);
  else if constexpr (TOK == 64 && IS_DOWN)
    launch_q8_pass_cfg<TOK, ACT, IS_DOWN, 1, 8, 8, 2, 8, 1, ACT8>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles,
                                                                  top_k, mact, out, ld_out, L, oq, os, gt);
  else if constexpr (TOK == 64)
    launch_q8_pass_cfg<TOK, ACT, IS_DOWN, 2, 8, 4, 2, 4, 2, ACT8>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles,
                                                                  top_k, mact, out, ld_out, L, oq, os, gt);
  else if constexpr (IS_DOWN)
    launch_q8_pass_cfg<TOK, ACT, IS_DOWN, 2, 16, 8, 2, 2, 1, ACT8>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles,
                                                                   top_k, mact, out, ld_out, L, oq, os, gt);
  else
    launch_q8_pass_cfg<TOK, ACT, IS_DOWN, 2, 16, 4, 2, 2, 2, ACT8>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles,
                                                                   top_k, mact, out, ld_out, L, oq, os, gt);
}

}  // namespace

// The rows a task by the rows an expert averages: 32 up to 44, 64 up to 256, 128 past; a gate|up pass writing float32
// 32 up to 52, 64 past.  From gate|up + down on an RTX PRO 6000 at gpt-oss-20b's experts with its router's choices on
// real prompts of 1K to 16K tokens (passes of their first and of their last rows): each size the faster at every pass
// but at 40 and 224 rows an expert, where the passes are split between the two sizes.  64 rows up to 256 an expert from
// gpt-oss-20b's prefill end to end (flyx bench --activations q8 -n 1 --no-spec, driver 620.70.06, the settings
// alternating, ms with 128 / 64 rows a task, 5 runs): 1,984 tokens (248 rows an expert) RTX PRO 6000 51.3 / 48.8, L40S
// 86.8 / 83.9, L4 304.3 / 307.3 (within its runs' spread); 2,048 tokens (256) 52.0 / 49.9, 87.4 / 85.6, 322.6 / 322.3;
// two RTX 5090s (drivers 620.70.06 and 595.112.07, lp.jsonl's 4K-token prompt cut, 4 runs) 55.9 / 56.3 and 55.1 / 54.8
// at 2,048 tokens, 128 the faster from 288 rows (2,304 tokens: 61.3 / 62.2 and 60.3 / 60.7), as on the L4 (2,304 tokens
// 2.2% slower with 64 to 288 rows).  The split at 44 the RTX PRO 6000's: an L40S takes 32 rows faster up to 52 an
// expert (384 tokens 29.6 ms with 32 against 30.6 with 64, 416 31.8 against 32.7), an L4 64 from 40 (320 tokens 83.8
// with 64 against 86.5 with 32, 352 86.6 against 90.2), the RTX 5090s within 0.8% at 44 (352 tokens 16.58 / 16.49 and
// 16.25 / 16.13 with 32 / 64; uniform routing, cuda_bench moe_pass q8 32 N, us, 463 / 462 and 455 / 456, 64 the faster
// from 48).  The gate|up kernels writing float32 the same way: 32 rows a task the faster at every pass up to 48 rows an
// expert, 64 from 64 (at 56 the unfused kernel's passes split; an L40S's fused ones at 56 2.4% faster with 32, at 64
// 1.9% slower; option fusion=0 on the RTX 5090s 18.46 ms with 32 against 18.72 with 64 at 52 rows, 56 within 1% either
// way).  At 256 rows an expert again (2,048 tokens, 128 / 64 rows a task, 3 or 4 runs): RTX PRO 6000 54.45 / 52.06 ms,
// L40S 86.30 / 84.46, L4 290.29 / 293.76 (within its runs' spread), an RTX 5090 (driver 595.112.07) 55.85 / 56.03 and
// 55.43 / 56.28, under a kernel trace 55.07 / 55.97 with the kernels' summed time 57.23 / 57.13 ms (their overlap 0.9
// ms less).  Every shape gives the same bits.
int moe_mxfp4_q8_pass_rows(int pairs, int n_experts, bool f32_gate_up) {
  if (f32_gate_up) return pairs <= 52 * n_experts ? 32 : 64;
  return pairs <= 44 * n_experts ? 32 : pairs <= 256 * n_experts ? 64 : 128;
}

void moe_mxfp4_q8_pass(bool fuse_act, bool is_down, int tok, const int8_t* xa, const float* xs, const ExpertMat& W,
                       int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact,
                       float* out, int ld_out, const Launch& L, int8_t* oq, float* os, const ExpertGroupTable* gt) {
  if (tok != 32 && tok != 64 && tok != 128)
    throw std::runtime_error("moe_mxfp4_q8_pass: tasks of 32, 64 or 128 rows");
  if ((oq || os) && (!fuse_act || is_down || !oq || !os || I_or_H % 32))
    throw std::runtime_error("moe_mxfp4_q8_pass: the down GEMM's inputs from gate|up with its activation alone");
  const bool gateless = fuse_act && mact.kind == FLYX_MOE_RELU2;
  if (gateless && (is_down || !oq || W.N != I_or_H || mact.bias))
    throw std::runtime_error("moe_mxfp4_q8_pass: a gateless expert's activation staged for the down GEMM alone, of its "
                             "up rows without biases");
  if (!is_down && !oq && tok == 128)
    throw std::runtime_error("moe_mxfp4_q8_pass: a gate|up pass writing float32 takes tasks of 32 or 64 rows");
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_mxfp4_q8_pass: invalid ExpertGroupTable");
  // the copies' offsets in 32 bits: the experts' units, the staged rows' values (and a row past nb, ~0u), which a
  // load holds the model to (kernel_limits)
  if (!moe_mxfp4_pass_offsets_fit(gt ? gt->group_experts : W.n_experts, W.N, K, sc.chunk_rows, sc.max_top_k))
    throw std::logic_error("moe_mxfp4_q8_pass: offsets past 32 bits, which a load refuses (kernel_limits)");
  auto go = [&](auto tc) {
    constexpr int T = decltype(tc)::value;
    if (is_down)
      launch_q8_pass<PassAct::none, true, false, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                    ld_out, L, nullptr, nullptr, gt);
    else if (gateless)
      launch_q8_pass<PassAct::relu2, false, true, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                     ld_out, L, oq, os, gt);
    else if (oq)  // the staged epilogue's own kernel
      launch_q8_pass<PassAct::glu, false, true, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                   ld_out, L, oq, os, gt);
    else if constexpr (T != 128) {
      if (fuse_act)
        launch_q8_pass<PassAct::glu, false, false, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                      ld_out, L, nullptr, nullptr, gt);
      else
        launch_q8_pass<PassAct::none, false, false, T>(xa, xs, W, N_work, I_or_H, K, sc, max_tiles, top_k, mact, out,
                                                       ld_out, L, nullptr, nullptr, gt);
    }
  };
  if (tok == 128) go(std::integral_constant<int, 128>{});
  else if (tok == 64) go(std::integral_constant<int, 64>{});
  else go(std::integral_constant<int, 32>{});
}

}  // namespace flyx::cuda
