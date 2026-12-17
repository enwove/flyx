// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 experts in prompt passes of more than 16 rows with NVFP4 inputs (option moe_nvfp4=2) on the block-scaled FP4
// tensor cores of sm_120a: mma.sync m16n8k64 kind::mxf4nvf4, a ue4m3 scale per 16 values of A and of B, float32
// accumulation.  Built for sm_120a only (flyx_cuda_sm120a); other devices keep bf16 inputs (moe.cu, moe_nvfp4=1).
//
// The tiles follow gemm_w4a4.cu's (swizzled 64-byte rows through cp.async, ldmatrix operands, scale registers per
// 64-value step), over a task's routed rows of one expert (moe.cu's group_tasks).  The inputs' two FP4 terms, and a
// weight fragment taking both into one float32 chain, are Basalt's (src/prefill/moe_fp4.cu, MIT, Copyright (c) 2026
// Jesús Gulfo): a row rounded to NVFP4, then what that leaves rounded again under the same row scale.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBN = 256;                  // weight rows a block: 8 consumer warps (64x256: 1x8, 128x256: 2x4)
constexpr int kConsumerWarps = 8;
constexpr int kProducerThreads = 128;     // one producer warpgroup (setmaxnreg 48 -> consumers 224; 128*48+256*224=63488)
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kKB = 64;                   // bytes of K a row and stage: 128 values, two 64-value MMA steps

struct EmptyArg {};
template <bool Enabled, typename T>
using OptArg = std::conditional_t<Enabled, T, EmptyArg>;
template <bool Enabled, typename T>
OptArg<Enabled, T> opt_arg(const T& v) {
  if constexpr (Enabled) return v;
  else return EmptyArg{};
}

constexpr int kOut16PadCols = kBN + 8;  // +8 halfs (16 B = 4 banks) eliminates bank conflicts on SMEM epilogue writes

template <int TERMS, int M_ROWS>
struct Smem {
  // One term moves half the A bytes a stage, which buys a stage more in the same 99 KB.
  static constexpr int kStages = (TERMS == 1) ? ((M_ROWS >= 128) ? 3 : 4) : ((M_ROWS >= 128) ? 2 : 3);
  alignas(16) uint8_t a[kStages][TERMS][M_ROWS][kKB];
  alignas(16) uint8_t b[kStages][kBN][kKB];
  alignas(16) uint8_t sa[kStages][TERMS][M_ROWS][kKB / 8];
  alignas(16) uint8_t sb[kStages][kBN][kKB / 8];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  int pid[M_ROWS];
  int row[M_ROWS];  // the planes' row of each (-1: none)
  // CTA-uniform grouped-expert lookup (populated by tid == 0 only when GROUPED == true; consumed by producer only).
  const uint8_t* g_q;
  const uint8_t* g_s;
  // SEP_UP: the separately stored up experts' group (populated by tid == 0 with the gate's).
  const uint8_t* g_q_up;
  const uint8_t* g_s_up;
  // CTA-uniform scalar expert scales cached once by tid == 0 so consumer keeps no RS/gt pointers live.
  float g_rs_val;
  float g_rs_up_val;
  int g_e;
};

__device__ __forceinline__ uint32_t saddr_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16_l2(void* smem, const void* gmem, bool pred) {
  const uint32_t s = saddr_u32(smem);
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(pred ? 16 : 0));
}
// Streaming L2 policy for weights read once per pass (evict first, so A and the down pairs stay warm in L2).
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16_evict_first(void* smem, const void* gmem, bool pred, uint64_t pol) {
  const uint32_t s = saddr_u32(smem);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(s), "l"(gmem),
               "r"(pred ? 16 : 0), "l"(pol));
}
__device__ __forceinline__ void cp_async8_evict_first(void* smem, const void* gmem, bool pred, uint64_t pol) {
  const uint32_t s = saddr_u32(smem);
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(s), "l"(gmem),
               "r"(pred ? 8 : 0), "l"(pol));
}
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n.reg .pred done;\nwait_loop_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
      "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n" ::"r"(saddr_u32(b)),
      "r"(phase), "r"(0x989680u)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_copies(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(saddr_u32(b)) : "memory");
}

template <int N, class F>
__device__ __forceinline__ void with_slices(int live, F&& f) {
  if (live >= N) f(std::integral_constant<int, N>{});
  else if constexpr (N > 1) with_slices<N - 1>(live, f);
}

// The 16-byte chunk c of tile row r at chunk c ^ ((r >> 1) & 3): the 8 rows an ldmatrix phase reads hit 8 bank groups.
__device__ __forceinline__ int swz(int r, int c) { return (c ^ ((r >> 1) & 3)) << 4; }

__device__ __forceinline__ float e2m1_value(uint8_t c) {
  constexpr float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float m = kMag[c & 7];
  return (c & 8) ? -m : m;
}

// One row a warp: the row scale gs = 6 * 448 / max|x|, then per 16 values the e4m3 scale and the
// nearest e2m1 codes of x gs / scale (quantize_rows_nvfp4's first term, bit for bit); TERMS 2: the rest x gs - c scale
// in float32, its own e4m3 scale (largest |rest| / 6) and nearest codes.  Planes: codes [TERMS][rows][K/2], scales
// [TERMS][rows][K/16], inv [rows] = 1 / gs.
template <int TERMS>
__global__ void __launch_bounds__(128) k_moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                                                     uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int lane = threadIdx.x & 31, r = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);  // a warp a row
  if (r >= rows) return;
  const float* xr = x + size_t(r) * ldx;
  const bool vec = (reinterpret_cast<uintptr_t>(xr) & 15) == 0;
  float amax = 0.f;
  if (vec) {
    for (int i = lane; i < K / 4; i += 32) {
      const float4 f = reinterpret_cast<const float4*>(xr)[i];
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
  } else {
    for (int i = lane; i < K; i += 32) amax = fmaxf(amax, fabsf(xr[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
  if (lane == 0) inv[r] = __fdiv_rn(1.f, gs);
  for (int b = lane; b < K / 16; b += 32) {
    float v[16], bmax = 0.f;
    if (vec) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 f = *reinterpret_cast<const float4*>(xr + 16 * b + 4 * c);
        v[4 * c] = f.x, v[4 * c + 1] = f.y, v[4 * c + 2] = f.z, v[4 * c + 3] = f.w;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 16; ++e) v[e] = xr[16 * b + e];
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) bmax = fmaxf(bmax, fabsf(v[e]));
    const uint8_t sc = nvfp4_block_scale(bmax, gs);
    const float sv = e4m3_to_float(sc), f = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
    uint8_t c1[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) c1[e] = e2m1_nearest(__fmul_rn(v[e], f));
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) lo |= uint32_t(c1[e]) << (4 * e), hi |= uint32_t(c1[8 + e]) << (4 * e);
    *reinterpret_cast<uint2*>(q + size_t(r) * (K / 2) + 8 * b) = make_uint2(lo, hi);
    s[size_t(r) * (K / 16) + b] = sc;
    if constexpr (TERMS == 2) {
      float rest[16], rmax = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        rest[e] = __fsub_rn(__fmul_rn(v[e], gs), __fmul_rn(e2m1_value(c1[e]), sv));
        rmax = fmaxf(rmax, fabsf(rest[e]));
      }
      const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
      const float sv2 = e4m3_to_float(sc2), f2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
      uint32_t lo2 = 0, hi2 = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        lo2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[e], f2))) << (4 * e);
        hi2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[8 + e], f2))) << (4 * e);
      }
      *reinterpret_cast<uint2*>(q + (size_t(rows) + r) * (K / 2) + 8 * b) = make_uint2(lo2, hi2);
      s[(size_t(rows) + r) * (K / 16) + b] = sc2;
    }
  }
}

// A task's up to 64 routed rows of one expert against 256 weight rows (8 warps of 32; PAIRED: the block's 128 gate
// rows and the same 128 up rows, 16 of each a warp, so 128 outputs), K in stages of 128 values.  Every output adds
// its 64-value steps in ascending K, each step the first term's product then the second's, into one float32 sum;
// then the expert's and the row's scales.  A row's bits depend on its inputs, the weights and K only (numerics
// classes R and K).  Rows: the planes' row of a pair (gate|up: its token row, down: the
// pair).  K % 128 == 0.
// OUT16 (down, option moe_pairs_f16): the pairs in binary16 at out (MoeScratch::down16), each rounded once and
// streamed in 128-bit coalesced bursts (st.global.cs.v4.u32) via the K-loop's shared memory after the final stage.
// FUSE (PAIRED): apply activation in registers instead of writing raw gate|up.  MACT: the fused activation mact's
// (moe_act_of: gpt-oss's or GELU's).  Unused optional arguments (mact, gt, gt_up) collapse to EmptyArg so they cost
// zero parameter space or register pressure on instances that do not read them.  PAIRED && FUSE stages the activated
// block in the freed K-loop shared memory (float32 or, with ACT_BF16, bf16) and streams it in coalesced 128-bit
// bursts after two consumer barriers; ACT_BF16 writes [pairs][ld_out] bf16 into out at half the bytes.
// SEP_UP (PAIRED, FUSE, GROUPED): separately stored gate and up experts ([E, I, K] each, N_exp == I_or_H): the block's
// 128 gate rows from gt's planes and its 128 up rows from gt_up's, each with its own expert scale, so an output's bits
// are those of the gate and up GEMMs run apart (non-paired instances) then moe_act_rows.
template <int TERMS, bool PAIRED, bool OUT16 = false, bool MACT = false, bool GROUPED = false,
          int M_ROWS = kMoeA4Rows, bool SEP_UP = false, bool FUSE = PAIRED, bool ACT_BF16 = false>
__global__ void __launch_bounds__(kThreads, 1)
    k_moe_w4a4_tiles(const uint8_t* Aq, const uint8_t* As, const float* Ar, int a_rows,
                     const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, const float* __restrict__ RS,
                     int N_exp, int I_or_H, int K, const MoeTask* tasks, const int* n_tasks, const int* pairs,
                     int pairs_a_row, float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out,
                     OptArg<MACT, MoeAct> mact, OptArg<GROUPED, ExpertGroupTable> gt,
                     OptArg<SEP_UP, ExpertGroupTable> gt_up) {
  static_assert(!MACT || (PAIRED && FUSE && !OUT16));
  static_assert(!SEP_UP || (PAIRED && FUSE && GROUPED && !OUT16));
  static_assert(!FUSE || PAIRED);
  static_assert(!ACT_BF16 || (PAIRED && FUSE && !OUT16));
  static_assert(M_ROWS == 64 || M_ROWS == 128);
  using SmemT = Smem<TERMS, M_ROWS>;
  static_assert(!OUT16 || offsetof(SmemT, full) >= size_t(M_ROWS) * kOut16PadCols * sizeof(__half));
  constexpr int kEpiFp32Cols = kBN / 2 + 4;  // PAIRED FUSE float32 staging row: 128 outputs + 4 floats (16 B) pad
  constexpr int kEpiBf16Cols = kBN / 2 + 8;  // PAIRED FUSE bf16 staging row: 128 outputs + 8 bf16 (16 B) pad
  static_assert(!(PAIRED && FUSE) || offsetof(SmemT, full) >= size_t(M_ROWS) * kEpiFp32Cols * sizeof(float));
  static_assert(!(PAIRED && FUSE && ACT_BF16) ||
                offsetof(SmemT, full) >= size_t(M_ROWS) * kEpiBf16Cols * sizeof(bf16));
  constexpr int kStages = Smem<TERMS, M_ROWS>::kStages;
  constexpr int kWM = (M_ROWS >= 128) ? 2 : 1;
  constexpr int kWN = kConsumerWarps / kWM;
  constexpr int kWarpN = kBN / kWN;           // 32 for 64x256, 64 for 128x256
  constexpr int kNT = kWarpN / 8;             // 4 for 64x256, 8 for 128x256
  constexpr int kBPairs = kNT / 2;            // 2 for 64x256, 4 for 128x256
  constexpr int kARowsPerTid = M_ROWS / 32;   // 2 for 64x256, 4 for 128x256

  pdl_trigger();
  pdl_wait();  // the planes, the experts and the tasks: the kernels before
  const int task = int(blockIdx.y);
  if (task >= *n_tasks) return;  // dead CTA: no shared-memory or mbarrier set-up before the early exit
  const MoeTask tk = tasks[task];
  const int e = tk.expert, nb = tk.nb;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem<TERMS, M_ROWS>*>(smem_raw);
  const int tid = int(threadIdx.x);
  if (tid < M_ROWS) {
    const int pid = tid < nb ? pairs[tk.p0 + tid] : -1;
    sm.pid[tid] = pid;
    sm.row[tid] = pid < 0 ? -1 : pid / pairs_a_row;
  }
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&sm.full[s], kProducerThreads);
      mbar_init(&sm.empty[s], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (GROUPED) {
      const int grp = e / gt.group_experts;
      const int local_e = e - grp * gt.group_experts;
      const uint8_t* base = gt.group_base[grp];
      sm.g_q = base + gt.data_off;
      sm.g_s = base + gt.scales_off;
      sm.g_rs_val = gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off)[local_e] : 1.f;
      sm.g_e = local_e;
      if constexpr (SEP_UP) {
        const uint8_t* base_up = gt_up.group_base[grp];
        sm.g_q_up = base_up + gt_up.data_off;
        sm.g_s_up = base_up + gt_up.scales_off;
        sm.g_rs_up_val = gt_up.has_rs ? reinterpret_cast<const float*>(base_up + gt_up.rs_off)[local_e] : 1.f;
      }
    } else {
      sm.g_rs_val = RS ? RS[e] : 1.f;
    }
  }
  __syncthreads();

  const int N_work = PAIRED ? I_or_H : N_exp;
  const int n0 = int(blockIdx.x) * (PAIRED ? kBN / 2 : kBN);
  const int RB = K / 2, KS = K / 16, ktiles = K / (2 * kKB);

  // Producer warpgroup (tid 0..127, 48 regs/thread): feeds the mbarrier ring via non-blocking
  // cp.async.mbarrier.arrive with hoisted per-row A and per-column B indices so all kStages stay in flight.
  if (tid < kProducerThreads) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
    const uint8_t* pQ = GROUPED ? sm.g_q : Q;
    const uint8_t* pS = GROUPED ? sm.g_s : S;
    const int we = GROUPED ? sm.g_e : e;
    const size_t plane_q = size_t(a_rows) * RB, plane_s = size_t(a_rows) * KS;
    const uint64_t b_pol = l2_evict_first_policy();

    const int r0 = tid >> 2, c = tid & 3;  // 32 rows x 4 coalesced 16B chunks = 128 threads
    // Every wave r0 + k*32 shares the exact same swizzle offset because ((k*32) >> 1) & 3 == 0.
    const int sw = swz(r0, c);
    const int sa_r = tid < M_ROWS ? tid : 0;
    const int sa_ar = tid < M_ROWS ? sm.row[sa_r] : -1;
    const uint8_t* as_ptr = sa_ar >= 0 ? (As + size_t(sa_ar) * KS) : nullptr;

    int a_ar[kARowsPerTid];
#pragma unroll
    for (int j = 0; j < kARowsPerTid; ++j) a_ar[j] = sm.row[r0 + j * 32];

    const uint8_t* Q_exp = pQ + size_t(we) * size_t(N_exp) * RB;
    const uint8_t* S_exp = pS + size_t(we) * size_t(N_exp) * KS;
    // Rows br >= kBN / 2 (i >= 4 below, sb_br1): the up half.  SEP_UP: from the up experts' own planes, at the same
    // column as the gate's; else from the packed gate|up at I_or_H past it.
    const uint8_t* Q_up_exp = Q_exp;
    const uint8_t* S_up_exp = S_exp;
    const uint8_t* Q_up = pQ;
    const uint8_t* S_up = pS;
    if constexpr (SEP_UP) {
      Q_up = sm.g_q_up;
      S_up = sm.g_s_up;
      Q_up_exp = Q_up + size_t(we) * size_t(N_exp) * RB;
      S_up_exp = S_up + size_t(we) * size_t(N_exp) * KS;
    }
    constexpr int kUpOff = SEP_UP ? 0 : 1;  // the up half's column: I_or_H past the gate's in packed gate|up alone

    int b_col[8];
    uint32_t b_ok_mask = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int br = r0 + i * 32;  // r0 < 32: i < 4 is br < kBN / 2 (gate), i >= 4 is br >= kBN / 2 (up)
      const int oc = n0 + (PAIRED ? (br & (kBN / 2 - 1)) : br);
      const int col = PAIRED && br >= kBN / 2 ? kUpOff * I_or_H + oc : oc;
      const bool ok = oc < N_work && col < N_exp;
      b_col[i] = ok ? col : 0;
      if (ok) b_ok_mask |= (1u << i);
    }

    const int sb_br0 = tid, sb_br1 = tid + 128;
    const int sb_oc0 = n0 + (PAIRED ? (sb_br0 & (kBN / 2 - 1)) : sb_br0);
    const int sb_col0 = PAIRED && sb_br0 >= kBN / 2 ? I_or_H + sb_oc0 : sb_oc0;
    const bool sb_ok0 = sb_oc0 < N_work && sb_col0 < N_exp;
    const uint8_t* sb_ptr0 = sb_ok0 ? (S_exp + size_t(sb_col0) * KS) : pS;

    // sb_br1 = tid + 128 >= kBN / 2: the up half when PAIRED
    const int sb_oc1 = n0 + (PAIRED ? (sb_br1 & (kBN / 2 - 1)) : sb_br1);
    const int sb_col1 = PAIRED && sb_br1 >= kBN / 2 ? kUpOff * I_or_H + sb_oc1 : sb_oc1;
    const bool sb_ok1 = sb_oc1 < N_work && sb_col1 < N_exp;
    const uint8_t* sb_ptr1 = sb_ok1 ? ((PAIRED ? S_up_exp : S_exp) + size_t(sb_col1) * KS) : (PAIRED ? S_up : pS);

#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
      const int st = kt % kStages;
      const uint32_t empty_phase = 1u ^ ((uint32_t(kt) / kStages) & 1u);
      mbar_wait(&sm.empty[st], empty_phase);

      const size_t k_off = size_t(kt) * kKB + size_t(16 * c);
      const size_t ks_off = size_t(kt) * (kKB / 8);
#pragma unroll
      for (int j = 0; j < kARowsPerTid; ++j) {
        const int r = r0 + j * 32;
        const int ar = a_ar[j];
        const uint8_t* a_base = ar >= 0 ? (Aq + size_t(ar) * RB + k_off) : Aq;
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {
          cp_async16_l2(&sm.a[st][t][r][sw], ar >= 0 ? a_base + size_t(t) * plane_q : Aq, ar >= 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int br = r0 + i * 32;
        const bool ok = (b_ok_mask & (1u << i)) != 0u;
        const bool up = PAIRED && i >= 4;
        const uint8_t* bsrc = ok ? ((up ? Q_up_exp : Q_exp) + size_t(b_col[i]) * RB + k_off) : (up ? Q_up : pQ);
        cp_async16_evict_first(&sm.b[st][br][sw], bsrc, ok, b_pol);
      }
      if (tid < M_ROWS) {
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {
          cp_async8(&sm.sa[st][t][sa_r][0], as_ptr ? as_ptr + size_t(t) * plane_s + ks_off : As, as_ptr != nullptr);
        }
      }
      cp_async8_evict_first(&sm.sb[st][sb_br0][0], sb_ptr0 + ks_off, sb_ok0, b_pol);
      cp_async8_evict_first(&sm.sb[st][sb_br1][0], sb_ptr1 + ks_off, sb_ok1, b_pol);

      mbar_arrive_copies(&sm.full[st]);
    }
    return;
  }

  // Consumer warps (8 warps = 256 threads, 224 regs/thread): double-buffered ldmatrix + back-to-back MMA.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" ::: "memory");
  const int ctid = tid - kProducerThreads;
  const int lane = ctid & 31, warp = ctid >> 5, g = lane >> 2, t4 = lane & 3;
  const int wm = warp / kWN, wn = warp - wm * kWN;
  const int m_base = wm * 64;
  const int w0 = PAIRED ? (kWarpN / 2) * wn : kWarpN * wn;
  const bool live = n0 + w0 < N_work;
  const int rem_rows = nb - m_base;
  const int slices = rem_rows > 0 ? min(4, (rem_rows + 15) >> 4) : 0;

  // Cooperative 128-bit streaming drain of the OUT16 shared-memory epilogue buffer (all 8 consumer warps).
  auto drain_out16 = [&]() {
    const __half (*sm_out)[kOut16PadCols] = reinterpret_cast<const __half (*)[kOut16PadCols]>(smem_raw);
    const bool vec16 = ((ld_out & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);
    for (int r = warp; r < nb; r += kConsumerWarps) {
      const int col = lane * 8;
      if (n0 + col >= N_work) continue;
      __half* dst = reinterpret_cast<__half*>(out) + size_t(sm.pid[r]) * ld_out + n0 + col;
      if (vec16 && n0 + col + 7 < N_work) {
        st_cs_u4(reinterpret_cast<uint4*>(dst), *reinterpret_cast<const uint4*>(&sm_out[r][col]));
      } else {
        const int rem = min(8, N_work - (n0 + col));
        for (int j = 0; j < rem; ++j) dst[j] = sm_out[r][col + j];
      }
    }
  };
  // Cooperative 512 B/row streaming drain of a PAIRED && FUSE float32 epilogue buffer: a warp a row, all 32 lanes a
  // 16-byte store (4 floats).
  auto drain_fused_f32 = [&]() {
    const float (*sm_out)[kEpiFp32Cols] = reinterpret_cast<const float (*)[kEpiFp32Cols]>(smem_raw);
    const bool vec16 = ((ld_out & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);
    for (int r = warp; r < nb; r += kConsumerWarps) {
      const int col = lane * 4;
      if (n0 + col >= N_work) continue;
      float* dst = out + size_t(sm.pid[r]) * ld_out + n0 + col;
      if (vec16 && n0 + col + 3 < N_work) {
        st_cs_u4(reinterpret_cast<uint4*>(dst), *reinterpret_cast<const uint4*>(&sm_out[r][col]));
      } else {
        const int rem = min(4, N_work - (n0 + col));
        for (int j = 0; j < rem; ++j) dst[j] = sm_out[r][col + j];
      }
    }
  };
  // Cooperative 256 B/row streaming drain of a PAIRED && FUSE bf16 epilogue buffer: 16 lanes a row (8 bf16 = 16 bytes a
  // lane), two rows a warp a step.
  auto drain_fused_bf16 = [&]() {
    const bf16 (*sm_out)[kEpiBf16Cols] = reinterpret_cast<const bf16 (*)[kEpiBf16Cols]>(smem_raw);
    const bool vec16 = ((ld_out & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);
    const int half = lane >> 4, ch = lane & 15, col = ch * 8;
    for (int r0 = warp * 2; r0 < nb; r0 += kConsumerWarps * 2) {
      const int r = r0 + half;
      if (r >= nb || n0 + col >= N_work) continue;
      bf16* dst = reinterpret_cast<bf16*>(out) + size_t(sm.pid[r]) * ld_out + n0 + col;
      if (vec16 && n0 + col + 7 < N_work) {
        st_cs_u4(reinterpret_cast<uint4*>(dst), *reinterpret_cast<const uint4*>(&sm_out[r][col]));
      } else {
        const int rem = min(8, N_work - (n0 + col));
        for (int j = 0; j < rem; ++j) dst[j] = sm_out[r][col + j];
      }
    }
  };

  if (!live || slices <= 0) {
#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
      const int st = kt % kStages;
      mbar_wait(&sm.full[st], (uint32_t(kt) / kStages) & 1u);
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[st]);
    }
    // Participate in both consumer barriers so all 8 warps safely reuse smem_raw and cooperatively stream the rows.
    if constexpr (OUT16) {
      asm volatile("bar.sync 1, 256;" ::: "memory");
      asm volatile("bar.sync 1, 256;" ::: "memory");
      drain_out16();
    } else if constexpr (PAIRED && FUSE) {
      asm volatile("bar.sync 1, 256;" ::: "memory");
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if constexpr (ACT_BF16) drain_fused_bf16();
      else drain_fused_f32();
    }
    return;
  }

  float acc[4][kNT][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int i = 0; i < kNT; ++i) acc[mi][i][0] = acc[mi][i][1] = acc[mi][i][2] = acc[mi][i][3] = 0.f;
  int bt[kBPairs];
#pragma unroll
  for (int p = 0; p < kBPairs; ++p) {
    if constexpr (PAIRED) {
      constexpr int half_p = kBPairs / 2;
      bt[p] = (p < half_p) ? (w0 + 16 * p) : (kBN / 2 + w0 + 16 * (p - half_p));
    } else {
      bt[p] = w0 + 16 * p;
    }
  }

  const auto consume = [&](const auto live_slices) {
    constexpr int kLive = decltype(live_slices)::value;
#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
      const int st = kt % kStages;
      mbar_wait(&sm.full[st], (uint32_t(kt) / kStages) & 1u);
#pragma unroll
      for (int ks = 0; ks < kKB / 32; ++ks) {  // the stage's 64-value steps, in ascending K order
        uint32_t bf[kNT][2], sfb[kNT];
#pragma unroll
        for (int p = 0; p < kBPairs; ++p) {
          const int r = bt[p] + (lane & 7) + 8 * (lane >> 4), c = 2 * ks + ((lane >> 3) & 1);
          uint32_t b4[4];
          ldmatrix_x4(b4, &sm.b[st][r][swz(r, c)]);
          bf[2 * p][0] = b4[0], bf[2 * p][1] = b4[1], bf[2 * p + 1][0] = b4[2], bf[2 * p + 1][1] = b4[3];
        }
#pragma unroll
        for (int i = 0; i < kNT; ++i)
          sfb[i] = *reinterpret_cast<const uint32_t*>(&sm.sb[st][bt[i >> 1] + 8 * (i & 1) + g][4 * ks]);

        if constexpr (M_ROWS >= 128) {
          // 128-row tile: one A fragment live at a time (no double buffer: no local-memory spills with 4x8 accumulators).
#pragma unroll
          for (int mi = 0; mi < kLive; ++mi) {
            uint32_t af[TERMS][4], sfa[TERMS];
#pragma unroll
            for (int t = 0; t < TERMS; ++t) {
              const int r = m_base + mi * 16 + (lane & 15), c = 2 * ks + (lane >> 4);
              ldmatrix_x4(af[t], &sm.a[st][t][r][swz(r, c)]);
              sfa[t] = *reinterpret_cast<const uint32_t*>(
                  &sm.sa[st][t][m_base + mi * 16 + g + 8 * (lane & 1)][4 * ks]);
            }
#pragma unroll
            for (int t = 0; t < TERMS; ++t)
#pragma unroll
              for (int i = 0; i < kNT; ++i) mma_fp4(acc[mi][i], af[t], bf[i], sfa[t], sfb[i]);
          }
        } else {
          // 64-row tile: double-buffered A fragments overlap the next slice's load with this slice's MMAs.
          uint32_t af[2][TERMS][4], sfa[2][TERMS];
          auto load_a = [&](int mi, int slot) {
#pragma unroll
            for (int t = 0; t < TERMS; ++t) {
              const int r = m_base + mi * 16 + (lane & 15), c = 2 * ks + (lane >> 4);
              ldmatrix_x4(af[slot][t], &sm.a[st][t][r][swz(r, c)]);
              sfa[slot][t] = *reinterpret_cast<const uint32_t*>(
                  &sm.sa[st][t][m_base + mi * 16 + g + 8 * (lane & 1)][4 * ks]);
            }
          };
          load_a(0, 0);
#pragma unroll
          for (int mi = 0; mi < kLive; ++mi) {
            const int cur = mi & 1;
            if (mi + 1 < kLive) load_a(mi + 1, cur ^ 1);
#pragma unroll
            for (int t = 0; t < TERMS; ++t)
#pragma unroll
              for (int i = 0; i < kNT; ++i) mma_fp4(acc[mi][i], af[cur][t], bf[i], sfa[cur][t], sfb[i]);
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[st]);
    }
  };
  with_slices<4>(slices, consume);

  const float rs = sm.g_rs_val;
  if constexpr (OUT16) {
    // Stage rounded binary16 outputs into the freed K-loop shared memory so each warp streams 512 B/row coalesced.
    asm volatile("bar.sync 1, 256;" ::: "memory");
    __half (*sm_out)[kOut16PadCols] = reinterpret_cast<__half (*)[kOut16PadCols]>(smem_raw);
    auto clamp_f16 = [](float x) { return isfinite(x) ? fminf(fmaxf(x, -65504.f), 65504.f) : x; };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= slices) break;
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = m_base + mi * 16 + g + 8 * hr;
        if (r >= nb) continue;
        const float ar = Ar[sm.row[r]];
#pragma unroll
        for (int i = 0; i < kNT; ++i) {
          const int lc = w0 + 8 * i + 2 * t4;
          const int col0 = n0 + lc;
          if (col0 >= N_work) continue;
          const float v0 = acc[mi][i][2 * hr] * rs * ar;
          if (col0 + 1 < N_work) {
            const float v1 = acc[mi][i][2 * hr + 1] * rs * ar;
            *reinterpret_cast<__half2*>(&sm_out[r][lc]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          } else {
            sm_out[r][lc] = __float2half_rn(clamp_f16(v0));
          }
        }
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    drain_out16();
    return;
  }

  float rs_u = rs;  // the up half's expert scale
  if constexpr (SEP_UP) rs_u = sm.g_rs_up_val;
  if constexpr (PAIRED && FUSE) {
    // Stage the activated outputs in the freed K-loop shared memory: all 8 consumer warps first finish reading the
    // stages, the live warps stage, then every warp (including early-exit ones) streams the rows coalesced.
    asm volatile("bar.sync 1, 256;" ::: "memory");
    constexpr int kOutCols = kNT / 2;
    if constexpr (ACT_BF16) {
      bf16 (*so)[kEpiBf16Cols] = reinterpret_cast<bf16 (*)[kEpiBf16Cols]>(smem_raw);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= slices) break;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = m_base + mi * 16 + g + 8 * hr;
          if (r >= nb) continue;
          const float ar = Ar[sm.row[r]];
#pragma unroll
          for (int i = 0; i < kOutCols; ++i) {
            const int lc = w0 + 8 * i + 2 * t4;
            const int col0 = n0 + lc;
            if (col0 >= N_work) continue;
            const float v0 = acc[mi][i][2 * hr] * rs * ar;
            const bool has1 = col0 + 1 < N_work;
            const float v1 = has1 ? (acc[mi][i][2 * hr + 1] * rs * ar) : 0.f;
            const float u0 = acc[mi][i + kOutCols][2 * hr] * rs_u * ar;
            const float u1 = has1 ? (acc[mi][i + kOutCols][2 * hr + 1] * rs_u * ar) : 0.f;
            auto act_of = [&](float gv, float uv, int c) {
              if constexpr (MACT) return moe_act_val(mact, gv, uv, e, c, I_or_H);
              else return situ_val(gv, uv, situ_beta, situ_linear_beta);
            };
            const float a0 = act_of(v0, u0, col0);
            if (has1) {
              const __nv_bfloat162 p = __floats2bfloat162_rn(a0, act_of(v1, u1, col0 + 1));
              *reinterpret_cast<__nv_bfloat162*>(&so[r][lc]) = p;
            } else {
              so[r][lc] = __float2bfloat16_rn(a0);
            }
          }
        }
      }
    } else {
      float (*so)[kEpiFp32Cols] = reinterpret_cast<float (*)[kEpiFp32Cols]>(smem_raw);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= slices) break;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = m_base + mi * 16 + g + 8 * hr;
          if (r >= nb) continue;
          const float ar = Ar[sm.row[r]];
#pragma unroll
          for (int i = 0; i < kOutCols; ++i) {
            const int lc = w0 + 8 * i + 2 * t4;
            const int col0 = n0 + lc;
            if (col0 >= N_work) continue;
            const float v0 = acc[mi][i][2 * hr] * rs * ar;
            const bool has1 = col0 + 1 < N_work;
            const float v1 = has1 ? (acc[mi][i][2 * hr + 1] * rs * ar) : 0.f;
            const float u0 = acc[mi][i + kOutCols][2 * hr] * rs_u * ar;
            const float u1 = has1 ? (acc[mi][i + kOutCols][2 * hr + 1] * rs_u * ar) : 0.f;
            auto act_of = [&](float gv, float uv, int c) {
              if constexpr (MACT) return moe_act_val(mact, gv, uv, e, c, I_or_H);
              else return situ_val(gv, uv, situ_beta, situ_linear_beta);
            };
            const float a0 = act_of(v0, u0, col0);
            if (has1) *reinterpret_cast<float2*>(&so[r][lc]) = make_float2(a0, act_of(v1, u1, col0 + 1));
            else so[r][lc] = a0;
          }
        }
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if constexpr (ACT_BF16) drain_fused_bf16();
    else drain_fused_f32();
    return;
  }
  const bool out_f2 = ((ld_out & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= slices) break;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = m_base + mi * 16 + g + 8 * hr;
      if (r >= nb) continue;
      const float ar = Ar[sm.row[r]];
      float* o = out + size_t(sm.pid[r]) * ld_out;
      constexpr int kOutCols = PAIRED ? (kNT / 2) : kNT;
#pragma unroll
      for (int i = 0; i < kOutCols; ++i) {
        const int col0 = n0 + w0 + 8 * i + 2 * t4;
        if (col0 >= N_work) continue;
        const float v0 = acc[mi][i][2 * hr] * rs * ar;
        const bool has1 = col0 + 1 < N_work;
        const float v1 = has1 ? (acc[mi][i][2 * hr + 1] * rs * ar) : 0.f;
        if constexpr (PAIRED) {
          const float u0 = acc[mi][i + kOutCols][2 * hr] * rs_u * ar;
          const float u1 = has1 ? (acc[mi][i + kOutCols][2 * hr + 1] * rs_u * ar) : 0.f;
          if constexpr (FUSE) {
            auto act_of = [&](float gv, float uv, int c) {
              if constexpr (MACT) return moe_act_val(mact, gv, uv, e, c, I_or_H);
              else return situ_val(gv, uv, situ_beta, situ_linear_beta);
            };
            const float a0 = act_of(v0, u0, col0);
            if (has1) {
              const float a1 = act_of(v1, u1, col0 + 1);
              if (out_f2) *reinterpret_cast<float2*>(o + col0) = make_float2(a0, a1);
              else {
                o[col0] = a0;
                o[col0 + 1] = a1;
              }
            } else {
              o[col0] = a0;
            }
          } else {
            if (has1 && out_f2 && ((I_or_H & 1) == 0)) {
              *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
              *reinterpret_cast<float2*>(o + col0 + I_or_H) = make_float2(u0, u1);
            } else {
              o[col0] = v0;
              o[col0 + I_or_H] = u0;
              if (has1) {
                o[col0 + 1] = v1;
                o[col0 + 1 + I_or_H] = u1;
              }
            }
          }
        } else {
          if (has1 && out_f2) {
            *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
          } else {
            o[col0] = v0;
            if (has1) o[col0 + 1] = v1;
          }
        }
      }
    }
  }
}

// Fast single-pass NVFP4 activation quantizer for K <= 2048 (K % 16 == 0): each thread reads its 16 floats once into
// registers, computes block/row amax via warp+block reduction, and uses sm_120a hardware e2m1x2 / f16x2 conversions.
// Canonicalizes -0 nibbles to +0 so every byte is bit-identical to k_moe_quant_a4.
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8_hw(float a0, float a1, float a2, float a3, float a4, float a5,
                                                       float a6, float a7) {
  uint32_t w;
  asm("{ .reg .b8 r0, r1, r2, r3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r3, %8, %7;\n"
      "  mov.b32 %0, {r0, r1, r2, r3}; }\n"
      : "=r"(w)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7));
  // e2m1_nearest maps -0.0 (code 8) to +0.0 (code 0); clear the sign bit of any zero-magnitude nibble.
  const uint32_t nz = (w | (w >> 1) | (w >> 2)) & 0x11111111u;
  return w & ~(0x88888888u & ~(nz << 3));
}

__device__ __forceinline__ void e2m1x8_to_f32x8_hw(uint32_t w, float out[8]) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
  out[4] = f2.x, out[5] = f2.y, out[6] = f3.x, out[7] = f3.y;
}

__device__ __forceinline__ uint16_t f32x4_to_e2m1x4_hw(float a0, float a1, float a2, float a3) {
  uint16_t w;
  asm("{ .reg .b8 r0, r1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r1, %4, %3;\n"
      "  mov.b16 %0, {r0, r1}; }\n"
      : "=h"(w)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  const uint16_t nz = (w | (w >> 1) | (w >> 2)) & 0x1111u;
  return uint16_t(w & ~(0x8888u & ~(nz << 3)));
}

__device__ __forceinline__ void e2m1x4_to_f32x4_hw(uint16_t w, float out[4]) {
  uint32_t h0, h1;
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %2;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1; }\n"
      : "=r"(h0), "=r"(h1)
      : "h"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
}

// Loads four consecutive row values (an alignment-checked 16-byte float4 or 8-byte uint2 of bf16) as float32.
template <typename InT>
__device__ __forceinline__ float4 load_quant4(const InT* row, int i) {
  if constexpr (std::is_same_v<InT, float>) {
    return reinterpret_cast<const float4*>(row)[i];
  } else {
    const uint2 u = reinterpret_cast<const uint2*>(row)[i];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

// Coalesced single-pass NVFP4 activation quantizer for 16B-aligned rows with K % 128 == 0:
// 4 consecutive lanes share one 16-float NVFP4 block, reading 512 contiguous bytes per warp per iteration (100% L1/HBM
// sector efficiency, zero 64B-stride gap), reducing block/row amax via warp shuffles, and writing 64 contiguous bytes
// of packed e2m1 codes per warp. Zero __syncthreads() and zero SMEM when WPR == 1 (K <= 1536, e.g. Inkling-2 down K=1152).
// Produces bit-identical planes to k_moe_quant_a4.  InT = bf16 reads 256 bytes per warp per iteration (uint2 per lane)
// and converts each bf16 exactly to float32 first.
template <int TERMS, int MAX_ITERS, int WPR, int ROWS_PER_CTA, typename InT = float>
__global__ void __launch_bounds__(WPR * 32 * ROWS_PER_CTA)
    k_moe_quant_a4_coalesced(const InT* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                             uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int tid = int(threadIdx.x);
  const int warp_in_cta = tid >> 5, lane = tid & 31;
  const int local_r = warp_in_cta / WPR;
  const int w = warp_in_cta - local_r * WPR;
  const int r = int(blockIdx.x) * ROWS_PER_CTA + local_r;
  const int g = lane >> 2, t = lane & 3;
  const int chunks = K >> 7;  // K / 128 (each warp handles 128 values = 8 blocks per iter)

  float4 vals[MAX_ITERS];
  float bmax[MAX_ITERS];
  float amax = 0.f;
  const InT* xr = (r < rows) ? (x + size_t(r) * ldx) : nullptr;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (r < rows && ch < chunks) {
      const float4 f = load_quant4<InT>(xr, ch * 32 + lane);
      vals[it] = f;
      float bm = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      bmax[it] = bm;
      amax = fmaxf(amax, bm);
    } else {
      bmax[it] = 0.f;
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
  if constexpr (WPR > 1) {
    __shared__ float sm_max[ROWS_PER_CTA][WPR];
    if (lane == 0) sm_max[local_r][w] = amax;
    __syncthreads();
    amax = sm_max[local_r][0];
#pragma unroll
    for (int i = 1; i < WPR; ++i) amax = fmaxf(amax, sm_max[local_r][i]);
  }
  if (r >= rows) return;

  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
  if (w == 0 && lane == 0) inv[r] = __fdiv_rn(1.f, gs);

  uint16_t* q1_out = reinterpret_cast<uint16_t*>(q + size_t(r) * (K >> 1));
  uint8_t* s1_out = s + size_t(r) * (K >> 4);
  uint16_t* q2_out = reinterpret_cast<uint16_t*>(q + (size_t(rows) + r) * (K >> 1));
  uint8_t* s2_out = s + (size_t(rows) + r) * (K >> 4);

#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (ch >= chunks) break;
    const float4 f = vals[it];
    const uint8_t sc = nvfp4_block_scale(bmax[it], gs);
    const float sv = e4m3_to_float(sc), fac = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
    const uint16_t c4 = f32x4_to_e2m1x4_hw(__fmul_rn(f.x, fac), __fmul_rn(f.y, fac), __fmul_rn(f.z, fac),
                                           __fmul_rn(f.w, fac));
    q1_out[ch * 32 + lane] = c4;
    if (t == 0) s1_out[ch * 8 + g] = sc;

    if constexpr (TERMS == 2) {
      float c1[4];
      e2m1x4_to_f32x4_hw(c4, c1);
      const float r0 = __fsub_rn(__fmul_rn(f.x, gs), __fmul_rn(c1[0], sv));
      const float r1 = __fsub_rn(__fmul_rn(f.y, gs), __fmul_rn(c1[1], sv));
      const float r2 = __fsub_rn(__fmul_rn(f.z, gs), __fmul_rn(c1[2], sv));
      const float r3 = __fsub_rn(__fmul_rn(f.w, gs), __fmul_rn(c1[3], sv));
      float rmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
      const float sv2 = e4m3_to_float(sc2), fac2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
      q2_out[ch * 32 + lane] = f32x4_to_e2m1x4_hw(__fmul_rn(r0, fac2), __fmul_rn(r1, fac2), __fmul_rn(r2, fac2),
                                                  __fmul_rn(r3, fac2));
      if (t == 0) s2_out[ch * 8 + g] = sc2;
    }
  }
}

// Generic bf16 rows -> two-term planes (any K % 16 == 0, any alignment): the same arithmetic as k_moe_quant_a4 on the
// float32 values each bf16 holds.
template <int TERMS>
__global__ void __launch_bounds__(128)
    k_moe_quant_a4_bf16_generic(const bf16* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                                uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x & 31, r = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);
  if (r >= rows) return;
  const bf16* xr = x + size_t(r) * ldx;
  float amax = 0.f;
  for (int i = lane; i < K; i += 32) amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
  if (lane == 0) inv[r] = __fdiv_rn(1.f, gs);
  for (int b = lane; b < K / 16; b += 32) {
    float v[16], bmax = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      v[e] = __bfloat162float(xr[16 * b + e]);
      bmax = fmaxf(bmax, fabsf(v[e]));
    }
    const uint8_t sc = nvfp4_block_scale(bmax, gs);
    const float sv = e4m3_to_float(sc), f = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
    uint8_t c1[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) c1[e] = e2m1_nearest(__fmul_rn(v[e], f));
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) lo |= uint32_t(c1[e]) << (4 * e), hi |= uint32_t(c1[8 + e]) << (4 * e);
    *reinterpret_cast<uint2*>(q + size_t(r) * (K / 2) + 8 * b) = make_uint2(lo, hi);
    s[size_t(r) * (K / 16) + b] = sc;
    if constexpr (TERMS == 2) {
      float rest[16], rmax = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        rest[e] = __fsub_rn(__fmul_rn(v[e], gs), __fmul_rn(e2m1_value(c1[e]), sv));
        rmax = fmaxf(rmax, fabsf(rest[e]));
      }
      const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
      const float sv2 = e4m3_to_float(sc2), f2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
      uint32_t lo2 = 0, hi2 = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        lo2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[e], f2))) << (4 * e);
        hi2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[8 + e], f2))) << (4 * e);
      }
      *reinterpret_cast<uint2*>(q + (size_t(rows) + r) * (K / 2) + 8 * b) = make_uint2(lo2, hi2);
      s[(size_t(rows) + r) * (K / 16) + b] = sc2;
    }
  }
}

// One lane's four values of a 16-value block under candidate e4m3 scale sc: scale value, e2m1 codes, and the lane's
// squared reconstruction error in the row's scaled units (x * gs vs code * sv).
__device__ __forceinline__ float quant46_eval4(const float4 f, const float4 xg, float gs, uint8_t sc, uint16_t& c) {
  const float sv = e4m3_to_float(sc);
  const float fac = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
  c = f32x4_to_e2m1x4_hw(__fmul_rn(f.x, fac), __fmul_rn(f.y, fac), __fmul_rn(f.z, fac), __fmul_rn(f.w, fac));
  float rec[4];
  e2m1x4_to_f32x4_hw(c, rec);
  const float d0 = __fsub_rn(xg.x, __fmul_rn(rec[0], sv));
  const float d1 = __fsub_rn(xg.y, __fmul_rn(rec[1], sv));
  const float d2 = __fsub_rn(xg.z, __fmul_rn(rec[2], sv));
  const float d3 = __fsub_rn(xg.w, __fmul_rn(rec[3], sv));
  return __fadd_rn(__fadd_rn(__fmul_rn(d0, d0), __fmul_rn(d1, d1)),
                   __fadd_rn(__fmul_rn(d2, d2), __fmul_rn(d3, d3)));
}

// The 4-lane reduction of the block's squared error: every lane ends with the identical value ((e0 + e1) + (e2 + e3)).
__device__ __forceinline__ float block4_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

// 4over6 coalesced: same layout and row reduction as k_moe_quant_a4_coalesced (InT float or bf16), one FP4 term per
// 16-value block.  The row scale is 6 * 256 / max|x|; each block compares the e4m3 scale of bmax / 6 (candidate 6) and
// of 1.5 bmax / 6 (candidate 4) by reconstructing both and picking the smaller squared error.  All four lanes of a block
// reduce the same error and choose the same scale and codes.
template <int MAX_ITERS, int WPR, int ROWS_PER_CTA, typename InT = float>
__global__ void __launch_bounds__(WPR * 32 * ROWS_PER_CTA)
    k_moe_quant_a4_4over6(const InT* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                          uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int tid = int(threadIdx.x);
  const int warp_in_cta = tid >> 5, lane = tid & 31;
  const int local_r = warp_in_cta / WPR;
  const int w = warp_in_cta - local_r * WPR;
  const int r = int(blockIdx.x) * ROWS_PER_CTA + local_r;
  const int g = lane >> 2, t = lane & 3;
  const int chunks = K >> 7;

  float4 vals[MAX_ITERS];
  float bmax[MAX_ITERS];
  float amax = 0.f;
  const InT* xr = (r < rows) ? (x + size_t(r) * ldx) : nullptr;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (r < rows && ch < chunks) {
      const float4 f = load_quant4<InT>(xr, ch * 32 + lane);
      vals[it] = f;
      float bm = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      bmax[it] = bm;
      amax = fmaxf(amax, bm);
    } else {
      bmax[it] = 0.f;
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
  if constexpr (WPR > 1) {
    __shared__ float sm_max[ROWS_PER_CTA][WPR];
    if (lane == 0) sm_max[local_r][w] = amax;
    __syncthreads();
    amax = sm_max[local_r][0];
#pragma unroll
    for (int i = 1; i < WPR; ++i) amax = fmaxf(amax, sm_max[local_r][i]);
  }
  if (r >= rows) return;

  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange46, amax) : 1.f;
  if (w == 0 && lane == 0) inv[r] = __fdiv_rn(1.f, gs);

  uint16_t* q_out = reinterpret_cast<uint16_t*>(q + size_t(r) * (K >> 1));
  uint8_t* s_out = s + size_t(r) * (K >> 4);
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (ch >= chunks) break;
    const float4 f = vals[it];
    const float4 xg = make_float4(__fmul_rn(f.x, gs), __fmul_rn(f.y, gs), __fmul_rn(f.z, gs), __fmul_rn(f.w, gs));
    const uint8_t sc6 = nvfp4_block_scale(bmax[it], gs);
    const uint8_t sc4 = nvfp4_block_scale(__fmul_rn(bmax[it], 1.5f), gs);
    uint16_t c6, c4;
    float e6 = quant46_eval4(f, xg, gs, sc6, c6);
    float e4 = quant46_eval4(f, xg, gs, sc4, c4);
    e6 = block4_sum(e6);
    e4 = block4_sum(e4);
    const bool pick4 = e4 < e6;
    q_out[ch * 32 + lane] = pick4 ? c4 : c6;
    if (t == 0) s_out[ch * 8 + g] = pick4 ? sc4 : sc6;
  }
}

// 4over6 generic fallback (any K % 16 == 0, any alignment): the per-block choice and error order match the coalesced
// kernel's 4-lane reduction, so both write the same planes for the same input values.
template <typename InT>
__global__ void __launch_bounds__(128)
    k_moe_quant_a4_4over6_generic(const InT* x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                                  uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x & 31, r = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);
  if (r >= rows) return;
  const InT* xr = x + size_t(r) * ldx;
  float amax = 0.f;
  for (int i = lane; i < K; i += 32) amax = fmaxf(amax, fabsf(in_value(xr + i)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange46, amax) : 1.f;
  if (lane == 0) inv[r] = __fdiv_rn(1.f, gs);
  for (int b = lane; b < K / 16; b += 32) {
    float f[16], bm = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      f[e] = in_value(xr + 16 * b + e);
      bm = fmaxf(bm, fabsf(f[e]));
    }
    auto pack4 = [&](int e) { return make_float4(f[e], f[e + 1], f[e + 2], f[e + 3]); };
    auto scale4 = [&](float4 v) {
      return make_float4(__fmul_rn(v.x, gs), __fmul_rn(v.y, gs), __fmul_rn(v.z, gs), __fmul_rn(v.w, gs));
    };
    const float4 f0 = pack4(0), f1 = pack4(4), f2 = pack4(8), f3 = pack4(12);
    const float4 x0 = scale4(f0), x1 = scale4(f1), x2 = scale4(f2), x3 = scale4(f3);
    const uint8_t sc6 = nvfp4_block_scale(bm, gs);
    const uint8_t sc4 = nvfp4_block_scale(__fmul_rn(bm, 1.5f), gs);
    uint16_t c6[4], c4[4];
    const float e6 = __fadd_rn(
        __fadd_rn(quant46_eval4(f0, x0, gs, sc6, c6[0]), quant46_eval4(f1, x1, gs, sc6, c6[1])),
        __fadd_rn(quant46_eval4(f2, x2, gs, sc6, c6[2]), quant46_eval4(f3, x3, gs, sc6, c6[3])));
    const float e4 = __fadd_rn(
        __fadd_rn(quant46_eval4(f0, x0, gs, sc4, c4[0]), quant46_eval4(f1, x1, gs, sc4, c4[1])),
        __fadd_rn(quant46_eval4(f2, x2, gs, sc4, c4[2]), quant46_eval4(f3, x3, gs, sc4, c4[3])));
    const bool pick4 = e4 < e6;
    uint16_t* dst = reinterpret_cast<uint16_t*>(q + size_t(r) * (K / 2) + 8 * b);
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) dst[g4] = pick4 ? c4[g4] : c6[g4];
    s[size_t(r) * (K / 16) + b] = pick4 ? sc4 : sc6;
  }
}

template <int TERMS, int THREADS, int ROWS_PER_CTA>
__global__ void __launch_bounds__(THREADS)
    k_moe_quant_a4_fast(const float* x, int ldx, int rows, int K, uint8_t* __restrict__ q, uint8_t* __restrict__ s,
                        float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  constexpr int TPR = THREADS / ROWS_PER_CTA;  // threads per row (32, 64, 128, or 256)
  constexpr int WPR = TPR / 32;                // warps per row (1, 2, 4, or 8)
  const int tid = int(threadIdx.x);
  const int local_r = tid / TPR;
  const int b = tid - local_r * TPR;
  const int r = int(blockIdx.x) * ROWS_PER_CTA + local_r;
  const int nb = K >> 4;

  float v[16];
  float bmax = 0.f;
  const bool active = r < rows && b < nb;
  if (active) {
    const float* xr = x + size_t(r) * ldx + 16 * b;
    if ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 f = reinterpret_cast<const float4*>(xr)[c];
        v[4 * c] = f.x, v[4 * c + 1] = f.y, v[4 * c + 2] = f.z, v[4 * c + 3] = f.w;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        v[e] = xr[e];
        bmax = fmaxf(bmax, fabsf(v[e]));
      }
    }
  }
  float amax = bmax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  if constexpr (WPR > 1) {
    __shared__ float sm_max[ROWS_PER_CTA][WPR];
    const int w = b >> 5;
    if ((b & 31) == 0) sm_max[local_r][w] = amax;
    __syncthreads();
    amax = sm_max[local_r][0];
#pragma unroll
    for (int i = 1; i < WPR; ++i) amax = fmaxf(amax, sm_max[local_r][i]);
  }
  if (!active) return;

  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
  if (b == 0) inv[r] = __fdiv_rn(1.f, gs);

  const uint8_t sc = nvfp4_block_scale(bmax, gs);
  const float sv = e4m3_to_float(sc), f = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
  const uint32_t lo = f32x8_to_e2m1x8_hw(__fmul_rn(v[0], f), __fmul_rn(v[1], f), __fmul_rn(v[2], f),
                                         __fmul_rn(v[3], f), __fmul_rn(v[4], f), __fmul_rn(v[5], f),
                                         __fmul_rn(v[6], f), __fmul_rn(v[7], f));
  const uint32_t hi = f32x8_to_e2m1x8_hw(__fmul_rn(v[8], f), __fmul_rn(v[9], f), __fmul_rn(v[10], f),
                                         __fmul_rn(v[11], f), __fmul_rn(v[12], f), __fmul_rn(v[13], f),
                                         __fmul_rn(v[14], f), __fmul_rn(v[15], f));
  *reinterpret_cast<uint2*>(q + size_t(r) * (K / 2) + 8 * b) = make_uint2(lo, hi);
  s[size_t(r) * (K / 16) + b] = sc;

  if constexpr (TERMS == 2) {
    float c1_lo[8], c1_hi[8];
    e2m1x8_to_f32x8_hw(lo, c1_lo);
    e2m1x8_to_f32x8_hw(hi, c1_hi);
    float rest[16], rmax = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      rest[e] = __fsub_rn(__fmul_rn(v[e], gs), __fmul_rn(c1_lo[e], sv));
      rmax = fmaxf(rmax, fabsf(rest[e]));
      rest[8 + e] = __fsub_rn(__fmul_rn(v[8 + e], gs), __fmul_rn(c1_hi[e], sv));
      rmax = fmaxf(rmax, fabsf(rest[8 + e]));
    }
    const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
    const float sv2 = e4m3_to_float(sc2), f2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
    const uint32_t lo2 = f32x8_to_e2m1x8_hw(__fmul_rn(rest[0], f2), __fmul_rn(rest[1], f2), __fmul_rn(rest[2], f2),
                                            __fmul_rn(rest[3], f2), __fmul_rn(rest[4], f2), __fmul_rn(rest[5], f2),
                                            __fmul_rn(rest[6], f2), __fmul_rn(rest[7], f2));
    const uint32_t hi2 = f32x8_to_e2m1x8_hw(__fmul_rn(rest[8], f2), __fmul_rn(rest[9], f2), __fmul_rn(rest[10], f2),
                                            __fmul_rn(rest[11], f2), __fmul_rn(rest[12], f2), __fmul_rn(rest[13], f2),
                                            __fmul_rn(rest[14], f2), __fmul_rn(rest[15], f2));
    *reinterpret_cast<uint2*>(q + (size_t(rows) + r) * (K / 2) + 8 * b) = make_uint2(lo2, hi2);
    s[(size_t(rows) + r) * (K / 16) + b] = sc2;
  }
}

template <int TERMS, bool PAIRED, bool OUT16 = false, bool MACT = false, bool GROUPED = false,
          int M_ROWS = kMoeA4Rows, bool SEP_UP = false, bool FUSE = PAIRED, bool ACT_BF16 = false>
bool prepare_one() {
  cudaFuncAttributes a{};
  const bool image =
      cudaFuncGetAttributes(&a, k_moe_w4a4_tiles<TERMS, PAIRED, OUT16, MACT, GROUPED, M_ROWS, SEP_UP, FUSE, ACT_BF16>) ==
      cudaSuccess;
  cudaGetLastError();
  return image &&
         cudaFuncSetAttribute(k_moe_w4a4_tiles<TERMS, PAIRED, OUT16, MACT, GROUPED, M_ROWS, SEP_UP, FUSE, ACT_BF16>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              int(sizeof(Smem<TERMS, M_ROWS>))) == cudaSuccess;
}

template <int TERMS, int M_ROWS>
bool prepare_all_rows() {
  return prepare_one<TERMS, true, false, false, false, M_ROWS, false, true>() &&
         prepare_one<TERMS, true, false, false, false, M_ROWS, false, false>() &&
         prepare_one<TERMS, false, false, false, false, M_ROWS, false, false>() &&
         prepare_one<TERMS, false, true, false, false, M_ROWS, false, false>() &&
         prepare_one<TERMS, true, false, true, false, M_ROWS, false, true>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS, false, true>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS, false, false>() &&
         prepare_one<TERMS, false, false, false, true, M_ROWS, false, false>() &&
         prepare_one<TERMS, false, true, false, true, M_ROWS, false, false>() &&
         prepare_one<TERMS, true, false, true, true, M_ROWS, false, true>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS, true, true>() &&
         prepare_one<TERMS, true, false, true, true, M_ROWS, true, true>() &&
         prepare_one<TERMS, true, false, false, false, M_ROWS, false, true, true>() &&
         prepare_one<TERMS, true, false, true, false, M_ROWS, false, true, true>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS, false, true, true>() &&
         prepare_one<TERMS, true, false, true, true, M_ROWS, false, true, true>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS, true, true, true>() &&
         prepare_one<TERMS, true, false, true, true, M_ROWS, true, true, true>();
}

// mact: the block's activation, as SiTU's two betas (kernels.cuh moe_situ_beta) where the fused one is not gpt-oss's
// (moe_act_base: the MACT instance).
template <int TERMS, int M_ROWS>
void launch_terms(bool paired, bool is_down, const uint8_t* q, const uint8_t* s, const float* inv, int a_rows,
                  const ExpertMat& W, int I_or_H, int K, int top_k, const MoeAct& mact, bool fuse, float* out,
                  int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, bool out16,
                  const ExpertGroupTable* gt = nullptr, const ExpertGroupTable* gt_up = nullptr,
                  bool act16 = false) {
  const int N_work = paired ? I_or_H : W.N;
  const dim3 grid(ceil_div(N_work, paired ? kBN / 2 : kBN), max_tiles);
  const size_t smem = sizeof(Smem<TERMS, M_ROWS>);
  const float beta = moe_situ_beta(mact), lbeta = moe_situ_linear_beta(mact);
  const ExpertGroupTable tbl = gt ? *gt : ExpertGroupTable{};
  const ExpertGroupTable tbl_up = gt_up ? *gt_up : ExpertGroupTable{};
  auto go = [&](auto p_tag, auto o16_tag, auto ma_tag, auto g_tag, auto su_tag, auto f_tag, auto ab_tag) {
    constexpr bool P = decltype(p_tag)::value;
    constexpr bool O16 = decltype(o16_tag)::value;
    constexpr bool MA = decltype(ma_tag)::value;
    constexpr bool G = decltype(g_tag)::value;
    constexpr bool SU = decltype(su_tag)::value;
    constexpr bool F = decltype(f_tag)::value;
    constexpr bool AB = decltype(ab_tag)::value;
    launch_dependent_smem(k_moe_w4a4_tiles<TERMS, P, O16, MA, G, M_ROWS, SU, F, AB>, grid, dim3(kThreads), smem, L, q,
                          s, inv, a_rows, W.q, W.s, W.rs, W.N, I_or_H, K, sc->tasks, sc->n_tasks, sc->pairs,
                          is_down ? 1 : top_k, beta, lbeta, out, ld_out, opt_arg<MA>(mact), opt_arg<G>(tbl),
                          opt_arg<SU>(tbl_up));
  };
  auto dispatch = [&](auto grp, auto ab_tag) {
    constexpr bool G = decltype(grp)::value;
    constexpr std::false_type F0{};
    constexpr std::true_type T1{};
    if constexpr (G) {
      if (tbl_up.group_base) {  // separately stored up (moe_w4a4_grouped checked: paired && fuse)
        if (!moe_act_base(mact)) go(T1, F0, T1, T1, T1, T1, ab_tag);
        else go(T1, F0, F0, T1, T1, T1, ab_tag);
        return;
      }
    }
    if (paired && fuse && !moe_act_base(mact)) go(T1, F0, T1, grp, F0, T1, ab_tag);
    else if (paired && fuse) go(T1, F0, F0, grp, F0, T1, ab_tag);
    else if (paired) go(T1, F0, F0, grp, F0, F0, F0);
    else if (out16) go(F0, T1, F0, grp, F0, F0, F0);
    else go(F0, F0, F0, grp, F0, F0, F0);
  };
  if (act16) {
    if (tbl.group_base) dispatch(std::true_type{}, std::true_type{});
    else dispatch(std::false_type{}, std::true_type{});
  } else {
    if (tbl.group_base) dispatch(std::true_type{}, std::false_type{});
    else dispatch(std::false_type{}, std::false_type{});
  }
}

}  // namespace

bool moe_w4a4_supported() {
  static const bool ok = [] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 12 && minor == 0 && prepare_all_rows<1, kMoeA4Rows>() &&
           prepare_all_rows<1, kMoeA4RowsWide>() && prepare_all_rows<kMoeA4Terms, kMoeA4Rows>() &&
           prepare_all_rows<kMoeA4Terms, kMoeA4RowsWide>();
  }();
  return ok;
}

// The tiles' shared memory within sm_120a's 99 KB a block (cudaFuncAttributeMaxDynamicSharedMemorySize).
static_assert(sizeof(Smem<kMoeA4Terms, kMoeA4Rows>) <= 101376 && sizeof(Smem<kMoeA4Terms, kMoeA4RowsWide>) <= 101376);
static_assert(sizeof(Smem<1, kMoeA4Rows>) <= 101376 && sizeof(Smem<1, kMoeA4RowsWide>) <= 101376);

size_t moe_a4_bytes(int rows, int K) {
  const size_t codes = size_t(kMoeA4Terms) * rows * (K / 2), scales = size_t(kMoeA4Terms) * rows * (K / 16);
  return (codes + 255) / 256 * 256 + (scales + 255) / 256 * 256 + size_t(rows) * sizeof(float);
}

void moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L) {
  const size_t codes = size_t(kMoeA4Terms) * rows * (K / 2), scales = size_t(kMoeA4Terms) * rows * (K / 16);
  uint8_t* s = planes + (codes + 255) / 256 * 256;
  float* inv = reinterpret_cast<float*>(s + (scales + 255) / 256 * 256);
  if (opts(L).moe_w4a4_fast && K % 16 == 0 && K <= 4096) {
    const bool aligned16 = (K % 128 == 0) && ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    if (aligned16) {
      if (K <= 512) {
        launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 4, 1, 4>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx,
                         rows, K, planes, s, inv);
        return;
      }
      if (K <= 1152) {
        launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 9, 1, 4>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx,
                         rows, K, planes, s, inv);
        return;
      }
      if (K <= 1536) {
        launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 12, 1, 4>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx,
                         rows, K, planes, s, inv);
        return;
      }
      if (K <= 2560) {
        launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 10, 2, 2>, dim3(ceil_div(rows, 2)), dim3(128), L, x, ldx,
                         rows, K, planes, s, inv);
        return;
      }
      launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 8, 4, 1>, dim3(rows), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 512) {
      launch_dependent(k_moe_quant_a4_fast<kMoeA4Terms, 128, 4>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 1024) {
      launch_dependent(k_moe_quant_a4_fast<kMoeA4Terms, 128, 2>, dim3(ceil_div(rows, 2)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 2048) {
      launch_dependent(k_moe_quant_a4_fast<kMoeA4Terms, 128, 1>, dim3(rows), dim3(128), L, x, ldx, rows, K, planes, s,
                       inv);
      return;
    }
    launch_dependent(k_moe_quant_a4_fast<kMoeA4Terms, 256, 1>, dim3(rows), dim3(256), L, x, ldx, rows, K, planes, s,
                     inv);
    return;
  }
  launch_dependent(k_moe_quant_a4<kMoeA4Terms>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K, planes, s,
                   inv);
}

void moe_w4a4(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W, int I_or_H, int K,
              int top_k, const MoeAct& mact, bool fuse, float* out, int ld_out, const MoeScratch* sc, int max_tiles,
              const Launch& L, bool out16, int tile_rows) {
  const size_t codes = size_t(kMoeA4Terms) * a_rows * (K / 2), scales = size_t(kMoeA4Terms) * a_rows * (K / 16);
  const uint8_t* s = planes + (codes + 255) / 256 * 256;
  const float* inv = reinterpret_cast<const float*>(s + (scales + 255) / 256 * 256);
  if (out16 && ((ld_out & 1) || (reinterpret_cast<uintptr_t>(out) & 3)))
    throw std::logic_error("moe_w4a4: binary16 pairs need an even row stride and 4-byte aligned rows");
  if (tile_rows == kMoeA4RowsWide)
    launch_terms<kMoeA4Terms, kMoeA4RowsWide>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse,
                                              out, ld_out, sc, max_tiles, L, out16 && is_down && !paired);
  else
    launch_terms<kMoeA4Terms, kMoeA4Rows>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse, out,
                                          ld_out, sc, max_tiles, L, out16 && is_down && !paired);
}

void moe_w4a4_grouped(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W,
                      const ExpertGroupTable& gt, int I_or_H, int K, int top_k, const MoeAct& mact, bool fuse,
                      float* out, int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, bool out16,
                      int tile_rows, const ExpertGroupTable* gt_up) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_w4a4_grouped: missing ExpertGroupTable");
  if (gt_up && (!paired || !fuse || is_down || !gt_up->group_base || gt_up->group_experts != gt.group_experts ||
                W.N != I_or_H))
    throw std::logic_error("moe_w4a4_grouped: gt_up requires fused paired gate|up rows, a matching ExpertGroupTable "
                           "and N == I");
  const size_t codes = size_t(kMoeA4Terms) * a_rows * (K / 2), scales = size_t(kMoeA4Terms) * a_rows * (K / 16);
  const uint8_t* s = planes + (codes + 255) / 256 * 256;
  const float* inv = reinterpret_cast<const float*>(s + (scales + 255) / 256 * 256);
  if (out16 && ((ld_out & 1) || (reinterpret_cast<uintptr_t>(out) & 3)))
    throw std::logic_error("moe_w4a4_grouped: binary16 pairs need an even row stride and 4-byte aligned rows");
  if (tile_rows == kMoeA4RowsWide)
    launch_terms<kMoeA4Terms, kMoeA4RowsWide>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse,
                                              out, ld_out, sc, max_tiles, L, out16 && is_down && !paired, &gt, gt_up);
  else
    launch_terms<kMoeA4Terms, kMoeA4Rows>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse, out,
                                          ld_out, sc, max_tiles, L, out16 && is_down && !paired, &gt, gt_up);
}

void moe_w4a4_fast_grouped(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W,
                           const ExpertGroupTable& gt, int I_or_H, int K, int top_k, const MoeAct& mact, bool fuse,
                           float* out, int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, int terms,
                           bool act16, bool out16, int tile_rows, const ExpertGroupTable* gt_up) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_w4a4_fast_grouped: missing ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_w4a4_fast_grouped: terms must be 1 or 2");
  if (K % 128 != 0) throw std::runtime_error("moe_w4a4_fast_grouped: K must be multiple of 128");
  if (tile_rows != kMoeA4Rows && tile_rows != kMoeA4RowsWide)
    throw std::logic_error("moe_w4a4_fast_grouped: tile_rows must be 64 or 128");
  if (act16 && (!paired || !fuse || is_down))
    throw std::logic_error("moe_w4a4_fast_grouped: bf16 activations need a fused paired gate|up GEMM");
  const bool o16 = out16 && is_down && !paired;
  if (gt_up && (!paired || !fuse || is_down || !gt_up->group_base || gt_up->group_experts != gt.group_experts ||
                W.N != I_or_H))
    throw std::logic_error("moe_w4a4_fast_grouped: gt_up requires fused paired gate|up rows, a matching "
                           "ExpertGroupTable and N == I");
  const size_t codes = size_t(terms) * a_rows * (K / 2), scales = size_t(terms) * a_rows * (K / 16);
  const uint8_t* s = planes + (codes + 255) / 256 * 256;
  const float* inv = reinterpret_cast<const float*>(s + (scales + 255) / 256 * 256);
  if (o16 && ((ld_out & 1) || (reinterpret_cast<uintptr_t>(out) & 3)))
    throw std::logic_error("moe_w4a4_fast_grouped: binary16 pairs need an even row stride and 4-byte aligned rows");
  auto dispatch = [&](auto terms_tag) {
    constexpr int T = decltype(terms_tag)::value;
    if (tile_rows == kMoeA4RowsWide)
      launch_terms<T, kMoeA4RowsWide>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse, out,
                                      ld_out, sc, max_tiles, L, o16, &gt, gt_up, act16);
    else
      launch_terms<T, kMoeA4Rows>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse, out,
                                  ld_out, sc, max_tiles, L, o16, &gt, gt_up, act16);
  };
  if (terms == 1) dispatch(std::integral_constant<int, 1>{});
  else dispatch(std::integral_constant<int, 2>{});
}

void moe_quant_a4_bf16(const bf16* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L) {
  if (K % 16 != 0) throw std::logic_error("moe_quant_a4_bf16: K must be a multiple of 16");
  if (rows <= 0) return;
  const size_t codes = size_t(kMoeA4Terms) * rows * (K / 2), scales = size_t(kMoeA4Terms) * rows * (K / 16);
  uint8_t* s = planes + (codes + 255) / 256 * 256;
  float* inv = reinterpret_cast<float*>(s + (scales + 255) / 256 * 256);
  if (opts(L).moe_w4a4_fast && K % 128 == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
      K <= 4096) {
    if (K <= 512) {
      launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 4, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L,
                       x, ldx, rows, K, planes, s, inv);
      return;
    }
    if (K <= 1152) {
      launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 9, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L,
                       x, ldx, rows, K, planes, s, inv);
      return;
    }
    if (K <= 1536) {
      launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 12, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L,
                       x, ldx, rows, K, planes, s, inv);
      return;
    }
    if (K <= 2560) {
      launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 10, 2, 2, bf16>, dim3(ceil_div(rows, 2)), dim3(128), L,
                       x, ldx, rows, K, planes, s, inv);
      return;
    }
    launch_dependent(k_moe_quant_a4_coalesced<kMoeA4Terms, 8, 4, 1, bf16>, dim3(rows), dim3(128), L, x, ldx, rows, K,
                     planes, s, inv);
    return;
  }
  launch_dependent(k_moe_quant_a4_bf16_generic<kMoeA4Terms>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                   planes, s, inv);
}

void moe_quant_a4_4over6(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L) {
  if (K % 16 != 0) throw std::logic_error("moe_quant_a4_4over6: K must be a multiple of 16");
  if (rows <= 0) return;
  const size_t codes = size_t(rows) * (K / 2), scales = size_t(rows) * (K / 16);
  uint8_t* s = planes + (codes + 255) / 256 * 256;
  float* inv = reinterpret_cast<float*>(s + (scales + 255) / 256 * 256);
  if (opts(L).moe_w4a4_fast && K % 128 == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
      K <= 4096) {
    if (K <= 512) {
      launch_dependent(k_moe_quant_a4_4over6<4, 1, 4, float>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 1152) {
      launch_dependent(k_moe_quant_a4_4over6<9, 1, 4, float>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 1536) {
      launch_dependent(k_moe_quant_a4_4over6<12, 1, 4, float>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 2560) {
      launch_dependent(k_moe_quant_a4_4over6<10, 2, 2, float>, dim3(ceil_div(rows, 2)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    launch_dependent(k_moe_quant_a4_4over6<8, 4, 1, float>, dim3(rows), dim3(128), L, x, ldx, rows, K, planes, s, inv);
    return;
  }
  launch_dependent(k_moe_quant_a4_4over6_generic<float>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                   planes, s, inv);
}

void moe_quant_a4_4over6(const bf16* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L) {
  if (K % 16 != 0) throw std::logic_error("moe_quant_a4_4over6: K must be a multiple of 16");
  if (rows <= 0) return;
  const size_t codes = size_t(rows) * (K / 2), scales = size_t(rows) * (K / 16);
  uint8_t* s = planes + (codes + 255) / 256 * 256;
  float* inv = reinterpret_cast<float*>(s + (scales + 255) / 256 * 256);
  if (opts(L).moe_w4a4_fast && K % 128 == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
      K <= 4096) {
    if (K <= 512) {
      launch_dependent(k_moe_quant_a4_4over6<4, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 1152) {
      launch_dependent(k_moe_quant_a4_4over6<9, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 1536) {
      launch_dependent(k_moe_quant_a4_4over6<12, 1, 4, bf16>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    if (K <= 2560) {
      launch_dependent(k_moe_quant_a4_4over6<10, 2, 2, bf16>, dim3(ceil_div(rows, 2)), dim3(128), L, x, ldx, rows, K,
                       planes, s, inv);
      return;
    }
    launch_dependent(k_moe_quant_a4_4over6<8, 4, 1, bf16>, dim3(rows), dim3(128), L, x, ldx, rows, K, planes, s, inv);
    return;
  }
  launch_dependent(k_moe_quant_a4_4over6_generic<bf16>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K,
                   planes, s, inv);
}

}  // namespace flyx::cuda
