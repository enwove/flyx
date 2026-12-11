// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 experts in prompt passes of more than 16 rows with NVFP4 inputs (option moe_nvfp4=2) on the block-scaled FP4
// tensor cores of sm_120a: mma.sync m16n8k64 kind::mxf4nvf4, a ue4m3 scale per 16 values of A and of B, float32
// accumulation.  Built for sm_120a only (flyx_cuda_sm120a); other devices keep bf16 inputs (moe.cu, moe_nvfp4=1).
//
// The tiles follow gemm_w4a4.cu's (swizzled 64-byte rows through cp.async, ldmatrix operands, scale registers per
// 64-value step), over a task's routed rows of one expert (moe.cu's group_tasks).  The inputs' two FP4 terms, and a
// weight fragment taking both into one float32 chain, are Basalt's (src/prefill/moe_fp4.cu, MIT, Copyright (c) 2026
// Jesús Gulfo): a row rounded to NVFP4, then what that leaves rounded again under the same row scale.  With option
// moe_w4a4_tma the tiles come from a ring that producer warps fill, built as gemm_w4a4.cu's TMA configuration (a
// three-stage mbarrier ring, TMA boxes of swizzled 64-byte rows) and gemm_q8_tma.cu's producer (cp.async copies whose
// lanes arrive on the stage's barrier) build theirs.
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/moe_act.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBN = 256;                  // weight rows a block: 8 consumer warps (64x256: 1x8, 128x256: 2x4)
constexpr int kConsumerWarps = 8;
constexpr int kProducerThreads = 128;     // one producer warpgroup (setmaxnreg 48 -> consumers 224; 128*48+256*224=63488)
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kKB = 64;                   // bytes of K a row and stage: 128 values, two 64-value MMA steps

template <int TERMS, int M_ROWS>
struct Smem {
  static constexpr int kStages = (M_ROWS >= 128) ? 2 : 3;
  alignas(16) uint8_t a[kStages][TERMS][M_ROWS][kKB];
  alignas(16) uint8_t b[kStages][kBN][kKB];
  alignas(16) uint8_t sa[kStages][TERMS][M_ROWS][kKB / 8];
  alignas(16) uint8_t sb[kStages][kBN][kKB / 8];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  int pid[M_ROWS];
  int row[M_ROWS];  // the planes' row of each (-1: none)
  // CTA-uniform grouped-expert lookup (populated by tid == 0 only when GROUPED == true).
  const uint8_t* g_q;
  const uint8_t* g_s;
  const float* g_rs;
  int g_e;
};

__device__ __forceinline__ uint32_t saddr_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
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

__device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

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
// OUT16 (down, option moe_pairs_f16): the pairs in binary16 at out (MoeScratch::down16), each rounded once.  MACT: the
// fused activation mact's (moe_act_of: gpt-oss's or GELU's), mact at the end where the other instances read none.
template <int TERMS, bool PAIRED, bool OUT16 = false, bool MACT = false, bool GROUPED = false,
          int M_ROWS = kMoeA4Rows>
__global__ void __launch_bounds__(kThreads, 1)
    k_moe_w4a4_tiles(const uint8_t* Aq, const uint8_t* As, const float* Ar, int a_rows,
                     const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, const float* __restrict__ RS,
                     int N_exp, int I_or_H, int K, const MoeTask* tasks, const int* n_tasks, const int* pairs,
                     int pairs_a_row, float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out,
                     int fuse, MoeAct mact, ExpertGroupTable gt = {}) {
  static_assert(!MACT || (PAIRED && !OUT16));
  static_assert(M_ROWS == 64 || M_ROWS == 128);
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
  if (task >= *n_tasks) return;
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
      sm.g_rs = gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr;
      sm.g_e = local_e;
    }
  }
  __syncthreads();

  int we = e;
  if constexpr (GROUPED) {
    Q = sm.g_q;
    S = sm.g_s;
    RS = sm.g_rs;
    we = sm.g_e;
  }

  const int N_work = PAIRED ? I_or_H : N_exp;
  const int n0 = int(blockIdx.x) * (PAIRED ? kBN / 2 : kBN);
  const int RB = K / 2, KS = K / 16, ktiles = K / (2 * kKB);
  const size_t plane_q = size_t(a_rows) * RB, plane_s = size_t(a_rows) * KS;

  // Producer warpgroup (tid 0..127, 48 regs/thread): feeds the mbarrier ring via non-blocking
  // cp.async.mbarrier.arrive with hoisted per-row A and per-column B indices so all kStages stay in flight.
  if (tid < kProducerThreads) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
    const int r0 = tid >> 2, c = tid & 3;  // 32 rows x 4 coalesced 16B chunks = 128 threads
    const int sa_r = tid < M_ROWS ? tid : 0;
    const int sa_ar = tid < M_ROWS ? sm.row[sa_r] : -1;
    const uint8_t* as_ptr = sa_ar >= 0 ? (As + size_t(sa_ar) * KS) : nullptr;

    int a_ar[kARowsPerTid];
    int a_sw[kARowsPerTid];
#pragma unroll
    for (int j = 0; j < kARowsPerTid; ++j) {
      const int r = r0 + j * 32;
      a_ar[j] = sm.row[r];
      a_sw[j] = swz(r, c);
    }

    const uint8_t* Q_exp = Q + size_t(we) * size_t(N_exp) * RB;
    const uint8_t* S_exp = S + size_t(we) * size_t(N_exp) * KS;

    int b_col[8];
    int b_sw[8];
    uint32_t b_ok_mask = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int br = r0 + i * 32;
      const int oc = n0 + (PAIRED ? (br & (kBN / 2 - 1)) : br);
      const int col = PAIRED && br >= kBN / 2 ? I_or_H + oc : oc;
      const bool ok = oc < N_work && col < N_exp;
      b_col[i] = ok ? col : 0;
      b_sw[i] = swz(br, c);
      if (ok) b_ok_mask |= (1u << i);
    }

    const int sb_br0 = tid, sb_br1 = tid + 128;
    const int sb_oc0 = n0 + (PAIRED ? (sb_br0 & (kBN / 2 - 1)) : sb_br0);
    const int sb_col0 = PAIRED && sb_br0 >= kBN / 2 ? I_or_H + sb_oc0 : sb_oc0;
    const bool sb_ok0 = sb_oc0 < N_work && sb_col0 < N_exp;
    const uint8_t* sb_ptr0 = sb_ok0 ? (S_exp + size_t(sb_col0) * KS) : S;

    const int sb_oc1 = n0 + (PAIRED ? (sb_br1 & (kBN / 2 - 1)) : sb_br1);
    const int sb_col1 = PAIRED && sb_br1 >= kBN / 2 ? I_or_H + sb_oc1 : sb_oc1;
    const bool sb_ok1 = sb_oc1 < N_work && sb_col1 < N_exp;
    const uint8_t* sb_ptr1 = sb_ok1 ? (S_exp + size_t(sb_col1) * KS) : S;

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
        const int sw = a_sw[j];
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {
          cp_async16(&sm.a[st][t][r][sw], ar >= 0 ? a_base + size_t(t) * plane_q : Aq, ar >= 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int br = r0 + i * 32;
        const bool ok = (b_ok_mask & (1u << i)) != 0u;
        const uint8_t* bsrc = ok ? (Q_exp + size_t(b_col[i]) * RB + k_off) : Q;
        cp_async16(&sm.b[st][br][b_sw[i]], bsrc, ok);
      }
      if (tid < M_ROWS) {
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {
          cp_async8(&sm.sa[st][t][sa_r][0], as_ptr ? as_ptr + size_t(t) * plane_s + ks_off : As, as_ptr != nullptr);
        }
      }
      cp_async8(&sm.sb[st][sb_br0][0], sb_ptr0 + ks_off, sb_ok0);
      cp_async8(&sm.sb[st][sb_br1][0], sb_ptr1 + ks_off, sb_ok1);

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
  auto a_row = [&](int r) { return sm.row[r]; };

  if (!live || slices <= 0) {
#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
      const int st = kt % kStages;
      mbar_wait(&sm.full[st], (uint32_t(kt) / kStages) & 1u);
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[st]);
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

        uint32_t af[2][TERMS][4], sfa[2][TERMS];
        auto load_a = [&](int mi, int slot) {
#pragma unroll
          for (int t = 0; t < TERMS; ++t) {
            const int r = m_base + mi * 16 + (lane & 15), c = 2 * ks + (lane >> 4);
            ldmatrix_x4(af[slot][t], &sm.a[st][t][r][swz(r, c)]);
            sfa[slot][t] =
                *reinterpret_cast<const uint32_t*>(&sm.sa[st][t][m_base + mi * 16 + g + 8 * (lane & 1)][4 * ks]);
          }
        };
        load_a(0, 0);
#pragma unroll
        for (int mi = 0; mi < kLive; ++mi) {
          const int cur = mi & 1;
          if (mi + 1 < kLive) load_a(mi + 1, cur ^ 1);
#pragma unroll
          for (int i = 0; i < kNT; ++i)
#pragma unroll
            for (int t = 0; t < TERMS; ++t) mma_fp4(acc[mi][i], af[cur][t], bf[i], sfa[cur][t], sfb[i]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[st]);
    }
  };
  with_slices<4>(slices, consume);
  const float rs = RS ? RS[we] : 1.f;
  const bool out_f2 = !OUT16 && ((ld_out & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= slices) break;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = m_base + mi * 16 + g + 8 * hr;
      if (r >= nb) continue;
      const float ar = Ar[a_row(r)];
      float* o = out + size_t(sm.pid[r]) * ld_out;
      __half* o16 = reinterpret_cast<__half*>(out) + size_t(sm.pid[r]) * ld_out;
      constexpr int kOutCols = PAIRED ? (kNT / 2) : kNT;
#pragma unroll
      for (int i = 0; i < kOutCols; ++i) {
        const int col0 = n0 + w0 + 8 * i + 2 * t4;
        if (col0 >= N_work) continue;
        const float v0 = acc[mi][i][2 * hr] * rs * ar;
        const bool has1 = col0 + 1 < N_work;
        const float v1 = has1 ? (acc[mi][i][2 * hr + 1] * rs * ar) : 0.f;
        if constexpr (PAIRED) {
          const float u0 = acc[mi][i + kOutCols][2 * hr] * rs * ar;
          const float u1 = has1 ? (acc[mi][i + kOutCols][2 * hr + 1] * rs * ar) : 0.f;
          if (fuse) {
            const float a0 = moe_act_of<MACT>(mact, situ_beta, situ_linear_beta, v0, u0, e, col0, I_or_H);
            if (has1) {
              const float a1 = moe_act_of<MACT>(mact, situ_beta, situ_linear_beta, v1, u1, e, col0 + 1, I_or_H);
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
        } else if constexpr (OUT16) {
          auto clamp_f16 = [](float x) { return isfinite(x) ? fminf(fmaxf(x, -65504.f), 65504.f) : x; };
          if (has1) {
            *reinterpret_cast<__half2*>(o16 + col0) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          } else {
            o16[col0] = __float2half_rn(clamp_f16(v0));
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

// ---- The same tiles from a ring producer warps fill (option moe_w4a4_tma) ---------------------------------------
// A block is eight consumer warps and four producer warps.  The producers stream a stage's weight codes with TMA (the
// expert's rows are contiguous: one box of 256 rows, or PAIRED the 128 gate rows and their 128 up rows), the weights'
// scales with TMA too where a weight row's scales are a multiple of 16 bytes (K a multiple of 256: a box of 16 bytes
// a row holds two stages' scales), else with cp.async, and the routed rows' codes and scales with cp.async, a group a
// stage, into a three-stage ring guarded by mbarriers: a producer lane arrives for a stage once its group has landed,
// by when the next stage's copies are on their way.  A consumer warp takes 32 weight rows and the task's 16-row
// slices: it reads fragments with ldmatrix and runs the MMAs, a step's first term through its accumulators and then
// its second.  Its stage loop is compiled once for each number of slices a task can have and chosen by a branch
// outside it: around a slice's four MMAs `if (m < slices)` becomes a predicate on each, and an MMA that its predicate
// nullifies still takes its turn of the tensor pipe.  Every output takes k_moe_w4a4_tiles' products in its order into
// one float32 sum, and the epilogue is its expressions: the same bits.
// Measured on an RTX PRO 6000 Blackwell (cuda_bench moepf, Inkling-2-Mini's experts, 838 to 8192 rows) against the
// tiles above as they were before their producer warpgroup and 128-row tasks (not against these): the gate|up call
// took 21 to 28% less time, and the down call, whose K is no multiple of 256 and whose time holds its quantizer and
// the weighted sum, 5 to 12%.  A block's time there (clock64 inside the kernel, 4096 rows, gate|up): half in the
// consumers' MMAs at the tensor pipe's rate, 31% in the epilogue (SiTU and the stores), 10% waiting for a stage's
// copies.  What a producer costs is the number of its copies, not their bytes (each lane's cp.async is a request):
// with two producer warps the consumers wait for them, and stages of 64 values, which double the requests, are
// slower.  Also measured and slower: a routed row's codes as one bulk copy a row, sixteen consumer warps (tasks of
// 128 rows, or 512 weight rows a block), two blocks an SM on stages of 64 values.
namespace ring {

// A task's rows: the ring is built for tasks of 64 rows of an expert in W's own planes (launch_terms gives it those
// alone; tasks of 128 rows and paged expert groups take the tiles above).
constexpr int kRows = kMoeA4Rows;
constexpr int kRingStages = 3;
constexpr int kRingConsumers = 8;  // warps of 32 weight rows by the task's rows
constexpr int kRingProducers = 4;  // warps issuing the stages' copies
constexpr int kRingThreads = 32 * (kRingConsumers + kRingProducers);
constexpr int kScaleStages = 16 / (kKB / 8);  // the stages a 16-byte box of a weight row's scales holds
static_assert(kRingStages <= kScaleStages + 1, "a box of scales is read out before the box two after it is issued");

struct alignas(64) TmaDesc {
  unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the driver's map");

struct Params {
  TmaDesc b_codes;   // the experts' codes [n_experts * N][K / 2]: boxes of 64 bytes by 256 rows (PAIRED: 128)
  TmaDesc b_scales;  // sb_boxes: their scales [n_experts * N][K / 16]: boxes of 16 bytes by as many rows
  const uint8_t* Aq;
  const uint8_t* As;
  const float* Ar;
  const uint8_t* S;
  const float* RS;
  const MoeTask* tasks;
  const int* n_tasks;
  const int* pairs;
  float* out;
  int a_rows, N_exp, I_or_H, K, pairs_a_row, ld_out, fuse, sb_boxes;
  float situ_beta, situ_linear_beta;
};

// From a 512-byte boundary (the 64-byte swizzle's period); a stage of b is a multiple of it, and sb starts at a
// multiple of 128 bytes (a TMA box's alignment).
template <int TERMS>
struct RingSmem {
  uint8_t b[kRingStages][kBN][kKB];
  uint8_t a[kRingStages][TERMS][kRows][kKB];
  uint8_t sa[kRingStages][TERMS][kRows][kKB / 8];
  // A weight row's scales: a stage's 8 bytes in the stage's slot, or (sb_boxes) a box's 16 in the slots 0 and 1.
  uint8_t sb[kRingStages][kBN][16];
  unsigned long long full[kRingStages], empty[kRingStages];
  int pid[kRows];
  int row[kRows];
};
template <int TERMS>
constexpr size_t kRingSmem = sizeof(RingSmem<TERMS>) + 512;
static_assert(offsetof(RingSmem<kMoeA4Terms>, sb) % 128 == 0 && sizeof(RingSmem<kMoeA4Terms>::sb[0]) % 128 == 0,
              "the scales' boxes land on 128-byte boundaries");

__device__ __forceinline__ unsigned saddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
  asm volatile(
      "{\n .reg .pred done;\n wait_%=:\n mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      " @!done bra wait_%=;\n}\n" ::"r"(saddr(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(unsigned long long* b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const TmaDesc* map, int x, int y, unsigned long long* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          saddr(dst)),
      "l"(map), "r"(x), "r"(y), "r"(saddr(bar))
      : "memory");
}

template <int TERMS, bool PAIRED, bool OUT16>
__global__ void __launch_bounds__(kRingThreads, 1) k_moe_w4a4_ring(const __grid_constant__ Params p) {
  constexpr int CW = kRingConsumers, MI = kRows / 16;  // a consumer warp takes the task's 16-row slices
  constexpr int PL = 32 * kRingProducers;              // the producers' lanes
  static_assert(TERMS * kRows * 4 % PL == 0 && TERMS * kRows % PL == 0 && kBN % PL == 0,
                "every producer lane issues the same copies a stage");
  pdl_trigger();
  pdl_wait();  // the planes, the experts and the tasks: the kernels before
  const int task = int(blockIdx.y);
  if (task >= *p.n_tasks) return;
  const MoeTask tk = p.tasks[task];
  const int e = tk.expert, nb = tk.nb;
  extern __shared__ unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<RingSmem<TERMS>*>((reinterpret_cast<uintptr_t>(smem_raw) + 511) & ~uintptr_t(511));
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int N_work = PAIRED ? p.I_or_H : p.N_exp;
  const int n0 = int(blockIdx.x) * (PAIRED ? kBN / 2 : kBN);  // the block's first output column
  const int slices = (nb + 15) >> 4;
  const int RB = p.K / 2, KS = p.K / 16, ktiles = p.K / (2 * kKB);
  // Consumer warp w: its first output column in the block; whether it has columns.
  auto warp_col = [&](int w) { return (PAIRED ? 16 : 32) * w; };
  auto warp_live = [&](int w) { return n0 + warp_col(w) < N_work; };
  if (tid < kRows) {
    const int pid = tid < nb ? p.pairs[tk.p0 + tid] : -1;
    sm.pid[tid] = pid;
    sm.row[tid] = pid < 0 ? -1 : pid / p.pairs_a_row;
  }
  if (tid == 0) {
    int consumers = 0;
    for (int w = 0; w < CW; ++w) consumers += int(warp_live(w));
#pragma unroll
    for (int s = 0; s < kRingStages; ++s) {
      mb_init(&sm.full[s], 1 + PL);  // the TMA's expect_tx arrival and the producer lanes' arrivals
      mb_init(&sm.empty[s], unsigned(consumers));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // Weight row of the block's B row br, and whether its output column is real.
  auto b_row = [&](int br, bool* ok) {
    const int oc = n0 + (PAIRED ? (br & (kBN / 2 - 1)) : br);
    const int col = PAIRED && br >= kBN / 2 ? p.I_or_H + oc : oc;
    *ok = oc < N_work && col < p.N_exp;
    return size_t(e) * p.N_exp + min(col, p.N_exp - 1);
  };

  if (warp >= CW) {  // a producer
    int any_live = 0;
    for (int w = 0; w < CW; ++w) any_live |= int(warp_live(w));
    if (!any_live) return;  // no consumer waits
    const int pl = (warp - CW) * 32 + lane;  // its lane among the producers'
    const size_t plane_q = size_t(p.a_rows) * RB, plane_s = size_t(p.a_rows) * KS;
    const int w_row = e * p.N_exp + n0;
    const bool sb_boxes = p.sb_boxes != 0;
    for (int kt = 0; kt < ktiles; ++kt) {
      const int s = kt % kRingStages;
      if (kt >= kRingStages) mb_wait(&sm.empty[s], ((kt / kRingStages) - 1) & 1);
      // A box of the weights' scales with every kScaleStages-th stage: its slot's last readers were the stages of
      // the box two before, the later of which held the ring slot this stage waited for.
      const bool sb_now = sb_boxes && kt % kScaleStages == 0;
      if (pl == 0) {
        mb_expect_tx(&sm.full[s], kBN * kKB + (sb_now ? kBN * 16 : 0));
        if constexpr (PAIRED) {
          tma_2d(sm.b[s], &p.b_codes, kt * kKB, w_row, &sm.full[s]);
          tma_2d(sm.b[s][kBN / 2], &p.b_codes, kt * kKB, w_row + p.I_or_H, &sm.full[s]);
        } else {
          tma_2d(sm.b[s], &p.b_codes, kt * kKB, w_row, &sm.full[s]);
        }
        if (sb_now) {
          const int slot = (kt / kScaleStages) & 1;
          if constexpr (PAIRED) {
            tma_2d(sm.sb[slot], &p.b_scales, kt * (kKB / 8), w_row, &sm.full[s]);
            tma_2d(sm.sb[slot][kBN / 2], &p.b_scales, kt * (kKB / 8), w_row + p.I_or_H, &sm.full[s]);
          } else {
            tma_2d(sm.sb[slot], &p.b_scales, kt * (kKB / 8), w_row, &sm.full[s]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < TERMS * kRows * 4 / PL; ++i) {  // A codes: rows x 4 chunks a term
        const int idx = pl + PL * i, t = idx / (kRows * 4), r = (idx >> 2) & (kRows - 1), c = idx & 3;
        const int ar = sm.row[r];
        const uint8_t* src = ar >= 0 ? p.Aq + t * plane_q + size_t(ar) * RB + kt * kKB + 16 * c : p.Aq;
        cp_async16(&sm.a[s][t][r][swz(r, c)], src, ar >= 0);
      }
#pragma unroll
      for (int i = 0; i < TERMS * kRows / PL; ++i) {  // A scales: 8 bytes a row and term
        const int idx = pl + PL * i, t = idx / kRows, r = idx & (kRows - 1), ar = sm.row[r];
        cp_async8(&sm.sa[s][t][r][0], ar >= 0 ? p.As + t * plane_s + size_t(ar) * KS + kt * (kKB / 8) : p.As,
                  ar >= 0);
      }
#pragma unroll
      for (int i = 0; i < kBN / PL; ++i) {  // B scales: 8 bytes a weight row, where no box brings them
        if (sb_boxes) break;
        const int br = pl + PL * i;
        bool ok;
        const size_t wr = b_row(br, &ok);
        cp_async8(&sm.sb[s][br][0], ok ? p.S + wr * KS + kt * (kKB / 8) : p.S, ok);
      }
      // The stage's copies are one group.  A lane arrives for the stage before once that stage's group has landed
      // (the consumers' wait then orders their reads after the writes), with this stage's copies on their way.
      cp_async_commit();
      if (kt > 0) {
        cp_async_wait<1>();
        mb_arrive(&sm.full[(kt - 1) % kRingStages]);
      }
    }
    cp_async_wait<0>();
    mb_arrive(&sm.full[(ktiles - 1) % kRingStages]);
    return;
  }

  if (!warp_live(warp)) return;
  const int w0 = warp_col(warp);
  float acc[MI][4][4];
#pragma unroll
  for (int m = 0; m < MI; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.f;
  // The warp's two pairs of 8-row B tiles (an ldmatrix x4 each): paired, its 16 gate rows and their 16 up rows.
  const int bt[2] = {w0, PAIRED ? kBN / 2 + w0 : w0 + 16};
  const bool sb_boxes = p.sb_boxes != 0;
  // The stages of a task of NS slices.
  auto stages = [&](auto ns) {
    constexpr int NS = decltype(ns)::value;
    for (int kt = 0; kt < ktiles; ++kt) {
      const int st = kt % kRingStages;
      // the weight rows' scales of the stage: its slot's 8 bytes, or its part of a 16-byte box
      const int sb_slot = sb_boxes ? (kt / kScaleStages) & 1 : st;
      const int sb_at = sb_boxes ? (kt % kScaleStages) * (kKB / 8) : 0;
      mb_wait(&sm.full[st], (kt / kRingStages) & 1);
#pragma unroll
      for (int ks = 0; ks < kKB / 32; ++ks) {  // the stage's 64-value steps, in order
        uint32_t bf[4][2], sfb[4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int r = bt[q] + (lane & 7) + 8 * (lane >> 4), c = 2 * ks + ((lane >> 3) & 1);
          uint32_t b4[4];
          ldmatrix_x4(b4, &sm.b[st][r][swz(r, c)]);
          bf[2 * q][0] = b4[0], bf[2 * q][1] = b4[1], bf[2 * q + 1][0] = b4[2], bf[2 * q + 1][1] = b4[3];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sfb[i] = *reinterpret_cast<const uint32_t*>(&sm.sb[sb_slot][bt[i >> 1] + 8 * (i & 1) + g][sb_at + 4 * ks]);
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {  // a term through every accumulator, then the next
          uint32_t af[NS][4], sfa[NS];
#pragma unroll
          for (int m = 0; m < NS; ++m) {
            const int r = m * 16 + (lane & 15), c = 2 * ks + (lane >> 4);
            ldmatrix_x4(af[m], &sm.a[st][t][r][swz(r, c)]);
            sfa[m] = *reinterpret_cast<const uint32_t*>(&sm.sa[st][t][m * 16 + g + 8 * (lane & 1)][4 * ks]);
          }
#pragma unroll
          for (int m = 0; m < NS; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_fp4(acc[m][i], af[m], bf[i], sfa[m], sfb[i]);
        }
      }
      // this warp's reads of the stage (generic proxy) before the producer's TMA refill of it (async proxy)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.empty[st]);
    }
  };
  switch (slices) {
    case 1: stages(std::integral_constant<int, 1>{}); break;
    case 2: stages(std::integral_constant<int, 2>{}); break;
    case 3: stages(std::integral_constant<int, 3>{}); break;
    default: stages(std::integral_constant<int, MI>{}); break;
  }
  const float rs = p.RS ? p.RS[e] : 1.f;
  float* const out = p.out;
  const int ld_out = p.ld_out, I_or_H = p.I_or_H, fuse = p.fuse;
#pragma unroll
  for (int m = 0; m < MI; ++m) {
    if (m >= slices) continue;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = m * 16 + g + 8 * hr;
      if (r >= nb) continue;
      const float ar = p.Ar[sm.row[r]];
      float* o = out + size_t(sm.pid[r]) * ld_out;
      __half* o16 = reinterpret_cast<__half*>(out) + size_t(sm.pid[r]) * ld_out;
#pragma unroll
      for (int i = 0; i < (PAIRED ? 2 : 4); ++i)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int col = n0 + w0 + 8 * i + 2 * t4 + c;
          if (col >= N_work) continue;
          const float v = acc[m][i][2 * hr + c] * rs * ar;
          if constexpr (PAIRED) {
            const float u = acc[m][i + 2][2 * hr + c] * rs * ar;
            if (fuse) {
              o[col] = situ_val(v, u, p.situ_beta, p.situ_linear_beta);
            } else {
              o[col] = v;
              o[col + I_or_H] = u;
            }
          } else if constexpr (OUT16) {
            auto clamp_f16 = [](float x) { return isfinite(x) ? fminf(fmaxf(x, -65504.f), 65504.f) : x; };
            if (c == 0 && col + 1 < N_work) {  // both columns in one store (col even, rows of even ld_out)
              *reinterpret_cast<__half2*>(o16 + col) =
                  __floats2half2_rn(clamp_f16(v), clamp_f16(acc[m][i][2 * hr + 1] * rs * ar));
              break;
            }
            o16[col] = __float2half_rn(clamp_f16(v));
          } else {
            o[col] = v;
          }
        }
    }
  }
}

}  // namespace ring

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

// Coalesced single-pass NVFP4 activation quantizer for 16B-aligned rows with K % 128 == 0:
// 4 consecutive lanes share one 16-float NVFP4 block, reading 512 contiguous bytes per warp per iteration (100% L1/HBM
// sector efficiency, zero 64B-stride gap), reducing block/row amax via warp shuffles, and writing 64 contiguous bytes
// of packed e2m1 codes per warp. Zero __syncthreads() and zero SMEM when WPR == 1 (K <= 1536, e.g. Inkling-2 down K=1152).
// Produces bit-identical planes to k_moe_quant_a4.
template <int TERMS, int MAX_ITERS, int WPR, int ROWS_PER_CTA>
__global__ void __launch_bounds__(WPR * 32 * ROWS_PER_CTA)
    k_moe_quant_a4_coalesced(const float* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                             uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int tid = int(threadIdx.x);
  const int warp_in_cta = tid >> 5, lane = tid & 31;
  const int local_r = warp_in_cta / WPR;
  const int w = warp_in_cta - local_r * WPR;
  const int r = int(blockIdx.x) * ROWS_PER_CTA + local_r;
  const int g = lane >> 2, t = lane & 3;
  const int chunks = K >> 7;  // K / 128 (each warp handles 128 floats = 8 blocks per iter)

  float4 vals[MAX_ITERS];
  float bmax[MAX_ITERS];
  float amax = 0.f;
  const float4* xr4 = (r < rows) ? reinterpret_cast<const float4*>(x + size_t(r) * ldx) : nullptr;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (r < rows && ch < chunks) {
      const float4 f = xr4[ch * 32 + lane];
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
          int M_ROWS = kMoeA4Rows>
bool prepare_one() {
  cudaFuncAttributes a{};
  const bool image =
      cudaFuncGetAttributes(&a, k_moe_w4a4_tiles<TERMS, PAIRED, OUT16, MACT, GROUPED, M_ROWS>) == cudaSuccess;
  cudaGetLastError();
  return image && cudaFuncSetAttribute(k_moe_w4a4_tiles<TERMS, PAIRED, OUT16, MACT, GROUPED, M_ROWS>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(sizeof(Smem<TERMS, M_ROWS>))) == cudaSuccess;
}

template <int TERMS, int M_ROWS>
bool prepare_all_rows() {
  return prepare_one<TERMS, true, false, false, false, M_ROWS>() &&
         prepare_one<TERMS, false, false, false, false, M_ROWS>() &&
         prepare_one<TERMS, false, true, false, false, M_ROWS>() &&
         prepare_one<TERMS, true, false, true, false, M_ROWS>() &&
         prepare_one<TERMS, true, false, false, true, M_ROWS>() &&
         prepare_one<TERMS, false, false, false, true, M_ROWS>() &&
         prepare_one<TERMS, false, true, false, true, M_ROWS>() &&
         prepare_one<TERMS, true, false, true, true, M_ROWS>();
}

using RingEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
RingEncodeFn ring_encode_fn() {
  static const RingEncodeFn f = [] {
    void* q = nullptr;
    cudaDriverEntryPointQueryResult r{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
        r != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return RingEncodeFn(nullptr);
    }
    return reinterpret_cast<RingEncodeFn>(q);
  }();
  return f;
}
// A tensor map of the bytes [rows][row_bytes] in boxes of box_bytes by box_rows rows, with the 64-byte swizzle (the
// codes' tiles) or none (the scales); what a box holds past the matrix reads as zeros.
bool ring_map(ring::TmaDesc* d, const void* base, size_t row_bytes, size_t rows, int box_bytes, int box_rows,
              bool swizzled) {
  const RingEncodeFn f = ring_encode_fn();
  if (!f) return false;
  CUtensorMap m;
  const cuuint64_t dim[2] = {cuuint64_t(row_bytes), cuuint64_t(rows)}, str[1] = {cuuint64_t(row_bytes)};
  const cuuint32_t box[2] = {cuuint32_t(box_bytes), cuuint32_t(box_rows)}, es[2] = {1, 1};
  if (f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzled ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(d, &m, sizeof(*d));
  return true;
}

template <int TERMS, bool PAIRED, bool OUT16>
bool ring_prepare_one() {
  cudaFuncAttributes a{};
  const bool image = cudaFuncGetAttributes(&a, ring::k_moe_w4a4_ring<TERMS, PAIRED, OUT16>) == cudaSuccess;
  cudaGetLastError();
  return image && cudaFuncSetAttribute(ring::k_moe_w4a4_ring<TERMS, PAIRED, OUT16>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(ring::kRingSmem<TERMS>)) == cudaSuccess;
}
template <int TERMS>
bool ring_prepare() {
  return ring_encode_fn() != nullptr && ring_prepare_one<TERMS, true, false>() &&
         ring_prepare_one<TERMS, false, false>() && ring_prepare_one<TERMS, false, true>();
}

// The ring's launch of launch_terms' call.  A reason (nothing launched): the driver has no entry point for its TMA
// boxes, the device does not take its kernels, or the weights' plane or K does not fit the boxes; null: launched,
// and counted by where the weights' scales come from (launch_took).
template <int TERMS>
const char* ring_launch(bool paired, const uint8_t* q, const uint8_t* s, const float* inv, int a_rows,
                        const ExpertMat& W, int I_or_H, int K, int pairs_a_row, float beta, float lbeta, bool fuse,
                        float* out, int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, bool out16) {
  static const bool ready = ring_prepare<TERMS>();
  if (!ready)
    return ring_encode_fn() ? "the device does not take the ring's kernels"
                            : "the driver has no cuTensorMapEncodeTiled for the ring's boxes";
  if (reinterpret_cast<uintptr_t>(W.q) & 15) return "the experts' codes are not 16-byte aligned, as TMA boxes are";
  if (K % (2 * kKB)) return "K is not a multiple of the ring's stage of 128 values";
  ring::Params p{};
  const size_t w_rows = size_t(W.n_experts) * W.N;
  const int box_rows = paired ? kBN / 2 : kBN;
  if (!ring_map(&p.b_codes, W.q, size_t(K / 2), w_rows, kKB, box_rows, true))
    return "the driver refuses the tensor map of the experts' codes";
  // The weights' scales in boxes where a row of them is a multiple of 16 bytes (a tensor map's stride) in an aligned
  // plane; else by cp.async, a fallback where their rows are such a multiple (no_boxes: why).
  const char* no_boxes = nullptr;
  if ((K / 16) % 16 == 0) {
    if (reinterpret_cast<uintptr_t>(W.s) & 15) no_boxes = "the scales' plane is not 16-byte aligned, as TMA boxes are";
    else if (!ring_map(&p.b_scales, W.s, size_t(K / 16), w_rows, 16, box_rows, false))
      no_boxes = "the driver refuses the tensor map of the scales";
    else p.sb_boxes = 1;
  }
  p.Aq = q, p.As = s, p.Ar = inv, p.S = W.s, p.RS = W.rs;
  p.tasks = sc->tasks, p.n_tasks = sc->n_tasks, p.pairs = sc->pairs, p.out = out;
  p.a_rows = a_rows, p.N_exp = W.N, p.I_or_H = I_or_H, p.K = K, p.pairs_a_row = pairs_a_row;
  p.ld_out = ld_out, p.fuse = int(fuse), p.situ_beta = beta, p.situ_linear_beta = lbeta;
  const int N_work = paired ? I_or_H : W.N;
  const dim3 grid(ceil_div(N_work, paired ? kBN / 2 : kBN), max_tiles), block(ring::kRingThreads);
  const size_t smem = ring::kRingSmem<TERMS>;
  if (paired) launch_dependent_smem(ring::k_moe_w4a4_ring<TERMS, true, false>, grid, block, smem, L, p);
  else if (out16) launch_dependent_smem(ring::k_moe_w4a4_ring<TERMS, false, true>, grid, block, smem, L, p);
  else launch_dependent_smem(ring::k_moe_w4a4_ring<TERMS, false, false>, grid, block, smem, L, p);
  launch_took(L, p.sb_boxes ? kMoeW4a4Ring : kMoeW4a4RingCp, no_boxes);
  return nullptr;
}

// mact: the block's activation, as SiTU's two betas (kernels.cuh moe_situ_beta) where the fused one is not gpt-oss's
// (moe_act_base: the MACT instance).
template <int TERMS, int M_ROWS>
void launch_terms(bool paired, bool is_down, const uint8_t* q, const uint8_t* s, const float* inv, int a_rows,
                  const ExpertMat& W, int I_or_H, int K, int top_k, const MoeAct& mact, bool fuse, float* out,
                  int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, bool out16,
                  const ExpertGroupTable* gt = nullptr) {
  const int N_work = paired ? I_or_H : W.N;
  const float beta = moe_situ_beta(mact), lbeta = moe_situ_linear_beta(mact);
  const ExpertGroupTable tbl = gt ? *gt : ExpertGroupTable{};
  // Option moe_w4a4_tma: the ring's tiles where its TMA boxes fit the planes; the same bits.  Where the ring does
  // not take the launch the cp.async tiles do, as a fallback (no_ring: why).
  const char* no_ring = nullptr;
  if (opts(L).moe_w4a4_tma) {
    // The ring's boxes are of W's own planes and its tasks of 64 rows at most: a group table's experts lie in other
    // planes, and a task of 128 rows is more than its stages hold.  Its epilogue is SiTU's of the two betas: a fused
    // activation of another kind (moe_act_base: gpt-oss's) is the cp.async tiles', whose MACT instance computes it.
    if (tbl.group_base) {
      no_ring = "the ring reads no paged expert groups";
    } else if (M_ROWS != ring::kRows) {
      no_ring = "the ring takes tasks of 64 rows, not 128";
    } else if (fuse && !moe_act_base(mact)) {
      no_ring = "the ring has no kernel of the block's activation";
    } else {
      no_ring = ring_launch<TERMS>(paired, q, s, inv, a_rows, W, I_or_H, K, is_down ? 1 : top_k, beta, lbeta, fuse,
                                   out, ld_out, sc, max_tiles, L, out16);
      if (!no_ring) return;
    }
  }
  launch_took(L, kMoeW4a4Tiles, no_ring);
  const dim3 grid(ceil_div(N_work, paired ? kBN / 2 : kBN), max_tiles);
  const size_t smem = sizeof(Smem<TERMS, M_ROWS>);
  auto go = [&](auto kernel) {
    launch_dependent_smem(kernel, grid, dim3(kThreads), smem, L, q, s, inv, a_rows, W.q, W.s, W.rs, W.N, I_or_H, K,
                          sc->tasks, sc->n_tasks, sc->pairs, is_down ? 1 : top_k, beta, lbeta, out, ld_out,
                          int(fuse), mact, tbl);
  };
  auto dispatch = [&](auto grp) {
    constexpr bool G = grp.value;
    if (paired && fuse && !moe_act_base(mact)) go(k_moe_w4a4_tiles<TERMS, true, false, true, G, M_ROWS>);
    else if (paired) go(k_moe_w4a4_tiles<TERMS, true, false, false, G, M_ROWS>);
    else if (out16) go(k_moe_w4a4_tiles<TERMS, false, true, false, G, M_ROWS>);
    else go(k_moe_w4a4_tiles<TERMS, false, false, false, G, M_ROWS>);
  };
  if (tbl.group_base) dispatch(std::true_type{});
  else dispatch(std::false_type{});
}

}  // namespace

bool moe_w4a4_supported() {
  static const bool ok = [] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 12 && minor == 0 && prepare_all_rows<kMoeA4Terms, kMoeA4Rows>() &&
           prepare_all_rows<kMoeA4Terms, kMoeA4RowsWide>();
  }();
  return ok;
}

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
                      int tile_rows) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_w4a4_grouped: missing ExpertGroupTable");
  const size_t codes = size_t(kMoeA4Terms) * a_rows * (K / 2), scales = size_t(kMoeA4Terms) * a_rows * (K / 16);
  const uint8_t* s = planes + (codes + 255) / 256 * 256;
  const float* inv = reinterpret_cast<const float*>(s + (scales + 255) / 256 * 256);
  if (out16 && ((ld_out & 1) || (reinterpret_cast<uintptr_t>(out) & 3)))
    throw std::logic_error("moe_w4a4_grouped: binary16 pairs need an even row stride and 4-byte aligned rows");
  if (tile_rows == kMoeA4RowsWide)
    launch_terms<kMoeA4Terms, kMoeA4RowsWide>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse,
                                              out, ld_out, sc, max_tiles, L, out16 && is_down && !paired, &gt);
  else
    launch_terms<kMoeA4Terms, kMoeA4Rows>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, mact, fuse, out,
                                          ld_out, sc, max_tiles, L, out16 && is_down && !paired, &gt);
}

}  // namespace flyx::cuda
