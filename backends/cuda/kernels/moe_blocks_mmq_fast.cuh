// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prompt kernel of moe_blocks_mma.cuh (k_moe_blocks_q8_mmq) for the types that decode in registers from the file's
// blocks (Q8_0, Q5_0, Q4_0, IQ4_NL; option moe_q8_fast): the same bits from tiles of 64 rows, 128 columns and 64 values
// of K, both operands staged by cp.async three stages deep, XOR-swizzled ldmatrix_x4 loads, 2 x 4 warps (two blocks an
// SM, or one by moe_q8_l1).  Included by moe_blocks_impl.cuh.
#pragma once

#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_blocks_call.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"

namespace flyx::cuda {
namespace {

constexpr int kQ8FastBN = 128;
constexpr int kQ8FastBK = 64;
constexpr int kQ8FastStages = 3;
constexpr int kQ8FastWarps = 8;
constexpr int kQ8FastThreads = 32 * kQ8FastWarps;

template <class F>
constexpr bool kMoeFastType =
    std::is_same_v<F, FQ8_0> || std::is_same_v<F, FQ5_0> || std::is_same_v<F, FQ4_0> || std::is_same_v<F, FIQ4_NL>;

// B's staging of a column and a stage: bytes of weights, the copy that fits their alignment (a Q5_0 row is whole pairs
// of 20-byte blocks: 8; a Q4_0 or IQ4_NL row is whole pairs of 16-byte blocks: 16), and the row step.  48 bytes = 12
// banks: 8 columns' words of nibbles never share a bank.
template <class F>
struct MoeFastB {
  static constexpr int kBytes = kQ8FastBK, kChunk = 16, kRow = kQ8FastBK;
};
template <>
struct MoeFastB<FQ5_0> {
  static constexpr int kBytes = kQ8FastBK / FQ5_0::kValues * FQ5_0::kStride, kChunk = 8, kRow = 48;
};
template <>
struct MoeFastB<FQ4_0> {
  static constexpr int kBytes = kQ8FastBK / FQ4_0::kValues * FQ4_0::kStride, kChunk = 16, kRow = 48;
};
template <>
struct MoeFastB<FIQ4_NL> {
  static constexpr int kBytes = kQ8FastBK / FIQ4_NL::kValues * FIQ4_NL::kStride, kChunk = 16, kRow = 48;
};

template <class F>
struct MoeQ8FastSmem {
  alignas(16) int8_t a[kQ8FastStages][kMmqRows][kQ8FastBK];
  alignas(16) int8_t b[kQ8FastStages][kQ8FastBN][MoeFastB<F>::kRow];
  alignas(16) float da[kQ8FastStages][kMmqRows][2];
  alignas(16) uint16_t db[kQ8FastStages][kQ8FastBN][2];
  int pids[kMmqRows];
  int rids[kMmqRows];
};

__device__ __forceinline__ int q8_swz(int r, int c) { return (c ^ ((r >> 1) & 3)) << 4; }

// What the kernel writes: a projection's pairs in float32 (the down's, or a gate|up's two: activated or raw), the
// down's in binary16 (option moe_pairs_f16: MoeScratch::down16, each rounded once), or a gateless expert's RELU2 in
// the 8 bits the down projection reads (a warp's 32 columns a group of them: I % 32 == 0) without shared memory.
enum class MoeFastOut { gate_up, down, down16, relu2_q8 };

template <class F, MoeFastOut OUT>
__global__ void __launch_bounds__(kQ8FastThreads, 2)
    k_moe_q8_0_mmq_fast(MoeQ8Call a, float* out, int ld_out, bool fuse, MoeQ8Out q8_out) {
  static_assert(kMoeFastType<F>);
  constexpr bool PAIR = OUT == MoeFastOut::gate_up;  // 64 columns of the gate and the same of the up, else 128
  constexpr bool PACKED = !std::is_same_v<F, FQ8_0>;
  constexpr int COLS = PAIR ? kQ8FastBN / 2 : kQ8FastBN;
  constexpr int BB = MoeFastB<F>::kBytes, BC = MoeFastB<F>::kChunk, BCH = BB / BC;
  constexpr int BL = ceil_div(kQ8FastBN * BCH, kQ8FastThreads);  // B copies a thread and stage
  static_assert(BB % BC == 0 && F::kValues == 32);
  pdl_trigger();
  pdl_wait();
  MoeTask t;
  if (!moe_take_task<false>(a, int(blockIdx.y), t)) return;
  const int nb = t.nb;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<MoeQ8FastSmem<F>*>(smem_raw);
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  if (tid < kMmqRows) {
    sm.pids[tid] = tid < nb ? moe_task_pair<false>(a, t, tid) : -1;
    sm.rids[tid] = tid < nb ? sm.pids[tid] / a.row_div : -1;
  }
  __syncthreads();

  const int n0 = int(blockIdx.x) * COLS;
  const int warp_m = warp >> 2;  // 0..1 (32 rows each: 2 slices of 16)
  const int warp_n = warp & 3;   // 0..3 (32 columns side by side, or 16 gate + 16 up)
  const int w_col = COLS / 4 * warp_n;
  const int slices = (nb + 15) >> 4, staged = 16 * slices;
  const bool live = n0 + w_col < a.cols && 2 * warp_m < slices;
  const int units = a.K / 32, ktiles = a.K / kQ8FastBK;
  const MoeRuns runs = moe_runs<F, PAIR>(a, t.expert, n0);

  // Row br of B: a column's first block, in the gate's run or the up's (false: past the matrix or the launch's).
  const auto b_row = [&](int br, MoeColumn& c) {
    const int i = br % COLS;
    const MoeRun& r = br < COLS ? runs.gate : runs.up;
    c = moe_column<F>(r, i);
    return n0 + i < a.cols && i <= r.last;
  };

  // Precompute per-thread cp.async addresses once outside the K loop.
  const int a_chunks = staged * 4;  // <= 256 == kQ8FastThreads
  const int ar_ld = tid >> 2, ac_ld = tid & 3;
  const int a_swz_ld = q8_swz(ar_ld, ac_ld);
  const int a_rid_ld = tid < a_chunks ? sm.rids[ar_ld] : -1;
  const int8_t* const a_src0 = a.x.values + (a_rid_ld >= 0 ? size_t(a_rid_ld) * a.K + 16 * ac_ld : 0);

  const uint8_t* const no_codes = runs.gate.p.codes;  // (a copy that only clears reads nothing)
  const uint8_t* b_src0[BL];
  int b_dst[BL];  // -1: none (the last stripe of a tile that is no multiple of the threads)
  bool b_ok[BL];
#pragma unroll
  for (int j = 0; j < BL; ++j) {
    const int i = tid + kQ8FastThreads * j, br = i / BCH, c = i % BCH;
    const bool in = kQ8FastBN * BCH % kQ8FastThreads == 0 || br < kQ8FastBN;
    MoeColumn col;
    b_ok[j] = b_row(in ? br : 0, col);
    b_src0[j] = b_ok[j] ? col.codes + BC * c : no_codes;
    b_dst[j] = in ? br * MoeFastB<F>::kRow + (PACKED ? BC * c : q8_swz(br, c)) : -1;
  }

  const int da_rid_ld = tid < staged ? sm.rids[tid] : -1;
  const float* const da_src0 = a.x.scales + (da_rid_ld >= 0 ? size_t(da_rid_ld) * units : 0);
  const int db_br = tid - 64;
  MoeColumn db_col{nullptr, runs.gate.p.scales};
  const bool db_ok = tid >= 64 && tid < 64 + kQ8FastBN && b_row(db_br, db_col);
  const uint16_t* const db_src0 = db_ok ? db_col.scales : runs.gate.p.scales;

  auto load_stage = [&](int st, int kt) {
    const size_t k_off = size_t(kt) * kQ8FastBK;
    const size_t u_off = size_t(kt) * 2;
    if (tid < a_chunks) {
      cp_async16(&sm.a[st][ar_ld][a_swz_ld], a_rid_ld >= 0 ? a_src0 + k_off : a_src0, a_rid_ld >= 0);
    }
#pragma unroll
    for (int j = 0; j < BL; ++j) {
      const uint8_t* src = b_ok[j] ? b_src0[j] + size_t(kt) * BB : no_codes;
      if constexpr (PACKED) {
        if (b_dst[j] >= 0) {
          if constexpr (BC == 8) cp_async8(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
          else cp_async16(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
        }
      } else {
        cp_async16(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
      }
    }
    if (tid < staged) {
      cp_async8(&sm.da[st][tid][0], da_rid_ld >= 0 ? da_src0 + u_off : da_src0, da_rid_ld >= 0);
    } else if (tid >= 64 && tid < 64 + kQ8FastBN) {
      cp_async4(&sm.db[st][db_br][0], db_ok ? db_src0 + u_off : db_src0, db_ok);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  const int bt[2] = {w_col, PAIR ? kQ8FastBN / 2 + w_col : w_col + 16};

#pragma unroll
  for (int s = 0; s < kQ8FastStages - 1; ++s) {
    if (s < ktiles) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    const int st = kt % kQ8FastStages;
    cp_async_wait<kQ8FastStages - 2>();
    __syncthreads();
    {
      const int nk = kt + kQ8FastStages - 1;
      if (nk < ktiles) load_stage(nk % kQ8FastStages, nk);
      cp_async_commit();
    }
    if (!live) continue;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t bf[4][2];
      float dw[4][2];
      if constexpr (PACKED) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int8_t* blk = &sm.b[st][bt[ni >> 1] + 8 * (ni & 1) + g][ks * F::kStride];
          if constexpr (std::is_same_v<F, FQ5_0>)
            fragment_of_fifths(reinterpret_cast<const uint8_t*>(blk), t4, 0x10101010u, bf[ni]);
          else if constexpr (std::is_same_v<F, FIQ4_NL>)
            fragment_of_iq4_nl(reinterpret_cast<const uint8_t*>(blk), t4, bf[ni]);
          else
            fragment_of_nibbles(reinterpret_cast<const uint8_t*>(blk), t4, 0x08080808u, bf[ni]);
        }
      } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r = bt[p] + (lane & 7) + 8 * (lane >> 4);
          const int c = 2 * ks + ((lane >> 3) & 1);
          uint32_t b4[4];
          ldmatrix_x4(b4, &sm.b[st][r][q8_swz(r, c)]);
          bf[2 * p][0] = b4[0], bf[2 * p][1] = b4[1];
          bf[2 * p + 1][0] = b4[2], bf[2 * p + 1][1] = b4[3];
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int br = bt[ni >> 1] + 8 * (ni & 1) + 2 * t4;
        dw[ni][0] = half_of(sm.db[st][br][ks]);
        dw[ni][1] = half_of(sm.db[st][br + 1][ks]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int sl = 2 * warp_m + mi;
        if (sl >= slices) break;
        uint32_t af[4];
        const int ar = sl * 16 + (lane & 15), ac = 2 * ks + (lane >> 4);
        ldmatrix_x4(af, &sm.a[st][ar][q8_swz(ar, ac)]);
        const float dr[2] = {sm.da[st][sl * 16 + g][ks], sm.da[st][sl * 16 + g + 8][ks]};
        int c0[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
          mma_s8_k32_zero(c0[ni], af, bf[ni]);
#else
          c0[ni][0] = c0[ni][1] = c0[ni][2] = c0[ni][3] = kMagicBits;
          mma_s8_k32(c0[ni], af, bf[ni]);
#endif
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int h = e4 >> 1, c = e4 & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
            const float s0f = __int2float_rn(c0[ni][e4]);
#else
            const float s0f = __int_as_float(c0[ni][e4]) - kMagic;
#endif
            acc[mi][ni][e4] = fmaf(s0f, dr[h] * dw[ni][c], acc[mi][ni][e4]);
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;

  const float rs = runs.gate.p.gain();
  if constexpr (OUT == MoeFastOut::relu2_q8) {
    const float limit = a.act.act.b;
    const int grp = (n0 + w_col) >> 5;
    const int i_units = a.cols >> 5;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int sl = 2 * warp_m + mi;
      if (sl >= slices) break;
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = sl * 16 + g + 8 * hr;
        const bool valid = r < nb;
        float rv0[4], rv1[4];
        float mx = 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          rv0[ni] = valid ? relu2(acc[mi][ni][2 * hr] * rs, limit) : 0.f;
          rv1[ni] = valid ? relu2(acc[mi][ni][2 * hr + 1] * rs, limit) : 0.f;
          mx = fmaxf(mx, fmaxf(fabsf(rv0[ni]), fabsf(rv1[ni])));
        }
        // All 32 warp lanes execute shuffles; each 4-lane t4 group shares row r and reduces all 32 cols of grp.
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float dg = mx / 127.f;
        int q0[4], q1[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          q0[ni] = q8_of(rv0[ni], dg);
          q1[ni] = q8_of(rv1[ni], dg);
        }
        int s0 = 0, s1 = 0;
        if (q8_out.q8_s) {
          s0 = q0[0] + q1[0] + q0[1] + q1[1];
          s1 = q0[2] + q1[2] + q0[3] + q1[3];
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
          s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        }
        if (valid) {
          const size_t pid = size_t(sm.pids[r]);
          int8_t* dst = q8_out.q8_a + pid * a.cols + n0 + w_col;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const uint16_t pair =
                uint16_t(uint8_t(int8_t(q0[ni]))) | (uint16_t(uint8_t(int8_t(q1[ni]))) << 8);
            *reinterpret_cast<uint16_t*>(dst + 8 * ni + 2 * t4) = pair;
          }
          if (t4 == 0) {
            q8_out.q8_d[pid * i_units + grp] = dg;
            if (q8_out.q8_s) {
              const size_t s_at = (pid * i_units + grp) * 2;
              q8_out.q8_s[s_at] = dg * float(s0);
              q8_out.q8_s[s_at + 1] = dg * float(s1);
            }
          }
        }
      }
    }
    return;
  }
  const float rs_u = runs.up.p.gain();
  const bool vec2 = (ld_out & 1) == 0 && (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int sl = 2 * warp_m + mi;
    if (sl >= slices) break;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = sl * 16 + g + 8 * hr;
      if (r >= nb) continue;
      float* o = out + size_t(sm.pids[r]) * ld_out;
#pragma unroll
      for (int ni = 0; ni < (PAIR ? 2 : 4); ++ni) {
        const int col0 = n0 + w_col + 8 * ni + 2 * t4;
        if (col0 >= a.cols) continue;
        const float v0 = acc[mi][ni][2 * hr] * rs;
        const float v1 = acc[mi][ni][2 * hr + 1] * rs;
        if constexpr (OUT == MoeFastOut::down16) {
          auto clamp_f16 = [](float x) { return isfinite(x) ? fminf(fmaxf(x, -65504.f), 65504.f) : x; };
          const float c0 = clamp_f16(v0), c1 = clamp_f16(v1);
          __half* o16 = reinterpret_cast<__half*>(out) + size_t(sm.pids[r]) * ld_out;
          if (col0 + 1 < a.cols && ((size_t(sm.pids[r]) * ld_out + col0) & 1) == 0) {
            *reinterpret_cast<__half2*>(o16 + col0) = __floats2half2_rn(c0, c1);
          } else {
            o16[col0] = __float2half_rn(c0);
            if (col0 + 1 < a.cols) o16[col0 + 1] = __float2half_rn(c1);
          }
        } else if constexpr (!PAIR) {
          if (vec2 && col0 + 1 < a.cols) {
            *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
          } else {
            o[col0] = v0;
            if (col0 + 1 < a.cols) o[col0 + 1] = v1;
          }
        } else if (fuse) {
          const float r0 = situ_val(v0, acc[mi][ni + 2][2 * hr] * rs_u, a.act.beta, a.act.linear_beta);
          if (col0 + 1 < a.cols) {
            const float r1 = situ_val(v1, acc[mi][ni + 2][2 * hr + 1] * rs_u, a.act.beta, a.act.linear_beta);
            if (vec2) *reinterpret_cast<float2*>(o + col0) = make_float2(r0, r1);
            else o[col0] = r0, o[col0 + 1] = r1;
          } else {
            o[col0] = r0;
          }
        } else {
          const float u0 = acc[mi][ni + 2][2 * hr] * rs_u;
          const float u1 = acc[mi][ni + 2][2 * hr + 1] * rs_u;
          if (vec2 && col0 + 1 < a.cols && (a.cols & 1) == 0 && col0 + 1 + a.cols < a.w.N) {
            *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
            *reinterpret_cast<float2*>(o + col0 + a.cols) = make_float2(u0, u1);
          } else {
            o[col0] = v0;
            if (col0 + a.cols < a.w.N) o[col0 + a.cols] = u0;
            if (col0 + 1 < a.cols) {
              o[col0 + 1] = v1;
              if (col0 + 1 + a.cols < a.w.N) o[col0 + 1 + a.cols] = u1;
            }
          }
        }
      }
    }
  }
}

template <class F, MoeFastOut OUT>
void launch_mmq_fast(const MoeQ8Call& a, int max_tiles, bool fuse, const Launch& L, float* out, int ld_out,
                     const MoeQ8Out& q8_out = {}) {
  constexpr size_t smem = sizeof(MoeQ8FastSmem<F>);
  static const bool ready = set_dynamic_smem(k_moe_q8_0_mmq_fast<F, OUT>, smem);
  (void)ready;
  // The GPU table's moe_q8_l1: shared memory for one block an SM, the rest of it L1 (the driver's choice holds two).
  const int carveout = gemm_tuning_moe_q8_l1(opts(L).tuning) ? one_block_carveout(smem) : -1;
  const dim3 grid(ceil_div(a.cols, OUT == MoeFastOut::gate_up ? kQ8FastBN / 2 : kQ8FastBN), max_tiles);
  launch_dependent_carved(k_moe_q8_0_mmq_fast<F, OUT>, grid, dim3(kQ8FastThreads), smem, carveout, L, a, out, ld_out,
                          fuse, q8_out);
}
// Whether the kernel takes the call (a fused activation: SiTU's of two betas; gpt-oss's has no instance).
template <class F>
bool moe_mmq_fast_takes(const MoeQ8Call& a, const Launch& L) {
  return kMoeFastType<F> && opts(L).moe_q8_fast && a.K % kQ8FastBK == 0;
}

// Gateless experts' up, its RELU2 straight into the down projection's 8 bits.
template <class F>
void moe_blocks_gu_mmq_q8out(const MoeGateUp& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L) {
  const MoeQ8Call a = moe_call(moe_q8_rows(*sc), p, sc, false);
  if (!p.W.blk.q8 || p.act.kind != FLYX_MOE_RELU2 || p.W.N != p.I || !p.out_q8.q8_d || p.I % 32 != 0 ||
      run.max_tiles <= 0 || !moe_mmq_fast_takes<F>(a, L))
    throw std::logic_error("moe_gate_up: 8-bit activations of a prompt pass outside moe_mmq_fast_q8out_takes");
  launch_mmq_fast<F, MoeFastOut::relu2_q8>(a, run.max_tiles, false, L, nullptr, 0, p.out_q8);
}

}  // namespace
}  // namespace flyx::cuda
