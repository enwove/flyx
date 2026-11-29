// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes of many rows on Q8_0 weights with 8-bit inputs: k_gemm_blocks_q8's sums, bit for bit, on tiles that
// keep the tensor cores busier.  Every output takes, for each block of 32 values of K in order, the exact integer sum of
// its 32 products (mma.sync m16n8k32 s8) as fmaf(sum, row scale * weight scale, acc), from zero again at each run of
// K (gemm_blocks_q8_runs: the shape's), each run then added onto y in order (y = [y +] run 0, + run 1, ...): what
// k_gemm_blocks_q8 adds, in its order, whatever its tile, so a row's bits are the same whichever of the two kernels a
// pass takes (numerics.md C and K).
//
// A block: BM rows x BN columns, WM x WN warps of 16 MI rows x 8 NI columns; spans of SU blocks of K, the rows (int8
// [M][K]) and the weights' codes (int8 [N][K]) staged by cp.async in NS stages, 16-byte chunks of a row swizzled by its
// row (chunk c at c ^ (r & 7)) so ldmatrix reads them without bank conflicts; their scales beside.
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kQ8Window = 256;  // k_gemm_blocks_q8's window: runs start at multiples of it

template <int BM, int BN, int NS, int SU>
struct Q8PassSmem {
  struct Stage {
    alignas(16) int8_t a[BM][SU * 32];
    alignas(16) int8_t b[BN][SU * 32];
    float da[BM][SU];
    uint16_t db[BN][SU];
  };
  Stage st[NS];
};

// chunk c (16 bytes) of row r, swizzled within the row's SU * 2 chunks (SU * 2 >= 8)
template <int SU>
__device__ __forceinline__ int sw(int r, int c) {
  return 16 * (c ^ (r & 7));
}

template <int BM, int BN, int WM, int WN, int NS, int SU>
__global__ void __launch_bounds__(32 * WM * WN)
    k_gemm_q8_0_pass(const int8_t* A, const float* d_a, const int8_t* __restrict__ W, const uint16_t* __restrict__ D,
                     int N, int K, float* y, int ldy, int M, int accumulate, int runs) {
  constexpr int NTH = 32 * WM * WN, MI = BM / (16 * WM), NI = BN / (8 * WN), CH = SU * 2;
  static_assert(CH >= 8 && MI >= 1 && NI >= 2 && NI % 2 == 0, "the tile");
  using S_t = Q8PassSmem<BM, BN, NS, SU>;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = int(blockIdx.x) * BM, n0 = int(blockIdx.y) * BN;
  const int units = K >> 5, spans = (units + SU - 1) / SU;
  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
  auto stage = [&](int j) {
    if (j >= spans) {
      cp_async_commit();
      return;
    }
    auto& S = sm.st[j % NS];
    const int n_s = min(SU, units - SU * j);
    for (int i = tid; i < BM * CH; i += NTH) {  // the rows: zero past M and past the span
      const int r = i / CH, c = i % CH;
      const bool ok = m0 + r < M && c < 2 * n_s;
      cp_async16(&S.a[r][sw<SU>(r, c)], A + (ok ? size_t(m0 + r) * K + size_t(SU) * 32 * j + 16 * c : 0), ok);
    }
    for (int i = tid; i < BN * CH; i += NTH) {  // the codes: zero past N and past the span
      const int r = i / CH, c = i % CH;
      const bool ok = n0 + r < N && c < 2 * n_s;
      cp_async16(&S.b[r][sw<SU>(r, c)], W + (ok ? size_t(n0 + r) * K + size_t(SU) * 32 * j + 16 * c : 0), ok);
    }
    for (int i = tid; i < BM * SU; i += NTH) {
      const int r = i / SU, u = i % SU;
      const bool ok = m0 + r < M && u < n_s;
      cp_async4(&S.da[r][u], d_a + (ok ? size_t(m0 + r) * units + size_t(SU) * j + u : 0), ok);
    }
    for (int i = tid; i < BN * (SU / 2); i += NTH) {  // two scales a copy (units even: 4-byte aligned)
      const int r = i / (SU / 2), u = 2 * (i % (SU / 2));
      const bool ok = n0 + r < N && u < n_s;
      cp_async4(&S.db[r][u], D + (ok ? size_t(n0 + r) * units + size_t(SU) * j + u : 0), ok);
    }
    cp_async_commit();
  };
  // run boundaries in units: k_gemm_blocks_q8's run_start / 32
  const int windows = (K + kQ8Window - 1) / kQ8Window;
  auto run_end_unit = [&](int i) { return min(i * windows / runs * kQ8Window, K) >> 5; };
  int run = 0, run_end = run_end_unit(1);
  auto fold = [&] {  // a run's sums onto y, then from zero again
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int r = m0 + wm * 16 * MI + mi * 16 + g + (e >> 1) * 8;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = n0 + wn * 8 * NI + ni * 8 + 2 * t + j;
            float& v = acc[mi][ni][e + j];
            if (r < M && c < N) {
              float* dst = y + size_t(r) * ldy + c;
              *dst = run == 0 && !accumulate ? v : *dst + v;
            }
            v = 0.f;
          }
      }
  };
  pdl_wait();  // the rows come from the kernel before
#pragma unroll
  for (int p = 0; p < NS - 1; ++p) stage(p);
  for (int j = 0; j < spans; ++j) {
    cp_async_wait<NS - 2>();
    __syncthreads();
    stage(j + NS - 1);
    const auto& S = sm.st[j % NS];
    const int n_s = min(SU, units - SU * j);
#pragma unroll
    for (int s = 0; s < SU; ++s) {
      if (s >= n_s) break;
      uint32_t af[MI][4], bf[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * 16 * MI + mi * 16 + (lane & 15);
        ldmatrix_x4(af[mi], &S.a[r][sw<SU>(r, 2 * s + (lane >> 4))]);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ni += 2) {  // two n8 tiles a load: rows c and c + 8, chunks 2 s and 2 s + 1
        const int c = wn * 8 * NI + ni * 8 + (lane & 7) + ((lane >> 4) << 3);
        uint32_t q[4];
        ldmatrix_x4(q, &S.b[c][sw<SU>(c, 2 * s + ((lane >> 3) & 1))]);
        bf[ni][0] = q[0], bf[ni][1] = q[1], bf[ni + 1][0] = q[2], bf[ni + 1][1] = q[3];
      }
      float da[MI][2], fw[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) da[mi][h] = S.da[wm * 16 * MI + mi * 16 + g + 8 * h][s];
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          fw[ni][jj] = __half2float(__ushort_as_half(S.db[wn * 8 * NI + ni * 8 + 2 * t + jj][s]));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        int C[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_s8_k32_zero(C[ni], af[mi], bf[ni]);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            acc[mi][ni][e] = fmaf(__int2float_rn(C[ni][e]), da[mi][e >> 1] * fw[ni][e & 1], acc[mi][ni][e]);
      }
      if (SU * j + s + 1 == run_end) {  // a run ends with this block of K
        fold();
        run_end = run_end_unit(++run + 1);
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int NS, int SU>
void launch_cfg(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, int runs, const Launch& L) {
  using S_t = Q8PassSmem<BM, BN, NS, SU>;
  auto* kernel = k_gemm_q8_0_pass<BM, BN, WM, WN, NS, SU>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("gemm_q8_0_pass: the device refused its shared memory");
  const Scratch& sc = scratch(L);
  launch_dependent_smem(kernel, dim3(ceil_div(rows, BM), ceil_div(W.rows, BN)), dim3(32 * WM * WN), sizeof(S_t), L,
                        static_cast<const int8_t*>(sc.q8), static_cast<const float*>(sc.q8_scale),
                        reinterpret_cast<const int8_t*>(W.data), W.scales, W.rows, K, y, ldy, rows, int(accumulate),
                        runs);
}

}  // namespace

bool gemm_q8_0_pass_takes(const BlockMat& W, int K, int rows) {
  // narrow matrices leave its tiles' columns idle (200 columns at 600 rows: twice k_gemm_blocks_q8's time)
  return W.q8 && W.dtype == FLYX_DT_GGML_Q8_0 && rows >= kQ8_0PassRows && W.rows >= 1024 && K % 64 == 0;
}

void gemm_q8_0_pass(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  const int runs = gemm_blocks_q8_runs(opts(L).tuning, W.rows, K);
  launch_cfg<128, 128, 4, 4, 2, 4>(W, K, y, ldy, rows, accumulate, runs, L);
}

}  // namespace flyx::cuda
