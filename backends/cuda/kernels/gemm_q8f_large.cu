// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Large-row prefill INT8 Tensor-Core GEMM with float32 per-32 block scales and TMA loads (sm_120a, trial_large_row_ffn):
//   1) gemm_q8f_large:        y [M][ldy] (=|+=) A W^T
//   2) gemm_q8f_large_glu_q8: out_q8 [M][I], out_scale [M][I/32] = q8_1(silu(A W_gate^T) * (A W_up^T))
//
// Operands: A codes int8 [M][K] with float32 scales [M][K/32], W codes int8 [N][K] (or [2*I][K] for GLU, gate in
// [0..I) and up in [I..2*I)) with float32 scales [N][K/32].  Each output accumulates K in fixed ascending 32-value
// block order (fmaf(float(exact s8x s8->s32 dot), da * dw, acc)), independent of M and CTA order (Gate 4).
//
// Tile & scheduling design (inspired by Basalt's TMA warp-specialized prefill GEMMs, docs/prior-art.md):
//   - 128 rows x 128 weight columns x 128 K per stage (for GLU: 64 gate + 64 up columns), 2-stage mbarrier ring.
//   - 8 consumer warps (4 x 2, 32 rows x 64 columns each; for GLU: 32 rows x (32 gate + 32 up) so 4 lanes of a row
//     hold one exact 32-element Q8_1 group) + 1 producer warp issuing 128B-swizzled 64x128 TMA loads and 16B cp.async
//     scale loads.
//   - 2D L2-swizzled CTA order (groups of 8 M-tiles = 1024 rows swept across N) pins active A and W tiles inside L2
//     so per-row throughput stays flat from 1024 to 32768 rows instead of thrashing L2 past 4096 rows.
#include <cuda.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBT = 128;          // token rows per CTA
constexpr int kBN = 128;          // weight rows per CTA (for GLU: 64 gate + 64 up)
constexpr int kBK = 128;          // K values per stage (4 x 32-element Q8 blocks; 128B TMA swizzle width)
constexpr int kStages = 2;
constexpr int kConsumers = 8;     // warps 4..11: 4 x 2 of 32 x 64
constexpr int kProducerWarps = 4; // warpgroup 0 (warps 0..3): releases regs to consumers; warp 0 issues TMA + cp.async
constexpr int kProducerThreads = 32 * kProducerWarps;
constexpr int kThreads = 32 * (kProducerWarps + kConsumers);
constexpr int kGroupM = 8;        // L2-swizzle strip height in M-tiles (8 * 128 = 1024 rows)
constexpr unsigned kTileBytes = (kBT + kBN) * kBK;

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "TmaMap size must match CUtensorMap");

struct Params {
  TmaMap a;                 // A codes [M][K], box 64 x 128
  TmaMap w0;                // W codes [N][K] (or W_gate [I][K] for GLU), box 64 x 128
  TmaMap w1;                // W_up [I][K] for GLU (unused for non-GLU), box 64 x 128
  const float* a_scale;     // [M][K / 32]
  const float* w_scale;     // [N][K / 32] (or [2*I][K / 32] for GLU)
  float* y;                 // non-GLU output [M][ldy]
  int8_t* out_q8;           // GLU output codes [M][I]
  float* out_scale;         // GLU output scales [M][I / 32]
  int ldy, M, N, I, K, accumulate;
  int tm, tn;               // grid tile counts along M and N (or I/64 for GLU)
};

// Shared memory, aligned to 1024 bytes (128-byte swizzle period).
struct Smem {
  uint8_t a[kStages][kBT * kBK];    // 2 * 16384 = 32768 B (sm.a[0] reused in GLU epilogue for 128x64 int8 staging)
  uint8_t w[kStages][kBN * kBK];    // 2 * 16384 = 32768 B
  float as[kStages][kBT][4];        // 2 * 2048  = 4096 B
  float ws[kStages][kBN][4];        // 2 * 2048  = 4096 B
  unsigned long long full[kStages], empty[kStages];
};
constexpr size_t kSmem = sizeof(Smem) + 1024;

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
__device__ __forceinline__ void cp_async_landed_arrive(unsigned long long* b) {
  asm volatile("cp.async.wait_all;" ::: "memory");
  mb_arrive(b);
}
__device__ __forceinline__ void cp_async_16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(saddr(dst)), "l"(src), "r"(ok ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const TmaMap* map, int x, int y, unsigned long long* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          saddr(dst)),
      "l"(map), "r"(x), "r"(y), "r"(saddr(bar))
      : "memory");
}
__device__ __forceinline__ int swz(int r, int b) { return r * kBK + ((((b >> 4) ^ (r & 7)) << 4) | (b & 15)); }
__device__ __forceinline__ void mma_s8_zero(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

template <bool GLU>
__global__ void __launch_bounds__(kThreads, 1) k_gemm_q8f_large(const __grid_constant__ Params p) {
  extern __shared__ unsigned char raw[];
  Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // 2D L2-swizzled CTA tile coordinates: strips of up to kGroupM M-tiles sweep across N.
  const int group_m = min(kGroupM, p.tm);
  const int tiles_per_strip = group_m * p.tn;
  const int strip = int(blockIdx.x) / tiles_per_strip;
  const int in_strip = int(blockIdx.x) % tiles_per_strip;
  const int m_first = strip * group_m;
  const int m_rows = min(group_m, p.tm - m_first);
  const int mt = m_first + (in_strip % m_rows);
  const int nt = in_strip / m_rows;

  const int t0 = mt * kBT;
  const int n0 = GLU ? nt * 64 : nt * kBN;
  const int ktiles = p.K / kBK, units = p.K / 32;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mb_init(&sm.full[s], 1 + 32);
      mb_init(&sm.empty[s], kConsumers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  if (tid < kProducerThreads) {  // producer warpgroup: release registers to consumers; warp 0 issues TMA + cp.async
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid >= 32) return;
    for (int kt = 0; kt < ktiles; ++kt) {
      const int s = kt % kStages;
      if (kt >= kStages) mb_wait(&sm.empty[s], ((kt / kStages) - 1) & 1);
      if (lane == 0) {
        mb_expect_tx(&sm.full[s], kTileBytes);
        tma_2d(sm.a[s], &p.a, kt * kBK, t0, &sm.full[s]);
        tma_2d(sm.a[s] + 64 * kBK, &p.a, kt * kBK, t0 + 64, &sm.full[s]);
        if constexpr (GLU) {
          tma_2d(sm.w[s], &p.w0, kt * kBK, n0, &sm.full[s]);
          tma_2d(sm.w[s] + 64 * kBK, &p.w1, kt * kBK, n0, &sm.full[s]);
        } else {
          tma_2d(sm.w[s], &p.w0, kt * kBK, n0, &sm.full[s]);
          tma_2d(sm.w[s] + 64 * kBK, &p.w0, kt * kBK, n0 + 64, &sm.full[s]);
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int r = lane + 32 * h;
        const bool ta = t0 + r < p.M;
        cp_async_16(sm.as[s][r], p.a_scale + size_t(ta ? t0 + r : 0) * units + 4 * kt, ta);
        if constexpr (GLU) {
          const int branch = r >> 6;  // 0: gate [0..63], 1: up [64..127]
          const int col = n0 + (r & 63);
          const bool tw = col < p.I;
          const int w_row = branch * p.I + col;
          cp_async_16(sm.ws[s][r], p.w_scale + size_t(tw ? w_row : 0) * units + 4 * kt, tw);
        } else {
          const bool tw = n0 + r < p.N;
          cp_async_16(sm.ws[s][r], p.w_scale + size_t(tw ? n0 + r : 0) * units + 4 * kt, tw);
        }
      }
      cp_async_landed_arrive(&sm.full[s]);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  // Consumer warp (cwarp in 0..7; wm in 0..3 -> 32 rows; wn in 0..1 -> 64 cols, or 32 gate + 32 up cols for GLU).
  const int cwarp = warp - kProducerWarps;
  const int wm = cwarp >> 1, wn = cwarp & 1, g = lane >> 2, t = lane & 3;
  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;

  auto load_a = [&](int s, int u, uint32_t (&af)[2][4]) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      ldmatrix_x4(af[mi], sm.a[s] + swz(wm * 32 + mi * 16 + (lane & 15), u * 32 + (lane >> 4) * 16));
  };
  auto load_b_half = [&](int s, int u, int half, uint32_t (&bf)[4][2]) {
#pragma unroll
    for (int p2 = 0; p2 < 2; ++p2) {
      const int np = half * 2 + p2;
      uint32_t b4[4];
      const int r = GLU ? ((np >> 1) * 64 + wn * 32 + (np & 1) * 16 + (lane & 7) + ((lane >> 4) << 3))
                        : (wn * 64 + np * 16 + (lane & 7) + ((lane >> 4) << 3));
      ldmatrix_x4(b4, sm.w[s] + swz(r, u * 32 + ((lane >> 3) & 1) * 16));
      bf[2 * p2][0] = b4[0];
      bf[2 * p2][1] = b4[1];
      bf[2 * p2 + 1][0] = b4[2];
      bf[2 * p2 + 1][1] = b4[3];
    }
  };

#pragma unroll 1
  for (int kt = 0; kt < ktiles; ++kt) {
    const int s = kt % kStages;
    mb_wait(&sm.full[s], (kt / kStages) & 1);
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      uint32_t af[2][4];
      load_a(s, u, af);
      float da[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) da[mi][h] = sm.as[s][wm * 32 + mi * 16 + g + 8 * h][u];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t bf[4][2];
        load_b_half(s, u, half, bf);
        float dw[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int ni = half * 4 + q;
          const int base = GLU ? ((ni >> 2) * 64 + wn * 32 + (ni & 3) * 8 + 2 * t)
                               : (wn * 64 + ni * 8 + 2 * t);
          dw[q][0] = sm.ws[s][base][u];
          dw[q][1] = sm.ws[s][base + 1][u];
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int c[4][4];
#pragma unroll
          for (int q = 0; q < 4; ++q) mma_s8_zero(c[q], af[mi], bf[q][0], bf[q][1]);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int ni = half * 4 + q;
#pragma unroll
            for (int e = 0; e < 4; ++e)
              acc[mi][ni][e] = fmaf(__int2float_rn(c[q][e]), da[mi][e >> 1] * dw[q][e & 1], acc[mi][ni][e]);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty[s]);
  }

  if constexpr (GLU) {
    // Wait until all 8 consumer warps finish reading sm.a before reusing sm.a[0] as a 128 x 64 int8 staging tile.
    asm volatile("bar.sync 1, %0;" ::"n"(kConsumers * 32) : "memory");
    int8_t* sm_out = reinterpret_cast<int8_t*>(sm.a[0]);
    const int c_base = n0 + wn * 32;  // 32-aligned Q8_1 group start
    const int out_units = p.I >> 5;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = wm * 32 + mi * 16 + g + 8 * h;
        const int r_glb = t0 + r_loc;
        float val[4][2];
        float amax = 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int c = c_base + ni * 8 + 2 * t;
          const float g0 = acc[mi][ni][2 * h], u0 = acc[mi][ni + 4][2 * h];
          const float g1 = acc[mi][ni][2 * h + 1], u1 = acc[mi][ni + 4][2 * h + 1];
          val[ni][0] = c < p.I ? silu(g0) * u0 : 0.f;
          val[ni][1] = c + 1 < p.I ? silu(g1) * u1 : 0.f;
          amax = fmaxf(amax, fmaxf(fabsf(val[ni][0]), fabsf(val[ni][1])));
        }
        // Reduce amax across the 4 lanes (t = 0..3) owning the 32 elements of this row's Q8_1 group.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float dg = amax / 127.f;
        if (r_glb < p.M && c_base < p.I) {
          if (t == 0) p.out_scale[size_t(r_glb) * out_units + (c_base >> 5)] = dg;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int c_loc = wn * 32 + ni * 8 + 2 * t;
            sm_out[r_loc * 64 + c_loc] = int8_t(q8_of(val[ni][0], dg));
            sm_out[r_loc * 64 + c_loc + 1] = int8_t(q8_of(val[ni][1], dg));
          }
        }
      }
    }
    __syncwarp();
    // Coalesced 32-byte row writes from this warp's 32 x 32 tile (8 lanes x 4 bytes per row).
    const int sub = lane & 7, r_in_4 = lane >> 3;
    const int c_glb = c_base + 4 * sub;
    if (c_glb < p.I) {
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int r_loc = wm * 32 + step * 4 + r_in_4;
        const int r_glb = t0 + r_loc;
        if (r_glb < p.M) {
          *reinterpret_cast<uint32_t*>(p.out_q8 + size_t(r_glb) * p.I + c_glb) =
              *reinterpret_cast<const uint32_t*>(sm_out + r_loc * 64 + wn * 32 + 4 * sub);
        }
      }
    }
  } else {
    // Non-GLU float32 epilogue.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = t0 + wm * 32 + mi * 16 + g + 8 * h;
        if (r >= p.M) continue;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c = n0 + wn * 64 + ni * 8 + 2 * t;
          float* dst = p.y + size_t(r) * p.ldy + c;
          float v0 = acc[mi][ni][2 * h];
          float v1 = acc[mi][ni][2 * h + 1];
          if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
            if (p.accumulate) {
              const float2 y0 = *reinterpret_cast<const float2*>(dst);
              v0 = y0.x + v0;
              v1 = y0.y + v1;
            }
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (c < p.N) dst[0] = p.accumulate ? dst[0] + v0 : v0;
            if (c + 1 < p.N) dst[1] = p.accumulate ? dst[1] + v1 : v1;
          }
        }
      }
  }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
  static const EncodeFn f = [] {
    void* q = nullptr;
    cudaDriverEntryPointQueryResult r{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
        r != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return EncodeFn(nullptr);
    }
    return reinterpret_cast<EncodeFn>(q);
  }();
  return f;
}

bool map_codes(TmaMap* m, const void* base, int K, int rows) {
  const EncodeFn f = encode_fn();
  if (!f) return false;
  CUtensorMap cm;
  const cuuint64_t dim[2] = {cuuint64_t(K), cuuint64_t(rows)}, stride[1] = {cuuint64_t(K)};
  const cuuint32_t box[2] = {kBK, 64}, es[2] = {1, 1};
  if (f(&cm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, stride, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(m, &cm, sizeof(*m));
  return true;
}

}  // namespace

bool gemm_q8f_large_supported() {
  constexpr int kDevices = 64;
  static std::atomic<int8_t> known[kDevices] = {};
  static std::mutex mu;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevices) {
    cudaGetLastError();
    return false;
  }
  if (const int8_t k = known[dev].load(std::memory_order_acquire)) return k == 2;
  std::lock_guard<std::mutex> lock(mu);
  if (const int8_t k = known[dev].load(std::memory_order_relaxed)) return k == 2;
  const bool ok = [dev] {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return gemm_q8_0_tma_probe_ok(
        major, minor, [] { return encode_fn() != nullptr; },
        [](int i) {
          cudaFuncAttributes a{};
          return (i == 0 ? cudaFuncGetAttributes(&a, k_gemm_q8f_large<false>)
                         : cudaFuncGetAttributes(&a, k_gemm_q8f_large<true>)) == cudaSuccess;
        },
        [](int i) {
          return (i == 0 ? cudaFuncSetAttribute(k_gemm_q8f_large<false>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem))
                         : cudaFuncSetAttribute(k_gemm_q8f_large<true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem))) ==
                 cudaSuccess;
        },
        [] { cudaGetLastError(); });
  }();
  known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

bool gemm_q8f_large(const int8_t* A, const float* a_scale, const int8_t* W, const float* w_scale, int N, int K,
                    float* y, int ldy, int M, bool accumulate, cudaStream_t st) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K < kBK || (K % kBK) != 0 || !al16(A) || !al16(W) || !al16(a_scale) || !al16(w_scale) ||
      !gemm_q8f_large_supported())
    return false;
  Params p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w0, W, K, N)) return false;
  p.a_scale = a_scale;
  p.w_scale = w_scale;
  p.y = y;
  p.ldy = ldy;
  p.M = M;
  p.N = N;
  p.I = 0;
  p.K = K;
  p.accumulate = int(accumulate);
  p.tm = (M + kBT - 1) / kBT;
  p.tn = (N + kBN - 1) / kBN;
  const dim3 grid(p.tm * p.tn);
  k_gemm_q8f_large<false><<<grid, kThreads, kSmem, st>>>(p);
  return true;
}

bool gemm_q8f_large_glu_q8(const int8_t* A, const float* a_scale, const int8_t* W, const float* w_scale, int I, int K,
                           int8_t* out_q8, float* out_scale, int M, cudaStream_t st) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || I < 32 || (I % 32) != 0 || K < kBK || (K % kBK) != 0 || !al16(A) || !al16(W) || !al16(a_scale) ||
      !al16(w_scale) || !al16(out_q8) || !gemm_q8f_large_supported())
    return false;
  Params p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w0, W, K, I) || !map_codes(&p.w1, W + size_t(I) * K, K, I))
    return false;
  p.a_scale = a_scale;
  p.w_scale = w_scale;
  p.out_q8 = out_q8;
  p.out_scale = out_scale;
  p.M = M;
  p.N = 2 * I;
  p.I = I;
  p.K = K;
  p.accumulate = 0;
  p.tm = (M + kBT - 1) / kBT;
  p.tn = (I + 63) / 64;
  const dim3 grid(p.tm * p.tn);
  k_gemm_q8f_large<true><<<grid, kThreads, kSmem, st>>>(p);
  return true;
}

}  // namespace flyx::cuda
