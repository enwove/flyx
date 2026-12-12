// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Q8_0 weights' prefill GEMM on 8-bit inputs with TMA loads (option q8_tma, sm_120a): y [M][ldy] (=|+=) A W^T, A the
// pass's rows as blocks_stage leaves them (codes [M][K], float32 scales [M][K/32]), W the packed Q8_0 planes (codes
// [N][K], binary16 scales [N][K/32]).  The bits of k_gemm_blocks_q8<FQ8_0> (every configuration): each output adds
// its 32-value blocks in ascending K as fmaf(float(exact integer dot), d_a * d_w, acc) within the runs of K
// gemm_blocks_q8_runs fixes, and the runs onto y in order ((y +) run 0 + run 1 + ...).
//
// Unified-warp TMA design (extending Basalt's prompt Q8 GEMM, docs/prior-art.md): all 8 warps (256 threads) compute
// MMA tiles while tid == 0 issues 128-byte-swizzled TMA 2D code loads and tid < max(BT, BN) issues scale cp.async
// with non-blocking cp.async.mbarrier.arrive.noinc into an mbarrier ring.  Keeping 8 warps avoids the 5-warp/9-warp
// register-file quantization cliffs so RUNS=true keeps running totals in registers with zero spills:
//   - 64 x 128 x 128 (WM=2, WN=4, MI=2, NI=4, 3 stages, 79 KiB SMEM, 1 CTA/SM, 255 regs/thread) when the grid fills
//     the device's SMs: halves A code L2 traffic and runs 3-deep TMA prefetching.
//   - 64 x 64 x 128 (WM=4, WN=2, MI=1, NI=4, 2 stages, 35 KiB SMEM, 2 CTAs/SM = 16 warps/SM, 128 regs/thread) for
//     smaller grids where finer block granularity keeps SMs busy.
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

constexpr int kBK = 128;         // values of K a stage: four Q8_0 blocks, one 128-byte swizzled row
constexpr int kWindowK = 256;    // gemm_blocks_q8_runs's window: runs are whole windows (two stages)

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the driver's map");

struct Params {
  TmaMap a, w;             // codes of A [M][K] and W [N][K], boxes of 64 rows x 128 bytes
  const float* a_scale;    // [M][K / 32]
  const uint16_t* w_scale; // [N][K / 32] binary16
  float* y;
  int ldy, M, N, K, runs, accumulate;
};

// The shared memory, from a 1024-byte boundary (the 128-byte swizzle's period).
template <int BT, int BN, int STAGES>
struct SmemT {
  uint8_t a[STAGES][BT * kBK];
  uint8_t w[STAGES][BN * kBK];
  float as[STAGES][BT][4];     // the stage's four A scales a row
  uint16_t ws[STAGES][BN][4];  // the stage's four W scales a row
  unsigned long long full[STAGES], empty[STAGES];
};
template <int BT, int BN, int STAGES>
constexpr size_t kSmemBytes = sizeof(SmemT<BT, BN, STAGES>) + 1024;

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
// This thread's earlier cp.async copies signal one arrival on b when they land, without stalling the issuing thread.
__device__ __forceinline__ void cp_async_arrive_noinc(unsigned long long* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void cp_async_n(void* dst, const void* src, int bytes, bool ok) {
  if (bytes == 16)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(saddr(dst)), "l"(src), "r"(ok ? 16 : 0)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(saddr(dst)), "l"(src), "r"(ok ? 8 : 0)
                 : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const TmaMap* map, int x, int y, unsigned long long* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          saddr(dst)),
      "l"(map), "r"(x), "r"(y), "r"(saddr(bar))
      : "memory");
}
__device__ __forceinline__ void mma_s8_zero(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// Unified-warp TMA Q8_0 GEMM: BT = 16 * MI * WM, BN = 8 * NI * WN (NI even). Every warp computes; tid == 0 issues
// TMA 2D code loads and tid < max(BT, BN) issues scale cp.async into a STAGES-deep mbarrier ring. Keeping total in
// registers avoids mid-K y flushes even when RUNS is true.
template <bool RUNS, int BT, int BN, int WM, int WN, int STAGES, int MIN_CTAS>
__global__ void __launch_bounds__(32 * WM * WN, MIN_CTAS) k_gemm_q8_0_tma_u(const __grid_constant__ Params p) {
  constexpr int MI = BT / (16 * WM), NI = BN / (8 * WN);
  static_assert(BT == 16 * MI * WM && BN == 8 * NI * WN && (NI % 2) == 0 && (BT % 64) == 0 && (BN % 64) == 0 &&
                STAGES >= 2);
  constexpr int kWarps = WM * WN;
  constexpr int kScaleThreads = BT > BN ? BT : BN;
  constexpr unsigned kTileBytes = unsigned(BT + BN) * kBK;
  using Smem = SmemT<BT, BN, STAGES>;
  extern __shared__ unsigned char raw[];
  Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT;
  const int ktiles = p.K / kBK, units = p.K / 32;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mb_init(&sm.full[s], 1 + kScaleThreads);
      mb_init(&sm.empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  auto issue_stage = [&](int kt) {
    const int s = kt % STAGES;
    if (tid < kScaleThreads) {
      if (kt >= STAGES) mb_wait(&sm.empty[s], ((kt / STAGES) - 1) & 1);
      if (tid == 0) {
        mb_expect_tx(&sm.full[s], kTileBytes);
#pragma unroll
        for (int b = 0; b < BT; b += 64) tma_2d(sm.a[s] + b * kBK, &p.a, kt * kBK, t0 + b, &sm.full[s]);
#pragma unroll
        for (int b = 0; b < BN; b += 64) tma_2d(sm.w[s] + b * kBK, &p.w, kt * kBK, n0 + b, &sm.full[s]);
      }
      if (tid < BT) {
        const bool ta = t0 + tid < p.M;
        cp_async_n(sm.as[s][tid], p.a_scale + size_t(ta ? t0 + tid : 0) * units + 4 * kt, 16, ta);
      }
      if (tid < BN) {
        const bool tw = n0 + tid < p.N;
        cp_async_n(sm.ws[s][tid], p.w_scale + size_t(tw ? n0 + tid : 0) * units + 4 * kt, 8, tw);
      }
      cp_async_arrive_noinc(&sm.full[s]);
    }
  };

#pragma unroll
  for (int kt = 0; kt < STAGES - 1; ++kt)
    if (kt < ktiles) issue_stage(kt);

  const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
  float acc[MI][NI][4], total[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = total[mi][ni][e] = 0.f;

  const int windows = (p.K + kWindowK - 1) / kWindowK;
  auto run_end_tile = [&](int i) { return min((i + 1) * windows / p.runs * kWindowK, p.K) / kBK; };
  int run = 0, run_end = run_end_tile(0);

  const int a_row0 = wm * (16 * MI) + (lane & 15), ha = lane >> 4, x7 = lane & 7;
  const int b_row0 = wn * (8 * NI) + (lane & 7) + ((lane >> 4) << 3), hb = (lane >> 3) & 1;

  auto load_frags = [&](int s, int u, uint32_t (&af)[MI][4], uint32_t (&bf)[NI][2]) {
    const int a_col = ((2 * u + ha) ^ x7) << 4;
    const int b_col = ((2 * u + hb) ^ x7) << 4;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldmatrix_x4(af[mi], sm.a[s] + (a_row0 + mi * 16) * kBK + a_col);
#pragma unroll
    for (int np = 0; np < NI / 2; ++np) {
      uint32_t b4[4];
      ldmatrix_x4(b4, sm.w[s] + (b_row0 + np * 16) * kBK + b_col);
      bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1], bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
    }
  };

  for (int kt = 0; kt < ktiles; ++kt) {
    if (kt + STAGES - 1 < ktiles) issue_stage(kt + STAGES - 1);
    const int s = kt % STAGES;
    mb_wait(&sm.full[s], (kt / STAGES) & 1);
    float4 sa[MI][2];
    uint2 sw[NI][2];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        sa[mi][h] = *reinterpret_cast<const float4*>(sm.as[s][wm * (16 * MI) + mi * 16 + g + 8 * h]);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        sw[ni][j] = *reinterpret_cast<const uint2*>(sm.ws[s][wn * (8 * NI) + ni * 8 + 2 * t + j]);
    uint32_t af[2][MI][4], bf[2][NI][2];
    load_frags(s, 0, af[0], bf[0]);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int cur = u & 1;
      if (u + 1 < 4) load_frags(s, u + 1, af[cur ^ 1], bf[cur ^ 1]);
      float da[MI][2], dw[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          da[mi][h] = u == 0 ? sa[mi][h].x : u == 1 ? sa[mi][h].y : u == 2 ? sa[mi][h].z : sa[mi][h].w;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t word = u < 2 ? sw[ni][j].x : sw[ni][j].y;
          dw[ni][j] = __half2float(__ushort_as_half(uint16_t(u & 1 ? word >> 16 : word & 0xFFFFu)));
        }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        int c[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_s8_zero(c[ni], af[cur][mi], bf[cur][ni][0], bf[cur][ni][1]);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            acc[mi][ni][e] = fmaf(__int2float_rn(c[ni][e]), da[mi][e >> 1] * dw[ni][e & 1], acc[mi][ni][e]);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty[s]);
    if (RUNS && kt + 1 == run_end) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (run == 0 && p.accumulate) {
              const int r = t0 + wm * (16 * MI) + mi * 16 + g + 8 * (e >> 1);
              const int c = n0 + wn * (8 * NI) + ni * 8 + 2 * t + (e & 1);
              total[mi][ni][e] = (r < p.M && c < p.N) ? p.y[size_t(r) * p.ldy + c] + acc[mi][ni][e] : 0.f;
            } else {
              total[mi][ni][e] = run == 0 ? acc[mi][ni][e] : total[mi][ni][e] + acc[mi][ni][e];
            }
            acc[mi][ni][e] = 0.f;
          }
      ++run;
      if (run < p.runs) run_end = run_end_tile(run);
    }
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = t0 + wm * (16 * MI) + mi * 16 + g + 8 * h;
      if (r >= p.M) continue;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int c = n0 + wn * (8 * NI) + ni * 8 + 2 * t;
        float* dst = p.y + size_t(r) * p.ldy + c;
        float v0 = RUNS ? total[mi][ni][2 * h] : acc[mi][ni][2 * h];
        float v1 = RUNS ? total[mi][ni][2 * h + 1] : acc[mi][ni][2 * h + 1];
        if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
          if (!RUNS && p.accumulate) {
            const float2 y0 = *reinterpret_cast<const float2*>(dst);
            v0 = y0.x + v0, v1 = y0.y + v1;
          }
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        } else {
          if (c < p.N) dst[0] = !RUNS && p.accumulate ? dst[0] + v0 : v0;
          if (c + 1 < p.N) dst[1] = !RUNS && p.accumulate ? dst[1] + v1 : v1;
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
// Codes [rows][K] (bytes), boxes of 64 rows x 128 bytes, 128-byte swizzle; rows past the matrix read as zeros.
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

constexpr int kMaxDevices = 64;

}  // namespace

bool gemm_q8_0_tma_supported() {
  // Per device: on a mixed host (a 12.0 card beside a 12.1 one) each answers for itself, and the shared-memory
  // attribute the probe sets applies to the current device only.  0 not probed yet, 1 no, 2 yes.
  static std::atomic<int8_t> known[kMaxDevices] = {};
  static std::mutex mu;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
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
          return (i == 0 ? cudaFuncGetAttributes(&a, k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2>)
                         : cudaFuncGetAttributes(&a, k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2>)) == cudaSuccess &&
                 (i == 0 ? cudaFuncGetAttributes(&a, k_gemm_q8_0_tma_u<false, 64, 128, 2, 4, 3, 1>)
                         : cudaFuncGetAttributes(&a, k_gemm_q8_0_tma_u<true, 64, 128, 2, 4, 3, 1>)) == cudaSuccess;
        },
        [](int i) {
          auto set = [&](auto k0, auto k1, size_t sm) {
            return (i == 0 ? cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm))
                           : cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm))) ==
                   cudaSuccess;
          };
          return set(k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2>, k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2>,
                     kSmemBytes<64, 64, 2>) &&
                 set(k_gemm_q8_0_tma_u<false, 64, 128, 2, 4, 3, 1>, k_gemm_q8_0_tma_u<true, 64, 128, 2, 4, 3, 1>,
                     kSmemBytes<64, 128, 3>);
        },
        [] { cudaGetLastError(); });
  }();
  known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

bool gemm_q8_0_tma(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, int N, int K,
                   float* y, int ldy, int M, bool accumulate, int runs, cudaStream_t st) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K % kWindowK || runs < 1 || runs > K / kWindowK || !al16(A) || !al16(W) || !al16(a_scale) ||
      (reinterpret_cast<uintptr_t>(w_scale) & 7) || !gemm_q8_0_tma_supported())
    return false;
  Params p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w, W, K, N)) return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.y = y;
  p.ldy = ldy, p.M = M, p.N = N, p.K = K, p.runs = runs, p.accumulate = int(accumulate);
  const int nx128 = (N + 127) / 128, my64 = (M + 63) / 64;
  // Use the 64x128 3-stage tile once its grid approaches a full device wave (at least ~0.9x SMs), else 64x64 2-CTA/SM.
  if (N >= 128 && nx128 * my64 * 10 >= device_sm_count() * 9) {
    const dim3 grid(nx128, my64);
    if (runs > 1) k_gemm_q8_0_tma_u<true, 64, 128, 2, 4, 3, 1><<<grid, 256, kSmemBytes<64, 128, 3>, st>>>(p);
    else k_gemm_q8_0_tma_u<false, 64, 128, 2, 4, 3, 1><<<grid, 256, kSmemBytes<64, 128, 3>, st>>>(p);
  } else {
    const dim3 grid((N + 63) / 64, my64);
    if (runs > 1) k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2><<<grid, 256, kSmemBytes<64, 64, 2>, st>>>(p);
    else k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2><<<grid, 256, kSmemBytes<64, 64, 2>, st>>>(p);
  }
  return true;
}

}  // namespace flyx::cuda
