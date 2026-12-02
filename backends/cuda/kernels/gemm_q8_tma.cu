// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Q8_0 weights' prefill GEMM on 8-bit inputs with TMA loads (option q8_tma, sm_120a): y [M][ldy] (=|+=) A W^T, A the
// pass's rows as blocks_stage leaves them (codes [M][K], float32 scales [M][K/32]), W the packed Q8_0 planes (codes
// [N][K], binary16 scales [N][K/32]).  The bits of k_gemm_blocks_q8<FQ8_0> (every configuration): each output adds
// its 32-value blocks in ascending K as fmaf(float(exact integer dot), d_a * d_w, acc) within the runs of K
// gemm_blocks_q8_runs fixes, and the runs onto y in order ((y +) run 0 + run 1 + ...).
//
// The design follows Basalt's prompt Q8 GEMM (MIT, docs/prior-art.md): a producer warp streams 64 x 128 tiles of the
// rows and of the weights with TMA (128-byte swizzle) and their scales with cp.async (each producer lane waiting for
// its copies before it arrives) into a two-stage ring guarded by mbarriers; four consumer warps (2 x 2, 32 rows x 32 columns each) read fragments with ldmatrix and run
// mma.m16n8k32 s8, 35 KiB of shared memory a block, two blocks an SM.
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

constexpr int kBT = 64;          // rows of A (tokens) a block
constexpr int kBN = 64;          // rows of W (columns of y) a block
constexpr int kBK = 128;         // values of K a stage: four Q8_0 blocks, one 128-byte swizzled row
constexpr int kStages = 2;
constexpr int kConsumers = 4;    // warps 0..3: 2 x 2 of 32 x 32; warp 4 the producer
constexpr int kThreads = 32 * (kConsumers + 1);
constexpr int kWindowK = 256;    // gemm_blocks_q8_runs's window: runs are whole windows (two stages)
constexpr unsigned kTileBytes = (kBT + kBN) * kBK;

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
struct Smem {
  uint8_t a[kStages][kBT * kBK];
  uint8_t w[kStages][kBN * kBK];
  float as[kStages][kBT][4];     // the stage's four A scales a row
  uint16_t ws[kStages][kBN][4];  // the stage's four W scales a row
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
// This thread's earlier cp.async copies landed, then one (release) arrival on b: the consumers' wait on b orders
// their reads after the copies' writes as for any shared-memory store.
__device__ __forceinline__ void cp_async_landed_arrive(unsigned long long* b) {
  asm volatile("cp.async.wait_all;" ::: "memory");
  mb_arrive(b);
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
// Byte b of row r of a 128-byte swizzled tile: the 16-byte piece b / 16 sits at piece (b / 16) ^ (r % 8).
__device__ __forceinline__ int swz(int r, int b) { return r * kBK + ((((b >> 4) ^ (r & 7)) << 4) | (b & 15)); }
__device__ __forceinline__ void mma_s8_zero(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// RUNS: K in more than one run (the runs' totals held beside the running sums); else one run, onto y at the end.
template <bool RUNS>
__global__ void __launch_bounds__(kThreads, 2) k_gemm_q8_0_tma(const __grid_constant__ Params p) {
  extern __shared__ unsigned char raw[];
  Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * kBN, t0 = blockIdx.y * kBT;
  const int ktiles = p.K / kBK, units = p.K / 32;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mb_init(&sm.full[s], 1 + 32);    // the TMA's expect_tx arrival and the producer lanes' arrivals
      mb_init(&sm.empty[s], kConsumers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();  // the rows (and y, accumulating) come from the kernel before

  if (warp == kConsumers) {  // the producer
    for (int kt = 0; kt < ktiles; ++kt) {
      const int s = kt % kStages;
      if (kt >= kStages) mb_wait(&sm.empty[s], ((kt / kStages) - 1) & 1);
      if (lane == 0) {
        mb_expect_tx(&sm.full[s], kTileBytes);
        tma_2d(sm.a[s], &p.a, kt * kBK, t0, &sm.full[s]);
        tma_2d(sm.w[s], &p.w, kt * kBK, n0, &sm.full[s]);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = lane + 32 * h;
        const bool ta = t0 + r < p.M, tw = n0 + r < p.N;
        cp_async_n(sm.as[s][r], p.a_scale + size_t(ta ? t0 + r : 0) * units + 4 * kt, 16, ta);
        cp_async_n(sm.ws[s][r], p.w_scale + size_t(tw ? n0 + r : 0) * units + 4 * kt, 8, tw);
      }
      cp_async_landed_arrive(&sm.full[s]);
    }
    return;
  }

  // a consumer: rows wm * 32 .. +32 of the block's tokens, columns wn * 32 .. +32 of its weight rows
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  float acc[2][4][4], total[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = total[mi][ni][e] = 0.f;
  // the runs of K: run i covers windows [i * windows / runs, (i + 1) * windows / runs), as k_gemm_blocks_q8's
  const int windows = (p.K + kWindowK - 1) / kWindowK;
  auto run_end_tile = [&](int i) { return min((i + 1) * windows / p.runs * kWindowK, p.K) / kBK; };
  int run = 0, run_end = run_end_tile(0);

  // sub-block u's fragments of a stage: A's two 16-row tiles, W's four 8-column tiles (two a load: (n 0-7 | 8-15) x
  // (k 0-15 | 16-31))
  auto load_frags = [&](int s, int u, uint32_t (&af)[2][4], uint32_t (&bf)[4][2]) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      ldmatrix_x4(af[mi], sm.a[s] + swz(wm * 32 + mi * 16 + (lane & 15), u * 32 + (lane >> 4) * 16));
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t b4[4];
      const int r = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
      ldmatrix_x4(b4, sm.w[s] + swz(r, u * 32 + ((lane >> 3) & 1) * 16));
      bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1], bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
    }
  };

  for (int kt = 0; kt < ktiles; ++kt) {
    const int s = kt % kStages;
    mb_wait(&sm.full[s], (kt / kStages) & 1);
    // the stage's scales, its four blocks' at once: this thread's four rows of A and eight columns of W
    float4 sa[2][2];
    uint2 sw[4][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) sa[mi][h] = *reinterpret_cast<const float4*>(sm.as[s][wm * 32 + mi * 16 + g + 8 * h]);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int j = 0; j < 2; ++j) sw[ni][j] = *reinterpret_cast<const uint2*>(sm.ws[s][wn * 32 + ni * 8 + 2 * t + j]);
    uint32_t af[2][2][4], bf[2][4][2];  // sub-block u's fragments in [u % 2], u + 1's loading meanwhile
    load_frags(s, 0, af[0], bf[0]);
#pragma unroll
    for (int u = 0; u < 4; ++u) {  // the stage's Q8_0 blocks, in order
      const int cur = u & 1;
      if (u + 1 < 4) load_frags(s, u + 1, af[cur ^ 1], bf[cur ^ 1]);
      float da[2][2], dw[4][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float4 v = sa[mi][h];
          da[mi][h] = u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w;
        }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t word = u < 2 ? sw[ni][j].x : sw[ni][j].y;
          dw[ni][j] = __half2float(__ushort_as_half(uint16_t(u & 1 ? word >> 16 : word & 0xFFFFu)));
        }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          int c[4];
          mma_s8_zero(c, af[cur][mi], bf[cur][ni][0], bf[cur][ni][1]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            acc[mi][ni][e] = fmaf(__int2float_rn(c[e]), da[mi][e >> 1] * dw[ni][e & 1], acc[mi][ni][e]);
        }
    }
    // this warp's reads of the stage (generic proxy) before the producer's TMA refill of it (async proxy)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty[s]);
    if (RUNS && kt + 1 == run_end) {  // a run ends: onto the total, as the fold onto y adds it
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (run == 0 && p.accumulate) {
              const int r = t0 + wm * 32 + mi * 16 + g + 8 * (e >> 1), c = n0 + wn * 32 + ni * 8 + 2 * t + (e & 1);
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
  // one run: y (+)= its sums, as the fold of run 0 writes them
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = t0 + wm * 32 + mi * 16 + g + 8 * h;
      if (r >= p.M) continue;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c = n0 + wn * 32 + ni * 8 + 2 * t;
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

}  // namespace

bool gemm_q8_0_tma_supported() {
  // Per device: on a mixed host (a 12.0 card beside a 12.1 one) each answers for itself, and the shared-memory
  // attribute the probe sets applies to the current device only.  0 not probed yet, 1 no, 2 yes.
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
          return (i == 0 ? cudaFuncGetAttributes(&a, k_gemm_q8_0_tma<false>)
                         : cudaFuncGetAttributes(&a, k_gemm_q8_0_tma<true>)) == cudaSuccess;
        },
        [](int i) {
          return (i == 0 ? cudaFuncSetAttribute(k_gemm_q8_0_tma<false>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem))
                         : cudaFuncSetAttribute(k_gemm_q8_0_tma<true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem))) ==
                 cudaSuccess;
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
  const dim3 grid((N + kBN - 1) / kBN, (M + kBT - 1) / kBT);
  if (runs > 1) k_gemm_q8_0_tma<true><<<grid, kThreads, kSmem, st>>>(p);
  else k_gemm_q8_0_tma<false><<<grid, kThreads, kSmem, st>>>(p);
  return true;
}

}  // namespace flyx::cuda
