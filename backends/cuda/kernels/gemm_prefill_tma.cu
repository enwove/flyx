// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bf16 prefill GEMM on a warp-specialized TMA pipeline (gemm_tc_tma, the tensor-core configuration kTcTma):
// k_gemm_tc's sums and epilogue (gemm_prefill.cu), for sm_120a alone (setmaxnreg; its own library, a stub where
// sm_120 is not built).
//
// TMA copies 32 values of K a stage into a four-stage full/empty mbarrier ring (24 KiB a stage); one producer
// warpgroup gives its registers to eight consumer warps (setmaxnreg 40 and 232: 128 x 40 + 256 x 232 = 384 x 168,
// the launch's registers) and one lane of it issues the copies (the ring of gemm_w4a4.cu's TMA kernel,
// docs/prior-art.md).  Persistent: a block an SM walks the units (common/tc_tma_units.h), the rows of the pass
// fastest, so the blocks that run together share a weight tile and the rows stay in L2.  A unit is a tile of 256 rows
// x 128 columns (the consumers 4 x 2 warps of 64 x 64), or where the last m-tile has at most 128 rows, that m-tile of
// two column tiles at once (128 x 256: 2 x 4 warps of 64 x 64), or a half of either (128 x 128: 2 x 4 warps of
// 64 x 32).
//
// Bits: each output is k_gemm_tc's sum, the k-tiles of 32 in order, two m16n8k16 a k-tile (k 0..15, 16..31) into
// one float32 accumulator from zero, the output (r, c) at (r % 16, c % 8) of its MMA tile, the fragments from the
// same 64-byte swizzle (TMA's SWIZZLE_64B is tc_swz), values past M, N and K zeros (a box wholly past the weight
// rows not copied, and with GLU a gate box's rows past I the up weights' first rows: such stage rows feed only
// outputs never stored), and k_gemm_tc's epilogue; the units only decide which block computes an output.
#include <cuda.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/common/tc_tma_units.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

using namespace tc_tma;

constexpr int kBK = 32, kStages = 4;  // values of K a stage; the ring's stages
constexpr int kConsumerWarps = 8;
constexpr int kThreads = kConsumerWarps * 32 + 128;  // the producer warpgroup after the consumers
constexpr int kProducerRegs = 40, kConsumerRegs = 232;
constexpr int kLaunchRegs = (128 * kProducerRegs + 32 * kConsumerWarps * kConsumerRegs) / kThreads;
static_assert(kLaunchRegs * kThreads == 128 * kProducerRegs + 32 * kConsumerWarps * kConsumerRegs,
              "setmaxnreg moves the launch's registers");
constexpr int kRowBytes = kBK * 2;                    // a stage's row: a k-tile of bf16
constexpr int kStageBytes = (kBM + kBN) * kRowBytes;  // a unit's A rows, then its B rows

struct Shared {
  alignas(1024) unsigned char stage[kStages][kStageBytes];
  uint64_t full[kStages], empty[kStages];
};
constexpr size_t kSmem = sizeof(Shared) + 1024;  // the stages from a 1024-byte boundary of the dynamic shared memory
static_assert(kSmem <= 99 * 1024, "one block's shared memory");

struct alignas(64) TmaDesc {
  unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct Params {
  TmaDesc a, w;  // A [M][K] in boxes of 128 rows, W [N][K] in boxes of 64 rows, 64 bytes of K
  float* y;
  bf16* glu;
  int M, N, K, I, ldy, accumulate;
  int act;  // GLU: the gate's activation (glu_act)
  Walk walk;
};

// a consumer's generic-proxy reads of a stage ordered before the producer's async-proxy refill of it
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// The stage's B row of the unit's column v (GLU: each column tile's 64 gate rows, then its 64 up rows; glu_row's
// order).
template <bool GLU>
__device__ __forceinline__ int b_row(int v) {
  return GLU ? (v >> 7) * kBN + ((v >> 3) & 1) * kBoxB + glu_col(v & (kBN - 1)) : v;
}
// ldmatrix.x4 byte offsets in rows of 64 bytes at k 0..15 (k 16..31: XOR 32, the swizzle's chunk XOR 2)
__device__ __forceinline__ uint32_t a_off(int row, int lane) {
  return uint32_t(row * kRowBytes + (((lane >> 4) ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t b_off(int row, int lane) {
  return uint32_t(row * kRowBytes + ((((lane >> 3) & 1) ^ ((row >> 1) & 3)) << 4));
}

// k_gemm_tc's epilogue for the n8 tiles ni < NT of a warp's 64 x 8 NT tile at rows r0.., columns c0..; accumulating,
// each 16-row slice's values of y all read before any is written.
template <bool GLU, int NT>
__device__ __forceinline__ void store_tile(const Params& p, float (&acc)[4][8][4], int r0, int c0, int lane) {
  const int g = lane >> 2, tq = lane & 3;
  if constexpr (GLU) {  // tiles ni (gate) and ni + 1 (up) hold the columns j, j + 1 of the output
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < NT; ni += 2)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + mi * 16 + g + 8 * h, j = glu_col(c0 + ni * 8 + 2 * tq);
          if (r < p.M && j < p.I) {
            const float g0 = acc[mi][ni][2 * h], g1 = acc[mi][ni][2 * h + 1];
            const float u0 = acc[mi][ni + 1][2 * h], u1 = acc[mi][ni + 1][2 * h + 1];
            *reinterpret_cast<__nv_bfloat162*>(p.glu + size_t(r) * p.I + j) =
                __floats2bfloat162_rn(glu_act(p.act, g0) * u0, glu_act(p.act, g1) * u1);
          }
        }
  } else {
    // (c, c + 1) both in y and 8-byte aligned
    const bool pairs = ((p.ldy | p.N) & 1) == 0 && (reinterpret_cast<uintptr_t>(p.y) & 7) == 0;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      float o[NT][2][2];
      if (p.accumulate) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = r0 + mi * 16 + g + 8 * h, c = c0 + ni * 8 + 2 * tq;
            const float* src = p.y + size_t(r) * p.ldy + c;
            o[ni][h][0] = o[ni][h][1] = 0.f;
            if (r < p.M && c < p.N) {
              if (pairs) {
                const float2 v = *reinterpret_cast<const float2*>(src);
                o[ni][h][0] = v.x, o[ni][h][1] = v.y;
              } else {
                o[ni][h][0] = src[0];
                if (c + 1 < p.N) o[ni][h][1] = src[1];
              }
            }
          }
      }
#pragma unroll
      for (int ni = 0; ni < NT; ++ni)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + mi * 16 + g + 8 * h, c = c0 + ni * 8 + 2 * tq;
          if (r < p.M && c < p.N) {
            float v0 = acc[mi][ni][2 * h], v1 = acc[mi][ni][2 * h + 1];
            if (p.accumulate) v0 = o[ni][h][0] + v0, v1 = o[ni][h][1] + v1;
            float* dst = p.y + size_t(r) * p.ldy + c;
            if (pairs) {
              *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
            } else {
              dst[0] = v0;
              if (c + 1 < p.N) dst[1] = v1;
            }
          }
        }
    }
  }
}

// A stage's k-tile into a warp's tile of 64 rows x 8 NT columns (its fragments at af0 and bf0 in the stage).
template <int NT>
__device__ __forceinline__ void mma_stage(float (&acc)[4][8][4], uint32_t sa, uint32_t af0, const uint32_t (&bf0)[4]) {
#pragma unroll
  for (int ks = 0; ks < kBK; ks += 16) {
    const uint32_t kx = ks ? 32u : 0u;
    uint32_t af[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm_x4(af[mi], sa + ((af0 + mi * 16 * kRowBytes) ^ kx));
#pragma unroll
    for (int nj = 0; nj < NT / 2; ++nj) {
      uint32_t b4[4];
      ldsm_x4(b4, sa + (bf0[nj] ^ kx));
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_bf16(acc[mi][2 * nj], af[mi], &b4[0]);
        mma_bf16(acc[mi][2 * nj + 1], af[mi], &b4[2]);
      }
    }
  }
}

template <bool GLU>
__global__ void __launch_bounds__(kThreads, 1) k_gemm_tc_tma(const __grid_constant__ Params p) {
  pdl_trigger();
  extern __shared__ unsigned char raw[];
  Shared& sh = *reinterpret_cast<Shared*>(raw + ((1024u - (saddr(raw) & 1023u)) & 1023u));
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int ktiles = (p.K + kBK - 1) / kBK;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbar_init(&sh.full[s], 1), mbar_init(&sh.empty[s], kConsumerWarps);
    mbar_init_fence();
  }
  __syncthreads();

  if (warp >= kConsumerWarps) {  // the producer warpgroup: one lane keeps the ring full, the others give up
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs) : "memory");
    if (warp > kConsumerWarps || lane) return;
    uint32_t it = 0;
    for (int u = blockIdx.x; u < p.walk.total; u += gridDim.x) {
      const Unit t = unit_of(p.walk, u);
      if (t.n0 >= p.N) continue;
      const int a_boxes = t.kind == kFull ? 2 : 1, b_boxes = t.kind == kWide ? 4 : 2;
      // B's boxes: the unit's columns in order (GLU: each column tile's gate rows, then its up rows).  A box past
      // the matrix is not copied: its stage rows feed only outputs past N, never stored.
      int b0[4];
      uint32_t bytes = uint32_t(a_boxes) * kBoxA * kRowBytes;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        b0[i] = GLU ? (i & 1) * p.I + (t.n0 + (i >> 1) * kBN) / 2 : t.n0 + i * kBoxB;
        if (i < b_boxes && b0[i] < p.N) bytes += kBoxB * kRowBytes;
      }
      const int b_at = a_boxes * kBoxA * kRowBytes;
      for (int kt = 0; kt < ktiles; ++kt, ++it) {
        const int s = int(it % kStages);
        mbar_wait_suspended(&sh.empty[s], ((it / kStages) & 1u) ^ 1u);
        mbar_expect_tx(&sh.full[s], bytes);
        for (int i = 0; i < a_boxes; ++i)
          tma_load_2d(sh.stage[s] + i * kBoxA * kRowBytes, &p.a, kt * kRowBytes, t.m0 + i * kBoxA, &sh.full[s]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (i < b_boxes && b0[i] < p.N)
            tma_load_2d(sh.stage[s] + b_at + i * kBoxB * kRowBytes, &p.w, kt * kRowBytes, b0[i], &sh.full[s]);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs) : "memory");

  uint32_t it = 0;
  for (int u = blockIdx.x; u < p.walk.total; u += gridDim.x) {
    const Unit t = unit_of(p.walk, u);
    if (t.n0 >= p.N) continue;
    // full: warp (warp / 2, warp % 2) of 4 x 2, B after 256 A rows; wide and half: (warp / 4, warp % 4) of 2 x 4,
    // B after 128 A rows (a half's warps 32 columns wide)
    const bool full = t.kind == kFull, half = t.kind == kHalf;
    const int wm = full ? warp >> 1 : warp >> 2, wn = full ? warp & 1 : warp & 3, wc = half ? 32 : 64;
    const uint32_t b_at = uint32_t(full ? kBM : kBoxA) * kRowBytes;
    const uint32_t af0 = a_off(wm * 64 + (lane & 15), lane);
    uint32_t bf0[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj)
      bf0[nj] = b_at + b_off(b_row<GLU>(wn * wc + nj * 16 + (lane & 7) + ((lane >> 4) << 3)), lane);
    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    for (int kt = 0; kt < ktiles; ++kt, ++it) {
      const int s = int(it % kStages);
      mbar_wait_suspended(&sh.full[s], (it / kStages) & 1u);
      const uint32_t sa = saddr(sh.stage[s]);
      if (!half) mma_stage<8>(acc, sa, af0, bf0);
      else mma_stage<4>(acc, sa, af0, bf0);
      fence_reads();
      __syncwarp();
      if (lane == 0) mbar_arrive(&sh.empty[s]);
    }
    if (!half) store_tile<GLU, 8>(p, acc, t.m0 + wm * 64, t.n0 + wn * 64, lane);
    else store_tile<GLU, 4>(p, acc, t.m0 + wm * 64, t.n0 + wn * 32, lane);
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
// bf16 rows m [rows][K] as bytes, in boxes of `box` rows x a k-tile, 64-byte swizzled; bytes past the matrix read as
// zeros.
bool map_rows(TmaDesc* d, const bf16* m, int rows, int K, int box) {
  const EncodeFn f = encode_fn();
  if (!f) return false;
  CUtensorMap cm;
  const cuuint64_t dim[2] = {cuuint64_t(K) * 2, cuuint64_t(rows)}, pitch[1] = {cuuint64_t(K) * 2};
  const cuuint32_t boxes[2] = {cuuint32_t(kRowBytes), cuuint32_t(box)}, es[2] = {1, 1};
  if (f(&cm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<bf16*>(m), dim, pitch, boxes, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(d, &cm, sizeof(*d));
  return true;
}

constexpr int kMaxDevices = 64;
// gemm_tc_tma_supported's answers by device (0 not probed yet, 1 no, 2 yes) and the test hook's fault.
std::atomic<int8_t> g_known[kMaxDevices] = {};
std::atomic<bool> g_probe_fault{false};
std::mutex g_probe_mu;

}  // namespace

bool gemm_tc_tma_supported() {
  // Per device, as gemm_q8_0_tma_supported: the shared-memory attribute the probe sets is the current device's.
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
    cudaGetLastError();
    return false;
  }
  if (const int8_t k = g_known[dev].load(std::memory_order_acquire)) return k == 2;
  std::lock_guard<std::mutex> lock(g_probe_mu);
  if (const int8_t k = g_known[dev].load(std::memory_order_relaxed)) return k == 2;
  const bool ok = [dev] {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    // Image 0: the plain kernel, 1: the GLU one.  An image runs with the registers setmaxnreg moves: with fewer a
    // thread at launch the consumers' setmaxnreg.inc would wait for registers no warp gives up.
    return gemm_q8_0_tma_probe_ok(
        major, minor, [] { return encode_fn() != nullptr; },
        [](int i) {
          cudaFuncAttributes a{};
          const cudaError_t e = i == 0 ? cudaFuncGetAttributes(&a, k_gemm_tc_tma<false>)
                                       : cudaFuncGetAttributes(&a, k_gemm_tc_tma<true>);
          return !g_probe_fault.load(std::memory_order_relaxed) && e == cudaSuccess && a.numRegs >= kLaunchRegs;
        },
        [](int i) {
          return i == 0 ? set_dynamic_smem(k_gemm_tc_tma<false>, kSmem) : set_dynamic_smem(k_gemm_tc_tma<true>, kSmem);
        },
        [] { cudaGetLastError(); });
  }();
  g_known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

void gemm_tc_tma_probe_fault_for_test(bool fault) {
  std::lock_guard<std::mutex> lock(g_probe_mu);
  g_probe_fault.store(fault, std::memory_order_relaxed);
  for (std::atomic<int8_t>& k : g_known) k.store(0, std::memory_order_release);
}

bool gemm_tc_tma(const bf16* a, const bf16* W, int N, int K, float* y, int ldy, int M, bool accumulate,
                 cudaStream_t st, bf16* glu, int act) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K < 8 || K % 8 || !al16(a) || !al16(W) || (glu && N % 16)) return false;
  if (!gemm_tc_tma_supported()) return false;
  Params p{};
  if (!map_rows(&p.a, a, M, K, kBoxA) || !map_rows(&p.w, W, N, K, kBoxB)) return false;
  p.y = y, p.glu = glu, p.M = M, p.N = N, p.K = K, p.I = N / 2, p.ldy = ldy, p.accumulate = int(accumulate);
  p.act = act;
  p.walk = walk_of(M, N, device_sm_count());
  if (glu) k_gemm_tc_tma<true><<<p.walk.blocks, kThreads, kSmem, st>>>(p);
  else k_gemm_tc_tma<false><<<p.walk.blocks, kThreads, kSmem, st>>>(p);
  return true;
}

}  // namespace flyx::cuda
