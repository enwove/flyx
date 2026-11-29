// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bf16 prefill GEMM's TMA configuration (prefill_tc pipe = "tma"): k_gemm_tc's sums and epilogue on a
// warp-specialized pipeline, for sm_120a alone (setmaxnreg; its own library, a stub where sm_120 is not built).
//
// TMA copies 32 values of K a stage into a four-stage full/empty mbarrier ring (24 KiB a stage); one producer
// warpgroup gives its registers to eight consumer warps (setmaxnreg 40 and 232: 128 x 40 + 256 x 232 = 384 x 168,
// the launch's registers) and one lane of it issues the copies.  Persistent: a block an SM walks the units, the rows
// of the pass fastest, so the blocks that run together share a weight tile and the rows stay in L2.  A unit is a tile
// of 256 rows x 128 columns (the consumers 4 x 2 warps of 64 x 64), or where the last m-tile has at most 128 rows,
// that m-tile of two column tiles at once (128 x 256: 2 x 4 warps of 64 x 64, the work of a full tile, so no block
// takes more than its share); the units of the last partial wave run as two halves of 128 x 128 (2 x 4 warps of
// 64 x 32) when the halves fit one wave.
//
// Bits: each output is k_gemm_tc's sum, the k-tiles of 32 in order, two m16n8k16 a k-tile (k 0..15, 16..31) into
// one float32 accumulator from zero, the output (r, c) at (r % 16, c % 8) of its MMA tile, the fragments from the
// same 64-byte swizzle (TMA's SWIZZLE_64B is tc_swz), values past M, N and K zeros (a box wholly past the weight
// rows not copied: its stage rows feed only outputs never stored), and k_gemm_tc's epilogue; the units only decide
// which block computes an output.
#include <cstdio>
#include <cstdlib>

#include <cuda.h>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/tma.h"
#include "backends/cuda/kernels/gemm_internal.h"

namespace flyx::cuda {

using namespace tma;

namespace {

constexpr int kBK = 32, kBM = 256, kBN = 128, kStages = 4;
constexpr int kConsumerWarps = 8;
constexpr int kThreads = kConsumerWarps * 32 + 128;  // the producer warpgroup after the consumers
constexpr int kProducerRegs = 40, kConsumerRegs = 232;
constexpr int kLaunchRegs = (128 * kProducerRegs + 32 * kConsumerWarps * kConsumerRegs) / kThreads;
static_assert(kLaunchRegs * kThreads == 128 * kProducerRegs + 32 * kConsumerWarps * kConsumerRegs,
              "setmaxnreg moves the launch's registers");
constexpr int kStageBytes = (kBM + kBN) * kBK * 2;  // a unit's A rows, then its B rows, 64 bytes each
constexpr int kBoxA = kBM / 2, kBoxB = kBN / 2;     // rows of a copy

struct Shared {
  alignas(1024) unsigned char stage[kStages][kStageBytes];
  uint64_t full[kStages], empty[kStages];
};
constexpr size_t kSmem = sizeof(Shared) + 1024;  // the stages aligned to 1024 bytes in the dynamic shared memory
static_assert(kSmem <= 99 * 1024, "one block's shared memory");

enum Kind { kFull, kWide, kHalf };
struct Params {
  TmaDesc a, w;  // A [M][K] in boxes of 128 rows, W [N][K] in boxes of 64 rows, 64 bytes of K
  float* y;
  bf16* glu;
  int M, N, K, I, ldy, accumulate;
  int m_full;      // the m-tiles of 256 rows (a last one of at most 128 rows not counted)
  int tail;        // 1: such a last m-tile (a wide unit a pair of column tiles, a half for a last odd one)
  int n_tiles;     // column tiles of 128
  int group;       // the units of a pair of column tiles: tail + 2 m_full
  int split_from;  // the units from here run as two halves each
  int total;       // the units of the walk, each split one counted twice
};

struct Unit {
  int m0, n0, kind;
};
// Unit u of the walk: pairs of column tiles in turn, each its last m-tile of at most 128 rows (wide), then the full
// m-tiles of its first column tile and of its second, rows fastest; a split unit's halves (a full tile's 128-row
// halves, a wide unit's column tiles) one after the other.  n0 >= N: none (the half past a last odd column tile).
__device__ __forceinline__ Unit unit_of(const Params& p, int u) {
  int h = -1;
  if (u >= p.split_from) h = (u - p.split_from) & 1, u = p.split_from + ((u - p.split_from) >> 1);
  const int g = u / p.group, j = u - g * p.group;
  Unit t;
  if (j < p.tail) {
    t = {p.m_full * kBM, 2 * g * kBN, 2 * g + 1 < p.n_tiles ? kWide : kHalf};
  } else {
    const int f = j - p.tail, c = f / p.m_full;
    t = {(f - c * p.m_full) * kBM, (2 * g + c) * kBN, kFull};
  }
  if (h >= 0) {
    if (t.kind == kFull) t.m0 += h * kBoxA;
    else t.n0 += h * kBN;
    t.kind = kHalf;
  }
  return t;
}

// The stage's B row of the unit's column v (GLU: each column tile's 64 gate rows, then its 64 up rows; glu_row's
// order).
template <bool GLU>
__device__ __forceinline__ int b_row(int v) {
  return GLU ? (v >> 7) * kBN + ((v >> 3) & 1) * kBoxB + glu_col(v & (kBN - 1)) : v;
}
// ldmatrix.x4 byte offsets in rows of 64 bytes at k 0..15 (k 16..31: XOR 32, the swizzle's chunk XOR 2)
__device__ __forceinline__ uint32_t a_off(int row, int lane) {
  return uint32_t(row * 64 + (((lane >> 4) ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t b_off(int row, int lane) {
  return uint32_t(row * 64 + ((((lane >> 3) & 1) ^ ((row >> 1) & 3)) << 4));
}

// k_gemm_tc's epilogue for the n8 tiles ni < NT of a warp's 64 x 8 NT tile at rows r0.., columns c0..; accumulating,
// each 16-row slice's old values all read before any is written.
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
                __floats2bfloat162_rn(silu(g0) * u0, silu(g1) * u1);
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

// The k-tiles of a stage into a warp's tile of 64 rows x 8 NT columns (fragments at af0 and bf0 in the stage).
template <int NT>
__device__ __forceinline__ void mma_stage(float (&acc)[4][8][4], uint32_t sa, uint32_t af0, const uint32_t (&bf0)[4]) {
#pragma unroll
  for (int ks = 0; ks < kBK; ks += 16) {
    const uint32_t kx = ks ? 32u : 0u;
    uint32_t af[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm_x4(af[mi], sa + ((af0 + mi * 16 * 64) ^ kx));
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
__global__ void __launch_bounds__(kThreads, 1) k_gemm_tma(const __grid_constant__ Params p) {
  pdl_trigger();
  extern __shared__ unsigned char shared_bytes[];
  Shared& sh = *reinterpret_cast<Shared*>((reinterpret_cast<uintptr_t>(shared_bytes) + 1023) & ~uintptr_t(1023));
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int ktiles = (p.K + kBK - 1) / kBK;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbar_init(&sh.full[s], 1), mbar_init(&sh.empty[s], kConsumerWarps);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= kConsumerWarps) {  // the producer warpgroup: one lane keeps the ring full, the others give up
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs) : "memory");
    if (warp > kConsumerWarps || lane) return;
    uint32_t it = 0;
    for (int u = blockIdx.x; u < p.total; u += gridDim.x) {
      const Unit t = unit_of(p, u);
      if (t.n0 >= p.N) continue;
      const int a_boxes = t.kind == kFull ? 2 : 1, b_boxes = t.kind == kWide ? 4 : 2;
      // B's boxes: the unit's columns in order (GLU: each column tile's gate rows, then its up rows).  A box past
      // the matrix is not copied: its stage rows feed only outputs past N, never stored.
      int b0[4];
      uint32_t bytes = uint32_t(a_boxes) * kBoxA * kBK * 2;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        b0[i] = GLU ? (i & 1) * p.I + (t.n0 + (i >> 1) * kBN) / 2 : t.n0 + i * kBoxB;
        if (i < b_boxes && b0[i] < p.N) bytes += kBoxB * kBK * 2;
      }
      const int b_at = a_boxes * kBoxA * kBK * 2;
      for (int kt = 0; kt < ktiles; ++kt, ++it) {
        const int s = int(it % kStages);
        mbar_wait(&sh.empty[s], ((it / kStages) & 1u) ^ 1u);
        mbar_expect_tx(&sh.full[s], bytes);
        for (int i = 0; i < a_boxes; ++i)
          tma_load_2d(sh.stage[s] + i * kBoxA * kBK * 2, &p.a, kt * kBK * 2, t.m0 + i * kBoxA, &sh.full[s]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (i < b_boxes && b0[i] < p.N)
            tma_load_2d(sh.stage[s] + b_at + i * kBoxB * kBK * 2, &p.w, kt * kBK * 2, b0[i], &sh.full[s]);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs) : "memory");

  uint32_t it = 0;
  for (int u = blockIdx.x; u < p.total; u += gridDim.x) {
    const Unit t = unit_of(p, u);
    if (t.n0 >= p.N) continue;
    // full: warp (warp / 2, warp % 2) of 4 x 2, B after 256 A rows; wide and half: (warp / 4, warp % 4) of 2 x 4,
    // B after 128 A rows (a half's warps 32 columns wide)
    const bool full = t.kind == kFull, half = t.kind == kHalf;
    const int wm = full ? warp >> 1 : warp >> 2, wn = full ? warp & 1 : warp & 3, wc = half ? 32 : 64;
    const uint32_t b_at = uint32_t(full ? kBM : kBoxA) * 64;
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
      mbar_wait(&sh.full[s], (it / kStages) & 1u);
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

// Whether the kernel runs on this sm_120 device, else why not on stderr.  The launch's registers must hold the
// producer warpgroup's and the consumers' after setmaxnreg, or the consumers' setmaxnreg.inc waits forever: ptxas gives
// the kernel at most 168 a thread (its launch bounds), and must give 168.
template <bool GLU>
bool runs_here() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k_gemm_tma<GLU>) != cudaSuccess) {
    cudaGetLastError();
    std::fprintf(stderr, "flyx-cuda: no sm_120a image of k_gemm_tma\n");
    return false;
  }
  if (a.numRegs < kLaunchRegs) {
    std::fprintf(stderr, "flyx-cuda: k_gemm_tma has %d registers a thread (ptxas), setmaxnreg moves %d\n", a.numRegs,
                 kLaunchRegs);
    return false;
  }
  if (!set_dynamic_smem(k_gemm_tma<GLU>, kSmem)) {
    std::fprintf(stderr, "flyx-cuda: k_gemm_tma takes no %zu bytes of shared memory\n", kSmem);
    return false;
  }
  return true;
}

// p's walk (m_full .. total) of a GEMM of M rows and N columns, and the blocks it launches: one an SM; the last
// partial wave in halves where twice its units fit one wave; every unit in halves where twice them fit the SMs.
int walk(int M, int N, Params& p) {
  const int halves = ceil_div(M, kBoxA), sms = device_sm_count();
  p.m_full = halves / 2, p.tail = halves % 2, p.n_tiles = ceil_div(N, kBN), p.group = p.tail + 2 * p.m_full;
  const int units = p.n_tiles / 2 * p.group + p.n_tiles % 2 * (p.tail + p.m_full);
  p.split_from = p.total = units;
  if (units >= sms) {
    const int rem = units % sms;
    if (rem && 2 * rem <= sms) p.split_from = units - rem, p.total = units + rem;
    return sms;
  }
  if (2 * units > sms) return units;
  p.split_from = 0, p.total = 2 * units;
  return 2 * units;
}

}  // namespace

bool gemm_tma_supported() {
  static const bool ok = [] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 12 || minor != 0) return false;  // setmaxnreg: the cubin is sm_120a's (strictly sm_120)
    // An sm_120 device runs this library's cubin: what keeps the kernel from it is a broken build or driver.
    const bool encodes = encode_fn() != nullptr;
    if (!encodes) std::fprintf(stderr, "flyx-cuda: the driver has no cuTensorMapEncodeTiled\n");
    if (!encodes || !runs_here<false>() || !runs_here<true>()) {
      std::fprintf(stderr, "flyx-cuda: the TMA prefill GEMM does not run on this sm_120 device\n");
      std::abort();
    }
    return true;
  }();
  return ok;
}

int gemm_tma_blocks(int M, int N) {
  Params p{};
  return walk(M, N, p);
}

void gemm_tma(const bf16* a, const bf16* W, int N, int K, float* y, int ldy, int M, bool accumulate, bf16* glu,
              cudaStream_t st) {
  Params p{};
  const auto map = [K](TmaDesc* d, const bf16* m, int rows, int box) {  // bf16 [rows][K] as bytes, 64 a box row
    return map_2d(d, m, uint64_t(K) * 2, uint64_t(rows), kBK * 2, box, CU_TENSOR_MAP_SWIZZLE_64B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  };
  if (!map(&p.a, a, M, kBoxA) || !map(&p.w, W, N, kBoxB)) {
    std::fprintf(stderr, "flyx-cuda: no tensor maps for the TMA prefill GEMM (%d x %d, K %d: 16-byte bases and rows)\n",
                 M, N, K);
    std::abort();
  }
  p.y = y, p.glu = glu, p.M = M, p.N = N, p.K = K, p.I = N / 2, p.ldy = ldy, p.accumulate = accumulate ? 1 : 0;
  const int grid = walk(M, N, p);
  if (glu) k_gemm_tma<true><<<grid, kThreads, kSmem, st>>>(p);
  else k_gemm_tma<false><<<grid, kThreads, kSmem, st>>>(p);
}

}  // namespace flyx::cuda
