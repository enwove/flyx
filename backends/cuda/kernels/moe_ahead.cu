// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reads ahead: the experts a router will likely choose, and the weights a later kernel reads, asked into L2.
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

namespace {

// ---- expert reads ahead (moe_prefetch) ------------------------------------------------------
// While a round's attention runs, a stream of its own guesses the experts the MoE after it will take (its router on
// the current residual row, normed by the MoE norm's gain only, in place of the mix the MoE will see) and asks L2 for
// their NVFP4 weights.  Only L2 is touched: the MoE's own loads and sums are unchanged, so a wrong guess costs
// bandwidth, never bits.
constexpr int kGuessWarps = 8;

template <class W>
__global__ void __launch_bounds__(32 * kGuessWarps)
    k_moe_guess(const float* x, const float* __restrict__ norm_w, float norm_offset, const W* __restrict__ router,
                const float* __restrict__ bias, int sigmoid, int E, int H, float* scores) {
  const int lane = threadIdx.x & 31, e = blockIdx.x * kGuessWarps + (threadIdx.x >> 5);
  if (e >= E) return;
  const W* w = router + size_t(e) * H;
  float acc = 0.f;
  for (int k = lane; k < H; k += 32) {
    const float g = norm_w ? (norm_offset + __ldg(norm_w + k)) : 1.f;
    acc = __fmaf_rn(float(w[k]), x[k] * g, acc);
  }
  acc = warp_tree_sum(acc);
  if (lane == 0) scores[e] = (sigmoid ? sigm(acc) : acc) + (bias ? bias[e] : 0.f);
}

__device__ __forceinline__ void l2_prefetch_bulk(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#endif
}

// L2 warm-up of weights a later kernel reads (l2_warm): the ranges laid end to end in pieces of 16 KB, whole 16
// bytes of a piece from a 16-byte boundary (what the instruction takes; the few bytes left come with the launch that
// reads them).  A grid of a thread a piece: thread t of the grid asks for the t-th.  A grid of fewer blocks (spread,
// l2_warm's blocks): block b's thread j asks for pieces b + blocks j, and on by the grid's threads.  A block's
// requests reach L2 one after another, so there the blocks set the rate the bytes are asked at: at the bus's rate L2
// brings them all, at several times it only part of them.
__global__ void k_l2_warm(L2Ranges r, bool spread) {
  constexpr size_t kPiece = 16384;
  size_t total = 0;
  for (int i = 0; i < r.count; ++i) total += (r.n[i] + kPiece - 1) / kPiece;
  const size_t blocks = gridDim.x, threads = blocks * blockDim.x;
  const size_t first = spread ? blockIdx.x + blocks * threadIdx.x : size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t p = first; p < total; p += threads) {
    size_t t = p;
    for (int i = 0; i < r.count; ++i) {
      const size_t pieces = (r.n[i] + kPiece - 1) / kPiece;
      if (t < pieces) {
        const size_t off = t * kPiece;
        const uint32_t n = uint32_t(min(kPiece, r.n[i] - off)) & ~15u;
        const uint8_t* a = static_cast<const uint8_t*>(r.p[i]) + off;
        if (n && (reinterpret_cast<uintptr_t>(a) & 15u) == 0) l2_prefetch_bulk(a, n);
        break;
      }
      t -= pieces;
    }
  }
}

// An expert-major plane: one expert's bytes contiguous, per_expert of them (or grouped via group_base + group_off).
struct PrefetchPlane {
  const uint8_t* base = nullptr;
  const uint8_t* const* group_base = nullptr;
  size_t group_off = 0;
  size_t per_expert = 0;
  int group_experts = 0;
};

// Many blocks: block (j, q) asks L2 for plane q of the expert whose score ranks j-th (higher
// first, lower index on ties), a 16 KB piece a thread, so the requests go out at once.
__global__ void __launch_bounds__(256) k_moe_prefetch_wide(const float* scores, int E, const uint8_t* resident,
                                                           PrefetchPlane p0, PrefetchPlane p1, PrefetchPlane p2,
                                                           PrefetchPlane p3) {
  __shared__ float s_sc[256];
  __shared__ int s_e;
  const int tid = threadIdx.x, j = blockIdx.x;
  if (tid == 0) s_e = -1;
  if (tid < E) s_sc[tid] = fmaxf(scores[tid], -FLT_MAX);  // NaNs tie at the bottom, ordered by expert index
  __syncthreads();
  if (tid < E) {
    const float v = s_sc[tid];
    int rank = 0;
    for (int i = 0; i < E; ++i) rank += s_sc[i] > v || (s_sc[i] == v && i < tid);
    if (rank == j) s_e = tid;
  }
  __syncthreads();
  const int e = s_e;
  const PrefetchPlane pl = blockIdx.y == 0 ? p0 : blockIdx.y == 1 ? p1 : blockIdx.y == 2 ? p2 : p3;
  if (e < 0 || (!pl.base && !pl.group_base)) return;
  if (resident && !resident[e]) return;
  constexpr size_t kPiece = 16384;
  const uint8_t* a = nullptr;
  if (pl.group_base && pl.group_experts > 0) {
    const int grp = e / pl.group_experts;
    const int le = e - grp * pl.group_experts;
    const uint8_t* gbase = pl.group_base[grp];
    if (!gbase) return;
    a = gbase + pl.group_off + size_t(le) * pl.per_expert;
  } else {
    a = pl.base + size_t(e) * pl.per_expert;
  }
  const size_t pieces = (pl.per_expert + kPiece - 1) / kPiece;
  for (size_t c = tid; c < pieces; c += blockDim.x) {
    const size_t off = c * kPiece;
    const uint32_t n = uint32_t(min(kPiece, pl.per_expert - off)) & ~15u;
    if (n && ((reinterpret_cast<uintptr_t>(a + off) & 15u) == 0)) l2_prefetch_bulk(a + off, n);
  }
}

}  // namespace

void moe_guess_scores(const float* x, const float* norm_w, float norm_offset, const bf16* router_b16,
                      const float* router_f32, const float* bias, bool gating_sigmoid, int E, int H, float* scores,
                      cudaStream_t st) {
  if (!sm90_or_newer() || E <= 0 || E > 256 || H <= 0 || !x || !scores || (!router_b16 && !router_f32)) return;
  const int grid = (E + kGuessWarps - 1) / kGuessWarps;
  if (router_b16)
    k_moe_guess<bf16><<<grid, 32 * kGuessWarps, 0, st>>>(x, norm_w, norm_offset, router_b16, bias, int(gating_sigmoid),
                                                          E, H, scores);
  else
    k_moe_guess<float><<<grid, 32 * kGuessWarps, 0, st>>>(x, norm_w, norm_offset, router_f32, bias,
                                                           int(gating_sigmoid), E, H, scores);
}

// Of the n best-scored experts (0 or less: all top_k), the planes of `all` (gate|up codes, their scales, down codes,
// their scales) that the bits of `planes` name.  The planes asked for, first in the grid: no block for one left out.
static void prefetch_planes(const float* scores, int E, int top_k, const uint8_t* resident, int planes, int n,
                            const PrefetchPlane (&all)[4], cudaStream_t st) {
  PrefetchPlane p[4] = {};
  int np = 0;
  for (int q = 0; q < 4; ++q)
    if (planes & (1 << q)) p[np++] = all[q];
  const int k = n > 0 ? std::min(n, top_k) : top_k;
  k_moe_prefetch_wide<<<dim3(k, np), 256, 0, st>>>(scores, E, resident, p[0], p[1], p[2], p[3]);
}

void moe_prefetch(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up, const ExpertMat& down,
                  int planes, int n, cudaStream_t st) {
  if (!sm90_or_newer() || !(planes & 15) || !scores || E < 1 || E > 256 || top_k < 1 ||
      top_k > std::min(E, kMoeRouteMaxTopK) || gate_up.packed() || down.packed())
    return;
  const size_t gu_n = size_t(gate_up.N), dn_n = size_t(down.N);
  const PrefetchPlane all[4] = {{gate_up.q, nullptr, 0, gu_n * size_t(H) / 2, 0},
                                {gate_up.s, nullptr, 0, gu_n * size_t(H) / 16, 0},
                                {down.q, nullptr, 0, dn_n * size_t(I) / 2, 0},
                                {down.s, nullptr, 0, dn_n * size_t(I) / 16, 0}};
  prefetch_planes(scores, E, top_k, nullptr, planes, n, all, st);
}

void moe_prefetch_grouped(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up,
                          const ExpertMat& down, const ExpertGroupTable& gt_gu, const ExpertGroupTable& gt_dn,
                          const uint8_t* resident, int planes, int n, cudaStream_t st) {
  if (!sm90_or_newer() || !(planes & 15) || !scores || E < 1 || E > 256 || top_k < 1 ||
      top_k > std::min(E, kMoeRouteMaxTopK) || gate_up.packed() || down.packed() || !gt_gu.group_base ||
      gt_gu.group_experts <= 0 || !gt_dn.group_base || gt_dn.group_experts <= 0)
    return;
  const size_t gu_n = size_t(gate_up.N), dn_n = size_t(down.N);
  const PrefetchPlane all[4] = {
      {nullptr, gt_gu.group_base, gt_gu.data_off, gu_n * size_t(H) / 2, gt_gu.group_experts},
      {nullptr, gt_gu.group_base, gt_gu.scales_off, gu_n * size_t(H) / 16, gt_gu.group_experts},
      {nullptr, gt_dn.group_base, gt_dn.data_off, dn_n * size_t(I) / 2, gt_dn.group_experts},
      {nullptr, gt_dn.group_base, gt_dn.scales_off, dn_n * size_t(I) / 16, gt_dn.group_experts}};
  prefetch_planes(scores, E, top_k, resident, planes, n, all, st);
}

bool l2_warm(const L2Ranges& r, cudaStream_t st, int blocks) {
  if (!sm90_or_newer()) return false;
  size_t pieces = 0;
  for (int i = 0; i < r.count; ++i) pieces += (r.n[i] + 16383) / 16384;
  if (!pieces) return false;
  if (blocks > 0) k_l2_warm<<<unsigned(std::min(pieces, size_t(blocks))), 128, 0, st>>>(r, true);
  else k_l2_warm<<<unsigned((pieces + 127) / 128), 128, 0, st>>>(r, false);
  return true;
}

void L2Ranges::add(const BlockMat& W, int K) {
  const BlockLayout lo = blocks_layout(W.dtype);
  if (!W.data || lo.values <= 0 || K % lo.values) return;
  const size_t blocks = size_t(W.rows) * size_t(K / lo.values);
  add(W.data, blocks * size_t(lo.stride));
  add(W.scales, blocks * size_t(lo.scales) * sizeof(uint16_t));
}

// The blocks: the caller's, a GPU's tuning table's count unless an option says (ahead_blocks, gdn_ahead_blocks and
// mixer_ahead_blocks in variants/sm120/tables/rtxpro6000.toml and rtx5090.toml say how each was measured).
bool blocks_ahead(const L2Ranges& r, const Launch& L, int blocks) {
  return blocks > 0 && l2_warm(r, L.st, blocks);
}

}  // namespace flyx::cuda
