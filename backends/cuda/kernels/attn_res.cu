// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Block Attention Residuals: depth-wise mixing over RMS-normalized states, from a bank or by pointer.
#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/kernels/attn_res_row.cuh"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attn_res.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

// Zero-copy AttnRes bank reader for paged row-result objects (Class 5): each bank entry points directly
// to its producer visit's active row-result slice (streaming arena or fixed VA) rather than a contiguous copy.
struct AttnResRowPaged {
  const float* const* ptrs;
  size_t row_offset;
  size_t stride;
  int n_blocks;
  static constexpr const float* pushed = nullptr;
  const float* cur;

  __device__ __forceinline__ const float* state(int m) const {
    return m < n_blocks ? ptrs[m] + row_offset : cur;
  }
};

template <int NQ, bool Lean = false, class RowT = AttnResRow>
__device__ __forceinline__ void attn_res_mix_row(const RowT& row, const float* queries, int H, bool vec4,
                                                 float* out0, float* out) {
  const int M = row.n_blocks + int(row.pushed != nullptr) + 1;
  __shared__ float alpha[NQ][kMaxResStates];
  attn_res_weights<NQ, 1, Lean>(row, M, queries, H, vec4, alpha);
  if (vec4 && ((reinterpret_cast<uintptr_t>(out0) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0)
    attn_res_mix_channels<1, 4>(row, M, H / 4, alpha, reinterpret_cast<float4*>(out0),
                                reinterpret_cast<float4*>(out), row.stride / 4);
  else
    attn_res_mix_channels<1, 4>(row, M, H, alpha, out0, out, row.stride);
}

template <int NQ, bool Lean>
__device__ __forceinline__ void attn_res_mix_block(const float* __restrict__ bank, int n_blocks,
                                                   const float* __restrict__ cur, const float* __restrict__ queries,
                                                   int q0, int rows, int H, float* __restrict__ out) {
  pdl_trigger();
  const size_t offset = size_t(blockIdx.x) * H, stride = size_t(rows) * H;
  const AttnResRow row{n_blocks ? bank + offset : nullptr, stride, n_blocks, nullptr, cur + offset};
  const bool vec4 = (H & 3) == 0 && ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(cur) |
                                      reinterpret_cast<uintptr_t>(queries)) & 15u) == 0;
  const int query = q0 + int(blockIdx.y);
  float* dest = out + size_t(query) * stride + offset;
  attn_res_mix_row<NQ, Lean>(row, queries + size_t(query) * H, H, vec4, dest, dest);
}

template <int NQ>
__global__ void __launch_bounds__(512) k_attn_res_mix(const float* __restrict__ bank, int n_blocks,
                                                      const float* __restrict__ cur, const float* __restrict__ queries,
                                                      int q0, int rows, int H, float* __restrict__ out) {
  attn_res_mix_block<NQ, false>(bank, n_blocks, cur, queries, q0, rows, H, out);
}

// Option attn_res_lean: four queries in two blocks an SM (k_attn_res_mix<4> takes 86 registers: one block).  Measured
// on fewer queries the same way, the one-query mix was slower at three blocks and the three-query one no faster.
__global__ void __launch_bounds__(512, 2)
    k_attn_res_mix_lean4(const float* __restrict__ bank, int n_blocks, const float* __restrict__ cur,
                         const float* __restrict__ queries, int q0, int rows, int H, float* __restrict__ out) {
  attn_res_mix_block<4, true>(bank, n_blocks, cur, queries, q0, rows, H, out);
}

template <int NQ, bool Lean>
__device__ __forceinline__ void attn_res_mix_ptrs_block(const PagedBankPtrs& bank_ptrs, int n_blocks,
                                                        const float* __restrict__ cur,
                                                        const float* __restrict__ queries, int q0, int rows, int H,
                                                        bool vec4, float* __restrict__ out) {
  pdl_trigger();
  const size_t offset = size_t(blockIdx.x) * H, stride = size_t(rows) * H;
  const AttnResRowPaged row{bank_ptrs.ptr, offset, stride, n_blocks, cur + offset};
  const int query = q0 + int(blockIdx.y);
  float* dest = out + size_t(query) * stride + offset;
  attn_res_mix_row<NQ, Lean>(row, queries + size_t(query) * H, H, vec4, dest, dest);
}

template <int NQ>
__global__ void __launch_bounds__(512)
    k_attn_res_mix_ptrs(PagedBankPtrs bank_ptrs, int n_blocks, const float* __restrict__ cur,
                        const float* __restrict__ queries, int q0, int rows, int H, bool vec4,
                        float* __restrict__ out) {
  attn_res_mix_ptrs_block<NQ, false>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
}

__global__ void __launch_bounds__(512, 2)
    k_attn_res_mix_ptrs_lean4(PagedBankPtrs bank_ptrs, int n_blocks, const float* __restrict__ cur,
                              const float* __restrict__ queries, int q0, int rows, int H, bool vec4,
                              float* __restrict__ out) {
  attn_res_mix_ptrs_block<4, true>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
}

struct PagedPtrChunk {
  const uint8_t* ptr[kPagedPtrChunkMax]{};
};

__global__ void k_write_paged_ptr_table(const uint8_t** __restrict__ dst, PagedPtrChunk chunk, int n) {
  const int i = threadIdx.x;
  if (i < n) dst[i] = chunk.ptr[i];
}

}  // namespace

void attn_res_mix(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries, int rows,
                  int H, float* out, cudaStream_t st, bool lean) {
  if (n_blocks < 0 || n_blocks >= kMaxResStates)
    throw std::runtime_error("attn_res_mix: bank depth exceeds kMaxResStates");
  if (rows <= 0 || n_queries <= 0) return;
  if (rows <= FLYX_MAX_ROWS) {
    // Round queries have independent outputs. One block per (row, query) duplicates only reads and
    // the state RMS, with the same lane order as the grouped queries of a longer pass.
    k_attn_res_mix<1><<<dim3(rows, n_queries), 512, 0, st>>>(bank, n_blocks, cur, queries, 0, rows, H, out);
    return;
  }
  for (int q0 = 0; q0 < n_queries; q0 += 4) {
    const int nq = std::min(4, n_queries - q0);
    if (lean && nq == 4) {  // option attn_res_lean
      k_attn_res_mix_lean4<<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out);
      continue;
    }
    switch (nq) {
      case 1: k_attn_res_mix<1><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      case 2: k_attn_res_mix<2><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      case 3: k_attn_res_mix<3><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      default: k_attn_res_mix<4><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
    }
  }
}

void attn_res_mix_ptrs(const PagedBankPtrs& bank_ptrs, int n_blocks, const float* cur, const float* queries,
                       int n_queries, int rows, int H, float* out, cudaStream_t st, bool lean) {
  static_assert(kPagedBankMaxStates == kMaxResStates);
  if (n_blocks < 0 || n_blocks >= kMaxResStates)
    throw std::runtime_error("attn_res_mix_ptrs: bank depth exceeds kMaxResStates");
  if (rows <= 0 || n_queries <= 0) return;
  uintptr_t align_bits = reinterpret_cast<uintptr_t>(cur) | reinterpret_cast<uintptr_t>(queries);
  for (int m = 0; m < n_blocks; ++m) align_bits |= reinterpret_cast<uintptr_t>(bank_ptrs.ptr[m]);
  const bool vec4 = (H & 3) == 0 && (align_bits & 15u) == 0;
  if (rows <= FLYX_MAX_ROWS) {
    k_attn_res_mix_ptrs<1><<<dim3(rows, n_queries), 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, 0, rows, H, vec4,
                                                                  out);
    return;
  }
  for (int q0 = 0; q0 < n_queries; q0 += 4) {
    const int nq = std::min(4, n_queries - q0);
    if (lean && nq == 4) {
      k_attn_res_mix_ptrs_lean4<<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
      continue;
    }
    switch (nq) {
      case 1:
        k_attn_res_mix_ptrs<1><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      case 2:
        k_attn_res_mix_ptrs<2><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      case 3:
        k_attn_res_mix_ptrs<3><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      default:
        k_attn_res_mix_ptrs<4><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
    }
  }
}

void write_paged_ptr_table(const uint8_t** dst, const uint8_t* const* src, int n, cudaStream_t st) {
  if (!dst || !src || n <= 0) return;
  for (int off = 0; off < n; off += kPagedPtrChunkMax) {
    const int cnt = std::min(kPagedPtrChunkMax, n - off);
    PagedPtrChunk chunk{};
    for (int i = 0; i < cnt; ++i) chunk.ptr[i] = src[off + i];
    const int threads = ((cnt + 31) / 32) * 32;
    k_write_paged_ptr_table<<<1, threads, 0, st>>>(dst + off, chunk, cnt);
  }
}

}  // namespace flyx::cuda
