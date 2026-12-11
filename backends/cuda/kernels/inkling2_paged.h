// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Paged row-result kernel entry points for Inkling-2 (Class 5: zero-copy AttnRes bank mixing).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace flyx::cuda {

constexpr int kPagedBankMaxStates = 64;
constexpr int kPagedPtrChunkMax = 128;

// By-value device pointer table passed in kernel constant memory so attn_res_mix_ptrs reads directly
// from each producer visit's active ObjectTable row-result slice (streaming-arena address when streamed,
// fixed VA when resident) without copying into a contiguous bank.
struct PagedBankPtrs {
  const float* ptr[kPagedBankMaxStates]{};
};

// Bit-identical to attn_res_mix(), but reads bank block m from bank_ptrs.ptr[m] + row * H instead of
// bank + (m * rows + row) * H.
void attn_res_mix_ptrs(const PagedBankPtrs& bank_ptrs, int n_blocks, const float* cur, const float* queries,
                       int n_queries, int rows, int H, float* out, cudaStream_t st, bool lean = false);

// Write `n` device pointers from host array `src` into device array `dst` via kernel constant-memory parameters on
// stream `st`, avoiding any H2D Copy Engine DMA that would serialize compute_stream behind concurrent weight pulls.
void write_paged_ptr_table(const uint8_t** dst, const uint8_t* const* src, int n, cudaStream_t st);

}  // namespace flyx::cuda
