// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Paged row-result kernel entry points for Inkling-2 (Class 5: zero-copy AttnRes bank mixing).
#pragma once

#include <cuda_runtime.h>

namespace flyx::cuda {

constexpr int kPagedBankMaxStates = 64;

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

}  // namespace flyx::cuda
