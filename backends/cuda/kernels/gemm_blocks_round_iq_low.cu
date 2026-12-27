// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The round kernels on GGML block weights for IQ1 and IQ2 (codebooks of 1 and 2 bits a weight): one group's translation unit
// (gemm_blocks_ops.h), so the block types compile side by side.
#include "backends/cuda/kernels/gemm_blocks_round_impl.cuh"

namespace flyx::cuda {

RoundFn round_ops_iq_low(int dtype) { return round_ops_of<FIQ1_S, FIQ1_M, FIQ2_XXS, FIQ2_XS, FIQ2_S>(dtype); }
RoundWideFn round_wide_ops_iq_low(int dtype) { return round_wide_of<FIQ1_S, FIQ1_M, FIQ2_XXS, FIQ2_XS, FIQ2_S>(dtype); }
bool round_warps_iq_low(int dtype) { return round_warps_of<FIQ1_S, FIQ1_M, FIQ2_XXS, FIQ2_XS, FIQ2_S>(dtype); }

}  // namespace flyx::cuda
