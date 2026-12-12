// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A group's runs in one round launch (gemm_blocks_round_group): the dp4a kernel over the runs and the split kernel's
// group mode, in a translation unit of their own (gemm_blocks_ops.h): the kernels are instantiated only for the
// block types compiled for groups, not for every type a round unit holds.
#include "backends/cuda/kernels/gemm_blocks_round_impl.cuh"

namespace flyx::cuda {

RoundGroupFn round_group_ops(int dtype) { return round_group_of<FQ8_0>(dtype); }

}  // namespace flyx::cuda
