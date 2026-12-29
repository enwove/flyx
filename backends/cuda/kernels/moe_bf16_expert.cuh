// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a kernel finds one expert's bf16 weights: in its layer's one matrix, or in its paged group's object.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"

namespace flyx::cuda {

struct Bf16Expert {
  const bf16* w;  // its rows [N][K]
  float scale;    // its per-expert scale, 1 without
};
// Expert e of the layer: W [n_experts][N][K] and RS [n_experts] (null: 1), or where gt has a table the planes of e's
// group at e's place in it (W and RS unread).  Only addresses follow gt: the same rows, so the same sums.
__device__ __forceinline__ Bf16Expert bf16_expert(const ExpertGroupTable& gt, const bf16* W, const float* RS, int e,
                                                  int N, int K) {
  if (gt.group_base) {
    const int g = e / gt.group_experts;
    const uint8_t* base = gt.group_base[g];
    e -= g * gt.group_experts;
    W = reinterpret_cast<const bf16*>(base + gt.data_off);
    RS = gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr;
  }
  return {W + size_t(e) * N * K, RS ? RS[e] : 1.f};
}
// The expert a lane of the warp found, in all of its lanes.
__device__ __forceinline__ Bf16Expert bf16_expert_of_lane(const Bf16Expert& found, int lane) {
  const auto at = __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(found.w), lane);
  return {reinterpret_cast<const bf16*>(at), __shfl_sync(0xffffffffu, found.scale, lane)};
}

}  // namespace flyx::cuda
