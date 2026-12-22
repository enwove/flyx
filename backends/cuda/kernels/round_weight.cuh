// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading a RoundWeight's rows, bf16 or float32, eight values at a time (loop_ctrl.cu, linear_f32.cu).
#pragma once

#include <cstddef>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

constexpr int kLoopLinearBlock = 256;  // the threads of a block of the float32 linears and of the gates' apply
inline int loop_rows(int rows) { return rows == 1 ? 1 : rows == 2 ? 2 : 4; }

// Load 8 contiguous values from a bf16 or float32 weight row at element offset (aligned 16B for bf16, 16B for f32).
__device__ __forceinline__ void load_w8(const bf16* w, int idx8, float (&out)[8]) {
  unpack8(__ldg(reinterpret_cast<const uint4*>(w) + idx8), out);
}
__device__ __forceinline__ void load_w8(const float* w, int idx8, float (&out)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8);
  const float4 b = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8 + 1);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

// Eight contiguous values of a bf16 or float32 weight row as they lie in memory (aligned 16B), widened where they are
// summed: load_w8's values, asked for ahead of the sums that take them.
template <class W>
struct Weights8;
template <>
struct Weights8<bf16> {
  uint4 raw;
  __device__ __forceinline__ void load(const bf16* w, int idx8) {
    raw = __ldg(reinterpret_cast<const uint4*>(w) + idx8);
  }
  __device__ __forceinline__ void widen(float (&out)[8]) const { unpack8(raw, out); }
};
template <>
struct Weights8<float> {
  float4 a, b;
  __device__ __forceinline__ void load(const float* w, int idx8) {
    a = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8);
    b = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8 + 1);
  }
  __device__ __forceinline__ void widen(float (&out)[8]) const {
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  }
};

// A controller owns a grid plane, so the choice of width is uniform across a block and made outside the dot product.
template <typename Dot>
__device__ __forceinline__ void with_weight_row(RoundWeight w, size_t offset, Dot dot) {
  if (w.b16) dot(w.b16 + offset);
  else dot(w.f32 + offset);
}

}  // namespace flyx::cuda
