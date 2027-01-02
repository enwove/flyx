// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <type_traits>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"

namespace flyx::cuda {
namespace {

// Only an MXFP4 expert stores the scale as E8M0. Address its plane in bytes before applying any offsets:
// there is no padding between rows, even when a row has an odd number of blocks.
template <class F>
struct MoeScaleRow {
  using Stored = std::conditional_t<std::is_same_v<F, FMXFP4>, uint8_t, uint16_t>;
  const Stored* data;

  static __device__ __forceinline__ MoeScaleRow at(const uint16_t* plane, size_t first_block) {
    if constexpr (kScalesInBlock<F>) return {};
    else return {reinterpret_cast<const Stored*>(plane) + first_block * F::kScales};
  }
  // Only formats with a block header in the scales plane pass it to block_unit and block_load.
  __device__ __forceinline__ const uint16_t* head() const {
    if constexpr (kHeadInScales<F>) return data;
    else return nullptr;
  }
  __device__ __forceinline__ uint32_t word(const uint8_t* w, size_t blk) const {
    if constexpr (std::is_same_v<F, FMXFP4>) return mxfp4_scale_bits(data[blk]);
    else return block_scales_word<F>(w, data, blk);
  }
  __device__ __forceinline__ float scale(const uint8_t* w, size_t blk, int i) const {
    if constexpr (F::kScales == 1) return scale_bits<F>(word(w, blk));
    else return block_scale<F>(w, data, blk, i);
  }
};

}  // namespace
}  // namespace flyx::cuda
