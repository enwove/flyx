// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace flyx::cuda {

void blocks_unpack(int dtype, const uint8_t* payload, const uint16_t* scales, size_t n, uint8_t* file);

struct BlockLayout {
  // Per block: weights, bytes in the file, payload bytes on the device and scales beside them (0: the payload has
  // them).
  int values, bytes, stride, scales;
};
BlockLayout blocks_layout(int dtype);  // values 0: not a type the kernels take

// MXFP4 weights that take MXFP8 inputs (BlockMat::e8): their blocks' E8M0 exponents, a byte a block, in rows of K / 32
// bytes on a 16-byte stride (moe_mxfp4_mxfp8.cu reads a row's 4, 8 or 16 units at once, aligned).
constexpr int mxfp4_e8_pitch(int K) { return (K / 32 + 15) / 16 * 16; }

}  // namespace flyx::cuda
