// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flyx::cuda {

// A launch of the rows kernel (kernels/attention_rows.cu): its warps a block at most, the blocks an SM its launch
// bounds ask (zero: none, the single-argument bounds), the stages of key tiles its copies keep in flight, and its rows
// a block at most where a KV head's query heads fit a warp's columns (as many as max_warps warps' columns hold; where
// WR = ceil(G / 8) > 1, min(rows, max_warps / WR) rows a block).
// Every configuration gives a row the same bits.
struct AttentionRowsConfig {
  int max_warps, min_blocks, stages, rows;
};

inline constexpr bool operator==(const AttentionRowsConfig& a, const AttentionRowsConfig& b) {
  return a.max_warps == b.max_warps && a.min_blocks == b.min_blocks && a.stages == b.stages && a.rows == b.rows;
}

inline constexpr AttentionRowsConfig kAttentionRowsDefault{8, 0, 2, 8};

}  // namespace flyx::cuda
