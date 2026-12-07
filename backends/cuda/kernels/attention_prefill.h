// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {

constexpr int kFlashGqaMaxSplits = 8;

struct FlashGqaSplitConfig {
  int prefix_min = 0;
  int row_min = 0;
  int row_max = 0;
  int heads_per_block = 0;
  int splits = 0;
};

FlashGqaSplitConfig flash_gqa_split_config(int sku, int nh, int nkv, int hd, int rows);
size_t flash_gqa_split_partial_floats(int sku, int nh, int nkv, int hd, int max_rows);

// FP8 grouped prefill over a long prefix. The caller reserves rows * nh * splits * (hd + 2) floats.
bool attention_flash_gqa_split(int hb, const float* q, KvRef kv, int nh, int nkv, int hd, int rows,
                               int prefix, int splits, float scale, const DevParams* P, const float* gate,
                               int ld_gate, float* out, int ld_out, float* partial, const Launch& L, int pos_add = 0);

}  // namespace flyx::cuda
