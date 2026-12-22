// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/variants/flash_gqa_split.h"

namespace flyx::cuda {

constexpr int kFlashGqaMaxSplits = 8;

// FP8 grouped prefill over a long prefix. The caller reserves rows * nh * splits * (hd + 2) floats.
bool attention_flash_gqa_split(int hb, const float* q, KvRef kv, int nh, int nkv, int hd, int rows,
                               int prefix, int splits, float scale, const DevParams* P, const float* gate,
                               int ld_gate, float* out, int ld_out, float* partial, const Launch& L, int pos_add = 0);

}  // namespace flyx::cuda
