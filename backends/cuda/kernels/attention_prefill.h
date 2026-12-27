// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/variants/flash_gqa_split.h"

namespace flyx::cuda {

struct Out;  // common/device.cuh

constexpr int kFlashGqaMaxSplits = 8;
// A pass's keys in `count` splits, each a softmax of its own left in `partial` ([rows][nh][count][hd + 2]: its
// maximum, its sum, its output); chunk: the keys of a split but the last two, which halve the last chunk.
struct FlashSplit {
  float* partial = nullptr;  // null: the keys in one split, its output written to `out`
  int count = 1, chunk = 0;
};

// attention_flash on FP8 and NVFP4 caches at head dims 128 and 256, any number of query heads a KV head
// (k_flash_gqa_scaled); false (nothing launched): another shape, sinks, a sliding window or a ring.
bool attention_flash_scaled(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                            const DevParams* P, const float* gate, int ld_gate, const Out& out, int ld_out,
                            const Launch& L, int pos_add, const FlashWindow& win, const FlashSplit& split = {});

// attention_flash_scaled's caches and shapes on FP8 tensor cores where KernelOptions::flash_fp8 asks for them, q, p and
// NVFP4's values rounded to e4m3 (k_flash_gqa_fp8); false (nothing launched): the option off, another cache or shape,
// or a device that refuses the kernel's shared memory.
bool attention_flash_fp8(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                         const float* gate, int ld_gate, const Out& out, int ld_out, const Launch& L, int pos_add,
                         const FlashWindow& win, const FlashSplit& split);

// FP8 grouped prefill over a long prefix, its keys in splits that run at once, combined in their order.  The cuts
// depend on `prefix` alone. The caller reserves rows * nh * splits * (hd + 2) floats.
bool attention_flash_gqa_split(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, int prefix, int splits,
                               float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
                               float* partial, const Launch& L, int pos_add = 0);

}  // namespace flyx::cuda
