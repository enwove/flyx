// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Row buffers (RowBufs) laid out in memory their holder gives: a sequence's own for its rounds (runtime/state.cpp), a
// prompt pass's carried rows in the shared slab, in a plan's own memory or beside a sequence (runtime/row_buffers.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "backends/cuda/backend.h"

namespace flyx::cuda {

// Gives the next `bytes` bytes of a layout; a dry one counts them.
using TakeBytes = std::function<void*(size_t bytes)>;

// Takes buffers one after another from `base`, each at a multiple of 256 bytes.
struct TakeFrom {
  uint8_t* base = nullptr;
  size_t off = 0;
  void* operator()(size_t bytes) {
    void* const at = bytes ? base + off : nullptr;
    off += (bytes + 255) / 256 * 256;
    return at;
  }
};

// Row buffers for R rows; prefill keeps the carried rows and buffers shared across nodes here. Each node's
// temporaries live in the fixed-VA paged workspace (carve_prefill_workspace / PagedRuntime).
// When !prefill (decode rounds), lays out the full round buffer set in the session arena.
void alloc_rows(const flyx_bmodel* m, int R, bool prefill, RowBufs* b, const TakeBytes& alloc,
                const LayerMajor* lm = nullptr, uint64_t* carried_bytes = nullptr, int enclosing_rows = 0);

// A prompt pass's row buffers for `rows` rows, in one set or a set a sub-pass (lm), with the pass's own inputs and
// rings where the model or the plan asks for them.
void carve_prefill(const flyx_bmodel* m, int rows, LayerMajor* lm, RowBufs* buffers, const TakeBytes& take,
                   uint64_t* carried_bytes = nullptr);

// A MoE block one of whose kernels takes stage_elems values of a whole chunk (moe.cu): MXFP4 pass experts (their 8-bit,
// MXFP8 and bf16 rows) and experts in bf16 (moe_bf16_pass, from bf16_a).  GGML blocks of other types stage a chunk in
// the 8-bit views alone (MoeScratch::q8_capacity) and NVFP4 experts keep chunks of 256.  By the experts' format, on
// the device or cold, not by where they are: a session's estimate and the bound model then size one stage.
bool stage_pass_block(const MoeBlock& f);

// Conditional prefill workspace required by decode-once weight staging at width `rows`.
// Allocates 0 bytes for decode passes, passes below every configured crossover, or GPUs without table rules.
void decode_once_stage_need(const flyx_bmodel* m, int rows, size_t* codes_bytes, size_t* scales_bytes);

}  // namespace flyx::cuda
