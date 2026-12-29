// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (expert_cache.cu): a round's routed experts found in a layer's device slots, or brought
// there from pinned host memory, ahead of the layer's expert GEMMs, which read every expert through the layer's base
// table.  An expert that leaves the device without a host copy takes the host place of the one that comes in: every
// expert has one home, and a layer's host places hold the experts its slots do not.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace flyx::cuda {

constexpr int kExpertCacheExperts = 1024;  // the most experts a cached layer has
constexpr int kExpertCachePairs = 1024;    // the most (row, expert) pairs one plan takes

// expert_slot of an expert without a slot: its bytes are the pinned host copy's (kExpertCacheHost), or it stays on the
// device at an address no round changes (kExpertCachePinned).
constexpr int32_t kExpertCacheHost = -1;
constexpr int32_t kExpertCachePinned = -2;

// A cached layer's counts since its tables were written, in distinct routed experts of a plan: found at a fixed device
// address, found in a slot, copied into one, and left in host memory because the round needed more slots than it has.
struct ExpertCacheHead {
  int32_t slots = 0;
  uint32_t tick = 0;  // plans made: the clock of slot_used
  uint64_t pinned = 0, hits = 0, fills = 0, mapped = 0;
};

// An expert's bytes from its host copy at `src` to the slot at `dst`; `back`: where the slot's own bytes go first (the
// place at `src`), the expert that leaves it having no other copy (null: it has one).
struct ExpertCacheCopy {
  const uint8_t* src = nullptr;
  uint8_t* dst = nullptr;
  uint8_t* back = nullptr;
};

// A layer's cache on the device.  The addresses do not change while the model is open, so a captured round graph
// holds them; the slot count and everything a plan changes lie behind them.
struct ExpertCacheTables {
  ExpertCacheHead* head = nullptr;
  int32_t* slot_expert = nullptr;       // [experts]: the expert whose bytes slot s holds (-1: none)
  uint32_t* slot_used = nullptr;        // [experts]: the tick of the last plan that routed to slot s
  uint8_t** slot_base = nullptr;        // [experts]: slot s's device address
  int32_t* expert_slot = nullptr;       // [experts]: expert e's slot, kExpertCacheHost or kExpertCachePinned
  uint32_t* expert_bonus = nullptr;     // [experts]: ticks an expert's last use counts later by (its prior)
  int32_t* copies = nullptr;            // the last plan's copies, and the list of them [experts]
  ExpertCacheCopy* copy = nullptr;
  const uint8_t** bases = nullptr;      // [experts]: the layer's base table, what its GEMMs read (ExpertGroupTable)
  const uint8_t** hosts = nullptr;      // [experts]: the experts' pinned host copies (null: on the device alone)
  uint8_t* resident = nullptr;          // [experts]: 1 where bases[e] is device memory
  int experts = 0;
  size_t bytes = 0;                     // an expert's bytes, a multiple of 16
};

// Gives every expert of `ids` [pairs] that lies in host memory a slot: the slots whose expert was routed to longest ago
// (slot_used + expert_bonus, the lower slot on a tie), never one this plan's own ids need.  Rewrites bases, resident,
// hosts and the slot tables, and lists the copies expert_cache_fill makes.  An expert past the slots stays in host
// memory, where its base goes on pointing: the GEMMs read the same bytes either way.
void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st);

// The last plan's copies, read (and, with a copy's `back`, written) by the shaders in mapped host memory, in one launch
// of `blocks` blocks (0: kExpertCacheFillBlocks); none: every block leaves at once.  Bytes [lo, hi) of every expert
// copied (hi 0: up to its last), both multiples of 16.
constexpr int kExpertCacheFillBlocks = 128;
// Copies made beside other work on the device (a latent block's mixer and projections), in fewer blocks than a fill
// alone: docs/design/weight-offload.md's "Why these defaults" has what 16 rests on.
constexpr int kExpertCacheBesideBlocks = 16;
void expert_cache_fill(const ExpertCacheTables& t, cudaStream_t st, int blocks = 0, size_t lo = 0, size_t hi = 0);

// A latent block's round: the plan on `st` (its end recorded on `fork`), then the copies on `side`, beside what `st`
// runs next, and `join` recorded after them, which the block's first expert GEMM waits for.  With `first` (a multiple
// of 16 below an expert's bytes: where its down planes start, after its gate|up's), the copies' first `first` bytes
// an expert go first, `first_join` recorded after them: the gate|up GEMM waits for that alone, and the down GEMM for
// `join`, while the rest copy beside the gate|up GEMM and its activation.  A graph captured over such rounds gains at
// most kExpertCacheBesideForks branches a block: the plan's to the copies, the first part's to the gate|up GEMM, and
// the copies' to what `side` runs next (the next block's copies); and with `first` kExpertCacheBesideKernels kernels
// past expert_cache_plan's and expert_cache_fill's.
constexpr size_t kExpertCacheBesideForks = 3;
constexpr size_t kExpertCacheBesideKernels = 1;
void expert_cache_beside(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st, cudaStream_t side,
                         cudaEvent_t fork, cudaEvent_t join, size_t first = 0, cudaEvent_t first_join = nullptr);

}  // namespace flyx::cuda
