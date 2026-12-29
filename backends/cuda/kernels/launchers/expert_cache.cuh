// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (expert_cache.cu): a round's routed experts found in device slots, or brought to the device
// from pinned host memory beside the layer's expert GEMMs, which read every expert through the layer's base table and
// wait for those still on their way (kernels/expert_base.cuh).  The layers whose experts take the same bytes share one
// cache: a miss in one takes the slot of the expert any of them used longest ago, so that each layer holds as many as
// its routes keep warm.  An expert that leaves the device without a host copy takes the host place of the one that
// comes in: every expert has one home, and the host places hold the experts the slots do not.
//
// A visit of a layer launches four steps, and a pass's end a fifth:
//   plan     after the router: a missing expert gets a place in the cache's room, where its base points from now on,
//            and a slot to move to; no other table changes, so the expert that will leave is still read in its slot.
//   in       the missing experts' bytes, host place to room, beside the GEMMs.
//   (the layer's expert GEMMs)
//   out      the leaving experts' bytes, slot to the host place of the one that takes it: after `in` and the GEMMs,
//            which read a stalled expert in that place.
//   settle   the room's experts to their slots, and both layers' tables of every move: after every `out`.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "flyx/backend_types.h"

namespace flyx::cuda {

constexpr int kExpertCacheExperts = 1024;  // the most experts a cached layer has
constexpr int kExpertCachePairs = 1024;    // the most (row, expert) pairs one plan takes
// The most slots of one cache: a plan holds their ages in shared memory, of which every GPU gives a block 96 KB.
constexpr int kExpertCacheSlots = 22528;

// expert_slot of an expert that no slot holds: in host memory, or in the cache's room until the pass settles.
constexpr int32_t kExpertCacheHost = -1, kExpertCacheRoom = -2;

// A cached layer's counts since its tables were written, in distinct routed experts of a plan: found at a fixed device
// address, found in a slot, copied into one, and left in host memory: the round needed more slots than it has, or the
// CPU computes the expert (ExpertCacheSplit).
struct ExpertCacheHead {
  int32_t slots = 0;
  uint32_t layers = 1;  // the layers that plan on it, once a round each
  uint32_t tick = 0;    // plans made, every layer's: the clock of slot_used
  int32_t moves = 0;    // the experts in the room, ExpertCacheTables::moves' first
  uint64_t hits = 0, fills = 0, mapped = 0;
};

// The expert `e` of the cache's layer `layer`, as a slot names it.
struct ExpertCacheName {
  uint16_t layer = 0, expert = 0;
};

// An expert on its way to the device: its place in the room is its place in the list.
struct ExpertCacheMove {
  const uint8_t* host = nullptr;  // where it comes from
  uint8_t* back = nullptr;        // where the expert of its slot goes: the same place, or nowhere, having a host copy
  int32_t slot = 0;
  ExpertCacheName name;
  uint32_t left[2] = {};          // the chunks of its two parts (ExpertCacheTables::ahead) still to land
  bool out = false;               // its slot is free to take
};

// The moves of a layer's last plan, and its chunks landed since the model opened (ExpertArrivals::chunks).
struct ExpertCacheVisit {
  int32_t first = 0, n = 0;
  uint32_t chunks = 0;
};

// What a move changes of a layer whose expert comes or goes.
struct ExpertCacheLayerTables {
  int32_t* expert_slot = nullptr;       // [experts]: expert e's slot, kExpertCacheHost or kExpertCacheRoom
  uint32_t* due = nullptr;              // [experts]: ExpertArrivals::due
  const uint8_t** bases = nullptr;      // [experts]: the layer's base table, what its GEMMs read (ExpertGroupTable)
  const uint8_t** hosts = nullptr;      // [experts]: the experts' pinned host copies (null: on the device alone)
  uint8_t* resident = nullptr;          // [experts]: 1 where a slot holds expert e
};

// A cache on the device, as one of its layers' plans take it.  The addresses do not change while the model is open, so
// a captured round graph holds them; the slot count and everything a plan changes lie behind them.
struct ExpertCacheTables {
  ExpertCacheHead* head = nullptr;
  ExpertCacheName* slot_expert = nullptr;           // [slots]: whose bytes slot s holds
  uint32_t* slot_used = nullptr;                    // [slots]: the tick of the last plan that routed to slot s
  uint8_t** slot_base = nullptr;                    // [slots]: slot s's device address
  const ExpertCacheLayerTables* layers = nullptr;   // the cache's layers
  ExpertCacheMove* moves = nullptr;                 // [room_experts]
  uint8_t* room = nullptr;                          // room_experts x bytes
  ExpertCacheVisit* visit = nullptr;                // this layer's
  uint32_t* due = nullptr;                          // this layer's, as in `layers`
  int layer = 0, experts = 0;                       // this layer among them, and its experts
  int most_slots = 0;                               // the arrays' length: the experts of every layer of the cache
  int room_experts = 0;
  size_t bytes = 0;                                 // an expert's bytes, a multiple of 16
  size_t ahead = 0;                                 // those ahead of its down planes, likewise: what gate|up reads
};

// Once, before the first plan, and not inside a graph's capture: the plan's shared memory for kExpertCacheSlots ages.
void prepare_expert_cache();

// A plan that leaves share_milli thousandths of the round's missing experts to the CPU, rounded to the nearest and
// capped at kHybridMaxJobs.  It takes experts of at most kHybridMaxRows rows with a host copy, the fewest rows
// first, then the first in the round; none while the mailbox's last visit is unanswered (a refused one is answered).
// They keep their host address in the layer's tables, take no slot and age none; the others fill the slots as above.
// `handed` [experts] is 1 for the CPU's experts and 0 for the rest: hybrid_publish's cpu_ok, whose whole take is then
// this plan's choice.  Counts the plan's copies in visit->copied.  At most kHybridPublishPairs pairs.
struct ExpertCacheSplit {
  const HybridMailbox* box = nullptr;
  HybridVisit* visit = nullptr;
  uint8_t* handed = nullptr;
  int share_milli = 0;
  flyx_cold_split policy{};  // nonzero gpu_read_ns replaces the fixed share with a price per routed histogram
  int rows = 0;
};
void expert_cache_plan_split(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids, int pairs,
                             cudaStream_t st);

// The last plan's copies, read by the shaders from mapped host memory, in one launch of `blocks` blocks
// (0: kExpertCacheFillBlocks); none: every block leaves at once.  Bytes [lo, hi) of every expert copied (hi 0: up to
// its last), both multiples of 16.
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
// past expert_cache_plan's and expert_cache_fill's.  With `split`, the plan is expert_cache_plan_split's.
constexpr size_t kExpertCacheBesideForks = 3;
constexpr size_t kExpertCacheBesideKernels = 1;
void expert_cache_beside(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st, cudaStream_t side,
                         cudaEvent_t fork, cudaEvent_t join, size_t first = 0, cudaEvent_t first_join = nullptr,
                         const ExpertCacheSplit* split = nullptr);

}  // namespace flyx::cuda
