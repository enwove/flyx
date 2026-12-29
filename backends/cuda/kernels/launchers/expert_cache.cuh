// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (expert_cache.cu): a round's routed experts found in device slots, or brought there from
// pinned host memory, ahead of the layer's expert GEMMs, which read every expert through the layer's base table.  The
// layers whose experts take the same bytes share one cache: a miss in one takes the slot of the expert any of them used
// longest ago, so that each layer holds as many as its routes keep warm.  An expert that leaves the device without a
// host copy takes the host place of the one that comes in: every expert has one home, and the host places hold the
// experts the slots do not.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace flyx::cuda {

constexpr int kExpertCacheExperts = 1024;  // the most experts a cached layer has
constexpr int kExpertCachePairs = 1024;    // the most (row, expert) pairs one plan takes
// The most slots of one cache: a plan holds their ages in shared memory, of which every GPU gives a block 96 KB.
constexpr int kExpertCacheSlots = 22528;
// The experts one plan's copies set aside on their way out (ExpertCacheTables::aside); past them, each goes to host
// memory in the copy that brings its successor.  Heuristic: a decode round copies one or two experts a layer
// (docs/design/weight-offload.md), and room for 8 is a few MiB.
constexpr int kExpertCacheAside = 8;

// expert_slot of an expert in host memory: its bytes are the pinned host copy's.
constexpr int32_t kExpertCacheHost = -1;

// A cache's counts since its tables were written, in distinct routed experts of a plan: found in a slot, copied into
// one, and left in host memory because the round needed more slots than there are.
struct ExpertCacheHead {
  int32_t slots = 0;
  uint32_t layers = 1;  // the layers that plan on it, once a round each
  uint32_t tick = 0;    // plans made, every layer's: the clock of slot_used
  uint64_t hits = 0, fills = 0, mapped = 0;
};

// An expert's bytes from its host copy at `src` to the slot at `dst`; `back`: where the slot's own bytes go first (the
// place at `src`), the expert that leaves it having no other copy (null: it has one).
struct ExpertCacheCopy {
  const uint8_t* src = nullptr;
  uint8_t* dst = nullptr;
  uint8_t* back = nullptr;
};

// What a plan changes of a layer whose expert comes or goes.
struct ExpertCacheLayerTables {
  int32_t* expert_slot = nullptr;       // [experts]: expert e's slot, or kExpertCacheHost
  const uint8_t** bases = nullptr;      // [experts]: the layer's base table, what its GEMMs read (ExpertGroupTable)
  const uint8_t** hosts = nullptr;      // [experts]: the experts' pinned host copies (null: on the device alone)
  uint8_t* resident = nullptr;          // [experts]: 1 where bases[e] is device memory
};

// The expert `e` of the cache's layer `layer`, as a slot names it.
struct ExpertCacheName {
  uint16_t layer = 0, expert = 0;
};

// A cache on the device, as one of its layers' plans take it.  The addresses do not change while the model is open, so
// a captured round graph holds them; the slot count and everything a plan changes lie behind them.
struct ExpertCacheTables {
  ExpertCacheHead* head = nullptr;
  ExpertCacheName* slot_expert = nullptr;           // [slots]: whose bytes slot s holds
  uint32_t* slot_used = nullptr;                    // [slots]: the tick of the last plan that routed to slot s
  uint8_t** slot_base = nullptr;                    // [slots]: slot s's device address
  const ExpertCacheLayerTables* layers = nullptr;   // the cache's layers
  int32_t* copies = nullptr;                        // this layer's last plan's copies, and the list of them [experts]
  ExpertCacheCopy* copy = nullptr;
  int layer = 0, experts = 0;                       // this layer among them, and its experts
  int most_slots = 0;                               // the arrays' length: the experts of every layer of the cache
  size_t bytes = 0;                                 // an expert's bytes, a multiple of 16
  uint8_t* aside = nullptr;                         // room for kExpertCacheAside experts, one for all layers' plans
};

// Once, before the first plan, and not inside a graph's capture: the plan's shared memory for kExpertCacheSlots ages.
void prepare_expert_cache();

// Gives every expert of `ids` [pairs] that lies in host memory a slot: the slots whose expert was routed to longest ago
// (slot_used, the lower slot on a tie), never one routed to within the last round (this plan's own, and those of fewer
// plans ago than the cache has layers: a round that routes to more experts than there are slots would otherwise have
// each layer throw out what the next ones are about to read, and find none).  Rewrites the slot tables and both layers'
// (bases, resident, hosts, expert_slot), and lists the copies expert_cache_fill makes.  An expert past the slots stays
// in host memory, where its base goes on pointing: the GEMMs read the same bytes either way.
void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st);

// The last plan's copies, read (and, with a copy's `back`, written) by the shaders in mapped host memory, in one launch
// of `blocks` blocks (0: kExpertCacheFillBlocks); none: every block leaves at once.  Bytes [lo, hi) of every expert
// copied (hi 0: up to its last), both multiples of 16.
constexpr int kExpertCacheFillBlocks = 128;
// Copies made beside other work on the device (expert_cache_beside), in fewer blocks than a fill alone:
// docs/design/weight-offload.md's "Why these defaults" has what 16 rests on.
constexpr int kExpertCacheBesideBlocks = 16;
// `aside`: a slot's own bytes go to t.aside, for the first kExpertCacheAside copies, and from there to their place in
// one launch of expert_cache_home, after every byte's fill and before the next fill that sets experts aside.
void expert_cache_fill(const ExpertCacheTables& t, cudaStream_t st, int blocks = 0, size_t lo = 0, size_t hi = 0,
                       bool aside = false);
void expert_cache_home(const ExpertCacheTables& t, cudaStream_t st, int blocks = 0);

// A round's copies beside its GEMMs: the plan on `st` (its end recorded on `fork`), then the copies on `side`, beside
// what `st` runs next, in two parts.  The first `first` bytes of every expert (a multiple of 16: its planes ahead of
// the down planes), then `first_join`, which the block's gate|up GEMM waits for; the rest, beside that GEMM and its
// activation, then `join`, which the down GEMM waits for.  With `aside`, the experts that leave go to host memory after
// that, so that none of these GEMMs waits for them (the two directions together are no faster than one alone): whatever
// next reads experts there follows `side`, as the next copies on it do.  A graph captured over such rounds gains at
// most kExpertCacheForks branches a block: the plan's to the copies, the first part's to the gate|up GEMM, and the
// copies' to what `side` runs next (the experts that leave, or the next block's copies).
constexpr size_t kExpertCacheForks = 3;
void expert_cache_beside(const ExpertCacheTables& t, const int* ids, int pairs, size_t first, cudaStream_t st,
                         cudaStream_t side, cudaEvent_t fork, cudaEvent_t first_join, cudaEvent_t join, bool aside);

}  // namespace flyx::cuda
