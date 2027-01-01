// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (expert_cache.cu): a round's routed experts found in device slots, or brought to the device
// from pinned host memory beside the layer's expert GEMMs, which read every expert through the layer's base table and
// wait for those still on their way (kernels/expert_base.cuh).  The layers whose experts take the same bytes share one
// cache: a miss in one takes the slot of the expert any of them used longest ago, so that each layer holds as many as
// its routes keep warm.  An expert that leaves the device without a host copy takes the host place of the one that
// comes in: every expert has one home, and the host places hold the experts the slots do not.
//
// A visit of a layer launches four steps, and the end of a batch of visits a fifth:
//   plan     after the router: a missing expert gets a place in the cache's room, where its base points from now on,
//            and a slot to move to; no other table changes, so the expert that will leave is still read in its slot.
//   in       the missing experts' bytes, host place to room, beside the GEMMs. A vacant slot serves as its
//            own room until settle: it holds no expert another layer might still read.
//   (the layer's expert GEMMs)
//   out      the leaving experts' bytes, slot to the host place of the one that takes it: after `in` and the GEMMs,
//            which read a stalled expert in that place.
//   settle   the room's experts to their slots, and both layers' tables of every move: after the batch's last `out`.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/kernels/launchers/expert_arrivals.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

constexpr int kExpertCacheExperts = 1024;  // the most experts a cached layer has
constexpr int kExpertCachePairs = 1024;    // the most (row, expert) pairs one plan takes
// The most slots of one cache: a plan holds their ages in shared memory, of which every GPU gives a block 96 KB.
constexpr int kExpertCacheSlots = 22528;

// expert_slot of an expert that no slot holds: in host memory, or in the cache's room until its batch settles.
constexpr int32_t kExpertCacheHost = -1, kExpertCacheRoom = -2;
constexpr int32_t kExpertCacheDeferred = -3;  // still on the host after skipping the last fill, minus one per repeat

// A cache's counts since its tables were written, in distinct routed experts of a plan: found on the device, brought
// there, and left in host memory for the CPU or because the cache had no free place for them.
struct ExpertCacheHead {
  int32_t slots = 0;
  uint32_t layers = 1;  // the layers that plan on it, once a round each
  uint32_t tick = 0;    // plans made, every layer's: the clock of slot_used
  int32_t moves = 0;    // pending moves, each holding a distinct slot
  int32_t vacant = 0;   // vacant at the start of the batch: that many moves go directly to their slots
  uint64_t hits = 0, fills = 0, mapped = 0;
};

// The expert `e` of the cache's layer `layer`, or a slot that has yet to receive its first expert.
struct ExpertCacheName {
  uint16_t layer = 0, expert = 0;
  __host__ __device__ constexpr bool vacant() const { return layer == UINT16_MAX; }
};

// An expert on its way to the device. Only moves past the vacant prefix use the room.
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
  int32_t* expert_slot = nullptr;       // [experts]: expert e's slot or one of the negative states above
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
  uint32_t* slot_used = nullptr;                    // [slots, padded to four]: last use tick, zero while vacant
  uint8_t* slot_reused = nullptr;                   // [slots]: the current resident has served a hit
  uint8_t** slot_base = nullptr;                    // [slots]: slot s's device address
  const ExpertCacheLayerTables* layers = nullptr;   // the cache's layers
  ExpertCacheMove* moves = nullptr;                 // min(slots, vacant + room_experts) entries or more
  uint8_t* room = nullptr;                          // room_experts x bytes
  volatile uint32_t* cpu_busy = nullptr;            // this layer's mapped flag while the CPU reads its host places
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

// Gives every expert of `ids` [pairs] that lies in host memory a place in the room and a slot: vacant slots first, then
// the oldest (age halved, rounded up, after a hit, lower slot on a tie), never one that a move has, nor one routed to
// within the last round (this plan's own, and those of fewer plans ago than the cache has layers: a round that routes
// to more experts than there are slots would otherwise have each layer throw out what the next ones are about to read,
// and find none).  An expert past the slots or the room stays in host memory, where its base goes on pointing: the
// GEMMs read the same bytes either way.  A layer is planned again only once what its last plan moves has settled.
void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, const Launch& L);

// A split plan leaves some misses in host memory for hybrid_publish, fewest rows first. Automatic splits
// prefer less frequently routed experts on ties. Equal counts and fixed splits use first occurrence.
// Its handed mask [experts] is the publish's cpu_ok. An outstanding request on this mailbox gets no more jobs.
// While any sequence's CPU work still reads this layer, even an unsplit plan leaves its host places untouched.
struct ExpertCacheSplit {
  const HybridMailbox* box = nullptr;
  HybridVisit* visit = nullptr;
  uint8_t* handed = nullptr;
  int share_milli = 0;
  flyx_cold_split policy{};  // nonzero gpu_read_ns replaces the fixed share with a price per routed histogram
  int rows = 0;
  const uint32_t* decode_counts = nullptr;  // [experts], where the router counts decode rows
};
void expert_cache_plan_split(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids, int pairs,
                             const Launch& L);

// The last plan's two copies, by the shaders through mapped host memory, each in one launch.  In: every expert's bytes
// ahead of its down planes first, then those, each part's bit of ExpertArrivals::due cleared as its last chunk lands.
// Few blocks, which is as fast and leaves the device to the GEMMs beside them (docs/design/weight-offload.md's "Why
// these defaults").
void expert_cache_in(const ExpertCacheTables& t, cudaStream_t st, int blocks = 16);
void expert_cache_out(const ExpertCacheTables& t, cudaStream_t st, int blocks = 4);
// The branches a block adds at most to a graph captured over rounds whose copies run on streams of their own: the
// plan's to `in`, and those of `in` and the down GEMM to `out`.
constexpr size_t kExpertCacheForks = 3;

// Every move of the cache `t` is one layer's tables of; none: two launches that leave at once.  A move whose `out` was
// never launched, the round having failed on its way, is undone: its expert is still whole at its host place.
void expert_cache_settle(const ExpertCacheTables& t, cudaStream_t st);

}  // namespace flyx::cuda
