// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache's host side (docs/design/weight-offload.md, "Decode expert cache").  Its slots are the
// decode plan's resident experts, one cache over every layer whose experts take the same bytes: while decode rounds
// run, a routed expert in host memory changes places with the one the cache's layers used longest ago
// (kernels/launchers/expert_cache.cuh), in the pool bytes the plan already gave those layers.  Between two plans the
// runtime's object table is brought to what the slots and the host places hold (sync_expert_cache), and the core is
// told which experts changed places (flyx_backend_api::expert_cache_moves).
#pragma once

#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "flyx/backend_abi.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

struct flyx_bmodel;

namespace flyx::cuda::paged {

struct PagedWeightsState;

struct ExpertCacheLayer {
  ExpertCacheTables tables;     // device addresses, the same while the model is open; head null: no cache for the layer
  uint8_t* handed = nullptr;    // device [experts], the mask ExpertCacheSplit publishes for this layer
  int cache = -1;               // its cache, in ExpertCacheState::caches
  size_t image_at = 0;          // its expert_slot and due, in ExpertCacheState::device and ::host
  bool live = false;            // the bound decode plan's rounds plan and copy (MoeBlock::paged_cache)
  std::vector<uint32_t> prompt_seen;  // the prompt route counts the last seeding read
};

// One cache: the slots its live layers' residents lie in.
struct ExpertCache {
  size_t bytes = 0;             // an expert's
  size_t image_at = 0;          // its head and slot tables, in ExpertCacheState::device and ::host
  std::vector<int> layers;      // in PagedWeightsState::expert_layers, by ExpertCacheTables::layer
  int most_slots = 0;           // their experts
  struct Slot {
    ExpertCacheName name;       // the expert the last sync left in it
    int tid = -1;               // the object (ObjectTable) at its pool bytes
    uint8_t* base = nullptr;
    uint32_t routed = 0;        // the prompt's routes since the last seeding
    uint32_t used = 0;          // how lately it was routed to, as of the last sync
    double prior = 0.0;
    bool vacant = false;        // the pool slot is reserved, but its expert is still read from the host
  };
  std::vector<Slot> slots, last_slots;  // the bound plan's, and those of the last one that had any
  ExpertCacheHead seen;         // the counts a sync already added to the totals
};

struct ExpertCacheState {
  uint8_t* device = nullptr;    // flyx_bmodel::alloc's: the caches' and layers' images
  uint8_t* host = nullptr;      // the images' page-locked mirror
  const uint8_t** places = nullptr;  // page-locked: the experts' host places a sync reads, kExpertCacheExperts a layer
  size_t image_bytes = 0;
  std::vector<ExpertCacheLayer> layers;  // by PagedWeightsState::expert_layers
  std::vector<ExpertCache> caches;
  int live_layers = 0;
  bool told = false;            // verbose: the first plan with a live layer
  size_t live_slots = 0, slot_bytes = 0, deferred_bytes = 0;

  // One stream after the other: rounds and passes of several sequences run on streams of their own (a batched round on
  // the batch's), and each may move the experts the next one reads (ExpertCacheTurn).
  std::mutex mu;
  cudaStream_t last = nullptr;  // the stream of the last turn (null: it is gone)
  cudaEvent_t turn = nullptr;   // recorded on its own stream at the end of every turn: the last one's end
  bool dirty = false;           // launched on since the last sync
  bool needs_sync = false;      // a failed handoff: refuse new turns until the model's streams have drained

  std::vector<flyx_expert_move> moves;  // places experts exchanged that the core has not taken yet
  uint64_t rounds = 0, hits = 0, fills = 0, mapped = 0;  // since the model opened, as of the last sync
  uint64_t route_reads = 0;     // binds that waited for the prompt's routes to order a layer's slots
  ~ExpertCacheState();
};

// The cache's tables, once the expert layers' own are allocated (materialize_from_disk): one device allocation of the
// model's, for the layers whose experts can be swapped one for one.  Nothing where option expert_cache is 0.
void alloc_expert_cache(flyx_bmodel* m, PagedWeightsState& st);

// Whether the decode plan being bound runs layer `li` with the cache, and its residents' slots where it does, which
// upload_expert_cache writes with the others'.  `bases`: the layer's experts' addresses under the plan; `cold`: every
// expert off the device is read in place from pinned memory by the GPU.
bool seed_expert_cache_layer(flyx_bmodel* m, PagedWeightsState& st, size_t li,
                             const std::vector<const uint8_t*>& bases, const std::vector<uint8_t>& resident,
                             bool cold, const std::vector<uint8_t*>& demand);
// Whether the bound plan runs layer `li` with the cache: its tables alone say where an expert is.
bool expert_cache_live(const PagedWeightsState& st, size_t li);
// The live layer's CPU mask, if its misses can split.
uint8_t* expert_cache_handed(const PagedWeightsState& st, size_t li);
// The live caches' tables, their slots in the order the experts were used, to the device on the critical lane (the
// caller synchronizes it).  True if any was written.
bool upload_expert_cache(flyx_bmodel* m, PagedWeightsState& st);
// No layer is live: where a plan's bind starts (a decode plan's then seeds its layers), and where it throws.
void retire_expert_cache(PagedWeightsState& st) noexcept;

// Brings the object table, the layers' group ids and the table mirrors to what the slots hold.  Every stream that ran
// rounds is drained, under residency_mu exclusive and prefill_mu.  No-op unless rounds ran since the last one.
void sync_expert_cache(flyx_bmodel* m);
bool expert_cache_dirty(const flyx_bmodel* m);

// flyx_backend_api::expert_cache_moves' and ::expert_cache_stats' second halves, after a sync.
int take_expert_moves(flyx_bmodel* m, flyx_expert_move* out, uint32_t capacity, uint32_t* n);
void read_expert_cache_stats(const flyx_bmodel* m, flyx_expert_cache_stats* out);
// flyx_backend_api::expert_cache_layers' second half: the layers that take the cache (their seeding's refusals but a
// plan's), in expert layer order.
void read_expert_cache_layers(const flyx_bmodel* m, flyx_expert_cache_layer* out, uint32_t capacity, uint32_t* n);

// Held around the launches of one round, batched round or pass that reads the expert tables while the cache is live:
// they follow the last other stream's turn on the GPU, whose end that turn recorded on its own stream; this one's end
// is recorded on `st`.  No turn touches another sequence's streams, which may be capturing.  The cache's mutex comes
// after prefill_mu in the lock order (flyx_bmodel::prefill_mu): a turn holds no more than the launches, its holders
// taking residency_mu shared, a batch's mutex, graph_mu and prefill_mu before it; sync_expert_cache takes it under
// residency_mu exclusive and prefill_mu.
class ExpertCacheTurn {
 public:
  ExpertCacheTurn(flyx_bmodel* m, cudaStream_t st);
  ~ExpertCacheTurn();
  // An eager round threw before joining its own copies and settling its moves.
  void recover(const SideStream& in, const SideStream& out);
  ExpertCacheTurn(const ExpertCacheTurn&) = delete;
  ExpertCacheTurn& operator=(const ExpertCacheTurn&) = delete;

 private:
  ExpertCacheState* c_ = nullptr;  // null: no layer was live, nothing to order
  cudaStream_t st_ = nullptr;
  std::unique_lock<std::mutex> lock_;
};

// The launches a round of `mtp_steps` draft steps makes of the MoE blocks whose decode rounds may run the cache: the
// blocks of every layer that takes it, whatever the bound plan leaves its cold experts to, or only those of the layers
// the bound plan gives one.  A block launches once a round, an MTP's (drafter_expert_layer's) once a draft step.  Each
// launch adds at most kExpertCacheKernels kernels (the plan, the copies in and out, the two that settle them, and the
// grouping that a routing ahead of its layer's mixer leaves to a launch of its own) and kExpertCacheForks branches.
// A split can also stage the CPU rows, publish and wait, separate the activation and pair grouping,
// and finish late experts on the GPU. A latent block can fork the handoff and GPU products onto the eviction
// stream after projecting the side rows, then rejoin the main stream before finishing late pairs.
constexpr size_t kExpertCacheKernels = 6, kExpertCacheSplitKernels = 9;
constexpr size_t kExpertCacheSplitForks = 2;
struct ExpertCacheBlocks {
  size_t blocks = 0, split = 0;  // split counts blocks that can hand misses to the CPU
};
ExpertCacheBlocks expert_cache_blocks(const flyx_bmodel* m, bool live_only, int mtp_steps);

// `st` is about to be destroyed: where the next round would have followed its rounds, it follows this point in them.
void leave_expert_cache(flyx_bmodel* m, cudaStream_t st) noexcept;

}  // namespace flyx::cuda::paged
