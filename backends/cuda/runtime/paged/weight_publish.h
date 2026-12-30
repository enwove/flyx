// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One publish of a plan to the model's weights (bind_paged_weights), as its stages share it.
#pragma once

#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

struct WeightPublish {
  WeightPublish(flyx_bmodel* model, PagedWeightsState& state, const flyx_cold_split* splits, uint32_t n)
      : m(model), rt(*model->paged), tbl(rt.objects()), lanes(rt.lanes()), st(state), cold_splits(splits),
        n_cold_splits(n), has_steps(!rt.lists().steps.empty()) {}

  flyx_bmodel* const m;
  PagedRuntime& rt;
  ObjectTable& tbl;
  TransferLanes& lanes;  // every copy goes on its critical lane (h2d): the weights have no copy stream
  PagedWeightsState& st;
  const flyx_cold_split* const cold_splits;  // by physical layer
  const uint32_t n_cold_splits;
  const bool has_steps;

  std::vector<uint8_t> pulled;  // by table id: a step of the plan pulls the object
  std::vector<uint8_t*> demand;  // by table id: a cache slot the planner lets the router fill (expert_fill)
  bool any_copy = false;        // a copy was queued on the critical lane
  bool pointers_changed = false;  // what a captured graph may hold: an address, or a mode the blocks run in
  bool hosts_changed = false;     // the host copies the CPU's workers read
  bool splits_changed = false;    // a layer's share between GPU and CPU, which a graph captures by value

  bool decode() const { return rt.plan_phase() == 1u; }
  bool resident(int tid) const { return is_object_resident(rt, tid); }
  // Streamed: not kept on the device, and pulled there by a step.
  bool streamed(int tid) const {
    return !resident(tid) && tid >= 0 && size_t(tid) < pulled.size() && pulled[size_t(tid)] != 0;
  }
  // Sets a block's field the graphs depend on.
  template <class T, class V>
  void set(T& field, V value) {
    if (field == value) return;
    field = value;
    pointers_changed = true;
  }
};

// Puts the weights a plan keeps on the device there, and remembers which it did.
class ResidentWeights {
 public:
  explicit ResidentWeights(WeightPublish& pub) : pub_(pub) {}
  // A bind that throws leaves the weights whose copies were not queued out of what the device holds: the next publish
  // copies them.
  ~ResidentWeights();
  ResidentWeights(const ResidentWeights&) = delete;
  ResidentWeights& operator=(const ResidentWeights&) = delete;

  // Whether the plan keeps `tid` on the device; its bytes are there, or queued to go, on return.
  bool populate(int tid, const uint8_t* host_ptr, bool host_gpu_accessible);
  // Copies from pageable memory, once every copy from pinned memory is queued: the copy engine works from the start
  // rather than behind the host's copies.
  void copy_pageable();
  // Gives back the host copies of the weights that live in one place, now that the device has them.
  void release_hosts();

  size_t copied_bytes() const { return copied_bytes_; }
  size_t pageable_bytes() const { return pageable_bytes_; }

 private:
  struct Pageable {
    int tid = -1;
    const uint8_t* host_ptr = nullptr;
    size_t bytes = 0;
  };
  bool holds(int tid, const ObjectRecord& rec);

  WeightPublish& pub_;
  std::vector<Pageable> pageable_;  // counted as on the device from populate() on
  size_t queued_ = 0;               // the first of them, whose copies are queued
  std::vector<int> release_;
  size_t copied_bytes_ = 0, pageable_bytes_ = 0;
};

// weight_retier.cpp
// Refuses, before anything moves, a plan that would lose a weight's only copy or that disagrees with where one lies.
void check_weight_homes(WeightPublish& pub);
// Moves host copies between pinned and pageable memory as the plan reads them.
void retier_weights(WeightPublish& pub);

// publish_dense.cpp
// The dense MLPs the bound decode plan computes on the CPU.
struct CpuMlps {
  int objects = 0;                                       // weight objects with one
  std::vector<std::pair<int, const MlpBlock*>> layers;  // laid out for the CPU once every copy is queued
};
// Binds the dense, embedding, head and drafter objects where the plan reads them.  Streamed ones stay on their fixed
// addresses here: rebind_step_weight_pointers() moves them to the arena at each prefill step.
CpuMlps bind_dense_weights(WeightPublish& pub, ResidentWeights& residents);
void lay_out_cpu_mlps(WeightPublish& pub, const CpuMlps& mlps);

// publish_experts.cpp
// What the bound plan's expert layers read from host memory.
struct ColdExperts {
  bool any_cpu = false;           // a layer's cold experts are the CPU's
  bool cache_split = false;       // a layer can hand cache misses to the CPU
  bool any_pageable = false;      // a group lies in pageable memory
  bool pass_unread = false;       // a pageable group, or the expert cache, where a layer's passes read no tables
  int pageable = 0, pinned = 0;   // experts, by tier
  int stage_rows = 1;             // the rows of the widest round, for which stage_bytes holds
  size_t stage_bytes = 0;         // the device stage the pageable ones are copied to (pageable_stage.h)
};
ColdExperts bind_expert_weights(WeightPublish& pub, ResidentWeights& residents);

// decode_signature.cpp
// Tells the sessions to capture their decode graphs again where what the last ones hold has changed.
void publish_decode_signature(WeightPublish& pub);

// weight_bind.cpp
flyx_cold_split split_for(const flyx_cold_split* cold_splits, uint32_t n_cold_splits, int physical_layer);

}  // namespace flyx::cuda::paged
