// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A publish's routed experts: where each layer's groups are read, the tables its kernels look them up in, and who
// computes the ones off the device.
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/paged/weight_publish.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// One expert layer's publish.
class LayerBinding {
 public:
  LayerBinding(WeightPublish& pub, ResidentWeights& residents, ColdExperts& cold, size_t index)
      : pub_(pub), residents_(residents), cold_(cold), index_(index), el_(pub.st.expert_layers[index]),
        bases_(el_.groups.size(), nullptr), hosts_(el_.groups.size(), nullptr), on_device_(size_t(el_.n_experts), 0),
        cpu_ok_(size_t(el_.n_experts), 0), groups_(el_.groups.size()) {}

  void bind(bool seed_cache) {
    for (size_t gi = 0; gi < el_.groups.size(); ++gi) bind_group(gi);
    if (seed_cache) take_cached_slots();
    el_.resident_experts = resident_experts_;
    el_.baseline_bases = bases_;
    size_stage();
    all_resident_ = resident_experts_ >= el_.n_experts;
    for (int blk : el_.moe_blocks) bind_block(std::get<MoeBlock>(pub_.m->blocks[size_t(blk)]));
    upload_tables();
  }

 private:
  void bind_group(size_t gi) {
    ExpertGroupEntry& ge = el_.groups[gi];
    const ObjectRecord& rec = pub_.tbl.get(ge.tid);
    if (!pub_.st.from_test) refresh_expert_group_host(ge, rec, false);
    const bool resident = residents_.populate(ge.tid, ge.host_ptr, ge.gpu_accessible);
    const bool streamed = pub_.streamed(ge.tid);
    const bool host_read = !resident && !streamed && (pub_.st.from_test || pub_.rt.is_host_read_object(ge.tid));
    uint8_t* const base = resident   ? pub_.tbl.current_device_base_ptr(ge.tid)
                          : streamed ? rec.fixed_device_ptr()
                                     : cold_base(ge, rec, host_read);
    bases_[gi] = base;
    hosts_[gi] = ge.gpu_accessible ? ge.host_ptr : nullptr;

    PagedExpertGroup& pg = groups_[gi];
    pg.first_expert = ge.first_expert;
    pg.count = ge.count;
    pg.resident = resident;
    pg.host_read = host_read;
    bind_paged_group_mats(pg, ge.layout, base, ge.count);

    if (resident) {
      resident_experts_ += ge.count;
      mark(on_device_, ge);
    } else if (streamed) {
      // The steps pull a streamed group into the arena before its layer runs, so its experts are on the device
      // whenever a pass's GEMMs read them through the table: a pass gathers the layer's other cold experts and never
      // these (a prompt layout streaming pageable experts beside pinned ones read in place).
      streamed_experts_ += ge.count;
      mark(on_device_, ge);
    } else {
      take_cold_group(ge, rec, host_read);
    }
  }

  // Where a group off the device is read: its pinned host copy, or a pageable one through the stage.
  uint8_t* cold_base(const ExpertGroupEntry& ge, const ObjectRecord& rec, bool host_read) {
    if (ge.gpu_accessible) {
      if (host_read) cold_.pinned += ge.count;
      return rec.host_ptr();
    }
    if (host_read && pub_.has_steps) {
      if (rec.host_tier != HostTier::pageable || !rec.has_host_backing())
        throw std::logic_error("paged bind_weights: host_read expert_group " + rec.name +
                               " is not in GPU-accessible pinned memory");
      any_pageable_ = cold_.any_pageable = true;
      cold_.pageable += ge.count;
      if (ge.slab_bytes > 0) pageable_slabs_.push_back(ge.slab_bytes);
    }
    return rec.fixed_device_ptr();  // a pageable group's is patched by stage_pageable_decode_experts before the kernels
  }

  void take_cold_group(const ExpertGroupEntry& ge, const ObjectRecord& rec, bool host_read) {
    const bool cpu = rec.compute_target == FLYX_RES_COMPUTE_CPU;
    if (ge.host_ptr && ge.gpu_accessible && cpu) {
      any_cpu_ = true;
      mark(cpu_ok_, ge);
    }
    if (!host_read || cpu) cold_pass_readable_ = false;
    if (!host_read || cpu || !ge.gpu_accessible) cold_in_place_ = false;
  }

  void mark(std::vector<uint8_t>& mask, const ExpertGroupEntry& ge) const {
    const int end = std::min(ge.first_expert + ge.count, el_.n_experts);
    for (int e = ge.first_expert; e < end; ++e) mask[size_t(e)] = 1;
  }

  // The layer's part of the decode expert cache.  A slot's expert may be another one by the next round: only the
  // layer's tables say where an expert is, and a launch on a group's own address (moe_layer's banks) reads the host
  // copy, which stays.
  void take_cached_slots() {
    cached_ = seed_expert_cache_layer(pub_.m, pub_.st, index_, bases_, hosts_, on_device_, cold_in_place_);
    for (size_t gi = 0; cached_ && gi < groups_.size(); ++gi) {
      if (!expert_cache_slot_holds(pub_.st, index_, int(gi))) continue;
      const ExpertGroupEntry& ge = el_.groups[gi];
      PagedExpertGroup& pg = groups_[gi];
      pg.resident = false;
      pg.host_read = true;
      bind_paged_group_mats(pg, ge.layout, ge.host_ptr, ge.count);
    }
  }

  // The stage holds the largest layer's pageable groups that the widest round may route to.
  void size_stage() {
    if (pageable_slabs_.empty()) return;
    int top_k = 0;
    for (int blk : el_.moe_blocks) top_k = std::max(top_k, std::get<MoeBlock>(pub_.m->blocks[size_t(blk)]).top_k);
    namespace ps = ::flyx::interfaces::pageable_stage;
    const int64_t pairs = top_k > 0 ? ps::round_pairs(cold_.stage_rows, top_k) : -1;
    cold_.stage_bytes = std::max<size_t>(cold_.stage_bytes, size_t(ps::bound(std::move(pageable_slabs_), pairs)));
  }

  void bind_block(MoeBlock& moe) {
    moe.paged_groups = groups_;
    moe.paged_cache = cached_ ? &pub_.st.expert_cache.layers[index_].tables : nullptr;
    // Keep full-layer metadata on moe.gate_up / moe.down (and a separately stored up) valid for shape/dtype
    // predicates.
    bind_paged_layer_mats(moe, el_.n_experts);
    const bool on_cpu = any_cpu_ && !all_resident_;
    // A plan handing this layer's cold experts to the CPU passed prepare_cpu_cold_experts, so the layer is ready;
    // never fall back to mapped reads behind the plan's back.
    if (on_cpu && !moe.paged_hybrid_ready)
      throw std::logic_error("paged bind_weights: layer " + std::to_string(el_.physical_layer) +
                             " has CPU cold experts but no CPU workers for them");
    if (on_cpu) cold_.any_cpu = true;
    if (pub_.decode()) take_split(moe, on_cpu);

    // A pass stages a pageable group into the layer's tables alone.
    const bool pageable_read = !any_pageable_ || paged_pass_reads_tables(pub_.m, moe);
    if (!all_resident_ && !pageable_read) cold_.pass_unread = true;
    pub_.set(moe.paged_all_resident, all_resident_);
    pub_.set(moe.paged_cold_experts,
             all_resident_ ? 0 : std::max(0, el_.n_experts - resident_experts_ - streamed_experts_));
    pub_.set(moe.paged_cold_pass_readable, !all_resident_ && cold_pass_readable_ && pageable_read);
    pub_.set(moe.paged_any_cpu_compute, on_cpu);
    pub_.set(moe.paged_any_pageable_cold, any_pageable_);
    if (ColdWorkExecutor* const dispatch = pub_.m->cpu_dispatch()) take_policy(*dispatch, moe, on_cpu);
  }

  // The graph captures these coefficients by value.  Keep them across prefill; a changed decode policy must invalidate
  // the graph even when every weight address stays put.
  void take_split(MoeBlock& moe, bool on_cpu) {
    const flyx_cold_split next =
        on_cpu ? split_for(pub_.cold_splits, pub_.n_cold_splits, el_.physical_layer) : flyx_cold_split{};
    if (std::memcmp(&moe.paged_split, &next, sizeof(next)) == 0) return;
    moe.paged_split = next;
    pub_.splits_changed = true;
  }

  void take_policy(ColdWorkExecutor& dispatch, const MoeBlock& moe, bool on_cpu) {
    ColdLayerMechanics mechanics = dispatch.layer_mechanics(&moe);
    mechanics.has_mapped_pages = true;
    mechanics.has_hybrid_pool = moe.paged_hybrid_ready && pub_.m->cpu_workers() != nullptr;
    dispatch.bind_layer_mechanics(&moe, mechanics);
    const ColdLayerSplit want = on_cpu ? ColdLayerSplit{ColdExpertPath::gpu_and_cpu, uint8_t(255)}
                                       : ColdLayerSplit{ColdExpertPath::gpu_reads_ram, uint8_t(0)};
    const ColdLayerSplit now = dispatch.layer_policy(&moe);
    if (now.path == want.path && now.cpu_share_of_255 == want.cpu_share_of_255) return;
    dispatch.set_layer_policy(&moe, want);
    pub_.pointers_changed = true;
  }

  template <class T>
  bool upload(T* table, std::vector<T>& last, std::vector<T>& next) {
    if (!upload_table_if_changed(pub_.lanes, table, last, std::move(next))) return false;
    pub_.any_copy = pub_.pointers_changed = true;
    return true;
  }

  void upload_tables() {
    upload(el_.dev_bases, el_.last_bases, bases_);
    if (upload(el_.dev_hosts, el_.last_hosts, hosts_)) pub_.hosts_changed = true;
    upload(el_.dev_resident, el_.last_resident, on_device_);
    upload(el_.dev_cpu_ok, el_.last_cpu_ok, cpu_ok_);
  }

  WeightPublish& pub_;
  ResidentWeights& residents_;
  ColdExperts& cold_;
  const size_t index_;  // in expert_layers
  ExpertLayer& el_;
  std::vector<const uint8_t*> bases_, hosts_;  // by group
  std::vector<uint8_t> on_device_, cpu_ok_;    // by expert
  std::vector<PagedExpertGroup> groups_;
  std::vector<uint64_t> pageable_slabs_;
  int resident_experts_ = 0;
  int streamed_experts_ = 0;  // in groups the steps pull into the arena (on the device while the layer runs)
  bool any_cpu_ = false, any_pageable_ = false, cached_ = false, all_resident_ = false;
  bool cold_in_place_ = true;       // every expert off the device is one the GPU reads from its pinned pages
  bool cold_pass_readable_ = true;  // or from the stage a pass copies its routed pageable groups into
};

}  // namespace

ColdExperts bind_expert_weights(WeightPublish& pub, ResidentWeights& residents) {
  ColdExperts cold;
  // The widest round a lowered plan runs, as the planner priced it (core/plan/pageable_stage.h).  set_resource_plan
  // holds prefill_mu, which guards round_plan_rows.
  const std::multiset<int>& rounds = pub.m->round_plan_rows;
  cold.stage_rows = std::max({pub.rt.plan_rows(), rounds.empty() ? 0 : *rounds.rbegin(), 1});
  const bool seed_cache = pub.decode() && !pub.st.from_test && pub.st.expert_cache.device;
  for (size_t li = 0; li < pub.st.expert_layers.size(); ++li)
    LayerBinding(pub, residents, cold, li).bind(seed_cache);
  return cold;
}

}  // namespace flyx::cuda::paged
