// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a plan's weights lie in host memory: the checks before a publish moves anything, and the moves between pinned
// and pageable memory it asks for.
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/paged/host_tier_spill.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/paged/weight_home.h"
#include "backends/cuda/runtime/paged/weight_publish.h"

#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

const char* tier_name(bool pageable) { return pageable ? "pageable" : "pinned"; }

void check_tier(const WeightPublish& pub, const ObjectRecord& rec, int tid, bool slab_pageable, const char* what) {
  if (pub.st.from_test) return;
  if (rec.is_host_pageable() != slab_pageable) {
    throw std::logic_error(std::string("paged bind_weights: ObjectRecord tier diverges from slab for ") + what + " " +
                           rec.name + " (record=" + tier_name(rec.is_host_pageable()) +
                           ", host_slab=" + tier_name(slab_pageable) + ")");
  }
  if (pub.streamed(tid) && rec.planned_host_tier == HostTier::pageable && !slab_pageable) {
    throw std::logic_error(std::string("paged bind_weights: tier mismatch for streamed ") + what + " " + rec.name +
                           " (plan=pageable, host_slab=pinned)");
  }
}

// A weight with no host copy (single-copy, its host backing released on a decode publish) keeps its bytes where the
// plan keeps it resident or, under a prefill, in the shared pool's high zone, whether the plan's steps pull it from
// there or never read it (a decode-only part such as DFlash2's selector codebooks): weight_home.h.  Anywhere else the
// plan would lose them.
void check_kept_without_host(const WeightPublish& pub, const ObjectRecord& rec, int tid, const char* what) {
  const bool resident = pub.resident(tid);
  if (weight_home(resident, /*host_backed=*/false, !resident && pub.rt.is_high_zone_vram_valid(tid, rec.logical_bytes),
                  pub.has_steps) != WeightHome::none)
    return;
  throw std::logic_error(std::string("paged bind_weights: ") + what + " " + rec.name +
                         " has no host copy, is not resident under this plan and is not in the pool's high zone:"
                         " the plan would lose its only copy");
}

// Whether the plan's kernels read the object in host memory.
bool host_read(const WeightPublish& pub, int tid) {
  return !pub.resident(tid) && !pub.streamed(tid) && pub.rt.is_host_read_object(tid);
}

void require_host_copy(const ObjectRecord& rec, const char* what) {
  if (!rec.has_host_backing())
    throw std::logic_error(std::string("paged bind_weights: ") + what + " " + rec.name +
                           " has no host copy and cannot re-tier to pinned host");
}

void move_host(WeightPublish& pub, int tid, HostTier to) {
  pub.rt.wait_evict_for_object(tid, nullptr, /*host_cpu_read=*/true);
  pub.tbl.retier_host_backing(tid, to);
}

void count_move(WeightPublish& pub, size_t bytes) {
  pub.st.last_retier_bytes += bytes;
  ++pub.st.last_retier_moves;
}

void upload_hosts(WeightPublish& pub, ExpertLayer& el) {
  if (upload_layer_dev_hosts(pub.lanes, el)) pub.any_copy = pub.pointers_changed = true;
}

// Pinned groups the plan places in pageable memory without keeping or streaming them (768K-1M decode).  First: their
// pages then serve the promotions below.
void demote_experts(WeightPublish& pub) {
  for (ExpertLayer& el : pub.st.expert_layers) {
    bool demoted = false;
    for (ExpertGroupEntry& ge : el.groups) {
      const ObjectRecord& rec = pub.tbl.get(ge.tid);
      if (pub.resident(ge.tid) || pub.streamed(ge.tid) || rec.planned_host_tier != HostTier::pageable ||
          rec.host_tier != HostTier::pinned)
        continue;
      move_host(pub, ge.tid, HostTier::pageable);
      refresh_expert_group_host(ge, pub.tbl.get(ge.tid), false);
      count_move(pub, ge.slab_bytes);
      demoted = true;
    }
    if (demoted) upload_hosts(pub, el);
  }
}

// Dense objects the kernels read in place must be pinned: a refusal is the publish's.
void promote_dense(WeightPublish& pub) {
  PagedRuntime& rt = pub.rt;
  for (DenseObject& obj : pub.st.dense_objs) {
    const ObjectRecord& rec = pub.tbl.get(obj.tid);
    if (!host_read(pub, obj.tid) || rec.is_host_gpu_accessible()) continue;
    require_host_copy(rec, "object");
    const size_t bytes = rec.logical_bytes;
    const size_t need = vmm::round_up(bytes, pub.st.host_granule);
    auto promote = [&] {
      check_pinned_room(pub.m, rt, need);
      move_host(pub, obj.tid, HostTier::pinned);
    };
    retry_after_reclaim(promote, [&] {
      rt.reclaim_emergency_pinned_memory(need + (size_t(128) << 20), /*release_stage_ring=*/rt.plan_phase() != 0u);
      // Refresh cached host_ptr / gpu_accessible for any expert_group demoted above so later populate / dev_hosts
      // updates never dereference unmapped pinned slabs.
      for (ExpertLayer& el : pub.st.expert_layers) {
        for (ExpertGroupEntry& ge : el.groups) refresh_expert_group_host(ge, pub.tbl.get(ge.tid), pub.st.from_test);
      }
      return true;
    });
    count_move(pub, bytes);
  }
}

// Brings a layer's groups that the GPU is to read in place back to pinned memory, as many as fit: the others run
// bit-exact through stage_pageable_decode_experts, and fill_live_host_tier reports where they are to PlanAllocator.
class LayerPromotion {
 public:
  LayerPromotion(WeightPublish& pub, ExpertLayer& el) : pub_(pub), el_(el) {}

  void run() {
    const std::vector<int> groups = wanted();
    bool promoted = false;
    for (int gi : groups) {
      ExpertGroupEntry& ge = el_.groups[size_t(gi)];
      if (!has_room(ge) || !promote(ge)) break;  // the layer's later groups stay too
      refresh_expert_group_host(ge, pub_.tbl.get(ge.tid), false);
      count_move(pub_, ge.slab_bytes);
      promoted = true;
    }
    if (promoted) upload_hosts(pub_, el_);
  }

 private:
  // Not the groups the plan itself placed in pageable memory (768K-1M decode).
  std::vector<int> wanted() const {
    std::vector<int> out;
    for (int gi = 0; gi < int(el_.groups.size()); ++gi) {
      const int tid = el_.groups[size_t(gi)].tid;
      const ObjectRecord& rec = pub_.tbl.get(tid);
      if (!host_read(pub_, tid) || rec.is_host_gpu_accessible() || rec.planned_host_tier == HostTier::pageable)
        continue;
      require_host_copy(rec, "expert_group");
      out.push_back(gi);
    }
    return out;
  }

  // The new pinned memory the group takes past the free part of the spans already pinned.
  size_t needed(const ExpertGroupEntry& ge) const {
    const size_t free = pub_.tbl.pinned_span_free_bytes();
    return vmm::round_up(ge.slab_bytes > free ? ge.slab_bytes - free : 0, pub_.st.host_granule);
  }

  bool under_ceiling(size_t need) const {
    if (need == 0) return true;
    const size_t ceiling = pub_.rt.observed_pinned_ceiling();
    if (ceiling == std::numeric_limits<size_t>::max()) return true;
    const size_t pinned =
        pub_.rt.host_pool().created_bytes() + pub_.rt.transfer_engine().total_accounted_pinned_bytes();
    return pinned < ceiling && need <= ceiling - pinned;
  }

  bool has_room(const ExpertGroupEntry& ge) {
    if (under_ceiling(needed(ge))) return true;
    if (!reclaimed_) {
      reclaimed_ = true;
      pub_.rt.reclaim_transient_pinned_memory();
    }
    return under_ceiling(needed(ge));
  }

  // A refusal: one reclaim of transient pinned memory a layer, and a retry where the ceiling then has room.
  bool promote(const ExpertGroupEntry& ge) {
    auto attempt = [&] {
      const size_t need = needed(ge);
      if (need > 0) check_pinned_room(pub_.m, pub_.rt, need);
      move_host(pub_, ge.tid, HostTier::pinned);
    };
    try {
      const bool promoted = pinned_after_reclaim(attempt, [&] {
        (void)cudaGetLastError();
        pub_.rt.note_pinned_oom();
        if (std::exchange(reclaimed_, true)) return false;
        pub_.rt.reclaim_transient_pinned_memory();
        return under_ceiling(needed(ge));
      });
      if (!promoted) pub_.rt.note_pinned_oom();  // the retry refused too
      return promoted;
    } catch (const OutOfHostMemory&) {
      return false;  // refused, with this layer's reclaim spent or no room under the ceiling after it
    }
  }

  WeightPublish& pub_;
  ExpertLayer& el_;
  bool reclaimed_ = false;
};

}  // namespace

void check_weight_homes(WeightPublish& pub) {
  for (const DenseObject& obj : pub.st.dense_objs) {
    const ObjectRecord& rec = pub.tbl.get(obj.tid);
    if (!dense_host_ptr(rec, pub.st.from_test)) check_kept_without_host(pub, rec, obj.tid, "object");
    else check_tier(pub, rec, obj.tid, !dense_gpu_accessible(obj, rec, pub.st.from_test), "object");
  }
  for (ExpertLayer& el : pub.st.expert_layers) {
    for (ExpertGroupEntry& ge : el.groups) {
      const ObjectRecord& rec = pub.tbl.get(ge.tid);
      if (!pub.st.from_test) refresh_expert_group_host(ge, rec, false);
      if (!ge.host_ptr) check_kept_without_host(pub, rec, ge.tid, "expert_group");
      else check_tier(pub, rec, ge.tid, !ge.gpu_accessible, "expert_group");
    }
  }
}

void retier_weights(WeightPublish& pub) {
  PagedWeightsState& st = pub.st;
  if (st.from_test || !pub.has_steps) return;
  const auto start = std::chrono::steady_clock::now();
  demote_experts(pub);
  promote_dense(pub);
  for (ExpertLayer& el : st.expert_layers) LayerPromotion(pub, el).run();
  if (st.last_retier_moves == 0) return;
  pub.m->pinned_weight_bytes.store(pub.tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  sync_hybrid_planes(st, pub.tbl);
  st.last_retier_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (pub.m->verbose) {
    std::fprintf(stderr, "flyx-cuda: paged weights re-tiered %zu object(s) (%.1f MiB) in %.2f ms\n",
                 st.last_retier_moves, double(st.last_retier_bytes) / double(1 << 20), st.last_retier_ms);
  }
}

}  // namespace flyx::cuda::paged
