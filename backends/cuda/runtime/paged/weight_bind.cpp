// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/paged/host_tier_spill.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/paged/weight_home.h"
#include "backends/cuda/runtime/working_set.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

namespace {
// A layer's expert modes in the decode signature (last_decode_expert_gather), a bit each: a change takes new graphs.
enum ExpertGatherBit : uint8_t {
  kGatherR1 = 1u << 0,
  kGatherMulti = 1u << 1,
  kGatherAllResident = 1u << 2,
  kGatherCpuCompute = 1u << 3,
  kGatherPageableCold = 1u << 4,
  kGatherCache = 1u << 5,
};
}  // namespace

static flyx_cold_split split_for(const flyx_cold_split* cold_splits, uint32_t n_cold_splits, int physical_layer) {
  if (cold_splits && uint32_t(physical_layer) < n_cold_splits) return cold_splits[physical_layer];
  return {};
}

// Binds a plan whose publish left every weight in its decode slot (PagedRuntime::weights_stayed): each block reads it
// there already, so what is left is the state a plan with nothing cold, streamed or on the CPU sets.
static void bind_stayed_weights(flyx_bmodel* m, PagedWeightsState& st) {
  const PagedRuntime& rt = *m->paged;
  if (st.hybrid_planes_pending) sync_hybrid_planes(st, rt.objects());
  st.hybrid_planes_pending = false;
  if (rt.plan_phase() == 0u) {
    st.initial_high_zone_populated = true;
  } else {
    if (st.dense_cpu_mlp) st.dense_cpu_mlp->release_all();
    st.hist_cached_for_gather = false;
  }
  m->paged_any_cpu_dense_decode = false;
  m->paged_any_cpu_decode = false;
  if (st.from_test) return;
  m->pinned_weight_bytes.store(rt.objects().weight_pinned_host_bytes(), std::memory_order_relaxed);
  m->paged_any_pageable_decode = false;
  m->paged_pageable_pass_unread = false;
  plan_decode_dense_ring(m, st);
  st.pageable_stage_planned = 0;
  hold_pageable_stage(m, st, 0);
}

void bind_paged_weights(flyx_bmodel* m, const flyx_cold_split* cold_splits, uint32_t n_cold_splits) {
  if (!m || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();
  // Every copy below goes on the runtime's critical lane (TransferLanes::h2d): the weights have no copy stream.
  TransferLanes& lanes = rt.lanes();

  // Check whether this model's manifest declares any weight objects.
  bool any_weight_obj = false;
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (rec.active && is_weight_class(rec.kind)) {
      any_weight_obj = true;
      break;
    }
  }
  if (!any_weight_obj) return;

  // Phase 3 (early load VA reservation + VMM cost probe) populates ObjectTable fixed VAs only: defer
  // weight migration until phase 2 (final load publish after the startup probes) or an executable plan
  // (phase 0/1) so load calibration rounds still see WeightPages.
  if (rt.plan_phase() == 3u) return;

  if (!m->paged_weights) {
    m->paged_weights.reset(new PagedWeightsState());
  }
  PagedWeightsState& st = *m->paged_weights;
  if (!st.migrated) {
    if (m->skeleton) materialize_from_disk(m, st);
    else throw std::logic_error("paged weights require a skeleton for initial materialization");
  }
  // Finish any in-flight tail-of-pass decode preload jobs and commit their populated tids before checking
  // resident_populated / copying any remaining non-overlapped decode-resident weights.
  {
    std::vector<RestoreDone> completed;
    std::exception_ptr err = rt.transfers().background().drain(/*stop_low_zone=*/false, &completed);
    // The copies below (the critical lane) and the decode work after them follow every copy the lane issued: the
    // restores drain returned and any it stopped part-way (their slots may be reused).
    lanes.order_after_background(FenceStream::kH2DCritical);
    st.tail_schedule.clear();
    st.tail_cursor = 0;
    st.tail_pinned_tids.clear();
    if (err) std::rethrow_exception(err);
    for (const auto& done : completed) {
      if (done.pool_offset != ObjectRecord::kNoPoolOffset) {
        rt.mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
      }
      st.resident_populated[done.tid] = done.bytes;
    }
  }
  st.last_retier_moves = 0;
  st.last_retier_bytes = 0;
  st.last_retier_ms = 0.0;
  if (rt.weights_stayed()) {
    bind_stayed_weights(m, st);
    return;
  }

  // Collect all object ids that the current plan streams via pull_before_first or pull_for_next (O(1) lookup).
  std::vector<uint8_t> streamed_by_tid(tbl.size(), 0);
  auto is_streamed = [&](int tid) -> bool {
    return tid >= 0 && size_t(tid) < streamed_by_tid.size() && streamed_by_tid[size_t(tid)] != 0;
  };
  const auto& lists = rt.lists();
  for (const auto& p : lists.pull_before_first) {
    if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < streamed_by_tid.size())
      streamed_by_tid[size_t(p.object)] = 1;
  }
  for (const auto& step : lists.steps) {
    for (const auto& p : step.pull_for_next) {
      if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < streamed_by_tid.size())
        streamed_by_tid[size_t(p.object)] = 1;
    }
  }
  // Drop resident_populated entries for any object that is no longer resident, was overwritten in the shared pool,
  // or whose logical size changed (M4).
  for (auto it = st.resident_populated.begin(); it != st.resident_populated.end();) {
    const int tid = it->first;
    const size_t populated_bytes = it->second;
    const auto& rec = tbl.get(tid);
    const bool still_valid =
        is_object_resident(rt, tid) && populated_bytes == rec.logical_bytes &&
        (rec.is_pool_resident() ? rt.is_pool_contents_valid(tid, populated_bytes)
                                : (rec.mapped_bytes >= rec.logical_bytes));
    if (!still_valid)
      it = st.resident_populated.erase(it);
    else
      ++it;
  }

  // Verify tier invariants and execute any required B2 re-tier moves (e.g. a later decode layout makes a
  // pageable object host_read) BEFORE mutating VRAM resident objects or baseline pointers, so a pinned-budget
  // refusal leaves state untouched.
  auto check_tier_invariant = [&](const ObjectRecord& rec, bool resident, bool streamed, bool slab_pageable,
                                  const char* what) {
    if (st.from_test) return;
    if (rec.is_host_pageable() != slab_pageable) {
      throw std::logic_error(std::string("paged bind_weights: ObjectRecord tier diverges from slab for ") + what + " " +
                             rec.name + " (record=" + (rec.is_host_pageable() ? "pageable" : "pinned") +
                             ", host_slab=" + (slab_pageable ? "pageable" : "pinned") + ")");
    }
    if (streamed && !resident && rec.planned_host_tier == HostTier::pageable && !slab_pageable) {
      throw std::logic_error(std::string("paged bind_weights: tier mismatch for streamed ") + what + " " + rec.name +
                             " (plan=pageable, host_slab=pinned)");
    }
  };

  // A weight with no host copy (single-copy, its host backing released on a decode publish) keeps its bytes where the
  // plan keeps it resident or, under a prefill, in the shared pool's high zone, whether the plan's steps pull it from
  // there or never read it (a decode-only part such as DFlash2's selector codebooks): weight_home.h.  Anywhere else the
  // plan would lose them, so it is refused before anything moves.
  auto kept_without_host = [&](int tid, bool resident, const ObjectRecord& rec) -> bool {
    return weight_home(resident, /*host_backed=*/false,
                       !resident && rt.is_high_zone_vram_valid(tid, rec.logical_bytes),
                       !lists.steps.empty()) != WeightHome::none;
  };
  auto refuse_lost = [&](const char* what, const ObjectRecord& rec) {
    throw std::logic_error(std::string("paged bind_weights: ") + what + " " + rec.name +
                           " has no host copy, is not resident under this plan and is not in the pool's high zone:"
                           " the plan would lose its only copy");
  };
  auto dense_gpu_accessible = [&](const DenseObject& obj, const ObjectRecord& rec) -> bool {
    return st.from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  };

  for (const auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const bool resident = is_object_resident(rt, obj.tid);
    const bool streamed = !resident && is_streamed(obj.tid);
    const uint8_t* hptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
    if (!hptr) {
      if (!kept_without_host(obj.tid, resident, rec)) refuse_lost("object", rec);
      continue;
    }
    check_tier_invariant(rec, resident, streamed, !dense_gpu_accessible(obj, rec), "object");
  }
  for (auto& el : st.expert_layers) {
    for (auto& ge : el.groups) {
      const auto& rec = tbl.get(ge.tid);
      if (!st.from_test) {
        ge.host_ptr = rec.has_host_backing() ? rec.host_ptr() : nullptr;
        ge.gpu_accessible = rec.is_host_gpu_accessible();
      }
      const bool resident = is_object_resident(rt, ge.tid);
      const bool streamed = !resident && is_streamed(ge.tid);
      if (!ge.host_ptr) {
        if (!kept_without_host(ge.tid, resident, rec)) refuse_lost("expert_group", rec);
        continue;
      }
      check_tier_invariant(rec, resident, streamed, !ge.gpu_accessible, "expert_group");
    }
  }

  bool any_copy = false;
  bool any_ptr_changed = false;
  bool split_changed = false;
  size_t resident_copied_bytes = 0;
  size_t resident_pageable_bytes = 0;
  struct PendingPageableCopy {
    int tid = -1;
    const uint8_t* host_ptr = nullptr;
    size_t bytes = 0;
  };
  std::vector<PendingPageableCopy> pending_pageable_copies;
  std::vector<int> release_host_after_copy;
  const auto pop_t0 = std::chrono::steady_clock::now();

  if (!st.from_test && !lists.steps.empty()) {
    const auto retier_t0 = std::chrono::steady_clock::now();
    // Demote pinned -> pageable FIRST when the incoming plan explicitly places a non-resident, non-streamed weight
    // in PageablePool (768K-1M decode), freeing host_pool_ granules before any pageable -> pinned promotions run!
    for (auto& el : st.expert_layers) {
      bool layer_demoted = false;
      for (auto& ge : el.groups) {
        const auto& rec = tbl.get(ge.tid);
        const bool resident = is_object_resident(rt, ge.tid);
        const bool streamed = !resident && is_streamed(ge.tid);
        if (!resident && !streamed && rec.planned_host_tier == HostTier::pageable && rec.host_tier == HostTier::pinned) {
          rt.wait_evict_for_object(ge.tid, nullptr, /*host_cpu_read=*/true);
          tbl.retier_host_backing(ge.tid, HostTier::pageable);
          const auto& updated = tbl.get(ge.tid);
          ge.host_ptr = updated.host_ptr();
          ge.gpu_accessible = updated.is_host_gpu_accessible();
          st.last_retier_bytes += ge.slab_bytes;
          ++st.last_retier_moves;
          layer_demoted = true;
        }
      }
      if (layer_demoted && el.dev_hosts) {
        std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
        for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
        (void)lanes.h2d([&](cudaStream_t s) {
          CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                             cudaMemcpyHostToDevice, s));
        });
        el.last_hosts = std::move(host_ptrs);
        any_copy = true;
        any_ptr_changed = true;
      }
    }
    for (auto& obj : st.dense_objs) {
      const auto& rec = tbl.get(obj.tid);
      const bool resident = is_object_resident(rt, obj.tid);
      const bool streamed = !resident && is_streamed(obj.tid);
      const bool host_read = !resident && !streamed && rt.is_host_read_object(obj.tid);
      if (host_read && !rec.is_host_gpu_accessible()) {
        if (!rec.has_host_backing()) {
          throw std::logic_error("paged bind_weights: object " + rec.name +
                                 " has no host copy and cannot re-tier to pinned host");
        }
        const size_t copy_bytes = rec.logical_bytes;
        const size_t need_gran = vmm::round_up(copy_bytes, st.host_granule);
        auto promote_req = [&] {
          check_pinned_room(m, rt, need_gran);
          rt.wait_evict_for_object(obj.tid, nullptr, /*host_cpu_read=*/true);
          tbl.retier_host_backing(obj.tid, HostTier::pinned);
        };
        retry_after_reclaim(promote_req, [&] {
          rt.reclaim_emergency_pinned_memory(need_gran + (size_t(128) << 20),
                                             /*release_stage_ring=*/rt.plan_phase() != 0u);
          // Refresh cached host_ptr / gpu_accessible for any expert_group demoted above so later
          // populate_if_resident / dev_hosts updates never dereference unmapped pinned slabs.
          for (auto& el : st.expert_layers) {
            for (auto& ge : el.groups) {
              const auto& erec = tbl.get(ge.tid);
              ge.host_ptr = (st.from_test || erec.has_host_backing()) ? erec.host_ptr() : nullptr;
              ge.gpu_accessible = erec.is_host_gpu_accessible();
            }
          }
          return true;
        });
        st.last_retier_bytes += copy_bytes;
        ++st.last_retier_moves;
      }
    }

    for (auto& el : st.expert_layers) {
      std::vector<int> retier_idxs;
      for (int gi = 0; gi < int(el.groups.size()); ++gi) {
        const auto& ge = el.groups[size_t(gi)];
        const auto& rec = tbl.get(ge.tid);
        const bool resident = is_object_resident(rt, ge.tid);
        const bool streamed = !resident && is_streamed(ge.tid);
        const bool host_read = !resident && !streamed && rt.is_host_read_object(ge.tid);
        // Skip promoting expert_groups that the incoming plan explicitly placed in PageablePool (768K-1M decode);
        // they execute via bit-exact on-demand pageable gather (`stage_pageable_decode_experts`).
        if (host_read && !rec.is_host_gpu_accessible() && rec.planned_host_tier != HostTier::pageable) {
          if (!rec.has_host_backing()) {
            throw std::logic_error("paged bind_weights: expert_group " + rec.name +
                                   " has no host copy and cannot re-tier to pinned host");
          }
          retier_idxs.push_back(gi);
        }
      }
      if (retier_idxs.empty()) continue;

      // Promote decode host_read expert_groups back to pinned only while live pinned headroom allows; any
      // remaining pageable groups run bit-exact via `stage_pageable_decode_experts`, and `fill_live_host_tier`
      // reconciles their actual tier back to `PlanAllocator`.
      bool any_promoted = false;
      bool reclaimed_once = false;
      for (int gi : retier_idxs) {
        auto& ge = el.groups[size_t(gi)];
        auto fits_observed_cap = [&](size_t need_gran) -> bool {
          if (need_gran == 0) return true;
          const size_t obs_cap = rt.observed_pinned_ceiling();
          if (obs_cap == std::numeric_limits<size_t>::max()) return true;
          const size_t cur_pin =
              rt.host_pool().created_bytes() + rt.transfer_engine().total_accounted_pinned_bytes();
          return cur_pin < obs_cap && need_gran <= obs_cap - cur_pin;
        };
        auto compute_need_gran = [&]() -> size_t {
          const size_t cur_span_free = tbl.pinned_span_free_bytes();
          const size_t net_one = ge.slab_bytes > cur_span_free ? (ge.slab_bytes - cur_span_free) : 0;
          return vmm::round_up(net_one, st.host_granule);
        };
        if (!fits_observed_cap(compute_need_gran())) {
          if (!reclaimed_once) {
            reclaimed_once = true;
            rt.reclaim_transient_pinned_memory();
          }
          if (!fits_observed_cap(compute_need_gran())) break;
        }
        auto try_promote_one = [&] {
          const size_t need_gran = compute_need_gran();
          if (need_gran > 0) check_pinned_room(m, rt, need_gran);
          rt.wait_evict_for_object(ge.tid, nullptr, /*host_cpu_read=*/true);
          tbl.retier_host_backing(ge.tid, HostTier::pinned);
        };
        // A refusal: one reclaim of transient pinned memory a layer, and a retry where the cap then has room; the
        // group stays pageable otherwise (as do the layer's later ones).
        bool promoted = false;
        try {
          promoted = pinned_after_reclaim(try_promote_one, [&] {
            (void)cudaGetLastError();
            rt.note_pinned_oom();
            if (std::exchange(reclaimed_once, true)) return false;
            rt.reclaim_transient_pinned_memory();
            return fits_observed_cap(compute_need_gran());
          });
          if (!promoted) rt.note_pinned_oom();  // the retry refused too
        } catch (const OutOfHostMemory&) {
          // refused, with this layer's reclaim spent or no room under the cap after it
        }
        if (!promoted) break;
        const auto& rec = tbl.get(ge.tid);
        ge.host_ptr = rec.host_ptr();
        ge.gpu_accessible = rec.is_host_gpu_accessible();
        st.last_retier_bytes += ge.slab_bytes;
        ++st.last_retier_moves;
        any_promoted = true;
      }
      if (!any_promoted) continue;

      std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
      for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, s));
      });
      el.last_hosts = std::move(host_ptrs);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (st.last_retier_moves > 0) {
      m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
      sync_hybrid_planes(st, tbl);
      const auto retier_t1 = std::chrono::steady_clock::now();
      st.last_retier_ms = std::chrono::duration<double, std::milli>(retier_t1 - retier_t0).count();
      if (m->verbose) {
        std::fprintf(stderr, "flyx-cuda: paged weights re-tiered %zu object(s) (%.1f MiB) in %.2f ms\n",
                     st.last_retier_moves, double(st.last_retier_bytes) / double(1 << 20), st.last_retier_ms);
      }
    }
  }

  auto populate_if_resident = [&](int tid, const uint8_t* host_ptr, bool host_gpu_accessible) -> bool {
    if (!is_object_resident(rt, tid)) return false;
    const auto& rec = tbl.get(tid);
    const size_t n = rec.logical_bytes;
    bool already_valid = false;
    if (rec.is_pool_resident()) {
      already_valid = rt.is_pool_contents_valid(tid, n);
    } else if (rt.is_runtime_populated(tid, n)) {
      already_valid = true;
      st.resident_populated[tid] = n;
    } else {
      auto it = st.resident_populated.find(tid);
      already_valid = (it != st.resident_populated.end() && it->second == n);
    }
    if (!already_valid) {
      if (!host_ptr) {
        throw std::logic_error("paged bind_weights: resident object " + rec.name +
                               " has no host copy (cannot repopulate after eviction)");
      }
      // The lane's later copies into the object follow the evictions still reading its slot (a pinned host copy's
      // D2H; a CPU read of the host copy waits here).
      (void)lanes.h2d([&](cudaStream_t s) {
        if (rec.is_pool_resident())
          rt.wait_evict_fences_for_range(s, rec.resident_pool_offset, rec.resident_pool_offset + n);
        if (rt.has_pending_eviction_for_object(tid))
          rt.wait_evict_for_object(tid, s, /*host_cpu_read=*/!host_gpu_accessible);
        if (host_gpu_accessible) copy_resident_object(rt, tid, host_ptr, n, true, s);
      });
      if (!host_gpu_accessible) {
        // Defer pageable WC CPU copies until after all pinned DMA copies are queued on the critical lane so the
        // PCIe Gen5 DMA engine saturates immediately without stalling behind synchronous host memcpy.
        pending_pageable_copies.push_back({tid, host_ptr, n});
        resident_pageable_bytes += n;
      }
      if (rec.is_pool_resident()) rt.mark_pool_contents_valid(tid, rec.resident_pool_offset, n);
      else rt.mark_runtime_populated(tid, n);
      st.resident_populated[tid] = n;
      any_copy = true;
      resident_copied_bytes += n;
    }
    // Single-copy ownership (M2/M3): once this resident object is populated on GPU, release its host backing
    // right after the critical lane synchronizes — except low-prefix dual-copy pool weights kept for 0-D2H prefill.
    if (!st.from_test && rec.release_host_on_move && rec.has_host_backing() &&
        !rt.is_dual_copy_host(tid)) {
      release_host_after_copy.push_back(tid);
    }
    return true;
  };

  // 1. Populate resident dense/embed/head objects and rebind their block pointers to fixed-VA / shared-pool /
  //    host_read baselines. Streamed objects stay on their fixed-VA placeholder here and are rebound to streaming-
  //    arena addresses at each prefill step by rebind_step_weight_pointers().
  bool any_cpu_dense_decode = false;
  int cpu_dense_layers = 0;
  std::vector<std::pair<int, const MlpBlock*>> cpu_mlp_layers;  // laid out for the CPU once every copy is queued
  const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
  for (auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const uint8_t* hptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
    const bool gpu_acc = dense_gpu_accessible(obj, rec);
    const bool resident = populate_if_resident(obj.tid, hptr, gpu_acc);
    const bool streamed = !resident && is_streamed(obj.tid);
    uint8_t* target_base = nullptr;
    if (resident) {
      target_base = tbl.current_device_base_ptr(obj.tid);
    } else if (streamed) {
      target_base = rec.fixed_device_ptr();
    } else if (rt.is_host_read_object(obj.tid)) {
      if (!st.from_test && !gpu_acc && !lists.steps.empty()) {
        throw std::logic_error("paged bind_weights: host_read " + rec.name +
                               " is not in GPU-accessible pinned memory");
      }
      target_base = gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr();
    } else {
      // Unused in this phase (e.g., decode-only drafter part during prefill/load, or phase-2 reservation).
      target_base = gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr();
    }
    obj.currently_resident = resident;
    obj.baseline_base = target_base;
    if (target_base != obj.last_bound_base || obj.last_bound_split) {
      for (const auto& fix : obj.fixups) fix.set(target_base + fix.offset);
      obj.last_bound_base = target_base;
      obj.last_bound_split = false;
      any_ptr_changed = true;
    }
    // DFlash2's selector codebooks: whether the block's drafts read them in host memory (DFlashBlock::sel_host),
    // where its walk keeps the step kernel.
    if (obj.dflash2_codebooks)
      for (int blk : obj.blocks)
        if (blk >= 0 && size_t(blk) < m->blocks.size())
          if (auto* df = std::get_if<DFlashBlock>(&m->blocks[size_t(blk)])) df->sel_host = !resident && !streamed;

    const bool want_cpu_mlp = (rt.plan_phase() == 1u) && !resident && !streamed &&
                              rec.compute_target == FLYX_RES_COMPUTE_CPU && obj.kind == ObjectClass::dense_weights &&
                              obj.layer_index >= 0 && !st.from_test;
    bool bound_cpu_mlp = false;
    for (int blk : obj.blocks) {
      if (blk < 0 || size_t(blk) >= m->blocks.size()) continue;
      auto* mlp = std::get_if<MlpBlock>(&m->blocks[size_t(blk)]);
      if (!mlp) continue;
      if (want_cpu_mlp &&
          dense_mlp_cpu_fit(*mlp, exact_situ, m->opt.kernels.act_group, m->opt.kernels.act_fp4)) {
        if (!st.dense_cpu_mlp) st.dense_cpu_mlp = std::make_unique<DenseCpuMlpRuntime>();
        st.dense_cpu_mlp->ensure_ready(dense_cpu_mlp_threads(m->opt), m->opt.expert_cpu_spin_us,
                                       m->opt.expert_simd, FLYX_MAX_ROWS, mlp->hidden, mlp->inter);
        cpu_mlp_layers.emplace_back(obj.layer_index, mlp);
        mlp->paged_cpu_mlp = true;
        mlp->paged_cpu_mlp_layer = obj.layer_index;
        bound_cpu_mlp = true;
        any_cpu_dense_decode = true;
      } else {
        if (mlp->paged_cpu_mlp) {
          mlp->paged_cpu_mlp = false;
          mlp->paged_cpu_mlp_layer = -1;
          any_ptr_changed = true;
        }
        if (rt.plan_phase() == 1u && st.dense_cpu_mlp && obj.layer_index >= 0) {
          st.dense_cpu_mlp->release_layer(obj.layer_index);
        }
      }
    }
    if (bound_cpu_mlp) ++cpu_dense_layers;
    if (bound_cpu_mlp != obj.currently_cpu_mlp) {
      obj.currently_cpu_mlp = bound_cpu_mlp;
      any_ptr_changed = true;
    }
  }
  m->paged_any_cpu_dense_decode = (rt.plan_phase() == 1u) && any_cpu_dense_decode;
  if (rt.plan_phase() == 1u && !any_cpu_dense_decode && st.dense_cpu_mlp) {
    st.dense_cpu_mlp->release_all();
  }

  // 2. Populate resident expert_group objects and update every MoeBlock sharing this physical layer.  Workers for
  //    CPU cold experts were prepared, or the plan refused, by prepare_cpu_cold_experts before load_plan.
  if (st.hybrid_planes_pending) sync_hybrid_planes(st, tbl);
  st.hybrid_planes_pending = false;
  bool any_pageable_decode_model = false;
  bool pageable_pass_unread_model = false;  // a pageable group in a layer whose passes do not read the tables
  int pageable_cold_experts = 0, pinned_cold_experts = 0;  // the layout's experts read from host memory, by tier
  bool any_cpu_decode_model = false;
  bool any_host_changed = false;
  // The pageable expert stage this plan's rounds take (pageable_stage.h): the largest layer's bound for the widest
  // round a lowered plan runs, as the planner priced it (core/plan/pageable_stage.h).  set_resource_plan holds
  // prefill_mu, which guards round_plan_rows.
  const int widest_round = m->round_plan_rows.empty() ? 0 : *m->round_plan_rows.rbegin();
  const int stage_rows = std::max({rt.plan_rows(), widest_round, 1});
  size_t stage_need = 0;
  // The decode expert cache (expert_cache.h) is this plan's: its slots are the residents bound here.  A bind that
  // throws from here on leaves no layer live, none planning on tables it did not upload.
  retire_expert_cache(st);
  struct CacheUnlessBound {
    flyx_bmodel* m;
    PagedWeightsState& st;
    bool bound = false;
    ~CacheUnlessBound() {
      if (bound) return;
      retire_expert_cache(st);
      for (auto& b : m->blocks)
        if (auto* moe = std::get_if<MoeBlock>(&b)) moe->paged_cache = nullptr;
    }
  } cache_unless_bound{m, st};
  const bool seed_cache = rt.plan_phase() == 1u && !st.from_test && st.expert_cache.device;
  for (auto& el : st.expert_layers) {
    const int n_groups = int(el.groups.size());
    std::vector<const uint8_t*> cur_bases(size_t(n_groups), nullptr);
    std::vector<const uint8_t*> cur_hosts(size_t(n_groups), nullptr);
    std::vector<uint8_t> cur_resident(size_t(el.n_experts), 0);
    std::vector<uint8_t> cur_cpu_ok(size_t(el.n_experts), 0);
    std::vector<PagedExpertGroup> new_groups(static_cast<size_t>(n_groups));
    int res_experts = 0;
    int streamed_experts = 0;  // in groups the steps pull into the arena (on the device while the layer runs)
    bool any_cpu_in_layer = false;
    bool any_pageable_cold_in_layer = false;
    bool cold_in_place = true;  // every expert off the device is one the GPU reads from its pinned pages
    bool cold_pass_readable = true;  // or from the stage a pass copies its routed pageable groups into
    std::vector<uint64_t> pageable_slabs;

    for (int gi = 0; gi < n_groups; ++gi) {
      auto& ge = el.groups[size_t(gi)];
      const auto& rec = tbl.get(ge.tid);
      if (!st.from_test) {
        ge.host_ptr = rec.has_host_backing() ? rec.host_ptr() : nullptr;
        ge.gpu_accessible = rec.is_host_gpu_accessible();
      }
      const bool resident = populate_if_resident(ge.tid, ge.host_ptr, ge.gpu_accessible);
      const bool streamed = !resident && is_streamed(ge.tid);
      const bool host_read = !resident && !streamed && (st.from_test || rt.is_host_read_object(ge.tid));
      uint8_t* base = nullptr;
      if (resident) {
        base = tbl.current_device_base_ptr(ge.tid);
      } else if (streamed) {
        base = rec.fixed_device_ptr();
      } else if (host_read) {
        if (!ge.gpu_accessible && !lists.steps.empty()) {
          if (rec.host_tier == HostTier::pageable && rec.has_host_backing()) {
            any_pageable_cold_in_layer = true;
            any_pageable_decode_model = true;
            pageable_cold_experts += ge.count;
            if (ge.slab_bytes > 0) pageable_slabs.push_back(ge.slab_bytes);
            base = rec.fixed_device_ptr();  // patched on-demand by stage_pageable_decode_experts before kernel launch
          } else {
            throw std::logic_error("paged bind_weights: host_read expert_group " + rec.name +
                                   " is not in GPU-accessible pinned memory");
          }
        } else {
          base = ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
          if (ge.gpu_accessible) pinned_cold_experts += ge.count;
        }
      } else {
        base = ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
      }
      cur_bases[size_t(gi)] = base;
      cur_hosts[size_t(gi)] = ge.gpu_accessible ? ge.host_ptr : nullptr;

      auto& pg = new_groups[size_t(gi)];
      pg.first_expert = ge.first_expert;
      pg.count = ge.count;
      pg.resident = resident;
      pg.host_read = host_read;
      bind_paged_group_mats(pg, ge.layout, base, ge.count);

      if (resident) {
        res_experts += ge.count;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_resident[size_t(e)] = 1;
      } else if (streamed) {
        // The steps pull a streamed group into the arena before its layer runs, so its experts are on the device
        // whenever a pass's GEMMs read them through the table: a pass gathers the layer's other cold experts and
        // never these (a prompt layout streaming pageable experts beside pinned ones read in place).
        streamed_experts += ge.count;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_resident[size_t(e)] = 1;
      } else if (ge.host_ptr && ge.gpu_accessible && rec.compute_target == FLYX_RES_COMPUTE_CPU) {
        any_cpu_in_layer = true;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_cpu_ok[size_t(e)] = 1;
      }
      if (!resident && !streamed &&
          (!host_read || !ge.gpu_accessible || rec.compute_target == FLYX_RES_COMPUTE_CPU))
        cold_in_place = false;
      if (!resident && !streamed && (!host_read || rec.compute_target == FLYX_RES_COMPUTE_CPU))
        cold_pass_readable = false;
    }
    const size_t li = size_t(&el - st.expert_layers.data());
    const bool cached =
        seed_cache && seed_expert_cache_layer(m, st, li, cur_bases, cur_hosts, cur_resident, cold_in_place);
    // A slot's expert may be another one by the next round: only the layer's tables say where an expert is, and a
    // launch on a group's own address (moe_layer's banks) reads the host copy, which stays.
    for (int gi = 0; cached && gi < n_groups; ++gi) {
      if (!expert_cache_slot_holds(st, li, gi)) continue;
      PagedExpertGroup& pg = new_groups[size_t(gi)];
      const ExpertGroupEntry& ge = el.groups[size_t(gi)];
      pg.resident = false;
      pg.host_read = true;
      bind_paged_group_mats(pg, ge.layout, ge.host_ptr, ge.count);
    }

    el.resident_experts = res_experts;
    el.baseline_bases = cur_bases;
    if (!pageable_slabs.empty()) {
      int top_k = 0;
      for (int blk : el.moe_blocks) top_k = std::max(top_k, std::get<MoeBlock>(m->blocks[size_t(blk)]).top_k);
      namespace ps = ::flyx::interfaces::pageable_stage;
      const int64_t pairs = top_k > 0 ? ps::round_pairs(stage_rows, top_k) : -1;
      stage_need = std::max<size_t>(stage_need, size_t(ps::bound(std::move(pageable_slabs), pairs)));
    }
    const bool want_all_res = (res_experts >= el.n_experts);
    for (int blk : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      moe.paged_groups = new_groups;
      moe.paged_cache = cached ? &st.expert_cache.layers[li].tables : nullptr;
      // Keep full-layer metadata on moe.gate_up / moe.down (and a separately stored up) valid for shape/dtype
      // predicates.
      bind_paged_layer_mats(moe, el.n_experts);
      // A plan handing this layer's cold experts to the CPU passed prepare_cpu_cold_experts, so the layer is ready;
      // never fall back to mapped reads behind the plan's back.
      if (any_cpu_in_layer && !want_all_res && !moe.paged_hybrid_ready) {
        throw std::logic_error("paged bind_weights: layer " + std::to_string(el.physical_layer) +
                               " has CPU cold experts but no CPU workers for them");
      }
      const bool effective_cpu = any_cpu_in_layer && !want_all_res;
      if (effective_cpu) any_cpu_decode_model = true;
      // The graph captures these coefficients by value. Keep them across prefill; a changed
      // decode policy must invalidate the graph even when every weight address stays put.
      if (rt.plan_phase() == 1u) {
        const auto next =
            effective_cpu ? split_for(cold_splits, n_cold_splits, el.physical_layer) : flyx_cold_split{};
        if (std::memcmp(&moe.paged_split, &next, sizeof(next)) != 0) {
          moe.paged_split = next;
          split_changed = true;
        }
      }
      if (moe.paged_all_resident != want_all_res) {
        moe.paged_all_resident = want_all_res;
        any_ptr_changed = true;
      }
      const int cold_experts = want_all_res ? 0 : std::max(0, el.n_experts - res_experts - streamed_experts);
      // A pass stages a pageable group into the layer's tables alone.
      const bool pageable_read = !any_pageable_cold_in_layer || paged_pass_reads_tables(m, moe);
      if (!want_all_res && !pageable_read) pageable_pass_unread_model = true;
      const bool cold_pass_reads = !want_all_res && cold_pass_readable && pageable_read;
      if (moe.paged_cold_experts != cold_experts || moe.paged_cold_pass_readable != cold_pass_reads) {
        moe.paged_cold_experts = cold_experts;
        moe.paged_cold_pass_readable = cold_pass_reads;
        any_ptr_changed = true;
      }
      if (moe.paged_any_cpu_compute != effective_cpu) {
        moe.paged_any_cpu_compute = effective_cpu;
        any_ptr_changed = true;
      }
      if (moe.paged_any_pageable_cold != any_pageable_cold_in_layer) {
        moe.paged_any_pageable_cold = any_pageable_cold_in_layer;
        any_ptr_changed = true;
      }
      if (m->cpu_dispatch()) {
        ColdWorkExecutor& cexec = *m->cpu_dispatch();
        ColdLayerMechanics mech = cexec.layer_mechanics(&moe);
        mech.has_mapped_pages = true;
        mech.has_hybrid_pool = moe.paged_hybrid_ready && m->cpu_workers() != nullptr;
        cexec.bind_layer_mechanics(&moe, mech);
        const ColdLayerSplit want_policy =
            effective_cpu ? ColdLayerSplit{ColdExpertPath::gpu_and_cpu, uint8_t(255)}
                          : ColdLayerSplit{ColdExpertPath::gpu_reads_ram, uint8_t(0)};
        const ColdLayerSplit cur_policy = cexec.layer_policy(&moe);
        if (cur_policy.path != want_policy.path || cur_policy.cpu_share_of_255 != want_policy.cpu_share_of_255) {
          cexec.set_layer_policy(&moe, want_policy);
          any_ptr_changed = true;
        }
      }
    }

    if (cur_bases != el.last_bases) {
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_bases, cur_bases.data(), size_t(n_groups) * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, s));
      });
      el.last_bases = std::move(cur_bases);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (el.dev_hosts && cur_hosts != el.last_hosts) {
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_hosts, cur_hosts.data(), size_t(n_groups) * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, s));
      });
      el.last_hosts = std::move(cur_hosts);
      any_copy = true;
      any_ptr_changed = true;
      any_host_changed = true;
    }
    if (cur_resident != el.last_resident) {
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_resident, cur_resident.data(), size_t(el.n_experts) * sizeof(uint8_t),
                           cudaMemcpyHostToDevice, s));
      });
      el.last_resident = std::move(cur_resident);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (el.dev_cpu_ok && cur_cpu_ok != el.last_cpu_ok) {
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_cpu_ok, cur_cpu_ok.data(), size_t(el.n_experts) * sizeof(uint8_t),
                           cudaMemcpyHostToDevice, s));
      });
      el.last_cpu_ok = std::move(cur_cpu_ok);
      any_copy = true;
      any_ptr_changed = true;
    }
  }

  // 3. When publishing prefill (phase 0) with the shared phase pool active, pre-populate any decode-resident weight
  //    objects in the high zone (the pool outside the prefill's arena) that are not yet valid in VRAM. On load's
  //    phase=0 publish this populates the high zone ONCE outside request 0's timer; on warm phase=1 -> phase=0
  //    transitions every high-zone object is already valid so 0 bytes are copied and warm passes have 0 tail drain.
  size_t high_zone_copied_bytes = 0;
  std::unordered_map<int, uint8_t*> initial_high_zone_ptrs;
  if (rt.plan_phase() == 0u && rt.has_shared_phase_pool() && tbl.stream_arena_ptr() &&
      !st.initial_high_zone_populated) {
    st.initial_high_zone_populated = true;
    const auto high_zone = rt.high_zone_decode_pool_weights();
    if (!high_zone.empty()) {
      struct HostRef {
        const uint8_t* ptr = nullptr;
        bool gpu_accessible = false;
      };
      std::unordered_map<int, HostRef> host_by_tid;
      host_by_tid.reserve(st.dense_objs.size() + st.expert_layers.size() * 16);
      for (const auto& d : st.dense_objs) {
        const auto& rec = tbl.get(d.tid);
        const uint8_t* ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
        if (ptr) host_by_tid[d.tid] = {ptr, dense_gpu_accessible(d, rec)};
      }
      for (const auto& el : st.expert_layers) {
        for (const auto& ge : el.groups) {
          const auto& rec = tbl.get(ge.tid);
          const uint8_t* ptr =
              ge.host_ptr ? ge.host_ptr : ((st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr);
          if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
        }
      }
      for (const auto& slot : high_zone) {
        uint8_t* dev_ptr = tbl.stream_arena_ptr() + slot.offset;
        initial_high_zone_ptrs[slot.tid] = dev_ptr;
        if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
        const auto hit = host_by_tid.find(slot.tid);
        if (hit == host_by_tid.end() || !hit->second.ptr) continue;
        (void)lanes.h2d([&](cudaStream_t s) {
          rt.wait_evict_fences_for_range(s, slot.offset, slot.offset + slot.bytes);
          if (rt.has_pending_eviction_for_object(slot.tid))
            rt.wait_evict_for_object(slot.tid, s, /*host_cpu_read=*/!hit->second.gpu_accessible);
          copy_resident_bytes(dev_ptr, hit->second.ptr, slot.bytes, hit->second.gpu_accessible, rt.transfer_engine(),
                              s);
        });
        rt.mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
        any_copy = true;
        high_zone_copied_bytes += slot.bytes;
      }
    }
  }

  if (upload_expert_cache(m, st)) {
    any_copy = true;
    if (m->verbose && !std::exchange(st.expert_cache.told, true))
      std::fprintf(stderr, "flyx-cuda: decode expert cache: %d layers, %zu experts the rounds may replace (%.1f MiB)\n",
                   st.expert_cache.live_layers, st.expert_cache.live_slots,
                   double(st.expert_cache.slot_bytes) / double(1 << 20));
  }
  for (const auto& pc : pending_pageable_copies) {
    (void)lanes.h2d([&](cudaStream_t s) { copy_resident_object(rt, pc.tid, pc.host_ptr, pc.bytes, false, s); });
  }
  // The CPU's MLPs are laid out for its kernel (a repack: ~17 ms a layer) once every copy above is queued, so the copy
  // engines run beside the repacks rather than after them.  The queued copies go to the device first: WDDM holds
  // queued work until something flushes it.
  if (!cpu_mlp_layers.empty()) {
    const cudaError_t q = cudaStreamQuery(lanes.stream(FenceStream::kH2DCritical));
    if (q != cudaSuccess && q != cudaErrorNotReady) CK(q);
    for (const auto& [layer, mlp] : cpu_mlp_layers) st.dense_cpu_mlp->sync_layer(layer, *mlp);
  }
  if (m->verbose && any_cpu_dense_decode && st.dense_cpu_mlp) {
    char weights[48] = "weights read in place";
    if (const size_t repacked = st.dense_cpu_mlp->repacked_bytes())
      std::snprintf(weights, sizeof(weights), "%.1f MiB repacked panels", double(repacked) / double(1 << 20));
    std::fprintf(stderr, "flyx-cuda: dense CPU Q4_K MLP active: %d layers, %d workers (%s), %s\n", cpu_dense_layers,
                 st.dense_cpu_mlp->worker_threads(), q4k_panel_isa_name(st.dense_cpu_mlp->isa()), weights);
  }
  if (any_copy) {
    lanes.sync(FenceStream::kH2DCritical);
    rt.transfer_engine().clear_wc_ring_pending();
  }
  // Run the one-time paged gather probe and pre-start the CPU hybrid worker pool during load (phase=0) using the
  // already-populated high-zone decode experts so Request 0's phase=0 -> phase=1 transition never pays ~30 ms of
  // probe + thread-pool creation latency inside prefill wall-clock.
  if (!st.from_test && !initial_high_zone_ptrs.empty() && !st.expert_layers.empty()) {
    if (!st.workers()) {
      std::unordered_set<int> decode_res_tids;
      for (const auto& dp : rt.last_decode_resident_holds()) decode_res_tids.insert(dp.object);
      bool any_decode_cold_cpu = false;
      for (const auto& el : st.expert_layers) {
        for (const auto& ge : el.groups) {
          const auto& rec = tbl.get(ge.tid);
          if (ge.host_ptr && ge.gpu_accessible && decode_res_tids.count(ge.tid) == 0 &&
              rec.compute_target == FLYX_RES_COMPUTE_CPU) {
            any_decode_cold_cpu = true;
            break;
          }
        }
        if (any_decode_cold_cpu) break;
      }
      // The decode plan already chose CPU cold experts: start its workers outside request 0.  A failure here is
      // that plan's to refuse when it is published (prepare_cpu_cold_experts), not this prefill publish's.
      if (any_decode_cold_cpu) (void)ensure_paged_hybrid_pool(m, st);
    }
    if (!st.paged_gather_measured) {
      measure_paged_gather(m, st, &initial_high_zone_ptrs);
    }
  }
  if (!release_host_after_copy.empty()) {
    std::unordered_set<int> released_set(release_host_after_copy.begin(), release_host_after_copy.end());
    for (int tid : released_set) {
      tbl.release_host_backing(tid);
    }
    // Refresh cached host_ptr / dev_hosts on any expert layer whose resident experts released host backing.
    bool any_dev_hosts_updated = false;
    for (auto& el : st.expert_layers) {
      bool layer_touched = false;
      for (auto& ge : el.groups) {
        if (released_set.count(ge.tid) != 0) {
          const auto& rec = tbl.get(ge.tid);
          ge.host_ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
          ge.gpu_accessible = rec.is_host_gpu_accessible();
          layer_touched = true;
        }
      }
      if (layer_touched && el.dev_hosts) {
        std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
        for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
        (void)lanes.h2d([&](cudaStream_t s) {
          CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                             cudaMemcpyHostToDevice, s));
        });
        el.last_hosts = std::move(host_ptrs);
        any_dev_hosts_updated = true;
      }
    }
    if (any_dev_hosts_updated) lanes.sync(FenceStream::kH2DCritical);
    any_host_changed = true;
    m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  }
  if (any_host_changed) sync_hybrid_planes(st, tbl);
  m->paged_any_cpu_decode = (rt.plan_phase() == 1u) && any_cpu_decode_model;
  // Always keep m->pinned_weight_bytes and paged_any_pageable_decode in sync with active ObjectTable state.
  if (!st.from_test) {
    m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
    m->paged_any_pageable_decode = (rt.plan_phase() == 1u) && any_pageable_decode_model;
    m->paged_pageable_pass_unread = (rt.plan_phase() == 1u) && pageable_pass_unread_model;
    plan_decode_dense_ring(m, st);
    // The decode plan's stage, taken by its publish once the pool gave back the pages the plan does not hold
    // (take_pageable_stage); any other plan holds none.
    st.pageable_stage_planned = rt.plan_phase() == 1u ? stage_need : 0;
    if (st.pageable_stage_planned == 0) hold_pageable_stage(m, st, 0);
    if (m->verbose && st.pageable_stage_planned > 0)
      std::fprintf(stderr,
                   "flyx-cuda: pageable expert stage %.1f MiB (rounds of %d rows; experts read from host memory: %d "
                   "pageable, %d pinned)\n",
                   double(stage_need) / double(1 << 20), stage_rows, pageable_cold_experts, pinned_cold_experts);
  }
  if (rt.plan_phase() == 1u) {
    if (!st.from_test && !st.paged_gather_measured && !st.expert_layers.empty()) {
      measure_paged_gather(m, st);
    }
    update_paged_gather_flags(m, st, &any_ptr_changed);
    std::vector<uint8_t*> cur_dense_sig;
    std::vector<uint8_t> cur_dense_cpu;
    cur_dense_sig.reserve(st.dense_objs.size());
    cur_dense_cpu.reserve(st.dense_objs.size());
    for (const auto& obj : st.dense_objs) {
      cur_dense_sig.push_back(obj.last_bound_base);
      cur_dense_cpu.push_back(obj.currently_cpu_mlp ? 1u : 0u);
    }
    std::vector<const uint8_t*> cur_exp_bases;
    size_t groups = 0;
    for (const auto& el : st.expert_layers) groups += el.last_bases.size();
    cur_exp_bases.reserve(groups);
    std::vector<uint8_t> cur_exp_gather;
    cur_exp_gather.reserve(st.expert_layers.size());
    int n_r1 = 0, n_multi = 0, n_all_res = 0;
    for (const auto& el : st.expert_layers) {
      // The graph binds the device tables. Only bank loops capture the addresses stored in them (a cached slot's: its
      // expert's host copy).
      const size_t li = size_t(&el - st.expert_layers.data());
      for (size_t gi = 0; gi < el.last_bases.size(); ++gi)
        cur_exp_bases.push_back(expert_cache_slot_holds(st, li, int(gi)) ? el.last_hosts[gi] : el.last_bases[gi]);
      uint8_t gbits = 0;
      if (!el.moe_blocks.empty()) {
        const auto& moe0 = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
        if (moe0.paged_gather_r1) {
          gbits |= kGatherR1;
          ++n_r1;
        }
        if (moe0.paged_gather_multi) {
          gbits |= kGatherMulti;
          ++n_multi;
        }
        if (moe0.paged_all_resident) {
          gbits |= kGatherAllResident;
          ++n_all_res;
        }
        if (moe0.paged_any_cpu_compute) {
          gbits |= kGatherCpuCompute;
        }
        if (moe0.paged_any_pageable_cold) {
          gbits |= kGatherPageableCold;
        }
        if (moe0.paged_cache) {
          gbits |= kGatherCache;
        }
      }
      cur_exp_gather.push_back(gbits);
    }
    if (cur_exp_bases != st.last_decode_expert_bases) {
      st.last_decode_expert_bases = std::move(cur_exp_bases);
      m->expert_base_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    const DecodeDenseRing& dr = st.dense_ring;
    uint8_t* const cur_ring_base = dr.base;
    const size_t cur_ring_stride = dr.base ? dr.slot_stride() : 0;
    std::vector<std::pair<size_t, uint8_t>> cur_ring_objs;
    cur_ring_objs.reserve(dr.objs.size());
    for (size_t idx : dr.objs) {
      cur_ring_objs.emplace_back(idx, st.dense_objs[idx].cpu_split ? uint8_t(1) : uint8_t(0));
    }
    const bool ring_sig_changed = cur_ring_base != st.last_decode_ring_base ||
                                  cur_ring_stride != st.last_decode_ring_stride ||
                                  cur_ring_objs != st.last_decode_ring_objs;
    const bool decode_sig_changed = split_changed || !st.has_decode_sig || cur_dense_sig != st.last_decode_dense_bases ||
                                    cur_dense_cpu != st.last_decode_dense_cpu ||
                                    cur_exp_gather != st.last_decode_expert_gather || ring_sig_changed;
    if (decode_sig_changed) {
      st.has_decode_sig = true;
      st.last_decode_dense_bases = std::move(cur_dense_sig);
      st.last_decode_dense_cpu = std::move(cur_dense_cpu);
      st.last_decode_expert_gather = std::move(cur_exp_gather);
      st.last_decode_ring_base = cur_ring_base;
      st.last_decode_ring_stride = cur_ring_stride;
      st.last_decode_ring_objs = std::move(cur_ring_objs);
      m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
      if (m->verbose && !st.expert_layers.empty()) {
        std::fprintf(stderr, "flyx-cuda: paged decode gather: r1=%d/%zu multi=%d/%zu all_resident=%d/%zu\n", n_r1,
                     st.expert_layers.size(), n_multi, st.expert_layers.size(), n_all_res, st.expert_layers.size());
      }
    }
  } else if (any_ptr_changed && rt.plan_phase() != 0u) {
    m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  if (m->verbose && (resident_copied_bytes > 0 || st.tail_preloaded_bytes > 0 || high_zone_copied_bytes > 0)) {
    const double pop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pop_t0).count();
    if (st.tail_preloaded_bytes > 0) {
      std::fprintf(stderr,
                   "flyx-cuda: paged weights populated %.1f MiB (pageable %.1f MiB) in %.2f ms (tail-overlapped %.1f / "
                   "%.1f MiB, headroom %.1f MiB)\n",
                   double(resident_copied_bytes) / double(1 << 20),
                   double(resident_pageable_bytes) / double(1 << 20), pop_ms,
                   double(st.tail_preloaded_bytes) / double(1 << 20),
                   double(st.tail_total_decode_only_bytes) / double(1 << 20),
                   double(st.tail_headroom_bytes) / double(1 << 20));
      const RestoreTelemetry& tel = rt.transfers().background().telemetry();
      std::fprintf(stderr,
                   "flyx-cuda: tail preload chunks %llu (%.1f MiB, last %.1f MiB at %.2f GB/s measured), waits: %llu "
                   "behind critical pulls %.2f ms, %llu pacing %.2f ms\n",
                   (unsigned long long)tel.chunks.load(), double(tel.bytes.load()) / double(1 << 20),
                   double(tel.chunk_bytes.load()) / double(1 << 20), double(tel.link_bytes_per_ms.load()) / 1e6,
                   (unsigned long long)tel.critical_waits.load(), double(tel.critical_wait_ns.load()) / 1e6,
                   (unsigned long long)tel.pace_waits.load(), double(tel.pace_wait_ns.load()) / 1e6);
      st.tail_preloaded_bytes = 0;
      st.tail_total_decode_only_bytes = 0;
      st.tail_scheduled_bytes = 0;
      st.tail_headroom_bytes = 0;
    } else if (high_zone_copied_bytes > 0) {
      std::fprintf(stderr,
                   "flyx-cuda: paged weights populated %.1f MiB newly resident + %.1f MiB high-zone decode in %.2f ms "
                   "(shared_pool=%.1f MiB, prefill_end=%.1f MiB, decode_end=%.1f MiB)\n",
                   double(resident_copied_bytes) / double(1 << 20), double(high_zone_copied_bytes) / double(1 << 20),
                   pop_ms, double(tbl.stream_arena_mapped_bytes()) / double(1 << 20),
                   double(rt.shared_pool_prefill_end_bytes()) / double(1 << 20),
                   double(rt.shared_pool_decode_end_bytes()) / double(1 << 20));
    } else if (resident_copied_bytes > 0) {
      std::fprintf(stderr, "flyx-cuda: paged weights populated %.1f MiB of newly resident objects in %.2f ms\n",
                   double(resident_copied_bytes) / double(1 << 20), pop_ms);
    }
  }
  cache_unless_bound.bound = true;
}

void settle_paged_weights(flyx_bmodel* m, const flyx_res_pass_plan& plan) {
  if (!has_paged_weights(m) || !m->paged) return;
  m->paged->settle_weights(plan);
}

bool has_paged_weights(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->migrated;
}

bool pass_waits_for_counts(const flyx_bmodel* m) {
  return m && !(m->paged_weights && m->paged_weights->expert_cache.live_layers);
}

bool plan_changes_paged_weights(const flyx_bmodel* m, const flyx_res_pass_plan* plan, uint32_t phase) {
  if (!has_paged_weights(m) || !m->paged) return false;
  if (!plan) return true;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  const PagedWeightsState& st = *m->paged_weights;
  if (!st.tail_pinned_tids.empty() || !st.tail_schedule.empty()) return true;
  if (rt.plan_keeps_weights(*plan, phase)) return false;

  std::unordered_map<int, uint64_t> next_resident_bytes;
  std::unordered_map<int, int32_t> next_compute_target;
  std::vector<int> manifest_to_tid(plan->n_objects, -1);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const uint64_t key = fo.key ? fo.key
                                : ((uint64_t(uint32_t(fo.kind)) << 56) | (uint64_t(uint32_t(fo.owner_kind)) << 48) |
                                   (uint64_t(uint32_t(fo.owner_index) & 0xFFFFFFu) << 24) |
                                   uint64_t(uint32_t(fo.part) & 0xFFFFFFu));
    const int tid = rt.find_object_by_key(key);
    if (fo.id >= 0 && uint32_t(fo.id) < manifest_to_tid.size()) manifest_to_tid[size_t(fo.id)] = tid;
    else manifest_to_tid[i] = tid;
    if (tid >= 0) next_compute_target[tid] = fo.compute_target;
    if (tid >= 0 && fo.resident != 0 && fo.bytes > 0) next_resident_bytes[tid] = fo.bytes;
  }
  std::unordered_set<int> next_streamed;
  auto mark_piece = [&](const flyx_res_piece& fp) {
    if (fp.bytes == 0 || fp.object < 0 || size_t(fp.object) >= manifest_to_tid.size()) return;
    const int tid = manifest_to_tid[size_t(fp.object)];
    if (tid >= 0) next_streamed.insert(tid);
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) mark_piece(plan->pull_before_first[i]);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const auto& fs = plan->steps[i];
    for (uint32_t k = 0; k < fs.pull_count && uint64_t(fs.pull_offset) + k < plan->n_pieces; ++k) {
      mark_piece(plan->pieces[fs.pull_offset + k]);
    }
  }

  if (rt.has_shared_phase_pool() && phase != rt.plan_phase()) return true;
  if (phase == 1u && !st.from_test) {
    uint8_t* const pool = tbl.stream_arena_ptr();
    uint8_t* const next_ring_base =
        (pool && plan->stream_arena_bytes > 0) ? (pool + plan->stream_arena_offset) : nullptr;
    if (next_ring_base != st.dense_ring.base) return true;
  }
  // Where a resident will be bound: its shared-pool slot (the pool's VA is fixed once mapped) or its own fixed VA, as
  // bind_weights takes it from current_device_base_ptr. Comparing a pool resident with its fixed VA read every publish
  // on a shared-pool model as a change. nullptr (no pool VA yet) never matches a bound base.
  std::unordered_map<int, uint64_t> next_pool_offset;
  for (uint32_t i = 0; i < plan->n_resident; ++i) {
    const flyx_res_slot& slot = plan->resident[i];
    if (slot.object < 0 || size_t(slot.object) >= manifest_to_tid.size() || slot.bytes == 0) continue;
    const int tid = manifest_to_tid[size_t(slot.object)];
    if (tid >= 0) next_pool_offset[tid] = slot.pool_offset;
  }
  auto resident_base = [&](int tid, const ObjectRecord& rec) -> uint8_t* {
    const auto pit = next_pool_offset.find(tid);
    if (pit == next_pool_offset.end() || pit->second == FLYX_RES_FIXED_VA) return rec.fixed_device_ptr();
    uint8_t* pool = tbl.stream_arena_ptr();
    return pool ? pool + pit->second : nullptr;
  };
  for (const auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const bool gpu_acc = st.from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
    const auto it = next_resident_bytes.find(obj.tid);
    const bool will_res = (it != next_resident_bytes.end());
    if (will_res != obj.currently_resident) return true;
    if (will_res && it->second != rec.logical_bytes) return true;
    const bool will_stream = !will_res && next_streamed.count(obj.tid) != 0;
    if (!will_res && !will_stream && !gpu_acc) return true;  // B2 re-tier needed
    uint8_t* will_base = will_res      ? resident_base(obj.tid, rec)
                         : will_stream ? rec.fixed_device_ptr()
                                       : (gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr());
    if (!will_base || will_base != obj.last_bound_base) return true;
    const auto ct_it = next_compute_target.find(obj.tid);
    if (ct_it != next_compute_target.end() && int8_t(ct_it->second) != rec.compute_target) return true;
    const bool will_cpu = (phase == 1u) && !will_res && !will_stream && ct_it != next_compute_target.end() &&
                          ct_it->second == FLYX_RES_COMPUTE_CPU && obj.kind == ObjectClass::dense_weights &&
                          obj.layer_index >= 0;
    if (will_cpu != obj.currently_cpu_mlp) return true;
  }
  for (const auto& el : st.expert_layers) {
    if (phase == 1u && !el.moe_blocks.empty()) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
      const auto next = split_for(plan->cold_splits, plan->n_cold_splits, el.physical_layer);
      if (std::memcmp(&moe.paged_split, &next, sizeof(next))) return true;
    }
    const int n_groups = int(el.groups.size());
    if (int(el.last_bases.size()) != n_groups) return true;
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      const auto& rec = tbl.get(ge.tid);
      const auto it = next_resident_bytes.find(ge.tid);
      const bool will_res = (it != next_resident_bytes.end());
      const bool was_res = is_object_resident(rt, ge.tid);
      if (will_res != was_res) return true;
      if (will_res && it->second != rec.logical_bytes) return true;
      const bool will_stream = !will_res && next_streamed.count(ge.tid) != 0;
      if (!will_res && !will_stream && !ge.gpu_accessible) return true;  // B2 re-tier needed
      uint8_t* will_base = will_res      ? resident_base(ge.tid, rec)
                           : will_stream ? rec.fixed_device_ptr()
                                         : (ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr());
      if (!will_base || will_base != el.last_bases[size_t(gi)]) return true;
      const auto ct_it = next_compute_target.find(ge.tid);
      if (ct_it != next_compute_target.end() && int8_t(ct_it->second) != rec.compute_target) return true;
    }
  }
  return false;
}

bool fetch_route_histograms(PagedWeightsState& st) {
  // Every layer's small counters in one pinned transfer on a stream of their own: one wait, beside a tail preload.
  if (!st.hist_stream && cudaStreamCreateWithFlags(&st.hist_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  st.hist_offsets.assign(st.expert_layers.size(), 0);
  size_t total_u32 = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    st.hist_offsets[li] = total_u32;
    if (st.expert_layers[li].route_histogram && st.expert_layers[li].n_experts > 0)
      total_u32 += size_t(st.expert_layers[li].n_experts) * 2u;
  }
  if (total_u32 > st.host_hist_cap) {
    if (st.host_hist_pinned) {
      (void)cudaFreeHost(st.host_hist_pinned);
      st.host_hist_pinned = nullptr;
      st.host_hist_cap = 0;
    }
    if (cuda_alloc_pinned(&st.host_hist_pinned, total_u32 * sizeof(uint32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    st.host_hist_cap = total_u32;
  }
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    if (!el.route_histogram || el.n_experts <= 0) continue;
    if (cudaMemcpyAsync(st.host_hist_pinned + st.hist_offsets[li], el.route_histogram,
                        size_t(el.n_experts) * 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        st.hist_stream) != cudaSuccess)
      return false;
  }
  return cudaStreamSynchronize(st.hist_stream) == cudaSuccess;
}

int read_paged_router_hits(const flyx_bmodel* m, const MoeBlock* moe, uint64_t* out_distinct, uint64_t* out_rows,
                           uint64_t* per_expert, int32_t n_per_expert) {
  if (!has_paged_weights(m) || !moe || !moe->route_histogram || moe->n_experts <= 0) return -1;
  if (n_per_expert < 0 || (n_per_expert > 0 && !per_expert)) return -1;
  auto& st = *m->paged_weights;
  size_t found_idx = st.expert_layers.size();
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    for (int blk : el.moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) {
        found_idx = li;
        break;
      }
    }
    if (found_idx < st.expert_layers.size()) break;
  }
  if (found_idx >= st.expert_layers.size()) return -1;
  const ExpertLayer* found = &st.expert_layers[found_idx];
  const int E = moe->n_experts;
  // One transfer of every layer's counters serves Engine::ingest_router_hits' reads of all of them.
  if (st.hist_valid.size() != st.expert_layers.size()) {
    st.hist_valid.assign(st.expert_layers.size(), 0);
  }
  if (!st.hist_valid[found_idx]) {
    if (!fetch_route_histograms(st)) return -1;
    std::fill(st.hist_valid.begin(), st.hist_valid.end(), uint8_t(1));
    st.hist_cached_for_gather = true;
  }
  const uint32_t* live = st.host_hist_pinned + st.hist_offsets[found_idx];
  st.hist_valid[found_idx] = 0;
  uint64_t cold_distinct = 0;
  uint64_t cold_rows = 0;
  for (int e = 0; e < E; ++e) {
    const uint64_t hits = uint64_t(live[size_t(e)]) + uint64_t(live[size_t(E + e)]);
    if (per_expert && e < n_per_expert) per_expert[size_t(e)] = hits;
    const bool is_res = (size_t(e) < found->last_resident.size() && found->last_resident[size_t(e)] != 0);
    if (!is_res && hits > 0) {
      ++cold_distinct;
      cold_rows += hits;
    }
  }
  if (out_distinct) *out_distinct = cold_distinct;
  if (out_rows) *out_rows = cold_rows;
  return 0;
}

bool is_paged_block_dense_resident(const flyx_bmodel* m, int block_index) {
  if (!has_paged_weights(m)) return true;
  const auto& st = *m->paged_weights;
  auto it = st.block_to_dense.find(block_index);
  if (it == st.block_to_dense.end()) return true;
  return st.dense_objs[it->second].currently_resident;
}

int drafter_expert_block(const flyx_bmodel* m) {
  if (!m) return -1;
  if (!has_paged_weights(m)) return m->skeleton ? m->skeleton->drafter_expert_block : -1;  // before the pack
  const auto& st = *m->paged_weights;
  const auto it = st.phys_to_expert.find(st.drafter_expert_layer);
  if (st.drafter_expert_layer < 0 || it == st.phys_to_expert.end()) return -1;
  const auto& blocks = st.expert_layers[it->second].moe_blocks;
  return blocks.empty() ? -1 : blocks.front();
}

void release_pageable_stage(flyx_bmodel* m) {
  if (m && m->paged_weights) {
    hold_pageable_stage(m, *m->paged_weights, 0);
    quiesce_decode_dense_ring(m, *m->paged_weights);
  }
}

void take_pageable_stage(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  const size_t want = m->paged_weights->pageable_stage_planned;
  if (want == 0) {
    hold_pageable_stage(m, *m->paged_weights, 0);
    return;
  }
  try {
    hold_pageable_stage(m, *m->paged_weights, want);
  } catch (const OutOfDeviceMemory&) {
    // Pre-allocating the worst-case bound for the widest speculative round can exceed tight free VRAM when
    // runtime-spilled pageable decode experts appear under a plan that priced no stage. Claim whatever idle
    // pool + spare headroom fits now and let `stage_pageable_decode_experts` grow on demand instead of
    // refusing `enter_decode`.
    (void)cudaGetLastError();
    size_t avail = 0;
    if (m->paged && vmm_supported()) {
      const size_t gran = m->paged->device_pool().granule();
      const size_t raw = m->paged->device_pool().free_bytes() + device_spare(pieces_floor());
      avail = (raw / gran) * gran;
    }
    if (avail > 0) {
      try {
        hold_pageable_stage(m, *m->paged_weights, std::min(want, avail));
      } catch (const OutOfDeviceMemory&) {
        (void)cudaGetLastError();
      }
    }
  }
}

void on_paged_plan_cleared(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  m->paged_weights->pageable_stage_planned = 0;
  release_pageable_stage(m);
  cancel_tail_decode_preload(m);
  m->paged_any_pageable_decode = false;
  m->paged_pageable_pass_unread = false;
  m->paged_any_cpu_decode = false;
  m->paged_streamed_dense_decode = false;
  m->paged_any_cpu_dense_decode = false;
  for (auto& obj : m->paged_weights->dense_objs) {
    obj.currently_cpu_mlp = false;
    obj.cpu_split = false;
    obj.last_bound_split = false;
    for (int blk : obj.blocks) {
      if (blk >= 0 && size_t(blk) < m->blocks.size()) {
        if (auto* mlp = std::get_if<MlpBlock>(&m->blocks[size_t(blk)])) {
          mlp->paged_cpu_mlp = false;
          mlp->paged_cpu_mlp_layer = -1;
        }
      }
    }
  }
  if (m->paged_weights->dense_cpu_mlp) m->paged_weights->dense_cpu_mlp->release_all();
  m->paged_weights->resident_populated.clear();
  m->paged_weights->has_decode_sig = false;
  m->paged_weights->initial_high_zone_populated = false;
  m->paged_weights->hist_cached_for_gather = false;
  m->paged_weights->last_decode_dense_bases.clear();
  m->paged_weights->last_decode_dense_cpu.clear();
  m->paged_weights->last_decode_expert_bases.clear();
  m->paged_weights->last_decode_expert_gather.clear();
  m->paged_weights->last_decode_ring_base = nullptr;
  m->paged_weights->last_decode_ring_stride = 0;
  m->paged_weights->last_decode_ring_objs.clear();
}

void stage_pageable_decode_experts(flyx_bmodel* m, const MoeBlock* moe, const int* moe_idx_dev, int n_pairs,
                                   cudaStream_t st) {
  if (!has_paged_weights(m) || !moe || !moe->paged_any_pageable_cold || !moe_idx_dev || n_pairs <= 0) return;
  auto& wst = *m->paged_weights;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  ExpertLayer* found = nullptr;
  for (auto& el : wst.expert_layers) {
    for (int blk : el.moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) {
        found = &el;
        break;
      }
    }
    if (found) break;
  }
  if (!found || found->group_experts <= 0) return;

  // Read routed expert IDs (32-512 bytes) after router completes on `st`.
  std::vector<int> ids(size_t(n_pairs), -1);
  CK(cudaMemcpyAsync(ids.data(), moe_idx_dev, size_t(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));

  // Deduplicate routed expert groups that live in PageablePool (!resident && !gpu_accessible).
  std::vector<int> hit_groups;
  hit_groups.reserve(size_t(n_pairs));
  size_t total_bytes = 0;
  for (int e : ids) {
    if (e < 0 || e >= found->n_experts) continue;
    const int gi = e / found->group_experts;
    if (gi < 0 || size_t(gi) >= found->groups.size()) continue;
    const auto& ge = found->groups[size_t(gi)];
    if (is_object_resident(rt, ge.tid) || ge.gpu_accessible) continue;
    const auto& rec = tbl.get(ge.tid);
    if (!rec.host_ptr() || ge.slab_bytes == 0) continue;
    if (std::find(hit_groups.begin(), hit_groups.end(), gi) == hit_groups.end()) {
      hit_groups.push_back(gi);
      total_bytes = pageable_stage_next(total_bytes, ge.slab_bytes);
    }
  }
  if (hit_groups.empty()) return;

  if (total_bytes > wst.pageable_decode_buf_bytes) {
    // The publish sized the stage for the widest lowered round (hold_pageable_stage), so a round reaches here only
    // past it: a round plan lowered after that publish, or a round under a plan that priced no stage.  It still runs
    // (grown once to the layer's bound for its pairs, never per new routing) and the next publish sizes it again;
    // the routes' read above synchronized `st`, so the previous layers' kernels reading the old buffer are done.
    std::vector<size_t> slabs;
    for (const auto& ge : found->groups) {
      if (ge.slab_bytes == 0 || ge.gpu_accessible || is_object_resident(rt, ge.tid)) continue;
      if (!tbl.get(ge.tid).host_ptr()) continue;
      slabs.push_back(ge.slab_bytes);
    }
    const size_t want = pageable_stage_capacity(wst.pageable_decode_buf_bytes, total_bytes,
                                                pageable_stage_bound(std::move(slabs), n_pairs));
    if (m->verbose)
      std::fprintf(stderr,
                   "flyx-cuda: pageable expert stage grows past its publish: %.1f -> %.1f MiB (a round of %d pairs "
                   "packs %.1f MiB)\n",
                   double(wst.pageable_decode_buf_bytes) / double(1 << 20), double(want) / double(1 << 20), n_pairs,
                   double(total_bytes) / double(1 << 20));
    try {
      hold_pageable_stage(m, wst, want);
    } catch (const OutOfDeviceMemory&) {
      if (want <= total_bytes) throw;
      (void)cudaGetLastError();
      hold_pageable_stage(m, wst, total_bytes);
    }
  }

  std::vector<const uint8_t*> patched_bases = found->baseline_bases;
  size_t off = 0;
  // The staged groups go on the critical lane, ordered on `st` as if issued there: after the router, before the
  // table upload and the round's experts.
  (void)m->paged->lanes().h2d(
      [&](cudaStream_t lane) {
        for (int gi : hit_groups) {
          const auto& ge = found->groups[size_t(gi)];
          const auto& rec = tbl.get(ge.tid);
          off = pageable_stage_align(off);
          uint8_t* dst = wst.pageable_decode_buf + off;
          m->paged->transfer_engine().copy_pageable_h2d(dst, rec.host_ptr(), ge.slab_bytes, lane, /*parallel=*/true);
          patched_bases[size_t(gi)] = dst;
          off = pageable_stage_next(off, ge.slab_bytes);
        }
      },
      st);
  // Upload patched dev_bases table on `st` (same kernel stream, strictly ordered after staged copies).
  write_paged_ptr_table(found->dev_bases, patched_bases.data(), int(patched_bases.size()), st);
  found->last_bases = std::move(patched_bases);
}

}  // namespace flyx::cuda::paged
