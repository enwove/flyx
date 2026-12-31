// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanAllocator's publish: a compiled bind handed to the backend (enter_prefill / enter_decode), and what the bound
// state is after it.
#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/bound_weights.h"
#include "core/exec/plan_allocator.h"
#include "core/plan/manifest_keys.h"

namespace flyx::exec {
namespace {

// Finds a flat manifest's objects by key, looking first where the caller expects one: a model's weights keep their ids
// from one of its manifests to the next, so the index is built only once that fails.
class ObjectsByKey {
 public:
  explicit ObjectsByKey(std::span<const flyx_res_object> objects) : objects_(objects) {}

  // The place of the object with `key`, or -1.
  int find(uint64_t key, int expected) {
    if (expected >= 0 && size_t(expected) < objects_.size() && objects_[size_t(expected)].key == key) return expected;
    if (!index_) {
      index_.emplace(objects_.size());
      for (size_t i = 0; i < objects_.size(); ++i) index_->insert(objects_[i].key, int(i));
    }
    return index_->find(key);
  }

 private:
  std::span<const flyx_res_object> objects_;
  std::optional<plan::ManifestKeyIndex> index_;
};

bool layers_match(const std::vector<plan::LayerResidency2D>& a, const std::vector<plan::LayerResidency2D>& b,
                  bool compare_expert_ids) noexcept {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [&](const auto& x, const auto& y) {
    return x.physical_layer == y.physical_layer && x.dense_on_device == y.dense_on_device &&
           x.cold_on_cpu == y.cold_on_cpu && x.resident_experts == y.resident_experts &&
           x.total_experts == y.total_experts &&
           (!compare_expert_ids ||
            (x.resident_expert_ids == y.resident_expert_ids && x.host_expert_ids == y.host_expert_ids));
  });
}

void put(plan::KeySet* keys, uint64_t key, bool in) {
  if (in) keys->insert(key);
  else keys->erase(key);
}

constexpr uint8_t kNoTier = 0xFF;  // flyx_res_pass_plan::out_object_host_tier: left as it was, nothing reported

}  // namespace

// One publish, step by step.  Everything the commit needs is allocated before the backend is called, so a successful
// call commits without throwing.
class PlanAllocator::Publish {
 public:
  Publish(PlanAllocator& allocator, const AllocateRequest& req, const BindAsk& ask, const CompiledEntry& entry,
          PreparedExecution& out)
      : a_(allocator), req_(req), p_(*req.plan), ask_(ask), entry_(entry), out_(out), decode_(p_.phase == 1) {}

  // `live_device`: the device budget entry was checked against (0: not checked); `budgets`: a prefill pass's.
  void run(uint64_t live_device, const plan::PrefillBudgets* budgets) {
    stage();
    if (!fill_pass(live_device, budgets)) return;
    // A failed or throwing call leaves the state unknown, never the previous phase.
    struct InvalidateUnlessCommitted {
      PlanAllocator& allocator;
      bool committed = false;
      ~InvalidateUnlessCommitted() {
        if (!committed) allocator.invalidate();
      }
    } guard{a_};
    if (!enter()) return;
    take_live_tiers();
    commit();
    guard.committed = true;
    if (decode_ && a_.on_decode_bound_) a_.on_decode_bound_(pass_.round_graphs, p_.lent_graph_bytes);
  }

 private:
  // The bound state this plan leaves, as the plan has it.
  void stage() {
    weights_ = restrict_weights(entry_.weights, entry_.flat, req_.active_classes_mask);
    layers_same_ = layers_match(a_.active_layers_, p_.layers, /*compare_expert_ids=*/true);
    if (!layers_same_) layers_ = p_.layers;
    for (uint64_t k : entry_.host_read_keys) put_tier(k, /*pinned=*/true);
    for (uint64_t k : entry_.pageable_host_keys) put_tier(k, /*pinned=*/false);
    pool_ = decode_ && !plan::same_bound_pool(a_.decode_pool_, entry_.decode_pool) ? entry_.decode_pool
                                                                                   : a_.decode_pool_;
    if (decode_) residents_ = p_.resident_keys;
    out_.host_read_keys = entry_.host_read_keys;
    if (decode_) a_.active_decode_keys_.reserve(kMaxActiveDecodeKeys);
  }

  void put_tier(uint64_t key, bool pinned) {
    put(&pinned_, key, pinned);
    if (a_.has_fixed_host_tiers_) put(&pageable_, key, !pinned);
  }

  bool fill_pass(uint64_t live_device, const plan::PrefillBudgets* budgets) {
    pass_ = *entry_.flat.c_pass();
    pass_.session_id = ask_.mr.session_id;
    pass_.out_active_classes_mask = &classes_;
    fill_experts();
    // The limit the layout was placed under, from the live budget when this pass queried one: with the decode room, so
    // a layout this prepare accepted is never refused by the backend's admission, which also caps it by its own live
    // free.
    pass_.device_budget_bytes = device_limit(req_, live_device, ask_.room);
    // The expert stage is acquired after publication. Optional pool retention cannot spend its reservation.
    if (const uint64_t stage = entry_.peaks.pageable_stage_bytes; pass_.device_budget_bytes && stage) {
      if (stage >= pass_.device_budget_bytes) {
        out_.failure = PrepareFailure::rejected;
        out_.error = "PlanAllocator::prepare: pageable expert stage leaves no room for the device pool";
        return false;
      }
      pass_.device_budget_bytes -= stage;
    }
    // The pinned room another plan of the session needs past this one's (a long prompt's host copies and stage ring
    // through the decode after it) stays mapped while this plan's budgets hold it: its pinned peak says so, and the
    // backend keeps what the published peak names.
    if (decode_) budgets = req_.decode_budgets ? &*req_.decode_budgets : nullptr;
    out_.kept_pinned_bytes =
        plan::kept_pinned_bytes(entry_.peaks.host_peak_bytes, entry_.peaks.private_pageable_bytes,
                                a_.session_pinned_peak_bytes_, budgets ? *budgets : plan::PrefillBudgets{});
    pass_.pinned_peak_bytes += out_.kept_pinned_bytes;
    tiers_.assign(pass_.n_objects, kNoTier);
    pass_.out_object_host_tier = tiers_.empty() ? nullptr : tiers_.data();
    return true;
  }

  // A return from prefill may leave holes in the cache. Project the solve's permissions onto the
  // objects actually bound here. A slot that changed ownership cannot give up its only copy.
  void fill_experts() {
    if (!a_.active_valid_ || a_.active_phase_ != 0 || !decode_ || !req_.expert_cache || p_.demand_fill_keys.empty())
      return;
    fill_.assign(pass_.n_objects, FLYX_EXPERT_EAGER);
    for (size_t i = 0; i < fill_.size(); ++i) {
      const auto& o = pass_.objects[i];
      if (o.resident && !o.release_source_on_move && p_.demand_fill_keys.contains(o.key))
        fill_[i] = FLYX_EXPERT_ON_DEMAND;
    }
    pass_.expert_fill = fill_.data();
  }

  bool enter() {
    const int rc = decode_ ? req_.api->enter_decode(req_.bmodel, &pass_) : req_.api->enter_prefill(req_.bmodel, &pass_);
    if (rc == 0) {
      a_.expert_cache_live_layers_.clear();
      if (decode_ && req_.expert_cache)
        for (const flyx_expert_cache_layer& l : expert_cache_layers(*req_.api, req_.bmodel))
          if (l.live) a_.expert_cache_live_layers_.push_back(l.layer);
      return true;
    }
    // If the backend reclaimed pinned weights on OOM and reported updated live host tiers, reconcile
    // host_pageable_keys_ so a retry immediately plans against the true post-reclaim host layout.
    reconcile_host_tiers(/*promote_host_read=*/false);
    commit_tiers();
    out_.backend_rc = rc;
    out_.failure = rc == FLYX_ERR_OOM        ? PrepareFailure::backend_oom
                   : rc == FLYX_ERR_HOST_OOM ? PrepareFailure::backend_host_oom
                                             : PrepareFailure::backend_unknown;
    const char* why = req_.api->last_error ? req_.api->last_error() : "resource publish failed";
    out_.error = std::string("PlanAllocator::prepare ") + (decode_ ? "enter_decode" : "enter_prefill") +
                 " failed: " + (why ? why : "unknown error");
    return false;
  }

  // The weights' host tiers the backend reported (0 = pinned, 1 = pageable, 2 = no host backing, kNoTier = unreported)
  // in place of the plan's.  `promote_host_read`: true on a successful publish (adds live-pinned host_read weights to
  // the pinned keys); false on a failed one (records only demotions).
  void reconcile_host_tiers(bool promote_host_read) {
    pinned_ = a_.session_pinned_keys_;
    pageable_ = a_.host_pageable_keys_;
    for (size_t i = 0; i < std::min(entry_.flat.objects.size(), tiers_.size()); ++i) {
      if (tiers_[i] > 1u) continue;  // no host backing: a single-copy GPU resident keeps its seeded spill tier
      const flyx_res_object& o = entry_.flat.objects[i];
      if (!is_weight_object_kind(static_cast<interfaces::ObjectKind>(o.kind))) continue;
      const bool pageable = tiers_[i] == 1u;
      if (a_.has_fixed_host_tiers_) put(&pageable_, o.key, pageable);
      if (pageable) pinned_.erase(o.key);
      else if (promote_host_read && o.keep == FLYX_RES_KEEP_HOST_READ) pinned_.insert(o.key);
    }
  }

  // Unreported tiers retain the planned placement. Vacant slots still need to leave the physical resident set.
  void take_live_tiers() {
    const bool reported = std::any_of(tiers_.begin(), tiers_.end(), [](uint8_t v) { return v != kNoTier; });
    if (weights_ && (reported || !fill_.empty()))
      weights_ = resident_weights(entry_.flat, weights_->known_classes_mask, a_.active_weights_, weights_, tiers_,
                                  fill_);
    if (!reported) return;
    if (decode_) reconcile_pool();
    reconcile_host_tiers(/*promote_host_read=*/true);
  }

  // The bound layout's single_copy says whether moving a resident off the device must copy it back (no host copy
  // left). The flat plan carries core's intent (release_source_on_move); the backend may keep a host mirror anyway
  // (its dual-copy pool prefix) or hold no host copy of an object the intent left dual, so the live tier decides.
  void reconcile_pool() {
    std::shared_ptr<DecodePool> live;
    ObjectsByKey by_key(entry_.flat.objects);
    for (size_t i = 0; i < pool_->slots.size(); ++i) {
      const DecodePool::Slot& s = pool_->slots[i];
      const int id = by_key.find(s.key, s.object);
      if (id < 0 || tiers_[size_t(id)] > 2u) continue;
      const bool dual = tiers_[size_t(id)] <= 1u;
      if (s.dual_copy == dual) continue;
      if (!live) live = std::make_shared<DecodePool>(*pool_);
      live->slots[i].dual_copy = dual;
    }
    if (!live) return;
    live->seal();
    pool_ = plan::same_bound_pool(a_.decode_pool_, live) ? a_.decode_pool_ : std::move(live);
  }

  void commit_tiers() noexcept {
    if (!(pinned_ == a_.session_pinned_keys_ && pageable_ == a_.host_pageable_keys_)) a_.mark_inputs_changed();
    a_.session_pinned_keys_.swap(pinned_);
    a_.host_pageable_keys_.swap(pageable_);
  }

  // Allocates nothing.
  void commit() {
    const bool pool_same = a_.decode_pool_ == pool_;
    commit_tiers();
    uint64_t resident_hash = 0;
    if (decode_) {
      a_.last_decode_resident_keys_.swap(residents_);
      resident_hash = a_.last_decode_resident_keys_.hash();
      a_.decode_pool_.swap(pool_);
    }
    // The backend's own active classes bound what is known.
    if (weights_ && (weights_->known_classes_mask & ~classes_) != 0) weights_.reset();
    ActiveEntry bound{entry_.pos_invariant ? any_position(ask_.key) : ask_.key, entry_.layout_hash, entry_.padded_need,
                      resident_hash};
    // The inputs this publish itself changed (its host_read keys now pinned) are the bound plan's own: compiling the
    // same request again would bind the same tiers, so the bound key carries the post-publish version.
    bound.key.inputs_version = a_.inputs_version_;
    bound.key.decode_pool_hash = decode_ ? 0 : a_.decode_pool_hash();
    bind_session(bound, pool_same);
    a_.active_valid_ = true;
    a_.active_ = bound;
    a_.active_phase_ = p_.phase;
    if (decode_) {
      a_.active_kv_indexed_ = p_.kv_indexed;
      a_.decode_ring_.store(p_.decode_ring_bytes > 0, std::memory_order_relaxed);
    } else {
      a_.stage_ring_bytes_ = entry_.peaks.stage_ring_bytes;
    }
    a_.active_recheck_ = !decode_;
    a_.active_peaks_ = entry_.peaks;  // scalars: no allocation
    a_.session_pinned_peak_bytes_ = std::max(a_.session_pinned_peak_bytes_, entry_.peaks.host_peak_bytes);
    if (!layers_same_) a_.active_layers_.swap(layers_);
    a_.active_weights_ = std::move(weights_);
    ++a_.epoch_;
    out_.out_active_classes_mask = classes_;
    out_.ok = true;
  }

  // `bound` among the sessions bound onto the decode layout.  Session-scoped K/V keys make a layout's hash differ
  // across concurrent sessions even when the shared decode weights layout is identical: earlier sessions' entries stay
  // whenever the shared decode pool, active weights, layer residency, and compile options did not change
  // (PagedRuntime::load_plan keeps other sessions' K/V mapped).
  void bind_session(const ActiveEntry& bound, bool pool_same) {
    std::vector<ActiveEntry>& sessions = a_.active_decode_keys_;
    const bool keep = decode_ && a_.active_valid_ && a_.active_phase_ == 1 && pool_same &&
                      a_.active_.key.same_decode_base(bound.key) &&
                      plan::same_weight_layout(a_.active_weights_, weights_) &&
                      (layers_same_ || layers_match(a_.active_layers_, layers_, /*compare_expert_ids=*/false));
    if (!keep) sessions.clear();
    if (!decode_) return;
    std::erase_if(sessions, [&](const ActiveEntry& e) { return e.key.session_id == bound.key.session_id; });
    if (sessions.size() >= kMaxActiveDecodeKeys) sessions.erase(sessions.begin());
    sessions.push_back(bound);
  }

  static constexpr size_t kMaxActiveDecodeKeys = 64;

  PlanAllocator& a_;
  const AllocateRequest& req_;
  const plan::UnifiedPlan& p_;
  const BindAsk& ask_;
  const CompiledEntry& entry_;
  PreparedExecution& out_;
  const bool decode_;

  flyx_res_pass_plan pass_{};
  uint32_t classes_ = req_.active_classes_mask;  // the backend's active classes, once it is called
  std::vector<uint8_t> fill_;                    // FLYX_EXPERT_* by object; empty: every slot is filled by the publish
  std::vector<uint8_t> tiers_;                   // the live host tier by object, once the backend is called

  WeightLayout weights_;
  bool layers_same_ = false;
  std::vector<plan::LayerResidency2D> layers_;  // unless layers_same_
  plan::KeySet pinned_ = a_.session_pinned_keys_, pageable_ = a_.host_pageable_keys_;
  std::shared_ptr<const DecodePool> pool_;
  plan::KeySet residents_;  // a decode plan's
};

void PlanAllocator::publish(const AllocateRequest& req, const BindAsk& ask, const CompiledEntry& entry,
                            uint64_t live_device, const plan::PrefillBudgets* budgets, PreparedExecution& out) {
  Publish(*this, req, ask, entry, out).run(live_device, budgets);
}

}  // namespace flyx::exec
