// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prompt on the decode layout.  A pass of one width (StayPass) is placed as that layout is (StayVariant::place),
// gives up residents until it fits and its arena leaves the decode pool alone (StayVariant::trim), and is quoted.
// Where it reads cold experts in place, the plan that streams them instead is made too, and the two compared.
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/plan/decode_round_cost.h"
#include "core/plan/expert_heat.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"
#include "core/plan/residency_candidate.h"
#include "core/plan/sort_value.h"
#include "core/plan/stream_arena.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;

Keep stay_home_weight_keep(Keep home, ObjectKind kind, bool pageable, int pass_rows, bool stream_cold_experts) {
  if (home == Keep::resident) return Keep::resident;
  const bool streams = pass_rows > FLYX_MAX_ROWS &&
                       (kind == ObjectKind::dense_weights || (stream_cold_experts && kind == ObjectKind::expert_group));
  if (home == Keep::host_read && !pageable && !streams) return Keep::host_read;
  return Keep::streamed;
}

namespace {

// The decode layout's placement as another manifest asks for it: by object where both hold the same one at the same
// place, else by key.
class HomePlaces {
 public:
  explicit HomePlaces(const UnifiedPlan& home) : home_(home), wp_(home.walk_plan), m_(home.manifest.get()) {}

  Keep keep(const ResourceObject& o) const {
    return twin(o) && size_t(o.id) < wp_.keep.size() ? wp_.keep[size_t(o.id)] : keep(object_key_of(o));
  }
  Keep keep(uint64_t key) const {
    return home_.resident_keys.count(key)    ? Keep::resident
           : home_.host_read_keys.count(key) ? Keep::host_read
                                             : Keep::streamed;
  }
  bool pageable(const ResourceObject& o) {
    if (twin(o) && size_t(o.id) < wp_.keep.size()) return host_copy_pageable(wp_, size_t(o.id));
    if (!m_) return false;
    if (!pageable_) {
      pageable_.emplace();
      for (const ResourceObject& h : m_->objects)
        if (host_copy_pageable(wp_, size_t(h.id))) pageable_->insert(object_key_of(h));
    }
    return pageable_->count(object_key_of(o)) != 0;
  }
  bool states_ownership() const { return m_ && !wp_.ownership.empty(); }
  // Whether it keeps a host copy beside a weight it holds on the device.
  bool mirrors(const ResourceObject& o) {
    const auto mirrored = [&](size_t id) {
      return id < wp_.ownership.size() && wp_.ownership[id] == OwnershipPolicy::keep_host_for_streaming;
    };
    if (twin(o) && size_t(o.id) < wp_.ownership.size()) return mirrored(size_t(o.id));
    if (!mirrored_) {
      mirrored_.emplace();
      for (const ResourceObject& h : m_->objects)
        if (mirrored(size_t(h.id)) && is_weight_object_kind(h.kind)) mirrored_->insert(object_key_of(h));
    }
    return mirrored_->count(object_key_of(o)) != 0;
  }

 private:
  bool twin(const ResourceObject& o) const {
    const size_t id = size_t(o.id);
    return m_ && id < m_->objects.size() && m_->objects[id].id == o.id &&
           object_key_of(m_->objects[id]) == object_key_of(o);
  }

  const UnifiedPlan& home_;
  const WalkPlan& wp_;
  const ResourceManifest* m_;
  std::optional<KeySet> pageable_;                         // by key, built where an object has no twin
  std::optional<std::unordered_set<uint64_t>> mirrored_;  // likewise
};

// One width of the prompt's passes on the decode layout: what its variants share.
struct StayPass {
  StayPass(const PrefillTask& task, const HomePool& home_pool, int pass_rows, const PrefillBudgets& shape_budgets,
           const ManifestRequest& manifest_request, std::shared_ptr<const ResourceManifest> built)
      : t(task),
        pool(home_pool),
        rows(pass_rows),
        request(manifest_request),
        manifest(std::move(built)),
        m(*manifest),
        index(m),
        options(state_walk_options(t.req.state, 0, shape_budgets.carried_prefill_bytes)),
        budgets(shape_budgets),
        granule(options.held_granule_bytes ? options.held_granule_bytes : kLegacyVmmGranuleBytes),
        home(t.home),
        shares(m, t.req.expert_heat) {
    budgets.device_bytes = min_device_budget(budgets.device_bytes, t.req.state.decode_budgets);
  }

  bool fits_device(const WalkResult& r) const {
    return r.valid && (budgets.device_bytes == 0 || walk_held_vram(r) <= budgets.device_bytes);
  }
  bool fits(const WalkResult& r) const { return fits_device(r) && budgets.pinned_cap().holds(r.host_peak_bytes); }

  // The home pool with this pass's object in each slot; -1: a weight only the decode reads (a drafter's).
  const PoolLayout& home_slots() {
    if (!home_slots_) {
      home_slots_ = pool.taken();
      const std::unordered_map<uint64_t, size_t> by_key = weight_index_by_key(m);
      for (PoolSlotLayout& s : home_slots_->slots) {
        if (s.object_id < 0) continue;
        const auto it = by_key.find(object_key_of(pool.manifest()->objects[size_t(s.object_id)]));
        s.object_id = it == by_key.end() ? -1 : int(it->second);
      }
    }
    return *home_slots_;
  }

  const PrefillTask& t;
  const HomePool& pool;
  const int rows;
  const ManifestRequest request;
  const std::shared_ptr<const ResourceManifest> manifest;
  const ResourceManifest& m;
  const WalkIndex index;
  const WalkOptions options;
  PrefillBudgets budgets;
  const uint64_t granule;
  HomePlaces home;
  const ExpertGroupShares shares;

 private:
  std::optional<PoolLayout> home_slots_;
};

// The residents a pass may give up, the least worth its place first: expert groups before dense layers; of either those
// that leave cheapest (a pinned host copy beside them, then none, then a pageable one: a copy through the CPU and a
// stage ring), then those read least a byte.
class TrimQueue {
 public:
  TrimQueue(const StayPass& p, const WalkPlan& wp) : m_(p.m) {
    // The visits of a layer, by its dense weights' uses.
    std::map<int, int> visits;
    for (const ResourceStep& st : m_.steps)
      for (const auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= m_.objects.size()) continue;
        const ResourceObject& o = m_.objects[size_t(u.object)];
        if (o.owner.kind == OwnerKind::layer && o.kind == ObjectKind::dense_weights) visits[o.owner.index] += 1;
      }
    const std::vector<uint8_t> sources = p.t.moves.codes(m_);
    leaving_.assign(m_.objects.size(), 0);
    density_.resize(m_.objects.size());
    for (const ResourceObject& o : m_.objects) {
      const size_t id = size_t(o.id);
      if (wp.keep[id] != Keep::resident || o.bytes == 0) continue;
      if (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::dense_weights) continue;
      ids_.push_back(o.id);
      if (host_copy_pageable(wp, id)) leaving_[id] = 2;
      else if (id < sources.size() && sources[id] == kMoveInDeviceOnly) leaving_[id] = 1;
      const double reads = std::max(1, visits[o.owner.index]);
      const double share = o.kind == ObjectKind::expert_group ? p.shares.share(o) : 1.0;
      density_[id] = sort_value(reads * share * double(1ull << 30) / double(std::max<uint64_t>(o.bytes, 1)));
    }
    std::make_heap(ids_.begin(), ids_.end(), later());  // only the prefix that leaves is ever put in order
  }

  bool empty() const { return ids_.empty(); }
  // What giving up `ids` costs, in the queue's terms: the bytes of each class of residents, the last to leave first.
  std::array<uint64_t, 6> cost(const std::vector<size_t>& ids) const {
    std::array<uint64_t, 6> bytes{};
    for (const size_t id : ids) {
      const ResourceObject& o = m_.objects[id];
      bytes[size_t((o.kind == ObjectKind::expert_group ? 5 : 2) - leaving_[id])] += o.bytes;
    }
    return bytes;
  }
  const ResourceObject& front() const { return m_.objects[size_t(ids_.front())]; }
  size_t pop() {
    std::pop_heap(ids_.begin(), ids_.end(), later());
    const size_t id = size_t(ids_.back());
    ids_.pop_back();
    return id;
  }

 private:
  bool leaves_before(int a, int b) const {
    const ResourceObject& oa = m_.objects[size_t(a)];
    const ResourceObject& ob = m_.objects[size_t(b)];
    const bool a_expert = oa.kind == ObjectKind::expert_group, b_expert = ob.kind == ObjectKind::expert_group;
    if (a_expert != b_expert) return a_expert;
    if (leaving_[size_t(a)] != leaving_[size_t(b)]) return leaving_[size_t(a)] < leaving_[size_t(b)];
    if (density_[size_t(a)] != density_[size_t(b)]) return density_[size_t(a)] < density_[size_t(b)];
    if (oa.expert_first != ob.expert_first) return oa.expert_first > ob.expert_first;
    if (oa.owner.index != ob.owner.index) return oa.owner.index > ob.owner.index;
    return a > b;
  }
  struct Later {  // a heap's order: its front leaves first
    const TrimQueue* queue;
    bool operator()(int b, int a) const { return queue->leaves_before(a, b); }
  };
  Later later() const { return {this}; }

  const ResourceManifest& m_;
  std::vector<int> ids_;
  std::vector<uint8_t> leaving_;  // by object: what its way out costs (0: nothing)
  std::vector<float> density_;    // by object
};

// The bytes the packed residents of a plan take in the pool: each at the slot alignment but the last, which nothing
// follows.
class PackedResidents {
 public:
  PackedResidents(const StayPass& p, const WalkPlan& wp)
      : m_(p.m), wp_(wp), mask_(p.options.stream_arena_kind_mask) {
    for (size_t id = 0; id < m_.objects.size(); ++id) {
      if (!holds(id)) continue;
      bytes_ += align_pool_slot(m_.objects[id].bytes);
      end_ = id + 1;
    }
  }
  // Before the plan gives up `id`.
  void remove(size_t id) {
    if (holds(id)) bytes_ -= align_pool_slot(m_.objects[id].bytes);
  }
  uint64_t bytes() {
    while (end_ && !holds(end_ - 1)) --end_;
    const uint64_t last = end_ ? m_.objects[end_ - 1].bytes : 0;
    return bytes_ - (align_pool_slot(last) - last);
  }

 private:
  bool holds(size_t id) const { return in_packed_pool(wp_, m_.objects[id], mask_); }

  const ResourceManifest& m_;
  const WalkPlan& wp_;
  const uint32_t mask_;
  uint64_t bytes_ = 0;
  size_t end_ = 0;
};

// A plan of the pass: cold experts read in place where the decode reads them so, or streamed.
class StayVariant {
 public:
  StayVariant(StayPass& pass, bool stream_cold_experts) : p_(pass), stream_cold_experts_(stream_cold_experts) {}

  // Whether it has a plan with a feasible quote, then in `answer`.
  bool solve(bool may_trim, int read_embedding = -1) {
    place();
    if (read_embedding >= 0) {
      evict(size_t(read_embedding), /*must_stream=*/false);
      resident_bytes_ -= p_.m.objects[size_t(read_embedding)].bytes;
    }
    wr_ = walk(p_.index, wp_, p_.options);
    trimmed_ = may_trim && resident_bytes_ > 0 && (!p_.fits(wr_) || arena_moves_home(ceiling()));
    if (trimmed_ && !trim()) return false;
    if (!p_.fits(wr_)) return false;
    keep_home_mirrors();
    return price();
  }

  bool reads_experts_in_place() const { return reads_experts_in_place_; }

  // Only a table the bound layout actually mirrors in pinned RAM can leave without a copy. A tied head reads the
  // whole table (as does a use with no in-place count), so giving it up cannot save a full sweep.
  int mirrored_embedding() const {
    if (!trimmed_ || !p_.t.req.state.host_tiers_fixed || !p_.home.states_ownership()) return -1;
    const WalkPlan& plan = answer.plan.walk_plan;
    const HardwareSpeeds& speeds = *p_.t.req.speeds;
    for (const ResourceObject& o : p_.m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind != ObjectKind::embed_weights || plan.keep[id] != Keep::resident || !p_.home.mirrors(o) ||
          !p_.index.whole_weight(id) || p_.index.in_place_bytes(id) >= o.bytes ||
          !reads_embedding_in_place(p_.index, id, host_copy_pageable(plan, id), speeds.pcie_h2d_bytes_per_ms,
                                    speeds.host_read_bytes_per_ms))
        continue;
      const auto uses = p_.index.whole_in_place(id);
      if (std::find(uses.begin(), uses.end(), 0) == uses.end() && p_.t.moves.codes(p_.m)[id] == kMoveInDeviceCopy)
        return o.id;
    }
    return -1;
  }

  PrefillAnswer answer;

 private:
  void place() {
    const size_t count = p_.m.objects.size();
    wp_ = floor_plan(p_.m);
    wp_.pull_ahead = 1;
    wp_.stage_ahead = 0;
    wp_.host_pageable.assign(count, 0);
    wp_.ownership.assign(count, OwnershipPolicy::keep_host_for_streaming);
    for (const ResourceObject& o : p_.m.objects) {
      if (is_weight_object_kind(o.kind)) place_weight(o);
      else place_state(o);
    }
  }

  void place_weight(const ResourceObject& o) {
    const size_t id = size_t(o.id);
    const bool pageable = p_.t.req.state.pageable_weight(object_key_of(o)) || p_.home.pageable(o);
    const Keep keep = stay_home_weight_keep(p_.home.keep(o), o.kind, pageable, p_.rows, stream_cold_experts_);
    wp_.keep[id] = keep;
    if (keep != Keep::streamed) wp_.ownership[id] = OwnershipPolicy::single_copy;
    if (keep == Keep::resident) resident_bytes_ += o.bytes;
    if (keep == Keep::host_read && o.kind == ObjectKind::expert_group) reads_experts_in_place_ = true;
    if (pageable && keep != Keep::host_read) wp_.host_pageable[id] = 1;
    if (pageable && keep == Keep::streamed) wp_.stage_ahead = 2;
  }

  void place_state(const ResourceObject& o) {
    const size_t id = size_t(o.id);
    if (always_resident(o.kind, o.owner.kind)) {
      wp_.keep[id] = Keep::resident;
    } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
      wp_.keep[id] =
          p_.home.keep(p_.t.borrowed_from ? decode_placement_key(o, *p_.t.borrowed_from) : object_key_of(o));
    } else {
      wp_.keep[id] = o.kind == ObjectKind::graph      ? Keep::resident
                     : o.kind == ObjectKind::kv_draft ? Keep::lent
                                                      : Keep::streamed;
      return;
    }
    if (wp_.keep[id] != Keep::streamed) wp_.ownership[id] = OwnershipPolicy::single_copy;
  }

  uint64_t ceiling() const {
    return packed_pool_ceiling(p_.m, wp_, wr_, p_.budgets.device_bytes, p_.options.stream_arena_kind_mask,
                               p_.options.held_granule_bytes);
  }

  // Whether the arena has no place in a pool that ends at `ceiling` but where the decode keeps weights this plan keeps
  // too: publishing it then repacks the pool.
  bool arena_moves_home(uint64_t ceiling) {
    if (!p_.pool.taken().valid || p_.pool.taken().slots.empty() || !wr_.valid || wr_.stream_arena_bytes == 0)
      return false;
    const uint64_t end = p_.pool.end_bytes();
    if (!ceiling || (end <= ceiling && ceiling - end >= wr_.stream_arena_bytes)) return false;  // room above them all
    const PoolLayout& home = p_.home_slots();
    std::vector<uint8_t> kept(p_.m.objects.size(), 0);
    for (const PoolSlotLayout& s : home.slots)
      if (s.object_id >= 0) kept[size_t(s.object_id)] = wp_.keep[size_t(s.object_id)] == Keep::resident;
    return !prefill_arena_keeps_slots(home, kept, wr_.stream_arena_bytes, ceiling);
  }

  // Takes a resident off the device: read in place where the pass may, else streamed.
  void evict(size_t id, bool must_stream) {
    const ResourceObject& o = p_.m.objects[id];
    gone_.push_back(id);
    const bool pageable = host_copy_pageable(wp_, id);
    const Keep keep = must_stream ? Keep::streamed
                                  : stay_home_weight_keep(Keep::host_read, o.kind, pageable, p_.rows,
                                                          stream_cold_experts_);
    wp_.keep[id] = keep;
    wp_.ownership[id] =
        keep == Keep::streamed ? OwnershipPolicy::keep_host_for_streaming : OwnershipPolicy::single_copy;
    if (keep != Keep::streamed && o.kind == ObjectKind::expert_group) reads_experts_in_place_ = true;
    if (pageable) wp_.stage_ahead = 2;
  }

  // The decode layout packs residents right up to its budget: gives up the fewest, the least worth keeping, that make
  // room for the pass's workspace and rows, then those the arena needs gone to leave the decode's other slots in place.
  bool trim() {
    const WalkPlan placed = wp_;
    TrimQueue queue(p_, wp_);
    if (!p_.fits(wr_) && !trim_to_device(&queue)) return false;
    if (p_.fits(wr_) && arena_moves_home(ceiling())) {
      const uint64_t arena = wr_.stream_arena_bytes, top = ceiling();
      trim_dense_layers(&queue);
      take_one_stretch(placed, queue, arena, top);
    }
    clear_low_slots();
    return true;
  }

  // With G the granule, A the arena and R the packed residents, the walk charges ceil((A + R) / G) * G: the bytes to
  // free are (A + R) - floor((budget - the rest) / G) * G, taken as one prefix of the queue.
  bool trim_to_device(TrimQueue* queue) {
    const uint64_t device = p_.budgets.device_bytes, g = p_.granule;
    if (!wr_.valid || !device || p_.fits_device(wr_)) return false;  // not the device that refuses it
    PackedResidents packed(p_, wp_);
    while (!p_.fits_device(wr_)) {
      const uint64_t pool = wr_.stream_arena_bytes + packed.bytes();
      const uint64_t charge = (pool / g + (pool % g != 0)) * g;
      if (charge > wr_.held_peak_bytes || wr_.held_peak_bytes - charge > device) return false;
      const uint64_t limit = ((device - (wr_.held_peak_bytes - charge)) / g) * g;
      if (pool <= limit) return false;
      while (wr_.stream_arena_bytes + packed.bytes() > limit) {
        if (queue->empty()) return false;
        const size_t id = queue->pop();
        packed.remove(id);
        evict(id, /*must_stream=*/false);
      }
      // What now streams can grow the arena: the next turn takes only what that adds.
      wr_ = walk(p_.index, wp_, p_.options);
      if (!wr_.valid) return false;
    }
    return true;
  }

  // Dense layers sit right above the drafter and the head in the decode pool, the highest layer lowest: in the queue's
  // order they free the bottom of the pool, which the arena and the slots it reaches then take.  One the pass no longer
  // fits without (read in place, past the pinned budget) is taken back.
  void trim_dense_layers(TrimQueue* queue) {
    while (!queue->empty() && queue->front().kind == ObjectKind::dense_weights && p_.fits(wr_) &&
           arena_moves_home(ceiling())) {
      WalkPlan before = wp_;
      evict(queue->pop(), /*must_stream=*/false);
      WalkResult trimmed = walk(p_.index, wp_, p_.options);
      if (!p_.fits(trimmed)) {
        wp_ = std::move(before);
        gone_.pop_back();
        return;
      }
      wr_ = std::move(trimmed);
    }
  }

  // The other way to a place for the arena: of the layout as it was placed, the one stretch of the decode's pool whose
  // dense layers leave cheapest, those next to the room above the pool, say.  Taken where it costs less than what the
  // queue gave up, or where that made no place.
  void take_one_stretch(const WalkPlan& placed, const TrimQueue& queue, uint64_t arena, uint64_t top) {
    const bool has_place = !arena_moves_home(ceiling());
    WalkPlan queue_plan = std::exchange(wp_, placed);
    WalkResult queue_walk = wr_;
    std::vector<size_t> queue_gone = std::exchange(gone_, {});
    for (;;) {
      const std::vector<size_t> layers = cheapest_stretch(queue, arena, top);
      if (layers.empty() || (has_place && queue.cost(layers) >= queue.cost(queue_gone))) break;
      for (const size_t id : layers) evict(id, /*must_stream=*/false);
      wr_ = walk(p_.index, wp_, p_.options);
      if (!p_.fits(wr_)) break;
      if (!arena_moves_home(ceiling())) return;
      if (wr_.stream_arena_bytes <= arena) break;
      arena = wr_.stream_arena_bytes;  // what streams now needs more: another stretch, of all the layers again
      wp_ = placed;
      gone_.clear();
    }
    wp_ = std::move(queue_plan);
    wr_ = std::move(queue_walk);
    gone_ = std::move(queue_gone);
  }

  // The dense layers in the stretch of the decode's pool, up to `top`, that holds `arena` bytes once they are gone and
  // whose layers leave cheapest; none where each such stretch holds something else the plan keeps.
  std::vector<size_t> cheapest_stretch(const TrimQueue& queue, uint64_t arena, uint64_t top) {
    const std::vector<PoolSlotLayout>& slots = p_.home_slots().slots;
    std::vector<size_t> best;
    uint64_t from = 0;
    for (size_t first = 0; first <= slots.size(); ++first) {
      std::vector<size_t> layers;
      for (size_t next = first;; ++next) {
        const uint64_t to = next < slots.size() ? slots[next].offset : top;
        if (to >= from && to - from >= arena) {
          if (best.empty() || queue.cost(layers) < queue.cost(best)) best = std::move(layers);
          break;
        }
        if (next == slots.size() || slots[next].object_id < 0) break;
        const size_t id = size_t(slots[next].object_id);
        if (wp_.keep[id] != Keep::resident) continue;
        if (p_.m.objects[id].kind != ObjectKind::dense_weights) break;
        layers.push_back(id);
      }
      if (first < slots.size()) from = align_pool_slot(slots[first].offset + slots[first].bytes);
    }
    return best;
  }

  // Where the arena still reaches kept slots (the head at offset 0, the lowest layers), gives those up from the bottom
  // until it reaches none, or none at all where that never comes.  Several slots a walk: a pool of experts has
  // thousands.
  void clear_low_slots() {
    if (!p_.fits(wr_) || !arena_moves_home(ceiling())) return;
    const WalkPlan plan_before = wp_;
    const WalkResult walk_before = wr_;
    const std::vector<PoolSlotLayout>& slots = p_.home_slots().slots;
    for (size_t next = 0; next < slots.size() && slots[next].offset < wr_.stream_arena_bytes;) {
      if (!evict_reached_slots(&next)) break;
      WalkResult trimmed = walk(p_.index, wp_, p_.options);
      if (!p_.fits(trimmed)) break;
      wr_ = std::move(trimmed);
      if (!arena_moves_home(ceiling())) return;
    }
    wp_ = plan_before;
    wr_ = walk_before;
  }

  // Evicts the home pool's slots from *next on that the arena of the last walk reaches, until it would reach no kept
  // one; whether any was evicted.
  bool evict_reached_slots(size_t* next) {
    const std::vector<PoolSlotLayout>& slots = p_.home_slots().slots;
    const uint64_t arena = wr_.stream_arena_bytes, end = ceiling();
    const uint64_t step = std::max<uint64_t>(p_.granule, arena / 16u);  // bytes evicted between two looks
    uint64_t unseen = 0;
    bool any = false;
    while (*next < slots.size() && slots[*next].offset < arena) {
      const size_t slot = (*next)++;
      if (slots[slot].object_id < 0) continue;
      const size_t id = size_t(slots[slot].object_id);
      if (wp_.keep[id] != Keep::resident) continue;
      const uint8_t source = p_.pool.source_of(p_.pool.taken().slots[slot].object_id);
      evict(id, /*must_stream=*/host_copy_pageable(wp_, id) || source == kMoveInDeviceOnly);
      any = true;
      unseen += slots[slot].bytes;
      if (unseen < step) continue;
      unseen = 0;
      if (!arena_moves_home(end)) break;
    }
    return any;
  }

  // The host copies the decode layout keeps beside its residents (solve_decode_layout), kept here while the budgets
  // hold them: without them the first prompt would take GiBs of pinned memory down and the decode put them up again.
  void keep_home_mirrors() {
    if (!p_.home.states_ownership() || !p_.t.req.state.host_tiers_fixed) return;
    try_keep_resident_host_mirrors(
        p_.m, p_.index, p_.options, p_.t.req.state, /*reset_moves_off=*/false, /*set_host_tiers=*/false,
        [&](const ResourceObject& o, size_t id, uint64_t, const WalkPlan& trial) {
          return trial.ownership[id] != OwnershipPolicy::keep_host_for_streaming && p_.home.mirrors(o);
        },
        [&](const WalkResult& r) {
          const uint64_t ram = r.host_peak_bytes + r.private_pageable_bytes;
          return p_.fits(r) && (p_.budgets.ram_bytes == 0 || ram <= p_.budgets.ram_bytes);
        },
        &wp_, &wr_);
  }

  // The walk only picked the layout.  Its price is its quote over the passes the work runs, each at its own position
  // and inside its own shape's budgets: one that does not fit makes the width no candidate.
  bool price() {
    const PrefillTask& t = p_.t;
    UnifiedPlan plan = finalize_prefill_plan(
        {t.rows, ManifestOrder::pass_by_pass, 0, p_.rows}, p_.manifest, p_.request, std::move(wp_), std::move(wr_),
        t.req.state.active_classes_mask, t.req.expert_heat, &p_.options, p_.options.carried_prefill_bytes);
    PrefillQuote quote = t.pricer.quote(plan, p_.manifest, &p_.request, &plan.walk_result, &p_.options);
    if (!quote.feasible) return false;
    apply_prefill_quote(&plan, quote);
    answer.private_ram_bytes = plan.walk_result.host_peak_bytes + plan.walk_result.pageable_bytes;
    answer.plan = std::move(plan);
    answer.quote = std::move(quote);
    return true;
  }

  StayPass& p_;
  const bool stream_cold_experts_;
  WalkPlan wp_;
  WalkResult wr_;
  std::vector<size_t> gone_;  // the residents given up
  uint64_t resident_bytes_ = 0;
  bool trimmed_ = false;
  bool reads_experts_in_place_ = false;  // some plan on the way did
};

// Calls fn(pass_rows, step, use, object) for every use of a layer's expert group in every pass of a quote.
template <class Fn>
void for_each_expert_use(const StayPass& p, const PrefillQuote& q, Fn&& fn) {
  const auto pass = [&](int rows) {
    if (rows <= 0) return;
    for (const ResourceStep& st : p.m.steps)
      for (const auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= p.m.objects.size()) continue;
        const ResourceObject& o = p.m.objects[size_t(u.object)];
        if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && u.bytes) fn(rows, st, u, o);
      }
  };
  if (q.passes.empty()) pass(p.rows);
  for (const PrefillPassPrice& pp : q.passes) pass(pp.pass.rows);
}

size_t streamed_expert_pulls(const StayPass& p, const PrefillAnswer& a) {
  const std::vector<Keep>& keep = a.plan.walk_plan.keep;
  size_t pulls = 0;
  for_each_expert_use(p, a.quote, [&](int, const ResourceStep&, const auto& u, const ResourceObject&) {
    pulls += size_t(u.object) < keep.size() && keep[size_t(u.object)] == Keep::streamed;
  });
  return pulls;
}

struct LayerRoutes {
  int top_k = 0;
  int experts = 0;
};
std::unordered_map<int, LayerRoutes> layer_routes(const StayPass& p) {
  std::unordered_map<int, LayerRoutes> layers;
  for (size_t s = 0; s < p.m.steps.size(); ++s)
    for (const auto& u : p.m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= p.m.objects.size()) continue;
      const ResourceObject& o = p.m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
      LayerRoutes& l = layers[o.owner.index];
      l.experts = std::max(l.experts, int(o.expert_first) + (o.expert_count > 0 ? int(o.expert_count) : 1));
      if (l.top_k != 0 || !p.t.req.estimate_step_work) continue;
      const StepWorkEstimate w = p.t.req.estimate_step_work(p.m, int(s), p.rows, p.t.post_ctx);
      if (w.moe_top_k > 0) l.top_k = w.moe_top_k;
      if (w.moe_n_experts > 0) l.experts = std::max(l.experts, w.moe_n_experts);
    }
  for (auto& [layer, l] : layers)
    if (l.top_k <= 0) l.top_k = std::max(1, std::min(8, l.experts));
  return layers;
}

// What a pass of `rows` rows really reads of a group in place, of `use_bytes` a sweep: the experts some row routes to
// (coupon collector, half by the decode's heat and half uniform), each once and again per tile of rows past the second.
double tiled_read_bytes(const ExpertHeatTable* heat, const ResourceObject& o, const LayerRoutes& l, int rows,
                        double use_bytes) {
  constexpr double kTileRows = double(FLYX_MAX_ROWS) / 4.0;
  const int layer = o.owner.index;
  const int count = o.expert_count > 0 ? int(o.expert_count) : 1;
  const double draws = double(rows) * double(l.top_k);
  const double uniform = double(count) / double(l.experts);
  const double share = heat && heat->has_signal(layer)
                           ? 0.5 * heat->heat_share(layer, int(o.expert_first), count, l.experts) + 0.5 * uniform
                           : uniform;
  const double one = std::clamp(share / double(count), 0.0, 1.0);
  const double expected = draws * one;
  const double touched = 1.0 - std::pow(1.0 - one, draws);
  const double rows_if_touched = std::min(double(rows), touched > 1e-12 ? (expected / touched) : 1.0);
  const double sweeps = 1.0 + std::max(0.0, rows_if_touched - 2.0) / kTileRows;
  return use_bytes * touched * sweeps;
}

// What the in-place reads of the pass's experts take past their bill.  The walk bills each group once, at the rate the
// pass reads it, and where the backend states how a layer's passes read (cold_layer_caps: they gather the routed
// experts onto the device once, or read in place at a measured pass rate) that stands.  Elsewhere every touched expert
// is taken to be read once per tile of rows.
double unbilled_read_bytes(const StayPass& p, const PrefillAnswer& in_place) {
  const HardwareSpeeds& speeds = *p.t.req.speeds;
  const std::vector<Keep>& keep = in_place.plan.walk_plan.keep;
  const std::unordered_map<int, LayerRoutes> layers = layer_routes(p);
  double bytes = 0.0;
  for_each_expert_use(p, in_place.quote, [&](int rows, const ResourceStep& st, const auto& u, const ResourceObject& o) {
    const size_t layer = size_t(st.physical_layer);
    const bool stated = st.physical_layer >= 0 && layer < speeds.cold_layer_caps.size() &&
                        (speeds.pass_host_read_bytes_per_ms > 0.0 ||
                         (speeds.cold_layer_caps[layer] & FLYX_COLD_CAP_PASS_GATHER) != 0);
    if (stated || size_t(u.object) >= keep.size() || keep[size_t(u.object)] != Keep::host_read) return;
    const auto l = layers.find(o.owner.index);
    if (l == layers.end() || l->second.experts <= 0) return;
    const double billed = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
    bytes += tiled_read_bytes(p.t.req.expert_heat, o, l->second, rows, double(u.bytes)) - billed;
  });
  return bytes;
}

// A quote with what it does not bill: the reads above, and each streamed group's launches.
PrefillQuoteKeys stay_keys(const StayPass& p, const PrefillAnswer& a, bool stream_cold_experts) {
  constexpr double kPullOps = 4.0;  // a slot's wait, the copy, its record, the compute's wait
  const HardwareSpeeds& speeds = *p.t.req.speeds;
  const double pull_ms = kPullOps * std::max(0.0, speeds.gpu_launch_overhead_ms);
  const double read_rate = std::max(speeds.mapped_read_bytes_per_ms(), 1.0);
  PrefillQuoteKeys keys = a.quote.keys;
  if (!stream_cold_experts) keys.total_ms = std::max(0.0, keys.total_ms + unbilled_read_bytes(p, a) / read_rate);
  keys.total_ms += double(streamed_expert_pulls(p, a)) * pull_ms;
  return keys;
}

}  // namespace

bool StayHome::try_width(int pass_rows, bool may_trim) {
  // Its own shape's budgets: a width without them is no candidate.
  const std::optional<PrefillBudgets> budgets = t_.budgets_of({t_.rows, ManifestOrder::pass_by_pass, 0, pass_rows});
  if (!budgets) return false;
  if (const size_t most = t_.req.prefill_policy.max_stay_passes; most && size_t((t_.rows - 1) / pass_rows) >= most)
    return false;
  const ManifestRequest request = t_.manifest_request(pass_rows, ManifestOrder::pass_by_pass, 0, pass_rows);
  std::shared_ptr<const ResourceManifest> manifest = t_.manifest_for(request, pass_rows == 1 ? 2 : 4);
  if (manifest->objects.empty()) return false;
  StayPass pass(t_, pool_, pass_rows, *budgets, request, std::move(manifest));

  StayVariant in_place(pass, /*stream_cold_experts=*/false);
  const bool reads = in_place.solve(may_trim);
  StayVariant streamed(pass, /*stream_cold_experts=*/true);
  const bool streams = pass_rows > FLYX_MAX_ROWS && in_place.reads_experts_in_place() && streamed.solve(may_trim);
  if (!reads && !streams) return false;
  const bool take_streamed = streams && (!reads || better_keys(stay_keys(pass, streamed.answer, true),
                                                              stay_keys(pass, in_place.answer, false)));
  StayVariant& best = take_streamed ? streamed : in_place;
  // The short prompt already has its width. Try freeing the embedding instead of displacing layers, without
  // admitting a new width or changing the split. Its return to decode and both pool moves count too.
  if (pass_rows == t_.rows && pass_rows < t_.req.state.min_shape_rows) {
    const int embed = best.mirrored_embedding();
    StayVariant alternate(pass, take_streamed);
    if (embed >= 0 && alternate.solve(/*may_trim=*/true, embed)) {
      HomePool pool = pool_;
      const auto keys = [&](const PrefillAnswer& a) {
        PrefillQuoteKeys k = stay_keys(pass, a, take_streamed);
        k.total_ms += pool.repack_ms(pass.m, a.plan.walk_plan, a.plan.walk_result, pass.budgets);
        return k;
      };
      if (better_keys(keys(alternate.answer), keys(best.answer))) best.answer = std::move(alternate.answer);
    }
  }
  answer = std::move(best.answer);
  return true;
}

}  // namespace flyx::plan
