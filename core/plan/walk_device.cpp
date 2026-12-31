// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/walk_device.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "core/plan/stream_arena.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

bool kind_active(const WalkOptions& options, ObjectKind kind) {
  return uint32_t(kind) < 32u && (options.stream_arena_kind_mask & (1u << uint32_t(kind))) != 0u;
}

bool workspace_active(const WalkOptions& options) {
  return (options.stream_arena_kind_mask & kWorkspaceClassBit) != 0u;
}

bool workspace_in_arena(const WalkOptions& options) {
  return options.include_workspace_in_arena && workspace_active(options);
}

// Residents a plan holds in the pool (what the session holds itself is no part of it).
template <class Visit>
void for_each_resident(const ResourceManifest& m, const WalkPlan& plan, Visit visit) {
  for (const ResourceObject& o : m.objects) {
    if (plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0 && !held_by_session(o.kind, o.owner.kind)) visit(o);
  }
}

// How many pieces of each object hold each of its granules: one mapped by the first and unmapped by the last.
class GranuleRefs {
 public:
  GranuleRefs(size_t n_objects, uint64_t granule) : granule_(granule), refs_(n_objects) {}

  // The granules a piece maps or unmaps, and the unbroken runs they lie in (a call each).
  struct Change {
    uint32_t granules = 0;
    uint32_t runs = 0;
  };

  Change acquire(const Piece& p) {
    if (p.bytes == 0) return {};
    std::vector<uint32_t>& refs = refs_[size_t(p.object)];
    const size_t end = end_of(p);
    if (refs.size() < end) refs.resize(end, 0);
    return change(p, end, [&](size_t g) { return refs[g]++ == 0; });
  }
  Change release(const Piece& p) {
    if (p.bytes == 0) return {};
    std::vector<uint32_t>& refs = refs_[size_t(p.object)];
    return change(p, std::min(end_of(p), refs.size()), [&](size_t g) { return refs[g] > 0 && --refs[g] == 0; });
  }

 private:
  size_t end_of(const Piece& p) const { return size_t((p.offset + p.bytes + granule_ - 1) / granule_); }

  template <class Turned>
  Change change(const Piece& p, size_t end, Turned turned) {
    Change c;
    bool in_run = false;
    for (size_t g = size_t(p.offset / granule_); g < end; ++g) {
      const bool now = turned(g);
      c.granules += now;
      c.runs += now && !in_run;
      in_run = now;
    }
    return c;
  }

  const uint64_t granule_;
  std::vector<std::vector<uint32_t>> refs_;
};

}  // namespace

void measure_arena_live(const WalkOptions& options, WalkResult& r) {
  for (size_t s = 0; s < r.steps.size(); ++s) {
    StepWalk& w = r.steps[s];
    w.arena_live_bytes = w.resident_bytes + (options.include_lent_in_arena ? 0 : w.lent_bytes) + r.stream_arena_bytes +
                         (workspace_in_arena(options) ? 0 : w.workspace_bytes);
    if (w.arena_live_bytes > r.arena_peak_bytes || r.arena_peak_step < 0) {
      r.arena_peak_bytes = w.arena_live_bytes;
      r.arena_peak_step = int(s);
    }
  }
}

void measure_held(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options, WalkResult& r) {
  const ResourceManifest& m = index.manifest();
  const uint64_t asked = options.vmm.has_value() ? options.vmm->granule_bytes : options.held_granule_bytes;
  const uint64_t granule = asked > 0 ? asked : kLegacyVmmGranuleBytes;
  const auto rounded = [&](uint64_t bytes) { return ceil_granules(bytes, granule) * granule; };
  // What a decode plan keeps in the sequence's own allocation, and kinds the backend does not page, are not the pool's.
  const auto in_pool = [&](const ResourceObject& o) {
    return kind_active(options, o.kind) &&
           !(options.exclude_decode_lent_rows && lives_in_decode_seq_allocation(o.kind, o.owner.kind));
  };
  GranuleRefs refs(m.objects.size(), granule);

  // Residents stay to the end.  Weights are packed beside the arena, one rounding for both.
  uint64_t held = 0, packed_weights = 0;
  for_each_resident(m, plan, [&](const ResourceObject& o) {
    if (!in_pool(o)) return;
    if (options.pack_resident_weights_in_pool && is_weight_object_kind(o.kind)) {
      packed_weights = align_pool_slot(packed_weights) + o.bytes;
    } else if (index.partial_state(size_t(o.id))) {
      for (const ByteSpan& s : index.state_spans(size_t(o.id))) {
        held += refs.acquire({o.id, 0, s.second - s.first, s.first}).granules * granule;
      }
    } else {
      held += rounded(o.bytes);
    }
  });
  held += rounded(r.stream_arena_bytes + packed_weights);
  if (r.steps.empty()) {
    r.held_peak_bytes = held;
    r.held_peak_step = 0;
  }

  // Lent pieces outside the arena come and go.
  const auto maps = [&](const Piece& p) {
    return !options.include_lent_in_arena && plan.keep[size_t(p.object)] == Keep::lent &&
           in_pool(m.objects[size_t(p.object)]);
  };
  const bool maps_workspace = workspace_active(options) && !workspace_in_arena(options);
  for (size_t s = 0; s < r.steps.size(); ++s) {
    StepWalk& w = r.steps[s];
    for (const Piece& p : w.allocate) {
      if (maps(p)) held += refs.acquire(p).granules * granule;
    }
    w.held_bytes = held + (maps_workspace ? rounded(w.workspace_bytes) : 0);
    if (w.held_bytes > r.held_peak_bytes || r.held_peak_step < 0) {
      r.held_peak_bytes = w.held_bytes;
      r.held_peak_step = int(s);
    }
    for (const Piece& p : w.release) {
      if (maps(p)) held -= refs.release(p).granules * granule;
    }
  }
}

void price_mapping(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options, WalkResult& r) {
  if (!options.vmm.has_value()) return;
  const ResourceManifest& m = index.manifest();
  const VmmCostModel& cost = *options.vmm;
  const uint64_t granule = cost.granule_bytes;
  GranuleRefs refs(m.objects.size(), granule);
  const auto map = [](StepWalk& w, uint32_t granules, uint32_t runs) {
    w.vmm_map_calls += granules;
    w.vmm_mapped_granules += granules;
    w.vmm_access_calls += runs;
    w.vmm_access_granules += granules;
  };
  const auto unmap = [](StepWalk& w, uint32_t granules, uint32_t runs) {
    w.vmm_unmap_calls += runs;
    w.vmm_unmapped_granules += granules;
  };

  uint64_t workspace = 0;  // granules mapped for it now
  for (size_t s = 0; s < r.steps.size(); ++s) {
    StepWalk& w = r.steps[s];
    if (s == 0) {
      // Resident objects and the single transient arena are mapped once at publish (before step 0) and never unmapped
      // during the pass, so their maps are priced here, at step 0, exactly once, each as one contiguous range.
      for_each_resident(m, plan,
                        [&](const ResourceObject& o) { map(w, uint32_t(ceil_granules(o.bytes, granule)), 1); });
      if (r.stream_arena_bytes > 0) map(w, uint32_t(ceil_granules(r.stream_arena_bytes, granule)), 1);
    }
    // The workspace, where it is outside the arena, is remapped by what it grows or shrinks.
    if (!workspace_in_arena(options)) {
      const uint64_t need = ceil_granules(w.workspace_bytes, granule);
      if (need > workspace) map(w, uint32_t(need - workspace), 1);
      if (need < workspace) unmap(w, uint32_t(workspace - need), 1);
      workspace = need;
    }
    // Only lent pieces outside the arena map and unmap per step; everything else streamed lives in the arena.
    if (!options.include_lent_in_arena) {
      for (const Piece& p : w.allocate) {
        if (plan.keep[size_t(p.object)] != Keep::lent) continue;
        const GranuleRefs::Change c = refs.acquire(p);
        map(w, c.granules, c.runs);
      }
      for (const Piece& p : w.release) {
        if (plan.keep[size_t(p.object)] != Keep::lent) continue;
        const GranuleRefs::Change c = refs.release(p);
        unmap(w, c.granules, c.runs);
      }
    }
    // finish_pass() unmaps what is left of the workspace after the final step.
    if (s + 1 == r.steps.size() && workspace > 0) unmap(w, uint32_t(workspace), 1);

    w.vmm_overhead_ms = double(w.vmm_mapped_granules) * cost.map_ms_per_granule +
                        double(w.vmm_unmapped_granules) * cost.unmap_ms_per_granule +
                        double(w.vmm_access_granules) * cost.access_ms_per_granule;
    r.vmm_map_calls_total += w.vmm_map_calls;
    r.vmm_unmap_calls_total += w.vmm_unmap_calls;
    r.vmm_access_calls_total += w.vmm_access_calls;
    r.vmm_mapped_granules_total += w.vmm_mapped_granules;
    r.vmm_unmapped_granules_total += w.vmm_unmapped_granules;
    r.vmm_access_granules_total += w.vmm_access_granules;
    r.vmm_overhead_total_ms += w.vmm_overhead_ms;
  }
}

}  // namespace flyx::plan
