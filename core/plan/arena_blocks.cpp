// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/arena_blocks.h"

#include <algorithm>
#include <map>
#include <tuple>
#include <utility>

#include "core/plan/piece_fifo.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

bool keep_in_arena(Keep keep, bool include_lent) {
  return keep == Keep::streamed || (include_lent && keep == Keep::lent);
}

bool kind_in_mask(ObjectKind kind, uint32_t mask) {
  const uint32_t bit = uint32_t(kind);
  return bit < 32u && (mask & (1u << bit)) != 0u;
}

// ---- Lifetimes

namespace {

// Walks the pass once, opening a lifetime at each acquire and closing the oldest open one of the same bytes at each
// release.
class LifetimeReader {
 public:
  LifetimeReader(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                 const StreamArenaOptions& options)
      : m_(m), wp_(wp), walk_(walk), options_(options), open_(m) {}

  PassLifetimes read() {
    size_t most = walk_.pull_before_first.size();
    for (const StepWalk& sw : walk_.steps) most += sw.allocate.size() + sw.pull_for_next.size();
    pass_.all.reserve(most);
    if (options_.optimize_wb_overlap) pass_.written_back.reserve(most);

    if (!open_all(walk_.pull_before_first, -1, true)) return refuse("pull_before_first references invalid object id");
    for (size_t s = 0; s < walk_.steps.size(); ++s) {
      const StepWalk& sw = walk_.steps[s];
      if (!open_all(sw.allocate, int(s), false)) return refuse("step allocate references invalid object id");
      if (!open_all(sw.pull_for_next, int(s), true)) return refuse("step pull_for_next references invalid object id");
      for (const Piece& p : sw.release) {
        if (!valid(p)) return refuse("step release references invalid id");
        if (!in_arena(p)) continue;
        const int id = open_.pop(p);
        if (id < 0) return refuse("release without matching open streamed lifetime on object " + name(p.object));
        pass_.all[size_t(id)].release_step = int(s);
        if (options_.optimize_wb_overlap) pass_.written_back[size_t(id)] = overlaps_any(p, sw.write_back) ? 1 : 0;
      }
    }
    if (!open_.empty()) {
      for (const StreamLifetime& lt : pass_.all) {
        if (lt.release_step < 0) {
          return refuse("unreleased streamed lifetime at end of walk on object " + name(lt.object));
        }
      }
    }
    return std::move(pass_);
  }

 private:
  bool valid(const Piece& p) const { return p.object >= 0 && size_t(p.object) < m_.objects.size(); }
  // Resident, host-read and (outside a prefill) lent objects have a place of their own.
  bool in_arena(const Piece& p) const {
    return p.bytes > 0 && keep_in_arena(wp_.keep[size_t(p.object)], options_.include_lent) &&
           kind_in_mask(m_.objects[size_t(p.object)].kind, options_.object_kind_mask);
  }
  const std::string& name(int object) const { return m_.objects[size_t(object)].name; }

  static bool overlaps_any(const Piece& p, const std::vector<Piece>& written) {
    return std::any_of(written.begin(), written.end(), [&](const Piece& w) {
      return w.bytes > 0 && w.object == p.object && w.slice == p.slice && w.offset < p.offset + p.bytes &&
             p.offset < w.offset + w.bytes;
    });
  }

  bool open_all(const std::vector<Piece>& pieces, int acquire_step, bool from_pull) {
    for (const Piece& p : pieces) {
      if (!valid(p)) return false;
      if (!in_arena(p)) continue;
      StreamLifetime lt;
      lt.id = int(pass_.all.size());
      lt.object = p.object;
      lt.slice = p.slice;
      lt.piece_offset = p.offset;
      lt.bytes = p.bytes;
      lt.acquire_step = acquire_step;
      lt.first_live_step = std::max(acquire_step, 0);
      lt.release_step = -1;
      lt.from_pull = from_pull;
      pass_.all.push_back(lt);
      if (options_.optimize_wb_overlap) pass_.written_back.push_back(0);
      open_.push(p, lt.id);
    }
    return true;
  }

  static PassLifetimes refuse(std::string why) {
    PassLifetimes refused;
    refused.error = std::move(why);
    return refused;
  }

  const ResourceManifest& m_;
  const WalkPlan& wp_;
  const WalkResult& walk_;
  const StreamArenaOptions& options_;
  PieceFifo open_;
  PassLifetimes pass_;
};

}  // namespace

PassLifetimes read_lifetimes(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                             const StreamArenaOptions& options) {
  return LifetimeReader(m, wp, walk, options).read();
}

// ---- Expert slabs

uint8_t expert_host_tier(const WalkPlan& wp, int object) {
  return (object >= 0 && size_t(object) < wp.host_pageable.size() && wp.host_pageable[size_t(object)] != 0) ? 1u : 0u;
}

// Prefer ResourceObject::expert_first / expert_count when populated; fall back to `part` for manifests that predate
// explicit expert ranges.
bool are_experts_adjacent(const ResourceObject& prev, const ResourceObject& next) {
  if (prev.owner.kind != next.owner.kind || prev.owner.index != next.owner.index) return false;
  if (prev.expert_count > 0 && next.expert_count > 0) {
    return next.expert_first == prev.expert_first + prev.expert_count;
  }
  return next.part == prev.part + 1;
}

namespace {

uint64_t expert_sort_key(const ResourceObject& obj) {
  if (obj.expert_count > 0) return (uint64_t(obj.expert_first) << 32) | uint64_t(uint32_t(obj.part));
  return uint64_t(uint32_t(obj.part));
}

bool is_layer_experts(const ResourceObject& obj) {
  return obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && obj.bytes > 0;
}

// Slabs of layers below this are looked up in a flat table by (layer, tier); a manifest with others is not one a model
// tree makes, and a map serves it.
constexpr int kFlatLayerLimit = 4096;

}  // namespace

// A manifest lists a layer's groups in expert order, so one pass that counts each slab's groups ranks them; only a slab
// that turns out unsorted is gathered and sorted.
ExpertSlabs read_expert_slabs(const ResourceManifest& m, const WalkPlan& wp) {
  struct Slab {
    uint64_t prev_key = 0;
    uint64_t prev_expert_end = 0;
    int count = 0;
    bool unsorted = false;
  };
  ExpertSlabs out;
  out.rank.assign(m.objects.size(), -1);
  std::vector<Slab> slabs;
  std::map<std::pair<int, uint8_t>, std::vector<int>> to_sort;
  bool any_unsorted = false;

  auto is_flat = [](const ResourceObject& obj) { return obj.owner.index >= 0 && obj.owner.index < kFlatLayerLimit; };
  auto slab_index = [](const ResourceObject& obj, uint8_t tier) {
    return size_t(obj.owner.index) * 2u + size_t(tier);
  };
  for (const ResourceObject& obj : m.objects) {
    if (!is_layer_experts(obj)) continue;
    const uint8_t tier = expert_host_tier(wp, obj.id);
    if (!is_flat(obj)) {
      out.disjoint = false;
      to_sort[{obj.owner.index, tier}].push_back(obj.id);
      continue;
    }
    const size_t at = slab_index(obj, tier);
    if (at >= slabs.size()) slabs.resize(at + 1);
    Slab& slab = slabs[at];
    const uint64_t key = expert_sort_key(obj);
    if (slab.count > 0 && key < slab.prev_key) {
      slab.unsorted = any_unsorted = true;
      out.disjoint = false;
    }
    if (obj.expert_count == 0 || (slab.count > 0 && uint64_t(obj.expert_first) < slab.prev_expert_end)) {
      out.disjoint = false;
    }
    if (obj.expert_count > 0) slab.prev_expert_end = uint64_t(obj.expert_first) + uint64_t(obj.expert_count);
    slab.prev_key = key;
    out.rank[size_t(obj.id)] = slab.count++;
  }
  if (any_unsorted) {
    for (const ResourceObject& obj : m.objects) {
      if (!is_layer_experts(obj) || !is_flat(obj)) continue;
      const uint8_t tier = expert_host_tier(wp, obj.id);
      if (slabs[slab_index(obj, tier)].unsorted) to_sort[{obj.owner.index, tier}].push_back(obj.id);
    }
  }

  auto before = [&](int a, int b) {
    return expert_sort_key(m.objects[size_t(a)]) < expert_sort_key(m.objects[size_t(b)]);
  };
  for (auto& [slab, ids] : to_sort) {
    if (!std::is_sorted(ids.begin(), ids.end(), before)) std::sort(ids.begin(), ids.end(), before);
    for (size_t i = 0; i < ids.size(); ++i) out.rank[size_t(ids[i])] = int(i);
  }
  return out;
}

// ---- Blocks

namespace {

// A whole expert group pulled in one piece: what one copy may bring together with its neighbours.
struct ExpertPull {
  int acquire_step;
  int release_step;
  int layer;
  uint8_t host_tier;
  int slab_rank;
  int lifetime;

  auto run() const { return std::tie(acquire_step, release_step, layer, host_tier); }
  bool operator<(const ExpertPull& o) const {
    return std::tie(acquire_step, release_step, layer, host_tier, slab_rank, lifetime) <
           std::tie(o.acquire_step, o.release_step, o.layer, o.host_tier, o.slab_rank, o.lifetime);
  }
};

// Any other piece.
struct ObjectPiece {
  int object;
  int slice;
  int release_step;
  uint64_t offset;
  int lifetime;

  auto run() const { return std::tie(object, slice, release_step); }
  bool operator<(const ObjectPiece& o) const {
    return std::tie(object, slice, release_step, offset, lifetime) <
           std::tie(o.object, o.slice, o.release_step, o.offset, o.lifetime);
  }
};

template <class Entry>
void sort_if_needed(std::vector<Entry>& entries) {
  if (!std::is_sorted(entries.begin(), entries.end())) std::sort(entries.begin(), entries.end());
}

class BlockBuilder {
 public:
  BlockBuilder(const ResourceManifest& m, const WalkPlan& wp, const PassLifetimes& pass)
      : m_(m), wp_(wp), pass_(pass) {}

  ArenaBlocks build(bool coalesce_experts, const WalkResult& walk, bool workspace) {
    sort_into_kinds(coalesce_experts);
    out_.members.reserve(pass_.all.size());
    out_.blocks.reserve(expert_pulls_.size() * 5 / 8 + object_pieces_.size() + (workspace ? walk.steps.size() : 0));
    add_expert_runs();
    add_object_runs();
    if (workspace) add_workspaces(walk);
    return std::move(out_);
  }

 private:
  const StreamLifetime& lifetime(int id) const { return pass_.all[size_t(id)]; }

  void sort_into_kinds(bool coalesce_experts) {
    if (coalesce_experts) expert_pulls_.reserve(pass_.all.size());
    else object_pieces_.reserve(pass_.all.size());
    for (const StreamLifetime& lt : pass_.all) {
      const ResourceObject& obj = m_.objects[size_t(lt.object)];
      const bool whole_expert_pull = obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer &&
                                     lt.from_pull && lt.slice == 0 && lt.piece_offset == 0;
      if (coalesce_experts && whole_expert_pull) {
        if (slabs_.rank.empty()) slabs_ = read_expert_slabs(m_, wp_);
        expert_pulls_.push_back({lt.acquire_step, lt.release_step, obj.owner.index, expert_host_tier(wp_, lt.object),
                                 slabs_.rank[size_t(lt.object)], lt.id});
      } else {
        object_pieces_.push_back({lt.object, lt.slice, lt.release_step, lt.piece_offset, lt.id});
      }
    }
  }

  ArenaBlock block_of(int id) const {
    const StreamLifetime& lt = lifetime(id);
    ArenaBlock blk;
    blk.first_live_step = lt.first_live_step;
    blk.release_step = lt.release_step;
    blk.total_bytes = lt.bytes;
    return blk;
  }

  // Adds `blk`, whose lifetimes are those of entries [i, j).
  template <class Entry>
  void add(ArenaBlock blk, const std::vector<Entry>& entries, size_t i, size_t j) {
    blk.block_id = int(out_.blocks.size());
    blk.first_member = int(out_.members.size());
    blk.member_count = int(j - i);
    for (; i < j; ++i) out_.members.push_back(entries[i].lifetime);
    out_.blocks.push_back(blk);
  }

  // Whether one copy brings both: they lie side by side in the same host slab.  Arbitrary splits of a layer between
  // the tiers still make few runs, since neighbours are counted within a tier; a resident group between two breaks the
  // run.
  bool one_copy(const ExpertPull& prev, const ExpertPull& next) const {
    if (next.run() != prev.run()) return false;
    if (prev.slab_rank >= 0 && next.slab_rank == prev.slab_rank + 1) return true;
    if (slabs_.disjoint && prev.slab_rank >= 0 && next.slab_rank >= 0) return false;
    return are_experts_adjacent(m_.objects[size_t(lifetime(prev.lifetime).object)],
                                m_.objects[size_t(lifetime(next.lifetime).object)]);
  }

  // Weights are never written back, so has_write_back stays false.
  void add_expert_runs() {
    sort_if_needed(expert_pulls_);
    for (size_t i = 0, j = 0; i < expert_pulls_.size(); i = j) {
      ArenaBlock blk = block_of(expert_pulls_[i].lifetime);
      for (j = i + 1; j < expert_pulls_.size() && one_copy(expert_pulls_[j - 1], expert_pulls_[j]); ++j) {
        blk.total_bytes += lifetime(expert_pulls_[j].lifetime).bytes;
      }
      add(blk, expert_pulls_, i, j);
    }
  }

  // All intervals of one (object, slice, release_step) share one linear base.  Preserve gaps between sparse KV planes
  // in the address layout without acquiring or copying those gaps.
  void add_object_runs() {
    sort_if_needed(object_pieces_);
    for (size_t i = 0, j = 0; i < object_pieces_.size(); i = j) {
      const ObjectPiece& first = object_pieces_[i];
      ArenaBlock blk = block_of(first.lifetime);
      blk.has_write_back = pass_.is_written_back(first.lifetime);
      uint64_t end = first.offset + blk.total_bytes;
      for (j = i + 1; j < object_pieces_.size(); ++j) {
        const ObjectPiece& next = object_pieces_[j];
        if (next.run() != first.run() || next.offset < end) break;
        const StreamLifetime& lt = lifetime(next.lifetime);
        blk.sparse = blk.sparse || next.offset > end;
        end = next.offset + lt.bytes;
        blk.total_bytes = end - first.offset;
        blk.first_live_step = std::min(blk.first_live_step, lt.first_live_step);
        blk.has_write_back = blk.has_write_back || pass_.is_written_back(next.lifetime);
      }
      add(blk, object_pieces_, i, j);
    }
  }

  // In the same arena, so that steps whose streamed peak and workspace peak differ share one pre-mapped pool instead of
  // summing two maxima.
  void add_workspaces(const WalkResult& walk) {
    for (size_t s = 0; s < walk.steps.size(); ++s) {
      if (walk.steps[s].workspace_bytes == 0) continue;
      ArenaBlock blk;
      blk.block_id = int(out_.blocks.size());
      blk.first_live_step = blk.release_step = blk.workspace_step = int(s);
      blk.total_bytes = walk.steps[s].workspace_bytes;
      out_.blocks.push_back(blk);
    }
  }

  const ResourceManifest& m_;
  const WalkPlan& wp_;
  const PassLifetimes& pass_;
  std::vector<ExpertPull> expert_pulls_;
  std::vector<ObjectPiece> object_pieces_;
  ExpertSlabs slabs_;
  ArenaBlocks out_;
};

}  // namespace

ArenaBlocks group_into_blocks(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                              const StreamArenaOptions& options, const PassLifetimes& pass, bool workspace) {
  return BlockBuilder(m, wp, pass).build(options.coalesce_adjacent_experts, walk, workspace);
}

}  // namespace flyx::plan
