// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/stream_arena.h"

#include <algorithm>
#include <deque>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

bool is_power_of_two(uint64_t x) { return x > 0 && (x & (x - 1)) == 0; }

struct PieceKey {
  int object = -1;
  int slice = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool operator<(const PieceKey& o) const {
    return std::tie(object, slice, offset, bytes) < std::tie(o.object, o.slice, o.offset, o.bytes);
  }
};

struct AllocationBlock {
  int block_id = 0;
  int acquire_step = -1;
  int first_live_step = 0;
  int release_step = 0;
  bool from_pull = true;
  bool has_write_back = false;  // true if any member lifetime is written back (D2H) at end of release_step
  int workspace_step = -1;  // >= 0: per-step transient workspace [s, s] packed into the same arena
  bool sparse = false;  // keep object-relative offsets, never coalesce copies across gaps
  uint64_t total_bytes = 0;
  uint64_t arena_offset = 0;
  std::vector<int> lifetime_ids;  // ordered in ascending model order (empty for workspace blocks)
};

StreamArenaPlan fail_plan(std::string why) {
  StreamArenaPlan p;
  p.valid = false;
  p.error = std::move(why);
  return p;
}

bool is_coalescable_expert(const ResourceObject& obj, const StreamLifetime& lt) {
  return lt.from_pull && obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && lt.slice == 0 &&
         lt.piece_offset == 0 && lt.bytes > 0;
}

// Adjacent in model order: prefer ResourceObject::expert_first / expert_count when populated; fall back to `part` for
// manifests that predate explicit expert ranges.
bool are_experts_adjacent(const ResourceObject& prev, const ResourceObject& next) {
  if (prev.owner.kind != next.owner.kind || prev.owner.index != next.owner.index) return false;
  if (prev.expert_count > 0 && next.expert_count > 0) {
    return next.expert_first == prev.expert_first + prev.expert_count;
  }
  return next.part == prev.part + 1;
}

uint64_t expert_sort_key(const ResourceObject& obj) {
  if (obj.expert_count > 0) return (uint64_t(obj.expert_first) << 32) | uint64_t(uint32_t(obj.part));
  return uint64_t(uint32_t(obj.part));
}

uint8_t expert_host_tier(const WalkPlan& wp, int obj_id) {
  return (obj_id >= 0 && size_t(obj_id) < wp.host_pageable.size() && wp.host_pageable[size_t(obj_id)] != 0) ? 1u : 0u;
}

// Compute each expert_group object's ordinal position inside its physical host slab (layer_host_pinned or
// layer_host_pageable). Two experts of the same (physical_layer, host_pageable) tier are back-to-back in their host
// slab iff slab_rank[next] == slab_rank[prev] + 1.
std::vector<int> compute_expert_slab_ranks(const ResourceManifest& m, const WalkPlan& wp) {
  std::map<std::pair<int, uint8_t>, std::vector<int>> tier_order;
  std::vector<int> slab_rank(m.objects.size(), -1);
  for (const ResourceObject& obj : m.objects) {
    if (obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && obj.bytes > 0) {
      tier_order[{obj.owner.index, expert_host_tier(wp, obj.id)}].push_back(obj.id);
    }
  }
  for (auto& [tkey, oids] : tier_order) {
    auto before = [&](int a, int b) {
      return expert_sort_key(m.objects[size_t(a)]) < expert_sort_key(m.objects[size_t(b)]);
    };
    if (!std::is_sorted(oids.begin(), oids.end(), before)) std::sort(oids.begin(), oids.end(), before);
    for (size_t idx = 0; idx < oids.size(); ++idx) slab_rank[size_t(oids[idx])] = int(idx);
  }
  return slab_rank;
}

using Interval = std::pair<uint64_t, uint64_t>;  // [begin, end) bytes

// Find the lowest aligned offset >= 0 that does not overlap any occupied [begin, end) interval in `occupied`.
// For size > 0 and non-empty intervals the answer depends only on the union of `occupied`: the scan skips every
// candidate overlapping an interval, and touching intervals [a, b) [b, c) leave no hole between them.
uint64_t lowest_free_aligned_offset(std::vector<Interval>& occupied, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  if (occupied.empty()) return 0;
  std::sort(occupied.begin(), occupied.end());
  uint64_t candidate = 0;
  for (const auto& [occ_begin, occ_end] : occupied) {
    if (candidate + size <= occ_begin) return candidate;
    if (occ_end > candidate) candidate = align_up(occ_end, align);
  }
  return candidate;
}

// Sorts `v` and merges its overlapping and touching intervals in place.
void merge_intervals(std::vector<Interval>& v) {
  std::sort(v.begin(), v.end());
  size_t kept = 0;
  for (const Interval& iv : v) {
    if (kept > 0 && iv.first <= v[kept - 1].second) {
      v[kept - 1].second = std::max(v[kept - 1].second, iv.second);
    } else {
      v[kept++] = iv;
    }
  }
  v.resize(kept);
}

bool kind_in_mask(ObjectKind k, uint32_t mask) {
  const uint32_t bit = uint32_t(k);
  return bit < 32u && (mask & (1u << bit)) != 0u;
}

bool keep_in_arena(Keep k, bool include_lent) {
  return k == Keep::streamed || (include_lent && k == Keep::lent);
}

// Simulate per-object 2 MiB VMM granule map/unmap refcounts for streamed pieces (mirrors resource_walk.cpp).
void count_legacy_vmm_granules(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk, uint64_t gran,
                               uint32_t object_kind_mask, uint64_t* out_mapped, uint64_t* out_unmapped) {
  *out_mapped = 0;
  *out_unmapped = 0;
  if (gran == 0) return;
  std::vector<std::vector<uint32_t>> refs(m.objects.size());

  auto acquire = [&](const Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != Keep::streamed || !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    if (r.size() < g1) r.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (r[size_t(g)]++ == 0) ++(*out_mapped);
    }
  };
  auto release = [&](const Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != Keep::streamed || !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    for (uint64_t g = g0; g < g1 && g < r.size(); ++g) {
      if (r[size_t(g)] > 0 && --r[size_t(g)] == 0) ++(*out_unmapped);
    }
  };

  for (const Piece& p : walk.pull_before_first) acquire(p);
  for (const StepWalk& sw : walk.steps) {
    for (const Piece& p : sw.allocate) acquire(p);
    for (const Piece& p : sw.pull_for_next) acquire(p);
    for (const Piece& p : sw.release) release(p);
  }
}

StreamArenaPlan pack_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                  const StreamArenaOptions& options, bool emit) {
  if (!walk.valid) return fail_plan(std::string("walk is invalid: ") + (walk.error ? walk.error : "unknown"));
  if (wp.keep.size() != m.objects.size()) return fail_plan("WalkPlan::keep size does not match manifest objects");
  if (walk.steps.size() != m.steps.size()) return fail_plan("WalkResult::steps size does not match manifest steps");
  if (!is_power_of_two(options.alignment_bytes)) return fail_plan("alignment_bytes must be a positive power of two");

  StreamArenaPlan plan;
  plan.alignment_bytes = options.alignment_bytes;
  plan.strategy = options.strategy;
  plan.object_kind_mask = options.object_kind_mask;
  const bool pack_workspace = options.include_workspace && ((options.object_kind_mask & kWorkspaceClassBit) != 0u);
  plan.include_workspace = pack_workspace;
  plan.include_lent = options.include_lent;
  const uint64_t carried_prefix = align_up(options.carried_prefill_bytes, options.alignment_bytes);
  plan.carried_prefill_bytes = carried_prefix;
  plan.peak_transient_bytes = carried_prefix;
  const int n_steps = int(walk.steps.size());
  if (emit) {
    plan.step_pull_copies.resize(size_t(n_steps));
    plan.step_workspace_offsets.assign(size_t(n_steps), ~uint64_t(0));
  }

  if (emit && options.compute_legacy_vmm) {
    count_legacy_vmm_granules(m, wp, walk, options.legacy_vmm_granule_bytes, options.object_kind_mask,
                              &plan.legacy_vmm_mapped_granules, &plan.legacy_vmm_unmapped_granules);
  }

  // ---- 2. Extract exact [acquire_step, release_step] lifetimes for every arena-packed piece in object_kind_mask
  // Fast flat slot per object for single whole-object open lifetimes (covers ~99.9% of streamed weights/experts),
  // falling back to open_by_key only for sliced/partial or overlapping same-object opens.
  std::vector<int> open_whole(m.objects.size(), -1);
  std::map<PieceKey, std::deque<int>> open_by_key;
  auto is_whole_piece = [&](const Piece& p) {
    return p.slice == 0 && p.offset == 0 && p.bytes == m.objects[size_t(p.object)].bytes;
  };
  auto open_piece = [&](const Piece& p, int acquire_step, bool from_pull) -> bool {
    if (p.object < 0 || size_t(p.object) >= m.objects.size()) return false;
    if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent)) return true;  // resident / host_read / unarena'd lent skip arena
    if (!kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask)) return true;
    if (p.bytes == 0) return true;
    StreamLifetime lt;
    lt.id = int(plan.lifetimes.size());
    lt.object = p.object;
    lt.slice = p.slice;
    lt.piece_offset = p.offset;
    lt.bytes = p.bytes;
    lt.acquire_step = acquire_step;
    lt.first_live_step = std::max(acquire_step, 0);
    lt.release_step = -1;
    lt.from_pull = from_pull;
    plan.lifetimes.push_back(lt);
    if (from_pull) ++plan.raw_pull_pieces;
    if (is_whole_piece(p) && open_whole[size_t(p.object)] < 0 && open_by_key.empty()) {
      open_whole[size_t(p.object)] = lt.id;
    } else if (is_whole_piece(p) && open_whole[size_t(p.object)] < 0 &&
               open_by_key.find({p.object, 0, 0, p.bytes}) == open_by_key.end()) {
      open_whole[size_t(p.object)] = lt.id;
    } else {
      if (is_whole_piece(p) && open_whole[size_t(p.object)] >= 0) {
        open_by_key[{p.object, 0, 0, p.bytes}].push_back(open_whole[size_t(p.object)]);
        open_whole[size_t(p.object)] = -1;
      }
      open_by_key[{p.object, p.slice, p.offset, p.bytes}].push_back(lt.id);
    }
    return true;
  };

  for (const Piece& p : walk.pull_before_first) {
    if (!open_piece(p, -1, true)) return fail_plan("pull_before_first references invalid object id");
  }
  std::vector<uint8_t> lifetime_has_wb;
  for (int s = 0; s < n_steps; ++s) {
    const StepWalk& sw = walk.steps[size_t(s)];
    for (const Piece& p : sw.allocate) {
      if (!open_piece(p, s, false)) return fail_plan("step allocate references invalid object id");
    }
    for (const Piece& p : sw.pull_for_next) {
      if (!open_piece(p, s, true)) return fail_plan("step pull_for_next references invalid object id");
    }
    if (lifetime_has_wb.size() < plan.lifetimes.size()) lifetime_has_wb.resize(plan.lifetimes.size(), 0);
    for (const Piece& p : sw.release) {
      if (p.object < 0 || size_t(p.object) >= m.objects.size()) return fail_plan("step release references invalid id");
      if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent) ||
          !kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask) || p.bytes == 0)
        continue;
      int lid = -1;
      if (is_whole_piece(p) && open_whole[size_t(p.object)] >= 0) {
        lid = open_whole[size_t(p.object)];
        open_whole[size_t(p.object)] = -1;
      } else {
        const PieceKey key{p.object, p.slice, p.offset, p.bytes};
        const auto it = open_by_key.find(key);
        if (it == open_by_key.end() || it->second.empty()) {
          return fail_plan("release without matching open streamed lifetime on object " +
                           m.objects[size_t(p.object)].name);
        }
        lid = it->second.front();
        it->second.pop_front();
      }
      auto& lt = plan.lifetimes[size_t(lid)];
      lt.release_step = s;
      for (const Piece& wb : sw.write_back) {
        if (wb.bytes > 0 && wb.object == lt.object && wb.slice == lt.slice &&
            wb.offset < lt.piece_offset + lt.bytes && lt.piece_offset < wb.offset + wb.bytes) {
          lifetime_has_wb[size_t(lid)] = 1;
          break;
        }
      }
    }
  }
  if (lifetime_has_wb.size() < plan.lifetimes.size()) lifetime_has_wb.resize(plan.lifetimes.size(), 0);
  for (size_t oid = 0; oid < open_whole.size(); ++oid) {
    if (open_whole[oid] >= 0) {
      return fail_plan("unreleased streamed lifetime at end of walk on object " + m.objects[oid].name);
    }
  }
  for (const auto& [key, q] : open_by_key) {
    if (!q.empty()) {
      return fail_plan("unreleased streamed lifetime at end of walk on object " + m.objects[size_t(key.object)].name);
    }
  }

  // ---- 2b. Compute walk lower bounds: peak streamed-only bytes and peak combined transient bytes (streamed +
  // workspace when workspace is packed into the same arena).
  if (n_steps > 0) {
    std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
    for (const StreamLifetime& lt : plan.lifetimes) {
      const int s0 = std::max(0, lt.first_live_step);
      const int s1 = std::min(n_steps - 1, lt.release_step);
      if (s0 <= s1) {
        step_diff[size_t(s0)] += int64_t(lt.bytes);
        step_diff[size_t(s1 + 1)] -= int64_t(lt.bytes);
      }
    }
    int64_t cur_st = 0;
    for (int s = 0; s < n_steps; ++s) {
      cur_st += step_diff[size_t(s)];
      // The unfiltered walk also prices untouched gaps reserved for linear addressing.
      // A filtered walk can omit the object containing a gap, so use its lifetimes alone.
      const uint64_t padding = options.object_kind_mask == ~0u ? walk.steps[size_t(s)].streamed_padding_bytes : 0;
      const uint64_t st_b = uint64_t(std::max<int64_t>(cur_st, 0)) + padding;
      if (st_b > plan.peak_streamed_bytes || plan.peak_streamed_step < 0) {
        plan.peak_streamed_bytes = st_b;
        plan.peak_streamed_step = s;
      }
      const uint64_t tr_b = carried_prefix + st_b + (pack_workspace ? walk.steps[size_t(s)].workspace_bytes : 0);
      if (tr_b > plan.peak_transient_bytes || plan.peak_transient_step < 0) {
        plan.peak_transient_bytes = tr_b;
        plan.peak_transient_step = s;
      }
    }
  }

  // ---- 3. Group adjacent same-layer, same-host-tier expert pulls (same acquire_step & release_step) into coalesced
  // blocks matching PagedWeights' packed layer_host_pinned and layer_host_pageable slabs.
  // Two streamed experts of the same (layer, host_pageable) tier are slab-adjacent when no other expert of the same
  // layer and same host_pageable tier sits strictly between them (so arbitrary non-contiguous hot/cold pinned vs
  // pageable splits still coalesce into at most 2 contiguous DMA runs per layer, while Keep::resident gaps inside the
  // same tier still break runs accurately).
  std::vector<AllocationBlock> blocks;
  using CoalesceBucketKey = std::tuple<int, int, int, uint8_t>;  // (acquire_step, release_step, phys_layer, host_pageable)
  std::map<CoalesceBucketKey, std::vector<int>> expert_buckets;
  std::vector<uint8_t> grouped(plan.lifetimes.size(), 0);

  if (options.coalesce_adjacent_experts && !plan.lifetimes.empty()) {
    for (const StreamLifetime& lt : plan.lifetimes) {
      const ResourceObject& obj = m.objects[size_t(lt.object)];
      if (is_coalescable_expert(obj, lt)) {
        expert_buckets[{lt.acquire_step, lt.release_step, obj.owner.index, expert_host_tier(wp, lt.object)}].push_back(
            lt.id);
        grouped[size_t(lt.id)] = 1;
      }
    }
    // Decode with mapped expert reads has no expert slab to pack.
    const auto slab_rank = expert_buckets.empty() ? std::vector<int>{} : compute_expert_slab_ranks(m, wp);
    for (auto& [bkey, ids] : expert_buckets) {
      auto before = [&](int a, int b) {
        return slab_rank[size_t(plan.lifetimes[size_t(a)].object)] <
               slab_rank[size_t(plan.lifetimes[size_t(b)].object)];
      };
      if (!std::is_sorted(ids.begin(), ids.end(), before)) std::sort(ids.begin(), ids.end(), before);
      size_t i = 0;
      while (i < ids.size()) {
        AllocationBlock blk;
        blk.block_id = int(blocks.size());
        const StreamLifetime& first_lt = plan.lifetimes[size_t(ids[i])];
        blk.acquire_step = first_lt.acquire_step;
        blk.first_live_step = first_lt.first_live_step;
        blk.release_step = first_lt.release_step;
        blk.from_pull = true;
        blk.lifetime_ids.push_back(ids[i]);
        blk.total_bytes = first_lt.bytes;
        size_t j = i + 1;
        while (j < ids.size()) {
          const int prev_oid = plan.lifetimes[size_t(ids[j - 1])].object;
          const int next_oid = plan.lifetimes[size_t(ids[j])].object;
          const bool slab_adjacent =
              (slab_rank[size_t(prev_oid)] >= 0 && slab_rank[size_t(next_oid)] == slab_rank[size_t(prev_oid)] + 1);
          if (!slab_adjacent && !are_experts_adjacent(m.objects[size_t(prev_oid)], m.objects[size_t(next_oid)])) break;
          blk.lifetime_ids.push_back(ids[j]);
          blk.total_bytes += plan.lifetimes[size_t(ids[j])].bytes;
          ++j;
        }
        blocks.push_back(std::move(blk));
        i = j;
      }
    }
  }

  // ---- 3b. All intervals of one (object, slice, release_step) share one linear base. Preserve
  // gaps between sparse KV planes in the address layout without acquiring or copying those gaps.
  using SameRunKey = std::tuple<int, int, int>;  // (object, slice, release_step)
  std::map<SameRunKey, std::vector<int>> same_run_buckets;
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (grouped[size_t(lt.id)]) continue;
    same_run_buckets[{lt.object, lt.slice, lt.release_step}].push_back(lt.id);
  }
  for (auto& [rkey, ids] : same_run_buckets) {
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
      const auto& la = plan.lifetimes[size_t(a)];
      const auto& lb = plan.lifetimes[size_t(b)];
      if (la.piece_offset != lb.piece_offset) return la.piece_offset < lb.piece_offset;
      return la.id < lb.id;
    });
    size_t i = 0;
    while (i < ids.size()) {
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      const StreamLifetime& first_lt = plan.lifetimes[size_t(ids[i])];
      blk.acquire_step = first_lt.acquire_step;
      blk.first_live_step = first_lt.first_live_step;
      blk.release_step = first_lt.release_step;
      blk.from_pull = first_lt.from_pull;
      blk.has_write_back = lifetime_has_wb[size_t(ids[i])] != 0;
      blk.lifetime_ids.push_back(ids[i]);
      blk.total_bytes = first_lt.bytes;
      uint64_t cur_end = first_lt.piece_offset + first_lt.bytes;
      size_t j = i + 1;
      while (j < ids.size()) {
        const StreamLifetime& next_lt = plan.lifetimes[size_t(ids[j])];
        if (next_lt.piece_offset < cur_end) break;
        if (next_lt.piece_offset > cur_end) blk.sparse = true;
        blk.lifetime_ids.push_back(ids[j]);
        blk.total_bytes = next_lt.piece_offset - first_lt.piece_offset + next_lt.bytes;
        blk.acquire_step = std::min(blk.acquire_step, next_lt.acquire_step);
        blk.first_live_step = std::min(blk.first_live_step, next_lt.first_live_step);
        blk.from_pull = blk.from_pull && next_lt.from_pull;
        blk.has_write_back = blk.has_write_back || (lifetime_has_wb[size_t(ids[j])] != 0);
        cur_end = next_lt.piece_offset + next_lt.bytes;
        ++j;
      }
      blocks.push_back(std::move(blk));
      i = j;
    }
  }

  // ---- 3c. Add per-step transient workspace [s, s] blocks into the same arena so steps whose streamed peak and
  // workspace peak occur at different steps share one pre-mapped transient pool instead of summing two maxima.
  if (pack_workspace) {
    for (int s = 0; s < n_steps; ++s) {
      const uint64_t ws_b = walk.steps[size_t(s)].workspace_bytes;
      if (ws_b == 0) continue;
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      blk.acquire_step = s;
      blk.first_live_step = s;
      blk.release_step = s;
      blk.from_pull = false;
      blk.workspace_step = s;
      blk.total_bytes = ws_b;
      blocks.push_back(std::move(blk));
    }
  }

  // ---- 4. Assign non-overlapping aligned offsets to all AllocationBlocks
  const uint64_t align = options.alignment_bytes;
  uint64_t max_end = 0;

  if (options.strategy == StreamArenaStrategy::step_order_first_fit) {
    // Process steps in order: -1 (pull_before_first), then 0..n_steps-1.
    std::map<int, std::vector<int>> blocks_at_acquire;
    for (const AllocationBlock& b : blocks) blocks_at_acquire[b.acquire_step].push_back(b.block_id);
    std::vector<int> active;
    std::vector<std::pair<uint64_t, uint64_t>> occupied;

    for (auto& [acq, b_ids] : blocks_at_acquire) {
      const int live_start = std::max(acq, 0);
      // Free blocks whose release_step < live_start (closed intervals: release at s stays live through step s).
      active.erase(std::remove_if(active.begin(), active.end(),
                                  [&](int bid) { return blocks[size_t(bid)].release_step < live_start; }),
                   active.end());
      // Place larger blocks acquired at the same step first to avoid tiny objects pinning low offsets.
      std::sort(b_ids.begin(), b_ids.end(), [&](int a, int b) {
        const auto& ba = blocks[size_t(a)];
        const auto& bb = blocks[size_t(b)];
        if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
        return ba.block_id < bb.block_id;
      });
      for (int bid : b_ids) {
        AllocationBlock& blk = blocks[size_t(bid)];
        occupied.clear();
        occupied.reserve(active.size());
        for (int aid : active) {
          const AllocationBlock& other = blocks[size_t(aid)];
          occupied.push_back({other.arena_offset, other.arena_offset + other.total_bytes});
        }
        blk.arena_offset = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
        max_end = std::max(max_end, blk.arena_offset + blk.total_bytes);
        active.push_back(bid);
      }
    }
  } else {
    // Offline static interval packing: evaluate two deterministic orders — (1) largest-first (bytes desc,
    // duration desc) and (2) longest-first (duration desc, bytes desc) — and keep whichever packs into the
    // smaller arena. Long-lived row_result bands packed first form flat shelves at low offsets so single-step
    // [s, s] workspaces drop cleanly atop each step's ceiling without cross-step height fragmentation; when
    // workspaces dominate without long shelves, largest-first wins.
    // pack_mode: 0 = size-first, 1 = duration-first, 2 = reverse-step (release_step desc, propagates pinned suffix parity).
    auto pack_order = [&](const std::vector<AllocationBlock>& pack_blocks,
                          const std::vector<std::pair<int, uint64_t>>& pinned, int pack_mode,
                          bool avoid_wb_overlap, uint64_t cap_end, std::vector<uint64_t>* out_offsets,
                          size_t* out_wb_overlaps) -> uint64_t {
      std::vector<uint8_t> is_pinned(pack_blocks.size(), 0);
      for (const auto& [pid, _] : pinned) is_pinned[size_t(pid)] = 1;
      std::vector<int> order;
      order.reserve(pack_blocks.size() - pinned.size());
      for (size_t i = 0; i < pack_blocks.size(); ++i) {
        if (!is_pinned[i]) order.push_back(int(i));
      }
      std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto& ba = pack_blocks[size_t(a)];
        const auto& bb = pack_blocks[size_t(b)];
        const int dur_a = ba.release_step - ba.first_live_step;
        const int dur_b = bb.release_step - bb.first_live_step;
        if (pack_mode == 2) {
          if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        } else if (pack_mode == 1) {
          if (dur_a != dur_b) return dur_a > dur_b;
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        } else {
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
          if (dur_a != dur_b) return dur_a > dur_b;
        }
        if (ba.first_live_step != bb.first_live_step) return ba.first_live_step < bb.first_live_step;
        return ba.block_id < bb.block_id;
      });

      out_offsets->assign(pack_blocks.size(), 0);
      // A capped caller (cap_end > 0) rejects any packing that ends past cap_end, and end_max only grows: stop at the
      // first block that crosses it.
      const bool capped = cap_end > 0;
      // Every block lives in 0 <= first_live_step <= release_step < n_steps (a lifetime is released at or after the
      // step that opens it).  Step-indexed overlap lookup (bit-identical to scanning all placed blocks, O(active/step)
      // instead of O(B^2)): short-span blocks live in `short_at_step[L..R]`, long-span blocks in `long_placed`.
      constexpr int kShortSpanMax = 64;
      struct PlacedSpan {
        int first_live_step = 0;
        int release_step = 0;
        Interval bytes;
      };
      std::vector<std::vector<int>> short_at_step(size_t(std::max(n_steps, 0)));
      std::vector<PlacedSpan> long_placed;
      std::vector<std::vector<int>> starts_at_step;
      std::vector<std::vector<int>> wb_releases_at_step;
      if ((avoid_wb_overlap || out_wb_overlaps) && n_steps > 0) {
        starts_at_step.resize(size_t(n_steps));
        if (avoid_wb_overlap) wb_releases_at_step.resize(size_t(n_steps));
      }
      uint64_t end_max = 0;
      // Promoted pinned blocks sit at their fixed decode slots, held through n_steps - 1 so no later step's pull,
      // allocate, or workspace overwrites them before the pass finishes.  Every other block is released by then, so a
      // pinned block is live beside block b exactly when it is first live by b's release_step: b sees the union of
      // those slots, merged once per step (first fit depends only on that union).
      std::vector<std::vector<Interval>> pinned_unions;  // one per step where more pinned blocks become live
      std::vector<int> pinned_union_at;                  // per step: the pinned_unions entry live by then (-1: none)
      if (!pinned.empty()) {
        std::vector<std::vector<Interval>> first_live_at(size_t(std::max(n_steps, 0)));
        for (const auto& [bid, fixed_off] : pinned) {
          const AllocationBlock& blk = pack_blocks[size_t(bid)];
          (*out_offsets)[size_t(bid)] = fixed_off;
          end_max = std::max(end_max, fixed_off + blk.total_bytes);
          if (capped && end_max > cap_end) return end_max;
          first_live_at[size_t(blk.first_live_step)].push_back({fixed_off, fixed_off + blk.total_bytes});
          if (!starts_at_step.empty()) starts_at_step[size_t(blk.first_live_step)].push_back(bid);
        }
        pinned_union_at.assign(size_t(n_steps), -1);
        for (int s = 0; s < n_steps; ++s) {
          const std::vector<Interval>& fresh = first_live_at[size_t(s)];
          if (!fresh.empty()) {
            std::vector<Interval> merged = pinned_unions.empty() ? std::vector<Interval>{} : pinned_unions.back();
            merged.insert(merged.end(), fresh.begin(), fresh.end());
            merge_intervals(merged);
            pinned_unions.push_back(std::move(merged));
          }
          pinned_union_at[size_t(s)] = int(pinned_unions.size()) - 1;
        }
      }

      std::vector<uint32_t> seen(pack_blocks.size(), 0);
      uint32_t stamp = 0;

      std::vector<Interval> occupied;
      std::vector<Interval> occupied_wb;
      for (int bid : order) {
        const AllocationBlock& blk = pack_blocks[size_t(bid)];
        occupied.clear();
        if (!pinned_union_at.empty()) {
          const int u = pinned_union_at[size_t(blk.release_step)];
          if (u >= 0) occupied.assign(pinned_unions[size_t(u)].begin(), pinned_unions[size_t(u)].end());
        }
        for (const PlacedSpan& other : long_placed) {
          if (other.first_live_step <= blk.release_step && blk.first_live_step <= other.release_step) {
            occupied.push_back(other.bytes);
          }
        }
        ++stamp;
        if (stamp == 0) {
          std::fill(seen.begin(), seen.end(), 0);
          stamp = 1;
        }
        for (int s = blk.first_live_step; s <= blk.release_step; ++s) {
          for (int pid : short_at_step[size_t(s)]) {
            if (seen[size_t(pid)] == stamp) continue;
            seen[size_t(pid)] = stamp;
            const uint64_t off = (*out_offsets)[size_t(pid)];
            occupied.push_back({off, off + pack_blocks[size_t(pid)].total_bytes});
          }
        }
        if (avoid_wb_overlap) {
          // Soft write-back drain anti-overlap: a piece written back at end of step s is read by async D2H during
          // step s+1. Keeping step s+1's workspace/allocate disjoint from step s's write-back bytes avoids
          // cudaStreamWaitEvent(compute_stream_, wb_done_[s]) without growing arena_bytes past cap_end.
          // Neither list holds a block live beside blk (one starts after its release, the other ends before its first
          // step), and no block is in both.
          occupied_wb = occupied;
          auto add_wb = [&](int pid) {
            const uint64_t off = (*out_offsets)[size_t(pid)];
            occupied_wb.push_back({off, off + pack_blocks[size_t(pid)].total_bytes});
          };
          if (blk.has_write_back && blk.release_step + 1 < n_steps) {
            for (int pid : starts_at_step[size_t(blk.release_step + 1)]) add_wb(pid);
          }
          if (blk.first_live_step > 0) {
            for (int pid : wb_releases_at_step[size_t(blk.first_live_step - 1)]) add_wb(pid);
          }
        }
        uint64_t off = 0;
        if (avoid_wb_overlap && occupied_wb.size() > occupied.size()) {
          const uint64_t cand = lowest_free_aligned_offset(occupied_wb, blk.total_bytes, align);
          if (cand + blk.total_bytes <= cap_end) {
            off = cand;
          } else {
            off = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
          }
        } else {
          off = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
        }
        (*out_offsets)[size_t(bid)] = off;
        end_max = std::max(end_max, off + blk.total_bytes);
        if (capped && end_max > cap_end) return end_max;
        if (blk.release_step - blk.first_live_step <= kShortSpanMax) {
          for (int s = blk.first_live_step; s <= blk.release_step; ++s) short_at_step[size_t(s)].push_back(bid);
        } else {
          long_placed.push_back({blk.first_live_step, blk.release_step, {off, off + blk.total_bytes}});
        }
        if (!starts_at_step.empty()) {
          starts_at_step[size_t(blk.first_live_step)].push_back(bid);
          if (avoid_wb_overlap && blk.has_write_back) wb_releases_at_step[size_t(blk.release_step)].push_back(bid);
        }
      }
      if (out_wb_overlaps) {
        size_t ovs = 0;
        for (size_t i = 0; i < pack_blocks.size(); ++i) {
          if (!pack_blocks[i].has_write_back) continue;
          const int next_s = pack_blocks[i].release_step + 1;
          if (next_s < 0 || next_s >= n_steps) continue;
          const uint64_t a0 = (*out_offsets)[i];
          const uint64_t a1 = a0 + pack_blocks[i].total_bytes;
          for (int j : starts_at_step[size_t(next_s)]) {
            const uint64_t b0 = (*out_offsets)[size_t(j)];
            const uint64_t b1 = b0 + pack_blocks[size_t(j)].total_bytes;
            if (a0 < b1 && b0 < a1) ++ovs;
          }
        }
        *out_wb_overlaps = ovs;
      }
      return end_max;
    };

    const std::vector<std::pair<int, uint64_t>> no_pinned;
    std::vector<uint64_t> off_size, off_dur;
    size_t wb_ov_size = 0, wb_ov_dur = 0;
    size_t* wb_ptr_size = options.optimize_wb_overlap ? &wb_ov_size : nullptr;
    size_t* wb_ptr_dur = options.optimize_wb_overlap ? &wb_ov_dur : nullptr;
    const uint64_t end_size =
        pack_order(blocks, no_pinned, /*pack_mode=*/0, /*avoid_wb_overlap=*/false, 0, &off_size, wb_ptr_size);
    const uint64_t end_dur =
        pack_order(blocks, no_pinned, /*pack_mode=*/1, /*avoid_wb_overlap=*/false, 0, &off_dur, wb_ptr_dur);
    const uint64_t cap_end = std::min(end_size, end_dur);
    if (!emit && !options.optimize_wb_overlap) {
      plan.arena_bytes = carried_prefix + align_up(cap_end, align);
      return plan;
    }
    std::vector<uint64_t> best_off = (end_dur < end_size) ? std::move(off_dur) : std::move(off_size);
    size_t best_wb_ov = (end_dur < end_size) ? wb_ov_dur : wb_ov_size;
    max_end = cap_end;

    // Zero-growth write-back anti-overlap refinement: re-pack within the exact same cap_end to eliminate
    // compute_stream_ -> wb_done_ stalls on steps with slack inside the pre-mapped arena.
    if (options.optimize_wb_overlap && best_wb_ov > 0) {
      for (int mode : {1, 0}) {
        std::vector<uint64_t> cand_off;
        size_t cand_ov = 0;
        const uint64_t cand_end =
            pack_order(blocks, no_pinned, mode, /*avoid_wb_overlap=*/true, cap_end, &cand_off, &cand_ov);
        if (cand_end <= cap_end && (cand_ov < best_wb_ov || (cand_ov == best_wb_ov && cand_end < max_end))) {
          best_off = std::move(cand_off);
          best_wb_ov = cand_ov;
          max_end = cand_end;
        }
      }
    }

    // Zero-growth in-place promotion refinement: pin the largest suffix of late-step decode-resident pulls at their
    // exact decode slot S.offset (with occupancy held through n_steps - 1) without growing arena_bytes past cap_end.
    if (emit && options.decode_layout && options.decode_layout->valid && !options.decode_layout->slots.empty() &&
        n_steps > 0) {
      std::vector<int> last_rel(m.objects.size(), -1);
      for (const StreamLifetime& lt : plan.lifetimes) {
        if (lt.object >= 0 && size_t(lt.object) < last_rel.size()) {
          last_rel[size_t(lt.object)] = std::max(last_rel[size_t(lt.object)], lt.release_step);
        }
      }
      // Per object id: its decode slot (the first one listed for it), or none.
      std::vector<const PoolSlotLayout*> dec_slot(m.objects.size(), nullptr);
      for (const PoolSlotLayout& s : options.decode_layout->slots) {
        if (s.object_id >= 0 && size_t(s.object_id) < dec_slot.size() && dec_slot[size_t(s.object_id)] == nullptr) {
          dec_slot[size_t(s.object_id)] = &s;
        }
      }

      struct PromCand {
        int lid = -1;
        int first_live_step = 0;
        uint64_t rel_offset = 0;  // relative to carried_prefix
      };
      std::vector<PromCand> cands;
      // A probe of k candidates fails when some step holds more than cap_end live bytes, provided the candidates'
      // slots are disjoint (every block live at one step then sits apart inside [0, cap_end)) and every block a
      // candidate splits has one first_live_step and release_step and no gap across its members (splitting it then
      // keeps every step's live bytes, and the pin adds the lifetime's bytes from release_step + 1 to n_steps - 1).
      bool volume_bound_holds = true;
      for (const AllocationBlock& blk : blocks) {
        if (blk.workspace_step >= 0 || blk.sparse || !blk.from_pull || blk.lifetime_ids.empty()) continue;
        const size_t cands_before = cands.size();
        bool uniform = true;
        uint64_t member_bytes = 0;
        for (int lid : blk.lifetime_ids) {
          const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
          uniform = uniform && lt.first_live_step == blk.first_live_step && lt.release_step == blk.release_step;
          member_bytes += lt.bytes;
          if (!lt.from_pull || lt.slice != 0 || lt.piece_offset != 0 || lt.bytes == 0 ||
              lt.bytes != m.objects[size_t(lt.object)].bytes || lt.release_step != last_rel[size_t(lt.object)]) {
            continue;
          }
          if (dec_slot[size_t(lt.object)] == nullptr) continue;
          const PoolSlotLayout& s = *dec_slot[size_t(lt.object)];
          if (s.bytes != lt.bytes || s.offset < carried_prefix) continue;
          const uint64_t rel = s.offset - carried_prefix;
          if ((rel % align) != 0 || rel + s.bytes > cap_end) continue;
          cands.push_back({lid, lt.first_live_step, rel});
        }
        if (cands.size() > cands_before && (!uniform || member_bytes != blk.total_bytes)) volume_bound_holds = false;
      }
      std::sort(cands.begin(), cands.end(), [](const PromCand& a, const PromCand& b) {
        if (a.first_live_step != b.first_live_step) return a.first_live_step > b.first_live_step;
        if (a.rel_offset != b.rel_offset) return a.rel_offset < b.rel_offset;
        return a.lid < b.lid;
      });
      if (!cands.empty()) {
        if (volume_bound_holds) {
          std::vector<Interval> slots;
          slots.reserve(cands.size());
          for (const PromCand& c : cands) {
            slots.push_back({c.rel_offset, c.rel_offset + plan.lifetimes[size_t(c.lid)].bytes});
          }
          std::sort(slots.begin(), slots.end());
          for (size_t i = 1; i < slots.size() && volume_bound_holds; ++i) {
            volume_bound_holds = slots[i].first >= slots[i - 1].second;
          }
        }
        size_t volume_max_k = cands.size();
        if (volume_bound_holds) {
          std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
          for (const AllocationBlock& blk : blocks) {
            step_diff[size_t(blk.first_live_step)] += int64_t(blk.total_bytes);
            step_diff[size_t(blk.release_step) + 1] -= int64_t(blk.total_bytes);
          }
          std::vector<uint64_t> step_live(size_t(n_steps), 0);
          int64_t live = 0;
          for (int s = 0; s < n_steps; ++s) {
            live += step_diff[size_t(s)];
            step_live[size_t(s)] = uint64_t(live);
          }
          for (size_t i = 0; i < cands.size() && volume_max_k == cands.size(); ++i) {
            const StreamLifetime& lt = plan.lifetimes[size_t(cands[i].lid)];
            for (int s = lt.release_step + 1; s < n_steps; ++s) {
              step_live[size_t(s)] += lt.bytes;
              if (step_live[size_t(s)] > cap_end) volume_max_k = i;
            }
          }
        }

        constexpr uint64_t kUnpromoted = ~uint64_t(0);
        std::vector<uint64_t> promoted_at(plan.lifetimes.size(), kUnpromoted);  // rel slot offset per lifetime id
        // Packing reads no member lists, so the search's probes copy blocks without theirs.
        std::vector<AllocationBlock> blocks_without_members = blocks;
        for (AllocationBlock& blk : blocks_without_members) blk.lifetime_ids = {};
        // Without `polish`, stops at the first packing order that fits (the search only asks whether k fits);
        // with it, keeps the order with the fewest write-back overlaps, then the lowest end, and the member lists.
        auto try_promote = [&](size_t k, bool polish, std::vector<AllocationBlock>* out_blks,
                               std::vector<uint64_t>* out_offs, uint64_t* out_end) -> bool {
          if (k > volume_max_k) return false;
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = cands[i].rel_offset;
          auto promoted = [&](int lid) { return promoted_at[size_t(lid)] != kUnpromoted; };

          std::vector<AllocationBlock> trial_blocks;
          trial_blocks.reserve(blocks.size() + k);
          std::vector<std::pair<int, uint64_t>> pinned_vec;
          pinned_vec.reserve(k);

          for (size_t b = 0; b < blocks.size(); ++b) {
            const AllocationBlock& blk = blocks[b];
            if (std::none_of(blk.lifetime_ids.begin(), blk.lifetime_ids.end(), promoted)) {
              AllocationBlock copy = polish ? blk : blocks_without_members[b];
              copy.block_id = int(trial_blocks.size());
              trial_blocks.push_back(std::move(copy));
              continue;
            }
            // Split coalesced block into maximal unpromoted contiguous runs (keeping slab adjacency) and standalone
            // pinned blocks for each promoted lifetime.
            size_t i = 0;
            while (i < blk.lifetime_ids.size()) {
              const int lid = blk.lifetime_ids[i];
              if (promoted(lid)) {
                const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
                AllocationBlock pblk;
                pblk.block_id = int(trial_blocks.size());
                pblk.acquire_step = lt.acquire_step;
                pblk.first_live_step = lt.first_live_step;
                pblk.release_step = lt.release_step;
                pblk.from_pull = true;
                pblk.has_write_back = lifetime_has_wb[size_t(lid)] != 0;
                pblk.total_bytes = lt.bytes;
                if (polish) pblk.lifetime_ids.push_back(lid);
                pinned_vec.push_back({pblk.block_id, promoted_at[size_t(lid)]});
                trial_blocks.push_back(std::move(pblk));
                ++i;
              } else {
                AllocationBlock run;
                run.block_id = int(trial_blocks.size());
                const StreamLifetime& first_lt = plan.lifetimes[size_t(lid)];
                run.acquire_step = first_lt.acquire_step;
                run.first_live_step = first_lt.first_live_step;
                run.release_step = first_lt.release_step;
                run.from_pull = first_lt.from_pull;
                while (i < blk.lifetime_ids.size() && !promoted(blk.lifetime_ids[i])) {
                  const int rlid = blk.lifetime_ids[i];
                  const StreamLifetime& rlt = plan.lifetimes[size_t(rlid)];
                  if (polish) run.lifetime_ids.push_back(rlid);
                  run.total_bytes += rlt.bytes;
                  run.acquire_step = std::min(run.acquire_step, rlt.acquire_step);
                  run.first_live_step = std::min(run.first_live_step, rlt.first_live_step);
                  run.from_pull = run.from_pull && rlt.from_pull;
                  run.has_write_back = run.has_write_back || (lifetime_has_wb[size_t(rlid)] != 0);
                  ++i;
                }
                trial_blocks.push_back(std::move(run));
              }
            }
          }
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = kUnpromoted;

          uint64_t best_cand_end = UINT64_MAX;
          size_t best_cand_ov = SIZE_MAX;
          std::vector<uint64_t> best_cand_off;
          for (int mode : {2, 1, 0}) {
            std::vector<uint64_t> cand_off;
            size_t cand_ov = 0;
            size_t* ov_ptr = options.optimize_wb_overlap ? &cand_ov : nullptr;
            const uint64_t cand_end = pack_order(trial_blocks, pinned_vec, mode, options.optimize_wb_overlap,
                                                 cap_end, &cand_off, ov_ptr);
            if (cand_end <= cap_end && (!options.optimize_wb_overlap || cand_ov <= best_wb_ov)) {
              if (!polish) return true;
              if (cand_ov < best_cand_ov || (cand_ov == best_cand_ov && cand_end < best_cand_end)) {
                best_cand_end = cand_end;
                best_cand_ov = cand_ov;
                best_cand_off = std::move(cand_off);
              }
            }
          }
          if (best_cand_end > cap_end) return false;
          *out_blks = std::move(trial_blocks);
          *out_offs = std::move(best_cand_off);
          *out_end = best_cand_end;
          return true;
        };

        size_t lo = 0, hi = cands.size();
        while (lo < hi) {
          const size_t mid = lo + (hi - lo + 1) / 2;
          if (try_promote(mid, /*polish=*/false, nullptr, nullptr, nullptr)) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        if (lo > 0) {
          // The search's last fitting probe was k = lo: pack it again, keeping its best packing order.
          std::vector<AllocationBlock> prom_blocks;
          std::vector<uint64_t> prom_off;
          uint64_t prom_end = 0;
          if (try_promote(lo, /*polish=*/true, &prom_blocks, &prom_off, &prom_end)) {
            blocks = std::move(prom_blocks);
            best_off = std::move(prom_off);
            max_end = prom_end;
          }
        }
      }
    }
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i].arena_offset = best_off[i];
  }

  if (carried_prefix > 0) {
    for (AllocationBlock& blk : blocks) blk.arena_offset += carried_prefix;
  }
  plan.arena_bytes = carried_prefix + align_up(max_end, align);
  if (!emit) return plan;

  // ---- 5. Propagate offsets to member lifetimes (back-to-back inside coalesced/contiguous blocks) and emit copies
  for (const AllocationBlock& blk : blocks) {
    if (blk.workspace_step >= 0) {
      plan.step_workspace_offsets[size_t(blk.workspace_step)] = blk.arena_offset;
      continue;
    }
    uint64_t cursor = blk.arena_offset;
    bool all_pull = true;
    int common_acq = plan.lifetimes[size_t(blk.lifetime_ids.front())].acquire_step;
    bool same_acq = true;
    for (int lid : blk.lifetime_ids) {
      StreamLifetime& lt = plan.lifetimes[size_t(lid)];
      if (blk.sparse) {
        const auto& first = plan.lifetimes[size_t(blk.lifetime_ids.front())];
        cursor = blk.arena_offset + (lt.piece_offset - first.piece_offset);
      }
      lt.arena_offset = cursor;
      lt.coalesced_block_id = blk.block_id;
      cursor += lt.bytes;
      all_pull = all_pull && lt.from_pull;
      same_acq = same_acq && (lt.acquire_step == common_acq);
    }
    if (all_pull && same_acq && !blk.sparse) {
      CoalescedCopy copy;
      copy.acquire_step = common_acq;
      copy.release_step = blk.release_step;
      copy.arena_offset = blk.arena_offset;
      copy.bytes = blk.total_bytes;
      copy.first_object = plan.lifetimes[size_t(blk.lifetime_ids.front())].object;
      copy.object_count = int(blk.lifetime_ids.size());
      copy.lifetime_ids = blk.lifetime_ids;
      if (common_acq < 0) {
        plan.pull_before_first_copies.push_back(std::move(copy));
      } else {
        plan.step_pull_copies[size_t(common_acq)].push_back(std::move(copy));
      }
      ++plan.coalesced_pull_copies;
    } else {
      // Mixed or sparse run. Never copy the allocated tail or gaps between the pulled intervals.
      for (int lid : blk.lifetime_ids) {
        const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
        if (!lt.from_pull) continue;
        CoalescedCopy copy;
        copy.acquire_step = lt.acquire_step;
        copy.release_step = lt.release_step;
        copy.arena_offset = lt.arena_offset;
        copy.bytes = lt.bytes;
        copy.first_object = lt.object;
        copy.object_count = 1;
        copy.lifetime_ids = {lid};
        if (lt.acquire_step < 0) {
          plan.pull_before_first_copies.push_back(std::move(copy));
        } else {
          plan.step_pull_copies[size_t(lt.acquire_step)].push_back(std::move(copy));
        }
        ++plan.coalesced_pull_copies;
      }
    }
  }

  // Deterministic copy order per step (ascending arena_offset).
  auto sort_copies = [](std::vector<CoalescedCopy>& cs) {
    std::sort(cs.begin(), cs.end(), [](const CoalescedCopy& a, const CoalescedCopy& b) {
      if (a.arena_offset != b.arena_offset) return a.arena_offset < b.arena_offset;
      return a.first_object < b.first_object;
    });
  };
  sort_copies(plan.pull_before_first_copies);
  for (auto& cs : plan.step_pull_copies) sort_copies(cs);

  return plan;
}

}  // namespace

StreamArenaPlan plan_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                  const StreamArenaOptions& options) {
  return pack_stream_arena(m, wp, walk, options, true);
}

StreamArenaSize measure_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                     const StreamArenaOptions& options) {
  const auto p = pack_stream_arena(m, wp, walk, options, false);
  return {p.valid, p.arena_bytes, p.peak_streamed_bytes, p.peak_transient_bytes};
}

bool validate_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                           const StreamArenaPlan& plan, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  if (!plan.valid) return fail("plan marked invalid: " + plan.error);
  if (!walk.valid) return fail("walk marked invalid");
  if (wp.keep.size() != m.objects.size()) return fail("WalkPlan::keep mismatch");
  if (!is_power_of_two(plan.alignment_bytes)) return fail("alignment_bytes is not a power of two");
  if (plan.carried_prefill_bytes % plan.alignment_bytes != 0)
    return fail("carried_prefill_bytes is not aligned to alignment_bytes");
  if (plan.arena_bytes < plan.carried_prefill_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < carried_prefill_bytes (" +
                std::to_string(plan.carried_prefill_bytes) + ")");
  }
  if (plan.arena_bytes < plan.peak_streamed_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < peak_streamed_bytes (" +
                std::to_string(plan.peak_streamed_bytes) + ")");
  }
  if (plan.arena_bytes < plan.peak_transient_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < peak_transient_bytes (" +
                std::to_string(plan.peak_transient_bytes) + ")");
  }

  const int n_steps = int(walk.steps.size());
  if (plan.step_workspace_offsets.size() != size_t(n_steps)) {
    return fail("step_workspace_offsets size mismatch");
  }
  std::vector<uint64_t> step_sum(size_t(n_steps), 0);

  // Check bounds and accumulate per-step live sum.
  std::unordered_map<int, uint64_t> block_min_offset;
  struct RunKey {
    int object, slice, release_step;
    bool operator==(const RunKey& o) const {
      return object == o.object && slice == o.slice && release_step == o.release_step;
    }
  };
  struct RunKeyHash {
    size_t operator()(const RunKey& k) const {
      return std::hash<uint64_t>{}((uint64_t(uint32_t(k.object)) << 32) ^ (uint64_t(uint32_t(k.slice)) << 20) ^
                                   uint64_t(uint32_t(k.release_step)));
    }
  };
  std::unordered_map<RunKey, const StreamLifetime*, RunKeyHash> first_piece;
  first_piece.reserve(plan.lifetimes.size());
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.object < 0 || size_t(lt.object) >= m.objects.size()) return fail("lifetime has invalid object id");
    if (!keep_in_arena(wp.keep[size_t(lt.object)], plan.include_lent))
      return fail("non-streamed object placed in streaming arena");
    if (!kind_in_mask(m.objects[size_t(lt.object)].kind, plan.object_kind_mask))
      return fail("filtered-out object kind placed in streaming arena");
    if (lt.first_live_step < 0 || lt.release_step < lt.first_live_step || lt.release_step >= n_steps) {
      return fail("lifetime step range out of bounds on object " + m.objects[size_t(lt.object)].name);
    }
    if (lt.arena_offset < plan.carried_prefill_bytes) {
      return fail("lifetime offset overlaps carried_prefill_bytes prefix on object " +
                  m.objects[size_t(lt.object)].name);
    }
    if (lt.arena_offset > plan.arena_bytes || lt.bytes > plan.arena_bytes - lt.arena_offset) {
      return fail("lifetime range exceeds arena_bytes on object " + m.objects[size_t(lt.object)].name);
    }
    const auto [pos, inserted] = first_piece.emplace(RunKey{lt.object, lt.slice, lt.release_step}, &lt);
    if (!inserted) {
      const StreamLifetime& first = *pos->second;
      if (lt.arena_offset - first.arena_offset != lt.piece_offset - first.piece_offset)
        return fail("nonlinear address layout on object " + m.objects[size_t(lt.object)].name);
    }
    auto it = block_min_offset.find(lt.coalesced_block_id);
    if (it == block_min_offset.end() || lt.arena_offset < it->second) {
      block_min_offset[lt.coalesced_block_id] = lt.arena_offset;
    }
    for (int s = lt.first_live_step; s <= lt.release_step; ++s) {
      step_sum[size_t(s)] += lt.bytes;
    }
  }

  for (int s = 0; s < n_steps; ++s) {
    const uint64_t ws_b = walk.steps[size_t(s)].workspace_bytes;
    const uint64_t ws_off = plan.step_workspace_offsets[size_t(s)];
    if (plan.include_workspace && ws_b > 0) {
      if (ws_off == ~uint64_t(0)) return fail("step " + std::to_string(s) + " missing workspace arena offset");
      if (ws_off % plan.alignment_bytes != 0)
        return fail("step " + std::to_string(s) + " workspace arena offset is not aligned");
      if (ws_off < plan.carried_prefill_bytes)
        return fail("step " + std::to_string(s) + " workspace arena offset overlaps carried_prefill_bytes prefix");
      if (ws_off > plan.arena_bytes || ws_b > plan.arena_bytes - ws_off)
        return fail("step " + std::to_string(s) + " workspace range exceeds arena_bytes");
      step_sum[size_t(s)] += ws_b;
    } else if (ws_off != ~uint64_t(0)) {
      return fail("step " + std::to_string(s) + " has unexpected workspace arena offset");
    }
  }

  // Name the lowest misaligned block id, whatever order the map holds them in.
  bool any_misaligned = false;
  int misaligned_block = 0;
  for (const auto& [bid, base_off] : block_min_offset) {
    if (base_off % plan.alignment_bytes != 0 && (!any_misaligned || bid < misaligned_block)) {
      any_misaligned = true;
      misaligned_block = bid;
    }
  }
  if (any_misaligned) {
    return fail("allocation block " + std::to_string(misaligned_block) + " base offset is not aligned");
  }

  if (plan.object_kind_mask == ~0u) {
    for (int s = 0; s < n_steps; ++s) {
      const uint64_t want = walk.steps[size_t(s)].streamed_bytes + walk.steps[size_t(s)].prefetch_bytes +
                            (plan.include_lent ? walk.steps[size_t(s)].lent_bytes : 0) +
                            (plan.include_workspace ? walk.steps[size_t(s)].workspace_bytes : 0);
      // Gaps between planes reserve address space but have no pull or allocate lifetime.
      step_sum[size_t(s)] += walk.steps[size_t(s)].streamed_padding_bytes;
      if (step_sum[size_t(s)] != want) {
        return fail("step " + std::to_string(s) + " transient live sum (" + std::to_string(step_sum[size_t(s)]) +
                    ") != walk streamed+prefetch+lent+workspace (" + std::to_string(want) + ")");
      }
    }
  }

  // Check coalesced copies: base alignment (for multi-object or block-start copies), exact back-to-back layout,
  // ascending slab/model order within the same host tier, and full pull coverage.
  const std::vector<int> slab_rank = compute_expert_slab_ranks(m, wp);
  std::vector<uint8_t> covered_pull(plan.lifetimes.size(), 0);
  auto check_copy_list = [&](const std::vector<CoalescedCopy>& copies, int expected_acquire) -> bool {
    for (const CoalescedCopy& c : copies) {
      if (c.acquire_step != expected_acquire) return fail("copy acquire_step mismatch");
      if (c.lifetime_ids.empty()) return fail("empty coalesced copy");
      const int first_bid = plan.lifetimes[size_t(c.lifetime_ids.front())].coalesced_block_id;
      if (c.lifetime_ids.size() > 1 && c.arena_offset % plan.alignment_bytes != 0) {
        return fail("coalesced copy base offset is not aligned");
      }
      if (c.arena_offset == block_min_offset[first_bid] && c.arena_offset % plan.alignment_bytes != 0) {
        return fail("block-start copy base offset is not aligned");
      }
      uint64_t cursor = c.arena_offset;
      for (size_t i = 0; i < c.lifetime_ids.size(); ++i) {
        const int lid = c.lifetime_ids[i];
        if (lid < 0 || size_t(lid) >= plan.lifetimes.size()) return fail("copy references out-of-range lifetime");
        if (covered_pull[size_t(lid)]) return fail("lifetime appears in more than one coalesced copy");
        covered_pull[size_t(lid)] = 1;
        const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
        if (!lt.from_pull || lt.acquire_step != expected_acquire || lt.release_step != c.release_step) {
          return fail("coalesced copy member lifetime step mismatch");
        }
        if (lt.arena_offset != cursor) {
          return fail("coalesced copy members are not strictly back-to-back in arena");
        }
        if (i > 0) {
          const int prev_oid = plan.lifetimes[size_t(c.lifetime_ids[i - 1])].object;
          const int cur_oid = lt.object;
          const ResourceObject& prev_obj = m.objects[size_t(prev_oid)];
          const ResourceObject& cur_obj = m.objects[size_t(cur_oid)];
          const bool same_tier_layer =
              (prev_obj.kind == ObjectKind::expert_group && cur_obj.kind == ObjectKind::expert_group &&
               prev_obj.owner.kind == OwnerKind::layer && cur_obj.owner.kind == OwnerKind::layer &&
               prev_obj.owner.index == cur_obj.owner.index &&
               expert_host_tier(wp, prev_oid) == expert_host_tier(wp, cur_oid));
          const bool slab_adjacent = same_tier_layer && slab_rank[size_t(prev_oid)] >= 0 &&
                                     slab_rank[size_t(cur_oid)] == slab_rank[size_t(prev_oid)] + 1;
          if (!slab_adjacent && !are_experts_adjacent(prev_obj, cur_obj)) {
            return fail("coalesced copy members are not adjacent in slab or model order");
          }
        }
        cursor += lt.bytes;
      }
      if (cursor - c.arena_offset != c.bytes) return fail("coalesced copy byte total mismatch");
    }
    return true;
  };
  if (!check_copy_list(plan.pull_before_first_copies, -1)) return false;
  if (plan.step_pull_copies.size() != size_t(n_steps)) return fail("step_pull_copies size mismatch");
  for (int s = 0; s < n_steps; ++s) {
    if (!check_copy_list(plan.step_pull_copies[size_t(s)], s)) return false;
  }

  // Every pull lifetime covered once; every standalone allocate lifetime starts on alignment_bytes.
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.from_pull) {
      if (!covered_pull[size_t(lt.id)]) return fail("pull lifetime missing from coalesced copy lists");
    } else if (lt.arena_offset == block_min_offset[lt.coalesced_block_id]) {
      if (lt.arena_offset % plan.alignment_bytes != 0) {
        return fail("allocate lifetime offset is not aligned on object " + m.objects[size_t(lt.object)].name);
      }
    }
  }

  // Pairwise non-overlap check at every step: bucket lifetimes into steps once (O(sum(dur)) instead of O(S * N)).
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> step_ranges(size_t(std::max(n_steps, 0)));
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.bytes == 0) continue;
    const std::pair<uint64_t, uint64_t> iv{lt.arena_offset, lt.arena_offset + lt.bytes};
    const int s0 = std::max(0, lt.first_live_step);
    const int s1 = std::min(n_steps - 1, lt.release_step);
    for (int s = s0; s <= s1; ++s) step_ranges[size_t(s)].push_back(iv);
  }
  for (int s = 0; s < n_steps; ++s) {
    auto& live_ranges = step_ranges[size_t(s)];
    if (plan.include_workspace && walk.steps[size_t(s)].workspace_bytes > 0) {
      const uint64_t ws_off = plan.step_workspace_offsets[size_t(s)];
      live_ranges.push_back({ws_off, ws_off + walk.steps[size_t(s)].workspace_bytes});
    }
    std::sort(live_ranges.begin(), live_ranges.end());
    for (size_t i = 1; i < live_ranges.size(); ++i) {
      if (live_ranges[i].first < live_ranges[i - 1].second) {
        return fail("address overlap at step " + std::to_string(s) + ": [" + std::to_string(live_ranges[i - 1].first) +
                    "," + std::to_string(live_ranges[i - 1].second) + ") overlaps [" +
                    std::to_string(live_ranges[i].first) + "," + std::to_string(live_ranges[i].second) + ")");
      }
    }
  }
  return true;
}

}  // namespace flyx::plan
