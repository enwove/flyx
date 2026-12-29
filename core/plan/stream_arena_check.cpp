// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// validate_stream_arena: everything the executor relies on in a StreamArenaPlan, checked from the plan and its walk
// alone, never from how the packer came to it.
#include <algorithm>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/plan/arena_blocks.h"
#include "core/plan/stream_arena.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

// The pieces of one object that leave together share one linear base.
struct RunKey {
  int object, slice, release_step;
  bool operator==(const RunKey&) const = default;
};
struct RunKeyHash {
  size_t operator()(const RunKey& k) const {
    return std::hash<uint64_t>{}((uint64_t(uint32_t(k.object)) << 32) ^ (uint64_t(uint32_t(k.slice)) << 20) ^
                                 uint64_t(uint32_t(k.release_step)));
  }
};

class ArenaCheck {
 public:
  ArenaCheck(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk, const StreamArenaPlan& plan)
      : m_(m), wp_(wp), walk_(walk), plan_(plan), n_steps_(int(walk.steps.size())) {}

  bool run() {
    return sizes() && lifetimes() && workspaces() && block_alignment() && live_sums() && copies() && coverage() &&
           no_overlap();
  }
  const std::string& error() const { return error_; }

 private:
  bool fail(std::string why) {
    error_ = std::move(why);
    return false;
  }
  static std::string at_step(int s) { return "step " + std::to_string(s); }
  const std::string& name(const StreamLifetime& lt) const { return m_.objects[size_t(lt.object)].name; }
  bool aligned(uint64_t offset) const { return offset % plan_.alignment_bytes == 0; }
  // Whether [offset, offset + bytes) ends inside the arena.
  bool inside(uint64_t offset, uint64_t bytes) const {
    return offset <= plan_.arena_bytes && bytes <= plan_.arena_bytes - offset;
  }

  bool sizes();
  bool lifetimes();
  bool workspaces();
  bool block_alignment();
  bool live_sums();
  bool copies();
  bool copy(const CoalescedCopy& c, int expected_acquire);
  bool coverage();
  bool no_overlap();

  const ResourceManifest& m_;
  const WalkPlan& wp_;
  const WalkResult& walk_;
  const StreamArenaPlan& plan_;
  const int n_steps_;
  std::string error_;

  std::vector<uint64_t> step_sum_;                      // live bytes per step
  std::unordered_map<int, uint64_t> block_min_offset_;  // by block id
  ExpertSlabs slabs_;
  std::vector<uint8_t> covered_pull_;  // per lifetime
};

bool ArenaCheck::sizes() {
  if (!plan_.valid) return fail("plan marked invalid: " + plan_.error);
  if (!walk_.valid) return fail("walk marked invalid");
  if (wp_.keep.size() != m_.objects.size()) return fail("WalkPlan::keep mismatch");
  if (plan_.alignment_bytes == 0 || (plan_.alignment_bytes & (plan_.alignment_bytes - 1)) != 0)
    return fail("alignment_bytes is not a power of two");
  if (!aligned(plan_.carried_prefill_bytes))
    return fail("carried_prefill_bytes is not aligned to alignment_bytes");
  const std::pair<const char*, uint64_t> least[] = {{"carried_prefill_bytes", plan_.carried_prefill_bytes},
                                                    {"peak_streamed_bytes", plan_.peak_streamed_bytes},
                                                    {"peak_transient_bytes", plan_.peak_transient_bytes}};
  for (const auto& [what, bytes] : least) {
    if (plan_.arena_bytes < bytes) {
      return fail("arena_bytes (" + std::to_string(plan_.arena_bytes) + ") < " + what + " (" + std::to_string(bytes) +
                  ")");
    }
  }
  if (plan_.step_workspace_offsets.size() != size_t(n_steps_)) return fail("step_workspace_offsets size mismatch");
  return true;
}

// Each lifetime is one the arena takes, in bounds, and at its object's linear address.
bool ArenaCheck::lifetimes() {
  step_sum_.assign(size_t(n_steps_), 0);
  std::unordered_map<RunKey, const StreamLifetime*, RunKeyHash> first_piece;
  first_piece.reserve(plan_.lifetimes.size());
  for (const StreamLifetime& lt : plan_.lifetimes) {
    if (lt.object < 0 || size_t(lt.object) >= m_.objects.size()) return fail("lifetime has invalid object id");
    if (!keep_in_arena(wp_.keep[size_t(lt.object)], plan_.include_lent))
      return fail("non-streamed object placed in streaming arena");
    if (!kind_in_mask(m_.objects[size_t(lt.object)].kind, plan_.object_kind_mask))
      return fail("filtered-out object kind placed in streaming arena");
    if (lt.first_live_step < 0 || lt.release_step < lt.first_live_step || lt.release_step >= n_steps_)
      return fail("lifetime step range out of bounds on object " + name(lt));
    if (lt.arena_offset < plan_.carried_prefill_bytes)
      return fail("lifetime offset overlaps carried_prefill_bytes prefix on object " + name(lt));
    if (!inside(lt.arena_offset, lt.bytes)) return fail("lifetime range exceeds arena_bytes on object " + name(lt));

    const StreamLifetime& first = *first_piece.emplace(RunKey{lt.object, lt.slice, lt.release_step}, &lt).first->second;
    if (lt.arena_offset - first.arena_offset != lt.piece_offset - first.piece_offset)
      return fail("nonlinear address layout on object " + name(lt));

    uint64_t& lowest = block_min_offset_.emplace(lt.coalesced_block_id, lt.arena_offset).first->second;
    lowest = std::min(lowest, lt.arena_offset);
    for (int s = lt.first_live_step; s <= lt.release_step; ++s) step_sum_[size_t(s)] += lt.bytes;
  }
  return true;
}

bool ArenaCheck::workspaces() {
  for (int s = 0; s < n_steps_; ++s) {
    const uint64_t bytes = walk_.steps[size_t(s)].workspace_bytes;
    const uint64_t offset = plan_.step_workspace_offsets[size_t(s)];
    if (!plan_.include_workspace || bytes == 0) {
      if (offset != ~uint64_t(0)) return fail(at_step(s) + " has unexpected workspace arena offset");
      continue;
    }
    if (offset == ~uint64_t(0)) return fail(at_step(s) + " missing workspace arena offset");
    if (!aligned(offset)) return fail(at_step(s) + " workspace arena offset is not aligned");
    if (offset < plan_.carried_prefill_bytes)
      return fail(at_step(s) + " workspace arena offset overlaps carried_prefill_bytes prefix");
    if (!inside(offset, bytes)) return fail(at_step(s) + " workspace range exceeds arena_bytes");
    step_sum_[size_t(s)] += bytes;
  }
  return true;
}

bool ArenaCheck::block_alignment() {
  // Name the lowest misaligned block id, whatever order the map holds them in.
  const std::pair<const int, uint64_t>* lowest = nullptr;
  for (const auto& block : block_min_offset_) {
    if (!aligned(block.second) && (!lowest || block.first < lowest->first)) lowest = &block;
  }
  return !lowest || fail("allocation block " + std::to_string(lowest->first) + " base offset is not aligned");
}

// What is live at each step is what the walk says is.  A filtered arena holds only part of that.
bool ArenaCheck::live_sums() {
  if (plan_.object_kind_mask != ~0u) return true;
  for (int s = 0; s < n_steps_; ++s) {
    const StepWalk& sw = walk_.steps[size_t(s)];
    const uint64_t want = sw.streamed_bytes + sw.prefetch_bytes + (plan_.include_lent ? sw.lent_bytes : 0) +
                          (plan_.include_workspace ? sw.workspace_bytes : 0);
    // Gaps between planes reserve address space but have no pull or allocate lifetime.
    const uint64_t have = step_sum_[size_t(s)] + sw.streamed_padding_bytes;
    if (have != want) {
      return fail(at_step(s) + " transient live sum (" + std::to_string(have) +
                  ") != walk streamed+prefetch+lent+workspace (" + std::to_string(want) + ")");
    }
  }
  return true;
}

bool ArenaCheck::copies() {
  slabs_ = read_expert_slabs(m_, wp_);
  covered_pull_.assign(plan_.lifetimes.size(), 0);
  for (const CoalescedCopy& c : plan_.pull_before_first_copies) {
    if (!copy(c, -1)) return false;
  }
  if (plan_.step_pull_copies.size() != size_t(n_steps_)) return fail("step_pull_copies size mismatch");
  for (int s = 0; s < n_steps_; ++s) {
    for (const CoalescedCopy& c : plan_.step_pull_copies[size_t(s)]) {
      if (!copy(c, s)) return false;
    }
  }
  return true;
}

// One copy: base alignment (for multi-object or block-start copies), exact back-to-back layout, ascending slab or
// model order within the same host tier.
bool ArenaCheck::copy(const CoalescedCopy& c, int expected_acquire) {
  if (c.acquire_step != expected_acquire) return fail("copy acquire_step mismatch");
  if (c.lifetime_ids.empty()) return fail("empty coalesced copy");
  const int first = c.lifetime_ids.front();
  if (first < 0 || size_t(first) >= plan_.lifetimes.size()) return fail("copy references out-of-range lifetime");
  if (c.lifetime_ids.size() > 1 && !aligned(c.arena_offset)) return fail("coalesced copy base offset is not aligned");
  const int block = plan_.lifetimes[size_t(first)].coalesced_block_id;
  if (c.arena_offset == block_min_offset_[block] && !aligned(c.arena_offset))
    return fail("block-start copy base offset is not aligned");
  uint64_t cursor = c.arena_offset;
  int prev = -1;  // the object before
  for (int id : c.lifetime_ids) {
    if (id < 0 || size_t(id) >= plan_.lifetimes.size()) return fail("copy references out-of-range lifetime");
    if (covered_pull_[size_t(id)]) return fail("lifetime appears in more than one coalesced copy");
    covered_pull_[size_t(id)] = 1;
    const StreamLifetime& lt = plan_.lifetimes[size_t(id)];
    if (!lt.from_pull || lt.acquire_step != expected_acquire || lt.release_step != c.release_step)
      return fail("coalesced copy member lifetime step mismatch");
    if (lt.arena_offset != cursor) return fail("coalesced copy members are not strictly back-to-back in arena");
    if (prev >= 0) {
      const ResourceObject& a = m_.objects[size_t(prev)];
      const ResourceObject& b = m_.objects[size_t(lt.object)];
      const bool same_slab = a.kind == ObjectKind::expert_group && b.kind == ObjectKind::expert_group &&
                             a.owner.kind == OwnerKind::layer && b.owner.kind == OwnerKind::layer &&
                             a.owner.index == b.owner.index &&
                             expert_host_tier(wp_, prev) == expert_host_tier(wp_, lt.object);
      if (!(same_slab && slabs_.adjacent(prev, lt.object)) && !are_experts_adjacent(a, b))
        return fail("coalesced copy members are not adjacent in slab or model order");
    }
    prev = lt.object;
    cursor += lt.bytes;
  }
  if (cursor - c.arena_offset != c.bytes) return fail("coalesced copy byte total mismatch");
  return true;
}

// Every pull lifetime covered once; every standalone allocate lifetime starts on alignment_bytes.
bool ArenaCheck::coverage() {
  for (const StreamLifetime& lt : plan_.lifetimes) {
    if (lt.from_pull) {
      if (!covered_pull_[size_t(lt.id)]) return fail("pull lifetime missing from coalesced copy lists");
    } else if (lt.arena_offset == block_min_offset_[lt.coalesced_block_id] && !aligned(lt.arena_offset)) {
      return fail("allocate lifetime offset is not aligned on object " + name(lt));
    }
  }
  return true;
}

// Pairwise at every step: bucket lifetimes into steps once (O(sum(dur)) instead of O(S * N)).
bool ArenaCheck::no_overlap() {
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> live(static_cast<size_t>(n_steps_));
  for (const StreamLifetime& lt : plan_.lifetimes) {
    if (lt.bytes == 0) continue;
    for (int s = lt.first_live_step; s <= lt.release_step; ++s) {
      live[size_t(s)].push_back({lt.arena_offset, lt.arena_offset + lt.bytes});
    }
  }
  for (int s = 0; s < n_steps_; ++s) {
    auto& ranges = live[size_t(s)];
    const uint64_t workspace = plan_.include_workspace ? walk_.steps[size_t(s)].workspace_bytes : 0;
    if (workspace > 0) {
      const uint64_t offset = plan_.step_workspace_offsets[size_t(s)];
      ranges.push_back({offset, offset + workspace});
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
      if (ranges[i].first < ranges[i - 1].second) {
        auto text = [](const std::pair<uint64_t, uint64_t>& r) {
          return "[" + std::to_string(r.first) + "," + std::to_string(r.second) + ")";
        };
        return fail("address overlap at " + at_step(s) + ": " + text(ranges[i - 1]) + " overlaps " + text(ranges[i]));
      }
    }
  }
  return true;
}

}  // namespace

bool validate_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                           const StreamArenaPlan& plan, std::string* err) {
  ArenaCheck check(m, wp, walk, plan);
  if (check.run()) return true;
  if (err) *err = check.error();
  return false;
}

}  // namespace flyx::plan
