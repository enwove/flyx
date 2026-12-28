// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/stream_arena.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "core/plan/arena_blocks.h"
#include "core/plan/arena_packer.h"
#include "core/plan/arena_promotion.h"

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

StreamArenaPlan refuse(std::string why) {
  StreamArenaPlan p;
  p.valid = false;
  p.error = std::move(why);
  return p;
}

// A pass on its way to a plan: what the arena must hold, and the packing chosen for it.
struct PackedPass {
  StreamArenaPlan plan;  // sizes and peaks; the lifetimes, their offsets and the copies only once written
  PassLifetimes pass;
  ArenaBlocks arena;
  Packing packing;
  uint64_t cap_end = 0;  // where the tightest packing ends: the arena's size but for its prefix and alignment
};

// The pass's peaks, which no arena can be smaller than.  Returns the least a packing may end at: the most bytes its
// blocks hold at one step.
uint64_t read_peaks(const WalkResult& walk, const StreamArenaOptions& options, const PassLifetimes& pass,
                    StreamArenaPlan& plan) {
  const size_t n_steps = walk.steps.size();
  std::vector<int64_t> change(n_steps + 1, 0);
  for (const StreamLifetime& lt : pass.all) {
    change[size_t(lt.first_live_step)] += int64_t(lt.bytes);
    change[size_t(lt.release_step) + 1] -= int64_t(lt.bytes);
  }
  uint64_t least = 0;
  int64_t live = 0;
  for (size_t s = 0; s < n_steps; ++s) {
    const StepWalk& sw = walk.steps[s];
    live += change[s];
    const uint64_t workspace = plan.include_workspace ? sw.workspace_bytes : 0;
    least = std::max(least, uint64_t(live) + workspace);
    // The unfiltered walk also prices untouched gaps reserved for linear addressing.
    // A filtered walk can omit the object containing a gap, so use its lifetimes alone.
    const uint64_t streamed = uint64_t(live) + (options.object_kind_mask == ~0u ? sw.streamed_padding_bytes : 0);
    if (streamed > plan.peak_streamed_bytes || plan.peak_streamed_step < 0) {
      plan.peak_streamed_bytes = streamed;
      plan.peak_streamed_step = int(s);
    }
    const uint64_t transient = plan.carried_prefill_bytes + streamed + workspace;
    if (transient > plan.peak_transient_bytes || plan.peak_transient_step < 0) {
      plan.peak_transient_bytes = transient;
      plan.peak_transient_step = int(s);
    }
  }
  return least;
}

// Packs the blocks in two deterministic orders, size first and duration first, and keeps whichever makes the smaller
// arena; then, inside that size, looks for a packing with fewer write-back overlaps.  `least`: what no packing can end
// below (read_peaks), so one that reaches it is not tried against another.
void choose_packing(PackedPass& p, const StreamArenaOptions& options, uint64_t least, bool want_offsets,
                    ArenaPacker& packer) {
  const std::vector<ArenaBlock>& blocks = p.arena.blocks;
  const uint64_t align = options.alignment_bytes;
  PackOptions o;
  o.offsets = want_offsets;
  o.count_write_back_overlaps = options.optimize_wb_overlap;
  p.packing = packer.pack(blocks, {}, o);
  const uint64_t size_end = p.packing.end;
  // A caller that only asks the size is done once the size is the least, alignment included.
  const bool size_only = !want_offsets && !options.optimize_wb_overlap;
  if (size_end > least && !(size_only && align_up(size_end, align) <= align_up(least, align))) {
    // Only a strictly smaller packing is taken, so one that reaches size_end may stop there.
    o.order = PackOrder::duration_first;
    o.cap_end = size_end > 1 ? size_end - 1 : size_end;
    Packing by_duration = packer.pack(blocks, {}, o);
    if (by_duration.end < size_end) p.packing = std::move(by_duration);
  }
  p.cap_end = p.packing.end;

  // Zero-growth write-back anti-overlap refinement: re-pack within the exact same cap_end to eliminate
  // compute_stream_ -> wb_done_ stalls on steps with slack inside the pre-mapped arena.
  if (!options.optimize_wb_overlap || p.packing.write_back_overlaps == 0) return;
  o.avoid_write_backs = true;
  o.cap_end = p.cap_end;
  for (PackOrder order : {PackOrder::duration_first, PackOrder::size_first}) {
    o.order = order;
    Packing apart = packer.pack(blocks, {}, o);
    if (apart.end > p.cap_end) continue;
    if (apart.write_back_overlaps < p.packing.write_back_overlaps ||
        (apart.write_back_overlaps == p.packing.write_back_overlaps && apart.end < p.packing.end)) {
      p.packing = std::move(apart);
    }
  }
}

// Everything the arena's size needs, and with `want_offsets` its addresses: lifetimes, peaks, blocks, packing.
PackedPass pack_pass(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                     const StreamArenaOptions& options, bool want_offsets) {
  PackedPass p;
  auto refused = [&](std::string why) {
    p.plan = refuse(std::move(why));
    return std::move(p);
  };
  if (!walk.valid) return refused(std::string("walk is invalid: ") + (walk.error ? walk.error : "unknown"));
  if (wp.keep.size() != m.objects.size()) return refused("WalkPlan::keep size does not match manifest objects");
  if (walk.steps.size() != m.steps.size()) return refused("WalkResult::steps size does not match manifest steps");
  const uint64_t align = options.alignment_bytes;
  if (align == 0 || (align & (align - 1)) != 0) return refused("alignment_bytes must be a positive power of two");

  StreamArenaPlan& plan = p.plan;
  plan.alignment_bytes = align;
  plan.strategy = options.strategy;
  plan.object_kind_mask = options.object_kind_mask;
  plan.include_workspace = options.include_workspace && (options.object_kind_mask & kWorkspaceClassBit) != 0u;
  plan.include_lent = options.include_lent;
  plan.carried_prefill_bytes = align_up(options.carried_prefill_bytes, align);
  plan.peak_transient_bytes = plan.carried_prefill_bytes;

  p.pass = read_lifetimes(m, wp, walk, options);
  if (!p.pass.error.empty()) return refused(std::move(p.pass.error));
  const uint64_t least = read_peaks(walk, options, p.pass, plan);
  p.arena = group_into_blocks(m, wp, walk, options, p.pass, plan.include_workspace);

  const int n_steps = int(walk.steps.size());
  ArenaPacker packer(n_steps, align);
  choose_packing(p, options, least, want_offsets, packer);
  if (want_offsets && options.decode_layout && n_steps > 0) {
    const PromotionLimits limits{plan.carried_prefill_bytes, align, n_steps, p.cap_end, options.optimize_wb_overlap,
                                 p.packing.write_back_overlaps};
    if (auto promoted = promote_in_place(m, p.pass, p.arena, *options.decode_layout, limits, packer)) {
      p.arena.blocks = std::move(promoted->blocks);
      p.packing = std::move(promoted->packing);
    }
  }
  plan.arena_bytes = plan.carried_prefill_bytes + align_up(p.packing.end, align);
  return p;
}

// Gives each lifetime its address and lists the copies that bring the pulled ones: one for a block whose members lie
// back to back and are pulled at one step, else one a pulled piece, never the allocated tail or gaps between them.
void write_plan(PackedPass& p, size_t n_steps) {
  StreamArenaPlan& plan = p.plan;
  plan.lifetimes = std::move(p.pass.all);
  plan.raw_pull_pieces = uint64_t(std::count_if(plan.lifetimes.begin(), plan.lifetimes.end(),
                                                [](const StreamLifetime& lt) { return lt.from_pull; }));
  plan.step_pull_copies.resize(n_steps);
  plan.step_workspace_offsets.assign(n_steps, ~uint64_t(0));
  auto add_copy = [&](CoalescedCopy copy) {
    auto& at = copy.acquire_step < 0 ? plan.pull_before_first_copies : plan.step_pull_copies[size_t(copy.acquire_step)];
    at.push_back(std::move(copy));
    ++plan.coalesced_pull_copies;
  };
  for (const ArenaBlock& blk : p.arena.blocks) {
    const uint64_t base = plan.carried_prefill_bytes + p.packing.offsets[size_t(blk.block_id)];
    if (blk.workspace_step >= 0) {
      plan.step_workspace_offsets[size_t(blk.workspace_step)] = base;
      continue;
    }
    const auto begin = p.arena.members.begin() + ptrdiff_t(blk.first_member);
    const std::vector<int> ids(begin, begin + ptrdiff_t(blk.member_count));
    const StreamLifetime& first = plan.lifetimes[size_t(ids.front())];
    uint64_t next = base;
    bool one_copy = !blk.sparse;
    for (int id : ids) {
      StreamLifetime& lt = plan.lifetimes[size_t(id)];
      lt.arena_offset = blk.sparse ? base + (lt.piece_offset - first.piece_offset) : next;
      lt.coalesced_block_id = blk.block_id;
      next = lt.arena_offset + lt.bytes;
      one_copy = one_copy && lt.from_pull && lt.acquire_step == first.acquire_step;
    }
    if (one_copy) {
      add_copy({first.acquire_step, blk.release_step, base, blk.total_bytes, first.object, int(ids.size()), ids});
      continue;
    }
    for (int id : ids) {
      const StreamLifetime& lt = plan.lifetimes[size_t(id)];
      if (lt.from_pull) add_copy({lt.acquire_step, lt.release_step, lt.arena_offset, lt.bytes, lt.object, 1, {id}});
    }
  }

  // Deterministic copy order per step (ascending arena_offset).
  auto sort_copies = [](std::vector<CoalescedCopy>& copies) {
    std::sort(copies.begin(), copies.end(), [](const CoalescedCopy& a, const CoalescedCopy& b) {
      if (a.arena_offset != b.arena_offset) return a.arena_offset < b.arena_offset;
      return a.first_object < b.first_object;
    });
  };
  sort_copies(plan.pull_before_first_copies);
  for (auto& copies : plan.step_pull_copies) sort_copies(copies);
}

}  // namespace

StreamArenaPlan plan_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                  const StreamArenaOptions& options) {
  PackedPass p = pack_pass(m, wp, walk, options, /*want_offsets=*/true);
  if (p.plan.valid) write_plan(p, walk.steps.size());
  return std::move(p.plan);
}

StreamArenaSize measure_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                     const StreamArenaOptions& options) {
  const StreamArenaPlan plan = pack_pass(m, wp, walk, options, /*want_offsets=*/false).plan;
  return {plan.valid, plan.arena_bytes, plan.peak_streamed_bytes, plan.peak_transient_bytes};
}

void StreamArenaPlan::move_to(uint64_t offset) {
  const uint64_t by = offset - pool_offset;  // modulo 2^64: a move down too
  for (StreamLifetime& lt : lifetimes) lt.arena_offset += by;
  for (uint64_t& ws : step_workspace_offsets)
    if (ws != ~0ull) ws += by;
  for (CoalescedCopy& c : pull_before_first_copies) c.arena_offset += by;
  for (std::vector<CoalescedCopy>& copies : step_pull_copies)
    for (CoalescedCopy& c : copies) c.arena_offset += by;
  pool_offset = offset;
}

}  // namespace flyx::plan
