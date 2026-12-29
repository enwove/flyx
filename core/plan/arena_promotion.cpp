// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/arena_promotion.h"

#include <algorithm>
#include <iterator>
#include <tuple>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;

struct Candidate {
  int lifetime = -1;
  int first_live_step = 0;
  uint64_t offset = 0;  // its decode slot's, from the arena's base
};

class Promotion {
 public:
  Promotion(const ResourceManifest& m, const PassLifetimes& pass, const ArenaBlocks& arena,
            const PromotionLimits& limits, ArenaPacker& packer)
      : m_(m), pass_(pass), arena_(arena), limits_(limits), packer_(packer) {}

  std::optional<PromotedArena> run(const PoolLayout& decode) {
    find_candidates(decode);
    if (candidates_.empty()) return std::nullopt;
    most_ = most_by_volume();
    slot_of_.assign(pass_.all.size(), kNotPromoted);
    size_t lo = 0, hi = candidates_.size();
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      if (fits(mid)) lo = mid;
      else hi = mid - 1;
    }
    if (lo == 0) return std::nullopt;
    return best_packing(lo);
  }

 private:
  static constexpr uint64_t kNotPromoted = ~uint64_t(0);

  const StreamLifetime& lifetime(int id) const { return pass_.all[size_t(id)]; }
  int member(const ArenaBlock& blk, int i) const { return arena_.members[size_t(blk.first_member + i)]; }

  void find_candidates(const PoolLayout& decode);
  size_t most_by_volume() const;
  bool slots_disjoint() const;

  void split_blocks(size_t k);
  ArenaBlock block_of_members(const ArenaBlock& blk, int from, int to);
  bool acceptable(const Packing& p) const {
    return p.end <= limits_.cap_end &&
           (!limits_.avoid_write_backs || p.write_back_overlaps <= limits_.write_back_overlaps);
  }
  Packing pack(PackOrder order, bool offsets) {
    PackOptions o;
    o.order = order;
    o.avoid_write_backs = o.count_write_back_overlaps = limits_.avoid_write_backs;
    o.offsets = offsets;
    o.cap_end = limits_.cap_end;
    return packer_.pack(trial_blocks_, trial_pinned_, o);
  }
  bool fits(size_t k);
  std::optional<PromotedArena> best_packing(size_t k);

  static constexpr PackOrder kOrders[] = {PackOrder::release_last_first, PackOrder::duration_first,
                                          PackOrder::size_first};

  const ResourceManifest& m_;
  const PassLifetimes& pass_;
  const ArenaBlocks& arena_;
  const PromotionLimits& limits_;
  ArenaPacker& packer_;

  std::vector<Candidate> candidates_;  // the latest first live step first: the first k are the ones to try
  std::vector<uint8_t> has_candidate_;  // per block
  // Splitting a block with candidates keeps every step's live bytes: its members share its steps and leave no gap.
  bool split_keeps_volume_ = true;
  size_t most_ = 0;  // no more than this many can fit

  std::vector<uint64_t> slot_of_;  // per lifetime: where the trial pins it, or kNotPromoted
  std::vector<ArenaBlock> trial_blocks_;
  std::vector<PinnedBlock> trial_pinned_;
};

// A candidate is a whole object's last pull, whose decode slot is aligned and lies inside the arena as packed.  A whole
// object is never in a sparse block, which holds pieces of one.
void Promotion::find_candidates(const PoolLayout& decode) {
  std::vector<int> last_release(m_.objects.size(), -1);
  for (const StreamLifetime& lt : pass_.all) {
    int& last = last_release[size_t(lt.object)];
    last = std::max(last, lt.release_step);
  }
  // Per object its decode slot (the first one listed for it), or none.
  std::vector<const PoolSlotLayout*> decode_slot(m_.objects.size(), nullptr);
  for (const PoolSlotLayout& s : decode.slots) {
    if (s.object_id >= 0 && size_t(s.object_id) < decode_slot.size() && !decode_slot[size_t(s.object_id)]) {
      decode_slot[size_t(s.object_id)] = &s;
    }
  }
  auto slot_for = [&](const StreamLifetime& lt) -> const PoolSlotLayout* {
    if (!lt.from_pull || lt.slice != 0 || lt.piece_offset != 0 || lt.bytes != m_.objects[size_t(lt.object)].bytes ||
        lt.release_step != last_release[size_t(lt.object)]) {
      return nullptr;
    }
    const PoolSlotLayout* s = decode_slot[size_t(lt.object)];
    if (!s || s->bytes != lt.bytes || s->offset < limits_.arena_base) return nullptr;
    const uint64_t offset = s->offset - limits_.arena_base;
    return offset % limits_.align == 0 && offset + s->bytes <= limits_.cap_end ? s : nullptr;
  };

  has_candidate_.assign(arena_.blocks.size(), 0);
  for (size_t b = 0; b < arena_.blocks.size(); ++b) {
    const ArenaBlock& blk = arena_.blocks[b];
    bool same_steps = true;
    uint64_t member_bytes = 0;
    for (int i = 0; i < blk.member_count; ++i) {
      const StreamLifetime& lt = lifetime(member(blk, i));
      same_steps = same_steps && lt.first_live_step == blk.first_live_step && lt.release_step == blk.release_step;
      member_bytes += lt.bytes;
      if (const PoolSlotLayout* s = slot_for(lt)) {
        candidates_.push_back({lt.id, lt.first_live_step, s->offset - limits_.arena_base});
        has_candidate_[b] = 1;
      }
    }
    if (has_candidate_[b] && (!same_steps || member_bytes != blk.total_bytes)) split_keeps_volume_ = false;
  }
  std::sort(candidates_.begin(), candidates_.end(), [](const Candidate& a, const Candidate& b) {
    if (a.first_live_step != b.first_live_step) return a.first_live_step > b.first_live_step;
    return std::tie(a.offset, a.lifetime) < std::tie(b.offset, b.lifetime);
  });
}

bool Promotion::slots_disjoint() const {
  std::vector<Interval> slots;
  slots.reserve(candidates_.size());
  for (const Candidate& c : candidates_) slots.push_back({c.offset, c.offset + lifetime(c.lifetime).bytes});
  std::sort(slots.begin(), slots.end());
  for (size_t i = 1; i < slots.size(); ++i) {
    if (slots[i].first < slots[i - 1].second) return false;
  }
  return true;
}

// An upper bound on how many fit, without packing: k do not when some step then holds more than cap_end live bytes.
// It holds where the slots are disjoint (every block live at one step then sits apart inside [0, cap_end)) and
// splitting keeps each step's live bytes, so that a pin only adds its bytes from its release to the pass's end.
size_t Promotion::most_by_volume() const {
  if (!split_keeps_volume_ || !slots_disjoint()) return candidates_.size();
  std::vector<int64_t> change(size_t(limits_.n_steps) + 1, 0);
  for (const ArenaBlock& blk : arena_.blocks) {
    change[size_t(blk.first_live_step)] += int64_t(blk.total_bytes);
    change[size_t(blk.release_step) + 1] -= int64_t(blk.total_bytes);
  }
  std::vector<uint64_t> live(size_t(limits_.n_steps), 0);
  int64_t sum = 0;
  for (size_t s = 0; s < live.size(); ++s) live[s] = uint64_t(sum += change[s]);
  for (size_t i = 0; i < candidates_.size(); ++i) {
    const StreamLifetime& lt = lifetime(candidates_[i].lifetime);
    bool over = false;
    for (size_t s = size_t(lt.release_step) + 1; s < live.size(); ++s) over |= (live[s] += lt.bytes) > limits_.cap_end;
    if (over) return i;
  }
  return candidates_.size();
}

// The block of members [from, to) of `blk`, a block without gaps.
ArenaBlock Promotion::block_of_members(const ArenaBlock& blk, int from, int to) {
  const StreamLifetime& first = lifetime(member(blk, from));
  ArenaBlock run;
  run.block_id = int(trial_blocks_.size());
  run.first_live_step = first.first_live_step;
  run.release_step = first.release_step;
  run.first_member = blk.first_member + from;
  run.member_count = to - from;
  for (int i = from; i < to; ++i) {
    const StreamLifetime& lt = lifetime(member(blk, i));
    run.total_bytes += lt.bytes;
    run.first_live_step = std::min(run.first_live_step, lt.first_live_step);
    run.has_write_back = run.has_write_back || pass_.is_written_back(lt.id);
  }
  return run;
}

// trial_blocks_ and trial_pinned_ with the first k candidates pinned: a block that holds some becomes a pinned block
// for each and a block for every run of members between them, which keeps the runs' slab adjacency.
void Promotion::split_blocks(size_t k) {
  for (size_t i = 0; i < k; ++i) slot_of_[size_t(candidates_[i].lifetime)] = candidates_[i].offset;
  auto promoted = [&](const ArenaBlock& blk, int i) { return slot_of_[size_t(member(blk, i))] != kNotPromoted; };
  trial_blocks_.clear();
  trial_blocks_.reserve(arena_.blocks.size() + k);
  trial_pinned_.clear();
  trial_pinned_.reserve(k);
  for (size_t b = 0; b < arena_.blocks.size(); ++b) {
    const ArenaBlock& blk = arena_.blocks[b];
    bool any = false;
    for (int i = 0; has_candidate_[b] && i < blk.member_count && !any; ++i) any = promoted(blk, i);
    if (!any) {
      trial_blocks_.push_back(blk);
      trial_blocks_.back().block_id = int(trial_blocks_.size()) - 1;
      continue;
    }
    for (int i = 0, end = 0; i < blk.member_count; i = end) {
      end = i + 1;
      if (promoted(blk, i)) {
        trial_pinned_.push_back({int(trial_blocks_.size()), slot_of_[size_t(member(blk, i))]});
      } else {
        while (end < blk.member_count && !promoted(blk, end)) ++end;
      }
      trial_blocks_.push_back(block_of_members(blk, i, end));
    }
  }
  for (size_t i = 0; i < k; ++i) slot_of_[size_t(candidates_[i].lifetime)] = kNotPromoted;
}

// Whether any packing order fits with the first k pinned.
bool Promotion::fits(size_t k) {
  if (k > most_) return false;
  split_blocks(k);
  return std::any_of(std::begin(kOrders), std::end(kOrders),
                     [&](PackOrder order) { return acceptable(pack(order, /*offsets=*/false)); });
}

// Of the orders that fit with the first k pinned, the one with the fewest write-back overlaps, then the lowest end.
std::optional<PromotedArena> Promotion::best_packing(size_t k) {
  split_blocks(k);
  std::optional<Packing> best;
  for (PackOrder order : kOrders) {
    Packing p = pack(order, /*offsets=*/true);
    if (!acceptable(p)) continue;
    if (!best || std::tie(p.write_back_overlaps, p.end) < std::tie(best->write_back_overlaps, best->end)) {
      best = std::move(p);
    }
  }
  if (!best) return std::nullopt;
  return PromotedArena{std::move(trial_blocks_), std::move(*best)};
}

}  // namespace

std::optional<PromotedArena> promote_in_place(const ResourceManifest& m, const PassLifetimes& pass,
                                              const ArenaBlocks& arena, const PoolLayout& decode,
                                              const PromotionLimits& limits, ArenaPacker& packer) {
  if (!decode.valid || decode.slots.empty() || arena.blocks.empty()) return std::nullopt;
  return Promotion(m, pass, arena, limits, packer).run(decode);
}

}  // namespace flyx::plan
