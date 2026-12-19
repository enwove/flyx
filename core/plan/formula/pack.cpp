// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/footprint.h"

#include <bit>
#include <numeric>
#include <set>

namespace flyx::plan {
using namespace interfaces;
namespace {
uint64_t align_to(uint64_t value, uint64_t unit) {
  if (!unit || value > UINT64_MAX - (unit - 1)) return UINT64_MAX;
  return (value + unit - 1) / unit * unit;
}
bool intersects(uint64_t x, uint64_t size, uint64_t lo, uint64_t hi) {
  return x < hi && x + size > lo;
}
using Slot = PoolSlotLayout;
uint64_t end_of(const Slot& s) {
  return s.offset + s.bytes;
}
auto by_offset = [](const Slot& x, const Slot& y) { return x.offset < y.offset; };

// Reuse addresses where possible. Under pressure, progressively free the prefix covering the
// arena, then compact the remaining suffix. The compact layout is the hard capacity fallback.
PoolLayout pack(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t start, const PoolLayout* previous,
                uint64_t soft, uint64_t hard) {
  PoolLayout l;
  auto fail = [&](const char* why) {
    l.valid = false;
    l.error = why;
    return l;
  };
  const size_t n = m.objects.size();
  const auto a = req.alignment;
  if (!std::has_single_bit(a) || (!req.heat.empty() && req.heat.size() != n) ||
      (!req.fixed_va.empty() && req.fixed_va.size() != n))
    return fail("invalid pool data");
  std::vector<uint8_t> selected(n);
  std::vector<int> ids;
  for (int i : req.objects) {
    if (size_t(i) >= n || selected[i]++) return fail("invalid pool object");
    const auto& obj = m.objects[i];
    if (!obj.bytes) continue;
    if (pool_layout_fixed_kind(obj.kind) || (!req.fixed_va.empty() && req.fixed_va[i]))
      l.fixed_objects.push_back(i);
    else if (is_weight_object_kind(obj.kind))
      ids.push_back(i);
    else
      return fail("non-weight requested in weight pool");
  }
  std::sort(l.fixed_objects.begin(), l.fixed_objects.end());
  auto rank = [&](int i) {
    const auto& o = m.objects[i];
    const int band = o.kind == ObjectKind::drafter_weights ? 3
                     : o.kind == ObjectKind::head_weights  ? 2
                     : o.kind == ObjectKind::embed_weights ? 0
                                                           : 1;
    return std::tuple(band, o.owner.index, o.kind == ObjectKind::expert_group, req.heat.empty() ? 0. : -req.heat[i],
                      o.expert_first, o.part, i);
  };
  std::sort(ids.begin(), ids.end(), [&](int x, int y) { return rank(x) > rank(y); });
  const uint64_t base = align_to(start, a);
  l.end_bytes = base;
  for (int i : ids) {
    uint64_t offset = align_to(l.end_bytes, a);
    if (m.objects[i].bytes > UINT64_MAX - offset) return fail("pool address overflow");
    l.slots.push_back({i, offset, m.objects[i].bytes});
    l.end_bytes = end_of(l.slots.back());
  }
  if (!previous || !previous->valid || !n) return l;
  uint64_t cap = hard ? hard : UINT64_MAX;
  if (!hard && soft) cap = std::max(l.end_bytes, soft);
  if (hard && soft && start && soft >= l.end_bytes) {
    uint64_t slack = 0;
    for (int id : ids)
      if (m.objects[id].kind == ObjectKind::expert_group) slack = std::max(slack, m.objects[id].bytes);
    cap = std::min(cap, std::max(l.end_bytes, soft + std::min(slack, UINT64_MAX - soft)));
  }
  auto old = slots_by_object(*previous, n);
  std::vector<Slot> kept, fresh;
  for (Slot s : l.slots) {
    auto p = old[s.object_id];
    if (p && p->offset >= base && p->offset % a == 0 && p->bytes == s.bytes && end_of(*p) <= cap)
      kept.push_back(*p);
    else
      fresh.push_back(s);
  }
  std::sort(kept.begin(), kept.end(), by_offset);
  for (size_t i = 1; i < kept.size(); ++i)
    if (end_of(kept[i - 1]) > kept[i].offset) return l;
  auto fit = [&](size_t skip, bool suffix = false) {
    auto filled = suffix ? std::vector<Slot>(kept.begin(), kept.end() - skip)
                         : std::vector<Slot>(kept.begin() + skip, kept.end());
    std::multimap<uint64_t, uint64_t> holes;
    auto gap = [&](uint64_t lo, uint64_t hi) {
      lo = align_to(lo, a);
      if (hi > lo) holes.emplace(hi - lo, lo);
    };
    uint64_t tail = base;
    for (auto s : filled) {
      gap(tail, s.offset);
      tail = end_of(s);
    }
    auto pending = fresh;
    if (suffix)
      pending.insert(pending.end(), kept.end() - skip, kept.end());
    else
      pending.insert(pending.end(), kept.begin(), kept.begin() + skip);
    std::stable_sort(pending.begin(), pending.end(), [](Slot x, Slot y) { return x.bytes > y.bytes; });
    for (auto s : pending) {
      if (auto h = holes.lower_bound(s.bytes); h != holes.end()) {
        s.offset = h->second;
        gap(end_of(s), s.offset + h->first);
        holes.erase(h);
      } else {
        s.offset = align_to(tail, a);
        if (s.offset > cap || s.bytes > cap - s.offset) return false;
        tail = end_of(s);
      }
      filled.push_back(s);
    }
    std::sort(filled.begin(), filled.end(), by_offset);
    l.slots = std::move(filled);
    l.end_bytes = tail;
    return true;
  };
  if (kept.empty() || fit(0)) return l;
  // Keep as many stable addresses as fit. A constrained suffix can have
  // unusable holes even when the prefix can be packed without moving.
  if (hard && cap < hard) {
    if (kept.size() > 1 && fit(1)) return l;
    cap = hard;
  }
  size_t lo = 0, hi = kept.size();
  while (hi - lo > 1) {
    auto count = (lo + hi) / 2;
    if (fit(count, true) || fit(count))
      hi = count;
    else
      lo = count;
  }
  return l;
}
}  // namespace

const Slot* PoolLayout::find(int id) const {
  for (const auto& slot : slots)
    if (slot.object_id == id) return &slot;
  return nullptr;
}

std::vector<const Slot*> slots_by_object(const PoolLayout& pool, size_t n) {
  std::vector<const Slot*> index(n);
  for (const auto& s : pool.slots)
    if (size_t(s.object_id) < n) index[s.object_id] = &s;
  return index;
}

bool pool_layout_fixed_kind(ObjectKind k) {
  return k == ObjectKind::kv_exact || k == ObjectKind::kv_draft || k == ObjectKind::recurrent_state;
}

PoolLayout build_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req) {
  return pack(m, req, 0, nullptr, 0, 0);
}
PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* p,
                              uint64_t soft, uint64_t hard) {
  return pack(m, req, 0, p, soft, hard);
}
PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t start,
                                        const PoolLayout* p, uint64_t soft, uint64_t hard) {
  return pack(m, req, start, p, soft, hard);
}
uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& sizes) {
  uint64_t sum = 0;
  for (auto bytes : sizes) sum += align_to(bytes, kPoolSlotAlignment);
  return sum;
}
std::string validate_pool_layout(const ResourceManifest& m, const PoolLayout& p, uint64_t a) {
  if (!p.valid || !std::has_single_bit(a)) return "invalid pool";
  uint64_t last = 0;
  std::set<int> found;
  for (const Slot& s : p.slots) {
    const int i = s.object_id;
    if (size_t(i) >= m.objects.size() || !found.insert(i).second || !is_weight_object_kind(m.objects[i].kind) ||
        !s.bytes || s.bytes != m.objects[i].bytes || s.offset % a || s.offset < last || end_of(s) < s.offset ||
        end_of(s) > p.end_bytes)
      return "invalid resident slot";
    last = end_of(s);
  }
  return {};
}
uint64_t DualCopyBudget::dual_copy_watermark() const {
  return std::min(max_prefill_arena_bytes, safe_free_pinned_bytes);
}
uint64_t DualCopyBudget::device_resident_span() const {
  const auto free = device_room_bytes - std::min(device_room_bytes, fixed_bytes);
  return free - std::min(free, max_prefill_arena_bytes);
}
void tag_dual_copy(PoolLayout& p, uint64_t limit) {
  p.dual_copy_boundary = limit;
  p.dual_copy_bytes = 0;
  for (auto& s : p.slots) {
    s.dual_copy = end_of(s) <= limit;
    if (s.dual_copy) p.dual_copy_bytes += s.bytes;
  }
}
std::vector<ClobberEntry> clobber_list(const PoolLayout& pool, const std::vector<StepArenaWrite>& writes) {
  if (std::any_of(writes.begin(), writes.end(), [](auto& w) { return w.step < 0; }))
    throw std::invalid_argument("negative arena write step");
  std::vector<ClobberEntry> out;
  for (auto& s : pool.slots) {
    int first = INT_MAX;
    for (auto& w : writes)
      if (w.hi > w.lo && intersects(s.offset, s.bytes, w.lo, w.hi)) first = std::min(w.step, first);
    if (first != INT_MAX) out.push_back({s.object_id, first, s.dual_copy ? ClobberAction::drop : ClobberAction::evict});
  }
  return out;
}
void compute_in_place_promotions(const PoolLayout& pool, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls) {
  std::unordered_map<int, Slot> slots;
  for (auto& s : pool.slots) slots.emplace(s.object_id, s);
  for (auto& p : pulls) {
    auto it = slots.find(p.object_id);
    p.promote_in_place = false;
    if (it == slots.end() || p.piece_offset || it->second.offset != p.arena_offset || it->second.bytes != p.bytes)
      continue;
    p.promote_in_place = std::none_of(writes.begin(), writes.end(), [&](auto w) {
      return w.step > p.step && intersects(p.arena_offset, p.bytes, w.lo, w.hi);
    });
  }
}

namespace {
using Life = StreamLifetime;
bool during(const Life& a, const Life& b) {
  return a.first_live_step <= b.release_step && b.first_live_step <= a.release_step;
}
bool arena_object(const ResourceManifest& m, const WalkPlan& w, int id, const StreamArenaOptions& opts) {
  if (size_t(id) >= m.objects.size() || size_t(id) >= w.keep.size()) return false;
  return (opts.object_kind_mask & (1u << int(m.objects[id].kind))) &&
         (w.keep[id] == Keep::streamed || (w.keep[id] == Keep::lent && opts.include_lent));
}
}  // namespace
StreamArenaPlan plan_stream_arena(const ResourceManifest& m, const WalkPlan& w, const WalkResult& r,
                                  const StreamArenaOptions& opts) {
  StreamArenaPlan out;
  const size_t n = m.steps.size();
  auto fail = [&](const char* reason) {
    out.valid = false;
    out.error = reason;
    return out;
  };
  if (!r.valid || r.steps.size() != n || w.keep.size() != m.objects.size() ||
      !std::has_single_bit(opts.alignment_bytes))
    return fail("invalid arena inputs");
  out.object_kind_mask = opts.object_kind_mask;
  out.include_workspace = opts.include_workspace && (opts.object_kind_mask & kWorkspaceClassBit);
  out.include_lent = opts.include_lent;
  out.alignment_bytes = opts.alignment_bytes;
  out.strategy = opts.strategy;
  out.carried_prefill_bytes = opts.carried_prefill_bytes;
  out.step_workspace_offsets.assign(n, FLYX_RES_NO_ARENA_OFFSET);
  out.step_pull_copies.resize(n);
  auto& lives = out.lifetimes;
  PieceFifo open(m);
  bool invalid = false;
  auto acquire = [&](const std::vector<Piece>& pieces, int t, bool pull) {
    for (auto piece : pieces) {
      if (size_t(piece.object) >= m.objects.size()) {
        invalid = true;
        continue;
      }
      if (!piece.bytes || !arena_object(m, w, piece.object, opts)) continue;
      int id = int(lives.size());
      open.push(piece, id);
      lives.push_back({id, piece.object, piece.slice, piece.offset, piece.bytes, t, std::max(0, t), int(n) - 1, pull});
      if (pull) ++out.raw_pull_pieces;
      if (opts.compute_legacy_vmm)
        out.legacy_vmm_mapped_granules += ceil_granules(piece.bytes, opts.legacy_vmm_granule_bytes);
    }
  };
  acquire(r.pull_before_first, -1, true);
  for (int t = 0; t < int(n); ++t) {
    const auto& step = r.steps[t];
    acquire(step.pull_for_next, t, true);
    acquire(step.allocate, t, false);
    for (const auto& piece : step.release) {
      if (size_t(piece.object) >= m.objects.size()) {
        invalid = true;
        continue;
      }
      if (!piece.bytes || !arena_object(m, w, piece.object, opts)) continue;
      int id = open.pop(piece);
      if (id < 0) return fail("unmatched arena release");
      lives[id].release_step = t;
    }
  }
  if (invalid || !open.empty()) return fail("unmatched or invalid arena piece");
  out.legacy_vmm_unmapped_granules = out.legacy_vmm_mapped_granules;

  // Offsets in all planes of one state share a base, even across untouched gaps.
  struct Block {
    int first, last;
    uint64_t lo, hi;
    std::vector<int> ids;
    uint64_t bytes() const { return hi - lo; }
  };
  std::vector<Block> blocks;
  std::map<std::tuple<int, int, int>, size_t> group;
  for (auto& l : lives) {
    auto [it, new_group] = group.try_emplace({l.object, l.slice, l.release_step}, blocks.size());
    if (new_group) blocks.push_back({l.first_live_step, l.release_step, l.piece_offset, l.piece_offset + l.bytes, {}});
    auto& b = blocks[it->second];
    b.first = std::min(b.first, l.first_live_step);
    b.lo = std::min(b.lo, l.piece_offset);
    b.hi = std::max(b.hi, l.piece_offset + l.bytes);
    b.ids.push_back(l.id);
  }
  if (out.include_workspace)
    for (int t = 0; t < int(n); t++)
      if (auto bytes = m.steps[t].workspace_bytes()) blocks.push_back({t, t, 0, bytes, {}});
  std::vector<uint64_t> active(n + 1), streamed(n + 1);
  for (auto& b : blocks) {
    active[b.first] += b.bytes();
    active[b.last + 1] -= b.bytes();
    if (!b.ids.empty() && w.keep[lives[b.ids.front()].object] == Keep::streamed) {
      streamed[b.first] += b.bytes();
      streamed[b.last + 1] -= b.bytes();
    }
  }
  for (int i = 0; i < int(n); ++i) {
    if (i) {
      active[i] += active[i - 1];
      streamed[i] += streamed[i - 1];
    }
    if (active[i] > out.peak_transient_bytes) {
      out.peak_transient_bytes = active[i];
      out.peak_transient_step = i;
    }
    if (streamed[i] > out.peak_streamed_bytes) {
      out.peak_streamed_bytes = streamed[i];
      out.peak_streamed_step = i;
    }
  }
  // Order by host slab as well as layer. Pinned and pageable groups can
  // alternate in the manifest but are contiguous in their respective slabs.
  using Slab = std::pair<int, int>;
  std::map<Slab, int> sequence;
  std::vector<int> ordinal(m.objects.size());
  for (auto& o : m.objects)
    if (o.kind == ObjectKind::expert_group) ordinal[o.id] = sequence[{o.owner.index, resolved_host_tier(w, o.id)}]++;
  auto slab_key = [&](int id) {
    auto& l = lives[id];
    auto& o = m.objects[l.object];
    return std::tuple(l.acquire_step, int(o.kind), o.owner.index, resolved_host_tier(w, l.object), ordinal[l.object],
                      id);
  };
  std::stable_sort(blocks.begin(), blocks.end(), [&](auto& a, auto& b) {
    if (opts.strategy == StreamArenaStrategy::largest_first && a.bytes() != b.bytes()) return a.bytes() > b.bytes();
    if (a.first != b.first) return a.first < b.first;
    if (a.ids.empty() || b.ids.empty()) return !a.ids.empty() && b.ids.empty();
    return slab_key(a.ids.front()) < slab_key(b.ids.front());
  });
  // A contiguous host run must find a single hole. Placing its members
  // independently would scatter one DMA over unrelated free ranges.
  std::vector<uint64_t> relative(lives.size());
  std::vector<Block> runs;
  for (auto& b : blocks) {
    for (int id : b.ids) relative[id] = lives[id].piece_offset - b.lo;
    if (!opts.decode_layout && opts.coalesce_adjacent_experts && b.ids.size() == 1 && !runs.empty() &&
        !runs.back().ids.empty()) {
      auto& run = runs.back();
      auto& l = lives[b.ids.front()];
      auto& prev = lives[run.ids.back()];
      auto& a = m.objects[prev.object];
      auto& z = m.objects[l.object];
      if (a.kind == ObjectKind::expert_group && z.kind == a.kind && a.owner.index == z.owner.index &&
          run.first == b.first && run.last == b.last && l.from_pull && prev.from_pull &&
          l.acquire_step == prev.acquire_step && prev.bytes == a.bytes && l.bytes == z.bytes &&
          ordinal[z.id] == ordinal[a.id] + 1 && resolved_host_tier(w, a.id) == resolved_host_tier(w, z.id) &&
          run.bytes() % opts.alignment_bytes == 0) {
        relative[l.id] = run.bytes();
        run.hi += b.bytes();
        run.ids.push_back(l.id);
        continue;
      }
    }
    runs.push_back(std::move(b));
  }
  blocks.swap(runs);
  struct Pin {
    int block;
    uint64_t offset;
  };
  std::vector<Pin> pins;
  std::vector<uint64_t> offsets(blocks.size()), trial(blocks.size());
  const uint64_t start = align_to(opts.carried_prefill_bytes, opts.alignment_bytes);
  auto arrange = [&](size_t count, uint64_t limit, bool reverse) {
    std::vector<std::map<uint64_t, uint64_t>> occupied(n);
    std::fill(trial.begin(), trial.end(), UINT64_MAX);
    uint64_t end = opts.carried_prefill_bytes;
    auto reserve = [&](int i, uint64_t at, int last) {
      const auto& b = blocks[i];
      trial[i] = at;
      end = std::max(end, at + b.bytes());
      for (int t = b.first; t <= last; t++) {
        auto& row = occupied[t];
        auto next = row.lower_bound(at);
        uint64_t left = at, right = at + b.bytes();
        if (next != row.begin() && std::prev(next)->second == left) {
          auto prev = std::prev(next);
          left = prev->first;
          row.erase(prev);
        }
        if (next != row.end() && next->first == right) {
          right = next->second;
          row.erase(next);
        }
        row.emplace(left, right);
      }
    };
    for (size_t k = 0; k < count; ++k) reserve(pins[k].block, pins[k].offset, int(n) - 1);
    std::vector<int> order(blocks.size());
    std::iota(order.begin(), order.end(), 0);
    if (reverse)
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return std::pair(-blocks[a].last, blocks[a].first) < std::pair(-blocks[b].last, blocks[b].first);
      });
    for (int i : order) {
      auto& b = blocks[i];
      if (trial[i] != UINT64_MAX) continue;
      int last = b.last;
      if (reverse && opts.optimize_wb_overlap && !b.ids.empty() && last + 1 < int(n)) {
        for (auto& q : r.steps[last].write_back)
          if (q.object == lives[b.ids.front()].object) {
            ++last;
            break;
          }
      }
      uint64_t offset = start;
      for (;;) {
        if (offset > limit || b.bytes() > limit - offset) return false;
        auto next = offset;
        for (int t = b.first; t <= last; t++) {
          auto& row = occupied[t];
          auto it = row.lower_bound(offset + b.bytes());
          if (it != row.begin()) next = std::max(next, std::prev(it)->second);
        }
        if (offset == next) break;
        offset = align_to(next, opts.alignment_bytes);
      }
      reserve(i, offset, last);
    }
    offsets.swap(trial);
    out.arena_bytes = end;
    return true;
  };
  if (!arrange(0, UINT64_MAX, false)) return fail("arena overflow");
  if (out.arena_bytes > out.peak_transient_bytes + start && opts.strategy == StreamArenaStrategy::largest_first &&
      sequence.empty())
    arrange(0, out.arena_bytes, true);

  // Try to place the last use directly at its next layout's offset. A pin
  // lives until the end of the pass and must not increase the original peak.
  if (opts.decode_layout) {
    auto slots = slots_by_object(*opts.decode_layout, m.objects.size());
    std::vector<int> last(m.objects.size(), -1);
    for (auto& l : lives) last[l.object] = std::max(last[l.object], l.release_step);
    for (int i = 0; i < int(blocks.size()); ++i) {
      auto& b = blocks[i];
      if (b.ids.size() != 1) continue;
      auto& l = lives[b.ids.front()];
      auto slot = slots[l.object];
      if (slot && l.from_pull && !l.piece_offset && l.release_step == last[l.object] && slot->bytes == l.bytes &&
          slot->offset >= start && slot->offset % opts.alignment_bytes == 0 && end_of(*slot) <= out.arena_bytes)
        pins.push_back({i, slot->offset});
    }
    std::sort(pins.begin(), pins.end(), [&](auto a, auto b) {
      return std::pair(-blocks[a.block].first, a.offset) < std::pair(-blocks[b.block].first, b.offset);
    });
    size_t count = 0;
    for (auto& pin : pins) {
      auto& b = blocks[pin.block];
      bool fits = true;
      for (int t = b.last + 1; t < int(n); ++t)
        if ((active[t] += b.bytes()) + start > out.arena_bytes) {
          fits = false;
          break;
        }
      if (!fits) break;
      ++count;
    }
    const auto limit = out.arena_bytes;
    if (count && !arrange(count, limit, false)) {
      size_t lo = 0, hi = count;
      while (hi - lo > 1) {
        size_t mid = (lo + hi) / 2;
        (arrange(mid, limit, false) ? lo : hi) = mid;
      }
    }
  }
  std::vector<int> pulls;
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto& b = blocks[i];
    if (b.ids.empty()) out.step_workspace_offsets[b.first] = offsets[i];
    for (auto id : b.ids) {
      auto& l = lives[id];
      l.arena_offset = offsets[i] + relative[id];
      if (l.from_pull) pulls.push_back(id);
    }
  }
  std::sort(pulls.begin(), pulls.end(), [&](int a, int b) { return slab_key(a) < slab_key(b); });
  for (int id : pulls) {
    auto& l = lives[id];
    auto& copies = l.acquire_step < 0 ? out.pull_before_first_copies : out.step_pull_copies[l.acquire_step];
    auto& obj = m.objects[l.object];
    if (opts.coalesce_adjacent_experts && !copies.empty() && obj.kind == ObjectKind::expert_group &&
        l.bytes == obj.bytes) {
      auto& c = copies.back();
      auto& prev = lives[c.lifetime_ids.back()];
      auto& last = m.objects[prev.object];
      if (last.kind == obj.kind && last.owner.index == obj.owner.index && prev.bytes == last.bytes &&
          ordinal[prev.object] + 1 == ordinal[l.object] && c.release_step == l.release_step &&
          resolved_host_tier(w, prev.object) == resolved_host_tier(w, l.object) &&
          c.arena_offset + c.bytes == l.arena_offset) {
        c.bytes += l.bytes;
        ++c.object_count;
        c.lifetime_ids.push_back(l.id);
        l.coalesced_block_id = prev.coalesced_block_id;
        continue;
      }
    }
    l.coalesced_block_id = int(out.coalesced_pull_copies++);
    copies.push_back({l.acquire_step, l.release_step, l.arena_offset, l.bytes, l.object, 1, {l.id}});
  }
  out.arena_bytes = std::max(out.arena_bytes, opts.carried_prefill_bytes);
  return out;
}
StreamArenaSize measure_stream_arena(const ResourceManifest& m, const WalkPlan& w, const WalkResult& r,
                                     const StreamArenaOptions& o) {
  auto p = plan_stream_arena(m, w, r, o);
  return {p.valid, p.arena_bytes, p.peak_streamed_bytes, p.peak_transient_bytes};
}
bool validate_stream_arena(const ResourceManifest& m, const WalkPlan& w, const WalkResult& r, const StreamArenaPlan& p,
                           std::string* err) {
  auto bad = [&](std::string why) {
    if (err) *err = std::move(why);
    return false;
  };
  if (!p.valid || !p.alignment_bytes || p.step_pull_copies.size() != r.steps.size()) return bad("invalid arena");
  std::vector<std::map<uint64_t, uint64_t>> rows(m.steps.size());
  std::map<std::tuple<int, int, int>, uint64_t> bases;
  if (p.step_workspace_offsets.size() != rows.size()) return bad("missing workspace offsets");
  for (size_t t = 0; t < rows.size(); ++t) {
    auto off = p.step_workspace_offsets[t];
    if (off == FLYX_RES_NO_ARENA_OFFSET) continue;
    auto bytes = m.steps[t].workspace_bytes();
    if (off > p.arena_bytes || bytes > p.arena_bytes - off || off % p.alignment_bytes) return bad("invalid workspace");
    rows[t][off] = off + bytes;
  }
  for (const Life& l : p.lifetimes) {
    auto [base, first] = bases.emplace(std::tuple(l.object, l.slice, l.release_step), l.arena_offset - l.piece_offset);
    if (!l.piece_offset && l.arena_offset % p.alignment_bytes) return bad("misaligned arena offset");
    if (!first && base->second != l.arena_offset - l.piece_offset) return bad("state planes have different bases");
    if (l.first_live_step < 0 || l.first_live_step > l.release_step || size_t(l.release_step) >= rows.size() ||
        l.arena_offset > p.arena_bytes || l.bytes > p.arena_bytes - l.arena_offset)
      return bad("invalid arena lifetime or alignment");
    if (l.object >= 0 && size_t(l.object) >= w.keep.size()) return bad("bad object");
    for (int t = l.first_live_step; t <= l.release_step; ++t) {
      auto& row = rows[t];
      auto it = row.lower_bound(l.arena_offset + l.bytes);
      if (it != row.begin() && std::prev(it)->second > l.arena_offset) return bad("overlapping live intervals");
      row[l.arena_offset] = l.arena_offset + l.bytes;
    }
  }
  auto check = [&](auto& list) {
    for (auto& c : list) {
      uint64_t off = c.arena_offset;
      for (int id : c.lifetime_ids) {
        if (size_t(id) >= p.lifetimes.size() || p.lifetimes[id].arena_offset != off) return false;
        off += p.lifetimes[id].bytes;
      }
      if (off - c.arena_offset != c.bytes) return false;
    }
    return true;
  };
  if (!check(p.pull_before_first_copies)) return bad("bad initial copy");
  for (auto& copies : p.step_pull_copies)
    if (!check(copies)) return bad("bad arena copy");
  return true;
}
}  // namespace flyx::plan
