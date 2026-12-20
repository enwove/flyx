// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/footprint.h"

#include <set>
#include <span>
#include <stdexcept>
#include <numeric>
#include <unordered_set>

namespace flyx::plan {
using namespace interfaces;

uint64_t object_key_of(const ResourceObject& o) {
  if (o.key) return o.key;
  return scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}
uint64_t unscoped_object_key_of(const ResourceObject& o) {
  return o.key == 0 ? default_object_key(o.kind, o.owner, o.part) : o.key;
}
bool is_weight_object_kind(ObjectKind k) {
  switch (k) {
    case ObjectKind::dense_weights:
    case ObjectKind::expert_group:
    case ObjectKind::head_weights:
    case ObjectKind::embed_weights:
    case ObjectKind::drafter_weights:
      return true;
    default:
      return false;
  }
}
uint64_t ceil_granules(uint64_t bytes, uint64_t unit) {
  return unit ? bytes / unit + (bytes % unit != 0) : 0;
}
uint64_t walk_held_vram(const WalkResult& w) {
  return w.held_peak_bytes ? w.held_peak_bytes : w.arena_peak_bytes;
}
uint64_t walk_pool_need(const WalkResult& w) {
  auto v = walk_held_vram(w);
  return v ? v : w.peak_bytes;
}
uint64_t walk_device_need(const WalkResult& w) {
  return w.pageable_stage_bytes + std::min(UINT64_MAX - w.pageable_stage_bytes, walk_pool_need(w));
}
bool lives_in_decode_seq_allocation(ObjectKind k, OwnerKind owner) {
  return k == ObjectKind::row_result || k == ObjectKind::feature_tap ||
         ((k == ObjectKind::recurrent_state || k == ObjectKind::kv_exact) && owner != OwnerKind::visit);
}

UseTimeline::UseTimeline(const ResourceManifest& m) : source(&m), timeline(m.objects.size()) {
  for (size_t time = 0; time < m.steps.size(); ++time)
    for (auto& u : m.steps[time].uses) {
      if (size_t(u.object) >= timeline.size()) {
        valid = false;
        continue;
      }
      auto& h = timeline[u.object];
      h.written |= u.access != Access::read;
      h.whole_reads &=
          !u.offset && !u.slice && u.bytes && u.bytes == m.objects[u.object].bytes && u.access == Access::read;
      if (!h.visits.empty() && h.visits.back() == int(time)) {
        h.whole_reads = false;
        continue;
      }
      if (h.visits.empty() || h.visits.back() < int(time) - 1) h.pulls.push_back(int(time));
      h.visits.push_back(int(time));
    }
  for (auto& h : timeline) h.whole_reads &= !h.visits.empty();
}
std::span<const int> UseTimeline::uses(int i) const {
  if (size_t(i) >= timeline.size()) return {};
  return timeline[i].visits;
}
int UseTimeline::next_use(int i, int t) const {
  auto v = uses(i);
  auto j = std::lower_bound(v.begin(), v.end(), t);
  return j == v.end() ? kNever : *j;
}
int UseTimeline::cyclic_distance(int i, int t) const {
  if (uses(i).empty()) return kNever;
  int u = next_use(i, t);
  return (u == kNever ? int(source->steps.size()) + uses(i).front() : u) - t;
}
bool UseTimeline::live(int i, int t, int ahead, bool held) const {
  auto v = uses(i);
  if (v.empty() || t > v.back()) return false;
  return int64_t(held ? v.front() : next_use(i, t)) <= int64_t(t) + ahead;
}

WalkPlan keep_everything(const ResourceManifest& m, Keep how) {
  WalkPlan p;
  p.keep.assign(m.objects.size(), how);
  return p;
}
WalkPlan floor_plan(const ResourceManifest& m) {
  auto p = keep_everything(m, Keep::streamed);
  for (auto& o : m.objects) {
    if (size_t(o.id) >= p.keep.size()) continue;
    if (o.kind == ObjectKind::graph) p.keep[o.id] = Keep::resident;
    if (o.kind == ObjectKind::staging) p.keep[o.id] = Keep::lent;
    if (o.kind == ObjectKind::feature_tap) p.keep[o.id] = Keep::lent;
  }
  return p;
}
namespace {
template <class T>
bool on(const std::vector<T>& v, size_t i) {
  return i < v.size() && bool(v[i]);
}
bool single(const WalkPlan& p, int i) {
  return size_t(i) < p.ownership.size() && p.ownership[i] == OwnershipPolicy::single_copy;
}
uint64_t less(uint64_t x, uint64_t y) {
  return x - std::min(x, y);
}
using Range = std::pair<uint64_t, uint64_t>;
using Ranges = std::vector<Range>;
void add(Ranges& ranges, uint64_t a, uint64_t b) {
  if (a >= b) return;
  auto i = ranges.begin();
  while (i != ranges.end() && i->second < a) ++i;
  auto first = i;
  while (i != ranges.end() && i->first <= b) {
    a = std::min(a, i->first);
    b = std::max(b, i->second);
    ++i;
  }
  ranges.insert(ranges.erase(first, i), {a, b});
}
uint64_t bytes(const Ranges& r) {
  uint64_t n = 0;
  for (auto [x, y] : r) n += y - x;
  return n;
}
}  // namespace
int8_t resolved_host_tier(const WalkPlan& w, int i) {
  if (size_t(i) >= w.keep.size()) return FLYX_RES_HOST_NONE;
  if (size_t(i) < w.host_tier.size() && w.host_tier[i] != FLYX_RES_HOST_UNSPECIFIED) return w.host_tier[i];
  if (w.keep[i] == Keep::lent || (w.keep[i] == Keep::resident && single(w, i))) return FLYX_RES_HOST_NONE;
  return on(w.host_pageable, i) ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED;
}
bool pageable_host_read(const WalkPlan& p, size_t i) {
  return i < p.keep.size() && p.keep[i] == Keep::host_read && resolved_host_tier(p, int(i)) == FLYX_RES_HOST_PAGEABLE;
}
uint64_t decode_pageable_stage_bytes(const ResourceManifest& m, const WalkPlan& p, const PageableStageRounds& limits) {
  if (limits.round_rows < 1) return 0;
  std::map<int, std::vector<uint64_t>> layers;
  for (const auto& o : m.objects)
    if (o.owner.kind == OwnerKind::layer && o.kind == ObjectKind::expert_group && pageable_host_read(p, o.id) &&
        o.bytes)
      layers[o.owner.index].push_back(o.bytes);
  uint64_t bound = 0;
  for (auto& [layer, blocks] : layers) {
    auto it = limits.top_k_by_layer.find(layer);
    auto count = it != limits.top_k_by_layer.end() && it->second > 0
                     ? pageable_stage::round_pairs(limits.round_rows, it->second)
                     : -1;
    bound = std::max(bound, pageable_stage::bound(std::move(blocks), count));
  }
  return bound;
}
uint64_t TransitionHostDeltas::weight_pinned_after(uint64_t n) const {
  return less(less(n, releasing_weight_pinned), demoting_weight_pinned) + retiring_weight_pinned;
}
uint64_t TransitionHostDeltas::weight_pageable_after(uint64_t n) const {
  return less(n, releasing_weight_pageable) + demoting_weight_pinned + retiring_weight_pageable;
}
TransitionHostDeltas transition_host_deltas(const ResourceManifest& m, const WalkPlan& a, const WalkPlan& b) {
  TransitionHostDeltas d;
  for (auto plan : {&a, &b})
    for (auto n : {plan->keep.size(), plan->host_pageable.size(), plan->host_tier.size(), plan->ownership.size(),
                   plan->host_file_backed.size()})
      if (n && n != m.objects.size()) throw std::invalid_argument("invalid host tier vector");
  for (auto& o : m.objects)
    if (is_weight_object_kind(o.kind) && !on(a.host_file_backed, o.id) && !on(b.host_file_backed, o.id)) {
      auto from = resolved_host_tier(a, o.id), to = resolved_host_tier(b, o.id);
      if (from == to) continue;
      if (from == FLYX_RES_HOST_PINNED && to == FLYX_RES_HOST_PAGEABLE)
        d.demoting_weight_pinned += o.bytes;
      else {
        if (from == FLYX_RES_HOST_PINNED) d.releasing_weight_pinned += o.bytes;
        if (from == FLYX_RES_HOST_PAGEABLE) d.releasing_weight_pageable += o.bytes;
        if (to == FLYX_RES_HOST_PINNED) d.retiring_weight_pinned += o.bytes;
        if (to == FLYX_RES_HOST_PAGEABLE) d.retiring_weight_pageable += o.bytes;
      }
    }
  return d;
}
namespace {
void touch_state(Ranges& runs, const ResourceObject& o, const StepUse& u, uint64_t g) {
  if (!o.persistent || is_weight_object_kind(o.kind)) return;
  if (!g || g > o.bytes) g = 1;
  auto touch = [&](uint64_t offset, uint64_t size) {
    if (!size || offset >= o.bytes) return;
    auto end = offset + std::min(size, o.bytes - offset);
    auto pad = (g - end % g) % g;
    add(runs, offset - offset % g, end + std::min(pad, UINT64_MAX - end));
  };
  touch(u.offset, u.bytes);
  if (u.access != Access::read)
    touch(u.write_offset || u.write_bytes ? u.write_offset : u.offset, u.write_bytes ? u.write_bytes : u.bytes);
}
uint64_t committed(const ResourceObject& o, const Ranges& r) {
  return r.empty() ? o.bytes : std::min(o.bytes, bytes(r));
}
}  // namespace
Ranges active_state_intervals(const ResourceManifest& m, int i) {
  Ranges r;
  if (size_t(i) < m.objects.size())
    for (auto& s : m.steps)
      for (auto& u : s.uses)
        if (u.object == i) touch_state(r, m.objects[i], u, 1);
  return r;
}
std::vector<uint64_t> active_state_committed_bytes_all(const ResourceManifest& m, uint64_t g) {
  std::vector<Ranges> sets(m.objects.size());
  for (auto& s : m.steps)
    for (auto& u : s.uses)
      if (size_t(u.object) < sets.size()) touch_state(sets[u.object], m.objects[u.object], u, g);
  std::vector<uint64_t> result;
  for (size_t i = 0; i < sets.size(); ++i) result.push_back(committed(m.objects[i], sets[i]));
  return result;
}
uint64_t active_state_committed_bytes(const ResourceManifest& m, int id, uint64_t g) {
  if (size_t(id) >= m.objects.size()) return 0;
  Ranges r;
  for (auto& s : m.steps)
    for (auto& u : s.uses)
      if (u.object == id) touch_state(r, m.objects[id], u, g);
  return committed(m.objects[id], r);
}

namespace {

using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

struct SubUseRange {
  uint64_t r_begin = 0;
  uint64_t r_end = 0;
  bool has_write = false;
  uint64_t w_begin = 0;
  uint64_t w_end = 0;
};

struct PieceUse {
  int step = 0;
  uint64_t read_begin = 0;
  uint64_t read_end = 0;
  bool has_write = false;
  uint64_t write_begin = 0;
  uint64_t write_end = 0;
  uint64_t in_place = 0;
  uint8_t access = 0;
  std::vector<SubUseRange> sub_ranges;

  uint64_t bytes() const { return read_end - read_begin; }
  uint64_t write_bytes() const {
    if (!has_write) return 0;
    if (sub_ranges.empty()) return write_end - write_begin;
    uint64_t total = 0;
    for (const auto& sr : sub_ranges) {
      if (sr.has_write && sr.w_end > sr.w_begin) total += sr.w_end - sr.w_begin;
    }
    return total;
  }
};

bool reads(uint8_t a) { return a & uint8_t(Access::read); }
bool writes(uint8_t a) { return a & uint8_t(Access::write); }

WalkResult invalid(const char* why) {
  WalkResult r;
  r.valid = false;
  r.error = why;
  return r;
}

uint64_t compute_stage_ring_bytes(const ResourceManifest& m, const WalkResult& r, int pull_ahead,
                                  uint64_t max_stage_piece_bytes) {
  if (max_stage_piece_bytes == 0) return 0;
  const uint64_t align = max_stage_piece_bytes >= 256 ? 256 : 1;
  auto align_up = [&](uint64_t v) -> uint64_t { return align == 1 ? v : ((v + align - 1) & ~(align - 1)); };

  const int ahead = int(std::min<int64_t>(std::max(1, pull_ahead), std::max<int64_t>(1, int64_t(r.steps.size()))));
  const int64_t ring_slots = int64_t(ahead) + 1;
  auto slot_for = [&](int64_t issuer) -> int {
    int64_t s = issuer % ring_slots;
    return int(s < 0 ? s + ring_slots : s);
  };

  PieceFifo pending(m);
  struct Allocation { uint64_t bytes; size_t front; };
  std::vector<Allocation> allocs;
  std::vector<uint8_t> alloc_released;
  std::vector<std::vector<int>> slot_allocs(static_cast<size_t>(ring_slots));

  uint64_t live_now = 0;
  uint64_t peak_live = 0;
  size_t front_idx = 0;

  auto emit_stage = [&](const std::vector<Piece>& pieces) {
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      const uint64_t len = align_up(p.bytes);
      const int id = int(allocs.size());
      allocs.push_back({len, front_idx});
      alloc_released.push_back(0);
      pending.push(p, id);
      live_now += len;
      peak_live = std::max(peak_live, live_now);
    }
  };
  auto emit_pull = [&](const std::vector<Piece>& pieces, int slot) {
    if (pending.empty()) return;
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      const int aid = pending.pop(p);
      if (aid >= 0) slot_allocs[size_t(slot)].push_back(aid);
    }
  };
  auto emit_reclaim = [&](int slot) {
    for (const int aid : slot_allocs[size_t(slot)]) {
      if (size_t(aid) >= front_idx) alloc_released[size_t(aid)] = 1;
    }
    slot_allocs[size_t(slot)].clear();
    while (front_idx < allocs.size() && alloc_released[front_idx] != 0) {
      live_now -= allocs[front_idx].bytes;
      ++front_idx;
    }
  };

  emit_stage(r.stage_before_first);
  emit_pull(r.pull_before_first, slot_for(-1));
  for (size_t s = 0; s < r.steps.size(); ++s) {
    const int64_t done_issuer = int64_t(s) - int64_t(ahead);
    if (done_issuer >= -1) emit_reclaim(slot_for(done_issuer));
    const int cur = slot_for(int64_t(s));
    emit_stage(r.steps[s].stage);
    emit_pull(r.steps[s].pull_for_next, cur);
  }

  const uint64_t max_piece_aligned = align_up(max_stage_piece_bytes);
  const uint64_t lo = std::max(uint64_t(ring_slots) * max_piece_aligned, peak_live);
  uint64_t hi = std::max(lo, peak_live + 2 * max_piece_aligned);

  std::vector<uint64_t> offsets(allocs.size());
  auto fits = [&](uint64_t cap) -> bool {
    uint64_t tail = 0;
    for (size_t i = 0; i < allocs.size(); ++i) {
      const auto [len, front] = allocs[i];
      if (front == i) tail = 0;
      const uint64_t head = front == i ? 0 : offsets[front];
      if (tail < head) {
        if (head - tail < len) return false;
      } else if (cap - tail < len) {
        if (head < len) return false;
        tail = 0;
      }
      offsets[i] = tail;
      tail += len;
    }
    return true;
  };

  if (fits(lo)) return lo;
  while (!fits(hi)) hi *= 2;
  uint64_t l = align == 1 ? lo : (lo / align);
  uint64_t h = align == 1 ? hi : ((hi + align - 1) / align);
  while (l < h) {
    const uint64_t mid = l + (h - l) / 2;
    if (fits(mid * align)) h = mid;
    else l = mid + 1;
  }
  const uint64_t res = h * align;
  if (!fits(res)) {
    throw std::logic_error("compute_stage_ring_bytes: binary search result (" + std::to_string(res) +
                           " B) does not fit ring schedule");
  }
  return res;
}

}  // namespace
WalkResult walk(const ResourceManifest& m, const WalkPlan& plan, const WalkOptions& options,
                const UseTimeline* timeline) {
  const size_t n = m.steps.size();
  if (plan.keep.size() != m.objects.size()) return invalid("the plan has no placement for some object");
  if (!plan.hold_between_uses.empty() && plan.hold_between_uses.size() != m.objects.size())
    return invalid("hold_between_uses does not match the objects");
  if (plan.pull_ahead < 1) return invalid("pull_ahead must be at least 1");
  if (plan.stage_ahead < 0) return invalid("stage_ahead must be at least 0 (0 = pull_ahead)");
  if (!plan.host_pageable.empty() && plan.host_pageable.size() != m.objects.size())
    return invalid("host_pageable does not match the objects");
  if (!plan.host_file_backed.empty() && plan.host_file_backed.size() != m.objects.size())
    return invalid("host_file_backed does not match the objects");
  if (!plan.moves_off_device_in_other_phase.empty() &&
      plan.moves_off_device_in_other_phase.size() != m.objects.size())
    return invalid("moves_off_device_in_other_phase does not match the objects");
  if (!plan.ownership.empty() && plan.ownership.size() != m.objects.size())
    return invalid("ownership does not match the objects");
  if (!plan.host_tier.empty() && plan.host_tier.size() != m.objects.size())
    return invalid("host_tier does not match the objects");
  if (options.stage_bw_bytes_per_ms < 0.0)
    return invalid("stage bandwidth must be positive when given (measured, never hard-coded)");
  if (options.vmm.has_value() && !options.vmm->valid())
    return invalid("VMM cost model requires positive granule_bytes and per-granule timings");

  {
    ManifestKeys seen(m.objects.size());
    for (const ResourceObject& o : m.objects) {
      if (!seen.insert(unscoped_object_key_of(o))) return invalid("two objects share the same identity key");
    }
  }

  WalkResult r;
  r.steps.resize(n);
  std::optional<UseTimeline> local;
  if (!options.detail && (!timeline || !timeline->indexes(m))) timeline = &local.emplace(m);
  if (!options.detail && !timeline->valid_references()) return invalid("a use names no object");
  // Whole, read-only weights can use the precomputed visit list. State and
  // partial reads need interval tracking, including writes in earlier steps.
  auto whole_weight = [&](size_t id) {
    return !options.detail && plan.keep[id] != Keep::lent && is_weight_object_kind(m.objects[id].kind) &&
           (*timeline)[id].whole_reads;
  };

  std::vector<std::vector<PieceUse>> slice0_pieces(m.objects.size());
  std::map<std::pair<int, int>, std::vector<PieceUse>> extra_pieces;
  for (size_t s = 0; s < n; ++s) {
    for (const auto& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) return invalid("a use names no object");
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (whole_weight(size_t(u.object))) {
        if (plan.keep[size_t(u.object)] == Keep::host_read) {
          const uint64_t bytes = u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
          r.steps[s].host_read_bytes += bytes;
          r.host_read_total += bytes;
        }
        continue;
      }
      if (u.slice < 0 || u.slice >= std::max(o.slices, 1)) return invalid("a use names a slice the object lacks");
      if (u.offset > o.bytes || u.bytes > o.bytes - u.offset)
        return invalid("a use range exceeds the object's bytes");

      const uint64_t r_begin = u.offset;
      const uint64_t r_end = u.offset + u.bytes;
      const bool w = writes(uint8_t(u.access));
      uint64_t w_begin = 0, w_end = 0;
      if (w) {
        const uint64_t wb = u.write_bytes ? u.write_bytes : u.bytes;
        w_begin = (u.write_bytes == 0 && u.write_offset == 0) ? u.offset : u.write_offset;
        if (w_begin > o.bytes || wb > o.bytes - w_begin)
          return invalid("a use write range exceeds the object's bytes");
        w_end = w_begin + wb;
      }

      auto& list = (u.slice == 0) ? slice0_pieces[size_t(u.object)] : extra_pieces[{u.object, u.slice}];
      if (!list.empty() && list.back().step == int(s)) {
        PieceUse& p = list.back();
        if (p.sub_ranges.empty()) {
          p.sub_ranges.push_back({p.read_begin, p.read_end, p.has_write, p.write_begin, p.write_end});
        }
        p.sub_ranges.push_back({r_begin, r_end, w, w_begin, w_end});
        if (r_end > r_begin) {
          if (p.read_end == p.read_begin) {
            p.read_begin = r_begin;
            p.read_end = r_end;
          } else {
            p.read_begin = std::min(p.read_begin, r_begin);
            p.read_end = std::max(p.read_end, r_end);
          }
        }
        if (w) {
          if (!p.has_write) {
            p.has_write = true;
            p.write_begin = w_begin;
            p.write_end = w_end;
          } else {
            p.write_begin = std::min(p.write_begin, w_begin);
            p.write_end = std::max(p.write_end, w_end);
          }
        }
        p.in_place += u.read_in_place_bytes;
        p.access |= uint8_t(u.access);
      } else {
        PieceUse pu;
        pu.step = int(s);
        pu.read_begin = r_begin;
        pu.read_end = r_end;
        pu.has_write = w;
        pu.write_begin = w_begin;
        pu.write_end = w_end;
        pu.in_place = u.read_in_place_bytes;
        pu.access = uint8_t(u.access);
        list.push_back(pu);
      }
    }
  }

  std::vector<int64_t> lent(n + 1, 0), streamed(n + 1, 0), prefetch(n + 1, 0);
  auto add = [&](std::vector<int64_t>& d, int from, int to, uint64_t bytes) {  // steps from..to inclusive
    d[size_t(from)] += int64_t(bytes);
    d[size_t(to) + 1] -= int64_t(bytes);
  };
  auto item = [&](int step, int object, int slice, Keep how, bool pre, uint64_t bytes) {
    if (!options.detail) return;
    LiveItem li;
    li.object = object;
    li.slice = slice;
    li.how = how;
    li.prefetch = pre;
    li.bytes = bytes;
    if (object >= 0) {
      li.kind = m.objects[size_t(object)].kind;
      li.owner = m.objects[size_t(object)].owner;
    }
    r.steps[size_t(step)].live.push_back(li);
  };

  std::vector<uint8_t> needs_host(m.objects.size(), 0);
  const int kNoStep = int(n) + 1;
  std::vector<int> host_first_wb(m.objects.size(), kNoStep), host_last_wb(m.objects.size(), -1);
  std::vector<int> host_first_pull(m.objects.size(), kNoStep), host_last_pull(m.objects.size(), -1);
  std::vector<int> host_first_use(m.objects.size(), kNoStep), host_last_use(m.objects.size(), -1);
  uint64_t max_stage_piece_bytes = 0;
  auto is_obj_pageable = [&](size_t id) -> bool {
    if (!plan.host_tier.empty() && plan.host_tier[id] != int8_t(FLYX_RES_HOST_UNSPECIFIED)) {
      return plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
    }
    return !plan.host_pageable.empty() && plan.host_pageable[id] != 0;
  };

  using Interval = std::pair<uint64_t, uint64_t>;  // [begin, end)
  const auto merge_into = [](std::vector<Interval>& xs, uint64_t begin, uint64_t end) {
    if (begin >= end) return;
    if (xs.empty() || begin > xs.back().second) {
      xs.push_back({begin, end});
      return;
    }
    auto lo = std::lower_bound(xs.begin(), xs.end(), begin,
                               [](const Interval& x, uint64_t v) { return x.second < v; });
    auto hi = lo;
    uint64_t b = begin, e = end;
    while (hi != xs.end() && hi->first <= e) {
      b = std::min(b, hi->first);
      e = std::max(e, hi->second);
      ++hi;
    }
    if (lo == hi) {
      xs.insert(lo, {b, e});
    } else {
      *lo = {b, e};
      xs.erase(lo + 1, hi);
    }
  };
  auto granule_union_bytes = [&](const std::vector<Interval>& ivs, uint64_t g, uint64_t cap) -> uint64_t {
    uint64_t touched = 0;
    if (g > 0 && cap >= g) {
      std::vector<Interval> g_ivs;
      for (const Interval& iv : ivs) {
        if (iv.second <= iv.first) continue;
        const uint64_t glo = (iv.first / g) * g;
        const uint64_t ghi = ((iv.second + g - 1) / g) * g;
        merge_into(g_ivs, glo, ghi);
      }
      for (const Interval& iv : g_ivs) touched += iv.second - iv.first;
    } else {
      for (const Interval& iv : ivs) touched += iv.second - iv.first;
    }
    return std::min(cap, touched);
  };

  std::vector<std::vector<Interval>> active_state_ivs(m.objects.size());
  std::vector<uint8_t> active_state_partial(m.objects.size(), 0);
  auto collect_piece_uses = [&](int oid, const std::vector<PieceUse>& uses) {
    const uint64_t cap = m.objects[size_t(oid)].bytes;
    auto& dst = active_state_ivs[size_t(oid)];
    for (const PieceUse& pu : uses) {
      if (!pu.sub_ranges.empty()) {
        for (const SubUseRange& sr : pu.sub_ranges) {
          if (sr.r_end > sr.r_begin) merge_into(dst, sr.r_begin, std::min(sr.r_end, cap));
          if (sr.has_write && sr.w_end > sr.w_begin) merge_into(dst, sr.w_begin, std::min(sr.w_end, cap));
        }
      } else {
        if (pu.read_end > pu.read_begin) merge_into(dst, pu.read_begin, std::min(pu.read_end, cap));
        if (pu.has_write && pu.write_end > pu.write_begin) merge_into(dst, pu.write_begin, std::min(pu.write_end, cap));
      }
    }
  };
  for (const ResourceObject& o : m.objects) {
    if (!o.persistent || is_weight_object_kind(o.kind) || o.bytes == 0) continue;
    if (!slice0_pieces[size_t(o.id)].empty()) collect_piece_uses(o.id, slice0_pieces[size_t(o.id)]);
    if (!extra_pieces.empty()) {
      for (auto it = extra_pieces.lower_bound({o.id, 1}); it != extra_pieces.end() && it->first.first == o.id; ++it) {
        collect_piece_uses(o.id, it->second);
      }
    }
    const auto& ivs = active_state_ivs[size_t(o.id)];
    if (!ivs.empty() && !(ivs.size() == 1 && ivs[0].first == 0 && ivs[0].second >= o.bytes)) {
      active_state_partial[size_t(o.id)] = 1;
    }
  }

  for (const ResourceObject& o : m.objects) {
    const size_t id = size_t(o.id);
    if (plan.keep[id] == Keep::resident) {
      uint64_t res_b = o.bytes;
      if (active_state_partial[id]) {
        res_b = 0;
        for (const Interval& iv : active_state_ivs[id]) {
          res_b += iv.second - iv.first;
          r.resident_spans.push_back({o.id, 0, iv.second - iv.first, iv.first});
        }
      }
      r.resident_bytes += res_b;
      if (options.detail) {
        for (size_t s = 0; s < n; ++s) item(int(s), o.id, 0, Keep::resident, false, res_b);
      }
      const bool single_copy =
          !plan.ownership.empty() && plan.ownership[id] == OwnershipPolicy::single_copy;
      if (!single_copy && !plan.moves_off_device_in_other_phase.empty() &&
          plan.moves_off_device_in_other_phase[id] != 0) {
        needs_host[id] = 1;
        r.other_phase_host_bytes += res_b;
      }
    } else if (plan.keep[id] == Keep::host_read) {
      needs_host[id] = 1;
      if (active_state_partial[id]) {
        for (const Interval& iv : active_state_ivs[id]) {
          r.resident_spans.push_back({o.id, 0, iv.second - iv.first, iv.first});
        }
      }
    }
  }
  std::vector<std::vector<Interval>> host_touched_intervals(m.objects.size());

  auto emit_pull = [&](std::pair<int, int> key, int first, int prev_wb_step,
                       std::span<const Interval> pull_intervals) {
    uint64_t pull_bytes = 0;
    for (const Interval& p : pull_intervals) pull_bytes += p.second - p.first;
    if (pull_bytes > 0) {
      needs_host[size_t(key.first)] = 1;
      host_first_pull[size_t(key.first)] = std::min(host_first_pull[size_t(key.first)], first);
      host_last_pull[size_t(key.first)] = std::max(host_last_pull[size_t(key.first)], first);
      r.steps[size_t(first)].h2d_before += pull_bytes;
      r.h2d_total += pull_bytes;
      const int pull_step = first - plan.pull_ahead;
      const bool pageable = is_obj_pageable(size_t(key.first));
      const int64_t stage_ahead_eff = plan.stage_ahead > 0 ? plan.stage_ahead : plan.pull_ahead;
      for (const Interval& p : pull_intervals) {
        const uint64_t plen = p.second - p.first;
        if (pageable) {
          const int64_t stage_from = int64_t(pull_step) - stage_ahead_eff;
          const int64_t stage_step =
              prev_wb_step >= 0 ? std::max<int64_t>(stage_from, int64_t(prev_wb_step) + 1) : stage_from;
          max_stage_piece_bytes = std::max(max_stage_piece_bytes, plen);
          const double sms = options.stage_bw_bytes_per_ms > 0.0
                                 ? double(plen) / options.stage_bw_bytes_per_ms
                                 : 0.0;
          r.stage_ms_total += sms;
          if (stage_step < 0) {
            r.stage_before_first.push_back({key.first, key.second, plen, p.first});
            if (n > 0) r.steps[0].stage_ms += sms;
          } else {
            r.steps[size_t(stage_step)].stage.push_back({key.first, key.second, plen, p.first});
            r.steps[size_t(stage_step)].stage_ms += sms;
          }
        }
        if (pull_step < 0) {
          r.pull_before_first.push_back({key.first, key.second, plen, p.first});
          if (first > 0) {
            add(prefetch, 0, first - 1, plen);
            for (int ps = 0; ps < first; ++ps) item(ps, key.first, key.second, Keep::streamed, true, plen);
          }
        } else {
          r.steps[size_t(pull_step)].pull_for_next.push_back({key.first, key.second, plen, p.first});
          add(prefetch, pull_step, first - 1, plen);
          for (int ps = pull_step; ps < first; ++ps) item(ps, key.first, key.second, Keep::streamed, true, plen);
        }
      }
    }
  };

  auto process_piece = [&](std::pair<int, int> key, const std::vector<PieceUse>& uses) {
    const ResourceObject& o = m.objects[size_t(key.first)];
    const Keep how = plan.keep[size_t(key.first)];
    host_first_use[size_t(key.first)] = std::min(host_first_use[size_t(key.first)], uses.front().step);
    host_last_use[size_t(key.first)] = std::max(host_last_use[size_t(key.first)], uses.back().step);
    if (how == Keep::resident) return;
    if (how == Keep::host_read) {
      for (const PieceUse& u : uses) {
        const uint64_t b = u.in_place ? u.in_place : u.bytes();
        r.steps[size_t(u.step)].host_read_bytes += b;
        r.host_read_total += b;
      }
      return;
    }
    if (how == Keep::lent) {
      uint64_t r_begin = uses.front().read_begin, r_end = uses.front().read_end;
      for (const PieceUse& u : uses) {
        if (u.read_end > u.read_begin) {
          if (r_end == r_begin) {
            r_begin = u.read_begin;
            r_end = u.read_end;
          } else {
            r_begin = std::min(r_begin, u.read_begin);
            r_end = std::max(r_end, u.read_end);
          }
        }
      }
      const uint64_t bytes = r_end - r_begin;
      const int first = uses.front().step, last = uses.back().step;
      add(lent, first, last, bytes);
      for (int s = first; s <= last; ++s) item(s, key.first, key.second, Keep::lent, false, bytes);
      r.steps[size_t(first)].allocate.push_back({key.first, key.second, bytes, r_begin});
      r.steps[size_t(last)].release.push_back({key.first, key.second, bytes, r_begin});
      return;
    }
    const bool hold = !plan.hold_between_uses.empty() && plan.hold_between_uses[size_t(key.first)];
    struct Run {
      int a, b;
      size_t first_use, last_use;
    };
    auto add_minus_written = [&](std::vector<Interval>& dst, uint64_t lo, uint64_t hi,
                                 const std::vector<Interval>& written) {
      if (hi <= lo) return;
      uint64_t cur = lo;
      for (const Interval& wiv : written) {
        if (wiv.second <= cur) continue;
        if (wiv.first >= hi) break;
        if (wiv.first > cur) merge_into(dst, cur, wiv.first);
        cur = std::max(cur, wiv.second);
        if (cur >= hi) break;
      }
      if (cur < hi) merge_into(dst, cur, hi);
    };
    auto pull_candidate = [&](size_t first, size_t last, const std::vector<Interval>& host_before,
                              bool is_first_run) -> std::vector<Interval> {
      uint64_t rb = 0, re = 0;
      bool has_r = false, multi = false, has_first_write = false;
      uint64_t first_write_begin = 0;
      for (size_t i = first; i <= last; ++i) {
        if (!uses[i].sub_ranges.empty()) multi = true;
        if (uses[i].read_end > uses[i].read_begin) {
          if (!has_r) {
            rb = uses[i].read_begin;
            re = uses[i].read_end;
            has_r = true;
          } else {
            rb = std::min(rb, uses[i].read_begin);
            re = std::max(re, uses[i].read_end);
          }
        }
        if (uses[i].has_write && !has_first_write) {
          first_write_begin = uses[i].write_begin;
          has_first_write = true;
        }
      }
      if (!has_r) return {};
      std::vector<Interval> candidate;
      if (multi) {
        std::vector<Interval> read_ivs, pre_write_ivs, write_ivs, written_so_far;
        const auto process_sub = [&](const SubUseRange& sr) {
          if (sr.r_end > sr.r_begin) {
            merge_into(read_ivs, sr.r_begin, sr.r_end);
            if (!sr.has_write) {
              add_minus_written(pre_write_ivs, sr.r_begin, sr.r_end, written_so_far);
            } else {
              if (sr.w_begin > sr.r_begin) {
                add_minus_written(pre_write_ivs, sr.r_begin, std::min(sr.r_end, sr.w_begin), written_so_far);
              }
              if (sr.w_end < sr.r_end) {
                add_minus_written(pre_write_ivs, std::max(sr.r_begin, sr.w_end), sr.r_end, written_so_far);
              }
            }
          }
          if (sr.has_write && sr.w_end > sr.w_begin) {
            merge_into(written_so_far, sr.w_begin, sr.w_end);
            merge_into(write_ivs, sr.w_begin, sr.w_end);
          }
        };
        for (size_t i = first; i <= last; ++i) {
          if (!uses[i].sub_ranges.empty()) {
            for (const SubUseRange& sr : uses[i].sub_ranges) process_sub(sr);
          } else {
            process_sub({uses[i].read_begin, uses[i].read_end, uses[i].has_write, uses[i].write_begin,
                         uses[i].write_end});
          }
        }
        for (const Interval& v : host_before) {
          for (const Interval& rd : read_ivs) {
            const uint64_t b = std::max(v.first, rd.first), e = std::min(v.second, rd.second);
            if (b < e) {
              if (is_first_run && o.prior_host_valid_bytes > 0) {
                add_minus_written(candidate, b, e, write_ivs);
              } else {
                merge_into(candidate, b, e);
              }
            }
          }
        }
        for (const Interval& pw : pre_write_ivs) merge_into(candidate, pw.first, pw.second);
      } else {
        for (const Interval& v : host_before) {
          const uint64_t b = std::max(v.first, rb), e = std::min(v.second, re);
          if (b < e) merge_into(candidate, b, e);
        }
        const uint64_t prefix_end = has_first_write ? std::min(first_write_begin, re) : re;
        if (rb < prefix_end) merge_into(candidate, rb, prefix_end);
      }
      return candidate;
    };
    auto write_intervals = [&](size_t first, size_t last) -> std::vector<Interval> {
      bool multi = false, has_w = false;
      uint64_t wb = 0, we = 0;
      for (size_t i = first; i <= last; ++i) {
        if (!uses[i].sub_ranges.empty()) multi = true;
        if (uses[i].has_write) {
          if (!has_w) {
            wb = uses[i].write_begin;
            we = uses[i].write_end;
            has_w = true;
          } else {
            wb = std::min(wb, uses[i].write_begin);
            we = std::max(we, uses[i].write_end);
          }
        }
      }
      if (!has_w) return {};
      if (!multi) return {{wb, we}};
      std::vector<Interval> ivs;
      for (size_t i = first; i <= last; ++i) {
        const auto add_write = [&](const SubUseRange& sr) {
          if (sr.has_write && sr.w_end > sr.w_begin) merge_into(ivs, sr.w_begin, sr.w_end);
        };
        if (!uses[i].sub_ranges.empty()) {
          for (const SubUseRange& sr : uses[i].sub_ranges) add_write(sr);
        } else {
          add_write({uses[i].read_begin, uses[i].read_end, uses[i].has_write, uses[i].write_begin,
                     uses[i].write_end});
        }
      }
      return ivs;
    };
    std::vector<Run> blocks;
    for (size_t i = 0; i < uses.size(); ++i) {
      if (!blocks.empty() && (hold || uses[i].step == blocks.back().b + 1)) {
        blocks.back().b = uses[i].step;
        blocks.back().last_use = i;
      } else {
        blocks.push_back({uses[i].step, uses[i].step, i, i});
      }
    }
    std::vector<Run> runs;
    {
      std::vector<Interval> host_before_first;
      if (o.prior_host_valid_bytes > 0) {
        host_before_first.push_back({0, std::min(o.prior_host_valid_bytes, o.bytes)});
      }
      std::vector<Interval> top_before;  // host-valid before the top (last decided) run
      std::vector<Interval> host_after;  // host-valid after the top run (write-back at its last step)
      std::vector<std::vector<Interval>> chain_added;  // per run from chain_base up: its host_after minus its before
      size_t chain_base = 0;
      const auto minus = [&](const std::vector<Interval>& a, const std::vector<Interval>& b) {
        std::vector<Interval> out;
        for (const Interval& iv : a) add_minus_written(out, iv.first, iv.second, b);
        return out;
      };
      for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const Run& blk = blocks[bi];
        const bool later_block = bi + 1 < blocks.size();
        const auto exposed_wb = [&](size_t first, size_t last) -> std::vector<Interval> {
          return (o.persistent || later_block) ? write_intervals(first, last) : std::vector<Interval>{};
        };
        const auto cand = runs.empty() ? std::vector<Interval>{}
                                       : pull_candidate(blk.first_use, blk.last_use, host_after, false);
        std::vector<Interval> pull;
        if (!runs.empty() && !cand.empty() && blk.a - plan.pull_ahead <= runs.back().b) {
          runs.back().b = blk.b;
          runs.back().last_use = blk.last_use;
          for (;;) {
            const size_t top = runs.size() - 1;
            pull = pull_candidate(runs[top].first_use, runs[top].last_use, top_before, top == 0);
            if (pull.empty() || top == chain_base) break;
            top_before = minus(top_before, chain_added[top - 1 - chain_base]);
            runs[top - 1].b = runs[top].b;
            runs[top - 1].last_use = runs[top].last_use;
            runs.pop_back();
            chain_added.pop_back();
          }
        } else {
          if (runs.empty()) {
            top_before = host_before_first;
            pull = pull_candidate(blk.first_use, blk.last_use, top_before, true);
          } else {
            if (blk.a - plan.pull_ahead > runs.back().b) {
              chain_base = runs.size();
              chain_added.clear();
            }
            top_before = std::move(host_after);
            pull = cand;
          }
          runs.push_back(blk);
          chain_added.emplace_back();
        }
        const Run& cur = runs.back();
        host_after = top_before;
        for (const Interval& iv : pull) merge_into(host_after, iv.first, iv.second);
        for (const Interval& iv : exposed_wb(cur.first_use, cur.last_use)) merge_into(host_after, iv.first, iv.second);
        chain_added.back() = minus(host_after, top_before);
      }
    }
    std::vector<uint64_t> run_begin(runs.size(), 0), run_bytes(runs.size(), 0);
    std::vector<uint64_t> run_w_begin(runs.size(), 0), run_w_bytes(runs.size(), 0);
    std::vector<bool> run_writes(runs.size(), false);
    std::vector<bool> run_multi_plane(runs.size(), false);
    std::vector<std::vector<Interval>> run_read_ivs(runs.size());
    std::vector<std::vector<Interval>> run_pre_write_ivs(runs.size());
    std::vector<std::vector<Interval>> run_write_ivs(runs.size());
    std::vector<std::optional<uint64_t>> run_first_write_begin(runs.size());
    for (size_t k = 0; k < runs.size(); ++k) {
      uint64_t rb = 0, re = 0;
      bool has_r = false;
      uint64_t wb = 0, we = 0;
      bool has_w = false;
      bool multi = false;
      for (size_t i = runs[k].first_use; i <= runs[k].last_use; ++i) {
        if (!uses[i].sub_ranges.empty()) multi = true;
        if (uses[i].read_end > uses[i].read_begin) {
          if (!has_r) {
            rb = uses[i].read_begin;
            re = uses[i].read_end;
            has_r = true;
          } else {
            rb = std::min(rb, uses[i].read_begin);
            re = std::max(re, uses[i].read_end);
          }
        }
        if (uses[i].has_write) {
          if (!run_first_write_begin[k].has_value()) run_first_write_begin[k] = uses[i].write_begin;
          if (!has_w) {
            wb = uses[i].write_begin;
            we = uses[i].write_end;
            has_w = true;
          } else {
            wb = std::min(wb, uses[i].write_begin);
            we = std::max(we, uses[i].write_end);
          }
        }
      }
      run_begin[k] = rb;
      run_bytes[k] = has_r ? (re - rb) : 0;
      run_writes[k] = has_w;
      run_w_begin[k] = wb;
      run_w_bytes[k] = has_w ? (we - wb) : 0;
      run_multi_plane[k] = multi;
      if (multi) {
        std::vector<Interval> written_so_far;
        for (size_t i = runs[k].first_use; i <= runs[k].last_use; ++i) {
          const auto process_sub = [&](const SubUseRange& sr) {
            if (sr.r_end > sr.r_begin) {
              merge_into(run_read_ivs[k], sr.r_begin, sr.r_end);
              if (!sr.has_write) {
                add_minus_written(run_pre_write_ivs[k], sr.r_begin, sr.r_end, written_so_far);
              } else {
                if (sr.w_begin > sr.r_begin) {
                  add_minus_written(run_pre_write_ivs[k], sr.r_begin, std::min(sr.r_end, sr.w_begin), written_so_far);
                }
                if (sr.w_end < sr.r_end) {
                  add_minus_written(run_pre_write_ivs[k], std::max(sr.r_begin, sr.w_end), sr.r_end, written_so_far);
                }
              }
            }
            if (sr.has_write && sr.w_end > sr.w_begin) {
              merge_into(written_so_far, sr.w_begin, sr.w_end);
              merge_into(run_write_ivs[k], sr.w_begin, sr.w_end);
            }
          };
          if (!uses[i].sub_ranges.empty()) {
            for (const SubUseRange& sr : uses[i].sub_ranges) process_sub(sr);
          } else {
            process_sub({uses[i].read_begin, uses[i].read_end, uses[i].has_write, uses[i].write_begin,
                         uses[i].write_end});
          }
        }
      }
    }
    int prev_wb_step = -1;  // last step at which an earlier run of this piece enqueued a write-back
    std::vector<Interval> host_valid;
    if (o.prior_host_valid_bytes > 0) {
      host_valid.push_back({0, std::min(o.prior_host_valid_bytes, o.bytes)});
    }
    for (size_t k = 0; k < runs.size(); ++k) {
      const Run& run = runs[k];
      const uint64_t bytes = run_bytes[k];
      const uint64_t off = run_begin[k];
      add(streamed, run.a, run.b, bytes);
      for (int s = run.a; s <= run.b; ++s) item(s, key.first, key.second, Keep::streamed, false, bytes);

      std::vector<Interval> pull_intervals, allocate_intervals;
      if (bytes > 0) {
        const uint64_t re = off + bytes;
        std::vector<Interval> candidate;
        if (run_multi_plane[k]) {
          for (const Interval& v : host_valid) {
            for (const Interval& rd : run_read_ivs[k]) {
              const uint64_t b = std::max(v.first, rd.first), e = std::min(v.second, rd.second);
              if (b < e) {
                if (k == 0 && o.prior_host_valid_bytes > 0) {
                  add_minus_written(candidate, b, e, run_write_ivs[k]);
                } else {
                  merge_into(candidate, b, e);
                }
              }
            }
          }
          for (const Interval& pw : run_pre_write_ivs[k]) merge_into(candidate, pw.first, pw.second);
        } else {
          for (const Interval& v : host_valid) {
            const uint64_t b = std::max(v.first, off), e = std::min(v.second, re);
            if (b < e) candidate.push_back({b, e});
          }
          const uint64_t prefix_end = run_first_write_begin[k].has_value()
                                          ? std::min(*run_first_write_begin[k], re)
                                          : re;
          merge_into(candidate, off, prefix_end);
        }
        pull_intervals = std::move(candidate);
        if (run_multi_plane[k]) {
          uint64_t padding = bytes;
          for (const Interval& rd : run_read_ivs[k]) {
            add_minus_written(allocate_intervals, rd.first, rd.second, pull_intervals);
            padding -= rd.second - rd.first;
          }
          for (int s = run.a; s <= run.b; ++s) r.steps[size_t(s)].streamed_padding_bytes += padding;
        } else {
          add_minus_written(allocate_intervals, off, re, pull_intervals);
        }
      }

      emit_pull(key, run.a, prev_wb_step, pull_intervals);
      for (const Interval& a : allocate_intervals)
        r.steps[size_t(run.a)].allocate.push_back({key.first, key.second, a.second - a.first, a.first});
      if (!pull_intervals.empty() || !allocate_intervals.empty()) {
        for (const Interval& p : pull_intervals)
          r.steps[size_t(run.b)].release.push_back({key.first, key.second, p.second - p.first, p.first});
        for (const Interval& a : allocate_intervals)
          r.steps[size_t(run.b)].release.push_back({key.first, key.second, a.second - a.first, a.first});
      } else {
        r.steps[size_t(run.b)].release.push_back({key.first, key.second, bytes, off});
      }
      const bool later = k + 1 < runs.size();
      const bool writes_back = run_writes[k] && (o.persistent || later);
      if (writes_back) {
        needs_host[size_t(key.first)] = 1;
        host_first_wb[size_t(key.first)] = std::min(host_first_wb[size_t(key.first)], run.b);
        host_last_wb[size_t(key.first)] = std::max(host_last_wb[size_t(key.first)], run.b);
        if (run_multi_plane[k]) {
          for (const Interval& wiv : run_write_ivs[k]) {
            const uint64_t wb_len = wiv.second - wiv.first;
            r.steps[size_t(run.b)].d2h_after += wb_len;
            r.d2h_total += wb_len;
            r.steps[size_t(run.b)].write_back.push_back({key.first, key.second, wb_len, wiv.first});
          }
        } else {
          r.steps[size_t(run.b)].d2h_after += run_w_bytes[k];
          r.d2h_total += run_w_bytes[k];
          r.steps[size_t(run.b)].write_back.push_back({key.first, key.second, run_w_bytes[k], run_w_begin[k]});
        }
      }
      if (writes_back) prev_wb_step = run.b;
      for (const Interval& p : pull_intervals) merge_into(host_valid, p.first, p.second);
      if (writes_back) {
        if (run_multi_plane[k]) {
          for (const Interval& wiv : run_write_ivs[k]) merge_into(host_valid, wiv.first, wiv.second);
        } else {
          merge_into(host_valid, run_w_begin[k], run_w_begin[k] + run_w_bytes[k]);
        }
      }
    }
    for (const Interval& iv : host_valid) {
      merge_into(host_touched_intervals[size_t(key.first)], iv.first, iv.second);
    }
    for (size_t i = 0; i + 1 < uses.size(); ++i) {
      if (uses[i + 1].step <= uses[i].step + 1) continue;
      ReuseGap g;
      g.from = uses[i].step;
      g.to = uses[i + 1].step;
      g.piece = {key.first, key.second, std::max(uses[i].bytes(), uses[i + 1].bytes()),
                 std::min(uses[i].read_begin, uses[i + 1].read_begin)};
      g.hold_byte_steps = g.piece.bytes * uint64_t(g.to - g.from - 1);
      g.repull_h2d = reads(uses[i + 1].access) ? uses[i + 1].bytes() : 0;
      g.repull_d2h = uses[i].has_write ? uses[i].write_bytes() : 0;
      r.gaps.push_back(g);
    }
  };
  for (int oid = 0; oid < int(m.objects.size()); ++oid) {
    if (whole_weight(size_t(oid))) {
      if (plan.keep[size_t(oid)] == Keep::streamed) {
        const uint64_t bytes = m.objects[size_t(oid)].bytes;
        const bool hold = !plan.hold_between_uses.empty() && plan.hold_between_uses[size_t(oid)];
        const auto visits = timeline->uses(oid);
        int first = visits.front();
        auto finish = [&](int last) {
          add(streamed, first, last, bytes);
          const Interval whole{0, bytes};
          emit_pull({oid, 0}, first, -1, std::span{&whole, 1});
          r.steps[size_t(last)].release.push_back({oid, 0, bytes, 0});
        };
        for (size_t i = 1; i < visits.size(); ++i) {
          const int from = visits[i - 1], to = visits[i];
          if (to == from + 1) continue;
          r.gaps.push_back({{oid, 0, bytes, 0}, from, to, bytes * uint64_t(to - from - 1), bytes, 0});
          if (!hold && to - plan.pull_ahead > from) {
            finish(from);
            first = to;
          }
        }
        finish(visits.back());
      }
      continue;
    }
    if (!slice0_pieces[size_t(oid)].empty()) {
      process_piece({oid, 0}, slice0_pieces[size_t(oid)]);
    }
    if (!extra_pieces.empty()) {
      for (auto it = extra_pieces.lower_bound({oid, 1}); it != extra_pieces.end() && it->first.first == oid; ++it) {
        process_piece(it->first, it->second);
      }
    }
  }

  {
    std::vector<std::array<int64_t, 12>> host_diff(n + 1);
    std::vector<int64_t> pageable_diff(n + 1, 0);
    for (auto& a : host_diff) a.fill(0);
    const uint64_t host_gran = options.vmm.has_value() ? options.vmm->granule_bytes : options.held_granule_bytes;
    for (const ResourceObject& o : m.objects) {
      if (!needs_host[size_t(o.id)] || o.bytes == 0 || n == 0) continue;
      uint64_t obj_host_bytes = o.bytes;
      if (o.persistent && !is_weight_object_kind(o.kind)) {
        if (plan.keep[size_t(o.id)] == Keep::streamed && !host_touched_intervals[size_t(o.id)].empty()) {
          obj_host_bytes = granule_union_bytes(host_touched_intervals[size_t(o.id)], host_gran, o.bytes);
        } else if (active_state_partial[size_t(o.id)]) {
          obj_host_bytes = granule_union_bytes(active_state_ivs[size_t(o.id)], host_gran, o.bytes);
        }
      }
      r.host_bytes_ever_needed += obj_host_bytes;
      const bool pageable = is_obj_pageable(size_t(o.id));
      int b = 0, e = int(n) - 1;
      if (!o.persistent && !is_weight_object_kind(o.kind)) {
        if (host_first_wb[size_t(o.id)] < kNoStep) {
          b = host_first_wb[size_t(o.id)];
          e = std::max(host_last_pull[size_t(o.id)], host_last_wb[size_t(o.id)]);
        } else {
          b = host_first_pull[size_t(o.id)] < kNoStep ? host_first_pull[size_t(o.id)]
                                                       : host_first_use[size_t(o.id)];
          e = host_last_pull[size_t(o.id)] >= 0 ? host_last_pull[size_t(o.id)] : host_last_use[size_t(o.id)];
        }
        b = std::max(b, 0);
        e = std::min(e, int(n) - 1);
        if (e < b) continue;
        r.steps[size_t(e)].release_host.push_back({o.id, 0, o.bytes, 0});
      }
      if (pageable) {
        r.pageable_bytes += obj_host_bytes;  // sits in pageable RAM; staged through the pinned ring / pageable decode gather
        const bool file_backed = !plan.host_file_backed.empty() && plan.host_file_backed[size_t(o.id)] != 0;
        if (!file_backed) {
          r.private_pageable_bytes += obj_host_bytes;
          pageable_diff[size_t(b)] += int64_t(obj_host_bytes);
          pageable_diff[size_t(e) + 1] -= int64_t(obj_host_bytes);
        }
        continue;
      }
      host_diff[size_t(b)][size_t(o.kind)] += int64_t(obj_host_bytes);
      host_diff[size_t(e) + 1][size_t(o.kind)] -= int64_t(obj_host_bytes);
    }
    r.stage_ring_bytes = compute_stage_ring_bytes(m, r, plan.pull_ahead, max_stage_piece_bytes);
    if (r.stage_ring_bytes > 0 && n > 0) {
      host_diff[0][size_t(ObjectKind::staging)] += int64_t(r.stage_ring_bytes);
      host_diff[n][size_t(ObjectKind::staging)] -= int64_t(r.stage_ring_bytes);
    }
    std::array<uint64_t, 12> cur_host{};
    cur_host.fill(0);
    int64_t cur_pageable = 0;
    for (size_t s = 0; s < n; ++s) {
      uint64_t total = 0;
      for (size_t k = 0; k < 12; ++k) {
        cur_host[k] = uint64_t(int64_t(cur_host[k]) + host_diff[s][k]);
        total += cur_host[k];
      }
      if (total > r.host_peak_bytes) {
        r.host_peak_bytes = total;
        r.host_peak_step = int(s);
        r.host_peak_by_kind = cur_host;
      }
      cur_pageable += pageable_diff[s];
      if (cur_pageable > 0 && uint64_t(cur_pageable) > r.host_pageable_peak_bytes) {
        r.host_pageable_peak_bytes = uint64_t(cur_pageable);
      }
    }
  }

  int64_t run_lent = 0, run_streamed = 0, run_prefetch = 0;
  for (size_t s = 0; s < n; ++s) {
    run_lent += lent[s];
    run_streamed += streamed[s];
    run_prefetch += prefetch[s];
    StepWalk& w = r.steps[s];
    w.resident_bytes = r.resident_bytes;
    w.lent_bytes = uint64_t(run_lent);
    w.streamed_bytes = uint64_t(run_streamed);
    w.prefetch_bytes = uint64_t(run_prefetch);
    w.workspace_bytes = m.steps[s].workspace_bytes();
    if (w.workspace_bytes) item(int(s), -1, 0, Keep::lent, false, w.workspace_bytes);
    w.live_bytes = w.resident_bytes + w.lent_bytes + w.streamed_bytes + w.prefetch_bytes + w.workspace_bytes;
    if (w.live_bytes > r.peak_bytes || r.peak_step < 0) {
      r.peak_bytes = w.live_bytes;
      r.peak_step = int(s);
    }
  }

  const bool ws_in_arena =
      options.include_workspace_in_arena && ((options.stream_arena_kind_mask & kWorkspaceClassBit) != 0u);
  StreamArenaOptions arena_opt;
  arena_opt.object_kind_mask = options.stream_arena_kind_mask;
  arena_opt.include_workspace = options.include_workspace_in_arena;
  arena_opt.include_lent = options.include_lent_in_arena;
  arena_opt.optimize_wb_overlap = false;
  arena_opt.compute_legacy_vmm = false;
  arena_opt.carried_prefill_bytes = options.carried_prefill_bytes;
  const StreamArenaSize arena = measure_stream_arena(m, plan, r, arena_opt);
  if (!arena.valid) return invalid("the walk's streamed pieces do not pair into a transient arena");
  r.stream_arena_bytes = arena.arena_bytes;
  r.carried_prefill_bytes = options.carried_prefill_bytes > 0
                                ? ((options.carried_prefill_bytes + kStreamArenaAlignBytes - 1) /
                                   kStreamArenaAlignBytes * kStreamArenaAlignBytes)
                                : 0;
  r.peak_streamed_bytes = arena.peak_streamed_bytes;
  r.peak_transient_bytes = arena.peak_transient_bytes;
  r.arena_packing_waste_bytes =
      arena.arena_bytes >= arena.peak_transient_bytes ? (arena.arena_bytes - arena.peak_transient_bytes) : 0;

  const bool price_vmm = options.vmm.has_value();
  const uint64_t gran = price_vmm ? options.vmm->granule_bytes : options.held_granule_bytes;
  const uint64_t round_gran = gran > 0 ? gran : kLegacyVmmGranuleBytes;
  const auto kind_active = [&](interfaces::ObjectKind k) -> bool {
    const uint32_t bit = uint32_t(k);
    return bit < 32u && (options.stream_arena_kind_mask & (1u << bit)) != 0u;
  };
  const bool ws_class_active = (options.stream_arena_kind_mask & kWorkspaceClassBit) != 0u;

  std::vector<std::vector<uint32_t>> gran_refs;
  if (price_vmm) gran_refs.resize(m.objects.size());

  std::vector<std::vector<uint32_t>> held_refs(m.objects.size());
  uint64_t held_cur_dev = 0;
  auto held_add = [&](int obj_id, uint64_t offset, uint64_t bytes) {
    if (bytes == 0 || obj_id < 0 || size_t(obj_id) >= m.objects.size()) return;
    const auto& obj = m.objects[size_t(obj_id)];
    if (!kind_active(obj.kind)) return;
    auto& refs = held_refs[size_t(obj_id)];
    const uint64_t g0 = offset / round_gran;
    const uint64_t g1 = (offset + bytes + round_gran - 1) / round_gran;
    if (refs.size() < g1) refs.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (refs[size_t(g)]++ == 0) held_cur_dev += round_gran;
    }
  };
  auto held_sub = [&](int obj_id, uint64_t offset, uint64_t bytes) {
    if (bytes == 0 || obj_id < 0 || size_t(obj_id) >= m.objects.size()) return;
    const auto& obj = m.objects[size_t(obj_id)];
    if (!kind_active(obj.kind)) return;
    auto& refs = held_refs[size_t(obj_id)];
    const uint64_t g0 = offset / round_gran;
    const uint64_t g1 = (offset + bytes + round_gran - 1) / round_gran;
    for (uint64_t g = g0; g < g1 && g < refs.size(); ++g) {
      if (refs[size_t(g)] > 0 && --refs[size_t(g)] == 0) held_cur_dev -= round_gran;
    }
  };
  auto is_active_lent_piece = [&](const Piece& p) -> bool {
    if (options.include_lent_in_arena) return false;
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= m.objects.size()) return false;
    if (plan.keep[size_t(p.object)] != Keep::lent) return false;
    const auto& obj = m.objects[size_t(p.object)];
    if (options.exclude_decode_lent_rows && lives_in_decode_seq_allocation(obj.kind, obj.owner.kind)) return false;
    return kind_active(obj.kind);
  };
  auto is_packed_pool_weight = [&](const ResourceObject& o) -> bool {
    if (!options.pack_resident_weights_in_pool || !kind_active(o.kind)) return false;
    return o.kind == interfaces::ObjectKind::dense_weights || o.kind == interfaces::ObjectKind::expert_group ||
           o.kind == interfaces::ObjectKind::embed_weights || o.kind == interfaces::ObjectKind::head_weights ||
           o.kind == interfaces::ObjectKind::drafter_weights;
  };
  uint64_t packed_res_weights_bytes = 0;
  for (const auto& o : m.objects) {
    if (plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
      if (options.exclude_decode_lent_rows && lives_in_decode_seq_allocation(o.kind, o.owner.kind)) continue;
      if (is_packed_pool_weight(o)) {
        packed_res_weights_bytes = ((packed_res_weights_bytes + 255ull) & ~255ull) + o.bytes;
      } else if (active_state_partial[size_t(o.id)]) {
        for (const Interval& iv : active_state_ivs[size_t(o.id)]) {
          held_add(o.id, iv.first, iv.second - iv.first);
        }
      } else {
        if (kind_active(o.kind)) held_cur_dev += ceil_granules(o.bytes, round_gran) * round_gran;
      }
    }
  }
  for (const auto& p : r.pull_before_first) {
    if (is_active_lent_piece(p)) held_add(p.object, p.offset, p.bytes);
  }
  const uint64_t held_arena_bytes =
      ceil_granules(r.stream_arena_bytes + packed_res_weights_bytes, round_gran) * round_gran;
  if (n == 0) {
    r.held_peak_bytes = held_cur_dev + held_arena_bytes;
    r.held_peak_step = 0;
  }

  auto sim_acquire = [&](const Piece& p, StepWalk& w) {
    if (!price_vmm || p.bytes == 0) return;
    auto& refs = gran_refs[size_t(p.object)];
    const uint64_t first_g = p.offset / gran;
    const uint64_t end_g = (p.offset + p.bytes + gran - 1) / gran;
    if (refs.size() < end_g) refs.resize(size_t(end_g), 0);
    uint32_t newly_mapped = 0;
    uint32_t access_runs = 0;
    bool in_run = false;
    for (uint64_t g = first_g; g < end_g; ++g) {
      if (refs[size_t(g)] == 0) {
        ++newly_mapped;
        if (!in_run) {
          ++access_runs;
          in_run = true;
        }
      } else {
        in_run = false;
      }
      refs[size_t(g)] += 1;
    }
    w.vmm_map_calls += newly_mapped;
    w.vmm_mapped_granules += newly_mapped;
    w.vmm_access_calls += access_runs;
    w.vmm_access_granules += newly_mapped;
  };

  auto sim_release = [&](const Piece& p, StepWalk& w) {
    if (!price_vmm || p.bytes == 0) return;
    auto& refs = gran_refs[size_t(p.object)];
    const uint64_t first_g = p.offset / gran;
    const uint64_t end_g = (p.offset + p.bytes + gran - 1) / gran;
    uint32_t newly_unmapped = 0;
    uint32_t unmap_runs = 0;
    bool in_run = false;
    for (uint64_t g = first_g; g < end_g && g < refs.size(); ++g) {
      if (refs[size_t(g)] > 0) {
        refs[size_t(g)] -= 1;
        if (refs[size_t(g)] == 0) {
          ++newly_unmapped;
          if (!in_run) {
            ++unmap_runs;
            in_run = true;
          }
          continue;
        }
      }
      in_run = false;
    }
    w.vmm_unmap_calls += unmap_runs;
    w.vmm_unmapped_granules += newly_unmapped;
  };

  uint64_t prev_ws_g = 0;
  for (size_t s = 0; s < n; ++s) {
    StepWalk& w = r.steps[s];
    const uint64_t unarena_ws = ws_in_arena ? 0 : w.workspace_bytes;
    const uint64_t unarena_lent = options.include_lent_in_arena ? 0 : w.lent_bytes;
    w.arena_live_bytes = w.resident_bytes + unarena_lent + r.stream_arena_bytes + unarena_ws;
    if (w.arena_live_bytes > r.arena_peak_bytes || r.arena_peak_step < 0) {
      r.arena_peak_bytes = w.arena_live_bytes;
      r.arena_peak_step = int(s);
    }

    for (const auto& p : w.allocate) {
      if (is_active_lent_piece(p)) held_add(p.object, p.offset, p.bytes);
    }
    for (const auto& p : w.pull_for_next) {
      if (is_active_lent_piece(p)) held_add(p.object, p.offset, p.bytes);
    }
    const uint64_t held_ws_bytes =
        (!ws_in_arena && ws_class_active && w.workspace_bytes > 0)
            ? ceil_granules(w.workspace_bytes, round_gran) * round_gran
            : 0;
    w.held_bytes = held_cur_dev + held_arena_bytes + held_ws_bytes;
    if (w.held_bytes > r.held_peak_bytes || r.held_peak_step < 0) {
      r.held_peak_bytes = w.held_bytes;
      r.held_peak_step = int(s);
    }
    for (const auto& p : w.release) {
      if (is_active_lent_piece(p)) held_sub(p.object, p.offset, p.bytes);
    }

    if (price_vmm) {
      if (s == 0) {
        for (const auto& o : m.objects) {
          if (plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
            const auto count = uint32_t(ceil_granules(o.bytes, gran));
            w.vmm_map_calls += count;
            w.vmm_mapped_granules += count;
            ++w.vmm_access_calls;
            w.vmm_access_granules += count;
          }
        }
        if (r.stream_arena_bytes > 0) {
          const uint32_t arena_g = uint32_t(ceil_granules(r.stream_arena_bytes, gran));
          w.vmm_map_calls += arena_g;
          w.vmm_mapped_granules += arena_g;
          w.vmm_access_calls += 1;
          w.vmm_access_granules += arena_g;
        }
      }
      if (!ws_in_arena) {
        const uint64_t ws_g = ceil_granules(w.workspace_bytes, gran);
        if (ws_g > prev_ws_g) {
          const uint32_t delta = uint32_t(ws_g - prev_ws_g);
          w.vmm_map_calls += delta;
          w.vmm_mapped_granules += delta;
          w.vmm_access_calls += 1;
          w.vmm_access_granules += delta;
        } else if (ws_g < prev_ws_g) {
          const uint32_t delta = uint32_t(prev_ws_g - ws_g);
          w.vmm_unmap_calls += 1;
          w.vmm_unmapped_granules += delta;
        }
        prev_ws_g = ws_g;
      }

      if (!options.include_lent_in_arena) {
        for (const auto& p : w.allocate) {
          if (plan.keep[size_t(p.object)] == Keep::lent) sim_acquire(p, w);
        }
        for (const auto& p : w.release) {
          if (plan.keep[size_t(p.object)] == Keep::lent) sim_release(p, w);
        }
      }

      if (!ws_in_arena && s + 1 == n && prev_ws_g > 0) {
        w.vmm_unmap_calls += 1;
        w.vmm_unmapped_granules += uint32_t(prev_ws_g);
        prev_ws_g = 0;
      }

      const VmmCostModel& vm = *options.vmm;
      w.vmm_overhead_ms = double(w.vmm_mapped_granules) * vm.map_ms_per_granule +
                          double(w.vmm_unmapped_granules) * vm.unmap_ms_per_granule +
                          double(w.vmm_access_granules) * vm.access_ms_per_granule;
      r.vmm_map_calls_total += w.vmm_map_calls;
      r.vmm_unmap_calls_total += w.vmm_unmap_calls;
      r.vmm_access_calls_total += w.vmm_access_calls;
      r.vmm_mapped_granules_total += w.vmm_mapped_granules;
      r.vmm_unmapped_granules_total += w.vmm_unmapped_granules;
      r.vmm_access_granules_total += w.vmm_access_granules;
      r.vmm_overhead_total_ms += w.vmm_overhead_ms;
    }
  }
  return r;
}
}  // namespace flyx::plan
