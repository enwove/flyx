// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/resource_walk.h"

#include "core/plan/manifest_keys.h"
#include "core/plan/pool_layout.h"
#include "core/plan/stream_arena.h"

#include <algorithm>
#include <span>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

bool is_weight_kind(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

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
  // Populated only when 2+ StepUses hit the same (object, slice, step) (e.g. FP8 KV data + scale planes)
  // so disjoint sub-planes avoid bridging a multi-hundred-MiB empty gap on write_back / host backing.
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

uint64_t ceil_granules(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return 0;
  return (bytes + gran - 1) / gran;
}

// Simulate the contiguous pinned staging ring FIFO and cursor wrap across a walk to size stage_ring_bytes without
// slot overwrites or mid-pass wrap stalls. Matches StepExecutor's slot reuse schedule: slot s completes before
// step s's next stage (s >= 0, slot_for(s) reclaims slot_for(s - ring_slots)).
uint64_t compute_stage_ring_bytes(const WalkResult& r, int pull_ahead, uint64_t max_stage_piece_bytes) {
  if (max_stage_piece_bytes == 0) return 0;
  const uint64_t align = max_stage_piece_bytes >= 256 ? 256 : 1;
  auto align_up = [&](uint64_t v) -> uint64_t { return align == 1 ? v : ((v + align - 1) & ~(align - 1)); };

  // The executor's ring holds pull_ahead + 1 slots, and load_plan refuses a depth past the step count. Every depth at
  // or past the step count emits the same lists (each pull before the pass, every crossable run merged), so a deeper
  // walk is sized as that depth; at INT_MAX, pull_ahead + 1 would overflow.
  const int ahead = int(std::min<int64_t>(std::max(1, pull_ahead), std::max<int64_t>(1, int64_t(r.steps.size()))));
  const int64_t ring_slots = int64_t(ahead) + 1;
  auto slot_for = [&](int64_t issuer) -> int {
    int64_t s = issuer % ring_slots;
    return int(s < 0 ? s + ring_slots : s);
  };

  struct StageKey {
    int object = -1;
    int slice = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    bool operator==(const StageKey& o) const = default;
  };
  struct StageKeyHash {
    size_t operator()(const StageKey& k) const noexcept {
      uint64_t h = uint64_t(uint32_t(k.object)) * 11400714819323198485ull;
      h ^= uint64_t(uint32_t(k.slice)) * 14029467366897019727ull;
      h ^= k.offset * 1609587929392839161ull;
      h ^= k.bytes * 9650029242287828579ull;
      return size_t(h ^ (h >> 33));
    }
  };

  // Link identical pieces by their allocation index. A separate deque per expert
  // would allocate several blocks just to hold a single pending pull.
  struct Queue { int first = -1, last = -1; };
  std::unordered_map<StageKey, Queue, StageKeyHash> pending;
  std::vector<int> next;
  // Reclamation depends only on the event order. Record the oldest live
  // allocation at each insertion once, independently of the ring capacity.
  struct Allocation { uint64_t bytes; size_t front; };
  std::vector<Allocation> allocs;
  std::vector<uint8_t> alloc_released;
  // The allocations each slot's pull read since that slot was last reclaimed (a reclaim marks exactly these).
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
      auto& q = pending[{p.object, p.slice, p.offset, p.bytes}];
      next.push_back(-1);
      if (q.last >= 0) next[size_t(q.last)] = id;
      else q.first = id;
      q.last = id;
      live_now += len;
      peak_live = std::max(peak_live, live_now);
    }
  };
  auto emit_pull = [&](const std::vector<Piece>& pieces, int slot) {
    if (pending.empty()) return;
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      auto it = pending.find({p.object, p.slice, p.offset, p.bytes});
      if (it != pending.end()) {
        const int aid = it->second.first;
        it->second.first = next[size_t(aid)];
        if (it->second.first < 0) pending.erase(it);
        slot_allocs[size_t(slot)].push_back(aid);
      }
    }
  };
  auto emit_reclaim = [&](int slot) {
    // Every allocation at or past the front whose pull read `slot` (those before the front are released already).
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
    // Reclaim the batch whose H2D pull finishes for step s (issuer = s - pull_ahead), leaving only the
    // stage_ahead unpulled batches plus pull_ahead in-flight pulls in the ring rather than waiting for slot reuse.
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

WalkPlan keep_everything(const ResourceManifest& m, Keep how) {
  WalkPlan p;
  p.keep.assign(m.objects.size(), how);
  return p;
}

WalkPlan floor_plan(const ResourceManifest& m) {
  WalkPlan p;
  p.keep.resize(m.objects.size(), Keep::streamed);
  for (size_t i = 0; i < m.objects.size(); ++i) {
    switch (m.objects[i].kind) {
      case ObjectKind::graph:
        p.keep[i] = Keep::resident;  // CUDA graphs exist only on device
        break;
      case ObjectKind::staging:
        p.keep[i] = Keep::lent;  // mover scratch exists only on device while active
        break;
      default:
        p.keep[i] = Keep::streamed;
        break;
    }
  }
  return p;
}

WalkResult walk(const ResourceManifest& m, const WalkPlan& plan, const WalkOptions& options) {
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
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      if (!seen.insert(k)) return invalid("two objects share the same identity key");
    }
  }

  WalkResult r;
  r.steps.resize(n);
  auto is_weight_kind = [](ObjectKind k) {
    return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
           k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
  };
  // Whole read-only weights need only the first and last step plus gaps.
  // Partial, repeated in-step, sliced and diagnostic uses retain full intervals.
  struct WeightRun {
    int first = -1, last = -1;
    int first_gap = -1, last_gap = -1;
  };
  struct Gap { int from, to, next; };
  std::vector<Gap> gaps;
  std::vector<WeightRun> weights(m.objects.size());
  if (!options.detail) {
    // The bytes of each object a whole read-only use may run (a weight with bytes the plan does not lend), else 0:
    // read once per object here rather than from the object on every use.
    std::vector<uint64_t> whole_weight_bytes(m.objects.size(), 0);
    for (size_t id = 0; id < m.objects.size(); ++id) {
      const ResourceObject& o = m.objects[id];
      if (is_weight_kind(o.kind) && plan.keep[id] != Keep::lent) whole_weight_bytes[id] = o.bytes;
    }
    for (size_t s = 0; s < n; ++s) {
      for (const auto& u : m.steps[s].uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) return invalid("a use names no object");
        const size_t id = size_t(u.object);
        auto& run = weights[id];
        if (run.first == -2) continue;
        const uint64_t whole = whole_weight_bytes[id];
        if (!whole || u.slice != 0 || u.offset != 0 || u.bytes != whole || u.access != Access::read ||
            run.last == int(s)) {
          run.first = -2;
          continue;
        }
        if (run.first < 0) run.first = int(s);
        if (run.last >= 0 && run.last + 1 < int(s) && plan.keep[id] == Keep::streamed) {
          const int idx = int(gaps.size());
          gaps.push_back({run.last, int(s), -1});
          if (run.last_gap < 0) run.first_gap = idx;
          else gaps[size_t(run.last_gap)].next = idx;
          run.last_gap = idx;
        }
        run.last = int(s);
      }
    }
  }

  // The pieces and their uses, in step order (uses of one piece inside one step merge).
  // Fast flat vector for slice==0 (~99.9% of objects) with std::map fallback for slice>0 to avoid RB-tree overhead.
  std::vector<std::vector<PieceUse>> slice0_pieces(m.objects.size());
  std::map<std::pair<int, int>, std::vector<PieceUse>> extra_pieces;
  for (size_t s = 0; s < n; ++s) {
    for (const auto& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) return invalid("a use names no object");
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (weights[size_t(u.object)].first >= 0) {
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

  // live bytes by category, as difference arrays over the steps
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

  // resident objects: whole, always; needs_host tracks objects requiring host backing, and the per-object
  // first/last write-back and pull steps bound each one's live host-backing interval (peak computed below).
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
  // Adds [begin, end) to the union `xs`. Every list given here is sorted with each interval starting past the end of
  // the one before it (built by this function, a one-interval start, or such a list cut to one range), so the union is
  // one splice in place: the list that sorting all intervals and merging each into the last (start <= its end) gives.
  const auto merge_into = [](std::vector<Interval>& xs, uint64_t begin, uint64_t end) {
    if (begin >= end) return;
    if (xs.empty() || begin > xs.back().second) {
      xs.push_back({begin, end});
      return;
    }
    // The first interval ending at or past `begin`: those before it end before `begin` and stay apart.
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

  // Persistent non-weight state objects (kv_exact, kv_draft, recurrent_state) reserve full kv_cap VA but commit
  // physical device/host granules only for the active byte spans touched by manifest steps.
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
    if (!o.persistent || is_weight_kind(o.kind) || o.bytes == 0) continue;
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
      // True single-copy ownership: a Keep::resident object with OwnershipPolicy::single_copy occupies 0 bytes in
      // host RAM during this phase (moved back to host via D2H only on phase-boundary eviction). Legacy double-copy
      // plans without OwnershipPolicy::single_copy still charge moves_off_device_in_other_phase.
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
      // 64-bit: a legal stage depth goes up to INT_MAX while pull_step goes down to 1 - INT_MAX.
      const int64_t stage_ahead_eff = plan.stage_ahead > 0 ? plan.stage_ahead : plan.pull_ahead;
      for (const Interval& p : pull_intervals) {
        const uint64_t plen = p.second - p.first;
        if (pageable) {
          // Stage into the pinned ring stage_ahead steps before the pull is issued (before the pass when
          // there is no earlier step, however deep); the pull then reads the ring slot, never pageable memory.
          // A pull whose bytes an earlier run wrote back may not be staged before that write-back step has
          // ended (staging snapshots pageable host memory), so clamp to the step after it; that step can
          // coincide with the pull step.  The ring is sized from the emitted stage/pull lists, so the later
          // stage is accounted there.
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

  r.gaps.reserve(gaps.size());  // every weight gap, at least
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
    // streamed: runs of steps, split where the piece is not used (or one run where the plan holds it)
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
    // The pull intervals a prospective run (whole use range [first, last]) would emit given the host-valid
    // ranges before it: host-valid bytes inside its read union plus the bytes it reads before its first write
    // (the same candidate the emission loop below builds per final run).  Empty means the run allocates only.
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
    // The write-back intervals of a use range (its whole write span, or its disjoint planes when multi-plane).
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
    // Natural blocks: maximal consecutive-step use ranges (one block when the plan holds the piece).
    std::vector<Run> blocks;
    for (size_t i = 0; i < uses.size(); ++i) {
      if (!blocks.empty() && (hold || uses[i].step == blocks.back().b + 1)) {
        blocks.back().b = uses[i].step;
        blocks.back().last_use = i;
      } else {
        blocks.push_back({uses[i].step, uses[i].step, i, i});
      }
    }
    // A later run's pull is issued pull_ahead steps before its first step, while the previous run's binding is
    // released (and its write-back enqueued) only at that run's last step's end.  Issuing the pull at or before
    // that step would double-bind the piece and could read host bytes not yet written back, so whenever the
    // whole prospective block would emit a pull crossing that boundary the block merges into the previous run:
    // the piece stays on the device across the gap and the normal streamed accounting below prices the hold.
    // Delaying just the pull is not an option (the executor waits positionally at the fixed pull_ahead).  The
    // whole block decides, not its first use: a block that first writes a partial range and then reads an older
    // range still pulls.  A block whose candidate is empty (pure writes, ranges produced in-block) never pulls,
    // so it never merges on its own and keeps its allocate-only behavior.  Host-valid ranges are simulated run by run
    // (prior bytes, pulls, write-backs of the runs decided so far) so the candidate is the real one.
    // A merge can make a run that pulled nothing pull (a block writing only new bytes, then a reader of older ones):
    // the merged run's pull then crosses its own predecessor when their boundary is crossable (its first step -
    // pull_ahead <= the predecessor's last step), so the merge cascades down until the top run pulls nothing or its
    // boundary is not crossable.  A boundary's crossability is fixed while both runs exist (only the top run grows,
    // at its end), so no cascade passes the latest run whose boundary is not crossable (`chain_base`).  Each run from
    // there up keeps only the host-valid bytes it added: the bytes valid before it are those before the run above it
    // minus them, exactly, since nothing below a run changes while it exists.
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
    // The first write of each run, in step order: bytes of the read union before it are the only bytes a first
    // (or write-less) run may legitimately pull, because the rest is produced on the device during the run
    // (growing KV, ShortConv state).  Absent: no write in the run, so the whole read union precedes any write.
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
    // Host-valid byte ranges of this piece, carried across its runs: what earlier runs pulled plus what they
    // wrote back.  A run pulls only (its read union intersected with host-valid-before plus the pre-first-write
    // prefix) and allocates the rest of the union at its first step with no H2D, releasing each interval it
    // mapped so per-granule refcounts balance at granule boundaries between a pull and an allocate interval.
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
                  // Scalar prior_host_valid_bytes spans up to the scale tail; exclude newly written ranges in run 0
                  // so continuation passes pull only prior positions, never overwriting new positions from host.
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
        // The arena reserves one linear span, but only touched bytes are acquired. An allocate
        // piece declares a possible write. Bridging gaps between ring segments would make untouched
        // bytes dirty, including the tail between newly written scales and the previous ring slots.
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
    // the gaps between uses, priced both ways, from the raw use sequence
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
    const WeightRun run = weights[size_t(oid)];
    if (run.first >= 0) {
      if (plan.keep[size_t(oid)] == Keep::streamed) {
        const uint64_t bytes = m.objects[size_t(oid)].bytes;
        const bool hold = !plan.hold_between_uses.empty() && plan.hold_between_uses[size_t(oid)];
        int first = run.first;
        auto finish = [&](int last) {
          add(streamed, first, last, bytes);
          const Interval whole{0, bytes};
          emit_pull({oid, 0}, first, -1, std::span{&whole, 1});
          r.steps[size_t(last)].release.push_back({oid, 0, bytes, 0});
        };
        for (int i = run.first_gap; i >= 0; i = gaps[size_t(i)].next) {
          const auto& gap = gaps[size_t(i)];
          r.gaps.push_back({{oid, 0, bytes, 0}, gap.from, gap.to,
                            bytes * uint64_t(gap.to - gap.from - 1), bytes, 0});
          // A new pull may only issue after the preceding binding is released.
          if (!hold && gap.to - plan.pull_ahead > gap.from) {
            finish(gap.from);
            first = gap.to;
          }
        }
        finish(run.last);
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

  // Live host-backed peak: a persistent object and a weight object's host copy live for the whole pass (their
  // backing exists before step 0 and is never freed inside it); a non-persistent object's pool backing lives from
  // its first write-back (when the host copy materializes) to its last pull (after which the device copy is
  // final), and the walk frees it there via release_host. host_bytes_ever_needed stays the plain sum for callers
  // that need the ever-touched total; the peak is the number pinned-pool sizing and fit checks must use.
  {
    std::vector<std::array<int64_t, 12>> host_diff(n + 1);
    std::vector<int64_t> pageable_diff(n + 1, 0);
    for (auto& a : host_diff) a.fill(0);
    const uint64_t host_gran = options.vmm.has_value() ? options.vmm->granule_bytes : options.held_granule_bytes;
    for (const ResourceObject& o : m.objects) {
      if (!needs_host[size_t(o.id)] || o.bytes == 0 || n == 0) continue;
      // Persistent state objects (e.g. 262K/1M kv_exact or kv_draft during a 32K prefill/decode) only commit
      // the sparse host granules actually touched (matching ObjectTable::ensure_host_backing_range) across ALL
      // placements (streamed, host_read, and resident host mirrors), rather than full max_ctx VA capacity.
      uint64_t obj_host_bytes = o.bytes;
      if (o.persistent && !is_weight_kind(o.kind)) {
        if (plan.keep[size_t(o.id)] == Keep::streamed && !host_touched_intervals[size_t(o.id)].empty()) {
          obj_host_bytes = granule_union_bytes(host_touched_intervals[size_t(o.id)], host_gran, o.bytes);
        } else if (active_state_partial[size_t(o.id)]) {
          obj_host_bytes = granule_union_bytes(active_state_ivs[size_t(o.id)], host_gran, o.bytes);
        }
      }
      r.host_bytes_ever_needed += obj_host_bytes;
      const bool pageable = is_obj_pageable(size_t(o.id));
      int b = 0, e = int(n) - 1;
      if (!o.persistent && !is_weight_kind(o.kind)) {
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
    // The pinned staging ring lives for the whole pass: sized from peak live staged pieces plus ring wrap margin,
    // floored at (pull_ahead + 1) slots of the largest staged piece (the depth capped at the step count), counted in
    // the pinned peak under staging.
    r.stage_ring_bytes = compute_stage_ring_bytes(r, plan.pull_ahead, max_stage_piece_bytes);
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

  // First populate logical per-step live bytes so plan_stream_arena sees exact walk totals and lifetimes.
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

  // Size the single pre-mapped transient arena holding active Keep::streamed lifetimes plus (when enabled) per-step
  // workspace [s, s] lifetimes (DESIGN_paged-inkling.md §12.2). Packing workspace into the same arena prevents
  // holding max_s(streamed_s) + max_s(workspace_s) when their peaks occur on different steps.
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
  // An empty or fully filtered arena is a valid 0-byte plan.  On the inputs checked above, the planner fails only when
  // the walk's own piece lists break their open/release pairing; such a walk has no arena size, so it is refused rather
  // than priced as a 0-byte arena that every device budget would accept.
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

  // Exact per-granule held-VRAM tracking (mirrors PagedRuntime::load_plan Phase 4a byte-for-byte) plus optional VMM
  // call/time pricing: resident objects and the single transient arena map once at step 0 and are never unmapped
  // during the pass; only Keep::lent pieces (and unarena'd workspace, if outside the arena) touch VMM during steps.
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
        // A whole resident allocation lives to the end. No per-page reference counts are needed.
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
        // Resident objects and the single transient arena are mapped once at publish (before step 0) and never
        // unmapped during the pass, so their maps are priced here, at step 0, exactly once.
        for (const auto& o : m.objects) {
          if (plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
            // A resident is acquired once, as one contiguous range. Only lent
            // ranges below can overlap another acquisition of the same object.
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
      // Workspace delta remapping runs only when workspace stays outside the transient arena.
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

      // Only unarena'd Keep::lent pieces map/unmap per step; streamed and arena-packed lent pieces live in the
      // pre-mapped transient arena with zero VMM calls.
      if (!options.include_lent_in_arena) {
        for (const auto& p : w.allocate) {
          if (plan.keep[size_t(p.object)] == Keep::lent) sim_acquire(p, w);
        }
        for (const auto& p : w.release) {
          if (plan.keep[size_t(p.object)] == Keep::lent) sim_release(p, w);
        }
      }

      // finish_pass() unmaps remaining workspace after the final step (only if workspace was outside the arena).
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

namespace {

bool is_active_state_object(const ResourceObject& o) {
  const bool is_w = o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
                    o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights ||
                    o.kind == ObjectKind::drafter_weights;
  return o.persistent && !is_w && o.bytes > 0;
}

// Appends the read and write intervals of one use of a state object of `object_bytes` bytes (clamped).
template <class Push>
void active_state_use_intervals(const interfaces::StepUse& u, uint64_t object_bytes, Push&& push) {
  if (u.bytes > 0 && u.offset < object_bytes) push(u.offset, std::min(object_bytes, u.offset + u.bytes));
  if (writes(uint8_t(u.access))) {
    const uint64_t wb = u.write_bytes ? u.write_bytes : u.bytes;
    const uint64_t wo = (u.write_bytes == 0 && u.write_offset == 0) ? u.offset : u.write_offset;
    if (wb > 0 && wo < object_bytes) push(wo, std::min(object_bytes, wo + wb));
  }
}

// Sorts `raw` and merges it into `merged` (cleared first).
void merge_active_intervals(std::span<std::pair<uint64_t, uint64_t>> raw,
                            std::vector<std::pair<uint64_t, uint64_t>>& merged) {
  merged.clear();
  std::sort(raw.begin(), raw.end());
  for (const auto& iv : raw) {
    if (iv.second <= iv.first) continue;
    if (!merged.empty() && iv.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, iv.second);
    } else {
      merged.push_back(iv);
    }
  }
}

uint64_t committed_of_intervals(uint64_t object_bytes, const std::vector<std::pair<uint64_t, uint64_t>>& ivs,
                                uint64_t granule_bytes) {
  if (ivs.empty()) return object_bytes;
  if (granule_bytes == 0 || object_bytes < granule_bytes) {
    uint64_t sum = 0;
    for (const auto& iv : ivs) sum += iv.second - iv.first;
    return std::min(object_bytes, sum);
  }
  uint64_t sum = 0;
  bool open = false;
  uint64_t lo = 0;
  uint64_t hi = 0;
  for (const auto& iv : ivs) {
    const uint64_t glo = (iv.first / granule_bytes) * granule_bytes;
    const uint64_t ghi = ((iv.second + granule_bytes - 1) / granule_bytes) * granule_bytes;
    if (open && glo <= hi) {
      hi = std::max(hi, ghi);
    } else {
      if (open) sum += hi - lo;
      lo = glo;
      hi = ghi;
      open = true;
    }
  }
  if (open) sum += hi - lo;
  return std::min(object_bytes, sum);
}

}  // namespace

std::vector<std::pair<uint64_t, uint64_t>> active_state_intervals(const ResourceManifest& manifest, int obj_id) {
  if (obj_id < 0 || size_t(obj_id) >= manifest.objects.size()) return {};
  const ResourceObject& o = manifest.objects[size_t(obj_id)];
  if (!is_active_state_object(o)) return {};
  std::vector<std::pair<uint64_t, uint64_t>> raw;
  for (const auto& st : manifest.steps) {
    for (const auto& u : st.uses) {
      if (u.object != obj_id) continue;
      active_state_use_intervals(u, o.bytes, [&](uint64_t lo, uint64_t hi) { raw.push_back({lo, hi}); });
    }
  }
  if (raw.empty()) return {};
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  merge_active_intervals(raw, merged);
  return merged;
}

uint64_t active_state_committed_bytes(const ResourceManifest& manifest, int obj_id, uint64_t granule_bytes) {
  if (obj_id < 0 || size_t(obj_id) >= manifest.objects.size()) return 0;
  return committed_of_intervals(manifest.objects[size_t(obj_id)].bytes, active_state_intervals(manifest, obj_id),
                                granule_bytes);
}

std::vector<uint64_t> active_state_committed_bytes_all(const ResourceManifest& manifest, uint64_t granule_bytes) {
  const size_t n_obj = manifest.objects.size();
  std::vector<uint64_t> out(n_obj);
  std::vector<uint8_t> tracked(n_obj);
  for (size_t i = 0; i < n_obj; ++i) {
    out[i] = manifest.objects[i].bytes;
    tracked[i] = is_active_state_object(manifest.objects[i]) ? 1 : 0;
  }
  // Each tracked object's intervals in step and use order (counted, then filled), as active_state_intervals collects.
  std::vector<uint32_t> begin(n_obj + 1, 0);
  auto for_each_interval = [&](auto&& push) {
    for (const auto& st : manifest.steps) {
      for (const auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= n_obj || !tracked[size_t(u.object)]) continue;
        const size_t id = size_t(u.object);
        active_state_use_intervals(u, manifest.objects[id].bytes,
                                   [&](uint64_t lo, uint64_t hi) { push(id, lo, hi); });
      }
    }
  };
  for_each_interval([&](size_t id, uint64_t, uint64_t) { ++begin[id + 1]; });
  for (size_t i = 0; i < n_obj; ++i) begin[i + 1] += begin[i];
  std::vector<std::pair<uint64_t, uint64_t>> raw(begin[n_obj]);
  std::vector<uint32_t> fill(begin.begin(), begin.end() - 1);
  for_each_interval([&](size_t id, uint64_t lo, uint64_t hi) { raw[fill[id]++] = {lo, hi}; });
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  for (size_t i = 0; i < n_obj; ++i) {
    if (begin[i] == begin[i + 1]) continue;
    merge_active_intervals(std::span(raw.data() + begin[i], raw.data() + begin[i + 1]), merged);
    out[i] = committed_of_intervals(manifest.objects[i].bytes, merged, granule_bytes);
  }
  return out;
}

FlatResourcePlan flatten_resource_plan(const ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes,
                                       const std::unordered_map<uint64_t, uint64_t>* max_object_bytes,
                                       const WalkPlan* walk_plan, const StreamArenaPlan* arena_plan,
                                       const PoolLayout* active_layout, const PoolLayout* decode_layout,
                                       bool emit_promotions) {
  const WalkPlan default_wp = walk_plan ? WalkPlan{} : floor_plan(manifest);
  const WalkPlan& wp = walk_plan ? *walk_plan : default_wp;
  StreamArenaPlan computed_arena;
  const StreamArenaPlan* arena = arena_plan;
  if (!arena) {
    StreamArenaOptions default_aopt;
    default_aopt.include_workspace = (req.phase != interfaces::ManifestPhase::decode);
    computed_arena = plan_stream_arena(manifest, wp, walk_result, default_aopt);
    arena = &computed_arena;
  }

  auto keep_to_abi = [](Keep k) -> int32_t {
    switch (k) {
      case Keep::resident: return FLYX_RES_KEEP_RESIDENT;
      case Keep::streamed: return FLYX_RES_KEEP_STREAMED;
      case Keep::lent: return FLYX_RES_KEEP_LENT;
      case Keep::host_read: return FLYX_RES_KEEP_HOST_READ;
    }
    return FLYX_RES_KEEP_STREAMED;
  };

  FlatResourcePlan out;
  out.names.reserve(manifest.objects.size());
  out.objects.reserve(manifest.objects.size());
  for (const auto& o : manifest.objects) out.names.push_back(o.name);
  for (size_t i = 0; i < manifest.objects.size(); ++i) {
    const auto& o = manifest.objects[i];
    const uint64_t key = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
    uint64_t max_b = o.bytes;
    if (max_object_bytes) {
      const auto it = max_object_bytes->find(key);
      if (it != max_object_bytes->end() && it->second > max_b) max_b = it->second;
    }
    const Keep k = (o.id >= 0 && size_t(o.id) < wp.keep.size()) ? wp.keep[size_t(o.id)] : Keep::streamed;
    flyx_res_object fo{};
    fo.id = o.id;
    fo.kind = int32_t(o.kind);
    fo.owner_kind = int32_t(o.owner.kind);
    fo.owner_index = o.owner.index;
    fo.part = o.part;
    fo.slices = o.slices;
    fo.persistent = o.persistent ? 1 : 0;
    fo.resident = (walk_plan && k == Keep::resident) ? 1 : 0;
    const bool single_copy =
        walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->ownership.size() &&
        walk_plan->ownership[size_t(o.id)] == OwnershipPolicy::single_copy;
    fo.release_source_on_move = single_copy ? 1u : 0u;
    if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->host_tier.size()) {
      fo.host_tier = int32_t(walk_plan->host_tier[size_t(o.id)]);
    } else if (k == Keep::resident && single_copy) {
      fo.host_tier = FLYX_RES_HOST_NONE;
    } else if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->host_pageable.size()) {
      fo.host_tier = walk_plan->host_pageable[size_t(o.id)] != 0 ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED;
    } else {
      fo.host_tier = FLYX_RES_HOST_UNSPECIFIED;
    }
    fo.keep = keep_to_abi(k);
    if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->compute_target.size()) {
      fo.compute_target = int32_t(walk_plan->compute_target[size_t(o.id)]);
    } else {
      fo.compute_target = (k == Keep::host_read) ? FLYX_RES_COMPUTE_GPU_HOST_READ : FLYX_RES_COMPUTE_GPU;
    }
    fo.key = key;
    fo.bytes = o.bytes;
    fo.max_bytes = max_b;
    fo.name = out.names[i].c_str();
    fo.expert_first = o.expert_first;
    fo.expert_count = o.expert_count;
    out.objects.push_back(fo);
  }

  // Index StreamArenaPlan lifetimes for O(log N) lookup of allocate, release, and write-back arena offsets.
  // Index lifetimes once in acquire order. Whole weights usually have one lifetime.
  // Repeated pieces consume independent allocation/release FIFOs, including equal slices.
  struct Link {
    int next;
    bool allocated, released;
  };
  std::vector<int> head(manifest.objects.size(), -1);
  std::vector<Link> links;
  if (arena && arena->valid) {
    links.resize(arena->lifetimes.size());
    for (size_t i = links.size(); i-- > 0;) {
      const auto& lt = arena->lifetimes[i];
      if (size_t(lt.object) >= head.size()) continue;
      auto& first = head[size_t(lt.object)];
      links[i] = {first, lt.from_pull, false};
      first = int(i);
    }
  }
  auto pop_offset = [&](bool release, int step, const Piece& p) -> uint64_t {
    if (size_t(p.object) >= head.size()) return FLYX_RES_NO_ARENA_OFFSET;
    for (int i = head[size_t(p.object)]; i >= 0; i = links[size_t(i)].next) {
      auto& link = links[size_t(i)];
      bool& used = release ? link.released : link.allocated;
      const auto& lt = arena->lifetimes[size_t(i)];
      if (used || step != (release ? lt.release_step : lt.acquire_step) || p.slice != lt.slice ||
          p.offset != lt.piece_offset || p.bytes != lt.bytes) continue;
      used = true;
      return lt.arena_offset;
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  };

  auto find_wb_offset = [&](int step, const Piece& p) -> uint64_t {
    if (!arena || !arena->valid || p.object < 0 || size_t(p.object) >= head.size() || p.bytes == 0)
      return FLYX_RES_NO_ARENA_OFFSET;
    for (int lid = head[size_t(p.object)]; lid >= 0; lid = links[size_t(lid)].next) {
      const StreamLifetime& lt = arena->lifetimes[size_t(lid)];
      if (lt.slice == p.slice && lt.first_live_step <= step && step <= lt.release_step &&
          p.offset >= lt.piece_offset && p.offset < lt.piece_offset + lt.bytes) {
        return lt.arena_offset + (p.offset - lt.piece_offset);
      }
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  };

  auto make_plain_piece = [](const Piece& p, uint64_t arena_off = FLYX_RES_NO_ARENA_OFFSET, int32_t cg = -1) {
    flyx_res_piece fp{};
    fp.object = p.object;
    fp.slice = p.slice;
    fp.bytes = p.bytes;
    fp.offset = p.offset;
    fp.arena_offset = arena_off;
    fp.copy_group = cg;
    return fp;
  };

  // Emit pull lists in CoalescedCopy order (so consecutive members share a copy_group and sit back-to-back in the
  // arena), appending any pull piece excluded by object_kind_mask with FLYX_RES_NO_ARENA_OFFSET.
  int32_t next_copy_group = 0;
  auto emit_pull_list = [&](const std::vector<Piece>& raw_pulls, const std::vector<CoalescedCopy>* copies,
                            std::vector<flyx_res_piece>* dst) {
    using PullMultisetKey = std::tuple<int, int, uint64_t, uint64_t>;
    std::map<PullMultisetKey, uint32_t> covered;
    if (arena && arena->valid && copies) {
      for (const CoalescedCopy& c : *copies) {
        const int32_t cg = next_copy_group++;
        for (int lid : c.lifetime_ids) {
          const StreamLifetime& lt = arena->lifetimes[size_t(lid)];
          flyx_res_piece fp{};
          fp.object = lt.object;
          fp.slice = lt.slice;
          fp.bytes = lt.bytes;
          fp.offset = lt.piece_offset;
          fp.arena_offset = lt.arena_offset;
          fp.copy_group = cg;
          dst->push_back(fp);
          covered[{lt.object, lt.slice, lt.piece_offset, lt.bytes}] += 1;
        }
      }
    }
    for (const Piece& p : raw_pulls) {
      auto it = covered.find({p.object, p.slice, p.offset, p.bytes});
      if (it != covered.end() && it->second > 0) {
        it->second -= 1;
        continue;
      }
      dst->push_back(make_plain_piece(p));
    }
  };

  emit_pull_list(walk_result.pull_before_first,
                 (arena && arena->valid) ? &arena->pull_before_first_copies : nullptr, &out.pull_before_first);

  uint64_t max_ws = max_workspace_bytes;
  out.steps.reserve(manifest.steps.size());
  for (size_t i = 0; i < manifest.steps.size(); ++i) {
    const auto& st = manifest.steps[i];
    flyx_res_step fs{};
    fs.kind = int32_t(st.kind);
    fs.visit = st.visit;
    fs.physical_layer = st.physical_layer;
    fs.chunk = st.chunk;
    fs.slice = st.slice;
    fs.rows = st.rows;
    fs.workspace_bytes = st.workspace_bytes();
    fs.workspace_carry_bytes = st.workspace_carry_bytes;
    fs.workspace_arena_offset = (arena && arena->valid && i < arena->step_workspace_offsets.size())
                                    ? arena->step_workspace_offsets[i]
                                    : FLYX_RES_NO_ARENA_OFFSET;
    if (fs.workspace_bytes > max_ws) max_ws = fs.workspace_bytes;
    if (i < walk_result.steps.size()) {
      const auto& ws = walk_result.steps[i];
      fs.pull_offset = uint32_t(out.pieces.size());
      const std::vector<CoalescedCopy>* step_copies =
          (arena && arena->valid && i < arena->step_pull_copies.size()) ? &arena->step_pull_copies[i] : nullptr;
      emit_pull_list(ws.pull_for_next, step_copies, &out.pieces);
      fs.pull_count = uint32_t(out.pieces.size()) - fs.pull_offset;

      fs.alloc_offset = uint32_t(out.pieces.size());
      fs.alloc_count = uint32_t(ws.allocate.size());
      for (const Piece& p : ws.allocate) {
        out.pieces.push_back(make_plain_piece(p, pop_offset(false, int(i), p)));
      }

      fs.write_back_offset = uint32_t(out.pieces.size());
      fs.write_back_count = uint32_t(ws.write_back.size());
      for (const Piece& p : ws.write_back) {
        out.pieces.push_back(make_plain_piece(p, find_wb_offset(int(i), p)));
      }

      fs.release_offset = uint32_t(out.pieces.size());
      fs.release_count = uint32_t(ws.release.size());
      for (const Piece& p : ws.release) {
        out.pieces.push_back(make_plain_piece(p, pop_offset(true, int(i), p)));
      }

      fs.host_release_offset = uint32_t(out.pieces.size());
      fs.host_release_count = uint32_t(ws.release_host.size());
      for (const Piece& p : ws.release_host) out.pieces.push_back(make_plain_piece(p));

      fs.stage_offset = uint32_t(out.pieces.size());
      fs.stage_count = uint32_t(ws.stage.size());
      for (const Piece& p : ws.stage) out.pieces.push_back(make_plain_piece(p));
    }
    out.steps.push_back(fs);
  }
  out.is_decode = (req.phase == interfaces::ManifestPhase::decode);
  out.header.struct_size = uint32_t(sizeof(flyx_res_pass_plan));
  out.header.session_id = req.session_id;
  out.header.rows = req.rows;
  out.header.pass_rows = req.pass_rows;
  out.header.sub_rows = req.sub_rows;
  out.header.order = req.order == interfaces::ManifestOrder::layer_by_layer ? 1 : 0;
  out.header.pull_ahead = walk_plan ? walk_plan->pull_ahead : 0;
  out.header.stage_ahead = walk_plan ? walk_plan->stage_ahead : 0;
  out.header.max_workspace_bytes = max_ws;
  out.header.held_peak_bytes = walk_result.held_peak_bytes;
  out.header.pinned_peak_bytes = walk_result.host_peak_bytes;
  out.header.pageable_peak_bytes = walk_result.host_pageable_peak_bytes;
  out.header.stage_ring_bytes = walk_result.stage_ring_bytes;
  out.header.stream_arena_bytes = (arena && arena->valid) ? arena->arena_bytes : 0;
  out.header.stream_arena_align = (arena && arena->valid) ? arena->alignment_bytes : kStreamArenaAlignBytes;
  out.header.carried_prefill_bytes =
      (arena && arena->valid) ? arena->carried_prefill_bytes : walk_result.carried_prefill_bytes;
  out.header.device_budget_bytes = 0;
  out.header.out_vmm_cost = nullptr;
  out.header.out_active_classes_mask = nullptr;
  out.header.out_object_host_tier = nullptr;
  for (const auto& p : walk_result.stage_before_first) {
    out.stage_before_first.push_back(make_plain_piece(p));
  }
  for (const auto& p : walk_result.resident_spans) {
    out.resident_spans.push_back(make_plain_piece(p));
  }
  out.cold_splits = wp.cold_splits;

  // Emit core-owned resident slot assignments (fixed-VA markers + 256B-aligned pool slots).
  PoolLayout derived_layout;
  const PoolLayout* lay = (active_layout && active_layout->valid) ? active_layout : nullptr;
  if (!lay) {
    PoolLayoutRequest lreq;
    lreq.fixed_va.assign(manifest.objects.size(), 0);
    for (size_t i = 0; i < out.objects.size(); ++i) {
      const flyx_res_object& fo = out.objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      lreq.objects.push_back(int(i));
      if (!is_weight_kind(static_cast<ObjectKind>(fo.kind))) lreq.fixed_va[i] = 1;
    }
    if (!lreq.objects.empty()) {
      derived_layout = (req.phase == interfaces::ManifestPhase::prefill)
                           ? build_prefill_resident_slots(manifest, lreq, out.header.stream_arena_bytes, decode_layout)
                           : build_pool_layout(manifest, lreq);
      if (derived_layout.valid) lay = &derived_layout;
    }
  }
  if (lay) {
    out.resident_slots.reserve(lay->fixed_objects.size() + lay->slots.size());
    for (int oid : lay->fixed_objects) {
      if (oid < 0 || size_t(oid) >= out.objects.size() || out.objects[size_t(oid)].bytes == 0) continue;
      flyx_res_slot rs{};
      rs.object = oid;
      rs.flags = 0u;
      rs.pool_offset = FLYX_RES_FIXED_VA;
      rs.bytes = out.objects[size_t(oid)].bytes;
      out.resident_slots.push_back(rs);
    }
    for (const PoolSlotLayout& s : lay->slots) {
      if (s.object_id < 0 || size_t(s.object_id) >= out.objects.size() || s.bytes == 0) continue;
      flyx_res_slot rs{};
      rs.object = s.object_id;
      const bool dual = s.dual_copy ||
                        (walk_plan && size_t(s.object_id) < walk_plan->ownership.size() &&
                         walk_plan->ownership[size_t(s.object_id)] == OwnershipPolicy::keep_host_for_streaming);
      rs.flags = dual ? FLYX_RES_SLOT_DUAL_COPY : 0u;
      rs.pool_offset = s.offset;
      rs.bytes = s.bytes;
      out.resident_slots.push_back(rs);
    }
  }

  // Emit prefill clobber schedule and final-pass in-place promotion flags against `decode_layout`.
  if (req.phase == interfaces::ManifestPhase::prefill && decode_layout && decode_layout->valid &&
      !decode_layout->slots.empty()) {
    std::vector<StepArenaWrite> writes;
    if (out.header.carried_prefill_bytes > 0) {
      writes.push_back({0, 0, out.header.carried_prefill_bytes, -1});
    }
    // Every resident slot above names an object of out.objects.
    const std::vector<const PoolSlotLayout*> decode_slot = slots_by_object(*decode_layout, out.objects.size());
    for (const flyx_res_slot& rs : out.resident_slots) {
      if (rs.pool_offset == FLYX_RES_FIXED_VA || rs.bytes == 0) continue;
      const PoolSlotLayout* ds = decode_slot[size_t(rs.object)];
      if (ds && ds->offset == rs.pool_offset && ds->bytes == rs.bytes) continue;  // in-place survivor
      writes.push_back({0, rs.pool_offset, rs.pool_offset + rs.bytes, rs.object});
    }
    for (const flyx_res_piece& fp : out.pull_before_first) {
      if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
        writes.push_back({0, fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
      }
    }
    for (size_t si = 0; si < out.steps.size(); ++si) {
      const flyx_res_step& st = out.steps[si];
      if (st.workspace_bytes > 0 && st.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
        writes.push_back({int(si), st.workspace_arena_offset, st.workspace_arena_offset + st.workspace_bytes, -1});
      }
      for (uint32_t k = 0; k < st.alloc_count; ++k) {
        const flyx_res_piece& fp = out.pieces[st.alloc_offset + k];
        if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
          writes.push_back({int(si), fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
        }
      }
      for (uint32_t k = 0; k < st.pull_count; ++k) {
        const flyx_res_piece& fp = out.pieces[st.pull_offset + k];
        if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
          writes.push_back({int(si), fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
        }
      }
    }
    const std::vector<ClobberEntry> clobs = clobber_list(*decode_layout, writes);
    out.clobbers.reserve(clobs.size());
    for (const ClobberEntry& ce : clobs) {
      flyx_res_clobber fc{};
      fc.object = ce.object_id;
      fc.first_write_step = ce.first_write_step;
      fc.action = (ce.action == ClobberAction::drop) ? uint8_t(FLYX_RES_CLOBBER_DROP)
                                                     : uint8_t(FLYX_RES_CLOBBER_EVICT);
      out.clobbers.push_back(fc);
    }
    if (emit_promotions) {
      std::vector<StreamedPull> pulls;
      std::vector<flyx_res_piece*> pull_ptrs;
      auto collect_pull = [&](int step, flyx_res_piece& fp) {
        if (fp.bytes == 0 || fp.arena_offset == FLYX_RES_NO_ARENA_OFFSET) return;
        pulls.push_back({fp.object, step, fp.arena_offset, fp.offset, fp.bytes, false});
        pull_ptrs.push_back(&fp);
      };
      for (flyx_res_piece& fp : out.pull_before_first) collect_pull(0, fp);
      for (size_t si = 0; si < out.steps.size(); ++si) {
        const flyx_res_step& st = out.steps[si];
        for (uint32_t k = 0; k < st.pull_count; ++k) collect_pull(int(si), out.pieces[st.pull_offset + k]);
      }
      compute_in_place_promotions(*decode_layout, writes, pulls);
      for (size_t i = 0; i < pulls.size(); ++i) {
        if (pulls[i].promote_in_place) pull_ptrs[i]->flags |= FLYX_RES_PIECE_PROMOTE;
      }
    }
  }

  out.rebind_pointers();
  return out;
}

bool lives_in_decode_seq_allocation(interfaces::ObjectKind kind, interfaces::OwnerKind owner) {
  using interfaces::ObjectKind;
  if (kind == ObjectKind::row_result || kind == ObjectKind::feature_tap) return true;
  return (kind == ObjectKind::kv_exact || kind == ObjectKind::recurrent_state) &&
         owner != interfaces::OwnerKind::visit;
}

int8_t resolved_host_tier(const WalkPlan& plan, int object_id) {
  const size_t id = size_t(object_id);
  if (id < plan.host_tier.size() && plan.host_tier[id] != int8_t(FLYX_RES_HOST_UNSPECIFIED)) return plan.host_tier[id];
  const bool resident = id < plan.keep.size() && plan.keep[id] == Keep::resident;
  const bool single_copy = id < plan.ownership.size() && plan.ownership[id] == OwnershipPolicy::single_copy;
  if (resident && single_copy) return int8_t(FLYX_RES_HOST_NONE);
  const bool pageable = id < plan.host_pageable.size() && plan.host_pageable[id] != 0;
  return int8_t(pageable ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED);
}

TransitionHostDeltas transition_host_deltas(const interfaces::ResourceManifest& manifest, const WalkPlan& outgoing,
                                            const WalkPlan& incoming) {
  const size_t n = manifest.objects.size();
  auto check_plan = [&](const WalkPlan& p, const char* which) {
    auto bad = [&](size_t sz) { return sz != 0 && sz != n; };
    if (p.keep.size() != n || bad(p.ownership.size()) || bad(p.host_tier.size()) || bad(p.host_pageable.size()) ||
        bad(p.host_file_backed.size()))
      throw std::invalid_argument(std::string("transition_host_deltas: the ") + which +
                                  " plan's per-object vectors do not match the manifest's objects");
  };
  check_plan(outgoing, "outgoing");
  check_plan(incoming, "incoming");
  auto is_weight = [](interfaces::ObjectKind k) {
    using interfaces::ObjectKind;
    return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
           k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
  };
  TransitionHostDeltas d;
  for (const ResourceObject& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (o.bytes == 0 || !is_weight(o.kind)) continue;
    if (id < outgoing.host_file_backed.size() && outgoing.host_file_backed[id] != 0) continue;
    const int8_t tier_out = resolved_host_tier(outgoing, o.id);
    const int8_t tier_in = resolved_host_tier(incoming, o.id);
    const bool res_out = outgoing.keep[id] == Keep::resident;
    const bool res_in = incoming.keep[id] == Keep::resident;
    const bool single_copy_in = id < incoming.ownership.size() && incoming.ownership[id] == OwnershipPolicy::single_copy;
    if (res_in) {
      if (!single_copy_in) continue;
      if (tier_out == int8_t(FLYX_RES_HOST_PINNED)) d.releasing_weight_pinned += o.bytes;
      else if (tier_out == int8_t(FLYX_RES_HOST_PAGEABLE)) d.releasing_weight_pageable += o.bytes;
      continue;
    }
    if (res_out && tier_out == int8_t(FLYX_RES_HOST_NONE)) {
      // A host copy is made again; an incoming plan that names no host tier keeps the outgoing pageable flag.
      const bool dst_pageable =
          tier_in == int8_t(FLYX_RES_HOST_PAGEABLE) ||
          (tier_in == int8_t(FLYX_RES_HOST_NONE) && id < outgoing.host_pageable.size() && outgoing.host_pageable[id]);
      (dst_pageable ? d.retiring_weight_pageable : d.retiring_weight_pinned) += o.bytes;
      continue;
    }
    if (tier_out == int8_t(FLYX_RES_HOST_PINNED) && tier_in == int8_t(FLYX_RES_HOST_PAGEABLE))
      d.demoting_weight_pinned += o.bytes;
  }
  return d;
}

uint64_t simulate_flat_plan_held_peak(const flyx_res_pass_plan& plan, bool is_decode, uint32_t active_classes_mask,
                                      uint64_t granule_bytes, uint64_t existing_arena_mapped_bytes,
                                      int* peak_step_out) {
  if (peak_step_out) *peak_step_out = 0;
  if (active_classes_mask == 0) return 0;
  const uint64_t gran = granule_bytes > 0 ? granule_bytes : kLegacyVmmGranuleBytes;
  auto round_up_g = [&](uint64_t b) { return ceil_granules(b, gran) * gran; };
  auto obj_active = [&](int32_t obj_idx) -> bool {
    if (obj_idx < 0 || uint32_t(obj_idx) >= plan.n_objects) return false;
    const int32_t k = plan.objects[obj_idx].kind;
    return k >= 0 && k < 32 && (active_classes_mask & (1u << uint32_t(k))) != 0u;
  };
  const bool ws_active = (active_classes_mask & kWorkspaceClassBit) != 0u;

  uint64_t active_arena_end = !is_decode ? plan.carried_prefill_bytes : 0;
  auto scan_piece = [&](const flyx_res_piece& p) {
    if (p.bytes > 0 && obj_active(p.object) && p.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
      active_arena_end = std::max(active_arena_end, p.arena_offset + p.bytes);
    }
  };
  for (uint32_t i = 0; i < plan.n_pull_before_first; ++i) scan_piece(plan.pull_before_first[i]);
  for (uint32_t i = 0; i < plan.n_steps; ++i) {
    const auto& st = plan.steps[i];
    if (ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
      active_arena_end = std::max(active_arena_end, st.workspace_arena_offset + st.workspace_bytes);
    }
    for (uint32_t k = 0; k < st.pull_count; ++k) scan_piece(plan.pieces[st.pull_offset + k]);
    for (uint32_t k = 0; k < st.alloc_count; ++k) scan_piece(plan.pieces[st.alloc_offset + k]);
    for (uint32_t k = 0; k < st.release_count; ++k) scan_piece(plan.pieces[st.release_offset + k]);
  }
  const uint64_t needed_arena_bytes = active_arena_end > 0 ? plan.stream_arena_bytes : 0;
  const bool release_arena_for_decode = (is_decode && needed_arena_bytes == 0);
  const uint64_t arena_mapped_target =
      release_arena_for_decode
          ? 0
          : (needed_arena_bytes > 0 ? std::max(existing_arena_mapped_bytes, round_up_g(needed_arena_bytes))
                                    : existing_arena_mapped_bytes);

  uint64_t cur_dev_bytes = 0;
  uint64_t peak_dev_bytes = 0;
  int peak_step = 0;
  std::unordered_map<int32_t, std::vector<uint32_t>> sim_refs;
  // PagedRuntime skips these for every piece of a decode plan, resident pins included.
  auto skip_decode_seq_object = [&](int32_t obj_idx) {
    if (!is_decode || obj_idx < 0 || uint32_t(obj_idx) >= plan.n_objects) return false;
    const flyx_res_object& fo = plan.objects[obj_idx];
    return lives_in_decode_seq_allocation(interfaces::ObjectKind(fo.kind), interfaces::OwnerKind(fo.owner_kind));
  };
  auto sim_add = [&](int32_t obj_idx, uint64_t offset, uint64_t bytes, uint64_t arena_off) {
    if (bytes == 0 || !obj_active(obj_idx) || arena_off != FLYX_RES_NO_ARENA_OFFSET) return;
    if (skip_decode_seq_object(obj_idx)) return;
    auto& refs = sim_refs[obj_idx];
    const uint64_t g0 = offset / gran;
    const uint64_t g1 = (offset + bytes + gran - 1) / gran;
    if (refs.size() < g1) refs.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (refs[size_t(g)]++ == 0) cur_dev_bytes += gran;
    }
  };
  auto sim_sub = [&](int32_t obj_idx, uint64_t offset, uint64_t bytes, uint64_t arena_off) {
    if (bytes == 0 || !obj_active(obj_idx) || arena_off != FLYX_RES_NO_ARENA_OFFSET) return;
    if (skip_decode_seq_object(obj_idx)) return;
    auto& refs = sim_refs[obj_idx];
    const uint64_t g0 = offset / gran;
    const uint64_t g1 = (offset + bytes + gran - 1) / gran;
    for (uint64_t g = g0; g < g1 && g < refs.size(); ++g) {
      if (refs[size_t(g)] > 0 && --refs[size_t(g)] == 0) cur_dev_bytes -= gran;
    }
  };
  auto consider_peak = [&](int step, uint64_t ws_bytes) {
    const uint64_t total = cur_dev_bytes + arena_mapped_target + ws_bytes;
    if (total > peak_dev_bytes) {
      peak_dev_bytes = total;
      peak_step = step;
    }
  };

  std::unordered_map<int32_t, std::vector<flyx_res_piece>> res_spans_by_obj;
  if (plan.resident_spans && plan.n_resident_spans > 0) {
    for (uint32_t i = 0; i < plan.n_resident_spans; ++i) {
      const auto& sp = plan.resident_spans[i];
      if (sp.bytes > 0) res_spans_by_obj[sp.object].push_back(sp);
    }
  }
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const auto& fo = plan.objects[i];
    if (fo.resident != 0 && fo.bytes > 0) {
      const auto it = res_spans_by_obj.find(int32_t(i));
      if (it != res_spans_by_obj.end()) {
        for (const auto& sp : it->second) sim_add(int32_t(i), sp.offset, sp.bytes, FLYX_RES_NO_ARENA_OFFSET);
      } else {
        sim_add(int32_t(i), 0, fo.bytes, FLYX_RES_NO_ARENA_OFFSET);
      }
    }
  }
  for (uint32_t i = 0; i < plan.n_pull_before_first; ++i) {
    const auto& p = plan.pull_before_first[i];
    sim_add(p.object, p.offset, p.bytes, p.arena_offset);
  }
  consider_peak(0, 0);
  for (uint32_t si = 0; si < plan.n_steps; ++si) {
    const auto& st = plan.steps[si];
    const uint64_t cur_ws_bytes =
        (ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET)
            ? round_up_g(st.workspace_bytes)
            : 0;
    for (uint32_t k = 0; k < st.alloc_count; ++k) {
      const auto& p = plan.pieces[st.alloc_offset + k];
      sim_add(p.object, p.offset, p.bytes, p.arena_offset);
    }
    for (uint32_t k = 0; k < st.pull_count; ++k) {
      const auto& p = plan.pieces[st.pull_offset + k];
      sim_add(p.object, p.offset, p.bytes, p.arena_offset);
    }
    consider_peak(int(si), cur_ws_bytes);
    for (uint32_t k = 0; k < st.release_count; ++k) {
      const auto& p = plan.pieces[st.release_offset + k];
      sim_sub(p.object, p.offset, p.bytes, p.arena_offset);
    }
  }
  if (peak_step_out) *peak_step_out = peak_step;
  return peak_dev_bytes;
}

}  // namespace flyx::plan
