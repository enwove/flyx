// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/footprint.h"

#include <set>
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
Ranges subtract(const Ranges& a, const Ranges& b) {
  Ranges out;
  for (auto [x, y] : a) {
    for (auto [lo, hi] : b) {
      if (lo >= y) break;
      if (lo > x) out.emplace_back(x, lo);
      x = std::max(x, hi);
    }
    if (x < y) out.emplace_back(x, y);
  }
  return out;
}
uint64_t bytes(const Ranges& r) {
  uint64_t n = 0;
  for (auto [x, y] : r) n += y - x;
  return n;
}
Range written(const StepUse& u) {
  return u.write_bytes ? Range(u.write_offset, u.write_offset + u.write_bytes) : Range(u.offset, u.offset + u.bytes);
}
void include(Ranges& spans, const StepUse& use, uint64_t g) {
  auto mark = [&](uint64_t a, uint64_t b) {
    if (b > a) add(spans, a / g * g, ceil_granules(b, g) * g);
  };
  mark(use.offset, use.offset + use.bytes);
  if (use.write_bytes) mark(use.write_offset, use.write_offset + use.write_bytes);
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
struct Run {
  int start, end;
  Ranges active, dirty, read;
};
using Visit = std::pair<int, const StepUse*>;
std::vector<Run> runs(const std::vector<Visit>& visits, int reach) {
  std::vector<Run> out;
  for (auto [step, u] : visits) {
    if (out.empty() || step - out.back().end > reach ||
        (step - out.back().end > 1 && u->access == Access::write && !out.back().active.empty() &&
         u->offset >= out.back().active.back().second))
      out.push_back({step, step, {}, {}, {}});
    auto& run = out.back();
    run.end = step;
    include(run.active, *u, 1);
    if (u->access != Access::write) {
      auto& skip = run.dirty;
      for (auto [x, y] : subtract({{u->offset, u->offset + u->bytes}}, skip)) add(run.read, x, y);
    }
    if (u->access != Access::read) {
      auto [x, y] = written(*u);
      add(run.dirty, x, y);
    }
  }
  for (size_t j = out.size(); j > 1; --j) {
    auto& prev = out[j - 2];
    auto& next = out[j - 1];
    if (next.start - prev.end > reach || bytes(subtract(next.read, prev.dirty)) == bytes(next.read)) continue;
    for (auto [a, b] : subtract(next.read, prev.dirty)) add(prev.read, a, b);
    for (auto [a, b] : next.active) add(prev.active, a, b);
    for (auto [a, b] : next.dirty) add(prev.dirty, a, b);
    prev.end = next.end;
    out.erase(out.begin() + j - 1);
  }
  return out;
}
uint64_t rounded(const Ranges& r, uint64_t g) {
  Ranges pages;
  for (auto [x, y] : r) add(pages, x / g * g, ceil_granules(y, g) * g);
  return bytes(pages);
}
void vmm(StepWalk& s, uint64_t n, bool map, const VmmCostModel& v) {
  auto pages = uint32_t(ceil_granules(n, v.granule_bytes));
  if (map) {
    s.vmm_map_calls += pages;
    s.vmm_access_calls += pages != 0;
    s.vmm_mapped_granules += pages;
    s.vmm_access_granules += pages;
    s.vmm_overhead_ms += pages * (v.map_ms_per_granule + v.access_ms_per_granule);
  } else {
    ++s.vmm_unmap_calls;
    s.vmm_unmapped_granules += pages;
    s.vmm_overhead_ms += pages * v.unmap_ms_per_granule;
  }
}
}  // namespace
WalkResult walk(const ResourceManifest& m, const WalkPlan& p, const WalkOptions& opt, const UseTimeline* index) {
  auto refuse = [](const char* why) {
    WalkResult w;
    w.valid = false;
    w.error = why;
    return w;
  };
  const size_t n = m.objects.size();
  for (auto len : {p.hold_between_uses.size(), p.host_pageable.size(), p.host_file_backed.size(), p.host_tier.size(),
                   p.moves_off_device_in_other_phase.size(), p.ownership.size(), p.compute_target.size()})
    if (len && len != n) return refuse("incomplete object assignment");
  if (opt.vmm && !opt.vmm->valid()) return refuse("invalid VMM cost model");
  if (!m.refusal.empty()) return refuse("manifest refused");
  std::unordered_set<uint64_t> keys;
  for (const auto& o : m.objects)
    if (o.key && !keys.insert(o.key).second && o.kind != ObjectKind::expert_group)
      return refuse("duplicate object key");
  if (p.pull_ahead < 1) return refuse("pull_ahead must be positive");
  if (p.keep.size() != n) return refuse("incomplete placement");
  if (index && index->indexes(m) && !index->valid_references()) return refuse("invalid reference");
  const uint64_t g = std::max<uint64_t>(1, opt.held_granule_bytes);
  auto pages = [g](uint64_t b) { return ceil_granules(b, g) * g; };
  WalkResult w;
  w.steps.resize(m.steps.size());
  w.carried_prefill_bytes = opt.carried_prefill_bytes;
  std::vector<std::map<int, std::vector<Visit>>> refs(n);
  std::vector<uint64_t> outside(m.steps.size()), stage(m.steps.size() + 1);
  std::vector<Ranges> active(n);
  std::vector<uint64_t> transient(m.steps.size());
  uint64_t largest_stage = 0, smallest_stage = UINT64_MAX;
  for (int t = 0; t < int(m.steps.size()); ++t) {
    std::map<std::pair<int, int>, Range> mapped;
    std::map<int, uint64_t> reads;
    for (auto& u : m.steps[t].uses) {
      if (size_t(u.object) >= n || u.slice < 0 || u.slice >= m.objects[u.object].slices)
        return refuse("invalid object or slice");
      const auto size = m.objects[u.object].bytes;
      if (u.offset > size || u.bytes > size - u.offset || u.write_offset > size ||
          u.write_bytes > size - u.write_offset)
        return refuse("invalid byte range");
      if (p.keep[u.object] == Keep::host_read) {
        if (u.read_in_place_bytes)
          reads[u.object] += u.read_in_place_bytes;
        else {
          auto& [lo, hi] = mapped[{u.object, u.slice}];
          lo = hi ? std::min(lo, u.offset) : u.offset;
          hi = std::max(hi, u.offset + u.bytes);
        }
      } else if (p.keep[u.object] != Keep::resident)
        refs[u.object][u.slice].emplace_back(t, &u);
      include(active[u.object], u, 1);
    }
    for (auto& [id, b] : reads) w.steps[t].host_read_bytes += b;
    for (auto& [key, r] : mapped)
      if (!reads.contains(key.first)) w.steps[t].host_read_bytes += r.second - r.first;
    w.host_read_total += w.steps[t].host_read_bytes;
  }
  uint64_t fixed = 0, weights = 0;
  int depth = std::min(int(m.steps.size()), p.pull_ahead);
  for (size_t i = 0; i < n; i++) {
    const auto& o = m.objects[i];
    if (o.id != int(i)) return refuse("invalid object number");
    const Keep keep = p.keep[i];
    const bool state = default_object_scope(o.kind) == ObjectScope::session;
    const bool weight = is_weight_object_kind(o.kind);
    const bool skip = !(opt.stream_arena_kind_mask & (1u << int(o.kind))) ||
                      (opt.exclude_decode_lent_rows && lives_in_decode_seq_allocation(o.kind, o.owner.kind));
    uint64_t used = state ? bytes(active[i]) : o.bytes, committed = state ? rounded(active[i], g) : pages(used);
    const int tier = resolved_host_tier(p, int(i));
    const bool pageable = tier == FLYX_RES_HOST_PAGEABLE;
    const bool temporary = o.kind == ObjectKind::row_result && keep == Keep::streamed;
    if (!temporary && tier != FLYX_RES_HOST_NONE &&
        (keep != Keep::resident || on(p.moves_off_device_in_other_phase, i))) {
      uint64_t host = state && active[i].size() > 1 ? committed : state ? used : o.bytes;
      w.host_bytes_ever_needed += host;
      if (keep == Keep::resident) w.other_phase_host_bytes += host;
      if (pageable) {
        w.pageable_bytes += host;
        if (!on(p.host_file_backed, i)) w.private_pageable_bytes += host;
        w.host_pageable_peak_bytes += host;
      } else {
        w.host_peak_bytes += host;
        w.host_peak_by_kind[size_t(o.kind)] += host;
      }
    }
    if (state && used < o.bytes && (keep == Keep::resident || keep == Keep::host_read))
      for (auto [x, y] : active[i]) w.resident_spans.push_back({o.id, 0, y - x, x});
    if (keep == Keep::resident) {
      if (!skip) w.resident_bytes += used;
      if (!skip) {
        if (weight && opt.pack_resident_weights_in_pool)
          weights += ceil_granules(used, kPoolSlotAlignment) * kPoolSlotAlignment;
        else
          fixed += committed;
      }

      if (opt.detail)
        for (auto& s : w.steps) s.live.push_back({o.id, 0, o.kind, o.owner, keep, false, used});
    }
    const bool lent = keep == Keep::lent;
    const bool packed = (opt.stream_arena_kind_mask & (1u << int(o.kind))) && (!lent || opt.include_lent_in_arena);
    for (auto& [slice, visits] : refs[i]) {
      auto groups = runs(visits, lent || on(p.hold_between_uses, i) ? INT_MAX : std::max(depth, 1));
      if (temporary && groups.size() > 1) {
        auto span = bytes(groups.front().dirty);
        w.host_bytes_ever_needed += span;
        for (int t = groups.front().end; t <= groups.back().start; ++t) transient[t] += span;
        w.steps[groups.back().start].release_host.push_back({int(i), slice, span, 0});
      }
      Ranges valid;
      uint64_t prefix = o.prior_host_valid_bytes;
      if (!state || groups.empty() || groups.front().dirty.empty())
        prefix = o.bytes;
      else if (!prefix)
        prefix = groups.front().dirty.front().first;
      add(valid, 0, prefix);
      for (size_t j = 0; j < groups.size(); ++j) {
        const auto& run = groups[j];
        int prev = j ? groups[j - 1].end : -2;
        auto needs = run.read;
        if (o.kind == ObjectKind::kv_exact && run.active.size() > 1 && o.prior_host_valid_bytes &&
            (run.active.size() > run.dirty.size() || o.prior_host_valid_bytes < o.bytes))
          needs = subtract(needs, run.dirty);

        auto pulls = lent ? Ranges{} : subtract(needs, subtract(run.active, valid));
        auto fresh = subtract(run.active, pulls);
        int issue = std::max({-1, prev + 1, run.start - depth});
        auto bind = [&](Range section, bool pull) {
          auto [lo, hi] = section;
          Piece q{o.id, slice, hi - lo, lo};
          int at = pull ? issue : run.start;
          if (pull) {
            (at < 0 ? w.pull_before_first : w.steps[at].pull_for_next).push_back(q);
            w.steps[run.start].h2d_before += q.bytes;
            w.h2d_total += q.bytes;
            if (pageable) {
              int when = int(std::max<int64_t>(j && !groups[j - 1].dirty.empty() ? prev + 1 : -1,
                                               int64_t(at) - (p.stage_ahead ? p.stage_ahead : depth)));
              (when < 0 ? w.stage_before_first : w.steps[when].stage).push_back(q);
              double ms = opt.stage_bw_bytes_per_ms > 0 ? q.bytes / opt.stage_bw_bytes_per_ms : 0;
              w.stage_ms_total += ms;
              if (when >= 0) w.steps[when].stage_ms += ms;
              largest_stage = std::max(largest_stage, q.bytes);
              smallest_stage = std::min(smallest_stage, q.bytes);
              for (int k = when; k < std::min<int64_t>(m.steps.size(), int64_t(at) + depth); k++)
                stage[k + 1] += ceil_granules(q.bytes, 256) * 256;
            }
          } else
            w.steps[at].allocate.push_back(q);
          w.steps[run.end].release.push_back(q);
          if (!packed && opt.vmm && opt.vmm->valid()) {
            vmm(w.steps[std::max(0, at)], q.bytes, true, *opt.vmm);
            vmm(w.steps[run.end], q.bytes, false, *opt.vmm);
          }
          for (int t = std::max(at, 0); t <= run.end; t++) {
            auto& s = w.steps[t];
            if (t < run.start)
              s.prefetch_bytes += q.bytes;
            else
              (lent ? s.lent_bytes : s.streamed_bytes) += q.bytes;
            if (!packed && !skip) outside[t] += pages(q.bytes);
            if (opt.detail) s.live.push_back({o.id, slice, o.kind, o.owner, keep, t < run.start, q.bytes});
          }
        };
        if (packed && !lent && run.active.size() > 1) {
          auto pad = run.active.back().second - run.active.front().first - bytes(run.active);
          for (int t = run.start; t <= run.end; ++t) {
            w.steps[t].streamed_padding_bytes += pad;
            w.steps[t].streamed_bytes += pad;
          }
        }
        for (auto pair : pulls) bind(pair, true);
        for (auto pair : fresh) bind(pair, false);
        if (j && !run.active.empty())
          w.gaps.push_back({{o.id, slice, bytes(run.active), run.active.front().first},
                            prev,
                            run.start,
                            bytes(run.active) * (run.start - prev - 1),
                            bytes(pulls),
                            bytes(groups[j - 1].dirty)});
        if (!lent && (o.persistent || j + 1 < groups.size()))
          for (auto [a, b] : run.dirty) {
            add(valid, a, b);
            w.steps[run.end].write_back.push_back({o.id, slice, b - a, a});
            w.steps[run.end].d2h_after += b - a;
            w.d2h_total += b - a;
          }
      }
    }
  }
  StreamArenaOptions cfg;
  cfg.object_kind_mask = opt.stream_arena_kind_mask;
  cfg.include_workspace = opt.include_workspace_in_arena;
  cfg.include_lent = opt.include_lent_in_arena;
  cfg.carried_prefill_bytes = opt.carried_prefill_bytes;
  auto arena = measure_stream_arena(m, p, w, cfg);
  if (!arena.valid) return refuse("invalid arena lifetimes");
  w.stream_arena_bytes = arena.arena_bytes;
  w.peak_streamed_bytes = arena.peak_streamed_bytes;
  w.peak_transient_bytes = arena.peak_transient_bytes;
  w.arena_packing_waste_bytes = less(arena.arena_bytes, arena.peak_transient_bytes);
  w.stage_ring_bytes = std::max(*std::max_element(stage.begin(), stage.end()), uint64_t(depth + 1ull) * largest_stage);
  // One wrap gap and the aligned tail may coexist with all live staging pieces.
  if (smallest_stage < largest_stage)
    w.stage_ring_bytes += ceil_granules(largest_stage, 256) * 256;
  else if (largest_stage)
    w.stage_ring_bytes =
        std::max((uint64_t(depth) + 1) * largest_stage, *std::max_element(stage.begin(), stage.end()) /
                                                            (ceil_granules(largest_stage, 256) * 256) * largest_stage);
  w.host_peak_bytes += w.stage_ring_bytes;
  w.host_peak_by_kind[size_t(ObjectKind::staging)] += w.stage_ring_bytes;
  if (!transient.empty()) {
    auto high = std::max_element(transient.begin(), transient.end());
    w.host_peak_bytes += *high;
    if (w.host_peak_bytes) w.host_peak_step = int(high - transient.begin());
    w.host_peak_by_kind[size_t(ObjectKind::row_result)] += *high;
  }
  if (opt.vmm && !w.steps.empty()) {
    auto& vm = *opt.vmm;
    const auto initial = w.steps.front().vmm_mapped_granules;
    vmm(w.steps.front(), weights + w.stream_arena_bytes, true, vm);
    for (auto& o : m.objects)
      if (p.keep[o.id] == Keep::resident && !(opt.pack_resident_weights_in_pool && is_weight_object_kind(o.kind)))
        vmm(w.steps.front(), is_weight_object_kind(o.kind) ? o.bytes : bytes(active[o.id]), true, vm);
    w.published_granules = w.steps.front().vmm_mapped_granules - initial;
    if (!cfg.include_workspace) {
      uint64_t mapped = 0;
      for (size_t t = 0; t < w.steps.size(); ++t) {
        auto next = ceil_granules(m.steps[t].workspace_bytes(), vm.granule_bytes) * vm.granule_bytes;
        if (next != mapped) vmm(w.steps[t], std::max(mapped, next) - std::min(mapped, next), next > mapped, vm);
        mapped = next;
      }
      if (mapped) vmm(w.steps.back(), mapped, false, vm);
    }
  }
  auto update = [](int t, uint64_t x, uint64_t& peak, int& step) {
    if (x > peak) {
      peak = x;
      step = t;
    }
  };
  for (int t = 0; t < int(w.steps.size()); ++t) {
    auto& s = w.steps[t];
    s.workspace_bytes = m.steps[t].workspace_bytes();
    s.resident_bytes = w.resident_bytes;
    if (opt.detail && s.workspace_bytes)
      s.live.push_back({-1, 0, ObjectKind::staging, {}, Keep::lent, false, s.workspace_bytes});
    s.live_bytes = s.workspace_bytes + s.resident_bytes + s.lent_bytes + s.streamed_bytes + s.prefetch_bytes;
    s.arena_live_bytes =
        s.resident_bytes + w.stream_arena_bytes + outside[t] + (cfg.include_workspace ? 0 : s.workspace_bytes);
    s.held_bytes = fixed + pages(weights + w.stream_arena_bytes) + outside[t] +
                   (cfg.include_workspace ? 0 : pages(s.workspace_bytes));
    update(t, s.live_bytes, w.peak_bytes, w.peak_step);
    update(t, s.arena_live_bytes, w.arena_peak_bytes, w.arena_peak_step);
    update(t, s.held_bytes, w.held_peak_bytes, w.held_peak_step);
    w.vmm_map_calls_total += s.vmm_map_calls;
    w.vmm_unmap_calls_total += s.vmm_unmap_calls;
    w.vmm_access_calls_total += s.vmm_access_calls;
    w.vmm_overhead_total_ms += s.vmm_overhead_ms;
    w.vmm_mapped_granules_total += s.vmm_mapped_granules;
    w.vmm_unmapped_granules_total += s.vmm_unmapped_granules;
    w.vmm_access_granules_total += s.vmm_access_granules;
  }
  return w;
}
}  // namespace flyx::plan
