// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/rates.h"

#include "core/plan/formula/links.h"
#include <bit>
#include <deque>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
// The compute stream issues a step's transfers, waits for its inputs, then
// reads mapped data and runs the kernel. A transfer can straddle any number of
// steps. Recompute shares only at a lane transition, caching each active set
// per pass.
class Traffic {
  enum Lane { Pull, Return, Stage, Read, Fetch, Count };
  struct Job {
    StepTiming* time;
    uint64_t bytes;
    double remaining;
    uint64_t write = 0, stage = 0;
  };
  std::array<std::deque<Job>, Count> queues;
  std::array<uint64_t, Count> done{}, sent{};
  using Key = std::pair<int, int>;
  std::map<Key, uint64_t> written, staged;
  std::deque<uint64_t> issued;
  using Rates = std::array<double, Count>;
  Rates demand{};
  std::array<Rates, 1 << Count> shares{};
  uint32_t known = 0;
  std::optional<formula::HardwareTopology> topology;
  double ddr, link;
  const Rates& rates(unsigned active) {
    auto& share = shares[active];
    if (known & (1u << active)) return share;
    known |= 1u << active;
    if (std::has_single_bit(active)) {
      int lane = std::countr_zero(active);
      share[lane] = std::min(ddr, demand[lane]);
      return share;
    }
    using Id = formula::SingleGpuIds;
    if (!topology) {
      formula::SingleGpuParams p;
      p.host_ddr_bps = ddr * 1000;
      p.h2d_bps = link * 1000;
      p.d2h_bps = demand[Return] * 1000;
      p.stage_bps = demand[Stage] * 1000;
      p.mapped_read_bps = link * 1000;
      topology = formula::make_single_gpu_topology(p);
    }
    constexpr int paths[] = {Id::kH2D, Id::kD2H, Id::kStage, Id::kMappedRead, Id::kMappedRead};
    std::vector<formula::Flow> requests;
    for (int i = 0; i < Count; ++i)
      if (active & (1u << i)) requests.push_back({paths[i], demand[i] * 1000});
    auto allocation = formula::allocate_bandwidth(*topology, requests);
    for (int i = 0, k = 0; i < Count; ++i)
      if (active & (1u << i)) share[i] = allocation[k++] / 1000;
    return share;
  }
  void push(Lane lane, StepTiming& t, uint64_t bytes, uint64_t write = 0, uint64_t stage = 0) {
    if (!bytes) return;
    queues[lane].push_back({&t, bytes, double(bytes) * (lane == Stage ? 2. : 1.), write, stage});
    sent[lane] += bytes;
  }
  void advance(double horizon, Lane wait = Count, uint64_t bytes = 0) {
    while (now < horizon || (wait != Count && done[wait] < bytes)) {
      unsigned active = 0;
      for (int i = 0; i < Count; ++i)
        if (!queues[i].empty()) {
          auto& job = queues[i].front();
          if (job.stage <= done[Stage] && job.write <= done[Return]) active |= 1u << i;
        }
      if (!active) {
        if (wait != Count && done[wait] < bytes) invalid = true;
        now = std::max(now, horizon);
        return;
      }
      const auto& speed = rates(active);
      double dt = horizon > now ? horizon - now : INFINITY;
      for (int i = 0; i < Count; ++i)
        if (active & (1u << i)) {
          if (!(speed[i] > 0)) {
            invalid = true;
            return;
          }
          dt = std::min(dt, queues[i].front().remaining / speed[i]);
        }
      for (int i = 0; i < Count; ++i)
        if (active & (1u << i)) {
          auto& q = queues[i];
          auto& job = q.front();
          auto& t = *job.time;
          switch (i) {
            case Pull:
              if (!t.h2d_ms) t.pull_start_ms = now;
              t.h2d_ms += dt;
              t.pull_end_ms = now + dt;
              break;
            case Stage:
              if (!t.stage_ms) t.stage_start_ms = now;
              t.stage_ms += dt;
              t.stage_end_ms = now + dt;
              break;
            case Return:
              t.d2h_ms += dt;
              t.wb_end_ms = now + dt;
              break;
            case Read:
              t.compute_ms += dt;
              break;
            case Fetch:
              t.compute_ms += dt;
              t.hosted_read_ms += dt;
              break;
          }
          if (job.remaining / speed[i] <= dt) {
            done[i] += job.bytes;
            q.pop_front();
          } else
            job.remaining -= dt * speed[i];
        }
      now += dt;
    }
  }

 public:
  double now = 0;
  bool invalid = false;
  explicit Traffic(const StepCosts& s) {
    demand[Pull] = s.pcie_h2d_bytes_per_ms;
    demand[Return] = s.pcie_d2h_bytes_per_ms;
    demand[Stage] = 2 * s.stage_bytes_per_ms;
    auto mapped = s.pcie_mapped_bytes_per_ms;
    demand[Read] = std::isfinite(mapped) && mapped > 0 ? mapped : demand[Pull];
    demand[Fetch] = s.hosted_read_bytes_per_ms > 0 ? s.hosted_read_bytes_per_ms : demand[Pull];
    link = std::max({demand[Pull], demand[Read], demand[Fetch]});
    ddr = s.host_ddr_bytes_per_ms > 0 ? s.host_ddr_bytes_per_ms : INFINITY;
  }
  void issue(const std::vector<Piece>& stages, const std::vector<Piece>& pulls, StepTiming& t) {
    t.pull_start_ms = t.pull_end_ms = t.stage_start_ms = t.stage_end_ms = now;
    for (auto& q : stages) {
      Key key{q.object, q.slice};
      push(Stage, t, q.bytes, written[key]);
      staged[key] = sent[Stage];
    }
    for (auto& q : pulls) {
      Key key{q.object, q.slice};
      push(Pull, t, q.bytes, sent[Return], staged[key]);
    }
  }
  void run(const StepWalk& a, StepTiming& t, uint64_t needed, uint64_t fetch, int depth, uint64_t mapped,
           uint64_t staged_bytes) {
    const auto start = now;
    // Every pull in the prologue must complete before the first kernel.
    if (issued.empty()) needed = std::max(needed, sent[Pull]);
    if (int(issued.size()) >= depth) {
      needed = std::max(needed, issued.front());
      issued.pop_front();
    }
    advance(start + t.vmm_ms, Pull, std::min(needed, sent[Pull]));
    issue(a.stage, a.pull_for_next, t);
    issued.push_back(sent[Pull]);
    t.comp_start_ms = now;
    const double kernel = t.compute_ms;
    if (staged_bytes) {
      push(Stage, t, staged_bytes);
      advance(now, Stage, sent[Stage]);
    }
    push(Read, t, mapped);
    advance(now, Read, sent[Read]);
    push(Fetch, t, fetch);
    advance(now, Fetch, sent[Fetch]);
    advance(now + kernel);
    t.wb_end_ms = t.comp_end_ms = now;
    t.step_ms = now - start;
    t.exposed_transfer_ms = std::max(0., t.comp_start_ms - start - t.vmm_ms);
    if (a.d2h_after) advance(now, Pull, sent[Pull]);
    push(Return, t, a.d2h_after);
    for (auto& q : a.write_back)
      if (q.bytes) written[{q.object, q.slice}] = sent[Return];
  }
  void finish() {
    for (Lane lane : {Stage, Pull, Return}) advance(now, lane, sent[lane]);
  }
};
double ms(double bytes, double rate) { return rate > 0 ? bytes / rate : 0; }
uint64_t volume(const std::vector<Piece>& v) {
  uint64_t n = 0;
  for (auto& p : v) n += p.bytes;
  return n;
}
}  // namespace
uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& v, uint64_t fallback) {
  return v && v->granule_bytes ? v->granule_bytes : fallback;
}
MoveInCost count_move_in(const ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& fixed, const MoveInCost& outside, uint64_t g, bool packed) {
  auto c = outside;
  uint64_t entering = 0, leaving = 0;
  for (size_t i = 0; i < m.objects.size() && i < source.size(); ++i) {
    auto& o = m.objects[i];
    if (!is_weight_object_kind(o.kind) || i >= wp.keep.size() || (i < fixed.size() && fixed[i]) ||
        source[i] == kMoveInUnpriced || source[i] == kMoveInDisk)
      continue;
    bool on = source[i] == kMoveInDeviceCopy || source[i] == kMoveInDeviceOnly;
    bool want = wp.keep[i] == Keep::resident;
    if (on == want) continue;
    auto b = o.bytes;
    bool page = i < wp.host_pageable.size() && wp.host_pageable[i];
    if (want) {
      ++c.entered_objects;
      if (source[i] == kMoveInUnknown) {
        c.unknown_bytes += b;
        c.estimated = true;
      }
      (page ? c.h2d_pageable_bytes : c.h2d_pinned_bytes) += b;
      if (packed)
        entering += b;
      else
        c.map_granules += ceil_granules(b, g);
    } else {
      ++c.left_objects;
      c.leave_bytes += b;
      if (source[i] == kMoveInDeviceOnly) (page ? c.d2h_pageable_bytes : c.d2h_bytes) += b;
      if (packed)
        leaving += b;
      else
        c.unmap_granules += ceil_granules(b, g);
    }
  }
  c.map_granules += ceil_granules(entering, g);
  c.unmap_granules += ceil_granules(leaving, g);
  return c;
}
double price_move_in_ms(const MoveInCost& c, const StepCosts& s) {
  double t = ms(double(c.h2d_pinned_bytes + c.h2d_pageable_bytes), s.pcie_h2d_bytes_per_ms) +
             ms(double(c.d2h_bytes + c.d2h_pageable_bytes), s.pcie_d2h_bytes_per_ms) +
             ms(double(c.h2d_pageable_bytes + c.d2h_pageable_bytes),
                s.decode_pageable_copy_bytes_per_ms > 0 ? s.decode_pageable_copy_bytes_per_ms : s.stage_bytes_per_ms) +
             ms(double(c.stage_ring_alloc_bytes), s.host_pin_alloc_bytes_per_ms);
  if (s.vmm)
    t += c.map_granules * (s.vmm->map_ms_per_granule + s.vmm->access_ms_per_granule) +
         c.unmap_granules * s.vmm->unmap_ms_per_granule;
  return t;
}
double price_move_in_ms(const MoveInCost& c, const HardwareProbe& hw) {
  StepCosts s;
  build_step_speeds_from_hardware({}, hw, {}, &s);
  return price_move_in_ms(c, s);
}
PassTiming price_walk_pass(const ResourceManifest& m, const WalkPlan& p, const WalkResult& w, const StepCosts& s,
                           const DecodeTransitionContext* home) {
  PassTiming result;
  if (!s.step_parts.empty() &&
      (s.step_parts.size() != w.steps.size() || s.hbm_credit_begin.size() != w.steps.size() + 1 ||
       s.hbm_credit_begin.back() != s.hbm_credits.size())) {
    result.error = "step_parts count does not match walk";
    return result;
  }
  if (!w.valid || m.steps.size() != w.steps.size() || s.step_compute_ms.size() != w.steps.size()) {
    result.error = "invalid walk or missing step costs";
    return result;
  }
  if (!s.hosted_read_bytes.empty() && s.hosted_read_bytes.size() != w.steps.size()) {
    result.error = "hosted fetch count does not match walk";
    return result;
  }
  for (size_t i = 0; i < p.compute_target.size() && i < p.keep.size(); ++i)
    if (p.keep[i] == Keep::host_read && p.compute_target[i] == FLYX_RES_COMPUTE_CPU &&
        (!(s.cpu_bytes_per_ms > 0) || s.accesses.size() != w.steps.size())) {
      result.error = "CPU reads need host compute pricing";
      return result;
    }
  if (std::any_of(s.step_compute_ms.begin(), s.step_compute_ms.end(),
                  [](double n) { return std::isnan(n) || n < 0; })) {
    result.error = "invalid compute time";
    return result;
  }
  Traffic traffic(s);
  StepTiming prologue;
  traffic.issue(w.stage_before_first, w.pull_before_first, prologue);
  result.steps.resize(w.steps.size());
  result.stage_bytes_total = volume(w.stage_before_first);
  uint64_t needed = 0;
  for (size_t i = 0; i < w.steps.size(); i++) {
    auto& a = w.steps[i];
    auto& t = result.steps[i];
    t.step_index = int(i);
    t.vmm_ms = a.vmm_overhead_ms;
    // Initial mappings belong to the placement transition, not each pass.
    if (!i && t.vmm_ms > 0 && s.vmm && s.vmm->granule_bytes) {
      const auto& vm = *s.vmm;
      auto pages = w.published_granules.value_or(0);
      if (!w.published_granules) {
        // An unpacked trace may only supply the aggregate timing.
        pages = ceil_granules(w.stream_arena_bytes, vm.granule_bytes);
        for (const auto& o : m.objects)
          if (size_t(o.id) < p.keep.size() && p.keep[o.id] == Keep::resident)
            pages += ceil_granules(o.bytes, vm.granule_bytes);
      }
      t.vmm_ms = std::max(0., t.vmm_ms - pages * (vm.map_ms_per_granule + vm.access_ms_per_granule));
    }
    t.compute_ms = s.step_compute_ms[i];
    if (i < s.step_parts.size() && s.step_parts[i].priced_ms == t.compute_ms && i + 1 < s.hbm_credit_begin.size() &&
        a.host_read_bytes) {
      double weight = 0, kv = 0;
      for (uint32_t j = s.hbm_credit_begin[i]; j < s.hbm_credit_begin[i + 1]; ++j) {
        auto& credit = s.hbm_credits[j];
        if (size_t(credit.object) < p.keep.size() && p.keep[credit.object] == Keep::host_read)
          (credit.kv ? kv : weight) += credit.credit_bytes;
      }
      if (weight || kv) t.compute_ms = s.step_parts[i].price_ms(weight, kv);
    }
    uint64_t fetch = s.hosted_read_bytes.empty() ? 0 : s.hosted_read_bytes[i];
    needed += a.h2d_before;
    uint64_t mapped = a.host_read_bytes, staged_bytes = 0, cpu = 0;
    if (i < s.accesses.size()) {
      auto& reads = s.accesses[i];
      result.kv_read_bytes += reads.kv_bytes;
      for (auto& e : reads.experts) {
        result.expert_bytes += e.bytes;
        if (p.keep[e.object] != Keep::resident) result.cold_expert_bytes += e.bytes;
      }
      // Capacity covers the whole group. Only routed experts cross the
      // link, and CPU work overlaps the GPU instead of reading over PCIe.
      if (mapped) {
        size_t expert = 0;
        for (auto& u : m.steps[i].uses) {
          uint64_t full = u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
          uint64_t bytes = full;
          if (expert < reads.experts.size() && reads.experts[expert].object == u.object) {
            // Without a declared slice of experts the only known transfer
            // is the manifest's full read, even for a routed layer.
            const auto& routed = reads.experts[expert++];
            if (m.objects[u.object].expert_count) bytes = uint64_t(std::ceil(routed.bytes));
          }
          if (p.keep[u.object] != Keep::host_read) continue;
          bool on_cpu =
              size_t(u.object) < p.compute_target.size() && p.compute_target[u.object] == FLYX_RES_COMPUTE_CPU;
          if (on_cpu || bytes != full) mapped -= std::min(mapped, full);
          if (on_cpu)
            cpu += bytes;
          else if (bytes != full)
            mapped += bytes;
          if (pageable_host_read(p, u.object)) staged_bytes += bytes;
        }
        const double cpu_ms = cpu ? reads.cpu_start_ms + ms(double(cpu), s.cpu_bytes_per_ms) : 0.;
        t.compute_ms = std::max(t.compute_ms, cpu_ms);
        result.cold_ms += std::max(cpu_ms, ms(double(mapped), s.pcie_mapped_bytes_per_ms)) +
                          ms(double(staged_bytes), s.stage_bytes_per_ms);
      }
    }
    result.stage_bytes_total += staged_bytes;
    traffic.run(a, t, needed, fetch, std::max(1, p.pull_ahead), mapped, staged_bytes);
    if (traffic.invalid) {
      result.error = "missing transfer rate or unsatisfied dependency";
      return result;
    }
    if (!i) result.startup_stall_ms = t.comp_start_ms;
    result.stage_bytes_total += volume(a.stage);
    result.hosted_read_bytes_total += fetch;
    result.hosted_read_total_ms += t.hosted_read_ms;
    result.compute_total_ms += t.compute_ms;
    result.vmm_pass_total_ms += t.vmm_ms;
  }
  traffic.finish();
  if (traffic.invalid) {
    result.error = "invalid transfer rate";
    return result;
  }
  result.pass_ms = traffic.now;
  result.h2d_total_ms = prologue.h2d_ms;
  result.stage_total_ms = prologue.stage_ms;
  for (const auto& t : result.steps) {
    result.h2d_total_ms += t.h2d_ms;
    result.stage_total_ms += t.stage_ms;
    result.d2h_total_ms += t.d2h_ms;
  }
  result.exposed_transfer_total_ms = std::max(0., result.pass_ms - result.compute_total_ms - result.vmm_pass_total_ms);
  if (home && !home->decode_resident_in_other_phase.empty()) {
    const auto peak = home->decode_held_peak_bytes;
    uint64_t spare = peak - std::min(peak, walk_held_vram(w));
    const double direct = s.pcie_h2d_bytes_per_ms;
    const double staged =
        s.decode_pageable_copy_bytes_per_ms > 0 ? std::min(direct, s.decode_pageable_copy_bytes_per_ms) : direct;
    // A returning object can overlap only the suffix after its last use
    // and after the last queued copy. Reserve both link time and VRAM.
    std::vector<double> last_use;
    double next_copy = 0;
    if (spare) {
      last_use.resize(m.objects.size());
      for (size_t i = 0; i < m.steps.size(); ++i) {
        const auto& timing = result.steps[i];
        next_copy = std::max(next_copy, timing.pull_end_ms);
        for (const auto& use : m.steps[i].uses)
          if (size_t(use.object) < last_use.size()) last_use[use.object] = timing.comp_end_ms;
      }
    }
    for (size_t i = 0; i < m.objects.size() && i < home->decode_resident_in_other_phase.size(); ++i) {
      if (!home->decode_resident_in_other_phase[i] || p.keep[i] == Keep::resident) continue;
      const auto& o = m.objects[i];
      if (is_weight_object_kind(o.kind)) {
        result.decode_only_weight_bytes += o.bytes;
        const bool pageable = resolved_host_tier(p, int(i)) == FLYX_RES_HOST_PAGEABLE;
        const auto rate = pageable ? staged : direct;
        if (o.bytes && o.bytes <= spare && rate > 0) {
          const double finish = std::max(next_copy, last_use[i]) + ms(double(o.bytes), rate);
          if (finish <= result.pass_ms) {
            result.tail_overlapped_decode_bytes += o.bytes;
            spare -= o.bytes;
            next_copy = finish;
            continue;
          }
        }
        (pageable ? result.non_overlappable_pageable_bytes : result.non_overlappable_pinned_bytes) += o.bytes;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
        result.kv_reload_bytes += o.bytes;
      }
    }
    result.kv_reload_ms = ms(double(result.kv_reload_bytes), direct);
    result.decode_copy_back_ms = ms(double(result.non_overlappable_pinned_bytes), direct) +
                                 ms(double(result.non_overlappable_pageable_bytes), staged);
    if (s.vmm && home->held_granule_bytes) {
      const auto reload =
          result.decode_only_weight_bytes - result.tail_overlapped_decode_bytes + result.kv_reload_bytes;
      const auto pages = ceil_granules(reload + w.stream_arena_bytes, home->held_granule_bytes);
      result.transition_vmm_ms =
          pages * (s.vmm->map_ms_per_granule + s.vmm->unmap_ms_per_granule + s.vmm->access_ms_per_granule);
    }
  }
  result.ttft_ms = result.pass_ms + result.decode_copy_back_ms + result.kv_reload_ms + result.transition_vmm_ms;
  result.total_ms = result.ttft_ms;
  result.valid = !std::isnan(result.total_ms);
  return result;
}
std::optional<DeeperDepthProposal> propose_deeper_depth(const ResourceManifest& m, const WalkPlan& p,
                                                        const WalkResult& w, const StepCosts& s, int limit) {
  const int n = int(w.steps.size());
  if (limit < 1 || n < 2) return {};
  auto base = price_walk_pass(m, p, w, s);
  if (!base.valid) return {};
  DeeperDepthProposal best{p.pull_ahead, p.stage_ahead, base.pass_ms, base.pass_ms};
  // Reuse the validated transfer trace. Moving the issue points needs no new
  // manifest or arena packing.
  struct Job {
    Piece piece;
    int due;
    bool pageable;
  };
  std::vector<Job> jobs;
  std::vector<Piece> pulls = w.pull_before_first;
  for (auto& a : w.steps) pulls.insert(pulls.end(), a.pull_for_next.begin(), a.pull_for_next.end());
  size_t next = 0;
  for (int t = 0; t < n; t++)
    for (auto bytes = w.steps[t].h2d_before; bytes;) {
      if (next >= pulls.size() || pulls[next].bytes > bytes) return {};
      auto q = pulls[next++];
      bytes -= q.bytes;
      jobs.push_back({q, t, resolved_host_tier(p, q.object) == FLYX_RES_HOST_PAGEABLE});
    }
  if (next < pulls.size()) {
    // A synthetic trace can describe issue points without filling in
    // h2d_before.
    if (next) return {};
    for (int i = 0; i < n; ++i)
      for (auto& q : w.steps[i].pull_for_next)
        jobs.push_back({q, std::min(n - 1, i + std::max(1, p.pull_ahead)),
                        resolved_host_tier(p, q.object) == FLYX_RES_HOST_PAGEABLE});
  }
  if (jobs.empty()) return {};
  auto replay = [&](int pull, int ahead) {
    auto copy = w;
    copy.pull_before_first.clear();
    copy.stage_before_first.clear();
    for (auto& a : copy.steps) {
      a.stage.clear();
      a.pull_for_next.clear();
    }
    for (auto& j : jobs) {
      int64_t at = int64_t(j.due) - pull;
      (at < 0 ? copy.pull_before_first : copy.steps[size_t(at)].pull_for_next).push_back(j.piece);
      at -= ahead ? ahead : pull;
      if (j.pageable) (at < 0 ? copy.stage_before_first : copy.steps[size_t(at)].stage).push_back(j.piece);
    }
    auto moved = p;
    moved.pull_ahead = pull;
    moved.stage_ahead = ahead;
    auto result = price_walk_pass(m, moved, copy, s);
    if (result.valid && result.pass_ms < best.replay_ms - 1e-9) best = {pull, ahead, result.pass_ms, base.pass_ms};
    return result.pass_ms;
  };
  int upper = std::min(n, limit);
  if (p.pull_ahead < upper) {
    int left = p.pull_ahead, right = upper;
    // A single delayed pull can only move earlier up to the start of the pass.
    if (jobs.size() == 1) right = std::min(right, std::max(left, jobs.front().due));
    while (right - left > 1) {
      int mid = left + (right - left) / 2;
      auto a = replay(mid, p.stage_ahead), b = replay(mid + 1, p.stage_ahead);
      if (b < a - 1e-9)
        left = mid;
      else
        right = mid;
    }
    if (right > p.pull_ahead) replay(right, p.stage_ahead);
  }
  if (w.pageable_bytes && p.stage_ahead < n) {
    int first = p.stage_ahead ? p.stage_ahead : p.pull_ahead;
    for (int d = first; d < n;) {
      ++d;
      replay(p.pull_ahead, d);
      if (best.replay_ms < base.pass_ms || d >= n) break;
      d = int(std::min<int64_t>(n - 1, 2LL * d - 1));
    }
  }
  if (best.replay_ms >= base.pass_ms - 1e-9) return {};
  return best;
}
RowCost price_rows(const RowCostInput& model, int rows, int64_t ctx) {
  RowCost price;
  if (!model.manifest || !model.speeds || rows < 1 || (!model.estimate && !model.walk)) return price;
  const auto& m = *model.manifest;
  const auto& hw = *model.speeds;
  auto p = model.walk ? *model.walk : keep_everything(m, Keep::resident);
  if (p.keep.size() != m.objects.size()) return price;
  if (model.locations) {
    p.compute_target.resize(m.objects.size());
    for (size_t i = 0; i < std::min(p.keep.size(), model.locations->size()); ++i)
      if ((*model.locations)[i] == ObjectLocation::host_compute) p.compute_target[i] = FLYX_RES_COMPUTE_CPU;
  }
  StepCosts rates;
  auto estimate = [&](int i, int n, int64_t) {
    return model.estimate ? model.estimate(m, i, n, ctx) : estimate_manifest_step_work(m, i, ctx);
  };
  if (!build_step_speeds_from_hardware(m, hw, estimate, &rates, nullptr, model.heat, rows)) return price;
  auto time = price_walk_pass(m, p, walk(m, p, {}), rates);
  price = {time.pass_ms,           time.cold_ms,       time.expert_bytes,
           time.cold_expert_bytes, time.kv_read_bytes, time.valid && std::isfinite(time.pass_ms)};
  return price;
}
}  // namespace flyx::plan
