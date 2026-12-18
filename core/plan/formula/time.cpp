// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/time.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/plan/formula/bandwidth.h"

namespace flyx::plan::formula {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// The copy channels, in Channel order after kGpu.
enum Lane : int { kDiskLane = 0, kStageLane, kPullLane, kWritebackLane, kLanes };

struct Op {
  double issue = kInf;  // when it may start
  double overhead_left = 0.0;
  double bytes_left = 0.0;
  double bytes = 0.0;
  bool started = false, done = false;
  double start_ms = kInf, done_ms = kInf;
};

struct LaneState {
  LinkId link = 0;
  std::vector<Op> ops;  // one per step, in step order
  size_t head = 0;      // the first op not done
  double busy_ms = 0.0;
  std::vector<std::pair<double, double>> spans;  // when it was occupied
};

double ms_for(double bytes, double bps) { return bytes / bps * 1000.0; }

// The part of [a, b] no span covers (spans sorted and disjoint).
double idle_within(const std::vector<std::pair<double, double>>& spans, double a, double b) {
  if (!(b > a)) return 0.0;
  double idle = b - a;
  for (const auto& [s, e] : spans) {
    const double lo = std::max(s, a), hi = std::min(e, b);
    if (hi > lo) idle -= hi - lo;
  }
  return std::max(idle, 0.0);
}

}  // namespace

double return_backlog_bytes(const std::vector<double>& unlocked, const std::vector<double>& capacity) {
  double q = 0.0;
  for (size_t i = 0; i < unlocked.size(); ++i) {
    const double a = i < capacity.size() ? capacity[i] : 0.0;
    q = std::max(0.0, q + unlocked[i] - a);
  }
  return q;
}

TimelineResult evaluate_timeline(const HardwareTopology& topo, const std::vector<TimelineStep>& steps,
                                 const TimelineConfig& config) {
  TimelineResult r;
  const size_t n = steps.size();
  r.step_stall_ms.assign(n, 0.0);
  r.step_start_ms.assign(n, 0.0);
  r.step_end_ms.assign(n, 0.0);
  for (const TimelineStep& s : steps) r.compute_ms += s.map_ms + s.compute_ms;
  r.channel_busy_ms[int(Channel::kGpu)] = r.compute_ms;

  const size_t d = size_t(std::max(config.prefetch_depth, 0));
  const size_t lead = d + size_t(std::max(config.stage_lead, 0));
  const LinkId lane_link[kLanes] = {config.links.disk, config.links.stage, config.links.h2d, config.links.d2h};
  LaneState lanes[kLanes];
  for (int l = 0; l < kLanes; ++l) {
    lanes[l].link = lane_link[l];
    lanes[l].ops.resize(n);
    const Link* link = topo.link(lane_link[l]);
    const double overhead = link ? link->fixed_overhead_ms : 0.0;
    for (size_t k = 0; k < n; ++k) {
      const TimelineStep& s = steps[k];
      const uint64_t bytes = l == kDiskLane    ? s.disk_bytes
                             : l == kStageLane ? s.stage_bytes
                             : l == kPullLane  ? s.pull_bytes
                                               : s.writeback_bytes;
      Op& op = lanes[l].ops[k];
      op.bytes = op.bytes_left = double(bytes);
      op.overhead_left = bytes > 0 ? overhead : 0.0;
    }
  }
  auto& disk = lanes[kDiskLane].ops;
  auto& stage = lanes[kStageLane].ops;
  auto& pull = lanes[kPullLane].ops;
  auto& writeback = lanes[kWritebackLane].ops;
  auto has_offer = [&](size_t k) { return std::isfinite(steps[k].offer_ready_ms); };
  auto issue_stage = [&](size_t k, double t) {
    stage[k].issue = std::min(stage[k].issue, t);
    if (!has_offer(k)) disk[k].issue = std::min(disk[k].issue, t);
  };
  double t = 0.0;
  for (size_t k = 0; k < n; ++k) {
    if (has_offer(k)) {
      disk[k].issue = steps[k].offer_ready_ms;
      t = std::min(t, steps[k].offer_ready_ms);
    }
    if (k < std::max<size_t>(d, 1)) pull[k].issue = 0.0;
    if (k < std::max<size_t>(lead, 1)) issue_stage(k, 0.0);
  }
  const size_t merged = config.merge_initial_pulls ? std::min(d, n) : 0;

  size_t next = 0;  // the next step to start
  bool running = false;
  double gpu_end = 0.0;
  uint64_t ring_used = 0;
  const uint64_t ring = config.staging_ring_bytes;

  auto initial_pulls_done = [&] {
    for (size_t k = 0; k < merged; ++k)
      if (!pull[k].done) return false;
    return true;
  };
  auto gated = [&](int l, size_t k) {
    const Op& op = lanes[l].ops[k];
    if (op.issue > t) return false;
    if (l == kStageLane) {
      if (!disk[k].done) return false;
      if (ring > 0 && ring_used > 0 && ring_used + steps[k].stage_bytes > ring) return false;
    }
    if (l == kPullLane && !stage[k].done) return false;
    return true;
  };

  std::vector<ActiveTransfer> active;
  std::vector<int> active_lane;
  for (;;) {
    // Everything that happens at t without time passing.
    for (bool moved = true; moved;) {
      moved = false;
      if (running && gpu_end <= t) {
        running = false;
        const size_t i = next - 1;
        r.step_end_ms[i] = gpu_end;
        writeback[i].issue = gpu_end;
        if (d == 0 && i + 1 < n) pull[i + 1].issue = std::min(pull[i + 1].issue, gpu_end);
        if (lead == 0 && i + 1 < n) issue_stage(i + 1, gpu_end);
        moved = true;
      }
      if (!running && next < n && t >= 0.0 && pull[next].done && (next >= merged || initial_pulls_done())) {
        const size_t i = next++;
        r.step_start_ms[i] = t;
        r.step_stall_ms[i] = t - (i == 0 ? 0.0 : r.step_end_ms[i - 1]);
        gpu_end = t + steps[i].map_ms + steps[i].compute_ms;
        running = true;
        if (d >= 1 && i + d < n) pull[i + d].issue = std::min(pull[i + d].issue, t);
        if (lead >= 1 && i + lead < n) issue_stage(i + lead, t);
        moved = true;
      }
      for (int l = 0; l < kLanes; ++l) {
        LaneState& lane = lanes[l];
        while (lane.head < n) {
          const size_t k = lane.head;
          Op& op = lane.ops[k];
          if (!op.started) {
            if (!gated(l, k)) break;
            op.started = true;
            op.start_ms = t;
            if (l == kStageLane) ring_used += steps[k].stage_bytes;
            moved = true;
          }
          if (op.overhead_left > 0.0 || op.bytes_left > 0.0) break;
          op.done = true;
          op.done_ms = t;
          if (op.done_ms > op.start_ms) lane.spans.emplace_back(op.start_ms, op.done_ms);
          if (l == kPullLane) ring_used -= steps[k].stage_bytes;
          ++lane.head;
          moved = true;
        }
      }
    }
    bool all_done = !running && next == n;
    for (const LaneState& lane : lanes) all_done = all_done && lane.head == n;
    if (all_done) break;

    // The copies moving bytes now share their paths.
    active.clear();
    active_lane.clear();
    for (int l = 0; l < kLanes; ++l) {
      const LaneState& lane = lanes[l];
      if (lane.head == n) continue;
      const Op& op = lane.ops[lane.head];
      if (op.started && op.overhead_left <= 0.0 && op.bytes_left > 0.0) {
        active.push_back({lane.link, 0.0});
        active_lane.push_back(l);
      }
    }
    std::vector<double> rate = allocate_bandwidth(topo, active);
    double lane_rate[kLanes] = {};
    for (size_t a = 0; a < active.size(); ++a) lane_rate[active_lane[a]] = rate[a];

    double tn = kInf;
    if (running) tn = std::min(tn, gpu_end);
    if (!running && next < n && t < 0.0) tn = std::min(tn, 0.0);
    for (int l = 0; l < kLanes; ++l) {
      const LaneState& lane = lanes[l];
      if (lane.head == n) continue;
      const Op& op = lane.ops[lane.head];
      if (!op.started) {
        if (op.issue > t && std::isfinite(op.issue)) tn = std::min(tn, op.issue);
      } else if (op.overhead_left > 0.0) {
        tn = std::min(tn, t + op.overhead_left);
      } else if (lane_rate[l] > 0.0) {
        tn = std::min(tn, t + ms_for(op.bytes_left, lane_rate[l]));
      }
    }
    if (!std::isfinite(tn)) {
      // A copy that never moves (no link, or a link of rate 0, carrying bytes): the pass never finishes.
      r.finishes = false;
      r.total_ms = r.exposed_stall_ms = r.exposed_return_ms = kInf;
      return r;
    }
    const double dt = tn - t;
    for (int l = 0; l < kLanes; ++l) {
      LaneState& lane = lanes[l];
      if (lane.head == n) continue;
      Op& op = lane.ops[lane.head];
      if (!op.started) continue;
      lane.busy_ms += dt;
      if (op.overhead_left > 0.0) {
        op.overhead_left = t + op.overhead_left <= tn ? 0.0 : op.overhead_left - dt;
      } else if (lane_rate[l] > 0.0) {
        op.bytes_left = t + ms_for(op.bytes_left, lane_rate[l]) <= tn ? 0.0
                                                                      : op.bytes_left - lane_rate[l] * dt / 1000.0;
      }
    }
    t = tn;
  }

  double makespan = n ? r.step_end_ms[n - 1] : 0.0;
  for (const LaneState& lane : lanes)
    for (const Op& op : lane.ops) makespan = std::max(makespan, op.done_ms);
  for (int l = 0; l < kLanes; ++l) r.channel_busy_ms[1 + l] = lanes[l].busy_ms;
  for (double s : r.step_stall_ms) r.exposed_stall_ms += s;

  // Tail restore: each window from one step's end to the next serves what was released by then, at the restore
  // link's rate in the H2D channel's idle time; the last window is empty.
  const double restore_bps = topo.uncontended_bps(config.links.restore);
  std::vector<double> unlocked(n), capacity(n, 0.0);
  double released = 0.0;
  for (size_t i = 0; i < n; ++i) {
    unlocked[i] = double(steps[i].release_bytes);
    released += unlocked[i];
    if (i + 1 < n && restore_bps > 0.0) {
      const double idle = idle_within(lanes[kPullLane].spans, r.step_end_ms[i], r.step_end_ms[i + 1]);
      capacity[i] = std::isfinite(restore_bps) ? restore_bps * idle / 1000.0 : (idle > 0.0 ? kInf : 0.0);
    }
  }
  r.return_backlog_bytes = return_backlog_bytes(unlocked, capacity);
  if (r.return_backlog_bytes > 0.0) r.exposed_return_ms = restore_bps > 0.0 ? ms_for(r.return_backlog_bytes, restore_bps)
                                                                            : kInf;
  const double gpu_last = n ? r.step_end_ms[n - 1] : 0.0;
  r.total_ms = std::max(makespan, gpu_last + r.exposed_return_ms);

  // Lower bound: the GPU's own work, and every link's bytes at its uncontended rate.
  r.lower_bound_ms = r.compute_ms;
  auto bound = [&](LinkId link, double bytes) {
    if (!(bytes > 0.0)) return;
    const double bps = topo.uncontended_bps(link);
    r.lower_bound_ms = std::max(r.lower_bound_ms, bps > 0.0 ? ms_for(bytes, bps) : kInf);
  };
  double lane_bytes[kLanes] = {};
  for (int l = 0; l < kLanes; ++l)
    for (const Op& op : lanes[l].ops) lane_bytes[l] += op.bytes;
  for (int l = 0; l < kLanes; ++l)
    bound(lanes[l].link, lane_bytes[l] + (config.links.restore == lanes[l].link ? released : 0.0));
  bool restore_on_lane = false;
  for (const LaneState& lane : lanes) restore_on_lane = restore_on_lane || lane.link == config.links.restore;
  if (!restore_on_lane) bound(config.links.restore, released);
  return r;
}

}  // namespace flyx::plan::formula
