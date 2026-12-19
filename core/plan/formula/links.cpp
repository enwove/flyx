// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/links.h"

#include <algorithm>
#include <deque>
#include <numeric>
namespace flyx::plan::formula {
using Id = SingleGpuIds;
uint64_t HardwareTopology::usable_bytes(int i) const {
  return size_t(i) < nodes.size() ? nodes[i] : 0;
}
const Bus* HardwareTopology::bus(int i) const {
  return size_t(i) < buses.size() ? &buses[i] : nullptr;
}
const Link* HardwareTopology::find_link(int a, int b) const {
  for (auto& l : links)
    if (l.src == a && l.dst == b) return &l;
  return nullptr;
}
double HardwareTopology::uncontended_bps(int id) const {
  if (size_t(id) >= links.size()) return 0;
  auto& l = links[id];
  double b = l.bps;
  for (size_t i = 0; i < buses.size(); i++)
    if (l.bus_mask & (1ull << i)) b = std::min(b, buses[i].bps);
  return b;
}
HardwareTopology make_hetero_multi_gpu_topology(const std::vector<DeviceParams>& g, const HostParams& h) {
  int n = int(g.size());
  HardwareTopology t;
  if (n + 3 > 32) return t;
  auto add = [&](int a, int b, uint64_t buses, double rate, double overhead = 0.) {
    t.links.push_back({int(t.links.size()), a, b, buses, rate, overhead});
  };
  uint64_t host = 1ull << (2 * n);
  for (int i = 0; i < n; ++i) {
    auto& d = g[i];
    t.nodes.push_back(d.capacity_bytes - std::min(d.capacity_bytes, d.reserve_bytes));
    t.buses.push_back({"PCIe_H2D", d.h2d_bps});
    t.buses.push_back({"PCIe_D2H", d.d2h_bps});
    add(n, i, host | (1ull << (2 * i)), d.h2d_bps, d.h2d_overhead_ms);
    add(i, n, host | (2ull << (2 * i)), d.d2h_bps, d.d2h_overhead_ms);
    add(n, i, host | (1ull << (2 * i)), d.mapped_read_bps);
    for (int j = 0; j < n; ++j)
      if (i != j && d.peer_group >= 0 && d.peer_group == g[j].peer_group)
        add(i, j, 0, std::min(d.peer_bps, g[j].peer_bps));
  }
  t.nodes.insert(t.nodes.end(), {h.pinned_bytes, h.pageable_bytes, h.disk_bytes});
  t.buses.push_back({"Host_DDR", h.host_ddr_bps});
  t.buses.push_back({"Disk", h.disk_bps});
  add(n + 1, n, host, h.stage_bps);
  add(n + 2, n + 1, host | (host << 1), h.disk_bps);
  return t;
}
HardwareTopology make_single_gpu_topology(const SingleGpuParams& p) {
  DeviceParams d = p;
  d.capacity_bytes = p.device_bytes;
  d.reserve_bytes = p.device_reserve_bytes;
  return make_hetero_multi_gpu_topology({d}, p);
}
std::vector<double> allocate_bandwidth(const HardwareTopology& t, const std::vector<Flow>& flows) {
  std::vector<double> rates(flows.size());
  std::vector<size_t> open;
  for (size_t i = 0; i < flows.size(); i++)
    if (t.uncontended_bps(flows[i].link) > 0) open.push_back(i);
  auto uses = [&](size_t i, size_t j) { return t.links[flows[i].link].bus_mask & (1ull << j); };
  // Progressive filling freezes only flows touching the bottleneck. Others share its unused capacity.
  while (!open.empty()) {
    double fair = INFINITY;
    std::vector<double> limit;
    for (auto i : open) {
      auto& f = flows[i];
      limit.push_back(std::min(t.uncontended_bps(f.link), f.demand > 0 ? f.demand : INFINITY));
    }
    for (size_t j = 0; j < t.buses.size() + t.links.size(); ++j) {
      bool bus = j < t.buses.size();
      auto k = j - t.buses.size();
      auto member = [&](size_t i) { return bus ? bool(uses(i, j)) : size_t(flows[i].link) == k; };
      double spare = bus ? t.buses[j].bps : t.links[k].bps;
      if (!std::isfinite(spare)) continue;
      for (size_t i = 0; i < flows.size(); i++)
        if (size_t(flows[i].link) < t.links.size() && member(i)) spare -= rates[i];
      auto n = std::count_if(open.begin(), open.end(), member);
      if (!n) continue;
      for (size_t a = 0; a < open.size(); a++)
        if (member(open[a])) limit[a] = std::min(limit[a], std::max(0., spare / n));
    }
    fair = *std::min_element(limit.begin(), limit.end());
    size_t keep = 0;
    for (size_t j = 0; j < open.size(); ++j) {
      if (limit[j] <= fair)
        rates[open[j]] = fair;
      else
        open[keep++] = open[j];
    }
    open.resize(keep);
  }
  return rates;
}
SpaceCheckResult check_node_budgets(const HardwareTopology& t, const std::vector<NodeUsage>& use) {
  SpaceCheckResult s;
  for (auto& v : use) {
    auto i = std::find_if(s.nodes.begin(), s.nodes.end(), [&](auto& x) { return v.node == x.node; });
    if (i == s.nodes.end())
      s.nodes.push_back(v);
    else
      i->peak_bytes += v.peak_bytes;
  }
  for (auto& v : s.nodes) {
    auto cap = t.usable_bytes(v.node), b = v.peak_bytes;
    v.headroom_bytes =
        cap >= b ? int64_t(std::min<uint64_t>(INT64_MAX, cap - b)) : -int64_t(std::min<uint64_t>(INT64_MAX, b - cap));
    if (s.fits && b > cap) {
      s.fits = false;
      s.first_deficit_node = v.node;
      s.deficit_bytes = b - cap;
    }
  }
  return s;
}
std::vector<uint64_t> trim_lower_bound_curve(uint64_t fixed, uint64_t g, uint64_t pool, std::vector<uint64_t> live,
                                             const std::vector<TrimCandidate>& order) {
  std::vector<uint64_t> out;
  uint64_t peak = live.empty() ? 0 : *std::max_element(live.begin(), live.end());
  auto append = [&]() {
    uint64_t b = pool + peak;
    out.push_back(fixed + (g ? (b / g + (b % g != 0)) * g : b));
  };
  append();
  for (auto c : order) {
    pool -= std::min(pool, c.released);
    if (c.streamed)
      for (int i = std::max(0, c.first); i < int(live.size()) && i <= c.last; i++)
        peak = std::max(peak, live[i] += c.temporary);
    append();
  }
  return out;
}
TrimBoundResult trim_lower_bound_k(uint64_t limit, uint64_t fixed, uint64_t g, uint64_t pool,
                                   const std::vector<uint64_t>& live, const std::vector<TrimCandidate>& order) {
  auto v = trim_lower_bound_curve(fixed, g, pool, live, order);
  for (size_t i = 0; i < v.size(); i++)
    if (!limit || v[i] <= limit) return {true, int(i), v[i]};
  return {false, -1, *std::min_element(v.begin(), v.end())};
}
double return_backlog_bytes(const std::vector<double>& released, const std::vector<double>& spare) {
  double b = 0;
  for (size_t i = 0; i < released.size(); ++i) b = std::max(0., b + released[i] - (i < spare.size() ? spare[i] : 0));
  return b;
}
TimelineResult evaluate_timeline(const HardwareTopology& t, const std::vector<TimelineStep>& steps,
                                 const TimelineConfig& c) {
  TimelineResult r;
  int n = int(steps.size());
  std::vector<double> done(n), disk(n), busy(n);
  auto cost = [&](int id, uint64_t bytes) {
    if (!bytes) return 0.;
    auto b = t.uncontended_bps(id);
    double ms = b > 0 ? bytes * 1000. / b + t.links[id].overhead_ms : INFINITY;
    r.channel_busy_ms[id] += ms;
    return ms;
  };
  int depth = std::clamp(c.prefetch_depth, 0, n);
  double stage = 0, pull = 0, store = -INFINITY, write = 0, clock = 0, host = 0;
  std::deque<std::pair<double, uint64_t>> ring;
  uint64_t held = 0;
  auto issue = [&](int i, double now) {
    if (i >= n) return;
    auto& s = steps[i];
    auto b = s.stage_bytes;
    if (s.disk_bytes) {
      store = std::max(store, s.offer_ready_ms) + cost(Id::kDiskRead, s.disk_bytes);
      disk[i] = store;
    }
    if (b) {
      while (!ring.empty() && c.staging_ring_bytes && held + b > c.staging_ring_bytes) {
        stage = std::max(stage, ring.front().first);
        held -= ring.front().second;
        ring.pop_front();
      }
      stage = std::max({stage, now, disk[i]}) + cost(Id::kStage, b);
    }
    double time = cost(Id::kH2D, s.pull_bytes);
    pull = std::max({pull, now, b ? stage : 0., disk[i]}) + time;
    if (auto bus = t.bus(Id::kHostDdr); bus && bus->bps > 0) {
      host = std::max(host, now) + (b + double(s.pull_bytes)) * 1000. / bus->bps;
      pull = std::max(pull, host);
    }
    if (b) {
      held += b;
      ring.emplace_back(pull, b);
    }
    done[i] = pull;
    busy[i] = time;
  };
  for (int i = 0; i < depth; i++) issue(i, 0);
  if (depth && c.merge_initial_pulls) done[0] = pull;
  double rate = t.uncontended_bps(Id::kH2D) / 1000.;
  for (int i = 0; i < n; i++) {
    if (!depth) issue(i, clock);
    auto& s = steps[i];
    double start = std::max(clock, done[i]);
    r.step_start_ms.push_back(start);
    r.step_stall_ms.push_back(start - clock);
    r.exposed_stall_ms += start - clock;
    if (depth) issue(i + depth, start);
    if (i > 0)
      r.return_backlog_bytes = std::max(
          0., r.return_backlog_bytes - std::max(0., s.compute_ms - (i + depth < n ? busy[i + depth] : 0)) * rate);
    clock = start + s.compute_ms;
    r.compute_ms += s.compute_ms;
    r.step_end_ms.push_back(clock);
    r.return_backlog_bytes += double(s.release_bytes);
    if (s.writeback_bytes) write = std::max(write, clock) + cost(Id::kD2H, s.writeback_bytes);
  }
  if (r.return_backlog_bytes > 0) r.exposed_return_ms = rate > 0 ? r.return_backlog_bytes / rate : INFINITY;
  r.total_ms = std::max(clock + r.exposed_return_ms, write);
  r.finishes = std::isfinite(r.total_ms);
  r.lower_bound_ms = std::max(r.compute_ms, std::max(r.channel_busy_ms[0], r.channel_busy_ms[1]));
  return r;
}
double compute_ms(double f, double rate, double a, double att, double b, double bw, double launch) {
  return launch + std::max(b / bw, f / rate + a / att);
}
double transfer_ms(double pull, double link, double stage, double copy) {
  return std::max(pull / link, stage > 0 ? stage / copy : 0);
}
double execution_ms(double compute, double io, double overlap) {
  return compute + std::max(0., io - compute * overlap);
}
uint64_t displaced_bytes(uint64_t a, uint64_t b, uint64_t cap) {
  return cap ? std::min(a, b - std::min(b, cap - std::min(a, cap))) : 0;
}
double gain_ms(std::span<const int> pulls, int depth, std::span<const double> waits, double pull, int passes,
               double migration) {
  double saved = 0;
  int last = -1;
  for (auto i : pulls) {
    int at = i < depth ? 0 : i;
    if (at != last && size_t(at) < waits.size()) saved += std::min(waits[at], pull);
    last = at;
  }
  return saved * passes - migration;
}
int cover(const double* prefix, int n, double target) {
  int i = int(std::lower_bound(prefix, prefix + n + 1, target) - prefix);
  if (i > n) return n;
  if (prefix[i] > target) --i;
  while (i > 0 && prefix[i] == prefix[i - 1]) --i;
  return i;
}
}  // namespace flyx::plan::formula
