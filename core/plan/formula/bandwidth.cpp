// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/bandwidth.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace flyx::plan::formula {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// A shared capacity: one link's own ceiling, or one bus.
struct Resource {
  double left = kInf;  // capacity not yet handed out
  double cap = kInf;
  int open = 0;        // unfrozen transfers crossing it
};

// Full: what is left is a rounding error of what there was.
bool full(const Resource& r) { return std::isfinite(r.cap) && r.left <= r.cap * 1e-12; }

}  // namespace

std::vector<double> allocate_bandwidth(const HardwareTopology& topo, const std::vector<ActiveTransfer>& active) {
  const size_t n = active.size();
  std::vector<double> rate(n, 0.0);
  if (n == 0) return rate;

  // Resources: links first (in topology order), then buses (in topology order).
  const size_t nl = topo.links.size();
  std::vector<Resource> res(nl + topo.buses.size());
  for (size_t i = 0; i < nl; ++i) {
    const double bw = topo.links[i].bandwidth_bps;
    res[i].cap = res[i].left = std::isnan(bw) ? kInf : bw;
  }
  for (size_t b = 0; b < topo.buses.size(); ++b) {
    const double bw = topo.buses[b].bandwidth_bps;
    res[nl + b].cap = res[nl + b].left = std::isnan(bw) ? kInf : bw;
  }
  std::vector<std::vector<size_t>> uses(n);  // resource indices per transfer
  std::vector<double> demand(n, kInf);
  std::vector<char> frozen(n, 0);
  for (size_t f = 0; f < n; ++f) {
    const ActiveTransfer& t = active[f];
    if (t.demand_bps > 0.0) demand[f] = t.demand_bps;
    size_t li = nl;
    for (size_t i = 0; i < nl; ++i)
      if (topo.links[i].id == t.link) {
        li = i;
        break;
      }
    if (li == nl) {
      frozen[f] = 1;
      continue;
    }
    uses[f].push_back(li);
    const BusMask mask = topo.links[li].bus_mask;
    for (size_t b = 0; b < topo.buses.size(); ++b)
      if (topo.buses[b].id < 32 && ((mask >> topo.buses[b].id) & 1u)) uses[f].push_back(nl + b);
    for (size_t r : uses[f])
      if (!(res[r].cap > 0.0)) frozen[f] = 1;  // a path that moves nothing
    if (!frozen[f])
      for (size_t r : uses[f]) ++res[r].open;
  }

  for (;;) {
    // The common raise every unfrozen transfer can take: the least, over the resources they cross, of an equal share
    // of what is left, and over the transfers, of what each still wants.
    double step = kInf;
    bool any = false;
    for (size_t f = 0; f < n; ++f) {
      if (frozen[f]) continue;
      any = true;
      step = std::min(step, demand[f] - rate[f]);
    }
    if (!any) break;
    for (const Resource& r : res)
      if (r.open > 0 && std::isfinite(r.left)) step = std::min(step, r.left / r.open);
    if (!std::isfinite(step)) {
      // Nothing limits the rest.
      for (size_t f = 0; f < n; ++f)
        if (!frozen[f]) rate[f] = kInf;
      break;
    }
    step = std::max(step, 0.0);
    for (size_t f = 0; f < n; ++f)
      if (!frozen[f]) rate[f] += step;
    for (Resource& r : res)
      if (r.open > 0 && std::isfinite(r.left)) r.left = std::max(0.0, r.left - step * r.open);
    // Freeze the transfers that have their demand or cross a full resource; at least one freezes each round.
    for (size_t f = 0; f < n; ++f) {
      if (frozen[f]) continue;
      bool stop = std::isfinite(demand[f]) && rate[f] >= demand[f] * (1.0 - 1e-12);
      for (size_t r : uses[f]) stop = stop || full(res[r]);
      if (!stop) continue;
      frozen[f] = 1;
      if (std::isfinite(demand[f]) && rate[f] > demand[f]) rate[f] = demand[f];
      for (size_t r : uses[f]) --res[r].open;
    }
  }
  return rate;
}

}  // namespace flyx::plan::formula
