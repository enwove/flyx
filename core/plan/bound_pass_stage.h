// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass on the bound decode layout where that layout keeps expert groups in pageable host RAM: the pass
// stages, layer by layer, only the groups its rows route to (the backend's pageable expert stage, as the decode rounds
// do), each layer waiting for its router's ids before its copies.  The prompt's own layout streams every pageable group
// through its arena instead, and publishes twice (its layout, then the decode layout back); a session the bound layout
// was not walked for publishes once first, its own K/V and state objects onto it.  The choice is priced here,
// pure: the copies at one rate on both sides (a pageable group goes through pinned bounce memory either way), the
// routed side with a wait a layer, the other with its two publishes.  The compute is the same on both (the bound
// layout's GEMMs read the bytes the solved layout's would); what it leaves out is the overlap the streamed copies get
// beside the compute, which a short prompt's pass, the only one a bound layout takes, has little of.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <span>

namespace flyx::plan {

// One expert group the bound layout keeps in pageable host RAM: its layer, its bytes, the share of the layer's routed
// pairs its experts take (the expert heat's), and the layer's routed experts a row (<= 0: unknown, priced as routed).
struct PageableGroupRoute {
  int layer = -1;
  uint64_t bytes = 0;
  double share = 0.0;
  int top_k = 0;
};

struct BoundPassStagePrice {
  uint64_t all_bytes = 0;      // every pageable group: what the prompt's own layout streams
  double routed_bytes = 0.0;   // the bytes of the groups a pass of `rows` rows is expected to route to
  int layers = 0;              // the layers holding a pageable group: a wait for the router each
  double routed_ms = 0.0;      // the bound pass: its waits, the routed groups' copies and a joining publish
  double own_layout_ms = 0.0;  // the prompt's own layout: every group's copies and its two publishes
  bool pays() const { return layers > 0 && routed_ms < own_layout_ms; }
};

// The chance that a pass of `rows` rows routes a pair to a group taking `share` of its layer's pairs with `top_k`
// distinct experts a row: a row reaches it with probability min(1, top_k * share), rows independently.
inline double group_touch_probability(double share, int top_k, int rows) {
  if (rows <= 0) return 0.0;
  if (top_k <= 0) return 1.0;
  const double p_row = std::clamp(double(top_k) * std::max(share, 0.0), 0.0, 1.0);
  return 1.0 - std::pow(1.0 - p_row, double(rows));
}

// `copy_bytes_per_ms`: pageable host memory to the device; `wait_ms`: a layer's wait for its router (the ids back to
// the host and the launches after it); `publish_ms`: what a publish costs past its copies (exec::PublishOverhead);
// `bound_publishes`: the publishes the bound side pays first (one where the session's objects join the layout).
inline BoundPassStagePrice price_bound_pass_stage(std::span<const PageableGroupRoute> groups, int rows,
                                                  double copy_bytes_per_ms, double wait_ms, double publish_ms,
                                                  int bound_publishes = 0) {
  BoundPassStagePrice p;
  if (groups.empty() || rows <= 0 || !(copy_bytes_per_ms > 0.0)) return p;
  std::set<int> layers;
  for (const PageableGroupRoute& g : groups) {
    p.all_bytes += g.bytes;
    p.routed_bytes += group_touch_probability(g.share, g.top_k, rows) * double(g.bytes);
    layers.insert(g.layer);
  }
  p.layers = int(layers.size());
  p.routed_ms = double(p.layers) * std::max(wait_ms, 0.0) + p.routed_bytes / copy_bytes_per_ms +
                double(std::max(bound_publishes, 0)) * std::max(publish_ms, 0.0);
  p.own_layout_ms = double(p.all_bytes) / copy_bytes_per_ms + 2.0 * std::max(publish_ms, 0.0);
  return p;
}

}  // namespace flyx::plan
