// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): definitions. See move_cost.h.
#include "core/plan/move_cost.h"

#include <string>

namespace flyx::plan {

const char* MoveCost::implementation_name() { return "residency_change_plus_graph_capture"; }

MoveCost::MoveCost(const TimeSource& time, double graph_capture_ms)
    : time_(&time), graph_capture_ms_(graph_capture_ms) {}

namespace {

bool same_residency(const BakedState& baked, int experts_per_layer) {
  if (baked.residency.empty()) return false;
  for (const auto& r : baked.residency) {
    if (r.resident_experts != experts_per_layer) return false;
  }
  return true;
}

const MoveByteQuote* find_bytes(const BakedState& baked, int from_experts, int to_experts) {
  for (const auto& q : baked.move_bytes) {
    if (q.from_experts == from_experts && q.to_experts == to_experts) return &q;
  }
  return nullptr;
}

int baked_experts(const BakedState& baked) {
  int experts = -1;
  for (const auto& r : baked.residency) {
    if (experts < 0) {
      experts = r.resident_experts;
    } else if (experts != r.resident_experts) {
      return -1;  // non-uniform R0: no single count names the pair
    }
  }
  return experts;
}

}  // namespace

PricedTime MoveCost::ms(const BakedState& from, const OffloadPlan& to) const {
  PricedTime out;
  const bool cached = has_cached_graph(from, to);
  if (same_residency(from, to.experts_per_layer)) {
    // A -> A moves nothing; a plan without a cached graph pays one capture.
    if (cached) {
      out.ok = true;
      out.ms = 0;
      out.proven = true;
      return out;
    }
    if (!(graph_capture_ms_ > 0)) {
      out.missing = "unmeasured scope: graph_capture_ms for an uncached plan";
      return out;
    }
    out.ok = true;
    out.ms = graph_capture_ms_;
    out.proven = true;
    return out;
  }
  const int r0 = baked_experts(from);
  if (r0 < 0) {
    out.missing = "unmeasured scope: non-uniform R0 has no single residency pair";
    return out;
  }
  const MoveByteQuote* bytes = find_bytes(from, r0, to.experts_per_layer);
  if (!bytes) {
    out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(r0) + "->" +
                  std::to_string(to.experts_per_layer);
    return out;
  }
  double ms = 0;
  // The quote already encodes directionality: evict (device to host) and
  // reload (host to device); the idle direction carries zero bytes.
  if (bytes->evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(bytes->evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
  }
  if (bytes->reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(bytes->reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
  }
  if (!cached || bytes->invalidates_graph) {
    if (!(graph_capture_ms_ > 0)) {
      out.missing = "unmeasured scope: graph_capture_ms for a graph-invalidating move";
      return out;
    }
    ms += graph_capture_ms_;
  }
  out.ok = true;
  out.ms = ms;
  out.proven = true;
  return out;
}

PricedTime MoveCost::ms(const OffloadPlan& from, const BakedState& to) const {
  // The return leg: same price as the outward leg over the reversed pair.
  // (Evict/reload bytes are directional in the quote; the reverse pair is
  // quoted separately because host-copy presence differs per direction.)
  PricedTime out;
  const bool cached = has_cached_graph(to, from);
  if (same_residency(to, from.experts_per_layer)) {
    if (cached) {
      out.ok = true;
      out.ms = 0;
      out.proven = true;
      return out;
    }
    if (!(graph_capture_ms_ > 0)) {
      out.missing = "unmeasured scope: graph_capture_ms for an uncached plan";
      return out;
    }
    out.ok = true;
    out.ms = graph_capture_ms_;
    out.proven = true;
    return out;
  }
  const int r0 = baked_experts(to);
  if (r0 < 0) {
    out.missing = "unmeasured scope: non-uniform R0 has no single residency pair";
    return out;
  }
  const MoveByteQuote* bytes = find_bytes(to, from.experts_per_layer, r0);
  if (!bytes) {
    out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(from.experts_per_layer) + "->" +
                  std::to_string(r0);
    return out;
  }
  double ms = 0;
  if (bytes->evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(bytes->evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
  }
  if (bytes->reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(bytes->reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
  }
  if (!cached || bytes->invalidates_graph) {
    if (!(graph_capture_ms_ > 0)) {
      out.missing = "unmeasured scope: graph_capture_ms for a graph-invalidating move";
      return out;
    }
    ms += graph_capture_ms_;
  }
  out.ok = true;
  out.ms = ms;
  out.proven = true;
  return out;
}

}  // namespace flyx::plan
