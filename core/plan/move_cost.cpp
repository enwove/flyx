// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): definitions. See move_cost.h.
#include "core/plan/move_cost.h"

#include <string>

namespace flyx::plan {

const char* MoveCost::implementation_name() { return "residency_change_plus_graph_capture"; }

MoveCost::MoveCost(const TimeSource& time) : time_(&time) {}

namespace {

bool same_residency_vec(const std::vector<LayerResidency>& res, int experts_per_layer) {
  if (res.empty()) return false;
  for (const auto& r : res) {
    if (r.resident_experts != experts_per_layer) return false;
  }
  return true;
}

bool same_residency(const BakedState& baked, int experts_per_layer) {
  return same_residency_vec(baked.residency, experts_per_layer);
}

bool any_cached_graph_at_residency(const BakedState& baked, int experts_per_layer) {
  for (const auto& p : baked.cached_graph_plans) {
    if (p.experts_per_layer == experts_per_layer) return true;
  }
  return false;
}

const MoveByteQuote* find_bytes(const BakedState& baked, int from_experts, int to_experts) {
  for (const auto& q : baked.move_bytes) {
    if (q.from_experts == from_experts && q.to_experts == to_experts) return &q;
  }
  return nullptr;
}

int residency_experts(const std::vector<LayerResidency>& res) {
  int experts = -1;
  for (const auto& r : res) {
    if (experts < 0) {
      experts = r.resident_experts;
    } else if (experts != r.resident_experts) {
      return -1;  // non-uniform residency: no single count names the pair
    }
  }
  return experts;
}

int baked_experts(const BakedState& baked) { return residency_experts(baked.residency); }

PricedTime validated_graph_capture(const TimeSource* time, const char* context_reason) {
  PricedTime out;
  if (!time) {
    out.missing = std::string("unmeasured scope: graph_capture_ms ") + context_reason;
    return out;
  }
  const TransferBound cap = time->graph_capture_ms();
  if (!cap.ok || !(cap.ms > 0)) {
    out.missing = std::string("unmeasured scope: graph_capture_ms ") + context_reason;
    return out;
  }
  out.ok = true;
  out.ms = cap.ms;
  out.proven = cap.sample_count >= 2;
  return out;
}

}  // namespace

PricedTime MoveCost::ms(const BakedState& from, const OffloadPlan& to) const {
  PricedTime out;
  const bool cached = has_cached_graph(from, to);
  if (same_residency(from, to.experts_per_layer)) {
    // A -> A moves nothing; an uncached destination plan pays graph capture once.
    if (cached) {
      out.ok = true;
      out.ms = 0;
      out.proven = true;
      return out;
    }
    return validated_graph_capture(time_, "for an uncached plan");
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
  bool proven = true;
  if (bytes->evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(bytes->evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
    proven = proven && (shrink.sample_count >= 2);
  }
  if (bytes->reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(bytes->reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
    proven = proven && (grow.sample_count >= 2);
  }
  if (!cached || bytes->invalidates_graph) {
    const PricedTime cap = validated_graph_capture(
        time_, bytes->invalidates_graph ? "for a graph-invalidating move" : "for an uncached plan");
    if (!cap.ok) return cap;
    ms += cap.ms;
    proven = proven && cap.proven;
  }
  out.ok = true;
  out.ms = ms;
  out.proven = proven;
  return out;
}

PricedTime MoveCost::ms(const OffloadPlan& from, const BakedState& to) const {
  PricedTime out;
  const std::vector<LayerResidency>& end_res = to.effective_end_residency();
  // Return leg to end_residency (R0 by default): if `from` already has its
  // residency, nothing moves and outward leg accounted for graph capture.
  if (same_residency_vec(end_res, from.experts_per_layer)) {
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const int r_end = residency_experts(end_res);
  if (r_end < 0) {
    out.missing = "unmeasured scope: non-uniform end_residency has no single residency pair";
    return out;
  }
  const MoveByteQuote* bytes = find_bytes(to, from.experts_per_layer, r_end);
  if (!bytes) {
    out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(from.experts_per_layer) + "->" +
                  std::to_string(r_end);
    return out;
  }
  double ms = 0;
  bool proven = true;
  if (bytes->evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(bytes->evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
    proven = proven && (shrink.sample_count >= 2);
  }
  if (bytes->reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(bytes->reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
    proven = proven && (grow.sample_count >= 2);
  }
  // Check destination (end_residency) cache state or invalidation, never the departing plan's cache.
  if (!any_cached_graph_at_residency(to, r_end) || bytes->invalidates_graph) {
    const PricedTime cap = validated_graph_capture(
        time_, bytes->invalidates_graph ? "for a graph-invalidating move" : "for an uncached end_residency return");
    if (!cap.ok) return cap;
    ms += cap.ms;
    proven = proven && cap.proven;
  }
  out.ok = true;
  out.ms = ms;
  out.proven = proven;
  return out;
}

}  // namespace flyx::plan
