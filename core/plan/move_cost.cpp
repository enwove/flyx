// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): definitions. See move_cost.h.
#include "core/plan/move_cost.h"

#include <string>

#include "core/plan/candidate_source.h"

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

// Match the actual destination graph (experts_per_layer, rows_per_pass,
// cold_path, order), NEVER any cached graph with the same experts_per_layer.
bool has_cached_graph_shape(const BakedState& baked, const OffloadPlan& target) {
  for (const auto& p : baked.cached_graph_plans) {
    if (p.experts_per_layer == target.experts_per_layer && p.rows_per_pass == target.rows_per_pass &&
        p.cold_path == target.cold_path && p.order == target.order) {
      return true;
    }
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
  out.noise_ms = cap.noise_ms;
  out.proven = cap.sample_count >= 2;
  return out;
}

PricedTime validated_row_buffer_move(const TimeSource* time, bool is_free, const QuotedCandidate* quote) {
  PricedTime out;
  const char* leg = is_free ? "return" : "outward";
  const char* fn = is_free ? "row_buffer_free_ms" : "row_buffer_alloc_ms";
  if (!time) {
    out.missing = std::string("unmeasured scope: ") + fn + " for own_row_buffers " + leg + " move";
    return out;
  }
  if (!quote || quote->workspace_bytes == 0) {
    out.missing = std::string("unmeasured scope: own_row_buffers ") + leg + " move requires quoted workspace_bytes";
    return out;
  }
  const TransferBound b = is_free ? time->row_buffer_free_ms(double(quote->workspace_bytes))
                                  : time->row_buffer_alloc_ms(double(quote->workspace_bytes));
  if (!b.ok) {
    out.missing = b.missing;
    return out;
  }
  out.ok = true;
  out.ms = b.ms;
  out.noise_ms = b.noise_ms;
  out.proven = b.sample_count >= 2;
  return out;
}

}  // namespace

PricedTime MoveCost::ms(const BakedState& from, const OffloadPlan& to, const QuotedCandidate* quote) const {
  PricedTime out;
  if (quote != nullptr && quote->is_load_candidate) {
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const bool cached = has_cached_graph_shape(from, to);
  if (same_residency(from, to.experts_per_layer)) {
    if (to.own_row_buffers) {
      // Temporary own_row_buffers prefill plans (flyx_program::temporary = 1) allocate
      // their own device row buffers and never capture a CUDA round graph.
      return validated_row_buffer_move(time_, false, quote);
    }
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
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  if (quote != nullptr) {
    evict_bytes = quote->evict_bytes;
    reload_bytes = quote->reload_bytes;
    invalidates_graph = quote->invalidates_graph;
  } else {
    const MoveByteQuote* bytes = find_bytes(from, r0, to.experts_per_layer);
    if (!bytes) {
      out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(r0) + "->" +
                    std::to_string(to.experts_per_layer);
      return out;
    }
    evict_bytes = bytes->evict_bytes;
    reload_bytes = bytes->reload_bytes;
    invalidates_graph = bytes->invalidates_graph;
  }
  double ms = 0;
  double noise_ms = 0;
  bool proven = true;
  if (evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
    noise_ms += shrink.noise_ms;
    proven = proven && (shrink.sample_count >= 2);
  }
  if (reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
    noise_ms += grow.noise_ms;
    proven = proven && (grow.sample_count >= 2);
  }
  if (to.own_row_buffers) {
    // Temporary prefill plans allocate own_row_buffers and never capture a CUDA round graph.
    const PricedTime rb = validated_row_buffer_move(time_, false, quote);
    if (!rb.ok) return rb;
    ms += rb.ms;
    noise_ms += rb.noise_ms;
    proven = proven && rb.proven;
  } else if (!cached || invalidates_graph) {
    const PricedTime cap = validated_graph_capture(
        time_, invalidates_graph ? "for a graph-invalidating move" : "for an uncached plan");
    if (!cap.ok) return cap;
    ms += cap.ms;
    noise_ms += cap.noise_ms;
    proven = proven && cap.proven;
  }
  out.ok = true;
  out.ms = ms;
  out.noise_ms = noise_ms;
  out.proven = proven;
  return out;
}

PricedTime MoveCost::ms(const OffloadPlan& from, const BakedState& to, const QuotedCandidate* quote) const {
  PricedTime out;
  if (quote != nullptr && quote->is_load_candidate) {
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const std::vector<LayerResidency>& end_res = to.effective_end_residency();
  // Return leg to end_residency (R0 by default): if `from` already has its
  // residency, nothing moves except freeing temporary own_row_buffers when used.
  if (same_residency_vec(end_res, from.experts_per_layer)) {
    if (from.own_row_buffers) {
      return validated_row_buffer_move(time_, true, quote);
    }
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
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  if (quote != nullptr && quote->return_evict_bytes.has_value() && quote->return_reload_bytes.has_value()) {
    evict_bytes = *quote->return_evict_bytes;
    reload_bytes = *quote->return_reload_bytes;
    invalidates_graph = quote->return_invalidates_graph;
  } else {
    const MoveByteQuote* bytes = find_bytes(to, from.experts_per_layer, r_end);
    if (!bytes) {
      out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(from.experts_per_layer) + "->" +
                    std::to_string(r_end);
      return out;
    }
    evict_bytes = bytes->evict_bytes;
    reload_bytes = bytes->reload_bytes;
    invalidates_graph = bytes->invalidates_graph;
  }
  double ms = 0;
  double noise_ms = 0;
  bool proven = true;
  if (from.own_row_buffers) {
    const PricedTime rb = validated_row_buffer_move(time_, true, quote);
    if (!rb.ok) return rb;
    ms += rb.ms;
    noise_ms += rb.noise_ms;
    proven = proven && rb.proven;
  }
  if (evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    ms += shrink.ms;
    noise_ms += shrink.noise_ms;
    proven = proven && (shrink.sample_count >= 2);
  }
  if (reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    ms += grow.ms;
    noise_ms += grow.noise_ms;
    proven = proven && (grow.sample_count >= 2);
  }
  // Check the ACTUAL destination graph (experts_per_layer, rows_per_pass,
  // cold_path, order) at end_residency, never any cached graph with the same
  // experts_per_layer alone.
  OffloadPlan dest = from;
  if (quote != nullptr && quote->return_plan.has_value() && quote->return_plan->experts_per_layer == r_end) {
    dest = *quote->return_plan;
  } else if (to.return_graph_plan.has_value() && to.return_graph_plan->experts_per_layer == r_end) {
    dest = *to.return_graph_plan;
  }
  dest.experts_per_layer = r_end;
  if (!has_cached_graph_shape(to, dest) || invalidates_graph) {
    const PricedTime cap = validated_graph_capture(
        time_, invalidates_graph ? "for a graph-invalidating move" : "for an uncached end_residency return");
    if (!cap.ok) return cap;
    ms += cap.ms;
    noise_ms += cap.noise_ms;
    proven = proven && cap.proven;
  }
  out.ok = true;
  out.ms = ms;
  out.noise_ms = noise_ms;
  out.proven = proven;
  return out;
}

}  // namespace flyx::plan
