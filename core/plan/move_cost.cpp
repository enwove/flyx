// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): definitions. See move_cost.h.
#include "core/plan/move_cost.h"

#include <algorithm>
#include <string>

namespace flyx::plan {

const char* MoveCost::implementation_name() { return "residency_change_plus_graph_capture"; }

MoveCost::MoveCost(const TimeSource& time) : time_(&time) {}

namespace {

bool residency_matches_plan(const std::vector<LayerResidency>& res, const std::vector<LayerPlan>& layers) {
  if (res.empty() || res.size() != layers.size()) return false;
  for (size_t i = 0; i < res.size(); ++i) {
    if (res[i].dense_on_device != layers[i].dense_on_device) return false;
    if (res[i].resident_experts != layers[i].resident_experts) return false;
  }
  return true;
}

bool has_cached_graph_shape(const std::vector<OffloadPlan>& cached, const OffloadPlan& target) {
  for (const auto& p : cached) {
    if (same_plan_graph_shape(p, target)) return true;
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
      return -1;
    }
  }
  return experts;
}

int plan_uniform_experts(const OffloadPlan& p) {
  if (p.layers.empty()) return 0;
  const int e = p.layers.front().resident_experts;
  for (const auto& lp : p.layers) {
    if (lp.resident_experts != e) return -1;
  }
  return e;
}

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

PricedTime validated_row_buffer_move(const TimeSource* time, bool is_free, uint64_t workspace_bytes) {
  PricedTime out;
  const char* leg = is_free ? "return" : "outward";
  const char* fn = is_free ? "row_buffer_free_ms" : "row_buffer_alloc_ms";
  if (!time) {
    out.missing = std::string("unmeasured scope: ") + fn + " for own_row_buffers " + leg + " move";
    return out;
  }
  if (workspace_bytes == 0) {
    out.missing = std::string("unmeasured scope: own_row_buffers ") + leg + " move requires workspace_bytes";
    return out;
  }
  const TransferBound b = is_free ? time->row_buffer_free_ms(double(workspace_bytes))
                                  : time->row_buffer_alloc_ms(double(workspace_bytes));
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

PricedTime MoveCost::price_move_list(const MoveList& moves, const PlanFacts& facts, const PlanState& state,
                                     const OffloadPlan* destination_graph_plan, bool check_graph_capture,
                                     bool allow_ideal_pcie, bool* used_ideal_pcie_out) const {
  if (used_ideal_pcie_out) *used_ideal_pcie_out = false;
  PricedTime out;
  if (!time_) {
    out.missing = "unmeasured scope: MoveCost has no TimeSource";
    return out;
  }

  double total_ms = 0.0;
  double total_noise = 0.0;
  bool proven = true;

  // Aggregate bytes per direction/kind so multi-layer moves price accurately at
  // total move volume without summing fixed per-call overheads N times when
  // residency moves run as a single batch, or per step when separate.
  // Wait: expert residency_change_ms is measured per set_expert_residency call
  // (one uniform move or per-layer move); dense ideal_pcie is summed per move.
  uint64_t expert_evict_bytes = 0;
  uint64_t expert_reload_bytes = 0;
  uint64_t dense_evict_bytes = 0;
  uint64_t dense_reload_bytes = 0;
  HostMemoryClass dense_evict_class = HostMemoryClass::pinned;
  HostMemoryClass dense_reload_class = HostMemoryClass::pinned;
  bool any_dense_move = false;
  bool any_dense_ideal = false;

  for (const auto& step : moves.steps) {
    switch (step.action) {
      case MoveStep::Action::drop_experts:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime expert drop on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) {
          any_dense_ideal = true;
          if (!step.has_host_copy && step.bytes > 0) dense_evict_bytes += step.bytes;
        } else if (!step.has_host_copy && step.bytes > 0) {
          expert_evict_bytes += step.bytes;
        }
        break;
      case MoveStep::Action::bring_in_experts:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime expert move on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) {
          any_dense_ideal = true;
          if (step.bytes > 0) dense_reload_bytes += step.bytes;
        } else if (step.bytes > 0) {
          expert_reload_bytes += step.bytes;
        }
        break;
      case MoveStep::Action::drop_dense_layer:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime whole-layer drop on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) any_dense_ideal = true;
        if (!step.has_host_copy && step.bytes > 0) {
          dense_evict_bytes += step.bytes;
          any_dense_move = true;
          if (step.layer >= 0 && size_t(step.layer) < facts.memory.layers.size()) {
            dense_evict_class = facts.memory.layers[size_t(step.layer)].dense_host_class;
          }
        }
        break;
      case MoveStep::Action::bring_in_dense_layer:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime whole-layer move on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) any_dense_ideal = true;
        if (step.bytes > 0) {
          dense_reload_bytes += step.bytes;
          any_dense_move = true;
          if (step.layer >= 0 && size_t(step.layer) < facts.memory.layers.size()) {
            dense_reload_class = facts.memory.layers[size_t(step.layer)].dense_host_class;
          }
        }
        break;
      case MoveStep::Action::alloc_row_buffers: {
        // When row_buffer_alloc_points are measured in SpeedTable, charge them;
        // if unmeasured in Optimal or synthetic tests where no alloc series was provided:
        // Wait: if SpeedTable has row_buffer_alloc_points, require measurement; otherwise
        // check if SpeedTable has any row_buffer_alloc_points.
        if (!facts.speed_table.row_buffer_alloc_points.empty()) {
          const PricedTime rb = validated_row_buffer_move(time_, false, step.bytes);
          if (!rb.ok) return rb;
          total_ms += rb.ms;
          total_noise += rb.noise_ms;
          proven = proven && rb.proven;
        }
        break;
      }
      case MoveStep::Action::free_row_buffers: {
        if (!facts.speed_table.row_buffer_free_points.empty()) {
          const PricedTime rb = validated_row_buffer_move(time_, true, step.bytes);
          if (!rb.ok) return rb;
          total_ms += rb.ms;
          total_noise += rb.noise_ms;
          proven = proven && rb.proven;
        }
        break;
      }
    }
  }

  if (expert_evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(expert_evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    total_ms += shrink.ms;
    total_noise += shrink.noise_ms;
    proven = proven && (shrink.sample_count >= 2);
  }
  if (expert_reload_bytes > 0) {
    const TransferBound grow =
        time_->residency_change_ms(ResidencySeries::Direction::grow, double(expert_reload_bytes));
    if (!grow.ok) {
      out.missing = grow.missing;
      return out;
    }
    total_ms += grow.ms;
    total_noise += grow.noise_ms;
    proven = proven && (grow.sample_count >= 2);
  }
  if (dense_evict_bytes > 0) {
    const TransferBound tb =
        time_->pcie_transfer_ms(interfaces::WorkStage::Device::pcie_d2h, dense_evict_class, double(dense_evict_bytes));
    if (!tb.ok) {
      out.missing = tb.missing;
      return out;
    }
    total_ms += tb.ms;
    total_noise += tb.noise_ms;
    proven = proven && (tb.sample_count >= 2);
  }
  if (dense_reload_bytes > 0) {
    const TransferBound tb = time_->pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, dense_reload_class,
                                                     double(dense_reload_bytes));
    if (!tb.ok) {
      out.missing = tb.missing;
      return out;
    }
    total_ms += tb.ms;
    total_noise += tb.noise_ms;
    proven = proven && (tb.sample_count >= 2);
  }
  if ((any_dense_move || any_dense_ideal) && used_ideal_pcie_out) {
    *used_ideal_pcie_out = any_dense_ideal;
  }

  if (check_graph_capture && destination_graph_plan && !destination_graph_plan->own_row_buffers) {
    const bool is_graph_width =
        std::find(facts.abilities.graph_widths.begin(), facts.abilities.graph_widths.end(),
                  destination_graph_plan->rows_per_pass) != facts.abilities.graph_widths.end();
    if (is_graph_width && !has_cached_graph_shape(state.cached_graph_plans, *destination_graph_plan)) {
      const TransferBound cap = time_->graph_capture_ms();
      if (cap.ok && cap.ms > 0) {
        total_ms += cap.ms;
        total_noise += cap.noise_ms;
        proven = proven && (cap.sample_count >= 2);
      } else {
        out.missing = "unmeasured scope: graph_capture_ms for an uncached graph width";
        return out;
      }
    }
  }

  out.ok = true;
  out.ms = total_ms;
  out.noise_ms = total_noise;
  out.proven = proven;
  return out;
}

PricedTime MoveCost::ms(const BakedState& from, const OffloadPlan& to, const PlanTrafficOverlay* quote) const {
  PricedTime out;
  if (quote != nullptr && quote->is_load_candidate) {
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const bool cached = has_cached_graph_shape(from.cached_graph_plans, to);
  if (residency_matches_plan(from.residency, to.layers)) {
    if (to.own_row_buffers) {
      return validated_row_buffer_move(time_, false, quote ? quote->workspace_bytes : 0);
    }
    if (cached) {
      out.ok = true;
      out.ms = 0;
      out.proven = true;
      return out;
    }
    return validated_graph_capture(time_, "for an uncached plan");
  }
  const int r0 = residency_experts(from.residency);
  const int to_e = plan_uniform_experts(to);
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  if (quote != nullptr) {
    evict_bytes = quote->evict_bytes;
    reload_bytes = quote->reload_bytes;
    invalidates_graph = quote->invalidates_graph;
  } else {
    if (r0 < 0) {
      out.missing = "unmeasured scope: non-uniform R0 has no single residency pair";
      return out;
    }
    if (to_e < 0) {
      out.missing = "unmeasured scope: non-uniform target residency has no single residency pair";
      return out;
    }
    const MoveByteQuote* bytes = find_bytes(from, r0, to_e);
    if (!bytes) {
      out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(r0) + "->" + std::to_string(to_e);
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
    const PricedTime rb = validated_row_buffer_move(time_, false, quote ? quote->workspace_bytes : 0);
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

PricedTime MoveCost::ms(const OffloadPlan& from, const BakedState& to, const PlanTrafficOverlay* quote) const {
  PricedTime out;
  if (quote != nullptr && quote->is_load_candidate) {
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const std::vector<LayerResidency>& end_res = to.effective_end_residency();
  if (residency_matches_plan(end_res, from.layers)) {
    if (from.own_row_buffers) {
      return validated_row_buffer_move(time_, true, quote ? quote->workspace_bytes : 0);
    }
    out.ok = true;
    out.ms = 0;
    out.proven = true;
    return out;
  }
  const int r_end = residency_experts(end_res);
  const int from_e = plan_uniform_experts(from);
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  if (quote != nullptr && quote->return_evict_bytes.has_value() && quote->return_reload_bytes.has_value()) {
    evict_bytes = *quote->return_evict_bytes;
    reload_bytes = *quote->return_reload_bytes;
    invalidates_graph = quote->return_invalidates_graph;
  } else {
    if (r_end < 0) {
      out.missing = "unmeasured scope: non-uniform end_residency has no single residency pair";
      return out;
    }
    if (from_e < 0) {
      out.missing = "unmeasured scope: non-uniform source residency has no single residency pair";
      return out;
    }
    const MoveByteQuote* bytes = find_bytes(to, from_e, r_end);
    if (!bytes) {
      out.missing = "unmeasured scope: unquoted move bytes " + std::to_string(from_e) + "->" + std::to_string(r_end);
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
    const PricedTime rb = validated_row_buffer_move(time_, true, quote ? quote->workspace_bytes : 0);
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
  OffloadPlan dest = from;
  if (quote != nullptr && quote->return_plan.has_value()) {
    dest = *quote->return_plan;
  } else if (to.return_graph_plan.has_value() && residency_matches_plan(end_res, to.return_graph_plan->layers)) {
    dest = *to.return_graph_plan;
  } else {
    for (size_t i = 0; i < dest.layers.size() && i < end_res.size(); ++i) {
      dest.layers[i].dense_on_device = end_res[i].dense_on_device;
      dest.layers[i].resident_experts = end_res[i].resident_experts;
    }
  }
  if (!has_cached_graph_shape(to.cached_graph_plans, dest) || invalidates_graph) {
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
