// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): definitions. See move_cost.h.
#include "core/plan/move_cost.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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

PricedTime validated_row_buffer_move(const TimeSource* time, bool is_free, uint64_t workspace_bytes, bool serving,
                                     TransferBound* bound_out = nullptr) {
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
  const TransferBound b = is_free ? time->row_buffer_free_ms(double(workspace_bytes), true, serving)
                                  : time->row_buffer_alloc_ms(double(workspace_bytes), true, serving);
  if (!b.ok) {
    out.missing = b.missing;
    return out;
  }
  if (bound_out) *bound_out = b;
  out.ok = true;
  out.ms = b.ms;
  out.noise_ms = b.noise_ms;
  out.proven = b.sample_count >= 2;
  return out;
}

// Trace-only accumulator behind MoveCostBreakdown. Built and touched only when a caller asks for a breakdown.
class BreakdownBuilder {
 public:
  // `bound` (when the line was priced from a measured lookup) names the sample; otherwise `sample` is the
  // fixed explanation ("host_copy_free", ...).
  void add(const char* kind, const char* action, const std::string& series, bool has_host_copy, uint64_t count,
           uint64_t bytes, uint64_t experts, double ms, const TransferBound* bound, double sample_bytes,
           const char* sample) {
    Entry* e = nullptr;
    for (auto& cand : entries_) {
      if (cand.part.kind == kind && cand.part.action == action && cand.part.series == series &&
          cand.part.has_host_copy == has_host_copy) {
        e = &cand;
        break;
      }
    }
    if (!e) {
      entries_.emplace_back();
      e = &entries_.back();
      e->part.kind = kind;
      e->part.action = action;
      e->part.series = series;
      e->part.has_host_copy = has_host_copy;
    }
    e->part.count += count;
    e->part.experts += experts;
    e->part.bytes += bytes;
    e->part.ms += ms;
    Sample rec;
    rec.bytes = double(bytes);
    rec.ms = ms;
    if (bound) {
      rec.category = bound->seg_tag == 3 && bound->rule_b_dropped ? 4 : bound->seg_tag;
      rec.text = transfer_sample_text(*bound, sample_bytes);
    } else {
      rec.category = 0;
      rec.text = sample;
    }
    e->samples.push_back(std::move(rec));
  }

  MoveCostBreakdown finish() {
    MoveCostBreakdown out;
    out.parts.reserve(entries_.size());
    for (auto& e : entries_) {
      e.part.gb_per_s = e.part.ms > 0 ? double(e.part.bytes) / (e.part.ms * 1e6) : 0.0;
      e.part.sample = summarize(e.samples);
      out.parts.push_back(std::move(e.part));
    }
    return out;
  }

 private:
  struct Sample {
    int category = 0;  // 0 fixed text, 1 exact, 2 rule(b), 3 rule(a), 4 rule(a) with rule(b) dropped
    double bytes = 0;
    double ms = 0;
    std::string text;
  };
  struct Entry {
    MoveCostPart part;
    std::vector<Sample> samples;
  };

  static std::string num(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
  }

  // Few distinct samples: list each with its count. Many: counts per kind of sample and the range read.
  static std::string summarize(const std::vector<Sample>& samples) {
    struct Distinct {
      std::string text;
      size_t count = 0;
      bool measured = false;  // a measured sample: its count is worth saying; fixed text ("host_copy_free") is not
    };
    std::vector<Distinct> distinct;
    for (const auto& s : samples) {
      auto it = std::find_if(distinct.begin(), distinct.end(), [&](const auto& d) { return d.text == s.text; });
      if (it == distinct.end()) {
        distinct.push_back({s.text, 1, s.category != 0});
      } else {
        ++it->count;
      }
    }
    if (distinct.size() <= 3) {
      std::string out;
      for (const auto& d : distinct) {
        if (!out.empty()) out += "; ";
        out += (d.measured && d.count > 1 ? std::to_string(d.count) + "x " : std::string()) + d.text;
      }
      return out;
    }
    static const char* const kNames[] = {"fixed", "exact", "rule(b)", "rule(a)", "rule(a) [rule(b) dropped]"};
    size_t counts[5] = {};
    double lo_bytes = samples.front().bytes, hi_bytes = lo_bytes, lo_ms = samples.front().ms, hi_ms = lo_ms;
    for (const auto& s : samples) {
      ++counts[s.category];
      lo_bytes = std::min(lo_bytes, s.bytes);
      hi_bytes = std::max(hi_bytes, s.bytes);
      lo_ms = std::min(lo_ms, s.ms);
      hi_ms = std::max(hi_ms, s.ms);
    }
    std::string out;
    for (int c = 0; c < 5; ++c) {
      if (counts[c] == 0) continue;
      if (!out.empty()) out += ", ";
      out += std::to_string(counts[c]) + " " + kNames[c];
    }
    return out + " over bytes [" + std::to_string(uint64_t(lo_bytes)) + " (" + num(lo_ms) + " ms), " +
           std::to_string(uint64_t(hi_bytes)) + " (" + num(hi_ms) + " ms)]";
  }

  std::vector<Entry> entries_;
};

const char* dense_item_kind(const PlanFacts& facts, int layer) {
  if (layer >= 0 && size_t(layer) < facts.memory.layers.size()) {
    switch (facts.memory.layers[size_t(layer)].kind) {
      case interfaces::LayerKind::embed: return "embed";
      case interfaces::LayerKind::head: return "head";
      case interfaces::LayerKind::transformer: break;
    }
  }
  return "dense_layer";
}

std::string pcie_series_name(bool grow, HostMemoryClass lane) {
  return std::string(grow ? "pcie_h2d/" : "pcie_d2h/") + (lane == HostMemoryClass::pinned ? "pinned" : "pageable");
}

}  // namespace

PricedTime MoveCost::price_move_list(const MoveList& moves, const PlanFacts& facts, const PlanState& state,
                                     const OffloadPlan* destination_graph_plan, bool check_graph_capture,
                                     bool allow_ideal_pcie, bool* used_ideal_pcie_out,
                                     MoveCostBreakdown* breakdown_out) const {
  if (used_ideal_pcie_out) *used_ideal_pcie_out = false;
  if (breakdown_out) breakdown_out->parts.clear();
  PricedTime out;
  if (!time_) {
    out.missing = "unmeasured scope: MoveCost has no TimeSource";
    return out;
  }

  double total_ms = 0.0;
  double total_noise = 0.0;
  bool proven = true;
  // A loan over the opened weights uses serving measurements. A hypothetical
  // layout that moves those weights uses the layout-independent measurements.
  const bool serving = std::none_of(moves.steps.begin(), moves.steps.end(), [](const MoveStep& step) {
    return step.ideal_pcie;
  }) && !facts.speed_table.serving_row_buffer_alloc_points.empty();

  // Report-only: nothing below touches `parts` unless the caller asked for a breakdown.
  BreakdownBuilder parts;
  const bool want_parts = breakdown_out != nullptr;
  auto delta_experts = [](const MoveStep& step) {
    return uint64_t(std::abs(step.to_experts - step.from_experts));
  };

  // The measured expert residency call batches its moves. Dense and ideal
  // PCIe moves use distinct transfers for the items in the move list.
  uint64_t expert_evict_bytes = 0;
  uint64_t expert_unbacked_bytes = 0;
  uint64_t expert_reload_bytes = 0;
  uint64_t expert_evict_items = 0;
  uint64_t expert_reload_items = 0;
  uint64_t expert_evict_count = 0;
  uint64_t expert_reload_count = 0;
  bool used_ideal_pcie = false;
  auto charge_transfer = [&](const MoveStep& step, bool grow, bool expert) {
    const char* kind = expert ? "experts" : dense_item_kind(facts, step.layer);
    const char* action = grow ? "bring_in" : "drop";
    if (!expert && !step.ideal_pcie && step.layer >= 0 && size_t(step.layer) < facts.memory.layers.size()) {
      const auto& lm = facts.memory.layers[size_t(step.layer)];
      if (const auto measured = grow ? lm.dense_bring_in_ms : lm.dense_drop_ms) {
        total_ms += *measured;
        if (want_parts) parts.add(kind, action, "layer_move", step.has_host_copy, 1,
                                  !grow && step.has_host_copy ? 0 : step.bytes, 0, *measured,
                                  nullptr, 0.0, "measured_layer_move");
        return true;
      }
    }
    const uint64_t experts = expert ? delta_experts(step) : 0;
    if (step.bytes == 0 || (!grow && step.has_host_copy)) {
      if (want_parts) {
        const bool zero = step.bytes == 0;
        parts.add(kind, action, zero ? "none (zero bytes)" : "none (host copy)", step.has_host_copy, 1, step.bytes,
                  experts, 0.0, nullptr, 0.0, zero ? "zero_bytes_free" : "host_copy_free");
      }
      return true;
    }
    HostMemoryClass lane = HostMemoryClass::pinned;
    if (step.layer >= 0 && size_t(step.layer) < facts.memory.layers.size()) {
      const auto& lm = facts.memory.layers[size_t(step.layer)];
      lane = expert ? lm.expert_host_class : lm.dense_host_class;
    }
    const auto dir = grow ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
    const TransferBound tb = time_->pcie_transfer_ms(dir, lane, double(step.bytes));
    if (!tb.ok) {
      out.missing = tb.missing + " (move layer " + std::to_string(step.layer) + ")";
      return false;
    }
    total_ms += tb.ms;
    total_noise += tb.noise_ms;
    proven = proven && tb.sample_count >= 2;
    if (want_parts) {
      parts.add(kind, action, pcie_series_name(grow, lane), step.has_host_copy, 1, step.bytes, experts, tb.ms, &tb,
                double(step.bytes), "");
    }
    return true;
  };

  for (const auto& step : moves.steps) {
    switch (step.action) {
      case MoveStep::Action::drop_experts:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime expert drop on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) {
          used_ideal_pcie = true;
          if (!charge_transfer(step, false, true)) return out;
        } else if (step.bytes > 0 && (!step.has_host_copy ||
                   (size_t(step.layer) < facts.memory.layers.size() &&
                    !facts.memory.layers[size_t(step.layer)].expert_device_pages_by_count.empty()))) {
          expert_evict_bytes += step.bytes;
          if (destination_graph_plan && size_t(step.layer) < facts.memory.layers.size()) {
            expert_unbacked_bytes += facts.memory.layers[size_t(step.layer)].expert_unbacked_move_bytes(
                step.from_experts, step.to_experts);
          }
          if (want_parts) {
            expert_evict_items += delta_experts(step);
            ++expert_evict_count;
          }
        } else if (want_parts) {
          parts.add("experts", "drop", step.bytes == 0 ? "none (zero bytes)" : "none (host copy)", step.has_host_copy,
                    1, step.bytes, delta_experts(step), 0.0, nullptr, 0.0,
                    step.bytes == 0 ? "zero_bytes_free" : "host_copy_free");
        }
        break;
      case MoveStep::Action::bring_in_experts:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime expert move on layer " + std::to_string(step.layer);
          return out;
        }
        if (step.ideal_pcie) {
          used_ideal_pcie = true;
          if (!charge_transfer(step, true, true)) return out;
        } else if (step.bytes > 0) {
          expert_reload_bytes += step.bytes;
          if (want_parts) {
            expert_reload_items += delta_experts(step);
            ++expert_reload_count;
          }
        }
        break;
      case MoveStep::Action::drop_dense_layer:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime whole-layer drop on layer " + std::to_string(step.layer);
          return out;
        }
        used_ideal_pcie = used_ideal_pcie || step.ideal_pcie;
        if (!charge_transfer(step, false, false)) return out;
        break;
      case MoveStep::Action::bring_in_dense_layer:
        if (step.ideal_pcie && !allow_ideal_pcie) {
          out.missing = "unsupported runtime whole-layer move on layer " + std::to_string(step.layer);
          return out;
        }
        used_ideal_pcie = used_ideal_pcie || step.ideal_pcie;
        if (!charge_transfer(step, true, false)) return out;
        break;
      case MoveStep::Action::alloc_row_buffers:
      case MoveStep::Action::free_row_buffers: {
        const bool is_free = step.action == MoveStep::Action::free_row_buffers;
        const bool measured = is_free ? !facts.speed_table.row_buffer_free_points.empty()
                                      : !facts.speed_table.row_buffer_alloc_points.empty();
        if (serving || measured) {
          TransferBound bound;
          const PricedTime rb = validated_row_buffer_move(time_, is_free, step.bytes, serving, &bound);
          if (!rb.ok) {
            if (breakdown_out) breakdown_out->parts.clear();
            return rb;
          }
          total_ms += rb.ms;
          total_noise += rb.noise_ms;
          proven = proven && rb.proven;
          if (want_parts) {
            const std::string series = std::string(serving ? "serving" : "preopen") +
                                       (is_free ? "_row_buffer_free" : "_row_buffer_alloc");
            parts.add(is_free ? "row_buffer_free" : "row_buffer_alloc", is_free ? "free" : "alloc", series, false, 1,
                      step.bytes, 0, rb.ms, &bound, double(step.bytes), "");
          }
        }
        break;
      }
    }
  }

  double expert_remap_ms = 0;
  if (expert_evict_bytes > 0) {
    const TransferBound shrink =
        time_->residency_change_ms(ResidencySeries::Direction::shrink, double(expert_evict_bytes));
    if (!shrink.ok) {
      out.missing = shrink.missing;
      return out;
    }
    total_ms += shrink.ms;
    expert_remap_ms = shrink.ms;
    total_noise += shrink.noise_ms;
    proven = proven && (shrink.sample_count >= 2);
    if (want_parts) {
      // One batched call prices every expert drop of the list: the part is that one lookup.
      parts.add("experts", "drop", "residency_shrink", false, expert_evict_count, expert_evict_bytes,
                expert_evict_items, shrink.ms, &shrink, double(expert_evict_bytes), "");
    }
  }
  if (expert_unbacked_bytes > 0) {
    const auto copy = time_->pcie_transfer_ms(interfaces::WorkStage::Device::pcie_d2h, HostMemoryClass::pinned,
                                              double(expert_unbacked_bytes));
    if (!copy.ok) {
      out.missing = copy.missing;
      return out;
    }
    // With no live donor timing yet, budget another unmap/map/access cycle on these same VMM pages.
    const double donor_rate = facts.expert_donor_ms_per_byte > 0 ? facts.expert_donor_ms_per_byte
                                                               : expert_remap_ms / double(expert_evict_bytes);
    const double donor = donor_rate * double(expert_unbacked_bytes);
    total_ms += copy.ms + donor;
    total_noise += copy.noise_ms;
    proven = proven && copy.sample_count >= 2;
    if (want_parts) {
      parts.add("experts", "drop", "pcie_d2h/pinned", false, expert_evict_count, expert_unbacked_bytes,
                expert_evict_items, copy.ms, &copy, double(expert_unbacked_bytes), "");
      if (donor > 0)
        parts.add("experts", "drop", "pinned_donor_remap", false, expert_evict_count, expert_unbacked_bytes,
                  expert_evict_items, donor, nullptr, double(expert_unbacked_bytes),
                  facts.expert_donor_ms_per_byte > 0 ? "measured_per_byte" : "residency_remap_per_byte");
    }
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
    if (want_parts) {
      parts.add("experts", "bring_in", "residency_grow", false, expert_reload_count, expert_reload_bytes,
                expert_reload_items, grow.ms, &grow, double(expert_reload_bytes), "");
    }
  }
  if (used_ideal_pcie_out) *used_ideal_pcie_out = used_ideal_pcie;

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
        if (want_parts) {
          parts.add("graph_capture", "capture", "graph_capture_fixed_cost", false, 1, 0, 0, cap.ms, &cap, 0.0, "");
        }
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
  if (want_parts) *breakdown_out = parts.finish();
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
      return validated_row_buffer_move(time_, false, quote ? quote->workspace_bytes : 0, true);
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
      out.missing = grow.missing + " [quoted move R0 E" + std::to_string(r0) + " -> E" + std::to_string(to_e) +
                    ", width " + std::to_string(to.rows_per_pass) + ", evict " + std::to_string(evict_bytes) + " bytes]";
      return out;
    }
    ms += grow.ms;
    noise_ms += grow.noise_ms;
    proven = proven && (grow.sample_count >= 2);
  }
  if (to.own_row_buffers) {
    // An expert loan can allocate widths the opened layout could not measure in service.
    const PricedTime rb = validated_row_buffer_move(time_, false, quote ? quote->workspace_bytes : 0, evict_bytes == 0);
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
      return validated_row_buffer_move(time_, true, quote ? quote->workspace_bytes : 0, true);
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
    const PricedTime rb = validated_row_buffer_move(time_, true, quote ? quote->workspace_bytes : 0, reload_bytes == 0);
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
      out.missing = grow.missing + " [quoted return E" + std::to_string(from_e) + " -> E" + std::to_string(r_end) +
                    ", width " + std::to_string(from.rows_per_pass) + ", evict " + std::to_string(evict_bytes) + " bytes]";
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
