// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// LayoutGenerator & decode_layout (2D offload, Sections 3, 9, 13): definitions.
#include "core/plan/layout_generator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

#include "core/plan/move_cost.h"
#include "core/plan/refine_fetch.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

namespace {

std::string missing_ability_for_layer(interfaces::LayerKind kind, bool is_expert) {
  if (is_expert) return "runtime_expert_move";
  switch (kind) {
    case interfaces::LayerKind::embed: return "runtime_embed_move";
    case interfaces::LayerKind::head: return "runtime_head_move";
    case interfaces::LayerKind::transformer:
    default: return "runtime_whole_layer_move";
  }
}

bool backend_can_move_at_runtime(const BackendAbilities& abilities, interfaces::LayerKind kind, bool is_expert) {
  if (is_expert) return abilities.move_experts_at_runtime;
  switch (kind) {
    case interfaces::LayerKind::embed:
    case interfaces::LayerKind::head: return abilities.move_embed_head_at_runtime;
    case interfaces::LayerKind::transformer:
    default: return abilities.move_whole_layer_at_runtime;
  }
}

bool backend_can_place_at_load(const BackendAbilities& abilities, interfaces::LayerKind kind, bool is_expert) {
  if (is_expert) return true;
  switch (kind) {
    case interfaces::LayerKind::embed:
    case interfaces::LayerKind::head: return abilities.place_embed_head_at_load;
    case interfaces::LayerKind::transformer:
    default: return abilities.place_whole_layer_at_load;
  }
}

uint64_t session_kv_resident_bytes(const PlanFacts& facts, const PlanState& state) {
  uint64_t total = 0;
  for (const auto& sess_kv : state.session_kv_layouts) {
    const size_t n = std::min(sess_kv.size(), facts.memory.layers.size());
    for (size_t l = 0; l < n; ++l) {
      if (sess_kv[l] > 0) {
        total += uint64_t(sess_kv[l]) * facts.memory.layers[l].kv_bytes_per_pos;
      }
    }
  }
  return total;
}

uint64_t workspace_for(const PlanFacts& facts, int w, interfaces::PrefillOrder order) {
  if (auto ws = facts.memory.workspace_bytes(w, order); ws.has_value()) {
    return *ws;
  }
  // Fall back to any matching width entry regardless of order, then nearest >= w.
  uint64_t best = 0;
  int best_w = std::numeric_limits<int>::max();
  for (const auto& ws : facts.memory.workspaces) {
    if (ws.rows_per_pass == w) return ws.bytes;
    if (ws.rows_per_pass >= w && ws.rows_per_pass < best_w) {
      best_w = ws.rows_per_pass;
      best = ws.bytes;
    }
  }
  if (best_w != std::numeric_limits<int>::max()) return best;
  uint64_t max_ws = 0;
  for (const auto& ws : facts.memory.workspaces) {
    max_ws = std::max(max_ws, ws.bytes);
  }
  return max_ws;
}

double dense_non_resident_pass_ms(const PlanLayerMemory& lm, const CompressedSplit& split, const TimeSource& time,
                                  std::string* missing_out) {
  if (lm.dense_bytes == 0) return 0.0;
  double ms = 0.0;
  if (lm.direct_weight_access && lm.embed_row_bytes > 0.0) {
    for (const auto& run : split.runs) {
      const double b = std::max(1.0, double(run.width) * lm.embed_row_bytes);
      const TransferBound tb =
          time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lm.dense_host_class, b);
      if (!tb.ok) {
        if (missing_out && missing_out->empty()) *missing_out = tb.missing;
        return -1.0;
      }
      ms += double(run.count) * tb.ms;
    }
    return ms;
  }
  const TransferBound tb =
      time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lm.dense_host_class, double(lm.dense_bytes));
  if (!tb.ok) {
    if (missing_out && missing_out->empty()) *missing_out = tb.missing;
    return -1.0;
  }
  return double(std::max(1, split.total_passes)) * tb.ms;
}

double layer_expert_hit_rate(const PlanFacts& facts, int layer, const PlanLayerMemory& lm) {
  for (const auto& rp : facts.router_profile.layers) {
    if (rp.layer == layer && rp.measured_expert_hit_rate >= 0.0) {
      return std::min(1.0, rp.measured_expert_hit_rate);
    }
  }
  if (lm.experts <= 0) return 0.0;
  return std::min(1.0, double(std::max(1, lm.top_k)) / double(lm.experts));
}

struct ColdPathEval {
  interfaces::ColdExpertPath path = interfaces::ColdExpertPath::gpu_reads_ram;
  double per_expert_chunk_pass_ms = -1.0;
  std::string missing;
};

ColdPathEval evaluate_layer_cold_path(const PlanFacts& facts, int layer, const PlanLayerMemory& lm, int chunk_experts,
                                      const CompressedSplit& split, const TimeSource& time,
                                      LayoutGenerator::SolveMode mode) {
  ColdPathEval best;
  if (lm.experts <= 0 || lm.one_expert_bytes == 0 || chunk_experts <= 0) {
    best.per_expert_chunk_pass_ms = 0.0;
    return best;
  }
  const uint64_t chunk_bytes = uint64_t(chunk_experts) * lm.one_expert_bytes;
  const double hit_rate = layer_expert_hit_rate(facts, layer, lm);

  auto try_path = [&](interfaces::ColdExpertPath cp) -> double {
    if (cp == interfaces::ColdExpertPath::gpu_reads_ram) {
      const TransferBound tb =
          time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lm.expert_host_class, double(chunk_bytes));
      if (!tb.ok) {
        if (best.missing.empty()) best.missing = tb.missing;
        return -1.0;
      }
      double total = 0.0;
      for (const auto& run : split.runs) {
        const double pass_prob = std::min(1.0, double(run.width) * hit_rate);
        total += double(run.count) * pass_prob * tb.ms;
      }
      return total;
    }
    if (cp == interfaces::ColdExpertPath::cpu || cp == interfaces::ColdExpertPath::gpu_and_cpu) {
      // Find matching CPU MoE stage scope in SpeedTable if measured.
      std::optional<KernelScope> cpu_scope;
      for (const auto& ms : facts.speed_table.measurement_series) {
        if (ms.varies == MeasurementSeries::Varies::rows &&
            ms.device == interfaces::WorkStage::Device::cpu &&
            ms.kernel.find("expert") != std::string::npos) {
          cpu_scope = KernelScope{ms.kernel, ms.dims, ms.device, ms.precision, facts.cpu_threads};
          break;
        }
      }
      if (!cpu_scope.has_value()) return -1.0;
      double total = 0.0;
      for (const auto& run : split.runs) {
        const double expected_rows =
            std::max(1.0, double(run.width) * double(std::max(1, lm.top_k)) * (double(chunk_experts) / lm.experts));
        const StageBound sb = time.stage_ms(*cpu_scope, expected_rows, run.width, 0, false);
        if (!sb.ok) return -1.0;
        total += double(run.count) * sb.ms;
      }
      if (cp == interfaces::ColdExpertPath::gpu_and_cpu) {
        // Hybrid can do at most as fast as the min of PCIe or CPU.
        const TransferBound tb =
            time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lm.expert_host_class, double(chunk_bytes));
        if (!tb.ok) return total;
        double pcie_total = 0.0;
        for (const auto& run : split.runs) {
          const double pass_prob = std::min(1.0, double(run.width) * hit_rate);
          pcie_total += double(run.count) * pass_prob * tb.ms;
        }
        return std::min(total, pcie_total);
      }
      return total;
    }
    return -1.0;
  };

  std::vector<interfaces::ColdExpertPath> candidates;
  if (mode == LayoutGenerator::SolveMode::optimal) {
    candidates = {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::gpu_and_cpu,
                  interfaces::ColdExpertPath::cpu};
  } else {
    candidates = facts.abilities.supported_cold_paths;
    if (candidates.empty()) candidates.push_back(interfaces::ColdExpertPath::gpu_reads_ram);
  }

  for (auto cp : candidates) {
    const double ms = try_path(cp);
    if (ms >= 0.0 && (best.per_expert_chunk_pass_ms < 0.0 || ms < best.per_expert_chunk_pass_ms)) {
      best.per_expert_chunk_pass_ms = ms;
      best.path = cp;
    }
  }
  return best;
}

double dense_move_ms(const PlanLayerMemory& lm, bool grow, const TimeSource& time, std::string* missing_out) {
  if (lm.dense_bytes == 0) return 0.0;
  if (!grow && lm.dense_has_host_copy) return 0.0;
  const auto dev = grow ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
  const TransferBound tb = time.pcie_transfer_ms(dev, lm.dense_host_class, double(lm.dense_bytes));
  if (!tb.ok) {
    if (missing_out && missing_out->empty()) *missing_out = tb.missing;
    return -1.0;
  }
  return tb.ms;
}

double expert_move_ms(const PlanLayerMemory& lm, uint64_t bytes, bool grow, bool use_ideal_pcie,
                      const TimeSource& time, std::string* missing_out) {
  if (bytes == 0) return 0.0;
  if (!grow && lm.expert_has_host_copy) return 0.0;
  if (use_ideal_pcie) {
    const auto dev = grow ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
    const TransferBound tb = time.pcie_transfer_ms(dev, lm.expert_host_class, double(bytes));
    if (!tb.ok) {
      if (missing_out && missing_out->empty()) *missing_out = tb.missing;
      return -1.0;
    }
    return tb.ms;
  }
  const auto dir = grow ? ResidencySeries::Direction::grow : ResidencySeries::Direction::shrink;
  const TransferBound rb = time.residency_change_ms(dir, double(bytes));
  if (!rb.ok) {
    // When residency_change_ms was only measured over larger deltas (e.g. multiple layers),
    // try raw PCIe as fallback for ranking only if SpeedTable has it; else fail cleanly.
    const auto dev = grow ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
    const TransferBound tb = time.pcie_transfer_ms(dev, lm.expert_host_class, double(bytes));
    if (tb.ok) return tb.ms;
    if (missing_out && missing_out->empty()) *missing_out = rb.missing;
    return -1.0;
  }
  return rb.ms;
}

std::string item_label(const PlanFacts& facts, interfaces::LayerKind kind, int layer, int expert_offset,
                       int expert_count) {
  if (expert_count > 0) {
    return "layer_" + std::to_string(layer) + "_experts_" + std::to_string(expert_offset) + "_" +
           std::to_string(expert_offset + expert_count);
  }
  switch (kind) {
    case interfaces::LayerKind::embed: return "embed_" + std::to_string(layer);
    case interfaces::LayerKind::head: return "head_" + std::to_string(layer);
    case interfaces::LayerKind::transformer:
    default: return "dense_layer_" + std::to_string(layer);
  }
}

void push_missing_unique(std::vector<std::string>& dst, const std::string& msg) {
  if (std::find(dst.begin(), dst.end(), msg) == dst.end()) dst.push_back(msg);
}

}  // namespace

const char* LayoutGenerator::implementation_name() { return "ranked_by_time_saved_per_byte"; }

MoveList build_moves_before(const std::vector<LayerResidency>& from_S, const std::vector<LayerPlan>& to_L,
                            const PlanFacts& facts, bool own_row_buffers, uint64_t workspace_bytes,
                            bool mark_ideal_pcie) {
  MoveList out;
  const size_t n = std::min(to_L.size(), facts.memory.layers.size());
  auto is_shared_alias = [&](size_t l) {
    const int sh = facts.memory.layers[l].shared_residency_layer;
    return sh >= 0 && sh != int(l) && size_t(sh) < n;
  };
  auto s_at = [&](size_t l) -> LayerResidency {
    if (l < from_S.size()) return from_S[l];
    return LayerResidency{false, 0, 0};
  };

  // 1. Drop-first: experts then dense layers.
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto s = s_at(l);
    if (s.resident_experts > to_L[l].resident_experts) {
      const int delta = s.resident_experts - to_L[l].resident_experts;
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_experts, int(l), to_L[l].resident_experts,
                                   s.resident_experts, uint64_t(delta) * lm.one_expert_bytes, lm.expert_has_host_copy,
                                   ideal});
    }
  }
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto s = s_at(l);
    if (s.dense_on_device && !to_L[l].dense_on_device && lm.dense_bytes > 0) {
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, false);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_dense_layer, int(l), 0, 0, lm.dense_bytes,
                                   lm.dense_has_host_copy, ideal});
    }
  }

  // 2. Allocate dedicated row buffers when workspace exceeds shared buffer.
  if (own_row_buffers && workspace_bytes > 0) {
    out.steps.push_back(MoveStep{MoveStep::Action::alloc_row_buffers, -1, 0, 0, workspace_bytes, false, false});
  }

  // 3. Bring-in: dense layers then experts.
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto s = s_at(l);
    if (!s.dense_on_device && to_L[l].dense_on_device && lm.dense_bytes > 0) {
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, false);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_dense_layer, int(l), 0, 0, lm.dense_bytes,
                                   lm.dense_has_host_copy, ideal});
    }
  }
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto s = s_at(l);
    if (to_L[l].resident_experts > s.resident_experts) {
      const int delta = to_L[l].resident_experts - s.resident_experts;
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_experts, int(l), s.resident_experts,
                                   to_L[l].resident_experts, uint64_t(delta) * lm.one_expert_bytes,
                                   lm.expert_has_host_copy, ideal});
    }
  }
  return out;
}

MoveList build_moves_after(const std::vector<LayerPlan>& from_L, const std::vector<LayerResidency>& to_N,
                           const PlanFacts& facts, bool own_row_buffers, uint64_t workspace_bytes,
                           bool mark_ideal_pcie) {
  MoveList out;
  const size_t n = std::min(from_L.size(), facts.memory.layers.size());
  auto is_shared_alias = [&](size_t l) {
    const int sh = facts.memory.layers[l].shared_residency_layer;
    return sh >= 0 && sh != int(l) && size_t(sh) < n;
  };
  auto n_at = [&](size_t l) -> LayerResidency {
    if (l < to_N.size()) return to_N[l];
    return LayerResidency{false, 0, 0};
  };

  // 1. Free temporary wide row buffers first.
  if (own_row_buffers && workspace_bytes > 0) {
    out.steps.push_back(MoveStep{MoveStep::Action::free_row_buffers, -1, 0, 0, workspace_bytes, false, false});
  }

  // 2. Drop anything in L that N does not keep.
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto dst = n_at(l);
    if (from_L[l].resident_experts > dst.resident_experts) {
      const int delta = from_L[l].resident_experts - dst.resident_experts;
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_experts, int(l), dst.resident_experts,
                                   from_L[l].resident_experts, uint64_t(delta) * lm.one_expert_bytes,
                                   lm.expert_has_host_copy, ideal});
    }
  }
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto dst = n_at(l);
    if (from_L[l].dense_on_device && !dst.dense_on_device && lm.dense_bytes > 0) {
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, false);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_dense_layer, int(l), 0, 0, lm.dense_bytes,
                                   lm.dense_has_host_copy, ideal});
    }
  }

  // 3. Bring back items required by N.
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto dst = n_at(l);
    if (!from_L[l].dense_on_device && dst.dense_on_device && lm.dense_bytes > 0) {
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, false);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_dense_layer, int(l), 0, 0, lm.dense_bytes,
                                   lm.dense_has_host_copy, ideal});
    }
  }
  for (size_t l = 0; l < n; ++l) {
    if (is_shared_alias(l)) continue;
    const auto& lm = facts.memory.layers[l];
    const auto dst = n_at(l);
    if (dst.resident_experts > from_L[l].resident_experts) {
      const int delta = dst.resident_experts - from_L[l].resident_experts;
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_experts, int(l), from_L[l].resident_experts,
                                   dst.resident_experts, uint64_t(delta) * lm.one_expert_bytes,
                                   lm.expert_has_host_copy, ideal});
    }
  }
  return out;
}

void LayoutGenerator::layouts_into(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                   const SplitInput& split, SolveMode mode, std::vector<Layout>& out,
                                   LayoutScratch& scratch, std::string* missing) {
  out.clear();
  const int n_layers = int(facts.memory.layers.size());
  if (n_layers <= 0) {
    if (missing) *missing = "PlanFacts.memory.layers is empty";
    return;
  }

  const TimeSource time(facts.speed_table, key.kind);
  const auto& next_res = state.effective_next();
  auto res_S = [&](int l) -> LayerResidency {
    return (l >= 0 && size_t(l) < state.residency.size()) ? state.residency[size_t(l)] : LayerResidency{false, 0, 0};
  };
  auto res_N = [&](int l) -> LayerResidency {
    return (l >= 0 && size_t(l) < next_res.size()) ? next_res[size_t(l)] : LayerResidency{false, 0, 0};
  };

  scratch.shared_owner.assign(size_t(n_layers), -1);
  for (int l = 0; l < n_layers; ++l) {
    const int sh = facts.memory.layers[size_t(l)].shared_residency_layer;
    scratch.shared_owner[size_t(l)] = (sh >= 0 && sh < n_layers) ? sh : l;
  }

  // Collect candidate widths W from reported kernel and graph widths.
  scratch.widths.clear();
  auto add_w = [&](int w) {
    if (w <= 0) return;
    if (mode == SolveMode::executable && facts.abilities.max_prefill_rows > 0 &&
        w > facts.abilities.max_prefill_rows) {
      return;
    }
    if (key.kind == BatchKind::fused_decode && (w < key.rows || w > FLYX_MAX_ROWS)) return;
    scratch.widths.push_back(w);
  };
  for (int w : facts.abilities.kernel_widths) add_w(w);
  for (int w : facts.abilities.graph_widths) add_w(w);
  if (facts.forced_width > 0) {
    scratch.widths.clear();
    add_w(facts.forced_width);
  }
  if (scratch.widths.empty()) {
    // When caller passed no explicit kernel_widths, derive from WorkspaceSize table.
    for (const auto& ws : facts.memory.workspaces) add_w(ws.rows_per_pass);
  }
  std::sort(scratch.widths.begin(), scratch.widths.end());
  scratch.widths.erase(std::unique(scratch.widths.begin(), scratch.widths.end()), scratch.widths.end());

  if (scratch.widths.empty()) {
    if (missing) *missing = "BackendAbilities reported no legal widths";
    return;
  }

  // Collect candidate orders.
  scratch.orders.clear();
  for (auto ord : facts.abilities.supported_orders) {
    if (std::find(scratch.orders.begin(), scratch.orders.end(), ord) == scratch.orders.end()) {
      scratch.orders.push_back(ord);
    }
  }
  if (mode == SolveMode::optimal && facts.abilities.supported_orders.size() == 1 &&
      facts.abilities.supported_orders[0] == interfaces::PrefillOrder::pass_by_pass) {
    // If ring supports layer-by-layer workspace entry explicitly, also test it in optimal.
    for (const auto& ws : facts.memory.workspaces) {
      if (ws.order == interfaces::PrefillOrder::layer_by_layer) {
        scratch.orders.push_back(interfaces::PrefillOrder::layer_by_layer);
        break;
      }
    }
  }
  if (scratch.orders.empty()) {
    scratch.orders.push_back(interfaces::PrefillOrder::pass_by_pass);
  }

  const uint64_t kv_bytes = session_kv_resident_bytes(facts, state);
  const uint64_t fixed_scratch = facts.memory.fixed_scratch_bytes + facts.memory.committed_state_bytes;
  const uint64_t shared_row_buf_bytes =
      (facts.memory.shared_row_buffers > 0)
          ? workspace_for(facts, facts.memory.shared_row_buffers, interfaces::PrefillOrder::pass_by_pass)
          : 0;

  // Determine canonical transformer ordinals when forced_resident_layers >= 0.
  std::vector<int> dense_ordinal(size_t(n_layers), -1);
  if (facts.forced_resident_layers >= 0) {
    int ord = 0;
    for (int l = 0; l < n_layers; ++l) {
      if (facts.memory.layers[size_t(l)].kind == interfaces::LayerKind::transformer &&
          facts.memory.layers[size_t(l)].dense_bytes > 0 && scratch.shared_owner[size_t(l)] == l) {
        dense_ordinal[size_t(l)] = ord++;
      }
    }
  }

  std::string local_missing;
  // Scenario B copy-ring reserve: one shared ring (slots x slot bytes) when a
  // hosted copy stages chunked (state's copies, planner-visible facts). The
  // ring is per session, so it is reserved once, not per width.
  uint64_t copy_ring_bytes = 0;
  if (facts.memory.copy_ring_slots > 0 && facts.memory.copy_ring_slot_bytes > 0) {
    for (int l = 0; l < n_layers; ++l) {
      const auto& lm = facts.memory.layers[size_t(l)];
      const bool copy_hosted =
          lm.host_copy_bytes_per_pos > 0 && lm.copy_chunks > 1 && !res_S(l).copy_on_device;
      if (copy_hosted) {
        copy_ring_bytes =
            uint64_t(facts.memory.copy_ring_slots) * facts.memory.copy_ring_slot_bytes;
        break;
      }
    }
  }
  for (int w : scratch.widths) {
    if (key.kind == BatchKind::single) {
      split_passes_compressed_into(key, w, split, scratch.split, state.session_kv);
      if (!scratch.split.valid || scratch.split.runs.empty()) continue;
    } else {
      scratch.split.runs.clear();
      scratch.split.runs.push_back(SplitRun{0, key.rows, 1, 0, WorkPhase::decode, true, {}});
      scratch.split.total_passes = 1;
      scratch.split.total_rows = key.rows;
      scratch.split.effective_w = w;
      scratch.split.valid = true;
    }

    for (auto order : scratch.orders) {
      const uint64_t ws_bytes = workspace_for(facts, w, order);
      if (facts.abilities.max_workspace_bytes > 0 && ws_bytes > facts.abilities.max_workspace_bytes) {
        continue;
      }

      // Compute fixed / mandatory bytes and rankable items for (w, order).
      scratch.items.clear();
      scratch.mandatory_items.clear();
      scratch.layer_resident_experts.assign(size_t(n_layers), 0);
      scratch.layer_dense_on_device.assign(size_t(n_layers), false);
      scratch.layer_cold_paths.assign(size_t(n_layers), interfaces::ColdExpertPath::gpu_reads_ram);

      uint64_t mandatory_bytes = 0;
      uint64_t all_items_bytes = 0;
      std::vector<std::string> missing_abilities_for_w;
      bool can_fit_with_mandatory = true;
      bool pricing_failed = false;

      // Choose cheapest cold path per MoE layer.
      interfaces::ColdExpertPath uniform_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      double uniform_cold_score = std::numeric_limits<double>::infinity();
      bool have_moe = false;
      std::vector<double> per_layer_chunk_pass_ms(size_t(n_layers), 0.0);

      for (int l = 0; l < n_layers; ++l) {
        const auto& lm = facts.memory.layers[size_t(l)];
        if (lm.experts > 0 && lm.one_expert_bytes > 0) {
          have_moe = true;
          const int g = std::max(1, lm.expert_move_granularity);
          const ColdPathEval ev = evaluate_layer_cold_path(facts, l, lm, g, scratch.split, time, mode);
          if (ev.per_expert_chunk_pass_ms < 0.0) {
            if (local_missing.empty()) local_missing = ev.missing;
            pricing_failed = true;
            break;
          }
          scratch.layer_cold_paths[size_t(l)] = ev.path;
          per_layer_chunk_pass_ms[size_t(l)] = ev.per_expert_chunk_pass_ms;
          if (ev.per_expert_chunk_pass_ms < uniform_cold_score) {
            uniform_cold_score = ev.per_expert_chunk_pass_ms;
            uniform_cold_path = ev.path;
          }
        }
      }
      if (pricing_failed) continue;
      if (mode == SolveMode::executable && !facts.abilities.per_layer_cold_path && have_moe) {
        for (int l = 0; l < n_layers; ++l) {
          scratch.layer_cold_paths[size_t(l)] = uniform_cold_path;
        }
      }

      // 1) Dense weight items (each unique owner once).
      for (int l = 0; l < n_layers; ++l) {
        if (scratch.shared_owner[size_t(l)] != l) continue;
        const auto& lm = facts.memory.layers[size_t(l)];
        if (lm.dense_bytes == 0) continue;

        const bool in_S = res_S(l).dense_on_device;
        const bool in_N = res_N(l).dense_on_device;
        const bool forced_dense =
            (facts.forced_resident_layers >= 0 && dense_ordinal[size_t(l)] >= 0);

        bool movable = (mode == SolveMode::optimal) || backend_can_move_at_runtime(facts.abilities, lm.kind, false);
        if (forced_dense) {
          const bool keep = dense_ordinal[size_t(l)] < facts.forced_resident_layers;
          if (keep) {
            mandatory_bytes += lm.dense_bytes;
            all_items_bytes += lm.dense_bytes;
            scratch.layer_dense_on_device[size_t(l)] = true;
          }
          continue;
        }
        if (!movable) {
          all_items_bytes += in_S ? lm.dense_bytes : 0;
          if (in_S) {
            mandatory_bytes += lm.dense_bytes;
            scratch.layer_dense_on_device[size_t(l)] = true;
          }
          continue;
        }

        // Compute pass_read_ms (including shared aliases that point to l).
        double read_ms = 0.0;
        for (int ll = 0; ll < n_layers; ++ll) {
          if (scratch.shared_owner[size_t(ll)] == l) {
            const double r_ms = dense_non_resident_pass_ms(facts.memory.layers[size_t(ll)], scratch.split, time,
                                                           &local_missing);
            if (r_ms < 0.0) {
              pricing_failed = true;
              break;
            }
            read_ms += r_ms;
          }
        }
        if (pricing_failed) break;

        const double drop_ms = in_S ? dense_move_ms(lm, false, time, &local_missing) : 0.0;
        const double ret_ms = in_N ? dense_move_ms(lm, true, time, &local_missing) : 0.0;
        const double in_ms = in_S ? 0.0 : dense_move_ms(lm, true, time, &local_missing);
        if (drop_ms < 0.0 || ret_ms < 0.0 || in_ms < 0.0) {
          pricing_failed = true;
          break;
        }
        const double saved = read_ms + drop_ms + ret_ms - in_ms;
        all_items_bytes += lm.dense_bytes;

        if (saved > 0.0 || in_S) {
          RankedItem it;
          it.kind = RankedItem::Kind::dense_layer;
          it.layer = l;
          it.bytes = lm.dense_bytes;
          it.time_saved_ms = std::max(0.0, saved);
          it.score_per_byte = it.time_saved_ms / double(lm.dense_bytes);
          it.in_S = in_S;
          it.in_N = in_N;
          it.movable = true;
          it.tie_order = l;
          scratch.items.push_back(it);
        }
      }
      if (pricing_failed) continue;

      // 2) MoE routed expert chunks.
      const bool bundle_experts = (mode == SolveMode::executable && !facts.abilities.per_layer_expert_counts);
      if (bundle_experts) {
        int max_experts = 0;
        int min_gran = std::numeric_limits<int>::max();
        bool any_moe = false;
        for (int l = 0; l < n_layers; ++l) {
          const auto& lm = facts.memory.layers[size_t(l)];
          if (lm.experts > 0 && lm.one_expert_bytes > 0) {
            any_moe = true;
            max_experts = std::max(max_experts, lm.experts);
            min_gran = std::min(min_gran, std::max(1, lm.expert_move_granularity));
          }
        }
        if (any_moe) {
          const int g = std::max(1, min_gran);
          for (int k = 0; k < max_experts; k += g) {
            uint64_t sum_bytes = 0;
            double sum_saved = 0.0;
            bool all_in_S = true;
            bool all_in_N = true;
            bool movable = facts.abilities.move_experts_at_runtime;
            for (int l = 0; l < n_layers; ++l) {
              const auto& lm = facts.memory.layers[size_t(l)];
              if (lm.experts <= k || lm.one_expert_bytes == 0) continue;
              const int cnt = std::min(g, lm.experts - k);
              const uint64_t b = uint64_t(cnt) * lm.one_expert_bytes;
              sum_bytes += b;
              const bool seg_in_S = res_S(l).resident_experts >= k + cnt;
              const bool seg_in_N = res_N(l).resident_experts >= k + cnt;
              all_in_S = all_in_S && seg_in_S;
              all_in_N = all_in_N && seg_in_N;
              const double read_ms = per_layer_chunk_pass_ms[size_t(l)] * (double(cnt) / double(g));
              const double drop_ms = seg_in_S ? expert_move_ms(lm, b, false, false, time, &local_missing) : 0.0;
              const double ret_ms = seg_in_N ? expert_move_ms(lm, b, true, false, time, &local_missing) : 0.0;
              const double in_ms = seg_in_S ? 0.0 : expert_move_ms(lm, b, true, false, time, &local_missing);
              if (drop_ms < 0.0 || ret_ms < 0.0 || in_ms < 0.0) {
                pricing_failed = true;
                break;
              }
              sum_saved += (read_ms + drop_ms + ret_ms - in_ms);
            }
            if (pricing_failed) break;
            if (!movable) {
              if (all_in_S) {
                mandatory_bytes += sum_bytes;
                all_items_bytes += sum_bytes;
                for (int l = 0; l < n_layers; ++l) {
                  const auto& lm = facts.memory.layers[size_t(l)];
                  if (lm.experts > k) {
                    scratch.layer_resident_experts[size_t(l)] =
                        std::max(scratch.layer_resident_experts[size_t(l)], std::min(lm.experts, k + g));
                  }
                }
              }
              continue;
            }
            all_items_bytes += sum_bytes;
            // Small decreasing epsilon on k breaks ties strictly in hot-to-cold prefix order.
            const double tie_decay = 1.0 - 1e-12 * double(k + 1);
            if (sum_saved > 0.0 || all_in_S) {
              RankedItem it;
              it.kind = RankedItem::Kind::bundled_expert_chunk;
              it.layer = -1;
              it.expert_offset = k;
              it.expert_count = g;
              it.bytes = sum_bytes;
              it.time_saved_ms = std::max(0.0, sum_saved);
              it.score_per_byte = (it.time_saved_ms / double(std::max<uint64_t>(1, sum_bytes))) * tie_decay;
              it.in_S = all_in_S;
              it.in_N = all_in_N;
              it.movable = true;
              it.tie_order = n_layers + k;
              scratch.items.push_back(it);
            }
          }
        }
      } else {
        for (int l = 0; l < n_layers; ++l) {
          const auto& lm = facts.memory.layers[size_t(l)];
          if (lm.experts <= 0 || lm.one_expert_bytes == 0) continue;
          const int g = (mode == SolveMode::optimal) ? std::max(1, lm.expert_move_granularity)
                                                     : std::max(1, lm.expert_move_granularity);
          const bool movable =
              (mode == SolveMode::optimal) || backend_can_move_at_runtime(facts.abilities, lm.kind, true);
          const bool ideal_move = !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
          for (int k = 0; k < lm.experts; k += g) {
            const int cnt = std::min(g, lm.experts - k);
            const uint64_t b = uint64_t(cnt) * lm.one_expert_bytes;
            const bool seg_in_S = res_S(l).resident_experts >= k + cnt;
            const bool seg_in_N = res_N(l).resident_experts >= k + cnt;
            if (!movable) {
              if (seg_in_S) {
                mandatory_bytes += b;
                all_items_bytes += b;
                scratch.layer_resident_experts[size_t(l)] = k + cnt;
              }
              continue;
            }
            const double read_ms = per_layer_chunk_pass_ms[size_t(l)] * (double(cnt) / double(g));
            const double drop_ms = seg_in_S ? expert_move_ms(lm, b, false, ideal_move, time, &local_missing) : 0.0;
            const double ret_ms = seg_in_N ? expert_move_ms(lm, b, true, ideal_move, time, &local_missing) : 0.0;
            const double in_ms = seg_in_S ? 0.0 : expert_move_ms(lm, b, true, ideal_move, time, &local_missing);
            if (drop_ms < 0.0 || ret_ms < 0.0 || in_ms < 0.0) {
              pricing_failed = true;
              break;
            }
            const double saved = read_ms + drop_ms + ret_ms - in_ms;
            all_items_bytes += b;
            const double tie_decay = 1.0 - 1e-12 * double(k + 1);
            if (saved > 0.0 || seg_in_S) {
              RankedItem it;
              it.kind = RankedItem::Kind::expert_chunk;
              it.layer = l;
              it.expert_offset = k;
              it.expert_count = cnt;
              it.bytes = b;
              it.time_saved_ms = std::max(0.0, saved);
              it.score_per_byte = (it.time_saved_ms / double(std::max<uint64_t>(1, b))) * tie_decay;
              it.in_S = seg_in_S;
              it.in_N = seg_in_N;
              it.movable = true;
              it.tie_order = l * 1024 + k;
              scratch.items.push_back(it);
            }
          }
          if (pricing_failed) break;
        }
      }
      if (pricing_failed) continue;

      // Reserve workspace + KV + fixed_scratch + ring slots when any item may stream.
      // The copy ring joins the LayerRing reserve under "ring slots for
      // streamed items" (Section 3): one shared ring for chunked copies.
      const uint64_t base_fixed = ws_bytes + kv_bytes + fixed_scratch + copy_ring_bytes;
      const uint64_t ring_if_needed =
          facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots));
      const bool all_fit_without_ring =
          !facts.memory.ring_slots_always_reserved && (base_fixed + all_items_bytes <= facts.memory.vram_budget_bytes);
      const uint64_t ring_bytes = all_fit_without_ring ? 0ULL : ring_if_needed;
      const uint64_t fixed_total = base_fixed + ring_bytes;
      if (fixed_total + mandatory_bytes > facts.memory.vram_budget_bytes) {
        can_fit_with_mandatory = false;
      }
      if (!can_fit_with_mandatory) {
        // If narrower widths fit but wider widths push beyond mandatory items,
        // stop generating wider widths when workspaces grow monotonically.
        continue;
      }

      const uint64_t avail_for_ranked = facts.memory.vram_budget_bytes - fixed_total - mandatory_bytes;

      // Sort descending by time_saved / resident_bytes; ties prefer in_S, then earlier layer/chunk.
      std::sort(scratch.items.begin(), scratch.items.end(), [](const RankedItem& a, const RankedItem& b) {
        if (std::abs(a.score_per_byte - b.score_per_byte) > 1e-12) {
          return a.score_per_byte > b.score_per_byte;
        }
        if (a.in_S != b.in_S) return a.in_S;
        return a.tie_order < b.tie_order;
      });

      uint64_t kept_ranked_bytes = 0;
      std::vector<std::string> kept_names;
      for (int l = 0; l < n_layers; ++l) {
        if (scratch.layer_dense_on_device[size_t(l)]) {
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(l)].kind, l, 0, 0));
        }
        if (scratch.layer_resident_experts[size_t(l)] > 0) {
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(l)].kind, l, 0,
                                          scratch.layer_resident_experts[size_t(l)]));
        }
      }

      for (const auto& it : scratch.items) {
        if (kept_ranked_bytes + it.bytes > avail_for_ranked) continue;
        kept_ranked_bytes += it.bytes;
        if (it.kind == RankedItem::Kind::dense_layer) {
          scratch.layer_dense_on_device[size_t(it.layer)] = true;
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(it.layer)].kind, it.layer, 0, 0));
        } else if (it.kind == RankedItem::Kind::expert_chunk) {
          const int prev = scratch.layer_resident_experts[size_t(it.layer)];
          scratch.layer_resident_experts[size_t(it.layer)] =
              std::min(facts.memory.layers[size_t(it.layer)].experts, prev + it.expert_count);
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(it.layer)].kind, it.layer,
                                          prev, it.expert_count));
        } else {
          for (int l = 0; l < n_layers; ++l) {
            const auto& lm = facts.memory.layers[size_t(l)];
            if (lm.experts <= 0) continue;
            const int prev = scratch.layer_resident_experts[size_t(l)];
            const int next = std::min(lm.experts, prev + it.expert_count);
            if (next > prev) {
              scratch.layer_resident_experts[size_t(l)] = next;
              kept_names.push_back(item_label(facts, lm.kind, l, prev, next - prev));
            }
          }
        }
      }

      // Evenly space streamed dense transformer layers between resident ones within
      // any partially-kept tied-score group (Addendum: local overlap in LayerRing).
      {
        size_t i = 0;
        while (i < scratch.items.size()) {
          const auto& first = scratch.items[i];
          const bool is_dense_tx =
              (first.kind == RankedItem::Kind::dense_layer) &&
              (facts.memory.layers[size_t(first.layer)].kind == interfaces::LayerKind::transformer);
          size_t j = i + 1;
          while (j < scratch.items.size()) {
            const auto& cur = scratch.items[j];
            if (cur.kind != RankedItem::Kind::dense_layer ||
                facts.memory.layers[size_t(cur.layer)].kind != interfaces::LayerKind::transformer ||
                std::abs(cur.score_per_byte - first.score_per_byte) > 1e-12 ||
                cur.in_S != first.in_S || cur.in_N != first.in_N || cur.bytes != first.bytes) {
              break;
            }
            ++j;
          }
          const size_t M = j - i;
          if (is_dense_tx && M > 2) {
            size_t K = 0;
            std::vector<int> group_layers;
            group_layers.reserve(M);
            for (size_t k = i; k < j; ++k) {
              const int l = scratch.items[k].layer;
              group_layers.push_back(l);
              if (scratch.layer_dense_on_device[size_t(l)]) ++K;
            }
            if (K > 0 && K < M) {
              std::sort(group_layers.begin(), group_layers.end());
              for (size_t idx = 0; idx < M; ++idx) {
                const bool keep = (((idx + 1) * K + M - 1) / M) > ((idx * K + M - 1) / M);
                scratch.layer_dense_on_device[size_t(group_layers[idx])] = keep;
              }
            }
          }
          i = j;
        }
      }

      // Propagate shared residency aliases (e.g. tied embed/head).
      for (int l = 0; l < n_layers; ++l) {
        const int owner = scratch.shared_owner[size_t(l)];
        if (owner != l) {
          scratch.layer_dense_on_device[size_t(l)] = scratch.layer_dense_on_device[size_t(owner)];
        }
      }

      kept_names.clear();
      for (int l = 0; l < n_layers; ++l) {
        if (scratch.layer_dense_on_device[size_t(l)]) {
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(l)].kind, l, 0, 0));
        }
        if (scratch.layer_resident_experts[size_t(l)] > 0) {
          kept_names.push_back(item_label(facts, facts.memory.layers[size_t(l)].kind, l, 0,
                                          scratch.layer_resident_experts[size_t(l)]));
        }
      }

      Layout lay;
      auto account_upload = [&](uint64_t bytes, HostMemoryClass lane) {
        if (bytes == 0) return;
        lay.stream_bytes += bytes;
        lay.bus_bytes_per_pass += bytes;  // streams every pass, so per-pass == per-unit here
        if (!lay.transfer_ms) return;
        const auto upload = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lane, double(bytes));
        if (upload.ok) {
          *lay.transfer_ms += upload.ms;
        } else {
          lay.transfer_ms.reset();
          lay.transfer_missing = upload.missing;
        }
      };
      // Priced but not streamed here: per-pass H2D accounting for the pass's
      // own transfers. Weights and cold experts stream every pass identically,
      // so one lookup stands for every pass (existing pattern above). KV, copy
      // and refinement bytes vary by pass span; they are averaged below.
      auto account_pass_upload = [&](double bytes, HostMemoryClass lane) {
        if (!(bytes > 0.0)) return;
        lay.bus_bytes_per_pass += uint64_t(std::ceil(bytes));
        if (!lay.transfer_ms) return;
        const auto upload = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lane, bytes);
        if (upload.ok) {
          *lay.transfer_ms += upload.ms;
        } else {
          lay.transfer_ms.reset();
          lay.transfer_missing = upload.missing;
        }
      };
      for (int l = 0; l < n_layers; ++l) {
        const auto& lm = facts.memory.layers[size_t(l)];
        if (!scratch.layer_dense_on_device[size_t(l)] && lm.dense_bytes > 0 && !lm.direct_weight_access) {
          account_upload(lm.dense_bytes, HostMemoryClass::pinned);
        }
        if (lm.experts > 0 && lm.one_expert_bytes > 0 &&
            scratch.layer_cold_paths[size_t(l)] == interfaces::ColdExpertPath::gpu_reads_ram) {
          const int non_res = std::max(0, lm.experts - scratch.layer_resident_experts[size_t(l)]);
          const int max_distinct = std::min(non_res, w * std::max(1, lm.top_k));
          account_upload(uint64_t(max_distinct) * lm.one_expert_bytes, lm.expert_host_class);
        }
      }
      // Scenario B one-queue bus accounting (offload-plan.md section 3): every
      // H2D class of a pass shares the single upload queue in real executor
      // issue order, so B_bus and T(w) sum dense weights, cold experts, host
      // KV reads past the device boundary, low-bit copy staging, exact
      // refinement pairs and the pageable KV ring. New-KV D2H write-back rides
      // the other direction (concurrent H2D+D2H is joint-measured, section 5e).
      // Only pre-existing context (before this unit's first pass) can sit on
      // the host: positions the unit itself produces are in flight, never
      // host-read. Kv and copy bytes are averaged over the unit's passes; the
      // exact per-pass schedule stays the pricer referee.
      {
        const int total_passes = std::max(1, scratch.split.total_passes);
        const int64_t base_ctx =
            (!scratch.split.runs.empty()) ? int64_t(scratch.split.runs.front().start_context) : 0;
        auto layer_dev_pos = [&](int l) -> int {
          if (key.kind == BatchKind::single) {
            const auto kv = state.session_kv.get(key.session);
            const uint64_t layout = kv.layout_index.value_or(key.session);
            if (layout < state.session_kv_layouts.size() &&
                size_t(l) < state.session_kv_layouts[size_t(layout)].size()) {
              return std::max(0, state.session_kv_layouts[size_t(layout)][size_t(l)]);
            }
          }
          return (l >= 0 && size_t(l) < state.residency.size())
                     ? std::max(0, state.residency[size_t(l)].kv_device_positions)
                     : 0;
        };
        auto layer_copy_on_device = [&](int l) -> bool {
          return (l >= 0 && size_t(l) < state.residency.size()) && state.residency[size_t(l)].copy_on_device;
        };
        // Scenario B switch (Sec 3 & Sec 9, first-principles): exact [0, switch)
        // on host crosses full; exact [switch, ctx) only via refine_fetch;
        // each hosted copy crosses full per round past the switch.
        const int64_t sw_pos = int64_t(std::max(0, facts.kv_full_precision_rows));
        for (int l = 0; l < n_layers; ++l) {
          const auto& lm = facts.memory.layers[size_t(l)];
          const int dev = layer_dev_pos(l);
          const bool is_fused = (key.kind == BatchKind::fused_decode);
          // Pre-existing hosted positions read by an average pass. Full
          // attention reads every pre-existing hosted position; a sliding
          // window caps the union by width + window - 1 per pass.
          double kv_hosted_sum = 0.0;
          double copy_hosted_sum = 0.0;
          if ((lm.has_kv && lm.kv_bytes_per_pos > 0) ||
              (lm.host_copy_bytes_per_pos > 0 && !layer_copy_on_device(l))) {
            if (is_fused) {
              for (const auto& req : key.requests) {
                const auto rkv = state.session_kv.get(req.session);
                const int64_t pk = (rkv.filled >= 0) ? rkv.filled : 0;
                const int64_t read_lo =
                    (lm.sliding_window > 0) ? std::max<int64_t>(0, pk + 1 - int64_t(lm.sliding_window)) : 0;
                // All (pk >= switch): copy only from 0, exact 0 (D-independent).
                const int64_t exact_hosted =
                    (pk >= sw_pos)
                        ? 0
                        : std::max<int64_t>(0, std::min(pk, sw_pos) - std::max<int64_t>(int64_t(dev), read_lo));
                kv_hosted_sum += double(exact_hosted);
                const int64_t span_end = pk + int64_t(std::max(0, req.rows));
                if (span_end > sw_pos && pk >= sw_pos && int64_t(dev) < span_end) {
                  // All, unless all-resident: full prefix from 0 (D-independent).
                  const int64_t lo = read_lo > 0 ? read_lo : 0;
                  copy_hosted_sum += double(std::max<int64_t>(0, pk - lo));
                }
                // Both: backend stages copies only in All, so 0; exact below
                // still crosses, refine covers past-switch.
              }
            } else {
              for (const auto& run : scratch.split.runs) {
                for (int k = 0; k < run.count; ++k) {
                  const int64_t ctx_k = int64_t(run.start_context) + int64_t(k) * int64_t(run.width);
                  const int64_t w_k = int64_t(run.width);
                  const int64_t read_lo = (lm.sliding_window > 0)
                                              ? std::max<int64_t>(0, ctx_k + 1 - int64_t(lm.sliding_window))
                                              : 0;
                  // Only positions before this unit's first pass can be on the
                  // host; the window caps the per-pass union.
                  const int64_t pre_existing = std::min(ctx_k, base_ctx);
                  // All (ctx_k >= switch): copy only from 0, exact 0.
                  int64_t exact_hosted = 0;
                  if (ctx_k < sw_pos) {
                    exact_hosted =
                        std::max<int64_t>(0, std::min(pre_existing, sw_pos) - std::max<int64_t>(int64_t(dev), read_lo));
                    if (lm.sliding_window > 0) {
                      exact_hosted = std::min(exact_hosted, w_k + int64_t(lm.sliding_window));
                    }
                  }
                  kv_hosted_sum += double(exact_hosted);
                  // Copies: All stages the full prefix from 0 (D-independent)
                  // unless all-resident; Both stages nothing (backend stages
                  // only in All via reads_copy_only).
                  const int64_t span_end = ctx_k + w_k;
                  if (span_end > sw_pos && ctx_k >= sw_pos && int64_t(dev) < span_end) {
                    const int64_t lo = read_lo > 0 ? read_lo : 0;
                    double cp = double(std::max<int64_t>(0, pre_existing - lo));
                    if (lm.sliding_window > 0) {
                      // Windowed layers cap the staged span; Qwen has none.
                      cp = std::min(cp, double(w_k + int64_t(lm.sliding_window)));
                    }
                    copy_hosted_sum += cp;
                  }
                }
              }
            }
          }
          const double passes = is_fused ? double(std::max<size_t>(1, key.requests.size()))
                                         : double(total_passes);
          if (lm.has_kv && lm.kv_bytes_per_pos > 0 && kv_hosted_sum > 0.0) {
            account_pass_upload(kv_hosted_sum / passes * double(lm.kv_bytes_per_pos),
                                HostMemoryClass::pinned);
          }
          if (lm.host_copy_bytes_per_pos > 0 && !layer_copy_on_device(l) && copy_hosted_sum > 0.0) {
            account_pass_upload(copy_hosted_sum / passes * double(lm.host_copy_bytes_per_pos),
                                HostMemoryClass::pinned);
          }
          if (lm.refine_selection.denom > 0 && lm.refine_selection.kv_heads > 0 && lm.has_kv &&
              lm.kv_bytes_per_pos > 0 && (kv_hosted_sum > 0.0 || copy_hosted_sum > 0.0)) {
            // Exact pairs fetch per pass, via the shared backend selection
            // evaluated at each pass's max read span (same function the
            // backend uses; the ranking-time counts are bounds, the exact
            // pricer refines with measured means). Past the switch only
            // (span_end > switch); exact-everywhere fetches nothing.
            double refine_sum = 0.0;
            if (is_fused) {
              for (const auto& req : key.requests) {
                const auto rkv = state.session_kv.get(req.session);
                const int64_t span_end =
                    (rkv.filled >= 0 ? rkv.filled : 0) + int64_t(std::max(0, req.rows));
                if (span_end <= sw_pos) continue;
                refine_sum += refine_selected_per_row(span_end, lm.refine_selection) *
                              double(std::max(0, req.rows)) * double(lm.kv_bytes_per_pos);
              }
            } else {
              for (const auto& run : scratch.split.runs) {
                for (int k = 0; k < run.count; ++k) {
                  const int64_t span_end =
                      int64_t(run.start_context) + int64_t(k + 1) * int64_t(run.width);
                  if (span_end <= sw_pos) continue;
                  refine_sum += refine_selected_per_row(span_end, lm.refine_selection) *
                                double(run.width) * double(lm.kv_bytes_per_pos);
                }
              }
            }
            account_pass_upload(refine_sum / passes, HostMemoryClass::pinned);
          }
          if (lm.pageable_ring_bytes_per_pass > 0) {
            account_pass_upload(double(lm.pageable_ring_bytes_per_pass), HostMemoryClass::pageable);
          }
        }
      }

      lay.width = w;
      lay.order = order;
      lay.workspace_bytes = ws_bytes;
      lay.ring_bytes = ring_bytes + copy_ring_bytes;
      lay.copy_ring_bytes = copy_ring_bytes;
      lay.copy_ring_bytes = copy_ring_bytes;
      lay.kv_bytes = kv_bytes;
      lay.fixed_scratch_bytes = fixed_scratch;
      lay.resident_bytes = mandatory_bytes + kept_ranked_bytes;
      lay.fits_vram = true;
      lay.mode = mode;
      lay.kept_items = std::move(kept_names);

      lay.plan.layers.resize(size_t(n_layers));
      for (int l = 0; l < n_layers; ++l) {
        lay.plan.layers[size_t(l)] = LayerPlan{
            scratch.layer_dense_on_device[size_t(l)],
            scratch.layer_resident_experts[size_t(l)],
            scratch.layer_cold_paths[size_t(l)],
        };
      }
      lay.plan.rows_per_pass = w;
      lay.plan.order = order;
      lay.plan.own_row_buffers = (ws_bytes > shared_row_buf_bytes) && (shared_row_buf_bytes > 0 || w > 1);
      // Only allocate own_row_buffers if shared_row_buffers is actually smaller than w (when shared > 0).
      if (facts.memory.shared_row_buffers > 0) {
        lay.plan.own_row_buffers = (ws_bytes > shared_row_buf_bytes);
      } else {
        lay.plan.own_row_buffers = false;
      }

      const bool mark_ideal = (mode == SolveMode::optimal);
      lay.plan.moves_before =
          build_moves_before(state.residency, lay.plan.layers, facts, lay.plan.own_row_buffers, ws_bytes, mark_ideal);
      lay.plan.moves_after =
          build_moves_after(lay.plan.layers, next_res, facts, lay.plan.own_row_buffers, ws_bytes, mark_ideal);

      // Record missing backend abilities used by Optimal plan.
      if (mode == SolveMode::optimal) {
        auto scan_moves = [&](const MoveList& ml) {
          for (const auto& step : ml.steps) {
            if (!step.ideal_pcie || step.layer < 0 || size_t(step.layer) >= facts.memory.layers.size()) continue;
            const auto& lm = facts.memory.layers[size_t(step.layer)];
            const bool is_exp =
                (step.action == MoveStep::Action::drop_experts || step.action == MoveStep::Action::bring_in_experts);
            push_missing_unique(missing_abilities_for_w, missing_ability_for_layer(lm.kind, is_exp));
          }
        };
        scan_moves(lay.plan.moves_before);
        scan_moves(lay.plan.moves_after);
        if (!facts.abilities.per_layer_expert_counts && have_moe) {
          int first_e = -1;
          for (int l = 0; l < n_layers; ++l) {
            if (facts.memory.layers[size_t(l)].experts <= 0) continue;
            if (first_e < 0) {
              first_e = lay.plan.layers[size_t(l)].resident_experts;
            } else if (first_e != lay.plan.layers[size_t(l)].resident_experts) {
              push_missing_unique(missing_abilities_for_w, "per_layer_expert_counts");
              break;
            }
          }
        }
        lay.missing_abilities = std::move(missing_abilities_for_w);
      }

      out.push_back(std::move(lay));
    }
  }

  if (out.empty() && missing && missing->empty()) {
    *missing = local_missing.empty() ? "no layout fit within VRAM budget" : local_missing;
  }
}

std::vector<LayoutGenerator::Layout> LayoutGenerator::layouts(const PlanFacts& facts, const PlanState& state,
                                                              const WorkKey& key, const SplitInput& split,
                                                              SolveMode mode, std::string* missing) {
  std::vector<Layout> out;
  LayoutScratch sc;
  sc.reserve(facts.memory.layers.size());
  layouts_into(facts, state, key, split, mode, out, sc, missing);
  return out;
}

std::vector<LayoutGenerator::Layout> LayoutGenerator::layouts(const PlanFacts& facts, const PlanState& state,
                                                              SolveMode mode, std::string* missing) {
  int rep_rows = 1;
  if (facts.forced_width > 0) {
    rep_rows = facts.forced_width;
  } else if (!facts.abilities.kernel_widths.empty()) {
    rep_rows = *std::max_element(facts.abilities.kernel_widths.begin(), facts.abilities.kernel_widths.end());
  }
  const WorkKey wk = make_single_key(rep_rows);
  SplitInput sp;
  sp.rules = facts.split_rules;
  return layouts(facts, state, wk, sp, mode, missing);
}

std::vector<LayerResidency> decode_layout(const PlanFacts& facts, DecodeLayoutReport* report,
                                           LayoutGenerator::SolveMode mode) {
  DecodeLayoutReport local;
  auto fail = [&](const std::string& reason, const std::string& scope = "") -> std::vector<LayerResidency> {
    local.ok = false;
    local.refusal_reason = reason;
    local.missing_scope = scope;
    if (report) *report = local;
    return {};
  };

  const int n_layers = int(facts.memory.layers.size());
  local.vram_budget_bytes = facts.memory.vram_budget_bytes;
  local.kv_full_precision_rows =
      (facts.kv_full_precision_rows < 0) ? 0 : facts.kv_full_precision_rows;
  local.kv_full_precision_rows_source = facts.kv_full_precision_rows_source;
  if (n_layers <= 0) {
    return fail("decode_layout requires non-empty PlanMemoryFacts.layers");
  }

  // Build effective decode round mix (first load -> plain decode: 1 row, 1 token per round).
  std::vector<DecodeRoundMixEntry> mix = facts.decode_round_mix;
  if (mix.empty()) {
    mix.push_back(DecodeRoundMixEntry{1, 1, 1});
    local.used_plain_decode_prior = true;
  }

  int w_max = std::max(1, facts.memory.decode_draft_cap_rows);
  double total_tokens = 0.0;
  for (const auto& m : mix) {
    if (m.round_width > w_max) w_max = m.round_width;
    total_tokens += double(m.rounds) * double(std::max<uint64_t>(1, m.accepted_tokens));
  }
  if (total_tokens <= 0.0) total_tokens = 1.0;
  local.decode_width_max = w_max;

  const uint64_t ws_bytes = workspace_for(facts, w_max, interfaces::PrefillOrder::pass_by_pass);
  const uint64_t fixed_state = facts.memory.fixed_scratch_bytes + facts.memory.committed_state_bytes;
  local.reserved_workspace_bytes = ws_bytes;
  local.reserved_fixed_state_bytes = fixed_state;

  // Compute maximum all-resident bytes (weights + all committed KV chunks) to see if ring slots are needed.
  const int max_ctx = std::max(0, facts.memory.max_ctx);
  const int sess_count = std::max(1, facts.memory.committed_sessions);
  // Fix 2 (Section 3): backend-reported KV device-position granule. No
  // hardcoded constant in core/plan: the granule comes from
  // facts.abilities.kv_mapping_granularity_bytes (backend VMM piece size).
  // KV boundaries are emitted ONLY at multiples of the positions granule or
  // at full context, so quoted device_positions match opened_placement.
  auto kv_positions_granule = [&](int layer) -> int {
    const uint64_t gran_b = facts.abilities.kv_mapping_granularity_bytes;
    if (gran_b == 0 || layer < 0 || size_t(layer) >= facts.memory.layers.size()) return 1;
    const auto& lm = facts.memory.layers[size_t(layer)];
    if (!lm.has_kv || lm.kv_bytes_per_pos == 0) return 1;
    const uint64_t row_b = uint64_t(lm.kv_bytes_per_pos) * uint64_t(sess_count);
    if (row_b == 0) return 1;
    const uint64_t g = std::gcd(gran_b, row_b);
    if (g == 0) return 1;
    const uint64_t p = gran_b / g;
    if (p == 0 || p > uint64_t(INT32_MAX)) return 1;
    return std::max(1, int(p));
  };
  int max_kv_granule = 1;
  for (int l = 0; l < n_layers; ++l) {
    max_kv_granule = std::max(max_kv_granule, kv_positions_granule(l));
  }
  int kv_chunk_pos = std::max(1, facts.memory.kv_chunk_positions);
  if (max_kv_granule > 1 && max_ctx > 0) {
    // Round the ranking chunk up to a multiple of the granule so every
    // emitted boundary (sums of chunks from 0) is granule-aligned; the final
    // full-context boundary is allowed even when max_ctx is not a multiple.
    kv_chunk_pos = ((kv_chunk_pos + max_kv_granule - 1) / max_kv_granule) * max_kv_granule;
    kv_chunk_pos = std::max(1, std::min(kv_chunk_pos, max_ctx));
  }

  uint64_t max_all_resident = 0;
  std::vector<int> shared_owner(size_t(n_layers), -1);
  for (int l = 0; l < n_layers; ++l) {
    const int sh = facts.memory.layers[size_t(l)].shared_residency_layer;
    shared_owner[size_t(l)] = (sh >= 0 && sh < n_layers) ? sh : l;
    const auto& lm = facts.memory.layers[size_t(l)];
    if (shared_owner[size_t(l)] == l) max_all_resident += lm.dense_bytes;
    max_all_resident += uint64_t(lm.experts) * lm.one_expert_bytes;
    if (lm.has_kv && lm.kv_bytes_per_pos > 0 && max_ctx > 0) {
      max_all_resident += uint64_t(max_ctx) * lm.kv_bytes_per_pos * uint64_t(sess_count);
    }
  }

  const bool need_ring =
      facts.memory.ring_slots_always_reserved || (ws_bytes + fixed_state + max_all_resident > facts.memory.vram_budget_bytes);
  const uint64_t ring_bytes =
      need_ring ? (facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots))) : 0;
  // Scenario B copy ring under "ring slots for streamed items": one shared
  // ring when a hosted copy stages chunked (conservative: any layer that may
  // stage chunked, i.e. not forced device-resident).
  uint64_t copy_ring_bytes = 0;
  if (facts.memory.copy_ring_slots > 0 && facts.memory.copy_ring_slot_bytes > 0) {
    for (int l = 0; l < n_layers; ++l) {
      const auto& lm = facts.memory.layers[size_t(l)];
      const int fc = (l >= 0 && size_t(l) < facts.forced_copy_on_device.size())
                         ? facts.forced_copy_on_device[size_t(l)]
                         : -1;
      if (lm.host_copy_bytes_per_pos > 0 && lm.copy_chunks > 1 && fc != 1) {
        copy_ring_bytes = uint64_t(facts.memory.copy_ring_slots) * facts.memory.copy_ring_slot_bytes;
        break;
      }
    }
  }
  const uint64_t reserved = ws_bytes + fixed_state + ring_bytes + copy_ring_bytes;
  if (reserved > facts.memory.vram_budget_bytes) {
    return fail("decode_layout: workspace and committed fixed state exceed VRAM budget");
  }
  // Scenario B numerics switch (Fix 1, Section 3): R0 is solved for this
  // switch value; it never reads its own placement. Clamp to [0, max_ctx];
  // INT32_MAX (or >= max_ctx) means exact everywhere.
  const int kv_switch = std::clamp(facts.kv_full_precision_rows, 0, max_ctx);

  struct DecodeItem {
    enum class Kind { dense, expert_chunk, bundled_expert_chunk, kv_chunk, low_bit_copy };
    Kind kind = Kind::dense;
    int layer = 0;
    int count = 0;
    uint64_t bytes = 0;
    double score_per_byte_per_token = 0.0;
    int tie_order = 0;
  };

  const TimeSource time(facts.speed_table, BatchKind::single);
  std::vector<DecodeItem> items;
  std::vector<DecodeItem> dense_prefix;
  std::vector<LayerResidency> res;
  res.resize(size_t(n_layers));

  // Scenario B solo-vs-joint R0 variants (test/CLI forced runs): weights_only
  // streams dense weights only (copies and exact KV forced resident);
  // kv_copy_only stages KV and copies only (dense weights forced resident).
  const bool solo_weights = facts.decode_solo_mode == PlanFacts::DecodeSoloMode::weights_only;
  const bool solo_kv_copy = facts.decode_solo_mode == PlanFacts::DecodeSoloMode::kv_copy_only;
  auto forced_copy = [&](int l) -> int {
    return (l >= 0 && size_t(l) < facts.forced_copy_on_device.size()) ? facts.forced_copy_on_device[size_t(l)]
                                                                      : -1;
  };
  auto forced_kv = [&](int l) -> int {
    return (l >= 0 && size_t(l) < facts.forced_kv_device_positions.size())
               ? facts.forced_kv_device_positions[size_t(l)]
               : -1;
  };

  // Forced dense transformer ordinals (--gpu-layers / forced_resident_layers).
  std::vector<int> dense_ord(size_t(n_layers), -1);
  if (facts.forced_resident_layers >= 0) {
    int ord = 0;
    for (int l = 0; l < n_layers; ++l) {
      const auto& lm = facts.memory.layers[size_t(l)];
      if (lm.kind == interfaces::LayerKind::transformer && lm.dense_bytes > 0 && shared_owner[size_t(l)] == l) {
        dense_ord[size_t(l)] = ord++;
      }
    }
  }

  uint64_t forced_bytes = 0;
  uint64_t mandatory_weight_bytes = 0;

  // Helper: PCIe H2D ms per single round weight/KV read.
  auto read_pcie_ms = [&](HostMemoryClass cls, uint64_t bytes, std::string* miss) -> double {
    if (bytes == 0) return 0.0;
    const TransferBound tb = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, cls, double(bytes));
    if (!tb.ok) {
      if (miss) *miss = tb.missing;
      return -1.0;
    }
    return tb.ms;
  };

  // 1. Dense weight items.
  for (int l = 0; l < n_layers; ++l) {
    if (shared_owner[size_t(l)] != l) continue;
    const auto& lm = facts.memory.layers[size_t(l)];
    if (lm.dense_bytes == 0) continue;

    if (solo_kv_copy) {
      // Solo KV/copy staging: dense weights forced resident (refuses honestly
      // when they no longer fit beside workspace, fixed state and KV/copies).
      res[size_t(l)].dense_on_device = true;
      forced_bytes += lm.dense_bytes;
      mandatory_weight_bytes += lm.dense_bytes;
      continue;
    }

    if (facts.forced_resident_layers >= 0 && dense_ord[size_t(l)] >= 0) {
      if (dense_ord[size_t(l)] < facts.forced_resident_layers) {
        res[size_t(l)].dense_on_device = true;
        forced_bytes += lm.dense_bytes;
        mandatory_weight_bytes += lm.dense_bytes;
      }
      continue;
    }

    if (!backend_can_place_at_load(facts.abilities, lm.kind, false)) {
      continue;
    }

    double sum_ms = 0.0;
    for (int ll = 0; ll < n_layers; ++ll) {
      if (shared_owner[size_t(ll)] != l) continue;
      const auto& sh_lm = facts.memory.layers[size_t(ll)];
      if (sh_lm.dense_bytes == 0) continue;
      for (const auto& rm : mix) {
        uint64_t read_b = sh_lm.dense_bytes;
        if (sh_lm.direct_weight_access && sh_lm.embed_row_bytes > 0.0) {
          read_b = uint64_t(std::max(1.0, double(rm.round_width) * sh_lm.embed_row_bytes));
        }
        std::string miss;
        const double ms = read_pcie_ms(sh_lm.dense_host_class, read_b, &miss);
        if (ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
        sum_ms += double(rm.rounds) * ms;
      }
    }
    const double score = (sum_ms / total_tokens) / double(lm.dense_bytes);
    const DecodeItem item{DecodeItem::Kind::dense, l, 1, lm.dense_bytes, score, l};
    if (facts.abilities.dense_prefix_only_at_load && lm.kind == interfaces::LayerKind::transformer) {
      dense_prefix.push_back(item);
    } else {
      items.push_back(item);
    }
  }

  // 2. MoE expert chunks (bundled if !per_layer_expert_counts_at_load && !per_layer_expert_counts).
  const bool bundle_at_load =
      !facts.abilities.per_layer_expert_counts_at_load && !facts.abilities.per_layer_expert_counts;
  if (solo_kv_copy) {
    // Solo KV/copy staging: all routed experts forced resident.
    for (int l = 0; l < n_layers; ++l) {
      const auto& lm = facts.memory.layers[size_t(l)];
      if (lm.experts > 0 && lm.one_expert_bytes > 0) {
        res[size_t(l)].resident_experts = lm.experts;
        forced_bytes += uint64_t(lm.experts) * lm.one_expert_bytes;
        mandatory_weight_bytes += uint64_t(lm.experts) * lm.one_expert_bytes;
      }
    }
  } else if (bundle_at_load) {
    int max_exp = 0;
    int min_g = std::numeric_limits<int>::max();
    bool any_moe = false;
    for (const auto& lm : facts.memory.layers) {
      if (lm.experts > 0 && lm.one_expert_bytes > 0) {
        any_moe = true;
        max_exp = std::max(max_exp, lm.experts);
        min_g = std::min(min_g, std::max(1, lm.expert_move_granularity));
      }
    }
    if (any_moe) {
      const int g = std::max(1, min_g);
      for (int k = 0; k < max_exp; k += g) {
        uint64_t sum_b = 0;
        double sum_ms = 0.0;
        for (int l = 0; l < n_layers; ++l) {
          const auto& lm = facts.memory.layers[size_t(l)];
          if (lm.experts <= k || lm.one_expert_bytes == 0) continue;
          const int cnt = std::min(g, lm.experts - k);
          const uint64_t b = uint64_t(cnt) * lm.one_expert_bytes;
          sum_b += b;
          std::string miss;
          const double chunk_ms = read_pcie_ms(lm.expert_host_class, b, &miss);
          if (chunk_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
          const double hit = layer_expert_hit_rate(facts, l, lm);
          for (const auto& rm : mix) {
            const double p_round = std::min(1.0, double(rm.round_width) * hit);
            sum_ms += double(rm.rounds) * p_round * chunk_ms;
          }
        }
        const double tie_decay = 1.0 - 1e-12 * double(k + 1);
        items.push_back(DecodeItem{DecodeItem::Kind::bundled_expert_chunk, -1, g, sum_b,
                                   ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, sum_b))) * tie_decay,
                                   n_layers + k});
      }
    }
  } else {
    for (int l = 0; l < n_layers; ++l) {
      const auto& lm = facts.memory.layers[size_t(l)];
      if (lm.experts <= 0 || lm.one_expert_bytes == 0) continue;
      const int g = std::max(1, lm.expert_move_granularity);
      const double hit = layer_expert_hit_rate(facts, l, lm);
      for (int k = 0; k < lm.experts; k += g) {
        const int cnt = std::min(g, lm.experts - k);
        const uint64_t b = uint64_t(cnt) * lm.one_expert_bytes;
        std::string miss;
        const double chunk_ms = read_pcie_ms(lm.expert_host_class, b, &miss);
        if (chunk_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
        double sum_ms = 0.0;
        for (const auto& rm : mix) {
          const double p_round = std::min(1.0, double(rm.round_width) * hit);
          sum_ms += double(rm.rounds) * p_round * chunk_ms;
        }
        const double tie_decay = 1.0 - 1e-12 * double(k + 1);
        items.push_back(DecodeItem{DecodeItem::Kind::expert_chunk, l, cnt, b,
                                   ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, b))) * tie_decay,
                                   l * 1024 + k});
      }
    }
  }

  // 3. Per-layer KV chunks (Section 7 & 9).
  // Forced KV boundaries and solo-weights residency bypass the chunk ranking;
  // their bytes join kept_kv_bytes below.
  uint64_t forced_kv_bytes = 0;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lm = facts.memory.layers[size_t(l)];
    if (!lm.has_kv || lm.kv_bytes_per_pos == 0 || max_ctx <= 0) continue;
    const int fkv = forced_kv(l);
    if (fkv >= 0) {
      // Forced neighbour: this layer's KV boundary is set, not competed for.
      // Fix 2: align to the backend-reported granule (or full context) so the
      // quote matches opened_placement (e.g. D262500 -> D262144).
      int kept = std::min(max_ctx, fkv);
      const int g = kv_positions_granule(l);
      if (kept < max_ctx && g > 1) {
        kept = (kept / g) * g;
      }
      res[size_t(l)].kv_device_positions = kept;
      forced_kv_bytes += uint64_t(kept) * lm.kv_bytes_per_pos * uint64_t(sess_count);
      continue;
    }
    if (solo_weights) {
      // Solo weights streaming: exact KV forced resident up to the switch
      // (past-switch exact has only fetch value; the copy covers it).
      int keep = std::min(max_ctx, kv_switch);
      const int g = kv_positions_granule(l);
      if (keep < max_ctx && g > 1) {
        keep = (keep / g) * g;
      }
      res[size_t(l)].kv_device_positions = keep;
      forced_kv_bytes += uint64_t(keep) * lm.kv_bytes_per_pos * uint64_t(sess_count);
      continue;
    }
    double read_frac = 1.0;
    if (lm.sliding_window > 0 && lm.sliding_window < max_ctx) {
      read_frac = double(lm.sliding_window) / double(max_ctx);
    } else if (lm.qsa_sparse_positions > 0 && lm.qsa_sparse_positions < max_ctx) {
      read_frac = double(lm.qsa_sparse_positions) / double(max_ctx);
    }
    // Switch-aware exact-KV value (Fix 1, Section 3): positions below the
    // switch read exactly every round (full chunk bytes); positions at/past
    // the switch read through the low-bit copy, so keeping them saves only
    // the refinement fetches (selected pairs) for their share of the hosted
    // region. Exact past the switch therefore leaves the device first.
    const int hosted_total = std::max(0, max_ctx - kv_switch);
    double fetch_per_row = 0.0;
    if (hosted_total > 0 && lm.refine_selection.denom > 0 && lm.refine_selection.kv_heads > 0 &&
        lm.kv_bytes_per_pos > 0) {
      fetch_per_row = refine_selected_per_row(int64_t(max_ctx), lm.refine_selection);
    }
    for (int pos = 0; pos < max_ctx; pos += kv_chunk_pos) {
      const int cnt = std::min(kv_chunk_pos, max_ctx - pos);
      const uint64_t b = uint64_t(cnt) * lm.kv_bytes_per_pos * uint64_t(sess_count);
      const int exact_cnt = std::clamp(kv_switch - pos, 0, cnt);
      const int past_cnt = cnt - exact_cnt;
      double sum_ms = 0.0;
      std::string miss;
      if (exact_cnt > 0) {
        const uint64_t eb = uint64_t(exact_cnt) * lm.kv_bytes_per_pos * uint64_t(sess_count);
        const double kv_ms = read_pcie_ms(HostMemoryClass::pinned, eb, &miss);
        if (kv_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
        for (const auto& rm : mix) {
          sum_ms += double(rm.rounds) * read_frac * kv_ms;
        }
      }
      if (past_cnt > 0) {
        // Past-switch share of the per-round refinement fetches. Zero when
        // refinement is disabled (copy alone): no value, leaves first.
        if (fetch_per_row > 0.0 && hosted_total > 0) {
          const double fetch_bytes =
              fetch_per_row * double(lm.kv_bytes_per_pos) * double(past_cnt) / double(hosted_total);
          if (fetch_bytes > 0.0) {
            const double fms = read_pcie_ms(HostMemoryClass::pinned, fetch_bytes, &miss);
            if (fms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
            for (const auto& rm : mix) {
              sum_ms += double(rm.rounds) * read_frac * fms;
            }
          }
        }
      }
      const double tie_decay = 1.0 - 1e-12 * double(pos + 1);
      items.push_back(DecodeItem{DecodeItem::Kind::kv_chunk, l, cnt, b,
                                 ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, b))) * tie_decay,
                                 l * 10000 + pos});
    }
  }

  // 3b. Per-layer low-bit copies, one whole copy per attention layer (Sec 9).
  // A hosted copy is scanned in full every round (read_frac = 1.0), so its
  // score is the full-copy scan cost per byte per committed token, competing
  // directly against dense weights and KV position chunks.
  uint64_t forced_copy_bytes = 0;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lm = facts.memory.layers[size_t(l)];
    if (lm.host_copy_bytes_per_pos == 0 || max_ctx <= 0) continue;
    const uint64_t b = uint64_t(max_ctx) * lm.host_copy_bytes_per_pos * uint64_t(sess_count);
    if (b == 0) continue;
    const int fc = forced_copy(l);
    if (fc > 0 || solo_weights) {
      // Forced (or solo-weights) resident copy: kept whole, not competed for.
      res[size_t(l)].copy_on_device = true;
      forced_copy_bytes += b;
      continue;
    }
    if (fc == 0) continue;  // forced host copy: stays out, not an item
    std::string miss;
    const double copy_ms = read_pcie_ms(HostMemoryClass::pinned, b, &miss);
    if (copy_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
    double sum_ms = 0.0;
    for (const auto& rm : mix) {
      sum_ms += double(rm.rounds) * copy_ms;
    }
    const double tie_decay = 1.0 - 1e-12 * double(n_layers + l + 1);
    items.push_back(DecodeItem{DecodeItem::Kind::low_bit_copy, l, 1, b,
                               ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, b))) * tie_decay,
                               // After every KV chunk: exact KV read through the
                               // low-bit scan leaves the device first (only the
                               // selected pairs cross), so KV chunks of all
                               // layers outrank every whole copy on ties.
                               n_layers * 10000 + l});
  }

  if (reserved + forced_bytes + forced_kv_bytes + forced_copy_bytes > facts.memory.vram_budget_bytes) {
    return fail("decode_layout: forced resident layers exceed VRAM budget");
  }

  uint64_t avail_base =
      facts.memory.vram_budget_bytes - reserved - forced_bytes - forced_kv_bytes - forced_copy_bytes;
  const auto higher_rank = [](const DecodeItem& a, const DecodeItem& b) {
    if (a.score_per_byte_per_token != b.score_per_byte_per_token) {
      return a.score_per_byte_per_token > b.score_per_byte_per_token;
    }
    return a.tie_order < b.tie_order;
  };

  struct FillOut {
    std::vector<LayerResidency> res;
    uint64_t kept_weight = 0;
    uint64_t kept_kv = 0;
    uint64_t kept_copy = 0;
    uint64_t avail_left = 0;
  };
  // One greedy fill pass. Executable mode skips whole-copy items here: copies
  // are decided as one backend-ordered count afterwards (prefix pass below),
  // which is what open_layout/flyx_seq_layout accept without an ABI bump.
  // Optimal mode interleaves copies freely per layer (Section 9).
  auto run_fill = [&](const std::vector<DecodeItem>& work_items, const std::vector<DecodeItem>& prefix_items,
                       bool skip_copies) -> FillOut {
    FillOut out;
    out.res = res;
    out.kept_weight = mandatory_weight_bytes;
    out.kept_kv = forced_kv_bytes;
    out.kept_copy = forced_copy_bytes;
    uint64_t avail = avail_base;
    std::vector<DecodeItem> ranked = work_items;
    std::vector<DecodeItem> ranked_prefix = prefix_items;
    std::sort(ranked.begin(), ranked.end(), higher_rank);
    size_t next_item = 0, next_dense = 0;
    while (next_item < ranked.size() || next_dense < ranked_prefix.size()) {
      // Only the next layer of a prefix is eligible. Ranking later layers too early can discard them before
      // their predecessors are placed, even with enough memory for all of them.
      const bool take_dense =
          next_dense < ranked_prefix.size() &&
          (next_item == ranked.size() || higher_rank(ranked_prefix[next_dense], ranked[next_item]));
      const auto& it = take_dense ? ranked_prefix[next_dense++] : ranked[next_item++];
      if (it.kind == DecodeItem::Kind::low_bit_copy && skip_copies) continue;
      if (it.bytes > avail) {
        if (take_dense) next_dense = prefix_items.size();
        continue;
      }
      avail -= it.bytes;
      switch (it.kind) {
        case DecodeItem::Kind::dense:
          out.res[size_t(it.layer)].dense_on_device = true;
          out.kept_weight += it.bytes;
          break;
        case DecodeItem::Kind::expert_chunk:
          out.res[size_t(it.layer)].resident_experts =
              std::min(facts.memory.layers[size_t(it.layer)].experts,
                       out.res[size_t(it.layer)].resident_experts + it.count);
          out.kept_weight += it.bytes;
          break;
        case DecodeItem::Kind::bundled_expert_chunk:
          for (int l = 0; l < n_layers; ++l) {
            const auto& lm = facts.memory.layers[size_t(l)];
            if (lm.experts > 0) {
              out.res[size_t(l)].resident_experts =
                  std::min(lm.experts, out.res[size_t(l)].resident_experts + it.count);
            }
          }
          out.kept_weight += it.bytes;
          break;
        case DecodeItem::Kind::kv_chunk:
          out.res[size_t(it.layer)].kv_device_positions =
              std::min(max_ctx, out.res[size_t(it.layer)].kv_device_positions + it.count);
          out.kept_kv += it.bytes;
          break;
        case DecodeItem::Kind::low_bit_copy:
          // Whole low-bit copy at a time: a layer's copy is kept or not, never
          // partially (Section 9). The bytes join the weight-family ledger; the
          // copy's own placement rides LayerResidency::copy_on_device.
          out.res[size_t(it.layer)].copy_on_device = true;
          out.kept_copy += it.bytes;
          out.kept_weight += it.bytes;
          break;
      }
    }
    for (int l = 0; l < n_layers; ++l) {
      const int owner = shared_owner[size_t(l)];
      if (owner != l) out.res[size_t(l)].dense_on_device = out.res[size_t(owner)].dense_on_device;
    }
    out.avail_left = avail;
    return out;
  };

  auto copy_bytes_of = [&](int l) -> uint64_t {
    const auto& lm = facts.memory.layers[size_t(l)];
    if (lm.host_copy_bytes_per_pos == 0 || max_ctx <= 0) return 0;
    return uint64_t(max_ctx) * lm.host_copy_bytes_per_pos * uint64_t(sess_count);
  };

  const bool executable = (mode == LayoutGenerator::SolveMode::executable);
  FillOut picked = run_fill(items, dense_prefix, /*skip_copies=*/executable);
  uint64_t optimal_copy_bytes = picked.kept_copy;
  if (executable) {
    // Optimal numbers for the gap record: free per-layer copies.
    optimal_copy_bytes = run_fill(items, dense_prefix, /*skip_copies=*/false).kept_copy;
    // Executable copy rule: one count of hosted copies in backend order
    // (layer order), the form open_layout/flyx_seq_layout accept today.
    // Forced copies (forced_copy/solo) bypass the order as explicit overrides.
    uint64_t avail = picked.avail_left;
    for (int l = 0; l < n_layers; ++l) {
      const uint64_t b = copy_bytes_of(l);
      if (b == 0 || picked.res[size_t(l)].copy_on_device) continue;
      if (b > avail) break;  // prefix ends: later layers stay host copies
      picked.res[size_t(l)].copy_on_device = true;
      avail -= b;
      picked.kept_copy += b;
      picked.kept_weight += b;
    }
    picked.avail_left = avail;
  }

  for (int l = 0; l < n_layers; ++l) {
    const int owner = shared_owner[size_t(l)];
    if (owner != l) picked.res[size_t(l)].dense_on_device = picked.res[size_t(owner)].dense_on_device;
  }

  local.ok = true;
  local.resident_weight_bytes = picked.kept_weight;
  local.resident_kv_bytes = picked.kept_kv;
  local.resident_copy_bytes = picked.kept_copy;
  local.optimal_copy_bytes = optimal_copy_bytes;
  local.copy_prefix_gap = executable && (optimal_copy_bytes != picked.kept_copy);
  local.vram_used_bytes = reserved + picked.kept_weight + picked.kept_kv;
  if (report) *report = local;
  return picked.res;
}

}  // namespace flyx::plan
