// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// LayoutGenerator & decode_layout (2D offload, Sections 3, 9, 13): definitions.
#include "core/plan/layout_generator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <string>

#include "core/plan/move_cost.h"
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
    case interfaces::LayerKind::embed: return abilities.move_embed_at_runtime || abilities.move_embed_head_at_runtime;
    case interfaces::LayerKind::head: return abilities.move_head_at_runtime || abilities.move_embed_head_at_runtime;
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
                                      LayoutGenerator::SolveMode mode,
                                      std::optional<interfaces::ColdExpertPath> fixed_path = {}) {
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
        const double pass_prob = decode_distinct_probability(run.width, hit_rate);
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
          const double pass_prob = decode_distinct_probability(run.width, hit_rate);
          pcie_total += double(run.count) * pass_prob * tb.ms;
        }
        return std::min(total, pcie_total);
      }
      return total;
    }
    return -1.0;
  };

  std::vector<interfaces::ColdExpertPath> candidates;
  if (fixed_path) {
    candidates.push_back(*fixed_path);
  } else if (mode == LayoutGenerator::SolveMode::optimal) {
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
  if (const auto measured = grow ? lm.dense_bring_in_ms : lm.dense_drop_ms) return *measured;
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
  if (!grow && lm.expert_has_host_copy && (use_ideal_pcie || lm.expert_device_pages_by_count.empty())) return 0.0;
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

std::vector<LayoutGenerator::Layout> LayoutGenerator::prefill_loans(
    const PlanFacts& facts, const OffloadPlan& opened, int64_t signed_room, const WorkKey& key,
    const SplitInput& split, SessionKvState session_kv, SolveMode mode) {
  std::vector<Layout> out;
  // Room now, and the deficit every release covers before it adds room (a reserve above free memory).
  const uint64_t device_room = signed_room > 0 ? uint64_t(signed_room) : 0;
  const uint64_t deficit = signed_room < 0 ? uint64_t(-signed_room) : 0;
  if (key.kind != BatchKind::single || split.decode_round || opened.layers.size() != facts.memory.layers.size()) {
    return out;
  }
  const bool ideal = mode == SolveMode::optimal;
  const bool move_experts = facts.abilities.move_experts_at_runtime && facts.abilities.per_layer_expert_counts;

  const TimeSource time(facts.speed_table, key.kind);
  std::vector<LayerResidency> home;
  for (const auto& layer : opened.layers) home.push_back({layer.dense_on_device, layer.resident_experts, 0});
  const auto& layers = facts.memory.layers;
  std::vector<std::vector<size_t>> aliases(layers.size());
  for (size_t l = 0; l < layers.size(); ++l) {
    const int owner = layers[l].shared_residency_layer;
    if (owner >= 0 && size_t(owner) != l && size_t(owner) < layers.size()) aliases[size_t(owner)].push_back(l);
  }

  for (const auto& ws : facts.memory.workspaces) {
    const int forced_width = split.only_rows_per_pass > 0 ? split.only_rows_per_pass : facts.forced_width;
    if ((!ws.sub_rows && (ws.order != opened.order || ws.rows_per_pass <= facts.memory.shared_row_buffers)) ||
        (forced_width > 0 && ws.rows_per_pass != forced_width) ||
        (forced_width == 0 && (ws.rows_per_pass > key.rows || (!ws.sub_rows && ws.bytes <= device_room)))) continue;
    CompressedSplit passes;
    SplitInput geometry = split;
    if (ws.sub_rows) geometry.rules = explicit_workspace_rules(split.rules, ws.rows_per_pass);
    split_passes_compressed_into(key, ws.rows_per_pass, geometry, passes, session_kv);
    if (!passes.valid || passes.runs.empty()) continue;
    const uint64_t needed = ws.bytes - std::min(ws.bytes, device_room) + deficit;

    struct Release {
      RankedItem item;
      int next = -1;
    };
    std::vector<Release> items;
    std::vector<int> first_releases;
    int cheapest_dense = -1;
    for (size_t l = 0; l < layers.size(); ++l) {
      const auto& layer = layers[l];
      if (layer.shared_residency_layer >= 0 && size_t(layer.shared_residency_layer) != l) continue;
      if (home[l].dense_on_device && layer.dense_bytes &&
          (ideal || (layer.dense_movable && backend_can_move_at_runtime(facts.abilities, layer.kind, false)))) {
        double read_ms = dense_non_resident_pass_ms(layer, passes, time, nullptr);
        for (const auto alias : aliases[l]) {
          const double visit = dense_non_resident_pass_ms(layers[alias], passes, time, nullptr);
          if (read_ms < 0 || visit < 0) { read_ms = -1; break; }
          read_ms += visit;
        }
        const double drop = dense_move_ms(layer, false, time, nullptr);
        const double back = dense_move_ms(layer, true, time, nullptr);
        if (read_ms >= 0 && drop >= 0 && back >= 0) {
          RankedItem item;
          item.layer = int(l);
          item.bytes = layer.dense_bytes;
          item.score_per_byte = (read_ms + drop + back) / double(item.bytes);
          const int index = int(items.size());
          if (cheapest_dense < 0 || item.score_per_byte < items[cheapest_dense].item.score_per_byte)
            cheapest_dense = index;
          first_releases.push_back(index);
          items.push_back({item});
        }
      }

      const int held = home[l].resident_experts;
      if ((!ideal && !move_experts) || !layer.experts_movable || !layer.one_expert_bytes || held <= 0) continue;
      const int quantum = std::max(1, layer.expert_move_granularity);
      const uint64_t bytes = uint64_t(quantum) * layer.one_expert_bytes;
      double read_ms = evaluate_layer_cold_path(facts, int(l), layer, quantum, passes, time, SolveMode::executable,
                                               opened.layers[l].cold_path)
                           .per_expert_chunk_pass_ms;
      if (read_ms < 0) continue;
      for (const size_t alias : aliases[l]) {
        const auto& tied = layers[alias];
        const auto price = evaluate_layer_cold_path(facts, int(alias), tied, quantum, passes, time, SolveMode::executable,
                                                    opened.layers[alias].cold_path);
        if (!tied.experts_movable || home[alias].resident_experts != held || price.per_expert_chunk_pass_ms < 0) {
          read_ms = -1;
          break;
        }
        read_ms += price.per_expert_chunk_pass_ms;
      }
      if (read_ms < 0) continue;

      // Every item's cost is the work it adds to this request plus its outward and return moves.
      int previous = -1;
      for (int end = held; end > 0;) {
        const int start = layer.previous_expert_count(end);
        const uint64_t item_bytes = layer.expert_move_bytes(end, start);
        if (!item_bytes) break;
        const double drop_ms = expert_move_ms(layer, item_bytes, false, !move_experts, time, nullptr);
        const double return_ms = expert_move_ms(layer, item_bytes, true, !move_experts, time, nullptr);
        if (drop_ms < 0 || return_ms < 0) break;
        RankedItem item;
        item.kind = RankedItem::Kind::expert_chunk;
        item.layer = int(l);
        item.expert_offset = start;
        item.expert_count = end - start;
        item.bytes = item_bytes;
        item.score_per_byte = read_ms / double(bytes) + (drop_ms + return_ms) / double(item_bytes);
        const int index = int(items.size());
        if (previous < 0) first_releases.push_back(index);
        else items[previous].next = index;
        items.push_back({item});
        previous = index;
        end = start;
      }
    }
    auto pack = [&](bool stream_dense) {
      Layout loan;
      loan.plan = opened;
      loan.mode = mode;
      uint64_t released = 0;
      uint64_t pinned = 0;
      uint64_t expert_released = 0;
      auto release = [&](const RankedItem& item) {
        const size_t l = size_t(item.layer);
        const bool dense = item.kind == RankedItem::Kind::dense_layer;
        if (dense ? !loan.plan.layers[l].dense_on_device
                  : loan.plan.layers[l].resident_experts != item.expert_offset + item.expert_count) return false;
        const bool host_copy = dense ? layers[l].dense_has_host_copy : layers[l].expert_has_host_copy;
        const bool uses_pool = !dense && split.pinned_expert_move_room.has_value();
        if (uses_pool && item.bytes > *split.pinned_expert_move_room - expert_released) return false;
        if (!uses_pool && !host_copy && split.pinned_move_room &&
            item.bytes > *split.pinned_move_room - std::min(pinned, *split.pinned_move_room)) return false;
        if (dense && ws.sub_rows && !layers[l].direct_weight_access && !facts.memory.ring_slots_always_reserved &&
            facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots)) > device_room)
          return false;
        if (uses_pool) expert_released += item.bytes;
        else if (!host_copy) pinned += item.bytes;
        if (dense) {
          loan.plan.layers[l].dense_on_device = false;
          for (const size_t alias : aliases[l]) loan.plan.layers[alias].dense_on_device = false;
          if (!backend_can_move_at_runtime(facts.abilities, layers[l].kind, false))
            push_missing_unique(loan.missing_abilities, missing_ability_for_layer(layers[l].kind, false));
          if (!layers[l].direct_weight_access && !facts.memory.ring_slots_always_reserved)
            loan.ring_bytes = facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots));
        } else {
          loan.plan.layers[l].resident_experts = item.expert_offset;
          for (const size_t alias : aliases[l]) loan.plan.layers[alias].resident_experts = item.expert_offset;
          if (!move_experts) push_missing_unique(loan.missing_abilities, "runtime_expert_move");
        }
        released += item.bytes;
        return true;
      };
      if (stream_dense && cheapest_dense >= 0) release(items[cheapest_dense].item);
      using RankedRelease = std::pair<double, int>;
      std::priority_queue<RankedRelease, std::vector<RankedRelease>, std::greater<>> ready;
      for (const int index : first_releases) ready.emplace(items[index].item.score_per_byte, index);
      // A layer can release only its currently exposed expert pages. A larger
      // inner page group can rank ahead of its predecessor but remains backed
      // until the predecessor has moved.
      while (!ready.empty() && released < needed + loan.ring_bytes) {
        const int index = ready.top().second;
        ready.pop();
        const auto& candidate = items[index];
        if (release(candidate.item) && candidate.next >= 0)
          ready.emplace(items[candidate.next].item.score_per_byte, candidate.next);
      }
      if (released < needed + loan.ring_bytes) return;
      loan.width = loan.plan.rows_per_pass = ws.rows_per_pass;
      loan.order = loan.plan.order = ws.order;
      loan.plan.sub_rows = ws.sub_rows;
      loan.plan.carried_bytes_per_row = ws.carried_bytes_per_row;
      loan.workspace_bytes = ws.bytes;
      loan.fits_vram = true;
      loan.plan.own_row_buffers = true;
      loan.plan.moves_before = build_moves_before(home, loan.plan.layers, facts, true, ws.bytes, ideal);
      loan.plan.moves_after = build_moves_after(loan.plan.layers, home, facts, true, ws.bytes, ideal);
      if (out.empty() || !same_plan_layout(out.back().plan, loan.plan)) out.push_back(std::move(loan));
    };
    pack(false);
    if (!ws.sub_rows && cheapest_dense >= 0) pack(true);
  }
  return out;
}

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
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_experts, int(l), s.resident_experts,
                                   to_L[l].resident_experts, lm.expert_move_bytes(s.resident_experts, to_L[l].resident_experts),
                                   lm.expert_has_host_copy,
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
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_experts, int(l), s.resident_experts,
                                   to_L[l].resident_experts, lm.expert_move_bytes(s.resident_experts, to_L[l].resident_experts),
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
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::drop_experts, int(l), from_L[l].resident_experts,
                                   dst.resident_experts,
                                   lm.expert_move_bytes(from_L[l].resident_experts, dst.resident_experts),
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
      const bool ideal = mark_ideal_pcie && !backend_can_move_at_runtime(facts.abilities, lm.kind, true);
      out.steps.push_back(MoveStep{MoveStep::Action::bring_in_experts, int(l), from_L[l].resident_experts,
                                   dst.resident_experts, lm.expert_move_bytes(from_L[l].resident_experts, dst.resident_experts),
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

  // Determine canonical transformer ordinals when forced_resident_layers >= 0 or a prefix is pinned.
  std::vector<int> dense_ordinal(size_t(n_layers), -1);
  if (facts.forced_resident_layers >= 0 || facts.min_resident_layers > 0) {
    int ord = 0;
    for (int l = 0; l < n_layers; ++l) {
      if (facts.memory.layers[size_t(l)].kind == interfaces::LayerKind::transformer &&
          facts.memory.layers[size_t(l)].dense_bytes > 0 && scratch.shared_owner[size_t(l)] == l) {
        dense_ordinal[size_t(l)] = ord++;
      }
    }
  }

  std::string local_missing;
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
      // Movable embed/head bytes inside all_items_bytes. They are read from host memory in place and never
      // pass through the weight ring, so leaving them out must not make the ring necessary.
      uint64_t direct_access_bytes = 0;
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
        // A pinned layer (min_resident_layers: its adapters) stays whatever the solver would prefer.
        const bool pinned_dense = dense_ordinal[size_t(l)] >= 0 && dense_ordinal[size_t(l)] < facts.min_resident_layers;
        if (pinned_dense && !forced_dense) {
          mandatory_bytes += lm.dense_bytes;
          all_items_bytes += lm.dense_bytes;
          scratch.layer_dense_on_device[size_t(l)] = true;
          continue;
        }
        if (forced_dense) {
          const bool keep = dense_ordinal[size_t(l)] < std::max(facts.forced_resident_layers, facts.min_resident_layers);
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
        if (lm.direct_weight_access) direct_access_bytes += lm.dense_bytes;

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
              lm.experts_movable &&
              ((mode == SolveMode::optimal) || backend_can_move_at_runtime(facts.abilities, lm.kind, true));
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
      const uint64_t base_fixed = ws_bytes + kv_bytes + fixed_scratch;
      const uint64_t ring_if_needed =
          facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots));
      const uint64_t ring_items_bytes = all_items_bytes - std::min(all_items_bytes, direct_access_bytes);
      const bool all_fit_without_ring =
          !facts.memory.ring_slots_always_reserved && (base_fixed + ring_items_bytes <= facts.memory.vram_budget_bytes);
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

      // No ring is reserved because every ring-fed item fits resident. Keep them all before an embed/head
      // read in place competes for the remaining room, or a layer dropped for it would stream through no ring.
      if (all_fit_without_ring && direct_access_bytes > 0 && base_fixed + all_items_bytes > facts.memory.vram_budget_bytes) {
        std::stable_partition(scratch.items.begin(), scratch.items.end(), [&](const RankedItem& item) {
          return !(item.kind == RankedItem::Kind::dense_layer && facts.memory.layers[size_t(item.layer)].direct_weight_access);
        });
      }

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
        if (!lay.transfer_ms) return;
        const auto upload = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, lane, double(bytes));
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

      lay.width = w;
      lay.order = order;
      lay.workspace_bytes = ws_bytes;
      lay.ring_bytes = ring_bytes;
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

std::vector<LayerPlan> fill_decode_expert_room(const PlanFacts& facts, const OffloadPlan& opened,
                                               uint64_t device_room) {
  const auto& memory = facts.memory.layers;
  auto layers = opened.layers;
  if (!facts.abilities.move_experts_at_runtime || !facts.abilities.per_layer_expert_counts ||
      memory.size() != layers.size()) return layers;
  const auto mix = decode_rounds(facts);
  CompressedSplit rounds;
  for (const auto& entry : mix)
    rounds.runs.push_back({0, entry.round_width, int(std::min<uint64_t>(entry.rounds, std::numeric_limits<int>::max())), 0,
                           WorkPhase::decode, true, {}});
  const TimeSource time(facts.speed_table, BatchKind::single);
  std::vector<double> saved(memory.size(), -1.0);
  for (size_t l = 0; l < memory.size(); ++l) {
    const auto& layer = memory[l];
    if (!layer.experts_movable || layer.expert_device_pages_by_count.empty()) continue;
    const auto share = layer.shared_residency_layer;
    const size_t owner = share >= 0 ? size_t(share) : l;
    const auto value = evaluate_layer_cold_path(facts, int(l), layer, 1, rounds, time,
                                                LayoutGenerator::SolveMode::executable, layers[l].cold_path);
    if (owner < saved.size() && value.per_expert_chunk_pass_ms >= 0.0)
      saved[owner] = std::max(0.0, saved[owner]) + value.per_expert_chunk_pass_ms;
  }
  while (device_room) {
    size_t best = layers.size();
    int count = 0;
    uint64_t bytes = 0;
    double score = -1;
    for (size_t l = 0; l < memory.size(); ++l) {
      const auto& layer = memory[l];
      if (saved[l] < 0.0 || layer.shared_residency_layer >= 0) continue;
      const int held = layers[l].resident_experts;
      const auto& exact = layer.expert_device_pages_by_count;
      const auto next = std::upper_bound(exact.begin(), exact.end(), held,
                                        [](int n, const auto& point) { return n < point.first; });
      if (next == exact.end()) continue;
      const uint64_t cost = layer.expert_move_bytes(held, next->first);
      if (!cost || cost > device_room) continue;
      const double per_byte = saved[l] * (next->first - held) / double(cost);
      if (per_byte <= score) continue;
      best = l;
      count = next->first;
      bytes = cost;
      score = per_byte;
    }
    if (best == layers.size()) break;
    for (size_t l = 0; l < layers.size(); ++l)
      if (l == best || memory[l].shared_residency_layer == int(best)) layers[l].resident_experts = count;
    device_room -= bytes;
  }
  return layers;
}

std::vector<LayerPlan> uniform_decode_expert_layout(const PlanFacts& facts, const OffloadPlan& opened,
                                                    int64_t signed_room) {
  const auto& memory = facts.memory.layers;
  if (!facts.abilities.move_experts_at_runtime || !facts.abilities.per_layer_expert_counts ||
      memory.size() != opened.layers.size()) return {};
  std::vector<size_t> owners;
  int top = 0;
  uint64_t held = 0;
  for (size_t l = 0; l < memory.size(); ++l) {
    const auto& layer = memory[l];
    if (!layer.experts_movable || layer.shared_residency_layer >= 0 || layer.expert_device_pages_by_count.size() < 2)
      continue;
    owners.push_back(l);
    top = std::max(top, layer.experts);
    held += layer.expert_move_bytes(0, opened.layers[l].resident_experts);
  }
  if (owners.empty()) return {};
  const uint64_t deficit = signed_room < 0 ? uint64_t(-signed_room) : 0;
  if (deficit > held) return {};
  const uint64_t device_room = held - deficit + (signed_room > 0 ? uint64_t(signed_room) : 0);
  auto layers = opened.layers;
  for (int target = top; target >= 0; --target) {
    uint64_t remaining = device_room;
    bool fits = true;
    for (size_t l : owners) {
      const auto& layer = memory[l];
      const auto& caps = layer.expert_device_pages_by_count;
      const auto next = std::upper_bound(caps.begin(), caps.end(), target,
                                         [](int value, const auto& point) { return value < point.first; });
      if (next == caps.begin() || std::prev(next)->second > remaining) {
        fits = false;
        break;
      }
      const auto& [count, bytes] = *std::prev(next);
      remaining -= bytes;
      layers[l].resident_experts = count;
    }
    if (!fits) continue;
    for (size_t l = 0; l < memory.size(); ++l)
      if (memory[l].shared_residency_layer >= 0)
        layers[l].resident_experts = layers[size_t(memory[l].shared_residency_layer)].resident_experts;
    return layers;
  }
  return {};
}

std::vector<LayerResidency> decode_layout(const PlanFacts& facts, DecodeLayoutReport* report) {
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
  if (n_layers <= 0) {
    return fail("decode_layout requires non-empty PlanMemoryFacts.layers");
  }

  const auto mix = decode_rounds(facts);
  local.used_plain_decode_prior = facts.decode_round_mix.empty() && facts.memory.decode_draft_cap_rows <= 1;

  int w_max = std::max({1, facts.memory.decode_draft_cap_rows, facts.memory.reserve_pass_rows});
  double total_tokens = 0.0;
  for (const auto& m : mix) {
    if (m.round_width > w_max) w_max = m.round_width;
    total_tokens += double(m.accepted_tokens);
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
  const int kv_chunk_pos = std::max(1, facts.memory.kv_chunk_positions);

  uint64_t max_all_resident = 0;
  std::vector<int> shared_owner(size_t(n_layers), -1);
  for (int l = 0; l < n_layers; ++l) {
    const int sh = facts.memory.layers[size_t(l)].shared_residency_layer;
    shared_owner[size_t(l)] = (sh >= 0 && sh < n_layers) ? sh : l;
    const auto& lm = facts.memory.layers[size_t(l)];
    if (shared_owner[size_t(l)] == l) max_all_resident += lm.dense_bytes;
    if (shared_owner[size_t(l)] == l) max_all_resident += uint64_t(lm.experts) * lm.one_expert_bytes;
    if (lm.has_kv && lm.kv_bytes_per_pos > 0 && max_ctx > 0) {
      max_all_resident += uint64_t(max_ctx) * lm.kv_bytes_per_pos * uint64_t(sess_count);
    }
  }

  const bool need_ring =
      facts.memory.ring_slots_always_reserved || (ws_bytes + fixed_state + max_all_resident > facts.memory.vram_budget_bytes);
  const uint64_t ring_bytes =
      need_ring ? (facts.memory.ring_slot_bytes * uint64_t(std::max(1, facts.memory.weight_buffer_slots))) : 0;
  const uint64_t reserved = ws_bytes + fixed_state + ring_bytes;
  if (reserved > facts.memory.vram_budget_bytes) {
    return fail("decode_layout: workspace and committed fixed state exceed VRAM budget");
  }

  struct DecodeItem {
    enum class Kind { dense, expert_chunk, bundled_expert_chunk, kv_chunk };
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

  // Forced dense transformer ordinals (--gpu-layers / forced_resident_layers) and the pinned prefix
  // (min_resident_layers).
  std::vector<int> dense_ord(size_t(n_layers), -1);
  if (facts.forced_resident_layers >= 0 || facts.min_resident_layers > 0) {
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
  // When startup probe jitter triggers rule-(b) exclusion on an interval (hi.min_ms/work > lo.max_ms/work),
  // TwoRuleSeriesBound falls back to the flat hi.max_ms plateau, which can jump an 8.1 MiB KV chunk just past
  // a measured 8.46 MiB expert size 4x up to the 32 MiB measurement. Use the continuous linear interpolation
  // on rule-(b)-dropped intervals instead so decode residency never flips with probe noise.
  // When transfers are unmeasured and byte-priced (deterministic hand-plan load), include a sub-percent
  // per-transfer launch proxy (1e-6 ms) strictly above the layer-balance tie decay (1e-12) so smaller experts
  // fill before larger ones, concentrating any host-gather fallback into as few MoE layers as possible.
  auto read_pcie_ms = [&](HostMemoryClass cls, uint64_t bytes, std::string* miss) -> double {
    if (bytes == 0) return 0.0;
    const TransferBound tb = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, cls, double(bytes));
    if (!tb.ok) {
      if (facts.price_unmeasured_transfers_by_bytes) return 1e-6 + double(bytes) * 1e-9;
      if (miss) *miss = tb.missing;
      return -1.0;
    }
    return (tb.rule_b_dropped && tb.linear_interp_ms > 0.0) ? tb.linear_interp_ms : tb.ms;
  };

  // 1. Dense weight items.
  for (int l = 0; l < n_layers; ++l) {
    if (shared_owner[size_t(l)] != l) continue;
    const auto& lm = facts.memory.layers[size_t(l)];
    if (lm.dense_bytes == 0) continue;

    if ((facts.forced_resident_layers >= 0 || facts.min_resident_layers > 0) && dense_ord[size_t(l)] >= 0 &&
        (facts.forced_resident_layers >= 0 || dense_ord[size_t(l)] < facts.min_resident_layers)) {
      if (dense_ord[size_t(l)] < std::max(facts.forced_resident_layers, facts.min_resident_layers)) {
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
  if (bundle_at_load) {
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
            const double p_round = decode_distinct_probability(rm.round_width, hit);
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
      if (shared_owner[size_t(l)] != l) continue;  // the owner's items carry every layer reading these experts
      if (!lm.experts_movable) {
        // Experts the load kept whole stay as they are: their bytes are fixed, no item moves them.
        res[size_t(l)].resident_experts = lm.experts;
        const uint64_t whole = uint64_t(lm.experts) * lm.one_expert_bytes;
        forced_bytes += whole;
        mandatory_weight_bytes += whole;
        continue;
      }
      const int g = std::max(1, lm.expert_move_granularity);
      // A looped model reads one expert table at several layers: one residency, its benefit the sum over the visits.
      std::vector<double> hits;
      for (int ll = 0; ll < n_layers; ++ll) {
        if (shared_owner[size_t(ll)] == l && facts.memory.layers[size_t(ll)].experts > 0)
          hits.push_back(layer_expert_hit_rate(facts, ll, facts.memory.layers[size_t(ll)]));
      }
      for (int k = 0; k < lm.experts; k += g) {
        const int cnt = std::min(g, lm.experts - k);
        const uint64_t b = uint64_t(cnt) * lm.one_expert_bytes;
        std::string miss;
        const double chunk_ms = read_pcie_ms(lm.expert_host_class, b, &miss);
        if (chunk_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
        double sum_ms = 0.0;
        for (const double hit : hits) {
          for (const auto& rm : mix) {
            const double p_round = decode_distinct_probability(rm.round_width, hit);
            sum_ms += double(rm.rounds) * p_round * chunk_ms;
          }
        }
        const double tie_decay = 1.0 - 1e-12 * double(k + 1);
        items.push_back(DecodeItem{DecodeItem::Kind::expert_chunk, l, cnt, b,
                                   ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, b))) * tie_decay,
                                   l * 1024 + k});
      }
    }
  }

  // 3. Per-layer KV chunks (Section 7 & 9).
  for (int l = 0; l < n_layers; ++l) {
    const auto& lm = facts.memory.layers[size_t(l)];
    if (!lm.has_kv || lm.kv_bytes_per_pos == 0 || max_ctx <= 0) continue;
    double read_frac = 1.0;
    if (lm.sliding_window > 0 && lm.sliding_window < max_ctx) {
      read_frac = double(lm.sliding_window) / double(max_ctx);
    } else if (lm.qsa_sparse_positions > 0 && lm.qsa_sparse_positions < max_ctx) {
      read_frac = double(lm.qsa_sparse_positions) / double(max_ctx);
    }
    for (int pos = 0; pos < max_ctx; pos += kv_chunk_pos) {
      const int cnt = std::min(kv_chunk_pos, max_ctx - pos);
      const uint64_t b = uint64_t(cnt) * lm.kv_bytes_per_pos * uint64_t(sess_count);
      std::string miss;
      const double kv_ms = read_pcie_ms(HostMemoryClass::pinned, b, &miss);
      if (kv_ms < 0.0) return fail("unmeasured scope in decode_layout: " + miss, miss);
      double sum_ms = 0.0;
      for (const auto& rm : mix) {
        sum_ms += double(rm.rounds) * read_frac * kv_ms;
      }
      const double tie_decay = 1.0 - 1e-12 * double(pos + 1);
      items.push_back(DecodeItem{DecodeItem::Kind::kv_chunk, l, cnt, b,
                                 ((sum_ms / total_tokens) / double(std::max<uint64_t>(1, b))) * tie_decay,
                                 l * 10000 + pos});
    }
  }

  if (reserved + forced_bytes > facts.memory.vram_budget_bytes) {
    return fail("decode_layout: forced resident layers exceed VRAM budget");
  }

  uint64_t avail = facts.memory.vram_budget_bytes - reserved - forced_bytes;
  const auto higher_rank = [](const DecodeItem& a, const DecodeItem& b) {
    if (a.score_per_byte_per_token != b.score_per_byte_per_token) {
      return a.score_per_byte_per_token > b.score_per_byte_per_token;
    }
    return a.tie_order < b.tie_order;
  };
  std::sort(items.begin(), items.end(), higher_rank);

  uint64_t kept_weight_bytes = mandatory_weight_bytes;
  uint64_t kept_kv_bytes = 0;
  size_t next_item = 0, next_dense = 0;
  while (next_item < items.size() || next_dense < dense_prefix.size()) {
    // Only the next layer of a prefix is eligible. Ranking later layers too early can discard them before
    // their predecessors are placed, even with enough memory for all of them.
    const bool take_dense = next_dense < dense_prefix.size() &&
                            (next_item == items.size() || higher_rank(dense_prefix[next_dense], items[next_item]));
    const auto& it = take_dense ? dense_prefix[next_dense++] : items[next_item++];
    if (it.bytes > avail) {
      if (take_dense) next_dense = dense_prefix.size();
      continue;
    }
    avail -= it.bytes;
    switch (it.kind) {
      case DecodeItem::Kind::dense:
        res[size_t(it.layer)].dense_on_device = true;
        kept_weight_bytes += it.bytes;
        break;
      case DecodeItem::Kind::expert_chunk:
        res[size_t(it.layer)].resident_experts =
            std::min(facts.memory.layers[size_t(it.layer)].experts,
                     res[size_t(it.layer)].resident_experts + it.count);
        kept_weight_bytes += it.bytes;
        break;
      case DecodeItem::Kind::bundled_expert_chunk:
        for (int l = 0; l < n_layers; ++l) {
          const auto& lm = facts.memory.layers[size_t(l)];
          if (lm.experts > 0) {
            res[size_t(l)].resident_experts = std::min(lm.experts, res[size_t(l)].resident_experts + it.count);
          }
        }
        kept_weight_bytes += it.bytes;
        break;
      case DecodeItem::Kind::kv_chunk:
        res[size_t(it.layer)].kv_device_positions =
            std::min(max_ctx, res[size_t(it.layer)].kv_device_positions + it.count);
        kept_kv_bytes += it.bytes;
        break;
    }
  }

  for (int l = 0; l < n_layers; ++l) {
    const int owner = shared_owner[size_t(l)];
    if (owner != l) {
      res[size_t(l)].dense_on_device = res[size_t(owner)].dense_on_device;
      res[size_t(l)].resident_experts = std::min(facts.memory.layers[size_t(l)].experts, res[size_t(owner)].resident_experts);
    }
  }

  local.ok = true;
  local.resident_weight_bytes = kept_weight_bytes;
  local.resident_kv_bytes = kept_kv_bytes;
  local.vram_used_bytes = reserved + kept_weight_bytes + kept_kv_bytes;
  if (report) *report = local;
  return res;
}

}  // namespace flyx::plan
