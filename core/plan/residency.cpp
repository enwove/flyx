// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

#include "core/plan/time_source.h"

namespace flyx::plan {
namespace {

struct Block {
  enum class Kind { dense_layer, expert, kv_chunk };
  Kind kind = Kind::kv_chunk;
  int layer = 0;
  int positions = 0;
  uint64_t bytes = 0;
  double score = 0.0;  // measured ms saved per resident byte per committed token
};

}  // namespace

std::vector<LayerResidency> choose_residency(const ResidencyPolicyRequest& req, const SpeedTable& speed,
                                             ResidencyPolicyReport* report) {
  ResidencyPolicyReport local_report;
  auto finish = [&](std::vector<LayerResidency> out) {
    if (report) *report = local_report;
    return out;
  };

  const int n_layers = static_cast<int>(req.layers.size());
  std::vector<LayerResidency> out(static_cast<size_t>(std::max(0, n_layers)));
  for (int l = 0; l < n_layers; ++l) {
    if (size_t(l) < req.base_residency.size()) out[size_t(l)] = req.base_residency[size_t(l)];
    if (!req.admission_kv_only) {
      out[size_t(l)].dense_on_device = false;
      out[size_t(l)].resident_experts = 0;
    }
    out[size_t(l)].kv_device_positions = 0;
  }

  if (n_layers <= 0 || req.max_ctx <= 0) {
    local_report.ok = true;
    local_report.admitted_ctx = std::max(0, req.max_ctx);
    return finish(out);
  }

  const uint64_t reserved = req.decode_workspace_bytes + req.fixed_state_bytes;
  local_report.reserved_bytes = reserved;
  if (reserved > req.free_vram_bytes) {
    local_report.ok = false;
    local_report.refusal_reason = "insufficient VRAM for decode workspace and fixed sequence state";
    return finish(out);
  }
  uint64_t rem = req.free_vram_bytes - reserved;

  // Compute already-resident weight bytes when admission_kv_only == true.
  uint64_t fixed_weights_vram = 0;
  if (req.admission_kv_only) {
    for (int l = 0; l < n_layers; ++l) {
      const auto& spec = req.layers[size_t(l)];
      const auto& base = out[size_t(l)];
      if (spec.experts == 0 && base.dense_on_device) {
        fixed_weights_vram += spec.dense_layer_bytes;
      } else if (spec.experts > 0) {
        const int r = std::clamp(base.resident_experts, 0, spec.experts);
        fixed_weights_vram += uint64_t(r) * spec.one_expert_bytes;
      }
    }
    if (fixed_weights_vram > rem) {
      local_report.ok = false;
      local_report.refusal_reason = "insufficient VRAM for base resident weights beside new session reservation";
      return finish(out);
    }
    rem -= fixed_weights_vram;
  }

  // Round-width distribution (Section 9): fallback to declared plain decode prior
  // ("plain decode: 1 row, 1 token per round") when empty.
  std::vector<ResidencyRoundSample> dist = req.round_distribution;
  if (dist.empty()) {
    local_report.used_plain_decode_prior = true;
    local_report.declared_scenario = "plain decode: 1 row, 1 token per round";
    dist.push_back(ResidencyRoundSample{1, 1, 1});
  }
  double total_tokens = 0.0;
  for (const auto& d : dist) {
    if (d.round_width > 0 && d.rounds > 0 && d.accepted_tokens > 0) {
      total_tokens += double(d.accepted_tokens);
    }
  }
  if (!(total_tokens > 0.0)) total_tokens = 1.0;

  const TimeSource ts(speed, BatchKind::single);
  const int chunk_pos = std::max(1, req.kv_chunk_positions);

  std::vector<Block> blocks;
  for (int l = 0; l < n_layers; ++l) {
    const auto& spec = req.layers[size_t(l)];

    // Weight blocks (load R0 mode only).
    if (!req.admission_kv_only) {
      if (spec.experts == 0 && spec.dense_layer_bytes > 0) {
        double saved_ms = 0.0;
        for (const auto& d : dist) {
          if (d.round_width <= 0 || d.rounds == 0) continue;
          const auto tb =
              ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pinned,
                                  double(spec.dense_layer_bytes));
          if (!tb.ok) {
            local_report.ok = false;
            local_report.missing_scope = tb.missing;
            local_report.refusal_reason = "choose_residency refused: " + tb.missing;
            return finish(out);
          }
          saved_ms += double(d.rounds) * tb.ms;
        }
        blocks.push_back(Block{Block::Kind::dense_layer, l, 0, spec.dense_layer_bytes,
                               (saved_ms / total_tokens) / double(spec.dense_layer_bytes)});
      } else if (spec.experts > 0 && spec.one_expert_bytes > 0) {
        const double hit_rate = (spec.expert_hit_rate >= 0.0)
                                    ? std::clamp(spec.expert_hit_rate, 0.0, 1.0)
                                    : std::min(1.0, double(std::max(1, spec.top_k)) / double(spec.experts));
        double saved_ms = 0.0;
        for (const auto& d : dist) {
          if (d.round_width <= 0 || d.rounds == 0) continue;
          const auto tb = ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pinned,
                                              double(spec.one_expert_bytes));
          if (!tb.ok) {
            local_report.ok = false;
            local_report.missing_scope = tb.missing;
            local_report.refusal_reason = "choose_residency refused: " + tb.missing;
            return finish(out);
          }
          const double p_hit = 1.0 - std::pow(1.0 - hit_rate, double(d.round_width));
          saved_ms += double(d.rounds) * p_hit * tb.ms;
        }
        const double score = (saved_ms / total_tokens) / double(spec.one_expert_bytes);
        for (int e = 0; e < spec.experts; ++e) {
          blocks.push_back(Block{Block::Kind::expert, l, 0, spec.one_expert_bytes, score});
        }
      }
    }

    // Per-layer KV position chunks (timed from that layer's own read pattern).
    if (spec.kv_bytes_per_pos > 0) {
      const int total_pos = spec.window > 0 ? std::min(req.max_ctx, spec.window) : req.max_ctx;
      for (int pos = 0; pos < total_pos; pos += chunk_pos) {
        const int len = std::min(chunk_pos, total_pos - pos);
        const uint64_t chunk_bytes = uint64_t(len) * spec.kv_bytes_per_pos;
        if (chunk_bytes == 0) continue;
        // Effective positions read per round from this chunk:
        // - Full attention: every position in the chunk every row
        // - Sliding window: already bounded to [0, window) above
        // - Sparse QSA: reads at most min(len, sparse_positions) fraction
        double read_fraction = 1.0;
        if (spec.qsa_sparse_positions > 0 && req.max_ctx > 0) {
          read_fraction = std::min(1.0, double(spec.qsa_sparse_positions) / double(req.max_ctx));
        }
        double saved_ms = 0.0;
        for (const auto& d : dist) {
          if (d.round_width <= 0 || d.rounds == 0) continue;
          const double bytes_read = double(chunk_bytes) * read_fraction;
          if (!(bytes_read > 0.0)) continue;
          const auto tb =
              ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pinned, bytes_read);
          if (!tb.ok) {
            local_report.ok = false;
            local_report.missing_scope = tb.missing;
            local_report.refusal_reason = "choose_residency refused: " + tb.missing;
            return finish(out);
          }
          saved_ms += double(d.rounds) * tb.ms;
        }
        blocks.push_back(Block{Block::Kind::kv_chunk, l, len, chunk_bytes,
                               (saved_ms / total_tokens) / double(chunk_bytes)});
      }
    }
  }

  // Greedy fill by measured time saved per byte per committed token (Section 9).
  std::stable_sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.layer != b.layer) return a.layer < b.layer;
    return int(a.kind) < int(b.kind);
  });

  uint64_t used_by_blocks = 0;
  for (const Block& b : blocks) {
    if (b.bytes > rem) break;  // Section 9 step 3: stop when the next block does not fit
    rem -= b.bytes;
    used_by_blocks += b.bytes;
    auto& lr = out[size_t(b.layer)];
    switch (b.kind) {
      case Block::Kind::dense_layer:
        lr.dense_on_device = true;
        break;
      case Block::Kind::expert:
        ++lr.resident_experts;
        break;
      case Block::Kind::kv_chunk:
        lr.kv_device_positions += b.positions;
        local_report.kv_device_bytes += b.bytes;
        break;
    }
  }

  for (int l = 0; l < n_layers; ++l) {
    const auto& spec = req.layers[size_t(l)];
    if (spec.kv_bytes_per_pos == 0) continue;
    const int total_pos = spec.window > 0 ? std::min(req.max_ctx, spec.window) : req.max_ctx;
    const int dev_pos = std::min(total_pos, out[size_t(l)].kv_device_positions);
    out[size_t(l)].kv_device_positions = dev_pos;
    if (total_pos > dev_pos) {
      local_report.kv_host_bytes += uint64_t(total_pos - dev_pos) * spec.kv_bytes_per_pos;
    }
  }

  local_report.ok = true;
  local_report.vram_used_bytes = reserved + fixed_weights_vram + used_by_blocks;
  local_report.admitted_ctx = req.max_ctx;
  return finish(out);
}

ResplitResult resplit(const ResplitRequest& req, const SpeedTable& speed) {
  (void)speed;
  ResplitResult r;
  r.moved = false;
  r.implementation = resplit_implementation_name();
  r.reason = "v1_noop_admission_only";
  r.next = req.current;
  return r;
}

namespace {

// Strict measured transfer ms/byte lookup (offload-plan.md Sections 0, 4, 9):
// Accepts ONLY real measured SpeedTable points (TimeCountedBy::measurement with sample_count > 0)
// and valid monotonic two-rule bounds derived strictly from measured points.
// NEVER accepts TimeCountedBy::physics_estimate, TimeCountedBy::unknown, or 0-sample points.
std::optional<double> measured_series_ms_per_byte(const std::vector<LogicalMeasurementSeries>& series_index,
                                                  interfaces::WorkStage::Device dev,
                                                  std::optional<HostMemoryClass> hmc, double bytes,
                                                  bool* has_series) {
  for (const auto& ls : series_index) {
    if (ls.varies != MeasurementSeries::Varies::bytes || ls.device != dev) continue;
    if (hmc.has_value() && ls.host_memory_class != *hmc) continue;
    *has_series = true;
    if (!ls.contradictions.empty() || ls.points.empty()) return std::nullopt;
    bool all_sampled = true;
    for (const auto& pt : ls.points) {
      if (pt.sample_count <= 0 || !(pt.min_ms > 0) || !(pt.max_ms > 0) || !(pt.work > 0)) {
        all_sampled = false;
        break;
      }
    }
    if (!all_sampled) return std::nullopt;
    // Exact measured point hit:
    for (const auto& pt : ls.points) {
      if (pt.work == bytes) return pt.max_ms / bytes;
    }
    // Valid monotonic two-rule bound strictly over measured points:
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes);
    if (b.ok && b.bound_ms > 0 && b.sample_count > 0) return b.bound_ms / bytes;
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<double> transfer_ms_per_byte(const SpeedTable& speed,
                                           const std::vector<LogicalMeasurementSeries>& series_index,
                                           MemoryLocation loc, double bytes, std::string* missing_scope) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return std::nullopt;
  bool has_series = false;
  if (loc == MemoryLocation::disk) {
    if (auto r = measured_series_ms_per_byte(series_index, interfaces::WorkStage::Device::disk, std::nullopt, bytes, &has_series)) {
      return r;
    }
    if (!has_series && speed.disk_read_bytes_per_ms.counted_by == TimeCountedBy::measurement &&
        speed.disk_read_bytes_per_ms.sample_count > 0 &&
        std::isfinite(speed.disk_read_bytes_per_ms.value) &&
        speed.disk_read_bytes_per_ms.value > 0) {
      return 1.0 / speed.disk_read_bytes_per_ms.value;
    }
    if (missing_scope) {
      *missing_scope = "disk_read bytes=" + std::to_string(uint64_t(bytes));
    }
    return std::nullopt;
  }
  const bool pinned = (loc != MemoryLocation::pageable_ram);
  const HostMemoryClass hmc = pinned ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  if (auto r = measured_series_ms_per_byte(series_index, interfaces::WorkStage::Device::pcie_h2d, hmc, bytes, &has_series)) {
    return r;
  }
  if (missing_scope) {
    *missing_scope = std::string("pcie_h2d ") + (pinned ? "pinned" : "pageable") +
                     " bytes=" + std::to_string(uint64_t(bytes));
  }
  return std::nullopt;
}

std::tuple<int, ResidencyBlock::Kind, int> block_entry_key(int layer, ResidencyBlock::Kind kind, int expert) {
  return {layer, kind, kind == ResidencyBlock::Kind::kExpert ? expert : -1};
}

}  // namespace

ResidencyResult choose_residency(const MemoryTable& table, const SpeedTable& speed, const ResidencyInput& in) {
  ResidencyResult out;
  out.seam = kResidencySeamName;
  out.layers.assign(size_t(std::max(0, in.n_layers)), LayerResidency{});
  if (in.n_layers <= 0) {
    out.note = "no layers";
    return out;
  }

  // Consult MemoryTable entries for authoritative block sizes and storage classes (no backend calls, no clocks).
  using Kind = ResidencyBlock::Kind;
  std::map<std::tuple<int, Kind, int>, std::vector<const MemoryEntry*>> table_index;
  for (const auto& e : table.entries()) {
    if (e.drafter_id >= 0) continue;
    Kind kind;
    if (e.kind == MemoryEntry::Kind::whole_layer) kind = Kind::kDense;
    else if (e.kind == MemoryEntry::Kind::moe_expert) kind = Kind::kExpert;
    else if (e.kind == MemoryEntry::Kind::kv_part) kind = Kind::kKvChunk;
    else continue;
    const auto key = block_entry_key(e.layer, kind, e.expert);
    table_index[key].push_back(&e);
  }

  std::vector<ResidencyBlock> blocks = in.blocks;
  if (blocks.empty() && !table.entries().empty()) {
    for (const auto& item : table_index) {
      const auto [layer, kind, expert] = item.first;
      if (layer < 0 || layer >= in.n_layers) continue;
      ResidencyBlock block;
      block.layer = layer;
      block.kind = kind;
      block.expert = expert;
      blocks.push_back(block);
    }
  }

  // Distribution: measured where available, else the declared first-load scenario (plain decode: 1 row,
  // 1 token per round). The draft cap checks workspace fit only and never enters the average width.
  std::vector<ResidencyRoundDist> dist = in.dist;
  if (dist.empty()) {
    dist.push_back(ResidencyRoundDist{1, 1, 1});
    out.note = "first load: declared scenario \"plain decode: 1 row, 1 token per round\"";
  } else {
    out.note = "measured round-width distribution";
  }
  (void)in.draft_cap_rows;  // workspace fit only (reserved below); never used as an average width.
  uint64_t total_committed = 0;
  for (const auto& d : dist) {
    if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
    total_committed += uint64_t(d.accepted_tokens) * d.count;
  }
  if (total_committed == 0) {
    out.note += "; empty distribution commits nothing";
    return out;
  }
  if (in.workspace_bytes > in.vram_budget_bytes ||
      in.committed_state_bytes > in.vram_budget_bytes - in.workspace_bytes) {
    out.note += "; workspace + committed state exceeds VRAM budget";
    return out;
  }
  uint64_t remaining = in.vram_budget_bytes - in.workspace_bytes - in.committed_state_bytes;
  const std::vector<LogicalMeasurementSeries> series_index = build_measurement_series_index(speed);

  struct Ranked {
    std::vector<size_t> blocks;
    uint64_t bytes = 0;
    double total_ms = 0;
    // Committed tokens are common to all choices, so they cancel in comparisons.
    double ratio() const { return total_ms / double(bytes); }
  };
  std::vector<Ranked> independent, dense_prefix, expert_caps;
  auto append = [](Ranked& choice, size_t idx, uint64_t bytes, double total_ms) {
    choice.blocks.push_back(idx);
    choice.bytes += std::min(bytes, UINT64_MAX - choice.bytes);
    choice.total_ms += total_ms;
  };
  if (in.dense_prefix_only) dense_prefix.resize(size_t(in.n_layers));
  for (size_t i = 0; i < blocks.size(); ++i) {
    ResidencyBlock& b = blocks[i];
    if (b.layer < 0 || b.layer >= in.n_layers) continue;
    const auto it = table_index.find(block_entry_key(b.layer, b.kind, b.expert));
    if (b.bytes == 0 && it != table_index.end()) {
      for (const auto* cell : it->second) b.bytes += std::min(cell->bytes, UINT64_MAX - b.bytes);
    }
    const auto fixed_cap = b.kind == Kind::kDense ? in.fixed_dense_prefix
                           : b.kind == Kind::kExpert ? in.fixed_moe_expert_cap
                                                     : std::nullopt;
    if (fixed_cap) {
      auto& layer = out.layers[size_t(b.layer)];
      const bool resident = b.kind == Kind::kDense ? b.layer < *fixed_cap : b.expert < *fixed_cap;
      if (resident) {
        remaining -= std::min(remaining, b.bytes);
        if (b.kind == Kind::kDense) layer.dense_on_device = true;
        else ++layer.resident_experts;
      }
      continue;
    }
    if (b.bytes == 0) continue;
    if (!(b.hit_rate > 0)) {
      // A zero-hit block still occupies its place in an executable cap.
      if (b.kind == Kind::kDense && in.dense_prefix_only) {
        append(dense_prefix[size_t(b.layer)], i, b.bytes, 0);
      } else if (b.kind == Kind::kExpert && in.uniform_moe_experts && b.expert >= 0) {
        if (size_t(b.expert) >= expert_caps.size()) expert_caps.resize(size_t(b.expert) + 1);
        append(expert_caps[size_t(b.expert)], i, b.bytes, 0);
      }
      continue;
    }
    double transfer_ms = 0;
    bool priceable = true;
    auto price_part = [&](MemoryLocation location, uint64_t bytes) {
      if (bytes == 0) return;
      std::string scope;
      const auto rate = transfer_ms_per_byte(speed, series_index, location, double(bytes), &scope);
      if (rate) {
        transfer_ms += *rate * double(bytes);
      } else {
        priceable = false;
        if (!scope.empty() &&
            std::find(out.missing_scopes.begin(), out.missing_scopes.end(), scope) == out.missing_scopes.end()) {
          out.missing_scopes.push_back(scope);
        }
      }
    };
    if (it == table_index.end()) {
      price_part(MemoryLocation::pinned_ram, b.bytes);
    } else if (it->second.size() > 1 || b.kind == Kind::kDense) {
      for (const auto* cell : it->second) price_part(cell->location, cell->bytes);
    } else {
      price_part(it->second.front()->location, b.bytes);
    }
    if (!priceable) {
      out.ok = false;
      continue;
    }
    // Non-resident work time summed over the measured round-width distribution, divided by committed tokens and bytes.
    // - kDense / kKvChunk: layer weights or KV chunk streamed once per round, scaled by the layer's deterministic
    //   read fraction (full=1.0, window=window/ctx, sparse=budget/ctx) and round width.
    // - kExpert: when has_measured_hit, use measured hit rate (from >= 2 router samples); otherwise Section 6's
    //   physical upper bound (min(1.0, r * top_k) = 1.0 when r * top_k >= 1; never uniform 1/E).
    double total_ms = 0;
    for (const auto& d : dist) {
      if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
      double round_factor = 1.0;
      if (b.kind == ResidencyBlock::Kind::kExpert) {
        const double touch_prob = b.has_measured_hit
                                      ? std::clamp(b.hit_rate * double(d.rows), 0.0, 1.0)
                                      : std::clamp(b.hit_rate * double(d.rows) * double(std::max(1, b.top_k)), 0.0, 1.0);
        round_factor = touch_prob;
      } else {
        round_factor = double(d.rows) * b.hit_rate;
      }
      total_ms += double(d.count) * transfer_ms * round_factor;
    }
    if (b.kind == ResidencyBlock::Kind::kDense && in.dense_prefix_only) {
      append(dense_prefix[size_t(b.layer)], i, b.bytes, total_ms);
    } else if (b.kind == ResidencyBlock::Kind::kExpert && in.uniform_moe_experts && b.expert >= 0) {
      if (size_t(b.expert) >= expert_caps.size()) expert_caps.resize(size_t(b.expert) + 1);
      append(expert_caps[size_t(b.expert)], i, b.bytes, total_ms);
    } else if (total_ms > 0) {
      independent.push_back({{i}, b.bytes, total_ms});
    }
  }
  if (!out.ok) {
    out.note += "; unmeasured_scope: ";
    for (size_t i = 0; i < out.missing_scopes.size(); ++i) {
      if (i > 0) out.note += ", ";
      out.note += out.missing_scopes[i];
    }
    return out;
  }
  auto faster = [&](const Ranked& a, const Ranked& b) {
    if (a.ratio() != b.ratio()) return a.ratio() > b.ratio();
    const auto& ba = blocks[a.blocks.front()];
    const auto& bb = blocks[b.blocks.front()];
    return block_entry_key(ba.layer, ba.kind, ba.expert) < block_entry_key(bb.layer, bb.kind, bb.expert);
  };
  std::sort(independent.begin(), independent.end(), faster);
  struct Frontier {
    const std::vector<Ranked>& choices;
    size_t next = 0;
  };
  Frontier frontiers[] = {{independent}, {dense_prefix}, {expert_caps}};
  for (;;) {
    // A cap can grow by one only after the previous step was selected.
    // One expert step fills the same slot in every MoE layer that has it.
    Frontier* best = nullptr;
    for (auto& f : frontiers) {
      if (f.next == f.choices.size() || f.choices[f.next].blocks.empty()) continue;
      if (!best || faster(f.choices[f.next], best->choices[best->next])) best = &f;
    }
    if (!best) break;
    const Ranked& next = best->choices[best->next++];
    if (next.bytes > remaining) break;
    remaining -= next.bytes;
    for (const size_t idx : next.blocks) {
      const ResidencyBlock& b = blocks[idx];
      LayerResidency& lr = out.layers[size_t(b.layer)];
      if (b.kind == ResidencyBlock::Kind::kDense) {
        lr.dense_on_device = true;
      } else if (b.kind == ResidencyBlock::Kind::kExpert) {
        ++lr.resident_experts;
      } else {
        lr.kv_device_positions += int(b.kv_positions);
      }
    }
  }
  return out;
}

std::vector<LayerResidency> resplit(const std::vector<LayerResidency>& current, const ResidencyInput& in) {
  (void)in;  // v1: no re-split; the input boundaries stand.
  // Second implementation (no backend change): Session::relayout (whole filled state down and back up, sequence
  // remade, graphs recaptured, all measured). A backend in-place remap would make a third that moves only the
  // crossing positions. Never re-splits for a prefill's width.
  return current;
}

}  // namespace flyx::plan
