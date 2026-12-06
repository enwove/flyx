// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency.h"

#include <algorithm>
#include <cmath>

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

}  // namespace flyx::plan
