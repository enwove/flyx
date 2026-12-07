// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer decode_layout & resplit tests (2D offload Sections 7, 9, 13).
#include "core/plan/residency.h"

#include <string>
#include <vector>

#include "core/plan/layout_generator.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

plan::SpeedTable speed_with_rate(double bytes_per_ms) {
  plan::SpeedTable s;
  s.version = 1;
  plan::MeasurementSeries ms;
  ms.varies = plan::MeasurementSeries::Varies::bytes;
  ms.batch = plan::BatchKind::single;
  ms.device = interfaces::WorkStage::Device::pcie_h2d;
  ms.host_memory_class = plan::HostMemoryClass::pinned;
  ms.cpu_threads = 1;
  const double b1 = double(1 << 20);
  const double b2 = double(1 << 30);
  ms.points = {
      {0, 0, 0, b1, b1 / bytes_per_ms, b1 / bytes_per_ms, 4, 0.0},
      {0, 0, 0, b2, b2 / bytes_per_ms, b2 / bytes_per_ms, 4, 0.0},
  };
  s.measurement_series.push_back(std::move(ms));
  return s;
}

plan::PlanLayerMemory make_tx_layer(int idx, uint64_t dense_b, int experts = 0, int top_k = 0,
                                    uint64_t exp_b = 0, uint64_t kv_per_pos = 0,
                                    int qsa_sparse = 0) {
  plan::PlanLayerMemory lm;
  lm.kind = interfaces::LayerKind::transformer;
  lm.layer_index = idx;
  lm.dense_bytes = dense_b;
  lm.experts = experts;
  lm.top_k = top_k;
  lm.one_expert_bytes = exp_b;
  lm.has_kv = (kv_per_pos > 0);
  lm.kv_bytes_per_pos = kv_per_pos;
  lm.qsa_sparse_positions = qsa_sparse;
  return lm;
}

void test_per_layer_kv_beats_sparse_and_cold() {
  plan::PlanFacts facts;
  facts.speed_table = speed_with_rate(2e7);
  facts.memory.max_ctx = 1024;
  facts.memory.kv_chunk_positions = 256;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 64ull << 20}};
  facts.memory.committed_state_bytes = 16ull << 20;
  // 80 MB reserved + 1100 MB free -> layer 0 full KV (1024 MB) fits first, partial others.
  facts.memory.vram_budget_bytes = (80ull << 20) + (1100ull << 20);
  facts.abilities.graph_widths = {1};
  facts.abilities.per_layer_expert_counts_at_load = true;

  facts.memory.layers = {
      make_tx_layer(0, 0, 8, 1, 100ull << 20, 1ull << 20, 0),   // full attn
      make_tx_layer(1, 0, 8, 1, 100ull << 20, 1ull << 20, 64),  // sparse QSA
      make_tx_layer(2, 0, 0, 0, 0, 0, 0),                       // GDN (no KV)
  };
  facts.router_profile.layers = {
      {0, 0.125},
      {1, 0.125},
  };

  plan::DecodeLayoutReport report;
  const auto res = plan::decode_layout(facts, &report);
  check(report.ok, "decode_layout succeeds: " + report.refusal_reason);
  check(report.used_plain_decode_prior, "missing round mix declares plain decode prior");
  check(res.size() == 3, "returns one LayerResidency per layer");
  check(res[0].kv_device_positions == 1024, "full-attention layer 0 wins all KV positions on GPU");
  check(res[1].kv_device_positions < res[0].kv_device_positions,
        "sparse QSA layer 1 gets fewer KV positions than full-attention layer 0");
  check(res[2].kv_device_positions == 0, "GDN layer without KV keeps 0 KV positions");
}

void greedy_kv_and_tight_budget() {
  plan::PlanFacts facts;
  facts.speed_table = speed_with_rate(1e9);
  facts.memory.max_ctx = 256;
  facts.memory.kv_chunk_positions = 256;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1ull << 20}};
  facts.memory.committed_state_bytes = 1ull << 20;
  facts.memory.vram_budget_bytes = 3ull << 20;  // 2 MiB reserved -> 1 MiB left for 1 block
  facts.abilities.graph_widths = {1};
  facts.abilities.per_layer_expert_counts_at_load = true;
  facts.memory.layers = {make_tx_layer(0, 0, 2, 1, 1ull << 20, (1ull << 20) / 256, 0)};
  facts.router_profile.layers = {{0, 0.05}};

  plan::DecodeLayoutReport report;
  const auto res = plan::decode_layout(facts, &report);
  check(report.ok, "tight budget decode_layout succeeds");
  check(res[0].kv_device_positions == 256, "tight budget takes full-read KV chunk over rare expert");
  check(res[0].resident_experts == 0, "tight budget leaves rare cold expert off GPU");
}

void measured_round_mix_and_refusals() {
  plan::PlanFacts facts;
  facts.speed_table = speed_with_rate(1e9);
  facts.memory.max_ctx = 64;
  facts.memory.kv_chunk_positions = 64;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1ull << 20}};
  facts.memory.committed_state_bytes = 1ull << 20;
  facts.memory.vram_budget_bytes = 3ull << 20;
  facts.abilities.graph_widths = {1};
  facts.abilities.per_layer_expert_counts_at_load = true;
  facts.decode_round_mix = {{4, 100, 2}};  // wide rounds committing 2 tokens
  facts.memory.layers = {make_tx_layer(0, 0, 1, 1, 1ull << 20, (1ull << 20) / 64, 0)};
  facts.router_profile.layers = {{0, 0.1}};
  // F4: cold-count source is ExpertTouchSource (touch_points with sample_count>=2),
  // not RouterLayerProfile.measured_expert_hit_rate (now write-only legacy).
  // Measured D=0 at width 4 (expert untouched in sampled rounds): pass_prob 0 vs physical 1.0, so full KV outranks it.
  facts.router_profile.touch_points = {{0, 0, {4, 0.0, 0.0, 2}}};

  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok && !rep.used_plain_decode_prior, "uses measured decode_round_mix when present");
  check(res[0].kv_device_positions == 64 && res[0].resident_experts == 0,
        "measured round mix keeps full KV over rare expert");

  // Missing PCIe measurement refuses naming missing scope.
  facts.speed_table = plan::SpeedTable{};
  plan::DecodeLayoutReport bad;
  (void)plan::decode_layout(facts, &bad);
  check(!bad.ok && !bad.missing_scope.empty(), "missing PCIe measurements refuse naming scope");
}

void dense_prefix_and_uniform_experts_at_load() {
  // Dense layer 0 = 512 MiB, dense layer 1 = 64 MiB, budget = 128 MiB -> only layer 1 fits standalone!
  {
    plan::PlanFacts facts;
    facts.memory.vram_budget_bytes = 128ull << 20;
    facts.abilities.place_whole_layer_at_load = true;
    facts.abilities.dense_prefix_only_at_load = false;
    facts.memory.layers = {
        make_tx_layer(0, 512ull << 20),
        make_tx_layer(1, 64ull << 20),
    };
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    ms.points = {
        {0, 0, 0, double(64ull << 20), 8.0, 8.0, 4, 0.0},
        {0, 0, 0, double(512ull << 20), 32.0, 32.0, 4, 0.0},
    };
    facts.speed_table.measurement_series.push_back(std::move(ms));

    plan::DecodeLayoutReport rep;
    const auto arbitrary = plan::decode_layout(facts, &rep);
    check(rep.ok && !arbitrary[0].dense_on_device && arbitrary[1].dense_on_device,
          "arbitrary placement selects smaller/higher-ratio second dense layer alone");

    facts.abilities.dense_prefix_only_at_load = true;
    const auto prefix = plan::decode_layout(facts, &rep);
    check(rep.ok && !prefix[0].dense_on_device && !prefix[1].dense_on_device,
          "dense_prefix_only_at_load cannot place layer 1 when layer 0 does not fit");
  }

  // Uniform MoE expert cap bundles across MoE layers when !per_layer_expert_counts_at_load.
  {
    plan::PlanFacts facts;
    facts.speed_table = speed_with_rate(1e9);
    facts.memory.vram_budget_bytes = 4ull << 20;
    facts.abilities.place_whole_layer_at_load = true;
    facts.abilities.dense_prefix_only_at_load = true;
    facts.abilities.per_layer_expert_counts_at_load = false;
    facts.abilities.per_layer_expert_counts = false;
    facts.memory.layers = {
        make_tx_layer(0, 1ull << 20),
        make_tx_layer(1, 0, 2, 1, 1ull << 20),
        make_tx_layer(2, 0, 2, 1, 1ull << 20),
    };
    plan::DecodeLayoutReport rep;
    const auto out = plan::decode_layout(facts, &rep);
    check(rep.ok && out[0].dense_on_device && out[0].resident_experts == 0 &&
              out[1].resident_experts == 1 && out[2].resident_experts == 1,
          "uniform load expert cap applies evenly to MoE layers only");
  }
}

void resplit_v1_noop() {
  const std::vector<plan::LayerResidency> cur = {{true, 4, 1024}, {false, 0, 256}};
  plan::ResplitRequest rr{cur, 2048ull << 20, 2048ull << 20, 512};
  const auto rres = plan::resplit(rr, speed_with_rate(1e9));
  check(!rres.moved && rres.next == cur && rres.reason == "v1_noop_admission_only",
        "v1 resplit is a clean no-op keeping admission boundaries");
}

}  // namespace

int main() {
  test_per_layer_kv_beats_sparse_and_cold();
  greedy_kv_and_tight_budget();
  measured_round_mix_and_refusals();
  dense_prefix_and_uniform_experts_at_load();
  resplit_v1_noop();
  return flyx::test::finish("residency_test");
}
