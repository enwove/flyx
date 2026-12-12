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

// Adapters pin the leading layers (min_resident_layers, the CUDA carve's): 512, 64 and 64 MiB dense layers, 600 MiB.
// The solver alone keeps the two cheaper-per-byte 64 MiB layers and drops layer 0, which a load whose layer 0 holds an
// adapter refuses; with layer 0 pinned it stays and one 64 MiB layer beside it.  --gpu-layers 0 is raised to it.
void adapter_floor_pins_leading_layers() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = 600ull << 20;
  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.dense_prefix_only_at_load = false;
  facts.memory.layers = {make_tx_layer(0, 512ull << 20), make_tx_layer(1, 64ull << 20), make_tx_layer(2, 64ull << 20)};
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
  const auto free_choice = plan::decode_layout(facts, &rep);
  check(rep.ok && !free_choice[0].dense_on_device && free_choice[1].dense_on_device && free_choice[2].dense_on_device,
        "unpinned: the solver drops the 512 MiB layer 0 for the two 64 MiB layers");

  facts.min_resident_layers = 1;
  const auto pinned = plan::decode_layout(facts, &rep);
  check(rep.ok && pinned[0].dense_on_device && (pinned[1].dense_on_device != pinned[2].dense_on_device),
        "layer 0 pinned: it stays, one 64 MiB layer beside it");

  facts.forced_resident_layers = 0;
  const auto forced = plan::decode_layout(facts, &rep);
  check(rep.ok && forced[0].dense_on_device && !forced[1].dense_on_device && !forced[2].dense_on_device,
        "--gpu-layers 0 below the pinned prefix: the prefix alone stays");

  facts.forced_resident_layers = -1;
  facts.min_resident_layers = 0;
  const auto again = plan::decode_layout(facts, &rep);
  check(rep.ok && again == free_choice, "no pin: the layout is the unpinned one, unchanged");
}

void resplit_v1_noop() {
  const std::vector<plan::LayerResidency> cur = {{true, 4, 1024}, {false, 0, 256}};
  plan::ResplitRequest rr{cur, 2048ull << 20, 2048ull << 20, 512};
  const auto rres = plan::resplit(rr, speed_with_rate(1e9));
  check(!rres.moved && rres.next == cur && rres.reason == "v1_noop_admission_only",
        "v1 resplit is a clean no-op keeping admission boundaries");
}

void deterministic_decode_layout_under_jitter() {
  constexpr uint64_t kMB = 1000000ull;  // decimal MB matching mixed GGUF chunk ratios
  auto make_inkling_like_facts = [&](double budget_gib) {
    plan::PlanFacts facts;
    facts.memory.max_ctx = 33280;
    facts.memory.kv_chunk_positions = 4160;
    facts.memory.committed_sessions = 1;
    facts.memory.vram_budget_bytes = uint64_t(budget_gib * double(1ull << 30));
    facts.abilities.per_layer_expert_counts_at_load = true;
    facts.forced_resident_layers = 4;
    // 2 NVFP4-size SWA layers (1280 window) and 2 Q8_0-size full-attention layers (like Inkling-2-Mini mix).
    facts.memory.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      auto& lm = facts.memory.layers[size_t(l)];
      const bool q8 = (l >= 2);
      lm.kind = interfaces::LayerKind::transformer;
      lm.layer_index = l;
      lm.dense_bytes = 30 * kMB;
      lm.experts = 128;
      lm.top_k = 8;
      lm.one_expert_bytes = q8 ? 8460288ull : 4478984ull;
      lm.expert_move_granularity = 1;
      lm.has_kv = true;
      lm.kv_bytes_per_pos = 2048;
      lm.sliding_window = q8 ? 0 : 1280;
    }
    return facts;
  };

  // Case A: Jittered startup PCIe probe where 33.55 MB min_ms/B slightly exceeds 8.46 MB max_ms/B (dropping rule (b)).
  // Previously an 8.52 MB SWA KV chunk jumped 4x onto the 33.55 MB Rule-(a) ceiling and evicted experts down to 0.
  plan::PlanFacts f_fast_8m = make_inkling_like_facts(2.65);
  {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    ms.points = {
        {0, 0, 0, 16384.0, 0.042, 0.048, 3, 0.0},
        {0, 0, 0, 8460288.0, 0.190, 0.193, 3, 0.0},     // 0.0228 ms/MB
        {0, 0, 0, 33554432.0, 0.770, 0.850, 3, 0.0},    // 0.0229 ms/MB -> drops rule (b) on [8.46M, 33.55M]
    };
    f_fast_8m.speed_table.measurement_series.push_back(std::move(ms));
  }
  plan::PlanFacts f_slow_8m = make_inkling_like_facts(2.65);
  {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    ms.points = {
        {0, 0, 0, 16384.0, 0.042, 0.048, 3, 0.0},
        {0, 0, 0, 8460288.0, 0.250, 0.289, 3, 0.0},     // 0.0342 ms/MB
        {0, 0, 0, 33554432.0, 0.613, 0.630, 3, 0.0},    // 0.0183 ms/MB -> rule (b) intact
    };
    f_slow_8m.speed_table.measurement_series.push_back(std::move(ms));
  }
  plan::DecodeLayoutReport r_fast, r_slow;
  const auto res_fast = plan::decode_layout(f_fast_8m, &r_fast);
  const auto res_slow = plan::decode_layout(f_slow_8m, &r_slow);
  check(r_fast.ok && r_slow.ok && res_fast == res_slow,
        "decode_layout produces identical residency despite PCIe interval_b_dropped jitter");
  check(res_fast[0].kv_device_positions == 0 && res_fast[1].kv_device_positions == 0 &&
            res_fast[2].kv_device_positions == 33280 && res_fast[3].kv_device_positions == 33280,
        "full-attention KV kept resident while SWA KV never displaces routed experts");
  check(res_fast[0].resident_experts == 128 && res_fast[1].resident_experts == 128,
        "smaller NVFP4-size expert layers stay 100% resident before larger layers offload");

  // Case B: Deterministic unmeasured byte pricing (hand-plan open path) matches exact same layout.
  plan::PlanFacts f_det = make_inkling_like_facts(2.65);
  f_det.price_unmeasured_transfers_by_bytes = true;
  plan::DecodeLayoutReport r_det;
  const auto res_det = plan::decode_layout(f_det, &r_det);
  check(r_det.ok && res_det == res_fast,
        "unmeasured hand-plan decode_layout matches identical deterministic residency");
}

}  // namespace

int main() {
  test_per_layer_kv_beats_sparse_and_cold();
  greedy_kv_and_tight_budget();
  measured_round_mix_and_refusals();
  dense_prefix_and_uniform_experts_at_load();
  adapter_floor_pins_leading_layers();
  deterministic_decode_layout_under_jitter();
  resplit_v1_noop();
  return flyx::test::finish("residency_test");
}
