// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency selection & resplit tests (2D offload Sections 7, 9, 13).
#include "core/plan/residency.h"

#include <string>
#include <vector>

#include "tests/common/check.h"

using namespace flyx;

namespace {

plan::SpeedTable make_pcie_speed() {
  plan::SpeedTable s;
  s.version = 1;
  plan::MeasurementSeries pcie;
  pcie.varies = plan::MeasurementSeries::Varies::bytes;
  pcie.batch = plan::BatchKind::single;
  pcie.device = interfaces::WorkStage::Device::pcie_h2d;
  pcie.host_memory_class = plan::HostMemoryClass::pinned;
  // Latency 0.02 ms + 20 GB/s (2e7 bytes/ms).
  for (double b : {1e5, 1e6, 1e8}) {
    plan::MeasurementSeries::Point p;
    p.bytes = b;
    p.work = b;
    p.min_ms = 0.02 + b / 2e7;
    p.max_ms = 0.025 + b / 2e7;
    p.sample_count = 4;
    pcie.points.push_back(p);
  }
  std::string diag;
  check(plan::insert_measurement_series(s, pcie, &diag), "pcie series inserts");
  return s;
}

void test_per_layer_kv_beats_sparse_and_cold() {
  const auto speed = make_pcie_speed();
  plan::ResidencyPolicyRequest req;
  req.max_ctx = 1024;
  req.kv_chunk_positions = 256;
  req.decode_workspace_bytes = 64ull << 20;
  req.fixed_state_bytes = 16ull << 20;
  // Enough VRAM for workspace+state (80MB) + layer 0 full KV (1024*1MB=1GB) + partial others,
  // forcing greedy fill to rank full-attention KV ahead of sparse QSA and cold experts.
  req.free_vram_bytes = (80ull << 20) + (1100ull << 20);
  req.admission_kv_only = false;

  // Layer 0: full causal attention (1 MB/pos), 8 experts (hit rate 0.125, 100 MB each)
  plan::ResidencyLayerSpec l0;
  l0.experts = 8;
  l0.top_k = 1;
  l0.one_expert_bytes = 100ull << 20;
  l0.kv_bytes_per_pos = 1ull << 20;
  l0.expert_hit_rate = 0.125;

  // Layer 1: sparse QSA attention (only 64 positions read out of 1024)
  plan::ResidencyLayerSpec l1;
  l1.experts = 8;
  l1.top_k = 1;
  l1.one_expert_bytes = 100ull << 20;
  l1.kv_bytes_per_pos = 1ull << 20;
  l1.qsa_sparse_positions = 64;
  l1.expert_hit_rate = 0.125;

  // Layer 2: GDN recurrent layer (zero KV)
  plan::ResidencyLayerSpec l2;
  l2.kv_bytes_per_pos = 0;

  req.layers = {l0, l1, l2};

  plan::ResidencyPolicyReport report;
  const auto res = plan::choose_residency(req, speed, &report);
  check(report.ok, "choose_residency succeeds: " + report.refusal_reason);
  check(report.used_plain_decode_prior, "missing round distribution declares plain decode prior");
  check(report.declared_scenario.find("plain decode") != std::string::npos, "declared scenario recorded");
  check(res.size() == 3, "returns one LayerResidency per layer");
  check(res[0].kv_device_positions == 1024, "full-attention layer 0 wins all KV positions on GPU");
  check(res[1].kv_device_positions < res[0].kv_device_positions,
        "sparse QSA layer 1 gets fewer KV positions than full-attention layer 0");
  check(res[2].kv_device_positions == 0, "GDN layer without KV keeps 0 KV positions");
}

void test_admission_kv_only_and_resplit_noop() {
  const auto speed = make_pcie_speed();
  plan::ResidencyPolicyRequest req;
  req.max_ctx = 512;
  req.kv_chunk_positions = 128;
  req.admission_kv_only = true;
  req.free_vram_bytes = 1024ull << 20;
  req.base_residency = {plan::LayerResidency{true, 4, 0}};
  plan::ResidencyLayerSpec spec;
  spec.experts = 8;
  spec.top_k = 2;
  spec.one_expert_bytes = 64ull << 20;
  spec.kv_bytes_per_pos = 512ull << 10;
  req.layers = {spec};
  req.round_distribution = {plan::ResidencyRoundSample{4, 10, 32}};

  plan::ResidencyPolicyReport report;
  const auto res = plan::choose_residency(req, speed, &report);
  check(report.ok && !report.used_plain_decode_prior, "uses measured round distribution when present");
  check(res[0].dense_on_device && res[0].resident_experts == 4,
        "admission_kv_only preserves base weight residency");
  check(res[0].kv_device_positions == 512, "admission reserves full context KV when VRAM fits");

  // Missing SpeedTable refuses cleanly.
  plan::SpeedTable empty;
  plan::ResidencyPolicyReport bad_rep;
  (void)plan::choose_residency(req, empty, &bad_rep);
  check(!bad_rep.ok && !bad_rep.missing_scope.empty(), "missing PCIe measurements refuse naming scope");

  // resplit v1 is a no-op returning current residency.
  plan::ResplitRequest rr{res, 2048ull << 20, 2048ull << 20, 512};
  const auto rres = plan::resplit(rr, speed);
  check(!rres.moved && rres.next == res && rres.reason == "v1_noop_admission_only",
        "v1 resplit is a no-op keeping admission boundaries");
}

}  // namespace

int main() {
  test_per_layer_kv_beats_sparse_and_cold();
  test_admission_kv_only_and_resplit_noop();
  return flyx::test::finish("residency_test");
}
