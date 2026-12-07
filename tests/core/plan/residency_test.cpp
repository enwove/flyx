// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency selection & resplit tests (2D offload Sections 7, 9, 13).
#include "core/plan/residency.h"

#include <string>
#include <vector>

#include "core/plan/memory_table.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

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
  for (double b : {1e5, 1e6, 2e9}) {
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

// SpeedTable with a single measured pinned H2D rate (bytes/ms) for every size: time = bytes / rate.
plan::SpeedTable speed_with_rate(double bytes_per_ms) {
  plan::SpeedTable s;
  plan::MeasurementSeries ms;
  ms.varies = plan::MeasurementSeries::Varies::bytes;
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

plan::MemoryTable empty_table() {
  return plan::MemoryTable(plan::MemoryTable::ObservedSizing{}, {});
}

void greedy_kv_beats_cold_experts() {
  // High-read KV chunks beat cold experts; sparse/window layers rank per their own read cost (hit_rate).
  plan::ResidencyInput in;
  in.n_layers = 1;
  in.vram_budget_bytes = 10ull << 20;
  in.workspace_bytes = 1ull << 20;
  in.committed_state_bytes = 1ull << 20;
  // 1 MiB cold expert, rarely touched (hit 0.05); 1 MiB KV chunk read every round (hit 1.0).
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kExpert, 3, 1ull << 20, 0.05, 0});
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 1.0, 512});
  // Sparse layer chunk with half the read cost ranks below the full-read chunk.
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 0.5, 512});
  const auto out =
      plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
  check(out.seam == plan::kResidencySeamName, "seam name recorded");
  check(out.layers.size() == 1, "one layer out");
  // Budget fits all three (8 MiB free after reserves); the KV chunks must rank above the cold expert.
  // With room for all, all are taken; ranking is proven by a tight budget below.
  check(out.layers[0].kv_device_positions == 1024, "both KV chunks taken with room");
  check(out.layers[0].resident_experts == 1, "expert taken with room");
}

void greedy_tight_budget_ranks_ratio() {
  // Tight budget: only the highest ratio (KV full-read) fits; cold expert loses.
  plan::ResidencyInput in;
  in.n_layers = 1;
  in.vram_budget_bytes = 3ull << 20;  // workspace 1 + committed 1 leaves 1 MiB for one block
  in.workspace_bytes = 1ull << 20;
  in.committed_state_bytes = 1ull << 20;
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kExpert, 0, 1ull << 20, 0.05, 0});
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 1.0, 256});
  const auto out = plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
  check(out.layers[0].kv_device_positions == 256, "tight budget takes the KV chunk (high read/byte)");
  check(out.layers[0].resident_experts == 0, "tight budget leaves the cold expert (low read/byte)");
}

void first_load_declared_scenario() {
  // Empty distribution => declared "plain decode: 1 row, 1 token per round", logged in note; draft cap only
  // checks workspace fit, never the average width.
  plan::ResidencyInput in;
  in.n_layers = 1;
  in.vram_budget_bytes = 8ull << 20;
  in.workspace_bytes = 1ull << 20;
  in.committed_state_bytes = 1ull << 20;
  in.dist = {};
  in.draft_cap_rows = 16;  // cap must not enter the average width
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 1.0, 128});
  const auto out = plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
  check(out.note.find("plain decode: 1 row, 1 token per round") != std::string::npos,
        "first load logs the declared plain-decode scenario (" + out.note + ")");
  check(out.layers[0].kv_device_positions == 128, "declared scenario still fills KV");
}

void measured_dist_drives_ordering() {
  // With a measured drafter distribution (wide rounds committing few tokens), time per committed token drives
  // ordering: a block read every wide round outranks one read rarely, even at the same bytes.
  plan::ResidencyInput in;
  in.n_layers = 1;
  in.vram_budget_bytes = 3ull << 20;
  in.workspace_bytes = 1ull << 20;
  in.committed_state_bytes = 1ull << 20;
  in.dist = {{4, 2, 100}};  // width-4 rounds committing 2 tokens (drafter), 100 rounds
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kExpert, 0, 1ull << 20, 0.1, 0});
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 1.0, 64});
  const auto out = plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
  check(out.note.find("measured") != std::string::npos, "measured distribution noted (" + out.note + ")");
  check(out.layers[0].kv_device_positions == 64, "measured dist: KV wins per committed token");
  check(out.layers[0].resident_experts == 0, "measured dist: rare expert loses per committed token");
}

void resplit_v1_noop() {
  // resplit v1 leaves per-layer boundaries unchanged (never claims re-split is impossible: relayout is next).
  const std::vector<plan::LayerResidency> cur = {{true, 4, 1024}, {false, 0, 256}};
  plan::ResidencyInput in;
  in.n_layers = 2;
  const auto next = plan::resplit(cur, in);
  check(next == cur, "resplit v1 is a clean no-op");
}

void two_rule_interpolation_and_stop_on_unfit() {
  // Blocking 7 probes:
  // 1) Interpolated size (2 MiB between 1 MiB and 4 MiB measured points) uses two-rule bound cleanly.
  // 2) Greedy fill stops at the first highest-ratio block that does not fit (never skips to smaller blocks).
  // 3) Block byte sizes and host storage class are read from MemoryTable when blocks omit bytes.
  plan::SpeedTable speed;
  {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    ms.cpu_threads = 1;
    const double b1 = double(1ull << 20);
    const double b2 = double(4ull << 20);
    ms.points = {
        {0, 0, 0, b1, b1 / 1e7, b1 / 1e7, 4, 0.0},
        {0, 0, 0, b2, b2 / 2e7, b2 / 2e7, 4, 0.0},
    };
    speed.measurement_series.push_back(std::move(ms));
  }

  plan::MemoryEntry e0;
  e0.layer = 0;
  e0.kind = plan::MemoryEntry::Kind::whole_layer;
  e0.location = plan::MemoryLocation::pinned_ram;
  e0.bytes = 2ull << 20;  // 2 MiB strictly between 1 MiB and 4 MiB points
  plan::MemoryEntry e1;
  e1.layer = 1;
  e1.kind = plan::MemoryEntry::Kind::whole_layer;
  e1.location = plan::MemoryLocation::pinned_ram;
  e1.bytes = 1ull << 20;
  plan::MemoryTable tbl(plan::MemoryTable::ObservedSizing{}, {e0, e1});

  // Fits 2 MiB dense block priced via two-rule interpolation (0 bytes supplied in ResidencyBlock -> reads table).
  {
    plan::ResidencyInput in;
    in.n_layers = 2;
    in.vram_budget_bytes = 2ull << 20;
    in.blocks.push_back({0, plan::ResidencyBlock::Kind::kDense, -1, 0, 1.0, 0});
    const auto out = plan::choose_residency(tbl, speed, in);
    check(out.layers.size() == 2 && out.layers[0].dense_on_device,
          "Blocking 7: 2 MiB interpolated block between 1 MiB and 4 MiB points places cleanly from table");
  }

  // Stop on first unfittable block: highest-ratio 2 MiB block fails 1.5 MiB budget -> lower-ratio 1 MiB
  // block MUST NOT be placed afterwards.
  {
    plan::ResidencyInput in;
    in.n_layers = 2;
    in.vram_budget_bytes = (1ull << 20) + (512ull << 10);  // 1.5 MiB
    in.blocks.push_back({0, plan::ResidencyBlock::Kind::kDense, -1, 2ull << 20, 1.0, 0});
    in.blocks.push_back({1, plan::ResidencyBlock::Kind::kDense, -1, 1ull << 20, 0.25, 0});
    const auto out = plan::choose_residency(tbl, speed, in);
    check(out.layers.size() == 2 && !out.layers[0].dense_on_device && !out.layers[1].dense_on_device,
          "Blocking 7: stops on first unfittable block (does not skip to smaller lower-ratio block)");
  }
}

void round2_blocking4_disk_unmeasured_and_mixed_dense_moe_kv() {
  // PR4 Fix Round 2 Blocking 4 (Finding 7) reviewer probes:
  // 1. Disk-only unmeasured probe: physics_estimate or 0-sample disk rate MUST refuse (!out.ok,
  //    names disk scope, places ZERO blocks); real measured disk rate (sample_count >= 1) places cleanly.
  {
    plan::MemoryEntry disk_e;
    disk_e.layer = 0;
    disk_e.kind = plan::MemoryEntry::Kind::whole_layer;
    disk_e.location = plan::MemoryLocation::disk;
    disk_e.bytes = 2ull << 20;
    plan::MemoryTable disk_tbl(plan::MemoryTable::ObservedSizing{}, {disk_e});

    plan::ResidencyInput in;
    in.n_layers = 1;
    in.vram_budget_bytes = 4ull << 20;
    in.blocks.push_back({0, plan::ResidencyBlock::Kind::kDense, -1, 2ull << 20, 1.0, 0});

    // (a) physics_estimate disk rate -> MUST refuse, zero blocks placed!
    {
      plan::SpeedTable sp;
      sp.disk_read_bytes_per_ms = {1e6, plan::TimeCountedBy::physics_estimate, 0, "disk", false};
      const auto out = plan::choose_residency(disk_tbl, sp, in);
      check(!out.ok && !out.missing_scopes.empty() && !out.layers[0].dense_on_device,
            "Round 2 Blocking 4: physics_estimate disk rate refuses & places 0 blocks (" + out.note + ")");
      check(out.note.find("disk") != std::string::npos,
            "Round 2 Blocking 4: refusal names disk scope: " + out.note);
    }

    // (b) measurement with sample_count == 0 -> MUST refuse, zero blocks placed!
    {
      plan::SpeedTable sp;
      sp.disk_read_bytes_per_ms = {1e6, plan::TimeCountedBy::measurement, 0, "disk", false};
      const auto out = plan::choose_residency(disk_tbl, sp, in);
      check(!out.ok && !out.layers[0].dense_on_device,
            "Round 2 Blocking 4: 0-sample disk measurement refuses & places 0 blocks");
    }

    // (c) unmeasured / physics_estimate (sample_count == 0) PCIe rate -> MUST refuse, zero blocks placed!
    {
      plan::MemoryEntry pin_e = disk_e;
      pin_e.location = plan::MemoryLocation::pinned_ram;
      plan::MemoryTable pin_tbl(plan::MemoryTable::ObservedSizing{}, {pin_e});
      plan::SpeedTable sp;
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::bytes;
      ms.device = interfaces::WorkStage::Device::pcie_h2d;
      ms.host_memory_class = plan::HostMemoryClass::pinned;
      ms.cpu_threads = 1;
      const double b = double(2ull << 20);
      ms.points = {{0, 0, 0, b, b / 1e7, b / 1e7, 0, 0.0}};
      sp.measurement_series.push_back(std::move(ms));
      const auto out = plan::choose_residency(pin_tbl, sp, in);
      check(!out.ok && !out.missing_scopes.empty() && !out.layers[0].dense_on_device,
            "Round 2 Blocking 4: unmeasured PCIe rate refuses & places 0 blocks (" + out.note + ")");
    }

    // (d) real measured disk rate (sample_count == 3) -> succeeds and places layer 0!
    {
      plan::SpeedTable sp;
      sp.disk_read_bytes_per_ms = {1e6, plan::TimeCountedBy::measurement, 3, "disk", false};
      const auto out = plan::choose_residency(disk_tbl, sp, in);
      check(out.ok && out.missing_scopes.empty() && out.layers[0].dense_on_device,
            "Round 2 Blocking 4: real measured disk rate (sample_count=3) places block cleanly");
    }

    // A contradicted series refuses even at an exact point with a good scalar rate.
    {
      plan::SpeedTable sp;
      sp.disk_read_bytes_per_ms = {1e6, plan::TimeCountedBy::measurement, 3, "disk", false};
      plan::MeasurementSeries series;
      series.device = interfaces::WorkStage::Device::disk;
      series.varies = plan::MeasurementSeries::Varies::bytes;
      series.points = {{1, 0, 0, double(1 << 20), 10.0, 10.0, 4, 0.0},
                       {1, 0, 0, double(2 << 20),  5.0,  5.0, 4, 0.0}};
      sp.measurement_series = {series};
      const auto out = plan::choose_residency(disk_tbl, sp, in);
      check(!out.ok && !out.layers[0].dense_on_device && out.note.find("disk_read") != std::string::npos,
            "B7: a contradicted disk series cannot fall back to the measured scalar rate");
    }
  }

  // 2. Mixed dense + MoE + per-layer KV competition:
  //    Layer 0: dense-only (n_experts=0) + full-attention KV (hit_rate=1.0)
  //    Layer 1: MoE (n_experts=4, top_k=2, unmeasured physical upper bound hit_rate=1.0) +
  //             sliding-window/sparse KV (hit_rate=0.25).
  //    Under 4 MiB VRAM: dense layer 0 (1 MiB, ratio 1.0), layer 0 full KV (1 MiB, ratio 1.0),
  //    and 2 MoE experts on layer 1 (1 MiB each, ratio 1.0) fit; sparse KV (hit_rate=0.25) is
  //    outranked! Layer 0 has resident_experts==0 while MoE layer 1 has resident_experts==2 > 0!
  {
    plan::ResidencyInput in;
    in.n_layers = 2;
    in.vram_budget_bytes = 4ull << 20;
    // Layer 0 dense + full-attention KV
    in.blocks.push_back({0, plan::ResidencyBlock::Kind::kDense, -1, 1ull << 20, 1.0, 0});
    in.blocks.push_back({0, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 1.0, 512});
    // Layer 1 MoE (4 experts, top_k=2, physical bound hit_rate=1.0, has_measured_hit=false) + sparse KV (0.25)
    for (int e = 0; e < 4; ++e) {
      plan::ResidencyBlock eb;
      eb.layer = 1;
      eb.kind = plan::ResidencyBlock::Kind::kExpert;
      eb.expert = e;
      eb.bytes = 1ull << 20;
      eb.hit_rate = 1.0;
      eb.top_k = 2;
      eb.n_experts = 4;
      eb.has_measured_hit = false;
      in.blocks.push_back(eb);
    }
    in.blocks.push_back({1, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 20, 0.25, 512});

    const auto out = plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
    check(out.ok && out.layers.size() == 2, "Round 2 Blocking 4: mixed dense+MoE+KV succeeds");
    check(out.layers[0].dense_on_device && out.layers[0].kv_device_positions == 512 &&
              out.layers[0].resident_experts == 0,
          "Round 2 Blocking 4: layer 0 dense + full KV placed; resident_experts == 0");
    check(out.layers[1].resident_experts == 2 && out.layers[1].kv_device_positions == 0,
          "Round 2 Blocking 4: MoE layer 1 keeps 2 resident experts (not collapsed by dense layer 0) and beats sparse KV");
  }

  {
    plan::ResidencyInput in;
    in.n_layers = 2;
    in.vram_budget_bytes = 128ull << 20;
    in.blocks = {{0, plan::ResidencyBlock::Kind::kDense, -1, 512ull << 20},
                 {1, plan::ResidencyBlock::Kind::kDense, -1, 64ull << 20}};
    plan::SpeedTable speed;
    {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::bytes;
      ms.device = interfaces::WorkStage::Device::pcie_h2d;
      ms.host_memory_class = plan::HostMemoryClass::pinned;
      ms.cpu_threads = 1;
      const double b1 = double(64ull << 20);
      const double b2 = double(512ull << 20);
      ms.points = {
          {0, 0, 0, b1, b1 / double(8ull << 20), b1 / double(8ull << 20), 4, 0.0},
          {0, 0, 0, b2, b2 / double(16ull << 20), b2 / double(16ull << 20), 4, 0.0},
      };
      speed.measurement_series.push_back(std::move(ms));
    }
    const auto arbitrary = plan::choose_residency(empty_table(), speed, in);
    check(arbitrary.ok && !arbitrary.layers[0].dense_on_device && arbitrary.layers[1].dense_on_device,
          "B7: arbitrary placement can select the faster per-byte second dense layer alone");
    in.dense_prefix_only = true;
    const auto prefix = plan::choose_residency(empty_table(), speed, in);
    check(prefix.ok && !prefix.layers[0].dense_on_device && !prefix.layers[1].dense_on_device,
          "B7: prefix placement cannot select the second dense layer alone");
  }

  {
    plan::ResidencyInput in;
    in.n_layers = 3;
    in.dense_prefix_only = true;
    in.uniform_moe_experts = true;
    in.vram_budget_bytes = 4ull << 20;
    in.blocks = {{0, plan::ResidencyBlock::Kind::kDense, -1, 1ull << 20},
                 {1, plan::ResidencyBlock::Kind::kExpert, 0, 1ull << 20},
                 {1, plan::ResidencyBlock::Kind::kExpert, 1, 1ull << 20},
                 {2, plan::ResidencyBlock::Kind::kExpert, 0, 1ull << 20},
                 {2, plan::ResidencyBlock::Kind::kExpert, 1, 1ull << 20}};
    // The cap still occupies this slot in the layer where it saves no time.
    in.blocks[3].hit_rate = 0;
    const auto out = plan::choose_residency(empty_table(), speed_with_rate(1e9), in);
    check(out.ok && out.layers[0].dense_on_device && out.layers[0].resident_experts == 0 &&
              out.layers[1].resident_experts == 1 && out.layers[2].resident_experts == 1,
          "B7: one common executable expert cap applies to MoE layers only");
  }
}

}  // namespace

int main() {
  test_per_layer_kv_beats_sparse_and_cold();
  test_admission_kv_only_and_resplit_noop();
  greedy_kv_beats_cold_experts();
  greedy_tight_budget_ranks_ratio();
  first_load_declared_scenario();
  measured_dist_drives_ordering();
  resplit_v1_noop();
  two_rule_interpolation_and_stop_on_unfit();
  round2_blocking4_disk_unmeasured_and_mixed_dense_moe_kv();
  return flyx::test::finish("residency_test");
}
