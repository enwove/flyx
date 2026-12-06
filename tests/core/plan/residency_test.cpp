// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// choose_residency / resplit seam unit tests (offload-plan.md Sections 9 & 13): greedy ranking by measured time
// saved per byte per committed token, first-load declared scenario, measured distribution ordering, resplit no-op.
#include "core/plan/residency.h"

#include "core/plan/memory_table.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// SpeedTable with a single measured pinned H2D rate (bytes/ms) for every size: time = bytes / rate.
plan::SpeedTable speed_with_rate(double bytes_per_ms) {
  plan::SpeedTable s;
  plan::PcieRates::Point p;
  p.bytes = 1 << 20;
  plan::SpeedTableValue v;
  v.value = bytes_per_ms;
  v.counted_by = plan::TimeCountedBy::measurement;
  v.sample_count = 4;
  p.rate = v;
  s.pcie.h2d_pinned.push_back(p);
  // A second point so the two-rule bound interpolates at every test size.
  plan::PcieRates::Point q = p;
  q.bytes = 1 << 30;
  q.rate = v;
  s.pcie.h2d_pinned.push_back(q);
  return s;
}

plan::MemoryTable empty_table() {
  plan::MemoryTable::Backend be;
  return plan::MemoryTable(std::move(be), {});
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
  speed.pcie.h2d_pinned.push_back(
      {1ull << 20, {1e7, plan::TimeCountedBy::measurement, 4, "pcie", false}});
  speed.pcie.h2d_pinned.push_back(
      {4ull << 20, {2e7, plan::TimeCountedBy::measurement, 4, "pcie", false}});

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
  plan::MemoryTable tbl(plan::MemoryTable::Backend{}, {e0, e1});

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

}  // namespace

int main() {
  greedy_kv_beats_cold_experts();
  greedy_tight_budget_ranks_ratio();
  first_load_declared_scenario();
  measured_dist_drives_ordering();
  resplit_v1_noop();
  two_rule_interpolation_and_stop_on_unfit();
  return flyx::test::finish("residency_test");
}
