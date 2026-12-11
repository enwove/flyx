// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::layer_inputs_for (core/plan/layer_inputs.h): the one place a plan
// field becomes model input. Canonical first-N expert lists from the plan's
// resident count, per-layer KV boundary from that layer's LayerResidency.
#include <vector>

#include "core/plan/layer_inputs.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

plan::BakedState baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 4, 2048}};
  b.layer_static = {plan::LayerStatic{8, 2, 256.0}};
  b.cpu_threads = 8;
  return b;
}

plan::OffloadPlan plan() {
  return plan::make_uniform_plan(1, true, 4, 256, interfaces::ColdExpertPath::gpu_reads_ram,
                                 interfaces::PrefillOrder::pass_by_pass);
}

void moE_layer() {
  const auto in = plan::layer_inputs_for(plan(), baked(), 0);
  check(in.gpu_experts == std::vector<int>{0, 1, 2, 3}, "canonical first-N resident experts");
  check(in.cold_expert_indices == std::vector<int>{4, 5, 6, 7}, "the rest are cold");
  check(in.cold_path == interfaces::ColdExpertPath::gpu_reads_ram, "cold path comes from the plan");
  check(in.gpu_kv_positions == 2048, "KV device boundary comes from that layer's residency");
  check(in.cpu_kv_begin == 0 && in.cpu_kv_end == 0, "no CPU attention segment yet");
  check(!in.write_kv_to_host, "KV never follows weights out");
  check(in.kv_bytes_per_pos == 256.0, "KV bytes per position from static shape");
  check(in.stream_weights, "a MoE layer with cold experts streams");
  check(!in.weight_upload_bytes.has_value() && !in.host_staging_bytes.has_value() &&
            !in.disk_read_bytes.has_value(),
        "L2-quoted byte sizes stay nullopt for the pricer to overlay");
  check(!in.measured_gpu_pcie_kv_positions.has_value() && !in.measured_cpu_positions.has_value(),
        "measured KV partitions stay nullopt (unobserved)");
}

void resident_counts() {
  // All resident: nothing cold, nothing streams.
  plan::OffloadPlan p = plan();
  for (auto& lp : p.layers) lp.resident_experts = 8;
  const auto full = plan::layer_inputs_for(p, baked(), 0);
  check(full.gpu_experts.size() == 8 && full.cold_expert_indices.empty(), "all resident: no cold experts");
  check(!full.stream_weights, "all resident: nothing streams");
  // Over-count clamps to the layer's experts.
  for (auto& lp : p.layers) lp.resident_experts = 100;
  const auto clamped = plan::layer_inputs_for(p, baked(), 0);
  check(clamped.gpu_experts.size() == 8 && clamped.cold_expert_indices.empty(), "resident count clamps to experts");
  // Dense layer off the device streams whole.
  plan::BakedState b = baked();
  b.residency = {plan::LayerResidency{false, 0, 1024}};
  b.layer_static = {plan::LayerStatic{0, 0, 128.0}};
  plan::OffloadPlan p_off = plan();
  p_off.layers[0].dense_on_device = false;
  const auto dense = plan::layer_inputs_for(p_off, b, 0);
  check(dense.gpu_experts.empty() && dense.cold_expert_indices.empty(), "dense layer has no experts");
  check(dense.stream_weights, "dense layer off the device streams");
  check(dense.gpu_kv_positions == 1024, "dense layer KV boundary from its residency");
  // Dense layer on the device: nothing streams.
  b.residency = {plan::LayerResidency{true, 0, 1024}};
  check(!plan::layer_inputs_for(plan(), b, 0).stream_weights, "dense layer on the device streams nothing");
}

void unknown_layer() {
  const auto in = plan::layer_inputs_for(plan(), baked(), 5);
  check(in.gpu_experts.empty() && in.cold_expert_indices.empty(), "unknown layer: no expert lists");
  check(in.gpu_kv_positions == 0, "unknown layer: no KV boundary");
}

void staged_experts_use_the_proposed_placement() {
  auto b = baked();
  auto& st = b.layer_static.front();
  st.stage_min_rows = 1024;
  st.prefill_copy_by_resident_count = {{0, {3072, 0, 2048}}, {4, {1536, 0, 1024}}, {8, {0, 0, 0}}};
  auto p = plan();
  const auto narrow = plan::layer_inputs_for(p, b, 0);
  check(narrow.cold_access_mode == interfaces::ColdExpertAccessMode::route_gather, "narrow paths keep their own mechanics");
  p.rows_per_pass = 4096;
  const auto partial = plan::layer_inputs_for(p, b, 0);
  check(partial.cold_access_mode == interfaces::ColdExpertAccessMode::staged_projection_hold &&
        partial.staged_gate_bytes == 1536 && partial.staged_down_bytes == 1024,
        "wide passes use the backend's measured copy geometry for their own count");
  p.layers.front().resident_experts = 0;
  const auto loan = plan::layer_inputs_for(p, b, 0);
  check(loan.staged_gate_bytes == 3072 && loan.staged_down_bytes == 2048 && loan.gpu_kv_positions == 2048,
        "further expert drops change only the mapped expert projection copies");
}

}  // namespace

int main() {
  moE_layer();
  resident_counts();
  unknown_layer();
  staged_experts_use_the_proposed_placement();
  return flyx::test::finish("layer_inputs_test");
}
