// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified exact per-step geometry & compute/bandwidth work model derived once from flyx_model_desc + prefill_program.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::plan {

class ExpertHeatTable;

// One decode round's reads by where they happen (ExecutionMetrics' decode features, HardwareSpeeds' round regression).
struct DecodeRoundReads {
  double hbm_bytes = 0.0;        // weights and K/V read from device memory
  double host_read_bytes = 0.0;  // read over the link from host memory: weights placed there, K/V positions past the
                                 // device's part
  double cpu_cold_bytes = 0.0;   // cold expert weights the CPU reads (a layer whose cold experts run there)
};

struct LayerStepGeometry {
  int physical_layer = -1;
  double dense_weight_bytes = 0.0;
  double dense_flops_per_row = 0.0;
  int dense_launches = 0;

  // Attention / recurrent geometry for this visit.
  bool has_attn = false;
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0 = full context
  double kv_bytes_per_token = 0.0;
  // The attention's own K/V selection (the description's indexer: KvIndexerSpec::grouped_indexer_of_budget of its
  // group and token budget), read where a manifest step names none (ResourceStep::kv_indexer).  `native` false: the
  // visit reads every position it sees.  Priced on a full-context visit only (sliding_window 0).
  interfaces::KvIndexerSpec native_indexer;

  // Sparse MoE geometry (if present on this layer).
  bool has_moe = false;
  int moe_hidden = 0;
  int moe_inter = 0;
  int moe_n_experts = 0;
  int moe_top_k = 0;
  double moe_total_weight_bytes = 0.0;
  double moe_one_expert_bytes = 0.0;
  double moe_flops_per_route = 0.0;  // 2 * matrices (3; latent experts' 2) * width (hidden; latent) * moe_inter
  double moe_router_and_shared_bytes = 0.0;
  double moe_router_and_shared_flops_per_row = 0.0;

  // ABI 142 (NemoChonk), each at its old meaning until the commit that prices its mode sets it: the GDN mixer's delta
  // steps a token (1: one), the DSA indexer's heads and key width (0: none), and the MoE's latent width (0: its
  // experts read hidden).
  int gdn_updates = 1;
  int dsa_heads = 0;
  int dsa_dim = 0;
  int moe_latent = 0;
};

// One prefill pass's work, split the way calibration holds or fits each part (ExecutionMetrics).
struct PrefillPassWork {
  double gemm_flops = 0.0;       // dense + router/shared + routed experts, over every slice
  double attn_flops = 0.0;       // SDPA, each slice at its own absolute position
  int tail_rows = 0;             // a narrower last slice's width (0: every slice is the full width)
  double tail_gemm_flops = 0.0;  // that slice's part of gemm_flops
  double head_flops = 0.0;       // the head's one row of logits
  double held_bytes = 0.0;       // memory-bound reads: the head's weights (one row) and the embedding gather
};

// Immutable per-model exact work calculator shared by probe_hardware, UnifiedPlanner, ResidencySolver, and telemetry.
class ExactStepWorkModel : public std::enable_shared_from_this<ExactStepWorkModel> {
 public:
  static std::shared_ptr<ExactStepWorkModel> from_desc(
      const flyx_model_desc& desc, std::span<const flyx_node> prefill_program,
      kv_storage::KvFormat kv_format = kv_storage::KvFormat::binary16);
  static std::shared_ptr<ExactStepWorkModel> from_model(
      const interfaces::Model& model, kv_storage::KvFormat kv_format = kv_storage::KvFormat::binary16);

  bool valid() const { return !visits_.empty() || head_bytes_ > 0.0 || embed_bytes_ > 0.0; }
  int visit_count() const { return int(visits_.size()); }
  const std::vector<LayerStepGeometry>& visits() const { return visits_; }

  // Exact per-step work estimate for manifest step `step_index` at `rows` and starting context `ctx_pos`.
  StepWorkEstimate estimate_step(const interfaces::ResourceManifest& manifest, int step_index, int rows,
                                 int64_t ctx_pos) const;

  // Summary across one full forward pass (used by probe_hardware & telemetry without duplicating loops).
  void model_summary(double* out_active_decode_bytes, double* out_flops_per_row,
                     uint64_t* out_total_weight_bytes = nullptr) const;

  // Exact total FLOPs for a prefill pass of `rows` tokens starting at `pos_begin` (including causal/windowed SDPA).
  double prefill_pass_flops(int rows, int64_t pos_begin) const;

  // A prefill pass's work split as calibration fits it: `rows` tokens from absolute `pos_begin`, run in slices of
  // `slice_rows` (a layer-major pass's sub-batch; <= 0 or >= rows: one slice).
  PrefillPassWork prefill_pass_work(int rows, int64_t pos_begin, int slice_rows) const;

  // A decode round of `rows` rows at live context `ctx_pos` over a decode placement (`layers`: UnifiedPlan::layers'
  // form, the embedding first, the head last, a layer's visit in between by its physical layer), its bytes split by
  // where they are read: the head, every visit's dense and router weights, its routed experts by the share of them the
  // rows touch (the router's share of each: `heat`'s where it has a signal, else uniform), and estimate_step's one-row
  // K/V read (window-capped; a native indexer's visit its exact read).  K/V positions at or past `kv_device_positions`
  // are in host memory (< 0: all on the device).  A visit whose layer `layers` does not name reads from the device.
  DecodeRoundReads decode_round_reads(int rows, int64_t ctx_pos, std::span<const LayerResidency2D> layers,
                                      const ExpertHeatTable* heat, int64_t kv_device_positions) const;

  // Adapter callback matching PlanRequest::estimate_step_work.
  EstimateWorkForStepFn make_planner_callback() const;

 private:
  int hidden_ = 0;
  double embed_bytes_ = 0.0;
  int head_hidden_ = 0;
  int head_vocab_out_ = 0;
  double head_bytes_ = 0.0;
  uint64_t total_unique_weight_bytes_ = 0;
  std::vector<LayerStepGeometry> visits_;
  std::vector<int> phys_to_visit_;  // physical_layer -> first visit index carrying its geometry
};

}  // namespace flyx::plan
