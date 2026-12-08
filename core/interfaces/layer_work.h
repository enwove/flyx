// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-layer work interface (2D offload, L1/L3 boundary): each layer kind's
// model code turns an L2 placement plus an execution shape plus routing data
// into an ordered list of dependent stages. L3 prices compute/kernel stages
// from measured samples and transfer stages from measured transfer rates,
// scheduling stages by their dependencies: it never branches on layer kind.
//
// Layering: pure shared types and declarations only. This header holds zero
// implementations: every formula lives next to its layer kind's model code in
// models/ (llama for plain GQA + sliding-window attention + dense FFN,
// qwen4exp for QSA attention + MoE experts).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

enum class LayerKind { transformer, embed, head };

struct ModelPassLayers {
  int embed_block = -1;
  int head_block = -1;
  uint64_t embed_bytes = 0;
  uint64_t head_bytes = 0;
  bool tied = false;
  bool enabled() const { return embed_block >= 0 && head_block >= 0; }
};

// Which device computes an offloaded expert's work. Owner-confirmed name:
// ColdExpertPath (never ColdPath, zero aliases).
enum class ColdExpertPath { gpu_reads_ram = 0, gpu_and_cpu = 1, cpu = 2 };

// Which order a candidate's prefill passes run in. Owner-confirmed name:
// PrefillOrder (never PassOrder, zero aliases).
enum class PrefillOrder { pass_by_pass = 0, layer_by_layer = 1 };

// How non-resident expert weights are accessed by the GPU path (Section 5 item d):
// kept strictly distinct because DMA timing relative to the router, byte counts
// per plane/page, and StagingRing<3> lease lifetime differ across modes.
enum class ColdExpertAccessMode {
  route_gather = 0,            // post-router gather of active cold experts only
  direct_mapped = 1,           // post-router direct GPU loads over mapped host RAM (no staging copy)
  staged_projection_hold = 2,  // full cold-backing-page upload per plane on StagingRing<3> (pre-router when held)
  predicted_prefetch = 3,      // pre-router side-stream predicted prefetch + post-router miss gather
};

// How L2 counted a quote's bytes (or a routing / access-pattern estimate):
// its own formula, a measurement, or a guess. Estimates rank labeled; only
// measurements (or proven conservative bounds) authorize execution.
enum class BytesCountedBy { backend_formula = 0, measurement = 1, estimate = 2,
                              // A proven conservative upper bound (the section-6 physical expert/QSA
                              // bound or a two-rule series bound): prices AND authorizes execution.
                              bound = 3 };

// Routing statistics: the rows each expert of each layer serves in one pass.
// Separate from SpeedTable (it is not a time): sampled from router output,
// or the section-6 physical upper bound (bound_rows_per_expert in
// core/plan/expert_touch.h: D distinct non-resident experts share T routed
// rows) where no sample exists yet. A proven physical or two-rule bound tags
// bound and prices AND authorizes execution; only a guess tags estimate.
struct ExpertRowCounts {
  // rows_per_expert[layer][expert]: the rows that expert serves in one pass.
  std::vector<std::vector<double>> rows_per_expert;
  // How the counts were established: a proven bound tags bound;
  // router-measured counts tag measurement.
  BytesCountedBy counted_by = BytesCountedBy::estimate;
};

// One layer's geometry for the shared per-block-kind work formulas in
// models/layer_work.h: EVERY model fills the SAME struct from its real
// per-layer descriptor (no per-model dims structs, no per-model formula
// copies). Pure struct, zero implementation.
struct LayerDims {
  int hidden = 0;
  int inter = 0;  // dense FFN intermediate (0 where the layer is MoE)
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0: full causal context
  int attn_gate = FLYX_GATE_NONE;  // q row layout (gate doubles q's rows)
  // Sparse QSA attention (all zero: dense): this layer's OWN per-layer
  // compress ratio / indexer fields, never one global metadata group.
  int qsa_sink = 0;        // kept prefix positions (0: dense attention)
  int qsa_keep = 0;        // kept groups per row
  int qsa_group = 0;       // positions per QSA group
  int qsa_index_heads = 0;  // indexer heads (0: no indexer on this layer)
  int qsa_index_dim = 0;   // indexer key width
  // Recurrent mixer (false: attention).
  bool recurrent = false;
  int gdn_nk = 0;
  int gdn_nv = 0;
  int gdn_dk = 0;
  int gdn_dv = 0;
  int gdn_conv = 0;
  // MoE FFN (n_experts == 0: dense).
  int n_experts = 0;
  int top_k = 0;
  int expert_inter = 0;  // one expert's intermediate width
  int shared_inter = 0;  // shared expert's intermediate width (0: none)
  // Hyper-connections and PLE where the layer has them.
  bool hc = false;
  int hc_streams = 0;
  int hc_rank = 0;
  int hc_wide = 0;
  bool has_ple = false;
  int ple_embed = 0;
  double ple_table_row_bytes = -1;  // one table row (r rows are billed, never the whole table)
  // Real byte sizes (>= 0) or -1 to derive the same set from dimensions: the
  // hook fills them from its real tensor weights, other callers leave them
  // derived.
  double attn_qkv_bytes = -1;
  double attn_o_bytes = -1;
  double attn_index_bytes = -1;
  double dense_ffn_bytes = -1;
  double moe_router_bytes = -1;
  double moe_expert_one_bytes = -1;  // one routed expert's gate+up+down
  double moe_shared_bytes = -1;
  double gdn_proj_bytes = -1;  // QKV+gate+beta+alpha projections (+ input norm)
  double gdn_conv_bytes = -1;  // conv1d weight
  double gdn_out_bytes = -1;   // out projection (+ output norm)
  double hc_mix_bytes = -1;    // one MIX block's down+up+inject (+ norm)
  double ple_bytes = -1;       // table + key + value + conv weights
  // Model-local representative block with the same ordered tensor shapes,
  // dtypes and byte counts (including scale tensors and adapters). A model
  // providing this identity must keep these measurements in its model cache.
  int weight_storage_block = -1;
  bool operator==(const LayerDims&) const = default;  // exact struct equality for KernelScope (Fix 1)
};

// L2-given placement for one layer: where its KV and experts live and how its
// weights arrive. The same (rows, context) with a different placement yields
// different work.
struct LayerPlacementInput {
  // Live residency of the layer's weight. A mapped embedding still executes on
  // the device, reading just the accessed rows of its host table.
  bool dense_on_device = true;
  // KV layout: exact positions on the device, the CPU attention segment
  // [cpu_kv_begin, cpu_kv_end), whether newly produced KV is written to host,
  // and the KV bytes of one position.
  int gpu_kv_positions = 0;
  int cpu_kv_begin = 0;
  int cpu_kv_end = 0;
  bool write_kv_to_host = false;
  double kv_bytes_per_pos = 0;
  // Separate hosted KV copy (e.g., lower-bitwidth strata copy in host RAM,
  // independent of primary K/V split by gpu_kv_positions). When true,
  // host_kv_copy_bytes_per_pos must be > 0 (missing/zero refuses).
  bool has_host_kv_copy = false;
  double host_kv_copy_bytes_per_pos = 0;
  // Scenario B numerics switch (offload-plan.md Sec 3 & Sec 9): exact below
  // the switch crosses in full, exact at/past it only via refine_fetch.
  // INT32_MAX (or >= ctx) means exact everywhere. First-principles byte
  // accounting, never a tuned constant.
  int kv_full_precision_rows = INT32_MAX;
  // Scenario B refinement selection (STRATA/AUTO; the plan never chooses it).
  // Selected pairs per row come strictly from engine numerics using the same
  // shared function the backend uses (kv_storage::strata_selected_total with
  // these parameters): the per-round selected count, not traffic. Traffic
  // (fetches) is priced from the backend refine_fetches counter means where
  // measured, else the physical bound. kv_heads <= 0 disables refinement.
  struct RefineSelection {
    int denom = 0;       // selection density (0: none, the copy alone)
    int least = 32;      // at least this many pairs (kStrataLeast)
    int recent = 0;      // plus the last this many positions
    int most = 256;      // at most this many pairs, 0 = unbounded (kStrataMost)
    int kv_heads = 0;    // KV heads the selection runs over
    bool operator==(const RefineSelection&) const = default;
  };
  RefineSelection refine_selection;
  // Resolved fetches per row for this pass (measured mean where the backend
  // counter has >= 2 samples, else the physical bound); < 0 resolves to the
  // bound inside layer_work. Transfers chunk the fetch bytes for small-
  // transfer pricing (alpha x transfers + bytes / beta); <= 0 stages whole.
  double refine_fetch_per_row = -1.0;
  int refine_transfers_per_pass = 1;
  // Copy-ring staging: chunks the hosted copy streams through per pass
  // (>= 1) and the ring slots chunks cycle over (0: whole copy, no slot
  // constraint). The engine fills backend-reported strata_copy_chunks /
  // strata_copy_slots when available; chunk-to-chunk ring-slot non-overlap is
  // modeled as an explicit edge (see copy_stage_h2d in models/layer_work.cpp).
  int copy_chunks = 1;
  int copy_ring_slots = 0;
  // The round stages its copy chunks ahead on the copy stream: a chunk waits for its ring slot, not for the layer
  // before it. False where the round runs split (a layer streams weights), because the backend then launches each
  // layer's span as a graph of its own and starts nothing ahead (backends/cuda/regions/plan.cpp forward_nodes).
  bool copy_staged_ahead = false;
  // Expert placement: resident experts of this layer, the cold experts, and
  // how the cold ones compute. On a MoE layer both lists must be explicit,
  // disjoint, and cover 0..n_experts-1 together: residency is never invented
  // (no even/odd default, no assumed path).
  std::vector<int> gpu_experts;
  std::vector<int> cold_expert_indices;
  ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
  // Section 5 item c (gpu_and_cpu): per-layer CPU share in [0.0, 1.0] of cold
  // routed pairs (from measured conditional share or explicit policy). When
  // nullopt under gpu_and_cpu, defaults to 0.5 (or the pricer's balance law).
  std::optional<double> cpu_cold_share;
  // Section 5 item d (mapped projection hold): distinguishes route-dependent
  // gathers, direct mapped loads, full staged projections, and predicted prefetch.
  ColdExpertAccessMode cold_access_mode = ColdExpertAccessMode::route_gather;
  bool hold_cold_projections = false;  // true in layer_by_layer hold_prefill: upload before router, hold across sub-passes
  bool separate_gate_up = false;       // true when gate and up are separate planes (3 StagingRing slots: 0=gate, 2=up, 1=down)
  double staged_gate_bytes = -1.0;     // cold backing page bytes for gate (or gate|up) plane (<0: derive from all cold experts)
  double staged_up_bytes = -1.0;       // cold backing page bytes for separate up plane (<0: derive when separate_gate_up)
  double staged_down_bytes = -1.0;     // cold backing page bytes for down plane (<0: derive from all cold experts)
  int cold_backing_pages = 0;          // VMM cold backing page count (for accounting and trace)
  double predicted_prefetch_hit_rate = 0.0;  // fraction [0, 1] of active cold experts hit by predicted prefetch
  // Section 5 item a: explicit fixed LayerRing slot per archived block (>=0:
  // bound to slot % n_slots; <0: assigned by archived-block parity skipping resident nodes).
  int weight_buffer_slot = -1;
  // Section 5 item b: layer carries a last-only head stage (runs once on last sub-pass of a layer-major group).
  bool has_head_last_only = false;
  // Weight residence: streamed per use (with a buffer pool), read from disk,
  // staged through pageable host memory, and the L2-quoted move sizes. The
  // quoted sizes are optional: an engaged quote carries the bytes; a missing
  // quote (nullopt) is unknown and never silently reads as 0. Where
  // stream_weights is true, L2 must quote weight_upload_bytes (and
  // disk_read_bytes + host_staging_bytes where weight_on_disk): nothing is
  // ever synthesized from dimensions.
  bool stream_weights = false;
  bool weight_on_disk = false;
  bool weight_pageable_host = false;
  std::optional<double> weight_upload_bytes;
  // For a mixed upload, the pageable part of weight_upload_bytes. Homogeneous
  // uploads use weight_pageable_host and leave this unset.
  std::optional<double> weight_upload_pageable_bytes;
  std::optional<double> host_staging_bytes;
  std::optional<double> disk_read_bytes;
  // Explicitly measured KV access positions, where L2/backend measured each
  // physical host/CPU partition independently:
  //   1. measured_gpu_pcie_kv_positions: distinct KV positions the GPU reads from host RAM over PCIe;
  //   2. measured_cpu_positions: KV positions the CPU reads and computes on.
  // Absent: that partition stays on its model/estimate and keeps its non-measurement tag.
  std::optional<double> measured_gpu_pcie_kv_positions;
  std::optional<double> measured_cpu_positions;
  bool operator==(const LayerPlacementInput&) const = default;
};

// The execution shape of one pass: r rows starting at context position p.
struct ExecutionShape {
  int rows = 0;                 // r: the rows this pass computes
  int context_pos = 0;          // p: the first row's context position
  int rows_per_pass = 0;        // the pass width (vertical streaming chunks)
  int attention_q_tile_rows = 0;  // kernel tiling factor for host-KV PCIe reads (0: no tiling)
  int cpu_threads = 0;          // CPU threads sharing parallel expert work
  flyx_dtype weight_dtype = FLYX_DT_BF16;
  flyx_dtype compute_dtype = FLYX_DT_BF16;
  flyx_dtype kv_dtype = FLYX_DT_BF16;
  std::optional<double> attention_work;  // optional exact A for fused_decode launches
  int moe_prefill_min_rows = 0;          // optional MoE decode -> prefill switch threshold (0: default FLYX_MAX_ROWS + 1)
  int gdn_round_max_rows = 0;            // optional GDN fused decode round max rows (0: default FLYX_MAX_ROWS, <0: disabled)
  // Zero-alloc fixed-size per-request launch geometry for fused_decode:
  // each request carries its own context length, row count, its session's
  // per-layer GPU KV device-position boundary, and whether that request's own
  // session layout mirrors/writes all new KV rows on this layer to host RAM.
  struct FusedRequest {
    int64_t context_pos = 0;
    int rows = 0;
    int gpu_kv_positions = 0;
    bool mirror_kv_to_host = false;
    double host_copy_bytes_per_pos = 0.0;  // required > 0 when mirror_kv_to_host is true
    bool operator==(const FusedRequest&) const = default;
  };
  std::array<FusedRequest, FLYX_MAX_ROWS> fused_requests{};
  int fused_request_count = 0;
  bool decode_round = false;
  int logits_rows = 0;
  bool all_logits = false;
};

// Rows and context positions where a layer's stage KernelScope set changes
// (e.g. decode-vs-prefill kernel switches, KV device boundary, sliding window,
// QSA sparse cap, CPU attention span). PlanTable::build collects these as
// initial cell edges so every cell has a constant scope set.
struct LayerWorkBranchPoints {
  std::vector<int> row_edges;
  std::vector<int64_t> ctx_edges;
  bool operator==(const LayerWorkBranchPoints&) const = default;
};

// Everything layer_work needs for one layer.
struct LayerWorkInput {
  LayerKind kind = LayerKind::transformer;
  int layer_index = 0;
  LayerPlacementInput placement;
  ExecutionShape shape;
  const ExpertRowCounts* expert_rows = nullptr;
  // Optional scalar MoE routing summary (Section 6: E[D] and E[T]) for pricing:
  // when engaged, build_layer_work_into computes the exact same MoE stages and
  // formulas directly from scalar (hot/cold distinct & routed rows) without
  // building per-expert vectors or CpuWorkItem lists (residency index sets are
  // validated once when BakedState is built). Executor paths leave this empty
  // and build full per-expert CpuWorkItem lists from the same layer_work code.
  struct ScalarExpertSummary {
    int resident_count = 0;
    double hot_distinct = 0.0;
    double hot_rows = 0.0;
    double cold_distinct = 0.0;
    double cold_rows = 0.0;
    BytesCountedBy counted_by = BytesCountedBy::bound;
    bool operator==(const ScalarExpertSummary&) const = default;
  };
  std::optional<ScalarExpertSummary> scalar_experts;
  // Optional (stage_id, kernel) variants supplied by the model or backend.
  // Unlisted stages keep kernel empty and never match a series point.
  std::vector<std::pair<std::string, std::string>> stage_kernels;
  // Optional non-owning pointer for zero-allocation lookup paths: when non-null,
  // read directly in place of copying `stage_kernels` into scratch.
  const std::vector<std::pair<std::string, std::string>>* stage_kernels_ref = nullptr;
};

// One stage in LayerWork::stages: a unit of work on one hardware timeline.
// No layer-kind tag: L3 schedules stages by device and depends_on only.
// Cross-pass KV visibility and weight-upload grouping are explicit typed
// flags below: L3 never interprets stage_id strings to discover them.
struct WorkStage {
  enum class Device { gpu = 0, cpu = 1, pcie_h2d = 2, pcie_d2h = 3, disk = 4, host_ram_stage = 5 };
  // Explicit single physical work axis declared by layer_work (one stage, one axis;
  // stage_work never silently falls back between flops and bytes).
  enum class WorkAxis { flops = 0, bytes = 1, attention_work = 2 };

  std::string stage_id;  // unique within the layer (e.g. "weight_upload")
  Device device = Device::gpu;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string kernel;  // kernel identity for series-point matching (never empty for matching)
  double bytes = 0;    // VRAM bytes (gpu), RAM bytes (cpu/host_ram_stage), move bytes (pcie_*/disk)
  double flops = 0;
  bool pinned_host = true;  // PCIe H2D/D2H rate selection
  bool needs_copy_start = false;  // requires copy_start_ms when bytes > 0
  bool needs_sync = false;        // requires sync_ms at the barrier/merge
  bool waits_for_weight_buffer = false;   // weight streaming: waits for a free buffer slot
  bool releases_weight_buffer = false;    // weight streaming: releases the slot when GPU use ends
  bool waits_for_prev_layer_gpu = false;  // chains to the previous layer's GPU completion
  // Section 5 item a: fixed LayerRing slot binding (>=0: bound slot; <0: archived-block parity)
  // and pageable host-bounce synchronization (waits on prior slot.uploaded before bounce copy).
  int weight_buffer_slot = -1;
  // Section 3 copy ring (Scenario B): one ring mechanism, two instances.
  // A copy chunk waits for its ring slot; the slot frees only when the scan
  // consumes it (released by the consumer stage's mask), NOT when the upload
  // finishes. Backend slot order is round-robin over the ring.
  bool waits_for_copy_slot = false;
  int copy_ring_slot = -1;
  bool releases_copy_slot = false;
  uint32_t copy_slot_release_mask = 0;
  bool needs_host_bounce = false;
  // Section 5 item b: last-only head stage executes only on the final sub-pass of a layer-major group.
  bool is_head_last_only = false;
  int measurement_rows = 0;  // positive for a stage that executes on a subset of the pass
  // Section 5 item d: StagingRing<3> held projection upload and release (distinct from LayerRing).
  bool is_expert_hold_upload = false;
  int expert_hold_slot = -1;          // 0=gate(/gate|up), 1=down, 2=separate up
  bool releases_expert_hold = false;
  uint8_t expert_hold_release_mask = 0;  // bitmask of StagingRing<3> slots released (1<<0, 1<<1, 1<<2)
  // Section 5 item c: merge stage preserves stable router-slot order.
  bool stable_merge_order = false;
  // Explicit cross-pass / grouping identity (L3 uses ONLY these, never
  // stage_id strings): weight-upload groups stream once, attention segments
  // read the previous pass's KV, and kv_writeback provides it for the next.
  bool is_weight_upload_group = false;
  bool reads_prior_pass_kv = false;
  bool writes_kv_for_next_pass = false;
  // Optional per-expert CPU parallel work: CPU compute ONLY (transfers and
  // the merge are separate stages and are never added here).
  struct CpuWorkItem {
    double bytes = 0;
    double flops = 0;
    flyx_dtype precision = FLYX_DT_BF16;
  };
  std::vector<CpuWorkItem> cpu_items;
  // Indices into LayerWork::stages that finish before this stage starts.
  std::vector<int> depends_on;
  // The layer's shared geometry (set by build_layer_work from its LayerDims):
  // L3 compares it by exact struct equality for KernelScope matching (Fix 1).
  LayerDims dims;
  // Declared single work axis for this stage (flops, bytes, or attention_work).
  WorkAxis work_axis = WorkAxis::flops;
};

// One layer's work for r rows from position p: an ordered list of dependent
// stages plus inspectable accounting. Combined layers (attention + MoE) emit
// attention stages through attn_merge first, then router and experts.
struct LayerWork {
  int layer_index = 0;
  std::vector<WorkStage> stages;
  // Strictly disjoint attention pair counts summing to the exact total.
  double gpu_attention_pairs = 0;
  double cpu_attention_pairs = 0;
  // Newly produced KV write-back, counted ONCE (plus the host/PCIe D2H share).
  double kv_writeback_bytes = 0;
  double kv_writeback_host_bytes = 0;
  // Two independent physical host/CPU KV read partitions (bytes):
  //   1. gpu_pcie_kv_bytes: KV the GPU reads from host RAM over PCIe;
  //   2. cpu_ram_kv_bytes: KV the CPU reads and computes on.
  double gpu_pcie_kv_bytes = 0;
  double cpu_ram_kv_bytes = 0;
  // Per-expert rows carried for inspection and tests.
  std::vector<double> rows_per_expert;
  // Section 5 items c & d: inspectable MoE pair conservation and projection bytes.
  double moe_hot_pairs = 0;
  double moe_gpu_cold_pairs = 0;
  double moe_cpu_cold_pairs = 0;
  double moe_gpu_cold_bytes = 0;
  double moe_cpu_cold_bytes = 0;
  double moe_mailbox_bytes = 0;
  ColdExpertAccessMode cold_access_mode = ColdExpertAccessMode::route_gather;
  double moe_staged_gate_bytes = 0;
  double moe_staged_up_bytes = 0;
  double moe_staged_down_bytes = 0;
  int moe_cold_backing_pages = 0;
  // Validity: model inputs that are incomplete or out of range refuse cleanly
  // here (valid = false with an explicit error) so L3 never prices them.
  bool valid = true;
  std::string error;
  // How the routing counts (expert_rows) and each physical host/CPU KV access
  // partition were established: a uniform prior or a modeled access pattern
  // tags estimate and never authorizes execution; a proven physical or
  // two-rule bound tags bound and authorizes like a measurement; a partition
  // tags measurement ONLY when that partition itself was observed. Modeled
  // pair splits (and any whole-pattern summary containing an estimated
  // partition) stay estimates.
  BytesCountedBy routing_counted_by = BytesCountedBy::backend_formula;
  BytesCountedBy access_pattern_counted_by = BytesCountedBy::backend_formula;
  BytesCountedBy gpu_pcie_kv_counted_by = BytesCountedBy::backend_formula;
  BytesCountedBy cpu_ram_kv_counted_by = BytesCountedBy::backend_formula;
  // The execution shape this work prices: rows and first context position.
  int rows = 0;
  int context_pos = 0;
};

}  // namespace flyx::interfaces
