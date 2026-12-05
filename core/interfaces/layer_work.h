// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-layer work interface (2D offload, L1/L3 boundary): each layer kind's
// model code turns an L2 placement plus an execution shape plus routing data
// into an ordered list of dependent stages. L3 only divides work by rates and
// schedules stages by their dependencies: it never branches on layer kind.
//
// Layering: pure shared types and declarations only. This header holds zero
// implementations: every formula lives next to its layer kind's model code in
// models/ (llama for plain GQA + sliding-window attention + dense FFN,
// qwen4exp for QSA attention + MoE experts).
#pragma once

#include <string>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

// Which device computes an offloaded expert's work.
enum class ColdPath { gpu_reads_ram = 0, gpu_and_cpu = 1, cpu = 2 };

// Which order a candidate's prefill passes run in.
enum class PassOrder { pass_by_pass = 0, layer_by_layer = 1 };

// Routing statistics: the rows each expert of each layer serves in one pass.
// Separate from SpeedTable (it is not a time): sampled from router output,
// estimated uniformly before any sample exists. L2 uses it to size cold
// traffic; layer_work uses it to size per-expert CPU work.
struct ExpertRowCounts {
  // rows_per_expert[layer][expert]: the rows that expert serves in one pass.
  std::vector<std::vector<double>> rows_per_expert;
  // Uniform routing prior: every expert of every layer serves rows * top_k /
  // n_experts rows. Declared here, defined in core/plan/speed_table.cpp.
  static ExpertRowCounts uniform_estimate(int layers, int n_experts, double rows, int top_k);
};

// L2-given placement for one layer: where its KV and experts live and how its
// weights arrive. The same (rows, context) with a different placement yields
// different work.
struct LayerPlacementInput {
  // KV layout: exact positions on the device, the CPU attention segment
  // [cpu_kv_begin, cpu_kv_end), whether newly produced KV is written to host,
  // and the KV bytes of one position.
  int gpu_kv_positions = 0;
  int cpu_kv_begin = 0;
  int cpu_kv_end = 0;
  bool write_kv_to_host = false;
  double kv_bytes_per_pos = 0;
  // Expert placement: resident experts of this layer, the cold experts, and
  // how the cold ones compute.
  std::vector<int> gpu_experts;
  std::vector<int> cold_expert_indices;
  ColdPath cold_path = ColdPath::gpu_reads_ram;
  // Weight residence: streamed per use (with a buffer pool), read from disk,
  // staged through pageable host memory, and the L2-quoted move sizes.
  bool stream_weights = false;
  bool weight_on_disk = false;
  bool weight_pageable_host = false;
  double weight_upload_bytes = 0;
  double host_staging_bytes = 0;
  double disk_read_bytes = 0;
};

// The execution shape of one pass: r rows starting at context position p.
struct ExecutionShape {
  int rows = 0;                 // r: the rows this pass computes
  int context_pos = 0;          // p: the first row's context position
  int rows_per_pass = 0;        // the pass width (vertical streaming chunks)
  int attention_q_tile_rows = 0;  // kernel tiling factor for KV reuse (0: no tiling)
  int kv_block_rows = 0;        // KV rows per fetch block (0: whole segment)
  int cpu_threads = 0;          // CPU threads sharing parallel expert work
  flyx_dtype weight_dtype = FLYX_DT_BF16;
  flyx_dtype compute_dtype = FLYX_DT_BF16;
  flyx_dtype kv_dtype = FLYX_DT_BF16;
};

// Everything layer_work needs for one layer.
struct LayerWorkInput {
  int layer_index = 0;
  LayerPlacementInput placement;
  ExecutionShape shape;
  const ExpertRowCounts* expert_rows = nullptr;
};

// One stage in LayerWork::stages: a unit of work on one hardware timeline.
// No layer-kind tag: L3 schedules stages by device and depends_on only.
struct WorkStage {
  enum class Device { gpu = 0, cpu = 1, pcie_h2d = 2, pcie_d2h = 3, disk = 4, host_ram_stage = 5 };

  std::string stage_id;  // unique within the layer (e.g. "weight_upload")
  Device device = Device::gpu;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string kernel;  // optional kernel tag for measured_stage_ms matching
  double bytes = 0;    // VRAM bytes (gpu), RAM bytes (cpu/host_ram_stage), move bytes (pcie_*/disk)
  double flops = 0;
  bool pinned_host = true;  // PCIe H2D/D2H rate selection
  bool needs_copy_start = false;  // requires copy_start_ms when bytes > 0
  bool needs_sync = false;        // requires sync_ms at the barrier/merge
  bool waits_for_weight_buffer = false;   // weight streaming: waits for a free buffer slot
  bool releases_weight_buffer = false;    // weight streaming: releases the slot when GPU use ends
  bool waits_for_prev_layer_gpu = false;  // chains to the previous layer's GPU completion
  // Optional per-expert CPU parallel work: CPU compute ONLY. Transfers and
  // the merge are separate stages and are never added here.
  struct CpuWorkItem {
    double bytes = 0;
    double flops = 0;
    flyx_dtype precision = FLYX_DT_BF16;
  };
  std::vector<CpuWorkItem> cpu_items;
  // Indices into LayerWork::stages that finish before this stage starts.
  std::vector<int> depends_on;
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
  // Newly produced KV write-back, counted ONCE.
  double kv_writeback_bytes = 0;
  // Per-expert rows carried for inspection and tests.
  std::vector<double> rows_per_expert;
};

}  // namespace flyx::interfaces
