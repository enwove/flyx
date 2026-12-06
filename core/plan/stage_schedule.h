// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 stage scheduling (2D offload): dependency-ordered scheduling of stages
// into time (Scheduler, DAG, whole-layer/wall replacement, RAM sharing).
// Pure C++ with zero threads/exec deps.
#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/series_bound.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

// Work-axis conservative bounds used when pricing stages from neighbouring
// measured points (populated only where a range/extrapolated bound applied).
struct StageTimeBound {
  std::string stage_id;
  int layer_index = -1;
  std::string kernel;
  double work = 0;
  double bound_ms = 0;
  double linear_interp_ms = 0;  // info-only linear interpolation between neighbours (0 outside span)
  std::string bound_from_samples;
  // Trace identity: the priced scope (kernel/device/precision/threads/axis)
  // and the work-axis coordinate, so the plan trace can name every priced
  // value beside the series it read.
  std::string scope;
  double axis = 0;
  bool operator==(const StageTimeBound&) const = default;
};

// One chunk's scoped work: its context span, rows, and per-layer LayerWork.
struct ChunkView {
  int ctx_lo = 0;
  int ctx_hi = 0;
  int rows = 0;
  const std::vector<interfaces::LayerWork>* layers = nullptr;  // per-layer work for THIS chunk
  int chunk = 0;
};

struct PhasePrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool all_proven = true;  // every stage priced by a matched sample or a proven bound
  std::vector<StageTimeBound> stage_time_bounds;
};

// Reusable caller-owned scratch for zero-allocation stage scheduling.
// Pre-reserved by PlanTable::init_scratch.
struct ScheduleScratch {
  struct Item {
    int layer = 0;
    int chunk = 0;
    int stage_idx = 0;
    const interfaces::WorkStage* stage = nullptr;
    int ctx_lo = 0;
    int ctx_hi = 0;
    int chunk_rows = 0;
    int seq = 0;
  };
  struct ItemKey {
    int layer = 0;
    int chunk = 0;
    int stage_idx = 0;
    bool operator==(const ItemKey&) const = default;
  };
  struct RamInterval {
    double start = 0;
    double end = 0;
    double rate = 0;
  };
  struct WholeMatch {
    const MeasuredStageSample* sample = nullptr;
    std::vector<int> nodes;
    bool scheduled = false;
  };

  std::vector<Item> items;
  // Flat edge list + CSR offsets for preds and succs (zero inner-vector allocs).
  std::vector<std::pair<int, int>> raw_edges;
  std::vector<int> pred_offsets;
  std::vector<int> pred_edges;
  std::vector<int> succ_offsets;
  std::vector<int> succ_edges;
  std::vector<int> topo;
  std::vector<int> indeg;
  std::vector<int> ready_heap;
  // Per-(chunk_slot, layer) item-index lookup table for O(1) find_node.
  std::vector<int> kv_writeback_node;
  std::vector<int> prev_layer_gpu_offsets;
  std::vector<int> prev_layer_gpu_nodes;
  // Scheduler working arrays.
  std::vector<double> slot_free;
  std::vector<RamInterval> ram_used;
  std::vector<double> ends;
  std::vector<char> done;
  std::vector<std::pair<ItemKey, double>> layer_chunk_gpu;
  std::vector<std::tuple<int, int, int>> held;
  std::vector<int> node_block;
  std::vector<WholeMatch> blocks;

  void reserve(size_t max_items, size_t max_edges, size_t max_slots) {
    items.reserve(max_items);
    raw_edges.reserve(max_edges);
    pred_offsets.reserve(max_items + 1);
    pred_edges.reserve(max_edges);
    succ_offsets.reserve(max_items + 1);
    succ_edges.reserve(max_edges);
    topo.reserve(max_items);
    indeg.reserve(max_items);
    ready_heap.reserve(max_items);
    kv_writeback_node.reserve(max_items);
    prev_layer_gpu_offsets.reserve(max_items + 1);
    prev_layer_gpu_nodes.reserve(max_items);
    slot_free.reserve(max_slots);
    ram_used.reserve(max_items * 2);
    ends.reserve(max_items);
    done.reserve(max_items);
    layer_chunk_gpu.reserve(max_items);
    held.reserve(max_items);
    node_block.reserve(max_items);
  }

  size_t allocated_bytes() const {
    size_t bytes = 0;
    bytes += items.capacity() * sizeof(Item);
    bytes += raw_edges.capacity() * sizeof(std::pair<int, int>);
    bytes += pred_offsets.capacity() * sizeof(int);
    bytes += pred_edges.capacity() * sizeof(int);
    bytes += succ_offsets.capacity() * sizeof(int);
    bytes += succ_edges.capacity() * sizeof(int);
    bytes += topo.capacity() * sizeof(int);
    bytes += indeg.capacity() * sizeof(int);
    bytes += ready_heap.capacity() * sizeof(int);
    bytes += kv_writeback_node.capacity() * sizeof(int);
    bytes += prev_layer_gpu_offsets.capacity() * sizeof(int);
    bytes += prev_layer_gpu_nodes.capacity() * sizeof(int);
    bytes += slot_free.capacity() * sizeof(double);
    bytes += ram_used.capacity() * sizeof(RamInterval);
    bytes += ends.capacity() * sizeof(double);
    bytes += done.capacity() * sizeof(char);
    bytes += layer_chunk_gpu.capacity() * sizeof(std::pair<ItemKey, double>);
    bytes += held.capacity() * sizeof(std::tuple<int, int, int>);
    bytes += node_block.capacity() * sizeof(int);
    bytes += blocks.capacity() * sizeof(WholeMatch);
    for (const auto& b : blocks) bytes += b.nodes.capacity() * sizeof(int);
    return bytes;
  }
};

bool validate_stages(const std::vector<interfaces::WorkStage>& stages, std::string* why);

PhasePrice price_chunks(const std::vector<ChunkView>& chunks, const OffloadPlan& placement,
                        const std::optional<int>& buffer_count, const SpeedTable& speed,
                        const std::vector<LogicalMeasurementSeries>& series_index,
                        const DiagnosticPeakRates* peaks, WorkPhase phase,
                        const std::string& candidate_id, const std::string& scope, int cpu_threads,
                        std::vector<MeasuredTimeDiff>* measured_time_diffs,
                        const TimeSource* time_source = nullptr,
                        ScheduleScratch* scratch = nullptr,
                        bool collect_bounds = false,
                        const std::string* precomputed_pkey = nullptr);

}  // namespace flyx::plan
