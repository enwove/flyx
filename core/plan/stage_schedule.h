// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 stage scheduling (2D offload): dependency-ordered scheduling of stages
// into time (Scheduler, DAG, whole-layer/wall replacement, RAM sharing).
// Pure C++ with zero threads/exec deps.
#pragma once

#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/series_bound.h"
#include "core/plan/split_passes.h"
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
  int group_id = 0;  // outer invocation / forward_layer_major group boundary
};

// Section 5 item e: explicit labeling of how concurrent host RAM users are modeled.
enum class RamContentionMode {
  joint_measured_rates = 0,     // class-specific concurrent CPU+DMA / H2D+D2H measured rates
  aggregate_bandwidth_cap = 1,  // single aggregate shared_ram_bytes_per_ms capacity cap
  conservative_serialized = 2,  // conservative serialized score when concurrency is unmeasured
};

const char* ram_contention_mode_name(RamContentionMode mode) noexcept;

// One ring mechanism, two instances (Section 3 copy ring; Section 5 item a
// layer ring migrates here when its held/uploaded semantics are expressed on
// it): N round-robin slots, each free for acquire at free_at[slot]. A chunk's
// upload starts only when its slot is free; the slot frees only when the
// scan consumes it (released by the consumer stage's mask), NOT when the
// upload finishes.
struct RingSlots {
  std::vector<double> free_at;
  void resize(int n) { free_at.assign(size_t(std::max(0, n)), 0.0); }
  int count() const { return int(free_at.size()); }
  bool empty() const { return free_at.empty(); }
  void clear() { free_at.clear(); }
  void grow_for(int slot) {
    if (slot >= 0 && size_t(slot) >= free_at.size()) free_at.resize(size_t(slot) + 1, 0.0);
  }
  double acquire(int slot, double now) const {
    if (slot < 0 || size_t(slot) >= free_at.size()) return now;
    return std::max(now, free_at[size_t(slot)]);
  }
  void occupy(int slot) {
    if (slot < 0) return;
    grow_for(slot);
    free_at[size_t(slot)] = std::numeric_limits<double>::infinity();
  }
  void release(int slot, double at) {
    if (slot < 0) return;
    grow_for(slot);
    if (at < free_at[size_t(slot)]) free_at[size_t(slot)] = at;
  }
  void release_mask(uint32_t mask, double at) {
    for (int s = 0; mask != 0 && s < 32; ++s, mask >>= 1) {
      if (mask & 1u) release(s, at);
    }
  }
  bool operator==(const RingSlots&) const = default;
};

// Section 5 item e: joint class-specific service evidence for the given host
// memory class and CPU thread count (nullptr when unmeasured). Shared by the
// one-shot and streaming schedulers so both price the same joint evidence.
const ConcurrentRamProfile* find_joint_ram_profile(const SpeedTable& speed, int cpu_threads,
                                                   HostMemoryClass mem_class);

// Optional per-stage scheduled timeline record (populated only when trace is requested).
struct ScheduledEventTrace {
  int layer = -1;
  int chunk = -1;
  int group_id = 0;
  int stage_idx = -1;
  std::string stage_id;
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  int slot = -1;
  double start_ms = 0;
  double end_ms = 0;
  double bytes = 0;
  bool is_weight_upload = false;
  bool is_expert_hold = false;
  bool is_exposed_transfer = false;
  bool operator==(const ScheduledEventTrace&) const = default;
};

// Recorded simultaneous RAM overlap interval under joint_measured_rates.
struct RamOverlapInterval {
  double start_ms = 0;
  double end_ms = 0;
  bool cpu_active = false;
  bool h2d_active = false;
  bool d2h_active = false;
  bool operator==(const RamOverlapInterval&) const = default;
};

struct PhasePrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  double noise_ms = 0;  // sum over priced stages of min-max spread of the measured points read
  bool has_estimates = false;
  bool all_proven = true;  // every stage priced by a matched sample or a proven bound
  RamContentionMode ram_contention_mode = RamContentionMode::conservative_serialized;
  // Scenario B copy-ring slot wait (Section 3): time chunk uploads waited for
  // a ring slot beyond every other constraint. When positive while compute
  // could still hide more upload, the trace records it as a gap (time more
  // slots would save and the VRAM they would cost).
  double copy_slot_wait_ms = 0.0;
  // Scenario B bidirectional demand (Section 5e): the pass moves bytes H2D and
  // D2H concurrently (e.g. prefill streaming weights/copies up while writing
  // new KV to host). Without a joint H2D+D2H profile the two directions are
  // priced on separate clocks, i.e. free bidirectional overlap is assumed and
  // flagged here; with BakedState::require_joint_h2d_d2h the price refuses.
  bool bidirectional_h2d_d2h = false;
  bool assumes_free_bidirectional_overlap = false;
  // Scenario B shared-queue vs compute finish (Section 3): the shared H2D
  // queue finish against the compute finish, for C vs T and the free budget.
  double h2d_finish_ms = 0.0;
  double gpu_finish_ms = 0.0;
  int dense_hold_count = 0;
  int expert_hold_count = 0;
  int head_exec_count = 0;
  int group_drain_count = 0;
  std::vector<StageTimeBound> stage_time_bounds;
  std::vector<ScheduledEventTrace> events;
  std::vector<RamOverlapInterval> ram_overlaps;
};

// Reusable caller-owned scratch for zero-allocation stage scheduling.
// Pre-reserved by PlanTable::init_scratch.
struct ScheduleScratch {
  // Generous yet compact per-lookup ceiling on shared-RAM intervals (4096 * 24 B = 96 KiB).
  // Any multi-survivor cell whose provable RAM interval upper bound exceeds this
  // ceiling is bisected at PlanTable::build time until resolved to a single winner.
  static constexpr size_t kMaxLookupRamIntervals = 4096;

  struct Item {
    int layer = 0;
    int chunk = 0;
    int stage_idx = 0;
    const interfaces::WorkStage* stage = nullptr;
    int ctx_lo = 0;
    int ctx_hi = 0;
    int chunk_rows = 0;
    int seq = 0;
    int assigned_slot = -1;  // fixed LayerRing or StagingRing<3> slot (-1 if none)
    bool is_last_subpass_in_group = true;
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
  struct StageSeg {
    double work = 0;
    double seg_w_lo = 0;
    double seg_w_hi = 0;
    int seg_tag = 0;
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
  std::vector<double> slot_uploaded;
  // Scenario B copy-ring slots (Section 3): one RingSlots instance beside the
  // layer ring, sized on first use from the stages' copy_ring_slot indices.
  RingSlots copy_slots;
  double expert_slot_free[3] = {0, 0, 0};
  std::vector<RamInterval> ram_used;
  std::vector<double> starts;
  std::vector<double> ends;
  std::vector<int> crit_pred;
  std::vector<char> done;
  std::vector<std::pair<ItemKey, double>> layer_chunk_gpu;
  std::vector<std::tuple<int, int, int>> held;
  std::vector<int> node_block;
  std::vector<WholeMatch> blocks;
  // Pre-reserved graph-build and group-partition scratch (zero per-lookup heap allocs).
  std::vector<int> layer_weight_slot;
  std::vector<int> last_slot_upload;
  std::vector<std::vector<int>> last_slot_releases;
  std::array<std::vector<int>, 3> last_expert_releases;
  std::vector<int> scratch_rels;
  std::vector<std::pair<size_t, size_t>> groups;
  // Persistent O(n_layers) cross-pass state for exact streaming scheduling.
  std::vector<double> item_min_start;
  std::vector<double> prev_pass_kv_end;
  std::vector<double> upload_stage_end;
  size_t upload_stage_stride = 0;
  // Pre-reserved affine-segment buffers for exact O(log M) multi-pass collapse.
  std::vector<StageSeg> affine_a;
  std::vector<StageSeg> affine_mid;
  std::vector<StageSeg> affine_b;
  std::vector<double> probe_kv_end;
  std::vector<double> probe_slot_free;
  std::vector<double> saved_slot_free;
  std::vector<RamInterval> probe_ram_used;
  std::vector<RamInterval> block_ram_used;
  std::vector<double> block_kv_end;
  std::vector<double> block_slot_free;
  // Pre-reserved joint-measured RAM & block-override buffers (zero lookup allocs).
  std::vector<double> joint_nom_dur;
  std::vector<double> joint_nom_bytes;
  std::vector<double> joint_rem_work;
  std::vector<double> joint_solo_rate;
  std::vector<int> joint_rem_indeg;
  std::array<std::vector<int>, 6> joint_ready_q;  std::vector<int> block_covered_stages;
  std::vector<int> block_nodes_scratch;
  // POD run-telemetry populated by streaming_schedule_* and price_chunks (zero allocs).
  size_t last_max_ram_intervals = 0;
  size_t last_max_ram_stages_per_pass = 0;
  size_t last_one_time_upload_ram_stages = 0;
  bool last_watermark_breached = false;
  bool last_has_unpinned_ram_root = false;
  bool last_ram_shared = true;

  void reserve(size_t max_items, size_t max_edges, size_t max_slots, size_t min_ram_intervals = 0) {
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
    slot_uploaded.reserve(max_slots);
    ram_used.reserve(std::max(max_items * 2, min_ram_intervals));
    starts.reserve(max_items);
    ends.reserve(max_items);
    crit_pred.reserve(max_items);
    done.reserve(max_items);
    layer_chunk_gpu.reserve(max_items);
    held.reserve(max_items);
    node_block.reserve(max_items);
    layer_weight_slot.reserve(max_items);
    last_slot_upload.reserve(max_slots);
    if (last_slot_releases.size() < max_slots) last_slot_releases.resize(max_slots);
    for (auto& v : last_slot_releases) v.reserve(4);
    for (auto& v : last_expert_releases) v.reserve(4);
    scratch_rels.reserve(8);
    groups.reserve(8);
    item_min_start.reserve(max_items);
    prev_pass_kv_end.reserve(max_items);
    upload_stage_end.reserve(max_items);
    affine_a.reserve(max_items);
    affine_mid.reserve(max_items);
    affine_b.reserve(max_items);
    probe_kv_end.reserve(max_items);
    probe_slot_free.reserve(max_slots);
    saved_slot_free.reserve(max_slots);
    probe_ram_used.reserve(std::max(max_items * 2, min_ram_intervals));
    block_ram_used.reserve(std::max(max_items * 2, min_ram_intervals));
    block_kv_end.reserve(max_items);
    block_slot_free.reserve(max_slots);
    joint_nom_dur.reserve(max_items);
    joint_nom_bytes.reserve(max_items);
    joint_rem_work.reserve(max_items);
    joint_solo_rate.reserve(max_items);
    joint_rem_indeg.reserve(max_items);
    for (auto& q : joint_ready_q) q.reserve(max_items);
    block_covered_stages.reserve(max_items);
    block_nodes_scratch.reserve(max_items);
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
    bytes += copy_slots.free_at.capacity() * sizeof(double);
    bytes += ram_used.capacity() * sizeof(RamInterval);
    bytes += ends.capacity() * sizeof(double);
    bytes += done.capacity() * sizeof(char);
    bytes += layer_chunk_gpu.capacity() * sizeof(std::pair<ItemKey, double>);
    bytes += held.capacity() * sizeof(std::tuple<int, int, int>);
    bytes += node_block.capacity() * sizeof(int);
    bytes += blocks.capacity() * sizeof(WholeMatch);
    for (const auto& b : blocks) bytes += b.nodes.capacity() * sizeof(int);
    bytes += item_min_start.capacity() * sizeof(double);
    bytes += prev_pass_kv_end.capacity() * sizeof(double);
    bytes += upload_stage_end.capacity() * sizeof(double);
    bytes += affine_a.capacity() * sizeof(StageSeg);
    bytes += affine_mid.capacity() * sizeof(StageSeg);
    bytes += affine_b.capacity() * sizeof(StageSeg);
    bytes += probe_kv_end.capacity() * sizeof(double);
    bytes += probe_slot_free.capacity() * sizeof(double);
    bytes += saved_slot_free.capacity() * sizeof(double);
    bytes += probe_ram_used.capacity() * sizeof(RamInterval);
    bytes += block_ram_used.capacity() * sizeof(RamInterval);
    bytes += block_kv_end.capacity() * sizeof(double);
    bytes += block_slot_free.capacity() * sizeof(double);
    bytes += joint_nom_dur.capacity() * sizeof(double);
    bytes += joint_nom_bytes.capacity() * sizeof(double);
    bytes += joint_rem_work.capacity() * sizeof(double);
    bytes += joint_solo_rate.capacity() * sizeof(double);
    bytes += joint_rem_indeg.capacity() * sizeof(int);
    for (const auto& q : joint_ready_q) bytes += q.capacity() * sizeof(int);
    bytes += block_covered_stages.capacity() * sizeof(int);
    bytes += block_nodes_scratch.capacity() * sizeof(int);
    return bytes;
  }
};

// Zero-alloc pass-layers callback for per-pass measured_block_ms coverage verification.
using PassLayersLoader = const std::vector<interfaces::LayerWork>* (*)(void* ctx, size_t pass_idx);

// Zero-alloc POD match descriptor returned by has_matching_measured_block.
struct MeasuredBlockMatch {
  const MeasuredStageSample* sample = nullptr;
  int layer_index = -1;  // >= 0 for whole-layer, -1 for whole-pass
};

// Returns true iff at least one entry in speed.measured_block_ms applies to
// this placement across the actual `passes` using the exact same formal scope
// and 1-to-1 stage-signature + multiplicity coverage rules as price_chunks
// (zero heap allocations). Sets *match_out (POD) when found.
bool has_matching_measured_block(const SpeedTable& speed, const OffloadPlan& placement,
                                 const std::string* precomputed_pkey, int n_layers, int cpu_threads,
                                 std::span<const PassShape> passes,
                                 PassLayersLoader pass_loader = nullptr, void* loader_ctx = nullptr,
                                 MeasuredBlockMatch* match_out = nullptr);

// Persistent cross-pass scheduler timeline for exact O(n_layers) streaming
// scheduling (identical makespan to full-DAG price_chunks for both pass_by_pass
// and layer_by_layer orders when no measured_block_ms entry matches).
struct StreamingSchedule {
  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  double makespan = 0;
  double noise_ms = 0;
  bool vertical = false;
  bool ram_shared = true;
  RamContentionMode ram_mode = RamContentionMode::conservative_serialized;
  double ram_bandwidth = 0;
  // Section 5e: refuse stepped passes with concurrent H2D+D2H demand when no
  // joint profile is measured (set by streaming_schedule_begin).
  bool require_joint_h2d_d2h = false;
  bool bidirectional_h2d_d2h = false;
  bool h2d_demand_seen = false;
  bool d2h_demand_seen = false;
  double copy_slot_wait_ms = 0.0;  // Section 3: stepped chunk uploads stalled on copy-ring slots
  int archived_slot_cursor = 0;
  int total_rows = 0;
  int phase_ctx = 0;
  int cpu_threads = 1;
  int n_layers = 0;
  uint8_t pass0_ram_dev_mask = 0;
  bool main_root_used_dev[6] = {false, false, false, false, false, false};
  bool forced_keep_dev[6] = {false, false, false, false, false, false};
  double forced_prefix_start[6] = {0, 0, 0, 0, 0, 0};
  double forced_prefix_need_bytes[6] = {0, 0, 0, 0, 0, 0};
  double forced_prefix_end[6] = {-1, -1, -1, -1, -1, -1};
  double pruned_gap_lo = 0.0;
  double pruned_gap_hi = 0.0;
  bool has_pruned_gap = false;
  bool watermark_breached = false;
  bool breached_dev[6] = {false, false, false, false, false, false};
  double breach_start[6] = {0, 0, 0, 0, 0, 0};
  double breach_bytes[6] = {0, 0, 0, 0, 0, 0};
  size_t max_ram_intervals = 0;
  bool has_estimates = false;
  bool all_proven = true;
  bool failed = false;
  std::string fail_reason;
  std::vector<StageTimeBound> stage_time_bounds;
};

void streaming_schedule_begin(StreamingSchedule& state, ScheduleScratch& scratch,
                              const OffloadPlan& placement, const std::optional<int>& buffer_count,
                              const SpeedTable& speed, int n_layers, int total_rows, int phase_ctx,
                              int cpu_threads, const bool* forced_keep_dev = nullptr,
                              const double* forced_prefix_start = nullptr,
                              const double* forced_prefix_need_bytes = nullptr,
                              bool require_joint_h2d_d2h = false);

bool streaming_schedule_step(StreamingSchedule& state, ScheduleScratch& scratch,
                             const ChunkView& chunk, bool is_first_chunk, bool is_last_chunk,
                             const OffloadPlan& placement, const std::optional<int>& buffer_count,
                             const SpeedTable& speed,
                             const std::vector<LogicalMeasurementSeries>& series_index,
                             const DiagnosticPeakRates* peaks, WorkPhase phase,
                             const std::string& candidate_id, const std::string& scope,
                             std::vector<MeasuredTimeDiff>* measured_time_diffs,
                             const TimeSource* time_source, bool collect_bounds,
                             const std::string* precomputed_pkey);

struct IsolatedPassProbe {
  bool ok = false;
  bool self_contained = false;
  bool has_estimates = false;
  bool all_proven = true;
  double ms = 0;
  double noise_ms = 0;
  uint64_t argmax_hash = 0;
  double end_cpu = -1e9, end_h2d = -1e9, end_d2h = -1e9, end_disk = -1e9, end_host = -1e9, end_ram = -1e9;
  std::string fail_reason;
};

// Probes a single pass in isolation (starting t_gpu = 0, all non-GPU clocks &
// prev_pass_kv_end = -1e9) without mutating `state` or `scratch.prev_pass_kv_end`.
// Used by PassPricer::passes_time to prove exact affine multi-pass collapse.
IsolatedPassProbe streaming_schedule_probe_isolated_pass(
    const StreamingSchedule& state, ScheduleScratch& scratch, const ChunkView& chunk, bool is_first_chunk,
    bool is_last_chunk, const OffloadPlan& placement, const std::optional<int>& buffer_count,
    const SpeedTable& speed, const std::vector<LogicalMeasurementSeries>& series_index, WorkPhase phase,
    const std::string& candidate_id, const std::string& scope, const TimeSource* time_source,
    const std::string* precomputed_pkey, std::vector<ScheduleScratch::StageSeg>* affine_out,
    bool append_affine = false);

// Advances `state` by an exact proven affine run of self-contained passes whose
// total makespan advance is `delta_ms`, total noise is `delta_noise_ms`, and
// whose final pass had isolated probe `last_probe` (with `scratch.probe_kv_end`).
void streaming_schedule_advance_affine_run(StreamingSchedule& state, ScheduleScratch& scratch, double delta_ms,
                                           double delta_noise_ms, const IsolatedPassProbe& last_probe);

// Exact single-pass probe returning the augmented fixed DAG, tight-edge mask,
// critical-path witness, per-event affine segment bounds, and two-way join
// branch times for PlanPrices::build affine certification (Section 5 R5).
struct PassAffineProbe {
  bool ok = false;
  bool self_contained = false;
  bool affine_eligible = false;
  bool has_estimates = false;
  bool all_proven = true;
  double ms = 0.0;
  double noise_ms = 0.0;
  std::string fail_reason;

  struct EventInfo {
    int layer = -1;
    int stage_idx = -1;
    int device = 0;
    int slot = -1;
    double work = 0.0;
    double dur = 0.0;
    double start = 0.0;
    double end = 0.0;
    double seg_w_lo = 0.0;
    double seg_w_hi = 0.0;
    int seg_tag = 0;
    bool is_transfer = false;
    bool is_exposed_transfer = false;
    uint64_t scope_hash = 0;
  };
  struct JoinBranchSample {
    int layer = -1;
    int stage_idx = -1;
    int dev_x = 0;
    int dev_y = 0;
    double x_ms = 0.0;
    double y_ms = 0.0;
  };

  std::vector<EventInfo> events;
  std::vector<std::pair<int, int>> edges;
  std::vector<uint8_t> node_tight;
  std::vector<uint8_t> node_is_crit_source;
  std::vector<uint8_t> node_is_crit_sink;
  std::vector<uint8_t> edge_tight;
  std::vector<int> witness_nodes;
  std::vector<JoinBranchSample> joins;
};

PassAffineProbe schedule_probe_single_pass_affine(
    const ChunkView& chunk, const OffloadPlan& placement, const std::optional<int>& buffer_count,
    const SpeedTable& speed, const std::vector<LogicalMeasurementSeries>& series_index, WorkPhase phase,
    int cpu_threads, const TimeSource* time_source, ScheduleScratch& scratch,
    const std::string* precomputed_pkey = nullptr);

PhasePrice streaming_schedule_finish(StreamingSchedule& state);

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
                        const std::string* precomputed_pkey = nullptr,
                        bool collect_trace = false,
                        // Section 5e: refuse passes with concurrent H2D+D2H
                        // demand when no joint profile is measured (instead of
                        // silently pricing free bidirectional overlap).
                        bool require_joint_h2d_d2h = false);

}  // namespace flyx::plan
