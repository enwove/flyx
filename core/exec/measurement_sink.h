// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Fill-as-run MeasurementSink seam (2D offload Step 4, Section 13):
//   - MeasurementSink plain-data interface + LiveMeasurementSink implementation
//   - LiveSampleQueue + record_live_sample (lock-bounded, non-blocking hot path)
//   - EventTimingRing + DecodeCadenceController (pre-allocated async event
//     ring, zero extra host sync, CUDA Graph capture safe, derived decode
//     cadence keeping overhead strictly <= 1%)
//   - router_row_counts feeding ExpertTouchSource (tightening physical bound
//     only, never loosening)
//   - QsaMissTracker feeding physical upper bound misses <= selected_groups
//   - (round_width, accepted_tokens) distribution for Section 9 load residency
//   - Strict BatchKind::single vs BatchKind::fused_decode isolation
//   - Session::relayout state_bytes_per_ms / relayout_ms conversion into L1 series
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "core/exec/startup_measurement.h"
#include "core/interfaces/layer_work.h"
#include "core/plan/expert_touch.h"
#include "core/plan/refine_fetch.h"
#include "core/plan/speed_table.h"
#include "core/plan/work_key.h"

namespace flyx::exec {

// Device-side router hit accumulation read back on existing round completion
// (zero extra host sync), feeding ExpertTouchSource.
struct RouterRowCounts {
  int layer = -1;
  int resident_experts = 0;
  int n_experts = 0;
  int top_k = 0;
  int rows = 0;
  int distinct_non_resident_experts = 0;
  double non_resident_rows = 0.0;
  bool operator==(const RouterRowCounts&) const = default;
};

// QSA miss counter observation feeding physical upper bound (misses <= selected_groups).
struct QsaMissCounts {
  int layer = -1;
  int rows = 0;
  int selected_groups = 0;
  int misses = 0;
  bool operator==(const QsaMissCounts&) const = default;
};

// Plain-data live sample pushed from the hot execution path into LiveSampleQueue.
struct LiveSample {
  enum class Kind {
    kernel_stage = 0,
    pass_timing = 1,
    transfer = 2,
    residency_change = 3,
    router_counts = 4,
    qsa_misses = 5,
    round_distribution = 6,
    relayout = 7,
    refine_fetch = 8,  // Scenario B backend refine_fetches counter sample
  };

  Kind kind = Kind::kernel_stage;
  plan::BatchKind batch = plan::BatchKind::single;  // strictly separates single vs fused_decode
  plan::WorkPhase phase = plan::WorkPhase::decode;

  // For kernel_stage:
  plan::KernelScope kernel_scope;
  plan::MeasurementSeries::Varies varies = plan::MeasurementSeries::Varies::rows;
  int rows = 0;
  int context_pos = 0;
  int context_length = 0;
  double work = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  int sample_count = 1;

  // For pass_timing (whole-pass wall observation):
  int context_end = 0;
  std::string placement_id;
  std::vector<std::string> covered_stages;
  std::vector<interfaces::WorkStage::Device> covered_devices;
  std::vector<std::string> covered_kernels;

  // For transfer / residency_change:
  interfaces::WorkStage::Device transfer_device = interfaces::WorkStage::Device::pcie_h2d;
  plan::HostMemoryClass host_memory_class = plan::HostMemoryClass::pinned;
  plan::ResidencySeries::Direction residency_direction = plan::ResidencySeries::Direction::shrink;
  double bytes = 0.0;

  // For router_counts (Section 6):
  RouterRowCounts router_row_counts;

  // For qsa_misses:
  QsaMissCounts qsa_miss_counts;

  // For round_distribution (Section 9):
  int round_width = 1;
  int accepted_tokens = 1;

  // For relayout (Session::relayout):
  uint64_t state_bytes = 0;
  double state_transfer_ms = 0.0;
  double relayout_ms = 0.0;

  // For refine_fetch (Section 3, backend refine_fetches counter): per-layer
  // round sample of exact pairs fetched from host, their bytes, and the H2D
  // transfers they crossed in.
  int refine_layer = -1;
  uint64_t refine_pairs = 0;
  uint64_t refine_bytes = 0;
  uint64_t refine_transfers = 0;
};

// Thread-safe bounded sample queue connecting the GPU execution thread to
// MeasurementSink ingestion / background SpeedTable updates.
class LiveSampleQueue {
 public:
  explicit LiveSampleQueue(size_t capacity = 4096) : capacity_(capacity > 0 ? capacity : 1) {}

  bool push(LiveSample sample);
  std::vector<LiveSample> drain();
  size_t size() const;
  uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::deque<LiveSample> queue_;
  std::atomic<uint64_t> dropped_{0};
};

// Derived decode sampling cadence controller: guarantees event timing overhead
// stays strictly <= max_overhead_fraction (default 1%) on RTX 5070 Ti and all GPUs.
class DecodeCadenceController {
 public:
  static constexpr double kDefaultMaxOverheadFraction = 0.01;  // 1% ceiling
  static constexpr double kTargetOverheadFraction = 0.005;     // 0.5% target (< 1%)

  // Computes sampling stride >= 1 such that event_overhead_ms / (stride * round_ms) <= 1%.
  static int derive_cadence(double measured_event_overhead_ms, double round_ms,
                            double max_overhead_fraction = kDefaultMaxOverheadFraction);

  void configure(double measured_event_overhead_ms, double initial_round_ms = 0.0);
  void observe_round_ms(double round_ms);
  bool should_sample(uint64_t round_index) const;
  int current_stride() const { return stride_.load(std::memory_order_relaxed); }
  double estimated_overhead_fraction() const;

 private:
  double event_overhead_ms_ = 0.0;
  double ewma_round_ms_ = 0.0;
  std::atomic<int> stride_{16};
};

// Pre-allocated async CUDA event ring abstraction in core/exec (zero CUDA
// headers; backend-supplied EventOps drive actual stream events). Never issues
// an extra host sync; retires completed slots only on existing round completion.
class EventTimingRing {
 public:
  static constexpr int kDefaultCapacity = 64;

  struct EventOps {
    std::function<bool(int slot)> record_begin;
    std::function<bool(int slot)> record_end;
    // Non-blocking readback after existing round completion: returns true with
    // elapsed ms if ready, false otherwise (never calls cudaEventSynchronize).
    std::function<bool(int slot, double* out_ms)> query_elapsed_ms;
  };

  struct SlotMeta {
    bool armed = false;
    bool ended = false;
    plan::BatchKind batch = plan::BatchKind::single;
    plan::WorkPhase phase = plan::WorkPhase::decode;
    int rows = 0;
    int context_pos = 0;
    uint64_t seq_no = 0;
  };

  explicit EventTimingRing(int capacity = kDefaultCapacity, EventOps ops = {});

  // Arms a timing slot for a unit unless in CUDA Graph capture mode or ring full.
  // Returns slot index >= 0 if armed, -1 if skipped.
  int arm(plan::BatchKind batch, plan::WorkPhase phase, int rows, int context_pos, uint64_t seq_no,
          bool in_graph_capture);

  // Records the end event on the stream right after unit launch (no host sync).
  bool finish_launch(int slot);

  // Retires slot on existing round completion (zero extra sync) and pushes a
  // pass_timing sample into `queue` if non-null and elapsed > 0.
  bool retire_on_completion(int slot, LiveSampleQueue* queue, const std::string& placement_id = "");

  int capacity() const { return static_cast<int>(slots_.size()); }
  int active_count() const;

 private:
  std::vector<SlotMeta> slots_;
  EventOps ops_;
  int head_ = 0;
};

// Physical upper bound tracker for QSA misses: misses <= selected_groups,
// tightened only by measured counters (never loosened).
class QsaMissTracker {
 public:
  void record(const QsaMissCounts& obs);
  // Returns conservative upper bound on misses for (layer, selected_groups):
  // min(selected_groups, observed tightened upper bound).
  int upper_bound(int layer, int selected_groups) const;

 private:
  struct Series {
    int layer = -1;
    std::vector<QsaMissCounts> points;
  };
  std::vector<Series> series_;
};

// Accumulates per-unit router samples (layer, resident_experts, rows, D, T) so L1
// tracks mean E[D] and E[T] per (layer, resident_experts, r) and activates a
// measured pricing point once >= 2 units have contributed (clipped by physical bounds
// min(n_non_resident, r * top_k) and r * top_k).
class RouterTouchAccumulator {
 public:
  struct Bucket {
    int layer = -1;
    int resident_experts = 0;
    int rows = 0;
    int n_experts = 0;
    int top_k = 0;
    uint64_t unit_count = 0;
    double sum_distinct = 0.0;
    double sum_touched = 0.0;
    bool pushed_to_source = false;

    bool active() const { return unit_count >= 2; }
    double mean_distinct() const;
    double mean_touched() const;
  };

  // Records one unit sample; returns true iff the bucket is active (>= 2 units).
  bool record(const RouterRowCounts& rc, double* active_distinct = nullptr, double* active_touched = nullptr);

  // Writes every active (>= 2 units) mean point into `out` (clean for PlanTable rebuild).
  size_t populate_expert_touch(plan::ExpertTouchSource& out) const;

  const std::vector<Bucket>& buckets() const { return buckets_; }

 private:
  std::vector<Bucket> buckets_;
};

// Snapshot of L1 state maintained by MeasurementSink.
struct MeasurementSinkStats {
  uint64_t samples_ingested = 0;
  uint64_t single_samples = 0;
  uint64_t fused_samples = 0;
  uint64_t router_samples = 0;
  uint64_t qsa_samples = 0;
  uint64_t relayout_samples = 0;
  uint64_t refine_samples = 0;
  uint64_t rejected_samples = 0;
};

// Section 13 seam: MeasurementSink (core/exec).
// Plain-data interface with one implementation today (LiveMeasurementSink).
class MeasurementSink {
 public:
  virtual ~MeasurementSink() = default;
  virtual const char* implementation_name() const = 0;
  virtual void record_live_sample(LiveSample sample) = 0;
  virtual size_t flush_into(plan::SpeedTable& speed, plan::ExpertTouchSource* expert_touch,
                            QsaMissTracker* qsa_misses, RoundDistribution* round_dist,
                            std::vector<std::string>* diagnostics = nullptr,
                            plan::RefineFetchSource* refine_fetch = nullptr) = 0;
  virtual MeasurementSinkStats stats() const = 0;
};

class LiveMeasurementSink final : public MeasurementSink {
 public:
  static const char* static_implementation_name() { return "live_sample_queue_l1_sink"; }
  explicit LiveMeasurementSink(size_t queue_capacity = 4096) : queue_(queue_capacity) {}

  const char* implementation_name() const override { return static_implementation_name(); }
  void record_live_sample(LiveSample sample) override;
  size_t flush_into(plan::SpeedTable& speed, plan::ExpertTouchSource* expert_touch, QsaMissTracker* qsa_misses,
                    RoundDistribution* round_dist, std::vector<std::string>* diagnostics = nullptr,
                    plan::RefineFetchSource* refine_fetch = nullptr) override;
  MeasurementSinkStats stats() const override;

  LiveSampleQueue& queue() { return queue_; }
  const LiveSampleQueue& queue() const { return queue_; }
  const RouterTouchAccumulator& router_accumulator() const { return router_acc_; }

 private:
  LiveSampleQueue queue_;
  mutable std::mutex stats_mu_;
  MeasurementSinkStats stats_;
  RouterTouchAccumulator router_acc_;
};

// Convenience entry point matching finalized Step 4 name.
inline void record_live_sample(MeasurementSink& sink, LiveSample sample) {
  sink.record_live_sample(std::move(sample));
}

inline bool record_live_sample(LiveSampleQueue& queue, LiveSample sample) {
  return queue.push(std::move(sample));
}

// Converts Session::relayout observations (state_bytes_per_ms and relayout_ms)
// into L1 MeasurementSeries-carrying LiveSamples so Session::relayout feeds
// SpeedTable cleanly.
std::vector<LiveSample> make_relayout_live_samples(uint64_t state_bytes, double state_transfer_ms,
                                                   double relayout_ms);

}  // namespace flyx::exec
