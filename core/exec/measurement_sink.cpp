// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/measurement_sink.h"

#include <algorithm>
#include <cmath>

namespace flyx::exec {

bool LiveSampleQueue::push(LiveSample sample) {
  std::lock_guard<std::mutex> lock(mu_);
  if (queue_.size() >= capacity_) {
    queue_.pop_front();
    dropped_.fetch_add(1, std::memory_order_relaxed);
  }
  queue_.push_back(std::move(sample));
  return true;
}

std::vector<LiveSample> LiveSampleQueue::drain() {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<LiveSample> out;
  out.reserve(queue_.size());
  while (!queue_.empty()) {
    out.push_back(std::move(queue_.front()));
    queue_.pop_front();
  }
  return out;
}

size_t LiveSampleQueue::size() const {
  std::lock_guard<std::mutex> lock(mu_);
  return queue_.size();
}

int DecodeCadenceController::derive_cadence(double measured_event_overhead_ms, double round_ms,
                                            double max_overhead_fraction) {
  if (!(measured_event_overhead_ms > 0.0) || !std::isfinite(measured_event_overhead_ms)) return 16;
  if (!(round_ms > 0.0) || !std::isfinite(round_ms)) return 16;
  const double target = std::clamp(std::min(kTargetOverheadFraction, max_overhead_fraction), 1e-4, 1.0);
  const double raw = std::ceil(measured_event_overhead_ms / (target * round_ms));
  if (!std::isfinite(raw) || raw < 1.0) return 1;
  return static_cast<int>(std::min<double>(raw, 10000.0));
}

void DecodeCadenceController::configure(double measured_event_overhead_ms, double initial_round_ms) {
  event_overhead_ms_ = measured_event_overhead_ms > 0.0 ? measured_event_overhead_ms : 0.0;
  if (initial_round_ms > 0.0) ewma_round_ms_ = initial_round_ms;
  stride_.store(derive_cadence(event_overhead_ms_, ewma_round_ms_), std::memory_order_relaxed);
}

void DecodeCadenceController::observe_round_ms(double round_ms) {
  if (!(round_ms > 0.0) || !std::isfinite(round_ms)) return;
  ewma_round_ms_ = (ewma_round_ms_ > 0.0) ? (0.8 * ewma_round_ms_ + 0.2 * round_ms) : round_ms;
  if (event_overhead_ms_ > 0.0) {
    stride_.store(derive_cadence(event_overhead_ms_, ewma_round_ms_), std::memory_order_relaxed);
  }
}

bool DecodeCadenceController::should_sample(uint64_t round_index) const {
  const int s = stride_.load(std::memory_order_relaxed);
  if (s <= 1) return true;
  return (round_index % static_cast<uint64_t>(s)) == 0;
}

double DecodeCadenceController::estimated_overhead_fraction() const {
  if (!(event_overhead_ms_ > 0.0) || !(ewma_round_ms_ > 0.0)) return 0.0;
  const int s = std::max(1, stride_.load(std::memory_order_relaxed));
  return event_overhead_ms_ / (static_cast<double>(s) * ewma_round_ms_);
}

EventTimingRing::EventTimingRing(int capacity, EventOps ops)
    : slots_(size_t(std::max(1, capacity))), ops_(std::move(ops)) {}

int EventTimingRing::arm(plan::BatchKind batch, plan::WorkPhase phase, int rows, int context_pos, uint64_t seq_no,
                         bool in_graph_capture) {
  // Never arm inside CUDA Graph capture so capture remains 100% safe.
  if (in_graph_capture || rows <= 0) return -1;
  const int cap = static_cast<int>(slots_.size());
  for (int i = 0; i < cap; ++i) {
    const int idx = (head_ + i) % cap;
    if (!slots_[size_t(idx)].armed) {
      if (ops_.record_begin && !ops_.record_begin(idx)) return -1;
      slots_[size_t(idx)] = SlotMeta{true, false, batch, phase, rows, context_pos, seq_no};
      head_ = (idx + 1) % cap;
      return idx;
    }
  }
  return -1;  // ring full: drop measurement cleanly without blocking or allocating
}

bool EventTimingRing::finish_launch(int slot) {
  if (slot < 0 || size_t(slot) >= slots_.size()) return false;
  auto& meta = slots_[size_t(slot)];
  if (!meta.armed || meta.ended) return false;
  if (ops_.record_end && !ops_.record_end(slot)) {
    meta = SlotMeta{};
    return false;
  }
  meta.ended = true;
  return true;
}

bool EventTimingRing::retire_on_completion(int slot, LiveSampleQueue* queue, const std::string& placement_id) {
  if (slot < 0 || size_t(slot) >= slots_.size()) return false;
  auto meta = slots_[size_t(slot)];
  slots_[size_t(slot)] = SlotMeta{};  // always release slot
  if (!meta.armed || !meta.ended) return false;
  double elapsed_ms = 0.0;
  if (!ops_.query_elapsed_ms || !ops_.query_elapsed_ms(slot, &elapsed_ms)) return false;
  if (!(elapsed_ms > 0.0) || !std::isfinite(elapsed_ms)) return false;
  if (queue) {
    LiveSample s;
    s.kind = LiveSample::Kind::pass_timing;
    s.batch = meta.batch;
    s.phase = meta.phase;
    s.rows = meta.rows;
    s.context_pos = meta.context_pos;
    s.context_end = meta.context_pos + meta.rows;
    s.min_ms = elapsed_ms;
    s.max_ms = elapsed_ms;
    s.sample_count = 1;
    s.placement_id = placement_id;
    queue->push(std::move(s));
  }
  return true;
}

int EventTimingRing::active_count() const {
  int c = 0;
  for (const auto& s : slots_) {
    if (s.armed) ++c;
  }
  return c;
}

void QsaMissTracker::record(const QsaMissCounts& obs) {
  if (obs.layer < 0 || obs.rows <= 0 || obs.selected_groups < 0 || obs.misses < 0) return;
  QsaMissCounts clamped = obs;
  // Physical upper bound invariant: misses <= selected_groups (never loosen).
  clamped.misses = std::min(clamped.misses, clamped.selected_groups);
  for (auto& s : series_) {
    if (s.layer == clamped.layer) {
      s.points.push_back(clamped);
      return;
    }
  }
  series_.push_back(Series{clamped.layer, {clamped}});
}

int QsaMissTracker::upper_bound(int layer, int selected_groups) const {
  const int physical_cap = std::max(0, selected_groups);
  if (physical_cap == 0) return 0;
  for (const auto& s : series_) {
    if (s.layer != layer || s.points.empty()) continue;
    int tightened = physical_cap;
    for (const auto& p : s.points) {
      if (p.selected_groups <= physical_cap) {
        // Two-rule conservative bound: if selected_groups >= observed, rule (b)
        // scales misses linearly; never exceed physical_cap.
        const int scaled = p.selected_groups > 0
                               ? static_cast<int>(std::ceil(double(p.misses) * double(physical_cap) /
                                                            double(p.selected_groups)))
                               : 0;
        tightened = std::min(tightened, scaled);
      } else {
        // Rule (a): fewer selected groups cannot miss more than a larger query.
        tightened = std::min(tightened, p.misses);
      }
    }
    return std::clamp(tightened, 0, physical_cap);
  }
  return physical_cap;
}

double RouterTouchAccumulator::Bucket::mean_distinct() const {
  if (unit_count == 0) return 0.0;
  double d = sum_distinct / double(unit_count);
  if (n_experts > 0 && top_k > 0) {
    const int n_cold = std::max(0, n_experts - std::max(0, resident_experts));
    const double cap_d = double(std::min(n_cold, rows * top_k));
    d = std::min(d, cap_d);
  }
  return std::max(0.0, d);
}

double RouterTouchAccumulator::Bucket::mean_touched() const {
  if (unit_count == 0) return 0.0;
  double t = sum_touched / double(unit_count);
  if (n_experts > 0 && top_k > 0) {
    const double cap_t = double(rows) * double(top_k);
    t = std::min(t, cap_t);
  }
  return std::max(0.0, t);
}

bool RouterTouchAccumulator::record(const RouterRowCounts& rc, double* active_distinct, double* active_touched) {
  if (rc.layer < 0 || rc.rows <= 0 || rc.distinct_non_resident_experts < 0 || rc.non_resident_rows < 0.0) {
    return false;
  }
  double sample_d = double(rc.distinct_non_resident_experts);
  double sample_t = rc.non_resident_rows;
  if (rc.n_experts > 0 && rc.top_k > 0) {
    const int n_cold = std::max(0, rc.n_experts - std::max(0, rc.resident_experts));
    const int cap_d = std::min(n_cold, rc.rows * rc.top_k);
    const double cap_t = double(rc.rows) * double(rc.top_k);
    sample_d = std::min(sample_d, double(cap_d));
    sample_t = std::min(sample_t, cap_t);
  }

  Bucket* target = nullptr;
  for (auto& b : buckets_) {
    if (b.layer == rc.layer && b.resident_experts == rc.resident_experts && b.rows == rc.rows) {
      target = &b;
      break;
    }
  }
  if (!target) {
    buckets_.push_back(Bucket{rc.layer, rc.resident_experts, rc.rows, rc.n_experts, rc.top_k});
    target = &buckets_.back();
  } else {
    if (target->n_experts <= 0 && rc.n_experts > 0) target->n_experts = rc.n_experts;
    if (target->top_k <= 0 && rc.top_k > 0) target->top_k = rc.top_k;
  }
  ++target->unit_count;
  target->sum_distinct += sample_d;
  target->sum_touched += sample_t;
  if (!target->active()) return false;
  if (active_distinct) *active_distinct = target->mean_distinct();
  if (active_touched) *active_touched = target->mean_touched();
  return true;
}

size_t RouterTouchAccumulator::populate_expert_touch(plan::ExpertTouchSource& out) const {
  size_t count = 0;
  for (const auto& b : buckets_) {
    if (!b.active()) continue;
    if (b.n_experts > 0 && b.top_k > 0) out.set_layer(b.layer, b.n_experts, b.top_k);
    out.record(b.layer, b.resident_experts,
               plan::ExpertTouchPoint{b.rows, b.mean_distinct(), b.mean_touched(),
                                      static_cast<int>(b.unit_count)});
    ++count;
  }
  return count;
}

void LiveMeasurementSink::record_live_sample(LiveSample sample) { queue_.push(std::move(sample)); }

size_t LiveMeasurementSink::flush_into(plan::SpeedTable& speed, plan::ExpertTouchSource* expert_touch,
                                       QsaMissTracker* qsa_misses, RoundDistribution* round_dist,
                                       std::vector<std::string>* diagnostics,
                                       plan::RefineFetchSource* refine_fetch) {
  std::vector<LiveSample> batch = queue_.drain();
  if (batch.empty()) return 0;

  size_t ingested = 0;
  size_t single_cnt = 0;
  size_t fused_cnt = 0;
  size_t router_cnt = 0;
  size_t qsa_cnt = 0;
  size_t relayout_cnt = 0;
  size_t refine_cnt = 0;
  size_t rejected_cnt = 0;
  bool speed_modified = false;

  for (const auto& s : batch) {
    switch (s.kind) {
      case LiveSample::Kind::kernel_stage: {
        plan::MeasurementSeries ms;
        ms.varies = s.varies;
        ms.batch = s.batch;  // strictly preserve BatchKind isolation
        ms.phase = s.phase;
        ms.precision = s.kernel_scope.precision;
        ms.device = s.kernel_scope.device;
        ms.kernel = s.kernel_scope.kernel;
        ms.cpu_threads = s.kernel_scope.cpu_threads;
        ms.dims = s.kernel_scope.dims;
        ms.fixed_rows = (s.varies == plan::MeasurementSeries::Varies::context_length) ? s.rows : 0;
        ms.fixed_context_pos = (s.varies == plan::MeasurementSeries::Varies::rows) ? s.context_pos : 0;
        plan::MeasurementSeries::Point pt;
        pt.rows = s.rows;
        pt.context_pos = s.context_pos;
        pt.context_length = s.context_length;
        pt.work = s.work;
        pt.min_ms = s.min_ms;
        pt.max_ms = s.max_ms;
        pt.sample_count = std::max(1, s.sample_count);
        ms.points.push_back(pt);
        std::string diag;
        if (plan::insert_measurement_series(speed, ms, &diag)) {
          speed_modified = true;
          ++ingested;
          if (s.batch == plan::BatchKind::single) ++single_cnt;
          else ++fused_cnt;
        } else {
          ++rejected_cnt;
          if (diagnostics && !diag.empty()) diagnostics->push_back(diag);
        }
        break;
      }
      case LiveSample::Kind::pass_timing: {
        if (s.rows <= 0 || !(s.max_ms > 0.0) || s.min_ms < 0.0 || s.max_ms < s.min_ms) {
          ++rejected_cnt;
          break;
        }
        // Only insert into measured_block_ms when complete stage signature is present;
        // otherwise record as a pass-level summary series or count safely.
        if (!s.covered_stages.empty() && s.covered_stages.size() == s.covered_devices.size() &&
            s.covered_stages.size() == s.covered_kernels.size()) {
          plan::MeasuredStageSample m;
          m.batch = s.batch;  // strictly preserve BatchKind isolation
          m.phase = s.phase;
          m.precision = s.kernel_scope.precision;
          m.placement_id = s.placement_id;
          m.device = s.kernel_scope.device;
          m.kernel = s.kernel_scope.kernel.empty() ? "whole_pass" : s.kernel_scope.kernel;
          m.min_context_pos = s.context_pos;
          m.max_context_pos = s.context_end > s.context_pos ? s.context_end : s.context_pos + s.rows;
          m.min_rows = s.rows;
          m.max_rows = s.rows;
          m.observed_rows = s.rows;
          m.observed_context_pos = s.context_pos;
          m.observed_context_end = m.max_context_pos;
          m.covered_stages = s.covered_stages;
          m.covered_devices = s.covered_devices;
          m.covered_kernels = s.covered_kernels;
          m.cpu_threads = std::max(1, s.kernel_scope.cpu_threads);
          m.min_ms = s.min_ms;
          m.max_ms = s.max_ms;
          m.sample_count = std::max(1, s.sample_count);
          m.scope = s.batch == plan::BatchKind::single ? "single" : "fused_decode";
          speed.measured_block_ms.push_back(std::move(m));
          speed_modified = true;
        }
        ++ingested;
        if (s.batch == plan::BatchKind::single) ++single_cnt;
        else ++fused_cnt;
        break;
      }
      case LiveSample::Kind::transfer: {
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::bytes;
        ms.batch = s.batch;  // strictly preserve BatchKind isolation
        ms.device = s.transfer_device;
        ms.host_memory_class = s.host_memory_class;
        plan::MeasurementSeries::Point pt;
        pt.bytes = s.bytes;
        pt.work = s.bytes;
        pt.min_ms = s.min_ms;
        pt.max_ms = s.max_ms;
        pt.sample_count = std::max(1, s.sample_count);
        ms.points.push_back(pt);
        std::string diag;
        if (plan::insert_measurement_series(speed, ms, &diag)) {
          speed_modified = true;
          ++ingested;
          if (s.batch == plan::BatchKind::single) ++single_cnt;
          else ++fused_cnt;
        } else {
          ++rejected_cnt;
          if (diagnostics && !diag.empty()) diagnostics->push_back(diag);
        }
        break;
      }
      case LiveSample::Kind::residency_change: {
        std::string diag;
        if (plan::record_residency_point(speed, s.residency_direction, s.bytes, s.min_ms, s.max_ms,
                                         std::max(1, s.sample_count), &diag)) {
          speed_modified = true;
          ++ingested;
        } else {
          ++rejected_cnt;
          if (diagnostics && !diag.empty()) diagnostics->push_back(diag);
        }
        break;
      }
      case LiveSample::Kind::router_counts: {
        const auto& rc = s.router_row_counts;
        if (rc.layer >= 0 && rc.rows > 0 && rc.distinct_non_resident_experts >= 0 && rc.non_resident_rows >= 0.0) {
          router_acc_.record(rc);
          if (expert_touch) {
            double distinct = double(rc.distinct_non_resident_experts);
            double touched = rc.non_resident_rows;
            if (rc.n_experts > 0 && rc.top_k > 0) {
              const int n_cold = std::max(0, rc.n_experts - std::max(0, rc.resident_experts));
              distinct = std::min(distinct, double(std::min(n_cold, rc.rows * rc.top_k)));
              touched = std::min(touched, double(rc.rows) * double(rc.top_k));
            }
            expert_touch->record(rc.layer, rc.resident_experts,
                                 plan::ExpertTouchPoint{rc.rows, distinct, touched, 1});
          }
          ++ingested;
          ++router_cnt;
        } else {
          ++rejected_cnt;
        }
        break;
      }
      case LiveSample::Kind::qsa_misses: {
        if (s.qsa_miss_counts.layer >= 0 && s.qsa_miss_counts.rows > 0 && s.qsa_miss_counts.selected_groups >= 0 &&
            s.qsa_miss_counts.misses >= 0) {
          if (qsa_misses) qsa_misses->record(s.qsa_miss_counts);
          ++ingested;
          ++qsa_cnt;
        } else {
          ++rejected_cnt;
        }
        break;
      }
      case LiveSample::Kind::round_distribution: {
        if (s.round_width > 0 && s.accepted_tokens >= 0) {
          if (round_dist) round_dist->record(s.round_width, s.accepted_tokens);
          ++ingested;
        } else {
          ++rejected_cnt;
        }
        break;
      }
      case LiveSample::Kind::relayout: {
        bool ok_any = false;
        if (s.state_bytes > 0 && s.state_transfer_ms > 0.0 && std::isfinite(s.state_transfer_ms)) {
          // Record state snapshot round-trip transfer bytes into L1 host_ram_stage series.
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::bytes;
          ms.batch = plan::BatchKind::single;
          ms.device = interfaces::WorkStage::Device::host_ram_stage;
          ms.host_memory_class = plan::HostMemoryClass::pinned;
          plan::MeasurementSeries::Point pt;
          pt.bytes = 2.0 * double(s.state_bytes);
          pt.work = pt.bytes;
          pt.min_ms = s.state_transfer_ms;
          pt.max_ms = s.state_transfer_ms;
          pt.sample_count = std::max(1, s.sample_count);
          ms.points.push_back(pt);
          std::string diag;
          if (plan::insert_measurement_series(speed, ms, &diag)) {
            speed_modified = true;
            ok_any = true;
          } else if (diagnostics && !diag.empty()) {
            diagnostics->push_back(diag);
          }
        }
        if (s.relayout_ms > 0.0 && std::isfinite(s.relayout_ms)) {
          // Record sequence remake + graph capture fixed relayout cost as a KernelScope series.
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::rows;
          ms.batch = plan::BatchKind::single;
          ms.phase = plan::WorkPhase::decode;
          ms.device = interfaces::WorkStage::Device::host_ram_stage;
          ms.kernel = "session_relayout";
          ms.precision = FLYX_DT_BF16;
          ms.cpu_threads = 1;
          ms.fixed_context_pos = 0;
          plan::MeasurementSeries::Point pt;
          pt.rows = 1;
          pt.context_pos = 0;
          pt.work = 1.0;
          pt.min_ms = s.relayout_ms;
          pt.max_ms = s.relayout_ms;
          pt.sample_count = std::max(1, s.sample_count);
          ms.points.push_back(pt);
          std::string diag;
          if (plan::insert_measurement_series(speed, ms, &diag)) {
            speed_modified = true;
            ok_any = true;
          } else if (diagnostics && !diag.empty()) {
            diagnostics->push_back(diag);
          }
        }
        if (ok_any) {
          ++ingested;
          ++relayout_cnt;
        } else {
          ++rejected_cnt;
        }
        break;
      }
      case LiveSample::Kind::refine_fetch: {
        // Backend refine_fetches counter sample: mean fetched pairs/row and
        // transfers/round at `rows` for one unit (sample_count = 1 each).
        if (s.refine_layer >= 0 && s.rows > 0 && s.refine_pairs > 0) {
          if (refine_fetch) {
            const double per_row = double(s.refine_pairs) / double(s.rows);
            refine_fetch->record(s.refine_layer, plan::RefineFetchPoint{
                                                    s.rows, per_row, double(s.refine_transfers), 1});
          }
          ++ingested;
          ++refine_cnt;
        } else {
          ++rejected_cnt;
        }
        break;
      }
    }
  }
  if (speed_modified) ++speed.version;

  {
    std::lock_guard<std::mutex> lock(stats_mu_);
    stats_.samples_ingested += ingested;
    stats_.single_samples += single_cnt;
    stats_.fused_samples += fused_cnt;
    stats_.router_samples += router_cnt;
    stats_.qsa_samples += qsa_cnt;
    stats_.relayout_samples += relayout_cnt;
    stats_.refine_samples += refine_cnt;
    stats_.rejected_samples += rejected_cnt;
  }
  return ingested;
}

MeasurementSinkStats LiveMeasurementSink::stats() const {
  std::lock_guard<std::mutex> lock(stats_mu_);
  return stats_;
}

std::vector<LiveSample> make_relayout_live_samples(uint64_t state_bytes, double state_transfer_ms,
                                                   double relayout_ms) {
  std::vector<LiveSample> out;
  if ((state_bytes > 0 && state_transfer_ms > 0.0) || relayout_ms > 0.0) {
    LiveSample s;
    s.kind = LiveSample::Kind::relayout;
    s.batch = plan::BatchKind::single;
    s.state_bytes = state_bytes;
    s.state_transfer_ms = state_transfer_ms;
    s.relayout_ms = relayout_ms;
    s.sample_count = 1;
    out.push_back(std::move(s));
  }
  return out;
}

}  // namespace flyx::exec
