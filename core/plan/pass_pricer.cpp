// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass pricer (2D offload): definitions. See pass_pricer.h.
#include "core/plan/pass_pricer.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "core/plan/layer_inputs.h"
#include "core/plan/stage_schedule.h"

namespace flyx::plan {

namespace {

void overlay_l2_layer_bytes(const OffloadPlan& plan, const BakedState& baked, int layer,
                            interfaces::LayerPlacementInput* in) {
  if (!in || !in->stream_weights) return;
  for (const auto& q : baked.layer_upload_quotes) {
    if (q.experts_per_layer == plan.experts_per_layer && q.layer == layer) {
      in->weight_on_disk = q.weight_on_disk;
      in->weight_pageable_host = q.weight_pageable_host;
      in->weight_upload_bytes = q.weight_upload_bytes;
      in->host_staging_bytes = q.host_staging_bytes;
      in->disk_read_bytes = q.disk_read_bytes;
      return;
    }
  }
  const int n_static = int(baked.layer_static.size());
  const LayerStatic st = (layer >= 0 && layer < n_static) ? baked.layer_static[size_t(layer)] : LayerStatic{};
  if (st.stream_weight_bytes.has_value()) {
    in->weight_upload_bytes = st.stream_weight_bytes;
    in->host_staging_bytes = st.host_staging_bytes;
    in->disk_read_bytes = st.disk_read_bytes;
    return;
  }
  // MoE layer whose dense/shared weights sit on the device: cold routed
  // experts transfer per active expert in work_moe_ffn, so layer-level
  // weight upload is 0 bytes (buffer slot wait still applies). Whole off-device
  // layers without an L2 byte quote stay nullopt and refuse cleanly.
  const int n_res = int(baked.residency.size());
  const LayerResidency res = (layer >= 0 && layer < n_res) ? baked.residency[size_t(layer)] : LayerResidency{};
  if (res.dense_on_device && st.experts > 0) {
    in->weight_upload_bytes = 0.0;
  }
}

}  // namespace

const char* PassPricer::implementation_name() { return "layer_work_plus_stage_schedule_plus_l1_bounds"; }

PassPricer::PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkFn layer_work,
                       std::optional<int> buffer_count, PassDtypes dtypes)
    : baked_(&baked), time_(speed, kind), layer_work_(std::move(layer_work)), buffer_count_(buffer_count),
      dtypes_(dtypes) {
  // Kind-filtered SpeedTable view for the schedule: only this kind's series
  // and block samples price (never cross-applied); scalars shared.
  filtered_speed_ = speed;
  filtered_speed_.measurement_series.erase(
      std::remove_if(filtered_speed_.measurement_series.begin(), filtered_speed_.measurement_series.end(),
                     [kind](const MeasurementSeries& ms) { return ms.batch != kind; }),
      filtered_speed_.measurement_series.end());
  filtered_speed_.measured_block_ms = filter_blocks_for_kind(speed, kind);
  time_ = TimeSource(filtered_speed_, kind);
  series_index_ = build_measurement_series_index(filtered_speed_);
  // Static expert shapes for the section-6 bound / mean pricing.
  for (size_t l = 0; l < baked.layer_static.size(); ++l) {
    touch_.set_layer(int(l), baked.layer_static[l].experts, baked.layer_static[l].top_k);
  }
}

PassPricer::PassPricer(const PassPricer& o)
    : baked_(o.baked_),
      filtered_speed_(o.filtered_speed_),
      time_(filtered_speed_, o.time_.kind()),
      series_index_(o.series_index_),
      layer_work_(o.layer_work_),
      touch_(o.touch_),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_) {}

PassPricer& PassPricer::operator=(const PassPricer& o) {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = o.filtered_speed_;
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  series_index_ = o.series_index_;
  layer_work_ = o.layer_work_;
  touch_ = o.touch_;
  buffer_count_ = o.buffer_count_;
  dtypes_ = o.dtypes_;
  return *this;
}

PassPricer::PassPricer(PassPricer&& o) noexcept
    : baked_(o.baked_),
      filtered_speed_(std::move(o.filtered_speed_)),
      time_(filtered_speed_, o.time_.kind()),
      series_index_(std::move(o.series_index_)),
      layer_work_(std::move(o.layer_work_)),
      touch_(std::move(o.touch_)),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_) {}

PassPricer& PassPricer::operator=(PassPricer&& o) noexcept {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = std::move(o.filtered_speed_);
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  series_index_ = std::move(o.series_index_);
  layer_work_ = std::move(o.layer_work_);
  touch_ = std::move(o.touch_);
  buffer_count_ = o.buffer_count_;
  dtypes_ = o.dtypes_;
  return *this;
}

void PassPricer::record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point) {
  touch_.record(layer, resident_experts, point);
}

PricedTime PassPricer::passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                                   std::vector<StageTimeBound>* bounds_out) const {
  PricedTime out;
  if (passes.empty()) {
    out.missing = "unmeasured scope: no passes to price";
    return out;
  }
  const int layers = int(baked_->residency.size());
  if (layers <= 0) {
    out.missing = "unmeasured scope: baked state holds no layer residency";
    return out;
  }
  if (!layer_work_) {
    out.missing = "unmeasured scope: no layer work source for layer work";
    return out;
  }
  std::vector<std::vector<interfaces::LayerWork>> per_pass_work(passes.size());
  std::vector<ChunkView> chunks;
  chunks.reserve(passes.size());
  bool any_estimate_routing = false;
  bool any_estimate_access = false;
  for (size_t pi = 0; pi < passes.size(); ++pi) {
    const PassShape& shape = passes[pi];
    if (!(shape.rows > 0) || shape.context_pos < 0) {
      out.missing = "unmeasured scope: pass needs positive rows and non-negative context";
      return out;
    }
    auto& work = per_pass_work[pi];
    work.reserve(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      interfaces::LayerPlacementInput input = layer_inputs_for(plan, *baked_, l);
      overlay_l2_layer_bytes(plan, *baked_, l, &input);
      const LayerStatic st =
          (l >= 0 && size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
      const int experts = std::max(0, st.experts);
      interfaces::ExpertRowCounts routing;
      if (experts > 0) {
        const int resident = int(input.gpu_experts.size());
        const ExpertTouch touch = touch_.expert_touch(l, resident, shape.rows);
        if (touch.distinct < 0) {
          out.missing = "unmeasured scope: unknown expert dims for layer " + std::to_string(l);
          return out;
        }
        routing.rows_per_expert.assign(size_t(layers), {});
        routing.rows_per_expert[size_t(l)] = bound_rows_per_expert(
            experts, st.top_k, shape.rows, input.gpu_experts, input.cold_expert_indices, touch);
        routing.counted_by = interfaces::BytesCountedBy::bound;
      }
      interfaces::LayerWorkInput in;
      in.layer_index = l;
      in.placement = input;
      in.shape.rows = shape.rows;
      in.shape.context_pos = shape.context_pos;
      in.shape.rows_per_pass = plan.rows_per_pass;
      in.shape.cpu_threads = baked_->cpu_threads;
      in.shape.weight_dtype = dtypes_.weight;
      in.shape.compute_dtype = dtypes_.compute;
      in.shape.kv_dtype = dtypes_.kv;
      in.shape.attention_work = shape.attention_work;
      if (experts > 0) in.expert_rows = &routing;
      auto lw = layer_work_(l, in);
      if (!lw) {
        out.missing = "unmeasured scope: no layer work for layer " + std::to_string(l);
        return out;
      }
      if (!lw->valid) {
        out.missing = "unmeasured scope: invalid layer work for layer " + std::to_string(l) + ": " + lw->error;
        return out;
      }
      if (lw->routing_counted_by == interfaces::BytesCountedBy::estimate) any_estimate_routing = true;
      if (lw->access_pattern_counted_by == interfaces::BytesCountedBy::estimate) any_estimate_access = true;
      work.push_back(std::move(*lw));
    }
    chunks.push_back(ChunkView{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &work, int(pi)});
  }
  PhasePrice priced =
      price_chunks(chunks, plan, buffer_count_, filtered_speed_, series_index_, /*peaks=*/nullptr,
                   passes.front().phase, /*candidate_id=*/"unit", /*scope=*/"unit", baked_->cpu_threads,
                   /*diffs=*/nullptr);
  if (!priced.ok) {
    out.missing = priced.reason.empty() ? "unmeasured scope: pass has no price" : priced.reason;
    return out;
  }
  out.ok = true;
  out.ms = priced.ms;
  out.proven = priced.all_proven && !priced.has_estimates && !any_estimate_routing && !any_estimate_access;
  if (bounds_out != nullptr) *bounds_out = std::move(priced.stage_time_bounds);
  return out;
}

PricedTime PassPricer::pass_time(const OffloadPlan& plan, const PassShape& shape,
                                 std::vector<StageTimeBound>* bounds_out) const {
  return passes_time(plan, std::span<const PassShape>(&shape, 1), bounds_out);
}

std::vector<SeriesBreakpoint> PassPricer::breakpoints() const {
  std::vector<SeriesBreakpoint> out;
  for (const auto& ls : series_index_) {
    if (ls.varies == MeasurementSeries::Varies::bytes) continue;
    SeriesBreakpoint bp;
    bp.is_rows = (ls.varies == MeasurementSeries::Varies::rows);
    bp.fixed_rows = ls.fixed_rows;
    bp.fixed_context_pos = ls.fixed_context_pos;
    for (const auto& p : ls.points) {
      if (bp.is_rows) bp.rows.push_back(p.rows);
      else bp.context_lengths.push_back(p.context_length);
    }
    out.push_back(std::move(bp));
  }
  return out;
}

std::vector<SeriesTraceEntry> PassPricer::series_traces() const {
  std::vector<SeriesTraceEntry> out;
  for (const auto& ls : series_index_) {
    SeriesTraceEntry st;
    st.scope = (ls.kernel.empty() ? std::string("<transfer>") : ls.kernel) + "/" + device_name(ls.device) +
               "/t" + std::to_string(ls.cpu_threads);
    st.axis = ls.varies == MeasurementSeries::Varies::rows
                  ? "rows"
                  : (ls.varies == MeasurementSeries::Varies::context_length ? "context_length" : "bytes");
    for (const auto& p : ls.points) {
      const double work = ls.varies == MeasurementSeries::Varies::bytes ? (p.bytes > 0 ? p.bytes : p.work) : p.work;
      st.points.push_back(SeriesTraceEntry::Point{work, p.min_ms, p.max_ms, p.sample_count});
    }
    out.push_back(std::move(st));
  }
  return out;
}

}  // namespace flyx::plan
