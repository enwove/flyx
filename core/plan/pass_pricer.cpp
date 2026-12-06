// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass pricer (2D offload): definitions. See pass_pricer.h.
#include "core/plan/pass_pricer.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "core/plan/layer_inputs.h"
#include "core/plan/stage_schedule.h"

namespace flyx::plan {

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
  // Static expert shapes for the section-6 bound.
  for (size_t l = 0; l < baked.layer_static.size(); ++l) {
    touch_.set_layer(int(l), baked.layer_static[l].experts, baked.layer_static[l].top_k);
  }
}

void PassPricer::record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point) {
  touch_.record(layer, resident_experts, point);
}

PricedTime PassPricer::pass_time(const OffloadPlan& plan, const PassShape& shape,
                                 std::vector<StageTimeBound>* bounds_out) const {
  PricedTime out;
  if (!(shape.rows > 0) || shape.context_pos < 0) {
    out.missing = "unmeasured scope: pass needs positive rows and non-negative context";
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
  // Per-layer work: plan field to model input, expert rows from section 6.
  std::vector<interfaces::LayerWork> work;
  work.reserve(size_t(layers));
  bool any_estimate_routing = false;
  for (int l = 0; l < layers; ++l) {
    interfaces::LayerPlacementInput input = layer_inputs_for(plan, *baked_, l);
    const int experts =
        (l >= 0 && size_t(l) < baked_->layer_static.size()) ? std::max(0, baked_->layer_static[size_t(l)].experts) : 0;
    interfaces::ExpertRowCounts routing;
    if (experts > 0) {
      const int resident = int(input.gpu_experts.size());
      const ExpertTouch touch = touch_.expert_touch(l, resident, shape.rows);
      if (touch.distinct < 0) {
        out.missing = "unmeasured scope: unknown expert dims for layer " + std::to_string(l);
        return out;
      }
      routing.rows_per_expert.assign(size_t(layers), {});
      routing.rows_per_expert[size_t(l)] = bound_rows_per_expert(experts, input.cold_expert_indices, touch);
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
    work.push_back(std::move(*lw));
  }
  // Schedule all stages by dependencies on the kind-filtered series index.
  const std::vector<LogicalMeasurementSeries> index = build_measurement_series_index(filtered_speed_);
  const std::vector<ChunkView> chunks{ChunkView{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &work,
                                                /*chunk=*/0}};
  const std::string id = make_placement_id(plan);
  PhasePrice priced =
      price_chunks(chunks, plan, buffer_count_, filtered_speed_, index, /*peaks=*/nullptr, shape.phase,
                   /*candidate_id=*/"pass", /*scope=*/"pass", baked_->cpu_threads, /*diffs=*/nullptr);
  if (!priced.ok) {
    out.missing = priced.reason.empty() ? "unmeasured scope: pass has no price" : priced.reason;
    return out;
  }
  out.ok = true;
  out.ms = priced.ms;
  out.proven = priced.all_proven && !any_estimate_routing;
  if (bounds_out != nullptr) *bounds_out = priced.stage_time_bounds;
  return out;
}

}  // namespace flyx::plan
