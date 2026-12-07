// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass pricer (2D offload): definitions. See pass_pricer.h.
#include "core/plan/pass_pricer.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "core/plan/candidate_source.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/stage_schedule.h"

namespace flyx::plan {

namespace {

void overlay_l2_layer_bytes(const OffloadPlan& plan, const BakedState& baked, int layer,
                            const QuotedCandidate* quote, interfaces::LayerPlacementInput* in) {
  if (!in) return;
  // Thread ONE request-bound QuotedCandidate's exact per-layer overlay
  // directly (including per-layer write_kv_to_host, streaming bytes, and
  // memory class): NEVER re-merge by experts_per_layer alone, NEVER blanket
  // write_kv_to_host across all layers.
  if (quote != nullptr) {
    bool found_layer = false;
    for (const auto& ov : quote->layer_overlays) {
      if (ov.layer == layer) {
        found_layer = true;
        in->write_kv_to_host = ov.write_kv_to_host;
        in->has_host_kv_copy = ov.has_host_kv_copy;
        in->host_kv_copy_bytes_per_pos = ov.host_kv_copy_bytes_per_pos;
        if (ov.resident_experts.has_value() && layer >= 0 && size_t(layer) < baked.layer_static.size()) {
          const int experts = std::max(0, baked.layer_static[size_t(layer)].experts);
          if (experts > 0) {
            const int resident = std::max(0, std::min(*ov.resident_experts, experts));
            in->gpu_experts.clear();
            in->cold_expert_indices.clear();
            for (int e = 0; e < experts; ++e) {
              if (e < resident) in->gpu_experts.push_back(e);
              else in->cold_expert_indices.push_back(e);
            }
            const bool layer_off_device =
                !baked.residency_for(layer).dense_on_device;
            in->stream_weights = layer_off_device || resident < experts;
          }
        }
        if (in->stream_weights) {
          in->weight_on_disk = ov.weight_on_disk;
          in->weight_pageable_host = ov.weight_pageable_host;
          in->weight_upload_bytes = ov.weight_upload_bytes;
          in->weight_upload_pageable_bytes = ov.weight_upload_pageable_bytes;
          in->host_staging_bytes = ov.host_staging_bytes;
          in->disk_read_bytes = ov.disk_read_bytes;
        }
        break;
      }
    }
    if (found_layer) return;
    // Layer absent from quote->layer_overlays: keep layer_inputs_for's base
    // write_kv_to_host (false unless baked layer_static set it), and fall
    // through only for streaming weight-upload default on dense_on_device MoE.
    if (!in->stream_weights) return;
  } else {
    if (!in->stream_weights) return;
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
  }
  const int n_static = int(baked.layer_static.size());
  const LayerStatic st = (layer >= 0 && layer < n_static) ? baked.layer_static[size_t(layer)] : LayerStatic{};
  if (st.stream_weight_bytes.has_value()) {
    in->weight_upload_bytes = st.stream_weight_bytes;
    in->host_staging_bytes = st.host_staging_bytes;
    in->disk_read_bytes = st.disk_read_bytes;
    return;
  }
  const LayerResidency res = baked.residency_for(layer);
  if (res.dense_on_device && st.experts > 0) {
    in->weight_upload_bytes = 0.0;
  }
}

void set_output_shape(interfaces::ExecutionShape& out, const PassShape& shape, bool emit_last) {
  out.decode_round = shape.phase == WorkPhase::decode;
  out.all_logits = shape.all_logits;
  out.logits_rows = (out.decode_round || shape.all_logits) ? shape.rows : (emit_last ? 1 : 0);
}

bool copy_fused_requests(const BakedState& baked, int layer, const PassShape& shape,
                         interfaces::ExecutionShape& dst, double overlay_copy_bpp = 0.0,
                         std::string* err = nullptr) {
  if (shape.requests.empty()) {
    dst.fused_request_count = 0;
    return true;
  }
  if (shape.requests.size() > size_t(FLYX_MAX_ROWS)) {
    if (err) *err = "fused decode request count exceeds FLYX_MAX_ROWS";
    return false;
  }
  const int n = int(shape.requests.size());
  dst.fused_request_count = n;
  for (int i = 0; i < n; ++i) {
    const RequestShape& req = shape.requests[size_t(i)];
    const std::optional<int> dev_pos = baked.session_kv_device_positions(req.session, layer);
    if (!dev_pos.has_value()) {
      if (err) {
        *err = "unknown session " + std::to_string(req.session) + " KV layout for layer " + std::to_string(layer);
      }
      return false;
    }
    const bool mirror = baked.session_kv_mirrors_to_host(req.session, layer);
    double copy_bpp = baked.session_kv_host_copy_width(req.session, layer);
    if (!(copy_bpp > 0.0) && overlay_copy_bpp > 0.0) {
      copy_bpp = overlay_copy_bpp;
    }
    if (!(copy_bpp > 0.0) && layer >= 0 && size_t(layer) < baked.layer_static.size()) {
      copy_bpp = baked.layer_static[size_t(layer)].host_kv_copy_bytes_per_pos;
    }
    dst.fused_requests[size_t(i)] = {req.context_length, req.rows, *dev_pos, mirror, copy_bpp};
  }
  return true;
}

double qsa_physical_host_kv_bound(const interfaces::LayerWorkInput& in, const interfaces::LayerWork& dst) {
  int64_t host_avail = 0;
  if (in.shape.fused_request_count > 0) {
    for (int i = 0; i < in.shape.fused_request_count; ++i) {
      const auto& rq = in.shape.fused_requests[size_t(i)];
      if (rq.rows <= 0 || rq.context_pos < 0) continue;
      host_avail += std::max<int64_t>(0, rq.context_pos + int64_t(rq.rows) - int64_t(rq.gpu_kv_positions));
    }
  } else {
    host_avail = std::max<int64_t>(
        0, int64_t(in.shape.context_pos) + int64_t(in.shape.rows) - int64_t(in.placement.gpu_kv_positions));
  }
  return std::min(double(host_avail), std::max(0.0, dst.gpu_attention_pairs));
}

bool invoke_layer_work(const LayerWorkIntoFn& into_fn, const LayerWorkFn& val_fn, int layer,
                       const interfaces::LayerWorkInput& in, interfaces::LayerWork& dst,
                       std::vector<interfaces::WorkStage>* stage_pool, std::string* err) {
  if (into_fn) {
    if (!into_fn(layer, in, dst, stage_pool)) {
      if (err) *err = "unmeasured scope: no layer work for layer " + std::to_string(layer);
      return false;
    }
  } else {
    auto lw = val_fn(layer, in);
    if (!lw) {
      if (err) *err = "unmeasured scope: no layer work for layer " + std::to_string(layer);
      return false;
    }
    dst = std::move(*lw);
  }
  if (!dst.valid) {
    if (err) *err = "unmeasured scope: invalid layer work for layer " + std::to_string(layer) + ": " + dst.error;
    return false;
  }
  return true;
}

}  // namespace

const char* PassPricer::implementation_name() { return "layer_work_plus_stage_schedule_plus_l1_bounds"; }

StageBound PassPricer::resident_decode_graph_time(const OffloadPlan& plan, int context_pos,
                                                  const QuotedCandidate* quote,
                                                  std::span<const interfaces::LayerPlacementInput> inputs) const {
  if (!baked_->resident_decode_graph || time_.kind() != BatchKind::single || context_pos < 0 ||
      plan.experts_per_layer != 0 || plan.order != interfaces::PrefillOrder::pass_by_pass)
    return {};
  if (quote && (quote->write_kv_to_host || quote->has_host_kv_copy ||
                std::any_of(quote->independent_transfers.begin(), quote->independent_transfers.end(), [](const auto& t) {
                  return t.applies && t.bytes > 0 && t.phase == MemoryNeeded::CandidateQuote::Phase::decode;
                })))
    return {};
  if (inputs.size() != baked_->layer_static.size()) return {};
  for (size_t l = 0; l < inputs.size(); ++l) {
    const auto& in = inputs[l];
    const auto& layer = baked_->layer_static[l];
    const auto at_load = baked_->residency_for(int(l));
    const bool device_weights = layer.kind == interfaces::LayerKind::embed
                                    ? baked_->resident_decode_graph->embed_on_device : true;
    if (in.dense_on_device != device_weights || in.stream_weights || in.write_kv_to_host ||
        in.has_host_kv_copy || layer.experts != 0 ||
        (layer.kv_bytes_per_pos > 0 &&
         (in.gpu_kv_positions != at_load.kv_device_positions || in.gpu_kv_positions <= context_pos)))
      return {};
  }
  return time_.stage_ms(baked_->resident_decode_graph->scope, double(context_pos) + 1, 1, context_pos,
                        /*collect_basis=*/false);
}

void PassPricer::init_from(const BakedState& baked, const SpeedTable& speed, BatchKind kind) {
  residency_valid_ = baked.validate_expert_residency(&residency_validation_err_);
  filtered_speed_ = speed;
  filtered_speed_.measurement_series.erase(
      std::remove_if(filtered_speed_.measurement_series.begin(), filtered_speed_.measurement_series.end(),
                     [kind](const MeasurementSeries& ms) { return ms.batch != kind; }),
      filtered_speed_.measurement_series.end());
  filtered_speed_.measured_block_ms = filter_blocks_for_kind(speed, kind);
  time_ = TimeSource(filtered_speed_, kind);
  series_index_ = build_measurement_series_index(filtered_speed_);
  for (size_t l = 0; l < baked.layer_static.size(); ++l) {
    touch_.set_layer(int(l), baked.layer_static[l].experts, baked.layer_static[l].top_k);
  }
}

PassPricer::PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkFn layer_work,
                       std::optional<int> buffer_count, PassDtypes dtypes)
    : baked_(&baked),
      time_(speed, kind),
      layer_work_(std::move(layer_work)),
      buffer_count_(buffer_count),
      dtypes_(dtypes) {
  init_from(baked, speed, kind);
}

PassPricer::PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind,
                       LayerWorkIntoFn layer_work_into, std::optional<int> buffer_count, PassDtypes dtypes)
    : baked_(&baked),
      time_(speed, kind),
      layer_work_into_(std::move(layer_work_into)),
      buffer_count_(buffer_count),
      dtypes_(dtypes) {
  init_from(baked, speed, kind);
}

PassPricer::PassPricer(const PassPricer& o)
    : baked_(o.baked_),
      filtered_speed_(o.filtered_speed_),
      time_(filtered_speed_, o.time_.kind()),
      series_index_(o.series_index_),
      layer_work_(o.layer_work_),
      layer_work_into_(o.layer_work_into_),
      branch_points_fn_(o.branch_points_fn_),
      stage_kernels_(o.stage_kernels_),
      touch_(o.touch_),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_),
      residency_valid_(o.residency_valid_),
      residency_validation_err_(o.residency_validation_err_) {}

PassPricer& PassPricer::operator=(const PassPricer& o) {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = o.filtered_speed_;
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  series_index_ = o.series_index_;
  layer_work_ = o.layer_work_;
  layer_work_into_ = o.layer_work_into_;
  branch_points_fn_ = o.branch_points_fn_;
  stage_kernels_ = o.stage_kernels_;
  touch_ = o.touch_;
  buffer_count_ = o.buffer_count_;
  dtypes_ = o.dtypes_;
  residency_valid_ = o.residency_valid_;
  residency_validation_err_ = o.residency_validation_err_;
  return *this;
}

PassPricer::PassPricer(PassPricer&& o) noexcept
    : baked_(o.baked_),
      filtered_speed_(std::move(o.filtered_speed_)),
      time_(filtered_speed_, o.time_.kind()),
      series_index_(std::move(o.series_index_)),
      layer_work_(std::move(o.layer_work_)),
      layer_work_into_(std::move(o.layer_work_into_)),
      branch_points_fn_(std::move(o.branch_points_fn_)),
      stage_kernels_(std::move(o.stage_kernels_)),
      touch_(std::move(o.touch_)),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_),
      residency_valid_(o.residency_valid_),
      residency_validation_err_(std::move(o.residency_validation_err_)) {}

PassPricer& PassPricer::operator=(PassPricer&& o) noexcept {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = std::move(o.filtered_speed_);
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  series_index_ = std::move(o.series_index_);
  layer_work_ = std::move(o.layer_work_);
  layer_work_into_ = std::move(o.layer_work_into_);
  branch_points_fn_ = std::move(o.branch_points_fn_);
  stage_kernels_ = std::move(o.stage_kernels_);
  touch_ = std::move(o.touch_);
  buffer_count_ = o.buffer_count_;
  dtypes_ = o.dtypes_;
  residency_valid_ = o.residency_valid_;
  residency_validation_err_ = std::move(o.residency_validation_err_);
  return *this;
}

void PassPricer::record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point) {
  touch_.record(layer, resident_experts, point);
}

interfaces::LayerPlacementInput PassPricer::resolved_layer_input(const OffloadPlan& plan, int layer,
                                                                 const QuotedCandidate* quote) const {
  interfaces::LayerPlacementInput input = layer_inputs_for(plan, *baked_, layer);
  overlay_l2_layer_bytes(plan, *baked_, layer, quote, &input);
  return input;
}

void PassPricer::collect_branch_points(const OffloadPlan& plan, const QuotedCandidate* quote, int rows_max,
                                       int64_t ctx_max, std::vector<int>& row_edges,
                                       std::vector<int64_t>& ctx_edges) const {
  if (!branch_points_fn_ || !baked_) return;
  const int layers = baked_->layer_count();
  for (int l = 0; l < layers; ++l) {
    const interfaces::LayerPlacementInput input = resolved_layer_input(plan, l, quote);
    const interfaces::LayerWorkBranchPoints bp = branch_points_fn_(l, input, rows_max, ctx_max);
    for (int r : bp.row_edges) {
      if (r >= 1 && r <= rows_max) row_edges.push_back(r);
    }
    for (int64_t c : bp.ctx_edges) {
      if (c >= 0 && c <= ctx_max) ctx_edges.push_back(c);
    }
  }
}

bool PassPricer::build_single_pass_work(const OffloadPlan& plan, const PassShape& shape,
                                        const QuotedCandidate* quote,
                                        std::vector<interfaces::LayerWork>& out_layers,
                                        std::vector<interfaces::WorkStage>* stage_pool, std::string* err) const {
  const int layers = baked_->layer_count();
  if (layers <= 0 || (!layer_work_ && !layer_work_into_)) {
    if (err) *err = "unmeasured scope: no layer residency or layer work source";
    return false;
  }
  if (!(shape.rows > 0) || shape.context_pos < 0) return false;
  if (out_layers.size() < size_t(layers)) out_layers.resize(size_t(layers));
  if (stage_pool) {
    for (int l = 0; l < layers; ++l) {
      for (auto& st : out_layers[size_t(l)].stages) stage_pool->push_back(std::move(st));
      out_layers[size_t(l)].stages.clear();
    }
  }
  for (int l = 0; l < layers; ++l) {
    interfaces::LayerPlacementInput input = resolved_layer_input(plan, l, quote);
    const LayerStatic st =
        (l >= 0 && size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
    const int experts = std::max(0, st.experts);
    interfaces::ExpertRowCounts routing;
    if (experts > 0) {
      const int resident = int(input.gpu_experts.size());
      const ExpertTouch touch = touch_.expert_touch(l, resident, shape.rows);
      if (touch.distinct < 0) return false;
      routing.rows_per_expert.assign(size_t(layers), {});
      routing.rows_per_expert[size_t(l)] = bound_rows_per_expert(
          experts, st.top_k, shape.rows, input.gpu_experts, input.cold_expert_indices, touch);
      routing.counted_by = (touch.kind == ExpertTouchKind::measured_mean) ? interfaces::BytesCountedBy::measurement
                                                                          : interfaces::BytesCountedBy::bound;
    }
    interfaces::LayerWorkInput in;
    in.layer_index = l;
    in.kind = st.kind;
    set_output_shape(in.shape, shape, shape.emit_head);
    in.placement = std::move(input);
    in.shape.rows = shape.rows;
    in.shape.context_pos = shape.context_pos;
    in.shape.rows_per_pass = plan.rows_per_pass;
    in.shape.cpu_threads = baked_->cpu_threads;
    in.shape.weight_dtype = dtypes_.weight;
    in.shape.compute_dtype = dtypes_.compute;
    in.shape.kv_dtype = dtypes_.kv;
    if (!copy_fused_requests(*baked_, l, shape, in.shape, in.placement.host_kv_copy_bytes_per_pos, err)) return false;
    if (experts > 0) in.expert_rows = &routing;
    in.stage_kernels_ref = stage_kernels_.empty() ? nullptr : &stage_kernels_;
    if (!invoke_layer_work(layer_work_into_, layer_work_, l, in, out_layers[size_t(l)], stage_pool, err)) return false;
    auto& dst = out_layers[size_t(l)];
    if (dst.access_pattern_counted_by == interfaces::BytesCountedBy::estimate &&
        !in.placement.measured_gpu_pcie_kv_positions && !in.placement.measured_cpu_positions &&
        in.placement.cpu_kv_begin == in.placement.cpu_kv_end) {
      in.placement.measured_cpu_positions = 0.0;
      in.placement.measured_gpu_pcie_kv_positions = qsa_physical_host_kv_bound(in, dst);
      if (stage_pool) {
        for (auto& s : dst.stages) stage_pool->push_back(std::move(s));
        dst.stages.clear();
      }
      if (!invoke_layer_work(layer_work_into_, layer_work_, l, in, dst, stage_pool, err)) return false;
    }
  }
  if (out_layers.size() > size_t(layers)) out_layers.resize(size_t(layers));
  return true;
}

bool PassPricer::build_passes_work(const OffloadPlan& plan, std::span<const PassShape> passes,
                                   const QuotedCandidate* quote,
                                   std::vector<std::vector<interfaces::LayerWork>>& out, std::string* err) const {
  out.clear();
  if (passes.empty()) {
    if (err) *err = "unmeasured scope: no passes to inspect";
    return false;
  }
  out.resize(passes.size());
  for (size_t pi = 0; pi < passes.size(); ++pi) {
    auto shape = passes[pi];
    shape.emit_head = shape.emit_head && pi + 1 == passes.size();
    if (!build_single_pass_work(plan, shape, quote, out[pi], nullptr, err)) return false;
  }
  return true;
}

PricedTime PassPricer::passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                                   std::vector<StageTimeBound>* bounds_out, const QuotedCandidate* quote,
                                   PassPricerScratch* scratch,
                                   std::span<const interfaces::LayerPlacementInput> precomputed_inputs,
                                   const std::string* precomputed_pkey) const {
  PricedTime out;
  if (passes.empty()) {
    out.missing = "unmeasured scope: no passes to price";
    return out;
  }
  const int layers = baked_->layer_count();
  if (layers <= 0) {
    out.missing = "unmeasured scope: baked state holds no layer residency";
    return out;
  }
  if (!layer_work_ && !layer_work_into_) {
    out.missing = "unmeasured scope: no layer work source for layer work";
    return out;
  }
  if (!residency_valid_) {
    out.missing = residency_validation_err_.empty() ? "invalid baked state expert residency" : residency_validation_err_;
    return out;
  }

  PassPricerScratch local_scratch;
  PassPricerScratch& sc = scratch ? *scratch : local_scratch;
  const bool use_scalar_experts = static_cast<bool>(layer_work_into_);
  if (use_scalar_experts) {
    if (sc.scalar_routing.size() < size_t(layers)) sc.scalar_routing.resize(size_t(layers));
  } else {
    if (sc.routing.rows_per_expert.size() < size_t(layers)) sc.routing.rows_per_expert.resize(size_t(layers));
  }

  // If caller did not pass precomputed_inputs (e.g. direct plan::price()),
  // resolve per-layer placement inputs ONCE per call instead of per pass!
  std::span<const interfaces::LayerPlacementInput> active_inputs = precomputed_inputs;
  if (active_inputs.size() < size_t(layers)) {
    sc.local_inputs.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      sc.local_inputs[size_t(l)] = resolved_layer_input(plan, l, quote);
    }
    active_inputs = sc.local_inputs;
  }

  bool any_estimate_routing = false;
  bool any_estimate_access = false;
  int last_routing_rows = -1;

  auto build_one_pass = [&](const PassShape& shape, std::vector<interfaces::LayerWork>& work,
                            bool strip_weight_uploads) -> bool {
    if (!(shape.rows > 0) || shape.context_pos < 0) {
      out.missing = "unmeasured scope: pass needs positive rows and non-negative context";
      return false;
    }
    if (work.size() < size_t(layers)) work.resize(size_t(layers));
    // Recycle existing stages from prior calls into stage_pool (preserving per-stage
    // depends_on / cpu_items capacities without destroying or reallocating).
    for (int l = 0; l < layers; ++l) {
      for (auto& st : work[size_t(l)].stages) sc.stage_pool.push_back(std::move(st));
      work[size_t(l)].stages.clear();
    }
    const bool reuse_routing = (shape.rows == last_routing_rows);
    for (int l = 0; l < layers; ++l) {
      const interfaces::LayerPlacementInput* input_ptr = &active_inputs[size_t(l)];
      const LayerStatic st =
          (l >= 0 && size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
      const int experts = std::max(0, st.experts);
      if (experts > 0 && !reuse_routing) {
        const int resident = int(input_ptr->gpu_experts.size());
        const ExpertTouch touch = touch_.expert_touch(l, resident, shape.rows);
        if (touch.distinct < 0) {
          out.missing = "unmeasured scope: unknown expert dims for layer " + std::to_string(l);
          return false;
        }
        if (use_scalar_experts) {
          sc.scalar_routing[size_t(l)] = scalar_expert_summary(experts, st.top_k, shape.rows, resident, touch);
        } else {
          bound_rows_per_expert_into(experts, st.top_k, shape.rows, input_ptr->gpu_experts,
                                     input_ptr->cold_expert_indices, touch, sc.routing.rows_per_expert[size_t(l)]);
          sc.routing.counted_by = (touch.kind == ExpertTouchKind::measured_mean) ? interfaces::BytesCountedBy::measurement
                                                                                 : interfaces::BytesCountedBy::bound;
        }
      }
      // Reuse sc.work_input without copying 256-expert index vectors on the scalar pricing path.
      sc.work_input.layer_index = l;
      sc.work_input.kind = st.kind;
      set_output_shape(sc.work_input.shape, shape, shape.emit_head && &shape == &passes.back());
      {
        sc.work_input.placement.dense_on_device = input_ptr->dense_on_device;
        sc.work_input.placement.gpu_kv_positions = input_ptr->gpu_kv_positions;
        sc.work_input.placement.cpu_kv_begin = input_ptr->cpu_kv_begin;
        sc.work_input.placement.cpu_kv_end = input_ptr->cpu_kv_end;
        sc.work_input.placement.write_kv_to_host = input_ptr->write_kv_to_host;
        sc.work_input.placement.kv_bytes_per_pos = input_ptr->kv_bytes_per_pos;
        sc.work_input.placement.has_host_kv_copy = input_ptr->has_host_kv_copy;
        sc.work_input.placement.host_kv_copy_bytes_per_pos = input_ptr->host_kv_copy_bytes_per_pos;
        if (use_scalar_experts) {
          sc.work_input.placement.gpu_experts.clear();
          sc.work_input.placement.cold_expert_indices.clear();
        } else {
          if (sc.work_input.placement.gpu_experts != input_ptr->gpu_experts) {
            sc.work_input.placement.gpu_experts.assign(input_ptr->gpu_experts.begin(), input_ptr->gpu_experts.end());
          }
          if (sc.work_input.placement.cold_expert_indices != input_ptr->cold_expert_indices) {
            sc.work_input.placement.cold_expert_indices.assign(input_ptr->cold_expert_indices.begin(),
                                                               input_ptr->cold_expert_indices.end());
          }
        }
        sc.work_input.placement.cold_path = input_ptr->cold_path;
        sc.work_input.placement.cpu_cold_share = input_ptr->cpu_cold_share;
        sc.work_input.placement.cold_access_mode = input_ptr->cold_access_mode;
        sc.work_input.placement.hold_cold_projections = input_ptr->hold_cold_projections;
        sc.work_input.placement.separate_gate_up = input_ptr->separate_gate_up;
        sc.work_input.placement.staged_gate_bytes = input_ptr->staged_gate_bytes;
        sc.work_input.placement.staged_up_bytes = input_ptr->staged_up_bytes;
        sc.work_input.placement.staged_down_bytes = input_ptr->staged_down_bytes;
        sc.work_input.placement.cold_backing_pages = input_ptr->cold_backing_pages;
        sc.work_input.placement.predicted_prefetch_hit_rate = input_ptr->predicted_prefetch_hit_rate;
        sc.work_input.placement.weight_buffer_slot = input_ptr->weight_buffer_slot;
        sc.work_input.placement.has_head_last_only = input_ptr->has_head_last_only;
        sc.work_input.placement.stream_weights = input_ptr->stream_weights;
        sc.work_input.placement.weight_on_disk = input_ptr->weight_on_disk;
        sc.work_input.placement.weight_pageable_host = input_ptr->weight_pageable_host;
        sc.work_input.placement.weight_upload_bytes = input_ptr->weight_upload_bytes;
        sc.work_input.placement.weight_upload_pageable_bytes = input_ptr->weight_upload_pageable_bytes;
        sc.work_input.placement.host_staging_bytes = input_ptr->host_staging_bytes;
        sc.work_input.placement.disk_read_bytes = input_ptr->disk_read_bytes;
        sc.work_input.placement.measured_gpu_pcie_kv_positions = input_ptr->measured_gpu_pcie_kv_positions;
        sc.work_input.placement.measured_cpu_positions = input_ptr->measured_cpu_positions;
      }
      sc.work_input.stage_kernels_ref = stage_kernels_.empty() ? nullptr : &stage_kernels_;
      sc.work_input.shape.rows = shape.rows;
      sc.work_input.shape.context_pos = shape.context_pos;
      sc.work_input.shape.rows_per_pass = plan.rows_per_pass;
      sc.work_input.shape.cpu_threads = baked_->cpu_threads;
      sc.work_input.shape.weight_dtype = dtypes_.weight;
      sc.work_input.shape.compute_dtype = dtypes_.compute;
      sc.work_input.shape.kv_dtype = dtypes_.kv;
      if (!copy_fused_requests(*baked_, l, shape, sc.work_input.shape,
                               sc.work_input.placement.host_kv_copy_bytes_per_pos, &out.missing)) {
        return false;
      }
      if (use_scalar_experts && experts > 0) {
        sc.work_input.expert_rows = nullptr;
        sc.work_input.scalar_experts = sc.scalar_routing[size_t(l)];
      } else {
        sc.work_input.expert_rows = (experts > 0) ? &sc.routing : nullptr;
        sc.work_input.scalar_experts = std::nullopt;
      }

      interfaces::LayerWork& dst = work[size_t(l)];
      if (!invoke_layer_work(layer_work_into_, layer_work_, l, sc.work_input, dst, &sc.stage_pool, &out.missing)) {
        return false;
      }
      if (dst.access_pattern_counted_by == interfaces::BytesCountedBy::estimate &&
          !input_ptr->measured_gpu_pcie_kv_positions && !input_ptr->measured_cpu_positions &&
          sc.work_input.placement.cpu_kv_begin == sc.work_input.placement.cpu_kv_end) {
        sc.work_input.placement.measured_cpu_positions = 0.0;
        sc.work_input.placement.measured_gpu_pcie_kv_positions = qsa_physical_host_kv_bound(sc.work_input, dst);
        for (auto& s : dst.stages) sc.stage_pool.push_back(std::move(s));
        dst.stages.clear();
        if (!invoke_layer_work(layer_work_into_, layer_work_, l, sc.work_input, dst, &sc.stage_pool, &out.missing)) {
          return false;
        }
      }
      if (strip_weight_uploads) {
        for (auto& stg : dst.stages) {
          if (stg.is_weight_upload_group) {
            stg.bytes = 0;
            stg.flops = 0;
            stg.needs_copy_start = false;
            stg.needs_sync = false;
            stg.waits_for_weight_buffer = false;
            stg.releases_weight_buffer = false;
          }
        }
      }
      if (dst.routing_counted_by == interfaces::BytesCountedBy::estimate) any_estimate_routing = true;
      if (dst.access_pattern_counted_by == interfaces::BytesCountedBy::estimate) any_estimate_access = true;
    }
    if (work.size() > size_t(layers)) work.resize(size_t(layers));
    last_routing_rows = shape.rows;
    return true;
  };

  static const std::string kUnitTag = "unit";

  // Check whether any measured_block_ms entry actually matches this candidate's
  // real (placement_id, cpu_threads, phase, scope, 1-to-1 stage signature +
  // multiplicity across every actual pass) directly on `passes` (strictly zero
  // heap allocations and zero string formatting on both coarse & exact checks).
  bool block_override_matches = false;
  MeasuredBlockMatch matched_block;
  if (passes.size() > 1 && !filtered_speed_.measured_block_ms.empty()) {
    std::string local_pkey;
    const std::string& pkey_ref = precomputed_pkey ? *precomputed_pkey : (local_pkey = make_placement_id(plan));
    if (has_measured_blocks_for(pkey_ref) &&
        has_matching_measured_block(filtered_speed_, plan, &pkey_ref, layers, baked_->cpu_threads, passes, nullptr,
                                    nullptr, nullptr)) {
      if (sc.per_pass_work.empty()) sc.per_pass_work.resize(1);
      struct PassLoaderCtx {
        decltype(build_one_pass)* build;
        std::span<const PassShape> passes;
        std::vector<interfaces::LayerWork>* buf;
        bool failed = false;
      } loader_ctx{&build_one_pass, passes, &sc.per_pass_work[0], false};
      auto loader = [](void* raw, size_t pi) -> const std::vector<interfaces::LayerWork>* {
        auto* ctx = static_cast<PassLoaderCtx*>(raw);
        if (ctx->failed || pi >= ctx->passes.size()) return nullptr;
        if (!(*ctx->build)(ctx->passes[pi], *ctx->buf, /*strip_weight_uploads=*/false)) {
          ctx->failed = true;
          return nullptr;
        }
        return ctx->buf;
      };
      block_override_matches = has_matching_measured_block(filtered_speed_, plan, &pkey_ref, layers,
                                                           baked_->cpu_threads, passes, loader, &loader_ctx,
                                                           &matched_block);
      if (loader_ctx.failed) return out;
    }
  }

  // Exact O(n_layers) continuous-timeline streaming scheduler for multi-pass
  // pass_by_pass launches when no whole-block override, multi-group drain, or
  // joint concurrent RAM profile applies. Layer-major (forward_layer_major)
  // groups always route through price_chunks so node-outer / sub-pass-inner
  // execution, fixed LayerRing slot release, StagingRing<3> projection holds,
  // head-last handling, and group drains match the real executor (Section 5 a-e).
  bool has_multi_group = false;
  for (size_t pi = 1; pi < passes.size(); ++pi) {
    if (passes[pi].group_id != passes[0].group_id) {
      has_multi_group = true;
      break;
    }
  }
  const bool use_direct_dag = (plan.order == interfaces::PrefillOrder::layer_by_layer) || has_multi_group ||
                              !filtered_speed_.concurrent_ram_profiles.empty();
  if (passes.size() > 1 && !block_override_matches && !use_direct_dag) {
    if (sc.per_pass_work.empty()) sc.per_pass_work.resize(1);
    int total_rows = 0;
    for (const auto& ps : passes) total_rows += ps.rows;
    bool forced_keep_dev[6] = {false, false, false, false, false, false};
    double forced_prefix_start[6] = {0, 0, 0, 0, 0, 0};
    double forced_prefix_need[6] = {0, 0, 0, 0, 0, 0};
    sc.schedule.last_max_ram_intervals = 0;
    sc.schedule.last_max_ram_stages_per_pass = 0;
    sc.schedule.last_one_time_upload_ram_stages = 0;
    sc.schedule.last_watermark_breached = false;
    sc.schedule.last_has_unpinned_ram_root = false;
    sc.schedule.last_ram_shared = !is_measured_transfer_rate(filtered_speed_.shared_ram_bytes_per_ms);
    StreamingSchedule stream;
    for (int attempt = 0; attempt < 8; ++attempt) {
      any_estimate_routing = false;
      any_estimate_access = false;
      streaming_schedule_begin(stream, sc.schedule, plan, buffer_count_, filtered_speed_, layers, total_rows,
                               passes.front().context_pos, baked_->cpu_threads, forced_keep_dev, forced_prefix_start,
                               forced_prefix_need);

      auto step_single = [&](size_t pi) -> bool {
        const PassShape& shape = passes[pi];
        if (!build_one_pass(shape, sc.per_pass_work[0], /*strip_weight_uploads=*/false)) return false;
        const ChunkView cv{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &sc.per_pass_work[0],
                           int(pi)};
        const bool collect_this = (bounds_out != nullptr) &&
                                  (passes.size() <= PassPricerScratch::kMaxWindowPasses || pi == 0 ||
                                   pi + 1 == passes.size());
        if (!streaming_schedule_step(stream, sc.schedule, cv, /*is_first_chunk=*/pi == 0,
                                     /*is_last_chunk=*/pi + 1 == passes.size(), plan, buffer_count_, filtered_speed_,
                                     series_index_, /*peaks=*/nullptr, shape.phase, kUnitTag, kUnitTag,
                                     /*measured_time_diffs=*/nullptr, &time_, collect_this, precomputed_pkey)) {
          out.missing = stream.fail_reason.empty() ? "unmeasured scope: pass has no price" : stream.fail_reason;
          return false;
        }
        return true;
      };

      auto probe_pass = [&](size_t pi, std::vector<ScheduleScratch::StageSeg>* affine_buf,
                            IsolatedPassProbe& res, bool append_affine = false) -> bool {
        const PassShape& shape = passes[pi];
        if (!build_one_pass(shape, sc.per_pass_work[0], /*strip_weight_uploads=*/false)) return false;
        const ChunkView cv{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &sc.per_pass_work[0],
                           int(pi)};
        res = streaming_schedule_probe_isolated_pass(
            stream, sc.schedule, cv, /*is_first_chunk=*/pi == 0, /*is_last_chunk=*/pi + 1 == passes.size(), plan,
            buffer_count_, filtered_speed_, series_index_, shape.phase, kUnitTag, kUnitTag, &time_, precomputed_pkey,
            affine_buf, append_affine);
        if (!res.ok) {
          out.missing = res.fail_reason.empty() ? "unmeasured scope: pass has no price" : res.fail_reason;
          return false;
        }
        return true;
      };

      auto stream_ready_for_affine = [&]() -> bool {
        const double max_other =
            std::max({stream.t_cpu, stream.t_h2d, stream.t_d2h, stream.t_disk, stream.t_host, stream.t_ram});
        if (max_other > stream.t_gpu + 1e-12) return false;
        for (double kv_end : sc.schedule.prev_pass_kv_end) {
          if (kv_end > stream.t_gpu + 1e-12) return false;
        }
        for (double sf : sc.schedule.slot_free) {
          if (sf > stream.t_gpu + 1e-12) return false;
        }
        if (!stream.ram_shared) {
          if (stream.has_pruned_gap && stream.pruned_gap_hi > stream.t_gpu + 1e-12) return false;
          for (const auto& iv : sc.schedule.ram_used) {
            if (iv.end > stream.t_gpu + 1e-12) return false;
          }
        }
        return true;
      };

      // Exact O(log M) affine collapse for uniform-width, uniform-step pass runs
      // (both shared-RAM and tracked-RAM modes): mathematically identical to
      // stepping every pass sequentially (zero approximation, zero allocs).
      const bool need_all_bounds = (bounds_out != nullptr) && (passes.size() <= PassPricerScratch::kMaxWindowPasses);
      const bool need_end_bounds = (bounds_out != nullptr) && !need_all_bounds;
      const bool need_last_step = need_end_bounds || stream.vertical;
      const bool can_affine = !need_all_bounds && passes.size() >= 3;
      size_t pi = 0;
      while (pi < passes.size()) {
        if (!can_affine || (stream.vertical && pi == 0) ||
            (need_last_step && pi + 1 == passes.size()) || (need_end_bounds && pi == 0) ||
            !passes[pi].requests.empty() || pi + 2 >= passes.size()) {
          if (!step_single(pi)) return out;
          if (stream.watermark_breached) break;
          ++pi;
          continue;
        }
        // Detect uniform (period=1) OR periodic (period P in [2..16], e.g. unaligned
        // w < prefill_align) repeating pass runs: mathematically identical to stepping
        // every pass sequentially (zero approximation, zero allocs).
        const size_t max_run_end = need_last_step ? (passes.size() - 2) : (passes.size() - 1);
        size_t period = 1;
        size_t n_blocks = 1;
        auto measure_period = [&](size_t P) -> size_t {
          if (pi + 3 * P - 1 > max_run_end) return 0;
          const int stride_c = passes[pi + P].context_pos - passes[pi].context_pos;
          if (stride_c < 0) return 0;
          for (size_t j = 0; j < P; ++j) {
            if (!passes[pi + j].requests.empty()) return 0;
          }
          size_t b = 1;
          while (pi + (b + 1) * P - 1 <= max_run_end) {
            bool match = true;
            for (size_t j = 0; j < P; ++j) {
              const auto& ref = passes[pi + j];
              const auto& cur = passes[pi + b * P + j];
              if (cur.rows != ref.rows || cur.phase != ref.phase || !cur.requests.empty() ||
                  int64_t(cur.context_pos) - int64_t(ref.context_pos) != int64_t(b) * int64_t(stride_c)) {
                match = false;
                break;
              }
            }
            if (!match) break;
            ++b;
          }
          return b;
        };
        n_blocks = measure_period(1);
        if (n_blocks < 3) {
          for (size_t P = 2; P <= 16; ++P) {
            const size_t nb = measure_period(P);
            if (nb >= 3) {
              period = P;
              n_blocks = nb;
              break;
            }
          }
        }
        if (n_blocks < 3) {
          if (!step_single(pi)) return out;
          if (stream.watermark_breached) break;
          ++pi;
          continue;
        }

        auto probe_block = [&](size_t blk, std::vector<ScheduleScratch::StageSeg>* affine_buf,
                               IsolatedPassProbe& res) -> bool {
          const size_t base_pi = pi + blk * period;
          if (period == 1) {
            return probe_pass(base_pi, affine_buf, res, false);
          }
          if (affine_buf) affine_buf->clear();
          res = IsolatedPassProbe{};
          res.ok = true;
          res.self_contained = true;
          res.all_proven = true;
          res.argmax_hash = 14695981039346656037ull;
          res.end_cpu = -1e9;
          res.end_h2d = -1e9;
          res.end_d2h = -1e9;
          res.end_disk = -1e9;
          res.end_host = -1e9;
          res.end_ram = -1e9;
          sc.schedule.block_kv_end.assign(size_t(stream.n_layers), -1.0);
          sc.schedule.block_slot_free.assign(sc.schedule.slot_free.size(), 0.0);
          sc.schedule.block_ram_used.clear();
          double total_ms = 0.0;
          double total_noise = 0.0;
          for (size_t j = 0; j < period; ++j) {
            IsolatedPassProbe sub;
            if (!probe_pass(base_pi + j, affine_buf, sub, /*append_affine=*/j > 0)) return false;
            if (!sub.self_contained) {
              res.self_contained = false;
              return true;
            }
            const double prefix = total_ms;
            total_ms += sub.ms;
            total_noise += sub.noise_ms;
            if (sub.has_estimates) res.has_estimates = true;
            if (!sub.all_proven) res.all_proven = false;
            res.argmax_hash ^= sub.argmax_hash;
            res.argmax_hash *= 1099511628211ull;
            auto merge_opt = [prefix](double& dst, double v) {
              if (v > -1e8) dst = std::max(dst, prefix + v);
            };
            merge_opt(res.end_cpu, sub.end_cpu);
            merge_opt(res.end_h2d, sub.end_h2d);
            merge_opt(res.end_d2h, sub.end_d2h);
            merge_opt(res.end_disk, sub.end_disk);
            merge_opt(res.end_host, sub.end_host);
            merge_opt(res.end_ram, sub.end_ram);
            for (size_t l = 0; l < sc.schedule.block_kv_end.size() && l < sc.schedule.probe_kv_end.size(); ++l) {
              if (sc.schedule.probe_kv_end[l] >= 0.0) {
                sc.schedule.block_kv_end[l] = prefix + sc.schedule.probe_kv_end[l];
              }
            }
            for (size_t si = 0; si < sc.schedule.block_slot_free.size() && si < sc.schedule.probe_slot_free.size();
                 ++si) {
              if (sc.schedule.probe_slot_free[si] > 0.0) {
                sc.schedule.block_slot_free[si] =
                    std::max(sc.schedule.block_slot_free[si], prefix + sc.schedule.probe_slot_free[si]);
              }
            }
            if (!stream.ram_shared) {
              if (sc.schedule.block_ram_used.size() + sc.schedule.probe_ram_used.size() >
                  sc.schedule.block_ram_used.capacity()) {
                res.self_contained = false;
                return true;
              }
              for (const auto& iv : sc.schedule.probe_ram_used) {
                sc.schedule.block_ram_used.push_back({prefix + iv.start, prefix + iv.end, iv.rate});
              }
            }
          }
          sc.schedule.probe_kv_end.swap(sc.schedule.block_kv_end);
          sc.schedule.probe_slot_free.swap(sc.schedule.block_slot_free);
          if (!stream.ram_shared) sc.schedule.probe_ram_used.swap(sc.schedule.block_ram_used);
          res.ms = total_ms;
          res.noise_ms = total_noise;
          return true;
        };

        auto step_block = [&](size_t blk) -> bool {
          const size_t base_pi = pi + blk * period;
          for (size_t j = 0; j < period; ++j) {
            if (!step_single(base_pi + j)) return false;
            if (stream.watermark_breached) return true;
          }
          return true;
        };

        // Fixed stack for zero-alloc chronological divide-and-conquer over blocks [0, n_blocks - 1].
        std::pair<size_t, size_t> stack[64];
        int sp = 0;
        stack[sp++] = {0, n_blocks - 1};
        while (sp > 0) {
          const auto [a, b] = stack[--sp];
          if (b - a < 2 || !stream_ready_for_affine()) {
            for (size_t k = a; k <= b; ++k) {
              if (!step_block(k)) return out;
              if (stream.watermark_breached) break;
            }
            if (stream.watermark_breached) break;
            continue;
          }
          const size_t mid = a + (b - a) / 2;
          IsolatedPassProbe pa, pm, pb;
          if (!probe_block(a, &sc.schedule.affine_a, pa)) return out;
          if (!pa.self_contained) {
            for (size_t k = a; k <= b; ++k) {
              if (!step_block(k)) return out;
              if (stream.watermark_breached) break;
            }
            if (stream.watermark_breached) break;
            continue;
          }
          if (!probe_block(mid, &sc.schedule.affine_mid, pm)) return out;
          bool affine_ok = pm.self_contained && pm.argmax_hash == pa.argmax_hash &&
                           pm.has_estimates == pa.has_estimates && pm.all_proven == pa.all_proven &&
                           sc.schedule.affine_mid.size() == sc.schedule.affine_a.size();
          if (affine_ok) {
            if (!probe_block(b, &sc.schedule.affine_b, pb)) return out;
            affine_ok = pb.self_contained && pb.argmax_hash == pa.argmax_hash &&
                        pb.has_estimates == pa.has_estimates && pb.all_proven == pa.all_proven &&
                        sc.schedule.affine_b.size() == sc.schedule.affine_a.size();
          }
          size_t kink_split = mid;
          if (affine_ok) {
            const double frac = double(mid - a) / double(b - a);
            const double exp_ms = pa.ms + frac * (pb.ms - pa.ms);
            const double exp_noise = pa.noise_ms + frac * (pb.noise_ms - pa.noise_ms);
            if (std::fabs(pm.ms - exp_ms) > 1e-9 * std::max(1.0, std::max(pa.ms, pb.ms)) ||
                std::fabs(pm.noise_ms - exp_noise) > 1e-9 * std::max(1.0, std::max(pa.noise_ms, pb.noise_ms))) {
              affine_ok = false;
            }
          }
          if (affine_ok) {
            const double frac = double(mid - a) / double(b - a);
            const size_t ns = sc.schedule.affine_a.size();
            bool all_linear_w = true;
            size_t earliest_exit = b;
            for (size_t s = 0; s < ns; ++s) {
              const auto& sa = sc.schedule.affine_a[s];
              const auto& sm = sc.schedule.affine_mid[s];
              const auto& sb = sc.schedule.affine_b[s];
              if (sa.seg_tag != sm.seg_tag || sa.seg_tag != sb.seg_tag) {
                affine_ok = false;
                if (sa.seg_tag == 1 && sm.seg_tag != 1) earliest_exit = a;
                break;
              }
              const double exp_w = sa.work + frac * (sb.work - sa.work);
              const double w_tol = 1e-9 * std::max(1.0, std::max(sa.work, sb.work));
              if (std::fabs(sm.work - exp_w) > w_tol) {
                affine_ok = false;
                all_linear_w = false;
                break;
              }
              if (std::fabs(sb.work - sa.work) > w_tol) {
                // Non-constant stage work across [a, b]: require both endpoints inside
                // each other's continuous affine TimeSource segment (no point/kink inside).
                const double tol_a = 1e-12 * std::max(1.0, std::max(sa.work, sb.work));
                if (sb.work < sa.seg_w_lo - tol_a || sb.work > sa.seg_w_hi + tol_a ||
                    sa.work < sb.seg_w_lo - tol_a || sa.work > sb.seg_w_hi + tol_a) {
                  affine_ok = false;
                  if (all_linear_w && sb.work > sa.work && sa.seg_w_hi >= sa.work && sa.seg_w_hi < sb.work) {
                    const double steps = (sa.seg_w_hi - sa.work) * double(b - a) / (sb.work - sa.work);
                    const size_t k_exit = a + size_t(std::max(0.0, std::floor(steps)));
                    if (k_exit < earliest_exit) earliest_exit = k_exit;
                  }
                }
              }
            }
            if (!affine_ok && all_linear_w && earliest_exit >= a && earliest_exit < b) {
              kink_split = earliest_exit;
            }
          }
          if (affine_ok) {
            const double count = double(b - a + 1);
            streaming_schedule_advance_affine_run(stream, sc.schedule, 0.5 * count * (pa.ms + pb.ms),
                                                  0.5 * count * (pa.noise_ms + pb.noise_ms), pb);
          } else if (kink_split == a) {
            if (!step_block(a)) return out;
            if (stream.watermark_breached) break;
            if (a + 1 <= b) stack[sp++] = {a + 1, b};
          } else if (sp + 2 <= 64) {
            // Push right half first so left half executes first (chronological order).
            stack[sp++] = {kink_split + 1, b};
            stack[sp++] = {a, kink_split};
          } else {
            for (size_t k = a; k <= b; ++k) {
              if (!step_block(k)) return out;
              if (stream.watermark_breached) break;
            }
          }
        }
        if (stream.watermark_breached) break;
        pi += n_blocks * period;
      }
      if (!stream.watermark_breached) break;
      bool updated = false;
      for (int d = 0; d < 6; ++d) {
        if (!stream.breached_dev[d]) continue;
        const double b_start = stream.breach_start[d];
        const double b_bytes = std::max(0.0, stream.breach_bytes[d]);
        if (!forced_keep_dev[d]) {
          forced_keep_dev[d] = true;
          forced_prefix_start[d] = b_start;
          forced_prefix_need[d] = b_bytes;
          updated = true;
        } else {
          forced_prefix_start[d] = std::min(forced_prefix_start[d], b_start);
          forced_prefix_need[d] = std::max(forced_prefix_need[d] * 2.0, forced_prefix_need[d] + b_bytes);
          updated = true;
        }
      }
      if (!updated || attempt == 6) {
        for (int d = 0; d < 6; ++d) {
          forced_keep_dev[d] = true;
          forced_prefix_need[d] = 0.0;  // keep unpruned on final attempt so timeline is guaranteed exact
        }
      }
    }
    if (stream.watermark_breached) {
      out.missing = "streaming schedule: shared RAM timeline retry exhausted";
      return out;
    }
    PhasePrice priced = streaming_schedule_finish(stream);
    if (!priced.ok) {
      out.missing = priced.reason.empty() ? "unmeasured scope: pass has no price" : priced.reason;
      return out;
    }
    out.ok = true;
    out.ms = priced.ms;
    out.noise_ms = priced.noise_ms;
    out.proven = priced.all_proven && !priced.has_estimates && !any_estimate_routing && !any_estimate_access;
    if (!out.proven) {
      out.missing = std::string("unproven: all_proven=") + (priced.all_proven ? "1" : "0") +
                    " has_est=" + (priced.has_estimates ? "1" : "0") +
                    " est_routing=" + (any_estimate_routing ? "1" : "0") +
                    " est_access=" + (any_estimate_access ? "1" : "0");
    }
    if (bounds_out != nullptr) *bounds_out = std::move(priced.stage_time_bounds);
    return out;
  }

  if (block_override_matches && passes.size() > PassPricerScratch::kMaxWindowPasses) {
    std::string bname = "block";
    if (matched_block.sample) {
      if (matched_block.layer_index >= 0) {
        bname = matched_block.sample->timing_boundary + "(layer=" + std::to_string(matched_block.layer_index) + ")";
      } else {
        bname = matched_block.sample->timing_boundary.empty() ? std::string("pass")
                                                              : matched_block.sample->timing_boundary;
      }
    }
    out.missing = "unmeasured scope: whole-block measured override '" + bname +
                  "' exceeds bounded streaming pass window";
    return out;
  }

  if (sc.per_pass_work.size() < passes.size()) sc.per_pass_work.resize(passes.size());
  sc.chunks.clear();
  for (size_t pi = 0; pi < passes.size(); ++pi) {
    const PassShape& shape = passes[pi];
    if (!build_one_pass(shape, sc.per_pass_work[pi], /*strip_weight_uploads=*/false)) return out;
    sc.chunks.push_back(ChunkView{shape.context_pos, shape.context_pos + shape.rows, shape.rows,
                                  &sc.per_pass_work[pi], int(pi), shape.group_id});
  }
  PhasePrice priced =
      price_chunks(sc.chunks, plan, buffer_count_, filtered_speed_, series_index_, /*peaks=*/nullptr,
                   passes.front().phase, kUnitTag, kUnitTag, baked_->cpu_threads, /*diffs=*/nullptr, &time_,
                   &sc.schedule, /*collect_bounds=*/bounds_out != nullptr, precomputed_pkey);
  if (!priced.ok) {
    out.missing = priced.reason.empty() ? "unmeasured scope: pass has no price" : priced.reason;
    return out;
  }
  out.ok = true;
  out.ms = priced.ms;
  out.noise_ms = priced.noise_ms;
  out.proven = priced.all_proven && !priced.has_estimates && !any_estimate_routing && !any_estimate_access;
  if (!out.proven) {
    out.missing = std::string("unproven: all_proven=") + (priced.all_proven ? "1" : "0") +
                  " has_est=" + (priced.has_estimates ? "1" : "0") +
                  " est_routing=" + (any_estimate_routing ? "1" : "0") +
                  " est_access=" + (any_estimate_access ? "1" : "0");
  }
  if (bounds_out != nullptr) *bounds_out = std::move(priced.stage_time_bounds);
  return out;
}

PricedTime PassPricer::pass_time(const OffloadPlan& plan, const PassShape& shape,
                                 std::vector<StageTimeBound>* bounds_out, const QuotedCandidate* quote) const {
  return passes_time(plan, std::span<const PassShape>(&shape, 1), bounds_out, quote);
}

PassAffineProbe PassPricer::probe_single_pass_affine(
    const OffloadPlan& plan, const PassShape& shape, const QuotedCandidate* quote,
    PassPricerScratch& sc, std::span<const interfaces::LayerPlacementInput> precomputed_inputs,
    const std::string* precomputed_pkey) const {
  PassAffineProbe out;
  if (!residency_valid_) {
    out.fail_reason = residency_validation_err_.empty() ? "invalid expert residency" : residency_validation_err_;
    return out;
  }
  const int layers = baked_->layer_count();
  if (layers <= 0 || (!layer_work_ && !layer_work_into_)) {
    out.fail_reason = "unmeasured scope: no layer residency or layer work source";
    return out;
  }
  if (!(shape.rows > 0) || shape.context_pos < 0) {
    out.fail_reason = "unmeasured scope: invalid pass shape";
    return out;
  }
  const bool have_precomputed = (precomputed_inputs.size() == size_t(layers));
  if (!have_precomputed) {
    sc.local_inputs.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) sc.local_inputs[size_t(l)] = resolved_layer_input(plan, l, quote);
  }
  const interfaces::LayerPlacementInput* inputs =
      have_precomputed ? precomputed_inputs.data() : sc.local_inputs.data();
  if (sc.per_pass_work.empty()) sc.per_pass_work.resize(1);
  auto& work = sc.per_pass_work[0];
  if (work.size() < size_t(layers)) work.resize(size_t(layers));
  if (layer_work_into_) {
    for (int l = 0; l < layers; ++l) {
      for (auto& st : work[size_t(l)].stages) sc.stage_pool.push_back(std::move(st));
      work[size_t(l)].stages.clear();
    }
  }
  const bool use_scalar_experts =
      std::all_of(baked_->layer_static.begin(), baked_->layer_static.end(),
                  [](const LayerStatic& s) { return s.experts <= 0; }) ||
      (!baked_->layer_static.empty());
  if (sc.scalar_routing.size() < size_t(layers)) sc.scalar_routing.resize(size_t(layers));
  if (sc.routing.rows_per_expert.size() < size_t(layers)) sc.routing.rows_per_expert.resize(size_t(layers));
  bool any_est_routing = false;
  bool any_est_access = false;
  for (int l = 0; l < layers; ++l) {
    const auto& input = inputs[l];
    const LayerStatic st =
        (l >= 0 && size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
    const int experts = std::max(0, st.experts);
    sc.work_input.layer_index = l;
    sc.work_input.kind = st.kind;
    set_output_shape(sc.work_input.shape, shape, shape.emit_head);
    sc.work_input.placement = input;
    sc.work_input.shape.rows = shape.rows;
    sc.work_input.shape.context_pos = shape.context_pos;
    sc.work_input.shape.rows_per_pass = plan.rows_per_pass;
    sc.work_input.shape.cpu_threads = baked_->cpu_threads;
    sc.work_input.shape.weight_dtype = dtypes_.weight;
    sc.work_input.shape.compute_dtype = dtypes_.compute;
    sc.work_input.shape.kv_dtype = dtypes_.kv;
    if (!copy_fused_requests(*baked_, l, shape, sc.work_input.shape, input.host_kv_copy_bytes_per_pos,
                             &out.fail_reason)) {
      return out;
    }
    if (experts > 0) {
      const int resident = int(input.gpu_experts.size());
      const ExpertTouch touch = touch_.expert_touch(l, resident, shape.rows);
      if (touch.distinct < 0) {
        out.fail_reason = "unmeasured scope: negative expert touch";
        return out;
      }
      const auto counted = (touch.kind == ExpertTouchKind::measured_mean) ? interfaces::BytesCountedBy::measurement
                                                                          : interfaces::BytesCountedBy::bound;
      if (use_scalar_experts) {
        sc.scalar_routing[size_t(l)] = scalar_expert_summary(experts, st.top_k, shape.rows, resident, touch);
        sc.work_input.expert_rows = nullptr;
        sc.work_input.scalar_experts = sc.scalar_routing[size_t(l)];
      } else {
        sc.routing.rows_per_expert[size_t(l)] = bound_rows_per_expert(
            experts, st.top_k, shape.rows, input.gpu_experts, input.cold_expert_indices, touch);
        sc.routing.counted_by = counted;
        sc.work_input.expert_rows = &sc.routing;
        sc.work_input.scalar_experts = std::nullopt;
      }
    } else {
      sc.work_input.expert_rows = nullptr;
      sc.work_input.scalar_experts = std::nullopt;
    }
    interfaces::LayerWork& dst = work[size_t(l)];
    if (!invoke_layer_work(layer_work_into_, layer_work_, l, sc.work_input, dst,
                           layer_work_into_ ? &sc.stage_pool : nullptr, &out.fail_reason)) {
      return out;
    }
    if (dst.access_pattern_counted_by == interfaces::BytesCountedBy::estimate &&
        !input.measured_gpu_pcie_kv_positions && !input.measured_cpu_positions &&
        input.cpu_kv_begin == input.cpu_kv_end) {
      sc.work_input.placement.measured_cpu_positions = 0.0;
      sc.work_input.placement.measured_gpu_pcie_kv_positions = qsa_physical_host_kv_bound(sc.work_input, dst);
      if (layer_work_into_) {
        for (auto& s : dst.stages) sc.stage_pool.push_back(std::move(s));
        dst.stages.clear();
      }
      if (!invoke_layer_work(layer_work_into_, layer_work_, l, sc.work_input, dst,
                             layer_work_into_ ? &sc.stage_pool : nullptr, &out.fail_reason)) {
        return out;
      }
    }
    if (dst.routing_counted_by == interfaces::BytesCountedBy::estimate) any_est_routing = true;
    if (dst.access_pattern_counted_by == interfaces::BytesCountedBy::estimate) any_est_access = true;
  }
  if (work.size() > size_t(layers)) work.resize(size_t(layers));
  const ChunkView cv{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &work, 0, shape.group_id};
  out = schedule_probe_single_pass_affine(cv, plan, buffer_count_, filtered_speed_, series_index_, shape.phase,
                                          baked_->cpu_threads, &time_, sc.schedule, precomputed_pkey);
  if (any_est_routing || any_est_access) {
    out.has_estimates = true;
    out.all_proven = false;
    out.affine_eligible = false;  // Section 5: QSA group-union estimate never gives affine pieces
  }
  return out;
}

std::vector<SeriesBreakpoint> PassPricer::breakpoints() const {
  std::vector<SeriesBreakpoint> out;
  for (const auto& ls : series_index_) {
    if (ls.varies == MeasurementSeries::Varies::bytes) continue;
    SeriesBreakpoint bp;
    bp.is_rows = (ls.varies == MeasurementSeries::Varies::rows);
    bp.fixed_rows = ls.fixed_rows;
    bp.fixed_context_pos = ls.fixed_context_pos;
    bp.rows_interpolable = ls.rows_interpolable;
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
    if (ls.dims.weight_storage_block >= 0)
      st.scope += "/block=" + std::to_string(ls.dims.weight_storage_block);
    st.axis = ls.varies == MeasurementSeries::Varies::rows
                  ? "rows"
                  : (ls.varies == MeasurementSeries::Varies::context_length ? "context_length" : "bytes");
    for (const auto& p : ls.points) {
      const double work = ls.varies == MeasurementSeries::Varies::bytes ? (p.bytes > 0 ? p.bytes : p.work) : p.work;
      st.points.push_back(SeriesTraceEntry::Point{work, p.min_ms, p.max_ms, p.sample_count, p.sm_clock_mhz});
    }
    out.push_back(std::move(st));
  }
  return out;
}

}  // namespace flyx::plan
