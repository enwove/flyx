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
                size_t(layer) < baked.residency.size() ? !baked.residency[size_t(layer)].dense_on_device : true;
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
  const int n_res = int(baked.residency.size());
  const LayerResidency res = (layer >= 0 && layer < n_res) ? baked.residency[size_t(layer)] : LayerResidency{};
  if (res.dense_on_device && st.experts > 0) {
    in->weight_upload_bytes = 0.0;
  }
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

}  // namespace

const char* PassPricer::implementation_name() { return "layer_work_plus_stage_schedule_plus_l1_bounds"; }

void PassPricer::init_from(const BakedState& baked, const SpeedTable& speed, BatchKind kind) {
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
      dtypes_(o.dtypes_) {}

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
      dtypes_(o.dtypes_) {}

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
  const int layers = int(baked_->residency.size());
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
  const int layers = int(baked_->residency.size());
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
    if (layer_work_into_) {
      if (!layer_work_into_(l, in, out_layers[size_t(l)], stage_pool) || !out_layers[size_t(l)].valid) return false;
    } else {
      auto lw = layer_work_(l, in);
      if (!lw || !lw->valid) return false;
      out_layers[size_t(l)] = std::move(*lw);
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
    if (!build_single_pass_work(plan, passes[pi], quote, out[pi], nullptr, err)) return false;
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
  const int layers = int(baked_->residency.size());
  if (layers <= 0) {
    out.missing = "unmeasured scope: baked state holds no layer residency";
    return out;
  }
  if (!layer_work_ && !layer_work_into_) {
    out.missing = "unmeasured scope: no layer work source for layer work";
    return out;
  }

  PassPricerScratch local_scratch;
  PassPricerScratch& sc = scratch ? *scratch : local_scratch;
  if (sc.routing.rows_per_expert.size() < size_t(layers)) sc.routing.rows_per_expert.resize(size_t(layers));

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
      const interfaces::LayerPlacementInput* input_ptr = nullptr;
      if (size_t(l) < precomputed_inputs.size()) {
        input_ptr = &precomputed_inputs[size_t(l)];
      } else {
        sc.work_input.placement = resolved_layer_input(plan, l, quote);
        input_ptr = &sc.work_input.placement;
      }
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
        bound_rows_per_expert_into(experts, st.top_k, shape.rows, input_ptr->gpu_experts,
                                   input_ptr->cold_expert_indices, touch, sc.routing.rows_per_expert[size_t(l)]);
        sc.routing.counted_by = (touch.kind == ExpertTouchKind::measured_mean) ? interfaces::BytesCountedBy::measurement
                                                                               : interfaces::BytesCountedBy::bound;
      }
      // Reuse sc.work_input to avoid copying LayerPlacementInput vectors when possible.
      sc.work_input.layer_index = l;
      if (input_ptr != &sc.work_input.placement) {
        sc.work_input.placement.gpu_kv_positions = input_ptr->gpu_kv_positions;
        sc.work_input.placement.cpu_kv_begin = input_ptr->cpu_kv_begin;
        sc.work_input.placement.cpu_kv_end = input_ptr->cpu_kv_end;
        sc.work_input.placement.write_kv_to_host = input_ptr->write_kv_to_host;
        sc.work_input.placement.kv_bytes_per_pos = input_ptr->kv_bytes_per_pos;
        sc.work_input.placement.has_host_kv_copy = input_ptr->has_host_kv_copy;
        sc.work_input.placement.host_kv_copy_bytes_per_pos = input_ptr->host_kv_copy_bytes_per_pos;
        sc.work_input.placement.gpu_experts.assign(input_ptr->gpu_experts.begin(), input_ptr->gpu_experts.end());
        sc.work_input.placement.cold_expert_indices.assign(input_ptr->cold_expert_indices.begin(),
                                                           input_ptr->cold_expert_indices.end());
        sc.work_input.placement.cold_path = input_ptr->cold_path;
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
      sc.work_input.expert_rows = (experts > 0) ? &sc.routing : nullptr;

      interfaces::LayerWork& dst = work[size_t(l)];
      if (layer_work_into_) {
        if (!layer_work_into_(l, sc.work_input, dst, &sc.stage_pool)) {
          out.missing = "unmeasured scope: no layer work for layer " + std::to_string(l);
          return false;
        }
      } else {
        auto lw = layer_work_(l, sc.work_input);
        if (!lw) {
          out.missing = "unmeasured scope: no layer work for layer " + std::to_string(l);
          return false;
        }
        dst = std::move(*lw);
      }
      if (!dst.valid) {
        out.missing = "unmeasured scope: invalid layer work for layer " + std::to_string(l) + ": " + dst.error;
        return false;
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

  // Exact O(n_layers) continuous-timeline streaming scheduler for all
  // multi-pass launches when no whole-block override matches this candidate:
  // preserves every resource clock, weight-buffer pool slot, vertical
  // upload-group completion, coalesced shared-RAM step function, and all
  // cross-pass KV producers identically to the full multi-pass DAG. If a newly
  // debuting channel ever enters a pruned RAM gap, restarts cleanly with exact
  // prefix-demand retention for that channel (bounded retries, zero reallocation).
  if (passes.size() > 1 && !block_override_matches) {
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
      for (size_t pi = 0; pi < passes.size(); ++pi) {
        const PassShape& shape = passes[pi];
        if (!build_one_pass(shape, sc.per_pass_work[0], /*strip_weight_uploads=*/false)) return out;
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
          return out;
        }
        if (stream.watermark_breached) break;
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
    out.proven = priced.all_proven && !priced.has_estimates && !any_estimate_routing && !any_estimate_access;
    if (bounds_out != nullptr) *bounds_out = std::move(priced.stage_time_bounds);
    return out;
  }

  if (passes.size() > PassPricerScratch::kMaxWindowPasses) {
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
    sc.chunks.push_back(
        ChunkView{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &sc.per_pass_work[pi], int(pi)});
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
  out.proven = priced.all_proven && !priced.has_estimates && !any_estimate_routing && !any_estimate_access;
  if (bounds_out != nullptr) *bounds_out = std::move(priced.stage_time_bounds);
  return out;
}

PricedTime PassPricer::pass_time(const OffloadPlan& plan, const PassShape& shape,
                                 std::vector<StageTimeBound>* bounds_out, const QuotedCandidate* quote) const {
  return passes_time(plan, std::span<const PassShape>(&shape, 1), bounds_out, quote);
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
