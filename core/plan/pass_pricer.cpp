// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass pricer (2D offload): definitions. See pass_pricer.h.
#include "core/plan/pass_pricer.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "core/plan/layer_inputs.h"
#include "core/plan/memory_table.h"
#include "core/plan/stage_schedule.h"

namespace flyx::plan {

namespace {

void overlay_l2_layer_bytes(const OffloadPlan& plan, const BakedState& baked, int layer,
                            const PlanTrafficOverlay* quote, interfaces::LayerPlacementInput* in) {
  if (!in) return;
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
                size_t(layer) < plan.layers.size() ? !plan.layers[size_t(layer)].dense_on_device
                                                   : !baked.residency_for(layer).dense_on_device;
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
    if (!in->stream_weights) return;
  } else {
    if (!in->stream_weights) return;
    const int plan_exp = (layer >= 0 && size_t(layer) < plan.layers.size())
                             ? plan.layers[size_t(layer)].resident_experts
                             : 0;
    for (const auto& q : baked.layer_upload_quotes) {
      if (q.resident_experts == plan_exp && q.layer == layer) {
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
  const bool layer_dense = (layer >= 0 && size_t(layer) < plan.layers.size())
                               ? plan.layers[size_t(layer)].dense_on_device
                               : baked.residency_for(layer).dense_on_device;
  if (layer_dense && st.experts > 0) {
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
    const auto kv = shape.session_kv.get(req.session);
    const uint64_t layout = kv.layout_index.value_or(req.session);
    const std::optional<int> dev_pos = baked.session_kv_device_positions(layout, layer);
    if (!dev_pos.has_value()) {
      if (err) {
        *err = "unknown session " + std::to_string(req.session) + " KV layout for layer " + std::to_string(layer);
      }
      return false;
    }
    const bool mirror = baked.session_kv_mirrors_to_host(layout, layer);
    double copy_bpp = baked.session_kv_host_copy_width(layout, layer);
    if (!(copy_bpp > 0.0) && overlay_copy_bpp > 0.0) {
      copy_bpp = overlay_copy_bpp;
    }
    if (!(copy_bpp > 0.0) && layer >= 0 && size_t(layer) < baked.layer_static.size()) {
      copy_bpp = baked.layer_static[size_t(layer)].host_kv_copy_bytes_per_pos;
    }
    dst.fused_requests[size_t(i)] = {kv.filled, req.rows, *dev_pos, mirror, copy_bpp};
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

bool stage_fields_identical(const interfaces::WorkStage& sa, const interfaces::WorkStage& sb) {
  return sa.stage_id == sb.stage_id && sa.kernel == sb.kernel && sa.device == sb.device &&
         sa.precision == sb.precision && sa.pinned_host == sb.pinned_host &&
         sa.reads_prior_pass_kv == sb.reads_prior_pass_kv &&
         sa.writes_kv_for_next_pass == sb.writes_kv_for_next_pass &&
         sa.waits_for_weight_buffer == sb.waits_for_weight_buffer &&
         sa.releases_weight_buffer == sb.releases_weight_buffer &&
         sa.waits_for_prev_layer_gpu == sb.waits_for_prev_layer_gpu &&
         sa.weight_buffer_slot == sb.weight_buffer_slot && sa.needs_host_bounce == sb.needs_host_bounce &&
         sa.waits_for_copy_slot == sb.waits_for_copy_slot && sa.copy_ring_slot == sb.copy_ring_slot &&
         sa.releases_copy_slot == sb.releases_copy_slot &&
         sa.copy_slot_release_mask == sb.copy_slot_release_mask &&
         sa.is_head_last_only == sb.is_head_last_only && sa.measurement_rows == sb.measurement_rows &&
         sa.is_expert_hold_upload == sb.is_expert_hold_upload && sa.expert_hold_slot == sb.expert_hold_slot &&
         sa.releases_expert_hold == sb.releases_expert_hold &&
         sa.expert_hold_release_mask == sb.expert_hold_release_mask &&
         sa.stable_merge_order == sb.stable_merge_order &&
         sa.is_weight_upload_group == sb.is_weight_upload_group &&
         sa.needs_copy_start == sb.needs_copy_start && sa.needs_sync == sb.needs_sync &&
         sa.depends_on == sb.depends_on && sa.dims == sb.dims && sa.work_axis == sb.work_axis &&
         std::fabs(sa.bytes - sb.bytes) <= 1e-9 && std::fabs(sa.flops - sb.flops) <= 1e-9;
}

bool layer_work_identical(const interfaces::LayerWork& a, const interfaces::LayerWork& b) {
  if (a.valid != b.valid || a.routing_counted_by != b.routing_counted_by ||
      a.access_pattern_counted_by != b.access_pattern_counted_by ||
      a.gpu_pcie_kv_counted_by != b.gpu_pcie_kv_counted_by ||
      a.cpu_ram_kv_counted_by != b.cpu_ram_kv_counted_by ||
      a.stages.size() != b.stages.size()) {
    return false;
  }
  if (std::fabs(a.gpu_attention_pairs - b.gpu_attention_pairs) > 1e-9 ||
      std::fabs(a.cpu_attention_pairs - b.cpu_attention_pairs) > 1e-9 ||
      std::fabs(a.kv_writeback_bytes - b.kv_writeback_bytes) > 1e-9 ||
      std::fabs(a.kv_writeback_host_bytes - b.kv_writeback_host_bytes) > 1e-9) {
    return false;
  }
  for (size_t i = 0; i < a.stages.size(); ++i) {
    if (!stage_fields_identical(a.stages[i], b.stages[i])) return false;
  }
  return true;
}

void copy_stage_preserving_pool(const interfaces::WorkStage& src, interfaces::WorkStage& dst) {
  dst.stage_id.assign(src.stage_id);
  dst.kernel.assign(src.kernel);
  dst.device = src.device;
  dst.precision = src.precision;
  dst.bytes = src.bytes;
  dst.flops = src.flops;
  dst.pinned_host = src.pinned_host;
  dst.needs_copy_start = src.needs_copy_start;
  dst.needs_sync = src.needs_sync;
  dst.waits_for_weight_buffer = src.waits_for_weight_buffer;
  dst.releases_weight_buffer = src.releases_weight_buffer;
  dst.waits_for_prev_layer_gpu = src.waits_for_prev_layer_gpu;
  dst.weight_buffer_slot = src.weight_buffer_slot;
  dst.waits_for_copy_slot = src.waits_for_copy_slot;
  dst.copy_ring_slot = src.copy_ring_slot;
  dst.releases_copy_slot = src.releases_copy_slot;
  dst.copy_slot_release_mask = src.copy_slot_release_mask;
  dst.needs_host_bounce = src.needs_host_bounce;
  dst.is_head_last_only = src.is_head_last_only;
  dst.measurement_rows = src.measurement_rows;
  dst.is_expert_hold_upload = src.is_expert_hold_upload;
  dst.expert_hold_slot = src.expert_hold_slot;
  dst.releases_expert_hold = src.releases_expert_hold;
  dst.expert_hold_release_mask = src.expert_hold_release_mask;
  dst.stable_merge_order = src.stable_merge_order;
  dst.is_weight_upload_group = src.is_weight_upload_group;
  dst.reads_prior_pass_kv = src.reads_prior_pass_kv;
  dst.writes_kv_for_next_pass = src.writes_kv_for_next_pass;
  dst.cpu_items.assign(src.cpu_items.begin(), src.cpu_items.end());
  dst.depends_on.assign(src.depends_on.begin(), src.depends_on.end());
  dst.dims = src.dims;
  dst.work_axis = src.work_axis;
}

void copy_layer_work_into(const interfaces::LayerWork& src, interfaces::LayerWork& dst,
                          std::vector<interfaces::WorkStage>& stage_pool) {
  for (auto& st : dst.stages) stage_pool.push_back(std::move(st));
  dst.stages.clear();
  dst.routing_counted_by = src.routing_counted_by;
  dst.access_pattern_counted_by = src.access_pattern_counted_by;
  dst.gpu_pcie_kv_counted_by = src.gpu_pcie_kv_counted_by;
  dst.cpu_ram_kv_counted_by = src.cpu_ram_kv_counted_by;
  dst.gpu_pcie_kv_bytes = src.gpu_pcie_kv_bytes;
  dst.cpu_ram_kv_bytes = src.cpu_ram_kv_bytes;
  dst.gpu_attention_pairs = src.gpu_attention_pairs;
  dst.cpu_attention_pairs = src.cpu_attention_pairs;
  dst.kv_writeback_bytes = src.kv_writeback_bytes;
  dst.kv_writeback_host_bytes = src.kv_writeback_host_bytes;
  dst.rows_per_expert.assign(src.rows_per_expert.begin(), src.rows_per_expert.end());
  dst.valid = src.valid;
  dst.error = src.error;
  for (const auto& st : src.stages) {
    if (!stage_pool.empty()) {
      size_t pick = stage_pool.size() - 1;
      const bool want_cpu = (st.device == interfaces::WorkStage::Device::cpu);
      if (want_cpu != (stage_pool[pick].cpu_items.capacity() > 0)) {
        for (size_t i = stage_pool.size(); i-- > 0;) {
          if ((stage_pool[i].cpu_items.capacity() > 0) == want_cpu) {
            pick = i;
            break;
          }
        }
        if (pick != stage_pool.size() - 1) std::swap(stage_pool[pick], stage_pool.back());
      }
      dst.stages.push_back(std::move(stage_pool.back()));
      stage_pool.pop_back();
    } else {
      dst.stages.emplace_back();
    }
    copy_stage_preserving_pool(st, dst.stages.back());
  }
}

bool stage_is_serial_gpu(const interfaces::WorkStage& s) noexcept {
  return s.device == interfaces::WorkStage::Device::gpu && !s.waits_for_weight_buffer &&
         !s.releases_weight_buffer && !s.is_expert_hold_upload && !s.releases_expert_hold &&
         !s.needs_host_bounce && !s.needs_sync;
}

double sum_int_range64_pp(int64_t lo, int64_t hi) noexcept {
  if (hi < lo) return 0.0;
  const int64_t n = hi - lo + 1;
  return 0.5 * double(n) * double(lo + hi);
}

double accum_gqa_pairs_gpu_pp(int64_t p, int64_t r, int64_t sw) noexcept {
  if (r <= 0) return 0.0;
  const int64_t A = p + 1;
  const int64_t B = p + r;
  if (sw <= 0 || B <= sw) return sum_int_range64_pp(A, B);
  if (A >= sw) return double(r) * double(sw);
  return sum_int_range64_pp(A, sw - 1) + double(B - sw + 1) * double(sw);
}

}  // namespace

const char* PassPricer::implementation_name() { return "layer_work_plus_stage_schedule_plus_l1_bounds"; }

StageBound PassPricer::resident_decode_graph_time(const OffloadPlan& plan, int context_pos,
                                                  const PlanTrafficOverlay* quote,
                                                  std::span<const interfaces::LayerPlacementInput> inputs) const {
  if (!baked_->resident_decode_graph || time_.kind() != BatchKind::single || context_pos < 0 ||
      plan_max_resident_experts(plan) != 0 || plan.order != interfaces::PrefillOrder::pass_by_pass)
    return {};
  if (quote && std::any_of(quote->independent_transfers.begin(), quote->independent_transfers.end(), [](const auto& t) {
                  return t.applies && t.bytes > 0 && t.phase == MemoryNeeded::CandidateQuote::Phase::decode;
                }))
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
  const double axis = double(context_pos) + 1;
  if (resident_decode_graph_bucket_ >= 0) {
    return time_.stage_ms_by_bucket_index(resident_decode_graph_bucket_, resident_decode_graph_stage_, axis,
                                          baked_->resident_decode_graph->scope.cpu_threads, 1, context_pos,
                                          context_pos, /*collect_basis=*/false);
  }
  return time_.stage_ms(baked_->resident_decode_graph->scope, axis, 1, context_pos, /*collect_basis=*/false);
}

void PassPricer::refresh_resident_decode_graph_cache() {
  resident_decode_graph_stage_ = {};
  resident_decode_graph_bucket_ = -1;
  if (!baked_ || !baked_->resident_decode_graph || time_.kind() != BatchKind::single) return;
  const auto& scope = baked_->resident_decode_graph->scope;
  resident_decode_graph_stage_.device = scope.device;
  resident_decode_graph_stage_.precision = scope.precision;
  resident_decode_graph_stage_.kernel = scope.kernel;
  resident_decode_graph_stage_.dims = scope.dims;
  resident_decode_graph_bucket_ = time_.resolve_stage_bucket_index(resident_decode_graph_stage_, scope.cpu_threads);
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
  context_breakpoints_.clear();
  for (const auto& ls : series_index_) {
    if (ls.varies != MeasurementSeries::Varies::context_length) continue;
    for (const auto& p : ls.points) context_breakpoints_.push_back(p.context_length);
  }
  std::sort(context_breakpoints_.begin(), context_breakpoints_.end());
  context_breakpoints_.erase(std::unique(context_breakpoints_.begin(), context_breakpoints_.end()),
                             context_breakpoints_.end());
  for (size_t l = 0; l < baked.layer_static.size(); ++l) {
    touch_.set_layer(int(l), baked.layer_static[l].experts, baked.layer_static[l].top_k);
  }
  refresh_resident_decode_graph_cache();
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
      resident_decode_graph_stage_(o.resident_decode_graph_stage_),
      resident_decode_graph_bucket_(o.resident_decode_graph_bucket_),
      series_index_(o.series_index_),
      context_breakpoints_(o.context_breakpoints_),
      layer_work_(o.layer_work_),
      layer_work_into_(o.layer_work_into_),
      branch_points_fn_(o.branch_points_fn_),
      stage_kernels_(o.stage_kernels_),
      touch_(o.touch_),
      rfetch_(o.rfetch_),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_),
      residency_valid_(o.residency_valid_),
      residency_validation_err_(o.residency_validation_err_) {}

PassPricer& PassPricer::operator=(const PassPricer& o) {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = o.filtered_speed_;
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  resident_decode_graph_stage_ = o.resident_decode_graph_stage_;
  resident_decode_graph_bucket_ = o.resident_decode_graph_bucket_;
  series_index_ = o.series_index_;
  context_breakpoints_ = o.context_breakpoints_;
  layer_work_ = o.layer_work_;
  layer_work_into_ = o.layer_work_into_;
  branch_points_fn_ = o.branch_points_fn_;
  stage_kernels_ = o.stage_kernels_;
  touch_ = o.touch_;
  rfetch_ = o.rfetch_;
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
      resident_decode_graph_stage_(std::move(o.resident_decode_graph_stage_)),
      resident_decode_graph_bucket_(o.resident_decode_graph_bucket_),
      series_index_(std::move(o.series_index_)),
      context_breakpoints_(std::move(o.context_breakpoints_)),
      layer_work_(std::move(o.layer_work_)),
      layer_work_into_(std::move(o.layer_work_into_)),
      branch_points_fn_(std::move(o.branch_points_fn_)),
      stage_kernels_(std::move(o.stage_kernels_)),
      touch_(std::move(o.touch_)),
      rfetch_(std::move(o.rfetch_)),
      buffer_count_(o.buffer_count_),
      dtypes_(o.dtypes_),
      residency_valid_(o.residency_valid_),
      residency_validation_err_(std::move(o.residency_validation_err_)) {}

PassPricer& PassPricer::operator=(PassPricer&& o) noexcept {
  if (this == &o) return *this;
  baked_ = o.baked_;
  filtered_speed_ = std::move(o.filtered_speed_);
  time_ = TimeSource(filtered_speed_, o.time_.kind());
  resident_decode_graph_stage_ = std::move(o.resident_decode_graph_stage_);
  resident_decode_graph_bucket_ = o.resident_decode_graph_bucket_;
  series_index_ = std::move(o.series_index_);
  context_breakpoints_ = std::move(o.context_breakpoints_);
  layer_work_ = std::move(o.layer_work_);
  layer_work_into_ = std::move(o.layer_work_into_);
  branch_points_fn_ = std::move(o.branch_points_fn_);
  stage_kernels_ = std::move(o.stage_kernels_);
  touch_ = std::move(o.touch_);
  rfetch_ = std::move(o.rfetch_);
  buffer_count_ = o.buffer_count_;
  dtypes_ = o.dtypes_;
  residency_valid_ = o.residency_valid_;
  residency_validation_err_ = std::move(o.residency_validation_err_);
  return *this;
}

void PassPricer::record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point) {
  touch_.record(layer, resident_experts, point);
}

void PassPricer::record_refine_fetch(int layer, const RefineFetchPoint& point) {
  rfetch_.record(layer, point);
}

interfaces::LayerPlacementInput PassPricer::resolved_layer_input(const OffloadPlan& plan, int layer,
                                                                 const PlanTrafficOverlay* quote) const {
  interfaces::LayerPlacementInput input = layer_inputs_for(plan, *baked_, layer);
  overlay_l2_layer_bytes(plan, *baked_, layer, quote, &input);
  return input;
}

void PassPricer::collect_branch_points(const OffloadPlan& plan, const PlanTrafficOverlay* quote, int rows_max,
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
                                        const PlanTrafficOverlay* quote,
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
    // Scenario B refinement fetch resolution (measured mean or bound).
    // Past the switch only (span_end > switch); exact-everywhere fetches
    // nothing. First-principles, never a tuned constant.
    if (in.placement.has_host_kv_copy) {
      int64_t span_end = int64_t(shape.context_pos) + int64_t(shape.rows);
      if (!shape.requests.empty()) {
        span_end = 0;
        for (const auto& rq : shape.requests) {
          if (rq.rows > 0) {
            span_end = std::max(span_end, shape.session_kv.get(rq.session).filled + int64_t(rq.rows));
          }
        }
      }
      const int64_t sw_pos = int64_t(std::max(0, in.placement.kv_full_precision_rows));
      if (span_end > sw_pos) {
        const double bound_pr = refine_selected_per_row(span_end, in.placement.refine_selection);
        if (bound_pr > 0.0 && shape.rows > 0) {
          const RefineFetch rf = rfetch_.fetch(l, shape.rows, bound_pr);
          if (rf.fetched_per_row >= 0.0) {
            in.placement.refine_fetch_per_row = rf.fetched_per_row;
            in.placement.refine_transfers_per_pass = std::max(1, int(std::llround(rf.transfers)));
          }
        }
      } else {
        in.placement.refine_fetch_per_row = 0.0;
      }
    }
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
                                   const PlanTrafficOverlay* quote,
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

bool PassPricer::build_cached_program_layout(const OffloadPlan& plan,
                                             std::span<const interfaces::LayerPlacementInput> inputs,
                                             const std::string& pkey,
                                             std::span<const interfaces::LayerWork> probe_lw_1,
                                             std::span<const interfaces::LayerWork> probe_lw_w,
                                             CachedProgramLayout& out, int probe_w) const {
  out = CachedProgramLayout{};
  if (!baked_ || !residency_valid_) return false;
  const int layers = baked_->layer_count();
  if (layers <= 0 || inputs.size() != size_t(layers) || probe_lw_1.size() != size_t(layers) ||
      probe_lw_w.size() != size_t(layers)) {
    return false;
  }
  out.n_layers = layers;
  out.has_any_measured_blocks = has_measured_blocks_for(pkey);
  out.layer_to_class.assign(size_t(layers), -1);
  const std::vector<int> touch_widths = touch_.measured_row_widths();
  const bool check_sessions = (time_.kind() == BatchKind::fused_decode && !baked_->session_kv_layouts.empty());

  auto layer_static_eq = [](const LayerStatic& a, const LayerStatic& b) {
    return a.experts == b.experts && a.top_k == b.top_k && a.stream_weight_bytes == b.stream_weight_bytes &&
           a.host_staging_bytes == b.host_staging_bytes && a.disk_read_bytes == b.disk_read_bytes &&
           a.has_head_last_only == b.has_head_last_only && a.kind == b.kind &&
           a.direct_weight_access == b.direct_weight_access &&
           a.shared_residency_layer == b.shared_residency_layer &&
           std::fabs(a.host_kv_copy_bytes_per_pos - b.host_kv_copy_bytes_per_pos) <= 1e-12;
  };
  auto sessions_eq = [&](int la, int lb) {
    if (!check_sessions) return true;
    for (size_t s = 0; s < baked_->session_kv_layouts.size(); ++s) {
      const auto& kv = baked_->session_kv_layouts[s];
      const int va = (size_t(la) < kv.size()) ? kv[size_t(la)] : 0;
      const int vb = (size_t(lb) < kv.size()) ? kv[size_t(lb)] : 0;
      if (va != vb) return false;
      if (s < baked_->session_kv_mirror_to_host.size()) {
        const auto& mv = baked_->session_kv_mirror_to_host[s];
        const bool ma = (size_t(la) < mv.size()) ? mv[size_t(la)] : false;
        const bool mb = (size_t(lb) < mv.size()) ? mv[size_t(lb)] : false;
        if (ma != mb) return false;
      }
      if (s < baked_->session_kv_host_copy_bytes_per_pos.size()) {
        const auto& cv = baked_->session_kv_host_copy_bytes_per_pos[s];
        const double ca = (size_t(la) < cv.size()) ? cv[size_t(la)] : 0.0;
        const double cb = (size_t(lb) < cv.size()) ? cv[size_t(lb)] : 0.0;
        if (std::fabs(ca - cb) > 1e-12) return false;
      }
    }
    return true;
  };

  for (int l = 0; l < layers; ++l) {
    if (!probe_lw_1[size_t(l)].valid || !probe_lw_w[size_t(l)].valid) return false;
    const LayerStatic st_l = (size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
    int matched = -1;
    for (size_t ci = 0; ci < out.classes.size(); ++ci) {
      const int rep = out.classes[ci].representative_layer;
      const LayerStatic st_r =
          (size_t(rep) < baked_->layer_static.size()) ? baked_->layer_static[size_t(rep)] : LayerStatic{};
      if (!layer_static_eq(st_l, st_r)) continue;
      if (!(inputs[size_t(l)] == inputs[size_t(rep)])) continue;
      if (!layer_work_identical(probe_lw_1[size_t(l)], probe_lw_1[size_t(rep)])) continue;
      if (!layer_work_identical(probe_lw_w[size_t(l)], probe_lw_w[size_t(rep)])) continue;
      if (!sessions_eq(l, rep)) continue;
      if (st_l.experts > 0 && !touch_widths.empty()) {
        const int res_cnt = int(inputs[size_t(l)].gpu_experts.size());
        bool touch_eq = true;
        for (int rw : touch_widths) {
          if (!(touch_.expert_touch(l, res_cnt, rw) == touch_.expert_touch(rep, res_cnt, rw))) {
            touch_eq = false;
            break;
          }
        }
        if (!touch_eq) continue;
      }
      matched = int(ci);
      break;
    }
    if (matched >= 0) {
      out.layer_to_class[size_t(l)] = matched;
      out.classes[size_t(matched)].layer_count += 1;
    } else {
      const int cid = int(out.classes.size());
      out.layer_to_class[size_t(l)] = cid;
      LayerClassGroup grp;
      grp.representative_layer = l;
      grp.layer_count = 1;
      grp.experts = std::max(0, st_l.experts);
      grp.top_k = st_l.top_k;
      const auto& in_rep = inputs[size_t(l)];
      const bool pass_boundary_layer = (st_l.kind != interfaces::LayerKind::transformer);
      bool ctx_inv = (time_.kind() == BatchKind::single) && !in_rep.stream_weights && !in_rep.write_kv_to_host &&
                     !in_rep.has_host_kv_copy && !in_rep.has_head_last_only &&
                     (in_rep.cpu_kv_begin == in_rep.cpu_kv_end) &&
                     (pass_boundary_layer ||
                      (!probe_lw_1[size_t(l)].stages.empty() && !probe_lw_w[size_t(l)].stages.empty()));
      auto check_stages_inv = [&](const interfaces::LayerWork& lw) {
        if (lw.routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.access_pattern_counted_by == interfaces::BytesCountedBy::estimate) {
          ctx_inv = false;
          return;
        }
        for (const auto& st : lw.stages) {
          if (!stage_is_serial_gpu(st) || st.reads_prior_pass_kv || st.writes_kv_for_next_pass ||
              st.is_head_last_only || st.dims.sliding_window > 0 || st.dims.qsa_keep > 0 ||
              st.work_axis == interfaces::WorkStage::WorkAxis::attention_work) {
            ctx_inv = false;
            return;
          }
        }
      };
      check_stages_inv(probe_lw_1[size_t(l)]);
      if (ctx_inv) check_stages_inv(probe_lw_w[size_t(l)]);
      grp.ctx_invariant = ctx_inv;
      if (!ctx_inv && probe_w > 0 && time_.kind() == BatchKind::single && in_rep.gpu_kv_positions > probe_w &&
          !in_rep.stream_weights && !in_rep.write_kv_to_host && !in_rep.has_host_kv_copy &&
          !in_rep.has_head_last_only && in_rep.cpu_kv_begin == in_rep.cpu_kv_end &&
          probe_lw_w[size_t(l)].cpu_attention_pairs == 0.0 && probe_lw_w[size_t(l)].gpu_attention_pairs > 0.0 &&
          probe_lw_w[size_t(l)].routing_counted_by != interfaces::BytesCountedBy::estimate &&
          probe_lw_w[size_t(l)].access_pattern_counted_by != interfaces::BytesCountedBy::estimate) {
        const auto& lw0 = probe_lw_w[size_t(l)];
        bool stages_ok = !lw0.stages.empty();
        for (const auto& st : lw0.stages) {
          if (!stage_is_serial_gpu(st) || st.is_head_last_only || st.dims.qsa_keep > 0) {
            stages_ok = false;
            break;
          }
        }
        if (stages_ok) {
          interfaces::LayerWorkInput hi_in;
          hi_in.layer_index = l;
          hi_in.kind = st_l.kind;
          hi_in.placement = in_rep;
          hi_in.stage_kernels_ref = stage_kernels_.empty() ? nullptr : &stage_kernels_;
          hi_in.shape.rows = probe_w;
          hi_in.shape.context_pos = in_rep.gpu_kv_positions - probe_w;
          hi_in.shape.rows_per_pass = plan.rows_per_pass;
          hi_in.shape.cpu_threads = baked_->cpu_threads;
          hi_in.shape.weight_dtype = dtypes_.weight;
          hi_in.shape.compute_dtype = dtypes_.compute;
          hi_in.shape.kv_dtype = dtypes_.kv;
          interfaces::LayerWork lw1;
          if (invoke_layer_work(layer_work_into_, layer_work_, l, hi_in, lw1, nullptr, nullptr) && lw1.valid &&
              lw1.stages.size() == lw0.stages.size() && lw1.cpu_attention_pairs == 0.0 &&
              lw1.gpu_attention_pairs > 0.0 &&
              lw1.routing_counted_by != interfaces::BytesCountedBy::estimate &&
              lw1.access_pattern_counted_by != interfaces::BytesCountedBy::estimate) {
            bool attn_affine = true;
            int attn_cnt = 0;
            for (size_t si = 0; si < lw0.stages.size(); ++si) {
              const auto& sa = lw0.stages[si];
              const auto& sb = lw1.stages[si];
              if (stage_fields_identical(sa, sb)) continue;
              if (sa.stage_id == "attn_gpu" && sb.stage_id == "attn_gpu" &&
                  sa.device == interfaces::WorkStage::Device::gpu && sb.device == sa.device &&
                  sa.kernel == sb.kernel && sa.precision == sb.precision && sa.dims == sb.dims &&
                  sa.depends_on == sb.depends_on &&
                  sa.work_axis == interfaces::WorkStage::WorkAxis::attention_work &&
                  sb.work_axis == interfaces::WorkStage::WorkAxis::attention_work &&
                  std::fabs(sa.bytes - sb.bytes) <= 1e-9 && sa.flops > 0.0 && sb.flops > 0.0) {
                const double fpp0 = sa.flops / lw0.gpu_attention_pairs;
                const double fpp1 = sb.flops / lw1.gpu_attention_pairs;
                if (std::fabs(fpp0 - fpp1) <= 1e-6 * std::max(1.0, fpp0)) {
                  ++attn_cnt;
                  continue;
                }
              }
              attn_affine = false;
              break;
            }
            if (attn_affine && attn_cnt == 1) {
              grp.ctx_attn_affine_only = true;
              grp.attn_dev_kv_positions = in_rep.gpu_kv_positions;
            }
          }
        }
      }
      auto record_buckets = [&](const interfaces::LayerWork& lw) {
        for (const auto& st : lw.stages) {
          if (st.kernel.empty() || grp.find_bucket_index(st) >= 0) continue;
          const int32_t b_idx = time_.resolve_stage_bucket_index(st, baked_->cpu_threads);
          if (b_idx >= 0) {
            CachedStageBucket csb;
            csb.bucket_index = b_idx;
            csb.device = st.device;
            csb.precision = st.precision;
            csb.kernel = st.kernel;
            csb.dims = st.dims;
            grp.resolved_buckets.push_back(std::move(csb));
          }
        }
      };
      record_buckets(probe_lw_1[size_t(l)]);
      record_buckets(probe_lw_w[size_t(l)]);
      out.classes.push_back(std::move(grp));
    }
  }
  out.valid = !out.classes.empty();
  return out.valid;
}

PricedTime PassPricer::passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                                   std::vector<StageTimeBound>* bounds_out, const PlanTrafficOverlay* quote,
                                   PassPricerScratch* scratch,
                                   std::span<const interfaces::LayerPlacementInput> precomputed_inputs,
                                   const std::string* precomputed_pkey,
                                   const CachedProgramLayout* cached_layout) const {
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

  auto build_layer_into = [&](const PassShape& shape, int l, interfaces::LayerWork& dst,
                              bool strip_weight_uploads) -> bool {
    const interfaces::LayerPlacementInput* input_ptr = &active_inputs[size_t(l)];
    const LayerStatic st =
        (l >= 0 && size_t(l) < baked_->layer_static.size()) ? baked_->layer_static[size_t(l)] : LayerStatic{};
    const int experts = std::max(0, st.experts);
    const bool reuse_routing = (shape.rows == last_routing_rows);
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
      sc.work_input.placement.refine_selection = input_ptr->refine_selection;
      sc.work_input.placement.copy_chunks = input_ptr->copy_chunks;
      sc.work_input.placement.copy_ring_slots = input_ptr->copy_ring_slots;
      sc.work_input.placement.copy_staged_ahead = input_ptr->copy_staged_ahead;
      sc.work_input.placement.kv_full_precision_rows = input_ptr->kv_full_precision_rows;
      sc.work_input.placement.refine_fetch_per_row = -1.0;
      sc.work_input.placement.refine_transfers_per_pass = 1;
      // Scenario B refinement fetch resolution (measured mean or bound):
      // shared selection at this pass's max read span, consulted per layer.
      if (input_ptr->has_host_kv_copy) {
        int64_t span_end = int64_t(shape.context_pos) + int64_t(shape.rows);
        if (shape.requests.size() > 0) {
          span_end = 0;
          for (const auto& rq : shape.requests) {
            if (rq.rows > 0) {
              span_end =
                  std::max(span_end, shape.session_kv.get(rq.session).filled + int64_t(rq.rows));
            }
          }
        } else if (shape.context_pos < 0) {
          span_end = int64_t(shape.rows);
        }
        const double bound_pr =
            refine_selected_per_row(span_end, input_ptr->refine_selection);
        if (span_end <= std::max(0, input_ptr->kv_full_precision_rows)) {
          sc.work_input.placement.refine_fetch_per_row = 0.0;
        } else if (bound_pr > 0.0 && shape.rows > 0) {
          const RefineFetch rf = rfetch_.fetch(l, shape.rows, bound_pr);
          if (rf.fetched_per_row >= 0.0) {
            sc.work_input.placement.refine_fetch_per_row = rf.fetched_per_row;
            sc.work_input.placement.refine_transfers_per_pass =
                std::max(1, int(std::llround(rf.transfers)));
          }
        }
      }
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
    return true;
  };

  const bool can_use_cached = (cached_layout != nullptr && cached_layout->valid && cached_layout->n_layers == layers &&
                               !cached_layout->classes.empty() && !cached_layout->has_any_measured_blocks);

  auto build_one_pass = [&](const PassShape& shape, std::vector<interfaces::LayerWork>& work,
                            bool strip_weight_uploads) -> bool {
    if (!(shape.rows > 0) || shape.context_pos < 0) {
      out.missing = "unmeasured scope: pass needs positive rows and non-negative context";
      return false;
    }
    if (work.size() < size_t(layers)) work.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      for (auto& st : work[size_t(l)].stages) sc.stage_pool.push_back(std::move(st));
      work[size_t(l)].stages.clear();
    }
    if (can_use_cached) {
      const size_t n_cls = cached_layout->classes.size();
      if (sc.class_work_scratch.size() < n_cls) sc.class_work_scratch.resize(n_cls);
      for (size_t c = 0; c < n_cls; ++c) {
        for (auto& st : sc.class_work_scratch[c].stages) sc.stage_pool.push_back(std::move(st));
        sc.class_work_scratch[c].stages.clear();
        if (!build_layer_into(shape, cached_layout->classes[c].representative_layer, sc.class_work_scratch[c],
                              strip_weight_uploads)) {
          return false;
        }
      }
      for (int l = 0; l < layers; ++l) {
        const int cid = cached_layout->layer_to_class[size_t(l)];
        copy_layer_work_into(sc.class_work_scratch[size_t(cid)], work[size_t(l)], sc.stage_pool);
      }
    } else {
      for (int l = 0; l < layers; ++l) {
        if (!build_layer_into(shape, l, work[size_t(l)], strip_weight_uploads)) return false;
      }
    }
    if (work.size() > size_t(layers)) work.resize(size_t(layers));
    last_routing_rows = shape.rows;
    return true;
  };

  // Fast class-cached single-pass evaluation for GPU-serial passes (evaluating each unique
  // mixed-precision class once, and skipping ctx-invariant classes on subsequent passes of
  // the same width/phase within PickScratch).
  if (passes.size() == 1 && bounds_out == nullptr && can_use_cached) {
    const PassShape& shape = passes[0];
    if (!(shape.rows > 0) || shape.context_pos < 0) {
      out.missing = "unmeasured scope: pass needs positive rows and non-negative context";
      return out;
    }
    const size_t n_cls = cached_layout->classes.size();
    if (sc.class_work_scratch.size() < n_cls) sc.class_work_scratch.resize(n_cls);
    PassPricerScratch::CtxInvariantSlot* matched_slot = nullptr;
    if (shape.requests.empty()) {
      for (auto& sl : sc.inv_slots) {
        if (sl.valid && sl.layout == cached_layout && sl.pricer == this && sl.rows == shape.rows &&
            sl.rows_per_pass == plan.rows_per_pass && sl.phase == shape.phase &&
            sl.emit_head == shape.emit_head && sl.all_logits == shape.all_logits) {
          matched_slot = &sl;
          sl.lru_stamp = ++sc.inv_lru_counter;
          break;
        }
      }
    }

    // Ultra-fast O(n_attn_classes) pure-GPU hit with zero layer_work calls & zero allocations.
    if (matched_slot && matched_slot->all_classes_cached &&
        shape.context_pos + shape.rows <= matched_slot->min_attn_dev_kv) {
      double total_ms = matched_slot->fixed_total_ms;
      double total_noise = matched_slot->fixed_total_noise;
      bool any_stage_est = matched_slot->any_est;
      const int match_rows = shape.rows;
      const int clo = shape.context_pos;
      const int chi = shape.context_pos + shape.rows;
      bool attn_fast_ok = true;
      for (size_t ti = 0; ti < matched_slot->used_terms; ++ti) {
        const auto& term = matched_slot->attn_terms[ti];
        const double pairs = accum_gqa_pairs_gpu_pp(shape.context_pos, shape.rows, term.sliding_window);
        const double axis = pairs * term.flops_per_pair;
        if (!(axis > 0.0)) continue;
        const int term_rows = term.tmpl_stage.measurement_rows > 0 ? term.tmpl_stage.measurement_rows : match_rows;
        const StageBound sb =
            time_.stage_ms_by_bucket_index(term.bucket_index, term.tmpl_stage, axis, baked_->cpu_threads,
                                           term_rows, clo, chi, false);
        if (!sb.ok || (axis > 0.0 && !(sb.ms > 0.0))) {
          attn_fast_ok = false;
          break;
        }
        if (sb.sample_count < 2) any_stage_est = true;
        for (int k = 0; k < term.layer_count; ++k) {
          total_ms += sb.ms;
          total_noise += sb.noise_ms;
        }
      }
      if (attn_fast_ok) {
        if (matched_slot->any_est_routing) any_estimate_routing = true;
        if (matched_slot->any_est_access) any_estimate_access = true;
        out.ok = true;
        out.ms = total_ms;
        out.noise_ms = total_noise;
        out.proven = !any_stage_est && !any_estimate_routing && !any_estimate_access;
        if (!out.proven) {
          out.missing = std::string("unproven: all_proven=1 has_est=") + (any_stage_est ? "1" : "0") +
                        " est_routing=" + (any_estimate_routing ? "1" : "0") +
                        " est_access=" + (any_estimate_access ? "1" : "0");
        }
        return out;
      }
    }

    const bool use_inv_hit = (matched_slot != nullptr);

    bool all_gpu_serial = true;
    auto check_cw_gpu_serial = [&](const interfaces::LayerWork& cw) -> bool {
      if (!cw.valid) return false;
      for (const auto& st : cw.stages) {
        if (!stage_is_serial_gpu(st)) return false;
        for (int dep : st.depends_on) {
          if (dep < 0 || size_t(dep) >= cw.stages.size()) return false;
        }
      }
      return true;
    };

    for (size_t c = 0; c < n_cls; ++c) {
      if (use_inv_hit && cached_layout->classes[c].ctx_invariant) continue;
      for (auto& st : sc.class_work_scratch[c].stages) sc.stage_pool.push_back(std::move(st));
      sc.class_work_scratch[c].stages.clear();
      if (!build_layer_into(shape, cached_layout->classes[c].representative_layer, sc.class_work_scratch[c],
                            /*strip_weight_uploads=*/false)) {
        return out;
      }
      if (!check_cw_gpu_serial(sc.class_work_scratch[c])) all_gpu_serial = false;
    }
    last_routing_rows = shape.rows;

    if (all_gpu_serial) {
      sc.class_ms_scratch.assign(n_cls, 0.0);
      sc.class_noise_scratch.assign(n_cls, 0.0);
      bool any_stage_est = use_inv_hit ? matched_slot->any_est : false;
      bool slot_fixed_any_est = false;
      double slot_attn_fixed_ms = 0.0;
      double slot_attn_fixed_noise = 0.0;
      bool slot_attn_fixed_est = false;
      const int match_rows = shape.rows;
      const int clo = shape.context_pos;
      const int chi = shape.context_pos + shape.rows;
      const bool build_slot = !use_inv_hit && shape.requests.empty();
      PassPricerScratch::CtxInvariantSlot* dst_slot = nullptr;
      if (build_slot) {
        dst_slot = &sc.inv_slots[0];
        for (size_t si = 0; si < PassPricerScratch::kMaxInvSlots; ++si) {
          if (!sc.inv_slots[si].valid) {
            dst_slot = &sc.inv_slots[si];
            break;
          }
          if (sc.inv_slots[si].lru_stamp < dst_slot->lru_stamp) dst_slot = &sc.inv_slots[si];
        }
        dst_slot->layout = cached_layout;
        dst_slot->pricer = this;
        dst_slot->rows = shape.rows;
        dst_slot->rows_per_pass = plan.rows_per_pass;
        dst_slot->phase = shape.phase;
        dst_slot->emit_head = shape.emit_head;
        dst_slot->all_logits = shape.all_logits;
        dst_slot->valid = false;
        dst_slot->all_classes_cached = true;
        dst_slot->any_est = false;
        dst_slot->any_est_routing = any_estimate_routing;
        dst_slot->any_est_access = any_estimate_access;
        dst_slot->fixed_total_ms = 0.0;
        dst_slot->fixed_total_noise = 0.0;
        dst_slot->min_attn_dev_kv = std::numeric_limits<int>::max();
        dst_slot->used_terms = 0;
        dst_slot->lru_stamp = ++sc.inv_lru_counter;
      }

      for (size_t c = 0; c < n_cls; ++c) {
        const auto& cls = cached_layout->classes[c];
        if (use_inv_hit && cls.ctx_invariant) continue;
        const auto& cw = sc.class_work_scratch[c];
        double c_ms = 0.0;
        double c_noise = 0.0;
        double c_non_attn_ms = 0.0;
        double c_non_attn_noise = 0.0;
        bool c_non_attn_est = false;
        bool c_added_attn_term = false;
        for (const auto& st : cw.stages) {
          const double w = stage_work(st);
          if (!(w > 0)) continue;
          int32_t b_idx = cls.find_bucket_index(st);
          if (b_idx < 0) b_idx = time_.resolve_stage_bucket_index(st, baked_->cpu_threads);
          const int st_match_rows = st.measurement_rows > 0 ? st.measurement_rows : match_rows;
          const StageBound sb =
              time_.stage_ms_by_bucket_index(b_idx, st, w, baked_->cpu_threads, st_match_rows, clo, chi, false);
          if (sb.ok) {
            if ((st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) && !(sb.ms > 0)) {
              out.missing = "physics contradiction: measured stage reports zero time for nonzero work (stage " +
                            st.stage_id + ", layer " + std::to_string(cls.representative_layer) + ")";
              return out;
            }
            const bool is_est = (sb.sample_count < 2);
            if (is_est) any_stage_est = true;
            c_ms += sb.ms;
            c_noise += sb.noise_ms;
            if (dst_slot && cls.ctx_attn_affine_only && st.stage_id == "attn_gpu" && cw.gpu_attention_pairs > 0.0 &&
                st.flops > 0.0 && b_idx >= 0 && dst_slot->used_terms < dst_slot->attn_terms.size()) {
              auto& term = dst_slot->attn_terms[dst_slot->used_terms++];
              term.class_idx = c;
              term.layer_count = cls.layer_count;
              term.dev_kv_positions = cls.attn_dev_kv_positions;
              term.sliding_window = st.dims.sliding_window;
              term.flops_per_pair = st.flops / cw.gpu_attention_pairs;
              term.bucket_index = b_idx;
              term.tmpl_stage.stage_id.assign(st.stage_id);
              term.tmpl_stage.kernel.assign(st.kernel);
              term.tmpl_stage.device = st.device;
              term.tmpl_stage.precision = st.precision;
              term.tmpl_stage.bytes = st.bytes;
              term.tmpl_stage.flops = st.flops;
              term.tmpl_stage.dims = st.dims;
              term.tmpl_stage.work_axis = st.work_axis;
              term.tmpl_stage.measurement_rows = st.measurement_rows;
              c_added_attn_term = true;
            } else {
              c_non_attn_ms += sb.ms;
              c_non_attn_noise += sb.noise_ms;
              if (is_est) c_non_attn_est = true;
            }
          } else if (st.stage_id == "kv_writeback" && st.kernel.empty() && !(st.flops > 0)) {
            // GPU KV writeback occurs inline inside the preceding mixer/attention write.
          } else {
            out.missing = "unmeasured scope: stage=" + st.stage_id + ", layer=" +
                          std::to_string(cls.representative_layer) + ", kernel=" +
                          (st.kernel.empty() ? "<empty>" : st.kernel);
            return out;
          }
        }
        sc.class_ms_scratch[c] = c_ms;
        sc.class_noise_scratch[c] = c_noise;
        if (dst_slot) {
          if (cls.ctx_invariant) {
            if (c_non_attn_est) slot_fixed_any_est = true;
            for (int k = 0; k < cls.layer_count; ++k) {
              dst_slot->fixed_total_ms += c_ms;
              dst_slot->fixed_total_noise += c_noise;
            }
          } else if (cls.ctx_attn_affine_only && c_added_attn_term &&
                     shape.context_pos + shape.rows <= cls.attn_dev_kv_positions && cw.cpu_attention_pairs == 0.0) {
            if (c_non_attn_est) slot_attn_fixed_est = true;
            dst_slot->min_attn_dev_kv = std::min(dst_slot->min_attn_dev_kv, cls.attn_dev_kv_positions);
            for (int k = 0; k < cls.layer_count; ++k) {
              slot_attn_fixed_ms += c_non_attn_ms;
              slot_attn_fixed_noise += c_non_attn_noise;
            }
          } else {
            dst_slot->all_classes_cached = false;
          }
        }
      }

      if (dst_slot) {
        if (dst_slot->all_classes_cached) {
          dst_slot->fixed_total_ms += slot_attn_fixed_ms;
          dst_slot->fixed_total_noise += slot_attn_fixed_noise;
          if (slot_attn_fixed_est) slot_fixed_any_est = true;
        }
        dst_slot->any_est = slot_fixed_any_est;
        dst_slot->valid = true;
      }

      double total_ms = use_inv_hit ? matched_slot->fixed_total_ms : 0.0;
      double total_noise = use_inv_hit ? matched_slot->fixed_total_noise : 0.0;
      for (size_t c = 0; c < n_cls; ++c) {
        const auto& cls = cached_layout->classes[c];
        if (use_inv_hit && cls.ctx_invariant) continue;
        for (int k = 0; k < cls.layer_count; ++k) {
          total_ms += sc.class_ms_scratch[c];
          total_noise += sc.class_noise_scratch[c];
        }
      }
      if (use_inv_hit) {
        if (matched_slot->any_est_routing) any_estimate_routing = true;
        if (matched_slot->any_est_access) any_estimate_access = true;
      }
      out.ok = true;
      out.ms = total_ms;
      out.noise_ms = total_noise;
      out.proven = !any_stage_est && !any_estimate_routing && !any_estimate_access;
      if (!out.proven) {
        out.missing = std::string("unproven: all_proven=1 has_est=") + (any_stage_est ? "1" : "0") +
                      " est_routing=" + (any_estimate_routing ? "1" : "0") +
                      " est_access=" + (any_estimate_access ? "1" : "0");
      }
      return out;
    }

    if (use_inv_hit) {
      for (size_t c = 0; c < n_cls; ++c) {
        if (!cached_layout->classes[c].ctx_invariant) continue;
        for (auto& st : sc.class_work_scratch[c].stages) sc.stage_pool.push_back(std::move(st));
        sc.class_work_scratch[c].stages.clear();
        if (!build_layer_into(shape, cached_layout->classes[c].representative_layer, sc.class_work_scratch[c],
                              /*strip_weight_uploads=*/false)) {
          return out;
        }
      }
    }

    // Mode B fallback: expand pre-built K class descriptors into per_pass_work[0] (0 extra layer_work calls).
    if (sc.per_pass_work.empty()) sc.per_pass_work.resize(1);
    auto& work0 = sc.per_pass_work[0];
    if (work0.size() < size_t(layers)) work0.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      const int cid = cached_layout->layer_to_class[size_t(l)];
      copy_layer_work_into(sc.class_work_scratch[size_t(cid)], work0[size_t(l)], sc.stage_pool);
    }
    if (work0.size() > size_t(layers)) work0.resize(size_t(layers));
    sc.chunks.clear();
    sc.chunks.push_back(ChunkView{shape.context_pos, shape.context_pos + shape.rows, shape.rows, &work0, 0,
                                  shape.group_id});
    static const std::string kUnitTagB = "unit";
    std::string local_pkey_b;
    const std::string& pkey_b = precomputed_pkey ? *precomputed_pkey : (local_pkey_b = make_placement_id(plan));
    PhasePrice priced_b =
        price_chunks(sc.chunks, plan, buffer_count_, filtered_speed_, series_index_, /*peaks=*/nullptr,
                     shape.phase, kUnitTagB, kUnitTagB, baked_->cpu_threads, /*diffs=*/nullptr, &time_,
                     &sc.schedule, /*collect_bounds=*/false, &pkey_b, /*collect_trace=*/false,
                     baked_->require_joint_h2d_d2h);
    if (!priced_b.ok) {
      out.missing = priced_b.reason.empty() ? "unmeasured scope: pass has no price" : priced_b.reason;
      return out;
    }
    out.ok = true;
    out.ms = priced_b.ms;
    out.noise_ms = priced_b.noise_ms;
    out.proven = priced_b.all_proven && !priced_b.has_estimates && !any_estimate_routing && !any_estimate_access;
    if (!out.proven) {
      out.missing = std::string("unproven: all_proven=") + (priced_b.all_proven ? "1" : "0") +
                    " has_est=" + (priced_b.has_estimates ? "1" : "0") +
                    " est_routing=" + (any_estimate_routing ? "1" : "0") +
                    " est_access=" + (any_estimate_access ? "1" : "0");
    }
    return out;
  }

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
                               forced_prefix_need, baked_->require_joint_h2d_d2h);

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
                   &sc.schedule, /*collect_bounds=*/bounds_out != nullptr, precomputed_pkey,
                   /*collect_trace=*/false, baked_->require_joint_h2d_d2h);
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
                                 std::vector<StageTimeBound>* bounds_out, const PlanTrafficOverlay* quote) const {
  return passes_time(plan, std::span<const PassShape>(&shape, 1), bounds_out, quote);
}

PassAffineProbe PassPricer::probe_single_pass_affine(
    const OffloadPlan& plan, const PassShape& shape, const PlanTrafficOverlay* quote,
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
    sc.work_input.stage_kernels_ref = stage_kernels_.empty() ? nullptr : &stage_kernels_;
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
