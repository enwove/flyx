// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/startup_measurement.h"
#include "core/exec/backend_abilities_adapter.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include "core/interfaces/atomic_file.h"
#include "core/interfaces/startup_probe.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/time_source.h"
#include "nlohmann/json.hpp"

namespace flyx::exec {
namespace {

constexpr size_t kMaxStartupCacheBytes = 16u << 20;
constexpr double kMaxStartupBudgetMs = 300000.0;
constexpr int kResidencyProbeCacheVersion = 1;

double block_stage_sum_tolerance_ms(size_t n_stages, double event_overhead_ms) {
  const double ov = std::max(0.004, event_overhead_ms);
  // Summed stages add n_stages + 1 event boundaries plus block_begin/block_end outer wrappers
  // plus WDDM/event timer quantization (~35 us floor on sub-10us kernels).
  return (double(n_stages) + 2.0) * ov + 0.035;
}

uint64_t fnv1a_64(const std::string& s) {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

std::string hex_hash(const std::string& key) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fnv1a_64(key)));
  return buf;
}

std::string sanitize(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '|' || c == '\n' || c == '\r') out += '_';
    else out += c;
  }
  return out;
}

std::string startup_cache_path(const std::string& dir, const std::string& key) {
  return dir + "/startup-speed-" + hex_hash(key) + ".json";
}

std::string model_startup_cache_path(const std::string& dir, const std::string& model_key) {
  return dir + "/startup-model-" + hex_hash(model_key) + ".json";
}

std::string round_dist_cache_path(const std::string& dir, const std::string& key) {
  return dir + "/round-dist-" + hex_hash(key) + ".json";
}

bool near_val(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

interfaces::LayerDims structural_dims_key(interfaces::LayerDims d) {
  d.ple_table_row_bytes = -1;
  d.attn_qkv_bytes = -1;
  d.attn_o_bytes = -1;
  d.attn_index_bytes = -1;
  d.dense_ffn_bytes = -1;
  d.moe_router_bytes = -1;
  d.moe_expert_one_bytes = -1;
  d.moe_shared_bytes = -1;
  d.gdn_proj_bytes = -1;
  d.gdn_conv_bytes = -1;
  d.gdn_out_bytes = -1;
  d.hc_mix_bytes = -1;
  d.ple_bytes = -1;
  return d;
}

bool same_structural_scope(const plan::KernelScope& a, const plan::KernelScope& b) {
  if (a.kernel != b.kernel || a.device != b.device || a.precision != b.precision) return false;
  if (a.device == interfaces::WorkStage::Device::cpu && a.cpu_threads != b.cpu_threads) return false;
  if (a.kernel.starts_with("cuda_moe_") && a.dims.moe_expert_one_bytes != b.dims.moe_expert_one_bytes) return false;
  return structural_dims_key(a.dims) == structural_dims_key(b.dims);
}

std::string_view declared_backend_kernel(std::string_view kernel) {
  if (kernel.ends_with("_l2") || kernel.ends_with("_l3")) kernel.remove_suffix(3);
  return kernel;
}

const interfaces::WorkStage* find_matching_stage(const std::vector<interfaces::WorkStage>& stages,
                                                 const interfaces::WorkStage& ref, bool match_exact_dims) {
  for (const auto& s : stages) {
    if (s.stage_id != ref.stage_id || s.kernel != ref.kernel || s.device != ref.device ||
        s.precision != ref.precision) {
      continue;
    }
    if (!match_exact_dims || s.dims == ref.dims) return &s;
  }
  return nullptr;
}

bool has_kernel_point(const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch,
                      const plan::KernelScope& scope, bool depends_on_context, int rows, int context_pos,
                      int min_samples, double expected_work = 0.0) {
  for (const auto& ls : index) {
    if (ls.batch != batch || ls.varies == plan::MeasurementSeries::Varies::bytes) continue;
    const plan::KernelScope s{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
    if (!(s == scope)) continue;
    if (depends_on_context) {
      if (ls.varies != plan::MeasurementSeries::Varies::context_length || ls.fixed_rows != rows) continue;
    } else {
      if (ls.varies != plan::MeasurementSeries::Varies::rows || ls.fixed_context_pos != 0) continue;
    }
    for (size_t i = 0; i < ls.points.size(); ++i) {
      const auto& p = ls.points[i];
      if (p.sample_count < min_samples || !(p.max_ms > 0)) continue;
      if (expected_work > 0.0 && !near_val(p.work, expected_work)) continue;
      if (p.rows != rows || (depends_on_context ? p.context_length != context_pos : p.context_pos != 0))
        continue;
      if (i >= ls.excluded.size() || !ls.excluded[i]) return true;
      // A contradictory sample stays excluded from pricing. If the remaining
      // points already bound this measured shape, probing it again on reload
      // adds no coverage.
      const auto bound = plan::evaluate_two_rule_series_bound(ls, p.work, false);
      if (bound.ok && bound.bound_ms > 0) return true;
    }
  }
  return false;
}

bool has_kernel_work_point(const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch,
                           const plan::KernelScope& scope, double work, int min_samples) {
  if (!(work > 0.0)) return false;
  for (const auto& ls : index) {
    if (ls.batch != batch || ls.varies != plan::MeasurementSeries::Varies::rows || ls.fixed_context_pos != 0) continue;
    const plan::KernelScope s{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
    if (!(s == scope)) continue;
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count >= min_samples && near_val(p.work, work)) return true;
    }
  }
  return false;
}

bool has_transfer_point(const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch,
                        interfaces::WorkStage::Device dev, plan::HostMemoryClass mem_class, double bytes,
                        int min_samples) {
  for (const auto& ls : index) {
    if (ls.batch != batch || ls.varies != plan::MeasurementSeries::Varies::bytes) continue;
    if (ls.device != dev || ls.host_memory_class != mem_class) continue;
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count >= min_samples && near_val(p.bytes, bytes)) return true;
    }
  }
  return false;
}

bool has_residency_series_pair(const plan::SpeedTable& speed, plan::ResidencySeries::Direction dir,
                               int min_small_samples, size_t min_points, double largest_required = 0.0,
                               double smallest_required = 0.0) {
  for (const auto& rs : speed.residency_series) {
    if (rs.direction != dir) continue;
    std::vector<plan::ResidencySeries::Point> sorted = rs.points;
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.bytes < b.bytes; });
    std::vector<plan::ResidencySeries::Point> uniq;
    for (const auto& p : sorted) {
      if (!(p.bytes > 0) || !(p.min_ms > 0) || !(p.max_ms >= p.min_ms)) continue;
      bool dup = false;
      for (auto& u : uniq) {
        if (near_val(u.bytes, p.bytes)) {
          u.sample_count = std::max(u.sample_count, p.sample_count);
          dup = true;
          break;
        }
      }
      if (!dup) uniq.push_back(p);
    }
    if (uniq.size() < min_points) continue;
    if (uniq.back().bytes < largest_required && !near_val(uniq.back().bytes, largest_required)) continue;
    if (smallest_required > 0.0 && uniq.front().bytes > smallest_required &&
        !near_val(uniq.front().bytes, smallest_required)) continue;
    if (uniq[0].sample_count < min_small_samples) continue;
    const int min_large_samples = std::min(min_small_samples, 2);
    size_t valid_count = 1;
    for (size_t i = 1; i < uniq.size(); ++i) {
      if (uniq[i].sample_count >= min_large_samples) ++valid_count;
    }
    if (valid_count >= min_points) return true;
  }
  return false;
}

std::string transfer_scope_text(interfaces::WorkStage::Device dev, plan::HostMemoryClass mem_class, double bytes) {
  char buf[192];
  std::snprintf(buf, sizeof(buf), "transfer device=%s memory=%s bytes=%.6g", plan::device_name(dev),
                mem_class == plan::HostMemoryClass::pinned ? "pinned" : "pageable", bytes);
  return buf;
}

std::string residency_scope_text(plan::ResidencySeries::Direction dir, double bytes) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "residency_change direction=%s bytes=%.6g",
                dir == plan::ResidencySeries::Direction::shrink ? "shrink" : "grow", bytes);
  return buf;
}

// Reference work coordinate for a (KernelScope, rows, context_pos) probe point:
// matches stage_work() semantics (positive FLOPs or bytes so insert_measurement_series
// accepts and preserves monotonic work ordering across rows and context).
double probe_work_coord(const plan::KernelScope& scope, bool depends_on_context, int rows, int context_pos) {
  const double r = double(std::max(1, rows));
  const double h = double(std::max(1, scope.dims.hidden));
  if (depends_on_context) {
    const double nh = double(std::max(1, scope.dims.n_heads));
    const double hd = double(std::max(1, scope.dims.head_dim));
    const double pairs = r * double(std::max(0, context_pos)) + r * (r + 1.0) / 2.0;
    return 4.0 * pairs * nh * hd + r * h;
  }
  const double inter = double(std::max(1, std::max(scope.dims.inter, scope.dims.expert_inter)));
  return 2.0 * r * h * inter;
}

nlohmann::json dims_to_json(const interfaces::LayerDims& d) {
  return {
      {"hidden", d.hidden},
      {"inter", d.inter},
      {"n_heads", d.n_heads},
      {"n_kv", d.n_kv},
      {"head_dim", d.head_dim},
      {"sliding_window", d.sliding_window},
      {"attn_gate", d.attn_gate},
      {"qsa_sink", d.qsa_sink},
      {"qsa_keep", d.qsa_keep},
      {"qsa_group", d.qsa_group},
      {"qsa_index_heads", d.qsa_index_heads},
      {"qsa_index_dim", d.qsa_index_dim},
      {"recurrent", d.recurrent},
      {"gdn_nk", d.gdn_nk},
      {"gdn_nv", d.gdn_nv},
      {"gdn_dk", d.gdn_dk},
      {"gdn_dv", d.gdn_dv},
      {"gdn_conv", d.gdn_conv},
      {"n_experts", d.n_experts},
      {"top_k", d.top_k},
      {"expert_inter", d.expert_inter},
      {"shared_inter", d.shared_inter},
      {"hc", d.hc},
      {"hc_streams", d.hc_streams},
      {"hc_rank", d.hc_rank},
      {"hc_wide", d.hc_wide},
      {"has_ple", d.has_ple},
      {"ple_embed", d.ple_embed},
      {"ple_table_row_bytes", d.ple_table_row_bytes},
      {"attn_qkv_bytes", d.attn_qkv_bytes},
      {"attn_o_bytes", d.attn_o_bytes},
      {"attn_index_bytes", d.attn_index_bytes},
      {"dense_ffn_bytes", d.dense_ffn_bytes},
      {"moe_router_bytes", d.moe_router_bytes},
      {"moe_expert_one_bytes", d.moe_expert_one_bytes},
      {"moe_shared_bytes", d.moe_shared_bytes},
      {"gdn_proj_bytes", d.gdn_proj_bytes},
      {"gdn_conv_bytes", d.gdn_conv_bytes},
      {"gdn_out_bytes", d.gdn_out_bytes},
      {"hc_mix_bytes", d.hc_mix_bytes},
      {"ple_bytes", d.ple_bytes},
      {"weight_storage_block", d.weight_storage_block},
      {"residual_bank_depth", d.residual_bank_depth},
      {"loop_bank_depth", d.loop_bank_depth},
      {"loop_rank", d.loop_rank},
  };
}

interfaces::LayerDims dims_from_json(const nlohmann::json& j) {
  interfaces::LayerDims d;
  d.hidden = j.value("hidden", 0);
  d.inter = j.value("inter", 0);
  d.n_heads = j.value("n_heads", 0);
  d.n_kv = j.value("n_kv", 0);
  d.head_dim = j.value("head_dim", 0);
  d.sliding_window = j.value("sliding_window", 0);
  d.attn_gate = j.value("attn_gate", int(FLYX_GATE_NONE));
  d.qsa_sink = j.value("qsa_sink", 0);
  d.qsa_keep = j.value("qsa_keep", 0);
  d.qsa_group = j.value("qsa_group", 0);
  d.qsa_index_heads = j.value("qsa_index_heads", 0);
  d.qsa_index_dim = j.value("qsa_index_dim", 0);
  d.recurrent = j.value("recurrent", false);
  d.gdn_nk = j.value("gdn_nk", 0);
  d.gdn_nv = j.value("gdn_nv", 0);
  d.gdn_dk = j.value("gdn_dk", 0);
  d.gdn_dv = j.value("gdn_dv", 0);
  d.gdn_conv = j.value("gdn_conv", 0);
  d.n_experts = j.value("n_experts", 0);
  d.top_k = j.value("top_k", 0);
  d.expert_inter = j.value("expert_inter", 0);
  d.shared_inter = j.value("shared_inter", 0);
  d.hc = j.value("hc", false);
  d.hc_streams = j.value("hc_streams", 0);
  d.hc_rank = j.value("hc_rank", 0);
  d.hc_wide = j.value("hc_wide", 0);
  d.has_ple = j.value("has_ple", false);
  d.ple_embed = j.value("ple_embed", 0);
  d.ple_table_row_bytes = j.value("ple_table_row_bytes", -1.0);
  d.attn_qkv_bytes = j.value("attn_qkv_bytes", -1.0);
  d.attn_o_bytes = j.value("attn_o_bytes", -1.0);
  d.attn_index_bytes = j.value("attn_index_bytes", -1.0);
  d.dense_ffn_bytes = j.value("dense_ffn_bytes", -1.0);
  d.moe_router_bytes = j.value("moe_router_bytes", -1.0);
  d.moe_expert_one_bytes = j.value("moe_expert_one_bytes", -1.0);
  d.moe_shared_bytes = j.value("moe_shared_bytes", -1.0);
  d.gdn_proj_bytes = j.value("gdn_proj_bytes", -1.0);
  d.gdn_conv_bytes = j.value("gdn_conv_bytes", -1.0);
  d.gdn_out_bytes = j.value("gdn_out_bytes", -1.0);
  d.hc_mix_bytes = j.value("hc_mix_bytes", -1.0);
  d.ple_bytes = j.value("ple_bytes", -1.0);
  d.weight_storage_block = j.value("weight_storage_block", -1);
  d.residual_bank_depth = j.value("residual_bank_depth", 0);
  d.loop_bank_depth = j.value("loop_bank_depth", 0);
  d.loop_rank = j.value("loop_rank", 0);
  return d;
}

nlohmann::json speed_value_to_json(const plan::SpeedTableValue& v) {
  return {{"value", v.value},
          {"counted_by", int(v.counted_by)},
          {"sample_count", v.sample_count},
          {"scope", v.scope},
          {"interpolated", v.interpolated},
          {"spread_ms", v.spread_ms}};
}

plan::SpeedTableValue speed_value_from_json(const nlohmann::json& j) {
  plan::SpeedTableValue v;
  if (!j.is_object()) return v;
  v.value = j.value("value", 0.0);
  v.counted_by = static_cast<plan::TimeCountedBy>(j.value("counted_by", int(plan::TimeCountedBy::unknown)));
  v.sample_count = j.value("sample_count", 0);
  v.scope = j.value("scope", std::string{});
  v.interpolated = j.value("interpolated", false);
  v.spread_ms = j.value("spread_ms", 0.0);
  return v;
}

void build_expert_row_counts_for_shape(const plan::BakedState& baked, const interfaces::LayerPlacementInput& place,
                                       int n_layers, int layer_idx, int r, interfaces::ExpertRowCounts& out_rc) {
  out_rc.rows_per_expert.clear();
  const int experts =
      (layer_idx >= 0 && size_t(layer_idx) < baked.layer_static.size())
          ? std::max(0, baked.layer_static[size_t(layer_idx)].experts)
          : 0;
  if (experts <= 0) return;
  out_rc.rows_per_expert.assign(size_t(n_layers), {});
  const int cold_n = static_cast<int>(place.cold_expert_indices.size());
  const int top_k =
      (size_t(layer_idx) < baked.layer_static.size()) ? std::max(1, baked.layer_static[size_t(layer_idx)].top_k) : 1;
  const int64_t pairs = int64_t(r) * top_k;
  const int distinct_cold = int(std::min<int64_t>(cold_n, pairs));
  const double cold_pairs = double(std::min(pairs, int64_t(distinct_cold) * r));
  // Every routed pair needs compute, even when the placement has no cold experts.
  plan::bound_rows_per_expert_into(experts, top_k, r, place.gpu_experts, place.cold_expert_indices,
                                   plan::ExpertTouch{distinct_cold, cold_pairs, plan::ExpertTouchKind::physical_bound},
                                   out_rc.rows_per_expert[size_t(layer_idx)]);
  out_rc.counted_by = interfaces::BytesCountedBy::bound;
}

interfaces::LayerWorkInput prepare_probe_work_input(const plan::BakedState& baked, const plan::OffloadPlan& cand,
                                                    int layer_idx, int n_layers, int r, int ctx_pos,
                                                    plan::PassDtypes dtypes, int moe_prefill_min_rows,
                                                    int gdn_round_max_rows, interfaces::LayerPlacementInput& out_place,
                                                    interfaces::ExpertRowCounts& out_rc) {
  out_place = plan::layer_inputs_for(cand, baked, layer_idx);
  if (out_place.stream_weights && !out_place.weight_upload_bytes) out_place.weight_upload_bytes = 1.0;
  if (out_place.weight_on_disk && !out_place.disk_read_bytes) out_place.disk_read_bytes = 1.0;
  if (out_place.weight_on_disk && !out_place.host_staging_bytes) out_place.host_staging_bytes = 1.0;
  build_expert_row_counts_for_shape(baked, out_place, n_layers, layer_idx, r, out_rc);
  interfaces::LayerWorkInput in;
  in.layer_index = layer_idx;
  if (size_t(layer_idx) < baked.layer_static.size()) in.kind = baked.layer_static[size_t(layer_idx)].kind;
  in.placement = out_place;
  in.shape.rows = r;
  in.shape.context_pos = ctx_pos;
  in.shape.rows_per_pass = std::max(1, cand.rows_per_pass);
  in.shape.cpu_threads = std::max(1, baked.cpu_threads);
  in.shape.weight_dtype = dtypes.weight;
  in.shape.compute_dtype = dtypes.compute;
  in.shape.kv_dtype = dtypes.kv;
  in.shape.moe_prefill_min_rows = moe_prefill_min_rows;
  in.shape.gdn_round_max_rows = gdn_round_max_rows;
  if (!out_rc.rows_per_expert.empty()) in.expert_rows = &out_rc;
  return in;
}

}  // namespace

std::vector<ServingRowBufferProbe> serving_row_buffer_probe_ladder(
    const std::vector<int>& ladder_widths, int max_rows, int align, uint64_t shared_row_buffer_bytes,
    const std::vector<StartupWidthRoom>& width_shortfalls,
    const std::function<std::optional<uint64_t>(int rows)>& workspace_bytes_for_rows) {
  std::vector<int> widths = ladder_widths;
  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
  std::vector<ServingRowBufferProbe> probes;
  for (int width : widths) {
    if (width <= 0 || width > max_rows || width % std::max(1, align) != 0) continue;
    if (std::any_of(width_shortfalls.begin(), width_shortfalls.end(),
                    [width](const StartupWidthRoom& room) { return room.width == width; })) {
      continue;
    }
    const std::optional<uint64_t> bytes = workspace_bytes_for_rows(width);
    if (!bytes || *bytes == 0 || *bytes <= shared_row_buffer_bytes) continue;
    if (std::any_of(probes.begin(), probes.end(),
                    [&](const ServingRowBufferProbe& probe) { return probe.workspace_bytes == *bytes; })) {
      continue;
    }
    probes.push_back({width, *bytes});
  }
  std::sort(probes.begin(), probes.end(), [](const ServingRowBufferProbe& a, const ServingRowBufferProbe& b) {
    return a.workspace_bytes < b.workspace_bytes;
  });
  return probes;
}

std::string format_kernel_scope(const plan::KernelScope& scope, int rows, int context_pos) {
  char buf[320];
  if (rows > 0 && context_pos >= 0) {
    std::snprintf(buf, sizeof(buf), "kernel=%s device=%s precision=%s threads=%d rows=%d ctx=%d",
                  scope.kernel.empty() ? "<empty>" : scope.kernel.c_str(), plan::device_name(scope.device),
                  plan::dtype_name(scope.precision).c_str(), scope.cpu_threads, rows, context_pos);
  } else {
    std::snprintf(buf, sizeof(buf), "kernel=%s device=%s precision=%s threads=%d",
                  scope.kernel.empty() ? "<empty>" : scope.kernel.c_str(), plan::device_name(scope.device),
                  plan::dtype_name(scope.precision).c_str(), scope.cpu_threads);
  }
  return buf;
}

ScopesToMeasure collect_scopes_to_measure(const plan::BakedState& baked,
                                          const std::vector<plan::OffloadPlan>& candidates,
                                          const plan::LayerWorkFn& layer_work, int w_max, int ctx_max,
                                          plan::PassDtypes dtypes, const TransferProbeSizes& transfer_sizes,
                                          const ResidencyProbeSizes& residency_sizes, bool measure_graph_capture,
                                          int moe_prefill_min_rows, int gdn_round_max_rows, HardwareCacheInfo hw_cache) {
  ScopesToMeasure out;
  out.w_max = std::max(1, w_max);
  out.backend_ladder_only = hw_cache.backend_ladder_only;
  // Section 11b Rule 4: place BOTH ends of every queryable segment directly from
  // reported branch points, plus the power-of-2 ladder points inside each segment.
  auto add_row_end = [&](int r) {
    if (r >= 1 && r <= out.w_max) out.rows.push_back(r);
  };
  add_row_end(out.w_max);
  // Section 11b Rule 10: incorporate every backend-reported graph width and stage-range endpoint.
  for (int r : hw_cache.reported_rows) add_row_end(r);
  // Backends without a measurement ladder use the legacy grid.
  if (!out.backend_ladder_only) {
    for (int w = 1; w <= out.w_max; w *= 2) {
      add_row_end(w);
      if (w > std::numeric_limits<int>::max() / 2) break;
    }
    add_row_end(baked.split_rules.align);
    for (const auto& candidate : candidates) add_row_end(candidate.rows_per_pass);
    for (int w : {8, 9, FLYX_MAX_ROWS, FLYX_MAX_ROWS + 1, 31, 32}) add_row_end(w);
    if (gdn_round_max_rows > 0) {
      add_row_end(gdn_round_max_rows);
      add_row_end(gdn_round_max_rows + 1);
    }
    if (moe_prefill_min_rows > 1) {
      add_row_end(moe_prefill_min_rows - 1);
      add_row_end(moe_prefill_min_rows);
    }
  }
  std::sort(out.rows.begin(), out.rows.end());
  out.rows.erase(std::unique(out.rows.begin(), out.rows.end()), out.rows.end());

  const int clamped_ctx = std::max(0, ctx_max);
  out.context_points.push_back(0);
  if (clamped_ctx > 0) {
    for (int c = 256; c < clamped_ctx; c *= 4) {
      out.context_points.push_back(c);
      if (c > std::numeric_limits<int>::max() / 4) break;
    }
    if (out.context_points.back() != clamped_ctx) out.context_points.push_back(clamped_ctx);
  }
  // Discover context branch points (e.g. QSA token_budget) from layer_work so BOTH ends
  // of every context segment are placed directly before stage collection (Section 11b Rule 4).
  const int n_layers_pre = baked.layer_count();
  if (layer_work && n_layers_pre > 0 && !candidates.empty() && clamped_ctx > 0) {
    const auto& cand0 = candidates.front();
    for (int l = 0; l < n_layers_pre; ++l) {
      interfaces::LayerPlacementInput p0;
      interfaces::ExpertRowCounts rc0;
      const interfaces::LayerWorkInput in0 = prepare_probe_work_input(
          baked, cand0, l, n_layers_pre, 1, 0, dtypes, moe_prefill_min_rows, gdn_round_max_rows, p0, rc0);
      const auto lw0 = layer_work(l, in0);
      if (!lw0 || !lw0->valid) continue;
      for (const auto& st : lw0->stages) {
        if (st.dims.qsa_keep > 0 && st.dims.qsa_group > 0) {
          const int qsa_b = st.dims.qsa_keep * st.dims.qsa_group;
          if (qsa_b > 0 && qsa_b < clamped_ctx) {
            out.context_points.push_back(qsa_b);
            if (qsa_b + 1 <= clamped_ctx) out.context_points.push_back(qsa_b + 1);
          }
        }
      }
    }
    std::sort(out.context_points.begin(), out.context_points.end());
    out.context_points.erase(std::unique(out.context_points.begin(), out.context_points.end()),
                             out.context_points.end());
  }

  auto add_kernel = [&](const plan::KernelScope& ks, const std::string& stage_id, bool dep_ctx,
                        int active_row, int active_ctx) -> std::pair<size_t, size_t> {
    if (ks.kernel.empty()) return {SIZE_MAX, SIZE_MAX};
    for (size_t ki = 0; ki < out.kernels.size(); ++ki) {
      auto& existing = out.kernels[ki];
      if (same_structural_scope(existing.scope, ks)) {
        existing.depends_on_context = existing.depends_on_context || dep_ctx;
        if (existing.stage_id.empty()) existing.stage_id = stage_id;
        if (std::find(existing.rows.begin(), existing.rows.end(), active_row) == existing.rows.end()) {
          existing.rows.push_back(active_row);
          std::sort(existing.rows.begin(), existing.rows.end());
        }
        if (dep_ctx &&
            std::find(existing.context_points.begin(), existing.context_points.end(), active_ctx) ==
                existing.context_points.end()) {
          existing.context_points.push_back(active_ctx);
          std::sort(existing.context_points.begin(), existing.context_points.end());
        }
        for (size_t ai = 0; ai < existing.aliases.size(); ++ai) {
          if (existing.aliases[ai].dims == ks.dims) return {ki, ai};
        }
        existing.aliases.push_back(ScopesToMeasure::KernelEntry::Alias{ks.dims, {}});
        return {ki, existing.aliases.size() - 1};
      }
    }
    ScopesToMeasure::KernelEntry ke;
    ke.scope = ks;
    ke.stage_id = stage_id;
    ke.depends_on_context = dep_ctx;
    ke.rows.push_back(active_row);
    if (dep_ctx) ke.context_points.push_back(active_ctx);
    ke.aliases.push_back(ScopesToMeasure::KernelEntry::Alias{ks.dims, {}});
    out.kernels.push_back(std::move(ke));
    return {out.kernels.size() - 1, 0};
  };

  auto add_transfer = [&](interfaces::WorkStage::Device dev, plan::HostMemoryClass mc) {
    const plan::TransferScope ts{dev, mc};
    if (std::find(out.transfers.begin(), out.transfers.end(), ts) == out.transfers.end()) {
      out.transfers.push_back(ts);
    }
  };

  const int n_layers = baked.layer_count();
  const int probe_ctx_hi = std::max(64, clamped_ctx);
  double min_pcie_stage_bytes = std::numeric_limits<double>::infinity();
  double min_pageable_stage_bytes = std::numeric_limits<double>::infinity();
  double max_pcie_stage_bytes = 0.0;
  if (layer_work && n_layers > 0) {
    for (const auto& cand : candidates) {
      for (int l = 0; l < n_layers; ++l) {
        if (size_t(l) < baked.layer_static.size() &&
            baked.layer_static[size_t(l)].kind != interfaces::LayerKind::transformer) continue;
        interfaces::LayerPlacementInput place = plan::layer_inputs_for(cand, baked, l);
        const int experts =
            (l >= 0 && size_t(l) < baked.layer_static.size()) ? std::max(0, baked.layer_static[size_t(l)].experts) : 0;
        if (place.stream_weights && !place.weight_upload_bytes) place.weight_upload_bytes = 1.0;
        if (place.weight_on_disk && !place.disk_read_bytes) place.disk_read_bytes = 1.0;
        if (place.weight_on_disk && !place.host_staging_bytes) place.host_staging_bytes = 1.0;

        for (int r : out.rows) {
          interfaces::LayerPlacementInput place;
          interfaces::ExpertRowCounts rc_r;
          interfaces::LayerWorkInput base_in = prepare_probe_work_input(
              baked, cand, l, n_layers, r, 0, dtypes, moe_prefill_min_rows, gdn_round_max_rows, place, rc_r);
          auto query_rc = [&](int ctx_pos) {
            base_in.shape.context_pos = ctx_pos;
            return layer_work(l, base_in);
          };

          std::vector<int> query_ctxs{0};
          const auto lw0 = query_rc(0);
          if (!lw0 || !lw0->valid) continue;
          const auto lw_hi = (probe_ctx_hi > 0) ? query_rc(probe_ctx_hi) : lw0;
          bool any_ctx_dep = false;
          for (const auto& st : lw0->stages) {
            if (st.device != interfaces::WorkStage::Device::gpu && st.device != interfaces::WorkStage::Device::cpu) {
              continue;
            }
            if ((st.stage_id == "attn_gpu" || st.stage_id == "attn_cpu") && st.dims.qsa_keep > 0 &&
                st.dims.qsa_group > 0) {
              any_ctx_dep = true;
              break;
            }
            if (lw_hi && lw_hi->valid) {
              if (const auto* st1 = find_matching_stage(lw_hi->stages, st, /*match_exact_dims=*/false)) {
                const double w0 = plan::stage_work(st);
                const double w1 = plan::stage_work(*st1);
                if (std::fabs(w1 - w0) > 1e-6 * std::max(1.0, w0) || st1->kernel != st.kernel) {
                  any_ctx_dep = true;
                  break;
                }
              } else {
                any_ctx_dep = true;
                break;
              }
            }
          }
          if (any_ctx_dep) query_ctxs = out.context_points;

          for (int ctx_pt : query_ctxs) {
            const auto lw_c = (ctx_pt == 0) ? lw0 : query_rc(ctx_pt);
            if (!lw_c || !lw_c->valid) continue;
            for (const auto& st : lw_c->stages) {
              if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu) {
                bool dep_ctx = any_ctx_dep && (st.stage_id == "attn_gpu" || st.stage_id == "attn_cpu");
                if (!dep_ctx && lw_hi && lw_hi->valid) {
                  if (const auto* st1 = find_matching_stage(lw_hi->stages, st, /*match_exact_dims=*/false)) {
                    const double w0 = plan::stage_work(st);
                    const double w1 = plan::stage_work(*st1);
                    if (std::fabs(w1 - w0) > 1e-6 * std::max(1.0, w0)) dep_ctx = true;
                  }
                }
                if (!dep_ctx && ctx_pt != 0) continue;
                const plan::KernelScope ks{st.kernel, st.dims, st.device, st.precision, std::max(1, baked.cpu_threads)};
                const auto [ki, ai] = add_kernel(ks, st.stage_id, dep_ctx, r, ctx_pt);
                if (ki == SIZE_MAX) continue;
                auto& ke = out.kernels[ki];
                auto& alias = ke.aliases[ai];
                const double sw = plan::stage_work(st);
                if (sw > 0) {
                  const int rec_ctx = dep_ctx ? ctx_pt : 0;
                  // NEVER dedup by (rows, context) alone: different cold paths and expert counts
                  // ask the same scope for different work values on its single work axis.
                  auto has_pt = [&](const std::vector<ScopesToMeasure::KernelEntry::PointWork>& pts) {
                    for (const auto& p : pts) {
                      if (p.rows == r && p.context_pos == rec_ctx && near_val(p.work, sw)) return true;
                    }
                    return false;
                  };
                  if (!has_pt(alias.point_works)) alias.point_works.push_back({r, rec_ctx, sw});
                  if (ai == 0 && !has_pt(ke.point_works)) ke.point_works.push_back({r, rec_ctx, sw});
                }
              } else if (st.device == interfaces::WorkStage::Device::pcie_h2d ||
                         st.device == interfaces::WorkStage::Device::pcie_d2h) {
                add_transfer(st.device,
                             st.pinned_host ? plan::HostMemoryClass::pinned : plan::HostMemoryClass::pageable);
                if (st.bytes > 0.0 && std::isfinite(st.bytes)) {
                  min_pcie_stage_bytes = std::min(min_pcie_stage_bytes, st.bytes);
                  if (!st.pinned_host) min_pageable_stage_bytes = std::min(min_pageable_stage_bytes, st.bytes);
                  max_pcie_stage_bytes = std::max(max_pcie_stage_bytes, st.bytes);
                }
              }
            }
          }
        }
      }
    }
  }

  if (layer_work && !candidates.empty()) {
    for (int l = 0; l < n_layers && size_t(l) < baked.layer_static.size(); ++l) {
      const auto kind = baked.layer_static[size_t(l)].kind;
      if (kind == interfaces::LayerKind::transformer) continue;
      const bool embed = kind == interfaces::LayerKind::embed;
      auto add_probe = [&](int mode, int rows, bool round, bool all_logits = false) {
        interfaces::LayerPlacementInput place;
        interfaces::ExpertRowCounts routing;
        auto in = prepare_probe_work_input(baked, candidates.front(), l, n_layers, rows, 0, dtypes,
                                          moe_prefill_min_rows, gdn_round_max_rows, place, routing);
        in.shape.decode_round = round;
        in.shape.all_logits = all_logits;
        in.shape.logits_rows = rows;
        const auto work = layer_work(l, in);
        if (!work || !work->valid || work->stages.empty()) return;
        ScopesToMeasure::PassLayerPoint point{mode, -1, rows, round, -1, {}};
        for (const auto& st : work->stages) {
          if (st.device != interfaces::WorkStage::Device::gpu) continue;
          if ((st.stage_id == "dispatch") != (mode == FLYX_STARTUP_ROUND_DISPATCH)) continue;
          if (point.stages.empty()) point.block = st.dims.weight_storage_block;
          point.stages.push_back({{st.kernel, st.dims, st.device, st.precision, 1}, st.stage_id, plan::stage_work(st)});
        }
        if (!point.stages.empty()) out.pass_layers.push_back(std::move(point));
      };
      if (embed) {
        for (int rows : out.rows) add_probe(FLYX_STARTUP_PASS_EMBED, rows, false);
      } else {
        add_probe(FLYX_STARTUP_ROUND_DISPATCH, 1, true);
        add_probe(FLYX_STARTUP_PREFILL_TAIL, 1, false);
      }
      for (int rows = 1; rows <= FLYX_MAX_ROWS; ++rows) {
        add_probe(embed ? FLYX_STARTUP_PASS_EMBED : FLYX_STARTUP_ROUND_TAIL, rows, true);
        if (!embed) add_probe(FLYX_STARTUP_PREFILL_TAIL, rows, false, true);
      }
    }
    // The production graph warmup establishes the device's sustained state
    // before the first sample of each of the layer families.
    std::stable_partition(out.pass_layers.begin(), out.pass_layers.end(),
                          [](const auto& p) { return p.mode == FLYX_STARTUP_ROUND_DISPATCH; });
  }

  if (baked.resident_decode_graph) {
    const auto& scope = baked.resident_decode_graph->scope;
    for (int ctx : out.context_points) {
      ctx = std::min(ctx, clamped_ctx - 1);
      if (ctx < 0) continue;
      out.pass_layers.push_back({interfaces::startup_decode_graph, scope.dims.weight_storage_block, 1, true, ctx,
                                 {{scope, "decode_graph", double(ctx) + 1}}});
    }
  }

  // Segment endpoints from branch points (including gdn_round_max_rows + 1 = 9) are
  // placed directly in out.rows above, so every queryable segment [9..16], [1..8],
  // [17..w_max], [32..w_max] already carries both ends plus interior ladder points.

  // Always include all 4 combinations {(H2D, D2H) x (pinned, pageable)} whenever any
  // transfer byte ladder is requested (Section 11b Rule 4).
  auto push_branch = [&](const BranchPoint& bp) {
    if (std::find(out.branch_points.begin(), out.branch_points.end(), bp) == out.branch_points.end()) {
      out.branch_points.push_back(bp);
    }
  };
  {
    bool has_moe_dec = false, has_moe_pre = false, has_router_dec = false, has_router_pre = false;
    bool has_attn_dec = false, has_attn_pre = false, has_qsa_sparse = false;
    bool has_gdn_rnd = false, has_gdn_conv = false;
    int qsa_budget = 0;
    for (const auto& ke : out.kernels) {
      if (ke.stage_id == "moe_gpu" && !ke.rows.empty() && ke.rows.back() <= std::max(FLYX_MAX_ROWS, moe_prefill_min_rows)) {
        has_moe_dec = true;
      } else if (ke.stage_id == "moe_gpu" && !ke.rows.empty() && ke.rows.front() > FLYX_MAX_ROWS) {
        has_moe_pre = true;
      }
      if (ke.stage_id == "moe_router" && !ke.rows.empty()) {
        if (ke.rows.back() <= std::max(FLYX_MAX_ROWS, moe_prefill_min_rows)) has_router_dec = true;
        if (ke.rows.front() > FLYX_MAX_ROWS) has_router_pre = true;
      }
      if (ke.scope.kernel == "cuda_gdn_round" || ke.stage_id == "gdn_round") has_gdn_rnd = true;
      if (ke.scope.kernel == "cuda_gdn_conv" || ke.stage_id == "gdn_conv") has_gdn_conv = true;
      if (ke.stage_id == "attn_gpu" && !ke.rows.empty()) {
        if (ke.rows.back() <= FLYX_MAX_ROWS) has_attn_dec = true;
        if (ke.rows.front() > FLYX_MAX_ROWS) has_attn_pre = true;
      }
      if (ke.scope.kernel.rfind("cuda_qsa_attn_gpu", 0) == 0) has_qsa_sparse = true;
      if (ke.scope.dims.qsa_keep > 0 && ke.scope.dims.qsa_group > 0) {
        qsa_budget = std::max(qsa_budget, ke.scope.dims.qsa_keep * ke.scope.dims.qsa_group);
      }
    }
    if ((has_moe_dec && has_moe_pre) || (has_router_dec && has_router_pre)) {
      const int sw = moe_prefill_min_rows > 0 ? std::max(FLYX_MAX_ROWS + 1, moe_prefill_min_rows) : (FLYX_MAX_ROWS + 1);
      push_branch({"moe_router / moe_gpu", "kernel_switch", "rows", sw, 0, 0, 0, true});
    }
    if (has_gdn_rnd && has_gdn_conv) {
      const int gmax = gdn_round_max_rows > 0 ? gdn_round_max_rows : (gdn_round_max_rows < 0 ? 0 : FLYX_MAX_ROWS);
      push_branch({"gdn_round / gdn_conv+recur", "kernel_switch", "rows", gmax + 1, 0, 0, 0, true});
    }
    if (has_attn_dec && has_attn_pre) {
      push_branch({"attn_gpu", "kernel_switch", "rows", FLYX_MAX_ROWS + 1, 0, 0, 0, true});
    }
    if (qsa_budget > 0) {
      push_branch({"qsa_attn_gpu", "qsa_token_budget", "ctx", qsa_budget + 1, 0, 0, 0, has_qsa_sparse});
    }
  }

  // Compute and report cache-level working-set crossings (CPU L3 for cpu_moe, GPU L2 for GPU kernels),
  // splitting scopes wherever BOTH sides contain >= 2 grid points in scopes.rows (Item 8b).
  if ((hw_cache.cpu_l3_bytes > 0 || hw_cache.gpu_l2_bytes > 0) && layer_work && n_layers > 0) {
    std::vector<ScopesToMeasure::KernelEntry> extra_splits;
    for (auto& ke : out.kernels) {
      if (ke.depends_on_context) continue;
      const uint64_t cap = (ke.scope.device == interfaces::WorkStage::Device::cpu) ? hw_cache.cpu_l3_bytes
                                                                                  : hw_cache.gpu_l2_bytes;
      const char* kind = (ke.scope.device == interfaces::WorkStage::Device::cpu) ? "cache_l3" : "cache_l2";
      if (cap == 0) continue;
      const auto& kr = ke.rows.empty() ? out.rows : ke.rows;
      if (kr.size() < 2) continue;

      // Active working set per row across candidate placements for this KernelScope.
      std::vector<double> ws_per_r(kr.size(), 0.0);
      for (size_t ri = 0; ri < kr.size(); ++ri) {
        const int r = kr[ri];
        double max_ws = 0.0;
        for (const auto& cand : candidates) {
          for (int l = 0; l < n_layers; ++l) {
            interfaces::LayerPlacementInput place;
            interfaces::ExpertRowCounts rc_r;
            const interfaces::LayerWorkInput in = prepare_probe_work_input(
                baked, cand, l, n_layers, r, 0, dtypes, moe_prefill_min_rows, gdn_round_max_rows, place, rc_r);
            const auto lw = layer_work(l, in);
            if (!lw || !lw->valid) continue;
            for (const auto& s : lw->stages) {
              if (s.kernel != ke.scope.kernel || s.device != ke.scope.device || s.precision != ke.scope.precision ||
                  s.dims.weight_storage_block != ke.scope.dims.weight_storage_block) {
                continue;
              }
              double b = s.bytes;
              if (s.stage_id == "moe_merge" && s.dims.hidden > 0 && s.dims.top_k > 0) {
                b = std::max(b, double(r) * double(s.dims.top_k + 1) * double(s.dims.hidden) * 4.0);
              }
              max_ws = std::max(max_ws, b);
            }
          }
        }
        ws_per_r[ri] = max_ws;
      }

      if (ke.scope.device == interfaces::WorkStage::Device::cpu && ws_per_r.front() > double(cap)) {
        push_branch({ke.scope.kernel, kind, "rows", kr.front(), cap, 0, uint64_t(ws_per_r.front()), false});
        continue;
      }
      if (ws_per_r.front() <= double(cap) && ws_per_r.back() > double(cap)) {
        size_t cross_i = 0;
        for (size_t ri = 0; ri < kr.size(); ++ri) {
          if (ws_per_r[ri] > double(cap)) {
            cross_i = ri;
            break;
          }
        }
        if (cross_i > 0) {
          std::vector<int> lo_rows(kr.begin(), kr.begin() + ptrdiff_t(cross_i));
          std::vector<int> hi_rows(kr.begin() + ptrdiff_t(cross_i), kr.end());
          auto le_max_count = [](const std::vector<int>& v) {
            int c = 0;
            for (int x : v) {
              if (x <= FLYX_MAX_ROWS) ++c;
            }
            return c;
          };
          const int lo_fused = le_max_count(lo_rows);
          const int hi_fused = le_max_count(hi_rows);
          const bool can_split = (lo_rows.size() >= 2 && hi_rows.size() >= 2) &&
                                 (lo_fused == 0 || lo_fused >= 2) && (hi_fused == 0 || hi_fused >= 2);
          push_branch({ke.scope.kernel, kind, "rows", kr[cross_i], cap, uint64_t(ws_per_r[cross_i - 1]),
                       uint64_t(ws_per_r[cross_i]), can_split});
          if (can_split) {
            ScopesToMeasure::KernelEntry lo_ke = ke;
            lo_ke.scope.kernel += (ke.scope.device == interfaces::WorkStage::Device::cpu) ? "_l3" : "_l2";
            // Both series need a real point at the boundary. Otherwise a tail
            // between the two sampled widths falls below the cold series.
            lo_rows.push_back(hi_rows.front());
            lo_ke.rows = lo_rows;
            auto filter_pws = [](std::vector<ScopesToMeasure::KernelEntry::PointWork>& pws,
                                 const std::vector<int>& keep_rows) {
              pws.erase(std::remove_if(pws.begin(), pws.end(),
                                       [&](const auto& pw) {
                                         return std::find(keep_rows.begin(), keep_rows.end(), pw.rows) ==
                                                keep_rows.end();
                                       }),
                        pws.end());
            };
            filter_pws(lo_ke.point_works, lo_rows);
            for (auto& al : lo_ke.aliases) filter_pws(al.point_works, lo_rows);

            ke.rows = hi_rows;
            filter_pws(ke.point_works, hi_rows);
            for (auto& al : ke.aliases) filter_pws(al.point_works, hi_rows);
            extra_splits.push_back(std::move(lo_ke));
          }
        }
      }
    }
    for (auto& s : extra_splits) out.kernels.push_back(std::move(s));
  }

  auto push_unique_pos = [](std::vector<double>& vec, double v) {
    if (!(v > 0) || !std::isfinite(v)) return;
    for (double x : vec) {
      if (near_val(x, v)) return;
    }
    vec.push_back(v);
  };
  double tiny_b = transfer_sizes.tiny_activation_bytes;
  out.pageable_transfer_minimum = std::min(tiny_b, min_pageable_stage_bytes);
  if (std::isfinite(min_pcie_stage_bytes) && min_pcie_stage_bytes > 0.0) {
    const double tiny_floor = std::max(256.0, std::floor(min_pcie_stage_bytes));
    if (tiny_b <= 0.0 || tiny_floor < tiny_b) tiny_b = tiny_floor;
  }
  push_unique_pos(out.transfer_bytes, tiny_b);
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_expert_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_layer_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.max_batch_bytes);
  for (double bytes : transfer_sizes.routed_expert_bytes) push_unique_pos(out.transfer_bytes, bytes);
  if (max_pcie_stage_bytes > 0.0 && std::isfinite(max_pcie_stage_bytes)) {
    push_unique_pos(out.transfer_bytes, std::ceil(max_pcie_stage_bytes));
  }
  std::sort(out.transfer_bytes.begin(), out.transfer_bytes.end());

  if (!out.transfer_bytes.empty()) {
    add_transfer(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned);
    add_transfer(interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned);
    add_transfer(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable);
    add_transfer(interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pageable);
    out.measure_concurrent_ram = true;
    const double base_probe = std::min(std::max(out.transfer_bytes.back(), double(16ull << 20)), double(64ull << 20));
    out.concurrent_ram_probe_bytes = static_cast<uint64_t>(base_probe);
    out.concurrent_ram_cpu_threads = std::max(1, baked.cpu_threads);
  }

  auto residency_sizes_for = [&](std::vector<double>& out_sizes, double smallest, double largest) {
    push_unique_pos(out_sizes, smallest);
    const int bins = std::max(1, residency_sizes.subdivisions);
    for (int i = 1; i <= bins; ++i) {
      const double bytes = largest * i / bins;
      if (bytes > smallest) push_unique_pos(out_sizes, bytes);
    }
    std::sort(out_sizes.begin(), out_sizes.end());
  };
  residency_sizes_for(out.residency_shrink_bytes, residency_sizes.small_shrink_bytes, residency_sizes.large_shrink_bytes);
  residency_sizes_for(out.residency_grow_bytes, residency_sizes.small_grow_bytes, residency_sizes.large_grow_bytes);

  out.measure_graph_capture = measure_graph_capture;
  return out;
}

std::string startup_cache_key(const StartupCacheIdentity& id) {
  return "startup_v5|" + sanitize(id.gpu_name) + "|" + std::to_string(id.mem_total) + "|sm" +
         std::to_string(id.sm_major) + "." + std::to_string(id.sm_minor) + "x" + std::to_string(id.sm_count) + "|" +
         sanitize(id.driver_version) + "|" + sanitize(id.backend_name) + "|" + sanitize(id.backend_build) +
         (id.backend_options.empty() ? std::string{} : "|options=" + sanitize(id.backend_options)) +
         (id.decode_path ? "|decode_path=" + std::to_string(*id.decode_path) : std::string{});
}

std::string model_startup_cache_key(const StartupCacheIdentity& id) {
  return startup_cache_key(id) + "|model=" + sanitize(id.model_id);
}

std::string round_distribution_cache_key(const StartupCacheIdentity& id) {
  return startup_cache_key(id) + "|model=" + sanitize(id.model_id) + "|drafter=" + sanitize(id.drafter_id);
}

namespace {

nlohmann::json measurement_series_json(const plan::SpeedTable& speed, bool model_only) {
  nlohmann::json series = nlohmann::json::array();
  for (const auto& ms : speed.measurement_series) {
    if ((ms.dims.weight_storage_block >= 0) != model_only) continue;
    nlohmann::json s;
    s["varies"] = int(ms.varies);
    s["batch"] = int(ms.batch);
    s["phase"] = int(ms.phase);
    s["precision"] = int(ms.precision);
    s["device"] = int(ms.device);
    s["kernel"] = ms.kernel;
    s["placement_id"] = ms.placement_id;
    s["cpu_threads"] = ms.cpu_threads;
    s["dims"] = dims_to_json(ms.dims);
    s["fixed_rows"] = ms.fixed_rows;
    s["fixed_context_pos"] = ms.fixed_context_pos;
    s["context_independent"] = ms.context_independent;
    s["rows_interpolable"] = ms.rows_interpolable;
    s["host_memory_class"] = int(ms.host_memory_class);
    nlohmann::json pts = nlohmann::json::array();
    for (const auto& p : ms.points) {
      pts.push_back({{"rows", p.rows},
                     {"context_pos", p.context_pos},
                     {"context_length", p.context_length},
                     {"work", p.work},
                     {"min_ms", p.min_ms},
                     {"max_ms", p.max_ms},
                     {"sample_count", p.sample_count},
                     {"bytes", p.bytes},
                     {"sm_clock_mhz", p.sm_clock_mhz}, {"mem_clock_mhz", p.mem_clock_mhz}});
    }
    s["points"] = std::move(pts);
    series.push_back(std::move(s));
  }
  return series;
}

void load_measurement_series_json(const nlohmann::json& j, plan::SpeedTable& speed) {
  if (j.contains("measurement_series") && j["measurement_series"].is_array()) {
    for (const auto& s : j["measurement_series"]) {
      if (!s.is_object()) continue;
      plan::MeasurementSeries ms;
      ms.varies = static_cast<plan::MeasurementSeries::Varies>(s.value("varies", 0));
      ms.batch = static_cast<plan::BatchKind>(s.value("batch", 0));
      ms.phase = static_cast<plan::WorkPhase>(s.value("phase", 0));
      ms.precision = static_cast<flyx_dtype>(s.value("precision", int(FLYX_DT_BF16)));
      ms.device = static_cast<interfaces::WorkStage::Device>(s.value("device", 0));
      ms.kernel = s.value("kernel", std::string{});
      ms.placement_id = s.value("placement_id", std::string{});
      ms.cpu_threads = s.value("cpu_threads", 1);
      if (s.contains("dims") && s["dims"].is_object()) ms.dims = dims_from_json(s["dims"]);
      ms.fixed_rows = s.value("fixed_rows", 0);
      ms.fixed_context_pos = s.value("fixed_context_pos", 0);
      ms.context_independent = s.value("context_independent", false);
      ms.rows_interpolable = s.value("rows_interpolable", false);
      ms.host_memory_class = static_cast<plan::HostMemoryClass>(s.value("host_memory_class", 0));
      if (s.contains("points") && s["points"].is_array()) {
        for (const auto& jp : s["points"]) {
          if (!jp.is_object()) continue;
          plan::MeasurementSeries::Point p;
          p.rows = jp.value("rows", 0);
          p.context_pos = jp.value("context_pos", 0);
          p.context_length = jp.value("context_length", 0);
          p.work = jp.value("work", 0.0);
          p.min_ms = jp.value("min_ms", 0.0);
          p.max_ms = jp.value("max_ms", 0.0);
          p.sample_count = jp.value("sample_count", 0);
          p.bytes = jp.value("bytes", 0.0);
          p.sm_clock_mhz = jp.value("sm_clock_mhz", -1);
          p.mem_clock_mhz = jp.value("mem_clock_mhz", -1);
          ms.points.push_back(p);
        }
      }
      std::string diag;
      plan::insert_measurement_series(speed, ms, &diag);
    }
  }
}

}  // namespace

bool save_startup_measurements(const std::string& cache_dir, const std::string& key, const plan::SpeedTable& speed,
                               double event_overhead_ms, std::string* err) {
  if (cache_dir.empty() || key.empty()) return true;
  nlohmann::json j;
  j["version"] = 2;
  j["key"] = key;
  j["event_overhead_ms"] = event_overhead_ms;
  j["disk_read_bytes_per_ms"] = speed_value_to_json(speed.disk_read_bytes_per_ms);
  j["shared_ram_bytes_per_ms"] = speed_value_to_json(speed.shared_ram_bytes_per_ms);
  j["copy_start_ms"] = speed_value_to_json(speed.copy_start_ms);
  j["sync_ms"] = speed_value_to_json(speed.sync_ms);
  // Model-specific non-kernel measurements (graph_capture_ms, residency_series) are stored
  // separately in save_model_startup_measurements keyed by GPU + driver + build + model_id.

  j["measurement_series"] = measurement_series_json(speed, false);

  nlohmann::json cram = nlohmann::json::array();
  for (const auto& cp : speed.concurrent_ram_profiles) {
    cram.push_back({{"memory_class", int(cp.memory_class)},
                    {"cpu_threads", cp.cpu_threads},
                    {"probe_bytes", cp.probe_bytes},
                    {"cpu_solo_bytes_per_ms", cp.cpu_solo_bytes_per_ms},
                    {"dma_h2d_solo_bytes_per_ms", cp.dma_h2d_solo_bytes_per_ms},
                    {"dma_d2h_solo_bytes_per_ms", cp.dma_d2h_solo_bytes_per_ms},
                    {"concurrent_cpu_bytes_per_ms", cp.concurrent_cpu_bytes_per_ms},
                    {"concurrent_dma_h2d_bytes_per_ms", cp.concurrent_dma_h2d_bytes_per_ms},
                    {"concurrent_dma_d2h_bytes_per_ms", cp.concurrent_dma_d2h_bytes_per_ms},
                    {"concurrent_h2d_with_d2h_bytes_per_ms", cp.concurrent_h2d_with_d2h_bytes_per_ms},
                    {"concurrent_d2h_with_h2d_bytes_per_ms", cp.concurrent_d2h_with_h2d_bytes_per_ms},
                    {"sample_count", cp.sample_count},
                    {"scope", cp.scope}});
  }
  j["concurrent_ram_profiles"] = std::move(cram);

  const std::string path = startup_cache_path(cache_dir, key);
  if (!interfaces::write_file_atomic(os::to_path(path), j.dump())) {
    if (err) *err = "failed to write startup measurement cache: " + path;
    return false;
  }
  return true;
}

bool load_startup_measurements(const std::string& cache_dir, const std::string& key, plan::SpeedTable* speed,
                               double* event_overhead_ms_out, std::string* err) {
  if (!speed || cache_dir.empty() || key.empty()) return false;
  const std::string path = startup_cache_path(cache_dir, key);
  const auto text = interfaces::read_small_file(os::to_path(path), kMaxStartupCacheBytes);
  if (!text) return false;
  const auto j = nlohmann::json::parse(*text, nullptr, false);
  const int ver = j.is_object() ? j.value("version", 0) : 0;
  if (!j.is_object() || (ver != 1 && ver != 2) || j.value("key", std::string{}) != key) {
    if (err) *err = "startup cache key mismatch";
    return false;
  }

  plan::SpeedTable loaded;
  loaded.version = speed->version + 1;
  loaded.disk_read_bytes_per_ms = speed_value_from_json(j.value("disk_read_bytes_per_ms", nlohmann::json{}));
  loaded.shared_ram_bytes_per_ms = speed_value_from_json(j.value("shared_ram_bytes_per_ms", nlohmann::json{}));
  loaded.copy_start_ms = speed_value_from_json(j.value("copy_start_ms", nlohmann::json{}));
  loaded.sync_ms = speed_value_from_json(j.value("sync_ms", nlohmann::json{}));
  // Preserve any model-specific measurements already present; never load cross-model
  // graph_capture_ms, residency_series, or row_buffer lifecycle points from the shared GPU file.
  loaded.graph_capture_ms = speed->graph_capture_ms;
  loaded.residency_series = speed->residency_series;
  loaded.layout_independent_prefill_widths = speed->layout_independent_prefill_widths;
  loaded.row_buffer_alloc_points = speed->row_buffer_alloc_points;
  loaded.row_buffer_free_points = speed->row_buffer_free_points;
  loaded.serving_row_buffer_alloc_points = speed->serving_row_buffer_alloc_points;
  loaded.serving_row_buffer_free_points = speed->serving_row_buffer_free_points;

  load_measurement_series_json(j, loaded);
  if (j.contains("concurrent_ram_profiles") && j["concurrent_ram_profiles"].is_array()) {
    for (const auto& jc : j["concurrent_ram_profiles"]) {
      if (!jc.is_object()) continue;
      plan::ConcurrentRamProfile cp;
      cp.memory_class = static_cast<plan::HostMemoryClass>(jc.value("memory_class", 0));
      cp.cpu_threads = jc.value("cpu_threads", 1);
      cp.probe_bytes = jc.value("probe_bytes", 0.0);
      cp.cpu_solo_bytes_per_ms = jc.value("cpu_solo_bytes_per_ms", 0.0);
      cp.dma_h2d_solo_bytes_per_ms = jc.value("dma_h2d_solo_bytes_per_ms", 0.0);
      cp.dma_d2h_solo_bytes_per_ms = jc.value("dma_d2h_solo_bytes_per_ms", 0.0);
      cp.concurrent_cpu_bytes_per_ms = jc.value("concurrent_cpu_bytes_per_ms", 0.0);
      cp.concurrent_dma_h2d_bytes_per_ms = jc.value("concurrent_dma_h2d_bytes_per_ms", 0.0);
      cp.concurrent_dma_d2h_bytes_per_ms = jc.value("concurrent_dma_d2h_bytes_per_ms", 0.0);
      cp.concurrent_h2d_with_d2h_bytes_per_ms = jc.value("concurrent_h2d_with_d2h_bytes_per_ms", 0.0);
      cp.concurrent_d2h_with_h2d_bytes_per_ms = jc.value("concurrent_d2h_with_h2d_bytes_per_ms", 0.0);
      cp.sample_count = jc.value("sample_count", 0);
      cp.scope = jc.value("scope", std::string{});
      if (cp.sample_count >= 2 && cp.probe_bytes > 0.0) {
        loaded.concurrent_ram_profiles.push_back(std::move(cp));
      }
    }
  }

  *speed = std::move(loaded);
  if (event_overhead_ms_out) *event_overhead_ms_out = j.value("event_overhead_ms", 0.0);
  return true;
}

bool save_model_startup_measurements(const std::string& cache_dir, const std::string& model_key,
                                     const plan::SpeedTable& speed, std::string* err) {
  if (cache_dir.empty() || model_key.empty()) return true;
  nlohmann::json j;
  j["version"] = 1;
  j["key"] = model_key;
  j["measurement_series"] = measurement_series_json(speed, true);
  j["graph_capture_ms"] = speed_value_to_json(speed.graph_capture_ms);
  nlohmann::json res = nlohmann::json::array();
  for (const auto& rs : speed.residency_series) {
    nlohmann::json pts = nlohmann::json::array();
    for (const auto& p : rs.points) {
      pts.push_back(
          {{"bytes", p.bytes}, {"min_ms", p.min_ms}, {"max_ms", p.max_ms}, {"sample_count", p.sample_count}});
    }
    res.push_back({{"direction", int(rs.direction)}, {"points", std::move(pts)}});
  }
  j["residency_series"] = std::move(res);
  j["residency_probe_version"] = kResidencyProbeCacheVersion;
  auto encode_pts = [](const std::vector<plan::ResidencySeries::Point>& pts_in) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& p : pts_in) {
      arr.push_back({{"bytes", p.bytes}, {"min_ms", p.min_ms}, {"max_ms", p.max_ms}, {"sample_count", p.sample_count}});
    }
    return arr;
  };
  j["layout_independent_prefill_widths"] = speed.layout_independent_prefill_widths;
  j["row_buffer_alloc_points"] = encode_pts(speed.row_buffer_alloc_points);
  j["row_buffer_free_points"] = encode_pts(speed.row_buffer_free_points);
  j["serving_row_buffer_alloc_points"] = encode_pts(speed.serving_row_buffer_alloc_points);
  j["serving_row_buffer_free_points"] = encode_pts(speed.serving_row_buffer_free_points);
  const std::string path = model_startup_cache_path(cache_dir, model_key);
  if (!interfaces::write_file_atomic(os::to_path(path), j.dump())) {
    if (err) *err = "failed to write per-model startup cache: " + path;
    return false;
  }
  return true;
}

bool load_model_startup_measurements(const std::string& cache_dir, const std::string& model_key,
                                     plan::SpeedTable* speed, std::string* err) {
  if (!speed || cache_dir.empty() || model_key.empty()) return false;
  const std::string path = model_startup_cache_path(cache_dir, model_key);
  const auto text = interfaces::read_small_file(os::to_path(path), kMaxStartupCacheBytes);
  if (!text) return false;
  const auto j = nlohmann::json::parse(*text, nullptr, false);
  if (!j.is_object() || j.value("version", 0) != 1 || j.value("key", std::string{}) != model_key) {
    if (err) *err = "per-model startup cache key mismatch";
    return false;
  }
  load_measurement_series_json(j, *speed);
  speed->graph_capture_ms = speed_value_from_json(j.value("graph_capture_ms", nlohmann::json{}));
  speed->residency_series.clear();
  // Old probe caches kept a subset of the measured ladder and can omit every small intermediate move.
  if (j.value("residency_probe_version", 0) == kResidencyProbeCacheVersion &&
      j.contains("residency_series") && j["residency_series"].is_array()) {
    for (const auto& rs : j["residency_series"]) {
      if (!rs.is_object()) continue;
      const auto dir = static_cast<plan::ResidencySeries::Direction>(rs.value("direction", 0));
      if (rs.contains("points") && rs["points"].is_array()) {
        for (const auto& jp : rs["points"]) {
          if (!jp.is_object()) continue;
          std::string diag;
          plan::record_residency_point(*speed, dir, jp.value("bytes", 0.0), jp.value("min_ms", 0.0),
                                       jp.value("max_ms", 0.0), jp.value("sample_count", 0), &diag);
        }
      }
    }
  }
  speed->layout_independent_prefill_widths.clear();
  if (const auto it = j.find("layout_independent_prefill_widths"); it != j.end() && it->is_array()) {
    for (const auto& w : *it) {
      if (w.is_number_integer() && w.get<int64_t>() > 0 && w.get<int64_t>() <= std::numeric_limits<int>::max()) {
        speed->layout_independent_prefill_widths.push_back(w.get<int>());
      }
    }
  }
  speed->row_buffer_alloc_points.clear();
  speed->row_buffer_free_points.clear();
  speed->serving_row_buffer_alloc_points.clear();
  speed->serving_row_buffer_free_points.clear();
  auto decode_pts = [&](const char* field, bool is_free, bool serving = false) {
    if (!j.contains(field) || !j[field].is_array()) return;
    for (const auto& jp : j[field]) {
      if (!jp.is_object()) continue;
      std::string diag;
      plan::record_row_buffer_point(*speed, is_free, jp.value("bytes", 0.0), jp.value("min_ms", 0.0),
                                    jp.value("max_ms", 0.0), jp.value("sample_count", 0), &diag, serving);
    }
  };
  decode_pts("row_buffer_alloc_points", false);
  decode_pts("row_buffer_free_points", true);
  decode_pts("serving_row_buffer_alloc_points", false, true);
  decode_pts("serving_row_buffer_free_points", true, true);
  ++speed->version;
  return true;
}

bool save_round_distribution(const std::string& cache_dir, const std::string& key, const RoundDistribution& dist,
                             std::string* err) {
  if (cache_dir.empty() || key.empty()) return true;
  nlohmann::json j;
  j["version"] = 1;
  j["key"] = key;
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& e : dist.entries) {
    arr.push_back({{"round_width", e.round_width}, {"rounds", e.rounds}, {"accepted_tokens", e.accepted_tokens}});
  }
  j["entries"] = std::move(arr);
  const std::string path = round_dist_cache_path(cache_dir, key);
  if (!interfaces::write_file_atomic(os::to_path(path), j.dump())) {
    if (err) *err = "failed to write round distribution cache: " + path;
    return false;
  }
  return true;
}

bool load_round_distribution(const std::string& cache_dir, const std::string& key, RoundDistribution* dist,
                             std::string* err) {
  if (!dist || cache_dir.empty() || key.empty()) return false;
  const std::string path = round_dist_cache_path(cache_dir, key);
  const auto text = interfaces::read_small_file(os::to_path(path), kMaxStartupCacheBytes);
  if (!text) return false;
  const auto j = nlohmann::json::parse(*text, nullptr, false);
  if (!j.is_object() || j.value("version", 0) != 1 || j.value("key", std::string{}) != key) {
    if (err) *err = "round distribution cache key mismatch";
    return false;
  }
  RoundDistribution loaded;
  if (j.contains("entries") && j["entries"].is_array()) {
    for (const auto& item : j["entries"]) {
      if (!item.is_object()) continue;
      RoundDistributionEntry e;
      e.round_width = item.value("round_width", 0);
      e.rounds = item.value("rounds", uint64_t{0});
      e.accepted_tokens = item.value("accepted_tokens", uint64_t{0});
      if (e.round_width > 0 && e.rounds > 0) loaded.entries.push_back(e);
    }
  }
  *dist = std::move(loaded);
  return true;
}

bool validate_block_stage_sample(const BlockStageSample& sample, int min_repeats, double measured_event_overhead_ms,
                                 std::string* refusal_reason) {
  auto fail_msg = [&](const std::string& msg) {
    if (refusal_reason) *refusal_reason = msg;
    return false;
  };
  if (sample.crossed_kv_boundary) {
    return fail_msg("startup measurement refused: attention KV series crossed device/host KV boundary");
  }
  if (!sample.ok || sample.sample_count < min_repeats || sample.stages.empty()) {
    return fail_msg(!sample.error.empty() ? sample.error
                                          : "startup measurement refused: incomplete block stage sample");
  }
  if (!(sample.block_min_ms > 0) || !(sample.block_max_ms >= sample.block_min_ms)) {
    return fail_msg("startup measurement refused: invalid block event interval");
  }
  double sum_min = 0.0;
  double sum_max = 0.0;
  for (size_t i = 0; i < sample.stages.size(); ++i) {
    const auto& st = sample.stages[i];
    if (st.stage_id.empty()) {
      return fail_msg("startup measurement refused: empty stage_id in block sample");
    }
    for (size_t j = i + 1; j < sample.stages.size(); ++j) {
      if (st.stage_id == sample.stages[j].stage_id) {
        return fail_msg("startup measurement refused: duplicate stage_id '" + st.stage_id + "' in block sample");
      }
    }
    if (st.sample_count < min_repeats || !(st.min_ms >= 0.0) || !(st.max_ms >= st.min_ms)) {
      return fail_msg("startup measurement refused: invalid stage timing for '" + st.stage_id + "'");
    }
    sum_min += st.min_ms;
    sum_max += st.max_ms;
  }
  const double ov = std::max(0.0, std::max(measured_event_overhead_ms, sample.event_overhead_ms));
  const double tol = block_stage_sum_tolerance_ms(sample.stages.size(), ov);
  if (sample.max_sum_diff_ms > tol) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "startup measurement refused: block stage sum mismatch diff=%.4f ms > allowed %.4f ms "
                  "(n_stages=%zu event_overhead=%.5f ms)",
                  sample.max_sum_diff_ms, tol, sample.stages.size(), ov);
    return fail_msg(buf);
  }
  const double eff_sum_min = sample.sum_min_ms > 0 ? sample.sum_min_ms : sum_min;
  const double eff_sum_max = sample.sum_max_ms > 0 ? sample.sum_max_ms : sum_max;
  if (eff_sum_max < sample.block_min_ms - tol || eff_sum_min > sample.block_max_ms + tol) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "startup measurement refused: stage sum [%.4f, %.4f] ms incompatible with block [%.4f, %.4f] ms "
                  "(tol %.4f ms)",
                  eff_sum_min, eff_sum_max, sample.block_min_ms, sample.block_max_ms, tol);
    return fail_msg(buf);
  }
  return true;
}

StartupProbeOps make_backend_startup_probe_ops(const flyx_backend_api* api, flyx_bmodel* bm_for_residency,
                                               int experts_home, const flyx_model_desc* probe_model_desc,
                                               const flyx_open_options* probe_open_opts,
                                               std::function<int(const plan::KernelScope&)> find_rep_block,
                                               int probe_max_ctx, ResidencyHomeLayers home_layers) {
  (void)probe_model_desc;
  (void)probe_open_opts;
  StartupProbeOps ops;
  ops.now_ms = [] { return os::now_ms(); };
  ops.query_free_vram = [api, bm_for_residency]() -> uint64_t {
    if (api && bm_for_residency && api->memory) {
      flyx_memory_info mi{};
      if (api->memory(bm_for_residency, &mi) == 0) return mi.free;
    }
    if (api && api->probe) {
      flyx_device_info di{};
      if (api->probe(&di) == 0) return di.mem_free;
    }
    return 0;
  };

  ops.measure_pcie = [api](interfaces::WorkStage::Device dir, plan::HostMemoryClass mem_class, double bytes,
                           int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!flyx_backend_has_startup_probe(api) || !(bytes > 0)) {
      r.error = "PCIe byte-ladder probe requires ABI >= 90 backend startup_measure_pcie";
      return r;
    }
    const int32_t d_flag = (dir == interfaces::WorkStage::Device::pcie_d2h) ? 1 : 0;
    const int32_t pinned = (mem_class == plan::HostMemoryClass::pinned) ? 1 : 0;
    flyx_startup_point_result out{};
    if (api->startup_measure_pcie(d_flag, pinned, static_cast<uint64_t>(bytes), std::max(3, repeats), &out) != 0 ||
        !out.ok) {
      r.vram_skipped = out.vram_skipped != 0;
      r.error = out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_pcie failed");
      return r;
    }
    r.ok = true;
    r.min_ms = out.min_ms;
    r.max_ms = out.max_ms;
    r.measured_bytes = bytes;
    r.sample_count = out.sample_count;
    return r;
  };

  // Two-delta real residency probe via set_expert_residency: records exact {down.bytes, down.ms}
  // and {up.bytes, up.ms} directly from flyx_residency_cost, NEVER scaling rates onto synthetic sizes.
  struct SharedResidencySamples {
    struct Tier {
      double shrink_bytes = 0;
      uint32_t shrink_pages = 0;
      bool shrink_host_mirror = false;
      double shrink_min_ms = 0;
      double shrink_max_ms = 0;
      double grow_bytes = 0;
      uint32_t grow_pages = 0;
      bool grow_host_mirror = false;
      double grow_min_ms = 0;
      double grow_max_ms = 0;
      int graph_invalidations = 0;
      int sample_count = 0;
    };
    std::vector<Tier> tiers;  // whole measurements, smallest first
    double small_req_bytes[2] = {0.0, 0.0};  // requested bytes mapped to small tier per direction
    bool probed = false;
    bool probe_ok = false;
    std::string error;
  };
  auto res_cache = std::make_shared<SharedResidencySamples>();
  res_cache->tiers.resize(1);
  auto residency_point = [](const SharedResidencySamples::Tier& tier, plan::ResidencySeries::Direction dir) {
    const bool shrink = dir == plan::ResidencySeries::Direction::shrink;
    ProbePointResult r;
    r.ok = true;
    r.measured_bytes = shrink ? tier.shrink_bytes : tier.grow_bytes;
    r.measured_pages = shrink ? tier.shrink_pages : tier.grow_pages;
    r.host_mirror_present = shrink ? tier.shrink_host_mirror : tier.grow_host_mirror;
    r.graph_invalidations = tier.graph_invalidations;
    r.min_ms = shrink ? tier.shrink_min_ms : tier.grow_min_ms;
    r.max_ms = shrink ? tier.shrink_max_ms : tier.grow_max_ms;
    r.sample_count = tier.sample_count;
    return r;
  };

  ops.measure_residency = [api, bm_for_residency, experts_home_arg = experts_home, res_cache, residency_point,
                           home_layers = std::move(home_layers)](plan::ResidencySeries::Direction dir, double bytes,
                                                                 int repeats) -> ProbePointResult {
    ProbePointResult r;
    // Layer by layer, a change names how many of the layers that hold some of their experts on the device give them
    // up (each all of its own, in whole units): its size is the bytes of those layers, one layer's the smallest and
    // every layer's the largest.  A layer the load kept whole or put wholly on the host stays as loaded.
    const bool per_layer = !home_layers.counts.empty() && home_layers.apply != nullptr;
    int experts_home = experts_home_arg;
    std::vector<std::vector<size_t>> movable;  // layers moving together (one expert table's visits are one)
    if (per_layer) {
      std::map<int, size_t> of_group;
      for (size_t l = 0; l < home_layers.counts.size() && l < home_layers.experts.size(); ++l) {
        const bool can_move = home_layers.movable.empty() ? home_layers.counts[l] < home_layers.experts[l]
                                                         : home_layers.movable[l];
        if (home_layers.counts[l] <= 0 || !can_move) continue;
        const int g = l < home_layers.group.size() ? home_layers.group[l] : -1;
        if (g >= 0) {
          const auto [it, fresh] = of_group.try_emplace(g, movable.size());
          if (fresh) movable.emplace_back();
          movable[it->second].push_back(l);
        } else {
          movable.push_back({l});
        }
      }
      experts_home = int(movable.size());  // a "count" here is the number of such layers still holding theirs
    }
    // `partial`: the smallest change a plan can ask, one unit of experts off each layer of the first group, not all of them.
    auto set_residency = [&](int target, flyx_residency_cost* cost, bool partial = false) -> int {
      if (!per_layer) return api->set_expert_residency(bm_for_residency, target, cost);
      std::vector<int> counts = home_layers.counts;
      if (partial) {
        // The group whose unit is the fewest bytes: the least a plan can ask of the device.
        size_t pick = 0;
        for (size_t i = 1; i < movable.size() && !home_layers.unit_bytes.empty(); ++i) {
          const uint64_t a = movable[i].front() < home_layers.unit_bytes.size() ? home_layers.unit_bytes[movable[i].front()] : 0;
          const uint64_t b = movable[pick].front() < home_layers.unit_bytes.size() ? home_layers.unit_bytes[movable[pick].front()] : 0;
          if (a > 0 && (b == 0 || a < b)) pick = i;
        }
        for (size_t l : movable[pick]) {
          const int q = l < home_layers.quantum.size() ? std::max(1, home_layers.quantum[l]) : 1;
          counts[l] = std::max(0, counts[l] - q);
        }
        return home_layers.apply(counts, cost);
      }
      for (size_t i = size_t(std::max(0, target)); i < movable.size(); ++i)
        for (size_t l : movable[i]) counts[l] = 0;
      return home_layers.apply(counts, cost);
    };
    if (!api || !bm_for_residency || (!per_layer && !api->set_expert_residency) || experts_home <= 0 || !(bytes > 0)) {
      r.error = "residency probe unavailable";
      return r;
    }
    const int n = std::max(3, repeats);
    if (!res_cache->probed) {
      res_cache->probed = true;
      flyx_residency_cost cap{};
      const int capability = per_layer ? home_layers.apply(home_layers.counts, &cap)
                                       : api->set_expert_residency(bm_for_residency, -1, &cap);
      if (capability != 0) {
        res_cache->error = "backend refused residency capability query";
        r.error = res_cache->error;
        return r;
      }
      auto restore_home = [&]() {
        flyx_residency_cost noop{};
        return set_residency(experts_home, &noop) == 0;
      };
      auto run_delta = [&](int delta, SharedResidencySamples::Tier* out_t, int target_samples,
                           bool partial = false) -> bool {
        const int away = partial ? experts_home : std::max(0, experts_home - std::min(experts_home, delta));
        if (away == experts_home && !partial) return false;
        double s_min = std::numeric_limits<double>::infinity();
        double s_max = 0.0;
        double g_min = std::numeric_limits<double>::infinity();
        double g_max = 0.0;
        double s_bytes = 0.0, g_bytes = 0.0;
        uint32_t s_pages = 0, g_pages = 0;
        int got = 0;
        for (int rep = 0; rep < target_samples; ++rep) {
          flyx_residency_cost down{}, up{};
          if (set_residency(away, &down, partial) != 0) {
            log::info("flyx: residency probe: delta %d (to %d of %d) refused by the backend", delta, away, experts_home);
            (void)restore_home();
            return false;
          }
          if (set_residency(experts_home, &up) != 0) {
            log::info("flyx: residency probe: delta %d, change back refused by the backend", delta);
            return false;
          }
          const double shrink_ms = down.ms - down.host_materialize_ms;
          if (down.pages <= 0 || down.bytes == 0 || up.bytes == 0 || !(shrink_ms > 0) || !(up.ms > 0)) {
            log::info("flyx: residency probe: delta %d moved %u pages, %llu bytes down, %llu up", delta,
                      unsigned(down.pages), (unsigned long long)down.bytes, (unsigned long long)up.bytes);
            return false;
          }
          if (s_bytes > 0 && (double(down.bytes) != s_bytes || double(up.bytes) != g_bytes)) {
            log::info("flyx: residency probe: delta %d moved %llu then %llu bytes down", delta,
                      (unsigned long long)s_bytes, (unsigned long long)down.bytes);
            return false;
          }
          s_bytes = double(down.bytes);
          g_bytes = double(up.bytes);
          s_pages = down.pages;
          g_pages = up.pages;
          s_min = std::min(s_min, shrink_ms);
          s_max = std::max(s_max, shrink_ms);
          g_min = std::min(g_min, up.ms);
          g_max = std::max(g_max, up.ms);
          ++got;
        }
        if (got < target_samples || !(s_bytes > 0) || !(g_bytes > 0)) return false;
        out_t->shrink_bytes = s_bytes;
        out_t->shrink_pages = s_pages;
        out_t->shrink_host_mirror = (s_bytes < g_bytes);
        out_t->shrink_min_ms = s_min;
        out_t->shrink_max_ms = s_max;
        out_t->grow_bytes = g_bytes;
        out_t->grow_pages = g_pages;
        out_t->grow_host_mirror = false;
        out_t->grow_min_ms = g_min;
        out_t->grow_max_ms = g_max;
        // Mapped VMM page relocation keeps virtual addresses stable (0 graph invalidations).
        out_t->graph_invalidations = 0;
        out_t->sample_count = got;
        return true;
      };

      // 1. Discover smallest delta that moves >= 1 VMM page.
      int small_d = 0;
      // A plan may ask less than a whole layer group's experts: one unit of them is the smallest change, and the series
      // is only read between its points, so the small tier is that change where the backend takes it.
      const bool unit_small = per_layer && !movable.empty() && !home_layers.quantum.empty() &&
                              run_delta(1, &res_cache->tiers[0], n, /*partial=*/true);
      if (unit_small) {
        flyx_residency_cost noop{};
        (void)set_residency(experts_home, &noop);
      }
      for (int try_d = 1; !unit_small && try_d <= experts_home; try_d *= 2) {
        const int away = std::max(0, experts_home - try_d);
        flyx_residency_cost down{}, up{};
        if (set_residency(away, &down) != 0) {
          log::info("flyx: residency probe: moving %d of %d layers' experts away refused by the backend", try_d,
                    experts_home);
          (void)restore_home();
          break;
        }
        const bool restored = (set_residency(experts_home, &up) == 0);
        if (!restored) break;
        if (down.pages > 0 && down.bytes > 0) {
          small_d = try_d;
          break;
        }
      }
      if (!unit_small && (small_d <= 0 || !run_delta(small_d, &res_cache->tiers[0], n))) {
        res_cache->error = "residency small_delta probe failed to move any page";
        r.error = res_cache->error;
        return r;
      }

      // Find the largest round trip the host can hold. If the full delta fails, bisect the attempted
      // cumulative placement instead of keeping the first successful half as the price ceiling.
      SharedResidencySamples::Tier large;
      int largest = experts_home;
      bool large_measured = run_delta(largest, &large, 2);
      if (!large_measured && restore_home()) {
        int refused = largest;
        largest = 0;
        while (refused - largest > 1) {
          const int delta = largest + (refused - largest) / 2;
          SharedResidencySamples::Tier trial;
          if (run_delta(delta, &trial, 1)) largest = delta;
          else if (restore_home()) refused = delta;
          else {
            r.error = res_cache->error = "residency probe could not restore its opening layout";
            return r;
          }
        }
        large_measured = largest > 0 && run_delta(largest, &large, 2);
      }
      if (!large_measured ||
          large.shrink_bytes <= res_cache->tiers[0].shrink_bytes || large.grow_bytes <= res_cache->tiers[0].grow_bytes) {
        (void)restore_home();
        res_cache->error = "residency large_delta probe failed to produce a distinct larger byte size";
        r.error = res_cache->error;
        return r;
      }
      if (per_layer) {
        // Sample small request loans before sampling fractions of the full movable range.
        std::vector<int> deltas{1, 2, 3};
        for (int part = 1; part <= 3; ++part) {
          deltas.push_back((largest * part + 3) / 4);
        }
        std::sort(deltas.begin(), deltas.end());
        deltas.erase(std::unique(deltas.begin(), deltas.end()), deltas.end());
        for (int delta : deltas) {
          if (delta <= small_d || delta >= largest) continue;
          SharedResidencySamples::Tier middle;
          if (run_delta(delta, &middle, 2)) {
            const auto& previous = res_cache->tiers.back();
            if (middle.shrink_bytes > previous.shrink_bytes && middle.grow_bytes > previous.grow_bytes)
              res_cache->tiers.push_back(middle);
          } else if (!restore_home()) {
            r.error = res_cache->error = "residency probe could not restore its opening layout";
            return r;
          }
        }
      }
      res_cache->tiers.push_back(large);
      res_cache->probe_ok = true;
    }

    if (!res_cache->probe_ok) {
      r.error = res_cache->error;
      return r;
    }
    const size_t di = (dir == plan::ResidencySeries::Direction::shrink) ? 0u : 1u;
    size_t ti = 0;
    if (res_cache->small_req_bytes[di] <= 0.0) {
      res_cache->small_req_bytes[di] = bytes;
      ti = 0;
    } else if (std::abs(bytes - res_cache->small_req_bytes[di]) <= res_cache->small_req_bytes[di] * 0.05) {
      ti = 0;
    } else {
      ti = per_layer
               ? size_t(std::lower_bound(res_cache->tiers.begin(), res_cache->tiers.end(), bytes,
                                        [&](const auto& tier, double size) {
                                          return (di == 0 ? tier.shrink_bytes : tier.grow_bytes) < size;
                                        }) - res_cache->tiers.begin())
               : res_cache->tiers.size() - 1;
      ti = std::min(ti, res_cache->tiers.size() - 1);
    }
    return residency_point(res_cache->tiers[ti], dir);
  };
  ops.measure_residency_ladder = [probe = ops.measure_residency, res_cache, residency_point](
                                    plan::ResidencySeries::Direction dir, double smallest, int repeats) {
    ProbePointResult first = probe(dir, smallest, repeats);
    if (!first.ok) return std::vector<ProbePointResult>{std::move(first)};
    std::vector<ProbePointResult> points;
    points.reserve(res_cache->tiers.size());
    for (const auto& tier : res_cache->tiers) points.push_back(residency_point(tier, dir));
    return points;
  };

  ops.measure_kernel = [api, bm_for_residency](const plan::KernelScope& scope, int rows, int context_pos,
                                               int repeats, uint64_t) -> ProbePointResult {
    (void)context_pos;
    ProbePointResult r;
    if (!flyx_backend_has_startup_probe(api)) {
      r.error = "kernel startup probe requires ABI >= 90 backend startup probe";
      return r;
    }
    if (scope.device == interfaces::WorkStage::Device::cpu) {
      if (!bm_for_residency) {
        r.error = "startup_measure_cpu_moe requires an open backend model";
        return r;
      }
      flyx_startup_point_result out{};
      if (api->startup_measure_cpu_moe(bm_for_residency, -1, rows, scope.cpu_threads, std::max(3, repeats), &out) !=
              0 ||
          !out.ok) {
        r.vram_skipped = out.vram_skipped != 0;
        r.error = out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_cpu_moe failed");
        return r;
      }
      r.ok = true;
      r.min_ms = out.min_ms;
      r.max_ms = out.max_ms;
      r.sample_count = out.sample_count;
      return r;
    }
    r.error = "GPU KernelScope probing requires measure_block_stages (device-event representative block timer)";
    return r;
  };

  ops.measure_graph_capture = [api, bm_for_residency](int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!flyx_backend_has_startup_probe(api) || !bm_for_residency) {
      r.error = "full-model graph capture probe requires ABI >= 90 backend startup probe";
      return r;
    }
    flyx_startup_point_result out{};
    if (api->startup_measure_graph_capture(bm_for_residency, std::max(3, repeats), &out) != 0 || !out.ok) {
      r.vram_skipped = out.vram_skipped != 0;
      r.error =
          out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_graph_capture failed");
      return r;
    }
    r.ok = true;
    r.min_ms = out.min_ms;
    r.max_ms = out.max_ms;
    r.sample_count = out.sample_count;
    return r;
  };

  ops.measure_event_overhead = [api](int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!flyx_backend_has_startup_probe(api)) {
      r.error = "event overhead probe requires ABI >= 90 backend startup probe";
      return r;
    }
    flyx_startup_point_result out{};
    if (api->startup_measure_event_overhead(std::max(10, repeats), &out) != 0 || !out.ok) {
      r.error =
          out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_event_overhead failed");
      return r;
    }
    r.ok = true;
    r.min_ms = out.min_ms;
    r.max_ms = out.max_ms;
    r.sample_count = out.sample_count;
    return r;
  };

  if (flyx_backend_has_concurrent_ram_probe(api)) {
    ops.measure_concurrent_ram = [api](plan::HostMemoryClass mem_class, uint64_t bytes, int cpu_threads,
                                       int repeats) -> std::optional<plan::ConcurrentRamProfile> {
      const int32_t pinned = (mem_class == plan::HostMemoryClass::pinned) ? 1 : 0;
      flyx_startup_concurrent_ram_result res{};
      if (api->startup_measure_concurrent_ram(pinned, bytes, std::max(1, cpu_threads), std::max(3, repeats), &res) !=
              0 ||
          !res.ok || res.sample_count < 2 || res.probe_bytes == 0) {
        return std::nullopt;
      }
      const double b = double(res.probe_bytes);
      plan::ConcurrentRamProfile cp;
      cp.memory_class = mem_class;
      cp.cpu_threads = res.cpu_threads;
      cp.probe_bytes = b;
      cp.cpu_solo_bytes_per_ms = res.cpu_solo_ms > 0.0 ? b / res.cpu_solo_ms : 0.0;
      cp.dma_h2d_solo_bytes_per_ms = res.dma_h2d_solo_ms > 0.0 ? b / res.dma_h2d_solo_ms : 0.0;
      cp.dma_d2h_solo_bytes_per_ms = res.dma_d2h_solo_ms > 0.0 ? b / res.dma_d2h_solo_ms : 0.0;
      const double conc_cpu_ms = std::max(res.concurrent_cpu_h2d_cpu_ms, res.concurrent_cpu_d2h_cpu_ms);
      cp.concurrent_cpu_bytes_per_ms = conc_cpu_ms > 0.0 ? b / conc_cpu_ms : 0.0;
      cp.concurrent_dma_h2d_bytes_per_ms =
          res.concurrent_cpu_h2d_dma_ms > 0.0 ? b / res.concurrent_cpu_h2d_dma_ms : 0.0;
      cp.concurrent_dma_d2h_bytes_per_ms =
          res.concurrent_cpu_d2h_dma_ms > 0.0 ? b / res.concurrent_cpu_d2h_dma_ms : 0.0;
      cp.concurrent_h2d_with_d2h_bytes_per_ms =
          res.concurrent_h2d_d2h_h2d_ms > 0.0 ? b / res.concurrent_h2d_d2h_h2d_ms : 0.0;
      cp.concurrent_d2h_with_h2d_bytes_per_ms =
          res.concurrent_h2d_d2h_d2h_ms > 0.0 ? b / res.concurrent_h2d_d2h_d2h_ms : 0.0;
      cp.sample_count = res.sample_count;
      cp.scope = std::string("concurrent_ram_") + (pinned ? "pinned" : "pageable") + "_t" +
                 std::to_string(res.cpu_threads);
      return cp;
    };
  }
  if (find_rep_block && flyx_backend_has_startup_probe(api) && api->startup_measure_stages && bm_for_residency) {
    auto clocks = std::make_shared<std::vector<StartupClockObservation>>();
    auto steady_clocks = std::make_shared<flyx_startup_gpu_clocks>(flyx_startup_gpu_clocks{-1, -1});
    ops.take_clock_observations = [clocks] {
      std::vector<StartupClockObservation> out;
      out.swap(*clocks);
      return out;
    };
    auto measure_stages = [api, bm_for_residency, clocks, steady_clocks](const char* scope,
        const flyx_startup_stage_req& req, flyx_startup_stages_result& out, BlockStageSample& sample) {
      if (!flyx_backend_has_startup_clocked_stages(api)) {
        const int rc = api->startup_measure_stages(bm_for_residency, &req, &out);
        flyx_device_stats stats{};
        if (api->device_stats && api->device_stats(&stats) == 0) {
          sample.sm_clock_mhz = stats.sm_clock_mhz;
          sample.mem_clock_mhz = stats.mem_clock_mhz;
        }
        return rc;
      }
      StartupClockObservation obs;
      obs.scope = scope;
      obs.request = req;
      obs.report.steady = *steady_clocks;
      const auto record = [](void* data, const flyx_startup_clock_sample* reading) {
        static_cast<StartupClockObservation*>(data)->samples.push_back(*reading);
      };
      const int rc = api->startup_measure_clocked_stages(bm_for_residency, &req, &out, &obs.report, record, &obs);
      *steady_clocks = obs.report.steady;
      const auto reduce = [](int& current, int value) {
        if (value > 0) current = current > 0 ? std::min(current, value) : value;
      };
      for (const auto& value : obs.samples) {
        if (value.accepted != 1) continue;
        for (const auto clocks : {value.before, value.after}) {
          reduce(sample.sm_clock_mhz, clocks.sm_clock_mhz);
          reduce(sample.mem_clock_mhz, clocks.mem_clock_mhz);
        }
      }
      if (!obs.samples.empty() || obs.report.warmup_ms > 0) clocks->push_back(std::move(obs));
      return rc;
    };
    ops.query_width_room = [api, bm_for_residency](int width) -> std::optional<StartupWidthRoom> {
      if (flyx_backend_has_prefill_workspace_budget(api)) {
        const auto room = query_prefill_workspace(api, bm_for_residency, width,
                                                  interfaces::PrefillOrder::pass_by_pass);
        if (!room) return std::nullopt;
        return StartupWidthRoom{width, room->workspace_bytes, room->workspace_budget_bytes};
      }
      flyx_startup_stage_req req{};
      req.block_index = -1;
      req.rows = width;
      req.force_round = FLYX_STARTUP_WIDTH_ROOM;
      flyx_startup_stages_result out{};
      if (api->startup_measure_stages(bm_for_residency, &req, &out) != 0 || !out.ok) return std::nullopt;
      return StartupWidthRoom{width, std::bit_cast<uint64_t>(out.block_min_ms),
                              std::bit_cast<uint64_t>(out.block_max_ms)};
    };
    ops.measure_pass_work = [api, measure_stages](int mode, int block, int rows, int context_pos, int repeats) {
      flyx_startup_stage_req req{};
      req.block_index = block;
      req.rows = rows;
      req.context_pos = context_pos;
      req.repeats = repeats;
      req.force_round = mode;
      flyx_startup_stages_result out{};
      BlockStageSample sample;
      if (measure_stages("pass_work", req, out, sample) != 0 || !out.ok) {
        sample.error = api->last_error ? api->last_error() : "fixed work probe failed";
        return sample;
      }
      sample.ok = true;
      for (int i = 0; i < out.n_stages && i < 16; ++i) {
        const auto& s = out.stages[i];
        sample.stages.push_back({s.stage_id, s.min_ms, s.max_ms, s.sample_count, {}});
      }
      return sample;
    };
    auto run_stage_probe = [api, find_rep_block, probe_max_ctx, measure_stages](
                               int force_round, const plan::KernelScope& lead_scope,
                               const std::vector<std::string>& expected_stage_ids, int rows, int context_pos,
                               int repeats) -> BlockStageSample {
      BlockStageSample sample;
      const int rep_block = find_rep_block(lead_scope);
      if (rep_block < 0) {
        sample.error = "no representative block found";
        return sample;
      }
      flyx_startup_stage_req req{};
      req.block_index = rep_block;
      req.rows = rows;
      req.context_pos = std::max(0, context_pos);
      req.repeats = std::max(3, repeats);
      req.force_round = force_round;
      req.fused = 1;
      req.residual_bank_depth = lead_scope.dims.residual_bank_depth;
      req.loop_bank_depth = lead_scope.dims.loop_bank_depth;
      const bool single_stage = (expected_stage_ids.size() == 1);
      if (single_stage && expected_stage_ids[0] == "moe_merge") {
        req.bypass_cold_cpu = 2;
        if (context_pos < 0) req.context_pos = -context_pos;  // partial top_k override for moe_merge
      } else if (single_stage && expected_stage_ids[0] == "moe_gpu_act") {
        req.bypass_cold_cpu = 3;
      } else if (single_stage && expected_stage_ids[0] == "moe_router") {
        req.bypass_cold_cpu = 4;
      } else if (single_stage && expected_stage_ids[0] == "moe_gpu" && context_pos < 0) {
        req.bypass_cold_cpu = 10 + (-context_pos);  // partial top_k override for moe_gpu
        req.context_pos = 0;
      } else {
        req.bypass_cold_cpu = 1;
      }
      const int ctx_need = std::max(probe_max_ctx, std::max(0, context_pos) + rows + FLYX_MAX_ROWS + 64);
      req.probe_max_ctx = ctx_need;
      flyx_startup_stages_result out{};
      if (measure_stages(lead_scope.kernel.c_str(), req, out, sample) != 0) {
        sample.error = api->last_error ? api->last_error() : "startup_measure_stages failed";
        return sample;
      }
      sample.vram_skipped = (out.vram_skipped != 0);
      sample.crossed_kv_boundary = (out.crossed_kv_boundary != 0);
      sample.block_min_ms = out.block_min_ms;
      sample.block_max_ms = out.block_max_ms;
      sample.sum_min_ms = out.sum_min_ms;
      sample.sum_max_ms = out.sum_max_ms;
      sample.max_sum_diff_ms = out.max_sum_diff_ms;
      sample.event_overhead_ms = out.event_overhead_ms;
      sample.sample_count = out.sample_count;
      if (out.error[0]) sample.error = out.error;
      for (int32_t i = 0; i < out.n_stages && i < 16; ++i) {
        BlockStageSample::Stage st;
        st.stage_id = out.stages[i].stage_id;
        if ((st.stage_id == "hc_mix" || st.stage_id == "hc_scatter") && single_stage) {
          st.stage_id = expected_stage_ids[0];
        }
        st.min_ms = out.stages[i].min_ms;
        st.max_ms = out.stages[i].max_ms;
        st.sample_count = out.stages[i].sample_count;
        if (out.stages[i].executed_kernel[0]) st.executed_kernel = out.stages[i].executed_kernel;
        sample.stages.push_back(std::move(st));
      }
      sample.ok = (out.ok != 0);
      return sample;
    };
    ops.measure_block_stages = [run_stage_probe](const plan::KernelScope& lead, const std::vector<std::string>& ids,
                                                 int r, int ctx, int rep, uint64_t) {
      return run_stage_probe((r <= FLYX_MAX_ROWS) ? 1 : 0, lead, ids, r, ctx, rep);
    };
    ops.measure_fused_block_stages = [run_stage_probe](const plan::KernelScope& lead,
                                                       const std::vector<std::string>& ids, int r, int ctx, int rep,
                                                       uint64_t) {
      return run_stage_probe(2, lead, ids, r, ctx, rep);
    };
  }
  return ops;
}

bool run_startup_measurement(const ScopesToMeasure& scopes, const StartupProbeOps& ops,
                             const StartupMeasurementOptions& opts, plan::SpeedTable* speed,
                             StartupMeasurementReport* report) {
  if (!speed || !report) return false;
  *report = StartupMeasurementReport{};
  struct ClockObservations {
    const StartupProbeOps& probes;
    StartupMeasurementReport& report;
    ~ClockObservations() {
      if (probes.take_clock_observations) report.clock_observations = probes.take_clock_observations();
    }
  } record_clocks{ops, *report};
  report->branch_points = scopes.branch_points;
  const auto now_fn = ops.now_ms ? ops.now_ms : []() { return os::now_ms(); };
  const double start_ms = now_fn();
  // Machine load over the measurement window, named in any refusal: a stage-sum mismatch under a loaded
  // machine (concurrent builds/workers delaying event timing) is a different fact from a quiet-machine
  // mismatch, and the refusal text must say which it was. Real clock/CPU counters, not the probe clock.
  const double load_wall0_ms = os::now_ms();
  const double load_cpu0_s = os::system_cpu_seconds();
  const auto machine_load_text = [&]() -> std::string {
    const double wall_s = (os::now_ms() - load_wall0_ms) / 1000.0;
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    double pct = 0.0;
    if (wall_s > 0.001) {
      pct = 100.0 * (os::system_cpu_seconds() - load_cpu0_s) / (wall_s * double(cores));
      pct = std::clamp(pct, 0.0, 100.0);
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "machine load ~%.0f%% cpu over %u cores during measurement", pct, cores);
    return buf;
  };
  const int repeats = std::max(3, opts.repeats);
  const double budget_ms = std::min(kMaxStartupBudgetMs, std::max(1.0, opts.budget_ms));

  const std::string cache_key = startup_cache_key(opts.cache_id);
  const std::string model_cache_key = model_startup_cache_key(opts.cache_id);
  if (!opts.cache_dir.empty() && !cache_key.empty()) {
    double cached_event_ms = 0.0;
    if (load_startup_measurements(opts.cache_dir, cache_key, speed, &cached_event_ms)) {
      report->loaded_from_cache = true;
      if (cached_event_ms >= 0) report->event_overhead_ms = cached_event_ms;
    }
    if (!model_cache_key.empty()) {
      (void)load_model_startup_measurements(opts.cache_dir, model_cache_key, speed);
    }
  }

  auto index = plan::build_measurement_series_index(*speed);
  auto budget_ok = [&]() {
    if (now_fn() - start_ms >= budget_ms) {
      report->budget_exhausted = true;
      return false;
    }
    return true;
  };

  if (ops.query_width_room) {
    for (int width : opts.legal_widths) {
      auto room = ops.query_width_room(width);
      if (!room) continue;
      room->available_bytes -= std::min(room->available_bytes, opts.committed_sequence_device_bytes);
      if (room->shortfall_bytes() > 0) report->width_shortfalls.push_back(*room);
    }
  }
  const auto width_skipped = [&](int rows) {
    return std::any_of(report->width_shortfalls.begin(), report->width_shortfalls.end(),
                       [rows](const auto& room) { return room.width == rows; });
  };
  for (const auto& point : scopes.pass_layers) {
    const bool varies_context = point.context_pos >= 0;
    const int ctx = std::max(0, point.context_pos);
    const auto cached = [&](const auto& stage) {
      return has_kernel_point(index, plan::BatchKind::single, stage.scope, varies_context, point.rows, ctx, repeats,
                              stage.work);
    };
    if (std::all_of(point.stages.begin(), point.stages.end(), cached)) {
      ++report->scopes_reused_from_cache;
      continue;
    }
    BlockStageSample sample;
    if (budget_ok() && ops.measure_pass_work)
      sample = ops.measure_pass_work(point.mode, point.block, point.rows,
                                     varies_context ? ctx : int(point.round), repeats);
    for (const auto& stage : point.stages) {
      if (cached(stage)) continue;
      const auto measured = std::find_if(sample.stages.begin(), sample.stages.end(),
                                         [&](const auto& item) { return item.stage_id == stage.stage_id; });
      if (!sample.ok || measured == sample.stages.end() || measured->sample_count < repeats) {
        // The resident graph is an optional alternative to the measured
        // stage schedule. It can be unavailable, for example under VRAM pressure.
        if (!varies_context)
          report->missing_scopes.push_back(format_kernel_scope(stage.scope, point.rows, ctx) + " " + sample.error);
        continue;
      }
      plan::MeasurementSeries series;
      series.kernel = stage.scope.kernel;
      series.dims = stage.scope.dims;
      series.precision = stage.scope.precision;
      series.phase = point.round ? plan::WorkPhase::decode : plan::WorkPhase::prefill;
      series.context_independent = !varies_context;
      if (varies_context) {
        series.varies = plan::MeasurementSeries::Varies::context_length;
        series.fixed_rows = point.rows;
      }
      series.points.push_back({point.rows, ctx, ctx, stage.work, measured->min_ms, measured->max_ms,
                               measured->sample_count, 0, sample.sm_clock_mhz, sample.mem_clock_mhz});
      plan::insert_measurement_series(*speed, series, nullptr);
      ++report->scopes_measured;
      ++speed->version;
    }
  }
  index = plan::build_measurement_series_index(*speed);

  // 0. Measure device event overhead on an empty stream BEFORE block stage probes so Rule 1 sum check uses it.
  if (scopes.measure_event_overhead && report->event_overhead_ms <= 0.0) {
    if (!ops.measure_event_overhead) {
      report->missing_scopes.push_back("event_overhead_ms");
    } else if (budget_ok()) {
      const ProbePointResult pr = ops.measure_event_overhead(std::max(10, repeats));
      if (pr.ok && pr.sample_count >= repeats && pr.max_ms >= 0) {
        report->event_overhead_ms = pr.max_ms;
        if (!plan::is_measured_fixed_cost(speed->sync_ms)) {
          speed->sync_ms = {pr.max_ms, plan::TimeCountedBy::measurement, pr.sample_count, "event_sync", false,
                            std::max(0.0, pr.max_ms - pr.min_ms)};
          ++speed->version;
        }
      } else {
        report->missing_scopes.push_back("event_overhead_ms");
      }
    }
  }

  std::vector<plan::BatchKind> batch_kinds{plan::BatchKind::single};
  if (opts.measure_fused_decode) batch_kinds.push_back(plan::BatchKind::fused_decode);

  for (const plan::BatchKind target_batch : batch_kinds) {
    const int row_cap = (target_batch == plan::BatchKind::fused_decode) ? FLYX_MAX_ROWS : std::numeric_limits<int>::max();
    const plan::WorkPhase ms_phase =
        (target_batch == plan::BatchKind::fused_decode) ? plan::WorkPhase::decode : plan::WorkPhase::prefill;
    const auto& block_probe_fn =
        (target_batch == plan::BatchKind::fused_decode) ? ops.measure_fused_block_stages : ops.measure_block_stages;

  // 1. Measure missing KernelScope points.
  //    When block_probe_fn is provided for GPU scopes, probe each structural block once per (r, ctx)
  //    to obtain per-stage CUDA event timings and enforce Rule 1 stage-sum verification and Rule 5 KV boundary check.
  std::vector<bool> entry_handled(scopes.kernels.size(), false);
  if (block_probe_fn) {
    struct BlockGroup {
      std::vector<size_t> indices;
      bool depends_on_context = false;
      std::vector<int> rows;
    };
    auto block_group_key = [](const ScopesToMeasure::KernelEntry& ke) -> std::string {
      const auto& d = ke.scope.dims;
      if (d.weight_storage_block >= 0)
        return "block=" + std::to_string(d.weight_storage_block) + "|precision=" + std::to_string(ke.scope.precision);
      // Group stages belonging to the same block execution (attention/gdn, hc, ple, moe, mlp).
      std::string kind = "other";
      const std::string& sid = ke.stage_id;
      if (sid == "hc_attn_mix" || sid == "hc_ffn_mix" || sid == "hc_attn_scatter" || sid == "hc_ffn_scatter") {
        kind = sid;
      } else if (sid.rfind("hc_attn", 0) == 0) kind = "hc_attn";
      else if (sid.rfind("hc_ffn", 0) == 0) kind = "hc_ffn";
      else if (sid == "ple") kind = "ple";
      else if (sid.rfind("gdn_", 0) == 0) kind = "gdn";
      else if (sid.rfind("attn_", 0) == 0 || sid == "qsa_index") kind = "attn";
      else if (sid == "moe_merge") kind = "moe_merge";
      else if (sid == "moe_gpu_act") kind = "moe_gpu_act";
      else if (sid == "moe_router") kind = "moe_router";
      else if (sid.rfind("moe_", 0) == 0) kind = "moe";
      else if (sid == "ffn") kind = "ffn";
      char buf[320];
      std::snprintf(buf, sizeof(buf), "%s|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d", kind.c_str(), d.hidden,
                    d.inter, d.n_heads, d.n_kv, d.head_dim, d.sliding_window, d.qsa_keep, d.qsa_group, d.gdn_nk,
                    d.gdn_dv, d.n_experts, d.expert_inter, d.hc_streams, d.ple_embed, int(ke.scope.precision));
      std::string key = buf;
      if (kind == "attn") {
        key += "|" + std::to_string(d.attn_qkv_bytes) + "|" + std::to_string(d.attn_o_bytes);
      } else if (kind.rfind("moe", 0) == 0) {
        key += "|" + std::to_string(d.moe_expert_one_bytes);
      }
      return key + "|" + std::to_string(d.residual_bank_depth) + "|" + std::to_string(d.loop_rank) +
             "|" + std::to_string(d.loop_bank_depth);
    };

    std::vector<std::pair<std::string, BlockGroup>> groups;
    for (size_t ki = 0; ki < scopes.kernels.size(); ++ki) {
      const auto& ke = scopes.kernels[ki];
      if (ke.scope.device != interfaces::WorkStage::Device::gpu || ke.stage_id.empty()) continue;
      entry_handled[ki] = true;
      const auto& kr = ke.rows.empty() ? scopes.rows : ke.rows;
      std::vector<int> filtered_rows;
      for (int r : kr) {
        if (r <= row_cap && !width_skipped(r)) filtered_rows.push_back(r);
      }
      if (filtered_rows.empty()) continue;
      const std::string gk = block_group_key(ke);
      auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& p) { return p.first == gk; });
      if (it == groups.end()) {
        BlockGroup bg;
        bg.indices.push_back(ki);
        bg.depends_on_context = ke.depends_on_context;
        bg.rows = std::move(filtered_rows);
        groups.emplace_back(gk, std::move(bg));
      } else {
        it->second.indices.push_back(ki);
        it->second.depends_on_context = it->second.depends_on_context || ke.depends_on_context;
        for (int r : filtered_rows) {
          if (std::find(it->second.rows.begin(), it->second.rows.end(), r) == it->second.rows.end()) {
            it->second.rows.push_back(r);
          }
        }
        std::sort(it->second.rows.begin(), it->second.rows.end());
      }
    }

    using ScopedPoints = std::vector<std::vector<std::vector<plan::MeasurementSeries::Point>>>;
    std::vector<ScopedPoints> group_points(groups.size());
    std::vector<int> group_rows;
    for (size_t group = 0; group < groups.size(); ++group) {
      const auto& [gk, bg] = groups[group];
      if (target_batch == plan::BatchKind::single &&
          std::find(report->signature_classes.begin(), report->signature_classes.end(), gk) ==
              report->signature_classes.end()) {
        report->signature_classes.push_back(gk);
      }
      auto& per_entry_alias_pts = group_points[group];
      per_entry_alias_pts.resize(bg.indices.size());
      group_rows.insert(group_rows.end(), bg.rows.begin(), bg.rows.end());
      for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
        const auto& ke = scopes.kernels[bg.indices[gi]];
        const size_t n_al = std::max<size_t>(1, ke.aliases.size());
        per_entry_alias_pts[gi].resize(n_al);
      }
    }
    std::sort(group_rows.begin(), group_rows.end());
    group_rows.erase(std::unique(group_rows.begin(), group_rows.end()), group_rows.end());

    // Reuse the layout made for this width across all blocks and contexts before widening again.
    for (int r : group_rows) {
      for (size_t group = 0; group < groups.size(); ++group) {
        const auto& [gk, bg] = groups[group];
        if (std::find(bg.rows.begin(), bg.rows.end(), r) == bg.rows.end()) continue;
        auto& per_entry_alias_pts = group_points[group];
        const std::vector<int> ctxs = bg.depends_on_context ? scopes.context_points : std::vector<int>{0};
        for (int ctx : ctxs) {
          std::vector<size_t> active_gi;
          std::vector<std::string> active_stage_ids;
          bool any_missing = false;
          for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
            const auto& ke = scopes.kernels[bg.indices[gi]];
            const auto& kr = ke.rows.empty() ? scopes.rows : ke.rows;
            if (std::find(kr.begin(), kr.end(), r) == kr.end()) continue;
            if (!ke.depends_on_context && ctx != 0) continue;
            if (ke.depends_on_context && !ke.context_points.empty() &&
                std::find(ke.context_points.begin(), ke.context_points.end(), ctx) == ke.context_points.end()) {
              continue;
            }
            active_gi.push_back(gi);
            if (std::find(active_stage_ids.begin(), active_stage_ids.end(), ke.stage_id) == active_stage_ids.end())
              active_stage_ids.push_back(ke.stage_id);
            std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
            if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
            for (const auto& al : aliases) {
              plan::KernelScope s = ke.scope;
              s.dims = al.dims;
              const double exp_w = al.max_work_for(r, ke.depends_on_context ? ctx : 0);
              if (!has_kernel_point(index, target_batch, s, ke.depends_on_context, r,
                                    ke.depends_on_context ? ctx : 0, repeats, exp_w)) {
                any_missing = true;
              }
            }
          }
          if (active_gi.empty()) continue;
          if (!any_missing) {
            report->scopes_reused_from_cache += static_cast<int>(active_gi.size());
            continue;
          }
          if (!budget_ok()) {
            for (size_t gi : active_gi) {
              const auto& ke = scopes.kernels[bg.indices[gi]];
              report->missing_scopes.push_back(format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0));
            }
            continue;
          }
          const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
          const auto& lead = scopes.kernels[bg.indices[active_gi.front()]];
          BlockStageSample bsample =
              block_probe_fn(lead.scope, active_stage_ids, r, ctx, repeats, free_vram);
          if (bsample.vram_skipped) {
            for (size_t gi : active_gi) {
              const auto& ke = scopes.kernels[bg.indices[gi]];
              const std::string label = format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0);
              report->scopes_skipped_for_vram.push_back(label);
              if (!opts.allow_vram_skip_wide) {
                report->missing_scopes.push_back(label + " (VRAM skipped)");
              }
            }
            continue;
          }
          std::string val_err;
          for (int retry = 0; retry < 3; ++retry) {
            val_err.clear();
            if (validate_block_stage_sample(bsample, repeats, report->event_overhead_ms, &val_err)) break;
            if (val_err.find("block stage sum mismatch") == std::string::npos || retry == 2) break;
            // Re-probe on transient OS/WDDM GPU scheduler jitter; persistent mismatch still refuses.
            BlockStageSample retry_sample =
                block_probe_fn(lead.scope, active_stage_ids, r, ctx, repeats, free_vram);
            if (!retry_sample.vram_skipped) bsample = std::move(retry_sample);
          }
          if (!val_err.empty()) {
            for (size_t gi : active_gi) {
              const auto& ke = scopes.kernels[bg.indices[gi]];
              const std::string label = format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0);
              report->missing_scopes.push_back(label + " (" + val_err + ")");
            }
            continue;
          }
          const double ov = std::max(0.0, std::max(report->event_overhead_ms, bsample.event_overhead_ms));
          report->stage_sum_checks.push_back(StageSumCheckRecord{
              gk, r, ctx, static_cast<int>(bsample.stages.size()), bsample.block_min_ms, bsample.block_max_ms,
              bsample.sum_min_ms, bsample.sum_max_ms, bsample.max_sum_diff_ms,
              block_stage_sum_tolerance_ms(bsample.stages.size(), ov)});

          for (size_t gi : active_gi) {
            const auto& ke = scopes.kernels[bg.indices[gi]];
            const BlockStageSample::Stage* found_st = nullptr;
            for (const auto& bs : bsample.stages) {
              if (bs.stage_id == ke.stage_id) {
                found_st = &bs;
                break;
              }
            }
            if (!found_st || !(found_st->min_ms >= 0.0) || !(found_st->max_ms >= found_st->min_ms) ||
                found_st->sample_count < repeats) {
              report->missing_scopes.push_back(format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0));
              continue;
            }
            // Section 11b Rule 10: verify the executed kernel/graph matches what layer_work declared for this row count.
            if (!found_st->executed_kernel.empty()) {
              const std::string decl_k(declared_backend_kernel(ke.scope.kernel));
              if (found_st->executed_kernel != decl_k) {
                report->missing_scopes.push_back(
                    format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0) +
                    " (Rule 10 kernel mismatch: executed '" + found_st->executed_kernel +
                    "' != declared '" + decl_k + "')");
                continue;
              }
            }
            std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
            if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
            const int pt_ctx = ke.depends_on_context ? ctx : 0;
            for (size_t ai = 0; ai < aliases.size(); ++ai) {
              plan::KernelScope ks_a = ke.scope;
              ks_a.dims = aliases[ai].dims;
              const double exact_w = aliases[ai].max_work_for(r, pt_ctx);
              const double pt_w = exact_w > 0 ? exact_w : probe_work_coord(ks_a, ke.depends_on_context, r, pt_ctx);
              if (has_kernel_point(index, target_batch, ks_a, ke.depends_on_context, r, pt_ctx, repeats, pt_w)) {
                continue;
              }
              plan::MeasurementSeries::Point pt;
              pt.rows = r;
              pt.context_pos = pt_ctx;
              pt.context_length = pt_ctx;
              pt.work = pt_w;
              pt.min_ms = found_st->min_ms;
              pt.max_ms = found_st->max_ms;
              pt.sample_count = found_st->sample_count;
              pt.sm_clock_mhz = bsample.sm_clock_mhz;
              pt.mem_clock_mhz = bsample.mem_clock_mhz;
              per_entry_alias_pts[gi][ai].push_back(pt);
            }
            ++report->scopes_measured;
          }
        }
      }
    }

    for (size_t group = 0; group < groups.size(); ++group) {
      const auto& bg = groups[group].second;
      auto& per_entry_alias_pts = group_points[group];
      // Revisit inconsistent cold-start samples after the complete stage sweep. Compare the same
      // work again and submit those new intervals to the normal physical validation below.
      for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
        const auto& ke = scopes.kernels[bg.indices[gi]];
        auto& alias_points = per_entry_alias_pts[gi];
        if (ke.depends_on_context || alias_points.front().size() < 2) continue;
        plan::MeasurementSeries observed;
        observed.kernel = ke.scope.kernel;
        observed.dims = ke.scope.dims;
        observed.device = ke.scope.device;
        observed.precision = ke.scope.precision;
        observed.cpu_threads = ke.scope.cpu_threads;
        observed.points = alias_points.front();
        plan::SpeedTable trial;
        trial.measurement_series.push_back(std::move(observed));
        std::set<int> retry_rows;
        for (const auto& series : plan::build_measurement_series_index(trial)) {
          for (const auto& pair : series.contradictions) {
            if (pair.hi.max_ms >= pair.lo.min_ms) continue;
            log::warn("flyx: startup work contradiction in %s: %d rows took %g..%g ms, %d rows took %g..%g ms. "
                      "Remeasuring both.",
                      ke.scope.kernel.c_str(), pair.lo.rows, pair.lo.min_ms, pair.lo.max_ms, pair.hi.rows,
                      pair.hi.min_ms, pair.hi.max_ms);
            report->remeasured_contradictions.push_back({ke.scope.kernel, pair});
            retry_rows.insert(pair.lo.rows);
            retry_rows.insert(pair.hi.rows);
          }
        }
        for (int r : retry_rows) {
          if (!budget_ok()) break;
          const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
          const auto sample = block_probe_fn(ke.scope, {ke.stage_id}, r, 0, repeats, free_vram);
          std::string error;
          if (sample.vram_skipped || !validate_block_stage_sample(sample, repeats, report->event_overhead_ms, &error))
            continue;
          const auto measured = std::find_if(sample.stages.begin(), sample.stages.end(),
                                             [&](const auto& item) { return item.stage_id == ke.stage_id; });
          if (measured == sample.stages.end() || measured->sample_count < repeats ||
              !(measured->max_ms >= measured->min_ms && measured->min_ms >= 0)) continue;
          if (!measured->executed_kernel.empty() &&
              measured->executed_kernel != declared_backend_kernel(ke.scope.kernel)) continue;
          for (auto& points : alias_points) {
            for (auto& point : points) {
              if (point.rows != r) continue;
              point.min_ms = measured->min_ms;
              point.max_ms = measured->max_ms;
              point.sample_count = measured->sample_count;
              point.sm_clock_mhz = sample.sm_clock_mhz;
              point.mem_clock_mhz = sample.mem_clock_mhz;
            }
          }
          log::info("flyx: startup remeasured %s rows %d: %g..%g ms",
                    ke.scope.kernel.c_str(), r, measured->min_ms, measured->max_ms);
          ++report->scopes_measured;
        }
      }
      // Lower-end work coverage for partial-share MoE GPU stages (moe_gpu, moe_merge):
      // when a candidate (e.g. gpu_and_cpu at 0.5 share) asks this segment for less work
      // than a full top_k launch at r_min, measure the real smaller pair count so the
      // series covers [min_work, max_work] without extrapolation (one stage, one axis).
      for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
        const auto& ke = scopes.kernels[bg.indices[gi]];
        if (ke.depends_on_context || (ke.stage_id != "moe_gpu" && ke.stage_id != "moe_merge")) continue;
        const int top_k = ke.scope.dims.top_k;
        if (top_k <= 1) continue;
        const auto& kr = ke.rows.empty() ? scopes.rows : ke.rows;
        int r_min = 0;
        for (int r : kr) {
          if (r <= row_cap) {
            r_min = r;
            break;
          }
        }
        if (r_min <= 0) continue;
        std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
        if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
        double min_frac = 1.0;
        for (const auto& al : aliases) {
          const double w_full = al.max_work_for(r_min, 0);
          const double w_need = al.min_work_all();
          if (w_full > 0.0 && w_need > 0.0 && w_need < w_full * (1.0 - 1e-6)) {
            min_frac = std::min(min_frac, w_need / w_full);
          }
        }
        if (!(min_frac < 1.0 - 1e-6)) continue;
        const int probe_k = std::max(1, int(std::floor(double(top_k) * min_frac + 1e-9)));
        if (probe_k >= top_k) continue;
        bool any_missing_low = false;
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          plan::KernelScope ks_a = ke.scope;
          ks_a.dims = aliases[ai].dims;
          const double w_full = aliases[ai].max_work_for(r_min, 0);
          const double w_probe = w_full * (double(probe_k) / double(top_k));
          if (w_probe > 0.0 && !has_kernel_work_point(index, target_batch, ks_a, w_probe, repeats)) {
            any_missing_low = true;
            break;
          }
        }
        if (!any_missing_low) {
          ++report->scopes_reused_from_cache;
          continue;
        }
        if (!budget_ok()) continue;
        const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
        BlockStageSample low_sample =
            block_probe_fn(ke.scope, std::vector<std::string>{ke.stage_id}, r_min, -probe_k, repeats, free_vram);
        std::string low_err;
        if (!low_sample.vram_skipped &&
            validate_block_stage_sample(low_sample, repeats, report->event_overhead_ms, &low_err)) {
          const BlockStageSample::Stage* found_st = nullptr;
          for (const auto& bs : low_sample.stages) {
            if (bs.stage_id == ke.stage_id) {
              found_st = &bs;
              break;
            }
          }
          if (found_st && found_st->min_ms >= 0.0 && found_st->max_ms >= found_st->min_ms &&
              found_st->sample_count >= repeats) {
            for (size_t ai = 0; ai < aliases.size(); ++ai) {
              plan::KernelScope ks_a = ke.scope;
              ks_a.dims = aliases[ai].dims;
              const double w_full = aliases[ai].max_work_for(r_min, 0);
              const double w_probe = w_full * (double(probe_k) / double(top_k));
              if (!(w_probe > 0.0) || has_kernel_work_point(index, target_batch, ks_a, w_probe, repeats)) continue;
              plan::MeasurementSeries::Point pt;
              pt.rows = r_min;
              pt.context_pos = 0;
              pt.context_length = 0;
              pt.work = w_probe;
              pt.min_ms = found_st->min_ms;
              pt.max_ms = found_st->max_ms;
              pt.sample_count = found_st->sample_count;
              pt.sm_clock_mhz = low_sample.sm_clock_mhz;
              pt.mem_clock_mhz = low_sample.mem_clock_mhz;
              per_entry_alias_pts[gi][ai].push_back(pt);
            }
            ++report->scopes_measured;
          }
        }
      }

      auto insert_group_series = [&](const plan::KernelScope& ks, const interfaces::LayerDims& dims, bool dep_ctx,
                                     int fixed_r, std::vector<plan::MeasurementSeries::Point> pts) {
        if (pts.empty()) return;
        plan::MeasurementSeries ms;
        ms.varies = dep_ctx ? plan::MeasurementSeries::Varies::context_length : plan::MeasurementSeries::Varies::rows;
        ms.batch = target_batch;
        ms.phase = ms_phase;
        ms.precision = ks.precision;
        ms.device = ks.device;
        ms.kernel = ks.kernel;
        ms.cpu_threads = ks.cpu_threads;
        ms.dims = dims;
        if (dep_ctx) {
          ms.fixed_rows = fixed_r;
          ms.rows_interpolable = true;
        } else {
          ms.fixed_context_pos = 0;
          ms.context_independent = true;
        }
        ms.points = std::move(pts);
        std::string diag;
        plan::insert_measurement_series(*speed, ms, &diag);
        ++speed->version;
      };
      for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
        const auto& ke = scopes.kernels[bg.indices[gi]];
        std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
        if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
        if (ke.depends_on_context) {
          for (int r : bg.rows) {
            const auto& kr = ke.rows.empty() ? scopes.rows : ke.rows;
            if (std::find(kr.begin(), kr.end(), r) == kr.end()) continue;
            for (size_t ai = 0; ai < aliases.size(); ++ai) {
              std::vector<plan::MeasurementSeries::Point> pts;
              for (const auto& p : per_entry_alias_pts[gi][ai]) {
                if (p.rows == r) pts.push_back(p);
              }
              insert_group_series(ke.scope, aliases[ai].dims, true, r, std::move(pts));
            }
          }
        } else {
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            insert_group_series(ke.scope, aliases[ai].dims, false, 0, std::move(per_entry_alias_pts[gi][ai]));
          }
        }
      }
    }
  }

  // Remaining scopes (CPU kernels, or GPU scopes when block_probe_fn is null).
  for (size_t ki = 0; ki < scopes.kernels.size(); ++ki) {
    if (entry_handled[ki]) continue;
    const auto& entry = scopes.kernels[ki];
    std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = entry.aliases;
    if (aliases.empty()) aliases.push_back({entry.scope.dims, entry.point_works});
    const auto& raw_rows = entry.rows.empty() ? scopes.rows : entry.rows;
    std::vector<int> active_rows;
    for (int r : raw_rows) {
      if (r <= row_cap && !width_skipped(r)) active_rows.push_back(r);
    }
    if (active_rows.empty()) continue;
    auto scope_for_alias = [&](const ScopesToMeasure::KernelEntry::Alias& a) {
      plan::KernelScope s = entry.scope;
      s.dims = a.dims;
      return s;
    };
    if (entry.depends_on_context) {
      const size_t n_rows = active_rows.size();
      const auto& active_ctxs = entry.context_points.empty() ? scopes.context_points : entry.context_points;
      std::vector<std::vector<std::vector<plan::MeasurementSeries::Point>>> row_alias_pts(
          n_rows, std::vector<std::vector<plan::MeasurementSeries::Point>>(aliases.size()));
      for (int ctx : active_ctxs) {
        for (size_t ri = 0; ri < n_rows; ++ri) {
          const int r = active_rows[ri];
          bool all_cached = true;
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            if (!has_kernel_point(index, target_batch, scope_for_alias(aliases[ai]), true, r, ctx, repeats)) {
              all_cached = false;
              break;
            }
          }
          if (all_cached) {
            ++report->scopes_reused_from_cache;
            continue;
          }
          if (!budget_ok() || !ops.measure_kernel) {
            report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, ctx));
            continue;
          }
          const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
          const ProbePointResult pr = ops.measure_kernel(entry.scope, r, ctx, repeats, free_vram);
          if (pr.vram_skipped) {
            const std::string label = format_kernel_scope(entry.scope, r, ctx);
            report->scopes_skipped_for_vram.push_back(label);
            if (!opts.allow_vram_skip_wide) {
              report->missing_scopes.push_back(label + " (VRAM skipped)");
            }
            continue;
          }
          if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
            report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, ctx));
            continue;
          }
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            const auto ks_a = scope_for_alias(aliases[ai]);
            const double exact_w = aliases[ai].max_work_for(r, ctx);
            const double pt_w = exact_w > 0 ? exact_w : probe_work_coord(ks_a, true, r, ctx);
            if (has_kernel_point(index, target_batch, ks_a, true, r, ctx, repeats, pt_w)) continue;
            plan::MeasurementSeries::Point pt;
            pt.rows = r;
            pt.context_pos = ctx;
            pt.context_length = ctx;
            pt.work = pt_w;
            pt.min_ms = pr.min_ms;
            pt.max_ms = pr.max_ms;
            pt.sample_count = pr.sample_count;
            row_alias_pts[ri][ai].push_back(pt);
          }
          ++report->scopes_measured;
        }
      }
      for (size_t ri = 0; ri < n_rows; ++ri) {
        const int r = active_rows[ri];
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          if (row_alias_pts[ri][ai].empty()) continue;
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::context_length;
          ms.batch = target_batch;
          ms.phase = ms_phase;
          ms.precision = entry.scope.precision;
          ms.device = entry.scope.device;
          ms.kernel = entry.scope.kernel;
          ms.cpu_threads = entry.scope.cpu_threads;
          ms.dims = aliases[ai].dims;
          ms.fixed_rows = r;
          ms.rows_interpolable = true;
          ms.points = std::move(row_alias_pts[ri][ai]);
          std::string diag;
          plan::insert_measurement_series(*speed, ms, &diag);
          ++speed->version;
        }
      }
    } else {
      std::vector<std::vector<plan::MeasurementSeries::Point>> alias_pts(aliases.size());
      for (int r : active_rows) {
        bool all_cached = true;
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          const double exp_w = aliases[ai].max_work_for(r, 0);
          if (!has_kernel_point(index, target_batch, scope_for_alias(aliases[ai]), false, r, 0, repeats, exp_w)) {
            all_cached = false;
            break;
          }
        }
        if (all_cached) {
          ++report->scopes_reused_from_cache;
          continue;
        }
        if (!budget_ok() || !ops.measure_kernel) {
          report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, 0));
          continue;
        }
        const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
        const ProbePointResult pr = ops.measure_kernel(entry.scope, r, 0, repeats, free_vram);
        if (pr.vram_skipped) {
          const std::string label = format_kernel_scope(entry.scope, r, 0);
          report->scopes_skipped_for_vram.push_back(label);
          if (!opts.allow_vram_skip_wide) {
            report->missing_scopes.push_back(label + " (VRAM skipped)");
          }
          continue;
        }
        if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
          report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, 0));
          continue;
        }
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          const auto ks_a = scope_for_alias(aliases[ai]);
          const double exact_w = aliases[ai].max_work_for(r, 0);
          const double pt_w = exact_w > 0 ? exact_w : probe_work_coord(ks_a, false, r, 0);
          if (has_kernel_point(index, target_batch, ks_a, false, r, 0, repeats, pt_w)) continue;
          plan::MeasurementSeries::Point pt;
          pt.rows = r;
          pt.context_pos = 0;
          pt.work = pt_w;
          pt.min_ms = pr.min_ms;
          pt.max_ms = pr.max_ms;
          pt.sample_count = pr.sample_count;
          alias_pts[ai].push_back(pt);
        }
        ++report->scopes_measured;
      }
      // Lower-end work coverage for CPU MoE / partial-share scopes (e.g. gpu_and_cpu 0.5 share
      // on cpu_moe_l3 at r=1 or cpu_moe at r_min): probe the real smaller pair count so the
      // segment covers [min_work, max_work] on its own FLOP axis without extrapolation.
      if (entry.scope.device == interfaces::WorkStage::Device::cpu && entry.scope.dims.top_k > 0 &&
          !active_rows.empty() && ops.measure_kernel) {
        const int r_min = active_rows.front();
        const int top_k = entry.scope.dims.top_k;
        const int full_pairs = r_min * top_k;
        double min_frac = 1.0;
        for (const auto& al : aliases) {
          const double w_full = al.max_work_for(r_min, 0);
          const double w_need = al.min_work_all();
          if (w_full > 0.0 && w_need > 0.0 && w_need < w_full * (1.0 - 1e-6)) {
            min_frac = std::min(min_frac, w_need / w_full);
          }
        }
        if (min_frac < 1.0 - 1e-6 && full_pairs > 1) {
          const int probe_pairs = std::max(1, int(std::floor(double(full_pairs) * min_frac + 1e-9)));
          if (probe_pairs < full_pairs) {
            bool any_missing_low = false;
            for (size_t ai = 0; ai < aliases.size(); ++ai) {
              const auto ks_a = scope_for_alias(aliases[ai]);
              const double w_full = aliases[ai].max_work_for(r_min, 0);
              const double w_probe = w_full * (double(probe_pairs) / double(full_pairs));
              if (w_probe > 0.0 && !has_kernel_work_point(index, target_batch, ks_a, w_probe, repeats)) {
                any_missing_low = true;
                break;
              }
            }
            if (!any_missing_low) {
              ++report->scopes_reused_from_cache;
            } else if (budget_ok()) {
              const int probe_rows_arg =
                  (probe_pairs >= top_k && (probe_pairs % top_k) == 0) ? (probe_pairs / top_k) : (-probe_pairs);
              const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
              const ProbePointResult pr = ops.measure_kernel(entry.scope, probe_rows_arg, 0, repeats, free_vram);
              if (pr.ok && pr.sample_count >= repeats && pr.min_ms > 0.0 && pr.max_ms >= pr.min_ms) {
                for (size_t ai = 0; ai < aliases.size(); ++ai) {
                  const auto ks_a = scope_for_alias(aliases[ai]);
                  const double w_full = aliases[ai].max_work_for(r_min, 0);
                  const double w_probe = w_full * (double(probe_pairs) / double(full_pairs));
                  if (!(w_probe > 0.0) || has_kernel_work_point(index, target_batch, ks_a, w_probe, repeats)) continue;
                  plan::MeasurementSeries::Point pt;
                  pt.rows = std::max(1, probe_pairs / top_k);
                  pt.context_pos = 0;
                  pt.work = w_probe;
                  pt.min_ms = pr.min_ms;
                  pt.max_ms = pr.max_ms;
                  pt.sample_count = pr.sample_count;
                  alias_pts[ai].push_back(pt);
                }
                ++report->scopes_measured;
              }
            }
          }
        }
      }
      for (size_t ai = 0; ai < aliases.size(); ++ai) {
        if (alias_pts[ai].empty()) continue;
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::rows;
        ms.batch = target_batch;
        ms.phase = ms_phase;
        ms.precision = entry.scope.precision;
        ms.device = entry.scope.device;
        ms.kernel = entry.scope.kernel;
        ms.cpu_threads = entry.scope.cpu_threads;
        ms.dims = aliases[ai].dims;
        ms.fixed_context_pos = 0;
        ms.context_independent = true;
        ms.points = std::move(alias_pts[ai]);
        std::string diag;
        plan::insert_measurement_series(*speed, ms, &diag);
        ++speed->version;
      }
    }
  }

  // 2. Measure PCIe series across real byte ladder (H2D/D2H x pinned/pageable).
  for (const auto& ts : scopes.transfers) {
    std::vector<plan::MeasurementSeries::Point> new_pts;
    for (double bytes : scopes.transfer_bytes) {
      if (ts.memory_class == plan::HostMemoryClass::pageable && bytes < scopes.pageable_transfer_minimum)
        continue;
      if (has_transfer_point(index, target_batch, ts.device, ts.memory_class, bytes, repeats)) {
        ++report->scopes_reused_from_cache;
        continue;
      }
      if (!budget_ok() || !ops.measure_pcie) {
        report->missing_scopes.push_back(transfer_scope_text(ts.device, ts.memory_class, bytes));
        continue;
      }
      const ProbePointResult pr = ops.measure_pcie(ts.device, ts.memory_class, bytes, repeats);
      if (pr.vram_skipped) {
        const std::string label = transfer_scope_text(ts.device, ts.memory_class, bytes);
        report->scopes_skipped_for_vram.push_back(label);
        if (!opts.allow_vram_skip_wide) {
          report->missing_scopes.push_back(label + " (VRAM skipped)");
        }
        continue;
      }
      if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back(transfer_scope_text(ts.device, ts.memory_class, bytes));
        continue;
      }
      plan::MeasurementSeries::Point pt;
      pt.bytes = pr.measured_bytes > 0 ? pr.measured_bytes : bytes;
      pt.work = pt.bytes;
      pt.min_ms = pr.min_ms;
      pt.max_ms = pr.max_ms;
      pt.sample_count = pr.sample_count;
      new_pts.push_back(pt);
      ++report->scopes_measured;
    }
    if (!new_pts.empty()) {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::bytes;
      ms.batch = target_batch;
      ms.device = ts.device;
      ms.host_memory_class = ts.memory_class;
      ms.points = std::move(new_pts);
      std::string diag;
      plan::insert_measurement_series(*speed, ms, &diag);
      ++speed->version;
    }
  }
  }  // for (target_batch : batch_kinds)

  // Measure real DMA copy_start_ms when transfers are needed and copy_start_ms is not cached.
  if (!scopes.transfers.empty() &&
      (!plan::is_measured_fixed_cost(speed->copy_start_ms) || speed->copy_start_ms.sample_count < repeats)) {
    if (!budget_ok() || !ops.measure_pcie) {
      report->missing_scopes.push_back("copy_start_ms");
    } else {
      const ProbePointResult pr =
          ops.measure_pcie(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 4096.0, repeats);
      if (pr.ok && pr.sample_count >= repeats && pr.min_ms >= 0) {
        speed->copy_start_ms = {pr.min_ms, plan::TimeCountedBy::measurement, pr.sample_count,
                                "pcie_h2d_4k_launch", false, std::max(0.0, pr.max_ms - pr.min_ms)};
        ++speed->version;
        ++report->scopes_measured;
      } else {
        report->missing_scopes.push_back("copy_start_ms");
      }
    }
  }

  // 3. Measure distinct real shrink and grow deltas across the residence that a request may lend.
  auto measure_residency_list = [&](plan::ResidencySeries::Direction dir, const std::vector<double>& sizes) {
    if (sizes.empty()) return;
    const size_t need_pts = std::max<size_t>(2, sizes.size());
    const double largest_required = opts.residency_cache_cover_bytes ? double(*opts.residency_cache_cover_bytes)
                                    : sizes.size() > 2 ? sizes.back() : 0.0;
    const double smallest_required = opts.residency_cache_cover_bytes ? sizes.front() : 0.0;
    if (has_residency_series_pair(*speed, dir, repeats, need_pts, largest_required, smallest_required)) {
      report->scopes_reused_from_cache += static_cast<int>(need_pts);
      return;
    }
    // A refreshed ladder times one live placement throughout. Combining it
    // with a nearby byte count from a different opening can contradict Rule
    // (a): those moves can touch different allocations and host pages.
    std::erase_if(speed->residency_series, [dir](const auto& series) { return series.direction == dir; });
    std::vector<double> recorded_bytes;
    auto record = [&](const ProbePointResult& pr, double bytes, int req_samples) {
      if (!pr.ok && !pr.error.empty()) log::info("flyx: residency probe (%s %.0f bytes): %s",
                                                  dir == plan::ResidencySeries::Direction::shrink ? "shrink" : "grow",
                                                  bytes, pr.error.c_str());
      const double actual_bytes = (pr.measured_bytes > 0) ? pr.measured_bytes : bytes;
      if (!pr.ok || pr.sample_count < req_samples || !(actual_bytes > 0) || !(pr.min_ms > 0) ||
          !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        return;
      }
      bool dup = false;
      for (double prev : recorded_bytes) {
        if (near_val(prev, actual_bytes)) {
          dup = true;
          break;
        }
      }
      // More than one requested size can round to the same physical placement.
      // Record it once. Coverage below is verified from the distinct real deltas.
      if (dup) return;
      recorded_bytes.push_back(actual_bytes);
      std::string diag;
      plan::record_residency_point(*speed, dir, actual_bytes, pr.min_ms, pr.max_ms, pr.sample_count, &diag);
      // Estimate remap + publication overhead as total move time minus pinned DMA copy floor.
      double remap_est = 0.0;
      const plan::TimeSource ts_dma(*speed, plan::BatchKind::single);
      const auto dma_dev = (dir == plan::ResidencySeries::Direction::shrink)
                               ? interfaces::WorkStage::Device::pcie_d2h
                               : interfaces::WorkStage::Device::pcie_h2d;
      const auto dma_b = ts_dma.pcie_transfer_ms(dma_dev, plan::HostMemoryClass::pinned, actual_bytes);
      if (dma_b.ok && dma_b.ms > 0.0) {
        remap_est = std::max(0.0, pr.max_ms - dma_b.ms);
      }
      report->residency_deltas.push_back(ResidencyDeltaRecord{
          dir, actual_bytes, pr.measured_pages, pr.host_mirror_present, pr.min_ms, pr.max_ms, remap_est,
          pr.graph_invalidations, pr.sample_count});
      ++speed->version;
      ++report->scopes_measured;
    };
    if (ops.measure_residency_ladder && budget_ok()) {
      const auto points = ops.measure_residency_ladder(dir, sizes.front(), repeats);
      for (size_t i = 0; i < points.size(); ++i) {
        record(points[i], points[i].measured_bytes > 0.0 ? points[i].measured_bytes : sizes.front(),
               i == 0 ? repeats : std::min(repeats, 2));
      }
      return;
    }
    for (size_t si = 0; si < sizes.size(); ++si) {
      const double bytes = sizes[si];
      if (!budget_ok() || !ops.measure_residency) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        continue;
      }
      const int req_samples = (si == 0) ? repeats : std::min(repeats, 2);
      record(ops.measure_residency(dir, bytes, req_samples), bytes, req_samples);
    }
  };
  measure_residency_list(plan::ResidencySeries::Direction::shrink, scopes.residency_shrink_bytes);
  measure_residency_list(plan::ResidencySeries::Direction::grow, scopes.residency_grow_bytes);

  // 4. Measure full-model graph_capture_ms where graphs are used.
  if (scopes.measure_graph_capture) {
    if (plan::is_measured_fixed_cost(speed->graph_capture_ms) && speed->graph_capture_ms.sample_count >= repeats) {
      ++report->scopes_reused_from_cache;
    } else if (!budget_ok() || !ops.measure_graph_capture) {
      report->missing_scopes.push_back("graph_capture_ms");
    } else {
      const ProbePointResult pr = ops.measure_graph_capture(repeats);
      if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms >= 0) || !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back("graph_capture_ms");
      } else {
        speed->graph_capture_ms = {pr.max_ms, plan::TimeCountedBy::measurement, pr.sample_count, "graph_capture",
                                   false, std::max(0.0, pr.max_ms - pr.min_ms)};
        ++speed->version;
        ++report->scopes_measured;
      }
    }
  }

  // 4b. Measure concurrent host RAM profiles (CPU+DMA and H2D+D2H) at matched sizes, threads, and host class.
  if (scopes.measure_concurrent_ram && ops.measure_concurrent_ram && scopes.concurrent_ram_probe_bytes >= 4096) {
    const int thr = std::max(1, scopes.concurrent_ram_cpu_threads);
    for (plan::HostMemoryClass mc : {plan::HostMemoryClass::pinned, plan::HostMemoryClass::pageable}) {
      const plan::ConcurrentRamProfile* cached = nullptr;
      for (const auto& existing : speed->concurrent_ram_profiles) {
        if (existing.memory_class == mc && existing.cpu_threads == thr && existing.sample_count >= 2 &&
            existing.probe_bytes > 0.0) {
          cached = &existing;
          break;
        }
      }
      if (cached) {
        report->concurrent_ram_profiles.push_back(*cached);
        ++report->scopes_reused_from_cache;
        continue;
      }
      if (!budget_ok()) continue;
      if (auto measured = ops.measure_concurrent_ram(mc, scopes.concurrent_ram_probe_bytes, thr, repeats)) {
        speed->concurrent_ram_profiles.push_back(*measured);
        report->concurrent_ram_profiles.push_back(*measured);
        ++speed->version;
        ++report->scopes_measured;
      }
    }
  } else {
    report->concurrent_ram_profiles = speed->concurrent_ram_profiles;
  }

  // Rule (a) remains the bound wherever (b) drops. During cold measurement
  // (when new series were actually measured, not on a warm cache hit), spend
  // up to one second measuring one real midpoint per wide power-of-2 cliff.
  if (!scopes.backend_ladder_only && report->scopes_measured > 0 && !scopes.pass_layers.empty() &&
      ops.measure_block_stages) {
    struct MidpointProbe {
      const plan::LogicalMeasurementSeries* series;
      const ScopesToMeasure::KernelEntry* entry;
      int lo, hi, rows;
      double work, bound_ms;
    };
    const auto initial = plan::build_measurement_series_index(*speed);
    std::vector<MidpointProbe> probes;
    for (const auto& ls : initial) {
      if (ls.batch != plan::BatchKind::single || ls.varies != plan::MeasurementSeries::Varies::rows ||
          ls.device != interfaces::WorkStage::Device::gpu) continue;
      const auto entry = std::find_if(scopes.kernels.begin(), scopes.kernels.end(),
                                      [&](const auto& item) {
        return !item.depends_on_context && item.scope.kernel == ls.kernel &&
               item.scope.precision == ls.precision &&
               std::any_of(item.aliases.begin(), item.aliases.end(),
                           [&](const auto& al) { return al.dims == ls.dims; });
      });
      if (entry == scopes.kernels.end()) continue;
      for (size_t i = 0; i < ls.interval_b_dropped.size(); ++i) {
        if (!ls.interval_b_dropped[i] || ls.excluded[i] || ls.excluded[i + 1]) continue;
        const auto& lo = ls.points[i];
        const auto& hi = ls.points[i + 1];
        if (lo.rows <= 0 || hi.rows - lo.rows < 512 || !near_val(lo.work / lo.rows, hi.work / hi.rows)) continue;
        const int rows = lo.rows + (hi.rows - lo.rows) / 2;
        probes.push_back({&ls, &*entry, lo.rows, hi.rows, rows, lo.work / lo.rows * rows, hi.max_ms});
      }
    }
    int widest = 0;
    for (int rows : scopes.rows) {
      if (!width_skipped(rows)) widest = std::max(widest, rows);
    }
    // Probe interior intervals before intervals ending at the largest
    // workspace. One probe near that endpoint can consume the whole budget.
    std::stable_sort(probes.begin(), probes.end(), [widest](const auto& a, const auto& b) {
      const bool a_interior = a.hi < widest, b_interior = b.hi < widest;
      if (a_interior != b_interior) return a_interior;
      return a.bound_ms > b.bound_ms;
    });
    struct MeasuredMidpoint {
      const ScopesToMeasure::KernelEntry* entry;
      int rows;
      BlockStageSample sample;
    };
    std::vector<MeasuredMidpoint> measured;
    const double deadline = now_fn() + 1000.0;
    for (const auto& probe : probes) {
      auto got = std::find_if(measured.begin(), measured.end(),
                              [&](const auto& m) { return m.entry == probe.entry && m.rows == probe.rows; });
      if (got == measured.end()) {
        if (now_fn() >= deadline || !budget_ok()) break;
        auto sample = ops.measure_block_stages(probe.entry->scope, {probe.entry->stage_id}, probe.rows, 0, repeats,
                                               ops.query_free_vram ? ops.query_free_vram() : 0);
        measured.push_back({probe.entry, probe.rows, std::move(sample)});
        got = std::prev(measured.end());
      }
      const auto& sample = got->sample;
      std::string err;
      if (!validate_block_stage_sample(sample, repeats, report->event_overhead_ms, &err)) continue;
      const auto point = std::find_if(sample.stages.begin(), sample.stages.end(),
                                     [&](const auto& s) { return s.stage_id == probe.entry->stage_id; });
      if (point == sample.stages.end()) continue;
      plan::MeasurementSeries ms;
      ms.kernel = probe.series->kernel;
      ms.dims = probe.series->dims;
      ms.precision = probe.series->precision;
      ms.cpu_threads = probe.series->cpu_threads;
      ms.context_independent = true;
      ms.points.push_back({probe.rows, 0, 0, probe.work, point->min_ms, point->max_ms, point->sample_count,
                           0, sample.sm_clock_mhz, sample.mem_clock_mhz});
      plan::insert_measurement_series(*speed, ms, nullptr);
      ++speed->version;
      ++report->scopes_measured;
      const auto same = [&](const auto& m) {
        return m.scope == ms.kernel && m.lo == probe.lo && m.hi == probe.hi;
      };
      if (std::none_of(report->midpoints.begin(), report->midpoints.end(), same))
        report->midpoints.push_back({ms.kernel, probe.lo, probe.hi, probe.rows, sample.sm_clock_mhz});
    }
  }

  // 5. Validate merged series for physical contradictions (SeriesContradiction / MeasuredTimeDiff)
  //    and compute 3-size copy linearity checks (Section 5).
  index = plan::build_measurement_series_index(*speed);
  for (const auto& ls : index) {
    if (ls.batch == plan::BatchKind::single && ls.varies == plan::MeasurementSeries::Varies::bytes) {
      std::vector<const plan::MeasurementSeries::Point*> healthy;
      for (size_t pi = 0; pi < ls.points.size(); ++pi) {
        if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
        if (ls.points[pi].sample_count >= 2 && ls.points[pi].bytes > 0.0 && ls.points[pi].max_ms > 0.0) {
          healthy.push_back(&ls.points[pi]);
        }
      }
      if (healthy.size() >= 3) {
        std::sort(healthy.begin(), healthy.end(),
                  [](const auto* a, const auto* b) { return a->bytes < b->bytes; });
        const auto* lo = healthy.front();
        const auto* mid = healthy[healthy.size() / 2];
        const auto* hi = healthy.back();
        const double d_bytes = hi->bytes - lo->bytes;
        if (d_bytes > 0.0) {
          const double slope = (hi->max_ms - lo->max_ms) / d_bytes;
          const double alpha_ms = lo->max_ms - slope * lo->bytes;
          const double beta_gbps = (slope > 0.0) ? (1.0 / (slope * 1e6)) : 0.0;
          const double pred_mid = alpha_ms + slope * mid->bytes;
          const double rel_err = (mid->max_ms > 0.0) ? (std::fabs(pred_mid - mid->max_ms) / mid->max_ms * 100.0) : 0.0;
          report->copy_linearity_checks.push_back(CopyLinearityCheck{
              ls.device, ls.host_memory_class, lo->bytes, mid->bytes, hi->bytes, alpha_ms, beta_gbps, mid->max_ms,
              pred_mid, rel_err});
        }
      }
    }
    for (const auto& c : ls.contradictions) {
      report->contradictions.push_back(c);
      plan::MeasuredTimeDiff diff;
      diff.compared_with = plan::MeasuredTimeDiff::ComparedWith::narrower_pass;
      diff.scope = ls.kernel.empty() ? std::string(plan::device_name(ls.device)) : ls.kernel;
      diff.measured_ms = c.hi.max_ms;
      diff.ratio = c.ratio;
      diff.spread_ms = c.hi.max_ms >= c.hi.min_ms ? c.hi.max_ms - c.hi.min_ms : 0.0;
      diff.sample_count = std::min(c.lo.sample_count, c.hi.sample_count);
      diff.has_enough_samples = diff.sample_count >= 2;
      diff.narrower_rows = c.lo.rows;
      diff.wider_rows = c.hi.rows;
      diff.narrower_work = c.lo.work;
      diff.wider_work = c.hi.work;
      report->measured_time_diffs.push_back(std::move(diff));
    }
  }

  // Verify Rule 4 (>= 2 distinct real measured points for every non-empty transfer & residency series).
  const plan::TimeSource ts(*speed, plan::BatchKind::single);
  auto verify_residency_dir = [&](plan::ResidencySeries::Direction dir, const std::vector<double>& req_sizes) {
    if (req_sizes.empty()) return;
    if (!has_residency_series_pair(*speed, dir, repeats, 2)) {
      report->missing_scopes.push_back(residency_scope_text(dir, 0) + " (<2 distinct real deltas)");
      return;
    }
    for (const auto& rs : speed->residency_series) {
      if (rs.direction != dir) continue;
      for (const auto& p : rs.points) {
        const auto b = ts.residency_change_ms(dir, p.bytes);
        if (!b.ok) report->missing_scopes.push_back(b.missing);
      }
    }
  };
  verify_residency_dir(plan::ResidencySeries::Direction::shrink, scopes.residency_shrink_bytes);
  verify_residency_dir(plan::ResidencySeries::Direction::grow, scopes.residency_grow_bytes);

  for (const plan::BatchKind target_batch : batch_kinds) {
    const plan::TimeSource ts_batch(*speed, target_batch);
    for (const auto& t : scopes.transfers) {
      const auto first = t.memory_class == plan::HostMemoryClass::pageable
          ? std::lower_bound(scopes.transfer_bytes.begin(), scopes.transfer_bytes.end(), scopes.pageable_transfer_minimum)
          : scopes.transfer_bytes.begin();
      if (scopes.transfer_bytes.end() - first < 2) {
        if (first != scopes.transfer_bytes.end()) {
          report->missing_scopes.push_back(transfer_scope_text(t.device, t.memory_class, 0) + " (<2 points)");
        }
        continue;
      }
      for (auto point = first; point != scopes.transfer_bytes.end(); ++point) {
        const auto b = ts_batch.pcie_transfer_ms(t.device, t.memory_class, *point);
        if (!b.ok) report->missing_scopes.push_back(b.missing);
      }
    }
  }

  // Deduplicate missing_scopes while preserving order.
  std::vector<std::string> uniq_missing;
  for (const auto& m : report->missing_scopes) {
    if (std::find(uniq_missing.begin(), uniq_missing.end(), m) == uniq_missing.end()) uniq_missing.push_back(m);
  }
  report->missing_scopes = std::move(uniq_missing);

  report->startup_measurement_ms = std::max(0.0, now_fn() - start_ms);

  if (!report->missing_scopes.empty()) {
    std::string reason = opts.scopes_optional ? "startup measurement incomplete (optional scopes): missing scopes: "
                                              : "startup measurement refused: missing required scopes: ";
    for (size_t i = 0; i < report->missing_scopes.size(); ++i) {
      if (i) reason += "; ";
      reason += report->missing_scopes[i];
    }
    reason += " (" + machine_load_text() + ")";
    report->refusal_reason = std::move(reason);
    if (opts.scopes_optional) {
      // Nothing in this run consumes the missing scopes (e.g. a hand plan drives placement): report and proceed.
      // The sanity checks above stay strict for consumed scopes; an unused planner path must not block the load.
      log::warn("flyx: %s", report->refusal_reason.c_str());
    } else {
      report->ok = false;
      return false;
    }
  }

  // Check if any required scope's logical series was completely invalidated by rule(a) contradictions.
  for (const plan::BatchKind target_batch : batch_kinds) {
    const plan::TimeSource ts_batch(*speed, target_batch);
    const int row_cap = (target_batch == plan::BatchKind::fused_decode) ? FLYX_MAX_ROWS : std::numeric_limits<int>::max();
    for (const auto& entry : scopes.kernels) {
      const auto& raw_rows = entry.rows.empty() ? scopes.rows : entry.rows;
      std::vector<int> active_rows;
      bool width_room_skip = false;
      for (int r : raw_rows) {
        if (r > row_cap) continue;
        if (width_skipped(r)) width_room_skip = true;
        else active_rows.push_back(r);
      }
      if (active_rows.empty()) continue;
      const auto& active_ctxs =
          entry.depends_on_context ? (entry.context_points.empty() ? scopes.context_points : entry.context_points)
                                   : std::vector<int>{0};
      const bool allowed_width_skip = opts.allow_vram_skip_wide && width_room_skip;
      if (!entry.depends_on_context && active_rows.size() < 2 && !allowed_width_skip) {
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        report->missing_scopes.push_back(lbl + " (<2 points)");
        report->refusal_reason = "startup measurement refused: <2 points in series: " + lbl + " (batch=" +
                                 std::to_string(int(target_batch)) + ", count=" +
                                 std::to_string(active_rows.size()) + ", row0=" +
                                 std::to_string(active_rows.empty() ? -1 : active_rows.front()) + ")";
        if (!opts.scopes_optional) return false;
        continue;
      }
      if (entry.depends_on_context && active_ctxs.size() < 2) {
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        report->missing_scopes.push_back(lbl + " (<2 context points)");
        report->refusal_reason = "startup measurement refused: <2 context points in series: " + lbl;
        if (!opts.scopes_optional) return false;
        continue;
      }
      int verified_rows = 0;
      int vram_skipped_rows = 0;
      for (int r : active_rows) {
        const int ctx = active_ctxs.front();
        const std::string row_label = format_kernel_scope(entry.scope, r, entry.depends_on_context ? ctx : 0);
        if (opts.allow_vram_skip_wide &&
            std::find(report->scopes_skipped_for_vram.begin(), report->scopes_skipped_for_vram.end(), row_label) !=
                report->scopes_skipped_for_vram.end()) {
          ++vram_skipped_rows;
          continue;
        }
        const double exact_w = entry.max_work_for(r, ctx);
        const double w = exact_w > 0 ? exact_w : probe_work_coord(entry.scope, entry.depends_on_context, r, ctx);
        const auto b = ts_batch.stage_ms(entry.scope, w, r, ctx);
        if (!b.ok && opts.allow_vram_skip_wide && r != active_rows.front()) {
          // A wide row whose measurement contradicted the narrower ones (rule (a) dropped its point) prices nothing:
          // the widths it would price stay unmeasured, as for a row the VRAM could not hold. The narrowest row of a
          // series, the default run's, still refuses the whole startup.
          log::info("flyx: startup measurement: %s dropped (%s)", row_label.c_str(), b.missing.c_str());
          report->scopes_skipped_for_vram.push_back(row_label);
          ++vram_skipped_rows;
          continue;
        }
        if (!b.ok) {
          report->ok = false;
          report->missing_scopes.push_back(b.missing);
          for (const auto& series : index) {
            const plan::KernelScope measured{
                series.kernel, series.dims, series.device, series.precision, series.cpu_threads};
            if (series.batch != target_batch || !(measured == entry.scope)) continue;
            for (const auto& sample : series.contradictions)
              log::info("flyx: startup contradiction: %s rows %d (%g work, %g..%g ms) vs %d (%g work, %g..%g ms)",
                        series.kernel.c_str(), sample.lo.rows, sample.lo.work, sample.lo.min_ms, sample.lo.max_ms,
                        sample.hi.rows, sample.hi.work, sample.hi.min_ms, sample.hi.max_ms);
          }
          report->refusal_reason =
              "startup measurement refused: physical contradiction invalidated scope: " + b.missing;
          if (!opts.scopes_optional) return false;
          continue;
        }
        ++verified_rows;
      }
      // A series whose every row is a VRAM-skipped wide row (the wide half of a split scope, on a model whose
      // weights leave no room for wide passes: Inkling-2's experts and dense layers stay resident) has no point
      // to verify: the widths it would price stay unmeasured and are listed in scopes_skipped_for_vram.
      if (verified_rows == 0 && vram_skipped_rows == int(active_rows.size())) continue;
      // Wide rows the VRAM could not hold (listed in scopes_skipped_for_vram) leave a series fewer than two points:
      // it prices the widths it did measure and nothing beyond them, and the widths it lacks stay unmeasured. That is
      // not a refusal of the whole startup (the narrow widths, the default run, need none of them).
      if ((allowed_width_skip || vram_skipped_rows > 0) && verified_rows < 2) continue;
      if (opts.allow_vram_skip_wide && !entry.depends_on_context && verified_rows < 2) {
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        report->missing_scopes.push_back(lbl + " (<2 non-VRAM-skipped points)");
        std::string rows_text;
        for (int r : active_rows) rows_text += (rows_text.empty() ? "" : ",") + std::to_string(r);
        std::string skipped_text;
        for (int r : active_rows)
          if (std::find(report->scopes_skipped_for_vram.begin(), report->scopes_skipped_for_vram.end(),
                        format_kernel_scope(entry.scope, r, 0)) != report->scopes_skipped_for_vram.end())
            skipped_text += (skipped_text.empty() ? "" : ",") + std::to_string(r);
        report->refusal_reason = "startup measurement refused: <2 points remained after VRAM skips: " + lbl +
                                 " (batch=" + std::to_string(int(target_batch)) + ", rows=[" + rows_text +
                                 "], verified=" + std::to_string(verified_rows) + ", skipped rows [" + skipped_text + "])";
        if (!opts.scopes_optional) return false;
      }
    }
  }

  if (opts.scopes_optional && !report->missing_scopes.empty()) {
    std::string reason = "startup measurement incomplete (optional scopes): missing scopes: ";
    for (size_t i = 0; i < report->missing_scopes.size(); ++i) {
      if (i) reason += "; ";
      reason += report->missing_scopes[i];
    }
    reason += " (" + machine_load_text() + ")";
    report->refusal_reason = std::move(reason);
    log::warn("flyx: %s", report->refusal_reason.c_str());
  }

  // Never persist a partial table: an optional-scope run may legitimately miss scopes, and caching that
  // partial table would poison later strict loads that reuse it.
  if (opts.persist_on_success && report->missing_scopes.empty() && !opts.cache_dir.empty() && !cache_key.empty()) {
    const bool saved_shared =
        save_startup_measurements(opts.cache_dir, cache_key, *speed, report->event_overhead_ms);
    const bool saved_model =
        model_cache_key.empty() ? true : save_model_startup_measurements(opts.cache_dir, model_cache_key, *speed);
    report->saved_to_cache = saved_shared && saved_model;
  }

  report->ok = true;
  return true;
}

}  // namespace flyx::exec
