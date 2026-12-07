// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/startup_measurement.h"
#include "core/exec/backend_abilities_adapter.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "core/interfaces/atomic_file.h"
#include "core/interfaces/startup_probe.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/time_source.h"
#include "nlohmann/json.hpp"

namespace flyx::exec {
namespace {

constexpr size_t kMaxStartupCacheBytes = 16u << 20;
constexpr double kMaxStartupBudgetMs = 300000.0;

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
  return structural_dims_key(a.dims) == structural_dims_key(b.dims);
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

std::optional<std::pair<double, double>> find_kernel_point_stats(
    const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch, const plan::KernelScope& scope,
    bool depends_on_context, int rows, int context_pos, int min_samples, double expected_work = 0.0) {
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
      const double w = p.work > 0.0 ? p.work : expected_work;
      if (i >= ls.excluded.size() || !ls.excluded[i]) {
        return std::pair<double, double>{w, p.min_ms};
      }
      // A contradictory sample stays excluded from pricing. If the remaining
      // points already bound this measured shape, probing it again on reload
      // adds no coverage.
      const auto bound = plan::evaluate_two_rule_series_bound(ls, p.work, false);
      if (bound.ok && bound.bound_ms > 0) {
        return std::pair<double, double>{w, p.min_ms > 0.0 ? p.min_ms : bound.bound_ms};
      }
    }
  }
  return std::nullopt;
}

bool has_kernel_point(const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch,
                      const plan::KernelScope& scope, bool depends_on_context, int rows, int context_pos,
                      int min_samples, double expected_work = 0.0) {
  return find_kernel_point_stats(index, batch, scope, depends_on_context, rows, context_pos, min_samples,
                                 expected_work)
      .has_value();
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

std::optional<std::pair<double, double>> find_transfer_point_le(
    const std::vector<plan::LogicalMeasurementSeries>& index, plan::BatchKind batch,
    interfaces::WorkStage::Device dev, plan::HostMemoryClass mem_class, double max_bytes) {
  std::optional<std::pair<double, double>> best;
  for (const auto& ls : index) {
    if (ls.batch != batch || ls.varies != plan::MeasurementSeries::Varies::bytes) continue;
    if (ls.device != dev || ls.host_memory_class != mem_class) continue;
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count < 2 || !(p.bytes > 0.0) || p.bytes > max_bytes * (1.0 + 1e-9)) continue;
      if (!best || p.bytes > best->first) {
        best = std::pair<double, double>{p.bytes, p.min_ms};
      }
    }
  }
  return best;
}

std::optional<std::pair<double, double>> find_pinned_h2d_copy_start_point(
    const std::vector<plan::LogicalMeasurementSeries>& index, int min_samples) {
  std::optional<std::pair<double, double>> best;
  for (const auto& ls : index) {
    if (ls.batch != plan::BatchKind::single || ls.varies != plan::MeasurementSeries::Varies::bytes) continue;
    if (ls.device != interfaces::WorkStage::Device::pcie_h2d || ls.host_memory_class != plan::HostMemoryClass::pinned) {
      continue;
    }
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count < min_samples || !(p.bytes > 0.0) || p.bytes > 4096.0 * (1.0 + 1e-9)) continue;
      if (!best || near_val(p.bytes, 4096.0) || p.bytes > best->first) {
        best = std::pair<double, double>{p.min_ms, std::max(0.0, p.max_ms - p.min_ms)};
        if (near_val(p.bytes, 4096.0)) return best;
      }
    }
  }
  return best;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
  return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
}

uint64_t parse_vram_shortage_bytes(const char* err) {
  if (!err || !*err) return 0;
  const std::string s(err);
  // Parses backend OOM strings of the form:
  // "out of GPU memory: <X> [B|KiB|MiB|GiB|KB|MB|GB] asked, <Y> MiB free, of which flyx keeps <Z> MiB ..."
  auto parse_size_near = [&](size_t pos_start, size_t pos_end, double* out_bytes) -> bool {
    if (pos_start >= pos_end || pos_end > s.size()) return false;
    const std::string sub = s.substr(pos_start, pos_end - pos_start);
    char* endp = nullptr;
    const double val = std::strtod(sub.c_str(), &endp);
    if (endp == sub.c_str() || !(val >= 0.0) || !std::isfinite(val)) return false;
    while (*endp == ' ') ++endp;
    double mult = 1.0;
    if (std::strncmp(endp, "GiB", 3) == 0 || std::strncmp(endp, "GB", 2) == 0) mult = 1024.0 * 1024.0 * 1024.0;
    else if (std::strncmp(endp, "MiB", 3) == 0 || std::strncmp(endp, "MB", 2) == 0) mult = 1024.0 * 1024.0;
    else if (std::strncmp(endp, "KiB", 3) == 0 || std::strncmp(endp, "KB", 2) == 0) mult = 1024.0;
    *out_bytes = val * mult;
    return true;
  };
  const size_t asked_pos = s.find(" asked");
  const size_t colon_pos = s.rfind(':', asked_pos);
  const size_t free_pos = s.find(" free", asked_pos);
  const size_t keeps_pos = s.find(" keeps ", free_pos);
  if (asked_pos == std::string::npos || colon_pos == std::string::npos || free_pos == std::string::npos) return 0;
  double asked_b = 0.0, free_b = 0.0, floor_b = 0.0;
  if (!parse_size_near(colon_pos + 1, asked_pos, &asked_b)) return 0;
  const size_t comma_pos = s.find(',', asked_pos);
  if (comma_pos == std::string::npos || comma_pos >= free_pos) return 0;
  if (!parse_size_near(comma_pos + 1, free_pos, &free_b)) return 0;
  if (keeps_pos != std::string::npos) {
    (void)parse_size_near(keeps_pos + 7, s.size(), &floor_b);
  }
  const double avail_b = std::max(0.0, free_b - floor_b);
  if (asked_b > avail_b) {
    return static_cast<uint64_t>(std::ceil(asked_b - avail_b));
  }
  return 0;
}

std::string format_vram_skip_label(const std::string& base_label, uint64_t shortage_bytes, const std::string& err) {
  if (shortage_bytes > 0) {
    return base_label + " (short_bytes=" + std::to_string(shortage_bytes) + ")";
  }
  if (!err.empty()) {
    return base_label + " (" + err + ")";
  }
  return base_label;
}

bool label_matches_vram_skip(const std::vector<std::string>& skipped, const std::string& base_label) {
  for (const auto& s : skipped) {
    if (s == base_label || s.rfind(base_label + " (", 0) == 0) return true;
  }
  return false;
}

void merge_loaded_startup_cache(const plan::SpeedTable& loaded, plan::SpeedTable* target) {
  if (!target) return;
  bool changed = false;
  for (const auto& ms : loaded.measurement_series) {
    std::string diag;
    if (plan::insert_measurement_series(*target, ms, &diag)) changed = true;
  }
  for (const auto& cp : loaded.concurrent_ram_profiles) {
    bool exists = false;
    for (const auto& ex : target->concurrent_ram_profiles) {
      if (ex.memory_class == cp.memory_class && ex.cpu_threads == cp.cpu_threads &&
          near_val(ex.probe_bytes, cp.probe_bytes)) {
        exists = true;
        break;
      }
    }
    if (!exists) {
      target->concurrent_ram_profiles.push_back(cp);
      changed = true;
    }
  }
  auto adopt_fixed = [&](plan::SpeedTableValue& dst, const plan::SpeedTableValue& src) {
    if (!plan::is_measured_fixed_cost(dst) && plan::is_measured_fixed_cost(src)) {
      dst = src;
      changed = true;
    }
  };
  adopt_fixed(target->disk_read_bytes_per_ms, loaded.disk_read_bytes_per_ms);
  adopt_fixed(target->shared_ram_bytes_per_ms, loaded.shared_ram_bytes_per_ms);
  adopt_fixed(target->copy_start_ms, loaded.copy_start_ms);
  adopt_fixed(target->sync_ms, loaded.sync_ms);
  if (changed) ++target->version;
}

bool has_residency_series_pair(const plan::SpeedTable& speed, plan::ResidencySeries::Direction dir,
                               int min_small_samples, size_t min_points) {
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
  const int d = std::min(cold_n, r * top_k);
  out_rc.rows_per_expert[size_t(layer_idx)] =
      plan::bound_rows_per_expert(experts, place.cold_expert_indices, plan::ExpertTouch{d, double(r) * double(top_k)});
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
        ScopesToMeasure::PassLayerPoint point{mode, work->stages.front().dims.weight_storage_block, rows, round, -1, {}};
        for (const auto& st : work->stages) {
          if ((st.stage_id == "dispatch") != (mode == FLYX_STARTUP_ROUND_DISPATCH)) continue;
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
  if (std::isfinite(min_pcie_stage_bytes) && min_pcie_stage_bytes > 0.0) {
    const double tiny_floor = std::max(256.0, std::floor(min_pcie_stage_bytes));
    if (tiny_b <= 0.0 || tiny_floor < tiny_b) tiny_b = tiny_floor;
  }
  push_unique_pos(out.transfer_bytes, tiny_b);
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_expert_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_layer_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.max_batch_bytes);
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

  push_unique_pos(out.residency_shrink_bytes, residency_sizes.small_shrink_bytes);
  push_unique_pos(out.residency_shrink_bytes, residency_sizes.large_shrink_bytes);
  std::sort(out.residency_shrink_bytes.begin(), out.residency_shrink_bytes.end());

  push_unique_pos(out.residency_grow_bytes, residency_sizes.small_grow_bytes);
  push_unique_pos(out.residency_grow_bytes, residency_sizes.large_grow_bytes);
  std::sort(out.residency_grow_bytes.begin(), out.residency_grow_bytes.end());

  out.measure_graph_capture = measure_graph_capture;
  return out;
}

std::string startup_cache_key(const StartupCacheIdentity& id) {
  return "startup_v4|" + sanitize(id.gpu_name) + "|" + std::to_string(id.mem_total) + "|sm" +
         std::to_string(id.sm_major) + "." + std::to_string(id.sm_minor) + "x" + std::to_string(id.sm_count) + "|" +
         sanitize(id.driver_version) + "|" + sanitize(id.backend_name) + "|" + sanitize(id.backend_build);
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
                     {"sm_clock_mhz", p.sm_clock_mhz}});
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
  if (j.contains("residency_series") && j["residency_series"].is_array()) {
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
                                               int probe_max_ctx) {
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
    const int32_t abi_repeats = (repeats == 2) ? 2 : std::max(3, repeats);
    flyx_startup_point_result out{};
    if (api->startup_measure_pcie(d_flag, pinned, static_cast<uint64_t>(bytes), abi_repeats, &out) != 0 ||
        !out.ok) {
      r.vram_skipped = out.vram_skipped != 0;
      r.error = out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_pcie failed");
      if (r.vram_skipped) r.vram_shortage_bytes = parse_vram_shortage_bytes(r.error.c_str());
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
      bool measured = false;
      int delta = 0;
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
    std::vector<Tier> tiers;  // [0]=small_delta, [1]=large_delta
    double small_req_bytes[2] = {0.0, 0.0};  // requested bytes mapped to small tier per direction
    bool probed = false;
    bool probe_ok = false;
    std::string error;
  };
  auto res_cache = std::make_shared<SharedResidencySamples>();
  res_cache->tiers.resize(2);

  const auto query_free = ops.query_free_vram;
  ops.measure_residency = [api, bm_for_residency, experts_home, res_cache, query_free](
                              plan::ResidencySeries::Direction dir, double bytes, int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!api || !bm_for_residency || !api->set_expert_residency || experts_home <= 0 || !(bytes > 0)) {
      r.error = "residency probe unavailable";
      return r;
    }
    const int n = std::max(3, repeats);
    if (!res_cache->probed) {
      res_cache->probed = true;
      flyx_residency_cost cap{};
      if (api->set_expert_residency(bm_for_residency, -1, &cap) != 0) {
        res_cache->error = "backend refused residency capability query";
        r.error = res_cache->error;
        return r;
      }
      int actual_home = experts_home;
      const uint64_t f0 = query_free ? query_free() : 0;
      if (f0 > 0) {
        const uint64_t margin = std::min<uint64_t>(f0 / 4, 32ull << 20);
        auto vram_ok = [&]() -> bool { return query_free() + margin >= f0; };
        const int away1 = std::max(0, experts_home - 1);
        flyx_residency_cost c1{};
        const bool away_ok = (api->set_expert_residency(bm_for_residency, away1, &c1) == 0) && vram_ok();
        bool rest_ok = false;
        if (away_ok) {
          flyx_residency_cost c2{};
          rest_ok = (api->set_expert_residency(bm_for_residency, experts_home, &c2) == 0) && vram_ok();
        }
        if (!away_ok || !rest_ok) {
          // Opened VMM resident count can exceed backend's initial gpu_experts baseline; calibrate
          // actual_home to the highest residency that preserves initial free VRAM before probing deltas.
          int lo = 0;
          int hi = away_ok ? (experts_home - 1) : std::max(0, away1 - 1);
          int best_h = 0;
          while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            flyx_residency_cost cm{};
            if (api->set_expert_residency(bm_for_residency, mid, &cm) == 0 && vram_ok()) {
              best_h = mid;
              lo = mid + 1;
            } else {
              hi = mid - 1;
            }
          }
          actual_home = std::max(1, best_h);
          flyx_residency_cost rf{};
          (void)api->set_expert_residency(bm_for_residency, actual_home, &rf);
        }
      }
      auto restore_home = [&, actual_home]() {
        flyx_residency_cost noop{};
        return api->set_expert_residency(bm_for_residency, actual_home, &noop) == 0;
      };
      auto run_delta = [&, actual_home](int delta, SharedResidencySamples::Tier* out_t, int target_samples) -> bool {
        const int away = std::max(0, actual_home - std::min(actual_home, delta));
        if (away == actual_home) return false;
        double s_min = std::numeric_limits<double>::infinity();
        double s_max = 0.0;
        double g_min = std::numeric_limits<double>::infinity();
        double g_max = 0.0;
        double s_bytes = 0.0, g_bytes = 0.0;
        uint32_t s_pages = 0, g_pages = 0;
        int got = 0;
        for (int rep = 0; rep < target_samples; ++rep) {
          flyx_residency_cost down{}, up{};
          if (api->set_expert_residency(bm_for_residency, away, &down) != 0) {
            (void)restore_home();
            return false;
          }
          if (api->set_expert_residency(bm_for_residency, actual_home, &up) != 0) {
            return false;
          }
          if (down.pages <= 0 || up.pages <= 0 || down.bytes == 0 || up.bytes == 0 || !(down.ms > 0) ||
              !(up.ms > 0)) {
            return false;
          }
          if (s_bytes > 0 && (double(down.bytes) != s_bytes || double(up.bytes) != g_bytes)) {
            return false;
          }
          s_bytes = double(down.bytes);
          g_bytes = double(up.bytes);
          s_pages = down.pages;
          g_pages = up.pages;
          s_min = std::min(s_min, down.ms);
          s_max = std::max(s_max, down.ms);
          g_min = std::min(g_min, up.ms);
          g_max = std::max(g_max, up.ms);
          ++got;
        }
        if (got < target_samples || !(s_bytes > 0) || !(g_bytes > 0)) return false;
        out_t->measured = true;
        out_t->delta = delta;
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

      // 1. Discover smallest delta that moves >= 1 VMM page in BOTH shrink and grow-back directions.
      int small_d = 0;
      for (int try_d = 1; try_d <= actual_home; try_d *= 2) {
        const int away = std::max(0, actual_home - try_d);
        flyx_residency_cost down{}, up{};
        if (api->set_expert_residency(bm_for_residency, away, &down) != 0) {
          (void)restore_home();
          break;
        }
        const bool restored = (api->set_expert_residency(bm_for_residency, actual_home, &up) == 0);
        if (!restored) break;
        if (down.pages > 0 && down.bytes > 0 && up.pages > 0 && up.bytes > 0) {
          small_d = try_d;
          break;
        }
      }
      if (small_d <= 0 || !run_delta(small_d, &res_cache->tiers[0], n)) {
        res_cache->error = "residency small_delta probe failed to move any page";
        r.error = res_cache->error;
        return r;
      }

      // 2. Discover genuinely distinct large_delta moving strictly more bytes than small_delta.
      // Section 11b Item 9: large residency delta uses 2 timed samples (minimum required) to save first-boot latency.
      int large_d = std::min(actual_home, std::max(small_d * 4, std::max(small_d + 1, actual_home / 4)));
      bool got_large = false;
      while (large_d > small_d && large_d <= actual_home) {
        if (run_delta(large_d, &res_cache->tiers[1], 2) &&
            res_cache->tiers[1].shrink_bytes > res_cache->tiers[0].shrink_bytes &&
            res_cache->tiers[1].grow_bytes > res_cache->tiers[0].grow_bytes) {
          got_large = true;
          break;
        }
        if (large_d == actual_home) break;
        large_d = std::min(actual_home, large_d * 2);
      }
      if (!got_large) {
        res_cache->error = "residency large_delta probe failed to produce a distinct larger byte size";
        r.error = res_cache->error;
        return r;
      }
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
      ti = 1;
    }
    const auto& t = res_cache->tiers[ti];
    r.ok = true;
    r.measured_bytes = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_bytes : t.grow_bytes;
    r.measured_pages = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_pages : t.grow_pages;
    r.host_mirror_present =
        (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_host_mirror : t.grow_host_mirror;
    r.graph_invalidations = t.graph_invalidations;
    r.min_ms = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_min_ms : t.grow_min_ms;
    r.max_ms = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_max_ms : t.grow_max_ms;
    r.sample_count = t.sample_count;
    return r;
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
      // Rule 11 (>= 0.5 s): repeats == 2 signals no-warmup 0 + 2 timed runs (Rule 9).
      const int32_t abi_repeats = (repeats == 2) ? 2 : std::max(3, repeats);
      if (api->startup_measure_cpu_moe(bm_for_residency, -1, rows, scope.cpu_threads, abi_repeats, &out) != 0 ||
          !out.ok) {
        r.vram_skipped = out.vram_skipped != 0;
        r.error = out.error[0] ? out.error : (api->last_error ? api->last_error() : "startup_measure_cpu_moe failed");
        if (r.vram_skipped) r.vram_shortage_bytes = parse_vram_shortage_bytes(r.error.c_str());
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
      if (r.vram_skipped) r.vram_shortage_bytes = parse_vram_shortage_bytes(r.error.c_str());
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
    auto sm_clock = [api]() {
      flyx_device_stats stats{};
      return api->device_stats && api->device_stats(&stats) == 0 ? stats.sm_clock_mhz : -1;
    };
    ops.query_width_room = [api, bm_for_residency](int width) -> std::optional<StartupWidthRoom> {
      if (flyx_backend_has_prefill_workspace(api)) {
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
    ops.measure_pass_work = [api, bm_for_residency, sm_clock](int mode, int block, int rows, int context_pos, int repeats) {
      flyx_startup_stage_req req{};
      req.block_index = block;
      req.rows = rows;
      req.context_pos = context_pos;
      req.repeats = repeats;
      req.force_round = mode;
      flyx_startup_stages_result out{};
      BlockStageSample sample;
      if (api->startup_measure_stages(bm_for_residency, &req, &out) != 0 || !out.ok) {
        sample.error = api->last_error ? api->last_error() : "fixed work probe failed";
        return sample;
      }
      sample.ok = true;
      sample.sm_clock_mhz = sm_clock();
      for (int i = 0; i < out.n_stages && i < 16; ++i) {
        const auto& s = out.stages[i];
        sample.stages.push_back({s.stage_id, s.min_ms, s.max_ms, s.sample_count, {}});
      }
      return sample;
    };
    auto run_stage_probe = [api, bm_for_residency, find_rep_block, probe_max_ctx, sm_clock](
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
      // Rule 11 (>= 0.5 s): repeats == 2 signals no-warmup 0 + 2 timed runs (Rule 9).
      req.repeats = (repeats == 2) ? 2 : std::max(3, repeats);
      req.force_round = force_round;
      req.fused = 1;
      const bool single_stage = (expected_stage_ids.size() == 1);
      if (single_stage && expected_stage_ids[0] == "moe_merge") {
        req.bypass_cold_cpu = 2;
        if (context_pos < 0) req.context_pos = -context_pos;  // partial top_k override for moe_merge
      } else if (single_stage && expected_stage_ids[0] == "moe_gpu_act") {
        req.bypass_cold_cpu = 3;
      } else if (single_stage && expected_stage_ids[0] == "moe_gpu" && context_pos < 0) {
        req.bypass_cold_cpu = 10 + (-context_pos);  // partial top_k override for moe_gpu
        req.context_pos = 0;
      } else {
        req.bypass_cold_cpu = 1;
      }
      const int ctx_need = std::max(probe_max_ctx, std::max(0, context_pos) + rows + FLYX_MAX_ROWS + 64);
      req.probe_max_ctx = ctx_need;
      flyx_startup_stages_result out{};
      if (api->startup_measure_stages(bm_for_residency, &req, &out) != 0) {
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
      sample.sm_clock_mhz = sm_clock();
      if (out.error[0]) sample.error = out.error;
      if (sample.vram_skipped) sample.vram_shortage_bytes = parse_vram_shortage_bytes(sample.error.c_str());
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

namespace {

struct TransferLadderResult {
  int scopes_measured = 0;
  int scopes_reused = 0;
};

TransferLadderResult measure_transfer_ladder_for_class(
    plan::BatchKind target_batch, interfaces::WorkStage::Device dev, plan::HostMemoryClass mc,
    const std::vector<double>& byte_points, const StartupProbeOps& ops, int repeats, bool allow_vram_skip_wide,
    const std::function<bool()>& budget_ok, const std::vector<plan::LogicalMeasurementSeries>& index,
    plan::SpeedTable* speed, std::vector<BudgetSkippedScope>* budget_skips, std::vector<std::string>* vram_skips,
    std::vector<std::string>* missing_scopes) {
  TransferLadderResult res;
  if (!speed || byte_points.empty()) return res;
  const plan::TimeSource ts_batch(*speed, target_batch);
  std::vector<plan::MeasurementSeries::Point> new_pts;
  bool has_last = false;
  bool last_measured_live = false;
  double last_bytes = 0.0;
  double last_min_ms = 0.0;

  for (double bytes : byte_points) {
    if (!(bytes > 0.0) || !std::isfinite(bytes)) continue;
    const bool can_est = has_last && last_bytes > 0.0 && last_min_ms >= 20.0;
    const double est_ms = can_est ? (last_min_ms * (bytes / last_bytes)) : 0.0;
    const bool est_slow =
        has_last && last_bytes > 0.0 && (last_min_ms >= 500.0 || (can_est && est_ms >= 500.0));
    const int cache_min_samples = est_slow ? 2 : repeats;

    bool covered = has_transfer_point(index, target_batch, dev, mc, bytes, cache_min_samples);
    std::optional<std::pair<double, double>> le_pt;
    if (!covered) {
      const auto tb = ts_batch.pcie_transfer_ms(dev, mc, bytes, /*collect_basis=*/false);
      if (tb.ok && (tb.sample_count >= cache_min_samples || (tb.ms - tb.noise_ms) >= 500.0)) {
        covered = true;
        le_pt = find_transfer_point_le(index, target_batch, dev, mc, bytes);
      }
    } else {
      le_pt = find_transfer_point_le(index, target_batch, dev, mc, bytes);
    }
    if (covered) {
      ++res.scopes_reused;
      has_last = true;
      last_measured_live = false;
      if (le_pt) {
        last_bytes = le_pt->first;
        last_min_ms = le_pt->second;
      } else {
        last_bytes = bytes;
      }
      continue;
    }

    // Section 11b Rule 11: stop if estimated single call exceeds 1.0 s.
    if (can_est && est_ms > 1000.0) {
      if (budget_skips) {
        BudgetSkippedScope bss;
        bss.scope.device = dev;
        bss.scope_label = transfer_scope_text(dev, mc, bytes);
        bss.stop_work = bytes;
        bss.last_measured_work = last_bytes;
        bss.last_single_call_ms = last_min_ms;
        bss.estimated_single_call_ms = est_ms;
        bool dup = false;
        for (const auto& ex : *budget_skips) {
          if (ex.scope_label == bss.scope_label) {
            dup = true;
            break;
          }
        }
        if (!dup) budget_skips->push_back(std::move(bss));
      }
      break;
    }

    if (!budget_ok() || !ops.measure_pcie) {
      if (missing_scopes) missing_scopes->push_back(transfer_scope_text(dev, mc, bytes));
      continue;
    }
    const bool want_no_warmup = est_slow && last_measured_live;
    const int pt_repeats = want_no_warmup ? 2 : repeats;
    const int pt_min_samples = want_no_warmup ? 2 : repeats;
    const ProbePointResult pr = ops.measure_pcie(dev, mc, bytes, pt_repeats);
    if (pr.vram_skipped) {
      const std::string raw_label = transfer_scope_text(dev, mc, bytes);
      if (vram_skips) vram_skips->push_back(format_vram_skip_label(raw_label, pr.vram_shortage_bytes, pr.error));
      if (!allow_vram_skip_wide) {
        if (missing_scopes) missing_scopes->push_back(raw_label + " (VRAM skipped)");
      } else if (last_bytes > 0.0 && bytes > last_bytes * 1.1) {
        // Bisect down from a VRAM-skipped transfer ceiling so intermediate fitting byte sizes remain covered.
        double lo = last_bytes;
        double hi = bytes;
        std::optional<ProbePointResult> best_pr;
        for (int step = 0; step < 7 && (hi - lo) > lo * 0.02 && budget_ok(); ++step) {
          const double mid = std::floor(0.5 * (lo + hi));
          if (!(mid > lo) || !(mid < hi)) break;
          const ProbePointResult mpr = ops.measure_pcie(dev, mc, mid, pt_repeats);
          if (mpr.ok && mpr.sample_count >= pt_min_samples && mpr.min_ms > 0.0 && mpr.max_ms >= mpr.min_ms) {
            best_pr = mpr;
            if (best_pr->measured_bytes <= 0.0) best_pr->measured_bytes = mid;
            lo = mid;
          } else {
            hi = mid;
          }
        }
        if (best_pr.has_value()) {
          plan::MeasurementSeries::Point pt;
          pt.bytes = best_pr->measured_bytes;
          pt.work = pt.bytes;
          pt.min_ms = best_pr->min_ms;
          pt.max_ms = best_pr->max_ms;
          pt.sample_count = best_pr->sample_count;
          new_pts.push_back(pt);
          has_last = true;
          last_measured_live = true;
          last_bytes = pt.bytes;
          last_min_ms = pt.min_ms;
          ++res.scopes_measured;
        }
      }
      continue;
    }
    if (!pr.ok || pr.sample_count < pt_min_samples || !(pr.min_ms > 0.0) || !(pr.max_ms >= pr.min_ms)) {
      if (missing_scopes) missing_scopes->push_back(transfer_scope_text(dev, mc, bytes));
      continue;
    }
    plan::MeasurementSeries::Point pt;
    pt.bytes = pr.measured_bytes > 0.0 ? pr.measured_bytes : bytes;
    pt.work = pt.bytes;
    pt.min_ms = pr.min_ms;
    pt.max_ms = pr.max_ms;
    pt.sample_count = pr.sample_count;
    new_pts.push_back(pt);
    has_last = true;
    last_measured_live = true;
    last_bytes = pt.bytes;
    last_min_ms = pt.min_ms;
    ++res.scopes_measured;
    if (dev == interfaces::WorkStage::Device::pcie_h2d && mc == plan::HostMemoryClass::pinned &&
        pt.bytes <= 4096.0 && !plan::is_measured_fixed_cost(speed->copy_start_ms)) {
      speed->copy_start_ms = {pr.min_ms, plan::TimeCountedBy::measurement, pr.sample_count, "pcie_h2d_4k_launch",
                              false, std::max(0.0, pr.max_ms - pr.min_ms)};
      ++speed->version;
    }
  }
  if (!new_pts.empty()) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.batch = target_batch;
    ms.device = dev;
    ms.host_memory_class = mc;
    ms.points = std::move(new_pts);
    std::string diag;
    plan::insert_measurement_series(*speed, ms, &diag);
    ++speed->version;
  }
  return res;
}

bool mirror_single_transfer_series_to_batch(plan::SpeedTable* speed, plan::BatchKind target_batch,
                                            interfaces::WorkStage::Device dev, plan::HostMemoryClass mc) {
  if (!speed || target_batch == plan::BatchKind::single) return false;
  bool mirrored = false;
  const size_t n = speed->measurement_series.size();
  for (size_t i = 0; i < n; ++i) {
    const auto& src = speed->measurement_series[i];
    if (src.batch != plan::BatchKind::single || src.varies != plan::MeasurementSeries::Varies::bytes) continue;
    if (src.device != dev || src.host_memory_class != mc || src.points.empty()) continue;
    plan::MeasurementSeries dst = src;
    dst.batch = target_batch;
    std::string diag;
    if (plan::insert_measurement_series(*speed, dst, &diag)) {
      ++speed->version;
      mirrored = true;
    }
  }
  return mirrored;
}

}  // namespace

uint64_t compute_pre_open_pcie_top_bytes(const flyx_model_desc& desc) {
  if (desc.n_blocks <= 0 || !desc.blocks || desc.n_weights <= 0 || !desc.weights) return 0;

  std::unordered_set<int> draft_blocks;
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      if (b.mtp.attn >= 0) draft_blocks.insert(b.mtp.attn);
      if (b.mtp.mlp >= 0) draft_blocks.insert(b.mtp.mlp);
      if (b.mtp.hc_attn >= 0) draft_blocks.insert(b.mtp.hc_attn);
      if (b.mtp.hc_ffn >= 0) draft_blocks.insert(b.mtp.hc_ffn);
      if (b.mtp.hc_head >= 0) draft_blocks.insert(b.mtp.hc_head);
    } else if (b.kind == FLYX_BLOCK_DFLASH2) {
      for (int k = 0; k < b.dflash2.layers; ++k) draft_blocks.insert(b.dflash2.first_layer + k);
    } else if (b.kind == FLYX_BLOCK_DSPARK) {
      for (int k = 0; k < b.dspark.layers; ++k) draft_blocks.insert(b.dspark.first_layer + k);
    } else if (b.kind == FLYX_BLOCK_DSPINE) {
      for (int k = 0; k < b.dspine.layers; ++k) draft_blocks.insert(b.dspine.first_layer + k);
    } else if (b.kind == FLYX_BLOCK_DV) {
      for (int k = 0; k < b.dv.layers; ++k) draft_blocks.insert(b.dv.first_layer + k);
    }
  }

  auto add_w = [&](int wi, std::unordered_set<int>& seen, uint64_t& sum) {
    if (wi < 0 || wi >= desc.n_weights || !seen.insert(wi).second) return;
    const flyx_weight& w = desc.weights[wi];
    if (w.t) sum = sat_add_u64(sum, w.t->nbytes);
    if (w.scale) sum = sat_add_u64(sum, w.scale->nbytes);
    if (w.scale2) sum = sat_add_u64(sum, w.scale2->nbytes);
  };
  auto add_loras = [&](const flyx_lora* loras, int count, std::unordered_set<int>& seen, uint64_t& sum) {
    for (int i = 0; i < count; ++i) {
      if (loras[i].rank > 0) {
        add_w(loras[i].a, seen, sum);
        add_w(loras[i].b, seen, sum);
      }
    }
  };

  struct LayerBlocks {
    std::vector<int> blocks;
  };
  std::vector<LayerBlocks> layers;
  bool expecting_ffn = false;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (draft_blocks.count(i)) continue;
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN) {
      layers.push_back({{i}});
      expecting_ffn = true;
    } else if (b.kind == FLYX_BLOCK_MLP || b.kind == FLYX_BLOCK_MOE) {
      if (expecting_ffn && !layers.empty()) {
        layers.back().blocks.push_back(i);
        expecting_ffn = false;
      } else {
        layers.push_back({{i}});
      }
    }
  }

  uint64_t top_bytes = 0;
  for (const auto& layer : layers) {
    std::unordered_set<int> dense_seen;
    std::unordered_set<int> exp_seen;
    uint64_t dense_bytes = 0;
    uint64_t routed_expert_bytes = 0;
    for (int bi : layer.blocks) {
      const flyx_block& b = desc.blocks[bi];
      if (b.kind == FLYX_BLOCK_ATTN) {
        add_w(b.attn.norm.w, dense_seen, dense_bytes);
        add_w(b.attn.q_norm.w, dense_seen, dense_bytes);
        add_w(b.attn.k_norm.w, dense_seen, dense_bytes);
        add_w(b.attn.q, dense_seen, dense_bytes);
        add_w(b.attn.k, dense_seen, dense_bytes);
        add_w(b.attn.v, dense_seen, dense_bytes);
        add_w(b.attn.o, dense_seen, dense_bytes);
        add_w(b.attn.q_b, dense_seen, dense_bytes);
        add_w(b.attn.k_b, dense_seen, dense_bytes);
        add_w(b.attn.v_b, dense_seen, dense_bytes);
        add_w(b.attn.o_b, dense_seen, dense_bytes);
        add_w(b.attn.sinks, dense_seen, dense_bytes);
        if (b.attn.has_indexer) {
          add_w(b.attn.index_q, dense_seen, dense_bytes);
          add_w(b.attn.index_k, dense_seen, dense_bytes);
          add_w(b.attn.index_q_norm.w, dense_seen, dense_bytes);
          add_w(b.attn.index_k_norm.w, dense_seen, dense_bytes);
        }
        add_loras(b.attn.lora, 4, dense_seen, dense_bytes);
      } else if (b.kind == FLYX_BLOCK_GDN) {
        add_w(b.gdn.norm.w, dense_seen, dense_bytes);
        add_w(b.gdn.out_norm.w, dense_seen, dense_bytes);
        add_w(b.gdn.qkv, dense_seen, dense_bytes);
        add_w(b.gdn.z, dense_seen, dense_bytes);
        add_w(b.gdn.b, dense_seen, dense_bytes);
        add_w(b.gdn.a, dense_seen, dense_bytes);
        add_w(b.gdn.out, dense_seen, dense_bytes);
        add_w(b.gdn.conv_w, dense_seen, dense_bytes);
        add_w(b.gdn.A_log, dense_seen, dense_bytes);
        add_w(b.gdn.dt_bias, dense_seen, dense_bytes);
        add_loras(b.gdn.lora, FLYX_GDN_LINS, dense_seen, dense_bytes);
      } else if (b.kind == FLYX_BLOCK_REL_ATTN) {
        add_w(b.rel_attn.q_norm_in.w, dense_seen, dense_bytes);
        add_w(b.rel_attn.k_norm_in.w, dense_seen, dense_bytes);
        add_w(b.rel_attn.v_norm_in.w, dense_seen, dense_bytes);
        add_w(b.rel_attn.q, dense_seen, dense_bytes);
        add_w(b.rel_attn.k, dense_seen, dense_bytes);
        add_w(b.rel_attn.v, dense_seen, dense_bytes);
        add_w(b.rel_attn.o, dense_seen, dense_bytes);
        add_w(b.rel_attn.gate, dense_seen, dense_bytes);
        add_w(b.rel_attn.rel, dense_seen, dense_bytes);
        add_w(b.rel_attn.rel_bias, dense_seen, dense_bytes);
        add_w(b.rel_attn.sink_proj, dense_seen, dense_bytes);
        add_w(b.rel_attn.k_conv, dense_seen, dense_bytes);
        add_w(b.rel_attn.v_conv, dense_seen, dense_bytes);
        add_w(b.rel_attn.post_conv, dense_seen, dense_bytes);
        add_w(b.rel_attn.k_conv_proj, dense_seen, dense_bytes);
        add_w(b.rel_attn.v_conv_proj, dense_seen, dense_bytes);
        add_w(b.rel_attn.res_query, dense_seen, dense_bytes);
        add_w(b.rel_attn.q_clip_w, dense_seen, dense_bytes);
        add_w(b.rel_attn.rel_clip_w, dense_seen, dense_bytes);
        add_w(b.rel_attn.loop_msg_query, dense_seen, dense_bytes);
        for (int k = 0; k < 3; ++k) {
          add_w(b.rel_attn.loop_ctrl_down[k], dense_seen, dense_bytes);
          add_w(b.rel_attn.loop_ctrl_gain[k], dense_seen, dense_bytes);
          add_w(b.rel_attn.loop_ctrl_forget[k], dense_seen, dense_bytes);
        }
      } else if (b.kind == FLYX_BLOCK_MLP) {
        add_w(b.mlp.norm.w, dense_seen, dense_bytes);
        add_w(b.mlp.gate, dense_seen, dense_bytes);
        add_w(b.mlp.up, dense_seen, dense_bytes);
        add_w(b.mlp.down, dense_seen, dense_bytes);
        add_loras(b.mlp.lora, 3, dense_seen, dense_bytes);
      } else if (b.kind == FLYX_BLOCK_MOE) {
        add_w(b.moe.norm.w, dense_seen, dense_bytes);
        add_w(b.moe.router, dense_seen, dense_bytes);
        add_w(b.moe.router_bias, dense_seen, dense_bytes);
        add_w(b.moe.router_logit_b, dense_seen, dense_bytes);
        add_w(b.moe.post_conv, dense_seen, dense_bytes);
        add_w(b.moe.res_query, dense_seen, dense_bytes);
        add_w(b.moe.loop_ctrl_down, dense_seen, dense_bytes);
        add_w(b.moe.loop_ctrl_gain, dense_seen, dense_bytes);
        add_w(b.moe.loop_ctrl_forget, dense_seen, dense_bytes);
        if (b.moe.has_shared) {
          add_w(b.moe.shared_gate, dense_seen, dense_bytes);
          add_w(b.moe.shared_up, dense_seen, dense_bytes);
          add_w(b.moe.shared_down, dense_seen, dense_bytes);
          add_w(b.moe.shared_router, dense_seen, dense_bytes);
        }
        add_w(b.moe.gate_up, exp_seen, routed_expert_bytes);
        add_w(b.moe.gate, exp_seen, routed_expert_bytes);
        add_w(b.moe.up, exp_seen, routed_expert_bytes);
        add_w(b.moe.down, exp_seen, routed_expert_bytes);
        add_w(b.moe.gate_b, exp_seen, routed_expert_bytes);
        add_w(b.moe.up_b, exp_seen, routed_expert_bytes);
        add_w(b.moe.down_b, exp_seen, routed_expert_bytes);
      }
    }
    top_bytes = std::max(top_bytes, std::max(dense_bytes, routed_expert_bytes));
  }
  return top_bytes;
}

std::vector<uint64_t> build_pre_open_pcie_ladder(uint64_t top_bytes) {
  std::vector<uint64_t> ladder;
  if (top_bytes == 0) return ladder;
  if (top_bytes <= 4096ull) {
    const uint64_t lo = std::max<uint64_t>(256ull, top_bytes / 2);
    if (lo < top_bytes) ladder.push_back(lo);
    ladder.push_back(top_bytes);
    return ladder;
  }
  static constexpr uint64_t kFixedSteps[] = {
      256ull,
      4096ull,
      65536ull,
      1ull << 20,
      4ull << 20,
      16ull << 20,
  };
  for (uint64_t s : kFixedSteps) {
    if (s < top_bytes) ladder.push_back(s);
  }
  for (uint64_t s = 32ull << 20; s < top_bytes;) {
    ladder.push_back(s);
    if (s > std::numeric_limits<uint64_t>::max() / 2) break;
    s *= 2;
  }
  if (ladder.empty() || ladder.back() != top_bytes) ladder.push_back(top_bytes);
  return ladder;
}

bool run_pre_open_pcie_measurement(uint64_t top_bytes, const StartupProbeOps& ops,
                                   const StartupMeasurementOptions& opts, plan::SpeedTable* speed,
                                   PreOpenPcieMeasurementReport* report) {
  if (!speed || !report) return false;
  *report = PreOpenPcieMeasurementReport{};
  report->top_bytes = top_bytes;
  const auto now_fn = ops.now_ms ? ops.now_ms : []() { return os::now_ms(); };
  const double start_ms = now_fn();
  const int repeats = std::max(3, opts.repeats);
  const double budget_ms = std::min(kMaxStartupBudgetMs, std::max(1.0, opts.budget_ms));

  report->free_vram_before = ops.query_free_vram ? ops.query_free_vram() : 0;

  const std::string cache_key = startup_cache_key(opts.cache_id);
  double cached_event_ms = 0.0;
  if (!opts.cache_dir.empty() && !cache_key.empty()) {
    plan::SpeedTable loaded_gpu;
    if (load_startup_measurements(opts.cache_dir, cache_key, &loaded_gpu, &cached_event_ms)) {
      report->loaded_from_cache = true;
      merge_loaded_startup_cache(loaded_gpu, speed);
    }
  }

  const std::vector<uint64_t> ladder_u64 = build_pre_open_pcie_ladder(top_bytes);
  if (ladder_u64.empty()) {
    report->cache_hit = report->loaded_from_cache;
    report->free_vram_after = ops.query_free_vram ? ops.query_free_vram() : 0;
    report->elapsed_ms = std::max(0.0, now_fn() - start_ms);
    report->ok = true;
    return true;
  }

  static constexpr std::pair<interfaces::WorkStage::Device, plan::HostMemoryClass> kClasses[4] = {
      {interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned},
      {interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned},
      {interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable},
      {interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pageable},
  };

  auto check_all_covered_upfront = [&]() -> bool {
    const plan::TimeSource ts(*speed, plan::BatchKind::single);
    const double lo_b = double(ladder_u64.front());
    const double hi_b = double(top_bytes);
    for (const auto& [dev, mc] : kClasses) {
      const auto tb_lo = ts.pcie_transfer_ms(dev, mc, lo_b, /*collect_basis=*/false);
      const auto tb_hi = ts.pcie_transfer_ms(dev, mc, hi_b, /*collect_basis=*/false);
      if (!tb_lo.ok || !tb_hi.ok) return false;
      if (tb_lo.sample_count < repeats && (tb_lo.ms - tb_lo.noise_ms) < 500.0) return false;
      if (tb_hi.sample_count < repeats && (tb_hi.ms - tb_hi.noise_ms) < 500.0) return false;
    }
    return true;
  };

  auto initial_index = plan::build_measurement_series_index(*speed);
  if (!plan::is_measured_fixed_cost(speed->copy_start_ms)) {
    if (const auto cs = find_pinned_h2d_copy_start_point(initial_index, repeats)) {
      speed->copy_start_ms = {cs->first, plan::TimeCountedBy::measurement, repeats, "pcie_h2d_4k_launch", false,
                              cs->second};
      ++speed->version;
    }
  }

  if (check_all_covered_upfront()) {
    report->cache_hit = true;
    report->scopes_measured = 0;
    report->scopes_reused_from_cache = 4 * int(ladder_u64.size());
    report->free_vram_after = ops.query_free_vram ? ops.query_free_vram() : 0;
    report->elapsed_ms = std::max(0.0, now_fn() - start_ms);
    report->ok = true;
    return true;
  }

  std::vector<double> ladder;
  ladder.reserve(ladder_u64.size());
  for (uint64_t b : ladder_u64) ladder.push_back(double(b));

  auto budget_ok = [&]() {
    if (now_fn() - start_ms >= budget_ms) {
      report->budget_exhausted = true;
      return false;
    }
    return true;
  };

  std::vector<std::string> missing_scopes;
  for (const auto& [dev, mc] : kClasses) {
    const auto res = measure_transfer_ladder_for_class(
        plan::BatchKind::single, dev, mc, ladder, ops, repeats, opts.allow_vram_skip_wide, budget_ok, initial_index,
        speed, &report->scopes_skipped_for_budget, &report->scopes_skipped_for_vram, &missing_scopes);
    report->scopes_measured += res.scopes_measured;
    report->scopes_reused_from_cache += res.scopes_reused;
  }

  // Verify Rule 4 (>= 2 healthy points or budget/vram handled cleanly) for every class.
  const plan::TimeSource ts_verify(*speed, plan::BatchKind::single);
  for (const auto& [dev, mc] : kClasses) {
    int verified = 0;
    for (double bytes : ladder) {
      const std::string raw_lbl = transfer_scope_text(dev, mc, bytes);
      if (opts.allow_vram_skip_wide && label_matches_vram_skip(report->scopes_skipped_for_vram, raw_lbl)) continue;
      bool budget_stopped = false;
      for (const auto& bs : report->scopes_skipped_for_budget) {
        if (bs.scope.device == dev && bs.stop_work > 0.0 && bytes >= bs.stop_work * (1.0 - 1e-6) &&
            bs.scope_label.find(mc == plan::HostMemoryClass::pinned ? "memory=pinned" : "memory=pageable") !=
                std::string::npos) {
          budget_stopped = true;
          break;
        }
      }
      if (budget_stopped) continue;
      const auto tb = ts_verify.pcie_transfer_ms(dev, mc, bytes, /*collect_basis=*/false);
      if (!tb.ok) {
        missing_scopes.push_back(raw_lbl);
      } else {
        ++verified;
      }
    }
    if (verified < 2 && ladder.size() >= 2) {
      missing_scopes.push_back(transfer_scope_text(dev, mc, 0) + " (<2 measured points)");
    }
  }

  report->free_vram_after = ops.query_free_vram ? ops.query_free_vram() : 0;
  report->elapsed_ms = std::max(0.0, now_fn() - start_ms);

  if (!missing_scopes.empty()) {
    std::vector<std::string> uniq;
    for (const auto& m : missing_scopes) {
      if (std::find(uniq.begin(), uniq.end(), m) == uniq.end()) uniq.push_back(m);
    }
    report->ok = false;
    report->refusal_reason = "pre-open PCIe measurement refused: missing scopes: ";
    for (size_t i = 0; i < uniq.size(); ++i) {
      if (i) report->refusal_reason += "; ";
      report->refusal_reason += uniq[i];
    }
    return false;
  }

  if (report->loaded_from_cache && report->scopes_measured == 0 && report->scopes_skipped_for_vram.empty()) {
    report->cache_hit = true;
  }

  if (opts.persist_on_success && !opts.cache_dir.empty() && !cache_key.empty() &&
      (report->scopes_measured > 0 || !report->loaded_from_cache)) {
    report->saved_to_cache = save_startup_measurements(opts.cache_dir, cache_key, *speed, cached_event_ms);
  }

  report->ok = true;
  return true;
}

bool run_startup_measurement(const ScopesToMeasure& scopes, const StartupProbeOps& ops,
                             const StartupMeasurementOptions& opts, plan::SpeedTable* speed,
                             StartupMeasurementReport* report) {
  if (!speed || !report) return false;
  *report = StartupMeasurementReport{};
  report->branch_points = scopes.branch_points;
  const auto now_fn = ops.now_ms ? ops.now_ms : []() { return os::now_ms(); };
  const double start_ms = now_fn();
  const int repeats = std::max(3, opts.repeats);
  const double budget_ms = std::min(kMaxStartupBudgetMs, std::max(1.0, opts.budget_ms));

  const std::string cache_key = startup_cache_key(opts.cache_id);
  const std::string model_cache_key = model_startup_cache_key(opts.cache_id);
  if (!opts.cache_dir.empty() && !cache_key.empty()) {
    double cached_event_ms = 0.0;
    plan::SpeedTable loaded_gpu;
    if (load_startup_measurements(opts.cache_dir, cache_key, &loaded_gpu, &cached_event_ms)) {
      report->loaded_from_cache = true;
      merge_loaded_startup_cache(loaded_gpu, speed);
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

  std::vector<plan::BatchKind> batch_kinds{plan::BatchKind::single};
  if (opts.measure_fused_decode) batch_kinds.push_back(plan::BatchKind::fused_decode);

  // Rule 11 helpers: per-series stop rule (> 1.0 s) and adaptive warm-up (>= 0.5 s).
  struct ScopeBudgetState {
    bool has_last = false;
    bool last_measured_live = false;
    double last_work = 0.0;
    double last_min_ms = 0.0;
    bool stopped = false;
    double stop_work = 0.0;
  };
  auto record_budget_skip = [&](const plan::KernelScope& sc, const std::string& label, double stop_w, double last_w,
                                double last_ms, double est_ms, int r, int ctx) {
    for (const auto& existing : report->scopes_skipped_for_budget) {
      if (existing.scope == sc && existing.rows == r && existing.context_pos == ctx) return;
    }
    report->scopes_skipped_for_budget.push_back(
        BudgetSkippedScope{sc, label, stop_w, last_w, last_ms, est_ms, r, ctx});
  };
  auto entry_point_work = [&](const ScopesToMeasure::KernelEntry& ke, int r, int ctx) -> double {
    std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
    if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
    double best = 0.0;
    for (const auto& al : aliases) {
      plan::KernelScope ks_a = ke.scope;
      ks_a.dims = al.dims;
      const double exact_w = al.max_work_for(r, ctx);
      const double pt_w = exact_w > 0.0 ? exact_w : probe_work_coord(ks_a, ke.depends_on_context, r, ctx);
      if (pt_w > best) best = pt_w;
    }
    return best;
  };

  // Measure PCIe, copy_start_ms, graph_capture_ms, residency_change_ms, and concurrent RAM BEFORE
  // kernel / wide-prefill stage probes so wide prefill buffer growth cannot starve device headroom.
  for (const plan::BatchKind target_batch : batch_kinds) {
    for (const auto& ts : scopes.transfers) {
      if (target_batch != plan::BatchKind::single) {
        if (mirror_single_transfer_series_to_batch(speed, target_batch, ts.device, ts.memory_class)) {
          index = plan::build_measurement_series_index(*speed);
        }
      }
      const auto res = measure_transfer_ladder_for_class(
          target_batch, ts.device, ts.memory_class, scopes.transfer_bytes, ops, repeats, opts.allow_vram_skip_wide,
          budget_ok, index, speed, &report->scopes_skipped_for_budget, &report->scopes_skipped_for_vram,
          &report->missing_scopes);
      report->scopes_measured += res.scopes_measured;
      report->scopes_reused_from_cache += res.scopes_reused;
      if (res.scopes_measured > 0) index = plan::build_measurement_series_index(*speed);
    }
  }

  // Derive or measure real DMA copy_start_ms when transfers are needed and copy_start_ms is not cached.
  if (!scopes.transfers.empty() &&
      (!plan::is_measured_fixed_cost(speed->copy_start_ms) || speed->copy_start_ms.sample_count < repeats)) {
    if (const auto cs = find_pinned_h2d_copy_start_point(index, repeats)) {
      speed->copy_start_ms = {cs->first, plan::TimeCountedBy::measurement, repeats, "pcie_h2d_4k_launch", false,
                              cs->second};
      ++speed->version;
      ++report->scopes_reused_from_cache;
    } else if (!budget_ok() || !ops.measure_pcie) {
      report->missing_scopes.push_back("copy_start_ms");
    } else {
      const ProbePointResult pr =
          ops.measure_pcie(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 4096.0, repeats);
      if (pr.vram_skipped) {
        report->scopes_skipped_for_vram.push_back(
            format_vram_skip_label("copy_start_ms", pr.vram_shortage_bytes, pr.error));
        report->missing_scopes.push_back("copy_start_ms (VRAM skipped)");
      } else if (pr.ok && pr.sample_count >= repeats && pr.min_ms >= 0) {
        speed->copy_start_ms = {pr.min_ms, plan::TimeCountedBy::measurement, pr.sample_count,
                                "pcie_h2d_4k_launch", false, std::max(0.0, pr.max_ms - pr.min_ms)};
        ++speed->version;
        ++report->scopes_measured;
      } else {
        report->missing_scopes.push_back("copy_start_ms");
      }
    }
  }

  // Measure full-model graph_capture_ms where graphs are used BEFORE residency moves alter VRAM.
  if (scopes.measure_graph_capture) {
    if (plan::is_measured_fixed_cost(speed->graph_capture_ms) && speed->graph_capture_ms.sample_count >= repeats) {
      ++report->scopes_reused_from_cache;
    } else if (!budget_ok() || !ops.measure_graph_capture) {
      report->missing_scopes.push_back("graph_capture_ms");
    } else {
      const ProbePointResult pr = ops.measure_graph_capture(repeats);
      if (pr.vram_skipped) {
        report->scopes_skipped_for_vram.push_back(
            format_vram_skip_label("graph_capture_ms", pr.vram_shortage_bytes, pr.error));
        report->missing_scopes.push_back("graph_capture_ms (VRAM skipped)");
      } else if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms >= 0) || !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back("graph_capture_ms");
      } else {
        speed->graph_capture_ms = {pr.max_ms, plan::TimeCountedBy::measurement, pr.sample_count, "graph_capture",
                                   false, std::max(0.0, pr.max_ms - pr.min_ms)};
        ++speed->version;
        ++report->scopes_measured;
      }
    }
  }

  // Measure residency_change_ms at two genuinely distinct real deltas (small & large shrink and grow).
  auto measure_residency_list = [&](plan::ResidencySeries::Direction dir, const std::vector<double>& sizes) {
    if (sizes.empty()) return;
    const size_t need_pts = std::max<size_t>(2, sizes.size());
    if (has_residency_series_pair(*speed, dir, repeats, need_pts)) {
      report->scopes_reused_from_cache += static_cast<int>(need_pts);
      return;
    }
    std::vector<double> recorded_bytes;
    for (size_t si = 0; si < sizes.size(); ++si) {
      const double bytes = sizes[si];
      const int req_samples = (si == 0) ? repeats : std::min(repeats, 2);
      if (!budget_ok() || !ops.measure_residency) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        continue;
      }
      const ProbePointResult pr = ops.measure_residency(dir, bytes, req_samples);
      const double actual_bytes = (pr.measured_bytes > 0) ? pr.measured_bytes : bytes;
      if (pr.vram_skipped) {
        const std::string lbl = residency_scope_text(dir, bytes);
        report->scopes_skipped_for_vram.push_back(format_vram_skip_label(lbl, pr.vram_shortage_bytes, pr.error));
        report->missing_scopes.push_back(lbl + " (VRAM skipped)");
        continue;
      }
      if (!pr.ok || pr.sample_count < req_samples || !(actual_bytes > 0) || !(pr.min_ms > 0) ||
          !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        continue;
      }
      bool dup = false;
      for (double prev : recorded_bytes) {
        if (near_val(prev, actual_bytes)) {
          dup = true;
          break;
        }
      }
      if (dup) {
        report->missing_scopes.push_back(residency_scope_text(dir, actual_bytes) + " (duplicate byte size)");
        continue;
      }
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
    }
  };
  measure_residency_list(plan::ResidencySeries::Direction::shrink, scopes.residency_shrink_bytes);
  measure_residency_list(plan::ResidencySeries::Direction::grow, scopes.residency_grow_bytes);

  // Measure concurrent host RAM profiles (CPU+DMA and H2D+D2H) at matched sizes, threads, and host class.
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
  index = plan::build_measurement_series_index(*speed);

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
                               measured->sample_count, 0, sample.sm_clock_mhz});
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
      else if (sid.rfind("moe_", 0) == 0) kind = "moe";
      else if (sid == "ffn") kind = "ffn";
      char buf[320];
      std::snprintf(buf, sizeof(buf), "%s|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d", kind.c_str(), d.hidden,
                    d.inter, d.n_heads, d.n_kv, d.head_dim, d.sliding_window, d.qsa_keep, d.qsa_group, d.gdn_nk,
                    d.gdn_dv, d.n_experts, d.expert_inter, d.hc_streams, d.ple_embed, int(ke.scope.precision));
      return buf;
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

    for (const auto& [gk, bg] : groups) {
      if (target_batch == plan::BatchKind::single &&
          std::find(report->signature_classes.begin(), report->signature_classes.end(), gk) ==
              report->signature_classes.end()) {
        report->signature_classes.push_back(gk);
      }
      std::vector<int> ctxs = bg.depends_on_context ? scopes.context_points : std::vector<int>{0};
      std::sort(ctxs.begin(), ctxs.end());
      // Collect per-entry points across (r, ctx) before inserting into SpeedTable.
      std::vector<std::vector<std::vector<plan::MeasurementSeries::Point>>> per_entry_alias_pts(bg.indices.size());
      std::vector<std::vector<ScopeBudgetState>> bg_budget(bg.indices.size());
      for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
        const auto& ke = scopes.kernels[bg.indices[gi]];
        const size_t n_al = std::max<size_t>(1, ke.aliases.size());
        per_entry_alias_pts[gi].resize(n_al);
        bg_budget[gi].resize(ke.depends_on_context ? std::max<size_t>(1, bg.rows.size()) : 1);
      }

      for (int ctx : ctxs) {
        for (size_t ri = 0; ri < bg.rows.size(); ++ri) {
          const int r = bg.rows[ri];
          std::vector<size_t> active_gi;
          std::vector<std::string> active_stage_ids;
          bool any_missing = false;
          bool any_slow_call = false;
          bool all_slow_warmed = true;
          for (size_t gi = 0; gi < bg.indices.size(); ++gi) {
            const auto& ke = scopes.kernels[bg.indices[gi]];
            const auto& kr = ke.rows.empty() ? scopes.rows : ke.rows;
            if (std::find(kr.begin(), kr.end(), r) == kr.end()) continue;
            if (!ke.depends_on_context && ctx != 0) continue;
            if (ke.depends_on_context && !ke.context_points.empty() &&
                std::find(ke.context_points.begin(), ke.context_points.end(), ctx) == ke.context_points.end()) {
              continue;
            }
            const int pt_ctx = ke.depends_on_context ? ctx : 0;
            ScopeBudgetState& bstate = bg_budget[gi][ke.depends_on_context ? ri : 0];
            if (bstate.stopped) continue;
            const double pt_w = entry_point_work(ke, r, pt_ctx);
            const bool can_estimate =
                bstate.has_last && bstate.last_work > 0.0 && bstate.last_min_ms >= 20.0 && pt_w > 0.0;
            const double est_ms = can_estimate ? (bstate.last_min_ms * (pt_w / bstate.last_work)) : 0.0;
            const bool est_slow = bstate.has_last && bstate.last_work > 0.0 &&
                                  (bstate.last_min_ms >= 500.0 || (can_estimate && est_ms >= 500.0));
            const int cache_min_samples = est_slow ? 2 : repeats;
            std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = ke.aliases;
            if (aliases.empty()) aliases.push_back({ke.scope.dims, ke.point_works});
            bool gi_missing = false;
            double cached_min_ms = 0.0;
            for (const auto& al : aliases) {
              plan::KernelScope s = ke.scope;
              s.dims = al.dims;
              const double exp_w = al.max_work_for(r, pt_ctx);
              const auto stats =
                  find_kernel_point_stats(index, target_batch, s, ke.depends_on_context, r, pt_ctx, cache_min_samples,
                                          exp_w);
              if (!stats) {
                gi_missing = true;
                break;
              }
              cached_min_ms = (cached_min_ms <= 0.0) ? stats->second : std::min(cached_min_ms, stats->second);
            }
            if (!gi_missing) {
              bstate.has_last = true;
              bstate.last_measured_live = false;
              bstate.last_work = pt_w;
              bstate.last_min_ms = cached_min_ms;
              ++report->scopes_reused_from_cache;
              continue;
            }
            if (can_estimate && est_ms > 1000.0) {
              bstate.stopped = true;
              bstate.stop_work = pt_w;
              record_budget_skip(ke.scope, format_kernel_scope(ke.scope, r, pt_ctx), pt_w, bstate.last_work,
                                 bstate.last_min_ms, est_ms, r, pt_ctx);
              continue;
            }
            any_missing = true;
            if (est_slow) any_slow_call = true;
            if (!(bstate.has_last && bstate.last_measured_live)) all_slow_warmed = false;
            active_gi.push_back(gi);
            if (std::find(active_stage_ids.begin(), active_stage_ids.end(), ke.stage_id) == active_stage_ids.end())
              active_stage_ids.push_back(ke.stage_id);
          }
          if (active_gi.empty() || !any_missing) continue;
          if (!budget_ok()) {
            for (size_t gi : active_gi) {
              const auto& ke = scopes.kernels[bg.indices[gi]];
              report->missing_scopes.push_back(format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0));
            }
            continue;
          }
          const bool want_no_warmup = any_slow_call && all_slow_warmed;
          const int pt_repeats = want_no_warmup ? 2 : repeats;
          const int pt_min_samples = want_no_warmup ? 2 : repeats;
          const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
          const auto& lead = scopes.kernels[bg.indices[active_gi.front()]];
          BlockStageSample bsample =
              block_probe_fn(lead.scope, active_stage_ids, r, ctx, pt_repeats, free_vram);
          if (bsample.vram_skipped) {
            for (size_t gi : active_gi) {
              const auto& ke = scopes.kernels[bg.indices[gi]];
              const std::string label = format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0);
              report->scopes_skipped_for_vram.push_back(
                  format_vram_skip_label(label, bsample.vram_shortage_bytes, bsample.error));
              if (!opts.allow_vram_skip_wide) {
                report->missing_scopes.push_back(label + " (VRAM skipped)");
              }
            }
            continue;
          }
          std::string val_err;
          for (int retry = 0; retry < 3; ++retry) {
            val_err.clear();
            if (validate_block_stage_sample(bsample, pt_min_samples, report->event_overhead_ms, &val_err)) break;
            if (val_err.find("block stage sum mismatch") == std::string::npos || retry == 2) break;
            // Re-probe on transient OS/WDDM GPU scheduler jitter; persistent mismatch still refuses.
            BlockStageSample retry_sample =
                block_probe_fn(lead.scope, active_stage_ids, r, ctx, pt_repeats, free_vram);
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
                found_st->sample_count < pt_min_samples) {
              report->missing_scopes.push_back(format_kernel_scope(ke.scope, r, ke.depends_on_context ? ctx : 0));
              continue;
            }
            // Section 11b Rule 10: verify the executed kernel/graph matches what layer_work declared for this row count.
            if (!found_st->executed_kernel.empty()) {
              std::string decl_k = ke.scope.kernel;
              if (decl_k.size() > 3 &&
                  (decl_k.compare(decl_k.size() - 3, 3, "_l2") == 0 ||
                   decl_k.compare(decl_k.size() - 3, 3, "_l3") == 0)) {
                decl_k.resize(decl_k.size() - 3);
              }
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
              if (has_kernel_point(index, target_batch, ks_a, ke.depends_on_context, r, pt_ctx, pt_min_samples, pt_w)) {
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
              per_entry_alias_pts[gi][ai].push_back(pt);
            }
            ScopeBudgetState& bstate = bg_budget[gi][ke.depends_on_context ? ri : 0];
            bstate.has_last = true;
            bstate.last_measured_live = true;
            bstate.last_work = entry_point_work(ke, r, pt_ctx);
            bstate.last_min_ms = found_st->min_ms;
            ++report->scopes_measured;
          }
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
      std::vector<int> active_ctxs = entry.context_points.empty() ? scopes.context_points : entry.context_points;
      std::sort(active_ctxs.begin(), active_ctxs.end());
      std::vector<std::vector<std::vector<plan::MeasurementSeries::Point>>> row_alias_pts(
          n_rows, std::vector<std::vector<plan::MeasurementSeries::Point>>(aliases.size()));
      for (size_t ri = 0; ri < n_rows; ++ri) {
        const int r = active_rows[ri];
        ScopeBudgetState st;
        for (int ctx : active_ctxs) {
          const double pt_work = entry_point_work(entry, r, ctx);
          const bool can_estimate = st.has_last && st.last_work > 0.0 && st.last_min_ms >= 20.0 && pt_work > 0.0;
          const double est_ms = can_estimate ? (st.last_min_ms * (pt_work / st.last_work)) : 0.0;
          const bool est_slow =
              st.has_last && st.last_work > 0.0 && (st.last_min_ms >= 500.0 || (can_estimate && est_ms >= 500.0));
          const int cache_min_samples = est_slow ? 2 : repeats;
          bool all_cached = true;
          double cached_min_ms = 0.0;
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            const auto ks_a = scope_for_alias(aliases[ai]);
            const double exp_w = aliases[ai].max_work_for(r, ctx);
            const auto stats =
                find_kernel_point_stats(index, target_batch, ks_a, true, r, ctx, cache_min_samples, exp_w);
            if (!stats) {
              all_cached = false;
              break;
            }
            cached_min_ms = (cached_min_ms <= 0.0) ? stats->second : std::min(cached_min_ms, stats->second);
          }
          if (all_cached) {
            st.has_last = true;
            st.last_measured_live = false;
            st.last_work = pt_work;
            st.last_min_ms = cached_min_ms;
            ++report->scopes_reused_from_cache;
            continue;
          }
          if (can_estimate && est_ms > 1000.0) {
            st.stopped = true;
            st.stop_work = pt_work;
            record_budget_skip(entry.scope, format_kernel_scope(entry.scope, r, ctx), pt_work, st.last_work,
                               st.last_min_ms, est_ms, r, ctx);
            break;
          }
          if (!budget_ok() || !ops.measure_kernel) {
            report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, ctx));
            continue;
          }
          const bool want_no_warmup = est_slow && st.last_measured_live;
          const int pt_repeats = want_no_warmup ? 2 : repeats;
          const int pt_min_samples = want_no_warmup ? 2 : repeats;
          const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
          const ProbePointResult pr = ops.measure_kernel(entry.scope, r, ctx, pt_repeats, free_vram);
          if (pr.vram_skipped) {
            const std::string label = format_kernel_scope(entry.scope, r, ctx);
            report->scopes_skipped_for_vram.push_back(
                format_vram_skip_label(label, pr.vram_shortage_bytes, pr.error));
            if (!opts.allow_vram_skip_wide) {
              report->missing_scopes.push_back(label + " (VRAM skipped)");
            }
            continue;
          }
          if (!pr.ok || pr.sample_count < pt_min_samples || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
            report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, ctx));
            continue;
          }
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            const auto ks_a = scope_for_alias(aliases[ai]);
            const double exact_w = aliases[ai].max_work_for(r, ctx);
            const double pt_w = exact_w > 0 ? exact_w : probe_work_coord(ks_a, true, r, ctx);
            if (has_kernel_point(index, target_batch, ks_a, true, r, ctx, pt_min_samples, pt_w)) continue;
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
          st.has_last = true;
          st.last_measured_live = true;
          st.last_work = pt_work;
          st.last_min_ms = pr.min_ms;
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
      std::sort(active_rows.begin(), active_rows.end(), [&](int a, int b) {
        const double wa = entry_point_work(entry, a, 0);
        const double wb = entry_point_work(entry, b, 0);
        if (wa != wb) return wa < wb;
        return a < b;
      });
      ScopeBudgetState st;
      // Lower-end work coverage for CPU MoE / partial-share scopes first so all points
      // of the scope are measured in strictly increasing work order (Rule 11).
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
            double cached_low_min_ms = 0.0;
            double low_rep_w = 0.0;
            for (size_t ai = 0; ai < aliases.size(); ++ai) {
              const auto ks_a = scope_for_alias(aliases[ai]);
              const double w_full = aliases[ai].max_work_for(r_min, 0);
              const double w_probe = w_full * (double(probe_pairs) / double(full_pairs));
              low_rep_w = std::max(low_rep_w, w_probe);
              if (w_probe > 0.0) {
                const int probe_r_pt = std::max(1, probe_pairs / top_k);
                const auto stats = find_kernel_point_stats(index, target_batch, ks_a, false, probe_r_pt, 0, repeats, w_probe);
                if (!stats && !has_kernel_work_point(index, target_batch, ks_a, w_probe, repeats)) {
                  any_missing_low = true;
                  break;
                }
                if (stats) {
                  cached_low_min_ms =
                      (cached_low_min_ms <= 0.0) ? stats->second : std::min(cached_low_min_ms, stats->second);
                }
              }
            }
            if (!any_missing_low) {
              if (low_rep_w > 0.0 && cached_low_min_ms > 0.0) {
                st.has_last = true;
                st.last_measured_live = false;
                st.last_work = low_rep_w;
                st.last_min_ms = cached_low_min_ms;
              }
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
                if (low_rep_w > 0.0) {
                  st.has_last = true;
                  st.last_measured_live = true;
                  st.last_work = low_rep_w;
                  st.last_min_ms = pr.min_ms;
                }
                ++report->scopes_measured;
              }
            }
          }
        }
      }
      for (int r : active_rows) {
        const double pt_work = entry_point_work(entry, r, 0);
        const bool can_estimate = st.has_last && st.last_work > 0.0 && st.last_min_ms >= 20.0 && pt_work > 0.0;
        const double est_ms = can_estimate ? (st.last_min_ms * (pt_work / st.last_work)) : 0.0;
        const bool est_slow =
            st.has_last && st.last_work > 0.0 && (st.last_min_ms >= 500.0 || (can_estimate && est_ms >= 500.0));
        const int cache_min_samples = est_slow ? 2 : repeats;
        bool all_cached = true;
        double cached_min_ms = 0.0;
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          const double exp_w = aliases[ai].max_work_for(r, 0);
          const auto stats =
              find_kernel_point_stats(index, target_batch, scope_for_alias(aliases[ai]), false, r, 0,
                                      cache_min_samples, exp_w);
          if (!stats) {
            all_cached = false;
            break;
          }
          cached_min_ms = (cached_min_ms <= 0.0) ? stats->second : std::min(cached_min_ms, stats->second);
        }
        if (all_cached) {
          st.has_last = true;
          st.last_measured_live = false;
          st.last_work = pt_work;
          st.last_min_ms = cached_min_ms;
          ++report->scopes_reused_from_cache;
          continue;
        }
        if (can_estimate && est_ms > 1000.0) {
          st.stopped = true;
          st.stop_work = pt_work;
          record_budget_skip(entry.scope, format_kernel_scope(entry.scope, r, 0), pt_work, st.last_work,
                             st.last_min_ms, est_ms, r, 0);
          break;
        }
        if (!budget_ok() || !ops.measure_kernel) {
          report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, 0));
          continue;
        }
        const bool want_no_warmup = est_slow && st.last_measured_live;
        const int pt_repeats = want_no_warmup ? 2 : repeats;
        const int pt_min_samples = want_no_warmup ? 2 : repeats;
        const uint64_t free_vram = ops.query_free_vram ? ops.query_free_vram() : 0;
        const ProbePointResult pr = ops.measure_kernel(entry.scope, r, 0, pt_repeats, free_vram);
        if (pr.vram_skipped) {
          const std::string label = format_kernel_scope(entry.scope, r, 0);
          report->scopes_skipped_for_vram.push_back(
              format_vram_skip_label(label, pr.vram_shortage_bytes, pr.error));
          if (!opts.allow_vram_skip_wide) {
            report->missing_scopes.push_back(label + " (VRAM skipped)");
          }
          continue;
        }
        if (!pr.ok || pr.sample_count < pt_min_samples || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
          report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, 0));
          continue;
        }
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          const auto ks_a = scope_for_alias(aliases[ai]);
          const double exact_w = aliases[ai].max_work_for(r, 0);
          const double pt_w = exact_w > 0 ? exact_w : probe_work_coord(ks_a, false, r, 0);
          if (has_kernel_point(index, target_batch, ks_a, false, r, 0, pt_min_samples, pt_w)) continue;
          plan::MeasurementSeries::Point pt;
          pt.rows = r;
          pt.context_pos = 0;
          pt.work = pt_w;
          pt.min_ms = pr.min_ms;
          pt.max_ms = pr.max_ms;
          pt.sample_count = pr.sample_count;
          alias_pts[ai].push_back(pt);
        }
        st.has_last = true;
        st.last_measured_live = true;
        st.last_work = pt_work;
        st.last_min_ms = pr.min_ms;
        ++report->scopes_measured;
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
  }  // for (target_batch : batch_kinds)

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
                           0, sample.sm_clock_mhz});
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

  auto is_budget_skipped_transfer = [&](interfaces::WorkStage::Device dev, plan::HostMemoryClass mc,
                                        double bytes) -> bool {
    const char* mem_tag = (mc == plan::HostMemoryClass::pinned) ? "memory=pinned" : "memory=pageable";
    for (const auto& bs : report->scopes_skipped_for_budget) {
      if (bs.scope.device == dev && bs.stop_work > 0.0 && bytes >= bs.stop_work * (1.0 - 1e-6) &&
          bs.scope_label.find(mem_tag) != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  for (const plan::BatchKind target_batch : batch_kinds) {
    const plan::TimeSource ts_batch(*speed, target_batch);
    for (const auto& t : scopes.transfers) {
      if (scopes.transfer_bytes.size() < 2) {
        if (!scopes.transfer_bytes.empty()) {
          report->missing_scopes.push_back(transfer_scope_text(t.device, t.memory_class, 0) + " (<2 points)");
        }
        continue;
      }
      int verified_bytes = 0;
      for (double bytes : scopes.transfer_bytes) {
        const std::string t_label = transfer_scope_text(t.device, t.memory_class, bytes);
        if (opts.allow_vram_skip_wide && label_matches_vram_skip(report->scopes_skipped_for_vram, t_label)) {
          continue;
        }
        if (is_budget_skipped_transfer(t.device, t.memory_class, bytes)) {
          continue;
        }
        const auto b = ts_batch.pcie_transfer_ms(t.device, t.memory_class, bytes);
        if (!b.ok) {
          report->missing_scopes.push_back(b.missing);
        } else {
          ++verified_bytes;
        }
      }
      if (verified_bytes < 2) {
        const bool any_budget_skip = is_budget_skipped_transfer(
            t.device, t.memory_class, scopes.transfer_bytes.back());
        report->missing_scopes.push_back(transfer_scope_text(t.device, t.memory_class, 0) +
                                         (any_budget_skip ? " (<2 non-budget-skipped points)"
                                                          : " (<2 non-VRAM-skipped points)"));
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
    report->ok = false;
    std::string reason = "startup measurement refused: missing required scopes: ";
    for (size_t i = 0; i < report->missing_scopes.size(); ++i) {
      if (i) reason += "; ";
      reason += report->missing_scopes[i];
    }
    report->refusal_reason = std::move(reason);
    return false;
  }

  // Check if any required scope's logical series was completely invalidated by rule(a) contradictions.
  auto is_budget_skipped_point = [&](const plan::KernelScope& sc, bool dep_ctx, int r, double w) -> bool {
    for (const auto& bs : report->scopes_skipped_for_budget) {
      if (!(bs.scope == sc)) continue;
      if (dep_ctx && bs.rows != r) continue;
      if (bs.stop_work > 0.0 && w >= bs.stop_work * (1.0 - 1e-6)) return true;
    }
    return false;
  };
  for (const plan::BatchKind target_batch : batch_kinds) {
    const plan::TimeSource ts_batch(*speed, target_batch);
    const int row_cap = (target_batch == plan::BatchKind::fused_decode) ? FLYX_MAX_ROWS : std::numeric_limits<int>::max();
    for (const auto& entry : scopes.kernels) {
      const auto& raw_rows = entry.rows.empty() ? scopes.rows : entry.rows;
      std::vector<int> active_rows;
      for (int r : raw_rows) {
        if (r <= row_cap && !width_skipped(r)) active_rows.push_back(r);
      }
      if (active_rows.empty()) continue;
      const auto& active_ctxs =
          entry.depends_on_context ? (entry.context_points.empty() ? scopes.context_points : entry.context_points)
                                   : std::vector<int>{0};
      if (!entry.depends_on_context && active_rows.size() < 2) {
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        report->missing_scopes.push_back(lbl + " (<2 points)");
        report->refusal_reason = "startup measurement refused: <2 points in series: " + lbl + " (batch=" +
                                 std::to_string(int(target_batch)) + ", count=" +
                                 std::to_string(active_rows.size()) + ", row0=" +
                                 std::to_string(active_rows.empty() ? -1 : active_rows.front()) + ")";
        return false;
      }
      if (entry.depends_on_context && active_ctxs.size() < 2) {
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        report->missing_scopes.push_back(lbl + " (<2 context points)");
        report->refusal_reason = "startup measurement refused: <2 context points in series: " + lbl;
        return false;
      }
      int verified_rows = 0;
      int max_verified_row = 0;
      for (int r : active_rows) {
        const int ctx = active_ctxs.front();
        const std::string row_label = format_kernel_scope(entry.scope, r, entry.depends_on_context ? ctx : 0);
        if (opts.allow_vram_skip_wide && label_matches_vram_skip(report->scopes_skipped_for_vram, row_label)) {
          continue;
        }
        const double exact_w = entry.max_work_for(r, ctx);
        const double w = exact_w > 0 ? exact_w : probe_work_coord(entry.scope, entry.depends_on_context, r, ctx);
        if (is_budget_skipped_point(entry.scope, entry.depends_on_context, r, w)) {
          continue;
        }
        const auto b = ts_batch.stage_ms(entry.scope, w, r, ctx);
        if (!b.ok) {
          report->ok = false;
          report->missing_scopes.push_back(b.missing);
          report->refusal_reason =
              "startup measurement refused: physical contradiction invalidated scope: " + b.missing;
          return false;
        }
        ++verified_rows;
        max_verified_row = std::max(max_verified_row, r);
      }
      if (!entry.depends_on_context && verified_rows < 2) {
        if (opts.allow_vram_skip_wide) {
          const std::string want_child =
              entry.scope.kernel +
              (entry.scope.device == interfaces::WorkStage::Device::cpu ? "_l3" : "_l2");
          int child_verified = 0;
          int child_max_row = 0;
          for (const auto& cand : scopes.kernels) {
            if (cand.depends_on_context || cand.scope.kernel != want_child ||
                cand.scope.device != entry.scope.device || cand.scope.precision != entry.scope.precision ||
                !(cand.scope.dims == entry.scope.dims)) {
              continue;
            }
            if (cand.scope.device == interfaces::WorkStage::Device::cpu &&
                cand.scope.cpu_threads != entry.scope.cpu_threads) {
              continue;
            }
            const auto& c_raw = cand.rows.empty() ? scopes.rows : cand.rows;
            for (int r : c_raw) {
              if (r > row_cap || width_skipped(r)) continue;
              const std::string clbl = format_kernel_scope(cand.scope, r, 0);
              if (label_matches_vram_skip(report->scopes_skipped_for_vram, clbl)) continue;
              const double c_exact_w = cand.max_work_for(r, 0);
              const double cw = c_exact_w > 0 ? c_exact_w : probe_work_coord(cand.scope, false, r, 0);
              if (is_budget_skipped_point(cand.scope, false, r, cw)) continue;
              if (ts_batch.stage_ms(cand.scope, cw, r, 0).ok) {
                ++child_verified;
                child_max_row = std::max(child_max_row, r);
              }
            }
          }
          if (child_verified >= 2 && (verified_rows == 0 || max_verified_row <= child_max_row)) {
            continue;
          }
        }
        report->ok = false;
        const std::string lbl = format_kernel_scope(entry.scope);
        const bool any_budget_skip = is_budget_skipped_point(
            entry.scope, false, active_rows.back(),
            entry_point_work(entry, active_rows.back(), 0));
        report->missing_scopes.push_back(lbl + (any_budget_skip ? " (<2 non-budget-skipped points)"
                                                                : " (<2 non-VRAM-skipped points)"));
        report->refusal_reason = std::string("startup measurement refused: <2 points remained after ") +
                                 (any_budget_skip ? "budget skips: " : "VRAM skips: ") + lbl;
        return false;
      }
    }
  }

  if (opts.persist_on_success && !opts.cache_dir.empty() && !cache_key.empty()) {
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
