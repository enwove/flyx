// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/startup_measurement.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <sstream>

#include "core/interfaces/atomic_file.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/time_source.h"
#include "nlohmann/json.hpp"

namespace flyx::exec {
namespace {

constexpr size_t kMaxStartupCacheBytes = 16u << 20;
constexpr double kMaxStartupBudgetMs = 9000.0;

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

bool has_kernel_point(const std::vector<plan::LogicalMeasurementSeries>& index, const plan::KernelScope& scope,
                      bool depends_on_context, int rows, int context_pos, int min_samples) {
  for (const auto& ls : index) {
    if (ls.varies == plan::MeasurementSeries::Varies::bytes) continue;
    const plan::KernelScope s{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
    if (!(s == scope)) continue;
    if (depends_on_context) {
      if (ls.varies != plan::MeasurementSeries::Varies::context_length || ls.fixed_rows != rows) continue;
    } else {
      if (ls.varies != plan::MeasurementSeries::Varies::rows || ls.fixed_context_pos != 0) continue;
    }
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count < min_samples) continue;
      if (depends_on_context) {
        if (p.rows == rows && p.context_length == context_pos) return true;
      } else {
        if (p.rows == rows && p.context_pos == 0) return true;
      }
    }
  }
  return false;
}

bool has_transfer_point(const std::vector<plan::LogicalMeasurementSeries>& index,
                        interfaces::WorkStage::Device dev, plan::HostMemoryClass mem_class, double bytes,
                        int min_samples) {
  for (const auto& ls : index) {
    if (ls.varies != plan::MeasurementSeries::Varies::bytes) continue;
    if (ls.device != dev || ls.host_memory_class != mem_class) continue;
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      const auto& p = ls.points[i];
      if (p.sample_count >= min_samples && near_val(p.bytes, bytes)) return true;
    }
  }
  return false;
}

bool has_residency_point(const plan::SpeedTable& speed, plan::ResidencySeries::Direction dir, double bytes,
                         int min_samples) {
  for (const auto& rs : speed.residency_series) {
    if (rs.direction != dir) continue;
    for (const auto& p : rs.points) {
      if (p.sample_count >= min_samples && near_val(p.bytes, bytes)) return true;
    }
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
  return d;
}

nlohmann::json speed_value_to_json(const plan::SpeedTableValue& v) {
  return {{"value", v.value},
          {"counted_by", int(v.counted_by)},
          {"sample_count", v.sample_count},
          {"scope", v.scope},
          {"interpolated", v.interpolated}};
}

plan::SpeedTableValue speed_value_from_json(const nlohmann::json& j) {
  plan::SpeedTableValue v;
  if (!j.is_object()) return v;
  v.value = j.value("value", 0.0);
  v.counted_by = static_cast<plan::TimeCountedBy>(j.value("counted_by", int(plan::TimeCountedBy::unknown)));
  v.sample_count = j.value("sample_count", 0);
  v.scope = j.value("scope", std::string{});
  v.interpolated = j.value("interpolated", false);
  return v;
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
                                          const ResidencyProbeSizes& residency_sizes, bool measure_graph_capture) {
  ScopesToMeasure out;
  out.w_max = std::max(1, w_max);
  for (int w = 1; w <= out.w_max; w *= 2) {
    out.rows.push_back(w);
    if (w > std::numeric_limits<int>::max() / 2) break;
  }
  if (out.rows.back() != out.w_max) out.rows.push_back(out.w_max);

  const int clamped_ctx = std::max(0, ctx_max);
  out.context_points.push_back(0);
  if (clamped_ctx > 0) {
    for (int c = 256; c < clamped_ctx; c *= 4) {
      out.context_points.push_back(c);
      if (c > std::numeric_limits<int>::max() / 4) break;
    }
    if (out.context_points.back() != clamped_ctx) out.context_points.push_back(clamped_ctx);
  }

  auto add_kernel = [&](const plan::KernelScope& ks, bool dep_ctx) -> std::pair<size_t, size_t> {
    if (ks.kernel.empty()) return {SIZE_MAX, SIZE_MAX};
    for (size_t ki = 0; ki < out.kernels.size(); ++ki) {
      auto& existing = out.kernels[ki];
      if (same_structural_scope(existing.scope, ks)) {
        existing.depends_on_context = existing.depends_on_context || dep_ctx;
        for (size_t ai = 0; ai < existing.aliases.size(); ++ai) {
          if (existing.aliases[ai].dims == ks.dims) return {ki, ai};
        }
        existing.aliases.push_back(ScopesToMeasure::KernelEntry::Alias{ks.dims, {}});
        return {ki, existing.aliases.size() - 1};
      }
    }
    ScopesToMeasure::KernelEntry ke;
    ke.scope = ks;
    ke.depends_on_context = dep_ctx;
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

  const int n_layers = static_cast<int>(baked.residency.size());
  const int probe_ctx_hi = std::max(64, clamped_ctx);
  if (layer_work && n_layers > 0) {
    for (const auto& cand : candidates) {
      for (int l = 0; l < n_layers; ++l) {
        interfaces::LayerPlacementInput place = plan::layer_inputs_for(cand, baked, l);
        const int experts =
            (l >= 0 && size_t(l) < baked.layer_static.size()) ? std::max(0, baked.layer_static[size_t(l)].experts) : 0;
        interfaces::ExpertRowCounts routing;
        if (experts > 0) {
          routing.rows_per_expert.assign(size_t(n_layers), {});
          const int cold_n = static_cast<int>(place.cold_expert_indices.size());
          const int top_k =
              (size_t(l) < baked.layer_static.size()) ? std::max(1, baked.layer_static[size_t(l)].top_k) : 1;
          const int d = std::min(cold_n, top_k);
          routing.rows_per_expert[size_t(l)] =
              plan::bound_rows_per_expert(experts, place.cold_expert_indices, plan::ExpertTouch{d, double(top_k)});
          routing.counted_by = interfaces::BytesCountedBy::bound;
        }
        // Provide non-null stream quotes if stream_weights so layer_work succeeds.
        if (place.stream_weights && !place.weight_upload_bytes) place.weight_upload_bytes = 1.0;
        if (place.weight_on_disk && !place.disk_read_bytes) place.disk_read_bytes = 1.0;
        if (place.weight_on_disk && !place.host_staging_bytes) place.host_staging_bytes = 1.0;

        auto query_at = [&](int ctx_pos) {
          interfaces::LayerWorkInput in;
          in.layer_index = l;
          in.placement = place;
          in.shape.rows = 1;
          in.shape.context_pos = ctx_pos;
          in.shape.rows_per_pass = std::max(1, cand.rows_per_pass);
          in.shape.cpu_threads = std::max(1, baked.cpu_threads);
          in.shape.weight_dtype = dtypes.weight;
          in.shape.compute_dtype = dtypes.compute;
          in.shape.kv_dtype = dtypes.kv;
          if (experts > 0) in.expert_rows = &routing;
          return layer_work(l, in);
        };

        const auto lw0 = query_at(0);
        const auto lw1 = query_at(probe_ctx_hi);
        if (!lw0 || !lw0->valid) continue;
        std::vector<std::pair<size_t, size_t>> added_aliases;
        for (size_t si = 0; si < lw0->stages.size(); ++si) {
          const auto& st = lw0->stages[si];
          if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu) {
            bool dep_ctx = false;
            if (lw1 && lw1->valid) {
              if (const auto* st1 = find_matching_stage(lw1->stages, st, /*match_exact_dims=*/false)) {
                const double w0 = plan::stage_work(st);
                const double w1 = plan::stage_work(*st1);
                if (std::fabs(w1 - w0) > 1e-6 * std::max(1.0, w0)) dep_ctx = true;
              }
            }
            const plan::KernelScope ks{st.kernel, st.dims, st.device, st.precision, std::max(1, baked.cpu_threads)};
            const auto [ki, ai] = add_kernel(ks, dep_ctx);
            if (ki != SIZE_MAX) {
              const auto& alias = out.kernels[ki].aliases[ai];
              const bool need_pts =
                  alias.point_works.empty() ||
                  (out.kernels[ki].depends_on_context && alias.point_works.size() < out.rows.size() * out.context_points.size());
              if (need_pts) added_aliases.emplace_back(ki, ai);
            }
          } else if (st.device == interfaces::WorkStage::Device::pcie_h2d ||
                     st.device == interfaces::WorkStage::Device::pcie_d2h) {
            add_transfer(st.device, st.pinned_host ? plan::HostMemoryClass::pinned : plan::HostMemoryClass::pageable);
          }
        }
        // Populate exact stage_work coordinates for every (rows, ctx) grid point of newly added aliases.
        if (!added_aliases.empty()) {
          std::sort(added_aliases.begin(), added_aliases.end());
          added_aliases.erase(std::unique(added_aliases.begin(), added_aliases.end()), added_aliases.end());
          for (int r : out.rows) {
            auto query_rc = [&](int ctx_pos) {
              interfaces::LayerWorkInput in;
              in.layer_index = l;
              in.placement = place;
              in.shape.rows = r;
              in.shape.context_pos = ctx_pos;
              in.shape.rows_per_pass = std::max(1, cand.rows_per_pass);
              in.shape.cpu_threads = std::max(1, baked.cpu_threads);
              in.shape.weight_dtype = dtypes.weight;
              in.shape.compute_dtype = dtypes.compute;
              in.shape.kv_dtype = dtypes.kv;
              if (experts > 0) {
                interfaces::ExpertRowCounts rc_r;
                rc_r.rows_per_expert.assign(size_t(n_layers), {});
                const int cold_n = static_cast<int>(place.cold_expert_indices.size());
                const int top_k =
                    (size_t(l) < baked.layer_static.size()) ? std::max(1, baked.layer_static[size_t(l)].top_k) : 1;
                const int d = std::min(cold_n, r * top_k);
                rc_r.rows_per_expert[size_t(l)] = plan::bound_rows_per_expert(
                    experts, place.cold_expert_indices, plan::ExpertTouch{d, double(r) * double(top_k)});
                rc_r.counted_by = interfaces::BytesCountedBy::bound;
                in.expert_rows = &rc_r;
                return layer_work(l, in);
              }
              return layer_work(l, in);
            };
            const auto lw_r0 = query_rc(0);
            if (!lw_r0 || !lw_r0->valid) continue;
            for (const auto& [k_idx, a_idx] : added_aliases) {
              auto& ke = out.kernels[k_idx];
              auto& alias = ke.aliases[a_idx];
              auto record_pw = [&](int rows_val, int ctx_val, double sw) {
                if (!(sw > 0)) return;
                auto has_pt = [&](const std::vector<ScopesToMeasure::KernelEntry::PointWork>& pts) {
                  for (const auto& p : pts) {
                    if (p.rows == rows_val && p.context_pos == ctx_val) return true;
                  }
                  return false;
                };
                if (!has_pt(alias.point_works)) alias.point_works.push_back({rows_val, ctx_val, sw});
                if (a_idx == 0 && !has_pt(ke.point_works)) ke.point_works.push_back({rows_val, ctx_val, sw});
              };
              if (!ke.depends_on_context) {
                for (const auto& s : lw_r0->stages) {
                  if (s.kernel == ke.scope.kernel && s.dims == alias.dims && s.device == ke.scope.device &&
                      s.precision == ke.scope.precision) {
                    record_pw(r, 0, plan::stage_work(s));
                    break;
                  }
                }
              } else {
                for (int ctx_pt : out.context_points) {
                  const auto lw_c = (ctx_pt == 0) ? lw_r0 : query_rc(ctx_pt);
                  if (!lw_c || !lw_c->valid) continue;
                  for (const auto& s : lw_c->stages) {
                    if (s.kernel == ke.scope.kernel && s.dims == alias.dims && s.device == ke.scope.device &&
                        s.precision == ke.scope.precision) {
                      record_pw(r, ctx_pt, plan::stage_work(s));
                      break;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Always include pinned H2D/D2H if any positive transfer size is given.
  auto push_unique_pos = [](std::vector<double>& vec, double v) {
    if (!(v > 0) || !std::isfinite(v)) return;
    for (double x : vec) {
      if (near_val(x, v)) return;
    }
    vec.push_back(v);
  };
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_expert_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.single_layer_bytes);
  push_unique_pos(out.transfer_bytes, transfer_sizes.max_batch_bytes);
  std::sort(out.transfer_bytes.begin(), out.transfer_bytes.end());

  if (!out.transfer_bytes.empty()) {
    add_transfer(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned);
    add_transfer(interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned);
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
  return "startup_v1|" + sanitize(id.gpu_name) + "|" + std::to_string(id.mem_total) + "|sm" +
         std::to_string(id.sm_major) + "." + std::to_string(id.sm_minor) + "x" + std::to_string(id.sm_count) + "|" +
         sanitize(id.driver_version) + "|" + sanitize(id.backend_name) + "|" + sanitize(id.backend_build);
}

std::string round_distribution_cache_key(const StartupCacheIdentity& id) {
  return startup_cache_key(id) + "|model=" + sanitize(id.model_id) + "|drafter=" + sanitize(id.drafter_id);
}

bool save_startup_measurements(const std::string& cache_dir, const std::string& key, const plan::SpeedTable& speed,
                               double event_overhead_ms, std::string* err) {
  if (cache_dir.empty() || key.empty()) return true;
  nlohmann::json j;
  j["version"] = 1;
  j["key"] = key;
  j["event_overhead_ms"] = event_overhead_ms;
  j["disk_read_bytes_per_ms"] = speed_value_to_json(speed.disk_read_bytes_per_ms);
  j["shared_ram_bytes_per_ms"] = speed_value_to_json(speed.shared_ram_bytes_per_ms);
  j["copy_start_ms"] = speed_value_to_json(speed.copy_start_ms);
  j["sync_ms"] = speed_value_to_json(speed.sync_ms);
  j["graph_capture_ms"] = speed_value_to_json(speed.graph_capture_ms);

  nlohmann::json series = nlohmann::json::array();
  for (const auto& ms : speed.measurement_series) {
    nlohmann::json s;
    s["varies"] = int(ms.varies);
    s["batch"] = int(ms.batch);
    s["phase"] = int(ms.phase);
    s["precision"] = int(ms.precision);
    s["device"] = int(ms.device);
    s["kernel"] = ms.kernel;
    s["cpu_threads"] = ms.cpu_threads;
    s["dims"] = dims_to_json(ms.dims);
    s["fixed_rows"] = ms.fixed_rows;
    s["fixed_context_pos"] = ms.fixed_context_pos;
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
                     {"bytes", p.bytes}});
    }
    s["points"] = std::move(pts);
    series.push_back(std::move(s));
  }
  j["measurement_series"] = std::move(series);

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
  if (!j.is_object() || j.value("version", 0) != 1 || j.value("key", std::string{}) != key) {
    if (err) *err = "startup cache key mismatch";
    return false;
  }

  plan::SpeedTable loaded;
  loaded.version = speed->version + 1;
  loaded.disk_read_bytes_per_ms = speed_value_from_json(j.value("disk_read_bytes_per_ms", nlohmann::json{}));
  loaded.shared_ram_bytes_per_ms = speed_value_from_json(j.value("shared_ram_bytes_per_ms", nlohmann::json{}));
  loaded.copy_start_ms = speed_value_from_json(j.value("copy_start_ms", nlohmann::json{}));
  loaded.sync_ms = speed_value_from_json(j.value("sync_ms", nlohmann::json{}));
  loaded.graph_capture_ms = speed_value_from_json(j.value("graph_capture_ms", nlohmann::json{}));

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
      ms.cpu_threads = s.value("cpu_threads", 1);
      if (s.contains("dims") && s["dims"].is_object()) ms.dims = dims_from_json(s["dims"]);
      ms.fixed_rows = s.value("fixed_rows", 0);
      ms.fixed_context_pos = s.value("fixed_context_pos", 0);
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
          ms.points.push_back(p);
        }
      }
      std::string diag;
      plan::insert_measurement_series(loaded, ms, &diag);
    }
  }
  if (j.contains("residency_series") && j["residency_series"].is_array()) {
    for (const auto& rs : j["residency_series"]) {
      if (!rs.is_object()) continue;
      const auto dir = static_cast<plan::ResidencySeries::Direction>(rs.value("direction", 0));
      if (rs.contains("points") && rs["points"].is_array()) {
        for (const auto& jp : rs["points"]) {
          if (!jp.is_object()) continue;
          std::string diag;
          plan::record_residency_point(loaded, dir, jp.value("bytes", 0.0), jp.value("min_ms", 0.0),
                                       jp.value("max_ms", 0.0), jp.value("sample_count", 0), &diag);
        }
      }
    }
  }

  *speed = std::move(loaded);
  if (event_overhead_ms_out) *event_overhead_ms_out = j.value("event_overhead_ms", 0.0);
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

StartupProbeOps make_backend_startup_probe_ops(const flyx_backend_api* api, flyx_bmodel* bm_for_residency,
                                               int experts_home, const flyx_model_desc* probe_model_desc,
                                               const flyx_open_options* probe_open_opts) {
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

  ops.measure_pcie = [api, bm_for_residency](interfaces::WorkStage::Device, plan::HostMemoryClass, double bytes,
                                             int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!api || !(bytes > 0)) {
      r.error = "pcie probe unavailable";
      return r;
    }
    double rate = 0;
    const int n = std::max(3, repeats);
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0;
    int got = 0;
    for (int i = 0; i < n; ++i) {
      double sample_rate = 0;
      int rc = -1;
      if (bm_for_residency && api->host_copy_rate) rc = api->host_copy_rate(bm_for_residency, &sample_rate);
      if (rc != 0 && api->link_rate) rc = api->link_rate(&sample_rate);
      if (rc == 0 && sample_rate > 0) {
        rate = sample_rate;
        const double ms = bytes / rate;
        min_ms = std::min(min_ms, ms);
        max_ms = std::max(max_ms, ms);
        ++got;
      }
    }
    if (got < n) {
      r.error = "backend pcie rate probe failed";
      return r;
    }
    r.ok = true;
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    r.sample_count = got;
    return r;
  };

  struct SharedResidencySamples {
    struct Tier {
      bool measured = false;
      int delta = 0;
      double shrink_rate_min_ms = 0;  // per byte (ms / bytes) across measured repeats
      double shrink_rate_max_ms = 0;
      double grow_rate_min_ms = 0;
      double grow_rate_max_ms = 0;
      double ref_bytes = 0;
      int sample_count = 0;
    };
    int small_delta = 0;
    std::vector<Tier> tiers;  // [0]=small, [1]=large
  };
  auto res_cache = std::make_shared<SharedResidencySamples>();
  res_cache->tiers.resize(2);

  ops.measure_residency = [api, bm_for_residency, experts_home, res_cache](plan::ResidencySeries::Direction dir,
                                                                           double bytes, int repeats) -> ProbePointResult {
    ProbePointResult r;
    if (!api || !bm_for_residency || !api->set_expert_residency || experts_home <= 0 || !(bytes > 0)) {
      r.error = "residency probe unavailable";
      return r;
    }
    flyx_residency_cost cap{};
    if (api->set_expert_residency(bm_for_residency, -1, &cap) != 0) {
      r.error = "backend refused residency capability query";
      return r;
    }
    const int n = std::max(3, repeats);
    auto run_tier = [&](size_t ti, int delta_hint) -> bool {
      auto& t = res_cache->tiers[ti];
      if (t.measured && t.sample_count >= n) return true;
      int delta = delta_hint;
      double s_min_rate = std::numeric_limits<double>::infinity();
      double s_max_rate = 0.0;
      double g_min_rate = std::numeric_limits<double>::infinity();
      double g_max_rate = 0.0;
      double ref_bytes = 0.0;
      int got = 0;
      if (ti == 0 && res_cache->small_delta <= 0) {
        // Find smallest expert step moving >= 1 VMM page.
        for (int try_d = 1; try_d <= experts_home; try_d *= 2) {
          const int away = std::max(0, experts_home - try_d);
          flyx_residency_cost down{}, up{};
          if (api->set_expert_residency(bm_for_residency, away, &down) != 0) break;
          if (down.pages > 0 && down.bytes > 0) {
            const int rb = api->set_expert_residency(bm_for_residency, experts_home, &up);
            if (rb != 0) return false;
            res_cache->small_delta = try_d;
            delta = try_d;
            if (down.ms > 0 && up.ms > 0 && up.bytes > 0) {
              s_min_rate = std::min(s_min_rate, down.ms / double(down.bytes));
              s_max_rate = std::max(s_max_rate, down.ms / double(down.bytes));
              g_min_rate = std::min(g_min_rate, up.ms / double(up.bytes));
              g_max_rate = std::max(g_max_rate, up.ms / double(up.bytes));
              ref_bytes = double(down.bytes);
              ++got;
            }
            break;
          }
          // Restore before stepping further.
          flyx_residency_cost noop{};
          (void)api->set_expert_residency(bm_for_residency, experts_home, &noop);
        }
        if (res_cache->small_delta <= 0) return false;
      }
      if (delta <= 0) delta = std::max(1, res_cache->small_delta);
      const int away = std::max(0, experts_home - std::min(experts_home, delta));
      while (got < n) {
        flyx_residency_cost down{}, up{};
        if (api->set_expert_residency(bm_for_residency, away, &down) != 0) {
          flyx_residency_cost noop{};
          (void)api->set_expert_residency(bm_for_residency, experts_home, &noop);
          break;
        }
        if (api->set_expert_residency(bm_for_residency, experts_home, &up) != 0) break;
        if (down.ms > 0 && down.bytes > 0 && up.ms > 0 && up.bytes > 0) {
          s_min_rate = std::min(s_min_rate, down.ms / double(down.bytes));
          s_max_rate = std::max(s_max_rate, down.ms / double(down.bytes));
          g_min_rate = std::min(g_min_rate, up.ms / double(up.bytes));
          g_max_rate = std::max(g_max_rate, up.ms / double(up.bytes));
          ref_bytes = double(down.bytes);
          ++got;
        }
      }
      if (got < n || !(s_max_rate > 0) || !(g_max_rate > 0)) return false;
      t.measured = true;
      t.delta = delta;
      t.shrink_rate_min_ms = s_min_rate;
      t.shrink_rate_max_ms = s_max_rate;
      t.grow_rate_min_ms = g_min_rate;
      t.grow_rate_max_ms = g_max_rate;
      t.ref_bytes = ref_bytes;
      t.sample_count = got;
      return true;
    };

    if (!run_tier(0, res_cache->small_delta)) {
      r.error = "residency small probe failed";
      return r;
    }
    const bool use_large = (res_cache->tiers[0].ref_bytes > 0 && bytes > 1.5 * res_cache->tiers[0].ref_bytes);
    size_t ti = 0;
    if (use_large) {
      const int large_d = std::min(experts_home, std::max(res_cache->small_delta + 1, res_cache->small_delta * 2));
      if (run_tier(1, large_d)) ti = 1;
    }
    const auto& t = res_cache->tiers[ti];
    const double r_min = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_rate_min_ms : t.grow_rate_min_ms;
    const double r_max = (dir == plan::ResidencySeries::Direction::shrink) ? t.shrink_rate_max_ms : t.grow_rate_max_ms;
    r.ok = true;
    r.min_ms = r_min * bytes;
    r.max_ms = r_max * bytes;
    r.sample_count = t.sample_count;
    return r;
  };

  ops.measure_kernel = [api, probe_model_desc, probe_open_opts](
                           const plan::KernelScope& scope, int rows, int context_pos, int repeats,
                           uint64_t free_vram_bytes) -> ProbePointResult {
    ProbePointResult r;
    if (!api || !probe_model_desc || !probe_open_opts || !api->open || !api->close || !api->lower ||
        !api->plan_free || !api->seq_new || !api->seq_free || !api->prefill || !api->read) {
      r.error = "kernel probe ops unavailable";
      return r;
    }
    const uint64_t min_probe_vram = uint64_t(std::max(1, rows)) * uint64_t(std::max(1, scope.dims.hidden)) * 4ull;
    if (free_vram_bytes > 0 && free_vram_bytes < min_probe_vram) {
      r.vram_skipped = true;
      r.error = "insufficient VRAM for probe";
      return r;
    }
    // RAII temporary model + plan + sequence lifetime.
    struct TempBackendProbe {
      const flyx_backend_api* api = nullptr;
      flyx_bmodel* bm = nullptr;
      flyx_plan* plan = nullptr;
      flyx_seq* seq = nullptr;
      ~TempBackendProbe() {
        if (seq) api->seq_free(seq);
        if (plan) api->plan_free(plan);
        if (bm) api->close(bm);
      }
    } guard{api};

    if (api->open(probe_model_desc, probe_open_opts, &guard.bm) != 0 || !guard.bm) {
      r.vram_skipped = true;
      r.error = api->last_error ? api->last_error() : "open failed";
      return r;
    }
    const int seq_ctx = std::max(context_pos + rows + FLYX_MAX_ROWS, 64);
    if (api->seq_new(guard.bm, seq_ctx, &guard.seq) != 0 || !guard.seq) {
      r.vram_skipped = true;
      r.error = api->last_error ? api->last_error() : "seq_new failed";
      return r;
    }
    flyx_node node{FLYX_NODE_RUN, 0, 0, 0};
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.max_rows = rows;
    prog.n_nodes = 1;
    prog.nodes = &node;
    if (api->lower(guard.bm, &prog, &guard.plan) != 0 || !guard.plan) {
      r.error = api->last_error ? api->last_error() : "lower failed";
      return r;
    }
    std::vector<int32_t> tokens(size_t(rows), 1);
    const int n = std::max(3, repeats);
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0;
    for (int i = 0; i < n; ++i) {
      if (api->rewind && api->rewind(guard.seq, 0, 0) < 0) break;
      const double t0 = os::now_ms();
      if (api->prefill(guard.plan, guard.seq, tokens.data(), rows, nullptr) != 0) break;
      if (api->ready) {
        while (api->ready(guard.seq) == 0) {}
      }
      const double dt = std::max(1e-4, os::now_ms() - t0);
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
      ++r.sample_count;
    }
    if (r.sample_count < n) {
      r.error = "kernel probe execution incomplete";
      return r;
    }
    r.ok = true;
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    return r;
  };

  ops.measure_graph_capture = [api](int repeats) -> ProbePointResult {
    ProbePointResult r;
    // If the backend provides device_stats/ready, measure a nominal capture check;
    // when no dedicated graph capture hook is exposed on ABI 89, callers may inject
    // graph capture probe or rely on cached measurements.
    (void)api;
    (void)repeats;
    r.error = "graph capture probe not provided";
    return r;
  };

  ops.measure_event_overhead = [](int repeats) -> ProbePointResult {
    ProbePointResult r;
    const int n = std::max(3, repeats);
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0;
    for (int i = 0; i < n; ++i) {
      const double t0 = os::now_ms();
      const double t1 = os::now_ms();
      const double dt = std::max(1e-4, t1 - t0);
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    r.ok = true;
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    r.sample_count = n;
    return r;
  };
  return ops;
}

bool run_startup_measurement(const ScopesToMeasure& scopes, const StartupProbeOps& ops,
                             const StartupMeasurementOptions& opts, plan::SpeedTable* speed,
                             StartupMeasurementReport* report) {
  if (!speed || !report) return false;
  *report = StartupMeasurementReport{};
  const auto now_fn = ops.now_ms ? ops.now_ms : []() { return os::now_ms(); };
  const double start_ms = now_fn();
  const int repeats = std::max(3, opts.repeats);
  const double budget_ms = std::min(kMaxStartupBudgetMs, std::max(1.0, opts.budget_ms));

  const std::string cache_key = startup_cache_key(opts.cache_id);
  if (!opts.cache_dir.empty() && !cache_key.empty()) {
    double cached_event_ms = 0.0;
    if (load_startup_measurements(opts.cache_dir, cache_key, speed, &cached_event_ms)) {
      report->loaded_from_cache = true;
      if (cached_event_ms > 0) report->event_overhead_ms = cached_event_ms;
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

  // 1. Measure missing KernelScope points (probing once per structural KernelScope
  //    and writing exact per-alias LayerDims series so SpeedTable has exact hits).
  for (const auto& entry : scopes.kernels) {
    std::vector<ScopesToMeasure::KernelEntry::Alias> aliases = entry.aliases;
    if (aliases.empty()) aliases.push_back({entry.scope.dims, entry.point_works});
    auto scope_for_alias = [&](const ScopesToMeasure::KernelEntry::Alias& a) {
      plan::KernelScope s = entry.scope;
      s.dims = a.dims;
      return s;
    };
    if (entry.depends_on_context) {
      // Iterate context_points outside and rows inside so sequence KV builds advance
      // monotonically (0 -> 256 -> ... -> ctx_max) once instead of rebuilding per row count.
      const size_t n_rows = scopes.rows.size();
      std::vector<std::vector<std::vector<plan::MeasurementSeries::Point>>> row_alias_pts(
          n_rows, std::vector<std::vector<plan::MeasurementSeries::Point>>(aliases.size()));
      for (int ctx : scopes.context_points) {
        for (size_t ri = 0; ri < n_rows; ++ri) {
          const int r = scopes.rows[ri];
          bool all_cached = true;
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            if (!has_kernel_point(index, scope_for_alias(aliases[ai]), true, r, ctx, repeats)) {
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
            report->missing_scopes.push_back(label + " (VRAM skipped)");
            continue;
          }
          if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
            report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, ctx));
            continue;
          }
          for (size_t ai = 0; ai < aliases.size(); ++ai) {
            const auto ks_a = scope_for_alias(aliases[ai]);
            if (has_kernel_point(index, ks_a, true, r, ctx, repeats)) continue;
            plan::MeasurementSeries::Point pt;
            pt.rows = r;
            pt.context_pos = ctx;
            pt.context_length = ctx;
            const double exact_w = aliases[ai].work_for(r, ctx);
            pt.work = exact_w > 0 ? exact_w : probe_work_coord(ks_a, true, r, ctx);
            pt.min_ms = pr.min_ms;
            pt.max_ms = pr.max_ms;
            pt.sample_count = pr.sample_count;
            row_alias_pts[ri][ai].push_back(pt);
          }
          ++report->scopes_measured;
        }
      }
      for (size_t ri = 0; ri < n_rows; ++ri) {
        const int r = scopes.rows[ri];
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          if (row_alias_pts[ri][ai].empty()) continue;
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::context_length;
          ms.batch = plan::BatchKind::single;
          ms.phase = plan::WorkPhase::prefill;
          ms.precision = entry.scope.precision;
          ms.device = entry.scope.device;
          ms.kernel = entry.scope.kernel;
          ms.cpu_threads = entry.scope.cpu_threads;
          ms.dims = aliases[ai].dims;
          ms.fixed_rows = r;
          ms.points = std::move(row_alias_pts[ri][ai]);
          std::string diag;
          plan::insert_measurement_series(*speed, ms, &diag);
          ++speed->version;
        }
      }
    } else {
      std::vector<std::vector<plan::MeasurementSeries::Point>> alias_pts(aliases.size());
      for (int r : scopes.rows) {
        bool all_cached = true;
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          if (!has_kernel_point(index, scope_for_alias(aliases[ai]), false, r, 0, repeats)) {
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
          report->missing_scopes.push_back(label + " (VRAM skipped)");
          continue;
        }
        if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
          report->missing_scopes.push_back(format_kernel_scope(entry.scope, r, 0));
          continue;
        }
        for (size_t ai = 0; ai < aliases.size(); ++ai) {
          const auto ks_a = scope_for_alias(aliases[ai]);
          if (has_kernel_point(index, ks_a, false, r, 0, repeats)) continue;
          plan::MeasurementSeries::Point pt;
          pt.rows = r;
          pt.context_pos = 0;
          const double exact_w = aliases[ai].work_for(r, 0);
          pt.work = exact_w > 0 ? exact_w : probe_work_coord(ks_a, false, r, 0);
          pt.min_ms = pr.min_ms;
          pt.max_ms = pr.max_ms;
          pt.sample_count = pr.sample_count;
          alias_pts[ai].push_back(pt);
        }
        ++report->scopes_measured;
      }
      for (size_t ai = 0; ai < aliases.size(); ++ai) {
        if (alias_pts[ai].empty()) continue;
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::rows;
        ms.batch = plan::BatchKind::single;
        ms.phase = plan::WorkPhase::prefill;
        ms.precision = entry.scope.precision;
        ms.device = entry.scope.device;
        ms.kernel = entry.scope.kernel;
        ms.cpu_threads = entry.scope.cpu_threads;
        ms.dims = aliases[ai].dims;
        ms.fixed_context_pos = 0;
        ms.points = std::move(alias_pts[ai]);
        std::string diag;
        plan::insert_measurement_series(*speed, ms, &diag);
        ++speed->version;
      }
    }
  }

  // 2. Measure PCIe series at real transfer sizes (single expert, single layer, max batch).
  for (const auto& ts : scopes.transfers) {
    std::vector<plan::MeasurementSeries::Point> new_pts;
    for (double bytes : scopes.transfer_bytes) {
      if (has_transfer_point(index, ts.device, ts.memory_class, bytes, repeats)) {
        ++report->scopes_reused_from_cache;
        continue;
      }
      if (!budget_ok() || !ops.measure_pcie) {
        report->missing_scopes.push_back(transfer_scope_text(ts.device, ts.memory_class, bytes));
        continue;
      }
      const ProbePointResult pr = ops.measure_pcie(ts.device, ts.memory_class, bytes, repeats);
      if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back(transfer_scope_text(ts.device, ts.memory_class, bytes));
        continue;
      }
      plan::MeasurementSeries::Point pt;
      pt.bytes = bytes;
      pt.work = bytes;
      pt.min_ms = pr.min_ms;
      pt.max_ms = pr.max_ms;
      pt.sample_count = pr.sample_count;
      new_pts.push_back(pt);
      ++report->scopes_measured;
    }
    if (!new_pts.empty()) {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::bytes;
      ms.batch = plan::BatchKind::single;
      ms.device = ts.device;
      ms.host_memory_class = ts.memory_class;
      ms.points = std::move(new_pts);
      std::string diag;
      plan::insert_measurement_series(*speed, ms, &diag);
      ++speed->version;
    }
  }

  // 3. Measure residency_change_ms at two sizes (small & large shrink and grow).
  auto measure_residency_list = [&](plan::ResidencySeries::Direction dir, const std::vector<double>& sizes) {
    for (double bytes : sizes) {
      if (has_residency_point(*speed, dir, bytes, repeats)) {
        ++report->scopes_reused_from_cache;
        continue;
      }
      if (!budget_ok() || !ops.measure_residency) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        continue;
      }
      const ProbePointResult pr = ops.measure_residency(dir, bytes, repeats);
      if (!pr.ok || pr.sample_count < repeats || !(pr.min_ms > 0) || !(pr.max_ms >= pr.min_ms)) {
        report->missing_scopes.push_back(residency_scope_text(dir, bytes));
        continue;
      }
      std::string diag;
      plan::record_residency_point(*speed, dir, bytes, pr.min_ms, pr.max_ms, pr.sample_count, &diag);
      ++speed->version;
      ++report->scopes_measured;
    }
  };
  measure_residency_list(plan::ResidencySeries::Direction::shrink, scopes.residency_shrink_bytes);
  measure_residency_list(plan::ResidencySeries::Direction::grow, scopes.residency_grow_bytes);

  // 4. Measure graph_capture_ms where graphs are used.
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
                                   false};
        ++speed->version;
        ++report->scopes_measured;
      }
    }
  }

  // 5. Measure event timing overhead for <= 1% decode cadence derivation.
  if (scopes.measure_event_overhead && report->event_overhead_ms <= 0.0) {
    if (ops.measure_event_overhead && budget_ok()) {
      const ProbePointResult pr = ops.measure_event_overhead(repeats);
      if (pr.ok && pr.sample_count >= repeats && pr.max_ms > 0) {
        report->event_overhead_ms = pr.max_ms;
      }
    }
  }

  // 6. Validate merged series for physical contradictions (SeriesContradiction / MeasuredTimeDiff).
  index = plan::build_measurement_series_index(*speed);
  for (const auto& ls : index) {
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

  // Verify every required residency direction has a valid boundable series if sizes were requested.
  const plan::TimeSource ts(*speed, plan::BatchKind::single);
  for (double bytes : scopes.residency_shrink_bytes) {
    const auto b = ts.residency_change_ms(plan::ResidencySeries::Direction::shrink, bytes);
    if (!b.ok) report->missing_scopes.push_back(b.missing);
  }
  for (double bytes : scopes.residency_grow_bytes) {
    const auto b = ts.residency_change_ms(plan::ResidencySeries::Direction::grow, bytes);
    if (!b.ok) report->missing_scopes.push_back(b.missing);
  }
  for (const auto& t : scopes.transfers) {
    for (double bytes : scopes.transfer_bytes) {
      const auto b = ts.pcie_transfer_ms(t.device, t.memory_class, bytes);
      if (!b.ok) report->missing_scopes.push_back(b.missing);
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
  for (const auto& entry : scopes.kernels) {
    for (int r : scopes.rows) {
      const int ctx = entry.depends_on_context && !scopes.context_points.empty() ? scopes.context_points.front() : 0;
      const double exact_w = entry.work_for(r, ctx);
      const double w = exact_w > 0 ? exact_w : probe_work_coord(entry.scope, entry.depends_on_context, r, ctx);
      const auto b = ts.stage_ms(entry.scope, w, r, ctx);
      if (!b.ok) {
        report->ok = false;
        report->missing_scopes.push_back(b.missing);
        report->refusal_reason = "startup measurement refused: physical contradiction invalidated scope: " + b.missing;
        return false;
      }
    }
  }

  if (opts.persist_on_success && !opts.cache_dir.empty() && !cache_key.empty()) {
    report->saved_to_cache = save_startup_measurements(opts.cache_dir, cache_key, *speed, report->event_overhead_ms);
  }

  report->ok = true;
  return true;
}

}  // namespace flyx::exec
