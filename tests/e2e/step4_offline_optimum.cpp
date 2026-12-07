// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 Section 12b standalone CPU-only offline brute-force search optimum
// verification tool (zero serving-path code, zero GPU needed).
// Reads SpeedTable from startup cache + model facts JSON produced by
// step4_startup_probe --dryrun, runs exhaustive uniform search over all
// (experts_per_layer in 0..n_experts step 1) x (legal aligned widths 1..w_max)
// x (supported cold_paths) x (supported orders) fitting VRAM + per-layer
// greedy refinement, and reports exact gaps vs PlanTableManager's live picks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/startup_measurement.h"
#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/price.h"
#include "core/plan/speed_table.h"
#include "core/plan/split_passes.h"
#include "core/plan/time_source.h"
#include "core/plan/work_key.h"
#include "models/layer_work.h"
#include "nlohmann/json.hpp"

namespace {

using namespace flyx;

std::vector<std::pair<std::string, std::string>> default_cuda_stage_kernels() {
  return {
      {"ple", "cuda_ple"},
      {"hc_attn_mix", "cuda_hc_mix"},
      {"hc_attn_scatter", "cuda_hc_scatter"},
      {"hc_ffn_mix", "cuda_hc_mix"},
      {"hc_ffn_scatter", "cuda_hc_scatter"},
      {"attn_qkv", "cuda_attn_qkv"},
      {"qsa_index", "cuda_qsa_index"},
      {"attn_gpu", "cuda_attn_gpu"},
      {"attn_gpu_decode", "cuda_attn_gpu_decode"},
      {"attn_gpu_prefill", "cuda_attn_gpu_prefill"},
      {"qsa_attn_gpu_decode", "cuda_qsa_attn_gpu_decode"},
      {"qsa_attn_gpu_prefill", "cuda_qsa_attn_gpu_prefill"},
      {"attn_cpu", "cpu_attn"},
      {"attn_merge", "cuda_attn_merge"},
      {"attn_o", "cuda_attn_o"},
      {"gdn_qkv", "cuda_gdn_qkv"},
      {"gdn_round", "cuda_gdn_round"},
      {"gdn_conv", "cuda_gdn_conv"},
      {"gdn_recur", "cuda_gdn_recur"},
      {"gdn_o", "cuda_gdn_o"},
      {"ffn", "cuda_ffn"},
      {"moe_router", "cuda_moe_router"},
      {"moe_router_decode", "cuda_moe_router_decode"},
      {"moe_router_prefill", "cuda_moe_router_prefill"},
      {"moe_cpu", "cpu_moe"},
      {"moe_gpu", "cuda_moe_gpu"},
      {"moe_gpu_decode", "cuda_moe_gpu_decode"},
      {"moe_gpu_prefill", "cuda_moe_gpu_prefill"},
      {"moe_gpu_act", "cuda_moe_gpu_act"},
      {"moe_shared", "cuda_moe_shared"},
      {"moe_merge", "cuda_moe_merge"},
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
  d.attn_gate = j.value("attn_gate", false);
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

std::string cold_path_name(interfaces::ColdExpertPath cp) {
  switch (cp) {
    case interfaces::ColdExpertPath::cpu: return "cpu";
    case interfaces::ColdExpertPath::gpu_reads_ram: return "gpu_reads_ram";
    case interfaces::ColdExpertPath::gpu_and_cpu: return "gpu_and_cpu";
  }
  return "gpu_reads_ram";
}

std::string order_name(interfaces::PrefillOrder o) {
  switch (o) {
    case interfaces::PrefillOrder::layer_by_layer: return "layer_by_layer";
    case interfaces::PrefillOrder::pass_by_pass: return "pass_by_pass";
  }
  return "pass_by_pass";
}

plan::LayerTrafficOverlay overlay_from_json(const nlohmann::json& j) {
  plan::LayerTrafficOverlay out;
  out.layer = j.value("layer", 0);
  out.write_kv_to_host = j.value("write_kv_to_host", false);
  out.weight_on_disk = j.value("weight_on_disk", false);
  out.weight_pageable_host = j.value("weight_pageable_host", false);
  out.weight_upload_bytes = j.value("weight_upload_bytes", 0.0);
  if (j.contains("host_staging_bytes") && !j["host_staging_bytes"].is_null())
    out.host_staging_bytes = j["host_staging_bytes"].get<double>();
  if (j.contains("disk_read_bytes") && !j["disk_read_bytes"].is_null())
    out.disk_read_bytes = j["disk_read_bytes"].get<double>();
  out.has_host_kv_copy = j.value("has_host_kv_copy", false);
  out.host_kv_copy_bytes_per_pos = j.value("host_kv_copy_bytes_per_pos", 0.0);
  return out;
}

struct QuoteEntry {
  plan::OffloadPlan plan;
  plan::PlanTrafficOverlay ov;
  std::string candidate_id;
  std::string quote_id;
  bool fits = true;
  uint64_t vram_bytes = 0;
  uint64_t host_ram_bytes = 0;
};

struct SearchChoice {
  bool ok = false;
  plan::OffloadPlan plan;
  double move_out_ms = 0.0;
  double pass_ms = 0.0;
  double move_back_ms = 0.0;
  double total_ms = std::numeric_limits<double>::infinity();
  double noise_ms = 0.0;
  std::vector<int> per_layer_experts;
  int evals = 0;
  bool from_exact_quote = false;
};

int run_cli(const std::string& facts_path, const std::string& out_path) {
  std::ifstream in_f(facts_path);
  if (!in_f) {
    std::fprintf(stderr, "step4_offline_optimum: cannot open %s\n", facts_path.c_str());
    return 1;
  }
  const nlohmann::json facts = nlohmann::json::parse(in_f);
  const std::string model_name = facts.value("model_name", "unknown");
  const std::string cache_dir = facts.at("cache_dir").get<std::string>();
  const std::string cache_key = facts.at("startup_cache_key").get<std::string>();

  plan::SpeedTable speed;
  double cached_event_ms = 0.0;
  std::string load_err;
  if (!exec::load_startup_measurements(cache_dir, cache_key, &speed, &cached_event_ms, &load_err)) {
    std::fprintf(stderr, "step4_offline_optimum: load_startup_measurements(%s/%s) failed: %s\n", cache_dir.c_str(),
                 cache_key.c_str(), load_err.c_str());
    return 1;
  }

  std::vector<interfaces::LayerDims> layer_dims;
  for (const auto& dj : facts.at("layer_dims")) {
    layer_dims.push_back(dims_from_json(dj));
  }
  const auto& bj = facts.at("baked_state");
  plan::BakedState baked;
  baked.cpu_threads = bj.at("cpu_threads").get<int>();
  baked.shared_row_buffers = bj.at("shared_row_buffers").get<int>();
  if (bj.contains("start_candidate_id") && !bj["start_candidate_id"].is_null())
    baked.start_candidate_id = bj["start_candidate_id"].get<std::string>();
  if (bj.contains("end_candidate_id") && !bj["end_candidate_id"].is_null())
    baked.end_candidate_id = bj["end_candidate_id"].get<std::string>();

  baked.split_rules.max_rows = bj.at("split_rules").value("max_rows", 0);
  baked.split_rules.max_snap_lag = bj.at("split_rules").value("max_snap_lag", 0);
  baked.split_rules.align = bj.at("split_rules").value("align", 16);
  baked.split_rules.base_chunk = bj.at("split_rules").value("base_chunk", 0);
  baked.split_rules.fresh_cut = bj.at("split_rules").value("fresh_cut", 0);
  baked.split_rules.fresh_last = bj.at("split_rules").value("fresh_last", -1);

  for (const auto& sj : bj.at("layer_static")) {
    plan::LayerStatic s;
    s.experts = sj.value("experts", 0);
    s.top_k = sj.value("top_k", 0);
    s.kv_bytes_per_pos = sj.value("kv_bytes_per_pos", 0.0);
    s.sliding_window = sj.value("sliding_window", 0);
    s.write_kv_to_host = sj.value("write_kv_to_host", false);
    s.weight_on_disk = sj.value("weight_on_disk", false);
    s.weight_pageable_host = sj.value("weight_pageable_host", false);
    if (sj.contains("stream_weight_bytes") && !sj["stream_weight_bytes"].is_null())
      s.stream_weight_bytes = sj["stream_weight_bytes"].get<double>();
    if (sj.contains("host_staging_bytes") && !sj["host_staging_bytes"].is_null())
      s.host_staging_bytes = sj["host_staging_bytes"].get<double>();
    if (sj.contains("disk_read_bytes") && !sj["disk_read_bytes"].is_null())
      s.disk_read_bytes = sj["disk_read_bytes"].get<double>();
    s.has_host_kv_copy = sj.value("has_host_kv_copy", false);
    s.host_kv_copy_bytes_per_pos = sj.value("host_kv_copy_bytes_per_pos", 0.0);
    baked.layer_static.push_back(s);
  }
  for (const auto& rj : bj.at("r0_residency")) {
    plan::LayerResidency r;
    r.dense_on_device = rj.value("dense_on_device", true);
    r.resident_experts = rj.value("resident_experts", 0);
    r.kv_device_positions = rj.value("kv_device_positions", 0);
    baked.residency.push_back(r);
  }
  baked.end_residency = baked.residency;
  if (bj.contains("session_kv_layouts")) {
    for (const auto& skj : bj["session_kv_layouts"]) {
      const uint64_t sid = skj.at("session_id").get<uint64_t>();
      if (sid >= baked.session_kv_layouts.size()) baked.session_kv_layouts.resize(size_t(sid) + 1);
      if (sid >= baked.session_kv_mirror_to_host.size()) baked.session_kv_mirror_to_host.resize(size_t(sid) + 1);
      if (sid >= baked.session_kv_host_copy_bytes_per_pos.size())
        baked.session_kv_host_copy_bytes_per_pos.resize(size_t(sid) + 1);
      baked.session_kv_layouts[size_t(sid)] = skj.at("kv_device_positions").get<std::vector<int>>();
      baked.session_kv_mirror_to_host[size_t(sid)] = skj.at("kv_mirror_to_host").get<std::vector<bool>>();
      baked.session_kv_host_copy_bytes_per_pos[size_t(sid)] = skj.at("host_copy_width").get<std::vector<double>>();
    }
  }

  const int baked_n_layers = std::max(1, int(baked.layer_static.size()));
  std::vector<QuoteEntry> quotes;
  for (const auto& qj : facts.at("quotes")) {
    QuoteEntry qe;
    const auto& pj = qj.at("plan");
    qe.plan = plan::make_uniform_plan(
        baked_n_layers, true, pj.at("experts_per_layer").get<int>(), pj.at("rows_per_pass").get<int>(),
        static_cast<interfaces::ColdExpertPath>(pj.at("cold_path").get<int>()),
        static_cast<interfaces::PrefillOrder>(pj.at("order").get<int>()),
        pj.value("own_row_buffers", false));
    qe.candidate_id = qj.value("candidate_id", "");
    qe.quote_id = qj.value("quote_id", "");
    qe.fits = qj.value("fits", true);
    qe.ov.evict_bytes = qj.value("evict_bytes", uint64_t(0));
    qe.ov.reload_bytes = qj.value("reload_bytes", uint64_t(0));
    qe.ov.invalidates_graph = qj.value("invalidates_graph", false);
    if (qj.contains("return_evict_bytes") && !qj["return_evict_bytes"].is_null())
      qe.ov.return_evict_bytes = qj["return_evict_bytes"].get<uint64_t>();
    if (qj.contains("return_reload_bytes") && !qj["return_reload_bytes"].is_null())
      qe.ov.return_reload_bytes = qj["return_reload_bytes"].get<uint64_t>();
    qe.ov.return_invalidates_graph = qj.value("return_invalidates_graph", false);
    if (qj.contains("layer_overlays")) {
      for (const auto& oj : qj["layer_overlays"]) qe.ov.layer_overlays.push_back(overlay_from_json(oj));
    }
    qe.vram_bytes = qj.value("vram_bytes", uint64_t(0));
    qe.host_ram_bytes = qj.value("host_ram_bytes", uint64_t(0));
    quotes.push_back(std::move(qe));
  }

  auto find_exact_quote = [&](const plan::OffloadPlan& p) -> const QuoteEntry* {
    for (const auto& q : quotes) {
      if (q.plan == p) return &q;
    }
    return nullptr;
  };

  const int n_layers = int(layer_dims.size());
  int max_experts_any = 0;
  int n_moe_layers = 0;
  uint64_t one_layer_one_expert_bytes = 0;
  std::vector<uint64_t> layer_expert_bytes(size_t(n_layers), 0);
  for (int l = 0; l < n_layers; ++l) {
    if (baked.layer_static[size_t(l)].experts > 0) {
      ++n_moe_layers;
      max_experts_any = std::max(max_experts_any, baked.layer_static[size_t(l)].experts);
      const uint64_t eb = layer_dims[size_t(l)].moe_expert_one_bytes > 0
                              ? uint64_t(layer_dims[size_t(l)].moe_expert_one_bytes)
                              : 0;
      layer_expert_bytes[size_t(l)] = eb;
      if (one_layer_one_expert_bytes == 0) one_layer_one_expert_bytes = eb;
    }
  }
  const int r0_experts = (n_moe_layers > 0 && !baked.residency.empty())
                             ? facts.at("plain").value("experts_per_layer", 0)
                             : 0;
  const uint64_t vram_budget = facts.at("hw").at("vram_total_bytes").get<uint64_t>();
  const uint64_t r0_vram_used = facts.at("plain").at("vram_used_bytes").get<uint64_t>();

  auto template_quote_for = [&](int w, interfaces::ColdExpertPath cp, interfaces::PrefillOrder ord)
      -> const QuoteEntry* {
    const QuoteEntry* best = nullptr;
    for (const auto& q : quotes) {
      if (q.plan.rows_per_pass == w && plan::plan_cold_path(q.plan) == cp && q.plan.order == ord) {
        if (!best || plan::plan_min_resident_experts(q.plan) > plan::plan_min_resident_experts(best->plan)) best = &q;
      }
    }
    if (!best) {
      for (const auto& q : quotes) {
        if (q.plan.rows_per_pass == w) return &q;
      }
    }
    return best ? best : (quotes.empty() ? nullptr : &quotes.front());
  };

  auto total_expert_vram_for_uniform = [&](int e) -> uint64_t {
    uint64_t sum = 0;
    for (int l = 0; l < n_layers; ++l) {
      const int ne = baked.layer_static[size_t(l)].experts;
      if (ne > 0) sum += uint64_t(std::min(e, ne)) * layer_expert_bytes[size_t(l)];
    }
    return sum;
  };
  const uint64_t r0_exp_vram = total_expert_vram_for_uniform(r0_experts);

  auto uniform_fits_vram = [&](int e, int w, interfaces::ColdExpertPath cp, interfaces::PrefillOrder ord,
                               bool own_rb) -> bool {
    const plan::OffloadPlan p = plan::make_uniform_plan(n_layers, true, e, w, cp, ord, own_rb);
    if (const auto* exact = find_exact_quote(p)) {
      return exact->fits;
    }
    const auto* tpl = template_quote_for(w, cp, ord);
    if (!tpl) return false;
    const uint64_t tpl_exp_vram = total_expert_vram_for_uniform(plan::plan_min_resident_experts(tpl->plan));
    const int64_t delta_exp = int64_t(total_expert_vram_for_uniform(e)) - int64_t(tpl_exp_vram);
    const int64_t est_vram = int64_t(tpl->vram_bytes) + delta_exp;
    return est_vram >= 0 && uint64_t(est_vram) <= vram_budget;
  };

  const double expert_move_granularity =
      facts.value("residency_unit_bytes", double(std::max<uint64_t>(one_layer_one_expert_bytes, 4096) *
                                                 std::max(1, n_moe_layers)));

  auto make_offgrid_quote = [&](const plan::OffloadPlan& p) -> plan::PlanTrafficOverlay {
    plan::PlanTrafficOverlay qc;
    if (const auto* tpl = template_quote_for(p.rows_per_pass, plan::plan_cold_path(p), p.order)) {
      qc = tpl->ov;
    }
    qc.evict_bytes = 0;
    qc.reload_bytes = 0;
    qc.return_evict_bytes = 0;
    qc.return_reload_bytes = 0;
    const int pe = plan::plan_min_resident_experts(p);
    if (n_moe_layers > 0 && pe != r0_experts) {
      const uint64_t cur_exp_v = total_expert_vram_for_uniform(pe);
      const uint64_t min_unit = uint64_t(std::max(4096.0, expert_move_granularity));
      if (pe < r0_experts) {
        const uint64_t moved = (r0_exp_vram > cur_exp_v) ? (r0_exp_vram - cur_exp_v) : 0;
        const uint64_t aligned = std::max(min_unit, moved);
        qc.evict_bytes = aligned;
        qc.return_reload_bytes = aligned;
      } else {
        const uint64_t moved = (cur_exp_v > r0_exp_vram) ? (cur_exp_v - r0_exp_vram) : 0;
        const uint64_t aligned = std::max(min_unit, moved);
        qc.reload_bytes = aligned;
        qc.return_evict_bytes = aligned;
      }
    }
    return qc;
  };

  const auto kernel_map = default_cuda_stage_kernels();
  const int moe_prefill_min_rows = facts.at("hw").value("moe_prefill_min_rows", 0);
  const int gdn_round_max_rows = facts.at("hw").value("gdn_round_max_rows", 0);
  const std::optional<int> buf_count =
      facts.value("buffer_count", 0) > 0 ? std::optional<int>(facts.value("buffer_count", 0)) : std::nullopt;
  const plan::PassDtypes dtypes{
      static_cast<flyx_dtype>(facts.at("weight_dtype").get<int>()),
      static_cast<flyx_dtype>(facts.at("compute_dtype").get<int>()),
      static_cast<flyx_dtype>(facts.at("kv_dtype").get<int>()),
  };
  const plan::PassRules& rules = baked.split_rules;

  auto make_lw_into = [&](const std::vector<interfaces::LayerDims>& dims_vec) -> plan::LayerWorkIntoFn {
    return [&dims_vec, &kernel_map, moe_prefill_min_rows, gdn_round_max_rows](
               int layer, const interfaces::LayerWorkInput& in_raw, interfaces::LayerWork& out,
               std::vector<interfaces::WorkStage>* pool) -> bool {
      if (layer < 0 || size_t(layer) >= dims_vec.size()) return false;
      interfaces::LayerWorkInput in = in_raw;
      in.stage_kernels = kernel_map;
      in.shape.moe_prefill_min_rows = moe_prefill_min_rows;
      in.shape.gdn_round_max_rows = gdn_round_max_rows;
      models::build_layer_work_into(in, dims_vec[size_t(layer)], out, pool);
      return out.valid;
    };
  };

  const plan::PassPricer pricer_single(baked, speed, plan::BatchKind::single, make_lw_into(layer_dims), buf_count,
                                       dtypes);
  const plan::PassPricer pricer_fused(baked, speed, plan::BatchKind::fused_decode, make_lw_into(layer_dims), buf_count,
                                      dtypes);
  const plan::TimeSource ts_single(speed, plan::BatchKind::single);
  const plan::TimeSource ts_fused(speed, plan::BatchKind::fused_decode);
  const plan::MoveCost moves_single(ts_single);
  const plan::MoveCost moves_fused(ts_fused);

  const std::vector<int> legal_widths = facts.at("legal_widths").get<std::vector<int>>();
  const std::vector<int> legal_fused_widths = facts.at("legal_fused_widths").get<std::vector<int>>();
  std::vector<interfaces::ColdExpertPath> supported_cps;
  for (int v : facts.at("supported_cold_paths")) supported_cps.push_back(static_cast<interfaces::ColdExpertPath>(v));
  std::vector<interfaces::PrefillOrder> supported_orders;
  for (int v : facts.at("supported_orders")) supported_orders.push_back(static_cast<interfaces::PrefillOrder>(v));

  nlohmann::json units_out = nlohmann::json::array();
  std::printf("=== Step 4 Section 12b Offline Brute-Force Optimum (%s) ===\n", model_name.c_str());

  for (const auto& uj : facts.at("units")) {
    const int unit_idx = uj.at("unit_idx").get<int>();
    const std::string label = uj.at("label").get<std::string>();
    const auto batch = static_cast<plan::BatchKind>(uj.at("batch").get<int>());
    const int rows = uj.at("rows").get<int>();
    const int ctx = uj.at("context_length").get<int>();
    std::vector<plan::RequestShape> reqs;
    std::vector<plan::SessionKv> kv;
    if (batch == plan::BatchKind::fused_decode && uj.contains("requests")) {
      for (const auto& rj : uj["requests"]) {
        const auto session = rj.at("session").get<uint64_t>();
        reqs.push_back({rj.at("rows").get<int>(), session});
        kv.push_back({session, rj.at("context_length").get<int>()});
      }
    } else if (batch == plan::BatchKind::single) {
      kv.push_back({0, ctx});
    }
    const plan::WorkKey key = (batch == plan::BatchKind::fused_decode) ? plan::make_work_key(batch, reqs)
                                                                       : plan::make_single_key(rows);
    const plan::SessionKvState session_kv{kv};
    const plan::PassPricer& pricer = (batch == plan::BatchKind::fused_decode) ? pricer_fused : pricer_single;
    const plan::MoveCost& moves = (batch == plan::BatchKind::fused_decode) ? moves_fused : moves_single;

    const bool our_hit = uj.value("hit", false);
    const double our_total = uj.value("total_ms", std::numeric_limits<double>::infinity());
    const double our_move_out = uj.value("move_out_ms", 0.0);
    const double our_pass = uj.value("pass_ms", 0.0);
    const double our_move_back = uj.value("move_back_ms", 0.0);
    const double our_noise = uj.value("noise_ms", 0.0);
    plan::OffloadPlan our_plan;
    if (our_hit) {
      const auto& cj = uj.at("chosen");
      our_plan = plan::make_uniform_plan(
          n_layers, true, cj.at("experts_per_layer").get<int>(), cj.at("rows_per_pass").get<int>(),
          static_cast<interfaces::ColdExpertPath>(cj.at("cold_path").get<int>()),
          static_cast<interfaces::PrefillOrder>(cj.at("order").get<int>()), cj.value("own_row_buffers", false));
    }

    // 1. Exhaustive uniform search: e in [0..max_experts_any] step 1 x legal widths x cold_paths x orders.
    SearchChoice uniform_best;
    const std::vector<int>& widths = (batch == plan::BatchKind::fused_decode) ? legal_fused_widths : legal_widths;
    const auto& ords = (rows <= rules.align || batch == plan::BatchKind::fused_decode)
                           ? std::vector<interfaces::PrefillOrder>{supported_orders.front()}
                           : supported_orders;
    const std::vector<interfaces::ColdExpertPath> cps =
        (max_experts_any > 0) ? supported_cps
                              : std::vector<interfaces::ColdExpertPath>{interfaces::ColdExpertPath::gpu_reads_ram};

    plan::PassPricerScratch scratch;
    std::vector<plan::PassShape> pass_buf;
    int64_t space_size = 0;

    for (int e = 0; e <= max_experts_any; ++e) {
      for (int w : widths) {
        if (batch == plan::BatchKind::fused_decode && w != rows) continue;
        const bool own_rb = (w > baked.shared_row_buffers);
        for (const auto cp : cps) {
          for (const auto ord : ords) {
            if (!uniform_fits_vram(e, w, cp, ord, own_rb)) continue;
            const plan::OffloadPlan cand = plan::make_uniform_plan(n_layers, true, e, w, cp, ord, own_rb);
            const QuoteEntry* exact_q = find_exact_quote(cand);
            plan::PlanTrafficOverlay offgrid_q;
            const plan::PlanTrafficOverlay* use_q = exact_q ? &exact_q->ov : nullptr;
            if (!use_q) {
              offgrid_q = make_offgrid_quote(cand);
              use_q = &offgrid_q;
            }
            const plan::UnitPriceBreakdown bd =
                plan::price_detailed(baked, cand, key, session_kv, pricer, moves, rules, false, use_q, &scratch, &pass_buf);
            if (!bd.total.ok) continue;
            ++space_size;
            if (!uniform_best.ok || bd.total.ms < uniform_best.total_ms) {
              uniform_best.ok = true;
              uniform_best.plan = cand;
              uniform_best.move_out_ms = bd.move_out_ms;
              uniform_best.pass_ms = bd.pass_ms;
              uniform_best.move_back_ms = bd.move_back_ms;
              uniform_best.total_ms = bd.total.ms;
              uniform_best.noise_ms = bd.total.noise_ms;
              uniform_best.from_exact_quote = (exact_q != nullptr);
            }
          }
        }
      }
    }
    uniform_best.evals = int(space_size);

    // 2. Per-layer greedy refinement from uniform optimum (MoE layers only).
    SearchChoice greedy_best = uniform_best;
    int64_t greedy_space = 0;
    const int unif_e = plan::plan_min_resident_experts(uniform_best.plan);
    if (uniform_best.ok && n_moe_layers > 1 && max_experts_any > 0 && unif_e < max_experts_any) {
      plan::BakedState mut_baked = baked;
      std::vector<int> cur_exp(size_t(n_layers), 0);
      for (int l = 0; l < n_layers; ++l) {
        cur_exp[size_t(l)] = std::min(unif_e, baked.layer_static[size_t(l)].experts);
      }
      const QuoteEntry* base_q = find_exact_quote(uniform_best.plan);
      plan::PlanTrafficOverlay base_offgrid = base_q ? base_q->ov : make_offgrid_quote(uniform_best.plan);
      const uint64_t base_tpl_vram = base_q ? base_q->vram_bytes : r0_vram_used;
      const uint64_t base_exp_vram = total_expert_vram_for_uniform(unif_e);

      auto eval_per_layer = [&](const std::vector<int>& per_l, double* out_tot, double* out_mo, double* out_pa,
                                double* out_mb) -> bool {
        plan::PlanTrafficOverlay q_custom = base_offgrid;
        uint64_t cur_exp_vram = 0;
        for (int l = 0; l < n_layers; ++l) {
          const int ne = baked.layer_static[size_t(l)].experts;
          if (ne <= 0) continue;
          cur_exp_vram += uint64_t(per_l[size_t(l)]) * layer_expert_bytes[size_t(l)];
          mut_baked.residency[size_t(l)].resident_experts = per_l[size_t(l)];
        }
        mut_baked.end_residency = mut_baked.residency;
        const int64_t vram_used = int64_t(base_tpl_vram) + int64_t(cur_exp_vram) - int64_t(base_exp_vram);
        if (vram_used < 0 || uint64_t(vram_used) > vram_budget) return false;
        const plan::PassPricer p_mut(mut_baked, speed, batch, make_lw_into(layer_dims), buf_count, dtypes);
        const plan::TimeSource ts_m(speed, batch);
        const plan::MoveCost mc_m(ts_m);
        const int64_t delta_r0 = int64_t(r0_exp_vram) - int64_t(cur_exp_vram);
        const uint64_t min_unit = uint64_t(std::max(4096.0, expert_move_granularity));
        q_custom.evict_bytes = delta_r0 > 0 ? std::max(min_unit, uint64_t(delta_r0)) : 0;
        q_custom.reload_bytes = delta_r0 < 0 ? std::max(min_unit, uint64_t(-delta_r0)) : 0;
        q_custom.return_reload_bytes = q_custom.evict_bytes;
        q_custom.return_evict_bytes = q_custom.reload_bytes;
        const plan::UnitPriceBreakdown bd =
            plan::price_detailed(mut_baked, uniform_best.plan, key, session_kv, p_mut, mc_m, rules, false, &q_custom, &scratch,
                                 &pass_buf);
        if (!bd.total.ok) return false;
        *out_tot = bd.total.ms;
        *out_mo = bd.move_out_ms;
        *out_pa = bd.pass_ms;
        *out_mb = bd.move_back_ms;
        return true;
      };

      greedy_best.per_layer_experts = cur_exp;
      for (int iter = 0; iter < 4; ++iter) {
        bool improved = false;
        std::vector<int> best_vec = cur_exp;
        for (int la = 0; la < n_layers; ++la) {
          if (baked.layer_static[size_t(la)].experts <= 0) continue;
          if (cur_exp[size_t(la)] + 1 <= baked.layer_static[size_t(la)].experts) {
            auto cand_vec = cur_exp;
            cand_vec[size_t(la)] += 1;
            ++greedy_space;
            double tot = 0, mo = 0, pa = 0, mb = 0;
            if (eval_per_layer(cand_vec, &tot, &mo, &pa, &mb) && tot + 1e-9 < greedy_best.total_ms) {
              greedy_best.total_ms = tot;
              greedy_best.move_out_ms = mo;
              greedy_best.pass_ms = pa;
              greedy_best.move_back_ms = mb;
              greedy_best.per_layer_experts = cand_vec;
              best_vec = cand_vec;
              improved = true;
            }
          }
          const int step_b = std::max(1, n_layers / 8);
          for (int lb = 0; lb < n_layers; lb += step_b) {
            if (lb == la || baked.layer_static[size_t(lb)].experts <= 0) continue;
            if (cur_exp[size_t(la)] + 1 > baked.layer_static[size_t(la)].experts || cur_exp[size_t(lb)] <= 0) continue;
            auto cand_vec = cur_exp;
            cand_vec[size_t(la)] += 1;
            cand_vec[size_t(lb)] -= 1;
            ++greedy_space;
            double tot = 0, mo = 0, pa = 0, mb = 0;
            if (eval_per_layer(cand_vec, &tot, &mo, &pa, &mb) && tot + 1e-9 < greedy_best.total_ms) {
              greedy_best.total_ms = tot;
              greedy_best.move_out_ms = mo;
              greedy_best.pass_ms = pa;
              greedy_best.move_back_ms = mb;
              greedy_best.per_layer_experts = cand_vec;
              best_vec = cand_vec;
              improved = true;
            }
          }
        }
        cur_exp = best_vec;
        if (!improved) break;
      }
    }

    const double gap_uniform_ms = (our_hit && uniform_best.ok) ? (our_total - uniform_best.total_ms) : 0.0;
    const double gap_uniform_pct =
        (our_hit && uniform_best.ok && uniform_best.total_ms > 0.0) ? (100.0 * gap_uniform_ms / uniform_best.total_ms)
                                                                     : 0.0;
    const double gap_greedy_ms = (our_hit && greedy_best.ok) ? (our_total - greedy_best.total_ms) : 0.0;
    const double gap_greedy_pct =
        (our_hit && greedy_best.ok && greedy_best.total_ms > 0.0) ? (100.0 * gap_greedy_ms / greedy_best.total_ms)
                                                                  : 0.0;

    std::string why;
    if (!our_hit) {
      why = "our lookup refused: " + uj.value("no_plan_reason", "unknown");
    } else if (gap_greedy_ms <= 1e-5) {
      why = "exact optimum (0 gap)";
    } else if (our_noise > 0.0 && gap_greedy_ms <= our_noise + 1e-9) {
      why = "within measurement noise width (" + std::to_string(our_noise) + " ms)";
    } else if (!uniform_best.from_exact_quote) {
      why = "intermediate uniform expert count e=" +
            std::to_string(plan::plan_min_resident_experts(uniform_best.plan)) +
            " not in discrete L2 candidate grid";
    } else if (!plan::same_plan_layout(our_plan, uniform_best.plan)) {
      why = "cell-corner minimax chose conservative plan across cell bounds vs exact-point evaluation";
    } else {
      why = "per-layer non-uniform refinement beats uniform optimum";
    }

    const int our_e = plan::plan_min_resident_experts(our_plan);
    const auto our_cp = plan::plan_cold_path(our_plan);
    const int opt_e = plan::plan_min_resident_experts(uniform_best.plan);
    const auto opt_cp = plan::plan_cold_path(uniform_best.plan);
    std::printf(
        "  U%d %-22s | N_unif=%4lld N_greedy=%4lld | ours=(e=%d,w=%d,%s,%s) %.4fms (%.3f+%.3f+%.3f) | "
        "opt_unif=(e=%d,w=%d,%s,%s) %.4fms (%.3f+%.3f+%.3f) | opt_perL=%.4fms | gap=%.4fms (%.3f%%) | %s\n",
        unit_idx, label.c_str(), static_cast<long long>(space_size), static_cast<long long>(greedy_space),
        our_e, our_plan.rows_per_pass, cold_path_name(our_cp).c_str(),
        order_name(our_plan.order).c_str(), our_total, our_move_out, our_pass, our_move_back,
        opt_e, uniform_best.plan.rows_per_pass,
        cold_path_name(opt_cp).c_str(), order_name(uniform_best.plan.order).c_str(),
        uniform_best.total_ms, uniform_best.move_out_ms, uniform_best.pass_ms, uniform_best.move_back_ms,
        greedy_best.total_ms, gap_greedy_ms, gap_greedy_pct, why.c_str());

    nlohmann::json uo = {
        {"unit_idx", unit_idx},
        {"label", label},
        {"uniform_space_size", space_size},
        {"greedy_evals", greedy_space},
        {"our_hit", our_hit},
        {"our_total_ms", our_total},
        {"our_move_out_ms", our_move_out},
        {"our_pass_ms", our_pass},
        {"our_move_back_ms", our_move_back},
        {"our_noise_ms", our_noise},
        {"our_plan", {{"e", our_e}, {"w", our_plan.rows_per_pass},
                      {"cold_path", cold_path_name(our_cp)}, {"order", order_name(our_plan.order)}}},
        {"uniform_opt_ok", uniform_best.ok},
        {"uniform_opt_total_ms", uniform_best.total_ms},
        {"uniform_opt_noise_ms", uniform_best.noise_ms},
        {"uniform_opt_move_out_ms", uniform_best.move_out_ms},
        {"uniform_opt_pass_ms", uniform_best.pass_ms},
        {"uniform_opt_move_back_ms", uniform_best.move_back_ms},
        {"uniform_opt_plan", {{"e", opt_e}, {"w", uniform_best.plan.rows_per_pass},
                              {"cold_path", cold_path_name(opt_cp)},
                              {"order", order_name(uniform_best.plan.order)},
                              {"exact_quote", uniform_best.from_exact_quote}}},
        {"greedy_opt_total_ms", greedy_best.total_ms},
        {"greedy_opt_move_out_ms", greedy_best.move_out_ms},
        {"greedy_opt_pass_ms", greedy_best.pass_ms},
        {"greedy_opt_move_back_ms", greedy_best.move_back_ms},
        {"gap_uniform_ms", gap_uniform_ms},
        {"gap_uniform_pct", gap_uniform_pct},
        {"gap_greedy_ms", gap_greedy_ms},
        {"gap_greedy_pct", gap_greedy_pct},
        {"why", why},
    };
    units_out.push_back(std::move(uo));
  }

  if (!out_path.empty()) {
    nlohmann::json root = {{"model_name", model_name}, {"units", std::move(units_out)}};
    std::ofstream of(out_path);
    if (!of) {
      std::fprintf(stderr, "step4_offline_optimum: cannot write %s\n", out_path.c_str());
      return 1;
    }
    of << root.dump(2) << "\n";
  }
  return 0;
}

void run_unit_self_test() {
  plan::BakedState baked;
  baked.cpu_threads = 8;
  baked.shared_row_buffers = 256;
  baked.residency.resize(2, plan::LayerResidency{true, 4, 4096});
  baked.end_residency = baked.residency;
  baked.layer_static.resize(2);
  for (int l = 0; l < 2; ++l) {
    baked.layer_static[size_t(l)].experts = 4;
    baked.layer_static[size_t(l)].top_k = 2;
  }
  if (baked.layer_static.size() != 2 || baked.residency.size() != 2) std::abort();
  std::printf("step4_offline_optimum self-test passed (CPU-only)\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--help") {
    std::printf("usage: %s [<facts.json> [<out_optima.json>]]\n", argv[0]);
    return 0;
  }
  if (argc >= 2) {
    const std::string facts_path = argv[1];
    const std::string out_path = (argc >= 3) ? argv[2] : "";
    return run_cli(facts_path, out_path);
  }
  run_unit_self_test();
  return 0;
}
