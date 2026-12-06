// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 standalone real-GPU startup measurement driver (cold + warm cache,
// series inventory, physics Rule (a)/(b) audit, and CandidateSource scope check).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/startup_measurement.h"
#include "core/interfaces/layer_work.h"
#include "core/os/os.h"
#include "core/plan/baked_state.h"
#include "core/plan/candidate_source.h"
#include "core/plan/memory_table.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/series_bound.h"
#include "core/plan/speed_table.h"
#include "core/plan/time_source.h"
#include "flyx/backend_abi.h"

namespace {

using namespace flyx;

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}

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
      {"moe_shared", "cuda_moe_shared"},
      {"moe_merge", "cuda_moe_merge"},
  };
}

struct ModelLayerDesc {
  int mixer_block = -1;
  int ffn_block = -1;
  int moe_experts = 0;
  int top_k = 0;
  double kv_bytes_per_pos = 0;
  bool is_qsa = false;
  interfaces::LayerDims dims;
};

struct ExtractedModelInfo {
  int embed_block = -1;
  int ple_block = -1;
  int hc_expand_block = -1;
  int hc_mix_block = -1;
  int hc_scatter_block = -1;
  int max_bank = 0;
  std::vector<ModelLayerDesc> layers;
};

double tensor_nbytes(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0.0;
  return double(d.weights[w].t->nbytes);
}

ExtractedModelInfo extract_model_info(const interfaces::Model& model, flyx_dtype kv_dt) {
  ExtractedModelInfo info;
  const flyx_model_desc& d = model.desc();
  const auto prog = model.prefill_program();
  const double kv_elem_bytes = (kv_dt == FLYX_DT_F8E4M3) ? 1.0 : 2.0;

  std::vector<int> run_blocks;
  for (const flyx_node& node : prog) {
    if (node.kind == FLYX_NODE_RES_RESET) info.max_bank = std::max(info.max_bank, node.arg0);
    if (node.kind != FLYX_NODE_RUN || node.block < 0 || node.block >= d.n_blocks) continue;
    const auto k = d.blocks[node.block].kind;
    if (k == FLYX_BLOCK_EMBED && info.embed_block < 0) info.embed_block = node.block;
    if (k == FLYX_BLOCK_PLE && info.ple_block < 0) info.ple_block = node.block;
    if (k == FLYX_BLOCK_HC) {
      if (d.blocks[node.block].hc.phase == FLYX_HC_EXPAND && info.hc_expand_block < 0) {
        info.hc_expand_block = node.block;
      } else if (d.blocks[node.block].hc.phase == FLYX_HC_MIX && info.hc_mix_block < 0) {
        info.hc_mix_block = node.block;
      } else if (d.blocks[node.block].hc.phase == FLYX_HC_SCATTER && info.hc_scatter_block < 0) {
        info.hc_scatter_block = node.block;
      }
    }
    if (k == FLYX_BLOCK_ATTN || k == FLYX_BLOCK_REL_ATTN || k == FLYX_BLOCK_GDN ||
        k == FLYX_BLOCK_MLP || k == FLYX_BLOCK_MOE) {
      run_blocks.push_back(node.block);
    }
  }
  for (size_t i = 0; i + 1 < run_blocks.size();) {
    const int b0 = run_blocks[i];
    const int b1 = run_blocks[i + 1];
    const auto k0 = d.blocks[b0].kind;
    const auto k1 = d.blocks[b1].kind;
    const bool m0 = (k0 == FLYX_BLOCK_ATTN || k0 == FLYX_BLOCK_REL_ATTN || k0 == FLYX_BLOCK_GDN);
    const bool f1 = (k1 == FLYX_BLOCK_MLP || k1 == FLYX_BLOCK_MOE);
    if (m0 && f1) {
      ModelLayerDesc ld;
      ld.mixer_block = b0;
      ld.ffn_block = b1;
      ld.dims.hidden = d.hidden;
      if (k0 == FLYX_BLOCK_ATTN) {
        const auto& a = d.blocks[b0].attn;
        ld.dims.n_heads = a.n_heads;
        ld.dims.n_kv = a.n_kv;
        ld.dims.head_dim = a.head_dim;
        ld.dims.sliding_window = a.window;
        ld.is_qsa = a.has_indexer;
        ld.kv_bytes_per_pos = 2.0 * double(a.n_kv) * double(a.head_dim) * kv_elem_bytes;
      } else if (k0 == FLYX_BLOCK_REL_ATTN) {
        const auto& r = d.blocks[b0].rel_attn;
        ld.dims.n_heads = r.n_heads;
        ld.dims.n_kv = r.n_kv;
        ld.dims.head_dim = r.head_dim;
        ld.dims.sliding_window = r.window;
        ld.kv_bytes_per_pos = 2.0 * double(r.n_kv) * double(r.head_dim) * kv_elem_bytes;
      } else {
        const auto& g = d.blocks[b0].gdn;
        ld.dims.recurrent = true;
        ld.dims.n_heads = 1;
        ld.dims.n_kv = 1;
        ld.dims.head_dim = g.dv;
        ld.dims.gdn_nk = g.nk;
        ld.dims.gdn_nv = g.nv;
        ld.dims.gdn_dk = g.dk;
        ld.dims.gdn_dv = g.dv;
        ld.dims.gdn_conv = g.conv;
      }
      if (k1 == FLYX_BLOCK_MOE) {
        const auto& m = d.blocks[b1].moe;
        ld.moe_experts = m.n_experts;
        ld.top_k = m.top_k;
        ld.dims.n_experts = m.n_experts;
        ld.dims.top_k = m.top_k;
        ld.dims.expert_inter = m.inter;
        ld.dims.shared_inter = m.has_shared ? m.shared_inter : 0;
        (void)tensor_nbytes(d, m.gate_up);
      } else {
        ld.dims.inter = d.blocks[b1].mlp.inter;
      }
      info.layers.push_back(std::move(ld));
      i += 2;
    } else {
      ++i;
    }
  }
  return info;
}

int find_rep_block(const interfaces::Model& model, const ExtractedModelInfo& info, const plan::KernelScope& scope) {
  const auto& k = scope.kernel;
  const auto& d = scope.dims;
  const flyx_model_desc& desc = model.desc();
  if (k == "cuda_hc_mix" && info.hc_mix_block >= 0) return info.hc_mix_block;
  if (k == "cuda_hc_scatter" && info.hc_scatter_block >= 0) return info.hc_scatter_block;
  if (k == "cuda_ple" && info.ple_block >= 0) return info.ple_block;
  for (const auto& l : info.layers) {
    if (k.find("gdn") != std::string::npos && l.mixer_block >= 0 &&
        desc.blocks[l.mixer_block].kind == FLYX_BLOCK_GDN) {
      if (desc.blocks[l.mixer_block].gdn.nk == d.gdn_nk && desc.blocks[l.mixer_block].gdn.dv == d.gdn_dv) {
        return l.mixer_block;
      }
    }
    if ((k.find("attn") != std::string::npos || k.find("qsa") != std::string::npos) && l.mixer_block >= 0) {
      const auto kind = desc.blocks[l.mixer_block].kind;
      if (kind == FLYX_BLOCK_ATTN && desc.blocks[l.mixer_block].attn.n_heads == d.n_heads &&
          desc.blocks[l.mixer_block].attn.window == d.sliding_window) {
        return l.mixer_block;
      }
      if (kind == FLYX_BLOCK_REL_ATTN && desc.blocks[l.mixer_block].rel_attn.n_heads == d.n_heads &&
          desc.blocks[l.mixer_block].rel_attn.window == d.sliding_window) {
        return l.mixer_block;
      }
    }
    if (k.find("moe") != std::string::npos && l.ffn_block >= 0 && desc.blocks[l.ffn_block].kind == FLYX_BLOCK_MOE) {
      if (desc.blocks[l.ffn_block].moe.n_experts == d.n_experts) return l.ffn_block;
    }
    if (k.find("ffn") != std::string::npos && l.ffn_block >= 0 && desc.blocks[l.ffn_block].kind == FLYX_BLOCK_MLP) {
      if (desc.blocks[l.ffn_block].mlp.inter == d.inter) return l.ffn_block;
    }
  }
  return !info.layers.empty() ? info.layers[0].mixer_block : -1;
}

std::string build_stamp() {
  return std::string(__DATE__) + "_" + std::string(__TIME__);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model.gguf> <cache_dir>\n", argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  const std::string cache_dir = argv[2];
  std::filesystem::create_directories(cache_dir);

  set_env_var("FLYX_USE_NEW_PLANNER", "1");

  EngineOptions eo;
  eo.backend = "cuda";
  eo.verbose = 1;
  eo.max_ctx = 32768;

  std::printf("=== Step 4 Real-GPU Startup Measurement: %s ===\n", model_path.c_str());
  std::string err;
  auto engine = std::make_unique<Engine>();
  if (!engine->load(model_path, eo, &err)) {
    std::fprintf(stderr, "Engine::load failed: %s\n", err.c_str());
    return 1;
  }

  const auto& snap = engine->shadow_snapshot();
  const auto& model = engine->model();
  const auto* api = engine->api();
  flyx_bmodel* bm = engine->bmodel();
  if (!api || !bm) {
    std::fprintf(stderr, "Missing backend api or bmodel\n");
    return 1;
  }

  flyx_device_info dev_info{};
  if (api->probe) api->probe(&dev_info);
  flyx_memory_info mem_info{};
  if (api->memory) api->memory(bm, &mem_info);

  const flyx_dtype kv_dt = model.kv_fp8_by_default() ? FLYX_DT_F8E4M3 : FLYX_DT_BF16;
  const ExtractedModelInfo minfo = extract_model_info(model, kv_dt);
  const int n_layers = static_cast<int>(minfo.layers.size());
  const int gpu_layers = snap.gpu_layers >= 0 ? snap.gpu_layers : n_layers;
  const int gpu_experts = snap.gpu_experts_per_layer;
  int model_max_experts = 0;
  for (const auto& l : minfo.layers) model_max_experts = std::max(model_max_experts, l.moe_experts);
  const bool fits_full_vram =
      (gpu_layers >= n_layers) && (model_max_experts == 0 || gpu_experts >= model_max_experts) &&
      (!snap.load_estimate || (snap.load_estimate->offload_pinned_bytes == 0 &&
                               snap.load_estimate->offload_pageable_bytes == 0));

  std::printf("Device: %s (SM %d.%d x%d) | Total VRAM: %.2f GiB | Free VRAM after load: %.2f GiB\n",
              dev_info.name, dev_info.sm_major, dev_info.sm_minor, dev_info.sm_count,
              double(mem_info.total) / (1024.0 * 1024.0 * 1024.0),
              double(mem_info.free) / (1024.0 * 1024.0 * 1024.0));
  std::printf("Model arch=%s layers=%d gpu_layers=%d gpu_experts=%d prefill_chunk=%d fits_full_vram=%s\n",
              engine->model_file().arch().c_str(), n_layers, gpu_layers, gpu_experts, snap.rows_per_pass,
              fits_full_vram ? "yes" : "no");

  flyx_startup_switch_info sw{};
  if (api->startup_query_switches) (void)api->startup_query_switches(bm, &sw);

  plan::BakedState baked;
  baked.shared_row_buffers = std::max(1, snap.rows_per_pass > 0 ? snap.rows_per_pass : engine->prefill_chunk());
  baked.cpu_threads = std::max(1, snap.plan_facts ? snap.plan_facts->cpu_threads : 8);
  const int ctx_max = std::max(512, std::min(32768, eo.max_ctx));
  baked.split_rules.max_rows = baked.shared_row_buffers;

  int max_experts_any = 0;
  double single_expert_bytes = 0.0;
  double single_layer_bytes = 0.0;
  for (int l = 0; l < n_layers; ++l) {
    const auto& ld = minfo.layers[size_t(l)];
    plan::LayerResidency lr;
    lr.dense_on_device = (l < gpu_layers);
    lr.resident_experts = ld.moe_experts > 0 ? std::min(ld.moe_experts, std::max(0, gpu_experts)) : 0;
    lr.kv_device_positions = snap.seq_layout ? snap.seq_layout->device_positions : ctx_max;
    baked.residency.push_back(lr);

    plan::LayerStatic ls;
    ls.experts = ld.moe_experts;
    ls.top_k = ld.top_k;
    ls.kv_bytes_per_pos = ld.kv_bytes_per_pos;
    baked.layer_static.push_back(ls);
    max_experts_any = std::max(max_experts_any, ld.moe_experts);
    if (ld.ffn_block >= 0 && model.desc().blocks[ld.ffn_block].kind == FLYX_BLOCK_MOE && single_expert_bytes == 0.0) {
      const auto& m = model.desc().blocks[ld.ffn_block].moe;
      const double b = m.separate_gate_up
                           ? (tensor_nbytes(model.desc(), m.gate) + tensor_nbytes(model.desc(), m.up) +
                              tensor_nbytes(model.desc(), m.down))
                           : (tensor_nbytes(model.desc(), m.gate_up) + tensor_nbytes(model.desc(), m.down));
      if (b > 0 && m.n_experts > 0) single_expert_bytes = b / double(m.n_experts);
    }
    if (l == 0 && single_layer_bytes == 0.0 && ld.mixer_block >= 0) {
      single_layer_bytes = std::max(double(ld.dims.hidden) * double(ld.dims.hidden) * 2.0, 16.0 * (1024.0 * 1024.0));
    }
  }
  baked.end_residency = baked.residency;

  // Enumerate candidate plans via L2 CandidateSource (with base fallback for dense single-placement control).
  std::vector<plan::OffloadPlan> candidates;
  {
    plan::MemoryTable mem_table(make_shadow_memory_table_backend(snap, api, bm),
                                shadow_memory_entries(snap),
                                shadow_memory_size_calculator(snap), {},
                                /*shadow_only=*/true);
    const int strata_from = snap.seq_layout ? snap.seq_layout->strata_from : 0;
    const plan::QuoteRequest qreq = make_shadow_quote_request(snap, strata_from);
    std::string qerr;
    if (mem_table.memory_needed(qreq, &qerr).has_value()) {
      std::string enum_err;
      for (const auto& qc : plan::CandidateSource::enumerate(baked, mem_table, &enum_err)) {
        if (qc.fits) candidates.push_back(qc.plan);
      }
    }
  }
  if (candidates.empty()) {
    candidates.push_back(plan::OffloadPlan{std::max(0, gpu_experts), baked.shared_row_buffers,
                                           snap.cold_path, snap.order, false});
  }
  int w_max = std::max(1, baked.shared_row_buffers);
  for (const auto& c : candidates) w_max = std::max(w_max, c.rows_per_pass);

  const auto kernel_map = default_cuda_stage_kernels();
  plan::LayerWorkFn layer_work_fn = [&](int /*layer*/, const interfaces::LayerWorkInput& in_raw)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWorkInput in = in_raw;
    in.stage_kernels = kernel_map;
    if (in.placement.gpu_experts.size() < size_t(in.placement.gpu_kv_positions)) {
      // untouched
    }
    return model.layer_work(in);
  };

  exec::TransferProbeSizes t_sizes;
  t_sizes.single_expert_bytes = single_expert_bytes > 0 ? single_expert_bytes : (4.0 * 1024.0 * 1024.0);
  t_sizes.single_layer_bytes = single_layer_bytes > 0 ? single_layer_bytes : (32.0 * 1024.0 * 1024.0);
  t_sizes.max_batch_bytes = std::max(t_sizes.single_layer_bytes * 2.0, 64.0 * 1024.0 * 1024.0);

  exec::ResidencyProbeSizes r_sizes;
  bool can_residency = false;
  if (max_experts_any > 0 && gpu_experts > 0 && api->set_expert_residency) {
    flyx_residency_cost cap{};
    if (api->set_expert_residency(bm, -1, &cap) == 0) {
      can_residency = true;
      const double unit_bytes = single_expert_bytes > 0 ? single_expert_bytes : (8.0 * 1024.0 * 1024.0);
      r_sizes.small_shrink_bytes = unit_bytes * double(std::max(1, n_layers));
      r_sizes.large_shrink_bytes = r_sizes.small_shrink_bytes * 4.0;
      r_sizes.small_grow_bytes = r_sizes.small_shrink_bytes;
      r_sizes.large_grow_bytes = r_sizes.large_shrink_bytes;
    }
  }

  plan::PassDtypes dtypes{FLYX_DT_BF16, FLYX_DT_BF16, kv_dt};
  const int gdn_round_max = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;
  const exec::HardwareCacheInfo hw_cache{sw.gpu_l2_cache_bytes, sw.cpu_l3_cache_bytes};
  exec::ScopesToMeasure scopes = exec::collect_scopes_to_measure(
      baked, candidates, layer_work_fn, w_max, ctx_max, dtypes, t_sizes, r_sizes,
      /*measure_graph_capture=*/true, sw.moe_prefill_min_rows, gdn_round_max, hw_cache);

  std::printf("Switch thresholds: gdn_round<=%d attn_decode<=%d moe_prefill_min=%d | Cache: GPU_L2=%.2f MiB CPU_L3=%.2f MiB\n",
              sw.gdn_round_max_rows, sw.attn_decode_max_rows, sw.moe_prefill_min_rows,
              double(sw.gpu_l2_cache_bytes) / (1024.0 * 1024.0),
              double(sw.cpu_l3_cache_bytes) / (1024.0 * 1024.0));
  std::printf("Collected deduplicated ScopesToMeasure: kernels=%zu rows=%zu (w_max=%d) ctx_pts=%zu branch_pts=%zu "
              "transfers=%zu residency_shrink=%zu residency_grow=%zu\n",
              scopes.kernels.size(), scopes.rows.size(), scopes.w_max, scopes.context_points.size(),
              scopes.branch_points.size(), scopes.transfers.size(), scopes.residency_shrink_bytes.size(),
              scopes.residency_grow_bytes.size());
  std::fflush(stdout);

  // Use Section 11b ABI 90 hardware probes from make_backend_startup_probe_ops plus device-event stage timing.
  exec::StartupProbeOps ops = exec::make_backend_startup_probe_ops(api, bm, gpu_experts);
  ops.measure_block_stages = [&](const plan::KernelScope& lead_scope,
                                 const std::vector<std::string>& expected_stage_ids, int rows, int context_pos,
                                 int repeats, uint64_t /*free_vram_bytes*/) -> exec::BlockStageSample {
    exec::BlockStageSample sample;
    if (!flyx_backend_has_startup_probe(api) || !api->startup_measure_stages) {
      sample.error = "backend missing ABI >= 90 startup_measure_stages";
      return sample;
    }
    const int rep_block = find_rep_block(model, minfo, lead_scope);
    if (rep_block < 0) {
      sample.error = "no representative block found";
      return sample;
    }
    flyx_startup_stage_req req{};
    req.block_index = rep_block;
    req.rows = rows;
    req.context_pos = context_pos;
    req.repeats = std::max(3, repeats);
    req.force_round = (rows <= FLYX_MAX_ROWS) ? 1 : 0;
    req.fused = 1;
    req.bypass_cold_cpu = (expected_stage_ids.size() == 1 && expected_stage_ids[0] == "moe_merge") ? 2 : 1;
    req.probe_max_ctx = ctx_max + std::max(w_max, FLYX_MAX_ROWS) + FLYX_MAX_ROWS;

    flyx_startup_stages_result out{};
    if (api->startup_measure_stages(bm, &req, &out) != 0) {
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
      exec::BlockStageSample::Stage st;
      st.stage_id = out.stages[i].stage_id;
      if ((st.stage_id == "hc_mix" || st.stage_id == "hc_scatter") && expected_stage_ids.size() == 1) {
        st.stage_id = expected_stage_ids[0];
      }
      st.min_ms = out.stages[i].min_ms;
      st.max_ms = out.stages[i].max_ms;
      st.sample_count = out.stages[i].sample_count;
      sample.stages.push_back(std::move(st));
    }
    sample.ok = (out.ok != 0);
    if (sample.vram_skipped || !sample.ok) {
      std::fprintf(stderr, "[probe %s] kernel=%s r=%d ctx=%d err=%s\n",
                   sample.vram_skipped ? "vram_skipped" : "err", lead_scope.kernel.c_str(), rows, context_pos,
                   sample.error.c_str());
    }
    return sample;
  };

  exec::StartupMeasurementOptions opts;
  opts.repeats = 3;
  opts.budget_ms = 60000.0;
  opts.cache_dir = cache_dir;
  opts.persist_on_success = true;
  opts.cache_id.gpu_name = dev_info.name;
  opts.cache_id.mem_total = mem_info.total;
  opts.cache_id.sm_major = dev_info.sm_major;
  opts.cache_id.sm_minor = dev_info.sm_minor;
  opts.cache_id.sm_count = dev_info.sm_count;
  opts.cache_id.driver_version = "win_cuda13";
  opts.cache_id.backend_name = api->name ? api->name : "cuda";
  opts.cache_id.backend_build = build_stamp();
  opts.cache_id.model_id = std::filesystem::path(model_path).filename().string();

  // Pre-warm GPU P0 clock once before cold timing starts.
  if (ops.measure_event_overhead) (void)ops.measure_event_overhead(10);

  plan::SpeedTable cold_speed;
  exec::StartupMeasurementReport cold_rep;
  const bool cold_ok = exec::run_startup_measurement(scopes, ops, opts, &cold_speed, &cold_rep);

  std::printf("\n[COLD RUN] ok=%s wall_ms=%.2f (%.3f s) measured=%d reused=%d budget_exhausted=%s saved=%s\n",
              cold_ok ? "true" : "false", cold_rep.startup_measurement_ms,
              cold_rep.startup_measurement_ms / 1000.0, cold_rep.scopes_measured,
              cold_rep.scopes_reused_from_cache, cold_rep.budget_exhausted ? "true" : "false",
              cold_rep.saved_to_cache ? "true" : "false");
  if (!cold_rep.refusal_reason.empty()) {
    std::printf("Cold refusal_reason: %s\n", cold_rep.refusal_reason.c_str());
  }

  std::printf("\n--- Measured Series Inventory (%zu series, deduplicated summary) ---\n",
              cold_speed.measurement_series.size());
  {
    std::vector<std::string> seen_series;
    for (const auto& ms : cold_speed.measurement_series) {
      if (ms.varies == plan::MeasurementSeries::Varies::bytes) {
        std::printf("PCIe series: dev=%s mem=%s pts=%zu", plan::device_name(ms.device),
                    ms.host_memory_class == plan::HostMemoryClass::pinned ? "pinned" : "pageable",
                    ms.points.size());
        for (const auto& p : ms.points) {
          const double gbps = (p.max_ms > 0) ? (p.bytes / (p.max_ms * 1e6)) : 0.0;
          std::printf(" [%.2f MiB: %.4f..%.4f ms (%.2f GB/s)]", p.bytes / (1024.0 * 1024.0), p.min_ms, p.max_ms,
                      gbps);
        }
        std::printf("\n");
      } else {
        char skey[256];
        std::snprintf(skey, sizeof(skey), "%s|%d|%d|%d|%d|%d|%d|%d", ms.kernel.c_str(), int(ms.device),
                      int(ms.precision), ms.dims.hidden, ms.dims.n_heads, ms.dims.sliding_window,
                      ms.dims.n_experts, int(ms.varies) * 100000 + ms.fixed_rows);
        if (std::find(seen_series.begin(), seen_series.end(), skey) != seen_series.end()) continue;
        seen_series.emplace_back(skey);
        int alias_count = 0;
        for (const auto& o : cold_speed.measurement_series) {
          char okey[256];
          std::snprintf(okey, sizeof(okey), "%s|%d|%d|%d|%d|%d|%d|%d", o.kernel.c_str(), int(o.device),
                        int(o.precision), o.dims.hidden, o.dims.n_heads, o.dims.sliding_window,
                        o.dims.n_experts, int(o.varies) * 100000 + o.fixed_rows);
          if (std::string(skey) == okey) ++alias_count;
        }
        std::printf("Kernel series: kernel=%s dev=%s dt=%s dims(h=%d,nh=%d,win=%d,exp=%d) axis=%s fixed_r=%d "
                    "aliases=%d pts=%zu:",
                    ms.kernel.c_str(), plan::device_name(ms.device), plan::dtype_name(ms.precision).c_str(),
                    ms.dims.hidden, ms.dims.n_heads, ms.dims.sliding_window, ms.dims.n_experts,
                    ms.varies == plan::MeasurementSeries::Varies::context_length ? "ctx" : "rows", ms.fixed_rows,
                    alias_count, ms.points.size());
        for (const auto& p : ms.points) {
          std::printf(" (%d@c%d: %.3f..%.3fms)", p.rows, p.context_pos, p.min_ms, p.max_ms);
        }
        std::printf("\n");
      }
    }
  }
  if (!can_residency || cold_speed.residency_series.empty()) {
    std::printf("Residency series: N/A (%s)\n", can_residency ? "none" : "dense / non-mapped model");
  } else {
    for (const auto& rs : cold_speed.residency_series) {
      std::printf("Residency %s:", rs.direction == plan::ResidencySeries::Direction::shrink ? "shrink" : "grow");
      for (const auto& p : rs.points) {
        const double gbps = (p.max_ms > 0) ? (p.bytes / (p.max_ms * 1e6)) : 0.0;
        std::printf(" [%.2f MiB: %.3f..%.3f ms (%.2f GB/s)]", p.bytes / (1024.0 * 1024.0), p.min_ms, p.max_ms,
                    gbps);
      }
      std::printf("\n");
    }
  }
  if (plan::is_measured_fixed_cost(cold_speed.graph_capture_ms)) {
    std::printf("graph_capture_ms: %.4f ms (samples=%d)\n", cold_speed.graph_capture_ms.value,
                cold_speed.graph_capture_ms.sample_count);
  }
  std::printf("event_overhead_ms: %.5f ms | stage_sum_checks: %zu\n", cold_rep.event_overhead_ms,
              cold_rep.stage_sum_checks.size());
  if (!cold_rep.stage_sum_checks.empty()) {
    double worst_diff = 0.0;
    for (const auto& sc : cold_rep.stage_sum_checks) {
      worst_diff = std::max(worst_diff, sc.max_sum_diff_ms);
    }
    std::printf("Block sum check: %zu blocks checked, worst |sum(stages) - block| = %.5f ms (all %s)\n",
                cold_rep.stage_sum_checks.size(), worst_diff, cold_ok ? "PASSED" : "check log");
  }

  if (!cold_rep.branch_points.empty()) {
    std::printf("\n--- Section 5 Branch Points (%zu edges) ---\n", cold_rep.branch_points.size());
    for (const auto& bp : cold_rep.branch_points) {
      if (bp.capacity_bytes > 0) {
        std::printf("  EDGE scope=%s kind=%s axis=%s>=%d cap=%.2fMiB lo=%.2fMiB hi=%.2fMiB split=%s\n",
                    bp.scope.c_str(), bp.kind.c_str(), bp.axis.c_str(), bp.threshold,
                    double(bp.capacity_bytes) / (1024.0 * 1024.0), double(bp.lo_bytes) / (1024.0 * 1024.0),
                    double(bp.hi_bytes) / (1024.0 * 1024.0), bp.scope_split ? "yes" : "no");
      } else {
        std::printf("  EDGE scope=%s kind=%s axis=%s>=%d split=%s\n", bp.scope.c_str(), bp.kind.c_str(),
                    bp.axis.c_str(), bp.threshold, bp.scope_split ? "yes" : "no");
      }
    }
  }

  if (sw.moe_prefill_min_rows > 0) {
    std::printf("\n--- MoE Decode vs Prefill Switch (expert_prefill_min=%d, Section 11b Rule 6) ---\n",
                sw.moe_prefill_min_rows);
    for (const auto& ms : cold_speed.measurement_series) {
      if (ms.kernel != "cuda_moe_gpu_decode" && ms.kernel != "cuda_moe_gpu_prefill") continue;
      std::printf("  %s (exp=%d):", ms.kernel.c_str(), ms.dims.n_experts);
      for (const auto& p : ms.points) {
        const double per_row = p.rows > 0 ? (p.max_ms / double(p.rows)) : 0.0;
        std::printf(" [r=%d: %.4f..%.4f ms (%.4f ms/tok)]", p.rows, p.min_ms, p.max_ms, per_row);
      }
      std::printf("\n");
    }
  }

  std::printf("\n--- Physics Rule Violations (%zu contradictions, %zu diffs) ---\n",
              cold_rep.contradictions.size(), cold_rep.measured_time_diffs.size());
  if (cold_rep.contradictions.empty()) {
    std::printf("0 physics violations\n");
  } else {
    const auto idx = plan::build_measurement_series_index(cold_speed);
    std::vector<std::string> seen_viol;
    for (const auto& ls : idx) {
      for (const auto& c : ls.contradictions) {
        const bool rule_a = (c.hi.max_ms < c.lo.max_ms);
        char line_buf[512];
        std::snprintf(line_buf, sizeof(line_buf),
                      "VIOLATION scope=%s axis=%s %s: lo(r=%d,ctx=%d,w=%.4g,min=%.4f,max=%.4f) -> "
                      "hi(r=%d,ctx=%d,w=%.4g,min=%.4f,max=%.4f) ratio=%.4f",
                      ls.kernel.c_str(),
                      ls.varies == plan::MeasurementSeries::Varies::bytes ? "bytes"
                      : ls.varies == plan::MeasurementSeries::Varies::context_length ? "ctx" : "rows",
                      rule_a ? "Rule(a)" : "Rule(b)", c.lo.rows, c.lo.context_pos, c.lo.work, c.lo.min_ms,
                      c.lo.max_ms, c.hi.rows, c.hi.context_pos, c.hi.work, c.hi.min_ms, c.hi.max_ms, c.ratio);
        if (std::find(seen_viol.begin(), seen_viol.end(), line_buf) != seen_viol.end()) continue;
        seen_viol.emplace_back(line_buf);
        std::printf("%s\n", line_buf);
      }
    }
  }

  std::printf("\n--- Unmeasured / VRAM-Skipped Scopes (%zu missing, %zu vram_skipped) ---\n",
              cold_rep.missing_scopes.size(), cold_rep.scopes_skipped_for_vram.size());
  if (cold_rep.missing_scopes.empty() && cold_rep.scopes_skipped_for_vram.empty()) {
    std::printf("0 unmeasured scopes\n");
  } else {
    for (const auto& s : cold_rep.missing_scopes) std::printf("MISSING: %s\n", s.c_str());
    for (const auto& v : cold_rep.scopes_skipped_for_vram) std::printf("VRAM_SKIPPED: %s\n", v.c_str());
  }

  // Warm persisted cache reload check:
  plan::SpeedTable warm_speed;
  exec::StartupMeasurementReport warm_rep;
  const bool warm_ok = exec::run_startup_measurement(scopes, ops, opts, &warm_speed, &warm_rep);
  std::printf("\n[WARM RELOAD] ok=%s wall_ms=%.3f loaded_from_cache=%s reused=%d measured=%d\n",
              warm_ok ? "true" : "false", warm_rep.startup_measurement_ms,
              warm_rep.loaded_from_cache ? "true" : "false", warm_rep.scopes_reused_from_cache,
              warm_rep.scopes_measured);
  if (!warm_rep.refusal_reason.empty()) {
    std::printf("Warm refusal_reason: %s\n", warm_rep.refusal_reason.c_str());
  }
  std::fflush(stdout);
  std::fflush(stderr);
  return 0;
}
