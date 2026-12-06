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
      {"attn_cpu", "cpu_attn"},
      {"attn_merge", "cuda_attn_merge"},
      {"attn_o", "cuda_attn_o"},
      {"gdn_qkv", "cuda_gdn_qkv"},
      {"gdn_conv", "cuda_gdn_conv"},
      {"gdn_recur", "cuda_gdn_recur"},
      {"gdn_o", "cuda_gdn_o"},
      {"ffn", "cuda_ffn"},
      {"moe_router", "cuda_moe_router"},
      {"moe_cpu", "cpu_moe"},
      {"moe_gpu", "cuda_moe_gpu"},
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
  exec::ScopesToMeasure scopes = exec::collect_scopes_to_measure(
      baked, candidates, layer_work_fn, w_max, ctx_max, dtypes, t_sizes, r_sizes,
      /*measure_graph_capture=*/true);

  std::printf("Collected deduplicated ScopesToMeasure: kernels=%zu rows=%zu (w_max=%d) ctx_pts=%zu transfers=%zu "
              "residency_shrink=%zu residency_grow=%zu\n",
              scopes.kernels.size(), scopes.rows.size(), scopes.w_max, scopes.context_points.size(),
              scopes.transfers.size(), scopes.residency_shrink_bytes.size(), scopes.residency_grow_bytes.size());
  std::fflush(stdout);

  // Wire real GPU + CPU hardware probe callbacks on the ALREADY-OPENED backend model (`bm`),
  // reusing one sequence sized safely within free VRAM and caching one lowered plan per
  // representative block (at shared_row_buffers width so m->prefill_rows never thrash-reallocates).
  struct ProbeSeqCache {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* bm = nullptr;
    flyx_seq* seq = nullptr;
    int cap = 0;
    int pos = 0;
    int checkpoint_pos = -1;
    ~ProbeSeqCache() {
      if (seq && api && api->seq_free) api->seq_free(seq);
    }
  } pseq{api, bm};

  struct ProbePlanEntry {
    int rep_block = -1;
    int max_rows = 0;
    bool temporary = false;
    flyx_plan* plan = nullptr;
  };
  struct ProbePlanCache {
    const flyx_backend_api* api = nullptr;
    std::vector<ProbePlanEntry> entries;
    ~ProbePlanCache() {
      for (auto& e : entries) {
        if (e.plan && api && api->plan_free) api->plan_free(e.plan);
      }
    }
  } pplans{api};

  auto ensure_plan = [&](int rep_block, int rows, std::string* err_out) -> flyx_plan* {
    const bool need_loan = (rows > baked.shared_row_buffers);
    const int plan_rows = need_loan ? rows : baked.shared_row_buffers;
    for (const auto& e : pplans.entries) {
      if (e.rep_block == rep_block && e.temporary == need_loan && e.max_rows >= rows) return e.plan;
    }
    std::vector<flyx_node> nodes;
    if (minfo.max_bank > 0) nodes.push_back({FLYX_NODE_RES_RESET, -1, minfo.max_bank, 0});
    if (minfo.embed_block >= 0) nodes.push_back({FLYX_NODE_RUN, minfo.embed_block, 0, 0});
    if (model.desc().blocks[rep_block].kind == FLYX_BLOCK_HC) {
      if (minfo.hc_expand_block >= 0) nodes.push_back({FLYX_NODE_RUN, minfo.hc_expand_block, 0, 0});
      if (model.desc().blocks[rep_block].hc.phase == FLYX_HC_SCATTER && minfo.hc_mix_block >= 0) {
        nodes.push_back({FLYX_NODE_RUN, minfo.hc_mix_block, 0, 0});
      }
    }
    nodes.push_back({FLYX_NODE_RUN, rep_block, 0, 0});
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.max_rows = plan_rows;
    prog.n_nodes = static_cast<int32_t>(nodes.size());
    prog.nodes = nodes.data();
    prog.temporary = need_loan ? 1 : 0;
    flyx_plan* plan = nullptr;
    if (api->lower(bm, &prog, &plan) != 0 || !plan) {
      if (err_out) *err_out = api->last_error ? api->last_error() : "lower failed";
      return nullptr;
    }
    pplans.entries.push_back({rep_block, plan_rows, need_loan, plan});
    return plan;
  };

  auto ensure_probe_seq = [&](int min_ctx, bool want_full_ctx_cap, uint64_t free_vram_bytes,
                              std::string* err_out) -> bool {
    const int full_ctx_cap = ctx_max + w_max * 2 + FLYX_MAX_ROWS;
    const int target_cap = want_full_ctx_cap
                               ? std::max(min_ctx, full_ctx_cap)
                               : std::max(min_ctx, baked.shared_row_buffers + FLYX_MAX_ROWS);
    if (pseq.seq && pseq.cap >= min_ctx) return true;
    const int usable_before = pseq.cap;
    (void)usable_before;
    if (pseq.seq) {
      api->seq_free(pseq.seq);
      pseq.seq = nullptr;
      pseq.cap = 0;
      pseq.pos = 0;
      pseq.checkpoint_pos = -1;
      if (api->memory) {
        flyx_memory_info dm{};
        if (api->memory(bm, &dm) == 0 && dm.free > 0) free_vram_bytes = dm.free;
      }
    }
    const uint64_t headroom_limit =
        (free_vram_bytes > (256ull << 20)) ? (free_vram_bytes - (256ull << 20)) : (free_vram_bytes / 2);
    flyx_seq_layout probe_lay{};
    probe_lay.max_ctx = target_cap;
    probe_lay.device_positions =
        snap.seq_layout ? std::min(target_cap, snap.seq_layout->device_positions) : target_cap;
    probe_lay.strata_from = snap.seq_layout ? snap.seq_layout->strata_from : 0;
    probe_lay.method = FLYX_KV_AUTO;
    if (api->seq_size) {
      flyx_seq_size sz{};
      if (api->seq_size(bm, &probe_lay, &sz) == 0 && sz.device > headroom_limit) {
        // Reduce device KV positions first while preserving >= 256 MiB WDDM headroom.
        probe_lay.device_positions = 0;
        if (api->seq_size(bm, &probe_lay, &sz) == 0 && sz.device > headroom_limit) {
          probe_lay.max_ctx = std::max(min_ctx, ctx_max + FLYX_MAX_ROWS);
          if (api->seq_size(bm, &probe_lay, &sz) == 0 && sz.device > headroom_limit) {
            probe_lay.max_ctx = min_ctx;
            if (api->seq_size(bm, &probe_lay, &sz) == 0 && sz.device > free_vram_bytes) {
              if (err_out) *err_out = "probe sequence exceeds free VRAM";
              return false;
            }
          }
        }
      }
    }
    if (api->seq_new_in) {
      if (api->seq_new_in(bm, &probe_lay, &pseq.seq) != 0 || !pseq.seq) {
        if (probe_lay.max_ctx > min_ctx) {
          probe_lay.max_ctx = min_ctx;
          probe_lay.device_positions = 0;
          if (api->seq_new_in(bm, &probe_lay, &pseq.seq) != 0 || !pseq.seq) {
            if (err_out) *err_out = api->last_error ? api->last_error() : "seq_new_in failed";
            return false;
          }
        } else {
          if (err_out) *err_out = api->last_error ? api->last_error() : "seq_new_in failed";
          return false;
        }
      }
    } else if (api->seq_new(bm, probe_lay.max_ctx, &pseq.seq) != 0 || !pseq.seq) {
      if (err_out) *err_out = api->last_error ? api->last_error() : "seq_new failed";
      return false;
    }
    pseq.cap = probe_lay.max_ctx;
    if (api->rewind) {
      api->rewind(pseq.seq, 0, 0);
      while (api->ready(pseq.seq) == 0) {}
    }
    pseq.pos = 0;
    pseq.checkpoint_pos = -1;
    return true;
  };

  exec::StartupProbeOps ops = exec::make_backend_startup_probe_ops(api, bm, gpu_experts);
  ops.measure_kernel = [&](const plan::KernelScope& scope, int rows, int context_pos, int repeats,
                           uint64_t free_vram_bytes) -> exec::ProbePointResult {
    exec::ProbePointResult r;
    const int n = std::max(3, repeats);
    if (scope.device == interfaces::WorkStage::Device::cpu) {
      const int n_thr = std::max(1, scope.cpu_threads);
      const size_t per_row_elems = std::max<size_t>(
          2048u, static_cast<size_t>(std::max(1, scope.dims.hidden)) *
                     static_cast<size_t>(std::max(1, scope.dims.top_k)) / static_cast<size_t>(n_thr));
      constexpr int kSubIters = 16;
      std::vector<float> a(per_row_elems, 1.001f), b(per_row_elems, 0.999f);
      volatile float sink = 0.0f;
      // One warmup pass before measuring repeats.
      {
        float acc = 0.0f;
        for (size_t k = 0; k < per_row_elems; ++k) acc += a[k] * b[k];
        sink = acc;
      }
      double min_ms = 1e9, max_ms = 0.0;
      for (int rep = 0; rep < n; ++rep) {
        const double t0 = os::now_ms();
        float acc = 0.0f;
        const int work_reps = rows * kSubIters;
        for (int wi = 0; wi < work_reps; ++wi) {
          for (size_t k = 0; k < per_row_elems; ++k) acc += a[k] * b[k];
        }
        sink = acc;
        const double dt = std::max(1e-4, (os::now_ms() - t0) / double(kSubIters));
        min_ms = std::min(min_ms, dt);
        max_ms = std::max(max_ms, dt);
      }
      (void)sink;
      r.ok = true;
      r.min_ms = min_ms;
      r.max_ms = max_ms;
      r.sample_count = n;
      return r;
    }

    const int rep_block = find_rep_block(model, minfo, scope);
    if (rep_block < 0) {
      r.error = "no representative block found";
      return r;
    }

    const int needed_ctx = context_pos + rows + FLYX_MAX_ROWS;
    std::string seq_err;
    if (!ensure_probe_seq(needed_ctx, /*want_full_ctx_cap=*/context_pos > 0, free_vram_bytes, &seq_err)) {
      r.vram_skipped = true;
      r.error = std::move(seq_err);
      std::fprintf(stderr, "[probe vram_skipped] kernel=%s r=%d ctx=%d phase=seq err=%s\n", scope.kernel.c_str(),
                   rows, context_pos, r.error.c_str());
      return r;
    }

    std::string lower_err;
    flyx_plan* plan = ensure_plan(rep_block, rows, &lower_err);
    if (!plan) {
      r.vram_skipped = true;
      r.error = std::move(lower_err);
      std::fprintf(stderr, "[probe vram_skipped] kernel=%s r=%d ctx=%d phase=lower err=%s\n", scope.kernel.c_str(),
                   rows, context_pos, r.error.c_str());
      return r;
    }

    const int plan_chunk = (rows > baked.shared_row_buffers) ? rows : baked.shared_row_buffers;
    std::vector<int32_t> tokens(size_t(std::max(plan_chunk, 512)), 1);
    auto drain = [&]() {
      if (api->ready) {
        while (api->ready(pseq.seq) == 0) {}
      }
    };
    auto reset_to_zero = [&]() {
      if (api->rewind) {
        api->rewind(pseq.seq, 0, 0);
        drain();
      }
      pseq.pos = 0;
    };

    if (context_pos == 0) {
      reset_to_zero();
    } else {
      if (pseq.pos > context_pos) {
        if (pseq.checkpoint_pos == context_pos && api->restore && api->restore(pseq.seq, 0, 0) >= 0) {
          drain();
          pseq.pos = context_pos;
        } else {
          reset_to_zero();
        }
      }
      while (pseq.pos < context_pos) {
        const int step = std::min(context_pos - pseq.pos, plan_chunk);
        if (api->prefill(plan, pseq.seq, tokens.data(), step, nullptr) != 0) break;
        drain();
        pseq.pos += step;
      }
      if (pseq.pos == context_pos && pseq.checkpoint_pos != context_pos && api->checkpoint) {
        if (api->checkpoint(pseq.seq, 0) >= 0) {
          pseq.checkpoint_pos = context_pos;
        } else {
          pseq.checkpoint_pos = -1;
        }
      }
    }

    auto reset_for_pass = [&]() {
      if (context_pos == 0) {
        reset_to_zero();
        return;
      }
      if (pseq.checkpoint_pos == context_pos && api->restore && api->restore(pseq.seq, 0, 0) >= 0) {
        drain();
        pseq.pos = context_pos;
        return;
      }
      // If advancing rows would exceed pseq.cap, rewind cleanly back to context_pos.
      if (pseq.pos + rows + FLYX_MAX_ROWS > pseq.cap) {
        reset_to_zero();
        while (pseq.pos < context_pos) {
          const int step = std::min(context_pos - pseq.pos, plan_chunk);
          if (api->prefill(plan, pseq.seq, tokens.data(), step, nullptr) != 0) break;
          drain();
          pseq.pos += step;
        }
      }
    };

    // Warmups (keep GPU P0 clocks warm and stabilize instruction/cache state) before timing.
    const int n_warm = (rows <= 32) ? 4 : 2;
    for (int w = 0; w < n_warm; ++w) {
      reset_for_pass();
      if (api->prefill(plan, pseq.seq, tokens.data(), rows, nullptr) != 0) {
        r.vram_skipped = true;
        r.error = api->last_error ? api->last_error() : "warmup prefill failed";
        std::fprintf(stderr, "[probe vram_skipped] kernel=%s r=%d ctx=%d phase=warmup pos=%d cap=%d err=%s\n",
                     scope.kernel.c_str(), rows, context_pos, pseq.pos, pseq.cap, r.error.c_str());
        return r;
      }
      drain();
      pseq.pos += rows;
    }

    double min_ms = 1e9, max_ms = 0.0;
    for (int rep = 0; rep < n; ++rep) {
      reset_for_pass();
      const double t0 = os::now_ms();
      if (api->prefill(plan, pseq.seq, tokens.data(), rows, nullptr) != 0) {
        r.error = api->last_error ? api->last_error() : "prefill failed";
        std::fprintf(stderr, "[probe err] kernel=%s r=%d ctx=%d phase=timed pos=%d cap=%d err=%s\n",
                     scope.kernel.c_str(), rows, context_pos, pseq.pos, pseq.cap, r.error.c_str());
        return r;
      }
      drain();
      const double dt = std::max(1e-4, os::now_ms() - t0);
      pseq.pos += rows;
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
      ++r.sample_count;
    }
    r.ok = (r.sample_count >= n);
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    return r;
  };

  ops.measure_graph_capture = [&](int repeats) -> exec::ProbePointResult {
    exec::ProbePointResult r;
    const int n = std::max(3, repeats);
    if (!api->launch || !api->ready || minfo.embed_block < 0) {
      r.error = "graph capture probe missing";
      return r;
    }
    if (!pseq.seq) {
      if (api->seq_new(bm, 1024, &pseq.seq) != 0 || !pseq.seq) {
        r.error = "graph capture probe seq_new failed";
        return r;
      }
      pseq.cap = 1024;
    }
    std::vector<flyx_node> nodes;
    if (minfo.max_bank > 0) nodes.push_back({FLYX_NODE_RES_RESET, -1, minfo.max_bank, 0});
    nodes.push_back({FLYX_NODE_RUN, minfo.embed_block, 0, 0});
    if (!minfo.layers.empty()) {
      nodes.push_back({FLYX_NODE_RUN, minfo.layers[0].mixer_block, 0, 0});
      nodes.push_back({FLYX_NODE_RUN, minfo.layers[0].ffn_block, 0, 0});
    }
    nodes.push_back({FLYX_NODE_ACCEPT, -1, 0, 0});
    flyx_program prog{};
    prog.phase = FLYX_PHASE_ROUND;
    prog.width = 0;
    prog.max_rows = 1;
    prog.n_nodes = static_cast<int32_t>(nodes.size());
    prog.nodes = nodes.data();
    flyx_plan* plan = nullptr;
    if (api->lower(bm, &prog, &plan) != 0 || !plan) {
      r.error = api->last_error ? api->last_error() : "graph capture lower failed";
      return r;
    }
    struct Guard {
      const flyx_backend_api* api;
      flyx_plan* plan;
      ~Guard() {
        if (plan && api && api->plan_free) api->plan_free(plan);
      }
    } pg{api, plan};

    double min_ms = 1e9, max_ms = 0.0;
    flyx_gen_params gp{};
    gp.temperature = 0.0f;
    for (int i = 0; i < n; ++i) {
      if (api->rewind) {
        api->rewind(pseq.seq, 0, 0);
        while (api->ready(pseq.seq) == 0) {}
      }
      uint64_t cap_before = 0;
      if (api->graph_stats) {
        flyx_graph_stats gs{};
        if (api->graph_stats(pseq.seq, &gs) == 0) cap_before = gs.captured;
      }
      const double t0 = os::now_ms();
      if (api->launch(plan, pseq.seq, &gp) != 0) break;
      if (api->ready) {
        while (api->ready(pseq.seq) == 0) {}
      }
      const double cap_dt = std::max(1e-4, os::now_ms() - t0);
      (void)cap_before;
      min_ms = std::min(min_ms, cap_dt);
      max_ms = std::max(max_ms, cap_dt);
      ++r.sample_count;
    }
    if (api->rewind) {
      api->rewind(pseq.seq, 0, 0);
      while (api->ready(pseq.seq) == 0) {}
    }
    pseq.pos = 0;
    pseq.checkpoint_pos = -1;
    if (r.sample_count >= n) {
      r.ok = true;
      r.min_ms = min_ms;
      r.max_ms = max_ms;
    }
    return r;
  };

  exec::StartupMeasurementOptions opts;
  opts.repeats = 3;
  opts.budget_ms = 9000.0;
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
  if (!scopes.kernels.empty() && ops.measure_kernel) {
    const uint64_t fv = ops.query_free_vram ? ops.query_free_vram() : 0;
    (void)ops.measure_kernel(scopes.kernels.front().scope, std::min(32, w_max), 0, 3, fv);
  }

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
  std::printf("event_overhead_ms: %.5f ms\n", cold_rep.event_overhead_ms);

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
