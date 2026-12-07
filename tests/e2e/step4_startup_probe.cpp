// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 standalone real-GPU startup measurement driver (cold + warm cache,
// series inventory, physics Rule (a)/(b) audit, and CandidateSource scope check).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/plan_runtime.h"
#include "core/exec/plan_shadow.h"
#include "core/exec/post_open_quotes.h"
#include "core/exec/startup_measurement.h"
#include "core/exec/step4_plan_trace.h"
#include "core/interfaces/layer_work.h"
#include "core/os/os.h"
#include "core/plan/baked_state.h"
#include "core/plan/candidate_source.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/memory_table.h"
#include "core/plan/move_cost.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_prices.h"
#include "models/layer_work.h"
#include "core/plan/price.h"
#include "core/plan/series_bound.h"
#include "core/plan/speed_table.h"
#include "core/plan/time_source.h"
#include "core/session/session.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "nlohmann/json.hpp"

// Lightweight thread-local allocation counter used strictly around PickScratch
// lookup microbenchmarks in --dryrun to prove 0 heap allocations on lookup.
namespace {
thread_local bool g_track_allocs = false;
thread_local uint64_t g_alloc_count = 0;
}  // namespace

void* operator new(std::size_t sz) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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
      {"moe_gpu_act", "cuda_moe_gpu_act"},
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
  if (k.rfind("cuda_hc_mix", 0) == 0 && info.hc_mix_block >= 0) return info.hc_mix_block;
  if (k.rfind("cuda_hc_scatter", 0) == 0 && info.hc_scatter_block >= 0) return info.hc_scatter_block;
  if (k.rfind("cuda_ple", 0) == 0 && info.ple_block >= 0) return info.ple_block;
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
          desc.blocks[l.mixer_block].attn.window == d.sliding_window &&
          (desc.blocks[l.mixer_block].attn.has_indexer != 0) == (d.qsa_keep > 0)) {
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
  return "step4_r5_v1";
}

double percentile_sorted(const std::vector<double>& sorted, double pct) {
  if (sorted.empty()) return 0.0;
  const double pos = (pct / 100.0) * double(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double frac = pos - double(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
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

double layer_dense_bytes(const interfaces::LayerDims& d) {
  double s = 0.0;
  for (double v : {d.attn_qkv_bytes, d.attn_o_bytes, d.attn_index_bytes, d.dense_ffn_bytes, d.moe_router_bytes,
                   d.moe_shared_bytes, d.gdn_proj_bytes, d.gdn_conv_bytes, d.gdn_out_bytes, d.hc_mix_bytes}) {
    if (v > 0.0) s += v;
  }
  return s;
}

nlohmann::json opt_double_json(const std::optional<double>& v) {
  return v ? nlohmann::json(*v) : nlohmann::json(nullptr);
}

nlohmann::json overlay_to_json(const plan::LayerTrafficOverlay& o) {
  return {
      {"layer", o.layer},
      {"write_kv_to_host", o.write_kv_to_host},
      {"weight_on_disk", o.weight_on_disk},
      {"weight_pageable_host", o.weight_pageable_host},
      {"weight_upload_bytes", o.weight_upload_bytes},
      {"host_staging_bytes", opt_double_json(o.host_staging_bytes)},
      {"disk_read_bytes", opt_double_json(o.disk_read_bytes)},
      {"has_host_kv_copy", o.has_host_kv_copy},
      {"host_kv_copy_bytes_per_pos", o.host_kv_copy_bytes_per_pos},
  };
}

std::vector<double> compute_dryrun_hosted_copy_widths(const ShadowSnapshot& snap, const flyx_model_desc& desc,
                                                     const flyx_seq_layout& layout, int copies) {
  int n_layers = 0;
  std::vector<int> state_layer(size_t(std::max(0, desc.n_states)), -1);
  std::vector<bool> indexed(size_t(std::max(0, desc.n_states)), false);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& blk = desc.blocks[i];
    if (blk.kind == FLYX_BLOCK_ATTN) {
      if (blk.attn.kv >= 0 && blk.attn.kv < desc.n_states) {
        state_layer[size_t(blk.attn.kv)] = n_layers;
        if (blk.attn.has_indexer) indexed[size_t(blk.attn.kv)] = true;
      }
      ++n_layers;
    } else if (blk.kind == FLYX_BLOCK_REL_ATTN) {
      if (blk.rel_attn.kv >= 0 && blk.rel_attn.kv < desc.n_states) {
        state_layer[size_t(blk.rel_attn.kv)] = n_layers;
      }
      ++n_layers;
    } else if (blk.kind == FLYX_BLOCK_GDN) {
      ++n_layers;
    }
  }
  if (n_layers <= 0) return {};
  const int hosted = (layout.method == FLYX_KV_READ_ALL) ? 0 : std::max(0, std::min(layout.copy_host, copies));
  if (!snap.layer_host_kv_copy_bytes_per_pos.empty()) {
    if (hosted <= 0) return std::vector<double>(snap.layer_host_kv_copy_bytes_per_pos.size(), 0.0);
    return snap.layer_host_kv_copy_bytes_per_pos;
  }
  std::vector<double> out(size_t(n_layers), 0.0);
  if (hosted <= 0) return out;
  std::vector<int> tiered_states;
  for (int i = 0; i < desc.n_states; ++i) {
    const flyx_state& st = desc.states[i];
    if (st.kind == FLYX_STATE_KV && kv_storage::tier_candidate(st.layers, st.draft, st.window, indexed[size_t(i)])) {
      tiered_states.push_back(i);
    }
  }
  const int n_tiered = int(tiered_states.size());
  if (n_tiered <= 0) return out;
  const int bits = layout.method_arg ? layout.method_arg : 2;
  for (int ci = 0; ci < n_tiered; ++ci) {
    if (!kv_storage::hosted_copy_at(ci, n_tiered, hosted)) continue;
    const int si = tiered_states[size_t(ci)];
    const int l = state_layer[size_t(si)];
    if (l < 0 || l >= n_layers) continue;
    const flyx_state& st = desc.states[si];
    const int words = kv_storage::hosted_copy_words(plan::copy_words(st.head_dim, bits), st.head_dim, bits,
                                                    snap.compact_hosted_copies);
    out[size_t(l)] = double(2 * uint64_t(st.n_kv) * (uint64_t(words) * sizeof(uint32_t) + 2 * sizeof(uint16_t)));
  }
  return out;
}

// Helper building live dry-run MemoryTable + issuing shared post-open stay+loan quotes
// via exec::issue_post_open_quotes against true live free VRAM (mem_info.free).
std::shared_ptr<plan::MemoryTable> make_dryrun_memory_table(
    const Engine& engine, const ExtractedModelInfo& minfo, const plan::BakedState& baked,
    const std::vector<interfaces::LayerDims>& layer_dims, int gpu_layers, int r0_experts, int w_max,
    int max_experts_any, int max_kv_positions, uint64_t host_ram_budget, int buffer_count,
    const flyx_memory_info& mem_info, const std::vector<int>& legal_widths,
    const std::vector<interfaces::ColdExpertPath>& cold_paths,
    const std::vector<interfaces::PrefillOrder>& orders,
    interfaces::PrefillOrder obs_order, interfaces::ColdExpertPath obs_cold) {
  const auto* api = engine.api();
  flyx_bmodel* bm = const_cast<flyx_bmodel*>(engine.bmodel());
  const auto& model = engine.model();
  const auto& snap = engine.shadow_snapshot();
  const flyx_model_desc& desc = model.desc();
  const int n_layers = int(minfo.layers.size());

  std::vector<plan::MemoryEntry> entries;
  std::vector<int> layer_expert_counts;
  layer_expert_counts.reserve(size_t(n_layers));
  uint64_t single_exp_bytes_avg = 0;
  int n_moe_layers = 0;
  for (int l = 0; l < n_layers; ++l) {
    const auto& d = layer_dims[size_t(l)];
    layer_expert_counts.push_back(d.n_experts);
    const uint64_t db = uint64_t(std::max(0.0, layer_dense_bytes(d)));
    {
      plan::MemoryEntry me;
      me.layer = l;
      me.location = (l < gpu_layers) ? plan::MemoryLocation::gpu : plan::MemoryLocation::pinned_ram;
      me.bytes = std::max<uint64_t>(1, db);
      me.kind = plan::MemoryEntry::Kind::whole_layer;
      entries.push_back(me);
    }
    if (d.n_experts > 0) {
      ++n_moe_layers;
      const uint64_t eb = d.moe_expert_one_bytes > 0 ? uint64_t(d.moe_expert_one_bytes) : 1;
      single_exp_bytes_avg += eb;
      const int layer_r0 =
          (l < int(baked.residency.size())) ? baked.residency[size_t(l)].resident_experts : r0_experts;
      for (int e = 0; e < d.n_experts; ++e) {
        plan::MemoryEntry me;
        me.layer = l;
        me.expert = e;
        me.location = (l < gpu_layers && e < layer_r0) ? plan::MemoryLocation::gpu : plan::MemoryLocation::pinned_ram;
        me.bytes = eb;
        me.kind = plan::MemoryEntry::Kind::moe_expert;
        me.path = obs_cold;
        entries.push_back(me);
      }
    }
    if (minfo.layers[size_t(l)].kv_bytes_per_pos > 0) {
      plan::MemoryEntry kv;
      kv.layer = l;
      kv.location = plan::MemoryLocation::gpu;
      kv.bytes = uint64_t(minfo.layers[size_t(l)].kv_bytes_per_pos * double(max_kv_positions));
      kv.kind = plan::MemoryEntry::Kind::kv_part;
      kv.borrowable = false;
      entries.push_back(kv);
    }
  }
  if (n_moe_layers > 0) single_exp_bytes_avg /= uint64_t(n_moe_layers);

  const uint64_t total_ram = std::max<uint64_t>(host_ram_budget, 128ull << 30);

  auto fill_open_opts = [&model, max_kv_positions, total_ram](const plan::QuoteRequest& req,
                                                             std::string& opt_str) -> flyx_open_options {
    flyx_open_options oo{};
    oo.max_ctx = max_kv_positions;
    oo.gpu_layers_plus_one = flyx_encode_cap(req.gpu_layers);
    oo.gpu_experts_plus_one = flyx_encode_cap(req.gpu_experts_per_layer);
    oo.kv_fp8 = model.kv_fp8_by_default() ? 1 : 0;
    oo.ple_host_room = total_ram / 2;
    switch (req.cold_path) {
      case interfaces::ColdExpertPath::cpu: opt_str = "expert_path=cpu"; break;
      case interfaces::ColdExpertPath::gpu_reads_ram: opt_str = "expert_path=mapped,expert_hybrid=0"; break;
      case interfaces::ColdExpertPath::gpu_and_cpu: opt_str = "expert_path=mapped,expert_hybrid=1"; break;
    }
    oo.options = opt_str.c_str();
    return oo;
  };

  // True live free VRAM from device/backend after model load (never free + weights).
  plan::MemoryTable::AvailableMemory live_am;
  live_am.free_vram = mem_info.free;
  live_am.free_vram_known = true;
  live_am.device_total = mem_info.total;
  live_am.pinned_host_budget = total_ram / 2;
  live_am.pageable_host_budget = total_ram;
  live_am.total_host_budget = total_ram;
  live_am.disk_staging_budget = 16ull << 30;
  live_am.resource_version = 1;

  std::vector<int> exp_grid = {0};
  if (max_experts_any > 0) {
    exp_grid = {0, r0_experts / 4, r0_experts / 2, (3 * r0_experts) / 4, r0_experts};
    // Fine 1-expert steps in [3*r0/4, r0) when only 1 order & 1 cold_path are offered
    // so wide-width loan thresholds (e.g. 177 -> 149 at w=4096) resolve to the exact max fitting e.
    if (orders.size() == 1 && cold_paths.size() == 1 && r0_experts > 0) {
      for (int e = (3 * r0_experts) / 4; e < r0_experts; ++e) {
        exp_grid.push_back(e);
      }
    }
    std::sort(exp_grid.begin(), exp_grid.end());
    exp_grid.erase(std::unique(exp_grid.begin(), exp_grid.end()), exp_grid.end());
  }
  std::vector<int> all_widths = legal_widths;
  if (baked.shared_row_buffers > 0) all_widths.push_back(baked.shared_row_buffers);
  for (int fw = 1; fw <= FLYX_MAX_ROWS; ++fw) all_widths.push_back(fw);
  std::sort(all_widths.begin(), all_widths.end());
  all_widths.erase(std::unique(all_widths.begin(), all_widths.end()), all_widths.end());

  const flyx_seq_layout base_layout =
      snap.seq_layout ? *snap.seq_layout : flyx_seq_layout{max_kv_positions, max_kv_positions, 0, 0};
  flyx_seq_size r0_sz{};
  bool have_r0_sz = (api && api->seq_size && bm);
  if (have_r0_sz) {
    flyx_seq_layout bl = base_layout;
    have_r0_sz = (api->seq_size(bm, &bl, &r0_sz) == 0);
  }
  const int r0_dev_pos =
      have_r0_sz ? r0_sz.device_positions : (snap.seq_size ? snap.seq_size->device_positions : base_layout.device_positions);
  const int r0_strata =
      have_r0_sz ? r0_sz.strata_from : (snap.seq_size ? snap.seq_size->strata_from : base_layout.strata_from);
  const int copies = have_r0_sz ? r0_sz.copies : (snap.seq_size ? snap.seq_size->copies : 0);
  const std::string r0_cand_id =
      baked.start_candidate_id && !baked.start_candidate_id->empty()
          ? *baked.start_candidate_id
          : plan::format_candidate_id(gpu_layers, r0_experts, r0_dev_pos, copies, r0_strata, obs_order,
                                      obs_cold, std::nullopt, baked.shared_row_buffers);

  // Query baseline R0 workspace so wider candidates bill incremental workspace above shared buffers.
  uint64_t r0_ws = mem_info.workspace;
  if (api && api->estimate_load && baked.shared_row_buffers > 0) {
    plan::QuoteRequest r0_req;
    r0_req.gpu_layers = gpu_layers;
    r0_req.gpu_experts_per_layer = r0_experts;
    r0_req.rows_per_pass = baked.shared_row_buffers;
    r0_req.cold_path = obs_cold;
    r0_req.order = obs_order;
    std::string opt_str;
    flyx_open_options oo = fill_open_opts(r0_req, opt_str);
    flyx_load_estimate est0{};
    if (api->estimate_load(&desc, &oo, mem_info.total, total_ram, &est0) == 0) {
      const uint64_t est0_ws = est0.prefill_fixed_bytes + uint64_t(baked.shared_row_buffers) * est0.prefill_row_bytes;
      if (est0_ws > r0_ws) r0_ws = est0_ws;
    }
  }

  plan::MemoryTable::ObservedSizing obs_init;
  obs_init.weight_buffer_slots = std::max(1, buffer_count > 0 ? buffer_count : 2);
  obs_init.has_supported_candidates = false;

  plan::MemorySizeCalculator calc;
  if (snap.load_estimate) calc = shadow_memory_size_calculator(snap);
  if (calc.capacity_padding <= 0) calc.capacity_padding = 1;
  auto table = std::make_shared<plan::MemoryTable>(std::move(obs_init), entries, calc);

  auto observe_single = [&](const plan::QuoteRequest& rq,
                            std::optional<plan::MemoryTable::MainModelMemory>* out_main,
                            std::optional<flyx_seq_size>* out_seq,
                            std::optional<uint64_t>* out_ws) {
    if (api && api->estimate_load) {
      std::string opt_str;
      flyx_open_options oo = fill_open_opts(rq, opt_str);
      flyx_load_estimate est{};
      if (api->estimate_load(&desc, &oo, mem_info.total, total_ram, &est) == 0) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = est.weights_bytes;
        m.pinned_ram_bytes = est.offload_pinned_bytes;
        m.pageable_ram_bytes = est.offload_pageable_bytes;
        const uint64_t cold_exp = uint64_t(std::max(0, max_experts_any - rq.gpu_experts_per_layer)) *
                                  uint64_t(n_moe_layers) * single_exp_bytes_avg;
        const uint64_t host_tot = m.pinned_ram_bytes + m.pageable_ram_bytes;
        m.cold_expert_ram_bytes = std::min(cold_exp, host_tot);
        const uint64_t general_host = host_tot - m.cold_expert_ram_bytes;
        if (general_host > 0) {
          m.main_model_non_expert_prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
              general_host, plan::MemoryNeeded::CandidateQuote::Phase::prefill,
              plan::MemoryNeeded::CandidateQuote::BytesPer::pass,
              plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, "", true};
          m.main_model_non_expert_decode_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
              general_host, plan::MemoryNeeded::CandidateQuote::Phase::decode,
              plan::MemoryNeeded::CandidateQuote::BytesPer::round,
              plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, "", true};
        }
        *out_main = std::move(m);
        *out_ws = est.prefill_fixed_bytes + uint64_t(std::max(1, rq.rows_per_pass)) * est.prefill_row_bytes;
      }
    }
    if (api && api->seq_size && bm) {
      flyx_seq_size sz{};
      flyx_seq_layout l = rq.layout;
      if (api->seq_size(bm, &l, &sz) == 0) *out_seq = sz;
    }
  };

  exec::PostOpenQuoteGrid qgrid;
  qgrid.gpu_layers = gpu_layers;
  qgrid.r0_experts = r0_experts;
  qgrid.shared_row_buffers = baked.shared_row_buffers;
  qgrid.committed_sessions = 1;
  qgrid.start_candidate_id = r0_cand_id;
  qgrid.end_candidate_id = baked.end_candidate_id.value_or(r0_cand_id);
  qgrid.end_order = obs_order;
  qgrid.end_cold_path = obs_cold;
  qgrid.layout = base_layout;
  if (base_layout.n_device_positions > 0 && base_layout.device_positions_per_cache) {
    qgrid.device_positions_per_cache.assign(
        base_layout.device_positions_per_cache,
        base_layout.device_positions_per_cache + base_layout.n_device_positions);
  }
  if (base_layout.n_copy_host > 0 && base_layout.copy_host_per_cache) {
    qgrid.copy_host_per_cache.assign(
        base_layout.copy_host_per_cache,
        base_layout.copy_host_per_cache + base_layout.n_copy_host);
  }
  qgrid.kv_full_precision_rows = r0_strata;
  qgrid.r0_layer_residency = baked.residency;
  qgrid.layer_expert_counts = std::move(layer_expert_counts);
  qgrid.legal_widths = std::move(all_widths);
  qgrid.expert_grid = std::move(exp_grid);
  qgrid.cold_paths =
      (max_experts_any > 0) ? cold_paths : std::vector<interfaces::ColdExpertPath>{interfaces::ColdExpertPath::gpu_reads_ram};
  qgrid.orders = orders;
  qgrid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&,
                             int prior_e, int prior_w) -> plan::MemoryTable::ObservedCandidateSizing {
    plan::MemoryTable::ObservedCandidateSizing obs_c;
    obs_c.request = qr;
    std::optional<plan::MemoryTable::MainModelMemory> dst_main;
    std::optional<flyx_seq_size> dst_seq;
    std::optional<uint64_t> dst_ws;
    observe_single(qr, &dst_main, &dst_seq, &dst_ws);
    obs_c.main_model_memory = dst_main;
    obs_c.seq_size = dst_seq;
    obs_c.qsa_host_memory_class =
        (dst_seq && dst_seq->pinned > 0) ? plan::HostMemoryClass::pinned : plan::HostMemoryClass::pageable;
    if (dst_ws.has_value()) {
      if (qr.rows_per_pass == baked.shared_row_buffers) {
        obs_c.workspace_quote = uint64_t{0};
      } else {
        obs_c.workspace_quote = *dst_ws > r0_ws ? (*dst_ws - r0_ws) : uint64_t{0};
      }
    }
    obs_c.has_qsa_pcie_traffic_counted_by = true;
    obs_c.qsa_pcie_traffic_counted_by = plan::MemoryTable::QsaPcieTrafficCountedBy{};
    if (auto widths = compute_dryrun_hosted_copy_widths(
            snap, desc, qr.layout, snap.seq_size ? snap.seq_size->copies : 0);
        !widths.empty()) {
      obs_c.host_kv_copy_bytes_per_pos = std::move(widths);
    }

    std::optional<plan::MemoryTable::MainModelMemory> src_main;
    std::optional<flyx_seq_size> src_seq;
    std::optional<uint64_t> src_ws;
    if (!qr.pre_open && qr.current_candidate_id.has_value()) {
      plan::QuoteRequest prior_rq = qr;
      if (qr.source_layout.has_value()) prior_rq.layout = *qr.source_layout;
      prior_rq.gpu_experts_per_layer = prior_e;
      prior_rq.rows_per_pass = prior_w > 0 ? prior_w : baked.shared_row_buffers;
      prior_rq.current_candidate_id = std::nullopt;
      prior_rq.source_layout = std::nullopt;
      observe_single(prior_rq, &src_main, &src_seq, &src_ws);
      obs_c.prior_main_model_memory = src_main;
      obs_c.prior_seq_size = src_seq;
    }

    const int eff_prior_e = !qr.pre_open && qr.current_candidate_id.has_value() ? prior_e : r0_experts;
    if (n_moe_layers <= 0 || qr.gpu_experts_per_layer == eff_prior_e) {
      obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
    } else {
      const uint64_t delta = uint64_t(std::abs(eff_prior_e - qr.gpu_experts_per_layer)) *
                             uint64_t(n_moe_layers) * std::max<uint64_t>(4096, single_exp_bytes_avg);
      if (qr.gpu_experts_per_layer < eff_prior_e) {
        obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{delta, uint64_t{0}};
      } else {
        obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, delta};
      }
    }
    return obs_c;
  };
  qgrid.loan_return_bytes = [&](int loan_e) -> uint64_t {
    uint64_t sum = 0;
    for (const auto& en : entries) {
      if (en.kind != plan::MemoryEntry::Kind::moe_expert) continue;
      if (en.expert >= loan_e && en.expert < r0_experts && sum <= UINT64_MAX - en.bytes) {
        sum += en.bytes;
      }
    }
    return sum;
  };

  const exec::PostOpenQuoteReport qrep = exec::issue_post_open_quotes(*table, qgrid, live_am);
  std::printf("Post-open quotes (live free_vram=%.2f GiB): stay=%d stay_ret=%d (refused=%d) loan_out=%d loan_ret=%d (refused=%d)\n",
              double(live_am.free_vram) / double(1024ull * 1024ull * 1024ull),
              qrep.stay_quoted, qrep.stay_return_quoted, qrep.stay_refused, qrep.loan_outward_quoted,
              qrep.loan_return_quoted, qrep.loan_refused);
  if (!qrep.first_refusal.empty()) {
    std::printf("  first post-open quote refusal: %s\n", qrep.first_refusal.c_str());
  }
  (void)w_max;
  return table;
}

int run_overhead_check(const std::string& model_path, bool enable_planner, uint64_t seed) {
  set_env_var("FLYX_USE_NEW_PLANNER", enable_planner ? "1" : "0");
  EngineOptions eo;
  eo.backend = "cuda";
  eo.verbose = 0;
  eo.max_ctx = 8192;

  Engine engine;
  std::string err;
  if (!engine.load(model_path, eo, &err)) {
    std::fprintf(stderr, "overhead Engine::load failed: %s\n", err.c_str());
    return 1;
  }
  const int vocab = std::max(256, engine.model().desc().vocab);
  std::vector<int32_t> prompt(128);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 17 + 42) % (vocab - 10) + 5);

  {
    Session s(&engine);
    if (!s.init(&err)) {
      std::fprintf(stderr, "overhead Session::init failed: %s\n", err.c_str());
      return 1;
    }
    for (int w = 0; w < 2; ++w) {
      GenerateRequest warm_req;
      warm_req.prompt.assign(prompt.begin() + w, prompt.begin() + w + 32);
      warm_req.max_new_tokens = 32;
      warm_req.ignore_eos = true;
      warm_req.sampling.temperature = 0.0f;
      warm_req.sampling.seed = seed;
      GenerateResult warm_res;
      if (generate(s, warm_req, TextSink(), &warm_res, &err) != 0) {
        std::fprintf(stderr, "overhead warmup generate failed: %s\n", err.c_str());
        return 1;
      }
    }
  }

  Session s2(&engine);
  if (!s2.init(&err)) {
    std::fprintf(stderr, "overhead Session2::init failed: %s\n", err.c_str());
    return 1;
  }
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = 256;
  req.ignore_eos = true;
  req.sampling.temperature = 0.0f;
  req.sampling.seed = seed;

  std::vector<int32_t> out_tokens;
  TextSink sink = [&](std::string_view, const int32_t* tok, int n_tok) {
    for (int i = 0; i < n_tok; ++i) out_tokens.push_back(tok[i]);
    return true;
  };
  GenerateResult res;
  const double t0 = os::now_ms();
  if (generate(s2, req, sink, &res, &err) != 0) {
    std::fprintf(stderr, "overhead timed generate failed: %s\n", err.c_str());
    return 1;
  }
  const double wall_ms = os::now_ms() - t0;
  const double dec_ms = res.usage.decode_ms > 0 ? res.usage.decode_ms : wall_ms;
  const double dec_tps = dec_ms > 0 ? (1000.0 * double(res.usage.new_tokens) / dec_ms) : 0.0;

  flyx_plan_facts pf{};
  if (engine.api() && engine.api()->plan_facts && engine.bmodel()) {
    engine.api()->plan_facts(engine.bmodel(), &pf);
  }
  std::printf("OVERHEAD mode=%s seed=%llu wall_ms=%.3f prompt_ms=%.3f decode_ms=%.3f decode_tokens=%d "
              "decode_tps=%.3f first_tok=%d last_tok=%d decode_pairs=%llu decode_cold=%llu\n",
              enable_planner ? "ON" : "OFF", static_cast<unsigned long long>(seed), wall_ms, res.usage.prefill_ms,
              dec_ms, res.usage.new_tokens, dec_tps, out_tokens.empty() ? -1 : out_tokens.front(),
              out_tokens.empty() ? -1 : out_tokens.back(),
              static_cast<unsigned long long>(pf.decode_pairs), static_cast<unsigned long long>(pf.decode_cold));
  return 0;
}

int run_dryrun(const std::string& model_path, const std::string& cache_dir, const std::string& trace_path,
               const std::string& facts_path, bool speculative = true,
               const std::string& backend_opts = "", const std::string& kv_method = "auto") {
  std::filesystem::create_directories(cache_dir);
  if (auto p = std::filesystem::path(trace_path).parent_path(); !p.empty()) std::filesystem::create_directories(p);
  if (auto p = std::filesystem::path(facts_path).parent_path(); !p.empty()) std::filesystem::create_directories(p);
  std::remove(trace_path.c_str());

  // Isolate Step 4 dryrun from Engine::run_new_planner_load while it is under repair:
  // open at baseline R0 under legacy load, then re-enable FLYX_USE_NEW_PLANNER for Step 4.
  set_env_var("FLYX_USE_NEW_PLANNER", "0");

  EngineOptions eo;
  eo.backend = "cuda";
  eo.verbose = 1;
  eo.max_ctx = 32784;
  eo.plan_trace_path = trace_path;
  eo.speculative = speculative;
  if (!speculative) eo.drafter = "none";
  if (!backend_opts.empty()) eo.backend_options = backend_opts;
  if (!kv_method.empty()) eo.kv_method = kv_method;

  std::printf("=== Step 4 Dry Run: %s (spec=%s kv_method=%s backend_options='%s') ===\n",
              model_path.c_str(), speculative ? "on" : "off", eo.kv_method.c_str(), eo.backend_options.c_str());

  // Section 11b Rule 12: run model-independent pre-open PCIe measurement BEFORE weight upload.
  uint64_t pre_top_bytes = 0;
  plan::SpeedTable cold_speed;
  exec::PreOpenPcieMeasurementReport pre_rep;
  bool pre_ran = false;
  {
    std::unique_ptr<os::DynLib> pre_lib;
    const flyx_backend_api* pre_api = nullptr;
    flyx_device_info pre_dev{};
    std::string pre_err;
    if (open_backend(eo, &pre_lib, &pre_api, &pre_dev, &pre_err) && pre_api &&
        flyx_backend_has_startup_probe(pre_api)) {
      ModelFile pre_file;
      if (pre_file.open(model_path, &pre_err)) {
        interfaces::ModelOptions pre_mo;
        pre_mo.drafter = speculative ? eo.drafter : "none";
        pre_mo.speculative = speculative;
        pre_mo.fp4_inputs = pre_dev.fp4_inputs != 0;
        if (auto pre_model = interfaces::open_model(pre_file, pre_mo, &pre_err)) {
          pre_top_bytes = exec::compute_pre_open_pcie_top_bytes(pre_model->desc());
          exec::StartupProbeOps pre_ops = exec::make_backend_startup_probe_ops(pre_api);
          exec::StartupMeasurementOptions pre_opts;
          pre_opts.repeats = 3;
          pre_opts.budget_ms = 240000.0;
          pre_opts.cache_dir = cache_dir;
          pre_opts.persist_on_success = true;
          pre_opts.allow_vram_skip_wide = true;
          pre_opts.cache_id.gpu_name = pre_dev.name;
          pre_opts.cache_id.mem_total = pre_dev.mem_total;
          pre_opts.cache_id.sm_major = pre_dev.sm_major;
          pre_opts.cache_id.sm_minor = pre_dev.sm_minor;
          pre_opts.cache_id.sm_count = pre_dev.sm_count;
          pre_opts.cache_id.driver_version = "win_cuda13";
          pre_opts.cache_id.backend_name = pre_api->name ? pre_api->name : "cuda";
          pre_opts.cache_id.backend_build = build_stamp();
          pre_opts.cache_id.model_id = std::filesystem::path(model_path).filename().string();
          if (!exec::run_pre_open_pcie_measurement(pre_top_bytes, pre_ops, pre_opts, &cold_speed, &pre_rep)) {
            std::fprintf(stderr, "Pre-open PCIe measurement FAILED: %s\n", pre_rep.refusal_reason.c_str());
            return 1;
          }
          pre_ran = true;
        }
      }
    }
  }

  std::string err;
  auto engine = std::make_unique<Engine>();
  if (!engine->load(model_path, eo, &err)) {
    std::fprintf(stderr, "Engine::load failed: %s\n", err.c_str());
    return 1;
  }
  set_env_var("FLYX_USE_NEW_PLANNER", "1");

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
  flyx_startup_switch_info sw{};
  if (api->startup_query_switches) (void)api->startup_query_switches(bm, &sw);

  const flyx_dtype kv_dt = model.kv_fp8_by_default() ? FLYX_DT_F8E4M3 : FLYX_DT_BF16;
  const flyx_dtype w_dt =
      (model.desc().n_weights > 0 && model.desc().weights[0].t)
          ? static_cast<flyx_dtype>(model.desc().weights[0].t->dtype)
          : FLYX_DT_BF16;
  const ExtractedModelInfo minfo = extract_model_info(model, kv_dt);
  const int n_layers = int(minfo.layers.size());
  int gpu_layers = snap.gpu_layers >= 0 ? snap.gpu_layers : n_layers;
  int gpu_experts = std::max(0, snap.gpu_experts_per_layer);
  interfaces::PrefillOrder obs_order = snap.order;
  interfaces::ColdExpertPath obs_cold = snap.cold_path;
  if (flyx_backend_has_opened_placement(api)) {
    flyx_opened_placement op{};
    if (api->opened_placement(bm, &op) == 0) {
      if (op.gpu_layers >= 0) gpu_layers = op.gpu_layers;
      if (op.gpu_experts_per_layer >= 0) gpu_experts = op.gpu_experts_per_layer;
      if (op.prefill_order == FLYX_OBSERVED_ORDER_LAYER_BY_LAYER) {
        obs_order = interfaces::PrefillOrder::layer_by_layer;
      } else if (op.prefill_order == FLYX_OBSERVED_ORDER_PASS_BY_PASS) {
        obs_order = interfaces::PrefillOrder::pass_by_pass;
      }
      if (op.cold_path == FLYX_OBSERVED_COLD_GPU_AND_CPU) {
        obs_cold = interfaces::ColdExpertPath::gpu_and_cpu;
      } else if (op.cold_path == FLYX_OBSERVED_COLD_CPU) {
        obs_cold = interfaces::ColdExpertPath::cpu;
      } else if (op.cold_path == FLYX_OBSERVED_COLD_GPU_READS_RAM) {
        obs_cold = interfaces::ColdExpertPath::gpu_reads_ram;
      }
    }
  }
  std::vector<int32_t> opened_split;
  if (flyx_backend_has_exact_load(api) && api->opened_expert_split) {
    std::vector<int32_t> split(size_t(n_layers), 0);
    if (api->opened_expert_split(bm, split.data(), uint32_t(split.size())) == 0) {
      opened_split = std::move(split);
      if (gpu_experts <= 0) {
        int64_t moe_sum = 0;
        int moe_cnt = 0;
        for (int l = 0; l < n_layers; ++l) {
          if (minfo.layers[size_t(l)].moe_experts > 0) {
            moe_sum += opened_split[size_t(l)];
            ++moe_cnt;
          }
        }
        gpu_experts = moe_cnt > 0 ? int(moe_sum / moe_cnt)
                                  : *std::max_element(opened_split.begin(), opened_split.end());
      }
    }
  }
  const int ctx_max = std::max(32784, engine->full_session().layout.max_ctx);
  const int seq_dev_pos = snap.seq_layout ? snap.seq_layout->device_positions : ctx_max;

  const auto kernel_map = default_cuda_stage_kernels();
  std::vector<interfaces::LayerDims> layer_dims(static_cast<size_t>(n_layers));
  interfaces::LayerWorkInput lw_in_buf;
  lw_in_buf.stage_kernels = kernel_map;
  plan::LayerWorkFn layer_work_fn = [&](int /*layer*/, const interfaces::LayerWorkInput& in_raw)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWorkInput in = in_raw;
    in.stage_kernels = kernel_map;
    in.shape.moe_prefill_min_rows = sw.moe_prefill_min_rows;
    in.shape.gdn_round_max_rows = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;
    return model.layer_work(in);
  };
  plan::LayerWorkIntoFn layer_work_into_fn =
      [&](int layer, const interfaces::LayerWorkInput& in_raw, interfaces::LayerWork& out,
          std::vector<interfaces::WorkStage>* stage_pool) -> bool {
    lw_in_buf.layer_index = layer;
    lw_in_buf.shape = in_raw.shape;
    lw_in_buf.shape.moe_prefill_min_rows = sw.moe_prefill_min_rows;
    lw_in_buf.shape.gdn_round_max_rows = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;
    lw_in_buf.placement = in_raw.placement;
    lw_in_buf.expert_rows = in_raw.expert_rows;
    lw_in_buf.scalar_experts = in_raw.scalar_experts;
    if (layer >= 0 && size_t(layer) < layer_dims.size() &&
        (layer_dims[size_t(layer)].hidden > 0 || layer_dims[size_t(layer)].n_heads > 0)) {
      models::build_layer_work_into(lw_in_buf, layer_dims[size_t(layer)], out, stage_pool);
      return out.valid;
    }
    std::optional<interfaces::LayerWork> lw = model.layer_work(lw_in_buf);
    if (!lw) return false;
    out = std::move(*lw);
    return out.valid;
  };

  plan::BakedState baked;
  baked.shared_row_buffers = std::max(1, snap.rows_per_pass > 0 ? snap.rows_per_pass : engine->prefill_chunk());
  baked.cpu_threads = std::max(1, snap.plan_facts ? snap.plan_facts->cpu_threads : 8);
  baked.split_rules.max_rows = std::max(32768, baked.shared_row_buffers);
  baked.split_rules.align = api->prefill_align ? std::max(1, int(api->prefill_align(bm))) : 1;

  nlohmann::json layer_facts_json = nlohmann::json::array();
  int max_experts_any = 0;
  double single_expert_bytes = 0.0;
  double single_layer_bytes = 0.0;
  int kv_layers_count = 0;

  const flyx_seq_layout init_layout = snap.seq_layout ? *snap.seq_layout : flyx_seq_layout{ctx_max, seq_dev_pos, 0, 0};
  const int init_copies = snap.seq_size ? snap.seq_size->copies : 0;
  const std::vector<double> hosted_copy_widths =
      (snap.seq_layout && snap.seq_size) ? compute_dryrun_hosted_copy_widths(snap, model.desc(), init_layout, init_copies)
                                        : std::vector<double>{};

  for (int l = 0; l < n_layers; ++l) {
    const auto& ld = minfo.layers[size_t(l)];
    plan::LayerResidency lr;
    lr.dense_on_device = (l < gpu_layers);
    lr.resident_experts = ld.moe_experts > 0 ? std::min(ld.moe_experts, gpu_experts) : 0;
    lr.kv_device_positions = seq_dev_pos;
    baked.residency.push_back(lr);

    plan::LayerStatic ls;
    ls.experts = ld.moe_experts;
    ls.top_k = ld.top_k;
    ls.kv_bytes_per_pos = ld.kv_bytes_per_pos;
    ls.sliding_window = ld.dims.sliding_window;
    const bool hosted_active =
        snap.seq_layout && snap.seq_size && snap.seq_layout->method != FLYX_KV_READ_ALL &&
        std::min(snap.seq_layout->copy_host, snap.seq_size->copies) > 0;
    if (hosted_active && size_t(l) < hosted_copy_widths.size() && hosted_copy_widths[size_t(l)] > 0.0) {
      ls.has_host_kv_copy = true;
      ls.host_kv_copy_bytes_per_pos = hosted_copy_widths[size_t(l)];
    }
    baked.layer_static.push_back(ls);
    max_experts_any = std::max(max_experts_any, ld.moe_experts);
    if (ld.kv_bytes_per_pos > 0) ++kv_layers_count;

    // Extract authoritative LayerDims & FLOPs from model.layer_work.
    interfaces::LayerWorkInput qin;
    qin.layer_index = l;
    qin.placement = plan::layer_inputs_for(plan::OffloadPlan{lr.resident_experts, 1, obs_cold, obs_order, false},
                                           baked, l);
    if (qin.placement.stream_weights && !qin.placement.weight_upload_bytes) qin.placement.weight_upload_bytes = 0.0;
    if (qin.placement.weight_on_disk && !qin.placement.disk_read_bytes) qin.placement.disk_read_bytes = 0.0;
    if (qin.placement.weight_on_disk && !qin.placement.host_staging_bytes) qin.placement.host_staging_bytes = 0.0;
    qin.shape.rows = 1;
    qin.shape.context_pos = 0;
    qin.shape.rows_per_pass = 1;
    qin.shape.cpu_threads = baked.cpu_threads;
    qin.shape.weight_dtype = w_dt;
    qin.shape.compute_dtype = FLYX_DT_BF16;
    qin.shape.kv_dtype = kv_dt;
    interfaces::ExpertRowCounts rc1;
    if (ld.moe_experts > 0) {
      rc1.rows_per_expert.assign(size_t(n_layers), {});
      rc1.rows_per_expert[size_t(l)] = plan::bound_rows_per_expert(
          ld.moe_experts, qin.placement.cold_expert_indices, plan::ExpertTouch{0, double(ld.top_k)});
      qin.expert_rows = &rc1;
    }
    const auto lw1 = layer_work_fn(l, qin);
    double dec_flops = 0.0;
    if (lw1 && lw1->valid && !lw1->stages.empty()) {
      layer_dims[size_t(l)] = lw1->stages[0].dims;
      for (const auto& s : lw1->stages) {
        if (s.device == interfaces::WorkStage::Device::gpu) dec_flops += s.flops;
      }
    } else {
      layer_dims[size_t(l)] = ld.dims;
    }

    qin.shape.rows = 512;
    qin.shape.rows_per_pass = 512;
    interfaces::ExpertRowCounts rc512;
    if (ld.moe_experts > 0) {
      rc512.rows_per_expert.assign(size_t(n_layers), {});
      rc512.rows_per_expert[size_t(l)] = plan::bound_rows_per_expert(
          ld.moe_experts, qin.placement.cold_expert_indices,
          plan::ExpertTouch{int(qin.placement.cold_expert_indices.size()), 512.0 * double(ld.top_k)});
      qin.expert_rows = &rc512;
    }
    const auto lw512 = layer_work_fn(l, qin);
    double pre_flops_512 = 0.0;
    if (lw512 && lw512->valid) {
      for (const auto& s : lw512->stages) {
        if (s.device == interfaces::WorkStage::Device::gpu) pre_flops_512 += s.flops;
      }
    }

    const auto& d = layer_dims[size_t(l)];
    const double d_dense = layer_dense_bytes(d);
    if (d.moe_expert_one_bytes > 0 && single_expert_bytes == 0.0) single_expert_bytes = d.moe_expert_one_bytes;
    if (l == 0 && single_layer_bytes == 0.0) {
      single_layer_bytes =
          d_dense > 0 ? d_dense : std::max(double(d.hidden) * double(d.hidden) * 2.0, 16.0 * (1024.0 * 1024.0));
    }

    const char* mkind = ld.is_qsa ? "QSA"
                        : ld.dims.recurrent ? "GDN"
                        : (ld.mixer_block >= 0 && model.desc().blocks[ld.mixer_block].kind == FLYX_BLOCK_REL_ATTN)
                              ? "REL_ATTN"
                              : "ATTN";
    const char* fkind = ld.moe_experts > 0 ? "MOE" : "MLP";
    layer_facts_json.push_back({
        {"layer", l},
        {"mixer_kind", mkind},
        {"ffn_kind", fkind},
        {"dense_bytes", d_dense},
        {"one_expert_bytes", std::max(0.0, d.moe_expert_one_bytes)},
        {"shared_expert_bytes", std::max(0.0, d.moe_shared_bytes)},
        {"kv_bytes_per_pos", ld.kv_bytes_per_pos},
        {"gpu_flops_decode_1tok_c0", dec_flops},
        {"gpu_flops_prefill_1tok_at_r512", pre_flops_512 / 512.0},
    });
  }
  baked.end_residency = baked.residency;

  // Register 2 committed sessions in baked.session_kv_layouts for fused_decode 2x(1+3).
  baked.session_kv_layouts.assign(2, std::vector<int>(size_t(n_layers), seq_dev_pos));
  baked.session_kv_mirror_to_host.assign(2, std::vector<bool>(size_t(n_layers), false));
  baked.session_kv_host_copy_bytes_per_pos.assign(2, std::vector<double>(size_t(n_layers), 0.0));

  const flyx_seq_layout base_layout = snap.seq_layout ? *snap.seq_layout : flyx_seq_layout{ctx_max, seq_dev_pos, 0, 0};
  flyx_seq_size r0_sz{};
  bool have_r0_sz = (api->seq_size != nullptr);
  if (have_r0_sz) {
    flyx_seq_layout bl = base_layout;
    have_r0_sz = (api->seq_size(bm, &bl, &r0_sz) == 0);
  }
  const int r0_dev_pos = have_r0_sz ? r0_sz.device_positions : (snap.seq_size ? snap.seq_size->device_positions : base_layout.device_positions);
  const int r0_strata = have_r0_sz ? r0_sz.strata_from : (snap.seq_size ? snap.seq_size->strata_from : base_layout.strata_from);
  const int r0_copies = have_r0_sz ? r0_sz.copies : (snap.seq_size ? snap.seq_size->copies : 0);
  const std::string r0_cand_id = plan::format_candidate_id(
      gpu_layers, gpu_experts, r0_dev_pos, r0_copies, r0_strata, obs_order,
      obs_cold, std::nullopt, baked.shared_row_buffers);
  baked.start_candidate_id = r0_cand_id;
  baked.end_candidate_id = r0_cand_id;

  // Legal widths derived from the engine's ceiling & alignment (no hardcoded {16..1024} cap).
  const int align = std::max(1, baked.split_rules.align);
  const int base_w = std::max(16, align);
  const int engine_max_rows = plan::new_planner_max_prefill_rows(
      engine->backend_max_prefill_rows(), ctx_max, base_w, align);
  std::vector<int> legal_widths;
  if (engine_max_rows > 0) {
    const int64_t g = std::gcd<int64_t>(base_w, align);
    const int64_t step = int64_t(base_w) / g * int64_t(align);
    for (int64_t w = step; w <= engine_max_rows; w *= 2) {
      legal_widths.push_back(int(w));
      if (w > std::numeric_limits<int64_t>::max() / 2) break;
    }
    if (legal_widths.empty() || legal_widths.back() != engine_max_rows) {
      legal_widths.push_back(engine_max_rows);
    }
  }
  int w_max = baked.shared_row_buffers;
  for (int w : legal_widths) w_max = std::max(w_max, w);
  std::vector<int> legal_fused_widths;
  for (int fw = 1; fw <= FLYX_MAX_ROWS; ++fw) legal_fused_widths.push_back(fw);
  // Commander ruling (2026-12-06): never enumerate a candidate the loaded backend would refuse to lower.
  // Orders = {pass_by_pass} only; cold_paths = {opened_cold_path} only.
  const std::string layer_by_layer_omitted_reason =
      "load_layout.cpp:361 refuses GDN, state.cpp:526 refuses sliding windows, plan.cpp:1039 refuses loans, "
      "and split_passes group definition does not match backend layer-major calls";
  const bool explicit_cold_opt =
      (backend_opts.find("expert_hybrid=") != std::string::npos || backend_opts.find("expert_path=") != std::string::npos);
  const std::string opened_cold_path_source =
      explicit_cold_opt ? ("explicit_option (" + backend_opts + ")") : "load_pick";
  const std::string opened_cold_path_name =
      (obs_cold == interfaces::ColdExpertPath::cpu) ? "cpu"
      : (obs_cold == interfaces::ColdExpertPath::gpu_and_cpu) ? "gpu_and_cpu"
                                                              : "gpu_reads_ram";
  std::printf("Capability filter: orders={pass_by_pass} (layer_by_layer omitted: %s); cold_paths={%s} (source=%s)\n",
              layer_by_layer_omitted_reason.c_str(), opened_cold_path_name.c_str(), opened_cold_path_source.c_str());

  const std::vector<interfaces::ColdExpertPath> supported_cps = {obs_cold};
  const std::vector<interfaces::PrefillOrder> supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  const uint64_t host_ram_budget = 64ull << 30;
  const int buf_count = 2;
  auto mem_table = make_dryrun_memory_table(*engine, minfo, baked, layer_dims, gpu_layers, gpu_experts, w_max,
                                            max_experts_any, ctx_max, host_ram_budget, buf_count, mem_info,
                                            legal_widths, supported_cps, supported_orders, obs_order, obs_cold);

  const auto issued_by_qid = [&]() {
    std::map<std::string, plan::MemoryNeeded::CandidateQuote> m;
    for (const auto& b : mem_table->issued_bills()) m[b.quote_id] = b;
    return m;
  }();

  std::string enum_err;
  const std::vector<plan::QuotedCandidate> quoted_all = plan::CandidateSource::enumerate(baked, *mem_table, &enum_err);
  std::vector<plan::OffloadPlan> candidates;
  nlohmann::json quotes_json = nlohmann::json::array();
  int ordered_peak_violations = 0;
  for (const auto& qc : quoted_all) {
    if (qc.fits) candidates.push_back(qc.plan);
    nlohmann::json ov_j = nlohmann::json::array();
    for (const auto& ov : qc.layer_overlays) ov_j.push_back(overlay_to_json(ov));
    uint64_t est_vram = 0, est_host = 0;
    bool is_loan_cand = false;
    if (auto it = issued_by_qid.find(qc.outward_quote.quote_id); it != issued_by_qid.end()) {
      est_vram = it->second.device_bytes + it->second.workspace_bytes + it->second.session.device_bytes;
      est_host = it->second.pinned_ram_bytes + it->second.pageable_ram_bytes;
      is_loan_cand = it->second.borrow_target.has_value();
      if (qc.fits) {
        const bool ok_adm = is_loan_cand
                                ? plan::MemoryTable::ordered_device_peak_fits(it->second, mem_info.free)
                                : it->second.fits_vram(mem_info.free);
        if (!ok_adm) ++ordered_peak_violations;
      }
    }
    quotes_json.push_back({
        {"plan", {{"experts_per_layer", qc.plan.experts_per_layer}, {"rows_per_pass", qc.plan.rows_per_pass},
                  {"cold_path", int(qc.plan.cold_path)}, {"order", int(qc.plan.order)},
                  {"own_row_buffers", qc.plan.own_row_buffers}}},
        {"candidate_id", qc.candidate_id},
        {"quote_id", qc.quote_id},
        {"is_loan", is_loan_cand},
        {"fits", qc.fits},
        {"evict_bytes", qc.evict_bytes},
        {"reload_bytes", qc.reload_bytes},
        {"invalidates_graph", qc.invalidates_graph},
        {"return_evict_bytes", qc.return_evict_bytes ? nlohmann::json(*qc.return_evict_bytes) : nlohmann::json(nullptr)},
        {"return_reload_bytes", qc.return_reload_bytes ? nlohmann::json(*qc.return_reload_bytes) : nlohmann::json(nullptr)},
        {"return_invalidates_graph", qc.return_invalidates_graph},
        {"write_kv_to_host", qc.write_kv_to_host},
        {"has_host_kv_copy", qc.has_host_kv_copy},
        {"layer_overlays", std::move(ov_j)},
        {"vram_bytes", est_vram},
        {"host_ram_bytes", est_host},
    });
  }
  if (ordered_peak_violations > 0) {
    std::fprintf(stderr, "ERROR: %d admitted candidates refused by ordered_device_peak_fits/fits_vram\n",
                 ordered_peak_violations);
    return 1;
  }
  std::printf("ordered_device_peak_fits verified: 0 refused candidates admitted (total_admitted=%zu)\n",
              candidates.size());
  if (candidates.empty()) {
    std::fprintf(stderr, "CandidateSource::enumerate produced 0 fitting candidates: %s\n", enum_err.c_str());
    const auto dbg_bills = mem_table->issued_bills();
    const auto dbg_snap = mem_table->cached_resources();
    std::fprintf(stderr, "  diag: start_id=%s end_id=%s bills=%zu free_vram=%llu\n",
                 baked.start_candidate_id.value_or("").c_str(),
                 baked.end_candidate_id.value_or("").c_str(),
                 dbg_bills.size(),
                 static_cast<unsigned long long>(dbg_snap ? dbg_snap->free_vram : 0));
    int shown = 0;
    for (const auto& db : dbg_bills) {
      if (shown >= 6) break;
      std::string fr;
      const bool ok = dbg_snap ? db.fits_vram(dbg_snap->free_vram, std::nullopt, std::nullopt, &fr) : false;
      std::fprintf(stderr, "  bill[%d]: id=%s prior=%s fits=%d (%s) dl=%d ul=%d\n",
                   shown, db.candidate_id.c_str(), db.prior_candidate_id.value_or("none").c_str(),
                   ok ? 1 : 0, fr.c_str(), db.download_bytes.has_value() ? 1 : 0,
                   db.upload_bytes.has_value() ? 1 : 0);
      ++shown;
    }
    return 1;
  }

  // Rule 11: only widths of admitted candidates are measured (Section 3 & 11b Rule 11).
  int admitted_w_max = baked.shared_row_buffers;
  for (const auto& c : candidates) {
    admitted_w_max = std::max(admitted_w_max, c.rows_per_pass);
  }
  w_max = admitted_w_max;

  exec::TransferProbeSizes t_sizes;
  t_sizes.tiny_activation_bytes =
      pre_top_bytes > 0 ? std::min(4096.0, double(pre_top_bytes)) : 4096.0;
  t_sizes.single_expert_bytes = single_expert_bytes > 0 ? single_expert_bytes : (4.0 * 1024.0 * 1024.0);
  t_sizes.single_layer_bytes = single_layer_bytes > 0 ? single_layer_bytes : (32.0 * 1024.0 * 1024.0);
  t_sizes.max_batch_bytes = pre_top_bytes > 0
                                ? std::max(t_sizes.single_layer_bytes, double(pre_top_bytes))
                                : std::max(t_sizes.single_layer_bytes * 2.0, 64.0 * 1024.0 * 1024.0);

  exec::ResidencyProbeSizes r_sizes;
  if (max_experts_any > 0 && gpu_experts > 0 && api->set_expert_residency) {
    flyx_residency_cost cap{};
    if (api->set_expert_residency(bm, -1, &cap) == 0) {
      const double unit_bytes = single_expert_bytes > 0 ? single_expert_bytes : (8.0 * 1024.0 * 1024.0);
      r_sizes.small_shrink_bytes = unit_bytes * double(std::max(1, n_layers));
      r_sizes.large_shrink_bytes = r_sizes.small_shrink_bytes * 4.0;
      r_sizes.small_grow_bytes = r_sizes.small_shrink_bytes;
      r_sizes.large_grow_bytes = r_sizes.large_shrink_bytes;
    }
  }

  const plan::PassDtypes dtypes{w_dt, FLYX_DT_BF16, kv_dt};
  const int gdn_round_max = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;
  exec::HardwareCacheInfo hw_cache{sw.gpu_l2_cache_bytes, sw.cpu_l3_cache_bytes, {}};
  for (int32_t i = 0; i < sw.n_graph_widths && i < 16; ++i) {
    if (sw.graph_widths[i] > 0) hw_cache.reported_rows.push_back(sw.graph_widths[i]);
  }
  for (int32_t i = 0; i < sw.n_stage_ranges && i < 24; ++i) {
    if (sw.stage_ranges[i].row_lo > 0) hw_cache.reported_rows.push_back(sw.stage_ranges[i].row_lo);
    if (sw.stage_ranges[i].row_hi > 0 && sw.stage_ranges[i].row_hi <= admitted_w_max) {
      hw_cache.reported_rows.push_back(sw.stage_ranges[i].row_hi);
    }
  }
  exec::ScopesToMeasure scopes = exec::collect_scopes_to_measure(
      baked, candidates, layer_work_fn, admitted_w_max, ctx_max, dtypes, t_sizes, r_sizes,
      /*measure_graph_capture=*/true, sw.moe_prefill_min_rows, gdn_round_max, hw_cache);

  exec::StartupProbeOps ops = exec::make_backend_startup_probe_ops(api, bm, gpu_experts);
  auto run_stage_probe = [&](int force_round, const plan::KernelScope& lead_scope,
                             const std::vector<std::string>& expected_stage_ids, int rows, int context_pos,
                             int repeats) -> exec::BlockStageSample {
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
    req.context_pos = std::max(0, context_pos);
    req.repeats = (repeats == 2) ? 2 : std::max(3, repeats);
    req.force_round = force_round;
    req.fused = 1;
    const bool single_stage = (expected_stage_ids.size() == 1);
    if (single_stage && expected_stage_ids[0] == "moe_merge") {
      req.bypass_cold_cpu = 2;
      if (context_pos < 0) req.context_pos = -context_pos;
    } else if (single_stage && expected_stage_ids[0] == "moe_gpu_act") {
      req.bypass_cold_cpu = 3;
    } else if (single_stage && expected_stage_ids[0] == "moe_gpu" && context_pos < 0) {
      req.bypass_cold_cpu = 10 + (-context_pos);
      req.context_pos = 0;
    } else {
      req.bypass_cold_cpu = 1;
    }
    req.probe_max_ctx = std::max(512, req.context_pos + rows + FLYX_MAX_ROWS + 64);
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
      if (out.stages[i].executed_kernel[0]) st.executed_kernel = out.stages[i].executed_kernel;
      sample.stages.push_back(std::move(st));
    }
    sample.ok = (out.ok != 0);
    return sample;
  };
  ops.measure_block_stages = [&](const plan::KernelScope& lead, const std::vector<std::string>& ids, int r, int ctx,
                                 int rep, uint64_t) {
    return run_stage_probe((r <= FLYX_MAX_ROWS) ? 1 : 0, lead, ids, r, ctx, rep);
  };
  ops.measure_fused_block_stages = [&](const plan::KernelScope& lead, const std::vector<std::string>& ids, int r,
                                       int ctx, int rep, uint64_t) {
    return run_stage_probe(2, lead, ids, r, ctx, rep);
  };

  exec::StartupMeasurementOptions opts;
  opts.repeats = 3;
  opts.budget_ms = 240000.0;
  opts.cache_dir = cache_dir;
  opts.persist_on_success = true;
  opts.measure_fused_decode = true;
  opts.allow_vram_skip_wide = true;
  opts.cache_id.gpu_name = dev_info.name;
  opts.cache_id.mem_total = mem_info.total;
  opts.cache_id.sm_major = dev_info.sm_major;
  opts.cache_id.sm_minor = dev_info.sm_minor;
  opts.cache_id.sm_count = dev_info.sm_count;
  opts.cache_id.driver_version = "win_cuda13";
  opts.cache_id.backend_name = api->name ? api->name : "cuda";
  opts.cache_id.backend_build = build_stamp();
  opts.cache_id.model_id = std::filesystem::path(model_path).filename().string();

  if (ops.measure_event_overhead) (void)ops.measure_event_overhead(10);

  exec::StartupMeasurementReport cold_rep;
  const bool cold_ok = exec::run_startup_measurement(scopes, ops, opts, &cold_speed, &cold_rep);
  if (!cold_ok) {
    std::fprintf(stderr, "Cold startup measurement FAILED: %s\n", cold_rep.refusal_reason.c_str());
    for (const auto& m : cold_rep.missing_scopes) {
      std::fprintf(stderr, "  MISSING: %s\n", m.c_str());
    }
    for (const auto& c : cold_rep.contradictions) {
      std::fprintf(stderr, "  CONTRADICTION: rule=%s lo=(r=%d,ctx=%d,w=%.4g,min=%.4f,max=%.4f) hi=(r=%d,ctx=%d,w=%.4g,min=%.4f,max=%.4f) ratio=%.3f\n",
                   (c.hi.max_ms < c.lo.max_ms) ? "Rule(a)" : "Rule(b)", c.lo.rows, c.lo.context_pos, c.lo.work,
                   c.lo.min_ms, c.lo.max_ms, c.hi.rows, c.hi.context_pos, c.hi.work, c.hi.min_ms, c.hi.max_ms, c.ratio);
    }
    for (const auto& v : cold_rep.scopes_skipped_for_vram) {
      std::fprintf(stderr, "  VRAM_SKIPPED: %s\n", v.c_str());
    }
    return 1;
  }

  plan::SpeedTable warm_speed;
  exec::StartupMeasurementReport warm_rep;
  const bool warm_ok = exec::run_startup_measurement(scopes, ops, opts, &warm_speed, &warm_rep);

  // Section 5 R5 equal-workload crossover probes (only when FLYX_STEP4_FULL_BENCH=1).
  const bool run_full_bench = (std::getenv("FLYX_STEP4_FULL_BENCH") && std::string(std::getenv("FLYX_STEP4_FULL_BENCH")) == "1");
  nlohmann::json crossover_j = nlohmann::json::array();
  if (run_full_bench && flyx_backend_has_startup_probe(api) && api->startup_measure_stages) {
    auto probe_block_pair = [&](int blk_idx, const std::string& blk_label, int r_lo, int fr_lo, int r_hi, int fr_hi,
                                const std::string& pair_label, bool plus_one_lo) {
      auto call_one = [&](int rows, int force_round) -> flyx_startup_stages_result {
        flyx_startup_stage_req req{};
        req.block_index = blk_idx;
        req.rows = rows;
        req.context_pos = 0;
        req.repeats = 3;
        req.force_round = force_round;
        req.fused = 1;
        req.bypass_cold_cpu = 1;
        req.probe_max_ctx = std::max(512, rows + FLYX_MAX_ROWS + 64);
        flyx_startup_stages_result out{};
        (void)api->startup_measure_stages(bm, &req, &out);
        return out;
      };
      const auto lo = call_one(r_lo, fr_lo);
      const auto hi = call_one(r_hi, fr_hi);
      flyx_startup_stages_result one{};
      if (plus_one_lo) one = call_one(1, 1);
      if (lo.ok && hi.ok && (!plus_one_lo || one.ok)) {
        const double lo_min = lo.block_min_ms + (plus_one_lo ? one.block_min_ms : 0.0);
        const double lo_max = lo.block_max_ms + (plus_one_lo ? one.block_max_ms : 0.0);
        crossover_j.push_back({
            {"block_index", blk_idx},
            {"block_label", blk_label},
            {"pair", pair_label},
            {"lo_rows", r_lo},
            {"lo_force_round", fr_lo},
            {"hi_rows", r_hi},
            {"hi_force_round", fr_hi},
            {"plus_one_lo", plus_one_lo},
            {"lo_min_ms", lo_min},
            {"lo_max_ms", lo_max},
            {"hi_min_ms", hi.block_min_ms},
            {"hi_max_ms", hi.block_max_ms},
            {"hi_over_lo_ratio", lo_max > 0.0 ? hi.block_max_ms / lo_max : 0.0},
        });
      }
    };
    const flyx_model_desc& desc = model.desc();
    std::vector<std::pair<int, std::string>> rep_blocks;
    auto add_rep = [&](int bi, const std::string& lbl) {
      if (bi < 0) return;
      for (const auto& p : rep_blocks) {
        if (p.first == bi) return;
      }
      rep_blocks.emplace_back(bi, lbl);
    };
    for (const auto& ld : minfo.layers) {
      if (ld.mixer_block >= 0) {
        const auto k = desc.blocks[ld.mixer_block].kind;
        if (k == FLYX_BLOCK_GDN) add_rep(ld.mixer_block, "gdn");
        else if (k == FLYX_BLOCK_ATTN && ld.is_qsa) add_rep(ld.mixer_block, "attn_qsa");
        else if (k == FLYX_BLOCK_ATTN && ld.dims.sliding_window > 0) add_rep(ld.mixer_block, "attn_window");
        else if (k == FLYX_BLOCK_ATTN) add_rep(ld.mixer_block, "attn_full");
        else if (k == FLYX_BLOCK_REL_ATTN) add_rep(ld.mixer_block, "rel_attn");
      }
      if (ld.ffn_block >= 0) {
        const auto k = desc.blocks[ld.ffn_block].kind;
        if (k == FLYX_BLOCK_MOE) add_rep(ld.ffn_block, "moe");
        else if (k == FLYX_BLOCK_MLP) add_rep(ld.ffn_block, "mlp");
      }
    }
    for (const auto& [bi, lbl] : rep_blocks) {
      // Equal-workload both-sides probes at r=8 and r=16 (round vs prefill on identical rows).
      probe_block_pair(bi, lbl, 8, 1, 8, 0, "8_round_vs_8_prefill", false);
      probe_block_pair(bi, lbl, 8, 1, 9, 0, "8_vs_9", false);
      probe_block_pair(bi, lbl, 16, 1, 16, 0, "16_round_vs_16_prefill", false);
      probe_block_pair(bi, lbl, 16, 1, 17, 0, "16_vs_17", false);
      probe_block_pair(bi, lbl, 31, 0, 32, 0, "31_vs_32", false);
      if (lbl == "moe") {
        // Explicit equal-workload 31+1 vs 32 discontinuity for MoE staged projection switch.
        probe_block_pair(bi, lbl, 31, 0, 32, 0, "31_plus_1_vs_32", true);
      }
    }
  }

  const plan::PassPricer pricer_single(baked, cold_speed, plan::BatchKind::single, layer_work_into_fn, buf_count, dtypes);
  const plan::PassPricer pricer_fused(baked, cold_speed, plan::BatchKind::fused_decode, layer_work_into_fn, buf_count,
                                      dtypes);
  const plan::TimeSource ts_single(cold_speed, plan::BatchKind::single);
  const plan::TimeSource ts_fused(cold_speed, plan::BatchKind::fused_decode);
  const plan::MoveCost moves_single(ts_single);
  const plan::MoveCost moves_fused(ts_fused);

  const bool use_compiled =
      (std::getenv("FLYX_PLAN_PRICES_MODE") && std::string(std::getenv("FLYX_PLAN_PRICES_MODE")) == "compiled");
  const int single_rows_max = std::max(32768, w_max);
  plan::PlanDomain single_domain;
  single_domain.kind = plan::BatchKind::single;
  single_domain.rows_max = single_rows_max;
  single_domain.ctx_max = ctx_max;
  single_domain.collect_trace = true;
  single_domain.plain_mode = !use_compiled;

  plan::PlanDomain fused_domain;
  fused_domain.kind = plan::BatchKind::fused_decode;
  fused_domain.rows_max = FLYX_MAX_ROWS;
  fused_domain.ctx_max = ctx_max;
  fused_domain.collect_trace = true;
  fused_domain.plain_mode = !use_compiled;

  if (auto* tw = engine->plan_trace_writer()) {
    if (pre_ran) {
      exec::PreOpenPcieTraceRecord pre_trec;
      pre_trec.free_vram_before = pre_rep.free_vram_before;
      pre_trec.free_vram_after = pre_rep.free_vram_after;
      pre_trec.free_vram_delta =
          static_cast<int64_t>(pre_rep.free_vram_after) - static_cast<int64_t>(pre_rep.free_vram_before);
      pre_trec.elapsed_ms = pre_rep.elapsed_ms;
      pre_trec.cache_hit = pre_rep.cache_hit;
      pre_trec.top_bytes = pre_rep.top_bytes;
      pre_trec.scopes_measured = pre_rep.scopes_measured;
      for (const auto& bss : pre_rep.scopes_skipped_for_budget) {
        pre_trec.scopes_skipped_for_budget.push_back(bss.scope_label);
      }
      pre_trec.scopes_skipped_for_vram = pre_rep.scopes_skipped_for_vram;
      tw->write_pre_open_pcie(pre_trec);
    }
    exec::StartupTraceRecord st_rec;
    st_rec.startup_measurement_ms = cold_rep.startup_measurement_ms;
    st_rec.cache_hit = cold_rep.loaded_from_cache;
    st_rec.cache_key = exec::startup_cache_key(opts.cache_id);
    st_rec.scopes_measured = cold_rep.scopes_measured;
    st_rec.scopes_skipped_for_vram = cold_rep.scopes_skipped_for_vram;
    tw->write_startup(st_rec);
    auto convert_pts = [](const std::vector<plan::SeriesTraceEntry::Point>& src) {
      std::vector<plan::SeriesTrace::Point> dst;
      dst.reserve(src.size());
      for (const auto& p : src) dst.push_back({p.work, p.min_ms, p.max_ms, p.sample_count});
      return dst;
    };
    for (const auto& se : pricer_single.series_traces()) {
      exec::SpeedSeriesTraceRecord r;
      r.batch = plan::BatchKind::single;
      r.scope = se.scope;
      r.axis = se.axis;
      r.points = convert_pts(se.points);
      r.bound_mode = "two_rule_bound";
      tw->write_speed_series(r);
    }
    for (const auto& se : pricer_fused.series_traces()) {
      exec::SpeedSeriesTraceRecord r;
      r.batch = plan::BatchKind::fused_decode;
      r.scope = se.scope;
      r.axis = se.axis;
      r.points = convert_pts(se.points);
      r.bound_mode = "two_rule_bound";
      tw->write_speed_series(r);
    }
  }

  std::string build_err;
  if (!engine->rebuild_step4_plan_prices(baked, mem_table, pricer_single, moves_single, single_domain, fused_domain,
                                         baked.residency, "dryrun_startup", &build_err, &pricer_fused, &moves_fused,
                                         &cold_speed)) {
    std::fprintf(stderr, "rebuild_step4_plan_prices FAILED: %s\n", build_err.c_str());
    std::fprintf(stderr, "  cold_speed series count=%zu (showing up to 12):\n", cold_speed.measurement_series.size());
    for (size_t si = 0; si < cold_speed.measurement_series.size() && si < 12; ++si) {
      const auto& ms = cold_speed.measurement_series[si];
      std::fprintf(stderr, "    [%zu] batch=%d varies=%d kernel=%s prec=%d thr=%d pts=%zu\n",
                   si, int(ms.batch), int(ms.varies), ms.kernel.c_str(), int(ms.precision),
                   ms.cpu_threads, ms.points.size());
    }
    return 1;
  }

  const auto* mgr = engine->plan_prices_manager();
  const auto tbl_metrics = mgr->metrics();
  const auto snap_tbl = mgr->snapshot();
  const size_t single_merged = snap_tbl->single ? snap_tbl->single->merged_candidates.size() : 0;
  const size_t single_progs = snap_tbl->single ? snap_tbl->single->programs.size() : 0;
  const size_t single_mem = snap_tbl->single ? snap_tbl->single->memory_bytes() : 0;
  std::printf("  PlanPrices build: %.2f ms, raw=%zu, merged=%zu, programs=%zu, mem=%.1f KiB\n",
              tbl_metrics.last_build_ms,
              snap_tbl->single ? snap_tbl->single->candidates.size() : size_t(0),
              single_merged, single_progs, double(single_mem) / 1024.0);
  std::fflush(stdout);

  // Section 5 R5 real-model CPU lookup benchmark: warm + newly-published,
  // reporting p50, p99, worst, op_count, unit-price ratio, and zero-alloc count.
  plan::PickScratch scratch;
  if (snap_tbl->single) snap_tbl->single->init_scratch(scratch);
  const std::vector<plan::RequestShape> fused_reqs = {{2048, 2, 0}, {8192, 2, 1}};
  const plan::WorkKey k_dec1 = plan::make_single_key(1, 4096);
  const plan::WorkKey k_dec8 = plan::make_single_key(8, 4096);
  const plan::WorkKey k_pf8k = plan::make_single_key(8192, 0);
  const plan::WorkKey k_pf32k = plan::make_single_key(32768, 0);
  const plan::WorkKey k_fused = plan::make_work_key(plan::BatchKind::fused_decode, fused_reqs);

  struct LookupBenchStats {
    double p50_ns = 0.0;
    double p99_ns = 0.0;
    double worst_ns = 0.0;
    double newly_published_p50_ns = 0.0;
    double newly_published_worst_ns = 0.0;
    int op_count = 0;
    int steps_taken = 0;
    int pruned_count = 0;
    double unit_price_ms = 0.0;
    double unit_price_ratio_pct = 0.0;
    double newly_published_ratio_pct = 0.0;
    uint64_t allocs = 0;
  };
  auto bench_lookup = [&](const plan::PlanPrices* pr, const plan::WorkKey& key, int iters) -> LookupBenchStats {
    LookupBenchStats st{};
    if (!pr) return st;
    // Newly-published state: first lookup immediately after a fresh snapshot publish / copy.
    {
      std::vector<double> np_ns;
      np_ns.reserve(10);
      for (int rep = 0; rep < 10; ++rep) {
        plan::PlanPrices fresh_copy(*pr);
        plan::PickScratch fresh_sc;
        fresh_copy.init_scratch(fresh_sc);
        const auto t0 = std::chrono::steady_clock::now();
        (void)plan::pick_offload_plan(fresh_copy, key, fresh_sc);
        const auto t1 = std::chrono::steady_clock::now();
        np_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
      }
      std::sort(np_ns.begin(), np_ns.end());
      st.newly_published_p50_ns = percentile_sorted(np_ns, 50.0);
      st.newly_published_worst_ns = np_ns.back();
    }
    pr->init_scratch(scratch);
    for (int w = 0; w < 50; ++w) (void)plan::pick_offload_plan(*pr, key, scratch);
    std::vector<double> ns;
    ns.reserve(size_t(iters));
    g_alloc_count = 0;
    g_track_allocs = true;
    for (int i = 0; i < iters; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      (void)plan::pick_offload_plan(*pr, key, scratch);
      const auto t1 = std::chrono::steady_clock::now();
      ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    g_track_allocs = false;
    st.allocs = g_alloc_count;
    st.op_count = scratch.op_count;
    st.steps_taken = scratch.steps_taken;
    st.pruned_count = scratch.pruned_count;
    st.unit_price_ms = scratch.picked_total_ms;
    std::sort(ns.begin(), ns.end());
    st.p50_ns = percentile_sorted(ns, 50.0);
    st.p99_ns = percentile_sorted(ns, 99.0);
    st.worst_ns = ns.back();
    if (st.unit_price_ms > 0.0) {
      st.unit_price_ratio_pct = (st.p50_ns * 1e-6 / st.unit_price_ms) * 100.0;
      st.newly_published_ratio_pct = (st.newly_published_p50_ns * 1e-6 / st.unit_price_ms) * 100.0;
    }
    return st;
  };

  const LookupBenchStats bench_dec1 = run_full_bench ? bench_lookup(snap_tbl->single.get(), k_dec1, 2000) : LookupBenchStats{};
  const LookupBenchStats bench_dec8 = run_full_bench ? bench_lookup(snap_tbl->single.get(), k_dec8, 2000) : LookupBenchStats{};
  const LookupBenchStats bench_pf8k = run_full_bench ? bench_lookup(snap_tbl->single.get(), k_pf8k, 500) : LookupBenchStats{};
  const LookupBenchStats bench_pf32k = run_full_bench ? bench_lookup(snap_tbl->single.get(), k_pf32k, 500) : LookupBenchStats{};
  const LookupBenchStats bench_fused = run_full_bench ? bench_lookup(snap_tbl->fused.get(), k_fused, 500) : LookupBenchStats{};
  if (run_full_bench) {
    std::printf(
        "  CPU lookup bench: dec1 p50=%.0f ns p99=%.0f ns worst=%.0f ns np_p50=%.0f ns ops=%d ratio=%.4f%% allocs=%llu\n",
        bench_dec1.p50_ns, bench_dec1.p99_ns, bench_dec1.worst_ns, bench_dec1.newly_published_p50_ns,
        bench_dec1.op_count, bench_dec1.unit_price_ratio_pct, static_cast<unsigned long long>(bench_dec1.allocs));
    std::printf(
        "                    pf8k p50=%.0f ns p99=%.0f ns worst=%.0f ns ratio=%.4f%% | fused p50=%.0f ns p99=%.0f ns ratio=%.4f%%\n",
        bench_pf8k.p50_ns, bench_pf8k.p99_ns, bench_pf8k.worst_ns, bench_pf8k.unit_price_ratio_pct,
        bench_fused.p50_ns, bench_fused.p99_ns, bench_fused.unit_price_ratio_pct);
  }
  std::fflush(stdout);

  // Evaluate ALL 9 required units via engine->pick_step4_unit_plan (writing --plan-trace JSONL).
  struct UnitSpec {
    int idx;
    const char* label;
    plan::BatchKind batch;
    int rows;
    int ctx;
    int drafts;
    std::vector<plan::RequestShape> reqs;
  };
  const std::vector<UnitSpec> unit_specs = {
      {1, "dec 1@c0", plan::BatchKind::single, 1, 0, 0, {{0, 1, 0}}},
      {2, "dec 1@c4096", plan::BatchKind::single, 1, 4096, 0, {{4096, 1, 0}}},
      {3, "dec 1@c32768", plan::BatchKind::single, 1, 32768, 0, {{32768, 1, 0}}},
      {4, "dec 1+7@c4096", plan::BatchKind::single, 8, 4096, 7, {{4096, 8, 0}}},
      {5, "prompt 128@c0", plan::BatchKind::single, 128, 0, 0, {{0, 128, 0}}},
      {6, "prompt 2048@c0", plan::BatchKind::single, 2048, 0, 0, {{0, 2048, 0}}},
      {7, "prompt 8192@c0", plan::BatchKind::single, 8192, 0, 0, {{0, 8192, 0}}},
      {8, "prompt 32768@c0", plan::BatchKind::single, 32768, 0, 0, {{0, 32768, 0}}},
      {9, "fused (c2048,r2)+(c8192,r2)", plan::BatchKind::fused_decode, 4, 8192, 2, {{2048, 2, 0}, {8192, 2, 1}}},
  };

  auto find_quoted_for = [&](const plan::OffloadPlan& p) -> const plan::QuotedCandidate* {
    for (const auto& qc : quoted_all) {
      if (qc.fits && qc.plan == p) return &qc;
    }
    return nullptr;
  };

  nlohmann::json units_json = nlohmann::json::array();
  for (const auto& u : unit_specs) {
    const plan::WorkKey key = (u.batch == plan::BatchKind::fused_decode)
                                  ? plan::make_work_key(plan::BatchKind::fused_decode, u.reqs)
                                  : plan::make_single_key(u.rows, u.ctx);
    const auto res = engine->pick_step4_unit_plan(key, scratch, uint64_t(u.idx), u.drafts);
    const bool hit = (res.picked.plan != nullptr);
    nlohmann::json reqs_j = nlohmann::json::array();
    for (const auto& rq : u.reqs) {
      reqs_j.push_back({{"context_length", rq.context_length}, {"rows", rq.rows}, {"session", rq.session}});
    }
    nlohmann::json chosen_j = nlohmann::json::object();
    nlohmann::json ru_j = nlohmann::json::object();
    double ru_lo = 0.0, ru_hi = 0.0;
    std::string ru_reason;
    double exact_mo = scratch.picked_move_out_ms;
    double exact_pa = scratch.picked_pass_ms;
    double exact_mb = scratch.picked_move_back_ms;
    double exact_tot = scratch.picked_total_ms;
    double exact_noise = scratch.picked_noise_ms;
    int exact_n_passes = int(scratch.passes.passes.size());
    const auto& u_pricer = (u.batch == plan::BatchKind::fused_decode) ? pricer_fused : pricer_single;
    const auto& u_moves = (u.batch == plan::BatchKind::fused_decode) ? moves_fused : moves_single;
    if (hit) {
      const auto& cp = *res.picked.plan;
      chosen_j = {{"experts_per_layer", cp.experts_per_layer}, {"rows_per_pass", cp.rows_per_pass},
                  {"cold_path", int(cp.cold_path)}, {"order", int(cp.order)},
                  {"own_row_buffers", cp.own_row_buffers}};
      // Use the winner breakdown and runner-up directly from pick_offload_plan's PickScratch
      // (zero redundant full-pass price_detailed re-expansion in plain_mode!).
      exact_n_passes = std::max(1, scratch.winner_split.total_passes);
      if (use_compiled) {
        const auto* chosen_q = find_quoted_for(cp);
        std::vector<plan::PassShape> u_passes;
        const auto exact_bd = plan::price_detailed(baked, cp, key, u_pricer, u_moves, baked.split_rules, false,
                                                   chosen_q, nullptr, &u_passes);
        if (exact_bd.total.ok) {
          exact_mo = exact_bd.move_out_ms;
          exact_pa = exact_bd.pass_ms;
          exact_mb = exact_bd.move_back_ms;
          exact_tot = exact_bd.total.ms;
          exact_noise = exact_bd.total.noise_ms;
          exact_n_passes = int(u_passes.size());
        }
      }
      if (res.prices) {
        plan::SplitInput u_si;
        u_si.rules = res.prices->baked.split_rules;
        const exec::DistinctRunnerUp ru = exec::select_distinct_runner_up(
            *res.prices, key, u_si, cp, exact_tot, scratch.winner_split, scratch.evaluated);
        ru_reason = ru.reason;
        if (ru.found) {
          ru_j = {{"experts_per_layer", ru.plan.experts_per_layer}, {"rows_per_pass", ru.plan.rows_per_pass},
                  {"cold_path", int(ru.plan.cold_path)}, {"order", int(ru.plan.order)}};
          ru_lo = ru_hi = ru.total_ms;
        }
      }
    }
    int n_priced_ok = 0;
    int cp_priced[3] = {0, 0, 0};
    int cp_unpriced[3] = {0, 0, 0};
    for (const auto& ev : scratch.evaluated) {
      if (ev.ok) ++n_priced_ok;
      if (ev.plan) {
        const int cpi = int(ev.plan->cold_path);
        if (cpi >= 0 && cpi < 3) {
          if (ev.ok) ++cp_priced[cpi];
          else ++cp_unpriced[cpi];
        }
      }
    }
    nlohmann::json unpriced_reasons = nlohmann::json::array();
    for (const auto& ev : scratch.evaluated) {
      if (ev.plan) {
        if (!ev.ok && !ev.pruned && unpriced_reasons.size() < 32) {
          std::string vram_reason;
          std::string budget_reason;
          const std::string row_needle = "rows=" + std::to_string(ev.plan->rows_per_pass) + " ";
          for (const auto& vs : cold_rep.scopes_skipped_for_vram) {
            if (vs.find(row_needle) != std::string::npos) {
              vram_reason = vs;
              break;
            }
          }
          for (const auto& bs : cold_rep.scopes_skipped_for_budget) {
            const bool matches_kernel = !bs.scope.kernel.empty() && ev.missing.find(bs.scope.kernel) != std::string::npos;
            const bool matches_cpu = (bs.scope.device != interfaces::WorkStage::Device::cpu) ||
                                     (ev.plan->cold_path != interfaces::ColdExpertPath::gpu_reads_ram);
            if ((matches_kernel || matches_cpu) && ev.plan->rows_per_pass >= bs.rows) {
              budget_reason = bs.scope_label + " (stop_work=" + std::to_string(bs.stop_work) +
                              ", est_ms=" + std::to_string(bs.estimated_single_call_ms) + ")";
              break;
            }
          }
          unpriced_reasons.push_back({
              {"experts_per_layer", ev.plan->experts_per_layer},
              {"rows_per_pass", ev.plan->rows_per_pass},
              {"cold_path", int(ev.plan->cold_path)},
              {"order", int(ev.plan->order)},
              {"missing", ev.missing},
              {"vram_skipped_scope", vram_reason},
              {"budget_skipped_scope", budget_reason},
          });
        }
      }
    }
    units_json.push_back({
        {"unit_idx", u.idx},
        {"label", u.label},
        {"batch", int(u.batch)},
        {"rows", u.rows},
        {"context_length", u.ctx},
        {"draft_tokens", u.drafts},
        {"requests", std::move(reqs_j)},
        {"hit", hit},
        {"no_plan_reason", plan::no_plan_reason_name(res.picked.no_plan)},
        {"optimality", plan::optimality_status_name(res.picked.optimality)},
        {"implementation", single_domain.plain_mode ? "plain" : "compiled"},
        {"run_price_mode", scratch.picked_sampled ? "sampled" : "exact"},
        {"sampled", scratch.picked_sampled},
        {"candidates_evaluated", int(scratch.evaluated.size())},
        {"candidates_priced", n_priced_ok},
        {"cold_path_counts",
         {{"gpu_reads_ram", {{"priced", cp_priced[0]}, {"unpriced", cp_unpriced[0]}}},
          {"gpu_and_cpu", {{"priced", cp_priced[1]}, {"unpriced", cp_unpriced[1]}}},
          {"cpu", {{"priced", cp_priced[2]}, {"unpriced", cp_unpriced[2]}}}}},
        {"unpriced_reasons", std::move(unpriced_reasons)},
        {"lookup_ns", res.lookup_ns},
        {"lookup_ms", res.lookup_ns / 1e6},
        {"steps_taken", scratch.steps_taken},
        {"op_count", scratch.op_count},
        {"pruned_count", scratch.pruned_count},
        {"exposed_transfers", scratch.winner_exposed_transfers},
        {"hidden_transfers", scratch.winner_hidden_transfers},
        {"chosen", std::move(chosen_j)},
        {"move_out_ms", exact_mo},
        {"pass_ms", exact_pa},
        {"move_back_ms", exact_mb},
        {"total_ms", exact_tot},
        {"noise_ms", exact_noise},
        {"picked_total_ms", scratch.picked_total_ms},
        {"runner_up", std::move(ru_j)},
        {"runner_up_lo", ru_lo},
        {"runner_up_hi", ru_hi},
        {"runner_up_reason", ru_reason},
        {"n_passes", exact_n_passes},
    });
    std::printf(
        "  UNIT %d %-26s: hit=%s opt=%s total=%.4f ms (mo=%.3f+pa=%.3f+mb=%.3f, noise=%.4f) steps=%d ops=%d pruned=%d lookup=%.1f ns\n",
        u.idx, u.label, hit ? "yes" : "NO", plan::optimality_status_name(res.picked.optimality), exact_tot, exact_mo,
        exact_pa, exact_mb, exact_noise, scratch.steps_taken, scratch.op_count, scratch.pruned_count, res.lookup_ns);
    std::fflush(stdout);
  }

  // Real short GPU forward pass (only when FLYX_STEP4_FULL_BENCH=1).
  uint64_t router_pairs = 0, router_cold = 0, router_cpu_cold = 0;
  double router_resident = 0.0, router_hit_pct = 100.0;
  if (run_full_bench) {
    Session sess(engine.get());
    std::string serr;
    if (sess.init(&serr)) {
      const int vocab = std::max(256, model.desc().vocab);
      GenerateRequest req;
      req.prompt.resize(512);
      for (size_t i = 0; i < req.prompt.size(); ++i) req.prompt[i] = int32_t((i * 31 + 11) % (vocab - 10) + 5);
      req.max_new_tokens = 64;
      req.ignore_eos = true;
      req.sampling.temperature = 0.0f;
      GenerateResult gr;
      if (generate(sess, req, TextSink(), &gr, &serr) == 0 && api->plan_facts) {
        flyx_plan_facts pf{};
        if (api->plan_facts(bm, &pf) == 0) {
          router_pairs = pf.decode_pairs;
          router_cold = pf.decode_cold;
          router_cpu_cold = pf.decode_cold_cpu_path;
          router_resident = pf.resident;
          if (router_pairs > 0) {
            router_hit_pct = 100.0 * double(router_pairs - std::min(router_pairs, router_cold)) / double(router_pairs);
          }
        }
      }
    }
  }

  // Serialize facts JSON completely for offline brute-force optimum comparison and SUMMARY.md.
  nlohmann::json ldims_j = nlohmann::json::array();
  for (const auto& d : layer_dims) ldims_j.push_back(dims_to_json(d));
  nlohmann::json lstatic_j = nlohmann::json::array();
  for (const auto& ls : baked.layer_static) {
    lstatic_j.push_back({{"experts", ls.experts},
                         {"top_k", ls.top_k},
                         {"kv_bytes_per_pos", ls.kv_bytes_per_pos},
                         {"sliding_window", ls.sliding_window},
                         {"write_kv_to_host", ls.write_kv_to_host},
                         {"weight_on_disk", ls.weight_on_disk},
                         {"weight_pageable_host", ls.weight_pageable_host},
                         {"stream_weight_bytes", opt_double_json(ls.stream_weight_bytes)},
                         {"host_staging_bytes", opt_double_json(ls.host_staging_bytes)},
                         {"disk_read_bytes", opt_double_json(ls.disk_read_bytes)},
                         {"has_host_kv_copy", ls.has_host_kv_copy},
                         {"host_kv_copy_bytes_per_pos", ls.host_kv_copy_bytes_per_pos}});
  }
  nlohmann::json r0_j = nlohmann::json::array();
  for (const auto& r : baked.residency) {
    r0_j.push_back({{"dense_on_device", r.dense_on_device},
                    {"resident_experts", r.resident_experts},
                    {"kv_device_positions", r.kv_device_positions}});
  }
  nlohmann::json sess_kv_j = nlohmann::json::array();
  for (size_t sid = 0; sid < baked.session_kv_layouts.size(); ++sid) {
    sess_kv_j.push_back({{"session_id", uint64_t(sid)},
                         {"kv_device_positions", baked.session_kv_layouts[sid]},
                         {"kv_mirror_to_host", baked.session_kv_mirror_to_host[sid]},
                         {"host_copy_width", baked.session_kv_host_copy_bytes_per_pos[sid]}});
  }
  nlohmann::json pcie_j = nlohmann::json::array();
  for (const auto& ms : cold_speed.measurement_series) {
    if (ms.varies != plan::MeasurementSeries::Varies::bytes) continue;
    for (const auto& p : ms.points) {
      pcie_j.push_back({{"batch", ms.batch == plan::BatchKind::fused_decode ? "fused_decode" : "single"},
                        {"direction", plan::device_name(ms.device)},
                        {"memory_class", ms.host_memory_class == plan::HostMemoryClass::pinned ? "pinned" : "pageable"},
                        {"bytes", p.bytes},
                        {"min_ms", p.min_ms},
                        {"max_ms", p.max_ms},
                        {"gbps", p.max_ms > 0 ? p.bytes / (p.max_ms * 1e6) : 0.0}});
    }
  }
  nlohmann::json res_j = nlohmann::json::array();
  for (const auto& rs : cold_speed.residency_series) {
    for (const auto& p : rs.points) {
      res_j.push_back({{"direction", rs.direction == plan::ResidencySeries::Direction::shrink ? "shrink" : "grow"},
                       {"bytes", p.bytes},
                       {"min_ms", p.min_ms},
                       {"max_ms", p.max_ms},
                       {"gbps", p.max_ms > 0 ? p.bytes / (p.max_ms * 1e6) : 0.0}});
    }
  }
  nlohmann::json bp_j = nlohmann::json::array();
  for (const auto& bp : cold_rep.branch_points) {
    bp_j.push_back({{"scope", bp.scope}, {"kind", bp.kind}, {"axis", bp.axis}, {"threshold", bp.threshold},
                    {"cap_bytes", bp.capacity_bytes}, {"lo_bytes", bp.lo_bytes}, {"hi_bytes", bp.hi_bytes},
                    {"split", bp.scope_split}});
  }
  nlohmann::json lin_j = nlohmann::json::array();
  for (const auto& lc : cold_rep.copy_linearity_checks) {
    lin_j.push_back({{"direction", plan::device_name(lc.direction)},
                     {"memory_class", lc.memory_class == plan::HostMemoryClass::pinned ? "pinned" : "pageable"},
                     {"lo_bytes", lc.lo_bytes},
                     {"mid_bytes", lc.mid_bytes},
                     {"hi_bytes", lc.hi_bytes},
                     {"alpha_ms", lc.alpha_ms},
                     {"beta_gbps", lc.beta_gbps},
                     {"mid_measured_ms", lc.mid_measured_ms},
                     {"mid_predicted_ms", lc.mid_predicted_ms},
                     {"rel_error_pct", lc.rel_error_pct}});
  }
  nlohmann::json rdelta_j = nlohmann::json::array();
  for (const auto& rd : cold_rep.residency_deltas) {
    rdelta_j.push_back({{"direction", rd.direction == plan::ResidencySeries::Direction::shrink ? "shrink" : "grow"},
                        {"bytes", rd.bytes},
                        {"pages", rd.pages},
                        {"host_mirror_present", rd.host_mirror_present},
                        {"min_ms", rd.min_ms},
                        {"max_ms", rd.max_ms},
                        {"remap_and_pub_est_ms", rd.remap_and_pub_est_ms},
                        {"graph_invalidations", rd.graph_invalidations},
                        {"sample_count", rd.sample_count}});
  }
  nlohmann::json cram_j = nlohmann::json::array();
  for (const auto& cp : cold_rep.concurrent_ram_profiles) {
    cram_j.push_back({{"memory_class", cp.memory_class == plan::HostMemoryClass::pinned ? "pinned" : "pageable"},
                      {"cpu_threads", cp.cpu_threads},
                      {"probe_bytes", cp.probe_bytes},
                      {"cpu_solo_gbps", cp.cpu_solo_bytes_per_ms / 1e6},
                      {"dma_h2d_solo_gbps", cp.dma_h2d_solo_bytes_per_ms / 1e6},
                      {"dma_d2h_solo_gbps", cp.dma_d2h_solo_bytes_per_ms / 1e6},
                      {"concurrent_cpu_gbps", cp.concurrent_cpu_bytes_per_ms / 1e6},
                      {"concurrent_dma_h2d_gbps", cp.concurrent_dma_h2d_bytes_per_ms / 1e6},
                      {"concurrent_dma_d2h_gbps", cp.concurrent_dma_d2h_bytes_per_ms / 1e6},
                      {"concurrent_h2d_with_d2h_gbps", cp.concurrent_h2d_with_d2h_bytes_per_ms / 1e6},
                      {"concurrent_d2h_with_h2d_gbps", cp.concurrent_d2h_with_h2d_bytes_per_ms / 1e6},
                      {"sample_count", cp.sample_count},
                      {"scope", cp.scope}});
  }
  nlohmann::json gw_j = nlohmann::json::array();
  for (int32_t i = 0; i < sw.n_graph_widths && i < 16; ++i) gw_j.push_back(sw.graph_widths[i]);
  nlohmann::json sr_j = nlohmann::json::array();
  for (int32_t i = 0; i < sw.n_stage_ranges && i < 24; ++i) {
    sr_j.push_back({{"stage_id", sw.stage_ranges[i].stage_id},
                    {"kernel_name", sw.stage_ranges[i].kernel_name},
                    {"row_lo", sw.stage_ranges[i].row_lo},
                    {"row_hi", sw.stage_ranges[i].row_hi}});
  }
  nlohmann::json mrows_j = nlohmann::json::object();
  for (const auto& ms : cold_speed.measurement_series) {
    if (ms.batch != plan::BatchKind::single || ms.varies == plan::MeasurementSeries::Varies::bytes || ms.kernel.empty()) {
      continue;
    }
    auto& arr = mrows_j[ms.kernel];
    if (!arr.is_array()) arr = nlohmann::json::array();
    std::vector<int> rs;
    for (const auto& v : arr) rs.push_back(v.get<int>());
    if (ms.varies == plan::MeasurementSeries::Varies::context_length && ms.fixed_rows > 0) {
      rs.push_back(ms.fixed_rows);
    } else {
      for (const auto& p : ms.points) {
        if (p.rows > 0) rs.push_back(p.rows);
      }
    }
    std::sort(rs.begin(), rs.end());
    rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
    arr = rs;
  }
  std::vector<int> sup_cp_i, sup_ord_i;
  for (const auto cp : supported_cps) sup_cp_i.push_back(int(cp));
  for (const auto ord : supported_orders) sup_ord_i.push_back(int(ord));
  const double worst_sum_diff = [&]() {
    double wd = 0.0;
    for (const auto& sc : cold_rep.stage_sum_checks) wd = std::max(wd, sc.max_sum_diff_ms);
    return wd;
  }();

  nlohmann::json budget_skipped_j = nlohmann::json::array();
  for (const auto& bs : cold_rep.scopes_skipped_for_budget) {
    budget_skipped_j.push_back({{"scope", bs.scope_label},
                                {"stop_work", bs.stop_work},
                                {"last_measured_work", bs.last_measured_work},
                                {"last_single_call_ms", bs.last_single_call_ms},
                                {"estimated_single_call_ms", bs.estimated_single_call_ms},
                                {"rows", bs.rows},
                                {"context_pos", bs.context_pos}});
  }
  const nlohmann::json facts = {
      {"model_name", opts.cache_id.model_id},
      {"model_path", model_path},
      {"gguf_bytes", std::filesystem::file_size(model_path)},
      {"n_layers", n_layers},
      {"max_ctx", ctx_max},
      {"w_max", w_max},
      {"cache_dir", cache_dir},
      {"startup_cache_key", exec::startup_cache_key(opts.cache_id)},
      {"model_startup_cache_key", exec::model_startup_cache_key(opts.cache_id)},
      {"weight_dtype", int(w_dt)},
      {"compute_dtype", int(FLYX_DT_BF16)},
      {"kv_dtype", int(kv_dt)},
      {"buffer_count", buf_count},
      {"residency_unit_bytes", single_expert_bytes * double(std::max(1, n_layers))},
      {"legal_widths", legal_widths},
      {"legal_fused_widths", legal_fused_widths},
      {"supported_cold_paths", sup_cp_i},
      {"supported_orders", sup_ord_i},
      {"layer_by_layer_offered", false},
      {"layer_by_layer_omitted_reason", layer_by_layer_omitted_reason},
      {"opened_cold_path", int(obs_cold)},
      {"opened_cold_path_name", opened_cold_path_name},
      {"opened_cold_path_source", opened_cold_path_source},
      {"ordered_device_peak_checked", ordered_peak_violations == 0},
      {"hw",
       {{"gpu_name", dev_info.name},
        {"sm_major", dev_info.sm_major},
        {"sm_minor", dev_info.sm_minor},
        {"sm_count", dev_info.sm_count},
        {"vram_total_bytes", mem_info.total},
        {"vram_free_after_load_bytes", mem_info.free},
        {"gpu_l2_bytes", sw.gpu_l2_cache_bytes},
        {"cpu_l3_bytes", sw.cpu_l3_cache_bytes},
        {"gdn_round_max_rows", sw.gdn_round_max_rows},
        {"attn_decode_max_rows", sw.attn_decode_max_rows},
        {"moe_prefill_min_rows", sw.moe_prefill_min_rows}}},
      {"plain",
       {{"vram_used_bytes", mem_info.total - mem_info.free},
        {"weights_bytes", snap.load_estimate ? snap.load_estimate->weights_bytes : 0},
        {"offload_pinned_bytes", snap.load_estimate ? snap.load_estimate->offload_pinned_bytes : 0},
        {"offload_pageable_bytes", snap.load_estimate ? snap.load_estimate->offload_pageable_bytes : 0},
        {"seq_vram_bytes", snap.seq_size ? snap.seq_size->device : 0},
        {"seq_host_bytes", snap.seq_size ? snap.seq_size->host : 0},
        {"experts_per_layer", gpu_experts},
        {"n_experts", max_experts_any},
        {"top_k", !minfo.layers.empty() ? minfo.layers[0].top_k : 0},
        {"cold_path", int(obs_cold)},
        {"order", int(obs_order)},
        {"pass_rows", baked.shared_row_buffers},
        {"kv_layers", kv_layers_count},
        {"layer_types", std::move(layer_facts_json)}}},
      {"startup_metrics",
       {{"cold_ok", cold_ok},
        {"cold_wall_ms", cold_rep.startup_measurement_ms},
        {"warm_ok", warm_ok},
        {"warm_wall_ms", warm_rep.startup_measurement_ms},
        {"scopes_measured", cold_rep.scopes_measured},
        {"scopes_reused", warm_rep.scopes_reused_from_cache},
        {"n_series", int(cold_speed.measurement_series.size())},
        {"n_contradictions", int(cold_rep.contradictions.size())},
        {"n_missing", int(cold_rep.missing_scopes.size())},
        {"n_vram_skipped", int(cold_rep.scopes_skipped_for_vram.size())},
        {"scopes_skipped_for_vram", cold_rep.scopes_skipped_for_vram},
        {"n_budget_skipped", int(cold_rep.scopes_skipped_for_budget.size())},
        {"scopes_skipped_for_budget", std::move(budget_skipped_j)},
        {"event_overhead_ms", cold_rep.event_overhead_ms},
        {"graph_capture_ms", plan::is_measured_fixed_cost(cold_speed.graph_capture_ms) ? cold_speed.graph_capture_ms.value : 0.0},
        {"stage_sum_checks", int(cold_rep.stage_sum_checks.size())},
        {"stage_sum_worst_diff_ms", worst_sum_diff},
        {"pcie_points", std::move(pcie_j)},
        {"copy_linearity_checks", std::move(lin_j)},
        {"residency_points", std::move(res_j)},
        {"residency_deltas", std::move(rdelta_j)},
        {"concurrent_ram_profiles", std::move(cram_j)},
        {"signature_classes", cold_rep.signature_classes},
        {"crossover_probes", std::move(crossover_j)},
        {"backend_graph_widths", std::move(gw_j)},
        {"backend_stage_ranges", std::move(sr_j)},
        {"measured_rows_by_kernel", std::move(mrows_j)},
        {"branch_points", std::move(bp_j)},
        {"router_obs",
         {{"decode_pairs", router_pairs},
          {"decode_cold", router_cold},
          {"decode_cold_cpu_path", router_cpu_cold},
          {"resident", router_resident},
          {"hit_rate_pct", router_hit_pct}}}}},
      {"prices_metrics",
       {{"build_ms", tbl_metrics.last_build_ms},
        {"raw_candidates", snap_tbl->single ? int(snap_tbl->single->candidates.size()) : 0},
        {"merged_candidates", int(single_merged)},
        {"program_count", int(single_progs)},
        {"memory_bytes", single_mem},
        {"fused_stay_candidates", [&]() {
           size_t c = 0;
           if (snap_tbl->fused) {
             for (const auto& v : snap_tbl->fused->fused_stay_by_rows) c += v.size();
           }
           return int(c);
         }()},
        {"fused_move_candidates", [&]() {
           size_t c = 0;
           if (snap_tbl->fused) {
             for (const auto& v : snap_tbl->fused->fused_move_by_rows) c += v.size();
           }
           return int(c);
         }()},
        {"lookup_bench",
         {{"dec1",
           {{"p50_ns", bench_dec1.p50_ns},
            {"p99_ns", bench_dec1.p99_ns},
            {"worst_ns", bench_dec1.worst_ns},
            {"newly_published_p50_ns", bench_dec1.newly_published_p50_ns},
            {"newly_published_worst_ns", bench_dec1.newly_published_worst_ns},
            {"op_count", bench_dec1.op_count},
            {"steps_taken", bench_dec1.steps_taken},
            {"pruned_count", bench_dec1.pruned_count},
            {"unit_price_ms", bench_dec1.unit_price_ms},
            {"unit_price_ratio_pct", bench_dec1.unit_price_ratio_pct},
            {"newly_published_ratio_pct", bench_dec1.newly_published_ratio_pct},
            {"allocs", bench_dec1.allocs}}},
          {"dec8",
           {{"p50_ns", bench_dec8.p50_ns},
            {"p99_ns", bench_dec8.p99_ns},
            {"worst_ns", bench_dec8.worst_ns},
            {"newly_published_p50_ns", bench_dec8.newly_published_p50_ns},
            {"op_count", bench_dec8.op_count},
            {"unit_price_ms", bench_dec8.unit_price_ms},
            {"unit_price_ratio_pct", bench_dec8.unit_price_ratio_pct},
            {"allocs", bench_dec8.allocs}}},
          {"pf8k",
           {{"p50_ns", bench_pf8k.p50_ns},
            {"p99_ns", bench_pf8k.p99_ns},
            {"worst_ns", bench_pf8k.worst_ns},
            {"newly_published_p50_ns", bench_pf8k.newly_published_p50_ns},
            {"op_count", bench_pf8k.op_count},
            {"unit_price_ms", bench_pf8k.unit_price_ms},
            {"unit_price_ratio_pct", bench_pf8k.unit_price_ratio_pct},
            {"allocs", bench_pf8k.allocs}}},
          {"pf32k",
           {{"p50_ns", bench_pf32k.p50_ns},
            {"p99_ns", bench_pf32k.p99_ns},
            {"worst_ns", bench_pf32k.worst_ns},
            {"newly_published_p50_ns", bench_pf32k.newly_published_p50_ns},
            {"op_count", bench_pf32k.op_count},
            {"unit_price_ms", bench_pf32k.unit_price_ms},
            {"unit_price_ratio_pct", bench_pf32k.unit_price_ratio_pct},
            {"allocs", bench_pf32k.allocs}}},
          {"fused",
           {{"p50_ns", bench_fused.p50_ns},
            {"p99_ns", bench_fused.p99_ns},
            {"worst_ns", bench_fused.worst_ns},
            {"newly_published_p50_ns", bench_fused.newly_published_p50_ns},
            {"op_count", bench_fused.op_count},
            {"unit_price_ms", bench_fused.unit_price_ms},
            {"unit_price_ratio_pct", bench_fused.unit_price_ratio_pct},
            {"allocs", bench_fused.allocs}}}}}}},
      {"layer_dims", std::move(ldims_j)},
      {"baked_state",
       {{"cpu_threads", baked.cpu_threads},
        {"shared_row_buffers", baked.shared_row_buffers},
        {"start_candidate_id", baked.start_candidate_id ? *baked.start_candidate_id : ""},
        {"end_candidate_id", baked.end_candidate_id ? *baked.end_candidate_id : ""},
        {"split_rules",
         {{"max_rows", baked.split_rules.max_rows},
          {"max_snap_lag", baked.split_rules.max_snap_lag},
          {"align", baked.split_rules.align},
          {"base_chunk", baked.split_rules.base_chunk},
          {"fresh_cut", baked.split_rules.fresh_cut},
          {"fresh_last", baked.split_rules.fresh_last}}},
        {"layer_static", std::move(lstatic_j)},
        {"r0_residency", std::move(r0_j)},
        {"session_kv_layouts", std::move(sess_kv_j)}}},
      {"quotes", std::move(quotes_json)},
      {"units", std::move(units_json)},
  };

  std::ofstream ff(facts_path);
  if (!ff) {
    std::fprintf(stderr, "Cannot write %s\n", facts_path.c_str());
    return 1;
  }
  ff << facts.dump(2) << "\n";
  if (auto* tw = engine->plan_trace_writer()) {
    tw->close();
  } else {
    // FLYX_USE_NEW_PLANNER=0 during load disables engine->plan_trace_writer(); record dry-run ruling summary to trace_path.
    std::ofstream tf(trace_path, std::ios::app);
    if (tf) {
      tf << nlohmann::json({{"event", "dryrun_capability_filter"},
                            {"model", std::filesystem::path(model_path).filename().string()},
                            {"speculative", speculative},
                            {"kv_method", eo.kv_method},
                            {"backend_options", eo.backend_options},
                            {"orders_offered", {"pass_by_pass"}},
                            {"layer_by_layer_offered", false},
                            {"layer_by_layer_omitted_reason", layer_by_layer_omitted_reason},
                            {"opened_cold_path", opened_cold_path_name},
                            {"opened_cold_path_source", opened_cold_path_source},
                            {"ordered_device_peak_checked", ordered_peak_violations == 0},
                            {"n_budget_skipped", cold_rep.scopes_skipped_for_budget.size()}}).dump()
         << "\n";
    }
  }
  std::printf("[DRYRUN DONE] cold=%.2fms warm=%.2fms merged=%zu progs=%zu allocs=(%llu,%llu,%llu) router_hit=%.2f%%\n",
              cold_rep.startup_measurement_ms, warm_rep.startup_measurement_ms,
              single_merged, single_progs, static_cast<unsigned long long>(bench_dec1.allocs),
              static_cast<unsigned long long>(bench_pf8k.allocs), static_cast<unsigned long long>(bench_fused.allocs),
              router_hit_pct);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--dryrun") {
    bool speculative = true;
    if (std::getenv("FLYX_SPECULATIVE") && std::string(std::getenv("FLYX_SPECULATIVE")) == "0") {
      speculative = false;
    }
    std::string backend_opts;
    std::string kv_method = "auto";
    std::vector<std::string> pos;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--no-spec") {
        speculative = false;
      } else if (a == "--backend-opt" && i + 1 < argc) {
        if (!backend_opts.empty()) backend_opts += ',';
        backend_opts += argv[++i];
      } else if (a == "--kv-method" && i + 1 < argc) {
        kv_method = argv[++i];
      } else {
        pos.emplace_back(a);
      }
    }
    if (pos.size() < 4) {
      std::fprintf(stderr,
                   "usage: %s --dryrun [--no-spec] [--backend-opt <opt>] [--kv-method <m>] <model.gguf> <cache_dir> "
                   "<trace.jsonl> <facts.json>\n",
                   argv[0]);
      return 2;
    }
    return run_dryrun(pos[0], pos[1], pos[2], pos[3], speculative, backend_opts, kv_method);
  }
  if (argc >= 2 && std::string(argv[1]) == "--overhead") {
    if (argc < 4) {
      std::fprintf(stderr, "usage: %s --overhead <model.gguf> <on|off> [<seed>]\n", argv[0]);
      return 2;
    }
    const bool on = (std::string(argv[3]) == "on" || std::string(argv[3]) == "1");
    const uint64_t seed = (argc >= 5) ? std::strtoull(argv[4], nullptr, 10) : 42ull;
    return run_overhead_check(argv[2], on, seed);
  }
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
    plan::MemoryTable mem_table(make_shadow_observed_sizing(snap),
                                shadow_memory_entries(snap),
                                shadow_memory_size_calculator(snap), {},
                                /*shadow_only=*/true);
    const int strata_from = snap.seq_layout ? snap.seq_layout->strata_from : 0;
    const plan::QuoteRequest qreq = make_shadow_quote_request(snap, strata_from);
    const auto live_snap = make_shadow_available_memory(snap);
    std::string qerr;
    if (mem_table.memory_needed(qreq, live_snap, &qerr).has_value()) {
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

  // Rule 11: only widths of admitted candidates are measured (Section 3 & 11b Rule 11).
  int admitted_w_max = baked.shared_row_buffers;
  for (const auto& c : candidates) {
    admitted_w_max = std::max(admitted_w_max, c.rows_per_pass);
  }
  w_max = admitted_w_max;

  exec::TransferProbeSizes t_sizes;
  t_sizes.tiny_activation_bytes = 4096.0;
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
    req.context_pos = std::max(0, context_pos);
    req.repeats = (repeats == 2) ? 2 : std::max(3, repeats);
    req.force_round = (rows <= FLYX_MAX_ROWS) ? 1 : 0;
    req.fused = 1;
    const bool single_stage = (expected_stage_ids.size() == 1);
    if (single_stage && expected_stage_ids[0] == "moe_merge") {
      req.bypass_cold_cpu = 2;
      if (context_pos < 0) req.context_pos = -context_pos;
    } else if (single_stage && expected_stage_ids[0] == "moe_gpu_act") {
      req.bypass_cold_cpu = 3;
    } else if (single_stage && expected_stage_ids[0] == "moe_gpu" && context_pos < 0) {
      req.bypass_cold_cpu = 10 + (-context_pos);
      req.context_pos = 0;
    } else {
      req.bypass_cold_cpu = 1;
    }
    req.probe_max_ctx = std::max(512, req.context_pos + rows + FLYX_MAX_ROWS + 64);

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
      if (out.stages[i].executed_kernel[0]) st.executed_kernel = out.stages[i].executed_kernel;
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
  opts.budget_ms = 240000.0;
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

  // Section 5 R5 equal-workload crossover probes (only when FLYX_STEP4_FULL_BENCH=1).
  const bool run_full_bench = (std::getenv("FLYX_STEP4_FULL_BENCH") && std::string(std::getenv("FLYX_STEP4_FULL_BENCH")) == "1");
  nlohmann::json crossover_j = nlohmann::json::array();
  if (run_full_bench && flyx_backend_has_startup_probe(api) && api->startup_measure_stages) {
    auto probe_block_pair = [&](int blk_idx, const std::string& blk_label, int r_lo, int fr_lo, int r_hi, int fr_hi,
                                const std::string& pair_label, bool plus_one_lo) {
      auto call_one = [&](int rows, int force_round) -> flyx_startup_stages_result {
        flyx_startup_stage_req req{};
        req.block_index = blk_idx;
        req.rows = rows;
        req.context_pos = 0;
        req.repeats = 3;
        req.force_round = force_round;
        req.fused = 1;
        req.bypass_cold_cpu = 1;
        req.probe_max_ctx = std::max(512, rows + FLYX_MAX_ROWS + 64);
        flyx_startup_stages_result out{};
        (void)api->startup_measure_stages(bm, &req, &out);
        return out;
      };
      const auto lo = call_one(r_lo, fr_lo);
      const auto hi = call_one(r_hi, fr_hi);
      flyx_startup_stages_result one{};
      if (plus_one_lo) one = call_one(1, 1);
      if (lo.ok && hi.ok && (!plus_one_lo || one.ok)) {
        const double lo_min = lo.block_min_ms + (plus_one_lo ? one.block_min_ms : 0.0);
        const double lo_max = lo.block_max_ms + (plus_one_lo ? one.block_max_ms : 0.0);
        crossover_j.push_back({
            {"block_index", blk_idx},
            {"block_label", blk_label},
            {"pair", pair_label},
            {"lo_rows", r_lo},
            {"lo_force_round", fr_lo},
            {"hi_rows", r_hi},
            {"hi_force_round", fr_hi},
            {"plus_one_lo", plus_one_lo},
            {"lo_min_ms", lo_min},
            {"lo_max_ms", lo_max},
            {"hi_min_ms", hi.block_min_ms},
            {"hi_max_ms", hi.block_max_ms},
            {"hi_over_lo_ratio", lo_max > 0.0 ? hi.block_max_ms / lo_max : 0.0},
        });
      }
    };
    const flyx_model_desc& desc = model.desc();
    std::vector<std::pair<int, std::string>> rep_blocks;
    auto add_rep = [&](int bi, const std::string& lbl) {
      if (bi < 0) return;
      for (const auto& p : rep_blocks) {
        if (p.first == bi) return;
      }
      rep_blocks.emplace_back(bi, lbl);
    };
    for (const auto& ld : minfo.layers) {
      if (ld.mixer_block >= 0) {
        const auto k = desc.blocks[ld.mixer_block].kind;
        if (k == FLYX_BLOCK_GDN) add_rep(ld.mixer_block, "gdn");
        else if (k == FLYX_BLOCK_ATTN && ld.is_qsa) add_rep(ld.mixer_block, "attn_qsa");
        else if (k == FLYX_BLOCK_ATTN && ld.dims.sliding_window > 0) add_rep(ld.mixer_block, "attn_window");
        else if (k == FLYX_BLOCK_ATTN) add_rep(ld.mixer_block, "attn_full");
        else if (k == FLYX_BLOCK_REL_ATTN) add_rep(ld.mixer_block, "rel_attn");
      }
      if (ld.ffn_block >= 0) {
        const auto k = desc.blocks[ld.ffn_block].kind;
        if (k == FLYX_BLOCK_MOE) add_rep(ld.ffn_block, "moe");
        else if (k == FLYX_BLOCK_MLP) add_rep(ld.ffn_block, "mlp");
      }
    }
    for (const auto& [bi, lbl] : rep_blocks) {
      // Equal-workload both-sides probes at r=8 and r=16 (round vs prefill on identical rows).
      probe_block_pair(bi, lbl, 8, 1, 8, 0, "8_round_vs_8_prefill", false);
      probe_block_pair(bi, lbl, 8, 1, 9, 0, "8_vs_9", false);
      probe_block_pair(bi, lbl, 16, 1, 16, 0, "16_round_vs_16_prefill", false);
      probe_block_pair(bi, lbl, 16, 1, 17, 0, "16_vs_17", false);
      probe_block_pair(bi, lbl, 31, 0, 32, 0, "31_vs_32", false);
      if (lbl == "moe") {
        // Explicit equal-workload 31+1 vs 32 discontinuity for MoE staged projection switch.
        probe_block_pair(bi, lbl, 31, 0, 32, 0, "31_plus_1_vs_32", true);
      }
    }
  }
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
