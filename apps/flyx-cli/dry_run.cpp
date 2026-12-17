// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx dry-run MODEL [options]: pure-CPU, zero-weight-read ModelTree + UnifiedPlanner JSON export.
#include "apps/flyx-cli/dry_run.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "apps/common/numbers.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/modelfile/modelfile.h"
#include "core/os/path.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/pool_layout.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/step_work.h"
#include "core/plan/stream_arena.h"
#include "core/plan/unified_planner.h"
#include "nlohmann/json.hpp"

namespace flyx::dry_run {
namespace {

using nlohmann::json;

constexpr uint64_t kGiB = 1ull << 30;
constexpr double kBytesPerMsToGbps = 1e-6;  // (bytes / ms) / 1e6 = GB/s (SI decimal, matching hardware_probe_registry)

struct Options {
  std::string model;
  std::vector<std::string> drafter_files;
  std::vector<std::string> shards;
  std::string drafter_mode = "auto";
  std::string hw_profile;
  std::string out_file;

  int64_t kv_pos = 0;
  int prefill_rows = 4096;
  int decode_tokens = 256;
  int64_t max_ctx = 0;  // 0 = auto
  int kv_bits = 0;      // 0 = model default, 8 = FP8, 16 = FP16/BF16

  double vram_gib = 14.0;
  double pinned_gib = 10.0;
  double ram_gib = 24.0;

  double pcie_h2d_gbps = 50.0;
  double pcie_d2h_gbps = 46.0;
  double stage_bw_gbps = 28.0;
  double ddr_bw_gbps = 0.0;  // 0 = derived from rates
  double disk_bw_gbps = 6.5;
  double hbm_bw_gbps = 800.0;
  double compute_tflops = 0.0;  // 0 = HBM * 200 roofline seed

  bool pcie_h2d_set = false;
  bool pcie_d2h_set = false;
  bool stage_bw_set = false;
  bool hbm_bw_set = false;

  int max_sub_rows = 16384;
  int expert_group = 0;  // 0 = auto (1 with ModelTree, 8 otherwise)
  bool single_copy = false;
};

[[noreturn]] void usage(bool asked) {
  std::fprintf(
      asked ? stdout : stderr,
      "usage: flyx dry-run MODEL [options]\n"
      "  Metadata-only (zero-GPU, zero-weight-read) ModelTree + UnifiedPlanner JSON export.\n"
      "  MODEL                a local .gguf or .flyx file\n"
      "  --kv-pos N           existing KV positions before prefill (default 0)\n"
      "  --prefill N          prompt rows to prefill (default 4096; 0 = decode-only)\n"
      "  --decode N           decode tokens to project after prefill (default 256)\n"
      "  --ctx N              session max context capacity (default max(kv_pos+prefill+decode, 4096))\n"
      "  --kv 8|16            KV cache precision: 8 (FP8) or 16 (FP16); default follows model\n"
      "  --drafter MODE       drafter mode (auto, none, mtp, dflash2, dspark, ...; default auto)\n"
      "  --drafter-file FILE  companion drafter file (repeatable)\n"
      "  --shard FILE         extra model shard or PLE file (repeatable; also --ple-file)\n"
      "  --vram GIB           usable device VRAM budget in GiB (default 14.0)\n"
      "  --pinned GIB         pinned host RAM budget in GiB (default 10.0)\n"
      "  --ram GIB            total private host RAM budget in GiB (default 24.0)\n"
      "  --pcie-h2d GBPS      PCIe H2D bandwidth in GB/s (default 50.0)\n"
      "  --pcie-d2h GBPS      PCIe D2H bandwidth in GB/s (default 46.0)\n"
      "  --stage-bw GBPS      CPU pageable->pinned staging bandwidth in GB/s (default 28.0)\n"
      "  --ddr-bw GBPS        explicit Host DDR cap in GB/s (default 0 = derived)\n"
      "  --disk-bw GBPS       disk direct read bandwidth in GB/s (default 6.5)\n"
      "  --hbm-bw GBPS        GPU HBM bandwidth in GB/s (default 800.0)\n"
      "  --compute-tflops T   GPU peak GEMM compute in TFLOP/s (default 0 = HBM*200 seed)\n"
      "  --hw-profile FILE    hw_profile_v3_*.txt file from a prior probe to seed rates\n"
      "  --max-sub-rows N     maximum prefill sub-batch / pass width (default 16384)\n"
      "  --expert-group N     experts per residency group (default 1 with ModelTree, else 8)\n"
      "  --single-copy        model single-copy VRAM-resident experts (0 host mirror)\n"
      "  --out FILE           write JSON trace to FILE (default stdout; also -o)\n");
  std::exit(asked ? 0 : 2);
}

[[noreturn]] void bad_usage(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx dry-run --help)\n", why.c_str());
  std::exit(2);
}

double pos_double_flag(const char* name, const std::string& v, bool allow_zero = false) {
  char* end = nullptr;
  const double d = std::strtod(v.c_str(), &end);
  if (!end || *end != '\0' || !std::isfinite(d) || (allow_zero ? d < 0.0 : d <= 0.0)) {
    bad_usage(std::string("invalid ") + name + " '" + v + "'");
  }
  return d;
}

const char* dtype_name(flyx_dtype dt) {
  switch (dt) {
    case FLYX_DT_BF16: return "bf16";
    case FLYX_DT_F16: return "f16";
    case FLYX_DT_F32: return "f32";
    case FLYX_DT_F64: return "f64";
    case FLYX_DT_I32: return "i32";
    case FLYX_DT_U32: return "u32";
    case FLYX_DT_U8: return "u8";
    case FLYX_DT_I64: return "i64";
    case FLYX_DT_NVFP4: return "nvfp4";
    case FLYX_DT_F8E4M3: return "fp8_e4m3";
    case FLYX_DT_GGML_Q4_0: return "q4_0";
    case FLYX_DT_GGML_Q4_1: return "q4_1";
    case FLYX_DT_GGML_Q5_0: return "q5_0";
    case FLYX_DT_GGML_Q5_1: return "q5_1";
    case FLYX_DT_GGML_Q8_0: return "q8_0";
    case FLYX_DT_GGML_Q2_K: return "q2_k";
    case FLYX_DT_GGML_Q3_K: return "q3_k";
    case FLYX_DT_GGML_Q4_K: return "q4_k";
    case FLYX_DT_GGML_Q5_K: return "q5_k";
    case FLYX_DT_GGML_Q6_K: return "q6_k";
    case FLYX_DT_GGML_IQ2_XXS: return "iq2_xxs";
    case FLYX_DT_GGML_IQ2_XS: return "iq2_xs";
    case FLYX_DT_GGML_IQ2_S: return "iq2_s";
    case FLYX_DT_GGML_IQ3_XXS: return "iq3_xxs";
    case FLYX_DT_GGML_IQ3_S: return "iq3_s";
    case FLYX_DT_GGML_IQ1_S: return "iq1_s";
    case FLYX_DT_GGML_IQ1_M: return "iq1_m";
    case FLYX_DT_GGML_IQ4_NL: return "iq4_nl";
    case FLYX_DT_GGML_IQ4_XS: return "iq4_xs";
    case FLYX_DT_GGML_NVFP4: return "ggml_nvfp4";
    case FLYX_DT_GGML_MXFP4: return "mxfp4";
    case FLYX_DT_GGML_Q2_0: return "q2_0";
  }
  return "unknown";
}

const char* module_kind_name(interfaces::ModuleKind k) {
  using interfaces::ModuleKind;
  switch (k) {
    case ModuleKind::model: return "model";
    case ModuleKind::sequence: return "sequence";
    case ModuleKind::loop: return "loop";
    case ModuleKind::layer: return "layer";
    case ModuleKind::attention: return "attention";
    case ModuleKind::moe: return "moe";
    case ModuleKind::mlp: return "mlp";
    case ModuleKind::expert: return "expert";
    case ModuleKind::embed: return "embed";
    case ModuleKind::head: return "head";
    case ModuleKind::norm: return "norm";
    case ModuleKind::shortconv: return "shortconv";
    case ModuleKind::loop_control: return "loop_control";
    case ModuleKind::residual_mix: return "residual_mix";
    case ModuleKind::drafter: return "drafter";
    case ModuleKind::region: return "region";
    case ModuleKind::gdn: return "gdn";
    case ModuleKind::per_layer_input: return "per_layer_input";
  }
  return "unknown";
}

const char* scope_name(interfaces::ObjectScope s) {
  switch (s) {
    case interfaces::ObjectScope::shared: return "shared";
    case interfaces::ObjectScope::session: return "session";
    case interfaces::ObjectScope::pass: return "pass";
  }
  return "shared";
}

const char* step_kind_name(interfaces::StepKind k) {
  switch (k) {
    case interfaces::StepKind::layer: return "layer";
    case interfaces::StepKind::embed: return "embed";
    case interfaces::StepKind::head: return "head";
    case interfaces::StepKind::drafter_context: return "drafter_context";
    case interfaces::StepKind::drafter_round: return "drafter_round";
  }
  return "layer";
}

const char* keep_name(plan::Keep k) {
  switch (k) {
    case plan::Keep::resident: return "resident";
    case plan::Keep::streamed: return "streamed";
    case plan::Keep::lent: return "lent";
    case plan::Keep::host_read: return "host_read";
  }
  return "streamed";
}

const char* fail_kind_name(plan::ResidencyFailKind fk) {
  switch (fk) {
    case plan::ResidencyFailKind::none: return "none";
    case plan::ResidencyFailKind::vram: return "vram";
    case plan::ResidencyFailKind::pinned: return "pinned";
    case plan::ResidencyFailKind::ram: return "ram";
    case plan::ResidencyFailKind::other: return "other";
  }
  return "other";
}

bool load_hw_profile_file(const std::string& path, plan::HardwareSpeeds* sp, std::string* err) {
  const auto text = interfaces::read_small_file(os::to_path(path), 8192);
  if (!text) {
    if (err) *err = "cannot read hw profile: " + path;
    return false;
  }
  std::istringstream iss(*text);
  std::string line;
  int found = 0;
  while (std::getline(iss, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string k = line.substr(0, eq);
    const std::string v = line.substr(eq + 1);
    double dv = 0.0;
    if (std::sscanf(v.c_str(), "%lf", &dv) != 1 || !std::isfinite(dv) || !(dv > 0.0)) continue;
    if (k == "pcie_h2d_bpms") { sp->pcie_h2d_bytes_per_ms = dv; ++found; }
    else if (k == "pcie_d2h_bpms") { sp->pcie_d2h_bytes_per_ms = dv; ++found; }
    else if (k == "gpu_hbm_bpms") { sp->gpu_hbm_bytes_per_ms = dv; ++found; }
    else if (k == "stage_bpms") { sp->stage_bytes_per_ms = dv; ++found; }
    else if (k == "decode_copy_bpms") { sp->decode_copy_bytes_per_ms = dv; ++found; }
    else if (k == "host_pin_alloc_bpms") { sp->host_pin_alloc_bytes_per_ms = dv; ++found; }
  }
  if (found == 0) {
    if (err) *err = "hw profile contained no recognizable rate keys: " + path;
    return false;
  }
  return true;
}

plan::HardwareSpeeds build_hardware_speeds(const Options& opt, const interfaces::Model& model, std::string* err) {
  plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
  sp.pcie_h2d_bytes_per_ms = opt.pcie_h2d_gbps * 1e6;
  sp.pcie_d2h_bytes_per_ms = opt.pcie_d2h_gbps * 1e6;
  sp.stage_bytes_per_ms = opt.stage_bw_gbps * 1e6;
  sp.decode_copy_bytes_per_ms = std::max(opt.stage_bw_gbps * 1.15, opt.stage_bw_gbps) * 1e6;
  sp.gpu_hbm_bytes_per_ms = opt.hbm_bw_gbps * 1e6;

  if (!opt.hw_profile.empty()) {
    if (!load_hw_profile_file(opt.hw_profile, &sp, err)) return {};
    if (opt.pcie_h2d_set) sp.pcie_h2d_bytes_per_ms = opt.pcie_h2d_gbps * 1e6;
    if (opt.pcie_d2h_set) sp.pcie_d2h_bytes_per_ms = opt.pcie_d2h_gbps * 1e6;
    if (opt.stage_bw_set) {
      sp.stage_bytes_per_ms = opt.stage_bw_gbps * 1e6;
      sp.decode_copy_bytes_per_ms = opt.stage_bw_gbps * 1.15e6;
    }
    if (opt.hbm_bw_set) sp.gpu_hbm_bytes_per_ms = opt.hbm_bw_gbps * 1e6;
  }

  sp.host_read_bytes_per_ms = sp.pcie_h2d_bytes_per_ms * 0.90;
  sp.pcie_mapped_bytes_per_ms = sp.host_read_bytes_per_ms;
  sp.cpu_cold_bytes_per_ms = sp.decode_copy_bytes_per_ms * 0.65;
  sp.cpu_cold_flops_per_ms = sp.cpu_cold_bytes_per_ms * 4.0;

  // Match hardware_probe_registry.cpp roofline seeding when peak compute is not overridden.
  double moe_dilution = 1.0;
  const flyx_model_desc& md = model.desc();
  for (int32_t i = 0; i < md.n_blocks; ++i) {
    if (md.blocks[i].kind == FLYX_BLOCK_MOE && md.blocks[i].moe.n_experts > 1) {
      const double d = double(md.blocks[i].moe.n_experts) / double(std::max(md.blocks[i].moe.top_k, 1));
      moe_dilution = std::max(moe_dilution, d);
    }
  }
  sp.gpu_compute_flops_per_ms =
      opt.compute_tflops > 0.0 ? opt.compute_tflops * 1e9 : sp.gpu_hbm_bytes_per_ms * 200.0;
  sp.gpu_attn_flops_per_ms = sp.gpu_compute_flops_per_ms * 0.75;
  const double peak = sp.gpu_compute_flops_per_ms;
  auto push_anchor = [&](int r, double frac) {
    const int clamped_r = std::clamp(r, 1, 32768);
    if (!sp.gemm_anchors.empty() && sp.gemm_anchors.back().rows >= clamped_r) {
      sp.gemm_anchors.back().flops_per_ms = peak * frac;
    } else {
      sp.gemm_anchors.push_back({clamped_r, peak * frac});
    }
  };
  push_anchor(1, 0.08);
  push_anchor(int(std::llround(16.0 * moe_dilution)), 0.35);
  push_anchor(int(std::llround(64.0 * moe_dilution)), 0.65);
  push_anchor(int(std::llround(256.0 * moe_dilution)), 0.86);
  push_anchor(int(std::llround(512.0 * moe_dilution)), 0.96);
  push_anchor(int(std::llround(1024.0 * moe_dilution)), 1.00);

  if (opt.ddr_bw_gbps > 0.0) {
    interfaces::DdrContentionPoint pt{};
    pt.gpu_read_bytes_per_ms = opt.ddr_bw_gbps * 0.5e6;
    pt.cpu_read_bytes_per_ms = opt.ddr_bw_gbps * 0.5e6;
    sp.ddr_contention_curve.push_back(pt);
  }
  sp.vmm = plan::VmmCostModel{2ull << 20, 0.015, 0.064, 0.012};
  return sp;
}

struct LayerPlacementSummary {
  uint64_t resident_bytes = 0;
  uint64_t streamed_pinned_bytes = 0;
  uint64_t streamed_pageable_bytes = 0;
  uint64_t host_read_bytes = 0;
  uint64_t host_compute_bytes = 0;
  int resident_experts = 0;
  int total_experts = 0;
};

struct LayerWorkSummary {
  double flops = 0.0;
  double attn_flops = 0.0;
  double weight_read_bytes = 0.0;
  double kv_read_bytes = 0.0;
  double act_bytes = 0.0;
  double compute_ms = 0.0;
  uint64_t workspace_bytes = 0;
  int step_index = -1;
};

json serialize_port(const interfaces::PortDecl& p, const interfaces::ManifestRequest& req,
                    const interfaces::StepContext& step) {
  json j;
  j["name"] = p.name;
  j["object_kind"] = plan::hand_plan_object_kind_name(p.object_kind);
  j["persistent"] = p.persistent;
  j["scope"] = scope_name(p.scope);
  std::visit(
      [&](const auto& d) {
        using T = std::decay_t<decltype(d)>;
        if constexpr (std::is_same_v<T, interfaces::TokenIds>) {
          const int r = d.max_rows > 0 ? d.max_rows : (req.phase == interfaces::ManifestPhase::prefill ? req.rows : req.round_rows);
          j["port_type"] = "token_ids";
          j["dtype"] = dtype_name(d.dtype);
          j["shape"] = "[" + std::to_string(r) + "]";
          j["capacity_bytes"] = d.capacity_bytes(req);
          j["valid_bytes"] = d.valid_bytes(req, step);
        } else if constexpr (std::is_same_v<T, interfaces::HiddenVector>) {
          const int r = req.phase == interfaces::ManifestPhase::prefill
                            ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows)
                            : req.round_rows;
          j["port_type"] = "hidden_vector";
          j["dtype"] = dtype_name(d.dtype);
          j["shape"] = "[" + std::to_string(r) + ", " + std::to_string(d.dims) + "]";
          j["capacity_bytes"] = d.capacity_bytes(req);
          j["valid_bytes"] = d.valid_bytes(req, step);
        } else if constexpr (std::is_same_v<T, interfaces::KvCache>) {
          j["port_type"] = d.is_draft_2bit ? "kv_draft" : "kv_cache";
          j["dtype"] = d.is_draft_2bit ? ("int" + std::to_string(d.indexer_bits))
                                       : (d.uses_fp8(req) ? "fp8_e4m3" : "f16");
          const int64_t slots = d.total_slots(req);
          j["shape"] = "[" + std::to_string(slots) + ", 2x" + std::to_string(d.n_kv) + "x" +
                       std::to_string(d.head_dim) + "]";
          j["window"] = d.window;
          j["capacity_bytes"] = d.capacity_bytes(req);
          j["valid_bytes"] = d.valid_bytes(req, step);
        } else if constexpr (std::is_same_v<T, interfaces::RecurrentState>) {
          j["port_type"] = "recurrent_state";
          j["dtype"] = dtype_name(d.dtype);
          j["shape"] = "[" + std::to_string(std::max(d.conv_taps - 1, 0)) + ", " + std::to_string(d.channels) + "]";
          j["capacity_bytes"] = d.capacity_bytes(req);
          j["valid_bytes"] = d.valid_bytes(req, step);
        } else if constexpr (std::is_same_v<T, interfaces::Probabilities>) {
          const int r = req.phase == interfaces::ManifestPhase::prefill ? 1 : std::max(req.round_rows, 1);
          j["port_type"] = "probabilities";
          j["dtype"] = dtype_name(d.dtype);
          j["shape"] = "[" + std::to_string(r) + ", " + std::to_string(d.vocab_out) + "]";
          j["capacity_bytes"] = d.capacity_bytes(req);
          j["valid_bytes"] = d.valid_bytes(req, step);
        } else if constexpr (std::is_same_v<T, interfaces::WeightBlock>) {
          j["port_type"] = "weight_block";
          j["dtype"] = dtype_name(d.dtype);
          j["shape"] = d.n_experts > 0 ? (std::to_string(d.n_experts) + " experts") : "weight";
          j["capacity_bytes"] = d.bytes;
          j["valid_bytes"] = d.bytes;
        }
      },
      p.data);
  return j;
}

json serialize_dims(const interfaces::LayerDims& d) {
  json j = json::object();
  if (d.hidden > 0) j["hidden"] = d.hidden;
  if (d.inter > 0) j["inter"] = d.inter;
  if (d.n_heads > 0) j["n_heads"] = d.n_heads;
  if (d.n_kv > 0) j["n_kv"] = d.n_kv;
  if (d.head_dim > 0) j["head_dim"] = d.head_dim;
  if (d.sliding_window > 0) j["sliding_window"] = d.sliding_window;
  if (d.recurrent) j["recurrent"] = true;
  if (d.gdn_nk > 0) j["gdn_nk"] = d.gdn_nk;
  if (d.gdn_nv > 0) j["gdn_nv"] = d.gdn_nv;
  if (d.n_experts > 0) {
    j["n_experts"] = d.n_experts;
    j["top_k"] = d.top_k;
    if (d.expert_inter > 0) j["expert_inter"] = d.expert_inter;
    if (d.shared_inter > 0) j["shared_inter"] = d.shared_inter;
  }
  if (d.has_ple) {
    j["has_ple"] = true;
    if (d.ple_embed > 0) j["ple_embed"] = d.ple_embed;
  }
  if (d.qsa_sink > 0 || d.qsa_index_heads > 0) {
    j["qsa_sink"] = d.qsa_sink;
    j["qsa_keep"] = d.qsa_keep;
    j["qsa_group"] = d.qsa_group;
  }
  return j;
}

struct LayerFixedState {
  std::string name;
  std::string port_type;
  std::string shape;
  std::string dtype;
  uint64_t bytes = 0;
};

std::unordered_map<int, std::vector<LayerFixedState>> collect_layer_fixed_states(
    const interfaces::ResourceManifest* manifest, const flyx_model_desc& desc, int64_t kv_cap) {
  std::unordered_map<int, std::vector<LayerFixedState>> out;
  if (!manifest || !desc.states || desc.n_states <= 0) return out;
  for (const auto& fo : manifest->fixed_objects) {
    if (fo.scope != interfaces::ObjectScope::session || fo.state < 0 || fo.state >= desc.n_states) continue;
    int layer_idx = (fo.owner.kind == interfaces::OwnerKind::layer) ? fo.owner.index : -1;
    if (layer_idx < 0 && fo.name.size() >= 2 && (fo.name[0] == 'L' || fo.name[0] == 'l')) {
      int parsed = 0;
      size_t pos = 1;
      while (pos < fo.name.size() && fo.name[pos] >= '0' && fo.name[pos] <= '9') {
        parsed = parsed * 10 + (fo.name[pos] - '0');
        ++pos;
      }
      if (pos > 1) layer_idx = parsed;
    }
    if (layer_idx < 0) continue;
    const flyx_state& st = desc.states[fo.state];
    LayerFixedState ls;
    ls.name = fo.name;
    ls.bytes = fo.bytes;
    switch (st.kind) {
      case FLYX_STATE_GDN:
        ls.port_type = "gdn_state";
        ls.shape = "[" + std::to_string(st.nv) + "," + std::to_string(st.dv) + "," + std::to_string(st.dk) +
                   "] + conv[" + std::to_string(std::max(st.conv - 1, 0)) + "]";
        ls.dtype = "fp32";
        break;
      case FLYX_STATE_SHORTCONV:
        ls.port_type = "shortconv_state";
        ls.shape = "[" + std::to_string(std::max(st.conv - 1, 0)) + ", " + std::to_string(st.channels) + "]";
        ls.dtype = "fp32";
        break;
      case FLYX_STATE_INDEXER:
        ls.port_type = "indexer_state";
        ls.shape = "[" + std::to_string(kv_cap) + ", " + std::to_string(st.head_dim) + "]";
        ls.dtype = "fp16";
        break;
      case FLYX_STATE_PLE:
        ls.port_type = "ple_state";
        ls.shape = "[" + std::to_string(std::max(st.conv - 1, 0)) + ", " + std::to_string(st.channels) + "]";
        ls.dtype = "fp32";
        break;
      default:
        ls.port_type = "session_state";
        ls.shape = "[fixed]";
        ls.dtype = "fp32";
        break;
    }
    out[layer_idx].push_back(std::move(ls));
  }
  return out;
}

json serialize_module_tree(const interfaces::ModuleNode& node, const interfaces::ManifestRequest& req,
                           const interfaces::StepContext& step, int rep_rows, int root_hidden,
                           const std::unordered_map<int, LayerPlacementSummary>& prefill_layer_map,
                           const std::unordered_map<int, LayerPlacementSummary>& decode_layer_map,
                           const std::unordered_map<int, LayerWorkSummary>& work_map,
                           const std::unordered_map<int, std::vector<LayerFixedState>>& fixed_states) {
  json j;
  j["id"] = node.id;
  j["name"] = node.name;
  j["kind"] = module_kind_name(node.kind);
  j["physical_layer"] = node.physical_layer;
  if (node.iterations > 1) j["iterations"] = node.iterations;
  const int eff_hidden = node.dims.hidden > 0 ? node.dims.hidden : root_hidden;
  const json dims = serialize_dims(node.dims);
  if (!dims.empty()) j["dims"] = dims;

  uint64_t own_weight_bytes = 0;
  json weights = json::array();
  for (const auto& w : node.weights) {
    own_weight_bytes += w.bytes;
    json wj = {
        {"name", w.name},
        {"kind", plan::hand_plan_object_kind_name(w.kind)},
        {"dtype", dtype_name(w.dtype)},
        {"bytes", w.bytes},
    };
    if (w.n_experts > 0) {
      wj["n_experts"] = w.n_experts;
      wj["top_k"] = w.top_k;
    }
    if (w.vocab_rows > 0) wj["vocab_rows"] = w.vocab_rows;
    weights.push_back(std::move(wj));
  }
  if (!weights.empty()) j["weights"] = std::move(weights);

  json inputs = json::array();
  for (const auto& p : node.inputs) inputs.push_back(serialize_port(p, req, step));
  if (!inputs.empty()) j["inputs"] = std::move(inputs);

  json outputs = json::array();
  for (const auto& p : node.outputs) outputs.push_back(serialize_port(p, req, step));
  if (!outputs.empty()) j["outputs"] = std::move(outputs);

  uint64_t own_state_bytes = 0;
  json states = json::array();
  for (const auto& p : node.states) {
    json sj = serialize_port(p, req, step);
    own_state_bytes += sj.value("capacity_bytes", uint64_t(0));
    states.push_back(std::move(sj));
  }
  if (!states.empty()) j["states"] = std::move(states);

  uint64_t ws_bytes = 0;
  uint64_t carry_bytes = node.carry_fn ? node.carry_fn(rep_rows, true) : 0;
  if (node.scratch_fn) {
    json wops = json::array();
    uint64_t peak_op = 0;
    for (const auto& op : node.scratch_fn(rep_rows, true)) {
      peak_op = std::max(peak_op, op.bytes);
      json oj = {{"name", op.name}, {"bytes", op.bytes}};
      if (!op.items.empty()) {
        json items = json::array();
        for (const auto& it : op.items) items.push_back({{"name", it.name}, {"bytes", it.bytes}});
        oj["items"] = std::move(items);
      }
      wops.push_back(std::move(oj));
    }
    ws_bytes = peak_op + carry_bytes;
    if (!wops.empty()) j["workspace_ops"] = std::move(wops);
  }
  if (ws_bytes > 0) j["workspace_bytes"] = ws_bytes;
  if (carry_bytes > 0) j["workspace_carry_bytes"] = carry_bytes;

  // Compact ModuleKind::expert children under MoE nodes so large 256-expert models stay crisp.
  int expert_count = 0;
  uint64_t expert_total = 0;
  uint64_t expert_min = UINT64_MAX;
  uint64_t expert_max = 0;
  double expert_heat_sum = 0.0;
  int expert_top_k = node.dims.top_k;
  std::string expert_dtype;

  uint64_t subtree_weight_bytes = own_weight_bytes;
  uint64_t subtree_state_bytes = own_state_bytes;
  uint64_t subtree_ws_max = ws_bytes;
  json children = json::array();
  for (const auto& ch : node.children) {
    if (ch.kind == interfaces::ModuleKind::expert) {
      ++expert_count;
      uint64_t eb = 0;
      for (const auto& w : ch.weights) {
        eb += w.bytes;
        if (expert_dtype.empty()) expert_dtype = dtype_name(w.dtype);
        if (w.top_k > 0) expert_top_k = w.top_k;
        expert_heat_sum += w.prior_heat;
      }
      expert_total += eb;
      expert_min = std::min(expert_min, eb);
      expert_max = std::max(expert_max, eb);
      subtree_weight_bytes += eb;
      continue;
    }
    json cj = serialize_module_tree(ch, req, step, rep_rows, eff_hidden, prefill_layer_map, decode_layer_map, work_map,
                                    fixed_states);
    subtree_weight_bytes += cj.value("total_weight_bytes", uint64_t(0));
    subtree_state_bytes += cj.value("total_state_bytes", uint64_t(0));
    subtree_ws_max = std::max(subtree_ws_max, cj.value("max_workspace_bytes", uint64_t(0)));
    children.push_back(std::move(cj));
  }
  if (expert_count > 0) {
    j["expert_summary"] = {
        {"count", expert_count},
        {"top_k", expert_top_k},
        {"dtype", expert_dtype.empty() ? "unknown" : expert_dtype},
        {"total_bytes", expert_total},
        {"min_bytes", expert_min == UINT64_MAX ? 0 : expert_min},
        {"max_bytes", expert_max},
        {"prior_heat_sum", expert_heat_sum},
    };
  }
  if (!children.empty()) j["children"] = std::move(children);

  // Synthesize implicit residual hidden stream & fixed session states on layer nodes so every layer
  // shows its exact Inputs / Outputs / States in the inspector without leaving empty tables.
  if (node.kind == interfaces::ModuleKind::layer && node.physical_layer >= 0) {
    if ((!j.contains("inputs") || j["inputs"].empty()) && eff_hidden > 0) {
      const uint64_t h_bytes = uint64_t(std::max(rep_rows, 1)) * uint64_t(eff_hidden) * sizeof(float);
      json syn_in = json::array();
      syn_in.push_back({
          {"name", "hidden_in"},
          {"port_type", "activation"},
          {"object_kind", "row_result"},
          {"scope", "pass"},
          {"persistent", false},
          {"shape", "[" + std::to_string(std::max(rep_rows, 1)) + ", " + std::to_string(eff_hidden) + "]"},
          {"dtype", "fp32"},
          {"valid_bytes", h_bytes},
          {"capacity_bytes", h_bytes},
      });
      j["inputs"] = std::move(syn_in);
    }
    if ((!j.contains("outputs") || j["outputs"].empty()) && eff_hidden > 0) {
      const uint64_t h_bytes = uint64_t(std::max(rep_rows, 1)) * uint64_t(eff_hidden) * sizeof(float);
      json syn_out = json::array();
      syn_out.push_back({
          {"name", "hidden_out"},
          {"port_type", "activation"},
          {"object_kind", "row_result"},
          {"scope", "pass"},
          {"persistent", false},
          {"shape", "[" + std::to_string(std::max(rep_rows, 1)) + ", " + std::to_string(eff_hidden) + "]"},
          {"dtype", "fp32"},
          {"valid_bytes", h_bytes},
          {"capacity_bytes", h_bytes},
      });
      j["outputs"] = std::move(syn_out);
    }
    if (auto it = fixed_states.find(node.physical_layer); it != fixed_states.end()) {
      if (!j.contains("states")) j["states"] = json::array();
      for (const auto& fs : it->second) {
        j["states"].push_back({
            {"name", fs.name},
            {"port_type", fs.port_type},
            {"object_kind", "recurrent_state"},
            {"scope", "session"},
            {"persistent", true},
            {"fixed", true},
            {"shape", fs.shape},
            {"dtype", fs.dtype},
            {"valid_bytes", fs.bytes},
            {"capacity_bytes", fs.bytes},
        });
        subtree_state_bytes += fs.bytes;
      }
    }
    auto serialize_pl = [](const LayerPlacementSummary& p) {
      return json{
          {"resident_bytes", p.resident_bytes},
          {"streamed_pinned_bytes", p.streamed_pinned_bytes},
          {"streamed_pageable_bytes", p.streamed_pageable_bytes},
          {"host_read_bytes", p.host_read_bytes},
          {"host_compute_bytes", p.host_compute_bytes},
          {"resident_experts", p.resident_experts},
          {"total_experts", p.total_experts},
      };
    };
    if (auto it = prefill_layer_map.find(node.physical_layer); it != prefill_layer_map.end()) {
      j["prefill_placement"] = serialize_pl(it->second);
    }
    if (auto it = decode_layer_map.find(node.physical_layer); it != decode_layer_map.end()) {
      j["decode_placement"] = serialize_pl(it->second);
    }
    if (auto it = work_map.find(node.physical_layer); it != work_map.end()) {
      j["step_work"] = {
          {"step_index", it->second.step_index},
          {"flops", it->second.flops},
          {"attn_flops", it->second.attn_flops},
          {"weight_read_bytes", it->second.weight_read_bytes},
          {"kv_read_bytes", it->second.kv_read_bytes},
          {"act_bytes", it->second.act_bytes},
          {"compute_ms", it->second.compute_ms},
          {"workspace_bytes", it->second.workspace_bytes},
      };
    }
  }

  j["total_weight_bytes"] = subtree_weight_bytes;
  j["total_state_bytes"] = subtree_state_bytes;
  j["max_workspace_bytes"] = subtree_ws_max;
  return j;
}

std::unordered_map<int, LayerPlacementSummary> summarize_layer_placements(
    const interfaces::ResourceManifest& manifest, const plan::WalkPlan& wp,
    const std::vector<interfaces::ObjectLocation>& locs, const std::vector<plan::LayerResidency2D>& layers2d) {
  std::unordered_map<int, LayerPlacementSummary> out;
  for (size_t i = 0; i < manifest.objects.size(); ++i) {
    const auto& o = manifest.objects[i];
    if (!plan::is_weight_object_kind(o.kind)) continue;
    if (o.owner.kind != interfaces::OwnerKind::layer) continue;
    auto& sum = out[o.owner.index];
    const plan::Keep k = i < wp.keep.size() ? wp.keep[i] : plan::Keep::streamed;
    const int8_t ht = plan::resolved_host_tier(wp, int(i));
    const bool is_hc = i < locs.size() && locs[i] == interfaces::ObjectLocation::host_compute;
    if (k == plan::Keep::resident) {
      sum.resident_bytes += o.bytes;
    } else if (k == plan::Keep::host_read) {
      if (is_hc) sum.host_compute_bytes += o.bytes;
      else sum.host_read_bytes += o.bytes;
    } else if (k == plan::Keep::streamed) {
      if (ht == FLYX_RES_HOST_PAGEABLE) sum.streamed_pageable_bytes += o.bytes;
      else sum.streamed_pinned_bytes += o.bytes;
    }
    if (o.kind == interfaces::ObjectKind::expert_group) {
      const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
      sum.total_experts += cnt;
      if (k == plan::Keep::resident) sum.resident_experts += cnt;
    }
  }
  for (const auto& l : layers2d) {
    if (l.physical_layer >= 0 && l.total_experts > 0) {
      auto& sum = out[l.physical_layer];
      sum.resident_experts = l.resident_experts;
      sum.total_experts = l.total_experts;
    }
  }
  return out;
}

// Piecewise-constant link bandwidth intervals derived from the priced transfer windows + Max-Min DDR water-filling.
struct ActiveInterval {
  double t0 = 0.0;
  double t1 = 0.0;
  double bytes = 0.0;
  bool is_bg = false;
};

json compute_bandwidth_timeline(const std::vector<ActiveInterval>& h2d_ivs,
                                const std::vector<ActiveInterval>& d2h_ivs,
                                const std::vector<ActiveInterval>& stage_ivs,
                                const std::vector<ActiveInterval>& disk_ivs, double cap_h2d_gbps,
                                double cap_d2h_gbps, double cap_stage_gbps, double cap_disk_gbps,
                                double cap_ddr_gbps) {
  std::vector<double> pts;
  auto push_pts = [&](const std::vector<ActiveInterval>& ivs) {
    for (const auto& iv : ivs) {
      if (iv.t1 > iv.t0 + 1e-6) {
        pts.push_back(iv.t0);
        pts.push_back(iv.t1);
      }
    }
  };
  push_pts(h2d_ivs);
  push_pts(d2h_ivs);
  push_pts(stage_ivs);
  push_pts(disk_ivs);
  std::sort(pts.begin(), pts.end());
  std::vector<double> uniq;
  for (double p : pts) {
    if (uniq.empty() || p - uniq.back() > 1e-4) uniq.push_back(p);
  }

  auto active_rate = [](const std::vector<ActiveInterval>& ivs, double mid, double cap_gbps, bool* any_bg) -> double {
    double rate = 0.0;
    for (const auto& iv : ivs) {
      if (mid >= iv.t0 && mid <= iv.t1 && iv.t1 > iv.t0 + 1e-6) {
        const double r = (iv.bytes / (iv.t1 - iv.t0)) * kBytesPerMsToGbps;
        rate = std::max(rate, std::min(r, cap_gbps));
        if (any_bg && iv.is_bg) *any_bg = true;
      }
    }
    return rate;
  };

  json out = json::array();
  for (size_t i = 0; i + 1 < uniq.size(); ++i) {
    const double t0 = uniq[i];
    const double t1 = uniq[i + 1];
    if (t1 - t0 < 1e-4) continue;
    const double mid = 0.5 * (t0 + t1);
    bool h2d_bg = false;
    double r_h2d = active_rate(h2d_ivs, mid, cap_h2d_gbps, &h2d_bg);
    double r_d2h = active_rate(d2h_ivs, mid, cap_d2h_gbps, nullptr);
    double r_stg = active_rate(stage_ivs, mid, cap_stage_gbps, nullptr);
    double r_dsk = active_rate(disk_ivs, mid, cap_disk_gbps, nullptr);
    if (r_h2d <= 0.0 && r_d2h <= 0.0 && r_stg <= 0.0 && r_dsk <= 0.0) continue;

    // DDR demand: CPU stage crosses host DDR twice (read pageable + write pinned); DMA & disk buffer cross once.
    const double raw_ddr = 2.0 * r_stg + r_h2d + r_d2h + r_dsk;
    const bool throttled = cap_ddr_gbps > 0.0 && raw_ddr > cap_ddr_gbps - 0.05;
    const double ddr_used = cap_ddr_gbps > 0.0 ? std::min(raw_ddr, cap_ddr_gbps) : raw_ddr;

    out.push_back({
        {"t0", t0},
        {"t1", t1},
        {"h2d_gbps", r_h2d},
        {"h2d_bg", h2d_bg},
        {"d2h_gbps", r_d2h},
        {"stage_gbps", r_stg},
        {"disk_gbps", r_dsk},
        {"ddr_used_gbps", ddr_used},
        {"ddr_throttled", throttled},
    });
  }
  return out;
}

bool paths_same_file(const std::string& a, const std::string& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code ec;
  const auto pa = os::to_path(a);
  const auto pb = os::to_path(b);
  if (std::filesystem::exists(pa, ec) && std::filesystem::exists(pb, ec)) {
    if (std::filesystem::equivalent(pa, pb, ec) && !ec) return true;
  }
  return std::filesystem::weakly_canonical(pa, ec) == std::filesystem::weakly_canonical(pb, ec) && !ec;
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) bad_usage(s + " needs a value");
      return argv[++i];
    };
    if (s == "-h" || s == "--help") usage(true);
    else if (s == "--kv-pos") o.kv_pos = apps::whole_flag("--kv-pos", next(), 0, INT_MAX);
    else if (s == "--prefill") o.prefill_rows = apps::whole_flag("--prefill", next(), 0, INT_MAX);
    else if (s == "--decode") o.decode_tokens = apps::whole_flag("--decode", next(), 0, INT_MAX);
    else if (s == "--ctx") o.max_ctx = apps::whole_flag("--ctx", next(), 1, INT_MAX);
    else if (s == "--kv") {
      o.kv_bits = apps::whole_flag("--kv", next(), 8, 16);
      if (o.kv_bits != 8 && o.kv_bits != 16) bad_usage("--kv must be 8 or 16");
    } else if (s == "--drafter") o.drafter_mode = next();
    else if (s == "--drafter-file") o.drafter_files.push_back(next());
    else if (s == "--shard" || s == "--ple-file") o.shards.push_back(next());
    else if (s == "--vram") o.vram_gib = pos_double_flag("--vram", next());
    else if (s == "--pinned") o.pinned_gib = pos_double_flag("--pinned", next());
    else if (s == "--ram") o.ram_gib = pos_double_flag("--ram", next());
    else if (s == "--pcie-h2d") { o.pcie_h2d_gbps = pos_double_flag("--pcie-h2d", next()); o.pcie_h2d_set = true; }
    else if (s == "--pcie-d2h") { o.pcie_d2h_gbps = pos_double_flag("--pcie-d2h", next()); o.pcie_d2h_set = true; }
    else if (s == "--stage-bw") { o.stage_bw_gbps = pos_double_flag("--stage-bw", next()); o.stage_bw_set = true; }
    else if (s == "--ddr-bw") o.ddr_bw_gbps = pos_double_flag("--ddr-bw", next(), /*allow_zero=*/true);
    else if (s == "--disk-bw") o.disk_bw_gbps = pos_double_flag("--disk-bw", next());
    else if (s == "--hbm-bw") { o.hbm_bw_gbps = pos_double_flag("--hbm-bw", next()); o.hbm_bw_set = true; }
    else if (s == "--compute-tflops") o.compute_tflops = pos_double_flag("--compute-tflops", next(), /*allow_zero=*/true);
    else if (s == "--hw-profile") o.hw_profile = next();
    else if (s == "--max-sub-rows") o.max_sub_rows = apps::whole_flag("--max-sub-rows", next(), 64, 65536);
    else if (s == "--expert-group") o.expert_group = apps::whole_flag("--expert-group", next(), 1, 256);
    else if (s == "--single-copy") o.single_copy = true;
    else if (s == "--out" || s == "-o") o.out_file = next();
    else if (!s.empty() && s[0] == '-') bad_usage("unknown option " + s);
    else if (o.model.empty()) o.model = s;
    else bad_usage("unexpected argument '" + s + "'");
  }
  if (o.model.empty()) bad_usage("dry-run needs a model: a local .gguf or .flyx file");
  if (o.ram_gib < o.pinned_gib) bad_usage("--ram must be >= --pinned");
  return o;
}

}  // namespace

int run(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);

  // Guard against overwriting any input file.
  if (!opt.out_file.empty()) {
    std::vector<std::string> inputs = {opt.model};
    inputs.insert(inputs.end(), opt.drafter_files.begin(), opt.drafter_files.end());
    inputs.insert(inputs.end(), opt.shards.begin(), opt.shards.end());
    if (!opt.hw_profile.empty()) inputs.push_back(opt.hw_profile);
    for (const auto& in : inputs) {
      if (paths_same_file(opt.out_file, in)) {
        std::fprintf(stderr, "error: %s is a file this command reads\n", opt.out_file.c_str());
        return 1;
      }
    }
  }

  std::string err;
  ModelFile file;
  if (!file.open(opt.model, &err, {}, opt.shards)) {
    std::fprintf(stderr, "error: cannot open model %s: %s\n", opt.model.c_str(), err.c_str());
    return 1;
  }
  for (const auto& df : opt.drafter_files) {
    if (!file.add(df, &err, {}, ModelFile::CompanionRole::Drafter)) {
      std::fprintf(stderr, "error: cannot open drafter %s: %s\n", df.c_str(), err.c_str());
      return 1;
    }
  }

  interfaces::ModelOptions mopts;
  mopts.speculative = (opt.drafter_mode != "none");
  mopts.drafter = (opt.drafter_mode == "auto" || opt.drafter_mode == "none") ? "" : opt.drafter_mode;
  mopts.vision = false;  // text-path dry run
  auto model = interfaces::open_model(file, mopts, &err);
  if (!model) {
    std::fprintf(stderr, "error: cannot open model architecture: %s\n", err.c_str());
    return 1;
  }

  const bool kv_fp8 = opt.kv_bits == 0 ? model->kv_fp8_by_default() : (opt.kv_bits == 8);
  const int64_t post_prefill_ctx = std::max<int64_t>(opt.kv_pos + opt.prefill_rows, 1);
  const int64_t end_ctx = std::max<int64_t>(post_prefill_ctx + opt.decode_tokens, 1);
  const int64_t max_ctx = opt.max_ctx > 0 ? std::max<int64_t>(opt.max_ctx, end_ctx) : std::max<int64_t>(end_ctx, 4096);
  const bool has_tree = (model->model_tree() != nullptr);
  const int expert_group = opt.expert_group > 0 ? opt.expert_group : (has_tree ? 1 : 8);

  plan::HardwareSpeeds speeds = build_hardware_speeds(opt, *model, &err);
  if (!speeds.valid()) {
    std::fprintf(stderr, "error: %s\n", err.empty() ? "invalid hardware speeds" : err.c_str());
    return 1;
  }
  const double ddr_cap_bpms =
      opt.ddr_bw_gbps > 0.0 ? opt.ddr_bw_gbps * 1e6 : speeds.effective_host_ddr_bytes_per_ms();

  auto work_model = plan::ExactStepWorkModel::from_model(*model, kv_fp8);

  const uint64_t device_bytes = uint64_t(std::llround(opt.vram_gib * double(kGiB)));
  const uint64_t pinned_bytes = uint64_t(std::llround(opt.pinned_gib * double(kGiB)));
  const uint64_t ram_bytes = uint64_t(std::llround(opt.ram_gib * double(kGiB)));

  auto kv_geom = std::make_shared<interfaces::SessionKvGeometry>();
  int max_draft_w = 0;
  for (int d = 0; d < model->drafters(); ++d) {
    const auto ws = model->draft_widths(d);
    if (!ws.empty()) max_draft_w = std::max(max_draft_w, ws.back());
  }
  const int wide_rows = std::max(FLYX_MAX_ROWS, max_draft_w + 1);
  kv_geom->kv_cap = max_ctx + std::max(2 * FLYX_MAX_ROWS, wide_rows);
  kv_geom->rows_cap = std::max({opt.max_sub_rows, opt.prefill_rows, FLYX_MAX_ROWS});
  kv_geom->wide_rows = wide_rows;
  const flyx_model_desc desc = model->desc();
  if (desc.states && desc.n_states > 0) {
    size_t target_kv = 0;
    for (int s = 0; s < desc.n_states; ++s) {
      if (desc.states[s].kind == FLYX_STATE_KV && !desc.states[s].draft) {
        target_kv += size_t(std::max<int32_t>(desc.states[s].layers, 1));
      }
    }
    kv_geom->cache_home.assign(target_kv, interfaces::KvHome::paged);
  }

  interfaces::SessionBinding session_bind;
  session_bind.session_id = 1;
  session_bind.pos_begin = opt.kv_pos;
  session_bind.context_cap = max_ctx;
  session_bind.kv_fp8 = kv_fp8;
  session_bind.speculation = model->drafters() > 0;
  session_bind.expert_group_size = expert_group;
  session_bind.kv_geometry = kv_geom;
  interfaces::BoundModelTree bound = model->bind_session(session_bind);

  plan::PlanRequest req;
  if (bound.valid()) req.bound_model = &bound;
  req.speeds = &speeds;
  req.model_name = file.arch();
  req.build_manifest = [&](const interfaces::ManifestRequest& mr) {
    if (model->model_tree()) {
      interfaces::ManifestGenOptions go;
      go.expert_group_size = expert_group;
      return model->generate_tree_manifest(mr, go).manifest;
    }
    return model->resource_manifest(mr);
  };
  req.estimate_step_work = work_model ? work_model->make_planner_callback()
                                      : [](const interfaces::ResourceManifest& m, int s, int, int64_t ctx) {
                                          return plan::estimate_manifest_step_work(m, s, ctx);
                                        };
  req.state.budgets = {device_bytes, pinned_bytes, ram_bytes};
  req.state.max_prefill_rows = opt.max_sub_rows;
  req.state.min_shape_rows = 512;
  req.state.single_copy_experts = opt.single_copy;
  req.state.active_classes_mask = ~0u;
  req.state.vmm_cost = speeds.vmm;
  req.state.include_lent_in_arena = true;
  req.work.pos_begin = opt.kv_pos;
  req.work.max_ctx = max_ctx;
  req.work.session_id = 1;
  req.work.kv_fp8 = kv_fp8;
  req.work.speculation = model->drafters() > 0;
  req.work.expert_group_size = expert_group;
  req.work.rows = std::max(opt.prefill_rows, 1);

  plan::UnifiedPlanner planner;

  // 1. Solve steady-state decode layout at post_prefill_ctx.
  plan::PlanRequest dec_req = req;
  dec_req.work.is_decode_round = true;
  dec_req.work.rows = 1;
  dec_req.work.pos_begin = post_prefill_ctx;
  const plan::UnifiedPlan decode_plan = planner.solve_decode_layout(dec_req, post_prefill_ctx, /*use_cache=*/false);

  // Build decode PoolLayout + DualCopy watermark.
  plan::PoolLayout decode_pool;
  uint64_t decode_fixed_bytes = 0;
  std::unordered_map<int, LayerPlacementSummary> decode_layer_map;
  if (decode_plan.ok && decode_plan.manifest) {
    decode_layer_map = summarize_layer_placements(*decode_plan.manifest, decode_plan.walk_plan,
                                                  decode_plan.object_locations, decode_plan.layers);
    plan::PoolLayoutRequest plr;
    for (size_t i = 0; i < decode_plan.manifest->objects.size(); ++i) {
      const auto& o = decode_plan.manifest->objects[i];
      if (i < decode_plan.walk_plan.keep.size() && decode_plan.walk_plan.keep[i] == plan::Keep::resident) {
        if (!plan::lives_in_decode_seq_allocation(o.kind, o.owner.kind)) plr.objects.push_back(int(i));
      }
    }
    decode_pool = plan::build_pool_layout(*decode_plan.manifest, plr);
    decode_fixed_bytes = decode_plan.manifest->fixed_floor_bytes();
  }

  // Price steady decode rounds (plain + drafters if present).
  plan::DecodeRoundPrice plain_dec_price;
  json drafter_rounds_json = json::array();
  if (decode_plan.ok && decode_plan.manifest) {
    plan::DecodeRoundModel drm;
    drm.manifest = decode_plan.manifest.get();
    drm.walk = &decode_plan.walk_plan;
    drm.locations = &decode_plan.object_locations;
    drm.estimate = req.estimate_step_work;
    drm.speeds = &speeds;
    plain_dec_price = plan::price_decode_round(drm, /*rows=*/1, post_prefill_ctx);
    for (int d = 0; d < model->drafters(); ++d) {
      const auto widths = model->draft_widths(d);
      const int w = widths.empty() ? 1 : widths.back();
      const auto drp = plan::price_decode_round(drm, 1 + w, post_prefill_ctx);
      drafter_rounds_json.push_back({
          {"name", model->drafter_name(d)},
          {"draft_width", w},
          {"verify_rows", 1 + w},
          {"round_ms", drp.ms},
          {"cold_ms", drp.cold_ms},
          {"expert_bytes", drp.expert_bytes},
          {"cold_expert_bytes", drp.cold_expert_bytes},
      });
    }
  }

  // 2. Solve prefill plan (when prefill_rows > 0) with candidate diagnostics.
  plan::UnifiedPlan prefill_plan;
  std::vector<plan::ShapeCandidateSummary> eval_shapes;
  if (opt.prefill_rows > 0) {
    plan::PlanRequest pre_req = req;
    pre_req.work.is_decode_round = false;
    pre_req.work.rows = opt.prefill_rows;
    pre_req.work.pos_begin = opt.kv_pos;
    pre_req.evaluated_shapes = &eval_shapes;
    if (decode_plan.ok) {
      pre_req.state.prev_decode_resident_keys = decode_plan.resident_keys;
      pre_req.state.other_phase_off_gpu_keys = decode_plan.off_gpu_keys;
      if (opt.kv_pos > 0 && decode_plan.manifest) {
        auto aw = std::make_shared<plan::ActiveWeightLayout>();
        aw->known_classes_mask = pre_req.state.active_classes_mask;
        for (size_t i = 0; i < decode_plan.manifest->objects.size(); ++i) {
          const auto& o = decode_plan.manifest->objects[i];
          if (!plan::is_weight_object_kind(o.kind)) continue;
          if (i < decode_plan.walk_plan.keep.size() && decode_plan.walk_plan.keep[i] == plan::Keep::resident) {
            const bool sc = i < decode_plan.walk_plan.ownership.size() &&
                            decode_plan.walk_plan.ownership[i] == plan::OwnershipPolicy::single_copy;
            aw->resident[o.key] = {o.bytes, sc};
          }
        }
        pre_req.state.active_weights = std::move(aw);
      }
    }
    prefill_plan = planner.plan(pre_req);
  }

  // 3. Detailed per-step timeline, StreamArena 2D VRAM, Unified Host RAM, and link bandwidth traces.
  std::unordered_map<int, LayerPlacementSummary> prefill_layer_map;
  std::unordered_map<int, LayerWorkSummary> work_map;
  json prefill_json = json::object();

  const flyx_tensor_view* ple_tv = interfaces::ple_table(file);
  const uint64_t ple_table_bytes = ple_tv ? ple_tv->nbytes : 0;

  if (opt.prefill_rows > 0) {
    prefill_json["ok"] = prefill_plan.ok;
    if (!prefill_plan.ok) {
      prefill_json["error"] = prefill_plan.error;
    } else if (prefill_plan.manifest) {
      const auto& pm = *prefill_plan.manifest;
      const auto& wp = prefill_plan.walk_plan;
      const auto& wr = prefill_plan.walk_result;
      prefill_layer_map = summarize_layer_placements(pm, wp, prefill_plan.object_locations, prefill_plan.layers);

      // Build pass split info.
      plan::PrefillPassInputs ppi;
      ppi.begin = opt.kv_pos;
      ppi.end = opt.kv_pos + opt.prefill_rows;
      plan::PrefillPassSplit split;
      std::string split_err;
      json passes_json = json::array();
      if (plan::PrefillPassSplit::make(ppi, prefill_plan.shape, {}, &split, &split_err) ==
          plan::PrefillSplitStatus::ok) {
        auto cur = split.start();
        plan::PrefillPass pass{};
        while (split.next(&cur, &pass)) {
          passes_json.push_back({
              {"index", pass.index},
              {"pos", pass.pos},
              {"rows", pass.rows},
              {"order", pass.order == interfaces::ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass"},
              {"sub_rows", pass.sub_rows},
              {"last", pass.last},
          });
        }
      }

      // Compute step speeds + PassTiming via real price_walk_pass.
      plan::PrefillStepSpeeds step_speeds;
      std::string spd_err;
      auto step_work_cb = [&](int s, int rows, int64_t ctx_pos) {
        const auto est = req.estimate_step_work(pm, s, rows, ctx_pos);
        if (s >= 0 && size_t(s) < pm.steps.size() && pm.steps[size_t(s)].physical_layer >= 0) {
          const int pl = pm.steps[size_t(s)].physical_layer;
          if (work_map.find(pl) == work_map.end()) {
            work_map[pl] = {est.compute_flops, est.attn_flops, est.weight_read_bytes, est.kv_read_bytes, est.act_bytes,
                            speeds.price_step_compute_ms(est, rows), pm.steps[size_t(s)].workspace_bytes(), s};
          }
        }
        return est;
      };
      (void)plan::build_step_speeds_from_hardware(pm, speeds, step_work_cb, &step_speeds, &spd_err);
      if (ddr_cap_bpms > 0.0) step_speeds.host_ddr_bytes_per_ms = ddr_cap_bpms;

      // Map decode residency mask on the prefill manifest for transition pricing & dual-copy watermark.
      std::vector<uint8_t> dec_res_mask(pm.objects.size(), 0);
      if (decode_plan.ok) {
        for (size_t i = 0; i < pm.objects.size(); ++i) {
          if (decode_plan.resident_keys.count(pm.objects[i].key) != 0) dec_res_mask[i] = 1;
        }
      }
      plan::DecodeTransitionContext dtrans;
      dtrans.decode_resident_in_other_phase = dec_res_mask;
      dtrans.decode_held_peak_bytes = decode_plan.ok ? decode_plan.held_peak_bytes : 0;
      const plan::PassTiming timing = plan::price_walk_pass(pm, wp, wr, step_speeds, decode_plan.ok ? &dtrans : nullptr);

      // Compute StreamArenaPlan with exact offsets and in-place promotions.
      if (decode_pool.valid) {
        plan::DualCopyBudget dcb;
        dcb.safe_free_pinned_bytes = pinned_bytes > wr.stage_ring_bytes ? pinned_bytes - wr.stage_ring_bytes : 0;
        dcb.max_prefill_arena_bytes = wr.stream_arena_bytes;
        dcb.device_room_bytes = device_bytes;
        dcb.fixed_bytes = decode_fixed_bytes;
        plan::tag_dual_copy(decode_pool, dcb);
      }

      plan::StreamArenaOptions arena_opt;
      arena_opt.include_workspace = true;
      arena_opt.include_lent = req.state.include_lent_in_arena;
      arena_opt.object_kind_mask = req.state.active_classes_mask;
      arena_opt.decode_layout = decode_pool.valid ? &decode_pool : nullptr;
      const plan::StreamArenaPlan arena = plan::plan_stream_arena(pm, wp, wr, arena_opt);

      // Compute prefill resident PoolLayout + preserved decode high-zone.
      plan::PoolLayoutRequest pre_res_req;
      for (size_t i = 0; i < pm.objects.size(); ++i) {
        if (i < wp.keep.size() && wp.keep[i] == plan::Keep::resident) {
          pre_res_req.objects.push_back(int(i));
        }
      }
      const plan::PoolLayout pre_res_layout = plan::build_prefill_resident_slots(
          pm, pre_res_req, arena.arena_bytes, decode_pool.valid ? &decode_pool : nullptr);

      // Compute decode high-zone preserved bytes (decode slots completely above arena_bytes).
      uint64_t high_zone_bytes = 0;
      uint64_t clobber_drop_bytes = 0;
      uint64_t clobber_evict_bytes = 0;
      if (decode_pool.valid && decode_plan.manifest) {
        for (const auto& s : decode_pool.slots) {
          if (s.offset >= arena.arena_bytes) {
            high_zone_bytes += s.bytes;
          } else if (s.dual_copy) {
            clobber_drop_bytes += s.bytes;
          } else {
            clobber_evict_bytes += s.bytes;
          }
        }
      }

      // Build per-step JSON and active transfer intervals for bandwidth chart & Host RAM 2D map.
      std::vector<ActiveInterval> h2d_ivs, d2h_ivs, stage_ivs, disk_ivs;
      auto step_comp_start = [&](int s) -> double {
        if (s < 0) return 0.0;
        if (size_t(s) < timing.steps.size()) return timing.steps[size_t(s)].comp_start_ms;
        return timing.pass_ms;
      };
      auto step_comp_end = [&](int s) -> double {
        if (s < 0) return 0.0;
        if (size_t(s) < timing.steps.size()) return timing.steps[size_t(s)].comp_end_ms;
        return timing.pass_ms;
      };

      // Startup stage_before_first / pull_before_first.
      uint64_t stg0_bytes = 0, pull0_bytes = 0;
      for (const auto& p : wr.stage_before_first) stg0_bytes += p.bytes;
      for (const auto& p : wr.pull_before_first) pull0_bytes += p.bytes;
      const double stg0_ms = (stg0_bytes > 0 && speeds.stage_bytes_per_ms > 0.0)
                                 ? double(stg0_bytes) / speeds.stage_bytes_per_ms
                                 : 0.0;
      const double pull0_t0 = stg0_ms;
      const double pull0_t1 = timing.startup_stall_ms > pull0_t0
                                  ? timing.startup_stall_ms
                                  : (pull0_bytes > 0 && speeds.pcie_h2d_bytes_per_ms > 0.0
                                         ? pull0_t0 + double(pull0_bytes) / speeds.pcie_h2d_bytes_per_ms
                                         : pull0_t0);
      if (stg0_bytes > 0 && stg0_ms > 0.0) stage_ivs.push_back({0.0, stg0_ms, double(stg0_bytes), false});
      if (pull0_bytes > 0 && pull0_t1 > pull0_t0) h2d_ivs.push_back({pull0_t0, pull0_t1, double(pull0_bytes), false});

      // Model optional early disk PLE read when the model has a disk-resident PLE table.
      double ple_disk_lead_ms = 0.0;
      double ple_disk_end_ms = 0.0;
      uint64_t ple_read_bytes = 0;
      if (ple_table_bytes > 0 && opt.disk_bw_gbps > 0.0) {
        // Estimate unique token rows read for this pass using the model's real vocab size.
        const uint64_t vocab_rows = desc.vocab > 0 ? uint64_t(desc.vocab) : 131072u;
        const uint64_t row_b = std::max<uint64_t>(ple_table_bytes / vocab_rows, 512u);
        const int64_t unique_rows = std::min<int64_t>(
            opt.prefill_rows,
            std::min<int64_t>(int64_t(vocab_rows), std::max<int64_t>(opt.prefill_rows / 2, std::min<int64_t>(opt.prefill_rows, 2048))));
        ple_read_bytes = std::min(ple_table_bytes, uint64_t(unique_rows) * row_b);
        const double disk_ms = double(ple_read_bytes) / (opt.disk_bw_gbps * 1e6);
        ple_disk_lead_ms = std::min(disk_ms * 0.55, 25.0);
        ple_disk_end_ms = disk_ms - ple_disk_lead_ms;
        if (ple_read_bytes > 0 && disk_ms > 1e-4) {
          disk_ivs.push_back({-ple_disk_lead_ms, ple_disk_end_ms, double(ple_read_bytes), false});
        }
      }

      json steps_json = json::array();
      json host_events = json::array();
      const int pull_ahead = std::max(wp.pull_ahead, 1);

      if (ple_read_bytes > 0) {
        host_events.push_back({
            {"kind", "ple_disk"},
            {"label", "PLE 读缓冲 Q"},
            {"step", 0},
            {"physical_layer", -1},
            {"t_start_ms", -ple_disk_lead_ms},
            {"t_write_end_ms", ple_disk_end_ms},
            {"t_end_ms", std::max(ple_disk_end_ms, step_comp_end(0))},
            {"bytes", ple_read_bytes},
        });
      }

      if (stg0_bytes > 0) {
        host_events.push_back({
            {"kind", "stage_ring"},
            {"label", "Startup Stage"},
            {"step", -1},
            {"physical_layer", -1},
            {"t_start_ms", 0.0},
            {"t_write_end_ms", stg0_ms},
            {"t_end_ms", pull0_t1},
            {"bytes", stg0_bytes},
        });
      }

      for (size_t s = 0; s < pm.steps.size(); ++s) {
        const auto& ms = pm.steps[s];
        const auto& ws = s < wr.steps.size() ? wr.steps[s] : plan::StepWalk{};
        const auto& ts = s < timing.steps.size() ? timing.steps[s] : plan::StepTiming{};

        uint64_t pull_next_bytes = 0, stg_bytes = 0, wb_bytes = 0;
        for (const auto& p : ws.pull_for_next) pull_next_bytes += p.bytes;
        for (const auto& p : ws.stage) stg_bytes += p.bytes;
        for (const auto& p : ws.write_back) wb_bytes += p.bytes;

        const double wb_start = wb_bytes > 0 && ts.wb_end_ms > ts.d2h_ms ? ts.wb_end_ms - ts.d2h_ms : ts.comp_end_ms;
        if (pull_next_bytes > 0 && ts.pull_end_ms > ts.pull_start_ms) {
          h2d_ivs.push_back({ts.pull_start_ms, ts.pull_end_ms, double(pull_next_bytes), false});
        }
        if (stg_bytes > 0 && ts.stage_end_ms > ts.stage_start_ms) {
          stage_ivs.push_back({ts.stage_start_ms, ts.stage_end_ms, double(stg_bytes), false});
          const int target_step = int(s) + pull_ahead;
          const double rel_t = target_step < int(timing.steps.size())
                                   ? std::max(ts.stage_end_ms, timing.steps[size_t(target_step)].pull_end_ms)
                                   : ts.stage_end_ms;
          host_events.push_back({
              {"kind", "stage_ring"},
              {"label", "Stg→" + ms.name},
              {"step", int(s)},
              {"physical_layer", ms.physical_layer},
              {"t_start_ms", ts.stage_start_ms},
              {"t_write_end_ms", ts.stage_end_ms},
              {"t_end_ms", std::max(rel_t, ts.stage_end_ms)},
              {"bytes", stg_bytes},
          });
        }
        if (wb_bytes > 0 && ts.wb_end_ms > wb_start) {
          d2h_ivs.push_back({wb_start, ts.wb_end_ms, double(wb_bytes), false});
          host_events.push_back({
              {"kind", "d2h_wb"},
              {"label", "WB " + ms.name},
              {"step", int(s)},
              {"physical_layer", ms.physical_layer},
              {"t_start_ms", wb_start},
              {"t_write_end_ms", ts.wb_end_ms},
              {"t_end_ms", timing.ttft_ms},
              {"bytes", wb_bytes},
          });
        }

        // Identify stall cause cleanly.
        std::string stall_cause;
        if (ts.exposed_transfer_ms > 0.05) {
          if (int(s) < pull_ahead) {
            stall_cause = stg0_bytes > 0 ? "Startup Stage+H2D" : "Startup H2D";
          } else {
            const int issuer = int(s) - pull_ahead;
            const auto& ist = timing.steps[size_t(issuer)];
            if (ist.stage_ms > 0.0 && ist.stage_end_ms >= ist.pull_start_ms - 0.05) {
              stall_cause = "RAW: Stage+H2D (step " + std::to_string(issuer) + ")";
            } else {
              stall_cause = "RAW: H2D (step " + std::to_string(issuer) + ")";
            }
          }
        }

        const uint64_t ws_off =
            s < arena.step_workspace_offsets.size() && arena.step_workspace_offsets[s] != ~0ull
                ? arena.step_workspace_offsets[s]
                : 0;
        steps_json.push_back({
            {"index", int(s)},
            {"name", ms.name},
            {"kind", step_kind_name(ms.kind)},
            {"visit", ms.visit},
            {"physical_layer", ms.physical_layer},
            {"chunk", ms.chunk},
            {"slice", ms.slice},
            {"rows", ms.rows},
            {"pos_begin", ms.pos_begin},
            {"comp_start_ms", ts.comp_start_ms},
            {"comp_end_ms", ts.comp_end_ms},
            {"compute_ms", ts.compute_ms},
            {"exposed_transfer_ms", ts.exposed_transfer_ms},
            {"stall_cause", stall_cause},
            {"vmm_ms", ts.vmm_ms},
            {"hosted_read_ms", ts.hosted_read_ms},
            {"pull_start_ms", ts.pull_start_ms},
            {"pull_end_ms", ts.pull_end_ms},
            {"h2d_ms", ts.h2d_ms},
            {"h2d_bytes", pull_next_bytes},
            {"stage_start_ms", ts.stage_start_ms},
            {"stage_end_ms", ts.stage_end_ms},
            {"stage_ms", ts.stage_ms},
            {"stage_bytes", stg_bytes},
            {"wb_start_ms", wb_start},
            {"wb_end_ms", ts.wb_end_ms},
            {"d2h_ms", ts.d2h_ms},
            {"d2h_bytes", wb_bytes},
            {"live_bytes", ws.live_bytes},
            {"resident_bytes", ws.resident_bytes},
            {"lent_bytes", ws.lent_bytes},
            {"streamed_bytes", ws.streamed_bytes},
            {"prefetch_bytes", ws.prefetch_bytes},
            {"workspace_bytes", ws.workspace_bytes},
            {"workspace_offset", ws_off},
            {"held_bytes", ws.held_bytes},
        });
      }

      // Tail decode recovery interval (when non-overlappable copy-back + kv_reload occurs after pass_ms).
      const double return_h2d_ms = timing.decode_copy_back_ms + timing.kv_reload_ms;
      const uint64_t return_h2d_bytes =
          timing.non_overlappable_pinned_bytes + timing.non_overlappable_pageable_bytes + timing.kv_reload_bytes;
      if (return_h2d_ms > 0.05 && return_h2d_bytes > 0) {
        h2d_ivs.push_back({timing.pass_ms, timing.pass_ms + return_h2d_ms, double(return_h2d_bytes), true});
      }

      // Build coalesced 2D VRAM Arena blocks (merges 256B/4KB-aligned sibling experts into crisp layer slabs).
      struct RawArenaBlock {
        std::string label;
        std::string kind;
        int physical_layer = -1;
        int object_count = 1;
        int acquire_step = 0;
        int release_step = 0;
        double t_start_ms = 0.0;
        double t_end_ms = 0.0;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        std::string host_tier;
        bool from_pull = false;
      };
      std::vector<RawArenaBlock> raw_blocks;
      std::unordered_set<int> coalesced_lt_ids;
      auto emit_copy_block = [&](const plan::CoalescedCopy& cc) {
        for (int lid : cc.lifetime_ids) coalesced_lt_ids.insert(lid);
        const int obj_id = cc.first_object;
        const auto& obj = (obj_id >= 0 && size_t(obj_id) < pm.objects.size()) ? pm.objects[size_t(obj_id)]
                                                                              : interfaces::ResourceObject{};
        const double t0 = cc.acquire_step < 0 ? pull0_t0
                                              : (size_t(cc.acquire_step) < timing.steps.size()
                                                     ? timing.steps[size_t(cc.acquire_step)].pull_start_ms
                                                     : step_comp_start(cc.acquire_step));
        const double t1 = step_comp_end(cc.release_step);
        const int8_t ht = obj_id >= 0 ? plan::resolved_host_tier(wp, obj_id) : FLYX_RES_HOST_PINNED;
        RawArenaBlock b;
        b.label = obj.owner.kind == interfaces::OwnerKind::layer ? ("L" + std::to_string(obj.owner.index)) : obj.name;
        b.kind = plan::hand_plan_object_kind_name(obj.kind);
        b.physical_layer = obj.owner.kind == interfaces::OwnerKind::layer ? obj.owner.index : -1;
        b.object_count = cc.object_count;
        b.acquire_step = cc.acquire_step;
        b.release_step = cc.release_step;
        b.t_start_ms = t0;
        b.t_end_ms = std::max(t1, t0 + 0.05);
        b.offset = cc.arena_offset;
        b.bytes = cc.bytes;
        b.host_tier = ht == FLYX_RES_HOST_PAGEABLE ? "pageable" : "pinned";
        b.from_pull = true;
        raw_blocks.push_back(std::move(b));
      };
      for (const auto& cc : arena.pull_before_first_copies) emit_copy_block(cc);
      for (const auto& step_ccs : arena.step_pull_copies) {
        for (const auto& cc : step_ccs) emit_copy_block(cc);
      }
      for (const auto& lt : arena.lifetimes) {
        if (coalesced_lt_ids.count(lt.id) != 0) continue;
        if (lt.object < 0 || size_t(lt.object) >= pm.objects.size()) continue;
        const auto& obj = pm.objects[size_t(lt.object)];
        const double t0 = lt.from_pull
                              ? (lt.acquire_step < 0
                                     ? pull0_t0
                                     : (size_t(lt.acquire_step) < timing.steps.size()
                                            ? timing.steps[size_t(lt.acquire_step)].pull_start_ms
                                            : step_comp_start(lt.first_live_step)))
                              : step_comp_start(lt.first_live_step);
        const double t1 = step_comp_end(lt.release_step);
        const int8_t ht = plan::resolved_host_tier(wp, lt.object);
        RawArenaBlock b;
        b.label = obj.owner.kind == interfaces::OwnerKind::layer && obj.kind == interfaces::ObjectKind::expert_group
                      ? ("L" + std::to_string(obj.owner.index))
                      : obj.name;
        b.kind = plan::hand_plan_object_kind_name(obj.kind);
        b.physical_layer = obj.owner.kind == interfaces::OwnerKind::layer ? obj.owner.index : -1;
        b.object_count = 1;
        b.acquire_step = lt.acquire_step;
        b.release_step = lt.release_step;
        b.t_start_ms = t0;
        b.t_end_ms = std::max(t1, t0 + 0.05);
        b.offset = lt.arena_offset;
        b.bytes = lt.bytes;
        b.host_tier = ht == FLYX_RES_HOST_PAGEABLE ? "pageable" : "pinned";
        b.from_pull = lt.from_pull;
        raw_blocks.push_back(std::move(b));
      }
      // Merge adjacent same-layer/same-lifetime blocks separated only by StreamArena alignment padding (<= 4 KiB).
      std::sort(raw_blocks.begin(), raw_blocks.end(), [](const RawArenaBlock& a, const RawArenaBlock& b) {
        if (a.acquire_step != b.acquire_step) return a.acquire_step < b.acquire_step;
        if (a.release_step != b.release_step) return a.release_step < b.release_step;
        if (a.physical_layer != b.physical_layer) return a.physical_layer < b.physical_layer;
        if (a.kind != b.kind) return a.kind < b.kind;
        if (a.host_tier != b.host_tier) return a.host_tier < b.host_tier;
        if (a.from_pull != b.from_pull) return a.from_pull < b.from_pull;
        return a.offset < b.offset;
      });
      std::vector<RawArenaBlock> merged_blocks;
      merged_blocks.reserve(raw_blocks.size());
      for (const auto& b : raw_blocks) {
        if (!merged_blocks.empty()) {
          auto& prev = merged_blocks.back();
          const bool same_key = prev.acquire_step == b.acquire_step && prev.release_step == b.release_step &&
                                prev.physical_layer == b.physical_layer && prev.kind == b.kind &&
                                prev.host_tier == b.host_tier && prev.from_pull == b.from_pull;
          if (same_key && b.offset <= prev.offset + prev.bytes + 4096u) {
            const uint64_t new_end = std::max(prev.offset + prev.bytes, b.offset + b.bytes);
            prev.bytes = new_end - prev.offset;
            prev.object_count += b.object_count;
            continue;
          }
        }
        merged_blocks.push_back(b);
      }
      json arena_blocks = json::array();
      for (const auto& b : merged_blocks) {
        const std::string lbl = (b.physical_layer >= 0 && b.kind == "expert_group" && b.object_count > 1)
                                    ? ("L" + std::to_string(b.physical_layer) + " (" + std::to_string(b.object_count) + "E)")
                                    : b.label;
        arena_blocks.push_back({
            {"label", lbl},
            {"kind", b.kind},
            {"physical_layer", b.physical_layer},
            {"object_count", b.object_count},
            {"acquire_step", b.acquire_step},
            {"release_step", b.release_step},
            {"t_start_ms", b.t_start_ms},
            {"t_end_ms", b.t_end_ms},
            {"offset", b.offset},
            {"bytes", b.bytes},
            {"host_tier", b.host_tier},
            {"from_pull", b.from_pull},
        });
      }

      // Compute persistent Pinned vs Pageable weight totals matching WalkResult's exact host accounting.
      uint64_t pinned_weight_bytes = 0;
      for (int k = 0; k < 12; ++k) {
        if (plan::is_weight_object_kind(static_cast<interfaces::ObjectKind>(k))) {
          pinned_weight_bytes += wr.host_peak_by_kind[size_t(k)];
        }
      }
      uint64_t pageable_weight_bytes = 0;
      for (size_t i = 0; i < pm.objects.size(); ++i) {
        const auto& o = pm.objects[i];
        if (!plan::is_weight_object_kind(o.kind)) continue;
        const bool in_host = (i < wp.keep.size() && wp.keep[i] != plan::Keep::resident) ||
                             (i < wp.moves_off_device_in_other_phase.size() &&
                              wp.moves_off_device_in_other_phase[i] != 0);
        if (in_host && plan::resolved_host_tier(wp, int(i)) == FLYX_RES_HOST_PAGEABLE) {
          pageable_weight_bytes += o.bytes;
        }
      }

      const json bw_timeline = compute_bandwidth_timeline(
          h2d_ivs, d2h_ivs, stage_ivs, disk_ivs, speeds.pcie_h2d_bytes_per_ms * kBytesPerMsToGbps,
          speeds.pcie_d2h_bytes_per_ms * kBytesPerMsToGbps, speeds.stage_bytes_per_ms * kBytesPerMsToGbps,
          opt.disk_bw_gbps, ddr_cap_bpms * kBytesPerMsToGbps);

      prefill_json["shape"] = {
          {"rows", prefill_plan.shape.rows},
          {"pass_rows", prefill_plan.shape.pass_rows > 0 ? prefill_plan.shape.pass_rows : prefill_plan.shape.rows},
          {"order",
           prefill_plan.shape.order == interfaces::ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass"},
          {"sub_rows", prefill_plan.shape.sub_rows},
          {"pull_ahead", wp.pull_ahead},
          {"stage_ahead", wp.stage_ahead > 0 ? wp.stage_ahead : wp.pull_ahead},
      };
      prefill_json["passes"] = std::move(passes_json);
      prefill_json["timing"] = {
          {"move_in_ms", prefill_plan.move_in_ms},
          {"pass_ms", timing.pass_ms},
          {"compute_total_ms", timing.compute_total_ms},
          {"exposed_transfer_total_ms", timing.exposed_transfer_total_ms},
          {"startup_stall_ms", timing.startup_stall_ms},
          {"h2d_total_ms", timing.h2d_total_ms},
          {"d2h_total_ms", timing.d2h_total_ms},
          {"stage_total_ms", timing.stage_total_ms},
          {"vmm_pass_total_ms", timing.vmm_pass_total_ms},
          {"decode_copy_back_ms", timing.decode_copy_back_ms},
          {"kv_reload_ms", timing.kv_reload_ms},
          {"transition_vmm_ms", timing.transition_vmm_ms},
          {"ttft_ms", timing.ttft_ms + prefill_plan.move_in_ms},
          {"total_cost_ms", prefill_plan.total_cost_ms},
          {"tail_overlapped_decode_bytes", timing.tail_overlapped_decode_bytes},
          {"decode_only_weight_bytes", timing.decode_only_weight_bytes},
          {"non_overlappable_pinned_bytes", timing.non_overlappable_pinned_bytes},
          {"non_overlappable_pageable_bytes", timing.non_overlappable_pageable_bytes},
          {"kv_reload_bytes", timing.kv_reload_bytes},
          {"h2d_total_bytes", wr.h2d_total},
          {"d2h_total_bytes", wr.d2h_total},
          {"stage_total_bytes", timing.stage_bytes_total},
      };
      prefill_json["startup"] = {
          {"stage_bytes", stg0_bytes},
          {"pull_bytes", pull0_bytes},
          {"stage_start_ms", 0.0},
          {"stage_end_ms", stg0_ms},
          {"pull_start_ms", pull0_t0},
          {"pull_end_ms", pull0_t1},
          {"ple_disk_bytes", ple_read_bytes},
          {"ple_disk_start_ms", -ple_disk_lead_ms},
          {"ple_disk_end_ms", ple_disk_end_ms},
      };
      prefill_json["steps"] = std::move(steps_json);
      prefill_json["vram_layout"] = {
          {"budget_bytes", device_bytes},
          {"held_peak_bytes", prefill_plan.held_peak_bytes},
          {"fixed_bytes", decode_fixed_bytes},
          {"arena_bytes", arena.arena_bytes},
          {"resident_bytes", wr.resident_bytes},
          {"prefill_pool_end_bytes", pre_res_layout.end_bytes},
          {"d_dual_bytes", decode_pool.dual_copy_boundary},
          {"decode_high_zone_bytes", high_zone_bytes},
          {"clobber_drop_bytes", clobber_drop_bytes},
          {"clobber_evict_bytes", clobber_evict_bytes},
          {"peak_streamed_bytes", arena.peak_streamed_bytes},
          {"peak_transient_bytes", arena.peak_transient_bytes},
          {"arena_blocks", std::move(arena_blocks)},
      };
      prefill_json["host_ram"] = {
          {"pinned_budget_bytes", pinned_bytes},
          {"ram_budget_bytes", ram_bytes},
          {"pinned_peak_bytes", wr.host_peak_bytes},
          {"pageable_bytes", wr.pageable_bytes},
          {"private_pageable_bytes", wr.private_pageable_bytes},
          {"stage_ring_bytes", wr.stage_ring_bytes},
          {"other_phase_host_bytes", wr.other_phase_host_bytes},
          {"pinned_weight_bytes", pinned_weight_bytes},
          {"pageable_weight_bytes", pageable_weight_bytes},
          {"disk_fixed_bytes", ple_table_bytes},
          {"events", std::move(host_events)},
      };
      prefill_json["bandwidth_timeline"] = bw_timeline;
    }
  }

  // 4. Serialize ModelTree (using the real tree if available, plus global category totals).
  const interfaces::ResourceManifest* ref_manifest =
      prefill_plan.manifest ? prefill_plan.manifest.get() : decode_plan.manifest.get();
  interfaces::ManifestRequest tree_mreq =
      prefill_plan.ok ? prefill_plan.manifest_req : decode_plan.manifest_req;
  if (tree_mreq.context <= 0) tree_mreq.context = max_ctx;
  if (!tree_mreq.kv_geometry) tree_mreq.kv_geometry = kv_geom;
  tree_mreq.kv_fp8 = kv_fp8;
  const int rep_rows = prefill_plan.ok
                           ? (prefill_plan.shape.sub_rows > 0
                                  ? prefill_plan.shape.sub_rows
                                  : (prefill_plan.shape.pass_rows > 0 ? prefill_plan.shape.pass_rows
                                                                      : prefill_plan.shape.rows))
                           : 1;
  interfaces::StepContext rep_step;
  rep_step.phase = opt.prefill_rows > 0 ? interfaces::ManifestPhase::prefill : interfaces::ManifestPhase::decode;
  rep_step.rows = std::max(rep_rows, 1);
  rep_step.pos_begin = opt.kv_pos;
  rep_step.pos_end = opt.kv_pos + rep_step.rows;

  const auto fixed_states = collect_layer_fixed_states(ref_manifest, desc, kv_geom->kv_cap);
  json tree_json = json::object();
  if (model->model_tree()) {
    const int root_h = model->model_tree()->dims.hidden;
    tree_json = serialize_module_tree(*model->model_tree(), tree_mreq, rep_step, rep_step.rows, root_h,
                                      prefill_layer_map, decode_layer_map, work_map, fixed_states);
  } else {
    tree_json = {
        {"id", 0},
        {"name", file.arch()},
        {"kind", "model"},
        {"physical_layer", -1},
        {"note", model->model_tree_refusal().empty() ? "Model has no nested ModelTree; showing manifest summary."
                                                     : model->model_tree_refusal()},
    };
  }

  // Global byte breakdown by ObjectKind from the reference manifest.
  std::map<std::string, uint64_t> bytes_by_kind;
  uint64_t total_weight_bytes = 0, session_state_bytes = 0, max_ws_bytes = 0;
  if (ref_manifest) {
    for (const auto& o : ref_manifest->objects) {
      bytes_by_kind[plan::hand_plan_object_kind_name(o.kind)] += o.bytes;
      if (plan::is_weight_object_kind(o.kind)) total_weight_bytes += o.bytes;
      else if (o.scope == interfaces::ObjectScope::session) session_state_bytes += o.bytes;
    }
    for (const auto& fo : ref_manifest->fixed_objects) {
      if (fo.scope == interfaces::ObjectScope::session) session_state_bytes += fo.bytes;
      else bytes_by_kind["fixed_weights"] += fo.bytes;
    }
    for (const auto& st : ref_manifest->steps) max_ws_bytes = std::max(max_ws_bytes, st.workspace_bytes());
  }
  if (ple_table_bytes > 0 && bytes_by_kind["fixed_weights"] == 0) {
    bytes_by_kind["fixed_weights"] = ple_table_bytes;
  }

  // Candidate shapes table (always include the winning shape when planner took the single-shape fast path).
  json cands_json = json::array();
  for (const auto& cs : eval_shapes) {
    const int pr = cs.shape.pass_rows > 0 ? cs.shape.pass_rows : cs.shape.rows;
    cands_json.push_back({
        {"rows", cs.shape.rows},
        {"pass_rows", pr},
        {"order", cs.shape.order == interfaces::ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass"},
        {"sub_rows", cs.shape.sub_rows},
        {"pull_ahead", cs.pull_ahead},
        {"stage_ahead", cs.stage_ahead},
        {"feasible", cs.feasible},
        {"fail_kind", fail_kind_name(cs.fail_kind)},
        {"error", cs.error},
        {"total_ms", cs.total_ms},
        {"pass_ms", cs.pass_ms},
        {"compute_ms", cs.compute_ms},
        {"exposed_transfer_ms", cs.exposed_transfer_ms},
        {"vmm_pass_ms", cs.vmm_pass_ms},
        {"move_in_ms", cs.move_in_ms},
        {"decode_copy_back_ms", cs.decode_copy_back_ms},
        {"kv_reload_ms", cs.kv_reload_ms},
        {"transition_vmm_ms", cs.transition_vmm_ms},
        {"held_vram_bytes", cs.held_vram_bytes},
        {"resident_weight_bytes", cs.resident_weight_bytes},
        {"pinned_peak_bytes", cs.pinned_peak_bytes},
        {"pageable_bytes", cs.pageable_bytes},
        {"private_host_ram_bytes", cs.private_host_ram_bytes},
        {"h2d_total_bytes", cs.h2d_total_bytes},
        {"d2h_total_bytes", cs.d2h_total_bytes},
        {"stage_bytes_total", cs.stage_bytes_total},
        {"walks_evaluated", cs.walks_evaluated},
    });
  }
  if (cands_json.empty() && opt.prefill_rows > 0 && prefill_plan.ok && prefill_json.contains("timing")) {
    const auto& t = prefill_json["timing"];
    const int pr = prefill_plan.shape.pass_rows > 0 ? prefill_plan.shape.pass_rows : prefill_plan.shape.rows;
    cands_json.push_back({
        {"rows", prefill_plan.shape.rows},
        {"pass_rows", pr},
        {"order", prefill_plan.shape.order == interfaces::ManifestOrder::layer_by_layer ? "layer_by_layer"
                                                                                        : "pass_by_pass"},
        {"sub_rows", prefill_plan.shape.sub_rows},
        {"pull_ahead", prefill_plan.walk_plan.pull_ahead},
        {"stage_ahead", prefill_plan.walk_plan.stage_ahead},
        {"feasible", true},
        {"fail_kind", "none"},
        {"error", ""},
        {"total_ms", t.value("total_cost_ms", 0.0)},
        {"pass_ms", t.value("pass_ms", 0.0)},
        {"compute_ms", t.value("compute_total_ms", 0.0)},
        {"exposed_transfer_ms", t.value("exposed_transfer_total_ms", 0.0)},
        {"vmm_pass_ms", t.value("vmm_pass_total_ms", 0.0)},
        {"move_in_ms", t.value("move_in_ms", 0.0)},
        {"decode_copy_back_ms", t.value("decode_copy_back_ms", 0.0)},
        {"kv_reload_ms", t.value("kv_reload_ms", 0.0)},
        {"transition_vmm_ms", t.value("transition_vmm_ms", 0.0)},
        {"held_vram_bytes", prefill_plan.held_peak_bytes},
        {"resident_weight_bytes", prefill_plan.walk_result.resident_bytes},
        {"pinned_peak_bytes", prefill_plan.walk_result.host_peak_bytes},
        {"pageable_bytes", prefill_plan.walk_result.pageable_bytes},
        {"private_host_ram_bytes", prefill_plan.walk_result.private_pageable_bytes},
        {"h2d_total_bytes", prefill_plan.walk_result.h2d_total},
        {"d2h_total_bytes", prefill_plan.walk_result.d2h_total},
        {"stage_bytes_total", t.value("stage_total_bytes", uint64_t(0))},
        {"walks_evaluated", 1},
    });
  }

  // Decode summary JSON.
  json dec_layers = json::array();
  for (const auto& l : decode_plan.layers) {
    dec_layers.push_back({
        {"physical_layer", l.physical_layer},
        {"dense_on_device", l.dense_on_device},
        {"resident_experts", l.resident_experts},
        {"total_experts", l.total_experts},
        {"cold_on_cpu", l.cold_on_cpu},
    });
  }
  const double projected_decode_ms =
      plain_dec_price.ok && opt.decode_tokens > 0 ? plain_dec_price.ms * double(opt.decode_tokens) : 0.0;
  const double ttft_ms =
      prefill_json.contains("timing") ? prefill_json["timing"].value("ttft_ms", 0.0) : 0.0;
  json decode_json = {
      {"ok", decode_plan.ok},
      {"error", decode_plan.error},
      {"post_ctx", post_prefill_ctx},
      {"kv_indexed", decode_plan.kv_indexed},
      {"held_peak_bytes", decode_plan.held_peak_bytes},
      {"pinned_peak_bytes", decode_plan.walk_result.host_peak_bytes},
      {"private_pageable_bytes", decode_plan.walk_result.private_pageable_bytes},
      {"pageable_stage_bytes", decode_plan.walk_result.pageable_stage_bytes},
      {"pool_end_bytes", decode_pool.end_bytes},
      {"dual_copy_boundary_bytes", decode_pool.dual_copy_boundary},
      {"dual_copy_bytes", decode_pool.dual_copy_bytes},
      {"fixed_bytes", decode_fixed_bytes},
      {"decode_tokens", opt.decode_tokens},
      {"plain_round",
       {
           {"ok", plain_dec_price.ok},
           {"ms", plain_dec_price.ms},
           {"cold_ms", plain_dec_price.cold_ms},
           {"expert_bytes", plain_dec_price.expert_bytes},
           {"cold_expert_bytes", plain_dec_price.cold_expert_bytes},
           {"kv_read_bytes", plain_dec_price.kv_read_bytes},
           {"tok_per_s", plain_dec_price.ok && plain_dec_price.ms > 0.0 ? 1000.0 / plain_dec_price.ms : 0.0},
       }},
      {"drafter_rounds", std::move(drafter_rounds_json)},
      {"projected_decode_ms", projected_decode_ms},
      {"projected_e2e_ms", ttft_ms + projected_decode_ms},
      {"layers", std::move(dec_layers)},
  };

  // Drafters list.
  json drafters_list = json::array();
  for (int d = 0; d < model->drafters(); ++d) {
    drafters_list.push_back({
        {"name", model->drafter_name(d)},
        {"widths", model->draft_widths(d)},
    });
  }

  json root = {
      {"schema_version", 1},
      {"model",
       {
           {"name", os::from_path(os::to_path(opt.model).filename())},
           {"arch", file.arch()},
           {"file_bytes", file.bytes()},
           {"trained_ctx", model->trained_ctx()},
           {"has_model_tree", has_tree},
           {"drafters", std::move(drafters_list)},
           {"ple_table_bytes", ple_table_bytes},
       }},
      {"workload",
       {
           {"kv_pos", opt.kv_pos},
           {"prefill_rows", opt.prefill_rows},
           {"decode_tokens", opt.decode_tokens},
           {"max_ctx", max_ctx},
           {"kv_fp8", kv_fp8},
           {"expert_group", expert_group},
           {"single_copy", opt.single_copy},
       }},
      {"hardware",
       {
           {"vram_bytes", device_bytes},
           {"pinned_bytes", pinned_bytes},
           {"ram_bytes", ram_bytes},
           {"pcie_h2d_gbps", speeds.pcie_h2d_bytes_per_ms * kBytesPerMsToGbps},
           {"pcie_d2h_gbps", speeds.pcie_d2h_bytes_per_ms * kBytesPerMsToGbps},
           {"stage_bw_gbps", speeds.stage_bytes_per_ms * kBytesPerMsToGbps},
           {"decode_copy_gbps", speeds.decode_copy_bytes_per_ms * kBytesPerMsToGbps},
           {"ddr_cap_gbps", ddr_cap_bpms * kBytesPerMsToGbps},
           {"disk_bw_gbps", opt.disk_bw_gbps},
           {"hbm_bw_gbps", speeds.gpu_hbm_bytes_per_ms * kBytesPerMsToGbps},
           {"compute_tflops", speeds.gpu_compute_flops_per_ms * 1e-9},
       }},
      {"summary",
       {
           {"total_weight_bytes", total_weight_bytes},
           {"session_state_bytes", session_state_bytes},
           {"max_step_workspace_bytes", max_ws_bytes},
           {"bytes_by_kind", bytes_by_kind},
       }},
      {"model_tree", std::move(tree_json)},
      {"candidates", std::move(cands_json)},
      {"prefill", std::move(prefill_json)},
      {"decode", std::move(decode_json)},
  };

  const std::string dumped = root.dump(2) + "\n";
  if (!opt.out_file.empty()) {
    std::ofstream ofs(os::to_path(opt.out_file), std::ios::binary);
    ofs << dumped;
    ofs.close();
    if (!ofs) {
      std::fprintf(stderr, "error: cannot write %s\n", opt.out_file.c_str());
      return 1;
    }
  } else {
    std::fwrite(dumped.data(), 1, dumped.size(), stdout);
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace flyx::dry_run
