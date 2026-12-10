// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/inkling2/model_tree.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/op_sizing.h"
#include "core/modelfile/modelfile.h"
#include "models/gguf.h"

namespace flyx::models::inkling2 {
namespace {

using interfaces::Access;
using interfaces::ComputeDevice;
using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::LayerDims;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::ObjectOwner;
using interfaces::ObjectProvenance;
using interfaces::OwnerKind;
using interfaces::PortDecl;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepComputeSplit;
using interfaces::StepContext;
using interfaces::StepGranularity;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::TokenIds;
using interfaces::TreePlacementSpec;
using interfaces::ValidSpan;
using interfaces::WeightBlock;
using interfaces::WorkspaceItem;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }

std::vector<int> slice_rows(int rows, int sub) {
  std::vector<int> out;
  if (sub <= 0 || rows <= sub) return {rows};
  for (int at = 0; at < rows; at += sub) out.push_back(std::min(sub, rows - at));
  return out;
}

uint64_t items_total(const std::vector<WorkspaceItem>& items) {
  uint64_t sum = 0;
  for (const auto& it : items) sum += it.bytes;
  return sum;
}

int int_or_uniform_arr(const GgufMeta& m, const std::string& key, int expected_len, int min_v = 1) {
  const auto& v = m.at(key);
  if (v.is_number_integer()) return m.count(key, min_v);
  if (!v.is_array() || v.size() != size_t(expected_len) || v.empty())
    throw std::runtime_error("GGUF " + key + ": expected scalar or array of length " + std::to_string(expected_len));
  const int first = v[0].get<int>();
  for (int i = 1; i < expected_len; ++i)
    if (v[size_t(i)].get<int>() != first)
      throw std::runtime_error("GGUF " + key + ": non-uniform per-layer dimensions are not supported");
  return first;
}

bool is_moe_dense_tensor(const char* suffix) {
  return std::strncmp(suffix, "ffn_", 4) == 0 || std::strncmp(suffix, "exp_probs_", 10) == 0 ||
         std::strncmp(suffix, "loop_ffn_", 9) == 0;
}

bool is_q8_block_dtype(int32_t dt) {
  return dt >= FLYX_DT_GGML_Q4_0 && dt <= FLYX_DT_GGML_Q2_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_MXFP4;
}

// Compute attention leaf workspace ops using shared op_sizing functions (zero magic constants).
std::vector<WorkspaceOp> attention_workspace_ops(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows,
                                                 bool prefill, bool include_compact_loop_msg_scratch,
                                                 bool model_has_q8_gemm, int model_k_max = 0,
                                                 int model_lora_floats = 0, int model_lora_part_floats = 0) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t nh = u(l.n_heads), hd = u(l.head_dim), kv_dim = u(l.n_kv) * hd, q_dim = nh * hd;
  const bool global = l.window == 0;
  const bool looped = loop_rank > 0;
  const uint64_t nq = (global || looped) ? 3 : 1;

  const uint64_t proj = std::max<uint64_t>({2 * q_dim + nh * u(l.d_rel), kv_dim, nh});
  const uint64_t q_buf_dim = std::max<uint64_t>(q_dim, H);  // state.cpp:871 (qbuf aliases h)
  const uint64_t attn_k_max =
      looped ? std::max<uint64_t>({2 * H, q_dim, u(model_k_max)}) : std::max<uint64_t>(H, q_dim);

  const auto a256 = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  std::vector<WorkspaceItem> loop_items;
  uint64_t ctrl_total_b = 0;
  if (looped) {
    const uint64_t ctrl_half = a256(r * 2 * H * sizeof(float));
    loop_items = {
        {"concatenated inputs", ctrl_half},
        {"gated inputs", ctrl_half},
        {"gate", a256(r * u(loop_rank) * sizeof(float))},
        {"gate scratch", a256(op_sizing::loop_control_gate_scratch_bytes(rows, loop_rank))},
    };
    ctrl_total_b = items_total(loop_items);
  }
  const uint64_t proj_b = a256(r * proj * sizeof(float));
  const uint64_t act_b = a256(r * q_dim * sizeof(float));
  const uint64_t shared_proj_b = std::max(proj_b + act_b, ctrl_total_b);
  std::vector<WorkspaceItem> attn_items = {
      {"projections and output rows (or loop control)", shared_proj_b},
      {"queries", a256(r * q_buf_dim * sizeof(float))},
      {"split-K partials",
       a256(op_sizing::rel_attention_partial_bytes(rows, l.n_heads, l.head_dim, l.d_rel, prefill))},
      {"softmax state", a256(op_sizing::flash_state_bytes(rows, l.n_heads, l.head_dim))},
      {"mixed inputs", a256(r * nq * H * sizeof(float))},
      {"relative inputs", a256(r * nh * u(l.d_rel) * sizeof(float))},
      {"sinks", a256(r * nh * sizeof(float))},
      {"K/V shortconv inputs", a256(r * 2 * kv_dim * sizeof(float))},
  };
  if (global) attn_items.push_back({"dynamic shortconv taps", a256(r * 2 * u(l.n_kv) * u(l.conv) * sizeof(float))});
  if (looped && include_compact_loop_msg_scratch) {
    // Attention mixes 4 loop messages (layers.cpp:1948), consumes [0..2] inside Attention, and outputs [3] to MoE.
    attn_items.push_back({"attention loop messages (q,k,v)", a256(3 * r * H * sizeof(float))});
  }
  if (model_lora_floats > 0) {
    attn_items.push_back({"adapter projections", a256(r * u(model_lora_floats) * sizeof(float))});
  }
  if (model_lora_part_floats > 0) {
    attn_items.push_back(
        {"adapter partials", a256(std::min<uint64_t>(r, 128) * u(model_lora_part_floats) * sizeof(float))});
  }
  // Backend scratch_bytes uses model-wide RowNeeds::q8 (true whenever any dense or expert weight is a GGML block type).
  attn_items.push_back(
      {"GEMM staging", op_sizing::gemm_scratch_bytes(rows, int(attn_k_max), l.has_q8_dense || model_has_q8_gemm)});

  std::vector<WorkspaceOp> ops;
  if (looped) {
    ops.push_back({"loop control", ctrl_total_b, std::move(loop_items)});
  }
  ops.push_back({"attention", items_total(attn_items), std::move(attn_items)});
  return ops;
}

// Compute MoE leaf workspace ops using shared op_sizing functions (zero magic constants).
WorkspaceOp moe_workspace_op(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows, bool prefill,
                             bool per_layer_dtype, bool model_has_q8_experts, bool model_has_q8_gemm,
                             int model_k_max = 0, int model_lora_floats = 0, int model_lora_part_floats = 0,
                             bool model_has_moe_lora = false) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t top_k = u(l.top_k), inter = u(l.inter);
  const bool looped = loop_rank > 0;
  const uint64_t moe_k_max = looped ? std::max<uint64_t>(2 * H, u(model_k_max)) : H;
  const uint64_t moe_scratch =
      op_sizing::gemm_scratch_bytes(rows, int(moe_k_max), l.has_q8_dense || model_has_q8_gemm);
  const uint64_t moe_stage =
      op_sizing::moe_stage_bytes(rows, hidden, l.top_k, l.inter, prefill, l.expert_dtype,
                                 !per_layer_dtype && model_has_q8_experts);
  const auto a256 = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  uint64_t ctrl_total_b = 0;
  if (looped) {
    const uint64_t ctrl_half = a256(r * 2 * H * sizeof(float));
    ctrl_total_b = ctrl_half + ctrl_half + a256(r * u(loop_rank) * sizeof(float)) +
                   a256(op_sizing::loop_control_gate_scratch_bytes(rows, loop_rank));
  }
  const uint64_t gu_b = a256(r * top_k * std::max<uint64_t>(2 * inter, H) * sizeof(float));
  std::vector<WorkspaceItem> moe_items = {
      {"router logits", a256(r * u(l.n_experts) * sizeof(float))},
      {"expert ids", a256(r * top_k * sizeof(int32_t))},
      {"expert weights", a256(r * top_k * sizeof(float))},
      {"gate|up rows per pair (down or loop control aliases them)", std::max(gu_b, ctrl_total_b)},
      {"activated rows per pair", a256(r * top_k * inter * sizeof(float))},
      {"pairs and tasks", op_sizing::moe_pairs_and_tasks_bytes(rows, l.top_k)},
      {"staged expert inputs", a256(moe_stage)},
      {"mixed input", a256(r * H * sizeof(float))},
      {"normed input", a256(r * H * sizeof(float))},
      {"GEMM staging", moe_scratch},
  };
  if (model_has_moe_lora) moe_items.push_back({"expert adapter ids", a256(r * top_k * sizeof(int32_t))});
  if (model_lora_floats > 0) {
    moe_items.push_back({"adapter projections", a256(r * u(model_lora_floats) * sizeof(float))});
  }
  if (model_lora_part_floats > 0) {
    moe_items.push_back(
        {"adapter partials", a256(std::min<uint64_t>(r, 128) * u(model_lora_part_floats) * sizeof(float))});
  }
  return {"moe", items_total(moe_items), std::move(moe_items)};
}

// Internal metadata extracted from a ModuleNode tree during generic traversal.
struct UnfoldedVisit {
  int visit = 0;
  int physical_layer = 0;
  int pass = 0;
  bool is_loop_body = false;
  bool is_loop_prelude = false;  // first visit of pass 0 inside a loop node
  bool is_loop_next = false;     // first visit of pass > 0 inside a loop node
  const ModuleNode* layer_node = nullptr;
  const ModuleNode* attn_node = nullptr;
  const ModuleNode* moe_node = nullptr;
  std::vector<int> layer_ancestors;
  std::vector<int> attn_ancestors;
  std::vector<int> moe_ancestors;
  PhysicalLayerSpec spec{};
  int active_loop_rank = 0;
  KvCache kv_spec{};
  RecurrentState sc_spec{};
};

PhysicalLayerSpec layer_spec_from_nodes(const ModuleNode& layer, const ModuleNode& attn, const ModuleNode& moe) {
  PhysicalLayerSpec s;
  s.physical_layer = layer.physical_layer;
  s.n_heads = attn.dims.n_heads;
  s.n_kv = attn.dims.n_kv;
  s.head_dim = attn.dims.head_dim;
  s.window = attn.dims.sliding_window;
  s.is_swa = s.window > 0;
  s.d_rel = attn.dims.gdn_dk;   // stored on LayerDims when building Inkling Attention
  s.conv = attn.dims.gdn_conv;  // ShortConv tap count
  s.res_push = attn.dims.residual_bank_depth != 0;
  s.n_experts = moe.dims.n_experts;
  s.top_k = moe.dims.top_k;
  s.inter = moe.dims.expert_inter;
  s.has_q8_dense = attn.dims.hc;  // carried flag: whether dense weights use Q8 block inputs
  s.lora_rank = attn.dims.lora_rank;
  s.moe_lora_rank = moe.dims.lora_rank;
  for (const auto& w : attn.weights) s.attn_dense_bytes += w.bytes;
  for (const auto& w : moe.weights) s.moe_dense_bytes += w.bytes;
  for (const auto& child : moe.children) {
    if (child.kind == ModuleKind::expert && !child.weights.empty()) {
      s.expert_bytes += child.weights[0].bytes;
      s.expert_dtype = child.weights[0].dtype;
    }
  }
  return s;
}

const ModuleNode* find_child(const ModuleNode& n, ModuleKind kind) {
  for (const auto& c : n.children)
    if (c.kind == kind) return &c;
  return nullptr;
}

}  // namespace

bool read_inkling_tree_spec(const ModelFile& file, InklingTreeSpec* out, std::string* err) {
  if (!out) return false;
  *out = {};
  try {
    if (!GgufMeta::is(file)) throw std::runtime_error("inkling2_loop requires a GGUF file");
    const GgufMeta m(file);
    const int n_phys = m.count("block_count");
    out->hidden = m.count("embedding_length");
    const auto* embed = file.tensor("token_embd.weight");
    if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF missing token_embd.weight");
    out->vocab_padded = m.count_or("vocab_size", int(embed->shape[0]));
    out->vocab_unpadded = m.count_or("vocab_size_unpadded", out->vocab_padded);
    out->embed_bytes = embed->nbytes;
    const auto* head_w = file.tensor("output.weight");
    out->head_tied = (head_w == nullptr);
    out->head_bytes = head_w ? head_w->nbytes : 0;

    const int n_heads = int_or_uniform_arr(m, "attention.head_count", n_phys);
    const int n_kv = int_or_uniform_arr(m, "attention.head_count_kv", n_phys);
    const int head_dim = m.count_or("attention.key_length", out->hidden / n_heads);
    const int inter = int_or_uniform_arr(m, "expert_feed_forward_length", n_phys);
    const int n_experts = m.count("expert_count");
    const int top_k = m.count("expert_used_count");
    const int d_rel = m.count("attention.relative_length");
    const int window = m.count("attention.sliding_window");
    const int conv = m.count("shortconv.l_cache", 2);
    out->attn_res_block = m.count("attn_res.block_size");
    out->core_start = m.count("loop.start");
    out->core_end = m.count("loop.end");
    out->n_passes = m.count("loop.count");
    out->gate_rank = m.count("loop.gate_rank");

    const auto& pat = m.at("attention.sliding_window_pattern");
    if (!pat.is_array() || pat.size() != size_t(n_phys))
      throw std::runtime_error("sliding_window_pattern length mismatch");

    out->layers.resize(size_t(n_phys));
    for (int p = 0; p < n_phys; ++p) {
      PhysicalLayerSpec& ls = out->layers[size_t(p)];
      ls.physical_layer = p;
      ls.is_swa = pat[size_t(p)].get<bool>();
      ls.window = ls.is_swa ? window : 0;
      ls.res_push = (p % out->attn_res_block == 0);
      ls.n_heads = n_heads;
      ls.n_kv = n_kv;
      ls.head_dim = head_dim;
      ls.d_rel = d_rel;
      ls.conv = conv;
      ls.n_experts = n_experts;
      ls.top_k = top_k;
      ls.inter = inter;
      ls.has_q8_dense = false;
    }

    for (const std::string& name : file.tensor_names()) {
      if (std::strncmp(name.c_str(), "blk.", 4) != 0) continue;
      const char* after_blk = name.c_str() + 4;
      char* dot = nullptr;
      const long p = std::strtol(after_blk, &dot, 10);
      if (!dot || *dot != '.' || p < 0 || p >= n_phys) continue;
      const auto* tv = file.tensor(name);
      if (!tv) continue;
      PhysicalLayerSpec& ls = out->layers[size_t(p)];
      const char* suffix = dot + 1;
      if (std::strstr(suffix, "_exps") != nullptr) {
        ls.expert_bytes += tv->nbytes;
        if (std::strstr(suffix, "gate_up_exps.weight") != nullptr ||
            std::strstr(suffix, "gate_exps.weight") != nullptr) {
          ls.expert_dtype = static_cast<flyx_dtype>(tv->dtype);
        }
        // Any GGML block-quantized expert tensor (e.g. Q8_0 down alongside NVFP4 gate_up) makes
        // backend RowNeeds::q8 true, adding 24 MiB kQ8PrefillPartsFloats to GEMM scratch.
        if (is_q8_block_dtype(tv->dtype)) ls.has_q8_dense = true;
      } else if (is_moe_dense_tensor(suffix)) {
        ls.moe_dense_bytes += tv->nbytes;
        if (is_q8_block_dtype(tv->dtype)) ls.has_q8_dense = true;
      } else {
        ls.attn_dense_bytes += tv->nbytes;
        if (is_q8_block_dtype(tv->dtype)) ls.has_q8_dense = true;
      }
    }
    if (is_q8_block_dtype(embed->dtype) || (head_w && is_q8_block_dtype(head_w->dtype))) {
      for (auto& ls : out->layers) ls.has_q8_dense = true;
    }
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

InklingTreeSpec spec_from_layout(const Layout& L) {
  InklingTreeSpec spec;
  spec.hidden = L.hidden;
  spec.vocab_padded = L.vocab;
  spec.vocab_unpadded = L.vocab;
  spec.core_start = L.core_start;
  spec.core_end = L.core_end;
  spec.n_passes = L.n_passes;
  spec.embed_bytes = L.embed_bytes;
  spec.head_bytes = L.head_bytes;
  spec.head_tied = (L.head_bytes == 0);
  spec.taps = L.taps;
  spec.drafter = L.drafter;

  const int n_phys = int(L.dense_bytes.size());
  spec.layers.resize(size_t(n_phys));
  std::vector<bool> seen(size_t(n_phys), false);
  for (const VisitShape& v : L.visits) {
    if (v.loop_rank > spec.gate_rank) spec.gate_rank = v.loop_rank;
    const int p = v.physical_layer;
    if (p < 0 || p >= n_phys) continue;
    PhysicalLayerSpec& ls = spec.layers[size_t(p)];
    if (!seen[size_t(p)]) {
      seen[size_t(p)] = true;
      ls.physical_layer = p;
      ls.is_swa = v.window > 0;
      ls.window = v.window;
      ls.res_push = v.res_push;
      ls.n_heads = v.n_heads;
      ls.n_kv = v.n_kv;
      ls.head_dim = v.head_dim;
      ls.d_rel = v.d_rel;
      ls.conv = v.conv;
      ls.n_experts = v.n_experts;
      ls.top_k = v.top_k;
      ls.inter = v.inter;
      // Synthetic Layout combines dense bytes; attribute to attention dense when unsplit.
      ls.attn_dense_bytes = L.dense_bytes[size_t(p)];
      ls.moe_dense_bytes = 0;
      ls.expert_bytes = L.expert_bytes[size_t(p)];
      ls.expert_dtype = FLYX_DT_GGML_Q8_0;
      ls.has_q8_dense = true;
    } else if (v.res_push) {
      ls.res_push = true;
    }
  }
  return spec;
}

ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec) {
  int next_id = 0;
  auto make_node = [&](std::string name, ModuleKind kind, int phys = -1, int exp = -1) {
    ModuleNode n;
    n.id = next_id++;
    n.name = std::move(name);
    n.kind = kind;
    n.physical_layer = phys;
    n.expert_index = exp;
    return n;
  };

  const int H = spec.hidden;
  bool model_has_q8_experts = false;
  bool model_has_q8_gemm = spec.extra_q8_gemm;
  for (const auto& ls : spec.layers) {
    if (ls.expert_dtype != FLYX_DT_NVFP4 && ls.expert_dtype != FLYX_DT_GGML_NVFP4) model_has_q8_experts = true;
    if (ls.has_q8_dense || is_q8_block_dtype(ls.expert_dtype)) model_has_q8_gemm = true;
  }

  ModuleNode root = make_node("Inkling-2", ModuleKind::model);
  root.dims.hidden = H;
  root.dims.inter = spec.vocab_unpadded;
  root.dims.loop_rank = spec.gate_rank;
  root.dims.hc = model_has_q8_gemm;
  root.dims.qsa_index_dim = spec.extra_k_max;
  root.dims.gdn_nk = spec.extra_cx;
  root.dims.gdn_nv = spec.extra_ckv;
  root.inputs.push_back({"tokens", TokenIds{0, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
  root.outputs.push_back({"probabilities", Probabilities{spec.vocab_unpadded, FLYX_DT_F32}, ObjectKind::row_result,
                          false, 0});

  // ---- 1. Embed leaf
  {
    ModuleNode emb = make_node("embed", ModuleKind::embed);
    emb.dims.hidden = H;
    emb.dims.inter = spec.vocab_padded;
    WeightBlock w;
    w.name = "embed";
    w.kind = ObjectKind::embed_weights;
    w.bytes = spec.embed_bytes;
    w.dtype = FLYX_DT_GGML_Q8_0;
    w.vocab_rows = spec.vocab_padded;
    emb.weights.push_back(w);
    emb.inputs.push_back({"tokens", TokenIds{0, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
    emb.outputs.push_back({"hidden", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    emb.scratch_fn = [H](int rows, bool) -> std::vector<WorkspaceOp> {
      const uint64_t b = op_sizing::align_up(u(rows) * u(H) * sizeof(float), op_sizing::kBufferAlignBytes);
      return {{"embed norm", b, {{"embed norm", b}}}};
    };
    root.children.push_back(std::move(emb));
  }

  // Helper: build one physical Layer node -> Attention leaf + MoE composite (with E per-expert leaves).
  auto build_layer = [&](const PhysicalLayerSpec& ls, bool in_loop) -> ModuleNode {
    const int p = ls.physical_layer;
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = H;
    layer.dims.loop_rank = in_loop ? spec.gate_rank : 0;

    // Attention leaf
    ModuleNode attn = make_node(lp + ".attention", ModuleKind::attention, p);
    attn.dims.hidden = H;
    attn.dims.n_heads = ls.n_heads;
    attn.dims.n_kv = ls.n_kv;
    attn.dims.head_dim = ls.head_dim;
    attn.dims.sliding_window = ls.window;
    attn.dims.loop_rank = in_loop ? spec.gate_rank : 0;
    attn.dims.gdn_dk = ls.d_rel;
    attn.dims.gdn_conv = ls.conv;
    attn.dims.residual_bank_depth = ls.res_push ? 1 : 0;
    attn.dims.lora_rank = ls.lora_rank;
    attn.dims.hc = ls.has_q8_dense;
    attn.dims.attn_qkv_bytes = double(ls.attn_dense_bytes);

    WeightBlock attn_w;
    attn_w.name = lp + " attn dense";
    attn_w.kind = ObjectKind::dense_weights;
    attn_w.bytes = ls.attn_dense_bytes;
    attn_w.dtype = ls.has_q8_dense ? FLYX_DT_GGML_Q8_0 : FLYX_DT_BF16;
    attn_w.part = 0;
    attn.weights.push_back(attn_w);

    KvCache kv;
    kv.n_kv = ls.n_kv;
    kv.head_dim = ls.head_dim;
    kv.window = ls.window;
    kv.sink = 0;
    kv.ring_pad = 0;
    kv.ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
    // RelAttnBlock supports FP8 K/V on both global and sliding-window layers (backends/cuda/loader/bind.cpp:132,1050).
    kv.allow_fp8 = true;
    kv.is_draft_2bit = false;
    attn.states.push_back({"kv_exact", kv, ObjectKind::kv_exact, true, 0});
    if (kv.is_global()) {
      KvCache draft_kv = kv;
      draft_kv.is_draft_2bit = true;
      draft_kv.rebuildable_from_kv = true;
      draft_kv.indexer_bits = 2;
      attn.states.push_back({"kv_draft", draft_kv, ObjectKind::kv_draft, true, 0});
    }
    const int channels = 2 * ls.n_kv * ls.head_dim + 2 * H;
    RecurrentState sc{channels, ls.conv, FLYX_DT_F32};
    attn.states.push_back({"shortconv", sc, ObjectKind::recurrent_state, true, 0});

    attn.inputs.push_back({"hidden_in", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    attn.outputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    if (in_loop) {
      attn.outputs.push_back({"loop_msg_ffn", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 3});
    }
    attn.scratch_fn = [ls, H, model_has_q8_gemm](int rows, bool prefill) {
      return attention_workspace_ops(ls, H, 0, rows, prefill, false, model_has_q8_gemm);
    };
    layer.children.push_back(std::move(attn));

    // MoE composite node with per-expert child leaves
    ModuleNode moe = make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.hidden = H;
    moe.dims.n_experts = ls.n_experts;
    moe.dims.top_k = ls.top_k;
    moe.dims.expert_inter = ls.inter;
    moe.dims.loop_rank = in_loop ? spec.gate_rank : 0;
    moe.dims.lora_rank = ls.moe_lora_rank;
    moe.dims.moe_router_bytes = double(ls.moe_dense_bytes);
    if (ls.n_experts > 0) moe.dims.moe_expert_one_bytes = double(ls.expert_bytes) / double(ls.n_experts);

    WeightBlock moe_w;
    moe_w.name = lp + " moe dense";
    moe_w.kind = ObjectKind::dense_weights;
    moe_w.bytes = ls.moe_dense_bytes;
    moe_w.dtype = ls.has_q8_dense ? FLYX_DT_GGML_Q8_0 : FLYX_DT_BF16;
    moe_w.part = 1;
    moe.weights.push_back(moe_w);

    moe.inputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    moe.outputs.push_back({"hidden_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    moe.scratch_fn = [ls, H, model_has_q8_experts, model_has_q8_gemm](int rows, bool prefill) -> std::vector<WorkspaceOp> {
      return {moe_workspace_op(ls, H, 0, rows, prefill, false, model_has_q8_experts, model_has_q8_gemm)};
    };

    // Per-expert leaves packed back-to-back in physical layer p's expert VA range (packed_group_id = p).
    const int E = ls.n_experts;
    const uint64_t one_bytes = E > 0 ? ls.expert_bytes / u(E) : 0;
    const uint64_t rem = E > 0 ? ls.expert_bytes % u(E) : 0;
    uint64_t packed_off = 0;
    for (int e = 0; e < E; ++e) {
      ModuleNode exp = make_node(lp + ".moe.expert." + std::to_string(e), ModuleKind::expert, p, e);
      exp.dims = moe.dims;
      const uint64_t eb = one_bytes + (uint64_t(e) < rem ? 1ull : 0ull);
      WeightBlock ew;
      ew.name = lp + " expert " + std::to_string(e);
      ew.kind = ObjectKind::expert_group;
      ew.bytes = eb;
      ew.dtype = ls.expert_dtype;
      ew.part = e;
      ew.packed_group_id = p;
      ew.packed_offset = packed_off;
      ew.n_experts = E;
      ew.top_k = ls.top_k;
      ew.expert_index = e;
      packed_off += eb;
      exp.weights.push_back(ew);
      moe.children.push_back(std::move(exp));
    }

    layer.children.push_back(std::move(moe));
    return layer;
  };

  // ---- 2. Prelude sequence [0 .. core_start)
  {
    ModuleNode prelude = make_node("prelude", ModuleKind::sequence);
    for (int p = 0; p < spec.core_start && p < int(spec.layers.size()); ++p) {
      prelude.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(prelude));
  }

  // ---- 3. CoreLoop [core_start .. core_end) x n_passes
  {
    ModuleNode loop = make_node("core_loop", ModuleKind::loop);
    loop.iterations = std::max(spec.n_passes, 1);
    loop.dims.loop_rank = spec.gate_rank;
    for (int p = spec.core_start; p < spec.core_end && p < int(spec.layers.size()); ++p) {
      loop.children.push_back(build_layer(spec.layers[size_t(p)], true));
    }
    root.children.push_back(std::move(loop));
  }

  // ---- 4. Coda sequence [core_end .. n_phys)
  {
    ModuleNode coda = make_node("coda", ModuleKind::sequence);
    for (int p = spec.core_end; p < int(spec.layers.size()); ++p) {
      coda.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(coda));
  }

  // ---- 5. Optional DSpark drafter leaf
  if (spec.drafter.present) {
    const DrafterShape& d = spec.drafter;
    ModuleNode dr = make_node("drafter", ModuleKind::drafter);
    dr.dims.hidden = d.hidden;
    dr.dims.n_heads = d.n_heads;
    dr.dims.n_kv = d.n_kv;
    dr.dims.head_dim = d.head_dim;
    dr.dims.inter = d.inter;
    dr.dims.n_experts = d.layers;     // drafter layer count carried in dims
    dr.dims.top_k = d.block;          // drafter block size
    dr.dims.shared_inter = d.vocab_out;
    dr.dims.loop_rank = d.markov_rank;  // markov_rank contributes to model-wide n.k_max
    dr.dims.lora_rank = d.stage_taps;   // DFlash2 tap_stage slots (0 for DSpark)

    WeightBlock dw;
    dw.name = "drafter weights";
    dw.kind = ObjectKind::drafter_weights;
    dw.bytes = d.weight_bytes;
    dw.dtype = FLYX_DT_GGML_Q8_0;
    dr.weights.push_back(dw);

    for (int i = 0; i < d.layers; ++i) {
      KvCache dkv;
      dkv.n_kv = d.n_kv;
      dkv.head_dim = d.head_dim;
      dkv.window = i < int(d.window.size()) ? d.window[size_t(i)] : 0;
      dkv.sink = 0;
      dkv.ring_pad = 0;
      dkv.ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
      dkv.allow_fp8 = false;  // drafter K/V stays binary16
      dkv.is_draft_2bit = false;
      dr.states.push_back({"drafter K/V " + std::to_string(i), dkv, ObjectKind::kv_exact, true, i});
    }
    for (size_t t = 0; t < spec.taps.size(); ++t) {
      // Carry TapShape in PortDecl::part = after_visits * 2 + (normed ? 1 : 0).
      const int encoded = spec.taps[t].after_visits * 2 + (spec.taps[t].normed ? 1 : 0);
      dr.inputs.push_back({"tap_" + std::to_string(t), HiddenVector{H, FLYX_DT_F32}, ObjectKind::feature_tap, false,
                           encoded});
    }
    dr.outputs.push_back({"draft_tokens", TokenIds{d.block, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
    root.children.push_back(std::move(dr));
  }

  // ---- 6. Head leaf
  {
    ModuleNode head = make_node("head", ModuleKind::head);
    head.dims.hidden = H;
    head.dims.inter = spec.vocab_unpadded;
    head.dims.lora_rank = spec.head_lora_rank;
    head.dims.hc = model_has_q8_gemm;
    WeightBlock hw;
    hw.name = "head";
    hw.kind = ObjectKind::head_weights;
    hw.bytes = spec.head_tied ? 0 : spec.head_bytes;
    hw.dtype = FLYX_DT_GGML_Q8_0;
    head.weights.push_back(hw);
    head.inputs.push_back({"hidden_in", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    head.outputs.push_back({"probabilities", Probabilities{spec.vocab_unpadded, FLYX_DT_F32}, ObjectKind::row_result,
                            false, 0});
    const bool q8_head = head.dims.hc;
    head.scratch_fn = [H, q8_head](int rows, bool prefill) -> std::vector<WorkspaceOp> {
      const uint64_t mix_b = op_sizing::align_up(u(rows) * u(H) * sizeof(float), op_sizing::kBufferAlignBytes);
      const int head_rows = prefill ? 1 : rows;
      const uint64_t gemm_sc = op_sizing::gemm_scratch_bytes(head_rows, H, q8_head);
      const uint64_t norm_h = op_sizing::align_up(u(head_rows) * u(H) * sizeof(float), op_sizing::kBufferAlignBytes);
      return {{"bank mix", mix_b, {{"bank mix", mix_b}}},
              {"head", gemm_sc + norm_h, {{"GEMM staging", gemm_sc}, {"normed input", norm_h}}}};
    };
    root.children.push_back(std::move(head));
  }

  return root;
}

std::vector<WorkspaceOp> inkling_visit_workspace_ops(const VisitShape& v, int hidden, int rows, bool prefill,
                                                     bool per_layer_moe_stage_dtype) {
  PhysicalLayerSpec ls;
  ls.physical_layer = v.physical_layer;
  ls.is_swa = v.window > 0;
  ls.window = v.window;
  ls.res_push = v.res_push;
  ls.n_heads = v.n_heads;
  ls.n_kv = v.n_kv;
  ls.head_dim = v.head_dim;
  ls.d_rel = v.d_rel;
  ls.conv = v.conv;
  ls.n_experts = v.n_experts;
  ls.top_k = v.top_k;
  ls.inter = v.inter;
  ls.expert_dtype = FLYX_DT_GGML_Q8_0;
  ls.has_q8_dense = true;
  std::vector<WorkspaceOp> ops = attention_workspace_ops(ls, hidden, v.loop_rank, rows, prefill, false, true);
  ops.push_back(moe_workspace_op(ls, hidden, v.loop_rank, rows, prefill, per_layer_moe_stage_dtype, true, true));
  return ops;
}

GeneratedManifest generate_manifest(const ModuleNode& tree, const ManifestRequest& req, const ManifestGenOptions& opts,
                                    const TreePlacementSpec* placement) {
  GeneratedManifest gen;
  ResourceManifest& m = gen.manifest;

  const int H = tree.dims.hidden;
  const bool prefill = req.phase == ManifestPhase::prefill;
  const bool lbl = prefill && req.order == ManifestOrder::layer_by_layer;
  const bool leaf_mode = opts.granularity == StepGranularity::leaf;
  const int expert_group = std::max(opts.expert_group_size > 0 ? opts.expert_group_size : req.expert_group, 1);

  // ---- 1. Unfold the tree in execution order (sequence and loop nodes)
  const ModuleNode* embed_node = nullptr;
  std::vector<int> embed_anc;
  const ModuleNode* head_node = nullptr;
  std::vector<int> head_anc;
  const ModuleNode* drafter_node = nullptr;
  std::vector<int> drafter_anc;

  std::vector<UnfoldedVisit> visits;
  std::map<int, const ModuleNode*> phys_layer_nodes;
  std::map<int, std::vector<int>> phys_layer_ancestors;
  std::map<int, PhysicalLayerSpec> phys_specs;
  bool model_has_q8_experts = false;
  bool model_has_q8_gemm = tree.dims.hc;

  int core_start_visit = -1;
  auto record_layer_visit = [&](const ModuleNode& layer, const std::vector<int>& anc, int pass, bool in_loop,
                                bool is_prelude_entry, bool is_next_entry) {
    const ModuleNode* attn = find_child(layer, ModuleKind::attention);
    const ModuleNode* moe = find_child(layer, ModuleKind::moe);
    if (!attn || !moe) return;

    UnfoldedVisit uv;
    uv.visit = int(visits.size());
    uv.physical_layer = layer.physical_layer;
    uv.pass = pass;
    uv.is_loop_body = in_loop;
    uv.is_loop_prelude = is_prelude_entry;
    uv.is_loop_next = is_next_entry;
    uv.layer_node = &layer;
    uv.attn_node = attn;
    uv.moe_node = moe;
    uv.layer_ancestors = anc;
    uv.layer_ancestors.push_back(layer.id);
    uv.attn_ancestors = uv.layer_ancestors;
    uv.attn_ancestors.push_back(attn->id);
    uv.moe_ancestors = uv.layer_ancestors;
    uv.moe_ancestors.push_back(moe->id);
    uv.spec = layer_spec_from_nodes(layer, *attn, *moe);
    uv.active_loop_rank = (in_loop && pass > 0) ? layer.dims.loop_rank : 0;

    for (const auto& st : attn->states) {
      if (st.object_kind == ObjectKind::kv_exact && std::holds_alternative<KvCache>(st.data))
        uv.kv_spec = std::get<KvCache>(st.data);
      if (st.object_kind == ObjectKind::recurrent_state && std::holds_alternative<RecurrentState>(st.data))
        uv.sc_spec = std::get<RecurrentState>(st.data);
    }

    if (phys_layer_nodes.find(layer.physical_layer) == phys_layer_nodes.end()) {
      phys_layer_nodes[layer.physical_layer] = &layer;
      phys_layer_ancestors[layer.physical_layer] = uv.layer_ancestors;
      phys_specs[layer.physical_layer] = uv.spec;
      if (uv.spec.expert_dtype != FLYX_DT_NVFP4 && uv.spec.expert_dtype != FLYX_DT_GGML_NVFP4)
        model_has_q8_experts = true;
      if (uv.spec.has_q8_dense || is_q8_block_dtype(uv.spec.expert_dtype)) model_has_q8_gemm = true;
    }
    if (is_prelude_entry && core_start_visit < 0) core_start_visit = uv.visit;
    visits.push_back(std::move(uv));
  };

  const std::vector<int> root_anc = {tree.id};
  for (const ModuleNode& child : tree.children) {
    if (child.kind == ModuleKind::embed) {
      embed_node = &child;
      embed_anc = root_anc;
      embed_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::head) {
      head_node = &child;
      head_anc = root_anc;
      head_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::drafter) {
      drafter_node = &child;
      drafter_anc = root_anc;
      drafter_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::sequence || child.kind == ModuleKind::region) {
      std::vector<int> seq_anc = root_anc;
      seq_anc.push_back(child.id);
      for (const ModuleNode& layer : child.children) {
        if (layer.kind == ModuleKind::layer) record_layer_visit(layer, seq_anc, 0, false, false, false);
      }
    } else if (child.kind == ModuleKind::loop) {
      std::vector<int> loop_anc = root_anc;
      loop_anc.push_back(child.id);
      const int iters = std::max(child.iterations, 1);
      for (int pass = 0; pass < iters; ++pass) {
        bool first_in_pass = true;
        for (const ModuleNode& layer : child.children) {
          if (layer.kind != ModuleKind::layer) continue;
          record_layer_visit(layer, loop_anc, pass, true, pass == 0 && first_in_pass, pass > 0 && first_in_pass);
          first_in_pass = false;
        }
      }
    } else if (child.kind == ModuleKind::layer) {
      record_layer_visit(child, root_anc, 0, false, false, false);
    }
  }

  const int V = int(visits.size());
  m.visits = V;

  int model_k_max = std::max(H, tree.dims.qsa_index_dim);
  int model_lora_floats = 0;
  int model_lora_part_floats = 0;
  bool model_has_moe_lora = false;
  auto ceil_div_i = [](int num, int den) { return (num + den - 1) / den; };
  for (const auto& [p, spec_l] : phys_specs) {
    (void)p;
    const int q_dim = spec_l.n_heads * spec_l.head_dim;
    model_k_max = std::max({model_k_max, q_dim, spec_l.inter, 2 * H, spec_l.lora_rank, spec_l.moe_lora_rank});
    if (spec_l.lora_rank > 0) {
      model_lora_floats = std::max(model_lora_floats, 3 * spec_l.lora_rank);
      model_lora_part_floats =
          std::max({model_lora_part_floats, ceil_div_i(H, 256) * 3 * spec_l.lora_rank,
                    ceil_div_i(q_dim, 256) * spec_l.lora_rank});
    }
    if (spec_l.moe_lora_rank > 0) {
      model_has_moe_lora = true;
      model_lora_floats = std::max(model_lora_floats, 2 * spec_l.moe_lora_rank);
      model_lora_part_floats = std::max({model_lora_part_floats, ceil_div_i(H, 256) * 2 * spec_l.moe_lora_rank,
                                         ceil_div_i(H, 256) * spec_l.moe_lora_rank});
    }
  }
  if (head_node && head_node->dims.lora_rank > 0) {
    model_lora_floats = std::max(model_lora_floats, head_node->dims.lora_rank);
  }
  if (drafter_node) {
    const auto& dd = drafter_node->dims;
    model_k_max = std::max({model_k_max, dd.hidden, dd.inter, dd.n_heads * dd.head_dim,
                            2 * dd.hidden + 2 * dd.loop_rank, dd.loop_rank});
  }
  model_k_max = op_sizing::round_up_64(model_k_max);

  auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int slices,
                     bool persistent, int part, ObjectProvenance prov) -> int {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.scope = interfaces::default_object_scope(kind);
    if (o.scope == interfaces::ObjectScope::session) o.session_id = req.session_id;
    o.bytes = bytes;
    o.slices = std::max(slices, 1);
    o.persistent = persistent;
    o.part = part;
    if (kind == ObjectKind::expert_group && prov.expert_begin >= 0 && prov.expert_count > 0) {
      o.expert_first = uint32_t(prov.expert_begin);
      o.expert_count = uint32_t(prov.expert_count);
    }
    const int id = m.add_object(std::move(o));
    prov.object_id = id;
    gen.provenance.push_back(std::move(prov));
    return id;
  };

  // ---- 2. Model-owned, mover-owned, and region-owned objects
  int embed_w = -1;
  WeightBlock embed_weight_meta{};
  if (embed_node && !embed_node->weights.empty()) {
    embed_weight_meta = embed_node->weights[0];
    ObjectProvenance prov;
    prov.node_id = embed_node->id;
    prov.node_kind = ModuleKind::embed;
    prov.ancestor_node_ids = embed_anc;
    embed_w = add_obj("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, embed_weight_meta.bytes, 1, false, 0,
                      std::move(prov));
  }

  int head_w = -1;
  uint64_t head_weight_bytes = 0;
  if (head_node && !head_node->weights.empty()) {
    head_weight_bytes = head_node->weights[0].bytes;
    ObjectProvenance prov;
    prov.node_id = head_node->id;
    prov.node_kind = ModuleKind::head;
    prov.ancestor_node_ids = head_anc;
    head_w = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, head_weight_bytes, 1, false, 0,
                     std::move(prov));
  }

  int drafter_w = -1;
  std::vector<int> drafter_kv;
  std::vector<KvCache> drafter_kv_specs;
  std::vector<TapShape> taps_spec;
  if (drafter_node) {
    for (const auto& inp : drafter_node->inputs) {
      if (inp.object_kind == ObjectKind::feature_tap) {
        taps_spec.push_back({inp.part / 2, (inp.part & 1) != 0});
      }
    }
  }
  if (req.speculation && drafter_node && !drafter_node->weights.empty()) {
    ObjectProvenance dprov;
    dprov.node_id = drafter_node->id;
    dprov.node_kind = ModuleKind::drafter;
    dprov.ancestor_node_ids = drafter_anc;
    drafter_w = add_obj("drafter weights", ObjectKind::drafter_weights, {OwnerKind::model, 0},
                        drafter_node->weights[0].bytes, 1, false, 0, dprov);
    for (const auto& st : drafter_node->states) {
      if (!std::holds_alternative<KvCache>(st.data)) continue;
      const KvCache& dkv = std::get<KvCache>(st.data);
      drafter_kv_specs.push_back(dkv);
      drafter_kv.push_back(add_obj(st.name, ObjectKind::kv_exact, {OwnerKind::model, 0}, dkv.capacity_bytes(req), 1,
                                   true, st.part, dprov));
    }
  }

  int gather = -1, ring = -1, graph = -1;
  if (req.gather_rows > 0) {
    uint64_t largest = 0;
    int top_k = 0;
    for (const auto& [p, ps] : phys_specs) {
      if (ps.n_experts > 0) largest = std::max(largest, ps.expert_bytes / u(ps.n_experts));
      top_k = std::max(top_k, ps.top_k);
    }
    ObjectProvenance prov;
    prov.node_id = tree.id;
    prov.node_kind = ModuleKind::model;
    prov.ancestor_node_ids = root_anc;
    gather = add_obj("expert gather buffer", ObjectKind::staging, {OwnerKind::mover, 0},
                     u(req.gather_rows) * u(top_k) * largest, 1, false, 0, std::move(prov));
  }
  if (req.ring_slots > 0) {
    ObjectProvenance prov;
    prov.node_id = tree.id;
    prov.node_kind = ModuleKind::model;
    prov.ancestor_node_ids = root_anc;
    ring = add_obj("layer streaming ring", ObjectKind::staging, {OwnerKind::mover, 0},
                   u(req.ring_slots) * req.ring_slot_bytes, 1, false, 1, std::move(prov));
  }
  if (!prefill) {
    ObjectProvenance prov;
    prov.node_id = tree.id;
    prov.node_kind = ModuleKind::model;
    prov.ancestor_node_ids = root_anc;
    graph = add_obj("round graph", ObjectKind::graph, {OwnerKind::region, 0},
                    op_sizing::round_graph_bytes(req.graph_kernel_nodes), 1, false, 0, std::move(prov));
  }
  (void)graph;

  // ---- 3. Per physical layer weights (shared across loop iterations)
  const bool split_dense = leaf_mode && opts.split_layer_dense_in_leaf_mode;
  std::map<int, int> dense_combined_obj;
  std::map<int, int> attn_dense_obj;
  std::map<int, int> moe_dense_obj;
  std::map<int, std::vector<int>> expert_objs;
  std::map<int, std::vector<WeightBlock>> expert_meta;

  for (const auto& [p, layer_node] : phys_layer_nodes) {
    const PhysicalLayerSpec& ps = phys_specs[p];
    const auto& layer_anc = phys_layer_ancestors[p];
    const ModuleNode* attn_node = find_child(*layer_node, ModuleKind::attention);
    const ModuleNode* moe_node = find_child(*layer_node, ModuleKind::moe);
    std::vector<int> attn_anc = layer_anc;
    if (attn_node) attn_anc.push_back(attn_node->id);
    std::vector<int> moe_anc = layer_anc;
    if (moe_node) moe_anc.push_back(moe_node->id);

    if (split_dense) {
      ObjectProvenance aprov;
      aprov.node_id = attn_node ? attn_node->id : layer_node->id;
      aprov.node_kind = ModuleKind::attention;
      aprov.ancestor_node_ids = attn_anc;
      aprov.physical_layer = p;
      attn_dense_obj[p] = add_obj("L" + std::to_string(p) + " attn dense", ObjectKind::dense_weights,
                                  {OwnerKind::layer, p}, ps.attn_dense_bytes, 1, false, 0, std::move(aprov));
      if (ps.moe_dense_bytes > 0) {
        ObjectProvenance mprov;
        mprov.node_id = moe_node ? moe_node->id : layer_node->id;
        mprov.node_kind = ModuleKind::moe;
        mprov.ancestor_node_ids = moe_anc;
        mprov.physical_layer = p;
        moe_dense_obj[p] = add_obj("L" + std::to_string(p) + " moe dense", ObjectKind::dense_weights,
                                   {OwnerKind::layer, p}, ps.moe_dense_bytes, 1, false, 1, std::move(mprov));
      } else {
        moe_dense_obj[p] = -1;
      }
    } else {
      ObjectProvenance dprov;
      dprov.node_id = layer_node->id;
      dprov.node_kind = ModuleKind::layer;
      dprov.ancestor_node_ids = layer_anc;
      dprov.physical_layer = p;
      dense_combined_obj[p] = add_obj("L" + std::to_string(p) + " dense", ObjectKind::dense_weights,
                                      {OwnerKind::layer, p}, ps.attn_dense_bytes + ps.moe_dense_bytes, 1, false, 0,
                                      std::move(dprov));
    }

    // Group the MoE node's child ModuleKind::expert leaves by `expert_group` (1 = per-expert leaf objects packed
    // back-to-back in layer p's VA range; 8 = today's 8-expert grid).
    std::vector<const ModuleNode*> exp_leaves;
    if (moe_node) {
      for (const auto& c : moe_node->children)
        if (c.kind == ModuleKind::expert && !c.weights.empty()) exp_leaves.push_back(&c);
    }
    const int E = int(exp_leaves.size());
    for (int first = 0, part = 0; first < E; first += expert_group, ++part) {
      const int n = std::min(expert_group, E - first);
      const int first_expert = exp_leaves[size_t(first)]->expert_index >= 0
                                   ? exp_leaves[size_t(first)]->expert_index
                                   : first;
      uint64_t gbytes = 0;
      for (int i = 0; i < n; ++i) gbytes += exp_leaves[size_t(first + i)]->weights[0].bytes;
      const uint64_t packed_off = exp_leaves[size_t(first)]->weights[0].packed_offset;
      const int packed_gid = exp_leaves[size_t(first)]->weights[0].packed_group_id;

      std::string ename;
      if (n == 1 && expert_group == 1) {
        ename = "L" + std::to_string(p) + " expert " + std::to_string(first_expert);
      } else {
        ename = "L" + std::to_string(p) + " experts " + std::to_string(first_expert) + "-" +
                std::to_string(first_expert + n - 1);
      }
      ObjectProvenance eprov;
      if (n == 1) {
        eprov.node_id = exp_leaves[size_t(first)]->id;
        eprov.node_kind = ModuleKind::expert;
        eprov.ancestor_node_ids = moe_anc;
        eprov.ancestor_node_ids.push_back(exp_leaves[size_t(first)]->id);
      } else {
        eprov.node_id = moe_node ? moe_node->id : layer_node->id;
        eprov.node_kind = ModuleKind::moe;
        eprov.ancestor_node_ids = moe_anc;
      }
      eprov.physical_layer = p;
      eprov.expert_begin = first_expert;
      eprov.expert_count = n;
      eprov.packed_group_id = packed_gid;
      eprov.packed_offset = packed_off;

      WeightBlock meta = exp_leaves[size_t(first)]->weights[0];
      meta.name = ename;
      meta.bytes = gbytes;
      meta.part = part;
      meta.packed_offset = packed_off;

      const int eid = add_obj(ename, ObjectKind::expert_group, {OwnerKind::layer, p}, gbytes, 1, false, part,
                              std::move(eprov));
      expert_objs[p].push_back(eid);
      expert_meta[p].push_back(meta);
    }
  }

  // ---- 4. Per-visit persistent state objects (KV, optional 2-bit KV draft, ShortConv)
  std::vector<int> kv_obj(size_t(V), -1), kv_obj_v(size_t(V), -1), kv_draft_obj(size_t(V), -1), sc_obj(size_t(V), -1);
  std::vector<KvCache> kv_draft_specs(static_cast<size_t>(V));
  for (int v = 0; v < V; ++v) {
    const UnfoldedVisit& uv = visits[size_t(v)];
    const std::string at = " visit " + std::to_string(v) + " (L" + std::to_string(uv.physical_layer) + ")";
    ObjectProvenance vprov;
    vprov.node_id = uv.attn_node->id;
    vprov.node_kind = ModuleKind::attention;
    vprov.ancestor_node_ids = uv.attn_ancestors;
    vprov.physical_layer = uv.physical_layer;
    vprov.visit = v;
    vprov.pass = uv.pass;

    {  // K and V are separate objects (part 0/1), each [data plane slots][scale plane slots]: the backend's
       // KvRef holds one pointer per plane, so the walk's ranges and the kernels' slot indexing name the same bytes.
      const bool fp8 = uv.kv_spec.uses_fp8(req);
      const uint64_t prow = uint64_t(std::max(uv.kv_spec.n_kv, 0)) * uint64_t(std::max(uv.kv_spec.head_dim, 0)) * (fp8 ? 1 : 2);
      const uint64_t srow = fp8 ? uint64_t(std::max(uv.kv_spec.n_kv, 0)) * sizeof(float) : 0;
      const int64_t slots = std::max<int64_t>(uv.kv_spec.total_slots(req), 0);
      const uint64_t plane_bytes = uint64_t(slots) * (prow + srow);
      // Each K/V plane object is addressed in CUDA by a single base pointer (KvBuf::k/v, with
      // KvBuf::ks/vs at scale_base), so all spans touched in a step (sink, wrapped ring segments,
      // and FP8 scales) share slice 0: the walk takes their contiguous physical bounding box and
      // the streaming arena places them as one linear block.
      const int slices = 1;
      kv_obj[size_t(v)] = add_obj("K/V" + at + " K", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes, slices,
                                  true, 0, vprov);
      kv_obj_v[size_t(v)] = add_obj("K/V" + at + " V", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes,
                                    slices, true, 1, vprov);
      if (prefill && req.pos_begin > 0 && slots > 0) {
        // Earlier passes/turns wrote [0, prev_slots) data (+ scales when FP8) into host backing; walk() must pull
        // that prefix into the streaming arena rather than treating step 0 as a fresh allocate.
        const int64_t prev_slots = std::min<int64_t>(req.pos_begin, slots);
        const uint64_t prior_bytes =
            fp8 ? (uint64_t(slots) * prow + uint64_t(prev_slots) * srow) : (uint64_t(prev_slots) * prow);
        m.objects[size_t(kv_obj[size_t(v)])].prior_host_valid_bytes = prior_bytes;
        m.objects[size_t(kv_obj_v[size_t(v)])].prior_host_valid_bytes = prior_bytes;
      }
    }
    if (req.kv_draft && uv.kv_spec.is_global()) {
      KvCache dk = uv.kv_spec;
      dk.is_draft_2bit = true;
      dk.rebuildable_from_kv = true;
      dk.indexer_bits = 2;
      kv_draft_specs[size_t(v)] = dk;
      kv_draft_obj[size_t(v)] =
          add_obj("2-bit draft" + at, ObjectKind::kv_draft, {OwnerKind::visit, v}, dk.capacity_bytes(req), 1, true, 0,
                  vprov);
    }
    const uint64_t sc_bytes = uv.sc_spec.capacity_bytes(req);
    sc_obj[size_t(v)] =
        add_obj("ShortConv" + at, ObjectKind::recurrent_state, {OwnerKind::visit, v}, sc_bytes, 1, true, 0, vprov);
    if (prefill && req.pos_begin > 0) {
      // Continuation passes read prior ShortConv history written back by earlier chunks/turns, never zero-allocated.
      m.objects[size_t(sc_obj[size_t(v)])].prior_host_valid_bytes = sc_bytes;
    }
  }

  // ---- 5. Producer-consumer AttnRes bank and loop-state edges across unfolded visits
  // hidden index i: i == 0 is embedding output, i == v + 1 is visit v's output.
  std::vector<int> input_of(size_t(V), 0);
  std::vector<std::vector<int>> bank(size_t(V) + 1);
  std::vector<std::vector<int>> loop_in(static_cast<size_t>(V));
  {
    std::vector<int> res, loop_bank;
    int prelude_n = 0, loop_out = -1;
    for (int v = 0; v < V; ++v) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      if (uv.is_loop_prelude) prelude_n = int(res.size());
      if (uv.is_loop_next) {
        const int skip = prelude_n + 1;
        loop_bank.assign(res.begin() + std::min<size_t>(size_t(skip), res.size()), res.end());
        loop_out = v;  // output of the visit ending the previous pass
        res.resize(size_t(prelude_n));
      }
      input_of[size_t(v)] = uv.is_loop_next ? core_start_visit : v;
      if (uv.spec.res_push) res.push_back(input_of[size_t(v)]);
      bank[size_t(v)] = res;
      if (uv.active_loop_rank > 0) {
        loop_in[size_t(v)] = loop_bank;
        if (loop_out >= 0) loop_in[size_t(v)].push_back(loop_out);
      }
    }
    bank[size_t(V)] = res;
  }

  // ---- 6. Per chunk: create row-result / feature-tap objects first (so placement resolves over ALL objects)
  const int chunk_rows_all =
      prefill ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows) : req.round_rows;
  const int chunks =
      prefill ? std::max(1, (req.rows + std::max(chunk_rows_all, 1) - 1) / std::max(chunk_rows_all, 1)) : 1;
  // PendingPostConv exists ONLY in decode rounds (backends/cuda/regions/layers.cpp:2340, 3438; state.cpp:497).
  const bool has_pending_post_conv = !prefill && req.round_rows <= FLYX_MAX_ROWS && H <= 5120;

  struct ChunkObjects {
    int chunk_rows = 0;
    std::vector<int> rows;
    std::vector<int> hidden;        // [V + 1]
    std::vector<int> pending;       // [V], -1 in prefill
    std::vector<int> attn_out;      // [V], Mode B Attention -> MoE edge
    std::vector<int> loop_msg_ffn;  // [V], Mode B Attention -> MoE loop message edge (when looped)
    std::vector<int> taps;
  };
  std::vector<ChunkObjects> chunk_objs(static_cast<size_t>(chunks));
  const HiddenVector hv_hidden{H, FLYX_DT_F32};
  const HiddenVector hv_loop_msg{opts.compact_loop_msg_in_leaf_mode ? H : 4 * H, FLYX_DT_F32};

  for (int c = 0; c < chunks; ++c) {
    ChunkObjects& co = chunk_objs[size_t(c)];
    co.chunk_rows = prefill ? std::min(chunk_rows_all, req.rows - c * chunk_rows_all) : req.round_rows;
    co.rows = lbl ? slice_rows(co.chunk_rows, req.sub_rows) : std::vector<int>{co.chunk_rows};
    const int S = int(co.rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";
    const uint64_t chunk_hv_bytes = hv_hidden.capacity_bytes(req, co.chunk_rows);

    co.hidden.assign(size_t(V) + 1, -1);
    co.pending.assign(size_t(V), -1);
    co.attn_out.assign(size_t(V), -1);
    co.loop_msg_ffn.assign(size_t(V), -1);

    const int part_stride = leaf_mode ? 4 : 2;
    {
      ObjectProvenance eprov;
      eprov.node_id = embed_node ? embed_node->id : tree.id;
      eprov.node_kind = ModuleKind::embed;
      eprov.ancestor_node_ids = embed_node ? embed_anc : root_anc;
      co.hidden[0] = add_obj("embedding output" + cn, ObjectKind::row_result, {OwnerKind::model, 0}, chunk_hv_bytes, S,
                             false, c * part_stride, std::move(eprov));
    }

    for (int v = 0; v < V; ++v) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      ObjectProvenance mprov;
      mprov.node_id = uv.moe_node->id;
      mprov.node_kind = ModuleKind::moe;
      mprov.ancestor_node_ids = uv.moe_ancestors;
      mprov.physical_layer = uv.physical_layer;
      mprov.visit = v;
      mprov.pass = uv.pass;

      co.hidden[size_t(v) + 1] = add_obj("output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                         {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride, mprov);
      if (has_pending_post_conv) {
        co.pending[size_t(v)] = add_obj("pending rows of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                        {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride + 1, mprov);
      }
      if (leaf_mode) {
        ObjectProvenance aprov;
        aprov.node_id = uv.attn_node->id;
        aprov.node_kind = ModuleKind::attention;
        aprov.ancestor_node_ids = uv.attn_ancestors;
        aprov.physical_layer = uv.physical_layer;
        aprov.visit = v;
        aprov.pass = uv.pass;
        co.attn_out[size_t(v)] = add_obj("attention output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                         {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride + 2, aprov);
        if (uv.active_loop_rank > 0) {
          const uint64_t msg_bytes = hv_loop_msg.capacity_bytes(req, co.chunk_rows);
          co.loop_msg_ffn[size_t(v)] =
              add_obj("loop message of visit " + std::to_string(v) + cn, ObjectKind::row_result, {OwnerKind::visit, v},
                      msg_bytes, S, false, c * part_stride + 3, aprov);
        }
      }
    }

    if (req.speculation && drafter_node) {
      for (size_t t = 0; t < taps_spec.size(); ++t) {
        const int owner_visit = std::max(taps_spec[t].after_visits - 1, 0);
        ObjectProvenance tprov;
        if (taps_spec[t].after_visits == 0 && embed_node) {
          tprov.node_id = embed_node->id;
          tprov.node_kind = ModuleKind::embed;
          tprov.ancestor_node_ids = embed_anc;
        } else if (owner_visit < V) {
          tprov.node_id = visits[size_t(owner_visit)].moe_node->id;
          tprov.node_kind = ModuleKind::moe;
          tprov.ancestor_node_ids = visits[size_t(owner_visit)].moe_ancestors;
          tprov.physical_layer = visits[size_t(owner_visit)].physical_layer;
          tprov.visit = owner_visit;
          tprov.pass = visits[size_t(owner_visit)].pass;
        }
        co.taps.push_back(add_obj("feature tap " + std::to_string(t) + cn, ObjectKind::feature_tap,
                                  {OwnerKind::visit, owner_visit}, chunk_hv_bytes, S, false,
                                  c * int(taps_spec.size()) + int(t), std::move(tprov)));
      }
    }
  }

  // ---- 7. Resolve subtree-inherited TreePlacementSpec (if provided)
  const bool has_placement = placement != nullptr;
  if (has_placement) {
    gen.placement = resolve_tree_placement(gen, *placement);
  }
  auto is_host_compute = [&](int obj_id) -> bool {
    return has_placement && obj_id >= 0 && size_t(obj_id) < gen.placement.locations.size() &&
           gen.placement.locations[size_t(obj_id)] == ObjectLocation::host_compute;
  };

  auto push_step = [&](ResourceStep st, StepComputeSplit split) {
    split.step_index = int(m.steps.size());
    m.steps.push_back(std::move(st));
    gen.step_splits.push_back(std::move(split));
  };

  auto add_use_or_cpu = [&](ResourceStep& st, StepComputeSplit& split, StepUse use, bool is_weight_obj) {
    if (is_host_compute(use.object)) {
      split.cpu_objects.push_back(use.object);
      if (is_weight_obj) {
        split.cpu_weight_bytes += use.bytes;
        split.cpu_expected_read_bytes += (use.read_in_place_bytes > 0 ? use.read_in_place_bytes : use.bytes);
      }
      return;
    }
    st.uses.push_back(use);
    if (is_weight_obj) split.gpu_objects.push_back(use.object);
  };

  auto finalize_split = [&](StepComputeSplit& split, int rows) {
    if (split.cpu_objects.empty()) {
      split.device = ComputeDevice::gpu;
    } else if (!split.gpu_objects.empty()) {
      split.device = ComputeDevice::split_gpu_cpu;
      split.row_handoff_bytes = 2ull * u(rows) * u(H) * sizeof(float);
    } else {
      split.device = ComputeDevice::cpu;
      split.row_handoff_bytes = 2ull * u(rows) * u(H) * sizeof(float);
    }
  };

  // ---- 8. Emit steps in execution order
  for (int c = 0; c < chunks; ++c) {
    const ChunkObjects& co = chunk_objs[size_t(c)];
    const int S = int(co.rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";

    auto begin_of = [&](int s) {
      int b = 0;
      for (int i = 0; i < s; ++i) b += co.rows[size_t(i)];
      return b;
    };
    auto make_step_ctx = [&](int s, int v, int pass) {
      StepContext ctx;
      ctx.phase = req.phase;
      ctx.chunk = c;
      ctx.slice = s;
      ctx.rows = co.rows[size_t(s)];
      ctx.slice_row_begin = begin_of(s);
      ctx.pos_end = prefill
                        ? (req.pos_begin + int64_t(c) * chunk_rows_all + ctx.slice_row_begin + ctx.rows)
                        : (req.pos_begin > 0 ? std::min<int64_t>(req.context, req.pos_begin + ctx.rows) : req.context);
      ctx.pos_begin = std::max<int64_t>(ctx.pos_end - ctx.rows, 0);
      ctx.visit = v;
      ctx.pass = pass;
      ctx.is_last_slice = (s + 1 == S);
      return ctx;
    };
    auto add_hv_use = [&](ResourceStep& st, int obj, const HiddenVector& hv, const StepContext& ctx, Access acc) {
      const auto spans = hv.valid_spans(req, ctx, acc != Access::read);
      for (const ValidSpan& sp : spans) {
        st.uses.push_back({obj, sp.slice, sp.bytes, acc, sp.write_bytes, 0, sp.offset, sp.write_offset});
      }
    };
    auto add_tap_uses = [&](ResourceStep& st, int after_visits, bool normed, const StepContext& ctx) {
      for (size_t t = 0; t < taps_spec.size() && t < co.taps.size(); ++t) {
        if (taps_spec[t].after_visits == after_visits && taps_spec[t].normed == normed) {
          add_hv_use(st, co.taps[t], hv_hidden, ctx, Access::write);
        }
      }
    };
    auto add_kv_and_sc_uses = [&](ResourceStep& st, int v, const StepContext& ctx) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const bool visit_indexed =
          !prefill && req.kv_indexed && uv.kv_spec.is_global() && kv_draft_obj[size_t(v)] >= 0;
      const double sparse_ratio =
          visit_indexed ? kv_draft_specs[size_t(v)].sparse_read_ratio(std::max<int64_t>(ctx.pos_end, 1)) : 1.0;
      {  // One use per plane segment per plane object: data at [slot*prow), scales (FP8) after all slots.
        const uint64_t rb = uv.kv_spec.row_bytes(req);
        const bool fp8 = uv.kv_spec.uses_fp8(req);
        const uint64_t prow =
            uint64_t(std::max(uv.kv_spec.n_kv, 0)) * uint64_t(std::max(uv.kv_spec.head_dim, 0)) * (fp8 ? 1 : 2);
        const uint64_t srow = fp8 ? uint64_t(std::max(uv.kv_spec.n_kv, 0)) * sizeof(float) : 0;
        const uint64_t scale_base = uint64_t(std::max<int64_t>(uv.kv_spec.total_slots(req), 0)) * prow;
        for (const ValidSpan& sp : uv.kv_spec.valid_spans(req, ctx)) {
          if (rb == 0) continue;
          const int64_t slot_begin = int64_t(sp.offset / rb), len = int64_t(sp.bytes / rb);
          const int64_t w_begin = int64_t(sp.write_offset / rb), w_len = int64_t(sp.write_bytes / rb);
          for (int object : {kv_obj[size_t(v)], kv_obj_v[size_t(v)]})
            for (int plane = 0; plane < 2; ++plane) {
              if (plane == 1 && srow == 0) continue;
              const uint64_t row = plane == 0 ? prow : srow;
              const uint64_t base = plane == 0 ? 0 : scale_base;
              const uint64_t use_bytes = uint64_t(len) * row;
              const uint64_t w_bytes = uint64_t(w_len) * row;
              const uint64_t sparse_in_place =
                  visit_indexed ? std::max<uint64_t>(std::max<uint64_t>(row, w_bytes),
                                                     uint64_t(std::ceil(double(use_bytes) * sparse_ratio)))
                                : 0;
              st.uses.push_back({object, 0, use_bytes,
                                 sp.has_write ? Access::read_write : Access::read, w_bytes, sparse_in_place,
                                 base + uint64_t(slot_begin) * row, base + uint64_t(w_begin) * row});
            }
        }
      }
      // Emit kv_draft uses ONLY when active (indexed decode) OR when the indexer is not rebuildable from kv_exact
      // (e.g. hidden-projected QSA indexers that must be flushed to host during prefill). Rebuildable indexers
      // (Strata 2-bit) stay 0-byte empty during Exact mode and prefill, then materialize lazily from kv_exact.
      if (kv_draft_obj[size_t(v)] >= 0 && (visit_indexed || !kv_draft_specs[size_t(v)].rebuildable_from_kv)) {
        for (const ValidSpan& sp : kv_draft_specs[size_t(v)].valid_spans(req, ctx)) {
          st.uses.push_back({kv_draft_obj[size_t(v)], sp.slice, sp.bytes,
                             sp.has_write ? Access::read_write : Access::read, sp.write_bytes, 0, sp.offset,
                             sp.write_offset});
        }
      }
      for (const ValidSpan& sp : uv.sc_spec.valid_spans(req, ctx)) {
        st.uses.push_back({sc_obj[size_t(v)], sp.slice, sp.bytes, Access::read_write, sp.write_bytes, 0, sp.offset,
                           sp.write_offset});
      }
    };

    // (a) Drafter round step (decode + speculation)
    if (!prefill && req.speculation && drafter_node && drafter_w >= 0) {
      const int B = drafter_node->dims.top_k;
      const int dh = drafter_node->dims.hidden;
      const int dnh = drafter_node->dims.n_heads;
      const int dnkv = drafter_node->dims.n_kv;
      const int dhd = drafter_node->dims.head_dim;
      const int dinter = drafter_node->dims.inter;
      const int dvocab = drafter_node->dims.shared_inter;
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::drafter_round;
      st.name = "drafter round";
      st.rows = B;
      add_use_or_cpu(st, split, {drafter_w, 0, m.objects[size_t(drafter_w)].bytes, Access::read, 0, 0, 0, 0}, true);
      for (size_t ki = 0; ki < drafter_kv.size(); ++ki) {
        const uint64_t d_row = drafter_kv_specs[ki].row_bytes(req);
        const uint64_t d_bytes = m.objects[size_t(drafter_kv[ki])].bytes;
        const uint64_t d_wb = std::min<uint64_t>(u(B) * d_row, d_bytes);
        st.uses.push_back({drafter_kv[ki], 0, d_bytes, Access::read_write, d_wb, 0, 0, d_bytes - d_wb});
      }
      const StepContext ctx0 = make_step_ctx(0, -1, 0);
      for (int t : co.taps) add_hv_use(st, t, hv_hidden, ctx0, Access::read);
      const uint64_t proj = std::max<uint64_t>(u(dnh + 2 * dnkv) * u(dhd), 2 * u(dinter));
      const uint64_t ws_b = u(B) * (2 * u(dh) + proj + std::max<uint64_t>(u(dnh) * u(dhd), u(dinter)) +
                                    u(dnh) * u(dhd) + u(dh)) *
                                sizeof(float) +
                            u(B) * u(dvocab) * sizeof(float);
      st.workspace_ops = {{"drafter block", ws_b, {{"drafter block", ws_b}}}};
      finalize_split(split, B);
      push_step(std::move(st), std::move(split));
    }

    // (b) Embedding steps
    if (embed_node && embed_w >= 0) {
      for (int s = 0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        StepComputeSplit split;
        st.kind = StepKind::embed;
        st.name = "embedding" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        StepUse emb_use{embed_w, 0, embed_weight_meta.bytes, Access::read, 0,
                        embed_weight_meta.read_in_place_bytes(ctx), 0, 0};
        add_use_or_cpu(st, split, emb_use, true);
        add_hv_use(st, co.hidden[0], hv_hidden, ctx, Access::write);
        add_tap_uses(st, 0, false, ctx);
        st.workspace_ops = embed_node->scratch_fn(ctx.rows, prefill);
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
      }
    }

    // (c) Layer steps: Mode A (one step per visit per slice) OR Mode B (Attention step then MoE step)
    auto emit_mode_a_visit_slice = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn;
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = ctx.rows;

      const int d_obj = dense_combined_obj[p];
      add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);

      const auto& eobjs = expert_objs[p];
      const auto& emeta = expert_meta[p];
      for (size_t i = 0; i < eobjs.size(); ++i) {
        StepUse eu{eobjs[i], 0, emeta[i].bytes, Access::read, 0, emeta[i].read_in_place_bytes(ctx), 0, 0};
        add_use_or_cpu(st, split, eu, true);
      }

      add_kv_and_sc_uses(st, v, ctx);

      // Input hidden + decode pending (flushed before LOOP_PRELUDE / LOOP_NEXT at plan.cpp:712, so never read there).
      add_hv_use(st, co.hidden[size_t(input_of[size_t(v)])], hv_hidden, ctx, Access::read);
      if (has_pending_post_conv && v > 0 && !uv.is_loop_prelude && !uv.is_loop_next &&
          co.pending[size_t(v) - 1] >= 0) {
        add_hv_use(st, co.pending[size_t(v) - 1], hv_hidden, ctx, Access::read);
      }
      for (int h : bank[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
      for (int h : loop_in[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
      add_hv_use(st, co.hidden[size_t(v) + 1], hv_hidden, ctx, Access::write);
      if (has_pending_post_conv && co.pending[size_t(v)] >= 0) {
        add_hv_use(st, co.pending[size_t(v)], hv_hidden, ctx, Access::write);
      }
      add_tap_uses(st, v + 1, false, ctx);

      if (gather >= 0) st.uses.push_back({gather, 0, m.objects[size_t(gather)].bytes, Access::read_write, 0, 0, 0, 0});
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = attention_workspace_ops(uv.spec, H, uv.active_loop_rank, ctx.rows, prefill, false,
                                                 model_has_q8_gemm, model_k_max, model_lora_floats,
                                                 model_lora_part_floats);
      st.workspace_ops.push_back(moe_workspace_op(uv.spec, H, uv.active_loop_rank, ctx.rows, prefill,
                                                  opts.per_layer_moe_stage_dtype, model_has_q8_experts,
                                                  model_has_q8_gemm, model_k_max, model_lora_floats,
                                                  model_lora_part_floats, model_has_moe_lora));
      if (uv.active_loop_rank > 0) st.workspace_carry_bytes = 4ull * u(ctx.rows) * u(H) * sizeof(float);
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    auto emit_mode_b_attn = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn + " attn";
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = ctx.rows;

      const int d_obj = split_dense ? attn_dense_obj[p] : dense_combined_obj[p];
      add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);

      add_kv_and_sc_uses(st, v, ctx);

      add_hv_use(st, co.hidden[size_t(input_of[size_t(v)])], hv_hidden, ctx, Access::read);
      if (has_pending_post_conv && v > 0 && !uv.is_loop_prelude && !uv.is_loop_next &&
          co.pending[size_t(v) - 1] >= 0) {
        add_hv_use(st, co.pending[size_t(v) - 1], hv_hidden, ctx, Access::read);
      }
      for (int h : bank[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
      for (int h : loop_in[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);

      // Attention outputs: attn_out (+ loop_msg_ffn when looped)
      add_hv_use(st, co.attn_out[size_t(v)], hv_hidden, ctx, Access::write);
      if (co.loop_msg_ffn[size_t(v)] >= 0) {
        add_hv_use(st, co.loop_msg_ffn[size_t(v)], hv_loop_msg, ctx, Access::write);
      }
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = attention_workspace_ops(uv.spec, H, uv.active_loop_rank, ctx.rows, prefill,
                                                 opts.compact_loop_msg_in_leaf_mode, model_has_q8_gemm, model_k_max,
                                                 model_lora_floats, model_lora_part_floats);
      st.workspace_carry_bytes = 0;
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    auto emit_mode_b_moe = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn + " moe";
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = ctx.rows;

      if (split_dense) {
        if (moe_dense_obj[p] >= 0) {
          const int md = moe_dense_obj[p];
          add_use_or_cpu(st, split, {md, 0, m.objects[size_t(md)].bytes, Access::read, 0, 0, 0, 0}, true);
        }
      } else {
        const int d_obj = dense_combined_obj[p];
        add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);
      }

      const auto& eobjs = expert_objs[p];
      const auto& emeta = expert_meta[p];
      for (size_t i = 0; i < eobjs.size(); ++i) {
        StepUse eu{eobjs[i], 0, emeta[i].bytes, Access::read, 0, emeta[i].read_in_place_bytes(ctx), 0, 0};
        add_use_or_cpu(st, split, eu, true);
      }

      // MoE updates ShortConv's FFN post-conv channels (shared across Attention -> MoE without re-pull).
      for (const ValidSpan& sp : uv.sc_spec.valid_spans(req, ctx)) {
        st.uses.push_back({sc_obj[size_t(v)], sp.slice, sp.bytes, Access::read_write, sp.write_bytes, 0, sp.offset,
                           sp.write_offset});
      }

      // Inputs from Attention + AttnRes bank
      add_hv_use(st, co.attn_out[size_t(v)], hv_hidden, ctx, Access::read);
      if (co.loop_msg_ffn[size_t(v)] >= 0) {
        add_hv_use(st, co.loop_msg_ffn[size_t(v)], hv_loop_msg, ctx, Access::read);
      }
      for (int h : bank[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);

      // Outputs: hidden[v+1] (+ decode pending + taps)
      add_hv_use(st, co.hidden[size_t(v) + 1], hv_hidden, ctx, Access::write);
      if (has_pending_post_conv && co.pending[size_t(v)] >= 0) {
        add_hv_use(st, co.pending[size_t(v)], hv_hidden, ctx, Access::write);
      }
      add_tap_uses(st, v + 1, false, ctx);

      if (gather >= 0) st.uses.push_back({gather, 0, m.objects[size_t(gather)].bytes, Access::read_write, 0, 0, 0, 0});
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = {moe_workspace_op(uv.spec, H, uv.active_loop_rank, ctx.rows, prefill,
                                           opts.per_layer_moe_stage_dtype, model_has_q8_experts, model_has_q8_gemm,
                                           model_k_max, model_lora_floats, model_lora_part_floats,
                                           model_has_moe_lora)};
      st.workspace_carry_bytes = 0;
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    if (leaf_mode) {
      for (int v = 0; v < V; ++v) {
        // Leaf-major within a visit: all slices of Attention (sharing attn dense + KV once), then all slices of MoE
        // (sharing MoE dense + experts once).  For S == 1 (ring-2), this is attn(v) immediately followed by moe(v).
        for (int s = 0; s < S; ++s) emit_mode_b_attn(v, s);
        for (int s = 0; s < S; ++s) emit_mode_b_moe(v, s);
      }
    } else {
      for (int v = 0; v < V; ++v) {
        for (int s = 0; s < S; ++s) emit_mode_a_visit_slice(v, s);
      }
    }

    // (d) Head steps (runs RES_MIX + post-norm taps + HeadBlock before drafter_context reads those taps)
    if (head_node) {
      for (int s = 0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        StepComputeSplit split;
        st.kind = StepKind::head;
        st.name = "head" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        for (int h : bank[size_t(V)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
        add_hv_use(st, co.hidden[size_t(V)], hv_hidden, ctx, Access::read);
        if (has_pending_post_conv && V > 0 && co.pending[size_t(V) - 1] >= 0) {
          add_hv_use(st, co.pending[size_t(V) - 1], hv_hidden, ctx, Access::read);
        }
        add_tap_uses(st, V, true, ctx);
        if (ctx.is_last_slice && head_w >= 0) {
          add_use_or_cpu(st, split, {head_w, 0, head_weight_bytes, Access::read, 0, 0, 0, 0}, true);
        }
        auto ops = head_node->scratch_fn(ctx.rows, prefill);
        if (!ctx.is_last_slice && ops.size() > 1) {
          ops[1].bytes = 0;
          ops[1].items.clear();
        } else if (ops.size() > 1) {
          const int head_rows = prefill ? 1 : ctx.rows;
          if (model_lora_floats > 0) {
            const uint64_t b = op_sizing::align_up(u(head_rows) * u(model_lora_floats) * sizeof(float),
                                                   op_sizing::kBufferAlignBytes);
            ops[1].items.push_back({"adapter projections", b});
            ops[1].bytes += b;
          }
          if (model_lora_part_floats > 0) {
            const uint64_t b = op_sizing::align_up(
                std::min<uint64_t>(u(head_rows), 128) * u(model_lora_part_floats) * sizeof(float),
                op_sizing::kBufferAlignBytes);
            ops[1].items.push_back({"adapter partials", b});
            ops[1].bytes += b;
          }
        }
        st.workspace_ops = std::move(ops);
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
      }
    }

    // (e) Drafter context steps (prefill + speculation, after head's post-norm taps)
    if (prefill && req.speculation && drafter_node && drafter_w >= 0) {
      const int dh = drafter_node->dims.hidden;
      const int dnkv = drafter_node->dims.n_kv;
      const int dhd = drafter_node->dims.head_dim;
      for (int s = 0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        StepComputeSplit split;
        st.kind = StepKind::drafter_context;
        st.name = "drafter context" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        add_use_or_cpu(st, split, {drafter_w, 0, m.objects[size_t(drafter_w)].bytes, Access::read, 0, 0, 0, 0}, true);
        for (size_t ki = 0; ki < drafter_kv.size(); ++ki) {
          const uint64_t d_row = drafter_kv_specs[ki].row_bytes(req);
          const uint64_t d_seen = std::min<uint64_t>(m.objects[size_t(drafter_kv[ki])].bytes, u(ctx.pos_end) * d_row);
          const uint64_t d_wb = std::min<uint64_t>(u(ctx.rows) * d_row, d_seen);
          st.uses.push_back({drafter_kv[ki], 0, d_seen, Access::read_write, d_wb, 0, 0, d_seen - d_wb});
        }
        for (int t : co.taps) add_hv_use(st, t, hv_hidden, ctx, Access::read);
        const uint64_t eff_cx = std::max(u(dh), u(tree.dims.gdn_nk));
        const uint64_t eff_ckv = std::max(2 * u(dnkv) * u(dhd), u(tree.dims.gdn_nv));
        const uint64_t cx_b = op_sizing::align_up(u(ctx.rows) * eff_cx * sizeof(float), op_sizing::kBufferAlignBytes);
        const uint64_t ckv_b = op_sizing::align_up(u(ctx.rows) * eff_ckv * sizeof(float), op_sizing::kBufferAlignBytes);
        const uint64_t hp_b = op_sizing::align_up(u(ctx.rows) * u(H) * sizeof(float), op_sizing::kBufferAlignBytes);
        const uint64_t stage_b =
            drafter_node->dims.lora_rank > 0
                ? op_sizing::align_up(std::min<uint64_t>(u(ctx.rows), 256) * u(drafter_node->dims.lora_rank) * u(H) *
                                          sizeof(float),
                                      op_sizing::kBufferAlignBytes)
                : 0;
        const uint64_t ctx_bufs = cx_b + ckv_b + hp_b + stage_b;
        const uint64_t ctx_scratch =
            op_sizing::gemm_scratch_bytes(ctx.rows, std::max({dh, H, model_k_max}), model_has_q8_gemm);
        const uint64_t ws_b = ctx_bufs + ctx_scratch;
        st.workspace_ops = {{"context", ws_b, {{"context", ctx_bufs}, {"GEMM staging", ctx_scratch}}}};
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
      }
    }
  }

  return gen;
}

}  // namespace flyx::models::inkling2
