// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rules both backends check at open over a description's wide residual (HC READ and WRITE), gated delta product,
// DSA indexer, squared-ReLU and latent experts, side rows, bias on the logits, MTP layer without hyper-connections and
// FLYX_ACT_F32 (include/flyx/backend_abi.h), in one place, so that cpu_ref and CUDA refuse a description in the same
// words:
//   * the refusal's form, "<kind> block <index>: <reason>";
//   * every rule's reason;
//   * the rules over the description itself, which both backends check at open: each gives the first rule broken, as
//     its refusal (a string, empty where none is broken) or its reason (null where none is).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::backends::abi_checks {

// ---- the refusal's form -----------------------------------------------------------------------------------------

// The name of a block kind in a refusal; "" for a kind these checks do not name.
inline const char* kind_name(int32_t block_kind) {
  switch (block_kind) {
    case FLYX_BLOCK_HC: return "hc";
    case FLYX_BLOCK_GDN: return "gdn";
    case FLYX_BLOCK_ATTN: return "attn";
    case FLYX_BLOCK_MLP: return "mlp";
    case FLYX_BLOCK_MOE: return "moe";
    case FLYX_BLOCK_MTP: return "mtp";
    default: return "";
  }
}

inline std::string named(const char* kind, const char* what, int index, std::string_view reason) {
  std::string s = kind;
  if (!s.empty()) s += ' ';
  s += what;
  s += ' ';
  s += std::to_string(index);
  s += ": ";
  s += reason;
  return s;
}

// "<kind> block <index>: <reason>" ("block <index>: <reason>" for a kind kind_name does not name).
inline std::string block_refusal(int32_t block_kind, int index, std::string_view reason) {
  return named(kind_name(block_kind), "block", index, reason);
}

// "gdn state <index>: <reason>" for a GDN state, "state <index>: <reason>" for another.
inline std::string state_refusal(int32_t state_kind, int index, std::string_view reason) {
  return named(state_kind == FLYX_STATE_GDN ? "gdn" : "", "state", index, reason);
}

// "weight <index>: <reason>".
inline std::string weight_refusal(int index, std::string_view reason) { return named("", "weight", index, reason); }

// ---- the rules: each reason as block_refusal (or state_refusal, weight_refusal) gives it ------------------------
// tests/backends/cpu_ref/open_test.cpp and tests/backends/cuda/loader_test.cpp expect these strings from both backends.

// HC READ and WRITE, and where a weight layer holds them (hc_read_write_refusal).
inline constexpr const char* kHcReadWeights = "HC READ without its weights";
inline constexpr const char* kHcReadHasSide = "HC READ's has_side not 0 or 1";
inline constexpr const char* kHcReadSide = "HC READ's side read without its side_weights or side_norm";
inline constexpr const char* kHcWriteWeights = "HC WRITE without its weights or retain";
inline constexpr const char* kHcStaticShapes =
    "HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16";
inline constexpr const char* kHcFamilies = "HC READ/WRITE beside MIX/SCATTER";
inline constexpr const char* kHcFirstExpand = "the target's first HC block is not EXPAND";
inline constexpr const char* kHcStreams = "HC blocks of one target with different streams";
inline constexpr const char* kHcSideReader =
    "HC READ's side rows not read, within its weight layer, by exactly one MoE with routed_from_side (no other side "
    "writer between them)";
inline constexpr const char* kHcWriteAfterBody = "HC WRITE not right after its mixer or FFN";
inline constexpr const char* kHcDynamicBeside =
    "an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a drafter's included)";

// HC READ and WRITE anywhere in a description (a drafter's included) make its streams static throughout: no block
// beside them may read what the dynamic hyper-connections keep per row (an HC MIX, SCATTER or COLLAPSE, an MTP layer
// with has_hc, a PLE block; the CUDA backend keeps no HC norm rows for such a model).  The first such block's refusal,
// checked after a target's READ and WRITE rules (kHcFamilies names a target's MIX or SCATTER first); empty where none.
inline std::string hc_dynamic_beside_refusal(const flyx_model_desc& d) {
  const int n = d.blocks ? d.n_blocks : 0;
  bool statics = false;
  for (int i = 0; i < n; ++i)
    statics = statics || (d.blocks[i].kind == FLYX_BLOCK_HC &&
                          (d.blocks[i].hc.phase == FLYX_HC_READ || d.blocks[i].hc.phase == FLYX_HC_WRITE));
  for (int i = 0; statics && i < n; ++i) {
    const flyx_block& b = d.blocks[i];
    const bool dynamic = b.kind == FLYX_BLOCK_HC && (b.hc.phase == FLYX_HC_MIX || b.hc.phase == FLYX_HC_SCATTER ||
                                                     b.hc.phase == FLYX_HC_COLLAPSE);
    if (dynamic || (b.kind == FLYX_BLOCK_MTP && b.mtp.has_hc) || b.kind == FLYX_BLOCK_PLE)
      return block_refusal(b.kind, i, kHcDynamicBeside);
  }
  return {};
}

// The gated delta product (flyx_gdn_block's updates, q, k, v, decay_min, gate_first, out_norm_heads).
inline constexpr const char* kGdnUpdatesRange = "updates below 0";
inline constexpr const char* kGdnUpdatesHeads = "updates > 1 beside nk != nv";
inline constexpr const char* kGdnUpdatesAdapters = "updates > 1 beside adapters";
inline constexpr const char* kGdnUpdatesSigmoid = "updates > 1 beside a sigmoid output gate (out_gate_act 1)";
inline constexpr const char* kGdnUpdatesState = "updates differ from its state's";
inline constexpr const char* kGdnApart = "qkv -1 without each of q, k and v";
inline constexpr const char* kGdnDecayMin = "decay_min above 0 or not finite";
inline constexpr const char* kGdnDecayMinState = "decay_min differs from another block's on its state";
inline constexpr const char* kGdnFlags = "gate_first or out_norm_heads not 0 or 1";
inline constexpr const char* kGdnSsm =
    "Mamba-2 (FLYX_GDN_RULE_SSM) beside updates > 1, q, k and v apart, decay_min, gate_first or out_norm_heads";

// The attention indexer's DSA mode (index_mode).
inline constexpr const char* kIndexMode = "index_mode neither QSA nor DSA";
inline constexpr const char* kDsaIndexer = "DSA without an indexer (has_indexer 0)";
inline constexpr const char* kDsaIndexW = "DSA without index_w";
inline constexpr const char* kDsaKeyBits = "DSA index_key_bits neither 16 nor 32";
inline constexpr const char* kDsaNorms = "DSA index_q_in or index_k_out not a LayerNorm with its weight and bias";
inline constexpr const char* kDsaGroup = "DSA beside group_size != 1";
inline constexpr const char* kDsaIndexKvHeads = "DSA beside index_kv_heads != 1";
inline constexpr const char* kDsaRotary = "DSA beside rotary (rot_dim, rope_kind, yarn or mrope)";
inline constexpr const char* kDsaQkNorm = "DSA beside a q_norm or k_norm on the attention";
inline constexpr const char* kDsaSinks = "DSA beside sinks";
inline constexpr const char* kDsaWindow = "DSA beside a window";
inline constexpr const char* kDsaKvShared = "DSA beside kv_shared";
inline constexpr const char* kDsaAdapters = "DSA beside adapters";
inline constexpr const char* kDsaIndexNorms = "DSA beside index_q_norm or index_k_norm";

// Squared ReLU (FLYX_MOE_RELU2): an MLP's, the experts'.
inline constexpr const char* kRelu2Limit = "RELU2's act_limit below 0 or not finite";
inline constexpr const char* kRelu2Gate = "RELU2 with a gate";
inline constexpr const char* kRelu2Weights = "RELU2 without up and down";
inline constexpr const char* kRelu2MlpStages =
    "RELU2 beside a norm after down, an out scale, a per-layer stage or adapters";
inline constexpr const char* kRelu2Experts =
    "RELU2 experts with a gate (gate_up is their up alone), biases, SiTU parameters or adapters";

// Latent experts, the side input (routed_from_side) and the bias on the logits (router_bias_on_logits).
inline constexpr const char* kLatentNegative = "latent below 0";
inline constexpr const char* kLatentAct = "latent experts of an activation other than RELU2";
inline constexpr const char* kLatentWeights = "latent experts without latent_down, latent_up or latent_norm";
inline constexpr const char* kLatentWidth = "latent experts wider than hidden (latent > hidden)";
inline constexpr const char* kLatentBesideMlp = "latent experts beside an MLP neither RELU2 nor SwiGLU";
inline constexpr const char* kLatentShared =
    "latent experts beside a shared expert (has_shared; the MLP beside them, has_mlp, is theirs)";
inline constexpr const char* kLatentNorms = "latent experts with has_post_norm or has_out_norm";
inline constexpr const char* kLatentConvMix =
    "latent experts beside a ShortConv, a depth-residual mix or a loop controller";
inline constexpr const char* kRoutedFromSideNorm = "routed_from_side beside a router norm";
inline constexpr const char* kRoutedFromSide = "routed_from_side with no side writer before it in its layer";
inline constexpr const char* kBiasOnLogitsNeeds = "router_bias_on_logits without router_bias and sigmoid gating";
inline constexpr const char* kBiasOnLogitsBeside = "router_bias_on_logits beside a logit bias";

// The MTP block's side rows (has_side) and its FFN without hyper-connections.
inline constexpr const char* kMtpHasSide = "has_side not 0 or 1";
inline constexpr const char* kMtpSideNorm = "has_side without its side_norm";
inline constexpr const char* kMtpSideHc = "has_side beside has_hc";
inline constexpr const char* kMtpSideReader = "has_side without an MoE that reads the side rows (routed_from_side)";
inline constexpr const char* kMtpFfn =
    "a non-HC MTP without its output norm, or whose FFN is no MLP or MoE block that norms its own input (body_only)";
inline constexpr const char* kMtpMoeNorm = "a non-HC MTP's MoE without its own norm";

// FLYX_ACT_F32 (as weight_refusal gives them).
inline constexpr const char* kActF32Dtype = "FLYX_ACT_F32 on a weight neither F32 nor BF16";
inline constexpr const char* kActF32Reader =
    "FLYX_ACT_F32 on a weight no MoE router, DSA index_w or rel_attn sink_proj, k_conv_proj or v_conv_proj reads";

// Whether weight `w` is one a backend reads with float32 inputs where FLYX_ACT_F32 marks it (an MoE block's router,
// a DSA attention's index_w, a rel_attn block's sink_proj, k_conv_proj or v_conv_proj: the CUDA backend's lin_f32 and
// dsa_head_weights), checked after kActF32Dtype.
inline bool act_f32_reader(const flyx_model_desc& d, int w) {
  for (int i = 0; d.blocks && i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if ((b.kind == FLYX_BLOCK_MOE && b.moe.router == w) ||
        (b.kind == FLYX_BLOCK_ATTN && b.attn.index_mode == FLYX_INDEX_DSA && b.attn.index_w == w) ||
        (b.kind == FLYX_BLOCK_REL_ATTN &&
         (b.rel_attn.sink_proj == w || b.rel_attn.k_conv_proj == w || b.rel_attn.v_conv_proj == w)))
      return true;
  }
  return false;
}

// ---- the rules over a description --------------------------------------------------------------------------------

// Whether any of a block's first n adapters has a rank.
inline bool any_adapter(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0 || l[i].rank8 > 0) return true;
  return false;
}

// The MLP beside the experts of an MTP layer's MoE (flyx_moe_block::has_mlp), which that MoE runs on the same rows in
// the layer's draft step, a block of the layer; -1 where the layer's FFN is an MLP, or an MoE without one, or where
// has_mlp names no MLP block (which open refuses).
inline int mtp_beside_mlp(const flyx_model_desc& d, const flyx_mtp_block& t) {
  if (t.mlp < 0 || t.mlp >= d.n_blocks || d.blocks[t.mlp].kind != FLYX_BLOCK_MOE) return -1;
  const flyx_moe_block& e = d.blocks[t.mlp].moe;
  return e.has_mlp && e.mlp >= 0 && e.mlp < d.n_blocks && d.blocks[e.mlp].kind == FLYX_BLOCK_MLP ? e.mlp : -1;
}

// The rules of a target's HC READ and WRITE (backend_abi.h flyx_hc_block): the first refusal, empty where the
// description keeps them.  The target's blocks are those of no drafter (an MTP's layer and HC blocks, a kv-shared
// MTP's layers) and not an MLP an MoE runs beside its experts; a target with neither READ nor WRITE is held to none.
// A weight layer runs from a body up to the next mixer, the FFN after an FFN, or the head (the CUDA backend's
// weight_layers places a READ and a WRITE with their body there, and a READ's side rows feed that layer's MoE).  Then,
// READ or WRITE anywhere, no block beside them that reads the dynamic hyper-connections' rows
// (hc_dynamic_beside_refusal).
inline std::string hc_read_write_refusal(const flyx_model_desc& d) {
  const int n = d.blocks ? std::max(d.n_blocks, 0) : 0;
  std::vector<char> outside(static_cast<size_t>(n), 0);
  auto mark = [&](int j) {
    if (j >= 0 && j < n) outside[size_t(j)] = 1;
  };
  for (int i = 0; i < n; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      mark(b.mtp.attn);
      mark(b.mtp.mlp);
      if (b.mtp.has_hc) {
        mark(b.mtp.hc_attn);
        mark(b.mtp.hc_ffn);
        mark(b.mtp.hc_head);
      }
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const int layers = std::clamp(b.kv_shared_mtp.layers, 0, n);
      for (int j = 0; j < 2 * layers; ++j) mark(b.kv_shared_mtp.first_layer + j);
    } else if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) {
      mark(b.moe.mlp);
    }
  }
  auto target_hc = [&](int j) -> const flyx_hc_block* {
    return j >= 0 && j < n && !outside[size_t(j)] && d.blocks[j].kind == FLYX_BLOCK_HC ? &d.blocks[j].hc : nullptr;
  };
  auto read_or_write = [](const flyx_hc_block* h) {
    return h && (h->phase == FLYX_HC_READ || h->phase == FLYX_HC_WRITE);
  };
  bool any = false;
  for (int i = 0; i < n; ++i) any = any || read_or_write(target_hc(i));
  if (!any) return hc_dynamic_beside_refusal(d);  // a drafter's READ or WRITE
  auto mixer = [&](int j) {
    const int k = d.blocks[j].kind;
    return k == FLYX_BLOCK_ATTN || k == FLYX_BLOCK_GDN || k == FLYX_BLOCK_REL_ATTN;
  };
  auto ffn = [&](int j) { return d.blocks[j].kind == FLYX_BLOCK_MLP || d.blocks[j].kind == FLYX_BLOCK_MOE; };
  auto target_body = [&](int j) { return j >= 0 && j < n && !outside[size_t(j)] && (mixer(j) || ffn(j)); };
  auto refusal = [](int i, const char* reason) { return block_refusal(FLYX_BLOCK_HC, i, reason); };
  auto present = [&](int w) { return d.weights && w >= 0 && w < d.n_weights && d.weights[w].t; };
  auto per_stream = [&](int w, int streams) {  // [streams] F32
    const flyx_tensor_view& t = *d.weights[w].t;
    return t.dtype == FLYX_DT_F32 && t.ndim == 1 && t.shape[0] == streams;
  };
  auto retention = [&](int w, int streams) {  // [streams, streams] F32 or BF16
    const flyx_tensor_view& t = *d.weights[w].t;
    return (t.dtype == FLYX_DT_F32 || t.dtype == FLYX_DT_BF16) && t.ndim == 2 && t.shape[0] == streams &&
           t.shape[1] == streams;
  };
  int first = -1;
  bool mixes = false, statics = false;  // a MIX or SCATTER seen; a READ or WRITE seen
  for (int i = 0; i < n; ++i) {
    const flyx_hc_block* h = target_hc(i);
    if (!h) continue;
    if (first < 0) {
      if (h->phase != FLYX_HC_EXPAND) return refusal(i, kHcFirstExpand);
      first = i;
    }
    const int S = h->streams;
    if (S != d.blocks[first].hc.streams) return refusal(i, kHcStreams);
    mixes = mixes || h->phase == FLYX_HC_MIX || h->phase == FLYX_HC_SCATTER;
    statics = statics || read_or_write(h);
    if (mixes && statics) return refusal(i, kHcFamilies);
    if (h->phase == FLYX_HC_READ) {
      if (!present(h->weights)) return refusal(i, kHcReadWeights);
      if (h->has_side != 0 && h->has_side != 1) return refusal(i, kHcReadHasSide);
      if (h->has_side && (!present(h->side_weights) || !present(h->side_norm.w))) return refusal(i, kHcReadSide);
      if (S < 1 || !per_stream(h->weights, S) || (h->has_side && !per_stream(h->side_weights, S)))
        return refusal(i, kHcStaticShapes);
    } else if (h->phase == FLYX_HC_WRITE) {
      if (!present(h->weights) || !present(h->retain)) return refusal(i, kHcWriteWeights);
      if (S < 1 || !per_stream(h->weights, S) || !retention(h->retain, S)) return refusal(i, kHcStaticShapes);
      if (!target_body(i - 1)) return refusal(i, kHcWriteAfterBody);
    }
  }
  // A READ's side rows: read by exactly one MoE of its weight layer routed from them, with no other side writer first.
  for (int i = 0; i < n; ++i) {
    const flyx_hc_block* h = target_hc(i);
    if (!h || h->phase != FLYX_HC_READ || !h->has_side) continue;
    int readers = 0;
    bool body = false, ffn_seen = false;
    for (int j = i + 1; j < n; ++j) {
      if (outside[size_t(j)]) continue;
      if (d.blocks[j].kind == FLYX_BLOCK_HEAD) break;
      const flyx_hc_block* next = target_hc(j);
      if (next && next->phase == FLYX_HC_READ && next->has_side) break;  // another side writer
      if (!target_body(j)) continue;
      if ((mixer(j) && body) || (ffn(j) && ffn_seen)) break;  // the next weight layer
      body = true;
      ffn_seen = ffn_seen || ffn(j);
      if (d.blocks[j].kind == FLYX_BLOCK_MOE && d.blocks[j].moe.routed_from_side) ++readers;
    }
    if (readers != 1) return refusal(i, kHcSideReader);
  }
  return hc_dynamic_beside_refusal(d);
}

// The gated delta product's rules (flyx_gdn_block's and flyx_state's updates, q, k, v, decay_min, gate_first and
// out_norm_heads): the first refusal, empty where the description keeps them.
inline std::string gated_delta_product_refusal(const flyx_model_desc& d) {
  for (int i = 0; i < d.n_states; ++i)
    if (d.states[i].kind == FLYX_STATE_GDN && d.states[i].updates < 0)
      return state_refusal(FLYX_STATE_GDN, i, kGdnUpdatesRange);
  std::map<int, double> floor_of;  // a GDN state's decay_min: its first block's
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_GDN) continue;
    const flyx_gdn_block& g = d.blocks[i].gdn;
    auto refusal = [i](const char* reason) { return block_refusal(FLYX_BLOCK_GDN, i, reason); };
    if (g.updates < 0) return refusal(kGdnUpdatesRange);
    if (g.rule == FLYX_GDN_RULE_SSM &&
        (g.updates > 1 || g.qkv < 0 || g.decay_min != 0.0 || g.gate_first != 0 || g.out_norm_heads != 0))
      return refusal(kGdnSsm);
    if (g.updates > 1) {  // a key head for each value head, no adapters, a SiLU gate
      if (g.nk != g.nv) return refusal(kGdnUpdatesHeads);
      if (any_adapter(g.lora, FLYX_GDN_LINS)) return refusal(kGdnUpdatesAdapters);
      if (g.out_gate_act != 0) return refusal(kGdnUpdatesSigmoid);
    }
    if (g.state >= 0 && g.state < d.n_states && d.states[g.state].kind == FLYX_STATE_GDN &&
        std::max(g.updates, 1) != std::max(d.states[g.state].updates, 1))
      return refusal(kGdnUpdatesState);
    if (g.qkv < 0 && (g.q < 0 || g.k < 0 || g.v < 0)) return refusal(kGdnApart);
    if (!std::isfinite(g.decay_min) || g.decay_min > 0.0) return refusal(kGdnDecayMin);
    if (const auto [at, first] = floor_of.emplace(g.state, g.decay_min); !first && at->second != g.decay_min)
      return refusal(kGdnDecayMinState);
    if ((g.gate_first != 0 && g.gate_first != 1) || (g.out_norm_heads != 0 && g.out_norm_heads != 1))
      return refusal(kGdnFlags);
  }
  return {};
}

// An attention block's index_mode against DSA's rules: the reason, null where it keeps them.  QSA reads none of DSA's
// fields.
inline const char* index_mode_rule(const flyx_attn_block& b) {
  if (b.index_mode != FLYX_INDEX_QSA && b.index_mode != FLYX_INDEX_DSA) return kIndexMode;
  if (b.index_mode == FLYX_INDEX_QSA) return nullptr;
  auto layer_norm = [](const flyx_vnorm& n) { return n.kind == FLYX_NORM_LAYER && n.w >= 0 && n.b >= 0; };
  const bool yarn = b.yarn.factor > 1.0;  // YaRN scales the rotary (factor 1 or below: plain RoPE)
  const bool mrope = b.mrope_section[0] > 0 || b.mrope_section[1] > 0 || b.mrope_section[2] > 0;
  if (!b.has_indexer) return kDsaIndexer;
  if (b.index_w < 0) return kDsaIndexW;
  if (b.index_key_bits != 16 && b.index_key_bits != 32) return kDsaKeyBits;
  if (!layer_norm(b.index_q_in) || !layer_norm(b.index_k_out)) return kDsaNorms;
  if (b.group_size != 1) return kDsaGroup;
  if (b.index_kv_heads != 1) return kDsaIndexKvHeads;
  if (b.rot_dim != 0 || b.rope_kind != FLYX_ROPE_PLAIN || yarn || mrope) return kDsaRotary;
  if (b.q_norm.w >= 0 || b.k_norm.w >= 0) return kDsaQkNorm;
  if (b.sinks >= 0) return kDsaSinks;
  if (b.window != 0) return kDsaWindow;
  if (b.kv_shared) return kDsaKvShared;
  if (any_adapter(b.lora, 4) || b.gate_lora.rank > 0 || b.gate_lora.rank8 > 0) return kDsaAdapters;
  if (b.index_q_norm.w >= 0 || b.index_k_norm.w >= 0) return kDsaIndexNorms;
  return nullptr;
}

// RELU2's limit: a finite act_limit of 0 (the plain square) or above (an infinite one would make relu2 0 times
// infinity).
inline bool relu2_limit(float limit) { return std::isfinite(limit) && limit >= 0.f; }

// A squared-ReLU MLP block: the reason, null where it keeps the rules (the limit, no gate, up and down named, none of
// the stages RELU2 has no path beside: the norm after down, the out scale, the per-layer stage, adapters).  An
// act_limit beside another activation is unread.
inline const char* relu2_mlp_rule(const flyx_mlp_block& f) {
  if (f.act != FLYX_MOE_RELU2) return nullptr;
  if (!relu2_limit(f.act_limit)) return kRelu2Limit;
  if (f.gate >= 0) return kRelu2Gate;
  if (f.up < 0 || f.down < 0) return kRelu2Weights;
  if (f.has_post_norm || f.has_out_scale || f.has_per_layer || any_adapter(f.lora, 3)) return kRelu2MlpStages;
  return nullptr;
}

// Whether the side rows MoE block i reads (routed_from_side) are written before it in its layer: by an HC READ with
// has_side between it and its layer's mixer, or the READ that leads the mixer; or, where i is an MTP layer's MoE, by
// that MTP block's side norm (has_side).
inline bool side_rows_written(const flyx_model_desc& d, int i) {
  for (int j = 0; j < d.n_blocks; ++j)
    if (d.blocks[j].kind == FLYX_BLOCK_MTP && d.blocks[j].mtp.mlp == i) return d.blocks[j].mtp.has_side != 0;
  const flyx_moe_block& e = d.blocks[i].moe;
  bool mixer = false;
  for (int j = i - 1; j >= 0; --j) {
    const flyx_block& b = d.blocks[j];
    if (b.kind == FLYX_BLOCK_HC) {
      if (b.hc.phase == FLYX_HC_READ && b.hc.has_side) return true;
      if (mixer) return false;  // the mixer's lead, its layer's first block
      continue;                 // the FFN's lead, the mixer's write
    }
    if (mixer) return false;  // a mixer without a lead: the block before it is another layer's
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN) {
      mixer = true;
      continue;
    }
    if (e.has_mlp && j == e.mlp) continue;  // its own MLP beside it, placed before it (Gemma 4's order)
    return false;
  }
  return false;
}

// MoE block i's squared-ReLU experts, latent experts, side rows and bias on the logits: the reason, null where it keeps
// the rules.  RELU2 experts are ungated (gate_up is their up alone), without biases, SiTU parameters, adapters or a
// gated shared expert; latent experts are RELU2's, with latent_down, latent_up and latent_norm, without the norms after
// the experts, a shared expert, a ShortConv, a depth-residual mix or a loop controller (none of which runs on latent
// rows), no wider than hidden, and beside an MLP of RELU2 or SwiGLU alone; side rows feed the router in place of the
// experts' normed rows (so never beside a router norm), written before the block in its layer; the bias on the logits
// needs the router's bias and sigmoid gating, and no logit bias beside it.
inline const char* moe_experts_rule(const flyx_model_desc& d, int i) {
  const flyx_moe_block& e = d.blocks[i].moe;
  if (e.act == FLYX_MOE_RELU2) {
    if (!relu2_limit(e.act_limit)) return kRelu2Limit;
    if (e.gate >= 0 || e.up >= 0 || e.gate_b >= 0 || e.up_b >= 0 || e.down_b >= 0 || e.situ_beta != 0.f ||
        e.situ_linear_beta != 0.f || any_adapter(e.lora, 3) || (e.has_shared && e.shared_gate >= 0))
      return kRelu2Experts;
    if (e.gate_up < 0 || e.down < 0) return kRelu2Weights;
  }
  if (e.latent < 0) return kLatentNegative;
  if (e.latent > 0) {
    if (e.act != FLYX_MOE_RELU2) return kLatentAct;
    if (e.latent_down < 0 || e.latent_up < 0 || e.latent_norm.w < 0) return kLatentWeights;
    if (e.has_post_norm || e.has_out_norm) return kLatentNorms;
    if (e.has_shared) return kLatentShared;
    if (e.post_conv >= 0 || e.res_query >= 0 || e.loop_rank != 0) return kLatentConvMix;
    if (e.latent > e.hidden) return kLatentWidth;
    const bool mlp = e.has_mlp && e.mlp >= 0 && e.mlp < d.n_blocks && d.blocks[e.mlp].kind == FLYX_BLOCK_MLP;
    if (mlp && d.blocks[e.mlp].mlp.act != FLYX_MOE_RELU2 && d.blocks[e.mlp].mlp.act != FLYX_MOE_SWIGLU)
      return kLatentBesideMlp;
  }
  if (e.routed_from_side) {
    if (e.has_router_norm) return kRoutedFromSideNorm;
    if (!side_rows_written(d, i)) return kRoutedFromSide;
  }
  if (e.router_bias_on_logits) {
    if (e.router_bias < 0 || !e.gating) return kBiasOnLogitsNeeds;
    if (e.router_logit_b >= 0) return kBiasOnLogitsBeside;
  }
  return nullptr;
}

// An MTP layer's side rows and, without hyper-connections, its FFN: the reason, null where it keeps the rules.  Side
// rows (has_side) come with their side_norm, not beside has_hc, and its MoE reads them (routed_from_side).  Without
// has_hc, an output norm follows an MLP or MoE block that is no body (body_only: it norms its own input), an MoE with
// its own norm.
inline const char* mtp_rule(const flyx_model_desc& d, const flyx_mtp_block& t) {
  const flyx_block* f = t.mlp >= 0 && t.mlp < d.n_blocks ? &d.blocks[t.mlp] : nullptr;
  const flyx_moe_block* e = f && f->kind == FLYX_BLOCK_MOE ? &f->moe : nullptr;
  if (t.has_side != 0 && t.has_side != 1) return kMtpHasSide;
  if (t.has_side) {
    if (t.side_norm.w < 0 || t.side_norm.w >= d.n_weights || !d.weights || !d.weights[t.side_norm.w].t)
      return kMtpSideNorm;
    if (t.has_hc) return kMtpSideHc;
    if (!e || !e->routed_from_side) return kMtpSideReader;
  }
  if (t.has_hc) return nullptr;
  const bool mlp = f && f->kind == FLYX_BLOCK_MLP && !f->mlp.body_only;
  if (t.norm.w < 0 || (!mlp && !(e && !e->body_only))) return kMtpFfn;
  return e && e->norm.w < 0 ? kMtpMoeNorm : nullptr;
}

// Weight w's FLYX_ACT_F32: the reason, null where it keeps the rules (an F32 or BF16 weight a reader of float32
// inputs reads, act_f32_reader) or the weight takes other inputs.
inline const char* act_f32_rule(const flyx_model_desc& d, int w) {
  const flyx_weight& x = d.weights[w];
  if (x.activations != FLYX_ACT_F32) return nullptr;
  if (x.t && x.t->dtype != FLYX_DT_F32 && x.t->dtype != FLYX_DT_BF16) return kActF32Dtype;
  if (!act_f32_reader(d, w)) return kActF32Reader;
  return nullptr;
}

}  // namespace flyx::backends::abi_checks
