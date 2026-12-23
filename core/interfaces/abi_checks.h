// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The open checks of backend ABI 142's modes and fields (include/flyx/backend_abi.h: NemoChonk's wide residual, gated
// delta product, DSA indexer, squared-ReLU and latent experts, FLYX_ACT_F32), in one place for both backends, so that
// cpu_ref and CUDA refuse a description in the same words:
//   * the refusal's form, "<kind> block <index>: <reason>";
//   * every rule's reason, which each backend checks at open.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "flyx/backend_abi.h"

namespace flyx::interfaces::abi_checks {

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
// Frozen with ABI 142 (the design's 2.3-2.8 and its addendum); the commit that implements a mode in a backend checks
// its rules there with these strings, and tests/backends/cpu_ref/open_test.cpp and tests/backends/cuda/loader_test.cpp
// expect them.

// HC READ and WRITE (2.3; the weight layers' rules 5.9).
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

// The gated delta product (2.4 and the addendum's A1).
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

// DSA (2.5).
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

// Squared ReLU (2.6, 2.7): an MLP's, the experts'.
inline constexpr const char* kRelu2Limit = "RELU2's act_limit below 0 or not finite";
inline constexpr const char* kRelu2Gate = "RELU2 with a gate";
inline constexpr const char* kRelu2Weights = "RELU2 without up and down";
inline constexpr const char* kRelu2MlpStages = "RELU2 beside the ABI 91 stages or adapters";
inline constexpr const char* kRelu2Experts =
    "RELU2 experts with a gate (gate_up is their up alone), biases, SiTU parameters or adapters";

// Latent experts, the side input and the bias on the logits (2.7 and the addendum's A3, A4.4).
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

// The MTP block (2.8).
inline constexpr const char* kMtpHasSide = "has_side not 0 or 1";
inline constexpr const char* kMtpSideNorm = "has_side without its side_norm";
inline constexpr const char* kMtpSideHc = "has_side beside has_hc";
inline constexpr const char* kMtpSideReader = "has_side without an MoE that reads the side rows (routed_from_side)";
inline constexpr const char* kMtpFfn =
    "a non-HC MTP without its output norm, or whose FFN is no MLP or MoE block that norms its own input (body_only)";
inline constexpr const char* kMtpMoeNorm = "a non-HC MTP's MoE without its own norm";

// FLYX_ACT_F32 (2.2; weight_refusal's).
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

}  // namespace flyx::interfaces::abi_checks
