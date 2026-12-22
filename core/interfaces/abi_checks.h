// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The open checks of backend ABI 142's modes and fields (include/flyx/backend_abi.h: NemoChonk's wide residual, gated
// delta product, DSA indexer, squared-ReLU and latent experts, FLYX_ACT_F32), in one place for both backends, so that
// cpu_ref and CUDA refuse a description in the same words:
//   * the refusal's form, "<kind> block <index>: <reason>";
//   * the gate both backends run first at open, which names the first ABI 142 mode or field a description uses that
//     the backend does not run yet ("... is not implemented by this backend"; a block built zeroed passes it: every
//     new field's zero is the meaning the block had before ABI 142);
//   * every rule's reason (the design's 2.3-2.8), which a backend that runs a mode checks in place of the gate's line.
// Each unit's commit sets its feature in a backend's Implemented and adds that backend's rules with these strings.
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

// ---- the gate: what a backend does not run yet ------------------------------------------------------------------

inline constexpr const char* kNotImplemented = " is not implemented by this backend";

// What a backend runs of ABI 142's modes and fields; open refuses the rest (unimplemented).  Each is set, backend by
// backend, by the commit that implements it (the design's units).
struct Implemented {
  bool hc_read_write = false;          // HC READ and WRITE and their fields (U1)
  bool gated_delta_product = false;    // a GDN block's updates, q, k and v apart, decay_min, gate_first and
                                       // out_norm_heads; a state's updates (U2)
  bool dsa = false;                    // an attention block's index_mode DSA and its index_* fields (U3)
  bool act_f32 = false;                // FLYX_ACT_F32 weights (U4)
  bool router_bias_on_logits = false;  // an MoE block's router_bias_on_logits (U4)
  bool relu2 = false;                  // an MLP's FLYX_MOE_RELU2, and RELU2's act_limit there and on experts (U4)
  bool latent_moe = false;             // an MoE block's latent, latent_down, latent_up, latent_norm and
                                       // routed_from_side (U4)
  bool mtp_moe_side = false;           // an MTP block's has_side and side_norm (U5)
};

inline bool norm_set(const flyx_norm& n) { return n.w != 0 || n.pad0 != 0 || n.offset != 0.0 || n.eps != 0.0; }
inline bool vnorm_set(const flyx_vnorm& n) {
  return n.kind != 0 || n.w != 0 || n.b != 0 || n.pad0 != 0 || n.offset != 0.0 || n.eps != 0.0;
}

// The first ABI 142 mode or non-zero ABI 142 field of a block, by name; null where it has none (it means what it
// meant before ABI 142).
inline const char* hc_new_mode(const flyx_hc_block& b) {
  if (b.phase == FLYX_HC_READ) return "HC READ";
  if (b.phase == FLYX_HC_WRITE) return "HC WRITE";
  if (b.weights) return "weights";
  if (b.retain) return "retain";
  if (b.has_side) return "has_side";
  if (b.side_weights) return "side_weights";
  if (norm_set(b.side_norm)) return "side_norm";
  return nullptr;
}
inline const char* gdn_new_mode(const flyx_gdn_block& b) {
  if (b.updates < 0 || b.updates > 1) return "updates (the gated delta product)";  // 0 and 1: one step
  if (b.qkv < 0 || b.q || b.k || b.v) return "q, k and v apart";  // qkv -1: the mode; q, k, v: its fields
  if (b.decay_min != 0.0) return "decay_min";
  if (b.gate_first) return "gate_first";
  if (b.out_norm_heads) return "out_norm_heads";
  return nullptr;
}
inline const char* state_new_mode(const flyx_state& s) {
  return s.updates < 0 || s.updates > 1 ? "updates (the gated delta product)" : nullptr;
}
inline const char* attn_new_mode(const flyx_attn_block& b) {
  if (b.index_mode == FLYX_INDEX_DSA) return "index_mode DSA";
  if (b.index_mode) return "index_mode";
  if (b.index_w) return "index_w";
  if (b.index_key_bits) return "index_key_bits";
  if (vnorm_set(b.index_q_in)) return "index_q_in";
  if (vnorm_set(b.index_k_out)) return "index_k_out";
  return nullptr;
}
inline const char* mlp_new_mode(const flyx_mlp_block& b) {
  if (b.act == FLYX_MOE_RELU2) return "RELU2";
  if (b.act_limit != 0.f) return "act_limit";
  return nullptr;
}
// RELU2 experts are ABI 138's; their limit is new.
inline const char* moe_relu2_mode(const flyx_moe_block& b) {
  return b.act == FLYX_MOE_RELU2 && b.act_limit != 0.f ? "RELU2's act_limit" : nullptr;
}
inline const char* moe_latent_mode(const flyx_moe_block& b) {
  if (b.latent) return "latent";
  if (b.latent_down) return "latent_down";
  if (b.latent_up) return "latent_up";
  if (norm_set(b.latent_norm)) return "latent_norm";
  if (b.routed_from_side) return "routed_from_side";
  return nullptr;
}
inline const char* moe_logit_bias_mode(const flyx_moe_block& b) {
  return b.router_bias_on_logits ? "router_bias_on_logits" : nullptr;
}
// An MTP block's MoE without hyper-connections (2.8) is no new field: each backend's rules take it (kMtpFfn: an MLP
// or MoE block that is no body, beside an output norm; kMtpMoeNorm: an MoE with its own norm).
inline const char* mtp_new_mode(const flyx_mtp_block& t) {
  if (t.has_side) return "has_side";
  if (norm_set(t.side_norm)) return "side_norm";
  return nullptr;
}

// The refusal of the first ABI 142 mode or field the description uses that `has` leaves out (its blocks in order,
// then its states, then its weights); empty where there is none.
inline std::string unimplemented(const flyx_model_desc& d, const Implemented& has) {
  for (int i = 0; d.blocks && i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    const char* mode = nullptr;
    switch (b.kind) {
      case FLYX_BLOCK_HC: mode = has.hc_read_write ? nullptr : hc_new_mode(b.hc); break;
      case FLYX_BLOCK_GDN: mode = has.gated_delta_product ? nullptr : gdn_new_mode(b.gdn); break;
      case FLYX_BLOCK_ATTN: mode = has.dsa ? nullptr : attn_new_mode(b.attn); break;
      case FLYX_BLOCK_MLP: mode = has.relu2 ? nullptr : mlp_new_mode(b.mlp); break;
      case FLYX_BLOCK_MOE:
        if (!has.relu2) mode = moe_relu2_mode(b.moe);
        if (!mode && !has.latent_moe) mode = moe_latent_mode(b.moe);
        if (!mode && !has.router_bias_on_logits) mode = moe_logit_bias_mode(b.moe);
        break;
      case FLYX_BLOCK_MTP: mode = has.mtp_moe_side ? nullptr : mtp_new_mode(b.mtp); break;
      default: break;
    }
    if (mode) return block_refusal(b.kind, i, std::string(mode) + kNotImplemented);
  }
  for (int i = 0; d.states && i < d.n_states; ++i)
    if (const char* mode = has.gated_delta_product ? nullptr : state_new_mode(d.states[i]))
      return state_refusal(d.states[i].kind, i, std::string(mode) + kNotImplemented);
  for (int i = 0; d.weights && i < d.n_weights; ++i)
    if (!has.act_f32 && d.weights[i].activations == FLYX_ACT_F32)
      return weight_refusal(i, std::string("FLYX_ACT_F32") + kNotImplemented);
  return {};
}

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
