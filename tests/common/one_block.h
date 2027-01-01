// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Small float32 model descriptions of a block or a few, at test sizes, opened and run by both backends' tests.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "backends/common/abi_checks.h"
#include "include/flyx/backend_abi.h"
#include "ops/dtype/ref.h"

namespace flyx::test {

constexpr int kHidden = 64, kInter = 96, kHead = 32, kRank = 4;

// A model's description changed by set (or left as built), and what a backend that runs its modes says at open: the
// refusal in backends/common/abi_checks.h's words (as block_refusal, state_refusal and weight_refusal give them), ""
// where it opens.
template <class M>
struct RuleCase {
  using Model = M;
  const char* what;
  void (*set)(M&);
  std::string refusal;
};

struct OneBlock {
  std::vector<std::vector<float>> data;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  std::vector<flyx_state> states;
  flyx_block block{};
  flyx_model_desc desc{};

  int tensor(int64_t rows, int64_t cols = 0) {  // [rows, cols], or [rows] where cols is 0
    data.emplace_back(size_t(rows * (cols ? cols : 1)), 0.01f);
    flyx_tensor_view v{};
    v.name = "w";
    v.dtype = FLYX_DT_F32;
    v.ndim = cols ? 2 : 1;
    v.shape[0] = rows;
    v.shape[1] = cols;
    views.push_back(v);
    return int(views.size()) - 1;
  }

  int packed_tensor(int rows, int cols, int32_t dtype) {  // a packed adapter's [rows, cols]
    const int w = tensor(rows, cols);
    views[size_t(w)].dtype = dtype;
    return w;
  }
  int stack_tensor(int experts, int rows, int cols) {  // [experts, rows, cols]
    const int w = tensor(experts * rows, cols);
    flyx_tensor_view& v = views[size_t(w)];
    v.ndim = 3, v.shape[0] = experts, v.shape[1] = rows, v.shape[2] = cols;
    return w;
  }

  flyx_norm norm() { return flyx_norm{tensor(kHidden), 0, 0.0, 1e-6}; }
  flyx_lora adapter(int in, int out) { return flyx_lora{tensor(kRank, in), tensor(out, kRank), kRank, 0.5f, -1, -1, 0, 0}; }

  static flyx_state kv_state(bool draft = false) {
    flyx_state s{};
    s.kind = FLYX_STATE_KV;
    s.draft = draft;
    s.layers = 1;
    s.n_kv = 1;
    s.head_dim = kHead;
    return s;
  }

  flyx_block make_attn(bool own_k = true, bool own_v = true) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = b.attn;
    a.hidden = kHidden;
    a.n_heads = 2;
    a.n_kv = 1;
    a.head_dim = a.rot_dim = kHead;
    a.theta = 10000.0;
    a.norm = norm();
    a.q_norm = a.k_norm = flyx_norm{-1, 0, 0.0, 1e-6};
    a.q = tensor(2 * kHead, kHidden);
    a.k = own_k ? tensor(kHead, kHidden) : -1;
    a.v = own_v ? tensor(kHead, kHidden) : -1;
    a.o = tensor(kHidden, 2 * kHead);
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.kv = 0;
    return b;
  }

  // Every tensor made: none moves now.  Called again after more tensors (a model built on another), it points the
  // weights at the views again, keeping what was set of them, and adds the new ones.
  void done() {
    for (size_t i = 0; i < views.size(); ++i) {
      views[i].data = data[i].data();
      const flyx_tensor_view& v = views[i];
      views[i].nbytes = flyx_dtype_is_lora_packed(v.dtype)
                            ? uint64_t(v.shape[0]) * uint64_t(flyx_lora_packed_row_bytes(v.dtype, v.shape[1]))
                            : data[i].size() * sizeof(float);
    }
    for (size_t i = 0; i < weights.size(); ++i) weights[i].t = &views[i];
    for (size_t i = weights.size(); i < views.size(); ++i)
      weights.push_back(flyx_weight{&views[i], nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    desc.hidden = kHidden;
    desc.vocab = 16;
    desc.n_weights = int(weights.size());
    desc.weights = weights.data();
    desc.n_states = int(states.size());
    desc.states = states.data();
    desc.n_blocks = 1;
    desc.blocks = &block;
  }

  OneBlock() = default;
  OneBlock(const OneBlock&) = delete;  // desc points into it
  OneBlock& operator=(const OneBlock&) = delete;
};

// A zeroed block of each kind NemoChonk's fields extend (HC, GDN, attention, MLP, MoE, MTP), in one description with
// what they need (an embedding and a head, the MTP layer's attention and MLP, the K/V, GDN and ring states): what
// both backends open (tests/backends/cpu_ref/open_test.cpp; CUDA's rules in tests/backends/cuda/loader_test.cpp).
// Opened, never run.  Beside them adapters for gate, up and down that no block takes until a case gives them: an MLP's
// dense and packed ones, each linear's of its own rank and scale, and an expert stack's.
struct ExtendedKinds : OneBlock {
  enum { kEmbed, kHc, kGdn, kAttn, kMlp, kMoe, kMtpAttn, kMtpMlp, kHead, kMtp, kBlocks };
  enum { kKv, kGdnState, kMtpKv, kRing, kStates };
  static constexpr int kVocab = 16, kExperts = 4, kNk = 1, kNv = 2, kDk = 32, kDv = 32, kConv = 4;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);
  flyx_lora dense[3], packed[3], stacked[3];

  void make_adapters() {
    constexpr int32_t k4 = FLYX_DT_LORA_Q4_64, k8 = FLYX_DT_LORA_Q8_64;
    dense[0] = {tensor(3, kHidden), tensor(kInter, 3), 3, 2.0f, -1, -1, 0, 0};
    dense[1] = {tensor(8, kHidden), tensor(kInter, 8), 8, 0.5f, -1, -1, 0, 0};
    dense[2] = {tensor(5, kInter), tensor(kHidden, 5), 5, 1.5f, -1, -1, 0, 0};
    packed[0] = {packed_tensor(3, kHidden, k4), packed_tensor(3, kInter, k4), 3, 1.5f,  // 4-bit directions and an
                 packed_tensor(1, kHidden, k8), packed_tensor(1, kInter, k8), 1, 0};    // 8-bit one
    packed[1] = {packed_tensor(2, kHidden, k8), packed_tensor(2, kInter, k8), 2, 0.5f, -1, -1, 0, 0};
    packed[2] = {packed_tensor(5, kInter, k4), packed_tensor(5, kHidden, k4), 5, 1.0f, -1, -1, 0, 0};
    for (int i : {0, 1}) stacked[i] = {tensor(4, kHidden), stack_tensor(kExperts, kInter, 4), 4, 1.0f, -1, -1, 0, 0};
    stacked[2] = {stack_tensor(kExperts, 4, kInter), tensor(kHidden, 4), 4, 1.0f, -1, -1, 0, 0};
  }

  flyx_block mlp_block() {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = b.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = norm();
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    return b;
  }

  ExtendedKinds() {
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kHc].kind = FLYX_BLOCK_HC;
    blocks[kHc].hc.phase = FLYX_HC_EXPAND;
    blocks[kHc].hc.hidden = kHidden;
    blocks[kHc].hc.streams = 2;
    blocks[kGdn].kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = blocks[kGdn].gdn;
    g.hidden = kHidden, g.nk = kNk, g.nv = kNv, g.dk = kDk, g.dv = kDv, g.conv = kConv;
    const int C = 2 * kNk * kDk + kNv * kDv, V = kNv * kDv;
    g.norm = norm();
    g.out_norm = flyx_norm{tensor(kDv), 0, 0.0, 1e-6};
    g.qkv = tensor(C, kHidden), g.z = tensor(V, kHidden), g.b = tensor(kNv, kHidden), g.a = tensor(kNv, kHidden);
    g.out = tensor(kHidden, V), g.conv_w = tensor(C, kConv), g.A_log = tensor(kNv), g.dt_bias = tensor(kNv);
    g.state = kGdnState;
    blocks[kAttn] = make_attn();
    blocks[kAttn].attn.kv = kKv;
    blocks[kMlp] = mlp_block();
    blocks[kMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = blocks[kMoe].moe;
    e.hidden = kHidden;
    e.inter = kInter;
    e.n_experts = kExperts;
    e.top_k = 2;
    e.norm = norm();
    e.router = tensor(kExperts, kHidden);
    e.router_bias = e.post_conv = e.res_query = e.gate = e.up = -1;
    e.gate_b = e.up_b = e.down_b = e.router_logit_b = -1;
    e.gate_up = tensor(kExperts * 2 * kInter, kHidden);
    e.down = tensor(kExperts * kHidden, kInter);
    blocks[kMtpAttn] = make_attn();
    blocks[kMtpAttn].attn.kv = kMtpKv;
    blocks[kMtpMlp] = mlp_block();
    blocks[kHead].kind = FLYX_BLOCK_HEAD;
    blocks[kHead].head.hidden = kHidden;
    blocks[kHead].head.vocab = kVocab;
    blocks[kHead].head.norm = norm();
    blocks[kHead].head.w = tensor(kVocab, kHidden);
    blocks[kMtp].kind = FLYX_BLOCK_MTP;
    flyx_mtp_block& t = blocks[kMtp].mtp;
    t.embed = kEmbed, t.head = kHead, t.attn = kMtpAttn, t.mlp = kMtpMlp;
    t.norm_emb = norm(), t.norm_hidden = norm(), t.norm = norm();
    t.fc = tensor(kHidden, 2 * kHidden);
    t.ring = kRing;
    t.hc_attn = t.hc_ffn = t.hc_head = -1;
    states.resize(kStates);
    states[kKv] = kv_state();
    states[kGdnState].kind = FLYX_STATE_GDN;
    states[kGdnState].layers = 1;
    states[kGdnState].nk = kNk, states[kGdnState].nv = kNv, states[kGdnState].dk = kDk, states[kGdnState].dv = kDv;
    states[kGdnState].conv = kConv;
    states[kMtpKv] = kv_state(/*draft=*/true);
    states[kRing].kind = FLYX_STATE_RING;
    states[kRing].width = kHidden;
    make_adapters();
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
};

// An MTP layer's MoE without hyper-connections and its side rows (backend_abi.h flyx_mtp_block) on
// ExtendedKinds: what opens, and each rule broken alone.
inline const std::vector<RuleCase<ExtendedKinds>>& mtp_cases() {
  namespace rules = flyx::backends::abi_checks;
  using M = ExtendedKinds;
  static constexpr auto over_moe = [](M& m) { m.blocks[M::kMtp].mtp.mlp = M::kMoe; };
  // its MoE routed from side_norm of the layer's rows after fc (any norm's weight: the output norm's)
  static constexpr auto side_rows = [](M& m) {
    over_moe(m);
    m.blocks[M::kMoe].moe.routed_from_side = 1;
    flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
    t.has_side = 1;
    t.side_norm = t.norm;
  };
  const auto mtp = [](const char* reason) { return rules::block_refusal(FLYX_BLOCK_MTP, M::kMtp, reason); };
  static const std::vector<RuleCase<M>> cases = {
      {"an MTP layer over an MoE without hyper-connections", over_moe, ""},
      {"an MTP layer whose MoE routes from its side rows", side_rows, ""},
      {"an MTP layer's MLP as a body (body_only)", [](M& m) { m.blocks[M::kMtpMlp].mlp.body_only = 1; },
       mtp(rules::kMtpFfn)},
      {"an MTP layer's MoE as a body (body_only)",
       [](M& m) {
         over_moe(m);
         m.blocks[M::kMoe].moe.body_only = 1;
       },
       mtp(rules::kMtpFfn)},
      {"an MTP layer without hyper-connections or its output norm", [](M& m) { m.blocks[M::kMtp].mtp.norm.w = -1; },
       mtp(rules::kMtpFfn)},
      {"an MTP layer's MoE without its own norm",
       [](M& m) {
         over_moe(m);
         m.blocks[M::kMoe].moe.norm.w = -1;
       },
       mtp(rules::kMtpMoeNorm)},
      {"an MTP layer's has_side 2",
       [](M& m) {
         side_rows(m);
         m.blocks[M::kMtp].mtp.has_side = 2;
       },
       mtp(rules::kMtpHasSide)},
      {"an MTP layer's side rows without their norm",
       [](M& m) {
         side_rows(m);
         m.blocks[M::kMtp].mtp.side_norm.w = -1;
       },
       mtp(rules::kMtpSideNorm)},
      {"an MTP layer's side rows beside hyper-connections",
       [](M& m) {
         side_rows(m);
         m.blocks[M::kMtp].mtp.has_hc = 1;
       },
       mtp(rules::kMtpSideHc)},
      {"an MTP layer's side rows over an MLP",
       [](M& m) {
         flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
         t.has_side = 1;
         t.side_norm = t.norm;
       },
       mtp(rules::kMtpSideReader)},
      {"an MTP layer's side rows that its MoE does not route from",
       [](M& m) {
         side_rows(m);
         m.blocks[M::kMoe].moe.routed_from_side = 0;
       },
       mtp(rules::kMtpSideReader)},
      {"an MTP layer's MoE routed from side rows the layer does not write",
       [](M& m) {
         side_rows(m);
         m.blocks[M::kMtp].mtp.has_side = 0;
       },
       rules::block_refusal(FLYX_BLOCK_MOE, M::kMoe, rules::kRoutedFromSide)},
  };
  return cases;
}

// The parts of a block that exclude or need one another, and the blocks and states it names
// (backends/common/description_rules.h), each rule broken alone on ExtendedKinds.
inline const std::vector<RuleCase<ExtendedKinds>>& parts_cases() {
  using M = ExtendedKinds;
  const auto at = [](int block, const char* reason) {
    return flyx::backends::abi_checks::block_refusal(M().blocks[size_t(block)].kind, block, reason);
  };
  const auto assists = [](const char* reason) {
    return flyx::backends::abi_checks::block_refusal(FLYX_BLOCK_KV_SHARED_MTP, M::kMtp, reason);
  };
  const auto eagle = [](const char* reason) {
    return flyx::backends::abi_checks::block_refusal(FLYX_BLOCK_EAGLE4, M::kMtp, reason);
  };
  // the MLP's adapters, or its experts'
  static constexpr auto adapt = [](M& m, const flyx_lora (&of)[3]) -> flyx_lora* {
    flyx_lora* const lora = &of == &m.stacked ? m.blocks[M::kMoe].moe.lora : m.blocks[M::kMlp].mlp.lora;
    std::copy_n(of, 3, lora);
    return lora;
  };
  const char* const dense_shape = "an adapter that is not bf16, f16 or f32 [rank, in] and [out, rank] of its linear";
  const char* const packed_shape =
      "a packed adapter that is not [rank, in] and [rank, out] of its linear, of one type";
  // the MTP layer's place taken by another drafter's block
  static constexpr auto drafter = [](M& m, int kind) -> flyx_block& {
    flyx_block& b = m.blocks[M::kMtp];
    b = flyx_block{};
    b.kind = kind;
    return b;
  };
  static constexpr auto assistant = [](M& m) -> flyx_kv_shared_mtp_block& {  // over the MTP layer's blocks
    flyx_kv_shared_mtp_block& g = drafter(m, FLYX_BLOCK_KV_SHARED_MTP).kv_shared_mtp;
    g.hidden = g.target_hidden = kHidden, g.vocab = M::kVocab;
    g.embed = M::kEmbed, g.head = g.target_head = M::kHead;
    g.first_layer = M::kMtpAttn, g.layers = 1, g.ring = M::kRing, g.centroids = -1;
    flyx_attn_block& a = m.blocks[M::kMtpAttn].attn;
    a.kv_shared = a.has_post_norm = 1, a.k = a.v = -1, a.post_norm = a.norm;
    return g;
  };
  static constexpr auto eagle4 = [](M& m) -> flyx_eagle4_block& {
    flyx_eagle4_block& e = drafter(m, FLYX_BLOCK_EAGLE4).eagle4;
    e.hidden = e.target_hidden = kHidden, e.n_taps = 1, e.vocab = M::kVocab, e.cand_rank = 8, e.n_cands = 4;
    e.ring = M::kRing;
    return e;
  };
  static const std::vector<RuleCase<M>> cases = {
      // attention
      {"an output gate of its own without a weight",
       [](M& m) {
         m.blocks[M::kAttn].attn.gate = FLYX_GATE_SEPARATE;
         m.blocks[M::kAttn].attn.gate_w = -1;
       },
       at(M::kAttn, "a separate output gate without its weight")},
      {"a weightless v norm without k's norm", [](M& m) { m.blocks[M::kAttn].attn.v_norm = 1; },
       at(M::kAttn, "a weightless v norm without k's norm (its eps)")},
      {"v from k's projection beside a v weight", [](M& m) { m.blocks[M::kAttn].attn.v_from_k = 1; },
       at(M::kAttn, "v from k's projection beside a v weight, bias or adapter, or an adapter on k")},
      {"another block's K/V beside a k of its own", [](M& m) { m.blocks[M::kAttn].attn.kv_shared = 1; },
       at(M::kAttn, "another block's K/V beside a k or v of its own, biases, an output gate, sinks or adapters")},
      {"an adapter on q and its gate in no layout",
       [](M& m) {
         flyx_attn_block& a = m.blocks[M::kAttn].attn;
         a.gate = FLYX_GATE_AFTER_Q;
         a.lora[FLYX_LIN_Q] = m.dense[0];
       },
       at(M::kAttn, "an adapter on a gated attention's q whose gate rows' layout it does not say")},
      {"a rotary of no kind", [](M& m) { m.blocks[M::kAttn].attn.rope_kind = 9; },
       at(M::kAttn, "an unknown rotary kind")},
      {"YaRN from no context", [](M& m) { m.blocks[M::kAttn].attn.yarn.factor = 2.0; },
       at(M::kAttn, "invalid YaRN rotary scaling parameters")},
      {"proportional rotary of no dims",
       [](M& m) {
         m.blocks[M::kAttn].attn.rope_kind = FLYX_ROPE_PROPORTIONAL;
         m.blocks[M::kAttn].attn.rot_dim = 0;
       },
       at(M::kAttn, "proportional or interleaved rotary over dims other than an even number of the head's, with 3D "
                    "sections or with YaRN")},
      {"interleaved rotary of the whole head (rot_dim 0)",
       [](M& m) {
         m.blocks[M::kAttn].attn.rope_kind = FLYX_ROPE_INTERLEAVED;
         m.blocks[M::kAttn].attn.rot_dim = 0;
       },
       ""},
      // MLPs
      {"an MLP of an MoE's activation", [](M& m) { m.blocks[M::kMlp].mlp.act = FLYX_MOE_SITU; },
       at(M::kMlp, "an activation not SwiGLU, GELU (tanh) or RELU2")},
      {"a GELU body",
       [](M& m) {
         m.blocks[M::kMlp].mlp.act = FLYX_MOE_GELU_TANH;
         m.blocks[M::kMlp].mlp.body_only = 1;
       },
       at(M::kMlp, "an MLP body (body_only) of another activation, a post-norm or an out scale")},
      {"a body with a norm after down",
       [](M& m) {
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.body_only = f.has_post_norm = 1, f.post_norm = f.norm;
       },
       at(M::kMlp, "an MLP body (body_only) of another activation, a post-norm or an out scale")},
      {"a per-layer stage of no per-layer input",
       [](M& m) {
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.has_per_layer = f.has_post_norm = 1, f.post_norm = f.per_layer_norm = f.norm, f.per_layer_input = M::kEmbed;
       },
       at(M::kMlp, "a per-layer stage without a per-layer input block's slice of its width")},
      // experts
      {"SiTU experts without its beta", [](M& m) { m.blocks[M::kMoe].moe.act = FLYX_MOE_SITU; },
       at(M::kMoe, "an activation out of range, or without its parameter")},
      {"experts with gate and up fused and apart",
       [](M& m) { m.blocks[M::kMoe].moe.gate = m.blocks[M::kMoe].moe.up = m.blocks[M::kMoe].moe.gate_up; },
       at(M::kMoe, "its gate and up neither fused nor apart, or both")},
      {"a weightless router norm with an offset",
       [](M& m) {
         m.blocks[M::kMoe].moe.has_router_norm = 1;
         m.blocks[M::kMoe].moe.router_norm = flyx_norm{-1, 0, 1.0, 1e-6};
         m.blocks[M::kMoe].moe.router_in = -1;
       },
       at(M::kMoe, "a weightless router norm with an offset")},
      // the gated delta net
      {"a recurrence of no kind", [](M& m) { m.blocks[M::kGdn].gdn.rule = 7; }, at(M::kGdn, "a rule out of range")},
      {"a state of other heads", [](M& m) { m.states[M::kGdnState].nv = 1; },
       at(M::kGdn, "no state of its rule, shape and head order")},
      {"a gated delta net on a K/V cache", [](M& m) { m.blocks[M::kGdn].gdn.state = M::kKv; },
       at(M::kGdn, "no state of its rule, shape and head order")},
      {"adapters in no head order", [](M& m) { m.blocks[M::kGdn].gdn.lora_head_order = 5; },
       at(M::kGdn, "adapters in an unknown head order")},
      {"Mamba-2 with a gated delta net's parts",
       [](M& m) { m.blocks[M::kGdn].gdn.rule = m.states[M::kGdnState].gdn_rule = FLYX_GDN_RULE_SSM; },
       at(M::kGdn, "a Mamba-2 block with a gated delta net's parts, or without its own")},
      // adapters
      {"dense adapters, each of its own rank and scale", [](M& m) { adapt(m, m.dense); }, ""},
      {"an adapter on up alone", [](M& m) { m.blocks[M::kMlp].mlp.lora[1] = m.dense[1]; }, ""},
      {"packed adapters of 4 bits, of 8 and of both", [](M& m) { adapt(m, m.packed); }, ""},
      {"an expert stack's adapters", [](M& m) { adapt(m, m.stacked); }, ""},
      {"an adapter of rank -1", [](M& m) { adapt(m, m.dense)[2].rank = -1; },
       at(M::kMlp, "an adapter of a negative rank")},
      {"an adapter of rank8 -1", [](M& m) { adapt(m, m.packed)[2].rank8 = -1; },
       at(M::kMlp, "an adapter of a negative rank")},
      {"8-bit directions beside none", [](M& m) { adapt(m, m.packed)[0].rank = 0; },
       at(M::kMlp, "an adapter's rank8 without a, b and rank (8-bit directions alone go there)")},
      {"an adapter of scale NaN",
       [](M& m) { adapt(m, m.dense)[1].scale = std::numeric_limits<float>::quiet_NaN(); },
       at(M::kMlp, "an adapter's scale is not finite")},
      {"a packed adapter of an infinite scale",
       [](M& m) { adapt(m, m.packed)[1].scale = std::numeric_limits<float>::infinity(); },
       at(M::kMlp, "an adapter's scale is not finite")},
      {"an adapter without its b", [](M& m) { adapt(m, m.dense)[0].b = -1; },
       at(M::kMlp, "an adapter without its weights")},
      {"an adapter past the weights", [](M& m) { adapt(m, m.dense)[0].a = m.desc.n_weights; },
       at(M::kMlp, "an adapter without its weights")},
      {"a dense adapter beside packed ones", [](M& m) { adapt(m, m.packed)[1] = m.dense[1]; },
       at(M::kMlp, "dense adapters beside packed ones")},
      {"a dense adapter with a rank8", [](M& m) { adapt(m, m.dense)[0].rank8 = 1; },
       at(M::kMlp, "an adapter's rank8 beside dense weights")},
      {"an adapter of integers", [](M& m) { m.views[size_t(adapt(m, m.dense)[0].b)].dtype = FLYX_DT_I32; },
       at(M::kMlp, dense_shape)},
      {"an adapter of another rank than its weights'", [](M& m) { adapt(m, m.dense)[1].rank = 4; },
       at(M::kMlp, dense_shape)},
      {"down's adapter on up", [](M& m) { adapt(m, m.dense)[1] = m.dense[2]; }, at(M::kMlp, dense_shape)},
      {"a packed adapter's b as a dense one's",
       [](M& m) {
         flyx_tensor_view& b = m.views[size_t(adapt(m, m.packed)[2].b)];
         std::swap(b.shape[0], b.shape[1]);
       },
       at(M::kMlp, packed_shape)},
      {"a packed adapter of fewer bytes", [](M& m) { m.views[size_t(adapt(m, m.packed)[2].a)].nbytes -= 1; },
       at(M::kMlp, packed_shape)},
      {"a packed adapter of two types", [](M& m) { adapt(m, m.packed)[1].a = m.packed[0].a; },
       at(M::kMlp, packed_shape)},
      {"8-bit directions beside 8-bit ones",
       [](M& m) {
         flyx_lora& up = adapt(m, m.packed)[1];
         up.a8 = m.packed[0].a8, up.b8 = m.packed[0].b8, up.rank8 = 1;
       },
       at(M::kMlp, "an adapter's rank8 beside 8-bit directions in a, b and rank")},
      {"8-bit directions of another rank", [](M& m) { adapt(m, m.packed)[0].rank8 = 2; },
       at(M::kMlp, "an adapter's 8-bit directions that are not [rank8, in] and [rank8, out] of its linear")},
      {"8-bit directions without weights", [](M& m) { adapt(m, m.packed)[0].b8 = -1; },
       at(M::kMlp, "an adapter's 8-bit directions that are not [rank8, in] and [rank8, out] of its linear")},
      {"an expert stack's gate adapter of one b", [](M& m) { adapt(m, m.stacked)[0].b = m.dense[0].b; },
       at(M::kMoe, "an expert stack's adapter that is not bf16, f16 or f32 [rank, in] and [experts, out, rank]")},
      {"an expert stack's down adapter of one a", [](M& m) { adapt(m, m.stacked)[2].a = m.dense[2].a; },
       at(M::kMoe, "an expert stack's adapter that is not bf16, f16 or f32 [experts, rank, in] and [out, rank]")},
      {"packed adapters on an expert stack",
       [](M& m) { std::copy_n(m.packed, 3, m.blocks[M::kMoe].moe.lora); },
       at(M::kMoe, "a packed adapter on a stack of experts")},
      // drafters
      {"an MTP layer without a head", [](M& m) { m.blocks[M::kMtp].mtp.head = M::kEmbed; },
       at(M::kMtp, "no embedding, head, attention, or MLP or MoE block where it names one")},
      {"an MTP layer with an adapter", [](M& m) { m.blocks[M::kMtpMlp].mlp.lora[0] = m.dense[0]; },
       at(M::kMtp, "adapters on a drafter's blocks")},
      {"an MTP layer with hyper-connections of no blocks", [](M& m) { m.blocks[M::kMtp].mtp.has_hc = 1; },
       at(M::kMtp, "hyper-connections without their HC blocks")},
      {"an MTP layer wrapped by an EXPAND",
       [](M& m) {
         flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
         t.has_hc = 1, t.hc_attn = t.hc_ffn = t.hc_head = M::kHc;
       },
       at(M::kMtp, "HC blocks not two of MIX and one of COLLAPSE, of one number of streams and the target's width")},
      {"an MTP layer on a narrower ring", [](M& m) { m.states[M::kRing].width = kHidden / 2; },
       at(M::kMtp, "no ring of the target's rows, streams times its width")},
      {"an assistant on the target's K/V", [](M& m) { assistant(m); }, ""},
      {"an assistant of no head", [](M& m) { assistant(m).head = -1; },
       assists("no embedding or head block where it names one")},
      {"an assistant wider than its head", [](M& m) { assistant(m).hidden = 2 * kHidden; },
       assists("widths not its head's and its target's")},
      {"an assistant's layers past the blocks", [](M& m) { assistant(m).layers = 9; },
       assists("no layers, or layers past the blocks")},
      {"an assistant's layer on K/V of its own",
       [](M& m) {
         assistant(m);
         m.blocks[M::kMtpAttn] = m.blocks[M::kAttn];
       },
       assists("a layer of another width, or one with K/V of its own")},
      {"an assistant's layer without its norm after o",
       [](M& m) {
         assistant(m);
         m.blocks[M::kMtpAttn].attn.has_post_norm = 0;
       },
       assists("a layer with what its draft steps do not run (biases, 3D rotary, an indexer, adapters, a per-layer "
               "stage), or without its norm after o")},
      {"an assistant on a narrower ring",
       [](M& m) {
         assistant(m);
         m.states[M::kRing].width = kHidden / 2;
       },
       assists("no ring of its target's width")},
      {"an assistant's clusters that leave tokens over",
       [](M& m) {
         flyx_kv_shared_mtp_block& g = assistant(m);
         g.centroids = g.token_order = 0, g.n_centroids = 3, g.top_k = 1;
       },
       assists("clusters that do not split its vocabulary")},
      {"EAGLE-4 of nine taps", [](M& m) { eagle4(m).n_taps = 9; },
       eagle("its taps not 1 to 8 of its own width, the target's")},
      {"EAGLE-4 with more candidates than tokens", [](M& m) { eagle4(m).n_cands = M::kVocab + 1; },
       eagle("a window, a vocabulary or candidates out of range")},
      {"EAGLE-4 without its ring", [](M& m) { eagle4(m).ring = M::kKv; }, eagle("no ring of its width")},
      {"a second hidden ring",
       [](M& m) {
         m.states.push_back(m.states[M::kRing]);
         m.desc.states = m.states.data();
         m.desc.n_states = int(m.states.size());
       },
       "state 4: a second hidden ring"},
  };
  return cases;
}

// Two rules broken together on ExtendedKinds, refused for the first in the order both backends check them: the
// weights' (FLYX_ACT_F32's) before the blocks', the blocks' in block order (an attention block's DSA rules among
// them), the MTP layers' last; within a squared-ReLU block, the limit, the gate, up and down, then the stages beside,
// all before its bias on the logits.  And DSA on ExtendedKinds' attention alone, refused, the cases' baseline.
inline const std::vector<RuleCase<ExtendedKinds>>& rule_order_cases() {
  namespace rules = flyx::backends::abi_checks;
  using M = ExtendedKinds;
  // FLYX_ACT_F32 on the MoE's router (F32 [experts, hidden]) as a file of F16 would give it
  static constexpr auto act_f32_f16 = [](M& m) {
    const int router = m.blocks[M::kMoe].moe.router;
    m.views[size_t(router)].dtype = FLYX_DT_F16;
    m.weights[size_t(router)].activations = FLYX_ACT_F32;
  };
  // the bias on the logits without its bias
  static constexpr auto on_logits_unbiased = [](M& m) {
    flyx_moe_block& e = m.blocks[M::kMoe].moe;
    e.router_bias_on_logits = 1;
    e.router_bias = -1, e.gating = 1, e.router_logit_b = -1;
  };
  // a squared-ReLU MLP (no gate) and squared-ReLU experts (gate_up their up alone) of a limit
  static constexpr auto relu2_mlp = [](M& m, float limit) {
    flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
    f.act = FLYX_MOE_RELU2, f.act_limit = limit, f.gate = -1;
  };
  static constexpr auto relu2_moe = [](M& m, float limit) {
    flyx_moe_block& e = m.blocks[M::kMoe].moe;
    e.act = FLYX_MOE_RELU2, e.act_limit = limit;
  };
  // DSA on the target's attention or the MTP layer's, without the indexer it reads
  static constexpr auto dsa = [](M& m, int block) { m.blocks[size_t(block)].attn.index_mode = FLYX_INDEX_DSA; };
  const std::string f32_dtype = rules::weight_refusal(M().blocks[M::kMoe].moe.router, rules::kActF32Dtype);
  const std::string mlp_limit = rules::block_refusal(FLYX_BLOCK_MLP, M::kMlp, rules::kRelu2Limit);
  const std::string moe_limit = rules::block_refusal(FLYX_BLOCK_MOE, M::kMoe, rules::kRelu2Limit);
  const std::string dsa_indexer = rules::block_refusal(FLYX_BLOCK_ATTN, M::kAttn, rules::kDsaIndexer);
  static const std::vector<RuleCase<M>> cases = {
      {"DSA without its indexer", [](M& m) { dsa(m, M::kAttn); }, dsa_indexer},
      {"FLYX_ACT_F32 on an F16 weight beside the bias on the logits without a bias: the weights' rule first",
       [](M& m) {
         act_f32_f16(m);
         on_logits_unbiased(m);
       },
       f32_dtype},
      {"DSA without its indexer beside FLYX_ACT_F32 on an F16 weight: the weights' rule first",
       [](M& m) {
         dsa(m, M::kAttn);
         act_f32_f16(m);
       },
       f32_dtype},
      {"FLYX_ACT_F32 on an F16 weight beside a squared-ReLU MLP of a limit below 0: the weights' rule first",
       [](M& m) {
         act_f32_f16(m);
         relu2_mlp(m, -16.f);
       },
       f32_dtype},
      {"DSA without its indexer before squared-ReLU experts of a limit below 0: the attention's rule first",
       [](M& m) {
         dsa(m, M::kAttn);
         relu2_moe(m, -16.f);
       },
       dsa_indexer},
      {"the MTP layer's DSA without its indexer after a squared-ReLU MLP of a limit below 0: the MLP's rule first",
       [](M& m) {
         dsa(m, M::kMtpAttn);
         relu2_mlp(m, -16.f);
       },
       mlp_limit},
      {"a squared-ReLU MLP and squared-ReLU experts, both of a limit below 0: the MLP's block first",
       [](M& m) {
         relu2_mlp(m, -16.f);
         relu2_moe(m, -16.f);
       },
       mlp_limit},
      {"a squared-ReLU MLP of a limit below 0, with a gate: the limit first",
       [](M& m) {
         relu2_mlp(m, -16.f);
         m.blocks[M::kMlp].mlp.gate = m.blocks[M::kMlp].mlp.up;
       },
       mlp_limit},
      {"a squared-ReLU MLP with a gate, without up: the gate first",
       [](M& m) {
         relu2_mlp(m, 16.f);
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.gate = f.down, f.up = -1;
       },
       rules::block_refusal(FLYX_BLOCK_MLP, M::kMlp, rules::kRelu2Gate)},
      {"squared-ReLU experts of a limit below 0 beside the bias on the logits without a bias: the limit first",
       [](M& m) {
         relu2_moe(m, -16.f);
         on_logits_unbiased(m);
       },
       moe_limit},
      {"an MTP layer's side rows without a norm, before squared-ReLU experts of a limit below 0: the experts' block "
       "first, then the MTP layers'",
       [](M& m) {
         relu2_moe(m, -16.f);
         flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
         t.has_side = 1, t.side_norm.w = -1;
       },
       moe_limit},
  };
  return cases;
}

// A wide residual of HC READ and WRITE in the order NemoChonk's description has it: the embedding, EXPAND to
// three streams, then for each of two plain SwiGLU MLP bodies its READ (normed: plain, then zero-centred), the body
// and its WRITE (a float32 retention, then a bf16 one), and the head's READ (no norm) before the head.  The reference
// opens it (open_test.cpp) and runs it (wide_residual_test.cpp).
struct WideResidual : OneBlock {
  enum { kEmbed, kExpand, kRead1, kBody1, kWrite1, kRead2, kBody2, kWrite2, kReadHead, kHead, kBlocks };
  static constexpr int kVocab = 16, kStreams = 3;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);
  std::vector<uint16_t> retain16;  // kWrite2's retention as bf16 (retention_bf16)

  flyx_block hc(int phase) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_HC;
    flyx_hc_block& h = b.hc;
    h.phase = phase;
    h.hidden = kHidden;
    h.streams = kStreams;
    h.norm = h.side_norm = flyx_norm{-1, 0, 0.0, 0.0};
    h.weights = h.retain = h.side_weights = -1;
    return b;
  }
  flyx_block read(bool normed) {
    flyx_block b = hc(FLYX_HC_READ);
    b.hc.weights = tensor(kStreams);
    if (normed) b.hc.norm = norm();
    return b;
  }
  flyx_block write() {
    flyx_block b = hc(FLYX_HC_WRITE);
    b.hc.weights = tensor(kStreams);
    b.hc.retain = tensor(kStreams, kStreams);
    return b;
  }
  flyx_block body() {  // its input is the READ's, its output what the WRITE adds: no norm, no residual add
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = b.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = flyx_norm{-1, 0, 0.0, 0.0};
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.body_only = 1;
    return b;
  }

  // Holds kWrite2's retention as bf16, each float32 value rounded to the nearest (ties to even); a test that sets the
  // values calls it again.
  void retention_bf16() {
    const int w = blocks[kWrite2].hc.retain;
    const std::vector<float>& f = data[size_t(w)];
    retain16.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) retain16[i] = flyx::ops::bf16_bits(f[i]);
    flyx_tensor_view& v = views[size_t(w)];
    v.dtype = FLYX_DT_BF16;
    v.data = retain16.data();
    v.nbytes = retain16.size() * sizeof(uint16_t);
  }

  WideResidual() {
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kExpand] = hc(FLYX_HC_EXPAND);
    blocks[kRead1] = read(true);
    blocks[kBody1] = body();
    blocks[kWrite1] = write();
    blocks[kRead2] = read(true);
    blocks[kRead2].hc.norm.offset = 1.0;
    blocks[kBody2] = body();
    blocks[kWrite2] = write();
    blocks[kReadHead] = read(false);
    blocks[kHead].kind = FLYX_BLOCK_HEAD;
    blocks[kHead].head.hidden = kHidden;
    blocks[kHead].head.vocab = kVocab;
    blocks[kHead].head.norm = norm();
    blocks[kHead].head.w = tensor(kVocab, kHidden);
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
    retention_bf16();
  }
};

// One rule of HC READ and WRITE (backend_abi.h flyx_hc_block) broken alone on WideResidual; "" where the rules leave
// the change alone (a field its phase never reads) and the backend opens the model.
inline const std::vector<RuleCase<WideResidual>>& hc_rule_cases() {
  using M = WideResidual;
  static const std::vector<RuleCase<M>> cases = {
      {"a READ in the EXPAND's place", [](M& m) { m.blocks[M::kExpand] = m.blocks[M::kRead1]; },
       "hc block 1: the target's first HC block is not EXPAND"},
      {"a READ of 4 streams after an EXPAND of 3", [](M& m) { m.blocks[M::kRead2].hc.streams = 4; },
       "hc block 5: HC blocks of one target with different streams"},
      {"a MIX among READs and WRITEs", [](M& m) { m.blocks[M::kRead2].hc.phase = FLYX_HC_MIX; },
       "hc block 5: HC READ/WRITE beside MIX/SCATTER"},
      {"a SCATTER among READs and WRITEs", [](M& m) { m.blocks[M::kWrite2].hc.phase = FLYX_HC_SCATTER; },
       "hc block 7: HC READ/WRITE beside MIX/SCATTER"},
      {"a READ without its weights", [](M& m) { m.blocks[M::kRead1].hc.weights = -1; },
       "hc block 2: HC READ without its weights"},
      {"a READ's weights past the description's", [](M& m) { m.blocks[M::kRead1].hc.weights = m.desc.n_weights; },
       "hc block 2: HC READ without its weights"},
      {"a READ's has_side 2", [](M& m) { m.blocks[M::kRead1].hc.has_side = 2; },
       "hc block 2: HC READ's has_side not 0 or 1"},
      {"a side read without its weights",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.has_side = 1;
         h.side_norm = h.norm;
       },
       "hc block 2: HC READ's side read without its side_weights or side_norm"},
      {"a side read without its norm",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.has_side = 1;
         h.side_weights = h.weights;
       },
       "hc block 2: HC READ's side read without its side_weights or side_norm"},
      {"a READ's weights [streams, streams]",
       [](M& m) { m.blocks[M::kRead1].hc.weights = m.blocks[M::kWrite1].hc.retain; },
       "hc block 2: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a READ's weights [hidden]", [](M& m) { m.blocks[M::kRead1].hc.weights = m.blocks[M::kRead1].hc.norm.w; },
       "hc block 2: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a READ's weights in F16",
       [](M& m) { m.views[size_t(m.blocks[M::kRead1].hc.weights)].dtype = FLYX_DT_F16; },
       "hc block 2: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a side read's weights [hidden]",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.has_side = 1;
         h.side_weights = h.norm.w;
         h.side_norm = h.norm;
       },
       "hc block 2: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a WRITE without its weights", [](M& m) { m.blocks[M::kWrite1].hc.weights = -1; },
       "hc block 4: HC WRITE without its weights or retain"},
      {"a WRITE without its retention", [](M& m) { m.blocks[M::kWrite1].hc.retain = -1; },
       "hc block 4: HC WRITE without its weights or retain"},
      {"a WRITE's weights [streams, streams]",
       [](M& m) { m.blocks[M::kWrite1].hc.weights = m.blocks[M::kWrite1].hc.retain; },
       "hc block 4: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a WRITE's retention [streams]", [](M& m) { m.blocks[M::kWrite1].hc.retain = m.blocks[M::kWrite1].hc.weights; },
       "hc block 4: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a WRITE's retention in F16",
       [](M& m) { m.views[size_t(m.blocks[M::kWrite1].hc.retain)].dtype = FLYX_DT_F16; },
       "hc block 4: HC READ/WRITE weights not [streams] F32, or a retention not [streams, streams] F32 or BF16"},
      {"a WRITE right after a WRITE, not its body", [](M& m) { m.blocks[M::kRead2] = m.blocks[M::kWrite1]; },
       "hc block 5: HC WRITE not right after its mixer or FFN"},
      {"a side read that no MoE of its layer reads",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.has_side = 1;
         h.side_weights = h.weights;
         h.side_norm = h.norm;
       },
       "hc block 2: HC READ's side rows not read, within its weight layer, by exactly one MoE with routed_from_side "
       "(no other side writer between them)"},
      {"a READ's and a WRITE's fields on the EXPAND, which reads none",
       [](M& m) {
         flyx_hc_block& e = m.blocks[M::kExpand].hc;
         const flyx_hc_block& r = m.blocks[M::kRead1].hc;
         e.weights = e.side_weights = r.weights;
         e.retain = m.blocks[M::kWrite1].hc.retain;
         e.has_side = 1;
         e.side_norm = r.norm;
       },
       ""},
      {"side fields on a READ without has_side, which reads neither",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.side_weights = h.weights;
         h.side_norm = h.norm;
       },
       ""},
      {"a READ's rank, down, up and inject, which it never reads",
       [](M& m) {
         flyx_hc_block& h = m.blocks[M::kRead1].hc;
         h.rank = 4;
         h.down = h.up = h.inject = 0;
       },
       ""},
      {"a WRITE's norm, which it never reads", [](M& m) { m.blocks[M::kWrite1].hc.norm = m.blocks[M::kRead1].hc.norm; },
       ""},
      // beside READ and WRITE, a block that reads what the dynamic hyper-connections keep per row
      {"a COLLAPSE before the head among READs and WRITEs",
       [](M& m) { m.blocks[M::kReadHead].hc.phase = FLYX_HC_COLLAPSE; },
       "hc block 8: an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a "
       "drafter's included)"},
      {"a PLE block in a READ's place among READs and WRITEs",
       [](M& m) {
         m.blocks[M::kRead2] = flyx_block{};
         m.blocks[M::kRead2].kind = FLYX_BLOCK_PLE;
       },
       "block 5: an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a "
       "drafter's included)"},
      {"an MTP layer with hyper-connections in a READ's place",
       [](M& m) {
         flyx_block& b = m.blocks[M::kRead2];
         b = flyx_block{};
         b.kind = FLYX_BLOCK_MTP;
         b.mtp.has_hc = 1;
         b.mtp.embed = b.mtp.head = b.mtp.attn = b.mtp.mlp = b.mtp.hc_attn = b.mtp.hc_ffn = b.mtp.hc_head = -1;
       },
       "mtp block 5: an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a "
       "drafter's included)"},
      // a drafter's blocks, which the target's rules (kHcFamilies among them) leave out: its MIX beside the target's
      // READ and WRITE, and its READ and WRITE (an MTP layer's attention and MLP here) beside a target of MIXes alone
      {"an MTP layer's MIX beside the target's READs and WRITEs",
       [](M& m) {
         m.blocks.push_back(m.hc(FLYX_HC_MIX));
         flyx_block t{};
         t.kind = FLYX_BLOCK_MTP;
         t.mtp.has_hc = 1;
         t.mtp.embed = t.mtp.head = t.mtp.attn = t.mtp.mlp = -1;
         t.mtp.hc_attn = t.mtp.hc_ffn = t.mtp.hc_head = M::kBlocks;
         m.blocks.push_back(t);
         m.desc.blocks = m.blocks.data();
         m.desc.n_blocks = int(m.blocks.size());
       },
       "hc block 10: an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a "
       "drafter's included)"},
      {"a drafter's READ and WRITE beside a target of MIXes",
       [](M& m) {
         m.blocks[M::kRead2] = m.hc(FLYX_HC_MIX);
         m.blocks[M::kWrite2] = m.hc(FLYX_HC_MIX);
         m.blocks[M::kReadHead] = m.hc(FLYX_HC_COLLAPSE);
         flyx_block t{};
         t.kind = FLYX_BLOCK_MTP;
         t.mtp.embed = t.mtp.head = t.mtp.hc_attn = t.mtp.hc_ffn = t.mtp.hc_head = -1;
         t.mtp.attn = M::kRead1;
         t.mtp.mlp = M::kWrite1;
         m.blocks.push_back(t);
         m.desc.blocks = m.blocks.data();
         m.desc.n_blocks = int(m.blocks.size());
       },
       "hc block 5: an HC MIX, SCATTER or COLLAPSE, an MTP layer's has_hc or a PLE block beside HC READ/WRITE (a "
       "drafter's included)"},
  };
  return cases;
}

// Two gated delta product blocks, each on a GDN state of its own: NemoChonk's mixer in small (updates u, two
// key and two value heads of 32 over 64, q, k and v apart, the decay floor -20, the gate before a norm per value head),
// with an adapter's weights made for the adapters' case.  What both backends open (updates 0, 1 or 3), and the model
// each rule's case breaks (gdp_rule_cases).  Opened, never run.
struct GatedDeltaProduct : OneBlock {
  static constexpr int kHeads = 2, kDk = 32, kDv = 32, kConv = 4;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(2);
  flyx_lora z_adapter{};

  explicit GatedDeltaProduct(int updates = 3) {
    const int u = updates > 1 ? updates : 1, K = kHeads * kDk, V = kHeads * kDv;
    flyx_block b{};
    b.kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = b.gdn;
    g.hidden = kHidden, g.nk = g.nv = kHeads, g.dk = kDk, g.dv = kDv, g.conv = kConv;
    g.norm = norm();
    g.out_norm = flyx_norm{tensor(V), 0, 0.0, 1e-6};
    g.qkv = -1;
    g.q = tensor(K, kHidden), g.k = tensor(u * K, kHidden), g.v = tensor(u * V, kHidden);
    g.z = tensor(V, kHidden), g.b = tensor(u * kHeads, kHidden), g.a = tensor(kHeads, kHidden);
    g.out = tensor(kHidden, V), g.conv_w = tensor(K + u * (K + V), kConv);
    g.A_log = tensor(kHeads), g.dt_bias = tensor(kHeads);
    g.updates = updates, g.decay_min = -20.0, g.gate_first = 1, g.out_norm_heads = 1;
    z_adapter = adapter(kHidden, V);
    for (int i = 0; i < 2; ++i) {
      blocks[size_t(i)] = b;
      blocks[size_t(i)].gdn.state = i;
      flyx_state s{};
      s.kind = FLYX_STATE_GDN;
      s.layers = 1;
      s.nk = s.nv = kHeads, s.dk = kDk, s.dv = kDv, s.conv = kConv;
      s.updates = updates;
      states.push_back(s);
    }
    done();
    desc.n_blocks = int(blocks.size());
    desc.blocks = blocks.data();
  }
};

// One rule of the gated delta product (backend_abi.h's flyx_gdn_block and flyx_state) broken alone on
// GatedDeltaProduct (u 3).
inline const std::vector<RuleCase<GatedDeltaProduct>>& gdp_rule_cases() {
  using M = GatedDeltaProduct;
  static const std::vector<RuleCase<M>> cases = {
      {"a block's updates below 0", [](M& m) { m.blocks[0].gdn.updates = -1; }, "gdn block 0: updates below 0"},
      {"a GDN state's updates below 0", [](M& m) { m.states[0].updates = -1; }, "gdn state 0: updates below 0"},
      {"updates 3 beside one key head for two value heads",
       [](M& m) {
         m.blocks[0].gdn.nk = 1;
         m.states[0].nk = 1;
       },
       "gdn block 0: updates > 1 beside nk != nv"},
      {"updates 3 beside an adapter", [](M& m) { m.blocks[0].gdn.lora[FLYX_GDN_LIN_Z] = m.z_adapter; },
       "gdn block 0: updates > 1 beside adapters"},
      {"updates 3 beside a sigmoid output gate", [](M& m) { m.blocks[0].gdn.out_gate_act = 1; },
       "gdn block 0: updates > 1 beside a sigmoid output gate (out_gate_act 1)"},
      {"updates 3 on a state of one update", [](M& m) { m.states[0].updates = 1; },
       "gdn block 0: updates differ from its state's"},
      {"updates 1 on a state of 3", [](M& m) { m.blocks[1].gdn.updates = 1; },
       "gdn block 1: updates differ from its state's"},
      {"qkv -1 without q", [](M& m) { m.blocks[0].gdn.q = -1; }, "gdn block 0: qkv -1 without each of q, k and v"},
      {"qkv -1 without k", [](M& m) { m.blocks[0].gdn.k = -1; }, "gdn block 0: qkv -1 without each of q, k and v"},
      {"qkv -1 without v", [](M& m) { m.blocks[1].gdn.v = -1; }, "gdn block 1: qkv -1 without each of q, k and v"},
      {"a decay floor above 0", [](M& m) { m.blocks[0].gdn.decay_min = 0.5; },
       "gdn block 0: decay_min above 0 or not finite"},
      {"a decay floor of NaN", [](M& m) { m.blocks[0].gdn.decay_min = std::numeric_limits<double>::quiet_NaN(); },
       "gdn block 0: decay_min above 0 or not finite"},
      {"a decay floor of -infinity",
       [](M& m) { m.blocks[0].gdn.decay_min = -std::numeric_limits<double>::infinity(); },
       "gdn block 0: decay_min above 0 or not finite"},
      {"two blocks on one state with floors apart",
       [](M& m) {
         m.blocks[1].gdn.state = 0;
         m.blocks[1].gdn.decay_min = -10.0;
       },
       "gdn block 1: decay_min differs from another block's on its state"},
      {"gate_first 2", [](M& m) { m.blocks[0].gdn.gate_first = 2; },
       "gdn block 0: gate_first or out_norm_heads not 0 or 1"},
      {"out_norm_heads -1", [](M& m) { m.blocks[0].gdn.out_norm_heads = -1; },
       "gdn block 0: gate_first or out_norm_heads not 0 or 1"},
      {"Mamba-2's rule on updates 3",
       [](M& m) {
         m.blocks[0].gdn.rule = FLYX_GDN_RULE_SSM;
         m.states[0].gdn_rule = FLYX_GDN_RULE_SSM;
       },
       "gdn block 0: Mamba-2 (FLYX_GDN_RULE_SSM) beside updates > 1, q, k and v apart, decay_min, gate_first or "
       "out_norm_heads"},
  };
  return cases;
}

// An attention block with DeepSeek's lightning indexer (index_mode DSA) as NemoChonk's has it, at these tests'
// sizes (MQA without rotary, 2 index heads of 16, a budget of 4 positions), between an embedding and a head, with its
// K/V and INDEXER states; and spare tensors of the shapes its rule cases (dsa_cases) and runs set.
struct DsaModel : OneBlock {
  enum { kEmbed, kAttn, kHead, kBlocks };
  enum { kKv, kIndexer, kStates };
  static constexpr int kVocab = 16, kIndexHeads = 2, kIndexDim = 16, kBudget = 4;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);
  int head_norm = -1, index_norm = -1, sinks = -1, o_bias = -1;  // [kHead], [kIndexDim], [n_heads], [kHidden]
  flyx_lora q_adapter{};

  DsaModel() {
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kAttn] = make_attn();
    flyx_attn_block& a = blocks[kAttn].attn;
    a.rot_dim = 0;
    a.kv = kKv;
    a.has_indexer = 1;
    a.index_q = tensor(kIndexHeads * kIndexDim, kHidden);
    a.index_k = tensor(kIndexDim, kHidden);
    a.index_heads = kIndexHeads;
    a.index_kv_heads = 1;
    a.index_dim = kIndexDim;
    a.group_size = 1;
    a.token_budget = kBudget;
    a.index_state = kIndexer;
    a.index_q_norm = a.index_k_norm = flyx_norm{-1, 0, 0.0, 1e-6};
    a.index_mode = FLYX_INDEX_DSA;
    a.index_w = tensor(kIndexHeads, kHidden);
    a.index_key_bits = 16;
    a.index_q_in = flyx_vnorm{FLYX_NORM_LAYER, tensor(kHidden), tensor(kHidden), 0, 0.0, 1e-6};
    a.index_k_out = flyx_vnorm{FLYX_NORM_LAYER, tensor(kIndexDim), tensor(kIndexDim), 0, 0.0, 1e-6};
    blocks[kHead].kind = FLYX_BLOCK_HEAD;
    blocks[kHead].head.hidden = kHidden;
    blocks[kHead].head.vocab = kVocab;
    blocks[kHead].head.norm = norm();
    blocks[kHead].head.w = tensor(kVocab, kHidden);
    head_norm = tensor(kHead);
    index_norm = tensor(kIndexDim);
    sinks = tensor(2);
    q_adapter = adapter(kHidden, 2 * kHead);
    o_bias = tensor(kHidden);
    states.resize(kStates);
    states[kKv] = kv_state();
    states[kIndexer].kind = FLYX_STATE_INDEXER;
    states[kIndexer].layers = 1;
    states[kIndexer].n_kv = 1;
    states[kIndexer].head_dim = kIndexDim;
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
  flyx_attn_block& attn() { return blocks[kAttn].attn; }
};

// One of DSA's rules (backend_abi.h flyx_attn_block) broken alone on DsaModel, or none (it opens).
inline const std::vector<RuleCase<DsaModel>>& dsa_cases() {
  namespace rules = flyx::backends::abi_checks;
  using M = DsaModel;
  const auto attn = [](const char* reason) { return rules::block_refusal(FLYX_BLOCK_ATTN, M::kAttn, reason); };
  static const std::vector<RuleCase<M>> cases = {
      {"NemoChonk's DSA attention", [](M&) {}, ""},
      {"its index keys kept in float32", [](M& m) { m.attn().index_key_bits = 32; }, ""},
      {"DSA beside an output bias", [](M& m) { m.attn().o_b = m.o_bias; }, ""},
      {"an index mode past DSA", [](M& m) { m.attn().index_mode = 2; }, attn(rules::kIndexMode)},
      {"DSA without an indexer", [](M& m) { m.attn().has_indexer = 0; }, attn(rules::kDsaIndexer)},
      {"DSA without head weights", [](M& m) { m.attn().index_w = -1; }, attn(rules::kDsaIndexW)},
      {"DSA keys of 8 bits", [](M& m) { m.attn().index_key_bits = 8; }, attn(rules::kDsaKeyBits)},
      {"DSA keys of no width (0)", [](M& m) { m.attn().index_key_bits = 0; }, attn(rules::kDsaKeyBits)},
      {"DSA's query input an RMSNorm", [](M& m) { m.attn().index_q_in.kind = FLYX_NORM_RMS; }, attn(rules::kDsaNorms)},
      {"DSA's query input without its bias", [](M& m) { m.attn().index_q_in.b = -1; }, attn(rules::kDsaNorms)},
      {"DSA's key norm without its weight", [](M& m) { m.attn().index_k_out.w = -1; }, attn(rules::kDsaNorms)},
      {"DSA over groups of 2 positions", [](M& m) { m.attn().group_size = 2; }, attn(rules::kDsaGroup)},
      {"DSA of 2 index K/V heads", [](M& m) { m.attn().index_kv_heads = 2; }, attn(rules::kDsaIndexKvHeads)},
      {"DSA beside rotary dims", [](M& m) { m.attn().rot_dim = kHead; }, attn(rules::kDsaRotary)},
      {"DSA beside interleaved rotary", [](M& m) { m.attn().rope_kind = FLYX_ROPE_INTERLEAVED; },
       attn(rules::kDsaRotary)},
      {"DSA beside YaRN", [](M& m) { m.attn().yarn.factor = 2.0; }, attn(rules::kDsaRotary)},
      {"DSA beside 3D rotary", [](M& m) { m.attn().mrope_section[0] = 8; }, attn(rules::kDsaRotary)},
      {"DSA beside a q norm", [](M& m) { m.attn().q_norm.w = m.head_norm; }, attn(rules::kDsaQkNorm)},
      {"DSA beside a k norm", [](M& m) { m.attn().k_norm.w = m.head_norm; }, attn(rules::kDsaQkNorm)},
      {"DSA beside sinks", [](M& m) { m.attn().sinks = m.sinks; }, attn(rules::kDsaSinks)},
      {"DSA beside a window", [](M& m) { m.attn().window = 4; }, attn(rules::kDsaWindow)},
      {"DSA beside another block's K/V",
       [](M& m) {
         m.attn().kv_shared = 1;
         m.attn().k = m.attn().v = -1;
       },
       attn(rules::kDsaKvShared)},
      {"DSA beside an adapter on q", [](M& m) { m.attn().lora[FLYX_LIN_Q] = m.q_adapter; }, attn(rules::kDsaAdapters)},
      {"DSA beside gate_lora", [](M& m) { m.attn().gate_lora = m.q_adapter; }, attn(rules::kDsaAdapters)},
      {"DSA beside an index query norm", [](M& m) { m.attn().index_q_norm.w = m.index_norm; },
       attn(rules::kDsaIndexNorms)},
      {"DSA beside an index key norm", [](M& m) { m.attn().index_k_norm.w = m.index_norm; },
       attn(rules::kDsaIndexNorms)},
  };
  return cases;
}

}  // namespace flyx::test
