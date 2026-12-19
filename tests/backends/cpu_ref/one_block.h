// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Minimal synthetic float32 model builder shared by cpu_ref backend tests.
#pragma once

#include <cstdint>
#include <vector>

#include "include/flyx/backend_abi.h"

namespace flyx::test::cpu_ref {

constexpr int kHidden = 64, kInter = 96, kHead = 32, kRank = 4;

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

  flyx_norm norm() { return flyx_norm{tensor(kHidden), 0, 0.0, 1e-6}; }
  flyx_lora adapter(int in, int out) { return flyx_lora{tensor(kRank, in), tensor(out, kRank), kRank, 0.5f}; }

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

  void done() {  // every tensor made: none moves now
    for (size_t i = 0; i < views.size(); ++i) {
      views[i].data = data[i].data();
      views[i].nbytes = data[i].size() * sizeof(float);
    }
    for (const flyx_tensor_view& v : views) weights.push_back(flyx_weight{&v, nullptr, nullptr, FLYX_ACT_FORMAT, 0});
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

// A zeroed block of each kind backend ABI 142 extends (HC, GDN, attention, MLP, MoE, MTP), of today's shapes, in one
// description with what they need (an embedding and a head, the MTP layer's attention and MLP, the K/V, GDN and ring
// states): what both backends open as before ABI 142 (tests/backends/cpu_ref/open_test.cpp; CUDA's gate in
// tests/backends/cuda/loader_test.cpp).  Opened, never run.
struct ExtendedKinds : OneBlock {
  enum { kEmbed, kHc, kGdn, kAttn, kMlp, kMoe, kMtpAttn, kMtpMlp, kHead, kMtp, kBlocks };
  enum { kKv, kGdnState, kMtpKv, kRing, kStates };
  static constexpr int kVocab = 16, kExperts = 4, kNk = 1, kNv = 2, kDk = 32, kDv = 32, kConv = 4;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);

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
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
};

// One ABI 142 mode or field set alone on ExtendedKinds, and what a backend that does not run it yet refuses it with
// (core/interfaces/abi_checks.h's gate).
struct Abi140Case {
  const char* what;
  void (*set)(ExtendedKinds&);
  const char* refusal;
};

inline const std::vector<Abi140Case>& abi142_cases() {
  using M = ExtendedKinds;
  static const std::vector<Abi140Case> cases = {
      {"an HC READ", [](M& m) { m.blocks[M::kHc].hc.phase = FLYX_HC_READ; },
       "hc block 1: HC READ is not implemented by this backend"},
      {"an HC WRITE", [](M& m) { m.blocks[M::kHc].hc.phase = FLYX_HC_WRITE; },
       "hc block 1: HC WRITE is not implemented by this backend"},
      {"an HC block's read weights", [](M& m) { m.blocks[M::kHc].hc.weights = 2; },
       "hc block 1: weights is not implemented by this backend"},
      {"an HC block's retention", [](M& m) { m.blocks[M::kHc].hc.retain = 2; },
       "hc block 1: retain is not implemented by this backend"},
      {"an HC block's side read", [](M& m) { m.blocks[M::kHc].hc.has_side = 1; },
       "hc block 1: has_side is not implemented by this backend"},
      {"an HC block's side weights", [](M& m) { m.blocks[M::kHc].hc.side_weights = 2; },
       "hc block 1: side_weights is not implemented by this backend"},
      {"an HC block's side norm", [](M& m) { m.blocks[M::kHc].hc.side_norm = flyx_norm{2, 0, 0.0, 1e-6}; },
       "hc block 1: side_norm is not implemented by this backend"},
      {"a gated delta product of 3 updates", [](M& m) { m.blocks[M::kGdn].gdn.updates = 3; },
       "gdn block 2: updates (the gated delta product) is not implemented by this backend"},
      {"a GDN block's q, k and v apart",
       [](M& m) {
         flyx_gdn_block& g = m.blocks[M::kGdn].gdn;
         g.q = g.k = g.v = g.qkv;
         g.qkv = -1;
       },
       "gdn block 2: q, k and v apart is not implemented by this backend"},
      {"a GDN decay floor", [](M& m) { m.blocks[M::kGdn].gdn.decay_min = -20.0; },
       "gdn block 2: decay_min is not implemented by this backend"},
      {"a GDN gate before its norm", [](M& m) { m.blocks[M::kGdn].gdn.gate_first = 1; },
       "gdn block 2: gate_first is not implemented by this backend"},
      {"a GDN norm per value head", [](M& m) { m.blocks[M::kGdn].gdn.out_norm_heads = 1; },
       "gdn block 2: out_norm_heads is not implemented by this backend"},
      {"a GDN state of 3 updates", [](M& m) { m.states[M::kGdnState].updates = 3; },
       "gdn state 1: updates (the gated delta product) is not implemented by this backend"},
      {"a DSA indexer", [](M& m) { m.blocks[M::kAttn].attn.index_mode = FLYX_INDEX_DSA; },
       "attn block 3: index_mode DSA is not implemented by this backend"},
      {"an index mode past DSA", [](M& m) { m.blocks[M::kAttn].attn.index_mode = 2; },
       "attn block 3: index_mode is not implemented by this backend"},
      {"an indexer's head weights", [](M& m) { m.blocks[M::kAttn].attn.index_w = 2; },
       "attn block 3: index_w is not implemented by this backend"},
      {"an indexer's key bits", [](M& m) { m.blocks[M::kAttn].attn.index_key_bits = 16; },
       "attn block 3: index_key_bits is not implemented by this backend"},
      {"an indexer's query input norm",
       [](M& m) { m.blocks[M::kAttn].attn.index_q_in = flyx_vnorm{FLYX_NORM_LAYER, 2, 2, 0, 0.0, 1e-6}; },
       "attn block 3: index_q_in is not implemented by this backend"},
      {"an indexer's key norm",
       [](M& m) { m.blocks[M::kAttn].attn.index_k_out = flyx_vnorm{FLYX_NORM_LAYER, 2, 2, 0, 0.0, 1e-6}; },
       "attn block 3: index_k_out is not implemented by this backend"},
      {"a squared-ReLU MLP", [](M& m) { m.blocks[M::kMlp].mlp.act = FLYX_MOE_RELU2; },
       "mlp block 4: RELU2 is not implemented by this backend"},
      {"an MLP's act_limit", [](M& m) { m.blocks[M::kMlp].mlp.act_limit = 16.f; },
       "mlp block 4: act_limit is not implemented by this backend"},
      {"squared-ReLU experts with a limit",
       [](M& m) {
         m.blocks[M::kMoe].moe.act = FLYX_MOE_RELU2;
         m.blocks[M::kMoe].moe.act_limit = 16.f;
       },
       "moe block 5: RELU2's act_limit is not implemented by this backend"},
      {"latent experts", [](M& m) { m.blocks[M::kMoe].moe.latent = 32; },
       "moe block 5: latent is not implemented by this backend"},
      {"a latent down projection", [](M& m) { m.blocks[M::kMoe].moe.latent_down = 2; },
       "moe block 5: latent_down is not implemented by this backend"},
      {"a latent up projection", [](M& m) { m.blocks[M::kMoe].moe.latent_up = 2; },
       "moe block 5: latent_up is not implemented by this backend"},
      {"a latent norm", [](M& m) { m.blocks[M::kMoe].moe.latent_norm = flyx_norm{2, 0, 0.0, 1e-6}; },
       "moe block 5: latent_norm is not implemented by this backend"},
      {"experts routed from the side rows", [](M& m) { m.blocks[M::kMoe].moe.routed_from_side = 1; },
       "moe block 5: routed_from_side is not implemented by this backend"},
      {"the router's bias on the logits", [](M& m) { m.blocks[M::kMoe].moe.router_bias_on_logits = 1; },
       "moe block 5: router_bias_on_logits is not implemented by this backend"},
      {"an MTP layer's side rows", [](M& m) { m.blocks[M::kMtp].mtp.has_side = 1; },
       "mtp block 9: has_side is not implemented by this backend"},
      {"an MTP layer's side norm", [](M& m) { m.blocks[M::kMtp].mtp.side_norm = flyx_norm{2, 0, 0.0, 1e-6}; },
       "mtp block 9: side_norm is not implemented by this backend"},
      {"float32 inputs (FLYX_ACT_F32)", [](M& m) { m.weights[0].activations = FLYX_ACT_F32; },
       "weight 0: FLYX_ACT_F32 is not implemented by this backend"},
  };
  return cases;
}

}  // namespace flyx::test::cpu_ref
