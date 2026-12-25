// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's FFN blocks (include/flyx/backend_abi.h: an MLP block's RELU2 and act_limit; an MoE
// block's RELU2 experts, latent, latent_down, latent_up, latent_norm, routed_from_side and router_bias_on_logits; a
// router of FLYX_ACT_F32) in one float32 description, and each of their open rules broken alone, with what a backend
// that runs these modes refuses it with (backends/common/abi_checks.h's words, a few of cpu_ref's own).
// tests/backends/cpu_ref/open_test.cpp and tests/backends/cuda/loader_test.cpp open them;
// tests/backends/cpu_ref/latent_moe_test.cpp runs the blocks.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "backends/common/abi_checks.h"
#include "tests/common/one_block.h"

namespace flyx::test {

// The blocks, each of hidden kHidden: a dense squared-ReLU MLP (normed, as Nano's dense layers); NemoChonk's MoE
// (a body: latent RELU2 experts, a sigmoid router of FLYX_ACT_F32 with its bias on the logits, as Flash's, beside its
// shared expert); that shared expert (a squared-ReLU MLP body, no norm after down); squared-ReLU experts on the hidden
// rows (latent 0, normed, the bias on the scores); a SwiGLU MLP (normed, no norm after down).  Unread weights of
// Q8_0, BF16 and F16 lead the weights (0, 1, 2), for FLYX_ACT_F32's dtype rule.  Opened as they are; no program
// reads them in order (latent_moe_test.cpp runs each in a layer of its own, its data drawn there).
struct LatentExperts : OneBlock {
  enum { kMlp, kMoe, kShared, kWide, kSwiglu, kBlocks };
  enum { kQ8Weight, kBf16Weight, kF16Weight };
  static constexpr int kExperts = 8, kTopK = 3, kLatent = 16, kExpertInter = 24, kWideExperts = 4, kWideTopK = 2;
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);

  // A [rows, cols] tensor of `dtype` and `bytes`, zero (a zero Q8_0 block is a zero scale).
  int raw(int32_t dtype, int64_t rows, int64_t cols, size_t bytes) {
    data.emplace_back((bytes + sizeof(float) - 1) / sizeof(float), 0.f);
    flyx_tensor_view v{};
    v.name = "w";
    v.dtype = dtype;
    v.ndim = 2;
    v.shape[0] = rows;
    v.shape[1] = cols;
    views.push_back(v);
    return int(views.size()) - 1;
  }
  // An expert stack [experts, rows, cols] of float32.
  int experts(int64_t n, int64_t rows, int64_t cols) {
    const int i = tensor(n * rows, cols);
    views[size_t(i)].ndim = 3;
    views[size_t(i)].shape[0] = n;
    views[size_t(i)].shape[1] = rows;
    views[size_t(i)].shape[2] = cols;
    return i;
  }
  flyx_norm none() { return flyx_norm{-1, 0, 0.0, 1e-6}; }
  flyx_mlp_block relu2_mlp(bool body, float limit) {
    flyx_mlp_block f{};
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = body ? none() : norm();
    f.gate = -1;
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.body_only = body;
    f.act = FLYX_MOE_RELU2;
    f.act_limit = limit;
    return f;
  }
  // RELU2 experts on rows of width `width` (latent 0: kHidden), a sigmoid router with its bias, none of the rest.
  flyx_moe_block relu2_moe(int n, int top_k, int width, float limit) {
    flyx_moe_block e{};
    e.hidden = kHidden;
    e.inter = kExpertInter;
    e.n_experts = n;
    e.top_k = top_k;
    e.gating = 1;
    e.norm_weights = 1;
    e.route_scale = 2.5f;
    e.norm = norm();
    e.router = tensor(n, kHidden);
    e.router_bias = tensor(n);
    e.gate = e.up = -1;
    e.gate_up = experts(n, kExpertInter, width);  // gateless: their up alone
    e.down = experts(n, width, kExpertInter);
    e.post_conv = e.res_query = e.sconv = -1;
    e.gate_b = e.up_b = e.down_b = e.router_logit_b = -1;
    e.mlp = e.latent_down = e.latent_up = -1;
    e.latent_norm = none();
    e.act = FLYX_MOE_RELU2;
    e.act_limit = limit;
    return e;
  }

  explicit LatentExperts(float limit = 16.f) {
    raw(FLYX_DT_GGML_Q8_0, kExperts, kHidden, size_t(kExperts) * (kHidden / 32) * 34);
    raw(FLYX_DT_BF16, kExperts, kHidden, size_t(kExperts) * kHidden * 2);
    raw(FLYX_DT_F16, kExperts, kHidden, size_t(kExperts) * kHidden * 2);
    for (flyx_block& b : blocks) b.kind = FLYX_BLOCK_MLP;
    blocks[kMlp].mlp = relu2_mlp(false, limit);
    blocks[kMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = blocks[kMoe].moe;
    e = relu2_moe(kExperts, kTopK, kLatent, limit);
    e.norm = none();
    e.body_only = 1;
    e.latent = kLatent;
    e.latent_down = tensor(kLatent, kHidden);
    e.latent_up = tensor(kHidden, kLatent);
    e.latent_norm = flyx_norm{tensor(kLatent), 0, 0.0, 1e-5};
    e.router_bias_on_logits = 1;
    e.has_mlp = 1;
    e.mlp = kShared;
    blocks[kShared].mlp = relu2_mlp(true, limit);
    blocks[kWide].kind = FLYX_BLOCK_MOE;
    blocks[kWide].moe = relu2_moe(kWideExperts, kWideTopK, kHidden, limit);
    flyx_mlp_block& g = blocks[kSwiglu].mlp;
    g.hidden = kHidden;
    g.inter = kInter;
    g.norm = norm();
    g.gate = tensor(kInter, kHidden);
    g.up = tensor(kInter, kHidden);
    g.down = tensor(kHidden, kInter);
    done();
    weights[size_t(blocks[kMoe].moe.router)].activations = FLYX_ACT_F32;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
};

// One rule broken alone on LatentExperts, or none (it opens).
inline const std::vector<RuleCase<LatentExperts>>& latent_experts_cases() {
  using M = LatentExperts;
  namespace ac = flyx::backends::abi_checks;
  auto mlp = [](int i, const char* why) { return ac::block_refusal(FLYX_BLOCK_MLP, i, why); };
  auto moe = [](int i, const char* why) { return ac::block_refusal(FLYX_BLOCK_MOE, i, why); };
  const std::string f32_dtype = ac::kActF32Dtype;
  static const std::vector<RuleCase<M>> cases = {
      {"NemoChonk's FFNs: a squared-ReLU MLP, latent experts with the bias on the logits beside a squared-ReLU "
       "shared MLP, squared-ReLU experts on the hidden rows, a router of FLYX_ACT_F32",
       [](M&) {}, ""},
      {"the bias on the scores (Nano's)", [](M& m) { m.blocks[M::kMoe].moe.router_bias_on_logits = 0; }, ""},
      {"latent experts beside a SwiGLU MLP without its norm after down",
       [](M& m) { m.blocks[M::kMoe].moe.mlp = M::kSwiglu; }, ""},
      {"an act_limit on a SwiGLU MLP (unread)", [](M& m) { m.blocks[M::kSwiglu].mlp.act_limit = 16.f; }, ""},
      {"latent_down, latent_up and latent_norm beside latent 0 (unread)",
       [](M& m) {
         flyx_moe_block& w = m.blocks[M::kWide].moe;
         w.latent_down = m.blocks[M::kMoe].moe.latent_down;
         w.latent_up = m.blocks[M::kMoe].moe.latent_up;
         w.latent_norm = m.blocks[M::kMoe].moe.latent_norm;
       },
       ""},
      {"FLYX_ACT_F32 on a BF16 router",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         m.weights[size_t(e.router)].activations = FLYX_ACT_FORMAT;
         e.router = M::kBf16Weight;
         m.weights[M::kBf16Weight].activations = FLYX_ACT_F32;
       },
       ""},
      {"FLYX_ACT_F32 on a BF16 weight that no router reads",
       [](M& m) { m.weights[M::kBf16Weight].activations = FLYX_ACT_F32; },
       ac::weight_refusal(M::kBf16Weight, ac::kActF32Reader)},
      {"FLYX_ACT_F32 on an MLP's up projection",
       [](M& m) { m.weights[size_t(m.blocks[M::kMlp].mlp.up)].activations = FLYX_ACT_F32; },
       ac::weight_refusal(M().blocks[M::kMlp].mlp.up, ac::kActF32Reader)},
      {"FLYX_ACT_F32 on a Q8_0 weight", [](M& m) { m.weights[M::kQ8Weight].activations = FLYX_ACT_F32; },
       ac::weight_refusal(M::kQ8Weight, f32_dtype)},
      {"FLYX_ACT_F32 on an F16 weight", [](M& m) { m.weights[M::kF16Weight].activations = FLYX_ACT_F32; },
       ac::weight_refusal(M::kF16Weight, f32_dtype)},
      // the MLP's
      {"a squared-ReLU MLP of act_limit 0 (the plain square)", [](M& m) { m.blocks[M::kMlp].mlp.act_limit = 0.f; },
       ""},
      {"a squared-ReLU MLP with an act_limit below 0", [](M& m) { m.blocks[M::kMlp].mlp.act_limit = -1.f; },
       mlp(M::kMlp, ac::kRelu2Limit)},
      {"a squared-ReLU MLP with an infinite act_limit",
       [](M& m) { m.blocks[M::kMlp].mlp.act_limit = std::numeric_limits<float>::infinity(); },
       mlp(M::kMlp, ac::kRelu2Limit)},
      {"a squared-ReLU MLP with a NaN act_limit",
       [](M& m) { m.blocks[M::kMlp].mlp.act_limit = std::numeric_limits<float>::quiet_NaN(); },
       mlp(M::kMlp, ac::kRelu2Limit)},
      {"a squared-ReLU MLP with a gate", [](M& m) { m.blocks[M::kMlp].mlp.gate = m.blocks[M::kMlp].mlp.up; },
       mlp(M::kMlp, ac::kRelu2Gate)},
      {"a squared-ReLU MLP without down", [](M& m) { m.blocks[M::kMlp].mlp.down = -1; },
       mlp(M::kMlp, ac::kRelu2Weights)},
      {"a squared-ReLU MLP body without up", [](M& m) { m.blocks[M::kShared].mlp.up = -1; },
       mlp(M::kShared, ac::kRelu2Weights)},
      {"a squared-ReLU MLP normed after down",
       [](M& m) {
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.has_post_norm = 1;
         f.post_norm = f.norm;
       },
       mlp(M::kMlp, ac::kRelu2MlpStages)},
      {"a squared-ReLU MLP with an out scale",
       [](M& m) {
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.has_out_scale = 1;
         f.out_scale = f.norm.w;
       },
       mlp(M::kMlp, ac::kRelu2MlpStages)},
      {"a squared-ReLU MLP with a per-layer stage", [](M& m) { m.blocks[M::kMlp].mlp.has_per_layer = 1; },
       mlp(M::kMlp, ac::kRelu2MlpStages)},
      {"a squared-ReLU MLP with adapters",
       [](M& m) {
         flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
         f.lora[1] = flyx_lora{f.up, f.down, 4, 0.5f, -1, -1, 0, 0};
       },
       mlp(M::kMlp, ac::kRelu2MlpStages)},
      // the experts'
      {"latent squared-ReLU experts of act_limit 0 (the plain square)",
       [](M& m) { m.blocks[M::kMoe].moe.act_limit = 0.f; }, ""},
      {"squared-ReLU experts with an act_limit below 0", [](M& m) { m.blocks[M::kMoe].moe.act_limit = -1.f; },
       moe(M::kMoe, ac::kRelu2Limit)},
      {"squared-ReLU experts with an infinite act_limit",
       [](M& m) { m.blocks[M::kMoe].moe.act_limit = std::numeric_limits<float>::infinity(); },
       moe(M::kMoe, ac::kRelu2Limit)},
      {"squared-ReLU experts with a gate", [](M& m) { m.blocks[M::kWide].moe.gate = m.blocks[M::kWide].moe.gate_up; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with up apart", [](M& m) { m.blocks[M::kWide].moe.up = m.blocks[M::kWide].moe.gate_up; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts without up (gate_up)", [](M& m) { m.blocks[M::kMoe].moe.gate_up = -1; },
       moe(M::kMoe, ac::kRelu2Weights)},
      {"squared-ReLU experts without down", [](M& m) { m.blocks[M::kMoe].moe.down = -1; },
       moe(M::kMoe, ac::kRelu2Weights)},
      {"squared-ReLU experts with gate biases",
       [](M& m) { m.blocks[M::kWide].moe.gate_b = m.blocks[M::kWide].moe.router_bias; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with up biases",
       [](M& m) { m.blocks[M::kWide].moe.up_b = m.blocks[M::kWide].moe.router_bias; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with down biases",
       [](M& m) { m.blocks[M::kWide].moe.down_b = m.blocks[M::kWide].moe.router_bias; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with SiTU's beta", [](M& m) { m.blocks[M::kWide].moe.situ_beta = 1.f; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with SiTU's linear beta", [](M& m) { m.blocks[M::kWide].moe.situ_linear_beta = 0.5f; },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts with adapters",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kWide].moe;
         e.lora[1] = flyx_lora{e.router, e.gate_up, 4, 0.5f, -1, -1, 0, 0};
       },
       moe(M::kWide, ac::kRelu2Experts)},
      {"squared-ReLU experts beside a gated shared expert",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kWide].moe;
         e.has_shared = 1;
         e.shared_gate = e.shared_up = m.blocks[M::kMlp].mlp.up;
         e.shared_down = m.blocks[M::kMlp].mlp.down;
         e.shared_router = -1;
       },
       moe(M::kWide, ac::kRelu2Experts)},
      // latent experts'
      {"a latent below 0", [](M& m) { m.blocks[M::kMoe].moe.latent = -1; }, moe(M::kMoe, ac::kLatentNegative)},
      {"latent experts of SwiGLU",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         e.act = FLYX_MOE_SWIGLU;
       },
       moe(M::kMoe, ac::kLatentAct)},
      {"latent experts without latent_down", [](M& m) { m.blocks[M::kMoe].moe.latent_down = -1; },
       moe(M::kMoe, ac::kLatentWeights)},
      {"latent experts without latent_up", [](M& m) { m.blocks[M::kMoe].moe.latent_up = -1; },
       moe(M::kMoe, ac::kLatentWeights)},
      {"latent experts without latent_norm's weight", [](M& m) { m.blocks[M::kMoe].moe.latent_norm.w = -1; },
       moe(M::kMoe, ac::kLatentWeights)},
      {"latent experts normed after (has_post_norm)",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         e.has_post_norm = 1;
         e.post_norm = m.blocks[M::kMlp].mlp.norm;
       },
       moe(M::kMoe, ac::kLatentNorms)},
      {"latent experts with an out norm (has_out_norm)",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         e.has_out_norm = 1;
         e.out_norm = m.blocks[M::kMlp].mlp.norm;
         e.out_scale = -1;
       },
       moe(M::kMoe, ac::kLatentNorms)},
      {"latent experts beside a shared expert of their own (has_shared)",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         e.has_shared = 1;
         e.shared_up = m.blocks[M::kMlp].mlp.up;
         e.shared_down = m.blocks[M::kMlp].mlp.down;
         e.shared_gate = e.shared_router = -1;
       },
       moe(M::kMoe, ac::kLatentShared)},
      {"latent experts beside a depth-residual mix (res_query)",
       [](M& m) { m.blocks[M::kMoe].moe.res_query = m.blocks[M::kMlp].mlp.norm.w; },
       moe(M::kMoe, ac::kLatentConvMix)},
      {"latent experts wider than hidden", [](M& m) { m.blocks[M::kMoe].moe.latent = kHidden + 16; },
       moe(M::kMoe, ac::kLatentWidth)},
      {"latent experts beside a GELU MLP",
       [](M& m) {
         m.blocks[M::kMoe].moe.mlp = M::kSwiglu;
         m.blocks[M::kSwiglu].mlp.act = FLYX_MOE_GELU_TANH;
       },
       moe(M::kMoe, ac::kLatentBesideMlp)},
      {"experts on the hidden rows beside an MLP without its norm after down",
       [](M& m) {
         m.blocks[M::kWide].moe.has_mlp = 1;
         m.blocks[M::kWide].moe.mlp = M::kSwiglu;
       },
       "an MoE block's MLP beside its experts: not an MLP block of its width with its norm after down, or one with a "
       "layer scalar, a per-layer stage or adapters",
       /*rules=*/false},
      // the side rows and the bias on the logits
      {"routed_from_side without a side writer before it", [](M& m) { m.blocks[M::kMoe].moe.routed_from_side = 1; },
       moe(M::kMoe, ac::kRoutedFromSide)},
      {"routed_from_side beside a router norm",
       [](M& m) {
         flyx_moe_block& e = m.blocks[M::kMoe].moe;
         e.routed_from_side = 1;
         e.has_router_norm = 1;
         e.router_norm = flyx_norm{-1, 0, 0.0, 1e-6};
         e.router_in = -1;
       },
       moe(M::kMoe, ac::kRoutedFromSideNorm)},
      {"the bias on the logits without router_bias", [](M& m) { m.blocks[M::kMoe].moe.router_bias = -1; },
       moe(M::kMoe, ac::kBiasOnLogitsNeeds)},
      {"the bias on the logits with softmax gating", [](M& m) { m.blocks[M::kMoe].moe.gating = 0; },
       moe(M::kMoe, ac::kBiasOnLogitsNeeds)},
      {"the bias on the logits beside a logit bias (router_logit_b)",
       [](M& m) { m.blocks[M::kMoe].moe.router_logit_b = m.blocks[M::kMoe].moe.router_bias; },
       moe(M::kMoe, ac::kBiasOnLogitsBeside)},
  };
  return cases;
}

}  // namespace flyx::test
