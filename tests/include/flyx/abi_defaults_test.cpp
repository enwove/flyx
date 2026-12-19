// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend ABI 142 (include/flyx/backend_abi.h) leaves every existing model as it was:
//   * the extended structs' sizes, pinned so that a later edit is deliberate;
//   * a block built zeroed, as every builder builds them, means what it meant before: a zeroed gated delta net or GDN
//     state convolves 2 nk dk + nv dv channels (flyx_gdn_channels, flyx_gdn_state_channels: one update), an attention
//     indexer is QSA's, an MLP SwiGLU without act_limit, an MoE without latent experts, side input or a bias on the
//     logits, an MTP without side rows, and core/interfaces/abi_checks.h's gate finds no ABI 142 mode in any of them;
//   * each new mode or field, set alone, is what the gate names ("<kind> block N: <mode> is not implemented by this
//     backend"), and a backend that runs it lets it through.
// CPU only, headers only.
#include <functional>
#include <string>
#include <vector>

#include "core/interfaces/abi_checks.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

namespace ac = flyx::interfaces::abi_checks;
using flyx::test::check;

static_assert(sizeof(flyx_hc_block) == 96, "flyx_hc_block: 56 bytes before ABI 142");
static_assert(sizeof(flyx_gdn_block) == 256, "flyx_gdn_block: 224 bytes before ABI 142");
static_assert(sizeof(flyx_attn_block) == 504, "flyx_attn_block: 424 bytes before ABI 142");
static_assert(sizeof(flyx_mlp_block) == 192, "flyx_mlp_block: 184 bytes before ABI 142");
static_assert(sizeof(flyx_moe_block) == 416, "flyx_moe_block: 368 bytes before ABI 142");
static_assert(sizeof(flyx_mtp_block) == 144, "flyx_mtp_block: 112 bytes before ABI 142");
static_assert(sizeof(flyx_state) == 64, "flyx_state: 60 bytes before ABI 142");
static_assert(alignof(flyx_hc_block) == 8 && alignof(flyx_gdn_block) == 8 && alignof(flyx_attn_block) == 8 &&
              alignof(flyx_mlp_block) == 8 && alignof(flyx_moe_block) == 8 && alignof(flyx_mtp_block) == 8);
static_assert(FLYX_ACT_F32 == 6 && FLYX_HC_READ == 4 && FLYX_HC_WRITE == 5 && FLYX_MOE_RELU2 == 4);
static_assert(FLYX_INDEX_QSA == 0 && FLYX_INDEX_DSA == 1);

namespace {

// One description of a zeroed block of each extended kind (an MTP layer's attention and MLP its own), a GDN state and
// a weight: what a builder makes of today's shapes.
struct Zeroed {
  enum { kHc, kGdn, kAttn, kMlp, kMoe, kMtpAttn, kMtpMlp, kMtp, kBlocks };
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);
  std::vector<flyx_state> states = std::vector<flyx_state>(1);
  std::vector<flyx_weight> weights = std::vector<flyx_weight>(1);
  flyx_model_desc desc{};
  Zeroed() {
    const int kinds[kBlocks] = {FLYX_BLOCK_HC,   FLYX_BLOCK_GDN,  FLYX_BLOCK_ATTN, FLYX_BLOCK_MLP,
                                FLYX_BLOCK_MOE,  FLYX_BLOCK_ATTN, FLYX_BLOCK_MLP,  FLYX_BLOCK_MTP};
    for (int i = 0; i < kBlocks; ++i) blocks[size_t(i)].kind = kinds[i];
    blocks[kHc].hc.phase = FLYX_HC_MIX;
    blocks[kHc].hc.streams = 4;
    flyx_gdn_block& g = blocks[kGdn].gdn;
    g.nk = 2, g.nv = 4, g.dk = 32, g.dv = 16, g.conv = 4;
    blocks[kMoe].moe.act = FLYX_MOE_SWIGLU;
    blocks[kMtp].mtp.attn = kMtpAttn;
    blocks[kMtp].mtp.mlp = kMtpMlp;
    states[0].kind = FLYX_STATE_GDN;
    states[0].nk = 2, states[0].nv = 4, states[0].dk = 32, states[0].dv = 16, states[0].conv = 4;
    weights[0].activations = FLYX_ACT_Q8;
    desc.n_blocks = kBlocks, desc.blocks = blocks.data();
    desc.n_states = 1, desc.states = states.data();
    desc.n_weights = 1, desc.weights = weights.data();
  }
};

}  // namespace

int main() {
  flyx::test::print_passes = true;
  {
    const Zeroed z;
    const flyx_gdn_block& g = z.blocks[Zeroed::kGdn].gdn;
    check(flyx_gdn_channels(&g) == 2 * 2 * 32 + 4 * 16, "a zeroed GDN block convolves 2 nk dk + nv dv channels");
    check(flyx_gdn_state_channels(&z.states[0]) == 2 * 2 * 32 + 4 * 16,
          "a zeroed GDN state's conv window is 2 nk dk + nv dv wide");
    check(z.blocks[Zeroed::kAttn].attn.index_mode == FLYX_INDEX_QSA, "a zeroed attention block's indexer is QSA's");
    check(z.blocks[Zeroed::kMlp].mlp.act == FLYX_MOE_SWIGLU && z.blocks[Zeroed::kMlp].mlp.act_limit == 0.f,
          "a zeroed MLP block is SwiGLU, its act_limit unread");
    const flyx_moe_block& e = z.blocks[Zeroed::kMoe].moe;
    check(e.latent == 0 && e.routed_from_side == 0 && e.router_bias_on_logits == 0,
          "a zeroed MoE block's experts read its normed input, its bias on the gated scores");
    check(z.blocks[Zeroed::kMtp].mtp.has_side == 0, "a zeroed MTP block writes no side rows");
    const std::string why = ac::unimplemented(z.desc, ac::Implemented{});
    check(why.empty(), "the gate passes a zeroed block of each extended kind, its GDN state and weight (" + why + ")");
  }
  {
    // An MTP block over an MoE without hyper-connections names no new field: the backends' own rules take it as before
    // (cpu_ref refuses it, CUDA's open takes it: tests/backends/cuda/loader_test.cpp drafter_oom_names_drafter).
    Zeroed z;
    z.blocks[Zeroed::kMtpMlp].kind = FLYX_BLOCK_MOE;
    z.blocks[Zeroed::kMtpMlp].moe.act = FLYX_MOE_SWIGLU;
    const std::string why = ac::unimplemented(z.desc, ac::Implemented{});
    check(why.empty(), "the gate passes a zeroed MTP block over an MoE without hyper-connections (" + why + ")");
  }
  {
    // One update is one: updates 1 as 0.
    Zeroed z;
    z.blocks[Zeroed::kGdn].gdn.updates = 1;
    z.states[0].updates = 1;
    check(flyx_gdn_channels(&z.blocks[Zeroed::kGdn].gdn) == 192 && flyx_gdn_state_channels(&z.states[0]) == 192,
          "updates 1: one delta step's channels");
    check(ac::unimplemented(z.desc, ac::Implemented{}).empty(), "updates 1 passes the gate");
    z.blocks[Zeroed::kGdn].gdn.updates = 3;
    z.states[0].updates = 3;
    check(flyx_gdn_channels(&z.blocks[Zeroed::kGdn].gdn) == 64 + 3 * (64 + 64) &&
              flyx_gdn_state_channels(&z.states[0]) == 64 + 3 * (64 + 64),
          "updates 3: nk dk + 3 (nk dk + nv dv) channels (the gated delta product)");
  }
  // Each ABI 142 mode or field set alone: the gate's refusal, and the flag that lets it through.
  struct Case {
    const char* expected;
    std::function<void(Zeroed&)> set;
    bool ac::Implemented::*runs;
  };
  const Case cases[] = {
      {"hc block 0: HC READ is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.phase = FLYX_HC_READ; }, &ac::Implemented::hc_read_write},
      {"hc block 0: HC WRITE is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.phase = FLYX_HC_WRITE; }, &ac::Implemented::hc_read_write},
      {"hc block 0: weights is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.weights = 3; }, &ac::Implemented::hc_read_write},
      {"hc block 0: retain is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.retain = 3; }, &ac::Implemented::hc_read_write},
      {"hc block 0: has_side is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.has_side = 1; }, &ac::Implemented::hc_read_write},
      {"hc block 0: side_weights is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.side_weights = 3; }, &ac::Implemented::hc_read_write},
      {"hc block 0: side_norm is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kHc].hc.side_norm.eps = 1e-6; }, &ac::Implemented::hc_read_write},
      {"gdn block 1: updates (the gated delta product) is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.updates = 3; }, &ac::Implemented::gated_delta_product},
      {"gdn block 1: q, k and v apart is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.k = 3; }, &ac::Implemented::gated_delta_product},
      {"gdn block 1: q, k and v apart is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.qkv = -1; }, &ac::Implemented::gated_delta_product},
      {"gdn block 1: decay_min is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.decay_min = -20.0; }, &ac::Implemented::gated_delta_product},
      {"gdn block 1: gate_first is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.gate_first = 1; }, &ac::Implemented::gated_delta_product},
      {"gdn block 1: out_norm_heads is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kGdn].gdn.out_norm_heads = 1; }, &ac::Implemented::gated_delta_product},
      {"gdn state 0: updates (the gated delta product) is not implemented by this backend",
       [](Zeroed& z) { z.states[0].updates = 3; }, &ac::Implemented::gated_delta_product},
      {"attn block 2: index_mode DSA is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kAttn].attn.index_mode = FLYX_INDEX_DSA; }, &ac::Implemented::dsa},
      {"attn block 2: index_w is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kAttn].attn.index_w = 3; }, &ac::Implemented::dsa},
      {"attn block 2: index_key_bits is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kAttn].attn.index_key_bits = 16; }, &ac::Implemented::dsa},
      {"attn block 2: index_q_in is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kAttn].attn.index_q_in.kind = FLYX_NORM_LAYER; }, &ac::Implemented::dsa},
      {"attn block 2: index_k_out is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kAttn].attn.index_k_out.b = 3; }, &ac::Implemented::dsa},
      {"mlp block 3: RELU2 is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMlp].mlp.act = FLYX_MOE_RELU2; }, &ac::Implemented::relu2},
      {"mlp block 3: act_limit is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMlp].mlp.act_limit = 16.f; }, &ac::Implemented::relu2},
      {"moe block 4: RELU2's act_limit is not implemented by this backend",
       [](Zeroed& z) {
         z.blocks[Zeroed::kMoe].moe.act = FLYX_MOE_RELU2;
         z.blocks[Zeroed::kMoe].moe.act_limit = 16.f;
       },
       &ac::Implemented::relu2},
      {"moe block 4: latent is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.latent = 64; }, &ac::Implemented::latent_moe},
      {"moe block 4: latent_down is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.latent_down = 3; }, &ac::Implemented::latent_moe},
      {"moe block 4: latent_up is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.latent_up = 3; }, &ac::Implemented::latent_moe},
      {"moe block 4: latent_norm is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.latent_norm.w = 3; }, &ac::Implemented::latent_moe},
      {"moe block 4: routed_from_side is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.routed_from_side = 1; }, &ac::Implemented::latent_moe},
      {"moe block 4: router_bias_on_logits is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMoe].moe.router_bias_on_logits = 1; },
       &ac::Implemented::router_bias_on_logits},
      {"mtp block 7: has_side is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMtp].mtp.has_side = 1; }, &ac::Implemented::mtp_moe_side},
      {"mtp block 7: side_norm is not implemented by this backend",
       [](Zeroed& z) { z.blocks[Zeroed::kMtp].mtp.side_norm.w = 3; }, &ac::Implemented::mtp_moe_side},
      {"weight 0: FLYX_ACT_F32 is not implemented by this backend",
       [](Zeroed& z) { z.weights[0].activations = FLYX_ACT_F32; }, &ac::Implemented::act_f32},
  };
  for (const Case& c : cases) {
    Zeroed z;
    c.set(z);
    const std::string why = ac::unimplemented(z.desc, ac::Implemented{});
    check(why == c.expected, std::string(c.expected) + " (the gate: " + why + ")");
    ac::Implemented runs{};
    runs.*c.runs = true;
    const std::string after = ac::unimplemented(z.desc, runs);
    check(after.empty(), std::string(c.expected) + ": passes where the backend runs it (" + after + ")");
  }
  {
    // The refusal's form for the rules' strings.
    check(ac::block_refusal(FLYX_BLOCK_GDN, 5, ac::kGdnUpdatesState) == "gdn block 5: updates differ from its state's",
          "a rule's refusal names the block's kind and index");
    check(ac::block_refusal(FLYX_BLOCK_MOE, 9, ac::kBiasOnLogitsBeside) ==
              "moe block 9: router_bias_on_logits beside a logit bias",
          "the addendum's A4.4 string");
    check(ac::block_refusal(FLYX_BLOCK_HC, 2, ac::kHcFamilies) == "hc block 2: HC READ/WRITE beside MIX/SCATTER",
          "2.3's family string");
  }
  return flyx::test::finish("abi_defaults_test");
}
