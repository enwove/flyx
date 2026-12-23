// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend ABI 142's modes and fields (include/flyx/backend_abi.h), each off in a block built zeroed:
//   * the extended structs' sizes, pinned so that an edit of them is deliberate;
//   * a block built zeroed, as every builder builds them, keeps its kind's meaning: a zeroed gated delta net or GDN
//     state convolves 2 nk dk + nv dv channels (flyx_gdn_channels, flyx_gdn_state_channels: one update), an attention
//     indexer is QSA's, an MLP SwiGLU without act_limit, an MoE without latent experts, side input or a bias on the
//     logits, an MTP without side rows whose experts are its own (no expert layer apart);
//   * the refusal's form of core/interfaces/abi_checks.h's rules.
// CPU only, headers only.
#include <string>
#include <vector>

#include "core/interfaces/abi_checks.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

namespace ac = flyx::interfaces::abi_checks;
using flyx::test::check;

static_assert(sizeof(flyx_hc_block) == 96, "flyx_hc_block: 96 bytes");
static_assert(sizeof(flyx_gdn_block) == 256, "flyx_gdn_block: 256 bytes");
static_assert(sizeof(flyx_attn_block) == 504, "flyx_attn_block: 504 bytes");
static_assert(sizeof(flyx_mlp_block) == 192, "flyx_mlp_block: 192 bytes");
static_assert(sizeof(flyx_moe_block) == 416, "flyx_moe_block: 416 bytes");
static_assert(sizeof(flyx_mtp_block) == 144, "flyx_mtp_block: 144 bytes");
static_assert(sizeof(flyx_state) == 64, "flyx_state: 64 bytes");
static_assert(alignof(flyx_hc_block) == 8 && alignof(flyx_gdn_block) == 8 && alignof(flyx_attn_block) == 8 &&
              alignof(flyx_mlp_block) == 8 && alignof(flyx_moe_block) == 8 && alignof(flyx_mtp_block) == 8);
static_assert(FLYX_ACT_F32 == 6 && FLYX_HC_READ == 4 && FLYX_HC_WRITE == 5 && FLYX_MOE_RELU2 == 4);
static_assert(FLYX_INDEX_QSA == 0 && FLYX_INDEX_DSA == 1);

namespace {

// One description of a zeroed block of each extended kind (an MTP layer's attention and MLP its own), a GDN state and
// a weight, as a builder makes them.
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
    check(z.blocks[Zeroed::kMtp].mtp.expert_layer == 0, "a zeroed MTP block's experts are the MTP's, no layer apart");
  }
  {
    // One update is one: updates 1 as 0.
    Zeroed z;
    z.blocks[Zeroed::kGdn].gdn.updates = 1;
    z.states[0].updates = 1;
    check(flyx_gdn_channels(&z.blocks[Zeroed::kGdn].gdn) == 192 && flyx_gdn_state_channels(&z.states[0]) == 192,
          "updates 1: one delta step's channels");
    z.blocks[Zeroed::kGdn].gdn.updates = 3;
    z.states[0].updates = 3;
    check(flyx_gdn_channels(&z.blocks[Zeroed::kGdn].gdn) == 64 + 3 * (64 + 64) &&
              flyx_gdn_state_channels(&z.states[0]) == 64 + 3 * (64 + 64),
          "updates 3: nk dk + 3 (nk dk + nv dv) channels (the gated delta product)");
  }
  {
    // The refusal's form for the rules' strings.
    check(ac::block_refusal(FLYX_BLOCK_GDN, 5, ac::kGdnUpdatesState) == "gdn block 5: updates differ from its state's",
          "a rule's refusal names the block's kind and index");
    check(ac::block_refusal(FLYX_BLOCK_MOE, 9, ac::kBiasOnLogitsBeside) ==
              "moe block 9: router_bias_on_logits beside a logit bias",
          "the bias on the logits' string");
    check(ac::block_refusal(FLYX_BLOCK_HC, 2, ac::kHcFamilies) == "hc block 2: HC READ/WRITE beside MIX/SCATTER",
          "HC READ and WRITE's family string");
  }
  return flyx::test::finish("abi_defaults_test");
}
