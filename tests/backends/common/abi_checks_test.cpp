// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The description rules both backends check at open (backends/common/abi_checks.h), on descriptions built here:
//   * the refusal's form, "<kind> block <index>: <reason>";
//   * the rule that a side writer precede routed_from_side in its layer, on descriptions in NemoChonk's order and
//     others.
// CPU only, headers only.
#include <string>
#include <vector>

#include "backends/common/abi_checks.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

namespace {

namespace ac = flyx::backends::abi_checks;
using flyx::test::check;

flyx_block kind(int k) {
  flyx_block b{};
  b.kind = k;
  return b;
}
flyx_block hc(int phase, int side = 0) {
  flyx_block b = kind(FLYX_BLOCK_HC);
  b.hc.phase = phase;
  b.hc.has_side = side;
  return b;
}
flyx_block side_moe(int beside = -1) {  // routed from the side rows; beside: its MLP's block
  flyx_block b = kind(FLYX_BLOCK_MOE);
  b.moe.routed_from_side = 1;
  b.moe.has_mlp = beside >= 0;
  b.moe.mlp = beside;
  b.moe.router_bias = b.moe.router_logit_b = -1;
  return b;
}
// open's answer for MoE block i of these blocks: "" where it keeps the rules, else the rule it breaks
std::string rule(std::vector<flyx_block> blocks, int i) {
  flyx_model_desc d{};
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  const char* why = ac::moe_experts_rule(d, i);
  return why ? why : "";
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // The refusal's form for the rules' strings.
  check(ac::block_refusal(FLYX_BLOCK_GDN, 5, ac::kGdnUpdatesState) == "gdn block 5: updates differ from its state's",
        "a rule's refusal names the block's kind and index");
  check(ac::block_refusal(FLYX_BLOCK_MOE, 9, ac::kBiasOnLogitsBeside) ==
            "moe block 9: router_bias_on_logits beside a logit bias",
        "the bias on the logits' string");
  check(ac::block_refusal(FLYX_BLOCK_HC, 2, ac::kHcFamilies) == "hc block 2: HC READ/WRITE beside MIX/SCATTER",
        "HC READ and WRITE's family string");

  // The side-writer rule (kRoutedFromSide): an HC READ with has_side between the MoE and its layer's mixer, or leading
  // that mixer; an MTP layer's MoE, its MTP block's has_side.
  using B = std::vector<flyx_block>;
  const std::string none = ac::kRoutedFromSide;
  const flyx_block E = kind(FLYX_BLOCK_EMBED), X = hc(FLYX_HC_EXPAND), Rs = hc(FLYX_HC_READ, 1),
                   R0 = hc(FLYX_HC_READ), W = hc(FLYX_HC_WRITE), A = kind(FLYX_BLOCK_ATTN), G = kind(FLYX_BLOCK_GDN),
                   F = kind(FLYX_BLOCK_MLP);
  check(rule(B{E, X, Rs, A, W, R0, side_moe(8), W, F}, 6).empty(),
        "NemoChonk's layer: the attention's READ writes the side rows its MoE reads");
  check(rule(B{E, X, Rs, G, W, R0, side_moe()}, 6).empty(), "the same around a gated delta net");
  check(rule(B{E, X, R0, A, W, R0, side_moe()}, 6) == none, "no READ of the layer has has_side: refused");
  check(rule(B{E, X, R0, A, W, Rs, side_moe()}, 6).empty(), "the FFN's own READ writes them");
  const B two = {E, X, Rs, G, W, R0, side_moe(), W, R0, A, W, R0, side_moe()};
  check(rule(two, 6).empty() && rule(two, 12) == none, "the layer before's side rows are not the next layer's");
  check(rule(B{E, A, side_moe()}, 2) == none, "an MoE after a mixer without hyper-connections: no writer");
  check(rule(B{side_moe()}, 0) == none, "nothing before it");
  check(rule(B{E, Rs, A, F, side_moe(3)}, 4).empty(), "its own MLP before it (Gemma 4's order) is part of its layer");
  check(rule(B{E, Rs, A, F, side_moe()}, 4) == none, "another FFN between it and its layer's mixer: refused");
  flyx_block mtp = kind(FLYX_BLOCK_MTP);
  mtp.mtp.attn = 1;
  mtp.mtp.mlp = 2;
  mtp.mtp.has_side = 1;
  check(rule(B{E, A, side_moe(), mtp}, 2).empty(), "an MTP layer's MoE: its side norm (has_side) writes them");
  mtp.mtp.has_side = 0;
  check(rule(B{E, A, side_moe(), mtp}, 2) == none, "an MTP layer's MoE without has_side: refused");
  return flyx::test::finish("abi_checks_test");
}
