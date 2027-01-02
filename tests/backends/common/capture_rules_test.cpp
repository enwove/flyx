// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a prompt pass may copy of its activations (backends/common/capture_rules.h), on blocks built here: each
// projection's widths, each one a block has not, and every malformed capture refused.  CPU only, headers only.
#include <functional>
#include <string>
#include <vector>

#include "backends/common/capture_rules.h"
#include "tests/common/check.h"

namespace {

using flyx::backends::CaptureRules;
using flyx::test::check;

enum { kPlain, kShared, kGdn, kSsm, kMlp, kGateless, kHead };

std::vector<flyx_block> blocks() {
  std::vector<flyx_block> b(7);
  for (const int i : {kPlain, kShared}) {
    b[size_t(i)].kind = FLYX_BLOCK_ATTN;
    b[size_t(i)].attn.hidden = 16;
    b[size_t(i)].attn.n_heads = 4;
    b[size_t(i)].attn.n_kv = 2;
    b[size_t(i)].attn.head_dim = 8;
  }
  b[kPlain].attn.gate = FLYX_GATE_SEPARATE;
  b[kShared].attn.gate = FLYX_GATE_NONE;
  b[kShared].attn.kv_shared = 1;
  for (const int i : {kGdn, kSsm}) {
    b[size_t(i)].kind = FLYX_BLOCK_GDN;
    b[size_t(i)].gdn.hidden = 16;
    b[size_t(i)].gdn.nk = b[size_t(i)].gdn.nv = 4;
    b[size_t(i)].gdn.dk = 3;
    b[size_t(i)].gdn.dv = 6;
  }
  b[kGdn].gdn.updates = 2;
  b[kSsm].gdn.rule = FLYX_GDN_RULE_SSM;
  for (const int i : {kMlp, kGateless}) {
    b[size_t(i)].kind = FLYX_BLOCK_MLP;
    b[size_t(i)].mlp.hidden = 16;
    b[size_t(i)].mlp.inter = 40;
  }
  b[kGateless].mlp.act = FLYX_MOE_RELU2;
  b[kHead].kind = FLYX_BLOCK_HEAD;
  return b;
}

flyx_activation_hook hook(int block, int proj, float* dst) { return {block, proj, 1, 1, dst, dst}; }

void test_projections(const CaptureRules& rules) {
  float dst = 0;
  const auto refusal = [&](const flyx_activation_hook& h) {
    const flyx_activation_capture cap{&h, 1, nullptr, 0};
    return rules.refusal(&cap);
  };
  struct Case {
    int block, proj, in, out;  // in 0: the block has no such projection
  };
  const int gdn_channels = 4 * 3 + 2 * (4 * 3 + 4 * 6);  // q, then k and v of each update
  const Case cases[] = {
      {kPlain, FLYX_PROJ_ATTN_Q, 16, 32},      {kPlain, FLYX_PROJ_ATTN_K, 16, 16},
      {kPlain, FLYX_PROJ_ATTN_V, 16, 16},      {kPlain, FLYX_PROJ_ATTN_O, 32, 16},
      {kPlain, FLYX_PROJ_ATTN_GATE, 16, 32},   {kShared, FLYX_PROJ_ATTN_Q, 16, 32},
      {kShared, FLYX_PROJ_ATTN_K, 0, 0},       {kShared, FLYX_PROJ_ATTN_V, 0, 0},
      {kShared, FLYX_PROJ_ATTN_GATE, 0, 0},    {kGdn, FLYX_PROJ_GDN_QKV, 16, gdn_channels},
      {kGdn, FLYX_PROJ_GDN_Z, 16, 24},         {kGdn, FLYX_PROJ_GDN_B, 16, 8},
      {kGdn, FLYX_PROJ_GDN_A, 16, 4},          {kGdn, FLYX_PROJ_GDN_OUT, 24, 16},
      {kSsm, FLYX_PROJ_GDN_B, 16, 4},          {kSsm, FLYX_PROJ_GDN_A, 0, 0},
      {kMlp, FLYX_PROJ_MLP_GATE, 16, 40},      {kMlp, FLYX_PROJ_MLP_UP, 16, 40},
      {kMlp, FLYX_PROJ_MLP_DOWN, 40, 16},      {kGateless, FLYX_PROJ_MLP_GATE, 0, 0},
      {kGateless, FLYX_PROJ_MLP_UP, 16, 40},   {kPlain, FLYX_PROJ_MLP_UP, 0, 0},
      {kMlp, FLYX_PROJ_GDN_Z, 0, 0},           {kGdn, FLYX_PROJ_ATTN_Q, 0, 0},
      {kHead, FLYX_PROJ_MLP_UP, 0, 0},         {kPlain, FLYX_PROJ_NONE, 0, 0},
  };
  for (const Case& c : cases) {
    const flyx_activation_hook h = hook(c.block, c.proj, &dst);
    const std::string why = refusal(h), what = "block " + std::to_string(c.block) + " projection " +
                                               std::to_string(c.proj) + (why.empty() ? "" : " (" + why + ")");
    check(why.empty() == (c.in != 0), what + ": taken where the block has it");
    check(rules.projection(h).in == c.in && rules.projection(h).out == c.out, what + ": its widths");
  }
}

void test_malformed(const CaptureRules& rules) {
  float dst = 0;
  flyx_activation_hook hooks[2];
  int32_t positions[3];
  flyx_activation_capture cap;
  const auto reset = [&] {
    hooks[0] = hook(kPlain, FLYX_PROJ_ATTN_Q, &dst);
    hooks[1] = hook(kMlp, FLYX_PROJ_MLP_UP, &dst);
    positions[0] = 0, positions[1] = 4, positions[2] = 5;
    cap = {hooks, 2, positions, 3};
  };
  reset();
  check(rules.refusal(nullptr).empty() && rules.refusal(&cap).empty(), "no capture and a sound one are taken");
  struct Case {
    const char* what;
    std::function<void()> broken;
  };
  const Case cases[] = {
      {"a negative hook count", [&] { cap.n_hooks = -1; }},
      {"hooks without their array", [&] { cap.hooks = nullptr; }},
      {"a negative position count", [&] { cap.n_positions = -1; }},
      {"positions without their array", [&] { cap.positions = nullptr; }},
      {"a negative position", [&] { positions[0] = -1; }},
      {"a position twice", [&] { positions[1] = 5; }},
      {"positions out of order", [&] { positions[1] = 6; }},
      {"a negative block", [&] { hooks[1].block = -1; }},
      {"a block past the last", [&] { hooks[1].block = 7; }},
      {"a negative projection", [&] { hooks[1].proj = -1; }},
      {"a projection past the last", [&] { hooks[1].proj = FLYX_PROJ_MLP_DOWN + 1; }},
      {"want_in of 2", [&] { hooks[1].want_in = 2; }},
      {"want_out of -1", [&] { hooks[1].want_out = -1; }},
      {"neither side", [&] { hooks[1].want_in = hooks[1].want_out = 0; }},
      {"an input without its buffer", [&] { hooks[1].in_dst = nullptr; }},
      {"an output without its buffer", [&] { hooks[1].out_dst = nullptr; }},
  };
  for (const Case& c : cases) {
    reset();
    c.broken();
    check(!rules.refusal(&cap).empty(), std::string(c.what) + " is refused");
  }
  reset();
  hooks[1].want_in = 0, hooks[1].in_dst = nullptr;
  check(rules.refusal(&cap).empty(), "a side not asked for needs no buffer");
}

}  // namespace

int main() {
  const std::vector<flyx_block> b = blocks();
  flyx_model_desc d{};
  d.blocks = b.data();
  d.n_blocks = int32_t(b.size());
  const CaptureRules rules(d);
  test_projections(rules);
  test_malformed(rules);
  return flyx::test::finish("capture_rules_test");
}
