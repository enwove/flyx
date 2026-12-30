// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which models keep a prefill pass's residual in bf16 (backends/common/residual_rule.h) and the form a stack of several
// formats is held in (backends/common/target_stacks.h), on descriptions built here.  Both backends read them, so a case
// here holds for cpu_ref and CUDA alike.
// CPU only, headers only.
#include <deque>
#include <string>
#include <vector>

#include "backends/common/residual_rule.h"
#include "backends/common/target_stacks.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

namespace {

using flyx::backends::residual_in_bf16;
using flyx::backends::stack_form;
using flyx::backends::StackForm;
using flyx::test::check;

constexpr int H = 128;

// A description of NVFP4 weights with NVFP4 inputs: an embedding, a gated delta net, an attention and an MLP.
struct Model {
  std::deque<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;

  int weight(int dtype, int rows = H, int activations = FLYX_ACT_FORMAT) {
    flyx_tensor_view v{};
    v.name = "w";
    v.dtype = dtype;
    v.ndim = 2;
    v.shape[0] = rows;
    v.shape[1] = H;
    views.push_back(v);
    flyx_weight w{};
    w.t = &views.back();
    w.activations = activations;
    weights.push_back(w);
    return int(weights.size()) - 1;
  }
  int fp4(int rows = H) { return weight(FLYX_DT_NVFP4, rows, FLYX_ACT_NVFP4_BF16); }
  void hold(int w, int dtype) {
    views[size_t(w)].dtype = dtype;
    weights[size_t(w)].activations = FLYX_ACT_FORMAT;
  }

  flyx_block& add(int kind) {
    flyx_block b{};
    b.kind = kind;
    blocks.push_back(b);
    return blocks.back();
  }
  void attention() {
    flyx_attn_block& a = add(FLYX_BLOCK_ATTN).attn;
    a.q = fp4(), a.k = fp4(), a.v = fp4(), a.o = fp4();
    a.gate_w = a.index_q = a.index_k = -1;
  }
  void mlp() {
    flyx_mlp_block& f = add(FLYX_BLOCK_MLP).mlp;
    f.gate = fp4(), f.up = fp4(), f.down = fp4();
    f.act = FLYX_MOE_SWIGLU;
  }

  Model() {
    add(FLYX_BLOCK_EMBED).embed.table = weight(FLYX_DT_BF16);
    flyx_gdn_block& g = add(FLYX_BLOCK_GDN).gdn;
    g.qkv = fp4(3 * H), g.z = fp4(), g.b = fp4(4), g.a = fp4(4), g.out = fp4();
    g.q = g.k = g.v = -1;
    attention();
    mlp();
  }

  flyx_model_desc desc() const {
    flyx_model_desc d{};
    d.hidden = H;
    d.weights = const_cast<flyx_weight*>(weights.data());
    d.n_weights = int(weights.size());
    d.blocks = const_cast<flyx_block*>(blocks.data());
    d.n_blocks = int(blocks.size());
    return d;
  }
  flyx_embed_block& embed() { return blocks[0].embed; }
  flyx_gdn_block& gdn() { return blocks[1].gdn; }
  flyx_attn_block& attn() { return blocks[2].attn; }
  flyx_mlp_block& ffn() { return blocks[3].mlp; }
};

// The answer for the model as `change` leaves it.
template <class Change>
bool bf16_with(Change&& change) {
  Model m;
  change(m);
  return residual_in_bf16(m.desc());
}

void stacks() {
  Model m;
  const int fp4 = m.fp4(H), bf16 = m.weight(FLYX_DT_BF16, H / 2), q5 = m.weight(FLYX_DT_GGML_Q5_K, H);
  auto form = [&](std::vector<int> ws) { return stack_form(m.desc(), ws); };
  check(form({fp4, bf16}) == StackForm::fp4, "NVFP4 beside fewer bf16 values: NVFP4");
  check(form({fp4, bf16, bf16, bf16}) == StackForm::dense, "  beside more of them: bf16");
  check(form({fp4, q5}) == StackForm::blocks, "a tie of blocks and NVFP4: blocks");
  check(form({bf16, bf16, fp4}) == StackForm::fp4, "a tie of NVFP4 and bf16: NVFP4");
  check(form({-1, bf16, -1}) == StackForm::dense && form({-1}) == StackForm::dense, "members a block has not: none");
}

void residual() {
  check(bf16_with([](Model&) {}), "every linear of NVFP4 inputs, a bf16 table: bf16");

  // Where the backends' own rules answered apart
  check(bf16_with([](Model& m) { m.hold(m.embed().table, FLYX_DT_F32); }), "a float32 table is held as bf16: bf16");
  check(bf16_with([](Model& m) { m.hold(m.embed().table, FLYX_DT_F16); }), "  a binary16 one too");
  check(!bf16_with([](Model& m) {
          for (int w : {m.attn().q, m.attn().k, m.attn().v}) m.hold(w, FLYX_DT_BF16);
        }),
        "an attention's q, k and v of float inputs beside an NVFP4 o: float32");
  check(!bf16_with([](Model& m) {
          for (int w : {m.ffn().gate, m.ffn().up}) m.hold(w, FLYX_DT_BF16);
        }),
        "an MLP's gate and up of float inputs beside an NVFP4 down: float32");
  check(bf16_with([](Model& m) { m.hold(m.gdn().b, FLYX_DT_BF16); }),
        "a gated delta net's small b in bf16 joins its stack's NVFP4 planes: bf16");
  check(!bf16_with([](Model& m) {
          m.hold(m.gdn().qkv, FLYX_DT_BF16);
        }),
        "its qkv in bf16, most of the stack: float32");

  // What works on the rows in float32
  check(!bf16_with([](Model& m) { m.hold(m.embed().table, FLYX_DT_GGML_Q8_0); }), "a table of GGML blocks: float32");
  check(!bf16_with([](Model& m) { m.embed().scale = 11.f; }), "a scaled embedding: float32");
  check(bf16_with([](Model& m) { m.embed().scale = 1.f; }), "  scaled by 1: bf16");
  check(!bf16_with([](Model& m) { m.embed().has_norm = 1; }), "a normed embedding: float32");
  check(!bf16_with([](Model& m) { m.hold(m.attn().o, FLYX_DT_BF16); }), "an o of float inputs: float32");
  check(!bf16_with([](Model& m) { m.attn().lora[3].rank = 8; }), "an adapter on o: float32");
  check(!bf16_with([](Model& m) { m.attn().gate_lora.rank = 8; }), "an adapter on the gate: float32");
  check(!bf16_with([](Model& m) { m.attn().has_post_norm = 1; }), "a norm after o: float32");
  check(!bf16_with([](Model& m) { m.attn().has_indexer = 1; }), "an indexer: float32");
  check(!bf16_with([](Model& m) { m.ffn().act = FLYX_MOE_GELU_TANH; }), "a GELU MLP: float32");
  check(!bf16_with([](Model& m) { m.ffn().body_only = 1; }), "a hyper-connection's MLP: float32");
  check(!bf16_with([](Model& m) { m.gdn().updates = 2; }), "a gated delta product: float32");
  check(!bf16_with([](Model& m) { m.add(FLYX_BLOCK_MOE); }), "experts: float32");
  check(!bf16_with([](Model& m) {
          for (flyx_weight& w : m.weights) w.activations = FLYX_ACT_FORMAT;
        }),
        "NVFP4 weights of bf16 inputs: float32");

  // A drafter's layers add to no residual of the target
  auto mtp = [](Model& m, bool named) {
    m.attention();
    const int attn = int(m.blocks.size()) - 1;
    m.hold(m.blocks.back().attn.o, FLYX_DT_BF16);
    m.mlp();
    flyx_mtp_block& t = m.add(FLYX_BLOCK_MTP).mtp;
    t.attn = named ? attn : 2;
    t.mlp = named ? attn + 1 : 3;
  };
  check(bf16_with([&](Model& m) { mtp(m, true); }), "an MTP layer in bf16: the target's residual is bf16 still");
  check(!bf16_with([&](Model& m) { mtp(m, false); }), "  the same blocks as the target's own: float32");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  stacks();
  residual();
  return flyx::test::finish("residual_rule_test");
}
