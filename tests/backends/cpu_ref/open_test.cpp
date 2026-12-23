// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the float64 reference backend opens and refuses at open of an MLP or attention block, matching the CUDA backend
// (backends/cuda/loader/bind.cpp attention()/mlp(); regions/plan.cpp supported() for the MLP beside an MoE block's
// experts and for an attention block's adapters), so that the reference never runs a file the engine turns away:
// adapters (ABI 43, ABI 142) are allowed on SwiGLU MLPs (with or without a norm after down) and on attention blocks
// (including with a norm after o, separate gate_lora, and interleaved RoPE), while refused on an MLP with another
// activation, an out scale, a per-layer stage, body_only, or beside an MoE block's experts; gate_lora is refused
// without FLYX_GATE_SEPARATE; body_only is refused with a norm after o; and a layer scalar or per-layer stage is
// refused without the norm after down.  Each descriptor is made here: one block in float32, an MLP of 64 over 96 or an
// attention of two query heads and one K/V head of 32 over 64 (its K/V cache a state of its own), an adapter of rank 4
// on each of its linears where asked.  And what it reports of a model of several blocks once open (BesideExpertsModel).
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/backends/cpu_ref/one_block.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::cpu_ref::kHead;
using flyx::test::cpu_ref::kHidden;
using flyx::test::cpu_ref::kInter;
using flyx::test::cpu_ref::OneBlock;

// act a flyx_moe_act; adapters: one on gate, up and down; the stages ABI 91 adds, each where asked.
struct MlpModel : OneBlock {
  MlpModel(int act, bool adapters, bool post_norm = false, bool out_scale = false) {
    block.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = block.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = norm();
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.act = act;
    if (adapters) {
      const int in[3] = {kHidden, kHidden, kInter}, out[3] = {kInter, kInter, kHidden};
      for (int j = 0; j < 3; ++j) f.lora[j] = adapter(in[j], out[j]);
    }
    f.has_post_norm = post_norm;
    if (post_norm) f.post_norm = norm();
    f.has_out_scale = out_scale;
    if (out_scale) f.out_scale = tensor(1);
    done();
  }
};

// adapters: one on q, k, v and o; post_norm: a norm after o (Gemma's / Muse Glimmer's); separate_gate / gate_lora /
// interleaved / rot_dim: Muse Glimmer's separate gate weight, gate_lora, and interleaved RoPE (including NoPE rot_dim 0).
struct AttnModel : OneBlock {
  AttnModel(bool adapters, bool post_norm, int gate = FLYX_GATE_NONE, bool with_gate_lora = false,
            int rope_kind = FLYX_ROPE_PLAIN, int rot_dim = kHead, bool body_only = false) {
    block = make_attn();
    flyx_attn_block& a = block.attn;
    a.gate = gate;
    a.rope_kind = rope_kind;
    a.rot_dim = rot_dim;
    a.body_only = body_only;
    if (gate == FLYX_GATE_SEPARATE) {
      a.gate_w = tensor(2 * kHead, kHidden);
    } else if (gate != FLYX_GATE_NONE) {
      a.q = tensor(4 * kHead, kHidden);
      a.lora_gate = gate;
    }
    if (adapters) {
      const int q_out = (gate == FLYX_GATE_AFTER_Q || gate == FLYX_GATE_PER_HEAD) ? 4 * kHead : 2 * kHead;
      const int in[4] = {kHidden, kHidden, kHidden, 2 * kHead}, out[4] = {q_out, kHead, kHead, kHidden};
      for (int j = 0; j < 4; ++j) a.lora[j] = adapter(in[j], out[j]);
    }
    if (with_gate_lora) a.gate_lora = adapter(kHidden, 2 * kHead);
    a.has_post_norm = post_norm;
    if (post_norm) a.post_norm = norm();
    states.push_back(kv_state());
    done();
  }
};

// A target layer whose MoE block runs an MLP beside its experts (attention, that MLP, the experts), one that reads
// the first's K/V (attention, an MLP), and a kv-shared MTP drafter of one layer on that K/V: what the reference reports
// of its cold experts once open.  Opened, never run: an expert stack is a matrix here.
struct BesideExpertsModel : OneBlock {
  static constexpr int kVocab = 16, kExperts = 4;
  enum {
    kEmbed, kAttn, kMlp, kMoe, kReaderAttn, kReaderMlp, kTargetHead, kDraftAttn, kDraftMlp, kDraftHead, kDrafter,
    kBlocks
  };
  std::vector<flyx_block> blocks;

  flyx_block attention(bool shared) {  // shared: q only, reading the first's K/V; else v is k's projection (no v)
    flyx_block b = make_attn(/*own_k=*/!shared, /*own_v=*/false);
    b.attn.v_from_k = !shared;
    b.attn.kv_shared = shared;
    b.attn.has_post_norm = 1;
    b.attn.post_norm = norm();
    return b;
  }
  flyx_block mlp() {  // normed after down, as the MLP beside experts and a drafter's layer have it
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = b.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = norm();
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.act = FLYX_MOE_GELU_TANH;
    f.has_post_norm = 1;
    f.post_norm = norm();
    return b;
  }
  flyx_block head() {
    flyx_block b{};
    b.kind = FLYX_BLOCK_HEAD;
    b.head.hidden = kHidden;
    b.head.vocab = kVocab;
    b.head.norm = norm();
    b.head.w = tensor(kVocab, kHidden);
    return b;
  }
  explicit BesideExpertsModel(bool adapt_beside = false) {
    blocks.resize(kBlocks);
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kAttn] = attention(false);
    blocks[kMlp] = mlp();
    if (adapt_beside) {
      auto& bf = blocks[kMlp].mlp;
      bf.act = FLYX_MOE_SWIGLU;
      const int in[3] = {kHidden, kHidden, kInter}, out[3] = {kInter, kInter, kHidden};
      for (int j = 0; j < 3; ++j) bf.lora[j] = adapter(in[j], out[j]);
    }
    blocks[kMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = blocks[kMoe].moe;  // what open reads of it
    e.hidden = kHidden;
    e.inter = kInter;
    e.n_experts = kExperts;
    e.top_k = 2;
    e.norm = norm();
    e.router = tensor(kExperts, kHidden);
    e.gate_up = tensor(kExperts * 2 * kInter, kHidden);
    e.down = tensor(kExperts * kHidden, kInter);
    e.has_mlp = 1;
    e.mlp = kMlp;
    blocks[kReaderAttn] = attention(true);
    blocks[kReaderMlp] = mlp();
    blocks[kTargetHead] = head();
    blocks[kDraftAttn] = attention(true);
    blocks[kDraftMlp] = mlp();
    blocks[kDraftHead] = head();
    blocks[kDrafter].kind = FLYX_BLOCK_KV_SHARED_MTP;
    flyx_kv_shared_mtp_block& g = blocks[kDrafter].kv_shared_mtp;
    g.hidden = g.target_hidden = kHidden;
    g.vocab = kVocab;
    g.embed = kEmbed;
    g.pre_proj = tensor(kHidden, 2 * kHidden);
    g.post_proj = tensor(kHidden, kHidden);
    g.first_layer = kDraftAttn;
    g.layers = 1;
    g.head = kDraftHead;
    g.target_head = kTargetHead;
    g.centroids = g.token_order = -1;
    g.ring = 1;
    flyx_state kv{}, ring{};
    kv.kind = FLYX_STATE_KV;
    kv.layers = 1;
    kv.n_kv = 1;
    kv.head_dim = kHead;
    ring.kind = FLYX_STATE_RING;
    ring.width = kHidden;
    states = {kv, ring};
    done();
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
};

template <class Model>
struct Case {
  const char* what;
  Model model;
  std::string because;  // empty: it opens
};

}  // namespace

int main() {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err)) return std::fprintf(stderr, "cpu_ref: %s\n", err.c_str()), 1;
  // The reason it refuses the model, empty where it opens it.
  auto refusal = [&](const OneBlock& m) {
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&m.desc, &opts, &bm) != 0) return std::string(api->last_error());
    api->close(bm);
    return std::string();
  };
  auto run = [&](const auto& cases) {
    for (const auto& c : cases) {
      const std::string why = refusal(c.model);
      if (c.because.empty())
        check(why.empty(), std::string(c.what) + ": opens" + (why.empty() ? "" : " (refused: " + why + ")"));
      else
        check(why.find(c.because) != std::string::npos, std::string(c.what) + ": refused (" + why + ")");
    }
  };
  const std::string adapters = "adapters on an MLP block of another activation, an out scale, a per-layer stage or a body";
  const Case<MlpModel> mlps[] = {
      {"a SwiGLU MLP with adapters (Qwen's, Llama's)", MlpModel(FLYX_MOE_SWIGLU, true), ""},
      {"Gemma's MLP (GELU, normed after down, a layer scalar) without adapters",
       MlpModel(FLYX_MOE_GELU_TANH, false, true, true), ""},
      {"a GELU MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true), adapters},
      {"a SwiGLU MLP normed after down with adapters (Muse Glimmer's)", MlpModel(FLYX_MOE_SWIGLU, true, true), ""},
      {"a SwiGLU MLP normed after down with an out scale and adapters", MlpModel(FLYX_MOE_SWIGLU, true, true, true),
       adapters},
      {"Gemma's MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true, true, true), adapters},
      {"a layer scalar without the norm after down", MlpModel(FLYX_MOE_GELU_TANH, false, false, true),
       "an MLP block's layer scalar or per-layer stage without its norm after down"},
  };
  run(mlps);
  const Case<AttnModel> attns[] = {
      {"an attention block with adapters (Qwen's, Llama's)", AttnModel(true, false), ""},
      {"an attention block normed after o (Gemma's) without adapters", AttnModel(false, true), ""},
      {"an attention block normed after o with adapters (Muse Glimmer's)", AttnModel(true, true), ""},
      {"an attention body (body_only) normed after o", AttnModel(false, true, FLYX_GATE_NONE, false, FLYX_ROPE_PLAIN, kHead, true),
       "an attention body (body_only) with a norm after o"},
      {"separate gate + gate_lora + interleaved RoPE (sliding)",
       AttnModel(true, true, FLYX_GATE_SEPARATE, true, FLYX_ROPE_INTERLEAVED, kHead), ""},
      {"separate gate + gate_lora-only + interleaved RoPE (global NoPE rot_dim=0)",
       AttnModel(false, true, FLYX_GATE_SEPARATE, true, FLYX_ROPE_INTERLEAVED, 0), ""},
      {"gate_lora on ungated attention", AttnModel(false, false, FLYX_GATE_NONE, true),
       "gate_lora requires FLYX_GATE_SEPARATE"},
      {"gate_lora on fused-gate attention", AttnModel(false, false, FLYX_GATE_AFTER_Q, true),
       "gate_lora requires FLYX_GATE_SEPARATE"},
  };
  run(attns);
  {  // BesideExpertsModel with adapters on its beside-MLP: refused (MoE beside-MLP runs without adapters).
    const BesideExpertsModel adapted_beside(/*adapt_beside=*/true);
    const std::string why = refusal(adapted_beside);
    check(why.find("MLP beside its experts") != std::string::npos,
          "an MoE block's beside-MLP with adapters: refused (" + why + ")");
  }
  {
    const BesideExpertsModel model;
    const std::string what = "a layer with an MLP beside its experts, one on its K/V and a kv-shared MTP drafter";
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&model.desc, &opts, &bm) != 0) {
      check(false, what + ": opens (refused: " + api->last_error() + ")");
    } else {
      // ABI 112: no layer of the reference splits its experts between devices: it reports none, and refuses a plan
      // that hands the CPU cold experts while still taking the same plan without that.
      uint32_t caps[4] = {7u, 7u, 7u, 7u}, n_layers = 9u;
      check(api->cold_layer_caps && api->cold_layer_caps(bm, caps, 4, &n_layers) == 0 && n_layers == 0 &&
                caps[0] == 0 && caps[1] == 0 && caps[2] == 0 && caps[3] == 0,
            what + ": cold_layer_caps reports no layer with cold experts");
      flyx_res_object experts{};
      experts.kind = FLYX_RES_OBJ_EXPERT_GROUP;
      experts.owner_kind = FLYX_RES_OWNER_LAYER;
      experts.keep = FLYX_RES_KEEP_HOST_READ;
      experts.compute_target = FLYX_RES_COMPUTE_CPU;
      experts.name = "L0.experts";
      experts.bytes = experts.max_bytes = 4096;
      flyx_res_pass_plan plan{};
      plan.struct_size = uint32_t(sizeof(plan));
      plan.objects = &experts;
      plan.n_objects = 1;
      check(api->enter_decode(bm, &plan) != 0 &&
                std::string(api->last_error()).find("CPU cold experts") != std::string::npos,
            what + ": a plan handing the CPU cold experts is refused");
      experts.compute_target = FLYX_RES_COMPUTE_GPU_HOST_READ;
      check(api->enter_decode(bm, &plan) == 0, what + ": the same plan on the GPU's path is taken");
      api->close(bm);
    }
  }
  return flyx::test::finish("cpu_ref_open_test");
}
