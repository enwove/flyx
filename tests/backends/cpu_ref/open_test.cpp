// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the float64 reference backend refuses at open of an MLP or attention block, as the CUDA backend refuses it
// (backends/cuda/loader/bind.cpp mlp(); regions/plan.cpp supported() for the MLP beside an MoE block's experts and
// for an attention block's adapters), so that the reference never runs a file the engine turns away: adapters (ABI
// 43) on any MLP but a plain one (SwiGLU added as it is) and on an attention block with a norm after o, and a layer
// scalar or a per-layer stage without the norm after down.  Each descriptor is made here: one block in float32, an
// MLP of 64 over 96 or an attention of two query heads and one K/V head of 32 over 64 (its K/V cache a state of its
// own), an adapter of rank 4 on each of its linears where asked.  And what it counts as a target layer once open
// (layer_ready), on a model of several blocks (BesideExpertsModel).
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;

constexpr int kHidden = 64, kInter = 96, kHead = 32, kRank = 4;

// A model of one block: its weights float32 tensors of small values.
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

// adapters: one on q, k, v and o; post_norm: a norm after o (Gemma's).
struct AttnModel : OneBlock {
  AttnModel(bool adapters, bool post_norm) {
    block.kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = block.attn;
    a.hidden = kHidden;
    a.n_heads = 2;
    a.n_kv = 1;
    a.head_dim = a.rot_dim = kHead;
    a.theta = 10000.0;
    a.norm = norm();
    a.q_norm = a.k_norm = flyx_norm{-1, 0, 0.0, 1e-6};
    a.q = tensor(2 * kHead, kHidden);
    a.k = tensor(kHead, kHidden);
    a.v = tensor(kHead, kHidden);
    a.o = tensor(kHidden, 2 * kHead);
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.kv = 0;
    if (adapters) {
      const int in[4] = {kHidden, kHidden, kHidden, 2 * kHead}, out[4] = {2 * kHead, kHead, kHead, kHidden};
      for (int j = 0; j < 4; ++j) a.lora[j] = adapter(in[j], out[j]);
    }
    a.has_post_norm = post_norm;
    if (post_norm) a.post_norm = norm();
    flyx_state kv{};
    kv.kind = FLYX_STATE_KV;
    kv.layers = 1;
    kv.n_kv = 1;
    kv.head_dim = kHead;
    states.push_back(kv);
    done();
  }
};

// A target layer whose MoE block runs an MLP beside its experts (attention, that MLP, the experts), one that reads
// the first's K/V (attention, an MLP), and a kv-shared MTP drafter of one layer on that K/V: what layer_ready counts
// as the target's layers, as the core's layer table and the CUDA backend count them, and that a layer is ready
// without the k or v its attention does not have.  Opened and counted, never run: an expert stack is a matrix here.
struct BesideExpertsModel : OneBlock {
  static constexpr int kVocab = 16, kExperts = 4;
  enum {
    kEmbed, kAttn, kMlp, kMoe, kReaderAttn, kReaderMlp, kTargetHead, kDraftAttn, kDraftMlp, kDraftHead, kDrafter,
    kBlocks
  };
  std::vector<flyx_block> blocks;

  flyx_block attention(bool shared) {  // shared: q only, reading the first's K/V; else v is k's projection (no v)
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
    a.k = shared ? -1 : tensor(kHead, kHidden);
    a.v = -1;
    a.v_from_k = !shared;
    a.o = tensor(kHidden, 2 * kHead);
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.kv = 0;
    a.kv_shared = shared;
    a.has_post_norm = 1;
    a.post_norm = norm();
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
  BesideExpertsModel() {
    blocks.resize(kBlocks);
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kAttn] = attention(false);
    blocks[kMlp] = mlp();
    blocks[kMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = blocks[kMoe].moe;  // what open and layer_ready read of it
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
  const std::string adapters = "adapters on an MLP block of another activation, a post-norm or an out scale";
  const Case<MlpModel> mlps[] = {
      {"a SwiGLU MLP with adapters (Qwen's, Llama's)", MlpModel(FLYX_MOE_SWIGLU, true), ""},
      {"Gemma's MLP (GELU, normed after down, a layer scalar) without adapters",
       MlpModel(FLYX_MOE_GELU_TANH, false, true, true), ""},
      {"a GELU MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true), adapters},
      {"a SwiGLU MLP normed after down with adapters (as the MLP beside an MoE block's experts)",
       MlpModel(FLYX_MOE_SWIGLU, true, true), adapters},
      {"Gemma's MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true, true, true), adapters},
      {"a layer scalar without the norm after down", MlpModel(FLYX_MOE_GELU_TANH, false, false, true),
       "an MLP block's layer scalar or per-layer stage without its norm after down"},
  };
  run(mlps);
  const Case<AttnModel> attns[] = {
      {"an attention block with adapters (Qwen's, Llama's)", AttnModel(true, false), ""},
      {"an attention block normed after o (Gemma's) without adapters", AttnModel(false, true), ""},
      {"an attention block normed after o with adapters", AttnModel(true, true),
       "adapters on an attention block with a norm after o"},
  };
  run(attns);
  {
    const BesideExpertsModel model;
    const std::string what = "a layer with an MLP beside its experts, one on its K/V and a kv-shared MTP drafter";
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&model.desc, &opts, &bm) != 0) {
      check(false, what + ": opens (refused: " + api->last_error() + ")");
    } else {
      check(flyx_backend_has_layer_ready(api) && api->layer_ready(bm, 0) == 1 && api->layer_ready(bm, 1) == 1 &&
                api->layer_ready(bm, 2) == 0,
            what + ": two target layers, each ready (the MLP in its experts' layer, no v where it is k's projection, "
                   "no k or v on another's K/V; the drafter's layer no target's)");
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
      flyx_resource_plan plan{};
      plan.struct_size = uint32_t(sizeof(plan));
      plan.phase = 1;
      plan.objects = &experts;
      plan.n_objects = 1;
      check(api->set_resource_plan(bm, &plan) != 0 &&
                std::string(api->last_error()).find("CPU cold experts") != std::string::npos,
            what + ": a plan handing the CPU cold experts is refused");
      experts.compute_target = FLYX_RES_COMPUTE_GPU_HOST_READ;
      check(api->set_resource_plan(bm, &plan) == 0, what + ": the same plan on the GPU's path is taken");
      api->close(bm);
    }
  }
  return flyx::test::finish("cpu_ref_open_test");
}
