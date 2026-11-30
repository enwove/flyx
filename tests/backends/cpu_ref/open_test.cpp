// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the float64 reference backend refuses at open of an MLP block, as the CUDA backend's bind refuses it
// (backends/cuda/loader/bind.cpp mlp(), regions/plan.cpp for the MLP beside an MoE block's experts), so that the
// reference never runs a file the engine turns away: adapters (ABI 43) on any MLP but a plain one (SwiGLU added as it
// is), and a layer scalar or a per-layer stage without the norm after down.  Each descriptor is made here: one MLP
// block of 64 over 96 in float32, an adapter of rank 4 on each of its linears where asked.
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;

constexpr int kHidden = 64, kInter = 96, kRank = 4;

// A model of one MLP block: its weights float32 tensors of small values.
struct MlpModel {
  std::vector<std::vector<float>> data;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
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

  // act a flyx_moe_act; adapters: one on gate, up and down; the stages ABI 63 adds, each where asked.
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
      for (int j = 0; j < 3; ++j) f.lora[j] = flyx_lora{tensor(kRank, in[j]), tensor(out[j], kRank), kRank, 0.5f};
    }
    f.has_post_norm = post_norm;
    if (post_norm) f.post_norm = norm();
    f.has_out_scale = out_scale;
    if (out_scale) f.out_scale = tensor(1);
    for (size_t i = 0; i < views.size(); ++i) {  // every tensor made: none moves now
      views[i].data = data[i].data();
      views[i].nbytes = data[i].size() * sizeof(float);
    }
    for (const flyx_tensor_view& v : views) weights.push_back(flyx_weight{&v, nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    desc.hidden = kHidden;
    desc.vocab = 16;
    desc.n_weights = int(weights.size());
    desc.weights = weights.data();
    desc.n_blocks = 1;
    desc.blocks = &block;
  }
  MlpModel(const MlpModel&) = delete;  // desc points into it
  MlpModel& operator=(const MlpModel&) = delete;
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
  auto refusal = [&](const MlpModel& m) {
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&m.desc, &opts, &bm) != 0) return std::string(api->last_error());
    api->close(bm);
    return std::string();
  };
  const std::string adapters = "adapters on an MLP block of another activation, a post-norm or an out scale";
  struct Case {
    const char* what;
    MlpModel model;
    std::string because;  // empty: it opens
  };
  const Case cases[] = {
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
  for (const Case& c : cases) {
    const std::string why = refusal(c.model);
    if (c.because.empty())
      check(why.empty(), std::string(c.what) + ": opens" + (why.empty() ? "" : " (refused: " + why + ")"));
    else
      check(why.find(c.because) != std::string::npos, std::string(c.what) + ": refused (" + why + ")");
  }
  return flyx::test::finish("cpu_ref_open_test");
}
