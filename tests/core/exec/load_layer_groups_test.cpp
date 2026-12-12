// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The opening's target layers from a description and the prefix its adapters pin (core/exec/load_layer_groups.h):
//   * layers: a mixer, then its MLP; an MoE block's MLP beside its experts in its layer; an MTP drafter's blocks none;
//   * no adapter: no floor (a load without adapters plans as before);
//   * the floor ends past the last adapted layer, whichever of its blocks holds the adapter (its mixer or its MLP);
//   * a drafter's adapted block pins nothing; a plan counting other layers keeps every one.
// CPU only, headers only.
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <vector>

#include "core/exec/load_layer_groups.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr int H = 64, I = 128;

struct Desc {
  std::deque<flyx_tensor_view> tensors;
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;
  int w(std::initializer_list<int64_t> shape) {
    flyx_tensor_view t{};
    t.dtype = FLYX_DT_BF16;
    uint64_t n = 1;
    for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
    t.nbytes = 2 * n;
    tensors.push_back(t);
    weights.push_back({&tensors.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  }
  int attn(bool adapter) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_ATTN;
    b.attn.hidden = H, b.attn.n_heads = 2, b.attn.n_kv = 1, b.attn.head_dim = 32, b.attn.gate = FLYX_GATE_NONE;
    for (auto& l : b.attn.lora) l = {-1, -1, 0, 0.0f};
    if (adapter) b.attn.lora[FLYX_LIN_V] = {w({4, H}), w({32, 4}), 4, 1.0f};
    blocks.push_back(b);
    return int(blocks.size()) - 1;
  }
  int mlp(bool adapter) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    b.mlp.hidden = H, b.mlp.inter = I;
    for (auto& l : b.mlp.lora) l = {-1, -1, 0, 0.0f};
    if (adapter) b.mlp.lora[2] = {w({4, I}), w({H, 4}), 4, 1.0f};
    blocks.push_back(b);
    return int(blocks.size()) - 1;
  }
  flyx_model_desc view() const {
    flyx_model_desc d{};
    d.hidden = H;
    d.n_weights = int(weights.size());
    d.n_blocks = int(blocks.size());
    d.weights = weights.data();
    d.blocks = blocks.data();
    return d;
  }
};

// Four layers; `adapted_attn` / `adapted_mlp`: the layers whose mixer / MLP holds an adapter.  With `mtp`, an MTP
// drafter (an attention and an MLP block, both adapted) after them.
Desc model(std::initializer_list<int> adapted_attn, std::initializer_list<int> adapted_mlp, bool mtp = false) {
  Desc d;
  auto in = [](std::initializer_list<int> s, int l) {
    for (int x : s)
      if (x == l) return true;
    return false;
  };
  for (int l = 0; l < 4; ++l) {
    d.attn(in(adapted_attn, l));
    d.mlp(in(adapted_mlp, l));
  }
  if (mtp) {
    const int a = d.attn(true), m = d.mlp(true);
    flyx_block b{};
    b.kind = FLYX_BLOCK_MTP;
    b.mtp.attn = a, b.mtp.mlp = m;
    d.blocks.push_back(b);
  }
  return d;
}

}  // namespace

int main() {
  {
    const Desc dd = model({}, {});
    const flyx_model_desc d = dd.view();
    const auto groups = exec::load_layer_groups(d);
    check(groups.size() == 4 && groups[0].blocks == std::vector<int>{0, 1} && groups[3].blocks == std::vector<int>{6, 7},
          "a layer: its mixer, then its MLP");
    check(exec::adapter_resident_floor(d, 4) == 0, "no adapter: no layer pinned");
  }
  {
    const Desc dd = model({1}, {});
    check(exec::adapter_resident_floor(dd.view(), 4) == 2, "an adapter in layer 1's attention: layers 0 and 1 stay");
  }
  {
    const Desc dd = model({0}, {3});
    check(exec::adapter_resident_floor(dd.view(), 4) == 4, "an adapter in the last layer's MLP: every layer stays");
  }
  {
    const Desc dd = model({}, {}, /*mtp=*/true);
    const flyx_model_desc d = dd.view();
    check(exec::load_layer_groups(d).size() == 4, "an MTP drafter's blocks are no target layer");
    check(exec::adapter_resident_floor(d, 4) == 0, "a drafter's adapters pin no target layer");
  }
  {
    const Desc dd = model({1}, {});
    check(exec::adapter_resident_floor(dd.view(), 6) == 6, "a plan counting other layers: every layer stays");
  }
  return flyx::test::finish("load_layer_groups_test");
}
