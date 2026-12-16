// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Minimal synthetic float32 model builder shared by cpu_ref backend tests.
#pragma once

#include <cstdint>
#include <vector>

#include "include/flyx/backend_abi.h"

namespace flyx::test::cpu_ref {

constexpr int kHidden = 64, kInter = 96, kHead = 32, kRank = 4;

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

  static flyx_state kv_state(bool draft = false) {
    flyx_state s{};
    s.kind = FLYX_STATE_KV;
    s.draft = draft;
    s.layers = 1;
    s.n_kv = 1;
    s.head_dim = kHead;
    return s;
  }

  flyx_block make_attn(bool own_k = true, bool own_v = true) {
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
    a.k = own_k ? tensor(kHead, kHidden) : -1;
    a.v = own_v ? tensor(kHead, kHidden) : -1;
    a.o = tensor(kHidden, 2 * kHead);
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.kv = 0;
    return b;
  }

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

}  // namespace flyx::test::cpu_ref
