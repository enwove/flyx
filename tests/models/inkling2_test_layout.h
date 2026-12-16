// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared small synthetic Inkling-2 layout fixture for model-tree, manifest, and step-position tests.
#pragma once

#include "models/inkling2/manifest.h"

namespace flyx::test {

inline models::inkling2::Layout small_inkling_layout(bool drafter, bool push_every_pass = true,
                                                     bool all_parts_context = false) {
  models::inkling2::Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  L.dense_bytes.assign(5, 1000);
  L.expert_bytes.assign(5, 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    models::inkling2::VisitShape v;
    v.physical_layer = layer;
    v.pass = pass;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4, v.n_kv = 2, v.head_dim = 16, v.d_rel = 4, v.conv = 4;
    v.n_experts = 16, v.top_k = 2, v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, 0, true, 8, 0);
  visit(1, 0, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, pass, push_every_pass || pass == 0, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  if (drafter) {
    L.taps = {{3, false}, {9, true}};
    L.drafter.present = true;
    L.drafter.hidden = 64, L.drafter.n_heads = 4, L.drafter.n_kv = 2, L.drafter.head_dim = 16, L.drafter.inter = 64;
    L.drafter.layers = 2, L.drafter.block = 8, L.drafter.n_taps = 2, L.drafter.vocab_out = 100;
    L.drafter.window = {0, 16};
    L.drafter.parts = {{"drafter shared", 3000, true},
                       {"drafter layer 0", 2000, all_parts_context},
                       {"drafter layer 1", 2000, all_parts_context}};
  }
  return L;
}

}  // namespace flyx::test
