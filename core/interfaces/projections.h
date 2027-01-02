// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The projections of a target's blocks whose inputs and outputs a prompt pass may copy (flyx_activation_capture):
// which a block has, and how wide.
#pragma once

#include <algorithm>
#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

struct Projection {
  int32_t in = 0, out = 0;
  const char* missing = nullptr;  // why the block has no such projection; null where it has
};

inline Projection no_projection(const char* why) { return {0, 0, why}; }

inline Projection projection(const flyx_attn_block& b, int32_t proj) {
  const int32_t q = b.n_heads * b.head_dim, kv = b.n_kv * b.head_dim;
  switch (proj) {
    case FLYX_PROJ_ATTN_Q: return {b.hidden, q};
    case FLYX_PROJ_ATTN_K:
      if (b.kv_shared) return no_projection("its K/V are another layer's");
      return {b.hidden, kv};
    case FLYX_PROJ_ATTN_V:
      if (b.kv_shared) return no_projection("its K/V are another layer's");
      if (b.v_from_k) return no_projection("its values are its keys");
      return {b.hidden, kv};
    case FLYX_PROJ_ATTN_O: return {q, b.hidden};
    case FLYX_PROJ_ATTN_GATE:
      if (b.gate == FLYX_GATE_NONE) return no_projection("its output has no gate");
      return {b.hidden, q};
    default: return no_projection("the block is attention");
  }
}

inline Projection projection(const flyx_gdn_block& b, int32_t proj) {
  const int32_t values = b.nv * b.dv;
  switch (proj) {
    case FLYX_PROJ_GDN_QKV: return {b.hidden, flyx_gdn_channels(&b)};
    case FLYX_PROJ_GDN_Z: return {b.hidden, values};
    case FLYX_PROJ_GDN_B: return {b.hidden, std::max(b.updates, 1) * b.nv};
    case FLYX_PROJ_GDN_A:
      if (b.rule == FLYX_GDN_RULE_SSM || b.a < 0) return no_projection("its decay reads no projection");
      return {b.hidden, b.nv};
    case FLYX_PROJ_GDN_OUT: return {values, b.hidden};
    default: return no_projection("the block is a gated delta net");
  }
}

inline Projection projection(const flyx_mlp_block& b, int32_t proj) {
  switch (proj) {
    case FLYX_PROJ_MLP_GATE:
      if (b.act == FLYX_MOE_RELU2 || b.gate < 0) return no_projection("its MLP has no gate");
      return {b.hidden, b.inter};
    case FLYX_PROJ_MLP_UP: return {b.hidden, b.inter};
    case FLYX_PROJ_MLP_DOWN: return {b.inter, b.hidden};
    default: return no_projection("the block is a dense MLP");
  }
}

// Block b's projection `proj` (flyx_proj_kind).
inline Projection projection(const flyx_block& b, int32_t proj) {
  switch (b.kind) {
    case FLYX_BLOCK_ATTN: return projection(b.attn, proj);
    case FLYX_BLOCK_GDN: return projection(b.gdn, proj);
    case FLYX_BLOCK_MLP: return projection(b.mlp, proj);
    default: return no_projection("a block of its kind shows none");
  }
}

}  // namespace flyx::interfaces
