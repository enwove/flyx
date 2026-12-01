// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>
#include <initializer_list>

#include "flyx/backend_abi.h"

namespace flyx::backends {

inline bool same_hadamard(const flyx_weight& a, const flyx_weight& b) {
  if (a.hadamard_block != b.hadamard_block || a.hadamard_flags != b.hadamard_flags) return false;
  if (a.hadamard_block == 0) return true;
  if (a.hadamard_signs == b.hadamard_signs) return true;
  if (!a.hadamard_signs || !b.hadamard_signs) return false;
  if (!a.t || !b.t || a.t->ndim != 2 || b.t->ndim != 2 || a.t->shape[1] != b.t->shape[1]) return false;
  return std::memcmp(a.hadamard_signs, b.hadamard_signs, size_t(a.t->shape[1])) == 0;
}

// The linears of a target block that the CUDA binder runs as one GEMM, their rows stacked in this order:
// attention q|k|v and its indexer's q|k, an MLP's gate|up, a gated delta net's qkv|z|b|a (or qkv|z and b|a
// separately when their Hadamard rotation specs differ, e.g. PrismML Bonsai), an MoE's shared expert gate|up.
// A stack of several formats is held in one (WeightLoader::lin_stack), so whatever sizes or mirrors the held
// weights (CUDA's preflight and AUTO, cpu_ref) reads every stack from here. Stacks the binder forms only when
// their members agree (can_stack) are not listed: they never hold a member otherwise than its file.
template <class Fn>
void for_each_target_stack(const flyx_block& b, const flyx_weight* weights, Fn&& fn) {
  auto same = [&](int x, int y) { return !weights || same_hadamard(weights[x], weights[y]); };
  switch (b.kind) {
    case FLYX_BLOCK_ATTN:
      if (same(b.attn.q, b.attn.k) && same(b.attn.q, b.attn.v))
        fn(std::initializer_list<int>{b.attn.q, b.attn.k, b.attn.v});
      if (b.attn.has_indexer) fn(std::initializer_list<int>{b.attn.index_q, b.attn.index_k});
      break;
    case FLYX_BLOCK_MLP:
      if (same(b.mlp.gate, b.mlp.up)) fn(std::initializer_list<int>{b.mlp.gate, b.mlp.up});
      break;
    case FLYX_BLOCK_GDN:
      if (same(b.gdn.qkv, b.gdn.z) && same(b.gdn.qkv, b.gdn.b) && same(b.gdn.qkv, b.gdn.a)) {
        fn(std::initializer_list<int>{b.gdn.qkv, b.gdn.z, b.gdn.b, b.gdn.a});
      } else if (same(b.gdn.qkv, b.gdn.z) && same(b.gdn.b, b.gdn.a)) {
        fn(std::initializer_list<int>{b.gdn.qkv, b.gdn.z});
        fn(std::initializer_list<int>{b.gdn.b, b.gdn.a});
      }
      break;
    case FLYX_BLOCK_MOE:
      if (b.moe.has_shared) fn(std::initializer_list<int>{b.moe.shared_gate, b.moe.shared_up});
      break;
    default:
      break;
  }
}

}  // namespace flyx::backends
