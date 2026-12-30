// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>

#include "flyx/backend_abi.h"

namespace flyx::backends {

// The linears of a target block that the CUDA binder always runs as one GEMM, their rows stacked in this order:
// attention q|k|v and its indexer's q|k (a DSA indexer's k after v instead: its q reads a LayerNorm of the block's
// input), an MLP's gate|up, a gated delta net's qkv|z|b|a (q|k|v|z|b|a where its q, k and v are apart), a
// Mamba-2 mixer's x|z|dt, an MoE's shared expert gate|up (a gateless one's up is alone in its GEMM).  A stack of
// several formats is held in one (WeightLoader::lin_stack), so whatever sizes or mirrors the held weights (CUDA's
// preflight and AUTO, cpu_ref) reads every stack from here. Stacks the binder forms only when their members agree
// (can_stack) are not listed: they never hold a member otherwise than its file.
template <class Fn>
void for_each_target_stack(const flyx_block& b, Fn&& fn) {
  switch (b.kind) {
    case FLYX_BLOCK_ATTN: {  // a gate weight of its own (FLYX_GATE_SEPARATE) after k|v so q|k|v stay contiguous
      const bool dsa = b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA;
      const int key = dsa ? b.attn.index_k : -1;  // -1: no member (a stack takes the weights >= 0)
      if (b.attn.gate == FLYX_GATE_SEPARATE)
        fn(std::initializer_list<int>{b.attn.q, b.attn.k, b.attn.v, b.attn.gate_w, key});
      else
        fn(std::initializer_list<int>{b.attn.q, b.attn.k, b.attn.v, key});
      if (b.attn.has_indexer && !dsa) fn(std::initializer_list<int>{b.attn.index_q, b.attn.index_k});
      break;
    }
    case FLYX_BLOCK_MLP:
      fn(std::initializer_list<int>{b.mlp.gate, b.mlp.up});
      break;
    case FLYX_BLOCK_GDN:  // q, k and v apart (qkv -1) in qkv's place
      if (b.gdn.rule == FLYX_GDN_RULE_SSM)
        fn(std::initializer_list<int>{b.gdn.qkv, b.gdn.z, b.gdn.b});
      else if (b.gdn.qkv < 0)
        fn(std::initializer_list<int>{b.gdn.q, b.gdn.k, b.gdn.v, b.gdn.z, b.gdn.b, b.gdn.a});
      else
        fn(std::initializer_list<int>{b.gdn.qkv, b.gdn.z, b.gdn.b, b.gdn.a});
      break;
    case FLYX_BLOCK_MOE:
      if (b.moe.has_shared && b.moe.shared_gate >= 0)
        fn(std::initializer_list<int>{b.moe.shared_gate, b.moe.shared_up});
      break;
    default:
      break;
  }
}

// The form a stack of weights in several formats is held in (CUDA's WeightLoader::lin_stack, which quantizes the
// others into it, and whatever sizes or mirrors the held weights): that of most of its values, packed GGML blocks
// before NVFP4 before bf16 on a tie.  form_of(w): the form the backend's kernels take weight w in alone.
enum class StackForm { dense, fp4, blocks };

inline StackForm weight_form(const flyx_weight& w) {
  if (w.t->dtype == FLYX_DT_NVFP4 || w.t->dtype == FLYX_DT_GGML_NVFP4) return StackForm::fp4;
  return flyx_block_values(w.t->dtype) != 0 ? StackForm::blocks : StackForm::dense;
}

template <class Members, class FormOf>
StackForm stack_form(const flyx_weight* weights, int n_weights, const Members& ws, FormOf&& form_of) {
  uint64_t values_in[3] = {};
  for (const int w : ws) {
    if (w < 0 || w >= n_weights || !weights[w].t) continue;  // no member
    uint64_t values = 1;
    for (int i = 0; i < weights[w].t->ndim; ++i) values *= uint64_t(weights[w].t->shape[i]);
    values_in[int(form_of(w))] += values;
  }
  const auto [dense, fp4, blocks] = values_in;
  return blocks && blocks >= std::max(fp4, dense) ? StackForm::blocks
         : fp4 && fp4 >= dense                    ? StackForm::fp4
                                                  : StackForm::dense;
}

template <class Members>
StackForm stack_form(const flyx_model_desc& d, const Members& ws) {
  return stack_form(d.weights, d.n_weights, ws, [&](int w) { return weight_form(d.weights[w]); });
}

// Whether a stack (or a weight alone) takes NVFP4 inputs in prefill passes: held as NVFP4 planes, a member asking for
// them (the others are quantized into its planes and take its inputs).
template <class Members>
bool takes_nvfp4_inputs(const flyx_model_desc& d, const Members& ws) {
  return stack_form(d, ws) == StackForm::fp4 && std::any_of(std::begin(ws), std::end(ws), [&](int w) {
           return w >= 0 && w < d.n_weights && d.weights[w].activations == FLYX_ACT_NVFP4_BF16;
         });
}

}  // namespace flyx::backends
