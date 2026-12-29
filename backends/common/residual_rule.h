// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "backends/common/abi_checks.h"
#include "backends/common/target_stacks.h"
#include "core/interfaces/target_blocks.h"
#include "flyx/backend_abi.h"

namespace flyx::backends {

// Whether a model's prefill passes of more than FLYX_MAX_ROWS rows keep the residual in bf16 (docs/design/numerics.md,
// "The residual stream"), read from the description alone so that every backend rounds the same models' passes.  Every
// block of the target must read the rows and add to them as a GEMM of NVFP4 inputs does: its input stack and its
// output linear take NVFP4 inputs, and nothing works on the rows in float32 on the way:
//   - an adapter, a norm before the add, a layer scalar or per-layer stage, a QSA indexer, a hyper-connection's body;
//   - a gated delta product (more than one update, the gate before the norm, a norm per head);
//   - relative attention, experts, hyper-connections and PLE, whose rows stay float32.
// The rows embedded are the table's as they are (no scale, no norm); a table in GGML blocks decodes to float32.
inline bool residual_in_bf16(const flyx_model_desc& d) {
  using abi_checks::has_adapters;
  const std::vector<char> drafter = interfaces::drafter_layer_blocks(d);
  int adds = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (drafter[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    int out = -1;       // the linear whose product is added to the residual
    bool plain = true;  // nothing of the list above
    switch (b.kind) {
      case FLYX_BLOCK_EMBED:
        if (b.embed.has_norm || (b.embed.scale > 0.f && b.embed.scale != 1.f) || b.embed.table < 0 ||
            b.embed.table >= d.n_weights || !d.weights[b.embed.table].t ||
            weight_form(d.weights[b.embed.table]) == StackForm::blocks)
          return false;
        continue;
      case FLYX_BLOCK_GDN:
        out = b.gdn.out;
        plain = !has_adapters(b.gdn.lora, FLYX_GDN_LINS) && b.gdn.updates <= 1 && !b.gdn.gate_first &&
                !b.gdn.out_norm_heads;
        break;
      case FLYX_BLOCK_ATTN:
        out = b.attn.o;
        plain = !has_adapters(b.attn.lora, 4) && !has_adapters(&b.attn.gate_lora, 1) && !b.attn.has_indexer &&
                !b.attn.has_post_norm;
        break;
      case FLYX_BLOCK_MLP:
        out = b.mlp.down;
        plain = !has_adapters(b.mlp.lora, 3) && !b.mlp.body_only && b.mlp.act == FLYX_MOE_SWIGLU &&
                !b.mlp.has_post_norm && !b.mlp.has_out_scale && !b.mlp.has_per_layer;
        break;
      case FLYX_BLOCK_REL_ATTN:
      case FLYX_BLOCK_MOE:
      case FLYX_BLOCK_HC:
      case FLYX_BLOCK_PLE:
        return false;
      default:
        continue;  // adds to no residual of a text pass
    }
    for_each_target_stack(b, [&](std::initializer_list<int> in) { plain = plain && takes_nvfp4_inputs(d, in); });
    if (!plain || !takes_nvfp4_inputs(d, std::initializer_list<int>{out})) return false;
    ++adds;
  }
  return adds > 0;
}

}  // namespace flyx::backends
