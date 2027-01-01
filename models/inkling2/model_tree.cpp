// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/inkling2/model_tree.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/op_sizing.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::inkling2 {
namespace {

using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::TokenIds;
namespace op_sizing = interfaces::op_sizing;

}  // namespace

ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec, const flyx_model_desc& desc) {
  common::ModelTreeBuilder tb;
  const int H = spec.hidden;

  ModuleNode root = tb.make_node("Inkling-2", ModuleKind::model);
  root.dims.hidden = H;
  root.dims.vocab = spec.vocab_unpadded;
  root.inputs.push_back({"tokens", TokenIds{0, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
  root.outputs.push_back(
      {"probabilities", Probabilities{spec.vocab_unpadded, FLYX_DT_F32}, ObjectKind::row_result, false, 0});

  // 1. Embed leaf
  root.children.push_back(tb.make_embed(H, spec.vocab_padded, spec.embed_bytes));

  // Helper: build one physical Layer node -> Attention leaf + MoE composite (with E per-expert leaves).
  auto build_layer = [&](const PhysicalLayerSpec& ls, bool in_loop) -> ModuleNode {
    const int p = ls.physical_layer;
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.loop_rank = in_loop ? spec.gate_rank : 0;

    // Attention leaf
    ModuleNode attn = tb.make_node(lp + ".attention", ModuleKind::attention, p);
    attn.dims.pushes_residual = ls.res_push;
    common::ModelTreeBuilder::add_dense_weights(attn, lp + " attn dense", ls.attn_dense_bytes);

    KvCache kv;
    kv.n_kv = ls.n_kv;
    kv.head_dim = ls.head_dim;
    kv.window = ls.window;
    kv.ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
    kv.allow_scaled = true;  // RelAttnBlock supports FP8 K/V on both global and SWA layers
    common::ModelTreeBuilder::add_kv_states(attn, kv, /*attach_rebuildable_draft_2bit=*/true);

    const int channels = 2 * ls.n_kv * ls.head_dim + 2 * H;
    common::ModelTreeBuilder::add_recurrent_state(attn, "shortconv", RecurrentState{channels, ls.conv, FLYX_DT_F32});

    attn.inputs.push_back({"hidden_in", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    attn.outputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    if (in_loop) {
      attn.outputs.push_back({"loop_msg_ffn", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 3});
    }
    layer.children.push_back(std::move(attn));

    // MoE composite node with per-expert child leaves
    ModuleNode moe = tb.make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.n_experts = ls.n_experts;
    moe.dims.top_k = ls.top_k;

    common::ModelTreeBuilder::add_dense_weights(moe, lp + " moe dense", ls.moe_dense_bytes, 1);

    moe.inputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    moe.outputs.push_back({"hidden_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    tb.add_packed_experts(moe, p, lp, ls.n_experts, ls.top_k, ls.expert_bytes, ls.expert_dtype, ls.expert_prior);

    layer.children.push_back(std::move(moe));
    return layer;
  };

  // 2. Prelude sequence [0 .. core_start)
  {
    ModuleNode prelude = tb.make_node("prelude", ModuleKind::sequence);
    for (int p = 0; p < spec.core_start && p < int(spec.layers.size()); ++p) {
      prelude.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(prelude));
  }

  // 3. CoreLoop [core_start .. core_end) x n_passes
  {
    ModuleNode loop = tb.make_node("core_loop", ModuleKind::loop);
    loop.iterations = std::max(spec.n_passes, 1);
    for (int p = spec.core_start; p < spec.core_end && p < int(spec.layers.size()); ++p) {
      loop.children.push_back(build_layer(spec.layers[size_t(p)], true));
    }
    root.children.push_back(std::move(loop));
  }

  // 4. Coda sequence [core_end .. n_phys)
  {
    ModuleNode coda = tb.make_node("coda", ModuleKind::sequence);
    for (int p = spec.core_end; p < int(spec.layers.size()); ++p) {
      coda.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(coda));
  }

  // 5. Optional drafter leaf
  ModuleNode dr;
  if (drafters::paged_drafter_node(desc, tb, &dr)) {
    common::ModelTreeBuilder::add_feature_taps(dr, H, spec.taps);
    dr.outputs.push_back({"draft_tokens", TokenIds{dr.dims.top_k, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
    root.children.push_back(std::move(dr));
  }

  // 6. Head leaf
  root.children.push_back(tb.make_head(H, spec.vocab_unpadded, spec.head_bytes, spec.head_tied));
  return root;
}

GeneratedManifest generate_manifest(const ModuleNode& tree, const ManifestRequest& req, const ManifestGenOptions& opts) {
  const int H = tree.dims.hidden;
  // Inkling-2's own edges alone (AttnRes bank, loop_in, ShortConv pending carry).
  common::ManifestHooks hooks;
  hooks.recurrent_state_label = "ShortConv";

  hooks.compute_edges = [H](const common::UnfoldedTree& ut, const ManifestRequest& r,
                                         common::ManifestDataflowEdges* edges) {
    const int V = int(ut.visits.size());
    edges->has_pending_post_conv =
        (r.phase != ManifestPhase::prefill) && r.round_rows <= FLYX_MAX_ROWS && H <= 5120;

    std::vector<int> res, loop_bank;
    int prelude_n = 0, loop_out = -1;
    for (int v = 0; v < V; ++v) {
      const common::UnfoldedVisit& uv = ut.visits[size_t(v)];
      if (uv.is_loop_prelude) prelude_n = int(res.size());
      if (uv.is_loop_next) {
        const int skip = prelude_n + 1;
        loop_bank.assign(res.begin() + std::min<size_t>(size_t(skip), res.size()), res.end());
        loop_out = v;
        res.resize(size_t(prelude_n));
      }
      edges->input_of[size_t(v)] = uv.is_loop_next ? ut.core_start_visit : v;
      if (uv.attn_node && uv.attn_node->dims.pushes_residual) res.push_back(edges->input_of[size_t(v)]);
      edges->attn_extra_reads[size_t(v)] = res;
      if (uv.active_loop_rank > 0) {
        auto& dst = edges->attn_extra_reads[size_t(v)];
        dst.insert(dst.end(), loop_bank.begin(), loop_bank.end());
        if (loop_out >= 0) dst.push_back(loop_out);
      }
    }
    edges->head_extra_reads = res;
  };

  return common::generate_tree_manifest(tree, req, opts, &hooks);
}

}  // namespace flyx::models::inkling2
