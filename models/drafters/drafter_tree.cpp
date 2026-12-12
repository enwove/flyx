// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/drafters/drafter_tree.h"

#include <algorithm>
#include <string>

#include "models/common/decoder_tree.h"

namespace flyx::models::drafters {

using namespace interfaces;
using op_sizing::GenericWorkspaceDims;

void widen_workspace(const flyx_model_desc& d, GenericWorkspaceDims* out) {
  GenericWorkspaceDims& ws = *out;
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_MTP) {
      ws.has_mtp = true;
      ws.k_max = std::max(ws.k_max, 2 * d.hidden);
    } else if (blk.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = blk.kv_shared_mtp;
      ws.has_mtp = true;
      ws.k_max = std::max({ws.k_max, 2 * g.target_hidden, g.hidden});
      if (g.float_weights == FLYX_DRAFT_WEIGHTS_Q8) ws.q8_parts = true;
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      const auto& e = blk.eagle4;
      const int eq = e.n_heads * e.head_dim;
      const int ekv = e.n_kv * e.head_dim;
      const int en_in = eq + 2 * ekv;
      ws.has_mtp = true;
      ws.has_feats = true;
      ws.proj = std::max({ws.proj, en_in, 2 * e.inter});
      ws.act = std::max({ws.act, en_in, eq, e.inter});
      ws.q = std::max(ws.q, eq);
      ws.n_heads = std::max(ws.n_heads, e.n_heads);
      ws.head_dim = std::max(ws.head_dim, e.head_dim);
      ws.k_max = std::max({ws.k_max, 2 * e.hidden, eq, e.inter, e.n_taps * e.target_hidden, e.cand_rank});
      if (e.float_weights == FLYX_DRAFT_WEIGHTS_Q8) ws.q8_parts = true;
    } else if (blk.kind == FLYX_BLOCK_DFLASH2) {
      const auto& df = blk.dflash2;
      ws.has_feats = true;
      ws.cx = std::max(ws.cx, df.hidden);
      ws.ckv = std::max(ws.ckv, df.layers * 2 * df.n_kv * df.head_dim);
      ws.k_max = std::max({ws.k_max, df.hidden, df.inter, df.n_heads * df.head_dim, df.n_taps * d.hidden});
      if (df.q8_weights || df.sel_rank == 0 || df.draft_from == 0) ws.q8_parts = true;
    } else if (blk.kind == FLYX_BLOCK_DSPINE) {
      const auto& sp = blk.dspine;
      ws.has_feats = true;
      ws.cx = std::max(ws.cx, sp.hidden);
      ws.ckv = std::max(ws.ckv, sp.layers * 2 * sp.n_kv * sp.head_dim);
      ws.k_max =
          std::max({ws.k_max, sp.hidden, sp.inter, sp.n_heads * sp.head_dim, sp.n_taps * d.hidden, sp.code, sp.rank});
      if (sp.float_weights == FLYX_DRAFT_WEIGHTS_Q8) ws.q8_parts = true;
    } else if (blk.kind == FLYX_BLOCK_DSPARK) {
      const auto& sp = blk.dspark;
      ws.has_feats = true;
      ws.cx = std::max(ws.cx, sp.hidden);
      ws.ckv = std::max(ws.ckv, 2 * sp.n_kv * sp.head_dim);
      ws.k_max = std::max({ws.k_max, sp.hidden, sp.inter, sp.n_heads * sp.head_dim,
                           2 * sp.hidden + 2 * sp.markov_rank, sp.markov_rank});
    }
  }
}

// The node's dims as the manifest generator reads a drafter's (models/common/model_tree_builder.cpp): the widest
// layer's shape, n_experts its layers, top_k the rows of its block, shared_inter the vocabulary it scores, loop_rank
// DSpark's Markov rank and lora_rank the target rows it taps.
bool paged_drafter_node(const flyx_model_desc& d, const GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, ModuleNode* node) {
  auto align256 = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  auto bytes = [&](int wi) { return common::packed_weight_bytes(d, wi); };
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  bool any = false;
  uint64_t dr_bytes = 0;
  int stage_taps = 0;
  auto add_kv = [&](int n_kv, int head_dim, int window) {
    KvCache kv{};
    kv.n_kv = n_kv;
    kv.head_dim = head_dim;
    kv.window = window;
    kv.allow_fp8 = false;
    const int i = int(dr.states.size());
    dr.states.push_back({"drafter K/V " + std::to_string(i), kv, ObjectKind::kv_exact, true, i});
  };
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_DFLASH2) {
      const auto& df = blk.dflash2;
      any = true;
      dr.dims.hidden = std::max(dr.dims.hidden, df.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, df.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, df.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, df.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, df.inter);
      dr.dims.n_experts += df.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, df.block);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, vocab_out);
      stage_taps = std::max(stage_taps, df.n_taps);
      for (int w : {df.hidden_norm.w, df.norm.w, df.fc, df.sel_hid, df.sel_pred, df.sel_succ}) dr_bytes += bytes(w);
      if (df.layers > 0 && df.head_dim > 0) {
        dr_bytes += align256(uint64_t(df.layers) * uint64_t(df.head_dim) * sizeof(float)) +
                    2 * op_sizing::kBufferAlignBytes;
      }
      if (df.sel_rank > 0 && df.sel_hid < 0) {
        dr_bytes += align256(uint64_t(FLYX_MAX_ROWS) * uint64_t(df.sel_rank) * sizeof(float)) +
                    2 * op_sizing::kBufferAlignBytes;
      }
      for (int i = 0; i < df.layers; ++i) {
        const auto& l = d.blocks[df.first_layer + i].dflash2_layer;
        for (int w : {l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.attn_conv_base, l.mlp_conv_base, l.q, l.k,
                      l.v, l.o, l.gate, l.up, l.down, l.attn_conv_proj, l.mlp_conv_proj}) {
          dr_bytes += bytes(w);
        }
        // df.ctx packs a second stacked copy of each layer's K and V weights.
        dr_bytes += bytes(l.k) + bytes(l.v);
        add_kv(df.n_kv, df.head_dim, df.window);
      }
    } else if (blk.kind == FLYX_BLOCK_DSPARK) {
      const auto& sp = blk.dspark;
      any = true;
      dr.dims.hidden = std::max(dr.dims.hidden, sp.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, sp.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, sp.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, sp.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, sp.inter);
      dr.dims.n_experts += sp.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, sp.block);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, sp.vocab_out > 0 ? sp.vocab_out : vocab_out);
      dr.dims.loop_rank = std::max(dr.dims.loop_rank, sp.markov_rank);
      for (int w : {sp.tok_norm.w, sp.norm.w, sp.markov_ctx_norm.w, sp.mask_embd, sp.markov_ctx_mix, sp.markov_w1,
                    sp.markov_w2, sp.markov_w2_b, sp.joint_proj, sp.joint_proj_b}) {
        dr_bytes += bytes(w);
      }
      for (int i = 0; i < sp.layers; ++i) {
        const auto& l = d.blocks[sp.first_layer + i].dspark_layer;
        for (int w : {l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.k_ctx_norm.w, l.ctx_norm.w, l.ctx_mix, l.q,
                      l.k, l.v, l.o, l.k_ctx, l.v_ctx, l.gate, l.up, l.down}) {
          dr_bytes += bytes(w);
        }
        add_kv(sp.n_kv, sp.head_dim, l.window);
      }
    }
  }
  if (!any) return false;
  dr.dims.lora_rank = stage_taps;
  WeightBlock dw;
  dw.name = "drafter weights";
  dw.kind = ObjectKind::drafter_weights;
  dw.bytes = dr_bytes;
  dw.dtype = ws.q8_parts ? FLYX_DT_GGML_Q8_0 : embed_dtype;
  dr.weights.push_back(std::move(dw));
  dr.scratch_fn = [ws, stage_taps](int rows, bool) -> std::vector<WorkspaceOp> {
    const uint64_t b = op_sizing::drafter_context_workspace_bytes(rows, ws, stage_taps);
    return {{"context", b, {{"context", b}}}};
  };
  *node = std::move(dr);
  return true;
}

}  // namespace flyx::models::drafters
