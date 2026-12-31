// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Every weight a block (blocks.h) holds, each field named once.  What goes over a block's weights goes through here:
// the addresses that move with a paged object (loader/bind.cpp collect_block_slab_fixups), the formats a pass's
// buffers are sized by (runtime/state.cpp row_needs).
#pragma once

#include <type_traits>
#include <variant>

#include "backends/cuda/blocks.h"

namespace flyx::cuda {

// `f` takes each Lin, ExpertMat, BlockMat and plain address (T*&; a norm's are addresses) of a block, bound or null.
// Not here: adapters, which have an allocation of their own (loader/adapters.h AdapterCarve), the 1-bit copies of a
// head (SignHead, runtime/paged/pack_sign_heads.cpp), the vision encoder's, and what a MoE block says of its paged
// experts.
template <class F>
struct WeightVisitor {
  F& f;

  template <class... Fields>
  void operator()(Fields&... fields) {
    (one(fields), ...);
  }

 private:
  template <class T>
  void one(T& x) {
    using V = std::remove_cv_t<T>;
    WeightVisitor& each = *this;
    if constexpr (std::is_array_v<V>) {
      for (auto& entry : x) one(entry);
    } else if constexpr (std::is_same_v<V, Norm>) {
      each(x.w);
    } else if constexpr (std::is_same_v<V, LayerNormW>) {
      each(x.w, x.b);
    } else if constexpr (std::is_same_v<V, LoopWeights>) {
      each(x.down, x.gain, x.forget, x.gain_forget);
    } else if constexpr (std::is_same_v<V, EmbedBlock>) {
      each(x.table, x.blk, x.norm);
    } else if constexpr (std::is_same_v<V, HeadBlock>) {
      each(x.norm, x.w, x.wb, x.wn, x.draft);
    } else if constexpr (std::is_same_v<V, AttnBlock>) {
      each(x.w_in, x.w_out, x.norm, x.q_norm, x.k_norm, x.post_norm, x.qkv_b, x.o_b, x.sinks, x.rope);
      each(x.index_in, x.index_w, x.index_q_norm, x.index_k_norm, x.iq_norm, x.ik_norm);
    } else if constexpr (std::is_same_v<V, GdnBlock>) {
      each(x.w_in, x.w_out, x.norm, x.gated, x.conv_w, x.conv_b, x.A_log, x.dt_bias, x.D);
    } else if constexpr (std::is_same_v<V, MlpBlock>) {
      each(x.w_gu, x.w_down, x.norm, x.post_norm, x.out_scale, x.w_pl_gate, x.w_pl_proj, x.pl_norm);
    } else if constexpr (std::is_same_v<V, PerLayerInputBlock>) {
      each(x.table, x.w_proj, x.norm);
    } else if constexpr (std::is_same_v<V, RelAttnBlock>) {
      each(x.w_qgr, x.w_q, x.w_gate, x.w_rel, x.w_k, x.w_v, x.w_o, x.w_sink, x.w_k_conv_proj, x.w_v_conv_proj);
      each(x.q_norm_in, x.k_norm_in, x.v_norm_in, x.rel_bias, x.q_clip_w, x.rel_clip_w);
      each(x.k_conv, x.v_conv, x.post_conv, x.res_query, x.loop_msg_query, x.loop_ctrl);
    } else if constexpr (std::is_same_v<V, MoeBlock>) {
      each(x.gate_up, x.up, x.down, x.act.bias, x.down_b, x.expert_scale);
      each(x.norm, x.router, x.router_in, x.router_bias, x.router_logit_b);
      each(x.latent_down, x.latent_up, x.latent_norm, x.shared_gu, x.shared_down, x.shared_router);
      each(x.post_conv, x.res_query, x.loop_ctrl, x.post_norm, x.out_norm, x.out_scale);
    } else if constexpr (std::is_same_v<V, HcBlock>) {
      each(x.norm, x.down, x.up, x.inject, x.down_inject, x.w_read, x.r_diag, x.w_side, x.w_write, x.side_norm);
    } else if constexpr (std::is_same_v<V, PleBlock>) {
      each(x.table, x.key, x.value, x.nk, x.nq, x.nc, x.conv);
    } else if constexpr (std::is_same_v<V, MtpBlock>) {
      each(x.norm_emb, x.norm_hidden, x.norm, x.side_norm, x.fc);
    } else if constexpr (std::is_same_v<V, KvSharedMtpBlock>) {
      each(x.pre_proj, x.post_proj, x.centroids, x.token_order);
    } else if constexpr (std::is_same_v<V, Eagle4Block>) {
      each(x.attn, x.mlp, x.fc_norm, x.in_norm, x.hidden_norm, x.norm, x.fc, x.cand_down, x.cand_up, x.head);
    } else if constexpr (std::is_same_v<V, DSpineBridge>) {
      each(x.codebook, x.packed, x.pv, x.gate_bias, x.write_t);
    } else if constexpr (std::is_same_v<V, DFlashBlock>) {
      each(x.fc, x.ctx, x.sel_hid, x.sel_pred, x.sel_succ, x.hidden_norm, x.norm, x.k_norms, x.unit_hid, x.dspine);
    } else if constexpr (std::is_same_v<V, DFlashLayer>) {
      each(x.norm, x.post_norm, x.q_norm, x.k_norm, x.w_qkv, x.w_o, x.w_gu, x.w_down);
      each(x.attn_proj, x.mlp_proj, x.attn_base, x.mlp_base, x.read, x.write);
    } else if constexpr (std::is_same_v<V, DSparkBlock>) {
      each(x.tok_norm, x.norm, x.markov_ctx_norm, x.mask_embd, x.markov_ctx_mix, x.joint_proj, x.joint_proj_b);
      each(x.markov_w1, x.markov_w1_blk, x.markov_w2, x.markov_w2_b);
    } else if constexpr (std::is_same_v<V, DSparkLayer>) {
      each(x.norm, x.post_norm, x.q_norm, x.k_norm, x.k_ctx_norm, x.ctx_norm, x.ctx_mix);
      each(x.w_qkv, x.w_q, x.w_k, x.w_v, x.w_o, x.w_ctx_kv, x.w_k_ctx, x.w_v_ctx, x.w_gu, x.w_gate, x.w_up, x.w_down);
    } else if constexpr (!std::is_same_v<V, VisionStemBlock> && !std::is_same_v<V, VitAttnBlock> &&
                         !std::is_same_v<V, VitMlpBlock> && !std::is_same_v<V, VisionMergeBlock>) {
      static_assert(std::is_same_v<V, Lin> || std::is_same_v<V, ExpertMat> || std::is_same_v<V, BlockMat> ||
                        std::is_pointer_v<V>,
                    "a block whose weights WeightVisitor does not name");
      f(x);
    }
  }
};

template <class B, class F>
void for_each_weight(B& block, F&& f) {
  std::visit([&](auto& b) { WeightVisitor<std::remove_reference_t<F>>{f}(b); }, block);
}

// Every address of a block's weights: a linear's planes, its rounds' values and its packed matrices one by one.
template <class B, class F>
void for_each_weight_address(B& block, F&& f) {
  const auto packed = [&](auto& m) { f(m.data), f(m.scales), f(m.e8); };
  for_each_weight(block, [&](auto& w) {
    using V = std::remove_cvref_t<decltype(w)>;
    if constexpr (std::is_same_v<V, Lin>) {
      f(w.w), f(w.q), f(w.s), f(w.rs), f(w.round.b16), f(w.round.f32);
      for (auto& m : w.blk) packed(m);
    } else if constexpr (std::is_same_v<V, ExpertMat>) {
      f(w.w), f(w.q), f(w.s), f(w.rs);
      packed(w.blk);
    } else if constexpr (std::is_same_v<V, BlockMat>) {
      packed(w);
    } else {
      f(w);
    }
  });
}

// Whether `pred` holds of one of a block's linears.
template <class Pred>
bool any_lin(const Block& block, Pred&& pred) {
  bool any = false;
  for_each_weight(block, [&](const auto& w) {
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(w)>, Lin>) any = any || pred(w);
  });
  return any;
}

}  // namespace flyx::cuda
