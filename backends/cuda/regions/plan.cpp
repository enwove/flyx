// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plans: which block a node runs, which blocks the kernels take, and the
// implementation of each node (the generic one or a fused override that fits);
// lower() resolves a program into a plan, forward() executes its nodes on a sequence (a prefill pass or a round).
#include "backends/cuda/kernels/inkling2_paged.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/split_round.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"
#include "ops/vision/ref.h"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace flyx::cuda {

std::string node_name(const flyx_node& n, const Block* b) {
  switch (n.kind) {
    case FLYX_NODE_RUN:
      if (std::holds_alternative<EmbedBlock>(*b)) return "embed";
      if (std::holds_alternative<GdnBlock>(*b)) return "gdn mixer";
      if (std::holds_alternative<AttnBlock>(*b)) return "attention mixer";
      if (std::holds_alternative<RelAttnBlock>(*b)) return "rel attention mixer";
      if (std::holds_alternative<MlpBlock>(*b)) return "mlp";
      if (std::holds_alternative<VisionStemBlock>(*b)) return "vision stem";
      if (std::holds_alternative<VitAttnBlock>(*b)) return "vit attention";
      if (std::holds_alternative<VitMlpBlock>(*b)) return "vit mlp";
      if (std::holds_alternative<VisionMergeBlock>(*b)) return "vision merge";
      if (std::holds_alternative<MoeBlock>(*b)) return "moe";
      if (std::holds_alternative<HcBlock>(*b)) return "hc";
      if (std::holds_alternative<PleBlock>(*b)) return "ple";
      if (std::holds_alternative<PerLayerInputBlock>(*b)) return "per-layer inputs";
      return "head + choose";
    case FLYX_NODE_TAP: return "tap";
    case FLYX_NODE_DRAFT:
      if (std::holds_alternative<DvBlock>(*b)) return "dv tree";
      if (std::holds_alternative<DSparkBlock>(*b)) return "dspark block";
      if (const auto* d = std::get_if<DFlashBlock>(b)) return std::string(d->name()) + " block";
      if (std::holds_alternative<Eagle4Block>(*b)) return "eagle4 draft";
      if (std::holds_alternative<KvSharedMtpBlock>(*b)) return "kv-shared mtp draft";
      return "mtp draft";
    case FLYX_NODE_CONTEXT:
      if (std::holds_alternative<DvBlock>(*b)) return "dv canvas";
      if (std::holds_alternative<DSparkBlock>(*b)) return "dspark context";
      if (const auto* d = std::get_if<DFlashBlock>(b)) return std::string(d->name()) + " context";
      if (std::holds_alternative<Eagle4Block>(*b)) return "eagle4 context";
      if (std::holds_alternative<KvSharedMtpBlock>(*b)) return "kv-shared mtp context";
      return "mtp context";
    case FLYX_NODE_ACCEPT: return "accept";
    case FLYX_NODE_COMMIT: return "commit (fold)";
    case FLYX_NODE_GIVEN: return "given drafts";
    case FLYX_NODE_RES_RESET: return "res reset";
    case FLYX_NODE_LOOP_PRELUDE: return "loop prelude";
    case FLYX_NODE_LOOP_NEXT: return "loop next";
    case FLYX_NODE_RES_MIX: return "res mix";
    default: return "?";
  }
}

// ---- which blocks the kernels take ----------------------------------------------------------
bool supported(const flyx_bmodel* m, const Block& blk, std::string* why) {
  auto no = [&](const std::string& w) { return *why = w, false; };
  // The drafts that gather the target's embedding rows themselves (mtp_gather: MTP's and EAGLE-4's; canvas_input:
  // DV's) take them as stored: beside an embedding with a scale (Gemma's) they would draft from rows it never reads.
  auto scaled = [&](int embed) { return block<EmbedBlock>(m, embed).scale != 1.f; };
  if (const auto* a = std::get_if<AttnBlock>(&blk)) {
    if (!attention_block_head_dim(a->hd) || a->rot > a->hd || a->rot % 2 || a->nkv < 1 || a->nh % a->nkv)
      return no("attention dimensions outside what the CUDA kernels take (head dim 32, 64, 128, 256 or 512)");
    // (a block reading another's K/V preps q alone)
    if (!a->kv_shared && !a->q_norm.w != !a->k_norm.w)
      return no("the attention prep takes q and k norms both or neither");
    if (!a->kv_shared && a->q_norm.w && (a->q_norm.offset != a->k_norm.offset || a->q_norm.eps != a->k_norm.eps))
      return no("the attention prep takes one offset and eps for the q and k norms");
    // attn_layer adds the out projection's adapter to the residual (lora_out_end), past a norm after o
    if (a->lora && a->post_norm.w) return no("adapters on an attention block with a norm after o");
    // attn_layer adds o's normed output to the residual (norm_add), which a body does not write (backend_abi.h)
    if (a->body_only && a->post_norm.w) return no("an attention body (body_only) with a norm after o");
    // attn_layer's indexed path (a QSA layer's) attends over the block's own cache at 1 / sqrt(hd), its index keys
    // turned by rope_table's factors, and adds o straight to x; its kernels (indexed_attention.cu) have the instances
    // of attention_head_dim alone, and run a head of 512 on the strides of 256
    if (a->index_state >= 0 && (!attention_head_dim(a->hd) || a->kv_shared || a->post_norm.w || a->rope ||
                                a->scale != 1.f / std::sqrt(float(a->hd))))
      return no("a sparse attention block of head dim 512, reading another's K/V, or with a norm after o, "
                "proportional rotary or a scale of its own");
    // A QSA layer reads FP8 caches of any shape (qsa_selected_attention, in prompt passes too: layers.cpp).
    if (m->states.kv[size_t(a->kv)].fp8 && a->index_state < 0 && !kv_fp8_supported(m->opt.kernels, a->nh, a->nkv, a->hd))
      return no(m->opt.kernels.attention == kAttnPerHead
                    ? "the option attention=head reads binary16 K/V caches only (--kv 16)"
                    : "an FP8 KV cache needs head dim 256 or less with 1, 2 or 4 query heads per KV head, 6 at head "
                      "dim 128 or 256, or 8 at head dim 64, 128 or 256 (binary16 K/V: --kv 16)");
  } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
    if (!attention_head_dim(r->hd) || r->nkv < 1 || r->nh % r->nkv || r->d_rel < 1 || r->conv < 2 || r->conv > 64)
      return no("rel_attn dimensions outside what the CUDA kernels take (head dim 32, 64, 128 or 256, conv 2..64)");
  } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
    if (e->n_experts < 1 || e->top_k < 1 || e->top_k > e->n_experts || (e->post_conv && (e->conv < 2 || e->conv > 64)))
      return no("MoE dimensions outside what the CUDA kernels support");
    if (e->mlp >= 0) {  // Gemma 4's MLP beside the experts: of their width, its norm after it
      const auto* sm = e->mlp < int(m->blocks.size()) ? std::get_if<MlpBlock>(&m->blocks[size_t(e->mlp)]) : nullptr;
      if (!sm || sm->hidden != e->hidden || !sm->post_norm.w || sm->lora)
        return no("an MoE block's MLP beside its experts: an MLP of their width with its norm after it");
      // moe_layer keeps the MLP's rows where a ShortConv's input goes, and adds the normed sum to the residual
      if (e->post_conv || e->body_only)
        return no("an MoE block's MLP beside its experts before a ShortConv, or in a body (body_only)");
    }
    if (e->top_k > kMoeRouteMaxTopK || e->n_experts > kMoeRouteMaxExperts)
      return no("MoE routing outside what the CUDA kernels take (top_k up to " + std::to_string(kMoeRouteMaxTopK) +
                ", up to " + std::to_string(kMoeRouteMaxExperts) + " experts)");
  } else if (const auto* f = std::get_if<MlpBlock>(&blk)) {
    // a body's rows are its down projection's alone (mlp_body, mlp_layer): its paths run SwiGLU and nothing after it,
    // which would add to a residual a body does not write (backend_abi.h)
    if (f->body_only && !f->plain())
      return no("an MLP body (body_only) of another activation, a post-norm or an out scale");
  } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
    if (g->gd.dk > 128 || g->gd.ck > 8 || g->gd.nk < 1 || g->gd.nv % g->gd.nk)
      return no("gated delta net dimensions outside what the CUDA kernels support (key head dim up to 128, conv up to 8)");
    if (g->gated.offset != 0.f) return no("the gated delta net's output norm takes w, not offset + w");
  } else if (const auto* t = std::get_if<MtpBlock>(&blk)) {
    if (t->norm_emb.offset != t->norm_hidden.offset || t->norm_emb.eps != t->norm_hidden.eps)
      return no("the MTP gather takes one offset and eps for its two norms");
    const int ring_w = t->has_hc ? block<HcBlock>(m, t->hc_attn).streams * block<AttnBlock>(m, t->attn).hidden
                                 : block<AttnBlock>(m, t->attn).hidden;
    if (m->states.ring_width != ring_w) return no("the MTP ring keeps one hidden vector per position");
    if (scaled(t->embed)) return no("an MTP layer beside a scaled embedding (the MTP gather reads its rows unscaled)");
    // mtp_draft_attention, mtp_context and the batched context prep q|k|v at w_in's three offsets with rope_table's
    // rotary, attend at 1 / sqrt(hd) and add o straight to the residual; a step's attention takes kRoundSplits
    // splits, which a round's partials at head dim 512 (round_splits', fewer on a small device) need not hold
    const auto& ta = block<AttnBlock>(m, t->attn);
    if (!attention_head_dim(ta.hd) || ta.rope || ta.v_from_k || ta.v_eps > 0.f || ta.kv_shared || ta.post_norm.w ||
        ta.scale != 1.f / std::sqrt(float(ta.hd)))
      return no("an MTP layer's attention of head dim 512, or with proportional rotary, v of k's projection, a v "
                "norm, another block's K/V, a norm after o or a scale of its own");
    // A step's MLP is SwiGLU and nothing after it: the hyper-connection steps run it so (mtp_draft's swiglu), as the
    // reference's steps do, and a per-layer stage has no inputs in a draft step (mlp_body).  (An MoE block: a body.)
    const auto* tf = t->mlp >= 0 ? std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)]) : nullptr;
    if (tf && !tf->plain())
      return no("an MTP layer's MLP of another activation, or with a norm after down, an out scale or a per-layer "
                "stage");
  } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
    if (!attention_head_dim(d->hd) || d->sel_topk > kWalkMax || d->block < 2 || d->block > FLYX_MAX_ROWS ||
        (d->conv() && (d->conv_group < 1 || d->hidden % d->conv_group)) || d->nkv < 1 || d->nh % d->nkv)
      return no("drafter dimensions outside what the CUDA kernels support");
    // DSpine's GEMMs take K % 8 (gemm()); its walk's scores one warp a candidate, a sender's message in shared memory
    if (d->dspine && (d->dspine.code % 8 || d->dspine.rank % 8 || d->dspine.rank > kDSpineMaxRank ||
                      d->sel_topk < 2 || d->sel_topk > FLYX_DSPINE_MAX_TOPK || d->hidden % 8))
      return no("DSpine dimensions outside what the CUDA kernels support (code and rank multiples of 8, rank up to " +
                std::to_string(kDSpineMaxRank) + ")");
    if (d->hidden != m->hidden || d->target_hidden != m->hidden) return no("drafter hidden size differs from the target's");
  } else if (const auto* e = std::get_if<Eagle4Block>(&blk)) {
    const AttnBlock& a = e->attn;
    // the pair gather's register cache and the candidate pick's rows (draft_pick_rough)
    // a chain step's and a tree step's candidates come from the n_cands scored exactly (draft_pick_rough)
    const int fewest = eagle4_tree_cands(m->opt.eagle4_beam, e->vocab);
    if (!attention_head_dim(a.hd) || a.nkv < 1 || a.nh % a.nkv || e->hidden % 64 || e->hidden != m->hidden ||
        e->target_hidden != m->hidden || e->n_cands > kDraftCands || e->n_cands < fewest || e->cand_rank % 8 ||
        e->mlp.inter % 64)
      return no("EAGLE-4 dimensions outside what the CUDA kernels support (head dim 32, 64, 128 or 256, " +
                std::to_string(fewest) + " to " + std::to_string(kDraftCands) +
                " candidates, a rank of a multiple of 8)");
    if (e->in_norm.offset != e->hidden_norm.offset || e->in_norm.eps != e->hidden_norm.eps)
      return no("the EAGLE-4 gather takes one offset and eps for its two norms");
    if (m->states.ring_width != e->hidden) return no("the EAGLE-4 ring keeps one hidden vector per position");
    if (m->states.kv[size_t(a.kv)].fp8) return no("the EAGLE-4 cache in binary16 (its window's attention reads it)");
    if (scaled(e->embed))
      return no("an EAGLE-4 drafter beside a scaled embedding (its gather reads the rows unscaled)");
  } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
    if (m->states.ring_width != g->target_hidden || g->target_hidden != m->hidden)
      return no("the kv-shared MTP ring keeps its target's hidden vector a position");
    if (g->n_centroids) {  // cluster_head_pick scores its candidates on the head's bf16 rows, their logits uncapped
      const auto& h = block<HeadBlock>(m, g->head);
      if (!h.w || h.softcap > 0.f) return no("the kv-shared MTP drafter's clustered head: bf16 rows without a softcap");
    }
    for (int j = 0; j < g->layers; ++j) {
      const auto& a = block<AttnBlock>(m, g->first_layer + 2 * j);
      if (!a.kv_shared || a.hidden != g->hidden || a.gate || a.lora || !a.post_norm.w || a.sinks || a.qkv_b ||
          (a.window > 0 && a.window < 2))
        return no("a kv-shared MTP layer outside what its draft step runs");
      if (m->states.kv[size_t(a.kv)].fp8)
        return no("the kv-shared MTP drafter reads binary16 K/V caches only (--kv 16)");
    }
  } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
    if (!attention_head_dim(ds->hd) || ds->block < 2 || ds->block > FLYX_MAX_ROWS || ds->nkv < 1 || ds->nh % ds->nkv ||
        ds->hidden != m->hidden || ds->markov_rank < 1)
      return no("DSpark drafter dimensions outside what the CUDA kernels support");
    if (m->states.ring_width != ds->hidden) return no("DSpark ring width differs from hidden size");
  } else if (const auto* v = std::get_if<DvBlock>(&blk)) {
    if (v->hidden != m->hidden || v->topk != 16 || v->res_k != 16)  // a slot's 16 candidates (DV's kernels: kDvTop)
      return no("DV dimensions outside what the CUDA backend takes (its hidden size, 16 candidates a slot)");
    if (scaled(v->embed)) return no("a DV drafter beside a scaled embedding (its canvas reads the rows unscaled)");
  } else if (const auto* va = std::get_if<VitAttnBlock>(&blk)) {
    if (va->nh < 1 || va->hd < 1 || va->hd > 256 || va->hidden % 8 || (va->nh * va->hd) % 8)
      return no("vit_attn dimensions outside what the CUDA kernels support (head_dim <= 256, widths multiple of 8)");
    if ((va->rope_mode == FLYX_VROPE_AXIAL_2D || va->rope_mode == FLYX_VROPE_PAIRWISE_WH) && va->hd % 4 != 0)
      return no("vit_attn 2D axial RoPE requires head_dim divisible by 4");
  } else if (const auto* vf = std::get_if<VitMlpBlock>(&blk)) {
    if (vf->hidden % 8 || vf->inter % 8)
      return no("vit_mlp dimensions must be multiples of 8");
  } else if (const auto* vm = std::get_if<VisionMergeBlock>(&blk)) {
    const int merged = vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT
                           ? vm->in_hidden * vm->merge_size * vm->merge_size
                           : vm->in_hidden;
    if (merged % 8 || (vm->w_fc1.present() && vm->w_fc2.present() && vm->merge_hidden % 8))
      return no("vision_merge dimensions must be multiples of 8");
  } else if (const auto* hc = std::get_if<HcBlock>(&blk)) {
    if (hc->rank <= 0 || hc->rank % 8 || hc->hidden <= 0 || hc->hidden % 8)
      return no("hyper-connection dimensions must be positive multiples of 8 (rank " + std::to_string(hc->rank) +
                ", hidden " + std::to_string(hc->hidden) + ")");
  }
  return true;
}

// The kernels' hard limits on a model description, before the load allocates anything (supported() checks the bound
// blocks again): MoE routing (moe_route), the MXFP4 expert passes' 32-bit offsets (MXFP8, bf16 and 8-bit inputs), the
// AttnRes bank's depth (row_needs: max_bank, which attn_res_mix and shortconv_res_mix_norm read with the current
// state), the ShortConvs' taps.  Counts in 64 bits: a description's int32 fields can multiply past an int.
bool kernel_limits(const flyx_model_desc& d, int* prefill_launch_rows, std::string* why) {
  auto no = [&](const std::string& w) { return *why = w, false; };
  if (d.n_blocks < 0 || (d.n_blocks > 0 && !d.blocks)) return no("a model description without its blocks");
  int64_t tap_stride = 0;
  long long pass0_pushes = 0;
  bool rel_attn = false;
  int max_top_k = 0;  // a pass's MoE scratch holds this many pairs a row, for every MoE block (MoeScratch::max_top_k)
  // Every MoE block's down experts MXFP4: RowNeeds::moe_mxfp4 of the description (the bound model's also needs them
  // kept packed), the models whose prefill passes moe_mxfp4_q8_pass may take (MoeScratch::mxfp4_passes).  Another
  // model's MXFP4 experts with 8-bit inputs take the GGML blocks kernels, of 64-bit offsets.
  bool mxfp4_downs = true;
  for (int i = 0; i < d.n_blocks; ++i)
    if (const flyx_block& b = d.blocks[i]; b.kind == FLYX_BLOCK_MOE) {
      max_top_k = std::max(max_top_k, b.moe.top_k);
      const flyx_tensor_view* t = b.moe.down >= 0 && b.moe.down < d.n_weights ? d.weights[b.moe.down].t : nullptr;
      mxfp4_downs = mxfp4_downs && t && t->dtype == FLYX_DT_GGML_MXFP4 && t->ndim == 3;
    }
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DSPINE || b.kind == FLYX_BLOCK_DSPARK ||
        b.kind == FLYX_BLOCK_EAGLE4) {
      const int taps = b.kind == FLYX_BLOCK_DFLASH2  ? b.dflash2.n_taps
                       : b.kind == FLYX_BLOCK_DSPINE ? b.dspine.n_taps
                       : b.kind == FLYX_BLOCK_EAGLE4 ? b.eagle4.n_taps
                                                     : b.dspark.n_taps;
      if (d.hidden <= 0 || taps <= 0) return no("invalid drafter feature dimensions");
      const int64_t width = int64_t(taps) * d.hidden;
      if ((b.kind != FLYX_BLOCK_DSPARK && width > INT_MAX - 63) || width > INT_MAX - tap_stride)
        return no("drafter feature width exceeds CUDA row dimensions");
      tap_stride += width;
    }
    if (b.kind == FLYX_BLOCK_MOE) {
      const flyx_moe_block& e = b.moe;
      if (e.top_k > kMoeRouteMaxTopK || e.n_experts > kMoeRouteMaxExperts)
        return no("MoE block " + std::to_string(i) + ": " + std::to_string(e.top_k) + " of " +
                  std::to_string(e.n_experts) + " experts a row, where the CUDA kernels route to up to " +
                  std::to_string(kMoeRouteMaxTopK) + " of up to " + std::to_string(kMoeRouteMaxExperts));
      if (e.post_conv >= 0 && (e.conv < 2 || e.conv > 64))
        return no("MoE block " + std::to_string(i) + ": ShortConv of " + std::to_string(e.conv) +
                  " taps, where the CUDA kernels take 2..64");
      // MXFP4 experts with MXFP8 inputs: the pass kernels' 32-bit offsets (moe_mxfp4_mxfp8_pass) into the experts'
      // codes (gate|up's E x 2 I rows of H / 2 bytes, as many as down's) and into the rows a prefill pass stages for
      // them (gate|up's of H bytes, top_k as many of I for down)
      bool mxfp8 = false;
      for (int w : {e.gate_up, e.gate, e.up, e.down})
        mxfp8 = mxfp8 || (w >= 0 && w < d.n_weights && (d.weights[w].activations == FLYX_ACT_MXFP8 ||
                                                        d.weights[w].activations == FLYX_ACT_MXFP8_Q8));
      const int64_t plane = int64_t(e.inter) * e.hidden;  // n_experts: at most kMoeRouteMaxExperts (above)
      const int64_t codes = plane > INT64_MAX / kMoeRouteMaxExperts ? INT64_MAX : plane * e.n_experts;
      if (mxfp8) {
        if (codes > int64_t(UINT32_MAX))
          return no("MoE block " + std::to_string(i) + ": MXFP8 expert codes exceed the kernels' 32-bit offsets");
        const int64_t staged_per_row = std::max<int64_t>(e.hidden, int64_t(e.top_k) * e.inter);
        if (staged_per_row > 0)
          *prefill_launch_rows = int(std::min<int64_t>(*prefill_launch_rows, UINT32_MAX / staged_per_row));
      }
      // MXFP4 experts with bf16 inputs, and with 8-bit ones in a model of MXFP4 down experts alone (mxfp4_downs): the
      // pass kernels' 32-bit offsets (moe_mxfp4_bf16_pass, moe_mxfp4_q8_pass: moe_mxfp4_pass_offsets_fit) into the
      // experts' units of 32 values (gate|up's E x 2 I rows of H values, down's E x H of I) and into the rows a prefill
      // pass stages for them (as many pairs per row as the model's largest top_k, H values each
      // for gate|up, I for down)
      for (int w : {e.gate_up, e.gate, e.up, e.down}) {
        if (w < 0 || w >= d.n_weights) continue;
        const flyx_weight& wt = d.weights[w];
        if (!wt.t || wt.t->dtype != FLYX_DT_GGML_MXFP4 || wt.t->ndim != 3 ||
            (wt.activations != FLYX_ACT_BF16 && (wt.activations != FLYX_ACT_Q8 || !mxfp4_downs)))
          continue;
        const bool down = w == e.down;
        const int64_t N = down ? int64_t(e.hidden) : 2 * int64_t(e.inter), K = down ? e.inter : e.hidden;
        if (!moe_mxfp4_pass_offsets_fit(e.n_experts, N, K, 0, max_top_k))
          return no("MoE block " + std::to_string(i) + ": " + (wt.activations == FLYX_ACT_BF16 ? "bf16" : "8-bit") +
                    " inputs on MXFP4 experts (" + (down ? "down" : "gate|up") + ": " + std::to_string(e.n_experts) +
                    " x " + std::to_string(N) + " rows of " + std::to_string(K) +
                    " values): past the pass kernels' 32-bit offsets");
        const int64_t staged_per_row = K * max_top_k;
        if (staged_per_row > 0)
          *prefill_launch_rows = int(std::min<int64_t>(*prefill_launch_rows, (UINT32_MAX - 1) / staged_per_row));
      }
    } else if (b.kind == FLYX_BLOCK_HC) {
      const flyx_hc_block& hc = b.hc;
      if (hc.rank <= 0 || hc.rank % 8 || hc.hidden <= 0 || hc.hidden % 8)
        return no("HC block " + std::to_string(i) + ": rank (" + std::to_string(hc.rank) + ") and hidden (" +
                  std::to_string(hc.hidden) + ") must be positive multiples of 8 for CUDA GEMM");
    } else if (b.kind == FLYX_BLOCK_REL_ATTN) {
      const flyx_rel_attn_block& r = b.rel_attn;
      if (r.d_rel < 1 || r.d_rel > 1024) return no("CUDA relative attention width must be in 1..1024");
      rel_attn = true;
      if (r.res_push && r.loop_rank == 0) ++pass0_pushes;
      if (r.conv < 2 || r.conv > 64)
        return no("rel_attn block " + std::to_string(i) + ": ShortConv of " + std::to_string(r.conv) +
                  " taps, where the CUDA kernels take 2..64");
    }
  }
  // row_needs' bank: the pushes of the first pass and two more, at least 4; a mix reads them and the current state.
  const long long bank = rel_attn ? std::max(pass0_pushes + 2, 4ll) : 0;
  if (bank >= kAttnResMaxStates)
    return no("an AttnRes bank of " + std::to_string(bank) + " blocks, where the CUDA kernels mix fewer than " +
              std::to_string(kAttnResMaxStates));
  if (*prefill_launch_rows < 1) return no("one prefill row exceeds CUDA kernel offsets");
  return true;
}

// The block a node runs, if it is one the node can run.
const Block* block_of(const flyx_bmodel* m, const flyx_node& n, std::string* err) {
  if (n.kind == FLYX_NODE_ACCEPT || n.kind == FLYX_NODE_COMMIT || n.kind == FLYX_NODE_GIVEN ||
      n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE || n.kind == FLYX_NODE_LOOP_NEXT)
    return nullptr;
  if (n.kind == FLYX_NODE_RES_MIX) {
    if (m->vec_weights.find(n.arg0) == m->vec_weights.end())
      *err = "RES_MIX references missing 1D weight " + std::to_string(n.arg0);
    return nullptr;
  }
  if (n.block < 0 || n.block >= int(m->blocks.size())) {
    *err = "node names block " + std::to_string(n.block);
    return nullptr;
  }
  const Block* b = &m->blocks[size_t(n.block)];
  const bool drafter = std::holds_alternative<MtpBlock>(*b) || std::holds_alternative<DFlashBlock>(*b) ||
                       std::holds_alternative<DvBlock>(*b) || std::holds_alternative<DSparkBlock>(*b) ||
                       std::holds_alternative<Eagle4Block>(*b) || std::holds_alternative<KvSharedMtpBlock>(*b);
  bool fits = false;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      fits = std::holds_alternative<EmbedBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
             std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<MlpBlock>(*b) ||
             std::holds_alternative<HeadBlock>(*b) || std::holds_alternative<VisionStemBlock>(*b) ||
             std::holds_alternative<VitAttnBlock>(*b) || std::holds_alternative<VitMlpBlock>(*b) ||
             std::holds_alternative<VisionMergeBlock>(*b) || std::holds_alternative<RelAttnBlock>(*b) ||
             std::holds_alternative<MoeBlock>(*b) || std::holds_alternative<HcBlock>(*b) ||
             std::holds_alternative<PleBlock>(*b) || std::holds_alternative<PerLayerInputBlock>(*b);
      break;
    case FLYX_NODE_TAP: {
      const bool ok_flag = n.arg1 == 0 || n.arg1 == FLYX_TAP_NORMED ||
                           (n.arg1 == FLYX_TAP_HC_MEAN && m->need.hc_streams > 0);
      if (const auto* d = std::get_if<DFlashBlock>(b)) fits = ok_flag && n.arg0 >= 0 && n.arg0 < d->n_taps;
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) fits = ok_flag && n.arg0 >= 0 && n.arg0 < ds->n_taps;
      else if (const auto* e = std::get_if<Eagle4Block>(b))
        fits = (n.arg1 == 0 || (n.arg1 == FLYX_TAP_HC_MEAN && m->need.hc_streams > 0)) && n.arg0 >= 0 &&
               n.arg0 < e->n_taps;
      break;
    }
    case FLYX_NODE_DRAFT:
    case FLYX_NODE_CONTEXT: fits = drafter; break;
    default: *err = "unknown node kind " + std::to_string(n.kind); return nullptr;
  }
  if (!fits) *err = "node kind " + std::to_string(n.kind) + " cannot run block " + std::to_string(n.block);
  return fits ? b : nullptr;
}

// ---- implementations ------------------------------------------------------------------------
// The 1..16-row GEMMs need K % 64 (NVFP4) / % 32 (bf16) for every input the producers split.  GGML block weights
// with 8-bit inputs take them from the producers in 8 bits, rounded once from the float32 values, a
// warp a group of 32: the gated norm's heads must be whole groups.  (The attention's output for them stays float32
// and is staged: layers.cpp.)
bool fused_attn(const flyx_bmodel*, const Block& blk) {
  const auto* a = std::get_if<AttnBlock>(&blk);
  return a && a->hidden % 64 == 0 && a->nh * a->hd % 64 == 0;
}
bool fused_gdn(const flyx_bmodel*, const Block& blk) {
  const auto* g = std::get_if<GdnBlock>(&blk);
  return g && g->hidden % 64 == 0 && g->v_width() % 64 == 0 && (!g->w_out.q8_inputs() || g->gd.dv % 32 == 0);
}
bool fused_mlp(const flyx_bmodel*, const Block& blk) {
  const auto* f = std::get_if<MlpBlock>(&blk);
  return f && f->hidden % 64 == 0 && f->inter % 64 == 0;
}
bool fused_mtp_draft(const flyx_bmodel* m, const Block& blk) {
  const auto* t = std::get_if<MtpBlock>(&blk);
  if (!t) return false;
  const auto& a = block<AttnBlock>(m, t->attn);
  if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)]))
    return a.hidden % 64 == 0 && f->hidden % 64 == 0 && f->inter % 64 == 0;
  return std::holds_alternative<MoeBlock>(m->blocks[size_t(t->mlp)]) && a.hidden % 64 == 0;
}
bool fused_mtp_context(const flyx_bmodel* m, const Block& blk) {
  const auto* t = std::get_if<MtpBlock>(&blk);
  return t && block<AttnBlock>(m, t->attn).hidden % 64 == 0;
}
bool fused_dflash_draft(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DFlashBlock>(&blk);
  return d && d->inter % 64 == 0;
}
bool fused_dflash_context(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DFlashBlock>(&blk);
  return d && d->hidden % 64 == 0;
}
bool fused_rel_attn(const flyx_bmodel*, const Block& blk) {
  const auto* r = std::get_if<RelAttnBlock>(&blk);
  return r && (r->nh * r->hd) % 64 == 0;
}
bool fused_moe(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<MoeBlock>(blk); }
bool fused_hc(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<HcBlock>(blk); }
bool fused_eagle4_draft(const flyx_bmodel*, const Block& blk) {
  const auto* e = std::get_if<Eagle4Block>(&blk);
  return e && e->hidden % 64 == 0 && e->mlp.inter % 64 == 0;
}
bool fused_kv_shared_mtp_draft(const flyx_bmodel* m, const Block& blk) {
  const auto* g = std::get_if<KvSharedMtpBlock>(&blk);
  if (!g || g->hidden % 64) return false;
  for (int j = 0; j < g->layers; ++j)
    if (block<MlpBlock>(m, g->first_layer + 2 * j + 1).inter % 64) return false;
  return true;
}
bool fused_dspark_draft(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DSparkBlock>(&blk);
  return d && d->hidden % 64 == 0 && d->inter % 64 == 0;
}

void run_node(const Pass& ps, const flyx_node& n, const Block* b);

namespace {
// The allocation audit's name for the step a node starts (alloc_audit.h).
const char* audit_step_kind(const flyx_node& n, const Block* b) {
  if (n.kind == FLYX_NODE_RES_MIX) return "head";  // the final bank mix starts the head's step (every sub-pass's)
  if (n.kind != FLYX_NODE_RUN || !b) return nullptr;
  if (std::holds_alternative<RelAttnBlock>(*b)) return "attn";
  if (std::holds_alternative<MoeBlock>(*b)) return "moe";
  if (std::holds_alternative<EmbedBlock>(*b)) return "embed";
  if (std::holds_alternative<HeadBlock>(*b)) return "headrun";  // the last row's logits: inside the head's step
  return nullptr;
}
}  // namespace

// RegionImpl (backend.h) lists an implementation; the table below is what resolve() picks from.
const RegionImpl kGeneric = {0, "generic", 1 << 30, nullptr, run_node};
const RegionImpl kOverrides[] = {
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_gdn,
     [](const Pass& ps, const flyx_node&, const Block* b) { gdn_layer(ps, std::get<GdnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_attn,
     [](const Pass& ps, const flyx_node&, const Block* b) { attn_layer(ps, std::get<AttnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_rel_attn,
     [](const Pass& ps, const flyx_node&, const Block* b) { rel_attn_layer(ps, std::get<RelAttnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_mlp,
     [](const Pass& ps, const flyx_node&, const Block* b) { mlp_layer(ps, std::get<MlpBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused SiTU", 1 << 30, fused_moe,
     [](const Pass& ps, const flyx_node&, const Block* b) { moe_layer(ps, std::get<MoeBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused hc", 1 << 30, fused_hc,
     [](const Pass& ps, const flyx_node&, const Block* b) { hc_layer(ps, std::get<HcBlock>(*b), true); }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_mtp_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       mtp_draft(ps, std::get<MtpBlock>(*b), n.arg0, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_dflash_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       draft_block(ps.s, std::get<DFlashBlock>(*b), n.arg0, ps.v.L, n.arg1 == FLYX_DRAFT_TREE, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_eagle4_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       if (n.arg1 == FLYX_DRAFT_TREE) eagle4_draft_tree(ps.s, std::get<Eagle4Block>(*b), n.arg0, ps.v.L, true);
       else eagle4_draft(ps.s, std::get<Eagle4Block>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_kv_shared_mtp_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       kv_shared_mtp_draft(ps.s, std::get<KvSharedMtpBlock>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_dspark_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       dspark_draft(ps.s, std::get<DSparkBlock>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_CONTEXT, "fused producers", 1 << 30, fused_mtp_context,
     [](const Pass& ps, const flyx_node&, const Block* b) { mtp_context(ps, std::get<MtpBlock>(*b), true); }},
    {FLYX_NODE_CONTEXT, "fused producers", 1 << 30, fused_dflash_context,
     [](const Pass& ps, const flyx_node&, const Block* b) { draft_context(ps, std::get<DFlashBlock>(*b), true); }},
};

bool generic_impl(const RegionImpl* r) { return r == &kGeneric; }

const RegionImpl* resolve(const flyx_bmodel* m, const flyx_node& n, const Block* b, int max_rows) {
  const bool generic_only = !m->opt.fusion;
  const RegionImpl* best = &kGeneric;
  if (!generic_only)
    for (const auto& r : kOverrides)
      if (r.kind == n.kind && max_rows <= r.max_rows && (!r.fits || (b && r.fits(m, *b)))) best = &r;
  return best;
}

namespace {

bool is_compact_moe(const MoeBlock& f) { return f.mlp < 0 && f.shared_inter == 0 && !f.router_in; }

bool is_paged_drafter_context(const flyx_node& nd, const Block* blk) {
  if (nd.kind != FLYX_NODE_CONTEXT || !blk) return false;
  if (std::holds_alternative<DSparkBlock>(*blk)) return true;
  if (const auto* df = std::get_if<DFlashBlock>(blk)) return !df->dspine;
  return false;
}

void classify_node_workspace(const flyx_bmodel* m, const flyx_node& nd, const Block* blk, int R, int enclosing_rows,
                             WorkspaceOpKind* kind, bool* is_global, bool* has_loop, int* moe_experts, int* op_rows,
                             bool* leave_unchanged) {
  *kind = WorkspaceOpKind::generic;
  *is_global = true;
  *has_loop = m->need.max_loop_rank > 0;
  *moe_experts = m->need.moe_experts;
  *op_rows = R;
  *leave_unchanged = false;
  if (nd.kind == FLYX_NODE_RES_RESET || nd.kind == FLYX_NODE_LOOP_PRELUDE || nd.kind == FLYX_NODE_LOOP_NEXT) {
    *leave_unchanged = true;
    return;
  }
  if (nd.kind == FLYX_NODE_RES_MIX) {
    *kind = WorkspaceOpKind::res_mix;
    return;
  }
  if (nd.kind == FLYX_NODE_TAP) {
    if (nd.arg1 == FLYX_TAP_NORMED) {
      *kind = WorkspaceOpKind::tap;
    } else {
      *leave_unchanged = true;
    }
    return;
  }
  if (is_paged_drafter_context(nd, blk)) {
    *kind = WorkspaceOpKind::drafter_context;
    return;
  }
  if (nd.kind != FLYX_NODE_RUN || !blk) return;
  if (const auto* e = std::get_if<EmbedBlock>(blk)) {
    *kind = e->has_norm ? WorkspaceOpKind::res_mix : WorkspaceOpKind::embed;
    return;
  }
  if (const auto* r = std::get_if<RelAttnBlock>(blk)) {
    *kind = WorkspaceOpKind::rel_attn;
    *is_global = (r->window == 0);
    *has_loop = (r->loop_rank > 0);
    *moe_experts = 0;
    return;
  }
  if (const auto* f = std::get_if<MoeBlock>(blk)) {
    if (m->need.rel_q > 0 && is_compact_moe(*f)) {
      *kind = WorkspaceOpKind::moe;
      *is_global = false;
      *has_loop = (f->loop_rank > 0);
      *moe_experts = f->n_experts;
    }
    return;
  }
  if (std::holds_alternative<HeadBlock>(*blk)) {
    *kind = WorkspaceOpKind::head;
    *op_rows = nd.arg0 ? 1 : R;
    return;
  }
  (void)enclosing_rows;
}

void forward_nodes(const Pass& ps, size_t begin, size_t end, int copy_prefix) {
  auto* s = ps.s;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s->st, &cs);
  const bool prof = s->profile && cs == cudaStreamCaptureStatusNone && begin == 0;
  const size_t nn = end - begin;
  if (prof)
    while (s->prof_ev.size() < nn + 1) {
      cudaEvent_t e;
      CK(cudaEventCreate(&e));
      s->prof_ev.push_back(e);
    }
  if (prof) CK(cudaEventRecord(s->prof_ev[0], s->st));
  // What the pass's attentions read through stagings, in order: the caches' views and the copies in
  // host memory (0073); their copies to the stagings start ahead.
  // A prefill's windows of keys past the stagings take the two parities in turn, a small pass past them none (0074).
  std::vector<flyx_seq::StageItem> staged;
  int parity = 0;
  // A copy in host memory: its chunks (copy_plan, made for the round's prefix by copy_for), each to a buffer of the
  // copy ring in turn, by DMA up to the prefix (stage_dma) or by the stage kernel.  A wide round reads the copy 16 rows
  // at a time: a whole copy (one chunk: flyx_bmodel::wide_round) staged so once for all of them, else each 16 rows
  // copying its chunks itself (flyx_seq::copy_chunks).
  const int dma_end = s->m->opt.stage_dma ? copy_prefix : 0;
  int copy_items = 0;
  if (s->copy_ring > 0) s->copy_plan.dma_end = dma_end;
  auto stage_kv = [&](int kv_idx) {
    const KvBuf& kb = s->kv[size_t(kv_idx)];
    if (kb.vk && ps.reads_cache(kb)) {
      if (const int windows = ps.round ? 0 : s->windows(kb, ps.rows)) {
        const int from = s->window_from(kb), len = s->window_len(kb), end_pos = s->position + ps.rows;
        for (int w = 0; w < windows; ++w) {
          const int w0 = from + w * len;
          staged.push_back({kv_idx, false, w0, std::min(end_pos, w0 + len), parity});
          parity = kb.wslot[1] >= 0 ? parity ^ 1 : 0;
        }
      } else if (!s->reads_direct(kb, ps.rows, ps.round)) {
        staged.push_back({kv_idx, false});
      }
    }
    if (kb.copy_hosted && ps.reads_copy_only(kb) && (ps.rows <= FLYX_MAX_ROWS || s->copy_plan.n == 1))
      for (int c = 0; c < s->copy_plan.n; ++c)
        staged.push_back({kv_idx, true, dma_end, 0, -1, c, copy_items++ % s->copy_ring});
  };
  // A prefill pass that samples nothing skips the blocks only the head reads (FLYX_RUN_SAMPLED), unless it keeps a
  // checkpoint (the drafter's context of the row before it is the residual of every block).
  auto skipped = [&](size_t i) {
    const flyx_node& nd = ps.p->nodes[i];
    return nd.kind == FLYX_NODE_RUN && (nd.arg1 & FLYX_RUN_SAMPLED) && !ps.round && !ps.sample_last &&
           s->pass_snap < 0;
  };
  for (size_t i = begin; i < end; ++i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped(i)) continue;
    if (const auto* a = std::get_if<AttnBlock>(ps.p->block[i])) stage_kv(a->kv);
    else if (const auto* r = std::get_if<RelAttnBlock>(ps.p->block[i])) stage_kv(r->kv);
  }
  // A split round's spans are graphs of their own (SplitRound::capture): copies started ahead on the stage stream
  // would cross them, so its attentions stage in their own stream (the same copies, so the same bits).  A sampled
  // (audited) visit keeps its transfers with the consumer too; ordinary launches retain their staged overlap.
  if (ps.split || ps.audit) staged.clear();
  s->stage_begin(std::move(staged), ps.v.L.st);
  std::vector<int> qsa_staged;
  if (!ps.round && !ps.split && !s->qsa_layers.empty() && s->m->qsa_stage_ready() && ps.rows > FLYX_MAX_ROWS) {
    for (size_t i = begin; i < end; ++i) {
      if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped(i)) continue;
      const auto* a = std::get_if<AttnBlock>(ps.p->block[i]);
      if (!a || a->index_state < 0 || a->kv < 0) continue;
      const KvBuf& kb = s->kv[size_t(a->kv)];
      if (!kb.qsa_host()) continue;
      const QsaCache& c = kb.qsa;
      if (s->position <= c.sink || s->position - c.sink > s->m->qsa_stage_positions) continue;
      if (c.row != s->m->qsa_stage_row || c.nkv != s->m->qsa_stage_nkv ||
          (kb.ks != nullptr) != s->m->qsa_stage_fp8)
        continue;
      qsa_staged.push_back(a->kv);
    }
  }
  s->qsa_stage_begin(std::move(qsa_staged), ps.v.L.st);
  ResState res_state{};
  res_state.x_cur = ps.v.b.x;
  if (!ps.split) {
    for (size_t i = begin; i < end; ++i) {
      if (ps.p->nodes[i].kind == FLYX_NODE_RUN && ps.p->block[i]) {
        if (const auto* pb = std::get_if<PleBlock>(ps.p->block[i]); pb && !pb->table && pb->store) {
          res_state.pass_ple = pb;
          break;
        }
      }
    }
  }
  Pass cur = ps;
  cur.res = &res_state;
  const auto visits = ps.audit ? ps.audit->visits(ps, begin, end) : std::vector<BusBill::Visit>{};
  auto next = visits.begin();
  bool skipped_any = false;
  auto* bm = const_cast<flyx_bmodel*>(s->m);
  paged::PagedPassScope paged_pass(bm, cur.v.L.st, ps.rows, 0, /*layer_major=*/false, !ps.round, ps.p->temporary, s);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  const int zero_first = 0;
  const int single_rows = ps.rows;
  row_scope.attach(&res_state, &zero_first, &single_rows, 1);
  int visit_idx = 0;
  bool in_paired_visit = false;
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    if (ps.audit && next != visits.end()) {
      if (i == next->end) {
        ps.audit->charge(s, next->kind, next->represents);
        ++next;
      }
      if (next != visits.end() && i == next->begin) ps.audit->mark(s);
    }
    if (skipped(i)) {  // after the audit's edges: a visit begins and ends at its nodes, run or not
      skipped_any = true;
      if (prof) CK(cudaEventRecord(s->prof_ev[i - begin + 1], s->st));
      continue;
    }
    // Prefill manifest step hook (Class 1 template: drives StepExecutor::begin_step / end_step per step).
    bool opened_step = false;
    bool paired_moe = false;
    if (!ps.round) {
      WorkspaceOpKind kind;
      bool is_global = true, has_loop = false, leave = false;
      int moe_e = 0, op_r = ps.rows;
      classify_node_workspace(s->m, nd, blk, ps.rows, ps.enclosing_rows, &kind, &is_global, &has_loop, &moe_e, &op_r,
                              &leave);
      const auto is_step_transparent = [&](size_t idx) {
        const int k = ps.p->nodes[idx].kind;
        return skipped(idx) || k == FLYX_NODE_RES_RESET || k == FLYX_NODE_LOOP_PRELUDE;
      };
      const auto next_is_tap = [&](size_t idx) {
        size_t k = idx + 1;
        while (k < end && is_step_transparent(k)) ++k;
        return k < end && ps.p->nodes[k].kind == FLYX_NODE_TAP;
      };
      const auto head_follows_after_taps = [&](size_t idx) {
        size_t k = idx + 1;
        while (k < end && (is_step_transparent(k) || ps.p->nodes[k].kind == FLYX_NODE_TAP)) ++k;
        return k < end && ps.p->nodes[k].kind == FLYX_NODE_RUN && ps.p->block[k] &&
               std::holds_alternative<HeadBlock>(*ps.p->block[k]);
      };
      if (!leave) {
        size_t need_ws =
            carve_prefill_workspace(s->m, op_r, ps.enclosing_rows, kind, is_global, has_loop, moe_e, nullptr, nullptr);
        const bool is_layer_mixer =
            nd.kind == FLYX_NODE_RUN && blk &&
            (std::holds_alternative<RelAttnBlock>(*blk) || std::holds_alternative<AttnBlock>(*blk) ||
             std::holds_alternative<GdnBlock>(*blk));
        const bool is_layer_ffn =
            nd.kind == FLYX_NODE_RUN && blk &&
            (std::holds_alternative<MoeBlock>(*blk) || std::holds_alternative<MlpBlock>(*blk));
        if (is_layer_mixer && i + 1 < end && ps.p->nodes[i + 1].kind == FLYX_NODE_RUN && ps.p->block[i + 1]) {
          const Block* nb = ps.p->block[i + 1];
          if (const auto* f = std::get_if<MoeBlock>(nb); f && (kind != WorkspaceOpKind::rel_attn || is_compact_moe(*f))) {
            const WorkspaceOpKind ffn_kind =
                (s->m->need.rel_q > 0 && is_compact_moe(*f)) ? WorkspaceOpKind::moe : WorkspaceOpKind::generic;
            const size_t moe_ws = carve_prefill_workspace(s->m, ps.rows, ps.enclosing_rows, ffn_kind,
                                                          ffn_kind == WorkspaceOpKind::generic, f->loop_rank > 0,
                                                          f->n_experts, nullptr, nullptr);
            need_ws = std::max(need_ws, moe_ws);
            paired_moe = true;
          } else if (std::holds_alternative<MlpBlock>(*nb)) {
            const size_t mlp_ws = carve_prefill_workspace(s->m, ps.rows, ps.enclosing_rows, WorkspaceOpKind::generic,
                                                          true, false, 0, nullptr, nullptr);
            need_ws = std::max(need_ws, mlp_ws);
            paired_moe = true;
          }
        }
        if (nd.kind == FLYX_NODE_RUN && blk && std::holds_alternative<EmbedBlock>(*blk)) {
          paged_pass.begin_step(FLYX_RES_STEP_EMBED, -1, 0, need_ws);
          row_scope.bind_step(FLYX_RES_STEP_EMBED, -1, 0, /*need_loop=*/false, &cur);
          opened_step = !next_is_tap(i);
        } else if (is_layer_mixer) {
          paged_pass.begin_step(FLYX_RES_STEP_LAYER, visit_idx, 0, need_ws);
          row_scope.bind_step(FLYX_RES_STEP_LAYER, visit_idx, 0, has_loop, &cur);
          in_paired_visit = paired_moe;
          opened_step = !paired_moe && !next_is_tap(i);  // when paired with FFN/MoE, end_step runs after FFN(+taps)
          if (!paired_moe) ++visit_idx;
        } else if (is_layer_ffn && (paged_pass.active_step_index() >= 0 || in_paired_visit)) {
          // Second half of paired (Mixer, FFN/MoE) visit: keep the active step open through any trailing TAP.
          if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
          if (!paged_pass.plan_active()) paged_pass.map_workspace_only(need_ws);
          in_paired_visit = false;
          opened_step = !next_is_tap(i);
          ++visit_idx;
        } else if (kind == WorkspaceOpKind::res_mix) {
          paged_pass.begin_step(FLYX_RES_STEP_HEAD, -1, 0, need_ws);
          row_scope.bind_step(FLYX_RES_STEP_HEAD, -1, 0, /*need_loop=*/false, &cur);
          opened_step = !next_is_tap(i) && !head_follows_after_taps(i);
        } else if (kind == WorkspaceOpKind::tap && paged_pass.active_step_index() >= 0) {
          if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
          opened_step = !next_is_tap(i) && !head_follows_after_taps(i);
        } else if (kind == WorkspaceOpKind::head && (paged_pass.active_step_index() >= 0 || row_scope.rows_active())) {
          // The head op carves past the res_mix need that opened this step (scratch + h): verify arena workspace
          // or grow fixed-VA mapping before bind_op carves into it.
          paged_pass.map_workspace_only(need_ws);
          if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
          opened_step = true;
        } else if (kind == WorkspaceOpKind::head && paged_pass.plan_active()) {
          // Standalone HeadBlock (linear-residual architectures without a preceding FLYX_NODE_RES_MIX).
          paged_pass.begin_step(FLYX_RES_STEP_HEAD, -1, 0, need_ws);
          opened_step = true;
        } else if (is_paged_drafter_context(nd, blk)) {
          if (paged_pass.active_step_index() < 0) {
            paged_pass.begin_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, 0, need_ws);
            row_scope.bind_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, 0, /*need_loop=*/false, &cur);
          } else {
            paged_pass.map_workspace_only(need_ws);
            if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
          }
          size_t nc = i + 1;
          while (nc < end && is_step_transparent(nc)) ++nc;
          opened_step = !(nc < end && is_paged_drafter_context(ps.p->nodes[nc], ps.p->block[nc]));
        } else {
          paged_pass.map_workspace_only(need_ws);
        }
        paged_pass.bind_op(s->m, op_r, ps.enclosing_rows, kind, is_global, has_loop, moe_e, &cur);
      } else {
        if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
        if (nd.kind == FLYX_NODE_TAP && paged_pass.active_step_index() >= 0) {
          opened_step = !next_is_tap(i) && !head_follows_after_taps(i);
        }
      }
    }
    if (audit::on())
      if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, ps.rows);
    const bool takes_pending =
        nd.kind == FLYX_NODE_RUN && blk &&
        (std::holds_alternative<RelAttnBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
    if (!takes_pending) flush_pending_post_conv(cur, true);
    const bool takes_hc_scatter =
        nd.kind == FLYX_NODE_RUN && blk && ps.p->impl[i] != &kGeneric &&
        std::holds_alternative<HcBlock>(*blk) &&
        (std::get<HcBlock>(*blk).phase == FLYX_HC_MIX || std::get<HcBlock>(*blk).phase == FLYX_HC_COLLAPSE);
    if (!takes_hc_scatter) flush_pending_hc_scatter(cur);
    const bool takes_staged_x =
        nd.kind == FLYX_NODE_RUN && blk &&
        (std::holds_alternative<GdnBlock>(*blk) || std::holds_alternative<AttnBlock>(*blk) ||
         std::holds_alternative<MlpBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
    if (!takes_staged_x) {
      res_state.x_staged = false;
      res_state.x_staged_moe_q8 = false;
    }
    // (a skipped node reads none of what this one would leave for it)
    const bool next_is_run = i + 1 < end && ps.p->nodes[i + 1].kind == FLYX_NODE_RUN &&
                             ps.p->block[i + 1] != nullptr && !skipped(i + 1);
    const bool next_streamed =
        next_is_run &&
        ((s->m->offload && s->m->offload->wraps_node(size_t(ps.p->nodes[i + 1].block))) ||
         (paged::has_paged_weights(s->m) && !paged::is_paged_block_dense_resident(s->m, ps.p->nodes[i + 1].block)));
    cur.next_block = next_is_run ? ps.p->block[i + 1] : nullptr;
    cur.next_fused = next_is_run && ps.p->impl[i + 1] != &kGeneric;
    cur.next_moe = (next_is_run && !next_streamed && std::holds_alternative<MoeBlock>(*ps.p->block[i + 1]))
                       ? &std::get<MoeBlock>(*ps.p->block[i + 1])
                       : nullptr;
    cur.next_attn = (next_is_run && !next_streamed && std::holds_alternative<RelAttnBlock>(*ps.p->block[i + 1]))
                        ? &std::get<RelAttnBlock>(*ps.p->block[i + 1])
                        : nullptr;
    // The attention whose norm this node's producers may compute (moe_down's NextNorm): a resident one alone, as a
    // streamed attention's weights are its own node's lease (LayerRing::archive), whatever of them the ring takes.
    cur.next_fused_attn = (next_is_run && !next_streamed && ps.p->impl[i + 1] != &kGeneric &&
                           std::holds_alternative<AttnBlock>(*ps.p->block[i + 1]))
                              ? &std::get<AttnBlock>(*ps.p->block[i + 1])
                              : nullptr;
    if (s->m->offload && nd.kind == FLYX_NODE_RUN && s->m->offload->wraps_node(size_t(nd.block))) {
      auto staged_node = [&] {
        ps.p->impl[i]->fn(cur, nd, blk);
        auto& pending = res_state.pending;
        // The next node may fuse the pending convolution, by which time
        // another stream is free to reuse this layer's staging slot.
        if (pending.conv_w && cur.v.b.pending_post_conv_weights &&
            pending.conv_w != cur.v.b.pending_post_conv_weights) {
          CK(cudaMemcpyAsync(cur.v.b.pending_post_conv_weights, pending.conv_w,
                             size_t(s->m->hidden) * pending.conv * sizeof(float), cudaMemcpyDeviceToDevice, cur.v.L.st));
          pending.conv_w = cur.v.b.pending_post_conv_weights;
        }
      };
      if (cur.split) {
        cur.split->begin_layer(cur, nd.block);
        staged_node();
        cur.split->end_layer(cur);
      } else {
        auto lease = s->m->offload->lease_node(nd.block, ps.round, cur.v.L.st);
        lease.wait();
        staged_node();
        lease.release();
      }
    } else if (nd.kind == FLYX_NODE_DRAFT && ps.round && ps.p->adaptive() && ps.accept_width >= 0) {
      // A flat round of an adaptive plan at one of its checkpoints (runner.cpp: at_checkpoint): the drafts the
      // adaptive graph's chunks draft before a stop there (a drafter of steps that many, a block drafter its block).
      draft_step_range(ps, 0, sequential_draft(ps.p) ? ps.accept_width : ps.p->width);
    } else {
      ps.p->impl[i]->fn(cur, nd, blk);
    }
    if (opened_step) {
      paged_pass.issue_next_pull();
      flush_pending_post_conv(cur, false);
      paged_pass.end_step();
      row_scope.on_step_end(0);
    } else if (nd.kind == FLYX_NODE_LOOP_NEXT) {
      row_scope.on_step_end(0);
    }
    if (prof) CK(cudaEventRecord(s->prof_ev[i - begin + 1], s->st));
  }
  if (res_state.ple_prefetched) ple_prefetch_discard(cur);
  if (res_state.expert_work) CK(cudaStreamWaitEvent(ps.v.L.st, s->expert_side.join, 0));
  if (res_state.ahead_work) CK(cudaStreamWaitEvent(ps.v.L.st, s->ahead_side.join, 0));
  flush_pending_hc_scatter(cur);
  flush_pending_post_conv(cur, true);
  s->qsa_stage_end(ps.v.L.st);
  s->stage_end(ps.v.L.st);
  if (next != visits.end()) ps.audit->charge(s, next->kind, next->represents);
  // replay_head's pre-head vector: none from a pass that skipped blocks, whose last row is not the head's input
  if (skipped_any) s->head_captured = false;
  if (!prof) return;
  CK(cudaEventSynchronize(s->prof_ev[nn]));
  const std::string phase = ps.round ? "round " + std::to_string(ps.width()) + ": " : "prefill: ";
  for (size_t i = begin; i < end; ++i) {
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, s->prof_ev[i - begin], s->prof_ev[i - begin + 1]));
    auto& e = s->prof[phase + node_name(ps.p->nodes[i], ps.p->block[i])];
    e.ms += ms;
    ++e.calls;
  }
  ++s->prof[phase + "(passes)"].calls;
}

// A layer-major pass's MoE node (LayerMajor): its offloaded cold experts staged once for all of its sub-passes (the
// mapped path's prompt slots, the CPU path's layer slots), from before the nodes ahead of it (forward_layer_major),
// and released after the last; the sub-passes' calls read them where they are.
class ExpertNodeHold {
 public:
  ExpertNodeHold(const Pass& first, const flyx_node& n, const Block* b) {
    const auto* f = n.kind == FLYX_NODE_RUN && b ? std::get_if<MoeBlock>(b) : nullptr;
    if (!f || first.round || !f->paged_groups.empty()) return;
    const auto* offload = first.s->m->offload.get();
    const ColdWorkPlan cold_plan =
        offload ? offload->cold_executor().plan_work(ColdWorkItem{CpuWorkKind::cold_expert, f, first.rows, true})
                : ColdWorkPlan{true, true, true, 255, f->mapped && first.rows >= f->mapped->stage_min_rows, true, nullptr};
    if (!cold_plan.supported)
      throw std::runtime_error(std::string("cold_work_executor: ") +
                               (cold_plan.refusal ? cold_plan.refusal : "unsupported cold work"));
    if (f->mapped && cold_plan.read_mapped_pages && cold_plan.stage_mapped_prefill &&
        first.rows >= f->mapped->stage_min_rows) {
      mapped_ = f->mapped->owner;
      mapped_->hold_prefill(*f, first.v.L.st);
    } else if (f->cold_gu && cold_plan.run_cpu_path && hybrid_hold_prefill(first, *f)) {
      ps_ = &first;
      cold_ = f;
    }
  }
  ExpertNodeHold(const ExpertNodeHold&) = delete;
  ~ExpertNodeHold() {
    try {
      if (mapped_) mapped_->release_prefill();
      if (cold_) hybrid_release_prefill(*ps_, *cold_);
    } catch (...) {  // the pass already failed: its error is the one reported
    }
  }

 private:
  ExpertAddressSpace* mapped_ = nullptr;
  const Pass* ps_ = nullptr;
  const MoeBlock* cold_ = nullptr;
};

// A layer-major pass (LayerMajor): every node over the sub-passes in turn, each sub-pass a pass of its own rows at its
// own position (s->position and s->P moved to it), with its slot of the buffers a node leaves to the next and its own
// AttnRes counters.  A streamed layer's weights are leased and an offloaded MoE's cold experts staged once a node.
// The attentions stage after the earlier sub-pass's cache writes. A session with pageable K/V moves
// each pageable cache's rows of a sub-pass to host memory right after its attention's sub-pass, and stages in turn on
// the pass's stream (no copy ahead: the next sub-pass's staging reads host memory the flush before it wrote).
void forward_layer_major(const Pass& ps) {
  auto* s = ps.s;
  const flyx_bmodel* m = s->m;
  const LayerMajor& lm = layer_major_of(ps.p);
  const cudaStream_t st = ps.v.L.st;
  const int H = m->hidden, pos0 = s->position, snap = s->pass_snap;
  const auto first = layer_major_boundaries(ps.rows, lm, pos0);
  const int subs = int(first.size()) - 1;
  if (subs > lm.slots || !lm.params) throw std::logic_error("cuda: a layer-major pass past its buffers");
  DevParams* const P0 = s->P;
  struct Restore {
    flyx_seq* s;
    int position, snapshot;
    DevParams* P;
    ~Restore() {
      s->position = position;
      s->pass_snap = snapshot;
      s->P = P;
    }
  } restore{s, pos0, snap, P0};
  std::vector<ResState> res(static_cast<size_t>(subs));
  std::vector<Pass> sub(static_cast<size_t>(subs), ps);
  for (int j = 0; j < subs; ++j) {
    Pass& q = sub[size_t(j)];
    q.rows = first[size_t(j) + 1] - first[size_t(j)];
    if (q.rows <= FLYX_MAX_ROWS) throw std::logic_error("cuda: a layer-major sub-pass of a round's rows");
    q.v.b = layer_major_slot(m, lm, ps.v.b, j, first[size_t(j)]);
    q.sample_last = ps.sample_last && j + 1 == subs;
    q.sub = j;
    q.subs = subs;
    q.enclosing_rows = ps.rows;
    q.enclosing_position = pos0;
    q.embed_lo = nullptr;
    if (ps.embed_lo) {
      const int lo = ps.embed_lo[j], hi = ps.embed_lo[j + 1];
      q.n_embeds = hi - lo;
      q.embeds = hi > lo ? ps.embeds + size_t(lo) * size_t(H) : nullptr;
      q.embed_rows = hi > lo ? ps.embed_rows + lo : nullptr;
    }
    if (ps.pos_3d) q.pos_3d = ps.pos_3d + size_t(first[size_t(j)]) * 3;
    if (ps.mtp_pos_3d) q.mtp_pos_3d = ps.mtp_pos_3d + size_t(first[size_t(j)]) * 3;
    res[size_t(j)].x_cur = q.v.b.x;
    q.res = &res[size_t(j)];
    params_at(P0, lm.params + j, first[size_t(j)], st);  // P at the sub-pass's first row
  }
  auto at = [&](int j) {
    s->position = pos0 + first[size_t(j)];
    s->P = lm.params + j;
    // A recurrent layer saves exactly the sub-pass containing the checkpoint. At a cut the next sub-pass
    // saves its input state, which is the preceding sub-pass's output state.
    s->pass_snap = snap >= s->position && snap < s->position + sub[size_t(j)].rows ? snap : -1;
  };
  const size_t nodes = ps.p->nodes.size();
  const bool pageable = !s->page_layers.empty();
  auto kv_of = [&](size_t i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i]) return -1;
    if (const auto* a = std::get_if<AttnBlock>(ps.p->block[i])) return a->kv;
    if (const auto* r = std::get_if<RelAttnBlock>(ps.p->block[i])) return r->kv;
    return -1;
  };
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(s->st, &cs));
  const bool prof = s->profile && cs == cudaStreamCaptureStatusNone;
  if (prof)
    while (s->prof_ev.size() < nodes + 1) {
      cudaEvent_t e;
      CK(cudaEventCreate(&e));
      s->prof_ev.push_back(e);
    }
  if (prof) CK(cudaEventRecord(s->prof_ev[0], s->st));
  // Earlier sub-passes write into the same cache a later one reads. A copy launched ahead on another
  // stream (including a different staging parity) could read that range before its producer writes it.
  s->stage_begin({}, st);
  // A MoE node's cold experts start their copies as soon as the MoE node before it let their slots go (after its last
  // sub-pass's use of each), beside the nodes between them: the attention over every sub-pass.
  auto moe_at = [&](size_t from) {
    for (size_t k = from; k < nodes; ++k)
      if (ps.p->nodes[k].kind == FLYX_NODE_RUN && ps.p->block[k] && std::holds_alternative<MoeBlock>(*ps.p->block[k]))
        return k;
    return nodes;
  };
  size_t held = moe_at(0);
  std::unique_ptr<ExpertNodeHold> hold;
  if (held < nodes) hold = std::make_unique<ExpertNodeHold>(sub.front(), ps.p->nodes[held], ps.p->block[held]);
  int max_sub_rows = 0;
  std::vector<int> sub_rows_vec(static_cast<size_t>(subs), 0);
  for (int j = 0; j < subs; ++j) {
    sub_rows_vec[size_t(j)] = sub[size_t(j)].rows;
    max_sub_rows = std::max(max_sub_rows, sub[size_t(j)].rows);
  }
  auto* bm = const_cast<flyx_bmodel*>(m);
  // Manifest multi-slice offsets follow slice_rows(rows, sub_rows) from row 0; an unaligned follow-up turn shifts
  // slice boundaries, so fall back to direct fixed-VA mapping when pos0 is not alignment-aligned on subs > 1.
  const bool aligned_slices = (subs <= 1) || (pos0 % lm.alignment == 0);
  paged::PagedPassScope paged_pass(bm, st, ps.rows, lm.sub_rows, /*layer_major=*/true, /*active=*/true,
                                   ps.p->temporary, s, aligned_slices);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  row_scope.attach(res.data(), first.data(), sub_rows_vec.data(), subs);
  int visit_idx = 0;
  for (size_t i = 0; i < nodes; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    const auto* rel_blk = (nd.kind == FLYX_NODE_RUN && blk) ? std::get_if<RelAttnBlock>(blk) : nullptr;
    const bool is_std_mixer = (nd.kind == FLYX_NODE_RUN && blk) &&
                              (std::holds_alternative<AttnBlock>(*blk) || std::holds_alternative<GdnBlock>(*blk));
    const Block* next_blk = (i + 1 < nodes && ps.p->nodes[i + 1].kind == FLYX_NODE_RUN) ? ps.p->block[i + 1] : nullptr;
    const auto* moe_next = next_blk ? std::get_if<MoeBlock>(next_blk) : nullptr;
    const bool mlp_next = next_blk && std::holds_alternative<MlpBlock>(*next_blk);
    const bool pair_rel_moe =
        rel_blk && moe_next && is_compact_moe(*moe_next) &&
        !(s->m->offload && s->m->offload->wraps_node(size_t(ps.p->nodes[i + 1].block)));
    const bool pair_std_ffn =
        is_std_mixer && (mlp_next || moe_next != nullptr) &&
        !(s->m->offload && s->m->offload->wraps_node(size_t(ps.p->nodes[i + 1].block)));
    const bool pair_visit = pair_rel_moe || pair_std_ffn;
    if (pair_visit) {
      const flyx_node& nd_ffn = ps.p->nodes[i + 1];
      const Block* blk_ffn = ps.p->block[i + 1];
      size_t tap_end = i + 2;
      while (tap_end < nodes && ps.p->nodes[tap_end].kind == FLYX_NODE_TAP) ++tap_end;
      const int flushed_kv = pageable ? kv_of(i) : -1;
      auto run_visit = [&] {
        for (int j = 0; j < subs; ++j) {
          at(j);
          Pass& cur = sub[size_t(j)];
          if (pair_rel_moe) {
            const size_t ws_attn = carve_prefill_workspace(m, cur.rows, ps.rows, WorkspaceOpKind::rel_attn,
                                                           rel_blk->window == 0, rel_blk->loop_rank > 0, 0, nullptr,
                                                           nullptr);
            const size_t ws_moe = carve_prefill_workspace(m, cur.rows, ps.rows, WorkspaceOpKind::moe, false,
                                                          moe_next->loop_rank > 0, moe_next->n_experts, nullptr,
                                                          nullptr);
            paged_pass.begin_step(FLYX_RES_STEP_LAYER, visit_idx, j, std::max(ws_attn, ws_moe));
            row_scope.bind_step(FLYX_RES_STEP_LAYER, visit_idx, j, rel_blk->loop_rank > 0, &cur);
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::rel_attn, rel_blk->window == 0,
                               rel_blk->loop_rank > 0, 0, &cur);
            if (audit::on()) audit::step("attn", nd.block, cur.rows);
            ps.p->impl[i]->fn(cur, nd, blk);
            if (flushed_kv >= 0) s->flush_page_layer(flushed_kv, s->position, cur.rows);
            if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::moe, false, moe_next->loop_rank > 0,
                               moe_next->n_experts, &cur);
            if (audit::on()) audit::step("moe", nd_ffn.block, cur.rows);
            ps.p->impl[i + 1]->fn(cur, nd_ffn, blk_ffn);
          } else {
            const size_t ws_gen = carve_prefill_workspace(m, cur.rows, ps.rows, WorkspaceOpKind::generic, true,
                                                          m->need.max_loop_rank > 0, m->need.moe_experts, nullptr,
                                                          nullptr);
            paged_pass.begin_step(FLYX_RES_STEP_LAYER, visit_idx, j, ws_gen);
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::generic, true, m->need.max_loop_rank > 0,
                               m->need.moe_experts, &cur);
            if (audit::on())
              if (const char* k = audit_step_kind(nd, blk)) audit::step(k, nd.block, cur.rows);
            ps.p->impl[i]->fn(cur, nd, blk);
            if (flushed_kv >= 0) s->flush_page_layer(flushed_kv, s->position, cur.rows);
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::generic, true, m->need.max_loop_rank > 0,
                               m->need.moe_experts, &cur);
            if (audit::on())
              if (const char* k = audit_step_kind(nd_ffn, blk_ffn)) audit::step(k, nd_ffn.block, cur.rows);
            ps.p->impl[i + 1]->fn(cur, nd_ffn, blk_ffn);
          }
          paged_pass.issue_next_pull();
          for (size_t ti = i + 2; ti < tap_end; ++ti) {
            if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::tap, false, false, 0, &cur);
            if (audit::on()) audit::step("tap", ps.p->nodes[ti].block, cur.rows);
            ps.p->impl[ti]->fn(cur, ps.p->nodes[ti], ps.p->block[ti]);
          }
          flush_pending_post_conv(cur, false);
          paged_pass.end_step();
          row_scope.on_step_end(j);
        }
      };
      if (s->m->offload && s->m->offload->wraps_node(size_t(nd.block))) {
        auto lease = s->m->offload->lease_node(nd.block, false, st);
        lease.wait();
        run_visit();
        lease.release();
      } else {
        run_visit();
      }
      ++visit_idx;
      s->position = pos0;
      s->P = P0;
      if (prof) {
        for (size_t k = i + 1; k <= tap_end; ++k) CK(cudaEventRecord(s->prof_ev[k], s->st));
      }
      const size_t moe_idx = i + 1;
      i = tap_end - 1;
      if (moe_idx == held) {
        hold.reset();
        held = moe_at(i + 1);
        if (held < nodes) hold = std::make_unique<ExpertNodeHold>(sub.front(), ps.p->nodes[held], ps.p->block[held]);
      }
      continue;
    }

    const bool takes_pending =
        nd.kind == FLYX_NODE_RUN && blk &&
        (std::holds_alternative<RelAttnBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
    // The head of the pass's last row: the last sub-pass's.
    const bool last_only = nd.kind == FLYX_NODE_RUN && blk && nd.arg0 && std::holds_alternative<HeadBlock>(*blk);
    const bool is_embed = nd.kind == FLYX_NODE_RUN && blk && std::holds_alternative<EmbedBlock>(*blk);
    const bool is_res_mix = nd.kind == FLYX_NODE_RES_MIX;
    const bool is_drafter_ctx = is_paged_drafter_context(nd, blk);
    size_t trailing_tap_end = i + 1;
    if (is_embed || is_res_mix) {
      while (trailing_tap_end < nodes &&
             (ps.p->nodes[trailing_tap_end].kind == FLYX_NODE_TAP ||
              (is_embed && (ps.p->nodes[trailing_tap_end].kind == FLYX_NODE_RES_RESET ||
                            ps.p->nodes[trailing_tap_end].kind == FLYX_NODE_LOOP_PRELUDE)))) {
        ++trailing_tap_end;
      }
      while (trailing_tap_end > i + 1 && ps.p->nodes[trailing_tap_end - 1].kind != FLYX_NODE_TAP) --trailing_tap_end;
    } else if (is_drafter_ctx) {
      while (trailing_tap_end < nodes &&
             is_paged_drafter_context(ps.p->nodes[trailing_tap_end], ps.p->block[trailing_tap_end])) {
        ++trailing_tap_end;
      }
    }
    const bool head_follows_mix =
        is_res_mix && trailing_tap_end < nodes && ps.p->nodes[trailing_tap_end].kind == FLYX_NODE_RUN &&
        ps.p->block[trailing_tap_end] && std::holds_alternative<HeadBlock>(*ps.p->block[trailing_tap_end]);
    const bool is_head = nd.kind == FLYX_NODE_RUN && blk && std::holds_alternative<HeadBlock>(*blk);
    const int flushed_kv = pageable ? kv_of(i) : -1;
    WorkspaceOpKind ws_kind;
    bool ws_global = true, ws_loop = false, ws_leave = false;
    int ws_moe_e = 0, ws_op_rows = max_sub_rows;
    classify_node_workspace(m, nd, blk, max_sub_rows, ps.rows, &ws_kind, &ws_global, &ws_loop, &ws_moe_e, &ws_op_rows,
                            &ws_leave);
    auto run_subs = [&] {
      for (int j = last_only ? subs - 1 : 0; j < subs; ++j) {
        at(j);
        Pass& cur = sub[size_t(j)];
        bool close_step = false;
        if (!ws_leave) {
          const int cur_op_r = (ws_kind == WorkspaceOpKind::head && last_only) ? 1 : cur.rows;
          const size_t need_ws =
              carve_prefill_workspace(m, cur_op_r, ps.rows, ws_kind, ws_global, ws_loop, ws_moe_e, nullptr, nullptr);
          if (is_embed) {
            paged_pass.begin_step(FLYX_RES_STEP_EMBED, -1, j, need_ws);
            row_scope.bind_step(FLYX_RES_STEP_EMBED, -1, j, /*need_loop=*/false, &cur);
            close_step = true;
          } else if (is_res_mix) {
            paged_pass.begin_step(FLYX_RES_STEP_HEAD, -1, j, need_ws);
            row_scope.bind_step(FLYX_RES_STEP_HEAD, -1, j, /*need_loop=*/false, &cur);
            close_step = !(head_follows_mix && j + 1 == subs);
          } else if (is_head && (paged_pass.active_step_index() >= 0 || row_scope.rows_active())) {
            paged_pass.map_workspace_only(need_ws);
            if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
            close_step = true;
          } else if (is_head && paged_pass.plan_active()) {
            paged_pass.begin_step(FLYX_RES_STEP_HEAD, -1, j, need_ws);
            close_step = true;
          } else if (is_drafter_ctx) {
            paged_pass.begin_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, j, need_ws);
            row_scope.bind_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, j, /*need_loop=*/false, &cur);
            close_step = true;
          } else {
            paged_pass.map_workspace_only(need_ws);
          }
          paged_pass.bind_op(m, cur_op_r, ps.rows, ws_kind, ws_global, ws_loop, ws_moe_e, &cur);
        } else if (row_scope.rows_active()) {
          cur.v.b.x = cur.res->x_cur;
        }
        if (!takes_pending) flush_pending_post_conv(cur, true);
        if (audit::on())
          if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, cur.rows);
        ps.p->impl[i]->fn(cur, nd, blk);
        if (close_step) paged_pass.issue_next_pull();
        for (size_t ti = i + 1; ti < trailing_tap_end; ++ti) {
          if (row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
          if (ps.p->nodes[ti].kind == FLYX_NODE_TAP) {
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::tap, false, false, 0, &cur);
            if (audit::on()) audit::step("tap", ps.p->nodes[ti].block, cur.rows);
            ps.p->impl[ti]->fn(cur, ps.p->nodes[ti], ps.p->block[ti]);
          } else if (is_paged_drafter_context(ps.p->nodes[ti], ps.p->block[ti])) {
            paged_pass.bind_op(m, cur.rows, ps.rows, WorkspaceOpKind::drafter_context, true, ws_loop, 0, &cur);
            if (audit::on())
              if (const char* kind = audit_step_kind(ps.p->nodes[ti], ps.p->block[ti]))
                audit::step(kind, ps.p->nodes[ti].block, cur.rows);
            ps.p->impl[ti]->fn(cur, ps.p->nodes[ti], ps.p->block[ti]);
          } else {
            ps.p->impl[ti]->fn(cur, ps.p->nodes[ti], ps.p->block[ti]);
          }
        }
        if (flushed_kv >= 0) s->flush_page_layer(flushed_kv, s->position, cur.rows);
        if (close_step) {
          flush_pending_post_conv(cur, false);
          paged_pass.end_step();
          row_scope.on_step_end(j);
        } else if (nd.kind == FLYX_NODE_LOOP_NEXT) {
          row_scope.on_step_end(j);
        }
      }
    };
    if (s->m->offload && nd.kind == FLYX_NODE_RUN && s->m->offload->wraps_node(size_t(nd.block))) {
      auto lease = s->m->offload->lease_node(nd.block, false, st);
      lease.wait();
      run_subs();
      lease.release();
    } else {
      run_subs();
    }
    s->position = pos0;
    s->P = P0;
    if (prof) {
      for (size_t k = i + 1; k <= trailing_tap_end; ++k) CK(cudaEventRecord(s->prof_ev[k], s->st));
    }
    i = trailing_tap_end - 1;
    if (i == held) {
      hold.reset();
      held = moe_at(i + 1);
      if (held < nodes) hold = std::make_unique<ExpertNodeHold>(sub.front(), ps.p->nodes[held], ps.p->block[held]);
    }
    continue;
  }
  bool expert_work = false, ahead_work = false;
  for (int j = 0; j < subs; ++j) {
    at(j);
    expert_work = expert_work || res[size_t(j)].expert_work;
    ahead_work = ahead_work || res[size_t(j)].ahead_work;
    flush_pending_post_conv(sub[size_t(j)], true);
  }
  s->position = pos0;
  s->P = P0;
  if (expert_work) CK(cudaStreamWaitEvent(st, s->expert_side.join, 0));
  if (ahead_work) CK(cudaStreamWaitEvent(st, s->ahead_side.join, 0));
  s->stage_end(st);
  if (pageable && ps.pages_flushed) *ps.pages_flushed = true;
  if (!prof) return;
  CK(cudaEventSynchronize(s->prof_ev[nodes]));
  for (size_t i = 0; i < nodes; ++i) {
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, s->prof_ev[i], s->prof_ev[i + 1]));
    auto& e = s->prof["prefill: " + node_name(ps.p->nodes[i], ps.p->block[i])];
    e.ms += ms;
    ++e.calls;
  }
  ++s->prof["prefill: (passes)"].calls;
}

}  // namespace

void forward(const Pass& ps, int copy_prefix) {
  const int sub_rows = ps.round ? 0 : layer_major_rows_of(ps.p);
  if (ps.sub < 0 && sub_rows > 0 && ps.rows > sub_rows) return forward_layer_major(ps);
  forward_nodes(ps, 0, ps.p->nodes.size(), copy_prefix);
}

void forward_target(const Pass& ps, int copy_prefix) {
  forward_nodes(ps, target_start(ps.p), ps.p->nodes.size(), copy_prefix);
}

bool sequential_draft(const flyx_plan* p) {
  for (size_t i = 0; i < p->nodes.size(); ++i)
    if (p->nodes[i].kind == FLYX_NODE_DRAFT && p->block[i])
      return std::holds_alternative<MtpBlock>(*p->block[i]) || std::holds_alternative<DSparkBlock>(*p->block[i]) ||
             std::holds_alternative<Eagle4Block>(*p->block[i]) ||
             std::holds_alternative<KvSharedMtpBlock>(*p->block[i]);
  return false;
}

void draft_step_range(const Pass& ps, int start, int end) {
  for (size_t i = 0; i < ps.p->nodes.size(); ++i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_DRAFT || !ps.p->block[i]) continue;
    const bool fused = ps.p->impl[i] != &kGeneric;
    if (const auto* t = std::get_if<MtpBlock>(ps.p->block[i])) {
      mtp_draft(ps, *t, end, fused, start);
    } else if (const auto* e = std::get_if<Eagle4Block>(ps.p->block[i])) {
      eagle4_draft(ps.s, *e, end, ps.v.L, fused, start);
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(ps.p->block[i])) {
      kv_shared_mtp_draft(ps.s, *g, end, ps.v.L, fused, start);
    } else if (const auto* d = std::get_if<DFlashBlock>(ps.p->block[i])) {
      draft_block(ps.s, *d, end, ps.v.L, ps.p->nodes[i].arg1 == FLYX_DRAFT_TREE, fused);
    } else if (const auto* ds = std::get_if<DSparkBlock>(ps.p->block[i])) {
      dspark_draft(ps.s, *ds, end, ps.v.L, fused, start, ps.p->width);
    }
    return;
  }
}

void run_node(const Pass& ps, const flyx_node& n, const Block* b) {
  auto* s = ps.s;
  const RowView& rv = ps.v;
  cudaStream_t st = rv.L.st;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      if (const auto* e = std::get_if<EmbedBlock>(b)) {
        if (ps.round) build_rows(s->P, s->drafts, -1, rv.b.tokens, ps.rows, st);
        if (ps.res && ps.res->pass_ple) {
          const PleBlock* pb = ps.res->pass_ple;
          ps.res->pass_ple = nullptr;
          ple_prefetch_begin(ps, *pb);
        }
        if (residual16(ps)) {
          embed(rv.b.tokens, e->table, e->hidden, x16_of(rv), ps.rows, st);
          if (ps.n_embeds > 0)
            embed_scatter(nullptr, x16_of(rv), e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
        } else if (e->has_norm) {
          embed_tokens(*e, rv.b.tokens, rv.b.h, ps.rows, st);
          rmsnorm(rv.b.h, e->hidden, e->norm.w, e->norm.offset, e->norm.eps, rv.b.x, e->hidden, ps.rows, e->hidden, st);
          if (ps.n_embeds > 0) embed_scatter(rv.b.x, nullptr, e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
        } else {
          embed_tokens(*e, rv.b.tokens, rv.b.x, ps.rows, st);
          if (ps.n_embeds > 0) {
            embed_scatter(rv.b.x, nullptr, e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
            // fusion=0 beside a bf16 residual: the injected rows as the fused path stores them (the table's are bf16)
            if (residual16_pass(ps)) round_rows_bf16(rv.b.x, e->hidden, e->hidden, ps.rows, st);
          }
        }
      } else if (const auto* hc = std::get_if<HcBlock>(b)) {
        hc_layer(ps, *hc);
      } else if (const auto* p = std::get_if<PleBlock>(b)) {
        ple_layer(ps, *p);
      } else if (const auto* q = std::get_if<PerLayerInputBlock>(b)) {
        per_layer_input_layer(ps, *q);
      } else if (const auto* g = std::get_if<GdnBlock>(b)) {
        gdn_layer(ps, *g);
      } else if (const auto* a = std::get_if<AttnBlock>(b)) {
        attn_layer(ps, *a);
      } else if (const auto* r = std::get_if<RelAttnBlock>(b)) {
        rel_attn_layer(ps, *r);
      } else if (const auto* f = std::get_if<MlpBlock>(b)) {
        mlp_layer(ps, *f);
      } else if (const auto* me = std::get_if<MoeBlock>(b)) {
        moe_layer(ps, *me);
      } else if (!n.arg0) {
        head(ps, std::get<HeadBlock>(*b), false);
      } else {
        const auto& hb = std::get<HeadBlock>(*b);
        if (ps.sample_last) {
          head(ps, hb, true);
          const float* head_src = (!hb.norm.w && !residual16(ps)) ? (rv.b.x + size_t(ps.rows - 1) * hb.hidden) : rv.b.h;
          CK(cudaMemcpyAsync(s->head_h, head_src, size_t(hb.hidden) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        } else {
          head_norm(hb, rv, ps.rows - 1, 1, s->head_h, residual16(ps));
        }
        s->head_captured = true;
      }
      break;
    case FLYX_NODE_TAP: {
      int head_idx = -1, feats_off = 0;
      if (const auto* df = std::get_if<DFlashBlock>(b)) {
        head_idx = df->head;
        feats_off = df->feats_offset;
      } else if (const auto* e = std::get_if<Eagle4Block>(b)) {
        feats_off = e->feats_offset;  // residual rows only (block_of: no normed tap)
      } else {
        const auto& ds = std::get<DSparkBlock>(*b);
        head_idx = ds.head;
        feats_off = ds.feats_offset;
      }
      float* paged_tap_dst = resolve_paged_tap_write(s->m, ps, n.block, n.arg0);
      float* tap_dst = paged_tap_dst ? paged_tap_dst : (rv.b.feats + feats_off);
      const int tap_ld = paged_tap_dst ? s->m->hidden : rv.ld_feats;
      const int tap_slot = paged_tap_dst ? 0 : n.arg0;
      if (n.arg1 == FLYX_TAP_HC_MEAN) {
        tap_copy(rv.b.hc_wide, s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st, s->m->need.hc_streams);
      } else if (n.arg1 == FLYX_TAP_NORMED) {
        const auto& hb = block<HeadBlock>(s->m, head_idx);
        if (hb.norm.w) {
          if (residual16(ps))
            rmsnorm(x16_of(rv), s->m->hidden, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h, s->m->hidden, ps.rows,
                    s->m->hidden, st);
          else
            rmsnorm(rv.b.x, s->m->hidden, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h, s->m->hidden, ps.rows,
                    s->m->hidden, st);
          tap_copy(rv.b.h, s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st);
        } else if (residual16(ps)) {
          tap_copy(x16_of(rv), s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st);
        } else {
          tap_copy(rv.b.x, s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st);
        }
      } else if (residual16(ps)) {
        tap_copy(x16_of(rv), s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st);
      } else {
        tap_copy(rv.b.x, s->m->hidden, tap_dst, tap_ld, tap_slot, ps.rows, st);
      }
      break;
    }
    case FLYX_NODE_DRAFT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_draft(ps, *t, n.arg0);
      else if (const auto* e = std::get_if<Eagle4Block>(b))
        n.arg1 == FLYX_DRAFT_TREE ? eagle4_draft_tree(s, *e, n.arg0, rv.L) : eagle4_draft(s, *e, n.arg0, rv.L);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_draft(s, *g, n.arg0, rv.L);
      else if (const auto* v = std::get_if<DvBlock>(b)) dv_draft(s, *v, n.arg0, rv.L);
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_draft(s, *ds, n.arg0, rv.L);
      else draft_block(s, std::get<DFlashBlock>(*b), n.arg0, rv.L, n.arg1 == FLYX_DRAFT_TREE);
      break;
    case FLYX_NODE_CONTEXT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_context(ps, *t);
      else if (const auto* e = std::get_if<Eagle4Block>(b)) eagle4_context(ps, *e);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_context(ps, *g);
      else if (const auto* v = std::get_if<DvBlock>(b); v && ps.round) dv_context_unless_noop(ps, *v);
      else if (v) forget_canvas(s, st);  // a prefill's: the canvas starts over
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_context(ps, *ds);
      else draft_context(ps, std::get<DFlashBlock>(*b));
      break;
    case FLYX_NODE_ACCEPT: {
      const bool conf = ps.p->has_draft && !ps.p->tree && ps.draft_conf;
      const float* dp = conf ? s->draft_prob : nullptr;
      const float* dm = conf ? s->draft_margin : nullptr;
      const int w = ps.width();
      if (ps.p->tree || ps.relaxed) {
        // A wide round's relaxed rules read each draft's logit as its head gathered it (child_logits; ld 0).
        const bool wide = ps.rows > FLYX_MAX_ROWS;
        accept_tree(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply,
                    ps.p->tree ? s->tree : nullptr, !ps.relaxed ? nullptr : wide ? s->child_z : rv.logits,
                    wide ? 0 : s->m->vocab, s->accept_stats, st, dp, dm);
        if (ps.p->tree) compact_path(ps);
      } else {
        accept(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply, st, dp, dm);
      }
      break;
    }
    case FLYX_NODE_COMMIT: commit(ps); break;
    case FLYX_NODE_GIVEN: given_drafts(s->P, s->oracle, n.arg0, s->drafts, st); break;
    case FLYX_NODE_RES_RESET:
      ps.res->res_n = 0;
      ps.res->prelude_n = 0;
      ps.res->loop_n = 0;
      break;
    case FLYX_NODE_LOOP_PRELUDE: {
      if (ps.res && ps.res->paged_rows) {
        auto* pr = ps.res->paged_rows;
        pr->prelude_cur_obj = pr->x_cur_obj;
        for (int k = 0; k < ps.res->res_n; ++k) pr->prelude_objs[k] = pr->res_objs[k];
        ps.res->prelude_n = ps.res->res_n;
        break;
      }
      if (!ps.round) {
        throw std::logic_error("cuda: prefill LOOP_PRELUDE requires paged row_result state (no carried-row slab fallback)");
      }
      const size_t row_bytes = size_t(ps.rows) * size_t(s->m->hidden) * sizeof(float);
      CK(cudaMemcpyAsync(rv.b.prelude_cur, rv.b.x, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ps.res->res_n > 0)
        CK(cudaMemcpyAsync(rv.b.prelude_blocks, rv.b.res_bank, size_t(ps.res->res_n) * row_bytes,
                           cudaMemcpyDeviceToDevice, st));
      ps.res->prelude_n = ps.res->res_n;
      break;
    }
    case FLYX_NODE_LOOP_NEXT: {
      if (ps.res && ps.res->paged_rows) {
        auto* pr = ps.res->paged_rows;
        const int skip = ps.res->prelude_n + 1;
        const int ln = std::max(0, ps.res->res_n - skip);
        pr->loop_bank_out_obj = pr->x_cur_obj;
        for (int k = 0; k < ln; ++k) pr->loop_objs[k] = pr->res_objs[skip + k];
        ps.res->loop_n = ln;
        pr->x_cur_obj = pr->prelude_cur_obj;
        for (int k = 0; k < ps.res->prelude_n; ++k) pr->res_objs[k] = pr->prelude_objs[k];
        ps.res->res_n = ps.res->prelude_n;
        break;
      }
      if (!ps.round) {
        throw std::logic_error("cuda: prefill LOOP_NEXT requires paged row_result state (no carried-row slab fallback)");
      }
      const size_t row_bytes = size_t(ps.rows) * size_t(s->m->hidden) * sizeof(float);
      const int skip = ps.res->prelude_n + 1;
      const int ln = std::max(0, ps.res->res_n - skip);
      CK(cudaMemcpyAsync(rv.b.loop_bank_out, rv.b.x, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ln > 0)
        CK(cudaMemcpyAsync(rv.b.loop_bank, rv.b.res_bank + size_t(skip) * size_t(ps.rows) * size_t(s->m->hidden),
                           size_t(ln) * row_bytes, cudaMemcpyDeviceToDevice, st));
      ps.res->loop_n = ln;
      CK(cudaMemcpyAsync(rv.b.x, rv.b.prelude_cur, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ps.res->prelude_n > 0)
        CK(cudaMemcpyAsync(rv.b.res_bank, rv.b.prelude_blocks, size_t(ps.res->prelude_n) * row_bytes,
                           cudaMemcpyDeviceToDevice, st));
      ps.res->res_n = ps.res->prelude_n;
      break;
    }
    case FLYX_NODE_RES_MIX: {
      const int H = s->m->hidden;
      if (ps.res && ps.res->paged_rows) {
        float* cur_x = ps.res->x_cur ? ps.res->x_cur : rv.b.x;
        attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, cur_x, s->m->vec_weights.at(n.arg0), 1,
                          ps.rows, H, rv.b.h, st);
        CK(cudaMemcpyAsync(cur_x, rv.b.h, size_t(ps.rows) * size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        break;
      }
      if (!ps.round) {
        throw std::logic_error("cuda: prefill RES_MIX requires paged row_result state (no carried-row slab fallback)");
      }
      attn_res_mix(rv.b.res_bank, ps.res->res_n, rv.b.x, s->m->vec_weights.at(n.arg0), 1, ps.rows, H, rv.b.h, st);
      CK(cudaMemcpyAsync(rv.b.x, rv.b.h, size_t(ps.rows) * size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
      break;
    }
    default: throw std::runtime_error("cuda: unknown node kind " + std::to_string(n.kind));
  }
}

// Whether this backend runs a DV node: the tree a round asks for (dv_tree_takes: the kernels' limits) and, after the
// round, the canvas pass through the target's blocks (no: why).  Asked by lower, never by supported(): a round the
// kernels cannot draft is a plan the engine goes without (it decodes without DV and says why), not a model that does
// not load.
bool dv_runs(const flyx_bmodel* m, const DvBlock& v, const flyx_node& n, std::string* why) {
  if (n.kind == FLYX_NODE_DRAFT) {
    if (n.arg1 != FLYX_DRAFT_TREE) return *why = "DV drafts trees only", false;
    const int depths = std::min(v.slots - 1, n.arg0);
    return dv_tree_takes(v.tree, n.arg0, v.tree == FLYX_DV_TREE_BEAM ? v.beam : v.pool_ranks, depths, why);
  }
  for (int j = 0; j < v.n_layers; ++j) {
    const DvLayer& l = block<DvLayer>(m, v.first_layer + j);
    const AttnBlock& a = block<AttnBlock>(m, l.attn);
    if (a.gate) return *why = "DV's canvas pass runs attention without an output gate", false;
    // dv_context: q|k|v at w_in's three offsets, rope_table's rotary, 1 / sqrt(hd), o and down added as they are
    if (a.rope || a.v_from_k || a.v_eps > 0.f || a.kv_shared || a.post_norm.w ||
        a.scale != 1.f / std::sqrt(float(a.hd)) || !block<MlpBlock>(m, l.mlp).plain())
      return *why = "DV's canvas pass runs attention with plain rotary, its own k and v, 1 / sqrt(head dim) and no "
                    "norm after o, and a SwiGLU MLP with no norm after down, out scale or per-layer stage",
             false;
  }
  return true;
}

namespace {
// The AttnRes bank's, the prelude's and the loop bank's deepest entries a prefill plan keeps (the counters
// run_node and the attentions keep: RES_RESET, a pushing attention, LOOP_PRELUDE, LOOP_NEXT): a layer-major pass's
// slots hold these, not RowNeeds::max_bank.
int layer_major_depths(flyx_bmodel* m, const flyx_program& prog, LayerMajor* lm) {
  int res = 0, prelude = 0, loop = 0;
  for (int i = 0; i < prog.n_nodes; ++i) {
    const flyx_node& n = prog.nodes[i];
    if (n.kind == FLYX_NODE_RES_RESET) {
      res = prelude = loop = 0;
    } else if (n.kind == FLYX_NODE_LOOP_PRELUDE) {
      prelude = res;
    } else if (n.kind == FLYX_NODE_LOOP_NEXT) {
      loop = std::max(0, res - (prelude + 1));
      res = prelude;
    } else if (n.kind == FLYX_NODE_RUN) {
      std::string err;
      const Block* block = block_of(m, n, &err);
      if (!err.empty()) return fail("prefill layout: " + err);
      if (const auto* a = block ? std::get_if<RelAttnBlock>(block) : nullptr; a && a->res_push) ++res;
    }
    lm->res_depth = std::max(lm->res_depth, res);
    lm->prelude_depth = std::max(lm->prelude_depth, prelude);
    lm->loop_depth = std::max(lm->loop_depth, loop);
  }
  lm->depths = true;
  return 0;
}

bool prefill_sub_rows_valid(int rows, int sub_rows, int alignment) {
  if (rows <= sub_rows) return true;
  // Both sides of a cut must use the prefill kernels. An aligned cut may have to move by one
  // chunk when it would leave a tail on the round kernels.
  const int minimum = 2 * FLYX_MAX_ROWS + alignment;
  return sub_rows >= minimum && sub_rows % alignment == 0;
}

int explicit_prefill_layout(flyx_bmodel* m, const flyx_program& prog, LayerMajor* out) {
  if (prog.phase != FLYX_PHASE_PREFILL || prog.max_rows < 1 ||
      prog.n_nodes < 1 || !prog.nodes)
    return fail("prefill layout: invalid prefill program");
  if (prog.order == FLYX_PROGRAM_ORDER_PASS_BY_PASS) {
    if (prog.sub_rows != 0 || prog.max_rows > kMaxPrefillRows)
      return fail("prefill layout: invalid pass_by_pass width");
    return 0;
  }
  if (prog.order != FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("prefill layout: an explicit order is required");
  std::string reason;
  if (!layer_major_model_takes(m, &reason)) return fail("prefill layout: " + reason);
  if ((m->max_ctx > 0 && prog.max_rows > m->max_ctx) || prog.sub_rows <= 0 || prog.sub_rows > kMaxPrefillRows)
    return fail("prefill layout: pass exceeds context or sub-pass exceeds kernel row capacity");
  if (!prefill_sub_rows_valid(prog.max_rows, prog.sub_rows, m->prefill_align))
    return fail("prefill layout: sub_rows cannot keep both sides of a cut on the prefill kernels and alignment");
  if (const int rc = layer_major_depths(m, prog, out); rc != 0) return rc;
  *out = prefill_layout(m, prog.max_rows, prog.sub_rows, *out);
  return 0;
}
}  // namespace

int prefill_workspace_quote(flyx_bmodel* m, const flyx_program* prog, bool assume_ws_in_arena, uint64_t* bytes,
                          uint64_t* carried_bytes_per_row) {
  if (!m || !prog || !bytes || !carried_bytes_per_row) return fail("prefill_workspace: missing argument");
  try {
    LayerMajor lm;
    if (const int rc = explicit_prefill_layout(m, *prog, &lm); rc != 0) return rc;
    // When the active prefill PagedRuntime places per-step workspace inside the streaming arena, that arena
    // already holds carve_prefill_workspace; lower_prefill only allocates the carried buffers.
    const bool ws_in_arena =
        assume_ws_in_arena || (m->paged && m->paged->owns_prefill_workspace_in_arena(prog->max_rows, lm.sub_rows));
    const size_t layout_bytes = ws_in_arena
                                    ? prefill_carried_bytes(m, prog->max_rows, lm, carried_bytes_per_row)
                                    : prefill_layout_bytes(m, prog->max_rows, lm, carried_bytes_per_row);
    const size_t gran = vmm_supported() ? vmm_granularity() : 1;
    *bytes = (layout_bytes + gran - 1) / gran * gran;
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "prefill_workspace: ");
  }
}

int prefill_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes, uint64_t* carried_bytes_per_row) {
  return prefill_workspace_quote(m, prog, /*assume_ws_in_arena=*/false, bytes, carried_bytes_per_row);
}

int prefill_carried_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes,
                              uint64_t* carried_bytes_per_row) {
  return prefill_workspace_quote(m, prog, /*assume_ws_in_arena=*/true, bytes, carried_bytes_per_row);
}

int lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) {
  // ABI 90 (PR 4): the program names the exact path. 0/auto keeps the backend's old heuristic (default-off
  // identical); nonzero executes exactly that path and never auto-chooses (zero decisions: mismatch refuses).
  if (prog->cold_path < FLYX_PROGRAM_COLD_AUTO || prog->cold_path > FLYX_PROGRAM_COLD_CPU)
    return fail("lower: no such cold_path");
  if (prog->order < FLYX_PROGRAM_ORDER_AUTO || prog->order > FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("lower: no such order");
  LayerMajor explicit_layout;
  const bool explicit_layer = prog->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
  if (!explicit_layer && prog->sub_rows != 0) return fail("lower: sub_rows requires layer_by_layer order");
  if (explicit_layer) {
    if (const int rc = explicit_prefill_layout(m, *prog, &explicit_layout); rc != 0) return rc;
  }
  if (prog->cold_path != FLYX_PROGRAM_COLD_AUTO && m->offload) {
    const int cold = loaded_cold_path(m);
    const int allowed = cold == FLYX_PROGRAM_COLD_AUTO ? FLYX_PROGRAM_COLD_GPU_READS_RAM : cold;
    if (prog->cold_path != allowed) return fail("lower: cold_path the loaded model does not execute");
  }
  if (prog->phase == FLYX_PHASE_VISION) {
    if (prog->max_rows < 1 || prog->n_nodes < 1) return fail("lower: bad vision program");
    auto p = std::make_unique<flyx_plan>();
    p->m = m;
    p->phase = prog->phase;
    p->width = 0;
    p->max_rows = prog->max_rows;
    bool has_class = false;
    p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
    for (const auto& n : p->nodes) {
      std::string err;
      const Block* b = block_of(m, n, &err);
      if (!err.empty()) return fail("lower: " + err);
      const bool ok = n.kind == FLYX_NODE_RUN && b &&
                      (std::holds_alternative<VisionStemBlock>(*b) || std::holds_alternative<VitAttnBlock>(*b) ||
                       std::holds_alternative<VitMlpBlock>(*b) || std::holds_alternative<VisionMergeBlock>(*b));
      if (!ok) return fail("lower: vision plan contains non-vision node");
      if (const auto* stem = std::get_if<VisionStemBlock>(b)) {
        has_class = stem->cls_token.present();
        if (!ops::vision_pos_supported(stem->pos_mode, has_class)) return fail("lower: unsupported stem position mode");
      }
      if (const auto* attn = std::get_if<VitAttnBlock>(b); attn && !ops::vision_rope_supported(attn->rope_mode, has_class))
        return fail("lower: unsupported attention rotary mode");
      p->block.push_back(b);
      p->impl.push_back(&kGeneric);
    }
    if (!std::holds_alternative<VisionStemBlock>(*p->block.front()))
      return fail("lower: vision plan must begin with a vision_stem block");
    *out = p.release();
    return 0;
  }
  // A layer-major prefill pass (LayerMajor) holds more rows: its sub-passes are kMaxPrefillRows at most.
  // An explicit order overrides the legacy option. Explicit layer-major plans keep their exact layout
  // alongside shared legacy buffers so lowering or running another plan cannot reconfigure them.
  const bool layer_major_auto = prog->phase == FLYX_PHASE_PREFILL && !prog->temporary && layer_major_takes(m, nullptr);
  const bool layer_major = prog->phase == FLYX_PHASE_PREFILL &&
                           (prog->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER ||
                            (prog->order == FLYX_PROGRAM_ORDER_AUTO && layer_major_auto));
  const int legacy_sub_rows = layer_major_sub_rows(m);
  const bool layered = layer_major && (explicit_layer || legacy_sub_rows > 0);
  if (!explicit_layer && layered && !prefill_sub_rows_valid(prog->max_rows, legacy_sub_rows, m->prefill_align))
    return fail("lower: prefill_layer_major sub-pass width does not fit the recurrence alignment");
  if (prog->phase == FLYX_PHASE_PREFILL && !layered && prog->max_rows > kMaxPrefillRows)
    return fail("prefill passes of " + std::to_string(prog->max_rows) + " rows: the CUDA backend's passes take " +
                std::to_string(kMaxPrefillRows) + " at most (--prefill-chunk 1 to " + std::to_string(kMaxPrefillRows) +
                ")");
  if (prog->max_rows < 1 || (prog->phase == FLYX_PHASE_ROUND && prog->max_rows > m->given_rows) ||
      (!explicit_layer && prog->max_rows > (layered ? kMaxLayerMajorRows : kMaxPrefillRows)))
    return fail("bad row count");
  // A wide round (more rows than FLYX_MAX_ROWS): given drafts in a chain or a tree, every row its 1..16-row bits
  // (Launch::round_rows), on the generic regions and the layers that take a wide round's rows themselves (below).
  const bool wide = prog->phase == FLYX_PHASE_ROUND && prog->max_rows > FLYX_MAX_ROWS;
  auto p = std::make_unique<flyx_plan>();
  p->m = m;
  p->phase = prog->phase;
  p->width = prog->width;
  p->max_rows = prog->max_rows;
  p->temporary = prog->temporary != 0;
  p->pass_by_pass = prog->order == FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
  std::map<std::string, int> used;
  int most = 0;  // drafts the round may verify: up to a full round of given ones, else what its drafter proposes
  for (const auto& n : p->nodes) {
    std::string err;
    const Block* b = block_of(m, n, &err);
    if (!err.empty()) return fail("lower: " + err);
    if (const auto* v = b ? std::get_if<DvBlock>(b) : nullptr) {
      if (std::string why; (n.kind == FLYX_NODE_DRAFT || prog->phase == FLYX_PHASE_ROUND) && !dv_runs(m, *v, n, &why))
        return fail("lower: " + why);
      if (n.kind == FLYX_NODE_DRAFT) {
        try {
          make_dv_tables(m, n.block);  // out of GPU memory: the engine has the backend trim, and lowers again
        } catch (const OutOfDeviceMemory& e) {
          return fail_oom(std::string("lower: DV's selector tables: ") + e.what());
        } catch (const std::exception& e) {
          return fail(std::string("lower: DV's selector tables: ") + e.what());
        }
      }
    }
    if (n.kind == FLYX_NODE_RES_RESET && n.arg0 > m->need.max_bank)
      return fail("lower: RES_RESET bank depth exceeds model max_bank");
    if (n.kind == FLYX_NODE_GIVEN) most = m->given_rows - 1;
    // A wide round's drafts are given (a chain or a tree), or DV's tree (its kernels draft up to 63).
    if (wide && n.kind == FLYX_NODE_DRAFT && !(b && std::holds_alternative<DvBlock>(*b)))
      return fail("lower: a wide round verifies given drafts or DV's tree");
    if (n.kind == FLYX_NODE_GIVEN && n.arg1 == FLYX_GIVEN_TREE) p->tree = true;
    if (n.kind == FLYX_NODE_RUN && b) {
      if (const auto* a = std::get_if<AttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), a->kv) == p->tree_kv.end()) p->tree_kv.push_back(a->kv);
      } else if (const auto* r = std::get_if<RelAttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), r->kv) == p->tree_kv.end()) p->tree_kv.push_back(r->kv);
      }
    }
    if (n.kind == FLYX_NODE_DRAFT && n.arg1 == FLYX_DRAFT_TREE) {
      // The DFlash2 block's candidates make a tree (ops/draft/ref.h), DV's selector its own (its tree's T at
      // most); MTP drafts one token a step, DSpine and DFlash (one candidate a row) chains.
      const auto* v = std::get_if<DvBlock>(b);
      const auto* f = std::get_if<DFlashBlock>(b);
      const bool eagle = std::holds_alternative<Eagle4Block>(*b);
      if (!v && !eagle && !(f && !f->dspine && f->sel_topk > 1))
        return fail("lower: only DFlash2's block (of more than one candidate a row), EAGLE-4 and DV draft trees");
      // EAGLE-4's trees verify its chain of kEagleTrunk and branches beside it: of 15 drafts (narrower ones are its
      // chain with a branch or none, which its chains price better)
      if (eagle && prog->width < FLYX_MAX_ROWS - 1)
        return fail("lower: EAGLE-4 drafts trees of " + std::to_string(FLYX_MAX_ROWS - 1) + " drafts");
      p->tree = p->drafted_tree = p->has_draft = true;
      most = v ? max_drafts(*b) : FLYX_MAX_ROWS - 1;
    } else if (n.kind == FLYX_NODE_DRAFT) {
      if (n.arg1 != 0) return fail("lower: unknown draft node option " + std::to_string(n.arg1));
      p->has_draft = true;
      most = max_drafts(*b);
    }
    p->block.push_back(b);
    // A wide round runs generic regions (each GEMM via Launch::round_rows), except Hyper-Connection layers whose
    // fused up-mix kernel (hc_up_mix / hc_up_mix_q8) uses warp-level float32/dp4a dots rather than the generic
    // 3-plane GEMM and handles L.round_rows (R > FLYX_MAX_ROWS) without staging so wide and narrow rounds stay
    // bit-identical under fusion=1 (Gate 4), and a stack of relative-position attention's (its AttnRes bank:
    // need.max_bank) relative attention and MoE blocks, whose fused layers take a wide round's rows (rel_attn_layer,
    // moe_layer: the boundaries, the norms and the producers in 8 bits a row a block, the GEMMs on them a part of the
    // rows a launch) or run the generic layer themselves.  Another model's MoE blocks (gpt-oss's, Gemma 4's with an
    // MLP beside the experts) run the generic layer on such rows.
    const bool wide_hc = wide && ((n.kind == FLYX_NODE_RUN && b && std::holds_alternative<HcBlock>(*b)) ||
                                  (n.kind == FLYX_NODE_CONTEXT && b && std::holds_alternative<MtpBlock>(*b) &&
                                   std::get<MtpBlock>(*b).has_hc));
    const bool wide_rel = wide && n.kind == FLYX_NODE_RUN && b && m->need.max_bank > 0 &&
                          (std::holds_alternative<RelAttnBlock>(*b) || std::holds_alternative<MoeBlock>(*b));
    p->impl.push_back(wide && !wide_hc && !wide_rel ? &kGeneric : resolve(m, n, b, p->max_rows));
    if (p->impl.back() != &kGeneric) ++used[node_name(n, b) + ": " + p->impl.back()->name];
  }
  if (prog->phase == FLYX_PHASE_ROUND && prog->width > most)
    return fail("round width exceeds what the drafter can propose");
  // A round writes one entry of the result ring (its accept: new_entry), the one ring_publish copies to the host.
  if (prog->phase == FLYX_PHASE_ROUND &&
      std::count_if(p->nodes.begin(), p->nodes.end(), [](const flyx_node& n) { return n.kind == FLYX_NODE_ACCEPT; }) != 1)
    return fail("lower: a round has exactly one accept node");
  if (prog->n_checkpoints > 0) {
#if CUDART_VERSION < 12040
    return fail("lower: adaptive stopping plans need CUDA 12.4+");
#else
    if (!m->allows_graphs()) return fail("lower: adaptive stopping plans need CUDA graphs");
    if (prog->phase != FLYX_PHASE_ROUND || !p->has_draft || p->tree || !prog->checkpoints ||
        prog->n_checkpoints < 2 || prog->n_checkpoints > FLYX_MAX_STOP_BUCKETS || prog->width >= FLYX_MAX_ROWS)
      return fail("lower: invalid adaptive stopping checkpoints");
    for (int i = 0; i < prog->n_checkpoints; ++i) {
      const int c = prog->checkpoints[i];
      if (c < 1 || c > prog->width || (i > 0 && c <= prog->checkpoints[i - 1]))
        return fail("lower: adaptive checkpoints must be strictly increasing within [1, width]");
    }
    if (prog->checkpoints[prog->n_checkpoints - 1] != prog->width)
      return fail("lower: last adaptive checkpoint must equal plan width");
    p->checkpoints.assign(prog->checkpoints, prog->checkpoints + prog->n_checkpoints);
    p->earlier_checkpoints = prog->earlier_checkpoints != 0;
#endif
  }
  if (!p->tree) p->tree_kv.clear();
  if (p->tree && (p->phase != FLYX_PHASE_ROUND || p->width < 1)) return fail("lower: a tree is a round's drafts");
  // A tree's row reads its ancestors' history, not its siblings': the tree masks of attention (tree_kv) and the gated
  // delta net's tree recurrence give it that.  Relative-position attention scores row r at base + r against the rows
  // before it, and a ShortConv (relative attention's K/V and output convolutions, the MoE's) folds the round's rows
  // in order, with no replay of a fork: a draft after its sibling would read the sibling.  Such a target verifies
  // plain rounds, chains (its drafters' and lookup's) only.
  if (p->tree)
    for (const Block* b : p->block) {
      if (b && std::holds_alternative<RelAttnBlock>(*b))
        return fail("lower: tree rounds on relative-position attention (its rows are consecutive, not a tree's)");
      if (const auto* e = b ? std::get_if<MoeBlock>(b) : nullptr; e && e->sconv >= 0)
        return fail("lower: tree rounds on a ShortConv state (it folds the rows in order, no fork replay)");
    }
  if (wide && p->tree)  // a wide chain runs on a gated delta net (its replay holds the rows); a wide tree does not
    for (const Block* b : p->block)
      if (b && std::holds_alternative<GdnBlock>(*b))
        return fail("lower: tree rounds of more than " + std::to_string(FLYX_MAX_ROWS) +
                    " rows on a gated delta net (its tree recurrence stages 16 rows)");
  if (prog->phase == FLYX_PHASE_PREFILL) {
    // A temporary plan (a prefill loan's) has row buffers of its own: growing the shared ones while sessions live would
    // keep the old pieces mapped beside the new until every session let go of them (ensure_prefill_rows).  It is not
    // one of prefill_plans: the shared buffers' rows are the other plans'.
    if (prog->temporary || explicit_layer) {
      p->owned_layer_major = explicit_layout;
      if (const int rc = alloc_prefill_buffers(m, p.get(), prog->max_rows); rc != 0) return rc;
      if (!p->temporary) {
        try {
          std::lock_guard<std::mutex> lock(m->prefill_mu);
          m->owned_prefill_widths.insert(explicit_layout.sub_rows ? explicit_layout.sub_rows : p->max_rows);
        } catch (const std::exception& e) {
          free_prefill_buffers(m, p.get());
          return fail_exception(e, "lower: remember prefill sub-pass width: ");
        }
      }
    } else {
      if (layer_major) {
        LayerMajor depths = m->layer_major;
        if (const int rc = layer_major_depths(m, *prog, &depths); rc != 0) return rc;
        if (depths.res_depth != m->layer_major.res_depth || depths.prelude_depth != m->layer_major.prelude_depth ||
            depths.loop_depth != m->layer_major.loop_depth) {
          std::lock_guard<std::mutex> lock(m->prefill_mu);
          m->layer_major.res_depth = depths.res_depth;
          m->layer_major.prelude_depth = depths.prelude_depth;
          m->layer_major.loop_depth = depths.loop_depth;
          if (m->layer_major.sub_rows) m->prefill_rows = 0;  // laid out for shallower banks: ensure_prefill_rows again
        }
        m->layer_major.depths = true;
      } else if (m->opt.prefill_layer_major != 0 && m->verbose) {
        std::string why;
        if (!layer_major_takes(m, &why))
          std::fprintf(stderr, "flyx-cuda: prefill passes run as one, not layer-major: %s\n", why.c_str());
      }
      const std::optional<bool> force_lm = p->pass_by_pass ? std::optional<bool>(false) : std::nullopt;
      if (const int rc = ensure_prefill_rows(m, prog->max_rows, force_lm); rc != 0) return rc;
      if (m->verbose && m->layer_major.sub_rows)
        std::fprintf(stderr,
                     "flyx-cuda: prefill passes of up to %d rows layer-major in sub-passes of %d rows (banks %d/%d/%d)\n",
                     prog->max_rows, m->layer_major.sub_rows, m->layer_major.res_depth, m->layer_major.prelude_depth,
                     m->layer_major.loop_depth);
      std::lock_guard<std::mutex> lock(m->prefill_mu);
      m->prefill_plans.insert(prog->max_rows);
    }
  }
  if (m->verbose && !used.empty()) {
    std::fprintf(stderr, "flyx-cuda: %s plan (%d rows):", p->phase == FLYX_PHASE_ROUND ? "round" : "prefill",
                 p->max_rows);
    for (const auto& [k, v] : used) std::fprintf(stderr, " %s x%d;", k.c_str(), v);
    std::fprintf(stderr, "\n");
  }
  // Its graphs' size, in every session's room (graph_room): a round plan's, but for a tree of given drafts, which the
  // engine lowers and never runs (tests and tree_bench do: a session keeps those in the room the others leave).
  if (m->offload && (m->offload->experts() || m->offload->maps_experts()) && m->verbose && p->phase == FLYX_PHASE_ROUND)
    for (size_t i = 0; i < p->nodes.size(); ++i)
      if (p->nodes[i].kind == FLYX_NODE_RUN && p->block[i])
        if (const auto* f = std::get_if<MoeBlock>(p->block[i]); f && !f->cold_gu && !f->route_histogram)
          p->resident_routes += f->top_k;
  if (p->phase == FLYX_PHASE_ROUND && !(p->tree && !p->drafted_tree)) plan_lowered(m, p.get());
  if (p->phase == FLYX_PHASE_ROUND) m->round_rows = std::max(m->round_rows, std::min(p->max_rows, FLYX_MAX_ROWS));
  // (a wide tree reads no strata copy: validate_round)
  if (wide && !p->tree) m->wide_round = true;
  *out = p.release();
  return 0;
}

void plan_free(flyx_plan* p) {
  if (p && p->phase == FLYX_PHASE_ROUND) forget_graphs(p->m, p);
  if (p && p->owned_prefill_alloc) {
    if (!p->temporary) {
      const int width = p->owned_layer_major.sub_rows ? p->owned_layer_major.sub_rows : p->max_rows;
      std::lock_guard<std::mutex> lock(p->m->prefill_mu);
      auto& widths = p->m->owned_prefill_widths;
      if (const auto at = widths.find(width); at != widths.end()) widths.erase(at);
    }
    free_prefill_buffers(p->m, p);
  } else if (p && p->phase == FLYX_PHASE_PREFILL && p->m) {  // the buffers keep its rows until a narrower plan is lowered
    std::lock_guard<std::mutex> lock(p->m->prefill_mu);
    if (const auto it = p->m->prefill_plans.find(p->max_rows); it != p->m->prefill_plans.end())
      p->m->prefill_plans.erase(it);
  }
  delete p;
}

}  // namespace flyx::cuda

void flyx_seq::print_profile() {
  std::fprintf(stderr, "flyx-cuda profile (no graphs; per pass, summed over layers):\n");
  std::map<std::string, long> passes;
  for (const auto& [k, v] : prof)
    if (k.ends_with("(passes)")) passes[k.substr(0, k.size() - 8)] = v.calls;
  for (const auto& [ph, np] : passes) {
    double total = 0;
    for (const auto& [k, v] : prof)
      if (k.starts_with(ph) && !k.ends_with("(passes)")) total += v.ms;
    std::fprintf(stderr, "  %s %ld passes, %.3f ms per pass\n", ph.c_str(), np, total / np);
    for (const auto& [k, v] : prof)
      if (k.starts_with(ph) && !k.ends_with("(passes)"))
        std::fprintf(stderr, "    %-24s %8.3f ms  %5.1f%%\n", k.substr(ph.size()).c_str(), v.ms / np, 100 * v.ms / total);
  }
}
