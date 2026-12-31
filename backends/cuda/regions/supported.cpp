// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which blocks the kernels take, and the rows a prefill pass of them may have.
#include "backends/cuda/regions/layers.h"
#include "ops/vision/ref.h"

#include <algorithm>
#include <climits>

namespace flyx::cuda {

namespace {

// Whether an HC block's kernels read its rank (the MIX family's GEMMs): the static READ and WRITE never do, nor the
// EXPAND of a model of them (statics: the model has a READ or WRITE), which copies x into the streams.
bool hc_reads_rank(int phase, bool statics) {
  return phase != FLYX_HC_READ && phase != FLYX_HC_WRITE && !(phase == FLYX_HC_EXPAND && statics);
}

}  // namespace

bool supported(const flyx_bmodel* m, const Block& blk, std::string* why) {
  auto no = [&](const std::string& w) { return *why = w, false; };
  // The drafts that gather the target's embedding rows themselves (mtp_gather: MTP's and EAGLE-4's) take them as
  // stored: beside an embedding with a scale (Gemma's) they would draft from rows it never reads.
  auto scaled = [&](int embed) { return block<EmbedBlock>(m, embed).scale != 1.f; };
  if (const auto* a = std::get_if<AttnBlock>(&blk)) {
    if (!attention_block_head_dim(a->hd) || a->rot > a->hd || a->rot % 2 || a->nkv < 1 || a->nh % a->nkv)
      return no("attention dimensions outside what the CUDA kernels take (head dim 32, 64, 128, 256 or 512)");
    // (a block reading another's K/V preps q alone)
    if (!a->kv_shared && !a->q_norm.w != !a->k_norm.w)
      return no("the attention prep takes q and k norms both or neither");
    if (!a->kv_shared && a->q_norm.w && (a->q_norm.offset != a->k_norm.offset || a->q_norm.eps != a->k_norm.eps))
      return no("the attention prep takes one offset and eps for the q and k norms");
    // attn_layer adds o's normed output to the residual (norm_add), which a body does not write (backend_abi.h)
    if (a->body_only && a->post_norm.w) return no("an attention body (body_only) with a norm after o");
    // attn_layer's indexed path (a QSA layer's) attends over the block's own cache at 1 / sqrt(hd), its index keys
    // turned by rope_table's factors, and adds o straight to x; its kernels (indexed_attention.cu) have the instances
    // of qsa_attention_fits alone, and run another head dim on the strides of 256
    if (a->index_state >= 0 && !qsa_attention_fits(a->hd))
      return no("a sparse attention block of head dim " + std::to_string(a->hd) + ", which its kernels do not take" +
                more_shapes());
    if (a->index_state >= 0 &&
        (a->kv_shared || a->post_norm.w || a->rope || a->scale != 1.f / std::sqrt(float(a->hd))))
      return no("a sparse attention block reading another's K/V, or with a norm after o, proportional rotary or a "
                "scale of its own");
    const KvSpec& kv_spec = m->states.kv[size_t(a->kv)];
    if (kv_spec.nvfp4() && a->index_state >= 0 && m->opt.qsa_host_store != kQsaStoreAuto &&
        m->opt.qsa_host_store != kQsaStoreExact)
      return no("qsa_host_store other than auto/exact is not supported with --kv nvfp4 "
                "(NVFP4 K/V is already 4-bit packed in host memory)");
    // A QSA layer reads NVFP4 and FP8 caches of any shape (qsa_selected_attention; prompt passes too: attention.cpp).
    if (kv_spec.nvfp4() && a->index_state < 0 && !kv_nvfp4_supported(m->opt.kernels, a->nh, a->nkv, a->hd))
      return no(m->opt.kernels.attention == kAttnPerHead
                    ? "the option attention=head reads binary16 K/V caches only (--kv 16)"
                    : "an NVFP4 KV cache needs head dim 256 or less with 1, 2 or 4 query heads per KV head, 6 at head "
                      "dim 128 or 256, 8 at head dim 64, 128 or 256, or 16 at head dim 128, where an attention "
                      "block has " + std::to_string(a->nh / a->nkv) + " (" + std::to_string(a->nh) + " over " +
                      std::to_string(a->nkv) + ") at head dim " + std::to_string(a->hd) +
                      " (--kv fp8 or 16)" + more_shapes());
    // A QSA layer reads FP8 caches of any shape (qsa_selected_attention, in prompt passes too: attention.cpp).  A plain
    // refusal (fail: -1), which the engine's default K/V answers by opening the model again with binary16 caches; an
    // explicit --kv fp8 is refused with it.
    if (kv_spec.fp8() && a->index_state < 0 && !kv_fp8_supported(m->opt.kernels, a->nh, a->nkv, a->hd))
      return no(m->opt.kernels.attention == kAttnPerHead
                    ? "the option attention=head reads binary16 K/V caches only (--kv 16)"
                    : "an FP8 KV cache needs head dim 256 or less with 1, 2 or 4 query heads per KV head, 6 at head "
                      "dim 128 or 256, 8 at head dim 64, 128 or 256, or 16 at head dim 128, where an attention "
                      "block has " + std::to_string(a->nh / a->nkv) + " (" + std::to_string(a->nh) + " over " +
                      std::to_string(a->nkv) + ") at head dim " + std::to_string(a->hd) +
                      " (binary16 K/V: --kv 16, which the default --kv takes there)" + more_shapes());
    // The prompt kernels of FP8 and NVFP4 caches take sinks at head dims 32 and 64 alone (k_flash_prefill's): the
    // grouped kernels of 128 and 256 take none.  A plain refusal, as above.
    if (kv_spec.scaled() && a->sinks && a->index_state < 0 && a->hd > 64)
      return no("an attention block with sinks reads FP8 or NVFP4 K/V at head dim 32 or 64 alone, and one has head "
                "dim " + std::to_string(a->hd) + " (binary16 K/V: --kv 16, which the default --kv takes there)");
  } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
    if (m->states.kv[size_t(r->kv)].nvfp4())
      return no("Inkling-2's relative attention reads FP8 or binary16 K/V");
    if (!rel_attention_fits(r->nh, r->nkv, r->hd, r->d_rel) || r->conv < 2 || r->conv > 64)
      return no(std::string("rel_attn dimensions outside what the CUDA kernels take (head dim 32, 64, 128 or 256, conv "
                            "2..64)") + more_shapes());
  } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
    if (e->n_experts < 1 || e->top_k < 1 || e->top_k > e->n_experts || (e->post_conv && (e->conv < 2 || e->conv > 64)))
      return no("MoE dimensions outside what the CUDA kernels support");
    if (e->mlp >= 0 && e->latent > 0) {  // beside latent experts, its output added after theirs (moe_layer)
      const auto* sm = e->mlp < int(m->blocks.size()) ? std::get_if<MlpBlock>(&m->blocks[size_t(e->mlp)]) : nullptr;
      if (!sm || sm->hidden != e->hidden || sm->lora)
        return no("an MoE block's MLP beside its latent experts: an MLP of their width without adapters");
    } else if (e->mlp >= 0) {  // Gemma 4's MLP beside the experts: of their width, its norm after it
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
    // a body's rows are its down projection's alone (mlp): it runs SwiGLU and nothing after it,
    // which would add to a residual a body does not write (backend_abi.h); or squared ReLU, beside which
    // open's rules allow nothing after down (abi_checks.h relu2_mlp_rule)
    if (f->body_only && !f->plain() && f->act != FLYX_MOE_RELU2)
      return no("an MLP body (body_only) of another activation, a post-norm or an out scale");
  } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
    if (g->gd.dk > 128 || g->gd.ck > 8 || g->gd.nk < 1 || g->gd.nv % g->gd.nk)
      return no(
          "gated delta net dimensions outside what the CUDA kernels support (key head dim up to 128, conv up to 8)");
    if (g->gated.offset != 0.f) return no("the gated delta net's output norm takes w, not offset + w");
    if (!GdnDims::updates_built(g->gd.updates))
      return no("a gated delta product of " + std::to_string(g->gd.updates) +
                " updates (the CUDA kernels take 1 and 3)");
    // gdp_gated_norm (a gated delta product's fusion=0 prefill reads its outputs from gdn_chunk's pseudo-rows with it):
    // a warp a value head, up to 4 values a lane; 8-bit rows a group of 32 within a head
    if ((g->gd.updates > 1 || g->gd.gate_first || g->gd.norm_per_head) &&
        (g->gd.dv > 128 || (g->gd.dv % 32 && g->w_out.q8_inputs())))
      return no("a gated delta product, or a gated delta net's gate before its norm or norm per head, beside a value "
                "head dim over 128, or one not a multiple of 32 beside 8-bit out-projection inputs");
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
    // (the hyper-connection steps and context run no indexer: mtp_draft's, mtp_context's)
    if (t->has_hc && ta.dsa()) return no("an MTP layer with hyper-connections and a DSA indexer");
    // A step's MLP is SwiGLU and nothing after it: the hyper-connection steps run it so (mtp_draft's swiglu), as the
    // reference's steps do, and a per-layer stage has no inputs in a draft step (mlp).  An MoE block is
    // moe_layer's of one row, without the residual bank or loop state of a pass's.  Without hyper-connections either
    // adds to the step's residual, which the output norm then reads (open's rule: abi_checks.h mtp_rule).
    const auto* tf = t->mlp >= 0 ? std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)]) : nullptr;
    const auto* te = t->mlp >= 0 ? std::get_if<MoeBlock>(&m->blocks[size_t(t->mlp)]) : nullptr;
    if (te && (te->post_conv || te->res_query || te->loop_rank))
      return no("an MTP layer's MoE block with a ShortConv after it, a residual query or loop controls");
    if (tf && !tf->plain())
      return no("an MTP layer's MLP of another activation, or with a norm after down, an out scale or a per-layer "
                "stage");
  } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
    if (!attention_head_dim(d->hd) || d->sel_topk > kWalkMax || d->block < 2 || d->block > FLYX_MAX_ROWS ||
        (d->conv() && (d->conv_group < 1 || d->hidden % d->conv_group)) || d->nkv < 1 || d->nh % d->nkv)
      return no("drafter dimensions outside what the CUDA kernels support");
    if (d->kv >= 0 && size_t(d->kv) < m->states.kv.size()) {
      const KvSpec& kv_spec = m->states.kv[size_t(d->kv)];
      if (kv_spec.scaled() &&
          !dflash_kv_scaled_supported(m->opt.kernels, d->nh, d->nkv, d->hd, d->window, kv_spec.fmt))
        return no("drafter scaled K/V cache shape or options not supported by the CUDA kernels");
    }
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
    if (m->states.kv[size_t(a.kv)].scaled())
      return no("the EAGLE-4 cache in binary16 (its window's attention reads it)");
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
      const auto& f = block<MlpBlock>(m, g->first_layer + 2 * j + 1);
      if (!a.kv_shared || a.hidden != g->hidden || a.gate || a.lora || !a.post_norm.w || a.sinks || a.qkv_b ||
          (a.window > 0 && a.window < 2) || f.lora)
        return no("a kv-shared MTP layer outside what its draft step runs");
      if (m->states.kv[size_t(a.kv)].scaled())
        return no("the kv-shared MTP drafter reads binary16 K/V caches only (--kv 16)");
    }
  } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
    if (!attention_head_dim(ds->hd) || ds->block < 2 || ds->block > FLYX_MAX_ROWS || ds->nkv < 1 || ds->nh % ds->nkv ||
        ds->hidden != m->hidden || ds->markov_rank < 1)
      return no("DSpark drafter dimensions outside what the CUDA kernels support");
    if (m->states.ring_width != ds->hidden) return no("DSpark ring width differs from hidden size");
  } else if (const auto* va = std::get_if<VitAttnBlock>(&blk)) {
    if (va->nh < 1 || va->hd < 1 || va->hd > 256 || va->hidden % 8 || (va->nh * va->hd) % 8)
      return no("vit_attn dimensions outside what the CUDA kernels support (head_dim <= 256, widths multiple of 8)");
    if (va->rope_mode != FLYX_VROPE_NONE && va->hd % 4 != 0)
      return no("vit_attn 2D axial RoPE requires head_dim divisible by 4");
  } else if (const auto* vf = std::get_if<VitMlpBlock>(&blk)) {
    if (vf->hidden % 8 || vf->inter % 8)
      return no("vit_mlp dimensions must be multiples of 8");
  } else if (const auto* vm = std::get_if<VisionMergeBlock>(&blk)) {
    const int merged =
        vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT || vm->merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE
            ? vm->in_hidden * vm->merge_size * vm->merge_size
            : vm->in_hidden;
    if (merged % 8 || (vm->w_fc1.present() && vm->w_fc2.present() && vm->merge_hidden % 8) || vm->fc2_out % 8)
      return no("vision_merge dimensions must be multiples of 8");
  } else if (const auto* hc = std::get_if<HcBlock>(&blk)) {
    const bool ranked = hc_reads_rank(hc->phase, m->hc_static);
    if ((ranked && (hc->rank <= 0 || hc->rank % 8)) || hc->hidden <= 0 || hc->hidden % 8)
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
  // kept packed), the models whose gated experts' prefill passes moe_mxfp4_q8_pass may take (MoeScratch::mxfp4_passes;
  // gateless blocks' it may take beside any other).  Another model's MXFP4 experts with 8-bit inputs take the GGML
  // blocks kernels, of 64-bit offsets.
  bool mxfp4_downs = true;
  for (int i = 0; i < d.n_blocks; ++i)
    if (const flyx_block& b = d.blocks[i]; b.kind == FLYX_BLOCK_MOE) {
      max_top_k = std::max(max_top_k, b.moe.top_k);
      const flyx_tensor_view* t = b.moe.down >= 0 && b.moe.down < d.n_weights ? d.weights[b.moe.down].t : nullptr;
      mxfp4_downs = mxfp4_downs && t && t->dtype == FLYX_DT_GGML_MXFP4 && t->ndim == 3;
    }
  bool hc_statics = false;  // an HC READ or WRITE: their model's EXPAND reads no rank either (hc_reads_rank)
  for (int i = 0; i < d.n_blocks; ++i)
    if (const flyx_block& b = d.blocks[i]; b.kind == FLYX_BLOCK_HC)
      hc_statics = hc_statics || b.hc.phase == FLYX_HC_READ || b.hc.phase == FLYX_HC_WRITE;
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
      // MXFP4 experts with bf16 inputs, and with 8-bit ones in a model of MXFP4 down experts alone (mxfp4_downs) or in
      // a gateless block: the pass kernels' 32-bit offsets (moe_mxfp4_bf16_pass, moe_mxfp4_q8_pass:
      // moe_mxfp4_pass_offsets_fit) into the experts' units of 32 values (gate|up's E x 2 I rows of H values, a
      // gateless up's E x I; down's E x H of I; H the latent where the experts have one) and into the rows a prefill
      // pass stages for them (as many pairs per row as the model's largest top_k, H values each for gate|up, I for
      // down)
      const bool gateless = e.act == FLYX_MOE_RELU2;
      const int64_t width = e.latent > 0 ? e.latent : e.hidden;
      for (int w : {e.gate_up, e.gate, e.up, e.down}) {
        if (w < 0 || w >= d.n_weights) continue;
        const flyx_weight& wt = d.weights[w];
        if (!wt.t || wt.t->dtype != FLYX_DT_GGML_MXFP4 || wt.t->ndim != 3 ||
            (wt.activations != FLYX_ACT_BF16 && (wt.activations != FLYX_ACT_Q8 || !(mxfp4_downs || gateless))))
          continue;
        const bool down = w == e.down;
        const int64_t N = down ? width : (gateless ? 1 : 2) * int64_t(e.inter), K = down ? e.inter : width;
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
      if ((hc_reads_rank(hc.phase, hc_statics) && (hc.rank <= 0 || hc.rank % 8)) || hc.hidden <= 0 || hc.hidden % 8)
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

}  // namespace flyx::cuda
