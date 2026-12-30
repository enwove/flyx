// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plans: which block a node runs, which blocks the kernels take, and the
// implementation of each node (the generic one or a fused override that fits);
// lower() resolves a program into a plan, forward() executes its nodes on a sequence (a prefill pass or a round).
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/regions/step_spans.h"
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
      if (std::holds_alternative<DSparkBlock>(*b)) return "dspark block";
      if (const auto* d = std::get_if<DFlashBlock>(b)) return std::string(d->name()) + " block";
      if (std::holds_alternative<Eagle4Block>(*b)) return "eagle4 draft";
      if (std::holds_alternative<KvSharedMtpBlock>(*b)) return "kv-shared mtp draft";
      return "mtp draft";
    case FLYX_NODE_CONTEXT:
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
    // A QSA layer reads NVFP4 and FP8 caches of any shape (qsa_selected_attention, in prompt passes too: layers.cpp).
    if (kv_spec.nvfp4() && a->index_state < 0 && !kv_nvfp4_supported(m->opt.kernels, a->nh, a->nkv, a->hd))
      return no(m->opt.kernels.attention == kAttnPerHead
                    ? "the option attention=head reads binary16 K/V caches only (--kv 16)"
                    : "an NVFP4 KV cache needs head dim 256 or less with 1, 2 or 4 query heads per KV head, 6 at head "
                      "dim 128 or 256, 8 at head dim 64, 128 or 256, or 16 at head dim 128, where an attention "
                      "block has " + std::to_string(a->nh / a->nkv) + " (" + std::to_string(a->nh) + " over " +
                      std::to_string(a->nkv) + ") at head dim " + std::to_string(a->hd) +
                      " (--kv fp8 or 16)" + more_shapes());
    // A QSA layer reads FP8 caches of any shape (qsa_selected_attention, in prompt passes too: layers.cpp).  A plain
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
    // a body's rows are its down projection's alone (mlp_body, mlp_layer): its paths run SwiGLU and nothing after it,
    // which would add to a residual a body does not write (backend_abi.h); or squared ReLU (relu2_body), beside which
    // open's rules allow nothing after down (abi_checks.h relu2_mlp_rule)
    if (f->body_only && !f->plain() && f->act != FLYX_MOE_RELU2)
      return no("an MLP body (body_only) of another activation, a post-norm or an out scale");
  } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
    if (g->gd.dk > 128 || g->gd.ck > 8 || g->gd.nk < 1 || g->gd.nv % g->gd.nk)
      return no("gated delta net dimensions outside what the CUDA kernels support (key head dim up to 128, conv up to 8)");
    if (g->gated.offset != 0.f) return no("the gated delta net's output norm takes w, not offset + w");
    if (!GdnDims::updates_built(g->gd.updates))
      return no("a gated delta product of " + std::to_string(g->gd.updates) +
                " updates (the CUDA kernels take 1 and 3)");
    // gdp_gated_norm (a gated delta product's prefill reads its outputs from gdn_chunk's pseudo-rows with it): a warp a
    // value head, up to 4 values a lane; 8-bit rows a group of 32 within a head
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
    // reference's steps do, and a per-layer stage has no inputs in a draft step (mlp_body).  An MoE block is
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
    if (m->states.kv[size_t(a.kv)].scaled()) return no("the EAGLE-4 cache in binary16 (its window's attention reads it)");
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
  const bool drafter = drafter_of(*b);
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
  if (!g || g->hidden % 64 != 0 || g->v_width() % 64 != 0) return false;
  return !g->w_out.q8_inputs() || (g->gd.ssm ? g->v_width() / g->gd.nk : g->gd.dv) % 32 == 0;  // Mamba-2: its norm's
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
bool fused_ple(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<PleBlock>(blk); }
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
    {FLYX_NODE_RUN, "fused ple", 1 << 30, fused_ple,
     [](const Pass& ps, const flyx_node&, const Block* b) { ple_layer(ps, std::get<PleBlock>(*b), true); }},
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

bool plan_takes_hc_wide16(const flyx_bmodel* m, const flyx_plan* p) {
  if (!m || !p) return false;
  auto row_kernel_shape = [](int streams, int hidden) {
    return streams >= 1 && streams <= kHcRowMaxStreams && hidden > 0 && hidden % 32 == 0 && hidden <= kHcRowMaxHidden;
  };
  bool any_hc = false;
  for (size_t i = 0; i < p->nodes.size(); ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = p->block[i];
    if (!blk || nd.kind != FLYX_NODE_RUN) continue;
    if (const auto* hc = std::get_if<HcBlock>(blk)) {
      if (!row_kernel_shape(hc->streams, hc->hidden)) return false;
      any_hc = true;
    } else if (const auto* ple = std::get_if<PleBlock>(blk)) {
      if (!row_kernel_shape(ple->dims.streams, ple->dims.hidden)) return false;
    }
  }
  return any_hc;
}

// Whether a node's fused implementation takes a wide round's rows (more than FLYX_MAX_ROWS, Launch::round_rows)
// itself, where every other node of a wide round runs the generic regions (each GEMM a part of the rows a launch):
// the hyper-connections' mixes, their PLE block and the MTP layer's context on their streams (hc_up_mix,
// hc_up_mix_q8: warp-level float32 and dp4a dots, no staging, so wide and narrow rounds have the same bits), and a
// relative attention without adapters (rel_attn_layer: its sublayer boundary, its norms and its producers in 8 bits
// a row a block, its GEMMs on them a part of the rows a launch).  A MoE's fused layer reads its paged expert groups
// on FLYX_MAX_ROWS rows at most (moe_layer): the generic layer runs a wide round's.
static bool fused_takes_wide(const flyx_node& n, const Block* b) {
  if (!b) return false;
  if (n.kind == FLYX_NODE_CONTEXT) return std::holds_alternative<MtpBlock>(*b) && std::get<MtpBlock>(*b).has_hc;
  if (n.kind != FLYX_NODE_RUN) return false;
  if (const auto* a = std::get_if<RelAttnBlock>(b)) return !a->lora;
  return std::holds_alternative<HcBlock>(*b) || std::holds_alternative<PleBlock>(*b);
}

const RegionImpl* resolve(const flyx_bmodel* m, const flyx_node& n, const Block* b, int max_rows) {
  const bool generic_only = !m->opt.fusion;
  const RegionImpl* best = &kGeneric;
  if (!generic_only)
    for (const auto& r : kOverrides)
      if (r.kind == n.kind && max_rows <= r.max_rows && (!r.fits || (b && r.fits(m, *b)))) best = &r;
  return best;
}

namespace {

// Whether a drafter's ring keeps the row before a checkpoint the pass keeps inside it (put_context_ring): that row's
// context is the residual of every block.
bool keeps_context_row(const flyx_seq* s) { return s->ring_snap && s->pass_snap > s->position; }

// A prefill pass that samples nothing skips the blocks only the head reads (FLYX_RUN_SAMPLED), unless a drafter's ring
// keeps a row of it, activation capture is active, or teacher-forcing scoring is active.
bool skipped_node(const Pass& ps, size_t i) {
  if (ps.capture || ps.score) return false;
  const flyx_node& nd = ps.p->nodes[i];
  return nd.kind == FLYX_NODE_RUN && (nd.arg1 & FLYX_RUN_SAMPLED) && !ps.round && !ps.sample_last &&
         !keeps_context_row(ps.s);
}

// The rows a pass that samples runs those blocks on, its last: the fewest that compute as a pass and not as a round
// (numerics.md: K), so the row it samples has the bits every row of the pass would give it.
constexpr int kSampledRows = FLYX_MAX_ROWS + 1;

// A pass that samples runs those blocks on its last kSampledRows rows alone, as a sub-pass of those rows at its
// position: the head reads the last row of them and no other, and no cache holds any.  The nodes of [begin, end) it
// runs so, marked (none: empty).  Where every block updates the one float32 residual in place and the blocks are
// attentions over caches on the device and MLPs.  Elsewhere they run on every row, the same bits: option
// sampled_last=0, residual banks, hyper-connection streams or a bf16 residual, K/V in host memory or an indexed
// attention (the pass stages them for all its rows), and a row a drafter's ring keeps.
std::vector<char> last_rows_nodes(const Pass& ps, size_t begin, size_t end) {
  const flyx_seq* s = ps.s;
  const flyx_bmodel* m = s->m;
  if (ps.round || !ps.sample_last || ps.capture || ps.score || ps.rows <= kSampledRows || ps.sub >= 0 || ps.batch ||
      keeps_context_row(s) || !m->opt.sampled_last || m->need.max_bank > 0 || m->need.hc_streams > 0 ||
      residual16_pass(ps))
    return {};
  std::vector<char> last(end - begin, 0);
  bool any = false;
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    // past such a block, a drafter's features of every row or a head of every row
    if (any && (nd.kind == FLYX_NODE_TAP || (nd.kind == FLYX_NODE_RUN && blk && !nd.arg0 &&
                                             std::holds_alternative<HeadBlock>(*blk))))
      return {};
    if (nd.kind != FLYX_NODE_RUN || !(nd.arg1 & FLYX_RUN_SAMPLED) || !blk) continue;
    if (const auto* a = std::get_if<AttnBlock>(blk)) {
      const KvBuf& kb = s->kv[size_t(a->kv)];
      if (a->index_state >= 0 || kb.vk || kb.pageable || kb.qsa_host()) return {};
    } else if (!std::holds_alternative<MlpBlock>(*blk)) {
      return {};
    }
    last[i - begin] = 1;
    any = true;
  }
  return any ? last : std::vector<char>{};
}

// An MoE block the compact carve (WorkspaceOpKind::moe) holds: not latent experts, whose rows the generic carve alone
// holds (latent_in, latent_out)
bool is_compact_moe(const MoeBlock& f) {
  return f.mlp < 0 && f.shared_inter == 0 && !f.router_in && f.latent == 0;
}

bool is_paged_drafter_context(const flyx_node& nd, const Block* blk) {
  return nd.kind == FLYX_NODE_CONTEXT && blk && drafter_paradigm(*blk) == DrafterParadigm::kBlock;
}

// Whether HC READ `block` is the head's input: the READ the load placed with the head's weights (weight_layers()).
bool head_read(const flyx_bmodel* m, int block) {
  for (const WeightLayer& l : m->weight_layers)
    if (l.kind == WeightLayerKind::head && std::find(l.blocks.begin(), l.blocks.end(), block) != l.blocks.end())
      return true;
  return false;
}

// Whether an HC block of a static wide residual runs on the carried rows alone (x, the side rows and the streams), no
// workspace of its step's: the EXPAND, a WRITE, and the head's READ.  A body's READ stages that body's input in the
// GEMM scratch (hc_read_stages), so it binds the workspace the body does.
bool hc_carried_rows_alone(const flyx_bmodel* m, const HcBlock& hc, int block) {
  if (!m->hc_static) return false;
  if (hc.phase == FLYX_HC_EXPAND || hc.phase == FLYX_HC_WRITE) return true;
  return hc.phase == FLYX_HC_READ && head_read(m, block);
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
  if (const auto* hc = std::get_if<HcBlock>(blk); hc && hc_carried_rows_alone(m, *hc, nd.block)) {
    *leave_unchanged = true;
    return;
  }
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

// ---- a prefill pass's steps (regions/step_spans.h) ----------------------------------------------------------------

// A node's workspace op (classify_node_workspace) and the bytes it carves for `rows` of a pass of `enclosing` rows.
struct NodeOp {
  WorkspaceOpKind kind = WorkspaceOpKind::generic;
  bool is_global = true, has_loop = false, leave = false;
  int moe_experts = 0, op_rows = 0;
  size_t bytes = 0;
};

NodeOp node_op(const flyx_bmodel* m, const flyx_node& nd, const Block* blk, int rows, int enclosing) {
  NodeOp op;
  classify_node_workspace(m, nd, blk, rows, enclosing, &op.kind, &op.is_global, &op.has_loop, &op.moe_experts,
                          &op.op_rows, &op.leave);
  if (!op.leave)
    op.bytes = carve_prefill_workspace(m, op.op_rows, enclosing, op.kind, op.is_global, op.has_loop, op.moe_experts,
                                       nullptr, nullptr);
  return op;
}

// The rows a node runs on in a (sub-)pass of `rows` from pass row `first`: a DFlash2/DSpine context, the rows of its
// pass's tap window (draft_context; paged taps or not, the last op_sizing::ring_context_rows of the pass beside a
// context ring; 0: the slice opens no context step, as its manifest has none), else every row.
int node_rows(const PagedTapWindow& taps, const flyx_node& nd, const Block* blk, int first, int rows) {
  if (nd.kind != FLYX_NODE_CONTEXT || !blk || !std::holds_alternative<DFlashBlock>(*blk)) return rows;
  return tap_slice_rows(taps, first, rows, 0).rows;
}

// The weight layers of the blocks `p` runs: weight_layers() (loader/weight_layout.h) over the target's blocks (a
// drafter's left out as drafter_blocks() leaves them).  They must be the layers the load built, else a step would bind
// one layer's weights for another's nodes: checked here, once a pass.
WeightLayers program_weight_layers(const flyx_bmodel* m, const flyx_plan* p) {
  const size_t nb = m->blocks.size();
  std::vector<char> draft(nb, 0), runs(nb, 0);
  auto drafter = [&](int j) {
    if (j >= 0 && size_t(j) < nb) draft[size_t(j)] = 1;
  };
  for (const Block& b : m->blocks) {
    if (const auto* t = std::get_if<MtpBlock>(&b)) {
      drafter(t->attn);
      drafter(t->mlp);
      if (t->has_hc) {
        drafter(t->hc_attn);
        drafter(t->hc_ffn);
        drafter(t->hc_head);
      }
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&b)) {
      for (int j = 0; j < g->layers; ++j) {
        drafter(g->first_layer + 2 * j);
        drafter(g->first_layer + 2 * j + 1);
      }
    }
  }
  for (const flyx_node& nd : p->nodes)
    if (nd.kind == FLYX_NODE_RUN && nd.block >= 0 && size_t(nd.block) < nb) runs[size_t(nd.block)] = 1;
  std::vector<LayerBlock> lb(nb);
  for (size_t i = 0; i < nb; ++i) {
    const Block& b = m->blocks[i];
    LayerBlock& o = lb[i];
    o.target = runs[i] && !draft[i];
    if (std::holds_alternative<AttnBlock>(b) || std::holds_alternative<GdnBlock>(b) ||
        std::holds_alternative<RelAttnBlock>(b)) {
      o.part = LayerPart::mixer;
    } else if (std::holds_alternative<MlpBlock>(b)) {
      o.part = LayerPart::ffn;
    } else if (const auto* f = std::get_if<MoeBlock>(&b)) {
      o.part = LayerPart::ffn;
      o.beside = f->mlp;
    } else if (const auto* h = std::get_if<HcBlock>(&b)) {
      // a body's input from the streams (a MIX, a READ: the head's below) and its output into them (a WRITE)
      if (h->phase == FLYX_HC_MIX || h->phase == FLYX_HC_READ) o.part = LayerPart::hc_mix;
      else if (h->phase == FLYX_HC_WRITE) o.part = LayerPart::hc_tail;
    } else if (std::holds_alternative<PleBlock>(b)) {
      o.part = LayerPart::lead;  // its layer's: weight_layers() moves the PLE's weights with the mixer after it
    }
  }
  // The head's READ (its next target block the head) is the head's input, no body's: a head lead (program_nodes).
  for (size_t i = 0; i < nb; ++i) {
    const auto* h = std::get_if<HcBlock>(&m->blocks[i]);
    if (!h || h->phase != FLYX_HC_READ || !lb[i].target) continue;
    size_t next = i + 1;
    while (next < nb && !lb[next].target) ++next;
    if (next < nb && std::holds_alternative<HeadBlock>(m->blocks[next])) lb[i].part = LayerPart::none;
  }
  WeightLayers wl = block_weight_layers(lb);
  wl.mtp_context_block = paged::paged_mtp_part_block(m);
  // An MTP without hyper-connections takes its context's rows through its head block's norm: the program's own head's
  // where it borrows the target's (its context step then binds the head object: weight_rebind.cpp).
  if (wl.mtp_context_block >= 0) {
    const auto& t = std::get<MtpBlock>(m->blocks[size_t(wl.mtp_context_block)]);
    wl.context_reads_head = !t.has_hc && t.head >= 0 && size_t(t.head) < nb && runs[size_t(t.head)];
  }
  return wl;
}

// A prefill pass's nodes [begin, end) as the steps read them.
std::vector<ProgramNode> program_nodes(const flyx_plan* p, size_t begin, size_t end, const WeightLayers& wl) {
  std::vector<ProgramNode> out(end - begin);
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = p->block[i];
    ProgramNode& o = out[i - begin];
    o.block = nd.block;
    switch (nd.kind) {
      case FLYX_NODE_RUN:
        if (!blk) break;
        if (std::holds_alternative<EmbedBlock>(*blk)) {
          o.kind = NodeKind::embed;
        } else if (std::holds_alternative<HeadBlock>(*blk)) {
          o.kind = NodeKind::head;
        } else if (nd.block >= 0 && size_t(nd.block) < wl.owner.size() && wl.owner[size_t(nd.block)].layer >= 0) {
          o.kind = NodeKind::run;
        } else if (const auto* h = std::get_if<HcBlock>(blk); h && h->phase == FLYX_HC_SCATTER) {
          o.kind = NodeKind::scatter;
        } else if (h && h->phase == FLYX_HC_EXPAND) {
          o.kind = NodeKind::hc_expand;
        } else if (h && h->phase == FLYX_HC_COLLAPSE) {
          o.kind = NodeKind::head_lead;  // output_hc's (a drafter's COLLAPSE runs in its draft, never as a node here)
        } else if (h && h->phase == FLYX_HC_READ) {
          o.kind = NodeKind::head_lead;  // the head's (a body's READ is its layer's, a run node above)
        } else if (std::holds_alternative<PleBlock>(*blk) || std::holds_alternative<PerLayerInputBlock>(*blk)) {
          // (every layer's inputs, which no weight layer holds: carved as a layer's own blocks carve, so in the first
          // visit's workspace they add nothing to its step; outside every step their workspace is mapped for them
          // alone and unmapped at that step, 11 ms of a 36 ms pass of E2B's on 1058 rows, RTX 5080)
          o.kind = NodeKind::layer_lead;
        }
        break;
      case FLYX_NODE_TAP: o.kind = nd.arg1 == FLYX_TAP_NORMED ? NodeKind::normed_tap : NodeKind::tap; break;
      case FLYX_NODE_RES_MIX: o.kind = NodeKind::res_mix; break;
      case FLYX_NODE_RES_RESET:
      case FLYX_NODE_LOOP_PRELUDE: o.kind = NodeKind::pass_through; break;
      case FLYX_NODE_LOOP_NEXT:
      case FLYX_NODE_ACCEPT:
      case FLYX_NODE_COMMIT:
      case FLYX_NODE_GIVEN: o.kind = NodeKind::loop_next; break;
      case FLYX_NODE_CONTEXT:
        // Every drafter with a prefill context step opens StepKind::drafter_context so its paged parts (and target
        // head_weights where its context reads head.norm) are bound; MTP/EAGLE-4/KV-shared MTP keep generic workspace
        // carve in classify_node_workspace while DFlash2/DSpine/DSpark use WorkspaceOpKind::drafter_context.
        if (is_paged_drafter_context(nd, blk) ||
            (blk && (std::holds_alternative<Eagle4Block>(*blk) || std::holds_alternative<KvSharedMtpBlock>(*blk))) ||
            (wl.mtp_context_block >= 0 && nd.block == wl.mtp_context_block))
          o.kind = NodeKind::drafter_context;
        break;
      default: break;
    }
  }
  return out;
}

// A node that runs the head's READ (head_read).
bool head_weights_read(const flyx_bmodel* m, const flyx_node& nd, const Block* blk) {
  const auto* h = blk && nd.kind == FLYX_NODE_RUN ? std::get_if<HcBlock>(blk) : nullptr;
  return h && h->phase == FLYX_HC_READ && head_read(m, nd.block);
}

// A prefill pass's steps: its spans (node indices relative to the pass's first node) and, in the order the traversal
// opens them, every step's identity and the workspace its nodes carve at their widest (carve_prefill_workspace, as
// classify_node_workspace sorts them).  PagedPassScope::admit checks the list against the plan before any of the pass's
// work; the traversal opens each step with its entry, in turn.
struct PrefillSteps {
  StepPlan plan;
  std::vector<paged::StepNeed> needs;
  std::vector<size_t> first_need, need_count;  // per span: its entries of needs
  std::vector<char> need_loop;                 // per span: its anchor's loop rows (PagedRowPassScope::bind_step)
  std::vector<char> idle;                      // per span (pass by pass): the pass skips every node of it
};

PrefillSteps plan_prefill_steps(const flyx_bmodel* m, const flyx_plan* p, size_t begin, size_t end) {
  PrefillSteps out;
  const WeightLayers wl = program_weight_layers(m, p);
  const std::vector<ProgramNode> nodes = program_nodes(p, begin, end, wl);
  out.plan = plan_steps(nodes, wl);
  if (!out.plan.error.empty()) throw std::logic_error("cuda: prefill steps: " + out.plan.error);
  // The head's READ reads the head object's weights (weight_layers() places it with the head), which the head's step
  // binds, and that of contexts that read the head.
  for (size_t i : leads_outside_steps(nodes, out.plan, NodeKind::head_lead))
    if (head_weights_read(m, p->nodes[begin + i], p->block[begin + i]))
      throw std::logic_error("cuda: prefill steps: the head's HC READ (node " + std::to_string(begin + i) +
                             ") runs in no step that binds the head's weights");
  const size_t n = out.plan.spans.size();
  out.first_need.assign(n, 0);
  out.need_count.assign(n, 0);
  out.need_loop.assign(n, 0);
  out.idle.assign(n, 0);
  for (size_t k = 0; k < n; ++k) {
    const StepSpan& sp = out.plan.spans[k];
    if (sp.kind != FLYX_RES_STEP_LAYER) continue;
    // A relative attention keeps its loop carry at the front of its carve for the compact MoE after it
    // (carve_prefill_workspace): a layer of one with another FFN would carve over it.
    bool rel = false, other_ffn = false;
    for (size_t i = sp.begin; i < sp.end; ++i) {
      const flyx_node& nd = p->nodes[begin + i];
      const Block* blk = p->block[begin + i];
      if (nd.kind != FLYX_NODE_RUN || !blk) continue;
      if (std::holds_alternative<RelAttnBlock>(*blk)) rel = true;
      if (std::holds_alternative<MlpBlock>(*blk)) other_ffn = true;
      if (const auto* f = std::get_if<MoeBlock>(blk); f && !(m->need.rel_q > 0 && is_compact_moe(*f))) other_ffn = true;
    }
    if (rel && other_ffn)
      throw std::logic_error("cuda: prefill steps: visit " + std::to_string(sp.visit) +
                             " pairs a relative attention with an FFN its carve was not written for");
  }
  return out;
}

// Pass by pass: each span once, as slice 0, at its nodes' widest carve (a node the pass skips carves nothing, one it
// runs on its last rows alone, last_rows_nodes, those rows').
PrefillSteps pass_prefill_steps(const Pass& ps, size_t begin, size_t end, const std::vector<char>& skipped,
                                const std::vector<char>& last_rows, const PagedTapWindow& taps) {
  const flyx_bmodel* m = ps.s->m;
  PrefillSteps out = plan_prefill_steps(m, ps.p, begin, end);
  for (size_t k = 0; k < out.plan.spans.size(); ++k) {
    const StepSpan& sp = out.plan.spans[k];
    size_t need = 0;
    bool idle = true;
    for (size_t i = sp.begin; i < sp.end; ++i) {
      if (skipped[i]) continue;
      idle = false;
      const flyx_node& nd = ps.p->nodes[begin + i];
      const Block* blk = ps.p->block[begin + i];
      const bool lasts = !last_rows.empty() && last_rows[i];
      const NodeOp op = lasts ? node_op(m, nd, blk, kSampledRows, ps.rows)
                              : node_op(m, nd, blk, node_rows(taps, nd, blk, 0, ps.rows), ps.enclosing_rows);
      need = std::max(need, op.bytes);
    }
    out.idle[k] = idle;
    out.need_loop[k] = sp.kind == FLYX_RES_STEP_LAYER &&
                       node_op(m, ps.p->nodes[begin + sp.anchor], ps.p->block[begin + sp.anchor], ps.rows,
                               ps.enclosing_rows).has_loop;
    out.first_need[k] = out.needs.size();
    out.need_count[k] = 1;
    out.needs.push_back({sp.kind, sp.visit, 0, need});
  }
  return out;
}

// The head of the pass's last row runs in a layer-major pass's last sub-pass alone.
bool last_row_head(const flyx_node& nd, const Block* blk) {
  return nd.kind == FLYX_NODE_RUN && blk && nd.arg0 && std::holds_alternative<HeadBlock>(*blk);
}

// The streams collapsed into the head's input, a head span's lead: output_hc's COLLAPSE, or a static wide residual's
// READ (the head's: a body's READ runs in its layer's span).
bool head_hc_collapse(const flyx_node& nd, const Block* blk) {
  if (nd.kind != FLYX_NODE_RUN || !blk) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && (hc->phase == FLYX_HC_COLLAPSE || hc->phase == FLYX_HC_READ);
}

// When a head span holds only its collapse (output_hc's COLLAPSE, the head's READ) and a last-row HeadBlock (no
// post-norm tap or res_mix reading collapsed x on earlier sub-passes), the collapse also runs on the last sub-pass
// alone, matching tree_steps.cpp's single-slice head step.
bool span_skips_collapse_before_last(const flyx_plan* p, const StepSpan& sp) {
  if (sp.kind != FLYX_RES_STEP_HEAD) return false;
  bool has_last_head = false;
  for (size_t i = sp.begin; i < sp.end; ++i) {
    if (last_row_head(p->nodes[i], p->block[i])) {
      has_last_head = true;
      continue;
    }
    if (head_hc_collapse(p->nodes[i], p->block[i])) continue;
    return false;
  }
  return has_last_head;
}

// Layer-major: each span over the sub-passes in turn, one step a sub-pass any of its nodes runs in, at the widest carve
// of the nodes it runs there.  The layer-major refusal's topologies (layer_major_model_takes) are refused here again:
// a pass of them is not written for sub-passes, whatever chose it.
PrefillSteps layer_major_prefill_steps(const Pass& ps, const std::vector<Pass>& sub, const std::vector<int>& first,
                                       const PagedTapWindow& taps) {
  const flyx_bmodel* m = ps.s->m;
  const size_t nodes = ps.p->nodes.size();
  for (size_t i = 0; i < nodes; ++i) {
    const Block* blk = ps.p->block[i];
    if (ps.p->nodes[i].kind == FLYX_NODE_RUN && blk && std::holds_alternative<PerLayerInputBlock>(*blk))
      throw std::logic_error("cuda: a layer-major pass over per-layer inputs");
  }
  PrefillSteps out = plan_prefill_steps(m, ps.p, 0, nodes);
  const int subs = int(sub.size());
  for (size_t k = 0; k < out.plan.spans.size(); ++k) {
    const StepSpan& sp = out.plan.spans[k];
    const bool skip_collapse = span_skips_collapse_before_last(ps.p, sp);
    out.need_loop[k] = sp.kind == FLYX_RES_STEP_LAYER &&
                       node_op(m, ps.p->nodes[sp.anchor], ps.p->block[sp.anchor], ps.rows, ps.rows).has_loop;
    out.first_need[k] = out.needs.size();
    for (int j = 0; j < subs; ++j) {
      size_t need = 0;
      bool runs = false;
      for (size_t i = sp.begin; i < sp.end; ++i) {
        if ((last_row_head(ps.p->nodes[i], ps.p->block[i]) ||
             (skip_collapse && head_hc_collapse(ps.p->nodes[i], ps.p->block[i]))) &&
            j + 1 != subs && !sub[size_t(j)].score)
          continue;
        const int rows = node_rows(taps, ps.p->nodes[i], ps.p->block[i], first[size_t(j)], sub[size_t(j)].rows);
        if (rows <= 0) continue;  // a context before its tap window's rows
        runs = true;
        need = std::max(need, node_op(m, ps.p->nodes[i], ps.p->block[i], rows, ps.rows).bytes);
      }
      if (runs) out.needs.push_back({sp.kind, sp.visit, j, need});
    }
    out.need_count[k] = out.needs.size() - out.first_need[k];
  }
  return out;
}

// The step `sp` opens next: needs[cursor], which the traversal consumes in order (the list its admission checked).
const paged::StepNeed& take_need(const PrefillSteps& steps, size_t* cursor, const StepSpan& sp, int slice) {
  if (*cursor >= steps.needs.size())
    throw std::logic_error("cuda: prefill steps: a step past the pass's list");
  const paged::StepNeed& need = steps.needs[(*cursor)++];
  if (need.kind != sp.kind || need.visit != sp.visit || need.slice != slice)
    throw std::logic_error("cuda: prefill steps: the traversal opens a step its list has elsewhere");
  return need;
}

// Deferred-work predicates shared by forward_nodes and forward_layer_major.
bool node_takes_post_conv(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  return nd.kind == FLYX_NODE_RUN && blk &&
         (std::holds_alternative<RelAttnBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
}

bool node_takes_hc_scatter(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  if (const auto* hc = std::get_if<HcBlock>(blk))
    return hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE;
  return std::holds_alternative<PleBlock>(*blk);
}

bool node_takes_moe_sum(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && (hc->phase == FLYX_HC_SCATTER || hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE);
}

// A fused HC READ: it runs the WRITE its layer's mixer left for it (ResState::pending_hc_write) in its own launch.
bool node_takes_hc_write(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && hc->phase == FLYX_HC_READ;
}

bool node_takes_staged_x(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  return nd.kind == FLYX_NODE_RUN && blk &&
         (std::holds_alternative<GdnBlock>(*blk) || std::holds_alternative<AttnBlock>(*blk) ||
          std::holds_alternative<MlpBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
}

bool node_is_hc_scatter(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && hc->phase == FLYX_HC_SCATTER;
}

}  // namespace

void before_node(Pass& cur, size_t i, size_t next, size_t mixer_end) {
  const flyx_plan* p = cur.p;
  const flyx_bmodel* m = cur.s->m;
  if (!node_takes_post_conv(p, i)) flush_pending_post_conv(cur, true);
  if (!node_takes_hc_scatter(p, i)) flush_pending_hc_scatter(cur);
  if (!node_takes_moe_sum(p, i)) flush_pending_moe_sum(cur);
  if (!node_takes_hc_write(p, i)) flush_pending_hc_write(cur);
  if (!node_takes_staged_x(p, i)) {
    cur.res->x_staged = false;
    cur.res->x_staged_moe_q8 = false;
  }
  const Block* nb = next != kNoNode ? p->block[next] : nullptr;
  // (a block whose weights a decode plan streams in is read where it lands: nothing of it is asked for ahead)
  const bool streamed =
      nb && paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, p->nodes[next].block);
  const bool fused = nb && p->impl[next] != &kGeneric;
  cur.next_block = nb;
  cur.next_fused = fused;
  cur.next_moe = nb && !streamed ? std::get_if<MoeBlock>(nb) : nullptr;
  cur.next_attn = nb && !streamed ? std::get_if<RelAttnBlock>(nb) : nullptr;
  cur.next_fused_attn = fused && !streamed ? std::get_if<AttnBlock>(nb) : nullptr;
  // As a MoE block ends (node i the first after it): the input projection in GGML blocks of the gated delta net or
  // attention block after it asked of L2 (warm_mixer_in).  The kernels between the two (a hyper-connection's scatter
  // and mix, a norm) read little, so the weights travel on an idle bus and the projection finds them in L2.  On the
  // GPUs whose tuning table names the blocks to ask from (mixer_ahead_blocks: measured as its entry in
  // variants/sm120/tables/rtx5090.toml says; option mixer_ahead_blocks); none for a block a decode plan streams in.
  const int ahead = opts(cur.v.L).mixer_ahead_blocks;
  const size_t limit = mixer_end != kNoNode ? mixer_end : p->nodes.size();
  if (ahead > 0 && cur.round && i > 0 && p->nodes[i - 1].kind == FLYX_NODE_RUN && p->block[i - 1] &&
      std::holds_alternative<MoeBlock>(*p->block[i - 1]))
    for (size_t j = i; j < limit; ++j) {
      const Block* b = p->nodes[j].kind == FLYX_NODE_RUN ? p->block[j] : nullptr;
      if (!b || !(std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
                  std::holds_alternative<MoeBlock>(*b)))
        continue;
      if (!std::holds_alternative<MoeBlock>(*b) &&
          (!paged::has_paged_weights(m) || paged::is_paged_block_dense_resident(m, p->nodes[j].block)))
        warm_mixer_in(cur, *b, ahead);
      break;
    }
}

size_t next_run(const Pass& ps, size_t i, size_t end) {
  const size_t k = i + 1;
  return k < end && ps.p->nodes[k].kind == FLYX_NODE_RUN && ps.p->block[k] && !skipped_node(ps, k) ? k : kNoNode;
}

namespace {

// A round's HC READ with side rows at node i: the MoE of its layer that routes from them (MoeBlock::from_side), the
// first MoE after it before the next such READ and before `end` (the part of the round that runs), with its node's
// implementation; none where its weights are streamed in at its own node (bind_weights.h decode_dense_*), and none in
// an audited round (Pass::audit), whose bus bill charges a visit what it launches and fences each visit's edges: the
// MoE's copies launched at the READ would be billed to the READ's class and overlap nothing.
const MoeBlock* side_rows_moe(const Pass& ps, size_t i, size_t end, bool* fused) {
  const flyx_plan* p = ps.p;
  const flyx_bmodel* m = ps.s->m;
  const auto run_block = [&](size_t k) { return p->nodes[k].kind == FLYX_NODE_RUN ? p->block[k] : nullptr; };
  const auto side_read = [](const Block* b) {
    const auto* hc = b ? std::get_if<HcBlock>(b) : nullptr;
    return hc && hc->phase == FLYX_HC_READ && hc->has_side;
  };
  if (!ps.round || ps.audit || !side_read(run_block(i))) return nullptr;
  for (size_t k = i + 1; k < end; ++k) {
    const Block* b = run_block(k);
    if (!b || side_read(b)) return nullptr;
    const auto* f = std::get_if<MoeBlock>(b);
    if (!f) continue;
    if (!f->from_side ||
        (paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, p->nodes[k].block)))
      return nullptr;
    *fused = p->impl[k] != &kGeneric;
    return f;
  }
  return nullptr;
}

// Per-node CUDA event timing for forward_nodes and forward_layer_major when profiling is active (and not capturing).
struct PassProfiler {
  flyx_seq* s = nullptr;
  const Pass* ps = nullptr;
  size_t begin = 0, end = 0;
  bool active = false;

  PassProfiler(const Pass& p, size_t b, size_t e, bool allow = true) : s(p.s), ps(&p), begin(b), end(e) {
    if (!allow || !s->profile) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(s->st, &cs));
    active = cs == cudaStreamCaptureStatusNone;
    if (!active) return;
    const size_t nn = end - begin;
    while (s->prof_ev.size() < nn + 1) {
      cudaEvent_t ev;
      CK(cudaEventCreate(&ev));
      s->prof_ev.push_back(ev);
    }
    CK(cudaEventRecord(s->prof_ev[0], s->st));
  }

  void mark(size_t i) const {
    if (active) CK(cudaEventRecord(s->prof_ev[i - begin + 1], s->st));
  }

  void mark_range(size_t from, size_t to) const {
    if (!active) return;
    for (size_t k = from; k <= to; ++k) CK(cudaEventRecord(s->prof_ev[k - begin], s->st));
  }

  void finish() const {
    if (!active) return;
    CK(cudaEventSynchronize(s->prof_ev[end - begin]));
    const std::string phase = ps->round ? "round " + std::to_string(ps->width()) + ": " : "prefill: ";
    for (size_t i = begin; i < end; ++i) {
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, s->prof_ev[i - begin], s->prof_ev[i - begin + 1]));
      auto& entry = s->prof[phase + node_name(ps->p->nodes[i], ps->p->block[i])];
      entry.ms += ms;
      ++entry.calls;
    }
    ++s->prof[phase + "(passes)"].calls;
  }
};

void flush_step_pending(const Pass& ps, bool rows_active) {
  flush_pending_post_conv(ps, false);
  flush_pending_hc_write(ps);  // its weights are the step's layer's
  if (rows_active) {
    flush_pending_hc_scatter(ps);
    flush_pending_moe_sum(ps);
  } else if (ps.res && ps.res->pending_moe.active) {
    flush_pending_moe_sum(ps);  // prefill down16 pairs live in this step's workspace
  }
}

void flush_all_pending(const Pass& ps) {
  flush_pending_hc_scatter(ps);
  flush_pending_moe_sum(ps);
  flush_pending_hc_write(ps);
  flush_pending_post_conv(ps, true);
}

void exec_node(Pass& at, size_t i) {
  const flyx_node& nd = at.p->nodes[i];
  const Block* blk = at.p->block[i];
  at.cur_block = nd.block;
  if (at.capture && residual16_pass(at)) run_node(at, nd, blk);
  else at.p->impl[i]->fn(at, nd, blk);
  at.cur_block = -1;
}

// carry: a part of a round split around node `end` (head: resume false) or `begin` (tail: resume true); see
// forward_target_head.  segmented: arbitrary-S decode-dense-ring segment (forward_segment), bounding lookahead to
// `end`, disabling internal DecodeDenseRoundGuard, and saving flushed carry state into *carry.  Null: a pass of its own.
void forward_nodes(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry = nullptr,
                   bool resume = false, bool segmented = false) {
  auto* s = ps.s;
  const bool head = carry && !resume && !segmented;
  if ((carry || segmented) && (!ps.round || !carry || (head && end >= ps.p->nodes.size())))
    throw std::logic_error("cuda: a split pass is a round's, split before one of its nodes");
  // The pass's steps, planned once for its nodes (a round runs in none) and admitted against the matching plan's before
  // any of the pass's work -- its stagings, a QSA flush, the scope's tail preload and first pulls, a kernel: a refusal
  // starts nothing (PagedPassScope::admit).
  PrefillSteps steps;
  std::vector<char> opens;  // per need: whether the traversal opens its step (an idle span's weights are not read)
  // The pass's feature taps and the rows they hold (its admission's plan's, decided the same way ahead of it).
  PagedTapWindow taps;
  const std::vector<char> last_nodes = last_rows_nodes(ps, begin, end);
  auto on_last_rows = [&](size_t i) { return i - begin < last_nodes.size() && last_nodes[i - begin] != 0; };  // node i
  if (!ps.round) {
    taps = paged_tap_window(s->m, s, ps.p, ps.rows,
                            paged::PagedPassScope::matching_plan_chunk(s->m, ps.rows, 0, /*layer_major=*/false,
                                                                       /*active=*/true, /*aligned_slices=*/true));
    std::vector<char> skips(end - begin, 0);
    for (size_t i = begin; i < end; ++i) skips[i - begin] = skipped_node(ps, i);
    steps = pass_prefill_steps(ps, begin, end, skips, last_nodes, taps);
    opens.assign(steps.needs.size(), 1);
    for (size_t k = 0; k < steps.idle.size(); ++k)
      if (steps.idle[k])
        for (size_t j = 0; j < steps.need_count[k]; ++j) opens[steps.first_need[k] + j] = 0;
  }
  auto* bm = const_cast<flyx_bmodel*>(s->m);
  paged::PassAdmission admission = paged::PagedPassScope::admit(bm, ps.rows, 0, /*layer_major=*/false, !ps.round, s,
                                                                /*aligned_slices=*/true, steps.needs, opens);
  const PassProfiler prof(ps, begin, end, begin == 0);
  // What the pass's attentions read through stagings, in order: the caches' views and the copies in
  // host memory (0073); their copies to the stagings start ahead.
  // A prefill's windows of keys past the stagings take the two parities in turn, a small pass past them none (0074).
  std::vector<flyx_seq::StageItem> staged;
  int parity = 0;
  // A copy in host memory: its chunks (copy_plan, made for the round's prefix by copy_for), each to its place in
  // the copy ring (stage_begin), by DMA up to the prefix (stage_dma) or by the stage kernel.  A wide round reads the
  // copy 16 rows at a time: a whole copy (one chunk: flyx_bmodel::wide_round) staged so once for all of them, else each
  // 16 rows copying its chunks itself (flyx_seq::copy_chunks).
  const int dma_end = s->m->opt.stage_dma ? copy_prefix : 0;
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
        staged.push_back({kv_idx, true, dma_end, 0, -1, c});
  };
  for (size_t i = begin; i < end; ++i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped_node(ps, i)) continue;
    if (const auto* a = std::get_if<AttnBlock>(ps.p->block[i])) stage_kv(a->kv);
    else if (const auto* r = std::get_if<RelAttnBlock>(ps.p->block[i])) stage_kv(r->kv);
  }
  if (ps.audit) staged.clear();
  s->stage_begin(std::move(staged), ps.v.L.st);
  std::vector<int> qsa_staged;
  if (!ps.round && !s->qsa_layers.empty() && s->m->qsa_stage_ready() && ps.rows > FLYX_MAX_ROWS) {
    for (size_t i = begin; i < end; ++i) {
      if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped_node(ps, i)) continue;
      const auto* a = std::get_if<AttnBlock>(ps.p->block[i]);
      if (!a || a->index_state < 0 || a->kv < 0) continue;
      const KvBuf& kb = s->kv[size_t(a->kv)];
      if (!kb.qsa_host()) continue;
      const QsaCache& c = kb.qsa;
      if (s->position <= c.sink || s->position - c.sink > s->m->qsa_stage_positions) continue;
      if (c.row != s->m->qsa_stage_row || c.nkv != s->m->qsa_stage_nkv ||
          kb.fmt != s->m->qsa_stage_fmt)
        continue;
      qsa_staged.push_back(a->kv);
    }
  }
  s->qsa_stage_begin(std::move(qsa_staged), ps.v.L.st);
  // A split round's parts, and a round whose PLE rows are read already, begin no PLE reads (its graph's root read them:
  // PlePrefetcher::fetch_decided); a tail resumes the state its head left.
  ResState res_state{};
  if (carry && resume) {
    res_state = *carry;
    if (!res_state.x_cur) res_state.x_cur = ps.v.b.x;
  } else {
    res_state.x_cur = ps.v.b.x;
    res_state.ple_fetch = ps.round && !s->ple_prefetch.empty() && !carry && !ps.ple_preloaded;
  }
  Pass cur = ps;
  cur.res = &res_state;
  // The pass's last rows as a sub-pass (last_rows_nodes): rows with a state of their own, on the buffers that hold a
  // row of the pass each from the first of them and a workspace carved for them, the attention's reduction the pass's
  // (enclosing_rows) and the sequence at their first position while a node of theirs runs, as forward_layer_major's
  // sub-passes.  Its nodes and the pass's others leave each other nothing to fuse with.  The position on the device
  // is written ahead of the first of its nodes in a row, and that node's launches are no programmatic dependents: an
  // attention kernel reads its rows' position before it waits for the kernel before.
  const int last_first = ps.rows - kSampledRows;
  ResState last_state{};
  Pass last = ps;
  last.rows = kSampledRows;
  last.res = &last_state;
  last.enclosing_rows = ps.rows;
  last.enclosing_position = s->position;
  last.n_embeds = 0;
  last.embeds = nullptr;
  last.embed_rows = nullptr;
  if (ps.pos_3d) last.pos_3d = ps.pos_3d + size_t(last_first) * 3;
  if (ps.mtp_pos_3d) last.mtp_pos_3d = ps.mtp_pos_3d + size_t(last_first) * 3;
  KernelOptions in_order = opts(ps.v.L);
  in_order.pdl = false;
  bool was_last = false;
  struct PassAt {
    flyx_seq* s;
    int position;
    DevParams* P;
    ~PassAt() {
      s->position = position;
      s->P = P;
    }
  } pass_at{s, s->position, s->P};
  const auto visits = ps.audit ? ps.audit->visits(ps, begin, end) : std::vector<BusBill::Visit>{};
  auto next = visits.begin();
  bool skipped_any = false;
  paged::PagedPassScope paged_pass(std::move(admission), cur.v.L.st, ps.p->temporary, ps.return_to_decode);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  const int zero_first = 0;
  const int single_rows = ps.rows;
  row_scope.attach(&res_state, &zero_first, &single_rows, 1, taps);
  // Every node of a step runs between its begin_step and end_step (step_spans.h): its layer's weights, K/V and
  // workspace bound for each of them, whatever the program runs between the layer's blocks.
  size_t need_cursor = 0;
  bool step_open = false;
  auto close_step = [&] {
    paged_pass.issue_next_pull();
    flush_step_pending(cur, row_scope.rows_active());
    paged_pass.end_step();
    row_scope.on_step_end(0);
    step_open = false;
  };
  // The node after the last a split round's part runs is the other part's: what a node reads of the next one (its
  // fusions and warm-ups) is the whole round's; segmented rounds bound lookahead strictly to `end` so no kernel in
  // segment k touches or prefetches segment k+1's weights or leaves an unjoined side stream across the cut.
  const size_t look_end = (carry && !segmented) ? ps.p->nodes.size() : end;
  // A decode plan streaming dense weights or running dense MLPs on the CPU: each streamed layer, or a CPU layer's rest,
  // copied a layer ahead into the decode dense ring, bound ahead of its first node (bind_weights.h decode_dense_*).
  // Under segmented graph capture, the outer runner owns DecodeDenseRoundGuard and acquires strictly between segments.
  const bool dense_ring = ps.round && !segmented && s->m->paged_streamed_dense_decode;
  paged::DecodeDenseRoundGuard dense_ring_guard(bm, ps.p, begin, end, cur.v.L.st, dense_ring);
  // A drafted round's start: the fold the round before it left, beside its drafting, joined ahead of its target's
  // first node (an adaptive round's: in its graph's root, adaptive_graph.cpp).
  const size_t target_at = target_start(ps.p);
  bool fold_forked = ps.round && begin == 0 && ps.fold_ahead && target_at < end;
  if (fold_forked) {
    CK(cudaEventRecord(s->fold_side.fork, ps.v.L.st));
    CK(cudaStreamWaitEvent(s->fold_side.st, s->fold_side.fork, 0));
    fold_left(s, s->fold_side.st);
    CK(cudaEventRecord(s->fold_side.join, s->fold_side.st));
  }
  // ahead of the round's drafts or beside them (an adaptive round's: draft_step_range)
  if (ps.round && begin == 0) kept_context(ps, 0, opts(ps.v.L).context_beside);
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    if (fold_forked && i == target_at) {
      CK(cudaStreamWaitEvent(ps.v.L.st, s->fold_side.join, 0));
      fold_forked = false;
    }
    if (i == target_at) kept_context_join(ps);  // its staging is the row buffers the target fills
    if (ps.audit && next != visits.end()) {
      if (i == next->end) {
        ps.audit->charge(s, next->kind, next->represents);
        ++next;
      }
      if (next != visits.end() && i == next->begin) ps.audit->mark(s);
    }
    const int span = ps.round ? -1 : steps.plan.span_of[i - begin];
    const StepSpan* sp = span >= 0 ? &steps.plan.spans[size_t(span)] : nullptr;
    if (sp && begin + sp->begin == i) {
      // At the step's first node, run or skipped: a plan's step is consumed whatever the pass skips of it.
      const paged::StepNeed& need = take_need(steps, &need_cursor, *sp, 0);
      if (!steps.idle[size_t(span)] || paged_pass.plan_active()) {
        paged_pass.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
        row_scope.bind_step(need.kind, need.visit, need.slice, steps.need_loop[size_t(span)] != 0, &cur);
        step_open = true;
      }
    }
    const bool closes_step = sp && begin + sp->end == i + 1 && step_open;
    if (skipped_node(ps, i)) {  // after the audit's edges: a visit begins and ends at its nodes, run or not
      skipped_any = true;
      if (closes_step) close_step();
      prof.mark(i);
      continue;
    }
    const bool lasts = on_last_rows(i);
    Pass& at = lasts ? last : cur;
    if (!ps.round) {
      const NodeOp op = lasts ? node_op(s->m, nd, blk, kSampledRows, ps.rows)
                              : node_op(s->m, nd, blk, node_rows(taps, nd, blk, 0, ps.rows), ps.enclosing_rows);
      if (sp) {
        // In its step, which mapped what its widest node carves: a later node reads the rows the step bound.
        if (begin + sp->begin != i && row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
      } else if (!op.leave) {
        paged_pass.map_workspace_only(op.bytes);
      } else if (row_scope.rows_active()) {
        cur.v.b.x = cur.res->x_cur;
      }
      if (lasts) {
        last.v = cur.v;
        last.v.b = layer_major_slot(s->m, layer_major_of(ps.p), cur.v.b, 0, last_first);
        last_state.x_cur = last.v.b.x;
      }
      if (!op.leave)
        paged_pass.bind_op(s->m, op.op_rows, lasts ? ps.rows : ps.enclosing_rows, op.kind, op.is_global, op.has_loop,
                           op.moe_experts, &at);
    }
    if (lasts != was_last) {
      at.res->clear_staged();
      if (lasts) {
        params_at(pass_at.P, s->P_shift, last_first, cur.v.L.st);
        last.v.L.opt = &in_order;
      }
    }
    if (audit::on())
      if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, at.rows);
    // (when Class 5 paged rows are active, end_step may release or rebind x_cur, so nothing is left for a node past
    // a step that closes; the node after the last of a split round's part is the other part's: look_end)
    size_t ahead = closes_step && row_scope.rows_active() ? kNoNode : next_run(ps, i, look_end);
    if (ahead != kNoNode && on_last_rows(ahead) != lasts) ahead = kNoNode;
    before_node(at, i, ahead, segmented ? look_end : kNoNode);
    // The next node in this node's step with no step boundary (and no paged rows' rebinding) between: what this node
    // leaves in the step's workspace is still bound when it runs (moe_layer's sum left for the HC SCATTER).
    at.res->next_in_step = ahead != kNoNode && sp && i + 1 < begin + sp->end && !row_scope.rows_active();
    // Before switching ring slots: join any side-stream reads and flush all deferred cross-layer work so every
    // kernel reading the previous layer's slot is submitted on cur.v.L.st ahead of its refill mark.
    if (dense_ring && nd.kind == FLYX_NODE_RUN && blk) {
      if (paged::decode_dense_will_switch(bm, nd.block)) {
        if (res_state.expert_work) {
          CK(cudaStreamWaitEvent(cur.v.L.st, s->expert_side.join, 0));
          res_state.expert_work = false;
        }
        if (res_state.ahead_work) {
          CK(cudaStreamWaitEvent(cur.v.L.st, s->ahead_side.join, 0));
          res_state.ahead_work = false;
        }
        flush_all_pending(cur);
        res_state.clear_staged();
      }
      paged::decode_dense_acquire(bm, nd.block, cur.v.L.st);
    }
    if (lasts) {
      s->position = pass_at.position + last_first;
      s->P = s->P_shift;
    }
    exec_node(at, i);
    if (blk && at.routed_ahead == std::get_if<MoeBlock>(blk)) at.routed_ahead = nullptr;
    bool moe_fused = false;
    if (const MoeBlock* moe = side_rows_moe(at, i, end, &moe_fused))
      if (moe_route_ahead(at, *moe, moe_fused)) at.routed_ahead = moe;
    if (lasts) {
      s->position = pass_at.position;
      s->P = pass_at.P;
    }
    was_last = lasts;
    if (closes_step) {
      close_step();
    } else if (nd.kind == FLYX_NODE_LOOP_NEXT) {
      row_scope.on_step_end(0);
    }
    prof.mark(i);
  }
  if (head) before_node(cur, end, kNoNode);  // the pass's state as the loop leaves it before the tail's first node
  if (res_state.ple_fetch) s->ple_prefetch.end_pass(cur);
  if (res_state.expert_work) CK(cudaStreamWaitEvent(ps.v.L.st, s->expert_side.join, 0));
  settle_experts(cur);
  if (res_state.ahead_work) CK(cudaStreamWaitEvent(ps.v.L.st, s->ahead_side.join, 0));
  if (res_state.fold_work) CK(cudaStreamWaitEvent(ps.v.L.st, s->fold_side.join, 0));
  kept_context_join(ps);
  flush_all_pending(cur);
  s->qsa_stage_end(ps.v.L.st);
  s->stage_end(ps.v.L.st);
  dense_ring_guard.finish();
  if (head || segmented) {
    // The tail's own row scope binds its banks: a head holding paged rows' state would hand it a dead scope's.
    if (res_state.paged_rows) throw std::logic_error("cuda: a split round with paged row banks");
    *carry = res_state;
    carry->expert_work = false;  // joined above: the tail's capture forks the expert stream again where it warms
    carry->ahead_work = false;   // (and the ahead stream where it asks)
    carry->fold_work = false;
    if (segmented) carry->clear_staged();
  }
  if (next != visits.end()) ps.audit->charge(s, next->kind, next->represents);
  // replay_head's pre-head vector: none from a pass that skipped blocks, whose last row is not the head's input
  if (skipped_any) s->head_captured = false;
  prof.finish();
}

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
  std::vector<ScoreRun> sub_score(static_cast<size_t>(subs));
  bool score_before_last = false;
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
    q.score = nullptr;
    if (ps.score && ps.score->targets_host) {
      bool any_active = false;
      for (int r = 0; r < q.rows; ++r) {
        if (ps.score->targets_host[first[size_t(j)] + r] >= 0) {
          any_active = true;
          break;
        }
      }
      if (any_active) {
        sub_score[size_t(j)] = {ps.score->targets_host + first[size_t(j)], ps.score->targets_dev + first[size_t(j)],
                                ps.score->out_dev + first[size_t(j)], q.rows, ps.score->top_logprobs};
        q.score = &sub_score[size_t(j)];
        if (j + 1 != subs) score_before_last = true;
      }
    }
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
  }
  // The pass's steps, planned once for its nodes and sub-passes and admitted against the matching plan's before any of
  // its work -- the sub-passes' parameters, a staging, an expert hold's copies, the scope's tail preload and first pulls,
  // a kernel: a refusal starts nothing (PagedPassScope::admit).
  auto* bm = const_cast<flyx_bmodel*>(m);
  // Manifest multi-slice offsets follow slice_rows(rows, sub_rows) from row 0; an unaligned follow-up turn shifts
  // slice boundaries, so fall back to direct fixed-VA mapping when pos0 is not alignment-aligned on subs > 1
  // (or when earlier sub-passes run scored HeadBlock slices beyond the manifest's last-slice-only HEAD step).
  const bool aligned_slices = (subs <= 1) || (pos0 % lm.alignment == 0 && !score_before_last);
  // The pass's feature taps and the rows they hold (its admission's plan's, decided the same way ahead of it).
  const PagedTapWindow taps =
      paged_tap_window(m, s, ps.p, ps.rows,
                       paged::PagedPassScope::matching_plan_chunk(m, ps.rows, lm.sub_rows, /*layer_major=*/true,
                                                                  /*active=*/true, aligned_slices));
  const PrefillSteps steps = layer_major_prefill_steps(ps, sub, first, taps);
  paged::PassAdmission admission = paged::PagedPassScope::admit(bm, ps.rows, lm.sub_rows, /*layer_major=*/true,
                                                                /*active=*/true, s, aligned_slices, steps.needs);
  for (int j = 0; j < subs; ++j) params_at(P0, lm.params + j, first[size_t(j)], st);  // P at each sub-pass's first row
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
  const PassProfiler prof(ps, 0, nodes);
  // Earlier sub-passes write into the same cache a later one reads. A copy launched ahead on another
  // stream (including a different staging parity) could read that range before its producer writes it.
  s->stage_begin({}, st);
  int max_sub_rows = 0;
  std::vector<int> sub_rows_vec(static_cast<size_t>(subs), 0);
  for (int j = 0; j < subs; ++j) {
    sub_rows_vec[size_t(j)] = sub[size_t(j)].rows;
    max_sub_rows = std::max(max_sub_rows, sub[size_t(j)].rows);
  }
  paged::PagedPassScope paged_pass(std::move(admission), st, ps.p->temporary, ps.return_to_decode);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  row_scope.attach(res.data(), first.data(), sub_rows_vec.data(), subs, taps);
  std::vector<char> span_skip_collapse(steps.plan.spans.size(), 0);
  for (size_t k = 0; k < steps.plan.spans.size(); ++k)
    span_skip_collapse[k] = span_skips_collapse_before_last(ps.p, steps.plan.spans[k]) ? 1 : 0;
  auto node_runs_for_sub = [&](size_t i, int j) -> bool {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    const int sp_idx = steps.plan.span_of[i];
    if (sp_idx >= 0) {
      if (node_rows(taps, nd, blk, first[size_t(j)], sub[size_t(j)].rows) <= 0) return false;
      if ((last_row_head(nd, blk) || (span_skip_collapse[size_t(sp_idx)] && head_hc_collapse(nd, blk))) &&
          j + 1 != subs && !sub[size_t(j)].score)
        return false;
      return true;
    }
    return !(last_row_head(nd, blk) && j + 1 != subs && !sub[size_t(j)].score);
  };
  // Ahead of node i of sub-pass j: before_node, told the node that sub-pass runs next in the node's step
  // (allow_same_span), or the HC SCATTER's next mix that takes its deferred scatter (next_fused, no step between).
  auto before = [&](Pass& cur, size_t i, int j, bool allow_same_span) {
    const LayerMajorLookahead la = layer_major_lookahead(
        i, nodes, steps.plan.span_of, allow_same_span, row_scope.rows_active(), node_is_hc_scatter(ps.p, i),
        [&](size_t k) { return node_runs_for_sub(k, j); },
        [&](size_t k) { return node_takes_hc_scatter(ps.p, k); });
    const bool run = la.kind != LayerMajorLookaheadKind::none &&
                     ps.p->nodes[la.next_node].kind == FLYX_NODE_RUN && ps.p->block[la.next_node];
    const bool same_span = run && la.kind == LayerMajorLookaheadKind::same_span;
    before_node(cur, i, same_span ? la.next_node : kNoNode);
    cur.res->next_in_step = same_span && !row_scope.rows_active();
    if (run && la.kind == LayerMajorLookaheadKind::hc_scatter) {
      cur.next_block = ps.p->block[la.next_node];
      cur.next_fused = true;
    }
  };
  // A node outside every step, over the sub-passes in turn (the head of the last row: the last sub-pass alone).
  auto run_free = [&](size_t i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    const int flushed_kv = pageable ? kv_of(i) : -1;
    for (int j = (last_row_head(nd, blk) && !score_before_last) ? subs - 1 : 0; j < subs; ++j) {
      if (last_row_head(nd, blk) && j + 1 != subs && !sub[size_t(j)].score) continue;
      at(j);
      Pass& cur = sub[size_t(j)];
      const NodeOp op = node_op(m, nd, blk, cur.rows, ps.rows);
      if (!op.leave) {
        paged_pass.map_workspace_only(op.bytes);
        paged_pass.bind_op(m, op.op_rows, ps.rows, op.kind, op.is_global, op.has_loop, op.moe_experts, &cur);
      } else if (row_scope.rows_active()) {
        cur.v.b.x = cur.res->x_cur;
      }
      before(cur, i, j, /*allow_same_span=*/false);
      if (audit::on())
        if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, cur.rows);
      exec_node(cur, i);
      flush_pending_hc_write(cur);  // the next sub-pass's rows run next
      if (row_scope.rows_active()) {
        flush_pending_hc_scatter(cur);
        flush_pending_moe_sum(cur);
      }
      cur.res->clear_staged();
      if (flushed_kv >= 0) s->flush_page_layer(flushed_kv, s->position, cur.rows);
      if (nd.kind == FLYX_NODE_LOOP_NEXT) row_scope.on_step_end(j);
    }
  };
  // A step's nodes, one step a sub-pass that runs any of them (the list's entries, in turn): each sub-pass's nodes
  // between its begin_step and end_step.
  size_t need_cursor = 0;
  auto run_span = [&](size_t k) {
    const StepSpan& sp = steps.plan.spans[k];
    const size_t span_needs_end = steps.first_need[k] + steps.need_count[k];
    for (int j = 0; j < subs; ++j) {
      if (need_cursor >= span_needs_end || steps.needs[need_cursor].slice != j) continue;
      at(j);
      Pass& cur = sub[size_t(j)];
      const paged::StepNeed& need = take_need(steps, &need_cursor, sp, j);
      paged_pass.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
      row_scope.bind_step(need.kind, need.visit, need.slice, steps.need_loop[k] != 0, &cur);
      size_t pull_after = sp.begin;
      for (size_t i = sp.begin; i <= sp.last_member; ++i)
        if (node_runs_for_sub(i, j)) pull_after = i;
      for (size_t i = sp.begin; i < sp.end; ++i) {
        if (!node_runs_for_sub(i, j)) continue;
        const flyx_node& nd = ps.p->nodes[i];
        const Block* blk = ps.p->block[i];
        if (i != sp.begin && row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
        const NodeOp op = node_op(m, nd, blk, node_rows(taps, nd, blk, first[size_t(j)], cur.rows), ps.rows);
        if (!op.leave)
          paged_pass.bind_op(m, op.op_rows, ps.rows, op.kind, op.is_global, op.has_loop, op.moe_experts, &cur);
        before(cur, i, j, /*allow_same_span=*/true);
        if (audit::on()) {
          if (nd.kind == FLYX_NODE_TAP) audit::step("tap", nd.block, cur.rows);
          else if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, cur.rows);
        }
        exec_node(cur, i);
        if (const int kv = pageable ? kv_of(i) : -1; kv >= 0) s->flush_page_layer(kv, s->position, cur.rows);
        if (i == pull_after) paged_pass.issue_next_pull();
      }
      flush_step_pending(cur, row_scope.rows_active());
      cur.res->clear_staged();
      paged_pass.end_step();
      row_scope.on_step_end(j);
    }
  };
  for (size_t i = 0; i < nodes;) {
    const int span = steps.plan.span_of[i];
    size_t to = i + 1;
    if (span < 0) {
      run_free(i);
    } else {
      run_span(size_t(span));
      to = steps.plan.spans[size_t(span)].end;
    }
    s->position = pos0;
    s->P = P0;
    prof.mark_range(i + 1, to);
    i = to;
  }
  bool expert_work = false, ahead_work = false;
  for (int j = 0; j < subs; ++j) {
    at(j);
    expert_work = expert_work || res[size_t(j)].expert_work;
    ahead_work = ahead_work || res[size_t(j)].ahead_work;
    flush_all_pending(sub[size_t(j)]);
  }
  s->position = pos0;
  s->P = P0;
  if (expert_work) CK(cudaStreamWaitEvent(st, s->expert_side.join, 0));
  if (ahead_work) CK(cudaStreamWaitEvent(st, s->ahead_side.join, 0));
  s->stage_end(st);
  if (pageable && ps.pages_flushed) *ps.pages_flushed = true;
  prof.finish();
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

void forward_target_head(const Pass& ps, size_t split, int copy_prefix, ResState* carry) {
  if (!carry || split <= target_start(ps.p)) throw std::logic_error("cuda: a split round's head runs no node");
  forward_nodes(ps, target_start(ps.p), split, copy_prefix, carry, false);
}

void forward_target_tail(const Pass& ps, size_t split, int copy_prefix, const ResState& carry) {
  ResState state = carry;
  forward_nodes(ps, split, ps.p->nodes.size(), copy_prefix, &state, true);
}

void forward_segment(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry, bool resume) {
  if (!carry) throw std::logic_error("cuda: a segmented round requires carry state");
  if (begin >= end) return;
  forward_nodes(ps, begin, end, copy_prefix, carry, resume, /*segmented=*/true);
}

void kept_context(const Pass& ps, int leave, bool beside) {
  ps.s->kept_beside = false;
  if (ps.kept_chunks <= 0) return;
  const flyx_bmodel* m = ps.s->m;
  const int b = m->drafters.dflash_block();
  const Block& blk = m->blocks[size_t(b)];
  // The implementation a round's context node of the block runs (lower: resolve), whose bits it gives.
  const bool fused = !generic_impl(resolve(m, flyx_node{FLYX_NODE_CONTEXT, b, 0, 0}, &blk, FLYX_MAX_ROWS));
  // Beside: draft_block waits on it before its first attention, the first of the round's nodes that reads what the
  // step writes (kept_context_join else).
  ps.s->kept_beside = kept_context_rows(ps, std::get<DFlashBlock>(blk), fused, leave, beside);
}

void kept_context_join(const Pass& ps) {
  if (!ps.s->kept_beside) return;
  CK(cudaStreamWaitEvent(ps.v.L.st, ps.v.L.side->join, 0));
  ps.s->kept_beside = false;
}

bool experts_move_beside(const Pass& ps) {
  return ps.round && !ps.batch && ps.res && ps.s->experts_in.st && ps.v.L.st == ps.s->st;
}

void settle_experts(const Pass& ps) {
  if (!ps.res || ps.res->experts_moving.empty()) return;
  const cudaStream_t st = ps.v.L.st;
  const SideStream& side = ps.s->experts_out;
  CK(cudaEventRecord(side.join, side.st));
  CK(cudaStreamWaitEvent(st, side.join, 0));
  std::map<const ExpertCacheHead*, const ExpertCacheTables*> caches;
  for (const ExpertCacheTables* t : std::exchange(ps.res->experts_moving, {})) caches.emplace(t->head, t);
  for (const auto& [head, t] : caches) expert_cache_settle(*t, st);
}

void draft_step_range(const Pass& ps, int start, int end) {
  if (start == 0) kept_context(ps, 0, opts(ps.v.L).context_beside);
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
    break;
  }
  kept_context_join(ps);
}

void run_tap(const flyx_bmodel* m, const RowView& rv, const flyx_node& n, const Block* b, int skip, int count,
             float* paged_dst, bool hc_wide16, bool res16) {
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
  const int H = m->hidden;
  const size_t row0 = size_t(skip) * size_t(H);
  float* tap_dst = paged_dst ? paged_dst : (rv.b.feats + feats_off);
  const int tap_ld = paged_dst ? H : rv.ld_feats;
  const int tap_slot = paged_dst ? 0 : n.arg0;
  cudaStream_t st = rv.L.st;
  if (n.arg1 == FLYX_TAP_HC_MEAN) {
    const int streams = m->need.hc_streams;
    if (hc_wide16)  // the pass's streams in bf16 (hc_wide16_pass)
      tap_hc_mean_bf16(reinterpret_cast<const bf16*>(rv.b.hc_wide) + row0 * size_t(std::max(streams, 1)), H, streams,
                       tap_dst, tap_ld, tap_slot, count, st);
    else
      tap_copy(rv.b.hc_wide + row0 * size_t(std::max(streams, 1)), H, tap_dst, tap_ld, tap_slot, count, st, streams);
  } else if (n.arg1 == FLYX_TAP_NORMED) {
    const auto& hb = block<HeadBlock>(m, head_idx);
    if (hb.norm.w) {
      if (res16)
        rmsnorm(x16_of(rv) + row0, H, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h + row0, H, count, H, st);
      else
        rmsnorm(rv.b.x + row0, H, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h + row0, H, count, H, st);
      tap_copy(rv.b.h + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    } else if (res16) {
      tap_copy(x16_of(rv) + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    } else {
      tap_copy(rv.b.x + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    }
  } else if (res16) {
    tap_copy(x16_of(rv) + row0, H, tap_dst, tap_ld, tap_slot, count, st);
  } else {
    tap_copy(rv.b.x + row0, H, tap_dst, tap_ld, tap_slot, count, st);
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
        // The round's PLE rows off the device: read on a side stream from here, beside the layers before the block.
        if (ps.round && ps.res && ps.res->ple_fetch) s->ple_prefetch.begin_round(ps);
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
        if (ps.score) head_score(ps, hb);
        if (ps.sample_last) {
          head(ps, hb, true);
          const float* head_src = (!hb.norm.w && !residual16(ps)) ? (rv.b.x + size_t(ps.rows - 1) * hb.hidden) : rv.b.h;
          CK(cudaMemcpyAsync(s->head_h, head_src, size_t(hb.hidden) * sizeof(float), cudaMemcpyDeviceToDevice, st));
          s->head_captured = true;
        } else if (ps.sub < 0 || ps.sub + 1 == ps.subs) {
          head_norm(hb, rv, ps.rows - 1, 1, s->head_h, residual16(ps));
          s->head_captured = true;
        }
      }
      break;
    case FLYX_NODE_TAP: {
      // A paged tap holds the slice's rows from its tap window's start on (PagedTapWindow): rows [skip, skip + count)
      // of the pass's buffers, none where the slice ends before them.
      const PagedTapWrite paged_tap = resolve_paged_tap_write(s->m, ps, n.block, n.arg0);
      if (paged_tap.paged && paged_tap.rows <= 0) break;
      const int skip = paged_tap.paged ? paged_tap.skip_rows : 0;
      const int count = paged_tap.paged ? paged_tap.rows : ps.rows;
      run_tap(s->m, rv, n, b, skip, count, paged_tap.paged ? paged_tap.dst : nullptr, ps.res && ps.res->hc_wide16,
              residual16(ps));
      break;
    }
    case FLYX_NODE_DRAFT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_draft(ps, *t, n.arg0);
      else if (const auto* e = std::get_if<Eagle4Block>(b))
        n.arg1 == FLYX_DRAFT_TREE ? eagle4_draft_tree(s, *e, n.arg0, rv.L) : eagle4_draft(s, *e, n.arg0, rv.L);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_draft(s, *g, n.arg0, rv.L);
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_draft(s, *ds, n.arg0, rv.L);
      else draft_block(s, std::get<DFlashBlock>(*b), n.arg0, rv.L, n.arg1 == FLYX_DRAFT_TREE);
      break;
    case FLYX_NODE_CONTEXT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_context(ps, *t);
      else if (const auto* e = std::get_if<Eagle4Block>(b)) eagle4_context(ps, *e);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_context(ps, *g);
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_context(ps, *ds);
      else draft_context(ps, std::get<DFlashBlock>(*b));
      break;
    case FLYX_NODE_ACCEPT: {
      // A drafted round's confidences (a selector tree's: its drafts' edge probabilities, TreeCalibration's to learn).
      const bool conf = ps.p->has_draft && (!ps.p->tree || ps.p->selector_tree) && ps.draft_conf;
      const float* dp = conf ? s->draft_prob : nullptr;
      const float* dm = conf ? s->draft_margin : nullptr;
      const int w = ps.width();
      if (ps.p->tree || ps.relaxed) {
        // A wide round's relaxed rules read each draft's logit as its head gathered it (child_logits; ld 0).
        const bool wide = ps.rows > FLYX_MAX_ROWS;
        accept_tree(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply,
                    ps.p->tree ? s->tree : nullptr, !ps.relaxed ? nullptr : wide ? s->child_z : rv.logits,
                    wide ? 0 : s->m->vocab, s->accept_stats, st, dp, dm);
        if (ps.want_logprobs)
          gather_accepted_logprobs(s->P, s->G, s->ring_dev, ps.p->tree ? s->tree : nullptr, s->lp_row_dev,
                                   s->lp_ring_dev, s->lp_ring_host_dev, FLYX_MAX_WIDE_ROWS, false, st);
        if (ps.p->tree) compact_path(ps);
      } else {
        accept(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply, st, dp, dm, ps.fold_ahead,
               opts(rv.L).pdl);
        if (ps.want_logprobs)
          gather_accepted_logprobs(s->P, s->G, s->ring_dev, nullptr, s->lp_row_dev, s->lp_ring_dev,
                                   s->lp_ring_host_dev, FLYX_MAX_WIDE_ROWS, false, st);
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

// A prefill plan with row buffers of its own (a prefill loan's, flyx_program::temporary, or an explicit layer-by-layer
// one): lower allocates them, with the pass rings its passes past a session's sliding-window ring room take
// (LayerMajor::pass_rings), and a quote of the plan prices them.  Another borrows the shared buffers, which hold none.
bool owns_prefill_buffers(const flyx_program& prog) {
  return prog.temporary || prog.order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
}
}  // namespace

int prefill_workspace_quote(flyx_bmodel* m, const flyx_program* prog, bool assume_ws_in_arena, uint64_t* bytes,
                          uint64_t* carried_bytes_per_row) {
  if (!m || !prog || !bytes || !carried_bytes_per_row) return fail("prefill_workspace: missing argument");
  try {
    LayerMajor lm;
    if (const int rc = explicit_prefill_layout(m, *prog, &lm); rc != 0) return rc;
    lm.pass_rings = owns_prefill_buffers(*prog);
    // When the active prefill PagedRuntime reserves carried prefill buffers inside stream_arena [0, carried),
    // lower_prefill allocates 0 bytes outside DevicePool (prefill_workspace returns *bytes = 0 while
    // prefill_carried_workspace still reports the real carried size so core can size the arena prefix).
    if (!assume_ws_in_arena && m->paged && m->paged->owns_carried_prefill_in_arena(prog->max_rows, lm.sub_rows)) {
      (void)prefill_carried_bytes(m, prog->max_rows, lm, carried_bytes_per_row);
      *bytes = 0;
      return 0;
    }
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
  if (prog->phase == FLYX_PHASE_VISION) {
    if (prog->max_rows < 1 || prog->n_nodes < 1) return fail("lower: bad vision program");
    auto p = std::make_unique<flyx_plan>();
    p->m = m;
    p->phase = prog->phase;
    p->width = 0;
    p->max_rows = prog->max_rows;
    bool has_class = false;
    int window = 0;  // the windowed attention blocks' window: one an encoder (encode_vision groups its rows once)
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
      if (const auto* attn = std::get_if<VitAttnBlock>(b); attn && attn->window > 0) {
        if (has_class) return fail("lower: attention windows beside class rows");
        if (window && window != attn->window) return fail("lower: attention windows of more than one size");
        window = attn->window;
      }
      if (const auto* merge = std::get_if<VisionMergeBlock>(b); merge && !ops::vision_merge_supported(merge->merge_mode))
        return fail("lower: unsupported merge mode");
      p->block.push_back(b);
      p->impl.push_back(&kGeneric);
    }
    if (!std::holds_alternative<VisionStemBlock>(*p->block.front()))
      return fail("lower: vision plan must begin with a vision_stem block");
    *out = p.release();
    return 0;
  }
  // A layer-major prefill pass (LayerMajor) holds more rows: its sub-passes are kMaxPrefillRows at most.  Only an
  // explicit layer-by-layer program runs one; its plan keeps its exact layout alongside the shared buffers so lowering
  // or running another plan cannot reconfigure them.
  if (prog->phase == FLYX_PHASE_PREFILL && !explicit_layer && prog->max_rows > kMaxPrefillRows)
    return fail("prefill passes of " + std::to_string(prog->max_rows) + " rows: the CUDA backend's passes take " +
                std::to_string(kMaxPrefillRows) + " at most (--prefill-chunk 1 to " + std::to_string(kMaxPrefillRows) +
                ")");
  if (prog->max_rows < 1 || (prog->phase == FLYX_PHASE_ROUND && prog->max_rows > m->wide_rows) ||
      (!explicit_layer && prog->max_rows > kMaxPrefillRows))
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
  p->bound = prog->bound != 0;
  if (p->bound && (prog->phase != FLYX_PHASE_PREFILL || p->temporary || prog->order != FLYX_PROGRAM_ORDER_PASS_BY_PASS))
    return fail("lower: a bound plan is a pass-by-pass prefill plan of no buffers of its own");
  p->pass_by_pass = prog->order == FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
  std::map<std::string, int> used;
  int most = 0;  // drafts the round may verify: up to a full round of given ones, else what its drafter proposes
  for (const auto& n : p->nodes) {
    std::string err;
    const Block* b = block_of(m, n, &err);
    if (!err.empty()) return fail("lower: " + err);
    if (n.kind == FLYX_NODE_RES_RESET && n.arg0 > m->need.max_bank)
      return fail("lower: RES_RESET bank depth exceeds model max_bank");
    if (n.kind == FLYX_NODE_GIVEN) most = m->wide_rows - 1;
    // A wide round's drafts are given (a chain or a tree).
    if (wide && n.kind == FLYX_NODE_DRAFT) return fail("lower: a wide round verifies given drafts");
    if (n.kind == FLYX_NODE_GIVEN && n.arg1 == FLYX_GIVEN_TREE) p->tree = true;
    if (n.kind == FLYX_NODE_RUN && b) {
      if (const auto* a = std::get_if<AttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), a->kv) == p->tree_kv.end()) p->tree_kv.push_back(a->kv);
      } else if (const auto* r = std::get_if<RelAttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), r->kv) == p->tree_kv.end()) p->tree_kv.push_back(r->kv);
      }
    }
    if (n.kind == FLYX_NODE_DRAFT && n.arg1 == FLYX_DRAFT_TREE) {
      // The DFlash2 block's candidates make a tree (ops/draft/ref.h); MTP drafts one token a step, DSpine and DFlash
      // (one candidate a row) chains.
      const auto* f = std::get_if<DFlashBlock>(b);
      const DrafterTraits* t = drafter_of(*b);
      const bool eagle = t && t->kind == DrafterKind::kEagle4;
      if (!(t && t->has_tree && (!f || f->sel_topk > 1)))
        return fail("lower: only DFlash2's block (of more than one candidate a row) and EAGLE-4 draft trees");
      // EAGLE-4's trees verify its chain of kEagleTrunk and branches beside it: of 15 drafts (narrower ones are its
      // chain with a branch or none, which its chains price better)
      if (eagle && prog->width < FLYX_MAX_ROWS - 1)
        return fail("lower: EAGLE-4 drafts trees of " + std::to_string(FLYX_MAX_ROWS - 1) + " drafts");
      p->tree = p->drafted_tree = p->has_draft = true;
      p->selector_tree = f != nullptr;
      most = FLYX_MAX_ROWS - 1;
    } else if (n.kind == FLYX_NODE_DRAFT) {
      if (n.arg1 != 0) return fail("lower: unknown draft node option " + std::to_string(n.arg1));
      p->has_draft = true;
      most = max_drafts(*b);
    }
    p->block.push_back(b);
    p->impl.push_back(wide && !fused_takes_wide(n, b) ? &kGeneric : resolve(m, n, b, p->max_rows));
    if (p->impl.back() != &kGeneric) ++used[node_name(n, b) + ": " + p->impl.back()->name];
  }
  if (prog->phase == FLYX_PHASE_ROUND && prog->width > most)
    return fail("round width exceeds what the drafter can propose");
  // A round writes one entry of the result ring (its accept: new_entry), the one ring_publish copies to the host.
  if (prog->phase == FLYX_PHASE_ROUND &&
      std::count_if(p->nodes.begin(), p->nodes.end(), [](const flyx_node& n) { return n.kind == FLYX_NODE_ACCEPT; }) != 1)
    return fail("lower: a round has exactly one accept node");
  if (prog->n_checkpoints <= 0 && prog->stop_mode != FLYX_STOP_NONE)
    return fail("lower: a stop mode (" + std::to_string(prog->stop_mode) + ") without adaptive checkpoints");
  if (prog->n_checkpoints > 0) {
#if CUDART_VERSION < 12040
    return fail("lower: adaptive stopping plans need CUDA 12.4+");
#else
    if (!m->allows_graphs()) return fail("lower: adaptive stopping plans need CUDA graphs");
    if (prog->phase != FLYX_PHASE_ROUND || !p->has_draft || p->tree || !prog->checkpoints ||
        prog->n_checkpoints < 2 || prog->n_checkpoints > FLYX_MAX_STOP_BUCKETS || prog->width >= FLYX_MAX_ROWS)
      return fail("lower: invalid adaptive stopping checkpoints");
    const int mode = prog->stop_mode;
    if (mode != FLYX_STOP_BLOCK && mode != FLYX_STOP_STEP && mode != FLYX_STOP_STEP_EARLIER)
      return fail("lower: adaptive checkpoints without a stop mode (" + std::to_string(mode) + ")");
    // A block drafted whole may verify none of it (checkpoint 0: the anchor's row alone); a step drafts at least one.
    const int least = mode == FLYX_STOP_BLOCK ? 0 : 1;
    for (int i = 0; i < prog->n_checkpoints; ++i) {
      const int c = prog->checkpoints[i];
      if (c < least || c > prog->width || (i > 0 && c <= prog->checkpoints[i - 1]))
        return fail("lower: adaptive checkpoints must be strictly increasing within [" + std::to_string(least) +
                    ", width]");
    }
    if (prog->checkpoints[prog->n_checkpoints - 1] != prog->width)
      return fail("lower: last adaptive checkpoint must equal plan width");
    p->checkpoints.assign(prog->checkpoints, prog->checkpoints + prog->n_checkpoints);
    p->stop_mode = static_cast<flyx_stop_mode>(mode);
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
    if (p->bound) {
      // Its passes run in their sequence's own row buffers (flyx_seq::bound_bufs, laid out as one pass), or the shared
      // ones where the sequence keeps none: neither are this plan's, nor counted among prefill_plans.
      p->owned_layer_major = LayerMajor{};
    } else if (owns_prefill_buffers(*prog)) {
      p->owned_layer_major = explicit_layout;
      p->owned_layer_major.pass_rings = true;
      if (const int rc = alloc_prefill_buffers(m, p.get(), prog->max_rows); rc != 0) return rc;
      if (!p->temporary) {
        try {
          std::lock_guard lock(m->prefill_mu);
          m->owned_prefill_widths.insert(explicit_layout.sub_rows ? explicit_layout.sub_rows : p->max_rows);
        } catch (const std::exception& e) {
          free_prefill_buffers(m, p.get());
          return fail_exception(e, "lower: remember prefill sub-pass width: ");
        }
      }
    } else {
      if (const int rc = ensure_prefill_rows(m, prog->max_rows); rc != 0) return rc;
      std::lock_guard lock(m->prefill_mu);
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
  if (p->phase == FLYX_PHASE_ROUND && !(p->tree && !p->drafted_tree)) plan_lowered(m, p.get());
  if (p->phase == FLYX_PHASE_ROUND) m->round_rows = std::max(m->round_rows, std::min(p->max_rows, FLYX_MAX_ROWS));
  if (p->phase == FLYX_PHASE_ROUND) {
    std::lock_guard lock(m->prefill_mu);
    m->round_plan_rows.insert(p->max_rows);
  }
  // (a wide tree reads no strata copy: validate_round)
  if (wide && !p->tree) m->wide_round = true;
  *out = p.release();
  return 0;
}

void plan_free(flyx_plan* p) {
  if (p && p->phase == FLYX_PHASE_ROUND) forget_graphs(p->m, p);
  if (p && p->phase == FLYX_PHASE_ROUND && p->m) {
    std::lock_guard lock(p->m->prefill_mu);
    if (const auto it = p->m->round_plan_rows.find(p->max_rows); it != p->m->round_plan_rows.end())
      p->m->round_plan_rows.erase(it);
  }
  if (p && p->owned_prefill_alloc) {
    if (!p->temporary) {
      const int width = p->owned_layer_major.sub_rows ? p->owned_layer_major.sub_rows : p->max_rows;
      std::lock_guard lock(p->m->prefill_mu);
      auto& widths = p->m->owned_prefill_widths;
      if (const auto at = widths.find(width); at != widths.end()) widths.erase(at);
    }
    free_prefill_buffers(p->m, p);
  } else if (p && p->phase == FLYX_PHASE_PREFILL && p->m && !p->bound) {
    // The buffers keep its rows until a narrower plan is lowered (a bound plan's passes run in their sequences').
    std::lock_guard lock(p->m->prefill_mu);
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
