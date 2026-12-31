// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a model's rounds and prompt passes ask of their row buffers (RowNeeds), from its blocks and state table.
#include "backends/cuda/block_weights.h"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/row_buffers.h"
#include "backends/cuda/runtime/window_ring.h"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <climits>
#include <utility>
#include <vector>

namespace flyx::cuda {

namespace {
// A MoE block of MXFP4 pass experts (mxfp4_pass_moe as bind leaves it): gpt-oss's clamped SwiGLU, gate|up (one matrix:
// stacked at load, or fused in the file) and down packed MXFP4 blocks.
bool mxfp4_pass_block(const MoeBlock& f) {
  const std::vector<ExpertMatFormat> mats = expert_formats(f);
  return f.act.kind == FLYX_MOE_SWIGLU_OAI && !f.separate_gate_up &&
         std::all_of(mats.begin(), mats.end(), [](const ExpertMatFormat& w) { return w.blocks(FLYX_DT_GGML_MXFP4); });
}
// Whether any of a MoE block's experts are packed MXFP4 blocks.
bool mxfp4_block(const MoeBlock& f) {
  const std::vector<ExpertMatFormat> mats = expert_formats(f);
  return std::any_of(mats.begin(), mats.end(), [](const ExpertMatFormat& w) { return w.blocks(FLYX_DT_GGML_MXFP4); });
}
// Whether a MoE block's experts are gateless, both projections MXFP4 blocks with 8-bit inputs: what the models' sizing
// (GenericWorkspaceDims::moe_pair) sees of gateless_passes_stage_up.
bool gateless_q8_mxfp4(const MoeBlock& f) {
  if (!f.gateless()) return false;
  const auto takes = [](const ExpertMat& w) {
    return w.blk.dtype == FLYX_DT_GGML_MXFP4 && w.blk.q8 && !w.blk.bf16 && !w.blk.mxfp8 && !w.blk.mxfp8_q8;
  };
  // A bound pass asks this on every launch. Only sizing can need a layer's description in place of its addresses.
  if (f.gate_up.packed() && f.down.packed()) return takes(f.gate_up) && takes(f.down);
  if (!f.described_experts) return false;
  const auto mats = expert_formats(f);
  return std::all_of(mats.begin(), mats.end(), [&](const ExpertMatFormat& w) { return w.planes.blk_data && takes(w.mat); });
}
// Whether moe_mxfp4_mxfp8_pass takes a gateless block's up and down by their blocks' scales.
bool mxfp8_pass_block(const MoeBlock& f, const std::vector<ExpertMatFormat>& mats) {
  const auto takes = [](const ExpertMatFormat& w) { return w.blocks(FLYX_DT_GGML_MXFP4) && w.mat.blk.q8; };
  return std::all_of(mats.begin(), mats.end(), takes) &&
         moe_mxfp4_mxfp8_scales_fit(f.n_experts, f.inter, f.expert_in()) &&
         moe_mxfp4_mxfp8_scales_fit(f.n_experts, f.expert_in(), f.inter);
}
}  // namespace

bool stage_pass_block(const MoeBlock& f) {
  const std::vector<ExpertMatFormat> mats = expert_formats(f);
  return mxfp4_pass_block(f) ||
         std::any_of(mats.begin(), mats.end(), [](const ExpertMatFormat& w) { return w.planes.w; });
}

namespace {
// Calls fn(matrix, K) for every GGML block matrix of the model that takes its inputs in 8 bits, where decode-once's
// staging could be asked for: the one place that lists them, so the workspace of a width and the first crossover width
// (decode_once_first_width) are of the same matrices.
template <class Fn>
void for_each_decode_once_candidate(const flyx_bmodel* m, Fn&& fn) {
  auto consider_mat = [&](const BlockMat& w, int K) {
    if (w.q8 && w.rows > 0 && K > 0) fn(w, K);
  };
  auto consider_lin = [&](const Lin& l, int K) {
    for (const BlockMat& w : l.blk) consider_mat(w, K);
  };
  for (const Block& blk : m->blocks) {
    if (const auto* f = std::get_if<MlpBlock>(&blk)) {
      consider_lin(f->w_gu, f->hidden);
      consider_lin(f->w_down, f->inter);
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      consider_lin(g->w_in, g->hidden);
      consider_lin(g->w_out, g->v_width());
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      consider_lin(a->w_in, a->hidden);
      consider_lin(a->w_out, a->nh * a->hd);
    } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
      if (e->shared_inter > 0) {
        consider_lin(e->shared_gu, e->hidden);
        consider_lin(e->shared_down, e->shared_inter);
      }
      if (e->latent > 0) {  // latent experts' projections in and out (MoeRun's route and latent_tail)
        consider_lin(e->latent_down, e->hidden);
        consider_lin(e->latent_up, e->latent);
      }
    } else if (const auto* h = std::get_if<HeadBlock>(&blk)) {
      consider_mat(h->wb, h->hidden);
    }
  }
}

}  // namespace

void decode_once_stage_need(const flyx_bmodel* m, int rows, size_t* codes_bytes, size_t* scales_bytes) {
  *codes_bytes = 0;
  *scales_bytes = 0;
  if (!m || rows <= FLYX_MAX_ROWS) return;
  const int tuning = m->opt.kernels.tuning;
  for_each_decode_once_candidate(m, [&](const BlockMat& w, int K) {
    if (rows < gemm_blocks_decode_once_min_rows(tuning, w.dtype, w.rows, K)) return;
    *codes_bytes = std::max(*codes_bytes, gemm_blocks_decode_once_codes_bytes(w.dtype, w.rows, K));
    *scales_bytes = std::max(*scales_bytes, gemm_blocks_decode_once_scales_bytes(w.dtype, w.rows, K));
  });
}

namespace {
// The fewest rows at which decode_once_stage_need names staging (RowNeeds::decode_once_from): a candidate's
// min_rows is INT_MAX exactly where its scales would be 0, so past FLYX_MAX_ROWS the staging is nonzero from the
// least min_rows on.
int decode_once_first_width(const flyx_bmodel* m) {
  const int tuning = m->opt.kernels.tuning;
  int from = INT_MAX;
  for_each_decode_once_candidate(m, [&](const BlockMat& w, int K) {
    from = std::min(from, gemm_blocks_decode_once_min_rows(tuning, w.dtype, w.rows, K));
  });
  return from == INT_MAX ? INT_MAX : std::max(from, FLYX_MAX_ROWS + 1);
}

// Whether a linear of the block, or the head it is, takes its inputs in 8 bits.
bool takes_q8(const Block& blk) {
  const auto* h = std::get_if<HeadBlock>(&blk);
  return (h && h->wb.q8) || any_lin(blk, [](const Lin& l) { return l.q8_inputs(); });
}

// Hyper-connection projections the load made Q8_0 (BackendOptions::hc_quant: 1, or auto on a quantized model;
// loader/bind_drafters.cpp resolve_hc_quant). Their 8-bit inputs set RowNeeds::q8 for the whole model, so every op's
// carve stages 8-bit rows (scratch_bytes' q8 parts: past 16 rows the prefill GEMMs' 24 MiB of partial sums). A model's
// generic sizing takes q8 from its file's weight activations (FLYX_ACT_Q8), which say nothing of a conversion the
// backend chose. The test is the effective quantization, not the option: auto keeping a float file's projections,
// or a model without hyper-connections, made none.
bool hc_made_q8(const flyx_bmodel* m, const RowNeeds& n) {
  if (m->opt.hc_quant == 0 || !n.q8 || n.hc_streams == 0) return false;
  return std::any_of(m->blocks.begin(), m->blocks.end(), [](const Block& blk) {
    return std::holds_alternative<HcBlock>(blk) && takes_q8(blk);
  });
}

// A MoE block's expert banks with 8-bit inputs, on the device or cold: RowNeeds::q8 takes them from the file's
// activations (settle_rows), and so does a model's generic sizing.
bool experts_take_q8(const Block& blk) {
  const auto* e = std::get_if<MoeBlock>(&blk);
  if (!e) return false;
  return e->gate_up.blk.q8 || e->up.blk.q8 || e->down.blk.q8;
}
}  // namespace

std::vector<PassRingCache> window_pass_ring_caches(const flyx_bmodel* m) {
  std::vector<PassRingCache> out;
  for (size_t i = 0; i < m->states.kv.size(); ++i) {
    const KvSpec& k = m->states.kv[i];
    if (k.window <= 0 || k.draft || k.layers != 1 || k.sparse) continue;
    const int kv = int(i);
    PassRingCache c{kv, k.window, k.nkv, k.hd, k.fp8(), false};
    bool read = false, other = false;
    for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
      const Block& blk = m->blocks[bi];
      if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv) {
        // A drafter's step (Gemma 4's assistant) reads the session's ring after the pass, as it would have been.
        if (m->of_drafter(bi)) continue;
        other = other || a->window <= 0 || a->index_state >= 0;
        read = true;
        c.window = std::max<int64_t>(c.window, a->window);
        c.read_later = c.read_later || a->kv_shared;
      } else if (const auto* r = std::get_if<RelAttnBlock>(&blk); r && r->kv == kv) {
        other = true;  // rel_attn_layer writes its wide passes in pieces of its ring
      } else if (const auto* d = std::get_if<DSparkLayer>(&blk); d && d->kv == kv) {
        other = true;
      } else if (const auto* f = std::get_if<DFlashBlock>(&blk); f && f->kv == kv) {
        other = true;
      } else if (const auto* e = std::get_if<Eagle4Block>(&blk); e && e->attn.kv == kv) {
        other = true;
      }
    }
    if (read && !other) out.push_back(c);
  }
  return out;
}

bool gateless_passes_stage_up(const flyx_bmodel* m, const MoeBlock& f, bool q8_passes) {
  return q8_passes && m->opt.fusion && m->opt.kernels.moe_mmq && gateless_q8_mxfp4(f);
}

RowNeeds row_needs(const flyx_bmodel* m) {
  RowNeeds n;
  int k = 0;         // largest GEMM K
  int target_k = 0;  // largest GEMM K among target blocks only (Gate 4: drafters never alter target dispatch)
  int pass0_pushes = 0;
  bool has_rel_attn = false;
  bool mxfp4_moe = false, other_moe = false;         // sparse MoEs of MXFP4 pass experts, and the others
  bool gateless_mxfp4 = false, gated_mxfp4 = false;  // MoEs with MXFP4 experts, by their experts' gate
  // (moe_mmq=0 asks for the kernels with the rounds' bits, in place of every pass kernel)
  bool gateless_mxfp8 = m->opt.kernels.moe_pass_mxfp8 && m->opt.kernels.moe_mmq;
  bool nvfp4_moe = false;                            // ... with NVFP4 experts (not GGML blocks), on the device or cold
  bool cur_drafter = false;
  auto ks = [&](std::initializer_list<int> l) {
    const int mx = std::max(l);
    k = std::max(k, mx);
    if (!cur_drafter) target_k = std::max(target_k, mx);
  };
  // lora_down_rows' slice sums a row: the stacked input-side a's (`r_in` floats over K `in`) and the output-side a
  // (`r_out` floats over K `last_in`)
  auto lora_part = [&](int r_in, int r_out, int in, int last_in) {
    if (r_in > 0 && in > 0) n.lora_part = std::max(n.lora_part, lora_down_part_floats(r_in, in, 1));
    if (r_out > 0 && last_in > 0) n.lora_part = std::max(n.lora_part, lora_down_part_floats(r_out, last_in, 1));
  };
  for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
    const Block& blk = m->blocks[bi];
    cur_drafter = m->of_drafter(bi);
    if (const auto* p = std::get_if<PleBlock>(&blk)) {
      const int W = p->dims.streams * p->dims.hidden, Z = p->heads() * p->dims.row_width;
      n.ple_embed = std::max(n.ple_embed, Z);
      n.ple_input = std::max(n.ple_input, W + 1);
      n.ple_heads = std::max(n.ple_heads, p->heads());
      n.proj = std::max(n.proj, W);
      n.act = std::max(n.act, W);
      ks({Z});
    } else if (const auto* hc = std::get_if<HcBlock>(&blk)) {
      n.hc_streams = std::max(n.hc_streams, hc->streams);
      // The static READ and WRITE (and the EXPAND before them) read the streams and x alone, and a READ with has_side
      // writes the side rows: no projection, activation or GEMM of theirs.
      const bool vectors = m->hc_static && (hc->phase == FLYX_HC_READ || hc->phase == FLYX_HC_WRITE ||
                                            hc->phase == FLYX_HC_EXPAND);
      n.side |= hc->phase == FLYX_HC_READ && hc->has_side;
      if (!vectors) {
        n.proj = std::max({n.proj, hc->streams * hc->hidden, hc->rank + hc->streams});
        n.act = std::max(n.act, hc->rank + hc->streams);
        ks({hc->streams * hc->hidden, hc->rank});
      }
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (a->index_state >= 0) {
        n.index_proj = std::max(n.index_proj, (1 + a->index_heads) * a->index_dim);
        n.index_group = n.index_group ? std::min(n.index_group, a->group) : a->group;
        n.index_keep = std::max(n.index_keep, a->budget / a->group);
        // DSA: its query input's LayerNorm rows in act (attn_layer's dsa_inputs)
        if (a->index_mode == FLYX_INDEX_DSA) n.act = std::max(n.act, a->hidden);
      }
      n.proj = std::max(n.proj, a->n_in());
      n.act = std::max(n.act, a->nh * a->hd);
      n.q = std::max(n.q, a->nh * a->hd);
      n.attn_state = std::max(n.attn_state, a->nh * kFlashStateFloats(a->hd));
      n.split_state = std::max(n.split_state, a->nh * kSplitStateFloats(a->hd));
      n.lora = std::max({n.lora, a->lora.in_rank, a->lora.out_rank});
      lora_part(a->lora.in_rank, a->lora.out_rank, a->hidden, a->nh * a->hd);
      if (a->w_in.packed()) n.mixer_in_blocks = true;
      ks({a->hidden, a->nh * a->hd, a->lora.max_rank});
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      n.proj = std::max(n.proj, g->n_in());
      n.act = std::max(n.act, g->v_width());
      n.gdn_o = std::max(n.gdn_o, g->v_width());
      if (g->gd.updates > 1) n.gdp = true;
      n.lora = std::max({n.lora, g->lora.in_rank, g->lora.out_rank});  // qkv|z|b|a's; out's after
      lora_part(g->lora.in_rank, g->lora.out_rank, g->hidden, g->v_width());
      if (g->w_out.packed()) n.gdn_out_blocks = true;
      if (g->w_in.packed()) n.mixer_in_blocks = true;
      ks({g->hidden, g->v_width(), g->lora.max_rank});
    } else if (const auto* q = std::get_if<PerLayerInputBlock>(&blk)) {
      n.per_layer = std::max(n.per_layer, q->width());
      n.proj = std::max(n.proj, q->width());  // the embedded rows' projection
      ks({q->table.hidden});
    } else if (const auto* f = std::get_if<MlpBlock>(&blk)) {
      n.proj = std::max(n.proj, f->gateless() ? f->inter : 2 * f->inter);  // a squared-ReLU MLP's up alone
      n.act = std::max(n.act, f->inter);
      if (f->per_layer >= 0) ks({f->per_layer_dim});
      if (!f->w_gu.packed() && !f->w_down.packed()) {
        n.glu = true;
        if (!cur_drafter) n.target_glu = true;
      }
      n.lora = std::max({n.lora, f->lora.in_rank, f->lora.out_rank});
      lora_part(f->lora.in_rank, f->lora.out_rank, f->hidden, f->inter);
      ks({f->hidden, f->inter, f->lora.max_rank});
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      has_rel_attn = true;
      if (r->post_conv)
        n.pending_post_conv_weights = std::max(n.pending_post_conv_weights, size_t(r->hidden) * r->conv);
      const int q_dim = r->nh * r->hd, kv_dim = r->nkv * r->hd;
      n.proj = std::max({n.proj, 2 * q_dim + r->nh * r->d_rel, kv_dim, r->nh});
      n.act = std::max({n.act, q_dim, kv_dim});
      n.q = std::max(n.q, q_dim);
      n.attn_state = std::max(n.attn_state, r->nh * kFlashStateFloats(r->hd));
      n.rel_q = std::max(n.rel_q, r->nh * r->d_rel);
      n.max_rel_nh = std::max(n.max_rel_nh, r->nh);
      n.max_rel_extent = std::max(n.max_rel_extent, r->rel_extent);
      n.sink = std::max(n.sink, r->nh);
      n.kv_dim = std::max(n.kv_dim, kv_dim);
      if (r->window == 0) n.kv_dyn = std::max(n.kv_dyn, r->nkv * r->conv);
      n.max_loop_rank = std::max(n.max_loop_rank, r->loop_rank);
      if (r->res_push && r->loop_rank == 0) ++pass0_pushes;
      // (the group's room and the ahead stream are settled here, once: asked for every such block, grouped or not)
      n.round_q8 = std::max(n.round_q8, size_t(kRoundGroupInputs) * FLYX_MAX_ROWS * size_t(r->hidden));
      const int r_in =
          std::max({r->lora.rank[0] + r->lora.rank[1] + r->lora.rank[2], r->lora.rank[3], r->lora.rank[4]});
      n.lora = std::max({n.lora, r_in, r->lora.out_rank});  // q|gate|rel's; k's, v's and o's one at a time after
      lora_part(r_in, r->lora.out_rank, r->hidden, q_dim);
      ks({r->hidden, q_dim, 2 * r->hidden, r->loop_rank, r->lora.max_rank});
    } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
      if (e->post_conv)
        n.pending_post_conv_weights = std::max(n.pending_post_conv_weights, size_t(e->hidden) * e->conv);
      n.proj = std::max({n.proj, e->n_experts, 2 * e->shared_inter});
      n.act = std::max(n.act, e->shared_inter);
      if (e->shared_inter) {
        if (m->opt.side_ahead) n.shared_proj = std::max(n.shared_proj, 2 * e->shared_inter);
        ks({e->shared_inter});
      }
      n.moe_experts = std::max(n.moe_experts, e->n_experts);
      n.moe_topk = std::max(n.moe_topk, e->top_k);
      n.moe_inter = std::max(n.moe_inter, e->inter);
      const std::vector<ExpertMatFormat> mats = expert_formats(*e);  // gate|up or gate, down, up apart
      bool has_nvfp4 = false;
      for (size_t k = 0; k < mats.size(); ++k) {
        const ExpertMatFormat& w = mats[k];
        has_nvfp4 |= w.planes.q;
        n.moe_bf16 |= w.mat.blk.bf16;
        if (m->opt.kernels.moe_mmq && w.planes.blk_data && w.mat.blk.q8 && moe_mmq_type(w.mat.blk.dtype))
          n.moe_mmq_inputs = std::max(
              n.moe_mmq_inputs, k == 1 ? size_mul(size_t(e->top_k), size_t(e->inter)) : size_t(e->expert_in()));
      }
      n.moe_nvfp4 |= has_nvfp4;
      (mxfp4_pass_block(*e) ? mxfp4_moe : other_moe) = true;
      if (mxfp4_block(*e)) {
        (e->gateless() ? gateless_mxfp4 : gated_mxfp4) = true;
        gateless_mxfp8 = gateless_mxfp8 && e->gateless() && mxfp8_pass_block(*e, mats);
      }
      if (has_nvfp4) nvfp4_moe = true;
      if (e->router_in) n.act = std::max(n.act, e->hidden);  // the router's own input rows (moe_layer)
      n.max_loop_rank = std::max(n.max_loop_rank, e->loop_rank);
      n.lora = std::max({n.lora, e->lora.in_rank, e->lora.out_rank});  // gate|up's; down's weighted first product after
      lora_part(e->lora.in_rank, 0, e->hidden, 0);
      n.lora_moe |= bool(e->lora);
      n.latent = std::max(n.latent, e->latent);  // latent_down's rows, the routed sum (RowBufs::latent_in, latent_out)
      ks({e->hidden, e->inter, 2 * e->hidden, e->loop_rank, e->lora.max_rank, e->latent});
    } else if (const auto* h = std::get_if<HeadBlock>(&blk)) {
      n.lora = std::max(n.lora, h->lora.out_rank);
      ks({h->hidden});
    } else if (const auto* t = std::get_if<MtpBlock>(&blk)) {
      n.mtp = true;
      n.side |= t->has_side;  // its draft steps' side rows, in the session's own (RowBufs::side)
      ks({2 * m->hidden});
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      n.mtp = true;  // MTP's row buffers: its step's input (mcat, 2 target_hidden), its residual (mx), the ring's (mhn)
      ks({2 * g->target_hidden, g->hidden});
    } else if (const auto* e = std::get_if<Eagle4Block>(&blk)) {
      // MTP's row buffers (mcat, mx, mhn), its taps; its context's q|k|v of a prefill pass go to act (mcat and mhn
      // are in proj's slot there: eagle4_context)
      const AttnBlock& a = e->attn;
      n.mtp = true;
      n.feats += e->n_taps * e->target_hidden;
      n.proj = std::max({n.proj, a.n_in(), 2 * e->mlp.inter});
      n.act = std::max({n.act, a.n_in(), a.nh * a.hd, e->mlp.inter});
      n.q = std::max(n.q, a.nh * a.hd);
      n.attn_state = std::max(n.attn_state, a.nh * kFlashStateFloats(a.hd));
      n.split_state = std::max(n.split_state, a.nh * kSplitStateFloats(a.hd));
      ks({2 * e->hidden, a.nh * a.hd, e->mlp.inter, e->n_taps * e->target_hidden, e->cand_rank});
    } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
      const int df_feats = d->n_taps * d->target_hidden;
      n.feats += df_feats;
      n.cx = std::max(n.cx, d->hidden);
      n.ckv = std::max(n.ckv, d->ctx_width());
      n.select_q8 = std::max(n.select_q8, size_t(FLYX_MAX_ROWS) * kSelectPoolRowBytes);
      ks({d->hidden, d->inter, d->nh * d->hd, df_feats, d->dspine.code, d->dspine.rank});  // the bridge's GEMMs too
    } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
      n.dspark = true;
      n.feats += ds->n_taps * m->hidden;
      n.cx = std::max(n.cx, ds->hidden);
      n.ckv = std::max(n.ckv, 2 * ds->nkv * ds->hd);
      ks({ds->hidden, ds->inter, ds->nh * ds->hd, 2 * ds->hidden + 2 * ds->markov_rank, ds->markov_rank});
    }
    // By the weights as the load made them: a drafter's linears made Q8_0 declare no 8-bit inputs in the file.
    const bool q8 = takes_q8(blk);
    n.q8 |= q8;
    (cur_drafter ? n.q8_drafter : n.q8_target) |= q8 || experts_take_q8(blk);
  }
  if (n.lora > 0) n.lora = (n.lora + 3) / 4 * 4;
  if (has_rel_attn) n.max_bank = std::max(pass0_pushes + 2, 4);
  n.k_max = (k + 63) / 64 * 64;
  n.target_k_max = target_k ? (target_k + 63) / 64 * 64 : n.k_max;
  n.moe_mxfp4 = mxfp4_moe && !other_moe;
  n.moe_mxfp4_q8_passes = n.moe_mxfp4 || (gateless_mxfp4 && !gated_mxfp4);
  n.moe_mxfp4_mxfp8_passes = gateless_mxfp4 && gateless_mxfp8;
  n.moe_pass = (mxfp4_moe || other_moe) && !nvfp4_moe;
  ws_sizing::MoePairWidths quoted{};  // the models' sizing, which sees no option
  for (const Block& b : m->blocks)
    if (const auto* e = std::get_if<MoeBlock>(&b)) {
      n.moe_pair.take(e->hidden, e->latent, e->inter, e->gateless(),
                      gateless_passes_stage_up(m, *e, n.moe_mxfp4_q8_passes));
      // blocks=bf16 leaves no trace of the file's format in the bound matrices: such experts count as quoted staged,
      // so that the floor names their carve.
      quoted.take(e->hidden, e->latent, e->inter, e->gateless(),
                  !m->opt.packed_blocks || (n.moe_mxfp4_q8_passes && gateless_q8_mxfp4(*e)));
    }
  n.moe_raw_up = n.moe_pair.pass_up > quoted.pass_up;
  const auto planes = [](const Lin& l) { return l.q != nullptr; };
  n.fp4 = true;
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& b = m->blocks[i];
    n.fp4_lin = n.fp4_lin || any_lin(b, planes);
    if (const auto* e = std::get_if<MoeBlock>(&b))
      n.moe_shared_fp4 = n.moe_shared_fp4 || planes(e->shared_gu) || planes(e->shared_down);
    if (m->of_drafter(i)) continue;
    if (const auto* g = std::get_if<GdnBlock>(&b)) n.fp4 = n.fp4 && planes(g->w_in) && planes(g->w_out);
    else if (const auto* a = std::get_if<AttnBlock>(&b)) n.fp4 = n.fp4 && planes(a->w_in) && planes(a->w_out);
    else if (const auto* f = std::get_if<MlpBlock>(&b)) n.fp4 = n.fp4 && planes(f->w_gu) && planes(f->w_down);
    else if (std::holds_alternative<RelAttnBlock>(b) || std::holds_alternative<MoeBlock>(b)) n.fp4 = false;
  }
  // Settled here once, so a prefill workspace quote reads them without a look over the blocks.
  n.load_q8 = hc_made_q8(m, n) || (n.q8_drafter && !n.q8_target);
  n.decode_once_from = decode_once_first_width(m);
  n.pass_rings = window_pass_ring_caches(m);
  return n;
}

int max_drafts(const Block& drafter) {
  // DFlash2: its block, or a round's rows drafted at once (draft_block's wide block); DSpine: the block it was made for
  if (const auto* d = std::get_if<DFlashBlock>(&drafter))
    return d->dspine ? d->block - 1 : std::max(d->block, FLYX_MAX_ROWS) - 1;
  if (const auto* ds = std::get_if<DSparkBlock>(&drafter)) return ds->block - 1;
  return drafter_paradigm(drafter) == DrafterParadigm::kStep ? FLYX_MAX_ROWS - 1 : 0;  // a step a draft
}

}  // namespace flyx::cuda
