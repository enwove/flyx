// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a model's rounds and prompt passes ask of their row buffers (RowNeeds), from its blocks and state table.
#include "backends/cuda/block_weights.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/row_buffers.h"
#include "backends/cuda/runtime/window_ring.h"
#include "flyx/kv_storage.h"

#include <algorithm>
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
// Whether a MoE block's experts are gateless, both projections MXFP4 blocks with 8-bit inputs: what the sizing of the
// routed pairs (RowNeeds::moe_pair) sees of gateless_passes_stage_up.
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

void decode_once_stage_need(const flyx_bmodel* m, int rows, size_t* codes_bytes, size_t* scales_bytes) {
  *codes_bytes = 0;
  *scales_bytes = 0;
  if (!m || rows <= FLYX_MAX_ROWS) return;
  const KernelOptions& kernels = m->opt.kernels;
  const auto take_mat = [&](const BlockMat& w, int K) {
    if (!w.q8 || w.rows <= 0 || K <= 0 || i8_block_weights(kernels, w, K) ||  // that GEMM decodes as it goes
        rows < gemm_blocks_decode_once_min_rows(kernels.tuning, w.dtype, w.rows, K))
      return;
    *codes_bytes = std::max(*codes_bytes, gemm_blocks_decode_once_codes_bytes(w.dtype, w.rows, K));
    *scales_bytes = std::max(*scales_bytes, gemm_blocks_decode_once_scales_bytes(w.dtype, w.rows, K));
  };
  const auto take = [&](const Lin& l, int K) {
    for (const BlockMat& w : l.blk) take_mat(w, K);
  };
  for (const Block& blk : m->blocks) {
    if (const auto* f = std::get_if<MlpBlock>(&blk)) {
      take(f->w_gu, f->hidden);
      take(f->w_down, f->inter);
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      take(g->w_in, g->hidden);
      take(g->w_out, g->v_width());
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      take(a->w_in, a->hidden);
      take(a->w_out, a->nh * a->hd);
    } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
      if (e->shared_inter > 0) {
        take(e->shared_gu, e->hidden);
        take(e->shared_down, e->shared_inter);
      }
      if (e->latent > 0) {  // latent experts' projections in and out (MoeRun's route and latent_tail)
        take(e->latent_down, e->hidden);
        take(e->latent_up, e->latent);
      }
    } else if (const auto* h = std::get_if<HeadBlock>(&blk)) {
      take_mat(h->wb, h->hidden);
    }
  }
}

namespace {
// Whether a linear of the block, or the head it is, takes its inputs in 8 bits.
bool takes_q8(const Block& blk) {
  const auto* h = std::get_if<HeadBlock>(&blk);
  return (h && h->wb.q8) || any_lin(blk, [](const Lin& l) { return l.q8_inputs(); });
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

namespace {

// `most` grows to hold each of `amounts`.
template <class T, class... Amounts>
void grow(T& most, Amounts... amounts) {
  ((most = std::max(most, T(amounts))), ...);
}

// Whether every projection of a target's block is NVFP4 planes; a block without one of these says nothing against it.
bool all_planes(const Block& b) {
  const auto both = [](const Lin& in, const Lin& out) { return in.q && out.q; };
  if (const auto* g = std::get_if<GdnBlock>(&b)) return both(g->w_in, g->w_out);
  if (const auto* a = std::get_if<AttnBlock>(&b)) return both(a->w_in, a->w_out);
  if (const auto* f = std::get_if<MlpBlock>(&b)) return both(f->w_gu, f->w_down);
  return !is_a<RelAttnBlock, MoeBlock>(&b);
}

// The model's needs, each block's taken in turn.
class NeedsReader {
 public:
  explicit NeedsReader(const flyx_bmodel* m) : m_(m) {
    // (moe_mmq=0 asks for the kernels with the rounds' bits, in place of every pass kernel)
    gateless_mxfp8_ = m->opt.kernels.moe_pass_mxfp8 && m->opt.kernels.moe_mmq;
    n.fp4 = true;
  }

  RowNeeds read() && {
    for (size_t i = 0; i < m_->blocks.size(); ++i) {
      const Block& b = m_->blocks[i];
      drafter_ = m_->of_drafter(i);
      std::visit([&](const auto& block) { take(block); }, b);
      // By the weights as the load made them: a drafter's linears made Q8_0 declare no 8-bit inputs in the file.
      n.q8 |= takes_q8(b);
      n.fp4_lin |= any_lin(b, [](const Lin& l) { return l.q != nullptr; });
      if (!drafter_) n.fp4 = n.fp4 && all_planes(b);
    }
    settle();
    return std::move(n);
  }

 private:
  template <class Other>
  void take(const Other&) {}  // what asks for no rows

  void take(const PleBlock& p) {
    const int W = p.dims.streams * p.dims.hidden, Z = p.heads() * p.dims.row_width;
    grow(n.ple_embed, Z);
    grow(n.ple_input, W + 1);
    grow(n.ple_heads, p.heads());
    grow(n.proj, W);
    grow(n.act, W);
    gemm_k(Z);
  }

  void take(const PerLayerInputBlock& q) {
    grow(n.per_layer, q.width());
    grow(n.proj, q.width());  // the embedded rows' projection
    gemm_k(q.table.hidden);
  }

  void take(const HcBlock& hc) {
    grow(n.hc_streams, hc.streams);
    n.side |= hc.phase == FLYX_HC_READ && hc.has_side;
    // The static READ and WRITE (and the EXPAND before them) read the streams and x alone, and a READ with has_side
    // writes the side rows: no projection, activation or GEMM of theirs.
    if (m_->hc_static &&
        (hc.phase == FLYX_HC_READ || hc.phase == FLYX_HC_WRITE || hc.phase == FLYX_HC_EXPAND))
      return;
    grow(n.proj, hc.streams * hc.hidden, hc.rank + hc.streams);
    grow(n.act, hc.rank + hc.streams);
    gemm_k(hc.streams * hc.hidden, hc.rank);
  }

  void take(const AttnBlock& a) {
    if (a.index_state >= 0) {
      grow(n.index_proj, (1 + a.index_heads) * a.index_dim);
      n.index_group = n.index_group ? std::min(n.index_group, a.group) : a.group;
      grow(n.index_keep, a.budget / a.group);
      // DSA: its query input's LayerNorm rows in act (attn_layer's dsa_inputs)
      if (a.index_mode == FLYX_INDEX_DSA) grow(n.act, a.hidden);
    }
    grow(n.proj, a.n_in());
    windowed_attention(a.nh, a.hd);
    adapters(a.lora.in_rank, a.lora.out_rank, a.hidden, a.nh * a.hd);
    n.mixer_in_blocks |= a.w_in.packed();
    gemm_k(a.hidden, a.nh * a.hd, a.lora.max_rank);
  }

  void take(const GdnBlock& g) {
    grow(n.proj, g.n_in());
    grow(n.act, g.v_width());
    grow(n.gdn_o, g.v_width());
    n.gdp |= g.gd.updates > 1;
    adapters(g.lora.in_rank, g.lora.out_rank, g.hidden, g.v_width());  // qkv|z|b|a's; out's after
    n.gdn_out_blocks |= g.w_out.packed();
    n.mixer_in_blocks |= g.w_in.packed();
    gemm_k(g.hidden, g.v_width(), g.lora.max_rank);
  }

  void take(const MlpBlock& f) {
    grow(n.proj, f.gateless() ? f.inter : 2 * f.inter);  // a squared-ReLU MLP's up alone
    grow(n.act, f.inter);
    if (f.per_layer >= 0) gemm_k(f.per_layer_dim);
    if (!f.w_gu.packed() && !f.w_down.packed()) {
      n.glu = true;
      n.target_glu |= !drafter_;
    }
    adapters(f.lora.in_rank, f.lora.out_rank, f.hidden, f.inter);
    gemm_k(f.hidden, f.inter, f.lora.max_rank);
  }

  void take(const RelAttnBlock& r) {
    rel_attn_ = true;
    if (r.post_conv) grow(n.pending_post_conv_weights, size_t(r.hidden) * r.conv);
    const int q_dim = r.nh * r.hd, kv_dim = r.nkv * r.hd;
    grow(n.proj, 2 * q_dim + r.nh * r.d_rel, kv_dim, r.nh);
    grow(n.act, q_dim, kv_dim);
    grow(n.q, q_dim);
    grow(n.attn_state, r.nh * kFlashStateFloats(r.hd));
    grow(n.rel_q, r.nh * r.d_rel);
    grow(n.max_rel_nh, r.nh);
    grow(n.max_rel_extent, r.rel_extent);
    grow(n.sink, r.nh);
    grow(n.kv_dim, kv_dim);
    if (r.window == 0) grow(n.kv_dyn, r.nkv * r.conv);
    grow(n.max_loop_rank, r.loop_rank);
    if (r.res_push && r.loop_rank == 0) ++pass0_pushes_;
    // (the group's room and the ahead stream are settled here, once: asked for every such block, grouped or not)
    grow(n.round_q8, size_t(kRoundGroupInputs) * FLYX_MAX_ROWS * size_t(r.hidden));
    // q|gate|rel's; k's, v's and o's one at a time after
    const int in_rank = std::max({r.lora.rank[0] + r.lora.rank[1] + r.lora.rank[2], r.lora.rank[3], r.lora.rank[4]});
    adapters(in_rank, r.lora.out_rank, r.hidden, q_dim);
    gemm_k(r.hidden, q_dim, 2 * r.hidden, r.loop_rank, r.lora.max_rank);
  }

  void take(const MoeBlock& e) {
    if (e.post_conv) grow(n.pending_post_conv_weights, size_t(e.hidden) * e.conv);
    grow(n.proj, e.n_experts, 2 * e.shared_inter);
    grow(n.act, e.shared_inter);
    if (e.shared_inter) {
      if (m_->opt.side_ahead) grow(n.shared_proj, 2 * e.shared_inter);
      gemm_k(e.shared_inter);
    }
    n.moe_shared_fp4 |= e.shared_gu.q || e.shared_down.q;
    grow(n.moe_experts, e.n_experts);
    grow(n.moe_topk, e.top_k);
    grow(n.moe_inter, e.inter);
    experts(e);
    if (e.router_in) grow(n.act, e.hidden);  // the router's own input rows (moe_layer)
    grow(n.max_loop_rank, e.loop_rank);
    adapters(e.lora.in_rank, e.lora.out_rank, e.hidden, 0);  // gate|up's; down's weighted first product after
    n.lora_moe |= bool(e.lora);
    grow(n.latent, e.latent);  // latent_down's rows, the routed sum (RowBufs::latent_in, latent_out)
    gemm_k(e.hidden, e.inter, 2 * e.hidden, e.loop_rank, e.lora.max_rank, e.latent);
  }

  // What the formats of a MoE's experts ask: which kernels its passes may take is the whole model's (settle).
  void experts(const MoeBlock& e) {
    const std::vector<ExpertMatFormat> mats = expert_formats(e);  // gate|up or gate, down, up apart
    for (size_t i = 0; i < mats.size(); ++i) {
      const ExpertMatFormat& w = mats[i];
      n.moe_nvfp4 |= w.planes.q;
      n.moe_bf16 |= w.mat.blk.bf16;
      if (m_->opt.kernels.moe_mmq && w.planes.blk_data && w.mat.blk.q8 && moe_mmq_type(w.mat.blk.dtype))
        grow(n.moe_mmq_inputs, i == 1 ? size_mul(size_t(e.top_k), size_t(e.inter)) : size_t(e.expert_in()));
    }
    (mxfp4_pass_block(e) ? mxfp4_moe_ : other_moe_) = true;
    if (mxfp4_block(e)) {
      (e.gateless() ? gateless_mxfp4_ : gated_mxfp4_) = true;
      gateless_mxfp8_ = gateless_mxfp8_ && e.gateless() && mxfp8_pass_block(e, mats);
    }
  }

  void take(const HeadBlock& h) {
    adapters(0, h.lora.out_rank, 0, 0);
    gemm_k(h.hidden);
  }

  void take(const MtpBlock& t) {
    n.mtp = true;
    n.side |= t.has_side;  // its draft steps' side rows, in the session's own (RowBufs::side)
    gemm_k(2 * m_->hidden);
  }

  void take(const KvSharedMtpBlock& g) {
    n.mtp = true;  // MTP's row buffers: its step's input (mcat, 2 target_hidden), its residual (mx), the ring's (mhn)
    gemm_k(2 * g.target_hidden, g.hidden);
  }

  void take(const Eagle4Block& e) {
    // MTP's row buffers (mcat, mx, mhn), its taps; its context's q|k|v of a prefill pass go to act (mcat and mhn
    // are in proj's slot there: eagle4_context)
    const AttnBlock& a = e.attn;
    n.mtp = true;
    n.feats += e.n_taps * e.target_hidden;
    grow(n.proj, a.n_in(), 2 * e.mlp.inter);
    grow(n.act, a.n_in(), e.mlp.inter);
    windowed_attention(a.nh, a.hd);
    gemm_k(2 * e.hidden, a.nh * a.hd, e.mlp.inter, e.n_taps * e.target_hidden, e.cand_rank);
  }

  void take(const DFlashBlock& d) {
    const int feats = d.n_taps * d.target_hidden;
    block_drafter(feats, d.hidden, d.ctx_width());
    grow(n.select_q8, size_t(FLYX_MAX_ROWS) * kSelectPoolRowBytes);
    gemm_k(d.hidden, d.inter, d.nh * d.hd, feats, d.dspine.code, d.dspine.rank);  // the bridge's GEMMs too
  }

  void take(const DSparkBlock& d) {
    n.dspark = true;
    block_drafter(d.n_taps * m_->hidden, d.hidden, 2 * d.nkv * d.hd);
    gemm_k(d.hidden, d.inter, d.nh * d.hd, 2 * d.hidden + 2 * d.markov_rank, d.markov_rank);
  }

  void block_drafter(int feats, int hidden, int context) {
    n.feats += feats;
    grow(n.cx, hidden);
    grow(n.ckv, context);
  }

  void windowed_attention(int heads, int hd) {
    grow(n.act, heads * hd);
    grow(n.q, heads * hd);
    grow(n.attn_state, heads * kFlashStateFloats(hd));
    grow(n.split_state, heads * kSplitStateFloats(hd));
  }

  // The widths K of the GEMMs a block runs, its target's apart (Gate 4: a drafter never alters the target's dispatch).
  template <class... Widths>
  void gemm_k(Widths... widths) {
    grow(k_, widths...);
    if (!drafter_) grow(target_k_, widths...);
  }

  // Adapters' first products, and lora_down_rows' slice sums a row: the stacked input-side a's (`in_rank` floats over
  // K `in`) and the output-side a (`out_rank` floats over K `last_in`).
  void adapters(int in_rank, int out_rank, int in, int last_in) {
    grow(n.lora, in_rank, out_rank);
    if (in_rank > 0 && in > 0) grow(n.lora_part, lora_down_part_floats(in_rank, in, 1));
    if (out_rank > 0 && last_in > 0) grow(n.lora_part, lora_down_part_floats(out_rank, last_in, 1));
  }

  // What only all the blocks together tell.
  void settle() {
    n.lora = (n.lora + 3) / 4 * 4;
    if (rel_attn_) n.max_bank = std::max(pass0_pushes_ + 2, 4);
    n.k_max = (k_ + 63) / 64 * 64;
    n.target_k_max = target_k_ ? (target_k_ + 63) / 64 * 64 : n.k_max;
    n.moe_mxfp4 = mxfp4_moe_ && !other_moe_;
    n.moe_mxfp4_q8_passes = n.moe_mxfp4 || (gateless_mxfp4_ && !gated_mxfp4_);
    n.moe_mxfp4_mxfp8_passes = gateless_mxfp4_ && gateless_mxfp8_;
    n.moe_pass = (mxfp4_moe_ || other_moe_) && !n.moe_nvfp4;
    for (const Block& b : m_->blocks)
      if (const auto* e = std::get_if<MoeBlock>(&b))
        n.moe_pair.take(e->hidden, e->latent, e->inter, e->gateless(),
                        gateless_passes_stage_up(m_, *e, n.moe_mxfp4_q8_passes));
    n.pass_rings = window_pass_ring_caches(m_);
  }

  const flyx_bmodel* m_;
  RowNeeds n;
  bool drafter_ = false;  // the block being read is a drafter's
  int k_ = 0, target_k_ = 0;
  int pass0_pushes_ = 0;
  bool rel_attn_ = false;
  bool mxfp4_moe_ = false, other_moe_ = false;         // sparse MoEs of MXFP4 pass experts, and the others
  bool gateless_mxfp4_ = false, gated_mxfp4_ = false;  // MoEs with MXFP4 experts, by their experts' gate
  bool gateless_mxfp8_ = false;                        // every MXFP4 one gateless, its scales MXFP8 passes'
};

}  // namespace

RowNeeds row_needs(const flyx_bmodel* m) { return NeedsReader(m).read(); }

int max_drafts(const Block& drafter) {
  // DFlash2: its block, or a round's rows drafted at once (draft_block's wide block); DSpine: the block it was made for
  if (const auto* d = std::get_if<DFlashBlock>(&drafter))
    return d->dspine ? d->block - 1 : std::max(d->block, FLYX_MAX_ROWS) - 1;
  if (const auto* ds = std::get_if<DSparkBlock>(&drafter)) return ds->block - 1;
  return drafter_paradigm(drafter) == DrafterParadigm::kStep ? FLYX_MAX_ROWS - 1 : 0;  // a step a draft
}

}  // namespace flyx::cuda
