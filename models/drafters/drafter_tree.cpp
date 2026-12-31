// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/drafters/drafter_tree.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <span>
#include <string>

#include "core/interfaces/drafter_kv.h"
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

std::string mtp_weight_parts_refusal(const flyx_model_desc& d, int b) {
  if (b < 0 || b >= d.n_blocks || d.blocks[b].kind != FLYX_BLOCK_MTP) return "not an MTP block";
  const flyx_mtp_block& m = d.blocks[b].mtp;
  auto kind_of = [&](int j) { return j >= 0 && j < d.n_blocks ? int(d.blocks[j].kind) : -1; };
  auto hc_phase = [&](int j, int phase) { return kind_of(j) == FLYX_BLOCK_HC && d.blocks[j].hc.phase == phase; };
  if (m.has_hc &&
      (!hc_phase(m.hc_attn, FLYX_HC_MIX) || !hc_phase(m.hc_ffn, FLYX_HC_MIX) || !hc_phase(m.hc_head, FLYX_HC_COLLAPSE)))
    return "an MTP layer whose HC blocks are not MIX, MIX and COLLAPSE";
  if (kind_of(m.attn) != FLYX_BLOCK_ATTN) return "an MTP layer without an attention block";
  if (kind_of(m.mlp) != FLYX_BLOCK_MLP && kind_of(m.mlp) != FLYX_BLOCK_MOE)
    return "an MTP layer without an MLP or MoE block";
  if (kind_of(m.embed) != FLYX_BLOCK_EMBED || kind_of(m.head) != FLYX_BLOCK_HEAD)
    return "an MTP layer without valid embedding and head blocks";
  return {};
}

bool mtp_experts_apart(std::span<const flyx_weight> weights, const flyx_moe_block& e) {
  const auto mxfp4_bank = [&weights](int w) {
    const flyx_weight& x = weights[size_t(w)];
    return x.t->ndim == 3 && x.t->dtype == FLYX_DT_GGML_MXFP4 && !x.scale && !x.scale2;
  };
  return mxfp4_bank(e.down) &&
         (e.gate_up >= 0 ? mxfp4_bank(e.gate_up) : mxfp4_bank(e.gate) && (e.up < 0 || mxfp4_bank(e.up)));
}

bool mtp_routed_experts(const flyx_model_desc& d, int b) {
  if (!mtp_weight_parts_refusal(d, b).empty() || !d.blocks[b].mtp.expert_layer) return false;
  return d.blocks[d.blocks[b].mtp.mlp].kind == FLYX_BLOCK_MOE;
}

namespace {

// The bytes of `share` of a table's rows (a draft step's routed experts, its candidates' rows).
uint64_t rows_of(uint64_t table, double share) {
  return uint64_t(std::ceil(double(table) * std::clamp(share, 0.0, 1.0)));
}

uint64_t aligned_buf(uint64_t b) { return common::sizing::align256(b) + 2 * op_sizing::kBufferAlignBytes; }

// The K norms of a block drafter's layers, stacked for its context step.
uint64_t stacked_k_norms(int layers, int head_dim) {
  return layers > 0 && head_dim > 0 ? aligned_buf(uint64_t(layers) * uint64_t(head_dim) * sizeof(float)) : 0;
}

// Collects the drafters' weight parts: the sizes of what they are made of, which of the target's tables a drafter
// reads, and a function a family.
class WeightParts {
 public:
  WeightParts(const flyx_model_desc& desc, const std::function<uint64_t(int)>& weight_bytes)
      : d(desc), bytes(weight_bytes) {
    // Identify the target's primary embed and head (first of each kind in the description); any additional embed or
    // head referenced by a drafter belongs exclusively to that drafter and moves inside its drafter_weights part.
    // If more than one non-drafter embedding exists, the manifest's single embed_weights object is not the sole table,
    // so no drafter claims a read on it.
    for (int j = 0; j < d.n_blocks; ++j) {
      if (target_embed < 0 && kind_of(j) == FLYX_BLOCK_EMBED) target_embed = j;
      if (target_head < 0 && kind_of(j) == FLYX_BLOCK_HEAD) target_head = j;
    }
    std::vector<char> drafters_own(size_t(std::max(0, d.n_blocks)), 0);
    for (int j = 0; j < d.n_blocks; ++j)
      if (kind_of(j) == FLYX_BLOCK_MTP && kind_of(d.blocks[j].mtp.embed) >= 0 && d.blocks[j].mtp.embed != target_embed)
        drafters_own[size_t(d.blocks[j].mtp.embed)] = 1;
    for (int j = 0; j < d.n_blocks; ++j) target_embeds += kind_of(j) == FLYX_BLOCK_EMBED && !drafters_own[size_t(j)];
  }

  void add(int b) {
    switch (kind_of(b)) {
      case FLYX_BLOCK_MTP: return mtp(b);
      case FLYX_BLOCK_KV_SHARED_MTP: return kv_shared_mtp(b);
      case FLYX_BLOCK_EAGLE4: return eagle4(b);
      case FLYX_BLOCK_DFLASH2: return dflash2(b);
      case FLYX_BLOCK_DSPINE: return dspine(b);
      case FLYX_BLOCK_DSPARK: return dspark(b);
      default: return;
    }
  }

  std::vector<DrafterWeightPart> out;

 private:
  const flyx_model_desc& d;
  const std::function<uint64_t(int)>& bytes;
  int target_embed = -1, target_head = -1, target_embeds = 0;

  int kind_of(int j) const { return j >= 0 && j < d.n_blocks ? int(d.blocks[j].kind) : -1; }

  uint64_t sum(std::initializer_list<int> ws) const {
    uint64_t b = 0;
    for (int w : ws) b += bytes(w);
    return b;
  }
  uint64_t norm(const flyx_norm& n) const { return bytes(n.w); }
  uint64_t layer_norm(const flyx_vnorm& n) const { return bytes(n.w) + bytes(n.b); }
  uint64_t hc(int j) const {
    const flyx_hc_block& h = d.blocks[j].hc;
    return sum({h.down, h.up, h.inject}) + norm(h.norm);
  }
  uint64_t attn(const flyx_attn_block& a) const {
    uint64_t b = norm(a.norm) + norm(a.q_norm) + norm(a.k_norm) +
                 sum({a.q, a.k, a.v, a.o, a.q_b, a.k_b, a.v_b, a.o_b, a.sinks});
    if (a.has_post_norm) b += norm(a.post_norm);
    if (a.has_indexer) b += sum({a.index_q, a.index_k}) + norm(a.index_q_norm) + norm(a.index_k_norm);
    // DSA: the head weights' projection and the LayerNorms of the query input and the key.
    if (a.has_indexer && a.index_mode == FLYX_INDEX_DSA)
      b += bytes(a.index_w) + layer_norm(a.index_q_in) + layer_norm(a.index_k_out);
    return b;
  }
  uint64_t mlp(const flyx_mlp_block& f) const {
    uint64_t b = norm(f.norm) + sum({f.gate, f.up, f.down});
    if (f.has_post_norm) b += norm(f.post_norm);
    if (f.has_out_scale) b += bytes(f.out_scale);
    if (f.has_per_layer) b += sum({f.per_layer_gate, f.per_layer_proj}) + norm(f.per_layer_norm);
    return b;
  }
  // A MoE block without its routed experts and the MLP beside them.
  uint64_t moe_shared(const flyx_moe_block& f) const {
    uint64_t b = norm(f.norm) +
                 sum({f.router, f.router_bias, f.router_logit_b, f.gate_b, f.up_b, f.down_b, f.post_conv, f.res_query});
    if (f.loop_rank > 0) b += sum({f.loop_ctrl_down, f.loop_ctrl_gain, f.loop_ctrl_forget});
    if (f.has_shared) b += sum({f.shared_gate, f.shared_up, f.shared_down, f.shared_router});
    if (f.has_router_norm) b += norm(f.router_norm) + bytes(f.router_in);
    if (f.has_expert_scale) b += bytes(f.expert_scale);
    if (f.has_post_norm) b += norm(f.post_norm);
    if (f.has_out_norm) b += norm(f.out_norm) + bytes(f.out_scale);
    // Latent experts: the projections to and from the latent width and the routed sum's norm.
    if (f.latent > 0) b += sum({f.latent_down, f.latent_up}) + norm(f.latent_norm);
    return b;
  }

  bool reads_target_embed(int embed) const { return target_embeds == 1 && target_embed >= 0 && embed == target_embed; }
  EmbedRead token_rows(int embed) const { return reads_target_embed(embed) ? EmbedRead::token_rows : EmbedRead::none; }
  EmbedRead draft_read(int embed, int head) const {
    const bool tied = reads_target_embed(embed) && kind_of(head) == FLYX_BLOCK_HEAD &&
                      d.blocks[head].head.w == d.blocks[embed].embed.table;
    return tied ? EmbedRead::whole_table : token_rows(embed);
  }
  // Whether a drafter of embedding `embed` picks its drafts through the target's untied head (a tied one's table its
  // round reads as the embedding: draft_read).
  bool picks_target_head(int embed, int head) const {
    return head >= 0 && head == target_head && draft_read(embed, head) != EmbedRead::whole_table;
  }

  // A part of drafter b, `what` in its name; its header's (layer -1) or a layer's.
  DrafterWeightPart part(int b, const std::string& what, std::vector<int> blocks, uint64_t part_bytes, bool read_by_ctx,
                         int layer = -1) const {
    DrafterWeightPart p;
    p.name = "drafter " + std::to_string(b) + " " + what;
    p.header_block = b;
    p.block = blocks.front();
    p.blocks = std::move(blocks);
    if (layer >= 0) p.layer = layer;
    p.bytes = part_bytes;
    p.read_by_context = read_by_ctx;
    return p;
  }
  static std::string layer_name(const char* family, int i) {
    return std::string(family) + " layer " + std::to_string(i) + " weights";
  }
  // A head of the drafter's own into its part.
  void own_head(DrafterWeightPart* p, int head) const {
    const flyx_head_block& h = d.blocks[head].head;
    p->blocks.push_back(head);
    p->bytes += norm(h.norm) + bytes(h.w);
    p->draft_head_bytes = bytes(h.w);
    p->draft_head_rows = h.vocab;
  }

  void mtp(int b) {
    if (!mtp_weight_parts_refusal(d, b).empty()) return;
    const flyx_mtp_block& m = d.blocks[b].mtp;
    const bool has_own_head = m.head != target_head;
    DrafterWeightPart c = part(b, "MTP context weights", {b, m.attn},
                               norm(m.norm_emb) + norm(m.norm_hidden) + norm(m.norm) + bytes(m.fc) +
                                   attn(d.blocks[m.attn].attn),
                               /*read_by_ctx=*/true);
    // The side read's norm (the rows the draft's MoE routes from), a weight of the MTP block, which the
    // backends pack with this part (drafter_part_blocks).
    if (m.has_side) c.bytes += norm(m.side_norm);
    if (m.has_hc) {
      c.blocks.push_back(m.hc_attn);
      c.bytes += hc(m.hc_attn);
    }
    // A draft step reads the part whole but its own embedding table, of which it gathers its token's row.
    uint64_t table_unread = 0;
    if (m.embed != target_embed) {
      const flyx_embed_block& e = d.blocks[m.embed].embed;
      c.blocks.push_back(m.embed);
      c.bytes += bytes(e.table) + (e.has_norm ? norm(e.norm) : 0);
      table_unread = bytes(e.table) - bytes(e.table) / uint64_t(std::max(e.vocab, 1));
    }
    if (!m.has_hc && has_own_head) own_head(&c, m.head);
    c.draft_step_bytes = c.bytes - table_unread;
    c.context_reads_target_head = !m.has_hc && !has_own_head;
    c.context_embed_read = token_rows(m.embed);
    c.draft_embed_read = draft_read(m.embed, m.head);
    c.draft_reads_target_head = picks_target_head(m.embed, m.head);
    std::sort(c.blocks.begin(), c.blocks.end());
    out.push_back(std::move(c));

    DrafterWeightPart l = part(b, "MTP layer weights", {m.mlp}, 0, /*read_by_ctx=*/false, 0);
    uint64_t unread = 0;  // of its routed experts, a draft step's row reads those it routes to
    if (m.has_hc) {
      l.blocks.insert(l.blocks.end(), {m.hc_ffn, m.hc_head});
      l.bytes += hc(m.hc_ffn) + hc(m.hc_head);
      if (has_own_head) own_head(&l, m.head);
    }
    if (kind_of(m.mlp) == FLYX_BLOCK_MLP) {
      l.bytes += mlp(d.blocks[m.mlp].mlp);
    } else {
      const flyx_moe_block& f = d.blocks[m.mlp].moe;
      l.bytes += moe_shared(f);
      // The routed experts are an expert layer of their own (mtp_routed_experts, paged_drafter_node), else the part's.
      if (!mtp_routed_experts(d, b)) {
        const uint64_t routed = sum({f.gate_up, f.gate, f.up, f.down});
        unread = routed - rows_of(routed, op_sizing::expected_expert_touch_share(1, f.top_k, f.n_experts));
        l.bytes += routed;
      }
      // The MLP beside the experts (has_mlp), which the MoE runs on the same rows: a block of this part.
      if (f.has_mlp) {
        l.blocks.push_back(f.mlp);
        l.bytes += mlp(d.blocks[f.mlp].mlp);
      }
    }
    std::sort(l.blocks.begin(), l.blocks.end());
    l.block = l.blocks.front();
    l.draft_step_bytes = l.bytes - unread;
    out.push_back(std::move(l));
  }

  void kv_shared_mtp(int b) {
    const auto& g = d.blocks[b].kv_shared_mtp;
    const bool has_own_head = g.head != g.target_head && kind_of(g.head) == FLYX_BLOCK_HEAD;
    DrafterWeightPart h = part(b, "KV-shared MTP header weights", {b}, sum({g.pre_proj, g.post_proj, g.centroids}),
                               /*read_by_ctx=*/false);
    if (g.centroids >= 0 && g.vocab > 0) h.bytes += aligned_buf(uint64_t(g.vocab) * sizeof(int32_t));
    // A draft step reads the header whole but a clustered head (centroids), whose top_k clusters' tokens it scores.
    uint64_t head_unread = 0;
    if (has_own_head) {
      own_head(&h, g.head);
      if (g.centroids >= 0 && g.n_centroids > 0 && g.top_k > 0) {
        const uint64_t table = h.draft_head_bytes;
        head_unread = table - rows_of(table, double(g.top_k) / double(g.n_centroids));
        h.draft_head_bytes = {};
        h.draft_head_rows = {};
      }
    }
    h.draft_step_bytes = h.bytes - head_unread;
    std::sort(h.blocks.begin(), h.blocks.end());
    // kv_shared_mtp_context only calls head_norm(target_head) and puts it in the ring: zero drafter weights read.
    h.context_reads_target_head = g.target_head == target_head;
    h.draft_embed_read = has_own_head ? token_rows(g.embed) : draft_read(g.embed, g.head);
    h.draft_reads_target_head = !has_own_head && picks_target_head(g.embed, g.target_head);
    out.push_back(std::move(h));
    for (int i = 0; i < g.layers; ++i) {
      const int ab = g.first_layer + 2 * i, mb = ab + 1;
      DrafterWeightPart p = part(b, layer_name("KV-shared MTP", i), {ab, mb},
                                 attn(d.blocks[ab].attn) + mlp(d.blocks[mb].mlp), /*read_by_ctx=*/false, i);
      p.draft_step_bytes = p.bytes;
      out.push_back(std::move(p));
    }
  }

  void eagle4(int b) {
    const auto& e = d.blocks[b].eagle4;
    // Its tap projection and norms only its context step reads; a draft step scores its n_cands candidates' rows of
    // the head exactly.
    uint64_t context_only = bytes(e.fc);
    for (int t = 0; t < e.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) context_only += norm(e.fc_norm[t]);
    const uint64_t rest = norm(e.in_norm) + norm(e.hidden_norm) + norm(e.post_norm) + norm(e.norm) +
                          sum({e.q, e.k, e.v, e.o, e.gate, e.up, e.down, e.cand_down, e.cand_up});
    const uint64_t head_read =
        e.vocab > 0 && e.n_cands > 0 ? rows_of(bytes(e.head), double(e.n_cands) / double(e.vocab)) : bytes(e.head);
    DrafterWeightPart h = part(b, "EAGLE-4 weights", {b}, context_only + rest + bytes(e.head), /*read_by_ctx=*/true);
    h.draft_step_bytes = rest + head_read;
    h.context_embed_read = h.draft_embed_read = token_rows(e.embed);
    out.push_back(std::move(h));
  }

  // The part DFlash2's and DSpine's layers share: `own` bytes, their K norms stacked, and the context step's
  // projection, which stacks a second copy of every layer's K and V weights (DFlashBlock::ctx).
  template <class Family, class LayerAt>
  void taps_block(int b, const char* what, const Family& f, uint64_t own, const LayerAt& layer_at) {
    DrafterWeightPart h = part(b, what, {b}, own + stacked_k_norms(f.layers, f.head_dim), /*read_by_ctx=*/true);
    for (int i = 0; i < f.layers; ++i) h.bytes += sum({layer_at(i).k, layer_at(i).v});
    h.draft_embed_read = draft_read(f.embed, f.head);
    h.draft_reads_target_head = picks_target_head(f.embed, f.head);
    h.context_may_wait = true;
    out.push_back(std::move(h));
  }

  void dflash2(int b) {
    const auto& df = d.blocks[b].dflash2;
    auto layer_at = [&](int i) -> const auto& { return d.blocks[df.first_layer + i].dflash2_layer; };
    uint64_t own = sum({df.hidden_norm.w, df.norm.w, df.fc, df.sel_hid});
    if (df.sel_rank > 0 && df.sel_hid < 0)
      own += aligned_buf(uint64_t(FLYX_MAX_ROWS) * uint64_t(df.sel_rank) * sizeof(float));
    taps_block(b, "DFlash2 shared weights", df, own, layer_at);
    for (int i = 0; i < df.layers; ++i) {
      const auto& l = layer_at(i);
      out.push_back(part(b, layer_name("DFlash2", i), {df.first_layer + i},
                         sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.attn_conv_base, l.mlp_conv_base, l.q,
                              l.k, l.v, l.o, l.gate, l.up, l.down, l.attn_conv_proj, l.mlp_conv_proj}),
                         /*read_by_ctx=*/false, i));
    }
    // Selector codebooks (sel_pred + sel_succ): read only by a draft round's selector walk or tree, never in prefill
    // context.  Splitting them into their own decode-only part with sparse_read_bytes_per_step lets the planner
    // keep them GPU-resident when VRAM is ample and place them in pinned host_read when VRAM is tight.
    if (df.sel_rank <= 0 || (df.sel_pred < 0 && df.sel_succ < 0)) return;
    DrafterWeightPart cb =
        part(b, "DFlash2 selector codebooks", {b}, sum({df.sel_pred, df.sel_succ}), /*read_by_ctx=*/false);
    // sel_pred and sel_succ are bf16 [vocab, sel_rank].  Read in place from host memory, a draft step reads 1
    // pred row and sel_topk succ rows of them, the price below; on the device a backend may read rows more than
    // once (the CUDA backend's walk that scores every step's pairs at once, which takes codebooks on the device
    // alone).
    const uint64_t row_bytes = uint64_t(df.sel_rank) * sizeof(uint16_t);
    const uint64_t pred_row = (df.sel_pred >= 0 && bytes(df.sel_pred) > 0) ? row_bytes : 0;
    const uint64_t succ_row = (df.sel_succ >= 0 && bytes(df.sel_succ) > 0) ? row_bytes : 0;
    const uint64_t per_step = pred_row + uint64_t(std::max(df.sel_topk, 1)) * succ_row;
    cb.sparse_read_bytes_per_step = cb.bytes > 0 ? std::min(cb.bytes, std::max<uint64_t>(per_step, 1)) : 0;
    out.push_back(std::move(cb));
  }

  void dspine(int b) {
    const auto& sp = d.blocks[b].dspine;
    auto layer_at = [&](int i) -> const auto& { return d.blocks[sp.first_layer + i].dspine_layer; };
    uint64_t own =
        sum({sp.hidden_norm.w, sp.norm.w, sp.fc, sp.codebook, sp.gate, sp.pred, sp.prev, sp.gate_bias});
    if (sp.hidden > 0 && sp.rank > 0)  // transposed last layer write_t [rank, hidden] bf16
      own += aligned_buf(uint64_t(sp.hidden) * uint64_t(sp.rank) * sizeof(uint16_t));
    taps_block(b, "DSpine shared weights", sp, own, layer_at);
    for (int i = 0; i < sp.layers; ++i) {
      const auto& l = layer_at(i);
      out.push_back(part(b, layer_name("DSpine", i), {sp.first_layer + i},
                         sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.q, l.k, l.v, l.o, l.gate, l.up,
                              l.down, l.read, l.write}),
                         /*read_by_ctx=*/false, i));
    }
  }

  void dspark(int b) {
    const auto& sp = d.blocks[b].dspark;
    DrafterWeightPart h =
        part(b, "DSpark shared weights", {b},
             sum({sp.tok_norm.w, sp.norm.w, sp.markov_ctx_norm.w, sp.mask_embd, sp.markov_ctx_mix, sp.markov_w1,
                  sp.markov_w2, sp.markov_w2_b, sp.joint_proj, sp.joint_proj_b}),
             /*read_by_ctx=*/true);
    h.draft_reads_target_head = picks_target_head(sp.embed, sp.head);
    out.push_back(std::move(h));
    for (int i = 0; i < sp.layers; ++i) {
      const auto& l = d.blocks[sp.first_layer + i].dspark_layer;
      out.push_back(part(b, layer_name("DSpark", i), {sp.first_layer + i},
                         sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.k_ctx_norm.w, l.ctx_norm.w, l.ctx_mix,
                              l.q, l.k, l.v, l.o, l.k_ctx, l.v_ctx, l.gate, l.up, l.down}),
                         /*read_by_ctx=*/true, i));
    }
  }
};

}  // namespace

std::vector<DrafterWeightPart> drafter_weight_parts(const flyx_model_desc& d,
                                                    const std::function<uint64_t(int)>& bytes) {
  WeightParts parts(d, bytes);
  for (int b = 0; b < d.n_blocks; ++b) parts.add(b);
  return std::move(parts.out);
}

// The node's dims as the manifest generator reads a drafter's (models/common/tree_steps.cpp): the widest
// layer's shape, n_experts its layers, top_k the rows of its block, shared_inter the vocabulary it scores, loop_rank
// DSpark's Markov rank, lora_rank the target rows it taps and sliding_window, where every drafter block is a DFlash2
// with a window, that window (its row-independent context keeps only a prefill pass's last ring of rows), else 0.
bool paged_drafter_node(const flyx_model_desc& d, const GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, ModuleNode* node) {
  const int expert_layer = tb.layers();  // the drafter's routed experts' physical layer: one past the target's
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  bool any = false;
  bool generic_ctx = false;
  int stage_taps = 0;
  // Every drafter block a row-independent sliding-window context drafter (DFlash2 with a window): its context step
  // keeps only the last ring of a prefill pass's rows, so the manifest may size the pass's taps by that ring.
  bool window_ctx_only = true;
  int window_ctx = 0;
  // A drafter cache as the description states it: DFlash2's and DSpine's layers stacked in one state (honoring
  // req.kv_format), a DSpark layer's binary16 its own; its part the state's drafter ordinal, the owner index of its
  // paged planes.
  auto add_kv = [&](int state, int n_kv, int head_dim, int window, int layers, bool allow_scaled) {
    common::ModelTreeBuilder::add_drafter_kv_state(dr, n_kv, head_dim, window, layers,
                                                   interfaces::drafter_kv_ordinal(d, state), allow_scaled);
  };
  auto merge_dims = [&](int hidden, int n_heads, int n_kv, int head_dim, int inter, int layers, int top_k, int vocab) {
    any = true;
    dr.dims.hidden = std::max(dr.dims.hidden, hidden);
    dr.dims.n_heads = std::max(dr.dims.n_heads, n_heads);
    dr.dims.n_kv = std::max(dr.dims.n_kv, n_kv);
    dr.dims.head_dim = std::max(dr.dims.head_dim, head_dim);
    dr.dims.inter = std::max(dr.dims.inter, inter);
    dr.dims.n_experts += layers;
    dr.dims.top_k = std::max(dr.dims.top_k, top_k);
    dr.dims.shared_inter = std::max(dr.dims.shared_inter, vocab);
  };
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_DFLASH2) {
      const auto& df = blk.dflash2;
      merge_dims(df.hidden, df.n_heads, df.n_kv, df.head_dim, df.inter, df.layers, df.block, vocab_out);
      stage_taps = std::max(stage_taps, df.n_taps);
      add_kv(df.kv, df.n_kv, df.head_dim, df.window, df.layers, /*allow_scaled=*/true);
      if (df.window > 0 && df.layers > 0) window_ctx = std::max(window_ctx, df.window);
      else window_ctx_only = false;
    } else if (blk.kind == FLYX_BLOCK_DSPINE) {
      const auto& sp = blk.dspine;
      window_ctx_only = false;
      merge_dims(sp.hidden, sp.n_heads, sp.n_kv, sp.head_dim, sp.inter, sp.layers, sp.block, vocab_out);
      stage_taps = std::max(stage_taps, sp.n_taps);
      add_kv(sp.kv, sp.n_kv, sp.head_dim, sp.window, sp.layers, /*allow_scaled=*/true);
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      const auto& e = blk.eagle4;
      window_ctx_only = false;
      generic_ctx = true;
      merge_dims(e.hidden, e.n_heads, e.n_kv, e.head_dim, e.inter, 1, 1, e.vocab > 0 ? e.vocab : vocab_out);
      stage_taps = std::max(stage_taps, e.n_taps);
    } else if (blk.kind == FLYX_BLOCK_MTP) {
      window_ctx_only = false;  // its context reads its rows' tokens and hidden states, every row (even a refused one's)
      if (!mtp_weight_parts_refusal(d, b).empty()) continue;
      const flyx_attn_block& a = d.blocks[blk.mtp.attn].attn;
      const flyx_block& f = d.blocks[blk.mtp.mlp];
      generic_ctx = true;
      // Each draft step attends over the layer's own K/V, which the backend keeps in the sequence; a window's ring is
      // binary16 (KvCache::allow_scaled).
      KvCache own_kv;
      own_kv.n_kv = a.n_kv;
      own_kv.head_dim = a.head_dim;
      own_kv.window = a.window;
      own_kv.allow_scaled = a.window <= 0;
      dr.draft_step_kv.push_back(own_kv);
      merge_dims(a.hidden, a.n_heads, a.n_kv, a.head_dim, f.kind == FLYX_BLOCK_MLP ? f.mlp.inter : f.moe.inter, 1, 1,
                 vocab_out);
      if (mtp_routed_experts(d, b)) {
        const flyx_moe_block& e = f.moe;
        const std::string at = "drafter " + std::to_string(b) + " MTP";
        ModuleNode mn = tb.make_node(at + ".moe", ModuleKind::moe, expert_layer);
        mn.dims.hidden = e.hidden;
        mn.dims.n_experts = e.n_experts;
        mn.dims.top_k = e.top_k;
        mn.dims.expert_inter = e.inter;
        const int gu = e.gate_up >= 0 ? e.gate_up : e.gate;
        const uint64_t experts = common::tensor_bytes(d, gu) + common::tensor_bytes(d, e.gate_up >= 0 ? -1 : e.up) +
                                 common::tensor_bytes(d, e.down);
        if (e.n_experts > 0) mn.dims.moe_expert_one_bytes = double(experts) / double(e.n_experts);
        const flyx_tensor_view* gu_t = d.weights[gu].t;
        const flyx_dtype expert_dt = gu_t ? static_cast<flyx_dtype>(gu_t->dtype) : FLYX_DT_GGML_Q8_0;
        const std::span<const uint16_t> prior = e.expert_prior
                                                    ? std::span<const uint16_t>(e.expert_prior, size_t(e.n_experts))
                                                    : std::span<const uint16_t>();
        tb.add_packed_experts(mn, expert_layer, at, e.n_experts, e.top_k, experts, expert_dt, prior);
        dr.children.push_back(std::move(mn));
      }
    } else if (blk.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = blk.kv_shared_mtp;
      window_ctx_only = false;
      generic_ctx = true;
      merge_dims(g.hidden, 0, 0, 0, 0, g.layers, 1, g.vocab > 0 ? g.vocab : vocab_out);
      for (int i = 0; i < g.layers; ++i) {
        const auto& a = d.blocks[g.first_layer + 2 * i].attn;
        const auto& f = d.blocks[g.first_layer + 2 * i + 1].mlp;
        dr.dims.n_heads = std::max(dr.dims.n_heads, a.n_heads);
        dr.dims.n_kv = std::max(dr.dims.n_kv, a.n_kv);
        dr.dims.head_dim = std::max(dr.dims.head_dim, a.head_dim);
        dr.dims.inter = std::max(dr.dims.inter, f.inter);
      }
    } else if (blk.kind == FLYX_BLOCK_DSPARK) {
      const auto& sp = blk.dspark;
      window_ctx_only = false;
      merge_dims(sp.hidden, sp.n_heads, sp.n_kv, sp.head_dim, sp.inter, sp.layers, sp.block,
                 sp.vocab_out > 0 ? sp.vocab_out : vocab_out);
      dr.dims.loop_rank = std::max(dr.dims.loop_rank, sp.markov_rank);
      for (int i = 0; i < sp.layers; ++i) {
        const flyx_dspark_layer_block& y = d.blocks[sp.first_layer + i].dspark_layer;
        add_kv(y.kv, sp.n_kv, sp.head_dim, y.window, 1, /*allow_scaled=*/false);
      }
    }
  }
  if (!any) return false;
  dr.dims.lora_rank = stage_taps;
  dr.dims.sliding_window = window_ctx_only ? window_ctx : 0;
  const flyx_dtype dtype = ws.q8_parts ? FLYX_DT_GGML_Q8_0 : embed_dtype;
  common::ModelTreeBuilder::add_drafter_weight_blocks(
      dr, drafter_weight_parts(d, [&d](int w) { return common::packed_weight_bytes(d, w); }), dtype);
  dr.scratch_fn = [ws, stage_taps, generic_ctx](int rows, bool) -> std::vector<WorkspaceOp> {
    uint64_t b = op_sizing::drafter_context_workspace_bytes(rows, ws, stage_taps);
    if (generic_ctx) b = std::max(b, op_sizing::generic_workspace_bytes(rows, ws, /*prefill=*/true));
    return {{"context", b, {{"context", b}}}};
  };
  *node = std::move(dr);
  return true;
}

}  // namespace flyx::models::drafters
