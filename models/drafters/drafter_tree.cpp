// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/drafters/drafter_tree.h"

#include <algorithm>
#include <initializer_list>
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

std::vector<DrafterWeightPart> drafter_weight_parts(const flyx_model_desc& d,
                                                    const std::function<uint64_t(int)>& bytes) {
  auto align256 = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  auto sum = [&](std::initializer_list<int> ws) {
    uint64_t b = 0;
    for (int w : ws) b += bytes(w);
    return b;
  };
  auto norm = [&](const flyx_norm& n) { return bytes(n.w); };
  auto hc = [&](int j) {
    const flyx_hc_block& h = d.blocks[j].hc;
    return sum({h.down, h.up, h.inject}) + norm(h.norm);
  };
  auto attn_bytes = [&](const flyx_attn_block& a) {
    uint64_t b = norm(a.norm) + norm(a.q_norm) + norm(a.k_norm) +
                 sum({a.q, a.k, a.v, a.o, a.q_b, a.k_b, a.v_b, a.o_b, a.sinks});
    if (a.has_post_norm) b += norm(a.post_norm);
    if (a.has_indexer) b += sum({a.index_q, a.index_k}) + norm(a.index_q_norm) + norm(a.index_k_norm);
    return b;
  };
  auto mlp_bytes = [&](const flyx_mlp_block& f) {
    uint64_t b = norm(f.norm) + sum({f.gate, f.up, f.down});
    if (f.has_post_norm) b += norm(f.post_norm);
    if (f.has_out_scale) b += bytes(f.out_scale);
    if (f.has_per_layer) b += sum({f.per_layer_gate, f.per_layer_proj}) + norm(f.per_layer_norm);
    return b;
  };
  auto head_bytes = [&](int j) {
    const flyx_head_block& h = d.blocks[j].head;
    return norm(h.norm) + bytes(h.w);
  };
  auto embed_bytes = [&](int j) {
    const flyx_embed_block& e = d.blocks[j].embed;
    return bytes(e.table) + (e.has_norm ? norm(e.norm) : 0);
  };
  // Identify the target's primary embed and head (first of each kind in the description); any additional embed or head
  // referenced by a drafter belongs exclusively to that drafter and moves inside its drafter_weights part.
  // If more than one non-drafter embedding exists, the manifest's single embed_weights object is not the sole table,
  // so no drafter claims a read on it.
  int target_embed = -1, target_head = -1;
  for (int j = 0; j < d.n_blocks; ++j) {
    if (target_embed < 0 && d.blocks[j].kind == FLYX_BLOCK_EMBED) target_embed = j;
    if (target_head < 0 && d.blocks[j].kind == FLYX_BLOCK_HEAD) target_head = j;
  }
  std::vector<char> drafter_own_embed(size_t(std::max(0, d.n_blocks)), 0);
  for (int j = 0; j < d.n_blocks; ++j) {
    if (d.blocks[j].kind == FLYX_BLOCK_MTP && d.blocks[j].mtp.embed >= 0 && d.blocks[j].mtp.embed < d.n_blocks &&
        d.blocks[j].mtp.embed != target_embed)
      drafter_own_embed[size_t(d.blocks[j].mtp.embed)] = 1;
  }
  int target_embeds = 0;
  for (int j = 0; j < d.n_blocks; ++j) {
    if (d.blocks[j].kind == FLYX_BLOCK_EMBED && !drafter_own_embed[size_t(j)]) ++target_embeds;
  }
  auto reads_target_embed = [&](int embed) {
    return target_embeds == 1 && target_embed >= 0 && embed == target_embed;
  };
  auto draft_read = [&](int embed, int head) {
    if (!reads_target_embed(embed)) return EmbedRead::none;
    const bool tied = head >= 0 && head < d.n_blocks && d.blocks[head].kind == FLYX_BLOCK_HEAD &&
                      d.blocks[head].head.w == d.blocks[embed].embed.table;
    return tied ? EmbedRead::whole_table : EmbedRead::token_rows;
  };
  std::vector<DrafterWeightPart> out;
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_MTP) {
      if (!mtp_weight_parts_refusal(d, b).empty()) continue;
      const flyx_mtp_block& m = blk.mtp;
      const flyx_attn_block& a = d.blocks[m.attn].attn;
      const bool own_embed = (m.embed != target_embed);
      const bool own_head = (m.head != target_head);
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart c;
      c.name = at + " MTP context weights";
      c.header_block = c.block = b;
      c.blocks = {m.attn, b};
      c.bytes = norm(m.norm_emb) + norm(m.norm_hidden) + norm(m.norm) + bytes(m.fc) + attn_bytes(a);
      if (m.has_hc) {
        c.blocks.push_back(m.hc_attn);
        c.bytes += hc(m.hc_attn);
      }
      if (own_embed) {
        c.blocks.push_back(m.embed);
        c.bytes += embed_bytes(m.embed);
      }
      if (!m.has_hc && own_head) {
        c.blocks.push_back(m.head);
        c.bytes += head_bytes(m.head);
      }
      c.read_by_context = true;
      c.context_reads_target_head = (!m.has_hc && !own_head);
      c.context_embed_read = reads_target_embed(m.embed) ? EmbedRead::token_rows : EmbedRead::none;
      c.draft_embed_read = draft_read(m.embed, m.head);
      std::sort(c.blocks.begin(), c.blocks.end());
      out.push_back(std::move(c));

      DrafterWeightPart l;
      l.name = at + " MTP layer weights";
      l.header_block = b;
      l.layer = 0;
      if (m.has_hc) {
        l.blocks = {m.hc_ffn, m.hc_head};
        l.bytes = hc(m.hc_ffn) + hc(m.hc_head);
      }
      if (m.has_hc && own_head) {
        l.blocks.push_back(m.head);
        l.bytes += head_bytes(m.head);
      }
      if (d.blocks[m.mlp].kind == FLYX_BLOCK_MLP) {
        l.blocks.push_back(m.mlp);
        l.bytes += mlp_bytes(d.blocks[m.mlp].mlp);
      } else if (d.blocks[m.mlp].kind == FLYX_BLOCK_MOE) {
        const flyx_moe_block& f = d.blocks[m.mlp].moe;
        l.blocks.push_back(m.mlp);
        l.bytes += norm(f.norm) +
                   sum({f.router, f.router_bias, f.router_logit_b, f.gate_up, f.gate, f.up, f.down, f.gate_b, f.up_b,
                        f.down_b, f.post_conv, f.res_query});
        if (f.loop_rank > 0) l.bytes += sum({f.loop_ctrl_down, f.loop_ctrl_gain, f.loop_ctrl_forget});
        if (f.has_shared) l.bytes += sum({f.shared_gate, f.shared_up, f.shared_down, f.shared_router});
        if (f.has_router_norm) l.bytes += norm(f.router_norm) + bytes(f.router_in);
        if (f.has_expert_scale) l.bytes += bytes(f.expert_scale);
        if (f.has_post_norm) l.bytes += norm(f.post_norm);
        if (f.has_out_norm) l.bytes += norm(f.out_norm) + bytes(f.out_scale);
      }
      std::sort(l.blocks.begin(), l.blocks.end());
      l.block = l.blocks.front();
      l.read_by_context = false;
      out.push_back(std::move(l));
    } else if (blk.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = blk.kv_shared_mtp;
      const bool own_head =
          g.head >= 0 && g.head < d.n_blocks && g.head != g.target_head && d.blocks[g.head].kind == FLYX_BLOCK_HEAD;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " KV-shared MTP header weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      h.bytes = sum({g.pre_proj, g.post_proj, g.centroids});
      if (g.centroids >= 0 && g.vocab > 0) {
        h.bytes += align256(uint64_t(g.vocab) * sizeof(int32_t)) + 2 * op_sizing::kBufferAlignBytes;
      }
      if (own_head) {
        h.blocks.push_back(g.head);
        h.bytes += head_bytes(g.head);
      }
      std::sort(h.blocks.begin(), h.blocks.end());
      // kv_shared_mtp_context only calls head_norm(target_head) and puts it in the ring: zero drafter weights read.
      h.read_by_context = false;
      h.context_reads_target_head = (g.target_head == target_head);
      h.draft_embed_read = own_head ? (reads_target_embed(g.embed) ? EmbedRead::token_rows : EmbedRead::none)
                                    : draft_read(g.embed, g.head);
      out.push_back(std::move(h));
      for (int i = 0; i < g.layers; ++i) {
        const int ab = g.first_layer + 2 * i;
        const int mb = g.first_layer + 2 * i + 1;
        DrafterWeightPart p;
        p.name = at + " KV-shared MTP layer " + std::to_string(i) + " weights";
        p.header_block = b;
        p.block = ab;
        p.blocks = {ab, mb};
        p.layer = i;
        p.bytes = attn_bytes(d.blocks[ab].attn) + mlp_bytes(d.blocks[mb].mlp);
        p.read_by_context = false;
        out.push_back(std::move(p));
      }
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      const auto& e = blk.eagle4;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " EAGLE-4 weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      for (int t = 0; t < e.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) h.bytes += norm(e.fc_norm[t]);
      h.bytes += norm(e.in_norm) + norm(e.hidden_norm) + norm(e.post_norm) + norm(e.norm);
      h.bytes += sum({e.fc, e.q, e.k, e.v, e.o, e.gate, e.up, e.down, e.cand_down, e.cand_up, e.head});
      h.read_by_context = true;
      h.context_embed_read = reads_target_embed(e.embed) ? EmbedRead::token_rows : EmbedRead::none;
      h.draft_embed_read = reads_target_embed(e.embed) ? EmbedRead::token_rows : EmbedRead::none;
      out.push_back(std::move(h));
    } else if (blk.kind == FLYX_BLOCK_DFLASH2) {
      const auto& df = blk.dflash2;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " DFlash2 shared weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      h.bytes = sum({df.hidden_norm.w, df.norm.w, df.fc, df.sel_hid, df.sel_pred, df.sel_succ});
      if (df.layers > 0 && df.head_dim > 0)  // every layer's K norm, stacked for the context step
        h.bytes += align256(uint64_t(df.layers) * uint64_t(df.head_dim) * sizeof(float)) +
                   2 * op_sizing::kBufferAlignBytes;
      if (df.sel_rank > 0 && df.sel_hid < 0)
        h.bytes += align256(uint64_t(FLYX_MAX_ROWS) * uint64_t(df.sel_rank) * sizeof(float)) +
                   2 * op_sizing::kBufferAlignBytes;
      // The context step's projection stacks a second copy of every layer's K and V weights (DFlashBlock::ctx).
      for (int i = 0; i < df.layers; ++i) {
        const auto& l = d.blocks[df.first_layer + i].dflash2_layer;
        h.bytes += bytes(l.k) + bytes(l.v);
      }
      h.read_by_context = true;
      h.draft_embed_read = draft_read(df.embed, df.head);
      out.push_back(std::move(h));
      for (int i = 0; i < df.layers; ++i) {
        const auto& l = d.blocks[df.first_layer + i].dflash2_layer;
        DrafterWeightPart p;
        p.name = at + " DFlash2 layer " + std::to_string(i) + " weights";
        p.header_block = b;
        p.block = df.first_layer + i;
        p.blocks = {p.block};
        p.layer = i;
        p.bytes = sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.attn_conv_base, l.mlp_conv_base, l.q, l.k,
                       l.v, l.o, l.gate, l.up, l.down, l.attn_conv_proj, l.mlp_conv_proj});
        p.read_by_context = false;
        out.push_back(std::move(p));
      }
    } else if (blk.kind == FLYX_BLOCK_DSPINE) {
      const auto& sp = blk.dspine;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " DSpine shared weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      h.bytes = sum({sp.hidden_norm.w, sp.norm.w, sp.fc, sp.codebook, sp.gate, sp.pred, sp.prev, sp.gate_bias});
      if (sp.layers > 0 && sp.head_dim > 0)
        h.bytes += align256(uint64_t(sp.layers) * uint64_t(sp.head_dim) * sizeof(float)) +
                   2 * op_sizing::kBufferAlignBytes;
      if (sp.hidden > 0 && sp.rank > 0)  // transposed last layer write_t [rank, hidden] bf16
        h.bytes += align256(uint64_t(sp.hidden) * uint64_t(sp.rank) * sizeof(uint16_t)) +
                   2 * op_sizing::kBufferAlignBytes;
      for (int i = 0; i < sp.layers; ++i) {
        const auto& l = d.blocks[sp.first_layer + i].dspine_layer;
        h.bytes += bytes(l.k) + bytes(l.v);
      }
      h.read_by_context = true;
      h.draft_embed_read = draft_read(sp.embed, sp.head);
      out.push_back(std::move(h));
      for (int i = 0; i < sp.layers; ++i) {
        const auto& l = d.blocks[sp.first_layer + i].dspine_layer;
        DrafterWeightPart p;
        p.name = at + " DSpine layer " + std::to_string(i) + " weights";
        p.header_block = b;
        p.block = sp.first_layer + i;
        p.blocks = {p.block};
        p.layer = i;
        p.bytes = sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.q, l.k, l.v, l.o, l.gate, l.up, l.down,
                       l.read, l.write});
        p.read_by_context = false;
        out.push_back(std::move(p));
      }
    } else if (blk.kind == FLYX_BLOCK_DSPARK) {
      const auto& sp = blk.dspark;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " DSpark shared weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      h.bytes = sum({sp.tok_norm.w, sp.norm.w, sp.markov_ctx_norm.w, sp.mask_embd, sp.markov_ctx_mix, sp.markov_w1,
                     sp.markov_w2, sp.markov_w2_b, sp.joint_proj, sp.joint_proj_b});
      h.read_by_context = true;
      out.push_back(std::move(h));
      for (int i = 0; i < sp.layers; ++i) {
        const auto& l = d.blocks[sp.first_layer + i].dspark_layer;
        DrafterWeightPart p;
        p.name = at + " DSpark layer " + std::to_string(i) + " weights";
        p.header_block = b;
        p.block = sp.first_layer + i;
        p.blocks = {p.block};
        p.layer = i;
        p.bytes = sum({l.norm.w, l.post_norm.w, l.q_norm.w, l.k_norm.w, l.k_ctx_norm.w, l.ctx_norm.w, l.ctx_mix, l.q,
                       l.k, l.v, l.o, l.k_ctx, l.v_ctx, l.gate, l.up, l.down});
        p.read_by_context = true;
        out.push_back(std::move(p));
      }
    } else if (blk.kind == FLYX_BLOCK_DV) {
      const auto& v = blk.dv;
      const std::string at = "drafter " + std::to_string(b);
      DrafterWeightPart h;
      h.name = at + " DV shared weights";
      h.header_block = h.block = b;
      h.blocks = {b};
      h.bytes = norm(v.norm) + sum({v.mask_emb, v.res_in, v.res_out, v.sel_a, v.sel_h, v.sel_b});
      if (v.vocab > 0 && v.sel_rank > 0) {
        // Precomputed selector token tables sel_ta / sel_tb [2][vocab, sel_rank] float32.
        h.bytes += align256(2 * uint64_t(v.vocab) * uint64_t(v.sel_rank) * sizeof(float)) +
                   2 * op_sizing::kBufferAlignBytes;
      }
      h.read_by_context = false;  // DV runs only in decode rounds (never during prefill)
      h.draft_embed_read = draft_read(v.embed, v.head);
      out.push_back(std::move(h));
      for (int i = 0; i < v.layers; ++i) {
        const auto& l = d.blocks[v.first_layer + i].dv_layer;
        DrafterWeightPart p;
        p.name = at + " DV layer " + std::to_string(i) + " weights";
        p.header_block = b;
        p.block = v.first_layer + i;
        p.blocks = {p.block};
        p.layer = i;
        p.bytes = norm(l.norm) + norm(l.post_norm);
        for (int li = 0; li < FLYX_LINS; ++li) p.bytes += bytes(l.lora[li].a) + bytes(l.lora[li].b);
        p.read_by_context = false;
        out.push_back(std::move(p));
      }
    }
  }
  return out;
}

// The node's dims as the manifest generator reads a drafter's (models/common/model_tree_builder.cpp): the widest
// layer's shape, n_experts its layers, top_k the rows of its block, shared_inter the vocabulary it scores, loop_rank
// DSpark's Markov rank, lora_rank the target rows it taps and sliding_window, where every drafter block is a DFlash2
// with a window, that window (its row-independent context keeps only a prefill pass's last ring of rows), else 0.
bool paged_drafter_node(const flyx_model_desc& d, const GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, ModuleNode* node) {
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  bool any = false;
  bool generic_ctx = false;
  int stage_taps = 0;
  // Every drafter block a row-independent sliding-window context drafter (DFlash2 with a window): its context step
  // keeps only the last ring of a prefill pass's rows, so the manifest may size the pass's taps by that ring.
  bool window_ctx_only = true;
  int window_ctx = 0;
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
      for (int i = 0; i < df.layers; ++i) add_kv(df.n_kv, df.head_dim, df.window);
      if (df.window > 0 && df.layers > 0) window_ctx = std::max(window_ctx, df.window);
      else window_ctx_only = false;
    } else if (blk.kind == FLYX_BLOCK_DSPINE) {
      const auto& sp = blk.dspine;
      any = true;
      window_ctx_only = false;
      dr.dims.hidden = std::max(dr.dims.hidden, sp.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, sp.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, sp.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, sp.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, sp.inter);
      dr.dims.n_experts += sp.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, sp.block);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, vocab_out);
      stage_taps = std::max(stage_taps, sp.n_taps);
      for (int i = 0; i < sp.layers; ++i) add_kv(sp.n_kv, sp.head_dim, sp.window);
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      const auto& e = blk.eagle4;
      any = true;
      window_ctx_only = false;
      generic_ctx = true;
      dr.dims.hidden = std::max(dr.dims.hidden, e.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, e.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, e.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, e.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, e.inter);
      dr.dims.n_experts += 1;
      dr.dims.top_k = std::max(dr.dims.top_k, 1);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, e.vocab > 0 ? e.vocab : vocab_out);
      stage_taps = std::max(stage_taps, e.n_taps);
    } else if (blk.kind == FLYX_BLOCK_MTP) {
      window_ctx_only = false;  // its context reads its rows' tokens and hidden states, every row (even a refused one's)
      if (!mtp_weight_parts_refusal(d, b).empty()) continue;
      const flyx_attn_block& a = d.blocks[blk.mtp.attn].attn;
      const flyx_block& f = d.blocks[blk.mtp.mlp];
      any = true;
      generic_ctx = true;
      dr.dims.hidden = std::max(dr.dims.hidden, a.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, a.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, a.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, a.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, f.kind == FLYX_BLOCK_MLP ? f.mlp.inter : f.moe.inter);
      dr.dims.n_experts += 1;
      dr.dims.top_k = std::max(dr.dims.top_k, 1);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, vocab_out);
    } else if (blk.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = blk.kv_shared_mtp;
      any = true;
      window_ctx_only = false;
      generic_ctx = true;
      dr.dims.hidden = std::max(dr.dims.hidden, g.hidden);
      for (int i = 0; i < g.layers; ++i) {
        const auto& a = d.blocks[g.first_layer + 2 * i].attn;
        const auto& f = d.blocks[g.first_layer + 2 * i + 1].mlp;
        dr.dims.n_heads = std::max(dr.dims.n_heads, a.n_heads);
        dr.dims.n_kv = std::max(dr.dims.n_kv, a.n_kv);
        dr.dims.head_dim = std::max(dr.dims.head_dim, a.head_dim);
        dr.dims.inter = std::max(dr.dims.inter, f.inter);
      }
      dr.dims.n_experts += g.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, 1);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, g.vocab > 0 ? g.vocab : vocab_out);
    } else if (blk.kind == FLYX_BLOCK_DSPARK) {
      const auto& sp = blk.dspark;
      any = true;
      window_ctx_only = false;
      dr.dims.hidden = std::max(dr.dims.hidden, sp.hidden);
      dr.dims.n_heads = std::max(dr.dims.n_heads, sp.n_heads);
      dr.dims.n_kv = std::max(dr.dims.n_kv, sp.n_kv);
      dr.dims.head_dim = std::max(dr.dims.head_dim, sp.head_dim);
      dr.dims.inter = std::max(dr.dims.inter, sp.inter);
      dr.dims.n_experts += sp.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, sp.block);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, sp.vocab_out > 0 ? sp.vocab_out : vocab_out);
      dr.dims.loop_rank = std::max(dr.dims.loop_rank, sp.markov_rank);
      for (int i = 0; i < sp.layers; ++i) add_kv(sp.n_kv, sp.head_dim, d.blocks[sp.first_layer + i].dspark_layer.window);
    } else if (blk.kind == FLYX_BLOCK_DV) {
      const auto& v = blk.dv;
      any = true;
      window_ctx_only = false;
      dr.dims.hidden = std::max(dr.dims.hidden, v.hidden);
      dr.dims.n_experts += v.layers;
      dr.dims.top_k = std::max(dr.dims.top_k, v.slots);
      dr.dims.shared_inter = std::max(dr.dims.shared_inter, v.vocab > 0 ? v.vocab : vocab_out);
    }
  }
  if (!any) return false;
  dr.dims.lora_rank = stage_taps;
  dr.dims.sliding_window = window_ctx_only ? window_ctx : 0;
  const flyx_dtype dtype = ws.q8_parts ? FLYX_DT_GGML_Q8_0 : embed_dtype;
  const std::vector<DrafterWeightPart> parts =
      drafter_weight_parts(d, [&d](int w) { return common::packed_weight_bytes(d, w); });
  for (size_t k = 0; k < parts.size(); ++k) {
    WeightBlock w;
    w.name = parts[k].name;
    w.kind = ObjectKind::drafter_weights;
    w.bytes = parts[k].bytes;
    w.dtype = dtype;
    w.part = int(k);
    w.read_by_context = parts[k].read_by_context;
    w.context_reads_target_head = parts[k].context_reads_target_head;
    w.embed_read = parts[k].draft_embed_read;
    w.context_embed_read = parts[k].context_embed_read;
    dr.weights.push_back(std::move(w));
  }
  dr.scratch_fn = [ws, stage_taps, generic_ctx](int rows, bool) -> std::vector<WorkspaceOp> {
    uint64_t b = op_sizing::drafter_context_workspace_bytes(rows, ws, stage_taps);
    if (generic_ctx) b = std::max(b, op_sizing::generic_workspace_bytes(rows, ws, /*prefill=*/true));
    return {{"context", b, {{"context", b}}}};
  };
  *node = std::move(dr);
  return true;
}

}  // namespace flyx::models::drafters
