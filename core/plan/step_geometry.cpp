// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/step_geometry.h"

#include <algorithm>
#include <initializer_list>
#include <unordered_map>
#include <utility>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/target_blocks.h"

namespace flyx::plan {
namespace {

bool opens_layer(int32_t kind) {
  return kind == FLYX_BLOCK_ATTN || kind == FLYX_BLOCK_REL_ATTN || kind == FLYX_BLOCK_GDN;
}

bool is_ffn(int32_t kind) { return kind == FLYX_BLOCK_MLP || kind == FLYX_BLOCK_MOE; }

// Two FLOPs a weight and row: gate, up and down, or RELU2's up and down alone (gate -1).
double mlp_flops_per_row(const flyx_mlp_block& f) {
  return 2.0 * (f.gate >= 0 ? 3.0 : 2.0) * double(f.hidden) * double(f.inter);
}

// Walks the blocks in the order a pass runs them, each adding its weights, work and launches to the visit it belongs
// to: the one its layer's mixer opened (an FFN's own where no mixer came before it).
class Reader {
 public:
  Reader(const flyx_model_desc& d, kv_storage::KvFormat kv_format)
      : d_(d), kv_format_(kv_format), beside_(interfaces::blocks_beside_target_layers(d)) {
    out_.hidden = std::max(d.hidden, 0);
    for (int32_t w = 0; w < d.n_weights; ++w) out_.weight_bytes += uint64_t(bytes({w}));
  }

  ModelStepGeometry read(const std::vector<int32_t>& blocks) {
    for (size_t at = 0; at < blocks.size(); ++at)
      add(blocks[at], at + 1 < blocks.size() ? d_.blocks[blocks[at + 1]].kind : -1);
    for (int i = 0; i < d_.n_blocks; ++i) {
      const auto& b = d_.blocks[i];
      if (b.kind != FLYX_BLOCK_MTP || !b.mtp.expert_layer) continue;
      const int ff = b.mtp.mlp;
      if (ff >= 0 && ff < d_.n_blocks && d_.blocks[ff].kind == FLYX_BLOCK_MOE)
        moe(out_.drafter_moe, d_.blocks[ff].moe);
    }
    return std::move(out_);
  }

 private:
  // Weights as stored, their scales included; none for an index of -1.
  double bytes(std::initializer_list<int> weights) const {
    double sum = 0.0;
    for (const int w : weights) sum += double(interfaces::op_sizing::tensor_bytes(d_, w));
    return sum;
  }
  double mlp_bytes(const flyx_mlp_block& f) const { return bytes({f.gate, f.up, f.down}); }
  double mlp_norm_bytes(const flyx_mlp_block& f) const {
    return bytes({f.norm.w}) + (f.has_post_norm ? bytes({f.post_norm.w}) : 0.0);
  }

  bool in_visit() const { return !out_.visits.empty(); }
  LayerStepGeometry& visit() { return out_.visits.back(); }
  // Physical layers count the distinct blocks that open visits, in first-seen order.
  LayerStepGeometry& open_visit(int block) {
    const int layer = layer_of_.emplace(block, int(layer_of_.size())).first->second;
    LayerStepGeometry& v = out_.visits.emplace_back();
    v.physical_layer = layer;
    v.dense_weight_bytes = std::exchange(read_ahead_bytes_, 0.0);
    v.dense_launches = std::exchange(read_ahead_launches_, 0);
    if (size_t(layer) >= out_.first_visit.size()) out_.first_visit.resize(size_t(layer) + 1, -1);
    if (out_.first_visit[size_t(layer)] < 0) out_.first_visit[size_t(layer)] = int(out_.visits.size()) - 1;
    return v;
  }
  LayerStepGeometry& ffn_visit(int block) { return in_visit() ? visit() : open_visit(block); }

  static void add_dense(LayerStepGeometry& v, double weight_bytes, double flops_per_row, int launches) {
    v.dense_weight_bytes += weight_bytes;
    v.dense_flops_per_row += flops_per_row;
    v.dense_launches += launches;
  }
  void set_attention(LayerStepGeometry& v, int n_heads, const interfaces::KvCache& kv) const {
    v.has_attn = true;
    v.n_heads = n_heads;
    v.n_kv = kv.n_kv;
    v.head_dim = kv.head_dim;
    v.sliding_window = kv.window;
    v.kv_bytes_per_token = double(kv.row_bytes(kv_format_));
  }

  void add(int block, int32_t next_kind) {
    const flyx_block& b = d_.blocks[block];
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: return embed(b.embed);
      case FLYX_BLOCK_HEAD: return head(b.head);
      case FLYX_BLOCK_HC: return residual(b.hc, next_kind);
      case FLYX_BLOCK_ATTN: return attention(open_visit(block), b.attn);
      case FLYX_BLOCK_REL_ATTN: return rel_attention(open_visit(block), b.rel_attn);
      case FLYX_BLOCK_GDN: return gdn(open_visit(block), b.gdn);
      case FLYX_BLOCK_MLP: return mlp(ffn_visit(block), b.mlp, !beside_[size_t(block)]);
      case FLYX_BLOCK_MOE: return moe(ffn_visit(block), b.moe);
      default:
        if (in_visit()) visit().dense_launches += 1;  // PLE, a drafter's nodes, ...: a launch of the visit they are in
    }
  }

  void embed(const flyx_embed_block& e) {
    out_.embed_bytes += bytes({e.table}) + (e.has_norm ? bytes({e.norm.w}) : 0.0);
    if (e.hidden > 0) out_.hidden = e.hidden;
  }

  void head(const flyx_head_block& h) {
    out_.head_hidden = h.hidden > 0 ? h.hidden : out_.hidden;
    out_.head_vocab_out = h.vocab_out > 0 ? h.vocab_out : h.vocab;
    out_.head_bytes += bytes({h.w, h.norm.w});
  }

  void residual(const flyx_hc_block& h, int32_t next_kind) {
    if (h.phase != FLYX_HC_READ && h.phase != FLYX_HC_WRITE) {
      if (in_visit()) visit().dense_launches += 1;  // EXPAND, MIX, SCATTER, COLLAPSE: an auxiliary block's launch
      return;
    }
    // A static wide residual's READ (its norm, and its side read where it has one) and WRITE: weights of the weight
    // layer of the body the READ comes right before or the WRITE right after; the head's READ the head's.
    const bool reads = h.phase == FLYX_HC_READ;
    const double w = !reads       ? bytes({h.weights, h.retain})
                     : h.has_side ? bytes({h.weights, h.norm.w, h.side_weights, h.side_norm.w})
                                  : bytes({h.weights, h.norm.w});
    if (reads && next_kind == FLYX_BLOCK_HEAD) {
      out_.head_bytes += w;
    } else if (reads && (opens_layer(next_kind) || (is_ffn(next_kind) && !in_visit()))) {
      read_ahead_bytes_ += w;  // the visit its body opens takes them
      read_ahead_launches_ += 1;
    } else if (in_visit()) {
      add_dense(visit(), w, 0.0, 1);
    }
  }

  void attention(LayerStepGeometry& v, const flyx_attn_block& a) {
    const bool own_gate = a.gate == FLYX_GATE_SEPARATE;  // the gate's a weight of its own (q's holds none)
    const double q_dim = double(a.n_heads) * double(a.head_dim), kv_dim = double(a.n_kv) * double(a.head_dim);
    add_dense(v,
              bytes({a.q, a.k, a.v, a.o, a.norm.w, a.q_norm.w, a.k_norm.w}) +
                  (a.has_post_norm ? bytes({a.post_norm.w}) : 0.0) + (own_gate ? bytes({a.gate_w}) : 0.0),
              2.0 * double(a.hidden) * ((own_gate ? 3.0 : 2.0) * q_dim + 2.0 * kv_dim), 4);
    set_attention(v, a.n_heads, interfaces::KvCache::of_attention(a.n_kv, a.head_dim, a.window));
    if (!a.has_indexer) return;
    v.native_indexer = interfaces::KvIndexerSpec::grouped_indexer_of_budget(a.group_size, a.token_budget);
    if (a.index_mode == FLYX_INDEX_DSA)  // the lightning indexer's: its query input's LayerNorm, index_q, index_w and
                                         // the key write
      add_dense(v,
                bytes({a.index_q, a.index_k, a.index_w, a.index_q_in.w, a.index_q_in.b, a.index_k_out.w,
                       a.index_k_out.b}),
                2.0 * double(a.hidden) * (double(a.index_heads + 1) * double(a.index_dim) + double(a.index_heads)), 4);
  }

  void rel_attention(LayerStepGeometry& v, const flyx_rel_attn_block& a) {
    const double q_dim = double(a.n_heads) * double(a.head_dim), kv_dim = double(a.n_kv) * double(a.head_dim);
    add_dense(v,
              bytes({a.q, a.k, a.v, a.o, a.gate, a.rel, a.q_norm_in.w, a.k_norm_in.w, a.v_norm_in.w, a.k_conv,
                     a.v_conv, a.post_conv, a.k_conv_proj, a.v_conv_proj}),
              2.0 * double(a.hidden) *
                  ((a.gate >= 0 ? 3.0 : 2.0) * q_dim + 2.0 * kv_dim + double(a.n_heads) * double(a.d_rel)),
              5);
    set_attention(v, a.n_heads, {.n_kv = a.n_kv, .head_dim = a.head_dim, .window = a.window});
  }

  void gdn(LayerStepGeometry& v, const flyx_gdn_block& g) {
    // The conv's channels, nk dk + u (nk dk + nv dv) at u delta steps a token (the gated delta product's).
    const double channels = double(flyx_gdn_channels(&g));
    // The fused round takes one update a token, the norm before the gate and one norm weight for every head.  Any other
    // block is counted with its convolution, gates, recurrence and gated norm launched apart, as a gated delta
    // product's rounds of more than a few rows are; its smaller rounds launch fewer.
    const bool fused = g.updates <= 1 && !g.gate_first && !g.out_norm_heads;
    add_dense(v,
              (g.qkv >= 0 ? bytes({g.qkv}) : bytes({g.q, g.k, g.v})) +  // projected together, or apart
                  bytes({g.z, g.out, g.a, g.b, g.conv_w, g.norm.w, g.out_norm.w}),
              2.0 * double(g.hidden) * (channels + 2.0 * double(g.nv * g.dv)), fused ? 4 : 7);
  }

  void mlp(LayerStepGeometry& v, const flyx_mlp_block& f, bool layers_own) {
    add_dense(v, mlp_bytes(f) + mlp_norm_bytes(f), mlp_flops_per_row(f), 3);
    if (!layers_own || v.mlp_flops_per_row > 0.0) return;
    v.mlp_hidden = f.hidden;
    v.mlp_bytes = mlp_bytes(f);
    v.mlp_flops_per_row = mlp_flops_per_row(f);
  }

  void moe(LayerStepGeometry& v, const flyx_moe_block& f) {
    // Latent experts read and write their latent width, and are RELU2's: up and down, two products a route.
    const bool latent = f.latent > 0, shared = f.has_shared && f.shared_inter > 0;
    v.has_moe = true;
    v.moe_hidden = latent ? f.latent : f.hidden;
    v.moe_inter = f.inter;
    v.moe_n_experts = std::max(f.n_experts, 1);
    v.moe_top_k = std::max(f.top_k, 1);
    v.moe_total_weight_bytes = double(interfaces::op_sizing::expert_bank_bytes(d_, f));
    v.moe_flops_per_route = 2.0 * (latent ? 2.0 : 3.0) * double(v.moe_hidden) * double(f.inter);
    add_every_row(v, bytes({f.router, f.norm.w}), 2.0 * double(f.hidden) * double(v.moe_n_experts), 4);
    if (shared)
      add_every_row(v, bytes({f.shared_gate, f.shared_up, f.shared_down}),
                    6.0 * double(f.hidden) * double(f.shared_inter), 0);
    if (!latent) return;
    // Every row's latent_down and latent_up (latent_norm between them), beside the router; and the MLP beside the
    // latent experts, which the MoE block runs (no node of its own).
    add_every_row(v, bytes({f.latent_down, f.latent_up, f.latent_norm.w}), 4.0 * double(f.hidden) * double(f.latent),
                  3);
    if (f.has_mlp && f.mlp >= 0 && f.mlp < d_.n_blocks && d_.blocks[f.mlp].kind == FLYX_BLOCK_MLP) {
      const flyx_mlp_block& m = d_.blocks[f.mlp].mlp;
      add_every_row(v, mlp_bytes(m) + mlp_norm_bytes(m), mlp_flops_per_row(m), 3);
    }
  }
  // What an MoE block runs on every row, whatever it routes.
  static void add_every_row(LayerStepGeometry& v, double weight_bytes, double flops_per_row, int launches) {
    v.moe_router_and_shared_bytes += weight_bytes;
    v.moe_router_and_shared_flops_per_row += flops_per_row;
    v.dense_launches += launches;
  }

  const flyx_model_desc& d_;
  const kv_storage::KvFormat kv_format_;
  const std::vector<char> beside_;  // by block: no layer of the target's
  std::unordered_map<int, int> layer_of_;  // by the block that opens it
  // A wide residual's READ runs right before its body: the visit the body opens takes its weights and launch.
  double read_ahead_bytes_ = 0.0;
  int read_ahead_launches_ = 0;
  ModelStepGeometry out_;
};

}  // namespace

ModelStepGeometry step_geometry(const flyx_model_desc& d, std::span<const flyx_node> program,
                                kv_storage::KvFormat kv_format) {
  std::vector<int32_t> blocks;
  for (const flyx_node& n : program)
    if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) blocks.push_back(n.block);
  if (program.empty())
    for (int32_t i = 0; i < d.n_blocks; ++i) blocks.push_back(i);
  return Reader(d, kv_format).read(blocks);
}

}  // namespace flyx::plan
