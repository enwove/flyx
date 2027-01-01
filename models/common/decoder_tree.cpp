// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/decoder_tree.h"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/op_sizing.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::common {
namespace {

using namespace interfaces;
namespace as = interfaces::adapter_sizing;

using sizing::align256;

uint64_t numel(const flyx_tensor_view* t) {
  if (!t) return 0;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i]);
  return n;
}

// Whether an attention block's indexer is DeepSeek's lightning indexer (FLYX_INDEX_DSA: NemoChonk's).
bool has_dsa_indexer(const flyx_attn_block& a) { return a.has_indexer && a.index_mode == FLYX_INDEX_DSA; }

// A block's node: its weights as packed, and its adapters as the backend carves them (adapter_sizing: the padded
// rank, zeros for the block's unadapted linears), which stay with the block's layer: the carve pins the block, and the
// opening keeps such a layer on the device (exec::adapter_resident_floor).
uint64_t node_bytes(const flyx_model_desc& d, std::initializer_list<int> weights, int block) {
  uint64_t b = 0;
  for (int wi : weights) b += packed_weight_bytes(d, wi);
  return b + as::block_bytes(d, block);
}

// MLP block `block`'s node bytes: its linears, its norm and, where it has them, the norm after it, the layer's
// scalar and its per-layer input stage (the gate, the projection and the norm after it).
uint64_t mlp_bytes(const flyx_model_desc& d, const flyx_mlp_block& f, int block) {
  return node_bytes(d,
                    {f.norm.w, f.gate, f.up, f.down, f.has_post_norm ? f.post_norm.w : -1,
                     f.has_out_scale ? f.out_scale : -1, f.has_per_layer ? f.per_layer_gate : -1,
                     f.has_per_layer ? f.per_layer_proj : -1, f.has_per_layer ? f.per_layer_norm.w : -1},
                    block);
}

// The weights of the blocks around a layer's mixer and FFN, or before the head (`at`), as packed: a wide residual's, by
// its phase (a field another phase uses is 0 there, which names a weight), and an n-gram memory's but its table, which
// the backend keeps apart.
uint64_t beside_bytes(const flyx_model_desc& d, int block, const std::string& at) {
  if (d.blocks[block].kind == FLYX_BLOCK_PLE) {
    const flyx_ple_block& p = d.blocks[block].ple;
    return node_bytes(d, {p.key, p.value, p.conv_w, p.norm_key.w, p.norm_query.w, p.norm_conv.w}, -1);
  }
  if (d.blocks[block].kind != FLYX_BLOCK_HC)
    throw std::invalid_argument("decoder tree: " + at + " runs block " + std::to_string(block) + " of kind " +
                                std::to_string(d.blocks[block].kind) + ", which this tree does not size");
  const flyx_hc_block& h = d.blocks[block].hc;
  switch (h.phase) {
    case FLYX_HC_READ:
      return node_bytes(
          d, {h.weights, h.norm.w, h.has_side ? h.side_weights : -1, h.has_side ? h.side_norm.w : -1}, -1);
    case FLYX_HC_WRITE: return node_bytes(d, {h.weights, h.retain}, -1);
    default: return node_bytes(d, {h.down, h.up, h.inject, h.norm.w}, -1);
  }
}

}  // namespace

uint64_t norm_vector_bytes(const flyx_tensor_view* t) {
  return align256(std::max<uint64_t>(t ? t->nbytes : 0, numel(t) * sizeof(float)));
}

uint64_t packed_weight_bytes(const flyx_model_desc& d, int wi) {
  if (wi < 0 || wi >= d.n_weights) return 0;
  const flyx_weight& w = d.weights[wi];
  uint64_t b = 0;
  if (w.t) {
    uint64_t payload = w.t->nbytes;
    if (w.t->ndim == 1 && w.t->shape[0] > 0) payload = std::max<uint64_t>(payload, numel(w.t) * sizeof(float));
    b += align256(payload);
  }
  if (w.scale) b += align256(w.scale->nbytes);
  if (w.scale2) b += align256(w.scale2->nbytes);
  if (b > 0) b += 2 * op_sizing::kBufferAlignBytes;
  return b;
}

interfaces::LayerBlocks mixer_and_ffn(const flyx_model_desc& d, std::span<const int> layer) {
  interfaces::LayerBlocks out;
  const auto take = [](int32_t* part, int block) {
    if (*part >= 0) throw std::invalid_argument("decoder tree: a layer of two mixers or two FFNs");
    *part = block;
  };
  for (const int b : layer) {
    if (b < 0 || b >= d.n_blocks) throw std::invalid_argument("decoder tree: a layer's block outside the description");
    const int kind = d.blocks[b].kind;
    if (kind == FLYX_BLOCK_ATTN || kind == FLYX_BLOCK_GDN) take(&out.mixer, b);
    if (kind == FLYX_BLOCK_MLP || kind == FLYX_BLOCK_MOE) take(&out.ffn, b);
  }
  if (out.mixer < 0) throw std::invalid_argument("decoder tree: a layer without a mixer (attention or GDN)");
  return out;
}

ModuleNode build_decoder_tree(const flyx_model_desc& d, const DecoderTreeSpec& spec) {
  const int embed = spec.pass.embed_block, head = spec.pass.head_block;
  const bool has_embed = embed >= 0 && embed < d.n_blocks, has_head = head >= 0 && head < d.n_blocks;
  const int vocab_pad = has_embed ? d.blocks[embed].embed.vocab : d.vocab;
  const int vocab_out = has_head ? d.blocks[head].head.vocab_out : d.vocab;
  uint64_t head_norm_bytes = 0;
  if (has_head && d.blocks[head].head.norm.w >= 0) {
    head_norm_bytes = norm_vector_bytes(d.weights[d.blocks[head].head.norm.w].t);
  }

  ModelTreeBuilder tb;
  ModuleNode root = tb.make_node(spec.name, ModuleKind::model);
  root.dims.hidden = d.hidden;
  root.children.push_back(tb.make_embed(d.hidden, vocab_pad, align256(spec.pass.embed_bytes)));

  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  std::map<int, int> kv_layer;  // a K/V state -> the layer whose attention holds it
  for (size_t i = 0; i < spec.layers.size(); ++i) {
    const int p = int(i);
    const std::string lp = "L" + std::to_string(p);
    const auto [mixer, ffn] = mixer_and_ffn(d, spec.layers[i]);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);

    // The blocks around the layer's mixer and FFN, stated with its mixer: a layer's dense weights are one object, as
    // the backends pack a layer's blocks.
    uint64_t beside = 0;
    for (const int b : spec.layers[i])
      if (b != mixer && b != ffn) beside += beside_bytes(d, b, "layer " + lp);
    const auto add_beside = [&](ModuleNode& node) {
      if (beside > 0) ModelTreeBuilder::add_dense_weights(node, lp + " dense beside", beside);
    };

    const flyx_block& mb = d.blocks[mixer];
    if (mb.kind == FLYX_BLOCK_GDN) {
      const auto& g = mb.gdn;
      ModuleNode gn = tb.make_node(lp + ".gdn", ModuleKind::gdn, p);
      const bool split = g.qkv < 0;  // q, k and v apart (read only then)
      ModelTreeBuilder::add_dense_weights(gn, lp + " gdn dense",
                        node_bytes(d, {g.norm.w, g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias,
                                       g.out_norm.w, g.rule == FLYX_GDN_RULE_SSM ? g.conv_b : -1,
                                       g.rule == FLYX_GDN_RULE_SSM ? g.D : -1, split ? g.q : -1, split ? g.k : -1,
                                       split ? g.v : -1},
                                   mixer));
      add_beside(gn);
      layer.children.push_back(std::move(gn));
    } else {
      const auto& a = mb.attn;
      const bool dsa = has_dsa_indexer(a), qsa = a.has_indexer && !dsa;
      ModuleNode an = tb.make_node(lp + ".attn", ModuleKind::attention, p);
      if (a.has_indexer) {  // the layer's token_budget in whole groups: QSA's of group_size tokens, DSA's of one
        an.dims.qsa_group = dsa ? 1 : a.group_size;
        an.dims.qsa_keep = KvIndexerSpec::grouped_indexer_of_budget(an.dims.qsa_group, a.token_budget).keep_blocks;
      }
      ModelTreeBuilder::add_dense_weights(an, lp + " attn dense",
                        node_bytes(d, {a.norm.w, a.q, a.k, a.v, a.o, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b, a.o_b,
                                       a.sinks, a.has_post_norm ? a.post_norm.w : -1,
                                       a.gate == FLYX_GATE_SEPARATE ? a.gate_w : -1,
                                       a.has_indexer ? a.index_q : -1, a.has_indexer ? a.index_k : -1,
                                       qsa ? a.index_q_norm.w : -1, qsa ? a.index_k_norm.w : -1, dsa ? a.index_w : -1,
                                       dsa ? a.index_q_in.w : -1, dsa ? a.index_q_in.b : -1,
                                       dsa ? a.index_k_out.w : -1, dsa ? a.index_k_out.b : -1},
                                   mixer));
      add_beside(an);
      const KvCache kv = KvCache::of_attention(a.n_kv, a.head_dim, a.window);
      if (a.kv_shared) {
        // A layer reading another's K/V (Gemma 4's E2B and E4B: q and o alone) holds no cache: its steps read the
        // planes of the layer that writes that state.
        const auto src = kv_layer.find(a.kv);
        if (src == kv_layer.end())
          throw std::invalid_argument("decoder tree: layer " + lp + "'s attention reads a K/V no layer before it holds");
        ModelTreeBuilder::add_kv_source(an, kv, src->second);
      } else {
        // A global layer's paged low-bit copy, where the model's sessions read it (DecoderTreeSpec::paged_copy).
        ModelTreeBuilder::add_kv_states(an, kv, /*attach_rebuildable_draft_2bit=*/spec.paged_copy && a.window == 0);
        // A session states its caches' homes in the description's order of K/V states, a manifest its visits' caches in
        // the order they run (UnfoldedVisit::kv_cache): one order.
        if (a.kv >= 0 && !kv_layer.empty() && a.kv <= kv_layer.rbegin()->first)
          throw std::invalid_argument("decoder tree: layer " + lp + "'s K/V state " + std::to_string(a.kv) +
                                      " is listed before an earlier layer's");
        kv_layer[a.kv] = p;
      }
      layer.children.push_back(std::move(an));
    }

    if (ffn < 0) {  // a mixer alone (Nemotron-H's before an attention, NemoChonk's M blocks)
      body.children.push_back(std::move(layer));
      continue;
    }
    const flyx_block& fb = d.blocks[ffn];
    if (fb.kind == FLYX_BLOCK_MLP) {
      const auto& f = fb.mlp;
      ModuleNode mn = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
      ModelTreeBuilder::add_dense_weights(mn, lp + " mlp dense", mlp_bytes(d, f, ffn));
      layer.children.push_back(std::move(mn));
    } else {
      const auto& e = fb.moe;
      // A routed layer (gpt-oss's), or one with a dense MLP beside its experts and norms around both, the router's
      // own norm and input scale and a scale per expert (Gemma 4's 26B-A4B): those are dense weights of the layer.
      // The parts of a looped or convolved one (Inkling-2's) are weights this tree does not size; such models build
      // their own.
      if (e.loop_rank > 0 || e.post_conv >= 0 || e.res_query >= 0 || e.sconv >= 0)
        throw std::invalid_argument("decoder tree: layer " + lp + "'s routed experts have parts it does not size");
      const flyx_mlp_block* beside = nullptr;
      if (e.has_mlp) {
        if (e.mlp < 0 || e.mlp >= d.n_blocks || d.blocks[e.mlp].kind != FLYX_BLOCK_MLP ||
            d.blocks[e.mlp].mlp.has_per_layer)
          throw std::invalid_argument("decoder tree: layer " + lp + "'s MLP beside its experts is not a plain MLP");
        beside = &d.blocks[e.mlp].mlp;
      }
      ModuleNode mn = tb.make_node(lp + ".moe", ModuleKind::moe, p);
      mn.dims.n_experts = e.n_experts;
      mn.dims.top_k = e.top_k;
      // The layer's own weights: norms, router, the experts' biases and scales, latent experts' projections, the shared
      // expert and the MLP beside; then the experts', which the backend packs expert by expert and reports exactly
      // (ABI 109) where its layout is larger.
      uint64_t own = node_bytes(d, {e.norm.w, e.router, e.router_bias, e.router_logit_b, e.gate_b, e.up_b, e.down_b},
                                ffn);
      if (e.has_shared) own += node_bytes(d, {e.shared_gate, e.shared_up, e.shared_down, e.shared_router}, -1);
      own += node_bytes(d,
                        {e.has_router_norm ? e.router_norm.w : -1, e.has_router_norm ? e.router_in : -1,
                         e.has_expert_scale ? e.expert_scale : -1, e.has_post_norm ? e.post_norm.w : -1,
                         e.has_out_norm ? e.out_norm.w : -1, e.has_out_norm ? e.out_scale : -1},
                        -1);
      if (e.latent > 0) own += node_bytes(d, {e.latent_down, e.latent_up, e.latent_norm.w}, -1);
      if (beside) own += mlp_bytes(d, *beside, e.mlp);
      ModelTreeBuilder::add_dense_weights(mn, lp + " moe dense", own);
      tb.add_packed_experts(mn, p, lp, d, e);
      layer.children.push_back(std::move(mn));
    }

    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));

  ModuleNode drafter;
  if (drafters::paged_drafter_node(d, tb, &drafter)) {
    ModelTreeBuilder::add_feature_taps(drafter, d.hidden, spec.taps);
    root.children.push_back(std::move(drafter));
  }

  // The head holds the output norm and its own matrix (ABI 109 reports the exact packed bytes from the head block);
  // a tied head holds the norm alone and reads the embedding's table where it lives (the binder points it at the
  // embed object's slab), so the table is one object whose placement counts the head's every-row read.  The head's
  // own adapter is carved and pinned with it, and the blocks the head's step runs first join it.
  const bool tied = has_head && spec.pass.tied;
  const uint64_t head_adapter_bytes = has_head ? as::block_bytes(d, head) : 0;
  uint64_t head_extra_bytes = 0;
  for (const int b : spec.head_extras) head_extra_bytes += beside_bytes(d, b, "the head's step");
  root.children.push_back(tb.make_head(d.hidden, vocab_out,
                                       (tied ? 0 : align256(spec.pass.head_bytes)) + head_norm_bytes +
                                           head_adapter_bytes + head_extra_bytes,
                                       tied));
  return root;
}

const ModuleNode* DecoderTree::tree(const flyx_model_desc& d, const DecoderTreeSpec& spec) const {
  std::call_once(once_, [&] { tree_ = build_decoder_tree(d, spec); });
  return &tree_;
}

GeneratedManifest DecoderTree::manifest(const flyx_model_desc& d, const DecoderTreeSpec& spec,
                                        const ManifestRequest& request, const ManifestGenOptions& opts) const {
  // The load's unbound weight view (target_weights_only) states no K/V: it is taken before any session.
  if (spec.require_kv_geometry && !request.kv_geometry && !opts.target_weights_only) {
    GeneratedManifest refused;
    refused.manifest.refusal =
        "no session K/V geometry (ManifestRequest::kv_geometry): each cache's slots are the bound session's";
    return refused;
  }
  ManifestGenOptions o = opts;
  o.drafter_context_before_head = !spec.contexts_after_head;
  return generate_tree_manifest(*tree(d, spec), request, o, /*hooks=*/nullptr);
}

}  // namespace flyx::models::common
