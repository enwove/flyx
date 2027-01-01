// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a model description must hold for a backend to run it: abi_checks.h's rules, and of each kind of block the parts
// that exclude or need one another and the blocks and states it names.  Both backends check it at open, before
// anything else reads the description, and refuse it in the same words; what the kernels of one do not take is that
// backend's own to refuse.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/common/abi_checks.h"
#include "core/interfaces/adapter_sizing.h"
#include "flyx/backend_abi.h"
#include "ops/rope/ref.h"

namespace flyx::backends {

class DescriptionRules {
 public:
  explicit DescriptionRules(const flyx_model_desc& d) : d_(d) {}

  // The first rule block i breaks, null where it keeps them.
  const char* broken(int i) const {
    const char* const why = parts(i);
    return why ? why : adapters(d_.blocks[i]);
  }

 private:
  const char* parts(int i) const {
    const flyx_block& b = d_.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: return attention(b.attn);
      case FLYX_BLOCK_MLP: return mlp(b.mlp);
      case FLYX_BLOCK_MOE: return moe(i);
      case FLYX_BLOCK_GDN: return gdn(b.gdn);
      case FLYX_BLOCK_MTP: return mtp(b.mtp);
      case FLYX_BLOCK_KV_SHARED_MTP: return kv_shared_mtp(b.kv_shared_mtp);
      case FLYX_BLOCK_EAGLE4: return eagle4(b.eagle4);
      case FLYX_BLOCK_PER_LAYER_INPUT: return b.per_layer_input.norm.w < 0 ? "its norm without a weight" : nullptr;
      default: return nullptr;
    }
  }

  const flyx_block* block(int i, int kind) const {
    return i >= 0 && i < d_.n_blocks && d_.blocks[i].kind == kind ? &d_.blocks[i] : nullptr;
  }
  const flyx_state* state(int i, int kind) const {
    return i >= 0 && i < d_.n_states && d_.states[i].kind == kind ? &d_.states[i] : nullptr;
  }
  bool ring_of(int i, int width) const {
    const flyx_state* ring = state(i, FLYX_STATE_RING);
    return ring && ring->width == width;
  }
  template <class Block>
  static bool adapted(const Block& b) {
    return interfaces::adapter_sizing::linears(b).adapted();
  }

  const flyx_tensor_view* tensor(int w) const { return w >= 0 && w < d_.n_weights ? d_.weights[w].t : nullptr; }

  // A block's adapters, each of its linear's widths: all dense or all packed.
  const char* adapters(const flyx_block& b) const {
    const interfaces::adapter_sizing::BlockLinears x = interfaces::adapter_sizing::linears(b);
    bool dense = false, packed = false;
    for (int i = 0; i < x.n; ++i) {
      const flyx_lora& l = x.lora[i];
      if (l.rank < 0 || l.rank8 < 0) return "an adapter of a negative rank";
      if (l.rank == 0 && l.rank8 > 0)
        return "an adapter's rank8 without a, b and rank (8-bit directions alone go there)";
      if (l.rank == 0) continue;
      if (!std::isfinite(l.scale)) return "an adapter's scale is not finite";
      if (!tensor(l.a) || !tensor(l.b)) return "an adapter without its weights";
      const bool is_packed = flyx_dtype_is_lora_packed(tensor(l.a)->dtype);
      (is_packed ? packed : dense) = true;
      const int experts = b.kind == FLYX_BLOCK_MOE ? b.moe.n_experts : 0;
      const char* const why = is_packed ? packed_adapter(l, x.in[i], x.out[i], experts)
                                        : dense_adapter(l, x.in[i], x.out[i], experts, i + 1 == x.n);
      if (why) return why;
    }
    return dense && packed ? "dense adapters beside packed ones" : nullptr;
  }

  // a [rank, in] and b [out, rank].  Of a stack of experts, which share what lies on the hidden rows' side, gate's and
  // up's b and down's a (the last linear's) are one an expert.
  const char* dense_adapter(const flyx_lora& l, int64_t in, int64_t out, int64_t experts, bool last) const {
    const auto is = [&](int w, std::initializer_list<int64_t> dims) {
      const flyx_tensor_view& t = *tensor(w);
      return (t.dtype == FLYX_DT_BF16 || t.dtype == FLYX_DT_F16 || t.dtype == FLYX_DT_F32) &&
             t.ndim == int(dims.size()) && std::equal(dims.begin(), dims.end(), t.shape);
    };
    const int64_t rank = l.rank;
    if (l.rank8 > 0) return "an adapter's rank8 beside dense weights";
    if (!experts)
      return is(l.a, {rank, in}) && is(l.b, {out, rank})
                 ? nullptr
                 : "an adapter that is not bf16, f16 or f32 [rank, in] and [out, rank] of its linear";
    if (!last)
      return is(l.a, {rank, in}) && is(l.b, {experts, out, rank})
                 ? nullptr
                 : "an expert stack's adapter that is not bf16, f16 or f32 [rank, in] and [experts, out, rank]";
    return is(l.a, {experts, rank, in}) && is(l.b, {out, rank})
               ? nullptr
               : "an expert stack's adapter that is not bf16, f16 or f32 [experts, rank, in] and [out, rank]";
  }

  // a [rank, in] and b [rank, out] of one type; beside 4-bit directions, 8-bit ones of their own (a8, b8, rank8).
  const char* packed_adapter(const flyx_lora& l, int in, int out, int experts) const {
    const auto is = [&](int w, int32_t dtype, int rank, int cols) {
      const flyx_tensor_view* t = tensor(w);
      return t && t->dtype == dtype && t->ndim == 2 && t->shape[0] == rank && t->shape[1] == cols &&
             t->nbytes == uint64_t(rank) * uint64_t(flyx_lora_packed_row_bytes(dtype, cols));
    };
    const int32_t dtype = tensor(l.a)->dtype;
    if (experts) return "a packed adapter on a stack of experts";
    if (!is(l.a, dtype, l.rank, in) || !is(l.b, dtype, l.rank, out))
      return "a packed adapter that is not [rank, in] and [rank, out] of its linear, of one type";
    if (l.rank8 == 0) return nullptr;
    if (dtype != FLYX_DT_LORA_Q4_64) return "an adapter's rank8 beside 8-bit directions in a, b and rank";
    return is(l.a8, FLYX_DT_LORA_Q8_64, l.rank8, in) && is(l.b8, FLYX_DT_LORA_Q8_64, l.rank8, out)
               ? nullptr
               : "an adapter's 8-bit directions that are not [rank8, in] and [rank8, out] of its linear";
  }

  static const char* attention(const flyx_attn_block& b) {
    if (const char* why = abi_checks::index_mode_rule(b)) return why;
    if (const char* why = rotary(b)) return why;
    const bool separate = b.gate == FLYX_GATE_SEPARATE, biased = b.q_b >= 0 || b.k_b >= 0 || b.v_b >= 0;
    if (!separate && (b.gate_lora.rank || b.gate_lora.rank8)) return "gate_lora requires FLYX_GATE_SEPARATE";
    if (separate && b.gate_w < 0) return "a separate output gate without its weight";
    if (b.gate != FLYX_GATE_NONE && !separate && abi_checks::has_adapters(&b.lora[FLYX_LIN_Q], 1) &&
        b.lora_gate != FLYX_GATE_AFTER_Q && b.lora_gate != FLYX_GATE_PER_HEAD)
      return "an adapter on a gated attention's q whose gate rows' layout it does not say";
    if (b.v_norm && (b.k_norm.w < 0 || b.k_norm.eps <= 0)) return "a weightless v norm without k's norm (its eps)";
    if (b.v_from_k && (b.v >= 0 || b.v_b >= 0 || abi_checks::has_adapters(&b.lora[FLYX_LIN_V], 1) ||
                       abi_checks::has_adapters(&b.lora[FLYX_LIN_K], 1)))
      return "v from k's projection beside a v weight, bias or adapter, or an adapter on k";
    if (b.kv_shared && (b.k >= 0 || b.v >= 0 || b.k_norm.w >= 0 || b.v_norm || b.v_from_k || biased || b.sinks >= 0 ||
                        b.gate != FLYX_GATE_NONE || adapted(b)))
      return "another block's K/V beside a k or v of its own, biases, an output gate, sinks or adapters";
    if (b.body_only && b.has_post_norm) return "an attention body (body_only) with a norm after o";
    return nullptr;
  }

  // Only the plain rotary takes YaRN or 3D sections; the others turn an even number of the head's dims.
  static const char* rotary(const flyx_attn_block& b) {
    const auto positive = [](double x) { return std::isfinite(x) && x > 0.0; };
    const flyx_rope_yarn& y = b.yarn;
    const bool yarn = ops::rope_yarn_active(y);
    if (yarn && (!std::isfinite(y.factor) || y.orig_ctx <= 0 || !positive(y.beta_fast) || !positive(y.beta_slow) ||
                 !positive(y.attn_factor) || (y.ext_factor != 0.0 && !positive(y.ext_factor))))
      return "invalid YaRN rotary scaling parameters";
    if (b.rope_kind == FLYX_ROPE_PLAIN) return nullptr;
    const bool interleaved = b.rope_kind == FLYX_ROPE_INTERLEAVED;
    if (!interleaved && b.rope_kind != FLYX_ROPE_PROPORTIONAL) return "an unknown rotary kind";
    const int turned = interleaved && b.rot_dim == 0 ? b.head_dim : b.rot_dim;
    if (turned <= 0 || turned > b.head_dim || turned % 2 || abi_checks::has_mrope(b) || yarn)
      return "proportional or interleaved rotary over dims other than an even number of the head's, with 3D sections "
             "or with YaRN";
    if (interleaved && (b.v_from_k || b.has_indexer))
      return "interleaved rotary beside v from k's projection or an indexer";
    return nullptr;
  }

  const char* mlp(const flyx_mlp_block& b) const {
    if (const char* why = abi_checks::relu2_mlp_rule(b)) return why;
    const bool swiglu = b.act == FLYX_MOE_SWIGLU, relu2 = b.act == FLYX_MOE_RELU2;
    // (an MoE block holds the parameters of the others)
    if (!swiglu && !relu2 && b.act != FLYX_MOE_GELU_TANH) return "an activation not SwiGLU, GELU (tanh) or RELU2";
    if ((b.has_out_scale || b.has_per_layer) && !b.has_post_norm)
      return "a layer scalar or per-layer stage without its norm after down";
    // What comes after down adds to the residual, which a body does not write.
    if (b.body_only && (b.has_post_norm || (!swiglu && !relu2)))
      return "an MLP body (body_only) of another activation, a post-norm or an out scale";
    if (adapted(b) && (!swiglu || b.body_only || b.has_out_scale || b.has_per_layer))
      return "adapters on an MLP block of another activation, an out scale, a per-layer stage or a body";
    if (b.has_per_layer) {
      const flyx_block* q = block(b.per_layer_input, FLYX_BLOCK_PER_LAYER_INPUT);
      if (!q || q->per_layer_input.hidden != b.hidden || b.per_layer_index < 0 ||
          b.per_layer_index >= q->per_layer_input.layers)
        return "a per-layer stage without a per-layer input block's slice of its width";
    }
    return nullptr;
  }

  const char* moe(int i) const {
    const flyx_moe_block& b = d_.blocks[i].moe;
    if (const char* why = abi_checks::moe_experts_rule(d_, i)) return why;
    const bool act = b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH || b.act == FLYX_MOE_RELU2 ||
                     (b.act == FLYX_MOE_SITU && b.situ_beta > 0.f) ||
                     (b.act == FLYX_MOE_SWIGLU_OAI && b.act_limit > 0.f);
    if (!act) return "an activation out of range, or without its parameter";
    if ((b.gate_up >= 0) == (b.gate >= 0) || (b.gate >= 0) != (b.up >= 0))
      return "its gate and up neither fused nor apart, or both";
    if (b.has_router_norm && b.router_norm.w < 0 && b.router_norm.offset != 0.0)
      return "a weightless router norm with an offset";
    if (b.has_mlp) {  // latent experts' comes with or without its norm after down
      const flyx_block* f = block(b.mlp, FLYX_BLOCK_MLP);
      if (!f || f->mlp.hidden != b.hidden || (!f->mlp.has_post_norm && b.latent <= 0) || f->mlp.has_out_scale ||
          f->mlp.has_per_layer || adapted(f->mlp))
        return "the MLP beside its experts: not an MLP block of its width with its norm after down, or one with a "
               "layer scalar, a per-layer stage or adapters";
    }
    return nullptr;
  }

  const char* gdn(const flyx_gdn_block& b) const {
    if (b.rule != FLYX_GDN_RULE_DELTA && b.rule != FLYX_GDN_RULE_SSM) return "a rule out of range";
    const flyx_state* s = state(b.state, FLYX_STATE_GDN);
    if (!s || s->gdn_rule != b.rule || s->nk != b.nk || s->nv != b.nv || s->dk != b.dk || s->dv != b.dv ||
        s->head_order != b.head_order)
      return "no state of its rule, shape and head order";
    if (b.lora_head_order != FLYX_GDN_HEADS_GROUPED && b.lora_head_order != FLYX_GDN_HEADS_TILED)
      return "adapters in an unknown head order";
    if (b.rule == FLYX_GDN_RULE_SSM &&
        (b.qkv < 0 || b.z < 0 || b.b < 0 || b.a >= 0 || b.D < 0 || b.out_norm.w < 0 || b.out_norm.offset != 0.0 ||
         b.head_order != FLYX_GDN_HEADS_GROUPED || b.out_gate_act || b.body_only || adapted(b)))
      return "a Mamba-2 block with a gated delta net's parts, or without its own";
    return nullptr;
  }

  // A draft step runs the layer's blocks without adapters, from a ring of the target's rows before its head: wide with
  // hyper-connections, whose two MIX blocks wrap bodies and whose COLLAPSE comes before the head.
  const char* mtp(const flyx_mtp_block& t) const {
    const flyx_block* attn = block(t.attn, FLYX_BLOCK_ATTN);
    const flyx_block *mlp = block(t.mlp, FLYX_BLOCK_MLP), *moe = block(t.mlp, FLYX_BLOCK_MOE);
    if (!block(t.embed, FLYX_BLOCK_EMBED) || !block(t.head, FLYX_BLOCK_HEAD) || !attn || (!mlp && !moe))
      return "no embedding, head, attention, or MLP or MoE block where it names one";
    const flyx_block* beside = moe && moe->moe.has_mlp ? block(moe->moe.mlp, FLYX_BLOCK_MLP) : nullptr;
    if (adapted(attn->attn) || (mlp && adapted(mlp->mlp)) || (moe && adapted(moe->moe)) ||
        (beside && adapted(beside->mlp)))
      return "adapters on a drafter's blocks";
    if (const char* why = abi_checks::mtp_rule(d_, t)) return why;
    int streams = 1;
    if (t.has_hc) {
      const flyx_block *a = block(t.hc_attn, FLYX_BLOCK_HC), *f = block(t.hc_ffn, FLYX_BLOCK_HC),
                       *h = block(t.hc_head, FLYX_BLOCK_HC);
      if (!a || !f || !h) return "hyper-connections without their HC blocks";
      streams = a->hc.streams;
      if (a->hc.phase != FLYX_HC_MIX || f->hc.phase != FLYX_HC_MIX || h->hc.phase != FLYX_HC_COLLAPSE || streams < 2 ||
          streams > FLYX_MAX_ROWS || streams != f->hc.streams || streams != h->hc.streams ||
          a->hc.hidden != d_.hidden || f->hc.hidden != d_.hidden || h->hc.hidden != d_.hidden)
        return "HC blocks not two of MIX and one of COLLAPSE, of one number of streams and the target's width";
      if (mlp ? !mlp->mlp.body_only : !moe->moe.body_only)
        return "hyper-connections around an MLP or MoE block that is no body (body_only)";
    }
    return ring_of(t.ring, streams * d_.hidden) ? nullptr : "no ring of the target's rows, streams times its width";
  }

  // Its draft steps run its layers' q, norms, rotary, window, o, the norm after o and the MLP.
  const char* kv_shared_mtp(const flyx_kv_shared_mtp_block& g) const {
    const flyx_block* head = block(g.head, FLYX_BLOCK_HEAD);
    if (!block(g.embed, FLYX_BLOCK_EMBED) || !head || !block(g.target_head, FLYX_BLOCK_HEAD))
      return "no embedding or head block where it names one";
    if (g.target_hidden != d_.hidden || head->head.hidden != g.hidden || head->head.vocab != g.vocab)
      return "widths not its head's and its target's";
    if (g.layers < 1 || g.first_layer < 0 || int64_t(g.first_layer) + 2 * int64_t(g.layers) > d_.n_blocks)
      return "no layers, or layers past the blocks";
    for (int j = 0; j < g.layers; ++j) {
      const flyx_block *a = block(g.first_layer + 2 * j, FLYX_BLOCK_ATTN),
                       *f = block(g.first_layer + 2 * j + 1, FLYX_BLOCK_MLP);
      if (!a || !f) return "a layer not an attention and an MLP block";
      if (const char* why = assistant_layer(g, a->attn, f->mlp)) return why;
    }
    if (!ring_of(g.ring, g.target_hidden)) return "no ring of its target's width";
    if (g.centroids >= 0 && (g.n_centroids < 1 || g.vocab % g.n_centroids || g.top_k < 1 || g.top_k > g.n_centroids ||
                             g.token_order < 0 || g.token_order >= d_.n_weights))
      return "clusters that do not split its vocabulary";
    return nullptr;
  }

  const char* assistant_layer(const flyx_kv_shared_mtp_block& g, const flyx_attn_block& a,
                              const flyx_mlp_block& f) const {
    if (!a.kv_shared || !state(a.kv, FLYX_STATE_KV) || a.hidden != g.hidden || f.hidden != g.hidden)
      return "a layer of another width, or one with K/V of its own";
    if (a.o_b >= 0 || abi_checks::has_mrope(a) || a.has_indexer || a.body_only || !a.has_post_norm ||
        f.has_per_layer || adapted(f))
      return "a layer with what its draft steps do not run (biases, 3D rotary, an indexer, adapters, a per-layer "
             "stage), or without its norm after o";
    return nullptr;
  }

  const char* eagle4(const flyx_eagle4_block& b) const {
    if (b.n_taps < 1 || b.n_taps > FLYX_EAGLE4_MAX_TAPS || b.target_hidden != d_.hidden || b.hidden != d_.hidden)
      return "its taps not 1 to 8 of its own width, the target's";
    if (b.window < 0 || b.vocab < 1 || b.vocab > d_.vocab || b.cand_rank < 1 || b.n_cands < 1 || b.n_cands > b.vocab)
      return "a window, a vocabulary or candidates out of range";
    return ring_of(b.ring, b.hidden) ? nullptr : "no ring of its width";
  }

  const flyx_model_desc& d_;
};

// The first rule the description breaks, as its refusal; empty where it keeps them all: the wide residual's and the
// gated delta product's, which look across blocks, then each weight's, each block's and the states', in their order.
inline std::string description_refusal(const flyx_model_desc& d) {
  std::string why = abi_checks::hc_read_write_refusal(d);
  if (why.empty()) why = abi_checks::gated_delta_product_refusal(d);
  if (!why.empty()) return why;
  for (int i = 0; i < d.n_weights; ++i)
    if (const char* broken = abi_checks::act_f32_rule(d, i)) return abi_checks::weight_refusal(i, broken);
  const DescriptionRules rules(d);
  for (int i = 0; i < d.n_blocks; ++i)
    if (const char* broken = rules.broken(i)) return abi_checks::block_refusal(d.blocks[i].kind, i, broken);
  for (int i = 0, rings = 0; i < d.n_states; ++i)
    if (d.states[i].kind == FLYX_STATE_RING && ++rings > 1)
      return abi_checks::state_refusal(FLYX_STATE_RING, i, "a second hidden ring");
  return {};
}

// A clustered head's token order (flyx_kv_shared_mtp_block::token_order) as int32, one a token, each a token below
// vocab.  Throws where the tensor is none.
inline std::vector<int32_t> token_order_ids(const flyx_tensor_view* t, int vocab) {
  size_t n = t ? 1 : 0;
  for (int d = 0; t && d < t->ndim; ++d) n *= size_t(t->shape[d]);
  if (n != size_t(vocab) || (t->dtype != FLYX_DT_I32 && t->dtype != FLYX_DT_I64))
    throw std::runtime_error("kv_shared_mtp: its token order is not one int32 or int64 a token");
  const auto read = [&]<class Int>(size_t i, Int v) {  // the file's bytes may lie at any address
    std::memcpy(&v, static_cast<const uint8_t*>(t->data) + i * sizeof v, sizeof v);
    return int64_t(v);
  };
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; ++i) {
    const int64_t id = t->dtype == FLYX_DT_I32 ? read(i, int32_t{}) : read(i, int64_t{});
    if (id < 0 || id >= vocab)
      throw std::runtime_error("kv_shared_mtp: its token order names a token outside its vocabulary");
    ids[i] = int32_t(id);
  }
  return ids;
}

}  // namespace flyx::backends
