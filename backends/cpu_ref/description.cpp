// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model description as cpu_ref takes it: what each kind of block must hold, and what the sessions need to know of
// the blocks together.  The rules the CUDA backend has too in the same words are backends/common/abi_checks.h's.
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/common/abi_checks.h"
#include "backends/common/residual_rule.h"
#include "backends/cpu_ref/model.h"

namespace flyx::backends::cpu_ref {
namespace {

namespace ac = abi_checks;

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error(why); }

// A clustered head's token order (flyx_kv_shared_mtp_block token_order) as int32, checked as the CUDA bind checks it:
// int32 or int64, one a token, each a token below vocab.
std::vector<int32_t> token_order_ids(const flyx_tensor_view& t, int vocab) {
  size_t n = 1;
  for (int d = 0; d < t.ndim; ++d) n *= size_t(t.shape[d]);
  if ((t.dtype != FLYX_DT_I32 && t.dtype != FLYX_DT_I64) || n != size_t(vocab))
    refuse("kv_shared_mtp: its token order is not one int32 or int64 a token");
  const auto read = [&]<class Int>(size_t i, Int v) {  // the file's bytes may lie at any address
    std::memcpy(&v, static_cast<const uint8_t*>(t.data) + i * sizeof v, sizeof v);
    return int64_t(v);
  };
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; ++i) {
    const int64_t id = t.dtype == FLYX_DT_I32 ? read(i, int32_t{}) : read(i, int64_t{});
    if (id < 0 || id >= vocab) refuse("kv_shared_mtp: its token order names a token outside its vocabulary");
    ids[i] = int32_t(id);
  }
  return ids;
}

class DescriptionReader {
 public:
  DescriptionReader(const flyx_model_desc& desc, RefModel* m) : d_(desc), m_(*m) {}

  void read_block(int i) {
    const flyx_block& b = d_.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: return attention(b.attn, i);
      case FLYX_BLOCK_MLP: return mlp(b.mlp, i);
      case FLYX_BLOCK_MOE: return moe(b.moe, i);
      case FLYX_BLOCK_GDN: return gdn(b.gdn);
      case FLYX_BLOCK_MTP: return mtp(b.mtp, i);
      case FLYX_BLOCK_KV_SHARED_MTP: return kv_shared_mtp(b.kv_shared_mtp);
      case FLYX_BLOCK_PER_LAYER_INPUT: return per_layer_input(b.per_layer_input);
      case FLYX_BLOCK_DFLASH2: return taps_target(i, b.dflash2.n_taps);
      case FLYX_BLOCK_DSPINE: return taps_target(i, b.dspine.n_taps);
      case FLYX_BLOCK_EAGLE4: return eagle4(b.eagle4, i);
      case FLYX_BLOCK_DSPARK:
        m_.dspark = i;
        m_.dspark_tap_off = m_.total_taps;
        m_.total_taps += b.dspark.n_taps;
        return;
      default:
        if (b.kind < FLYX_BLOCK_EMBED || b.kind > FLYX_BLOCK_PER_LAYER_INPUT ||
            (b.kind > FLYX_BLOCK_DFLASH2_LAYER && b.kind < FLYX_BLOCK_VISION_STEM))  // 9 and 10: no block kind
          refuse("block kind " + std::to_string(b.kind) + ": not implemented by cpu_ref");
    }
  }

  void read_states() {
    int rings = 0;
    for (const flyx_state& st : m_.states) {
      if (st.kind < FLYX_STATE_KV || st.kind > FLYX_STATE_PLE ||
          (st.kind > FLYX_STATE_RING && st.kind < FLYX_STATE_SHORTCONV))  // 4: no state kind
        refuse("state kind " + std::to_string(st.kind) + ": not implemented by cpu_ref");
      if (st.kind != FLYX_STATE_RING) continue;
      if (++rings > 1) refuse("more than one hidden ring");
      m_.ring_width = st.width;
    }
  }

 private:
  bool is_block(int i, int kind) const { return i >= 0 && i < d_.n_blocks && d_.blocks[i].kind == kind; }
  bool is_state(int i, int kind) const { return i >= 0 && i < d_.n_states && d_.states[i].kind == kind; }
  static void keep_rule(int kind, int i, const char* why) {
    if (why) refuse(ac::block_refusal(kind, i, why));
  }

  void attention(const flyx_attn_block& b, int i) const {
    keep_rule(FLYX_BLOCK_ATTN, i, ac::index_mode_rule(b));
    if (b.kv_shared && (b.k >= 0 || b.v >= 0 || b.v_from_k || attn_has_adapter(b)))
      refuse("an attention block reading another's K/V with a k, v or adapter of its own");
    if (b.body_only && b.has_post_norm) refuse("an attention body (body_only) with a norm after o");
    const std::string block = "block " + std::to_string(i);
    if (b.gate_lora.rank < 0 || b.gate_lora.rank8 < 0) refuse(block + ": an adapter of a negative rank");
    if (has_adapters(&b.gate_lora, 1) && b.gate != FLYX_GATE_SEPARATE)
      refuse(block + ": an attention block's gate_lora requires FLYX_GATE_SEPARATE");
  }

  void mlp(const flyx_mlp_block& b, int i) const {
    keep_rule(FLYX_BLOCK_MLP, i, ac::relu2_mlp_rule(b));
    // A flyx_moe_act without parameters but RELU2's limit: an MoE block holds SITU's and SWIGLU_OAI's.
    if (b.act != FLYX_MOE_SWIGLU && b.act != FLYX_MOE_GELU_TANH && b.act != FLYX_MOE_RELU2)
      refuse("an MLP block's activation is not SwiGLU, GELU (tanh) or RELU2");
    // They come with the norm after down (backend_abi.h), as in every Gemma MLP.
    if ((b.has_out_scale || b.has_per_layer) && !b.has_post_norm)
      refuse("an MLP block's layer scalar or per-layer stage without its norm after down");
    // What comes after down adds to the residual, which a body between hyper-connections does not write.
    if (b.body_only && !mlp_plain(b) && b.act != FLYX_MOE_RELU2)
      refuse("an MLP body (body_only) of another activation, a post-norm or an out scale");
    if (!mlp_takes_lora(b) && has_adapters(b.lora, 3))
      refuse("adapters on an MLP block of another activation, an out scale, a per-layer stage or a body");
  }

  void moe(const flyx_moe_block& b, int i) const {
    keep_rule(FLYX_BLOCK_MOE, i, ac::moe_experts_rule(d_, i));
    // A weightless router norm (w -1) still normalizes, without an offset (backend_abi.h), as the CUDA bind takes it.
    if (b.has_router_norm && b.router_norm.w < 0 && b.router_norm.offset != 0.0)
      refuse("an MoE block's weightless router norm with an offset");
    if (!b.has_mlp) return;
    // The MLP beside its experts: an MLP block of its width whose output (mlp_out, normed after down) is added to
    // theirs, as the CUDA backend's mlp gives it there.  Beside latent experts (NemoChonk's shared expert) it may come
    // without its norm after down.
    const flyx_mlp_block* f = is_block(b.mlp, FLYX_BLOCK_MLP) ? &d_.blocks[b.mlp].mlp : nullptr;
    if (!f || f->hidden != b.hidden || (!f->has_post_norm && b.latent <= 0) || f->has_out_scale || f->has_per_layer ||
        has_adapters(f->lora, 3))
      refuse("an MoE block's MLP beside its experts: not an MLP block of its width with its norm after down, or one "
             "with a layer scalar, a per-layer stage or adapters");
  }

  void gdn(const flyx_gdn_block& b) const {
    if (b.rule != FLYX_GDN_RULE_DELTA && b.rule != FLYX_GDN_RULE_SSM) refuse("a GDN block's rule out of range");
    if (!is_state(b.state, FLYX_STATE_GDN) || d_.states[b.state].gdn_rule != b.rule)
      refuse("a GDN block and its state of another rule");
    if (b.rule == FLYX_GDN_RULE_SSM &&
        (b.qkv < 0 || b.z < 0 || b.b < 0 || b.a >= 0 || b.D < 0 || b.out_norm.w < 0 || b.out_norm.offset != 0.0 ||
         b.head_order != FLYX_GDN_HEADS_GROUPED || b.out_gate_act || b.body_only ||
         has_adapters(b.lora, FLYX_GDN_LINS)))
      refuse("a Mamba-2 block with a gated delta net's parts, or without its own");
  }

  // ops::per_layer_input_row's norm has a weight (a flyx_norm may be none only where a block says so).
  void per_layer_input(const flyx_per_layer_input_block& b) const {
    if (b.norm.w < 0) refuse("a per-layer input block's norm without its weight");
  }

  // Block i drafts from the target's taps.
  void taps_target(int i, int n_taps) {
    if (m_.dflash >= 0) refuse("more than one drafter of the target's taps");
    m_.dflash = i;
    m_.dflash_tap_off = m_.total_taps;
    m_.total_taps += n_taps;
  }

  // Its fc_norm per tap, its taps and its own width the target's (as the CUDA backend's bind checks).
  void eagle4(const flyx_eagle4_block& b, int i) {
    if (b.n_taps < 1 || b.n_taps > FLYX_EAGLE4_MAX_TAPS || b.target_hidden != d_.hidden || b.hidden != d_.hidden)
      refuse("eagle4: " + std::to_string(b.n_taps) + " taps of width " + std::to_string(b.target_hidden) + " (1.." +
             std::to_string(FLYX_EAGLE4_MAX_TAPS) + " of its own width)");
    taps_target(i, b.n_taps);
  }

  // Gemma 4's assistant, as the CUDA backend's bind takes it: its blocks where it names them, its layers of its own
  // width on the target's K/V, its head's width and vocabulary, a ring of its target's width, whole clusters (the token
  // order decoded once).  Its draft steps (kv_shared_mtp_attention, mlp) run its layers' q, norms, rotary, window, o,
  // the norm after o and the MLP: a layer with more is refused, as both backends refuse it.
  void kv_shared_mtp(const flyx_kv_shared_mtp_block& g) {
    const auto refuse = [](const std::string& what) { throw std::runtime_error("kv_shared_mtp: " + what); };
    if (!is_block(g.embed, FLYX_BLOCK_EMBED) || !is_block(g.head, FLYX_BLOCK_HEAD) ||
        !is_block(g.target_head, FLYX_BLOCK_HEAD))
      refuse("no embedding or head block where it names one");
    const flyx_head_block& head = d_.blocks[g.head].head;
    if (g.target_hidden != d_.hidden || head.hidden != g.hidden || head.vocab != g.vocab)
      refuse("its widths are not its head's and its target's");
    if (g.layers < 1 || g.first_layer < 0 || g.first_layer + 2 * g.layers > d_.n_blocks)
      refuse("no layers, or layers past the blocks");
    for (int at = g.first_layer; at < g.first_layer + 2 * g.layers; at += 2) {
      if (!is_block(at, FLYX_BLOCK_ATTN) || !is_block(at + 1, FLYX_BLOCK_MLP))
        refuse("a layer not an attention and an MLP block");
      const flyx_attn_block& a = d_.blocks[at].attn;
      const flyx_mlp_block& f = d_.blocks[at + 1].mlp;
      if (!a.kv_shared || !is_state(a.kv, FLYX_STATE_KV) || a.hidden != g.hidden || f.hidden != g.hidden)
        refuse("a layer of another width, or one with K/V of its own");
      if (a.gate != FLYX_GATE_NONE || a.q_b >= 0 || a.o_b >= 0 || a.sinks >= 0 || has_mrope(a) || a.has_indexer ||
          a.body_only || !a.has_post_norm || attn_has_adapter(a) || has_adapters(f.lora, 3) || f.has_per_layer)
        refuse("a layer with what its draft steps do not run (an output gate, biases, sinks, 3D rotary, an indexer, "
               "adapters, a per-layer stage), or without its norm after o");
    }
    if (!is_state(g.ring, FLYX_STATE_RING) || d_.states[g.ring].width != g.target_hidden)
      refuse("no ring of its target's width");
    if (g.centroids < 0) return;
    if (g.n_centroids < 1 || g.vocab % g.n_centroids || g.top_k < 1 || g.top_k > g.n_centroids || g.token_order < 0)
      refuse("clusters that do not split its vocabulary");
    m_.token_orders[g.token_order] = token_order_ids(*m_.w(g.token_order), g.vocab);
  }

  void mtp(const flyx_mtp_block& t, int i) const {
    const flyx_block &attn = d_.blocks[t.attn], &ffn = d_.blocks[t.mlp];
    // Its draft steps run its blocks without adapters.
    bool adapted = attn_has_adapter(attn.attn);
    if (ffn.kind == FLYX_BLOCK_MLP) adapted = adapted || has_adapters(ffn.mlp.lora, 3);
    if (ffn.kind == FLYX_BLOCK_MOE)
      adapted = adapted || has_adapters(ffn.moe.lora, 3) ||
                (ffn.moe.has_mlp && is_block(ffn.moe.mlp, FLYX_BLOCK_MLP) &&
                 has_adapters(d_.blocks[ffn.moe.mlp].mlp.lora, 3));
    if (adapted) refuse("an MTP layer with adapters");
    // Its side rows, side_norm(x0), which its MoE routes from, without hyper-connections; without them, its FFN.
    keep_rule(FLYX_BLOCK_MTP, i, ac::mtp_rule(d_, t));
    if (!t.has_hc) return;
    if (!is_block(t.hc_attn, FLYX_BLOCK_HC) || !is_block(t.hc_ffn, FLYX_BLOCK_HC) ||
        !is_block(t.hc_head, FLYX_BLOCK_HC))
      refuse("an HC MTP layer without HC blocks");
    const flyx_hc_block &ha = d_.blocks[t.hc_attn].hc, &hf = d_.blocks[t.hc_ffn].hc, &hh = d_.blocks[t.hc_head].hc;
    if (ha.phase != FLYX_HC_MIX || hf.phase != FLYX_HC_MIX || hh.phase != FLYX_HC_COLLAPSE || ha.streams < 2 ||
        ha.streams > FLYX_MAX_ROWS || ha.streams != hf.streams || ha.streams != hh.streams || ha.hidden != d_.hidden ||
        hf.hidden != d_.hidden || hh.hidden != d_.hidden)
      refuse("invalid HC blocks on MTP drafter");
    if (!is_state(t.ring, FLYX_STATE_RING) || d_.states[t.ring].width != ha.streams * d_.hidden)
      refuse("HC MTP ring width must equal streams * hidden");
    // Its MLP is a body between hyper-connections (the CUDA backend runs it without a norm), an MoE block's too.
    if ((ffn.kind == FLYX_BLOCK_MLP && !ffn.mlp.body_only) || (ffn.kind == FLYX_BLOCK_MOE && !ffn.moe.body_only))
      refuse("an HC MTP layer's MLP or MoE block must be body_only");
  }

  const flyx_model_desc& d_;
  RefModel& m_;
};

}  // namespace

void read_description(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m) {
  // The rules of HC READ and WRITE and of the gated delta product, before anything else reads the description
  if (const std::string why = ac::hc_read_write_refusal(desc); !why.empty()) refuse(why);
  if (const std::string why = ac::gated_delta_product_refusal(desc); !why.empty()) refuse(why);
  read_weights(desc, options, m);
  DescriptionReader reader(desc, m);
  for (int i = 0; i < desc.n_blocks; ++i) {
    reader.read_block(i);
    read_adapters(desc, i, m);
  }
  m->res16 = residual_in_bf16(desc);
  reader.read_states();
}

}  // namespace flyx::backends::cpu_ref
