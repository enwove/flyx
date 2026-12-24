// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/decoder_tree.h"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/op_sizing.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::common {
namespace {

using namespace interfaces;
using op_sizing::GenericWorkspaceDims;

using sizing::align256;

bool is_float(int32_t dt) { return dt == FLYX_DT_BF16 || dt == FLYX_DT_F16 || dt == FLYX_DT_F32; }
bool is_nvfp4(int32_t dt) { return dt == FLYX_DT_NVFP4 || dt == FLYX_DT_GGML_NVFP4; }

uint64_t numel(const flyx_tensor_view* t) {
  if (!t) return 0;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i]);
  return n;
}

const flyx_tensor_view* tensor(const flyx_model_desc& d, int wi) {
  return wi >= 0 && wi < d.n_weights ? d.weights[wi].t : nullptr;
}
int32_t dtype(const flyx_model_desc& d, int wi) {
  const flyx_tensor_view* t = tensor(d, wi);
  return t ? t->dtype : -1;
}

// A block's node: its weights as packed, and its adapters as the backend carves them (adapter_sizing: the padded
// rank, zeros for the block's unadapted linears), which stay with the block's layer: the carve pins the block, and the
// opening keeps such a layer on the device (exec::adapter_resident_floor).
uint64_t node_bytes(const flyx_model_desc& d, std::initializer_list<int> weights, int block) {
  uint64_t b = 0;
  for (int wi : weights) b += packed_weight_bytes(d, wi);
  return b + interfaces::adapter_sizing::block_bytes(d, block);
}

// An adapter's rank as uploaded (adapter_sizing::padded_rank), 0 for none.
int uploaded_rank(int stored) { return stored > 0 ? interfaces::adapter_sizing::padded_rank(stored) : 0; }

// A block's adapters run stacked input-side down-projections (`in_rank` padded floats over `in_dim`) and an optional
// output-side down-projection (`out_rank` padded floats over `last_in`); `max_rank` is the block's widest padded rank.
void add_lora_part(GenericWorkspaceDims& ws, int in_rank, int out_rank, int max_rank, int in_dim, int last_in) {
  if (in_rank <= 0 && out_rank <= 0) return;
  ws.lora = std::max({ws.lora, in_rank, out_rank});
  if (in_rank > 0 && in_dim > 0)
    ws.lora_part = std::max(ws.lora_part, op_sizing::lora_down_part_floats(in_rank, in_dim, 1));
  if (out_rank > 0 && last_in > 0)
    ws.lora_part = std::max(ws.lora_part, op_sizing::lora_down_part_floats(out_rank, last_in, 1));
  ws.k_max = std::max(ws.k_max, max_rank);
}

// Decode-once staging for linears over K inputs: consecutive matrices of one format stack into one run.
void add_decode_once(GenericWorkspaceDims& ws, const flyx_model_desc& d, std::initializer_list<int> weights, int K) {
  if (K <= 0 || K % 256 != 0) return;
  int run_dt = -1;
  uint64_t run_rows = 0;
  auto flush_run = [&]() {
    const int sub = op_sizing::decode_once_sub(run_dt);
    if (sub > 0 && run_rows > 0) {
      ws.decode_once_codes_bytes = std::max(ws.decode_once_codes_bytes, run_rows * uint64_t(K));
      ws.decode_once_scales_bytes = std::max(ws.decode_once_scales_bytes, run_rows * uint64_t(K / sub) * sizeof(float));
    }
    run_dt = -1;
    run_rows = 0;
  };
  for (int wi : weights) {
    const flyx_tensor_view* t = tensor(d, wi);
    if (!t || t->ndim < 2) {
      flush_run();
      continue;
    }
    if (t->dtype == run_dt) {
      run_rows += uint64_t(t->shape[0]);
    } else {
      flush_run();
      run_dt = t->dtype;
      run_rows = uint64_t(t->shape[0]);
    }
  }
  flush_run();
}

// The workspace every layer of the target (and the MTP layer's attention and MLP blocks) shares.
GenericWorkspaceDims target_workspace(const flyx_model_desc& d, bool force_q8) {
  GenericWorkspaceDims ws{};
  ws.hidden = d.hidden;
  ws.k_max = d.hidden;
  ws.q8_parts = force_q8;
  bool moe_mxfp4 = true;
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_weight& wt = d.weights[w];
    if (!wt.t) continue;
    if (is_q8_block_dtype(wt.t->dtype)) ws.q8_parts = true;
    if ((wt.t->dtype == FLYX_DT_NVFP4 || wt.t->dtype == FLYX_DT_GGML_NVFP4) && wt.activations == FLYX_ACT_NVFP4_BF16)
      ws.f32_rows = true;
  }
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_ATTN) {
      const auto& a = blk.attn;
      const int q_dim = a.n_heads * a.head_dim;
      const int kv_dim = a.n_kv * a.head_dim;
      ws.proj = std::max(ws.proj, (a.gate ? 2 * q_dim : q_dim) + 2 * kv_dim);
      ws.act = std::max(ws.act, q_dim);
      ws.q = std::max(ws.q, q_dim);
      ws.n_heads = std::max(ws.n_heads, a.n_heads);
      ws.head_dim = std::max(ws.head_dim, a.head_dim);
      ws.k_max = std::max({ws.k_max, a.hidden, q_dim});
      if (a.window == 0) ws.has_global_attn = true;
      if (a.gate == FLYX_GATE_SEPARATE)  // the backend stacks q | gate | k | v
        add_decode_once(ws, d, {a.q, a.gate_w, a.k, a.v}, a.hidden);
      else
        add_decode_once(ws, d, {a.q, a.k, a.v}, a.hidden);
      add_decode_once(ws, d, {a.o}, q_dim);
      namespace as = interfaces::adapter_sizing;
      add_lora_part(ws, as::in_padded_rank(a.lora, 3), as::out_padded_rank(a.lora[3]), as::max_padded_rank(a.lora, 4),
                    a.hidden, q_dim);
    } else if (blk.kind == FLYX_BLOCK_GDN) {
      const auto& g = blk.gdn;
      const int vw = g.nv * g.dv;
      ws.proj = std::max(ws.proj, 2 * g.nk * g.dk + 2 * vw + 2 * g.nv);
      ws.act = std::max(ws.act, vw);
      ws.gdn_o = std::max(ws.gdn_o, vw);
      ws.gdn_nk = std::max(ws.gdn_nk, g.nk);
      ws.gdn_nv = std::max(ws.gdn_nv, g.nv);
      ws.gdn_dk = std::max(ws.gdn_dk, g.dk);
      ws.gdn_dv = std::max(ws.gdn_dv, g.dv);
      ws.k_max = std::max({ws.k_max, g.hidden, vw});
      add_decode_once(ws, d, {g.qkv, g.z, g.b, g.a}, g.hidden);
      add_decode_once(ws, d, {g.out}, vw);
      namespace as = interfaces::adapter_sizing;
      add_lora_part(ws, as::in_padded_rank(g.lora, 4), as::out_padded_rank(g.lora[4]), as::max_padded_rank(g.lora, 5),
                    g.hidden, vw);
    } else if (blk.kind == FLYX_BLOCK_MLP) {
      const auto& f = blk.mlp;
      ws.proj = std::max(ws.proj, 2 * f.inter);
      ws.act = std::max(ws.act, f.inter);
      ws.k_max = std::max({ws.k_max, f.hidden, f.inter});
      const flyx_tensor_view* gate = tensor(d, f.gate);
      const flyx_tensor_view* down = tensor(d, f.down);
      if (!(gate && is_q8_block_dtype(gate->dtype)) && !(down && is_q8_block_dtype(down->dtype))) ws.need_glu = true;
      if (f.has_per_layer) {  // its stage's gate and projection (Gemma 4's E2B and E4B)
        const flyx_tensor_view* pl_gate = tensor(d, f.per_layer_gate);
        if (pl_gate && pl_gate->ndim == 2) ws.k_max = std::max(ws.k_max, int(pl_gate->shape[0]));
      }
      add_decode_once(ws, d, {f.gate, f.up}, f.hidden);
      add_decode_once(ws, d, {f.down}, f.inter);
      namespace as = interfaces::adapter_sizing;
      add_lora_part(ws, as::in_padded_rank(f.lora, 2), as::out_padded_rank(f.lora[2]), as::max_padded_rank(f.lora, 3),
                    f.hidden, f.inter);
    } else if (blk.kind == FLYX_BLOCK_PER_LAYER_INPUT) {
      // Every layer's input of a row at once: the embedded rows' projection into them, in the projection slot.
      const auto& q = blk.per_layer_input;
      ws.proj = std::max(ws.proj, q.layers * q.dim);
      ws.k_max = std::max(ws.k_max, q.layers * q.dim);
    } else if (blk.kind == FLYX_BLOCK_MOE) {
      // Routed experts (gpt-oss's): the router's logits, the routed pairs' scratch (generic_moe_stage_bytes) and a
      // shared expert's dense linears where there is one.
      const auto& e = blk.moe;
      ws.proj = std::max({ws.proj, e.n_experts, 2 * e.shared_inter});
      ws.act = std::max(ws.act, e.shared_inter);
      ws.moe_experts = std::max(ws.moe_experts, e.n_experts);
      ws.moe_topk = std::max(ws.moe_topk, e.top_k);
      ws.moe_inter = std::max(ws.moe_inter, e.inter);
      ws.k_max = std::max({ws.k_max, e.hidden, e.inter, 2 * e.hidden, e.loop_rank, e.shared_inter});
      if (e.has_shared) {
        add_decode_once(ws, d, {e.shared_gate, e.shared_up}, e.hidden);
        add_decode_once(ws, d, {e.shared_down}, e.shared_inter);
      }
      const int gu = e.gate_up >= 0 ? e.gate_up : e.gate;
      const int32_t gu_dt = dtype(d, gu), up_dt = dtype(d, e.up), dn_dt = dtype(d, e.down);
      const bool mxfp4 = gu_dt == FLYX_DT_GGML_MXFP4 && dn_dt == FLYX_DT_GGML_MXFP4;
      moe_mxfp4 = moe_mxfp4 && mxfp4;
      ws.moe_stage.nvfp4 |= is_nvfp4(gu_dt) || is_nvfp4(up_dt) || is_nvfp4(dn_dt);
      ws.moe_stage.pass_view |= mxfp4 || is_float(gu_dt) || is_float(up_dt) || is_float(dn_dt);
      for (int wi : {gu, e.up, e.down})
        if (wi >= 0 && d.weights[wi].activations == FLYX_ACT_BF16) ws.moe_stage.bf16_inputs = true;
      namespace as = interfaces::adapter_sizing;
      const int in_rank = as::in_padded_rank(e.lora, 2);
      const int out_rank = as::out_padded_rank(e.lora[2]);
      const int max_rank = as::max_padded_rank(e.lora, 3);
      if (max_rank > 0) ws.moe_lora = true;
      // MoE down's first product uses moe_lora_down (not lora_down_rows), so lora_part covers gate|up over e.hidden alone.
      add_lora_part(ws, in_rank, out_rank, max_rank, e.hidden, 0);
    } else if (blk.kind == FLYX_BLOCK_HEAD) {
      const auto& h = blk.head;
      if (const int rank = uploaded_rank(h.lora.rank); rank > 0) {
        ws.lora = std::max(ws.lora, rank);
        ws.k_max = std::max(ws.k_max, rank);
      }
      // The backend stages a GGML head's inputs once with the layers' (for_each_decode_once_candidate).
      add_decode_once(ws, d, {h.w}, h.hidden);
    }
  }
  ws.moe_stage.mxfp4_only = ws.moe_experts > 0 && moe_mxfp4;
  return ws;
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

}  // namespace

uint64_t tensor_bytes(const flyx_model_desc& d, int wi) {
  if (wi < 0 || wi >= d.n_weights) return 0;
  const flyx_weight& w = d.weights[wi];
  return (w.t ? w.t->nbytes : 0) + (w.scale ? w.scale->nbytes : 0) + (w.scale2 ? w.scale2->nbytes : 0);
}

uint64_t norm_vector_bytes(const flyx_tensor_view* t) {
  return align256(std::max<uint64_t>(t ? t->nbytes : 0, numel(t) * sizeof(float)));
}

int max_lora_rank(std::span<const flyx_lora> loras) {
  int r = 0;
  for (const auto& l : loras) r = std::max(r, l.rank);
  return r;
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

ModuleNode build_decoder_tree(const flyx_model_desc& d, const DecoderTreeSpec& spec) {
  if (spec.mixers.size() != spec.ffns.size())
    throw std::invalid_argument("decoder tree: mixers and ffns differ in count");
  GenericWorkspaceDims ws = target_workspace(d, spec.force_q8);
  drafters::widen_workspace(d, &ws);
  auto layer_ws = [ws](int rows, bool prefill) -> std::vector<WorkspaceOp> {
    const uint64_t b = op_sizing::generic_workspace_bytes(rows, ws, prefill);
    return {{"layer workspace", b, {{"layer workspace", b}}}};
  };
  // The head runs on the pass's last row, a round's every row.
  auto head_ws = [H = d.hidden, ws](int rows, bool prefill) -> std::vector<WorkspaceOp> {
    const uint64_t b = op_sizing::head_workspace_bytes(rows, H, ws, prefill);
    return {{"head", b, {{"head", b}}}};
  };

  const int embed = spec.pass.embed_block, head = spec.pass.head_block;
  const bool has_embed = embed >= 0 && embed < d.n_blocks, has_head = head >= 0 && head < d.n_blocks;
  const int vocab_pad = has_embed ? d.blocks[embed].embed.vocab : d.vocab;
  const int vocab_out = has_head ? d.blocks[head].head.vocab_out : d.vocab;
  const flyx_tensor_view* embed_t = has_embed ? tensor(d, d.blocks[embed].embed.table) : nullptr;
  const flyx_tensor_view* head_t = has_head ? tensor(d, d.blocks[head].head.w) : nullptr;
  const flyx_dtype embed_dt = embed_t ? static_cast<flyx_dtype>(embed_t->dtype) : FLYX_DT_GGML_Q8_0;
  const flyx_dtype head_dt = head_t ? static_cast<flyx_dtype>(head_t->dtype) : embed_dt;
  uint64_t head_norm_bytes = 0;
  if (has_head && d.blocks[head].head.norm.w >= 0) {
    head_norm_bytes = norm_vector_bytes(d.weights[d.blocks[head].head.norm.w].t);
  }
  const int head_lora_rank = has_head ? uploaded_rank(d.blocks[head].head.lora.rank) : 0;

  ModelTreeBuilder tb;
  ModuleNode root = tb.make_node(spec.name, ModuleKind::model);
  root.dims.hidden = d.hidden;
  root.dims.hc = ws.q8_parts;
  root.children.push_back(tb.make_embed(d.hidden, vocab_pad, align256(spec.pass.embed_bytes), embed_dt,
                                        [](int, bool) -> std::vector<WorkspaceOp> { return {}; }));

  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = d.hidden;
  std::map<int, int> kv_layer;  // a K/V state -> the layer whose attention holds it
  for (size_t i = 0; i < spec.mixers.size(); ++i) {
    const int p = int(i);
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = d.hidden;

    const flyx_block& mb = d.blocks[spec.mixers[i]];
    if (mb.kind == FLYX_BLOCK_GDN) {
      const auto& g = mb.gdn;
      ModuleNode gn = tb.make_node(lp + ".gdn", ModuleKind::gdn, p);
      gn.dims.hidden = g.hidden;
      gn.dims.gdn_nk = g.nk;
      gn.dims.gdn_nv = g.nv;
      gn.dims.gdn_dk = g.dk;
      gn.dims.gdn_dv = g.dv;
      gn.dims.gdn_conv = g.conv;
      ModelTreeBuilder::add_dense_weights(gn, lp + " gdn dense",
                        node_bytes(d, {g.norm.w, g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias,
                                       g.out_norm.w, g.rule == FLYX_GDN_RULE_SSM ? g.conv_b : -1,
                                       g.rule == FLYX_GDN_RULE_SSM ? g.D : -1},
                                   spec.mixers[i]));
      gn.scratch_fn = layer_ws;
      layer.children.push_back(std::move(gn));
    } else if (mb.kind == FLYX_BLOCK_ATTN) {
      const auto& a = mb.attn;
      ModuleNode an = tb.make_node(lp + ".attn", ModuleKind::attention, p);
      an.dims.hidden = a.hidden;
      an.dims.n_heads = a.n_heads;
      an.dims.n_kv = a.n_kv;
      an.dims.head_dim = a.head_dim;
      an.dims.sliding_window = a.window;
      ModelTreeBuilder::add_dense_weights(an, lp + " attn dense",
                        node_bytes(d, {a.norm.w, a.q, a.k, a.v, a.o, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b, a.o_b,
                                       a.sinks, a.has_post_norm ? a.post_norm.w : -1,
                                       a.gate == FLYX_GATE_SEPARATE ? a.gate_w : -1},
                                   spec.mixers[i]));
      KvCache kv{};
      kv.n_kv = a.n_kv;
      kv.head_dim = a.head_dim;
      kv.window = a.window;
      kv.allow_scaled = a.window == 0;  // a window's attention takes the per-head kernel, which reads binary16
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
        kv_layer[a.kv] = p;
      }
      an.scratch_fn = layer_ws;
      layer.children.push_back(std::move(an));
    } else {
      throw std::invalid_argument("decoder tree: layer " + lp + "'s mixer is neither attention nor GDN");
    }

    if (spec.ffns[i] < 0) {  // a mixer alone (Nemotron-H's before an attention)
      body.children.push_back(std::move(layer));
      continue;
    }
    const flyx_block& fb = d.blocks[spec.ffns[i]];
    if (fb.kind == FLYX_BLOCK_MLP) {
      const auto& f = fb.mlp;
      ModuleNode mn = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
      mn.dims.hidden = f.hidden;
      mn.dims.inter = f.inter;
      ModelTreeBuilder::add_dense_weights(mn, lp + " mlp dense", mlp_bytes(d, f, spec.ffns[i]));
      mn.scratch_fn = layer_ws;
      layer.children.push_back(std::move(mn));
    } else if (fb.kind == FLYX_BLOCK_MOE) {
      const auto& e = fb.moe;
      // A routed layer (gpt-oss's), or one with a dense MLP beside its experts and norms around both, the router's
      // own norm and input scale and a scale per expert (Gemma 4's 26B-A4B): those are dense weights of the layer,
      // the MLP's scratch the shared workspace's (target_workspace visits its block).  The parts of a looped or
      // convolved one (Inkling-2's) are weights and scratch this tree does not size; such models build their own.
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
      mn.dims.hidden = e.hidden;
      mn.dims.n_experts = e.n_experts;
      mn.dims.top_k = e.top_k;
      mn.dims.expert_inter = e.inter;
      // The dense MLP beside the experts runs on every row, as a shared expert does: both are the shared stage.
      mn.dims.shared_inter = (e.has_shared ? e.shared_inter : 0) + (beside ? beside->inter : 0);
      namespace as = interfaces::adapter_sizing;
      mn.dims.lora_rank = as::max_padded_rank(e.lora, 3);
      mn.dims.lora_in_floats = as::in_padded_rank(e.lora, 2);
      mn.dims.lora_out_rank = as::out_padded_rank(e.lora[2]);
      // The layer's own weights (norm, router, the experts' biases; a shared expert and the MLP beside, read by the
      // shared stage and priced there alone), then the experts', which the backend packs expert by expert and reports
      // exactly (ABI 109) where its layout is larger.
      uint64_t own = node_bytes(d, {e.norm.w, e.router, e.router_bias, e.router_logit_b, e.gate_b, e.up_b, e.down_b},
                                spec.ffns[i]);
      uint64_t shared = 0;
      if (e.has_shared) shared += node_bytes(d, {e.shared_gate, e.shared_up, e.shared_down, e.shared_router}, -1);
      own += node_bytes(d,
                        {e.has_router_norm ? e.router_norm.w : -1, e.has_router_norm ? e.router_in : -1,
                         e.has_expert_scale ? e.expert_scale : -1, e.has_post_norm ? e.post_norm.w : -1,
                         e.has_out_norm ? e.out_norm.w : -1, e.has_out_norm ? e.out_scale : -1},
                        -1);
      if (beside) shared += mlp_bytes(d, *beside, e.mlp);
      mn.dims.moe_router_bytes = double(own);
      mn.dims.moe_shared_bytes = mn.dims.shared_inter > 0 ? double(shared) : 0;
      ModelTreeBuilder::add_dense_weights(mn, lp + " moe dense", own + shared);
      const int gu = e.gate_up >= 0 ? e.gate_up : e.gate;
      const uint64_t experts =
          tensor_bytes(d, gu) + tensor_bytes(d, e.gate_up >= 0 ? -1 : e.up) + tensor_bytes(d, e.down);
      if (e.n_experts > 0) mn.dims.moe_expert_one_bytes = double(experts) / double(e.n_experts);
      const flyx_tensor_view* gu_t = tensor(d, gu);
      const flyx_dtype expert_dt = gu_t ? static_cast<flyx_dtype>(gu_t->dtype) : FLYX_DT_GGML_Q8_0;
      const std::span<const uint16_t> prior = e.expert_prior
                                                  ? std::span<const uint16_t>(e.expert_prior, size_t(e.n_experts))
                                                  : std::span<const uint16_t>();
      tb.add_packed_experts(mn, p, lp, e.n_experts, e.top_k, experts, expert_dt, prior);
      mn.scratch_fn = layer_ws;
      layer.children.push_back(std::move(mn));
    } else {
      throw std::invalid_argument("decoder tree: layer " + lp + "'s FFN is neither an MLP nor routed experts");
    }

    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));

  ModuleNode drafter;
  if (drafters::paged_drafter_node(d, ws, vocab_out, embed_dt, tb, &drafter))
    root.children.push_back(std::move(drafter));

  // The head holds the output norm and its own matrix (ABI 109 reports the exact packed bytes from the head block);
  // a tied head holds the norm alone and reads the embedding's table where it lives (the binder points it at the
  // embed object's slab), so the table is one object whose placement counts the head's every-row read.  The head's
  // own adapter (none a decoder builds today) is carved and pinned with it.
  const bool tied = has_head && spec.pass.tied;
  const uint64_t head_adapter_bytes = has_head ? interfaces::adapter_sizing::block_bytes(d, head) : 0;
  root.children.push_back(tb.make_head(d.hidden, vocab_out,
                                       (tied ? 0 : align256(spec.pass.head_bytes)) + head_norm_bytes +
                                           head_adapter_bytes,
                                       tied, head_lora_rank, ws.q8_parts, head_dt, head_ws));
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
  o.drafter_context_before_head = true;
  if (o.force_q8_workspace) {
    std::call_once(q8_once_, [&] {
      DecoderTreeSpec q8 = spec;
      q8.force_q8 = true;
      q8_tree_ = build_decoder_tree(d, q8);
    });
    return generate_tree_manifest(q8_tree_, request, o, /*hooks=*/nullptr);
  }
  return generate_tree_manifest(*tree(d, spec), request, o, /*hooks=*/nullptr);
}

}  // namespace flyx::models::common
