// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/decoder_tree.h"

#include <algorithm>
#include <initializer_list>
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

uint64_t align256(uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); }

bool is_q8_block(int32_t dt) {
  return dt >= FLYX_DT_GGML_Q4_0 && dt <= FLYX_DT_GGML_Q2_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_MXFP4;
}

uint64_t numel(const flyx_tensor_view* t) {
  if (!t) return 0;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i]);
  return n;
}

const flyx_tensor_view* tensor(const flyx_model_desc& d, int wi) {
  return wi >= 0 && wi < d.n_weights ? d.weights[wi].t : nullptr;
}

// A block's node: its weights as packed, and its adapters as the backend carves them (adapter_sizing: the padded
// rank, zeros for the block's unadapted linears), which stay with the block's layer: the carve pins the block, and the
// opening keeps such a layer on the device (exec::adapter_resident_floor).
uint64_t node_bytes(const flyx_model_desc& d, std::initializer_list<int> weights, int block) {
  uint64_t b = 0;
  for (int wi : weights) b += packed_weight_bytes(d, wi);
  return b + interfaces::adapter_sizing::block_bytes(d, block);
}

int max_rank(std::span<const flyx_lora> loras) {
  int r = 0;
  for (const auto& l : loras) r = std::max(r, l.rank);
  return r;
}

// A block's adapters run `count` stacked down-projections of `rank` over `in_dim`, the last one over `last_in`.
void add_lora_part(GenericWorkspaceDims& ws, int count, int rank, int in_dim, int last_in) {
  if (rank <= 0) return;
  ws.lora = std::max(ws.lora, count * rank);
  ws.lora_part = std::max({ws.lora_part, op_sizing::lora_down_part_floats(count * rank, in_dim, 1),
                           op_sizing::lora_down_part_floats(rank, last_in, 1)});
  ws.k_max = std::max(ws.k_max, rank);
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
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_weight& wt = d.weights[w];
    if (!wt.t) continue;
    if (is_q8_block(wt.t->dtype)) ws.q8_parts = true;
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
      add_decode_once(ws, d, {a.q, a.k, a.v}, a.hidden);
      add_decode_once(ws, d, {a.o}, q_dim);
      add_lora_part(ws, 3, max_rank(a.lora), a.hidden, q_dim);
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
      add_lora_part(ws, 4, max_rank(g.lora), g.hidden, vw);
    } else if (blk.kind == FLYX_BLOCK_MLP) {
      const auto& f = blk.mlp;
      ws.proj = std::max(ws.proj, 2 * f.inter);
      ws.act = std::max(ws.act, f.inter);
      ws.k_max = std::max({ws.k_max, f.hidden, f.inter});
      const flyx_tensor_view* gate = tensor(d, f.gate);
      const flyx_tensor_view* down = tensor(d, f.down);
      if (!(gate && is_q8_block(gate->dtype)) && !(down && is_q8_block(down->dtype))) ws.need_glu = true;
      add_decode_once(ws, d, {f.gate, f.up}, f.hidden);
      add_decode_once(ws, d, {f.down}, f.inter);
      add_lora_part(ws, 2, max_rank(f.lora), f.hidden, f.inter);
    } else if (blk.kind == FLYX_BLOCK_HEAD && blk.head.lora.rank > 0) {
      ws.lora = std::max(ws.lora, blk.head.lora.rank);
      ws.k_max = std::max(ws.k_max, blk.head.lora.rank);
    }
  }
  return ws;
}

void add_dense_weights(ModuleNode& n, std::string name, uint64_t bytes) {
  WeightBlock wb;
  wb.name = std::move(name);
  wb.kind = ObjectKind::dense_weights;
  wb.bytes = bytes;
  n.weights.push_back(std::move(wb));
}

}  // namespace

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

uint64_t packed_lora_bytes(const flyx_model_desc& d, const flyx_lora& l) {
  return l.rank > 0 ? packed_weight_bytes(d, l.a) + packed_weight_bytes(d, l.b) : 0;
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
    const int hr = prefill ? 1 : rows;
    uint64_t b = op_sizing::gemm_scratch_bytes(hr, H, ws.q8_parts, /*f32_rows=*/false, ws.need_glu);
    b = align256(b) + uint64_t(hr) * uint64_t(H) * sizeof(float);
    if (ws.lora > 0) b = align256(b) + uint64_t(hr) * uint64_t(ws.lora) * sizeof(float);
    if (ws.lora_part > 0) b = align256(b) + uint64_t(std::min(hr, 256)) * uint64_t(ws.lora_part) * sizeof(float);
    b = align256(b);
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
    const flyx_tensor_view* t = d.weights[d.blocks[head].head.norm.w].t;
    head_norm_bytes = align256(std::max<uint64_t>(t ? t->nbytes : 0, numel(t) * sizeof(float)));
  }
  const int head_lora_rank = has_head ? d.blocks[head].head.lora.rank : 0;

  ModelTreeBuilder tb;
  ModuleNode root = tb.make_node(spec.name, ModuleKind::model);
  root.dims.hidden = d.hidden;
  root.dims.hc = ws.q8_parts;
  root.children.push_back(tb.make_embed(d.hidden, vocab_pad, align256(spec.pass.embed_bytes), embed_dt,
                                        [](int, bool) -> std::vector<WorkspaceOp> { return {}; }));

  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = d.hidden;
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
      add_dense_weights(gn, lp + " gdn dense",
                        node_bytes(d, {g.norm.w, g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias,
                                       g.out_norm.w},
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
      add_dense_weights(an, lp + " attn dense",
                        node_bytes(d, {a.norm.w, a.q, a.k, a.v, a.o, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b, a.o_b,
                                       a.sinks},
                                   spec.mixers[i]));
      KvCache kv{};
      kv.n_kv = a.n_kv;
      kv.head_dim = a.head_dim;
      kv.window = a.window;
      ModelTreeBuilder::add_kv_states(an, kv, /*attach_rebuildable_draft_2bit=*/a.window == 0);
      an.scratch_fn = layer_ws;
      layer.children.push_back(std::move(an));
    } else {
      throw std::invalid_argument("decoder tree: layer " + lp + "'s mixer is neither attention nor GDN");
    }

    const flyx_block& fb = d.blocks[spec.ffns[i]];
    if (fb.kind != FLYX_BLOCK_MLP) throw std::invalid_argument("decoder tree: layer " + lp + "'s FFN is not an MLP");
    const auto& f = fb.mlp;
    ModuleNode mn = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mn.dims.hidden = f.hidden;
    mn.dims.inter = f.inter;
    add_dense_weights(mn, lp + " mlp dense", node_bytes(d, {f.norm.w, f.gate, f.up, f.down}, spec.ffns[i]));
    mn.scratch_fn = layer_ws;
    layer.children.push_back(std::move(mn));

    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));

  ModuleNode drafter;
  if (drafters::paged_drafter_node(d, ws, vocab_out, embed_dt, tb, &drafter))
    root.children.push_back(std::move(drafter));

  // Even when the head reads the embedding's table, it holds the output norm and a device copy of the table when the
  // embedding lives in host memory, so its bytes stay; ABI 109 reports the exact packed bytes from the head block.
  // The head's own adapter (none a decoder builds today) is carved and pinned with it.
  const uint64_t head_adapter_bytes = has_head ? interfaces::adapter_sizing::block_bytes(d, head) : 0;
  root.children.push_back(tb.make_head(d.hidden, vocab_out,
                                       align256(spec.pass.head_bytes) + head_norm_bytes + head_adapter_bytes,
                                       /*tied=*/false, head_lora_rank, ws.q8_parts, head_dt, head_ws));
  return root;
}

}  // namespace flyx::models::common
