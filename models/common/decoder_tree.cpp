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
#include "models/common/kv_indexers.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::common {
namespace {

using namespace interfaces;
namespace as = interfaces::adapter_sizing;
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

// A block's adapters multiply the block's input by the stacked a's of the linears that read it, and the last linear's
// input by its own.  `ws.lora` aligns `ldu` to 4 floats (16 bytes) matching CUDA state.cpp row_needs without padding
// packed weights.  A sparse MoE's last product takes a scratch of its own (ws.moe_lora).
void add_lora_part(GenericWorkspaceDims& ws, const as::UploadedRanks& r, int in, int last_in) {
  if (r.max <= 0) return;
  ws.lora = as::align4(std::max({ws.lora, r.in, r.out}));
  if (r.in > 0) ws.lora_part = std::max(ws.lora_part, op_sizing::lora_down_part_floats(r.in, in, 1));
  if (r.out > 0 && last_in > 0)
    ws.lora_part = std::max(ws.lora_part, op_sizing::lora_down_part_floats(r.out, last_in, 1));
  ws.k_max = std::max(ws.k_max, r.max);
}
void add_lora_part(GenericWorkspaceDims& ws, const flyx_model_desc& d, const as::BlockLinears& l) {
  add_lora_part(ws, as::uploaded_ranks(d, l), l.in[0], l.in[l.n - 1]);
}

// Decode-once staging for linears over K inputs: consecutive matrices of one format stack into one run.  A weight the
// block does not have (-1) is not in the stack: the matrices around it are consecutive.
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
    if (wi < 0) continue;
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

}  // namespace

GenericWorkspaceDims target_workspace(const flyx_model_desc& d, bool force_q8) {
  GenericWorkspaceDims ws{};
  ws.hidden = d.hidden;
  ws.k_max = d.hidden;
  ws.q8_parts = force_q8;
  bool moe_mxfp4 = true, gated_mxfp4 = false;
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_weight& wt = d.weights[w];
    if (!wt.t) continue;
    // 8-bit inputs, as the backend sizes its GEMM staging for them (settle_rows): GGML blocks', and whatever else takes
    // them, MXFP4 experts beside float linears among them.
    if (is_q8_block_dtype(wt.t->dtype) || wt.activations == FLYX_ACT_Q8 || wt.activations == FLYX_ACT_MXFP8_Q8)
      ws.q8_parts = true;
    if ((wt.t->dtype == FLYX_DT_NVFP4 || wt.t->dtype == FLYX_DT_GGML_NVFP4) && wt.activations == FLYX_ACT_NVFP4_BF16)
      ws.f32_rows = true;
  }
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_ATTN) {
      const auto& a = blk.attn;
      const int q_dim = a.n_heads * a.head_dim;
      const int kv_dim = a.n_kv * a.head_dim;
      const bool dsa = has_dsa_indexer(a);
      // The backend stacks the linears that read the block's input as one (loader/bind.cpp attention()): q, k, v, a
      // gate of its own (FLYX_GATE_SEPARATE), and a DSA indexer's key projection, index_dim rows after them.
      ws.proj = std::max(ws.proj, (a.gate ? 2 * q_dim : q_dim) + 2 * kv_dim + (dsa ? a.index_dim : 0));
      ws.act = std::max(ws.act, q_dim);
      ws.q = std::max(ws.q, q_dim);
      ws.n_heads = std::max(ws.n_heads, a.n_heads);
      ws.head_dim = std::max(ws.head_dim, a.head_dim);
      ws.k_max = std::max({ws.k_max, a.hidden, q_dim});
      // Even the dense prefix of a DSA layer skips the wide global split-KV pass.
      if (a.window == 0 && !dsa) ws.has_global_attn = true;
      add_decode_once(ws, d,
                      {a.q, a.k, a.v, a.gate == FLYX_GATE_SEPARATE ? a.gate_w : -1, dsa ? a.index_k : -1}, a.hidden);
      add_decode_once(ws, d, {a.o}, q_dim);
      add_lora_part(ws, d, as::linears(a));
      if (dsa) {
        // DSA: the indexer's query heads and head weights (op_sizing's index rows) and its query input's
        // LayerNorm rows, each a linear apart; the scores are the sequence's, not a pass's, and a prompt pass's
        // selections its own (index_keep positions a row).
        ws.dsa_heads = std::max(ws.dsa_heads, a.index_heads);
        ws.dsa_dim = std::max(ws.dsa_dim, a.index_dim);
        ws.index_keep = std::max(ws.index_keep, a.token_budget / std::max(1, a.group_size));
        ws.act = std::max(ws.act, a.hidden);
        ws.k_max = std::max(ws.k_max, a.index_heads * a.index_dim);
        add_decode_once(ws, d, {a.index_q}, a.hidden);
        add_decode_once(ws, d, {a.index_w}, a.hidden);
      } else if (a.has_indexer) {  // QSA: q's heads and the key beside them, a selection of whole groups a row
        ws.index_proj = std::max(ws.index_proj, (1 + a.index_heads) * a.index_dim);
        ws.index_keep = std::max(ws.index_keep, a.token_budget / std::max(1, a.group_size));
        ws.qsa_n_heads = std::max(ws.qsa_n_heads, a.n_heads);
        ws.qsa_head_dim = std::max(ws.qsa_head_dim, a.head_dim);
      }
    } else if (blk.kind == FLYX_BLOCK_REL_ATTN) {
      // Its rows are its own architecture's to size (Inkling-2's tree); here its widest GEMM input and its adapters.
      const auto& r = blk.rel_attn;
      const int q_dim = r.n_heads * r.head_dim;
      ws.k_max = std::max({ws.k_max, r.hidden, q_dim, r.loop_rank > 0 ? 2 * r.hidden : 0, r.loop_rank});
      // q, gate and rel read one input together, k and v one of their own each.
      as::UploadedRanks ranks = as::uploaded_ranks(d, as::linears(r));
      const auto rank = [&](int lin) { return as::uploaded_rank(d, r.lora[lin]); };
      ranks.in = std::max({rank(FLYX_REL_LIN_Q) + rank(FLYX_REL_LIN_GATE) + rank(FLYX_REL_LIN_REL),
                           rank(FLYX_REL_LIN_K), rank(FLYX_REL_LIN_V)});
      add_lora_part(ws, ranks, r.hidden, q_dim);
    } else if (blk.kind == FLYX_BLOCK_GDN) {
      const auto& g = blk.gdn;
      const int vw = g.nv * g.dv;
      const int u = std::max(g.updates, 1);  // delta steps a token (a gated delta product's)
      // The projections' rows: the convolved channels, z's, then b's u and a's one a value head.
      ws.proj = std::max(ws.proj, flyx_gdn_channels(&g) + vw + (u + 1) * g.nv);
      ws.act = std::max(ws.act, vw);
      ws.gdn_o = std::max(ws.gdn_o, vw);
      ws.gdn_nk = std::max(ws.gdn_nk, g.nk);
      ws.gdn_nv = std::max(ws.gdn_nv, g.nv);
      ws.gdn_dk = std::max(ws.gdn_dk, g.dk);
      ws.gdn_dv = std::max(ws.gdn_dv, g.dv);
      ws.gdn_updates = std::max(ws.gdn_updates, u);
      ws.k_max = std::max({ws.k_max, g.hidden, vw});
      if (g.qkv < 0)  // q, k and v apart, the convolved channels' rows in that order
        add_decode_once(ws, d, {g.q, g.k, g.v, g.z, g.b, g.a}, g.hidden);
      else
        add_decode_once(ws, d, {g.qkv, g.z, g.b, g.a}, g.hidden);
      add_decode_once(ws, d, {g.out}, vw);
      add_lora_part(ws, d, as::linears(g));
    } else if (blk.kind == FLYX_BLOCK_MLP) {
      const auto& f = blk.mlp;
      // FLYX_MOE_RELU2 has no gate: up's rows alone, no gate half.
      ws.proj = std::max(ws.proj, f.act == FLYX_MOE_RELU2 ? f.inter : 2 * f.inter);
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
      add_lora_part(ws, d, as::linears(f));
    } else if (blk.kind == FLYX_BLOCK_PER_LAYER_INPUT) {
      // Every layer's input of a row at once: the embedded rows' projection into them, in the projection slot.
      const auto& q = blk.per_layer_input;
      ws.proj = std::max(ws.proj, q.layers * q.dim);
      ws.k_max = std::max(ws.k_max, q.layers * q.dim);
    } else if (blk.kind == FLYX_BLOCK_HC && (blk.hc.phase == FLYX_HC_MIX || blk.hc.phase == FLYX_HC_COLLAPSE)) {
      // Hyper-connections mix the streams through a low rank; EXPAND, READ and WRITE run no projection.
      const auto& h = blk.hc;
      ws.hc_streams = std::max(ws.hc_streams, h.streams);
      ws.proj = std::max({ws.proj, h.streams * h.hidden, h.rank + h.streams});
      ws.act = std::max(ws.act, h.rank + h.streams);
      ws.k_max = std::max({ws.k_max, h.streams * h.hidden, h.rank});
    } else if (blk.kind == FLYX_BLOCK_PLE) {
      const auto& p = blk.ple;
      const int wide = p.streams * p.hidden, embedded = (p.ngram - 1) * p.heads_per_order * p.row_width;
      ws.ple_embed = std::max(ws.ple_embed, embedded);
      ws.ple_input = std::max(ws.ple_input, wide + 1);
      ws.proj = std::max(ws.proj, wide);
      ws.act = std::max(ws.act, wide);
      ws.k_max = std::max(ws.k_max, embedded);
    } else if (blk.kind == FLYX_BLOCK_MOE) {
      // Routed experts (gpt-oss's): the router's logits, the routed pairs' scratch (moe_stage_bytes) and a
      // shared expert's dense linears where there is one.
      const auto& e = blk.moe;
      ws.proj = std::max({ws.proj, e.n_experts, 2 * e.shared_inter});
      ws.act = std::max(ws.act, e.shared_inter);
      ws.moe_experts = std::max(ws.moe_experts, e.n_experts);
      ws.moe_topk = std::max(ws.moe_topk, e.top_k);
      ws.moe_inter = std::max(ws.moe_inter, e.inter);
      ws.k_max = std::max({ws.k_max, e.hidden, e.inter, 2 * e.hidden, e.loop_rank, e.shared_inter, e.latent});
      if (e.has_shared) {
        add_decode_once(ws, d, {e.shared_gate, e.shared_up}, e.hidden);
        add_decode_once(ws, d, {e.shared_down}, e.shared_inter);
      }
      if (e.latent > 0) {
        // Latent experts: the routed rows projected to the latent width, the experts' sum back to hidden.
        ws.moe_latent = std::max(ws.moe_latent, e.latent);
        add_decode_once(ws, d, {e.latent_down}, e.hidden);
        add_decode_once(ws, d, {e.latent_up}, e.latent);
      }
      const int gu = e.gate_up >= 0 ? e.gate_up : e.gate;
      const int32_t gu_dt = dtype(d, gu), up_dt = dtype(d, e.up), dn_dt = dtype(d, e.down);
      // The MXFP4 pass experts are gpt-oss's gated ones (CUDA's mxfp4_pass_block): others, squared-ReLU experts among
      // them, run as GGML blocks, whose scratch keeps a bf16 view of up to kMoeDefaultChunkRows rows.
      const bool mxfp4 = e.act == FLYX_MOE_SWIGLU_OAI && gu_dt == FLYX_DT_GGML_MXFP4 && dn_dt == FLYX_DT_GGML_MXFP4;
      moe_mxfp4 = moe_mxfp4 && mxfp4;
      if (e.act != FLYX_MOE_RELU2)
        gated_mxfp4 |= gu_dt == FLYX_DT_GGML_MXFP4 || up_dt == FLYX_DT_GGML_MXFP4 || dn_dt == FLYX_DT_GGML_MXFP4;
      ws.moe_stage.nvfp4 |= is_nvfp4(gu_dt) || is_nvfp4(up_dt) || is_nvfp4(dn_dt);
      ws.moe_stage.q8_blocks |= is_q8_block_dtype(gu_dt) || is_q8_block_dtype(up_dt) || is_q8_block_dtype(dn_dt);
      ws.moe_stage.pass_view |= mxfp4 || is_float(gu_dt) || is_float(up_dt) || is_float(dn_dt);
      for (int wi : {gu, e.up, e.down})
        if (wi >= 0 && d.weights[wi].activations == FLYX_ACT_BF16) ws.moe_stage.bf16_inputs = true;
      const as::UploadedRanks lora = as::uploaded_ranks(d, as::linears(e));
      add_lora_part(ws, lora, e.hidden, 0);
      ws.moe_lora |= lora.max > 0;
    } else if (blk.kind == FLYX_BLOCK_HEAD) {
      const auto& h = blk.head;
      if (const int rank = as::uploaded_rank(d, h.lora); rank > 0) {
        ws.lora = as::align4(std::max(ws.lora, rank));
        ws.k_max = std::max(ws.k_max, rank);
      }
      // The backend stages a GGML head's inputs once with the layers' (for_each_decode_once_candidate).
      add_decode_once(ws, d, {h.w}, h.hidden);
    }
  }
  ws.moe_stage.mxfp4_only = ws.moe_experts > 0 && moe_mxfp4;
  // Gateless MXFP4 experts with 8-bit inputs, in a model without gated MXFP4 ones: the backend's passes stage their
  // activations in 8 bits.  Where its options keep it from that, it names the wider carve itself
  // (prefill_workspace_minimum).
  for (int b = 0; b < d.n_blocks; ++b) {
    if (d.blocks[b].kind != FLYX_BLOCK_MOE) continue;
    const auto& e = d.blocks[b].moe;
    const bool gateless = e.act == FLYX_MOE_RELU2;
    const auto mxfp4_q8 = [&](int w) {
      return dtype(d, w) == FLYX_DT_GGML_MXFP4 && d.weights[w].activations == FLYX_ACT_Q8;
    };
    ws.moe_pair.take(e.hidden, e.latent, e.inter, gateless,
                     gateless && !gated_mxfp4 && mxfp4_q8(e.gate_up) && mxfp4_q8(e.down));
  }
  return ws;
}

namespace {

// MLP block `block`'s node bytes: its linears, its norm and, where it has them, the norm after it, the layer's
// scalar and its per-layer input stage (the gate, the projection and the norm after it).
uint64_t mlp_bytes(const flyx_model_desc& d, const flyx_mlp_block& f, int block) {
  return node_bytes(d,
                    {f.norm.w, f.gate, f.up, f.down, f.has_post_norm ? f.post_norm.w : -1,
                     f.has_out_scale ? f.out_scale : -1, f.has_per_layer ? f.per_layer_gate : -1,
                     f.has_per_layer ? f.per_layer_proj : -1, f.has_per_layer ? f.per_layer_norm.w : -1},
                    block);
}

// A wide residual's READ or WRITE block's bytes, as packed: a READ's weights and norm and, with has_side,
// its side read's weights and norm (a READ without one has side_weights 0, which names a weight); a WRITE's weights and
// retention.  Throws `refusal` where `block` is neither, or no READ where `read_only`.
uint64_t wide_residual_bytes(const flyx_model_desc& d, int block, bool read_only, const std::string& refusal) {
  const flyx_hc_block* h = block >= 0 && block < d.n_blocks && d.blocks[block].kind == FLYX_BLOCK_HC
                               ? &d.blocks[block].hc
                               : nullptr;
  if (h && h->phase == FLYX_HC_READ)
    return node_bytes(
        d, {h->weights, h->norm.w, h->has_side ? h->side_weights : -1, h->has_side ? h->side_norm.w : -1}, -1);
  if (h && h->phase == FLYX_HC_WRITE && !read_only) return node_bytes(d, {h->weights, h->retain}, -1);
  throw std::invalid_argument(refusal);
}

// The target cache ordinal of K/V state `s` (SessionKvGeometry::cache_home's index, flyx_seq_layout's per-cache
// arrays'): its place among the description's K/V states that are not a drafter's; -1 for any other state.
int target_cache_ordinal(const flyx_model_desc& d, int s) {
  const auto target_kv = [&](int j) { return d.states[j].kind == FLYX_STATE_KV && !d.states[j].draft; };
  if (s < 0 || s >= d.n_states || !target_kv(s)) return -1;
  int ordinal = 0;
  for (int j = 0; j < s; ++j) ordinal += target_kv(j) ? 1 : 0;
  return ordinal;
}

// Each DSA layer's selection on its steps (ResourceStep::kv_indexer, each distinct selection once): the native grouped
// indexer of one-token blocks keeping the layer's token_budget, whatever its cache's home, and the target cache it
// reads (indexed_cache).  A budget that keeps nothing (the backends refuse it) claims no saving.  A manifest without
// steps (the load's weight view) or refused states none.
void stamp_dsa_indexers(const flyx_model_desc& d, std::span<const int> mixers, ResourceManifest* m) {
  if (!m->refusal.empty() || m->steps.empty()) return;
  std::vector<int> spec_of(mixers.size(), -1), cache_of(mixers.size(), -1);
  for (size_t p = 0; p < mixers.size(); ++p) {
    const flyx_block& b = d.blocks[mixers[p]];
    if (b.kind != FLYX_BLOCK_ATTN || !has_dsa_indexer(b.attn)) continue;
    const KvIndexerSpec s = KvIndexerSpec::grouped_indexer_of_budget(1, b.attn.token_budget);
    if (!s.valid()) continue;
    spec_of[p] = native_indexer_id(m, s);
    cache_of[p] = target_cache_ordinal(d, b.attn.kv);
  }
  for (ResourceStep& st : m->steps) {
    if (st.kind != StepKind::layer || st.physical_layer < 0 || size_t(st.physical_layer) >= spec_of.size()) continue;
    const size_t p = size_t(st.physical_layer);
    if (spec_of[p] < 0) continue;
    st.kv_indexer = spec_of[p];
    st.indexed_cache = cache_of[p];
  }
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

    // The wide residual's READ and WRITE blocks the layer runs, stated with its mixer: a layer's dense
    // weights are one object, its mixer's and FFN's, as the backends pack a layer's blocks.
    uint64_t extra_bytes = 0;
    if (!spec.layer_extras.empty())
      for (int x : spec.layer_extras[i])
        extra_bytes += wide_residual_bytes(d, x, /*read_only=*/false,
                                           "decoder tree: layer " + lp +
                                               "'s extra block is not a wide residual's READ or WRITE");
    const auto add_extras = [&](ModuleNode& mixer) {
      if (extra_bytes > 0) ModelTreeBuilder::add_dense_weights(mixer, lp + " wide residual dense", extra_bytes);
    };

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
      const bool split = g.qkv < 0;  // q, k and v apart (read only then)
      ModelTreeBuilder::add_dense_weights(gn, lp + " gdn dense",
                        node_bytes(d, {g.norm.w, g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias,
                                       g.out_norm.w, g.rule == FLYX_GDN_RULE_SSM ? g.conv_b : -1,
                                       g.rule == FLYX_GDN_RULE_SSM ? g.D : -1, split ? g.q : -1, split ? g.k : -1,
                                       split ? g.v : -1},
                                   spec.mixers[i]));
      add_extras(gn);
      gn.scratch_fn = layer_ws;
      layer.children.push_back(std::move(gn));
    } else if (mb.kind == FLYX_BLOCK_ATTN) {
      const auto& a = mb.attn;
      // A QSA indexer (Qwen4Exp's) selects groups of keys this tree does not size; its model builds its own tree.
      if (a.has_indexer && !has_dsa_indexer(a))
        throw std::invalid_argument("decoder tree: layer " + lp + "'s attention has a QSA indexer");
      const bool dsa = has_dsa_indexer(a);
      ModuleNode an = tb.make_node(lp + ".attn", ModuleKind::attention, p);
      an.dims.hidden = a.hidden;
      an.dims.n_heads = a.n_heads;
      an.dims.n_kv = a.n_kv;
      an.dims.head_dim = a.head_dim;
      an.dims.sliding_window = a.window;
      if (dsa) {
        // DSA: one-token groups, the layer's token_budget of them kept (DecoderTree::manifest stamps the
        // same selection on the layer's steps).
        an.dims.qsa_index_heads = a.index_heads;
        an.dims.qsa_index_dim = a.index_dim;
        an.dims.qsa_group = 1;
        an.dims.qsa_keep = KvIndexerSpec::grouped_indexer_of_budget(1, a.token_budget).keep_blocks;
      }
      ModelTreeBuilder::add_dense_weights(an, lp + " attn dense",
                        node_bytes(d, {a.norm.w, a.q, a.k, a.v, a.o, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b, a.o_b,
                                       a.sinks, a.has_post_norm ? a.post_norm.w : -1,
                                       a.gate == FLYX_GATE_SEPARATE ? a.gate_w : -1,
                                       dsa ? a.index_q : -1, dsa ? a.index_k : -1, dsa ? a.index_w : -1,
                                       dsa ? a.index_q_in.w : -1, dsa ? a.index_q_in.b : -1,
                                       dsa ? a.index_k_out.w : -1, dsa ? a.index_k_out.b : -1},
                                   spec.mixers[i]));
      add_extras(an);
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

    if (spec.ffns[i] < 0) {  // a mixer alone (Nemotron-H's before an attention, NemoChonk's M blocks)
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
      // Latent experts: the projections to and from the latent width and the routed sum's norm.
      if (e.latent > 0) own += node_bytes(d, {e.latent_down, e.latent_up, e.latent_norm.w}, -1);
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
  // own adapter is carved and pinned with it, and the wide residual's READ the head's
  // step runs first (NemoChonk's) joins it.
  const bool tied = has_head && spec.pass.tied;
  const uint64_t head_adapter_bytes = has_head ? as::block_bytes(d, head) : 0;
  uint64_t head_extra_bytes = 0;
  for (int x : spec.head_extras)
    head_extra_bytes += wide_residual_bytes(d, x, /*read_only=*/true,
                                            "decoder tree: the head's extra block is not a wide residual's READ");
  root.children.push_back(tb.make_head(d.hidden, vocab_out,
                                       (tied ? 0 : align256(spec.pass.head_bytes)) + head_norm_bytes +
                                           head_adapter_bytes + head_extra_bytes,
                                       tied, ws.q8_parts, head_dt, head_ws));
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
  const ModuleNode* t = nullptr;
  if (o.force_q8_workspace) {
    std::call_once(q8_once_, [&] {
      DecoderTreeSpec q8 = spec;
      q8.force_q8 = true;
      q8_tree_ = build_decoder_tree(d, q8);
    });
    t = &q8_tree_;
  } else {
    t = tree(d, spec);
  }
  GeneratedManifest gen = generate_tree_manifest(*t, request, o, /*hooks=*/nullptr);
  stamp_dsa_indexers(d, spec.mixers, &gen.manifest);
  return gen;
}

}  // namespace flyx::models::common
