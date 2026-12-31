// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' blocks bound, which blocks of a description are a drafter's, and the precision their weights take.
#include "backends/common/target_stacks.h"
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/regions/layers.h"
#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/target_blocks.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <initializer_list>

namespace flyx::cuda {

namespace {

template <class Block>
DFlashLayer dflash_layer_core(WeightLoader& L, const Block& b, DraftQuant dq) {
  DFlashLayer l;
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  l.q_norm = norm(L, b.q_norm);
  l.k_norm = norm(L, b.k_norm);
  l.w_qkv = L.lin_stack_quant({b.q, b.k, b.v}, dq);
  l.w_o = L.lin_quant(b.o, dq);
  l.w_gu = L.lin_stack_quant({b.gate, b.up}, dq);
  l.w_down = L.lin_quant(b.down, dq);
  return l;
}

Eagle4Block init_eagle4_meta(const flyx_eagle4_block& b) {
  Eagle4Block e;
  e.hidden = b.hidden;
  e.n_taps = b.n_taps;
  e.target_hidden = b.target_hidden;
  e.window = b.window;
  e.vocab = b.vocab;
  e.cand_rank = b.cand_rank;
  e.n_cands = b.n_cands;
  e.embed = b.embed;
  e.attn.hidden = b.hidden;
  e.attn.nh = b.n_heads;
  e.attn.nkv = b.n_kv;
  e.attn.hd = b.head_dim;
  e.attn.rot = b.head_dim;
  e.attn.theta = b.theta;
  e.mlp.hidden = b.hidden;
  e.mlp.inter = b.inter;
  return e;
}

template <class Block>
DFlashBlock init_dflash_header(const Block& b, int target_hidden) {
  DFlashBlock f;
  f.hidden = b.hidden;
  f.nh = b.n_heads;
  f.nkv = b.n_kv;
  f.hd = b.head_dim;
  f.inter = b.inter;
  f.theta = b.theta;
  f.block = b.block;
  f.window = b.window;
  f.n_taps = b.n_taps;
  f.target_hidden = target_hidden;
  f.embed = b.embed;
  f.head = b.head;
  f.first_layer = b.first_layer;
  f.n_layers = b.layers;
  return f;
}

// What DFlash2's block and DSpine's bind alike (`title` names the drafter in refusals; layer(j): its layer block j,
// checked against the block): its dimensions, rotary, window, taps, embedding, head and layers, fc and norms, and its
// context: every layer's k|v in one GEMM, their k norms side by side, its binary16 cache.
template <class Block, class LayerOf>
DFlashBlock block_common(WeightLoader& L, const flyx_model_desc& d, const Block& b, const StateMap& sm, DraftQuant dq,
                         int layer_kind, const char* title, LayerOf layer) {
  const std::string t = title;
  expect(b.window >= 0, "a " + t + " window below zero");
  DFlashBlock f = init_dflash_header(b, d.hidden);
  f.mask_token = b.mask_token;
  rope_register(f.theta, f.hd);  // its layers' and its context keys' rotary factors, once
  f.fc = L.lin_quant(b.fc, dq);
  f.hidden_norm = norm(L, b.hidden_norm);
  f.norm = norm(L, b.norm);
  std::vector<int> ctx, kn;
  double eps = 0;
  for (int j = 0; j < b.layers; ++j) {
    expect(b.first_layer >= 0 && b.first_layer + j < d.n_blocks && d.blocks[b.first_layer + j].kind == layer_kind,
           t + " layers are not its layer blocks");
    const auto& l = layer(j);
    ctx.push_back(l.k);
    ctx.push_back(l.v);
    kn.push_back(l.k_norm.w);
    expect(l.k_norm.offset == 0.0 && (j == 0 || l.k_norm.eps == eps), t + " context k norms: plain weights, one eps");
    eps = l.k_norm.eps;
  }
  int rows = 0;
  f.ctx = L.lin_stack_quant(ctx, dq, &rows);
  expect(rows == f.ctx_width(), t + " context k|v rows do not match its dimensions");
  f.k_norms = {L.vecs(kn), 0.f, float(eps)};
  f.kv = state_of(sm.kv, b.kv, "K/V");
  const KvSpec& k = L.model()->states.kv[size_t(f.kv)];
  expect(k.layers == f.layers() && k.nkv == f.nkv && k.hd == f.hd, t + " context cache differs from its layers");
  expect(!k.scaled() || dflash_kv_scaled_supported(L.model()->opt.kernels, f.nh, f.nkv, f.hd, f.window, k.fmt),
         t + " context cache scaled format is not supported for its shape or options");
  return f;
}

// A [rows, cols] matrix transposed, [cols, rows] bf16 on the device (from bf16 values: no rounding).
bf16* transposed(WeightLoader& L, int w, int rows, int cols) {
  if (L.measuring()) {
    return L.model()->alloc<bf16>(size_t(rows) * size_t(cols));
  }
  const std::vector<float> f = L.host_f32(w);
  expect(f.size() == size_t(rows) * size_t(cols), "a matrix to transpose of another size");
  std::vector<uint16_t> t(f.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) t[size_t(c) * rows + r] = float_to_bf16(f[size_t(r) * cols + c]);  // exact
  bf16* out = L.model()->alloc<bf16>(t.size());
  L.copy_to_dst(out, t.data(), t.size() * sizeof(uint16_t));
  return out;
}

DSparkBlock init_dspark_meta(const flyx_dspark_block& b) {
  DSparkBlock f;
  f.hidden = b.hidden;
  f.nh = b.n_heads;
  f.nkv = b.n_kv;
  f.hd = b.head_dim;
  f.inter = b.inter;
  f.theta = b.theta;
  f.softcap = b.softcap;
  f.block = b.block;
  f.n_taps = b.n_taps;
  f.markov_rank = b.markov_rank;
  f.vocab_out = b.vocab_out;
  f.embed = b.embed;
  f.head = b.head;
  f.first_layer = b.first_layer;
  f.n_layers = b.layers;
  return f;
}

StackForm linear_format(const flyx_model_desc& d, int w, bool packed_blocks) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return StackForm::dense;
  const StackForm form = flyx::backends::weight_form(d.weights[w]);
  if (form != StackForm::blocks) return form;
  const auto& t = *d.weights[w].t;
  if (packed_blocks && (t.ndim == 2 || t.ndim == 3)) {
    const int64_t k = t.shape[t.ndim - 1];
    if (k > 0 && k <= INT_MAX && blocks_supported(t.dtype, int(k))) return StackForm::blocks;
  }
  return StackForm::dense;
}

// Under draft_weights=auto a sequential drafter with a width of its own (a kv-shared MTP block's hidden, beside its
// target's) keeps its float linears as stored, beside any target, where it is this wide or narrower; a wider one
// takes MTP's NVFP4.  Gemma 4's assistants (flyx bench MODEL.gguf --prompts SET -n 256 --drafter mtp --drafter-file
// ASSISTANT --no-lookup, as stored against --backend-opt draft_weights=nvfp4, A B B A; GSM8K, MATH-500, HumanEval,
// MBPP, MT-Bench and chat; an RTX PRO 6000 and an H100, driver 620.70.06): the 256-wide ones (E2B's beside E2B BF16
// and Q4_K_M, E4B's beside E4B BF16) 2-10% faster as stored on every set on both GPUs, NVFP4 costing them 8% of their
// tokens a round; the 1024-wide ones (12B's beside 12B BF16, 31B's beside 31B Q8_0) as fast or up to 6% faster in
// NVFP4 on GSM8K and chat, as many tokens a round within 1.5% (eb4de268d).  Not MTP's: an MTP layer has no
// width of its own (its fc and its ring are its target's), so only a test model's is narrow, and none was measured.
constexpr int kNarrowSequentialDrafterWidth = 512;

}  // namespace

DFlashLayer dflash_layer(WeightLoader& L, const flyx_dflash2_layer_block& b, DraftQuant dq) {
  DFlashLayer l = dflash_layer_core(L, b, dq);
  if (b.attn_conv_proj >= 0 || b.mlp_conv_proj >= 0 || b.attn_conv_base >= 0 || b.mlp_conv_base >= 0) {
    expect(b.attn_conv_proj >= 0 && b.mlp_conv_proj >= 0 && b.attn_conv_base >= 0 && b.mlp_conv_base >= 0,
           "a DFlash2 layer with some of its convolutions");
    l.attn_proj = L.lin_quant(b.attn_conv_proj, dq);
    l.mlp_proj = L.lin_quant(b.mlp_conv_proj, dq);
    l.attn_base = L.vec(b.attn_conv_base);
    l.mlp_base = L.vec(b.mlp_conv_base);
  }
  return l;
}

DFlashBlock dflash(WeightLoader& L, const flyx_model_desc& d, const flyx_dflash2_block& b, const StateMap& sm,
                   DraftQuant dq, bool skip_selector_codebooks) {
  DFlashBlock f = block_common(L, d, b, sm, dq, FLYX_BLOCK_DFLASH2_LAYER, "DFlash2", [&](int j) -> const auto& {
    const auto& l = d.blocks[b.first_layer + j].dflash2_layer;
    expect((l.attn_conv_proj >= 0) == (b.conv_taps > 0), "DFlash2 layer convolutions differ from its conv_taps");
    return l;
  });
  expect(std::isfinite(b.softcap) && b.softcap >= 0.f, "a DFlash2 softcap out of range");
  expect(b.softcap_mode == FLYX_DFLASH2_SOFTCAP_BEFORE || b.softcap_mode == FLYX_DFLASH2_SOFTCAP_AFTER,
         "unsupported DFlash2 softcap mode");
  f.softcap = b.softcap;
  f.softcap_mode = b.softcap_mode;
  f.causal = b.causal != 0;  // ABI 80
  f.embed_raw = b.embed_raw != 0;  // ABI 133
  f.conv_taps = b.conv_taps;
  f.conv_group = b.conv_group;
  f.sel_rank = b.sel_rank;
  f.sel_topk = b.sel_topk;
  // ABI 52: without a selector (sel_rank 0) its weights are -1: the walk takes the head's candidates by their logits.
  expect(b.sel_rank > 0 || (b.sel_pred < 0 && b.sel_succ < 0 && b.sel_hid < 0), "selector weights of no selector");
  if (b.sel_rank > 0 && !skip_selector_codebooks) {
    f.sel_pred = L.mat(b.sel_pred);
    f.sel_succ = L.mat(b.sel_succ);
  }
  expect(b.draft_from == 0 || b.draft_from == 1, "a block drafter's first drafting row is the anchor's or the next");
  f.draft_from = b.draft_from;
  if (b.sel_hid >= 0) f.sel_hid = L.lin_quant(b.sel_hid, dq);
  else if (b.sel_rank > 0)  // a unit gate
    f.unit_hid = L.put(std::vector<float>(size_t(FLYX_MAX_ROWS) * b.sel_rank, 1.f));
  return f;
}

// A DSpine layer: DFlash2's without the convs, the bridge's read and write (bf16).
DFlashLayer dspine_layer(WeightLoader& L, const flyx_dspine_layer_block& b, DraftQuant dq) {
  DFlashLayer l = dflash_layer_core(L, b, dq);
  l.read = Lin{L.mat(b.read)};
  l.write = Lin{L.mat(b.write)};
  return l;
}

// DSpine: DFlash2's block (its context the same), sel_topk its walk's candidates, and its bridge.
DFlashBlock dspine(WeightLoader& L, const flyx_model_desc& d, const flyx_dspine_block& b, const StateMap& sm,
                   DraftQuant dq) {
  DFlashBlock f = block_common(L, d, b, sm, dq, FLYX_BLOCK_DSPINE_LAYER, "DSpine",
                               [&](int j) -> const auto& { return d.blocks[b.first_layer + j].dspine_layer; });
  f.sel_topk = b.topk;
  f.causal = true;
  // the walk scales the candidates' head rows by the final norm's weight alone (k_dspine_heads)
  expect(f.norm.offset == 0.f, "a DSpine final norm with an offset");
  int rows = 0;
  DSpineBridge& g = f.dspine;
  g.code = b.code;
  g.rank = b.rank;
  g.eps = float(b.bridge_eps);
  g.codebook = L.mat(b.codebook);
  g.packed = Lin{L.stack({b.gate, b.pred, b.prev}, &rows)};
  expect(rows == 3 * b.rank, "DSpine gate | pred | prev rows do not match its rank");
  g.pv = Lin{g.packed.w + size_t(b.rank) * size_t(b.code)};
  g.gate_bias = L.vec(b.gate_bias);
  g.write_t = Lin{transposed(L, d.blocks[b.first_layer + b.layers - 1].dspine_layer.write, b.hidden, b.rank)};
  expect(b.float_weights == FLYX_DRAFT_WEIGHTS_AUTO || b.float_weights == FLYX_DRAFT_WEIGHTS_Q8 ||
             b.float_weights == FLYX_DRAFT_WEIGHTS_NVFP4,
         "a DSpine drafter's weights beside a float target: the backend's own, Q8_0 or NVFP4");
  return f;
}

// EAGLE-4's layer as Eagle4Block runs it: its q|k|v stacked over the 2 hidden of a step's input (no norm of the
// attention's own, no q/k norms, rotary on every dim), gate|up, its norms, fc, its own head (bf16: the candidates are
// scored on its rows) and the candidate head's two factors (bf16: the rough scores' order is all they are for).
Eagle4Block eagle4(WeightLoader& L, const flyx_model_desc& d, const flyx_eagle4_block& b, const StateMap& sm,
                   DraftQuant dq) {
  expect(b.n_taps >= 1 && b.n_taps <= FLYX_EAGLE4_MAX_TAPS && b.target_hidden == d.hidden && b.hidden == d.hidden &&
             b.window >= 0 && b.vocab > 0 && b.vocab <= d.vocab && b.cand_rank > 0 && b.n_cands > 0 &&
             b.n_cands <= b.vocab,
         "EAGLE-4 dimensions");
  Eagle4Block e = init_eagle4_meta(b);
  AttnBlock& a = e.attn;
  rope_register(a.theta, a.rot);
  int rows = 0;
  a.w_in = L.lin_stack_quant({b.q, b.k, b.v}, dq, &rows);
  expect(rows == a.n_in(), "EAGLE-4 q|k|v rows do not match its dimensions");
  a.w_out = L.lin_quant(b.o, dq);
  a.kv = state_of(sm.kv, b.kv, "K/V");
  MlpBlock& f = e.mlp;
  f.norm = norm(L, b.post_norm);
  f.w_gu = L.lin_stack_quant({b.gate, b.up}, dq, &rows);
  expect(rows == 2 * f.inter, "EAGLE-4 gate|up rows do not match its dimensions");
  f.w_down = L.lin_quant(b.down, dq);
  for (int i = 0; i < b.n_taps; ++i) e.fc_norm[i] = norm(L, b.fc_norm[i]);
  e.in_norm = norm(L, b.in_norm);
  e.hidden_norm = norm(L, b.hidden_norm);
  e.norm = norm(L, b.norm);
  e.fc = L.lin_quant(b.fc, dq);
  e.cand_down = L.lin_quant(b.cand_down, DraftQuant::kNone);
  e.cand_up = L.lin_quant(b.cand_up, DraftQuant::kNone);
  e.head = L.lin_quant(b.head, DraftQuant::kNone).w;
  expect(e.head && e.cand_down.w && e.cand_up.w, "EAGLE-4's head and candidate head in bf16");
  return e;
}

// A DSpark layer; its linears stream-quantized to `dq` as DFlash2's are (a file in GGML blocks keeps them unless
// nvfp4 is asked for and smaller).  Its block's Markov head and joint projection stay as stored: the head's 1-bit
// copy is made of them (pack_sign_heads.cpp, build_sign_head_into).
DSparkLayer dspark_layer(WeightLoader& L, const flyx_dspark_layer_block& b, const StateMap& sm, DraftQuant dq) {
  DSparkLayer l;
  l.window = b.window;
  l.kv = state_of(sm.kv, b.kv, "K/V");
  KvSpec& k = L.model()->states.kv[size_t(l.kv)];
  expect(k.layers == 1, "DSpark layer cache must have 1 layer");
  // DSpark draft kernels (draft_ctx_kv / dspark_block_attention) read binary16 KV
  k.fmt = kv_storage::KvFormat::binary16;
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  l.q_norm = norm(L, b.q_norm);
  l.k_norm = norm(L, b.k_norm);
  l.k_ctx_norm = norm(L, b.k_ctx_norm);
  l.ctx_norm = norm(L, b.ctx_norm);
  if (L.can_stack({b.q, b.k, b.v})) {
    l.w_qkv = L.lin_stack_quant({b.q, b.k, b.v}, dq);
    l.stacked_qkv = true;
  } else {
    l.w_q = L.lin_quant(b.q, dq);
    l.w_k = L.lin_quant(b.k, dq);
    l.w_v = L.lin_quant(b.v, dq);
  }
  l.w_o = L.lin_quant(b.o, dq);
  if (L.can_stack({b.k_ctx, b.v_ctx})) {
    l.w_ctx_kv = L.lin_stack_quant({b.k_ctx, b.v_ctx}, dq);
    l.stacked_ctx_kv = true;
  } else {
    l.w_k_ctx = L.lin_quant(b.k_ctx, dq);
    l.w_v_ctx = L.lin_quant(b.v_ctx, dq);
  }
  if (L.can_stack({b.gate, b.up})) {
    l.w_gu = L.lin_stack_quant({b.gate, b.up}, dq);
    l.stacked_gu = true;
  } else {
    l.w_gate = L.lin_quant(b.gate, dq);
    l.w_up = L.lin_quant(b.up, dq);
  }
  l.w_down = L.lin_quant(b.down, dq);
  l.ctx_mix = L.vec(b.ctx_mix);
  return l;
}

DSparkBlock dspark(WeightLoader& L, const flyx_model_desc& d, const flyx_dspark_block& b, const StateMap& sm) {
  DSparkBlock f = init_dspark_meta(b);
  rope_register(f.theta, f.hd);
  for (int j = 0; j < b.layers; ++j)
    expect(b.first_layer >= 0 && b.first_layer + j < d.n_blocks &&
               d.blocks[b.first_layer + j].kind == FLYX_BLOCK_DSPARK_LAYER,
           "DSpark layers are not its layer blocks");
  f.tok_norm = norm(L, b.tok_norm);
  f.norm = norm(L, b.norm);
  f.markov_ctx_norm = norm(L, b.markov_ctx_norm);
  f.mask_embd = L.vec(b.mask_embd);
  f.markov_ctx_mix = L.vec(b.markov_ctx_mix);
  if (L.packable(b.markov_w1)) f.markov_w1_blk = L.pack(b.markov_w1);
  else f.markov_w1 = L.mat(b.markov_w1);
  f.markov_w2 = L.lin(b.markov_w2);
  if (b.markov_w2_b >= 0) f.markov_w2_b = L.vec(b.markov_w2_b);
  f.joint_proj = L.lin(b.joint_proj);
  f.joint_proj_b = L.vec(b.joint_proj_b);
  for (int j = 0; j < b.layers; ++j) {
    const int lkv = state_of(sm.kv, d.blocks[b.first_layer + j].dspark_layer.kv, "K/V");
    const KvSpec& k = L.model()->states.kv[size_t(lkv)];
    expect(k.layers == 1 && k.nkv == f.nkv && k.hd == f.hd, "DSpark layer context cache differs from its dims");
  }
  expect(b.ring >= 0 && b.ring < d.n_states && sm.ring[size_t(b.ring)], "DSpark names no hidden ring state");
  return f;
}

std::vector<char> mtp_part_blocks_of(const flyx_model_desc& d) {
  std::vector<char> out(size_t(std::max(d.n_blocks, 0)), 0);
  int target_embed = -1, target_head = -1;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (target_embed < 0 && d.blocks[i].kind == FLYX_BLOCK_EMBED) target_embed = i;
    if (target_head < 0 && d.blocks[i].kind == FLYX_BLOCK_HEAD) target_head = i;
  }
  auto is = [&](int j, int kind) { return j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind; };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MTP) continue;
    const flyx_mtp_block& t = b.mtp;
    if (!is(t.embed, FLYX_BLOCK_EMBED) || !is(t.head, FLYX_BLOCK_HEAD) || !is(t.attn, FLYX_BLOCK_ATTN) ||
        !(is(t.mlp, FLYX_BLOCK_MLP) || is(t.mlp, FLYX_BLOCK_MOE)))
      continue;
    if (t.has_hc && (!is(t.hc_attn, FLYX_BLOCK_HC) || !is(t.hc_ffn, FLYX_BLOCK_HC) || !is(t.hc_head, FLYX_BLOCK_HC)))
      continue;
    for (int j : {i, t.attn, t.mlp}) out[size_t(j)] = 1;
    if (const int beside = flyx::interfaces::mtp_beside_mlp(d, t); beside >= 0) out[size_t(beside)] = 1;
    if (t.has_hc) {
      for (int j : {t.hc_attn, t.hc_ffn, t.hc_head}) out[size_t(j)] = 1;
    }
    if (t.embed != target_embed) out[size_t(t.embed)] = 1;
    if (t.head != target_head) out[size_t(t.head)] = 1;
  }
  return out;
}

int mtp_routed_moe_block(const flyx_model_desc& d) {
  const std::vector<char> parts = mtp_part_blocks_of(d);
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MTP || !parts[size_t(i)] || !d.blocks[i].mtp.expert_layer) continue;
    const int mb = d.blocks[i].mtp.mlp;
    const flyx_moe_block& f = d.blocks[mb].moe;
    if (d.blocks[mb].kind == FLYX_BLOCK_MOE && f.n_experts > 0 && f.top_k > 0) return mb;
  }
  return -1;
}

bool is_block_drafter_kind(int k) {
  return k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DFLASH2_LAYER || k == FLYX_BLOCK_DSPINE ||
         k == FLYX_BLOCK_DSPINE_LAYER || k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_DSPARK_LAYER ||
         k == FLYX_BLOCK_EAGLE4;
}

std::vector<char> drafter_blocks(const flyx_model_desc& d) {
  std::vector<char> out = flyx::interfaces::drafter_layer_blocks(d);
  auto need = [&](int owner, int j, std::initializer_list<int> kinds, const char* what) {
    expect(j >= 0 && j < d.n_blocks && std::count(kinds.begin(), kinds.end(), d.blocks[j].kind) > 0,
           "block " + std::to_string(owner) + " names no " + what + " block");
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      out[size_t(i)] = 1;
      need(i, b.mtp.attn, {FLYX_BLOCK_ATTN}, "attention");
      need(i, b.mtp.mlp, {FLYX_BLOCK_MLP, FLYX_BLOCK_MOE}, "MLP or MoE");
      if (b.mtp.has_hc) {
        need(i, b.mtp.hc_attn, {FLYX_BLOCK_HC}, "HC attn");
        need(i, b.mtp.hc_ffn, {FLYX_BLOCK_HC}, "HC ffn");
        need(i, b.mtp.hc_head, {FLYX_BLOCK_HC}, "HC head");
      }
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {  // its layers beside MTP's; its head with the target's (Pass 1)
      const auto& g = b.kv_shared_mtp;
      expect(g.layers >= 1 && g.first_layer >= 0 && int64_t(g.first_layer) + 2 * int64_t(g.layers) <= d.n_blocks,
             "the kv-shared MTP drafter names layers past the blocks");
      out[size_t(i)] = 1;
      for (int j = 0; j < g.layers; ++j) {
        need(i, g.first_layer + 2 * j, {FLYX_BLOCK_ATTN}, "attention");
        need(i, g.first_layer + 2 * j + 1, {FLYX_BLOCK_MLP}, "MLP");
      }
    }
  }
  for (size_t i = 0; i < out.size(); ++i)
    if (is_block_drafter_kind(d.blocks[i].kind)) out[i] = 1;
  return out;
}

StackForm target_quant(const flyx_model_desc& d, const std::vector<char>& is_draft, bool packed_blocks) {
  StackForm result = StackForm::dense;
  auto format = [&](int w) { return linear_format(d, w, packed_blocks); };
  auto saw = [&](StackForm q) {
    if (q == StackForm::fp4 || result == StackForm::dense) result = q;
  };
  auto linears = [&](std::initializer_list<int> ws) {
    for (int w : ws) saw(format(w));
  };
  auto stack = [&](std::initializer_list<int> ws) {
    saw(flyx::backends::stack_form(d.weights, d.n_weights, ws, format));
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    if (is_draft[size_t(i)]) continue;
    const auto& b = d.blocks[i];
    flyx::backends::for_each_target_stack(b, stack);
    if (b.kind == FLYX_BLOCK_MLP) {
      linears({b.mlp.down});
    } else if (b.kind == FLYX_BLOCK_ATTN) {
      linears({b.attn.o});
      if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) linears({b.attn.index_q});  // in no stack
    } else if (b.kind == FLYX_BLOCK_GDN) {
      linears({b.gdn.out});
    } else if (b.kind == FLYX_BLOCK_MOE) {
      const auto& e = b.moe;
      if (e.gate_up < 0)
        linears({e.gate, e.up, e.down, e.router});
      else
        linears({e.gate_up, e.down, e.router});
      if (e.has_shared) linears({e.shared_down});
      if (e.latent > 0) linears({e.latent_down, e.latent_up});
      if (e.loop_rank > 0) linears({e.loop_ctrl_down, e.loop_ctrl_gain, e.loop_ctrl_forget});
    } else if (b.kind == FLYX_BLOCK_REL_ATTN) {
      // The binder splits q|gate|rel and loop gain|forget when their formats differ.
      const auto& r = b.rel_attn;
      linears({r.q, r.gate, r.rel, r.k, r.v, r.o, r.sink_proj, r.k_conv_proj, r.v_conv_proj});
      if (r.loop_rank > 0)
        for (int j = 0; j < 3; ++j) linears({r.loop_ctrl_down[j], r.loop_ctrl_gain[j], r.loop_ctrl_forget[j]});
    }
  }
  return result;
}

DraftQuants resolve_draft_quant(const flyx_model_desc& d, interfaces::DraftWeightsMode mode, StackForm tq) {
  using Mode = interfaces::DraftWeightsMode;
  if (mode != Mode::kAuto) {
    const DraftQuant q = mode == Mode::kNvfp4 ? DraftQuant::kNvfp4
                         : mode == Mode::kQ8    ? DraftQuant::kQ8
                                                : DraftQuant::kNone;
    return {q, q, q, q, q};
  }
  const DraftQuant block = tq == StackForm::fp4      ? DraftQuant::kNvfp4
                           : tq == StackForm::blocks ? DraftQuant::kQ8
                                                     : DraftQuant::kNone;
  DraftQuants q{DraftQuant::kNvfp4, block, block, block, block};
  // The kv-shared MTP drafter's float linears (its layers take q.mtp) beside any target: what its block asks for (as
  // stored, Q8_0 or NVFP4), else as stored where narrow (kNarrowSequentialDrafterWidth), MTP's NVFP4 where wider.
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_KV_SHARED_MTP) continue;
    const flyx_kv_shared_mtp_block& g = d.blocks[i].kv_shared_mtp;
    if (g.float_weights == FLYX_DRAFT_WEIGHTS_EXACT ||
        (g.float_weights == FLYX_DRAFT_WEIGHTS_AUTO && g.hidden <= kNarrowSequentialDrafterWidth))
      q.mtp = DraftQuant::kNone;
    else if (g.float_weights == FLYX_DRAFT_WEIGHTS_Q8)
      q.mtp = DraftQuant::kQ8;
  }
  if (block == DraftQuant::kNone) {
    q.dspine = q.eagle4 = DraftQuant::kNvfp4;
    for (int i = 0; i < d.n_blocks; ++i) {
      const flyx_block& b = d.blocks[i];
      // ABI 55 descriptors can also request Q8 explicitly beside a float target.
      if (b.kind == FLYX_BLOCK_DSPINE && b.dspine.float_weights == FLYX_DRAFT_WEIGHTS_Q8) q.dspine = DraftQuant::kQ8;
      if (b.kind == FLYX_BLOCK_EAGLE4 && b.eagle4.float_weights == FLYX_DRAFT_WEIGHTS_Q8) q.eagle4 = DraftQuant::kQ8;
      if (b.kind != FLYX_BLOCK_DFLASH2) continue;
      // Ungated block projections (DFlash, DeepSpec's DSpark) use Q8 beside float target weights.
      if (b.dflash2.q8_weights || b.dflash2.sel_rank == 0 || b.dflash2.draft_from == 0)
        q.dflash = DraftQuant::kQ8;
    }
  }
  return q;
}

// Quantize floating-point Hyper-Connection projections (down, inject, up) to Q8_0 at load when enabled:
// hc_quant=0 (default) keeps file precision; hc_quant=1 forces Q8_0; hc_quant=auto (-1) enables Q8_0 on quantized
// models (packed GGML / NVFP4) while keeping pure float checkpoints exact. Ignored with blocks=bf16; K % 32 != 0
// tensors stay floating-point.
DraftQuant resolve_hc_quant(const BackendOptions& o, StackForm tq) {
  if (!o.packed_blocks || o.hc_quant == 0) return DraftQuant::kNone;
  if (o.hc_quant == 1 || tq != StackForm::dense) return DraftQuant::kQ8;
  return DraftQuant::kNone;
}

DraftQuant resolve_hc_quant(const flyx_model_desc& d, const std::vector<char>& draft, const BackendOptions& options) {
  return resolve_hc_quant(options, options.packed_blocks && options.hc_quant < 0
                                       ? target_quant(d, draft, options.packed_blocks)
                                       : StackForm::dense);
}

std::vector<const Lin*> drafter_lins(const flyx_bmodel* m, int block) {
  std::vector<const Lin*> out;
  if (block < 0) return out;
  if (const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(block)])) {
    const auto& a = std::get<AttnBlock>(m->blocks[size_t(t->attn)]);
    out = {&t->fc, &a.w_in, &a.w_out};
    if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)])) {
      out.push_back(&f->w_gu);
      out.push_back(&f->w_down);
    } else if (const auto* f = std::get_if<MoeBlock>(&m->blocks[size_t(t->mlp)])) {
      out.push_back(&f->router);
      if (f->shared_inter > 0) {
        out.push_back(&f->shared_gu);
        out.push_back(&f->shared_down);
      }
      if (f->latent > 0) {
        out.push_back(&f->latent_down);
        out.push_back(&f->latent_up);
      }
      if (const auto* beside = f->mlp >= 0 ? std::get_if<MlpBlock>(&m->blocks[size_t(f->mlp)]) : nullptr) {
        out.push_back(&beside->w_gu);
        out.push_back(&beside->w_down);
      }
    }
  } else if (const auto* d = std::get_if<DFlashBlock>(&m->blocks[size_t(block)])) {
    out = {&d->fc, &d->ctx, &d->sel_hid};
    for (int j = 0; j < d->layers(); ++j) {
      const auto& l = std::get<DFlashLayer>(m->blocks[size_t(d->first_layer + j)]);
      for (const Lin* x : {&l.w_qkv, &l.w_o, &l.w_gu, &l.w_down, &l.attn_proj, &l.mlp_proj}) out.push_back(x);
    }
  } else if (const auto* e = std::get_if<Eagle4Block>(&m->blocks[size_t(block)])) {
    out = {&e->fc, &e->attn.w_in, &e->attn.w_out, &e->mlp.w_gu, &e->mlp.w_down};
  } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&m->blocks[size_t(block)])) {
    out = {&g->pre_proj, &g->post_proj};
    for (int j = 0; j < g->layers; ++j) {
      const auto& a = std::get<AttnBlock>(m->blocks[size_t(g->first_layer + 2 * j)]);
      const auto& f = std::get<MlpBlock>(m->blocks[size_t(g->first_layer + 2 * j + 1)]);
      for (const Lin* x : {&a.w_in, &a.w_out, &f.w_gu, &f.w_down}) out.push_back(x);
    }
  } else if (const auto* d = std::get_if<DSparkBlock>(&m->blocks[size_t(block)])) {
    for (int j = 0; j < d->layers(); ++j) {
      const auto& l = std::get<DSparkLayer>(m->blocks[size_t(d->first_layer + j)]);
      for (const Lin* x : {&l.w_qkv, &l.w_q, &l.w_k, &l.w_v, &l.w_o, &l.w_ctx_kv, &l.w_k_ctx, &l.w_v_ctx, &l.w_gu,
                           &l.w_gate, &l.w_up, &l.w_down})
        out.push_back(x);
    }
  }
  return out;
}

const char* held_precision(const std::vector<const Lin*>& lins) {
  int nvfp4 = 0, q8 = 0, exact = 0;
  for (const Lin* l : lins) {
    if (l->q) {
      ++nvfp4;
    } else if (l->packed()) {
      const bool all_q8 = std::all_of(l->blk.begin(), l->blk.end(),
                                      [](const BlockMat& b) { return b.dtype == FLYX_DT_GGML_Q8_0; });
      ++(all_q8 ? q8 : exact);
    } else if (l->w) {
      ++exact;
    }
  }
  if (nvfp4 + q8 + exact == 0) return "";
  return nvfp4 >= q8 && nvfp4 >= exact ? "nvfp4" : q8 >= exact ? "q8" : "exact";
}

}  // namespace flyx::cuda
