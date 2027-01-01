// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The shared decoder tree (models/common/decoder_tree.h) on a model description made here, no file:
//  * layers in the order the caller gives (not the blocks'), each mixer by its kind, then its MLP; the embedding first,
//    the paged drafter before the head; ids in visiting order, the drafter's taken whether or not one is there;
//  * weights as a backend packs them (each tensor 256-aligned, a norm as float32, two pads), an adapter's added;
//  * K/V: a global attention layer's exact and 2-bit draft, a window layer's exact alone (binary16), a drafter's
//    exact (DFlash2's layers stacked in one state, honoring req.kv_format) at its window; none of the paged runtime's drafts where
//    the model's sessions keep their own copy (DecoderTreeSpec::paged_copy false: the Llama family's, gpt-oss's);
//  * routed experts (gpt-oss's: separate gate and up, biases): the layer's own weights and one expert group a
//    expert, their bytes the banks'; the workspace widened by the routed pairs;
//  * Gemma 4's layers: attention with a norm after o and v from k's projection, an MLP with a norm after down and the
//    layer's scalar, and experts beside such an MLP (26B-A4B's) with the router's input scale, a scale per expert and
//    norms after the experts and after their sum: every one of those weights in its layer's dense bytes (the MLP's
//    beside the experts in the experts' node); E2B's and E4B's: a layer on another's K/V holds q and o alone and no
//    cache, its steps reading the planes of the layer that writes them (never writing them), an MLP's per-layer stage
//    in its bytes, every layer's inputs of a row in the shared workspace; a per-layer MLP beside experts refused;
//  * an adapter of rank 4 sized as the backend pads it, to 8;
//  * one workspace every layer shares, widened by an adapter, a drafter and force_q8; the head's on a prompt's last
//    row, a round's every row;
//  * through the manifest generator: a prompt's tail chunk after 64K positions and a drafted round keep the tree's
//    bytes and order (drafter context before the head);
//  * a drafter's weights one object per part (a DFlash2 / DSpark block's shared weights, then each layer's), each
//    priced, read and placed on its own: DFlash2's context reads its shared part alone, DSpark's every part, a round
//    every part; a part kept resident is never pulled; the target embedding and head it reads are counted once;
//  * an MTP layer between hyper-connections as two drafter parts (its context part: MTP block, HC attention mix,
//    attention; its layer part: HC FFN mix, a dense MLP, HC head collapse), an MoE's router and experts in neither,
//    none for a plain MTP layer or one with a head of its own; its context step reads the context part alone, its
//    round both, the target's embedding and head counted once;
//  * what each draft step of a drafter that drafts a step at a time reads of its parts: an MTP layer's both whole,
//    but the routed experts its layer part holds by the share a row routes to; EAGLE-4's all but its tap projection
//    and of its head the candidates' rows; a KV-shared MTP's all but the head rows outside its best clusters; a
//    block drafter's parts none (its pass reads them once a round);
//  * NemoChonk's blocks: a layer without an FFN; a wide residual's READ and WRITE blocks among each layer's
//    dense bytes (a side read's where it has one, never the weight 0 the zeroed fields name) and the READ before the
//    head in the head object, any other block in their place refused; a gated delta product's q, k and v apart, its
//    updates, and its workspace at 1 and 3 updates beside an ungated MLP's (no gate half); DSA attention's indexer
//    weights and budget, its workspace (its key projection stacked with q, k and v as the backend stacks them), and
//    its selection on each step that reads its K/V through DecoderTree::manifest (each distinct selection once, the
//    target cache read), none in the load's weight view; latent squared-ReLU experts (gate -1,
//    MXFP4 banks) beside an ungated MLP; an MTP layer of those blocks (DSA attention, its side norm, latent experts and
//    the MLP beside them) as two drafter parts.
//  * QSA attention: its indexer's weights and norms, its selection in groups of several tokens and what a round reads
//    in place by it; its cache hosted by the session: no K/V object, the same selection, a pass wider than the ring
//    refused;
//  * a drafter cache the session keeps is no piece of a prompt's plan; one it binds to the paged slots is the
//    drafter's K and V planes, a use a layer in each step, its rows before a prompt valid layer by layer, and the
//    floor plan, a round's layout and a prompt's plan keep it on the card.
#include <algorithm>
#include <cmath>
#include <deque>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "models/drafters/drafter_tree.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using flyx::test::check;

namespace {

constexpr int H = 256, V = 512, I = 512, kHeads = 4, kKv = 2, kHd = 64;
constexpr flyx_norm kNoNorm{-1, 0, 0.0, 0.0};

// Tensors are bf16 [shape] whose data no one reads.
struct Desc {
  std::deque<flyx_tensor_view> tensors;  // weights point into it
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;
  std::vector<flyx_state> states;
  int w(std::initializer_list<int64_t> shape) {
    flyx_tensor_view t{};
    t.dtype = FLYX_DT_BF16;
    uint64_t n = 1;
    for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
    t.nbytes = 2 * n;
    tensors.push_back(t);
    weights.push_back({&tensors.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  }
  // A tensor of another format, `bytes` as stored.
  int w_of(int32_t dtype, std::initializer_list<int64_t> shape, uint64_t bytes) {
    const int wi = w(shape);
    tensors.back().dtype = dtype;
    tensors.back().nbytes = bytes;
    return wi;
  }
  flyx_norm norm(int n) { return {w({n}), 0, 0.0, 1e-6}; }
  flyx_vnorm layer_norm(int n) { return {FLYX_NORM_LAYER, w({n}), w({n}), 0, 0.0, 1e-6}; }
  int add(const flyx_block& b) {
    blocks.push_back(b);
    return int(blocks.size()) - 1;
  }
  int add_state(int kind, bool draft) {
    flyx_state s{};
    s.kind = kind, s.draft = draft ? 1 : 0, s.layers = 1;
    states.push_back(s);
    return int(states.size()) - 1;
  }
  // A drafter's K/V cache of `layers` stacked caches (the state models/drafters' draft_kv_state states).
  int draft_kv(int layers, int window) {
    flyx_state st{};
    st.kind = FLYX_STATE_KV, st.draft = 1, st.layers = layers, st.n_kv = kKv, st.head_dim = kHd, st.window = window;
    states.push_back(st);
    return int(states.size()) - 1;
  }
  flyx_model_desc view() const {
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.n_weights = int(weights.size());
    d.n_blocks = int(blocks.size());
    d.n_states = int(states.size());
    d.weights = weights.data();
    d.blocks = blocks.data();
    d.states = states.data();
    return d;
  }
};

struct Model {
  Desc d;
  std::vector<int> mixers, ffns;
  ModelPassLayers pass;
  int global_attn = -1;
  std::vector<std::vector<int>> extras;  // a layer's blocks before and after its mixer, then its FFN; empty: none
  std::vector<int> head_extras;
};

int attention(Desc& d, int window) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  flyx_attn_block& a = b.attn;
  a.hidden = H, a.n_heads = kHeads, a.n_kv = kKv, a.head_dim = kHd, a.rot_dim = kHd, a.gate = FLYX_GATE_AFTER_Q;
  a.norm = d.norm(H), a.q_norm = kNoNorm, a.k_norm = kNoNorm;
  a.q = d.w({2 * kHeads * kHd, H}), a.k = d.w({kKv * kHd, H}), a.v = d.w({kKv * kHd, H}), a.o = d.w({H, kHeads * kHd});
  a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
  a.window = window, a.kv = -1;
  return d.add(b);
}

int gdn(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  flyx_gdn_block& g = b.gdn;
  g.hidden = H, g.nk = 2, g.nv = 4, g.dk = 32, g.dv = 32, g.conv = 4;
  const int C = flyx_gdn_channels(&g);
  g.norm = d.norm(H), g.out_norm = d.norm(g.dv);
  g.qkv = d.w({C, H}), g.z = d.w({g.nv * g.dv, H}), g.b = d.w({g.nv, H}), g.a = d.w({g.nv, H});
  g.out = d.w({H, g.nv * g.dv}), g.conv_w = d.w({C, g.conv}), g.A_log = d.w({g.nv}), g.dt_bias = d.w({g.nv});
  g.state = -1;
  return d.add(b);
}

int mlp(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  b.mlp.hidden = H, b.mlp.inter = I, b.mlp.norm = d.norm(H);
  b.mlp.gate = d.w({I, H}), b.mlp.up = d.w({I, H}), b.mlp.down = d.w({H, I});
  return d.add(b);
}

// The embedding and a head tied to its table.
void add_pass(Model* m) {
  Desc& d = m->d;
  flyx_block e{};
  e.kind = FLYX_BLOCK_EMBED;
  e.embed.hidden = H, e.embed.vocab = V, e.embed.table = d.w({V, H}), e.embed.norm = kNoNorm;
  const int embed = d.add(e);
  flyx_block h{};
  h.kind = FLYX_BLOCK_HEAD;
  h.head.hidden = H, h.head.vocab = V, h.head.vocab_out = V, h.head.norm = d.norm(H), h.head.w = e.embed.table;
  const int head = d.add(h);
  m->pass = {embed, head, 2ull * V * H, 2ull * V * H, true};
}

// gpt-oss's routed experts: separate gate and up banks, the router's logit biases and the experts' biases.
constexpr int kOssExperts = 8, kOssTopK = 2;
int oss_moe(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  flyx_moe_block& m = b.moe;
  m.hidden = H, m.inter = I, m.n_experts = kOssExperts, m.top_k = kOssTopK, m.norm = d.norm(H);
  m.router = d.w({kOssExperts, H}), m.router_logit_b = d.w({kOssExperts}), m.router_bias = -1;
  m.gate_up = -1, m.gate = d.w({kOssExperts, I, H}), m.up = d.w({kOssExperts, I, H});
  m.down = d.w({kOssExperts, H, I});
  m.gate_b = d.w({kOssExperts, I}), m.up_b = d.w({kOssExperts, I}), m.down_b = d.w({kOssExperts, H});
  m.post_conv = m.res_query = m.sconv = -1;
  m.loop_ctrl_down = m.loop_ctrl_gain = m.loop_ctrl_forget = -1;
  m.shared_gate = m.shared_up = m.shared_down = m.shared_router = -1;
  return d.add(b);
}

// gpt-oss's layers: attention with sinks over a 128 window, then global, each before routed experts (or, `dense`, an
// MLP in their place).
void make_oss(Model* m, bool dense) {
  Desc& d = m->d;
  const int window = attention(d, 128);
  m->global_attn = attention(d, 0);
  for (int b : {window, m->global_attn}) d.blocks[size_t(b)].attn.sinks = d.w({kHeads});
  m->mixers = {window, m->global_attn};
  m->ffns = dense ? std::vector<int>{mlp(d), mlp(d)} : std::vector<int>{oss_moe(d), oss_moe(d)};
  add_pass(m);
}

// Four layers (GDN, attention, GDN, attention over a 128 window) whose blocks are made in another order, a tied head,
// and where asked an adapter of `lora_rank` on the global attention's q and a two-layer DFlash2 drafter tapping four
// layers (its taps wider than any layer's input).
void make(Model* m, int lora_rank, bool drafter) {
  Desc& d = m->d;
  const int f0 = mlp(d), f1 = mlp(d), f2 = mlp(d), f3 = mlp(d);
  const int window = attention(d, 128), g1 = gdn(d);
  m->global_attn = attention(d, 0);
  m->mixers = {gdn(d), m->global_attn, g1, window};
  m->ffns = {f3, f2, f1, f0};
  d.blocks[size_t(m->global_attn)].attn.kv = 0, d.blocks[size_t(window)].attn.kv = 1;  // in the layers' order
  add_pass(m);
  const int embed = m->pass.embed_block, head = m->pass.head_block;
  if (lora_rank > 0) {
    const int a = d.w({lora_rank, H}), b = d.w({2 * kHeads * kHd, lora_rank});
    d.blocks[size_t(m->global_attn)].attn.lora[FLYX_LIN_Q] = {a, b, lora_rank, 1.0f, -1, -1, 0, 0};
  }
  if (!drafter) return;
  flyx_block df{};
  df.kind = FLYX_BLOCK_DFLASH2;
  flyx_dflash2_block& x = df.dflash2;
  x.hidden = H, x.n_heads = kHeads, x.n_kv = kKv, x.head_dim = kHd, x.inter = I, x.block = 8, x.n_taps = 4;
  x.sel_rank = 4, x.draft_from = 1, x.embed = embed, x.head = head, x.window = 64;
  x.hidden_norm = d.norm(H), x.norm = d.norm(H), x.fc = d.w({H, 4 * H});
  x.sel_pred = x.sel_succ = x.sel_hid = -1;
  x.first_layer = int(d.blocks.size()) + 1, x.layers = 2, x.kv = d.draft_kv(x.layers, x.window);
  d.add(df);
  for (int i = 0; i < x.layers; ++i) {
    flyx_block l{};
    l.kind = FLYX_BLOCK_DFLASH2_LAYER;
    flyx_dflash2_layer_block& y = l.dflash2_layer;
    y.norm = d.norm(H), y.post_norm = d.norm(H), y.q_norm = kNoNorm, y.k_norm = kNoNorm;
    y.q = d.w({kHeads * kHd, H}), y.k = d.w({kKv * kHd, H}), y.v = d.w({kKv * kHd, H}), y.o = d.w({H, kHeads * kHd});
    y.gate = d.w({I, H}), y.up = d.w({I, H}), y.down = d.w({H, I});
    y.attn_conv_proj = y.attn_conv_base = y.mlp_conv_proj = y.mlp_conv_base = -1;
    d.add(l);
  }
}

// A two-layer DSpark drafter (a full and a 128-window layer) beside the model's blocks, tapping three layers.
void add_dspark(Model* m) {
  Desc& d = m->d;
  flyx_block b{};
  b.kind = FLYX_BLOCK_DSPARK;
  flyx_dspark_block& x = b.dspark;
  x.hidden = H, x.n_heads = kHeads, x.n_kv = kKv, x.head_dim = kHd, x.inter = I;
  x.block = 8, x.n_taps = 3, x.markov_rank = 16, x.vocab_out = V;
  x.embed = m->pass.embed_block, x.head = m->pass.head_block;
  x.tok_norm = d.norm(H), x.norm = d.norm(H), x.markov_ctx_norm = d.norm(H);
  x.mask_embd = d.w({x.block - 1, H}), x.markov_ctx_mix = d.w({x.n_taps});
  x.markov_w1 = d.w({V, x.markov_rank}), x.markov_w2 = d.w({V, x.markov_rank}), x.markov_w2_b = -1;
  x.joint_proj = d.w({3 * x.markov_rank, 2 * H + 2 * x.markov_rank}), x.joint_proj_b = d.w({3 * x.markov_rank});
  x.first_layer = int(d.blocks.size()) + 1, x.layers = 2, x.ring = -1;
  d.add(b);
  for (int i = 0; i < x.layers; ++i) {
    flyx_block l{};
    l.kind = FLYX_BLOCK_DSPARK_LAYER;
    flyx_dspark_layer_block& y = l.dspark_layer;
    y.window = i == 0 ? 0 : 128, y.kv = d.draft_kv(1, y.window);
    y.norm = d.norm(H), y.post_norm = d.norm(H), y.q_norm = kNoNorm, y.k_norm = kNoNorm;
    y.k_ctx_norm = d.norm(kHd), y.ctx_norm = d.norm(H);
    y.q = d.w({kHeads * kHd, H}), y.k = d.w({kKv * kHd, H}), y.v = d.w({kKv * kHd, H}), y.o = d.w({H, kHeads * kHd});
    y.k_ctx = d.w({kKv * kHd, H}), y.v_ctx = d.w({kKv * kHd, H}), y.ctx_mix = d.w({x.n_taps});
    y.gate = d.w({I, H}), y.up = d.w({I, H}), y.down = d.w({H, I});
    d.add(l);
  }
}

constexpr int kStreams = 4, kHcRank = 8, kExperts = 8, kExpertInter = 128;

int hc_block(Desc& d, int phase) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_HC;
  flyx_hc_block& h = b.hc;
  h.phase = phase, h.hidden = H, h.streams = kStreams, h.rank = kHcRank;
  h.down = d.w({kHcRank, kStreams * H}), h.up = d.w({kStreams * H, kHcRank});
  h.inject = phase == FLYX_HC_MIX ? d.w({kStreams, kStreams * H}) : -1;
  h.norm = d.norm(kStreams * H);
  return d.add(b);
}

int body_moe(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  flyx_moe_block& f = b.moe;
  f.hidden = H, f.inter = kExpertInter, f.n_experts = kExperts, f.top_k = 2, f.body_only = 1;
  f.norm = kNoNorm;
  f.router = d.w({kExperts, H}), f.router_bias = -1;
  f.gate_up = d.w({kExperts, 2 * kExpertInter, H}), f.down = d.w({kExperts, H, kExpertInter});
  f.gate = f.up = f.post_conv = f.res_query = f.sconv = f.gate_b = f.up_b = f.down_b = f.router_logit_b = -1;
  f.has_shared = 1, f.shared_inter = I;
  f.shared_gate = d.w({I, H}), f.shared_up = d.w({I, H}), f.shared_down = d.w({H, I}), f.shared_router = d.w({1, H});
  f.router_in = f.expert_scale = f.mlp = f.out_scale = -1;
  return d.add(b);
}

// An MTP layer beside the model's blocks: with hyper-connections (HC attention mix, attention, HC FFN mix, a dense MLP
// or an MoE body, HC head collapse) or without (attention and MLP, its own output norm), reading the model's embedding
// and head, or a head of its own.
struct MtpFixture {
  int block = -1, attn = -1, mlp = -1, hc_attn = -1, hc_ffn = -1, hc_head = -1, own_head = -1;
};
MtpFixture add_mtp(Model* m, bool hc, bool moe, bool own_head) {
  Desc& d = m->d;
  MtpFixture out;
  if (hc) out.hc_attn = hc_block(d, FLYX_HC_MIX);
  out.attn = attention(d, 0);
  if (hc) out.hc_ffn = hc_block(d, FLYX_HC_MIX);
  out.mlp = moe ? body_moe(d) : mlp(d);
  if (hc) out.hc_head = hc_block(d, FLYX_HC_COLLAPSE);
  if (own_head) {
    flyx_block h{};
    h.kind = FLYX_BLOCK_HEAD;
    h.head.hidden = H, h.head.vocab = V, h.head.vocab_out = V, h.head.norm = kNoNorm, h.head.w = d.w({V, H});
    out.own_head = d.add(h);
  }
  flyx_block b{};
  b.kind = FLYX_BLOCK_MTP;
  flyx_mtp_block& t = b.mtp;
  t.embed = m->pass.embed_block, t.head = own_head ? out.own_head : m->pass.head_block;
  t.attn = out.attn, t.mlp = out.mlp;
  t.norm_emb = d.norm(H), t.norm_hidden = d.norm(hc ? kStreams * H : H), t.norm = hc ? kNoNorm : d.norm(H);
  t.fc = d.w({H, 2 * H});
  t.ring = -1;
  t.has_hc = hc ? 1 : 0, t.hc_attn = out.hc_attn, t.hc_ffn = out.hc_ffn, t.hc_head = out.hc_head;
  out.block = d.add(b);
  return out;
}

// NemoChonk's blocks.  A wide residual's READ over kWide streams (`normed`: with its norm, else none: the
// READ before a head, whose own norm follows; `side`: with its side read) or WRITE.  Without a side read, side_weights
// and side_norm stay as built zeroed, naming weight 0, which the block does not read; so does a WRITE's norm.
constexpr int kWide = 3;
int wide_residual(Desc& d, int phase, bool side = false, bool normed = true) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_HC;
  flyx_hc_block& h = b.hc;
  h.phase = phase, h.hidden = H, h.streams = kWide;
  h.down = h.up = h.inject = -1;
  if (phase == FLYX_HC_READ) h.norm = normed ? d.norm(H) : kNoNorm;
  h.weights = d.w({kWide});
  h.retain = phase == FLYX_HC_WRITE ? d.w({kWide, kWide}) : -1;
  if (side) h.has_side = 1, h.side_weights = d.w({kWide}), h.side_norm = d.norm(H);
  return d.add(b);
}

// A gated delta product of `updates` delta steps a token, q, k and v apart (qkv -1).
constexpr int kGdpHeads = 4, kGdpDim = 32;
int gdp(Desc& d, int updates) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  flyx_gdn_block& g = b.gdn;
  g.hidden = H, g.nk = g.nv = kGdpHeads, g.dk = g.dv = kGdpDim, g.conv = 4, g.updates = updates;
  const int C = flyx_gdn_channels(&g);
  g.norm = d.norm(H), g.out_norm = d.norm(g.dv);
  g.qkv = -1;
  g.q = d.w({g.nk * g.dk, H}), g.k = d.w({updates * g.nk * g.dk, H}), g.v = d.w({updates * g.nv * g.dv, H});
  g.z = d.w({g.nv * g.dv, H}), g.b = d.w({updates * g.nv, H}), g.a = d.w({g.nv, H});
  g.out = d.w({H, g.nv * g.dv}), g.conv_w = d.w({C, g.conv}), g.A_log = d.w({g.nv}), g.dt_bias = d.w({g.nv});
  g.state = -1;
  return d.add(b);
}

// Attention whose lightning indexer (DSA) keeps `budget` positions, reading K/V state `kv`.
constexpr int kIndexHeads = 4, kIndexDim = 64;
int dsa_attention(Desc& d, int budget, int kv) {
  const int b = attention(d, 0);
  flyx_attn_block& a = d.blocks[size_t(b)].attn;
  a.gate = FLYX_GATE_NONE, a.q = d.w({kHeads * kHd, H}), a.kv = kv;
  a.has_indexer = 1, a.index_mode = FLYX_INDEX_DSA, a.index_key_bits = 16;
  a.index_heads = kIndexHeads, a.index_kv_heads = 1, a.index_dim = kIndexDim, a.group_size = 1;
  a.token_budget = budget, a.index_state = -1;
  a.index_q = d.w({kIndexHeads * kIndexDim, H}), a.index_k = d.w({kIndexDim, H}), a.index_w = d.w({kIndexHeads, H});
  a.index_q_norm = a.index_k_norm = kNoNorm;
  a.index_q_in = d.layer_norm(H), a.index_k_out = d.layer_norm(kIndexDim);
  return b;
}

// An ungated squared-ReLU MLP (FLYX_MOE_RELU2): up and down alone.
int relu2_mlp(Desc& d, int inter) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  flyx_mlp_block& f = b.mlp;
  f.hidden = H, f.inter = inter, f.norm = d.norm(H), f.act = FLYX_MOE_RELU2, f.act_limit = 8.0f;
  f.gate = -1, f.up = d.w({inter, H}), f.down = d.w({H, inter});
  return d.add(b);
}

// Latent experts: squared-ReLU experts (no gate) over kLatent-wide rows, their MXFP4 banks 17 bytes a 32 values, an
// ungated MLP (`beside`) on the same rows.
constexpr int kLatent = 128;
constexpr uint64_t kLatentBank = uint64_t(kExperts) * kExpertInter * kLatent / 32 * 17;
int latent_moe(Desc& d, int beside) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  flyx_moe_block& f = b.moe;
  f.hidden = H, f.inter = kExpertInter, f.n_experts = kExperts, f.top_k = 2, f.norm = d.norm(H);
  f.act = FLYX_MOE_RELU2, f.act_limit = 8.0f;
  f.router = d.w({kExperts, H}), f.router_bias = d.w({kExperts});
  f.gate = f.up = -1;  // gateless: gate_up their up alone
  f.gate_up = d.w_of(FLYX_DT_GGML_MXFP4, {kExperts, kExpertInter, kLatent}, kLatentBank);
  f.down = d.w_of(FLYX_DT_GGML_MXFP4, {kExperts, kLatent, kExpertInter}, kLatentBank);
  f.post_conv = f.res_query = f.sconv = f.gate_b = f.up_b = f.down_b = f.router_logit_b = -1;
  f.loop_ctrl_down = f.loop_ctrl_gain = f.loop_ctrl_forget = -1;
  f.shared_gate = f.shared_up = f.shared_down = f.shared_router = -1;
  f.router_in = f.expert_scale = f.out_scale = -1;
  f.has_mlp = 1, f.mlp = beside;
  f.latent = kLatent, f.latent_down = d.w({kLatent, H}), f.latent_up = d.w({H, kLatent});
  f.latent_norm = d.norm(kLatent);
  return d.add(b);
}

// A NemoChonk-like model: layers M (a gated delta product of 3 updates alone), ME (DSA attention keeping 64
// positions, then latent experts beside an ungated MLP, routed from the side rows of the FFN's READ), M- (DSA attention
// keeping 32, an ungated MLP) and M (DSA attention keeping 64 alone), each sublayer between a READ and a WRITE of the
// wide residual; a tied head after a READ without a norm.  States: the ME layer's K/V, a drafter's K/V, a GDN state,
// then the M- and last layer's K/V (target cache ordinals 0, -, -, 1 and 2).
struct Chonk {
  int dsa64 = -1, dsa32 = -1, dsa_last = -1, moe = -1, beside = -1, read_head = -1;
};
Chonk make_chonk(Model* m) {
  Desc& d = m->d;
  add_pass(m);
  Chonk c;
  const int kv_me = d.add_state(FLYX_STATE_KV, false);
  d.add_state(FLYX_STATE_KV, true);
  d.add_state(FLYX_STATE_GDN, false);
  const int kv_m = d.add_state(FLYX_STATE_KV, false), kv_last = d.add_state(FLYX_STATE_KV, false);
  const auto sublayer = [&] {
    return std::vector<int>{wide_residual(d, FLYX_HC_READ), wide_residual(d, FLYX_HC_WRITE)};
  };
  m->mixers.push_back(gdp(d, 3));
  m->ffns.push_back(-1);
  m->extras.push_back(sublayer());
  c.dsa64 = dsa_attention(d, 64, kv_me);
  c.beside = relu2_mlp(d, I);
  c.moe = latent_moe(d, c.beside);
  d.blocks[size_t(c.moe)].moe.routed_from_side = 1;
  m->mixers.push_back(c.dsa64);
  m->ffns.push_back(c.moe);
  m->extras.push_back(sublayer());
  for (int x : {wide_residual(d, FLYX_HC_READ, /*side=*/true), wide_residual(d, FLYX_HC_WRITE)})
    m->extras.back().push_back(x);
  c.dsa32 = dsa_attention(d, 32, kv_m);
  m->mixers.push_back(c.dsa32);
  m->ffns.push_back(relu2_mlp(d, I));
  m->extras.push_back(sublayer());
  for (int x : sublayer()) m->extras.back().push_back(x);
  c.dsa_last = dsa_attention(d, 64, kv_last);
  m->mixers.push_back(c.dsa_last);
  m->ffns.push_back(-1);
  m->extras.push_back(sublayer());
  c.read_head = wide_residual(d, FLYX_HC_READ, /*side=*/false, /*normed=*/false);
  m->head_extras = {c.read_head};
  return c;
}

// Each layer's blocks as they run.
std::vector<std::vector<int>> layers_of(const Model& m) {
  std::vector<std::vector<int>> out(m.mixers.size());
  for (size_t i = 0; i < out.size(); ++i) {
    const std::vector<int> around = m.extras.empty() ? std::vector<int>{} : m.extras[i];
    const auto run = [&](size_t before, int block) {
      if (before < around.size()) out[i].push_back(around[before]);
      if (block >= 0) out[i].push_back(block);
      if (before + 1 < around.size()) out[i].push_back(around[before + 1]);
    };
    run(0, m.mixers[i]);
    run(2, m.ffns[i]);
  }
  return out;
}

models::common::DecoderTreeSpec spec_of(const Model& m, bool force_q8 = false, bool paged_copy = true) {
  return {.name = "decoder",
          .layers = layers_of(m),
          .head_extras = m.head_extras,
          .pass = m.pass,
          .force_q8 = force_q8,
          .paged_copy = paged_copy};
}

ModuleNode tree(const Model& m, bool force_q8 = false, bool paged_copy = true) {
  return models::common::build_decoder_tree(m.d.view(), spec_of(m, force_q8, paged_copy));
}

uint64_t ws(const ModuleNode& n, int rows, bool prefill) { return n.scratch_fn(rows, prefill).at(0).bytes; }

// The drafter K/V a session keeps in its own memory is no piece of a prompt's plan, streamed or lent: the walk pulls,
// writes back and packs in the arena nothing of it, so the plan is the one of its manifest without those uses.
void check_session_drafter_kv_unplanned(const ResourceManifest& m, int planes, const std::string& drafter) {
  const auto held = [&](int id) {
    const ResourceObject& o = m.objects[size_t(id)];
    return held_by_session(o.kind, o.owner.kind);
  };
  ResourceManifest bare = m;
  for (auto& st : bare.steps) std::erase_if(st.uses, [&](const StepUse& u) { return held(u.object); });
  plan::WalkOptions wo;
  wo.include_lent_in_arena = true;  // a prompt's plan packs its lent pieces in the arena
  const plan::WalkResult rb = plan::walk(bare, plan::floor_plan(bare), wo);
  for (const plan::Keep keep : {plan::Keep::streamed, plan::Keep::lent}) {
    plan::WalkPlan wp = plan::floor_plan(m);
    int n_held = 0;
    for (const auto& o : m.objects)
      if (held(o.id)) wp.keep[size_t(o.id)] = keep, ++n_held;
    const plan::WalkResult r = plan::walk(m, wp, wo);
    uint64_t moved = 0;
    auto count = [&](const std::vector<plan::Piece>& ps) {
      for (const auto& p : ps) moved += held(p.object) ? p.bytes : 0;
    };
    count(r.pull_before_first);
    for (const auto& sw : r.steps) {
      count(sw.pull_for_next);
      count(sw.allocate);
      count(sw.write_back);
    }
    const std::string as = keep == plan::Keep::streamed ? "streamed" : "lent";
    check(n_held == planes && r.valid && rb.valid && moved == 0 && r.stream_arena_bytes == rb.stream_arena_bytes &&
              r.h2d_total == rb.h2d_total && r.d2h_total == rb.d2h_total && r.held_peak_bytes == rb.held_peak_bytes,
          drafter + ": the session's drafter K/V " + as + " in a prompt's plan: " + std::to_string(moved) +
              " bytes of pieces, arena " + std::to_string(r.stream_arena_bytes) + " (" +
              std::to_string(rb.stream_arena_bytes) + " without it), H2D " + std::to_string(r.h2d_total) + " (" +
              std::to_string(rb.h2d_total) + "), D2H " + std::to_string(r.d2h_total) + " (" +
              std::to_string(rb.d2h_total) + "), held " + std::to_string(r.held_peak_bytes) + " (" +
              std::to_string(rb.held_peak_bytes) + ")");
  }
}

// A drafter cache the session binds to the paged slots (its draft_home paged): the drafter's own K and V planes, each
// the cache's two layers stacked (binary16, FP8, and NVFP4), a use of each layer's rows (and per-layer scales when
// scaled) in every step that reads them, and the rows before a prompt valid in host memory layer by layer; the walk
// commits each layer's rows in use alone, and the planner keeps the planes on the card in a round's layout and a
// prompt's plan.
void check_paged_drafter_kv() {
  Model m;
  make(&m, 0, true);
  // DFlash2 over the full context: a linear cache, one the slots hold (a window's is a ring the session keeps).
  for (auto& b : m.d.blocks)
    if (b.kind == FLYX_BLOCK_DFLASH2) {
      b.dflash2.window = 0;
      m.d.states[size_t(b.dflash2.kv)].window = 0;
    }
  const ModuleNode t = tree(m);
  constexpr int64_t kCap = 16384;
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kCap, g->rows_cap = 4096, g->wide_rows = 32;
  g->cache_home = {KvHome::paged, KvHome::paged};
  g->draft_home = {KvHome::paged};
  const int64_t lead = std::max(FLYX_MAX_ROWS, g->wide_rows);
  ManifestGenOptions opts;
  opts.drafter_context_before_head = true;
  const auto planes = [](const ResourceManifest& rm) {
    std::vector<int> ids;
    for (const auto& o : rm.objects)
      if (plan::always_resident(o.kind, o.owner.kind)) ids.push_back(o.id);
    return ids;
  };
  for (const kv_storage::KvFormat fmt :
       {kv_storage::KvFormat::binary16, kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
    const std::string tag = fmt == kv_storage::KvFormat::nvfp4 ? "nvfp4: "
                            : fmt == kv_storage::KvFormat::fp8 ? "fp8: "
                                                               : "binary16: ";
    const uint64_t kRow = kv_storage::row_bytes(kKv, kHd, fmt);
    const uint64_t kScaleRow = kv_storage::scale_row_bytes(kKv, fmt);
    const uint64_t kDataLayer = uint64_t(kCap) * kRow;
    const uint64_t kScaleLayer = uint64_t(kCap) * kScaleRow;
    const uint64_t kScaleOff = 2 * kDataLayer;
    const uint64_t kPlaneBytes = 2 * (kDataLayer + kScaleLayer);
    const size_t want_spans = kScaleRow > 0 ? 8 : 4;
    const auto build = [&](ManifestRequest r) {
      r.kv_format = fmt;
      r.kv_geometry = g;
      return models::common::generate_tree_manifest(t, r, opts).manifest;
    };
    // Every step of `kind`: one data use (and, when scaled, one scale use) a layer of each plane, the layer's slots
    // [0, end) read and the step's own rows (and the lead rows a round's block writes past them) written.
    const auto layer_uses = [&](const ResourceManifest& rm, StepKind kind, int64_t lead_rows) {
      int steps = 0;
      bool ok = true;
      for (const auto& st : rm.steps) {
        if (st.kind != kind) continue;
        ++steps;
        const uint64_t end_slots = uint64_t(std::min<int64_t>(kCap, st.pos_begin + st.rows + lead_rows));
        const uint64_t w_slots = std::min<uint64_t>(end_slots, uint64_t(st.rows + lead_rows));
        std::set<std::pair<int, uint64_t>> seen;
        for (const auto& u : st.uses) {
          if (rm.objects[size_t(u.object)].owner.kind != OwnerKind::drafter) continue;
          const bool is_scale = kScaleRow > 0 && u.offset >= kScaleOff;
          const uint64_t row = is_scale ? kScaleRow : kRow;
          const uint64_t layer_b = is_scale ? kScaleLayer : kDataLayer;
          const uint64_t rel = is_scale ? (u.offset - kScaleOff) : u.offset;
          const uint64_t end = end_slots * row;
          const uint64_t written = w_slots * row;
          ok = ok && rel % layer_b == 0 && rel / layer_b < 2 && u.bytes == end && u.access == Access::read_write &&
               u.write_bytes == written && u.write_offset == u.offset + end - written &&
               seen.insert({u.object, u.offset}).second;
        }
        ok = ok && seen.size() == want_spans;
      }
      return ok && steps > 0;
    };

    ManifestRequest round;
    round.phase = ManifestPhase::decode, round.round_rows = 8, round.context = 4000, round.speculation = true;
    const ResourceManifest dm = build(round);
    const std::vector<int> dp = planes(dm);
    bool shaped = dm.refusal.empty() && dp.size() == 2;
    for (size_t side = 0; shaped && side < dp.size(); ++side) {
      const ResourceObject& o = dm.objects[size_t(dp[side])];
      shaped = o.name == std::string("drafter K/V 0 ") + (side == 0 ? "K" : "V") && o.owner.index == 0 &&
               o.part == interfaces::drafter_kv_part(0, int(side)) && o.bytes == kPlaneBytes && o.persistent &&
               !held_by_session(o.kind, o.owner.kind);
    }
    check(shaped, tag + "a paged drafter cache: the drafter's K and V planes, part 2 x ordinal + side, both layers stacked");
    check(layer_uses(dm, StepKind::drafter_round, lead),
          tag + "a round: each layer's slots up to its block's last row, its rows and the block written");

    // Kept resident, each plane commits its two layers' rows in use (data and scales), never the slots between them.
    plan::WalkPlan wp = plan::floor_plan(dm);
    bool floor_resident = true;
    for (const int id : dp) floor_resident = floor_resident && wp.keep[size_t(id)] == plan::Keep::resident;
    check(floor_resident, tag + "the floor plan keeps a drafter cache's paged planes on the card");
    const plan::WalkResult wr = plan::walk(dm, wp);
    uint64_t read_data = 0, read_scale = 0;
    for (const auto& st : dm.steps)
      for (const auto& u : st.uses)
        if (dm.objects[size_t(u.object)].owner.kind == OwnerKind::drafter) {
          if (kScaleRow > 0 && u.offset >= kScaleOff) read_scale = std::max(read_scale, u.bytes);
          else read_data = std::max(read_data, u.bytes);
        }
    std::set<std::pair<int, uint64_t>> spans;
    bool span_ok = wr.valid && read_data > 0 && read_data < kDataLayer &&
                   (kScaleRow == 0 || (read_scale > 0 && read_scale < kScaleLayer));
    for (const auto& p : wr.resident_spans) {
      if (dm.objects[size_t(p.object)].owner.kind != OwnerKind::drafter) continue;
      if (kScaleRow > 0 && p.offset >= kScaleOff)
        span_ok = span_ok && p.bytes == read_scale && (p.offset - kScaleOff) % kScaleLayer == 0;
      else
        span_ok = span_ok && p.bytes == read_data && p.offset % kDataLayer == 0;
      spans.insert({p.object, p.offset});
    }
    check(span_ok && spans.size() == want_spans,
          tag + "resident: one span a layer (and per-layer scale when scaled) of each plane, the rows the steps read");

    ManifestRequest prompt;
    prompt.rows = 5000, prompt.pass_rows = 4096, prompt.pos_begin = 6000, prompt.context = 11000;
    prompt.speculation = true;
    const ResourceManifest pm = build(prompt);
    const std::vector<int> pp = planes(pm);
    std::vector<std::pair<uint64_t, uint64_t>> want_prior{{0, 6000 * kRow}, {kDataLayer, kDataLayer + 6000 * kRow}};
    if (kScaleRow > 0) {
      want_prior.push_back({kScaleOff, kScaleOff + 6000 * kScaleRow});
      want_prior.push_back({kScaleOff + kScaleLayer, kScaleOff + kScaleLayer + 6000 * kScaleRow});
    }
    bool prior = pm.refusal.empty() && pp.size() == 2;
    for (const int id : pp) prior = prior && pm.objects[size_t(id)].prior_host_valid == want_prior;
    check(prior, tag + "a prompt after 6000 rows: each layer's first 6000 rows of each plane valid in host memory");
    check(layer_uses(pm, StepKind::drafter_context, 0),
          tag + "a prompt's context steps: each layer's rows up to their last");

    // The planner: a round's layout and a prompt's plan both keep the planes on the card.
    const plan::HardwareSpeeds speeds = plan::HardwareSpeeds::conservative_defaults();
    SessionBinding sb;
    sb.context_cap = kCap - 2 * FLYX_MAX_ROWS, sb.speculation = true, sb.kv_geometry = g;  // kv_cap: a round past it
    const BoundModelTree bm{&t, sb};
    auto request = [&](int rows, int64_t pos, bool decode) {
      plan::PlanRequest r;
      r.bound_model = &bm;
      r.speeds = &speeds;
      r.build_manifest = build;
      r.work.rows = rows, r.work.pos_begin = pos, r.work.max_ctx = sb.context_cap, r.work.is_decode_round = decode;
      r.work.speculation = true;
      r.state.budgets = plan::PrefillBudgets{8ull << 30, 8ull << 30, 16ull << 30};
      r.state.active_classes_mask = ~0u;
      return r;
    };
    const auto kept = [&](const plan::UnifiedPlan& p) {
      if (!p.ok || !p.manifest) return false;
      const std::vector<int> ids = planes(*p.manifest);
      bool ok = ids.size() == 2;
      for (const int id : ids) ok = ok && p.walk_plan.keep[size_t(id)] == plan::Keep::resident;
      return ok;
    };
    plan::UnifiedPlanner planner;
    const plan::UnifiedPlan dl = planner.solve_decode_layout(request(8, 4000, true), 4008, false);
    bool located = kept(dl);
    for (const int id : dl.manifest ? planes(*dl.manifest) : std::vector<int>{})
      located = located && dl.object_locations.at(size_t(id)) == ObjectLocation::resident;
    check(located, tag + "a round's layout keeps a drafter cache's paged planes resident");
    check(kept(planner.plan(request(5000, 6000, false))),
          tag + "a prompt's plan keeps a drafter cache's paged planes resident");
  }
}

void preorder(const ModuleNode& n, std::vector<const ModuleNode*>* out) {
  out->push_back(&n);
  for (const auto& c : n.children) preorder(c, out);
}

}  // namespace

int main() {
  Model plain, lora, drafted;
  make(&plain, 0, false);
  make(&lora, 8, false);
  make(&drafted, 0, true);
  const ModuleNode t = tree(plain), tl = tree(lora), td = tree(drafted), tq = tree(plain, /*force_q8=*/true);
  const flyx_model_desc d = plain.d.view();

  // Layout and ids.
  check(t.name == "decoder" && t.children.size() == 3 && t.children[0].kind == ModuleKind::embed &&
            t.children[1].kind == ModuleKind::sequence && t.children[2].kind == ModuleKind::head,
        "embedding, layers, head; no drafter node without a paged drafter");
  const auto& layers = t.children[1].children;
  const ModuleKind kinds[] = {ModuleKind::gdn, ModuleKind::attention, ModuleKind::gdn, ModuleKind::attention};
  check(layers.size() == 4, "a layer for each mixer given");
  for (size_t i = 0; i < layers.size(); ++i)
    check(layers[i].physical_layer == int(i) && layers[i].children.size() == 2 &&
              layers[i].children[0].kind == kinds[i] && layers[i].children[1].kind == ModuleKind::mlp &&
              layers[i].children[1].physical_layer == int(i),
          "layer i: the i-th mixer given, by its kind, then the i-th MLP");
  std::vector<const ModuleNode*> nodes;
  preorder(td, &nodes);
  bool ascending = true;
  for (size_t i = 1; i < nodes.size(); ++i) ascending = ascending && nodes[i]->id == nodes[i - 1]->id + 1;
  check(ascending, "ids follow the visiting order");
  check(td.children.size() == 4 && td.children[2].kind == ModuleKind::drafter,
        "a paged drafter's node before the head");
  check(td.children[3].id == t.children[2].id, "the head's id the same with and without a drafter");

  // Bytes.
  const auto& attn = d.blocks[size_t(plain.global_attn)].attn;
  check(models::common::packed_weight_bytes(d, attn.q) == 2ull * 2 * kHeads * kHd * H + 512,
        "a matrix: its bytes 256-aligned, and two pads");
  check(models::common::packed_weight_bytes(d, attn.norm.w) == 4ull * H + 512, "a bf16 norm counted as float32");
  check(models::common::packed_weight_bytes(d, -1) == 0, "no weight, no bytes");
  uint64_t attn_bytes = 0;
  for (int wi : {attn.norm.w, attn.q, attn.k, attn.v, attn.o}) attn_bytes += models::common::packed_weight_bytes(d, wi);
  check(layers[1].children[0].weights.at(0).bytes == attn_bytes, "the attention node: its weights' packed bytes");
  // As the backend carves it (adapter_sizing): rank 8 on q alone; k, v and o are rank 0 and omitted (0 bytes).
  const flyx_model_desc dl = lora.d.view();
  const uint64_t q_dim = kHeads * kHd;
  const uint64_t adapter_bytes = 2 * (8ull * H + 2 * q_dim * 8);
  check(interfaces::adapter_sizing::block_bytes(dl, lora.global_attn) == adapter_bytes, "the carve's bytes");
  check(tl.children[1].children[1].children[0].weights.at(0).bytes == attn_bytes + adapter_bytes,
        "an adapter adds the bytes the backend carves for its active linears, omitting rank-0 linears");
  check(tl.children[1].children[1].children[1].weights.at(0).bytes == t.children[1].children[1].children[1].weights.at(0).bytes &&
            tl.children[2].weights.at(0).bytes == t.children[2].weights.at(0).bytes,
        "an adapter in the attention block: the MLP's and the head's bytes unchanged");
  check(t.children[0].weights.at(0).bytes == 2ull * V * H && t.children[2].weights.at(0).bytes == 4ull * H &&
            t.children[0].weights.at(0).embed_read == EmbedRead::none &&
            t.children[2].weights.at(0).embed_read == EmbedRead::whole_table,
        "the embedding's bytes from the pass layers; a tied head holds its norm alone and reads the table whole");

  // K/V.
  const auto& global = layers[1].children[0].states;
  const auto& windowed = layers[3].children[0].states;
  check(global.size() == 2 && global[0].object_kind == ObjectKind::kv_exact &&
            global[1].object_kind == ObjectKind::kv_draft,
        "a global attention layer: exact K/V and its 2-bit draft");
  check(windowed.size() == 1 && windowed[0].object_kind == ObjectKind::kv_exact &&
            std::get<KvCache>(windowed[0].data).window == 128,
        "a window layer: exact K/V at its window alone");
  const auto& dstates = td.children[2].states;
  check(dstates.size() == 1 && dstates[0].name == "drafter K/V 0" && dstates[0].part == 0 &&
            std::get<KvCache>(dstates[0].data).layers == 2 && std::get<KvCache>(dstates[0].data).allow_scaled &&
            std::get<KvCache>(dstates[0].data).window == 64,
        "the drafter's one K/V state, its two layers stacked, honoring req.kv_format at the drafter's window");

  // Workspaces.
  const ModuleNode& leaf = layers[0].children[0];
  bool shared = true;
  for (int rows : {1, 64, 4096})
    for (bool prefill : {false, true})
      for (const auto& layer : layers)
        for (const auto& c : layer.children) shared = shared && ws(c, rows, prefill) == ws(leaf, rows, prefill);
  check(shared, "every layer's leaves share one workspace");
  check(ws(tl.children[1].children[0].children[0], 64, true) > ws(leaf, 64, true), "an adapter widens it");
  // Asymmetric output-only blocks (o-only attention, down-only MLP): workspace lora/lora_part match out_rank alone,
  // not 3*out_rank or 2*out_rank.
  {
    Model o_only, down_only, all_qkv;
    make(&o_only, 0, false);
    make(&down_only, 0, false);
    make(&all_qkv, 0, false);
    const int r = 16;
    const int o_a = o_only.d.w({r, kHeads * kHd}), o_b = o_only.d.w({H, r});
    o_only.d.blocks[size_t(o_only.global_attn)].attn.lora[FLYX_LIN_O] = {o_a, o_b, r, 1.0f, -1, -1, 0, 0};
    const int dn_a = down_only.d.w({r, I}), dn_b = down_only.d.w({H, r});
    down_only.d.blocks[size_t(down_only.ffns[1])].mlp.lora[2] = {dn_a, dn_b, r, 1.0f, -1, -1, 0, 0};
    for (int j = 0; j < 3; ++j) {
      const int out_dim = j == 0 ? 2 * kHeads * kHd : kKv * kHd;
      all_qkv.d.blocks[size_t(all_qkv.global_attn)].attn.lora[j] = {all_qkv.d.w({r, H}), all_qkv.d.w({out_dim, r}), r,
                                                                    1.0f, -1, -1, 0, 0};
    }
    const ModuleNode to = tree(o_only), td_only = tree(down_only), tqkv = tree(all_qkv);
    const uint64_t ws_o = ws(to.children[1].children[0].children[0], 64, true);
    const uint64_t ws_dn = ws(td_only.children[1].children[0].children[0], 64, true);
    const uint64_t ws_qkv = ws(tqkv.children[1].children[0].children[0], 64, true);
    const uint64_t ws_plain = ws(leaf, 64, true);
    check(ws_o > ws_plain && ws_o < ws_qkv,
          "o-only attention widens workspace by out_rank, strictly less than 3*rank");
    check(ws_dn > ws_plain && ws_dn < ws_qkv,
          "down-only MLP widens workspace by out_rank, strictly less than 3*rank");
    // down-only MLP's lora_part is over I (> H), so its workspace >= o-only's (same out_rank over kHeads*kHd <= I).
    check(ws_dn >= ws_o, "down-only MLP sizes lora_part over inter");
  }
  check(ws(td.children[1].children[0].children[0], 4096, true) > ws(leaf, 4096, true), "so does a drafter's block");
  check(!t.dims.hc && tq.dims.hc && tq.children[2].dims.hc &&
            ws(tq.children[1].children[0].children[0], 4096, true) > ws(leaf, 4096, true),
        "force_q8: 8-bit inputs' workspace in the layers and the head");
  const ModuleNode& head = t.children[2];
  check(ws(head, 4096, true) == ws(head, 1, true) && ws(head, 8, false) > ws(head, 1, false),
        "the head runs a prompt's last row, a round's every row");

  // Through the manifest generator.
  ManifestGenOptions opts;
  opts.drafter_context_before_head = true;
  ManifestRequest prompt;
  prompt.rows = 5000, prompt.pass_rows = 4096, prompt.pos_begin = 65536, prompt.context = 70536;
  prompt.speculation = true;
  const ResourceManifest pm = models::common::generate_tree_manifest(td, prompt, opts).manifest;
  uint64_t dense = 0, tree_dense = 0;
  for (const auto& o : pm.objects) dense += o.kind == ObjectKind::dense_weights ? o.bytes : 0;
  for (const auto& layer : td.children[1].children)
    for (const auto& c : layer.children) tree_dense += c.weights.at(0).bytes;
  check(dense == tree_dense, "the manifest's dense weights: the tree's bytes");
  int last_visit = -1, tail_rows = 0;
  bool ordered = true, context_then_head = false;
  for (size_t i = 0; i < pm.steps.size(); ++i) {
    const ResourceStep& st = pm.steps[i];
    if (st.chunk != 1) continue;
    if (st.kind == StepKind::layer) {
      ordered = ordered && st.visit > last_visit;
      last_visit = st.visit;
      tail_rows = st.rows;
    }
    if (st.kind == StepKind::drafter_context)
      context_then_head = i + 1 < pm.steps.size() && pm.steps[i + 1].kind == StepKind::head;
  }
  check(ordered && last_visit == 3 && tail_rows == 904, "the tail chunk: its 904 rows through the layers in order");
  check(context_then_head, "the drafter's context before the head");
  ManifestRequest round;
  round.phase = ManifestPhase::decode, round.round_rows = 8, round.context = 70536, round.speculation = true;
  bool drafter_round = false;
  for (const auto& st : models::common::generate_tree_manifest(td, round, opts).manifest.steps)
    drafter_round = drafter_round || (st.kind == StepKind::drafter_round && st.rows == 8);
  check(drafter_round, "a drafted round: the drafter's block of 8 rows");

  // The drafter's weights, one object per part (a drafter block's shared weights, then each of its layers): bound,
  // placed, moved and budgeted on their own, like a target layer's dense weights, never one drafter_weights bundle.
  {
    const flyx_model_desc dd = drafted.d.view();
    const auto pb = [&](int w) { return models::common::packed_weight_bytes(dd, w); };
    int dfb = -1;
    for (int b = 0; b < dd.n_blocks; ++b)
      if (dd.blocks[b].kind == FLYX_BLOCK_DFLASH2) dfb = b;
    const flyx_dflash2_block& x = dd.blocks[size_t(dfb)].dflash2;
    // Sized here from the description, apart from drafter_weight_parts: the header holds the feature projection,
    // both norms, every layer's K norm (2 x 64 floats), the selector's unit rows (FLYX_MAX_ROWS x rank 4 floats) and
    // the context step's stacked second copy of every layer's K and V; a layer its own attention and MLP only.
    auto a256 = [](uint64_t b) { return (b + 255) / 256 * 256; };
    uint64_t header = pb(x.hidden_norm.w) + pb(x.norm.w) + pb(x.fc) + a256(2ull * kHd * 4) + 512 +
                      a256(uint64_t(FLYX_MAX_ROWS) * 4 * 4) + 512;
    std::vector<uint64_t> layer(2, 0);
    for (int i = 0; i < 2; ++i) {
      const auto& y = dd.blocks[size_t(x.first_layer + i)].dflash2_layer;
      header += pb(y.k) + pb(y.v);
      for (int w : {y.norm.w, y.post_norm.w, y.q, y.k, y.v, y.o, y.gate, y.up, y.down}) layer[size_t(i)] += pb(w);
    }
    const auto& dw = td.children[2].weights;
    check(dw.size() == 3, "DFlash2 of two layers: three drafter weight blocks (its shared weights, each layer's)");
    check(dw.size() == 3 && dw[0].kind == ObjectKind::drafter_weights && dw[0].part == 0 && dw[1].part == 1 &&
              dw[2].part == 2 && dw[0].bytes == header && dw[1].bytes == layer[0] && dw[2].bytes == layer[1],
          "each part its own bytes: the shared header (stacked context K/V included) and each layer's weights");
    check(dw.size() == 3 && dw[0].read_by_context && !dw[1].read_by_context && !dw[2].read_by_context,
          "DFlash2's context step reads its shared weights alone");
    uint64_t emb_head_own = 0;
    for (const auto& p : models::drafters::drafter_weight_parts(dd, pb))
      emb_head_own += (p.block == x.embed || p.block == x.head) ? p.bytes : 0;
    check(emb_head_own == 0, "the target's embedding and head the drafter reads are no drafter part");

    // Prefill: every part an object of its own (distinct keys), the context steps reading the shared part alone; the
    // layers' weights never come to a prompt.
    const ResourceManifest& m = pm;
    std::vector<int> ids;
    for (const auto& o : m.objects)
      if (o.kind == ObjectKind::drafter_weights) ids.push_back(o.id);
    check(ids.size() == 3, "the prompt's manifest: three drafter_weights objects");
    bool parts_ok = ids.size() == 3;
    for (size_t k = 0; parts_ok && k < ids.size(); ++k) {
      const ResourceObject& o = m.objects[size_t(ids[k])];
      parts_ok = o.part == int(k) && o.bytes == dw[k].bytes && o.name == dw[k].name &&
                 o.scope == ObjectScope::shared && o.owner.kind == OwnerKind::model;
    }
    check(parts_ok, "object k: part k, the tree's name and bytes, model-owned and shared");
    check(ids.size() == 3 && m.objects[size_t(ids[0])].key != m.objects[size_t(ids[1])].key &&
              m.objects[size_t(ids[1])].key != m.objects[size_t(ids[2])].key &&
              m.objects[size_t(ids[0])].key != m.objects[size_t(ids[2])].key,
          "three distinct keys");
    int context_steps = 0;
    bool context_reads_header_only = true;
    for (const auto& st : m.steps) {
      std::set<int> read;
      for (const auto& u : st.uses)
        if (m.objects[size_t(u.object)].kind == ObjectKind::drafter_weights) read.insert(m.objects[size_t(u.object)].part);
      if (st.kind == StepKind::drafter_context) {
        ++context_steps;
        context_reads_header_only = context_reads_header_only && read == std::set<int>{0};
      } else if (!read.empty()) {
        context_reads_header_only = false;  // no other prompt step reads a drafter part
      }
    }
    check(context_steps > 0 && context_reads_header_only, "a prompt's context steps read part 0 alone");
    {
      const plan::WalkResult r = plan::walk(m, plan::floor_plan(m));
      uint64_t pulled[3] = {0, 0, 0};
      auto count = [&](const std::vector<plan::Piece>& ps) {
        for (const auto& p : ps)
          if (m.objects[size_t(p.object)].kind == ObjectKind::drafter_weights)
            pulled[m.objects[size_t(p.object)].part] += p.bytes;
      };
      count(r.pull_before_first);
      for (const auto& sw : r.steps) count(sw.pull_for_next);
      check(pulled[0] == header * uint64_t(context_steps) && pulled[1] == 0 && pulled[2] == 0,
            "streamed: each context step pulls the shared part, a prompt never pulls a layer's");
    }
    check_session_drafter_kv_unplanned(m, 2, "DFlash2 (a 64-row window)");

    // A round reads every part, each with its own bytes; each part placed on its own: layer 0 kept on the card, the
    // others streamed, so the round pulls exactly the shared part and layer 1 and the card holds layer 0 alone.
    ManifestRequest rr = round;
    const ResourceManifest dm = models::common::generate_tree_manifest(td, rr, opts).manifest;
    std::map<int, uint64_t> round_reads;
    int round_steps = 0;
    for (const auto& st : dm.steps) {
      if (st.kind != StepKind::drafter_round) continue;
      ++round_steps;
      for (const auto& u : st.uses)
        if (dm.objects[size_t(u.object)].kind == ObjectKind::drafter_weights)
          round_reads[dm.objects[size_t(u.object)].part] += u.bytes;
    }
    check(round_steps == 1 && round_reads.size() == 3 && round_reads[0] == header && round_reads[1] == layer[0] &&
              round_reads[2] == layer[1],
          "the round reads every part, each whole");
    plan::WalkPlan wp = plan::floor_plan(dm);
    int l0 = -1;
    for (const auto& o : dm.objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == 1) l0 = o.id;
    wp.keep[size_t(l0)] = plan::Keep::resident;
    plan::WalkOptions wo;
    wo.detail = true;
    const plan::WalkResult r = plan::walk(dm, wp, wo);
    uint64_t pulled[3] = {0, 0, 0};
    auto count = [&](const std::vector<plan::Piece>& ps) {
      for (const auto& p : ps)
        if (dm.objects[size_t(p.object)].kind == ObjectKind::drafter_weights)
          pulled[dm.objects[size_t(p.object)].part] += p.bytes;
    };
    count(r.pull_before_first);
    for (const auto& sw : r.steps) count(sw.pull_for_next);
    check(pulled[0] == header && pulled[1] == 0 && pulled[2] == layer[1],
          "layer 0 resident, the rest streamed: the round pulls the shared part and layer 1, never layer 0");
    uint64_t resident_drafter = 0, streamed_drafter = 0;
    for (const auto& sw : r.steps)
      for (const auto& li : sw.live)
        if (li.object >= 0 && li.kind == ObjectKind::drafter_weights && !li.prefetch) {
          if (li.how == plan::Keep::resident) resident_drafter = std::max(resident_drafter, li.bytes);
          if (li.how == plan::Keep::streamed) streamed_drafter += li.bytes;
        }
    check(resident_drafter == layer[0] && streamed_drafter == header + layer[1],
          "on the card at the round: layer 0 as resident bytes, the shared part and layer 1 as streamed bytes");

    // Without speculation: no drafter object at all; without a drafter: none either.
    ManifestRequest plain_prompt = prompt;
    plain_prompt.speculation = false;
    int unspec = 0, undrafted = 0;
    for (const auto& o : models::common::generate_tree_manifest(td, plain_prompt, opts).manifest.objects)
      unspec += o.kind == ObjectKind::drafter_weights;
    for (const auto& o : models::common::generate_tree_manifest(t, prompt, opts).manifest.objects)
      undrafted += o.kind == ObjectKind::drafter_weights;
    check(unspec == 0 && undrafted == 0, "no speculation or no drafter: no drafter_weights object");
    uint64_t emb_head_with = 0, emb_head_without = 0;
    for (const auto& o : pm.objects)
      emb_head_with += (o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights) ? o.bytes : 0;
    for (const auto& o : models::common::generate_tree_manifest(t, prompt, opts).manifest.objects)
      emb_head_without += (o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights) ? o.bytes : 0;
    check(emb_head_with == emb_head_without, "the embedding and head the drafter shares are counted once");
  }

  // DFlash2 with selector codebooks (sel_pred / sel_succ): split out of Part 0 into a dedicated decode-only
  // drafter_weights part (read_by_context = false) priced by its true sparse read_in_place_bytes per step.
  {
    Model sel;
    make(&sel, 0, true);
    const int kSelRank = 32, kSelTopk = 16;
    int dfb = -1;
    for (int b = 0; b < int(sel.d.blocks.size()); ++b)
      if (sel.d.blocks[size_t(b)].kind == FLYX_BLOCK_DFLASH2) dfb = b;
    {
      flyx_dflash2_block& x = sel.d.blocks[size_t(dfb)].dflash2;
      x.sel_rank = kSelRank;
      x.sel_topk = kSelTopk;
      x.sel_pred = sel.d.w({V, kSelRank});
      x.sel_succ = sel.d.w({V, kSelRank});
      x.sel_hid = sel.d.w({kSelRank, H});
    }
    const flyx_model_desc sd = sel.d.view();
    const auto pb = [&](int w) { return models::common::packed_weight_bytes(sd, w); };
    const flyx_dflash2_block& x = sd.blocks[size_t(dfb)].dflash2;
    const uint64_t cb_bytes = pb(x.sel_pred) + pb(x.sel_succ);
    const uint64_t expected_sparse_step = uint64_t(1 + kSelTopk) * uint64_t(kSelRank) * 2ull;
    const ModuleNode ts = tree(sel);
    const auto& dw = ts.children[2].weights;
    check(dw.size() == 4, "DFlash2 with selector codebooks: 4 parts (shared, layer 0, layer 1, selector codebooks)");
    check(dw.size() == 4 && dw[0].read_by_context && dw[0].sparse_read_bytes_per_step == 0,
          "DFlash2 shared part remains read_by_context and dense (sel_pred/sel_succ excluded)");
    check(dw.size() == 4 && !dw[1].read_by_context && dw[1].sparse_read_bytes_per_step == 0 &&
              !dw[2].read_by_context && dw[2].sparse_read_bytes_per_step == 0,
          "DFlash2 layer parts remain dense decode-only parts");
    check(dw.size() == 4 && dw[3].kind == ObjectKind::drafter_weights && dw[3].part == 3 &&
              !dw[3].read_by_context && dw[3].bytes == cb_bytes &&
              dw[3].sparse_read_bytes_per_step == expected_sparse_step,
          "DFlash2 selector codebooks part: decode-only, exact codebook bytes, sparse per-step read size");
    // Part 0 must NOT include sel_pred or sel_succ bytes (only sel_hid + norms + fc + context K/V).
    check(dw.size() == 4 && dw[0].bytes < td.children[2].weights[0].bytes + pb(x.sel_hid) + 4096,
          "DFlash2 shared part excludes sel_pred/sel_succ bytes");

    // Prefill context step reads Part 0 alone; selector codebooks are never read or pulled in prefill.
    const ResourceManifest spm = models::common::generate_tree_manifest(ts, prompt, opts).manifest;
    bool prefill_skips_codebooks = true;
    for (const auto& st : spm.steps) {
      for (const auto& u : st.uses) {
        const ResourceObject& o = spm.objects[size_t(u.object)];
        if (o.kind == ObjectKind::drafter_weights && o.part == 3) prefill_skips_codebooks = false;
      }
    }
    check(prefill_skips_codebooks, "prefill manifest never reads or pulls DFlash2 selector codebooks");

    // Decode drafter_round emits sparse read_in_place_bytes for Part 3 and 0 for dense Parts 0..2.
    const ResourceManifest sdm = models::common::generate_tree_manifest(ts, round, opts).manifest;
    uint64_t dense_rip = 0, cb_rip = 0, cb_full = 0;
    bool saw_cb = false;
    for (const auto& st : sdm.steps) {
      if (st.kind != StepKind::drafter_round) continue;
      for (const auto& u : st.uses) {
        const ResourceObject& o = sdm.objects[size_t(u.object)];
        if (o.kind != ObjectKind::drafter_weights) continue;
        if (o.part == 3) {
          saw_cb = true;
          cb_full = u.bytes;
          cb_rip = u.read_in_place_bytes;
        } else {
          dense_rip += u.read_in_place_bytes;
        }
      }
    }
    check(saw_cb && dense_rip == 0 && cb_full == cb_bytes &&
              cb_rip == std::min(cb_bytes, uint64_t(round.round_rows) * expected_sparse_step) && cb_rip < cb_full,
          "decode drafter_round emits true sparse read_in_place_bytes for selector codebooks and 0 for dense parts");
  }

  // DSpark, alone and beside DFlash2: each layer projects its own context K/V, so the context step reads every part;
  // two drafters' parts in block order, each header before its layers.
  {
    Model ds;
    make(&ds, 0, false);
    add_dspark(&ds);
    const flyx_model_desc dd = ds.d.view();
    const auto pb = [&](int w) { return models::common::packed_weight_bytes(dd, w); };
    const auto parts = models::drafters::drafter_weight_parts(dd, pb);
    check(parts.size() == 3 && parts[0].layer == -1 && parts[1].layer == 0 && parts[2].layer == 1 &&
              parts[0].read_by_context && parts[1].read_by_context && parts[2].read_by_context,
          "DSpark: its shared weights and two layers, every part read by the context step");
    int dsb = -1;
    for (int b = 0; b < dd.n_blocks; ++b)
      if (dd.blocks[b].kind == FLYX_BLOCK_DSPARK) dsb = b;
    const flyx_dspark_block& x = dd.blocks[size_t(dsb)].dspark;
    uint64_t header = 0;
    for (int w : {x.tok_norm.w, x.norm.w, x.markov_ctx_norm.w, x.mask_embd, x.markov_ctx_mix, x.markov_w1,
                  x.markov_w2, x.joint_proj, x.joint_proj_b})
      header += pb(w);
    uint64_t l1 = 0;
    const auto& y = dd.blocks[size_t(x.first_layer + 1)].dspark_layer;
    for (int w : {y.norm.w, y.post_norm.w, y.k_ctx_norm.w, y.ctx_norm.w, y.ctx_mix, y.q, y.k, y.v, y.o, y.k_ctx,
                  y.v_ctx, y.gate, y.up, y.down})
      l1 += pb(w);
    check(parts.size() == 3 && parts[0].bytes == header && parts[2].bytes == l1 && parts[0].block == dsb &&
              parts[2].block == x.first_layer + 1,
          "DSpark's parts: the Markov head and projections, then each layer's own weights and context projection");
    const ModuleNode tds = tree(ds);
    ManifestRequest pr = prompt;
    const ResourceManifest m = models::common::generate_tree_manifest(tds, pr, opts).manifest;
    bool all_three = false;
    for (const auto& st : m.steps) {
      if (st.kind != StepKind::drafter_context) continue;
      std::set<int> read;
      for (const auto& u : st.uses)
        if (m.objects[size_t(u.object)].kind == ObjectKind::drafter_weights) read.insert(m.objects[size_t(u.object)].part);
      all_three = read == std::set<int>{0, 1, 2};
      if (!all_three) break;
    }
    check(all_three, "DSpark's context steps read all three parts");
    check_session_drafter_kv_unplanned(m, 4, "DSpark (a full and a 128-row window layer)");

    Model both;
    make(&both, 0, true);
    add_dspark(&both);
    const flyx_model_desc bd = both.d.view();
    const auto bp = models::drafters::drafter_weight_parts(bd, [&](int w) { return models::common::packed_weight_bytes(bd, w); });
    bool ordered = bp.size() == 6;
    for (size_t k = 1; ordered && k < bp.size(); ++k)
      ordered = bp[k].header_block > bp[k - 1].header_block ||
                (bp[k].header_block == bp[k - 1].header_block && bp[k].layer == bp[k - 1].layer + 1);
    check(ordered && bd.blocks[size_t(bp[0].header_block)].kind == FLYX_BLOCK_DFLASH2 &&
              bd.blocks[size_t(bp[3].header_block)].kind == FLYX_BLOCK_DSPARK && bp[3].layer == -1,
          "DFlash2 then DSpark in block order: six parts, each drafter's shared weights before its layers");
    const ModuleNode tb2 = tree(both);
    check(tb2.children[2].weights.size() == 6 && tb2.children[2].states.size() == 3,
          "one node: six weight parts, DFlash2's K/V of its two layers and one for each DSpark layer");
  }

  // An MTP layer between hyper-connections: two drafter parts, sized here from the description apart from
  // drafter_weight_parts.
  {
    const auto hc_bytes = [](const flyx_model_desc& dd, int b) {
      const flyx_hc_block& h = dd.blocks[size_t(b)].hc;
      uint64_t s = 0;
      for (int w : {h.down, h.up, h.inject, h.norm.w}) s += models::common::packed_weight_bytes(dd, w);
      return s;
    };
    const auto context_bytes = [&](const flyx_model_desc& dd, const MtpFixture& x) {
      const flyx_mtp_block& t = dd.blocks[size_t(x.block)].mtp;
      const flyx_attn_block& a = dd.blocks[size_t(x.attn)].attn;
      uint64_t s = hc_bytes(dd, x.hc_attn);
      for (int w : {t.norm_emb.w, t.norm_hidden.w, t.fc, a.norm.w, a.q, a.k, a.v, a.o})
        s += models::common::packed_weight_bytes(dd, w);
      return s;
    };
    // A dense MLP inside the hyper-connections.
    Model dense;
    make(&dense, 0, false);
    const MtpFixture xd = add_mtp(&dense, /*hc=*/true, /*moe=*/false, /*own_head=*/false);
    const flyx_model_desc dd = dense.d.view();
    const auto pbd = [&](int w) { return models::common::packed_weight_bytes(dd, w); };
    const auto parts = models::drafters::drafter_weight_parts(dd, pbd);
    check(models::drafters::mtp_weight_parts_refusal(dd, xd.block).empty(), "an HC MTP layer gets weight parts");
    check(parts.size() == 2, "an HC MTP layer: two drafter parts (its context part, its layer part)");
    const flyx_mlp_block& f = dd.blocks[size_t(xd.mlp)].mlp;
    const uint64_t mlp_bytes = pbd(f.norm.w) + pbd(f.gate) + pbd(f.up) + pbd(f.down);
    if (parts.size() == 2) {
      check(parts[0].header_block == xd.block && parts[0].block == xd.block && parts[0].layer == -1 &&
                parts[0].read_by_context && parts[0].blocks == std::vector<int>{xd.hc_attn, xd.attn, xd.block} &&
                parts[0].name.find("MTP context") != std::string::npos,
            "MTP part 0: its block, HC attention mix and attention, read by its context");
      check(parts[0].bytes == context_bytes(dd, xd),
            "MTP part 0's bytes: norm_emb, norm_hidden, fc, the HC attention mix and the attention's weights");
      check(parts[1].header_block == xd.block && parts[1].layer == 0 && !parts[1].read_by_context &&
                parts[1].blocks == std::vector<int>{xd.hc_ffn, xd.mlp, xd.hc_head} && parts[1].block == xd.hc_ffn,
            "MTP part 1: its HC FFN mix, its MLP and its HC head collapse, read by its draft alone");
      check(parts[1].bytes == hc_bytes(dd, xd.hc_ffn) + mlp_bytes + hc_bytes(dd, xd.hc_head),
            "MTP part 1's bytes: both HC blocks and the dense MLP");
      check(parts[0].draft_step_bytes == parts[0].bytes && parts[1].draft_step_bytes == parts[1].bytes,
            "an MTP layer's draft step reads both of its parts whole, a step a draft");
      bool io = false;
      for (const auto& p : parts)
        for (int b : p.blocks) io = io || b == dense.pass.embed_block || b == dense.pass.head_block;
      check(!io, "the target's embedding and head the MTP layer reads are no MTP part");
    }
    const ModuleNode tdm = tree(dense);
    check(tdm.children.size() == 4 && tdm.children[2].kind == ModuleKind::drafter &&
              tdm.children[2].weights.size() == 2 && tdm.children[2].states.empty() &&
              tdm.children[2].dims.top_k == 1 && tdm.children[2].dims.n_experts == 1,
          "the drafter node: the MTP layer's two parts, no state (its K/V and ring the session's), a row a step");

    // An MoE body of BF16 experts: part 1 holds its two HC blocks and the whole MoE FFN, its routed experts with it.
    {
      Model moe16;
      make(&moe16, 0, false);
      const MtpFixture x16 = add_mtp(&moe16, true, true, false);
      const flyx_model_desc d16 = moe16.d.view();
      const auto pb16 = [&](int w) { return models::common::packed_weight_bytes(d16, w); };
      const auto parts16 = models::drafters::drafter_weight_parts(d16, pb16);
      const flyx_moe_block& f16 = d16.blocks[size_t(x16.mlp)].moe;
      const uint64_t whole = pb16(f16.norm.w) + pb16(f16.router) + pb16(f16.gate_up) + pb16(f16.down) +
                             pb16(f16.shared_gate) + pb16(f16.shared_up) + pb16(f16.shared_down) +
                             pb16(f16.shared_router);
      bool expert_layer = false;
      for (const auto& c : tree(moe16).children[2].children) expert_layer = expert_layer || c.kind == ModuleKind::moe;
      check(!models::drafters::mtp_experts_apart(moe16.d.weights, f16),
            "the models bind an MTP's BF16 experts with its layer");
      check(!models::drafters::mtp_routed_experts(d16, x16.block) && parts16.size() == 2 &&
                parts16[1].bytes == hc_bytes(d16, x16.hc_ffn) + hc_bytes(d16, x16.hc_head) + whole && !expert_layer,
            "an MoE body of BF16 experts: part 1 holds both HC blocks and the whole MoE FFN, no expert layer");
      // A draft step's row routes to 2 of the 8 experts: it reads a quarter of the banks, the rest of the part whole.
      const uint64_t routed16 = pb16(f16.gate_up) + pb16(f16.down);
      check(parts16.size() == 2 && parts16[0].draft_step_bytes == parts16[0].bytes &&
                parts16[1].draft_step_bytes ==
                    parts16[1].bytes - routed16 + uint64_t(std::ceil(double(routed16) * 2.0 / kExperts)),
            "an MoE body of BF16 experts: a draft step reads the routed experts its row routes to, the rest whole");
    }
    // An MoE body of MXFP4 experts (17 bytes a 32 values): part 1 holds its two HC blocks and the MoE FFN beside its
    // routed experts (the router, the shared expert); the routed experts are an expert layer of their own, one past
    // the target's.
    Model moe;
    make(&moe, 0, false);
    const MtpFixture xm = add_mtp(&moe, true, true, false);
    for (int w : {moe.d.blocks[size_t(xm.mlp)].moe.gate_up, moe.d.blocks[size_t(xm.mlp)].moe.down}) {
      flyx_tensor_view& t = moe.d.tensors[size_t(w)];
      t.dtype = FLYX_DT_GGML_MXFP4;
      t.nbytes = t.nbytes / 2 / 32 * 17;
    }
    // The MTP block records the models' choice for its experts, as a model's MTP layer gives it
    // (MtpLayerBlocks::expert_layer) and DrafterRegistry::attach records it.
    const bool apart = models::drafters::mtp_experts_apart(moe.d.weights, moe.d.blocks[size_t(xm.mlp)].moe);
    check(apart, "the models make an MTP layer's MXFP4 experts an expert layer of their own");
    moe.d.blocks[size_t(xm.block)].mtp.expert_layer = apart ? 1 : 0;
    const flyx_model_desc md = moe.d.view();
    const auto pbm = [&](int w) { return models::common::packed_weight_bytes(md, w); };
    const auto mparts = models::drafters::drafter_weight_parts(md, pbm);
    const flyx_moe_block& mf = md.blocks[size_t(xm.mlp)].moe;
    const uint64_t moe_bytes = pbm(mf.norm.w) + pbm(mf.router) + pbm(mf.shared_gate) + pbm(mf.shared_up) +
                               pbm(mf.shared_down) + pbm(mf.shared_router);
    const uint64_t routed_bytes =
        op_sizing::tensor_bytes(md, mf.gate_up) + op_sizing::tensor_bytes(md, mf.down);
    std::vector<int> want_p1{xm.hc_ffn, xm.mlp, xm.hc_head};
    std::sort(want_p1.begin(), want_p1.end());
    check(models::drafters::mtp_routed_experts(md, xm.block) && mparts.size() == 2 && mparts[1].blocks == want_p1 &&
              mparts[1].bytes == hc_bytes(md, xm.hc_ffn) + hc_bytes(md, xm.hc_head) + moe_bytes &&
              mparts[0].bytes == context_bytes(md, xm),
          "an MoE body: part 1 holds both HC blocks and the MoE FFN beside its routed experts, part 0 as with a dense "
          "MLP");
    uint64_t all_parts = 0;
    for (const auto& p : mparts) all_parts += p.bytes;
    check(moe_bytes > 0 && routed_bytes > 0 &&
              all_parts == context_bytes(md, xm) + hc_bytes(md, xm.hc_ffn) + hc_bytes(md, xm.hc_head) + moe_bytes,
          "MTP MoE parts leave the routed experts out");
    check(mparts.size() == 2 && mparts[0].draft_step_bytes == mparts[0].bytes &&
              mparts[1].draft_step_bytes == mparts[1].bytes,
          "routed experts of their own: a draft step reads both MTP parts whole");

    // The parts' bytes (zero when the checks above failed, so the rest fails rather than reads past the end).
    const uint64_t p0 = mparts.size() == 2 ? mparts[0].bytes : 0, p1 = mparts.size() == 2 ? mparts[1].bytes : 0;
    // Through the manifest generator: a prompt's context steps read part 0 alone, a round both parts, each whole.
    const ModuleNode tm = tree(moe);
    // The drafter node's ModuleKind::moe child: kExperts expert leaves at the physical layer past the target's.
    int target_layers = 0, routed_layer = -1, routed_leaves = 0;
    for (const auto& layer : tm.children[1].children) target_layers = std::max(target_layers, layer.physical_layer + 1);
    for (const auto& c : tm.children[2].children)
      if (c.kind == ModuleKind::moe) {
        routed_layer = c.physical_layer;
        for (const auto& e : c.children)
          routed_leaves += e.kind == ModuleKind::expert && e.physical_layer == c.physical_layer;
      }
    check(target_layers > 0 && routed_layer == target_layers && routed_leaves == kExperts,
          "the drafter node: the MTP's routed experts, an expert layer one past the target's");
    // An object of that layer, and how many bytes of them a manifest holds (all the MTP's when it drafts).
    const auto routed_held = [&](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && o.owner.index == routed_layer)
          b += o.bytes;
      return b;
    };
    // The steps that read the MTP's expert groups, by kind, and how many reads.
    const auto routed_reads = [&](const ResourceManifest& m) {
      std::map<StepKind, int> r;
      for (const auto& st : m.steps)
        for (const auto& u : st.uses) {
          const auto& o = m.objects[size_t(u.object)];
          if (o.kind == ObjectKind::expert_group && o.owner.index == routed_layer) ++r[st.kind];
        }
      return r;
    };
    ManifestRequest pr = prompt;
    const ResourceManifest mpm = models::common::generate_tree_manifest(tm, pr, opts).manifest;
    check(routed_held(mpm) == routed_bytes && routed_reads(mpm).empty(),
          "a prompt's manifest holds the MTP's routed experts (the load places them) and no step reads them");
    std::vector<int> ids;
    for (const auto& o : mpm.objects)
      if (o.kind == ObjectKind::drafter_weights) ids.push_back(o.id);
    check(mpm.refusal.empty() && ids.size() == 2 && mpm.objects[size_t(ids[0])].part == 0 &&
              mpm.objects[size_t(ids[1])].part == 1 &&
              mpm.objects[size_t(ids[0])].key != mpm.objects[size_t(ids[1])].key &&
              mpm.objects[size_t(ids[0])].bytes == p0 &&
              mpm.objects[size_t(ids[1])].bytes == p1,
          "the prompt's manifest: two MTP drafter_weights objects, parts 0 and 1, distinct keys, the parts' bytes");
    int mtp_context_steps = 0;
    bool part0_alone = true;
    for (const auto& st : mpm.steps) {
      std::set<int> read;
      for (const auto& u : st.uses)
        if (mpm.objects[size_t(u.object)].kind == ObjectKind::drafter_weights)
          read.insert(mpm.objects[size_t(u.object)].part);
      if (st.kind == StepKind::drafter_context) {
        ++mtp_context_steps;
        part0_alone = part0_alone && read == std::set<int>{0};
      } else if (!read.empty()) {
        part0_alone = false;
      }
    }
    check(mtp_context_steps > 0 && part0_alone, "a prompt's MTP context steps read the context part alone");
    {
      const plan::WalkResult r = plan::walk(mpm, plan::floor_plan(mpm));
      uint64_t pulled[2] = {0, 0};
      auto count = [&](const std::vector<plan::Piece>& ps) {
        for (const auto& p : ps)
          if (mpm.objects[size_t(p.object)].kind == ObjectKind::drafter_weights)
            pulled[mpm.objects[size_t(p.object)].part] += p.bytes;
      };
      count(r.pull_before_first);
      for (const auto& sw : r.steps) count(sw.pull_for_next);
      check(pulled[0] == p0 * uint64_t(mtp_context_steps) && pulled[1] == 0,
            "streamed: each MTP context step pulls the context part; a prompt never pulls the layer part");
    }
    ManifestRequest rr = round;
    const ResourceManifest mdm = models::common::generate_tree_manifest(tm, rr, opts).manifest;
    std::map<int, uint64_t> reads;
    int rounds = 0;
    for (const auto& st : mdm.steps) {
      if (st.kind != StepKind::drafter_round) continue;
      ++rounds;
      for (const auto& u : st.uses)
        if (mdm.objects[size_t(u.object)].kind == ObjectKind::drafter_weights)
          reads[mdm.objects[size_t(u.object)].part] += u.bytes;
    }
    check(rounds == 1 && reads.size() == 2 && reads[0] == p0 && reads[1] == p1,
          "an MTP round reads both parts, each whole");
    std::map<int, uint64_t> step_reads;
    for (const auto& o : mdm.objects)
      if (o.kind == ObjectKind::drafter_weights) step_reads[o.part] = o.draft_step_bytes;
    check(step_reads == std::map<int, uint64_t>{{0, p0}, {1, p1}},
          "the round's manifest: each MTP part's object says what each of its draft steps reads");
    const int routed_groups = (kExperts + rr.expert_group - 1) / rr.expert_group;
    check(routed_held(mdm) == routed_bytes &&
              routed_reads(mdm) == std::map<StepKind, int>{{StepKind::drafter_round, routed_groups}},
          "an MTP round's drafter step reads each of its routed experts' groups once, and no other step any");
    plan::WalkPlan wp = plan::floor_plan(mdm);
    for (const auto& o : mdm.objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == 0) wp.keep[size_t(o.id)] = plan::Keep::resident;
    const plan::WalkResult wr = plan::walk(mdm, wp);
    uint64_t rpulled[2] = {0, 0};
    auto rcount = [&](const std::vector<plan::Piece>& ps) {
      for (const auto& p : ps)
        if (mdm.objects[size_t(p.object)].kind == ObjectKind::drafter_weights)
          rpulled[mdm.objects[size_t(p.object)].part] += p.bytes;
    };
    rcount(wr.pull_before_first);
    for (const auto& sw : wr.steps) rcount(sw.pull_for_next);
    check(rpulled[0] == 0 && rpulled[1] == p1,
          "the context part kept on the card, the layer part streamed: a round pulls the layer part alone");

    // The target's embedding and head counted once: the same objects with and without the MTP layer, and the
    // manifest's weights the plain model's plus the two parts exactly.
    const ResourceManifest plain_pm = models::common::generate_tree_manifest(t, pr, opts).manifest;
    uint64_t eh_with = 0, eh_without = 0, w_with = 0, w_without = 0;
    const auto weightish = [](ObjectKind k) {
      return k == ObjectKind::dense_weights || k == ObjectKind::embed_weights || k == ObjectKind::head_weights ||
             k == ObjectKind::drafter_weights;
    };
    for (const auto& o : mpm.objects) {
      eh_with += (o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights) ? o.bytes : 0;
      w_with += weightish(o.kind) ? o.bytes : 0;
    }
    for (const auto& o : plain_pm.objects) {
      eh_without += (o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights) ? o.bytes : 0;
      w_without += weightish(o.kind) ? o.bytes : 0;
    }
    check(eh_with == eh_without && eh_with > 0, "the embedding and head the MTP layer shares are counted once");
    check(w_with == w_without + p0 + p1,
          "the manifest's weights: the plain model's plus the MTP layer's two parts, nothing twice");
    ManifestRequest plain_prompt = pr;
    plain_prompt.speculation = false;
    int unspec = 0;
    for (const auto& o : models::common::generate_tree_manifest(tm, plain_prompt, opts).manifest.objects)
      unspec += o.kind == ObjectKind::drafter_weights;
    check(unspec == 0 && routed_held(models::common::generate_tree_manifest(tm, plain_prompt, opts).manifest) == 0,
          "without speculation: no MTP part, nor its routed experts");

    // Non-HC plain MTP and MTP with its own head are both objectified into two paged drafter_weights parts.
    Model plain_mtp;
    make(&plain_mtp, 0, false);
    const MtpFixture xp = add_mtp(&plain_mtp, false, false, false);
    const flyx_model_desc pd = plain_mtp.d.view();
    const auto pparts = models::drafters::drafter_weight_parts(
        pd, [&](int w) { return models::common::packed_weight_bytes(pd, w); });
    check(models::drafters::mtp_weight_parts_refusal(pd, xp.block).empty() && pparts.size() == 2 &&
              pparts[0].read_by_context && pparts[0].context_reads_target_head && !pparts[1].read_by_context &&
              tree(plain_mtp).children.size() == 4,
          "a plain non-HC MTP layer: two paged parts, context reads target head norm");
    {
      const ResourceManifest pm_non_hc = models::common::generate_tree_manifest(tree(plain_mtp), pr, opts).manifest;
      int head_id = -1;
      for (const auto& o : pm_non_hc.objects)
        if (o.kind == ObjectKind::head_weights) head_id = o.id;
      int ctx_reads_head = 0;
      for (const auto& st : pm_non_hc.steps)
        if (st.kind == StepKind::drafter_context)
          for (const auto& u : st.uses) ctx_reads_head += (u.object == head_id);
      check(head_id >= 0 && ctx_reads_head > 0, "plain non-HC MTP context step declares a read on head_weights");
    }
    Model headed;
    make(&headed, 0, false);
    const MtpFixture xh = add_mtp(&headed, true, false, true);
    const flyx_model_desc hd = headed.d.view();
    const auto hparts = models::drafters::drafter_weight_parts(
        hd, [&](int w) { return models::common::packed_weight_bytes(hd, w); });
    check(models::drafters::mtp_weight_parts_refusal(hd, xh.block).empty() && hparts.size() == 2 &&
              !hparts[0].context_reads_target_head &&
              std::find(hparts[1].blocks.begin(), hparts[1].blocks.end(), hd.blocks[size_t(xh.block)].mtp.head) !=
                  hparts[1].blocks.end(),
          "an HC MTP layer with a head of its own: two paged parts with own head in part 1");
    check(!models::drafters::mtp_weight_parts_refusal(hd, xh.attn).empty(), "a block other than MTP is refused");

    // Beside DFlash2: its three parts, then the MTP layer's two, in block order.
    Model both;
    make(&both, 0, true);
    const MtpFixture xb = add_mtp(&both, true, false, false);
    const flyx_model_desc bd = both.d.view();
    const auto bp = models::drafters::drafter_weight_parts(bd, [&](int w) { return models::common::packed_weight_bytes(bd, w); });
    check(bp.size() == 5 && bd.blocks[size_t(bp[0].header_block)].kind == FLYX_BLOCK_DFLASH2 &&
              bp[3].header_block == xb.block && bp[3].layer == -1 && bp[4].header_block == xb.block &&
              bp[4].layer == 0,
          "DFlash2 then the MTP layer in block order: five parts");
    const ModuleNode tb = tree(both);
    check(tb.children[2].weights.size() == 5 && tb.children[2].states.size() == 1 &&
              tb.children[2].weights[3].read_by_context && !tb.children[2].weights[4].read_by_context,
          "one node: five parts, the K/V of DFlash2's two layers alone");
    bool block_once = bp.size() == 5 && tb.children[2].weights.size() == 5;
    for (size_t k = 0; block_once && k < bp.size(); ++k)
      block_once = bp[k].draft_step_bytes == (k < 3 ? 0 : bp[k].bytes) &&
                   tb.children[2].weights[k].draft_step_bytes == bp[k].draft_step_bytes;
    check(block_once, "beside DFlash2: its parts read once a round by its pass (no draft step bytes), the MTP "
                      "layer's a step a draft, in the node as in the parts");
  }

  // The other drafters that draft a step at a time: what each draft step reads of their parts.  EAGLE-4 reads its
  // weights but its tap projection and their norms (its context step's) and, of its head, the rows of the n_cands
  // candidates it scores; a KV-shared MTP reads its layers whole and its header but a clustered head, of which it
  // scores its top_k clusters' tokens (with no clusters, every token: the header whole).
  {
    Model e4;
    make(&e4, 0, false);
    Desc& ex = e4.d;
    flyx_block eb{};
    eb.kind = FLYX_BLOCK_EAGLE4;
    flyx_eagle4_block& e = eb.eagle4;
    e.hidden = H, e.n_heads = kHeads, e.n_kv = kKv, e.head_dim = kHd, e.inter = I, e.n_taps = 3, e.target_hidden = H;
    e.embed = e4.pass.embed_block, e.fc = ex.w({H, 3 * H});
    for (int t = 0; t < FLYX_EAGLE4_MAX_TAPS; ++t) e.fc_norm[t] = t < e.n_taps ? ex.norm(H) : kNoNorm;
    e.in_norm = ex.norm(H), e.hidden_norm = ex.norm(H), e.post_norm = ex.norm(H), e.norm = ex.norm(H);
    e.q = ex.w({kHeads * kHd, 2 * H}), e.k = ex.w({kKv * kHd, 2 * H}), e.v = ex.w({kKv * kHd, 2 * H});
    e.o = ex.w({H, kHeads * kHd}), e.gate = ex.w({I, H}), e.up = ex.w({I, H}), e.down = ex.w({H, I});
    e.vocab = V, e.head = ex.w({V, H}), e.cand_rank = 16, e.n_cands = 64;
    e.cand_down = ex.w({e.cand_rank, H}), e.cand_up = ex.w({V, e.cand_rank});
    e.kv = e.ring = -1;
    ex.add(eb);
    const flyx_model_desc ed = ex.view();
    const auto pbe = [&](int w) { return models::common::packed_weight_bytes(ed, w); };
    const auto eparts = models::drafters::drafter_weight_parts(ed, pbe);
    uint64_t context_only = pbe(e.fc);
    for (int t = 0; t < e.n_taps; ++t) context_only += pbe(e.fc_norm[t].w);
    const uint64_t head = pbe(e.head);
    check(eparts.size() == 1 && eparts[0].draft_step_bytes == eparts[0].bytes - context_only - head +
                                                                   uint64_t(std::ceil(double(head) * 64.0 / V)),
          "EAGLE-4: a draft step reads its weights but the tap projection and its norms, and 64 of its head's 512 "
          "rows");

    Model g4;
    make(&g4, 0, false);
    Desc& g4d = g4.d;
    const int first = attention(g4d, 0);
    mlp(g4d);
    attention(g4d, 0);
    mlp(g4d);
    flyx_block hb{};
    hb.kind = FLYX_BLOCK_HEAD;
    hb.head.hidden = H, hb.head.vocab = V, hb.head.vocab_out = V, hb.head.norm = g4d.norm(H), hb.head.w = g4d.w({V, H});
    const int own_head = g4d.add(hb);
    flyx_block gb{};
    gb.kind = FLYX_BLOCK_KV_SHARED_MTP;
    flyx_kv_shared_mtp_block& g = gb.kv_shared_mtp;
    g.hidden = H, g.target_hidden = H, g.vocab = V, g.embed = g4.pass.embed_block;
    g.pre_proj = g4d.w({H, 2 * H}), g.post_proj = g4d.w({H, H}), g.first_layer = first, g.layers = 2;
    g.head = own_head, g.target_head = g4.pass.head_block;
    g.n_centroids = 32, g.top_k = 4, g.centroids = g4d.w({32, H}), g.token_order = g4d.w({V});
    g.ring = -1;
    const int mtp = g4d.add(gb);
    const auto gparts = [&] {
      const flyx_model_desc gd = g4d.view();
      return models::drafters::drafter_weight_parts(
          gd, [gd](int w) { return models::common::packed_weight_bytes(gd, w); });
    };
    const uint64_t table = models::common::packed_weight_bytes(g4d.view(), hb.head.w);
    const uint64_t clusters_read = uint64_t(std::ceil(double(table) * 4 / 32));
    const auto clustered = gparts();
    check(clustered.size() == 3 && clustered[0].draft_step_bytes == clustered[0].bytes - table + clusters_read &&
              clustered[1].draft_step_bytes == clustered[1].bytes &&
              clustered[2].draft_step_bytes == clustered[2].bytes,
          "a KV-shared MTP: a draft step reads its top 4 of 32 clusters' rows of its head, the rest whole");
    g4d.blocks[size_t(mtp)].kv_shared_mtp.centroids = -1;
    const auto every_token = gparts();
    check(every_token.size() == 3 && every_token[0].draft_step_bytes == every_token[0].bytes,
          "a KV-shared MTP scoring every token: a draft step reads its header whole");
  }

  // An explicit FLYX_PAGED_KV_OFF session through the real builder (the drafted tree above is the one Qwen35's
  // generate_tree_manifest builds and walks): the visit K/V, its draft and recurrent objects are stated under no
  // geometry at all, and under an OFF geometry not at all -- the quote priced them in the session's own memory.
  {
    const auto geo = [](std::vector<KvHome> homes, PagedKvMode mode) {
      auto g = std::make_shared<SessionKvGeometry>();
      g->kv_cap = 8192;
      g->rows_cap = INT32_MAX;
      g->wide_rows = 16;
      g->cache_home = std::move(homes);
      g->paged_kv_mode = mode;
      return g;
    };
    // Two target caches (the global and window attention visits); the drafter's K/V is model-owned, not a target.
    const auto owner_geo = geo({KvHome::paged, KvHome::paged}, PagedKvMode::unknown);
    const auto off_geo = geo({KvHome::arena, KvHome::arena}, PagedKvMode::off);
    const auto unknown_arena_geo = geo({KvHome::arena, KvHome::arena}, PagedKvMode::unknown);
    ManifestRequest round_req;
    round_req.phase = ManifestPhase::decode, round_req.round_rows = 8, round_req.context = 64;
    round_req.speculation = true, round_req.kv_draft = true;
    const auto gen = [&](ManifestRequest r, const std::shared_ptr<const SessionKvGeometry>& g) {
      r.kv_geometry = g;
      return models::common::generate_tree_manifest(td, r, opts).manifest;
    };
    const auto is_visit_state = [](const ResourceObject& o) {
      return o.owner.kind == OwnerKind::visit &&
             (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft ||
              o.kind == ObjectKind::recurrent_state);
    };
    const auto state_count = [&](const ResourceManifest& m) {
      int n = 0;
      for (const auto& o : m.objects) n += is_visit_state(o) ? 1 : 0;
      return n;
    };
    const auto state_bytes = [&](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (is_visit_state(o)) b += o.bytes;
      return b;
    };
    const auto keys_of = [](const ResourceManifest& m) {
      std::set<uint64_t> keys;
      for (const auto& o : m.objects) keys.insert(o.key);
      return keys;
    };
    const auto uses_legal = [](const ResourceManifest& m) {
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (u.object < 0 || size_t(u.object) >= m.objects.size()) return false;
      return true;
    };
    const auto state_uses = [&](const ResourceManifest& m) {
      int n = 0;
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (is_visit_state(m.objects[size_t(u.object)])) ++n;
      return n;
    };
    const auto weight_bytes = [](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::embed_weights ||
            o.kind == ObjectKind::head_weights || o.kind == ObjectKind::drafter_weights)
          b += o.bytes;
      return b;
    };
    const auto count_kind_owner = [](const ResourceManifest& m, ObjectKind kind, OwnerKind owner) {
      int n = 0;
      for (const auto& o : m.objects) n += o.kind == kind && o.owner.kind == owner;
      return n;
    };

    const ResourceManifest owner_m = gen(round_req, owner_geo);
    const ResourceManifest off_m = gen(round_req, off_geo);
    const ResourceManifest owner_again = gen(round_req, owner_geo);
    check(owner_m.refusal.empty() && state_count(owner_m) > 0 && state_uses(owner_m) > 0 && uses_legal(owner_m),
          "OFF builder, owner: visit K/V and draft objects published and used");
    check(count_kind_owner(owner_m, ObjectKind::kv_draft, OwnerKind::visit) == 1,
          "OFF builder, owner: the global visit's 2-bit draft object");
    check(off_m.refusal.empty() && state_count(off_m) == 0 && state_uses(off_m) == 0 && uses_legal(off_m),
          "OFF builder: no visit K/V, draft or recurrent objects, and no uses of them");
    check(weight_bytes(off_m) == weight_bytes(owner_m) &&
              count_kind_owner(off_m, ObjectKind::kv_exact, OwnerKind::model) ==
                  count_kind_owner(owner_m, ObjectKind::kv_exact, OwnerKind::model) &&
              count_kind_owner(owner_m, ObjectKind::kv_exact, OwnerKind::model) == 2 &&
              off_m.steps.size() == owner_m.steps.size(),
          "OFF builder: weights, the drafter's own K/V and the steps stand");
    bool same_workspace = off_m.steps.size() == owner_m.steps.size();
    for (size_t i = 0; same_workspace && i < off_m.steps.size(); ++i)
      same_workspace = off_m.steps[i].workspace_bytes() == owner_m.steps[i].workspace_bytes();
    check(same_workspace, "OFF builder: every step's workspace is the owner's");
    std::set<uint64_t> want_keys = keys_of(owner_m);
    for (const auto& o : owner_m.objects)
      if (is_visit_state(o)) want_keys.erase(o.key);
    check(keys_of(off_m) == want_keys && keys_of(owner_again) == keys_of(owner_m) &&
              state_count(owner_again) == state_count(owner_m) && off_geo->paged_kv_off(),
          "OFF builder: retained keys are the owner's minus the visit state's; owner again is unchanged");
    uint64_t total_owner = 0, total_off = 0;
    for (const auto& o : owner_m.objects) total_owner += o.bytes;
    for (const auto& o : off_m.objects) total_off += o.bytes;
    check(total_owner - total_off == state_bytes(owner_m),
          "OFF builder: the manifest charges exactly the visit state less (no double charge)");

    const ResourceManifest unknown_m = gen(round_req, unknown_arena_geo);
    check(unknown_m.refusal.empty() && state_count(unknown_m) == state_count(owner_m),
          "OFF builder: all-arena homes under an unknown mode publish as before (never inferred)");
    // A cache in tiers and its copy are the session's own, billed by its quote; the other caches keep their objects.
    const ResourceManifest tiered = gen(round_req, geo({KvHome::tiered, KvHome::paged}, PagedKvMode::unknown));
    check(tiered.refusal.empty() && uses_legal(tiered) &&
              count_kind_owner(tiered, ObjectKind::kv_draft, OwnerKind::visit) == 0 &&
              count_kind_owner(tiered, ObjectKind::kv_exact, OwnerKind::visit) == 2 &&
              count_kind_owner(owner_m, ObjectKind::kv_exact, OwnerKind::visit) == 4,
          "tiered home: the global cache's K, V and copy are no objects, the window cache's K and V are");
    check(count_kind_owner(tiered, ObjectKind::recurrent_state, OwnerKind::visit) ==
                  count_kind_owner(owner_m, ObjectKind::recurrent_state, OwnerKind::visit) &&
              weight_bytes(tiered) == weight_bytes(owner_m) && tiered.steps.size() == owner_m.steps.size(),
          "tiered home: the recurrent states, the weights and the steps stand");
    ManifestRequest tiered_indexed = round_req;
    tiered_indexed.kv_indexed = true;
    const ResourceManifest tiered_read = gen(tiered_indexed, geo({KvHome::tiered, KvHome::paged}, PagedKvMode::unknown));
    check(tiered_read.refusal.empty() && uses_legal(tiered_read) && state_count(tiered_read) == state_count(tiered),
          "tiered home: a round reading through the copy states no object of it either");
    // A copy stated by hand on a visit that holds no cache of its own (layer 0's GDN) has no home to look up.
    ModuleNode stray_copy = td;
    stray_copy.children[1].children[0].children[0].states.push_back(td.children[1].children[1].children[0].states[1]);
    ManifestRequest tiered_req = round_req;
    tiered_req.kv_geometry = geo({KvHome::tiered, KvHome::paged}, PagedKvMode::unknown);
    const ResourceManifest stray = models::common::generate_tree_manifest(stray_copy, tiered_req, opts).manifest;
    check(stray.refusal.empty() && uses_legal(stray) &&
              count_kind_owner(stray, ObjectKind::kv_draft, OwnerKind::visit) == 1,
          "tiered home: a copy on a visit holding no cache looks up no home, and is stated in the slots");
    const ResourceManifest hosted_off = gen(round_req, geo({KvHome::hosted_qsa, KvHome::arena}, PagedKvMode::off));
    check(hosted_off.refusal.empty() && state_count(hosted_off) == 0,
          "OFF builder: a hosted QSA home under OFF is legal and excluded like the arena's");

    const ResourceManifest mixed_off = gen(round_req, geo({KvHome::paged, KvHome::arena}, PagedKvMode::off));
    check(mixed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && mixed_off.objects.empty(),
          "OFF builder: an OFF geometry with a paged home is refused (" + mixed_off.refusal + ")");
    ManifestRequest indexed_req = round_req;
    indexed_req.kv_indexed = true;
    const ResourceManifest indexed_off = gen(indexed_req, off_geo);
    check(indexed_off.refusal.find("indexed") != std::string::npos &&
              indexed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && indexed_off.objects.empty(),
          "OFF builder: indexed under OFF refuses instead of pretending a draft plane ran (" +
              indexed_off.refusal + ")");
    const ResourceManifest indexed_owner = gen(indexed_req, owner_geo);
    int draft_uses = 0;
    for (const auto& st : indexed_owner.steps)
      for (const auto& u : st.uses)
        if (indexed_owner.objects[size_t(u.object)].kind == ObjectKind::kv_draft) ++draft_uses;
    check(indexed_owner.refusal.empty() && draft_uses > 0 && count_kind_owner(indexed_owner, ObjectKind::kv_draft, OwnerKind::visit) == 1,
          "OFF builder, owner indexed: the draft plane is published and read as before");

    // The round graph is paid once: CUDA's seq_size counts the session's round graphs in unpaged_device (graph_room),
    // which the device budget takes off before the walk, so a round states no graph object for the walk to hold
    // again (it held a whole 2 MiB granule for the 128 KiB object, and the backend mapped a pool slot for it).  The
    // floor keeps a graph resident and everything else streamed or lent, so its resident bytes are the graph's alone.
    ManifestRequest moved_req = round_req;
    moved_req.gather_rows = 8, moved_req.ring_slots = 2, moved_req.ring_slot_bytes = 4096;
    ManifestRequest prompt_req;
    prompt_req.phase = ManifestPhase::prefill, prompt_req.rows = 16, prompt_req.pass_rows = 16;
    prompt_req.context = 64;
    for (const auto& [what, m] : std::initializer_list<std::pair<const char*, ResourceManifest>>{
             {"owner round", owner_m},
             {"OFF round", off_m},
             {"unknown round", unknown_m},
             {"round with the mover's staging", gen(moved_req, owner_geo)},
             {"prompt pass", gen(prompt_req, owner_geo)}}) {
      const plan::WalkResult floor = plan::walk(m, plan::floor_plan(m));
      check(m.refusal.empty() && !m.objects.empty() && count_kind_owner(m, ObjectKind::graph, OwnerKind::region) == 0 &&
                floor.valid && floor.resident_bytes == 0,
            std::string("round graph paid once (") + what + "): no graph object, nothing resident on the floor (" +
                std::to_string(floor.resident_bytes) + " B)");
    }
    const ResourceManifest moved_m = gen(moved_req, owner_geo);
    check(count_kind_owner(moved_m, ObjectKind::staging, OwnerKind::mover) == 2 &&
              moved_m.objects.size() == owner_m.objects.size() + 2,
          "round graph paid once: the mover's gather buffer and streaming ring still stand beside it");
  }

  // The target's one embedding table read outside the embedding step (DrafterWeightPart::draft_embed_read and
  // context_embed_read, on one part a drafter): DFlash2's draft gathers its block's rows, or reads the whole table
  // through the target head tied to it, and its context none; an MTP layer's context and draft gather their tokens'
  // rows, its draft's pick the whole table through a tied head; no read stated when the description holds another
  // embedding.  Through the generator: one use of the one embed object a step that reads it, nothing else changed.
  {
    using models::drafters::DrafterWeightPart;
    const auto untie = [](Model* m) {
      m->d.blocks[size_t(m->pass.head_block)].head.w = m->d.w({V, H});
      m->pass.tied = false;
    };
    const auto parts_of = [](const Model& m) {
      const flyx_model_desc dm = m.d.view();
      return models::drafters::drafter_weight_parts(
          dm, [&](int w) { return models::common::packed_weight_bytes(dm, w); });
    };
    const auto reads = [](const DrafterWeightPart& p, EmbedRead draft, EmbedRead context) {
      return p.draft_embed_read == draft && p.context_embed_read == context;
    };
    Model df_tied, df_untied, mtp_tied, mtp_untied, both_untied, two_tables, df_all_rows;
    make(&df_tied, 0, true);
    make(&df_untied, 0, true);
    untie(&df_untied);
    make(&df_all_rows, 0, true);
    untie(&df_all_rows);
    df_all_rows.d.blocks[size_t(df_all_rows.pass.head_block)].head.vocab_out = 0;  // samples all its rows
    make(&mtp_tied, 0, false);
    add_mtp(&mtp_tied, true, false, false);
    make(&mtp_untied, 0, false);
    untie(&mtp_untied);
    add_mtp(&mtp_untied, true, false, false);
    make(&both_untied, 0, true);
    untie(&both_untied);
    add_mtp(&both_untied, true, false, false);
    make(&two_tables, 0, true);
    {
      flyx_block e2{};
      e2.kind = FLYX_BLOCK_EMBED;
      e2.embed.hidden = H, e2.embed.vocab = V, e2.embed.table = two_tables.d.w({V, H}), e2.embed.norm = kNoNorm;
      two_tables.d.add(e2);
    }
    const auto pdt = parts_of(df_tied), pdu = parts_of(df_untied), pmt = parts_of(mtp_tied),
               pmu = parts_of(mtp_untied), p2 = parts_of(two_tables);
    check(pdt.size() == 3 && reads(pdt[0], EmbedRead::whole_table, EmbedRead::none) &&
              reads(pdt[1], EmbedRead::none, EmbedRead::none) && reads(pdt[2], EmbedRead::none, EmbedRead::none),
          "DFlash2 under a tied head: its header's draft reads the whole table, its context none, its layers none");
    check(pdu.size() == 3 && reads(pdu[0], EmbedRead::token_rows, EmbedRead::none) &&
              reads(pdu[1], EmbedRead::none, EmbedRead::none),
          "DFlash2 under its own head: its draft gathers its block's rows");
    check(pmt.size() == 2 && reads(pmt[0], EmbedRead::whole_table, EmbedRead::token_rows) &&
              reads(pmt[1], EmbedRead::none, EmbedRead::none),
          "an MTP layer under a tied head: its context gathers its rows, its draft reads the whole table");
    check(pmu.size() == 2 && reads(pmu[0], EmbedRead::token_rows, EmbedRead::token_rows) &&
              reads(pmu[1], EmbedRead::none, EmbedRead::none),
          "an MTP layer under its own head: context and draft gather their rows");
    check(p2.size() == 3 && reads(p2[0], EmbedRead::none, EmbedRead::none),
          "beside a second embedding, no read is stated (the manifest's embed object is no longer the only table)");
    // The pick through the target's head (DrafterWeightPart::draft_reads_target_head): DFlash2's header and an MTP
    // layer's context part under an untied head; under a tied one the whole table's read stands for it.  Through the
    // generator: the round reads what a pick of the untied head reads, once a draft step where an MTP layer drafts
    // (the head's draft_step_bytes), else once; the whole head where the backend scans no 1-bit copy of it
    // (ManifestGenOptions::draft_pick_rows 0), else the rows it scores (read in place), of all V rows of the head
    // (a head that names no vocabulary of its own too: the embedding table's).
    check(pdt.size() == 3 && pdu.size() == 3 && pmt.size() == 2 && pmu.size() == 2 &&
              !pdt[0].draft_reads_target_head && pdu[0].draft_reads_target_head && !pdu[1].draft_reads_target_head &&
              !pdu[2].draft_reads_target_head && !pmt[0].draft_reads_target_head && pmu[0].draft_reads_target_head &&
              !pmu[1].draft_reads_target_head,
          "DFlash2's header and an MTP layer's context part pick through an untied target head, no part a tied one");
    for (const int pick_rows : {0, 16}) {  // 16 rows of the 512 a drafted row: a share of the head
      interfaces::ManifestGenOptions popts = opts;
      popts.draft_pick_rows = pick_rows;
      for (const Model* mm : {&df_untied, &mtp_untied, &both_untied, &df_tied, &mtp_tied, &df_all_rows}) {
        const bool tied = mm == &df_tied || mm == &mtp_tied, steps = mm == &mtp_untied || mm == &both_untied;
        const ModuleNode t = tree(*mm);
        const ResourceManifest rm = models::common::generate_tree_manifest(t, round, popts).manifest;
        int h = -1, round_reads = 0;
        uint64_t round_read = 0;
        const int vocab = V;
        for (const auto& o : rm.objects)
          if (o.kind == ObjectKind::head_weights) h = o.id;
        const uint64_t hb = h >= 0 ? rm.objects[size_t(h)].bytes : 0;
        // A pick of a row: the rows it scores, of every row of the head.
        const uint64_t row_pick =
            pick_rows && vocab > pick_rows ? uint64_t(std::ceil(double(hb) * (double(pick_rows) / double(vocab)))) : hb;
        for (const auto& st : rm.steps)
          for (const auto& u : st.uses) {
            if (st.kind != StepKind::drafter_round || h < 0 || u.object != h || u.bytes != hb) continue;
            const uint64_t want = pick_rows ? std::min<uint64_t>(
                                                  hb, uint64_t(std::ceil(double(hb) * (double(pick_rows) *
                                                                                       double(std::max(st.rows, 1)) /
                                                                                       double(vocab)))))
                                            : hb;
            round_reads += u.read_in_place_bytes == want;
            round_read = u.read_in_place_bytes;
          }
        check(h >= 0 && round_reads == (tied ? 0 : 1) && (tied || !pick_rows || round_read < hb) &&
                  rm.objects[size_t(h)].draft_step_bytes == (steps ? row_pick : 0),
              std::string(tied ? "tied head: the round reads it through the table alone"
                               : steps ? "untied head, an MTP layer drafting: the round reads a pick, once a draft step"
                               : mm == &df_all_rows ? "untied head of no vocabulary of its own, DFlash2 alone: a pick, once"
                                                    : "untied head, DFlash2 alone: the round reads a pick, once") +
                  (pick_rows ? " (16 rows a drafted row)" : " (the whole head)"));
      }
    }
    const ModuleNode tmt = tree(mtp_tied);
    check(tmt.children.size() == 4 && tmt.children[2].weights.size() == 2 &&
              tmt.children[2].weights[0].embed_read == EmbedRead::whole_table &&
              tmt.children[2].weights[0].context_embed_read == EmbedRead::token_rows &&
              tmt.children[2].weights[1].embed_read == EmbedRead::none &&
              tmt.children[3].weights[0].embed_read == EmbedRead::whole_table,
          "the drafter node's weight blocks carry the parts' reads; the decoder's tied head reads the whole table");
    const ModuleNode tmu = tree(mtp_untied);
    check(tmu.children.size() == 4 && tmu.children[3].weights[0].embed_read == EmbedRead::none &&
              tmu.children[3].weights[0].bytes == 2ull * V * H + 4 * H,
          "a head of its own holds its matrix and norm and reads no table");

    // Through the generator: DFlash2 and an MTP layer under an untied head, then tied.
    for (const Model* mm : {&both_untied, &mtp_tied}) {
      const bool tied = mm == &mtp_tied;
      const std::string at = tied ? "an MTP layer, tied head: " : "DFlash2 and an MTP layer, own head: ";
      const ModuleNode tt = tree(*mm);
      const ResourceManifest rm = models::common::generate_tree_manifest(tt, round, opts).manifest;
      const ResourceManifest prm = models::common::generate_tree_manifest(tt, prompt, opts).manifest;
      int e = -1, embeds = 0;
      for (const auto& o : rm.objects)
        if (o.kind == ObjectKind::embed_weights) e = o.id, ++embeds;
      const uint64_t eb = e >= 0 ? rm.objects[size_t(e)].bytes : 0, row = eb / uint64_t(V);
      check(rm.refusal.empty() && prm.refusal.empty() && embeds == 1 && row > 0, at + "one embed object");
      const auto named = [&](const ResourceStep& st) {
        std::vector<StepUse> us;
        for (const auto& u : st.uses)
          if (u.object == e) us.push_back(u);
        return us;
      };
      // A tied head's step reads the whole table, once, where it computes logits.
      int head_reads = 0;
      const auto head_ok = [&](const std::vector<StepUse>& us) {
        head_reads += int(us.size());
        return us.empty() || (tied && us.size() == 1 && us[0].bytes == eb && us[0].read_in_place_bytes == eb);
      };
      int round_steps = 0;
      bool round_ok = true;
      for (const auto& st : rm.steps) {
        const auto us = named(st);
        if (st.kind == StepKind::drafter_round) {
          ++round_steps;
          const uint64_t want = tied ? eb : std::min(eb, row * uint64_t(std::max(st.rows, round.round_rows)));
          round_ok = round_ok && us.size() == 1 && us[0].bytes == eb && us[0].read_in_place_bytes == want;
        } else if (st.kind == StepKind::head) {
          round_ok = round_ok && head_ok(us);
        } else if (st.kind != StepKind::embed) {
          round_ok = round_ok && us.empty();
        }
      }
      check(round_steps == 1 && round_ok && head_reads == (tied ? 1 : 0),
            at + "the round names the table once (" + std::string(tied ? "whole" : "its rows") +
                "), no other step but the embedding's" + (tied ? " and the tied head's (whole)" : ""));
      int context_steps = 0;
      bool context_ok = true;
      head_reads = 0;
      for (const auto& st : prm.steps) {
        const auto us = named(st);
        if (st.kind == StepKind::drafter_context) {
          ++context_steps;
          // rows past the table's own count read it no more than whole
          context_ok = context_ok && us.size() == 1 && us[0].read_in_place_bytes == std::min(eb, row * uint64_t(st.rows));
        } else if (st.kind == StepKind::head) {
          context_ok = context_ok && head_ok(us);
        } else if (st.kind != StepKind::embed) {
          context_ok = context_ok && us.empty();
        }
      }
      check(context_steps > 0 && context_ok && (head_reads > 0) == tied,
            at + "each prompt context step gathers its rows' tokens, once" +
                (tied ? "; the tied head's step reads the whole table" : ""));
    }
  }

  // An adapter of rank 4 (the Hub has ranks 1 to 4) takes the workspace of the rank 8 the backend pads it to.
  {
    Model lora4;
    make(&lora4, 4, false);
    const ModuleNode t4 = tree(lora4);
    for (int rows : {1, 64, 4096})
      check(ws(t4.children[1].children[0].children[0], rows, true) ==
                ws(tl.children[1].children[0].children[0], rows, true),
            "a rank-4 adapter's workspace: a rank-8 one's, at " + std::to_string(rows) + " rows");
  }

  // FLYX_GATE_SEPARATE with gate_lora-only vs full 4-input adapters: active-only adapter_sizing carve in dense
  // weights and exact padded in_rank workspace sizing (gate_lora-only bills 1 active input linear; q+k+v+gate bills 4).
  {
    Model sep_plain, sep_gate, sep_all_in;
    make(&sep_plain, 0, false);
    make(&sep_gate, 0, false);
    make(&sep_all_in, 0, false);
    for (Model* m : {&sep_plain, &sep_gate, &sep_all_in}) {
      auto& a = m->d.blocks[size_t(m->global_attn)].attn;
      a.gate = FLYX_GATE_SEPARATE;
      a.q = m->d.w({kHeads * kHd, H});
      a.gate_w = m->d.w({kHeads * kHd, H});
    }
    auto& ga = sep_gate.d.blocks[size_t(sep_gate.global_attn)].attn;
    ga.gate_lora = {sep_gate.d.w({4, H}), sep_gate.d.w({kHeads * kHd, 4}), 4, 2.0f, -1, -1, 0, 0};
    auto& fa = sep_all_in.d.blocks[size_t(sep_all_in.global_attn)].attn;
    fa.lora[FLYX_LIN_Q] = {sep_all_in.d.w({4, H}), sep_all_in.d.w({kHeads * kHd, 4}), 4, 2.0f, -1, -1, 0, 0};
    fa.gate_lora = {sep_all_in.d.w({4, H}), sep_all_in.d.w({kHeads * kHd, 4}), 4, 2.0f, -1, -1, 0, 0};
    fa.lora[FLYX_LIN_K] = {sep_all_in.d.w({4, H}), sep_all_in.d.w({kKv * kHd, 4}), 4, 2.0f, -1, -1, 0, 0};
    fa.lora[FLYX_LIN_V] = {sep_all_in.d.w({4, H}), sep_all_in.d.w({kKv * kHd, 4}), 4, 2.0f, -1, -1, 0, 0};
    const ModuleNode tp = tree(sep_plain), tg = tree(sep_gate), tf = tree(sep_all_in);
    const uint64_t plain_bytes = tp.children[1].children[1].children[0].weights.at(0).bytes;
    const uint64_t gate_bytes = tg.children[1].children[1].children[0].weights.at(0).bytes;
    const uint64_t expected_adapter = interfaces::adapter_sizing::block_bytes(sep_gate.d.view(), sep_gate.global_attn);
    check(expected_adapter > 0 && gate_bytes == plain_bytes + expected_adapter,
          "FLYX_GATE_SEPARATE gate_lora-only: dense weights bill active gate_lora adapter carve");
    const uint64_t ws_plain = ws(tp.children[1].children[1].children[0], 64, true);
    const uint64_t ws_gate = ws(tg.children[1].children[1].children[0], 64, true);
    const uint64_t ws_all = ws(tf.children[1].children[1].children[0], 64, true);
    check(ws_gate > ws_plain && ws_all > ws_gate,
          "FLYX_GATE_SEPARATE: gate_lora-only widens workspace, and 4 active input linears widen it further");
  }

  // gpt-oss's layers: sinks, a window, routed experts with biases.
  {
    Model oss, oss_dense;
    make_oss(&oss, false);
    make_oss(&oss_dense, true);
    const ModuleNode to = tree(oss, false, /*paged_copy=*/false), tod = tree(oss_dense, false, false);
    const flyx_model_desc od = oss.d.view();
    const auto& ol = to.children[1].children;
    check(ol.size() == 2 && ol[0].children.size() == 2 && ol[1].children[1].kind == ModuleKind::moe,
          "routed experts: the layer's FFN node");
    const auto& win = ol[0].children[0].states;
    const KvCache& win_kv = std::get<KvCache>(win.at(0).data);
    check(win.size() == 1 && !win_kv.allow_scaled && win_kv.window == 128, "a window's K/V: binary16, at its window");
    check(ol[1].children[0].states.size() == 1 && ol[1].children[0].states[0].object_kind == ObjectKind::kv_exact,
          "global attention where the sessions keep their own copy: exact K/V, no paged draft");
    const ModuleNode with_copy = tree(oss);
    check(with_copy.children[1].children[1].children[0].states.size() == 2 &&
              with_copy.children[1].children[1].children[0].states[1].object_kind == ObjectKind::kv_draft,
          "the same layer where the model states the paged copy: exact K/V and the 2-bit draft");
    const ModuleNode& experts = ol[1].children[1];
    const flyx_moe_block& mb = od.blocks[size_t(oss.ffns[1])].moe;
    uint64_t own = 0;
    for (int wi : {mb.norm.w, mb.router, mb.router_logit_b, mb.gate_b, mb.up_b, mb.down_b})
      own += models::common::packed_weight_bytes(od, wi);
    check(experts.weights.size() == 1 && experts.weights[0].kind == ObjectKind::dense_weights &&
              experts.weights[0].bytes == own,
          "routed experts: the layer's own weights packed, the experts' biases with them");
    const uint64_t banks = 3ull * 2 * kOssExperts * I * H;  // gate, up and down, bf16
    uint64_t groups = 0;
    bool one_each = experts.children.size() == size_t(kOssExperts);
    for (const auto& e : experts.children) {
      one_each = one_each && e.kind == ModuleKind::expert && e.weights.size() == 1 &&
                 e.weights[0].kind == ObjectKind::expert_group && e.weights[0].top_k == kOssTopK;
      groups += e.weights.empty() ? 0 : e.weights[0].bytes;
    }
    check(one_each && groups == banks, "an expert group an expert, their bytes the gate, up and down banks'");
    check(ws(ol[1].children[1], 4096, true) == ws(ol[0].children[0], 4096, true) &&
              ws(ol[1].children[1], 4096, true) > ws(tod.children[1].children[1].children[1], 4096, true),
          "the routed pairs widen the workspace every layer shares");
  }
  {
    Model looped;
    make_oss(&looped, false);
    looped.d.blocks[size_t(looped.ffns[0])].moe.loop_rank = 4;
    bool threw = false;
    try {
      tree(looped);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "routed experts with parts the tree does not size (a loop's) are refused");
  }

  {
    // Gemma 4's layers: a dense layer, then one with experts beside its MLP.
    Model g;
    make_oss(&g, true);
    Desc& d = g.d;
    for (int b : g.mixers) {
      flyx_attn_block& a = d.blocks[size_t(b)].attn;
      a.sinks = -1, a.has_post_norm = 1, a.post_norm = d.norm(H);
    }
    flyx_attn_block& global = d.blocks[size_t(g.global_attn)].attn;
    global.v_from_k = 1, global.v = -1;
    for (int b : g.ffns) {
      flyx_mlp_block& f = d.blocks[size_t(b)].mlp;
      f.act = FLYX_MOE_GELU_TANH, f.has_post_norm = 1, f.post_norm = d.norm(H);
    }
    {
      flyx_mlp_block& dense = d.blocks[size_t(g.ffns[0])].mlp;
      dense.has_out_scale = 1, dense.out_scale = d.w({1});
    }
    const int beside = g.ffns[1];
    g.ffns[1] = oss_moe(d);
    flyx_moe_block& e = d.blocks[size_t(g.ffns[1])].moe;
    e.router_logit_b = e.gate_b = e.up_b = e.down_b = -1;
    e.has_mlp = 1, e.mlp = beside;
    e.has_router_norm = 1, e.router_norm = kNoNorm, e.router_in = d.w({H});
    e.has_expert_scale = 1, e.expert_scale = d.w({kOssExperts});
    e.has_post_norm = 1, e.post_norm = d.norm(H);
    e.has_out_norm = 1, e.out_norm = d.norm(H), e.out_scale = d.w({1});
    const flyx_model_desc gd = d.view();
    auto bytes = [&](std::initializer_list<int> ws) {
      uint64_t b = 0;
      for (int wi : ws) b += models::common::packed_weight_bytes(gd, wi);
      return b;
    };
    const ModuleNode t = tree(g, false, /*paged_copy=*/false);
    const auto& gl = t.children[1].children;
    const flyx_attn_block& ga = gd.blocks[size_t(g.global_attn)].attn;
    const flyx_mlp_block& gm = gd.blocks[size_t(beside)].mlp;
    // Read after every append: oss_moe(d) may reallocate d.blocks.
    const flyx_mlp_block& dense = gd.blocks[size_t(g.ffns[0])].mlp;
    check(gl.size() == 2 && gl[1].children[0].weights.at(0).bytes ==
                                bytes({ga.norm.w, ga.q, ga.k, ga.o, ga.post_norm.w}),
          "Gemma 4's global attention: its norm after o counted, no v of its own");
    check(gl[0].children[1].kind == ModuleKind::mlp &&
              gl[0].children[1].weights.at(0).bytes ==
                  bytes({dense.norm.w, dense.gate, dense.up, dense.down, dense.post_norm.w, dense.out_scale}),
          "Gemma 4's MLP: its norm after down and the layer's scalar counted");
    const ModuleNode& gx = gl[1].children[1];
    const uint64_t router_part = bytes({e.norm.w, e.router, e.router_in, e.expert_scale, e.post_norm.w,
                                        e.out_norm.w, e.out_scale}),
                   beside_part = bytes({gm.norm.w, gm.gate, gm.up, gm.down, gm.post_norm.w});
    check(gx.kind == ModuleKind::moe && gx.dims.shared_inter == I &&
              gx.weights.at(0).bytes == router_part + beside_part,
          "Gemma 4's experts: the MLP beside them, the router's scale, the experts' scales and the norms around both "
          "in the layer's dense bytes, the MLP an every-row FFN beside them");
    check(gx.dims.moe_router_bytes == double(router_part) && gx.dims.moe_shared_bytes == double(beside_part),
          "Gemma 4's experts: the MLP beside them priced once, in the shared stage, at its real bytes; the router "
          "stage its own weights alone");
    check(gx.children.size() == size_t(kOssExperts), "Gemma 4's experts: an expert group an expert");
    {
      Model r = g;
      r.d.blocks[size_t(beside)].mlp.has_per_layer = 1;
      bool refused = false;
      try {
        tree(r);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      check(refused, "Gemma 4's E2B and E4B layers: a per-layer MLP beside experts refused");
    }
  }

  {
    // Gemma 4's E2B and E4B: a window layer and a global one, then one of each reading theirs (q and o alone), an
    // input of its own for every layer through a stage after each MLP.
    constexpr int kLayers = 4, kPl = 512;  // every layer's inputs of a row: wider than any layer's projections
    Model e;
    Desc& d = e.d;
    auto shared_attention = [&](int source) {
      const flyx_attn_block src = d.blocks[size_t(source)].attn;
      flyx_block b{};
      b.kind = FLYX_BLOCK_ATTN;
      flyx_attn_block& a = b.attn;
      a.hidden = H, a.n_heads = kHeads, a.n_kv = kKv, a.head_dim = kHd, a.rot_dim = kHd;
      a.norm = d.norm(H), a.q_norm = d.norm(kHd), a.k_norm = kNoNorm;
      a.q = d.w({kHeads * kHd, H}), a.o = d.w({H, kHeads * kHd}), a.k = a.v = -1;
      a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
      a.has_post_norm = 1, a.post_norm = d.norm(H);
      a.window = src.window, a.kv = src.kv, a.kv_shared = 1;
      return d.add(b);
    };
    const int window = attention(d, 128), global = attention(d, 0);
    d.blocks[size_t(window)].attn.kv = 0, d.blocks[size_t(global)].attn.kv = 1;
    e.mixers = {window, global, shared_attention(window), shared_attention(global)};
    flyx_block pb{};
    pb.kind = FLYX_BLOCK_PER_LAYER_INPUT;
    pb.per_layer_input.hidden = H, pb.per_layer_input.layers = kLayers, pb.per_layer_input.dim = kPl;
    pb.per_layer_input.vocab = V, pb.per_layer_input.table = d.w({V, kLayers * kPl});
    pb.per_layer_input.proj = d.w({kLayers * kPl, H}), pb.per_layer_input.norm = d.norm(kPl);
    const int inputs = d.add(pb);
    for (int i = 0; i < kLayers; ++i) {
      e.ffns.push_back(mlp(d));
      flyx_mlp_block& f = d.blocks[size_t(e.ffns.back())].mlp;
      f.has_post_norm = 1, f.post_norm = d.norm(H);
      f.has_per_layer = 1, f.per_layer_input = inputs, f.per_layer_index = i;
      f.per_layer_gate = d.w({kPl, H}), f.per_layer_proj = d.w({H, kPl}), f.per_layer_norm = d.norm(H);
    }
    add_pass(&e);
    const flyx_model_desc ed = d.view();
    auto bytes = [&](std::initializer_list<int> ws) {
      uint64_t b = 0;
      for (int wi : ws) b += models::common::packed_weight_bytes(ed, wi);
      return b;
    };
    const ModuleNode t = tree(e, false, /*paged_copy=*/false);
    const auto& el = t.children[1].children;
    check(el.size() == size_t(kLayers), "E2B's and E4B's layers: a layer for each, the per-layer input block none");
    for (int i = 2; i < kLayers; ++i) {
      const ModuleNode& an = el[size_t(i)].children[0];
      const flyx_attn_block& a = ed.blocks[size_t(e.mixers[size_t(i)])].attn;
      check(an.states.empty() && an.inputs.size() == 1 && an.inputs[0].object_kind == ObjectKind::kv_exact &&
                an.inputs[0].part == i - 2 && std::get<KvCache>(an.inputs[0].data).window == (i == 2 ? 128 : 0) &&
                std::get<KvCache>(an.inputs[0].data).n_kv == kKv,
            "a layer on another's K/V: no cache of its own, the cache of the layer that writes it its input");
      check(an.weights.at(0).bytes == bytes({a.norm.w, a.q, a.o, a.q_norm.w, a.post_norm.w}),
            "a layer on another's K/V: its q and o alone in its dense bytes");
    }
    check(el[0].children[0].states.size() == 1 && el[0].children[0].inputs.empty(),
          "the layer that writes the K/V holds its cache");
    const flyx_mlp_block& f0 = ed.blocks[size_t(e.ffns[0])].mlp;
    check(el[0].children[1].weights.at(0).bytes ==
              bytes({f0.norm.w, f0.gate, f0.up, f0.down, f0.post_norm.w, f0.per_layer_gate, f0.per_layer_proj,
                     f0.per_layer_norm.w}),
          "a per-layer stage: its gate, projection and norm in its MLP's dense bytes");
    {
      Model narrow = e;
      narrow.d.blocks[size_t(inputs)].per_layer_input.layers = 1;
      narrow.d.blocks[size_t(inputs)].per_layer_input.dim = 8;
      check(ws(el[0].children[0], 64, true) > ws(tree(narrow, false, false).children[1].children[0].children[0], 64, true),
            "every layer's inputs of a row widen the shared workspace");
    }
    // Through the manifest generator: planes for the two layers that write them; a reading visit's steps name its
    // source's planes over the same positions, read alone.
    for (const bool prefill : {true, false}) {
      ManifestRequest req;
      if (prefill) {
        req.rows = 300, req.pass_rows = 256, req.pos_begin = 100, req.context = 400;
      } else {
        req.phase = ManifestPhase::decode, req.round_rows = 8, req.context = 400;
      }
      const ResourceManifest em = models::common::generate_tree_manifest(t, req, opts).manifest;
      std::map<int, std::vector<int>> planes;  // owner visit -> its K and V objects
      for (const auto& o : em.objects)
        if (o.kind == ObjectKind::kv_exact) planes[o.owner.index].push_back(o.id);
      check(em.refusal.empty() && planes.size() == 2 && planes[0].size() == 2 && planes[1].size() == 2,
            "E2B's and E4B's layers: K and V planes for the layers that write them, none for those that read them");
      struct Use {
        int object;
        uint64_t offset, bytes;
        bool operator==(const Use&) const = default;
      };
      bool reads_source = true, writes_own = true;
      int reading_steps = 0;
      for (const ResourceStep& st : em.steps) {
        if (st.kind != StepKind::layer || st.visit < 2) continue;
        const ResourceStep* owner = nullptr;
        for (const ResourceStep& o : em.steps)
          if (o.kind == StepKind::layer && o.visit == st.visit - 2 && o.chunk == st.chunk && o.slice == st.slice)
            owner = &o;
        std::vector<Use> got, want;
        for (const StepUse& u : st.uses) {
          if (em.objects[size_t(u.object)].kind != ObjectKind::kv_exact) continue;
          reads_source = reads_source && u.access == Access::read && u.write_bytes == 0;
          got.push_back({u.object, u.offset, u.bytes});
        }
        bool wrote = false;
        for (const StepUse& u : owner ? owner->uses : std::vector<StepUse>{}) {
          if (em.objects[size_t(u.object)].kind != ObjectKind::kv_exact) continue;
          wrote = wrote || (u.access == Access::read_write && u.write_bytes > 0);
          writes_own = writes_own && em.objects[size_t(u.object)].owner.index == owner->visit;
          want.push_back({u.object, u.offset, u.bytes});
        }
        writes_own = writes_own && wrote;
        reads_source = reads_source && owner && !got.empty() && got == want;
        ++reading_steps;
      }
      check(reading_steps > 0 && reads_source && writes_own,
            std::string(prefill ? "a prompt's" : "a round's") +
                " steps of a layer on another's K/V: its source's planes over the positions the source's own step "
                "names, read alone; the source's step writes them");
    }
    {
      Model orphan = e;
      orphan.d.blocks[size_t(orphan.mixers[2])].attn.kv = 7;
      bool refused = false;
      try {
        tree(orphan);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      check(refused, "a layer reading a K/V no layer before it holds is refused");
    }
  }

  // NemoChonk's layers: FFN-less layers, the wide residual's READ and WRITE blocks among each layer's dense
  // weights and the READ before the head in the head object, a gated delta product, DSA attention, latent experts.
  {
    Model nc;
    const Chonk c = make_chonk(&nc);
    const flyx_model_desc cd = nc.d.view();
    const auto pb = [&](int w) { return models::common::packed_weight_bytes(cd, w); };
    const auto sum = [&](std::initializer_list<int> ws) {
      uint64_t b = 0;
      for (int w : ws) b += pb(w);
      return b;
    };
    // A READ's weights and norm, and its side read's where it has one; a WRITE's weights and retention.
    const auto extra = [&](int b) {
      const flyx_hc_block& h = cd.blocks[size_t(b)].hc;
      if (h.phase == FLYX_HC_WRITE) return sum({h.weights, h.retain});
      return sum({h.weights, h.norm.w}) + (h.has_side ? sum({h.side_weights, h.side_norm.w}) : 0);
    };
    // As NemoChonk builds it: no strata copy of K/V (a DSA layer selects its own positions).
    const ModuleNode ct = tree(nc, /*force_q8=*/false, /*paged_copy=*/false);
    const auto& cl = ct.children[1].children;
    check(cl.size() == 4 && cl[0].children.size() == 1 && cl[0].children[0].kind == ModuleKind::gdn &&
              cl[1].children.size() == 2 && cl[1].children[1].kind == ModuleKind::moe &&
              cl[2].children.size() == 2 && cl[2].children[1].kind == ModuleKind::mlp &&
              cl[3].children.size() == 1 && cl[3].children[0].kind == ModuleKind::attention,
          "ffns[i] -1: a layer of its mixer alone; the others their mixer, then their FFN");
    bool extras_ok = cl.size() == 4 && pb(0) > 0;
    for (size_t i = 0; extras_ok && i < cl.size(); ++i) {
      uint64_t want = 0;
      for (int x : nc.extras[i]) want += extra(x);
      const auto& mw = cl[i].children[0].weights;
      extras_ok = mw.size() == 2 && mw[1].kind == ObjectKind::dense_weights &&
                  mw[1].name == "L" + std::to_string(i) + " dense beside" && mw[1].bytes == want;
    }
    check(extras_ok,
          "each layer's READ and WRITE blocks with its mixer: their weights, a READ's norm and side read where it has "
          "them (never weight 0, which the zeroed fields name)");
    const flyx_hc_block& rh = cd.blocks[size_t(c.read_head)].hc;
    check(ct.children.back().kind == ModuleKind::head &&
              ct.children.back().weights.at(0).bytes == 4ull * H + pb(rh.weights),
          "the head object: the tied head's norm and the READ before it (its weights: no norm, no side read)");
    const flyx_gdn_block& g0 = cd.blocks[size_t(nc.mixers[0])].gdn;
    check(cl[0].children[0].weights.at(0).bytes == sum({g0.norm.w, g0.q, g0.k, g0.v, g0.z, g0.b, g0.a, g0.out,
                                                        g0.conv_w, g0.A_log, g0.dt_bias, g0.out_norm.w}),
          "a gated delta product: q, k and v apart in its dense bytes");
    const flyx_attn_block& a64 = cd.blocks[size_t(c.dsa64)].attn;
    const LayerDims& ad = cl[1].children[0].dims;
    check(cl[1].children[0].weights.at(0).bytes ==
                  sum({a64.norm.w, a64.q, a64.k, a64.v, a64.o, a64.index_q, a64.index_k, a64.index_w,
                       a64.index_q_in.w, a64.index_q_in.b, a64.index_k_out.w, a64.index_k_out.b}) &&
              ad.qsa_group == 1 && ad.qsa_keep == 64 && ad.qsa_index_heads == kIndexHeads &&
              ad.qsa_index_dim == kIndexDim,
          "DSA attention: its indexer's projections, head weights and LayerNorms in its dense bytes; one-token groups, "
          "its budget of them kept");
    const flyx_moe_block& e = cd.blocks[size_t(c.moe)].moe;
    const flyx_mlp_block& bm = cd.blocks[size_t(c.beside)].mlp;
    const ModuleNode& mx = cl[1].children[1];
    const uint64_t router_part = sum({e.norm.w, e.router, e.router_bias, e.latent_down, e.latent_up, e.latent_norm.w});
    const uint64_t beside_part = sum({bm.norm.w, bm.up, bm.down});
    check(mx.weights.at(0).bytes == router_part + beside_part && mx.dims.moe_router_bytes == double(router_part) &&
              mx.dims.moe_shared_bytes == double(beside_part) && mx.dims.shared_inter == I,
          "latent experts: the latent projections and the routed sum's norm with the router, the ungated MLP beside "
          "them in the shared stage");
    bool mxfp4 = mx.children.size() == size_t(kExperts);
    uint64_t banks = 0;
    for (const auto& x : mx.children) {
      mxfp4 = mxfp4 && x.weights.size() == 1 && x.weights[0].dtype == FLYX_DT_GGML_MXFP4;
      banks += x.weights.empty() ? 0 : x.weights[0].bytes;
    }
    check(mxfp4 && banks == 2 * kLatentBank && mx.dims.moe_expert_one_bytes == double(2 * kLatentBank) / kExperts,
          "squared-ReLU experts (gate -1): their up and down banks alone, in the banks' format (MXFP4)");

    // Through the generator: one dense object a layer, its mixer's, extras' and FFN's bytes; the head's with its READ.
    const ResourceManifest gm = models::common::generate_tree_manifest(ct, prompt, opts).manifest;
    bool dense_ok = gm.refusal.empty() && cl.size() == 4;
    for (size_t p = 0; dense_ok && p < cl.size(); ++p) {
      uint64_t want = 0;
      for (const auto& node : cl[p].children)
        for (const auto& w : node.weights) want += w.bytes;
      int found = 0;
      for (const auto& o : gm.objects)
        if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer && o.owner.index == int(p)) {
          ++found;
          dense_ok = dense_ok && o.bytes == want;
        }
      dense_ok = dense_ok && found == 1;
    }
    uint64_t head_object = 0;
    for (const auto& o : gm.objects) head_object += o.kind == ObjectKind::head_weights ? o.bytes : 0;
    check(dense_ok && head_object == ct.children.back().weights.at(0).bytes,
          "the manifest: a layer's dense object its nodes' weights, the READ before the head in the head's");

    // Through DecoderTree::manifest: the steps of each DSA layer name its selection, a native grouped indexer of
    // one-token blocks keeping its budget (64, 32 and 64: two selections), and the target cache the layer reads.
    auto geo = std::make_shared<SessionKvGeometry>();
    geo->kv_cap = 8192, geo->rows_cap = INT32_MAX, geo->wide_rows = 16;
    geo->cache_home = {KvHome::paged, KvHome::paged, KvHome::paged};
    const models::common::DecoderTreeSpec cs = spec_of(nc, /*force_q8=*/false, /*paged_copy=*/false);
    models::common::DecoderTree dt;
    ManifestRequest cp;
    cp.phase = ManifestPhase::prefill, cp.rows = 16, cp.pass_rows = 16, cp.context = 64, cp.kv_geometry = geo;
    ManifestRequest cr;
    cr.phase = ManifestPhase::decode, cr.round_rows = 8, cr.context = 64, cr.kv_geometry = geo;
    ManifestGenOptions q8;
    q8.force_q8_workspace = true;
    const int want_id[4] = {-1, 0, 1, 0}, want_cache[4] = {-1, 0, 1, 2};
    struct Case {
      const char* what;
      ManifestRequest req;
      ManifestGenOptions opts;
    };
    for (const Case& k : {Case{"a prompt pass", cp, {}}, Case{"a round", cr, {}},
                          Case{"a round with 8-bit inputs", cr, q8}}) {
      const std::string what = k.what;
      const ResourceManifest m = dt.manifest(cd, cs, k.req, k.opts).manifest;
      bool stamped = m.refusal.empty() && m.kv_indexers.size() == 2;
      for (size_t k = 0; stamped && k < m.kv_indexers.size(); ++k) {
        const KvIndexerSpec& s = m.kv_indexers[k];
        stamped = s.native && s.valid() && s.bits_per_elem == 0 && s.block_tokens == 1 &&
                  s.keep_blocks == (k == 0 ? 64 : 32);
      }
      int layer_steps[4] = {0, 0, 0, 0};
      for (const auto& st : m.steps) {
        if (st.kind != StepKind::layer) {
          stamped = stamped && st.kv_indexer == -1 && st.indexed_cache == -1;
          continue;
        }
        if (st.physical_layer < 0 || st.physical_layer >= 4) {
          stamped = false;
          continue;
        }
        ++layer_steps[st.physical_layer];
        stamped = stamped && st.kv_indexer == want_id[st.physical_layer] &&
                  st.indexed_cache == want_cache[st.physical_layer];
      }
      check(stamped && layer_steps[0] > 0 && layer_steps[1] > 0 && layer_steps[2] > 0 && layer_steps[3] > 0,
            what + ": each DSA layer's steps name its selection (one-token blocks, its budget kept; the same budget "
                   "the same id) and the target cache it reads, the others none (" + m.refusal + ")");
    }
    // A round far past the budgets reads in place the positions its rows select of each DSA layer's K and V.
    for (const int rows : {1, 8}) {
      ManifestRequest far = cr;
      far.round_rows = rows, far.context = 4096;
      const ResourceManifest m = dt.manifest(cd, cs, far, {}).manifest;
      bool sparse = m.refusal.empty();
      int planes = 0;
      for (const auto& st : m.steps) {
        for (const auto& use : st.uses) {
          const ResourceObject& o = m.objects[size_t(use.object)];
          if (o.kind != ObjectKind::kv_exact || o.owner.kind != OwnerKind::visit) continue;
          ++planes;
          const uint64_t selected = uint64_t(rows) * (st.physical_layer == 2 ? 32 : 64);
          sparse = sparse && use.bytes % 4096 == 0 && use.read_in_place_bytes == use.bytes / 4096 * selected;
        }
      }
      check(sparse && planes >= 6, "a round of " + std::to_string(rows) +
                                       " rows past the budgets: each DSA layer's K/V read in place where selected (" +
                                       m.refusal + ")");
    }
    ManifestGenOptions weights_only;
    weights_only.target_weights_only = true;
    const GeneratedManifest wv = dt.manifest(cd, cs, ManifestRequest{}, weights_only);
    check(wv.manifest.refusal.empty() && wv.manifest.kv_indexers.empty() && wv.target_visits.size() == 4 &&
              wv.target_visits[0].index_budget == 0 && wv.target_visits[1].index_budget == 64 &&
              wv.target_visits[2].index_budget == 32 && wv.target_visits[3].index_budget == 64,
          "the load's weight view: no selection stated (no steps), each DSA visit's budget");
    const ResourceManifest unbound = dt.manifest(cd, cs, ManifestRequest{}, {}).manifest;
    check(!unbound.refusal.empty() && unbound.kv_indexers.empty() && unbound.steps.empty(),
          "an unbound request refused: nothing stated");
  }

  // The workspace of a gated delta product at 1 and 3 delta steps a token beside an ungated MLP, one layer: the
  // projections' slot the larger of the product's (the convolved channels, z's, then b's u and a's one row a value
  // head) and the MLP's (up's rows alone, no gate half).
  for (int u : {1, 3}) {
    Model gm;
    add_pass(&gm);
    gm.mixers = {gdp(gm.d, u)};
    gm.ffns = {relu2_mlp(gm.d, 4 * H)};
    const ModuleNode tg = tree(gm);
    const int vw = kGdpHeads * kGdpDim, channels = kGdpHeads * kGdpDim + u * 2 * kGdpHeads * kGdpDim;
    op_sizing::GenericWorkspaceDims want{};
    want.hidden = H, want.k_max = 4 * H, want.proj = std::max(channels + vw + (u + 1) * kGdpHeads, 4 * H);
    want.act = 4 * H, want.gdn_o = vw;
    want.gdn_nk = want.gdn_nv = kGdpHeads, want.gdn_dk = want.gdn_dv = kGdpDim, want.gdn_updates = u;
    want.need_glu = true;  // bf16 weights: no 8-bit GEMM folds the activation
    bool same = tg.children[1].children.size() == 1;
    for (int rows : {1, 64, 4096})
      for (bool prefill : {false, true})
        same = same && ws(tg.children[1].children[0].children[0], rows, prefill) ==
                           op_sizing::generic_workspace_bytes(rows, want, prefill);
    check(same, "a gated delta product of " + std::to_string(u) + " updates and an ungated MLP: the workspace of " +
                    std::to_string(want.proj) + " projected floats a row");
  }

  // The workspace of a DSA attention layer alone, its projections in Q3_K (8-bit inputs): the backend stacks q, k, v
  // and the indexer's key projection as one linear over the layer's input (loader/bind.cpp attention()), so the
  // projections' slot is their rows together; the indexer's query projection is a linear of its own, narrower here.
  // Its query input's LayerNorm rows are hidden wide (state.cpp's act), wider than q with two heads.
  for (const int heads : {kHeads, 2}) {
    Model am;
    add_pass(&am);
    const int attn = dsa_attention(am.d, 64, -1);
    const uint64_t q3k_block = uint64_t(flyx_block_bytes(FLYX_DT_GGML_Q3_K));
    const auto q3k = [&](int rows) {
      return am.d.w_of(FLYX_DT_GGML_Q3_K, {rows, H}, uint64_t(rows) * H / 256 * q3k_block);
    };
    flyx_attn_block& a = am.d.blocks[size_t(attn)].attn;
    a.n_heads = heads;
    a.q = q3k(heads * kHd), a.k = q3k(kKv * kHd), a.v = q3k(kKv * kHd);
    a.o = am.d.w({H, heads * kHd});
    a.index_q = q3k(kIndexHeads * kIndexDim), a.index_k = q3k(kIndexDim);
    am.mixers = {attn};
    am.ffns = {-1};
    const ModuleNode ta = tree(am);
    const int q_dim = heads * kHd, stacked = q_dim + 2 * kKv * kHd + kIndexDim;
    op_sizing::GenericWorkspaceDims want{};
    want.hidden = H, want.k_max = H, want.proj = stacked, want.act = H, want.q = q_dim;
    want.n_heads = heads, want.head_dim = kHd, want.q8_parts = true;
    want.dsa_heads = kIndexHeads, want.dsa_dim = kIndexDim, want.index_keep = 64;  // a prompt pass's selections
    bool same = ta.children[1].children.size() == 1;
    for (int rows : {1, 64, 4096})
      for (bool prefill : {false, true})
        same = same && ws(ta.children[1].children[0].children[0], rows, prefill) ==
                           op_sizing::generic_workspace_bytes(rows, want, prefill);
    check(same, "DSA attention of " + std::to_string(heads) +
                    " heads: q, k, v and the indexer's key projection stacked, the workspace of " +
                    std::to_string(stacked) + " projected floats a row");
    // Its index rows (the query heads and the head weights, one more head at the key width) and its indexed
    // attention's partials, beside what a dense attention of the same linears takes.
    op_sizing::GenericWorkspaceDims dense = want;
    dense.has_global_attn = true;
    dense.dsa_heads = dense.dsa_dim = dense.index_keep = 0;
    const uint64_t index = uint64_t(64) * (1 + kIndexHeads) * kIndexDim * sizeof(float);
    check(op_sizing::index_rows(want) == (1 + kIndexHeads) * kIndexDim &&
              op_sizing::generic_workspace_bytes(64, want, false) >=
                  op_sizing::generic_workspace_bytes(64, dense, false) + index,
          "DSA attention: a round's workspace holds its index rows too");
  }

  // A dense layer beside DSA still needs global split-KV partials if it reads the whole prefix.
  for (int window : {0, 128}) {
    Desc mixed;
    attention(mixed, window);
    dsa_attention(mixed, 64, -1);
    const auto dims = models::common::target_workspace(mixed.view());
    check(dims.has_global_attn == (window == 0) && dims.dsa_heads == kIndexHeads,
          "DSA beside dense attention: only the dense layer without a window needs global split-KV partials");
  }

  // 8-bit inputs size the shared GEMM staging whatever format their weights are stored in: a layer of float linears
  // beside an expert bank with 8-bit inputs (MXFP4 experts', --activations q8) takes the staging of a Q8_0 layer.
  {
    Model fm, qm;
    for (Model* m : {&fm, &qm}) {
      add_pass(m);
      m->mixers = {attention(m->d, 0)};
      m->ffns = {-1};
    }
    const int o = qm.d.blocks[size_t(qm.mixers[0])].attn.o;
    qm.d.weights[size_t(o)].activations = FLYX_ACT_Q8;
    const ModuleNode tf = tree(fm), tq = tree(qm);
    const uint64_t f64 = ws(tf.children[1].children[0].children[0], 64, true);
    const uint64_t q64 = ws(tq.children[1].children[0].children[0], 64, true);
    const uint64_t more = op_sizing::gemm_scratch_bytes(64, H, true) - op_sizing::gemm_scratch_bytes(64, H, false);
    check(q64 == f64 + more && more > 0, "8-bit inputs on a float weight: the 8-bit GEMM staging, " +
                                             std::to_string(more) + " bytes at 64 rows");
  }

  // The experts' input stage (op_sizing::MoeStageFormats) as the CUDA backend keeps it: gpt-oss's gated MXFP4 experts
  // are its MXFP4 pass experts (state.cpp mxfp4_pass_block), a pass staged in 8 bits without a bf16 view; MXFP4
  // experts of another activation, NemoChonk's latent squared-ReLU ones, run as GGML blocks, whose stage keeps a bf16
  // view of up to 256 rows, an MTP layer's among them where the target's layers have no experts.
  {
    const auto stage = [](const Desc& d) { return models::common::target_workspace(d.view()).moe_stage; };
    Model oss;
    make_oss(&oss, false);
    for (int b : oss.ffns) {
      flyx_moe_block& e = oss.d.blocks[size_t(b)].moe;
      e.act = FLYX_MOE_SWIGLU_OAI;
      for (int wi : {e.gate, e.up, e.down}) {
        flyx_tensor_view& t = oss.d.tensors[size_t(wi)];
        t.dtype = FLYX_DT_GGML_MXFP4;
        t.nbytes = t.nbytes / 2 / 32 * 17;
      }
    }
    const op_sizing::MoeStageFormats o = stage(oss.d);
    check(o.mxfp4_only && o.pass_view, "gpt-oss's MXFP4 experts: the MXFP4 pass experts' stage, no bf16 view");
    Model chonk;
    make_chonk(&chonk);
    const op_sizing::MoeStageFormats c = stage(chonk.d);
    check(!c.mxfp4_only && !c.pass_view,
          "NemoChonk's squared-ReLU MXFP4 experts: a GGML blocks' stage, a bf16 view of up to 256 rows");
    Model mtp;
    make(&mtp, 0, false);
    latent_moe(mtp.d, relu2_mlp(mtp.d, I));  // an MTP layer's FFN: in the description, in no layer of the target
    const op_sizing::MoeStageFormats t = stage(mtp.d);
    // The pairs' rows: gateless experts' up alone, none in a wide pass where both projections are MXFP4 with 8-bit
    // inputs and no gated block has MXFP4 experts; output rows as wide as the latent.
    const auto widths = [](const Desc& desc) { return models::common::target_workspace(desc.view()).moe_pair; };
    const auto is = [](const op_sizing::MoePairWidths& w, int out, int up, int pass_up) {
      return w.out == out && w.up == up && w.pass_up == pass_up;
    };
    check(is(widths(oss.d), H, 2 * oss.d.blocks[size_t(oss.ffns[0])].moe.inter,
             2 * oss.d.blocks[size_t(oss.ffns[0])].moe.inter),
          "gated experts: gate and up at every width");
    check(is(widths(chonk.d), kLatent, kExpertInter, kExpertInter),
          "gateless MXFP4 experts without 8-bit inputs: their raw up rows at every width");
    Model q8 = mtp;
    for (flyx_weight& w : q8.d.weights)
      if (q8.d.tensors[size_t(&w - q8.d.weights.data())].dtype == FLYX_DT_GGML_MXFP4) w.activations = FLYX_ACT_Q8;
    check(is(widths(q8.d), kLatent, kExpertInter, 0), "gateless MXFP4 experts with 8-bit inputs: staged past a round");
    check(!t.mxfp4_only && !t.pass_view && models::common::target_workspace(mtp.d.view()).moe_experts == kExperts,
          "an MTP layer's squared-ReLU MXFP4 experts alone: their stage keeps the bf16 view too");
  }

  // What the tree refuses of those blocks: a layer of two FFNs, a block of a kind it does not size in a layer or before
  // the head.
  for (const char* what : {"a second FFN", "an embedding in a layer", "an embedding before the head"}) {
    Model r;
    make_chonk(&r);
    const std::string w = what;
    if (w == "a second FFN") r.extras[2][0] = r.ffns[2];
    else if (w == "an embedding in a layer") r.extras[1][0] = r.pass.embed_block;
    else r.head_extras = {r.pass.embed_block};
    bool refused = false;
    try {
      tree(r);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, std::string("NemoChonk's blocks: ") + what + " refused");
  }

  // QSA attention (Qwen4's) on the global layer, a window layer without a selection after it.
  {
    constexpr int kGroup = 4, kBudget = 64;
    Model qsa;
    make(&qsa, 0, false);
    const auto bytes_of = [](const Model& m) {
      return tree(m, false, /*paged_copy=*/false).children[1].children[1].children[0].weights.at(0).bytes;
    };
    const uint64_t plain_bytes = bytes_of(qsa);
    {
      Desc& d = qsa.d;
      flyx_attn_block a = d.blocks[size_t(qsa.global_attn)].attn;
      a.has_indexer = 1, a.index_mode = FLYX_INDEX_QSA, a.group_size = kGroup, a.token_budget = kBudget;
      a.index_heads = kIndexHeads, a.index_kv_heads = 1, a.index_dim = kIndexDim, a.index_state = -1;
      a.index_q = d.w({kIndexHeads * kIndexDim, H}), a.index_k = d.w({kIndexDim, H}), a.index_w = -1;
      a.index_q_norm = d.norm(kIndexDim), a.index_k_norm = d.norm(kIndexDim);
      a.index_q_in.w = a.index_q_in.b = a.index_k_out.w = a.index_k_out.b = -1;
      d.blocks[size_t(qsa.global_attn)].attn = a;
    }
    const flyx_model_desc qd = qsa.d.view();
    const flyx_attn_block& a = qd.blocks[size_t(qsa.global_attn)].attn;
    uint64_t indexer = 0;
    for (const int w : {a.index_q, a.index_k, a.index_q_norm.w, a.index_k_norm.w})
      indexer += models::common::packed_weight_bytes(qd, w);
    const LayerDims dims = tree(qsa, false, false).children[1].children[1].children[0].dims;
    check(bytes_of(qsa) == plain_bytes + indexer && dims.qsa_group == kGroup && dims.qsa_keep == kBudget / kGroup &&
              dims.qsa_index_heads == kIndexHeads && dims.qsa_index_dim == kIndexDim,
          "QSA attention: its indexer's projections and norms in its dense bytes; its budget in whole groups");

    const models::common::DecoderTreeSpec spec = spec_of(qsa, /*force_q8=*/false, /*paged_copy=*/false);
    models::common::DecoderTree dt;
    const auto manifest = [&](KvHome global, KvHome window, ManifestPhase phase, int rows) {
      auto geo = std::make_shared<SessionKvGeometry>();
      geo->kv_cap = 8192, geo->rows_cap = 256, geo->wide_rows = 16, geo->cache_home = {global, window};
      ManifestRequest r;
      r.phase = phase, r.context = 4096, r.kv_geometry = geo, r.kv_format = kv_storage::KvFormat::binary16;
      if (phase == ManifestPhase::decode) r.round_rows = rows;
      else r.rows = r.pass_rows = rows;
      return dt.manifest(qd, spec, r, {}).manifest;
    };
    for (const int rows : {1, 8}) {
      const ResourceManifest m = manifest(KvHome::paged, KvHome::paged, ManifestPhase::decode, rows);
      const ResourceManifest hosted = manifest(KvHome::hosted_qsa, KvHome::paged, ManifestPhase::decode, rows);
      // The last row's groups, and for each row before it at most a budget more and a group begun.
      const uint64_t selected = uint64_t(kBudget) + uint64_t(rows - 1) * uint64_t(kBudget + kGroup - 1);
      bool sparse = m.refusal.empty() && m.kv_indexers.size() == 1 && m.kv_indexers[0].native &&
                    m.kv_indexers[0].block_tokens == kGroup && m.kv_indexers[0].keep_blocks == kBudget / kGroup;
      bool same = hosted.refusal.empty() && hosted.steps.size() == m.steps.size() && hosted.kv_indexers.size() == 1;
      int planes = 0;
      for (size_t i = 0; i < m.steps.size(); ++i) {
        const ResourceStep& st = m.steps[i];
        const bool of_qsa = st.kind == StepKind::layer && st.physical_layer == 1;
        sparse = sparse && st.kv_indexer == (of_qsa ? 0 : -1) && st.indexed_cache == (of_qsa ? 0 : -1);
        same = same && hosted.steps[i].kv_indexer == st.kv_indexer &&
               hosted.steps[i].indexed_cache == st.indexed_cache;
        for (const auto& use : st.uses) {
          if (m.objects[size_t(use.object)].kind != ObjectKind::kv_exact || !of_qsa) continue;
          ++planes;
          sparse = sparse && use.bytes % 4096 == 0 && use.read_in_place_bytes == use.bytes / 4096 * selected;
        }
      }
      check(sparse && planes == 2, "a round of " + std::to_string(rows) +
                                       " rows: QSA's selection in groups of 4, its K/V read in place where selected (" +
                                       m.refusal + ")");
      const auto kv_objects = [](const ResourceManifest& x) {
        return std::count_if(x.objects.begin(), x.objects.end(),
                             [](const ResourceObject& o) { return o.kind == ObjectKind::kv_exact; });
      };
      check(same && kv_objects(m) == 4 && kv_objects(hosted) == 2,
            "a hosted QSA cache: no K or V object of it, the same steps and selection (" + hosted.refusal + ")");
    }
    check(manifest(KvHome::hosted_qsa, KvHome::paged, ManifestPhase::prefill, 256).refusal.empty() &&
              manifest(KvHome::hosted_qsa, KvHome::paged, ManifestPhase::prefill, 512).refusal.find("rows_cap") !=
                  std::string::npos &&
              manifest(KvHome::paged, KvHome::paged, ManifestPhase::prefill, 512).refusal.empty(),
          "a pass wider than a hosted cache's ring refused, a paged cache's not");
  }

  // NemoChonk's MTP layer: no hyper-connections, DSA attention, latent experts beside an ungated MLP routed from the
  // side rows its block's side_norm makes (Nano's; Flash's has none).  Its context part holds the MTP block, the side
  // norm among its weights, and the attention with its indexer; its layer part the experts' block, their router and
  // latent projections and the MLP beside them, a block of the part; its routed experts (MXFP4) are an expert layer of
  // their own, the one past the target's.
  for (bool side : {true, false}) {
    Model mm;
    make(&mm, 0, false);
    Desc& d = mm.d;
    const int attn = dsa_attention(d, 64, -1), beside = relu2_mlp(d, I), moe = latent_moe(d, beside);
    d.blocks[size_t(moe)].moe.routed_from_side = side ? 1 : 0;
    flyx_block b{};
    b.kind = FLYX_BLOCK_MTP;
    flyx_mtp_block& t = b.mtp;
    t.embed = mm.pass.embed_block, t.head = mm.pass.head_block, t.attn = attn, t.mlp = moe;
    t.norm_emb = d.norm(H), t.norm_hidden = d.norm(H), t.norm = d.norm(H), t.fc = d.w({H, 2 * H}), t.ring = -1;
    t.hc_attn = t.hc_ffn = t.hc_head = -1;
    if (side) t.has_side = 1, t.side_norm = d.norm(H);  // else side_norm.w 0 as built zeroed: weight 0, not read
    t.expert_layer = models::drafters::mtp_experts_apart(d.weights, d.blocks[size_t(moe)].moe) ? 1 : 0;  // NemoChonk's
    const int mtp = d.add(b);
    const flyx_model_desc md = d.view();
    const auto pb = [&](int w) { return models::common::packed_weight_bytes(md, w); };
    const auto sum = [&](std::initializer_list<int> ws) {
      uint64_t s = 0;
      for (int w : ws) s += pb(w);
      return s;
    };
    const flyx_attn_block& a = md.blocks[size_t(attn)].attn;
    const flyx_moe_block& e = md.blocks[size_t(moe)].moe;
    const flyx_mlp_block& f = md.blocks[size_t(beside)].mlp;
    const uint64_t context = sum({t.norm_emb.w, t.norm_hidden.w, t.norm.w, t.fc, a.norm.w, a.q, a.k, a.v, a.o,
                                  a.index_q, a.index_k, a.index_w, a.index_q_in.w, a.index_q_in.b, a.index_k_out.w,
                                  a.index_k_out.b}) +
                             (side ? pb(t.side_norm.w) : 0);
    const uint64_t layer = sum({e.norm.w, e.router, e.router_bias, e.latent_down, e.latent_up, e.latent_norm.w,
                                f.norm.w, f.up, f.down});
    const uint64_t routed = op_sizing::tensor_bytes(md, e.gate_up) + op_sizing::tensor_bytes(md, e.down);
    std::vector<int> want_context{attn, mtp}, want_layer{beside, moe};
    std::sort(want_context.begin(), want_context.end());
    std::sort(want_layer.begin(), want_layer.end());
    const std::string at =
        std::string("NemoChonk's MTP layer (") + (side ? "Nano's side read" : "no side read") + "): ";
    check(models::drafters::mtp_weight_parts_refusal(md, mtp).empty(), at + "weight parts");
    const auto parts = models::drafters::drafter_weight_parts(md, pb);
    check(parts.size() == 2 && parts[0].blocks == want_context && parts[0].read_by_context &&
              parts[0].bytes == context,
          at + "its context part: the MTP block's weights" + (side ? " (its side norm among them)" : "") +
              " and the DSA attention's");
    check(parts.size() == 2 && parts[1].blocks == want_layer && !parts[1].read_by_context && parts[1].bytes == layer,
          at + "its layer part: the latent experts' block with their router and latent projections and the ungated "
               "MLP beside them, a block of the part");
    const ModuleNode tm = tree(mm);
    check(tm.children.size() == 4 && tm.children[2].kind == ModuleKind::drafter &&
              tm.children[2].weights.size() == 2 && tm.children[2].weights[0].bytes == context &&
              tm.children[2].weights[1].bytes == layer,
          at + "the drafter node's two weight blocks");
    int target_layers = 0;
    for (const auto& l : tm.children[1].children) target_layers = std::max(target_layers, l.physical_layer + 1);
    uint64_t leaves = 0;
    int n_leaves = 0;
    bool at_layer = true;
    for (const auto& c : tm.children.size() == 4 ? tm.children[2].children : std::vector<ModuleNode>{})
      if (c.kind == ModuleKind::moe)
        for (const auto& x : c.children) {
          at_layer = at_layer && x.kind == ModuleKind::expert && x.physical_layer == target_layers &&
                     x.weights.size() == 1 && x.weights[0].kind == ObjectKind::expert_group;
          leaves += x.weights.empty() ? 0 : x.weights[0].bytes;
          ++n_leaves;
        }
    check(models::drafters::mtp_routed_experts(md, mtp) && n_leaves == kExperts && at_layer && leaves == routed,
          at + "its MXFP4 routed experts: an expert layer of the drafter's node, the one past the target's");
  }

  // What the builder refuses.
  bool threw = false;
  try {
    tree(Model{plain.d, plain.ffns, std::vector<int>(plain.ffns.size(), -1), plain.pass});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a layer without a mixer (attention or GDN) is refused");
  check_paged_drafter_kv();
  return flyx::test::finish("decoder_tree_test");
}
