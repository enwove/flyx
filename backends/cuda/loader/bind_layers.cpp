// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The blocks of a model's layers bound: attention, gated delta nets, MLPs, relative attention and experts.
#include "backends/cuda/block_weights.h"
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "ops/rope/ref.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <utility>

namespace flyx::cuda {

namespace {

bool shaped(const flyx_tensor_view* t, std::initializer_list<int64_t> dims) {
  return t && t->ndim == int(dims.size()) && std::equal(dims.begin(), dims.end(), t->shape);
}

bool no_adapter(const flyx_lora& l) { return l.rank <= 0 && l.rank8 == 0; }

// A DSA indexer's LayerNorm (index_q_in, index_k_out: kind LAYER with weight and bias, abi_checks.h index_mode_rule).
LayerNormW layer_norm(WeightLoader& L, const flyx_vnorm& n) { return {L.vec(n.w), L.vec(n.b), float(n.eps)}; }

// A DSA indexer's head weights (index_w [heads][hidden]): a float matrix's exact values (linear_f32's RoundWeight),
// read on float32 inputs in passes of every length as the reference reads them (f32_inputs); another format as a
// GEMM's weight.
Lin dsa_head_weights(WeightLoader& L, int w) {
  const int dt = L.t(w)->dtype;
  if (dt != FLYX_DT_F32 && dt != FLYX_DT_BF16 && dt != FLYX_DT_F16) return L.lin(w);
  Lin l;
  l.round = L.round_weight(w, nullptr);
  l.f32_inputs = true;
  return l;
}

WeightLoader::RowOrder attn_gate_rows(const flyx_attn_block& b, int layout) {
  if (layout != FLYX_GATE_PER_HEAD) return {};
  return [q = size_t(b.n_heads) * b.head_dim, hd = size_t(b.head_dim)](size_t r) {
    return (r % q / hd * 2 + r / q) * hd + r % hd;
  };
}

}  // namespace

AdapterOrder attn_adapter_order(const flyx_attn_block& b) {
  AdapterOrder o;
  if (b.gate != FLYX_GATE_NONE && b.gate != FLYX_GATE_SEPARATE && b.lora_gate == FLYX_GATE_PER_HEAD)
    o.b_rows = {attn_gate_rows(b, b.lora_gate)};
  return o;
}

namespace {

// An attention block bound, part by part.
class AttnBinder {
 public:
  AttnBinder(WeightLoader& L, const flyx_attn_block& b, DraftQuant dq) : L_(L), b_(b), dq_(dq) {}
  AttnBlock block(const StateMap& sm, AdapterCarve& carve);

 private:
  void rotary();
  void projections();
  void indexer(const StateMap& sm);
  void dsa_indexer(IndexSpec& is);
  float* biases();
  Norm head_norm(const flyx_norm& n);
  std::vector<float> head_values(int w, int count) const;
  WeightLoader::RowOrder q_rows() const;

  bool dsa() const { return b_.has_indexer && b_.index_mode == FLYX_INDEX_DSA; }

  WeightLoader& L_;
  const flyx_attn_block& b_;
  const DraftQuant dq_;
  AttnBlock a_;
  // Interleaved rotary: where a head's dim of q or k lies in the file, each head's dims in the halves order the kernels
  // rotate (rope_halves_source); empty for another rotary.
  WeightLoader::RowOrder halves_;
};

// The parts of an attention block that exclude or need one another.
void check_parts(const flyx_attn_block& b) {
  const bool gated = b.gate != FLYX_GATE_NONE, separate = b.gate == FLYX_GATE_SEPARATE;
  expect(!b.v_norm || (b.k_norm.w >= 0 && b.k_norm.eps > 0), "a weightless v norm without k's norm (its eps)");
  expect(b.gate_lora.rank >= 0 && b.gate_lora.rank8 >= 0, "an adapter of a negative rank");
  expect(separate || no_adapter(b.gate_lora), "an attention block's gate_lora requires FLYX_GATE_SEPARATE");
  expect(!separate || b.gate_w >= 0, "an attention block's gate weight of its own missing");
  expect(!gated || separate || no_adapter(b.lora[FLYX_LIN_Q]) || b.lora_gate == FLYX_GATE_AFTER_Q ||
             b.lora_gate == FLYX_GATE_PER_HEAD,
         "an adapter on a gated attention's q whose gate rows' layout the block does not say");
  expect(!b.v_from_k || (b.v < 0 && b.v_b < 0 && no_adapter(b.lora[FLYX_LIN_V]) && no_adapter(b.lora[FLYX_LIN_K])),
         "v from k's projection beside a v weight, bias or adapter (or an adapter on k)");
  const BlockLinears adapted = linears(b);
  expect(!b.kv_shared || (b.k < 0 && b.v < 0 && b.k_norm.w < 0 && !b.v_norm && !b.v_from_k && b.q_b < 0 && !gated &&
                          b.sinks < 0 && !any_lora(adapted.lora, adapted.n)),
         "an attention block reading another's K/V with a k or v (or biases, a gate, sinks, adapters) of its own");
  expect((b.q_b >= 0) == (b.k_b >= 0) && (b.k_b >= 0) == (b.v_b >= 0) && (b.q_b < 0 || !gated),
         "an attention block's q, k and v biases: all three or none, never with an output gate");
}

AttnBlock AttnBinder::block(const StateMap& sm, AdapterCarve& carve) {
  check_parts(b_);
  a_.hidden = b_.hidden;
  a_.nh = b_.n_heads;
  a_.nkv = b_.n_kv;
  a_.hd = b_.head_dim;
  // q.k's scale: the block's own (Gemma 4's, ABI 91), else 1 / sqrt(head_dim)
  a_.scale = b_.scale > 0.f ? b_.scale : 1.f / std::sqrt(float(b_.head_dim));
  a_.gate = b_.gate != FLYX_GATE_NONE;
  a_.separate_gate = b_.gate == FLYX_GATE_SEPARATE;
  a_.body_only = b_.body_only != 0;
  a_.v_from_k = b_.v_from_k != 0;
  a_.kv_shared = b_.kv_shared != 0;
  if (b_.v_norm) a_.v_eps = float(b_.k_norm.eps);
  rotary();
  if (b_.has_post_norm) a_.post_norm = norm(L_, b_.post_norm);
  if (!a_.body_only) a_.norm = norm(L_, b_.norm);
  projections();
  a_.kv = state_of(sm.kv, b_.kv, "K/V");
  if (b_.has_indexer) indexer(sm);
  if (b_.q_b >= 0) a_.qkv_b = biases();
  if (b_.o_b >= 0) a_.o_b = L_.vec(b_.o_b);
  if (b_.sinks >= 0) {
    expect(shaped(L_.t(b_.sinks), {b_.n_heads}), "an attention block's sinks are not [nh]");
    a_.sinks = L_.vec(b_.sinks);
  }
  KvSpec& cache = L_.model()->states.kv[size_t(a_.kv)];
  expect(b_.window >= 0 && b_.window == cache.window, "an attention block's window is not its cache's");
  a_.window = b_.window;
  // a window's attention takes the per-head kernel, which reads binary16 caches
  if (b_.window > 0) cache.fmt = kv_storage::KvFormat::binary16;
  // An adapter's GEMM reads its input as the linear's bf16 or NVFP4 GEMM does (three bf16 parts, or prefill's bf16
  // rows); beside GGML block weights, whose kernels stage theirs in 8 bits or binary16 pairs, the generic producers'
  // float32 rows (regions/attention.cpp attn_layer).  Its q adapter covers the gate's rows too, uploaded as the
  // weight's.
  a_.lora = block_lora(L_, linears(b_), carve, attn_adapter_order(b_));
  return std::move(a_);
}

void AttnBinder::rotary() {
  a_.rot = b_.rot_dim;
  a_.theta = b_.theta;
  std::copy_n(b_.mrope_section, 3, a_.mrope_section);
  a_.mrope_interleaved = b_.mrope_interleaved;
  a_.yarn = RopeYaRN::from(b_.yarn);
  const auto positive = [](double x) { return std::isfinite(x) && x > 0.0; };
  if (a_.yarn.active())
    expect(std::isfinite(a_.yarn.factor) && a_.yarn.orig_ctx > 0 && positive(a_.yarn.beta_fast) &&
               positive(a_.yarn.beta_slow) && positive(a_.yarn.attn_factor) &&
               (a_.yarn.ext_factor == 0.0 || positive(a_.yarn.ext_factor)),
           "invalid YaRN rotary scaling parameters");
  const bool one_axis = std::all_of(b_.mrope_section, b_.mrope_section + 3, [](int n) { return n == 0; });
  // The dims that turn: rot_dim, or the whole head's.  On NoPE layers (rot_dim 0, e.g. Muse Glimmer's global ones)
  // llama.cpp still stores q and k interleaved across head_dim, so their rows are put in the halves order too, which
  // adapters for HF's split-half rows need.
  const int turned = b_.rot_dim > 0 ? b_.rot_dim : b_.head_dim;
  if (b_.rope_kind == FLYX_ROPE_PROPORTIONAL) {  // the whole head's pairs, those past rot_dim / 2 at 0 (still)
    expect(b_.rot_dim > 0 && b_.rot_dim <= b_.head_dim && b_.rot_dim % 2 == 0 && one_axis && !a_.yarn.active(),
           "proportional rotary over more dims than the head's, with 3D sections or with YaRN");
    std::vector<double> inv(size_t(b_.head_dim / 2));
    ops::proportional_inv_freq(b_.theta, b_.head_dim, b_.rot_dim, inv.data());
    double* table = L_.model()->alloc<double>(inv.size());
    L_.copy_to_dst(table, inv.data(), inv.size() * sizeof(double));
    a_.rope = table;
    a_.rot = b_.head_dim;  // attn_prep turns the whole head's pairs, by the table
    return;
  }
  expect(b_.rope_kind == FLYX_ROPE_PLAIN || b_.rope_kind == FLYX_ROPE_INTERLEAVED, "unknown rotary kind");
  if (b_.rope_kind == FLYX_ROPE_INTERLEAVED) {  // PLAIN's rotation of q's and k's rows uploaded in the halves order
    expect(b_.rot_dim >= 0 && b_.rot_dim <= b_.head_dim && b_.head_dim > 0 && turned % 2 == 0 && one_axis &&
               !a_.yarn.active() && !b_.v_from_k && !b_.has_indexer,
           "interleaved rotary over more dims than the head's, with 3D sections, YaRN, v from k or an indexer");
    halves_ = [hd = size_t(b_.head_dim), turned](size_t r) {
      return r / hd * hd + size_t(ops::rope_halves_source(int(r % hd), turned));
    };
  }
  rope_register(a_.theta, a_.rot, a_.yarn);  // attn_prep's rotary factors, once
}

// The kernels read every head's q, then every head's gate: a file that keeps a head's gate rows after its q rows is
// uploaded in that order (and so is an adapter's q, in its own layout).
WeightLoader::RowOrder AttnBinder::q_rows() const {
  const WeightLoader::RowOrder gate = attn_gate_rows(b_, b_.gate);
  if (!halves_) return gate;
  return [gate, halves = halves_, q = size_t(b_.n_heads) * b_.head_dim](size_t r) {
    const size_t at = r < q ? halves(r) : r;
    return gate ? gate(at) : at;
  };
}

// The projections of the block's input in one GEMM: q (its gate's rows in it) | k | v, without v where it is k's
// projection, q alone where the block reads another's K/V.  A gate weight of its own comes after them, so that q, k and
// v of one format stay one run of blocks, and a DSA indexer's keys last (backends/common/target_stacks.h).
void AttnBinder::projections() {
  std::vector<int> ws{b_.q};
  std::vector<WeightLoader::RowOrder> orders{q_rows()};
  const auto stack = [&](int w, const WeightLoader::RowOrder& order = {}) {
    ws.push_back(w);
    orders.push_back(order);
  };
  if (!a_.kv_shared) stack(b_.k, halves_);
  if (!a_.kv_shared && !a_.v_from_k) stack(b_.v);
  if (a_.separate_gate) stack(b_.gate_w);
  if (dsa()) {
    stack(b_.index_k);
    a_.dsa_key = b_.index_dim;
  }
  int rows = 0;
  a_.w_in = L_.lin_stack_quant(ws, dq_, &rows, orders);
  expect(rows == a_.n_in(), "attention q|k|v rows do not match its dimensions");
  a_.w_out = L_.lin_quant(b_.o, dq_);
  a_.q_norm = head_norm(b_.q_norm);
  a_.k_norm = head_norm(b_.k_norm);
}

// Weight w's values, one a dim of a head (or of every head), in the order its rows are uploaded.
std::vector<float> AttnBinder::head_values(int w, int count) const {
  const std::vector<float> stored = L_.host_f32(w);
  expect(stored.size() == size_t(count), "an attention block's q or k norm is not [head_dim], or a bias not its rows");
  if (!halves_) return stored;
  std::vector<float> values(stored.size());
  for (size_t r = 0; r < values.size(); ++r) values[r] = stored[halves_(r)];
  return values;
}

Norm AttnBinder::head_norm(const flyx_norm& n) {
  if (n.w < 0 || !halves_) return optional_norm(L_, n);
  return {made_vec(L_, size_t(b_.head_dim), [&] { return head_values(n.w, b_.head_dim); }), float(n.offset),
          float(n.eps)};
}

// q's, k's and v's biases stacked as w_in's rows; a DSA indexer's key rows have none.
float* AttnBinder::biases() {
  return made_vec(L_, size_t(a_.n_in()), [&] {
    std::vector<float> all = head_values(b_.q_b, b_.n_heads * b_.head_dim);
    for (const std::vector<float>& more : {head_values(b_.k_b, b_.n_kv * b_.head_dim), L_.host_f32(b_.v_b)})
      all.insert(all.end(), more.begin(), more.end());
    all.resize(all.size() + size_t(a_.dsa_key), 0.f);
    return all;
  });
}

void AttnBinder::indexer(const StateMap& sm) {
  expect(b_.index_kv_heads == 1 && b_.index_heads > 0 && b_.group_size > 0 && b_.token_budget >= b_.group_size &&
             b_.token_budget % b_.group_size == 0 && b_.index_dim >= a_.rot,
         "sparse attention dimensions");
  expect(index_fits(b_.index_heads, b_.index_dim),
         std::string("sparse attention indexer wider than its kernels take (dims at most 256; heads x dims at most "
                     "4096)") + more_shapes());
  a_.index_state = state_of(sm.index, b_.index_state, "indexer");
  IndexSpec& is = L_.model()->states.index.at(size_t(a_.index_state));
  expect(is.dim == b_.index_dim && (is.group == 0 || is.group == b_.group_size),
         "sparse attention block and its indexer state differ in shape");
  is.group = b_.group_size;
  a_.index_dim = b_.index_dim;
  a_.index_heads = b_.index_heads;
  a_.group = b_.group_size;
  a_.budget = b_.token_budget;
  if (dsa()) return dsa_indexer(is);
  a_.index_q_norm = norm(L_, b_.index_q_norm);
  a_.index_k_norm = norm(L_, b_.index_k_norm);
  a_.index_in = L_.lin_stack_quant({b_.index_q, b_.index_k}, dq_);
}

// Its rules: abi_checks.h index_mode_rule, which open checks (keeps_mode_rules).  It has no norms a head (QSA's), but a
// LayerNorm of its queries' input and one of its keys.
void AttnBinder::dsa_indexer(IndexSpec& is) {
  a_.index_mode = FLYX_INDEX_DSA;
  a_.key_bits = b_.index_key_bits;
  int rows = 0;
  a_.index_in = L_.lin_stack_quant({b_.index_q}, dq_, &rows);
  expect(rows == b_.index_heads * b_.index_dim && shaped(L_.t(b_.index_w), {b_.index_heads, b_.hidden}),
         "a DSA indexer's query or head weight rows do not match its heads");
  // its rows' head weights in index_proj's key columns (dsa_inputs): no more heads than a key's dims
  expect(b_.index_heads <= b_.index_dim, "a DSA indexer of more heads than a key has dims");
  a_.index_w = dsa_head_weights(L_, b_.index_w);
  a_.iq_norm = layer_norm(L_, b_.index_q_in);
  a_.ik_norm = layer_norm(L_, b_.index_k_out);
  // the keys as the indexer rounds them, whatever option index_prec (QSA's) says
  const int prec = b_.index_key_bits == 16 ? kIndexFp16 : kIndexFp32;
  expect(index_prec_fits(prec, true), std::string("a DSA indexer of float32 keys") + more_shapes());
  expect(is.prec < 0 || is.prec == prec, "attention blocks of one indexer state with keys of other bits");
  is.prec = prec;
}

}  // namespace

AttnBlock bind_attention(WeightLoader& L, const flyx_attn_block& b, const StateMap& sm, AdapterCarve& carve,
                         DraftQuant dq) {
  return AttnBinder(L, b, dq).block(sm, carve);
}

// A GDN adapter's rows (and out's a's columns) where its value heads are in another order than the weights'
// (lora_head_order, head_order): per value head of the weights' order, the adapter's.
AdapterOrder gdn_adapter_order(const flyx_gdn_block& b) {
  AdapterOrder o;
  if (b.lora_head_order == b.head_order) return o;
  const size_t nk = size_t(b.nk), rep = size_t(b.nv / b.nk), dv = size_t(b.dv), keys = 2 * nk * size_t(b.dk);
  const bool tiled = b.head_order == FLYX_GDN_HEADS_TILED;
  auto head = [=](size_t v) {  // the weights' value head v -> the adapter's: key head k's i-th value head
    const size_t k = tiled ? v % nk : v / rep, i = tiled ? v / nk : v % rep;
    return tiled ? k * rep + i : i * nk + k;
  };
  auto rows = [=](size_t r) { return head(r / dv) * dv + r % dv; };  // a value head's dv rows
  o.b_rows = {[=](size_t r) { return r < keys ? r : keys + rows(r - keys); }, rows, head, head};
  o.out_cols = rows;
  return o;
}

namespace {

// A GDN block's dims: its heads, conv and gate, and the gated delta product's members.
GdnDims gdn_block_dims(const flyx_gdn_block& b) {
  GdnDims gd{b.nk, b.nv, b.dk, b.dv, b.conv, b.head_order == FLYX_GDN_HEADS_TILED};
  gd.sigmoid_output = b.out_gate_act != 0;
  gd.ssm = b.rule == FLYX_GDN_RULE_SSM;
  gd.updates = std::max(b.updates, 1);
  gd.g_min = float(b.decay_min);
  gd.gate_first = b.gate_first;
  gd.norm_per_head = b.out_norm_heads;
  return gd;
}

}  // namespace

// The weights a GDN block's in-projection stacks, in its rows' order: qkv | z | b | a, or q | k | v | z | b | a where
// q, k and v are apart (qkv -1); Mamba-2's qkv | z | b (b its dt, no a).
std::vector<int> gdn_in_weights(const flyx_gdn_block& b) {
  if (b.rule == FLYX_GDN_RULE_SSM) return {b.qkv, b.z, b.b};
  if (b.qkv >= 0) return {b.qkv, b.z, b.b, b.a};
  return {b.q, b.k, b.v, b.z, b.b, b.a};
}

GdnBlock bind_gdn(WeightLoader& L, const flyx_gdn_block& b, const StateMap& sm, AdapterCarve& carve) {
  GdnBlock g;
  g.hidden = b.hidden;
  expect(b.rule == FLYX_GDN_RULE_DELTA || b.rule == FLYX_GDN_RULE_SSM, "a GDN block's rule out of range");
  g.gd = gdn_block_dims(b);
  g.body_only = b.body_only != 0;
  g.norm = g.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  if (g.gd.ssm)
    expect(b.a < 0 && b.D >= 0 && !g.body_only && b.out_norm.offset == 0.0 && !any_lora(b.lora, FLYX_GDN_LINS) &&
               ssm_takes(g.gd),
           "a Mamba-2 block of parts or dimensions the kernels do not take");
  g.w_in = L.lin_stack(gdn_in_weights(b), &rows);
  if (g.gd.ssm) {
    if (b.conv_b >= 0) g.conv_b = L.vec(b.conv_b);
    g.D = L.vec(b.D);
  }
  expect(rows == g.n_in(), b.qkv >= 0 ? "GDN qkv|z|b|a rows do not match its dimensions"
                                      : "GDN q|k|v|z|b|a rows do not match its dimensions");
  g.w_out = L.lin(b.out);
  g.conv_w = L.vec(b.conv_w);
  if (b.decay == FLYX_GDN_DECAY_NEG_EXP) {  // the kernels take A_log: the file has -exp(A_log)
    g.A_log = made_vec(L, WeightLoader::numel(L.t(b.A_log)), [&] {
      std::vector<float> a = L.host_f32(b.A_log);
      for (float& v : a) {
        expect(v < 0.f && std::isfinite(v), "GDN decay -exp(A_log) must be negative");
        v = float(std::log(-double(v)));
      }
      return a;
    });
  } else {
    g.A_log = L.vec(b.A_log);
  }
  g.dt_bias = L.vec(b.dt_bias);
  g.gated = norm(L, b.out_norm);
  if (g.gd.norm_per_head)
    expect(WeightLoader::numel(L.t(b.out_norm.w)) == size_t(b.nv) * b.dv,
           "GDN out_norm_heads: the gated norm's weight is not [nv dv]");
  g.state = state_of(sm.gdn, b.state, "GDN");
  const GdnDims& sd = L.model()->states.gdn[size_t(g.state)];
  // (its updates and decay floor: the state's, by open's gated_delta_product_refusal)
  expect(sd.C() == g.gd.C() && sd.dk == g.gd.dk && sd.dv == g.gd.dv && sd.nk == g.gd.nk && sd.nv == g.gd.nv &&
             sd.tiled == g.gd.tiled && sd.ssm == g.gd.ssm,
         "GDN block and its state differ in shape");
  expect(b.lora_head_order == FLYX_GDN_HEADS_GROUPED || b.lora_head_order == FLYX_GDN_HEADS_TILED,
         "GDN adapters in an unknown head order");
  g.lora = block_lora(L, linears(b), carve, gdn_adapter_order(b));
  return g;
}

MlpBlock bind_mlp(WeightLoader& L, const flyx_model_desc& d, const flyx_mlp_block& b, AdapterCarve& carve,
                  DraftQuant dq) {
  MlpBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.body_only = b.body_only != 0;
  expect(!f.body_only || !any_lora(b.lora, 3), "an MLP body (body_only) with adapters");
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  // RELU2 is ungated: its up alone in w_gu, inter rows; open's rules hold its limit and its weights
  // (abi_checks.h relu2_mlp_rule)
  const bool relu2 = b.act == FLYX_MOE_RELU2;
  f.w_gu = relu2 ? L.lin_stack_quant({b.up}, dq, &rows) : L.lin_stack_quant({b.gate, b.up}, dq, &rows);
  expect(rows == (relu2 ? 1 : 2) * f.inter, "MLP gate|up rows do not match its dimensions");
  f.w_down = L.lin_quant(b.down, dq);
  // an MLP's activation: a flyx_moe_act without parameters but RELU2's limit (an MoE block holds SITU's and
  // SWIGLU_OAI's)
  expect(b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH || relu2,
         "an MLP block's activation is not SwiGLU, GELU (tanh) or RELU2");
  f.act = b.act;
  if (relu2) f.act_limit = b.act_limit;
  if (b.has_post_norm) f.post_norm = norm(L, b.post_norm);
  if (b.has_out_scale) {  // mlp applies it with the norm after down (norm_add), which it comes with
    expect(b.has_post_norm && L.t(b.out_scale)->ndim >= 1 && L.t(b.out_scale)->shape[0] == 1,
           "an MLP block's out scale is not [1], or comes without its norm after down");
    f.out_scale = L.vec(b.out_scale);
  }
  if (b.has_per_layer) {  // Gemma 4's E2B / E4B: its layer's input of its own
    expect(b.per_layer_input >= 0 && b.per_layer_input < d.n_blocks &&
               d.blocks[b.per_layer_input].kind == FLYX_BLOCK_PER_LAYER_INPUT && b.has_post_norm &&
               dq == DraftQuant::kNone,
           "an MLP block's per-layer stage without a per-layer input block (or a norm after down)");
    const auto& q = d.blocks[b.per_layer_input].per_layer_input;
    expect(b.per_layer_index >= 0 && b.per_layer_index < q.layers && q.hidden == b.hidden,
           "an MLP block's per-layer slice outside its per-layer inputs");
    f.per_layer = b.per_layer_index;
    f.per_layer_dim = q.dim;
    f.w_pl_gate = L.lin(b.per_layer_gate);
    f.w_pl_proj = L.lin(b.per_layer_proj);
    f.pl_norm = norm(L, b.per_layer_norm);
  }
  // a body's MLP runs SwiGLU or RELU2 and writes down's rows: nothing after it (backend_abi.h; cpu_ref refuses
  // it too; RELU2's stages: relu2_mlp_rule)
  expect(!f.body_only || f.plain() || relu2,
         "an MLP body (body_only) of another activation, a post-norm or an out scale");
  expect(f.takes_lora() || !any_lora(b.lora, 3),
         "adapters on an MLP block of another activation, an out scale, a per-layer stage or a body");
  f.lora = block_lora(L, linears(b), carve);
  return f;
}

namespace {

LoopWeights loop_weights(WeightLoader& L, int down, int gain, int forget, int hidden, int rank) {
  expect(shaped(L.t(down), {rank, 2 * hidden}) && shaped(L.t(gain), {hidden, rank}) &&
             shaped(L.t(forget), {hidden, rank}),
         "a loop gate controller of other shapes than [rank, 2 hidden], [hidden, rank], [hidden, rank]");
  LoopWeights weights;
  weights.down = L.lin(down);
  weights.stacked = L.can_stack({gain, forget});
  if (weights.stacked) {
    weights.gain_forget = L.lin_stack({gain, forget});
  } else {
    weights.gain = L.lin(gain);
    weights.forget = L.lin(forget);
  }
  // The dense stack keeps both [hidden, rank] matrices in row order, gain first.
  const bf16* gf = weights.gain_forget.w;
  weights.down.round = L.round_weight(down, weights.down.w);
  weights.gain.round = L.round_weight(gain, gf ? gf : weights.gain.w);
  weights.forget.round = L.round_weight(forget, gf ? gf + size_t(hidden) * rank : weights.forget.w);
  return weights;
}

RelAttnBlock init_rel_attn_meta(const flyx_rel_attn_block& b) {
  RelAttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.nkv = b.n_kv;
  a.hd = b.head_dim;
  a.d_rel = b.d_rel;
  a.rel_extent = b.rel_extent;
  a.window = b.window;
  a.conv = b.conv;
  a.log_scale_floor = b.log_scale_floor;
  a.qk_clip = b.qk_clip;
  a.rel_clip = b.rel_clip;
  a.log_scale_alpha = b.log_scale_alpha;
  a.eps = b.eps;
  a.res_push = b.res_push;
  a.loop_rank = b.loop_rank;
  return a;
}

}  // namespace

RelAttnBlock bind_rel_attn(WeightLoader& L, const flyx_rel_attn_block& b, const StateMap& sm, AdapterCarve& carve) {
  RelAttnBlock a = init_rel_attn_meta(b);
  a.q_norm_in = norm(L, b.q_norm_in);
  a.k_norm_in = norm(L, b.k_norm_in);
  a.v_norm_in = norm(L, b.v_norm_in);
  if (L.can_stack({b.q, b.gate, b.rel})) {
    a.w_qgr = L.lin_stack({b.q, b.gate, b.rel});
    a.stacked_qgr = true;
  } else {
    a.w_q = L.lin(b.q);
    a.w_gate = L.lin(b.gate);
    a.w_rel = L.lin(b.rel);
  }
  a.w_k = L.lin(b.k);
  a.w_v = L.lin(b.v);
  a.w_o = L.lin(b.o);
  a.w_sink = L.lin_f32(b.sink_proj);
  if (b.k_conv_proj >= 0) a.w_k_conv_proj = L.lin_f32(b.k_conv_proj);
  if (b.v_conv_proj >= 0) a.w_v_conv_proj = L.lin_f32(b.v_conv_proj);
  {
    std::vector<const Lin*> in = {&a.w_qgr, &a.w_sink, &a.w_k, &a.w_v};
    if (b.k_conv_proj >= 0) in.push_back(&a.w_k_conv_proj);
    if (b.v_conv_proj >= 0) in.push_back(&a.w_v_conv_proj);
    a.in_group = a.stacked_qgr && (b.k_conv_proj >= 0) == (b.v_conv_proj >= 0) &&
                 std::all_of(in.begin(), in.end(), [&](const Lin* w) {
                   return w->blk.size() == 1 && w->blk[0].q8 && w->blk[0].dtype == a.w_qgr.blk[0].dtype;
                 }) &&
                 gemm_blocks_round_group_compiled(a.w_qgr.blk[0].dtype);
  }
  a.rel_bias = L.vec(b.rel_bias);
  a.q_clip_w = L.vec(b.q_clip_w);
  a.rel_clip_w = L.vec(b.rel_clip_w);
  a.k_conv = L.vec(b.k_conv);
  a.v_conv = L.vec(b.v_conv);
  a.post_conv = L.vec(b.post_conv);
  if (b.res_query >= 0) a.res_query = L.vec(b.res_query);
  if (b.loop_msg_query >= 0) a.loop_msg_query = L.vec(b.loop_msg_query);
  if (b.loop_rank > 0) {
    for (int j = 0; j < 3; ++j)
      a.loop_ctrl[j] = loop_weights(L, b.loop_ctrl_down[j], b.loop_ctrl_gain[j], b.loop_ctrl_forget[j], b.hidden,
                                   b.loop_rank);
  }
  a.kv = state_of(sm.kv, b.kv, "K/V");
  a.sconv = state_of(sm.sconv, b.sconv, "ShortConv");
  a.lora = block_lora(L, linears(b), carve);
  return a;
}

namespace {

// An MoE block bound, part by part.  A fixed projection (a drafter's) packs all experts; of a paged layer, `described`
// says the experts' planes until a plan gives them a place.
class MoeBinder {
 public:
  MoeBinder(WeightLoader& L, const flyx_moe_block& b, std::shared_ptr<const PagedExpertLayer> described)
      : L_(L), b_(b), described_(std::move(described)) {}
  MoeBlock block(const flyx_model_desc& d, const StateMap& sm, AdapterCarve& carve);

 private:
  void dims();
  void latent();
  void experts();
  void expert_biases();
  void expert_kernels() const;
  void shared_experts();
  void mlp_beside(const flyx_model_desc& d);
  void router_norm();
  std::vector<float> up_over_gate() const;

  WeightLoader& L_;
  const flyx_moe_block& b_;
  const std::shared_ptr<const PagedExpertLayer> described_;
  MoeBlock f_;
};

// The parts of an MoE block that exclude or need one another.
void check_parts(const flyx_moe_block& b) {
  const bool gateless = b.act == FLYX_MOE_RELU2, biased = b.gate_b >= 0 || b.up_b >= 0;
  expect(b.act == FLYX_MOE_SWIGLU || (b.act == FLYX_MOE_SITU && b.situ_beta > 0.f) ||
             (b.act == FLYX_MOE_SWIGLU_OAI && b.act_limit > 0.f) || b.act == FLYX_MOE_GELU_TANH || gateless,
         "an MoE block's activation out of range");
  expect((b.gate_up >= 0) != (b.gate >= 0) && (b.gate >= 0) == (b.up >= 0),
         "an MoE block names its gate and up fused or apart, one way");
  expect(!gateless || (b.gate_up >= 0 && !biased && b.down_b < 0 && (!b.has_shared || b.shared_gate < 0) &&
                       std::none_of(std::begin(b.lora), std::end(b.lora),
                                    [](const flyx_lora& l) { return l.rank > 0; })),
         "an MoE block of gateless experts with a gate, biases or adapters");
  expect(!biased || b.gate_up < 0, "biases on an MoE block's fused gate|up");
  expect(b.down_b < 0 || b.post_conv < 0, "down biases on an MoE block with a post-FFN ShortConv");
}

MoeBlock MoeBinder::block(const flyx_model_desc& d, const StateMap& sm, AdapterCarve& carve) {
  check_parts(b_);
  dims();
  if (!f_.body_only) f_.norm = norm(L_, b_.norm);
  f_.router = L_.lin_f32(b_.router);
  if (b_.router_bias >= 0) f_.router_bias = L_.vec(b_.router_bias);
  if (b_.router_logit_b >= 0) f_.router_logit_b = L_.vec(b_.router_logit_b);
  if (b_.latent > 0) latent();
  experts();
  expert_biases();
  expert_kernels();
  if (b_.has_shared) shared_experts();
  if (b_.post_conv >= 0) f_.post_conv = L_.vec(b_.post_conv);
  if (b_.res_query >= 0) f_.res_query = L_.vec(b_.res_query);
  if (b_.loop_rank > 0)
    f_.loop_ctrl =
        loop_weights(L_, b_.loop_ctrl_down, b_.loop_ctrl_gain, b_.loop_ctrl_forget, b_.hidden, b_.loop_rank);
  if (b_.sconv >= 0) {
    f_.sconv = state_of(sm.sconv, b_.sconv, "ShortConv");
    f_.sconv_offset = b_.sconv_offset;
  }
  mlp_beside(d);
  if (b_.has_router_norm) router_norm();
  const std::vector<float> ratio = up_over_gate();
  if (b_.has_expert_scale || !ratio.empty())
    f_.expert_scale = made_vec(L_, size_t(b_.n_experts), [&] {
      if (!b_.has_expert_scale) return ratio;
      std::vector<float> scales = L_.host_f32(b_.expert_scale);
      expect(scales.size() == size_t(b_.n_experts), "an MoE block's expert scales are not [E]");
      for (size_t e = 0; e < ratio.size(); ++e) scales[e] *= ratio[e];
      return scales;
    });
  // The adapters read the gate|up rows the GPU's expert GEMMs write: the CPU computes none of this layer's experts.
  // Nor are gate and up stacked under gate's scale: up's delta would come out times up's over gate's.
  f_.lora = moe_lora(L_, b_, carve);
  expect(!f_.lora || ratio.empty(), "an MoE layer with adapters whose gate and up have scales apart");
  return std::move(f_);
}

void MoeBinder::dims() {
  f_.hidden = b_.hidden;
  f_.inter = b_.inter;
  f_.n_experts = b_.n_experts;
  f_.top_k = b_.top_k;
  f_.conv = b_.conv;
  f_.body_only = b_.body_only != 0;
  f_.gating_sigmoid = b_.gating != 0;
  f_.norm_weights = b_.norm_weights != 0;
  f_.route_scale = b_.route_scale;
  f_.norm_eps = b_.norm_eps;
  const bool oai = b_.act == FLYX_MOE_SWIGLU_OAI;
  f_.act = b_.act == FLYX_MOE_RELU2
               ? MoeAct{b_.act, 0.f, b_.act_limit, nullptr}  // b: relu2's limit (0: the plain square)
               : MoeAct{b_.act, oai ? b_.act_alpha : b_.situ_beta, oai ? b_.act_limit : b_.situ_linear_beta, nullptr};
  f_.router_bias_on_logits = b_.router_bias_on_logits != 0;  // open's rules: with router_bias and sigmoid gating alone
  f_.latent = b_.latent;
  f_.from_side = b_.routed_from_side != 0;
  f_.separate_gate_up = b_.separate_gate_up != 0;
  f_.loop_rank = b_.loop_rank;
}

// Latent experts (open's rules: RELU2's, with all three of latent_down, latent_up and latent_norm): their input
// latent_down [latent, hidden] of the rows the router reads, their sum normed and projected back by latent_up
// [hidden, latent]; gate_up their up [E, inter, latent] and down [E, latent, inter] (MoeBlock::expert_in).
void MoeBinder::latent() {
  expect(shaped(L_.t(b_.latent_down), {b_.latent, b_.hidden}) && shaped(L_.t(b_.latent_up), {b_.hidden, b_.latent}),
         "an MoE block's latent_down is not [latent, hidden] or its latent_up not [hidden, latent]");
  expect(shaped(L_.t(b_.gate_up), {b_.n_experts, b_.inter, b_.latent}) &&
             shaped(L_.t(b_.down), {b_.n_experts, b_.latent, b_.inter}),
         "an MoE block's latent experts: gate_up not [E, inter, latent] or down not [E, latent, inter]");
  f_.latent_down = L_.lin(b_.latent_down);
  f_.latent_up = L_.lin(b_.latent_up);
  f_.latent_norm = norm(L_, b_.latent_norm);
}

void MoeBinder::experts() {
  if (f_.separate_gate_up)
    expect(b_.gate >= 0 && moe_act_base(f_.act) && b_.gate_b < 0 && b_.up_b < 0,
           "an MoE block's separately run gate and up: SwiGLU, SiTU or GELU without biases");
  if (described_) {
    expect(L_.model()->slab_sink != nullptr, "a deferred MoE layer requires paged slab binding");
    const auto describe = [&](const PagedExpertProjection& p) {
      for (const int w : p.weights) L_.t(w);
      return expert_mat_at(p.layout, p.dtype, p.activations, p.experts, p.rows);
    };
    f_.gate_up = describe(described_->gate_up);
    if (f_.separate_gate_up) f_.up = describe(described_->up);
    f_.down = describe(described_->down);
    f_.described_experts = described_;
  } else {  // gate and up stored apart are stacked as one gate|up matrix, but where they run apart
    f_.gate_up = b_.gate_up >= 0        ? L_.expert_mat(b_.gate_up)
                 : f_.separate_gate_up ? L_.expert_mat(b_.gate)
                                       : L_.expert_mat(std::vector<int>{b_.gate, b_.up}, /*first_scales=*/true);
    if (f_.separate_gate_up) f_.up = L_.expert_mat(b_.up);
    f_.down = L_.expert_mat(b_.down);
  }
}

void MoeBinder::expert_kernels() const {
  const std::vector<ExpertMatFormat> held = expert_formats(f_);  // gate|up (or the gate), down, the up apart
  // NVFP4 rounds on Q8 inputs use the block kernels, whose tables a graph's capture may not upload: here at the latest.
  const bool q8_rounds = L_.model()->opt.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8;
  if (q8_rounds && (held[0].planes.q || held[1].planes.q)) blocks_init();
  // The clamped SwiGLU and expert biases (gpt-oss's) have the expert kernels' instances of their own on MXFP4 blocks,
  // NVFP4 planes and bf16 rows alone; the other GGML blocks' kernels take neither (moe_blocks_impl.cuh moe_blocks_own),
  // nor do NVFP4 planes' q8 rounds (moe_nvfp4_rounds=q8: the GGML blocks' dp4a tile, moe_blocks_nvfp4.cu).
  // Gateless experts run their two GEMMs unfused on any format (moe_layer), the activation a launch between them.
  const auto own = [&](const ExpertMatFormat& m) {
    return m.planes.blk_data ? m.blocks(FLYX_DT_GGML_MXFP4) : !(m.planes.q && q8_rounds);
  };
  expect((moe_act_base(f_.act) && !f_.down_b) || f_.gateless() || (own(held[0]) && own(held[1])),
         "an MoE block's clamped SwiGLU or expert biases on GGML blocks other than MXFP4, or on NVFP4 planes in q8 "
         "rounds (moe_nvfp4_rounds=q8)");
}

// Gate and up stored apart with per-expert scales of their own (GGML's NVFP4 experts), stacked into one GEMM under
// gate's: each expert's up scale over its gate's, which its routed weight is multiplied by, as SiLU(gate) up and
// GELU(gate) up are linear in up.  Empty where the scales are the same.  Not with biases, which the ratio would scale
// too: up's before the activation, down's inside w (down + b).
std::vector<float> MoeBinder::up_over_gate() const {
  if (b_.gate_up >= 0 || f_.separate_gate_up) return {};
  const std::vector<float> gate = L_.expert_scales(b_.gate);
  std::vector<float> ratio = L_.expert_scales(b_.up);
  if (gate == ratio) return {};
  expect((b_.act == FLYX_MOE_SWIGLU || b_.act == FLYX_MOE_GELU_TANH) && b_.gate_b < 0 && b_.up_b < 0 && b_.down_b < 0,
         "an MoE block's gate and up with scales apart, under an activation not linear in up or with biases");
  for (size_t e = 0; e < ratio.size(); ++e) {
    ratio[e] /= gate[e];
    expect(gate[e] > 0.f && std::isfinite(ratio[e]), "an MoE block's gate scale is not positive");
  }
  return ratio;
}

// An expert's gate then up biases, as its fused rows; down's as they are stored.
void MoeBinder::expert_biases() {
  const size_t E = size_t(b_.n_experts), I = size_t(b_.inter);
  if (b_.gate_b >= 0 || b_.up_b >= 0)
    f_.act.bias = made_vec(L_, E * 2 * I, [&] {
      std::vector<float> fused(E * 2 * I, 0.f);
      for (const auto& [w, at] : {std::pair{b_.gate_b, size_t(0)}, {b_.up_b, I}}) {
        if (w < 0) continue;
        const std::vector<float> stored = L_.host_f32(w);
        expect(stored.size() == E * I, "an MoE block's gate or up biases are not [E, I]");
        for (size_t e = 0; e < E; ++e) std::copy_n(stored.data() + e * I, I, fused.data() + e * 2 * I + at);
      }
      return fused;
    });
  if (b_.down_b < 0) return;
  expect(shaped(L_.t(b_.down_b), {b_.n_experts, b_.hidden}), "an MoE block's down biases are not [E, H]");
  f_.down_b = L_.vec(b_.down_b);
}

void MoeBinder::shared_experts() {
  f_.shared_inter = b_.shared_inter;
  f_.shared_gu = f_.gateless() ? L_.lin(b_.shared_up) : L_.lin_stack({b_.shared_gate, b_.shared_up});
  f_.shared_down = L_.lin(b_.shared_down);
  if (b_.shared_router >= 0) f_.shared_router = L_.vec(b_.shared_router);
}

// ABI 91: an MLP beside the experts, the norm after them and the norm after their sum, which moe_layer takes together
// (its mlp_y path, where the experts' output lands in h, the input shared experts would read, and nothing else follows
// the experts).  Beside latent experts the MLP alone, without those norms (open's rules: their MLP RELU2 or SwiGLU),
// its output added after their routed value; run as a body where both are bodies (MoeRun's mlp_into_x), else into
// post_raw (supported.cpp checks its width and adapters again on the bound blocks).
void MoeBinder::mlp_beside(const flyx_model_desc& d) {
  const bool latent = b_.latent > 0;
  if (!b_.has_mlp && (latent || !(b_.has_post_norm || b_.has_out_norm))) return;
  expect(latent || (b_.has_mlp && b_.has_post_norm && b_.has_out_norm && b_.post_conv < 0 && b_.res_query < 0 &&
                    b_.loop_rank == 0 && b_.down_b < 0 && !b_.has_shared),
         "an MoE block with some but not all of an MLP beside its experts, the norm after them and the norm after "
         "their sum (CUDA takes the three together), or with them beside a ShortConv, a depth-residual mix, a loop "
         "controller, down biases or shared experts");
  const bool is_mlp = b_.mlp >= 0 && b_.mlp < d.n_blocks && d.blocks[b_.mlp].kind == FLYX_BLOCK_MLP;
  const flyx_mlp_block* g = is_mlp ? &d.blocks[b_.mlp].mlp : nullptr;
  expect(g && g->hidden == b_.hidden && (latent || g->has_post_norm) && !g->has_out_scale && !g->has_per_layer &&
             !any_lora(g->lora, 3),
         "an MoE block's MLP beside its experts: not an MLP block of its width (with its norm after down, but beside "
         "latent experts), or one with a layer scalar, a per-layer stage or adapters");
  f_.mlp = b_.mlp;
  if (latent) return;
  f_.post_norm = norm(L_, b_.post_norm);
  f_.out_norm = norm(L_, b_.out_norm);
  if (b_.out_scale >= 0) f_.out_scale = L_.vec(b_.out_scale);
}

// The router norm's weight, its scale and router_mul in one weight of the router's norm.
void MoeBinder::router_norm() {
  expect(b_.router_norm.w >= 0 || b_.router_norm.offset == 0.0, "a weightless router norm with an offset");
  const size_t H = size_t(b_.hidden);
  f_.router_in = made_vec(L_, H, [&] {
    std::vector<float> scale(H, 1.f);
    if (b_.router_norm.w >= 0) {
      scale = L_.host_f32(b_.router_norm.w);
      expect(scale.size() == H, "an MoE block's router norm is not [H]");
      for (float& x : scale) x = float(b_.router_norm.offset) + x;
    }
    if (b_.router_in >= 0) {
      const std::vector<float> in = L_.host_f32(b_.router_in);
      expect(in.size() == H, "an MoE block's router scale is not [H]");
      for (size_t c = 0; c < H; ++c) scale[c] *= in[c];
    }
    if (b_.router_mul != 0.f)
      for (float& x : scale) x *= b_.router_mul;
    return scale;
  });
  f_.router_eps = float(b_.router_norm.eps);
}

}  // namespace

MoeBlock bind_moe(WeightLoader& L, const flyx_model_desc& d, const flyx_moe_block& b, const StateMap& sm,
                  AdapterCarve& carve, std::shared_ptr<const PagedExpertLayer> described) {
  return MoeBinder(L, b, std::move(described)).block(d, sm, carve);
}

namespace {

// A WRITE's retention [streams, streams] (F32 or BF16, open's rules) as the only entries a WRITE reads, its diagonal,
// widened exactly to float32 [streams].
float* retention_diagonal(WeightLoader& L, int retain, int streams) {
  return made_vec(L, size_t(streams), [&] {
    const std::vector<float> whole = L.host_f32(retain);
    std::vector<float> diagonal(static_cast<size_t>(streams));
    for (size_t s = 0; s < diagonal.size(); ++s) diagonal[s] = whole[s * diagonal.size() + s];
    return diagonal;
  });
}

}  // namespace

HcBlock bind_hc(WeightLoader& L, const flyx_hc_block& b, DraftQuant dq) {
  HcBlock hc{};
  hc.phase = b.phase;
  hc.hidden = b.hidden;
  hc.streams = b.streams;
  hc.rank = b.rank;
  if (hc.phase == FLYX_HC_MIX || hc.phase == FLYX_HC_COLLAPSE) {
    hc.norm = norm(L, b.norm);
    if (hc.phase == FLYX_HC_MIX && L.can_stack({b.down, b.inject})) {
      hc.down_inject = L.lin_stack_quant({b.down, b.inject}, dq);
    } else {
      hc.down = L.lin_quant(b.down, dq);
      if (hc.phase == FLYX_HC_MIX) hc.inject = L.lin_quant(b.inject, dq);
    }
    hc.up = L.lin_quant(b.up, dq);
  } else if (hc.phase == FLYX_HC_READ) {  // what open's rules let it read (rank, down, up, inject never)
    hc.w_read = L.vec(b.weights);
    hc.norm = optional_norm(L, b.norm);
    hc.has_side = b.has_side == 1;
    if (hc.has_side) {
      hc.w_side = L.vec(b.side_weights);
      hc.side_norm = norm(L, b.side_norm);
    }
  } else if (hc.phase == FLYX_HC_WRITE) {  // its norm never read
    hc.w_write = L.vec(b.weights);
    hc.r_diag = retention_diagonal(L, b.retain, b.streams);
  }
  return hc;
}

}  // namespace flyx::cuda
