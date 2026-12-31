// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The binder: the description's tables (backend_abi.h) -> blocks and the
// state table (blocks.h), one block for each of the description's, with the
// weights uploaded as the kernels want them: projections that share an input
// stacked (q|k|v, gate|up, the GDN in-projection, every DFlash2 layer's
// context k|v), norms as float.  Knows block
// kinds, not models.
#include "backends/common/abi_checks.h"
#include "backends/cuda/block_weights.h"
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "core/interfaces/drafter_kv.h"
#include "ops/dtype/ref.h"
#include "ops/rope/ref.h"
#include "ops/sampling/sampling.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <initializer_list>

namespace flyx::cuda {

namespace {

// An attention block's q or k norm: none (weight -1, Norm::w null) where the block names none.
Norm head_norm(WeightLoader& L, const flyx_norm& n) { return n.w < 0 ? Norm{} : norm(L, n); }
// The same for a head whose first rot_dim dims are interleaved (FLYX_ROPE_INTERLEAVED): its weights in the halves
// order the head's rows are uploaded in (ops/rope/ref.h rope_halves_source).
Norm head_norm_halves(WeightLoader& L, const flyx_norm& n, int head_dim, int rot_dim) {
  if (n.w < 0 || rot_dim <= 0) return head_norm(L, n);
  if (L.measuring())
    return {L.model()->alloc<float>(size_t(head_dim)), float(n.offset), float(n.eps)};
  const std::vector<float> stored = L.host_f32(n.w);
  if (int(stored.size()) != head_dim) throw std::runtime_error("an attention block's q or k norm is not [head_dim]");
  std::vector<float> halves(stored.size());
  for (int d = 0; d < head_dim; ++d) halves[size_t(d)] = stored[size_t(flyx::ops::rope_halves_source(d, rot_dim))];
  return {L.put(halves), float(n.offset), float(n.eps)};
}

}  // namespace

StateMap bind_states(flyx_bmodel* m, const flyx_model_desc& d) {
  StateMap sm;
  // Stacked drafter caches (DFlash2's and DSpine's) follow m->kv_format (FP8 or NVFP4) whenever their shape and
  // options support scaled attention, and fall back to binary16 otherwise (or when draft_kv=16).  EAGLE-4's and
  // DSpark's caches stay binary16, as does a draft attention block's cache whose shape scaled causal kernels do not
  // take (e.g., an MTP layer with 12 query heads per KV head beside QSA target layers: only drafting reads it, never
  // altering output tokens).
  const size_t n_states = size_t(std::max(d.n_states, 0));
  std::vector<bool> keep_kv16(n_states, false);
  std::vector<bool> allow_stacked_scaled(n_states, false);
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_DFLASH2 || blk.kind == FLYX_BLOCK_DSPINE) {
      const int kv = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.kv : blk.dspine.kv;
      const int nh = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.n_heads : blk.dspine.n_heads;
      const int nkv = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.n_kv : blk.dspine.n_kv;
      const int hd = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.head_dim : blk.dspine.head_dim;
      const int win = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.window : blk.dspine.window;
      if (kv >= 0 && kv < d.n_states) {
        if (dflash_kv_scaled_supported(m->opt.kernels, nh, nkv, hd, win, m->kv_format))
          allow_stacked_scaled[size_t(kv)] = true;
        else
          keep_kv16[size_t(kv)] = true;
      }
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      // EAGLE-4's draft steps attend over a window on the per-head binary16 kernel.
      const int kv = blk.eagle4.kv;
      if (kv >= 0 && kv < d.n_states) keep_kv16[size_t(kv)] = true;
    } else if (blk.kind == FLYX_BLOCK_DSPARK_LAYER) {
      // DSpark's custom block attention kernel reads binary16.
      const int kv = blk.dspark_layer.kv;
      if (kv >= 0 && kv < d.n_states) keep_kv16[size_t(kv)] = true;
    } else if (blk.kind == FLYX_BLOCK_ATTN && blk.attn.kv >= 0 && blk.attn.kv < d.n_states &&
               d.states[blk.attn.kv].draft && !blk.attn.has_indexer) {
      const bool ok = m->kv_format == kv_storage::KvFormat::nvfp4
                          ? kv_nvfp4_supported(m->opt.kernels, blk.attn.n_heads, blk.attn.n_kv, blk.attn.head_dim)
                          : kv_fp8_supported(m->opt.kernels, blk.attn.n_heads, blk.attn.n_kv, blk.attn.head_dim);
      if (!ok) keep_kv16[size_t(blk.attn.kv)] = true;
    }
  }
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& s = d.states[i];
    sm.kv.push_back(-1);
    sm.index.push_back(-1);
    sm.gdn.push_back(-1);
    sm.sconv.push_back(-1);
    sm.ring.push_back(false);
    switch (s.kind) {
      case FLYX_STATE_KV: {
        sm.kv.back() = int(m->states.kv.size());
        // The requested scaled format (FP8 or NVFP4) for the target's caches, the MTP layer's beside them, and
        // supported DFlash2 / DSpine stacked caches (only drafting reads them, so their rounding moves how many drafts
        // are accepted, never the output); EAGLE-4, DSpark, draft_kv=16, unsupported stacked caches, and draft layers
        // whose shape scaled kernels reject stay binary16.
        const bool layers_ok = s.layers == 1 || allow_stacked_scaled[size_t(i)];
        const kv_storage::KvFormat fmt =
            (m->kv_format != kv_storage::KvFormat::binary16 && layers_ok && !(s.draft && m->opt.draft_kv16) &&
             !keep_kv16[size_t(i)])
                ? m->kv_format
                : kv_storage::KvFormat::binary16;
        KvSpec& kv = m->states.kv.emplace_back(KvSpec{s.layers, s.n_kv, s.head_dim, fmt, s.draft != 0, s.window});
        if (interfaces::drafter_kv_declared(d, i)) kv.drafter = interfaces::drafter_kv_ordinal(d, i);
        break;
      }
      case FLYX_STATE_INDEXER:
        expect(s.head_dim > 0 && s.head_dim <= 256, "indexer key width");
        sm.index.back() = int(m->states.index.size());
        m->states.index.push_back({s.head_dim, 0});
        break;
      case FLYX_STATE_GDN: {
        sm.gdn.back() = int(m->states.gdn.size());
        GdnDims gd{s.nk, s.nv, s.dk, s.dv, s.conv, s.head_order == FLYX_GDN_HEADS_TILED, 0,
                   s.gdn_rule == FLYX_GDN_RULE_SSM};
        gd.updates = std::max(s.updates, 1);  // its window's and replay rows' width (flyx_gdn_state_channels)
        m->states.gdn.push_back(gd);
        break;
      }
      case FLYX_STATE_PLE:
        expect(s.conv >= 2 && s.conv <= 64 && s.width < s.conv && s.channels < INT_MAX, "PLE history dimensions");
        sm.sconv.back() = int(m->states.sconv.size());
        m->states.sconv.push_back({s.conv, s.channels + 1});
        break;
      case FLYX_STATE_SHORTCONV:
        sm.sconv.back() = int(m->states.sconv.size());
        expect(s.conv >= 2 && s.channels > 0, "ShortConv state: invalid conv or channels");
        m->states.sconv.push_back({s.conv, s.channels});
        break;
      case FLYX_STATE_RING:
        expect(m->states.ring_width == 0, "more than one hidden ring");
        m->states.ring_width = s.width;
        sm.ring.back() = true;
        break;
      default: throw std::runtime_error("state kind " + std::to_string(s.kind) + ": not implemented by this backend");
    }
  }
  // A GDN state's decay floor is its blocks' (one a state: abi_checks.h gated_delta_product_refusal), which gdn_prep
  // reads from the state's dims where it runs on the state's replay rows.  A block naming no GDN state is refused when
  // it binds (state_of).
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind != FLYX_BLOCK_GDN || blk.gdn.state < 0 || blk.gdn.state >= int(sm.gdn.size())) continue;
    if (const int g = sm.gdn[size_t(blk.gdn.state)]; g >= 0) m->states.gdn[size_t(g)].g_min = float(blk.gdn.decay_min);
  }
  return sm;
}

namespace {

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

AttnBlock attention(WeightLoader& L, const flyx_attn_block& b, const StateMap& sm, AdapterCarve& carve,
                    DraftQuant dq = DraftQuant::kNone) {
  AttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.nkv = b.n_kv;
  a.hd = b.head_dim;
  a.rot = b.rot_dim;
  a.theta = b.theta;
  a.mrope_section[0] = b.mrope_section[0];
  a.mrope_section[1] = b.mrope_section[1];
  a.mrope_section[2] = b.mrope_section[2];
  a.mrope_interleaved = b.mrope_interleaved;
  a.yarn = RopeYaRN::from(b.yarn);
  if (a.yarn.active())
    expect(std::isfinite(a.yarn.factor) && a.yarn.orig_ctx > 0 && std::isfinite(a.yarn.beta_fast) &&
               a.yarn.beta_fast > 0.0 && std::isfinite(a.yarn.beta_slow) && a.yarn.beta_slow > 0.0 &&
               std::isfinite(a.yarn.attn_factor) && a.yarn.attn_factor > 0.0 &&
               std::isfinite(a.yarn.ext_factor) && a.yarn.ext_factor >= 0.0,
           "invalid YaRN rotary scaling parameters");
  // q.k's scale: the block's own (Gemma 4's, ABI 91), else 1 / sqrt(head_dim)
  a.scale = b.scale > 0.f ? b.scale : 1.f / std::sqrt(float(b.head_dim));
  if (b.rope_kind == FLYX_ROPE_PROPORTIONAL) {  // the whole head's pairs, those past rot_dim / 2 at 0 (still)
    expect(b.rot_dim > 0 && b.rot_dim <= b.head_dim && b.rot_dim % 2 == 0 && b.mrope_section[0] == 0 &&
               b.mrope_section[1] == 0 && b.mrope_section[2] == 0 && !a.yarn.active(),
           "proportional rotary over more dims than the head's, with 3D sections or with YaRN");
    double* tab = L.model()->alloc<double>(size_t(b.head_dim / 2));
    if (!L.measuring()) {
      std::vector<double> inv(size_t(b.head_dim / 2));
      flyx::ops::proportional_inv_freq(b.theta, b.head_dim, b.rot_dim, inv.data());
      L.copy_to_dst(tab, inv.data(), inv.size() * sizeof(double));
    }
    a.rope = tab;
    a.rot = b.head_dim;  // attn_prep turns the whole head's pairs, by the table
  } else {
    // interleaved: PLAIN's rotation of q's and k's rows uploaded in the halves order (q_rows and k_rows below)
    expect(b.rope_kind == FLYX_ROPE_PLAIN || b.rope_kind == FLYX_ROPE_INTERLEAVED, "unknown rotary kind");
    expect(b.rope_kind == FLYX_ROPE_PLAIN ||
               (b.rot_dim >= 0 && b.rot_dim <= b.head_dim && b.head_dim > 0 &&
                (b.rot_dim > 0 ? b.rot_dim : b.head_dim) % 2 == 0 && b.mrope_section[0] == 0 &&
                b.mrope_section[1] == 0 && b.mrope_section[2] == 0 && !a.yarn.active() && !b.v_from_k &&
                !b.has_indexer),
           "interleaved rotary over more dims than the head's, with 3D sections, YaRN, v from k or an indexer");
    rope_register(a.theta, a.rot, a.yarn);  // attn_prep's rotary factors, once
  }
  a.v_from_k = b.v_from_k != 0;
  if (b.v_norm) a.v_eps = float(b.k_norm.eps);
  expect(!b.v_norm || (b.k_norm.w >= 0 && b.k_norm.eps > 0), "a weightless v norm without k's norm (its eps)");
  if (b.has_post_norm) a.post_norm = norm(L, b.post_norm);
  a.gate = b.gate != FLYX_GATE_NONE;
  a.body_only = b.body_only != 0;
  a.norm = a.body_only ? Norm{} : norm(L, b.norm);
  // The kernels read every head's q, then every head's gate: a file that keeps
  // a head's gate rows after its q rows is uploaded in that order (and so is an adapter's q, in its own layout).
  // Interleaved rotary: each head's dims of q and k in the halves order the kernels rotate (rope_halves_source), the
  // gate's rows as stored.  On NoPE layers (rot_dim == 0, e.g. Muse Glimmer global layers), llama.cpp still stores q
  // and k interleaved across head_dim, so un-permute across head_dim to align with HF split-half LoRA rows.
  const bool interleaved = b.rope_kind == FLYX_ROPE_INTERLEAVED;
  const int perm_dim = b.rot_dim > 0 ? b.rot_dim : b.head_dim;
  const auto halves = [hd = size_t(b.head_dim), rot = perm_dim](size_t r) {
    return r / hd * hd + size_t(flyx::ops::rope_halves_source(int(r % hd), rot));
  };
  WeightLoader::RowOrder q_rows = attn_gate_rows(b, b.gate), k_rows;
  if (interleaved) {
    q_rows = [halves, gate = q_rows, q = size_t(b.n_heads) * b.head_dim](size_t r) {
      const size_t at = r < q ? halves(r) : r;
      return gate ? gate(at) : at;
    };
    k_rows = halves;
  }
  const bool separate = b.gate == FLYX_GATE_SEPARATE;
  a.separate_gate = separate;
  expect(b.gate_lora.rank >= 0 && b.gate_lora.rank8 >= 0, "an adapter of a negative rank");
  expect(separate || (b.gate_lora.rank == 0 && b.gate_lora.rank8 == 0),
         "an attention block's gate_lora requires FLYX_GATE_SEPARATE");
  expect(!separate || b.gate_w >= 0, "an attention block's gate weight of its own missing");
  const BlockLinears adapted = linears(b);
  int rows = 0;
  expect(!a.v_from_k || (b.v < 0 && b.v_b < 0 && b.lora[FLYX_LIN_V].rank <= 0 && b.lora[FLYX_LIN_V].rank8 == 0 &&
                         b.lora[FLYX_LIN_K].rank <= 0 && b.lora[FLYX_LIN_K].rank8 == 0),
         "v from k's projection beside a v weight, bias or adapter (or an adapter on k)");
  a.kv_shared = b.kv_shared != 0;
  expect(!a.kv_shared || (b.k < 0 && b.v < 0 && b.k_norm.w < 0 && !b.v_norm && !a.v_from_k && b.q_b < 0 &&
                          !a.gate && b.sinks < 0 && !any_lora(adapted.lora, adapted.n)),
         "an attention block reading another's K/V with a k or v (or biases, a gate, sinks, adapters) of its own");
  // q|k|v (q alone where the block reads another's K/V, q|k where v is k's projection), a gate weight of its own after
  // k|v (FLYX_GATE_SEPARATE: keeping q|k|v contiguous so shared-quant q/k/v merge into one BlockMat run)
  std::vector<int> in_ws{b.q};
  std::vector<WeightLoader::RowOrder> in_rows{q_rows};
  if (!a.kv_shared) in_ws.push_back(b.k), in_rows.push_back(k_rows);
  if (!a.kv_shared && !a.v_from_k) in_ws.push_back(b.v), in_rows.emplace_back();
  if (separate) in_ws.push_back(b.gate_w), in_rows.emplace_back();
  // A DSA indexer's key projection reads the block's input as q, k and v do: its rows after theirs, one GEMM
  // (backends/common/target_stacks.h)
  const bool dsa = b.has_indexer && b.index_mode == FLYX_INDEX_DSA;
  if (dsa) in_ws.push_back(b.index_k), in_rows.emplace_back(), a.dsa_key = b.index_dim;
  a.w_in = L.lin_stack_quant(in_ws, dq, &rows, in_rows);
  expect(rows == a.n_in(), "attention q|k|v rows do not match its dimensions");
  a.w_out = L.lin_quant(b.o, dq);
  a.q_norm = interleaved ? head_norm_halves(L, b.q_norm, b.head_dim, perm_dim) : head_norm(L, b.q_norm);
  a.k_norm = interleaved ? head_norm_halves(L, b.k_norm, b.head_dim, perm_dim) : head_norm(L, b.k_norm);
  a.kv = state_of(sm.kv, b.kv, "K/V");
  if (b.has_indexer) {
    expect(b.index_kv_heads == 1 && b.index_heads > 0 && b.group_size > 0 && b.token_budget >= b.group_size &&
               b.token_budget % b.group_size == 0 && b.index_dim >= a.rot,
           "sparse attention dimensions");
    expect(index_fits(b.index_heads, b.index_dim),
           std::string("sparse attention indexer wider than its kernels take (dims at most 256; heads x dims at most "
                       "4096)") + more_shapes());
    a.index_state = state_of(sm.index, b.index_state, "indexer");
    IndexSpec& is = L.model()->states.index.at(size_t(a.index_state));
    expect(is.dim == b.index_dim && (is.group == 0 || is.group == b.group_size),
           "sparse attention block and its indexer state differ in shape");
    is.group = b.group_size;
    a.index_dim = b.index_dim;
    a.index_heads = b.index_heads;
    a.group = b.group_size;
    a.budget = b.token_budget;
    // QSA's per-head query and key norms; DSA has none (index_mode_rule: weights -1); its keys' LayerNorm: index_k_out
    if (!dsa) a.index_q_norm = norm(L, b.index_q_norm), a.index_k_norm = norm(L, b.index_k_norm);
    if (dsa) {  // its rules: abi_checks.h index_mode_rule, which open checks (keeps_mode_rules)
      a.index_mode = FLYX_INDEX_DSA;
      a.key_bits = b.index_key_bits;
      a.index_in = L.lin_stack_quant({b.index_q}, dq, &rows);
      expect(rows == b.index_heads * b.index_dim && L.t(b.index_w)->ndim == 2 &&
                 L.t(b.index_w)->shape[0] == b.index_heads && L.t(b.index_w)->shape[1] == b.hidden,
             "a DSA indexer's query or head weight rows do not match its heads");
      // its rows' head weights in index_proj's key columns (dsa_inputs): no more heads than a key's dims
      expect(b.index_heads <= b.index_dim, "a DSA indexer of more heads than a key has dims");
      a.index_w = dsa_head_weights(L, b.index_w);
      a.iq_norm = layer_norm(L, b.index_q_in);
      a.ik_norm = layer_norm(L, b.index_k_out);
      // the keys as the indexer rounds them, whatever option index_prec (QSA's) says
      const int prec = b.index_key_bits == 16 ? kIndexFp16 : kIndexFp32;
      expect(index_prec_fits(prec, true), std::string("a DSA indexer of float32 keys") + more_shapes());
      expect(is.prec < 0 || is.prec == prec, "attention blocks of one indexer state with keys of other bits");
      is.prec = prec;
    } else {
      a.index_in = L.lin_stack_quant({b.index_q, b.index_k}, dq, &rows);
    }
  }
  expect((b.q_b >= 0) == (b.k_b >= 0) && (b.k_b >= 0) == (b.v_b >= 0) && (b.q_b < 0 || !a.gate),
         "an attention block's q, k and v biases: all three or none, never with an output gate");
  if (b.q_b >= 0) {  // stacked as w_in's rows
    if (L.measuring()) {
      a.qkv_b = L.model()->alloc<float>(size_t(a.n_in()));
    } else {
      std::vector<float> qkv;
      const int bs[3] = {b.q_b, b.k_b, b.v_b};
      for (size_t bi = 0; bi < 3; ++bi) {
        std::vector<float> v = L.host_f32(bs[bi]);
        if (interleaved && bi < 2) {  // q's and k's in their rows' halves order
          const std::vector<float> stored = v;
          for (size_t r = 0; r < v.size(); ++r) v[r] = stored[halves(r)];
        }
        qkv.insert(qkv.end(), v.begin(), v.end());
      }
      qkv.resize(qkv.size() + size_t(a.dsa_key), 0.f);  // a DSA indexer's key rows: none
      expect(int(qkv.size()) == a.n_in(), "an attention block's q|k|v biases do not match its rows");
      a.qkv_b = L.model()->alloc<float>(qkv.size());
      L.copy_to_dst(a.qkv_b, qkv.data(), qkv.size() * sizeof(float));
    }
  }
  if (b.o_b >= 0) a.o_b = L.vec(b.o_b);
  if (b.sinks >= 0) {
    expect(L.t(b.sinks)->ndim == 1 && L.t(b.sinks)->shape[0] == b.n_heads, "an attention block's sinks are not [nh]");
    a.sinks = L.vec(b.sinks);
  }
  expect(b.window >= 0 && b.window == L.model()->states.kv[size_t(a.kv)].window,
         "an attention block's window is not its cache's");
  a.window = b.window;
  // a window's attention takes the per-head kernel, which reads binary16 caches
  if (b.window > 0) L.model()->states.kv[size_t(a.kv)].fmt = kv_storage::KvFormat::binary16;
  const bool fused_gate = a.gate && !separate;
  expect(!fused_gate || (b.lora[FLYX_LIN_Q].rank <= 0 && b.lora[FLYX_LIN_Q].rank8 == 0) ||
             b.lora_gate == FLYX_GATE_AFTER_Q || b.lora_gate == FLYX_GATE_PER_HEAD,
         "an adapter on a gated attention's q whose gate rows' layout the block does not say");
  a.lora = block_lora(L, adapted, carve, attn_adapter_order(b));
  // An adapter's GEMM reads its input as the linear's bf16 or NVFP4 GEMM does (three bf16 parts, or prefill's bf16
  // rows); beside GGML block weights, whose kernels stage theirs in 8 bits or binary16 pairs, the generic producers'
  // float32 rows (regions/attention.cpp attn_layer).  Its q adapter covers the gate's rows too, uploaded as the
  // weight's.
  return a;
}

}  // namespace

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

// The weights a GDN block's in-projection stacks, in its rows' order: qkv | z | b | a, or q | k | v | z | b | a where
// q, k and v are apart (qkv -1); Mamba-2's qkv | z | b (b its dt, no a).
std::vector<int> gdn_in_weights(const flyx_gdn_block& b) {
  if (b.rule == FLYX_GDN_RULE_SSM) return {b.qkv, b.z, b.b};
  if (b.qkv >= 0) return {b.qkv, b.z, b.b, b.a};
  return {b.q, b.k, b.v, b.z, b.b, b.a};
}

GdnBlock gdn(WeightLoader& L, const flyx_gdn_block& b, const StateMap& sm, AdapterCarve& carve) {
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
    if (L.measuring()) {
      g.A_log = L.model()->alloc<float>(WeightLoader::numel(L.t(b.A_log)));
    } else {
      std::vector<float> a = L.host_f32(b.A_log);
      for (float& v : a) {
        expect(v < 0.f && std::isfinite(v), "GDN decay -exp(A_log) must be negative");
        v = float(std::log(-double(v)));
      }
      g.A_log = L.put(a);
    }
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

MlpBlock mlp(WeightLoader& L, const flyx_mlp_block& b, AdapterCarve& carve, DraftQuant dq = DraftQuant::kNone,
             const flyx_model_desc* d = nullptr) {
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
    expect(d && b.per_layer_input >= 0 && b.per_layer_input < d->n_blocks &&
               d->blocks[b.per_layer_input].kind == FLYX_BLOCK_PER_LAYER_INPUT && b.has_post_norm &&
               dq == DraftQuant::kNone,
           "an MLP block's per-layer stage without a per-layer input block (or a norm after down)");
    const auto& q = d->blocks[b.per_layer_input].per_layer_input;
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

LoopWeights loop_weights(WeightLoader& L, int down, int gain, int forget, int hidden, int rank) {
  auto shaped = [&](int w, int N, int K) {
    const flyx_tensor_view* v = L.t(w);
    return v->ndim == 2 && v->shape[0] == N && v->shape[1] == K;
  };
  expect(shaped(down, rank, 2 * hidden) && shaped(gain, hidden, rank) && shaped(forget, hidden, rank),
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

RelAttnBlock rel_attn(WeightLoader& L, const flyx_rel_attn_block& b, const StateMap& sm, AdapterCarve& carve) {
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

MoeBlock init_moe_meta(const flyx_moe_block& b) {
  MoeBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.n_experts = b.n_experts;
  f.top_k = b.top_k;
  f.conv = b.conv;
  f.body_only = b.body_only != 0;
  f.gating_sigmoid = b.gating != 0;
  f.norm_weights = b.norm_weights != 0;
  f.route_scale = b.route_scale;
  f.norm_eps = b.norm_eps;
  const bool oai = b.act == FLYX_MOE_SWIGLU_OAI;
  f.act = b.act == FLYX_MOE_RELU2
              ? MoeAct{b.act, 0.f, b.act_limit, nullptr}  // b: relu2's limit (0: the plain square)
              : MoeAct{b.act, oai ? b.act_alpha : b.situ_beta, oai ? b.act_limit : b.situ_linear_beta, nullptr};
  f.router_bias_on_logits = b.router_bias_on_logits != 0;  // open's rules: with router_bias and sigmoid gating alone
  f.latent = b.latent;
  f.from_side = b.routed_from_side != 0;
  f.separate_gate_up = b.separate_gate_up != 0;
  f.loop_rank = b.loop_rank;
  return f;
}

// A fixed projection (a drafter's) packs all experts. A paged projection describes its planes until materialization.
MoeBlock moe(WeightLoader& L, const flyx_moe_block& b, const StateMap& sm, AdapterCarve& carve,
             const flyx_model_desc& d, std::shared_ptr<const PagedExpertLayer> deferred = nullptr) {
  expect(b.act == FLYX_MOE_SWIGLU || (b.act == FLYX_MOE_SITU && b.situ_beta > 0.f) ||
             (b.act == FLYX_MOE_SWIGLU_OAI && b.act_limit > 0.f) || b.act == FLYX_MOE_GELU_TANH ||
             b.act == FLYX_MOE_RELU2,
         "an MoE block's activation out of range");
  const bool gateless = b.act == FLYX_MOE_RELU2;
  MoeBlock f = init_moe_meta(b);
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  f.router = L.lin_f32(b.router);
  if (b.router_bias >= 0) f.router_bias = L.vec(b.router_bias);
  if (b.router_logit_b >= 0) f.router_logit_b = L.vec(b.router_logit_b);
  // Latent experts (open's rules: RELU2's, with all three of latent_down, latent_up and latent_norm): their
  // input latent_down [latent, hidden] of the rows the router reads, their sum normed and projected back by
  // latent_up [hidden, latent]; gate_up their up [E, inter, latent] and down [E, latent, inter]
  // (MoeBlock::expert_in)
  if (b.latent > 0) {
    auto shaped = [&](int w, std::initializer_list<int64_t> dims) {
      const flyx_tensor_view* t = L.t(w);
      if (!t || t->ndim != int(dims.size())) return false;
      int k = 0;
      for (const int64_t n : dims)
        if (t->shape[k++] != n) return false;
      return true;
    };
    const int64_t Lt = b.latent, Ht = b.hidden, It = b.inter, Et = b.n_experts;
    expect(shaped(b.latent_down, {Lt, Ht}) && shaped(b.latent_up, {Ht, Lt}),
           "an MoE block's latent_down is not [latent, hidden] or its latent_up not [hidden, latent]");
    expect(shaped(b.gate_up, {Et, It, Lt}) && shaped(b.down, {Et, Lt, It}),
           "an MoE block's latent experts: gate_up not [E, inter, latent] or down not [E, latent, inter]");
    f.latent_down = L.lin(b.latent_down);
    f.latent_up = L.lin(b.latent_up);
    f.latent_norm = norm(L, b.latent_norm);
  }
  expect((b.gate_up >= 0) != (b.gate >= 0) && (b.gate >= 0) == (b.up >= 0),
         "an MoE block names its gate and up fused or apart, one way");
  expect(!gateless || (b.gate_up >= 0 && b.gate_b < 0 && b.up_b < 0 && b.down_b < 0 &&
                       (!b.has_shared || b.shared_gate < 0) &&
                       std::none_of(std::begin(b.lora), std::end(b.lora),
                                    [](const flyx_lora& l) { return l.rank > 0; })),
         "an MoE block of gateless experts with a gate, biases or adapters");
  const bool slab = L.model()->slab_sink != nullptr;
  const bool measure_only = L.measuring();
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  // Gate and up apart with per-expert scales of their own (GGML's NVFP4 experts), stacked into one GEMM: under
  // gate's, each expert's routed weight times up's over gate's, as SiLU(gate) up and GELU(gate) up are linear in up.
  // Not with biases, which the ratio would scale too: up's before the activation, down's inside w (down + b).
  std::vector<float> up_over_gate;
  if (b.gate_up < 0 && b.separate_gate_up == 0) {
    const std::vector<float> sg = L.expert_scales(b.gate), su = L.expert_scales(b.up);
    if (sg != su) {
      expect((b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH) && b.gate_b < 0 && b.up_b < 0 && b.down_b < 0,
             "an MoE block's gate and up with scales apart, under an activation not linear in up or with biases");
      up_over_gate.resize(E);
      for (size_t e = 0; e < E; ++e) {
        expect(sg[e] > 0.f && std::isfinite(su[e] / sg[e]), "an MoE block's gate scale is not positive");
        up_over_gate[e] = su[e] / sg[e];
      }
    }
  }
  std::vector<float> gu_b;  // an expert's gate then up biases, as its fused rows
  if (b.gate_b >= 0 || b.up_b >= 0) {
    expect(b.gate_up < 0, "biases on an MoE block's fused gate|up");
    if (!measure_only) {
      gu_b.assign(E * 2 * I, 0.f);
      for (auto [w, off] : {std::pair{b.gate_b, size_t(0)}, {b.up_b, I}}) {
        if (w < 0) continue;
        const std::vector<float> v = L.host_f32(w);
        expect(v.size() == E * I, "an MoE block's gate or up biases are not [E, I]");
        for (size_t e = 0; e < E; ++e) std::copy_n(v.data() + e * I, I, gu_b.data() + e * 2 * I + off);
      }
    }
  }
  if (b.down_b >= 0) {
    expect(b.post_conv < 0, "down biases on an MoE block with a post-FFN ShortConv");
    expect(L.t(b.down_b)->ndim == 2 && size_t(L.t(b.down_b)->shape[0]) == E && size_t(L.t(b.down_b)->shape[1]) == H,
           "an MoE block's down biases are not [E, H]");
  }
  auto biases = [&]() {
    if (b.gate_b >= 0 || b.up_b >= 0) {
      if (measure_only) f.act.bias = L.model()->alloc<float>(E * 2 * I);
      else if (!gu_b.empty()) f.act.bias = L.put(gu_b);
    }
    if (b.down_b >= 0) f.down_b = L.vec(b.down_b);
  };
  if (f.separate_gate_up)
    expect(b.gate >= 0 && moe_act_base(f.act) && b.gate_b < 0 && b.up_b < 0,
           "an MoE block's separately run gate and up: SwiGLU, SiTU or GELU without biases");
  if (deferred) {
    if (!slab) expect(false, "a deferred MoE layer requires paged slab binding");
    auto describe = [&](const PagedExpertProjection& p) {
      for (const int w : p.weights) L.t(w);
      return expert_mat_at(p.layout, p.dtype, p.activations, p.experts, p.rows);
    };
    f.gate_up = describe(deferred->gate_up);
    if (f.separate_gate_up) f.up = describe(deferred->up);
    f.down = describe(deferred->down);
    if (slab) f.described_experts = deferred;
    biases();
  } else if (f.separate_gate_up) {
    f.gate_up = L.expert_mat(b.gate);
    f.up = L.expert_mat(b.up);
    f.down = L.expert_mat(b.down);
    biases();
  } else if (b.gate_up >= 0) {
    f.gate_up = L.expert_mat(b.gate_up);
    f.down = L.expert_mat(b.down);
    biases();
  } else {
    // Gate and up stored apart, stacked here as one gate|up matrix (all experts resident).
    f.gate_up = L.expert_mat(std::vector<int>{b.gate, b.up}, true);
    f.down = L.expert_mat(b.down);
    biases();
  }
  // NVFP4 rounds on Q8 inputs use the block kernels even when every weight in the file is
  // stored in native planes. Their first call may be inside adaptive graph capture, where
  // the table upload is forbidden. Deferred projections have no data pointers until publish.
  const bool q8_rounds = L.model()->opt.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8;
  if (q8_rounds && (deferred ? deferred->gate_up.layout.format == ExpertLayout::nvfp4 ||
                                 deferred->down.layout.format == ExpertLayout::nvfp4
                           : f.gate_up.q || f.down.q))
    blocks_init();
  // The clamped SwiGLU and expert biases (gpt-oss's) have the expert kernels' instances of their own on MXFP4 blocks,
  // NVFP4 planes and bf16 rows alone; the other GGML blocks' kernels take neither (moe_blocks_impl.cuh moe_blocks_own),
  // nor do NVFP4 planes' q8 rounds (moe_nvfp4_rounds=q8: the GGML blocks' dp4a tile, moe_blocks_nvfp4.cu).
  // Gateless experts run their two GEMMs unfused on any format (moe_layer), the activation a launch between them.
  if ((!moe_act_base(f.act) || f.down_b) && !gateless) {
    auto own = [&](const ExpertMat& m) {
      return m.packed() ? m.blk.dtype == FLYX_DT_GGML_MXFP4 : !(m.q && q8_rounds);
    };
    // A deferred layer's templates hold no planes (packed() and q read them): the same choice from its formats.
    auto own_deferred = [&](const PagedExpertProjection& p) {
      return p.layout.format == ExpertLayout::ggml_blocks ? p.dtype == FLYX_DT_GGML_MXFP4 : !q8_rounds;
    };
    expect(deferred ? own_deferred(deferred->gate_up) && own_deferred(deferred->down) : own(f.gate_up) && own(f.down),
           "an MoE block's clamped SwiGLU or expert biases on GGML blocks other than MXFP4, or on NVFP4 planes in q8 "
           "rounds (moe_nvfp4_rounds=q8)");
  }
  if (b.has_shared) {
    f.shared_inter = b.shared_inter;
    f.shared_gu = gateless ? L.lin(b.shared_up) : L.lin_stack({b.shared_gate, b.shared_up});
    f.shared_down = L.lin(b.shared_down);
    if (b.shared_router >= 0) f.shared_router = L.vec(b.shared_router);
  }
  if (b.post_conv >= 0) f.post_conv = L.vec(b.post_conv);
  if (b.res_query >= 0) f.res_query = L.vec(b.res_query);
  if (b.loop_rank > 0)
    f.loop_ctrl = loop_weights(L, b.loop_ctrl_down, b.loop_ctrl_gain, b.loop_ctrl_forget, b.hidden, b.loop_rank);
  if (b.sconv >= 0) {
    f.sconv = state_of(sm.sconv, b.sconv, "ShortConv");
    f.sconv_offset = b.sconv_offset;
  }
  // ABI 91: an MLP beside the experts, the norm after them and the norm after their sum, which moe_layer takes
  // together (its mlp_y path, where the experts' output lands in h, the input shared experts would read, and nothing
  // else follows the experts).  Beside latent experts the MLP alone, without those norms (open's rules: their
  // MLP RELU2 or SwiGLU), its output added after their routed value: an MLP block of their width, with or without its
  // norm after down, without a layer scalar, a per-layer stage or adapters; run as a body where both are bodies
  // (MoeRun's mlp_into_x), else into post_raw (plan.cpp's supported() checks its width and adapters again on the bound
  // blocks).
  const bool beside_mlp = b.has_mlp || b.has_post_norm || b.has_out_norm;
  if (b.latent > 0) {
    if (b.has_mlp) {
      const bool is_mlp = b.mlp >= 0 && b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP;
      const flyx_mlp_block* g = is_mlp ? &d.blocks[b.mlp].mlp : nullptr;
      expect(g && g->hidden == b.hidden && !g->has_out_scale && !g->has_per_layer && !any_lora(g->lora, 3),
             "an MoE block's MLP beside its latent experts: not an MLP block of its width, or one with a layer "
             "scalar, a per-layer stage or adapters");
      f.mlp = b.mlp;
    }
  } else if (beside_mlp) {
    expect(b.has_mlp && b.has_post_norm && b.has_out_norm && b.post_conv < 0 && b.res_query < 0 && b.loop_rank == 0 &&
               b.down_b < 0 && !b.has_shared,
           "an MoE block with some but not all of an MLP beside its experts, the norm after them and the norm after "
           "their sum (CUDA takes the three together), or with them beside a ShortConv, a depth-residual mix, a loop "
           "controller, down biases or shared experts");
    // what mlp runs beside experts (its branch): an MLP block of this width with its norm after down, without a
    // layer scalar, a per-layer stage or adapters
    const bool is_mlp = b.mlp >= 0 && b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP;
    const flyx_mlp_block* g = is_mlp ? &d.blocks[b.mlp].mlp : nullptr;
    expect(g && g->hidden == b.hidden && g->has_post_norm && !g->has_out_scale && !g->has_per_layer &&
               !any_lora(g->lora, 3),
           "an MoE block's MLP beside its experts: not an MLP block of its width with its norm after down, or one "
           "with a layer scalar, a per-layer stage or adapters");
    f.mlp = b.mlp;
    f.post_norm = norm(L, b.post_norm);
    f.out_norm = norm(L, b.out_norm);
    if (b.out_scale >= 0) f.out_scale = L.vec(b.out_scale);
  }
  if (b.has_router_norm) {  // its norm's weight, its scale and router_mul in one weight of the router's norm
    expect(b.router_norm.w >= 0 || b.router_norm.offset == 0.0, "a weightless router norm with an offset");
    f.router_in = L.model()->alloc<float>(H);
    if (!measure_only) {
      std::vector<float> w(H, 1.f);
      if (b.router_norm.w >= 0) {
        const std::vector<float> v = L.host_f32(b.router_norm.w);
        expect(v.size() == H, "an MoE block's router norm is not [H]");
        for (size_t c = 0; c < H; ++c) w[c] = float(b.router_norm.offset) + v[c];
      }
      if (b.router_in >= 0) {
        const std::vector<float> v = L.host_f32(b.router_in);
        expect(v.size() == H, "an MoE block's router scale is not [H]");
        for (size_t c = 0; c < H; ++c) w[c] *= v[c];
      }
      if (b.router_mul != 0.f)
        for (float& x : w) x *= b.router_mul;
      L.copy_to_dst(f.router_in, w.data(), H * sizeof(float));
    }
    f.router_eps = float(b.router_norm.eps);
  }
  if (b.has_expert_scale || !up_over_gate.empty()) {
    if (measure_only) {
      f.expert_scale = L.model()->alloc<float>(E);
    } else {
      std::vector<float> s(E, 1.f);
      if (b.has_expert_scale) {
        s = L.host_f32(b.expert_scale);
        expect(s.size() == E, "an MoE block's expert scales are not [E]");
      }
      for (size_t e = 0; e < up_over_gate.size(); ++e) s[e] *= up_over_gate[e];
      f.expert_scale = L.put(s);
    }
  }
  f.lora = moe_lora(L, b, carve);
  // Its adapters read the gate|up rows the GPU's expert GEMMs write: the CPU computes none of its experts
  // LoRA on MoE blocks runs on the GPU path.
  // nor stacks gate and up under gate's scale (up_over_gate): up's delta would come out times up's over gate's
  expect(!f.lora || up_over_gate.empty(), "an MoE layer with adapters whose gate and up have scales apart");
  return f;
}

// A tap-reading drafter bound again in place of block i keeps the feature offset assign_feature_taps gave the block
// bound there before (none: the one it was bound with).
template <class B>
B keep_feats_offset(const flyx_bmodel* m, int i, B b) {
  if (size_t(i) < m->blocks.size())
    if (const auto* prev = std::get_if<B>(&m->blocks[size_t(i)])) b.feats_offset = prev->feats_offset;
  return b;
}

// Whether a head reads this table too (a tied head reads all of it every token).
bool head_reads(const flyx_model_desc& d, int table) {
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_HEAD && d.blocks[i].head.w == table) return true;
  return false;
}

// Whether head block `block` keeps its weights as the NVFP4 planes the file holds (HeadBlock::wn), not a bf16 copy
// 3.5 times their size: an untied head of ModelOpt or GGML NVFP4 rows of whole 64-value partitions (K % 64 == 0: the
// 1..16-row GEMM gives every row count the same bits) that no clustered KV-shared MTP head is (its pick gathers bf16
// rows: cluster_head_pick).
bool native_fp4_head(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks || d.blocks[block].kind != FLYX_BLOCK_HEAD) return false;
  const int w = d.blocks[block].head.w;
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
  const flyx_tensor_view& t = *d.weights[w].t;
  if ((t.dtype != FLYX_DT_NVFP4 && t.dtype != FLYX_DT_GGML_NVFP4) || t.ndim != 2 || t.shape[1] <= 0 ||
      t.shape[1] % 64 != 0)
    return false;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_EMBED && b.embed.table == w) return false;  // tied: the embedding's table
    if (b.kind == FLYX_BLOCK_KV_SHARED_MTP && b.kv_shared_mtp.head == block &&
        (b.kv_shared_mtp.centroids >= 0 || b.kv_shared_mtp.n_centroids > 0))
      return false;
  }
  return true;
}

// Where a table whose rows a pass gathers by token lives (an embedding's, Gemma 4's per-layer inputs'), with embed
// the option as resolved (open_model: auto is host unless the GPU has room).  Every kernel that reads it gathers the
// rows of a pass's tokens, a few kilobytes: in host memory it frees its size on the GPU, unless a head reads it whole.
// bind() puts it there.
bool token_table_on_host(const flyx_model_desc& d, int table, int embed) {
  return embed == 1 && !head_reads(d, table);
}

// Such a table where token_table_on_host says, into e: packed GGML blocks kept packed (e.blk), else bf16 (e.table).
// what names it in a refusal of the host memory.
void place_token_table(WeightLoader& L, const flyx_model_desc& d, int table, EmbedBlock& e, const char* what,
                       bool movable = false) {
  const bool host = !movable && !L.measuring() && token_table_on_host(d, table, L.model()->opt.embed);
  try {
    if (L.packable(table)) e.blk = host ? L.pack_host(table) : L.pack(table);
    else e.table = host ? L.mat_host(table) : L.mat(table);
  } catch (const OutOfDeviceMemory&) {
    throw;  // Packed host embeddings can still require tables on the device.
  } catch (const CudaError& err) {
    if (!host) throw;
    throw std::runtime_error(std::string(what) + " in host memory: " + err.what() +
                             " (backend option embed=gpu keeps it on the GPU)");
  }
}

// A WRITE's retention [streams, streams] (F32 or BF16, open's rules) as the only entries a WRITE reads, its diagonal,
// widened exactly to float32 [streams].
float* retention_diagonal(WeightLoader& L, int retain, int streams) {
  flyx_bmodel* m = L.model();
  if (L.measuring()) return m->alloc<float>(size_t(streams));
  const std::vector<float> whole = L.host_f32(retain);
  std::vector<float> diagonal(static_cast<size_t>(streams));
  for (size_t s = 0; s < size_t(streams); ++s) diagonal[s] = whole[s * size_t(streams) + s];
  return L.put(diagonal);
}

// A mixer's WRITE whose next block is its layer's FFN READ (a READ of the same streams, then an MLP or MoE): that
// READ's index (HcBlock::write_read), -1 for any other block.  Within a layer only: the next layer's READ is the next
// step's, which binds that layer's weights.
int hc_write_read_index(const flyx_model_desc& d, int i) {
  auto kind = [&](int j) { return j >= 0 && j < d.n_blocks ? d.blocks[j].kind : -1; };
  if (kind(i) != FLYX_BLOCK_HC || d.blocks[i].hc.phase != FLYX_HC_WRITE) return -1;
  const int body = kind(i - 1), ffn = kind(i + 2);
  if (body != FLYX_BLOCK_ATTN && body != FLYX_BLOCK_GDN && body != FLYX_BLOCK_REL_ATTN) return -1;
  if (kind(i + 1) != FLYX_BLOCK_HC || (ffn != FLYX_BLOCK_MLP && ffn != FLYX_BLOCK_MOE)) return -1;
  const flyx_hc_block &w = d.blocks[i].hc, &r = d.blocks[i + 1].hc;
  return r.phase == FLYX_HC_READ && r.streams == w.streams && r.hidden == w.hidden ? i + 1 : -1;
}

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
    if (b.norm.w >= 0) hc.norm = norm(L, b.norm);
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

// This backend runs latent squared-ReLU experts (NemoChonk's) in GGML blocks other than NVFP4 on 8-bit inputs
// (FLYX_ACT_Q8, llama.cpp's) alone; squared-ReLU experts on the hidden rows (Nemotron-H's) take every input.  The
// reason where latent experts `e` take others (bf16, MXFP8, exact's binary16), else null (past moe_experts_rule:
// gate_up and down named).
const char* relu2_block_inputs_rule(const flyx_model_desc& d, const flyx_moe_block& e) {
  if (e.act != FLYX_MOE_RELU2 || e.latent <= 0) return nullptr;
  for (const int w : {e.gate_up, e.down}) {
    const flyx_tensor_view* t = w < d.n_weights ? d.weights[w].t : nullptr;
    if (t && flyx_block_values(t->dtype) && t->dtype != FLYX_DT_GGML_NVFP4 && d.weights[w].activations != FLYX_ACT_Q8)
      return "latent RELU2 experts in GGML blocks with inputs other than 8-bit ones (--activations q8), which this "
             "backend runs them on alone";
  }
  return nullptr;
}

// The rules of the modes this backend runs past HC READ and WRITE's and the gated delta product's, in cpu_ref's order
// (the weights', then each block's in block order, then the MTP layers'), a block's own rules before this backend's
// (relu2_block_inputs_rule): the first refusal, "" where the description keeps them.  FLYX_ACT_F32 goes on F32 or
// BF16 weights alone (lin_f32 holds them exact), of the blocks that read it (routers and the linears bound through
// lin_f32 or dsa_head_weights; lin and the presplit and fused GEMMs give bf16 inputs past FLYX_MAX_ROWS rows).
// Checked on the description before anything is bound, drafters' and paged layers' blocks too, so open refuses before
// any device work.
std::string block_rules_refusal(const flyx_model_desc& d) {
  namespace ac = flyx::backends::abi_checks;
  for (int i = 0; d.weights && i < d.n_weights; ++i)
    if (const char* why = ac::act_f32_rule(d, i)) return ac::weight_refusal(i, why);
  for (int i = 0; d.blocks && i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    const char* why = b.kind == FLYX_BLOCK_ATTN  ? ac::index_mode_rule(b.attn)
                      : b.kind == FLYX_BLOCK_MLP ? ac::relu2_mlp_rule(b.mlp)
                      : b.kind == FLYX_BLOCK_MOE ? ac::moe_experts_rule(d, i)
                                                 : nullptr;
    if (!why && b.kind == FLYX_BLOCK_MOE) why = relu2_block_inputs_rule(d, b.moe);
    if (why) return ac::block_refusal(b.kind, i, why);
  }
  for (int i = 0; d.blocks && i < d.n_blocks; ++i)
    if (const char* why = d.blocks[i].kind == FLYX_BLOCK_MTP ? ac::mtp_rule(d, d.blocks[i].mtp) : nullptr)
      return ac::block_refusal(FLYX_BLOCK_MTP, i, why);
  return {};
}

}  // namespace

bool keeps_mode_rules(const flyx_model_desc& d, std::string* why) {
  *why = flyx::backends::abi_checks::hc_read_write_refusal(d);
  if (why->empty()) *why = flyx::backends::abi_checks::gated_delta_product_refusal(d);
  if (why->empty()) *why = block_rules_refusal(d);
  return why->empty();
}

// Whether weight w is no other block's head and no token table: a head held as planes is read as nothing else.
static bool head_weight_alone(const flyx_model_desc& d, int head, int w) {
  for (int j = 0; j < d.n_blocks; ++j) {
    const flyx_block& b = d.blocks[j];
    if ((j != head && b.kind == FLYX_BLOCK_HEAD && b.head.w == w) || (b.kind == FLYX_BLOCK_EMBED && b.embed.table == w))
      return false;
  }
  return true;
}

Block bind_single_block(WeightLoader& L, const flyx_model_desc& d, int block_index, const StateMap& sm,
                        const DraftQuants& dq, DraftQuant hc_dq,
                        const std::shared_ptr<const PagedExpertLayer>& deferred,
                        const EmbedBlock* tied_embed_src, int tied_embed_weight,
                        const PleBlock* existing_ple, bool skip_selector_codebooks) {
  flyx_bmodel* m = L.model();
  const flyx_block& b = d.blocks[block_index];
  const bool is_draft = m->of_drafter(size_t(block_index));
  AdapterCarve none;
  AdapterCarve& carve = m->skeleton && m->skeleton->adapter_carve ? *m->skeleton->adapter_carve : none;
  auto ref = [&](int owner, int j, int kind, const char* what) {
    expect(j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind,
           "block " + std::to_string(owner) + " names no " + what + " block");
    return j;
  };
  switch (b.kind) {
    case FLYX_BLOCK_EMBED: {
      EmbedBlock e;
      e.hidden = b.embed.hidden;
      e.vocab = b.embed.vocab;
      e.has_norm = b.embed.has_norm != 0;
      if (e.has_norm) e.norm = norm(L, b.embed.norm);
      if (b.embed.scale > 0.f) e.scale = b.embed.scale;
      expect(e.scale == 1.f || !e.has_norm, "an embedding scaled and normed");
      e.host = false;
      place_token_table(L, d, b.embed.table, e, "the embedding", /*movable=*/true);
      return Block{std::move(e)};
    }
    case FLYX_BLOCK_HEAD: {
      HeadBlock h;
      h.hidden = b.head.hidden;
      bool drafters_own = false;
      for (int j = 0; j < d.n_blocks && !drafters_own; ++j)
        drafters_own = d.blocks[j].kind == FLYX_BLOCK_KV_SHARED_MTP && d.blocks[j].kv_shared_mtp.head == block_index &&
                       d.blocks[j].kv_shared_mtp.target_head != block_index;
      expect(h.hidden == m->hidden || drafters_own, "head hidden width does not match model hidden width");
      h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
      h.lora_vocab = b.head.vocab;
      h.softcap = b.head.softcap;
      expect(std::isfinite(b.head.logit_scale) && b.head.logit_scale >= 0.f, "a head logit scale out of range");
      h.logit_scale = b.head.logit_scale > 0.f ? b.head.logit_scale : 1.f;
      h.norm = head_norm(L, b.head.norm);
      if (tied_embed_src && tied_embed_weight >= 0 && b.head.w == tied_embed_weight) {
        h.w = tied_embed_src->table;
        h.wb = tied_embed_src->blk;
        if (h.wb.data) h.wb.rows = h.vocab;
      } else if (native_fp4_head(d, block_index)) {
        // The planes as stored (rs the tensor's gain), every row of the file's (vocab_out reads the first); draft
        // logits read them too (draft_logits: h.draft)
        h.wn = L.lin(b.head.w);
        h.draft = h.wn;
      } else if (L.packable(b.head.w)) {
        // A target's Q8_0 head on 8-bit inputs whose logits are its sums (no scale, softcap or adapter), read as
        // nothing else, is held as planes: a round's choice screens its high plane (head_screen_logits), where every
        // scale is finite.
        const flyx_weight& hw = d.weights[b.head.w];
        const bool planes = m->opt.head_screen && !is_draft && hw.activations == FLYX_ACT_Q8 &&
                            head_planes_fit(hw.t->dtype, int(hw.t->shape[1])) && h.softcap <= 0.f &&
                            h.logit_scale == 1.f && b.head.lora.rank == 0 &&
                            head_weight_alone(d, block_index, b.head.w);
        bool finite = false;
        h.wb = planes ? L.pack_planes(b.head.w, &finite) : L.pack(b.head.w);
        h.wb.rows = h.vocab;
        h.screen = planes && finite;
      } else {
        h.w = L.mat(b.head.w);
      }
      h.lora = block_lora(L, linears(b.head), carve);
      return Block{std::move(h)};
    }
    case FLYX_BLOCK_PER_LAYER_INPUT: {
      const auto& q = b.per_layer_input;
      PerLayerInputBlock p;
      p.layers = q.layers;
      p.dim = q.dim;
      p.table.hidden = q.layers * q.dim;
      p.table.vocab = q.vocab;
      place_token_table(L, d, q.table, p.table, "the per-layer input table");
      p.w_proj = L.lin(q.proj);
      p.norm = norm(L, q.norm);
      p.table_scale = q.table_scale;
      p.proj_scale = q.proj_scale;
      p.mix = q.mix;
      return Block{std::move(p)};
    }
    case FLYX_BLOCK_PLE: {
      PleBlock p = existing_ple ? *existing_ple : PleBlock{};
      if (!existing_ple) {
        p.dims = b.ple;
        p.state = state_of(sm.sconv, b.ple.state, "PLE");
      }
      p.key = L.lin(b.ple.key);
      p.value = L.lin(b.ple.value);
      p.nk = norm(L, b.ple.norm_key);
      p.nq = norm(L, b.ple.norm_query);
      p.nc = norm(L, b.ple.norm_conv);
      p.conv = L.vec(b.ple.conv_w);
      return Block{std::move(p)};
    }
    case FLYX_BLOCK_HC: {
      HcBlock hc = bind_hc(L, b.hc, hc_dq);
      hc.write_read = hc_write_read_index(d, block_index);
      return Block{std::move(hc)};
    }
    case FLYX_BLOCK_ATTN: {
      auto a = attention(L, b.attn, sm, carve, is_draft ? dq.mtp : DraftQuant::kNone);
      if (!is_draft) m->states.kv.at(size_t(a.kv)).sparse = a.index_state >= 0;
      return Block{std::move(a)};
    }
    case FLYX_BLOCK_GDN:
      return Block{gdn(L, b.gdn, sm, carve)};
    case FLYX_BLOCK_MLP:
      return Block{mlp(L, b.mlp, carve, is_draft ? dq.mtp : DraftQuant::kNone, &d)};
    case FLYX_BLOCK_REL_ATTN:
      return Block{rel_attn(L, b.rel_attn, sm, carve)};
    case FLYX_BLOCK_MOE: {
      return Block{moe(L, b.moe, sm, carve, d, deferred)};
    }
    case FLYX_BLOCK_MTP: {
      MtpBlock t;
      t.embed = ref(block_index, b.mtp.embed, FLYX_BLOCK_EMBED, "embedding");
      t.head = ref(block_index, b.mtp.head, FLYX_BLOCK_HEAD, "head");
      t.attn = ref(block_index, b.mtp.attn, FLYX_BLOCK_ATTN, "attention");
      expect(b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
                 (d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MLP || d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE),
             "block " + std::to_string(block_index) + " names no MLP or MoE block");
      t.mlp = b.mtp.mlp;
      if (b.mtp.has_hc) {
        t.has_hc = true;
        t.hc_attn = ref(block_index, b.mtp.hc_attn, FLYX_BLOCK_HC, "HC attn");
        t.hc_ffn = ref(block_index, b.mtp.hc_ffn, FLYX_BLOCK_HC, "HC ffn");
        t.hc_head = ref(block_index, b.mtp.hc_head, FLYX_BLOCK_HC, "HC head");
      }
      t.norm_emb = norm(L, b.mtp.norm_emb);
      t.norm_hidden = norm(L, b.mtp.norm_hidden);
      t.norm = b.mtp.norm.w >= 0 ? norm(L, b.mtp.norm) : Norm{nullptr, 0.f, float(b.mtp.norm.eps)};
      if (b.mtp.has_side) t.has_side = true, t.side_norm = norm(L, b.mtp.side_norm);
      t.fc = L.lin_quant(b.mtp.fc, dq.mtp);
      return Block{std::move(t)};
    }
    case FLYX_BLOCK_DFLASH2:
      return Block{keep_feats_offset(m, block_index, dflash(L, d, b.dflash2, sm, dq.dflash, skip_selector_codebooks))};
    case FLYX_BLOCK_DFLASH2_LAYER:
      return Block{dflash_layer(L, b.dflash2_layer, dq.dflash)};
    case FLYX_BLOCK_DSPARK:
      return Block{keep_feats_offset(m, block_index, dspark(L, d, b.dspark, sm))};
    case FLYX_BLOCK_DSPARK_LAYER:
      return Block{dspark_layer(L, b.dspark_layer, sm, dq.dspark)};
    case FLYX_BLOCK_DSPINE:
      return Block{keep_feats_offset(m, block_index, dspine(L, d, b.dspine, sm, dq.dspine))};
    case FLYX_BLOCK_DSPINE_LAYER:
      return Block{dspine_layer(L, b.dspine_layer, dq.dspine)};
    case FLYX_BLOCK_EAGLE4:
      return Block{keep_feats_offset(m, block_index, eagle4(L, d, b.eagle4, sm, dq.eagle4))};
    case FLYX_BLOCK_KV_SHARED_MTP: {
      const auto& g = b.kv_shared_mtp;
      KvSharedMtpBlock t;
      t.hidden = g.hidden;
      t.target_hidden = g.target_hidden;
      t.vocab = g.vocab;
      t.embed = ref(block_index, g.embed, FLYX_BLOCK_EMBED, "embedding");
      t.head = ref(block_index, g.head, FLYX_BLOCK_HEAD, "head");
      t.target_head = ref(block_index, g.target_head, FLYX_BLOCK_HEAD, "head");
      t.first_layer = g.first_layer;
      t.layers = g.layers;
      if (g.centroids >= 0) {
        const int V = g.vocab;
        expect(g.n_centroids > 0 && V % g.n_centroids == 0 && g.top_k > 0 &&
                   g.top_k <= std::min(g.n_centroids, kWalkMax) &&
                   cluster_pick_room(g.n_centroids, g.top_k, V / g.n_centroids, ops::kMtpCands).end <=
                       std::max(V, kDraftPickFloats),
               "the kv-shared MTP drafter: clusters that do not split its vocabulary, or more than its pick's room");
        t.centroids = L.lin(g.centroids);
        t.n_centroids = g.n_centroids;
        t.top_k = g.top_k;
        t.token_order = m->alloc<int>(size_t(V));
        if (!L.measuring()) {
          const flyx_tensor_view* o = L.t(g.token_order);
          expect(o && (o->dtype == FLYX_DT_I32 || o->dtype == FLYX_DT_I64) && WeightLoader::numel(o) == size_t(V),
                 "the kv-shared MTP drafter: its token order is not one int32 or int64 a token");
          std::vector<int> order(static_cast<size_t>(V));
          for (size_t j = 0; j < order.size(); ++j) {
            int64_t v = 0;
            if (o->dtype == FLYX_DT_I32) v = static_cast<const int32_t*>(o->data)[j];
            else std::memcpy(&v, static_cast<const uint8_t*>(o->data) + 8 * j, 8);
            expect(v >= 0 && v < V,
                   "the kv-shared MTP drafter: its token order names a token outside its vocabulary");
            order[j] = int(v);
          }
          L.copy_to_dst(t.token_order, order.data(), order.size() * sizeof(int));
        }
      }
      t.pre_proj = L.lin_quant(g.pre_proj, dq.mtp);
      t.post_proj = L.lin_quant(g.post_proj, dq.mtp);
      return Block{std::move(t)};
    }
    case FLYX_BLOCK_VISION_STEM:
      return Block{vision_stem(L, b.vision_stem)};
    case FLYX_BLOCK_VIT_ATTN:
      return Block{vit_attn(L, b.vit_attn)};
    case FLYX_BLOCK_VIT_MLP:
      return Block{vit_mlp(L, b.vit_mlp)};
    case FLYX_BLOCK_VISION_MERGE:
      return Block{vision_merge(L, b.vision_merge)};
    default:
      throw std::runtime_error("bind_single_block: unsupported block kind " + std::to_string(b.kind));
  }
}

void bind_dflash2_codebooks(WeightLoader& L, const flyx_model_desc& d, int block_index, DFlashBlock* target) {
  expect(block_index >= 0 && block_index < d.n_blocks && d.blocks[block_index].kind == FLYX_BLOCK_DFLASH2,
         "bind_dflash2_codebooks: not a DFlash2 block");
  const flyx_dflash2_block& b = d.blocks[block_index].dflash2;
  if (b.sel_rank <= 0) return;
  bf16* pred = b.sel_pred >= 0 ? L.mat(b.sel_pred) : nullptr;
  bf16* succ = b.sel_succ >= 0 ? L.mat(b.sel_succ) : nullptr;
  if (target) {
    target->sel_pred = pred;
    target->sel_succ = succ;
  }
}

void queue_dflash2_codebooks_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host) {
  if (!L.reads_file() || block_index < 0 || block_index >= d.n_blocks) return;
  const flyx_block& b = d.blocks[block_index];
  if (b.kind != FLYX_BLOCK_DFLASH2 || b.dflash2.sel_rank <= 0) return;
  if (b.dflash2.sel_pred >= 0) L.tensor_ahead(b.dflash2.sel_pred, to_host);
  if (b.dflash2.sel_succ >= 0) L.tensor_ahead(b.dflash2.sel_succ, to_host);
}

void queue_block_dense_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host,
                             bool skip_selector_codebooks) {
  if (!L.reads_file() || block_index < 0 || block_index >= d.n_blocks) return;
  const flyx_block& b = d.blocks[block_index];
  auto q = [&](int w) {
    if (w >= 0) L.tensor_ahead(w, to_host);
  };
  switch (b.kind) {
    case FLYX_BLOCK_EMBED: q(b.embed.table); break;
    case FLYX_BLOCK_HEAD: q(b.head.w); break;
    case FLYX_BLOCK_PLE: q(b.ple.key); q(b.ple.value); break;
    case FLYX_BLOCK_HC:
      if (b.hc.phase == FLYX_HC_MIX || b.hc.phase == FLYX_HC_COLLAPSE) {
        q(b.hc.down);
        if (b.hc.phase == FLYX_HC_MIX) q(b.hc.inject);
        q(b.hc.up);
      }
      break;
    case FLYX_BLOCK_ATTN: {
      // in the order attention() stacks them; interleaved q and k rows are read from the mapping in their upload's
      // order (pack_rows), none of the core's reads (including rot_dim == 0 global NoPE layers)
      const bool interleaved = b.attn.rope_kind == FLYX_ROPE_INTERLEAVED;
      if (!interleaved) q(b.attn.q);
      if (!interleaved) q(b.attn.k);
      q(b.attn.v);
      if (b.attn.gate == FLYX_GATE_SEPARATE) q(b.attn.gate_w);
      if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) {  // index_k in w_in; index_w apart
        q(b.attn.index_k); q(b.attn.o); q(b.attn.index_q); q(b.attn.index_w);
      } else {
        q(b.attn.o);
        if (b.attn.has_indexer) { q(b.attn.index_q); q(b.attn.index_k); }
      }
      break;
    }
    case FLYX_BLOCK_GDN:
      for (const int w : gdn_in_weights(b.gdn)) q(w);
      q(b.gdn.out);
      break;
    case FLYX_BLOCK_MLP:
      q(b.mlp.gate); q(b.mlp.up); q(b.mlp.down);
      if (b.mlp.has_per_layer) { q(b.mlp.per_layer_gate); q(b.mlp.per_layer_proj); }
      break;
    case FLYX_BLOCK_REL_ATTN:
      q(b.rel_attn.q); q(b.rel_attn.gate); q(b.rel_attn.rel);
      q(b.rel_attn.k); q(b.rel_attn.v); q(b.rel_attn.o);
      break;
    case FLYX_BLOCK_MOE:
      q(b.moe.router);
      if (b.moe.latent > 0) { q(b.moe.latent_down); q(b.moe.latent_up); }
      if (b.moe.has_shared) { q(b.moe.shared_gate); q(b.moe.shared_up); q(b.moe.shared_down); }
      if (b.moe.loop_rank > 0) { q(b.moe.loop_ctrl_down); q(b.moe.loop_ctrl_gain); q(b.moe.loop_ctrl_forget); }
      break;
    case FLYX_BLOCK_MTP: q(b.mtp.fc); break;
    case FLYX_BLOCK_KV_SHARED_MTP:
      q(b.kv_shared_mtp.pre_proj); q(b.kv_shared_mtp.post_proj);
      q(b.kv_shared_mtp.centroids); q(b.kv_shared_mtp.token_order);
      break;
    case FLYX_BLOCK_EAGLE4:
      q(b.eagle4.fc); q(b.eagle4.q); q(b.eagle4.k); q(b.eagle4.v); q(b.eagle4.o);
      q(b.eagle4.gate); q(b.eagle4.up); q(b.eagle4.down);
      q(b.eagle4.cand_down); q(b.eagle4.cand_up); q(b.eagle4.head);
      break;
    case FLYX_BLOCK_DFLASH2:
      q(b.dflash2.fc);
      q(b.dflash2.sel_hid);
      if (!skip_selector_codebooks) {
        q(b.dflash2.sel_pred);
        q(b.dflash2.sel_succ);
      }
      break;
    case FLYX_BLOCK_DFLASH2_LAYER:
      q(b.dflash2_layer.q); q(b.dflash2_layer.k); q(b.dflash2_layer.v); q(b.dflash2_layer.o);
      q(b.dflash2_layer.gate); q(b.dflash2_layer.up); q(b.dflash2_layer.down);
      q(b.dflash2_layer.attn_conv_proj); q(b.dflash2_layer.mlp_conv_proj);
      break;
    case FLYX_BLOCK_DSPINE:
      q(b.dspine.fc); q(b.dspine.codebook); q(b.dspine.gate); q(b.dspine.pred); q(b.dspine.prev);
      break;
    case FLYX_BLOCK_DSPINE_LAYER:
      q(b.dspine_layer.q); q(b.dspine_layer.k); q(b.dspine_layer.v); q(b.dspine_layer.o);
      q(b.dspine_layer.gate); q(b.dspine_layer.up); q(b.dspine_layer.down);
      q(b.dspine_layer.read); q(b.dspine_layer.write);
      break;
    case FLYX_BLOCK_DSPARK: q(b.dspark.markov_w1); q(b.dspark.markov_w2); q(b.dspark.joint_proj); break;
    case FLYX_BLOCK_DSPARK_LAYER:
      q(b.dspark_layer.q); q(b.dspark_layer.k); q(b.dspark_layer.v); q(b.dspark_layer.o);
      q(b.dspark_layer.k_ctx); q(b.dspark_layer.v_ctx);
      q(b.dspark_layer.gate); q(b.dspark_layer.up); q(b.dspark_layer.down);
      break;
    default: break;
  }
}

void collect_block_slab_fixups(Block& blk, const uint8_t* slab_base, size_t slab_bytes,
                               std::vector<PagedFixup>* out_fixups) {
  if (!slab_base || slab_bytes == 0 || !out_fixups) return;
  auto track = [&](auto& ptr) {
    if (!ptr) return;
    const auto* p = reinterpret_cast<const uint8_t*>(ptr);
    if (p < slab_base || p >= slab_base + slab_bytes) return;
    const size_t off = size_t(p - slab_base);
    out_fixups->push_back({off, [field = &ptr](uint8_t* addr) {
      using Pointer = std::remove_reference_t<decltype(*field)>;
      *field = reinterpret_cast<Pointer>(addr);
    }});
  };
  for_each_weight_address(blk, track);
}

namespace {

// `pairs` copies of a projection's experts as a gather buffer holds them: each plane's bytes of them, from a 256-byte
// boundary, and a float a copy (the gains).
size_t projection_copies_bytes(const PagedExpertProjection& p, int pairs) {
  if (p.experts <= 0) return 0;
  const size_t e = size_t(p.experts);
  return checkpoint_align(size_mul(size_t(pairs), p.layout.payload_bytes() / e)) +
         checkpoint_align(size_mul(size_t(pairs), p.layout.scale_bytes() / e)) +
         checkpoint_align(size_mul(size_t(pairs), p.layout.e8_bytes() / e)) + size_t(pairs) * sizeof(float);
}

}  // namespace

size_t paged_gather_bytes(const flyx_bmodel* m, int pairs) {
  if (!m || pairs <= 0) return 0;
  size_t most = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || !moe->described_experts || moe->described_experts->biased) continue;
    const PagedExpertLayer& dl = *moe->described_experts;
    if (dl.separate) {
      const size_t gu_fused = checkpoint_align(projection_copies_bytes(dl.gate_up, pairs)) +
                              projection_copies_bytes(dl.up, pairs);
      most = std::max({most, gu_fused, projection_copies_bytes(dl.down, pairs)});
    } else {
      most = std::max({most, projection_copies_bytes(dl.gate_up, pairs), projection_copies_bytes(dl.down, pairs)});
    }
  }
  return most;
}

bool paged_pass_reads_tables(const flyx_bmodel* m, const MoeBlock& f) {
  // Adapters are a load's (bind's moe_lora): their layer's GEMMs run without the tables (MoeRun).
  if (!m || !f.described_experts || f.lora || !m->opt.kernels.moe_tables) return false;
  const KernelOptions& o = m->opt.kernels;
  const bool biased = f.act.bias || f.down_b;
  // moe_grouped_kernel's choices past the dp4a rounds' (sep_table's where gate and up lie apart).
  const auto reads = [&](const ExpertMat& w, int K) {
    if (w.bf16_rows()) return true;
    if (!w.packed()) return w.q && !biased && K % 64 == 0;
    if (!moe_pass_mmq_weights(w, o)) return false;
    if (w.blk.dtype != FLYX_DT_GGML_MXFP4 || f.gateless()) return !biased;
    return m->need.moe_mxfp4_q8_passes && !f.separate_gate_up && K % 32 == 0;
  };
  return reads(f.gate_up, f.expert_in()) && reads(f.down, f.inter) &&
         (!f.separate_gate_up || reads(f.up, f.expert_in()));
}

bool paged_pass_gather_layer(const flyx_bmodel* m, const MoeBlock& f) {
  if (!m || !m->opt.pass_gather || !paged::has_paged_weights(m) || !paged_pass_reads_tables(m, f)) return false;
  if (f.n_experts <= 0 || f.n_experts > kPassGatherExperts) return false;
  // One gate|up matrix without biases, and not gpt-oss's passes (GroupedMoe::mxfp4), which no gather takes.
  if (f.separate_gate_up || f.act.bias || f.down_b || m->need.moe_mxfp4) return false;
  // GEMMs that take a bank of copies with the bits of all the experts (a bank of bf16 rows runs other kernels).
  if (!moe_pass_mmq_weights(f.gate_up, m->opt.kernels) || !moe_pass_mmq_weights(f.down, m->opt.kernels)) return false;
  // Its down pairs in float32 (moe_pairs16_view).
  const KernelOptions& o = m->opt.kernels;
  return !(o.moe_pairs_f16 && f.latent == 0 && moe_blocks_pairs16(f.down.blk.dtype, f.down.blk.q8, f.inter, o));
}

bool paged_pass_gathers(const flyx_bmodel* m, const MoeBlock& f, int rows, bool sizing) {
  if (rows <= FLYX_MAX_ROWS || !paged_pass_gather_layer(m, f)) return false;
  // A sequence's ring serves every such layer, whatever layout is bound as it is built: a prompt's layout may leave
  // experts off the device that the decode layout keeps, and the planner prices that prompt's passes as copies
  // (FLYX_COLD_CAP_PASS_GATHER, paged_pass_gather_layer too).
  if (sizing) return true;
  // Experts off the device that the GPU reads through the group tables: in place, or (pageable groups) from the stage a
  // pass on the decode layout copies its routed ones into first.
  return !f.paged_groups.empty() && f.paged_group_experts > 0 && f.paged_cold_pass_readable && f.paged_cold_experts > 0;
}

size_t paged_pass_gather_bytes(const flyx_bmodel* m, int rows) {
  if (!m) return 0;
  int experts = 0, top_k = 0;
  size_t half = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || !paged_pass_gathers(m, *moe, rows, /*sizing=*/true)) continue;
    // The ring as a pass lays it out (pass_gather_slots): its groups' planes an expert, which any group's geometry
    // gives (the strides paged_gather_layer reads once the groups are packed).
    const PagedGroupGeometry g = moe->described_experts->group(1);
    const PagedProjectionPlanes gu{0, 0, 0, g.gu.data, g.gu.scales}, dn{0, 0, 0, g.dn.data, g.dn.scales};
    const bool rs = g.offsets.has_rs;
    const size_t per = std::max(g.gu.data + g.gu.scales, g.dn.data + g.dn.scales) + (rs ? sizeof(float) : 0);
    const int slots = int(std::min<size_t>(size_t(moe->n_experts), std::max<size_t>(1, kPassGatherHalfBytes / per)));
    half = std::max({half, pass_gather_half_bytes(gu, rs, slots), pass_gather_half_bytes(dn, rs, slots)});
    experts = std::max(experts, moe->n_experts);
    top_k = std::max(top_k, moe->top_k);
  }
  if (!half) return 0;
  return pass_gather_header_bytes(experts, std::min(rows, kMaxPrefillRows) * top_k) + 2 * half;
}

// The host bytes a position of the target's QSA layers takes (backend.h): K's and V's rows in the store
// qsa_host_store resolves to, and an 8-bit cache's scales, for each KV state a QSA attention block reads.
int qsa_host_bytes_per_position(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t* out_bytes) try {
  if (!desc || !out_bytes) return fail("qsa_host_bytes_per_position: null argument");
  *out_bytes = 0;
  BackendOptions bo{};
  std::string err;
  if (!resolve_options(opts ? opts->options : nullptr, &bo, &err)) return fail("options: " + err);
  if (bo.qsa_host == 0) return 0;
  std::vector<char> qsa_kv(size_t(std::max(0, desc->n_states)), 0);
  // The caches attention() keeps binary16 under --kv fp8: an attention block's window's (its per-head kernel's).
  std::vector<char> window16(size_t(std::max(0, desc->n_states)), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind != FLYX_BLOCK_ATTN || b.attn.kv < 0 || b.attn.kv >= desc->n_states) continue;
    // (a DSA layer's K/V stays on the device: kv_cache_rules.cpp's qsa_shape)
    if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_QSA && b.attn.group_size > 0 &&
        b.attn.token_budget > 0)
      qsa_kv[size_t(b.attn.kv)] = 1;
    if (b.attn.window > 0) window16[size_t(b.attn.kv)] = 1;
  }
  const int32_t kv_fmt = opts ? opts->kv_format : 0;
  if (kv_fmt < 0 || kv_fmt > int32_t(kv_storage::KvFormat::nvfp4))
    return fail("qsa_host_bytes_per_position: unknown kv_format " + std::to_string(kv_fmt));
  const auto req_fmt = static_cast<kv_storage::KvFormat>(kv_fmt);
  uint64_t bytes = 0;
  for (int i = 0; i < desc->n_states; ++i) {
    const flyx_state& state = desc->states[i];
    if (state.kind != FLYX_STATE_KV || state.draft || !qsa_kv[size_t(i)]) continue;
    const kv_storage::KvFormat fmt =
        (req_fmt != kv_storage::KvFormat::binary16 && state.layers == 1 && !window16[size_t(i)])
            ? req_fmt
            : kv_storage::KvFormat::binary16;
    if (fmt == kv_storage::KvFormat::nvfp4 && bo.qsa_host_store != kQsaStoreAuto &&
        bo.qsa_host_store != kQsaStoreExact)
      return fail("qsa_host_store other than auto/exact is not supported with --kv nvfp4 "
                  "(NVFP4 K/V is already 4-bit packed in host memory)");
    const int mode = qsa_store_resolve(bo.qsa_host_store, state.head_dim, fmt);
    const uint64_t k_row = uint64_t(qsa_host_k_row(mode, state.n_kv, state.head_dim, fmt));
    const uint64_t v_row = uint64_t(qsa_host_v_row(mode, state.n_kv, state.head_dim, fmt));
    const uint64_t sc = fmt != kv_storage::KvFormat::binary16 ? 2ull * uint64_t(state.n_kv) * sizeof(float) : 0;
    bytes += uint64_t(std::max(1, state.layers)) * (k_row + v_row + sc);
  }
  *out_bytes = bytes;
  return 0;
} catch (const std::exception& error) {
  return fail_exception(error, "qsa_host_bytes_per_position: ");
}

}  // namespace flyx::cuda
