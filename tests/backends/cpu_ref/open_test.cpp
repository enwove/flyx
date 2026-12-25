// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the float64 reference backend opens and refuses at open of an MLP or attention block, matching the CUDA backend
// (backends/cuda/loader/bind.cpp attention()/mlp(); regions/plan.cpp supported() for the MLP beside an MoE block's
// experts and for an attention block's adapters), so that the reference never runs a file the engine turns away:
// adapters (ABI 43, ABI 143) are allowed on SwiGLU MLPs (with or without a norm after down) and on attention blocks
// (including with a norm after o, separate gate_lora, and interleaved RoPE), while refused on an MLP with another
// activation, an out scale, a per-layer stage, body_only, or beside an MoE block's experts; gate_lora is refused
// without FLYX_GATE_SEPARATE; body_only is refused with a norm after o; and a layer scalar or per-layer stage is
// refused without the norm after down.  Each descriptor is made here: one block in float32, an MLP of 64 over 96 or an
// attention of two query heads and one K/V head of 32 over 64 (its K/V cache a state of its own), an adapter of rank 4
// on each of its linears where asked.  And what it reports of a model of several blocks once open (BesideExpertsModel);
// and NemoChonk's modes and fields: blocks built zeroed of the kinds they extend open (one_block.h ExtendedKinds), and
// each mode is held to its rules: a wide residual of HC READ and WRITE opens, and each rule broken alone is refused in
// backends/common/abi_checks.h's words (one_block.h WideResidual, hc_rule_cases); the gated delta product (one_block.h
// GatedDeltaProduct): what opens, its state's width, and each of its rules broken alone, refused in those words; DSA's,
// each rule in those words (one_block.h dsa_cases); latent_experts.h's (NemoChonk's squared-ReLU MLP and latent
// experts, the bias on the logits, FLYX_ACT_F32), each refused alone in those words; and an MTP layer over an MoE
// without hyper-connections, its experts routed from the layer's side rows or not, each of its rules refused alone in
// those words (one_block.h mtp_cases).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/common/abi_checks.h"
#include "core/exec/engine.h"
#include "tests/common/latent_experts.h"
#include "tests/common/one_block.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::kHead;
using flyx::test::kHidden;
using flyx::test::kInter;
using flyx::test::OneBlock;

// act a flyx_moe_act; adapters: one on gate, up and down; the stages ABI 91 adds, each where asked.
struct MlpModel : OneBlock {
  MlpModel(int act, bool adapters, bool post_norm = false, bool out_scale = false) {
    block.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = block.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = norm();
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.act = act;
    if (adapters) {
      const int in[3] = {kHidden, kHidden, kInter}, out[3] = {kInter, kInter, kHidden};
      for (int j = 0; j < 3; ++j) f.lora[j] = adapter(in[j], out[j]);
    }
    f.has_post_norm = post_norm;
    if (post_norm) f.post_norm = norm();
    f.has_out_scale = out_scale;
    if (out_scale) f.out_scale = tensor(1);
    done();
  }
};

// adapters: one on q, k, v and o; post_norm: a norm after o (Gemma's / Muse Glimmer's); separate_gate / gate_lora /
// interleaved / rot_dim: Muse Glimmer's separate gate weight, gate_lora, and interleaved RoPE (including NoPE rot_dim 0).
struct AttnModel : OneBlock {
  AttnModel(bool adapters, bool post_norm, int gate = FLYX_GATE_NONE, bool with_gate_lora = false,
            int rope_kind = FLYX_ROPE_PLAIN, int rot_dim = kHead, bool body_only = false) {
    block = make_attn();
    flyx_attn_block& a = block.attn;
    a.gate = gate;
    a.rope_kind = rope_kind;
    a.rot_dim = rot_dim;
    a.body_only = body_only;
    if (gate == FLYX_GATE_SEPARATE) {
      a.gate_w = tensor(2 * kHead, kHidden);
    } else if (gate != FLYX_GATE_NONE) {
      a.q = tensor(4 * kHead, kHidden);
      a.lora_gate = gate;
    }
    if (adapters) {
      const int q_out = (gate == FLYX_GATE_AFTER_Q || gate == FLYX_GATE_PER_HEAD) ? 4 * kHead : 2 * kHead;
      const int in[4] = {kHidden, kHidden, kHidden, 2 * kHead}, out[4] = {q_out, kHead, kHead, kHidden};
      for (int j = 0; j < 4; ++j) a.lora[j] = adapter(in[j], out[j]);
    }
    if (with_gate_lora) a.gate_lora = adapter(kHidden, 2 * kHead);
    a.has_post_norm = post_norm;
    if (post_norm) a.post_norm = norm();
    states.push_back(kv_state());
    done();
  }
};

// A target layer whose MoE block runs an MLP beside its experts (attention, that MLP, the experts), one that reads
// the first's K/V (attention, an MLP), and a kv-shared MTP drafter of one layer on that K/V: what the reference reports
// of its cold experts once open.  Opened, never run: an expert stack is a matrix here.
struct BesideExpertsModel : OneBlock {
  static constexpr int kVocab = 16, kExperts = 4;
  enum {
    kEmbed, kAttn, kMlp, kMoe, kReaderAttn, kReaderMlp, kTargetHead, kDraftAttn, kDraftMlp, kDraftHead, kDrafter,
    kBlocks
  };
  std::vector<flyx_block> blocks;

  flyx_block attention(bool shared) {  // shared: q only, reading the first's K/V; else v is k's projection (no v)
    flyx_block b = make_attn(/*own_k=*/!shared, /*own_v=*/false);
    b.attn.v_from_k = !shared;
    b.attn.kv_shared = shared;
    b.attn.has_post_norm = 1;
    b.attn.post_norm = norm();
    return b;
  }
  flyx_block mlp() {  // normed after down, as the MLP beside experts and a drafter's layer have it
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = b.mlp;
    f.hidden = kHidden;
    f.inter = kInter;
    f.norm = norm();
    f.gate = tensor(kInter, kHidden);
    f.up = tensor(kInter, kHidden);
    f.down = tensor(kHidden, kInter);
    f.act = FLYX_MOE_GELU_TANH;
    f.has_post_norm = 1;
    f.post_norm = norm();
    return b;
  }
  flyx_block head() {
    flyx_block b{};
    b.kind = FLYX_BLOCK_HEAD;
    b.head.hidden = kHidden;
    b.head.vocab = kVocab;
    b.head.norm = norm();
    b.head.w = tensor(kVocab, kHidden);
    return b;
  }
  explicit BesideExpertsModel(bool adapt_beside = false) {
    blocks.resize(kBlocks);
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kAttn] = attention(false);
    blocks[kMlp] = mlp();
    if (adapt_beside) {
      auto& bf = blocks[kMlp].mlp;
      bf.act = FLYX_MOE_SWIGLU;
      const int in[3] = {kHidden, kHidden, kInter}, out[3] = {kInter, kInter, kHidden};
      for (int j = 0; j < 3; ++j) bf.lora[j] = adapter(in[j], out[j]);
    }
    blocks[kMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = blocks[kMoe].moe;  // what open reads of it
    e.hidden = kHidden;
    e.inter = kInter;
    e.n_experts = kExperts;
    e.top_k = 2;
    e.norm = norm();
    e.router = tensor(kExperts, kHidden);
    e.gate_up = tensor(kExperts * 2 * kInter, kHidden);
    e.down = tensor(kExperts * kHidden, kInter);
    e.has_mlp = 1;
    e.mlp = kMlp;
    blocks[kReaderAttn] = attention(true);
    blocks[kReaderMlp] = mlp();
    blocks[kTargetHead] = head();
    blocks[kDraftAttn] = attention(true);
    blocks[kDraftMlp] = mlp();
    blocks[kDraftHead] = head();
    blocks[kDrafter].kind = FLYX_BLOCK_KV_SHARED_MTP;
    flyx_kv_shared_mtp_block& g = blocks[kDrafter].kv_shared_mtp;
    g.hidden = g.target_hidden = kHidden;
    g.vocab = kVocab;
    g.embed = kEmbed;
    g.pre_proj = tensor(kHidden, 2 * kHidden);
    g.post_proj = tensor(kHidden, kHidden);
    g.first_layer = kDraftAttn;
    g.layers = 1;
    g.head = kDraftHead;
    g.target_head = kTargetHead;
    g.centroids = g.token_order = -1;
    g.ring = 1;
    flyx_state kv{}, ring{};
    kv.kind = FLYX_STATE_KV;
    kv.layers = 1;
    kv.n_kv = 1;
    kv.head_dim = kHead;
    ring.kind = FLYX_STATE_RING;
    ring.width = kHidden;
    states = {kv, ring};
    done();
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }
};

template <class Model>
struct Case {
  const char* what;
  Model model;
  std::string because;  // empty: it opens
};

}  // namespace

int main() {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err)) return std::fprintf(stderr, "cpu_ref: %s\n", err.c_str()), 1;
  // The reason it refuses the model, empty where it opens it.
  auto refusal = [&](const OneBlock& m) {
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&m.desc, &opts, &bm) != 0) return std::string(api->last_error());
    api->close(bm);
    return std::string();
  };
  auto run = [&](const auto& cases) {
    for (const auto& c : cases) {
      const std::string why = refusal(c.model);
      if (c.because.empty())
        check(why.empty(), std::string(c.what) + ": opens" + (why.empty() ? "" : " (refused: " + why + ")"));
      else
        check(why.find(c.because) != std::string::npos, std::string(c.what) + ": refused (" + why + ")");
    }
  };
  // one_block.h's RuleCases: each description changed and opened, refused in exactly the case's words, or opened.
  auto expect_refusals = [&](const auto& cases) {
    for (const auto& c : cases) {
      typename std::decay_t<decltype(c)>::Model model;
      c.set(model);
      const std::string got = refusal(model);
      check(got == c.refusal, std::string(c.what) + (got.empty() ? ": opens" : ": refused (" + got + ")"));
    }
  };
  const std::string adapters =
      "adapters on an MLP block of another activation, an out scale, a per-layer stage or a body";
  const Case<MlpModel> mlps[] = {
      {"a SwiGLU MLP with adapters (Qwen's, Llama's)", MlpModel(FLYX_MOE_SWIGLU, true), ""},
      {"Gemma's MLP (GELU, normed after down, a layer scalar) without adapters",
       MlpModel(FLYX_MOE_GELU_TANH, false, true, true), ""},
      {"a GELU MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true), adapters},
      {"a SwiGLU MLP normed after down with adapters (Muse Glimmer's)", MlpModel(FLYX_MOE_SWIGLU, true, true), ""},
      {"a SwiGLU MLP normed after down with an out scale and adapters", MlpModel(FLYX_MOE_SWIGLU, true, true, true),
       adapters},
      {"Gemma's MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true, true, true), adapters},
      {"a layer scalar without the norm after down", MlpModel(FLYX_MOE_GELU_TANH, false, false, true),
       "an MLP block's layer scalar or per-layer stage without its norm after down"},
  };
  run(mlps);
  const Case<AttnModel> attns[] = {
      {"an attention block with adapters (Qwen's, Llama's)", AttnModel(true, false), ""},
      {"an attention block normed after o (Gemma's) without adapters", AttnModel(false, true), ""},
      {"an attention block normed after o with adapters (Muse Glimmer's)", AttnModel(true, true), ""},
      {"an attention body (body_only) normed after o", AttnModel(false, true, FLYX_GATE_NONE, false, FLYX_ROPE_PLAIN, kHead, true),
       "an attention body (body_only) with a norm after o"},
      {"separate gate + gate_lora + interleaved RoPE (sliding)",
       AttnModel(true, true, FLYX_GATE_SEPARATE, true, FLYX_ROPE_INTERLEAVED, kHead), ""},
      {"separate gate + gate_lora-only + interleaved RoPE (global NoPE rot_dim=0)",
       AttnModel(false, true, FLYX_GATE_SEPARATE, true, FLYX_ROPE_INTERLEAVED, 0), ""},
      {"gate_lora on ungated attention", AttnModel(false, false, FLYX_GATE_NONE, true),
       "gate_lora requires FLYX_GATE_SEPARATE"},
      {"gate_lora on fused-gate attention", AttnModel(false, false, FLYX_GATE_AFTER_Q, true),
       "gate_lora requires FLYX_GATE_SEPARATE"},
  };
  run(attns);
  {  // BesideExpertsModel with adapters on its beside-MLP: refused (MoE beside-MLP runs without adapters).
    const BesideExpertsModel adapted_beside(/*adapt_beside=*/true);
    const std::string why = refusal(adapted_beside);
    check(why.find("MLP beside its experts") != std::string::npos,
          "an MoE block's beside-MLP with adapters: refused (" + why + ")");
  }
  {  // Per-linear variable ranks and scales within one block (Design A): accepted when finite and non-negative,
     // refused on negative rank or non-finite scale (including separate gate_lora and interleaved RoPE).
    struct MixedLoraAttn : OneBlock {
      MixedLoraAttn(int r_q, float s_q, int r_v, float s_v, int r_o, float s_o) {
        block = make_attn();
        auto& a = block.attn;
        auto mk = [&](int in, int out, int r, float s) -> flyx_lora {
          if (r <= 0) return {-1, -1, r, s, -1, -1, 0, 0};
          return {tensor(r, in), tensor(out, r), r, s, -1, -1, 0, 0};
        };
        a.lora[FLYX_LIN_Q] = mk(kHidden, 2 * kHead, r_q, s_q);
        a.lora[FLYX_LIN_K] = {-1, -1, 0, 0.f, -1, -1, 0, 0};
        a.lora[FLYX_LIN_V] = mk(kHidden, kHead, r_v, s_v);
        a.lora[FLYX_LIN_O] = mk(2 * kHead, kHidden, r_o, s_o);
        states.push_back(kv_state());
        done();
      }
    };
    struct MixedLoraSepGateAttn : OneBlock {
      MixedLoraSepGateAttn(int r_q, float s_q, int r_g, float s_g, int r_k, float s_k, int r_v, float s_v, int r_o,
                           float s_o) {
        block = make_attn();
        auto& a = block.attn;
        a.gate = FLYX_GATE_SEPARATE;
        a.gate_w = tensor(2 * kHead, kHidden);
        a.rope_kind = FLYX_ROPE_INTERLEAVED;
        a.rot_dim = kHead;
        a.has_post_norm = 1;
        a.post_norm = norm();
        auto mk = [&](int in, int out, int r, float s) -> flyx_lora {
          if (r <= 0) return {-1, -1, r, s, -1, -1, 0, 0};
          return {tensor(r, in), tensor(out, r), r, s, -1, -1, 0, 0};
        };
        a.lora[FLYX_LIN_Q] = mk(kHidden, 2 * kHead, r_q, s_q);
        a.gate_lora = mk(kHidden, 2 * kHead, r_g, s_g);
        a.lora[FLYX_LIN_K] = mk(kHidden, kHead, r_k, s_k);
        a.lora[FLYX_LIN_V] = mk(kHidden, kHead, r_v, s_v);
        a.lora[FLYX_LIN_O] = mk(2 * kHead, kHidden, r_o, s_o);
        states.push_back(kv_state());
        done();
      }
    };
    struct MixedLoraMlp : OneBlock {
      MixedLoraMlp(int r_g, float s_g, int r_u, float s_u, int r_d, float s_d) {
        block.kind = FLYX_BLOCK_MLP;
        auto& f = block.mlp;
        f.hidden = kHidden;
        f.inter = kInter;
        f.norm = norm();
        f.gate = tensor(kInter, kHidden);
        f.up = tensor(kInter, kHidden);
        f.down = tensor(kHidden, kInter);
        f.act = FLYX_MOE_SWIGLU;
        auto mk = [&](int in, int out, int r, float s) -> flyx_lora {
          if (r <= 0) return {-1, -1, r, s, -1, -1, 0, 0};
          return {tensor(r, in), tensor(out, r), r, s, -1, -1, 0, 0};
        };
        f.lora[0] = mk(kHidden, kInter, r_g, s_g);
        f.lora[1] = mk(kHidden, kInter, r_u, s_u);
        f.lora[2] = mk(kInter, kHidden, r_d, s_d);
        done();
      }
    };
    const MixedLoraAttn ok_attn(3, 2.0f, 8, 0.5f, 5, 1.5f);
    check(refusal(ok_attn).empty(), "cpu_ref opens attention block with mixed per-linear ranks and scales");
    const MixedLoraSepGateAttn ok_sep(3, 2.0f, 5, 1.5f, 0, 0.f, 8, 0.5f, 6, 1.25f);
    check(refusal(ok_sep).empty(),
          "cpu_ref opens separate-gate interleaved-RoPE attention with mixed per-linear ranks/scales and gate_lora");
    const MixedLoraSepGateAttn ok_sep_k_only(0, 0.f, 4, 2.0f, 7, 1.0f, 0, 0.f, 0, 0.f);
    check(refusal(ok_sep_k_only).empty(),
          "cpu_ref opens separate-gate interleaved-RoPE attention with rank-0 q, non-zero k and gate_lora");
    const MixedLoraMlp ok_mlp(0, 0.f, 6, 1.25f, 16, 0.75f);
    check(refusal(ok_mlp).empty(), "cpu_ref opens MLP block with rank-0 gate and mixed up/down ranks and scales");
    const MixedLoraAttn neg_rank(-1, 1.0f, 4, 1.0f, 0, 0.f);
    check(refusal(neg_rank).find("negative rank") != std::string::npos,
          "cpu_ref refuses negative rank: " + refusal(neg_rank));
    const MixedLoraAttn nan_scale(4, std::numeric_limits<float>::quiet_NaN(), 8, 1.0f, 0, 0.f);
    check(refusal(nan_scale).find("not finite") != std::string::npos,
          "cpu_ref refuses NaN adapter scale: " + refusal(nan_scale));
    const MixedLoraMlp inf_scale(4, 1.0f, 0, 0.f, 8, std::numeric_limits<float>::infinity());
    check(refusal(inf_scale).find("not finite") != std::string::npos,
          "cpu_ref refuses infinite adapter scale: " + refusal(inf_scale));
  }
  {  // Packed 4-bit + 8-bit anchor LoRA (ABI 146) open validation and refusals.
    struct PackedLoraAttn : OneBlock {
      std::deque<std::vector<uint8_t>> pbufs;
      std::vector<std::pair<size_t, size_t>> packed_views;
      int packed_tensor(int rows, int cols, int32_t dt, int64_t override_bytes = -1) {
        const size_t nbytes = override_bytes >= 0
                                  ? size_t(override_bytes)
                                  : size_t(rows) * size_t(flyx_lora_packed_row_bytes(dt, cols));
        const size_t pb_idx = pbufs.size();
        pbufs.emplace_back(nbytes, 0);
        data.emplace_back();
        flyx_tensor_view v{};
        v.name = "packed";
        v.data = pbufs.back().data();
        v.nbytes = nbytes;
        v.dtype = dt;
        v.ndim = 2;
        v.shape[0] = rows;
        v.shape[1] = cols;
        const size_t v_idx = views.size();
        views.push_back(v);
        packed_views.emplace_back(v_idx, pb_idx);
        return int(v_idx);
      }
      flyx_lora mk_p(int in, int out, int r4, int r8, float s = 1.0f) {
        if (r4 == 0 && r8 == 0) return {-1, -1, 0, 0.f, -1, -1, 0, 0};
        if (r4 == 0)
          return {packed_tensor(r8, in, FLYX_DT_LORA_Q8_64), packed_tensor(r8, out, FLYX_DT_LORA_Q8_64), r8, s, -1, -1,
                  0, 0};
        const int a4 = packed_tensor(r4, in, FLYX_DT_LORA_Q4_64);
        const int b4 = packed_tensor(r4, out, FLYX_DT_LORA_Q4_64);
        if (r8 == 0) return {a4, b4, r4, s, -1, -1, 0, 0};
        return {a4, b4, r4, s, packed_tensor(r8, in, FLYX_DT_LORA_Q8_64), packed_tensor(r8, out, FLYX_DT_LORA_Q8_64),
                r8, 0};
      }
      explicit PackedLoraAttn(int mode) {
        block = make_attn();
        auto& a = block.attn;
        if (mode == 0) {  // valid: mixed q(3+1), skipped k, 8-bit-only v(0+2), 4-bit-only o(5+0)
          a.lora[FLYX_LIN_Q] = mk_p(kHidden, 2 * kHead, 3, 1, 1.5f);
          a.lora[FLYX_LIN_K] = {-1, -1, 0, 0.f, -1, -1, 0, 0};
          a.lora[FLYX_LIN_V] = mk_p(kHidden, kHead, 0, 2, 0.5f);
          a.lora[FLYX_LIN_O] = mk_p(2 * kHead, kHidden, 5, 0, 1.0f);
        } else if (mode == 1) {  // mixed dense + packed in one block -> refused
          a.lora[FLYX_LIN_Q] = mk_p(kHidden, 2 * kHead, 3, 0, 1.0f);
          a.lora[FLYX_LIN_V] = adapter(kHidden, kHead);
        } else if (mode == 2) {  // rank == 0 && rank8 > 0 -> refused
          a.lora[FLYX_LIN_Q] = {-1, -1, 0, 1.0f, packed_tensor(1, kHidden, FLYX_DT_LORA_Q8_64),
                                packed_tensor(1, 2 * kHead, FLYX_DT_LORA_Q8_64), 1, 0};
        } else if (mode == 3) {  // wrong packed B shape ([out, r] instead of transposed [r, out]) -> refused
          a.lora[FLYX_LIN_Q] = {packed_tensor(3, kHidden, FLYX_DT_LORA_Q4_64),
                                packed_tensor(2 * kHead, 3, FLYX_DT_LORA_Q4_64), 3, 1.0f, -1, -1, 0, 0};
        } else if (mode == 4) {  // rank8 > 0 on 8-bit-only primary -> refused
          a.lora[FLYX_LIN_Q] = {packed_tensor(2, kHidden, FLYX_DT_LORA_Q8_64),
                                packed_tensor(2, 2 * kHead, FLYX_DT_LORA_Q8_64), 2, 1.0f,
                                packed_tensor(1, kHidden, FLYX_DT_LORA_Q8_64),
                                packed_tensor(1, 2 * kHead, FLYX_DT_LORA_Q8_64), 1, 0};
        } else if (mode == 5) {  // wrong byte size -> refused
          a.lora[FLYX_LIN_Q] = {packed_tensor(3, kHidden, FLYX_DT_LORA_Q4_64, 16),
                                packed_tensor(3, 2 * kHead, FLYX_DT_LORA_Q4_64), 3, 1.0f, -1, -1, 0, 0};
        }
        states.push_back(kv_state());
        done();
        for (const auto& pv : packed_views) {
          views[pv.first].data = pbufs[pv.second].data();
          views[pv.first].nbytes = pbufs[pv.second].size();
        }
      }
    };
    const std::string why0 = refusal(PackedLoraAttn(0));
    check(why0.empty(),
          "cpu_ref opens packed LoRA attention (mixed 4+8, 8-bit-only, 4-bit-only, unpadded ranks)" +
              (why0.empty() ? std::string() : ": " + why0));
    const std::string why1 = refusal(PackedLoraAttn(1));
    check(why1.find("cannot mix dense and packed") != std::string::npos,
          "cpu_ref refuses mixing dense and packed LoRA in one block: " + why1);
    const std::string why2 = refusal(PackedLoraAttn(2));
    check(why2.find("8-bit-only directions") != std::string::npos,
          "cpu_ref refuses packed LoRA with rank=0 and rank8>0: " + why2);
    const std::string why3 = refusal(PackedLoraAttn(3));
    check(why3.find("shape does not match") != std::string::npos,
          "cpu_ref refuses packed LoRA with non-transposed B shape: " + why3);
    const std::string why4 = refusal(PackedLoraAttn(4));
    check(why4.find("rank8 anchor requires 4-bit primary") != std::string::npos,
          "cpu_ref refuses packed LoRA with rank8>0 on Q8_64 primary: " + why4);
    const std::string why5 = refusal(PackedLoraAttn(5));
    check(why5.find("invalid packed LoRA shape or byte size") != std::string::npos,
          "cpu_ref refuses packed LoRA with wrong byte size: " + why5);
  }
  {
    const BesideExpertsModel model;
    const std::string what = "a layer with an MLP beside its experts, one on its K/V and a kv-shared MTP drafter";
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    if (api->open(&model.desc, &opts, &bm) != 0) {
      check(false, what + ": opens (refused: " + api->last_error() + ")");
    } else {
      // ABI 112: no layer of the reference splits its experts between devices: it reports none, and refuses a plan
      // that hands the CPU cold experts while still taking the same plan without that.
      uint32_t caps[4] = {7u, 7u, 7u, 7u}, n_layers = 9u;
      check(api->cold_layer_caps && api->cold_layer_caps(bm, caps, 4, &n_layers) == 0 && n_layers == 0 &&
                caps[0] == 0 && caps[1] == 0 && caps[2] == 0 && caps[3] == 0,
            what + ": cold_layer_caps reports no layer with cold experts");
      flyx_res_object experts{};
      experts.kind = FLYX_RES_OBJ_EXPERT_GROUP;
      experts.owner_kind = FLYX_RES_OWNER_LAYER;
      experts.keep = FLYX_RES_KEEP_HOST_READ;
      experts.compute_target = FLYX_RES_COMPUTE_CPU;
      experts.name = "L0.experts";
      experts.bytes = experts.max_bytes = 4096;
      flyx_res_pass_plan plan{};
      plan.struct_size = uint32_t(sizeof(plan));
      plan.objects = &experts;
      plan.n_objects = 1;
      check(api->enter_decode(bm, &plan) != 0 &&
                std::string(api->last_error()).find("CPU cold experts") != std::string::npos,
            what + ": a plan handing the CPU cold experts is refused");
      experts.compute_target = FLYX_RES_COMPUTE_GPU_HOST_READ;
      check(api->enter_decode(bm, &plan) == 0, what + ": the same plan on the GPU's path is taken");
      api->close(bm);
    }
  }
  // NemoChonk's modes and fields: blocks built zeroed of each kind they extend open; each mode and field is held to
  // its rules (below).
  {
    using flyx::test::ExtendedKinds;
    const ExtendedKinds zeroed;
    const std::string why = refusal(zeroed);
    check(why.empty(), "zeroed HC, GDN, attention, MLP, MoE and MTP blocks: open" +
                           (why.empty() ? std::string() : " (refused: " + why + ")"));
    // Two modes' rules broken together: refused for the first in the reference's order, the weights' (FLYX_ACT_F32's)
    // before the blocks', the blocks' in block order with DSA's among them, as the CUDA backend's rules refuse them
    // (one_block.h rule_order_cases, which tests/backends/cuda/loader_test.cpp runs too).
    expect_refusals(flyx::test::rule_order_cases());
    // NemoChonk's FFN blocks open; each of their rules, broken alone, is refused in its words.
    expect_refusals(flyx::test::latent_experts_cases());
    // DSA (the reference runs it): NemoChonk's attention opens, and each rule broken alone is refused by name.
    expect_refusals(flyx::test::dsa_cases());
    // QSA reads none of DSA's fields: an index_key_bits of 8, no head weights and no LayerNorms beside it open.
    flyx::test::DsaModel qsa;
    qsa.attn().index_mode = FLYX_INDEX_QSA;
    qsa.attn().index_key_bits = 8;
    qsa.attn().index_w = -1;
    qsa.attn().index_q_in = qsa.attn().index_k_out = flyx_vnorm{};
    const std::string qsa_why = refusal(qsa);
    check(qsa_why.empty(), "QSA beside DSA's fields, unread: opens" +
                               (qsa_why.empty() ? std::string() : " (refused: " + qsa_why + ")"));
    // An MTP layer over an MoE without hyper-connections (abi_checks.h mtp_rule), its experts routed from its own norm's
    // rows or from the layer's side rows (has_side), opens; each rule broken alone is refused in
    // backends/common/abi_checks.h's words.
    expect_refusals(flyx::test::mtp_cases());
  }
  // HC READ and WRITE (flyx_hc_block), which the reference runs: the wide residual opens, and each rule broken alone
  // is refused in backends/common/abi_checks.h's words (one_block.h hc_rule_cases).
  {
    using flyx::test::WideResidual;
    const WideResidual wide;
    const std::string why = refusal(wide);
    check(why.empty(), "a wide residual of HC READ and WRITE (float32 and bf16 retentions): opens" +
                           (why.empty() ? std::string() : " (refused: " + why + ")"));
    expect_refusals(flyx::test::hc_rule_cases());
  }
  // The gated delta product, which the reference runs: two blocks of 3 updates (q, k and v apart, the decay
  // floor, the gate before a norm per value head) open, as do 1 and 0 updates with those fields; its states' windows
  // are nk dk + u (nk dk + nv dv) wide (flyx_gdn_state_channels); each rule broken alone is refused in
  // backends/common/abi_checks.h's words, as the CUDA backend refuses it.
  {
    using flyx::test::GatedDeltaProduct;
    for (const int updates : {3, 1, 0}) {
      const GatedDeltaProduct model(updates);
      const std::string why = refusal(model);
      check(why.empty(), "two gated delta product blocks (updates " + std::to_string(updates) +
                             "), q, k and v apart, a floor, the gate first, a norm per head: open" +
                             (why.empty() ? "" : " (refused: " + why + ")"));
    }
    {
      GatedDeltaProduct shared;  // one state, one floor
      shared.blocks[1].gdn.state = 0;
      const std::string why = refusal(shared);
      check(why.empty(), "two gated delta product blocks on one state with one floor: open" +
                             (why.empty() ? std::string() : " (refused: " + why + ")"));
    }
    // A session's host bytes: the two states' FLYX_ROUND_SLOTS slots, each a window of conv - 1 rows of the channels
    auto host_bytes = [&](const GatedDeltaProduct& m) -> uint64_t {
      flyx_open_options opts{};
      flyx_bmodel* bm = nullptr;
      if (api->open(&m.desc, &opts, &bm) != 0) return 0;
      flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      const bool ok = api->seq_size(bm, &layout, &size) == 0;
      api->close(bm);
      return ok ? size.host : 0;
    };
    constexpr int K = GatedDeltaProduct::kHeads * GatedDeltaProduct::kDk;
    constexpr int V = GatedDeltaProduct::kHeads * GatedDeltaProduct::kDv;
    const uint64_t one = host_bytes(GatedDeltaProduct(1)), three = host_bytes(GatedDeltaProduct(3));
    const uint64_t wider = uint64_t(2) * FLYX_ROUND_SLOTS * (GatedDeltaProduct::kConv - 1) * (2 * (K + V)) *
                           sizeof(double);  // 3 updates' channels K + 3 (K + V), one's 2 K + V
    check(one > 0 && three == one + wider, "a session of 3 updates holds windows of nk dk + 3 (nk dk + nv dv) "
                                           "channels: " + std::to_string(three - one) + " bytes more than one "
                                           "update's (" + std::to_string(wider) + ")");
    expect_refusals(flyx::test::gdp_rule_cases());
  }
  return flyx::test::finish("cpu_ref_open_test");
}
