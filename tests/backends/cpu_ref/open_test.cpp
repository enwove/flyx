// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the float64 reference backend refuses at open of an MLP or attention block, as the CUDA backend refuses it
// (backends/cuda/loader/bind.cpp mlp(); regions/plan.cpp supported() for the MLP beside an MoE block's experts and
// for an attention block's adapters), so that the reference never runs a file the engine turns away: adapters (ABI
// 43) on any MLP but a plain one (SwiGLU added as it is) and on an attention block with a norm after o, and a layer
// scalar or a per-layer stage without the norm after down.  Each descriptor is made here: one block in float32, an
// MLP of 64 over 96 or an attention of two query heads and one K/V head of 32 over 64 (its K/V cache a state of its
// own), an adapter of rank 4 on each of its linears where asked.  And what it reports of a model of several blocks
// once open (BesideExpertsModel); and backend ABI 142's modes and fields, each one the reference does not run yet
// refused as not implemented, beside blocks built zeroed of the kinds it extends, which open as before (one_block.h
// ExtendedKinds); the ones it runs held to their rules instead: a wide residual of HC READ and WRITE opens, and each
// rule broken alone is refused in core/interfaces/abi_checks.h's words (one_block.h WideResidual, hc_rule_cases);
// the gated delta product (one_block.h GatedDeltaProduct): what opens, its state's width, and each of its rules
// broken alone, refused in those words; DSA's, each rule in those words (one_block.h dsa_cases);
// latent_experts.h's (NemoChonk's squared-ReLU MLP and latent experts, the bias on the logits, FLYX_ACT_F32), each
// refused alone in those words; and an MTP layer over an MoE without hyper-connections, its experts routed from the
// layer's side rows or not, each of its rules refused alone in those words.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/interfaces/abi_checks.h"
#include "tests/backends/cpu_ref/latent_experts.h"
#include "tests/backends/cpu_ref/one_block.h"
#include "tests/common/check.h"

namespace {

namespace checks = flyx::interfaces::abi_checks;

// What the reference runs of ABI 142's modes (backends/cpu_ref/cpu_ref.cpp kImplemented): its gate refuses the rest.
constexpr checks::Implemented kReferenceRuns{
    .hc_read_write = true, .gated_delta_product = true, .dsa = true, .act_f32 = true, .router_bias_on_logits = true,
    .relu2 = true, .latent_moe = true, .mtp_moe_side = true};

using flyx::test::check;
using flyx::test::cpu_ref::kHead;
using flyx::test::cpu_ref::kHidden;
using flyx::test::cpu_ref::kInter;
using flyx::test::cpu_ref::OneBlock;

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

// adapters: one on q, k, v and o; post_norm: a norm after o (Gemma's).
struct AttnModel : OneBlock {
  AttnModel(bool adapters, bool post_norm) {
    block = make_attn();
    flyx_attn_block& a = block.attn;
    if (adapters) {
      const int in[4] = {kHidden, kHidden, kHidden, 2 * kHead}, out[4] = {2 * kHead, kHead, kHead, kHidden};
      for (int j = 0; j < 4; ++j) a.lora[j] = adapter(in[j], out[j]);
    }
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
  BesideExpertsModel() {
    blocks.resize(kBlocks);
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = tensor(kVocab, kHidden);
    blocks[kAttn] = attention(false);
    blocks[kMlp] = mlp();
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
  const std::string adapters = "adapters on an MLP block of another activation, a post-norm or an out scale";
  const Case<MlpModel> mlps[] = {
      {"a SwiGLU MLP with adapters (Qwen's, Llama's)", MlpModel(FLYX_MOE_SWIGLU, true), ""},
      {"Gemma's MLP (GELU, normed after down, a layer scalar) without adapters",
       MlpModel(FLYX_MOE_GELU_TANH, false, true, true), ""},
      {"a GELU MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true), adapters},
      {"a SwiGLU MLP normed after down with adapters (as the MLP beside an MoE block's experts)",
       MlpModel(FLYX_MOE_SWIGLU, true, true), adapters},
      {"Gemma's MLP with adapters", MlpModel(FLYX_MOE_GELU_TANH, true, true, true), adapters},
      {"a layer scalar without the norm after down", MlpModel(FLYX_MOE_GELU_TANH, false, false, true),
       "an MLP block's layer scalar or per-layer stage without its norm after down"},
  };
  run(mlps);
  const Case<AttnModel> attns[] = {
      {"an attention block with adapters (Qwen's, Llama's)", AttnModel(true, false), ""},
      {"an attention block normed after o (Gemma's) without adapters", AttnModel(false, true), ""},
      {"an attention block normed after o with adapters", AttnModel(true, true),
       "adapters on an attention block with a norm after o"},
  };
  run(attns);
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
  // Backend ABI 142: blocks built zeroed of each kind it extends open as before; each of its modes and fields, set
  // alone, is refused in core/interfaces/abi_checks.h's words where the reference does not run it yet, and held to
  // its rules where it does (below), never refused as not implemented.
  {
    namespace rules = flyx::interfaces::abi_checks;
    using flyx::test::cpu_ref::ExtendedKinds;
    const ExtendedKinds zeroed;
    const std::string why = refusal(zeroed);
    check(why.empty(), "zeroed HC, GDN, attention, MLP, MoE and MTP blocks: open" +
                           (why.empty() ? std::string() : " (refused: " + why + ")"));
    for (const flyx::test::cpu_ref::Abi140Case& c : flyx::test::cpu_ref::abi142_cases()) {
      ExtendedKinds model;
      c.set(model);
      const std::string got = refusal(model);
      if (!checks::unimplemented(model.desc, kReferenceRuns).empty())
        check(got == c.refusal, std::string(c.what) + ": refused as not implemented (" + got + ")");
      else
        check(got.find(checks::kNotImplemented) == std::string::npos,
              std::string(c.what) + ": run, so not refused as not implemented (" + got + ")");
    }
    // Two modes' rules broken together: refused for the first in the reference's order, the weights' (FLYX_ACT_F32's)
    // before the blocks', the blocks' in block order with DSA's among them, as the CUDA backend's gate refuses them
    // (tests/backends/cuda/loader_test.cpp abi142_modes_refused).
    {
      using M = ExtendedKinds;
      struct Order {
        const char* what;
        void (*set)(M&);
        std::string refusal;
      };
      static constexpr auto dsa = [](M& m, int block) { m.blocks[size_t(block)].attn.index_mode = FLYX_INDEX_DSA; };
      const std::vector<Order> orders = {
          {"DSA without its indexer beside FLYX_ACT_F32 on an F16 weight",
           [](M& m) {
             dsa(m, M::kAttn);
             const int router = m.blocks[M::kMoe].moe.router;
             m.views[size_t(router)].dtype = FLYX_DT_F16;
             m.weights[size_t(router)].activations = FLYX_ACT_F32;
           },
           rules::weight_refusal(M().blocks[M::kMoe].moe.router, rules::kActF32Dtype)},
          {"DSA without its indexer before squared-ReLU experts of a limit below 0",
           [](M& m) {
             dsa(m, M::kAttn);
             flyx_moe_block& e = m.blocks[M::kMoe].moe;
             e.act = FLYX_MOE_RELU2, e.act_limit = -16.f;
           },
           rules::block_refusal(FLYX_BLOCK_ATTN, M::kAttn, rules::kDsaIndexer)},
          {"the MTP layer's DSA without its indexer after a squared-ReLU MLP of a limit below 0",
           [](M& m) {
             dsa(m, M::kMtpAttn);
             flyx_mlp_block& f = m.blocks[M::kMlp].mlp;
             f.act = FLYX_MOE_RELU2, f.act_limit = -16.f, f.gate = -1;
           },
           rules::block_refusal(FLYX_BLOCK_MLP, M::kMlp, rules::kRelu2Limit)},
      };
      for (const Order& c : orders) {
        M model;
        c.set(model);
        const std::string got = refusal(model);
        check(got == c.refusal, std::string(c.what) + ": refused for the first rule broken (" + got + ")");
      }
    }
    // NemoChonk's FFN blocks open; each of their rules, broken alone, is refused in its words.
    for (const flyx::test::cpu_ref::LatentExpertsCase& c : flyx::test::cpu_ref::latent_experts_cases()) {
      flyx::test::cpu_ref::LatentExperts model;
      c.set(model);
      const std::string got = refusal(model);
      if (c.refusal.empty())
        check(got.empty(), std::string(c.what) + ": opens" + (got.empty() ? "" : " (refused: " + got + ")"));
      else
        check(got == c.refusal, std::string(c.what) + ": refused (" + got + ")");
    }
    // DSA (the reference runs it): NemoChonk's attention opens, and each rule broken alone is refused by name.
    using flyx::test::cpu_ref::DsaModel;
    for (const flyx::test::cpu_ref::DsaCase& c : flyx::test::cpu_ref::dsa_cases()) {
      DsaModel model;
      c.set(model);
      const std::string got = refusal(model);
      if (!c.reason)
        check(got.empty(), std::string(c.what) + ": opens" + (got.empty() ? "" : " (refused: " + got + ")"));
      else
        check(got == rules::block_refusal(FLYX_BLOCK_ATTN, DsaModel::kAttn, c.reason),
              std::string(c.what) + ": refused (" + got + ")");
    }
    // QSA reads none of DSA's fields: an index_key_bits of 8, no head weights and no LayerNorms beside it open.
    DsaModel qsa;
    qsa.attn().index_mode = FLYX_INDEX_QSA;
    qsa.attn().index_key_bits = 8;
    qsa.attn().index_w = -1;
    qsa.attn().index_q_in = qsa.attn().index_k_out = flyx_vnorm{};
    const std::string qsa_why = refusal(qsa);
    check(qsa_why.empty(), "QSA beside DSA's fields, unread: opens" +
                               (qsa_why.empty() ? std::string() : " (refused: " + qsa_why + ")"));
    // An MTP layer over an MoE without hyper-connections (2.8), the MoE norming its own input, opens, and so does one
    // whose MoE routes from the layer's side rows (has_side: side_norm of its rows after fc); each rule broken alone
    // is refused in core/interfaces/abi_checks.h's words.
    using M = ExtendedKinds;
    struct MtpCase {
      const char* what;
      void (*set)(M&);
      std::string refusal;  // empty: opens
    };
    auto mtp = [](const char* reason) { return rules::block_refusal(FLYX_BLOCK_MTP, M::kMtp, reason); };
    static void (*const over_moe)(M&) = [](M& m) { m.blocks[M::kMtp].mtp.mlp = M::kMoe; };
    static void (*const side_rows)(M&) = [](M& m) {
      over_moe(m);
      m.blocks[M::kMoe].moe.routed_from_side = 1;
      flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
      t.has_side = 1;
      t.side_norm = t.norm;
    };
    const MtpCase mtp_cases[] = {
        {"an MTP layer over an MoE without hyper-connections", over_moe, ""},
        {"an MTP layer whose MoE routes from its side rows", side_rows, ""},
        {"an MTP layer's MoE without its own norm",
         [](M& m) {
           over_moe(m);
           m.blocks[M::kMoe].moe.norm.w = -1;
         },
         mtp(rules::kMtpMoeNorm)},
        {"an MTP layer's MoE as a body (body_only)",
         [](M& m) {
           over_moe(m);
           m.blocks[M::kMoe].moe.body_only = 1;
         },
         "non-HC MTP block requires an MLP or MoE block (not body_only) and output norm"},
        {"an MTP layer's has_side 2",
         [](M& m) {
           side_rows(m);
           m.blocks[M::kMtp].mtp.has_side = 2;
         },
         mtp(rules::kMtpHasSide)},
        {"an MTP layer's side rows without their norm",
         [](M& m) {
           side_rows(m);
           m.blocks[M::kMtp].mtp.side_norm.w = -1;
         },
         mtp(rules::kMtpSideNorm)},
        {"an MTP layer's side rows beside hyper-connections",
         [](M& m) {
           side_rows(m);
           m.blocks[M::kMtp].mtp.has_hc = 1;
         },
         mtp(rules::kMtpSideHc)},
        {"an MTP layer's side rows over an MLP",
         [](M& m) {
           flyx_mtp_block& t = m.blocks[M::kMtp].mtp;
           t.has_side = 1;
           t.side_norm = t.norm;
         },
         mtp(rules::kMtpSideReader)},
        {"an MTP layer's side rows that its MoE does not route from",
         [](M& m) {
           side_rows(m);
           m.blocks[M::kMoe].moe.routed_from_side = 0;
         },
         mtp(rules::kMtpSideReader)},
        {"an MTP layer's MoE routed from side rows the layer does not write",
         [](M& m) {
           side_rows(m);
           m.blocks[M::kMtp].mtp.has_side = 0;
         },
         rules::block_refusal(FLYX_BLOCK_MOE, M::kMoe, rules::kRoutedFromSide)},
    };
    for (const MtpCase& c : mtp_cases) {
      M model;
      c.set(model);
      const std::string got = refusal(model);
      if (c.refusal.empty())
        check(got.empty(), std::string(c.what) + ": opens" + (got.empty() ? "" : " (refused: " + got + ")"));
      else
        check(got == c.refusal, std::string(c.what) + ": refused (" + got + ")");
    }
  }
  // HC READ and WRITE (flyx_hc_block), which the reference runs: the wide residual opens, and each rule broken alone
  // is refused in core/interfaces/abi_checks.h's words (one_block.h hc_rule_cases).
  {
    using flyx::test::cpu_ref::WideResidual;
    const WideResidual wide;
    const std::string why = refusal(wide);
    check(why.empty(), "a wide residual of HC READ and WRITE (float32 and bf16 retentions): opens" +
                           (why.empty() ? std::string() : " (refused: " + why + ")"));
    for (const flyx::test::cpu_ref::HcRuleCase& c : flyx::test::cpu_ref::hc_rule_cases()) {
      WideResidual model;
      c.set(model);
      const std::string got = refusal(model);
      const std::string as_said = got.empty() ? std::string(": opens") : ": refused (" + got + ")";
      check(got == c.refusal, std::string(c.what) + as_said);
    }
  }
  // The gated delta product (ABI 142), which the reference runs: two blocks of 3 updates (q, k and v apart, the decay
  // floor, the gate before a norm per value head) open, as do 1 and 0 updates with those fields; its states' windows
  // are nk dk + u (nk dk + nv dv) wide (flyx_gdn_state_channels); each rule broken alone is refused in
  // core/interfaces/abi_checks.h's words, as the CUDA backend refuses it.
  {
    using flyx::test::cpu_ref::GatedDeltaProduct;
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
    for (const flyx::test::cpu_ref::GdpRuleCase& c : flyx::test::cpu_ref::gdp_rule_cases()) {
      GatedDeltaProduct model;
      c.set(model);
      const std::string got = refusal(model);
      check(got == c.refusal, std::string(c.what) + ": refused (" + got + ")");
    }
  }
  return flyx::test::finish("cpu_ref_open_test");
}
