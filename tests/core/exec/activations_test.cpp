// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for intermediate activation readout: model projection resolver (canonical + HF aliases,
// GDN vs Attn mismatch vs unknown name, gate/kv_shared/v_from_k/SSM checks), negative position resolution,
// GDN TILED -> HF GROUPED canonicalization, and safetensors F32 serialization round-trip.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "core/exec/activations.h"
#include "core/interfaces/model.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/safetensors_write.h"
#include "tests/common/check.h"

namespace {

using namespace flyx;

class StubModel final : public interfaces::Model {
 public:
  StubModel() {
    desc_.hidden = 16;
    desc_.vocab = 64;
    blocks_.resize(9);

    // Layer 0: GDN (DELTA, TILED: nk=2, nv=4, dk=4, dv=6 -> kd=8, vd=24, qkv=40) + MLP (H=16, I=32)
    blocks_[0].kind = FLYX_BLOCK_GDN;
    blocks_[0].gdn.hidden = 16;
    blocks_[0].gdn.nk = 2;
    blocks_[0].gdn.nv = 4;
    blocks_[0].gdn.dk = 4;
    blocks_[0].gdn.dv = 6;
    blocks_[0].gdn.head_order = FLYX_GDN_HEADS_TILED;
    blocks_[0].gdn.rule = FLYX_GDN_RULE_DELTA;

    blocks_[1].kind = FLYX_BLOCK_MLP;
    blocks_[1].mlp.hidden = 16;
    blocks_[1].mlp.inter = 32;

    // Layer 1: Attn (FLYX_GATE_SEPARATE, nh=4, nkv=2, hd=8 -> q=32, kv=16) + MLP
    blocks_[2].kind = FLYX_BLOCK_ATTN;
    blocks_[2].attn.hidden = 16;
    blocks_[2].attn.n_heads = 4;
    blocks_[2].attn.n_kv = 2;
    blocks_[2].attn.head_dim = 8;
    blocks_[2].attn.gate = FLYX_GATE_SEPARATE;
    blocks_[2].attn.kv_shared = 0;
    blocks_[2].attn.v_from_k = 0;

    blocks_[3].kind = FLYX_BLOCK_MLP;
    blocks_[3].mlp.hidden = 16;
    blocks_[3].mlp.inter = 32;

    // Layer 2: Attn (FLYX_GATE_NONE, kv_shared=1) + MLP
    blocks_[4].kind = FLYX_BLOCK_ATTN;
    blocks_[4].attn.hidden = 16;
    blocks_[4].attn.n_heads = 4;
    blocks_[4].attn.n_kv = 2;
    blocks_[4].attn.head_dim = 8;
    blocks_[4].attn.gate = FLYX_GATE_NONE;
    blocks_[4].attn.kv_shared = 1;

    blocks_[5].kind = FLYX_BLOCK_MLP;
    blocks_[5].mlp.hidden = 16;
    blocks_[5].mlp.inter = 32;

    // Layer 3: Attn (FLYX_GATE_PER_HEAD, v_from_k=1) + MLP
    blocks_[6].kind = FLYX_BLOCK_ATTN;
    blocks_[6].attn.hidden = 16;
    blocks_[6].attn.n_heads = 4;
    blocks_[6].attn.n_kv = 2;
    blocks_[6].attn.head_dim = 8;
    blocks_[6].attn.gate = FLYX_GATE_PER_HEAD;
    blocks_[6].attn.v_from_k = 1;

    blocks_[7].kind = FLYX_BLOCK_MLP;
    blocks_[7].mlp.hidden = 16;
    blocks_[7].mlp.inter = 32;

    // Layer 4: GDN (FLYX_GDN_RULE_SSM) + no FFN
    blocks_[8].kind = FLYX_BLOCK_GDN;
    blocks_[8].gdn.hidden = 16;
    blocks_[8].gdn.nk = 2;
    blocks_[8].gdn.nv = 4;
    blocks_[8].gdn.dk = 4;
    blocks_[8].gdn.dv = 6;
    blocks_[8].gdn.rule = FLYX_GDN_RULE_SSM;

    desc_.blocks = blocks_.data();
    desc_.n_blocks = int32_t(blocks_.size());
    layers_ = {
        {0, 1},
        {2, 3},
        {4, 5},
        {6, 7},
        {8, -1},
    };
  }

  const flyx_model_desc& desc() const override { return desc_; }
  int target_layers() const override { return int(layers_.size()); }
  interfaces::LayerBlocks layer_blocks(int layer) const override {
    if (layer < 0 || layer >= int(layers_.size())) return {};
    return layers_[size_t(layer)];
  }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 128; }
  kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::binary16; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }

 private:
  flyx_model_desc desc_{};
  std::vector<flyx_block> blocks_;
  std::vector<interfaces::LayerBlocks> layers_;
};

void test_projection_resolver() {
  StubModel model;
  struct Case {
    int layer;
    const char* name;
    int32_t block;
    flyx_proj_kind proj;
    int32_t in_dim;
    int32_t out_dim;
    const char* canonical;
  };
  const Case cases[] = {
      // GDN canonical + HF aliases (layer 0)
      {0, "gdn.out", 0, FLYX_PROJ_GDN_OUT, 24, 16, "gdn.out"},
      {0, "linear_attn.out_proj", 0, FLYX_PROJ_GDN_OUT, 24, 16, "gdn.out"},
      {0, "gdn.qkv", 0, FLYX_PROJ_GDN_QKV, 16, 40, "gdn.qkv"},
      {0, "linear_attn.in_proj_qkv", 0, FLYX_PROJ_GDN_QKV, 16, 40, "gdn.qkv"},
      {0, "gdn.z", 0, FLYX_PROJ_GDN_Z, 16, 24, "gdn.z"},
      {0, "linear_attn.in_proj_z", 0, FLYX_PROJ_GDN_Z, 16, 24, "gdn.z"},
      {0, "gdn.b", 0, FLYX_PROJ_GDN_B, 16, 4, "gdn.b"},
      {0, "linear_attn.in_proj_b", 0, FLYX_PROJ_GDN_B, 16, 4, "gdn.b"},
      {0, "gdn.a", 0, FLYX_PROJ_GDN_A, 16, 4, "gdn.a"},
      {0, "linear_attn.in_proj_a", 0, FLYX_PROJ_GDN_A, 16, 4, "gdn.a"},
      // Attn canonical + HF aliases (layer 1: FLYX_GATE_SEPARATE)
      {1, "attn.o", 2, FLYX_PROJ_ATTN_O, 32, 16, "attn.o"},
      {1, "self_attn.o_proj", 2, FLYX_PROJ_ATTN_O, 32, 16, "attn.o"},
      {1, "attn.q", 2, FLYX_PROJ_ATTN_Q, 16, 32, "attn.q"},
      {1, "self_attn.q_proj", 2, FLYX_PROJ_ATTN_Q, 16, 32, "attn.q"},
      {1, "attn.k", 2, FLYX_PROJ_ATTN_K, 16, 16, "attn.k"},
      {1, "self_attn.k_proj", 2, FLYX_PROJ_ATTN_K, 16, 16, "attn.k"},
      {1, "attn.v", 2, FLYX_PROJ_ATTN_V, 16, 16, "attn.v"},
      {1, "self_attn.v_proj", 2, FLYX_PROJ_ATTN_V, 16, 16, "attn.v"},
      {1, "attn.gate", 2, FLYX_PROJ_ATTN_GATE, 16, 32, "attn.gate"},
      {1, "self_attn.gate_proj", 2, FLYX_PROJ_ATTN_GATE, 16, 32, "attn.gate"},
      // MLP canonical + HF aliases (layer 0 & layer 1)
      {0, "mlp.down", 1, FLYX_PROJ_MLP_DOWN, 32, 16, "mlp.down"},
      {0, "mlp.down_proj", 1, FLYX_PROJ_MLP_DOWN, 32, 16, "mlp.down"},
      {1, "mlp.gate", 3, FLYX_PROJ_MLP_GATE, 16, 32, "mlp.gate"},
      {1, "mlp.gate_proj", 3, FLYX_PROJ_MLP_GATE, 16, 32, "mlp.gate"},
      {1, "mlp.up", 3, FLYX_PROJ_MLP_UP, 16, 32, "mlp.up"},
      {1, "mlp.up_proj", 3, FLYX_PROJ_MLP_UP, 16, 32, "mlp.up"},
      // Layer 3: FLYX_GATE_PER_HEAD supports attn.gate and attn.k, refuses attn.v (v_from_k)
      {3, "attn.gate", 6, FLYX_PROJ_ATTN_GATE, 16, 32, "attn.gate"},
      {3, "attn.k", 6, FLYX_PROJ_ATTN_K, 16, 16, "attn.k"},
  };
  for (const Case& c : cases) {
    interfaces::ResolvedHook rh;
    interfaces::ProjectionResolveStatus st = interfaces::ProjectionResolveStatus::kUnknownProjection;
    std::string err;
    const bool ok = model.resolve_projection(c.layer, c.name, &rh, &err, &st);
    check(ok && st == interfaces::ProjectionResolveStatus::kOk && rh.block == c.block && rh.proj == c.proj &&
              rh.in_dim == c.in_dim && rh.out_dim == c.out_dim && rh.canonical == c.canonical,
          std::string("resolve_projection L") + std::to_string(c.layer) + " " + c.name +
              (err.empty() ? "" : " (" + err + ")"));
  }

  // Negative status checks distinguishing invalid layer, unknown name, and not-on-layer.
  auto check_err = [&](int layer, const char* name, interfaces::ProjectionResolveStatus want, const char* msg) {
    interfaces::ResolvedHook rh;
    interfaces::ProjectionResolveStatus st = interfaces::ProjectionResolveStatus::kOk;
    std::string err;
    const bool ok = model.resolve_projection(layer, name, &rh, &err, &st);
    check(!ok && st == want && !err.empty(), std::string(msg) + " (" + err + ")");
  };
  check_err(-1, "gdn.out", interfaces::ProjectionResolveStatus::kInvalidLayer, "negative layer -> kInvalidLayer");
  check_err(5, "gdn.out", interfaces::ProjectionResolveStatus::kInvalidLayer, "layer >= target_layers -> kInvalidLayer");
  check_err(0, "bogus.proj", interfaces::ProjectionResolveStatus::kUnknownProjection,
            "unknown projection -> kUnknownProjection");
  check_err(0, "", interfaces::ProjectionResolveStatus::kUnknownProjection, "empty projection -> kUnknownProjection");
  check_err(0, "attn.o", interfaces::ProjectionResolveStatus::kNotOnLayer, "attn.o on GDN layer -> kNotOnLayer");
  check_err(1, "gdn.out", interfaces::ProjectionResolveStatus::kNotOnLayer, "gdn.out on Attn layer -> kNotOnLayer");
  check_err(2, "attn.gate", interfaces::ProjectionResolveStatus::kNotOnLayer,
            "attn.gate with FLYX_GATE_NONE -> kNotOnLayer");
  check_err(2, "attn.k", interfaces::ProjectionResolveStatus::kNotOnLayer, "attn.k with kv_shared=1 -> kNotOnLayer");
  check_err(2, "attn.v", interfaces::ProjectionResolveStatus::kNotOnLayer, "attn.v with kv_shared=1 -> kNotOnLayer");
  check_err(3, "attn.v", interfaces::ProjectionResolveStatus::kNotOnLayer, "attn.v with v_from_k=1 -> kNotOnLayer");
  check_err(4, "gdn.a", interfaces::ProjectionResolveStatus::kNotOnLayer,
            "gdn.a with FLYX_GDN_RULE_SSM -> kNotOnLayer");
  check_err(4, "mlp.down", interfaces::ProjectionResolveStatus::kNotOnLayer, "mlp.down with ffn=-1 -> kNotOnLayer");

  // Cross-product plan build: skip_missing_on_layer skips kNotOnLayer, merges duplicate hooks,
  // still rejects kInvalidLayer / kUnknownProjection / zero matched hooks.
  {
    ActivationCaptureSpec spec;
    spec.hooks = {
        {0, "linear_attn.out_proj", true, false, true},
        {0, "gdn.out", false, true, true},  // merges with previous hook into want_in && want_out
        {0, "self_attn.o_proj", true, true, true},
        {1, "linear_attn.out_proj", true, true, true},
        {1, "self_attn.o_proj", true, true, true},
    };
    spec.positions = {-1, 0};
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    const bool ok = ActivationCapturePlan::build(model, spec, 10, &plan, &err);
    check(ok && plan && plan->hooks.size() == 2 && plan->hooks[0].layer == 0 &&
              plan->hooks[0].resolved.proj == FLYX_PROJ_GDN_OUT && plan->hooks[0].want_in && plan->hooks[0].want_out &&
              plan->hooks[1].layer == 1 && plan->hooks[1].resolved.proj == FLYX_PROJ_ATTN_O &&
              plan->positions == std::vector<int32_t>({0, 9}),
          "cross-product plan skips mixer-kind mismatch and merges duplicate hooks (" + err + ")");
  }
  {
    ActivationCaptureSpec spec;
    spec.hooks = {{0, "self_attn.o_proj", true, true, true}};
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    check(!ActivationCapturePlan::build(model, spec, 10, &plan, &err),
          "cross-product with 0 matched hooks is rejected (" + err + ")");
  }
  {
    ActivationCaptureSpec spec;
    spec.hooks = {{0, "not_real", true, true, true}};
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    check(!ActivationCapturePlan::build(model, spec, 10, &plan, &err),
          "unknown projection is rejected even with skip_missing_on_layer (" + err + ")");
  }
  {
    ActivationCaptureSpec spec;
    spec.hooks.assign(kMaxCaptureHooks + 1, {0, "gdn.out", true, false, false});
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    check(!ActivationCapturePlan::build(model, spec, 10, &plan, &err) && !err.empty(),
          "exceeding kMaxCaptureHooks is rejected cleanly (" + err + ")");
  }
  {
    ActivationCaptureSpec spec;
    spec.hooks = {{0, "gdn.out", true, false, false}};
    spec.positions.assign(kMaxCapturePositions + 1, 0);
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    check(!ActivationCapturePlan::build(model, spec, 10, &plan, &err) && !err.empty(),
          "exceeding kMaxCapturePositions is rejected cleanly (" + err + ")");
  }
  {
    // Verify total capture byte budget (kMaxCaptureBytes = 512 MiB) is rejected before allocation.
    class WideMlpModel final : public interfaces::Model {
     public:
      WideMlpModel() {
        desc_.hidden = 16;
        desc_.vocab = 64;
        blk_.kind = FLYX_BLOCK_MLP;
        blk_.mlp.hidden = 16;
        blk_.mlp.inter = 8192;
        desc_.blocks = &blk_;
        desc_.n_blocks = 1;
      }
      const flyx_model_desc& desc() const override { return desc_; }
      int target_layers() const override { return 1; }
      interfaces::LayerBlocks layer_blocks(int layer) const override { return layer == 0 ? interfaces::LayerBlocks{-1, 0} : interfaces::LayerBlocks{}; }
      int drafters() const override { return 0; }
      const char* drafter_name(int) const override { return "none"; }
      const char* drafter() const override { return "none"; }
      std::vector<int> draft_widths(int) const override { return {}; }
      int block_drafts(int) const override { return 0; }
      int trained_ctx() const override { return 32768; }
      kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::binary16; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }

     private:
      flyx_model_desc desc_{};
      flyx_block blk_{};
    } wide_model;
    ActivationCaptureSpec spec;
    spec.hooks = {{0, "mlp.down", true, false, false}};
    spec.positions.resize(17000);  // 17000 * 8192 * 4 B = 557 MB > 512 MiB
    for (int32_t i = 0; i < 17000; ++i) spec.positions[size_t(i)] = i;
    std::shared_ptr<ActivationCapturePlan> plan;
    std::string err;
    check(!ActivationCapturePlan::build(wide_model, spec, 20000, &plan, &err) && !err.empty(),
          "exceeding kMaxCaptureBytes is rejected before allocation (" + err + ")");
  }
}

void test_positions() {
  std::vector<int32_t> pos;
  std::string err;
  check(resolve_capture_positions({}, 12, &pos, &err) && pos == std::vector<int32_t>({11}),
        "empty positions default to [n_tokens - 1]");
  check(resolve_capture_positions({-1, 3, -2, 3, 0, -12}, 12, &pos, &err) &&
            pos == std::vector<int32_t>({0, 3, 10, 11}),
        "negative, unsorted, and duplicate positions resolve sorted and unique");
  check(!resolve_capture_positions({12}, 12, &pos, &err), "position == n_tokens rejected");
  check(!resolve_capture_positions({-13}, 12, &pos, &err), "position < -n_tokens rejected");
  check(!resolve_capture_positions({0}, 0, &pos, &err), "n_tokens == 0 rejected");
}

void test_gdn_tiled_to_grouped() {
  // nk=2, nv=6 (rep=3), dk=2, dv=3
  // TILED index for (k, i) is v_tiled = i * nk + k; HF GROUPED index is v_hf = k * rep + i.
  constexpr int32_t nk = 2, nv = 6, rep = 3, dk = 2, dv = 3, rows = 2;

  auto encode_val = [](int32_t r, int32_t k, int32_t i, int32_t d) -> float {
    return float(r * 1000 + k * 100 + i * 10 + d);
  };

  // 1. gdn.out:in [rows, nv * dv]
  {
    std::vector<float> buf(size_t(rows * nv * dv), 0.f);
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            buf[size_t((r * nv + (i * nk + k)) * dv + d)] = encode_val(r, k, i, d);

    canonicalize_gdn_tiled_to_grouped(FLYX_PROJ_GDN_OUT, false, nk, nv, dk, dv, rows, buf.data());
    bool ok = true;
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            if (buf[size_t((r * nv + (k * rep + i)) * dv + d)] != encode_val(r, k, i, d)) ok = false;
    check(ok, "canonicalize_gdn_tiled_to_grouped: gdn.out:in maps v_tiled=i*nk+k -> v_hf=k*rep+i");
  }

  // 2. gdn.z:out [rows, nv * dv]
  {
    std::vector<float> buf(size_t(rows * nv * dv), 0.f);
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            buf[size_t((r * nv + (i * nk + k)) * dv + d)] = encode_val(r, k, i, d);

    canonicalize_gdn_tiled_to_grouped(FLYX_PROJ_GDN_Z, true, nk, nv, dk, dv, rows, buf.data());
    bool ok = true;
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            if (buf[size_t((r * nv + (k * rep + i)) * dv + d)] != encode_val(r, k, i, d)) ok = false;
    check(ok, "canonicalize_gdn_tiled_to_grouped: gdn.z:out maps v_tiled -> v_hf");
  }

  // 3. gdn.qkv:out [rows, 2*nk*dk + nv*dv] — first 2*nk*dk untouched, last nv*dv permuted
  {
    const int32_t qk_dim = 2 * nk * dk;
    const int32_t total = qk_dim + nv * dv;
    std::vector<float> buf(size_t(rows * total), 0.f);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < qk_dim; ++c) buf[size_t(r * total + c)] = -float(r * 100 + c + 1);
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            buf[size_t(r * total + qk_dim + (i * nk + k) * dv + d)] = encode_val(r, k, i, d);
    }
    canonicalize_gdn_tiled_to_grouped(FLYX_PROJ_GDN_QKV, true, nk, nv, dk, dv, rows, buf.data());
    bool ok = true;
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < qk_dim; ++c)
        if (buf[size_t(r * total + c)] != -float(r * 100 + c + 1)) ok = false;
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          for (int32_t d = 0; d < dv; ++d)
            if (buf[size_t(r * total + qk_dim + (k * rep + i) * dv + d)] != encode_val(r, k, i, d)) ok = false;
    }
    check(ok, "canonicalize_gdn_tiled_to_grouped: gdn.qkv:out keeps qk and permutes v");
  }

  // 4. gdn.b:out and gdn.a:out [rows, nv]
  for (flyx_proj_kind pk : {FLYX_PROJ_GDN_B, FLYX_PROJ_GDN_A}) {
    std::vector<float> buf(size_t(rows * nv), 0.f);
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i) buf[size_t(r * nv + (i * nk + k))] = encode_val(r, k, i, 0);
    canonicalize_gdn_tiled_to_grouped(pk, true, nk, nv, dk, dv, rows, buf.data());
    bool ok = true;
    for (int32_t r = 0; r < rows; ++r)
      for (int32_t k = 0; k < nk; ++k)
        for (int32_t i = 0; i < rep; ++i)
          if (buf[size_t(r * nv + (k * rep + i))] != encode_val(r, k, i, 0)) ok = false;
    check(ok, std::string("canonicalize_gdn_tiled_to_grouped: ") + (pk == FLYX_PROJ_GDN_B ? "gdn.b" : "gdn.a") +
                  ":out permutes scalar heads");
  }

  // 5. No-ops: gdn.out:out and gdn.qkv:in must stay untouched.
  {
    std::vector<float> orig = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    std::vector<float> copy = orig;
    canonicalize_gdn_tiled_to_grouped(FLYX_PROJ_GDN_OUT, true, nk, nv, dk, dv, 2, copy.data());
    canonicalize_gdn_tiled_to_grouped(FLYX_PROJ_GDN_QKV, false, nk, nv, dk, dv, 2, copy.data());
    check(copy == orig, "canonicalize_gdn_tiled_to_grouped: invariant sides (gdn.out:out, gdn.qkv:in) are no-ops");
  }
}

void test_safetensors_roundtrip() {
  const std::vector<float> t0 = {-0.0f, 1.5f, -3.25f, 1.40129846e-45f, 42.0f, -123.5f};
  const std::vector<float> t1 = {0.25f, -0.5f, 0.75f, 1.0f};
  const std::vector<modelfile::SafetensorsF32Tensor> tensors = {
      {"layers.0.gdn.out.in", {2, 3}, t0.data(), t0.size()},
      {"layers.3.attn.o.out", {2, 2}, t1.data(), t1.size()},
  };
  const std::map<std::string, std::string> meta = {
      {"prompt_tokens", "17"},
      {"reused_tokens", "5"},
      {"positions", "[15,16]"},
      {"model", "tiny"},
      {"lora", "peft_qwen35"},
  };
  std::string blob;
  std::string serr;
  check(modelfile::serialize_safetensors_f32(tensors, meta, &blob, &serr),
        "serialize_safetensors_f32 succeeds on valid tensors (" + serr + ")");

  // Negative checks: duplicate tensor names, reserved '__metadata__', empty name, and count overflow.
  {
    std::string bad_blob, bad_err;
    const std::vector<modelfile::SafetensorsF32Tensor> dup = {
        {"layers.0.gdn.out.in", {2, 3}, t0.data(), t0.size()},
        {"layers.0.gdn.out.in", {2, 2}, t1.data(), t1.size()},
    };
    check(!modelfile::serialize_safetensors_f32(dup, {}, &bad_blob, &bad_err) && !bad_err.empty(),
          "serialize_safetensors_f32 rejects duplicate tensor name (" + bad_err + ")");
  }
  {
    std::string bad_blob, bad_err;
    const std::vector<modelfile::SafetensorsF32Tensor> reserved = {
        {"__metadata__", {2, 2}, t1.data(), t1.size()},
    };
    check(!modelfile::serialize_safetensors_f32(reserved, {}, &bad_blob, &bad_err) && !bad_err.empty(),
          "serialize_safetensors_f32 rejects '__metadata__' tensor name (" + bad_err + ")");
  }
  {
    std::string bad_blob, bad_err;
    const std::vector<modelfile::SafetensorsF32Tensor> empty_name = {
        {"", {2, 2}, t1.data(), t1.size()},
    };
    check(!modelfile::serialize_safetensors_f32(empty_name, {}, &bad_blob, &bad_err) && !bad_err.empty(),
          "serialize_safetensors_f32 rejects empty tensor name (" + bad_err + ")");
  }
  {
    std::string bad_blob, bad_err;
    const std::vector<modelfile::SafetensorsF32Tensor> ovf = {
        {"ovf", {1}, t0.data(), std::numeric_limits<size_t>::max()},
    };
    check(!modelfile::serialize_safetensors_f32(ovf, {}, &bad_blob, &bad_err) && !bad_err.empty(),
          "serialize_safetensors_f32 rejects byte-size overflow (" + bad_err + ")");
  }

  // Verify 8-byte aligned header length prefix.
  uint64_t hdr_len = 0;
  for (int i = 0; i < 8; ++i) hdr_len |= uint64_t(uint8_t(blob[size_t(i)])) << (i * 8);
  check((hdr_len & 7u) == 0 && 8u + hdr_len + (t0.size() + t1.size()) * sizeof(float) == blob.size(),
        "safetensors F32 blob has 8-byte aligned header and exact byte length");

  // Round-trip through core/modelfile/open_safetensors.
  const auto tmp = std::filesystem::temp_directory_path() / "flyx_activations_unit_roundtrip.safetensors";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write(blob.data(), std::streamsize(blob.size()));
    check(bool(f), "wrote temp safetensors file");
  }
  {
    modelfile::SafetensorsFile sf;
    std::string err;
    const bool opened = modelfile::open_safetensors(tmp.string(), &sf, &err);
    check(opened, "open_safetensors reads serialized F32 blob (" + err + ")");
    if (opened) {
      check(sf.header.contains("__metadata__") && sf.header["__metadata__"]["prompt_tokens"] == "17" &&
                sf.header["__metadata__"]["lora"] == "peft_qwen35",
            "__metadata__ preserved across safetensors round-trip");
      auto check_tensor = [&](const char* name, const std::vector<int64_t>& want_shape,
                              const std::vector<float>& want_vals) {
        std::vector<int64_t> shape;
        flyx_tensor_view tv{};
        std::string terr;
        const bool ok = sf.header.contains(name) &&
                        modelfile::read_safetensors_shape(sf.header.at(name), &shape, &terr) &&
                        shape == want_shape &&
                        modelfile::fill_safetensors_view(sf, sf.header.at(name), FLYX_DT_F32, shape, &tv, &terr) &&
                        tv.nbytes == want_vals.size() * sizeof(float) &&
                        std::memcmp(tv.data, want_vals.data(), tv.nbytes) == 0;
        check(ok, std::string("safetensors round-trip preserves exact float32 bits of ") + name +
                      (terr.empty() ? "" : " (" + terr + ")"));
      };
      check_tensor("layers.0.gdn.out.in", {2, 3}, t0);
      check_tensor("layers.3.attn.o.out", {2, 2}, t1);
    }
  }
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  test_projection_resolver();
  test_positions();
  test_gdn_tiled_to_grouped();
  test_safetensors_roundtrip();
  return flyx::test::finish("activations_unit_test");
}
