// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An in-memory tiny multimodal model for the backends' tests: a vision encoder (VisionStem + VitAttn + VitMlp +
// VisionMerge), an MRoPE LLM and an MTP drafter, as flyx_model_desc data (tests/e2e/vision_test.cpp,
// tests/backends/cuda/vision_room_test.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "flyx/backend_abi.h"
#include "ops/dtype/ref.h"

namespace flyx::test {

inline uint16_t f32_to_bf16(float x) { return ops::bf16_bits(x); }

// Build an in-memory tiny multimodal model (Vision encoder + MRoPE LLM + MTP drafter).
struct TinyVlm {
  static constexpr int kH = 128;
  static constexpr int kV = 64;
  static constexpr int kNh = 2;
  static constexpr int kNkv = 2;
  static constexpr int kHd = 64;
  static constexpr int kRot = 32;
  static constexpr int kInter = 256;
  // Vision dims: kVInter = 144 (divisible by 16, NOT 32 or 64 — exercises padded ffn_down like Qwen3.8-27B's 4304!).
  static constexpr int kVH = 64;
  static constexpr int kVNh = 2;
  static constexpr int kVHd = 32;
  static constexpr int kVInter = 144;
  static constexpr int kPatchDim = 48;  // 2 * 3 * 2 * 2 * 2 = 48 (arbitrary non-64!)
  static constexpr int kMerge = 2;
  static constexpr int kMergeH = 256;   // kVH * kMerge * kMerge = 64 * 4

  std::vector<std::vector<uint16_t>> bf16_bufs;
  std::vector<std::vector<float>> f32_bufs;
  std::vector<std::vector<uint8_t>> q8_bufs;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  std::vector<flyx_state> states;
  std::vector<flyx_block> blocks;
  flyx_model_desc desc{};

  std::mt19937 rng{42};

  // Add a pre-quantized GGML Q8_0 2D tensor [r, c] (c % 32 == 0, 34 bytes per 32-element block: f16 d + 32 int8s).
  int add_q8_0(int64_t r, int64_t c, float scale = 0.08f) {
    std::normal_distribution<float> dist(0.f, scale);
    const size_t bpr = size_t(c / 32);
    q8_bufs.emplace_back(size_t(r) * bpr * 34);
    std::vector<float> row(static_cast<size_t>(c));
    std::vector<uint8_t> pay(static_cast<size_t>(c));
    std::vector<uint16_t> sc(bpr);
    for (int64_t i = 0; i < r; ++i) {
      for (int64_t k = 0; k < c; ++k) row[size_t(k)] = dist(rng);
      ops::quantize_row_q8_0(row.data(), int(c), int(c), pay.data(), sc.data());
      uint8_t* dst = q8_bufs.back().data() + size_t(i) * bpr * 34;
      for (size_t b = 0; b < bpr; ++b) {
        std::memcpy(dst + b * 34, &sc[b], 2);
        std::memcpy(dst + b * 34 + 2, pay.data() + b * 32, 32);
      }
    }
    flyx_tensor_view tv{};
    tv.name = "v.q8_0";
    tv.data = q8_bufs.back().data();
    tv.nbytes = q8_bufs.back().size();
    tv.dtype = FLYX_DT_GGML_Q8_0;
    tv.ndim = 2;
    tv.shape[0] = r;
    tv.shape[1] = c;
    views.push_back(tv);
    return int(views.size() - 1);
  }

  int add_bf16(int64_t r, int64_t c, float scale = 0.08f) {
    std::normal_distribution<float> dist(0.f, scale);
    bf16_bufs.emplace_back(size_t(r * c));
    for (auto& v : bf16_bufs.back()) v = f32_to_bf16(dist(rng));
    flyx_tensor_view tv{};
    tv.data = bf16_bufs.back().data();
    tv.nbytes = bf16_bufs.back().size() * 2;
    tv.dtype = FLYX_DT_BF16;
    tv.ndim = c > 0 ? 2 : 1;
    tv.shape[0] = r;
    tv.shape[1] = c > 0 ? c : 1;
    views.push_back(tv);
    return int(views.size() - 1);
  }

  int add_f32(int64_t r, int64_t c, float scale = 0.08f, float bias = 0.f) {
    std::normal_distribution<float> dist(bias, scale);
    f32_bufs.emplace_back(size_t(r * (c > 0 ? c : 1)));
    for (auto& v : f32_bufs.back()) v = dist(rng);
    flyx_tensor_view tv{};
    tv.data = f32_bufs.back().data();
    tv.nbytes = f32_bufs.back().size() * 4;
    tv.dtype = FLYX_DT_F32;
    tv.ndim = c > 0 ? 2 : 1;
    tv.shape[0] = r;
    tv.shape[1] = c > 0 ? c : 1;
    views.push_back(tv);
    return int(views.size() - 1);
  }

  void finalize_views() {
    bf16_bufs.reserve(64);
    f32_bufs.reserve(64);
    q8_bufs.reserve(16);
    views.reserve(64);
  }

  bool has_gdn = false;
  int attn2 = -1;  // the second attention layer's block (second_attn), its cache the last state

  // second_attn: a second attention layer of the target's, with a cache of its own, so that two single-layer caches
  // of one row size share stagings (a cache in tiers, kv_storage::tier_candidate).  Its tensors, state and block
  // come after all the others, whose values and indices stay those of the model without it.
  explicit TinyVlm(bool prequant_q8_vision = false, bool include_vision = true, bool include_gdn = false,
                   bool second_attn = false)
      : has_gdn(include_gdn) {
    finalize_views();
    // LLM weights
    const int w_emb = add_bf16(kV, kH, 0.25f);
    const int w_anorm = add_f32(kH, 0, 0.05f, 0.f);
    const int w_q = add_bf16(kNh * kHd, kH, 0.08f);
    const int w_k = add_bf16(kNkv * kHd, kH, 0.08f);
    const int w_v = add_bf16(kNkv * kHd, kH, 0.08f);
    const int w_o = add_bf16(kH, kNh * kHd, 0.08f);
    const int w_qn = add_f32(kHd, 0, 0.05f, 0.f);
    const int w_kn = add_f32(kHd, 0, 0.05f, 0.f);
    const int w_mnorm = add_f32(kH, 0, 0.05f, 0.f);
    const int w_gate = add_bf16(kInter, kH, 0.08f);
    const int w_up = add_bf16(kInter, kH, 0.08f);
    const int w_down = add_bf16(kH, kInter, 0.08f);
    const int w_fnorm = add_f32(kH, 0, 0.05f, 0.f);
    const int w_head = add_bf16(kV, kH, 0.15f);
    // Optional GDN block weights (nk=1, nv=1, dk=128, dv=128, conv=4 -> triggers prefill_align=64 on CUDA)
    const int w_gnorm = include_gdn ? add_f32(kH, 0, 0.05f, 0.f) : -1;
    const int w_gqkv = include_gdn ? add_bf16(3 * 128, kH, 0.06f) : -1;
    const int w_gz = include_gdn ? add_bf16(128, kH, 0.06f) : -1;
    const int w_gb = include_gdn ? add_bf16(1, kH, 0.06f) : -1;
    const int w_ga = include_gdn ? add_bf16(1, kH, 0.06f) : -1;
    const int w_gout = include_gdn ? add_bf16(kH, 128, 0.06f) : -1;
    const int w_gconv = include_gdn ? add_f32(3 * 128, 4, 0.05f, 0.f) : -1;
    const int w_galog = include_gdn ? add_f32(1, 0, 0.05f, -1.f) : -1;
    const int w_gdt = include_gdn ? add_f32(1, 0, 0.05f, 0.f) : -1;
    const int w_gonorm = include_gdn ? add_f32(128, 0, 0.05f, 1.f) : -1;
    // MTP weights
    const int w_mtp_en = add_f32(kH, 0, 0.05f, 0.f);
    const int w_mtp_hn = add_f32(kH, 0, 0.05f, 0.f);
    const int w_mtp_fc = add_bf16(kH, 2 * kH, 0.06f);
    const int w_mtp_an = add_f32(kH, 0, 0.05f, 0.f);
    const int w_mtp_q = add_bf16(kNh * kHd, kH, 0.08f);
    const int w_mtp_k = add_bf16(kNkv * kHd, kH, 0.08f);
    const int w_mtp_v = add_bf16(kNkv * kHd, kH, 0.08f);
    const int w_mtp_o = add_bf16(kH, kNh * kHd, 0.08f);
    const int w_mtp_qn = add_f32(kHd, 0, 0.05f, 0.f);
    const int w_mtp_kn = add_f32(kHd, 0, 0.05f, 0.f);
    const int w_mtp_mn = add_f32(kH, 0, 0.05f, 0.f);
    const int w_mtp_g = add_bf16(kInter, kH, 0.08f);
    const int w_mtp_u = add_bf16(kInter, kH, 0.08f);
    const int w_mtp_d = add_bf16(kH, kInter, 0.08f);
    const int w_mtp_fn = add_f32(kH, 0, 0.05f, 0.f);
    // Vision encoder weights (optional pre-quantized GGML Q8_0 for K % 32 == 0 matrices, mimicking mmproj-Q8_0.gguf)
    auto add_vmat = [&](int64_t r, int64_t c, float scale) {
      return (prequant_q8_vision && (c % 32 == 0)) ? add_q8_0(r, c, scale) : add_bf16(r, c, scale);
    };
    const int w_vpatch = include_vision ? add_f32(kVH, kPatchDim, 0.1f) : -1;
    const int w_vpatch_b = include_vision ? add_f32(kVH, 0, 0.05f) : -1;
    const int w_vpos = include_vision ? add_f32(16, kVH, 0.05f) : -1;
    const int w_va_nw = include_vision ? add_f32(kVH, 0, 0.05f, 1.f) : -1;
    const int w_va_nb = include_vision ? add_f32(kVH, 0, 0.02f) : -1;
    const int w_va_qkv = include_vision ? add_vmat(3 * kVNh * kVHd, kVH, 0.08f) : -1;
    const int w_va_qkv_b = include_vision ? add_f32(3 * kVNh * kVHd, 0, 0.02f) : -1;
    const int w_va_o = include_vision ? add_vmat(kVH, kVNh * kVHd, 0.08f) : -1;
    const int w_va_o_b = include_vision ? add_f32(kVH, 0, 0.02f) : -1;
    const int w_vf_nw = include_vision ? add_f32(kVH, 0, 0.05f, 1.f) : -1;
    const int w_vf_nb = include_vision ? add_f32(kVH, 0, 0.02f) : -1;
    const int w_vf_fc1 = include_vision ? add_vmat(kVInter, kVH, 0.08f) : -1;
    const int w_vf_fc1_b = include_vision ? add_f32(kVInter, 0, 0.02f) : -1;
    const int w_vf_fc2 = include_vision ? add_vmat(kVH, kVInter, 0.08f) : -1;
    const int w_vf_fc2_b = include_vision ? add_f32(kVH, 0, 0.02f) : -1;
    const int w_vm_nw = include_vision ? add_f32(kVH, 0, 0.05f, 1.f) : -1;
    const int w_vm_nb = include_vision ? add_f32(kVH, 0, 0.02f) : -1;
    const int w_vm_fc1 = include_vision ? add_vmat(kMergeH, kMergeH, 0.08f) : -1;
    const int w_vm_fc1_b = include_vision ? add_f32(kMergeH, 0, 0.02f) : -1;
    const int w_vm_fc2 = include_vision ? add_vmat(kH, kMergeH, 0.08f) : -1;
    const int w_vm_fc2_b = include_vision ? add_f32(kH, 0, 0.02f) : -1;

    const int w2_an = second_attn ? add_f32(kH, 0, 0.05f, 0.f) : -1;
    const int w2_qn = second_attn ? add_f32(kHd, 0, 0.05f, 0.f) : -1;
    const int w2_kn = second_attn ? add_f32(kHd, 0, 0.05f, 0.f) : -1;
    const int w2_q = second_attn ? add_bf16(kNh * kHd, kH, 0.08f) : -1;
    const int w2_k = second_attn ? add_bf16(kNkv * kHd, kH, 0.08f) : -1;
    const int w2_v = second_attn ? add_bf16(kNkv * kHd, kH, 0.08f) : -1;
    const int w2_o = second_attn ? add_bf16(kH, kNh * kHd, 0.08f) : -1;

    weights.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
      const int act = views[i].dtype == FLYX_DT_GGML_Q8_0 ? FLYX_ACT_Q8 : FLYX_ACT_FORMAT;
      weights[i] = flyx_weight{&views[i], nullptr, nullptr, act, 0};
    }

    // States: 0 = target KV, 1 = MTP KV, 2 = hidden ring
    flyx_state s_kv{};
    s_kv.kind = FLYX_STATE_KV;
    s_kv.layers = 1;
    s_kv.n_kv = kNkv;
    s_kv.head_dim = kHd;
    flyx_state s_mkv = s_kv;
    s_mkv.draft = 1;
    flyx_state s_ring{};
    s_ring.kind = FLYX_STATE_RING;
    s_ring.width = kH;
    states = {s_kv, s_mkv, s_ring};
    if (include_gdn) {
      flyx_state s_gdn{};
      s_gdn.kind = FLYX_STATE_GDN;
      s_gdn.nk = 1;
      s_gdn.nv = 1;
      s_gdn.dk = 128;
      s_gdn.dv = 128;
      s_gdn.conv = 4;
      s_gdn.head_order = FLYX_GDN_HEADS_GROUPED;
      states.push_back(s_gdn);
    }
    const int kv2 = second_attn ? int(states.size()) : -1;
    if (second_attn) states.push_back(s_kv);

    auto make_norm = [](int32_t w, double offset = 1.0, double eps = 1e-6) {
      flyx_norm n{};
      n.w = w;
      n.offset = offset;
      n.eps = eps;
      return n;
    };
    auto make_vnorm = [](int32_t w, int32_t b_w, double eps = 1e-6) {
      flyx_vnorm n{};
      n.kind = FLYX_NORM_LAYER;
      n.w = w;
      n.b = b_w;
      n.offset = 0.0;
      n.eps = eps;
      return n;
    };

    // Blocks:
    // 0: Embed, 1: Attn (MRoPE), 2: MLP, 3: Head, 4: MTP Attn, 5: MTP MLP, 6: MTP
    // 7: VisionStem, 8: VitAttn, 9: VitMlp, 10: VisionMerge
    flyx_block b{};
    b = {};
    b.kind = FLYX_BLOCK_EMBED;
    b.embed.hidden = kH;
    b.embed.vocab = kV;
    b.embed.table = w_emb;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_ATTN;
    b.attn.hidden = kH;
    b.attn.n_heads = kNh;
    b.attn.n_kv = kNkv;
    b.attn.head_dim = kHd;
    b.attn.rot_dim = kRot;
    b.attn.gate = FLYX_GATE_NONE;
    b.attn.theta = 10000.0;
    b.attn.q_b = b.attn.k_b = b.attn.v_b = b.attn.o_b = b.attn.sinks = -1;
    b.attn.norm = make_norm(w_anorm);
    b.attn.q_norm = make_norm(w_qn);
    b.attn.k_norm = make_norm(w_kn);
    b.attn.q = w_q;
    b.attn.k = w_k;
    b.attn.v = w_v;
    b.attn.o = w_o;
    b.attn.kv = 0;
    b.attn.mrope_section[0] = 4;
    b.attn.mrope_section[1] = 6;
    b.attn.mrope_section[2] = 6;
    b.attn.mrope_interleaved = 1;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_MLP;
    b.mlp.hidden = kH;
    b.mlp.inter = kInter;
    b.mlp.norm = make_norm(w_mnorm);
    b.mlp.gate = w_gate;
    b.mlp.up = w_up;
    b.mlp.down = w_down;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_HEAD;
    b.head.hidden = kH;
    b.head.vocab = kV;
    b.head.norm = make_norm(w_fnorm);
    b.head.w = w_head;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_ATTN;
    b.attn.hidden = kH;
    b.attn.n_heads = kNh;
    b.attn.n_kv = kNkv;
    b.attn.head_dim = kHd;
    b.attn.rot_dim = kRot;
    b.attn.gate = FLYX_GATE_NONE;
    b.attn.theta = 10000.0;
    b.attn.q_b = b.attn.k_b = b.attn.v_b = b.attn.o_b = b.attn.sinks = -1;
    b.attn.norm = make_norm(w_mtp_an);
    b.attn.q_norm = make_norm(w_mtp_qn);
    b.attn.k_norm = make_norm(w_mtp_kn);
    b.attn.q = w_mtp_q;
    b.attn.k = w_mtp_k;
    b.attn.v = w_mtp_v;
    b.attn.o = w_mtp_o;
    b.attn.kv = 1;
    b.attn.mrope_section[0] = 4;
    b.attn.mrope_section[1] = 6;
    b.attn.mrope_section[2] = 6;
    b.attn.mrope_interleaved = 1;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_MLP;
    b.mlp.hidden = kH;
    b.mlp.inter = kInter;
    b.mlp.norm = make_norm(w_mtp_mn);
    b.mlp.gate = w_mtp_g;
    b.mlp.up = w_mtp_u;
    b.mlp.down = w_mtp_d;
    blocks.push_back(b);

    b = {};
    b.kind = FLYX_BLOCK_MTP;
    b.mtp.embed = 0;
    b.mtp.head = 3;
    b.mtp.attn = 4;
    b.mtp.mlp = 5;
    b.mtp.norm_emb = make_norm(w_mtp_en);
    b.mtp.norm_hidden = make_norm(w_mtp_hn);
    b.mtp.norm = make_norm(w_mtp_fn);
    b.mtp.fc = w_mtp_fc;
    b.mtp.ring = 2;
    blocks.push_back(b);

    if (include_vision) {
      b = {};
      b.kind = FLYX_BLOCK_VISION_STEM;
      b.vision_stem.in_dim = kPatchDim;
      b.vision_stem.hidden = kVH;
      b.vision_stem.patch_w = w_vpatch;
      b.vision_stem.patch_w2 = -1;
      b.vision_stem.patch_b = w_vpatch_b;
      b.vision_stem.pos_mode = FLYX_VPOS_BILINEAR_2D;
      b.vision_stem.pos_w = w_vpos;
      b.vision_stem.pos_grid_h = 4;
      b.vision_stem.pos_grid_w = 4;
      b.vision_stem.merge_size = kMerge;
      b.vision_stem.cls_token = -1;
      b.vision_stem.pre_norm = make_vnorm(-1, -1);
      blocks.push_back(b);

      b = {};
      b.kind = FLYX_BLOCK_VIT_ATTN;
      b.vit_attn.hidden = kVH;
      b.vit_attn.n_heads = kVNh;
      b.vit_attn.head_dim = kVHd;
      b.vit_attn.rope_mode = FLYX_VROPE_AXIAL_2D;
      b.vit_attn.merge_size = kMerge;
      b.vit_attn.theta = 10000.0;
      b.vit_attn.norm = make_vnorm(w_va_nw, w_va_nb);
      b.vit_attn.q_norm = make_vnorm(-1, -1);
      b.vit_attn.k_norm = make_vnorm(-1, -1);
      b.vit_attn.qkv = w_va_qkv;
      b.vit_attn.qkv_b = w_va_qkv_b;
      b.vit_attn.q = b.vit_attn.k = b.vit_attn.v = -1;
      b.vit_attn.q_b = b.vit_attn.k_b = b.vit_attn.v_b = -1;
      b.vit_attn.o = w_va_o;
      b.vit_attn.o_b = w_va_o_b;
      b.vit_attn.layer_scale = -1;
      blocks.push_back(b);

      b = {};
      b.kind = FLYX_BLOCK_VIT_MLP;
      b.vit_mlp.hidden = kVH;
      b.vit_mlp.inter = kVInter;
      b.vit_mlp.gated = 0;
      b.vit_mlp.act = FLYX_VACT_GELU_TANH;
      b.vit_mlp.norm = make_vnorm(w_vf_nw, w_vf_nb);
      b.vit_mlp.fc1 = w_vf_fc1;
      b.vit_mlp.fc1_b = w_vf_fc1_b;
      b.vit_mlp.gate = b.vit_mlp.gate_b = -1;
      b.vit_mlp.fc2 = w_vf_fc2;
      b.vit_mlp.fc2_b = w_vf_fc2_b;
      b.vit_mlp.layer_scale = -1;
      blocks.push_back(b);

      b = {};
      b.kind = FLYX_BLOCK_VISION_MERGE;
      b.vision_merge.in_hidden = kVH;
      b.vision_merge.merge_size = kMerge;
      b.vision_merge.merge_mode = FLYX_VMERGE_SPATIAL_CONCAT;
      b.vision_merge.post_norm = 0;
      b.vision_merge.fc1_out = kMergeH;
      b.vision_merge.out_hidden = kH;
      b.vision_merge.act = FLYX_VACT_GELU;
      b.vision_merge.norm = make_vnorm(w_vm_nw, w_vm_nb);
      b.vision_merge.fc1 = w_vm_fc1;
      b.vision_merge.fc1_b = w_vm_fc1_b;
      b.vision_merge.fc2 = w_vm_fc2;
      b.vision_merge.fc2_b = w_vm_fc2_b;
      blocks.push_back(b);
    }
    if (include_gdn) {
      b = {};
      b.kind = FLYX_BLOCK_GDN;
      b.gdn.hidden = kH;
      b.gdn.nk = 1;
      b.gdn.nv = 1;
      b.gdn.dk = 128;
      b.gdn.dv = 128;
      b.gdn.conv = 4;
      b.gdn.norm = make_norm(w_gnorm);
      b.gdn.out_norm = make_norm(w_gonorm, 0.0, 1e-6);
      b.gdn.qkv = w_gqkv;
      b.gdn.z = w_gz;
      b.gdn.b = w_gb;
      b.gdn.a = w_ga;
      b.gdn.out = w_gout;
      b.gdn.conv_w = w_gconv;
      b.gdn.A_log = w_galog;
      b.gdn.dt_bias = w_gdt;
      b.gdn.state = 3;
      b.gdn.head_order = FLYX_GDN_HEADS_GROUPED;
      b.gdn.decay = FLYX_GDN_DECAY_LOG;
      blocks.push_back(b);
    }
    if (second_attn) {
      b = {};
      b.kind = FLYX_BLOCK_ATTN;
      b.attn.hidden = kH;
      b.attn.n_heads = kNh;
      b.attn.n_kv = kNkv;
      b.attn.head_dim = kHd;
      b.attn.rot_dim = kRot;
      b.attn.gate = FLYX_GATE_NONE;
      b.attn.theta = 10000.0;
      b.attn.q_b = b.attn.k_b = b.attn.v_b = b.attn.o_b = b.attn.sinks = -1;
      b.attn.norm = make_norm(w2_an);
      b.attn.q_norm = make_norm(w2_qn);
      b.attn.k_norm = make_norm(w2_kn);
      b.attn.q = w2_q;
      b.attn.k = w2_k;
      b.attn.v = w2_v;
      b.attn.o = w2_o;
      b.attn.kv = kv2;
      b.attn.mrope_section[0] = 4;
      b.attn.mrope_section[1] = 6;
      b.attn.mrope_section[2] = 6;
      b.attn.mrope_interleaved = 1;
      attn2 = int(blocks.size());
      blocks.push_back(b);
    }

    desc = {kH, kV, int32_t(weights.size()), int32_t(states.size()), int32_t(blocks.size()),
            weights.data(), states.data(), blocks.data()};
  }

  // A pass of the text model: its layers, the MTP drafter's context, the last row's head.
  std::vector<flyx_node> prefill_program() const {
    std::vector<flyx_node> nodes = {{FLYX_NODE_RUN, 0, 0, 0}};
    if (has_gdn) nodes.push_back({FLYX_NODE_RUN, 11, 0, 0});
    nodes.insert(nodes.end(), {{FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0}});
    if (attn2 >= 0) nodes.push_back({FLYX_NODE_RUN, attn2, 0, 0});
    nodes.insert(nodes.end(), {{FLYX_NODE_CONTEXT, 6, 0, 0}, {FLYX_NODE_RUN, 3, 1, 0}});
    return nodes;
  }
};

}  // namespace flyx::test
