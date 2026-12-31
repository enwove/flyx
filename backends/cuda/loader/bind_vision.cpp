// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder's blocks bound, and where its weights live.
#include "backends/cuda/loader/block_binders.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>

namespace flyx::cuda {

namespace {

VNorm bind_vnorm(WeightLoader& L, const flyx_vnorm& n) {
  expect(!(n.kind == FLYX_NORM_RMS && n.w < 0 && n.b >= 0), "vnorm: RMSNorm with bias requires weight");
  return VNorm{n.kind, n.w >= 0 ? L.vision_vec(n.w) : VisionVec{}, n.b >= 0 ? L.vision_vec(n.b) : VisionVec{},
               float(n.offset), float(n.eps)};
}

}  // namespace

VisionStemBlock vision_stem(WeightLoader& L, const flyx_vision_stem_block& b) {
  VisionStemBlock s;
  s.in_dim = b.in_dim;
  s.hidden = b.hidden;
  expect(s.in_dim > 0 && s.hidden > 0, "vision_stem: non-positive dimensions");
  if (b.patch_w2 >= 0) {
    expect(s.in_dim % 2 == 0, "vision_stem: split patch_w2 requires even in_dim");
    const size_t H = size_t(s.hidden), half = size_t(s.in_dim / 2);
    const std::vector<float> w0 = L.host_f32(b.patch_w);
    const std::vector<float> w1 = L.host_f32(b.patch_w2);
    expect(w0.size() == H * half && w1.size() == H * half, "vision_stem: patch_w / patch_w2 size mismatch");
    std::vector<float> cat(H * size_t(s.in_dim));
    for (size_t r = 0; r < H; ++r) {
      std::memcpy(cat.data() + r * size_t(s.in_dim), w0.data() + r * half, half * sizeof(float));
      std::memcpy(cat.data() + r * size_t(s.in_dim) + half, w1.data() + r * half, half * sizeof(float));
    }
    s.patch_w = L.vision_put(cat);
  } else {
    const std::vector<float> w = L.host_f32(b.patch_w);
    expect(w.size() == size_t(s.hidden) * size_t(s.in_dim), "vision_stem: patch_w size mismatch");
    s.patch_w = L.vision_put(w);
  }
  if (b.patch_b >= 0) s.patch_b = L.vision_vec(b.patch_b);
  s.pos_mode = b.pos_mode;
  s.pos_grid_h = b.pos_grid_h;
  s.pos_grid_w = b.pos_grid_w;
  s.merge_size = std::max(1, int(b.merge_size));
  if (b.pos_w >= 0) {
    const size_t n = WeightLoader::numel(L.t(b.pos_w));
    expect(n % size_t(s.hidden) == 0, "vision_stem: pos_w size not divisible by hidden");
    s.pos_rows = int(n / size_t(s.hidden));
    if (s.pos_mode == FLYX_VPOS_BILINEAR_2D || s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
        s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) {
      expect(s.pos_grid_h > 0 && s.pos_grid_w > 0 &&
                 size_t(s.pos_grid_h) * size_t(s.pos_grid_w) <= size_t(s.pos_rows),
             "vision_stem: pos_grid_h * pos_grid_w exceeds pos_w rows");
    }
    s.pos_w = L.vision_vec(b.pos_w);
  }
  if (b.cls_token >= 0) {
    s.cls_token = L.vision_vec(b.cls_token);
    expect(s.cls_token.bytes() == size_t(s.hidden) * sizeof(float), "vision_stem: invalid class vector");
    if (b.cls_position >= 0) {
      s.cls_position = L.vision_vec(b.cls_position);
      expect(s.cls_position.bytes() == s.cls_token.bytes(), "vision_stem: invalid class position");
    }
  }
  s.pre_norm = bind_vnorm(L, b.pre_norm);
  return s;
}

VitAttnBlock vit_attn(WeightLoader& L, const flyx_vit_attn_block& b) {
  VitAttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.hd = b.head_dim;
  a.rope_mode = b.rope_mode;
  a.theta = b.theta;
  a.merge_size = std::max(1, int(b.merge_size));
  a.window = b.window;
  expect(a.window >= 0, "vit_attn: a window of no patches");
  a.norm = bind_vnorm(L, b.norm);
  a.q_norm = bind_vnorm(L, b.q_norm);
  a.k_norm = bind_vnorm(L, b.k_norm);
  const int pw = a.nh * a.hd;
  int rows = 0;
  if (b.qkv >= 0) {
    a.w_qkv = L.vision_lin(b.qkv);
    rows = a.w_qkv.N;
    if (b.qkv_b >= 0) a.qkv_b = L.vision_vec(b.qkv_b);
  } else {
    a.w_qkv = L.vision_lin_stack({b.q, b.k, b.v}, &rows);
    if (b.q_b >= 0 || b.k_b >= 0 || b.v_b >= 0) {
      std::vector<float> qb(size_t(3 * pw), 0.f);
      auto copy_b = [&](int w, int off) {
        if (w < 0) return;
        const std::vector<float> v = L.host_f32(w);
        expect(int(v.size()) == pw, "vit_attn: q/k/v bias size mismatch");
        std::memcpy(qb.data() + off, v.data(), size_t(pw) * sizeof(float));
      };
      copy_b(b.q_b, 0);
      copy_b(b.k_b, pw);
      copy_b(b.v_b, 2 * pw);
      a.qkv_b = L.vision_put(qb);
    }
  }
  expect(rows == 3 * pw, "vit_attn: qkv projection rows do not match 3 * nh * hd");
  a.w_o = L.vision_lin(b.o);
  if (b.o_b >= 0) a.o_b = L.vision_vec(b.o_b);
  if (b.layer_scale >= 0) a.layer_scale = L.vision_vec(b.layer_scale);
  return a;
}

VitMlpBlock vit_mlp(WeightLoader& L, const flyx_vit_mlp_block& b) {
  VitMlpBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.act = b.act;
  f.gated = b.gated != 0;
  f.norm = bind_vnorm(L, b.norm);
  f.w_fc1 = L.vision_lin(b.fc1);
  if (b.fc1_b >= 0) f.fc1_b = L.vision_vec(b.fc1_b);
  if (f.gated) {
    f.w_gate = L.vision_lin(b.gate);
    if (b.gate_b >= 0) f.gate_b = L.vision_vec(b.gate_b);
  }
  f.w_fc2 = L.vision_lin(b.fc2);
  if (b.fc2_b >= 0) f.fc2_b = L.vision_vec(b.fc2_b);
  if (b.layer_scale >= 0) f.layer_scale = L.vision_vec(b.layer_scale);
  return f;
}

VisionMergeBlock vision_merge(WeightLoader& L, const flyx_vision_merge_block& b) {
  VisionMergeBlock mg;
  mg.in_hidden = b.in_hidden;
  mg.merge_hidden = b.fc1_out;
  mg.out_hidden = b.out_hidden;
  mg.merge_mode = b.merge_mode;
  mg.merge_size = std::max(1, int(b.merge_size));
  mg.act = b.act;
  mg.post_norm = b.post_norm != 0;
  mg.norm = bind_vnorm(L, b.norm);
  const bool exact = b.exact_weights != 0;
  if (b.fc1 >= 0) mg.w_fc1 = L.vision_lin(b.fc1, exact);
  if (b.fc1_b >= 0) mg.fc1_b = L.vision_vec(b.fc1_b);
  if (b.fc2 >= 0) mg.w_fc2 = L.vision_lin(b.fc2, exact);
  if (b.fc2_b >= 0) mg.fc2_b = L.vision_vec(b.fc2_b);
  expect(b.fc2_out >= 0, "vision_merge: a negative fc2_out");
  if (b.fc2_out > 0) {
    expect(b.fc1 >= 0 && b.fc2 >= 0 && b.fc3 >= 0, "vision_merge: a third linear without its first two");
    mg.fc2_out = b.fc2_out;
    mg.act2 = b.act2;
    mg.w_fc3 = L.vision_lin(b.fc3, exact);
    expect(mg.w_fc2.N == mg.fc2_out && mg.w_fc3.K == mg.fc2_out && mg.w_fc3.N == mg.out_hidden,
           "vision_merge: fc2 / fc3 shapes differ from fc2_out and out_hidden");
    if (b.fc3_b >= 0) mg.fc3_b = L.vision_vec(b.fc3_b);
    mg.out_norm = bind_vnorm(L, b.out_norm);
  }
  return mg;
}

int resolve_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram,
                          uint64_t* resident_bytes, std::vector<char>* vision_weights) {
  enum class Linear { none, native_packed, convert, convert_exact };
  std::vector<char> is_vis(size_t(desc.n_weights), 0);
  std::vector<Linear> linear(size_t(desc.n_weights), Linear::none);
  uint64_t padded_bias = 0;
  auto mv = [&](int w) {
    if (w >= 0 && w < desc.n_weights) is_vis[size_t(w)] = 1;
  };
  // exact: held as vision_quant=exact holds it whatever the option (flyx_vision_merge_block::exact_weights)
  auto ml = [&](std::initializer_list<int> ws, bool exact = false) {
    // vision_lin_stack keeps file blocks only when every member of the stack is packable.
    const bool packed = opt.packed_blocks && std::all_of(ws.begin(), ws.end(), [&](int w) {
      const auto* t = w >= 0 && w < desc.n_weights ? desc.weights[w].t : nullptr;
      return t && t->ndim == 2 && blocks_supported(t->dtype, int(t->shape[1]));
    });
    for (int w : ws) {
      if (w < 0 || w >= desc.n_weights) continue;
      mv(w);
      linear[size_t(w)] = packed ? Linear::native_packed : exact ? Linear::convert_exact : Linear::convert;
    }
  };
  auto mn = [&](const flyx_vnorm& n) { mv(n.w), mv(n.b); };
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_VISION_STEM) {
      mv(b.vision_stem.patch_w), mv(b.vision_stem.patch_w2), mv(b.vision_stem.patch_b), mv(b.vision_stem.pos_w),
          mv(b.vision_stem.cls_token);
      if (b.vision_stem.cls_token >= 0) mv(b.vision_stem.cls_position);
      mn(b.vision_stem.pre_norm);
    } else if (b.kind == FLYX_BLOCK_VIT_ATTN) {
      // Separate Q/K/V biases are uploaded as one vector, with missing lanes zero-filled.
      if (b.vit_attn.qkv < 0) {
        ml({b.vit_attn.q, b.vit_attn.k, b.vit_attn.v});
        const int biases = int(b.vit_attn.q_b >= 0) + int(b.vit_attn.k_b >= 0) + int(b.vit_attn.v_b >= 0);
        if (biases) padded_bias += uint64_t(3 - biases) * b.vit_attn.n_heads * b.vit_attn.head_dim * sizeof(float);
      } else {
        ml({b.vit_attn.qkv});
      }
      mn(b.vit_attn.norm), mn(b.vit_attn.q_norm), mn(b.vit_attn.k_norm);
      ml({b.vit_attn.o});
      mv(b.vit_attn.qkv_b), mv(b.vit_attn.q_b), mv(b.vit_attn.k_b), mv(b.vit_attn.v_b), mv(b.vit_attn.o_b),
          mv(b.vit_attn.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VIT_MLP) {
      mn(b.vit_mlp.norm);
      ml({b.vit_mlp.fc1}), ml({b.vit_mlp.gate}), ml({b.vit_mlp.fc2});
      mv(b.vit_mlp.fc1_b), mv(b.vit_mlp.gate_b), mv(b.vit_mlp.fc2_b), mv(b.vit_mlp.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VISION_MERGE) {
      mn(b.vision_merge.norm);
      const bool exact = b.vision_merge.exact_weights != 0;
      ml({b.vision_merge.fc1}, exact), ml({b.vision_merge.fc2}, exact);
      mv(b.vision_merge.fc1_b), mv(b.vision_merge.fc2_b);
      if (b.vision_merge.fc2_out > 0)
        ml({b.vision_merge.fc3}, exact), mv(b.vision_merge.fc3_b), mn(b.vision_merge.out_norm);
    }
  }
  uint64_t llm = 0, vis = padded_bias;
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_tensor_view* t = desc.weights[i].t;
    if (!t) continue;
    if (!is_vis[size_t(i)]) {
      llm += t->nbytes;
      continue;
    }
    uint64_t nb = WeightLoader::numel(t) * sizeof(float);  // stem, biases and norms are uploaded as float
    if (linear[size_t(i)] != Linear::none && t->ndim == 2) {
      const size_t rows = size_t(t->shape[0]), cols = size_t(t->shape[1]);
      if (linear[size_t(i)] == Linear::native_packed) {
        const auto lo = blocks_layout(t->dtype);
        nb = rows * (cols / lo.values) * (lo.stride + lo.scales * sizeof(uint16_t));
      } else if (t->dtype == FLYX_DT_NVFP4 || t->dtype == FLYX_DT_GGML_NVFP4) {
        nb = rows * (cols / 2 + cols / 16 + sizeof(float));
      } else if (linear[size_t(i)] == Linear::convert_exact) {
        nb = rows * cols * sizeof(uint16_t);
      } else if (opt.vision_quant == FLYX_VISION_QUANT_Q8) {
        nb = VisionQuantLayout::q8(rows, cols).bytes();
      } else if (opt.vision_quant == FLYX_VISION_QUANT_NVFP4) {
        nb = VisionQuantLayout::nvfp4(rows, cols).bytes();
      } else {
        nb = rows * cols * sizeof(uint16_t);
      }
    }
    vis += nb;
  }
  if (vision_weights) *vision_weights = std::move(is_vis);
  int placement = opt.vision;
  if (placement == FLYX_VISION_DEV_AUTO) {
    const bool roomy = free_vram >= llm && free_vram - llm >= vis &&
                       free_vram - llm - vis >= uint64_t(8) * 1000000000;
    placement = vis && roomy ? FLYX_VISION_DEV_GPU : FLYX_VISION_DEV_DISK;
  }
  if (resident_bytes) *resident_bytes = placement == FLYX_VISION_DEV_GPU ? vis : 0;
  return placement;
}

}  // namespace flyx::cuda
