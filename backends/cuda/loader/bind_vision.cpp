// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder's blocks bound, and where its weights live.
#include "backends/cuda/loader/block_binders.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "ops/dtype/ref.h"

namespace flyx::cuda {

namespace {

// A file's tensor as the encoder takes it; its name, which a tensor need not have, is read for the error alone.
void expect_of(const flyx_tensor_view& t, bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string(t.name ? t.name : "a vision weight") + ": " + what);
}

// How weights ws, one below the other, are held as one linear; no plane is made yet.  The file's GGML blocks and NVFP4
// planes stay as they are.  Other values become Q8_0 blocks or NVFP4 planes where vision_quant says so, else BF16.
VisionLin vision_lin_form(const flyx_weight* weights, const std::vector<int>& ws, const BackendOptions& opt,
                          bool exact) {
  const flyx_weight& first = weights[ws[0]];
  const auto in_blocks = [&](int w) {
    const flyx_tensor_view& t = *weights[w].t;
    return opt.packed_blocks && t.ndim == 2 && blocks_supported(t.dtype, int(t.shape[1]));
  };
  const auto in_nvfp4 = [&](int w) {
    return weights[w].t->dtype == FLYX_DT_NVFP4 || weights[w].t->dtype == FLYX_DT_GGML_NVFP4;
  };
  const bool blocks = std::all_of(ws.begin(), ws.end(), in_blocks), nvfp4 = !blocks && in_nvfp4(ws[0]);

  VisionLin l;
  l.on_host = opt.vision == FLYX_VISION_DEV_HOST;
  l.on_disk = opt.vision == FLYX_VISION_DEV_DISK;
  l.K = l.K_pad = int(first.t->shape[1]);
  for (int w : ws) {
    const flyx_tensor_view& t = *weights[w].t;
    expect_of(t, t.ndim == 2 && t.shape[1] == first.t->shape[1], "vision linear shape mismatch");
    expect_of(t, blocks || in_nvfp4(w) == nvfp4, "mixed weight formats in vision stack");
    expect_of(t, (!blocks && !nvfp4) || weights[w].activations == first.activations,
              "mixed activation rounding in vision stack");
    l.N += int(t.shape[0]);
  }
  const auto quantize = [&](VisionLin::Form form, int group) {
    l.form = form;
    l.quantized = true;
    l.K_pad = (l.K + group - 1) / group * group;
  };
  if (blocks) {
    l.form = VisionLin::Form::blocks;
    for (size_t i = 0, end = 0; i < ws.size(); i = end) {
      end = stack_run_end(i, ws.size(), [](size_t) { return true; }, [&](size_t j) { return weights[ws[j]].t->dtype; });
      int rows = 0;
      for (size_t j = i; j < end; ++j) rows += int(weights[ws[j]].t->shape[0]);
      l.w.blk.push_back(block_mat(nullptr, nullptr, weights[ws[i]].t->dtype, rows, first.activations));
    }
  } else if (nvfp4) {
    expect_of(*first.t, l.K % 32 == 0, "NVFP4 K must be a multiple of 32");
    l.form = VisionLin::Form::nvfp4;
    l.a4 = first.activations == FLYX_ACT_NVFP4_BF16;
  } else if (!exact && opt.vision_quant == FLYX_VISION_QUANT_Q8) {
    quantize(VisionLin::Form::blocks, 32);
    l.w.blk.push_back(block_mat(nullptr, nullptr, FLYX_DT_GGML_Q8_0, l.N, FLYX_ACT_Q8));
  } else if (!exact && opt.vision_quant == FLYX_VISION_QUANT_NVFP4) {
    quantize(VisionLin::Form::nvfp4, 64);
  } else {
    l.form = VisionLin::Form::bf16;
  }
  return l;
}

// Row r of a matrix v of K columns as float32, times g (its weight's scale_of).
void float_row(const flyx_tensor_view* v, double g, size_t r, size_t K, float* out) {
  if (v->dtype == FLYX_DT_BF16 && g == 1) {
    const auto* in = static_cast<const uint16_t*>(v->data) + r * K;
    for (size_t k = 0; k < K; ++k) {
      const uint32_t u = uint32_t(in[k]) << 16;
      std::memcpy(out + k, &u, 4);
    }
  } else if (v->dtype == FLYX_DT_F32 && g == 1) {
    std::memcpy(out, static_cast<const float*>(v->data) + r * K, K * sizeof(float));
  } else {
    for (size_t k = 0; k < K; ++k) out[k] = static_cast<float>(ops::load(v, r * K + k) * g);
  }
}

// A run's planes while the loader fills them, in host memory it made.
uint8_t* payloads(const BlockMat& run) { return const_cast<uint8_t*>(run.data); }
uint16_t* scales(const BlockMat& run) { return const_cast<uint16_t*>(run.scales); }

VNorm bind_vnorm(WeightLoader& L, const flyx_vnorm& n) {
  expect(!(n.kind == FLYX_NORM_RMS && n.w < 0 && n.b >= 0), "vnorm: RMSNorm with bias requires weight");
  return VNorm{n.kind, n.w >= 0 ? L.vision_vec(n.w) : VisionVec{}, n.b >= 0 ? L.vision_vec(n.b) : VisionVec{},
               float(n.offset), float(n.eps)};
}

}  // namespace

VisionVec WeightLoader::vision_put(const std::vector<float>& values) {
  if (values.empty()) return {};
  const size_t bytes = values.size() * sizeof(float);
  if (m_->opt.vision == FLYX_VISION_DEV_DISK) {
    const uint64_t off = m_->vision_disk.append(values.data(), bytes);
    m_->vision_disk_bytes += bytes;
    return VisionVec{nullptr, values.size(), false, true, off};
  }
  if (m_->opt.vision == FLYX_VISION_DEV_HOST) {
    float* p = m_->host_pinned<float>(values.size());
    std::memcpy(p, values.data(), bytes);
    m_->vision_host_bytes += bytes;
    return VisionVec{p, values.size(), true, false, 0};
  }
  float* p = put(values);
  m_->vision_dev_bytes += bytes;
  return VisionVec{p, values.size(), false, false, 0};
}

VisionLin WeightLoader::vision_lin_stack(const std::vector<int>& ws, bool exact) {
  if (ws.empty()) return {};
  VisionLin l = vision_lin_form(desc_.weights, ws, m_->opt, exact);
  if (!l.offloaded() && !l.quantized) {  // the file's own values, straight to the device
    if (l.form == VisionLin::Form::bf16) l.w.w = stack(ws);
    else l.w = lin_stack(ws);
    m_->vision_dev_bytes += l.bytes();
    return l;
  }
  // Filled in host memory: where the planes stay, or on their way to the disk or the device.
  std::vector<uint8_t> passing(l.on_host ? 0 : l.stored_bytes());
  uint8_t* next = passing.data();
  l.each_plane([&](auto*& plane, size_t bytes) {
    VisionLin::point(plane, l.on_host ? m_->host_pinned<uint8_t>(bytes)
                                      : std::exchange(next, next + vision_align(bytes)));
  });
  fill_vision_lin(ws, l);
  if (l.on_host) {
    m_->vision_host_bytes += l.bytes();
  } else if (l.on_disk) {
    l.disk_off = m_->vision_disk.append(passing.data(), passing.size());
    l.each_plane([](auto*& plane, size_t) { plane = nullptr; });
    m_->vision_disk_bytes += passing.size();
  } else {
    l.each_plane([&](auto*& plane, size_t bytes) {
      auto* on_device = m_->alloc<uint8_t>(bytes);
      upload(on_device, plane, bytes);
      VisionLin::point(plane, on_device);
    });
    m_->vision_dev_bytes += l.bytes();
  }
  return l;
}

void WeightLoader::fill_vision_lin(const std::vector<int>& ws, const VisionLin& l) {
  if (l.form == VisionLin::Form::blocks) blocks_init();
  const size_t K = size_t(l.K);
  size_t run = 0, row = 0;  // where the next weight's rows go: the run of blocks, the row in it (or in the linear)
  for (int w : ws) {
    const size_t rows = size_t(t(w)->shape[0]);
    if (l.quantized) {
      quantize_vision_rows(w, l, row);
    } else if (l.form == VisionLin::Form::bf16) {
      lay_weight(w, StackForm::dense, {}, {{reinterpret_cast<uint8_t*>(l.w.w + row * K)}}, /*host=*/true);
    } else if (l.form == VisionLin::Form::nvfp4) {
      const RowPlanes planes{{l.w.q, l.w.s, reinterpret_cast<uint8_t*>(l.w.rs)}};
      lay_weight(w, StackForm::fp4, {}, planes.past(quant_row_planes(DraftQuant::kNvfp4, K), row), /*host=*/true);
    } else {
      const BlockMat& to = l.w.blk[run];
      const RowPlanes planes{{payloads(to), reinterpret_cast<uint8_t*>(scales(to))}};
      lay_weight(w, StackForm::blocks, {}, planes.past(block_rows(to.dtype, K).row, row), /*host=*/true);
      if (row + rows == size_t(to.rows)) {
        ++run;
        row = 0;
        continue;
      }
    }
    row += rows;
  }
}

void WeightLoader::quantize_vision_rows(int w, const VisionLin& l, size_t first) {
  const auto* v = t(w);
  expect_of(*v, numbers(v), "unsupported vision weight dtype");
  const double g = scale_of(w);
  const size_t K = size_t(l.K), wide = size_t(l.K_pad);
  parallel_rows(size_t(v->shape[0]), [&](size_t a, size_t e) {
    std::vector<float> row(K);
    for (size_t r = a; r < e; ++r) {
      const size_t to = first + r;
      float_row(v, g, r, K, row.data());
      if (l.form == VisionLin::Form::nvfp4) {
        ops::quantize_row_nvfp4(row.data(), l.K, l.K_pad, l.w.q + to * (wide / 2), l.w.s + to * (wide / 16),
                                l.w.rs + to);
      } else {
        const BlockMat& q8 = l.w.blk[0];
        ops::quantize_row_q8_0(row.data(), l.K, l.K_pad, payloads(q8) + to * wide, scales(q8) + to * (wide / 32));
      }
    }
  });
}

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
  if (b.qkv >= 0) {
    a.w_qkv = L.vision_lin(b.qkv);
    if (b.qkv_b >= 0) a.qkv_b = L.vision_vec(b.qkv_b);
  } else {
    a.w_qkv = L.vision_lin_stack({b.q, b.k, b.v});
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
  expect(a.w_qkv.N == 3 * pw, "vit_attn: qkv projection rows do not match 3 * nh * hd");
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

int auto_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram) {
  // The encoder's weights, each counted once: a linear's as it is held, the others as float32.
  std::vector<char> counted(size_t(desc.n_weights), 0);
  uint64_t vision = 0;
  const auto count = [&](int w) {
    return w >= 0 && w < desc.n_weights && desc.weights[w].t && !std::exchange(counted[size_t(w)], 1);
  };
  const auto vec = [&](int w) {
    if (count(w)) vision += WeightLoader::numel(desc.weights[w].t) * sizeof(float);
  };
  const auto vnorm = [&](const flyx_vnorm& n) { vec(n.w), vec(n.b); };
  const auto lin = [&](const std::vector<int>& ws, bool exact = false) {
    if (std::count_if(ws.begin(), ws.end(), count) == std::ptrdiff_t(ws.size()))
      vision += vision_lin_form(desc.weights, ws, opt, exact).bytes();
  };
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_VISION_STEM) {
      const auto& s = b.vision_stem;
      vec(s.patch_w), vec(s.patch_w2), vec(s.patch_b), vec(s.pos_w), vec(s.cls_token);
      if (s.cls_token >= 0) vec(s.cls_position);
      vnorm(s.pre_norm);
    } else if (b.kind == FLYX_BLOCK_VIT_ATTN) {
      const auto& a = b.vit_attn;
      if (a.qkv < 0) {  // the three biases one vector, zeros where one is missing
        lin({a.q, a.k, a.v});
        const int biases = count(a.q_b) + count(a.k_b) + count(a.v_b);
        if (biases) vision += 3 * uint64_t(a.n_heads) * uint64_t(a.head_dim) * sizeof(float);
      } else {
        lin({a.qkv});
        vec(a.qkv_b);
      }
      vnorm(a.norm), vnorm(a.q_norm), vnorm(a.k_norm);
      lin({a.o});
      vec(a.o_b), vec(a.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VIT_MLP) {
      const auto& f = b.vit_mlp;
      vnorm(f.norm);
      lin({f.fc1}), lin({f.gate}), lin({f.fc2});
      vec(f.fc1_b), vec(f.gate_b), vec(f.fc2_b), vec(f.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VISION_MERGE) {
      const auto& g = b.vision_merge;
      const bool exact = g.exact_weights != 0;
      vnorm(g.norm);
      lin({g.fc1}, exact), lin({g.fc2}, exact);
      vec(g.fc1_b), vec(g.fc2_b);
      if (g.fc2_out > 0) lin({g.fc3}, exact), vec(g.fc3_b), vnorm(g.out_norm);
    }
  }
  uint64_t others = 0;
  for (int i = 0; i < desc.n_weights; ++i)
    if (desc.weights[i].t && !counted[size_t(i)]) others += desc.weights[i].t->nbytes;
  const uint64_t to_spare = uint64_t(8) * 1000000000;
  return vision && free_vram >= others + vision + to_spare ? FLYX_VISION_DEV_GPU : FLYX_VISION_DEV_DISK;
}

}  // namespace flyx::cuda
