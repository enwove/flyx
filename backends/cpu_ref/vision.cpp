// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder: a stem, attention and MLP blocks, a merge into the language model's width.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu_ref/api.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

struct VisionState {
  std::vector<int32_t> class_segments;
  int rows = 0;
  int width = 0;
  Vec x;
  const int32_t* grid_thw = nullptr;
  int n_grids = 0;
  const int32_t* cu_seqlens = nullptr;
  int n_segs = 0;
};

void run_vision_stem(const RefModel* M, const flyx_vision_stem_block& B, const flyx_vision_input* in,
                     VisionState* vs) {
  if (in->patch_dim != B.in_dim)
    throw std::runtime_error("vision_stem: patch_dim mismatch (" + std::to_string(in->patch_dim) + " vs " +
                             std::to_string(B.in_dim) + ")");
  const int N = in->n_patches, H = B.hidden;
  Vec inp(size_t(N) * size_t(B.in_dim));
  for (size_t i = 0; i < inp.size(); ++i) inp[i] = double(in->patches[i]);
  vs->rows = N;
  vs->width = H;
  vs->x.assign(size_t(N) * size_t(H), 0.0);
  if (B.patch_w2 >= 0) {
    const int half = B.in_dim / 2;
    Vec p0(size_t(N) * size_t(half)), p1(size_t(N) * size_t(half)), y1(size_t(N) * size_t(H));
    for (int r = 0; r < N; ++r) {
      std::copy_n(&inp[size_t(r) * B.in_dim], half, &p0[size_t(r) * half]);
      std::copy_n(&inp[size_t(r) * B.in_dim + half], half, &p1[size_t(r) * half]);
    }
    lin(M, B.patch_w, p0.data(), N, half, H, vs->x.data(), N);
    lin(M, B.patch_w2, p1.data(), N, half, H, y1.data(), N);
    for (size_t i = 0; i < vs->x.size(); ++i) vs->x[i] += y1[i];
  } else {
    lin(M, B.patch_w, inp.data(), N, B.in_dim, H, vs->x.data(), N);
  }
  if (B.patch_b >= 0) add_bias(vs->x.data(), H, M->vec(B.patch_b).data(), N, H);
  if (B.pos_mode == FLYX_VPOS_ADD_FIXED && B.pos_w >= 0) {
    const Vec& pos = M->vec(B.pos_w);
    const int pos_rows = int(pos.size()) / H;
    if (pos_rows <= 0) throw std::runtime_error("vision_stem: pos_w has fewer than H elements");
    for (int r = 0; r < N; ++r) {
      const size_t idx = size_t(r % pos_rows) * H;
      for (int c = 0; c < H; ++c) vs->x[size_t(r) * H + c] += pos[idx + c];
    }
  } else if ((B.pos_mode == FLYX_VPOS_BILINEAR_2D || B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
              B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) &&
             B.pos_w >= 0) {
    const Vec& pos = M->vec(B.pos_w);
    if (B.pos_grid_h <= 0 || B.pos_grid_w <= 0 ||
        size_t(B.pos_grid_h) * size_t(B.pos_grid_w) * size_t(H) > pos.size())
      throw std::runtime_error("vision_stem: pos_grid_h * pos_grid_w exceeds pos_w rows");
    vision_pos_embed_bilinear_add(vs->x.data(), pos.data(), B.pos_grid_h, B.pos_grid_w, H, vs->grid_thw, vs->n_grids,
                                  B.merge_size, B.pos_mode != FLYX_VPOS_BILINEAR_2D,
                                  B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO);
  }
  if (B.cls_token >= 0) {
    vs->class_segments = vision_class_segments(*in);
    vs->cu_seqlens = vs->class_segments.data();
    vs->n_segs = in->n_grids;
    vs->rows = vs->class_segments.back();
    Vec cls = M->vec(B.cls_token);
    if (cls.size() != size_t(H)) throw std::runtime_error("invalid vision class vector");
    if (B.cls_position >= 0) {
      const auto& pos = M->vec(B.cls_position);
      if (pos.size() != cls.size()) throw std::runtime_error("invalid vision class position");
      for (int i = 0; i < H; ++i) cls[i] += pos[i];
    }
    Vec expanded(size_t(vs->rows) * H);
    for (int g = 0; g < vs->n_grids; ++g) {
      const int start = vs->cu_seqlens[g];
      auto dst = expanded.begin() + size_t(start) * H;
      std::copy(cls.begin(), cls.end(), dst);
      std::copy_n(vs->x.data() + size_t(start - g) * H, size_t(vs->cu_seqlens[g + 1] - start - 1) * H, dst + H);
    }
    vs->x.swap(expanded);
  }
  if (B.pre_norm.w >= 0 || B.pre_norm.b >= 0) {
    Vec tmp(static_cast<size_t>(H));
    for (int r = 0; r < vs->rows; ++r) {
      vnorm(M, B.pre_norm, &vs->x[size_t(r) * H], H, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &vs->x[size_t(r) * H]);
    }
  }
}

// x += y, each column times the block's layer scale where it has one (a weight, or -1).
void add_scaled(const RefModel* M, int layer_scale, const Vec& y, int H, VisionState* vs) {
  const double* scale = layer_scale >= 0 ? M->vec(layer_scale).data() : nullptr;
  for (size_t i = 0; i < y.size(); ++i) vs->x[i] += scale ? y[i] * scale[i % size_t(H)] : y[i];
}

void run_vit_attn(const RefModel* M, const flyx_vit_attn_block& B, VisionState* vs) {
  const int N = vs->rows, H = B.hidden, nh = B.n_heads, hd = B.head_dim;
  const int proj_w = nh * hd;
  Vec h(size_t(N) * H);
  for (int r = 0; r < N; ++r) vnorm(M, B.norm, &vs->x[size_t(r) * H], H, &h[size_t(r) * H]);
  Vec Q(size_t(N) * proj_w), K(size_t(N) * proj_w), V(size_t(N) * proj_w);
  if (B.qkv >= 0) {
    Vec qkv(size_t(N) * 3 * proj_w);
    lin(M, B.qkv, h.data(), N, H, 3 * proj_w, qkv.data(), N);
    if (B.qkv_b >= 0) add_bias(qkv.data(), 3 * proj_w, M->vec(B.qkv_b).data(), N, 3 * proj_w);
    for (int r = 0; r < N; ++r) {
      const double* row = &qkv[size_t(r) * 3 * proj_w];
      std::copy_n(row, proj_w, &Q[size_t(r) * proj_w]);
      std::copy_n(row + proj_w, proj_w, &K[size_t(r) * proj_w]);
      std::copy_n(row + 2 * proj_w, proj_w, &V[size_t(r) * proj_w]);
    }
  } else {
    lin(M, B.q, h.data(), N, H, proj_w, Q.data(), N);
    lin(M, B.k, h.data(), N, H, proj_w, K.data(), N);
    lin(M, B.v, h.data(), N, H, proj_w, V.data(), N);
    if (B.q_b >= 0) add_bias(Q.data(), proj_w, M->vec(B.q_b).data(), N, proj_w);
    if (B.k_b >= 0) add_bias(K.data(), proj_w, M->vec(B.k_b).data(), N, proj_w);
    if (B.v_b >= 0) add_bias(V.data(), proj_w, M->vec(B.v_b).data(), N, proj_w);
  }
  if (B.q_norm.w >= 0 || B.k_norm.w >= 0) {
    Vec tmp(static_cast<size_t>(hd));
    for (int r = 0; r < N; ++r) {
      for (int hh = 0; hh < nh; ++hh) {
        if (B.q_norm.w >= 0) {
          vnorm(M, B.q_norm, &Q[(size_t(r) * nh + hh) * hd], hd, tmp.data());
          std::copy(tmp.begin(), tmp.end(), &Q[(size_t(r) * nh + hh) * hd]);
        }
        if (B.k_norm.w >= 0) {
          vnorm(M, B.k_norm, &K[(size_t(r) * nh + hh) * hd], hd, tmp.data());
          std::copy(tmp.begin(), tmp.end(), &K[(size_t(r) * nh + hh) * hd]);
        }
      }
    }
  }
  if (B.rope_mode != FLYX_VROPE_NONE) {
    std::vector<int32_t> ch, cw;
    vision_spatial_coords(vs->grid_thw, vs->n_grids, B.merge_size, &ch, &cw, !vs->class_segments.empty());
    if (int(ch.size()) != N) throw std::runtime_error("vit_attn: grid_thw patch count mismatch");
    for (int r = 0; r < N; ++r)
      for (int hh = 0; hh < nh; ++hh) {
        rope_2d_axial(&Q[(size_t(r) * nh + hh) * hd], ch[size_t(r)], cw[size_t(r)], B.theta, hd, B.rope_mode);
        rope_2d_axial(&K[(size_t(r) * nh + hh) * hd], ch[size_t(r)], cw[size_t(r)], B.theta, hd, B.rope_mode);
      }
  }
  Vec out(size_t(N) * proj_w, 0.0);
  const double scale = 1.0 / std::sqrt(double(hd));
  const int n_segs = vs->n_segs > 0 ? vs->n_segs : 1;
  const int32_t fallback[2] = {0, N};
  if (vs->n_segs > 0 && !vs->cu_seqlens) throw std::runtime_error("vit_attn: n_segs > 0 with null cu_seqlens");
  const int32_t* cu = vs->n_segs > 0 ? vs->cu_seqlens : fallback;
  for (int i = 0; i <= n_segs; ++i) {
    if (cu[i] < 0 || cu[i] > N || (i > 0 && cu[i] < cu[i - 1]))
      throw std::runtime_error("vit_attn: cu_seqlens out of range or non-monotonic");
  }
  if (B.window > 0) {  // each window's rows gathered, attending among themselves, then put back
    if (!vs->class_segments.empty()) throw std::runtime_error("vit_attn: windows beside class rows");
    std::vector<int32_t> order, bounds;
    vision_window_order(vs->grid_thw, vs->n_grids, B.merge_size, B.window, &order, &bounds);
    if (int(order.size()) != N) throw std::runtime_error("vit_attn: grid_thw patch count mismatch");
    Vec q(size_t(N) * proj_w), k(size_t(N) * proj_w), v(size_t(N) * proj_w), o(size_t(N) * proj_w);
    for (int i = 0; i < N; ++i)
      for (auto [from, to] : {std::pair{&Q, &q}, {&K, &k}, {&V, &v}})
        std::copy_n(&(*from)[size_t(order[size_t(i)]) * proj_w], proj_w, &(*to)[size_t(i) * proj_w]);
    for (size_t w = 0; w + 1 < bounds.size(); ++w)
      for (int r = bounds[w]; r < bounds[w + 1]; ++r)
        for (int hh = 0; hh < nh; ++hh)
          attend_range(&q[(size_t(r) * nh + hh) * hd], k.data(), v.data(), bounds[w], bounds[w + 1], nh, hd, hh, scale,
                       &o[(size_t(r) * nh + hh) * hd]);
    for (int i = 0; i < N; ++i)
      std::copy_n(&o[size_t(i) * proj_w], proj_w, &out[size_t(order[size_t(i)]) * proj_w]);
  } else {
    for (int seg = 0; seg < n_segs; ++seg) {
      const int s0 = cu[seg], s1 = cu[seg + 1];
      for (int r = s0; r < s1; ++r)
        for (int hh = 0; hh < nh; ++hh)
          attend_range(&Q[(size_t(r) * nh + hh) * hd], K.data(), V.data(), s0, s1, nh, hd, hh, scale,
                       &out[(size_t(r) * nh + hh) * hd]);
    }
  }
  Vec y(size_t(N) * H);
  lin(M, B.o, out.data(), N, proj_w, H, y.data(), N);
  if (B.o_b >= 0) add_bias(y.data(), H, M->vec(B.o_b).data(), N, H);
  add_scaled(M, B.layer_scale, y, H, vs);
}

void run_vit_mlp(const RefModel* M, const flyx_vit_mlp_block& B, VisionState* vs) {
  const int N = vs->rows, H = B.hidden, I = B.inter;
  Vec h(size_t(N) * H);
  for (int r = 0; r < N; ++r) vnorm(M, B.norm, &vs->x[size_t(r) * H], H, &h[size_t(r) * H]);
  Vec mid(size_t(N) * I);
  lin(M, B.fc1, h.data(), N, H, I, mid.data(), N);
  if (B.fc1_b >= 0) add_bias(mid.data(), I, M->vec(B.fc1_b).data(), N, I);
  if (B.gated) {
    Vec g(size_t(N) * I);
    lin(M, B.gate, h.data(), N, H, I, g.data(), N);
    if (B.gate_b >= 0) add_bias(g.data(), I, M->vec(B.gate_b).data(), N, I);
    for (size_t i = 0; i < mid.size(); ++i) mid[i] = vact(g[i], B.act) * mid[i];
  } else {
    for (double& v : mid) v = vact(v, B.act);
  }
  Vec y(size_t(N) * H);
  lin(M, B.fc2, mid.data(), N, I, H, y.data(), N);
  if (B.fc2_b >= 0) add_bias(y.data(), H, M->vec(B.fc2_b).data(), N, H);
  add_scaled(M, B.layer_scale, y, H, vs);
}

void run_vision_merge(const RefModel* M, const flyx_vision_merge_block& B, VisionState* vs) {
  if (!vs->class_segments.empty()) {
    for (int g = 0; g < vs->n_grids; ++g) {
      const int start = vs->class_segments[g];
      const size_t count = size_t(vs->class_segments[g + 1] - start - 1) * vs->width;
      std::memmove(vs->x.data() + size_t(start - g) * vs->width, vs->x.data() + size_t(start + 1) * vs->width,
                   count * sizeof(double));
    }
    vs->rows -= vs->n_grids;
    vs->x.resize(size_t(vs->rows) * vs->width);
    vs->class_segments.clear();
  }
  const int N = vs->rows, H = B.in_hidden;
  const int m = std::max(1, B.merge_size);
  const int group = m * m;
  if (!B.post_norm && (B.norm.w >= 0 || B.norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(H));
    for (int r = 0; r < N; ++r) {
      vnorm(M, B.norm, &vs->x[size_t(r) * H], H, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &vs->x[size_t(r) * H]);
    }
  }
  int out_rows = N;
  int merged_dim = H;
  Vec cur;
  if (B.merge_mode == FLYX_VMERGE_SPATIAL_CONCAT) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H * group;
    cur = std::move(vs->x);  // already contiguous in spatial-merge order!
  } else if (B.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H * group;
    cur.resize(size_t(out_rows) * merged_dim);
    vision_interleave_blocks(vs->x.data(), out_rows, group, H, cur.data());
  } else if (B.merge_mode == FLYX_VMERGE_AVG_POOL_2D) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H;
    cur.resize(size_t(out_rows) * merged_dim);
    vision_avg_pool_blocks(vs->x.data(), out_rows, group, H, cur.data());
  } else {
    cur = std::move(vs->x);
  }
  if (B.post_norm && (B.norm.w >= 0 || B.norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(merged_dim));
    for (int r = 0; r < out_rows; ++r) {
      vnorm(M, B.norm, &cur[size_t(r) * merged_dim], merged_dim, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &cur[size_t(r) * merged_dim]);
    }
  }
  const bool has_fc1 = B.fc1 >= 0, has_fc2 = B.fc2 >= 0, third = B.fc2_out > 0;
  if (third && !(has_fc1 && has_fc2 && B.fc3 >= 0))
    throw std::runtime_error("vision_merge: a third linear without its first two");
  Vec proj;
  if (has_fc1 && has_fc2) {
    Vec mid(size_t(out_rows) * B.fc1_out);
    lin(M, B.fc1, cur.data(), out_rows, merged_dim, B.fc1_out, mid.data(), out_rows);
    if (B.fc1_b >= 0) add_bias(mid.data(), B.fc1_out, M->vec(B.fc1_b).data(), out_rows, B.fc1_out);
    for (double& v : mid) v = vact(v, B.act);
    const int fc2_out = third ? B.fc2_out : B.out_hidden;  // a third linear after it: fc2's own width
    proj.resize(size_t(out_rows) * fc2_out);
    lin(M, B.fc2, mid.data(), out_rows, B.fc1_out, fc2_out, proj.data(), out_rows);
    if (B.fc2_b >= 0) add_bias(proj.data(), fc2_out, M->vec(B.fc2_b).data(), out_rows, fc2_out);
    if (third) {  // out = out_norm(fc3(act2(fc2(...))))
      for (double& v : proj) v = vact(v, B.act2);
      Vec out(size_t(out_rows) * B.out_hidden);
      lin(M, B.fc3, proj.data(), out_rows, fc2_out, B.out_hidden, out.data(), out_rows);
      if (B.fc3_b >= 0) add_bias(out.data(), B.out_hidden, M->vec(B.fc3_b).data(), out_rows, B.out_hidden);
      proj = std::move(out);
    }
  } else if (has_fc2) {
    proj.resize(size_t(out_rows) * B.out_hidden);
    lin(M, B.fc2, cur.data(), out_rows, merged_dim, B.out_hidden, proj.data(), out_rows);
    if (B.fc2_b >= 0) add_bias(proj.data(), B.out_hidden, M->vec(B.fc2_b).data(), out_rows, B.out_hidden);
  } else if (has_fc1) {
    proj.resize(size_t(out_rows) * B.out_hidden);
    lin(M, B.fc1, cur.data(), out_rows, merged_dim, B.out_hidden, proj.data(), out_rows);
    if (B.fc1_b >= 0) add_bias(proj.data(), B.out_hidden, M->vec(B.fc1_b).data(), out_rows, B.out_hidden);
  } else {
    proj = std::move(cur);
  }
  if (third && (B.out_norm.w >= 0 || B.out_norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(B.out_hidden));
    for (int r = 0; r < out_rows; ++r) {
      vnorm(M, B.out_norm, &proj[size_t(r) * B.out_hidden], B.out_hidden, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &proj[size_t(r) * B.out_hidden]);
    }
  }
  vs->rows = out_rows;
  vs->width = B.out_hidden;
  vs->x = std::move(proj);
}

}  // namespace

// A plan of the vision encoder's blocks, the stem first.
int lower_vision(RefModel* m, const flyx_program& prog, flyx_plan** out) {
  if (prog.max_rows < 1 || prog.n_nodes < 1 || !prog.nodes) return fail("vision program: empty");
  bool has_class = false;
  for (int i = 0; i < prog.n_nodes; ++i) {
    const flyx_node& n = prog.nodes[i];
    if (n.kind != FLYX_NODE_RUN || n.block < 0 || n.block >= int(m->blocks.size()))
      return fail("vision program: invalid node");
    const auto& block = m->block(n.block);
    const int k = block.kind;
    if (k == FLYX_BLOCK_VISION_STEM) {
      has_class = block.vision_stem.cls_token >= 0;
      if (!ops::vision_pos_supported(block.vision_stem.pos_mode, has_class))
        return fail("vision program: unsupported stem position mode");
    }
    if (k == FLYX_BLOCK_VIT_ATTN && !ops::vision_rope_supported(block.vit_attn.rope_mode, has_class))
      return fail("vision program: unsupported attention rotary mode");
    if (k == FLYX_BLOCK_VIT_ATTN && (block.vit_attn.window < 0 || (block.vit_attn.window > 0 && has_class)))
      return fail("vision program: attention windows of no patches or beside class rows");
    if (k == FLYX_BLOCK_VISION_MERGE &&
        (block.vision_merge.fc2_out < 0 ||
         (block.vision_merge.fc2_out > 0 &&
          (block.vision_merge.fc1 < 0 || block.vision_merge.fc2 < 0 || block.vision_merge.fc3 < 0))))
      return fail("vision program: a projector's third linear without its first two");
    if (k == FLYX_BLOCK_VISION_MERGE && !ops::vision_merge_supported(block.vision_merge.merge_mode))
      return fail("vision program: unsupported merge mode");
    if (k < FLYX_BLOCK_VISION_STEM || k > FLYX_BLOCK_VISION_MERGE)
      return fail("vision program: non-vision block kind " + std::to_string(k));
  }
  if (m->block(prog.nodes[0].block).kind != FLYX_BLOCK_VISION_STEM)
    return fail("vision program: must begin with a vision_stem block");
  auto p = std::make_unique<RefPlan>();
  p->m = m;
  p->phase = FLYX_PHASE_VISION;
  p->width = 0;
  p->max_rows = prog.max_rows;
  p->nodes.assign(prog.nodes, prog.nodes + prog.n_nodes);
  *out = reinterpret_cast<flyx_plan*>(p.release());
  return 0;
}

int vision_room(flyx_plan* bp, int32_t* out_patches) {
  RefPlan* p = as_p(bp);
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("vision_room: not a vision plan");
  if (!out_patches) return fail("vision_room: null output");
  *out_patches = p->m->vision_room >= 0 ? p->m->vision_room : INT32_MAX;
  return 0;
}

int encode_vision(flyx_plan* bp, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows) {
  RefPlan* p = as_p(bp);
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("encode_vision: not a vision plan");
  if (!in || !in->patches || in->n_patches <= 0 || in->patch_dim <= 0) return fail("encode_vision: invalid input");
  if (!in->grid_thw || in->n_grids <= 0) return fail("encode_vision: invalid grid_thw");
  if (!out_embeds || out_cap_rows <= 0) return fail("encode_vision: invalid output buffer");
  try {
    int merge_size = 1;
    for (const flyx_node& n : p->nodes) {
      const flyx_block& b = p->m->block(n.block);
      if (b.kind == FLYX_BLOCK_VISION_STEM) merge_size = std::max(merge_size, std::max(1, b.vision_stem.merge_size));
      else if (b.kind == FLYX_BLOCK_VIT_ATTN) merge_size = std::max(merge_size, std::max(1, b.vit_attn.merge_size));
    }
    size_t total_patches = 0;
    for (int g = 0; g < in->n_grids; ++g) {
      const int T = in->grid_thw[g * 3 + 0];
      const int H = in->grid_thw[g * 3 + 1];
      const int W = in->grid_thw[g * 3 + 2];
      if (T <= 0 || H <= 0 || W <= 0 || (H % merge_size) != 0 || (W % merge_size) != 0)
        throw std::runtime_error("encode_vision: grid_thw dimensions invalid or not divisible by merge_size");
      total_patches += size_t(T) * size_t(H) * size_t(W);
    }
    if (total_patches != size_t(in->n_patches))
      throw std::runtime_error("encode_vision: grid_thw total patches != n_patches");
    VisionState vs{};
    vs.grid_thw = in->grid_thw;
    vs.n_grids = in->n_grids;
    vs.cu_seqlens = in->cu_seqlens;
    vs.n_segs = in->n_segs;
    for (const flyx_node& n : p->nodes) {
      const flyx_block& b = p->m->block(n.block);
      switch (b.kind) {
        case FLYX_BLOCK_VISION_STEM: run_vision_stem(p->m, b.vision_stem, in, &vs); break;
        case FLYX_BLOCK_VIT_ATTN: run_vit_attn(p->m, b.vit_attn, &vs); break;
        case FLYX_BLOCK_VIT_MLP: run_vit_mlp(p->m, b.vit_mlp, &vs); break;
        case FLYX_BLOCK_VISION_MERGE: run_vision_merge(p->m, b.vision_merge, &vs); break;
        default: throw std::runtime_error("encode_vision: unsupported block kind " + std::to_string(b.kind));
      }
    }
    if (vs.rows > out_cap_rows) return fail("encode_vision: output buffer too small");
    for (size_t i = 0; i < vs.x.size(); ++i) out_embeds[i] = float(vs.x[i]);
    if (out_rows) *out_rows = vs.rows;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace flyx::backends::cpu_ref
