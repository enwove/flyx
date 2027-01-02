// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "backends/common/abi_checks.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

// A linear of weight `wi` as the engine runs it, its inputs rounded as the weight says (Inputs).  This reference
// computes some layers a row at a time: `gemm_rows` are the rows the engine's GEMM takes together (the pass's, for a
// layer it runs over the whole pass).  This backend lowers no wide rounds (a round has at most FLYX_MAX_ROWS rows):
// more rows than that are a prefill pass's.
using Product = void (*)(const double* x, int rows, int K, const flyx_tensor_view* w, int N, double* y);
Product product(const RefModel* M, int wi, int gemm_rows) {
  const bool long_pass = gemm_rows > FLYX_MAX_ROWS;
  switch (M->inputs[size_t(wi)]) {
    case Inputs::kExact: return ops::linear;
    case Inputs::kBf16: return ops::linear_a16;
    case Inputs::kBinary16: return ops::linear_a16h;
    case Inputs::kQ8: return ops::linear_a8;
    case Inputs::kMxfp8: return ops::linear_amxfp8;
    case Inputs::kMxfp8Q8: return long_pass ? ops::linear_amxfp8 : ops::linear_a8;
    case Inputs::kNvfp4Bf16: return long_pass ? ops::linear_a4 : ops::linear_a16;
  }
  throw std::logic_error("a weight's inputs of no kind");
}

}  // namespace

void lin(const RefModel* M, int wi, const double* x, int rows, int K, int N, double* y, int gemm_rows) {
  const flyx_tensor_view* w = M->w(wi);
  if (const auto i8 = M->i8_block.find(wi); i8 != M->i8_block.end() && gemm_rows > FLYX_MAX_ROWS)
    return ops::linear_a8_groups(x, rows, K, i8->second, N, y, 256);
  product(M, wi, gemm_rows)(x, rows, K, w, N, y);
}

void lin_expert(const RefModel* M, int wi, int e, const double* x, int K, int N, double* y, int gemm_rows) {
  flyx_tensor_view slice = *M->w(wi);
  slice.ndim = 2;
  slice.shape[0] = N;
  slice.shape[1] = K;
  slice.data = static_cast<const double*>(slice.data) + size_t(e) * size_t(N) * size_t(K);
  slice.nbytes = uint64_t(N) * uint64_t(K) * sizeof(double);
  product(M, wi, gemm_rows)(x, 1, K, &slice, N, y);
}

void lora(const RefModel* M, const flyx_lora& l, const double* x, int rows, int K, int N, double* y) {
  if (l.rank <= 0) return;
  if (M->packed_lora.count(l.a)) {
    ops::linear_lora_packed(x, rows, K, M->w(l.a), M->w(l.b), l.rank, l.rank8 > 0 ? M->w(l.a8) : nullptr,
                                  l.rank8 > 0 ? M->w(l.b8) : nullptr, l.rank8, l.scale, N, y);
  } else {
    ops::linear_lora(x, rows, K, M->w(l.a), M->w(l.b), l.rank, l.scale, N, y);
  }
}

void norm(const RefModel* M, const flyx_norm& n, const double* x, int len, double* y) {
  if (n.w < 0) {
    if (x != y) std::copy_n(x, len, y);
    return;
  }
  ops::rmsnorm(x, M->vec(n.w).data(), len, n.eps, n.offset, y);
}

void vnorm(const RefModel* M, const flyx_vnorm& n, const double* x, int len, double* y) {
  if (n.w < 0 && n.b < 0) {
    if (y != x) std::copy(x, x + len, y);
    return;
  }
  const double* w = n.w >= 0 ? M->vec(n.w).data() : nullptr;
  const double* b = n.b >= 0 ? M->vec(n.b).data() : nullptr;
  if (n.kind == FLYX_NORM_LAYER) {
    ops::layernorm(x, w, b, len, n.eps, y);
  } else {
    if (!w) throw std::runtime_error("vnorm: RMSNorm with bias requires weight");
    ops::rmsnorm(x, w, len, n.eps, n.offset, y);
    if (b)
      for (int i = 0; i < len; ++i) y[i] += b[i];
  }
}

void prep_head(const RefModel* M, const flyx_attn_block& B, const flyx_norm& n, const double* x, int pos,
               double* y, const int32_t* pos_3d) {
  const double* w = n.w < 0 ? nullptr : M->vec(n.w).data();
  if (B.rope_kind == FLYX_ROPE_PROPORTIONAL) {  // the whole head's halves, pairs past rot_dim / 2 not turned
    if (w) ops::rmsnorm(x, w, B.head_dim, n.eps, n.offset, y);
    else if (y != x) std::copy(x, x + B.head_dim, y);
    ops::rope_proportional(y, pos, B.theta, B.head_dim, B.rot_dim);
    return;
  }
  if (B.rope_kind == FLYX_ROPE_INTERLEAVED) {  // adjacent dims as pairs (llama.cpp's GGUF q and k rows)
    if (w) ops::rmsnorm(x, w, B.head_dim, n.eps, n.offset, y);
    else if (y != x) std::copy(x, x + B.head_dim, y);
    ops::rope_interleaved(y, pos, B.theta, B.rot_dim);
    return;
  }
  if (pos_3d && abi_checks::has_mrope(B)) {
    ops::prep_head_3d(x, w, B.head_dim, n.eps, n.offset, pos_3d[0], pos_3d[1], pos_3d[2], B.theta, B.rot_dim,
                            B.mrope_section, B.mrope_interleaved != 0, y, B.yarn);
  } else {
    ops::prep_head(x, w, B.head_dim, n.eps, n.offset, pos, B.theta, B.rot_dim, y, B.yarn);
  }
}

void embed_rows(RefSeq* s, const flyx_embed_block& e, const int32_t* ids, int n, Vec* x, bool residual16,
                bool raw) {
  const auto* E = s->m->w(e.table);
  const int H = e.hidden;
  x->assign(size_t(n) * H, 0.0);
  for (int r = 0; r < n; ++r) {
    double* row = &(*x)[size_t(r) * H];
    auto ov = s->embed_override.find(r);
    if (ov != s->embed_override.end()) {
      for (int c = 0; c < H; ++c)
        row[c] = residual16 ? ops::round_bf16(double(ov->second[c])) : double(ov->second[c]);
    } else {
      const double scale = embed_scale(e);
      for (int c = 0; c < H; ++c) row[c] = load(E, size_t(ids[r]) * H + c) * scale;
      if (e.has_norm && !raw) norm(s->m, e.norm, row, H, row);
      if (residual16)
        for (int c = 0; c < H; ++c) row[c] = ops::round_bf16(row[c]);  // a table the file has in float32
    }
  }
}

void per_layer_inputs(RefSeq* s, const flyx_per_layer_input_block& B) {
  const auto* M = s->m;
  const int H = B.hidden, W = B.layers * B.dim;
  const auto* T = M->w(B.table);
  s->pli.assign(size_t(s->rows) * size_t(W), 0.0);
  Vec y(static_cast<size_t>(W)), table(static_cast<size_t>(W));
  for (int r = 0; r < s->rows; ++r) {
    const int t = s->tok[size_t(r)];
    if (t < 0 || t >= B.vocab) throw std::runtime_error("per-layer inputs: a token outside their table");
    lin(M, B.proj, &s->x[size_t(r) * H], 1, H, W, y.data(), s->rows);
    for (double& v : y) v *= double(B.proj_scale);
    for (int j = 0; j < W; ++j) table[size_t(j)] = load(T, size_t(t) * W + size_t(j));
    ops::per_layer_input_row(y.data(), table.data(), B.layers, B.dim, M->vec(B.norm.w).data(), B.norm.offset,
                                   B.norm.eps, double(B.table_scale), double(B.mix), &s->pli[size_t(r) * size_t(W)]);
  }
}

int capture_slot(const flyx_activation_capture* cap, int32_t abs_pos) {
  if (!cap || cap->n_positions <= 0 || !cap->positions) return -1;
  const int32_t* end = cap->positions + cap->n_positions;
  const int32_t* it = std::lower_bound(cap->positions, end, abs_pos);
  return (it != end && *it == abs_pos) ? static_cast<int>(it - cap->positions) : -1;
}

bool block_has_capture(const flyx_activation_capture* cap, int block_idx) {
  if (!cap || block_idx < 0) return false;
  for (int32_t i = 0; i < cap->n_hooks; ++i)
    if (cap->hooks[i].block == block_idx) return true;
  return false;
}

void capture_write(const flyx_activation_capture* cap, int block_idx, int proj, bool is_out, int slot,
                   const double* src, int dim) {
  if (!cap || slot < 0 || block_idx < 0) return;
  for (int32_t i = 0; i < cap->n_hooks; ++i) {
    const flyx_activation_hook& h = cap->hooks[i];
    if (h.block != block_idx || h.proj != proj) continue;
    float* dst = is_out ? (h.want_out ? h.out_dst : nullptr) : (h.want_in ? h.in_dst : nullptr);
    if (!dst) continue;
    float* row = dst + size_t(slot) * size_t(dim);
    for (int d = 0; d < dim; ++d) row[d] = static_cast<float>(src[d]);
  }
}

}  // namespace flyx::backends::cpu_ref
