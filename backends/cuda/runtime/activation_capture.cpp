// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/activation_capture.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/prompt_rows.h"

#include <variant>

namespace flyx::cuda {

namespace {

// The widths of what a hook copies, or why its block has no such projection.
bool capture_hook_dims(const flyx_bmodel* m, const flyx_activation_hook& h, int32_t* in_dim, int32_t* out_dim,
                       std::string* err) {
  if (h.block < 0 || size_t(h.block) >= m->blocks.size()) {
    *err = "capture hook block out of range";
    return false;
  }
  if ((h.want_in != 0 && h.want_in != 1) || (h.want_out != 0 && h.want_out != 1) || (!h.want_in && !h.want_out)) {
    *err = "capture hook want_in/want_out invalid";
    return false;
  }
  if ((h.want_in && !h.in_dst) || (h.want_out && !h.out_dst)) {
    *err = "capture hook missing destination buffer";
    return false;
  }
  const Block& blk = m->blocks[size_t(h.block)];
  if (const auto* g = std::get_if<GdnBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_GDN_QKV: *in_dim = g->hidden; *out_dim = g->gd.C(); return true;
      case FLYX_PROJ_GDN_Z: *in_dim = g->hidden; *out_dim = g->v_width(); return true;
      case FLYX_PROJ_GDN_B: *in_dim = g->hidden; *out_dim = (g->gd.ssm ? 1 : g->gd.updates) * g->gd.nv; return true;
      case FLYX_PROJ_GDN_A:
        if (g->gd.ssm) {
          *err = "SSM block has no a projection";
          return false;
        }
        *in_dim = g->hidden;
        *out_dim = g->gd.nv;
        return true;
      case FLYX_PROJ_GDN_OUT: *in_dim = g->v_width(); *out_dim = g->hidden; return true;
      default: *err = "projection kind does not match GDN block"; return false;
    }
  }
  if (const auto* a = std::get_if<AttnBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_ATTN_Q: *in_dim = a->hidden; *out_dim = a->nh * a->hd; return true;
      case FLYX_PROJ_ATTN_K:
        if (a->kv_shared) {
          *err = "kv_shared attention block has no k projection";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nkv * a->hd;
        return true;
      case FLYX_PROJ_ATTN_V:
        if (a->kv_shared || a->v_from_k) {
          *err = "attention block has no separate v projection";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nkv * a->hd;
        return true;
      case FLYX_PROJ_ATTN_O: *in_dim = a->nh * a->hd; *out_dim = a->hidden; return true;
      case FLYX_PROJ_ATTN_GATE:
        if (!a->gate) {
          *err = "attention block has no output gate";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nh * a->hd;
        return true;
      default: *err = "projection kind does not match attention block"; return false;
    }
  }
  if (const auto* f = std::get_if<MlpBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_MLP_GATE:
        if (f->gateless()) {
          *err = "gateless MLP block has no gate projection";
          return false;
        }
        *in_dim = f->hidden;
        *out_dim = f->inter;
        return true;
      case FLYX_PROJ_MLP_UP: *in_dim = f->hidden; *out_dim = f->inter; return true;
      case FLYX_PROJ_MLP_DOWN: *in_dim = f->inter; *out_dim = f->hidden; return true;
      default: *err = "projection kind does not match MLP block"; return false;
    }
  }
  *err = "capture hook targets unsupported block kind";
  return false;
}

size_t align256(size_t bytes) { return size_add(bytes, 255u) & ~size_t(255u); }

size_t rows_bytes(int32_t rows, int32_t width) {
  return align256(size_mul(size_mul(size_t(rows), size_t(width)), sizeof(float)));
}

}  // namespace

bool validate_capture(const flyx_bmodel* m, const flyx_activation_capture* cap, std::string* err) {
  if (!cap) return true;
  if (cap->n_hooks < 0 || cap->n_positions < 0) {
    *err = "negative capture hook or position count";
    return false;
  }
  if (cap->n_hooks > 0 && !cap->hooks) {
    *err = "capture hooks pointer is null";
    return false;
  }
  if (cap->n_positions > 0 && !cap->positions) {
    *err = "capture positions pointer is null";
    return false;
  }
  for (int32_t i = 0; i < cap->n_positions; ++i) {
    if (cap->positions[i] < 0) {
      *err = "capture position is negative";
      return false;
    }
    if (i > 0 && cap->positions[i] <= cap->positions[i - 1]) {
      *err = "capture positions must be strictly ascending";
      return false;
    }
  }
  for (int32_t i = 0; i < cap->n_hooks; ++i) {
    int32_t in_d = 0, out_d = 0;
    if (!capture_hook_dims(m, cap->hooks[i], &in_d, &out_d, err)) return false;
  }
  return true;
}

PassCapture::~PassCapture() {
  if (seq_) free_capture_scratch(seq_);
}

const CaptureRun* PassCapture::begin(flyx_seq* s, const flyx_activation_capture& cap, const std::vector<int>& bounds) {
  if (cap.n_hooks <= 0 || cap.n_positions <= 0) return nullptr;
  const PositionRange in_pass = positions_in(cap.positions, cap.n_positions, s->position, s->position + bounds.back());
  if (in_pass.count <= 0) return nullptr;
  run_.k_lo = in_pass.first;
  run_.n_matched = in_pass.count;
  std::vector<int32_t> rows(size_t(in_pass.count));
  dst_rows_.resize(rows.size());
  for (int32_t i = 0; i < in_pass.count; ++i) {
    rows[size_t(i)] = cap.positions[in_pass.first + i] - s->position;
    dst_rows_[size_t(i)] = i;
  }
  SubPassRows split = split_rows(rows.data(), in_pass.count, bounds);
  src_rows_ = std::move(split.rows);

  const size_t index_bytes = align256(size_mul(rows.size(), sizeof(int32_t)));
  const size_t bytes = size_add(size_mul(2, index_bytes), add_hooks(s->m, cap));
  uint8_t* const base = static_cast<uint8_t*>(ensure_capture_scratch(s, bytes));
  seq_ = s;
  auto* const src_dev = reinterpret_cast<int32_t*>(base);
  auto* const dst_dev = reinterpret_cast<int32_t*>(base + index_bytes);
  place_hooks(base + 2 * index_bytes);
  for (size_t j = 0; j + 1 < split.first.size(); ++j) {
    const int first = split.first[j];
    run_.subs.push_back({src_dev + first, dst_dev + first, first, split.first[j + 1] - first});
  }
  const size_t sent = rows.size() * sizeof(int32_t);
  CK(cudaMemcpyAsync(src_dev, src_rows_.data(), sent, cudaMemcpyHostToDevice, s->st));
  CK(cudaMemcpyAsync(dst_dev, dst_rows_.data(), sent, cudaMemcpyHostToDevice, s->st));
  return &run_;
}

// The hooks with their places in the caller's buffers; the device bytes they take.
size_t PassCapture::add_hooks(const flyx_bmodel* m, const flyx_activation_capture& cap) {
  size_t bytes = 0;
  run_.hooks.reserve(size_t(cap.n_hooks));
  for (int32_t i = 0; i < cap.n_hooks; ++i) {
    const flyx_activation_hook& h = cap.hooks[i];
    CaptureHookDev hook{};
    hook.block = h.block;
    hook.proj = h.proj;
    std::string checked;  // validate_capture took every hook
    capture_hook_dims(m, h, &hook.in_dim, &hook.out_dim, &checked);
    if (h.want_in) {
      hook.in_host = h.in_dst + size_t(run_.k_lo) * size_t(hook.in_dim);
      bytes = size_add(bytes, rows_bytes(run_.n_matched, hook.in_dim));
    }
    if (h.want_out) {
      hook.out_host = h.out_dst + size_t(run_.k_lo) * size_t(hook.out_dim);
      bytes = size_add(bytes, rows_bytes(run_.n_matched, hook.out_dim));
    }
    run_.by_block[h.block].push_back(run_.hooks.size());
    run_.hooks.push_back(hook);
  }
  return bytes;
}

void PassCapture::place_hooks(uint8_t* at) {
  for (CaptureHookDev& hook : run_.hooks) {
    if (hook.in_host) {
      hook.in_dev = reinterpret_cast<float*>(at);
      at += rows_bytes(run_.n_matched, hook.in_dim);
    }
    if (hook.out_host) {
      hook.out_dev = reinterpret_cast<float*>(at);
      at += rows_bytes(run_.n_matched, hook.out_dim);
    }
  }
}

void PassCapture::read_back() const {
  const auto queue = [&](float* host, const float* dev, int32_t width) {
    if (dev)
      CK(cudaMemcpyAsync(host, dev, size_t(run_.n_matched) * size_t(width) * sizeof(float), cudaMemcpyDeviceToHost,
                         seq_->st));
  };
  for (const CaptureHookDev& hook : run_.hooks) {
    queue(hook.in_host, hook.in_dev, hook.in_dim);
    queue(hook.out_host, hook.out_dev, hook.out_dim);
  }
}

}  // namespace flyx::cuda
