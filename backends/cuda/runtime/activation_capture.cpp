// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/activation_capture.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/prompt_rows.h"

namespace flyx::cuda {

namespace {

size_t align256(size_t bytes) { return size_add(bytes, 255u) & ~size_t(255u); }

size_t rows_bytes(int32_t rows, int32_t width) {
  return align256(size_mul(size_mul(size_t(rows), size_t(width)), sizeof(float)));
}

}  // namespace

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
    hook.in_dim = m->capture.projection(h).in;
    hook.out_dim = m->capture.projection(h).out;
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
