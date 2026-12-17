// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/draft_experts.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/working_set.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/quantize.h"

namespace flyx::cuda {

namespace {

std::vector<int> experts_of(const flyx_moe_block& f) {
  return f.gate_up < 0 ? std::vector<int>{f.gate, f.up, f.down} : std::vector<int>{f.gate_up, f.down};
}

bool ggml_blocks(int dtype) {
  return flyx_block_values(dtype) > 0 && dtype != FLYX_DT_GGML_NVFP4 && dtype != FLYX_DT_GGML_MXFP4;
}

// Bits a value of a GGML block type takes.
double bits_of(int dtype) { return 8.0 * flyx_block_bytes(dtype) / flyx_block_values(dtype); }

float f16(uint16_t bits) { return float(ops::ggml::half(bits)); }

}  // namespace

void decode_row(int dtype, const uint8_t* row, size_t K, float* out) {
  namespace g = ops::ggml;
  // The K-quants and Q8_0 a block at a time in float: every product below is exact in float (a binary16 scale's 11
  // bits times a 6- or 8-bit scale and a code of at most 6), so the one rounding left, the last, is the float64
  // reference's value rounded once to float.  Other types go through that reference value by value.
  const size_t blocks = K / size_t(flyx_block_values(dtype));
  if (dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_Q5_K) {
    const bool five = dtype == FLYX_DT_GGML_Q5_K;
    for (size_t b = 0; b < blocks; ++b, out += 256) {
      const uint8_t* p = row + b * size_t(flyx_block_bytes(dtype));
      uint16_t d16, m16;
      std::memcpy(&d16, p, 2), std::memcpy(&m16, p + 2, 2);
      const float d = f16(d16), dmin = f16(m16);
      const uint8_t* scales = p + 4;
      const uint8_t* qh = five ? p + 16 : nullptr;
      const uint8_t* qs = five ? p + 48 : p + 16;
      for (int grp = 0; grp < 8; ++grp) {
        int sc, mn;
        g::k_scale_min(scales, grp, &sc, &mn);
        const float a = d * float(sc), m = dmin * float(mn);
        for (int l = 0; l < 32; ++l) {
          int code = (qs[grp / 2 * 32 + l] >> (4 * (grp % 2))) & 15;
          if (five) code |= ((qh[l] >> grp) & 1) << 4;
          out[32 * grp + l] = a * float(code) - m;
        }
      }
    }
    return;
  }
  if (dtype == FLYX_DT_GGML_Q6_K) {
    for (size_t b = 0; b < blocks; ++b, out += 256) {
      const uint8_t* p = row + b * 210;
      const uint8_t *ql = p, *qh = p + 128;
      const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
      uint16_t d16;
      std::memcpy(&d16, p + 208, 2);
      const float d = f16(d16);
      for (int j = 0; j < 256; ++j) {
        const int part = j / 128, grp = j % 128 / 32, l = j % 32;
        const int low = (ql[part * 64 + grp % 2 * 32 + l] >> (grp / 2 * 4)) & 15;
        const int high = (qh[part * 32 + l] >> (grp * 2)) & 3;
        out[j] = d * float(sc[j / 16]) * float((low | high << 4) - 32);
      }
    }
    return;
  }
  if (dtype == FLYX_DT_GGML_Q8_0) {
    for (size_t b = 0; b < blocks; ++b, out += 32) {
      const uint8_t* p = row + b * 34;
      uint16_t d16;
      std::memcpy(&d16, p, 2);
      const float d = f16(d16);
      for (int j = 0; j < 32; ++j) out[j] = d * float(int8_t(p[2 + j]));
    }
    return;
  }
  for (size_t k = 0; k < K; ++k) out[k] = float(g::value(dtype, row, k));
}

DraftExperts::~DraftExperts() {
  for (int i = 0; i < tensors; ++i) hold_view_source(&views[size_t(i)], nullptr);
}

uint64_t DraftExperts::release_blocks() {
  uint64_t freed = 0;
  for (size_t i = 0; i < bytes.size(); ++i) {
    freed += bytes[i].size();
    std::vector<uint8_t>().swap(bytes[i]);
    views[i].data = nullptr;
  }
  return freed;
}

void requantize(const flyx_tensor_view& src, int dtype, uint8_t* out, size_t threads) {
  if (!ops::quantize_supported(dtype)) throw std::invalid_argument("requantize: not a type quantize_block writes");
  const size_t rows = size_t(src.shape[0]) * size_t(src.shape[1]), K = size_t(src.shape[2]);
  const int per_src = flyx_block_values(src.dtype);
  if (per_src <= 0 || K % size_t(per_src) || K % ops::kQuantBlockValues || !src.data)
    throw std::invalid_argument("requantize: rows of a GGML block type, a multiple of 256 values each");
  const size_t per_row = K / ops::kQuantBlockValues, row_bytes = per_row * size_t(flyx_block_bytes(dtype));
  const size_t src_row = K / size_t(flyx_block_values(src.dtype)) * size_t(flyx_block_bytes(src.dtype));
  const auto* in = static_cast<const uint8_t*>(src.data);
  std::atomic<size_t> next{0};
  std::mutex failed_mu;
  std::exception_ptr failed;
  auto run = [&] {
    try {
      std::vector<float> x(K);
      for (size_t r; (r = next.fetch_add(1)) < rows;) {
        decode_row(src.dtype, in + r * src_row, K, x.data());
        for (size_t b = 0; b < per_row; ++b)
          ops::quantize_block(dtype, x.data() + b * ops::kQuantBlockValues,
                              out + r * row_bytes + b * size_t(flyx_block_bytes(dtype)));
      }
    } catch (...) {
      next.store(rows);  // the others stop at their next row
      std::lock_guard lock(failed_mu);
      if (!failed) failed = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  try {
    pool.reserve(threads > 1 ? threads - 1 : 0);
    for (size_t t = 1; t < threads; ++t) pool.emplace_back(run);
  } catch (...) {
    // No more threads (std::system_error under resource pressure): those started and this one share the rest.
  }
  run();
  for (auto& th : pool) th.join();
  if (failed) std::rethrow_exception(failed);
}

int draft_expert_dtype(const flyx_model_desc& d, const BackendOptions& o, bool sheds_experts) {
  if (o.draft_experts >= 0) return o.draft_experts;
  // auto: only a load that sheds target experts for the drafter gains from a smaller one; where every expert stays on
  // the GPU the file's bits draft best.
  if (!sheds_experts) return 0;
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && d.blocks[i].moe.n_experts > 0) return kDraftExpertsAutoType;
  return 0;
}

std::vector<int> draft_expert_weights(const flyx_model_desc& d, int dtype) {
  std::vector<int> out;
  if (!ops::quantize_supported(dtype)) return out;
  std::set<int> draft_moe;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE)
      draft_moe.insert(b.mtp.mlp);
  }
  std::set<int> target_read;  // a weight a target block reads too keeps its bits
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && !draft_moe.count(i))
      for (int w : experts_of(d.blocks[i].moe)) target_read.insert(w);
  for (int i : draft_moe)
    for (int w : experts_of(d.blocks[i].moe)) {
      if (w < 0 || w >= d.n_weights || target_read.count(w)) continue;
      const flyx_weight& fw = d.weights[w];
      const flyx_tensor_view* v = fw.t;
      if (!v || !v->data || fw.scale || fw.scale2 || v->ndim != 3 || !ggml_blocks(v->dtype) ||
          v->shape[2] % ops::kQuantBlockValues || bits_of(v->dtype) <= bits_of(dtype))
        continue;
      if (std::find(out.begin(), out.end(), w) == out.end()) out.push_back(w);
    }
  return out;
}

bool draft_experts(const flyx_model_desc& d, const BackendOptions& o, bool sheds_experts, bool fill,
                   DraftExperts* out) {
  const int dtype = draft_expert_dtype(d, o, sheds_experts);
  const std::vector<int> ws = draft_expert_weights(d, dtype);
  if (ws.empty()) return false;
  DraftExperts& de = *out;
  if (de.tensors) throw std::logic_error("draft_experts: a DraftExperts filled before");
  de.dtype = dtype;
  de.weights.assign(d.weights, d.weights + d.n_weights);
  de.views.resize(ws.size());  // sized once: weights[w].t points into it
  if (fill) de.bytes.resize(ws.size());
  for (size_t i = 0; i < ws.size(); ++i) {
    const flyx_tensor_view& src = *d.weights[ws[i]].t;
    const size_t rows = size_t(src.shape[0]) * size_t(src.shape[1]), K = size_t(src.shape[2]);
    const size_t row_bytes = K / ops::kQuantBlockValues * size_t(flyx_block_bytes(dtype));
    flyx_tensor_view& v = de.views[i];
    v = src;
    v.dtype = dtype;
    v.nbytes = rows * row_bytes;
    v.file = nullptr;  // no longer the file's bytes
    v.file_offset = 0;
    v.read_at = nullptr;
    de.file_bytes += src.nbytes;
    de.held_bytes += v.nbytes;
    if (fill) {
      auto& held = de.bytes[i];
      held.resize(v.nbytes);
      requantize(src, dtype, held.data(), std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 32)));
      trim_mapped_pages(src.data, size_t(src.nbytes));  // bind reads the new blocks, not these
      v.data = held.data();
    }
    de.weights[size_t(ws[i])].t = &v;
    hold_view_source(&v, &src);
    ++de.tensors;
  }
  de.desc = d;
  de.desc.weights = de.weights.data();
  return true;
}

}  // namespace flyx::cuda
