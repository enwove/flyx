// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/adapters.h"
#include "backends/cuda/loader/block_binders.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <cstring>

namespace flyx::cuda {

namespace sizing = interfaces::adapter_sizing;

namespace {

// A dense part's rows as they are uploaded, laid out on the host; empty where put_bf16 takes them from the file: of the
// rank they are stored with (the zeros past it: adapter_sizing.h), an a's columns in the order of the weight's.
std::vector<uint16_t> laid_out(WeightLoader& L, const Piece& p, const Piece::Part& part,
                               const WeightLoader::RowOrder& order) {
  const flyx_tensor_view& t = *L.t(part.w);
  const bool is_b = p.at == Piece::At::kB;
  const size_t experts = t.ndim == 3 && !is_b ? size_t(t.shape[0]) : 1;
  const size_t stored_cols = size_t(t.shape[t.ndim - 1]), cols = size_t(p.cols);
  const size_t stored_rows = WeightLoader::numel(&t) / stored_cols / experts, rows = size_t(part.rows) / experts;
  if (rows == stored_rows && cols == stored_cols && (is_b || !order)) return {};
  const std::vector<float> f = L.host_f32(part.w);
  std::vector<uint16_t> h(experts * rows * cols, 0);
  for (size_t e = 0; e < experts; ++e)
    for (size_t r = 0; r < stored_rows; ++r) {
      const float* const from = &f[(e * stored_rows + (is_b && order ? order(r) : r)) * stored_cols];
      uint16_t* const to = &h[(e * rows + r) * cols];
      for (size_t c = 0; c < stored_cols; ++c) to[c] = float_to_bf16(from[!is_b && order ? order(c) : c]);
    }
  return h;
}

// A packed tensor's stored rows: where they are in memory, else read into `buf`.
const uint8_t* packed_rows(const flyx_tensor_view& t, std::vector<uint8_t>* buf) {
  if (t.data) return static_cast<const uint8_t*>(t.data);
  expect(t.read_at != nullptr && t.file != nullptr, std::string(t.name) + ": packed LoRA tensor has no data or reader");
  buf->resize(size_t(t.nbytes));
  expect(t.read_at(t.file, t.file_offset, buf->data(), buf->size()) == 0,
         std::string(t.name) + ": failed to read packed LoRA tensor");
  return buf->data();
}

// The stored column each of a packed row's is gathered from: `order` moves whole 64-value blocks, each of one scale.
// Empty: as stored.
std::vector<size_t> packed_columns(const flyx_tensor_view& t, const WeightLoader::RowOrder& order, int cols) {
  if (!order) return {};
  std::vector<size_t> from(size_t(cols), 0);
  for (size_t c = 0; c < from.size(); ++c) {
    from[c] = order(c);
    expect(from[c] < from.size(), std::string(t.name) + ": packed LoRA permutation index out of range");
  }
  for (size_t c = 0; c < from.size(); ++c)
    expect(from[c] / 64 == from[c / 64 * 64] / 64,
           std::string(t.name) + ": packed LoRA layout permutation crosses 64-element quantization blocks");
  return from;
}

// A stored packed row (its blocks' scales, then its codes) into its row of either plane, its columns from `from`.
void split_packed_row(const uint8_t* row, int32_t dtype, int cols, const std::vector<size_t>& from, uint16_t* scales,
                      uint8_t* codes) {
  const size_t blocks = size_t(flyx_lora_packed_scale_blocks(cols));
  const uint8_t* stored = row + blocks * sizeof(uint16_t);
  if (from.empty()) {
    std::memcpy(scales, row, blocks * sizeof(uint16_t));
    std::memcpy(codes, stored, size_t(flyx_lora_packed_code_bytes(dtype, cols)));
    return;
  }
  for (size_t b = 0; b < blocks; ++b)
    std::memcpy(&scales[b], row + from[b * 64] / 64 * sizeof(uint16_t), sizeof(uint16_t));
  for (size_t c = 0; c < from.size(); ++c) {
    if (dtype != FLYX_DT_LORA_Q4_64) {
      codes[c] = stored[from[c]];
      continue;
    }
    const uint8_t nibble = (stored[from[c] >> 1] >> ((from[c] & 1) * 4)) & 0x0Fu;
    codes[c >> 1] |= uint8_t(nibble << ((c & 1) * 4));
  }
}

void upload_dense(WeightLoader& L, const Piece& p, const WeightLoader::RowOrder& order, bf16* at) {
  for (const Piece::Part& part : p.parts) {
    if (const std::vector<uint16_t> h = laid_out(L, p, part, order); !h.empty())
      L.upload_staged(at, h.data(), h.size() * sizeof(uint16_t));
    else
      L.put_bf16(at, part.w, order);
    at += part.rows * p.cols;
  }
}

void upload_packed(WeightLoader& L, const Piece& p, const WeightLoader::RowOrder& order, uint8_t* at) {
  const int cols = int(p.cols);
  const size_t blocks = size_t(flyx_lora_packed_scale_blocks(cols));
  const size_t codes_row = size_t(flyx_lora_packed_code_bytes(p.dtype, cols));
  const size_t stored_row = size_t(flyx_lora_packed_row_bytes(p.dtype, cols));
  std::vector<uint8_t> codes(size_t(p.codes()), 0);
  std::vector<uint16_t> scales(size_t(p.scales()) / sizeof(uint16_t), 0);
  size_t to = 0;
  for (const Piece::Part& part : p.parts) {
    const flyx_tensor_view& t = *L.t(part.w);
    std::vector<uint8_t> buf;
    const uint8_t* stored = packed_rows(t, &buf);
    const std::vector<size_t> from = packed_columns(t, order, cols);
    for (size_t r = 0; r < part.rows; ++r, ++to)
      split_packed_row(stored + r * stored_row, p.dtype, cols, from, scales.data() + to * blocks,
                       codes.data() + to * codes_row);
  }
  L.upload_staged(at, codes.data(), codes.size());
  L.upload_staged(at + sizing::align256(p.codes()), scales.data(), size_t(p.scales()));
}

}  // namespace

// The ranks are those of the pieces (adapter_sizing.h directions).
Adapters shape_adapters(const flyx_model_desc& d, const flyx_lora* l, int n) {
  Adapters a;
  if (!sizing::has_adapters(l, n)) return a;
  a.n_in = n - 1;
  for (int i = 0; i < n; ++i) {
    const bool is_out = i == a.n_in;
    if (!is_out) a.u_off[i] = a.in_rank, a.u_off4[i] = a.in_rank4, a.u_off8[i] = a.in_rank8;
    if (l[i].rank <= 0) continue;
    a.scale[i] = l[i].scale;
    for (const sizing::Directions& r : sizing::directions(d, l[i])) {
      a.packed |= r.dtype != FLYX_DT_BF16;
      a.rank[i] += r.uploaded;
      if (r.dtype == FLYX_DT_LORA_Q4_64) a.rank4[i] = r.uploaded;
      if (r.dtype == FLYX_DT_LORA_Q8_64) a.rank8[i] = r.uploaded;
    }
    a.max_rank = std::max(a.max_rank, a.rank[i]);
    (is_out ? a.out_rank : a.in_rank) += a.rank[i];
    (is_out ? a.out_rank4 : a.in_rank4) += a.rank4[i];
    (is_out ? a.out_rank8 : a.in_rank8) += a.rank8[i];
  }
  return a;
}

AdapterCarve::Key AdapterCarve::key(const Piece& p, const AdapterOrder& order) {
  if (order.of(p)) return {};
  Key k = {uint64_t(p.dtype), p.cols};
  for (const Piece::Part& part : p.parts) k.insert(k.end(), {uint64_t(part.w), part.rows});
  return k;
}

void AdapterCarve::size(const Piece& p, const AdapterOrder& order) {
  if (const Key k = key(p, order); k.empty() || sized_.insert(k).second) left_ += size_t(p.bytes());
}

uint8_t* AdapterCarve::take(WeightLoader& L, const Piece& p, const AdapterOrder& order) {
  if (L.measuring()) return nullptr;
  const SlabSinkGuard own_allocation(L.model(), nullptr);
  const Key k = key(p, order);
  if (const auto it = taken_.find(k); !k.empty() && it != taken_.end()) return it->second;
  expect(p.bytes() <= left_, "adapters: more than their allocation holds");
  left_ -= size_t(p.bytes());
  uint8_t* const piece = std::exchange(next_, next_ + p.bytes());
  if (!k.empty()) taken_.emplace(k, piece);
  if (p.packed())
    upload_packed(L, p, order.of(p), piece);
  else
    upload_dense(L, p, order.of(p), reinterpret_cast<bf16*>(piece));
  return piece;
}

Adapters block_lora(WeightLoader& L, const BlockLinears& x, AdapterCarve& carve, const AdapterOrder& order) {
  Adapters a = shape_adapters(L.desc(), x.lora, x.n);
  for (const Piece& p : sizing::pieces(L.desc(), x)) {
    uint8_t* const at = carve.take(L, p, order);
    const size_t b = size_t(p.parts[0].linear);
    if (!p.packed()) {
      (p.at == Piece::At::kIn ? a.a_in : p.at == Piece::At::kOut ? a.a_out : a.b[b]) = reinterpret_cast<bf16*>(at);
      continue;
    }
    expect(p.at == Piece::At::kB || p.cols % 8 == 0,
           "a packed adapter on a linear whose inputs are no multiple of 8");
    PackedPlane& plane = p.at == Piece::At::kIn ? a.a_in_p : p.at == Piece::At::kOut ? a.a_out_p : a.b_p[b];
    const auto* scales = at ? reinterpret_cast<const uint16_t*>(at + sizing::align256(p.codes())) : nullptr;
    if (p.dtype == FLYX_DT_LORA_Q4_64)
      plane.q4 = at, plane.s4 = scales;
    else
      plane.q8 = reinterpret_cast<const int8_t*>(at), plane.s8 = scales;
  }
  return a;
}

}  // namespace flyx::cuda
