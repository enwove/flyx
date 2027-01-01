// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/adapters.h"
#include "backends/cuda/loader/block_binders.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <cstring>

namespace flyx::cuda {

namespace sizing = interfaces::adapter_sizing;

namespace {

size_t aligned(uint64_t bytes) { return size_t(sizing::align256(bytes)); }

size_t piece_bytes(const AdapterPiece& parts) {
  size_t elems = 0;
  for (const AdapterPart& p : parts) elems += p.n;
  return aligned(uint64_t(elems) * sizeof(bf16));
}

// A packed piece's two planes, each carved to whole 256 bytes: of one type and width, a part after the other.
struct PackedPlaneBytes {
  size_t codes = 0, scales = 0;
  size_t carved() const { return aligned(codes) + aligned(scales); }
};

PackedPlaneBytes packed_plane_bytes(const WeightLoader& L, const PackedCarvePiece& parts) {
  size_t rows = 0;
  const int32_t dt = parts[0].dtype;
  const int cols = parts[0].cols;
  for (const PackedCarvePart& p : parts) rows += size_t(L.t(p.w)->shape[0]);
  return {rows * size_t(flyx_lora_packed_code_bytes(dt, cols)),
          rows * 2 * size_t(flyx_lora_packed_scale_blocks(cols))};
}

// The part's rows laid out on the host where they are not uploaded as stored (AdapterPart::width, depth, cols); empty
// where they are, or are zeros.
std::vector<uint16_t> laid_out(WeightLoader& L, const AdapterPart& part) {
  if (!part.width && !part.depth && !part.cols) return {};
  const std::vector<float> f = L.host_f32(part.w);
  const flyx_tensor_view* t = L.t(part.w);
  std::vector<uint16_t> h;
  if (part.width) {  // a b [out, rank] (an expert stack's [E, out, rank]) widened with zero columns (its rows gathered,
                     // if ordered)
    const size_t R = size_t(t->shape[t->ndim - 1]), O = f.size() / R;
    h.assign(O * part.width, 0);
    for (size_t o = 0; o < O; ++o) {
      const size_t from = part.rows ? part.rows(o) : o;
      for (size_t c = 0; c < R; ++c) h[o * part.width + c] = float_to_bf16(f[from * R + c]);
    }
  } else if (part.depth) {  // an expert stack's a [E, stored, K], each expert's rows widened with zero rows
    const size_t G = size_t(t->shape[0]), S = size_t(t->shape[1]), K = size_t(t->shape[2]);
    h.assign(G * part.depth * K, 0);
    for (size_t g = 0; g < G; ++g)
      for (size_t r = 0; r < S; ++r)
        for (size_t c = 0; c < K; ++c) h[(g * part.depth + r) * K + c] = float_to_bf16(f[(g * S + r) * K + c]);
  } else {  // a small [rank, K] matrix: its columns gathered
    const size_t K = size_t(t->shape[1]), R = f.size() / K;
    h.resize(f.size());
    for (size_t r = 0; r < R; ++r)
      for (size_t c = 0; c < K; ++c) h[r * K + c] = float_to_bf16(f[r * K + part.cols(c)]);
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

}  // namespace

// Every rank as uploaded: a dense adapter's up to a multiple of 8 (the second GEMM's K: gemm() takes those), the a's
// rows past the stored ones and the b's columns zeros, so that B(Ax) is the same (r 1, 3 and 4 are on the Hub); a
// packed one's 4-bit and 8-bit directions as they are.
Adapters shape_adapters(const flyx_model_desc& d, const flyx_lora* l, int n) {
  Adapters a;
  if (!sizing::has_adapters(l, n)) return a;
  a.packed = sizing::block_is_packed(d, l, n);
  a.n_in = n - 1;
  for (int i = 0; i < n; ++i) {
    const bool is_out = i == a.n_in;
    if (!is_out) a.u_off[i] = a.in_rank, a.u_off4[i] = a.in_rank4, a.u_off8[i] = a.in_rank8;
    if (l[i].rank <= 0) continue;
    a.rank[i] = sizing::uploaded_rank(d, l[i]);
    sizing::packed_ranks(d, l[i], &a.rank4[i], &a.rank8[i]);
    a.scale[i] = l[i].scale;
    a.max_rank = std::max(a.max_rank, a.rank[i]);
    (is_out ? a.out_rank : a.in_rank) += a.rank[i];
    (is_out ? a.out_rank4 : a.in_rank4) += a.rank4[i];
    (is_out ? a.out_rank8 : a.in_rank8) += a.rank8[i];
  }
  return a;
}

std::vector<AdapterPiece> block_adapters(const WeightLoader& L, const BlockLinears& x, const AdapterOrder& order) {
  const auto& [n, l, in, out] = x;
  if (!sizing::has_adapters(l, n)) return {};
  auto part = [&](int i, bool a) {
    AdapterPiece p;
    if (l[i].rank <= 0) return p;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(sizing::padded_rank(l[i].rank)), more = rank - stored;
    const int w = a ? l[i].a : l[i].b;
    if (a) {
      p.push_back(AdapterPart{w, WeightLoader::numel(L.t(w))});
      if (i == n - 1) p[0].cols = order.out_cols;
      if (more) p.push_back(AdapterPart{-1, more * size_t(in[i])});
      return p;
    }
    p.push_back(AdapterPart{w, rank * size_t(out[i])});
    if (size_t(i) < order.b_rows.size()) p[0].rows = order.b_rows[size_t(i)];
    if (more) p[0].width = rank;
    return p;
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i = 0; i + 1 < n; ++i)
    for (const AdapterPart& q : part(i, true)) pieces[0].push_back(q);
  pieces[1] = part(n - 1, true);
  for (int i = 0; i < n; ++i) pieces.push_back(part(i, false));
  return pieces;
}

PackedBlockPieces block_adapters_packed(const WeightLoader& L, const BlockLinears& x, const AdapterOrder& order) {
  const auto& [n, l, in, out] = x;
  PackedBlockPieces p;
  if (!sizing::has_adapters(l, n)) return p;
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
    const bool is_out = i == n - 1;
    PackedCarvePiece& a4 = is_out ? p.a_out4 : p.a_in4;
    PackedCarvePiece& a8 = is_out ? p.a_out8 : p.a_in8;
    const WeightLoader::RowOrder a_perm = is_out ? order.out_cols : WeightLoader::RowOrder{};
    const WeightLoader::RowOrder b_perm =
        size_t(i) < order.b_rows.size() ? order.b_rows[size_t(i)] : WeightLoader::RowOrder{};
    if (L.t(l[i].a)->dtype == FLYX_DT_LORA_Q8_64) {
      a8.push_back({l[i].a, FLYX_DT_LORA_Q8_64, in[i], a_perm});
      p.b8[i].push_back({l[i].b, FLYX_DT_LORA_Q8_64, out[i], b_perm});
    } else {
      a4.push_back({l[i].a, FLYX_DT_LORA_Q4_64, in[i], a_perm});
      p.b4[i].push_back({l[i].b, FLYX_DT_LORA_Q4_64, out[i], b_perm});
      if (l[i].rank8 > 0) {
        a8.push_back({l[i].a8, FLYX_DT_LORA_Q8_64, in[i], a_perm});
        p.b8[i].push_back({l[i].b8, FLYX_DT_LORA_Q8_64, out[i], b_perm});
      }
    }
  }
  return p;
}

AdapterCarve::Key AdapterCarve::key(const AdapterPiece& parts) {
  Key k;
  bool weights = false;
  for (const AdapterPart& p : parts) {
    if (p.rows || p.cols) return {};
    weights |= p.w >= 0;
    k.push_back({size_t(p.w + 1), p.n, p.width, p.depth});
  }
  return weights ? k : Key{};
}

AdapterCarve::PackedKey AdapterCarve::packed_key(const PackedCarvePiece& parts) {
  PackedKey k;
  for (const PackedCarvePart& p : parts) {
    if (p.col_perm) return {};
    k.push_back({size_t(p.w + 1), size_t(p.dtype), size_t(p.cols)});
  }
  return k;
}

void AdapterCarve::size(const AdapterPiece& parts) {
  if (parts.empty()) return;
  if (const Key k = key(parts); k.empty() || sized_.insert(k).second) left_ += piece_bytes(parts);
}

void AdapterCarve::size_packed(const WeightLoader& L, const PackedCarvePiece& parts) {
  if (parts.empty()) return;
  if (const PackedKey k = packed_key(parts); k.empty() || sized_packed_.insert(k).second)
    left_ += packed_plane_bytes(L, parts).carved();
}

uint8_t* AdapterCarve::carve(size_t bytes) {
  left_ -= bytes;
  return std::exchange(next_, next_ + bytes);
}

bf16* AdapterCarve::take(WeightLoader& L, const AdapterPiece& parts) {
  if (parts.empty() || L.measuring()) return nullptr;
  const SlabSinkGuard own_allocation(L.model(), nullptr);
  const Key k = key(parts);
  if (const auto it = taken_.find(k); !k.empty() && it != taken_.end()) return it->second;
  const size_t bytes = piece_bytes(parts);
  expect(bytes <= left_, "adapters: more than their allocation holds");
  bf16* const piece = reinterpret_cast<bf16*>(carve(bytes));
  if (!k.empty()) taken_.emplace(k, piece);
  bf16* at = piece;
  for (const AdapterPart& part : parts) {
    if (const std::vector<uint16_t> h = laid_out(L, part); !h.empty()) {
      L.upload_staged(at, h.data(), h.size() * sizeof(uint16_t));
    } else if (part.w >= 0) {
      L.put_bf16(at, part.w, part.rows);
    } else {
      const std::vector<bf16> zeros(part.n);  // bf16's 0 is all zero bits
      L.upload_staged(at, zeros.data(), part.n * sizeof(bf16));
    }
    at += part.n;
  }
  return piece;
}

std::pair<uint8_t*, uint16_t*> AdapterCarve::take_packed(WeightLoader& L, const PackedCarvePiece& parts) {
  if (parts.empty() || L.measuring()) return {nullptr, nullptr};
  const SlabSinkGuard own_allocation(L.model(), nullptr);
  const PackedKey k = packed_key(parts);
  if (const auto it = taken_packed_.find(k); !k.empty() && it != taken_packed_.end()) return it->second;
  const PackedPlaneBytes bytes = packed_plane_bytes(L, parts);
  expect(bytes.carved() <= left_, "packed adapters: more than their allocation holds");
  uint8_t* const codes = carve(aligned(bytes.codes));
  uint16_t* const scales = reinterpret_cast<uint16_t*>(carve(aligned(bytes.scales)));
  if (!k.empty()) taken_packed_.emplace(k, std::pair{codes, scales});

  const int32_t dt = parts[0].dtype;
  const int cols = parts[0].cols;
  const size_t blocks = size_t(flyx_lora_packed_scale_blocks(cols));
  const size_t codes_row = size_t(flyx_lora_packed_code_bytes(dt, cols));
  const size_t stored_row = size_t(flyx_lora_packed_row_bytes(dt, cols));
  std::vector<uint8_t> host_codes(bytes.codes, 0);
  std::vector<uint16_t> host_scales(bytes.scales / sizeof(uint16_t), 0);
  size_t to = 0;
  for (const PackedCarvePart& part : parts) {
    const flyx_tensor_view& t = *L.t(part.w);
    const size_t rows = size_t(t.shape[0]);
    std::vector<uint8_t> buf;
    const uint8_t* stored = packed_rows(t, &buf);
    const std::vector<size_t> from = packed_columns(t, part.col_perm, cols);
    for (size_t r = 0; r < rows; ++r, ++to)
      split_packed_row(stored + r * stored_row, dt, cols, from, host_scales.data() + to * blocks,
                       host_codes.data() + to * codes_row);
  }
  L.upload_staged(codes, host_codes.data(), bytes.codes);
  L.upload_staged(scales, host_scales.data(), bytes.scales);
  return {codes, scales};
}

// An adapter's pieces uploaded: what its linears' a's and b's are on the device.
static Adapters with_pieces(Adapters a, WeightLoader& L, const std::vector<AdapterPiece>& pieces, AdapterCarve& carve) {
  a.a_in = carve.take(L, pieces[0]);
  a.a_out = carve.take(L, pieces[1]);
  for (size_t i = 2; i < pieces.size(); ++i) a.b[i - 2] = carve.take(L, pieces[i]);
  return a;
}

Adapters block_lora(WeightLoader& L, const BlockLinears& x, AdapterCarve& carve, const AdapterOrder& order) {
  Adapters a = shape_adapters(L.desc(), x.lora, x.n);
  if (!a) return a;
  if (!a.packed) return with_pieces(a, L, block_adapters(L, x, order), carve);
  for (int i = 0; i < x.n; ++i)
    expect(x.lora[i].rank <= 0 || x.in[i] % 8 == 0, "a packed adapter on a linear whose inputs are no multiple of 8");
  const PackedBlockPieces pieces = block_adapters_packed(L, x, order);
  auto take_plane = [&](const PackedCarvePiece& p4, const PackedCarvePiece& p8) -> PackedPlane {
    const auto [q4, s4] = carve.take_packed(L, p4);
    const auto [q8, s8] = carve.take_packed(L, p8);
    return {q4, s4, reinterpret_cast<const int8_t*>(q8), s8};
  };
  a.a_in_p = take_plane(pieces.a_in4, pieces.a_in8);
  a.a_out_p = take_plane(pieces.a_out4, pieces.a_out8);
  for (int i = 0; i < x.n; ++i) a.b_p[i] = take_plane(pieces.b4[i], pieces.b8[i]);
  return a;
}

std::vector<AdapterPiece> moe_adapters(const flyx_moe_block& b) {
  const flyx_lora* l = b.lora;
  if (!sizing::has_adapters(l, 3)) return {};
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  auto b_piece = [&](int i, size_t rows) {
    if (l[i].rank <= 0) return AdapterPiece{};
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(sizing::padded_rank(l[i].rank)), more = rank - stored;
    AdapterPart p{l[i].b, rank * rows};
    if (more) p.width = rank;
    return AdapterPiece{p};
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i : {0, 1}) {
    if (l[i].rank <= 0) continue;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(sizing::padded_rank(l[i].rank)), more = rank - stored;
    pieces[0].push_back(AdapterPart{l[i].a, stored * H});
    if (more) pieces[0].push_back(AdapterPart{-1, more * H});
  }
  if (l[2].rank > 0) {
    const size_t stored = size_t(l[2].rank);
    const size_t rank = size_t(sizing::padded_rank(l[2].rank)), more = rank - stored;
    AdapterPart down_a{l[2].a, E * rank * I};
    if (more) down_a.depth = rank;
    pieces[1] = {down_a};
  }
  pieces.push_back(b_piece(0, E * I));
  pieces.push_back(b_piece(1, E * I));
  pieces.push_back(b_piece(2, H));
  return pieces;
}

Adapters moe_lora(WeightLoader& L, const flyx_moe_block& b, AdapterCarve& carve) {
  const Adapters a = shape_adapters(L.desc(), b.lora, 3);
  return a ? with_pieces(a, L, moe_adapters(b), carve) : a;
}

}  // namespace flyx::cuda
