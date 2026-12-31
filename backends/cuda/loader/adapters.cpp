// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/adapters.h"
#include "backends/cuda/loader/block_binders.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>

namespace flyx::cuda {

namespace {

// An adapter's rank as uploaded: its stored rank's up to a multiple of 8 (the second GEMM's K: gemm() takes those),
// the a's rows past it and the b's columns zeros, so that B(Ax) is the same (r 1, 3 and 4 are on the Hub).
int padded_rank(int rank) { return interfaces::adapter_sizing::padded_rank(rank); }

template <class ViewFn>
Adapters shape_adapters_impl(ViewFn view_of, const flyx_lora* l, int n) {
  Adapters a;
  if (!any_lora(l, n)) return a;
  bool has_packed = false, has_dense = false;
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
    const flyx_tensor_view* ta = view_of(l[i].a);
    expect(ta != nullptr, "an adapter weight is missing");
    if (flyx_dtype_is_lora_packed(ta->dtype)) has_packed = true;
    else has_dense = true;
  }
  expect(!(has_packed && has_dense), "a block cannot mix dense and packed LoRA adapters");
  if (!has_packed) {
    for (int i = 0; i < n; ++i) expect(l[i].rank8 == 0, "a dense LoRA adapter cannot specify rank8");
    return shape_adapters(l, n);
  }
  a.packed = true;
  a.n_in = n - 1;
  int off4 = 0, off8 = 0;
  for (int i = 0; i < n; ++i) {
    if (i < a.n_in) {
      a.u_off4[i] = off4;
      a.u_off8[i] = off8;
    }
    if (l[i].rank <= 0) continue;
    const flyx_tensor_view* ta = view_of(l[i].a);
    int r4 = 0, r8 = 0;
    if (ta->dtype == FLYX_DT_LORA_Q8_64) {
      expect(l[i].rank8 == 0, "an 8-bit-only packed LoRA adapter cannot also set rank8");
      r8 = l[i].rank;
    } else {
      expect(ta->dtype == FLYX_DT_LORA_Q4_64, "unsupported packed LoRA dtype");
      r4 = l[i].rank;
      r8 = l[i].rank8;
    }
    const int rk = r4 + r8;
    a.rank4[i] = r4;
    a.rank8[i] = r8;
    a.rank[i] = rk;
    a.scale[i] = l[i].scale;
    a.max_rank = std::max(a.max_rank, rk);
    if (i < a.n_in) {
      off4 += r4;
      off8 += r8;
    } else {
      a.out_rank4 = r4;
      a.out_rank8 = r8;
      a.out_rank = rk;
    }
  }
  a.in_rank4 = off4;
  a.in_rank8 = off8;
  a.in_rank = off4 + off8;
  return a;
}

size_t aligned(uint64_t bytes) { return size_t(interfaces::adapter_sizing::align256(bytes)); }

size_t piece_bytes(const AdapterPiece& parts) {
  size_t elems = 0;
  for (const AdapterPart& p : parts) elems += p.n;
  return aligned(uint64_t(elems) * sizeof(bf16));
}

// A packed piece's two planes, each carved to whole 256 bytes.
struct PackedPlaneBytes {
  size_t codes = 0, scales = 0;
  size_t carved() const { return aligned(codes) + aligned(scales); }
};

PackedPlaneBytes packed_plane_bytes(const WeightLoader& L, const PackedCarvePiece& parts) {
  size_t rows = 0;
  const int32_t dt = parts[0].dtype;
  const int cols = parts[0].cols;
  for (const PackedCarvePart& p : parts) {
    const flyx_tensor_view* t = L.t(p.w);
    expect(t->dtype == dt && p.dtype == dt && p.cols == cols && t->ndim == 2 && t->shape[0] > 0 &&
               t->shape[1] == cols,
           std::string(t->name) + ": packed LoRA tensor shape or dtype mismatch");
    rows += size_t(t->shape[0]);
  }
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

bool any_lora(const flyx_lora* l, int n) {
  bool any = false;
  for (int i = 0; i < n; ++i) {
    expect(l[i].rank >= 0 && l[i].rank8 >= 0, "an adapter of a negative rank");
    expect(l[i].rank > 0 || l[i].rank8 == 0,
           "an adapter with rank8 > 0 must bind its primary weights in (a, b, rank)");
    any = any || l[i].rank > 0;
  }
  return any;
}

// A block's adapters' metadata (per-linear padded rank, scale, u_off, in_rank, out_rank, max_rank) without uploading
// weights (block_lora, moe_lora).
Adapters shape_adapters(const flyx_lora* l, int n) {
  Adapters a;
  if (!any_lora(l, n)) return a;
  a.n_in = n - 1;
  int off = 0;
  for (int i = 0; i < n; ++i) {
    if (i < a.n_in) a.u_off[i] = off;
    if (l[i].rank <= 0) continue;
    expect(l[i].rank8 == 0, "dense shape_adapters cannot take rank8 > 0");
    const int rk = padded_rank(l[i].rank);
    a.rank[i] = rk;
    a.scale[i] = l[i].scale;
    a.max_rank = std::max(a.max_rank, rk);
    if (i < a.n_in) off += rk;
    else a.out_rank = rk;
  }
  a.in_rank = off;
  return a;
}

Adapters shape_adapters(const flyx_model_desc& d, const flyx_lora* l, int n) {
  return shape_adapters_impl([&](int w) -> const flyx_tensor_view* {
    return w >= 0 && w < d.n_weights ? d.weights[w].t : nullptr;
  }, l, n);
}

std::vector<AdapterPiece> block_adapters(const WeightLoader& L, const BlockLinears& x, const AdapterOrder& order) {
  const auto& [n, l, in, out] = x;
  if (!any_lora(l, n)) return {};
  auto part = [&](int i, bool a) {
    AdapterPiece p;
    if (l[i].rank <= 0) return p;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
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
  if (!any_lora(l, n)) return p;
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
    expect(t.nbytes == uint64_t(rows) * uint64_t(stored_row), std::string(t.name) + ": packed LoRA byte size mismatch");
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

Adapters block_lora(WeightLoader& L, const BlockLinears& x, AdapterCarve& carve, const AdapterOrder& order) {
  const auto& [n, l, in, out] = x;
  Adapters a = shape_adapters_impl([&](int w) { return L.t(w); }, l, n);
  if (!a) return a;
  if (a.packed) {
    auto packed_pair_ok = [](const flyx_tensor_view* ta, const flyx_tensor_view* tb, int32_t dt, int rank, int k_in,
                             int k_out) {
      return ta->dtype == dt && tb->dtype == dt && ta->ndim == 2 && tb->ndim == 2 && ta->shape[0] == rank &&
             ta->shape[1] == k_in && tb->shape[0] == rank && tb->shape[1] == k_out &&
             ta->nbytes == uint64_t(rank) * uint64_t(flyx_lora_packed_row_bytes(dt, k_in)) &&
             tb->nbytes == uint64_t(rank) * uint64_t(flyx_lora_packed_row_bytes(dt, k_out));
    };
    for (int i = 0; i < n; ++i) {
      if (l[i].rank <= 0) continue;
      expect(std::isfinite(l[i].scale), "an adapter's scale is not finite");
      expect((in[i] % 8) == 0, "packed LoRA input dimension must be a multiple of 8");
      const flyx_tensor_view *ta = L.t(l[i].a), *tb = L.t(l[i].b);
      const int32_t dt = ta->dtype;
      expect(flyx_dtype_is_lora_packed(dt) && packed_pair_ok(ta, tb, dt, l[i].rank, in[i], out[i]),
             std::string(ta->name) + ": packed LoRA primary weights mismatch [rank, in] / [rank, out] or byte width");
      if (l[i].rank8 > 0) {
        expect(dt == FLYX_DT_LORA_Q4_64, "packed LoRA rank8 > 0 requires 4-bit primary weights");
        const flyx_tensor_view *ta8 = L.t(l[i].a8), *tb8 = L.t(l[i].b8);
        expect(packed_pair_ok(ta8, tb8, FLYX_DT_LORA_Q8_64, l[i].rank8, in[i], out[i]),
               std::string(ta8->name) +
                   ": packed LoRA 8-bit anchor weights mismatch [rank8, in] / [rank8, out] or byte width");
      }
    }
    const PackedBlockPieces pieces = block_adapters_packed(L, x, order);
    auto take_plane = [&](const PackedCarvePiece& p4, const PackedCarvePiece& p8) -> PackedPlane {
      const auto [q4, s4] = carve.take_packed(L, p4);
      const auto [q8, s8] = carve.take_packed(L, p8);
      return {q4, s4, reinterpret_cast<const int8_t*>(q8), s8};
    };
    a.a_in_p = take_plane(pieces.a_in4, pieces.a_in8);
    a.a_out_p = take_plane(pieces.a_out4, pieces.a_out8);
    for (int i = 0; i < n; ++i) a.b_p[i] = take_plane(pieces.b4[i], pieces.b8[i]);
    return a;
  }
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
    expect(std::isfinite(l[i].scale), "an adapter's scale is not finite");
    const int stored = l[i].rank;
    const flyx_tensor_view *ta = L.t(l[i].a), *tb = L.t(l[i].b);
    auto floats = [](const flyx_tensor_view* t) {
      return t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32;
    };
    expect(floats(ta) && floats(tb) && ta->ndim == 2 && tb->ndim == 2 && ta->shape[0] == stored &&
               ta->shape[1] == in[i] && tb->shape[0] == out[i] && tb->shape[1] == stored,
           std::string(ta->name) +
               ": an adapter that is not bf16, f16 or f32 [rank, in] and [out, rank] of its linear");
  }
  const auto pieces = block_adapters(L, x, order);
  a.a_in = carve.take(L, pieces[0]);
  a.a_out = carve.take(L, pieces[1]);
  for (int i = 0; i < n; ++i) a.b[i] = carve.take(L, pieces[size_t(2 + i)]);
  return a;
}

std::vector<AdapterPiece> moe_adapters(const flyx_moe_block& b) {
  const flyx_lora* l = b.lora;
  if (!any_lora(l, 3)) return {};
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  auto b_piece = [&](int i, size_t rows) {
    if (l[i].rank <= 0) return AdapterPiece{};
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
    AdapterPart p{l[i].b, rank * rows};
    if (more) p.width = rank;
    return AdapterPiece{p};
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i : {0, 1}) {
    if (l[i].rank <= 0) continue;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
    pieces[0].push_back(AdapterPart{l[i].a, stored * H});
    if (more) pieces[0].push_back(AdapterPart{-1, more * H});
  }
  if (l[2].rank > 0) {
    const size_t stored = size_t(l[2].rank);
    const size_t rank = size_t(padded_rank(l[2].rank)), more = rank - stored;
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
  Adapters a = shape_adapters_impl([&](int w) { return L.t(w); }, b.lora, 3);
  if (!a) return a;
  expect(!a.packed, "packed LoRA adapters are not supported on sparse MoE expert blocks");
  const int64_t E = b.n_experts, I = b.inter, H = b.hidden;
  auto is = [&](const flyx_tensor_view* t, std::initializer_list<int64_t> dims) {
    const bool floats = t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32;
    return floats && t->ndim == int(dims.size()) && std::equal(dims.begin(), dims.end(), t->shape);
  };
  for (int i = 0; i < 3; ++i) {
    if (b.lora[i].rank <= 0) continue;
    expect(std::isfinite(b.lora[i].scale), "an adapter's scale is not finite");
    const int64_t r = b.lora[i].rank;
    const flyx_tensor_view *ta = L.t(b.lora[i].a), *tb = L.t(b.lora[i].b);
    expect(i < 2 ? is(ta, {r, H}) && is(tb, {E, I, r}) : is(ta, {E, r, I}) && is(tb, {H, r}),
           std::string(ta->name) + ": a routed expert stack's adapter that is not bf16, f16 or f32 " +
               (i < 2 ? "[rank, hidden] and [experts, inter, rank]" : "[experts, rank, inter] and [hidden, rank]"));
  }
  const auto pieces = moe_adapters(b);
  a.a_in = carve.take(L, pieces[0]);
  a.a_out = carve.take(L, pieces[1]);
  for (int i = 0; i < 3; ++i) a.b[i] = carve.take(L, pieces[size_t(2 + i)]);
  return a;
}

}  // namespace flyx::cuda
