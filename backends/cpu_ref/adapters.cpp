// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A target's own adapters as cpu_ref adds them (a block's linears, a routed expert stack's, the head's): checked
// against their linears, rounded as the CUDA backend uploads them (loader/adapters.cpp), and where their rows are in
// another order than their weight's, put in that order.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cpu_ref/model.h"
#include "core/interfaces/adapter_sizing.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
namespace {

using interfaces::adapter_sizing::BlockLinears;
// The adapter's row (or column) that is the weight's i-th.
using Source = std::function<size_t(size_t)>;

class AdapterReader {
 public:
  AdapterReader(const flyx_model_desc& desc, int block, RefModel* m)
      : desc_(desc), block_(desc.blocks[block]), index_(block), m_(*m) {}

  void read() {
    const BlockLinears x = interfaces::adapter_sizing::linears(block_);
    bool dense = false, packed = false;
    for (int j = 0; j < x.n; ++j) {
      const flyx_lora& l = x.lora[j];
      if (l.rank < 0 || l.rank8 < 0) refuse("an adapter of a negative rank");
      if (l.rank == 0 && l.rank8 > 0) refuse("a packed adapter must bind 8-bit-only directions in (a, b, rank)");
      if (l.rank == 0) continue;  // none on this linear
      if (!std::isfinite(l.scale)) refuse("an adapter's scale is not finite");
      const flyx_tensor_view *a = tensor(l.a), *b = tensor(l.b);
      const bool is_packed = a && flyx_dtype_is_lora_packed(a->dtype);
      (is_packed ? packed : dense) = true;
      if (is_packed)
        check_packed(l, *a, b, x.in[j], x.out[j]);
      else
        read_dense(l, a, b, x.in[j], x.out[j]);
    }
    if (dense && packed) refuse("cannot mix dense and packed LoRA adapters in the same block");
    if (block_.kind == FLYX_BLOCK_ATTN) order_attention(block_.attn);
    if (block_.kind == FLYX_BLOCK_GDN && (dense || packed)) order_gdn(block_.gdn);
  }

 private:
  [[noreturn]] void refuse(const char* why) const {
    throw std::runtime_error("block " + std::to_string(index_) + ": " + why);
  }
  const flyx_tensor_view* tensor(int w, const char* out_of_range = "an adapter names a weight out of range") const {
    if (w < 0 || w >= desc_.n_weights) refuse(out_of_range);
    return desc_.weights[w].t;
  }
  static bool is_matrix(const flyx_tensor_view& t, int rows, int cols) {
    return t.ndim == 2 && t.shape[0] == rows && t.shape[1] == cols;
  }

  // Its values stay those it was packed from, exact (b transposed: [rank, out]).
  void check_packed(const flyx_lora& l, const flyx_tensor_view& a, const flyx_tensor_view* b, int in, int out) const {
    if (block_.kind == FLYX_BLOCK_MOE) refuse("routed expert stack adapters do not support packed dtypes");
    if (!b || b->dtype != a.dtype) refuse("packed adapter a and b must share the same packed dtype");
    if (!is_matrix(a, l.rank, in) || !is_matrix(*b, l.rank, out))
      refuse("a packed adapter whose shape does not match its linear");
    if (l.rank8 == 0) return;
    if (a.dtype != FLYX_DT_LORA_Q4_64) refuse("rank8 anchor requires 4-bit primary adapter");
    const char* out_of_range = "an adapter's rank8 anchor names a weight out of range";
    const flyx_tensor_view *a8 = tensor(l.a8, out_of_range), *b8 = tensor(l.b8, out_of_range);
    if (!a8 || !b8 || a8->dtype != FLYX_DT_LORA_Q8_64 || b8->dtype != FLYX_DT_LORA_Q8_64 ||
        !is_matrix(*a8, l.rank8, in) || !is_matrix(*b8, l.rank8, out))
      refuse("invalid rank8 anchor adapter dtype or shape");
  }

  // The CUDA backend uploads an f16 or f32 adapter as bf16: the same rounding.
  void read_dense(const flyx_lora& l, const flyx_tensor_view* a, const flyx_tensor_view* b, int in, int out) {
    if (l.rank8 > 0) refuse("rank8 requires packed LoRA dtypes");
    const auto is_float = [](const flyx_tensor_view* t) {
      return t && (t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32);
    };
    if (!is_float(a) || !is_float(b)) refuse("an adapter that is not bf16, f16 or f32");
    if (block_.kind == FLYX_BLOCK_ATTN && (!is_matrix(*a, l.rank, in) || !is_matrix(*b, out, l.rank)))
      refuse("an attention adapter whose shape does not match its linear");
    for (const int w : {l.a, l.b}) {
      if (desc_.weights[w].t->dtype == FLYX_DT_BF16) continue;
      const size_t n = m_.W[size_t(w)]->nbytes / sizeof(double);
      std::for_each(values(w), values(w) + n, [](double& v) { v = ops::round_bf16(v); });
    }
  }

  // q's gate rows where the adapter has them in another layout than the weight, and q's and k's rows under the
  // interleaved rotary.
  void order_attention(const flyx_attn_block& b) {
    const flyx_lora &q = b.lora[FLYX_LIN_Q], &k = b.lora[FLYX_LIN_K];
    const size_t hd = size_t(b.head_dim), q_rows = size_t(b.n_heads) * hd;
    const bool fused = b.gate == FLYX_GATE_AFTER_Q || b.gate == FLYX_GATE_PER_HEAD;
    const bool per_head = b.gate == FLYX_GATE_PER_HEAD;
    if (fused && q.rank) {
      if (b.lora_gate != FLYX_GATE_AFTER_Q && b.lora_gate != FLYX_GATE_PER_HEAD)
        refuse("an adapter on a gated attention's q whose gate rows' layout it does not say");
      if (b.lora_gate != b.gate)  // the weight's row r: head h's q or gate row -> the adapter's
        order_b(q, [=](size_t r) {
          const size_t h = per_head ? r / (2 * hd) : r % q_rows / hd, gate = per_head ? r / hd % 2 : r / q_rows;
          return (per_head ? gate * q_rows + h * hd : (2 * h + gate) * hd) + r % hd;
        });
    }
    if (b.rope_kind != FLYX_ROPE_INTERLEAVED) return;
    // The weights stay in GGUF's order, pairs side by side; an adapter's rows are in Hugging Face's, a head's first
    // halves and then its second ones, over the dims that turn (rot_dim, or the whole head).
    if (b.rot_dim < 0 || b.rot_dim > b.head_dim || b.rot_dim % 2 || b.head_dim <= 0 || b.head_dim % 2)
      refuse("interleaved rotary with odd or out-of-range head/rot dim");
    const size_t turned = size_t(b.rot_dim > 0 ? b.rot_dim : b.head_dim);
    const auto interleaved = [=](size_t r) {
      const size_t d = r % hd;
      return d >= turned ? r : r - d + d / 2 + (d % 2 ? turned / 2 : 0);
    };
    if (q.rank > 0)
      order_b(q, [=](size_t r) {
        const bool gate = fused && (per_head ? r / hd % 2 == 1 : r >= q_rows);
        return gate ? r : interleaved(r);
      });
    if (k.rank > 0) order_b(k, interleaved);
  }

  // The value heads, where the adapter has them in another order than the weights.
  void order_gdn(const flyx_gdn_block& b) {
    if (b.lora_head_order != FLYX_GDN_HEADS_GROUPED && b.lora_head_order != FLYX_GDN_HEADS_TILED)
      refuse("GDN adapters in an unknown head order");
    if (b.lora_head_order == b.head_order) return;
    const size_t nk = size_t(b.nk), each = size_t(b.nv / b.nk), dv = size_t(b.dv), keys = 2 * nk * size_t(b.dk);
    const bool tiled = b.head_order == FLYX_GDN_HEADS_TILED;
    const Source head = [=](size_t v) { return tiled ? v % nk * each + v / nk : v % each * nk + v / each; };
    const Source value = [=](size_t r) { return head(r / dv) * dv + r % dv; };
    const auto order = [&](int linear, const Source& source) {
      if (b.lora[linear].rank) order_b(b.lora[linear], source);
    };
    order(FLYX_GDN_LIN_QKV, [=](size_t r) { return r < keys ? r : keys + value(r - keys); });
    order(FLYX_GDN_LIN_Z, value);
    order(FLYX_GDN_LIN_B, head);
    order(FLYX_GDN_LIN_A, head);
    const flyx_lora& out = b.lora[FLYX_GDN_LIN_OUT];
    if (out.rank == 0) return;
    order_columns(out.a, value);
    if (out.rank8 > 0) order_columns(out.a8, value);
  }

  // The linear's output rows: b's, a packed one's columns.
  void order_b(const flyx_lora& l, const Source& source) {
    if (!m_.packed_lora.count(l.b)) return order_rows(l.b, source);
    order_columns(l.b, source);
    if (l.rank8 > 0) order_columns(l.b8, source);
  }

  double* values(int w) { return static_cast<double*>(const_cast<void*>(m_.W[size_t(w)]->data)); }
  void order_rows(int w, const Source& source) {
    const size_t rows = size_t(m_.W[size_t(w)]->shape[0]), cols = size_t(m_.W[size_t(w)]->shape[1]);
    const std::vector<double> old(values(w), values(w) + rows * cols);
    for (size_t r = 0; r < rows; ++r) std::copy_n(&old[source(r) * cols], cols, values(w) + r * cols);
  }
  void order_columns(int w, const Source& source) {
    const size_t rows = size_t(m_.W[size_t(w)]->shape[0]), cols = size_t(m_.W[size_t(w)]->shape[1]);
    const std::vector<double> old(values(w), values(w) + rows * cols);
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < cols; ++c) values(w)[r * cols + c] = old[r * cols + source(c)];
  }

  const flyx_model_desc& desc_;
  const flyx_block& block_;
  const int index_;
  RefModel& m_;
};

}  // namespace

void read_adapters(const flyx_model_desc& desc, int block, RefModel* m) { AdapterReader(desc, block, m).read(); }

}  // namespace flyx::backends::cpu_ref
