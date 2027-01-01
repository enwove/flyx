// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A target's own adapters as cpu_ref adds them (a block's linears, a routed expert stack's, the head's): rounded as the
// CUDA backend uploads them (loader/adapters.cpp), and where their rows are in another order than their weight's, put
// in that order.
#include <algorithm>
#include <cstddef>
#include <functional>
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
      : desc_(desc), block_(desc.blocks[block]), m_(*m) {}

  void read() {
    const BlockLinears x = interfaces::adapter_sizing::linears(block_);
    for (int i = 0; i < x.n; ++i)
      if (x.lora[i].rank > 0) round(x.lora[i]);
    if (block_.kind == FLYX_BLOCK_ATTN) order_attention(block_.attn);
    if (block_.kind == FLYX_BLOCK_GDN) order_gdn(block_.gdn);
  }

 private:
  // The CUDA backend uploads an f16 or f32 adapter as bf16.  A packed one's values stay those it was packed from.
  void round(const flyx_lora& l) {
    for (const int w : {l.a, l.b}) {
      const int32_t dtype = desc_.weights[w].t->dtype;
      if (dtype != FLYX_DT_F16 && dtype != FLYX_DT_F32) continue;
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
      if (b.lora_gate != b.gate)  // the weight's row r: head h's q or gate row -> the adapter's
        order_b(q, [=](size_t r) {
          const size_t h = per_head ? r / (2 * hd) : r % q_rows / hd, gate = per_head ? r / hd % 2 : r / q_rows;
          return (per_head ? gate * q_rows + h * hd : (2 * h + gate) * hd) + r % hd;
        });
    }
    if (b.rope_kind != FLYX_ROPE_INTERLEAVED) return;
    // The weights stay in GGUF's order, pairs side by side; an adapter's rows are in Hugging Face's, a head's first
    // halves and then its second ones, over the dims that turn (rot_dim, or the whole head).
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
  RefModel& m_;
};

}  // namespace

void read_adapters(const flyx_model_desc& desc, int block, RefModel* m) { AdapterReader(desc, block, m).read(); }

}  // namespace flyx::backends::cpu_ref
