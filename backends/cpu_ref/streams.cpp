// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hyper-connections (several residual streams), depth-wise attention over the blocks before, and the n-gram tables.
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"
#include "ops/ple/ref.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

void group_norm(const RefModel* m, const flyx_norm& norm, const double* x, int streams, int hidden, double* out) {
  const auto& gamma = m->vec(norm.w);
  for (int c = 0; c < streams; ++c) {
    const size_t offset = size_t(c) * hidden;
    rmsnorm(x + offset, gamma.data() + offset, hidden, norm.eps, norm.offset, out + offset);
  }
}

void hc_mix_row(const RefModel* M, const flyx_hc_block& b, const double* wide, double* out, double* inject_out,
                int gemm_rows) {
  const int H = b.hidden, C = b.streams, W = H * C;
  Vec u(W), down(b.rank), gain(W);
  group_norm(M, b.norm, wide, C, H, u.data());
  lin(M, b.down, u.data(), 1, W, b.rank, down.data(), gemm_rows);
  for (double& v : down) v = silu(v / C);
  lin(M, b.up, down.data(), 1, b.rank, W, gain.data(), gemm_rows);
  std::fill_n(out, H, 0.0);
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < H; ++i) out[i] += sigmoid(gain[c * H + i]) * u[c * H + i];
  for (int i = 0; i < H; ++i) out[i] /= C;
  if (inject_out) {
    lin(M, b.inject, u.data(), 1, W, C, inject_out, gemm_rows);
    for (int c = 0; c < C; ++c) inject_out[c] = 2 * sigmoid(inject_out[c] / C);
  }
}

void hc_scatter_row(double* wide, const double* x, const double* inject, int C, int H) {
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < H; ++i) wide[size_t(c) * H + i] += inject[c] * x[i];
}

namespace {

// A WRITE's retention: the diagonal of its [streams, streams] matrix, the only entries it reads (flyx_hc_block).
Vec retain_diagonal(const RefModel* M, int retain, int streams) {
  const Vec& matrix = M->vec(retain);
  Vec diag(static_cast<size_t>(streams));
  for (int c = 0; c < streams; ++c) diag[size_t(c)] = matrix[size_t(c) * size_t(streams) + size_t(c)];
  return diag;
}

}  // namespace

void hyper_connection(RefSeq* s, const flyx_hc_block& b) {
  const int rows = s->rows, H = b.hidden, C = b.streams, W = H * C;
  if (b.phase == FLYX_HC_EXPAND) {
    s->streams.resize(size_t(rows) * W);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < C; ++c)
        std::copy_n(s->x.data() + size_t(r) * H, H, s->streams.data() + (size_t(r) * C + c) * H);
    return;
  }
  if (b.phase == FLYX_HC_READ) {  // the body's input (or the head's) and, with has_side, the pass's side rows
    const RefModel* M = s->m;
    const double* weights = M->vec(b.weights).data();
    const double* gamma = b.norm.w >= 0 ? M->vec(b.norm.w).data() : nullptr;
    const double* side_weights = b.has_side ? M->vec(b.side_weights).data() : nullptr;
    const double* side_gamma = b.has_side ? M->vec(b.side_norm.w).data() : nullptr;
    s->x.resize(size_t(rows) * H);
    if (b.has_side) s->side.resize(size_t(rows) * H);
    for (int r = 0; r < rows; ++r) {
      const double* X = s->streams.data() + size_t(r) * W;
      ops::hc_read_row(X, weights, C, H, gamma, b.norm.offset, b.norm.eps, s->x.data() + size_t(r) * H);
      if (b.has_side)
        ops::hc_read_row(X, side_weights, C, H, side_gamma, b.side_norm.offset, b.side_norm.eps,
                               s->side.data() + size_t(r) * H);
    }
    return;
  }
  if (b.phase == FLYX_HC_WRITE) {  // the body's output x into every stream
    const Vec diag = retain_diagonal(s->m, b.retain, C);
    const double* weights = s->m->vec(b.weights).data();
    for (int r = 0; r < rows; ++r)
      ops::hc_write_row(s->streams.data() + size_t(r) * W, diag.data(), weights, s->x.data() + size_t(r) * H, C,
                              H);
    return;
  }
  if (b.phase == FLYX_HC_SCATTER) {
    for (int r = 0; r < rows; ++r)
      hc_scatter_row(s->streams.data() + size_t(r) * W, s->x.data() + size_t(r) * H,
                     s->inject.data() + size_t(r) * C, C, H);
    return;
  }
  if (b.phase == FLYX_HC_MIX) s->inject.resize(size_t(rows) * C);
  for (int r = 0; r < rows; ++r) {
    hc_mix_row(s->m, b, s->streams.data() + size_t(r) * W, s->x.data() + size_t(r) * H,
               b.phase == FLYX_HC_MIX ? s->inject.data() + size_t(r) * C : nullptr, rows);
  }
}

void ple_push(Vec& state, const flyx_state& st, const double* activation, int32_t id) {
  const size_t conv = size_t(st.conv - 1) * st.channels;
  conv_push(state.data(), activation, st.channels, st.conv);
  auto* ids = state.data() + conv;
  std::copy_backward(ids, ids + st.width - 1, ids + st.width);
  ids[0] = id;
}

void ple_layer(RefSeq* s, const flyx_ple_block& b, bool verify) {
  const int H = b.hidden, C = b.streams, W = C * H, heads = (b.ngram - 1) * b.heads_per_order;
  const int Z = heads * b.row_width;
  const auto& st = s->m->states[b.state];
  auto& slot = s->slot[cur_slot(s)];
  auto win = slot.sc[b.state];
  auto& replay = slot.sc_in[b.state];
  if (verify) replay.resize(size_t(s->rows) * (W + 1));
  auto table = *s->m->w(b.table);
  auto& store = *s->m->packed.at(b.table);
  constexpr int tile = 16;
  const int batch = std::min(tile, s->rows);
  std::vector<int32_t> indices(size_t(batch) * heads), prior(st.width);
  std::vector<uint8_t> packed(indices.size() * store.stride());
  table.shape[0] = heads;
  table.nbytes = size_t(heads) * store.stride();
  const auto& conv = s->m->vec(b.conv_w);
  Vec z(Z), key(W), query(W), value(H), y(W), u(W);
  const auto* committed = win.data() + size_t(st.conv - 1) * W;
  for (int r = 0; r < s->rows; ++r) {
    if (r % tile == 0) {
      const int count = std::min(tile, s->rows - r);
      for (int j = 0; j < count; ++j) {
        int n = 0;
        for (; n < st.width; ++n) {
          const int in_tile = j - n - 1;
          if (in_tile >= 0)
            prior[n] = s->tok[r + in_tile];
          else if (committed[-1 - in_tile] >= 0)
            prior[n] = int32_t(committed[-1 - in_tile]);
          else
            break;
        }
        ple_indices(s->tok[r + j], prior.data(), n, b, indices.data() + size_t(j) * heads);
      }
      store.gather(indices.data(), size_t(count) * heads, packed.data());
    }
    table.data = packed.data() + size_t(r % tile) * table.nbytes;
    const double pscale = s->m->packed_scale.count(b.table) ? s->m->packed_scale.at(b.table) : 1.0;
    for (int i = 0; i < Z; ++i) z[i] = load(&table, i) * pscale;
    lin(s->m, b.key, z.data(), 1, Z, W, key.data(), s->rows);
    lin(s->m, b.value, z.data(), 1, Z, H, value.data(), s->rows);
    auto* wide = s->streams.data() + size_t(r) * W;
    group_norm(s->m, b.norm_key, key.data(), C, H, key.data());
    group_norm(s->m, b.norm_query, wide, C, H, query.data());
    for (int c = 0; c < C; ++c) {
      const double scale = ple_gate(key.data() + c * H, query.data() + c * H, H);
      for (int i = 0; i < H; ++i) y[c * H + i] = scale * value[i];
    }
    group_norm(s->m, b.norm_conv, y.data(), C, H, u.data());
    for (int i = 0; i < W; ++i)
      wide[i] += y[i] + ple_shortconv(win.data(), u.data(), conv.data(), i, W, b.taps, b.dilation);
    if (verify) {
      auto* row = replay.data() + size_t(r) * (W + 1);
      std::copy(u.begin(), u.end(), row);
      row[W] = s->tok[r];
    }
    ple_push(win, st, u.data(), s->tok[r]);
  }
  if (!verify) slot.sc[b.state] = std::move(win);
}

void mix_bank(const std::vector<Vec>& bank, const Vec& cur, const double* queries, int nq, int R, int H, Vec* out) {
  Vec res(size_t(R) * size_t(nq) * size_t(H), 0.0);
  const int nb = int(bank.size());
  std::vector<const double*> ptrs(static_cast<size_t>(nb));
  for (int r = 0; r < R; ++r) {
    for (int b = 0; b < nb; ++b) ptrs[size_t(b)] = bank[size_t(b)].data() + size_t(r) * size_t(H);
    attn_res_mix(ptrs.data(), nb, cur.data() + size_t(r) * size_t(H), queries, nq, H,
                 res.data() + size_t(r) * size_t(nq) * size_t(H));
  }
  *out = std::move(res);
}

}  // namespace flyx::backends::cpu_ref
