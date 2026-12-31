// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Adapters: what a block's layers launch beside their linears for the adapters a request runs with.
#include "backends/cuda/regions/layer_parts.h"

namespace flyx::cuda {

// A block's own adapters (ABI 43, Adapters) beside its linears, on the float32 rows the linears read: u = scale (a x),
// then each linear's y += b u.  The a's of the linears that read one input are one GEMM (q|k|v, gate|up).  A round's
// rows, and a prefill pass's up to kLoraEarlyRows: u before the linear's own GEMM, by lora_down_rows (256-K slices,
// 0-ULP bit-identical across all R) on the side stream beside that GEMM where there is one (it needs no scratch).
// More rows: u after the linear's GEMM, by gemm (tensor cores; gemm() stages its input in the scratch the linear's
// staged input is in).  Then every b: grouped by lora_lanes(rank_i) in minimal launches for a round (lora_up), a
// launch a linear for a prefill pass (lora_up_rows), either taking the per-linear scale step; an MLP's gate and/or up
// in its SwiGLU where the rank allows (mlp_layer).

bool round_adapters(int R, const Launch& L) { return R <= 16 || L.round_rows; }

namespace {

// u before the linear's GEMM (lora_begin), else after it (lora_*_end): a round's and up to kLoraEarlyRows
bool down_early(int R, const Launch& L) { return round_adapters(R, L) || R <= kLoraEarlyRows; }

bool adapters_beside(int R, const Launch& L) {
  return down_early(R, L) && has_side(L);
}

}  // namespace

void lora_ready(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, const Launch& L) {
  if (n <= 0) return;
  if (!down_early(R, L)) lora_down(x, ldx, a, n, K, 1.f, rv.b.lora, rv.ld_lora, R, L);
  if (adapters_beside(R, L)) join_side(*L.side, L.st);
}

void lora_up_any(const RowView& rv, const LoraUp& up, float* y, int ldy, int R, const Launch& L) {
  if (round_adapters(R, L)) lora_up(rv.b.lora, rv.ld_lora, up, y, ldy, R, L);
  else lora_up_rows(rv.b.lora, rv.ld_lora, up, y, ldy, R, L);
}

namespace {

// Groups active linears in [first, first + count):
// - Packed (ABI 146): ALL active linears in [first, first + count) fuse into ONE single LoraUp launch with exact
//   unpadded (rank4, rank8) per segment (0-ULP Gate 2 identical to fusion=0).
// - Dense BF16: grouped ONLY by lane count G = lora_lanes(rank_i, want) so heterogeneous (rank, scale) blocks sharing
//   G fuse into one k_lora_up<G> launch while keeping each linear's exact reduction tree.
void lora_up_grouped(const RowView& rv, const Adapters& l, int first, int count, const int* out, const int* y_col,
                     float* y, int ldy, int R, const Launch& L) {
  if (l.packed) {
    int sub_n4 = 0;
    for (int i = 0; i < count; ++i) sub_n4 += l.rank4[first + i];
    const int base4 = l.u_off4[first];
    const int base8 = l.u_off8[first];
    LoraUp up;
    up.packed = true;
    for (int i = 0; i < count; ++i) {
      const int idx = first + i;
      if (l.rank[idx] <= 0) continue;
      const int slot = up.linears++;
      up.n[slot] = out[i];
      up.y_col[slot] = y_col[i];
      up.rank[slot] = l.rank[idx];
      up.scale[slot] = l.scale[idx];
      up.q4[slot] = l.b_p[idx].q4;
      up.s4[slot] = l.b_p[idx].s4;
      up.rank4[slot] = l.rank4[idx];
      up.u_col4[slot] = l.u_off4[idx] - base4;
      up.q8[slot] = l.b_p[idx].q8;
      up.s8[slot] = l.b_p[idx].s8;
      up.rank8[slot] = l.rank8[idx];
      up.u_col8[slot] = sub_n4 + (l.u_off8[idx] - base8);
    }
    if (up.linears > 0) lora_up_any(rv, up, y, ldy, R, L);
    return;
  }
  const int u_base = l.u_off[first];
  const int want = opts(L).lora_lanes;
  bool done[6] = {};
  for (int i = 0; i < count; ++i) {
    const int idx = first + i;
    if (done[i] || l.rank[idx] <= 0) continue;
    const int g = lora_lanes(l.rank[idx], want);
    LoraUp up;
    for (int j = i; j < count; ++j) {
      const int jdx = first + j;
      if (done[j] || l.rank[jdx] <= 0 || lora_lanes(l.rank[jdx], want) != g) continue;
      done[j] = true;
      const int slot = up.linears++;
      up.b[slot] = l.b[jdx];
      up.n[slot] = out[j];
      up.u_col[slot] = l.u_off[jdx] - u_base;
      up.y_col[slot] = y_col[j];
      up.rank[slot] = l.rank[jdx];
      up.scale[slot] = l.scale[jdx];
    }
    lora_up_any(rv, up, y, ldy, R, L);
  }
}

}  // namespace

Launch lora_base_launch(const Launch& L, int rank, int R) {
  Launch base = L;
  if (rank > 0 && adapters_beside(R, L)) base.side = nullptr;
  return base;
}

void lora_begin(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, const Launch& L) {
  if (n <= 0 || !down_early(R, L)) return;  // lora_*_end's
  // Unified 256-K slice kernel for both rounds and early prefill (R <= kLoraEarlyRows): SMEM x reuse across 32
  // outputs + K-split SM saturation + 0-ULP Gate 4 bit-identity across all R.
  auto down = [&](const Launch& on) {
    lora_down_rows(x, ldx, a, n, K, rv.b.lora, rv.ld_lora, R, rv.b.lora_part, kLoraEarlyRows, on.st);
  };
  if (adapters_beside(R, L)) launch_beside(*L.side, L, L.scratch, down);
  else down(L);
}

void lora_in_end(const RowView& rv, const Adapters& l, int linears, const int* out, const float* x, int ldx, int K,
                 int R, const Launch& L) {
  if (l.in_rank <= 0) return;
  lora_ready(rv, l.down_in(), l.in_rank, x, ldx, K, R, L);
  int y_col[5] = {};
  for (int i = 0, col = 0; i < linears; col += out[i], ++i) y_col[i] = col;
  lora_up_grouped(rv, l, 0, linears, out, y_col, rv.b.proj, rv.ld_proj, R, L);
}

// - Packed (ABI 146): ALL ranks (no rank cap!) for rounds and short prefill (R <= 64), 0-ULP identical to
//   k_lora_up_packed / k_lora_up_tile_packed + swiglu_split; larger prefills (> 64 rows) stay on tiled
//   k_lora_up_tile_packed (64-row B^T reuse) + swiglu_split.
// - Dense BF16: ranks <= 32 (G in {1, 2, 4}, including heterogeneous (rank, scale), one-sided adapters, and
//   exact_glu).  Larger ranks (> 32, G = 8) stay on coalesced k_lora_up<8>; prefill restricted to G <= 1 (Gate 2).
std::optional<LoraGlu> lora_in_glu(const RowView& rv, const Adapters& l, int H, int R, const Launch& L) {
  if (l.in_rank <= 0 || (L.opt && !L.opt->lora_glu)) return {};
  const int want = L.opt ? L.opt->lora_lanes : 0;
  const auto lanes = [&](int i) { return lora_lanes(l.rank[i], want); };
  if (l.packed ? !round_adapters(R, L) && R > 64
               : std::max(l.rank[0], l.rank[1]) > 32 || (!round_adapters(R, L) && std::max(lanes(0), lanes(1)) > 1))
    return {};
  lora_ready(rv, l.down_in(), l.in_rank, rv.b.h, H, H, R, L);
  LoraGlu g;
  g.u = rv.b.lora;
  g.ldu = rv.ld_lora;
  g.gate_scale = l.scale[0];
  g.up_scale = l.scale[1];
  if (l.packed) {
    g.packed = true;
    g.gate_q4 = l.b_p[0].q4;
    g.gate_s4 = l.b_p[0].s4;
    g.gate_rank4 = l.rank4[0];
    g.gate_u_col4 = l.u_off4[0];
    g.gate_q8 = l.b_p[0].q8;
    g.gate_s8 = l.b_p[0].s8;
    g.gate_rank8 = l.rank8[0];
    g.gate_u_col8 = l.in_rank4 + l.u_off8[0];
    g.up_q4 = l.b_p[1].q4;
    g.up_s4 = l.b_p[1].s4;
    g.up_rank4 = l.rank4[1];
    g.up_u_col4 = l.u_off4[1];
    g.up_q8 = l.b_p[1].q8;
    g.up_s8 = l.b_p[1].s8;
    g.up_rank8 = l.rank8[1];
    g.up_u_col8 = l.in_rank4 + l.u_off8[1];
  } else {
    g.gate_b = l.b[0];
    g.gate_rank = l.rank[0];
    g.gate_u_col = l.u_off[0];
    g.up_b = l.b[1];
    g.up_rank = l.rank[1];
    g.up_u_col = l.u_off[1];
  }
  return g;
}

namespace {

// y [R][H] += the adapter's product of the block's last linear on x [R][K], after that linear's GEMM.
void lora_out_end(const RowView& rv, const Adapters& l, int linear, const float* x, int ldx, int K, float* y, int H,
                  int R, const Launch& L) {
  if (l.out_rank <= 0) return;
  lora_ready(rv, l.down_out(), l.out_rank, x, ldx, K, R, L);
  LoraUp up;
  up.linears = 1;
  up.n[0] = H;
  up.rank[0] = l.out_rank;
  up.scale[0] = l.scale[linear];
  if (l.packed) {
    up.packed = true;
    up.q4[0] = l.b_p[linear].q4;
    up.s4[0] = l.b_p[linear].s4;
    up.rank4[0] = l.rank4[linear];
    up.u_col4[0] = 0;
    up.q8[0] = l.b_p[linear].q8;
    up.s8[0] = l.b_p[linear].s8;
    up.rank8[0] = l.rank8[linear];
    up.u_col8[0] = l.rank4[linear];
  } else {
    up.b[0] = l.b[linear];
  }
  lora_up_any(rv, up, y, H, R, L);
}

}  // namespace

void last_linear(const RowView& rv, const LastLin& o, int R, bool staged, float* y, bool accumulate, const Launch& L) {
  const int r = o.lora.out_rank;
  if (r > 0) lora_begin(rv, o.lora.down_out(), r, o.act, o.ld_act, o.K, R, L);
  const Launch base = lora_base_launch(L, r, R);
  if (staged) gemm_presplit(o.w, o.N, o.K, y, o.N, R, accumulate, base, o.bias);
  else gemm(o.act, o.ld_act, o.w, o.N, o.K, y, o.N, R, accumulate, base, o.bias);
  if (r > 0) lora_out_end(rv, o.lora, o.lora_at, o.act, o.ld_act, o.K, y, o.N, R, L);
}

void capture_last(const Pass& ps, int proj, const LastLin& o) {
  capture_gather(ps, proj, false, o.act, o.ld_act, 0, o.K);
  if (!ps.capture->wants_out(ps.cur_block, proj)) return;
  last_linear(ps.v, o, ps.rows, false, ps.v.b.h, false, ps.v.L);
  capture_gather(ps, proj, true, ps.v.b.h, o.N, 0, o.N);
}

// A block's norm and in-projection (norm_project), its adapters' first product beside the projection, from the
// producer's float32 rows (rv.b.h).
void norm_project_adapted(const RowView& rv, int R, const Norm& n, const Lin& w, int N, int H, bool fused,
                          const Adapters& l) {
  if (l.in_rank <= 0) {
    norm_and_project(rv, R, n, w, N, H, fused);
    return;
  }
  const Launch& L = rv.L;
  if (fused && lin_i8_row_f32_takes(w, H, R, L)) fused = false;  // the GEMM reads the norm's float32 rows
  if (fused) rmsnorm_split(rv.b.x, H, n.w, n.offset, n.eps, R, H, L, w.q8_inputs(), rv.b.h, lin_hi_only(w));
  else rmsnorm(rv.b.x, H, n.w, n.offset, n.eps, rv.b.h, H, R, H, L.st);
  lora_begin(rv, l.down_in(), l.in_rank, rv.b.h, H, H, R, L);
  const Launch base = lora_base_launch(L, l.in_rank, R);
  if (fused) gemm_presplit(w, N, H, rv.b.proj, rv.ld_proj, R, false, base);
  else gemm(rv.b.h, H, w, N, H, rv.b.proj, rv.ld_proj, R, false, base);
}

void lora_after(const RowView& rv, const Adapters& l, LoraDownMat a, int first, int linears, const int* out,
                const int* y_col, const float* x, int K, float* y, int ldy, int R) {
  int total_r = 0;
  for (int i = 0; i < linears; ++i) total_r += l.rank[first + i];
  if (total_r <= 0) return;
  const Launch& L = rv.L;
  lora_begin(rv, a, total_r, x, K, K, R, L);
  lora_ready(rv, a, total_r, x, K, K, R, L);
  lora_up_grouped(rv, l, first, linears, out, y_col, y, ldy, R, L);
}

}  // namespace flyx::cuda
