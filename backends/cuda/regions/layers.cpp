// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a program node's layers share: a norm with its projection, the rows a fused producer may stage for the next
// GEMM, the bytes asked of L2 ahead, the captured rows of a LoRA run, and Gemma 4's per-layer inputs.  The layers by
// kind: adapters.cpp, attention.cpp, drafters.cpp, gdn.cpp, hc.cpp, head.cpp, mlp.cpp, moe.cpp, rel_attention.cpp.
#include "backends/cuda/regions/layer_parts.h"

namespace flyx::cuda {

bool norm_a4(const Lin& w, int H, int R, const Launch& L) {
  return R > 16 && !L.round_rows && opts(L).norm_a4 && !w.packed() && w.q && prefill_rows_bf16(L, w.q, H) &&
         rmsnorm_nvfp4_takes(H);
}

bool lin_i8_row_f32_takes(const Lin& w, int K, int R, const Launch& L) {
  return w.packed() && w.blk.size() == 1 && gemm_blocks_i8_row_f32_takes(w.blk[0], K, R, L);
}

void norm_project(const float* x, float* h, float* out, int ld_out, int R, const Norm& n, const Lin& w, int N, int H,
                  const Launch& L, bool fused) {
  if (fused && lin_i8_row_f32_takes(w, H, R, L)) {
    if (w.blk[0].rows == N && rmsnorm_row_i8(x, H, n.w, n.offset, n.eps, R, H, L.scratch->q8, L.scratch->row_scale, L))
      return gemm_blocks_i8_row_staged(w.blk[0], H, out, ld_out, R, false, L);
    fused = false;  // the GEMM reads the norm's float32 rows
  }
  if (fused && norm_a4(w, H, R, L)) {  // the GEMM alone reads the norm's rows: in NVFP4, as it reads them
    gemm_presplit(w, N, H, out, ld_out, R, false, norm_a4_rows(x, H, n, R, H, L));
  } else if (fused) {
    rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, L, w.q8_inputs(), nullptr, lin_hi_only(w));
    gemm_presplit(w, N, H, out, ld_out, R, false, L);
  } else {
    rmsnorm(x, H, n.w, n.offset, n.eps, h, H, R, H, L.st);
    gemm(h, H, w, N, H, out, ld_out, R, false, L);
  }
}

void norm_and_project(const RowView& v, int R, const Norm& n, const Lin& w, int N, int H, bool fused) {
  norm_project(v.b.x, v.b.h, v.b.proj, v.ld_proj, R, n, w, N, H, v.L, fused);
}

bool residual16_pass(const Pass& ps) {
  if (ps.round || ps.rows <= 16) return false;
  return ps.s->m->res16;
}

bool residual16(const Pass& ps) { return ps.s->m->opt.fusion && !ps.capture && residual16_pass(ps); }

// Whether a fused producer may stage 1..16 rows directly into L.scratch (q8 or the three planes, Scratch::plane) for
// gemm_presplit: safe in both short prefill passes and 1..FLYX_MAX_ROWS rounds (L.round_rows only alters wide rounds,
// of more than 16 rows; L.scratch->q8 and the planes are dedicated per-launch staging buffers never overwritten by
// MoE/GDN/attention).
bool can_stage_lin(const Lin& w, int K, int R, const Launch& L) {
  if (!L.scratch || R <= 0 || R > FLYX_MAX_ROWS) return false;
  if (w.round.f32 || w.round.b16) return false;
  const size_t need = size_t(R) * size_t(K);
  if (w.packed())
    return w.q8_inputs() && K % 32 == 0 && need <= L.scratch->q8_round_cap;
  if (opts(L).row_gemms || R > L.scratch->planes_rows || K > L.scratch->planes_k) return false;
  if (w.q) return K % 64 == 0;
  return w.w != nullptr && K % 64 == 0 && (reinterpret_cast<uintptr_t>(w.w) & 15) == 0;
}

bool lin_present(const Lin& w) { return w.w != nullptr || w.q != nullptr || w.packed(); }

bool staged_pass_q8(const StagedX& x, const Pass& ps, bool fused, const Launch& L) {
  return fused && x.rows && x.q8 && !ps.round && ps.rows > FLYX_MAX_ROWS && !L.round_rows;
}

StagedX take_staged(const Pass& ps) { return ps.res ? std::exchange(ps.res->x_staged, {}) : StagedX{}; }

bool staged_for(const StagedX& x, const Lin& w, int K, int R, const Launch& L) {
  return x.rows && x.q8 == w.q8_inputs() && can_stage_lin(w, K, R, L);
}

bool carve_i8_row_w(const Scratch& sc, size_t w_bytes, size_t ws_bytes, int8_t*& w_row, float*& w_rs) {
  auto up256 = [](size_t v) { return (v + 255) & ~size_t(255); };
  const I8RowRoom room = i8_row_room(sc, true);
  if (room.hi - room.lo < up256(w_bytes) + up256(ws_bytes)) return false;
  w_row = reinterpret_cast<int8_t*>(room.lo);
  w_rs = reinterpret_cast<float*>(room.lo + up256(w_bytes));
  return true;
}

I8RowSplit i8_row_split_tail(const Scratch& sc) {
  I8RowSplit split;
  const I8RowRoom room = i8_row_room(sc, true);
  if (room.hi > room.lo && sc.q8_count) {
    split.parts = reinterpret_cast<void*>(room.lo);
    split.parts_bytes = size_t(room.hi - room.lo);
    split.counts = sc.q8_count;
    split.count_n = kQ8Tiles;
  }
  return split;
}

void capture_gather(const Pass& ps, int32_t proj, bool is_out, const float* src, int ld_src, int col_off, int cols,
                    const float* bias) {
  if (!ps.capture) return;
  const CaptureSubSlice& sl = ps.capture->slice(ps.sub);
  if (sl.n_rows <= 0) return;
  cudaStream_t st = ps.v.L.st;
  ps.capture->for_each(ps.cur_block, proj, [&](const CaptureHookDev& h) {
    float* dst = is_out ? h.out_dev : h.in_dev;
    if (!dst) return;
    gather_f32_rows(src, ld_src, col_off, cols, sl.src_rows, sl.dst_rows, sl.n_rows, dst, st);
    if (bias) add_bias(dst + size_t(sl.dst_off) * size_t(cols), cols, bias + col_off, sl.n_rows, cols, st);
  });
}

// Every layer's input of its own (Gemma 4's E2B / E4B): the tokens' table rows into pli, the embedded rows' projection
// (proj, free here) scaled, normed a layer's slice at a time and mixed in.
void per_layer_input_layer(const Pass& ps, const PerLayerInputBlock& q) {
  const RowView& rv = ps.v;
  const int R = ps.rows, W = q.width(), ld = ps.s->m->need.per_layer, H = ps.s->m->hidden;
  cudaStream_t st = rv.L.st;
  if (q.table.blk.data) embed_blocks(rv.b.tokens, q.table.blk, W, rv.b.pli, R, st);
  else embed(rv.b.tokens, q.table.table, W, rv.b.pli, R, st);
  gemm(rv.b.x, H, q.w_proj, W, H, rv.b.proj, rv.ld_proj, R, false, rv.L);
  scale_rows(rv.b.proj, rv.ld_proj, W, q.proj_scale, R, st);
  per_layer_inputs(rv.b.proj, rv.ld_proj, rv.b.pli, ld, q.layers, q.dim, q.norm.w, q.norm.offset, q.norm.eps,
                   q.table_scale, q.mix, R, st);
}

bool warm_side(const Pass& ps, const L2Ranges& r, bool ahead, int blocks) {
  auto* s = ps.s;
  const cudaStream_t st = ps.v.L.st;
  const SideStream& side = ahead ? s->ahead_side : s->expert_side;
  if (!r.count || !ps.res || !side.st || st != s->st) return false;  // a sequence's own stream (batched passes: not)
  if (ahead && blocks <= 0) return false;
  CK(cudaEventRecord(side.fork, st));
  CK(cudaStreamWaitEvent(side.st, side.fork, 0));
  Launch on = ps.v.L;
  on.st = side.st;
  const bool asked = ahead ? blocks_ahead(r, on, blocks) : l2_warm(r, side.st);
  CK(cudaEventRecord(side.join, side.st));
  (ahead ? ps.res->ahead_work : ps.res->expert_work) = true;
  return asked;
}

bool warm_mixer_in(const Pass& ps, const Block& b, int blocks) {
  L2Ranges r;
  if (const auto* g = std::get_if<GdnBlock>(&b))
    for (const BlockMat& w : g->w_in.blk) r.add(w, g->hidden);
  else if (const auto* a = std::get_if<AttnBlock>(&b))
    for (const BlockMat& w : a->w_in.blk) r.add(w, a->hidden);
  return warm_side(ps, r, true, blocks);
}

void add_round(L2Ranges& r, const Lin& w, size_t n) {
  if (w.round.b16) r.add(w.round.b16, n * 2);
  else r.add(w.round.f32, n * 4);
}

}  // namespace flyx::cuda
