// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta nets: the in-projection, the convolution and recurrence, the gated norm and the out projection.
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/regions/layer_parts.h"

namespace flyx::cuda {

bool gdn_q8_in16_takes(const GdnBlock& g, int H, int R, const Launch& L) {
  return !g.lora && g.gd.updates == 1 && !g.gd.gate_first && !g.gd.norm_per_head && g.w_in.packed() &&
         g.w_in.blk.size() == 1 && g.w_in.blk[0].rows == g.n_in() &&
         gemm_blocks_q8_0_bf16_takes(g.w_in.blk[0], H, R, L);
}

namespace {

// The gated norm and out projection of a GDN block's outputs o, rows ld_o apart.  The gated delta product's norm
// where the block's norm is its (the gate first, a norm per head) or the rows are not [R][vd] (a gated delta
// product's fusion=0 pass reads them from gdn_chunk's pseudo-rows: gdn_gated_norm's bits there, the gate after one
// weight's norm).
void gdn_out_project_from(const RowView& v, const GdnBlock& g, int R, bool fused, bool add16, const float* o,
                          int ld_o) {
  const GdnDims gd = g.gd;
  const int H = g.hidden, C = gd.C(), vd = g.v_width();
  const float* z = v.b.proj + C;
  const bool gdp_norm = gd.gate_first || gd.norm_per_head || ld_o != vd;
  // Where gemm takes the gated norm's float32 rows to per-row INT8 (lin_i8_row_f32_takes), the fused path writes
  // them too: rows the norm staged in 8 bits would reach that GEMM quantized twice (gemm_presplit's per-row repack).
  if (fused && !add16 && lin_i8_row_f32_takes(g.w_out, vd, R, v.L)) fused = false;
  if (fused) {
    if (gdp_norm)
      gdp_gated_norm_split(o, ld_o, z, v.ld_proj, g.gated.w, g.gated.eps, R, gd, v.L, g.w_out.q8_inputs());
    else
      gdn_gated_norm_split(o, z, v.ld_proj, g.gated.w, g.gated.eps, R, gd, v.L, g.w_out.q8_inputs());
    gemm_presplit(g.w_out, H, vd, v.b.x, H, R, !g.body_only, v.L);
  } else {
    if (gdp_norm)
      gdp_gated_norm(o, ld_o, z, v.ld_proj, g.gated.w, g.gated.eps, v.b.act, R, gd, v.L.st);
    else
      gdn_gated_norm(o, z, v.ld_proj, g.gated.w, g.gated.eps, v.b.act, R, gd, v.L.st, opts(v.L).tuning);
    if (add16) {  // h (H wide; gdn_o in a pass's buffers) is free past the gated norm
      gemm(v.b.act, vd, g.w_out, H, vd, v.b.h, H, R, false, v.L);
      add_rows_bf16(v.b.x, H, v.b.h, H, H, R, v.L.st);
    } else {
      gemm(v.b.act, vd, g.w_out, H, vd, v.b.x, H, R, !g.body_only, v.L);
    }
  }
}

}  // namespace

void gdn_out_project(const RowView& v, const GdnBlock& g, int R, bool fused, bool add16) {
  gdn_out_project_from(v, g, R, fused, add16, v.b.gdn_o, g.v_width());
}

// fused: the producers write the next GEMM's input already rounded (split for 1..16 rows,
// bf16 for more), so the GEMM reads it as is.
void gdn_layer(const Pass& ps, const GdnBlock& g, bool fused) {
  // Adapters (ABI 50) read float32 rows: the normed input (the fused producer writes them beside its staged ones,
  // norm_project_adapted) and the gated norm's output (gdn_round writes them beside its staged ones in a round, else
  // the generic producer); their products go to the in-projection's rows before the convolution and the gates read
  // them, then to the residual after the out projection.
  const bool capturing = ps.capture && ps.capture->has_block(ps.cur_block);
  const bool fused_mixer = capturing ? false : fused;
  if (g.lora || capturing) fused = false;  // outside gdn_round: the generic producers
  const RowView& rv = ps.v;
  auto* s = ps.s;
  GdnBuf& sb = s->gdn[size_t(g.state)];
  const GdnDims gd = g.gd;
  const int H = g.hidden, R = ps.rows, C = gd.C(), vd = g.v_width();
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  // A prefill pass with NVFP4 inputs: the in-projection's rows in bf16 (as vLLM and SGLang hold them), read by the
  // convolution, the gates and the gated norm; the proj buffer holds them (half its bytes).
  const bool x16 = residual16(ps);
  if (x16 && !fused) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
  // A prefill pass's Q8_0 in-projection where option q8_tma's kernel takes it: its rows in bf16 too, each float32 sum
  // rounded once (gemm_blocks_staged_q8_0_bf16) as the NVFP4 path below holds them.  Fused, the kernel writes them so
  // (half the bytes, and half again for the convolution's and the gated norm's reads); fusion=0, and a fused pass
  // whose bf16 launch is refused, round the float32 rows in place (round_rows_bf16): the same bits either way.
  // The gated delta product: u steps a row keep the in-projection's rows in float32 (as llama.cpp holds
  // them); its gated norm (the gate first, a norm per head) takes neither 16-bit row path below (their ends are the
  // gated delta net's norm), and at one step the rows are rounded in place where those paths would round them.
  const bool gdp = gd.updates > 1, gdp_norm = gd.gate_first || gd.norm_per_head;
  // Not where fusion=0's gemm takes the norm's float32 rows to per-row INT8 (lin_i8_row_f32_takes): fused, the kernel
  // reads the norm's 8-bit rows.  A body_only block's rows are staged either way (blocks_stage).
  const bool q8_in16 = !ps.round && R > FLYX_MAX_ROWS && !x16 && gdn_q8_in16_takes(g, H, R, L) &&
                       (g.body_only || !lin_i8_row_f32_takes(g.w_in, H, R, L));
  // A fused prefill pass on the in-projection's bf16 rows p16 (rv.ld_proj apart): conv and gates, the recurrence, the
  // gated norm and the out projection.  q and k go to the chunked recurrence in bf16 where it takes the pass
  // (gdn_conv_prep_out16, gdn_chunk_in16: its products round them to bf16 anyway, so the same bits).
  auto bf16_rows_pass = [&](const bf16* p16) {
    const GdnBufs bf{rv.b.pre.base, 0, rv.b.pre.rows_cap, gd, nullptr, g.conv_b, g.D};
    const int snap_row = s->pass_snap >= 0 ? s->pass_snap - s->position : -1;
    const int snap_sel = snap_row >= 0 ? kSlotExplicit + s->snap_slot : -1;
    const bf16 *b16 = p16 + C + vd, *a16 = b16 + gd.nv;
    const bool wide = fused_mixer && R > FLYX_MAX_ROWS;
    // O in bf16 too where the out projection takes 8-bit inputs (gdn_gated_norm_split_o16: O rounded once to bf16,
    // the gated norm's arithmetic on it unchanged; a prefill pass of more than 16 rows only), and with it v in bf16
    // between the convolution and the recurrence (gdn_conv_prep_all16, gdn_chunk_all16: v rounded once to bf16, the
    // state a warp's own in the scan).
    const bool o16_out = !ps.round && g.w_out.q8_inputs() && gdn_gated_norm_o16_takes(gd);
    bool o16 = false;
    if (wide && gdn_chunk_fits(sb.S, sb.s_stride, bf, rv.b.gdn_o, R) &&
        (o16_out ? gdn_conv_prep_all16(p16, rv.ld_proj, b16, a16, rv.ld_proj, g.conv_w, sb.win, sb.w_stride,
                                       kSlotCur, kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel,
                                       snap_row)
                 : gdn_conv_prep_out16(p16, rv.ld_proj, b16, a16, rv.ld_proj, g.conv_w, sb.win, sb.w_stride,
                                       kSlotCur, kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel,
                                       snap_row))) {
      o16 = o16_out;
      if (o16) {
        if (!gdn_chunk_all16(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, reinterpret_cast<bf16*>(rv.b.gdn_o),
                             R, st, snap_sel, snap_row))
          throw std::logic_error("cuda: the chunked recurrence refused bf16 q, k, v and O of a pass it takes");
      } else if (!gdn_chunk_in16(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, rv.b.gdn_o, R, st, snap_sel,
                                 snap_row)) {
        throw std::logic_error("cuda: the chunked recurrence refused bf16 q and k of a pass it takes");
      }
    } else {
      if (!(wide && gdn_conv_prep(p16, rv.ld_proj, b16, a16, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur,
                                  kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row))) {
        gdn_conv(p16, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, bf, kSlotCur, s->P, R, st,
                 snap_sel, snap_row);
        gdn_prep(bf, kSlotCur, b16, a16, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
      }
      if (!gdn_chunk(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, rv.b.gdn_o, R, st, snap_sel, snap_row))
        gdn_recur(sb.S, sb.s_stride, kSlotCur, kSlotCur, bf, kSlotCur, s->P, rv.b.gdn_o, R, nullptr, false, st);
    }
    bool gdn_out_done = false;
    // Where gemm takes the gated norm's float32 rows to per-row INT8 (lin_i8_row_f32_takes) and the per-row INT8
    // producer below does not write that GEMM's rows itself: float32 rows for gemm, as gdn_out_project_from writes
    // them, not 8-bit rows that would reach it quantized twice.
    const bool out_f32 = !x16 && lin_i8_row_f32_takes(g.w_out, vd, R, L);
    if (o16) {
      // Those float32 rows straight to per-row INT8 in the scratch's q8 and row_scale, as gemm's i8_row_quant_f32
      // writes them, and the out projection on them (gemm_blocks_i8_row_staged): fusion=0's bits.
      if (out_f32 && !ps.round && g.w_out.blk[0].rows == H && gdn_gated_norm_o16_row_i8_takes(gd, R, L)) {
        gdn_gated_norm_split_o16_row_i8(reinterpret_cast<const bf16*>(rv.b.gdn_o), p16 + C, rv.ld_proj, g.gated.w,
                                        g.gated.eps, R, gd, L);
        gemm_blocks_i8_row_staged(g.w_out.blk[0], vd, rv.b.x, H, R, !g.body_only, L);
        gdn_out_done = true;
      }
      if (gdn_out_done) {
      } else if (out_f32) {
        gdn_gated_norm(reinterpret_cast<const bf16*>(rv.b.gdn_o), p16 + C, rv.ld_proj, g.gated.w, g.gated.eps,
                       rv.b.act, R, gd, st, opts(L).tuning);
      } else {
        gdn_gated_norm_split_o16(reinterpret_cast<const bf16*>(rv.b.gdn_o), p16 + C, rv.ld_proj, g.gated.w, g.gated.eps,
                                 R, gd, L, true);
      }
    } else if (out_f32) {
      gdn_gated_norm(rv.b.gdn_o, p16 + C, rv.ld_proj, g.gated.w, g.gated.eps, rv.b.act, R, gd, st, opts(L).tuning);
    } else {
      gdn_gated_norm_split(rv.b.gdn_o, p16 + C, rv.ld_proj, g.gated.w, g.gated.eps, R, gd, L, g.w_out.q8_inputs());
    }
    if (gdn_out_done) {
      // g.w_out already ran on sc.q8 / sc.row_scale above
    } else if (out_f32) {
      gemm(rv.b.act, vd, g.w_out, H, vd, rv.b.x, H, R, !g.body_only, L);
    } else if (!x16) {
      gemm_presplit(g.w_out, H, vd, rv.b.x, H, R, !g.body_only, L);
    } else if (!gemm_staged_bf16(g.w_out.q, g.w_out.s, g.w_out.rs, H, vd, x16_of(rv), H, R, L, true)) {
      throw std::logic_error("cuda: a bf16 residual's out projection is a W4A4 GEMM");
    }
  };
  // q8_in16 on rows staged in 8 bits (blocks_stage, or the fused norm's): the bf16 rows and the rest of the pass
  // (true), else the float32 rows rounded to bf16 in place (false; the pass goes on below).
  auto q8_rows16 = [&]() {
    bf16* p16 = reinterpret_cast<bf16*>(rv.b.proj);
    if (fused && gemm_blocks_staged_q8_0_bf16(g.w_in.blk[0], H, p16, rv.ld_proj, R, L)) {
      bf16_rows_pass(p16);
      return true;
    }
    gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    round_rows_bf16(rv.b.proj, rv.ld_proj, g.n_in(), R, st);
    return false;
  };
  auto capture_gdn_in = [&](const float* in_src) {
    if (!capturing) return;
    const int b_cols = (gd.ssm ? 1 : gd.updates) * gd.nv;
    capture_gather(ps, FLYX_PROJ_GDN_QKV, false, in_src, H, 0, H);
    capture_gather(ps, FLYX_PROJ_GDN_Z, false, in_src, H, 0, H);
    capture_gather(ps, FLYX_PROJ_GDN_B, false, in_src, H, 0, H);
    if (!gd.ssm) capture_gather(ps, FLYX_PROJ_GDN_A, false, in_src, H, 0, H);
    capture_gather(ps, FLYX_PROJ_GDN_QKV, true, rv.b.proj, rv.ld_proj, 0, C);
    capture_gather(ps, FLYX_PROJ_GDN_Z, true, rv.b.proj, rv.ld_proj, C, vd);
    capture_gather(ps, FLYX_PROJ_GDN_B, true, rv.b.proj, rv.ld_proj, C + vd, b_cols);
    if (!gd.ssm) capture_gather(ps, FLYX_PROJ_GDN_A, true, rv.b.proj, rv.ld_proj, C + vd + b_cols, gd.nv);
  };
  if (g.body_only) {
    const bool staged = fused && ps.res && ps.res->x_staged && ps.res->x_staged_q8 == g.w_in.q8_inputs() &&
                        can_stage_lin(g.w_in, H, R, L);
    // more than 16 rows: staged by the HC MIX before (x_staged_pass_q8), else here
    const bool staged_pass = g.w_in.q8_inputs() && x_staged_pass_q8(ps, fused, L);
    const bool staged_i8_row = ps.res && ps.res->x_staged_i8_row;
    if (ps.res) {
      ps.res->x_staged = false;
      ps.res->x_staged_moe_q8 = false;
      ps.res->x_staged_i8_row = false;
    }
    if (staged_i8_row) {
      gemm_blocks_i8_row_staged(g.w_in.blk[0], H, rv.b.proj, rv.ld_proj, R, false, L);
    } else if (q8_in16) {
      if (!staged_pass) blocks_stage(rv.b.x, H, H, R, L, true);
      if (capturing) {
        gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
        capture_gdn_in(rv.b.x);
        round_rows_bf16(rv.b.proj, rv.ld_proj, g.n_in(), R, st);
      } else if (q8_rows16()) {
        return;
      }
    } else if (staged || staged_pass) {
      gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
      capture_gdn_in(rv.b.x);
    } else {
      gemm(rv.b.x, H, g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
      capture_gdn_in(rv.b.x);
    }
  } else if (q8_in16 && fused) {  // the fused norm stages its rows in 8 bits (norm_project's)
    rmsnorm_split(rv.b.x, H, g.norm.w, g.norm.offset, g.norm.eps, R, H, L, true);
    if (q8_rows16()) return;
  } else if (!ps.round && fused && R > 16 && !g.w_in.packed() && g.w_in.q && !gdp && !gdp_norm) {
    bf16* p16 = reinterpret_cast<bf16*>(rv.b.proj);
    if (norm_a4(g.w_in, H, R, L)) {  // the in-projection's GEMM alone reads the norm's rows: in NVFP4, as it reads them
      const Launch a4 = x16 ? norm_a4_rows(x16_of(rv), H, g.norm, R, H, L) : norm_a4_rows(rv.b.x, H, g.norm, R, H, L);
      if (!gemm_staged_bf16(g.w_in.q, g.w_in.s, g.w_in.rs, g.n_in(), H, p16, rv.ld_proj, R, a4))
        throw std::logic_error("cuda: a fused norm's NVFP4 rows refused by the W4A4 in-projection");
      bf16_rows_pass(p16);
      return;
    }
    if (x16) rmsnorm_split(x16_of(rv), H, g.norm.w, g.norm.offset, g.norm.eps, R, H, L, g.w_in.q8_inputs());
    else rmsnorm_split(rv.b.x, H, g.norm.w, g.norm.offset, g.norm.eps, R, H, L, g.w_in.q8_inputs());
    if (gemm_staged_bf16(g.w_in.q, g.w_in.s, g.w_in.rs, g.n_in(), H, p16, rv.ld_proj, R, L)) {
      bf16_rows_pass(p16);
      return;
    }
    if (x16) throw std::logic_error("cuda: a bf16 residual's in-projection is a W4A4 GEMM");
    gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
  } else if (g.lora) {  // the producer's float32 rows (beside a fused one's staged ones) for the adapters
    if (capturing) {
      rmsnorm(rv.b.x, H, g.norm.w, g.norm.offset, g.norm.eps, rv.b.h, H, R, H, st);
      if (g.lora.in_rank > 0) {
        lora_begin(rv, g.lora.down_in(), g.lora.in_rank, rv.b.h, H, H, R, s->m->need.lora, L);
        gemm(rv.b.h, H, g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, lora_base_launch(L, g.lora.in_rank, R));
        const int out[4] = {C, vd, gd.nv, gd.nv};
        lora_in_end(rv, g.lora, 4, out, rv.b.h, H, H, R, s->m->need.lora, L);
      } else {
        gemm(rv.b.h, H, g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
      }
    } else if (g.lora.in_rank > 0) {
      norm_project_adapted(rv, R, g.norm, g.w_in, g.n_in(), H, fused_mixer, g.lora, s->m->need.lora);
      const int out[4] = {C, vd, gd.nv, gd.nv};
      lora_in_end(rv, g.lora, 4, out, rv.b.h, H, H, R, s->m->need.lora, L);
    } else {
      norm_and_project(rv, R, g.norm, g.w_in, g.n_in(), H, fused_mixer);
    }
    capture_gdn_in(rv.b.h);
  } else {
    if (capturing) {
      rmsnorm(rv.b.x, H, g.norm.w, g.norm.offset, g.norm.eps, rv.b.h, H, R, H, st);
      gemm(rv.b.h, H, g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    } else {
      norm_and_project(rv, R, g.norm, g.w_in, g.n_in(), H, fused);
    }
    capture_gdn_in(rv.b.h);
    // the fused path's bf16 rows (one update: the gated delta net's, and its gated norm's beside them)
    if (!ps.round && R > 16 && !g.w_in.packed() && !gdp && prefill_rows_bf16(L, g.w_in.q, H))
      round_rows_bf16(rv.b.proj, rv.ld_proj, g.n_in(), R, st);
    if (q8_in16) round_rows_bf16(rv.b.proj, rv.ld_proj, g.n_in(), R, st);  // fusion=0: the fused path's bf16 rows
  }
  // (a round of several sequences: the rest in regions/batch_hc.cpp.  A model with adapters shares no round,
  // batch_hc.cpp hc_model: fused is fused_mixer there.)
  if (ps.batch) return gdn_seqs(ps, g, fused);
  const float* b = rv.b.proj + C + vd;
  const float* a = b + gd.updates * gd.nv;  // b: a row's u nv betas' inputs
  // Plain decoding (no drafts) always keeps its one row: the pass writes the
  // next window and state instead of the commit folding them (same bits, one
  // pass fewer).
  const bool direct = ps.round && ps.p->width == 0;
  const int next = direct ? kSlotNext : -1;
  const TreeRows* tree = tree_of(ps);
  // The out projection's weights (GGML blocks) asked of L2 as the mixer starts (blocks_ahead): the mixer reads little
  // from memory but the state, which it loads behind the in-projection, so the bytes travel on an idle bus and the
  // projection finds them in L2.  On the GPUs whose tuning table names the blocks to ask from (gdn_ahead_blocks:
  // measured as its entry in variants/sm120/tables/rtx5090.toml says; option gdn_ahead_blocks).
  if (const int ahead = opts(L).gdn_ahead_blocks; ps.round && ahead > 0) {
    L2Ranges r;
    for (const BlockMat& w : g.w_out.blk) r.add(w, vd);
    warm_side(ps, r, true, ahead);
  }
  if (fused_mixer && ps.round) {
    GdnBufs replay = g.round_bufs(sb.replay);
    replay.d.sigmoid_output = g.gd.sigmoid_output;
    replay.d.gate_first = g.gd.gate_first;
    replay.d.norm_per_head = g.gd.norm_per_head;
    if (gdn_round_fits(replay.d, R, sb.S, sb.s_stride, L, g.w_out.q8_inputs(), tree != nullptr)) {
      if (gdn_round(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                    g.gated.w, g.gated.eps, replay, s->P, R, nullptr, L, g.w_out.q8_inputs(), 0, 0,
                    g.lora.out_rank > 0 ? rv.b.act : nullptr, tree)) {
        if (g.lora.out_rank > 0)
          lora_begin(rv, g.lora.down_out(), g.lora.out_rank, rv.b.act, vd, vd, R, s->m->need.lora, L);
        gemm_presplit(g.w_out, H, vd, rv.b.x, H, R, !g.body_only, lora_base_launch(L, g.lora.out_rank, R));
        if (g.lora.out_rank > 0) lora_out_end(rv, g.lora, 4, rv.b.act, vd, vd, H, R, s->m->need.lora, L);  // the gated norm's rows
        return;
      }
    }
  }
  const float* o = rv.b.gdn_o;  // the recurrence's outputs, rows ld_o apart
  int ld_o = vd;
  if (ps.round) {
    const GdnBufs bf = g.round_bufs(sb.replay);
    if (!(fused_mixer && gd.ssm &&
          ssm_round_recur(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log,
                          g.dt_bias, bf, s->P, rv.b.gdn_o, R, L, tree))) {
      gdn_conv(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, next, kSkipIfStopped, bf, kSlotCur, s->P,
               R, st, -1, -1, tree);
      gdn_prep(bf, kSlotCur, b, a, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
      if (!tree) {
        gdn_recur(sb.S, sb.s_stride, kSlotCur, next, bf, kSlotCur, s->P, rv.b.gdn_o, R, nullptr,
                  direct ? kSkipIfStopped : kSkipNever, st);
      } else if (!gdn_recur_tree(sb.S, sb.s_stride, kSlotCur, bf, kSlotCur, s->P, rv.b.gdn_o, R, tree, st)) {
        throw std::runtime_error("tree rounds: a gated delta net of key dim " + std::to_string(gd.dk) +
                                 " (16 to 128 with an aligned state are taken)");
      }
    }
  } else if (gdp && gdn_chunk_takes(gd.one_update())) {
    // A gated delta product's pass on gdn_chunk's pseudo-rows (numerics.md: K): token t's u updates are rows u t ..
    // u t + u - 1 (its decay on the first, its q on the last), from position u pos0, a chunk boundary exactly where
    // pos0 is one; its output is row u t + u - 1's.  gdp_conv_prep writes them from the in-projection's rows and
    // gdp_chunk writes the tokens' outputs alone; fusion=0 spreads gdn_conv and gdn_prep's token set (RowBufs::pre,
    // before the pseudo set) into them for gdn_chunk: the same bits.
    const int u = gd.updates;
    const int snap_row = s->pass_snap >= 0 ? s->pass_snap - s->position : -1;
    const int snap_sel = snap_row >= 0 ? kSlotExplicit + s->snap_slot : -1;
    GdnBufs pseudo = rv.b.gdp_pseudo;
    pseudo.d = gd.one_update();
    float* const out = rv.b.gdp_out;
    if (!pseudo.base || !out || !gdn_chunk_fits(sb.S, sb.s_stride, pseudo, out, u * R) ||
        !gdp_chunk_fits(sb.S, sb.s_stride, pseudo, out, R))
      throw std::logic_error("cuda: a gated delta product's pass without the pseudo-rows gdn_chunk takes");
    bool took;
    if (s->m->opt.fusion) {
      gdp_conv_prep(rv.b.proj, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, gd,
                    pseudo, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row);
      took = gdp_chunk(sb.S, sb.s_stride, kSlotCur, pseudo, s->P, s->position, out, R, st, snap_sel, snap_row);
      o = out;
    } else {
      const GdnBufs tok{rv.b.pre.base, 0, rv.b.pre.rows_cap, gd, nullptr};
      if (!tok.base || tok.base + tok.floats() > pseudo.base)
        throw std::logic_error("cuda: a gated delta product's fusion=0 pass without its token set");
      gdn_conv(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, kSkipNever, tok, kSlotCur,
               s->P, R, st, snap_sel, snap_row);
      gdn_prep(tok, kSlotCur, b, a, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
      gdp_spread(tok, pseudo, R, st);
      took = gdn_chunk(sb.S, sb.s_stride, kSlotCur, pseudo, s->P, u * s->position, out, u * R, st, snap_sel,
                       snap_row >= 0 ? u * snap_row : -1);
      o = out + size_t(u - 1) * vd;
      ld_o = u * vd;
    }
    if (!took) throw std::logic_error("cuda: the chunked recurrence refused a gated delta product's pseudo-rows");
  } else {
    // the shared prefill scratch, this block's dims
    const GdnBufs bf{rv.b.pre.base, 0, rv.b.pre.rows_cap, gd, nullptr, g.conv_b, g.D};
    // The pass's chunk boundary for checkpoint() (checkpoints.cpp): window and state there to the snapshot slot.
    const int snap_row = s->pass_snap >= 0 ? s->pass_snap - s->position : -1;
    const int snap_sel = snap_row >= 0 ? kSlotExplicit + s->snap_slot : -1;
    // conv and prep in one kernel (the same bits) where it takes the pass; fusion=0 keeps the two.  Where the chunked
    // recurrence takes the pass too, q and k go to it in bf16 (its products round them so: the same bits).
    const bool wide = fused_mixer && R > FLYX_MAX_ROWS;
    if (wide && gdn_chunk_fits(sb.S, sb.s_stride, bf, rv.b.gdn_o, R) &&
        gdn_conv_prep_out16(rv.b.proj, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur,
                            kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row)) {
      if (!gdn_chunk_in16(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, rv.b.gdn_o, R, st, snap_sel, snap_row))
        throw std::logic_error("cuda: the chunked recurrence refused bf16 q and k of a pass it takes");
    } else {
      if (!(wide && gdn_conv_prep(rv.b.proj, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur,
                                  kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row))) {
        gdn_conv(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, kSkipNever, bf, kSlotCur,
                 s->P, R, st, snap_sel, snap_row);
        gdn_prep(bf, kSlotCur, b, a, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
      }
      // fusion=0 parity with bf16_rows_pass's o16 path (gdn_conv_prep_all16 + gdn_chunk_all16): round v and O to
      // bf16 in place so Gate 2 matches fused wide Q8_0 prefill.
      const bool o16_unfused = !fused_mixer && q8_in16 && R > FLYX_MAX_ROWS && g.w_out.q8_inputs() &&
                               gdn_gated_norm_o16_takes(gd) && gdn_chunk_fits(sb.S, sb.s_stride, bf, rv.b.gdn_o, R);
      if (o16_unfused) round_rows_bf16(bf.base + bf.o_v(), vd, vd, R, st);
      // Chunks on tensor cores where the shapes allow (numerics.md: P, K); s->position is the pass's first row.  A
      // gated delta product's pass where gdn_chunk does not take its pseudo-rows (a GPU without the chunked prefill,
      // other dims) runs the recurrence token by token.
      if (!gdn_chunk(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, rv.b.gdn_o, R, st, snap_sel, snap_row))
        gdn_recur(sb.S, sb.s_stride, kSlotCur, kSlotCur, bf, kSlotCur, s->P, rv.b.gdn_o, R, nullptr, false, st);
      if (o16_unfused) round_rows_bf16(rv.b.gdn_o, vd, vd, R, st);
    }
  }
  if (capturing) {
    const float* z = rv.b.proj + C;
    const bool use_gdp_norm = gdp_norm || ld_o != vd;
    if (use_gdp_norm)
      gdp_gated_norm(o, ld_o, z, rv.ld_proj, g.gated.w, g.gated.eps, rv.b.act, R, gd, st);
    else
      gdn_gated_norm(o, z, rv.ld_proj, g.gated.w, g.gated.eps, rv.b.act, R, gd, st, opts(L).tuning);
    capture_gather(ps, FLYX_PROJ_GDN_OUT, false, rv.b.act, vd, 0, vd);
    const bool add16 = residual16_pass(ps);
    const bool want_out = ps.capture->wants_out(ps.cur_block, FLYX_PROJ_GDN_OUT);
    if (add16 && !g.lora) {
      gemm(rv.b.act, vd, g.w_out, H, vd, rv.b.h, H, R, false, L);
      if (want_out) capture_gather(ps, FLYX_PROJ_GDN_OUT, true, rv.b.h, H, 0, H);
      add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
    } else if (g.body_only) {
      gemm(rv.b.act, vd, g.w_out, H, vd, rv.b.x, H, R, false, L);
      if (g.lora.out_rank > 0) lora_out(rv, g.lora, 4, rv.b.act, vd, vd, H, R, s->m->need.lora, L);
      if (want_out) capture_gather(ps, FLYX_PROJ_GDN_OUT, true, rv.b.x, H, 0, H);
    } else {
      gemm(rv.b.act, vd, g.w_out, H, vd, rv.b.x, H, R, true, L);
      if (g.lora.out_rank > 0) lora_out(rv, g.lora, 4, rv.b.act, vd, vd, H, R, s->m->need.lora, L);
      if (want_out) {
        gemm(rv.b.act, vd, g.w_out, H, vd, rv.b.h, H, R, false, L);
        if (g.lora.out_rank > 0) {
          lora_begin(rv, g.lora.down_out(), g.lora.out_rank, rv.b.act, vd, vd, R, s->m->need.lora, L);
          lora_out_end(rv, g.lora, 4, rv.b.act, vd, vd, H, R, s->m->need.lora, L, rv.b.h);
        }
        capture_gather(ps, FLYX_PROJ_GDN_OUT, true, rv.b.h, H, 0, H);
      }
    }
    return;
  }
  gdn_out_project_from(rv, g, R, fused, residual16_pass(ps), o, ld_o);
  if (g.lora.out_rank > 0) lora_out(rv, g.lora, 4, rv.b.act, vd, vd, H, R, s->m->need.lora, L);  // the gated norm's rows
}

}  // namespace flyx::cuda
