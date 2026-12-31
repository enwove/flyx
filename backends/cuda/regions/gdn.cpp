// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta nets: the in-projection, the convolution and recurrence, the gated norm and the out projection.
#include <type_traits>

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

// The gated norm of a GDN block's outputs o, rows ld_o apart, by the gates' inputs z in the in-projection's rows
// (float32, or a prompt pass's bf16 ones), and the out projection, onto x (x16: in bf16, residual16; add16: the
// generic ops' sum rounded to it, residual16_pass).  The gated delta product's norm where the block's norm is its (the
// gate first, a norm per head) or the rows are not [R][vd] (a gated delta product's fusion=0 pass reads them from
// gdn_chunk's pseudo-rows: gdn_gated_norm's bits there, the gate after one weight's norm).
template <class O, class Z>
void norm_out_project(const RowView& v, const GdnBlock& g, int R, bool fused, const O* o, int ld_o, const Z* z,
                      bool add16 = false, bool x16 = false) {
  constexpr bool kO16 = std::is_same_v<O, bf16>, kZ16 = std::is_same_v<Z, bf16>;
  const Launch& L = v.L;
  const GdnDims gd = g.gd;
  const Norm& n = g.gated;
  const int H = g.hidden, vd = g.v_width();
  const bool gdp_norm = gd.gate_first || gd.norm_per_head || ld_o != vd, q8 = g.w_out.q8_inputs();
  if (kZ16 && gdp_norm) throw std::logic_error("cuda: a gated delta product's norm on bf16 rows");
  // Where gemm takes the gated norm's float32 rows to per-row INT8 (lin_i8_row_f32_takes), the fused path writes
  // them too: rows the norm staged in 8 bits would reach that GEMM quantized twice (gemm_presplit's per-row repack).
  if (fused && !add16 && !x16 && lin_i8_row_f32_takes(g.w_out, vd, R, L)) {
    if constexpr (kO16)  // straight to per-row INT8 in the scratch's q8 and row_scale, as gemm's i8_row_quant_f32 does
      if (g.w_out.blk[0].rows == H && gdn_gated_norm_o16_row_i8_takes(gd, R, L)) {
        gdn_gated_norm_split_o16_row_i8(o, z, v.ld_proj, n.w, n.eps, R, gd, L);
        return gemm_blocks_i8_row_staged(g.w_out.blk[0], vd, v.b.x, H, R, !g.body_only, L);
      }
    fused = false;
  }
  if (fused) {
    if constexpr (kO16) gdn_gated_norm_split_o16(o, z, v.ld_proj, n.w, n.eps, R, gd, L, q8);
    else if constexpr (kZ16) gdn_gated_norm_split(o, z, v.ld_proj, n.w, n.eps, R, gd, L, q8);
    else if (gdp_norm) gdp_gated_norm_split(o, ld_o, z, v.ld_proj, n.w, n.eps, R, gd, L, q8);
    else gdn_gated_norm_split(o, z, v.ld_proj, n.w, n.eps, R, gd, L, q8);
    if (!x16) return gemm_presplit(g.w_out, H, vd, v.b.x, H, R, !g.body_only, L);
    if (!gemm_staged_bf16(g.w_out.q, g.w_out.s, g.w_out.rs, H, vd, x16_of(v), H, R, L, true))
      throw std::logic_error("cuda: a bf16 residual's out projection is a W4A4 GEMM");
    return;
  }
  if constexpr (kO16 || kZ16) gdn_gated_norm(o, z, v.ld_proj, n.w, n.eps, v.b.act, R, gd, L.st, opts(L).tuning);
  else if (gdp_norm) gdp_gated_norm(o, ld_o, z, v.ld_proj, n.w, n.eps, v.b.act, R, gd, L.st);
  else gdn_gated_norm(o, z, v.ld_proj, n.w, n.eps, v.b.act, R, gd, L.st, opts(L).tuning);
  if (!add16) return last_linear(v, gdn_last(v, g), R, false, v.b.x, !g.body_only, L);
  // h (H wide; gdn_o in a pass's buffers) is free past the gated norm
  last_linear(v, gdn_last(v, g), R, false, v.b.h, false, L);
  add_rows_bf16(v.b.x, H, v.b.h, H, H, R, L.st);
}

}  // namespace

void gdn_in_project(const RowView& v, const GdnBlock& g, int R, bool fused) {
  const int H = g.hidden, vd = g.v_width();
  norm_project_adapted(v, R, g.norm, g.w_in, g.n_in(), H, fused, g.lora);
  const int out[4] = {g.gd.C(), vd, g.gd.nv, g.gd.nv};  // q | k | v's columns, the gate's, b and a
  lora_in_end(v, g.lora, 4, out, v.b.h, H, H, R, v.L);
}

LastLin gdn_last(const RowView& v, const GdnBlock& g) {
  return {g.w_out, g.hidden, g.v_width(), v.b.act, g.v_width(), g.lora, 4};
}

void gdn_out_project(const RowView& v, const GdnBlock& g, int R, bool fused) {
  norm_out_project(v, g, R, fused, v.b.gdn_o, g.v_width(), v.b.proj + g.gd.C());
}

namespace {

// A gated delta net's layer: the in-projection, the convolution over q | k | v, the recurrence, the gated norm and the
// out projection.  A round runs from its state to the replay's slots (commit folds the accepted rows), a prompt pass
// in place.
struct Gdn {
  const Pass& ps;
  const GdnBlock& g;
  const bool layer_fused;

  const RowView& rv = ps.v;
  const Launch& L = rv.L;
  const cudaStream_t st = L.st;
  flyx_seq* const s = ps.s;
  GdnBuf& sb = s->gdn[size_t(g.state)];
  const bool capturing = ps.capture && ps.capture->has_block(ps.cur_block);
  const bool mixer_fused = layer_fused && !capturing;
  // The producers write the next GEMM's input already rounded (split for 1..16 rows, bf16 for more), so the GEMM reads
  // it as is.  Adapters (ABI 50) read float32 rows: the normed input (the fused producer writes them beside its staged
  // ones, norm_project_adapted) and the gated norm's output (gdn_round writes them beside its staged ones in a round,
  // else the generic producer); their products go to the in-projection's rows before the convolution and the gates read
  // them, then to the residual after the out projection.
  const bool fused = mixer_fused && !g.lora;

  const GdnDims gd = g.gd;
  const int H = g.hidden, R = ps.rows, C = gd.C(), vd = g.v_width();
  const bool wide = !ps.round && R > FLYX_MAX_ROWS;
  // A prefill pass with NVFP4 inputs: the in-projection's rows in bf16 (as vLLM and SGLang hold them), read by the
  // convolution, the gates and the gated norm; the proj buffer holds them (half its bytes).
  const bool x16 = residual16(ps);
  // The gated delta product: u steps a row keep the in-projection's rows in float32 (as llama.cpp holds
  // them); its gated norm (the gate first, a norm per head) takes neither 16-bit row path below (their ends are the
  // gated delta net's norm), and at one step the rows are rounded in place where those paths would round them.
  const bool gdp = gd.updates > 1, gdp_norm = gd.gate_first || gd.norm_per_head;
  // A prefill pass's Q8_0 in-projection where option q8_tma's kernel takes it: its rows in bf16 too, each float32 sum
  // rounded once (gemm_blocks_staged_q8_0_bf16) as the NVFP4 path holds them.  Fused, the kernel writes them so
  // (half the bytes, and half again for the convolution's and the gated norm's reads); fusion=0, and a fused pass
  // whose bf16 launch is refused, round the float32 rows in place (round_rows_bf16): the same bits either way.
  // Not where fusion=0's gemm takes the norm's float32 rows to per-row INT8 (lin_i8_row_f32_takes): fused, the kernel
  // reads the norm's 8-bit rows.  A body_only block's rows are staged either way (blocks_stage).
  const bool q8_in16 =
      wide && !x16 && gdn_q8_in16_takes(g, H, R, L) && (g.body_only || !lin_i8_row_f32_takes(g.w_in, H, R, L));
  // The pass's chunk boundary for checkpoint() (checkpoints.cpp): window and state there to the snapshot slot.
  const int snap_row = !ps.round && s->pass_snap >= 0 ? s->pass_snap - s->position : -1;
  const int snap_sel = snap_row >= 0 ? kSlotExplicit + s->snap_slot : -1;

  void run() {
    if (x16 && !fused) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
    const bool rows16 = project_in();
    // (a round of several sequences: the rest in regions/batch_hc.cpp.  A model with adapters shares no round,
    // batch_hc.cpp hc_model: fused is mixer_fused there.)
    if (ps.batch) return gdn_seqs(ps, g, fused);
    if (ps.round) return round();
    if (rows16) return pass(p16());
    if (gdp && gdn_chunk_takes(gd.one_update())) return product_pass();
    pass(rv.b.proj);
  }

  // ---- the in-projection: its rows into proj, in bf16 (true) or in float32

  bf16* p16() const { return reinterpret_cast<bf16*>(rv.b.proj); }

  bool project_in() {
    if (g.body_only) return project_body();
    if (q8_in16 && fused) {  // the fused norm stages its rows in 8 bits (norm_project's)
      rmsnorm_split(rv.b.x, H, g.norm.w, g.norm.offset, g.norm.eps, R, H, L, true);
      return project_q8_rows16();
    }
    if (wide && fused && !g.w_in.packed() && g.w_in.q && !gdp && !gdp_norm)
      return x16 ? project_nvfp4(x16_of(rv)) : project_nvfp4(rv.b.x);
    gdn_in_project(rv, g, R, mixer_fused);
    capture_in(rv.b.h);
    // the fused path's bf16 rows (one update: the gated delta net's, and its gated norm's beside them)
    if (q8_in16 || (wide && !g.lora && !g.w_in.packed() && !gdp && prefill_rows_bf16(L, g.w_in.q, H))) round_in();
    return false;
  }

  bool project_body() {
    const StagedX x_in = take_staged(ps);
    // more than 16 rows: staged by the HC MIX before, else here
    const bool staged_pass = g.w_in.q8_inputs() && staged_pass_q8(x_in, ps, fused, L);
    if (x_in.i8_row) {
      gemm_blocks_i8_row_staged(g.w_in.blk[0], H, rv.b.proj, rv.ld_proj, R, false, L);
      return false;
    }
    if (q8_in16) {
      if (!staged_pass) blocks_stage(rv.b.x, H, H, R, L, true);
      return project_q8_rows16();
    }
    if (staged_pass || (fused && staged_for(x_in, g.w_in, H, R, L)))
      gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    else
      gemm(rv.b.x, H, g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    capture_in(rv.b.x);
    return false;
  }

  // q8_in16 on rows staged in 8 bits (blocks_stage, or the fused norm's)
  bool project_q8_rows16() {
    if (fused && gemm_blocks_staged_q8_0_bf16(g.w_in.blk[0], H, p16(), rv.ld_proj, R, L)) return true;
    gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    capture_in(rv.b.x);
    round_in();
    return false;
  }

  template <class T>
  bool project_nvfp4(const T* x) {
    const Launch on = norm_for(x, g.norm, g.w_in, H, R, L);
    if (gemm_staged_bf16(g.w_in.q, g.w_in.s, g.w_in.rs, g.n_in(), H, p16(), rv.ld_proj, R, on)) return true;
    if (x16 || on.a4_k)
      throw std::logic_error("cuda: a bf16 residual's rows, or a fused norm's NVFP4 ones, refused by the W4A4 GEMM");
    gemm_presplit(g.w_in, g.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    return false;
  }

  void round_in() { round_rows_bf16(rv.b.proj, rv.ld_proj, g.n_in(), R, st); }

  void capture_in(const float* in) {
    if (!capturing) return;
    const int betas = (gd.ssm ? 1 : gd.updates) * gd.nv;
    const auto linear = [&](int proj, int at, int cols) {
      capture_gather(ps, proj, false, in, H, 0, H);
      capture_gather(ps, proj, true, rv.b.proj, rv.ld_proj, at, cols);
    };
    linear(FLYX_PROJ_GDN_QKV, 0, C);
    linear(FLYX_PROJ_GDN_Z, C, vd);
    linear(FLYX_PROJ_GDN_B, C + vd, betas);
    if (!gd.ssm) linear(FLYX_PROJ_GDN_A, C + vd + betas, gd.nv);
  }

  // ---- a round

  void round() {
    // The out projection's weights (GGML blocks) asked of L2 as the mixer starts (blocks_ahead): the mixer reads little
    // from memory but the state, which it loads behind the in-projection, so the bytes travel on an idle bus and the
    // projection finds them in L2.  On the GPUs whose tuning table names the blocks to ask from (gdn_ahead_blocks:
    // measured as its entry in variants/sm120/tables/rtx5090.toml says; option gdn_ahead_blocks).
    if (const int ahead = opts(L).gdn_ahead_blocks; ahead > 0) {
      L2Ranges r;
      for (const BlockMat& w : g.w_out.blk) r.add(w, vd);
      warm_side(ps, r, true, ahead);
    }
    // Plain decoding (no drafts) always keeps its one row: the pass writes the next window and state instead of the
    // commit folding them (same bits, one pass fewer).
    const bool direct = ps.p->width == 0;
    const int next = direct ? kSlotNext : -1;
    const TreeRows* const tree = tree_of(ps);
    if (mixer_fused && round_in_one(next, tree))
      return last_linear(rv, gdn_last(rv, g), R, true, rv.b.x, !g.body_only, L);
    const GdnBufs bf = g.round_bufs(sb.replay);
    const float *b = rv.b.proj + C + vd, *a = b + gd.updates * gd.nv;  // b: a row's u nv betas' inputs
    if (!(mixer_fused && gd.ssm &&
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
    project_out(rv.b.gdn_o, vd, rv.b.proj);
  }

  // The whole mixer in one kernel, its gated norm's rows staged for the out projection.
  bool round_in_one(int next, const TreeRows* tree) {
    GdnBufs replay = g.round_bufs(sb.replay);
    replay.d.sigmoid_output = gd.sigmoid_output;
    replay.d.gate_first = gd.gate_first;
    replay.d.norm_per_head = gd.norm_per_head;
    const bool q8 = g.w_out.q8_inputs();
    return gdn_round_fits(replay.d, R, sb.S, sb.s_stride, L, q8, tree != nullptr) &&
           gdn_round(rv.b.proj, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                     g.gated.w, g.gated.eps, replay, s->P, R, nullptr, L, q8, 0, 0,
                     g.lora.out_rank > 0 ? rv.b.act : nullptr, tree);
  }

  // ---- a prompt pass, in the shared prefill scratch, this block's dims

  // On the in-projection's rows p, in float32 or in bf16.
  template <class T>
  void pass(const T* p) {
    const GdnBufs bf{rv.b.pre.base, 0, rv.b.pre.rows_cap, gd, nullptr, g.conv_b, g.D};
    const T *const b = p + C + vd, *const a = b + gd.updates * gd.nv;
    float* const o = rv.b.gdn_o;
    const bool chunks = gdn_chunk_fits(sb.S, sb.s_stride, bf, o, R);
    // O in bf16 where the out projection takes 8-bit inputs (gdn_gated_norm_split_o16: O rounded once to bf16, the
    // gated norm's arithmetic on it unchanged), and with it v in bf16 between the convolution and the recurrence
    // (gdn_conv_prep_all16, gdn_chunk_all16: v rounded once to bf16, the state a warp's own in the scan).
    const bool all16 = wide && chunks && g.w_out.q8_inputs() && gdn_gated_norm_o16_takes(gd);
    if constexpr (std::is_same_v<T, bf16>)
      if (all16 && gdn_conv_prep_all16(p, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur,
                                       kSlotCur, bf, kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row)) {
        bf16* const o16 = reinterpret_cast<bf16*>(o);
        if (!gdn_chunk_all16(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, o16, R, st, snap_sel, snap_row))
          throw std::logic_error("cuda: the chunked recurrence refused bf16 q, k, v and O of a pass it takes");
        return project_out(o16, vd, p);
      }
    // conv and prep in one kernel (the same bits) where it takes the pass; fusion=0 keeps the two.  Where the chunked
    // recurrence takes the pass too, q and k go to it in bf16 (its products round them so: the same bits).
    if (mixer_fused && wide && chunks &&
        gdn_conv_prep_out16(p, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, bf,
                            kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row)) {
      if (!gdn_chunk_in16(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, o, R, st, snap_sel, snap_row))
        throw std::logic_error("cuda: the chunked recurrence refused bf16 q and k of a pass it takes");
      return project_out(o, vd, p);
    }
    if (!(mixer_fused && wide &&
          gdn_conv_prep(p, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, bf,
                        kSlotCur, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row))) {
      conv(p, bf);
      gdn_prep(bf, kSlotCur, b, a, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
    }
    // fusion=0 of the bf16 v and O above: rounded in place (Gate 2)
    const bool round_vo = !mixer_fused && q8_in16 && all16;
    if (round_vo) round_rows_bf16(bf.base + bf.o_v(), vd, vd, R, st);
    // Chunks on tensor cores where the shapes allow (numerics.md: P, K); s->position is the pass's first row.  A
    // gated delta product's pass where gdn_chunk does not take its pseudo-rows (a GPU without the chunked prefill,
    // other dims) runs the recurrence token by token.
    if (!gdn_chunk(sb.S, sb.s_stride, kSlotCur, bf, s->P, s->position, o, R, st, snap_sel, snap_row))
      gdn_recur(sb.S, sb.s_stride, kSlotCur, kSlotCur, bf, kSlotCur, s->P, o, R, nullptr, false, st);
    if (round_vo) round_rows_bf16(o, vd, vd, R, st);
    project_out(o, vd, p);
  }

  void conv(const float* p, const GdnBufs& to) {
    gdn_conv(p, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, kSkipNever, to, kSlotCur, s->P, R, st,
             snap_sel, snap_row);
  }
  void conv(const bf16* p, const GdnBufs& to) {
    gdn_conv(p, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, to, kSlotCur, s->P, R, st, snap_sel,
             snap_row);
  }

  // A gated delta product's pass on gdn_chunk's pseudo-rows (numerics.md: K): token t's u updates are rows u t ..
  // u t + u - 1 (its decay on the first, its q on the last), from position u pos0, a chunk boundary exactly where
  // pos0 is one; its output is row u t + u - 1's.  gdp_conv_prep writes them from the in-projection's rows and
  // gdp_chunk writes the tokens' outputs alone; fusion=0 spreads gdn_conv and gdn_prep's token set (RowBufs::pre,
  // before the pseudo set) into them for gdn_chunk: the same bits.
  void product_pass() {
    const int u = gd.updates;
    const float *b = rv.b.proj + C + vd, *a = b + u * gd.nv;
    GdnBufs pseudo = rv.b.gdp_pseudo;
    pseudo.d = gd.one_update();
    float* const out = rv.b.gdp_out;
    if (!pseudo.base || !out || !gdn_chunk_fits(sb.S, sb.s_stride, pseudo, out, u * R) ||
        !gdp_chunk_fits(sb.S, sb.s_stride, pseudo, out, R))
      throw std::logic_error("cuda: a gated delta product's pass without the pseudo-rows gdn_chunk takes");
    const char* const refused = "cuda: the chunked recurrence refused a gated delta product's pseudo-rows";
    if (s->m->opt.fusion) {
      gdp_conv_prep(rv.b.proj, rv.ld_proj, b, a, rv.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, kSlotCur, gd,
                    pseudo, g.A_log, g.dt_bias, s->P, R, st, snap_sel, snap_row);
      if (!gdp_chunk(sb.S, sb.s_stride, kSlotCur, pseudo, s->P, s->position, out, R, st, snap_sel, snap_row))
        throw std::logic_error(refused);
      return project_out(out, vd, rv.b.proj);
    }
    const GdnBufs tok{rv.b.pre.base, 0, rv.b.pre.rows_cap, gd, nullptr};
    if (!tok.base || tok.base + tok.floats() > pseudo.base)
      throw std::logic_error("cuda: a gated delta product's fusion=0 pass without its token set");
    conv(rv.b.proj, tok);
    gdn_prep(tok, kSlotCur, b, a, rv.ld_proj, g.A_log, g.dt_bias, s->P, R, st, opts(L).tuning);
    gdp_spread(tok, pseudo, R, st);
    if (!gdn_chunk(sb.S, sb.s_stride, kSlotCur, pseudo, s->P, u * s->position, out, u * R, st, snap_sel,
                   snap_row >= 0 ? u * snap_row : -1))
      throw std::logic_error(refused);
    project_out(out + size_t(u - 1) * vd, u * vd, rv.b.proj);
  }

  // ---- the recurrence's outputs o, rows ld_o apart: the gated norm by the gates in the in-projection's rows p, and
  // the out projection

  template <class O, class T>
  void project_out(const O* o, int ld_o, const T* p) {
    norm_out_project(rv, g, R, fused, o, ld_o, p + C, residual16_pass(ps) && !x16, x16);
    if (capturing) capture_last(ps, FLYX_PROJ_GDN_OUT, gdn_last(rv, g));
  }
};

}  // namespace

void gdn_layer(const Pass& ps, const GdnBlock& g, bool fused) { Gdn{ps, g, fused}.run(); }

}  // namespace flyx::cuda
