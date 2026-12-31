// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative-position attention layers with their loop gate controllers, ShortConvs and the sublayer boundary.
#include <algorithm>
#include <atomic>
#include <bit>

#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

bool loop_as_round(const Pass& ps) { return ps.round || ps.rows <= FLYX_MAX_ROWS; }

namespace {

// The same weights, offset and epsilon bit for bit: the same rows of the same input.
bool same_norm(const Norm& a, const Norm& b) {
  return a.w == b.w && std::bit_cast<uint32_t>(a.offset) == std::bit_cast<uint32_t>(b.offset) &&
         std::bit_cast<uint32_t>(a.eps) == std::bit_cast<uint32_t>(b.eps);
}

}  // namespace

LoopGate loop_gate(const LoopWeights& w, const float* cur, const float* msg, float* out) {
  return {cur, msg, w.down.round, w.gain.round, w.forget.round, out};
}

bool can_bf16_presplit(const Lin& w, int rows, int K, const Launch& L) {
  return rows > 16 && !L.round_rows && !opts(L).row_gemms && (K % 32) == 0 && !w.packed() && !w.q && w.w &&
         !w.f32_inputs && L.scratch && !L.scratch->af32 && L.scratch->abuf &&
         size_t(rows) * size_t(K) <= L.scratch->dispatch_abuf_cap();
}

namespace {

// The controller's down half: its normed concat and the down projection into ctrl_gate [rows][rank].
void apply_loop_ctrl_down(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                          float* ctrl_cat, float* ctrl_gate, bool fused, const Launch& L) {
  cudaStream_t st = L.st;
  if (fused && opts(L).prefill_proj_fuse && can_bf16_presplit(w.down, rows, 2 * H, L)) {
    loop_ctrl_prep_bf16(cur, msg, rows, H, L.scratch->abuf, st);
    gemm_presplit(w.down, rank, 2 * H, ctrl_gate, rank, rows, false, L);
  } else {
    loop_ctrl_prep(cur, msg, rows, H, ctrl_cat, st);
    gemm(ctrl_cat, 2 * H, w.down, rank, 2 * H, ctrl_gate, rank, rows, false, L);
  }
}

void apply_loop_ctrl_gf(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                        float* ctrl_cat, float* ctrl_gate, float* ctrl_gf, bool fused, const Launch& L) {
  apply_loop_ctrl_down(cur, msg, rows, H, rank, w, ctrl_cat, ctrl_gate, fused, L);
  if (w.stacked) {
    gemm(ctrl_gate, rank, w.gain_forget, 2 * H, rank, ctrl_gf, 2 * H, rows, false, L);
  } else {
    gemm(ctrl_gate, rank, w.gain, H, rank, ctrl_gf, 2 * H, rows, false, L);
    gemm(ctrl_gate, rank, w.forget, H, rank, ctrl_gf + H, 2 * H, rows, false, L);
  }
}

// Option loop_ctrl_up_fuse: the stacked bf16 up projection and the apply in one kernel (loop_ctrl_up_apply_takes).
bool loop_up_fused(const LoopWeights& w, const float* ctrl_gate, const float* cur, const float* msg, const float* out,
                   int rows, int H, int rank, bool fused, const Launch& L) {
  const Lin& u = w.gain_forget;
  return fused && w.stacked && u.w && !u.q && !u.packed() && !u.round.f32 && !u.round.b16 &&
         loop_ctrl_up_apply_takes(ctrl_gate, u.w, cur, msg, out, rank, rows, H, L);
}

// Option loop_ctrl_stack: a prompt pass's controllers of one block together (LoopPlanes, LoopDown): their
// distinct inputs normed once into bf16 planes and their down projections in one launch, then each controller's up
// projection and apply in a launch of its own (loop_ctrl_up_apply), each controller the bits of its own launches
// (apply_loop_ctrl_down, then loop_ctrl_up_apply).  The planes lie in ctrl_cat and the scratch's bf16 rows
// (loop_plane); the first controller's gate in ctrl_gate, the others' in ctrl_gf's second half, behind the rows the
// first may write there.  False (nothing launched) where a controller does not take these kernels, or the GPU's
// table names the configuration of a down projection's own GEMM (loop_ctrl_down_ruled): the caller runs each one's
// own launches.
struct LoopCtl {
  const LoopWeights* w;
  const float *cur, *msg;  // [rows][H]
  float* out;              // [rows][H]: its own cur, or rows no controller reads
};

// The i-th place of a unit-RMS plane [rows][H] of a prompt pass: four in ctrl_cat (RowBufs: [rows][2 H] floats, the
// bytes of four planes), then the scratch's bf16 rows (which the next staged GEMM writes over); null past them.
bf16* loop_plane(int i, int rows, int H, float* ctrl_cat, const Launch& L) {
  const size_t plane = size_t(rows) * H;
  if (i < 4) return reinterpret_cast<bf16*>(ctrl_cat) + size_t(i) * plane;
  const size_t at = size_t(i - 4) * plane;
  return L.scratch && L.scratch->abuf && !L.scratch->af32 && at + plane <= L.scratch->dispatch_abuf_cap()
             ? L.scratch->abuf + at
             : nullptr;
}

bool apply_loop_ctrls(const LoopCtl* ctl, int n, int rows, int H, int rank, float* ctrl_cat, float* ctrl_gate,
                      float* ctrl_gf, const Launch& L) {
  if (!opts(L).loop_ctrl_stack || !opts(L).prefill_proj_fuse || n < 1 || n > kLoopCtrls) return false;
  if (n > 1 && (n - 1) * rank > H) return false;
  const size_t plane = size_t(rows) * H;
  LoopPlanes planes;
  LoopDown down;
  int np = 0;
  // A distinct input's plane, normed by this call in the next place.
  auto plane_of = [&](const float* src) -> const bf16* {
    for (int i = 0; i < np; ++i)
      if (planes.src[i] == src) return planes.dst[i];
    bf16* at = loop_plane(np, rows, H, ctrl_cat, L);
    if (!at) return nullptr;
    planes.src[np] = src;
    planes.dst[np] = at;
    return planes.dst[np++];
  };
  for (int c = 0; c < n; ++c) {
    const LoopWeights& w = *ctl[c].w;
    float* gate = c == 0 ? ctrl_gate : ctrl_gf + plane + size_t(c - 1) * rows * rank;
    if (!can_bf16_presplit(w.down, rows, 2 * H, L) ||
        !loop_up_fused(w, gate, ctl[c].cur, ctl[c].msg, ctl[c].out, rows, H, rank, true, L))
      return false;
    down.cur[c] = plane_of(ctl[c].cur);
    down.msg[c] = plane_of(ctl[c].msg);
    if (!down.cur[c] || !down.msg[c]) return false;
    down.w[c] = w.down.w;
    down.gate[c] = gate;
  }
  if (!loop_ctrl_down_takes(down, n, rank, rows, H, L)) return false;
  loop_ctrl_prep_planes(planes, np, rows, H, L.st);
  loop_ctrl_down(down, n, rank, rows, H, L.st);
  for (int c = 0; c < n; ++c)
    loop_ctrl_up_apply(down.gate[c], ctl[c].w->gain_forget.w, rank, ctl[c].cur, ctl[c].msg, rows, H, ctl[c].out, L.st);
  return true;
}

}  // namespace

void apply_loop_ctrl(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                     float* ctrl_cat, float* ctrl_gate, float* ctrl_gf, float* out, bool fused, const Launch& L) {
  if (loop_up_fused(w, ctrl_gate, cur, msg, out, rows, H, rank, fused, L)) {
    apply_loop_ctrl_down(cur, msg, rows, H, rank, w, ctrl_cat, ctrl_gate, fused, L);
    loop_ctrl_up_apply(ctrl_gate, w.gain_forget.w, rank, cur, msg, rows, H, out, L.st);
    return;
  }
  apply_loop_ctrl_gf(cur, msg, rows, H, rank, w, ctrl_cat, ctrl_gate, ctrl_gf, fused, L);
  loop_ctrl_apply(cur, msg, ctrl_gf, 2 * H, ctrl_gf + H, 2 * H, rows, H, out, L.st,
                  fused && opts(L).prefill_proj_fuse);
}

void apply_loop_ctrl_norm(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                          const Norm& n, float* ctrl_cat, float* ctrl_gate, float* ctrl_gf, float* y, int ldy,
                          const Launch& L, bf16* abuf) {
  if (loop_up_fused(w, ctrl_gate, cur, msg, ctrl_gf, rows, H, rank, true, L)) {  // the applied rows in ctrl_gf, then their norm
    const LoopCtl one{&w, cur, msg, ctrl_gf};
    if (!apply_loop_ctrls(&one, 1, rows, H, rank, ctrl_cat, ctrl_gate, ctrl_gf, L)) {
      apply_loop_ctrl_down(cur, msg, rows, H, rank, w, ctrl_cat, ctrl_gate, true, L);
      loop_ctrl_up_apply(ctrl_gate, w.gain_forget.w, rank, cur, msg, rows, H, ctrl_gf, L.st);
    }
    loop_ctrl_norm_rows(ctrl_gf, n.w, n.offset, n.eps, rows, H, y, ldy, L.st, abuf);
    return;
  }
  apply_loop_ctrl_gf(cur, msg, rows, H, rank, w, ctrl_cat, ctrl_gate, ctrl_gf, true, L);
  loop_ctrl_apply_norm(cur, msg, ctrl_gf, 2 * H, ctrl_gf + H, 2 * H, n.w, n.offset, n.eps, rows, H, y, ldy, L.st,
                       abuf);
}

SublayerPostConv make_sublayer_post_conv(const Pass& ps, const PendingPostConv& pend) {
  auto* s = ps.s;
  ShortConvBuf& sc = s->sconv[size_t(pend.sconv)];
  const bool direct = ps.round && ps.p->width == 0;
  const int next_sel = ps.round ? (direct ? kSlotNext : -1) : kSlotCur;
  const int skip = ps.round && direct ? kSkipIfStopped : kSkipNever;
  float* rep = ps.round ? sc.replay : nullptr;
  const size_t rep_stride = ps.round ? sc.r_stride : 0;
  return SublayerPostConv{pend.post_raw, pend.conv_w, sc.win, sc.w_stride, kSlotCur, next_sel, skip, rep, rep_stride,
                          kSlotCur, pend.ch_off, sc.channels, pend.conv, pend.res_push};
}

void shortconv_rows(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src, bool fast,
                    bool one_launch) {
  if (ps.batch)
    return shortconv_seqs(ps, sconv, x, ldx, w, dyn, n_heads, ch_off, C, conv, out, ldo, accumulate, res_src,
                          one_launch);
  auto* s = ps.s;
  ShortConvBuf& sc = s->sconv[size_t(sconv)];
  const bool direct = ps.round && ps.p->width == 0;
  const int next_sel = ps.round ? (direct ? kSlotNext : -1) : kSlotCur;
  const int skip = ps.round && direct ? kSkipIfStopped : kSkipNever;
  float* rep = ps.round ? sc.replay : nullptr;
  const size_t rep_stride = ps.round ? sc.r_stride : 0;
  shortconv_pass(x, ldx, w, dyn, sc.win, sc.w_stride, kSlotCur, next_sel, skip, rep, rep_stride, kSlotCur, ch_off,
                 sc.channels, C, conv, n_heads, s->P, ps.rows, out, ldo, ps.v.L.st, accumulate, res_src, fast);
}

void sublayer_boundary(const Pass& ps, int sconv, const SublayerPostConv& sc, const float* x_src, float* x_dst,
                       const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                       const float* norm_w, float norm_offset, float norm_eps, float* norm_y, const MoeScratch* msc,
                       bool moe_mins) {
  if (ps.batch)
    return sublayer_seqs(ps, sconv, sc, x_src, x_dst, queries, n_queries, mix_out, norm_mode, norm_w, norm_offset,
                         norm_eps, norm_y, msc, moe_mins);
  const int H = ps.s->m->hidden;  // the residual's width (flush_pending_post_conv's H, for the same pending rows)
  shortconv_res_mix_norm(sc, x_src, x_dst, ps.v.b.res_bank, ps.res->res_n, queries, n_queries, mix_out, norm_mode,
                         norm_w, norm_offset, norm_eps, norm_y, H, msc, moe_mins, ps.s->P, ps.rows, H, ps.v.L);
}

namespace {

void rel_attn_windows(const Pass& ps, const RelAttnBlock& a, const KvBuf& kb, int windows, float* out, int ld_out) {
  const RowView& rv = ps.v;
  if (!rv.b.attn_state) throw std::logic_error("cuda: prefill window state buffer missing");
  RelWindow w;
  w.state = rv.b.attn_state;
  run_kv_windows(ps, kb, windows, w, [&](const KvRef& kv, const RelWindow& rw) {
    rel_attention(rv.b.qbuf, rv.b.rel_q, kv, a.rel_bias, rv.b.sink, a.nh, rv.b.proj + a.nh * a.hd, rv.ld_proj, a.nh,
                  a.nkv, a.hd, a.d_rel, a.rel_extent, a.window, ps.rows, ps.s->P, out, ld_out, rv.b.part,
                  kPrefillSplits, rv.L, 0, rw);
  });
}

}  // namespace

void flush_pending_post_conv(const Pass& ps, bool require_in_x) {
  if (!ps.res) return;
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int H = s->m->hidden, R = ps.rows;
  cudaStream_t st = rv.L.st;
  float* x_cur = ps.res->x_cur ? ps.res->x_cur : rv.b.x;
  const size_t row_bytes = size_t(R) * size_t(H) * sizeof(float);
  if (ps.res->pending.post_raw) {
    const PendingPostConv pend = ps.res->pending;
    const bool fast_sc = !ps.round && s->m->opt.fusion && opts(rv.L).prefill_proj_fuse;
    float* dst = require_in_x ? rv.b.x : x_cur;
    if (pend.res_push) {
      CK(cudaMemcpyAsync(rv.b.res_bank + size_t(ps.res->res_n) * R * H, x_cur, row_bytes, cudaMemcpyDeviceToDevice,
                         st));
      ++ps.res->res_n;
      shortconv_rows(ps, pend.sconv, pend.post_raw, H, pend.conv_w, nullptr, 0, pend.ch_off, H, pend.conv, dst, H,
                     false, nullptr, fast_sc, true);
    } else {
      shortconv_rows(ps, pend.sconv, pend.post_raw, H, pend.conv_w, nullptr, 0, pend.ch_off, H, pend.conv, dst, H,
                     true, dst == x_cur ? nullptr : x_cur, fast_sc, true);
    }
    ps.res->pending = {};
    ps.res->x_cur = dst;
    return;
  }
  if (require_in_x && x_cur != rv.b.x) {
    CK(cudaMemcpyAsync(rv.b.x, x_cur, row_bytes, cudaMemcpyDeviceToDevice, st));
    ps.res->x_cur = rv.b.x;
  }
}

void rel_attn_layer(const Pass& ps, const RelAttnBlock& a, bool fused) {
  // Its adapters (ABI 92) on the float32 rows each linear reads, which the generic layer's GEMMs read too: its
  // projections unfused.  Its sublayer boundaries stay fused (shortconv_res_mix_norm, bit for bit the generic steps;
  // o's adapter adds to post_raw before the next boundary reads it), and with them the next MoE's expert guess.
  const bool fused_boundary = fused;
  if (a.lora) fused = false;
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int H = a.hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const int q_dim = nh * hd, kv_dim = nkv * hd, dr = a.d_rel;
  const int ldu = s->m->need.lora;
  const bool is_swa = a.window > 0;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  const KernelOptions& ko = opts(L);
  ShortConvBuf& sc = s->sconv[size_t(a.sconv)];
  const bool direct = ps.round && ps.p->width == 0;
  const int next_sel = ps.round ? (direct ? kSlotNext : -1) : kSlotCur;
  const int skip = ps.round && direct ? kSkipIfStopped : kSkipNever;
  float* rep = ps.round ? sc.replay : nullptr;
  const size_t rep_stride = ps.round ? sc.r_stride : 0;

  // The MoE after this block: its experts guessed on the expert stream and their NVFP4 planes asked of L2 before it
  // runs.  The guess is the MoE's router on the first row of the residual as the sublayer boundary leaves it, through
  // the MoE's own residual mix where the boundary is fused (normed by the MoE norm's gain only, and without what this
  // block's attention adds): its best-scored guess_k experts and the planes of option guess in a one-row round,
  // prefetch_k experts and the planes of option prefetch in a round of more rows (option expert_prefetch).  The
  // requests go out behind this block's attention, where the kernels up to the MoE's GEMMs mostly read what L2
  // already holds (the MoE's sublayer boundary, router and routing): a one-row round's as its attention ends, beside
  // the output projection; those of a round of more rows, whose output projection they would slow by more than they
  // gain, once that is done.  Beside the Q/K/V projections or the attention they and those kernels wait on each
  // other.  How many experts a GPU asks for is its tuning table's (guess_experts, prefetch_experts: measured as their
  // entries in variants/sm120/tables/rtxpro6000.toml and rtx5090.toml say).
  // Each guess consumes the residual on the expert stream. Only that read must finish before an in-place ShortConv
  // or the next layer can reuse the row/bank. Prefetching weights can continue.
  bool expert_read_pending = false;
  struct {
    int planes = 0, n = 0;
    bool late = false;  // requested once the output projection is done, not as the attention ends
  } guessed;  // a guess whose requests are still to go out (ask_experts)
  auto ask_experts = [&](bool late) {
    if (!guessed.planes || guessed.late != late) return;
    const MoeBlock& f = *ps.next_moe;
    const SideStream& es = s->expert_side;
    CK(cudaEventRecord(es.fork, st));
    CK(cudaStreamWaitEvent(es.st, es.fork, 0));
    if (!f.paged_groups.empty()) {
      const ExpertGroupTable gt_gu = group_table(f, f.gate_up, f.paged_gu);
      const ExpertGroupTable gt_dn = group_table(f, f.down, f.paged_dn);
      moe_prefetch_grouped(rv.b.moe_guess, f.n_experts, f.top_k, H, f.inter, f.gate_up, f.down, gt_gu, gt_dn,
                           f.paged_all_resident ? nullptr : f.paged_resident_dev, guessed.planes, guessed.n, es.st);
    } else {
      moe_prefetch(rv.b.moe_guess, f.n_experts, f.top_k, H, f.inter, f.gate_up, f.down, guessed.planes, guessed.n,
                   es.st);
    }
    CK(cudaEventRecord(es.join, es.st));
    guessed = {};
  };
  // x [R][H]: the rows' residual (mix: to go through the MoE's residual mix first).
  auto guess_experts = [&](const float* x, bool mix) {
    const bool rows_rule = R > 1 || ko.expert_prefetch == 1;  // option prefetch's planes and experts, requested late
    const int planes = (rows_rule ? (ko.expert_prefetch ? ko.prefetch : 0) : ko.guess) & 15;
    if (!planes || R > FLYX_MAX_ROWS || !ps.round || !ps.res || !ps.next_moe || !rv.b.moe_guess ||
        !s->expert_side.st || st != s->st)
      return;
    const MoeBlock& f = *ps.next_moe;
    const bf16* rb = f.router.round.b16 ? f.router.round.b16 : (f.router.round.f32 ? nullptr : f.router.w);
    // The requests name an expert's planes by its index: a MoE with separately stored gate and up is not guessed.
    // One whose experts lie in paged groups (paged_groups: its gate_up and down are the first group's, past which an
    // index names no expert's planes) is guessed where it has its groups' table, and asked through it
    // (ask_experts: moe_prefetch_grouped), an expert that is not resident left out.
    if ((!rb && !f.router.round.f32) || f.n_experts < 1 || f.n_experts > 256 ||
        f.top_k < 1 || f.top_k > std::min(f.n_experts, kMoeRouteMaxTopK) || f.separate_gate_up ||
        !f.gate_up.q || !f.gate_up.s || !f.down.q || !f.down.s || f.gate_up.packed() ||
        f.down.packed() || (!f.paged_groups.empty() && (!f.paged_group_bases_dev || f.paged_group_experts <= 0)) ||
        (mix && !f.res_query))
      return;
    const SideStream& es = s->expert_side;
    CK(cudaEventRecord(es.fork, st));
    CK(cudaStreamWaitEvent(es.st, es.fork, 0));
    if (mix) {
      float* mixed = rv.b.moe_guess + f.n_experts;
      if (ps.res->paged_rows)
        attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, x, f.res_query, 1, R, H, mixed, es.st);
      else
        attn_res_mix(rv.b.res_bank, ps.res->res_n, x, f.res_query, 1, R, H, mixed, es.st);
      CK(cudaEventRecord(s->expert_read, es.st));
      x = mixed;
    }
    moe_guess_scores(x, f.norm.w, f.norm.offset, rb, rb ? nullptr : f.router.round.f32,
                     f.router_bias, f.gating_sigmoid, f.n_experts, H, rv.b.moe_guess, es.st);
    if (!mix) CK(cudaEventRecord(s->expert_read, es.st));
    expert_read_pending = true;
    CK(cudaEventRecord(es.join, es.st));
    ps.res->expert_work = true;
    guessed = {planes, rows_rule ? ko.prefetch_k : ko.guess_k, rows_rule};
  };
  auto finish_residual_read = [&] {
    if (expert_read_pending) CK(cudaStreamWaitEvent(st, s->expert_read, 0));
    expert_read_pending = false;
  };

  // The loop messages read only the loop bank, which no kernel of the pass writes: on the side stream beside the
  // sublayer's mix, joined before the controllers read them (option side_loop_msg=0: in turn).  Same bits.
  bool loop_msg_side = false;
  if (a.loop_msg_query) {
    if (ko.side_loop_msg && ps.round && L.side && L.side->st && ko.side_stream) {
      CK(cudaEventRecord(L.side->fork, st));
      CK(cudaStreamWaitEvent(L.side->st, L.side->fork, 0));
      attn_res_mix(rv.b.loop_bank, ps.res->loop_n, rv.b.loop_bank_out, a.loop_msg_query, 4, R, H, rv.b.loop_msg,
                   L.side->st);
      CK(cudaEventRecord(L.side->join, L.side->st));
      loop_msg_side = true;
    } else if (ps.res && ps.res->paged_rows) {
      const auto* pr = ps.res->paged_rows;
      attn_res_mix_ptrs(pr->loop_ptrs, ps.res->loop_n, pr->loop_bank_out, a.loop_msg_query, 4, R, H, rv.b.loop_msg, st,
                        !ps.round && ko.attn_res_lean);
    } else {
      attn_res_mix(rv.b.loop_bank, ps.res->loop_n, rv.b.loop_bank_out, a.loop_msg_query, 4, R, H, rv.b.loop_msg, st,
                   !ps.round && ko.attn_res_lean);
    }
  }

  // A wide round's rows (more than FLYX_MAX_ROWS rows of a round: one sequence's given rows): the fused layer's
  // boundaries, norms, attention kernels and producers in 8 bits run a row a block for any number of rows, and its
  // GEMMs on rows in 8 bits take them a part a launch (round_parts).  What a round of 16 rows or fewer has beside
  // that stays at 16 rows: the skinny GEMMs' three bf16 parts, the rows staged once for a projection and its
  // companion outside a group, the side stream's projections, the expert guess.
  const bool wide = ps.round && R > FLYX_MAX_ROWS;
  // A fused round's producers write a projection's input as its GEMM reads it, in the launch that computes it; the
  // generic layer stages it from float32 rows in a launch of its own for each reader.  A wide round's rows too
  // (wide), in 8 bits alone.
  const bool round_q8 = fused && ps.round;
  const bool boundary_round = fused_boundary && ps.round;
  bool q_staged = false;
  bool q_normed = false;
  const float* in_raw[3] = {rv.b.x, rv.b.x, rv.b.x};
  // Every input projection packed with 8-bit inputs (RelAttnBlock::in_group; option attn_group): the round stages
  // each of the block's inputs once (the one row a sliding-window block's q, k and v share where it is not looped;
  // else q's, k's and v's own) and one launch computes every projection on them (gemm_group).  An input's 8-bit rows
  // are those each projection's own staging makes of it, a projection's output its own GEMM's: the same bits.
  const bool same_in_norm = same_norm(a.q_norm_in, a.k_norm_in) && same_norm(a.q_norm_in, a.v_norm_in);
  const bool grouped = round_q8 && ko.attn_group && a.in_group && H % 32 == 0 && L.scratch &&
                       size_t(kRoundGroupInputs) * R * H <= L.scratch->q8_round_cap;
  bool group_staged = false;
  // The projections' weights asked of L2 from here: the kernels before the group's launch (the boundary's, the loop
  // controllers', the norms') leave the bus idle, so the weights travel beside them and the launch reads them from
  // L2.  On the GPUs whose tuning table names the blocks to ask from (ahead_blocks: measured as their entries in
  // variants/sm120/tables/rtxpro6000.toml and rtx5090.toml say; option ahead_blocks).
  bool group_asked = false;
  if (grouped) {
    L2Ranges r;
    r.add(a.w_qgr.blk[0], H);
    r.add(a.w_sink.blk[0], H);
    r.add(a.w_k.blk[0], H);
    if (!is_swa) r.add(a.w_k_conv_proj.blk[0], H);
    r.add(a.w_v.blk[0], H);
    if (!is_swa) r.add(a.w_v_conv_proj.blk[0], H);
    group_asked = warm_side(ps, r, true, ko.ahead_blocks);
  }

  const bool has_pending = ps.res && ps.res->pending.post_raw != nullptr;
  const bool can_fuse_sub = has_pending && boundary_round && a.res_query && post_conv_pends(rv.b, H) &&
                            (ps.res->res_n + int(ps.res->pending.res_push) + 1) <= 64;
  if (can_fuse_sub) {
    const PendingPostConv pend = ps.res->pending;
    const SublayerPostConv spc = make_sublayer_post_conv(ps, pend);
    float* x_src = ps.res->x_cur ? ps.res->x_cur : rv.b.x;
    float* x_dst = (x_src == rv.b.x) ? rv.b.post_out : rv.b.x;
    const int nq = a.res_queries();
    // (not an adapted layer's: its q path reads float32 normed rows, which the generic norm writes)
    const bool q_q8_only = round_q8 && !wide && !grouped && a.loop_rank == 0 && a.stacked_qgr &&
                           a.w_qgr.q8_inputs() && (H % 32 == 0) && a.w_sink.q8_inputs();
    const bool q_dual = !q_q8_only && round_q8 && !wide && a.loop_rank == 0 && a.stacked_qgr &&
                        a.w_qgr.q8_inputs() && (H % 32 == 0) && gemm_reads_split(rv.b.h, H, a.w_sink, H, L);
    const bool swa_reuse = is_swa && same_norm(a.q_norm_in, a.k_norm_in) && same_norm(a.q_norm_in, a.v_norm_in) &&
                           a.w_k.q8_inputs() && a.w_v.q8_inputs();
    const bool fuse_q_norm = (q_q8_only || q_dual) && (!is_swa || swa_reuse);
    // A group's one input: the mix's norm in 8 bits, for every projection.
    const bool group_norm = grouped && a.loop_rank == 0 && is_swa && same_in_norm;
    const bool mix_normed = fuse_q_norm || group_norm;
    const SublayerNorm nmode = fuse_q_norm  ? (q_q8_only ? SublayerNorm::AttnQ8 : SublayerNorm::AttnQ8Split)
                               : group_norm ? SublayerNorm::AttnQ8
                                            : SublayerNorm::None;
    sublayer_boundary(ps, pend.sconv, spc, x_src, x_dst, a.res_query, nq,
                      (mix_normed && is_swa) ? nullptr : rv.b.attn_in, nmode,
                      mix_normed ? a.q_norm_in.w : nullptr, a.q_norm_in.offset, a.q_norm_in.eps, nullptr, nullptr,
                      false);
    if (pend.res_push) ++ps.res->res_n;
    ps.res->pending = {};
    ps.res->x_cur = x_dst;
    // The next MoE's router, loop controller, query and norm (option warm, bits 1, 2, 4), while the attention runs:
    // RTX 5090, Inkling-2-Mini UD-IQ4_XS plain decoding 204.7 -> 207.5 tok/s with all three (the bank too: no gain).
    const int warm = ko.warm;
    if (warm && s->expert_side.st && ps.next_moe && ps.round) {
      const MoeBlock& f = *ps.next_moe;
      L2Ranges r;
      const size_t HH = size_t(f.hidden);
      if (warm & 1) add_round(r, f.router, size_t(f.n_experts) * HH);
      if ((warm & 2) && f.loop_rank > 0) {
        const size_t rk = size_t(f.loop_rank);
        add_round(r, f.loop_ctrl.down, rk * 2 * HH);
        if (f.loop_ctrl.stacked) {
          add_round(r, f.loop_ctrl.gain_forget, rk * 2 * HH);
        } else {
          add_round(r, f.loop_ctrl.gain, rk * HH);
          add_round(r, f.loop_ctrl.forget, rk * HH);
        }
      }
      if (warm & 4) {
        r.add(f.res_query, HH * 4);
        r.add(f.norm.w, HH * 4);
      }
      warm_side(ps, r);
    }
    guess_experts(x_dst, true);
    in_raw[0] = rv.b.attn_in;
    in_raw[1] = is_swa ? rv.b.attn_in : rv.b.attn_in + size_t(R) * H;
    in_raw[2] = is_swa ? rv.b.attn_in : rv.b.attn_in + size_t(2) * R * H;
    q_staged = fuse_q_norm;
    group_staged = group_norm;
  } else {
    if (has_pending) {
      finish_residual_read();
      flush_pending_post_conv(ps, false);
    }
    const float* cur_x = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
    if (R > 1) guess_experts(cur_x, false);
    in_raw[0] = in_raw[1] = in_raw[2] = cur_x;
    if (a.res_query) {
      const int nq = a.res_queries();
      if (ps.res && ps.res->paged_rows) {
        attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, cur_x, a.res_query, nq, R, H, rv.b.attn_in, st,
                          !ps.round && ko.attn_res_lean);
      } else {
        attn_res_mix(rv.b.res_bank, ps.res->res_n, cur_x, a.res_query, nq, R, H, rv.b.attn_in, st,
                     !ps.round && ko.attn_res_lean);
      }
      in_raw[0] = rv.b.attn_in;
      in_raw[1] = is_swa ? rv.b.attn_in : rv.b.attn_in + size_t(R) * H;
      in_raw[2] = is_swa ? rv.b.attn_in : rv.b.attn_in + size_t(2) * R * H;
    }
  }
  if (loop_msg_side) CK(cudaStreamWaitEvent(st, L.side->join, 0));
  if (a.loop_rank > 0 && loop_as_round(ps)) {
    // The q, k and v controllers at once, each writing where its input was mixed (attn_in + j R H).  An SWA block
    // mixes one input for all three there, which the first would write over while the others read it: that one
    // writes to ctrl_cat.
    LoopGate gates[3];
    for (int j = 0; j < 3; ++j) {
      float* dst = j == 0 && in_raw[1] == rv.b.attn_in ? rv.b.ctrl_cat : rv.b.attn_in + size_t(j) * R * H;
      gates[j] = loop_gate(a.loop_ctrl[j], in_raw[j], rv.b.loop_msg + size_t(j) * R * H, dst);
    }
    loop_control(gates, 3, R, H, a.loop_rank, rv.b.ctrl_scratch, L);
    for (int j = 0; j < 3; ++j) in_raw[j] = gates[j].out;
  } else if (a.loop_rank > 0) {
    // Option loop_ctrl_stack: the three controllers together, q's applied rows in ctrl_gf (its norm below), k's and
    // v's where their inputs were mixed.
    LoopCtl ctl[3];
    for (int j = 0; j < 3; ++j)
      ctl[j] = {&a.loop_ctrl[j], in_raw[j], rv.b.loop_msg + size_t(j) * R * H,
                j == 0 ? rv.b.ctrl_gf : rv.b.attn_in + size_t(j) * R * H};
    if (fused && apply_loop_ctrls(ctl, 3, R, H, a.loop_rank, rv.b.ctrl_cat, rv.b.ctrl_gate, rv.b.ctrl_gf, L)) {
      for (int j = 0; j < 3; ++j) in_raw[j] = ctl[j].out;
      s->m->loop_together.fetch_add(1, std::memory_order_relaxed);
    } else {
      s->m->loop_each.fetch_add(1, std::memory_order_relaxed);
      // Reverse order so when is_swa shares in_raw[0..2] == attn_in, j=2,1 read attn_in before j=0 overwrites it.
      for (int j = 2; j >= 0; --j) {
        const float* msg = rv.b.loop_msg + size_t(j) * R * H;
        if (j == 0 && fused) {
          if (ko.proj_norm_q8 && !ps.round && R > 16 && H % 32 == 0 && a.stacked_qgr && !a.lora &&
              a.w_qgr.q8_inputs() && a.w_sink.q8_inputs() && !lin_i8_row_f32_takes(a.w_qgr, H, R, L) &&
              !lin_i8_row_f32_takes(a.w_sink, H, R, L) &&
              loop_up_fused(a.loop_ctrl[0], rv.b.ctrl_gate, in_raw[0], msg, rv.b.ctrl_gf, R, H, a.loop_rank, true,
                            L)) {
            apply_loop_ctrl_down(in_raw[0], msg, R, H, a.loop_rank, a.loop_ctrl[0], rv.b.ctrl_cat, rv.b.ctrl_gate,
                                 true, L);
            loop_ctrl_up_apply(rv.b.ctrl_gate, a.loop_ctrl[0].gain_forget.w, a.loop_rank, in_raw[0], msg, R, H,
                               rv.b.ctrl_gf, L.st);
            rmsnorm_split(rv.b.ctrl_gf, H, a.q_norm_in.w, a.q_norm_in.offset, a.q_norm_in.eps, R, H, L, true);
            q_staged = true;
          } else {
            apply_loop_ctrl_norm(in_raw[0], msg, R, H, a.loop_rank, a.loop_ctrl[0], a.q_norm_in, rv.b.ctrl_cat,
                                 rv.b.ctrl_gate, rv.b.ctrl_gf, rv.b.h, H, L);
            q_normed = true;
          }
        } else {
          float* dst = rv.b.attn_in + size_t(j) * R * H;
          apply_loop_ctrl(in_raw[j], msg, R, H, a.loop_rank, a.loop_ctrl[j], rv.b.ctrl_cat, rv.b.ctrl_gate,
                          rv.b.ctrl_gf, dst, fused, L);
          in_raw[j] = dst;
        }
      }
    }
  }

  // Launch a wide presplit projection beside its small companion (sink or dynamic taps) on the side stream when
  // available: both read the already-staged input rows and write disjoint outputs (same bits as sequential).
  auto launch_pair_presplit = [&](const Lin& w, int cols, float* out, int ld_out,
                                  const Lin& companion, int companion_cols, float* companion_out) {
    if (ko.side_companion && ps.round && L.side && L.side->st && ko.side_stream && L.scratch) {
      Scratch side_scr = side_scratch(*L.scratch);
      Launch on = L;
      on.st = L.side->st;
      on.scratch = &side_scr;
      on.side = nullptr;
      CK(cudaEventRecord(L.side->fork, L.st));
      CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
      gemm_presplit(companion, companion_cols, H, companion_out, companion_cols, R, false, on);
      CK(cudaEventRecord(L.side->join, on.st));
      gemm_presplit(w, cols, H, out, ld_out, R, false, L);
      CK(cudaStreamWaitEvent(L.st, L.side->join, 0));
    } else {
      gemm_presplit(w, cols, H, out, ld_out, R, false, L);
      gemm_presplit(companion, companion_cols, H, companion_out, companion_cols, R, false, L);
    }
  };

  // The norm of x for two projections: either both in 8 bits (e.g. Q8_0 w_qgr + Q8_0 w_sink / conv_proj), or w in 8
  // bits and its companion as three bf16 parts.  One launch writes the staged input rows for both GEMMs.
  auto project_pair = [&](const float* x, const Norm& n, const Lin& w, int cols, float* out, int ld_out,
                          const Lin& companion, int companion_cols, float* companion_out) {
    const bool both_q8 = round_q8 && !wide && H % 32 == 0 && w.q8_inputs() && companion.q8_inputs();
    const bool dual =
        !both_q8 && round_q8 && !wide && w.q8_inputs() && gemm_reads_split(rv.b.h, H, companion, H, L);
    if (both_q8 || dual) {
      if (both_q8) rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, L, true);
      else rmsnorm_q8_split(x, H, n.w, n.offset, n.eps, R, H, L);
      launch_pair_presplit(w, cols, out, ld_out, companion, companion_cols, companion_out);
    } else if (ko.proj_norm_q8 && fused && !ps.round && R > 16 && H % 32 == 0 && w.q8_inputs() &&
               companion.q8_inputs() && !lin_i8_row_f32_takes(w, H, R, L) &&
               !lin_i8_row_f32_takes(companion, H, R, L)) {
      // Option proj_norm_q8 (prompt passes, both weights packed with 8-bit inputs, neither GEMM one that takes float32
      // rows to per-row INT8): the norm writes the 8-bit rows both GEMMs read (blocks_stage's work, the same bits),
      // instead of float32 rows each GEMM staged again.
      rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, L, true);
      gemm_presplit(w, cols, H, out, ld_out, R, false, L);
      gemm_presplit(companion, companion_cols, H, companion_out, companion_cols, R, false, L);
      return true;
    } else {
      rmsnorm(x, H, n.w, n.offset, n.eps, rv.b.h, H, R, H, st);
      gemm(rv.b.h, H, w, cols, H, out, ld_out, R, false, L);
      gemm(rv.b.h, H, companion, companion_cols, H, companion_out, companion_cols, R, false, L);
    }
    return both_q8 || dual;
  };

  // A sliding-window round's K and V projections (their own norms of their own inputs) beside the q path on the side
  // stream, with the side's own 8-bit rows (side_scratch): they read inputs ready before the fork and write only
  // the K/V ShortConv rows, which rel_attn_prep reads after the join.  Option side_kv=0: in turn.  Same bits.
  const bool kv_shares_q = in_raw[0] == in_raw[1] && in_raw[0] == in_raw[2] && same_norm(a.q_norm_in, a.k_norm_in) &&
                           same_norm(a.q_norm_in, a.v_norm_in);
  // K and V weights in 8 bits only: their norms then write the side scratch's q8 rows, never the bf16 split rows
  // the q path's GEMMs share (rmsnorm_split of other weights writes the scratch's planes).
  const bool kv_beside = ko.side_kv && ps.round && is_swa && fused && H % 64 == 0 && round_q8 && !wide &&
                         a.w_k.q8_inputs() && a.w_v.q8_inputs() && !grouped && !kv_shares_q && L.side &&
                         L.side->st && ko.side_stream && !q_normed;
  if (kv_beside) {
    // The side's 8-bit rows in the GLU's buffers (Launch::glu), which no attention block uses: the q path's
    // rows stay in q8 while the K and V norms write theirs.
    Scratch side_scr = glu_inputs(side_scratch(*L.scratch));
    Launch on = L;
    on.st = L.side->st;
    on.scratch = &side_scr;
    on.side = nullptr;
    CK(cudaEventRecord(L.side->fork, L.st));
    CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
    norm_project(in_raw[1], rv.b.h, rv.b.kv_conv, kv_dim, R, a.k_norm_in, a.w_k, kv_dim, H, on, true);
    norm_project(in_raw[2], rv.b.h, rv.b.kv_conv + size_t(R) * kv_dim, kv_dim, R, a.v_norm_in, a.w_v, kv_dim, H, on,
                 true);
    CK(cudaEventRecord(L.side->join, on.st));
  }

  if (grouped) {
    // One input where q, k and v read one row through one norm (the boundary's kernel may have staged it), else q's,
    // k's and v's rows through their norms in one launch, one input after the other.
    const int inputs = kv_shares_q ? 1 : kRoundGroupInputs;
    if (group_staged) {  // (the boundary's kernel wrote the one input's rows)
    } else if (inputs == 1) {
      rmsnorm_split(in_raw[0], H, a.q_norm_in.w, a.q_norm_in.offset, a.q_norm_in.eps, R, H, L, true);
    } else {
      const NormRows in[kRoundGroupInputs] = {
          {in_raw[0], H, a.q_norm_in.w, a.q_norm_in.offset, a.q_norm_in.eps},
          {in_raw[1], H, a.k_norm_in.w, a.k_norm_in.offset, a.k_norm_in.eps},
          {in_raw[2], H, a.v_norm_in.w, a.v_norm_in.offset, a.v_norm_in.eps}};
      rmsnorm_q8_inputs(in, kRoundGroupInputs, R, H, L);
    }
    // The outputs where the block's kernels read them: q|gate|rel, the sink, K and V before their ShortConv (which
    // rel_attn_prep runs) and a global block's dynamic taps, K's then V's.
    const int k_in = inputs == 1 ? 0 : 1, v_in = inputs == 1 ? 0 : 2, taps = nkv * a.conv;
    RoundGroupRun runs[kRoundGroupRuns];
    int n = 0;
    runs[n++] = {a.w_qgr.blk[0], 0, rv.b.proj, rv.ld_proj};
    runs[n++] = {a.w_sink.blk[0], 0, rv.b.sink, nh};
    runs[n++] = {a.w_k.blk[0], k_in, rv.b.kv_conv, kv_dim};
    if (!is_swa) runs[n++] = {a.w_k_conv_proj.blk[0], k_in, rv.b.kv_dyn, taps};
    runs[n++] = {a.w_v.blk[0], v_in, rv.b.kv_conv + size_t(R) * kv_dim, kv_dim};
    if (!is_swa) runs[n++] = {a.w_v_conv_proj.blk[0], v_in, rv.b.kv_dyn + size_t(R) * taps, taps};
    gemm_group(runs, n, inputs, H, R, L, group_asked);
  } else if (q_staged) {
    launch_pair_presplit(a.w_qgr, 2 * q_dim + nh * dr, rv.b.proj, rv.ld_proj, a.w_sink, nh, rv.b.sink);
  } else if (q_normed) {
    if (a.stacked_qgr) {
      gemm(rv.b.h, H, a.w_qgr, 2 * q_dim + nh * dr, H, rv.b.proj, rv.ld_proj, R, false, L);
      gemm(rv.b.h, H, a.w_sink, nh, H, rv.b.sink, nh, R, false, L);
    } else {
      gemm(rv.b.h, H, a.w_q, q_dim, H, rv.b.proj, rv.ld_proj, R, false, L);
      gemm(rv.b.h, H, a.w_gate, q_dim, H, rv.b.proj + q_dim, rv.ld_proj, R, false, L);
      gemm(rv.b.h, H, a.w_rel, nh * dr, H, rv.b.proj + 2 * q_dim, rv.ld_proj, R, false, L);
      gemm(rv.b.h, H, a.w_sink, nh, H, rv.b.sink, nh, R, false, L);
    }
  } else if (a.stacked_qgr) {
    q_staged = project_pair(in_raw[0], a.q_norm_in, a.w_qgr, 2 * q_dim + nh * dr, rv.b.proj, rv.ld_proj,
                            a.w_sink, nh, rv.b.sink);
  } else {
    rmsnorm(in_raw[0], H, a.q_norm_in.w, a.q_norm_in.offset, a.q_norm_in.eps, rv.b.h, H, R, H, st);
    gemm(rv.b.h, H, a.w_q, q_dim, H, rv.b.proj, rv.ld_proj, R, false, L);
    gemm(rv.b.h, H, a.w_gate, q_dim, H, rv.b.proj + q_dim, rv.ld_proj, R, false, L);
    gemm(rv.b.h, H, a.w_rel, nh * dr, H, rv.b.proj + 2 * q_dim, rv.ld_proj, R, false, L);
    gemm(rv.b.h, H, a.w_sink, nh, H, rv.b.sink, nh, R, false, L);
  }
  if (a.lora.rank[kRelLoraQ] + a.lora.rank[kRelLoraGate] + a.lora.rank[kRelLoraRel] > 0) {
    // q's, gate's and rel's adapters on the q input's normed rows (rv.b.h: the generic layer's)
    const int out[3] = {q_dim, q_dim, nh * dr}, col[3] = {0, q_dim, 2 * q_dim};
    lora_after(rv, a.lora, a.lora.down_in_slice(kRelLoraQ, 3, H), kRelLoraQ, 3, out, col, rv.b.h, H, rv.b.proj,
               rv.ld_proj, R, ldu);
  }

  // A sliding-window block's q, k and v read one input through one norm: q's 8-bit rows serve k and v too.  The
  // sink's GEMM, the packed GEMMs and the ShortConv that run in between leave those rows as they are.  Neither where
  // gemm takes k's or v's float32 rows to per-row INT8 (lin_i8_row_f32_takes): both then project their own rows
  // (norm_project's), so that k's GEMM leaves nothing in the scratch v would read as q's.
  const bool reuse_q = q_staged && is_swa && in_raw[0] == in_raw[1] && in_raw[0] == in_raw[2] &&
                       same_norm(a.q_norm_in, a.k_norm_in) && same_norm(a.q_norm_in, a.v_norm_in) &&
                       a.w_k.q8_inputs() && a.w_v.q8_inputs() && !lin_i8_row_f32_takes(a.w_k, H, R, L) &&
                       !lin_i8_row_f32_takes(a.w_v, H, R, L);
  // In fused rounds (next_sel != kSlotCur), write raw K/V directly into rv.b.kv_conv and run both K & V ShortConvs
  // inside rel_attn_prep (eliminating 2 shortconv_pass launches + DRAM round-trips per layer).
  const bool fuse_kv_sc = round_q8;
  const bool fast_sc = !ps.round && fused && ko.prefill_proj_fuse;
  auto project_kv = [&](const float* x, const Norm& n, const Lin& w, const Lin& taps, const float* conv, int offset,
                        float* dyn_dst, int lin) {
    float* raw_dst = fuse_kv_sc ? (rv.b.kv_conv + size_t(R) * offset) : rv.b.act;
    float* dyn = nullptr;
    if (reuse_q) {
      gemm_presplit(w, kv_dim, H, raw_dst, kv_dim, R, false, L);
    } else if (is_swa) {
      norm_project(x, rv.b.h, raw_dst, kv_dim, R, n, w, kv_dim, H, L, fused && H % 64 == 0 && (!wide || w.q8_inputs()));
    } else {
      dyn = dyn_dst;
      project_pair(x, n, w, kv_dim, raw_dst, kv_dim, taps, nkv * a.conv, dyn);
    }
    if (a.lora.rank[lin] > 0) {  // k's or v's adapter on its input's normed rows (rv.b.h), before the ShortConv
      const int col = 0;
      lora_after(rv, a.lora, a.lora.down_in_at(lin, H), lin, 1, &kv_dim, &col, rv.b.h, H, raw_dst, kv_dim, R, ldu);
    }
    if (!fuse_kv_sc) {
      shortconv_rows(ps, a.sconv, rv.b.act, kv_dim, conv, dyn, nkv, offset, kv_dim, a.conv,
                     rv.b.kv_conv + size_t(R) * offset, kv_dim, false, nullptr, fast_sc, false);
    }
  };
  float* k_dyn = is_swa ? nullptr : rv.b.kv_dyn;
  float* v_dyn = is_swa ? nullptr : (fuse_kv_sc ? rv.b.kv_dyn + size_t(R) * nkv * a.conv : rv.b.kv_dyn);
  if (kv_beside) {
    CK(cudaStreamWaitEvent(L.st, L.side->join, 0));
  } else if (!grouped && reuse_q && fuse_kv_sc && !a.lora && ko.side_kv && ps.round && L.side && L.side->st &&
             ko.side_stream && L.scratch) {
    // Both K and V (each narrow, e.g. 1024 cols) read the same staged q8 rows and write disjoint kv_conv slices:
    // running V on the side stream beside K (with side_scratch's own split counters) saturates the GPU in one wave.
    Scratch side_scr = side_scratch(*L.scratch);
    Launch on = L;
    on.st = L.side->st;
    on.scratch = &side_scr;
    on.side = nullptr;
    CK(cudaEventRecord(L.side->fork, L.st));
    CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
    gemm_presplit(a.w_v, kv_dim, H, rv.b.kv_conv + size_t(R) * kv_dim, kv_dim, R, false, on);
    CK(cudaEventRecord(L.side->join, on.st));
    gemm_presplit(a.w_k, kv_dim, H, rv.b.kv_conv, kv_dim, R, false, L);
    CK(cudaStreamWaitEvent(L.st, L.side->join, 0));
  } else if (!grouped) {
    project_kv(in_raw[1], a.k_norm_in, a.w_k, a.w_k_conv_proj, a.k_conv, 0, k_dyn, kRelLoraK);
    project_kv(in_raw[2], a.v_norm_in, a.w_v, a.w_v_conv_proj, a.v_conv, kv_dim, v_dyn, kRelLoraV);
  }

  const KvBuf& kb = s->kv[size_t(a.kv)];
  KvRef kv = kb.ref();
  // A prompt pass that starts or ends inside a tile of 16 positions is staged too: the staging holds whole tiles
  // from stage_base, the first position of the tile of the pass's first position.
  const bool use_stage = stage_strata(ps, kb, nkv, kv, /*partial_tiles=*/true);
  const int stage_base = s->position & ~15;
  // The output projection's 8-bit rows from the attention's last kernel (a warp a group of 32 within a head); a
  // round that reads a low-bit copy ends in that copy's attention, which writes float32 rows.
  bool q8_out = round_q8 && a.w_o.q8_inputs() && hd % 32 == 0 &&
                (!wide || size_t(R) * q_dim <= L.scratch->q8_round_cap) && !ps.reads_copy(kb);
  const KvShortConv kv_sc{a.k_conv, a.v_conv, k_dyn, v_dyn, sc.win, sc.w_stride, kSlotCur, next_sel, skip, rep,
                          rep_stride, kSlotCur, sc.channels, a.conv};
  const int swa_span = kb.swa_ring ? std::max(1, kb.ring - a.window) : R;
  const bool chunk_swa = !ps.round && kb.swa_ring && R > swa_span && !fuse_kv_sc && !use_stage && !kb.vk &&
                         !ps.reads_copy(kb) && !q8_out;
  bool split = !chunk_swa && fused && !wide && !a.w_o.q8_inputs() && q_dim % 64 == 0;
  // Option attn_out_q8 (prompt passes): the flash kernel writes those 8-bit rows as well (not across prefill windows
  // or sliding-window sub-chunks, whose float32 rows the out projection quantizes to the same bits; nor where gemm
  // takes the out projection's float32 rows to per-row INT8, lin_i8_row_f32_takes: 8-bit rows would reach it
  // quantized twice).
  bool q8_flash = false;
  const bool o_reads_q8 = a.w_o.q8_inputs() && !lin_i8_row_f32_takes(a.w_o, q_dim, R, L);
  // When an SWA ring is smaller than a wide prefill pass, linearize the temporary FP8 K/V inside dead rv.b.act
  // (which rel_attention leaves untouched when q8_flash writes directly to L.scratch->q8), eliminating dozens of
  // chunk_swa sub-launches + float32 act traffic and writing only the final `min(R, kb.ring)` rows back to kb.
  const size_t lin_k_row = size_t(nkv) * size_t(hd);
  const size_t lin_s_row = size_t(nkv) * sizeof(float);
  const auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
  const int lin_rows = s->position + R;
  const size_t lin_k_plane = align256(size_t(std::max(lin_rows, 0)) * lin_k_row);
  const size_t lin_s_plane = align256(size_t(std::max(lin_rows, 0)) * lin_s_row);
  const size_t lin_need = 2 * lin_k_plane + 2 * lin_s_plane;
  const bool use_lin_swa = chunk_swa && fused && !L.round_rows && R > FLYX_MAX_ROWS && !a.lora && ko.attn_out_q8 &&
                           o_reads_q8 && hd % 32 == 0 && dr <= 64 && ko.attention != kAttnSplit && kv.fp8() &&
                           !kv.kq && !kv.host_writes && kv.scale_split == INT32_MAX && kb.ring > a.window &&
                           kb.sink == 0 && kv.ring_pad == 0 && !kb.copy_hosted && rv.b.act &&
                           lin_need <= size_t(R) * size_t(rv.ld_act) * sizeof(float);
  if (ps.batch) {
    // A round of several sequences (regions/batch_rel.cpp): its attention writes the out projection's input rows as
    // q8_out and split say where one launch attends every sequence's rows, else float32 rows for that projection.
    if (!rel_attn_seqs(ps, a, k_dyn, v_dyn, fuse_kv_sc, fused, q8_out, split)) q8_out = split = false;
  } else if (use_lin_swa) {
    KvRef lin_kv = kv;
    lin_kv.ring = 0;
    lin_kv.sink = 0;
    lin_kv.ring_pad = 0;
    lin_kv.scale_split = INT32_MAX;
    uint8_t* base_p = reinterpret_cast<uint8_t*>(rv.b.act);
    lin_kv.k = base_p;
    lin_kv.v = base_p + lin_k_plane;
    lin_kv.ks = reinterpret_cast<float*>(base_p + 2 * lin_k_plane);
    lin_kv.vs = reinterpret_cast<float*>(base_p + 2 * lin_k_plane + lin_s_plane);
    lin_kv.ks_far = nullptr;
    lin_kv.vs_far = nullptr;
    auto copy_ring_span = [&](bool ring_to_lin, int p0, int cnt) {
      int done = 0;
      while (done < cnt) {
        const int pos = p0 + done;
        const int slot = pos % kb.ring;
        const int take = std::min(cnt - done, kb.ring - slot);
        auto xfer = [&](void* lb, void* rb, size_t rbytes) {
          uint8_t* lp = static_cast<uint8_t*>(lb) + size_t(pos) * rbytes;
          uint8_t* rp = static_cast<uint8_t*>(rb) + size_t(slot) * rbytes;
          CK(cudaMemcpyAsync(ring_to_lin ? lp : rp, ring_to_lin ? rp : lp, size_t(take) * rbytes,
                             cudaMemcpyDeviceToDevice, st));
        };
        xfer(lin_kv.k, kv.k, lin_k_row);
        xfer(lin_kv.v, kv.v, lin_k_row);
        xfer(lin_kv.ks, kv.ks, lin_s_row);
        xfer(lin_kv.vs, kv.vs, lin_s_row);
        done += take;
      }
    };
    if (s->position > 0 && a.window > 1) {
      const int prior = std::min(s->position, a.window - 1);
      copy_ring_span(true, s->position - prior, prior);
    }
    rel_attn_prep(rv.b.proj, rv.ld_proj, rv.b.kv_conv, kv_dim, rv.b.kv_conv + size_t(R) * kv_dim, kv_dim,
                  rv.b.proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps,
                  a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, R, s->P, kPosPosition, is_swa, rv.b.qbuf,
                  rv.b.rel_q, lin_kv, st, 0, 0, nullptr, ko.attn_prep_warp && !ps.round);
    q8_flash = true;
    rel_attention(rv.b.qbuf, rv.b.rel_q, lin_kv, a.rel_bias, rv.b.sink, nh, rv.b.proj + q_dim, rv.ld_proj, nh, nkv,
                  hd, dr, a.rel_extent, a.window, R, s->P, nullptr, q_dim, rv.b.part, kPrefillSplits, L, 0, {}, true);
    const int keep = std::min(R, kb.ring);
    copy_ring_span(false, s->position + R - keep, keep);
  } else if (chunk_swa) {
    // Sub-chunk prep + attention within the SWA ring's headroom so parallel writes never overwrite live window keys;
    // keep every sub-chunk > FLYX_MAX_ROWS when R > FLYX_MAX_ROWS so launch_rel_flash stays bit-identical (Class K).
    for (int r0 = 0; r0 < R;) {
      int cnt = std::min(swa_span, R - r0);
      if (R > FLYX_MAX_ROWS && swa_span >= 2 * (FLYX_MAX_ROWS + 1) && R - (r0 + cnt) > 0 &&
          R - (r0 + cnt) <= FLYX_MAX_ROWS) {
        cnt = R - r0 - (FLYX_MAX_ROWS + 1);
      }
      rel_attn_prep(rv.b.proj + size_t(r0) * rv.ld_proj, rv.ld_proj, rv.b.kv_conv + size_t(r0) * kv_dim, kv_dim,
                    rv.b.kv_conv + size_t(R + r0) * kv_dim, kv_dim, rv.b.proj + size_t(r0) * rv.ld_proj + 2 * q_dim,
                    rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps, a.log_scale_floor,
                    a.log_scale_alpha, nh, nkv, hd, dr, cnt, s->P, kPosPosition, is_swa,
                    rv.b.qbuf + size_t(r0) * q_dim, rv.b.rel_q + size_t(r0) * nh * dr, kv, st, r0, 0, nullptr,
                    ko.attn_prep_warp);
      rel_attention(rv.b.qbuf + size_t(r0) * q_dim, rv.b.rel_q + size_t(r0) * nh * dr, kv, a.rel_bias,
                    rv.b.sink + size_t(r0) * nh, nh, rv.b.proj + size_t(r0) * rv.ld_proj + q_dim, rv.ld_proj, nh, nkv,
                    hd, dr, a.rel_extent, a.window, cnt, s->P, rv.b.act + size_t(r0) * q_dim, q_dim, rv.b.part,
                    kPrefillSplits, L, r0, {}, false);
      r0 += cnt;
    }
  } else {
    rel_attn_prep(rv.b.proj, rv.ld_proj, rv.b.kv_conv, kv_dim, rv.b.kv_conv + size_t(R) * kv_dim, kv_dim,
                  rv.b.proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps,
                  a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, R, s->P, kPosPosition, is_swa, rv.b.qbuf,
                  rv.b.rel_q, kv, st, 0, use_stage ? stage_base : 0, fuse_kv_sc ? &kv_sc : nullptr,
                  ko.attn_prep_warp && !ps.round);
    if (use_stage) flush_strata(ps, kb, nkv, kv);

    if (ps.reads_cache(kb)) {
      if (const int windows = ps.round ? 0 : s->windows(kb, R)) {
        rel_attn_windows(ps, a, kb, windows, split ? nullptr : rv.b.act, q_dim);
      } else {
        const bool direct_kv = s->reads_direct(kb, R, ps.round);
        const KvRef& kv_read = (kb.vk && !direct_kv) ? kb.staged() : kb.ref();
        q8_flash = ko.attn_out_q8 && fused && !ps.round && !L.round_rows && R > FLYX_MAX_ROWS && !split &&
                   o_reads_q8 && hd % 32 == 0 && dr <= 64 && !ps.reads_copy(kb) &&
                   ko.attention != kAttnSplit && kv_read.fp8();
        if (kb.vk && !direct_kv) s->stage_before(kb, 0, R, st);
        // A prompt pass far into a global layer lends its rows' softmax state to the far key tiles' kernel (option
        // attn_far_tiles), on FP8 tensor cores under option flash_fp8 where the load keeps its K/V on the device, the
        // same for every session of it: their windowed passes would take those keys in binary16.
        RelWindow lent;
        lent.far_e4m3 = ko.flash_fp8 && kv_read.fp8() && s->kv_on_device();
        if (!ps.round && rv.b.attn_state && rel_far_pass(L, s->position, R, a.rel_extent, a.window, lent.far_e4m3))
          lent.far_state = rv.b.attn_state;
        rel_attention(rv.b.qbuf, rv.b.rel_q, kv_read, a.rel_bias, rv.b.sink,
                      nh, rv.b.proj + q_dim, rv.ld_proj, nh, nkv, hd, dr, a.rel_extent, a.window, R, s->P,
                      split || q8_out || q8_flash ? nullptr : rv.b.act, q_dim, rv.b.part,
                      ps.round ? kRoundSplits : kPrefillSplits, L, 0, lent, q8_out || q8_flash);
        if (kb.vk && !direct_kv) s->stage_after(kb, st);
      }
    }
  }
  if (ps.reads_copy(kb))
    strata_round_attention(ps, kb, nh, nkv, hd, 1.f / std::sqrt(float(hd)), rv.b.qbuf, rv.b.proj + q_dim, rv.ld_proj,
                           split ? nullptr : rv.b.act, rv.b.part, L, &a);

  ask_experts(false);
  if (split || q8_out || q8_flash) gemm_presplit(a.w_o, H, q_dim, rv.b.post_raw, H, R, false, L);
  else gemm(rv.b.act, q_dim, a.w_o, H, q_dim, rv.b.post_raw, H, R, false, L);
  if (a.lora.out_rank > 0) {  // o's adapter on the gated attention's float32 rows
    const int col = 0;
    lora_after(rv, a.lora, a.lora.down_out(), kRelLoraO, 1, &H, &col, rv.b.act, q_dim, rv.b.post_raw, H, R, ldu);
  }
  ask_experts(true);

  finish_residual_read();
  if (boundary_round && ps.res && a.post_conv && post_conv_pends(rv.b, H)) {
    ps.res->pending = PendingPostConv{rv.b.post_raw, a.post_conv, a.sconv, 2 * kv_dim, a.conv, a.res_push != 0};
    return;
  }
  float* x_cur = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
  if (ps.res && ps.res->paged_rows) {
    auto* pr = ps.res->paged_rows;
    float* x_out = pr->visit_out ? pr->visit_out : x_cur;
    if (a.res_push) {
      pr->res_objs[ps.res->res_n] = pr->x_cur_obj;
      pr->res_ptrs.ptr[ps.res->res_n] = x_cur;
      ++ps.res->res_n;
      shortconv_pass(rv.b.post_raw, H, a.post_conv, nullptr, sc.win, sc.w_stride, kSlotCur, next_sel, skip, rep,
                     rep_stride, kSlotCur, 2 * kv_dim, sc.channels, H, a.conv, 0, s->P, R, x_out, H, st, false,
                     nullptr, fast_sc);
    } else {
      shortconv_pass(rv.b.post_raw, H, a.post_conv, nullptr, sc.win, sc.w_stride, kSlotCur, next_sel, skip, rep,
                     rep_stride, kSlotCur, 2 * kv_dim, sc.channels, H, a.conv, 0, s->P, R, x_out, H, st, true,
                     x_out == x_cur ? nullptr : x_cur, fast_sc);
    }
    ps.res->x_cur = x_out;
    if (pr->visit_out_obj >= 0) pr->x_cur_obj = pr->visit_out_obj;
  } else if (a.res_push) {
    const size_t row_bytes = size_t(R) * size_t(H) * sizeof(float);
    CK(cudaMemcpyAsync(rv.b.res_bank + size_t(ps.res->res_n) * R * H, x_cur, row_bytes, cudaMemcpyDeviceToDevice, st));
    ++ps.res->res_n;
    shortconv_rows(ps, a.sconv, rv.b.post_raw, H, a.post_conv, nullptr, 0, 2 * kv_dim, H, a.conv, x_cur, H, false,
                   nullptr, fast_sc, false);
  } else {
    shortconv_rows(ps, a.sconv, rv.b.post_raw, H, a.post_conv, nullptr, 0, 2 * kv_dim, H, a.conv, x_cur, H, true,
                   nullptr, fast_sc, false);
  }
}

}  // namespace flyx::cuda
