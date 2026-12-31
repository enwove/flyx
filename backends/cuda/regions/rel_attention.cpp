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

ConvState conv_state(const Pass& ps, int sconv) {
  const ShortConvBuf& c = ps.s->sconv[size_t(sconv)];
  if (!ps.round) return {c.win, c.w_stride, kSlotCur, kSkipNever, nullptr, 0, c.channels};
  const bool plain = ps.p->width == 0;
  return {c.win, c.w_stride, plain ? kSlotNext : -1, plain ? kSkipIfStopped : kSkipNever, c.replay, c.r_stride,
          c.channels};
}

SublayerPostConv make_sublayer_post_conv(const Pass& ps, const PendingPostConv& pend) {
  const ConvState c = conv_state(ps, pend.sconv);
  return SublayerPostConv{pend.post_raw, pend.conv_w, c.win, c.w_stride, kSlotCur, c.next_sel, c.skip, c.replay,
                          c.r_stride, kSlotCur, pend.ch_off, c.channels, pend.conv, pend.res_push};
}

void shortconv_rows(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src, bool fast,
                    bool one_launch) {
  if (ps.batch)
    return shortconv_seqs(ps, sconv, x, ldx, w, dyn, n_heads, ch_off, C, conv, out, ldo, accumulate, res_src,
                          one_launch);
  const ConvState c = conv_state(ps, sconv);
  shortconv_pass(x, ldx, w, dyn, c.win, c.w_stride, kSlotCur, c.next_sel, c.skip, c.replay, c.r_stride, kSlotCur,
                 ch_off, c.channels, C, conv, n_heads, ps.s->P, ps.rows, out, ldo, ps.v.L.st, accumulate, res_src,
                 fast);
}

float* residual_rows(const Pass& ps) { return ps.res && ps.res->x_cur ? ps.res->x_cur : ps.v.b.x; }

void residual_mix(const Pass& ps, const float* x, const float* queries, int n, float* out, cudaStream_t st) {
  const int H = ps.s->m->hidden;
  const bool lean = !ps.round && opts(ps.v.L).attn_res_lean;
  if (ps.res->paged_rows)
    attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, x, queries, n, ps.rows, H, out, st, lean);
  else
    attn_res_mix(ps.v.b.res_bank, ps.res->res_n, x, queries, n, ps.rows, H, out, st, lean);
}

void end_sublayer(const Pass& ps, const PendingPostConv& out, float* x, float* dst, bool fast, bool one_launch) {
  const int H = ps.s->m->hidden;
  if (out.res_push) {
    const int n = ps.res->res_n++;
    if (PagedRowState* pr = ps.res->paged_rows) {
      pr->res_objs[n] = pr->x_cur_obj;
      pr->res_ptrs.ptr[n] = x;
    } else {
      const size_t values = size_t(ps.rows) * size_t(H);
      CK(cudaMemcpyAsync(ps.v.b.res_bank + size_t(n) * values, x, values * sizeof(float), cudaMemcpyDeviceToDevice,
                         ps.v.L.st));
    }
  }
  shortconv_rows(ps, out.sconv, out.post_raw, H, out.conv_w, nullptr, 0, out.ch_off, H, out.conv, dst, H, !out.res_push,
                 out.res_push || dst == x ? nullptr : x, fast, one_launch);
  if (ps.res) ps.res->x_cur = dst;
}

void RelRows::prep(KvRef kv, const KvShortConv* conv, int strata_base, bool warp_heads) const {
  const size_t at = size_t(first);
  const int q_dim = a.nh * a.hd, kv_dim = a.nkv * a.hd;
  const float* const qgr = rv.b.proj + at * size_t(rv.ld_proj);
  rel_attn_prep(qgr, rv.ld_proj, rv.b.kv_conv + at * kv_dim, kv_dim, rv.b.kv_conv + (size_t(total) + at) * kv_dim,
                kv_dim, qgr + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps,
                a.log_scale_floor, a.log_scale_alpha, a.nh, a.nkv, a.hd, a.d_rel, rows, P, kPosPosition, a.window > 0,
                rv.b.qbuf + at * q_dim, rv.b.rel_q + at * size_t(a.nh) * a.d_rel, kv, rv.L.st, pos_add, strata_base,
                conv, warp_heads);
}

void RelRows::attend(const KvRef& kv, bool to_act, int splits, const RelWindow& win, bool q8) const {
  const size_t at = size_t(first);
  const int q_dim = a.nh * a.hd;
  rel_attention(rv.b.qbuf + at * q_dim, rv.b.rel_q + at * size_t(a.nh) * a.d_rel, kv, a.rel_bias,
                rv.b.sink + at * a.nh, a.nh, rv.b.proj + at * size_t(rv.ld_proj) + q_dim, rv.ld_proj, a.nh, a.nkv, a.hd,
                a.d_rel, a.rel_extent, a.window, rows, P, to_act ? rv.b.act + at * q_dim : nullptr, q_dim, rv.b.part,
                splits, rv.L, pos_add, win, q8);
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

void rel_attn_windows(const Pass& ps, const RelAttnBlock& a, const KvBuf& kb, int windows, bool to_act) {
  const RowView& rv = ps.v;
  if (!rv.b.attn_state) throw std::logic_error("cuda: prefill window state buffer missing");
  RelWindow w;
  w.state = rv.b.attn_state;
  run_kv_windows(ps, kb, windows, w, [&](const KvRef& kv, const RelWindow& rw) {
    RelRows{rv, a, ps.rows, ps.s->P, 0, ps.rows}.attend(kv, to_act, kPrefillSplits, rw);
  });
}

}  // namespace

void flush_pending_post_conv(const Pass& ps, bool require_in_x) {
  if (!ps.res) return;
  const RowView& rv = ps.v;
  float* const x = residual_rows(ps);
  if (ps.res->pending.post_raw) {
    const bool fast = !ps.round && ps.s->m->opt.fusion && opts(rv.L).prefill_proj_fuse;
    end_sublayer(ps, std::exchange(ps.res->pending, {}), x, require_in_x ? rv.b.x : x, fast, true);
  } else if (require_in_x && x != rv.b.x) {
    CK(cudaMemcpyAsync(rv.b.x, x, size_t(ps.rows) * size_t(ps.s->m->hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                       rv.L.st));
    ps.res->x_cur = rv.b.x;
  }
}

namespace {

// The MoE after a round's attention: its experts guessed on the expert stream and their NVFP4 planes asked of L2 before
// it runs.  The guess is the MoE's router on the first row of the residual as the sublayer boundary leaves it, through
// the MoE's own residual mix where the boundary is fused (normed by the MoE norm's gain only, and without what the
// attention adds): its best-scored guess_k experts and the planes of option guess in a one-row round, prefetch_k
// experts and the planes of option prefetch in a round of more rows (option expert_prefetch).  The requests go out
// behind the attention, where the kernels up to the MoE's GEMMs mostly read what L2 already holds (the MoE's sublayer
// boundary, router and routing): a one-row round's as its attention ends, beside the output projection; those of a
// round of more rows, whose output projection they would slow by more than they gain, once that is done.  Beside the
// Q/K/V projections or the attention they and those kernels wait on each other.  How many experts a GPU asks for is its
// tuning table's (guess_experts, prefetch_experts: measured as their entries in variants/sm120/tables/rtxpro6000.toml
// and rtx5090.toml say).
class ExpertGuess {
 public:
  explicit ExpertGuess(const Pass& ps) : ps_(ps) {}
  ExpertGuess(const ExpertGuess&) = delete;
  ExpertGuess& operator=(const ExpertGuess&) = delete;

  // x [rows][hidden]: the rows' residual (mix: to go through the MoE's residual mix first).
  void guess(const float* x, bool mix) {
    const Launch& L = ps_.v.L;
    const KernelOptions& ko = opts(L);
    const RowBufs& b = ps_.v.b;
    flyx_seq* s = ps_.s;
    const int R = ps_.rows;
    const bool rows_rule = R > 1 || ko.expert_prefetch == 1;  // option prefetch's planes and experts, requested late
    const int planes = (rows_rule ? (ko.expert_prefetch ? ko.prefetch : 0) : ko.guess) & 15;
    if (!planes || R > FLYX_MAX_ROWS || !ps_.round || !ps_.res || !ps_.next_moe || !b.moe_guess ||
        !s->expert_side.st || L.st != s->st || !guessable(*ps_.next_moe) || (mix && !ps_.next_moe->res_query))
      return;
    const MoeBlock& f = *ps_.next_moe;
    const SideStream& es = s->expert_side;
    const int H = f.hidden;
    fork_side(es, L.st);
    if (mix) {
      float* mixed = b.moe_guess + f.n_experts;
      residual_mix(ps_, x, f.res_query, 1, mixed, es.st);
      CK(cudaEventRecord(s->expert_read, es.st));
      x = mixed;
    }
    const bf16* rb = router16(f);
    moe_guess_scores(x, f.norm.w, f.norm.offset, rb, rb ? nullptr : f.router.round.f32, f.router_bias,
                     f.gating_sigmoid, f.n_experts, H, b.moe_guess, es.st);
    if (!mix) CK(cudaEventRecord(s->expert_read, es.st));
    reading_ = true;
    end_side(es);
    ps_.res->expert_work = true;
    planes_ = planes;
    n_ = rows_rule ? ko.prefetch_k : ko.guess_k;
    late_ = rows_rule;
  }

  // The guess's requests: as the attention ends, or once the output projection is done (late).
  void ask(bool late) {
    if (!planes_ || late_ != late) return;
    const MoeBlock& f = *ps_.next_moe;
    const float* scores = ps_.v.b.moe_guess;
    launch_beside(ps_.s->expert_side, ps_.v.L, nullptr, [&](const Launch& on) {
      if (!f.paged_groups.empty())
        moe_prefetch_grouped(scores, f.n_experts, f.top_k, f.hidden, f.inter, f.gate_up, f.down,
                             group_table(f, f.gate_up, f.paged_gu), group_table(f, f.down, f.paged_dn),
                             f.paged_all_resident ? nullptr : f.paged_resident_dev, planes_, n_, on.st);
      else
        moe_prefetch(scores, f.n_experts, f.top_k, f.hidden, f.inter, f.gate_up, f.down, planes_, n_, on.st);
    });
    planes_ = 0;
  }

  // The guess reads the residual on the expert stream: only that read must end before an in-place ShortConv or the next
  // layer reuses the row or the bank.  The weights it asks for can go on.
  void finish_read() {
    if (std::exchange(reading_, false)) CK(cudaStreamWaitEvent(ps_.v.L.st, ps_.s->expert_read, 0));
  }

 private:
  static const bf16* router16(const MoeBlock& f) {
    return f.router.round.b16 ? f.router.round.b16 : f.router.round.f32 ? nullptr : f.router.w;
  }
  // The requests name an expert's planes by its index: a MoE with separately stored gate and up is not guessed.  One
  // whose experts lie in paged groups (its gate_up and down are the first group's, past which an index names no
  // expert's planes) is guessed where it has its groups' table, and asked through it (moe_prefetch_grouped), an expert
  // that is not resident left out.
  static bool guessable(const MoeBlock& f) {
    const auto planes = [](const ExpertMat& w) { return w.q && w.s && !w.packed(); };
    return (router16(f) || f.router.round.f32) && f.n_experts >= 1 && f.n_experts <= 256 && f.top_k >= 1 &&
           f.top_k <= std::min(f.n_experts, kMoeRouteMaxTopK) && !f.separate_gate_up && planes(f.gate_up) &&
           planes(f.down) && (f.paged_groups.empty() || (f.paged_group_bases_dev && f.paged_group_experts > 0));
  }

  const Pass& ps_;
  bool reading_ = false;
  int planes_ = 0, n_ = 0;  // the guess whose requests are still to go out (0: none)
  bool late_ = false;
};

// The next MoE's router, loop controller, query and norm asked of L2 (option warm, bits 1, 2, 4) while the attention
// runs: RTX 5090, Inkling-2-Mini UD-IQ4_XS plain decoding 204.7 -> 207.5 tok/s with all three (the bank too: no gain).
void warm_next_moe(const Pass& ps, int warm) {
  if (!warm || !ps.s->expert_side.st || !ps.next_moe || !ps.round) return;
  const MoeBlock& f = *ps.next_moe;
  L2Ranges r;
  const size_t H = size_t(f.hidden);
  if (warm & 1) add_round(r, f.router, size_t(f.n_experts) * H);
  if ((warm & 2) && f.loop_rank > 0) {
    const size_t rk = size_t(f.loop_rank);
    add_round(r, f.loop_ctrl.down, rk * 2 * H);
    if (f.loop_ctrl.stacked) {
      add_round(r, f.loop_ctrl.gain_forget, rk * 2 * H);
    } else {
      add_round(r, f.loop_ctrl.gain, rk * H);
      add_round(r, f.loop_ctrl.forget, rk * H);
    }
  }
  if (warm & 4) {
    r.add(f.res_query, H * 4);
    r.add(f.norm.w, H * 4);
  }
  warm_side(ps, r);
}

// A relative-position attention layer: the residual's mixes for q, k and v (the sublayer boundary), their loop
// controllers, norms and projections, the attention, the output projection, and the sublayer's end.
struct RelAttn {
  const Pass& ps;
  const RelAttnBlock& a;
  // Its adapters (ABI 92) read the float32 rows each linear reads, which the generic layer's GEMMs read too: its
  // projections unfused.  Its sublayer boundaries stay fused (shortconv_res_mix_norm, bit for bit the generic steps;
  // o's adapter adds to post_raw before the next boundary reads it), and with them the next MoE's expert guess.
  const bool fused_boundary;
  const bool fused = fused_boundary && !a.lora;
  const RowView& rv = ps.v;
  flyx_seq* const s = ps.s;
  const Launch& L = rv.L;
  const KernelOptions& ko = opts(L);
  const cudaStream_t st = L.st;
  const int R = ps.rows, H = a.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, dr = a.d_rel;
  const int q_dim = nh * hd, kv_dim = nkv * hd, taps = nkv * a.conv;
  const bool is_swa = a.window > 0;
  // A wide round's rows (more than FLYX_MAX_ROWS rows of a round: one sequence's given rows): the fused layer's
  // boundaries, norms, attention kernels and producers in 8 bits run a row a block for any number of rows, and its
  // GEMMs on rows in 8 bits take them a part a launch (round_parts).  What a round of 16 rows or fewer has beside that
  // stays at 16 rows: the skinny GEMMs' three bf16 parts, the rows staged once for a projection and its companion
  // outside a group, the side stream's projections, the expert guess.
  const bool wide = ps.round && R > FLYX_MAX_ROWS;
  // A fused round's producers write a projection's input as its GEMM reads it, in the launch that computes it; the
  // generic layer stages it from float32 rows in a launch of its own for each reader.  A wide round's rows too, in 8
  // bits alone.
  const bool round_q8 = fused && ps.round;
  // K and V go raw into kv_conv then, and rel_attn_prep runs both ShortConvs (two launches and their round trips less).
  const bool prep_convolves = round_q8;
  const bool boundary_round = fused_boundary && ps.round;
  const bool same_in_norm = same_norm(a.q_norm_in, a.k_norm_in) && same_norm(a.q_norm_in, a.v_norm_in);
  // Every input projection packed with 8-bit inputs (RelAttnBlock::in_group; option attn_group): the round stages each
  // of the block's inputs once (the one row a sliding-window block's q, k and v share where it is not looped; else
  // q's, k's and v's own) and one launch computes every projection on them (gemm_group).  An input's 8-bit rows are
  // those each projection's own staging makes of it, a projection's output its own GEMM's: the same bits.
  const bool grouped = round_q8 && ko.attn_group && a.in_group && H % 32 == 0 && L.scratch &&
                       size_t(kRoundGroupInputs) * R * H <= L.scratch->q8_round_cap;
  const bool fast_conv = !ps.round && fused && ko.prefill_proj_fuse;
  float* const k_rows = rv.b.kv_conv;
  float* const v_rows = rv.b.kv_conv + size_t(R) * kv_dim;
  // A global block's taps, K's then V's, each used up by its own ShortConv unless the prep runs both.
  float* const k_dyn = is_swa ? nullptr : rv.b.kv_dyn;
  float* const v_dyn = is_swa ? nullptr : prep_convolves ? rv.b.kv_dyn + size_t(R) * taps : rv.b.kv_dyn;

  // As the steps go: q's, k's and v's inputs [R][H], and what is ready of them.
  const float* in[3] = {rv.b.x, rv.b.x, rv.b.x};
  bool q_staged = false;      // q's normed rows staged in L.scratch
  bool q_normed = false;      // q's normed rows in rv.b.h
  bool group_staged = false;  // a group's one input staged
  bool group_asked = false;   // the group's weights asked of L2
  bool messages_beside = false;
  ExpertGuess guess{ps};

  void run() {
    loop_messages();
    if (grouped) ask_group();
    mix_inputs();
    if (messages_beside) join_side(*L.side, st);
    if (a.loop_rank > 0) control_inputs();
    project();
    const bool out_staged = attend();
    project_out(out_staged);
    leave();
  }

  // The loop messages read only the loop bank, which no kernel of the pass writes: on the side stream beside the
  // sublayer's mix, joined before the controllers read them (option side_loop_msg=0: in turn).  Same bits.
  void loop_messages() {
    if (!a.loop_msg_query) return;
    const bool lean = !ps.round && ko.attn_res_lean;
    if (ps.res && ps.res->paged_rows) {
      const auto* pr = ps.res->paged_rows;
      attn_res_mix_ptrs(pr->loop_ptrs, ps.res->loop_n, pr->loop_bank_out, a.loop_msg_query, 4, R, H, rv.b.loop_msg, st,
                        lean);
      return;
    }
    const auto mix = [&](const Launch& on) {
      attn_res_mix(rv.b.loop_bank, ps.res->loop_n, rv.b.loop_bank_out, a.loop_msg_query, 4, R, H, rv.b.loop_msg, on.st,
                   lean);
    };
    messages_beside = ko.side_loop_msg && ps.round && has_side(L);
    if (messages_beside) launch_beside(*L.side, L, L.scratch, mix);
    else mix(L);
  }

  // A group's weights asked of L2 from here: the kernels before the group's launch (the boundary's, the loop
  // controllers', the norms') leave the bus idle, so the weights travel beside them and the launch reads them from L2.
  // On the GPUs whose tuning table names the blocks to ask from (ahead_blocks: measured as their entries in
  // variants/sm120/tables/rtxpro6000.toml and rtx5090.toml say; option ahead_blocks).
  void ask_group() {
    L2Ranges r;
    r.add(a.w_qgr.blk[0], H);
    r.add(a.w_sink.blk[0], H);
    r.add(a.w_k.blk[0], H);
    if (!is_swa) r.add(a.w_k_conv_proj.blk[0], H);
    r.add(a.w_v.blk[0], H);
    if (!is_swa) r.add(a.w_v_conv_proj.blk[0], H);
    group_asked = warm_side(ps, r, true, ko.ahead_blocks);
  }

  // q's, k's and v's inputs: the residual's mixes (a sliding-window block's one for the three), after the ShortConv the
  // sublayer before left pending, in one launch with it where the boundary is fused; else the residual itself.
  void mix_inputs() {
    const bool pending = ps.res && ps.res->pending.post_raw;
    if (pending && boundary_round && a.res_query && post_conv_pends(rv.b, H) &&
        ps.res->res_n + int(ps.res->pending.res_push) + 1 <= 64) {
      cross_boundary();
    } else {
      if (pending) {
        guess.finish_read();
        flush_pending_post_conv(ps, false);
      }
      const float* x = residual_rows(ps);
      if (R > 1) guess.guess(x, false);
      in[0] = in[1] = in[2] = x;
      if (a.res_query) residual_mix(ps, x, a.res_query, a.res_queries(), rv.b.attn_in, st);
    }
    if (a.res_query)
      for (int j = 0; j < 3; ++j) in[j] = rv.b.attn_in + (is_swa ? 0 : size_t(j) * R * H);
  }

  void cross_boundary() {
    const PendingPostConv pend = std::exchange(ps.res->pending, {});
    float* const x_src = residual_rows(ps);
    float* const x_dst = x_src == rv.b.x ? rv.b.post_out : rv.b.x;
    // The one mix a layer's first projections read, normed in the same launch: in 8 bits for all of a group, or for q
    // and its sink, which may read three bf16 parts beside them (q8_split).
    // (not an adapted layer's: its q path reads float32 normed rows, which the generic norm writes)
    const bool q_q8 = round_q8 && !wide && a.loop_rank == 0 && a.stacked_qgr && a.w_qgr.q8_inputs() && H % 32 == 0;
    const bool swa_reuse = is_swa && same_in_norm && a.w_k.q8_inputs() && a.w_v.q8_inputs();
    const bool q8_only = q_q8 && !grouped && a.w_sink.q8_inputs();
    const bool q8_split = !q8_only && q_q8 && gemm_reads_split(rv.b.h, H, a.w_sink, H, L);
    q_staged = (q8_only || q8_split) && (!is_swa || swa_reuse);
    group_staged = grouped && a.loop_rank == 0 && is_swa && same_in_norm;
    const bool normed = q_staged || group_staged;
    const SublayerNorm mode = !normed                ? SublayerNorm::None
                              : q_staged && !q8_only ? SublayerNorm::AttnQ8Split
                                                     : SublayerNorm::AttnQ8;
    sublayer_boundary(ps, pend.sconv, make_sublayer_post_conv(ps, pend), x_src, x_dst, a.res_query, a.res_queries(),
                      normed && is_swa ? nullptr : rv.b.attn_in, mode, normed ? a.q_norm_in.w : nullptr,
                      a.q_norm_in.offset, a.q_norm_in.eps, nullptr, nullptr, false);
    if (pend.res_push) ++ps.res->res_n;
    ps.res->x_cur = x_dst;
    warm_next_moe(ps, ko.warm);
    guess.guess(x_dst, true);
  }

  const float* message(int j) const { return rv.b.loop_msg + size_t(j) * R * H; }

  // Each input through its loop controller, with its message.
  void control_inputs() {
    if (loop_as_round(ps)) {
      // The q, k and v controllers at once, each writing where its input was mixed (attn_in + j R H).  An SWA block
      // mixes one input for all three there, which the first would write over while the others read it: that one writes
      // to ctrl_cat.
      LoopGate gates[3];
      for (int j = 0; j < 3; ++j) {
        float* dst = j == 0 && in[1] == rv.b.attn_in ? rv.b.ctrl_cat : rv.b.attn_in + size_t(j) * R * H;
        gates[j] = loop_gate(a.loop_ctrl[j], in[j], message(j), dst);
      }
      loop_control(gates, 3, R, H, a.loop_rank, rv.b.ctrl_scratch, L);
      for (int j = 0; j < 3; ++j) in[j] = gates[j].out;
      return;
    }
    // Option loop_ctrl_stack: the three controllers together, q's applied rows in ctrl_gf (its norm below), k's and
    // v's where their inputs were mixed.
    LoopCtl ctl[3];
    for (int j = 0; j < 3; ++j)
      ctl[j] = {&a.loop_ctrl[j], in[j], message(j), j == 0 ? rv.b.ctrl_gf : rv.b.attn_in + size_t(j) * R * H};
    if (fused && apply_loop_ctrls(ctl, 3, R, H, a.loop_rank, rv.b.ctrl_cat, rv.b.ctrl_gate, rv.b.ctrl_gf, L)) {
      for (int j = 0; j < 3; ++j) in[j] = ctl[j].out;
      s->m->loop_together.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    s->m->loop_each.fetch_add(1, std::memory_order_relaxed);
    // Last first: a sliding-window block's three share one mix, which j = 0 would write over.
    for (int j = 2; j >= 0; --j) {
      if (j == 0 && fused) {
        control_and_norm_q();
      } else {
        float* dst = rv.b.attn_in + size_t(j) * R * H;
        apply_loop_ctrl(in[j], message(j), R, H, a.loop_rank, a.loop_ctrl[j], rv.b.ctrl_cat, rv.b.ctrl_gate,
                        rv.b.ctrl_gf, dst, fused, L);
        in[j] = dst;
      }
    }
  }

  // q's controller and its norm: the rows staged in 8 bits for its projections, or in float32.
  void control_and_norm_q() {
    const LoopWeights& w = a.loop_ctrl[0];
    const float* const msg = message(0);
    if (ko.proj_norm_q8 && !ps.round && R > 16 && H % 32 == 0 && a.stacked_qgr && pass_pair_q8(a.w_qgr, a.w_sink) &&
        loop_up_fused(w, rv.b.ctrl_gate, in[0], msg, rv.b.ctrl_gf, R, H, a.loop_rank, true, L)) {
      apply_loop_ctrl_down(in[0], msg, R, H, a.loop_rank, w, rv.b.ctrl_cat, rv.b.ctrl_gate, true, L);
      loop_ctrl_up_apply(rv.b.ctrl_gate, w.gain_forget.w, a.loop_rank, in[0], msg, R, H, rv.b.ctrl_gf, st);
      stage_q8(rv.b.ctrl_gf, a.q_norm_in);
      q_staged = true;
    } else {
      apply_loop_ctrl_norm(in[0], msg, R, H, a.loop_rank, w, a.q_norm_in, rv.b.ctrl_cat, rv.b.ctrl_gate, rv.b.ctrl_gf,
                           rv.b.h, H, L);
      q_normed = true;
    }
  }

  void stage_q8(const float* x, const Norm& n) { rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, L, true); }

  // Two projections of one input that both take a prompt pass's staged 8-bit rows: neither one's GEMM takes float32
  // rows to per-row INT8 (lin_i8_row_f32_takes: staged rows would reach it quantized twice).
  bool pass_pair_q8(const Lin& w, const Lin& companion) const {
    return w.q8_inputs() && companion.q8_inputs() && !lin_i8_row_f32_takes(w, H, R, L) &&
           !lin_i8_row_f32_takes(companion, H, R, L);
  }

  // A projection and where it goes: out [R][N], ld_out apart.
  struct Proj {
    const Lin& lin;
    int N;
    float* out;
    int ld_out;
  };
  void on_staged(const Proj& p, const Launch& on) { gemm_presplit(p.lin, p.N, H, p.out, p.ld_out, R, false, on); }
  void on_normed(const Proj& p) { gemm(rv.b.h, H, p.lin, p.N, H, p.out, p.ld_out, R, false, L); }

  // w's GEMM and its small companion's (a sink, dynamic taps) on the rows already staged: the companion on the side
  // stream where a round may (option side_companion): both read the same rows and write apart, the same bits.
  void pair_on_staged(const Proj& w, const Proj& companion) {
    if (ko.side_companion && ps.round && has_side(L) && L.scratch) {
      const Scratch side = side_scratch(*L.scratch);
      launch_beside(*L.side, L, &side, [&](const Launch& on) { on_staged(companion, on); });
      on_staged(w, L);
      join_side(*L.side, st);
    } else {
      on_staged(w, L);
      on_staged(companion, L);
    }
  }

  // The norm of x for two projections: either both in 8 bits (e.g. Q8_0 w_qgr + Q8_0 w_sink / conv_proj), or w in 8
  // bits and its companion as three bf16 parts.  One launch writes the staged input rows for both GEMMs.  Whether the
  // rows are left staged.
  bool project_pair(const float* x, const Norm& n, const Proj& w, const Proj& companion) {
    const bool w_q8 = round_q8 && !wide && w.lin.q8_inputs();
    if (w_q8 && H % 32 == 0 && companion.lin.q8_inputs()) {
      stage_q8(x, n);
      pair_on_staged(w, companion);
      return true;
    }
    if (w_q8 && gemm_reads_split(rv.b.h, H, companion.lin, H, L)) {
      rmsnorm_q8_split(x, H, n.w, n.offset, n.eps, R, H, L);
      pair_on_staged(w, companion);
      return true;
    }
    if (ko.proj_norm_q8 && fused && !ps.round && R > 16 && H % 32 == 0 && pass_pair_q8(w.lin, companion.lin)) {
      // Option proj_norm_q8 (prompt passes, both weights packed with 8-bit inputs): the norm writes the 8-bit rows both
      // GEMMs read (blocks_stage's work, the same bits), instead of float32 rows each GEMM staged again.
      stage_q8(x, n);
      on_staged(w, L);
      on_staged(companion, L);
      return true;
    }
    rmsnorm(x, H, n.w, n.offset, n.eps, rv.b.h, H, R, H, st);
    on_normed(w);
    on_normed(companion);
    return false;
  }

  bool one_input() const { return in[0] == in[1] && in[0] == in[2] && same_in_norm; }

  void project() {
    // A sliding-window round's K and V projections (their own norms of their own inputs) beside the q path on the side
    // stream, with the side's own 8-bit rows: they read inputs ready before the fork and write only the K/V ShortConv
    // rows, which rel_attn_prep reads after the join.  Option side_kv=0: in turn.  Same bits.  K and V weights in 8
    // bits only: their norms then write the side scratch's q8 rows, never the bf16 split rows the q path's GEMMs share
    // (rmsnorm_split of other weights writes the scratch's planes).
    const bool kv_beside = ko.side_kv && is_swa && H % 64 == 0 && round_q8 && !wide && a.w_k.q8_inputs() &&
                           a.w_v.q8_inputs() && !grouped && !one_input() && has_side(L) && !q_normed;
    if (kv_beside) {
      // The side's 8-bit rows in the GLU's buffers (Launch::glu), which no attention block uses: the q path's rows stay
      // in q8 while the K and V norms write theirs.
      const Scratch side = glu_inputs(side_scratch(*L.scratch));
      launch_beside(*L.side, L, &side, [&](const Launch& on) {
        norm_project(in[1], rv.b.h, k_rows, kv_dim, R, a.k_norm_in, a.w_k, kv_dim, H, on, true);
        norm_project(in[2], rv.b.h, v_rows, kv_dim, R, a.v_norm_in, a.w_v, kv_dim, H, on, true);
      });
    }
    if (grouped) project_group();
    else project_q();
    if (a.lora.rank[kRelLoraQ] + a.lora.rank[kRelLoraGate] + a.lora.rank[kRelLoraRel] > 0) {
      // q's, gate's and rel's adapters on the q input's normed rows (rv.b.h: the generic layer's)
      const int out[3] = {q_dim, q_dim, nh * dr}, col[3] = {0, q_dim, 2 * q_dim};
      lora_after(rv, a.lora, a.lora.down_in_slice(kRelLoraQ, 3, H), kRelLoraQ, 3, out, col, rv.b.h, H, rv.b.proj,
                 rv.ld_proj, R, s->m->need.lora);
    }
    if (kv_beside) join_side(*L.side, st);
    else if (!grouped) project_k_and_v();
  }

  // Every projection in one launch, on one input where q, k and v read one row through one norm (the boundary's kernel
  // may have staged it), else on q's, k's and v's rows through their norms in one launch, one input after the other.
  // The outputs where the block's kernels read them: q|gate|rel, the sink, K and V before their ShortConv (which
  // rel_attn_prep runs) and a global block's dynamic taps, K's then V's.
  void project_group() {
    const int inputs = one_input() ? 1 : kRoundGroupInputs;
    if (group_staged) {  // (the boundary's kernel wrote the one input's rows)
    } else if (inputs == 1) {
      stage_q8(in[0], a.q_norm_in);
    } else {
      const auto rows = [&](int j, const Norm& n) { return NormRows{in[j], H, n.w, n.offset, n.eps}; };
      const NormRows staged[kRoundGroupInputs] = {rows(0, a.q_norm_in), rows(1, a.k_norm_in), rows(2, a.v_norm_in)};
      rmsnorm_q8_inputs(staged, kRoundGroupInputs, R, H, L);
    }
    const int k_in = inputs == 1 ? 0 : 1, v_in = inputs == 1 ? 0 : 2;
    RoundGroupRun runs[kRoundGroupRuns];
    int n = 0;
    runs[n++] = {a.w_qgr.blk[0], 0, rv.b.proj, rv.ld_proj};
    runs[n++] = {a.w_sink.blk[0], 0, rv.b.sink, nh};
    runs[n++] = {a.w_k.blk[0], k_in, k_rows, kv_dim};
    if (!is_swa) runs[n++] = {a.w_k_conv_proj.blk[0], k_in, k_dyn, taps};
    runs[n++] = {a.w_v.blk[0], v_in, v_rows, kv_dim};
    if (!is_swa) runs[n++] = {a.w_v_conv_proj.blk[0], v_in, v_dyn, taps};
    gemm_group(runs, n, inputs, H, R, L, group_asked);
  }

  // q | gate | rel, one matrix or three, and the sink.
  void project_q() {
    const Proj qgr{a.w_qgr, 2 * q_dim + nh * dr, rv.b.proj, rv.ld_proj}, sink{a.w_sink, nh, rv.b.sink, nh};
    if (q_staged) return pair_on_staged(qgr, sink);
    if (a.stacked_qgr && !q_normed) {
      q_staged = project_pair(in[0], a.q_norm_in, qgr, sink);
      return;
    }
    if (!q_normed) rmsnorm(in[0], H, a.q_norm_in.w, a.q_norm_in.offset, a.q_norm_in.eps, rv.b.h, H, R, H, st);
    if (a.stacked_qgr) {
      on_normed(qgr);
    } else {
      on_normed({a.w_q, q_dim, rv.b.proj, rv.ld_proj});
      on_normed({a.w_gate, q_dim, rv.b.proj + q_dim, rv.ld_proj});
      on_normed({a.w_rel, nh * dr, rv.b.proj + 2 * q_dim, rv.ld_proj});
    }
    on_normed(sink);
  }

  void project_k_and_v() {
    // A sliding-window block's q, k and v read one input through one norm: q's 8-bit rows serve k and v too.  The
    // sink's GEMM, the packed GEMMs and the ShortConv that run in between leave those rows as they are.  Neither where
    // gemm takes k's or v's float32 rows to per-row INT8: both then project their own rows (norm_project's), so that
    // k's GEMM leaves nothing in the scratch v would read as q's.
    const bool reuse_q = q_staged && is_swa && one_input() && pass_pair_q8(a.w_k, a.w_v);
    const Proj k{a.w_k, kv_dim, k_rows, kv_dim}, v{a.w_v, kv_dim, v_rows, kv_dim};
    if (reuse_q && prep_convolves && !a.lora && ko.side_kv && has_side(L) && L.scratch) {
      // Both K and V (each narrow, e.g. 1024 cols) read the same staged q8 rows and write disjoint kv_conv slices:
      // running V on the side stream beside K (with side_scratch's own split counters) saturates the GPU in one wave.
      const Scratch side = side_scratch(*L.scratch);
      launch_beside(*L.side, L, &side, [&](const Launch& on) { on_staged(v, on); });
      on_staged(k, L);
      join_side(*L.side, st);
      return;
    }
    project_kv(in[1], a.k_norm_in, k, a.w_k_conv_proj, a.k_conv, 0, k_dyn, kRelLoraK, reuse_q);
    project_kv(in[2], a.v_norm_in, v, a.w_v_conv_proj, a.v_conv, kv_dim, v_dyn, kRelLoraV, reuse_q);
  }

  // K or V (p: where its rows go) and its ShortConv from channel `first` of the block's state, unless the prep runs it.
  void project_kv(const float* x, const Norm& n, const Proj& p, const Lin& taps_w, const float* conv, int first,
                  float* dyn, int lora, bool q_rows) {
    const Proj raw{p.lin, kv_dim, prep_convolves ? p.out : rv.b.act, kv_dim};
    if (q_rows) on_staged(raw, L);
    else if (is_swa)
      norm_project(x, rv.b.h, raw.out, kv_dim, R, n, p.lin, kv_dim, H, L,
                   fused && H % 64 == 0 && (!wide || p.lin.q8_inputs()));
    else project_pair(x, n, raw, {taps_w, taps, dyn, taps});
    if (a.lora.rank[lora] > 0) {  // k's or v's adapter on its input's normed rows (rv.b.h), before the ShortConv
      const int col = 0;
      lora_after(rv, a.lora, a.lora.down_in_at(lora, H), lora, 1, &kv_dim, &col, rv.b.h, H, raw.out, kv_dim, R,
                 s->m->need.lora);
    }
    if (!prep_convolves)
      shortconv_rows(ps, a.sconv, raw.out, kv_dim, conv, dyn, nkv, first, kv_dim, a.conv, p.out, kv_dim, false, nullptr,
                     fast_conv, false);
  }

  // The attention over the K/V with the rows' own: gated outputs in act, or as the output projection's GEMM reads them
  // (true: in the scratch).
  bool attend() {
    const KvBuf& kb = s->kv[size_t(a.kv)];
    KvRef kv = kb.ref();
    // A prompt pass that starts or ends inside a tile of 16 positions is staged too: the staging holds whole tiles
    // from the first position of the tile of the pass's first position.
    const bool use_stage = stage_strata(ps, kb, nkv, kv, /*partial_tiles=*/true);
    // The output projection's 8-bit rows from the attention's last kernel (a warp a group of 32 within a head); a round
    // that reads a low-bit copy ends in that copy's attention, which writes float32 rows.
    const bool q8 = round_q8 && a.w_o.q8_inputs() && hd % 32 == 0 &&
                    (!wide || size_t(R) * q_dim <= L.scratch->q8_round_cap) && !ps.reads_copy(kb);
    const int ring_span = kb.swa_ring ? std::max(1, kb.ring - a.window) : R;
    const bool past_ring = !ps.round && kb.swa_ring && R > ring_span && !prep_convolves && !use_stage && !kb.vk &&
                           !ps.reads_copy(kb) && !q8;
    bool split = !past_ring && fused && !wide && !a.w_o.q8_inputs() && q_dim % 64 == 0;  // ... or its three bf16 parts
    bool staged = q8 || split;
    if (ps.batch) {
      // A round of several sequences (regions/batch_rel.cpp): its attention writes the out projection's input rows as
      // q8 and split say where one launch attends every sequence's rows, else float32 rows for that projection.
      staged = rel_attn_seqs(ps, a, k_dyn, v_dyn, prep_convolves, fused, q8, split);
      split = split && staged;
    } else if (past_ring) {
      staged = attend_unrolled(kb, kv);
      if (!staged) attend_in_spans(kv, ring_span);
    } else {
      const ConvState c = conv_state(ps, a.sconv);
      const KvShortConv conv{a.k_conv, a.v_conv, k_dyn, v_dyn, c.win, c.w_stride, kSlotCur, c.next_sel, c.skip,
                             c.replay, c.r_stride, kSlotCur, c.channels, a.conv};
      rows(0, R).prep(kv, prep_convolves ? &conv : nullptr, use_stage ? s->position & ~15 : 0,
                      ko.attn_prep_warp && !ps.round);
      if (use_stage) flush_strata(ps, kb, nkv, kv);
      if (ps.reads_cache(kb)) staged = attend_cache(kb, q8, split) || staged;
    }
    if (ps.reads_copy(kb))
      strata_round_attention(ps, kb, nh, nkv, hd, 1.f / std::sqrt(float(hd)), rv.b.qbuf, rv.b.proj + q_dim, rv.ld_proj,
                             split ? nullptr : rv.b.act, rv.b.part, L, &a);
    return staged;
  }

  RelRows rows(int first, int n) const { return {rv, a, R, s->P, first, n, first}; }

  // Whether a prompt pass's flash kernel writes the out projection's 8-bit rows as well (option attn_out_q8): not
  // across prefill windows or a ring's spans, whose float32 rows the out projection quantizes to the same bits; nor
  // where gemm takes that projection's float32 rows to per-row INT8 (8-bit rows would reach it quantized twice).
  bool flash_writes_q8(const KvRef& kv) const {
    return ko.attn_out_q8 && fused && !ps.round && !L.round_rows && R > FLYX_MAX_ROWS && a.w_o.q8_inputs() &&
           !lin_i8_row_f32_takes(a.w_o, q_dim, R, L) && hd % 32 == 0 && dr <= 64 && ko.attention != kAttnSplit &&
           kv.fp8();
  }

  // Over the cache itself.  Whether the rows are the flash kernel's in 8 bits.
  bool attend_cache(const KvBuf& kb, bool q8, bool split) {
    if (const int windows = ps.round ? 0 : s->windows(kb, R)) {
      rel_attn_windows(ps, a, kb, windows, !split);
      return false;
    }
    const bool through_stage = kb.vk && !s->reads_direct(kb, R, ps.round);
    const KvRef& kv = through_stage ? kb.staged() : kb.ref();
    const bool flash_q8 = !split && !ps.reads_copy(kb) && flash_writes_q8(kv);
    if (through_stage) s->stage_before(kb, 0, R, st);
    // A prompt pass far into a global layer lends its rows' softmax state to the far key tiles' kernel (option
    // attn_far_tiles), on FP8 tensor cores under option flash_fp8 where the load keeps its K/V on the device, the same
    // for every session of it: their windowed passes would take those keys in binary16.
    RelWindow lent;
    lent.far_e4m3 = ko.flash_fp8 && kv.fp8() && s->kv_on_device();
    if (!ps.round && rv.b.attn_state && rel_far_pass(L, s->position, R, a.rel_extent, a.window, lent.far_e4m3))
      lent.far_state = rv.b.attn_state;
    rows(0, R).attend(kv, !(split || q8 || flash_q8), ps.round ? kRoundSplits : kPrefillSplits, lent, q8 || flash_q8);
    if (through_stage) s->stage_after(kb, st);
    return flash_q8;
  }

  // A prompt pass wider than a sliding window's ring, its K/V laid out a slot a position in act (which the attention
  // leaves alone where it writes the out projection's 8-bit rows): the window before the pass copied out of the ring,
  // one prep and one attention, the pass's last rows copied into it.  False, nothing launched: not such a pass, or act
  // does not hold it.
  bool attend_unrolled(const KvBuf& kb, const KvRef& ring) {
    const size_t k_row = size_t(nkv) * size_t(hd), scale_row = size_t(nkv) * sizeof(float);
    const auto plane = [&](size_t row) { return (size_t(std::max(s->position + R, 0)) * row + 255u) & ~size_t(255u); };
    const size_t k_plane = plane(k_row), scale_plane = plane(scale_row);
    if (!flash_writes_q8(ring) || a.lora || ring.kq || ring.host_writes || ring.scale_split != INT32_MAX ||
        kb.ring <= a.window || kb.sink != 0 || ring.ring_pad != 0 || kb.copy_hosted || !rv.b.act ||
        2 * k_plane + 2 * scale_plane > size_t(R) * size_t(rv.ld_act) * sizeof(float))
      return false;
    KvRef flat = ring;
    flat.ring = flat.sink = flat.ring_pad = 0;
    uint8_t* const base = reinterpret_cast<uint8_t*>(rv.b.act);
    flat.k = base;
    flat.v = base + k_plane;
    flat.ks = reinterpret_cast<float*>(base + 2 * k_plane);
    flat.vs = reinterpret_cast<float*>(base + 2 * k_plane + scale_plane);
    flat.ks_far = flat.vs_far = nullptr;
    // Positions [p0, p0 + n) between the ring's slots and the flat rows.
    const auto copy = [&](bool out_of_ring, int p0, int n) {
      for (int done = 0; done < n;) {
        const int pos = p0 + done, slot = pos % kb.ring, take = std::min(n - done, kb.ring - slot);
        const auto part = [&](void* flat_rows, void* ring_rows, size_t row) {
          uint8_t* f = static_cast<uint8_t*>(flat_rows) + size_t(pos) * row;
          uint8_t* r = static_cast<uint8_t*>(ring_rows) + size_t(slot) * row;
          CK(cudaMemcpyAsync(out_of_ring ? f : r, out_of_ring ? r : f, size_t(take) * row, cudaMemcpyDeviceToDevice,
                             st));
        };
        part(flat.k, ring.k, k_row);
        part(flat.v, ring.v, k_row);
        part(flat.ks, ring.ks, scale_row);
        part(flat.vs, ring.vs, scale_row);
        done += take;
      }
    };
    const int before = std::min(s->position, a.window - 1), keep = std::min(R, kb.ring);
    if (before > 0) copy(true, s->position - before, before);
    rows(0, R).prep(flat, nullptr, 0, ko.attn_prep_warp && !ps.round);
    rows(0, R).attend(flat, false, kPrefillSplits, {}, true);
    copy(false, s->position + R - keep, keep);
    return true;
  }

  // The same pass in spans the ring has room for, so that no write of a span lands on a key its window still reads.
  // Every span past FLYX_MAX_ROWS rows where the pass is: launch_rel_flash's bits do not follow the split (class K).
  void attend_in_spans(const KvRef& kv, int span) {
    constexpr int kLeast = FLYX_MAX_ROWS + 1;
    for (int at = 0; at < R;) {
      int n = std::min(span, R - at);
      const int left = R - (at + n);
      if (R > FLYX_MAX_ROWS && span >= 2 * kLeast && left > 0 && left < kLeast) n = R - at - kLeast;
      rows(at, n).prep(kv, nullptr, 0, ko.attn_prep_warp);
      rows(at, n).attend(kv, true, kPrefillSplits);
      at += n;
    }
  }

  void project_out(bool staged) {
    guess.ask(false);
    if (staged) gemm_presplit(a.w_o, H, q_dim, rv.b.post_raw, H, R, false, L);
    else gemm(rv.b.act, q_dim, a.w_o, H, q_dim, rv.b.post_raw, H, R, false, L);
    if (a.lora.out_rank > 0) {  // o's adapter on the gated attention's float32 rows
      const int col = 0;
      lora_after(rv, a.lora, a.lora.down_out(), kRelLoraO, 1, &H, &col, rv.b.act, q_dim, rv.b.post_raw, H, R,
                 s->m->need.lora);
    }
    guess.ask(true);
  }

  // The output into the residual through its ShortConv, or left pending for the next sublayer's boundary.
  void leave() {
    guess.finish_read();
    const PendingPostConv out{rv.b.post_raw, a.post_conv, a.sconv, 2 * kv_dim, a.conv, a.res_push != 0};
    if (boundary_round && ps.res && a.post_conv && post_conv_pends(rv.b, H)) {
      ps.res->pending = out;
      return;
    }
    float* const x = residual_rows(ps);
    PagedRowState* const pr = ps.res ? ps.res->paged_rows : nullptr;
    end_sublayer(ps, out, x, pr && pr->visit_out ? pr->visit_out : x, fast_conv, false);
    if (pr && pr->visit_out_obj >= 0) pr->x_cur_obj = pr->visit_out_obj;
  }
};

}  // namespace

void rel_attn_layer(const Pass& ps, const RelAttnBlock& a, bool fused) { RelAttn{ps, a, fused}.run(); }

}  // namespace flyx::cuda
