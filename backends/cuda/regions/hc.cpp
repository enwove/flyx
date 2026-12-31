// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hyper-connections (READ, WRITE, MIX, SCATTER and their static form) and the PLE block on their streams.
#include <algorithm>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/runtime/moe_pairs16.h"

namespace flyx::cuda {

namespace {

// A pass's streams in bf16 (ResState::hc_wide16): RowBufs::hc_wide's bytes as [rows][streams][hidden] bf16 values.
bf16* wide16_of(const RowBufs& b) { return reinterpret_cast<bf16*>(b.hc_wide); }

bool wide16(const Pass& ps) { return ps.res && ps.res->hc_wide16; }

bool aligned(const void* p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// Whether a pass keeps its hyper-connection streams in bf16 from its FLYX_HC_EXPAND on: a prefill pass of more
// than FLYX_MAX_ROWS rows, a layer-major pass's sub-passes among them (no round, no round_rows bits), whose model and
// plan read the streams only through the bf16 launchers (plan_takes_hc_wide16), under option hc_wide16.  Every row of
// such a pass rounds the streams the same way, whatever drafter the session has.
// Never a model of static reads and writes (hc_static): hc_read and hc_write keep the streams in float32.
bool hc_wide16_pass(const Pass& ps, int streams, int hidden) {
  return ps.res && !ps.round && ps.rows > FLYX_MAX_ROWS && !ps.v.L.round_rows && ps.s->m->opt.hc_wide16 &&
         !ps.s->m->hc_static && ps.v.b.hc_wide && hc_row_kernel_takes(ps.rows, streams, hidden, ps.v.L) &&
         plan_takes_hc_wide16(ps.s->m, ps.p);
}

// Whether the block right after a fused prefill pass's HC MIX takes x staged in 8 bits by the MIX's up projection
// (gemm_q8_0_tma_hc_mix_wide16's q8_out: k_stage_q8's bits) for its first GEMM on x, before anything else of it
// writes L.scratch: a GDN's or an attention's in-projection (gdn_layer, attn_layer), or a MoE's shared gate|up where
// its router is k_moe_route_pass256 and the shared expert runs first (moe_layer's shexp_pass_q8; a MoE that does not
// get there stages x itself).  Only in the same step (next_in_step): both nodes
// carve the step's workspace alike (WorkspaceOpKind::generic, the same rows; never a compact MoE's carve, which only a
// model with relative attentions has), so L.scratch is the same and nothing runs between them.  Refused whenever the
// consumer's unstaged gemm() would take direct float32 -> per-row INT8 (lin_i8_row_f32_takes), so Gate 2 (fused vs
// unfused) and Gate 4 (tapped vs non-tapped layers under a drafter) keep identical single-quantized per-row INT8.
bool next_reads_pass_q8(const Pass& ps, int H, int R, const Launch& L) {
  if (ps.capture) return false;
  if (!ps.res || !ps.res->next_in_step || !ps.next_block || !ps.next_fused || ps.round || L.round_rows ||
      R <= FLYX_MAX_ROWS || H % 32 != 0)
    return false;
  if (const auto* ng = std::get_if<GdnBlock>(ps.next_block)) {
    if (!ng->body_only || ng->lora || ng->hidden != H || !ng->w_in.q8_inputs()) return false;
    return gdn_q8_in16_takes(*ng, H, R, L) || !lin_i8_row_f32_takes(ng->w_in, H, R, L);
  }
  if (const auto* na = std::get_if<AttnBlock>(ps.next_block))
    return na->body_only && !na->lora && na->hidden == H && na->w_in.q8_inputs() &&
           !lin_i8_row_f32_takes(na->w_in, H, R, L) &&
           (na->index_state < 0 || !lin_i8_row_f32_takes(na->index_in, H, R, L));
  if (const auto* nm = std::get_if<MoeBlock>(ps.next_block))
    return ps.s->m->need.rel_q <= 0 && nm->body_only && !nm->post_conv && !nm->res_query && !nm->lora &&
           nm->mlp < 0 && nm->loop_rank == 0 && !nm->router_in && !nm->expert_scale && nm->hidden == H &&
           nm->shared_inter > 0 && nm->shared_gu.q8_inputs() && !lin_i8_row_f32_takes(nm->shared_gu, H, R, L) &&
           !nm->paged_groups.empty() &&
           moe_route_pass256_takes(ps.v.b.x, H, nm->router.round, R, nm->n_experts, H, nm->top_k, L);
  return false;
}

// Whether the next block, where x is staged by the MIX for its first GEMM on x (next_reads_pass_q8),
// reads x through L.scratch alone and then overwrites b.x (accumulate = false): a
// body_only GDN or attention layer with no adapters and (if QSA) 8-bit index_in (a DSA indexer reads x in float32:
// dsa_inputs).  Then gemm_q8_0_tma_hc_mix_wide16 may leave the float32 b.x rows unwritten.
bool next_skips_pass_x(const Pass& ps) {
  if (ps.capture) return false;
  if (!ps.next_block || residual16(ps)) return false;
  if (const auto* ng = std::get_if<GdnBlock>(ps.next_block)) return ng->body_only && !ng->lora;
  if (const auto* na = std::get_if<AttnBlock>(ps.next_block))
    return na->body_only && !na->lora && !na->post_norm.w &&
           (na->index_state < 0 || (na->index_mode == FLYX_INDEX_QSA && na->index_in.q8_inputs()));
  return false;
}

// The weights of the first GEMM on x of the GDN, attention or MLP right after this node, where that block is its body
// alone (its norm and residual the hyper-connections'); null for any other block.
const Lin* next_body_lin(const Pass& ps, int H) {
  if (!ps.next_block || !ps.next_fused) return nullptr;
  const auto body = [&](const auto* n, const Lin* w) { return n->body_only && n->hidden == H ? w : nullptr; };
  if (const auto* g = std::get_if<GdnBlock>(ps.next_block)) return body(g, &g->w_in);
  if (const auto* a = std::get_if<AttnBlock>(ps.next_block)) return body(a, &a->w_in);
  if (const auto* f = std::get_if<MlpBlock>(ps.next_block)) return body(f, &f->w_gu);
  return nullptr;
}

// Whether an HC READ also leaves its rows where the first GEMM on x of the body right after it reads them
// (HcRead::stage; q8: in 8 bits), as the MIX does (hc_up_mix's stage_lin, the pass kernels' stage_x), in the same step
// (a round's next node): up to FLYX_MAX_ROWS rows where that GEMM takes them staged (can_stage_lin, the consumers'
// `staged`), a prefill pass's more in 8 bits where a GDN or an attention reads them so (next_reads_pass_q8,
// staged_pass_q8).  Never an MoE's rows: moe_layer stages its own.
bool hc_read_stages(const Pass& ps, int H, int R, const Launch& L, bool* q8) {
  if (!ps.res || !(ps.round || ps.res->next_in_step)) return false;
  const Lin* w = next_body_lin(ps, H);
  if (!w) return false;
  if (can_stage_lin(*w, H, R, L)) {
    *q8 = w->q8_inputs();
    return true;
  }
  *q8 = true;
  return !std::holds_alternative<MlpBlock>(*ps.next_block) && next_reads_pass_q8(ps, H, R, L);
}

// A fused prefill READ can write per-row INT8 alone if the next body in this step consumes it before any
// other use of L.scratch and overwrites x. Match gemm's single quantization from the float32 rows.
bool hc_read_stages_i8_row(const Pass& ps, int H, int R, const Launch& L) {
  if (ps.capture || ps.round || !ps.res || !ps.res->next_in_step || !ps.next_block || !ps.next_fused ||
      residual16(ps) || !aligned(ps.v.b.x, 16))
    return false;
  if (const auto* g = std::get_if<GdnBlock>(ps.next_block))
    return g->body_only && !g->lora && g->hidden == H && lin_i8_row_f32_takes(g->w_in, H, R, L);
  const auto* f = std::get_if<MlpBlock>(ps.next_block);
  if (const auto* m = std::get_if<MoeBlock>(ps.next_block)) {
    // The MLP can run first only when both the router and latent_down read the separate side rows.
    if (!m->body_only || !m->from_side || m->latent <= 0 || m->mlp < 0 || m->lora || m->router_in ||
        m->res_query || m->post_conv || m->loop_rank || (ps.res->x_cur && ps.res->x_cur != ps.v.b.x))
      return false;
    f = &block<MlpBlock>(ps.s->m, m->mlp);
  }
  return f && f->body_only && f->act == FLYX_MOE_RELU2 && !f->lora && f->hidden == H &&
         lin_i8_row_f32_takes(f->w_gu, H, R, L);
}

// Whether a mixer's HC WRITE is left for its layer's FFN READ right after it (ResState::pending_hc_write), which
// writes and reads in one launch (hc_write_read): fused, that READ the next node (HcBlock::write_read, the layer's
// own), and nothing of the step's ending between them (a prefill pass's same step; a round has none).
bool hc_write_defers(const Pass& ps, const HcBlock& hc, bool fused) {
  return fused && ps.res && ps.next_fused && hc.write_read >= 0 && size_t(hc.write_read) < ps.s->m->blocks.size() &&
         ps.next_block == &ps.s->m->blocks[size_t(hc.write_read)] && (ps.round || ps.res->next_in_step);
}

// The scatter an earlier node left (ResState::pending_hc_scatter), taken where this node's own norm launch can do it
// (streams and hidden its own); one it cannot take is written now, and none is returned.
ResState::PendingHcScatter take_scatter(const Pass& ps, int streams, int hidden, bool fused) {
  if (!ps.res) return {};
  const auto& left = ps.res->pending_hc_scatter;
  if (fused && left && left.streams == streams && left.hidden == hidden)
    return std::exchange(ps.res->pending_hc_scatter, {});
  flush_pending_hc_scatter(ps);
  return {};
}

// x into the streams in one launch with the MoE's sum left to it (ResState::pending_moe_sum), where the kernel takes
// both; else false, and nothing is done.
bool scatter_with_sum(const Pass& ps, int C, int H, float* wide_copy) {
  const auto& b = ps.v.b;
  auto& sum = ps.res->pending_moe_sum;
  if (!sum || sum.hidden != H || wide16(ps) || !aligned(b.hc_wide, 16) || !aligned(wide_copy, 16)) return false;
  hc_moe_scatter(sum.down_buf, sum.ew, sum.top_k, sum.moe_input, sum.shared_router, sum.shared_expert, b.x,
                 b.hc_inject, b.hc_wide, wide_copy, ps.rows, C, H, ps.v.L);
  sum = {};
  return true;
}

}  // namespace

void flush_pending_moe_sum(const Pass& ps) {
  if (!ps.res) return;
  if (ps.res->pending_moe.active) {
    const auto pm = ps.res->pending_moe;
    ps.res->pending_moe = {};
    moe_sum_slots_shared(pm.slots, pm.ew, pm.rows, pm.top_k, pm.hidden, pm.x, pm.input, pm.router, pm.expert, ps.v.L,
                         pm.down16);
  }
  if (ps.res->pending_moe_sum) {
    const auto pm = ps.res->pending_moe_sum;
    ps.res->pending_moe_sum = {};
    moe_sum_slots_shared(pm.down_buf, pm.ew, ps.rows, pm.top_k, pm.hidden, ps.v.b.x, pm.moe_input, pm.shared_router,
                         pm.shared_expert, ps.v.L);
  }
}

void ple_layer(const Pass& ps, const PleBlock& b, bool fused) {
  auto* s = ps.s;
  const auto& rv = ps.v;
  const auto& buf = rv.b;
  const auto& sc = s->sconv.at(b.state);
  const PleWindow window{sc.win, sc.replay, sc.w_stride, sc.r_stride};
  const int R = ps.rows, H = b.dims.hidden, C = b.dims.streams, W = C * H, heads = b.heads(), D = b.dims.row_width,
            Z = heads * D;
  flush_pending_moe_sum(ps);  // (none reaches a PLE block: hc_layer takes it)
  const bool w16 = wide16(ps);
  const auto scatter = take_scatter(ps, C, H, fused);
  const auto* tree = tree_of(ps);
  cudaStream_t st = rv.L.st;
  if (ps.batch && !b.table)  // (no model with such a block shares a round: batch_hc.cpp hc_model)
    throw std::logic_error("ple_layer: a shared round on a PLE table off the device");
  // When b.table is directly addressable (mapped host RAM or VRAM) and fused + side_stream is on, fork ple_hash +
  // ple_decode onto L.side so its PCIe/VRAM decode overlaps the deferred HC scatter + query RMSNorm on st.  Both
  // branches touch strictly disjoint buffers (ple_ids/ple_embed vs hc_wide/hc_norm/wide_copy; neither touches
  // L.scratch) and L.side joins before gemm(key)/gemm(value) consume ple_embed (fusion=0 stays sequential).
  const bool ple_side = fused && b.table && rv.L.side && rv.L.side->st && opts(rv.L).side_stream;
  auto run_query_norm = [&] {
    if (scatter && w16)
      hc_scatter_rmsnorm_bf16(buf.x, buf.hc_inject, wide16_of(buf), b.nq.w, b.nq.offset, b.nq.eps, buf.hc_norm, R, C, H,
                              rv.L, false, false, nullptr, scatter.wide_copy);
    else if (scatter)
      hc_scatter_rmsnorm(buf.x, buf.hc_inject, buf.hc_wide, scatter.wide_copy, b.nq.w, b.nq.offset, b.nq.eps,
                         buf.hc_norm, R, C, H, rv.L, false, false, nullptr);
    else if (w16)
      hc_scatter_rmsnorm_bf16(nullptr, nullptr, wide16_of(buf), b.nq.w, b.nq.offset, b.nq.eps, buf.hc_norm, R, C, H,
                              rv.L);
    else
      hc_rmsnorm(buf.hc_wide, W, b.nq.w, b.nq.offset, b.nq.eps, buf.hc_norm, W, R, C, H, st, &rv.L);
  };
  if (ple_side) {
    Launch on = rv.L;
    on.st = rv.L.side->st;
    on.side = nullptr;
    CK(cudaEventRecord(rv.L.side->fork, st));
    CK(cudaStreamWaitEvent(on.st, rv.L.side->fork, 0));
    if (ps.batch) ple_hash_seqs(ps, b, &on);
    else ple_hash(b.dims, window, buf.tokens, buf.ple_ids, R, s->P, tree, on.st, &on);
    ple_decode(b.table, b.stride, b.dtype, D, buf.ple_ids, R * heads, buf.ple_embed, on.st, b.scale, &on);
    CK(cudaEventRecord(rv.L.side->join, on.st));
    // Release the side stream's capture tail once join holds it (matching MoeRun::start_shared_side) so the next
    // L.side branch starts cleanly from its own fork without a redundant edge out of ple_decode.
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(on.st, &capturing));
    if (capturing == cudaStreamCaptureStatusActive)
      CK(cudaStreamUpdateCaptureDependencies(on.st, nullptr, nullptr, 0, cudaStreamSetCaptureDependencies));
    run_query_norm();
    CK(cudaStreamWaitEvent(st, rv.L.side->join, 0));
  } else {
    if (b.table) {
      // (A round of several sequences: each one's rows through its own token window, regions/batch_hc.cpp.)
      if (ps.batch) ple_hash_seqs(ps, b, &rv.L);
      else ple_hash(b.dims, window, buf.tokens, buf.ple_ids, R, s->P, tree, st, &rv.L);
      ple_decode(b.table, b.stride, b.dtype, D, buf.ple_ids, R * heads, buf.ple_embed, st, b.scale, &rv.L);
    } else if (ps.round) {
      s->ple_prefetch.materialize_round(ps, b);
    } else {
      s->ple_prefetch.materialize(ps, b);
    }
  }
  gemm(buf.ple_embed, Z, b.key, W, Z, buf.proj, W, R, false, rv.L);
  gemm(buf.ple_embed, Z, b.value, H, Z, buf.h, H, R, false, rv.L);
  hc_rmsnorm(buf.proj, W, b.nk.w, b.nk.offset, b.nk.eps, buf.act, W, R, C, H, st, &rv.L);
  if (!ple_side) run_query_norm();
  ple_gates(buf.act, buf.hc_norm, buf.h, H, C, R, buf.proj, st, &rv.L);
  hc_rmsnorm(buf.proj, W, b.nc.w, b.nc.offset, b.nc.eps, buf.ple_input, W + 1, R, C, H, st, &rv.L);
  if (ps.batch) return ple_convolve_seqs(ps, b);  // (each sequence's rows through its own token window)
  const int snap = !ps.round && s->pass_snap >= 0 ? kSlotExplicit + s->snap_slot : -1;
  // As every state's: a plain round writes the next window in the pass, a round with drafts at commit (an adaptive
  // round's verify of its anchor's row alone, checkpoint 0, included).
  const int next = !ps.round ? kSlotCur : ps.p->width == 0 ? kSlotNext : -1;
  if (w16)
    ple_convolve_bf16(b.dims, window, b.conv, buf.proj, buf.ple_input, wide16_of(buf), buf.tokens, R, s->P, tree,
                      ps.round, next, snap, s->pass_snap - s->position, st, &rv.L);
  else
    ple_convolve(b.dims, window, b.conv, buf.proj, buf.ple_input, buf.hc_wide, buf.tokens, R, s->P, tree, ps.round,
                 next, snap, s->pass_snap - s->position, st, &rv.L);
}

void flush_pending_hc_scatter(const Pass& ps) {
  if (!ps.res || !ps.res->pending_hc_scatter) return;
  const auto& v = ps.v;
  const auto [C, H, wide_copy] = std::exchange(ps.res->pending_hc_scatter, {});
  if (scatter_with_sum(ps, C, H, wide_copy)) return;
  flush_pending_moe_sum(ps);
  if (wide16(ps))
    hc_rows_bf16(FLYX_HC_SCATTER, v.b.x, wide16_of(v.b), v.b.hc_inject, ps.rows, C, H, v.L.st, wide_copy);
  else
    hc_rows(FLYX_HC_SCATTER, v.b.x, v.b.hc_wide, nullptr, v.b.hc_inject, nullptr, ps.rows, C, H, v.L.st, wide_copy);
}

void flush_pending_hc_write(const Pass& ps) {
  if (!ps.res || !ps.res->pending_hc_write) return;
  const auto pw = ps.res->pending_hc_write;
  ps.res->pending_hc_write = {};
  hc_write(ps.v.b.hc_wide, ps.v.b.x, pw.hidden, pw.w, pw.r, ps.rows, pw.streams, pw.hidden, ps.v.L.st, &ps.v.L);
}

namespace {

// The static READ and WRITE of the streams (hc_static models: float32 streams, no MIX or SCATTER beside them).
// READ: x (and with has_side the side rows) from the streams, staged too where the next body's first GEMM reads x so
// (hc_read_stages); a mixer's WRITE left for it runs in the same launch (hc_write_read).  WRITE: x into the streams,
// or left for the FFN READ right after it (hc_write_defers).
void hc_static_layer(const Pass& ps, const HcBlock& hc, bool fused) {
  const auto& b = ps.v.b;
  const Launch& L = ps.v.L;
  const int R = ps.rows, H = hc.hidden, C = hc.streams;
  flush_pending_hc_scatter(ps);
  flush_pending_moe_sum(ps);
  if (hc.phase == FLYX_HC_WRITE) {
    flush_pending_hc_write(ps);
    if (hc_write_defers(ps, hc, fused)) {
      ps.res->pending_hc_write = {hc.w_write, hc.r_diag, C, H};
      return;
    }
    hc_write(b.hc_wide, b.x, H, hc.w_write, hc.r_diag, R, C, H, L.st, &L);
    return;
  }
  bool q8 = false;
  const bool stage = fused && hc_read_stages(ps, H, R, L, &q8);
  HcRead x_read{hc.w_read, hc.norm.w, hc.norm.offset, hc.norm.eps, b.x, H, stage, q8};
  const HcRead side_read{hc.w_side, hc.side_norm.w, hc.side_norm.offset, hc.side_norm.eps, b.side, H};
  const HcRead* side = hc.has_side ? &side_read : nullptr;
  const ResState::PendingHcWrite pw = ps.res ? ps.res->pending_hc_write : ResState::PendingHcWrite{};
  const bool write_read = fused && pw && pw.streams == C && pw.hidden == H;
  if (fused && !stage && hc_read_stages_i8_row(ps, H, R, L)) {
    HcRead row = x_read;
    row.i8_row = true;
    row.out = nullptr;
    if (hc_read_i8_row_takes(b.hc_wide, write_read ? b.x : nullptr, H, H, row, side, L)) x_read = row;
  }
  if (write_read) {
    ps.res->pending_hc_write = {};
    if (!hc_write_read(b.hc_wide, b.x, H, pw.w, pw.r, R, C, H, x_read, side, L)) {
      hc_write(b.hc_wide, b.x, H, pw.w, pw.r, R, C, H, L.st, &L);
      hc_read(b.hc_wide, R, C, H, x_read, side, L);
    }
  } else {
    flush_pending_hc_write(ps);
    hc_read(b.hc_wide, R, C, H, x_read, side, L);
  }
  if (ps.res) ps.res->x_staged = {.rows = stage, .q8 = stage && q8, .i8_row = x_read.i8_row};
}

// The streams' start: x in every one of them.  Their format is decided here for the pass (ResState lives as long as
// it): every later reader (HC blocks, PLE blocks, HC-mean taps after the COLLAPSE too) follows it.
void hc_expand(const Pass& ps, const HcBlock& hc) {
  const auto& b = ps.v.b;
  const int R = ps.rows, H = hc.hidden, C = hc.streams;
  flush_pending_hc_scatter(ps);
  flush_pending_moe_sum(ps);
  if (ps.res) ps.res->hc_wide16 = hc_wide16_pass(ps, C, H);
  if (wide16(ps)) hc_rows_bf16(hc.phase, b.x, wide16_of(b), nullptr, R, C, H, ps.v.L.st);
  else hc_rows(hc.phase, b.x, b.hc_wide, nullptr, b.hc_inject, nullptr, R, C, H, ps.v.L.st);
}

// x into the streams by their inject gates, with the sum a MoE before it left to it.  Left itself where the next node
// norms these streams: that launch does both (ResState::pending_hc_scatter).
void hc_scatter(const Pass& ps, const HcBlock& hc, bool fused) {
  const auto& b = ps.v.b;
  const Launch& L = ps.v.L;
  const int R = ps.rows, H = hc.hidden, C = hc.streams;
  flush_pending_hc_scatter(ps);
  const Block* next = fused && ps.res && ps.next_fused ? ps.next_block : nullptr;
  const auto* nhc = next ? std::get_if<HcBlock>(next) : nullptr;
  const auto* nple = next ? std::get_if<PleBlock>(next) : nullptr;
  const bool mix_next =
      nhc && (nhc->phase == FLYX_HC_MIX || nhc->phase == FLYX_HC_COLLAPSE) && nhc->streams == C && nhc->hidden == H;
  const bool ple_next = nple && nple->dims.streams == C && nple->dims.hidden == H;
  if (ps.res && ps.res->pending_moe.active) {
    // Prefill MoE sum left to this node (moe_layer: same step, so its down16 pairs and routing are still bound):
    // where the next node overwrites x without reading it (a fused MIX or COLLAPSE of these streams), the sum goes
    // straight into the streams (hc_moe_scatter: x neither written nor read back); else it is written to x here.
    auto& pm = ps.res->pending_moe;
    const HcMoeSum moe{pm.down16, pm.ew, pm.input, pm.router, pm.expert, pm.top_k};
    if (mix_next && pm.rows == R && pm.hidden == H && pm.x == b.x && hc_moe_scatter_takes(moe, R, C, H, L)) {
      pm = {};
      if (wide16(ps)) hc_moe_scatter(moe, b.hc_inject, nullptr, wide16_of(b), R, C, H, L);
      else hc_moe_scatter(moe, b.hc_inject, b.hc_wide, nullptr, R, C, H, L);
      return;
    }
    flush_pending_moe_sum(ps);
  }
  if (ps.res && ps.res->pending_moe_sum) {
    const bool with_norm = mix_next && ps.res->pending_moe_sum.hidden == H && !wide16(ps);  // HcMix::take_sum
    if (!with_norm) {
      if (fused && scatter_with_sum(ps, C, H, nullptr)) return;
      flush_pending_moe_sum(ps);
    }
  }
  if (mix_next || ple_next) {
    ps.res->pending_hc_scatter = {C, H};
    return;
  }
  if (wide16(ps)) hc_rows_bf16(hc.phase, b.x, wide16_of(b), b.hc_inject, R, C, H, L.st);
  else hc_rows(hc.phase, b.x, b.hc_wide, nullptr, b.hc_inject, nullptr, R, C, H, L.st);
}

// w as one whole Q8_0 matrix that takes 8-bit inputs, its codes where a kernel loads 16 bytes at once; null for any
// other storage.
const BlockMat* whole_q8_0(const Lin& w) {
  if (!w.packed() || w.blk.size() != 1) return nullptr;
  const BlockMat& m = w.blk[0];
  return m.dtype == FLYX_DT_GGML_Q8_0 && m.q8 && aligned(m.data, 16) ? &m : nullptr;
}

// A MIX or a COLLAPSE of the streams into x: their norm, the down projection (a MIX's inject gates beside it), the up
// projection, the mix.  How each runs is said first, by the members below, from the shapes, the weights' formats, the
// options and the scratch; what changes a value's arithmetic among them holds for the fused and the generic layer
// alike (Gate 2) and never depends on the rows of a pass (Gate 4, class K).  Then the steps, in run's order.
struct HcMix {
  const Pass& ps;
  const HcBlock& hc;
  const bool fused;
  const RowBufs& b = ps.v.b;
  const Launch& L = ps.v.L;
  const Scratch* const sc = L.scratch;
  const cudaStream_t st = L.st;
  const int R = ps.rows, H = hc.hidden, C = hc.streams, W = C * H;
  const bool w16 = wide16(ps);  // the streams in bf16

  // What earlier nodes left for the norm's launch: x's scatter, and a MoE's sum with it.
  const ResState::PendingHcScatter scatter = take_scatter(ps, C, H, fused);
  const ResState::PendingMoeSumShared sum = take_sum();
  const float* const scattered = scatter ? b.x : nullptr;

  // The inject gates: rows of the down projection's own matrix (stacked), or a GEMM of their own (gates_apart).
  const bool stacked = hc.phase == FLYX_HC_MIX && lin_present(hc.down_inject);
  const bool gates_apart = hc.phase == FLYX_HC_MIX && !stacked;
  const Lin& down_w = stacked ? hc.down_inject : hc.down;
  const int down_n = stacked ? hc.rank + C : hc.rank;

  // ---- a prefill pass: more than FLYX_MAX_ROWS rows, none of them a wide round's
  const bool few = R <= FLYX_MAX_ROWS || L.round_rows;
  // The up projection on act's rows in 8 bits, with the mix behind it.
  const bool pass_up = !few && whole_q8_0(hc.up) && hc.rank > 0 && hc.rank % 256 == 0 && sc && sc->q8 &&
                       sc->q8_scale && size_t(R) * size_t(hc.rank) <= sc->dispatch_abuf_cap() && aligned(sc->q8, 16) &&
                       aligned(sc->q8_scale, 16) && aligned(hc.up.blk[0].scales, 8) && opts(L).q8_tma &&
                       gemm_q8_0_tma_supported();
  const bool pass_stage =
      pass_up && down_w.q8_inputs() && H % 32 == 0 && size_t(R) * size_t(W) <= sc->dispatch_abuf_cap();
  // The down projection by per-row INT8 rows that the norm writes: bf16 streams, the gates stacked, rank 256.
  const bool down_i8 = !sum && w16 && pass_stage && stacked && opts(L).q8_tma && opts(L).i8_row != 0 &&
                       gemm_i8_row_tma_supported() && hc.rank == 256 && C >= 1 && C <= 4 && W >= 64 && W % 64 == 0 &&
                       W <= 131008 && whole_q8_0(down_w) && down_w.blk[0].rows == down_n && down_w.blk[0].data &&
                       down_w.blk[0].scales &&
                       hc_scatter_rmsnorm_bf16_row_i8_takes(scattered, wide16_of(b), hc.norm.w, R, C, H, L,
                                                            scatter.wide_copy);
  // The norm stages its rows in 8 bits for a GEMM only where gemm would not take them to per-row INT8 in float32
  // (lin_i8_row_f32_takes; down_i8 writes that GEMM's per-row rows itself): 8-bit rows would reach it quantized twice.
  // Else it writes hc_norm's float32 rows, which fusion=0's gemm reads.
  const bool stage_rows = pass_stage && (down_i8 || !lin_i8_row_f32_takes(down_w, W, R, L));
  const bool gates_staged = stage_rows && hc.inject.q8_inputs() && !lin_i8_row_f32_takes(hc.inject, W, R, L);
  const bool pass_skips_norm = stage_rows && (!gates_apart || gates_staged);
  // The bf16-stream mix kernels' sigmoid, wherever pass_up's fused mix is theirs: every mix by hc_rows takes it too.
  const bool fast_mix = w16 && pass_skips_norm;
  // act in per-row INT8 for the up projection: written so by the down projection (act_by_down: codes, then the rows'
  // scales, over act's float32 rows), else made from act's rows as blocks_stage leaves them, in place, their scales in
  // row_scale (act_repacked).  The scratch's room picks only between ways of the same bits (the down's fused tile on
  // W's per-row form in its tail, or the q8w GEMM and the split; the up's mix on W's per-row form there, or on its
  // Q8_0 codes).
  const size_t act_scales_at = (size_t(R) * 256 + 255) & ~size_t(255);
  const bool act_by_down = down_i8 && act_i8_fits();
  const bool act_repacked = !act_by_down && pass_up && w16 && pass_skips_norm && hc.rank == 256 &&
                            opts(L).i8_row != 0 && sc->row_scale && gemm_i8_row_tma_supported();

  // ---- a round's rows, or as few (a wide round's 16 at a time, each with a narrow round's bits)
  const HcUpMix up_mix = hc_up_mix_of(hc, R, L);  // the up projection and the mix in one launch
  // Down and SiLU in one launch (hc_down_silu_q8): it adds in an order of its own, so a wide round's rows through gemm
  // would not have a narrow round's bits.
  const bool down_q8 = few && hc.rank > 0 && H % 32 == 0 && sc && sc->q8 && sc->q8_scale && sc->q8_sums &&
                       size_t(R) * size_t(W) <= sc->q8_round_cap && aligned(sc->q8, 16) && whole_q8_0(down_w);
  const bool stage_down = pass_up ? stage_rows
                                  : down_q8 || (can_stage_lin(down_w, W, R, L) &&
                                                (!down_w.q8_inputs() || H % 32 == 0));
  const BlockMat* const gates_q8 = down_q8 && gates_apart ? whole_q8_0(hc.inject) : nullptr;
  const bool gates_staged_few = gates_apart && stage_down && down_w.q8_inputs() == hc.inject.q8_inputs() &&
                                can_stage_lin(hc.inject, W, R, L);
  // Where down (and the gates) read only L.scratch and hc_up_mix_q8 is the sole reader of the normed streams, the norm
  // leaves [R][streams] inverse RMS values in hc_norm, not [R][streams * H] rows, and hc_up_mix_q8 norms the streams in
  // its registers: the same bits (hc_norm is this node's own, never read outside it).
  const bool few_skips_norm = up_mix.q8 && !w16 && !ps.capture && stage_down && b.hc_wide && b.hc_norm && hc.norm.w &&
                              (!gates_apart || gates_q8 || gates_staged_few);

  // The normed streams, or their inverse RMS values alone: hc_norm holds one of the two.
  const bool skips_norm = pass_skips_norm || few_skips_norm;
  float* const normed = skips_norm ? nullptr : b.hc_norm;
  float* const inv_rms = skips_norm ? b.hc_norm : nullptr;

  void run() {
    if (!fused) return generic();
    if (down_i8) {
      norm_and_down_i8();
    } else {
      norm();
      down();
    }
    if (pass_up) return up_and_mix_pass();
    if (up_mix) return up_and_mix_few();
    up();
    mix();
  }

  ResState::PendingMoeSumShared take_sum() const {
    if (scatter && ps.res->pending_moe_sum && ps.res->pending_moe_sum.hidden == H && !w16)
      return std::exchange(ps.res->pending_moe_sum, {});
    flush_pending_moe_sum(ps);
    return {};
  }

  // Whether act's bytes hold its per-row INT8 form, clear of the staged rows the down projection reads as it writes.
  bool act_i8_fits() const {
    const size_t bytes = act_scales_at + size_t(R) * sizeof(float);
    const auto disjoint = [&](const void* p, size_t n) {
      const uintptr_t at = reinterpret_cast<uintptr_t>(b.act), q = reinterpret_cast<uintptr_t>(p);
      return at + bytes <= q || q + n <= at;
    };
    return aligned(b.act, 16) && bytes <= size_t(R) * 256 * sizeof(float) &&
           disjoint(sc->q8, size_t(R) * size_t(H)) &&
           disjoint(sc->q8_scale, size_t(R) * size_t(H / 32) * sizeof(float));
  }
  int8_t* act_i8() const { return reinterpret_cast<int8_t*>(b.act); }
  float* act_i8_scales() const { return reinterpret_cast<float*>(act_i8() + act_scales_at); }

  // The norm of the streams, what was left for its launch before it; its rows staged for the down GEMM where that takes
  // them so.
  void norm() {
    if (sum)
      hc_moe_scatter_rmsnorm(sum.down_buf, sum.ew, sum.top_k, sum.moe_input, sum.shared_router, sum.shared_expert,
                             b.hc_inject, b.hc_wide, scatter.wide_copy, hc.norm.w, hc.norm.offset, hc.norm.eps, normed,
                             R, C, H, L, stage_down, down_w.q8_inputs(), inv_rms, sum.inputs_ahead);
    else if (w16)
      hc_scatter_rmsnorm_bf16(scattered, b.hc_inject, wide16_of(b), hc.norm.w, hc.norm.offset, hc.norm.eps, normed, R,
                              C, H, L, stage_down, down_w.q8_inputs(), inv_rms, scatter.wide_copy);
    else
      hc_scatter_rmsnorm(scattered, b.hc_inject, b.hc_wide, scatter.wide_copy, hc.norm.w, hc.norm.offset, hc.norm.eps,
                         normed, R, C, H, L, stage_down, down_w.q8_inputs(), inv_rms);
  }

  // The norm's rows straight into per-row INT8 (sc->q8, sc->row_scale: no q8_scale written, none repacked), then the
  // down projection and the gates in one GEMM of them: the fused tile, its inputs read once, or where its tiles fit one
  // wave the q8w GEMM into b.proj and the split.
  void norm_and_down_i8() {
    hc_scatter_rmsnorm_bf16_row_i8(scattered, b.hc_inject, wide16_of(b), hc.norm.w, hc.norm.offset, hc.norm.eps, R, C,
                                   H, L, b.hc_norm, scatter.wide_copy);
    int8_t* w_row = nullptr;  // W's per-row form where the room holds it (else the q8w GEMM)
    float* w_rs = nullptr;
    carve_i8_row_w(*sc, size_t(down_n) * size_t(W), size_t(down_n) * sizeof(float), w_row, w_rs);
    if (!gemm_i8_row_tma_hc_down(sc->q8, sc->row_scale, down_w.blk[0].data, down_w.blk[0].scales, hc.rank, C, W, w_row,
                                 w_rs, b.proj, i8_row_split_tail(*sc), act_by_down ? nullptr : b.act,
                                 act_by_down ? act_i8() : nullptr, act_by_down ? act_i8_scales() : nullptr,
                                 b.hc_inject, R, st))
      throw std::logic_error("cuda: per-row INT8 HC down_inject refused a pass it takes");
  }

  // w's GEMM on the normed streams: as the norm staged them, or on its float32 rows.
  void on_normed(const Lin& w, int N, float* out, bool staged) {
    if (staged) gemm_presplit(w, N, W, out, N, R, false, L);
    else gemm(b.hc_norm, W, w, N, W, out, N, R, false, L);
  }

  void down() {
    if (down_q8) return down_and_silu_q8();
    if (stacked) {
      on_normed(down_w, down_n, b.proj, stage_down);
      hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
      return;
    }
    on_normed(down_w, hc.rank, b.act, stage_down);
    hc_down_silu(b.act, int64_t(R) * hc.rank, C, st);
    if (gates_apart) on_normed(hc.inject, C, b.hc_inject, gates_staged || gates_staged_few);
  }

  // The staged rows, 16 a launch, and the gates in the same launch where their weights are bf16 or Q8_0.
  void down_and_silu_q8() {
    const bool gates_bf16 = gates_apart && !hc.inject.packed() && !hc.inject.q && hc.inject.w &&
                            aligned(hc.inject.w, 16) && aligned(b.hc_norm, 16);
    const bool with_gates = stacked || gates_q8 || gates_bf16;
    for (int at = 0; at < R; at += FLYX_MAX_ROWS) {
      const Scratch staged = slice_scratch(*sc, at, W, true);
      Launch part = L;
      part.scratch = &staged;
      hc_down_silu_q8(down_w.blk[0], gates_q8, gates_bf16 ? hc.inject.w : nullptr,
                      gates_bf16 ? b.hc_norm + size_t(at) * W : nullptr, b.act + size_t(at) * hc.rank,
                      with_gates ? b.hc_inject + size_t(at) * C : nullptr, std::min(FLYX_MAX_ROWS, R - at), C, H,
                      hc.rank, part);
    }
    if (gates_apart && !with_gates) on_normed(hc.inject, C, b.hc_inject, gates_staged_few);
  }

  void up() { gemm(b.act, hc.rank, hc.up, W, hc.rank, b.proj, W, R, false, L); }
  void up_i8(const int8_t* act, const float* act_scales) {
    const BlockMat& u = hc.up.blk[0];
    if (!gemm_i8_row_tma_q8w(act, act_scales, u.data, u.scales, W, hc.rank, b.proj, nullptr, W, R, false,
                             i8_row_split_tail(*sc), st))
      throw std::logic_error("cuda: per-row INT8 HC up refused a pass it takes");
  }
  void mix() {
    hc_rows(hc.phase, b.x, b.hc_wide, b.hc_norm, b.hc_inject, b.proj, R, C, H, st, nullptr, fast_mix);
  }

  // A prefill pass's up projection: act staged where gemm would stage it, then gains and mix together.  Nothing is
  // written into the scratch while the kernel reads it.  The next block stages x itself, unless the kernel does
  // (stage_x: a MIX on bf16 streams whose next block reads x in 8 bits, next_reads_pass_q8): then x's codes and scales
  // take the scratch's first R * H bytes and floats, where the next block reads them, and act's go past them (a_at,
  // 512-byte aligned: its scales stay 16-byte aligned), so no CTA writes what another reads.
  void up_and_mix_pass() {
    const BlockMat& u = hc.up.blk[0];
    const int runs = gemm_blocks_q8_runs(opts(L).tuning, u.rows, hc.rank);
    const size_t a_at = (size_t(R) * size_t(H) + 511) / 512 * 512;
    const bool stage_x = w16 && pass_skips_norm && hc.phase == FLYX_HC_MIX && (hc.rank == 256 || runs == 1) &&
                         a_at + size_t(R) * size_t(hc.rank) <= sc->dispatch_abuf_cap() &&
                         next_reads_pass_q8(ps, H, R, L);
    float* const x = stage_x && next_skips_pass_x(ps) ? nullptr : b.x;
    int8_t* const x_q8 = stage_x ? sc->q8 : nullptr;
    float* const x_scale = stage_x ? sc->q8_scale : nullptr;
    const auto x_staged = [&] {  // (staged_pass_q8 for the next block; before_node clears it for any other)
      if (stage_x) ps.res->x_staged = {.rows = true, .q8 = true};
    };
    const int8_t* a_i8 = act_by_down ? act_i8() : nullptr;  // act's rows in their per-row INT8 form
    const float* a_rs = act_by_down ? act_i8_scales() : nullptr;
    // Where gemm takes act's float32 rows to per-row INT8 (lin_i8_row_f32_takes) and the per-row INT8 up projection
    // does not, the Q8_0 mix kernels' 8-bit rows would give other bits: the generic GEMM and mix below, as fusion=0.
    if (!a_i8 && (act_repacked || !lin_i8_row_f32_takes(hc.up, hc.rank, R, L))) {
      Scratch a_sc = *sc;
      Launch a_launch = L;
      if (stage_x) {
        a_sc.q8 += a_at;
        a_sc.q8_scale += a_at / 32;
        a_sc.abuf_cap -= a_at;
        if (a_sc.pass_abuf_cap != ~size_t(0))
          a_sc.pass_abuf_cap = a_sc.pass_abuf_cap > a_at ? a_sc.pass_abuf_cap - a_at : 0;
        a_launch.scratch = &a_sc;
      }
      blocks_stage(b.act, hc.rank, hc.rank, R, a_launch, true);
      if (act_repacked) {
        if (!i8_row_repack_a_q8_0(a_sc.q8, a_sc.q8_scale, R, hc.rank, a_sc.q8, sc->row_scale, st))
          throw std::logic_error("cuda: per-row INT8 HC up refused act's staged rows");
        a_i8 = a_sc.q8;
        a_rs = sc->row_scale;
      } else {
        // bf16 streams: the normalized values recomputed from them (pass_skips_norm) or read from hc_norm, which
        // hc_scatter_rmsnorm_bf16 wrote from the rounded streams; the float32 kernel reads no stream in the latter.
        const bool mixed =
            w16 && pass_skips_norm
                ? gemm_q8_0_tma_hc_mix_wide16(a_sc.q8, a_sc.q8_scale, u.data, u.scales, wide16_of(b), hc.norm.w,
                                              hc.norm.offset, b.hc_norm, x, R, C, H, hc.rank, runs, st, x_q8, x_scale)
                : gemm_q8_0_tma_hc_mix(a_sc.q8, a_sc.q8_scale, u.data, u.scales, b.hc_wide, hc.norm.w, hc.norm.offset,
                                       inv_rms, normed, x, R, C, H, hc.rank, runs, st);
        if (mixed) return x_staged();
      }
    }
    if (a_i8) {
      // The fused mix at every width, on W's per-row form where the room holds it, else on its Q8_0 codes: the same
      // bits.  Where it refuses the shapes or pointers, the q8w GEMM into proj and hc_rows below.
      int8_t* w_row = nullptr;
      float* w_rs = nullptr;
      carve_i8_row_w(*sc, size_t(W) * size_t(hc.rank), size_t(W) * sizeof(float), w_row, w_rs);
      if (gemm_i8_row_tma_hc_mix_wide16(a_i8, a_rs, u.data, u.scales, wide16_of(b), hc.norm.w, hc.norm.offset,
                                        b.hc_norm, x, R, C, H, hc.rank, w_row, w_rs, st, x_q8, x_scale))
        return x_staged();
      up_i8(a_i8, a_rs);
    }
    // The unfused mix after the per-row INT8 up projection's q8w GEMM, on act's float32 rows for gemm, or where the
    // Q8_0 mix kernel refused the shapes (no tensor map): hc_norm first where it was skipped, from the scattered
    // streams (hc_scatter_rmsnorm_bf16 with no scatter, as fusion=0; hc_rmsnorm: hc_scatter_rmsnorm's bits).
    if (pass_skips_norm && w16) norm_scattered_bf16();
    else if (pass_skips_norm)
      hc_rmsnorm(b.hc_wide, W, hc.norm.w, hc.norm.offset, hc.norm.eps, b.hc_norm, W, R, C, H, st);
    if (!a_i8) up();
    mix();
  }

  void norm_scattered_bf16() {
    hc_scatter_rmsnorm_bf16(nullptr, nullptr, wide16_of(b), hc.norm.w, hc.norm.offset, hc.norm.eps, b.hc_norm, R, C, H,
                            L);
  }

  // A round's: x staged too for the first GEMMs on it of the block after, where that is a body.
  void up_and_mix_few() {
    StagedX x{};
    const auto stages = [&](const Lin& w) {
      if (can_stage_lin(w, H, R, L)) x = {.rows = true, .q8 = w.q8_inputs()};
      return x.rows;
    };
    const Block* next = ps.res && ps.next_fused ? ps.next_block : nullptr;
    const auto* moe = next ? std::get_if<MoeBlock>(next) : nullptr;
    if (const Lin* w = next ? next_body_lin(ps, H) : nullptr) {
      stages(*w);
    } else if (moe && moe->body_only && moe->hidden == H) {
      if (!stages(moe->router) && (moe->router.round.f32 || moe->router.round.b16) && moe->shared_inter > 0)
        stages(moe->shared_gu);
      const MoeScratch* msc = b.moe_sc.pairs ? &b.moe_sc : nullptr;
      x.moe_q8 = !moe->latent && msc && ps.round && moe_round_q8(moe->gate_up, R, moe->top_k, H, msc, L) &&
                 (!moe->separate_gate_up || moe_round_q8(moe->up, R, moe->top_k, H, msc, L));
      x.moe_mins =
          x.moe_q8 && (moe_q8_mins(moe->gate_up) || (moe->separate_gate_up && moe_q8_mins(moe->up)));
    }
    const MoeScratch* moe_rows = x.moe_q8 ? &b.moe_sc : nullptr;
    if (up_mix.bf16)
      hc_up_mix(b.act, hc.up.w, b.hc_norm, b.x, R, C, H, hc.rank, L, x.rows, x.q8, moe_rows, x.moe_mins);
    else
      hc_up_mix_q8(b.act, hc.up.blk[0], normed, b.x, R, C, H, hc.rank, L, x.rows, x.q8, moe_rows, x.moe_mins,
                   inv_rms ? b.hc_wide : nullptr, inv_rms ? hc.norm.w : nullptr, inv_rms ? hc.norm.offset : 0.f,
                   inv_rms);
    if (ps.res) ps.res->x_staged = x;
  }

  // fusion=0: a launch for each part, on the arithmetic the fused layer's choices name.
  void generic() {
    if (w16) norm_scattered_bf16();
    else
      for (int c = 0; c < C; ++c)
        rmsnorm(b.hc_wide + c * H, W, hc.norm.w + c * H, hc.norm.offset, hc.norm.eps, b.hc_norm + c * H, W, R, H, st);
    // The per-row INT8 GEMMs on W's Q8_0 codes (q8w): the fused kernels' bits, with no room for W's per-row form.
    if (down_i8) {
      if (!i8_row_quant_f32(b.hc_norm, R, W, sc->q8, sc->row_scale, st) ||
          !gemm_i8_row_tma_q8w(sc->q8, sc->row_scale, down_w.blk[0].data, down_w.blk[0].scales, down_n, W, b.proj,
                               nullptr, down_n, R, false, i8_row_split_tail(*sc), st))
        throw std::logic_error("cuda: unfused per-row INT8 HC down_inject refused a pass it takes");
      hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
    } else if (stacked) {
      on_normed(down_w, down_n, b.proj, false);
      hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
    } else {
      on_normed(down_w, hc.rank, b.act, false);
      hc_down_silu(b.act, int64_t(R) * hc.rank, C, st);
      if (gates_apart) on_normed(hc.inject, C, b.hc_inject, false);
    }
    if (act_by_down) {
      if (!i8_row_quant_f32(b.act, R, hc.rank, sc->q8, sc->row_scale, st))
        throw std::logic_error("cuda: unfused per-row INT8 HC up refused act's rows");
      up_i8(sc->q8, sc->row_scale);
    } else if (act_repacked) {
      blocks_stage(b.act, hc.rank, hc.rank, R, L, true);
      if (!i8_row_repack_a_q8_0(sc->q8, sc->q8_scale, R, hc.rank, sc->q8, sc->row_scale, st))
        throw std::logic_error("cuda: unfused per-row INT8 HC up refused act's staged rows");
      up_i8(sc->q8, sc->row_scale);
    } else {
      up();
    }
    mix();
  }
};

}  // namespace

HcUpMix hc_up_mix_of(const HcBlock& hc, int R, const Launch& L) {
  if ((R > FLYX_MAX_ROWS && !L.round_rows) || hc.rank > 1024) return {};
  return {.bf16 = !hc.up.packed() && !hc.up.q && hc.up.w,
          .q8 = whole_q8_0(hc.up) && hc.rank > 0 && hc.rank % 32 == 0};
}

void hc_layer(const Pass& ps, const HcBlock& hc, bool fused) {
  switch (hc.phase) {
    case FLYX_HC_READ:
    case FLYX_HC_WRITE: return hc_static_layer(ps, hc, fused);
    case FLYX_HC_EXPAND: return hc_expand(ps, hc);
    case FLYX_HC_SCATTER: return hc_scatter(ps, hc, fused);
    default: HcMix{ps, hc, fused}.run();
  }
}

const MoeScratch* moe_pairs16_view(const MoeBlock& f, const MoeScratch* msc, bool round, int rows, const Launch& L,
                                   MoeScratch& store) {
  // (latent experts' pairs stay float32: their sum, latent wide, is a GEMM's input, not the block's output)
  if (!msc || f.latent > 0) return msc;
  DownPairsLayer d;
  d.down_biases = f.down_b != nullptr;
  d.resident_down = f.down.n_experts > 0;
  d.has_cold_down = false;
  d.resident_nvfp4 = f.down.q != nullptr;
  d.resident_packed = f.down.packed();
  d.resident_dtype = d.resident_packed ? f.down.blk.dtype : -1;
  d.resident_q8 = d.resident_packed && f.down.blk.q8;
  const auto fmt = down_pairs_format(opts(L).moe_pairs_f16, round, rows, FLYX_MAX_ROWS, d);
  if (!fmt || !moe_down_pairs16(fmt->nvfp4, fmt->dtype, fmt->q8, rows, f.top_k, f.hidden, f.inter, msc, L)) return msc;
  store = *msc;
  store.down16 = reinterpret_cast<__half*>(msc->down_buf);
  return &store;
}

}  // namespace flyx::cuda
