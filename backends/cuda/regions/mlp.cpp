// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MLP blocks: SwiGLU and squared ReLU, on the GPU or the CPU, with the norm of the block after them.
#include <algorithm>

#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

namespace {

// Common guard for fusing a block's trailing post-norm residual add with the immediately following block's input
// RMSNorm staging: strictly fused (Gate 2), single-pass (not a layer-major sub-pass), not paged prefill (where
// bind_op may re-carve L.scratch before the next node), not a wide round, and next block dense-resident (never
// reading an unacquired streamed dense slot).
bool can_fuse_next_sandwich(const Pass& ps, int R, const Launch& L, bool fused) {
  if (!fused || !ps.res || !ps.next_block || !ps.next_fused || ps.sub >= 0 || !L.scratch || residual16(ps))
    return false;
  if ((ps.round || L.round_rows) && R > FLYX_MAX_ROWS) return false;
  const flyx_bmodel* m = ps.s->m;
  if (!ps.round && m->paged && m->paged->has_plan() && m->paged->executor().in_pass()) return false;
  const std::ptrdiff_t next_idx = ps.next_block - m->blocks.data();
  if (next_idx < 0 || size_t(next_idx) >= m->blocks.size()) return false;
  if (paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, int(next_idx))) return false;
  return true;
}

}  // namespace

NormAhead staged_norm(const Norm& n, const Lin& w, int H, int R, int round_rows, const Launch& L) {
  if (!n.w || lin_i8_row_f32_takes(w, H, R, L)) return {};  // (that GEMM reads the norm's float32 rows)
  // Single-CTA norm_add_rmsnorm_split serializes put_q8 across ceil(H/512) chunks on 1 SM; for large-H Q8
  // (H > kSandwichQ8), kNormCache=16 norm_add + multi-CTA k_rmsnorm_q8 [R, ceil(H/512)] runs faster across SMs, but
  // for a one-row round up to the width the GPU's table names (sandwich_q8_takes).
  if (w.q8_inputs() && !sandwich_q8_takes(H, round_rows, opts(L).round_sandwich_q8)) return {};
  return {&n, w.q8_inputs(), lin_hi_only(w)};
}

NormAhead next_mlp_norm(const Pass& ps, int H, int R, const Launch& L, bool fused) {
  if (!can_fuse_next_sandwich(ps, R, L, fused)) return {};
  const flyx_bmodel* m = ps.s->m;
  const MlpBlock* nf = std::get_if<MlpBlock>(ps.next_block);
  if (!nf) {
    const auto* nm = std::get_if<MoeBlock>(ps.next_block);
    if (!nm || nm->body_only || nm->post_conv || nm->res_query || nm->loop_rank > 0 || nm->lora || nm->mlp < 0)
      return {};
    if (paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, nm->mlp)) return {};
    nf = &block<MlpBlock>(m, nm->mlp);
    // fused_moe does not check the beside-MLP's dimensions; match fused_mlp's requirement for staged inputs.
    if (nf->hidden % 64 != 0 || nf->inter % 64 != 0) return {};
  }
  if (nf->body_only || nf->lora || nf->hidden != H || (ps.round && nf->paged_cpu_mlp)) return {};
  return staged_norm(nf->norm, nf->w_gu, H, R, ps.round ? R : 0, L);
}

const AttnBlock* next_sandwich_attn(const Pass& ps, int H, int R, const Launch& L, bool fused) {
  if (!can_fuse_next_sandwich(ps, R, L, fused)) return nullptr;
  const AttnBlock* na = ps.next_fused_attn;
  if (!na || na != std::get_if<AttnBlock>(ps.next_block)) return nullptr;
  if (na->body_only || na->lora || na->hidden != H) return nullptr;
  return staged_norm(na->norm, na->w_in, H, R, ps.round ? R : 0, L) ? na : nullptr;
}

void add_normed(float* x, const float* y, int H, const Norm& n, const float* scale, int R, const NormAhead& next,
                const Launch& L) {
  if (next)
    norm_add_rmsnorm_split(x, H, y, H, n.w, n.offset, n.eps, scale, next.norm->w, next.norm->offset, next.norm->eps, R,
                           H, L, next.q8, nullptr, next.hi_only);
  else
    norm_add(x, H, y, H, n.w, n.offset, n.eps, scale, R, H, L.st);
}

// ---- MlpRun

void MlpRun::run() {
  if (in_one_gemm()) return;
  project();
  activate_down();
}

LastLin MlpRun::last(int ld_act) const { return {w.down, H, I, rv.b.act, ld_act, w.lora, 2}; }

// down on its rows staged in on.scratch (an adapter on it on the float32 ones swiglu_split leaves beside, I apart), or
// on act's.
void MlpRun::down(bool staged, const Launch& on) {
  last_linear(rv, last(staged ? I : rv.ld_act), R, staged, y, add, on);
}

void MlpRun::stage_norm() {
  if (input != MlpRows::f32) return;
  rmsnorm_split(rv.b.x, H, norm->w, norm->offset, norm->eps, R, H, L, w.gu.q8_inputs(), nullptr, lin_hi_only(w.gu));
  input = MlpRows::staged;
}

// The activation in the gate|up GEMM's epilogue, where a kernel does both, then down: no float32 gate|up rows, and a
// launch fewer.
bool MlpRun::in_one_gemm() {
  if (!fused || gateless || w.lora.in_rank > 0 || input == MlpRows::i8_row || gu_row || down_row) return false;
  return R > FLYX_MAX_ROWS ? pass_in_one_gemm() : round_in_one_gemm();
}

bool MlpRun::pass_in_one_gemm() {
  if (!norm || w.lora) return false;
  const auto stage = [&](const Launch& on) {
    if (x16) rmsnorm_split(x16_of(rv), H, norm->w, norm->offset, norm->eps, R, H, on, w.gu.q8_inputs());
    else rmsnorm_split(rv.b.x, H, norm->w, norm->offset, norm->eps, R, H, on, w.gu.q8_inputs());
  };
  // On block weights whose GEMM the tiles take: the norm's 8-bit rows in proj, since that GEMM writes the activated
  // ones where it would read its own.
  if (input == MlpRows::f32 && !x16 &&
      mlp_pass_glu_takes(w.gu, w.down, H, I, rv.b.proj, rv.ld_proj, R, w.exact, L)) {
    const Scratch normed = pass_rows_at(*L.scratch, rv.b.proj, R, H);
    Launch in = L;
    in.scratch = &normed;
    stage(in);
    mlp_pass_glu(w.gu, H, I, R, w.act, in, L);
    down(true, L);
    return true;
  }
  // On bf16 and NVFP4 weights: the activated rows in bf16
  if (!glu_bf16()) return false;
  Launch gu = L;
  if (input == MlpRows::f32) {
    // gate|up's GEMM alone reads the norm's rows: in NVFP4, as it reads them, where it takes them so
    if (!norm_a4(w.gu, H, R, L)) stage(L);
    else if (x16) gu = norm_a4_rows(x16_of(rv), H, *norm, R, H, L);
    else gu = norm_a4_rows(rv.b.x, H, *norm, R, H, L);
  }
  gu.glu_act = w.act;
  gemm_glu_presplit(w.gu, I, H, R, gu);
  if (!x16) {
    gemm_on_glu(w.down, H, I, y, H, R, add, L);
  } else if (!gemm_on_glu_bf16(w.down.q, w.down.s, w.down.rs, H, I, x16_of(rv), H, R, true, L)) {
    throw std::logic_error("cuda: a bf16 residual's down projection is a W4A4 GEMM");
  }
  return true;
}

bool MlpRun::round_in_one_gemm() {
  const float* const x = input == MlpRows::f32 && !norm ? rv.b.x : nullptr;  // a body's rows, not staged
  // On block weights with 8-bit inputs on both sides: the GEMM writes swiglu_split's rows beside its own input
  if (!x && w.gu.packed() && w.down.q8_inputs() &&
      gemm_blocks_round_glu_takes(w.gu.blk.data(), int(w.gu.blk.size()), R, I, L)) {
    stage_norm();
    const RoundGlu glu{rv.b.proj, rv.ld_proj, I, w.act, w.exact, act_beside()};
    Launch gu = first;
    gu.glu = &glu;
    gemm_presplit(w.gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, gu);
    const Scratch act_q8 = glu_inputs(*L.scratch);
    Launch on = L;
    on.scratch = &act_q8;
    down(true, on);
    return true;
  }
  // On NVFP4 weights on both sides: the activated rows in bf16 in proj, which the down GEMM reads as its high parts
  // (its one plane: gemm_fp4_presplit reads no other)
  if (w.lora || !down_splits() || !nvfp4_glu_takes(w.gu, w.down, x, H, I, rv.b.proj, rv.ld_proj, R, L)) return false;
  stage_norm();
  const Scratch act_planes = nvfp4_glu(w.gu, x, H, I, rv.b.proj, R, w.act, w.exact, first);
  Launch on = L;
  on.scratch = &act_planes;
  down(true, on);
  return true;
}

void MlpRun::project() {
  const int N = gateless ? I : 2 * I;
  if (input == MlpRows::i8_row) gemm_blocks_i8_row_staged(w.gu.blk[0], H, rv.b.proj, rv.ld_proj, R, false, first);
  else if (input == MlpRows::staged) gemm_presplit(w.gu, N, H, rv.b.proj, rv.ld_proj, R, false, first);
  else if (norm) norm_project_adapted(rv, R, *norm, w.gu, N, H, fused, w.lora);
  else gemm(rv.b.x, H, w.gu, N, H, rv.b.proj, rv.ld_proj, R, false, first);
}

void MlpRun::adapters_in() {
  const int gu[2] = {I, I};
  lora_in_end(rv, w.lora, 2, gu, rv.b.h, H, H, R, L);
}

void MlpRun::activate_down() {
  if (down_splits()) {
    std::optional<LoraGlu> beside;
    if (w.lora.in_rank > 0 && !(beside = lora_in_glu(rv, w.lora, H, R, L))) adapters_in();
    swiglu_split(rv.b.proj, rv.ld_proj, I, R, L, w.down.q8_inputs(), act_beside(), beside.value_or(LoraGlu{}), w.act,
                 w.exact, w.limit);
    return down(true, L);
  }
  adapters_in();
  // (rows ld_act != I apart reach gemm's per-row INT8 through its 32-value groups, other bits than the direct ones)
  if (down_row && !w.lora && !gateless && !w.exact && rv.ld_act == I && w.down.blk[0].rows == H &&
      swiglu_row_i8(rv.b.proj, rv.ld_proj, I, R, w.act, L.scratch->q8, L.scratch->row_scale, L))
    return gemm_blocks_i8_row_staged(w.down.blk[0], I, y, H, R, add, L);
  activate();
  down(false, L);
}

void MlpRun::activate() {
  swiglu(rv.b.proj, rv.ld_proj, I, rv.b.act, rv.ld_act, R, L, w.act, w.exact, w.limit);
  // The fused gate|up GEMM of a prompt pass keeps the activated rows in bf16 (gemm_glu_staged); a down projection of
  // NVFP4 inputs rounds them from those rows (gemm_on_glu), whatever the gate|up weights are.
  if (block_mlp && glu_bf16() && prefill_rows_bf16(L, w.down.q, I)) round_rows_bf16(rv.b.act, rv.ld_act, I, R, L.st);
}

// ---- an MLP block

// moe_situ=exact on 8-bit inputs: the rows of a round, however many (Launch::round_rows: a wide round's rows are the
// 1..16-row rounds'), and of a prefill pass of FLYX_MAX_ROWS rows or fewer, as the experts' (moe_situ_exact).
static MlpWeights weights_of(const MlpBlock& f, int R, const Launch& L) {
  const bool exact = !f.body_only && (L.round_rows || R <= FLYX_MAX_ROWS) && f.act == FLYX_MOE_SWIGLU &&
                     f.w_gu.q8_inputs() && f.w_down.q8_inputs() && opts(L).moe_situ == kSituExact;
  return {f.w_gu, f.w_down, f.hidden, f.inter, f.act, f.act_limit, exact, f.lora};
}

static MlpRun block_run(const RowView& rv, const MlpBlock& f, int R, bool fused) {
  MlpRun run{rv, weights_of(f, R, rv.L), R, fused, rv.b.x, !f.body_only};
  run.block_mlp = true;
  if (!f.body_only) {
    run.norm = &f.norm;
    run.any_rows = true;
  }
  return run;
}

void mlp(const RowView& rv, const MlpBlock& f, int R, bool fused, const MlpWith& with) {
  const Launch& L = rv.L;
  const int H = f.hidden;
  float *const x = rv.b.x, *const h = rv.b.h;
  const bool post = f.post_norm.w != nullptr;
  if (f.per_layer >= 0 && (!with.pli || with.branch || with.add16 || !post))
    throw std::logic_error("cuda: an MLP's per-layer stage without the pass's per-layer inputs");
  if (with.add16 && (post || with.branch))
    throw std::logic_error("cuda: a bf16 residual's MLP with a norm after down, or beside experts");
  MlpRun run = block_run(rv, f, R, fused);
  run.input = with.input;
  // down's rows added to x; or into h (H wide: free past the gate|up GEMM) for what comes after them; or beside experts
  // straight into their branch, x read alone
  if (post || with.add16) run.y = h, run.add = false;
  else if (with.branch) run.y = with.branch, run.add = false;
  run.run();
  if (with.add16) return add_rows_bf16(x, H, h, H, H, R, L.st);
  if (!post) return;
  if (with.branch) return rmsnorm(h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, with.branch, H, R, H, L.st);
  if (f.per_layer < 0) return add_normed(x, h, H, f.post_norm, f.out_scale, R, with.next, L);
  // Gemma 4's E2B / E4B: down's normed output added, then its layer's input gated by the residual (into proj, free past
  // the down GEMM), projected into h, normed and added, the layer times its scalar
  const int P = f.per_layer_dim;
  add_normed(x, h, H, f.post_norm, nullptr, R, {}, L);
  gemm(x, H, f.w_pl_gate, P, H, rv.b.proj, rv.ld_proj, R, false, L);
  per_layer_gate(rv.b.proj, rv.ld_proj, with.pli + size_t(f.per_layer) * P, with.ld_pli, P, f.act, R, L.st);
  gemm(rv.b.proj, rv.ld_proj, f.w_pl_proj, H, P, h, H, R, false, L);
  add_normed(x, h, H, f.pl_norm, f.out_scale, R, with.next, L);
}

// The captures of an MLP's linears, by the generic ops ahead of the layer: it computes the same values again, and here
// nothing it reads is written (x alone holds a layer's input).
static void capture_mlp(const Pass& ps, const MlpBlock& f) {
  const RowView& rv = ps.v;
  const int H = f.hidden, I = f.inter;
  MlpRun run = block_run(rv, f, ps.rows, false);
  run.project();
  run.adapters_in();
  const float* const in = f.body_only ? rv.b.x : rv.b.h;
  const auto linear = [&](int proj, int col) {
    capture_gather(ps, proj, false, in, H, 0, H);
    capture_gather(ps, proj, true, rv.b.proj, rv.ld_proj, col, I);
  };
  if (!f.gateless()) linear(FLYX_PROJ_MLP_GATE, 0);
  linear(FLYX_PROJ_MLP_UP, f.gateless() ? 0 : I);
  run.activate();
  capture_last(ps, FLYX_PROJ_MLP_DOWN, run.last(rv.ld_act));
}

// What the node before left of the rows f's first GEMM reads.  (An adapter reads the norm's float32 rows: f's own norm
// runs.)
static MlpRows staged_input(const StagedX& x, const MlpBlock& f, int R, const Launch& L, bool fused) {
  if (x.i8_row) return MlpRows::i8_row;
  if (!fused || f.lora) return MlpRows::f32;
  const bool staged = f.body_only ? staged_for(x, f.w_gu, f.hidden, R, L) : x.rows && x.q8 == f.w_gu.q8_inputs();
  return staged ? MlpRows::staged : MlpRows::f32;
}

void mlp_layer(const Pass& ps, const MlpBlock& f, bool fused) {
  const RowView& rv = ps.v;
  const Launch& L = rv.L;
  const int R = ps.rows;
  if (ps.capture && ps.capture->has_block(ps.cur_block)) {
    if (ps.res) ps.res->clear_staged();  // (the captures stage rows of their own in the scratch)
    capture_mlp(ps, f);
    fused = false;
  }
  if (residual16(ps)) {  // norm from the bf16 rows, SwiGLU in the gate|up GEMM, the down GEMM added to them
    MlpRun run = block_run(rv, f, R, fused);
    run.x16 = true;
    if (!run.in_one_gemm()) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
    return;
  }
  const StagedX x_in = take_staged(ps);
  if (ps.round && f.paged_cpu_mlp && !f.lora && R >= 1 && R <= FLYX_MAX_ROWS)
    return paged::execute_dense_cpu_mlp(ps.s->m, f, rv.b.x, R, rv.b.h, L);
  const bool ends_normed = f.per_layer >= 0 ? f.pl_norm.w != nullptr : f.post_norm.w != nullptr;
  const AttnBlock* const next = ends_normed ? next_sandwich_attn(ps, f.hidden, R, L, fused) : nullptr;
  mlp(rv, f, R, fused,
      {.input = staged_input(x_in, f, R, L, fused),
       .add16 = residual16_pass(ps),
       .next = input_norm(next),
       .pli = rv.b.pli,
       .ld_pli = ps.s->m->need.per_layer});
  if (next) ps.res->normed = next;
}

}  // namespace flyx::cuda
