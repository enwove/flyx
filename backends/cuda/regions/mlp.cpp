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

bool next_sandwich_mlp_norm(const Pass& ps, int H, int R, const Launch& L, bool fused, const Norm** out_norm,
                            bool* out_q8, bool* out_hi_only) {
  if (!can_fuse_next_sandwich(ps, R, L, fused)) return false;
  const flyx_bmodel* m = ps.s->m;
  const MlpBlock* nf = std::get_if<MlpBlock>(ps.next_block);
  if (!nf) {
    const auto* nm = std::get_if<MoeBlock>(ps.next_block);
    if (!nm || nm->body_only || nm->post_conv || nm->res_query || nm->loop_rank > 0 || nm->lora || nm->mlp < 0)
      return false;
    if (paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, nm->mlp)) return false;
    nf = &block<MlpBlock>(m, nm->mlp);
    // fused_moe does not check the beside-MLP's dimensions; match fused_mlp's requirement for staged inputs.
    if (nf->hidden % 64 != 0 || nf->inter % 64 != 0) return false;
  }
  if (nf->body_only || nf->lora || nf->hidden != H || !nf->norm.w || (ps.round && nf->paged_cpu_mlp)) return false;
  const bool q8 = nf->w_gu.q8_inputs();
  // Single-CTA norm_add_rmsnorm_split serializes put_q8 across ceil(H/512) chunks on 1 SM; for large-H Q8
  // (H > kSandwichQ8), kNormCache=16 norm_add + multi-CTA k_rmsnorm_q8 [R, ceil(H/512)] runs faster across SMs, but
  // for a one-row round up to the width the GPU's table names (sandwich_q8_takes).
  if (q8 && !sandwich_q8_takes(H, ps.round ? R : 0, opts(L).round_sandwich_q8)) return false;
  if (lin_i8_row_f32_takes(nf->w_gu, H, R, L)) return false;  // its GEMM reads the norm's float32 rows
  *out_norm = &nf->norm;
  *out_q8 = q8;
  if (out_hi_only) *out_hi_only = lin_hi_only(nf->w_gu);
  return true;
}

const AttnBlock* next_sandwich_attn(const Pass& ps, int H, int R, const Launch& L, bool fused) {
  if (!can_fuse_next_sandwich(ps, R, L, fused)) return nullptr;
  const AttnBlock* na = ps.next_fused_attn;
  if (!na || na != std::get_if<AttnBlock>(ps.next_block)) return nullptr;
  if (na->body_only || na->lora || na->hidden != H || !na->norm.w) return nullptr;
  if (na->w_in.q8_inputs() && !sandwich_q8_takes(H, ps.round ? R : 0, opts(L).round_sandwich_q8)) return nullptr;
  if (lin_i8_row_f32_takes(na->w_in, H, R, L)) return nullptr;  // its GEMM reads the norm's float32 rows
  return na;
}

void relu2_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
                const Launch& L, bool fused, float* branch, bool norm_staged, Relu2Rows input) {
  const int H = f.hidden, I = f.inter;
  float* const out = branch ? branch : x;
  const bool add = !f.body_only && !branch;
  const bool up_staged = fused && !lin_i8_row_f32_takes(f.w_gu, H, R, L);
  const bool down_staged = fused && !lin_i8_row_f32_takes(f.w_down, I, R, L);
  if (f.body_only) {
    if (input == Relu2Rows::i8_row) gemm_blocks_i8_row_staged(f.w_gu.blk[0], H, proj, ld_proj, R, false, L);
    else if (input == Relu2Rows::split && up_staged) gemm_presplit(f.w_gu, I, H, proj, ld_proj, R, false, L);
    else gemm(x, H, f.w_gu, I, H, proj, ld_proj, R, false, L);
  } else if (up_staged) {
    if (!norm_staged) rmsnorm_split(x, H, f.norm.w, f.norm.offset, f.norm.eps, R, H, L, f.w_gu.q8_inputs());
    gemm_presplit(f.w_gu, I, H, proj, ld_proj, R, false, L);
  } else {
    norm_project(x, h, proj, ld_proj, R, f.norm, f.w_gu, I, H, L, fused);
  }
  // swiglu_split's 8-bit rows hold a warp's 64 values (I % 64 == 0); else swiglu and the down GEMM's own staging,
  // which give the same bits
  const bool split = f.body_only ? can_stage_lin(f.w_down, I, R, L) && I % 64 == 0
                                 : !f.w_down.q8_inputs() || I % 64 == 0;
  if (down_staged && split) {
    swiglu_split(proj, ld_proj, I, R, L, f.w_down.q8_inputs(), nullptr, {}, FLYX_MOE_RELU2, false, f.act_limit);
    gemm_presplit(f.w_down, H, I, out, H, R, add, L);
  } else {
    swiglu(proj, ld_proj, I, act, ld_act, R, L, FLYX_MOE_RELU2, false, f.act_limit);
    gemm(act, ld_act, f.w_down, H, I, out, H, R, add, L);
  }
}

void mlp_body_impl(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
                   const Launch& L, bool fused, bool add16, float* branch, const float* pli, int ld_pli,
                   bool norm_staged, const Norm* next_norm, bool next_q8, bool next_hi_only) {
  const int H = f.hidden, I = f.inter;
  const Norm& n = f.norm;
  if (f.act == FLYX_MOE_RELU2)  // its own path; a bf16 residual's pass never runs one (residual16_model: plain())
    return relu2_body(x, f, R, h, proj, ld_proj, act, ld_act, L, fused, branch, norm_staged, Relu2Rows::f32);
  if (f.body_only) {  // a hyper-connection's body (ABI 61): x mixed already, x = down(silu(gate(x)) * up(x)), no add
    gemm(x, H, f.w_gu, 2 * I, H, proj, ld_proj, R, false, L);
    swiglu(proj, ld_proj, I, act, ld_act, R, L.st);
    if (R > 16 && I % 8 == 0 && !f.w_gu.packed() && !f.w_down.packed() && prefill_rows_bf16(L, f.w_down.q, I))
      round_rows_bf16(act, ld_act, I, R, L.st);  // as the generic producer below: the rows cpu_ref rounds
    gemm(act, ld_act, f.w_down, H, I, branch ? branch : x, H, R, false, L);  // (beside latent experts: their branch)
    return;
  }
  if (f.per_layer >= 0 && (!pli || branch || add16 || !f.post_norm.w))
    throw std::logic_error("cuda: an MLP's per-layer stage without the pass's per-layer inputs");
  // Gemma's: down's output into h (H wide: free past the gate|up GEMM, which the generic path's h fed), normed and
  // added to x (norm_add), then x times its scalar; or, beside its experts, normed into branch (x read alone).  Beside
  // latent experts an MLP without a norm after down writes down's rows straight into branch.
  const bool post = f.post_norm.w != nullptr;
  if (add16 && post) throw std::logic_error("cuda: a bf16 residual's MLP with a norm after down");
  if (branch && add16) throw std::logic_error("cuda: a bf16 residual's MLP beside experts");
  float* const down_y = post ? h : (branch ? branch : x);
  const bool down_add = !post && !branch;  // down's rows added to x: no norm after them, not beside experts
  auto finish = [&] {
    if (branch) {
      if (post) rmsnorm(h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, branch, H, R, H, L.st);
    } else if (post && f.per_layer < 0) {
      if (fused && next_norm)
        norm_add_rmsnorm_split(x, H, h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale,
                               next_norm->w, next_norm->offset, next_norm->eps, R, H, L, next_q8, nullptr,
                               next_hi_only);
      else
        norm_add(x, H, h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale, R, H, L.st);
    }
    if (f.per_layer < 0) return;
    // Gemma 4's E2B / E4B: down's normed output added, then its layer's input gated by the residual (into proj, free
    // past the down GEMM), projected into h, normed and added, the layer times its scalar
    const int P = f.per_layer_dim;
    norm_add(x, H, h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, nullptr, R, H, L.st);
    gemm(x, H, f.w_pl_gate, P, H, proj, ld_proj, R, false, L);
    per_layer_gate(proj, ld_proj, pli + size_t(f.per_layer) * P, ld_pli, P, f.act, R, L.st);
    gemm(proj, ld_proj, f.w_pl_proj, H, P, h, H, R, false, L);
    if (fused && next_norm)
      norm_add_rmsnorm_split(x, H, h, H, f.pl_norm.w, f.pl_norm.offset, f.pl_norm.eps, f.out_scale, next_norm->w,
                             next_norm->offset, next_norm->eps, R, H, L, next_q8, nullptr, next_hi_only);
    else
      norm_add(x, H, h, H, f.pl_norm.w, f.pl_norm.offset, f.pl_norm.eps, f.out_scale, R, H, L.st);
  };
  // moe_situ=exact on 8-bit inputs: the rows of a round, however many (Launch::round_rows: a wide round's rows are
  // the 1..16-row rounds'), and of a prefill pass of FLYX_MAX_ROWS rows or fewer, as the experts' (moe_situ_exact).
  const bool exact_glu = (L.round_rows || R <= FLYX_MAX_ROWS) && f.act == FLYX_MOE_SWIGLU && f.w_gu.q8_inputs() &&
                         f.w_down.q8_inputs() && opts(L).moe_situ == kSituExact;
  // Where gemm takes either GEMM's float32 rows to per-row INT8 (lin_i8_row_f32_takes), the generic body below runs
  // instead, that GEMM's producer writing its per-row rows (the norm after down still the one the caller asked for:
  // finish).
  const bool gu_i8 = fused && lin_i8_row_f32_takes(f.w_gu, H, R, L);
  const bool down_i8 = fused && lin_i8_row_f32_takes(f.w_down, I, R, L);
  if (fused && !gu_i8 && !down_i8) {
    // A pass on block weights whose gate|up GEMM the tiles take: the activation in its epilogue (mlp_pass_glu), the
    // norm's 8-bit rows in proj.
    if (!norm_staged && mlp_pass_glu_takes(f.w_gu, f.w_down, H, I, proj, ld_proj, R, exact_glu, L)) {
      const Scratch normed = pass_rows_at(*L.scratch, proj, R, H);
      Launch in = L;
      in.scratch = &normed;
      rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, in, true);
      mlp_pass_glu(f.w_gu, H, I, R, f.act, in, L);
      gemm_presplit(f.w_down, H, I, down_y, H, R, !post, L);
      finish();
      return;
    }
    // The activation in the gate|up GEMM's epilogue: no float32 gate|up rows (bf16 and NVFP4 weights on both sides).
    const bool glu_epilogue = R > 16 && I % 8 == 0 && !f.w_gu.packed() && !f.w_down.packed();
    // ... whose GEMM alone then reads the norm's rows: in NVFP4, as it reads them, where it takes them so
    const bool a4 = glu_epilogue && !norm_staged && norm_a4(f.w_gu, H, R, L);
    if (!norm_staged && !a4)
      rmsnorm_split(x, H, n.w, n.offset, n.eps, R, H, L, f.w_gu.q8_inputs(), nullptr, lin_hi_only(f.w_gu));
    if (glu_epilogue) {
      Launch gu = a4 ? norm_a4_rows(x, H, n, R, H, L) : L;
      gu.glu_act = f.act;
      gemm_glu_presplit(f.w_gu, I, H, R, gu);
      gemm_on_glu(f.w_down, H, I, down_y, H, R, down_add, L);
      finish();
      return;
    }
    // A round on block weights with 8-bit inputs on both sides: the gate|up GEMM writes the activated rows too, beside
    // its own input (the bits of swiglu_split), which the down GEMM takes.
    if (R <= 16 && f.w_gu.packed() && f.w_down.q8_inputs() &&
        gemm_blocks_round_glu_takes(f.w_gu.blk.data(), int(f.w_gu.blk.size()), R, I, L)) {
      const RoundGlu glu{proj, ld_proj, I, f.act, exact_glu};
      Launch gu = L;
      gu.glu = &glu;
      gemm_presplit(f.w_gu, 2 * I, H, proj, ld_proj, R, false, gu);
      const Scratch act_q8 = glu_inputs(*L.scratch);
      Launch down = L;
      down.scratch = &act_q8;
      gemm_presplit(f.w_down, H, I, down_y, H, R, down_add, down);
      finish();
      return;
    }
    // NVFP4 weights on both sides: the GLU in the gate|up GEMM's epilogue where it takes the round (mlp_glu_down)
    mlp_glu_down(nullptr, 0, f.w_gu, f.w_down, H, I, proj, ld_proj, down_y, H, R, down_add, f.act, exact_glu, L);
    finish();
    return;
  }
  norm_project(x, h, proj, ld_proj, R, n, f.w_gu, 2 * I, H, L, gu_i8);
  // (rows ld_act != I apart reach gemm's per-row INT8 through its 32-value groups, other bits than the direct ones)
  if (down_i8 && ld_act == I && f.w_down.blk[0].rows == H && !exact_glu &&
      swiglu_row_i8(proj, ld_proj, I, R, f.act, L.scratch->q8, L.scratch->row_scale, L)) {
    gemm_blocks_i8_row_staged(f.w_down.blk[0], I, down_y, H, R, down_add, L);
    return finish();
  }
  swiglu(proj, ld_proj, I, act, ld_act, R, L.st, f.act, exact_glu);
  // The fused gate|up GEMM keeps the activated rows (act(g) u) in bf16 (gemm_glu_staged); a down projection of NVFP4
  // inputs rounds them from those rows (gemm_on_glu), whatever the gate|up weights are.
  if (R > 16 && I % 8 == 0 && !f.w_gu.packed() && !f.w_down.packed() && prefill_rows_bf16(L, f.w_down.q, I))
    round_rows_bf16(act, ld_act, I, R, L.st);
  if (add16) {  // h, H wide, is free past the gate|up GEMM
    gemm(act, ld_act, f.w_down, H, I, h, H, R, false, L);
    add_rows_bf16(x, H, h, H, H, R, L.st);
  } else {
    gemm(act, ld_act, f.w_down, H, I, down_y, H, R, down_add, L);
    finish();
  }
}

void mlp_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
              const Launch& L, bool fused, bool add16, float* branch, const float* pli, int ld_pli) {
  mlp_body_impl(x, f, R, h, proj, ld_proj, act, ld_act, L, fused, add16, branch, pli, ld_pli, false, nullptr, false);
}

void mlp_layer(const Pass& ps, const MlpBlock& f, bool fused) {
  const RowView& rv = ps.v;
  if (ps.capture && ps.capture->has_block(ps.cur_block)) {
    if (ps.res) {
      ps.res->x_staged = false;
      ps.res->x_staged_moe_q8 = false;
      ps.res->normed = nullptr;
    }
    const int H = f.hidden, I = f.inter, R = ps.rows, ldu = ps.s->m->need.lora;
    const Launch& L = rv.L;
    cudaStream_t st = L.st;
    if (f.gateless()) {
      if (f.body_only) {
        capture_gather(ps, FLYX_PROJ_MLP_UP, false, rv.b.x, H, 0, H);
        gemm(rv.b.x, H, f.w_gu, I, H, rv.b.proj, rv.ld_proj, R, false, L);
      } else {
        rmsnorm(rv.b.x, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, st);
        capture_gather(ps, FLYX_PROJ_MLP_UP, false, rv.b.h, H, 0, H);
        gemm(rv.b.h, H, f.w_gu, I, H, rv.b.proj, rv.ld_proj, R, false, L);
      }
      capture_gather(ps, FLYX_PROJ_MLP_UP, true, rv.b.proj, rv.ld_proj, 0, I);
      swiglu(rv.b.proj, rv.ld_proj, I, rv.b.act, rv.ld_act, R, L, FLYX_MOE_RELU2, false, f.act_limit);
      capture_gather(ps, FLYX_PROJ_MLP_DOWN, false, rv.b.act, rv.ld_act, 0, I);
      const bool want_down_out = ps.capture->wants_out(ps.cur_block, FLYX_PROJ_MLP_DOWN);
      if (f.body_only) {
        gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.x, H, R, false, L);
        if (want_down_out) capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.x, H, 0, H);
      } else {
        gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.x, H, R, true, L);
        if (want_down_out) {
          gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.h, H, R, false, L);
          capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.h, H, 0, H);
        }
      }
      return;
    }
    const bool exact_glu = (L.round_rows || R <= FLYX_MAX_ROWS) && f.act == FLYX_MOE_SWIGLU && f.w_gu.q8_inputs() &&
                           f.w_down.q8_inputs() && opts(L).moe_situ == kSituExact;
    const float* in_src = f.body_only ? rv.b.x : rv.b.h;
    if (f.body_only) {
      capture_gather(ps, FLYX_PROJ_MLP_GATE, false, in_src, H, 0, H);
      capture_gather(ps, FLYX_PROJ_MLP_UP, false, in_src, H, 0, H);
      gemm(rv.b.x, H, f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, L);
    } else if (f.lora.in_rank > 0) {
      const int gu[2] = {I, I};
      rmsnorm(rv.b.x, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, st);
      lora_begin(rv, f.lora.down_in(), f.lora.in_rank, rv.b.h, H, H, R, ldu, L);
      gemm(rv.b.h, H, f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, lora_base_launch(L, f.lora.in_rank, R));
      lora_in_end(rv, f.lora, 2, gu, rv.b.h, H, H, R, ldu, L);
      capture_gather(ps, FLYX_PROJ_MLP_GATE, false, rv.b.h, H, 0, H);
      capture_gather(ps, FLYX_PROJ_MLP_UP, false, rv.b.h, H, 0, H);
    } else {
      rmsnorm(rv.b.x, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, st);
      capture_gather(ps, FLYX_PROJ_MLP_GATE, false, rv.b.h, H, 0, H);
      capture_gather(ps, FLYX_PROJ_MLP_UP, false, rv.b.h, H, 0, H);
      gemm(rv.b.h, H, f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, L);
    }
    capture_gather(ps, FLYX_PROJ_MLP_GATE, true, rv.b.proj, rv.ld_proj, 0, I);
    capture_gather(ps, FLYX_PROJ_MLP_UP, true, rv.b.proj, rv.ld_proj, I, I);
    swiglu(rv.b.proj, rv.ld_proj, I, rv.b.act, rv.ld_act, R, st, f.body_only ? FLYX_MOE_SWIGLU : f.act, exact_glu);
    if (!f.lora && R > 16 && I % 8 == 0 && !f.w_gu.packed() && !f.w_down.packed() &&
        prefill_rows_bf16(L, f.w_down.q, I))
      round_rows_bf16(rv.b.act, rv.ld_act, I, R, st);
    capture_gather(ps, FLYX_PROJ_MLP_DOWN, false, rv.b.act, rv.ld_act, 0, I);

    const bool post = f.post_norm.w != nullptr;
    const bool add16 = !f.body_only && !f.lora && residual16_pass(ps);
    const bool want_down_out = ps.capture->wants_out(ps.cur_block, FLYX_PROJ_MLP_DOWN);
    if (f.body_only) {
      gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.x, H, R, false, L);
      if (want_down_out) capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.x, H, 0, H);
    } else if (post) {
      const Launch base = lora_base_launch(L, f.lora.out_rank, R);
      if (f.lora.out_rank > 0) lora_begin(rv, f.lora.down_out(), f.lora.out_rank, rv.b.act, rv.ld_act, I, R, ldu, L);
      gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.h, H, R, false, base);
      if (f.lora.out_rank > 0) lora_out_end(rv, f.lora, 2, rv.b.act, rv.ld_act, I, H, R, ldu, L, rv.b.h);
      if (want_down_out) capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.h, H, 0, H);
      if (f.per_layer < 0) {
        norm_add(rv.b.x, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale, R, H, st);
      } else {
        const int P = f.per_layer_dim;
        const int ld_pli = ps.s->m->need.per_layer;
        norm_add(rv.b.x, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, nullptr, R, H, st);
        gemm(rv.b.x, H, f.w_pl_gate, P, H, rv.b.proj, rv.ld_proj, R, false, L);
        per_layer_gate(rv.b.proj, rv.ld_proj, rv.b.pli + size_t(f.per_layer) * P, ld_pli, P, f.act, R, st);
        gemm(rv.b.proj, rv.ld_proj, f.w_pl_proj, H, P, rv.b.h, H, R, false, L);
        norm_add(rv.b.x, H, rv.b.h, H, f.pl_norm.w, f.pl_norm.offset, f.pl_norm.eps, f.out_scale, R, H, st);
      }
    } else if (add16) {
      gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.h, H, R, false, L);
      if (want_down_out) capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.h, H, 0, H);
      add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
    } else {
      const Launch base = lora_base_launch(L, f.lora.out_rank, R);
      if (f.lora.out_rank > 0) lora_begin(rv, f.lora.down_out(), f.lora.out_rank, rv.b.act, rv.ld_act, I, R, ldu, L);
      gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.x, H, R, true, base);
      if (f.lora.out_rank > 0) lora_out_end(rv, f.lora, 2, rv.b.act, rv.ld_act, I, H, R, ldu, L);
      if (want_down_out) {
        if (f.lora.out_rank > 0) lora_begin(rv, f.lora.down_out(), f.lora.out_rank, rv.b.act, rv.ld_act, I, R, ldu, L);
        gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.h, H, R, false, base);
        if (f.lora.out_rank > 0) lora_out_end(rv, f.lora, 2, rv.b.act, rv.ld_act, I, H, R, ldu, L, rv.b.h);
        capture_gather(ps, FLYX_PROJ_MLP_DOWN, true, rv.b.h, H, 0, H);
      }
    }
    return;
  }
  if (residual16(ps)) {  // norm from the bf16 rows, SwiGLU in the gate|up GEMM, the down GEMM added to them
    const int H = f.hidden, I = f.inter, R = ps.rows;
    if (!fused) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
    if (norm_a4(f.w_gu, H, R, rv.L)) {  // gate|up's GEMM alone reads the norm's rows: in NVFP4, as it reads them
      gemm_glu_presplit(f.w_gu, I, H, R, norm_a4_rows(x16_of(rv), H, f.norm, R, H, rv.L));
    } else {
      rmsnorm_split(x16_of(rv), H, f.norm.w, f.norm.offset, f.norm.eps, R, H, rv.L, f.w_gu.q8_inputs());
      gemm_glu_presplit(f.w_gu, I, H, R, rv.L);
    }
    if (!gemm_on_glu_bf16(f.w_down.q, f.w_down.s, f.w_down.rs, H, I, x16_of(rv), H, R, true, rv.L))
      throw std::logic_error("cuda: a bf16 residual's down projection is a W4A4 GEMM");
    return;
  }
  if (!f.lora) {
    if (ps.round && f.paged_cpu_mlp && ps.rows >= 1 && ps.rows <= FLYX_MAX_ROWS) {
      if (ps.res) {
        ps.res->x_staged = false;
        ps.res->x_staged_moe_q8 = false;
      }
      paged::execute_dense_cpu_mlp(ps.s->m, f, rv.b.x, ps.rows, rv.b.h, rv.L);
      return;
    }
    const bool staged = f.body_only && fused && ps.res && ps.res->x_staged &&
                        ps.res->x_staged_q8 == f.w_gu.q8_inputs() && can_stage_lin(f.w_gu, f.hidden, ps.rows, rv.L);
    const bool norm_staged =
        !f.body_only && fused && ps.res && ps.res->x_staged && ps.res->x_staged_q8 == f.w_gu.q8_inputs();
    const bool staged_i8_row = ps.res && ps.res->x_staged_i8_row;
    if (ps.res) {
      ps.res->x_staged = false;
      ps.res->x_staged_moe_q8 = false;
      ps.res->x_staged_i8_row = false;
    }
    if (f.act == FLYX_MOE_RELU2) {
      const auto input = staged_i8_row ? Relu2Rows::i8_row : staged ? Relu2Rows::split : Relu2Rows::f32;
      relu2_body(rv.b.x, f, ps.rows, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, rv.L, fused, nullptr,
                 norm_staged, input);
      return;
    }
    if (f.body_only && fused) {
      const int H = f.hidden, I = f.inter, R = ps.rows;
      if (staged && R <= 16 && f.w_gu.packed() && f.w_down.q8_inputs() &&
          gemm_blocks_round_glu_takes(f.w_gu.blk.data(), int(f.w_gu.blk.size()), R, I, rv.L)) {
        const RoundGlu glu{rv.b.proj, rv.ld_proj, I};
        Launch gu = rv.L;
        gu.glu = &glu;
        gemm_presplit(f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, gu);
        const Scratch act_q8 = glu_inputs(*rv.L.scratch);
        Launch down = rv.L;
        down.scratch = &act_q8;
        gemm_presplit(f.w_down, H, I, rv.b.x, H, R, false, down);
        return;
      }
      if (can_stage_lin(f.w_down, I, R, rv.L) && I % 64 == 0) {
        mlp_glu_down(staged ? nullptr : rv.b.x, H, f.w_gu, f.w_down, H, I, rv.b.proj, rv.ld_proj, rv.b.x, H, R, false,
                     FLYX_MOE_SWIGLU, false, rv.L);
      } else {
        if (staged) gemm_presplit(f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, rv.L);
        else gemm(rv.b.x, H, f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, rv.L);
        swiglu(rv.b.proj, rv.ld_proj, I, rv.b.act, rv.ld_act, R, rv.L.st);
        if (R > 16 && I % 8 == 0 && !f.w_gu.packed() && !f.w_down.packed() && prefill_rows_bf16(rv.L, f.w_down.q, I))
          round_rows_bf16(rv.b.act, rv.ld_act, I, R, rv.L.st);
        gemm(rv.b.act, rv.ld_act, f.w_down, H, I, rv.b.x, H, R, false, rv.L);
      }
      return;
    }
    const bool has_end_post_norm = f.per_layer >= 0 ? (f.pl_norm.w != nullptr) : (f.post_norm.w != nullptr);
    const AttnBlock* next_attn = has_end_post_norm ? next_sandwich_attn(ps, f.hidden, ps.rows, rv.L, fused) : nullptr;
    mlp_body_impl(rv.b.x, f, ps.rows, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, rv.L, fused,
                  residual16_pass(ps), nullptr, rv.b.pli, ps.s->m->need.per_layer, norm_staged,
                  next_attn ? &next_attn->norm : nullptr, next_attn && next_attn->w_in.q8_inputs(),
                  next_attn && lin_hi_only(next_attn->w_in));
    if (next_attn) ps.res->normed = next_attn;
    return;
  }
  if (ps.res) {
    ps.res->x_staged = false;
    ps.res->x_staged_moe_q8 = false;
  }
  // The block's own adapters (ABI 43): down-only blocks (in_rank == 0) may fuse RoundGlu with Out::also into rv.b.act;
  // gate/up-adapted blocks fuse LoraGlu into swiglu_split for max(rank[0], rank[1]) <= 32, or run lora_in_end + swiglu.
  const int H = f.hidden, R = ps.rows, I = f.inter, ldu = ps.s->m->need.lora;
  const Norm& n = f.norm;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  const bool fused_gu = fused && !lin_i8_row_f32_takes(f.w_gu, H, R, L);
  const bool fused_down = fused && !lin_i8_row_f32_takes(f.w_down, I, R, L);  // else down reads float32 rows
  const bool exact_glu = (L.round_rows || R <= FLYX_MAX_ROWS) && f.act == FLYX_MOE_SWIGLU && f.w_gu.q8_inputs() &&
                         f.w_down.q8_inputs() && opts(L).moe_situ == kSituExact;
  const bool post = f.post_norm.w != nullptr;
  float* const down_y = post ? rv.b.h : rv.b.x;
  float* const act_also = f.lora.out_rank > 0 ? rv.b.act : nullptr;
  if (f.lora.in_rank == 0 && fused_gu && fused_down && R <= 16 && f.w_gu.packed() && f.w_down.q8_inputs() &&
      f.act != FLYX_MOE_RELU2 && gemm_blocks_round_glu_takes(f.w_gu.blk.data(), int(f.w_gu.blk.size()), R, I, L)) {
    rmsnorm_split(rv.b.x, H, n.w, n.offset, n.eps, R, H, L, f.w_gu.q8_inputs(), nullptr, lin_hi_only(f.w_gu));
    const RoundGlu glu{rv.b.proj, rv.ld_proj, I, f.act, exact_glu, act_also};
    Launch gu_L = L;
    gu_L.glu = &glu;
    gemm_presplit(f.w_gu, 2 * I, H, rv.b.proj, rv.ld_proj, R, false, gu_L);
    const Scratch act_q8 = glu_inputs(*L.scratch);
    Launch down_L = L;
    down_L.scratch = &act_q8;
    if (f.lora.out_rank > 0) lora_begin(rv, f.lora.down_out(), f.lora.out_rank, rv.b.act, I, I, R, ldu, L);
    gemm_presplit(f.w_down, H, I, down_y, H, R, !post, lora_base_launch(down_L, f.lora.out_rank, R));
    if (f.lora.out_rank > 0) lora_out_end(rv, f.lora, 2, rv.b.act, I, I, H, R, ldu, L, down_y);
    if (post) norm_add(rv.b.x, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale, R, H, st);
    return;
  }
  const int gu[2] = {I, I};
  norm_project_adapted(rv, R, n, f.w_gu, 2 * I, H, fused, f.lora, ldu);
  // the SwiGLU rows: I apart beside staged ones, rv.ld_act apart from the generic producer
  const int lda = fused_down ? I : rv.ld_act;
  const float* act = rv.b.act;  // the SwiGLU's float32 rows (beside the staged ones), the adapters' (attn_layer)
  // LoraGlu fuses gate and/or up LoRA into SwiGLU/GeGLU:
  // - Packed (ABI 146): ALL ranks (no rank cap!) for rounds and short prefill (R <= 64), 0-ULP identical to
  //   k_lora_up_packed / k_lora_up_tile_packed + swiglu_split; larger prefills (> 64 rows) stay on tiled
  //   k_lora_up_tile_packed (64-row B^T reuse) + swiglu_split.
  // - Dense BF16: ranks <= 32 (G in {1, 2, 4}, including heterogeneous (rank, scale), one-sided adapters, and
  //   exact_glu).  Larger ranks (> 32, G = 8) stay on coalesced k_lora_up<8>; prefill restricted to G <= 1 (Gate 2).
  const int max_in_r = std::max(f.lora.rank[0], f.lora.rank[1]);
  const int want_lanes = L.opt ? L.opt->lora_lanes : 0;
  const bool glu = !L.opt || L.opt->lora_glu;
  const bool glu_ok =
      fused_down && glu && f.lora.in_rank > 0 && f.act != FLYX_MOE_RELU2 &&
      (f.lora.packed
           ? (round_adapters(R, L) || R <= 64)
           : (max_in_r <= 32 &&
              (round_adapters(R, L) ||
               (lora_lanes(f.lora.rank[0], want_lanes) <= 1 && lora_lanes(f.lora.rank[1], want_lanes) <= 1))));
  if (glu_ok) {
    lora_ready(rv, f.lora.down_in(), f.lora.in_rank, rv.b.h, H, H, R, ldu, L);
    LoraGlu lg;
    lg.u = rv.b.lora;
    lg.ldu = ldu;
    lg.gate_scale = f.lora.scale[0];
    lg.up_scale = f.lora.scale[1];
    if (f.lora.packed) {
      lg.packed = true;
      lg.gate_q4 = f.lora.b_p[0].q4;
      lg.gate_s4 = f.lora.b_p[0].s4;
      lg.gate_rank4 = f.lora.rank4[0];
      lg.gate_u_col4 = f.lora.u_off4[0];
      lg.gate_q8 = f.lora.b_p[0].q8;
      lg.gate_s8 = f.lora.b_p[0].s8;
      lg.gate_rank8 = f.lora.rank8[0];
      lg.gate_u_col8 = f.lora.in_rank4 + f.lora.u_off8[0];
      lg.up_q4 = f.lora.b_p[1].q4;
      lg.up_s4 = f.lora.b_p[1].s4;
      lg.up_rank4 = f.lora.rank4[1];
      lg.up_u_col4 = f.lora.u_off4[1];
      lg.up_q8 = f.lora.b_p[1].q8;
      lg.up_s8 = f.lora.b_p[1].s8;
      lg.up_rank8 = f.lora.rank8[1];
      lg.up_u_col8 = f.lora.in_rank4 + f.lora.u_off8[1];
    } else {
      lg.gate_b = f.lora.b[0];
      lg.gate_rank = f.lora.rank[0];
      lg.gate_u_col = f.lora.u_off[0];
      lg.up_b = f.lora.b[1];
      lg.up_rank = f.lora.rank[1];
      lg.up_u_col = f.lora.u_off[1];
    }
    swiglu_split(rv.b.proj, rv.ld_proj, I, R, L, f.w_down.q8_inputs(), act_also, lg, f.act, exact_glu);
  } else {
    if (f.lora.in_rank > 0) lora_in_end(rv, f.lora, 2, gu, rv.b.h, H, H, R, ldu, L);
    if (fused_down) swiglu_split(rv.b.proj, rv.ld_proj, I, R, L, f.w_down.q8_inputs(), act_also, {}, f.act, exact_glu);
    else swiglu(rv.b.proj, rv.ld_proj, I, rv.b.act, rv.ld_act, R, st, f.act, exact_glu);
  }
  if (f.lora.out_rank > 0) lora_begin(rv, f.lora.down_out(), f.lora.out_rank, act, lda, I, R, ldu, L);
  const Launch down_base = lora_base_launch(L, f.lora.out_rank, R);
  if (fused_down) gemm_presplit(f.w_down, H, I, down_y, H, R, !post, down_base);
  else gemm(rv.b.act, rv.ld_act, f.w_down, H, I, down_y, H, R, !post, down_base);
  if (f.lora.out_rank > 0) lora_out_end(rv, f.lora, 2, act, lda, I, H, R, ldu, L, down_y);
  if (post) norm_add(rv.b.x, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale, R, H, st);
}

}  // namespace flyx::cuda
