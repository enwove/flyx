// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What each program node runs on its block: the generic implementation of every
// region; fused=true is the override regions/plan.cpp may pick.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>

#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/runtime/offload/expert_store.h"

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/moe_pairs16.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

// Draft head top-k / argmax dispatch (1-bit rough pick on a GGML-block, NVFP4 or bf16 head, else full draft logits).
// k > the pick's kDraftCands (a wide walk's): that many candidates scored exactly, laid out in a row's room (2 k + 1
// floats of max(V, kDraftPickFloats)); a vocabulary with less room reads the full draft logits.
void draft_head_pick(const HeadBlock& head, const float* x, int nr, int k, int* idx, float* val,
                     const DraftPickScratch& sc, const Launch& L, bool exact_1row, float* prob, float* margin) {
  const int H = head.hidden, V = head.vocab;
  const bool pick = head.coarse.bits && (k <= kDraftCands || 2 * k + 1 <= std::max(V, kDraftPickFloats));
  if (pick && head.wb.data) {
    draft_pick_blocks(x, H, head.coarse, head.wb, V, H, nr, k, idx, val, sc.logits, L, exact_1row, prob, margin);
  } else if (pick && head.wn.q) {
    draft_pick_fp4(x, H, head.coarse, head.wn.q, head.wn.s, head.wn.rs, V, H, nr, k, idx, val, sc.logits, L, exact_1row,
                   prob, margin);
  } else if (pick) {
    draft_pick(x, H, head.coarse, head.w, V, H, nr, k, idx, val, sc.logits, L, exact_1row, prob, margin);
  } else {
    draft_logits(head, x, H, sc.logits, nr, L);
    if (k == 1 && !val && !prob && !margin) argmax_rows(sc.logits, V, V, idx, nr, sc.argv, sc.argi, L.st);
    else topk_rows(sc.logits, V, V, k, idx, val, nr, L.st, sc.topv, sc.topi, sc.top_rows, prob, margin);
  }
}

// Gemma 4's clustered assistant head (E2B / E4B), a row: its centroids' logits, the tokens of its top_k best clusters
// scored by its bf16 head, their best k (ids and logits; prob and margin over those candidates), in the pick's room
// as cluster_pick_room lays it out.
void cluster_head_pick(const KvSharedMtpBlock& b, const HeadBlock& head, const float* x, int k, int* idx, float* val,
                       const DraftPickScratch& sc, const Launch& L, float* prob, float* margin) {
  // supported() refuses such a head at load
  if (!head.w || head.softcap > 0.f)
    throw std::logic_error("cuda: a clustered kv-shared MTP head not in bf16, or capped");
  const int H = head.hidden, per = head.vocab / b.n_centroids, C = b.top_k * per;
  const ClusterPickRoom room = cluster_pick_room(b.n_centroids, b.top_k, per, k);
  float* cscore = sc.logits + room.cscore;
  float* cval = sc.logits + room.cval;
  float* score = sc.logits + room.score;
  int* clusters = reinterpret_cast<int*>(sc.logits + room.clusters);
  int* cand = reinterpret_cast<int*>(sc.logits + room.cand);
  int* pos = reinterpret_cast<int*>(sc.logits + room.pos);
  gemm(x, H, b.centroids, b.n_centroids, H, cscore, b.n_centroids, 1, false, L);
  topk_rows(cscore, b.n_centroids, b.n_centroids, b.top_k, clusters, cval, 1, L.st);
  cluster_candidates(clusters, b.top_k, b.token_order, per, cand, L.st);
  gather_logits(head.w, H, cand, C, x, score, L.st);
  topk_rows(score, C, C, k, pos, val, 1, L.st, sc.topv, sc.topi, sc.top_rows, prob, margin);
  map_ids(pos, cand, k, idx, L.st);
}

bool draft_head_additive_ready(const HeadBlock& head, const Lin& extra, const SignHead& extra_coarse, int K_extra) {
  return head.coarse.bits && extra_coarse.bits && (head.wb.data || head.wn.q || head.w) &&
         (extra.w || (extra.packed() && extra.blk.size() == 1 && K_extra % 128 == 0));
}

void draft_head_pick_additive_step(const HeadBlock& head, const float* x_base, const Lin& extra,
                                   const SignHead& extra_coarse, const float* extra_bias, const float* x_extra,
                                   int K_extra, float softcap, float* cand_rows, int ld, float* scratch_add, int rows,
                                   const DSparkSeqs& seqs, int pos_add, int at, int* idx_out, const Launch& L) {
  const int H = head.hidden, V = head.vocab;
  cudaStream_t st = L.st;
  gemm_sign_rough_add(x_extra, K_extra, extra_coarse, extra_bias, V, K_extra, cand_rows, ld, rows, L);
  for (int r0 = 0, take = draft_select_rows(L, V, rows); r0 < rows; r0 += take)
    draft_select_cands(cand_rows + size_t(r0) * ld, ld, V, std::min(take, rows - r0), L);
  int* cand_i = reinterpret_cast<int*>(cand_rows);
  if (head.wb.data) {
    dots_blocks(head.wb, H, cand_i, cand_i + 2 * kDraftCandCap, cand_rows + kDraftCandCap, size_t(ld), kDraftCandCap,
                x_base, H, rows, st, &L);
  } else if (head.wn.q) {
    dots_fp4(head.wn.q, head.wn.s, head.wn.rs, H, cand_i, cand_i + 2 * kDraftCandCap, cand_rows + kDraftCandCap,
             size_t(ld), kDraftCandCap, x_base, H, rows, st, &L);
  } else {
    draft_score_bf16(x_base, H, head.w, nullptr, H, rows, cand_rows, ld, false, 0.f, st, kDraftCandCap, &L);
  }
  if (extra.w) {
    draft_score_bf16(x_extra, K_extra, extra.w, extra_bias, K_extra, rows, cand_rows, ld, true, softcap, st,
                     kDraftCandCap, &L);
  } else {
    // (dots_blocks reads its indices and writes its dots at one stride: a launch a row into scratch_add's rows.)
    for (int r = 0; r < rows; ++r) {
      const int* ci = cand_i + size_t(r) * ld;
      dots_blocks(extra.blk[0], K_extra, ci, ci + 2 * kDraftCandCap, scratch_add + size_t(r) * kDraftCandCap, 0,
                  kDraftCandCap, x_extra + size_t(r) * K_extra, K_extra, 1, st, &L);
    }
    draft_combine_cands(scratch_add, kDraftCandCap, extra_bias, softcap, rows, cand_rows, ld, st, &L);
  }
  draft_pick_topk_seqs(cand_rows, ld, rows, seqs, pos_add, at, idx_out, st);
}

namespace {
// Whether a fused norm of R rows of H whose staged rows only W4A4 GEMMs on w read writes them in NVFP4 alone (option
// norm_a4: rmsnorm_nvfp4 into the scratch's planes, then Launch::a4_k): a prompt pass's rows (more than 16, not a wide
// round's) on NVFP4 weights that would round rmsnorm_split's float32 rows into those planes themselves
// (prefill_rows_bf16), H within the kernel's registers.  The same bytes in the planes; no float32 rows written or read.
// Each caller passes the one GEMM that reads the norm's rows (no sibling projection, adapter or tap reads them), and
// prefill_rows_bf16 is that GEMM's own choice for K = H (NVFP4 inputs by K: backend.cpp nvfp4_inputs, gemm_prefill.cu
// w4a4), so a weight of bf16 inputs, or of a K the W4A4 kernels do not take, still gets rmsnorm_split's rows.
bool norm_a4(const Lin& w, int H, int R, const Launch& L) {
  return R > 16 && !L.round_rows && opts(L).norm_a4 && !w.packed() && w.q && prefill_rows_bf16(L, w.q, H) &&
         rmsnorm_nvfp4_takes(H);
}
// The norm of R rows of x (float32 or a prompt pass's bf16 residual) into the scratch's NVFP4 planes, and the launch
// the W4A4 GEMMs that read them take (Launch::a4_k).
template <class TIn>
Launch norm_a4_rows(const TIn* x, int ldx, const Norm& n, int R, int H, const Launch& L) {
  const Scratch& sc = *L.scratch;
  if (size_t(R) * size_t(H) > sc.abuf_cap)  // the planes hold what af32 does (scratch_carve)
    throw std::logic_error("cuda: a fused norm's rows in NVFP4 past the scratch");
  rmsnorm_nvfp4(x, ldx, n.w, n.offset, n.eps, R, H, sc.q4, sc.q4_scale, sc.q4_inv, nullptr, L.st);
  Launch a4 = L;
  a4.a4_k = H;
  return a4;
}

// Whether Lin `w` takes the direct float32 -> per-row INT8 prefill GEMM in gemm_blocks
// (gemm_blocks_i8_row_f32_takes).  A fused producer stages no 8-bit rows for such a GEMM, where they would reach it
// quantized twice (gemm_presplit's per-row repack): it writes per-row INT8 itself (rmsnorm_row_i8, swiglu_row_i8), or
// the float32 rows fusion=0's producer writes, and runs gemm (Gate 2).
bool lin_i8_row_f32_takes(const Lin& w, int K, int R, const Launch& L) {
  return w.packed() && w.blk.size() == 1 && gemm_blocks_i8_row_f32_takes(w.blk[0], K, R, L);
}
}  // namespace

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

// Next block after an attention post_norm: a non-body, non-adapted MLP (or Gemma 4's MoE whose parallel MLP runs
// first on rv.b.x), compatible with norm_add_rmsnorm_split -> ps.res->x_staged.
bool next_sandwich_mlp_norm(const Pass& ps, int H, int R, const Launch& L, bool fused, const Norm** out_norm,
                            bool* out_q8, bool* out_hi_only = nullptr) {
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

// Next block after an MLP or Gemma 4 MoE post_norm: a non-body, non-adapted fused AttnBlock, compatible with
// norm_add_rmsnorm_split -> ps.res->normed.
const AttnBlock* next_sandwich_attn(const Pass& ps, int H, int R, const Launch& L, bool fused) {
  if (!can_fuse_next_sandwich(ps, R, L, fused)) return nullptr;
  const AttnBlock* na = ps.next_fused_attn;
  if (!na || na != std::get_if<AttnBlock>(ps.next_block)) return nullptr;
  if (na->body_only || na->lora || na->hidden != H || !na->norm.w) return nullptr;
  if (na->w_in.q8_inputs() && !sandwich_q8_takes(H, ps.round ? R : 0, opts(L).round_sandwich_q8)) return nullptr;
  if (lin_i8_row_f32_takes(na->w_in, H, R, L)) return nullptr;  // its GEMM reads the norm's float32 rows
  return na;
}

enum class Relu2Rows { f32, split, i8_row };

// A squared-ReLU MLP (gateless: w_gu holds up alone): x += down(relu2(up(norm(x)))); a body's
// x = down(relu2(up(x))), written, not added; beside experts down's rows into branch (x read alone, a body's too), not
// added.  Fused: the norm's rows staged for the up GEMM (norm_staged: by the block before; a body's x: the MIX
// or READ before), swiglu_split's RELU2 rows for the down GEMM (a body's where can_stage_lin takes them, as its
// SwiGLU's), the bits of the unfused calls.  A GEMM that gemm takes from float32 rows to per-row INT8
// (lin_i8_row_f32_takes) gets them fused too: rows staged in 8 bits would reach it quantized otherwise.  Never the
// GLU epilogue or the round GLU (SwiGLU's), nothing after down (open's rules).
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
                   bool norm_staged, const Norm* next_norm, bool next_q8, bool next_hi_only = false) {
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
}  // namespace

void mlp_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
              const Launch& L, bool fused, bool add16, float* branch, const float* pli, int ld_pli) {
  mlp_body_impl(x, f, R, h, proj, ld_proj, act, ld_act, L, fused, add16, branch, pli, ld_pli, false, nullptr, false);
}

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

static bool lin_present(const Lin& w) { return w.w != nullptr || w.q != nullptr || w.packed(); }

// A fused prefill pass's x left staged in 8 bits by the HC MIX right before this block (hc_layer's pass_up with
// next_reads_pass_q8): L.scratch's q8 [rows][hidden] and q8_scale [rows][hidden / 32] hold what blocks_stage(x, ...,
// true) would write there (k_stage_q8's bits), so the block's first GEMM on x, of 8-bit inputs, reads them as they are
// (gemm_presplit, or the staged q8_0 kernels) instead of staging x again.  (x_staged with x_staged_q8 on more than
// FLYX_MAX_ROWS rows: rounds and the skinny producers stage only up to FLYX_MAX_ROWS, can_stage_lin.)
static bool x_staged_pass_q8(const Pass& ps, bool fused, const Launch& L) {
  return fused && ps.res && ps.res->x_staged && ps.res->x_staged_q8 && !ps.round && ps.rows > FLYX_MAX_ROWS &&
         !L.round_rows;
}

// Whether a GDN block's in-projection, in a prefill pass of R rows, writes its rows in bf16 from a Q8_0 pass
// (gemm_blocks_staged_q8_0_bf16; gdn_layer's q8_in16, which also asks for no round and no bf16 residual): one update a
// token with the gated delta net's norm (a gated delta product's rows stay float32), no adapters, one Q8_0 run.
static bool gdn_q8_in16_takes(const GdnBlock& g, int H, int R, const Launch& L) {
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

void head_norm(const HeadBlock& h, const RowView& v, int r0, int n, float* dst, bool x16) {
  const int H = h.hidden;
  // A head with no norm of its own (a companion MTP file's, models/qwen4exp) reads the rows as they are.
  if (!h.norm.w && x16) tap_copy(x16_of(v) + size_t(r0) * H, H, dst, H, 0, n, v.L.st);
  else if (!h.norm.w) CK(cudaMemcpyAsync(dst, v.b.x + size_t(r0) * H, size_t(n) * H * sizeof(float), cudaMemcpyDeviceToDevice, v.L.st));
  else if (x16) rmsnorm(x16_of(v) + size_t(r0) * H, H, h.norm.w, h.norm.offset, h.norm.eps, dst, H, n, H, v.L.st);
  else rmsnorm(v.b.x + size_t(r0) * H, H, h.norm.w, h.norm.offset, h.norm.eps, dst, H, n, H, v.L.st);
}

// The logits of n rows staged for the head's packed blocks (screen: those the request can choose,
// head_screen_logits).
static void blocks_head(const HeadBlock& h, const RowView& v, int n, const HeadScreen* screen) {
  if (screen) head_screen_logits(h.wb, h.hidden, h.vocab, n, v.logits, h.vocab, *screen, v.L);
  else gemm_blocks_staged(h.wb, h.hidden, v.logits, h.vocab, n, false, v.L);
}

void head_gemm(const HeadBlock& h, const RowView& v, int n, const float* in, const HeadScreen* screen) {
  const int H = h.hidden, V = h.vocab;
  const float* x = in ? in : v.b.h;
  if (screen && (!h.screen || h.lora)) throw std::logic_error("cuda: a head screen on a head that has none");
  if (h.wb.data) {
    blocks_stage(x, H, H, n, v.L, h.wb.q8);
    blocks_head(h, v, n, screen);
  } else if (h.wn.q) {  // the file's NVFP4 planes: a round's rows each the 1..16-row bits (gemm, linear.cpp)
    gemm(x, H, h.wn, V, H, v.logits, V, n, false, v.L);
  } else {
    gemm(x, H, h.w, V, H, v.logits, V, n, false, v.L);
  }
  if (h.lora.out_rank > 0) {  // its adapter (ABI 92 / ABI 146 packed): logits += b (scale a x) before the softcap
    const int r = h.lora.out_rank;
    const int ldu = (r + 3) / 4 * 4;
    lora_down_round(x, H, h.lora.down_out(), r, H, v.b.lora, ldu, n, v.L.st);
    LoraUp up;
    up.n[0] = V;
    up.rank[0] = r;
    up.scale[0] = h.lora.scale[0];
    up.linears = 1;
    if (h.lora.packed) {
      up.packed = true;
      up.b_cols[0] = h.lora_vocab > 0 ? h.lora_vocab : V;
      up.q4[0] = h.lora.b_p[0].q4;
      up.s4[0] = h.lora.b_p[0].s4;
      up.rank4[0] = h.lora.rank4[0];
      up.u_col4[0] = 0;
      up.q8[0] = h.lora.b_p[0].q8;
      up.s8[0] = h.lora.b_p[0].s8;
      up.rank8[0] = h.lora.rank8[0];
      up.u_col8[0] = h.lora.rank4[0];
    } else {
      up.b[0] = h.lora.b[0];
    }
    lora_up(v.b.lora, ldu, up, v.logits, V, n, v.L);
  }
}

void head_logits(const HeadBlock& h, const RowView& v, int r0, int n, bool x16, bool fused, const HeadScreen* screen) {
  if (!h.norm.w && !x16) {
    head_gemm(h, v, n, v.b.x + size_t(r0) * h.hidden, screen);
    return;
  }
  if (fused && h.norm.w && !x16 && !h.lora && h.wb.data && h.wb.q8 &&
      n <= FLYX_MAX_ROWS && h.hidden % 32 == 0 && v.L.scratch &&
      size_t(n) * size_t(h.hidden) <= v.L.scratch->q8_round_cap) {
    rmsnorm_split(v.b.x + size_t(r0) * h.hidden, h.hidden, h.norm.w, h.norm.offset, h.norm.eps, n, h.hidden, v.L, true);
    blocks_head(h, v, n, screen);
    return;
  }
  head_norm(h, v, r0, n, v.b.h, x16);
  head_gemm(h, v, n, nullptr, screen);
}

// B rows of tokens (tok) embedded from E's table, then through its norm where it has one and the caller takes it
// (raw: a DFlash of a target with a normed embedding reads the table's rows alone): out (tmp: scratch).  The rows
// of a block drafter, and every row of a round of several sequences (regions/batch.cpp: run_batch).
void embed_block_rows(const EmbedBlock& E, const int* tok, float* tmp, float* out, int H, int B, cudaStream_t st,
                      bool raw) {
  if (E.has_norm && !raw) {
    embed_tokens(E, tok, tmp, B, st);
    rmsnorm(tmp, H, E.norm.w, E.norm.offset, E.norm.eps, out, H, B, H, st);
  } else {
    embed_tokens(E, tok, out, B, st);  // packed tables stay in host memory
  }
}

namespace {

struct NextDFlashNorm {
  const Norm* norm = nullptr;
  int from = 0;
  int rows = 0;
  float* y = nullptr;
  bool stage = false;
  bool q8 = false;
  const Launch* stage_L = nullptr;  // null -> L
  bool hi_only = false;
};

// One layer of a block drafter (DFlash2's, DSpine's) over the block's B rows in its dx: attention to its context
// and the block (both ways; causal: each row its own and those before it) and the MLP, the token-conditioned
// convolutions around both where the block has them.
void block_layer(flyx_seq* s, const DFlashBlock& b, const DFlashLayer& l, const KvRef& kvr, int B, bool causal,
                 const Launch& L, bool fused, bool norm_ready = false, const NextDFlashNorm* next_norm = nullptr,
                 cudaEvent_t context_join = nullptr) {
  auto& df = s->drafter.block.dflash;
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter;
  const int Tp = b.conv_taps, TG = b.conv() ? Tp * (H / b.conv_group) : 0, nqkv = (nh + 2 * nkv) * hd;
  cudaStream_t st = L.st;
  // Token-conditioned convolutions around attention and MLP where the block has them; plain layers add straight back.
  const bool conv = b.conv();
  if (!conv && fused && can_stage_lin(l.w_qkv, H, B, L)) {
    norm_project(df.dx, df.dh, df.dproj, df.ld_dproj, B, l.norm, l.w_qkv, nqkv, H, L, true);
  } else if (conv) {
    if (fused && can_stage_lin(l.attn_proj, H, B, L)) {
      if (!norm_ready)
        rmsnorm_split(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, B, H, L, l.attn_proj.q8_inputs(), df.dh,
                      lin_hi_only(l.attn_proj));
      gemm_presplit(l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, B, false, L);
    } else {
      if (!norm_ready) rmsnorm(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, df.dh, H, B, H, st);
      gemm(df.dh, H, l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, B, false, L);
    }
    if (fused && can_stage_lin(l.w_qkv, H, B, L)) {
      grouped_conv_split(df.dh, H, df.ddelta, 2 * TG, l.attn_base, H, Tp, b.conv_group, B, L, l.w_qkv.q8_inputs(),
                         lin_hi_only(l.w_qkv));
      gemm_presplit(l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, B, false, L);
    } else {
      grouped_conv(df.dh, H, df.ddelta, 2 * TG, l.attn_base, H, Tp, b.conv_group, df.dhc, H, B, false, st);
      gemm(df.dhc, H, l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, B, false, L);
    }
  } else {
    rmsnorm(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, df.dh, H, B, H, st);
    gemm(df.dh, H, l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, B, false, L);
  }
  attn_prep(df.dproj, df.ld_dproj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w, l.q_norm.offset,
            l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, df.dq, kvr, st, 0, nullptr, 0,
            MRoPE{}, nullptr, nullptr, 0.f, nullptr, &L);
  if (context_join) CK(cudaStreamWaitEvent(st, context_join, 0));  // the context's K and V (kept_context_rows)
  const bool split_o_q8 = fused && l.w_o.q8_inputs() && hd % 32 == 0 && can_stage_lin(l.w_o, nh * hd, B, L);
  const bool split_o = (fused && !l.w_o.q8_inputs() && (nh * hd) % 64 == 0) || split_o_q8;
  attention(df.dq, kvr, nh, nkv, hd, B, causal, causal ? 0 : B, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0,
            split_o ? nullptr : df.dact, df.ld_dact, s->own.part, kRoundSplits, L, 0, b.window, nullptr,
            nullptr, FlashForms{}, split_o_q8);
  float* const o_out = conv ? df.dtmp : df.dx;  // without convolutions the projection adds into the residual
  if (split_o) gemm_presplit(l.w_o, H, nh * hd, o_out, H, B, !conv, L);
  else gemm(df.dact, df.ld_dact, l.w_o, H, nh * hd, o_out, H, B, !conv, L);
  if (conv) {
    if (fused) {
      const bool stage_mlp_proj = can_stage_lin(l.mlp_proj, H, B, L);
      grouped_conv_add_rmsnorm(df.dtmp, H, df.ddelta + TG, 2 * TG, l.attn_base + size_t(Tp) * H, H, Tp, b.conv_group,
                               df.dx, H, B, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, 0, B, df.dh, H, L,
                               stage_mlp_proj, l.mlp_proj.q8_inputs(), lin_hi_only(l.mlp_proj));
      if (stage_mlp_proj) gemm_presplit(l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, B, false, L);
      else gemm(df.dh, H, l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, B, false, L);
    } else {
      grouped_conv(df.dtmp, H, df.ddelta + TG, 2 * TG, l.attn_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx, H, B,
                   true, st);
      rmsnorm(df.dx, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, df.dh, H, B, H, st);
      gemm(df.dh, H, l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, B, false, L);
    }
  }
  // The gate|up GEMM's input: the producer's rows staged in the scratch (null), else these; or its rows in dproj already
  // (gu_done: norm_project's past the 16 rows mlp_glu_down fuses, whose norm may write them in NVFP4, norm_a4).
  const float* gu_x = nullptr;
  bool gu_done = false;
  if (conv) {
    if (fused && can_stage_lin(l.w_gu, H, B, L)) {
      grouped_conv_split(df.dh, H, df.ddelta, 2 * TG, l.mlp_base, H, Tp, b.conv_group, B, L, l.w_gu.q8_inputs(),
                         lin_hi_only(l.w_gu));
    } else {
      grouped_conv(df.dh, H, df.ddelta, 2 * TG, l.mlp_base, H, Tp, b.conv_group, df.dhc, H, B, false, st);
      gu_x = df.dhc;
    }
  } else if (fused && can_stage_lin(l.w_gu, H, B, L) && B > 16) {
    norm_project(df.dx, df.dh, df.dproj, df.ld_dproj, B, l.post_norm, l.w_gu, 2 * I, H, L, true);
    gu_done = true;
  } else if (fused && can_stage_lin(l.w_gu, H, B, L)) {  // norm_project's rows of 16 or fewer: rmsnorm_split's
    rmsnorm_split(df.dx, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, B, H, L, l.w_gu.q8_inputs(), nullptr,
                  lin_hi_only(l.w_gu));
  } else {
    rmsnorm(df.dx, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, df.dh, H, B, H, st);
    gu_x = df.dh;
  }
  if (gu_done) {
    swiglu_split(df.dproj, df.ld_dproj, I, B, L, l.w_down.q8_inputs());
    gemm_presplit(l.w_down, H, I, o_out, H, B, !conv, L);
  } else if (fused) {
    mlp_glu_down(gu_x, H, l.w_gu, l.w_down, H, I, df.dproj, df.ld_dproj, o_out, H, B, !conv, FLYX_MOE_SWIGLU, false,
                 L);
  } else {
    gemm(gu_x, H, l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, B, false, L);
    swiglu(df.dproj, df.ld_dproj, I, df.dact, df.ld_dact, B, st);
    gemm(df.dact, df.ld_dact, l.w_down, H, I, o_out, H, B, !conv, L);
  }
  if (conv) {
    if (fused && next_norm && next_norm->norm) {
      const Launch& norm_L = next_norm->stage_L ? *next_norm->stage_L : L;
      grouped_conv_add_rmsnorm(df.dtmp, H, df.ddelta + TG, 2 * TG, l.mlp_base + size_t(Tp) * H, H, Tp, b.conv_group,
                               df.dx, H, B, next_norm->norm->w, next_norm->norm->offset, next_norm->norm->eps,
                               next_norm->from, next_norm->rows, next_norm->y, H, norm_L, next_norm->stage,
                               next_norm->q8, next_norm->hi_only);
    } else {
      grouped_conv(df.dtmp, H, df.ddelta + TG, 2 * TG, l.mlp_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx, H, B,
                   true, st);
    }
  }
}

}  // namespace

// DSpine (backend_abi.h flyx_dspine_block, ops/dspine/ref.h): the rows the round's drafts need (no row reads a row
// after it: a block of fewer rows drafts the same first drafts), each layer a Qwen3 layer attending causally (within
// the window) then the bridge's write; the head's candidates for the rows after the anchor; and the walk, which redoes
// the last write with the drafted token's code: every sender's message at once (the anchor's and every candidate's but
// the last row's), its scores against the next row's candidates, the chain through the picks.
void dspine_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool fused) {
  auto& df = s->drafter.block.dflash;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const KvBuf& kv = s->kv[size_t(b.kv)];
  const DSpineBridge& br = b.dspine;
  auto& d = s->drafter.block.dspine;
  const int B = std::min(b.block, width + 1), nr = B - 1;
  const int H = b.hidden, C = br.code, R = br.rank, K = b.sel_topk, senders = 1 + (nr - 1) * K;
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, b.mask_token, s->dtok, B, st);
  embed_block_rows(E, s->dtok, df.dh, df.dx, H, B, st);
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DFlashLayer>(m, b.first_layer + j);
    block_layer(s, b, l, kv.draft_ref(j), B, b.causal, L, fused);  // causal within the block
    // The bridge's write; the last one's rows before it, their rms and gate projections are what the walk redoes.
    const bool last = j == b.layers() - 1;
    dspine_normalize(df.dx, H, br.eps, B, df.dh, d.rms, st);
    gemm(df.dh, H, l.read, C, H, d.codes, C, B, false, L);
    dspine_codes(d.codes, C, br.codebook, s->P, br.eps, B, st);
    gemm(d.codes, C, br.packed, 3 * R, C, d.gates, 3 * R, B, false, L);
    dspine_message(d.gates, R, br.gate_bias, B, d.msg, last ? d.g : nullptr, st);
    gemm(d.msg, R, l.write, H, R, df.dtmp, H, B, false, L);
    dspine_apply(df.dx, df.dtmp, d.rms, H, B, last ? d.before : nullptr, st);
  }
  rmsnorm(df.dx + H, H, b.norm.w, b.norm.offset, b.norm.eps, df.dh, H, nr, H, st);
  draft_head_pick(head, df.dh, nr, K, s->cand, s->unary, s, L, s->draft_prob, s->draft_margin);
  // The walk's GEMMs, up to (block - 1) topk rows: a round's kernel, every 64 rows at once in one launch, each row's
  // inputs as three bf16 parts (float32's precision: the scores' differences are a message's against another's; bf16
  // inputs moved them by 5e-4 of a score, more than a near tie).
  Launch walk = L;
  walk.round_rows = true;
  if (head.wb.data) embed_blocks(s->cand, head.wb, H, d.heads, nr * K, st);  // a packed head's rows as float32
  else if (head.wn.q) embed_fp4(s->cand, head.wn.q, head.wn.s, head.wn.rs, H, d.heads, nr * K, st);  // an NVFP4 head's
  dspine_heads(s->cand, head.wb.data || head.wn.q ? nullptr : head.w, b.norm.w, d.before, H, K, nr * K, d.heads,
               d.base, st);
  gemm(d.heads, H, br.write_t, R, H, d.tg, R, nr * K, false, walk);
  dspine_senders(s->P, s->cand, br.codebook, C, senders, d.codes, st);
  gemm(d.codes, C, br.pv, 2 * R, C, d.gates, 2 * R, senders, false, walk);
  dspine_scores(d.g, d.gates, br.gate_bias, d.tg, d.base, d.rms, R, K, senders, d.pick, st);
  dspine_walk(s->P, s->cand, d.pick, K, std::min(width, nr), s->oracle, s->drafts, st);
}

void draft_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool tree, bool fused) {
  if (b.dspine) {
    if (tree) throw std::logic_error("cuda: DSpine drafts chains, not trees");  // lower refuses its tree rounds
    // The block joins no step beside it: kept_context_rows runs a DSpine round's ahead.
    if (s->kept_beside) throw std::logic_error("cuda: a DSpine round's context step runs ahead of its block");
    return dspine_block(s, b, width, L, fused);
  }
  // The round's context step where it runs beside the drafting (kept_context_rows): joined ahead of the first
  // attention, the first kernel that reads its K and V.
  const cudaEvent_t context_join = s->kept_beside ? L.side->join : nullptr;
  s->kept_beside = false;
  auto& df = s->drafter.block.dflash;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const KvBuf& kv = s->kv[size_t(b.kv)];
  // A chain wider than the block drafts from a wider block: width + 1 mask rows in one pass (basalt's wide block;
  // the drafter attends within its block both ways, or causally, at any count); from the anchor's row (draft_from 0)
  // every row drafts, so width rows.  Trees keep the block they were made for.
  const int off = b.draft_from;
  const int B = tree ? b.block : std::min(FLYX_MAX_ROWS, std::max(b.block, width + off));
  const int nr = std::min(width, B - off);
  const int H = b.hidden;
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, b.mask_token, s->dtok, B, st);
  embed_block_rows(E, s->dtok, df.dh, df.dx, H, B, st, b.embed_raw);
  // Selector hidden projection (when present and not unit_hid):
  // - Q8_0 on L.side->st with glu_inputs(side_scratch) overlaps draft_head_pick with disjoint scratch (q8_glu +
  //   side_parts/side_count vs draft_head_pick's planes + q8).
  // - BF16/NVFP4 on L.side->st with planes_scratch(side_scratch, df.dproj) overlaps draft_head_pick with disjoint
  //   planes (df.dproj is dead after the final layer's w_down and never touched by draft_head_pick; side_scratch
  //   clears fp4_parts so NVFP4 TMA runs whole tiles with bit-identical results; neither uses side_parts/side_count).
  // - Otherwise when stageable, stage alongside b.norm and run gemm_presplit before draft_head_pick.
  const bool has_sel_hid = b.selector() && !b.unit_hid;
  const bool sel_side_base = fused && has_sel_hid && L.side && L.side->st && opts(L).side_stream && L.scratch &&
                             can_stage_lin(b.sel_hid, H, nr, L);
  const bool sel_side_q8 = sel_side_base && b.sel_hid.q8_inputs() && b.sel_rank <= kSideColumns &&
                           L.scratch->q8_glu && L.scratch->side_parts;
  const bool sel_side_planes = sel_side_base && !b.sel_hid.packed() && df.dproj &&
                               (reinterpret_cast<uintptr_t>(df.dproj) & 15u) == 0 &&
                               size_t(B) * size_t(df.ld_dproj) * sizeof(float) >=
                                   size_t(3) * size_t(nr) * size_t(H) * sizeof(bf16);
  const bool sel_side = sel_side_q8 || sel_side_planes;
  const bool sel_presplit = fused && has_sel_hid && !sel_side && can_stage_lin(b.sel_hid, H, nr, L);
  const Scratch sel_side_scr =
      sel_side_q8       ? glu_inputs(side_scratch(*L.scratch))
      : sel_side_planes ? planes_scratch(side_scratch(*L.scratch), reinterpret_cast<bf16*>(df.dproj), nr, H)
                        : Scratch{};
  Launch L_sel_stage = L;
  if (sel_side) L_sel_stage.scratch = &sel_side_scr;
  const bool conv_fuse = b.conv() && fused;
  bool final_norm_done = false;
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DFlashLayer>(m, b.first_layer + j);
    NextDFlashNorm next{};
    const NextDFlashNorm* next_ptr = nullptr;
    if (conv_fuse) {
      if (j + 1 < b.layers()) {
        const auto& nl = block<DFlashLayer>(m, b.first_layer + j + 1);
        next = {&nl.norm, 0, B, df.dh, can_stage_lin(nl.attn_proj, H, B, L), nl.attn_proj.q8_inputs(), nullptr,
                lin_hi_only(nl.attn_proj)};
        next_ptr = &next;
      } else {
        next = {&b.norm, off, nr, df.dh, sel_side || sel_presplit,
                (sel_side || sel_presplit) && b.sel_hid.q8_inputs(), sel_side ? &L_sel_stage : nullptr,
                (sel_side || sel_presplit) && lin_hi_only(b.sel_hid)};
        next_ptr = &next;
        final_norm_done = true;
      }
    }
    block_layer(s, b, l, kv.draft_ref(j), B, b.causal, L, fused, conv_fuse && j > 0, next_ptr,
                j == 0 ? context_join : nullptr);
  }
  // Rows draft_from.. predict tokens (width of them): unary top-k from the target head, then the
  // selector walk (or tree).  The block's layers above run all B rows, the head only the rows whose drafts are
  // used.
  if (!final_norm_done) {
    if (sel_side) {
      rmsnorm_split(df.dx + size_t(off) * H, H, b.norm.w, b.norm.offset, b.norm.eps, nr, H, L_sel_stage,
                    b.sel_hid.q8_inputs(), df.dh, lin_hi_only(b.sel_hid));
    } else if (sel_presplit) {
      rmsnorm_split(df.dx + size_t(off) * H, H, b.norm.w, b.norm.offset, b.norm.eps, nr, H, L,
                    b.sel_hid.q8_inputs(), df.dh, lin_hi_only(b.sel_hid));
    } else {
      rmsnorm(df.dx + size_t(off) * H, H, b.norm.w, b.norm.offset, b.norm.eps, df.dh, H, nr, H, st);
    }
  }
  if (sel_presplit) gemm_presplit(b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
  if (sel_side) {
    Launch on = L_sel_stage;
    on.st = L.side->st;
    on.side = nullptr;
    CK(cudaEventRecord(L.side->fork, st));
    CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
    gemm_presplit(b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, on);
    CK(cudaEventRecord(L.side->join, on.st));
  }
  // The selector's walk and tree write each draft's confidence (a tree's: its edge probability); the head's own pick
  // writes it where no selector follows.
  const bool sel_prob = tree || b.selector();
  draft_head_pick(head, df.dh, nr, b.sel_topk, s->cand, s->unary, s, L, sel_prob ? nullptr : s->draft_prob,
                  sel_prob ? nullptr : s->draft_margin);
  if (sel_side) CK(cudaStreamWaitEvent(st, L.side->join, 0));
  // no sel_hid: the selector's score with a unit gate; no selector (rank 0): the head's logits alone
  const float* hid = b.unit_hid ? b.unit_hid : s->hid;
  if (has_sel_hid && !sel_side && !sel_presplit)
    gemm(df.dh, H, b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
  if (tree)
    selector_tree(s->P, s->cand, s->unary, b.sel_topk, hid, b.sel_rank, b.sel_pred, b.sel_succ, width, nr,
                  s->oracle, s->drafts, s->tree, st, b.softcap, b.softcap_mode, s->G, s->tree_cal_dev, s->draft_prob,
                  s->draft_margin, s->walk_table(b));
  else
    selector_walk(s->P, s->cand, s->unary, b.sel_topk, hid, b.sel_rank, b.sel_pred, b.sel_succ, width, s->oracle,
                  s->drafts, st, b.softcap, b.softcap_mode, s->G, sel_prob ? s->draft_prob : nullptr,
                  sel_prob ? s->draft_margin : nullptr, s->walk_table(b));
}

namespace {
// An attention block's indexer as indexed_attention.cu's launchers take it: QSA's, or DSA's with its key
// LayerNorm, key bits and head weights' scale 1 / sqrt(dim heads).  With the rows' index_proj and proj (null: none, for
// compact_index), a DSA row's head weights are index_proj's columns after the queries (dsa_inputs) and its key proj's
// last (index_k's rows of w_in).
SparseIndex sparse_index(const AttnBlock& a, const int32_t* pos_3d, const float* index_proj = nullptr,
                         const float* proj = nullptr, int ld_proj = 0) {
  SparseIndex ix{a.index_dim,
                 a.index_heads,
                 a.group,
                 a.budget / a.group,
                 a.rot,
                 a.theta,
                 a.mrope(pos_3d),
                 a.index_q_norm.w,
                 a.index_k_norm.w,
                 a.index_q_norm.eps,
                 a.index_q_norm.offset};
  if (a.index_mode != FLYX_INDEX_DSA) return ix;
  ix.mode = FLYX_INDEX_DSA;
  ix.kn = a.ik_norm.w;
  ix.kb = a.ik_norm.b;
  ix.k_eps = a.ik_norm.eps;
  ix.key_bits = a.key_bits;
  ix.w_scale = float(1.0 / std::sqrt(double(a.index_dim) * double(a.index_heads)));
  if (index_proj) {
    ix.w = index_proj + size_t(a.index_heads) * a.index_dim;
    ix.ldw = (a.index_heads + 1) * a.index_dim;
    ix.key = proj + (a.n_in() - a.dsa_key);
    ix.ldk = ld_proj;
  }
  return ix;
}

// A DSA indexer's inputs (backend_abi.h) for R rows from the block's normed input x_n (a body's x; else x's
// norm, here in float32 into h, a prefill pass's qbuf, free until attn_prep): its query heads index_q(LayerNorm(x_n;
// index_q_in)) (the LayerNorm in act, free until the attention) into index_proj's first heads x dim columns, and its
// head weights index_w(x_n) into the columns after them, which hold QSA's key (a DSA row's key is w_in's: index_k's
// rows).  A float index_w takes float32 inputs in passes of every length (dsa_head_weights: f32_inputs, gemm()'s
// rule).
void dsa_inputs(const RowView& rv, const AttnBlock& a, const float* x, int R) {
  const Launch& L = rv.L;
  const int H = a.hidden, Q = a.index_heads, width = (Q + 1) * a.index_dim;
  const float* xn = x;
  if (!a.body_only) {
    rmsnorm(x, H, a.norm.w, a.norm.offset, a.norm.eps, rv.b.h, H, R, H, L.st);
    xn = rv.b.h;
  }
  layernorm(xn, H, a.iq_norm.w, a.iq_norm.b, a.iq_norm.eps, rv.b.act, H, R, H, L.st, &L);
  gemm(rv.b.act, H, a.index_in, Q * a.index_dim, H, rv.b.index_proj, width, R, false, L);
  gemm(xn, H, a.index_w, Q, H, rv.b.index_proj + size_t(Q) * a.index_dim, width, R, false, L);
}

// A DSA attention of an MTP draft step, its row at P->position + pos_offset, from the session's own rows (w_in's in
// proj, attn_prep's queries in qbuf, dsa_inputs' in index_proj): its key cached, then the attention over the positions
// its selection picks, as a round's row of attn_layer (the same kernels and splits).  The cache is whole, on the device
// (mtp_part, and no drafter's K/V goes to host memory).  staged: the output in 8 bits where the out projection's
// gemm_presplit reads it (own.act then scratch), else in own.act.
void mtp_draft_dsa(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const Launch& L, bool staged) {
  if (kv.kq || kv.vk || kv.ring) throw std::logic_error("cuda: an MTP layer's DSA over a cache that is not whole");
  const RowBufs& own = s->own;
  const int nh = a.nh, hd = a.hd;
  params_at(s->P, s->P_shift, pos_offset, L.st);
  const QsaPassTiling tiling = qsa_pass_tiling(s->cap / s->m->need.index_group + 1, s->index_tile,
                                               s->index_scores_bytes, s->index_selected_cap, a.group, s->cap, false);
  indexed_attention(sparse_index(a, nullptr, own.index_proj, own.proj, s->ld_proj), own.index_proj,
                    s->index_bufs.at(a.index_state).ref(), s->index_scores, tiling.stride, s->index_selected,
                    own.qbuf, kv.ref(), nh, a.nkv, hd, a.gate ? own.proj + a.gate_off() : nullptr, s->ld_proj, own.act, 1,
                    s->P_shift, nullptr, L.st, tiling.score_tile, own.part, kQsaDecodeSplits, false,
                    s->index_select_scratch, nullptr, qsa_decode_tc(L), tiling.attend_tile, &L, staged);
}
}  // namespace

// One MTP draft step's attention for one sequence, the step's row at P->position + pos_offset: its key and value
// written, then attention over what the sequence keeps of the cache (its low-bit copy, its gathered window, or all
// of it; a DSA layer's, the positions its indexer picks: mtp_draft_dsa, on the session's own rows alone).  out null:
// the result stays in the split scratch for a fused output projection (gemm_presplit).
void mtp_draft_attention(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const float* proj,
                         int ld_proj, float* q, float* out, float* part, const Launch& L, bool split_q8) {
  auto& sd = s->drafter.step;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd;
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  attn_prep(proj, ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset,
            a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, 1, s->P, kPosPosition, false, q, kv.ref(), L.st, pos_offset,
            nullptr, 0, a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
  s->stage_before(kv, pos_offset, 1, L.st);
  if (a.dsa()) {
    mtp_draft_dsa(s, a, kv, pos_offset, L, split_q8);
  } else if (kv.kq) {  // its copy of every position, the last ones exact
    if (split_q8) throw std::logic_error("cuda: low-bit copy MTP attention does not stage 8-bit inputs");
    params_at(s->P, sd.P_window, pos_offset, L.st);
    attention_strata(q, kv.ref(), sd.mtp_strata, nh, nkv, hd, 1, 1.f / std::sqrt(float(hd)), sd.P_window, gate,
                     ld_proj, out, nh * hd, part, kMtpStrataSplits, L, 0, nullptr, s->P);
  } else if (kv.window > 0) {  // its last positions, gathered
    kv_window(kv.ref(), sd.mtp_window, nkv, hd, kv.window, s->P, sd.P_window, pos_offset, L.st);
    // Not a programmatic dependent: the attention kernels read a row's position before they wait for the kernel
    // before, and that kernel (kv_window) wrote it.
    KernelOptions in_order = *L.opt;
    in_order.pdl = false;
    Launch after = L;
    after.opt = &in_order;
    attention(q, sd.mtp_window, nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), sd.P_window, gate, ld_proj,
              out, nh * hd, part, kRoundSplits, after, pos_offset, 0, nullptr, nullptr, FlashForms{}, split_q8);
  } else {
    attention(q, kv.staged(), nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), s->P, gate, ld_proj, out, nh * hd,
              part, kRoundSplits, L, pos_offset, 0, nullptr, nullptr, FlashForms{}, split_q8);
  }
}

// MTP: one layer from (target hidden, next token) pairs, see python/reference/flyx_ref/mtp.py.
// Draft step i runs at position P->position - 1 + i.
void mtp_draft(const Pass& ps, const MtpBlock& b, int width, bool fused, int start) {
  auto* s = ps.s;
  auto& sd = s->drafter.step;
  const auto& L = ps.v.L;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const auto& a = block<AttnBlock>(m, b.attn);
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = a.hidden, nh = a.nh, hd = a.hd;
  // (a DSA layer's attention writes 8-bit inputs only, where it runs in splits: attn_layer's rule)
  const bool split_o_q8 = fused && !kv.kq && a.w_out.q8_inputs() && hd % 32 == 0 &&
                          can_stage_lin(a.w_out, nh * hd, 1, L) &&
                          (!a.dsa() || qsa_decode_splits(a.budget / a.group, a.group, kQsaDecodeSplits) > 1);
  const bool split_o = (fused && !a.dsa() && !a.w_out.q8_inputs() && (nh * hd) % 64 == 0) || split_o_q8;
  const int K = std::min(ops::kMtpCands, head.vocab);
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  ResState mres{};
  Pass mp{};
  mp.s = s;
  mp.rows = 1;
  mp.round = true;
  mp.v = rows_of(s);
  mp.v.L = L;
  mp.direct_expert_epoch = ps.direct_expert_epoch;  // a round graph's experts read at their groups' addresses
  if (b.has_hc) {
    const auto& hc_attn = block<HcBlock>(m, b.hc_attn);
    const auto& hc_ffn = block<HcBlock>(m, b.hc_ffn);
    const auto& hc_head = block<HcBlock>(m, b.hc_head);
    const int C = hc_attn.streams;
    mp.res = &mres;
    for (int i = start; i < width; ++i) {
      if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);
      mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
                 b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1, own.mcat, st, C, 0);
      gemm(own.mcat, 2 * H, b.fc, H, 2 * H, own.hc_wide, H, C, false, L);
      mp.next_block = &m->blocks[size_t(b.attn)];
      mp.next_fused = fused;
      hc_layer(mp, hc_attn, fused);
      if (fused && mres.x_staged && mres.x_staged_q8 == a.w_in.q8_inputs() && can_stage_lin(a.w_in, H, 1, L))
        gemm_presplit(a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      else
        gemm(own.x, H, a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      mres.x_staged = false;
      mres.x_staged_moe_q8 = false;
      mtp_draft_attention(s, a, kv, i - 1, own.proj, s->ld_proj, own.qbuf, split_o ? nullptr : own.act, own.part, L,
                          split_o_q8);
      if (split_o) gemm_presplit(a.w_out, H, nh * hd, own.x, H, 1, false, L);
      else gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.x, H, 1, false, L);
      if (fused) {
        mres.pending_hc_scatter = true;
        mres.pending_hc_streams = C;
        mres.pending_hc_hidden = H;
        mres.pending_hc_wide_copy = nullptr;
      } else {
        hc_rows(FLYX_HC_SCATTER, own.x, own.hc_wide, nullptr, own.hc_inject, nullptr, 1, C, H, st);
      }
      mp.next_block = &m->blocks[size_t(b.mlp)];
      mp.next_fused = fused;
      hc_layer(mp, hc_ffn, fused);
      if (const auto* f_moe = std::get_if<MoeBlock>(&m->blocks[size_t(b.mlp)])) {
        mp.cur_block = b.mlp;
        moe_layer(mp, *f_moe, fused);
        mp.cur_block = -1;
      } else {
        const auto& f = block<MlpBlock>(m, b.mlp);
        if (fused && mres.x_staged && mres.x_staged_q8 == f.w_gu.q8_inputs() && can_stage_lin(f.w_gu, H, 1, L))
          gemm_presplit(f.w_gu, 2 * f.inter, H, own.proj, s->ld_proj, 1, false, L);
        else
          gemm(own.x, H, f.w_gu, 2 * f.inter, H, own.proj, s->ld_proj, 1, false, L);
        mres.x_staged = false;
        mres.x_staged_moe_q8 = false;
        swiglu(own.proj, s->ld_proj, f.inter, own.act, s->ld_act, 1, st);
        gemm(own.act, s->ld_act, f.w_down, H, f.inter, own.x, H, 1, false, L);
      }
      // Update sd.mg unconditionally: adaptive rounds invoke mtp_draft in segments and the next segment reads sd.mg.
      if (fused) {
        mres.pending_hc_scatter = true;
        mres.pending_hc_streams = C;
        mres.pending_hc_hidden = H;
        mres.pending_hc_wide_copy = sd.mg;
      } else {
        hc_rows(FLYX_HC_SCATTER, own.x, own.hc_wide, nullptr, own.hc_inject, nullptr, 1, C, H, st, sd.mg);
      }
      mp.next_block = nullptr;
      mp.next_fused = false;
      hc_layer(mp, hc_head, fused);
      const float* head_in = own.x;
      if (b.norm.w) {
        rmsnorm(own.x, H, b.norm.w, b.norm.offset, b.norm.eps, own.h, H, 1, H, st);
        head_in = own.h;
      }
      draft_head_pick(head, head_in, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
      mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
      mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
    }
    settle_experts(mp);
    copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
    return;
  }
  // Its FFN is an MLP or an MoE block, a round's row of moe_layer's over the step's residual mx (the MLP beside its
  // experts there too).  With has_side the MoE routes from side_norm of the layer's input, written before the attention
  // adds to it; else from its own norm of the row after the attention.
  const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(b.mlp)]);
  const auto* f_moe = std::get_if<MoeBlock>(&m->blocks[size_t(b.mlp)]);
  mp.v.b.x = own.mx;
  // The drafter's side read can start expert transfers before attention, just as a target layer's can.
  // Its last transfers must finish here, before the verification pass uses the shared cache.
  if (b.has_side && f_moe && !f_moe->post_conv && !ps.batch) mp.res = &mres;
  for (int i = start; i < width; ++i) {
    if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);  // own.h is free until the layer's norm
    mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
               b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1, own.mcat, st);
    gemm(own.mcat, 2 * H, b.fc, H, 2 * H, own.mx, H, 1, false, L);
    if (b.has_side) {
      rmsnorm(own.mx, H, b.side_norm.w, b.side_norm.offset, b.side_norm.eps, own.side, H, 1, H, st);
      if (f_moe && moe_route_ahead(mp, *f_moe, fused)) mp.routed_ahead = f_moe;  // its copies beside the attention
    }
    norm_project(own.mx, own.h, own.proj, s->ld_proj, 1, a.norm, a.w_in, a.n_in(), H, L, fused);
    if (a.dsa()) dsa_inputs(mp.v, a, own.mx, 1);
    mtp_draft_attention(s, a, kv, i - 1, own.proj, s->ld_proj, own.qbuf, split_o ? nullptr : own.act, own.part, L,
                        split_o_q8);
    if (split_o) gemm_presplit(a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    else gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    if (f_moe) {
      mp.cur_block = b.mlp;
      moe_layer(mp, *f_moe, fused);
      mp.cur_block = -1;
    } else {
      mlp_body(own.mx, *f, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
    }
    mp.routed_ahead = nullptr;
    rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, sd.mg, H, 1, H, st);
    // the head's best kMtpCands (at most its vocabulary), then the draft: the best, or sampling the one coupled to the
    // target's noise
    draft_head_pick(head, sd.mg, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  settle_experts(mp);
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

// EAGLE-4: one layer a draft step from (h, the token before), see python/reference/flyx_ref/eagle4.py.  Draft step i
// runs at position P->position - 1 + i: h is the ring's at P->position - 1 for the first step, the step before's
// normed output (StepDrafterScratch::mg) after it.
void eagle4_draft(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused, int start) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = b.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, V = b.vocab;
  const int ld = std::max(V, kDraftPickFloats);
  const int K = std::min(ops::kMtpCands, V);
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  for (int i = start; i < width; ++i) {
    if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);  // own.h is free until the step's norm
    // [in_norm(embed[token]) | hidden_norm(h)], and h itself: the residual the attention and MLP add to
    mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
               b.in_norm.w, b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, 1, own.mcat, st);
    pair_hidden(s->P, kPosPosition, i == 0 ? nullptr : sd.mg, s->ring, H, own.mx, st);
    gemm(own.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, own.proj, s->ld_proj, 1, false, L);
    attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta,
              a.rot, nh, nkv, hd, 1, s->P, kPosPosition, false, own.qbuf, kv.ref(), st, i - 1, nullptr, 0,
              a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
    s->stage_before(kv, i - 1, 1, st);
    attention(own.qbuf, kv.staged(), nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0, own.act,
              nh * hd, own.part, kRoundSplits, L, i - 1, b.window);
    gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    mlp_body(own.mx, b.mlp, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
    rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, sd.mg, H, 1, H, st);
    // The candidate head: its low-rank scores over the vocabulary, their n_cands best scored exactly by the head, the
    // best kMtpCands of those; then the draft as MTP's (mtp_choose).
    gemm(sd.mg, H, b.cand_down, b.cand_rank, H, sd.ez, b.cand_rank, 1, false, L);
    gemm(sd.ez, b.cand_rank, b.cand_up, V, b.cand_rank, s->logits, ld, 1, false, L);
    draft_pick_rough(sd.mg, H, b.head, V, H, 1, b.n_cands, K, sd.mcand, sd.mval, s->logits, L,
                     s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, V, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

int eagle4_tree_steps(const flyx_bmodel* m, int width) {
  const int beam = m->opt.eagle4_beam;
  // by default two steps for every three drafts (15: 10 steps, deeper than its trunk of kEagleTrunk; Qwen3.8-27B's
  // EAGLE-4 at beam 4 verified as many tokens a round as at 12 steps, the steps cheaper)
  const int steps = m->opt.eagle4_steps > 0 ? m->opt.eagle4_steps : 2 * width / 3;
  // the nodes: the root and beam a step; enough of them for the width
  return std::max(std::min(steps, (kEagleSlots - 1) / beam), (width + beam - 1) / beam);
}

// One step of the layer on `rows` rows (tokens tok, hidden inputs h [rows][H]) at depth d: their K/V to the slots of
// their nodes f0 .. f0 + rows - 1 (P->position - 1 + node), their attention by the tree (nullptr: the root's row, a
// chain's), their normed outputs to g [rows][H], their `beam` best candidates to cand / val, the best's probability to
// prob.
static void eagle4_tree_step(flyx_seq* s, const Eagle4Block& b, const int* tok, const float* h, int rows, int f0,
                             const TreeRows* prep, const TreeRows* att, float* g, int kc, const Launch& L,
                             bool fused) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = b.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, V = b.vocab;
  const int ld = std::max(V, kDraftPickFloats);
  cudaStream_t st = L.st;
  if (E.blk.data) embed_blocks(tok, E.blk, H, own.h, rows, st);
  mtp_gather(s->P, kPosPosition, false, h, s->ring, h + H, H, tok, E.table, own.h, b.in_norm.w, b.hidden_norm.w,
             b.in_norm.offset, b.in_norm.eps, H, rows, own.mcat, st);
  CK(cudaMemcpyAsync(own.mx, h, size_t(rows) * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
  gemm(own.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, own.proj, s->ld_proj, rows, false, L);
  attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta, a.rot,
            nh, nkv, hd, rows, s->P, kPosPosition, false, own.qbuf, kv.ref(), st, f0 - 1, prep, 0,
            a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
  attention(own.qbuf, kv.ref(), nh, nkv, hd, rows, true, 0, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0, own.act,
            nh * hd, own.part, kRoundSplits, L, att ? -1 : f0 - 1, b.window, att);
  gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, rows, true, L);
  mlp_body(own.mx, b.mlp, rows, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
  rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, g, H, rows, H, st);
  gemm(g, H, b.cand_down, b.cand_rank, H, sd.ez, b.cand_rank, rows, false, L);
  gemm(sd.ez, b.cand_rank, b.cand_up, V, b.cand_rank, s->logits, ld, rows, false, L);
  draft_pick_rough(g, H, b.head, V, H, rows, b.n_cands, kc, sd.ecand, sd.eval, s->logits, L, sd.eprob);
}

void eagle4_draft_tree(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const int H = b.hidden, V = b.vocab, beam = m->opt.eagle4_beam, steps = eagle4_tree_steps(m, width);
  const int kc = eagle4_tree_cands(beam, V);  // a node's beam children, and its chain's candidates where a trunk's
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  // the root: (the ring's h at P->position - 1, the anchor) at P->position - 1, its K/V at that slot (node 0's)
  pair_hidden(s->P, kPosPosition, nullptr, s->ring, H, sd.ehbuf, st);
  eagle4_tree_step(s, b, sd.mtok, sd.ehbuf, 1, 0, nullptr, nullptr, sd.egnode, kc, L, fused);
  eagle_tree_start(sd.etree, s->P, s->G, s->reply.count, s->oracle, sd.mtok, sd.ecand, sd.eval, sd.eprob, kc, beam, V,
                   sd.egnode, sd.ehbuf, H, st);
  for (int d = 1; d < steps; ++d) {  // the frontier: nodes 1 + beam (d - 1) .. at depth d
    const int f0 = 1 + beam * (d - 1);
    eagle4_tree_step(s, b, sd.etree->tokbuf, sd.ehbuf, beam, f0, &sd.etree->prep, &sd.etree->att,
                     sd.egnode + size_t(f0) * H, kc, L, fused);
    eagle_tree_grow(sd.etree, s->P, s->G, s->reply.count, s->oracle, sd.ecand, sd.eval, sd.eprob, kc, beam, V,
                    sd.egnode, sd.ehbuf, H, st);
  }
  eagle_tree_finish(sd.etree, width, kEagleTrunk, s->drafts, s->tree, st);
}

// MTP on the target's K/V (Gemma 4's assistant): draft step i from [embed(t) * scale | h] at the anchor's position
// P->position, its layers' queries there reading the target's K/V before it (a sliding layer's from P->position -
// window + 1: the attention at P->position - 1 over window - 1 keys), none written; h the ring's at P->position - 1
// for the first step, the step before's post_proj output (mg) after it.  The draft as MTP's: its head's best
// kMtpCands, then mtp_choose.
void kv_shared_mtp_draft(flyx_seq* s, const KvSharedMtpBlock& b, int width, const Launch& L, bool fused, int start) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const RowBufs& own = s->own;
  const int H = b.hidden, Ht = b.target_hidden;
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  for (int i = start; i < width; ++i) {
    embed_tokens(E, sd.mtok + i, own.mcat, 1, st);
    pair_hidden(s->P, kPosPosition, i == 0 ? nullptr : sd.mg, s->ring, Ht, own.mcat + Ht, st);
    gemm(own.mcat, 2 * Ht, b.pre_proj, H, 2 * Ht, own.mx, H, 1, false, L);
    bool attn_norm_staged = false;
    for (int j = 0; j < b.layers; ++j) {
      const auto& a = block<AttnBlock>(m, b.first_layer + 2 * j);
      const auto& f = block<MlpBlock>(m, b.first_layer + 2 * j + 1);
      const KvBuf& kb = s->kv[size_t(a.kv)];
      const int nh = a.nh, hd = a.hd;
      if (fused && attn_norm_staged)
        gemm_presplit(a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      else
        norm_project(own.mx, own.h, own.proj, s->ld_proj, 1, a.norm, a.w_in, a.n_in(), H, L, fused);
      attn_norm_staged = false;
      attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, nullptr, a.q_norm.offset,
                a.q_norm.eps, a.theta, a.rot, nh, 0, hd, 1, s->P, kPosPosition, false, own.qbuf, KvRef{}, st, 0,
                nullptr, 0, a.mrope(), nullptr, nullptr, 0.f, a.rope, &L);
      s->stage_before(kb, -1, 1, st);
      attention(own.qbuf, kb.staged(), nh, a.nkv, hd, 1, true, 0, a.scale, s->P, nullptr, 0, own.act, nh * hd,
                own.part, round_splits(opts(L), nh, a.nkv, hd), L, -1, a.window > 0 ? a.window - 1 : 0);
      gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.h, H, 1, false, L);
      const bool fuse_mlp = fused && L.scratch && a.post_norm.w && !f.body_only && !f.lora && f.hidden == H &&
                            f.norm.w && !(f.w_gu.q8_inputs() && !sandwich_q8_takes(H, 0, 0));
      if (fuse_mlp)
        norm_add_rmsnorm_split(own.mx, H, own.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr,
                               f.norm.w, f.norm.offset, f.norm.eps, 1, H, L, f.w_gu.q8_inputs(), nullptr,
                               lin_hi_only(f.w_gu));
      else
        norm_add(own.mx, H, own.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, 1, H, st);
      const AttnBlock* next_a =
          (j + 1 < b.layers) ? &block<AttnBlock>(m, b.first_layer + 2 * (j + 1)) : nullptr;
      const bool fuse_next_a = fused && L.scratch && next_a && f.post_norm.w && f.per_layer < 0 && !next_a->body_only &&
                               !next_a->lora && next_a->hidden == H && next_a->norm.w &&
                               !(next_a->w_in.q8_inputs() && !sandwich_q8_takes(H, 0, 0));
      mlp_body_impl(own.mx, f, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused, false, nullptr, nullptr, 0,
                    fuse_mlp, fuse_next_a ? &next_a->norm : nullptr, fuse_next_a && next_a->w_in.q8_inputs(),
                    fuse_next_a && lin_hi_only(next_a->w_in));
      attn_norm_staged = fuse_next_a;
    }
    rmsnorm(own.mx, H, head.norm.w, head.norm.offset, head.norm.eps, own.h, H, 1, H, st);
    gemm(own.h, H, b.post_proj, Ht, H, sd.mg, Ht, 1, false, L);  // the next step's h
    const int K = std::min(ops::kMtpCands, head.vocab);
    if (b.n_centroids) cluster_head_pick(b, head, own.h, K, sd.mcand, sd.mval, pick_scratch(s), L, s->draft_prob + i,
                                         s->draft_margin + i);
    else draft_head_pick(head, own.h, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

namespace {
// A context pass's rows (H wide, a position's h each) into the ring (hring_put; a round's from its start), after
// keeping h[pass_snap - 1] (ring_snap) where the pass keeps a checkpoint inside it: hring_put overwrites the
// kHring-slot ring when end - pass_snap >= kHring.
void put_context_ring(const Pass& ps, const float* rows, int H) {
  auto* s = ps.s;
  cudaStream_t st = ps.v.L.st;
  if (!ps.round && s->pass_snap > 0 && s->ring_snap) {
    const int snap_row = s->pass_snap - s->position;
    const float* src = snap_row == 0 ? s->ring + size_t((s->pass_snap - 1) % kHring) * size_t(H)
                                     : rows + size_t(snap_row - 1) * size_t(H);
    CK(cudaMemcpyAsync(s->ring_snap, src, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
  }
  hring_put(s->P, ps.round ? kPosStart : kPosPosition, ps.round, rows, H, ps.rows, s->ring, H, st);
}

// Materializes token embeddings into rv.b.h when the table is packed or multimodal overrides exist, returning nullptr
// so mtp_gather reads rv.b.h; otherwise returns E.table for direct table lookup.
const bf16* context_embed_table(const Pass& ps, const EmbedBlock& E, int H) {
  const RowView& rv = ps.v;
  cudaStream_t st = rv.L.st;
  if (E.blk.data) embed_blocks(rv.b.tokens, E.blk, H, rv.b.h, ps.rows, st);
  else if (ps.n_embeds > 0) embed(rv.b.tokens, E.table, H, rv.b.h, ps.rows, st);
  else return E.table;
  if (ps.n_embeds > 0) embed_scatter(rv.b.h, nullptr, H, ps.embeds, ps.embed_rows, ps.n_embeds, st);
  return nullptr;
}
}  // namespace

// After a pass: each row's final-normed hidden (the target's head's norm) into the ring.
void kv_shared_mtp_context(const Pass& ps, const KvSharedMtpBlock& b) {
  const RowView& rv = ps.v;
  const auto& head = block<HeadBlock>(ps.s->m, b.target_head);
  head_norm(head, rv, 0, ps.rows, rv.b.mhn, residual16(ps));
  put_context_ring(ps, rv.b.mhn, b.target_hidden);
}

// After a pass: each row's h = fc([fc_norm_i(tap_i)]) into the ring, and the K/V of the positions base-1 ..
// base+rows-2 from (h at j, token at j+1), as mtp_context.  In a round the entries past the accepted rows hold
// rejected rows; they are rewritten (by the next draft steps or context pass) before anything attends to them.
void eagle4_context(const Pass& ps, const Eagle4Block& b, bool) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const int H = b.hidden, Ht = b.target_hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  float* taps = rv.b.feats + b.feats_offset;
  for (int t = 0; t < b.n_taps; ++t)  // each tap normed in place: nothing reads the taps after this pass's context
    rmsnorm(taps + size_t(t) * Ht, rv.ld_feats, b.fc_norm[t].w, b.fc_norm[t].offset, b.fc_norm[t].eps,
            taps + size_t(t) * Ht, rv.ld_feats, R, Ht, st);
  gemm(taps, rv.ld_feats, b.fc, H, b.n_taps * Ht, rv.b.mhn, H, R, false, L);
  const bf16* table = context_embed_table(ps, E, H);
  mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.mhn, H, rv.b.tokens, table, rv.b.h, b.in_norm.w,
             b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, R, rv.b.mcat, st);
  put_context_ring(ps, rv.b.mhn, H);
  // q|k|v into act: in a prefill pass mcat and mhn sit in proj's slot (alloc_rows)
  const int n_in = a.n_in();
  gemm(rv.b.mcat, 2 * H, a.w_in, n_in, 2 * H, rv.b.act, n_in, R, false, L);
  attn_prep(rv.b.act, n_in, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta, a.rot, nh,
            nkv, hd, R, s->P, sel, ps.round, rv.b.qbuf, kv.ref(), st, -1, nullptr, 0, a.mrope(), nullptr, nullptr, 0.f,
            nullptr, &L);
}

// After a pass: keep the rows' normalised target hidden and write the MTP K/V
// entries base-1 .. base+rows-2 from (hidden at j, token at j+1).  In a round
// the entries past the accepted rows hold rejected rows; they are rewritten
// (by the next draft steps or context pass) before anything attends to them.
void mtp_context(const Pass& ps, const MtpBlock& b, bool fused) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& a = block<AttnBlock>(m, b.attn);
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const int H = a.hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  if (b.has_hc) {
    const auto& hc_attn = block<HcBlock>(m, b.hc_attn);
    const int C = hc_attn.streams, W = C * H;
    if (ps.res && ps.res->hc_wide16) {
      // Target ran with bf16 streams in the first half of rv.b.hc_wide: widen into float32 via dead rv.b.hc_norm.
      hc_widen_bf16(reinterpret_cast<const bf16*>(rv.b.hc_wide), rv.b.hc_norm, size_t(R) * size_t(W), st);
      CK(cudaMemcpyAsync(rv.b.hc_wide, rv.b.hc_norm, size_t(R) * size_t(W) * sizeof(float), cudaMemcpyDeviceToDevice,
                         st));
      ps.res->hc_wide16 = false;
    }
    const bf16* mtp_table = context_embed_table(ps, E, H);
    const int cap = ps.round ? m->wide_rows : std::max(R, C);
    const int chunk = std::max(1, cap / C);
    for (int r0 = 0; r0 < R; r0 += chunk) {
      const int cnt = std::min(chunk, R - r0);
      mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.hc_wide, W, rv.b.tokens, mtp_table, rv.b.h, b.norm_emb.w,
                 b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, cnt, rv.b.mcat, st, C, r0);
      gemm(rv.b.mcat, 2 * H, b.fc, H, 2 * H, rv.b.hc_norm + size_t(r0) * W, H, cnt * C, false, L);
    }
    put_context_ring(ps, rv.b.hc_wide, W);
    // Ordering invariant: mtp_context runs after all target HC blocks, tap nodes (feats), and hring_put have finished
    // reading the target's rv.b.hc_wide, so rv.b.hc_wide is dead scratch here; mix output goes to rv.b.mx so rv.b.x
    // stays intact for any following head node in prefill.
    const bool stacked_di = lin_present(hc_attn.down_inject);
    const Lin& down_w = stacked_di ? hc_attn.down_inject : hc_attn.down;
    const int down_n = stacked_di ? (hc_attn.rank + C) : hc_attn.rank;
    const bool up_bf16 = !hc_attn.up.packed() && !hc_attn.up.q && hc_attn.up.w;
    const bool up_q8 = hc_attn.up.packed() && hc_attn.up.blk.size() == 1 &&
                       hc_attn.up.blk[0].dtype == FLYX_DT_GGML_Q8_0 && hc_attn.up.blk[0].q8 && hc_attn.rank > 0 &&
                       hc_attn.rank % 32 == 0;
    const bool use_up_mix = fused && (R <= FLYX_MAX_ROWS || L.round_rows) && rv.b.mx != rv.b.act &&
                            (up_bf16 || up_q8) && hc_attn.rank <= 1024;
    if (fused) {
      hc_rmsnorm(rv.b.hc_norm, W, hc_attn.norm.w, hc_attn.norm.offset, hc_attn.norm.eps, rv.b.hc_wide, W, R, C, H, st);
    } else {
      for (int c = 0; c < C; ++c)
        rmsnorm(rv.b.hc_norm + c * H, W, hc_attn.norm.w + c * H, hc_attn.norm.offset, hc_attn.norm.eps,
                rv.b.hc_wide + c * H, W, R, H, st);
    }
    if (stacked_di) {
      gemm(rv.b.hc_wide, W, down_w, down_n, W, rv.b.proj, down_n, R, false, L);
      hc_down_silu_split(rv.b.proj, down_n, rv.b.act, nullptr, R, hc_attn.rank, C, st);
    } else {
      gemm(rv.b.hc_wide, W, down_w, hc_attn.rank, W, rv.b.act, hc_attn.rank, R, false, L);
      hc_down_silu(rv.b.act, int64_t(R) * hc_attn.rank, C, st);
    }
    if (use_up_mix) {
      const bool stage_in = can_stage_lin(a.w_in, H, R, L);
      if (up_bf16)
        hc_up_mix(rv.b.act, hc_attn.up.w, rv.b.hc_wide, rv.b.mx, R, C, H, hc_attn.rank, L, stage_in,
                  a.w_in.q8_inputs());
      else
        hc_up_mix_q8(rv.b.act, hc_attn.up.blk[0], rv.b.hc_wide, rv.b.mx, R, C, H, hc_attn.rank, L, stage_in,
                     a.w_in.q8_inputs());
      if (stage_in) gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
      else gemm(rv.b.mx, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    } else {
      gemm(rv.b.act, hc_attn.rank, hc_attn.up, W, hc_attn.rank, rv.b.proj, W, R, false, L);
      hc_rows(FLYX_HC_COLLAPSE, rv.b.mx, nullptr, rv.b.hc_wide, nullptr, rv.b.proj, R, C, H, st);
      gemm(rv.b.mx, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    }
  } else {
    const auto& head = block<HeadBlock>(m, b.head);
    head_norm(head, rv, 0, R, rv.b.mhn, residual16(ps));
    const bf16* mtp_table = context_embed_table(ps, E, H);
    mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.mhn, H, rv.b.tokens, mtp_table, rv.b.h, b.norm_emb.w,
               b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, R, rv.b.mcat, st);
    put_context_ring(ps, rv.b.mhn, H);
    gemm(rv.b.mcat, 2 * H, b.fc, H, 2 * H, rv.b.mx, H, R, false, L);
    norm_project(rv.b.mx, rv.b.h, rv.b.proj, rv.ld_proj, R, a.norm, a.w_in, a.n_in(), H, L, fused);
  }
  auto prep_chunk = [&](int r0, int cnt, const DevParams* P) {
    const int32_t* mpos = ps.mtp_pos_3d ? ps.mtp_pos_3d + size_t(r0) * 3 : nullptr;
    // Context consumes only K/V. Keep the projection offsets and the wide pass's prep dispatch unchanged.
    const int prep_nh = fused && cnt <= FLYX_MAX_ROWS ? 0 : nh;
    attn_prep(rv.b.proj + size_t(r0) * rv.ld_proj, rv.ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w,
              a.q_norm.offset, a.q_norm.eps, a.theta, a.rot, prep_nh, nkv, hd, cnt, P, sel, ps.round,
              rv.b.qbuf + size_t(r0) * nh * hd, kv.ref(), st, -1, nullptr, 0, a.mrope(mpos), nullptr, nullptr, 0.f,
              nullptr, &L);
  };
  const int ring_span = kv.ring > 0 ? std::max(1, kv.ring - kv.sink) : R;
  if (!ps.round && kv.ring > 0 && R > ring_span) {
    for (int r0 = 0; r0 < R; r0 += ring_span) {
      const int cnt = std::min(ring_span, R - r0);
      shift_params(s->P, s->P_shift, r0, st);
      prep_chunk(r0, cnt, s->P_shift);
    }
  } else {
    prep_chunk(0, R, s->P);
  }
  if (!b.has_hc && a.dsa()) {  // the entries' index keys at their positions too, none before position 0 or after a no-op round
    params_at(s->P, s->P_shift, -1, st, sel, ps.round);
    index_keys(sparse_index(a, nullptr, rv.b.index_proj, rv.b.proj, rv.ld_proj), rv.b.index_proj,
               s->index_bufs.at(a.index_state).ref(), R, s->P_shift, st);
  }
}

namespace {
// W's per-row form (w_bytes of codes, then ws_bytes of scales) in the room past q8_scale's staged scales
// (i8_row_room): false where it does not hold them.
bool carve_i8_row_w(const Scratch& sc, size_t w_bytes, size_t ws_bytes, int8_t*& w_row, float*& w_rs) {
  auto up256 = [](size_t v) { return (v + 255) & ~size_t(255); };
  const I8RowRoom room = i8_row_room(sc, true);
  if (room.hi - room.lo < up256(w_bytes) + up256(ws_bytes)) return false;
  w_row = reinterpret_cast<int8_t*>(room.lo);
  w_rs = reinterpret_cast<float*>(room.lo + up256(w_bytes));
  return true;
}
// That room as a per-row INT8 GEMM's split of K (its runs' sums), with the scratch's tile counters.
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
                    const float* bias = nullptr) {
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
}  // namespace

static bool warm_side(const Pass& ps, const L2Ranges& r, bool ahead, int blocks);  // below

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
    // The pass's chunk boundary for checkpoint() (runner.cpp): window and state there to the snapshot slot.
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

// A prefill's attention over a cache whose keys go past its stagings: the device part's whole 64s
// where they are, then a window of the stagings' positions at a time, each copied to a staging (ahead, beside the
// layers and the windows before it), the rows' softmax state carried between them.  The bits of one pass.
namespace {

// Runs a prefill attention kernel over the device prefix [0, from) (if any) followed by `windows` staged host windows,
// updating the window's [k_lo, k_hi), first, and last flags across launches.
template <class Window, class LaunchFn>
void run_kv_windows(const Pass& ps, const KvBuf& kb, int windows, Window& w, LaunchFn&& launch) {
  auto* s = ps.s;
  const int R = ps.rows, from = s->window_from(kb), len = s->window_len(kb), end = s->position + R;
  cudaStream_t st = ps.v.L.st;
  auto step = [&](const KvRef& kv, int k_lo, int k_hi, bool last) {
    w.k_lo = k_lo;
    w.k_hi = k_hi;
    w.last = last;
    launch(kv, w);
    w.first = false;
  };
  if (from > 0) step(kb.ref(), 0, from, false);
  for (int i = 0; i < windows; ++i) {
    const int w0 = from + i * len, w1 = std::min(end, w0 + len);
    step(s->window_before(kb, w0, w1, R, st), w0, w1, i + 1 == windows);
    s->stage_after(kb, st);
  }
}

void attn_windows(const Pass& ps, const AttnBlock& a, const KvBuf& kb, int windows, const float* q, float* out,
                  int ld_out, FlashForms forms) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const float scale = a.scale;
  const float* gate = a.gate ? rv.b.proj + a.gate_off() : nullptr;
  // A pass of a round's rows or fewer (pageable caches only: windows() gives the others none) takes a round's
  // kernels, as it does without windows; attention=split has no windows at all (alloc_state).
  if (R <= FLYX_MAX_ROWS) {
    if (!rv.b.split_state) throw std::logic_error("cuda: prefill split window state buffer missing");
    // Two buffers of the rows' state, read and written in turn: a launch reads what the one before left
    // (SplitWindow::carry) while another of its blocks writes what the next will read.
    float* const planes[2] = {rv.b.split_state, rv.b.split_state + size_t(R) * s->m->need.split_state};
    SplitWindow sw;
    int launches = 0;
    run_kv_windows(ps, kb, windows, sw, [&](const KvRef& kv, SplitWindow& w) {
      w.state = planes[launches & 1];
      w.carry = planes[(launches + 1) & 1];
      attention_split(q, kv, nh, nkv, hd, R, true, 0, scale, s->P, gate, rv.ld_proj, out, ld_out, rv.b.part,
                      kPrefillSplits, rv.L, 0, 0, nullptr, w, a.sinks);
      ++launches;
    });
    return;
  }
  if (!rv.b.attn_state) throw std::logic_error("cuda: prefill window state buffer missing");
  FlashWindow w;
  w.state = rv.b.attn_state;
  w.sinks = a.sinks;
  run_kv_windows(ps, kb, windows, w, [&](const KvRef& kv, const FlashWindow& fw) {
    if (!attention_flash(q, kv, nh, nkv, hd, R, scale, s->P, gate, rv.ld_proj, out, ld_out, rv.L, 0, fw, forms))
      throw std::logic_error("cuda: windows of keys on a head dim the tensor-core prefill does not take");
  });
}

}  // namespace

// A block's own adapters (ABI 43, Adapters) beside its linears, on the float32 rows the linears read: u = scale (a x),
// then each linear's y += b u.  The a's of the linears that read one input are one GEMM (q|k|v, gate|up).  A round's
// rows, and a prefill pass's up to kLoraEarlyRows: u before the linear's own GEMM, by lora_down_rows (256-K slices,
// 0-ULP bit-identical across all R) on the side stream beside that GEMM where there is one (it needs no scratch).
// More rows: u after the linear's GEMM, by gemm (tensor cores; gemm() stages its input in the scratch the linear's
// staged input is in).  Then every b: grouped by lora_lanes(rank_i) in minimal launches for a round (lora_up), a
// launch a linear for a prefill pass (lora_up_rows), either taking the per-linear scale step; an MLP's gate and/or up
// in its SwiGLU where the rank allows (mlp_layer).
namespace {
bool round_adapters(int R, const Launch& L) { return R <= 16 || L.round_rows; }
// u before the linear's GEMM (lora_begin), else after it (lora_*_end): a round's and up to kLoraEarlyRows
bool down_early(int R, const Launch& L) { return round_adapters(R, L) || R <= kLoraEarlyRows; }
bool adapters_beside(int R, const Launch& L) {
  return down_early(R, L) && L.side && L.side->st && (!L.opt || L.opt->side_stream);
}
// u ready for a consumer of its own after the linear's GEMM (lora_*_end's first step): a prefill pass's u (unscaled:
// lora_up takes the scale) where lora_begin left it, else the join with lora_begin's side stream.
void lora_ready(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, int ldu,
                const Launch& L) {
  if (n <= 0) return;
  if (!down_early(R, L)) lora_down(x, ldx, a, n, K, 1.f, rv.b.lora, ldu, R, L);
  if (adapters_beside(R, L)) CK(cudaStreamWaitEvent(L.st, L.side->join, 0));
}
// y += b u: lora_up for a round, lora_up_rows for a prefill pass.
void lora_up_any(const RowView& rv, const LoraUp& up, float* y, int ldy, int R, int ldu, const Launch& L) {
  if (round_adapters(R, L)) lora_up(rv.b.lora, ldu, up, y, ldy, R, L);
  else lora_up_rows(rv.b.lora, ldu, up, y, ldy, R, L);
}
// Groups active linears in [first, first + count):
// - Packed (ABI 146): ALL active linears in [first, first + count) fuse into ONE single LoraUp launch with exact
//   unpadded (rank4, rank8) per segment (0-ULP Gate 2 identical to fusion=0).
// - Dense BF16: grouped ONLY by lane count G = lora_lanes(rank_i, want) so heterogeneous (rank, scale) blocks sharing
//   G fuse into one k_lora_up<G> launch while keeping each linear's exact reduction tree.
void lora_up_grouped(const RowView& rv, const Adapters& l, int first, int count, const int* out, const int* y_col,
                     float* y, int ldy, int R, int ldu, const Launch& L) {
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
    if (up.linears > 0) lora_up_any(rv, up, y, ldy, R, ldu, L);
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
    lora_up_any(rv, up, y, ldy, R, ldu, L);
  }
}
// A wide round's 16 rows at a time over a copy in host memory of one chunk (flyx_seq::copy_chunks for all of the
// round's rows): the first 16 wait for it and copy the positions written since, the last give its buffer back, the
// others read it as it is.  The same chunk, splits and keys every time: the bits of one copied for each.
StrataChunks wide_strip(const StrataChunks& all, bool first, bool last) {
  StrataChunks c = all;
  if (!first) c.before = [](int) {};
  if (!last) c.after = [](int) {};
  return c;
}

// Strata low-bit copy attention for a round (attn_round_seq, attn_layer, and rel_attn_layer): single launch up to
// FLYX_MAX_ROWS, or 16-row strips for wide rounds (sharing a single-chunk host copy across strips via wide_strip).
void strata_round_attention(const Pass& ps, const KvBuf& kb, int nh, int nkv, int hd, float scale, const float* q,
                            const float* gate, int ld_gate, float* out, float* part, const Launch& L,
                            const RelAttnBlock* rel_blk = nullptr) {
  auto* s = ps.s;
  const int R = ps.rows, q_dim = nh * hd;
  cudaStream_t st = L.st;
  s->check_strata_rows(R);
  // A copy in host memory, in a round that reads only the copy: its chunks through the copy ring.
  const bool chunked = ps.reads_copy_only(kb) && kb.copy_hosted;
  StrataChunks chunks;
  const int from = ps.strata == kStrataBoth ? s->strata_from : 0;
  auto prep_rel = [&](int a0, int k) -> RelStrata {
    if (!rel_blk) return {};
    const RowView& rv = ps.v;
    const size_t rq_row = size_t(nh) * rel_blk->d_rel;
    rel_bias_table(rv.b.rel_q + size_t(a0) * rq_row, rel_blk->rel_bias, nh, rel_blk->d_rel, rel_blk->rel_extent, k,
                   rv.b.rel_btab, st);
    return {rv.b.rel_btab, rel_blk->rel_extent, rv.b.sink + size_t(a0) * nh, nh};
  };
  if (R <= FLYX_MAX_ROWS) {
    const RelStrata rel = prep_rel(0, R);
    if (chunked) s->copy_chunks(kb, s->P, R, st, &chunks);
    attention_strata(q, kb.ref(), s->strata, nh, nkv, hd, R, scale, s->P, gate, ld_gate, out, q_dim, part, kRoundSplits,
                     L, from, nullptr, nullptr, rel, chunked ? &chunks : nullptr);
  } else {  // a wide round (generic: float32 out): 16 rows at a time, each as a round's rows at its own position
    const size_t q_row = size_t(q_dim);
    const bool once = chunked && s->copy_plan.n == 1;
    if (once) s->copy_chunks(kb, s->P, R, st, &chunks);
    for (int a0 = 0; a0 < R; a0 += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, R - a0);
      shift_params(s->P, s->P_shift, a0, st);
      const RelStrata rel = prep_rel(a0, k);
      StrataChunks strip;
      if (once) strip = wide_strip(chunks, a0 == 0, a0 + k >= R);
      else if (chunked) s->copy_chunks(kb, s->P_shift, k, st, &strip);
      attention_strata(q + a0 * q_row, kb.ref(), s->strata, nh, nkv, hd, k, scale, s->P_shift,
                       gate ? gate + size_t(a0) * ld_gate : nullptr, ld_gate, out ? out + a0 * q_row : nullptr, q_dim,
                       part, kRoundSplits, L, from, nullptr, s->P, rel, chunked ? &strip : nullptr);
    }
  }
}
}  // namespace

Launch lora_base_launch(const Launch& L, int rank, int R) {
  Launch base = L;
  if (rank > 0 && adapters_beside(R, L)) base.side = nullptr;
  return base;
}

void lora_begin(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, int ldu,
                const Launch& L) {
  if (n <= 0 || !down_early(R, L)) return;  // lora_*_end's
  // Unified 256-K slice kernel for both rounds and early prefill (R <= kLoraEarlyRows): SMEM x reuse across 32
  // outputs + K-split SM saturation + 0-ULP Gate 4 bit-identity across all R.
  auto down = [&](cudaStream_t st) {
    lora_down_rows(x, ldx, a, n, K, rv.b.lora, ldu, R, rv.b.lora_part, kLoraEarlyRows, st);
  };
  if (adapters_beside(R, L)) {
    CK(cudaEventRecord(L.side->fork, L.st));
    CK(cudaStreamWaitEvent(L.side->st, L.side->fork, 0));
    down(L.side->st);
    CK(cudaEventRecord(L.side->join, L.side->st));
  } else {
    down(L.st);
  }
}

void lora_in_end(const RowView& rv, const Adapters& l, int linears, const int* out, const float* x, int ldx, int K,
                 int R, int ldu, const Launch& L) {
  if (l.in_rank <= 0) return;
  lora_ready(rv, l.down_in(), l.in_rank, x, ldx, K, R, ldu, L);
  int y_col[5] = {};
  for (int i = 0, col = 0; i < linears; col += out[i], ++i) y_col[i] = col;
  lora_up_grouped(rv, l, 0, linears, out, y_col, rv.b.proj, rv.ld_proj, R, ldu, L);
}

void lora_out_end(const RowView& rv, const Adapters& l, int linear, const float* x, int ldx, int K, int H, int R,
                  int ldu, const Launch& L, float* dst) {
  if (l.out_rank <= 0) return;
  lora_ready(rv, l.down_out(), l.out_rank, x, ldx, K, R, ldu, L);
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
  lora_up_any(rv, up, dst ? dst : rv.b.x, H, R, ldu, L);
}

// The last linear's (o, down), whose product goes to the residual rows.
void lora_out(const RowView& rv, const Adapters& l, int linear, const float* x, int ldx, int K, int H, int R, int ldu,
              const Launch& L) {
  if (l.out_rank <= 0) return;
  lora_begin(rv, l.down_out(), l.out_rank, x, ldx, K, R, ldu, L);
  lora_out_end(rv, l, linear, x, ldx, K, H, R, ldu, L);
}

// A block's norm and in-projection (norm_project), its adapters' first product beside the projection, from the
// producer's float32 rows (rv.b.h).
void norm_project_adapted(const RowView& rv, int R, const Norm& n, const Lin& w, int N, int H, bool fused,
                          const Adapters& l, int ldu) {
  if (l.in_rank <= 0) {
    norm_and_project(rv, R, n, w, N, H, fused);
    return;
  }
  const Launch& L = rv.L;
  if (fused && lin_i8_row_f32_takes(w, H, R, L)) fused = false;  // the GEMM reads the norm's float32 rows
  if (fused) rmsnorm_split(rv.b.x, H, n.w, n.offset, n.eps, R, H, L, w.q8_inputs(), rv.b.h, lin_hi_only(w));
  else rmsnorm(rv.b.x, H, n.w, n.offset, n.eps, rv.b.h, H, R, H, L.st);
  lora_begin(rv, l.down_in(), l.in_rank, rv.b.h, H, H, R, ldu, L);
  const Launch base = lora_base_launch(L, l.in_rank, R);
  if (fused) gemm_presplit(w, N, H, rv.b.proj, rv.ld_proj, R, false, base);
  else gemm(rv.b.h, H, w, N, H, rv.b.proj, rv.ld_proj, R, false, base);
}

namespace {
// After their linears' GEMMs: the adapters of `linears` linears from l.b[first] that read one input x [R][K], a their
// active a's stacked: u = x a^T, then each active one's y[.][y_col[i] + n] += b u (out[i] outputs).  A relative
// attention's (RelAttnBlock::lora), whose inputs are its own (q, gate and rel the q input's; k, v and o each its own).
void lora_after(const RowView& rv, const Adapters& l, LoraDownMat a, int first, int linears, const int* out,
                const int* y_col, const float* x, int K, float* y, int ldy, int R, int ldu) {
  int total_r = 0;
  for (int i = 0; i < linears; ++i) total_r += l.rank[first + i];
  if (total_r <= 0) return;
  const Launch& L = rv.L;
  lora_begin(rv, a, total_r, x, K, K, R, ldu, L);
  lora_ready(rv, a, total_r, x, K, K, R, ldu, L);
  lora_up_grouped(rv, l, first, linears, out, y_col, y, ldy, R, ldu, L);
}

// Stage whole 16-row Strata tiles in the unused activation buffer for contiguous copies to host memory.  With
// partial_tiles, a pass that starts or ends inside a tile is staged too: the staging holds whole tiles from the tile
// of the pass's first position, a tile the pass shares with positions it does not write takes its words from the
// host first, and the flush writes those positions' words back as they were.
bool stage_strata(const Pass& ps, const KvBuf& kb, int nkv, KvRef& kv, bool partial_tiles = false) {
  const RowView& rv = ps.v;
  const int R = ps.rows, pos = ps.s->position;
  if (ps.round || !rv.b.act || !kb.kq || kb.kq != kb.kq_host || kb.ring ||
      (!partial_tiles && (R < 16 || (R & 15) || (pos & 15))))
    return false;
  const int lead = pos & 15, tiles = (lead + R + 15) / 16;
  const size_t tile = size_t(16) * nkv * kb.words;
  const size_t grids = size_t(lead + R) * nkv, words = size_t(tiles) * tile;
  const size_t bytes = 2 * words * sizeof(uint32_t) + (kb.copy_hosted ? 2 * grids * sizeof(__half2) : 0);
  if (bytes > size_t(R) * rv.ld_act * sizeof(float)) return false;

  kv.kq = reinterpret_cast<uint32_t*>(rv.b.act);
  kv.vq = kv.kq + words;
  if (kb.copy_hosted) {
    kv.kqs = reinterpret_cast<__half2*>(kv.vq + words);
    kv.vqs = kv.kqs + grids;
  } else {  // The grids already live on the device.
    kv.kqs = kb.kqs + size_t(pos - lead) * nkv;
    kv.vqs = kb.vqs + size_t(pos - lead) * nkv;
  }
  const size_t woff = strata_words_at(pos, 0, nkv, kb.words);
  const auto from_host = [&](int t) {
    const size_t at = size_t(t) * tile;
    CK(cudaMemcpyAsync(kv.kq + at, kb.kq + woff + at, tile * sizeof(uint32_t), cudaMemcpyDefault, rv.L.st));
    CK(cudaMemcpyAsync(kv.vq + at, kb.vq + woff + at, tile * sizeof(uint32_t), cudaMemcpyDefault, rv.L.st));
  };
  const bool ends_inside = ((lead + R) & 15) != 0;
  if (lead) from_host(0);
  if (ends_inside && (tiles > 1 || !lead)) from_host(tiles - 1);
  return true;
}

void flush_strata(const Pass& ps, const KvBuf& kb, int nkv, const KvRef& kv) {
  const int lead = ps.s->position & 15, tiles = (lead + ps.rows + 15) / 16;
  const size_t grids = size_t(ps.rows) * nkv, bytes = size_t(tiles) * 16 * nkv * kb.words * sizeof(uint32_t);
  const size_t woff = strata_words_at(ps.s->position, 0, nkv, kb.words);
  cudaStream_t st = ps.v.L.st;
  CK(cudaMemcpyAsync(kb.kq + woff, kv.kq, bytes, cudaMemcpyDefault, st));
  CK(cudaMemcpyAsync(kb.vq + woff, kv.vq, bytes, cudaMemcpyDefault, st));
  if (kb.copy_hosted) {  // A position's own grid: the pass's positions alone.
    const size_t goff = size_t(ps.s->position) * nkv, at = size_t(lead) * nkv;
    CK(cudaMemcpyAsync(kb.kqs + goff, kv.kqs + at, grids * sizeof(__half2), cudaMemcpyDefault, st));
    CK(cudaMemcpyAsync(kb.vqs + goff, kv.vqs + at, grids * sizeof(__half2), cudaMemcpyDefault, st));
  }
}
}  // namespace

// A QSA layer's rows on its decode / narrow kernel (a round's, a narrow pass's and, under attention=split, those of a
// wide prompt pass that attn_layer gives the indexed path) ask for the tensor cores as a dense layer's do (rows_mma:
// rows_attention=mma; its part count, rows_attention_parts, or qsa_decode_tc_parts's default of 3); the float32
// kernel under attention=head.
int qsa_decode_tc(const Launch& L) {
  if (!opts(L).rows_mma || opts(L).attention == kAttnPerHead) return 0;
  return opts(L).rows_mma_parts ? opts(L).rows_mma_parts : -1;
}

void attn_in_project(const RowView& rv, const AttnBlock& a, int R, int ldu, bool fused) {
  const int H = a.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd;
  if (a.lora.in_rank > 0) {
    norm_project_adapted(rv, R, a.norm, a.w_in, a.n_in(), H, fused, a.lora, ldu);
    if (a.separate_gate) {
      const int k_cols = a.kv_shared ? 0 : nkv * hd;
      const int v_cols = (a.kv_shared || a.v_from_k) ? 0 : nkv * hd;
      const int out[4] = {nh * hd, k_cols, v_cols, nh * hd};  // q | k | v | gate
      lora_in_end(rv, a.lora, 4, out, rv.b.h, H, H, R, ldu, rv.L);
    } else {
      const int out[3] = {a.q_width(), nkv * hd, nkv * hd};  // q's covers the gate's rows (with one)
      lora_in_end(rv, a.lora, 3, out, rv.b.h, H, H, R, ldu, rv.L);
    }
  } else {
    norm_and_project(rv, R, a.norm, a.w_in, a.n_in(), H, fused);
  }
}

// Rotary and the K/V append at a round's positions, q into its rows: what attn_round_seq and qsa_round_seq attend
// with.  A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B) preps q alone, over what its source layer
// wrote this pass: no K/V heads and no cache to write.
static const KvBuf& attn_round_prep(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q,
                                    const Launch& L) {
  flyx_seq* s = ps.s;
  const KvBuf& kb = s->kv[size_t(a.kv)];
  const KvRef kv_write = a.kv_shared ? KvRef{} : kb.ref();
  attn_prep(proj, ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset, a.q_norm.eps, a.theta,
            a.rot, a.nh, a.kv_shared ? 0 : a.nkv, a.hd, ps.rows, s->P, kPosPosition, false, q, kv_write, L.st, 0,
            nullptr, 0, a.mrope(ps.pos_3d), a.qkv_b, nullptr, a.v_eps, a.rope, &L);
  return kb;
}

void attn_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q, float* out,
                    float* part, const Launch& L, bool split_q8, float* also) {
  flyx_seq* s = ps.s;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, R = ps.rows;
  cudaStream_t st = L.st;
  const KvBuf& kb = attn_round_prep(ps, a, proj, ld_proj, q, L);
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  if (ps.reads_cache(kb)) {
    const bool direct = s->reads_direct(kb, R, true);
    if (!direct) s->stage_before(kb, 0, R, st);
    const KvRef kv = direct ? kb.ref() : kb.staged();
    attention(q, kv, nh, nkv, hd, R, true, 0, a.scale, s->P, gate, ld_proj, out, nh * hd, part,
              round_splits(opts(L), nh, nkv, hd), L, 0, a.window, nullptr, a.sinks, FlashForms{}, split_q8, also);
    if (!direct) s->stage_after(kb, st);
  }
  if (ps.reads_copy(kb)) {
    // the copy's attention takes none of these (alloc_state keeps such caches exact)
    if (a.sinks || a.window || a.rope)
      throw std::logic_error("cuda: the low-bit copy of an attention with sinks, a window or proportional rotary");
    if (split_q8 || also)
      throw std::logic_error("cuda: low-bit copy attention does not stage 8-bit inputs or write also");
    strata_round_attention(ps, kb, nh, nkv, hd, a.scale, q, gate, ld_proj, out, part, L);
  }
}

// The tiles a round of a sequence's rows takes for its indexer's scores and for its attention.
static QsaPassTiling round_tiling(const Pass& ps, const SparseIndex& ix) {
  const flyx_seq* s = ps.s;
  const int cap_stride = s->cap / s->m->need.index_group + 1;
  return qsa_pass_tiling(cap_stride, s->index_tile, s->index_scores_bytes, s->index_selected_cap, ix.group,
                         s->position + ps.rows, false);
}

// Whether attn_layer runs a QSA round's indexer beside q|k|v's GEMM and the rotary (qsa_round_index_beside): a
// sequence's fused round of up to 16 rows (no tree, K/V on the device) whose index_in GEMM reads rows staged in 8 bits,
// all of them in one tile of scores and of the attention (indexed_attention's launches, in two streams).
static bool qsa_index_beside(const Pass& ps, const AttnBlock& a, const Launch& L, bool fused) {
  if (!fused || !ps.round || ps.batch || tree_of(ps) || ps.rows > FLYX_MAX_ROWS || a.index_state < 0 ||
      ps.s->kv[size_t(a.kv)].qsa_host() || !a.index_in.q8_inputs() ||
      (a.index_heads + 1) * a.index_dim > kSideColumns)
    return false;
  if (!(L.side && L.side->st && opts(L).side_stream && L.scratch && L.scratch->side_parts)) return false;
  const QsaPassTiling tiling = round_tiling(ps, sparse_index(a, ps.pos_3d));
  return tiling.score_tile >= ps.rows && tiling.attend_tile >= ps.rows;
}

// A QSA round's indexer on L.side's stream from the rows staged for the projections: index_in's GEMM (side_scratch:
// split sums of its own), the rows' index keys (qsa_write_index), their groups' scores and the ones each keeps into
// s->index_selected, which qsa_round_seq attends with after L.side->join.  indexed_attention's launches on the same
// inputs: the same bits.
static void qsa_round_index_beside(const Pass& ps, const AttnBlock& a, const Launch& L) {
  flyx_seq* s = ps.s;
  const int R = ps.rows, H = a.hidden, width = (a.index_heads + 1) * a.index_dim;
  const SparseIndex ix = sparse_index(a, ps.pos_3d);
  const QsaPassTiling tiling = round_tiling(ps, ix);
  const IndexCache cache = s->index_bufs.at(a.index_state).ref();
  const Scratch side_scr = side_scratch(*L.scratch);
  Launch on = L;
  on.st = L.side->st;
  on.scratch = &side_scr;
  on.side = nullptr;
  CK(cudaEventRecord(L.side->fork, L.st));
  CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
  gemm_presplit(a.index_in, width, H, ps.v.b.index_proj, width, R, false, on);
  qsa_write_index(ix, ps.v.b.index_proj, cache, R, s->P, nullptr, on.st, &on);
  qsa_score_and_select(ix, ps.v.b.index_proj, cache, 0, R, s->index_scores, tiling.stride, s->index_selected, s->P,
                       nullptr, on.st, false, s->index_select_scratch, &on);
  CK(cudaEventRecord(L.side->join, on.st));
}

bool qsa_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* index_proj, float* q,
                   float* out, float* part, const Launch& L, bool may_stage_q8, bool index_beside) {
  flyx_seq* s = ps.s;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, R = ps.rows;
  const KvBuf& kb = attn_round_prep(ps, a, proj, ld_proj, q, L);
  const SparseIndex ix = sparse_index(a, ps.pos_3d, index_proj, proj, ld_proj);
  const int splits = part ? qsa_decode_splits(ix.keep, ix.group, kQsaDecodeSplits) : 1;
  const bool stage_q8 = may_stage_q8 && splits > 1;
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  if (index_beside) {
    CK(cudaStreamWaitEvent(L.st, L.side->join, 0));
    qsa_selected_attention(ix, s->index_selected, q, kb.ref(), nh, nkv, hd, gate, ld_proj, out, 0, R, s->P, nullptr,
                           L.st, part, kQsaDecodeSplits, false, nullptr, {}, {}, qsa_decode_tc(L), &L, stage_q8, R);
    return stage_q8;
  }
  const QsaPassTiling tiling = round_tiling(ps, ix);
  indexed_attention(ix, index_proj, s->index_bufs.at(a.index_state).ref(), s->index_scores, tiling.stride,
                    s->index_selected, q, kb.ref(), nh, nkv, hd, gate, ld_proj, out, R, s->P, nullptr, L.st,
                    tiling.score_tile, part, kQsaDecodeSplits, false, s->index_select_scratch, nullptr,
                    qsa_decode_tc(L), tiling.attend_tile, &L, stage_q8);
  return stage_q8;
}

void attn_out_project(const RowView& rv, const AttnBlock& a, int R, int ldu, bool split) {
  const int H = a.hidden, w = a.nh * a.hd;
  const Launch& L = rv.L;
  if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
  const Launch base = lora_base_launch(L, a.lora.out_rank, R);
  if (a.post_norm.w) {  // Gemma's / Muse Glimmer's: o's output (and bias, adapter) into h, free here, normed and added to x
    if (a.body_only) throw std::logic_error("cuda: an attention body (body_only) with a norm after o");
    if (split) gemm_presplit(a.w_out, H, w, rv.b.h, H, R, false, base, a.o_b);
    else gemm(rv.b.act, w, a.w_out, H, w, rv.b.h, H, R, false, base, a.o_b);
    if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L, rv.b.h);
    norm_add(rv.b.x, H, rv.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, R, H, L.st);
  } else if (split) {  // the bias onto the residual after the GEMM's sums (in a Q8_0 pass, in its epilogue)
    gemm_presplit(a.w_out, H, w, rv.b.x, H, R, !a.body_only, base, a.o_b);
    if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L);
  } else {
    gemm(rv.b.act, w, a.w_out, H, w, rv.b.x, H, R, !a.body_only, base, a.o_b);
    if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L);
  }
}

namespace {
void attn_out_project_fused(const Pass& ps, const AttnBlock& a, int R, int ldu, bool split, bool fused) {
  const RowView& rv = ps.v;
  const int H = a.hidden, w = a.nh * a.hd;
  const Launch& L = rv.L;
  const Norm* next_norm = nullptr;
  bool next_q8 = false, next_hi_only = false;
  if (a.post_norm.w && !a.lora && !a.body_only &&
      next_sandwich_mlp_norm(ps, H, R, L, fused, &next_norm, &next_q8, &next_hi_only)) {
    if (split) gemm_presplit(a.w_out, H, w, rv.b.h, H, R, false, L, a.o_b);
    else gemm(rv.b.act, w, a.w_out, H, w, rv.b.h, H, R, false, L, a.o_b);
    norm_add_rmsnorm_split(rv.b.x, H, rv.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr,
                           next_norm->w, next_norm->offset, next_norm->eps, R, H, L, next_q8, nullptr, next_hi_only);
    ps.res->x_staged = true;
    ps.res->x_staged_q8 = next_q8;
    ps.res->x_staged_moe_q8 = false;
    return;
  }
  attn_out_project(rv, a, R, ldu, split);
}

}  // namespace

void attn_layer(const Pass& ps, const AttnBlock& a, bool fused) {
  const bool orig_fused = fused;
  const bool capturing = ps.capture && ps.capture->has_block(ps.cur_block);
  if (capturing) fused = false;
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int H = a.hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  const bool x16 = residual16(ps);
  // Adapters read float32 rows (lora_down_rows: a row's bits whatever the rows, and a wide round's attention writes
  // float32 rows, not the staged ones): the fused producer writes them beside its staged ones (rv.b.h), the attention
  // its output in float32 (rv.b.act), which the out projection's GEMM stages.
  const int ldu = s->m->need.lora;
  bool index_proj_done = false, index_beside = false;
  if (a.body_only) {
    const bool staged = fused && ps.res && ps.res->x_staged && ps.res->x_staged_q8 == a.w_in.q8_inputs() &&
                        can_stage_lin(a.w_in, H, R, L);
    const bool staged_pass = a.w_in.q8_inputs() && x_staged_pass_q8(ps, fused, L);  // by the HC MIX before
    const bool staged_ix = a.index_state >= 0 && a.index_mode == FLYX_INDEX_QSA &&
                           ((staged && ps.res->x_staged_q8 == a.index_in.q8_inputs() &&
                             can_stage_lin(a.index_in, H, R, L)) ||
                            (staged_pass && a.index_in.q8_inputs()));
    if (ps.res) {
      ps.res->x_staged = false;
      ps.res->x_staged_moe_q8 = false;
    }
    // A round's indexer from the staged rows on the side stream, q|k|v's GEMM beside it on L's alone (its narrow runs
    // too, gemm_blocks_staged_runs: the side stream is the indexer's until qsa_round_seq joins it).
    index_beside = staged_ix && qsa_index_beside(ps, a, L, fused);
    if (index_beside) qsa_round_index_beside(ps, a, L);
    Launch on_main = L;
    if (index_beside) on_main.side = nullptr;
    if (staged || staged_pass) gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, on_main);
    else gemm(rv.b.x, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, on_main);
    if (staged_ix && !index_beside) {
      const int width = (a.index_heads + 1) * a.index_dim;
      gemm_presplit(a.index_in, width, H, rv.b.index_proj, width, R, false, L);
    }
    index_proj_done = staged_ix;
  } else if (x16) {
    if (!fused) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
    if (norm_a4(a.w_in, H, R, L)) {  // q|k|v's GEMM alone reads the norm's rows: in NVFP4, as it reads them
      gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, norm_a4_rows(x16_of(rv), H, a.norm, R, H, L));
    } else {
      rmsnorm_split(x16_of(rv), H, a.norm.w, a.norm.offset, a.norm.eps, R, H, L, a.w_in.q8_inputs());
      gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    }
  } else if (fused && ps.res && ps.res->normed == &a && !a.lora) {
    // the node before wrote the norm's staged rows (moe_layer or sandwich post_norm fusion)
    gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
  } else if (capturing) {
    rmsnorm(rv.b.x, H, a.norm.w, a.norm.offset, a.norm.eps, rv.b.h, H, R, H, st);
    if (a.lora.in_rank > 0) {
      lora_begin(rv, a.lora.down_in(), a.lora.in_rank, rv.b.h, H, H, R, ldu, L);
      gemm(rv.b.h, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, lora_base_launch(L, a.lora.in_rank, R));
      if (a.separate_gate) {
        const int k_cols = a.kv_shared ? 0 : nkv * hd;
        const int v_cols = (a.kv_shared || a.v_from_k) ? 0 : nkv * hd;
        const int out[4] = {nh * hd, k_cols, v_cols, nh * hd};  // q | k | v | gate
        lora_in_end(rv, a.lora, 4, out, rv.b.h, H, H, R, ldu, L);
      } else {
        const int out[3] = {a.q_width(), nkv * hd, nkv * hd};
        lora_in_end(rv, a.lora, 3, out, rv.b.h, H, H, R, ldu, L);
      }
    } else {
      gemm(rv.b.h, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    }
  } else {
    attn_in_project(rv, a, R, ldu, fused);
  }
  if (ps.res) ps.res->clear_staged();
  if (capturing) {
    const float* in_src = a.body_only ? rv.b.x : rv.b.h;
    capture_gather(ps, FLYX_PROJ_ATTN_Q, false, in_src, H, 0, H);
    if (!a.kv_shared) {
      capture_gather(ps, FLYX_PROJ_ATTN_K, false, in_src, H, 0, H);
      if (!a.v_from_k) capture_gather(ps, FLYX_PROJ_ATTN_V, false, in_src, H, 0, H);
    }
    if (a.gate) capture_gather(ps, FLYX_PROJ_ATTN_GATE, false, in_src, H, 0, H);
    capture_gather(ps, FLYX_PROJ_ATTN_Q, true, rv.b.proj, rv.ld_proj, 0, nh * hd, a.qkv_b);
    if (a.gate) capture_gather(ps, FLYX_PROJ_ATTN_GATE, true, rv.b.proj, rv.ld_proj, a.gate_off(), nh * hd);
    if (!a.kv_shared) {
      capture_gather(ps, FLYX_PROJ_ATTN_K, true, rv.b.proj, rv.ld_proj, a.k_off(), nkv * hd, a.qkv_b);
      if (!a.v_from_k) capture_gather(ps, FLYX_PROJ_ATTN_V, true, rv.b.proj, rv.ld_proj, a.v_off(), nkv * hd, a.qkv_b);
    }
  }
  // A QSA indexer reads the input the projections read: a body's mixed rows (below), else the normed residual,
  // projected here: h, which the generic producer normalizes into, is a prefill pass's qbuf too (state.cpp's slot B),
  // free only until the queries are prepared.  A DSA indexer's inputs, here for both.
  if (a.dsa()) {
    dsa_inputs(rv, a, rv.b.x, R);
    index_proj_done = true;
  } else if (a.index_state >= 0 && !a.body_only) {
    const int width = (a.index_heads + 1) * a.index_dim;
    norm_project(rv.b.x, rv.b.h, rv.b.index_proj, width, R, a.norm, a.index_in, width, H, L, orig_fused);
  }
  // (a round of several sequences: the rest in regions/batch_hc.cpp)
  if (ps.batch) return attn_seqs(ps, a, fused, index_proj_done);
  const KvBuf& kb = s->kv[size_t(a.kv)];
  const TreeRows* tree = tree_of(ps);
  // Plain non-indexed rounds of up to FLYX_MAX_ROWS rows share the exact per-sequence round attention + output helper
  // with batch.cpp's attn_rows(), keeping solo and batched decode bit-identical (Gate 4).
  if (ps.round && !tree && a.index_state < 0 && !kb.qsa_host() && R <= FLYX_MAX_ROWS) {
    const bool split_q8 = fused && !ps.reads_copy(kb) && a.w_out.q8_inputs() && hd % 32 == 0 &&
                          can_stage_lin(a.w_out, nh * hd, R, L) && !lin_i8_row_f32_takes(a.w_out, nh * hd, R, L);
    const bool split =
        (fused && !a.w_out.q8_inputs() && (!a.lora || (!ps.reads_copy(kb) && can_stage_lin(a.w_out, nh * hd, R, L)))) ||
        split_q8;
    float* const also = split && a.lora.out_rank > 0 ? rv.b.act : nullptr;
    attn_round_seq(ps, a, rv.b.proj, rv.ld_proj, rv.b.qbuf, split ? nullptr : rv.b.act, rv.b.part, L, split_q8, also);
    attn_out_project_fused(ps, a, R, ldu, split, fused);
    return;
  }
  // A QSA (or DSA) layer's round over K/V on the device: the launches of batch_hc.cpp's attn_seqs for a sequence's
  // rows.
  if (ps.round && !tree && a.index_state >= 0 && !kb.qsa_host()) {
    if (a.body_only && !index_proj_done) {
      const int width = (a.index_heads + 1) * a.index_dim;
      gemm(rv.b.x, H, a.index_in, width, H, rv.b.index_proj, width, R, false, L);
    }
    const bool may_stage_q8 = fused && !a.lora && a.w_out.q8_inputs() && hd % 32 == 0 && hd <= 256 &&
                              can_stage_lin(a.w_out, nh * hd, R, L);
    if (qsa_round_seq(ps, a, rv.b.proj, rv.ld_proj, rv.b.index_proj, rv.b.qbuf, rv.b.act, rv.b.part, L,
                      may_stage_q8, index_beside))
      gemm_presplit(a.w_out, H, nh * hd, rv.b.x, H, R, !a.body_only, L, a.o_b);
    else
      gemm(rv.b.act, nh * hd, a.w_out, H, nh * hd, rv.b.x, H, R, !a.body_only, L, a.o_b);
    return;
  }
  // A prompt pass of more rows than the cache's sliding-window ring holds past its window (a temporary plan's) writes
  // and attends through the plan's pass ring: the window before it copied in, the rows the ring keeps copied back
  // after the attention (window_pass_ring).  A block reading another's K/V reads its source's pass ring as it does
  // the source's cache.
  const KvRef pass_ring = ps.round || tree ? KvRef{} : window_pass_ring(s, rv.b, a.kv, R);
  const bool through_pass_ring = pass_ring.k != nullptr;
  // A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B) preps q alone, over what its source layer wrote
  // this pass: no K/V heads and no cache to write (the bind gives it no k norm, bias or v norm either)
  KvRef kv = a.kv_shared ? KvRef{} : through_pass_ring ? pass_ring : kb.ref();
  if (through_pass_ring && !a.kv_shared) window_pass_ring_begin(s, a.kv, pass_ring, R, st);
  const bool use_stage = !a.kv_shared && !tree && !through_pass_ring && stage_strata(ps, kb, nkv, kv);
  // A QSA layer's K/V in host memory: the positions before a pass are there before its rows take their ring cells
  // (a round's rows before a prompt pass among them); a prompt pass's rows, final once written, go there after, by
  // copies on the session's copy stream (beside the pass's work; joined when the pass ends, prefill_ex).  With
  // a packed qsa_host_store the ring stays exact: host memory and the groups qsa_prepare fetches for [sink, q - W) are
  // rounded.
  const QsaCache* qsa = kb.qsa_host() ? &kb.qsa : nullptr;
  const bool qsa_copies = qsa && !ps.round && s->qsa_side.st;
  // In a multi-sub-pass layer-major prefill (ps.sub > 0), sub-pass j - 1 dispatched async encode/D2H for this same
  // hosted-QSA layer onto s->qsa_side.st (and a shared-KV consumer reads a prior layer's host store). Join
  // s->qsa_side.st onto compute stream st before writing new ring cells in attn_prep or fetching committed groups from
  // host_k/host_v in qsa_prepare (device event wait, zero CPU stall; never during graph capture because !ps.round).
  if (qsa && !ps.round && (ps.sub > 0 || a.kv_shared) && s->qsa_copying) {
    CK(cudaEventRecord(s->qsa_side.join, s->qsa_side.st));
    CK(cudaStreamWaitEvent(st, s->qsa_side.join, 0));
    s->qsa_copying = false;
  }
  if (qsa) qsa_flush(*qsa, kv, s->P, 0, qsa_copies ? R : 0, st);
  // A pass's attention on the kernel for heads of 64 on binary16 caches (gpt-oss's) makes q from the projection's rows
  // itself, by the rows' rotary factors attn_prep leaves in qbuf, and writes the out projection's 8-bit rows itself
  // (FlashForms).  RTX PRO 6000, gpt-oss-20b, a 16K-token prompt's layer on 8192 rows: attn_prep 24 us leaving the
  // factors against 229 writing q (k_attn_prep), no k_stage_q8 (85 us), the attention 4.74 ms against 4.90 reading q
  // and writing float32 rows.
  const bool forms_take =
      fused && !ps.round && a.index_state < 0 && attention_takes_forms(kb.ref(), hd, R, a.window, L);
  FlashForms forms;
  if (attn_prep(rv.b.proj, rv.ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset,
                a.q_norm.eps, a.theta, a.rot, nh, a.kv_shared ? 0 : nkv, hd, R, s->P, kPosPosition, false, rv.b.qbuf,
                kv, st, 0, tree, use_stage ? s->position : 0, a.mrope(ps.pos_3d), a.qkv_b,
                forms_take && !a.kv_shared ? rv.b.qbuf : nullptr, a.v_eps, a.rope, &L)) {
    forms.cs = rv.b.qbuf;
    forms.q_bias = a.qkv_b;
    forms.ld_q = rv.ld_proj;
  }
  const float* q_rows = forms.cs ? rv.b.proj : rv.b.qbuf;
  if (qsa_copies) {
    CK(cudaEventRecord(s->qsa_side.fork, st));
    CK(cudaStreamWaitEvent(s->qsa_side.st, s->qsa_side.fork, 0));
    if (qsa->packed_host()) {
      const int step = std::max(1, s->qsa_enc_cap);
      for (int off = 0; off < R; off += step) {
        const int lo = s->position + off, hi = std::min(s->position + R, lo + step);
        qsa_encode(*qsa, kv, s->qsa_enc_k, s->qsa_enc_v, lo, hi, s->qsa_side.st);
        s->qsa_copy_packed(*qsa, kv, lo, hi, s->qsa_side.st);
      }
    } else {
      s->qsa_copy(*qsa, kv, s->position, s->position + R, true, s->qsa_side.st);
    }
    s->qsa_copying = true;
  } else if (qsa && !ps.round) {
    qsa_flush(*qsa, kv, s->P, R, 0, st);
  }
  if (use_stage) flush_strata(ps, kb, nkv, kv);
  if (a.index_state >= 0) {
    const int width = (a.index_heads + 1) * a.index_dim;
    if (a.body_only && !index_proj_done) gemm(rv.b.x, H, a.index_in, width, H, rv.b.index_proj, width, R, false, L);
    SparseIndex ix = sparse_index(a, ps.pos_3d, rv.b.index_proj, rv.b.proj, rv.ld_proj);
    const IndexCache cache = s->index_bufs.at(a.index_state).ref();
    // A prompt pass's rows that see no more groups than the layer keeps attend to every position before them: the
    // causal attention a layer without an indexer runs in a pass of R rows, their index keys written for the rows
    // after them.  The kernel is the pass's, never by how many of its rows are such (numerics.md: K): a pass of more
    // than a round's rows takes the tensor cores where attention() would give it them, else attention() as for R; a
    // pass of a round's rows or fewer computes as a round, its rows all QSA as a round's (the device keeps their
    // positions), whatever they see.
    const int keep = a.budget / a.group;
    // A scaled (FP8/NVFP4) cache whose shape the causal kernels do not take (Flash-Next's 12 query heads a K/V head)
    // runs every row of its passes through the indexed path, whatever the pass: still the pass's kernel (the wide
    // pass's tensor cores, a round's split-K), never its rows'.
    const bool causal = !kb.ks || (kb.fmt == kv_storage::KvFormat::nvfp4
                                       ? kv_nvfp4_supported(opts(L), nh, nkv, hd)
                                       : kv_fp8_supported(opts(L), nh, nkv, hd));
    const bool wide = !ps.round && !tree && R > FLYX_MAX_ROWS;
    const int dense = wide && causal ? std::clamp((keep + 1) * a.group - 1 - s->position, 0, R) : 0;
    if (dense > 0) {
      index_keys(ix, rv.b.index_proj, cache, dense, s->P, st);
      const float scale = 1.f / std::sqrt(float(hd));
      const float* gate = a.gate ? rv.b.proj + a.gate_off() : nullptr;
      const bool tensor_cores = !L.round_rows && opts(L).attention != kAttnSplit;
      if (!tensor_cores || !attention_flash(rv.b.qbuf, kb.ref(), nh, nkv, hd, dense, scale, s->P, gate, rv.ld_proj,
                                            rv.b.act, nh * hd, L))
        attention_split(rv.b.qbuf, kb.ref(), nh, nkv, hd, dense, true, 0, scale, s->P, gate, rv.ld_proj, rv.b.act,
                        nh * hd, rv.b.part, kPrefillSplits, L);
    }
    bool qsa_stage_q8 = false;
    if (dense < R) {
      const DevParams* P = s->P;
      if (dense > 0) {
        shift_params(s->P, s->P_shift, dense, st);
        P = s->P_shift;
        if (ix.rope.pos_3d) ix.rope.pos_3d += 3 * dense;
        if (ix.w) ix.w += size_t(dense) * ix.ldw;  // DSA: the rows' head weights and keys as proj's
        if (ix.key) ix.key += size_t(dense) * ix.ldk;
      }
      const size_t q_row = size_t(nh) * hd;
      const bool prefill_tc = wide && opts(L).attention != kAttnSplit;
      const int max_splits = prefill_tc ? 1 : kQsaDecodeSplits;
      const int decode_tc = prefill_tc ? 0 : qsa_decode_tc(L);
      const int qsa_splits = rv.b.part ? qsa_decode_splits(ix.keep, ix.group, max_splits) : 1;
      qsa_stage_q8 = fused && ps.round && !prefill_tc && dense == 0 && !a.lora && a.w_out.q8_inputs() && hd % 32 == 0 &&
                     hd <= 256 && qsa_splits > 1 && can_stage_lin(a.w_out, nh * hd, R, L);
      // A prompt pass's rows on the tensor cores in 8 bits for an out projection that takes them, as its GEMM would
      // stage them (k_stage_q8's bits): the BlockUnion kernel writes them in its epilogue, never the float32 rows.
      // Not where gemm takes the projection's float32 rows to per-row INT8 (lin_i8_row_f32_takes), other bits than
      // k_stage_q8's.
      if (fused && prefill_tc && dense == 0 && !a.lora && a.w_out.q8_inputs() && hd % 32 == 0 &&
          (hd == 32 || hd == 64 || hd == 128 || hd == 256) && R > FLYX_MAX_ROWS &&
          !lin_i8_row_f32_takes(a.w_out, nh * hd, R, L) &&
          L.scratch && size_t(R) * nh * hd <= L.scratch->dispatch_abuf_cap())
        qsa_stage_q8 = true;
      // A round's launches are programmatic dependents; a prompt pass's tensor-core kernels take L for its options
      // and its 8-bit rows only (launched in order on st).
      const Launch* qsa_L = ps.round || prefill_tc ? &L : nullptr;
      // A prompt pass's selections are in its workspace, every row's (its attention one launch); a round's are the
      // session's.
      int* const selected = ps.round ? s->index_selected : rv.b.index_selected;
      if (!selected) throw std::logic_error("cuda: a prompt pass without its indexer's selections in the workspace");
      const int cap_stride = s->cap / s->m->need.index_group + 1;
      const QsaPassTiling tiling = qsa_pass_tiling(cap_stride, s->index_tile, s->index_scores_bytes,
                                                   ps.round ? s->index_selected_cap : R, ix.group, s->position + R,
                                                   !ps.round && !tree && !s->capture_only);
      if (dense == 0 && qsa && !tree && s->qsa_stage_matches(a.kv)) {
        const int slot = s->qsa_stage_slot();
        const int stage_hi =
            (qsa->host_store && R > qsa->exact_window) ? std::max(s->position, s->position + R - qsa->exact_window) : s->position;
        QsaExactWindow ew{};
        if (qsa->host_store) {
          ew.sink = qsa->sink;
          ew.window = qsa->exact_window;
          ew.host_store = qsa->host_store;
        }
        qsa_write_index(ix, rv.b.index_proj, cache, R, P, nullptr, st);
        qsa_stage_map(s->m->qsa_stage_map, qsa->sink, stage_hi, a.group, st);
        qsa_score_and_select(ix, rv.b.index_proj, cache, 0, R, s->index_scores, tiling.stride, selected, P, nullptr, st,
                             prefill_tc, s->index_select_scratch, qsa_L, tiling.score_tile);
        s->qsa_stage_wait(st);
        if (stage_hi > s->position)
          qsa_stage_round(*qsa, s->m->qsa_stage_kv[slot], kv, s->position, stage_hi, st);
        qsa_selected_attention(ix, selected, rv.b.qbuf, kv, nh, nkv, hd, a.gate ? rv.b.proj + a.gate_off() : nullptr,
                               rv.ld_proj, rv.b.act, 0, R, P, nullptr, st, rv.b.part, max_splits, prefill_tc,
                               s->m->qsa_stage_map, s->m->qsa_stage_kv[slot], ew, decode_tc, qsa_L, qsa_stage_q8, R);
        s->qsa_stage_after(st);
      } else {
        indexed_attention(ix, rv.b.index_proj + size_t(dense) * width, cache, s->index_scores, tiling.stride,
                          selected, rv.b.qbuf + dense * q_row, kv, nh, nkv, hd,
                          a.gate ? rv.b.proj + size_t(dense) * rv.ld_proj + a.gate_off() : nullptr, rv.ld_proj,
                          rv.b.act + dense * q_row, R - dense, P, tree, st, tiling.score_tile, rv.b.part, max_splits,
                          prefill_tc, s->index_select_scratch, qsa, decode_tc, tiling.attend_tile, qsa_L,
                          qsa_stage_q8);
      }
    }
    if (capturing) {
      capture_gather(ps, FLYX_PROJ_ATTN_O, false, rv.b.act, nh * hd, 0, nh * hd);
      gemm(rv.b.act, nh * hd, a.w_out, H, nh * hd, rv.b.x, H, R, !a.body_only, L, a.o_b);
      if (ps.capture->wants_out(ps.cur_block, FLYX_PROJ_ATTN_O)) {
        if (a.body_only) {
          capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.x, H, 0, H);
        } else {
          gemm(rv.b.act, nh * hd, a.w_out, H, nh * hd, rv.b.h, H, R, false, L, a.o_b);
          capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.h, H, 0, H);
        }
      }
      return;
    }
    if (qsa_stage_q8) gemm_presplit(a.w_out, H, nh * hd, rv.b.x, H, R, !a.body_only, L, a.o_b);
    else gemm(rv.b.act, nh * hd, a.w_out, H, nh * hd, rv.b.x, H, R, !a.body_only, L, a.o_b);
    return;
  }
  // The attention writes the out projection's input itself where split_out puts it: for weights that take no 8-bit
  // inputs (a round's three bf16 parts, a pass's rows in bf16 or, where the scratch keeps them for NVFP4 inputs, in
  // float32; at head dim 512 a pass of more than 16 rows only where the tensor-core kernel takes it, since attention()
  // slices the others 16 rows at a time on the split kernel, option attention=split or a sliding window over a cache
  // that keeps first positions for good, each slice its float32 rows), in 8 bits for those that do where it takes
  // FlashForms and the GEMM would stage them (not where it takes float32 rows to per-row INT8); else float32 rows,
  // which the out projection's GEMM stages.
  forms.q8 = forms_take && !a.lora && a.w_out.q8_inputs() && !lin_i8_row_f32_takes(a.w_out, nh * hd, R, L);
  const bool split_q8 = fused && ps.round && !ps.reads_copy(kb) && a.w_out.q8_inputs() && hd % 32 == 0 &&
                        can_stage_lin(a.w_out, nh * hd, R, L) && !lin_i8_row_f32_takes(a.w_out, nh * hd, R, L);
  const bool split =
      (fused && !a.w_out.q8_inputs() &&
       (!a.lora || (ps.round && !ps.reads_copy(kb) && can_stage_lin(a.w_out, nh * hd, R, L))) &&
       (R <= FLYX_MAX_ROWS || attention_head_dim(hd) || attention_flash_takes(kb.ref(), hd, R, a.window, L))) ||
      forms.q8 || split_q8;
  float* const also = split && a.lora.out_rank > 0 ? rv.b.act : nullptr;
  if (ps.reads_cache(kb)) {
    if (const int windows = ps.round ? 0 : s->windows(kb, R)) {
      attn_windows(ps, a, kb, windows, q_rows, split ? nullptr : rv.b.act, nh * hd, forms);
    } else {
      // The positions in host memory through the stagings, the rows just written among them; a small
      // pass past them, where they are (0074).
      const bool direct = s->reads_direct(kb, R, ps.round);
      if (!direct) s->stage_before(kb, 0, R, st);
      const KvRef kv = through_pass_ring ? pass_ring : direct ? kb.ref() : kb.staged();
      const float scale = a.scale;
      const float* gate = a.gate ? rv.b.proj + a.gate_off() : nullptr;
      float* out = split ? nullptr : rv.b.act;
      bool split_prefill = false;
      const auto& options = opts(L);
      if (!ps.round && !L.round_rows && !tree && R > FLYX_MAX_ROWS && !kb.vk && kv.fp8() && !kv.ring &&
          !a.window && !a.sinks && options.attention != kAttnSplit) {
        // The reduction's K cuts belong to the enclosing pass. Splitting the query rows for execution cannot
        // change the prefix or the split count used to compute any row of that pass.
        const int rows = ps.enclosing_rows ? ps.enclosing_rows : R;
        const int prefix = ps.enclosing_rows ? ps.enclosing_position : s->position;
        const auto config = flash_gqa_split_config(options.tuning, nh, nkv, hd, rows, prefix, s->m->max_ctx);
        if (config.splits >= 2) {
          if (attention_partial_floats(R, nh, hd, config.splits) > rv.b.part_cap_floats)
            throw std::logic_error("cuda: the prefill attention split exceeds its workspace");
          split_prefill = attention_flash_gqa_split(q_rows, kv, nh, nkv, hd, R, prefix, config.splits, scale, s->P,
                                                    gate, rv.ld_proj, out, nh * hd, rv.b.part, L);
        }
      }
      if (!split_prefill)
        attention(q_rows, kv, nh, nkv, hd, R, true, 0, scale, s->P, gate, rv.ld_proj, out, nh * hd, rv.b.part,
                  ps.round ? round_splits(opts(L), nh, nkv, hd) : kPrefillSplits, L, 0, a.window, tree, a.sinks,
                  forms, split_q8, also);
      if (!direct) s->stage_after(kb, st);
    }
  }
  if (through_pass_ring && !a.kv_shared) window_pass_ring_end(s, a.kv, pass_ring, R, st);
  // A round reads the low-bit copy, a few positions the cache; about the switch, its rows replace
  // exact attention's at the switch and past it.
  if (ps.reads_copy(kb)) {
    // the copy's attention takes none of these (alloc_state keeps such caches exact)
    if (a.sinks || a.window || a.rope)
      throw std::logic_error("cuda: the low-bit copy of an attention with sinks, a window or proportional rotary");
    strata_round_attention(ps, kb, nh, nkv, hd, a.scale, rv.b.qbuf, a.gate ? rv.b.proj + a.gate_off() : nullptr,
                           rv.ld_proj, split ? nullptr : rv.b.act, rv.b.part, L);
  }
  if (capturing) {
    const int w = nh * hd;
    capture_gather(ps, FLYX_PROJ_ATTN_O, false, rv.b.act, w, 0, w);
    const bool want_out = ps.capture->wants_out(ps.cur_block, FLYX_PROJ_ATTN_O);
    const Launch base = lora_base_launch(L, a.lora.out_rank, R);
    if (a.post_norm.w) {
      if (a.body_only) throw std::logic_error("cuda: an attention body (body_only) with a norm after o");
      if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
      gemm(rv.b.act, w, a.w_out, H, w, rv.b.h, H, R, false, base, a.o_b);
      if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L, rv.b.h);
      if (want_out) capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.h, H, 0, H);
      norm_add(rv.b.x, H, rv.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, R, H, st);
    } else if (residual16_pass(ps)) {
      if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
      gemm(rv.b.act, w, a.w_out, H, w, rv.b.h, H, R, false, base);
      if (!a.o_b && !a.lora) {
        if (want_out) capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.h, H, 0, H);
        add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
      } else {
        add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
        if (a.o_b) add_bias(rv.b.x, H, a.o_b, R, H, st);
        if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L);
        if (want_out) {
          if (a.o_b) add_bias(rv.b.h, H, a.o_b, R, H, st);
          if (a.lora.out_rank > 0) {
            lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
            lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L, rv.b.h);
          }
          capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.h, H, 0, H);
        }
      }
    } else if (a.body_only) {
      if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
      gemm(rv.b.act, w, a.w_out, H, w, rv.b.x, H, R, false, base, a.o_b);
      if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L);
      if (want_out) capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.x, H, 0, H);
    } else {
      if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
      gemm(rv.b.act, w, a.w_out, H, w, rv.b.x, H, R, true, base, a.o_b);
      if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L);
      if (want_out) {
        if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, w, w, R, ldu, L);
        gemm(rv.b.act, w, a.w_out, H, w, rv.b.h, H, R, false, base, a.o_b);
        if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, w, w, H, R, ldu, L, rv.b.h);
        capture_gather(ps, FLYX_PROJ_ATTN_O, true, rv.b.h, H, 0, H);
      }
    }
    return;
  }
  if (x16) {
    if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, nh * hd, nh * hd, R, ldu, L);
    if (a.o_b) throw std::logic_error("cuda: a bf16 residual's out projection with a bias");
    if (!split || !gemm_staged_bf16(a.w_out.q, a.w_out.s, a.w_out.rs, H, nh * hd, x16_of(rv), H, R,
                                    lora_base_launch(L, a.lora.out_rank, R), true))
      throw std::logic_error("cuda: a bf16 residual's out projection is a W4A4 GEMM");
    if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, nh * hd, nh * hd, H, R, ldu, L);
  } else if (!a.post_norm.w && !split && residual16_pass(ps)) {
    // fusion=0: as gemm_staged_bf16 adds it; h (H wide; qbuf in a pass) is free here
    if (a.lora.out_rank > 0) lora_begin(rv, a.lora.down_out(), a.lora.out_rank, rv.b.act, nh * hd, nh * hd, R, ldu, L);
    gemm(rv.b.act, nh * hd, a.w_out, H, nh * hd, rv.b.h, H, R, false, lora_base_launch(L, a.lora.out_rank, R));
    add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
    if (a.o_b) add_bias(rv.b.x, H, a.o_b, R, H, st);
    if (a.lora.out_rank > 0) lora_out_end(rv, a.lora, a.out_lora_index(), rv.b.act, nh * hd, nh * hd, H, R, ldu, L);
  } else {
    attn_out_project_fused(ps, a, R, ldu, split, fused);
  }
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

namespace {

// A block's loop gate controllers run in two ways (ops/attnres/ref.h loop_control).  Rounds, and the passes of
// FLYX_MAX_ROWS rows or fewer that compute as rounds, read the exact weights, all of a block's
// controllers in two launches (loop_control).  A prefill pass of more rows runs them as linears on tensor cores from
// bf16 inputs, a block's together where apply_loop_ctrls takes them, else each by apply_loop_ctrl, as its other bf16
// linears run there: the two agree within tolerance (docs/design/numerics.md, "Not promised"), and the float32
// controllers would cost such a pass more than its bf16 linears do.
bool loop_as_round(const Pass& ps) { return ps.round || ps.rows <= FLYX_MAX_ROWS; }

// The same weights, offset and epsilon bit for bit: the same rows of the same input.
bool same_norm(const Norm& a, const Norm& b) {
  return a.w == b.w && std::bit_cast<uint32_t>(a.offset) == std::bit_cast<uint32_t>(b.offset) &&
         std::bit_cast<uint32_t>(a.eps) == std::bit_cast<uint32_t>(b.eps);
}

LoopGate loop_gate(const LoopWeights& w, const float* cur, const float* msg, float* out) {
  return {cur, msg, w.down.round, w.gain.round, w.forget.round, out};
}

bool can_bf16_presplit(const Lin& w, int rows, int K, const Launch& L) {
  return rows > 16 && !L.round_rows && !opts(L).row_gemms && (K % 32) == 0 && !w.packed() && !w.q && w.w &&
         !w.f32_inputs && L.scratch && !L.scratch->af32 && L.scratch->abuf &&
         size_t(rows) * size_t(K) <= L.scratch->dispatch_abuf_cap();
}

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
                          const Launch& L, bf16* abuf = nullptr) {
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

// The ShortConv of the pass's rows x (ldx apart; C channels from ch_off of ShortConv state `sconv`; dyn: a global
// layer's taps, n_heads x conv a row) into out, through the sequence's window and replay: a prompt pass writes the
// window it reads (fast: shortconv_pass's kernel of option prefill_proj_fuse), plain decoding the next window, a
// round with drafts the replay.  A round of several sequences: each one's rows through its own (shortconv_seqs,
// regions/batch_rel.cpp), in one launch for all of them (one_launch: the convolution a fused layer left pending,
// flush_pending_post_conv) or a launch a sequence.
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

// The fused sublayer boundary of a round's rows (shortconv_res_mix_norm: the pending ShortConv `sc` of state `sconv`,
// the residual's step from x_src to x_dst, the bank's push, the mix by `queries` and the norm).  A round of several
// sequences: each one's rows through its own window and replay (sublayer_seqs, regions/batch_rel.cpp).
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

// Byte ranges asked of L2 on a side stream, from the end of the kernels this pass has launched so far, beside the
// ones it launches next; the side stream rejoins the main stream at the end of this pass (forward_nodes,
// forward_layer_major).  On the expert stream (l2_warm), or with ahead on the ahead stream from `blocks` blocks of
// threads at once: weights asked of L2 ahead of the launch that reads them (blocks_ahead).  false: nothing asked (no
// such stream: for the ahead stream a GPU before sm_90, or a model none of whose weights the GPU's table or the
// options give blocks to ask from, build_seq; no blocks given; a pass that is not on its sequence's own stream).  A
// sequence's own round asks whatever else the device runs: beside other sequences' rounds the bus has less idle time
// for the requests.
static ExpertGroupTable group_table(const MoeBlock& f, const ExpertMat& w, const PagedProjectionPlanes& planes) {
  ExpertGroupTable t = expert_group_table(f.paged_group_bases_dev, f.paged_group_experts, f.paged_has_rs, w, planes);
  // (every projection's scales an expert lie ahead of the down planes: paged_group_offsets)
  const uint32_t part = &planes == &f.paged_dn ? kExpertAheadDue | kExpertDownDue : kExpertAheadDue;
  if (const auto* c = f.paged_cache) t.arrivals = {c->due, &c->visit->chunks, f.paged_group_hosts_dev, part};
  return t;
}
static bool warm_side(const Pass& ps, const L2Ranges& r, bool ahead = false, int blocks = 0) {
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

// A linear's round weights (Lin::round) of n values: binary16 or float32.
static void add_round(L2Ranges& r, const Lin& w, size_t n) {
  if (w.round.b16) r.add(w.round.b16, n * 2);
  else r.add(w.round.f32, n * 4);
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

namespace {
// A pass's streams in bf16 (ResState::hc_wide16): RowBufs::hc_wide's bytes as [rows][streams][hidden] bf16 values.
bf16* wide16_of(const RowBufs& b) { return reinterpret_cast<bf16*>(b.hc_wide); }
bool wide16(const Pass& ps) { return ps.res && ps.res->hc_wide16; }

// Whether a pass keeps its hyper-connection streams in bf16 from its FLYX_HC_EXPAND on: a prefill pass of more
// than FLYX_MAX_ROWS rows of its own (no round, no layer-major sub-pass, no round_rows bits) whose model and plan
// read the streams only through the bf16 launchers (plan_takes_hc_wide16), under option hc_wide16.  Every row of such a
// pass rounds the streams the same way, whatever drafter the session has.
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

// Whether an HC READ also leaves its rows where the first GEMM on x of the body right after it reads them
// (HcRead::stage; q8: in 8 bits), as the MIX does (hc_up_mix's stage_lin, the pass kernels' stage_x), in the same step
// (a round's next node): up to FLYX_MAX_ROWS rows where that GEMM takes them staged (can_stage_lin, the consumers'
// `staged`), a prefill pass's more in 8 bits where a GDN or an attention reads them so (next_reads_pass_q8,
// x_staged_pass_q8).  Never an MoE's rows: moe_layer stages its own.
bool hc_read_stages(const Pass& ps, int H, int R, const Launch& L, bool* q8) {
  if (!ps.res || !ps.next_block || !ps.next_fused || !(ps.round || ps.res->next_in_step)) return false;
  const Lin* w = nullptr;
  if (const auto* g = std::get_if<GdnBlock>(ps.next_block); g && g->body_only && g->hidden == H) w = &g->w_in;
  if (const auto* a = std::get_if<AttnBlock>(ps.next_block); a && a->body_only && a->hidden == H) w = &a->w_in;
  if (const auto* f = std::get_if<MlpBlock>(ps.next_block); f && f->body_only && f->hidden == H) w = &f->w_gu;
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
      residual16(ps) || (reinterpret_cast<uintptr_t>(ps.v.b.x) & 15u))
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
  const bool do_scat = fused && ps.res && ps.res->pending_hc_scatter && ps.res->pending_hc_streams == C &&
                       ps.res->pending_hc_hidden == H;
  float* wide_copy = nullptr;
  if (do_scat) {
    wide_copy = ps.res->pending_hc_wide_copy;
    ps.res->pending_hc_scatter = false;
    ps.res->pending_hc_wide_copy = nullptr;
  } else if (ps.res && ps.res->pending_hc_scatter) {
    flush_pending_hc_scatter(ps);
  }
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
    if (do_scat && w16)
      hc_scatter_rmsnorm_bf16(buf.x, buf.hc_inject, wide16_of(buf), b.nq.w, b.nq.offset, b.nq.eps, buf.hc_norm, R, C, H,
                              rv.L, false, false, nullptr, wide_copy);
    else if (do_scat)
      hc_scatter_rmsnorm(buf.x, buf.hc_inject, buf.hc_wide, wide_copy, b.nq.w, b.nq.offset, b.nq.eps, buf.hc_norm, R, C,
                         H, rv.L, false, false, nullptr);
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
  const int C = ps.res->pending_hc_streams, H = ps.res->pending_hc_hidden;
  float* wide_copy = ps.res->pending_hc_wide_copy;
  ps.res->pending_hc_scatter = false;
  ps.res->pending_hc_wide_copy = nullptr;
  if (ps.res->pending_moe_sum && ps.res->pending_moe_sum.hidden == H && !wide16(ps) &&
      (reinterpret_cast<uintptr_t>(v.b.hc_wide) & 15u) == 0 &&
      (!wide_copy || (reinterpret_cast<uintptr_t>(wide_copy) & 15u) == 0)) {
    const auto pm = ps.res->pending_moe_sum;
    ps.res->pending_moe_sum = {};
    hc_moe_scatter(pm.down_buf, pm.ew, pm.top_k, pm.moe_input, pm.shared_router, pm.shared_expert, v.b.x,
                   v.b.hc_inject, v.b.hc_wide, wide_copy, ps.rows, C, H, v.L);
    return;
  }
  flush_pending_moe_sum(ps);
  if (wide16(ps)) {
    hc_rows_bf16(FLYX_HC_SCATTER, v.b.x, wide16_of(v.b), v.b.hc_inject, ps.rows, C, H, v.L.st, wide_copy);
  } else {
    hc_rows(FLYX_HC_SCATTER, v.b.x, v.b.hc_wide, nullptr, v.b.hc_inject, nullptr, ps.rows, C, H, v.L.st, wide_copy);
  }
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
  if (ps.res && ps.res->pending_hc_scatter) flush_pending_hc_scatter(ps);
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
  if (ps.res) {
    ps.res->x_staged = stage;
    ps.res->x_staged_q8 = stage && q8;
    ps.res->x_staged_moe_q8 = false;
    ps.res->x_staged_moe_mins = false;
    ps.res->x_staged_i8_row = x_read.i8_row;
  }
}
}  // namespace

void hc_layer(const Pass& ps, const HcBlock& hc, bool fused) {
  if (hc.phase == FLYX_HC_READ || hc.phase == FLYX_HC_WRITE) return hc_static_layer(ps, hc, fused);
  const auto& v = ps.v;
  const auto& b = v.b;
  const Launch& L = v.L;
  cudaStream_t st = L.st;
  const int R = ps.rows, H = hc.hidden, C = hc.streams, W = C * H;
  if (hc.phase == FLYX_HC_EXPAND) {
    if (ps.res && ps.res->pending_hc_scatter) flush_pending_hc_scatter(ps);
    flush_pending_moe_sum(ps);
    // The pass's streams' format, decided here for the pass (ResState lives as long as the pass): every later reader
    // (HC blocks, PLE blocks, HC-mean taps after the COLLAPSE too) follows it.
    if (ps.res) ps.res->hc_wide16 = hc_wide16_pass(ps, C, H);
    if (wide16(ps)) hc_rows_bf16(hc.phase, b.x, wide16_of(b), nullptr, R, C, H, st);
    else hc_rows(hc.phase, b.x, b.hc_wide, nullptr, b.hc_inject, nullptr, R, C, H, st);
    return;
  }
  if (hc.phase == FLYX_HC_SCATTER) {
    if (ps.res && ps.res->pending_hc_scatter) flush_pending_hc_scatter(ps);
    const auto* nhc =
        (fused && ps.res && ps.next_block && ps.next_fused) ? std::get_if<HcBlock>(ps.next_block) : nullptr;
    const bool defer_hc =
        nhc && (nhc->phase == FLYX_HC_MIX || nhc->phase == FLYX_HC_COLLAPSE) && nhc->streams == C && nhc->hidden == H;
    if (ps.res && ps.res->pending_moe.active) {
      // Prefill MoE sum left to this node (moe_layer: same step, so its down16 pairs and routing are still bound):
      // where the next node overwrites x without reading it (a fused MIX or COLLAPSE of these streams), the sum goes
      // straight into the streams (hc_moe_scatter: x neither written nor read back); else it is written to x here.
      auto& pm = ps.res->pending_moe;
      const HcMoeSum moe{pm.down16, pm.ew, pm.input, pm.router, pm.expert, pm.top_k};
      const bool fold = defer_hc && pm.rows == R && pm.hidden == H && pm.x == b.x &&
                        hc_moe_scatter_takes(moe, R, C, H, L);
      if (fold) {
        pm = {};
        if (wide16(ps)) hc_moe_scatter(moe, b.hc_inject, nullptr, wide16_of(b), R, C, H, L);
        else hc_moe_scatter(moe, b.hc_inject, b.hc_wide, nullptr, R, C, H, L);
        return;
      }
      flush_pending_moe_sum(ps);
    }
    if (ps.res && ps.res->pending_moe_sum) {
      if (defer_hc && ps.res->pending_moe_sum.hidden == H && !wide16(ps)) {
        ps.res->pending_hc_scatter = true;
        ps.res->pending_hc_streams = C;
        ps.res->pending_hc_hidden = H;
        ps.res->pending_hc_wide_copy = nullptr;
        return;
      }
      const auto pm = ps.res->pending_moe_sum;
      ps.res->pending_moe_sum = {};
      if (fused && pm.hidden == H && !wide16(ps) && (reinterpret_cast<uintptr_t>(b.hc_wide) & 15u) == 0) {
        hc_moe_scatter(pm.down_buf, pm.ew, pm.top_k, pm.moe_input, pm.shared_router, pm.shared_expert, b.x, b.hc_inject,
                       b.hc_wide, nullptr, R, C, H, L);
        return;
      }
      moe_sum_slots_shared(pm.down_buf, pm.ew, R, pm.top_k, pm.hidden, b.x, pm.moe_input, pm.shared_router,
                           pm.shared_expert, L);
    }
    if (fused && ps.res && ps.next_block && ps.next_fused) {
      bool defer = defer_hc;
      if (!defer) {
        if (const auto* nple = std::get_if<PleBlock>(ps.next_block);
            nple && nple->dims.streams == C && nple->dims.hidden == H) {
          defer = true;
        }
      }
      if (defer) {
        ps.res->pending_hc_scatter = true;
        ps.res->pending_hc_streams = C;
        ps.res->pending_hc_hidden = H;
        ps.res->pending_hc_wide_copy = nullptr;
        return;
      }
    }
    if (wide16(ps)) hc_rows_bf16(hc.phase, b.x, wide16_of(b), b.hc_inject, R, C, H, st);
    else hc_rows(hc.phase, b.x, b.hc_wide, nullptr, b.hc_inject, nullptr, R, C, H, st);
    return;
  }
  const bool do_scat = fused && ps.res && ps.res->pending_hc_scatter && ps.res->pending_hc_streams == C &&
                       ps.res->pending_hc_hidden == H;
  float* wide_copy = nullptr;
  ResState::PendingMoeSumShared pm{};
  if (do_scat) {
    wide_copy = ps.res->pending_hc_wide_copy;
    ps.res->pending_hc_scatter = false;
    ps.res->pending_hc_wide_copy = nullptr;
    if (ps.res->pending_moe_sum && ps.res->pending_moe_sum.hidden == H && !wide16(ps)) {
      pm = ps.res->pending_moe_sum;
      ps.res->pending_moe_sum = {};
    } else if (ps.res->pending_moe_sum || ps.res->pending_moe.active) {
      flush_pending_moe_sum(ps);
    }
  } else {
    if (ps.res && ps.res->pending_hc_scatter) flush_pending_hc_scatter(ps);
    flush_pending_moe_sum(ps);
  }
  const bool w16 = wide16(ps);
  const bool stacked_di = hc.phase == FLYX_HC_MIX && lin_present(hc.down_inject);
  const Lin& down_w = stacked_di ? hc.down_inject : hc.down;
  const int down_n = stacked_di ? (hc.rank + C) : hc.rank;
  const bool up_bf16 = !hc.up.packed() && !hc.up.q && hc.up.w;
  const bool up_q8 = hc.up.packed() && hc.up.blk.size() == 1 && hc.up.blk[0].dtype == FLYX_DT_GGML_Q8_0 &&
                     hc.up.blk[0].q8 && hc.rank > 0 && hc.rank % 32 == 0 &&
                     (reinterpret_cast<uintptr_t>(hc.up.blk[0].data) & 15u) == 0;
  const bool use_up_mix = (R <= FLYX_MAX_ROWS || L.round_rows) && (up_bf16 || up_q8) && hc.rank <= 1024;
  const Scratch* sc = L.scratch;
  // Shared wide-prefill per-row INT8 eligibility (target-only scratch bounds) so fused and fusion=0 pick identical
  // quantization and GEMM arithmetic (Gate 2 & Gate 4).
  const bool pass_up = !use_up_mix && R > FLYX_MAX_ROWS && !L.round_rows && up_q8 && hc.rank % 256 == 0 && sc &&
                       sc->q8 && sc->q8_scale && size_t(R) * size_t(hc.rank) <= sc->dispatch_abuf_cap() &&
                       (reinterpret_cast<uintptr_t>(sc->q8) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(sc->q8_scale) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(hc.up.blk[0].scales) & 7u) == 0 && opts(L).q8_tma &&
                       gemm_q8_0_tma_supported();
  const bool pass_stage = pass_up && down_w.q8_inputs() && H % 32 == 0 &&
                          size_t(R) * size_t(W) <= sc->dispatch_abuf_cap();
  const bool fast_hc_down_i8 =
      !pm && w16 && pass_stage && stacked_di && opts(L).q8_tma && opts(L).i8_row != 0 &&
      gemm_i8_row_tma_supported() && hc.rank == 256 && C >= 1 &&
      C <= 4 && W >= 64 && (W & 63) == 0 && W <= 131008 && down_w.packed() && down_w.blk.size() == 1 &&
      down_w.blk[0].dtype == FLYX_DT_GGML_Q8_0 && down_w.blk[0].q8 && down_w.blk[0].rows == down_n &&
      down_w.blk[0].data && down_w.blk[0].scales && (reinterpret_cast<uintptr_t>(down_w.blk[0].data) & 15u) == 0 &&
      hc_scatter_rmsnorm_bf16_row_i8_takes(do_scat ? b.x : nullptr, wide16_of(b), hc.norm.w, R, C, H, L, wide_copy);
  // The norm stages its rows in 8 bits for a GEMM only where gemm would not take them to per-row INT8 in float32
  // (lin_i8_row_f32_takes; the per-row INT8 HC down, fast_hc_down_i8, writes that GEMM's per-row rows itself): 8-bit
  // rows would reach it quantized twice.  Else it writes hc_norm's float32 rows, which fusion=0's gemm reads.
  const bool stage_rows = pass_stage && (fast_hc_down_i8 || !lin_i8_row_f32_takes(down_w, W, R, L));
  const bool inject_staged = stage_rows && hc.inject.q8_inputs() && !lin_i8_row_f32_takes(hc.inject, W, R, L);
  const bool skip_norm = stage_rows && !(hc.phase == FLYX_HC_MIX && !stacked_di && !inject_staged);
  // The bf16-stream mix kernels' sigmoid, wherever pass_up's fused mix is theirs: every mix by hc_rows takes it too.
  const bool fast_mix = w16 && skip_norm;
  const auto up256 = [](size_t v) { return (v + 255) & ~size_t(255); };
  const size_t act_i8_off = up256(size_t(R) * 256);
  const size_t act_total = act_i8_off + size_t(R) * sizeof(float);
  const auto disjoint = [](const void* a, size_t ab, const void* c, size_t cb) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pc = reinterpret_cast<uintptr_t>(c);
    return pa + ab <= pc || pc + cb <= pa;
  };
  const bool can_act_i8 =
      fast_hc_down_i8 && (reinterpret_cast<uintptr_t>(b.act) & 15u) == 0 &&
      act_total <= size_t(R) * 256 * sizeof(float) && disjoint(b.act, act_total, sc->q8, size_t(R) * size_t(H)) &&
      disjoint(b.act, act_total, sc->q8_scale, size_t(R) * size_t(H / 32) * sizeof(float));
  // Else the per-row INT8 up projection on act's rows as blocks_stage leaves them, in their per-row form (in place,
  // their scales in row_scale): bf16 streams whose norm skipped hc_norm, rank 256.  Both by the shapes and the options
  // alone, never the pass's rows (class K): the scratch's room picks only between ways of the same bits (the down's
  // fused tile on W's per-row form in its tail, or the q8w GEMM and the split; the up's mix on W's per-row form there,
  // or on its Q8_0 codes).
  const bool staged_up_i8 = !can_act_i8 && pass_up && w16 && skip_norm && hc.rank == 256 && opts(L).i8_row != 0 &&
                            sc->row_scale && gemm_i8_row_tma_supported();
  if (fused) {
    // The rows of a round, 16 or fewer and a wide round's alike, take hc_down_silu_q8 where the weights are Q8_0: it
    // adds in an order of its own, so a wide round's rows through gemm would not have a narrow round's bits.
    const bool down_q8 = !fast_hc_down_i8 && !pass_up && (R <= FLYX_MAX_ROWS || L.round_rows) && hc.rank > 0 &&
                         H % 32 == 0 && L.scratch && L.scratch->q8 && L.scratch->q8_scale && L.scratch->q8_sums &&
                         size_t(R) * size_t(W) <= L.scratch->q8_round_cap &&
                         (reinterpret_cast<uintptr_t>(L.scratch->q8) & 15u) == 0 && down_w.packed() &&
                         down_w.blk.size() == 1 && down_w.blk[0].dtype == FLYX_DT_GGML_Q8_0 && down_w.blk[0].q8 &&
                         (reinterpret_cast<uintptr_t>(down_w.blk[0].data) & 15u) == 0;
    const bool stage_down = pass_up ? stage_rows
                                    : down_q8 || (can_stage_lin(down_w, W, R, L) &&
                                                  (!down_w.q8_inputs() || H % 32 == 0));
    const bool inj_q8 = down_q8 && hc.phase == FLYX_HC_MIX && !stacked_di && hc.inject.packed() &&
                        hc.inject.blk.size() == 1 && hc.inject.blk[0].dtype == FLYX_DT_GGML_Q8_0 &&
                        hc.inject.blk[0].q8 && (reinterpret_cast<uintptr_t>(hc.inject.blk[0].data) & 15u) == 0;
    const bool inject_staged_decode =
        hc.phase == FLYX_HC_MIX && !stacked_di && stage_down && down_w.q8_inputs() == hc.inject.q8_inputs() &&
        can_stage_lin(hc.inject, W, R, L);
    // Decode skip_norm: when down (and inject, if any) reads only L.scratch and hc_up_mix_q8 is the sole reader of
    // normalized streams, skip writing/reading [R][streams * H] float32 hc_norm; scatter+rmsnorm writes only [R][streams]
    // inv_rms into b.hc_norm and hc_up_mix_q8 recomputes __fmul_rn(hc_wide * inv_rms, offset + norm_w) in registers
    // (0-ULP bit-identical; hc_norm is node-local scratch, never read outside hc_layer).
    const bool decode_skip_norm = !pass_up && use_up_mix && !up_bf16 && !w16 && !ps.capture && stage_down &&
                                  b.hc_wide != nullptr && b.hc_norm != nullptr && hc.norm.w != nullptr &&
                                  (hc.phase != FLYX_HC_MIX || stacked_di || inj_q8 || inject_staged_decode);
    const bool norm_skip = skip_norm || decode_skip_norm;
    // On bf16-stream HC_MIX passes with stacked Q8_0 down_inject (rank = 256, streams <= 4: fast_hc_down_i8),
    // scatter+norm writes per-row INT8 straight into sc->q8 / sc->row_scale (0 q8_scale writes, 0 repack_a), then
    // gemm_i8_row_tma_hc_down computes both act (optionally quantized directly to per-row INT8 inside b.act) and
    // inject (the fused tile, A read once, or where its tiles fit one wave the q8w GEMM into b.proj and the split),
    // so pass_up skips blocks_stage(b.act) and A repack completely.
    bool act_prepacked_i8 = false;
    int8_t* act_i8_ptr = nullptr;
    float* act_rs_ptr = nullptr;
    if (fast_hc_down_i8) {
      hc_scatter_rmsnorm_bf16_row_i8(do_scat ? b.x : nullptr, b.hc_inject, wide16_of(b), hc.norm.w, hc.norm.offset,
                                     hc.norm.eps, R, C, H, L, b.hc_norm, wide_copy);
      if (can_act_i8) {
        act_i8_ptr = reinterpret_cast<int8_t*>(b.act);
        act_rs_ptr = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(b.act) + act_i8_off);
      }
      int8_t* down_w_row = nullptr;  // W's per-row form where the room holds it (else the q8w GEMM)
      float* down_w_rs = nullptr;
      carve_i8_row_w(*sc, size_t(down_n) * size_t(W), size_t(down_n) * sizeof(float), down_w_row, down_w_rs);
      if (!gemm_i8_row_tma_hc_down(sc->q8, sc->row_scale, down_w.blk[0].data, down_w.blk[0].scales, hc.rank, C, W,
                                   down_w_row, down_w_rs, b.proj, i8_row_split_tail(*sc), can_act_i8 ? nullptr : b.act,
                                   act_i8_ptr, act_rs_ptr, b.hc_inject, R, st))
        throw std::logic_error("cuda: per-row INT8 HC down_inject refused a pass it takes");
      act_prepacked_i8 = can_act_i8;
    } else if (pm) {
      hc_moe_scatter_rmsnorm(pm.down_buf, pm.ew, pm.top_k, pm.moe_input, pm.shared_router, pm.shared_expert,
                             b.hc_inject, b.hc_wide, wide_copy, hc.norm.w, hc.norm.offset, hc.norm.eps,
                             norm_skip ? nullptr : b.hc_norm, R, C, H, L, stage_down, down_w.q8_inputs(),
                             norm_skip ? b.hc_norm : nullptr, pm.inputs_ahead);
    } else if (w16) {
      hc_scatter_rmsnorm_bf16(do_scat ? b.x : nullptr, b.hc_inject, wide16_of(b), hc.norm.w, hc.norm.offset,
                              hc.norm.eps, skip_norm ? nullptr : b.hc_norm, R, C, H, L, stage_down, down_w.q8_inputs(),
                              skip_norm ? b.hc_norm : nullptr, wide_copy);
    } else {
      hc_scatter_rmsnorm(do_scat ? b.x : nullptr, b.hc_inject, b.hc_wide, wide_copy, hc.norm.w, hc.norm.offset,
                         hc.norm.eps, norm_skip ? nullptr : b.hc_norm, R, C, H, L, stage_down, down_w.q8_inputs(),
                         norm_skip ? b.hc_norm : nullptr);
    }
    if (fast_hc_down_i8) {
      // down_inject + split (+ optional act_i8) already ran above
    } else if (down_q8) {
      // The staged rows, 16 a launch.
      const auto down_silu = [&](const BlockMat* inject_q8, const bf16* inject_bf16, float* inject_out) {
        for (int at = 0; at < R; at += FLYX_MAX_ROWS) {
          const Scratch staged = slice_scratch(*L.scratch, at, W, true);
          Launch part = L;
          part.scratch = &staged;
          hc_down_silu_q8(down_w.blk[0], inject_q8, inject_bf16, inject_bf16 ? b.hc_norm + size_t(at) * W : nullptr,
                          b.act + size_t(at) * hc.rank, inject_out ? inject_out + size_t(at) * C : nullptr,
                          std::min(FLYX_MAX_ROWS, R - at), C, H, hc.rank, part);
        }
      };
      const bool inj_bf16 = hc.phase == FLYX_HC_MIX && !stacked_di && !hc.inject.packed() && !hc.inject.q &&
                            hc.inject.w != nullptr && (reinterpret_cast<uintptr_t>(hc.inject.w) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(b.hc_norm) & 15u) == 0;
      const bool with_inject = stacked_di || inj_q8 || inj_bf16;
      down_silu(inj_q8 ? &hc.inject.blk[0] : nullptr, inj_bf16 ? hc.inject.w : nullptr,
                with_inject ? b.hc_inject : nullptr);
      if (hc.phase == FLYX_HC_MIX && !with_inject) {
        if (inject_staged_decode) gemm_presplit(hc.inject, C, W, b.hc_inject, C, R, false, L);
        else gemm(b.hc_norm, W, hc.inject, C, W, b.hc_inject, C, R, false, L);
      }
    } else if (stacked_di) {
      if (stage_down) gemm_presplit(down_w, down_n, W, b.proj, down_n, R, false, L);
      else gemm(b.hc_norm, W, down_w, down_n, W, b.proj, down_n, R, false, L);
      hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
    } else {
      if (stage_down) gemm_presplit(down_w, hc.rank, W, b.act, hc.rank, R, false, L);
      else gemm(b.hc_norm, W, down_w, hc.rank, W, b.act, hc.rank, R, false, L);
      hc_down_silu(b.act, int64_t(R) * hc.rank, C, st);
      if (hc.phase == FLYX_HC_MIX) {
        if (inject_staged || inject_staged_decode)
          gemm_presplit(hc.inject, C, W, b.hc_inject, C, R, false, L);
        else
          gemm(b.hc_norm, W, hc.inject, C, W, b.hc_inject, C, R, false, L);
      }
    }
    if (pass_up) {
      // b.act staged where gemm would stage it, then gains and mix together.  Nothing written into the scratch
      // while the kernel reads it.  The next block stages b.x itself, unless the kernel stages it (stage_x: a MIX on
      // bf16 streams whose next block reads x in 8 bits, next_reads_pass_q8): then x's codes and scales take the
      // scratch's first R * H bytes and floats, where the next block reads them, and b.act's go past them (a_at,
      // 512-byte aligned: its scales stay 16-byte aligned), so no CTA writes what another reads.
      const BlockMat& u = hc.up.blk[0];
      const int runs = gemm_blocks_q8_runs(opts(L).tuning, u.rows, hc.rank);
      const size_t a_at = (size_t(R) * size_t(H) + 511) / 512 * 512;
      const bool stage_x = w16 && skip_norm && hc.phase == FLYX_HC_MIX && (hc.rank == 256 || runs == 1) &&
                           a_at + size_t(R) * size_t(hc.rank) <= sc->dispatch_abuf_cap() &&
                           next_reads_pass_q8(ps, H, R, L);
      const bool skip_x = stage_x && next_skips_pass_x(ps);
      const auto x_staged = [&] {  // x_staged_pass_q8 for the next block (plan.cpp's before_node clears it otherwise)
        if (!stage_x || !ps.res) return;
        ps.res->x_staged = true;
        ps.res->x_staged_q8 = true;
        ps.res->x_staged_moe_q8 = false;
        ps.res->x_staged_moe_mins = false;
      };
      // act's rows in their per-row INT8 form, where the up projection takes them (can_act_i8: hc_down wrote them;
      // staged_up_i8: below).
      int8_t* a_i8 = act_prepacked_i8 ? act_i8_ptr : nullptr;
      float* a_rs = act_prepacked_i8 ? act_rs_ptr : nullptr;
      // Where gemm takes act's float32 rows to per-row INT8 (lin_i8_row_f32_takes) and the per-row INT8 up projection
      // does not, the Q8_0 mix kernels' 8-bit rows would give other bits: the generic GEMM and mix below, as fusion=0.
      if (!a_i8 && (staged_up_i8 || !lin_i8_row_f32_takes(hc.up, hc.rank, R, L))) {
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
        if (staged_up_i8) {
          if (!i8_row_repack_a_q8_0(a_sc.q8, a_sc.q8_scale, R, hc.rank, a_sc.q8, sc->row_scale, st))
            throw std::logic_error("cuda: per-row INT8 HC up refused act's staged rows");
          a_i8 = a_sc.q8;
          a_rs = sc->row_scale;
        } else {
          // bf16 streams: the normalized values recomputed from them (skip_norm) or read from hc_norm, which
          // hc_scatter_rmsnorm_bf16 wrote from the rounded streams; the float32 kernel reads no stream in the latter.
          const bool mixed =
              w16 && skip_norm
                  ? gemm_q8_0_tma_hc_mix_wide16(a_sc.q8, a_sc.q8_scale, u.data, u.scales, wide16_of(b), hc.norm.w,
                                                hc.norm.offset, b.hc_norm, skip_x ? nullptr : b.x, R, C, H, hc.rank,
                                                runs, st, stage_x ? sc->q8 : nullptr,
                                                stage_x ? sc->q8_scale : nullptr)
                  : gemm_q8_0_tma_hc_mix(a_sc.q8, a_sc.q8_scale, u.data, u.scales, b.hc_wide, hc.norm.w,
                                         hc.norm.offset, skip_norm ? b.hc_norm : nullptr,
                                         skip_norm ? nullptr : b.hc_norm, b.x, R, C, H, hc.rank, runs, st);
          if (mixed) {
            x_staged();
            return;
          }
        }
      }
      if (a_i8) {
        // The fused mix at every width, on W's per-row form where the room holds it, else on its Q8_0 codes:
        // the same bits.  Where it refuses the shapes or pointers, the q8w GEMM into proj and hc_rows below.
        int8_t* up_w_row = nullptr;
        float* up_w_rs = nullptr;
        carve_i8_row_w(*sc, size_t(W) * size_t(hc.rank), size_t(W) * sizeof(float), up_w_row, up_w_rs);
        if (gemm_i8_row_tma_hc_mix_wide16(a_i8, a_rs, u.data, u.scales, wide16_of(b), hc.norm.w, hc.norm.offset,
                                          b.hc_norm, skip_x ? nullptr : b.x, R, C, H, hc.rank, up_w_row, up_w_rs, st,
                                          stage_x ? sc->q8 : nullptr, stage_x ? sc->q8_scale : nullptr)) {
          x_staged();
          return;
        }
        if (!gemm_i8_row_tma_q8w(a_i8, a_rs, u.data, u.scales, W, hc.rank, b.proj, nullptr, W, R, false,
                                 i8_row_split_tail(*sc), st))
          throw std::logic_error("cuda: per-row INT8 HC up refused a pass it takes");
      }
      // The unfused mix after the per-row INT8 up projection's q8w GEMM, on act's float32 rows for gemm, or where the
      // Q8_0 mix kernel refused the shapes (no tensor map): hc_norm first where it was skipped, from
      // the scattered streams (hc_scatter_rmsnorm_bf16 with no scatter, as fusion=0; hc_rmsnorm: hc_scatter_rmsnorm's
      // bits).
      if (skip_norm && w16)
        hc_scatter_rmsnorm_bf16(nullptr, nullptr, wide16_of(b), hc.norm.w, hc.norm.offset, hc.norm.eps, b.hc_norm, R, C,
                                H, L);
      else if (skip_norm)
        hc_rmsnorm(b.hc_wide, W, hc.norm.w, hc.norm.offset, hc.norm.eps, b.hc_norm, W, R, C, H, st);
      if (!a_i8) gemm(b.act, hc.rank, hc.up, W, hc.rank, b.proj, W, R, false, L);
      hc_rows(hc.phase, b.x, b.hc_wide, b.hc_norm, b.hc_inject, b.proj, R, C, H, st, nullptr, fast_mix);
      return;
    }
    if (use_up_mix) {
      bool stage_lin = false, stage_q8 = false;
      const MoeScratch* stage_moe_sc = nullptr;
      bool stage_moe_mins = false;
      if (ps.res && ps.next_block && ps.next_fused) {
        if (const auto* ng = std::get_if<GdnBlock>(ps.next_block);
            ng && ng->body_only && ng->hidden == H && can_stage_lin(ng->w_in, H, R, L)) {
          stage_lin = true;
          stage_q8 = ng->w_in.q8_inputs();
        } else if (const auto* na = std::get_if<AttnBlock>(ps.next_block);
                   na && na->body_only && na->hidden == H && can_stage_lin(na->w_in, H, R, L)) {
          stage_lin = true;
          stage_q8 = na->w_in.q8_inputs();
        } else if (const auto* nf = std::get_if<MlpBlock>(ps.next_block);
                   nf && nf->body_only && nf->hidden == H && can_stage_lin(nf->w_gu, H, R, L)) {
          stage_lin = true;
          stage_q8 = nf->w_gu.q8_inputs();
        } else if (const auto* nm = std::get_if<MoeBlock>(ps.next_block); nm && nm->body_only && nm->hidden == H) {
          if (can_stage_lin(nm->router, H, R, L)) {
            stage_lin = true;
            stage_q8 = nm->router.q8_inputs();
          } else if ((nm->router.round.f32 || nm->router.round.b16) && nm->shared_inter > 0 &&
                     can_stage_lin(nm->shared_gu, H, R, L)) {
            stage_lin = true;
            stage_q8 = nm->shared_gu.q8_inputs();
          }
          const MoeScratch* msc = b.moe_sc.pairs ? &b.moe_sc : nullptr;
          if (!nm->latent && msc && ps.round && moe_round_q8(nm->gate_up, R, nm->top_k, H, msc, L) &&
              (!nm->separate_gate_up || moe_round_q8(nm->up, R, nm->top_k, H, msc, L))) {
            stage_moe_sc = msc;
            stage_moe_mins = moe_q8_mins(nm->gate_up) || (nm->separate_gate_up && moe_q8_mins(nm->up));
          }
        }
      }
      if (up_bf16)
        hc_up_mix(b.act, hc.up.w, b.hc_norm, b.x, R, C, H, hc.rank, L, stage_lin, stage_q8, stage_moe_sc,
                  stage_moe_mins);
      else
        hc_up_mix_q8(b.act, hc.up.blk[0], decode_skip_norm ? nullptr : b.hc_norm, b.x, R, C, H, hc.rank, L, stage_lin,
                     stage_q8, stage_moe_sc, stage_moe_mins, decode_skip_norm ? b.hc_wide : nullptr,
                     decode_skip_norm ? hc.norm.w : nullptr, decode_skip_norm ? hc.norm.offset : 0.f,
                     decode_skip_norm ? b.hc_norm : nullptr);
      if (ps.res) {
        ps.res->x_staged = stage_lin;
        ps.res->x_staged_q8 = stage_q8;
        ps.res->x_staged_moe_q8 = stage_moe_sc != nullptr;
        ps.res->x_staged_moe_mins = stage_moe_mins;
      }
      return;
    }
    gemm(b.act, hc.rank, hc.up, W, hc.rank, b.proj, W, R, false, L);
    hc_rows(hc.phase, b.x, b.hc_wide, b.hc_norm, b.hc_inject, b.proj, R, C, H, st, nullptr, fast_mix);
    return;
  }
  if (w16)
    hc_scatter_rmsnorm_bf16(nullptr, nullptr, wide16_of(b), hc.norm.w, hc.norm.offset, hc.norm.eps, b.hc_norm, R, C, H,
                            L);
  else
    for (int c = 0; c < C; ++c)
      rmsnorm(b.hc_wide + c * H, W, hc.norm.w + c * H, hc.norm.offset, hc.norm.eps, b.hc_norm + c * H, W, R, H, st);
  // The per-row INT8 GEMMs on W's Q8_0 codes (q8w): the fused kernels' bits, with no room for W's per-row form.
  if (fast_hc_down_i8) {
    if (!i8_row_quant_f32(b.hc_norm, R, W, sc->q8, sc->row_scale, st) ||
        !gemm_i8_row_tma_q8w(sc->q8, sc->row_scale, down_w.blk[0].data, down_w.blk[0].scales, down_n, W, b.proj,
                             nullptr, down_n, R, false, i8_row_split_tail(*sc), st))
      throw std::logic_error("cuda: unfused per-row INT8 HC down_inject refused a pass it takes");
    hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
  } else if (stacked_di) {
    gemm(b.hc_norm, W, down_w, down_n, W, b.proj, down_n, R, false, L);
    hc_down_silu_split(b.proj, down_n, b.act, b.hc_inject, R, hc.rank, C, st);
  } else {
    gemm(b.hc_norm, W, down_w, hc.rank, W, b.act, hc.rank, R, false, L);
    hc_down_silu(b.act, int64_t(R) * hc.rank, C, st);
    if (hc.phase == FLYX_HC_MIX) gemm(b.hc_norm, W, hc.inject, C, W, b.hc_inject, C, R, false, L);
  }
  if (can_act_i8 || staged_up_i8) {
    const BlockMat& u = hc.up.blk[0];
    if (can_act_i8) {
      if (!i8_row_quant_f32(b.act, R, hc.rank, sc->q8, sc->row_scale, st))
        throw std::logic_error("cuda: unfused per-row INT8 HC up refused act's rows");
    } else {
      blocks_stage(b.act, hc.rank, hc.rank, R, L, true);
      if (!i8_row_repack_a_q8_0(sc->q8, sc->q8_scale, R, hc.rank, sc->q8, sc->row_scale, st))
        throw std::logic_error("cuda: unfused per-row INT8 HC up refused act's staged rows");
    }
    if (!gemm_i8_row_tma_q8w(sc->q8, sc->row_scale, u.data, u.scales, W, hc.rank, b.proj, nullptr, W, R, false,
                             i8_row_split_tail(*sc), st))
      throw std::logic_error("cuda: unfused per-row INT8 HC up refused a pass it takes");
  } else {
    gemm(b.act, hc.rank, hc.up, W, hc.rank, b.proj, W, R, false, L);
  }
  hc_rows(hc.phase, b.x, b.hc_wide, b.hc_norm, b.hc_inject, b.proj, R, C, H, st, nullptr, fast_mix);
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

// The hybrid cold experts (weight-offload.md): a round on a sequence's own stream whose layer has the CPU kernel for
// its gate|up type hands some of its host experts' gate|up to the CPU, and its 8-bit inputs are staged (by the norm,
// or here) before they go. The decode plan selects the layers, and the routed row counts determine how many
// experts the CPU takes in each visit.
// The round's own gate|up kernel is the one the CPU reproduces: 8-bit inputs on dp4a for the GGML block types and for
// NVFP4 under the q8 rounds (moe_nvfp4_rounds=q8: FLYX_DT_GGML_NVFP4 to the CPU), and the bf16 rows' round
// kernels (kColdBf16Rows) on the round's float32 inputs, with the scratch's grouping for a bank.
static int hybrid_dtype(const ExpertMat& g) {
  if (g.packed()) return g.blk.dtype;
  if (g.bf16_rows()) return kColdBf16Rows;
  return FLYX_DT_GGML_NVFP4;
}
static bool hybrid_kernel(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {
  if (!moe_act_base(f.act)) return false;  // what the CPU applies (hybrid_ring)
  const int K = f.expert_in();
  auto ok = [&](const ExpertMat& g) {
    if (g.bf16_rows()) return moe_round_bf16(g, ps.rows, f.top_k, msc);
    return moe_round_q8(g, ps.rows, f.top_k, K, msc, ps.v.L);
  };
  if (!ok(f.gate_up)) return false;
  if (!f.separate_gate_up) return true;
  return ok(f.up) && cold_hybrid_same_inputs(hybrid_dtype(f.gate_up), hybrid_dtype(f.up));
}

// Whether the round hands some of the layer's cold experts to the CPU: what its plan says (the layer's experts as they
// are published, paged_any_cpu_compute) of a round the workers take.
static bool hybrid_round(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {
  const RowView& rv = ps.v;
  if (!ps.round || !rv.b.hybrid_box) return false;
  if (ps.rows > kHybridMaxRows || ps.rows * f.top_k > kHybridPublishPairs || rv.L.st != ps.s->st) return false;
  if (!hybrid_kernel(ps, f, msc)) return false;
  return !f.paged_groups.empty() && f.paged_any_cpu_compute && f.paged_hybrid_ready && !f.paged_all_resident &&
         f.paged_group_experts > 0 && f.paged_group_hosts_dev && f.paged_cpu_ok_dev;
}

// Never of a layer with down biases: the CPU's down pairs and moe_sum_slots add none.
static bool hybrid_down_round(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {  // of a hybrid_round
  if (!f.paged_hybrid_down || f.down_b) return false;
  if (f.down.bf16_rows() || f.gate_up.bf16_rows())
    return f.down.bf16_rows() && f.gate_up.bf16_rows() && moe_round_bf16(f.down, ps.rows, f.top_k, msc);
  return msc && msc->down_buf && msc->q8_a &&
         (!moe_q8_mins(f.down) || msc->q8_s) &&
         msc->q8_capacity() >= size_t(ps.rows) * size_t(f.top_k) * size_t(f.inter);
}

// Rings the CPU for this visit (x: the experts' float32 inputs [rows][K]) and returns the GPU's gate|up ids,
// the CPU's pairs at -1. A cache split takes all the experts selected by the plan.
static const int* hybrid_ring(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x, cudaStream_t st,
                              bool with_down, bool cache_split = false) {
  // SwiGLU or SiTU, or gateless experts whole: hybrid CPU workers support only these activations.
  if (!moe_act_base(f.act) && !(f.gateless() && with_down))
    throw std::logic_error("hybrid_ring: an activation the hybrid's CPU does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  const int dtype = hybrid_dtype(g);
  HybridPublish a;
  a.slots = rv.b.moe_idx;
  a.rows = ps.rows;
  a.top_k = f.top_k;
  a.experts = f.n_experts;
  if (cache_split) {
    a.cpu_ok = f.paged_cache_handed;
    a.cache_busy = f.paged_cache->cpu_busy;
  } else {
    a.cpu_ok = f.paged_cpu_ok_dev;
    a.split = f.paged_split;
  }
  if (cold_split_f32_input(dtype)) {
    a.xf = x;
  } else {
    a.q8_a = sc.q8_a;
    a.q8_d = sc.q8_d;
    if (with_down && (moe_q8_mins(g) || (f.separate_gate_up && moe_q8_mins(f.up)))) a.q8_s = sc.q8_s;
  }
  a.K = f.expert_in();
  a.N = f.separate_gate_up ? 2 * f.inter : g.N;
  a.dtype = dtype;
  a.paged_group_hosts = f.paged_group_hosts_dev;
  a.paged_group_experts = f.paged_group_experts;
  a.paged_gu_has_rs = int(f.paged_has_rs && g.rs != nullptr);
  a.paged_gu_data_off = f.paged_gu.data_off;
  a.paged_gu_scales_off = f.paged_gu.scales_off;
  a.paged_gu_rs_off = f.paged_gu.rs_off;
  a.expert_payload = f.paged_gu.data_stride;
  a.expert_scales = f.paged_gu.scales_stride;
  if (f.separate_gate_up) {
    const ExpertMat& u = f.up;
    a.up_dtype = hybrid_dtype(u);
    a.paged_up_has_rs = int(f.paged_has_rs && u.rs != nullptr);
    a.paged_up_data_off = f.paged_up.data_off;
    a.paged_up_scales_off = f.paged_up.scales_off;
    a.paged_up_rs_off = f.paged_up.rs_off;
    a.up_expert_payload = f.paged_up.data_stride;
    a.up_expert_scales = f.paged_up.scales_stride;
  }
  if (with_down) {
    const ExpertMat& d = f.down;
    a.down_dtype = hybrid_dtype(d);
    a.down_N = d.N;
    a.I = f.inter;
    if (f.gateless()) {
      a.gateless = true;
      a.act_limit = moe_relu2_limit(f.act);
    } else {
      a.situ_beta = moe_situ_beta(f.act);
      a.situ_linear_beta = moe_situ_linear_beta(f.act);
    }
    a.paged_dn_has_rs = int(f.paged_has_rs && d.rs != nullptr);
    a.paged_dn_data_off = f.paged_dn.data_off;
    a.paged_dn_scales_off = f.paged_dn.scales_off;
    a.paged_dn_rs_off = f.paged_dn.rs_off;
    a.down_expert_payload = f.paged_dn.data_stride;
    a.down_expert_scales = f.paged_dn.scales_stride;
  }
  a.box = rv.b.hybrid_box;
  a.box_K = rv.b.hybrid_box->K_max;
  a.box_N = rv.b.hybrid_box->N_max;
  a.visit = rv.b.hybrid_visit;
  a.ids_out = rv.b.hybrid_ids;
  hybrid_publish(a, st);
  return a.ids_out;
}

// The planes of `w` (up, with it: a gate and an up in one launch) a hybrid finish of its float32 inputs x or, with none,
// the 8-bit rows `rows` computes a late visit's pairs from.
struct HybridRows {
  const float* x = nullptr;
  const int8_t* q8_a = nullptr;
  const float *q8_d = nullptr, *q8_s = nullptr;
};
static void hybrid_finish_planes(HybridFinish& a, int dtype, const HybridRows& rows, const ExpertMat& w,
                                 const ExpertMat* up) {
  a.RS = w.rs;
  if (up) a.RS_up = up->rs;
  if (dtype == kColdBf16Rows) {
    a.xf = rows.x;
    a.W = reinterpret_cast<const uint8_t*>(w.w);
    if (up) a.W_up = reinterpret_cast<const uint8_t*>(up->w);
    return;
  }
  const ExpertMat blocks = nvfp4_q8_view(w);  // the planes as the q8 rounds' blocks; a packed mat as it is
  a.q8_a = rows.q8_a;
  a.q8_d = rows.q8_d;
  a.q8_s = rows.q8_s;
  a.W = blocks.blk.data;
  a.D = blocks.blk.scales;
  if (up) {
    const ExpertMat up_blocks = nvfp4_q8_view(*up);
    a.W_up = up_blocks.blk.data;
    a.D_up = up_blocks.blk.scales;
  }
}

// After the GPU's gate|up GEMM: the CPU's pairs, from its answer or computed here (x: hybrid_ring's), where the GEMM
// writes the others'.
static void hybrid_land(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x, bool fused) {
  // Only SwiGLU and SiTU admit gate|up alone (cold_cpu_projection_fit).
  if (!moe_act_base(f.act)) throw std::logic_error("hybrid_land: an activation the hybrid's finish does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  hybrid_wait(rv.b.hybrid_box, rv.b.hybrid_visit, ps.s->m->opt.expert_hybrid_wait_us, rv.L.st);
  const int pairs = std::min(ps.rows * f.top_k, kHybridMaxJobs * ps.rows);
  auto finish_mat = [&](const ExpertMat& w, int col_off, float* out, int ld_out, const ExpertMat* up) {
    HybridFinish a;
    a.box = rv.b.hybrid_box;
    a.visit = rv.b.hybrid_visit;
    const int dtype = hybrid_dtype(w);
    hybrid_finish_planes(a, dtype, {x, sc.q8_a, sc.q8_d, sc.q8_s}, w, up);
    a.N = w.N;
    a.I = f.inter;
    a.K = f.expert_in();
    a.top_k = f.top_k;
    a.col_off = col_off;
    a.situ_beta = moe_situ_beta(f.act);
    a.situ_linear_beta = moe_situ_linear_beta(f.act);
    a.exact_situ = moe_situ_exact(rv.L, ps.rows, w);
    a.out = out;
    a.ld_out = ld_out;
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      const bool is_up = f.separate_gate_up && &w == &f.up;
      a.gt = group_table(f, w, is_up ? f.paged_up : f.paged_gu);
      if (up) a.gt_up = group_table(f, *up, f.paged_up);
    }
    hybrid_finish(a, dtype, fused, pairs, rv.L.st);
  };
  if (f.separate_gate_up && !fused) {
    finish_mat(g, 0, rv.b.moe_gu, 2 * f.inter, nullptr);
    finish_mat(f.up, f.inter, rv.b.moe_gu + f.inter, 2 * f.inter, nullptr);
  } else {
    finish_mat(g, 0, fused ? rv.b.moe_act : rv.b.moe_gu, fused ? f.inter : 2 * f.inter,
               f.separate_gate_up ? &f.up : nullptr);
  }
}

// Whole-expert hybrid landing (after GPU down): copies CPU down outputs into sc.down_buf when in time, or runs
// gate|up (reading untouched gate|up inputs from box->x()/dx(), or bf16 experts' from x, hybrid_ring's) -> stage_q8
// (none for bf16 experts, whose down reads the float32 activations) -> down on GPU when late.
static void hybrid_land_down(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x) {
  // A gateless expert's late up rows go to moe_act raw. Their Q8 staging applies squared ReLU.
  const bool gateless = f.gateless();
  if (!moe_act_base(f.act) && !gateless)
    throw std::logic_error("hybrid_land_down: an activation the hybrid's finish does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  const ExpertMat& d = f.down;
  hybrid_wait(rv.b.hybrid_box, rv.b.hybrid_visit, ps.s->m->opt.expert_hybrid_wait_us, rv.L.st);
  const int pairs = std::min(ps.rows * f.top_k, kHybridMaxJobs * ps.rows);
  const bool float_act = f.down.bf16_rows();
  // Late-only gate|up into moe_act using the round's untouched gate|up inputs.
  {
    const int dtype = hybrid_dtype(g);
    const HybridMailbox& box = *rv.b.hybrid_box;
    HybridFinish a;
    a.box = &box;
    a.visit = rv.b.hybrid_visit;
    hybrid_finish_planes(a, dtype, {x, box.x(), box.dx(), box.ds()}, g, f.separate_gate_up ? &f.up : nullptr);
    a.N = g.N;
    a.I = f.inter;
    a.K = f.expert_in();
    a.top_k = f.top_k;
    if (!gateless) {
      a.situ_beta = moe_situ_beta(f.act);
      a.situ_linear_beta = moe_situ_linear_beta(f.act);
      a.exact_situ = moe_situ_exact(rv.L, ps.rows, g);
    }
    a.only_if_late = true;
    a.out = rv.b.moe_act;
    a.ld_out = f.inter;
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      a.gt = group_table(f, g, f.paged_gu);
      if (f.separate_gate_up) a.gt_up = group_table(f, f.up, f.paged_up);
    }
    hybrid_finish(a, dtype, !gateless, pairs, rv.L.st);
  }
  if (!float_act)
    hybrid_stage_q8_late(rv.b.hybrid_visit, rv.b.moe_act, f.inter, f.inter, sc, pairs, rv.L.st, moe_q8_mins(d),
                         gateless, gateless ? moe_relu2_limit(f.act) : 0.f);
  {
    const int down_dtype = hybrid_dtype(d);
    HybridFinish a;
    a.box = rv.b.hybrid_box;
    a.visit = rv.b.hybrid_visit;
    hybrid_finish_planes(a, down_dtype, {rv.b.moe_act, sc.q8_a, sc.q8_d, sc.q8_s}, d, nullptr);
    a.pair_rows = float_act;
    a.N = d.N;
    a.I = d.N;
    a.K = f.inter;
    a.top_k = f.top_k;
    a.out = sc.down_buf;
    a.ld_out = f.expert_in();
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      a.gt = group_table(f, d, f.paged_dn);
    }
    hybrid_finish_down(a, down_dtype, pairs, rv.L.st);
  }
}

// Whether the experts' weighted sum is added to the rows it goes to (the residual): not where a ShortConv, a body's
// consumer, the norm after Gemma 4's experts (moe_layer: the MLP beside them) or latent experts' norm reads the sum
// alone.
static bool moe_sum_adds(const MoeBlock& f) { return !f.post_conv && !f.body_only && f.mlp < 0 && f.latent == 0; }

namespace {

// One call of moe_layer: run()'s steps in the order they are taken.  Each group of members is what the step named
// above it settles for the steps after it.
struct MoeRun {
  MoeRun(const Pass& pass, const MoeBlock& block, bool fuse) : ps(pass), f(block), fused_boundary(fuse) {}

  void run() {
    enter();
    place_shared_expert();
    if (shared_from_read) start_shared_side();
    route();
    if (f.paged_groups.empty()) resident_experts();
    else paged_experts();
    leave();
  }

  const Pass& ps;
  const MoeBlock& f;
  // Its routed experts' adapters (ABI 92) on their gate|up rows before the activation, which the generic layer writes:
  // its experts unfused.  Its sublayer boundaries stay fused (shortconv_res_mix_norm writing the float32 normed rows
  // the adapters read, bit for bit the generic steps; down's adapter adds to post_raw before the next boundary).
  const bool fused_boundary, fused = fused_boundary && !f.lora;
  // Experts with no gate (FLYX_MOE_RELU2): their up GEMM writes its rows, and the activation is a launch of its own,
  // but where the GEMM stages the down GEMM's 8-bit rows itself (mmq_gate_up_q8, act8_pass).
  const bool gateless = f.gateless(), fuse_act = fused && !gateless;
  const RowView& rv = ps.v;
  flyx_seq* const s = ps.s;
  const Launch& L = rv.L;
  const cudaStream_t st = L.st;
  const int H = f.hidden, I = f.inter, E = f.n_experts, K = f.top_k, R = ps.rows;
  // Latent experts (NemoChonk's): latent_down takes the rows the router reads (route: the pass's side rows
  // with from_side, else the block's normed ones) into latent_in, the experts' input, Hx = latent wide; their sum into
  // latent_out, normed (latent_norm) and projected back by latent_up (latent_tail).  Hx is H for every other block,
  // whose expert calls take H and I.
  const bool latent = f.latent > 0;
  const int Hx = f.expert_in();
  // The plan follows the router. The down GEMM precedes eviction on both the direct and split paths.
  // With side streams the GEMMs wait for individual experts and the pass settles copies at its end.
  const bool cache_runs = ps.round && !f.paged_groups.empty() && f.paged_cache && R * K <= kExpertCachePairs;
  const bool cache_beside = cache_runs && experts_move_beside(ps);
  // Whether the plan leaves some of the experts it misses to the CPU (expert_cache_plan_split), which computes them
  // from their host copies beside the others' copies and GEMMs: a sequence's own round on the dp4a kernels both ways,
  // whose rows and pairs a mailbox takes.  Answered alike before the routing and after it.
  bool splits_misses() const {
    const MoeScratch* const sc = rv.b.moe_sc.pairs ? &rv.b.moe_sc : nullptr;
    return cache_beside && f.paged_cache_handed && rv.b.hybrid_box && rv.b.hybrid_visit && rv.b.hybrid_ids &&
           R <= kHybridMaxRows && R * K <= kHybridPublishPairs && tables && sc && sc->q8_a && sc->down_buf &&
           !sc->down16 && sc->q8_capacity() >= size_t(R) * size_t(K) * size_t(I) &&
           moe_grouped_kernel(f.gate_up, R, K, Hx, sc, L, biased, gateless) == GroupedMoe::dp4a &&
           moe_grouped_kernel(f.down, R, K, I, sc, L, biased, gateless) == GroupedMoe::dp4a;
  }
  // The gate|up GEMM's output: the activations [I], or its raw rows, [gate | up] or gateless experts' up alone.
  const int raw_ld = gateless ? I : 2 * I, gu_ld = fuse_act ? I : raw_ld;
  // moe_gu for the raw rows of `rows` rows.  Its size counts them where the pass writes them (RowNeeds::moe_pair), so
  // a pass that would write more than its workspace holds is a planning error, refused before the GEMM.
  float* raw_rows(int rows) const {
    if (size_t(rows) * size_t(K) * size_t(raw_ld) > rv.b.moe_gu_floats)
      throw std::logic_error("moe_layer: the raw gate|up rows of " + std::to_string(rows) +
                             " rows in a workspace sized for activations staged in 8 bits");
    return rv.b.moe_gu;
  }
  float* gate_up_out(int rows, bool activated) const { return activated ? rv.b.moe_act : raw_rows(rows); }
  const int ldu = s->m->need.lora;

  // enter: the normed rows the router and the experts read, and where their sum goes.
  void enter();
  // A fused round's kernels write what the next one reads, where the generic layer stages it from float32 rows in
  // a launch between them: the norm the gate|up GEMM's 8-bit rows beside the router's float32 ones, and that GEMM
  // the down GEMM's bf16 rows (in moe_act: the scratch's own bf16 rows lie over the 8-bit ones it is reading).
  bool x_staged_lin = false, x_staged_lin_q8 = false;
  bool x_staged_moe_q8 = false, x_staged_moe_mins = false;
  // x staged in 8 bits by the HC MIX before (x_staged_pass_q8): the shared expert's gate|up reads it where nothing
  // writes L.scratch before that GEMM (shexp_pass_q8, below).
  bool x_pass_q8 = false;
  const MoeScratch* msc = rv.b.moe_sc.pairs ? &rv.b.moe_sc : nullptr;
  bool round_q8 = false;       // the norm stages gate|up's 8-bit rows
  bool has_pending = false;    // a ShortConv was left pending before the layer
  const float* cur = nullptr;  // the rows before the norm
  bool router_presplit = false, staged_ok = false;
  // Gemma 4's MLP beside the experts: its normed output, in post_raw (free: no ShortConv after these experts).
  // Beside latent experts the same, down's rows as they are where the MLP has no norm after them; but where both are
  // bodies the MLP's output is x itself (mlp_into_x), written once no other reader needs x (route),
  // latent_up adding the routed value to it.
  float* const mlp_y = f.mlp >= 0 ? rv.b.post_raw : nullptr;
  const bool mlp_into_x = latent && mlp_y && f.body_only && block<MlpBlock>(s->m, f.mlp).body_only;
  const bool zero_copy_body = f.body_only && !f.post_conv;
  const float* moe_in = rv.b.h;
  float* residual = nullptr;
  float* down_out = nullptr;
  bool gate_up_mins() const { return moe_q8_mins(f.gate_up) || (f.separate_gate_up && moe_q8_mins(f.up)); }
  // The router reads x as the kernel before staged it (x_staged_lin), not its float32 rows.
  bool router_staged() const {
    return staged_ok && x_staged_lin && x_staged_lin_q8 == f.router.q8_inputs() && can_stage_lin(f.router, H, R, L) &&
           !f.router_in && !f.from_side;
  }
  // The router's launch leaves L.scratch's staged rows as they are: it reads them, or x's float32 rows (a float32 or
  // bf16 router on 16 rows or fewer, or a round's: router_f32, linear_f32).
  bool router_keeps_scratch() const {
    return router_staged() || ((f.router.round.f32 || f.router.round.b16) && (R <= 16 || L.round_rows));
  }

  // route: each row's experts and their weights (moe_idx, moe_w).
  void route();
  // Its first part, on the rows the router reads (r_rows), through the expert cache's plan and the copies beside: what
  // a round's READ of the side rows launches ahead of the layer's mixer where routes_ahead (moe_route_ahead).
  void route_experts(const float* r_rows);
  void experts_in();
  void experts_out();
  // A round's latent experts routed from the side rows, whose copies run beside (cache_beside), on a router that reads
  // those rows as they are (router_f32: the READ's 8-bit rows staged for the mixer stay in L.scratch).  Its routing
  // skips grouping into the MoE scratch (routes_grouped checks !routes_ahead), so nothing route_experts launches reads
  // or writes what the mixer, its HC WRITE and the FFN READ between them do, and PCIe-behind-mixer overlap stays on
  // for E <= 256 in multi-row verify rounds too.
  bool routes_ahead() const {
    return cache_beside && f.from_side && !f.router_in && !f.lora && gemm_router_takes(f.router, E, R, L);
  }
  // The same decision at the side READ and the MoE. Only the split path stages into the round's private MoE
  // buffers throughout. The latent projection must leave the READ's first R staged rows for the mixer.
  bool overlaps_split() const {
    return fused && mlp_into_x && gateless && !f.separate_gate_up && !f.paged_any_pageable_cold &&
           f.latent_down.q8_inputs() && H % 32 == 0 && L.scratch && L.scratch->q8_round_cap >= 2 * size_t(R) * H &&
           splits_misses();
  }
  bool products_ahead = false;
  void start_split();
  // Whether the routing groups the pairs in the MoE scratch too (moe_route_counted's group_sc, route_pregrouped).
  bool routes_grouped() const {
    return !routes_ahead() && routes_counted() && ps.round && R >= 2 && E <= 256 && K <= 16 && msc && msc->tasks &&
           !f.paged_any_cpu_compute && !f.lora && !(R > 1 ? f.paged_gather_multi : f.paged_gather_r1) &&
           !splits_misses();
  }
  bool routes_counted() const {
    return fused && R <= FLYX_MAX_ROWS && f.route_histogram && !f.router_logit_b &&
           !f.router_bias_on_logits && E <= 512;
  }
  bool route_pass256 = false;
  int route_pregrouped = 0;
  MoeScratch msc16;

  // place_shared_expert: whether the shared expert runs before, beside or after the routed ones.
  void place_shared_expert();
  void run_shared_body_on(const Launch& L_sh);
  void run_shared_body() { run_shared_body_on(L); }
  void start_shared_side();
  bool can_overlap_shared = false, shared_on_side = false;
  // On the side stream from the HC read on, beside the router and the routing too (run; side_ahead): its gate|up rows
  // in shared_proj, as the router's logits are in proj.
  bool shared_from_read = false;
  bool shared_body_done = false, shared_side_active = false;
  bool shared_sum_deferred = false;
  // direct_down's grouped dp4a down projection, whose kernels wait before they trigger, is the last kernel on st
  bool down_waits_first = false;
  SharedExpertSum shared_pass;
  bool shexp_pass_q8 = false;  // set around the one call that runs the shared expert before anything writes L.scratch
  // x's two roundings from one read before the shared expert runs (stage_x_both): its gate|up's per-row INT8 rows in
  // L.scratch (shexp_x_i8, set around that call) and the routed experts' one-term FP4 planes in the MoE stage buffer,
  // which their gate|up reads as they are (x_planes).
  bool stage_x_both();
  bool shexp_x_i8 = false;
  MoeStaged x_planes = MoeStaged::none;

  // The routed experts, a slice of the rows at a time: those whose pairs the scratch holds at once (group_rows).
  struct Slice {
    int rows;
    bool whole;  // every row of the pass
    const float* in;
    const int *idx, *lora_ids;
    const float* w;
    float* out;
    size_t at;  // its first row's floats into [R][H]
  };
  int slice_rows() const {
    return !ps.round && msc && msc->group_rows > 0 && R > msc->group_rows ? msc->group_rows : R;
  }
  Slice slice(int r0, int most) const {
    const int rows = std::min(most, R - r0);
    const size_t pair = size_t(r0) * K, at = size_t(r0) * H, x_at = size_t(r0) * Hx;
    if (size_t(rows) * size_t(K) * size_t(Hx) > rv.b.moe_gu_floats)
      throw std::logic_error("moe_layer: the experts' output rows of " + std::to_string(rows) +
                             " rows past the workspace");
    return {rows,
            rows == R,
            moe_in + x_at,
            rv.b.moe_idx + pair,
            rv.b.lora_ids ? rv.b.lora_ids + pair : nullptr,
            rv.b.moe_w + pair,
            down_out + x_at,
            at};
  }
  // How a slice's gate|up step left the activations for its down GEMM, in moe_act but where said.
  struct Activations {
    int grouped = 0;        // the rows a task of gate|up's grouping, which down may read again
    bool q8_ready = false;  // staged in 8 bits: in the scratch, or in moe_act (in_act)
    bool in_act = false;    // then down reads them through act_sc
    MoeScratch act_sc;
    bf16* act_bf16 = nullptr;  // bf16 rows
    uint8_t* act8 = nullptr;   // 8-bit rows of an MXFP4 pass
    bool act16 = false;        // bf16 rows of an NVFP4 pass (option moe_act16)
    bool round16 = false;      // float32 rows to round as those are, where gate|up and its activation are not fused
    int dn_terms = kMoeA4Terms;
    void set_in_act(const MoeScratch& sc) {
      act_sc = sc;
      in_act = q8_ready = true;
    }
    const MoeScratch* scratch(const MoeScratch* sc) const { return in_act ? &act_sc : sc; }
  };
  MoeQ8Out act_q8(int rows) const { return moe_q8_out_in(rv.b.moe_act, rows * K, I, moe_q8_mins(f.down)); }
  bf16* act_as_bf16() const { return reinterpret_cast<bf16*>(rv.b.moe_act); }
  // The gate|up GEMMs' 8-bit inputs: whether a round reads them, and whether the kernel before this layer staged them.
  bool rounds_q8(int rows) const {
    return moe_round_q8(f.gate_up, rows, K, Hx, msc, L) &&
           (!f.separate_gate_up || moe_round_q8(f.up, rows, K, Hx, msc, L));
  }
  bool staged_before() const {
    return staged_ok && ps.round && x_staged_moe_q8 && (x_staged_moe_mins || !gate_up_mins());
  }
  bool rows_staged() const { return round_q8 || (staged_before() && rounds_q8(R)); }
  // Whether a gate and up stored apart can run as one GEMM: halves of I rows in one format.
  bool halves_fuse() const {
    const ExpertMat &gate = f.gate_up, &up = f.up;
    return fused && gate.N == I && up.N == I && gate.packed() == up.packed() &&
           (gate.packed() ? gate.blk.dtype == up.blk.dtype : (gate.q && up.q));
  }
  // Whether one gate|up matrix's dp4a GEMM writes its activations in down's 8 bits (act_q8).
  bool dp4a_writes_q8(int rows) const {
    return fused && !f.act.bias && rv.b.moe_act && (moe_act_base(f.act) || gateless) &&
           moe_dp4a_q8out_takes(f.gate_up, rows, K, I, Hx, msc, L, nullptr, f.act.kind);
  }
  bool mmq_gate_up_q8(const Slice& x, Activations& a, const ExpertGroupTable* gt);
  uint8_t* act8_pass(const Slice& x) const;
  // Whether the activation's own launch may write down's 8-bit rows (swiglu_moe_q8) where down reads such: not in a
  // pass whose down reads MXFP8 ones.
  bool activation_to_q8() const {
    if (!ps.round && msc && msc->mxfp8_passes) return false;
    if (!f.separate_gate_up) return fused && gateless;
    return fused && f.act.kind == FLYX_MOE_SWIGLU && !f.act.bias && !moe_situ_exact(L, R, f.gate_up);
  }
  void act_rows(const Slice& x) {
    moe_act_rows(raw_rows(x.rows), raw_ld, I, f.act, x.idx, rv.b.moe_act, I, x.rows * K, st,
                 moe_situ_exact(L, R, f.gate_up));
  }
  void activate(const Slice& x, Activations& a, bool to_q8);
  void lora_gate_up(const Slice& x);
  void lora_down(const Slice& x);

  // Experts resident as one matrix a projection: a layer all on the device, a drafter's.
  void resident_experts();
  void resident_gate_up(const Slice& x, bool q8_in, Activations& a);
  void resident_gate_and_up(const Slice& x, bool q8_in, Activations& a);
  void resident_down(const Slice& x, const Activations& a);

  // Experts in paged groups, on the device or read in place from their host pages.
  void paged_experts();
  bool gathered_round();
  bool takes_hybrid() const;
  void hybrid_experts();
  void split_products(const Launch& on);
  void split_experts();
  void direct_experts();
  bool pass_gathered(const Slice& x);
  void reduce_shared(const Slice& x, bool share);
  void direct_gate_up(const Slice& x, Activations& a);
  void direct_gate_and_up(const Slice& x, Activations& a);
  void direct_down(const Slice& x, const Activations& a);
  void nvfp4_down(const Slice& x, const Activations& a);
  bool act16_pass(int rows) const;
  bool next_takes_sum() const;
  // The groups at their own addresses, a launch each: never a cached layer's, whose rounds move experts by its table.
  const auto& direct_groups() const {
    if (f.paged_cache)
      throw std::logic_error("paged expert_group: a round or pass of a cached layer on kernels that do not read the "
                             "group tables");
    if (ps.direct_expert_epoch)
      *ps.direct_expert_epoch = s->m->expert_base_epoch.load(std::memory_order_relaxed);
    return f.paged_groups;
  }
  // A separately stored gate or up reads its groups through a table on the packed 8-bit block kernels alone (an
  // NVFP4 matrix as their view in rounds of 8-bit inputs), every chunk's rows staged in 8 bits (else the a16h
  // kernels, which read no table); otherwise the per-group bank loop on each group's own pointers.
  bool sep_table(const ExpertMat& w, int rows) const {
    if (!tables || biased || !msc || !msc->q8_a) return false;
    const size_t chunk_rows = size_t(std::min(rows, std::max(1, msc->chunk_rows)));
    return moe_separate_table_takes(w, rows, K, Hx, msc, L) && msc->q8_capacity() >= chunk_rows * size_t(Hx);
  }
  bool sep_tables(int rows) const { return sep_table(f.gate_up, rows) && sep_table(f.up, rows); }
  // tables: the uniform groups' ExpertGroupTable reads every expert (no adapters).  A gate|up matrix's grouped
  // kernels take it (gu_by); a separately stored gate and up each run GEMMs of their own (sep_table), and down's
  // grouped kernels take it either way (dn_by).  Expert biases (gpt-oss's) are the layer's experts', read by their
  // ids: the grouped dp4a and MXFP4 GEMMs alone take them, over all the experts at once (never a gather's copies, a
  // hybrid's rounds or a bank, whose ids are slots), the others' layers run the per-group loop.  BF16 experts read
  // the table beside biases and adapters too (has_table, GroupedMoe::bf16): their per-group loop runs other kernels in
  // a pass.
  const bool biased = f.act.bias || f.down_b;
  const bool has_table = f.paged_group_bases_dev && f.paged_group_experts > 0 && opts(L).moe_tables;
  const bool tables = has_table && !f.lora;
  const ExpertGroupTable gt_gu = group_table(f, f.gate_up, f.paged_gu), gt_up = group_table(f, f.up, f.paged_up),
                         gt_dn = group_table(f, f.down, f.paged_dn);
  GroupedMoe gu_by = GroupedMoe::none, dn_by = GroupedMoe::none;
  bool all_dp4a() const { return gu_by == GroupedMoe::dp4a && dn_by == GroupedMoe::dp4a; }
  // A round whose projections are all bf16 rows read through the groups' tables.
  bool bf16_round() const {
    return ps.round && has_table && f.gate_up.bf16_rows() && f.down.bf16_rows() &&
           (!f.separate_gate_up || f.up.bf16_rows());
  }
  bool dn_q8() const { return dn_by == GroupedMoe::dp4a || dn_by == GroupedMoe::blocks; }
  // The shared expert's product goes in with the weighted sum of the routed experts' pairs.
  bool can_share_sum = false;
  bool sum_takes_shared() const { return can_share_sum && (shared_body_done || can_overlap_shared); }

  // leave: the sum to the residual, a ShortConv or the next block, the shared expert's product added.
  void leave();
  void latent_tail();
};

void MoeRun::enter() {
  // The fused layer reads paged expert groups on FLYX_MAX_ROWS rows at most: a wide round's are the generic
  // layer's, its boundary too (plan.cpp fused_takes_wide).
  if (ps.round && R > FLYX_MAX_ROWS && fused_boundary)
    throw std::logic_error("moe_layer: a wide round on the fused layer (plan.cpp fused_takes_wide)");

  x_pass_q8 = x_staged_pass_q8(ps, fused, L);
  if (ps.res) {
    x_staged_lin = ps.res->x_staged;
    x_staged_lin_q8 = ps.res->x_staged_q8;
    x_staged_moe_q8 = ps.res->x_staged_moe_q8 && !latent;  // (x staged for experts that read latent_in)
    x_staged_moe_mins = ps.res->x_staged_moe_mins;
    ps.res->x_staged = false;
    ps.res->x_staged_moe_q8 = false;
  }
  // (the norm staging the experts' 8-bit rows: not where they read latent_in)
  round_q8 = !f.body_only && !f.separate_gate_up && !latent && fused && ps.round &&
             moe_round_q8(f.gate_up, R, K, H, msc, L);
  bool norm_done = false;
  cur = rv.b.x;

  has_pending = ps.res && ps.res->pending.post_raw != nullptr;
  const bool can_fuse_sub = has_pending && fused_boundary && ps.round && f.res_query && post_conv_pends(rv.b, H) &&
                            (ps.res->res_n + int(ps.res->pending.res_push) + 1) <= 64;
  if (can_fuse_sub) {
    const PendingPostConv pend = ps.res->pending;
    const SublayerPostConv spc = make_sublayer_post_conv(ps, pend);
    float* x_src = ps.res->x_cur ? ps.res->x_cur : rv.b.x;
    float* x_dst = (x_src == rv.b.x) ? rv.b.post_out : rv.b.x;
    SublayerNorm nmode = SublayerNorm::None;
    if (f.loop_rank == 0) nmode = (round_q8 && H % 32 == 0) ? SublayerNorm::MoeQ8 : SublayerNorm::F32;
    sublayer_boundary(ps, pend.sconv, spc, x_src, x_dst, f.res_query, 1,
                      nmode == SublayerNorm::None ? rv.b.attn_in : nullptr, nmode, f.norm.w, f.norm.offset,
                      f.norm.eps, rv.b.h, msc, gate_up_mins());
    if (pend.res_push) ++ps.res->res_n;
    ps.res->pending = {};
    ps.res->x_cur = x_dst;
    norm_done = (nmode != SublayerNorm::None);
    cur = rv.b.attn_in;
  } else {
    if (has_pending) flush_pending_post_conv(ps, false);
    const float* cur_x = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
    cur = cur_x;
    if (f.res_query) {
      if (ps.res && ps.res->paged_rows) {
        attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, cur_x, f.res_query, 1, R, H, rv.b.attn_in, st,
                          !ps.round && opts(L).attn_res_lean);
      } else {
        attn_res_mix(rv.b.res_bank, ps.res->res_n, cur_x, f.res_query, 1, R, H, rv.b.attn_in, st,
                     !ps.round && opts(L).attn_res_lean);
      }
      cur = rv.b.attn_in;
    }
  }
  // The next attention's controllers, queries, ShortConv taps, sink, norm, relative bias and Q clip (option warm,
  // bit 16), while this MoE runs: 207.5 -> 211.5 tok/s, 35k-token prompt 159.5 -> 163.3 (its K and V blocks too: a
  // loss).
  if (s->expert_side.st && (opts(L).warm & 16) && ps.next_attn && ps.round) {
    const RelAttnBlock& a = *ps.next_attn;
    const size_t HH = size_t(a.hidden), kvd = size_t(a.nkv) * a.hd;
    L2Ranges ctrl, small;  // L2Ranges holds 12 ranges
    if (a.loop_rank > 0)
      for (int j = 0; j < 3; ++j) {
        const size_t rk = size_t(a.loop_rank);
        add_round(ctrl, a.loop_ctrl[j].down, rk * 2 * HH);
        if (a.loop_ctrl[j].stacked) add_round(ctrl, a.loop_ctrl[j].gain_forget, rk * 2 * HH);
      }
    small.add(a.res_query, a.res_query_bytes());
    small.add(a.k_conv, kvd * a.conv * 4);
    small.add(a.v_conv, kvd * a.conv * 4);
    small.add(a.post_conv, HH * a.conv * 4);
    small.add(a.w_sink.w, size_t(a.nh) * HH * 2);
    small.add(a.q_norm_in.w, HH * 4);
    small.add(a.rel_bias, size_t(a.rel_extent) * a.d_rel * 4);
    small.add(a.q_clip_w, size_t(a.nh) * a.hd * 4);
    warm_side(ps, ctrl);
    warm_side(ps, small);
  }
  // The router's bf16 rows written by the norm where gemm would stage them: not where moe_route_pass or
  // moe_route_pass256 takes the router's weights, which read float32 rows (exact weights up to 128 experts, as
  // gpt-oss's and Inkling-2's, in passes of any length; bf16 weights of 129 to 512 experts in passes of 256 rows or
  // more).  Not a body_only block's, so its rows are rv.b.h (moe_in below); nor a router's with an input of its own,
  // or with float32 inputs in every pass (FLYX_ACT_F32: can_bf16_presplit), or one reading side rows (from_side).
  // moe_route_pass256 rounds its rows to bf16 and selects on the gated scores: never a FLYX_ACT_F32 router's, nor one
  // with the bias on the logits.
  const bool router_route256 = !f.expert_scale && !f.router_bias_on_logits && !f.router.f32_inputs &&
                               moe_route_pass256_takes(rv.b.h, H, f.router.round, R, E, H, K, L);
  router_presplit = !ps.round && fused && opts(L).prefill_proj_fuse && !f.body_only && !f.router_in &&
                    !f.from_side && !router_route256 &&
                    !moe_route_pass_takes(rv.b.h, H, f.router.round, R, E, H, K, L) &&
                    can_bf16_presplit(f.router, R, H, L);
  if (f.loop_rank > 0) {
    const float* msg = rv.b.loop_msg + size_t(3) * R * H;
    if (loop_as_round(ps)) {
      const LoopGate gate = loop_gate(f.loop_ctrl, cur, msg, rv.b.attn_in);
      loop_control(&gate, 1, R, H, f.loop_rank, rv.b.ctrl_scratch, L);
      cur = rv.b.attn_in;
    } else if (fused) {
      apply_loop_ctrl_norm(cur, msg, R, H, f.loop_rank, f.loop_ctrl, f.norm, rv.b.ctrl_cat, rv.b.ctrl_gate,
                           rv.b.ctrl_gf, rv.b.h, H, L, router_presplit ? L.scratch->abuf : nullptr);
      norm_done = true;
    } else {
      apply_loop_ctrl(cur, msg, R, H, f.loop_rank, f.loop_ctrl, rv.b.ctrl_cat, rv.b.ctrl_gate, rv.b.ctrl_gf,
                      rv.b.attn_in, fused, L);
      cur = rv.b.attn_in;
    }
  }

  // Gemma 4's MLP beside the experts, first: its scratch (h, proj, act) is theirs after it (but mlp_into_x's, route).
  if (mlp_y && !mlp_into_x) {
    const auto& sm = block<MlpBlock>(s->m, f.mlp);
    const bool sm_norm_staged = !f.body_only && !f.res_query && f.loop_rank == 0 && cur == rv.b.x && fused &&
                                x_staged_lin && x_staged_lin_q8 == sm.w_gu.q8_inputs();
    mlp_body_impl(const_cast<float*>(cur), sm, R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L, fused, false,
                  mlp_y, nullptr, 0, sm_norm_staged, nullptr, false);
  }
  if (zero_copy_body) {
    moe_in = cur;
  } else if (f.body_only) {
    CK(cudaMemcpyAsync(rv.b.h, cur, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
  } else if (!norm_done && !(latent && f.from_side)) {  // (latent experts beside side rows read no normed rows)
    if (round_q8)
      rmsnorm_moe_q8(cur, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, *msc, gate_up_mins(), st);
    else if (router_presplit)
      rmsnorm_split(cur, H, f.norm.w, f.norm.offset, f.norm.eps, R, H, L, false, rv.b.h);
    else
      rmsnorm(cur, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, st);
  }
  staged_ok = fused && f.body_only && cur == rv.b.x && !norm_done;
  residual = ps.res && ps.res->x_cur ? ps.res->x_cur : rv.b.x;
  // (Gemma 4's experts beside an MLP: their sum into h, free past their gate|up GEMMs, for the norm after them; latent
  // experts': into latent_out, Hx wide, for latent_norm)
  down_out = latent      ? rv.b.latent_out
             : f.post_conv ? rv.b.post_raw
             : mlp_y       ? rv.b.h
                           : (zero_copy_body && f.shared_inter ? rv.b.h : residual);
}

void MoeRun::route() {
  // What the router and a latent block's latent_down read: the pass's side rows (routed_from_side: an HC READ's second
  // read, or an MTP's side norm, written before this block in its layer: open's rule), else the experts' rows
  if (f.from_side && !rv.b.side) throw std::logic_error("cuda: an MoE block routed from side rows the pass has not");
  const float* const r_rows = f.from_side ? rv.b.side : moe_in;
  const bool staged_mlp = ps.res && ps.res->x_staged_i8_row;
  if (staged_mlp) {
    // Consume the READ's rows before routing or latent_down reuses the scratch. Both take r_rows from side.
    if (!mlp_into_x || !f.from_side || cur != residual)
      throw std::logic_error("cuda: staged MLP input requires latent experts on separate side rows");
    ps.res->x_staged_i8_row = false;
    relu2_body(residual, block<MlpBlock>(s->m, f.mlp), R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L,
               fused, nullptr, false, Relu2Rows::i8_row);
  }
  if (ps.routed_ahead != &f) route_experts(r_rows);
  if (latent) {
    // latent_down's rows, the experts' input (latent_in, Hx wide), then the MLP body beside a body's latent experts
    // into x (mlp_into_x: the router and latent_down have read x)
    products_ahead = ps.routed_ahead == &f && overlaps_split();
    if (!products_ahead) gemm(r_rows, H, f.latent_down, Hx, H, rv.b.latent_in, Hx, R, false, L);
    moe_in = rv.b.latent_in;
    if (mlp_into_x && !staged_mlp) {
      if (cur != residual) throw std::logic_error("cuda: latent experts' MLP body beside rows other than x");
      mlp_body_impl(residual, block<MlpBlock>(s->m, f.mlp), R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L,
                    fused, false, nullptr, nullptr, 0, false, nullptr, false);
    }
  }
  // Option moe_pairs_f16: a prompt pass's down pairs in binary16 where every expert kernel of the pass writes them
  // so: the format is the layer's (its resident experts', else its cold ones'), not the path's, so the mapped, CPU and
  // generic paths round the same pairs the same way.  A layer with down biases keeps float32 pairs: the sums of
  // binary16 pairs add no biases (moe.cu launch_weighted_sum).
  msc = moe_pairs16_view(f, msc, ps.round, R, L, msc16);
}

void MoeRun::route_experts(const float* r_rows) {
  const float* router_x = r_rows;
  if (f.router_in) {  // the router's own input (act: free here)
    rmsnorm(cur, H, f.router_in, 0.f, f.router_eps, rv.b.act, H, R, H, st);
    router_x = rv.b.act;
  }
  // A pass's router on exact weights where moe_route_pass takes it, its routing in the same launch but for 33 to 128
  // experts in a pass of up to 256 rows (fusion=0 always: linear_f32_pass's logits, then moe_route, the same experts
  // and weights); bf16 weights of 129 to 512 experts in passes of 256 rows or more, fused (moe_route_pass256);
  // else, and for a block with expert scales (moe_route's alone), the router's GEMM, then moe_route.  The fused routers
  // select by the gated scores: a router with the bias on the logits takes linear_f32_pass's logits (or its GEMM's,
  // FLYX_ACT_F32's router_f32_pass or linear_f32_pass past 128 experts), then moe_route with bias_on_logits, fused or
  // not.
  route_pass256 = !ps.round && fused && !f.expert_scale && !f.router_bias_on_logits && !f.router.f32_inputs &&
                  moe_route_pass256_takes(router_x, H, f.router.round, R, E, H, K, L);
  const bool route_pass = !f.expert_scale && moe_route_pass_takes(router_x, H, f.router.round, R, E, H, K, L);
  bool histogram_done = false;
  if (route_pass256) {
    moe_route_pass256(router_x, H, f.router.round, R, E, H, K, f.router_bias, f.gating_sigmoid, f.norm_weights,
                      f.norm_eps, f.route_scale, rv.b.moe_idx, rv.b.moe_w, L, f.router_logit_b);
  } else if (route_pass && fused && !f.router_bias_on_logits) {
    moe_route_pass(router_x, H, f.router.round, R, E, H, K, f.router_bias, f.gating_sigmoid, f.norm_weights, f.norm_eps,
                   f.route_scale, rv.b.moe_idx, rv.b.moe_w, rv.b.proj, L, f.router_logit_b);
  } else {
    if (route_pass) linear_f32_pass(router_x, H, f.router.round, E, H, rv.b.proj, E, R, false, st);
    else if (router_presplit || router_staged()) gemm_presplit(f.router, E, H, rv.b.proj, E, R, false, L);
    else if (!gemm_router(router_x, H, f.router, E, H, rv.b.proj, E, R, L))
      gemm(router_x, H, f.router, E, H, rv.b.proj, E, R, false, L);
    if (routes_counted()) {
      const bool can_group = routes_grouped();
      if (moe_route_counted(rv.b.proj, f.router_bias, R, E, K, f.gating_sigmoid, f.norm_weights, f.norm_eps,
                            f.route_scale, rv.b.moe_idx, rv.b.moe_w, f.route_histogram + (ps.round ? E : 0), L,
                            can_group ? msc : nullptr, can_group ? 4 : 0, f.expert_scale))
        route_pregrouped = 4;
      histogram_done = true;
    } else {
      moe_route(rv.b.proj, f.router_bias, R, E, K, f.gating_sigmoid, f.norm_weights, f.norm_eps, f.route_scale,
                rv.b.moe_idx, rv.b.moe_w, L, f.router_logit_b, false, f.expert_scale, f.router_bias_on_logits);
    }
  }

  // The adapters' experts by their ids, which a mapped layer's routes are no longer once placed in slots
  if (f.lora)
    CK(cudaMemcpyAsync(rv.b.lora_ids, rv.b.moe_idx, size_t(R) * K * sizeof(int), cudaMemcpyDeviceToDevice, st));
  if (f.route_histogram && !histogram_done)
    moe_place_ids(rv.b.moe_idx, R * K, E, nullptr, f.route_histogram + (ps.round ? E : 0), nullptr, st);
  if (cache_runs) experts_in();
}

void MoeRun::experts_in() {
  if (cache_beside) {
    // (a layer the pass has visited before: a loop's, or an MTP's at its last step)
    const auto& moving = ps.res->experts_moving;
    if (std::find(moving.begin(), moving.end(), f.paged_cache) != moving.end()) settle_experts(ps);
  }
  if (splits_misses()) {
    const int share = s->m->opt.expert_cache_cpu_share;
    const ExpertCacheSplit split{rv.b.hybrid_box, rv.b.hybrid_visit, f.paged_cache_handed,
                                 share < 0 ? 500 : share, f.paged_split, R,
                                 f.route_histogram ? f.route_histogram + E : nullptr};
    expert_cache_plan_split(*f.paged_cache, split, rv.b.moe_idx, R * K, L);
  } else {
    expert_cache_plan(*f.paged_cache, rv.b.moe_idx, R * K, L);
  }
  if (!cache_beside) return expert_cache_in(*f.paged_cache, st);
  CK(cudaEventRecord(s->experts_in.fork, st));
  CK(cudaStreamWaitEvent(s->experts_in.st, s->experts_in.fork, 0));
  expert_cache_in(*f.paged_cache, s->experts_in.st);
  CK(cudaEventRecord(s->experts_in.join, s->experts_in.st));
}

void MoeRun::experts_out() {
  if (!cache_beside) {
    expert_cache_out(*f.paged_cache, st);
    return expert_cache_settle(*f.paged_cache, st);
  }
  CK(cudaEventRecord(s->experts_out.fork, st));
  for (cudaEvent_t e : {s->experts_out.fork, s->experts_in.join}) CK(cudaStreamWaitEvent(s->experts_out.st, e, 0));
  expert_cache_out(*f.paged_cache, s->experts_out.st);
  ps.res->experts_moving.push_back(f.paged_cache);
}

void MoeRun::place_shared_expert() {
  can_overlap_shared =
      f.shared_inter > 0 && ps.round && !latent && !f.post_conv && !mlp_y && !f.lora &&
      rv.b.post_raw && rv.b.proj && rv.b.act &&
      rv.b.post_raw != rv.b.moe_act && rv.b.proj != rv.b.moe_act && rv.b.act != rv.b.moe_act &&
      rv.b.post_raw != rv.b.moe_gu && rv.b.proj != rv.b.moe_gu && rv.b.act != rv.b.moe_gu;
  // Fork the Q8 shared expert onto L.side beside the routed experts on st: their outputs (post_raw vs down_out) and
  // scratch (side_scratch q8/side_parts/side_count vs MoeScratch/round_count) are disjoint, hiding the shared expert
  // inside routed MoE launch/PCIe stalls with bit-identical results (Gate 4; fusion=0 stays sequential for Gate 2).
  shared_on_side =
      fused && can_overlap_shared && R <= FLYX_MAX_ROWS && L.side && L.side->st && opts(L).side_stream && L.scratch &&
      down_out != moe_in && rv.b.post_raw != down_out && rv.b.proj != down_out && rv.b.act != down_out &&
      f.shared_gu.q8_inputs() && f.shared_down.q8_inputs();
  // From the HC read on, beside the router, routing and any expert-cache plan and copies too, where the side stream goes
  // ahead of st (the GPU's own table or the options: BackendOptions::side_ahead), its gate|up rows have a buffer of
  // their own and the router's launch reads x's float32 rows and writes its logits alone (a float32 or bf16 router in
  // a round: router_f32, linear_f32), the routing after it the MoE scratch, and the expert cache's launches only its
  // tables, room and slots: neither branch writes what the other reads (the shared expert writes shared_proj,
  // L.scratch's 8-bit rows and the side stream's sums, act and post_raw).  Only where the routed experts start it
  // first anyway (resident_experts, or direct_experts with GPU-resident shared weights — including expert_cache and
  // direct pinned cold experts — never a gathered, hybrid, or pageable-staged round, which either run the shared
  // expert on st in their copy/CPU bubble or may throw while staging before leave() joins L.side).  Its blocks go
  // ahead of the routed experts' (the side stream's priority), so it is done before their down GEMM.
  const bool shared_dense_resident =
      !paged::has_paged_weights(s->m) ||
      (ps.cur_block >= 0 && paged::is_paged_block_dense_resident(s->m, ps.cur_block));
  const bool may_gather =
      (R > 1 ? f.paged_gather_multi : f.paged_gather_r1) && s->m->opt.expert_overlap && s->gather_side.st &&
      st == s->st && rv.b.gather_rows > 0 && rv.b.gather_slot && rv.b.gather_ids && rv.b.gathered &&
      f.paged_resident_dev && f.paged_group_hosts_dev &&
      (R <= rv.b.gather_rows || (R > 1 && rv.b.gather_rows > 1 && R <= rv.b.gather_id_rows));
  const bool paged_direct_from_read =
      f.paged_groups.empty() || f.paged_all_resident ||
      (!ps.batch && !f.paged_any_pageable_cold && !f.paged_any_cpu_compute && !may_gather &&
       shared_dense_resident);
  shared_from_read = s->m->opt.side_ahead && shared_on_side && rv.b.shared_proj && !f.router_in && !router_staged() &&
                     (f.router.round.f32 || f.router.round.b16) && paged_direct_from_read;
}

void MoeRun::run_shared_body_on(const Launch& L_sh) {
  if (!f.shared_inter || shared_body_done) return;
  shared_body_done = true;
  const int I_shared = f.shared_inter, gu_n = gateless ? I_shared : 2 * I_shared;
  const int act = gateless ? FLYX_MOE_RELU2 : FLYX_MOE_SWIGLU;
  const float limit = moe_relu2_limit(f.act);
  float* const gu_rows = shared_from_read ? rv.b.shared_proj : rv.b.proj;
  // Beside the router its first launch starts once the read has ended, not as a programmatic dependent of it: the
  // layer waits for the router, and blocks of a stream that goes ahead held the router's back while they waited for
  // the read too (RTX 5070 Ti, Qwen4-35B-A3B: it ended 9 us after the read where 3.3 do).
  KernelOptions in_order = opts(L_sh);
  in_order.pdl = in_order.pdl && !shared_from_read;
  Launch first = L_sh;
  first.opt = &in_order;
  if (fused) {
    const bool sh_staged = (staged_ok && x_staged_lin && router_keeps_scratch() &&
                            x_staged_lin_q8 == f.shared_gu.q8_inputs() && can_stage_lin(f.shared_gu, H, R, L_sh)) ||
                           (shexp_pass_q8 && L_sh.scratch == L.scratch && f.shared_gu.q8_inputs());
    if (!gateless && sh_staged && R <= 16 && f.shared_gu.packed() && f.shared_down.q8_inputs() &&
        gemm_blocks_round_glu_takes(f.shared_gu.blk.data(), int(f.shared_gu.blk.size()), R, I_shared, L_sh)) {
      const RoundGlu glu{gu_rows, 2 * I_shared, I_shared};
      Launch gu = first;
      gu.glu = &glu;
      gemm_presplit(f.shared_gu, 2 * I_shared, H, gu_rows, 2 * I_shared, R, false, gu);
      const Scratch act_q8 = glu_inputs(*L_sh.scratch);
      Launch down = L_sh;
      down.scratch = &act_q8;
      gemm_presplit(f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, down);
    } else {
      if (sh_staged) gemm_presplit(f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, first);
      else if (shexp_x_i8 && L_sh.scratch == L.scratch)
        gemm_blocks_i8_row_staged(f.shared_gu.blk[0], H, gu_rows, gu_n, R, false, first);
      else gemm(moe_in, H, f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, first);
      if (can_stage_lin(f.shared_down, I_shared, R, L_sh) && I_shared % 64 == 0) {
        swiglu_split(gu_rows, gu_n, I_shared, R, L_sh, f.shared_down.q8_inputs(), nullptr, {}, act, false, limit);
        gemm_presplit(f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
      } else {
        swiglu(gu_rows, gu_n, I_shared, rv.b.act, I_shared, R, L_sh.st, act, false, limit);
        gemm(rv.b.act, I_shared, f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
      }
    }
  } else {
    gemm(moe_in, H, f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, L_sh);
    swiglu(gu_rows, gu_n, I_shared, rv.b.act, I_shared, R, L_sh.st, act, false, limit);
    gemm(rv.b.act, I_shared, f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
  }
}

void MoeRun::start_shared_side() {
  if (!shared_on_side || shared_body_done) return;
  const Scratch side_scr = side_scratch(*L.scratch);
  Launch on = L;
  on.st = L.side->st;
  on.scratch = &side_scr;
  on.side = nullptr;
  CK(cudaEventRecord(L.side->fork, st));
  CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
  run_shared_body_on(on);
  CK(cudaEventRecord(L.side->join, on.st));
  // In a capture the side stream lets go of the branch's last kernel once the join holds it (leave() waits on the
  // join; every branch forked onto the side stream waits on its own fork first).  Kept, it would be a dependency of
  // the next branch too, and with that second edge out the graph runs the HC block's scatter after the join on
  // another stream than the routed experts' down projection: its programmatic dependency on that projection becomes
  // a full one (the scatter starts only once the projection has ended).
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(on.st, &capturing));
  if (capturing == cudaStreamCaptureStatusActive)
    CK(cudaStreamUpdateCaptureDependencies(on.st, nullptr, nullptr, 0, cudaStreamSetCaptureDependencies));
  shared_side_active = true;
}

// The adapters' second products on gate's and up's rows (moe_gu [R K][2 I]: gateless experts have none), their first
// (one a for every expert) on the rows the experts read.
void MoeRun::lora_gate_up(const Slice& x) {
  if (f.lora.in_rank <= 0) return;
  lora_begin(rv, f.lora.down_in(), f.lora.in_rank, x.in, H, H, x.rows, ldu, L);
  lora_ready(rv, f.lora.down_in(), f.lora.in_rank, x.in, H, H, x.rows, ldu, L);
  moe_lora_gate_up(rv.b.lora, ldu, x.lora_ids, x.rows, K, f.lora.b[0], f.lora.rank[0], f.lora.scale[0], f.lora.b[1],
                   f.lora.rank[1], f.lora.scale[1], I, raw_rows(x.rows), raw_ld, st);
}

// Down's adapter: v = sum_k w_k (a[e_k] act_k) a row, then out += b (scale v).
void MoeRun::lora_down(const Slice& x) {
  if (f.lora.out_rank <= 0) return;
  moe_lora_down(rv.b.moe_act, I, x.lora_ids, x.w, x.rows, K, f.lora.a_out, I, f.lora.out_rank, rv.b.lora, ldu, st);
  LoraUp up;
  up.b[0] = f.lora.b[2];
  up.n[0] = H;
  up.rank[0] = f.lora.out_rank;
  up.scale[0] = f.lora.scale[2];
  up.linears = 1;
  lora_up_any(rv, up, x.out, H, x.rows, ldu, L);
}

// moe_gu's rows activated: with to_q8, where down reads 8-bit rows, into the scratch in those; else into moe_act.
void MoeRun::activate(const Slice& x, Activations& a, bool to_q8) {
  lora_gate_up(x);
  if (to_q8 && moe_round_q8_down(f.down, x.rows, K, I, msc, L)) {
    swiglu_moe_q8(raw_rows(x.rows), raw_ld, I, x.rows * K, *msc, moe_q8_mins(f.down), st, f.act.kind,
                  moe_relu2_limit(f.act));
    a.q8_ready = true;
    return;
  }
  act_rows(x);
  if (a.round16) round_rows_bf16(rv.b.moe_act, I, I, x.rows * K, st);
}

// The block kernels' gate|up GEMM of experts with no gate, writing down's 8-bit rows itself; false where either
// projection's kernel refuses them.
bool MoeRun::mmq_gate_up_q8(const Slice& x, Activations& a, const ExpertGroupTable* gt) {
  if (!fused || !gateless || f.act.bias || !rv.b.moe_act ||
      !moe_mmq_fast_q8out_takes(f.gate_up, x.rows, K, I, Hx, msc, L, f.act.kind))
    return false;
  const MoeQ8Out act = act_q8(x.rows);
  const MoeScratch down_sc = moe_down_scratch(*msc, act, x.rows * K, I);
  if (!moe_round_q8_down(f.down, x.rows, K, I, &down_sc, L)) return false;
  a.grouped = moe_bank_gate_up_mmq_q8out(x.in, Hx, f.gate_up, x.idx, x.rows, K, I, Hx, act, msc, L, gt, 0,
                                         moe_relu2_limit(f.act));
  a.set_in_act(down_sc);
  return true;
}

// Where a pass's gate|up GEMM on MXFP4 experts with MXFP8 or 8-bit inputs (gateless ones: FLYX_ACT_Q8's, in MXFP8 where
// the scratch has mxfp8_passes) stages its activations for the down GEMM (values and scales in moe_act). Both
// projections must use the same format, else each GEMM stages its own inputs with the same bits.
// Gateless experts' by the rule moe_gu was sized by.
uint8_t* MoeRun::act8_pass(const Slice& x) const {
  const auto mxfp8 = [](const ExpertMat& w) { return w.blk.mxfp8 || w.blk.mxfp8_q8; };
  const bool takes = gateless ? x.rows > FLYX_MAX_ROWS && !L.round_rows &&
                                    gateless_passes_stage_up(s->m, f, s->m->need.moe_mxfp4_q8_passes)
                              : fused && moe_mxfp4_act8_staged(f.gate_up, x.rows, L, msc) &&
                                    moe_mxfp4_act8_staged(f.down, x.rows, L, msc) && mxfp8(f.gate_up) == mxfp8(f.down);
  return takes ? reinterpret_cast<uint8_t*>(rv.b.moe_act) : nullptr;
}

void MoeRun::resident_experts() {
  start_shared_side();
  const bool q8_in = rows_staged();
  const int most = f.separate_gate_up || f.lora ? R : slice_rows();
  for (int r0 = 0; r0 < R; r0 += most) {
    const Slice x = slice(r0, most);
    Activations a;
    if (f.separate_gate_up) resident_gate_and_up(x, q8_in, a);
    else resident_gate_up(x, q8_in, a);
    resident_down(x, a);
    lora_down(x);
  }
}

void MoeRun::resident_gate_up(const Slice& x, bool q8_in, Activations& a) {
  const ExpertMat &gate = f.gate_up, &down = f.down;
  // The activations in bf16 straight into the down GEMM: an NVFP4 round's, or a pass's on MXFP4 bf16 experts (the
  // down matrix MXFP4 bf16 too): the same bits as staging them.
  if (fuse_act && ((q8_in && moe_round_bf16_down(down, R, K, I, msc, L)) ||
                   (moe_mxfp4_bf16_act_staged(gate, R, L) && moe_mxfp4_bf16_act_staged(down, R, L))))
    a.act_bf16 = act_as_bf16();
  a.act8 = act8_pass(x);
  // (a whole pass's alone: a shorter last slice could take another kernel than the slices before it)
  if (x.whole && !a.act_bf16 && !a.act8 && dp4a_writes_q8(R)) {
    const MoeQ8Out act = act_q8(R);
    const MoeScratch down_sc = moe_down_scratch(*msc, act, R * K, I);
    if (moe_grouped_dp4a_takes(down, R, K, I, &down_sc, L)) {
      a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, act, msc, L, q8_in);
      a.set_in_act(down_sc);
      return;
    }
  }
  if (!a.act8 && mmq_gate_up_q8(x, a, nullptr)) return;
  const bool activated = fuse_act || a.act8;
  a.grouped = moe_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, activated, gate_up_out(x.rows, activated),
                          gu_ld, msc, L, q8_in, a.act_bf16, a.act8);
  if (!activated) activate(x, a, activation_to_q8());
}

void MoeRun::resident_gate_and_up(const Slice& x, bool q8_in, Activations& a) {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const bool sep_q8 = fused && ps.round && rounds_q8(R);
  if (sep_q8 && halves_fuse() && R <= FLYX_MAX_ROWS && moe_act_base(f.act)) {
    if (q8_in && moe_round_bf16_down(f.down, R, K, I, msc, L)) a.act_bf16 = act_as_bf16();
    a.grouped = moe_gate_up(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_in, a.act_bf16,
                            nullptr, &up);
    return;
  }
  if (sep_q8 && !q8_in) moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), st);
  // Each unfused projection writes I rows of its own dtype into one half of [R, K, 2I].
  float* const raw = raw_rows(R);
  moe_gate_up(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, false, raw, 2 * I, msc, L, sep_q8);
  a.grouped = moe_gate_up(x.in, Hx, up, x.idx, R, K, I, Hx, f.act, false, raw + I, 2 * I, msc, L, sep_q8);
  activate(x, a, sep_q8 && activation_to_q8());
}

void MoeRun::resident_down(const Slice& x, const Activations& a) {
  // The next attention's norm of the rows the weighted sum leaves, in 8 bits as its producer writes them (in one
  // launch for a pass: moe_weighted_sum_norm), where that attention takes them (attn_layer); not in a layer-major
  // pass's sub-pass, after which the next node runs every other sub-pass first, nor where gemm takes that attention's
  // float32 rows to per-row INT8 (lin_i8_row_f32_takes: 8-bit rows would reach it quantized twice)
  const AttnBlock* na = ps.next_fused_attn;
  const bool layer_major = s->m->paged && s->m->paged->has_plan() && s->m->paged->executor().in_pass();
  const bool then_norm = x.whole && fused && na && ps.res && !ps.round && ps.sub < 0 && R > FLYX_MAX_ROWS &&
                         !f.post_conv && !layer_major && down_out == rv.b.x && !f.body_only && !f.shared_inter &&
                         !na->body_only && !na->lora && na->hidden == H && na->w_in.q8_inputs() && !residual16(ps) &&
                         !lin_i8_row_f32_takes(na->w_in, H, R, L);
  moe_down(rv.b.moe_act, I, f.down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, moe_sum_adds(f), a.scratch(msc), L,
           a.act_bf16, a.grouped, f.down_b, a.act8,
           then_norm ? NextNorm{na->norm.w, na->norm.offset, na->norm.eps} : NextNorm{}, a.q8_ready);
  if (then_norm) ps.res->normed = na;
}

void MoeRun::paged_experts() {
  // The stack's pass of a shared round's every row (Pass::batch) on expert groups off the device: shares_round
  // takes no such round.  A drafter's MoE that a sequence's own node runs in it, and run_batch's own pass of every
  // row (batch_takes), have no Pass::batch: shares_round and batch_takes alone hold those.
  if (ps.batch && !f.paged_all_resident)
    throw std::logic_error("moe_layer: a shared round on expert groups off the device");
  // HybridPool reads a layer's cold experts directly from pinned host slabs.
  if (f.paged_any_pageable_cold && !f.paged_all_resident) {
    // The decode layout's group tables hold a placeholder for a group kept in pageable memory: a round, and a prompt
    // pass on that layout (seq_limits' bound_rows), stage the groups their rows route to and point the table at them
    // (after reading the router's ids back), and every read below goes through that table.  A prompt's own layout
    // streams such groups through its arena: a pass over them anywhere else has nothing that stages them.
    if (!ps.round && !(s->m->paged && s->m->paged->plan_phase() == 1u))
      throw std::logic_error("paged expert_group: a prompt pass over experts kept in pageable memory off the decode "
                             "layout");
    if (!ps.round && !tables)
      throw std::logic_error("paged expert_group: a pass over experts kept in pageable memory on kernels that do not "
                             "read the group tables");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(st, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("paged expert_group: a captured round or pass that stages pageable experts");
    paged::stage_pageable_decode_experts(s->m, &f, rv.b.moe_idx, R * K, st);
  }
  if (splits_misses()) return split_experts();
  const auto grouped_kernel = [&](const ExpertMat& w, int columns) {
    if (!has_table) return GroupedMoe::none;
    // (gateless experts' MXFP4 blocks as the block kernels', so that every pass of a gateless layer reads the table)
    const GroupedMoe by = moe_grouped_kernel(w, R, K, columns, msc, L, biased, gateless);
    return tables || by == GroupedMoe::bf16 ? by : GroupedMoe::none;
  };
  if (!f.separate_gate_up) gu_by = grouped_kernel(f.gate_up, Hx);
  dn_by = grouped_kernel(f.down, I);
  const bool share_sum_dest_ok =
      (zero_copy_body && !moe_sum_adds(f)) ||
      (!f.body_only && !f.post_conv && !f.out_norm.w && moe_sum_adds(f) && down_out == rv.b.x);
  can_share_sum =
      fused && f.shared_inter > 0 && share_sum_dest_ok && !f.down_b && !f.lora && !mlp_y && !latent && msc &&
      msc->down_buf &&
      moe_sum_slots_shared_takes(msc->down_buf, rv.b.x, moe_in, f.shared_router, rv.b.post_raw, K, H, msc->down16);
  // In a pass the projection scratch overlays the routed pairs (moe_overlay: rv.b.proj aliases msc->down_buf).
  // Finish the shared expert before the routed experts so rv.b.post_raw (outside the overlay) holds its output
  // before routed pairs fill down_buf; the 8-bit downs (dn_q8) also require !round_q8 because round_q8 stages into
  // msc->q8_a inside the overlay.
  if (can_share_sum && !ps.round && (moe_in == rv.b.x || moe_in == rv.b.h) &&
      ((dn_by == GroupedMoe::nvfp4 && msc->down16 && moe_in == rv.b.x) ||
       (dn_by == GroupedMoe::dp4a && !msc->down16 && !round_q8) ||
       (dn_by == GroupedMoe::blocks && !round_q8))) {
    // Its gate|up on x as the HC MIX before staged it: since that kernel, no launch here wrote L.scratch (x read
    // as it is, zero_copy_body; no pending ShortConv, loop control, beside MLP or router input; the router in
    // k_moe_route_pass256, which reads x itself, and its ids placed in place).
    shexp_pass_q8 = x_pass_q8 && staged_ok && route_pass256 && !has_pending && !mlp_y && f.loop_rank == 0 &&
                    !f.router_in && !f.lora;
    shexp_x_i8 = !shexp_pass_q8 && stage_x_both();
    run_shared_body();
    shexp_pass_q8 = shexp_x_i8 = false;
    if (dn_by == GroupedMoe::nvfp4 && msc->down16) shared_pass = {rv.b.x, moe_in, f.shared_router, rv.b.post_raw};
  }
  if (gathered_round()) return;
  if (takes_hybrid()) hybrid_experts();
  else direct_experts();
}

// A round on the 8-bit kernels gathers its cold experts (paged_gather.h) where the load-time probe measured it paying
// for the layer's layout and the flags enabled it for this layer (update_paged_gather_flags), on the shapes
// paged_gather_refusal admits and a scratch holding its copy slots; any other round of such a layer runs direct,
// bit for bit what the gather runs.
bool MoeRun::gathered_round() {
  const int max_copies = std::min(R * K, rv.b.gather_rows * K);
  const bool gather_row_ok =
      R >= 1 && (R <= rv.b.gather_rows || (R > 1 && rv.b.gather_rows > 1 && R <= rv.b.gather_id_rows));
  if ((!f.separate_gate_up && !all_dp4a()) || !ps.round || !gather_row_ok || f.paged_all_resident ||
      f.paged_any_cpu_compute || f.paged_any_pageable_cold || !f.paged_resident_dev || !f.paged_group_hosts_dev ||
      !rv.b.gather_slot || !rv.b.gather_ids || !rv.b.gathered || !s->m->opt.expert_overlap || !s->gather_side.st ||
      st != s->st || !(R > 1 ? f.paged_gather_multi : f.paged_gather_r1))
    return false;
  const PagedGatherLayer layer = paged::paged_gather_layer(f);
  const char* why = paged_gather_refusal(layer, R, msc, L);
  if (!why && paged_layer_gather_bytes(layer, max_copies, false) > rv.b.gather_buf_bytes)
    why = "copies past the sequence's gather scratch";
  // Evidence (verbose, once a process each): the first round that gathers, and any enabled layer's round that
  // runs direct instead (its flags priced a gather this round does not run).
  static std::atomic<bool> told_gather{false}, told_refused{false};
  const char* cls = f.separate_gate_up ? "separate" : "gate|up";
  if (s->m->verbose && !why && !told_gather.exchange(true))
    std::fprintf(stderr,
                 "flyx-cuda: paged gather runs (class=%s, rows=%d, %d/%d copies, fused=%d, %zu scratch bytes)\n", cls,
                 R, max_copies, R * K, int(fused), rv.b.gather_buf_bytes);
  if (s->m->verbose && why && !told_refused.exchange(true))
    std::fprintf(stderr,
                 "flyx-cuda: paged gather enabled but refused in a round of %d rows (class=%s, %s): direct\n", R, cls,
                 why);
  if (why) return false;
  PagedGatherRound gr;
  gr.x = moe_in;
  gr.ids = rv.b.moe_idx;
  gr.weights = rv.b.moe_w;
  gr.rows = R;
  gr.gu = raw_rows(R);
  gr.act = rv.b.moe_act;
  gr.out = down_out;
  gr.accumulate = moe_sum_adds(f);
  gr.sc = msc;
  gr.L = L;
  gr.exact_situ = moe_situ_exact(L, R, f.gate_up);
  gr.q8_ready = rows_staged();
  gr.defer_reduce = sum_takes_shared() && !msc->down16;
  gr.max_copies = max_copies;
  gr.gather_ids = rv.b.gather_ids;
  gr.gather_slot = rv.b.gather_slot;
  gr.gathered = rv.b.gathered;
  gr.gathered_bytes = rv.b.gather_buf_bytes;
  gr.side = s->gather_side;
  gr.copied = s->gather_gate;
  run_paged_gather(
      layer, gr,
      [&]() {
        if (can_overlap_shared) run_shared_body();
      },
      fused);
  shared_sum_deferred = gr.defer_reduce;
  return true;
}

// Whether the CPU computes this round's cold experts beside the device's resident ones.  The pageable stage patches
// only the GPU base table; the CPU uses the independent host table and per-expert cpu_ok mask, which excludes every
// staged group.
bool MoeRun::takes_hybrid() const {
  if (biased || f.lora) return false;
  const bool q8_round = f.separate_gate_up ? ps.round && sep_tables(R) && rounds_q8(R) && dn_q8() : all_dp4a();
  return (q8_round || bf16_round()) && hybrid_round(ps, f, msc);
}

void MoeRun::hybrid_experts() {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const Slice x = slice(0, R);
  const bool cpu_q8 = !gate.bf16_rows(), cpu_down = hybrid_down_round(ps, f, msc);
  const bool q8_in = rows_staged(), q8_ready = q8_in || cpu_q8, bf16 = bf16_round();
  if (cpu_q8 && !q8_in) moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), st);
  const int* gpu_ids = hybrid_ring(ps, f, *msc, x.in, st, cpu_down);
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};

  int grouped = 0;
  bool activated = false;
  if (!f.separate_gate_up && bf16) {
    activated = fuse_act;
    grouped = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, fuse_act, gate_up_out(R, fuse_act),
                               gu_ld, msc, L, /*q8_ready=*/false, nullptr, every, nullptr, nullptr, &gt_gu);
  } else if (!f.separate_gate_up) {
    activated = fuse_act;
    grouped = moe_bank_gate_up_grouped(x.in, Hx, gate, gt_gu, gpu_ids, R, K, I, Hx, f.act, fuse_act,
                                       gate_up_out(R, fuse_act), gu_ld, msc, L, q8_ready, nullptr, every);
  } else if (cpu_q8 && halves_fuse() && R <= FLYX_MAX_ROWS && moe_act_base(f.act)) {
    activated = true;
    grouped = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_ready,
                               nullptr, every, nullptr, &up, &gt_gu, &gt_up);
  } else {
    float* const raw = raw_rows(R);
    const int first = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, false, raw, 2 * I, msc, L,
                                       q8_ready, nullptr, every, nullptr, nullptr, &gt_gu);
    grouped = moe_bank_gate_up(x.in, Hx, up, gpu_ids, R, K, I, Hx, f.act, false, raw + I, 2 * I, msc, L,
                               q8_ready, nullptr, every, nullptr, nullptr, &gt_up, nullptr, first);
  }
  const auto down = [&](const int* ids, bool accumulate, int regroup, const BankDispatch& dispatch) {
    if (dn_by == GroupedMoe::dp4a)
      moe_bank_down_grouped(rv.b.moe_act, I, f.down, gt_dn, ids, x.w, R, K, Hx, I, x.out, Hx, accumulate, msc, L,
                            nullptr, regroup, dispatch);
    else
      moe_bank_down(rv.b.moe_act, I, f.down, ids, x.w, R, K, Hx, I, x.out, Hx, accumulate, msc, L, nullptr, regroup,
                    dispatch, nullptr, /*q8_ready=*/false, &gt_dn);
  };
  if (cpu_down) {
    if (!activated) act_rows(x);
    // (a bank's call of bf16 rows on one row too: its pairs left for the sum below, which the one-row kernel makes)
    down(gpu_ids, false, grouped, {bf16 ? BankRange{0, E} : every, true});
    if (can_overlap_shared) run_shared_body();
    hybrid_land_down(ps, f, *msc, x.in);
    moe_sum_slots(msc->down_buf, x.w, R, K, Hx, x.out, moe_sum_adds(f), st);
  } else {
    if (can_overlap_shared) run_shared_body();
    hybrid_land(ps, f, *msc, x.in, activated);
    if (!activated) act_rows(x);
    down(x.idx, moe_sum_adds(f), 0, {BankRange{}, false});
  }
}

// Give the CPU the mixer and dense MLP's time too. The GPU products can use the eviction stream between the
// previous layer's writeback and this one's. The incoming copies still run independently on experts_in.
void MoeRun::start_split() {
  Scratch sc = group_input(*L.scratch, 1, R, H);
  Launch projection = L;
  projection.scratch = &sc;
  gemm(rv.b.side, H, f.latent_down, Hx, H, rv.b.latent_in, Hx, R, false, projection);
  moe_in = rv.b.latent_in;
  down_out = rv.b.latent_out;
  const SideStream& side = s->experts_out;
  CK(cudaEventRecord(side.fork, st));
  CK(cudaStreamWaitEvent(side.st, side.fork, 0));
  Launch on = L;
  on.st = side.st;
  on.side = nullptr;
  on.scratch = nullptr;
  split_products(on);
  CK(cudaEventRecord(side.join, side.st));
}

void MoeRun::split_products(const Launch& on) {
  const Slice x = slice(0, R);
  // The CPU reads the same staged rows. Its pairs get id -1 in the GPU's GEMMs.
  moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), on.st);
  const int* gpu_ids = hybrid_ring(ps, f, *msc, x.in, on.st, /*with_down=*/true, /*cache_split=*/true);
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  float* const act = rv.b.moe_act;
  const int grouped = moe_bank_gate_up_grouped(x.in, Hx, f.gate_up, gt_gu, gpu_ids, R, K, I, Hx, f.act,
                                               /*fuse_act=*/false, act, I, msc, on, /*q8_ready=*/true, nullptr, every);
  swiglu_moe_q8(act, I, I, R * K, *msc, moe_q8_mins(f.down), on.st, f.act.kind, moe_relu2_limit(f.act));
  moe_bank_down_grouped(act, I, f.down, gt_dn, gpu_ids, x.w, R, K, Hx, I, x.out, Hx, /*accumulate=*/false, msc, on,
                        nullptr, grouped, {every, /*defer_reduce=*/true}, /*q8_ready=*/true);
}

// Complete late or refused CPU pairs from the host copies, then sum in the round's original order.
void MoeRun::split_experts() {
  if (products_ahead) CK(cudaStreamWaitEvent(st, s->experts_out.join, 0));
  else split_products(L);
  const Slice x = slice(0, R);
  hybrid_land_down(ps, f, *msc, x.in);
  experts_out();
  moe_sum_slots(msc->down_buf, x.w, R, K, Hx, x.out, moe_sum_adds(f), st);
}

// Every expert read where it is.  Each projection runs its single-launch grouped kernel where it has one (so a round's
// CUDA graph stays compact), whatever the other's (UD-IQ3_XXS: IQ2 and IQ3 gate|up, NVFP4 down), else a launch a group.
void MoeRun::direct_experts() {
  start_shared_side();
  const int most = all_dp4a() ? R : slice_rows();  // (those kernels chunk a pass themselves)
  for (int r0 = 0; r0 < R; r0 += most) {
    const Slice x = slice(r0, most);
    if (pass_gathered(x)) continue;
    Activations a;
    if (f.separate_gate_up) direct_gate_and_up(x, a);
    else direct_gate_up(x, a);
    direct_down(x, a);
    lora_down(x);
  }
  if (cache_runs) experts_out();
}

// A slice's down pairs left in the scratch for the shared expert's product to go in with their weighted sum (share): a
// slice of the pass sums them here, the whole pass with the layer's sum (leave).
void MoeRun::reduce_shared(const Slice& x, bool share) {
  if (share && !x.whole) {
    moe_sum_slots_shared(msc->down_buf, x.w, x.rows, K, H, rv.b.x + x.at, x.in, f.shared_router, rv.b.post_raw + x.at,
                         L, msc->down16, moe_sum_adds(f));
    shared_pass = {rv.b.x, moe_in, f.shared_router, rv.b.post_raw};
  } else {
    shared_sum_deferred = share;
  }
}

// A prompt pass's experts off the device, each read in place from its pinned pages through the group table: copied to
// the device in waves beside the GEMMs instead (paged_pass_gather.h), where its refusal admits the slice.
bool MoeRun::pass_gathered(const Slice& x) {
  if (ps.round || !paged_pass_gathers(s->m, f, R) || gu_by != GroupedMoe::blocks || dn_by != GroupedMoe::blocks ||
      !s->own.gathered || !s->pass_gathered_bytes || !s->pass_lane.stream() || st != s->st)
    return false;
  const PassGatherLayer layer{paged::paged_gather_layer(f), f.paged_cold_experts};
  PassGatherSlice slice;
  slice.x = x.in;
  slice.ids = x.idx;
  slice.weights = x.w;
  slice.rows = x.rows;
  slice.fuse_act = fuse_act;
  slice.act8 = act8_pass(x);
  slice.gu = fuse_act || slice.act8 ? nullptr : raw_rows(x.rows);
  slice.ld_gu = raw_ld;
  slice.act = rv.b.moe_act;
  slice.out = x.out;
  slice.accumulate = moe_sum_adds(f);
  slice.defer_reduce = sum_takes_shared();
  slice.sc = msc;
  slice.L = L;
  slice.exact_situ = moe_situ_exact(L, R, f.gate_up);
  slice.ring = s->own.gathered;
  slice.ring_bytes = s->pass_gathered_bytes;
  slice.lane = &s->pass_lane;
  if (paged::pass_waits_for_counts(s->m)) {
    slice.count_host = s->pass_count_host;
    slice.counted = s->pass_counted;
  }
  const char* why = paged_pass_gather_refusal(layer, slice);
  // Counted for close_model's verbose report; the model's first slice that gathers and first one refused told.
  const uint64_t told = (why ? s->m->pass_gather_refusals : s->m->pass_gathers).fetch_add(1);
  if (s->m->verbose && told == 0 && !why)
    std::fprintf(stderr, "flyx-cuda: paged pass gather runs (rows=%d, waves of %d copies, %zu ring bytes)\n", x.rows,
                 pass_gather_slots(layer, x.rows * K, slice.ring_bytes), slice.ring_bytes);
  if (s->m->verbose && told == 0 && why)
    std::fprintf(stderr, "flyx-cuda: paged pass gather refused for a pass of %d rows (%s): read in place\n", x.rows,
                 why);
  if (why) return false;
  if (run_paged_pass_gather(layer, slice)) s->m->pass_count_waits.fetch_add(1);
  reduce_shared(x, slice.defer_reduce);
  return true;
}

// Whether an NVFP4 pass's activations go to down in bf16, with moe_a4_gu_terms and moe_a4_dn_terms (option moe_act16).
bool MoeRun::act16_pass(int rows) const {
  const auto& o = s->m->opt;
  // (a gateless expert's relu^2 in the act16 up GEMM has no limit: a limited one, moe_relu2_limit, runs unfused)
  return dn_by == GroupedMoe::nvfp4 && !ps.round && R > FLYX_MAX_ROWS && !L.round_rows && o.moe_act16 &&
         f.gate_up.N == ((f.separate_gate_up || gateless) ? I : 2 * I) && gt_gu.group_base && gt_dn.group_base &&
         (!gateless || moe_relu2_limit(f.act) == 0.f) &&
         (!f.separate_gate_up || (f.up.N == I && gt_up.group_base)) &&
         moe_nvfp4_act16_takes(L, rows, f.gate_up.n_experts, K, Hx, I, msc, o.moe_a4_gu_terms, o.moe_a4_dn_terms);
}

void MoeRun::direct_gate_up(const Slice& x, Activations& a) {
  const ExpertMat &gate = f.gate_up, &down = f.down;
  bool activated = fuse_act;
  switch (gu_by) {
    case GroupedMoe::dp4a: {
      const bool q8_in = rows_staged();
      if (all_dp4a() && dp4a_writes_q8(x.rows)) {
        const MoeQ8Out act = act_q8(x.rows);
        a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, act, msc, L, q8_in,
                                           BankRange{}, nullptr, &gt_gu, nullptr, route_pregrouped);
        a.set_in_act(moe_down_scratch(*msc, act, x.rows * K, I));
        return;
      }
      a.grouped = moe_bank_gate_up_grouped(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                           gate_up_out(x.rows, fuse_act), gu_ld, msc, L, q8_in, nullptr, BankRange{},
                                           all_dp4a() ? route_pregrouped : 0);
      break;
    }
    case GroupedMoe::bf16:
    case GroupedMoe::wide:
    case GroupedMoe::mxfp4:
      if (fuse_act && gu_by == GroupedMoe::mxfp4 && dn_by == GroupedMoe::mxfp4) {
        if (moe_mxfp4_bf16_act_staged(gate, x.rows, L) && moe_mxfp4_bf16_act_staged(down, x.rows, L))
          a.act_bf16 = act_as_bf16();
        else
          a.act8 = act8_pass(x);
      }
      a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                   gate_up_out(x.rows, fuse_act), gu_ld, msc, L, /*q8_ready=*/false, a.act_bf16,
                                   BankRange{}, a.act8, nullptr, &gt_gu);
      break;
    case GroupedMoe::nvfp4: {
      // Over all E experts at once (W4A4 on sm_120a with moe_nvfp4=2, else the BF16 tensor core kernel): the bits of
      // moe_gate_up.
      const bool act16 = act16_pass(std::min(R, slice_rows()));
      const int terms = act16 ? s->m->opt.moe_a4_gu_terms : kMoeA4Terms;
      if (act16) a.dn_terms = s->m->opt.moe_a4_dn_terms;
      if (act16 && fused) {
        a.act16 = true;
        a.grouped = moe_bank_gate_up_grouped_nvfp4_act16(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act,
                                                         act_as_bf16(), I, msc, L, nullptr, nullptr, 0, terms);
        return;
      }
      a.round16 = act16;
      a.grouped = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                                 gate_up_out(x.rows, fuse_act), gu_ld, msc, L, nullptr, nullptr, 0,
                                                 terms);
      break;
    }
    case GroupedMoe::blocks:
      if (gateless || dn_by == GroupedMoe::blocks) a.act8 = act8_pass(x);
      if (dn_by == GroupedMoe::blocks && !a.act8 && mmq_gate_up_q8(x, a, &gt_gu)) return;
      activated = fuse_act || a.act8;
      a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, activated,
                                   gate_up_out(x.rows, activated), gu_ld, msc, L, /*q8_ready=*/false, nullptr,
                                   BankRange{}, a.act8, nullptr, &gt_gu);
      break;
    case GroupedMoe::none: {
      // A bank's ids are its slots, not the experts its biases are indexed by: a layer's gate|up biases (gpt-oss's)
      // go on with the activation after the banks (moe_act_rows reads the routed experts), the banks taking none.
      MoeAct bank_act = f.act;
      bank_act.bias = nullptr;
      // (gateless experts' banks stage one set of activations between them, as their table's GEMM does)
      if (gateless) a.act8 = act8_pass(x);
      activated = (fuse_act && !f.act.bias) || a.act8;
      if (f.paged_any_pageable_cold && !f.paged_all_resident)
        throw std::logic_error("paged expert_group: a round or pass with pageable cold gate|up experts cannot fall "
                               "back to direct_groups()");
      MoeStaged staged = MoeStaged::none;
      for (const auto& g : direct_groups())
        moe_bank_gate_up(x.in, Hx, g.gate_up, x.idx, x.rows, K, I, Hx, bank_act, activated,
                         gate_up_out(x.rows, activated), activated ? I : raw_ld, msc, L, /*q8_ready=*/false,
                         nullptr, BankRange{g.first_expert, g.count, &staged}, a.act8);
      break;
    }
  }
  if (!activated) activate(x, a, dn_q8() && activation_to_q8());
}

// Where the shared expert's gate|up takes the float32 -> per-row INT8 GEMM and the routed experts' gate|up (a gate
// and up stored apart, in one act16 launch) one-term planes of every row at once, moe_quant_a4_4over6_i8 writes both
// from one read of x, the bytes each would write: so long as nothing the shared expert writes (its rows in proj, act
// and post_raw, and L.scratch, which the workspace carves apart) lies over the planes.
bool MoeRun::stage_x_both() {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const Scratch* sc = L.scratch;
  const int I_sh = f.shared_inter, gu_n = gateless ? I_sh : 2 * I_sh;
  if (!fused || ps.round || L.round_rows || R <= FLYX_MAX_ROWS || x_staged_lin || !f.separate_gate_up || gateless ||
      slice_rows() < R || !tables || biased || !act16_pass(R) || s->m->opt.moe_a4_gu_terms != 1 || gate.N != I ||
      up.N != I || !moe_grouped_nvfp4_takes(gate, R, K, H, msc, L) || !moe_grouped_nvfp4_takes(up, R, K, H, msc, L) ||
      !moe_nvfp4_gu_planes_whole(L, R, gate.n_experts, K, H, msc, 1) || !lin_i8_row_f32_takes(f.shared_gu, H, R, L) ||
      !sc || !sc->q8 || !sc->row_scale || (reinterpret_cast<uintptr_t>(moe_in) & 15u))
    return false;
  const auto apart = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa + a_bytes <= pb || pb + b_bytes <= pa;
  };
  const size_t rows_f32 = size_t(R) * H * sizeof(float), planes = moe_a4_fast_bytes(R, H, 1);
  if (!apart(msc->a4, planes, moe_in, rows_f32) || !apart(msc->a4, planes, sc->q8, size_t(R) * H) ||
      !apart(msc->a4, planes, sc->row_scale, size_t(R) * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.proj, size_t(R) * gu_n * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.act, size_t(R) * I_sh * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.post_raw, rows_f32) || !apart(sc->q8, size_t(R) * H, moe_in, rows_f32))
    return false;
  moe_quant_a4_4over6_i8(moe_in, H, R, H, msc->a4, sc->q8, sc->row_scale, L);
  x_planes = MoeStaged::a4_one;
  return true;
}

// A gate and up stored apart (each group's object holds planes of both), in one launch where a kernel reads both.
void MoeRun::direct_gate_and_up(const Slice& x, Activations& a) {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const int rows = x.rows;
  // A round, the dp4a kernels writing down's 8-bit rows where they can: the bits of two launches and moe_act_rows.
  if (ps.round && halves_fuse() && rows <= FLYX_MAX_ROWS && moe_act_base(f.act) && sep_tables(rows) &&
      rounds_q8(rows)) {
    const bool q8_in = staged_before();
    if (dn_by == GroupedMoe::dp4a && rv.b.moe_act && moe_dp4a_q8out_takes(gate, rows, K, I, Hx, msc, L, &up)) {
      const MoeQ8Out act = act_q8(rows);
      a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, act, msc, L, q8_in, BankRange{},
                                         &up, &gt_gu, &gt_up, route_pregrouped);
      a.set_in_act(moe_down_scratch(*msc, act, rows * K, I));
      return;
    }
    a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_in,
                                 nullptr, BankRange{}, nullptr, &up, &gt_gu, &gt_up, route_pregrouped);
    return;
  }
  // A prompt pass on the 64-row MMQ kernels.
  if (!ps.round && halves_fuse() && !moe_situ_exact(L, R, gate) && !f.act.bias &&
      (moe_act_base(f.act) || f.act.kind == FLYX_MOE_GELU_TANH) && sep_tables(rows) &&
      moe_separate_mmq_takes(gate, up, rows, K, Hx, msc, L)) {
    a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L,
                                 /*q8_ready=*/false, nullptr, BankRange{}, nullptr, &up, &gt_gu, &gt_up);
    return;
  }
  // NVFP4: one launch with the activation in registers, or two that share the staged inputs and the grouped tasks.
  if (tables && !biased && moe_grouped_nvfp4_takes(gate, rows, K, Hx, msc, L) &&
      moe_grouped_nvfp4_takes(up, rows, K, Hx, msc, L)) {
    const bool act16 = act16_pass(rows);
    const int terms = act16 ? s->m->opt.moe_a4_gu_terms : kMoeA4Terms;
    if (act16) a.dn_terms = s->m->opt.moe_a4_dn_terms;
    if (fused && gate.N == I && up.N == I) {
      a.act16 = act16;
      a.grouped = act16 ? moe_bank_gate_up_grouped_nvfp4_act16(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act,
                                                               act_as_bf16(), I, msc, L, &gt_up,
                                                               x.whole ? &x_planes : nullptr, 0, terms)
                        : moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act, true,
                                                         rv.b.moe_act, I, msc, L, &gt_up);
      return;
    }
    a.round16 = act16;
    float* const raw = raw_rows(rows);
    MoeStaged staged = MoeStaged::none;
    const int first = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act, false,
                                                     raw, 2 * I, msc, L, nullptr, &staged, 0, terms);
    a.grouped = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, up, gt_up, x.idx, rows, K, I, Hx, f.act, false,
                                               raw + I, 2 * I, msc, L, nullptr, &staged, first, terms);
    activate(x, a, false);
    return;
  }
  // Else each on its own, sharing the staged inputs, and the grouped tasks from gate to up to down.
  MoeStaged staged = MoeStaged::none;
  const auto project = [&](const ExpertMat& w, const ExpertGroupTable& gt, bool is_up) {
    float* half = raw_rows(rows) + (is_up ? I : 0);
    if (sep_table(w, rows) || (has_table && w.bf16_rows())) {
      const bool q8_ready = staged_before() && moe_round_q8(w, rows, K, Hx, msc, L);
      a.grouped = moe_bank_gate_up(x.in, Hx, w, x.idx, rows, K, I, Hx, f.act, false, half, 2 * I, msc, L, q8_ready,
                                   nullptr, BankRange{-1, 0, &staged}, nullptr, nullptr, &gt, nullptr, a.grouped);
      return;
    }
    // Pageable groups are staged into the table alone. The 8-bit round path also requires a table.
    if ((f.paged_any_pageable_cold && !f.paged_all_resident) ||
        (ps.round && tables && !biased && paged_separate_table_type(gate) && paged_separate_table_type(up)))
      throw std::logic_error("paged expert_group: a round of separately stored gate/up experts that cannot "
                             "read their group tables (MoE scratch or kernel without them)");
    a.grouped = 0;
    for (const auto& g : direct_groups())
      moe_bank_gate_up(x.in, Hx, is_up ? g.up : g.gate_up, x.idx, rows, K, I, Hx, f.act, false, half, 2 * I, msc, L,
                       /*q8_ready=*/false, nullptr, BankRange{g.first_expert, g.count, &staged});
  };
  project(gate, gt_gu, false);
  project(up, gt_up, true);
  activate(x, a, dn_q8() && activation_to_q8());
}

void MoeRun::direct_down(const Slice& x, const Activations& a) {
  const ExpertMat& down = f.down;
  const bool adds = moe_sum_adds(f);
  switch (dn_by) {
    case GroupedMoe::dp4a:
      shared_sum_deferred = x.whole && sum_takes_shared() && !msc->down16;
      moe_bank_down_grouped(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, a.scratch(msc),
                            L, nullptr, a.grouped, {BankRange{}, shared_sum_deferred}, a.q8_ready, f.down_b);
      down_waits_first = shared_sum_deferred;  // its sum deferred: no weighted sum launched after it
      return;
    case GroupedMoe::bf16:
    case GroupedMoe::wide:
    case GroupedMoe::mxfp4:
      moe_bank_down(rv.b.moe_act, I, down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc, L, a.act_bf16, a.grouped,
                    {BankRange{}, /*defer_reduce=*/false}, f.down_b, false, &gt_dn, a.act8);
      return;
    case GroupedMoe::nvfp4: nvfp4_down(x, a); return;
    case GroupedMoe::blocks: {
      const bool share = sum_takes_shared();
      moe_bank_down(rv.b.moe_act, I, down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, a.scratch(msc), L, nullptr,
                    a.grouped, {BankRange{}, share}, nullptr, a.q8_ready, &gt_dn, a.act8);
      reduce_shared(x, share);
      return;
    }
    case GroupedMoe::none: break;
  }
  if (f.paged_any_pageable_cold && !f.paged_all_resident)
    throw std::logic_error("paged expert_group: a round or pass with pageable cold down experts cannot fall back "
                           "to direct_groups()");
  MoeStaged staged = MoeStaged::none;
  for (const auto& g : direct_groups())
    moe_bank_down(rv.b.moe_act, I, g.down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, /*accumulate=*/false, msc, L,
                  nullptr, 0, {BankRange{g.first_expert, g.count, &staged}, /*defer_reduce=*/true}, nullptr,
                  /*q8_ready=*/false, nullptr, a.act8);
  // and its down biases with the weighted sum, by the pairs' experts (a deferred bank adds none)
  moe_sum_slots(msc->down_buf, x.w, x.rows, K, Hx, x.out, adds, st, /*fast=*/true, msc->down16, x.idx, f.down_b);
}

// A prefill pass whose sum the next node takes (the HC SCATTER after the MoE, in the same step: its pairs and routing
// still bound there): the binary16 pairs stay in down16 and hc_layer's SCATTER sums them into the streams
// (hc_moe_scatter), or writes the sum to x as nvfp4_down does (flush_pending_moe_sum) where it cannot.
bool MoeRun::next_takes_sum() const {
  if (!shared_pass || !fused || !ps.res || ps.round || R <= FLYX_MAX_ROWS || L.round_rows || !ps.res->next_in_step ||
      (ps.res->paged_rows && ps.res->paged_rows->rows_active) || !ps.next_block || !ps.next_fused || !msc->down16)
    return false;
  const auto* hc = std::get_if<HcBlock>(ps.next_block);
  return hc && hc->phase == FLYX_HC_SCATTER && hc->hidden == H &&
         hc_moe_scatter_takes(HcMoeSum{msc->down16, rv.b.moe_w, moe_in, f.shared_router, rv.b.post_raw, K}, R,
                              hc->streams, H, L);
}

void MoeRun::nvfp4_down(const Slice& x, const Activations& a) {
  const ExpertMat& down = f.down;
  const bool adds = moe_sum_adds(f);
  if (x.whole && next_takes_sum()) {
    const bool kept =
        a.act16 ? moe_bank_down_grouped_nvfp4_act16_keep(act_as_bf16(), I, down, gt_dn, x.idx, x.w, R, K, Hx, I, x.out,
                                                         Hx, adds, msc, L, a.grouped, shared_pass, a.dn_terms)
                : moe_bank_down_grouped_nvfp4_keep(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, R, K, Hx, I, x.out, Hx,
                                                   adds, msc, L, a.grouped, shared_pass);
    if (!kept) return;
    auto& pm = ps.res->pending_moe;
    pm.active = true;
    pm.slots = msc->down_buf;
    pm.down16 = msc->down16;
    pm.ew = rv.b.moe_w;
    pm.input = moe_in;
    pm.router = f.shared_router;
    pm.expert = rv.b.post_raw;
    pm.x = rv.b.x;
    pm.rows = R;
    pm.top_k = K;
    pm.hidden = H;
  } else if (a.act16) {
    moe_bank_down_grouped_nvfp4_act16(act_as_bf16(), I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc,
                                      L, a.grouped, shared_pass.offset(x.at), a.dn_terms);
  } else {
    moe_bank_down_grouped_nvfp4(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc, L,
                                a.grouped, shared_pass.offset(x.at), a.dn_terms);
  }
}

void MoeRun::leave() {
  if (latent) {
    latent_tail();
    return;
  }
  if (f.post_conv) {
    if (fused_boundary && ps.round && ps.res && post_conv_pends(rv.b, H)) {
      ps.res->pending = PendingPostConv{rv.b.post_raw, f.post_conv, f.sconv, f.sconv_offset, f.conv, false};
      return;
    }
    float* x_cur = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
    const bool fast_sc = !ps.round && fused && opts(L).prefill_proj_fuse;
    shortconv_rows(ps, f.sconv, rv.b.post_raw, H, f.post_conv, nullptr, 0, f.sconv_offset, H, f.conv, x_cur, H, true,
                   nullptr, fast_sc, false);
  } else if (mlp_y) {
    // Gemma 4's: the experts' output (in h: down_out) normed and added to the MLP's, the sum normed and added to x,
    // x then times the layer's scalar
    norm_add(mlp_y, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, nullptr, R, H, st);
    if (const AttnBlock* na = next_sandwich_attn(ps, H, R, L, fused);
        na && !f.shared_inter && residual == rv.b.x && f.out_norm.w) {
      norm_add_rmsnorm_split(residual, H, mlp_y, H, f.out_norm.w, f.out_norm.offset, f.out_norm.eps, f.out_scale,
                             na->norm.w, na->norm.offset, na->norm.eps, R, H, L, na->w_in.q8_inputs(), nullptr,
                             lin_hi_only(na->w_in));
      ps.res->normed = na;
    } else {
      norm_add(residual, H, mlp_y, H, f.out_norm.w, f.out_norm.offset, f.out_norm.eps, f.out_scale, R, H, st);
    }
  }
  if (f.shared_inter && !shared_pass) {
    if (shared_side_active) CK(cudaStreamWaitEvent(st, L.side->join, 0));
    else run_shared_body();
    if (shared_sum_deferred) {
      const auto* next_hc = (fused && ps.round && R <= FLYX_MAX_ROWS && !msc->down16 && !moe_sum_adds(f) &&
                             f.shared_router && ps.res && ps.next_block && ps.next_fused && H <= 2048 &&
                             (H & 3) == 0 && (reinterpret_cast<uintptr_t>(rv.b.hc_wide) & 15u) == 0)
                                ? std::get_if<HcBlock>(ps.next_block)
                                : nullptr;
      if (next_hc && next_hc->phase == FLYX_HC_SCATTER && next_hc->hidden == H) {
        // The scatter's inputs but the experts' rows (the routing's weights, moe_in, the streams and their inject)
        // were written before the routed experts' down projection waited, where that is the last kernel on st (the
        // shared expert's on the side stream): where the GPU's own table or the options say (BackendOptions::
        // scatter_ahead), the scatter reads them, and computes the shared expert's gate, beside that projection.
        const bool inputs_ahead = s->m->opt.scatter_ahead && shared_side_active && down_waits_first;
        ps.res->pending_moe_sum = {msc->down_buf, rv.b.moe_w, moe_in, f.shared_router, rv.b.post_raw, K, H,
                                   inputs_ahead};
      } else {
        moe_sum_slots_shared(msc->down_buf, rv.b.moe_w, R, K, H, rv.b.x, moe_in, f.shared_router, rv.b.post_raw, L,
                             msc->down16, moe_sum_adds(f));
      }
    } else {
      shared_expert_add(rv.b.x, moe_in, f.shared_router, rv.b.post_raw, R, H, st, zero_copy_body ? down_out : nullptr,
                        &L);
    }
  }
}

// Latent experts' tail: their sum (latent_out) normed by latent_norm and projected back by latent_up into dst, the
// routed value: added to x, or a body's x written (x = mlp + routed beside an MLP body, mlp_into_x); beside an MLP that
// ran first (post_raw), added to its output there and the sum to x (x + (routed + mlp), the reference's), or a body's
// x written and the MLP's output added after it.  latent_in, free past the gate|up GEMMs, holds the unfused path's
// normed rows.  (Shared experts, ShortConv and the rest are refused beside RELU2: open's rules.)
void MoeRun::latent_tail() {
  const int Lx = f.latent;
  const Lin& up = f.latent_up;
  float* dst = residual;
  bool acc = !f.body_only || mlp_into_x;
  if (mlp_y && !mlp_into_x) {
    if (f.body_only) acc = false;
    else dst = mlp_y;
  }
  // rmsnorm_split's staged rows as gemm stages them (norm_project): never for exact weights, which gemm_presplit does
  // not take, nor rows the staging's 8-bit groups or planes do not divide, nor where gemm takes the float32 rows to
  // per-row INT8 (lin_i8_row_f32_takes: staged rows would reach that GEMM quantized twice, gemm_presplit's repack)
  const bool up_presplit = fused && !up.round.f32 && !up.round.b16 &&
                           Lx % (up.packed() && up.q8_inputs() ? 32 : 64) == 0 && !lin_i8_row_f32_takes(up, Lx, R, L);
  if (up_presplit) {
    rmsnorm_split(rv.b.latent_out, Lx, f.latent_norm.w, f.latent_norm.offset, f.latent_norm.eps, R, Lx, L,
                  up.q8_inputs());
    gemm_presplit(up, H, Lx, dst, H, R, acc, L);
  } else {
    rmsnorm(rv.b.latent_out, Lx, f.latent_norm.w, f.latent_norm.offset, f.latent_norm.eps, rv.b.latent_in, Lx, R, Lx,
            st);
    gemm(rv.b.latent_in, Lx, up, H, Lx, dst, H, R, acc, L);
  }
  if (mlp_y && !mlp_into_x) add_rows(residual, H, mlp_y, H, H, R, st);
}

}  // namespace

void moe_layer(const Pass& ps, const MoeBlock& f, bool fused) { MoeRun{ps, f, fused}.run(); }

bool moe_route_ahead(const Pass& ps, const MoeBlock& f, bool fused) {
  MoeRun ahead{ps, f, fused};
  if (!ahead.routes_ahead()) return false;
  if (!ps.v.b.side) throw std::logic_error("cuda: an MoE block routed from side rows the pass has not");
  ahead.route_experts(ps.v.b.side);
  if (ahead.overlaps_split()) ahead.start_split();
  ps.s->m->routed_ahead.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void dspark_context_layers(const flyx_bmodel* m, const DSparkBlock& b, const RowView& rv, int R, const float* feats,
                           const float* const* taps, const std::function<void()>& ring,
                           const std::function<void(const DSparkLayer&)>& cache) {
  const int H = b.hidden, nkv = b.nkv, hd = b.hd;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  auto mix_norm = [&](const float* mix, const Norm& nm) {
    if (taps)
      dspark_ctx_mix_norm_taps(taps, mix, nm.w, nm.eps, b.n_taps, R, H, rv.b.cx, st);
    else
      dspark_ctx_mix_norm(feats, rv.ld_feats, mix, nm.w, nm.eps, b.n_taps, R, H, rv.b.cx, st);
  };
  mix_norm(b.markov_ctx_mix, b.markov_ctx_norm);
  ring();

  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + j);
    mix_norm(l.ctx_mix, l.ctx_norm);
    if (l.stacked_ctx_kv) {
      gemm(rv.b.cx, H, l.w_ctx_kv, 2 * nkv * hd, H, rv.b.ckv, rv.ld_ckv, R, false, L);
    } else {
      gemm(rv.b.cx, H, l.w_k_ctx, nkv * hd, H, rv.b.ckv, rv.ld_ckv, R, false, L);
      gemm(rv.b.cx, H, l.w_v_ctx, nkv * hd, H, rv.b.ckv + nkv * hd, rv.ld_ckv, R, false, L);
    }
    cache(l);
  }
}

void dspark_context(const Pass& ps, const DSparkBlock& b, bool /*fused*/) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const int H = b.hidden, R = ps.rows, nkv = b.nkv, hd = b.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;

  const bool paged_taps = !ps.round && ps.res && ps.res->paged_rows && !ps.res->paged_rows->tap_ptrs.empty();
  const int at = m->drafters.block_of(DrafterKind::kDSpark);
  const std::vector<const float*> taps =
      paged_taps ? ps.res->paged_rows->taps_for_block(at) : std::vector<const float*>{};
  const float* const* tap_ptrs = paged_taps ? taps.data() : nullptr;
  const float* feats = paged_taps ? nullptr : (rv.b.feats + b.feats_offset);
  auto put_ring = [&] { put_context_ring(ps, rv.b.cx, H); };
  auto put_cache = [&](const DSparkLayer& l) {
    const KvBuf& kv = s->kv[size_t(l.kv)];
    if (!ps.round && kv.ring > 0 && R > kv.ring) {
      for (int r0 = 0; r0 < R; r0 += kv.ring) {
        const int cnt = std::min(kv.ring, R - r0);
        shift_params(s->P, s->P_shift, r0, st);
        draft_ctx_kv(rv.b.ckv + size_t(r0) * rv.ld_ckv, rv.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1, nkv,
                     hd, cnt, s->P_shift, sel, ps.round, kv.draft_ctx_cache(), st, &rv.L);
      }
    } else {
      draft_ctx_kv(rv.b.ckv, rv.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1, nkv, hd, R, s->P, sel, ps.round,
                   kv.draft_ctx_cache(), st, &rv.L);
    }
  };
  dspark_context_layers(m, b, rv, R, feats, tap_ptrs, put_ring, put_cache);
}

void dspark_layers(const flyx_bmodel* m, const DSparkBlock& b, const DSparkLayerRows& r, const Launch& L, bool fused,
                   const std::function<void(const DSparkLayer&)>& attend) {
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter, R = r.rows;
  const int q_dim = nh * hd, nqkv = (nh + 2 * nkv) * hd;
  cudaStream_t st = L.st;
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + j);
    if (l.stacked_qkv) {
      norm_project(r.x, r.h, r.proj, r.ld_proj, R, l.norm, l.w_qkv, nqkv, H, L, fused);
    } else {
      rmsnorm(r.x, H, l.norm.w, l.norm.offset, l.norm.eps, r.h, H, R, H, st);
      gemm(r.h, H, l.w_q, q_dim, H, r.proj, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_k, nkv * hd, H, r.proj + q_dim, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_v, nkv * hd, H, r.proj + (nh + nkv) * hd, r.ld_proj, R, false, L);
    }
    attend(l);
    gemm(r.act, q_dim, l.w_o, H, q_dim, r.x, H, R, true, L);
    if (l.stacked_gu) {
      norm_project(r.x, r.h, r.proj, r.ld_proj, R, l.post_norm, l.w_gu, 2 * I, H, L, fused);
    } else {
      rmsnorm(r.x, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, r.h, H, R, H, st);
      gemm(r.h, H, l.w_gate, I, H, r.proj, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_up, I, H, r.proj + I, r.ld_proj, R, false, L);
    }
    if (fused) {
      swiglu_split(r.proj, r.ld_proj, I, R, L, l.w_down.q8_inputs());
      gemm_presplit(l.w_down, H, I, r.x, H, R, true, L);
    } else {
      swiglu(r.proj, r.ld_proj, I, r.act, r.ld_act, R, st);
      gemm(r.act, r.ld_act, l.w_down, H, I, r.x, H, R, true, L);
    }
  }
}

void dspark_draft(flyx_seq* s, const DSparkBlock& b, int width, const Launch& L, bool fused, int start,
                  int total_width) {
  auto& dk = s->drafter.block.dspark;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const int total = total_width > 0 ? total_width : width;
  const int B = std::min(b.block, total + 1);
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd;
  const int V = head.vocab, Rk = b.markov_rank;
  const int nr_total = std::min(total, B - 1);
  const int nr_end = std::min(width, nr_total);
  const bool two_stage = draft_head_additive_ready(head, b.markov_w2, b.markov_coarse, Rk);
  const int ld = two_stage ? std::max(V, kDraftPickFloats) : V;
  cudaStream_t st = L.st;

  if (start == 0) {
    // Row 0: raw anchor embedding -> DSpark tok_norm; rows 1..B-1: mask_embd[0..B-2]; init prev & Markov state.
    build_rows(s->P, nullptr, 0, s->dtok, 1, st);
    embed_tokens(E, s->dtok, dk.h, 1, st);
    dspark_prep_block(s->P, dk.h, b.tok_norm.w, b.tok_norm.eps, b.mask_embd, B, H, dk.x, dk.prev, dk.state, Rk, st);

    const float scale = 1.f / std::sqrt(float(hd));
    const DSparkLayerRows rows{dk.x, dk.h, dk.proj, dk.ld_proj, dk.act, dk.ld_act, B};
    dspark_layers(m, b, rows, L, fused, [&](const DSparkLayer& l) {
      const KvBuf& kv = s->kv[size_t(l.kv)];
      const int eff_win = l.window > 0 ? l.window : kv.window;
      attn_prep(dk.proj, dk.ld_proj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w, l.q_norm.offset,
                l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, dk.q, kv.draft_ref(0), st, 0,
                nullptr, 0, MRoPE{}, nullptr, nullptr, 0.f, nullptr, &L);
      dspark_block_attention(dk.q, kv.k16(0), kv.v16(0), nh, nkv, hd, B, eff_win, scale, s->P, dk.act, nh * hd,
                             s->own.part, kRoundSplits, L, kv.ring);
    });

    // The drafts' logits are softcap(head(hn) + markov_w2(markov) + bias), a step's Markov vector made from the draft
    // before it.  With 1-bit copies of both heads (loader/weights.cpp) the rows' rough head scores are made at once and
    // each step adds its rough Markov scores, picks its candidates from the sum and scores only those exactly on both
    // heads (draft_head_pick_additive_step); picked from the head's rough scores alone, the drafts the Markov head
    // moves up were lost.  Otherwise both heads are read whole: the head once for every row, the Markov head a step.
    // The rough head scores of one draft are those the row has among several (gemm_sign_rough_rows): a round of
    // several sequences scores its sequences' rows in one launch (regions/batch_rel.cpp), each what it is here.
    rmsnorm(dk.x + H, H, b.norm.w, b.norm.offset, b.norm.eps, dk.hn, H, nr_total, H, st);
    if (two_stage) gemm_sign_rough_rows(dk.hn, H, head.coarse, V, H, s->logits, ld, nr_total, L);
    else draft_logits(head, dk.hn, H, s->logits, nr_total, L);
  }
  DSparkSteps own{};  // its steps in its own buffers
  own.n = 1;
  own.seq[0] = s;
  own.end[0] = nr_end;
  own.prev = dk.prev;
  own.state = dk.state;
  own.joint = dk.joint;
  own.jout = dk.jout;
  own.markov = dk.markov;
  own.bias = dk.bias;
  dspark_draft_steps(b, own, start, dk.hn, s->logits, L);
}

void dspark_draft_steps(const DSparkBlock& b, const DSparkSteps& g, int start, const float* hn, float* scores,
                        const Launch& L) {
  const int n = g.n;
  if (n < 1 || n > kDraftGroupSeqs) throw std::logic_error("dspark_draft_steps: the sequences of a launch");
  const auto& head = block<HeadBlock>(g.seq[0]->m, b.head);
  const int H = b.hidden, V = head.vocab, Rk = b.markov_rank, J = 2 * Rk + 2 * H;
  const bool two_stage = draft_head_additive_ready(head, b.markov_w2, b.markov_coarse, Rk);
  const int ld = two_stage ? std::max(V, kDraftPickFloats) : V;
  cudaStream_t st = L.st;
  // Several sequences: the two-stage head's rows, the Markov embedding's rows beside the joint rows, and the order
  // that makes a step's sequences the first ones.
  int last = 0;
  DSparkSeqs seqs{};
  for (int u = 0; u < n; ++u) {
    const flyx_seq* s = g.seq[u];
    seqs.e[u] = DSparkSeq{s->P, s->G, s->ring, s->oracle, s->drafts, s->draft_prob, s->draft_margin};
    last = std::max(last, g.end[u]);
    if (n > 1 && (!two_stage || !g.w1 || g.end[u] < 1 || (u > 0 && g.end[u] > g.end[u - 1])))
      throw std::logic_error("dspark_draft_steps: sequences that share no launch");
  }
  for (int step = 0, row = 0; step < last; ++step) {
    // The step's sequences, the first m, and their rows of hn and the scores from `row`.
    int m = 0;
    while (m < n && g.end[m] > step) ++m;
    const float* hn_at = hn + size_t(row) * H;
    float* row_logits = scores + size_t(row) * ld;
    row += m;
    if (step < start) continue;
    float* w1 = g.w1 ? g.w1 : g.joint + Rk;
    if (b.markov_w1_blk.data) embed_blocks(g.prev, b.markov_w1_blk, Rk, w1, m, st);
    else embed(g.prev, b.markov_w1, Rk, w1, m, st);
    dspark_markov_pack(seqs, m, g.state, g.w1, hn_at, Rk, H, g.joint, st);
    gemm(g.joint, J, b.joint_proj, 3 * Rk, J, g.jout, 3 * Rk, m, false, L);
    dspark_markov_gate(g.jout, b.joint_proj_b, Rk, g.state, g.markov, m, st);
    if (two_stage) {
      draft_head_pick_additive_step(head, hn_at, b.markov_w2, b.markov_coarse, b.markov_w2_b, g.markov, Rk, b.softcap,
                                    row_logits, ld, g.bias, m, seqs, 1 + step, step, g.prev, L);
    } else {  // one sequence, both heads read whole
      flyx_seq* s = g.seq[0];
      gemm(g.markov, Rk, b.markov_w2, V, Rk, g.bias, V, 1, false, L);
      dspark_combine_logits(row_logits, g.bias, b.markov_w2_b, V, b.softcap, row_logits, st);
      topk_rows(row_logits, V, V, 1, g.prev, nullptr, 1, st, s->topv, s->topi, s->top_rows, s->draft_prob + step,
                s->draft_margin + step);
      sample_rows(row_logits, V, V, 1, s->P, 1 + step, s->G, nullptr, s->cz, s->ci, g.prev, st);
    }
    dspark_pick_step(seqs, m, step, g.prev, st);
  }
}

void head(const Pass& ps, const HeadBlock& h, bool last_only) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int V = h.vocab;
  const int r0 = last_only ? ps.rows - 1 : 0, n = last_only ? 1 : ps.rows;
  cudaStream_t st = rv.L.st;
  const bool dependent = opts(rv.L).pdl;  // choose_rows' kernels as programmatic dependents
  if (ps.round && n > FLYX_MAX_ROWS) {
    // A wide round: the choice 16 rows at a time, each row's choice what a round of 16 makes; the head with it (the
    // logits hold a round's 16), or once for every row where the model's head blocks score a wide round's rows at
    // once (flyx_bmodel::head_once_rows: each of them packed, with inputs in 8 bits, whose launches take them,
    // gemm_blocks_staged; the session's logits hold them).  A tree's row chooses at its depth's position and its
    // penalties count its ancestors' drafts; for the relaxed rules each row's statistics, and each draft's logit in
    // its parent's row (child_logits: what accept_tree reads of the logits), are kept as the rows go.
    const TreeRows* tree = tree_of(ps);
    const bool once = n <= s->m->head_once_rows;
    if (once) {
      head_logits(h, rv, 0, n);
      if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(rv.logits, V, V, n, h.softcap, st, h.logit_scale);
    }
    for (int a = 0; a < n; a += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, n - a);
      float* lg = rv.logits + (once ? size_t(a) * V : 0);
      if (!once) {
        head_logits(h, rv, a, k, false, s->m->opt.fusion);
        if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(lg, V, V, k, h.softcap, st, h.logit_scale);
      }
      if (ps.pen) penalize_rows(lg, V, V, k, s->G, s->reply, s->drafts, st, tree, a);
      choose_rows(lg, V, V, k, s->P, a + 1, s->G, a == 0 ? s->mask : nullptr, s->cz, s->ci, s->argv, s->argi,
                  rv.b.choice + a, st, tree, a, ps.choose, dependent);  // the mask is the round's first row's
      if (ps.want_logprobs) logprobs_rows(lg, V, V, k, rv.b.choice + a, 0, s->lp_row_dev + a, st, s->G);
      if (ps.relaxed) {
        row_stats(lg, V, V, k, s->G, s->accept_stats + 3 * a, st);
        child_logits(lg, V, a, k, s->drafts, ps.p->width, tree, s->child_z, st);
      }
    }
    return;
  }
  // A round with drafts of a head held as planes (Pass::screen, HeadBlock::screen; kHeadScreenRows rows at most):
  // where the request chooses among its few largest logits, the logits it can choose alone, -inf for the others
  // (backend_abi.h: a round with a drafter may reuse them as scratch).  The screen's scratch is choose_rows' cz.
  const HeadScreen screen{s->cz, s->G};
  const bool screened = ps.screen && h.screen && !last_only && !h.lora && n <= kHeadScreenRows;
  // When last_only is set (prefill head), plan.cpp copies rv.b.h into s->head_h for prompt-end replay, so keep the
  // non-fused head_norm -> rv.b.h path there; decode rounds (last_only=false) take the fused Q8 head path.
  head_logits(h, rv, r0, n, residual16(ps), s->m->opt.fusion && !last_only, screened ? &screen : nullptr);
  if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(rv.logits, V, V, n, h.softcap, st, h.logit_scale);
  // Penalties first (a request that has one): in a round, row r was given the
  // drafts before it, which count as the reply for it.
  // A tree's row: its ancestors' drafts, its depth's position.
  const TreeRows* tree = tree_of(ps);
  if (ps.pen) penalize_rows(rv.logits, V, V, n, s->G, s->reply, ps.round ? s->drafts : nullptr, st, tree);
  // Row r of the logits picks the token at position P->position + r0 + 1 + r.
  choose_rows(rv.logits, V, V, n, s->P, r0 + 1, s->G, s->mask, s->cz, s->ci, s->argv, s->argi, rv.b.choice, st, tree,
              0, ps.choose, dependent);
  if (ps.want_logprobs) logprobs_rows(rv.logits, V, V, n, rv.b.choice, 0, s->lp_row_dev, st, s->G);
  if (ps.relaxed) row_stats(rv.logits, V, V, n, s->G, s->accept_stats, st);
}

void head_score(const Pass& ps, const HeadBlock& h) {
  if (!ps.score || !ps.score->targets_host || !ps.score->targets_dev || !ps.score->out_dev) return;
  auto* s = ps.s;
  const int V = h.vocab;
  cudaStream_t st = ps.v.L.st;
  const bool x16 = residual16(ps);
  // Reuse the session's own 1..FLYX_MAX_ROWS buffers (s->own.h, s->own.lora, s->own.scratch, s->logits) so scoring
  // takes 0 extra VRAM and keeps prefill_workspace / manifest step budgets untouched.
  RowView score_rv = ps.v;
  score_rv.b.h = s->own.h;
  score_rv.b.lora = s->own.lora;
  score_rv.b.lora_part = s->own.lora_part;
  score_rv.L.scratch = &s->own.scratch;
  score_rv.L.round_rows = false;
  score_rv.logits = s->logits;
  const int chunk_cap = FLYX_MAX_ROWS;
  for (int r0 = 0; r0 < ps.rows; r0 += chunk_cap) {
    const int k = std::min(chunk_cap, ps.rows - r0);
    bool any_active = false;
    for (int i = 0; i < k; ++i) {
      if (ps.score->targets_host[r0 + i] >= 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active) continue;
    head_logits(h, score_rv, r0, k, x16, false);
    if (h.softcap > 0.f || h.logit_scale != 1.f)
      softcap_rows(score_rv.logits, V, V, k, h.softcap, st, h.logit_scale);
    logprobs_rows(score_rv.logits, V, V, k, ps.score->targets_dev + r0, ps.score->top_logprobs,
                  ps.score->out_dev + r0, st, nullptr);
  }
}

void draft_context(const Pass& ps, const DFlashBlock& b, bool fused) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const KvBuf& kv = s->kv[size_t(b.kv)];
  const int H = b.hidden, R = ps.rows, F = b.n_taps * b.target_hidden;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  if (ps.keeps_taps) {  // the step runs on them later (kept_context_rows)
    keep_taps(rv.b.feats + b.feats_offset, rv.ld_feats, F, R, s->P, s->kept_taps.taps, s->m->kept_tap_rows, st);
    return;
  }
  const PagedRowState* paged =
      !ps.round && ps.res && ps.res->paged_rows && !ps.res->paged_rows->tap_ptrs.empty() ? ps.res->paged_rows : nullptr;
  // The pass's rows the context runs on, [first, R): a paged tap window's (the taps hold none before it), and of a
  // prefill past its ring the last ring rows of the whole pass alone (op_sizing::ring_context_rows; of a layer-major
  // sub-pass, those of its enclosing pass in it) -- every earlier row's slot (pos % ring) a later row of the same pass
  // overwrites, and each row's K and V its own taps' alone, so the ring holds the same bits either way.  The rows
  // node_rows priced this node's step and carve for (regions/plan.cpp), as the manifest's drafter_context step.
  int first = paged ? paged->tap_skip_rows : 0;
  if (paged && (paged->tap_rows <= 0 || first + paged->tap_rows != R))
    throw std::logic_error("draft_context: a paged context step over rows its taps do not hold");
  if (!ps.round) {
    const int pass_rows = ps.enclosing_rows > 0 ? ps.enclosing_rows : R;
    const int at = ps.enclosing_rows > 0 ? int(s->position - ps.enclosing_position) : 0;  // the sub-pass's first row
    first = std::max(first, pass_rows - interfaces::op_sizing::ring_context_rows(pass_rows, kv.ring) - at);
  }
  const int n = R - first;
  if (n <= 0) return;  // a sub-pass before the rows the ring keeps (node_runs_for_sub runs none)
  if (paged) {
    const auto taps = paged->taps_for_block(s->m->drafters.dflash_block());
    if (int(taps.size()) != b.n_taps) {
      throw std::logic_error("draft_context: paged tap pointer count mismatch");
    }
    if (!rv.b.tap_stage) {
      throw std::logic_error("draft_context: tap_stage workspace buffer is null on paged feature_tap path");
    }
    const int tap_row0 = first - paged->tap_skip_rows;  // the taps' row of pass row `first`
    for (int r0 = 0; r0 < n; r0 += 256) {
      const int chunk = std::min(256, n - r0);
      tap_pack_rows(taps.data(), b.n_taps, tap_row0 + r0, chunk, b.target_hidden, rv.b.tap_stage, F, st);
      gemm(rv.b.tap_stage, F, b.fc, H, F, rv.b.cx + size_t(r0) * H, H, chunk, false, L);
    }
  } else {
    gemm(rv.b.feats + b.feats_offset + size_t(first) * size_t(rv.ld_feats), rv.ld_feats, b.fc, H, F, rv.b.cx, H, n,
         false, L);
  }
  norm_project(rv.b.cx, rv.b.h, rv.b.ckv, rv.ld_ckv, n, b.hidden_norm, b.ctx, b.ctx_width(), H, L, fused);
  const DevParams* P = s->P;
  if (first > 0) {
    shift_params(s->P, s->P_shift, first, st);  // row 0 of the context at pass row `first`
    P = s->P_shift;
  }
  draft_ctx_kv(rv.b.ckv, rv.ld_ckv, b.k_norms.w, b.k_norms.eps, b.theta, b.layers(), b.nkv, b.hd, n, P,
               ps.round ? kPosStart : kPosPosition, ps.round, kv.draft_ctx_cache(), st, &L);
}


bool kept_context_rows(const Pass& ps, const DFlashBlock& b, bool fused, int leave, bool beside) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const KvBuf& kv = s->kv[size_t(b.kv)];
  if (ps.kept_rows > FLYX_MAX_ROWS)
    throw std::logic_error("kept_context_rows: kept_rows exceeds FLYX_MAX_ROWS");
  const int H = b.hidden, F = b.n_taps * b.target_hidden;
  const int n = ps.kept_rows > 0 ? ps.kept_rows : FLYX_MAX_ROWS;
  // Beside: a DFlash2 drafter's step on the pass's side stream while the drafting's first layer runs its pre-attention
  // projections on st (draft_block joins it ahead of layer 0's attention):
  // - Q8_0 fc/ctx stage into glu_inputs(side_scratch) (q8_glu + side_parts/side_count) vs st's q8 + round_parts.
  // - BF16/NVFP4 fc/ctx stage their planes into s->logits via planes_scratch(side_scratch, s->logits, n, plane_k)
  //   (s->logits is disjoint from s->cz/s->ci/fp4_parts and untouched by draft_block's pre-attention layer 0 and
  //   fold_left; s->own.part is first written by layer 0's attention after context_join; side_scratch clears fp4_parts
  //   so NVFP4 TMA runs whole tiles with bit-identical results).
  // No table's switch was timed on a DSpine drafter's rounds: their step runs ahead.
  const bool fc_q8 = b.fc.packed(), ctx_q8 = b.ctx.packed();
  const bool need_q8 = fc_q8 || ctx_q8;
  const bool need_planes = !fc_q8 || !ctx_q8;
  const int plane_k = std::max(fc_q8 ? 0 : F, ctx_q8 ? 0 : H);
  const size_t plane_bytes = size_t(3) * size_t(n) * size_t(plane_k) * sizeof(bf16);
  const bool q8_room =
      !need_q8 || (rv.L.scratch && rv.L.scratch->q8_glu && rv.L.scratch->side_parts && rv.L.scratch->side_count);
  const bool plane_room = !need_planes ||
                          (plane_k > 0 && rv.L.round_rows && rv.logits == s->logits && s->logits &&
                           (reinterpret_cast<uintptr_t>(s->logits) & 15u) == 0 && s->logits_bytes >= plane_bytes);
  Scratch side_scr = rv.L.scratch ? glu_inputs(side_scratch(*rv.L.scratch)) : Scratch{};
  if (need_planes && plane_room) side_scr = planes_scratch(side_scr, reinterpret_cast<bf16*>(s->logits), n, plane_k);
  Launch L = rv.L;
  L.st = rv.L.side ? rv.L.side->st : nullptr;
  L.scratch = &side_scr;
  L.side = nullptr;
  beside = beside && !b.dspine && fused && !ps.capture && L.st && opts(rv.L).side_stream && rv.L.scratch && q8_room &&
           plane_room && can_stage_lin(b.fc, F, n, L) && can_stage_lin(b.ctx, H, n, L);
  if (beside) {
    CK(cudaEventRecord(rv.L.side->fork, rv.L.st));
    CK(cudaStreamWaitEvent(L.st, rv.L.side->fork, 0));
  } else {
    L = rv.L;
  }
  cudaStream_t st = L.st;
  float* taps = rv.b.feats + b.feats_offset;
  // A chunk: the rows of positions P->position - back + [0, n), as a round of n rows runs its context step on them.
  for (int back = leave + ps.kept_chunks * n; back > leave; back -= n) {
    kept_taps_rows(s->kept_taps.taps, s->m->kept_tap_rows, F, s->P, back, n, taps, rv.ld_feats, st);
    gemm(taps, rv.ld_feats, b.fc, H, F, rv.b.cx, H, n, false, L);
    norm_project(rv.b.cx, rv.b.h, rv.b.ckv, rv.ld_ckv, n, b.hidden_norm, b.ctx, b.ctx_width(), H, L, fused);
    shift_params(s->P, s->P_shift, -back, st);
    draft_ctx_kv(rv.b.ckv, rv.ld_ckv, b.k_norms.w, b.k_norms.eps, b.theta, b.layers(), b.nkv, b.hd, n, s->P_shift,
                 kPosKept, false, kv.draft_ctx_cache(), st, &L);
  }
  kept_context_end(s->P, leave, st);
  if (beside) CK(cudaEventRecord(rv.L.side->join, st));
  return beside;
}

void compact_path(const Pass& ps) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  cudaStream_t st = rv.L.st;
  for (const auto& blk : m->blocks)
    if (const auto* p = std::get_if<PleBlock>(&blk)) {
      const auto& sc = s->sconv.at(p->state);
      ple_compact({sc.win, sc.replay, sc.w_stride, sc.r_stride}, sc.channels, s->P, s->tree, st);
    }
  if (!s->index_bufs.empty()) {  // (not a drafter's keys: its context writes the accepted rows' again, as its K/V)
    std::vector<bool> compacted(s->index_bufs.size(), false);
    for (const auto& blk : m->blocks)
      if (const auto* a = std::get_if<AttnBlock>(&blk);
          a && a->index_state >= 0 && !m->states.kv[size_t(a->kv)].draft && !compacted[size_t(a->index_state)]) {
        compacted[size_t(a->index_state)] = true;
        compact_index(sparse_index(*a, nullptr), s->index_bufs.at(a->index_state).ref(), s->P, s->tree, st);
      }
  }
  compact_kv(s->tree_kv, s->n_tree_kv, s->tree_kv_bytes, s->P, s->tree, st);
  if (s->gdn_layers) {
    gdn_compact(s->gdn_layers, int(s->gdn.size()), s->gdn[0].replay, s->P, s->tree, st);
  } else {
    for (const auto& g : s->gdn) gdn_compact(nullptr, 1, g.replay, s->P, s->tree, st);
  }
  // What the drafters' context reads: the rows' tokens, final hidden states and taps.
  compact_rows(rv.b.tokens, 1, 1, s->P, s->tree, st);
  compact_rows(rv.b.x, size_t(m->hidden), m->hidden, s->P, s->tree, st);
  if (rv.b.hc_wide) {
    const int W = m->need.hc_streams * m->hidden;
    compact_rows(rv.b.hc_wide, size_t(W), W, s->P, s->tree, st);
  }
  if (rv.b.feats) compact_rows(rv.b.feats, size_t(rv.ld_feats), rv.ld_feats, s->P, s->tree, st);
}

void fold_left(flyx_seq* s, cudaStream_t st) {
  const GdnBuf& g = s->gdn.at(0);
  if (!s->gdn_layers || !gdn_fold_due(s->gdn_layers, int(s->gdn.size()), g.s_stride, g.w_stride, g.replay, s->P, st))
    throw std::logic_error("fold_left: gated delta nets that do not fold in two launches");
}

// Fold every recurrent state to the round's accepted rows (a round that leaves its gated delta nets' to the next,
// Pass::fold_ahead: its ShortConv windows').
void commit(const Pass& ps) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  if (ps.p->width == 0) return;  // plain rounds wrote the next window and state in the pass
  if (!s->sconv.empty()) {
    // s->sconv_layers holds alloc-time fixed VAs and is valid only in decode rounds (after pass-exit restore).
    if (!ps.round || (s->m->paged && s->m->paged->executor().in_pass())) {
      throw std::logic_error("shortconv_fold (commit): sconv_layers must never be read during a paged prefill pass");
    }
    // Beside the round's context step (its gated delta nets' fold left to the next round), joined at the pass's end:
    // what the next round reads.  Windows of the sequence's own memory (a paged window's pages are the executor's).
    const bool beside = s->sconv_alike && ps.fold_ahead && ps.res &&
                        std::none_of(s->sconv.begin(), s->sconv.end(), [](const ShortConvBuf& b) { return b.paged; });
    if (beside) {
      const ShortConvBuf& f = s->sconv[0];
      CK(cudaEventRecord(s->fold_side.fork, rv.L.st));
      CK(cudaStreamWaitEvent(s->fold_side.st, s->fold_side.fork, 0));
      shortconv_fold(s->sconv_layers, int(s->sconv.size()), f.w_stride, f.r_stride, kSlotLast, kSlotAfterLast,
                     kSlotLast, f.channels, f.conv, s->P, 0, &s->P->last_n, true, s->fold_side.st);
      CK(cudaEventRecord(s->fold_side.join, s->fold_side.st));
      ps.res->fold_work = true;
    } else if (s->sconv_alike) {
      const ShortConvBuf& f = s->sconv[0];
      shortconv_fold(s->sconv_layers, int(s->sconv.size()), f.w_stride, f.r_stride, kSlotLast, kSlotAfterLast,
                     kSlotLast, f.channels, f.conv, s->P, 0, &s->P->last_n, true, rv.L.st);
    } else {
      for (size_t i = 0; i < s->sconv.size(); ++i) {
        const ShortConvBuf& sc = s->sconv[i];
        shortconv_fold(s->sconv_layers + i, 1, sc.w_stride, sc.r_stride, kSlotLast, kSlotAfterLast, kSlotLast,
                       sc.channels, sc.conv, s->P, 0, &s->P->last_n, true, rv.L.st);
      }
    }
  }
  if (s->gdn.empty() || ps.fold_ahead) return;
  // Every layer in two launches when they are alike (the same arithmetic as a layer at a time).
  if (s->gdn_layers) {
    const GdnBuf& g = s->gdn[0];
    if (gdn_fold_layers(s->gdn_layers, int(s->gdn.size()), g.s_stride, g.w_stride, g.replay, kSlotLast, kSlotAfterLast,
                        kSlotLast, s->P, &s->P->last_n, rv.L.st))
      return;
  }
  for (auto& g : s->gdn) {
    gdn_recur(g.S, g.s_stride, kSlotLast, kSlotAfterLast, g.replay, kSlotLast, s->P, nullptr, 0, &s->P->last_n,
              kSkipIfNoop, rv.L.st);
    gdn_conv_fold(g.win, g.w_stride, kSlotLast, kSlotAfterLast, g.replay, kSlotLast, s->P, 0, &s->P->last_n, true,
                  rv.L.st);
  }
}

}  // namespace flyx::cuda
