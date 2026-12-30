// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GEMM on a weight of any format (bf16, NVFP4, packed GGML blocks, exact control projections), and the draft logits.
#include <mutex>

#include "backends/cuda/backend.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"

namespace flyx::cuda {

// A linear layer's weight [N, K]: bf16, NVFP4 or packed blocks (see kernels/launchers/gemm.cuh).

// Packed blocks on the rows staged for them: each run of one block type in the stack computes its columns (two runs
// in one launch where the kernels have that pair), and adds its columns' bias where there is one.
void gemm_packed(const Lin& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                 const float* bias) {
  gemm_blocks_staged_runs(W.blk.data(), int(W.blk.size()), K, y, ldy, rows, accumulate, L, bias);
}

// The GEMMs a run multiplies, each shape once (option log_shapes): what `cuda_bench tune gemm NxK...` takes.
void log_shape(const KernelOptions* opt, const char* fmt, int N, int K, int rows) {
  if (!opt || !opt->log_shapes) return;
  static std::mutex mu;
  static std::map<std::string, int> seen;  // log lines only
  const std::string key = std::string(fmt) + " " + std::to_string(N) + " " + std::to_string(K);
  std::lock_guard<std::mutex> lock(mu);
  if (seen[key]++ == 0) std::fprintf(stderr, "gemm shape %s (rows %d)\n", key.c_str(), rows);
}

// Skinny GEMM whose input a fused producer already wrote into the split scratch (8-bit inputs: in 8 bits).
void gemm_presplit(const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                   const float* bias) {
  log_shape(L.opt, W.packed() ? "blocks" : W.q ? "nvfp4" : "bf16", N, K, rows);
  // A fused norm's NVFP4 rows alone (Launch::a4_k) serve a prompt pass's NVFP4 weights; the other kernels below would
  // read another form of the staged rows (gemm_tc_staged checks the rest).
  if (L.a4_k && (W.packed() || !W.q || rows <= 16))
    throw std::logic_error("cuda: a fused norm's NVFP4 rows read by a GEMM that takes another form of them");
  if (W.packed()) {
    if (!W.q8_inputs()) blocks_stage_presplit(K, rows, L, false);  // the producer's bf16 rows as these kernels hold them
    return gemm_packed(W, K, y, ldy, rows, accumulate, L, bias);
  }
  if (W.q) gemm_fp4_presplit(W.q, W.s, W.rs, N, K, y, ldy, rows, accumulate, L);
  else flyx::cuda::gemm_presplit(W.w, N, K, y, ldy, rows, accumulate, L);
  if (bias) add_bias(y, ldy, bias, rows, N, L.st);
}

void mlp_glu_down(const float* x, int ldx, const Lin& w_gu, const Lin& w_down, int H, int I, float* proj, int ld_proj,
                  float* y, int ldy, int rows, bool accumulate, int act, bool exact, const Launch& L) {
  // NVFP4 weights on both sides (no exact control projection for either), 1..16 rows: the activated rows in bf16 into
  // proj (8 rows I bytes at least: free past the gate|up GEMM, whose float32 rows they replace), where the down GEMM
  // reads them as its high parts (its one plane: gemm_fp4_presplit reads no other).  Staged rows that are a fused
  // norm's NVFP4 planes (Launch::a4_k, a prompt pass's) are no rows these kernels read: the unfused path refuses them.
  const auto nvfp4 = [](const Lin& w) { return w.q && !w.packed() && !w.round.f32 && !w.round.b16; };
  bf16* const act_rows = reinterpret_cast<bf16*>(proj);
  if (!L.a4_k && nvfp4(w_gu) && nvfp4(w_down) && ld_proj >= 2 * I && I % 64 == 0 &&
      gemm_fp4_glu_takes(x, ldx, act_rows, I, H, rows, L)) {
    log_shape(L.opt, "nvfp4", 2 * I, H, rows);
    gemm_fp4_glu(x, ldx, w_gu.q, w_gu.s, w_gu.rs, I, H, act_rows, rows, act, exact, L);
    const Scratch act_planes = planes_scratch(*L.scratch, act_rows, rows, I);
    Launch down = L;
    down.scratch = &act_planes;
    gemm_presplit(w_down, H, I, y, ldy, rows, accumulate, down);
    return;
  }
  if (x) gemm(x, ldx, w_gu, 2 * I, H, proj, ld_proj, rows, false, L);
  else gemm_presplit(w_gu, 2 * I, H, proj, ld_proj, rows, false, L);
  swiglu_split(proj, ld_proj, I, rows, L, w_down.q8_inputs(), nullptr, {}, act, exact);
  gemm_presplit(w_down, H, I, y, ldy, rows, accumulate, L);
}

bool mlp_pass_glu_takes(const Lin& w_gu, const Lin& w_down, int H, int I, const float* proj, int ld_proj, int rows,
                        bool exact, const Launch& L) {
  // (proj holds the norm's rows; the scratch the activated ones, as swiglu_split's)
  if (rows <= 16 || exact || !L.scratch || w_gu.blk.size() != 1 || !w_gu.q8_inputs() || !w_down.q8_inputs() ||
      H % 32 != 0 || reinterpret_cast<uintptr_t>(proj) % 16 != 0 ||
      size_t(rows) * ld_proj * sizeof(float) < pass_rows_bytes(rows, H) || size_t(rows) * I > L.scratch->abuf_cap)
    return false;
  return gemm_blocks_pass_glu_takes(w_gu.blk[0], H, I, rows, L);
}

void mlp_pass_glu(const Lin& w_gu, int H, int I, int rows, int act, const Launch& in, const Launch& L) {
  log_shape(L.opt, "blocks", 2 * I, H, rows);
  gemm_blocks_pass_glu(w_gu.blk[0], H, I, L.scratch->q8, L.scratch->q8_scale, rows, act, in);
}

void gemm_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, bool asked) {
  for (int i = 0; i < n; ++i) log_shape(L.opt, "blocks", runs[i].W.rows, K, rows);
  gemm_blocks_round_group(runs, n, inputs, K, rows, L, asked);
}

void gemm_glu_presplit(const Lin& W, int I, int K, int rows, const Launch& L) {
  log_shape(L.opt, W.q ? "nvfp4" : "bf16", 2 * I, K, rows);
  if (L.a4_k && (W.packed() || !W.q))
    throw std::logic_error("cuda: a fused norm's NVFP4 rows read by a gate|up GEMM on weights other than NVFP4");
  gemm_glu_staged(W.w, W.q, W.s, W.rs, I, K, rows, L);
}

void gemm_on_glu(const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  log_shape(L.opt, W.q ? "nvfp4" : "bf16", N, K, rows);
  flyx::cuda::gemm_on_glu(W.w, W.q, W.s, W.rs, N, K, y, ldy, rows, accumulate, L);
}

void gemm(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate,
          const Launch& L, const float* bias) {
  // the bias onto y after the GEMM (packed blocks: in their GEMMs, gemm_blocks_staged; the same adds)
  auto add_b = [&] {
    if (bias) add_bias(y, ldy, bias, rows, N, L.st);
  };
  // Control projections read exact weights and float32 inputs in rounds of any width and in prefill passes of 16
  // rows or fewer (linear_f32).  Longer passes use the usual bf16 GEMM below (a router's too where moe_route_pass does
  // not take it, moe_layer), which on few outputs and many rows beats a float32 pass (Inkling-2-Mini's loop
  // controllers, 64 x 4608, 4096 rows on an A100: 177 us staged to bf16 and on the tensor cores against 664 us on
  // linear_f32_pass), but FLYX_ACT_F32's (f32_inputs), whose inputs are never rounded to one bf16 value:
  // router_f32_pass where it takes the weight (each input as two bf16 parts), else linear_f32_pass (the inputs as
  // they are), a row's bits the same in a pass of any length.  The two give a row different bits, so no row count
  // chooses between them: router_f32_pass runs the shortest passes too, where linear_f32_pass is faster (numerics.md).
  if ((W.round.f32 || W.round.b16) && (rows <= 16 || L.round_rows || W.f32_inputs)) {
    log_shape(L.opt, "f32", N, K, rows);
    if (rows <= 16 || L.round_rows) linear_f32(x, ldx, W.round, N, K, y, ldy, rows, accumulate, L.st, &L);
    else if (!accumulate && router_f32_pass_takes(x, ldx, W.round, N, K))
      router_f32_pass(x, ldx, W.round, N, K, y, ldy, rows, L);
    else linear_f32_pass(x, ldx, W.round, N, K, y, ldy, rows, accumulate, L.st);
    return add_b();
  }
  log_shape(L.opt, W.packed() ? "blocks" : W.q ? "nvfp4" : "bf16", N, K, rows);
  if (L.round_rows && rows > 16) {  // a wide round: the 1..16-row bits for every row
    if (W.q && !W.packed()) {
      gemm_fp4_rows(x, ldx, W.q, W.s, W.rs, N, K, y, ldy, rows, accumulate, L);
    } else if (!W.packed()) {  // bf16: k_gemm_skinny_mt, the weights read once a 16-row tile (gemm's round rows)
      flyx::cuda::gemm(x, ldx, W.w, N, K, y, ldy, rows, accumulate, L);
    } else if (W.blk[0].q8 && K % 32 == 0 && rows <= FLYX_MAX_WIDE_ROWS && L.scratch &&
               size_t(rows) * size_t(K) <= L.scratch->q8_round_cap) {
      // Packed blocks with inputs in 8 bits, where the scratch holds the round's rows: staged once, and the
      // round's kernels on them in as few launches as take them (gemm_blocks_staged:
      // KernelOptions::round_wide).
      blocks_stage(x, ldx, K, rows, L, true);
      gemm_packed(W, K, y, ldy, rows, accumulate, L, nullptr);  // (the bias: add_b below, the same adds)
    } else {
      for (int r0 = 0; r0 < rows; r0 += 16)
        gemm(x + size_t(r0) * ldx, ldx, W, N, K, y + size_t(r0) * ldy, ldy, std::min(16, rows - r0), accumulate, L);
    }
    return add_b();
  }
  if (W.packed()) {
    if (W.blk.size() == 1 && !bias) {
      gemm_blocks(x, ldx, W.blk[0], K, y, ldy, rows, accumulate, L);
      return;
    }
    const int runs = int(W.blk.size());
    if (const I8Rows a = gemm_blocks_i8_rows(W.blk.data(), runs, K, rows, L); a.blocks) {
      i8_quant(x, ldx, rows, K, a, L);
      gemm_blocks_i8(W.blk.data(), runs, K, a, y, ldy, rows, accumulate, L);
      return add_b();
    }
    blocks_stage(x, ldx, K, rows, L, W.blk[0].q8);
    return gemm_packed(W, K, y, ldy, rows, accumulate, L, bias);
  }
  if (W.q) gemm_fp4(x, ldx, W.q, W.s, W.rs, N, K, y, ldy, rows, accumulate, L);
  else flyx::cuda::gemm(x, ldx, W.w, N, K, y, ldy, rows, accumulate, L);
  add_b();
}

// Whether gemm above reads these 1..16 rows of a round as three bf16 parts on the skinny kernel: a dense bf16 weight
// that no exact control projection stands in for.  Then a producer that writes the parts itself, and gemm_presplit
// after it, give the same bits.
bool gemm_reads_split(const float* x, int ldx, const Lin& W, int K, const Launch& L) {
  return !W.round.f32 && !W.round.b16 && !W.packed() && !W.q && W.w && gemm_skinny_takes(x, ldx, W.w, K, L);
}

// Draft logits for `rows` rows of x.
void draft_logits(const HeadBlock& h, const float* x, int ldx, float* y, int rows, const Launch& L) {
  if (h.draft.q)
    gemm(x, ldx, h.draft, h.vocab, h.hidden, y, h.vocab, rows, false, L);
  else if (h.wb.data)
    gemm_blocks(x, ldx, h.wb, h.hidden, y, h.vocab, rows, false, L);
  else
    gemm(x, ldx, h.w, h.vocab, h.hidden, y, h.vocab, rows, false, L);
}

bool gemm_router_takes(const Lin& W, int N, int rows, const Launch& L) {
  return N > 128 && (W.round.f32 || W.round.b16) && (rows <= 16 || L.round_rows);
}

// A sparse MoE's router of more than 128 outputs where gemm reads its exact float32 weights (linear_f32: a round's
// rows, a pass of 16 or fewer): the same sums from router_f32, whose kernel asks for its weights before it waits for
// the rows.  False, and nothing launched, for any other weight or pass and for a router of 128 outputs or fewer:
// the router is gemm's then (128 or fewer: linear_f32's k_linear_f32_split, eight warps an output and another order
// of sums than router_f32's).
bool gemm_router(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, const Launch& L) {
  if (!gemm_router_takes(W, N, rows, L)) return false;
  log_shape(L.opt, "f32", N, K, rows);
  router_f32(x, ldx, W.round, N, K, y, ldy, rows, L);
  return true;
}

}  // namespace flyx::cuda
