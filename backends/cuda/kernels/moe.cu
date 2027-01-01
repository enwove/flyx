// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which kernels compute a sparse MoE layer's experts: the GGML block kernels (moe_blocks_*.cu) with the dp4a kernel's
// configuration the tuning tables give (variants/candidates.toml: moe_dp4a, moe_gate_up), MXFP4's (moe_mxfp4_*.cu),
// NVFP4's (moe_nvfp4.cu, moe_w4a4.cu) and bf16's (moe_bf16.cu), a pass's or round's rows staged, grouped and summed for
// each.  The router is moe_route.cu, the grouping moe_tasks.cu, the rows' other steps moe_rows.cu.
//
// Strict Gate 4 row-count invariance (0.00e+00 across R=1, R=2..16, R=256, fused vs unfused, sc vs nullptr):
//   * NVFP4: one fixed MMA span per K (bf16 inputs) at every width; option moe_nvfp4_rounds=q8: rounds and passes of
//     16 rows or fewer the GGML blocks' 8-bit 32-stream dp4a tile (nvfp4_q8_view).
//   * GGML blocks (q8): fixed 32-stream ascending K accumulation + balanced xor tree (1,2,4,8,16) shared by
//     both k_moe_blocks_q8_dp4a and INT8 Tensor Core k_moe_blocks_q8_mma.
//   * BF16: fixed kMoeKT=1024 per-lane FMA + balanced xor tree across decode and compacted grouped tasks (rounds;
//     prefill passes on bf16 tensor cores, moe_bf16_pass: a row the same in any pass).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_internal.h"
#include "backends/cuda/kernels/norm.cuh"
#include "backends/cuda/variants/moe_down.h"

namespace flyx::cuda {

namespace {

const MoeBlockOps* moe_block_ops(int dtype) {
  for (const MoeBlockOps* (*grp)(int) :
       {moe_block_ops_legacy, moe_block_ops_k, moe_block_ops_iq_low, moe_block_ops_iq_high, moe_block_ops_nvfp4})
    if (const MoeBlockOps* ops = grp(dtype)) return ops;
  return nullptr;
}

// act8 in MXFP8 a chunk at a time: each chunk's scales from a 4-byte word, as the down pass reads them
void check_mxfp8_chunks(int rows, int chunk, int top_k, int K) {
  if (rows > chunk && size_t(chunk) * size_t(top_k) * size_t(K / 32) % 4)
    throw std::runtime_error("moe_gate_up, moe_down: MXFP8 inputs staged for the down GEMM in chunks whose scales "
                             "start off 4-byte words");
}

// The rows of a tensor-core task for a chunk of rc rows and M pairs of a pass of `pass` rows.  The prompt kernel
// follows the pass, never the chunks the scratch splits it into: every prompt pass of more than FLYX_MAX_ROWS rows on a
// block type the prompt kernel is compiled for (mmq: moe_mmq_type) takes its 64-row tasks in every chunk, its last one
// of 16 rows or fewer too, whatever their density, so a row's sums depend neither on the pass nor on where the chunks
// fall (numerics class K).  Everything else keeps the rounds' bits: a dense chunk of more than FLYX_MAX_ROWS rows (2 or
// more rows an expert on average) the tensor-core kernels on tasks of 16 rows (the MMA kernel or the wide one, as
// moe_blocks_impl.cuh's launch_mma_q8 picks) or on the type's tasks of 32 rows (MoeBlockOps::mma_rows: the wide
// kernel's, the same bits at either height), the rest the low-register dp4a kernels (4-row tasks); so do a round's rows
// (Launch::round_rows, a wide round's up to FLYX_MAX_WIDE_ROWS: numerics class R), the passes of 16 rows or fewer, and
// every pass with option moe_mmq=0.
bool moe_prompt_mmq(const Launch& L, int pass, bool mmq) {
  return !L.round_rows && pass > FLYX_MAX_ROWS && opts(L).moe_mmq && mmq;
}

int moe_mma_rows(const Launch& L, int pass, int rc, int M, int n_experts, bool mmq, const MoeBlockOps& ops, int K) {
  if (moe_prompt_mmq(L, pass, mmq)) return kMoeMmqRows;
  if (rc <= FLYX_MAX_ROWS || M < 2 * n_experts) return 0;
  return ops.mma_rows ? ops.mma_rows(M, n_experts, K) : 16;
}

// A larger route group changes only the number of rows sharing weights. Preserve the old
// chunk for rounds, legacy kernels and callers with only a chunk of input staging.
int moe_packed_chunk(const MoeScratch* sc, const Launch& L, int rows, int pass, int n_experts, int top_k,
                     size_t inputs, bool mmq) {
  if (!sc) return rows;
  // A chunk of a whole pass (MoeScratch::chunk_rows where moe_stage_chunk_rows gives the pass) within grid.y on
  // the smallest tasks the callers group, of 4 rows (the dp4a and a16h kernels': their bm), as chunks of 256 rows were
  // at any top_k: max_work_tiles(rows * top_k, n_experts, 4) <= kMaxGridY.  A pass of kMaxPrefillRows is within it
  // whole up to a top_k of 15; a row's bits are the same in any chunk.
  const int chunk = std::min(std::max(1, sc->chunk_rows), moe_grid_rows(n_experts, top_k, 4));
  if (!sc->q8_a || !moe_prompt_mmq(L, pass, mmq) || sc->group_rows <= chunk) return chunk;
  // MMQ tiles rows by kMoeMmqRows per expert, so grid.y = max_work_tiles(rows * top_k, n_experts, kMoeMmqRows).
  const int group = std::min({rows, sc->group_rows, moe_grid_rows(n_experts, top_k, kMoeMmqRows)});
  return group > chunk && sc->q8_capacity() / size_t(group) >= inputs ? group : chunk;
}

bool moe_round_scratch(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  return rows > 0 && rows <= FLYX_MAX_ROWS && sc && rows <= sc->chunk_rows && W.n_experts <= sc->max_experts &&
         top_k > 0 && top_k <= sc->max_top_k && sc->pairs && sc->tasks && sc->n_tasks;
}

// The moe_dp4a configuration of a packed expert dp4a GEMM of `rows` rows of block type `dtype`: the options' where
// they force one compiled for this op and row band, else fused gate|up or down rules, else the original tiles.
int moe_dp4a_cfg(const KernelOptions& o, int dtype, int rows, bool fused_gate_up, bool is_down = false,
                 int K = INT_MAX) {
  if (o.moe_dp4a >= 0 && moe_dp4a_compiled(dtype, o.moe_dp4a, fused_gate_up, rows, is_down)) return o.moe_dp4a;
  if (fused_gate_up) return moe_gate_up_dp4a(o.tuning, dtype, rows);
  if (is_down) return moe_down_dp4a(o.tuning, dtype, rows, K);
  return tables::kMoeDp4aOriginal;
}

}  // namespace

const MoeDp4aConfig kMoeDp4aConfigs[] = {
#define X(i, C, U) {C, U},
    FLYX_MOE_DP4A(X)
#undef X
};
const int kMoeDp4aConfigCount = FLYX_MOE_DP4A_COUNT;

const char* moe_dp4a_name(int cfg) {
  static constexpr const char* kNames[] = {
#define X(i, C, U) C == 0 ? "original" : #C "x" #U,
      FLYX_MOE_DP4A(X)
#undef X
  };
  return cfg >= 0 && cfg < FLYX_MOE_DP4A_COUNT ? kNames[cfg] : "default";
}

bool moe_dp4a_compiled(int dtype, int cfg, bool fused_gate_up, int rows, bool is_down) {
#if FLYX_TUNE_CANDIDATES
  return moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, 0, is_down);
#else
  if (cfg == tables::kMoeDp4aOriginal) return true;
  const int arch = compiled_arch();
  return arch > 0 && moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, arch, is_down);
#endif
}

int moe_gate_up_dp4a(int tuning, int dtype, int rows) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeGateUp);
  for (const tables::MoeGateUpRule& r : tables::kMoeGateUp)
    if (r.sku == s && (r.dtype == dtype || r.dtype < 0) && rows >= r.lo && rows <= r.hi) return r.cfg;
  // gen_gemm_tables.py: every list of these rules ends with one for the rest
  throw std::runtime_error("moe_gate_up: no rule for " + std::to_string(rows) + " rows (variants)");
}

int moe_down_dp4a(int tuning, int dtype, int rows, int K) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeDown);
  const MoeDownMatch m =
      moe_down_match_rules(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount), s, dtype, rows, K, false);
  if (m.cfg >= 0) return m.cfg;
  throw std::runtime_error("moe_down: no rule for " + std::to_string(rows) + " rows (variants)");
}

int moe_down_half(int tuning, int dtype, int rows, int K) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeDown);
  return moe_down_half_from_rules(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount), s, dtype, rows, K);
}

const char* moe_down_half_name(int cfg) {
  switch (cfg) {
    case 0: return "off";
    case 1: return "1";
    case 2: return "2";
    case 4: return "4";
    default: return "default";
  }
}

bool moe_down_half_compiled(int dtype, int c, int rows) {
#if FLYX_TUNE_CANDIDATES
  return moe_dp4a_half_cfg_compiled(dtype, c, rows, 0);
#else
  if (c == 2 && is_moe_dp4a_half_default_type(dtype)) return true;
  const int arch = compiled_arch();
  return arch > 0 && moe_dp4a_half_cfg_compiled(dtype, c, rows, arch);
#endif
}

void hybrid_finish(const HybridFinish& a, int dtype, bool fuse_act, int pairs, cudaStream_t st) {
  if (dtype == kColdBf16Rows) return hybrid_finish_bf16(a, fuse_act, pairs, st);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(dtype);
  if (!ops || !ops->hybrid_finish) throw std::logic_error("hybrid_finish: a block type the CPU does not compute");
  if (pairs > 0) ops->hybrid_finish(a, fuse_act, pairs, st);
}

void hybrid_finish_down(const HybridFinish& a, int dtype, int pairs, cudaStream_t st) {
  if (dtype == kColdBf16Rows) return hybrid_finish_bf16(a, false, pairs, st);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(dtype);
  if (!ops || !ops->hybrid_finish_down)
    throw std::logic_error("hybrid_finish_down: a block type the CPU does not compute for down");
  if (pairs > 0) ops->hybrid_finish_down(a, pairs, st);
}

bool moe_down_pairs16(bool nvfp4, int blk_dtype, bool blk_q8, int pass_rows, int top_k, int H, int K,
                      const MoeScratch* sc, const Launch& L) {
  if (!opts(L).moe_pairs_f16 || L.round_rows || pass_rows <= FLYX_MAX_ROWS || !sc || !sc->down_buf || !sc->tasks ||
      !sc->pairs)
    return false;
  Launch pass = L;
  pass.pass_rows = pass_rows;
  if (nvfp4) {  // launch_nvfp4_down's W4A4 path for every group of the pass
    if ((H & 1) != 0) return false;
    const int group = std::min(pass_rows, nvfp4_group_rows(sc, top_k));
    return nvfp4_prompt(pass, pass_rows) && nvfp4_a4_take(pass, group * top_k, K, sc);
  }
  return moe_blocks_pairs16(blk_dtype, blk_q8, K, opts(L)) && sc->q8_a && moe_prompt_mmq(pass, pass_rows, true);
}

bool moe_blocks_pairs16(int blk_dtype, bool blk_q8, int K, const KernelOptions& o) {
  // moe_blocks_down's fast prompt kernels (moe_q8_fast: Q8_0, Q5_0, Q4_0, IQ4_NL) for every chunk of the pass
  const bool fast_type = blk_dtype == FLYX_DT_GGML_Q8_0 || blk_dtype == FLYX_DT_GGML_Q5_0 ||
                         blk_dtype == FLYX_DT_GGML_Q4_0 || blk_dtype == FLYX_DT_GGML_IQ4_NL;
  return fast_type && blk_q8 && o.moe_q8_fast && K % 64 == 0;  // K: kQ8FastBK
}

bool moe_q8_mins(const ExpertMat& W) {
  const MoeBlockOps* ops = W.packed() ? moe_block_ops(W.blk.dtype) : nullptr;
  return ops && ops->mins;
}

bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc) {
  if (!W.packed() || !W.blk.q8 || K <= 0 || K % 32 != 0 || !moe_round_scratch(W, rows, top_k, sc)) return false;
  // A format with minima: whole warps of four groups only (K % 128), where k_moe_stage_q8's half-group sums, which
  // rmsnorm_moe_q8 has to reproduce, have every lane of the warp behind them.
  const bool sums_ok = !moe_q8_mins(W) || (sc->q8_s && K % 128 == 0);
  return sums_ok && sc->q8_a && sc->q8_d && sc->stage_elems >= size_t(rows) * K;
}

bool moe_round_bf16(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  return W.bf16_rows() && moe_round_scratch(W, rows, top_k, sc) && sc->down_buf;
}

ExpertMat nvfp4_q8_view(const ExpertMat& W) {
  if (W.packed() || !W.q || !W.s) return W;
  ExpertMat v;
  v.n_experts = W.n_experts;
  v.N = W.N;
  v.rs = W.rs;
  v.blk.data = W.q;
  v.blk.scales = reinterpret_cast<const uint16_t*>(W.s);
  v.blk.dtype = FLYX_DT_GGML_NVFP4;
  v.blk.rows = W.n_experts * W.N;
  v.blk.q8 = true;
  return v;
}

bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() && W.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8)
    return moe_round_q8(nvfp4_q8_view(W), rows, top_k, K, sc);
  return moe_round_q8(W, rows, top_k, K, sc);
}

int moe_nvfp4_rounds_kind(const Launch& L, int rows) {
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  return L.round_rows || pass <= FLYX_MAX_ROWS ? opts(L).moe_nvfp4_rounds : kNvfp4RoundsMma;
}

bool moe_situ_exact(const Launch& L, int rows, const ExpertMat& W) {
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  const bool takes = W.packed() ? W.blk.q8 : W.q ? moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8 : W.bf16_rows();
  return takes && opts(L).moe_situ == kSituExact && (L.round_rows || pass <= FLYX_MAX_ROWS);
}

bool moe_round_q8_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() || !W.blk.q8 || rows <= 0 || top_k <= 0 || K <= 0 || K % 32 != 0 || !sc || !sc->q8_a || !sc->q8_d ||
      !sc->down_buf)
    return false;
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) return false;
  if (ops->mins && (!sc->q8_s || K % 128 != 0)) return false;
  if (sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K)) return false;
  const bool has_sc = sc->tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const int pass = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass, W.n_experts, top_k, size_t(top_k) * K,
                                     W.blk.q8 && ops->mmq);
  return rows <= chunk;
}

bool moe_round_bf16_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  return moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsMma && !W.packed() && W.q && K > 0 && K % 64 == 0 &&
         moe_round_scratch(W, rows, top_k, sc) &&
         sc->down_buf && sc->bf16_a && sc->stage_elems >= size_t(rows) * top_k * K;
}

namespace {

// Whether a pass on MXFP4 experts with 8-bit inputs takes moe_mxfp4_q8_pass (MoeScratch::mxfp4_passes, option
// moe_mmq), not the blocks kernels every other GGML type takes
bool moe_mxfp4_q8_passes(const Launch& L, const MoeScratch* sc) { return sc && sc->mxfp4_passes && opts(L).moe_mmq; }

}  // namespace

// A pass (moe_gate_up and moe_down) on MXFP4 experts with MXFP8 inputs (FLYX_ACT_MXFP8, and FLYX_ACT_MXFP8_Q8's passes)
// or 8-bit ones where the pass kernel takes them (moe_mxfp4_q8_passes): the gate|up pass kernel writes the activations
// staged for the down pass kernel.
bool moe_mxfp4_act8_staged(const ExpertMat& W, int rows, const Launch& L, const MoeScratch* sc) {
  return W.packed() && W.blk.dtype == FLYX_DT_GGML_MXFP4 && !W.blk.bf16 &&
         (W.blk.mxfp8 || W.blk.mxfp8_q8 || (W.blk.q8 && moe_mxfp4_q8_passes(L, sc))) && rows > FLYX_MAX_ROWS &&
         !L.round_rows;
}

namespace {

// Where act8 (moe_gate_up, moe_down) holds the chunk of rows from r0 of `rows`, top_k pairs a row and K values a pair:
// its values, then its scales (sb bytes each) past every row's values.
size_t act8_values(int r0, int top_k, int K) { return size_t(r0) * top_k * K; }
size_t act8_scales(int rows, int r0, int top_k, int K, size_t sb) {
  return size_t(rows) * top_k * K + size_t(r0) * top_k * (K / 32) * sb;
}

}  // namespace

// Bank calls operate on grouped tiles of up to a whole pass (or a single-row direct dp4a pass with bank bounds;
// the pairs and tasks hold group_rows rows; a deferred reduction's down_buf all of them). Direct unbanked kernels
// index the complete expert table.
void check_bank(BankRange bank, const ExpertMat& weights, int rows, int k, const MoeScratch* sc) {
  if (bank.first < 0 && bank.count == 0) return;
  if (bank.first < 0 || bank.count != weights.n_experts || rows < 1 || !sc || !sc->tasks || !sc->pairs ||
      !sc->n_tasks || rows > std::max(sc->chunk_rows, sc->group_rows) || k > sc->max_top_k ||
      bank.count > sc->max_experts)
    throw std::runtime_error("MoE bank requires grouped projection scratch for the entire tile");
}

// moe_bank_gate_up's and moe_down_rows's packed path, ahead of which no other path takes W in a pass (NVFP4's 8-bit
// view, MXFP8 or bf16) but the MXFP4 pass kernels of 8-bit experts, whose sums are the same bits at every tile shape
// (with 8-bit inputs the prompt MMQ kernel's): none's bits depend on a count of experts.
bool moe_pass_mmq_weights(const ExpertMat& W, const KernelOptions& o) {
  if (!W.packed() || !W.blk.q8 || W.blk.mxfp8 || W.blk.mxfp8_q8 || W.blk.bf16 || !o.moe_mmq) return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  return ops && !ops->rounds_only && ops->mmq;
}

bool moe_pass_mmq_takes(const ExpertMat& W, int rows, bool fuse_act, int I, const MoeScratch* sc, const Launch& L) {
  if (rows <= 0 || !sc || !sc->q8_a || !sc->tasks || !sc->pairs || !sc->down_buf) return false;
  if (!moe_pass_mmq_weights(W, opts(L)) || (fuse_act && W.N != 2 * I)) return false;
  return moe_prompt_mmq(L, L.pass_rows ? L.pass_rows : rows, true);
}

int moe_bank_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                     const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc,
                     const Launch& L, bool q8_ready, bf16* act_bf16, BankRange bank, uint8_t* act8,
                     const ExpertMat* W_up, const ExpertGroupTable* gt, const ExpertGroupTable* gt_up,
                     int grouped_in) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up: invalid ExpertGroupTable");
  if (gt_up && (!gt || !gt_up->group_base || gt_up->group_experts != gt->group_experts))
    throw std::logic_error("moe_bank_gate_up: gt_up requires matching gt ExpertGroupTable");
  if (!W.packed() && W.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8) {
    ExpertMat up_view;
    if (W_up) up_view = nvfp4_q8_view(*W_up);
    return moe_bank_gate_up(x, ldx, nvfp4_q8_view(W), eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L,
                            q8_ready, act_bf16, bank, act8, W_up ? &up_view : nullptr, gt, gt_up, grouped_in);
  }
  check_bank(bank, W, rows, top_k, sc);
  const int first = bank.first;
  // A bank's ids are its slots, not the experts the biases are indexed by
  if (mact.bias && first >= 0) throw std::logic_error("moe_gate_up: gate|up biases on an expert bank");
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  if (q8_ready && !moe_round_q8(W, rows, top_k, K, sc))
    throw std::runtime_error("moe_gate_up: pre-staged input requires a staged Q8 round");
  if (act_bf16 && !moe_round_q8(W, rows, top_k, K, sc) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_gate_up: BF16 output requires a staged Q8 round or a pass on MXFP4 bf16 experts");
  if (act_bf16 && (!fuse_act || ld_out != I))
    throw std::runtime_error("moe_gate_up: BF16 output requires contiguous fused activations");
  if (act8 && (!fuse_act || q8_ready || act_bf16 || !moe_mxfp4_act8_staged(W, rows, L, sc)))
    throw std::runtime_error("moe_gate_up: staged 8-bit output requires fused activations in a pass on MXFP4 experts");
  if (W_up && (!fuse_act || !W.packed() || !W_up->packed() || W.blk.dtype != W_up->blk.dtype || !W.blk.q8 ||
               !W_up->blk.q8 || W.N != I || W_up->N != I || W.n_experts != W_up->n_experts))
    throw std::runtime_error("moe_gate_up: separate W_up requires matching packed Q8 gate/up weights with N == I");
  // A prefill pass of more than FLYX_MAX_ROWS rows (the pass's, Launch::pass_rows, where a caller splits one); a round
  // of any width (Launch::round_rows: a wide lookup round's 17..64 rows too) takes a round's kernels and inputs, every
  // row a 1..16-row round's bits
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;
  // MXFP4 experts with MXFP8 inputs (every pass, or prefill passes alone): sm_120a's block-scaled tensor cores
  if (W.packed() && (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass))) {
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d ||
        W.n_experts > sc->max_experts || top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: MXFP8 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    if (act8) check_mxfp8_chunks(rows, chunk, top_k, I);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(rc) * size_t(K))
        throw std::runtime_error("moe_gate_up: MXFP8 rows past the scratch");
      auto* xa = reinterpret_cast<uint8_t*>(sc->q8_a);
      auto* xs = reinterpret_cast<uint8_t*>(sc->q8_d);
      stage_mxfp8(x + size_t(r0) * ldx, ldx, K, rc, *sc, L);
      const int* ec = eidx + size_t(r0) * top_k;
      // a prefill pass the pass kernels (one sum an output in K's order, any tile), a round the K-split ones
      const int bm = pass ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts) : moe_mxfp4_bm(M, W.n_experts);
      group_tasks(ec, M, W.n_experts, bm, sc, st, first);
      grouped = rc == rows ? bm : 0;
      float* oc = act8 ? nullptr : out + size_t(r0) * top_k * ld_out;
      // act8: the down GEMM's inputs, e4m3 codes and ue8m0 exponents
      uint8_t* oq = act8 ? act8 + act8_values(r0, top_k, I) : nullptr;
      uint8_t* os = act8 ? act8 + act8_scales(rows, r0, top_k, I, 1) : nullptr;
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (pass)
        moe_mxfp4_mxfp8_pass(fuse_act, false, bm, xa, xs, W, N_work, I, K, *sc, mt, top_k, mact, oc, ld_out, L, oq,
                             os);
      else moe_mxfp4_mxfp8_mma(fuse_act, false, bm, xa, xs, W, N_work, I, K, *sc, mt, top_k, mact, oc, ld_out, L);
    }
    return grouped;
  }
  if (W.packed() && W.blk.bf16) {  // MXFP4 experts with bf16 inputs: the bf16 tensor cores (moe_mxfp4_bf16.cu)
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !sc || !sc->tasks || !sc->pairs || !sc->bf16_a ||
        W.n_experts > sc->max_experts || top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: bf16 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(rc) * size_t(K)) throw std::runtime_error("moe_gate_up: bf16 rows past the scratch");
      // a prefill pass the pass kernels (one sum an output in K's order, any tile), its experts' classes a launch
      // each; a round the K-split ones
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, opts(L).tuning, M, W.n_experts, rc);
      moe_mxfp4_bf16_stage(x + size_t(r0) * ldx, ldx, K, rc, sc->bf16_a, L);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, plan, sc, st, first);
      grouped = rc == rows ? moe_task_plan_code(plan) : 0;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      bf16* oc16 = act_bf16 ? act_bf16 + size_t(r0) * top_k * ld_out : nullptr;  // the down GEMM's input in bf16
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                              oc, ld_out, L, oc16, gt);
        else
          moe_mxfp4_bf16_mma(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                             oc, ld_out, L, gt);
      }
    }
    return grouped;
  }
  // MXFP4 experts with 8-bit inputs in a prefill pass of a scratch of mxfp4_passes: the pass kernels (one sum an output
  // in K's order, any tile), in MXFP8 where the scratch says so (mxfp8_passes)
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !q8_ready && !act_bf16 &&
      moe_mxfp4_q8_passes(L, sc)) {
    if (!sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d || W.n_experts > sc->max_experts ||
        top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    const bool mxfp8 = sc->mxfp8_passes;
    if (act8 && mxfp8) check_mxfp8_chunks(rows, chunk, top_k, I);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->q8_capacity() < size_t(rc) * size_t(K))
        throw std::runtime_error("moe_gate_up: 8-bit rows past the scratch");
      // the rows in 8 bits as the GGML experts' packed path stages them (BankRange::staged: once for a pass's banks)
      if (stage_inputs(bank.staged, mxfp8 ? MoeStaged::mxfp8 : MoeStaged::q8, rc, rows)) {
        if (mxfp8) stage_mxfp8(x + size_t(r0) * ldx, ldx, K, rc, *sc, L);
        else moe_stage_q8(x + size_t(r0) * ldx, ldx, K, rc, *sc, false, st);
      }
      const int bm = mxfp8 ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts)
                           : moe_mxfp4_q8_pass_rows(M, W.n_experts, !act8);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? bm : 0;
      float* oc = act8 ? nullptr : out + size_t(r0) * top_k * ld_out;
      if (mxfp8) {
        moe_mxfp4_mxfp8_pass(fuse_act, false, bm, reinterpret_cast<const uint8_t*>(sc->q8_a),
                             reinterpret_cast<const uint8_t*>(sc->q8_d), W, N_work, I, K, *sc,
                             max_work_tiles(M, W.n_experts, bm), top_k, mact, oc, ld_out, L,
                             act8 ? act8 + act8_values(r0, top_k, I) : nullptr,
                             act8 ? act8 + act8_scales(rows, r0, top_k, I, 1) : nullptr, gt);
        continue;
      }
      // act8: the down GEMM's inputs, int8 values and float32 scales
      int8_t* oq = act8 ? reinterpret_cast<int8_t*>(act8 + act8_values(r0, top_k, I)) : nullptr;
      float* os = act8 ? reinterpret_cast<float*>(act8 + act8_scales(rows, r0, top_k, I, sizeof(float))) : nullptr;
      moe_mxfp4_q8_pass(fuse_act, false, bm, sc->q8_a, sc->q8_d, W, N_work, I, K, *sc,
                        max_work_tiles(M, W.n_experts, bm), top_k, mact, oc, ld_out, L, oq, os, gt);
    }
    return grouped;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_gate_up: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc = sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const bool mmq = ops->mmq && (!fuse_act || W.N == 2 * I || (W_up && W.N == I));
    const int chunk =
        moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass_rows, W.n_experts, top_k, size_t(K), W.blk.q8 && mmq);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* xc = x + size_t(r0) * ldx;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->q8_capacity() >= size_t(rc) * size_t(K);
      if (can_q8 && !q8_ready &&
          stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rc, rows))
        stage_q8_dependent(xc, ldx, K, rc, *sc, ops->mins, L);
      const int M = rc * top_k;
      // The 64-row prompt MMQ kernel and dp4a both support separate W_up/gt_up fusion; launch_mma_q8 does not.
      int mma = (can_q8 && has_sc && !ops->rounds_only)
                    ? moe_mma_rows(L, pass_rows, rc, M, W.n_experts, mmq, *ops, K)
                    : 0;
      if (W_up && mma != kMoeMmqRows) mma = 0;
      const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rc, fuse_act, false);
      int mt = 0;
      if ((rc > 1 || mma || (!can_q8 && first >= 0)) && has_sc) {
        const int bm = mma ? mma : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        if (rc != rows || !tiles_serve(grouped_in, bm, rc))
          group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
        grouped = rc == rows ? bm : 0;
      }
      // moe_situ=exact's sequence applies to what the betas say (moe_act_base): the others have no exact form.
      ops->gu(xc, ldx, W, ec, rc, top_k, I, K, mact, fuse_act, oc, ld_out, sc, mt, mma, dp4a, L, act_bf16,
              moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, W_up, gt, gt_up);
    }
    return grouped;
  }
  if (W.q)
    return nvfp4_gate_up(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, first, bank.staged);
  return bf16_gate_up(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, bank, gt);
}

namespace {

// moe_bank_down; then: the next block's norm, true where the weighted sum applied it (a pass's MXFP4 kernels)
bool moe_down_rows(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, BankDispatch dispatch, const float* bias,
                   const uint8_t* act8, const NextNorm& then, bool q8_ready, const ExpertGroupTable* gt = nullptr) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_down_rows: invalid ExpertGroupTable");
  // An NVFP4 expert file's q8 rounds (q8exact) on the planes' 8-bit view: moe_down's calls as a bank's
  if (!W.packed() && W.q && !act_bf16 && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8)
    return moe_down_rows(act, ld_act, nvfp4_q8_view(W), eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                         nullptr, grouped, dispatch, bias, act8, then, q8_ready, gt);
  check_bank(dispatch.range, W, rows, top_k, sc);
  const int first = dispatch.range.first;
  if ((dispatch.defer_reduce || first >= 0) && (!sc || !sc->down_buf))
    throw std::runtime_error("MoE bank needs reduction slots");
  // A bank's ids are its slots, not the experts the biases are indexed by, and a deferred sum adds no bias
  if (bias && (dispatch.defer_reduce || first >= 0))
    throw std::logic_error("moe_down: down biases on an expert bank");
  cudaStream_t st = L.st;
  // a pass's weighted sum of a chunk of rc rows from r0, with the next block's norm where it is asked for: rows up to
  // moe_weighted_sum_norm's widest (k_rmsnorm's register cache, kNormCache * 512 = 8192), any top_k
  const bool sum_norm = then.w && !dispatch.defer_reduce && rows > FLYX_MAX_ROWS && H % 32 == 0 &&
                        H <= kNormCache * 512 && ld_out % 4 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
                        reinterpret_cast<uintptr_t>(bias) % 16 == 0;
  auto sum_rows = [&](int r0, int rc, const int* ec) {
    if (sum_norm)
      moe_weighted_sum_norm(sc->down_buf, ew + size_t(r0) * top_k, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, ec, bias, then, rc, r0, rows, L);
    else
      weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out, accumulate,
                   ec, bias, st);
  };
  if (act_bf16 && !moe_round_bf16_down(W, rows, top_k, K, sc, L) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_down: pre-staged BF16 input requires an NVFP4 round or a pass on MXFP4 bf16 experts");
  if (act8 && !moe_mxfp4_act8_staged(W, rows, L, sc))
    throw std::runtime_error("moe_down: pre-staged 8-bit input requires a pass on MXFP4 experts");
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;  // as moe_gate_up
  if (W.packed() && (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass))) {  // MXFP8 inputs (moe_gate_up)
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->q8_a && sc->q8_d &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !has_down)
      throw std::runtime_error("moe_down: MXFP8 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    if (act8) check_mxfp8_chunks(rows, chunk, top_k, K);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(M) * size_t(K)) throw std::runtime_error("moe_down: MXFP8 rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      // the rows in MXFP8: as moe_gate_up staged them (act8), else staged here
      auto* sq = reinterpret_cast<uint8_t*>(sc->q8_a);
      auto* ss = reinterpret_cast<uint8_t*>(sc->q8_d);
      const uint8_t* xa = act8 ? act8 + act8_values(r0, top_k, K) : sq;
      const uint8_t* xs = act8 ? act8 + act8_scales(rows, r0, top_k, K, 1) : ss;
      if (!act8) stage_mxfp8(act + size_t(r0) * top_k * ld_act, ld_act, K, M, *sc, L);
      const int bm = pass ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts) : moe_mxfp4_bm(M, W.n_experts);
      if (rc != rows || !tiles_serve(grouped, bm, rc)) group_tasks(ec, M, W.n_experts, bm, sc, st, first);
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (pass) moe_mxfp4_mxfp8_pass(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
      else moe_mxfp4_mxfp8_mma(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
      if (!dispatch.defer_reduce)
        sum_rows(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed() && W.blk.bf16) {  // MXFP4 experts with bf16 inputs (moe_gate_up)
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->bf16_a &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !has_down)
      throw std::runtime_error("moe_down: bf16 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(M) * size_t(K)) throw std::runtime_error("moe_down: bf16 rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, opts(L).tuning, M, W.n_experts, rc);
      // the rows in bf16: as moe_gate_up wrote them (act_bf16), else staged here
      const bf16* xa = act_bf16 ? act_bf16 + size_t(r0) * top_k * K : sc->bf16_a;
      if (!act_bf16) moe_mxfp4_bf16_stage(act + size_t(r0) * top_k * ld_act, ld_act, K, M, sc->bf16_a, L);
      if (rc != rows || !tiles_serve(grouped, moe_task_plan_code(plan), rc))
        group_tasks(ec, M, W.n_experts, plan, sc, st, first);
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{},
                              sc->down_buf, H, L, nullptr, gt);
        else
          moe_mxfp4_bf16_mma(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{}, sc->down_buf,
                             H, L, gt);
      }
      if (!dispatch.defer_reduce)
        sum_rows(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !act_bf16 &&
      moe_mxfp4_q8_passes(L, sc)) {  // as moe_gate_up
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->q8_a && sc->q8_d &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (!has_down)
      throw std::runtime_error("moe_down: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    if (sc->down16) throw std::logic_error("moe_pairs_f16: MXFP4 experts' pass kernels write float32 pairs");
    const int chunk = std::max(1, sc->chunk_rows);
    if (q8_ready && rows > chunk) throw std::runtime_error("moe_down: q8_ready requires a single staged Q8 chunk");
    const bool mxfp8 = sc->mxfp8_passes;
    if (q8_ready && mxfp8) throw std::logic_error("moe_down: int8 rows staged for a pass of MXFP8 inputs");
    if (act8 && mxfp8) check_mxfp8_chunks(rows, chunk, top_k, K);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (!act8 && sc->q8_capacity() < size_t(M) * size_t(K))
        throw std::runtime_error("moe_down: 8-bit rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      // the rows in 8 bits: as moe_gate_up (act8) or swiglu_moe_q8 (q8_ready) staged them, else staged here
      // (BankRange::staged: once for a pass's banks)
      const void* xa = act8 ? static_cast<const void*>(act8 + act8_values(r0, top_k, K)) : sc->q8_a;
      const void* xs = act8 ? static_cast<const void*>(
                                  act8 + act8_scales(rows, r0, top_k, K, mxfp8 ? sizeof(uint8_t) : sizeof(float)))
                            : sc->q8_d;
      if (!act8 && !q8_ready &&
          stage_inputs(dispatch.range.staged, mxfp8 ? MoeStaged::mxfp8 : MoeStaged::q8, rc, rows)) {
        const float* a = act + size_t(r0) * top_k * ld_act;
        if (mxfp8) stage_mxfp8(a, ld_act, K, M, *sc, L);
        else moe_stage_q8(a, ld_act, K, M, *sc, false, st);
      }
      const int bm = mxfp8 ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts) : moe_mxfp4_q8_pass_rows(M, W.n_experts, false);
      if (rc != rows || !tiles_serve(grouped, bm, rc))
        group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
      // A deferred reduction (a bank of a staged pass) reads every pair of the call's rows from down_buf: this chunk's
      // at their own place.
      float* pairs = sc->down_buf + (dispatch.defer_reduce ? size_t(r0) * top_k * H : 0);
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (mxfp8)
        moe_mxfp4_mxfp8_pass(false, true, bm, static_cast<const uint8_t*>(xa), static_cast<const uint8_t*>(xs), W, H, H,
                             K, *sc, mt, top_k, MoeAct{}, pairs, H, L, nullptr, nullptr, gt);
      else
        moe_mxfp4_q8_pass(false, true, bm, static_cast<const int8_t*>(xa), static_cast<const float*>(xs), W, H, H, K,
                          *sc, mt, top_k, MoeAct{}, pairs, H, L, nullptr, nullptr, gt);
      if (dispatch.defer_reduce) continue;
      if (sum_norm)
        sum_rows(r0, rc, ec);
      else
        launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, L, packed_pdl(L), nullptr, ec, bias);
    }
    return sum_norm;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_down: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc =
        sc && sc->tasks && sc->pairs && sc->down_buf && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const int chunk = moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass_rows, W.n_experts, top_k, size_t(top_k) * K,
                                       W.blk.q8 && ops->mmq);
    if (q8_ready && (rows > chunk || !W.blk.q8 || !sc || !sc->q8_a || !sc->q8_d || !sc->down_buf ||
                     (ops->mins && (!sc->q8_s || K % 32 != 0)) ||
                     sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K)))
      throw std::runtime_error("moe_down: q8_ready requires a single staged Q8 chunk");
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* ac = act + size_t(r0) * top_k * ld_act;
      const int* ec = eidx + size_t(r0) * top_k;
      const float* ewc = ew + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * ld_out;
      const int M = rc * top_k;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->down_buf && sc->q8_capacity() >= size_t(M) * size_t(K);
      const bool staged_q8 =
          can_q8 && !q8_ready &&
          stage_inputs(dispatch.range.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rc, rows);
      if (staged_q8) stage_q8_dependent(ac, ld_act, K, M, *sc, ops->mins, L);
      const int mma =
          can_q8 && has_sc && !ops->rounds_only
              ? moe_mma_rows(L, pass_rows, rc, M, W.n_experts, ops->mmq, *ops, K)
              : 0;
      const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rc, false, true, K);
      int mt = 0;
      bool ran_group = false;
      if ((rc > 1 || mma || (!can_q8 && first >= 0)) && has_sc) {
        const int bm = mma ? mma : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        if (rc != rows || !tiles_serve(grouped, bm, rc)) {
          group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
          ran_group = true;
        }
      }
      // A deferred reduction reads every pair of the call's rows from down_buf: this chunk's at their own place.
      MoeScratch chunk_sc;
      const MoeScratch* csc = sc;
      if (dispatch.defer_reduce && r0) {
        chunk_sc = *sc;
        chunk_sc.down_buf += size_t(r0) * top_k * H;
        if (chunk_sc.down16) chunk_sc.down16 += size_t(r0) * top_k * H;
        csc = &chunk_sc;
      }
      // (A bank of copies, range.first > 0: its weights may be what the launch right before wrote, a gather's or a
      // stage's, so none of them are read ahead of the wait.)
      const bool pdl_preload = !ran_group && (q8_ready || staged_q8) && dispatch.range.first <= 0;
      const bool wrote_buf = ops->down(ac, ld_act, W, ec, ewc, rc, top_k, H, K, oc, ld_out, accumulate, csc, mt, mma,
                                       dp4a, L, dispatch.range, bias, gt, pdl_preload);
      if (wrote_buf && !dispatch.defer_reduce)
        launch_weighted_sum(sc->down_buf, ewc, rc, top_k, H, oc, ld_out, accumulate, L, packed_pdl(L), sc->down16,
                            ec, bias);
    }
    return false;
  }
  if (W.q)
    nvfp4_down(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped, first,
               dispatch.defer_reduce, dispatch.range.staged, bias);
  else
    bf16_down(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, grouped, dispatch, bias, gt);
  return false;
}

}  // namespace

bool moe_grouped_dp4a_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                            const Launch& L) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS) return false;
  if (!W_meta.packed() && W_meta.q) {
    if (moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
    return moe_round_q8(nvfp4_q8_view(W_meta), rows, top_k, K, sc);
  }
  if (!W_meta.packed() || !W_meta.blk.q8) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.bf16) return false;
  return moe_round_q8(W_meta, rows, top_k, K, sc);
}

int moe_bank_gate_up_grouped(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                             const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact, bool fuse_act,
                             float* out, int ld_out, const MoeScratch* sc, const Launch& L, bool q8_ready,
                             bf16* act_bf16, BankRange bank, int grouped_in) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped: missing ExpertGroupTable");
  if (W_meta.N != 2 * I && (fuse_act || W_meta.N != I))
    throw std::logic_error("moe_bank_gate_up_grouped: requires packed gate|up (N == 2*I), or unfused a gateless up");
  if (bank.first > 0) throw std::logic_error("moe_bank_gate_up_grouped: bank.first must be <= 0");
  // gate|up biases by the layer's experts: the ids of a bank of all of them (a gather's copies are slots)
  if (mact.bias && bank.first >= 0)
    throw std::logic_error("moe_bank_gate_up_grouped: gate|up biases on an expert bank");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  check_bank(bank, W, rows, top_k, sc);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) throw std::runtime_error("moe_bank_gate_up_grouped: unsupported block dtype");
  if (!q8_ready && stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows))
    stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rows, fuse_act, false);
  int mt = 0, grouped = 0;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (grouped_in != bm || bank.first >= 0)
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, bank.first, opts(L).moe_group_wide, &L,
                  gt.group_experts == 1 ? gt.arrivals.due : nullptr);
    grouped = bm;
  }
  ops->gu(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, act_bf16 ? nullptr : out, ld_out, sc, mt, 0, dp4a, L,
          act_bf16, moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, nullptr, &gt, nullptr);
  return grouped;
}

// MXFP4 splits the K reduction into complete groups of eight 32-value blocks, up to one warp's work.
static bool q8out_shape(const ExpertMat& W, int K, bool gateless) {
  return W.blk.dtype != FLYX_DT_GGML_MXFP4 || (gateless && K > 0 && K % 256 == 0 && K <= 1024);
}

bool moe_dp4a_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                          const Launch& L, const ExpertMat* W_up, int act) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS || I <= 0 || (I % 32) != 0) return false;
  if (opts(L).moe_dp4a >= 0) return false;
  const bool gateless = act == FLYX_MOE_RELU2;
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  if (!W_meta.packed() && W_meta.q && moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
  if (!W.packed() || !W.blk.q8 || W.blk.mxfp8 || W.blk.bf16) return false;
  if (!q8out_shape(W, K, gateless) || !moe_round_q8(W, rows, top_k, K, sc)) return false;
  if (gateless) {
    if (W_up || W.N != I) return false;
  } else if (W_up) {
    const ExpertMat Wu = (!W_up->packed() && W_up->q) ? nvfp4_q8_view(*W_up) : *W_up;
    if (!W_up->packed() && W_up->q && moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
    if (!Wu.packed() || !Wu.blk.q8 || Wu.blk.dtype != W.blk.dtype || W.N != I || Wu.N != I ||
        Wu.n_experts != W.n_experts || !moe_round_q8(Wu, rows, top_k, K, sc))
      return false;
  } else if (W.N != 2 * I) {
    return false;
  }
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  return ops && ops->gu_q8out != nullptr;
}

int moe_bank_gate_up_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                           int I, int K, const MoeAct& mact, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                           bool q8_ready, BankRange bank, const ExpertMat* W_up, const ExpertGroupTable* gt,
                           const ExpertGroupTable* gt_up, int grouped_in) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up_q8out: invalid ExpertGroupTable");
  if (gt_up && (!gt || !gt_up->group_base || gt_up->group_experts != gt->group_experts))
    throw std::logic_error("moe_bank_gate_up_q8out: gt_up requires matching gt ExpertGroupTable");
  if (rows <= 0 || rows > FLYX_MAX_ROWS || I <= 0 || (I % 32) != 0 || !q8_out.q8_a || !q8_out.q8_d)
    throw std::logic_error("moe_bank_gate_up_q8out: invalid shape or Q8 output buffer");
  const bool gateless = mact.kind == FLYX_MOE_RELU2;
  if (!moe_act_base(mact) && !gateless)
    throw std::logic_error("moe_bank_gate_up_q8out: requires SwiGLU, SiTU, GELU or RELU2 without biases");
  if (mact.bias)
    throw std::logic_error("moe_bank_gate_up_q8out: biases unsupported");
  if (gateless ? (W_up != nullptr || W_meta.N != I)
               : (W_up ? (W_meta.N != I || W_up->N != I) : W_meta.N != 2 * I))
    throw std::logic_error("moe_bank_gate_up_q8out: weight columns do not match activation");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  ExpertMat Wu_view;
  const ExpertMat* Wu = nullptr;
  if (W_up) {
    Wu_view = (!W_up->packed() && W_up->q) ? nvfp4_q8_view(*W_up) : *W_up;
    Wu = &Wu_view;
  }
  check_bank(bank, W, rows, top_k, sc);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops || !ops->gu_q8out) throw std::runtime_error("moe_bank_gate_up_q8out: unsupported block dtype");
  if (!q8out_shape(W, K, gateless)) throw std::logic_error("moe_bank_gate_up_q8out: invalid MXFP4 shape");
  if (!q8_ready && stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows))
    stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  int mt = 0, grouped = 0;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (grouped_in != bm || bank.first >= 0)
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, bank.first, opts(L).moe_group_wide, &L,
                  gt && gt->group_experts == 1 ? gt->arrivals.due : nullptr);
    grouped = bm;
  }
  ops->gu_q8out(x, ldx, W, eidx, rows, top_k, I, K, mact, q8_out, sc, mt, L,
                moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, Wu, gt, gt_up);
  return grouped;
}

bool moe_mmq_fast_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                              const Launch& L, int act) {
  if (act != FLYX_MOE_RELU2 || rows <= 0 || I <= 0 || (I % 32) != 0 || K <= 0 || (K % 64) != 0) return false;
  if (!opts(L).moe_q8_fast || !W_meta.packed() || !W_meta.blk.q8 || W_meta.N != I) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8 || W_meta.blk.bf16) return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  if (!moe_prompt_mmq(L, pass_rows, true)) return false;
  if (!sc || !sc->q8_a || !sc->q8_d || !sc->tasks || !sc->n_tasks || !sc->pairs ||
      W_meta.n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  if (!ops || !ops->mmq || !ops->gu_mmq_q8out) return false;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, W_meta.n_experts, top_k, size_t(K), true);
  return rows <= chunk && sc->q8_capacity() >= size_t(rows) * size_t(K);
}

int moe_bank_gate_up_mmq_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                               int I, int K, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                               const ExpertGroupTable* gt, int grouped_in, float relu2_limit) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up_mmq_q8out: invalid ExpertGroupTable");
  if (!q8_out.q8_a || !q8_out.q8_d || !moe_mmq_fast_q8out_takes(W_meta, rows, top_k, I, K, sc, L, FLYX_MOE_RELU2))
    throw std::logic_error("moe_bank_gate_up_mmq_q8out: unsupported shape, dtype, or scratch");
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  const int bm = kMoeMmqRows;
  const int mt = max_work_tiles(M, W_meta.n_experts, bm);
  if (!tiles_serve(grouped_in, bm, rows))
    group_tasks(eidx, M, W_meta.n_experts, bm, sc, L.st, -1, opts(L).moe_group_wide, &L);
  ops->gu_mmq_q8out(W_meta, I, K, top_k, q8_out, sc, mt, L, gt, relu2_limit);
  return bm;
}

void moe_bank_down_grouped(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                           const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out, int ld_out,
                           bool accumulate, const MoeScratch* sc, const Launch& L, const bf16* act_bf16, int grouped,
                           BankDispatch dispatch, bool q8_ready, const float* bias) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped: missing ExpertGroupTable");
  if (bias && (dispatch.range.first >= 0 || dispatch.defer_reduce))
    throw std::logic_error("moe_bank_down_grouped: down biases on an expert bank or a deferred reduction");
  if (dispatch.range.first > 0) throw std::logic_error("moe_bank_down_grouped: bank.first must be <= 0");
  if (act_bf16) throw std::logic_error("moe_bank_down_grouped: bf16 activations unsupported on dp4a path");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  check_bank(dispatch.range, W, rows, top_k, sc);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) throw std::runtime_error("moe_bank_down_grouped: unsupported block dtype");
  const int M = rows * top_k;
  const bool staged_q8 =
      !q8_ready && stage_inputs(dispatch.range.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows);
  if (staged_q8) stage_q8_dependent(act, ld_act, K, M, *sc, ops->mins, L);
  const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rows, false, true, K);
  int mt = 0;
  bool ran_group = false;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (!tiles_serve(grouped, bm, rows)) {
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, dispatch.range.first, opts(L).moe_group_wide, &L);
      ran_group = true;
    }
  }
  const bool pdl_preload = !ran_group && (q8_ready || staged_q8);
  const bool wrote_buf =
      ops->down(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, mt, 0, dp4a, L,
                dispatch.range, bias, &gt, pdl_preload);
  if (wrote_buf && !dispatch.defer_reduce)
    launch_weighted_sum(sc->down_buf, ew, rows, top_k, H, out, ld_out, accumulate, L, packed_pdl(L), nullptr, eidx,
                        bias);
}

bool moe_grouped_blocks_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                              const Launch& L, bool mxfp4) {
  if (rows <= 0 || !W_meta.packed() || !W_meta.blk.q8) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8 || W_meta.blk.bf16 || (W_meta.blk.dtype == FLYX_DT_GGML_MXFP4 && !mxfp4))
    return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  if (!ops || !sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->down_buf) return false;
  if (W_meta.n_experts > sc->max_experts || top_k > sc->max_top_k) return false;
  (void)K;
  (void)L;
  return true;
}

bool moe_wide_round_takes(const ExpertMat& w, int rows, int top_k, const MoeScratch* sc, const Launch& L) {
  if (!L.round_rows || rows <= FLYX_MAX_ROWS) return false;
  const bool q8 = w.packed() ? w.blk.q8 && !w.blk.mxfp8 && !w.blk.bf16
                             : w.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8;
  return q8 && sc && sc->tasks && sc->pairs && sc->q8_a && sc->down_buf && w.n_experts <= sc->max_experts &&
         top_k <= sc->max_top_k;
}

bool moe_grouped_mxfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L) {
  if (rows <= 0 || !W_meta.packed() || W_meta.blk.dtype != FLYX_DT_GGML_MXFP4) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8) return false;
  if (!sc || !sc->tasks || !sc->pairs || !sc->down_buf || W_meta.n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  if (W_meta.blk.bf16) return sc->bf16_a != nullptr;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;
  return pass && W_meta.blk.q8 && moe_mxfp4_q8_passes(L, sc) && sc->q8_a && sc->q8_d && !sc->down16 &&
         (K % 32 == 0);
}

bool moe_separate_mmq_takes(const ExpertMat& gate, const ExpertMat& up, int rows, int top_k, int K,
                            const MoeScratch* sc, const Launch& L) {
  if (rows <= 0 || !gate.packed() || !up.packed() || !gate.blk.q8 || !up.blk.q8) return false;
  if (gate.blk.dtype != up.blk.dtype || gate.blk.dtype == FLYX_DT_GGML_MXFP4) return false;
  if (gate.blk.mxfp8 || gate.blk.mxfp8_q8 || gate.blk.bf16 || up.blk.mxfp8 || up.blk.mxfp8_q8 || up.blk.bf16)
    return false;
  if (gate.N != up.N || gate.n_experts != up.n_experts) return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(gate.blk.dtype);
  if (!ops || !ops->mmq || ops->rounds_only) return false;
  if (!sc || !sc->tasks || !sc->pairs || !sc->q8_a || gate.n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, gate.n_experts, top_k, size_t(K), true);
  const int rc = std::min(chunk, rows);
  if (sc->q8_capacity() < size_t(rc) * size_t(K)) return false;
  return moe_mma_rows(L, pass_rows, rc, rc * top_k, gate.n_experts, true, *ops, K) == kMoeMmqRows;
}

void moe_bank_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, BankDispatch dispatch, const float* bias,
                   bool q8_ready, const ExpertGroupTable* gt, const uint8_t* act8) {
  moe_down_rows(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped,
                dispatch, bias, act8, {}, q8_ready, gt);
}

int moe_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                bool q8_ready, bf16* act_bf16, uint8_t* act8, const ExpertMat* W_up) {
  return moe_bank_gate_up(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, q8_ready, act_bf16,
                          {}, act8, W_up);
}

void moe_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
              int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
              const bf16* act_bf16, int grouped, const float* bias, const uint8_t* act8, NextNorm then,
              bool q8_ready) {
  if (!moe_down_rows(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped,
                     {}, bias, act8, then, q8_ready) &&
      then.w)
    rmsnorm_split(out, ld_out, then.w, then.offset, then.eps, rows, H, L, true);
}

}  // namespace flyx::cuda
