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

const MoeBlockOps& block_ops(const ExpertMat& W, const char* what) {
  blocks_init();
  if (const MoeBlockOps* ops = moe_block_ops(W.blk.dtype)) return *ops;
  throw std::runtime_error(std::string(what) + ": unsupported GGML block dtype " + std::to_string(W.blk.dtype));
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

int moe_mma_rows(const Launch& L, int pass, int rc, int M, int n_experts, const MoeBlockOps& ops, int K) {
  if (moe_prompt_mmq(L, pass, ops.mmq)) return kMoeMmqRows;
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
  return rows > 0 && rows <= FLYX_MAX_ROWS && top_k > 0 && tiles_fit(sc, W, top_k) && rows <= sc->chunk_rows;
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

int moe_down_tile_half(const KernelOptions& o, int dtype, int rows, int K, int cfg) {
  const bool forced = o.moe_dp4a >= 0 && moe_dp4a_compiled(dtype, o.moe_dp4a, false, rows, true);
  const int c = moe_down_resolve_half(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount),
                                      tables::rules_sku(o.tuning, tables::kFamilyMoeDown), dtype, rows, K,
                                      o.moe_down_half, forced, cfg);
  return c && moe_down_half_compiled(dtype, c, rows) ? c : 0;
}

void hybrid_finish(HybridFinish a, bool fuse_act, int pairs, cudaStream_t st) {
  // (an up of another format than its gate's: its raw rows are a call of their own)
  if (fuse_act && (!moe_act_base(a.act) || (a.up.n_experts && hybrid_dtype(a.up) != hybrid_dtype(a.w))))
    throw std::logic_error("hybrid_finish: experts whose activation goes in another launch than their sums");
  if (a.w.bf16_rows()) return hybrid_finish_bf16(a, fuse_act, pairs, st);
  a.w = nvfp4_q8_view(a.w), a.up = nvfp4_q8_view(a.up);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(a.w.blk.dtype);
  if (!ops || !ops->hybrid_finish) throw std::logic_error("hybrid_finish: a block type the CPU does not compute");
  if (pairs > 0) ops->hybrid_finish(a, fuse_act, pairs, st);
}

void hybrid_finish_down(HybridFinish a, int pairs, cudaStream_t st) {
  if (a.w.bf16_rows()) return hybrid_finish_bf16(a, false, pairs, st);
  a.w = nvfp4_q8_view(a.w);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(a.w.blk.dtype);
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

ExpertMat with_table(ExpertMat w, const ExpertGroupTable& table) {
  w.table = table;
  return w;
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
  v.table = W.table;
  return v;
}

bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() && W.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8)
    return moe_round_q8(nvfp4_q8_view(W), rows, top_k, K, sc);
  return moe_round_q8(W, rows, top_k, K, sc);
}

int moe_nvfp4_rounds_kind(const Launch& L, int rows) {
  return prompt_pass(L, rows) ? kNvfp4RoundsMma : opts(L).moe_nvfp4_rounds;
}

bool moe_situ_exact(const Launch& L, int rows, const ExpertMat& W) {
  const bool takes = W.packed() ? W.blk.q8 : W.q ? moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8 : W.bf16_rows();
  return takes && opts(L).moe_situ == kSituExact && !prompt_pass(L, rows);
}

bool moe_round_q8_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() || !W.blk.q8 || rows <= 0 || top_k <= 0 || K <= 0 || K % 32 != 0 || !sc || !sc->q8_a || !sc->q8_d ||
      !sc->down_buf)
    return false;
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) return false;
  if (ops->mins && (!sc->q8_s || K % 128 != 0)) return false;
  if (sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K)) return false;
  const int pass = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(tiles_fit(sc, W, top_k) ? sc : nullptr, L, rows, pass, W.n_experts, top_k,
                                     size_t(top_k) * K, W.blk.q8 && ops->mmq);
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

// blocks_gate_up and blocks_down, ahead of which no other path takes W in a pass (NVFP4's 8-bit view, MXFP8 or bf16)
// but the MXFP4 pass kernels of 8-bit experts, whose sums are the same bits at every tile shape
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

namespace {

// ---- MXFP4 experts on kernels of their own (moe_mxfp4_*.cu) ---------------------------------
// The inputs those take: MXFP8 rows (every call's, or prefill passes' alone: sm_120a's block-scaled tensor cores), bf16
// ones, or 8-bit ones in a prefill pass of a scratch of mxfp4_passes (option moe_mmq), which mxfp8_passes turns into
// MXFP8.  none: the block kernels every other GGML type takes.
enum class Mxfp4In { none, mxfp8, bf16, q8 };

Mxfp4In mxfp4_inputs(const ExpertMat& W, int rows, const MoeScratch* sc, const Launch& L) {
  const bool pass = prompt_pass(L, rows);
  if (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass)) return Mxfp4In::mxfp8;
  if (W.blk.bf16) return Mxfp4In::bf16;
  if (!pass || W.blk.dtype != FLYX_DT_GGML_MXFP4 || !W.blk.q8 || !moe_mxfp4_q8_passes(L, sc)) return Mxfp4In::none;
  return sc->mxfp8_passes ? Mxfp4In::mxfp8 : Mxfp4In::q8;
}

void mxfp4_check(Mxfp4In in, const ExpertMat& W, int top_k, const MoeScratch* sc) {
  if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !tiles_fit(sc, W, top_k) ||
      (in == Mxfp4In::bf16 ? !sc->bf16_a : !sc->q8_a || !sc->q8_d))
    throw std::logic_error("moe_gate_up, moe_down: bf16, MXFP8 or a pass's 8-bit inputs on MXFP4 experts with the "
                             "MoE scratch alone");
}

// A prefill pass takes the pass kernels (one sum an output in K's order, any tile), its tasks by the rows an expert
// has; a round the K-split ones.
MoeTaskPlan mxfp4_plan(Mxfp4In in, bool pass, bool f32_gate_up, int M, int E, int rows, const Launch& L) {
  if (pass && in == Mxfp4In::bf16) return moe_mxfp4_bf16_pass_plan(opts(L).tuning, M, E, rows);
  const int bm = !pass                  ? moe_mxfp4_bm(M, E)
                 : in == Mxfp4In::mxfp8 ? moe_mxfp4_mxfp8_pass_rows(M, E)
                                        : moe_mxfp4_q8_pass_rows(M, E, f32_gate_up);
  return moe_task_plan(bm, max_work_tiles(M, E, bm));
}

void mxfp4_stage(Mxfp4In in, const float* x, int ldx, int K, int rows, MoeStaged* staged, const MoeScratch& sc,
                 const Launch& L) {
  if ((in == Mxfp4In::bf16 ? sc.stage_elems : sc.q8_capacity()) < size_t(rows) * size_t(K))
    throw std::logic_error("moe_gate_up, moe_down: MXFP4 experts' input rows past the scratch");
  switch (in) {
    case Mxfp4In::bf16:
      if (stage_inputs(staged, MoeStaged::bf16_pairs)) moe_mxfp4_bf16_stage(x, ldx, K, rows, sc.bf16_a, L);
      break;
    case Mxfp4In::mxfp8:
      if (stage_inputs(staged, MoeStaged::mxfp8)) stage_mxfp8(x, ldx, K, rows, sc, L);
      break;
    default:
      if (stage_inputs(staged, MoeStaged::q8)) moe_stage_q8(x, ldx, K, rows, sc, false, L.st);
  }
}

// Rows staged in 8 bits: K values each, then their scales (MXFP8's a byte each, else float32).
struct Mxfp4Rows {
  uint8_t *values, *scales;
};
Mxfp4Rows mxfp4_rows(const MoeQ8Out& q8, size_t row, int K, Mxfp4In in) {
  const size_t scale_bytes = in == Mxfp4In::mxfp8 ? sizeof(uint8_t) : sizeof(float);
  return {reinterpret_cast<uint8_t*>(q8.q8_a) + row * K,
          reinterpret_cast<uint8_t*>(q8.q8_d) + row * (K / 32) * scale_bytes};
}
// Activations in MXFP8 written and read a part at a time: each part's scales from a 4-byte word, as the down pass reads
// them.
void mxfp4_check_parts(Mxfp4In in, int rows, int chunk, int top_k, int K) {
  if (in == Mxfp4In::mxfp8 && rows > chunk && size_t(chunk) * size_t(top_k) * size_t(K / 32) % 4)
    throw std::logic_error("moe_gate_up, moe_down: MXFP8 inputs staged for the down GEMM in chunks whose scales "
                             "start off 4-byte words");
}

struct Mxfp4Gemm {
  Mxfp4In in;
  bool pass, fuse_act, is_down;
  Mxfp4Rows x;  // bf16 rows: values alone
  const ExpertMat& W;
  int N_work, I_or_H, K, top_k;
  MoeAct act;
  float* out;
  int ld_out;
  bf16* out16 = nullptr;
  Mxfp4Rows out8{};
};

// A launch a class of the plan's tasks.
void mxfp4_gemm(const Mxfp4Gemm& g, const MoeTaskPlan& plan, const MoeScratch& all, const Launch& L) {
  for (int k = 0; k < plan.n; ++k) {
    const MoeScratch sc = class_view(all, plan, k);
    const int tok = plan.tok[k], cap = plan.cap[k];
    if (g.in == Mxfp4In::bf16) {
      const auto* x = reinterpret_cast<const bf16*>(g.x.values);
      if (g.pass)
        moe_mxfp4_bf16_pass(g.fuse_act, g.is_down, tok, x, g.W, g.N_work, g.I_or_H, g.K, sc, cap, g.top_k, g.act, g.out,
                            g.ld_out, L, g.out16);
      else
        moe_mxfp4_bf16_mma(g.fuse_act, g.is_down, tok, x, g.W, g.N_work, g.I_or_H, g.K, sc, cap, g.top_k, g.act, g.out,
                           g.ld_out, L);
    } else if (g.in == Mxfp4In::q8) {
      moe_mxfp4_q8_pass(g.fuse_act, g.is_down, tok, reinterpret_cast<const int8_t*>(g.x.values),
                        reinterpret_cast<const float*>(g.x.scales), g.W, g.N_work, g.I_or_H, g.K, sc, cap, g.top_k,
                        g.act, g.out, g.ld_out, L, reinterpret_cast<int8_t*>(g.out8.values),
                        reinterpret_cast<float*>(g.out8.scales));
    } else if (g.pass) {
      moe_mxfp4_mxfp8_pass(g.fuse_act, g.is_down, tok, g.x.values, g.x.scales, g.W, g.N_work, g.I_or_H, g.K, sc, cap,
                           g.top_k, g.act, g.out, g.ld_out, L, g.out8.values, g.out8.scales);
    } else {
      moe_mxfp4_mxfp8_mma(g.fuse_act, g.is_down, tok, g.x.values, g.x.scales, g.W, g.N_work, g.I_or_H, g.K, sc, cap,
                          g.top_k, g.act, g.out, g.ld_out, L);
    }
  }
}

// The scratch's staged rows.
Mxfp4Rows mxfp4_staged(Mxfp4In in, const MoeScratch& sc) {
  if (in == Mxfp4In::bf16) return {reinterpret_cast<uint8_t*>(sc.bf16_a), nullptr};
  return {reinterpret_cast<uint8_t*>(sc.q8_a), reinterpret_cast<uint8_t*>(sc.q8_d)};
}

int mxfp4_gate_up(const MoeGateUp& p, Mxfp4In in, const MoeScratch* sc, const Launch& L) {
  mxfp4_check(in, p.W, p.top_k, sc);
  const bool pass = prompt_pass(L, p.rows);
  if (p.W_up.n_experts || (p.out16 && !(pass && in == Mxfp4In::bf16)) || (p.out_q8 && !(pass && in != Mxfp4In::bf16)) ||
      (p.q8_ready && in != Mxfp4In::q8))
    throw std::logic_error("moe_gate_up: an input or output the MXFP4 experts' kernels do not take");
  const int chunk = std::max(1, sc->chunk_rows);
  if (p.out_q8) mxfp4_check_parts(in, p.rows, chunk, p.top_k, p.I);
  return each_part(p, chunk, [&](const MoeGateUp& c, int r0) {
    if (!c.q8_ready) mxfp4_stage(in, c.x, c.ldx, c.K, c.rows, c.staged, *sc, L);
    const MoeTaskPlan plan = mxfp4_plan(in, pass, !p.out_q8, c.rows * c.top_k, c.W.n_experts, c.rows, L);
    group_rows(c, plan, *sc, L);
    Mxfp4Gemm g{in,  pass, c.fuse_act, false, mxfp4_staged(in, *sc), c.W,      c.fuse_act ? c.I : c.W.N,
                c.I, c.K,  c.top_k,    c.act, c.out,                 c.ld_out, c.out16};
    if (p.out_q8) g.out8 = mxfp4_rows(p.out_q8, size_t(r0) * c.top_k, c.I, in);
    mxfp4_gemm(g, plan, *sc, L);
    return moe_task_plan_code(plan);
  });
}

// True: the next block's norm went with the weighted sum.
bool mxfp4_down(const MoeDown& p, Mxfp4In in, const MoeScratch* sc, const Launch& L) {
  mxfp4_check(in, p.W, p.top_k, sc);
  if (sc->down16) throw std::logic_error("moe_pairs_f16: MXFP4 experts' own kernels write float32 pairs");
  const bool pass = prompt_pass(L, p.rows);
  const int chunk = std::max(1, sc->chunk_rows);
  if ((p.act16 && !(pass && in == Mxfp4In::bf16)) || (p.act_q8 && !(pass && in != Mxfp4In::bf16)) ||
      (p.q8_ready && (in != Mxfp4In::q8 || p.rows > chunk)))
    throw std::logic_error("moe_down: activations staged in a form the MXFP4 experts' kernels do not read");
  if (p.act_q8) mxfp4_check_parts(in, p.rows, chunk, p.top_k, p.K);
  // rows up to moe_weighted_sum_norm's widest (k_rmsnorm's register cache, kNormCache * 512 = 8192), any top_k
  const bool sum_norm = p.then.w && p.rows > FLYX_MAX_ROWS && p.H % 32 == 0 && p.H <= kNormCache * 512 &&
                        p.ld_out % 4 == 0 && reinterpret_cast<uintptr_t>(p.out) % 16 == 0 &&
                        reinterpret_cast<uintptr_t>(p.bias) % 16 == 0;
  each_part(p, chunk, [&](const MoeDown& c, int r0) {
    const int M = c.rows * c.top_k;
    Mxfp4Rows x = mxfp4_staged(in, *sc);
    if (c.act16) x.values = reinterpret_cast<uint8_t*>(const_cast<bf16*>(c.act16));
    else if (p.act_q8) x = mxfp4_rows(p.act_q8, size_t(r0) * c.top_k, c.K, in);
    else if (!c.q8_ready) mxfp4_stage(in, c.act, c.ld_act, c.K, M, c.staged, *sc, L);
    const MoeTaskPlan plan = mxfp4_plan(in, pass, false, M, c.W.n_experts, c.rows, L);
    group_rows(c, plan, *sc, L);
    const MoeScratch part = part_scratch(p, *sc, r0);
    mxfp4_gemm({in, pass, false, true, x, c.W, c.H, c.H, c.K, c.top_k, MoeAct{}, part.down_buf, c.H}, plan, *sc, L);
    if (p.defer_reduce) return 0;
    if (sum_norm)
      moe_weighted_sum_norm(part.down_buf, c.ew, c.top_k, c.H, c.out, c.ld_out, c.accumulate, c.eidx, c.bias, p.then,
                            c.rows, r0, p.rows, L);
    else
      sum_pairs(c, part, L, packed_pdl(L));
    return 0;
  });
  return sum_norm;
}

// ---- GGML blocks (moe_blocks_*.cu) ----------------------------------------------------------
int blocks_gate_up(const MoeGateUp& p, const MoeScratch* sc, const Launch& L) {
  const MoeBlockOps& ops = block_ops(p.W, "moe_gate_up");
  const ExpertMat& W = p.W;
  const int pass_rows = L.pass_rows ? L.pass_rows : p.rows;
  const bool separate = p.W_up.n_experts > 0, tiles = tiles_fit(sc, W, p.top_k);
  if (p.fuse_act && !p.out_q8 && !separate && W.N != 2 * p.I)
    throw std::logic_error("moe_gate_up: a gateless expert's activation fused in the GEMM of blocks that writes it in "
                           "8 bits alone");
  const int chunk = moe_packed_chunk(tiles ? sc : nullptr, L, p.rows, pass_rows, W.n_experts, p.top_k, size_t(p.K),
                                     W.blk.q8 && ops.mmq);
  if (p.out_q8) {
    const bool prompt = moe_prompt_mmq(L, pass_rows, ops.mmq);
    if (!sc || p.rows > (prompt ? chunk : FLYX_MAX_ROWS) || !(prompt ? ops.gu_mmq_q8out : ops.gu_q8out))
      throw std::logic_error("moe_gate_up: 8-bit activations asked of a kernel that does not write them");
  }
  // moe_situ=exact's sequence applies to what the betas say (moe_act_base): the others have no exact form.
  const bool exact = moe_situ_exact(L, p.rows, W) && moe_act_base(p.act);
  return each_part(p, chunk, [&](const MoeGateUp& c, int) {
    const bool q8 = W.blk.q8 && sc && sc->q8_a && sc->q8_capacity() >= size_t(c.rows) * size_t(c.K);
    if (q8 && !c.q8_ready && stage_inputs(c.staged, ops.mins ? MoeStaged::q8_mins : MoeStaged::q8))
      stage_q8_dependent(c.x, c.ldx, c.K, c.rows, *sc, ops.mins, L);
    MoeBlockRun run;
    run.exact_situ = exact;
    run.dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, c.rows, c.fuse_act);
    if (q8 && tiles && !ops.rounds_only)
      run.mma = moe_mma_rows(L, pass_rows, c.rows, c.rows * c.top_k, W.n_experts, ops, c.K);
    // (the prompt kernel and the dp4a one read a gate and an up of two matrices, the 16-row tensor-core ones do not)
    if (separate && run.mma != kMoeMmqRows) run.mma = 0;
    int bm = 0;
    if (tiles && (c.rows > 1 || run.mma || (!q8 && c.bank.first >= 0))) {
      bm = run.mma ? run.mma : 4;
      const MoeTaskPlan plan = tasks_of(c, bm);
      group_rows(c, plan, *sc, L, W.in_groups() || c.out_q8);
      run.max_tiles = plan.cap[0];
    }
    (!c.out_q8 ? ops.gu : run.mma == kMoeMmqRows ? ops.gu_mmq_q8out : ops.gu_q8out)(c, sc, run, L);
    return bm;
  });
}

void blocks_down(const MoeDown& p, const MoeScratch* sc, const Launch& L) {
  const MoeBlockOps& ops = block_ops(p.W, "moe_down");
  const ExpertMat& W = p.W;
  const int pass_rows = L.pass_rows ? L.pass_rows : p.rows;
  const bool tiles = tiles_fit(sc, W, p.top_k) && sc->down_buf;
  const size_t inputs = size_t(p.top_k) * size_t(p.K);  // a row's
  const int chunk = moe_packed_chunk(tiles ? sc : nullptr, L, p.rows, pass_rows, W.n_experts, p.top_k, inputs,
                                     W.blk.q8 && ops.mmq);
  if (p.q8_ready && (p.rows > chunk || !W.blk.q8 || !sc || !sc->q8_a || !sc->q8_d || !sc->down_buf ||
                     (ops.mins && (!sc->q8_s || p.K % 32 != 0)) || sc->q8_capacity() < size_t(p.rows) * inputs))
    throw std::logic_error("moe_down: q8_ready requires a single staged Q8 chunk");
  each_part(p, chunk, [&](const MoeDown& c, int r0) {
    const int M = c.rows * c.top_k;
    const bool q8 = W.blk.q8 && sc && sc->q8_a && sc->down_buf && sc->q8_capacity() >= size_t(c.rows) * inputs;
    const bool staged =
        q8 && !c.q8_ready && stage_inputs(c.staged, ops.mins ? MoeStaged::q8_mins : MoeStaged::q8);
    if (staged) stage_q8_dependent(c.act, c.ld_act, c.K, M, *sc, ops.mins, L);
    MoeBlockRun run;
    run.dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, c.rows, false, true, c.K);
    if (q8 && tiles && !ops.rounds_only)
      run.mma = moe_mma_rows(L, pass_rows, c.rows, M, W.n_experts, ops, c.K);
    bool grouped = false;
    if (tiles && (c.rows > 1 || run.mma || (!q8 && c.bank.first >= 0))) {
      const MoeTaskPlan plan = tasks_of(c, run.mma ? run.mma : 4);
      grouped = group_rows(c, plan, *sc, L, W.in_groups());
      run.max_tiles = plan.cap[0];
    }
    // (A bank of copies, first > 0: its weights may be what the launch right before wrote, a gather's or a stage's, so
    // none of them are read ahead of the wait.)
    run.preload = !grouped && (c.q8_ready || staged) && c.bank.first <= 0;
    const MoeScratch part = sc ? part_scratch(p, *sc, r0) : MoeScratch{};
    if (ops.down(c, sc ? &part : nullptr, run, L) && !p.defer_reduce) sum_pairs(c, part, L, packed_pdl(L));
    return 0;
  });
}

// ---- The calls' terms ------------------------------------------------------------------------
// A bank's calls group tiles of up to a whole pass (or a single row's direct dp4a pass with the bank's bounds; the
// pairs and tasks hold group_rows rows; a deferred reduction's down_buf all of them).  The direct kernels of every
// expert index the complete table.
void check_bank(BankRange bank, const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  if (bank.first < 0 && bank.count == 0) return;
  if (bank.first < 0 || bank.count != W.n_experts || !tiles_fit(sc, W, top_k) ||
      rows > std::max(sc->chunk_rows, sc->group_rows))
    throw std::logic_error("MoE bank requires grouped projection scratch for the entire tile");
}

void check_gate_up(const MoeGateUp& p, const MoeScratch* sc) {
  check_bank(p.bank, p.W, p.rows, p.top_k, sc);
  if (p.act.bias && p.bank.first >= 0) throw std::logic_error("moe_gate_up: gate|up biases on an expert bank");
  if (p.q8_ready && !moe_round_q8(p.W, p.rows, p.top_k, p.K, sc))
    throw std::logic_error("moe_gate_up: pre-staged input requires a staged Q8 round");
  if ((p.out16 || p.out_q8) && (!p.fuse_act || (p.out16 && p.out_q8) || (p.out_q8 && p.I % 32)))
    throw std::logic_error("moe_gate_up: activations for the down GEMM from a GEMM that does not compute them");
  if (p.out16 && p.W.packed() && (p.ld_out != p.I || !(p.W.blk.bf16 || moe_round_q8(p.W, p.rows, p.top_k, p.K, sc))))
    throw std::logic_error("moe_gate_up: bf16 activations of packed experts side by side, in a staged Q8 round or a "
                             "pass on MXFP4 bf16 experts");
  const ExpertMat& up = p.W_up;
  if (up.n_experts && (!p.fuse_act || p.W.N != p.I || up.N != p.I || up.n_experts != p.W.n_experts ||
                       up.in_groups() != p.W.in_groups() || up.packed() != p.W.packed() ||
                       (up.packed() && (up.blk.dtype != p.W.blk.dtype || !up.blk.q8 || !p.W.blk.q8))))
    throw std::logic_error("moe_gate_up: a separate up fused with the gate in one format, of N == I rows each");
}

void check_down(const MoeDown& p, const MoeScratch* sc) {
  check_bank(p.bank, p.W, p.rows, p.top_k, sc);
  const bool bank = p.defer_reduce || p.bank.first >= 0;
  if (bank && (!sc || !sc->down_buf)) throw std::logic_error("MoE bank needs reduction slots");
  if (bank && (p.bias || p.then.w || p.shared))
    throw std::logic_error("moe_down: down biases, a norm or a shared expert with the sum of a bank's pairs");
  if (p.act16 && p.ld_act != p.K) throw std::logic_error("moe_down: bf16 activations side by side");
  if (p.act16 && p.W.packed() && !p.W.blk.bf16)
    throw std::logic_error("moe_down: pre-staged BF16 input on experts that take 8-bit inputs");
  if (p.shared && (p.W.packed() || !p.W.q))
    throw std::logic_error("moe_down: a shared expert's product with the sum of NVFP4 experts' pairs alone");
}

}  // namespace

int moe_gate_up(const MoeGateUp& call, const MoeScratch* sc, const Launch& L) {
  if (call.rows <= 0) return 0;
  MoeGateUp p = call;
  if (!p.W.packed() && p.W.q && moe_nvfp4_rounds_kind(L, p.rows) == kNvfp4RoundsQ8) {
    p.W = nvfp4_q8_view(p.W);
    p.W_up = nvfp4_q8_view(p.W_up);
  }
  if (p.out16 || p.out_q8) p.out = nullptr;
  check_gate_up(p, sc);
  if (!p.W.packed()) return p.W.q ? nvfp4_gate_up(p, sc, L) : bf16_gate_up(p, sc, L);
  const Mxfp4In in = mxfp4_inputs(p.W, p.rows, sc, L);
  return in == Mxfp4In::none ? blocks_gate_up(p, sc, L) : mxfp4_gate_up(p, in, sc, L);
}

bool moe_down(const MoeDown& call, const MoeScratch* sc, const Launch& L) {
  if (call.rows <= 0) return false;
  MoeDown p = call;
  if (!p.W.packed() && p.W.q && !p.act16 && moe_nvfp4_rounds_kind(L, p.rows) == kNvfp4RoundsQ8)
    p.W = nvfp4_q8_view(p.W);
  check_down(p, sc);
  bool kept = false, normed = false;
  if (!p.W.packed() && p.W.q) {
    kept = nvfp4_down(p, sc, L);
  } else if (!p.W.packed()) {
    bf16_down(p, sc, L);
  } else if (const Mxfp4In in = mxfp4_inputs(p.W, p.rows, sc, L); in != Mxfp4In::none) {
    normed = mxfp4_down(p, in, sc, L);
  } else {
    MoeScratch staged;  // its 8-bit rows those the gate|up GEMM wrote
    if (p.act_q8 && sc) {
      staged = moe_down_scratch(*sc, p.act_q8, p.rows * p.top_k, p.K);
      sc = &staged;
      p.q8_ready = true;
    }
    blocks_down(p, sc, L);
  }
  if (p.then.w && !normed) rmsnorm_split(p.out, p.ld_out, p.then.w, p.then.offset, p.then.eps, p.rows, p.H, L, true);
  return kept;
}

bool moe_grouped_dp4a_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                            const Launch& L) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS || prompt_pass(L, rows)) return false;
  if (!W_meta.packed() && W_meta.q) {
    if (moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
    return moe_round_q8(nvfp4_q8_view(W_meta), rows, top_k, K, sc);
  }
  if (!W_meta.packed() || !W_meta.blk.q8) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.bf16) return false;
  return moe_round_q8(W_meta, rows, top_k, K, sc);
}

// MXFP4 splits the K reduction into complete groups of eight 32-value blocks, up to one warp's work.
static bool q8out_shape(const ExpertMat& W, int K, bool gateless) {
  return W.blk.dtype != FLYX_DT_GGML_MXFP4 || (gateless && K > 0 && K % 256 == 0 && K <= 1024);
}

bool moe_dp4a_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                          const Launch& L, const ExpertMat* W_up, int act) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS || prompt_pass(L, rows) || I <= 0 || (I % 32) != 0) return false;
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

bool moe_mmq_fast_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                              const Launch& L, int act) {
  if (act != FLYX_MOE_RELU2 || rows <= 0 || I <= 0 || (I % 32) != 0 || K <= 0 || (K % 64) != 0) return false;
  if (!opts(L).moe_q8_fast || !W_meta.packed() || !W_meta.blk.q8 || W_meta.N != I) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8 || W_meta.blk.bf16) return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  if (!moe_prompt_mmq(L, pass_rows, true)) return false;
  if (!tiles_fit(sc, W_meta, top_k) || !sc->q8_a || !sc->q8_d) return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  if (!ops || !ops->mmq || !ops->gu_mmq_q8out) return false;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, W_meta.n_experts, top_k, size_t(K), true);
  return rows <= chunk && sc->q8_capacity() >= size_t(rows) * size_t(K);
}

bool moe_grouped_blocks_takes(const ExpertMat& W_meta, int rows, int top_k, const MoeScratch* sc, bool mxfp4) {
  const BlockMat& b = W_meta.blk;
  if (rows <= 0 || !W_meta.packed() || !b.q8 || b.mxfp8 || b.mxfp8_q8 || b.bf16) return false;
  if (b.dtype == FLYX_DT_GGML_MXFP4 && !mxfp4) return false;
  blocks_init();
  return moe_block_ops(b.dtype) && tiles_fit(sc, W_meta, top_k) && sc->q8_a && sc->down_buf;
}

bool moe_wide_round_takes(const ExpertMat& w, int rows, int top_k, const MoeScratch* sc, const Launch& L) {
  if (!L.round_rows || rows <= FLYX_MAX_ROWS) return false;
  const bool q8 = w.packed() ? w.blk.q8 && !w.blk.mxfp8 && !w.blk.bf16
                             : w.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8;
  return q8 && tiles_fit(sc, w, top_k) && sc->q8_a && sc->down_buf;
}

bool moe_grouped_mxfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L) {
  if (rows <= 0 || !W_meta.packed() || W_meta.blk.dtype != FLYX_DT_GGML_MXFP4) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8) return false;
  if (!tiles_fit(sc, W_meta, top_k) || !sc->down_buf) return false;
  if (W_meta.blk.bf16) return sc->bf16_a != nullptr;
  return prompt_pass(L, rows) && W_meta.blk.q8 && moe_mxfp4_q8_passes(L, sc) && sc->q8_a && sc->q8_d && !sc->down16 &&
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
  if (!tiles_fit(sc, gate, top_k) || !sc->q8_a) return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, gate.n_experts, top_k, size_t(K), true);
  const int rc = std::min(chunk, rows);
  if (sc->q8_capacity() < size_t(rc) * size_t(K)) return false;
  return moe_mma_rows(L, pass_rows, rc, rc * top_k, gate.n_experts, *ops, K) == kMoeMmqRows;
}

}  // namespace flyx::cuda
