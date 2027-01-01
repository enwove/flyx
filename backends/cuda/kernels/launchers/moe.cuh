// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layers: routing, expert GEMMs of every weight type, their sums, and experts the CPU computes
// (moe*.cu, hybrid.cu).
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/kernels/launchers/expert_arrivals.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

struct KernelOptions;  // options.cuh

// The block types the staged packed expert dp4a GEMMs compile every configuration for (variants/candidates.toml,
// moe_dp4a; tools/codegen/gen_gemm_tables.py's MOE_DP4A_TYPES says the same): the other types the original tiles
// alone.  Also those cuda_bench and cuda_op_test exercise.
inline constexpr int kMoeDp4aTypes[] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_IQ2_S,
                                        FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ4_NL,
                                        FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_NVFP4};
// All block types k_moe_blocks_q8_dp4a_half supports (K <= 512): the 32-value tables-free types (Q4_0, Q5_0, Q8_0,
// IQ4_NL, NVFP4) plus the remaining 256-value kMoeDp4aTypes (Q4_K, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S).
// tools/codegen/gen_gemm_tables.py's MOE_DP4A_HALF_TYPES says the same.
inline constexpr int kMoeDp4aHalfTypes[] = {FLYX_DT_GGML_Q4_0,    FLYX_DT_GGML_Q5_0,    FLYX_DT_GGML_Q8_0,
                                            FLYX_DT_GGML_IQ4_NL,  FLYX_DT_GGML_NVFP4,   FLYX_DT_GGML_Q4_K,
                                            FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S,   FLYX_DT_GGML_IQ2_XXS,
                                            FLYX_DT_GGML_IQ2_XS,  FLYX_DT_GGML_IQ2_S};
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool has_moe_dp4a_variants(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_IQ3_S:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ4_NL:
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_GGML_NVFP4: return true;
    default: return false;
  }
}
// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora; ops/moe/ref.h moe_lora_gate_up and
// moe_lora_down), on the (row, expert) pairs p = r top_k + k of `ids` (expert ids [rows][top_k], not a mapped layer's
// slots), each output's sum in one thread in the order the reference takes, whatever the rows: a row's bits alone.
// moe_lora_gate_up: gate's and up's second products in one launch, y[p][n] += sum_j (scale_gate u[r][j])
// b_gate[ids[p]][n][j] (for rank_gate > 0) and y[p][N + n] += sum_j (scale_up u[r][rank_gate + j]) b_up[ids[p]][n][j]
// (for rank_up > 0) for n < N (the MoE layer's gate|up rows, y [pairs][2 N]), b [E, N, rank] bf16, u the rows' first
// products (gate's rank_gate columns then up's rank_up columns), scale on u first (one float32 product); either half
// with rank 0 is skipped (its b pointer may be null).
void moe_lora_gate_up(const float* u, int ldu, const int* ids, int rows, int top_k, const bf16* b_gate, int rank_gate,
                      float scale_gate, const bf16* b_up, int rank_up, float scale_up, int N, float* y, int ldy,
                      cudaStream_t st);
// moe_lora_down: down's first product weighted by the routing, v[r][j] = sum_k ew[r][k] (a[ids[p]][j] . x[p]) with
// a [E, rank, K] bf16 and x the pairs' activations [rows top_k][ldx], K a multiple of 8 (a block a (row, j), a warp a
// pair: its lanes' sums over their 8 values at a time in order, then warp_sum; the pairs in k's order).  Its second
// product, scale b v, is lora_up / lora_up_rows on v.
void moe_lora_down(const float* x, int ldx, const int* ids, const float* ew, int rows, int top_k, const bf16* a, int K,
                   int rank, float* v, int ldv, cudaStream_t st);

// The kernels' hard limits, which a load checks before it allocates (kernel_limits): the experts a MoE row routes to
// (moe_route's top list) and those it chooses among (their scores in its shared memory).
constexpr int kMoeRouteMaxTopK = 64, kMoeRouteMaxExperts = 4096;

// Device-side lookup table for resolving physical expert `e` across per-group fixed-VA buffers:
//   g = e / group_experts, local_e = e % group_experts
//   base = group_base[g] (either rec.device_ptr() for resident/streamed groups or rec.host_ptr() for host_read)
//   W = base + data_off, D = base + scales_off, RS = has_rs ? (base + rs_off) : nullptr.
struct ExpertGroupTable {
  const uint8_t* const* group_base = nullptr;  // read by expert_group_base alone (kernels/expert_base.cuh)
  size_t data_off = 0;
  size_t scales_off = 0;
  size_t rs_off = 0;
  int group_experts = 0;
  int has_rs = 0;
  ExpertArrivals arrivals;  // a round's whose missing experts come in beside its GEMMs (groups of one expert)
};
// Sparse MoE routing, SiTU activation, and row-independent expert GEMMs (ops/moe/ref.h, ops/activation/ref.h).
struct ExpertMat {
  int n_experts = 0;
  int N = 0;
  const bf16* w = nullptr;
  const uint8_t* q = nullptr;
  const uint8_t* s = nullptr;
  const float* rs = nullptr;  // [n_experts] per-expert F32 scale
  BlockMat blk{};             // packed GGML blocks, rows = n_experts * N
  // Experts in paged groups: where each one's planes lie, read in place of the addresses above, which then tell the
  // format alone (kernels/expert_base.cuh).  The same bits either way.
  ExpertGroupTable table{};
  bool packed() const { return blk.data != nullptr; }
  bool bf16_rows() const { return w && !q && !packed(); }
  bool in_groups() const { return table.group_base != nullptr; }
  int experts_a_base() const { return in_groups() ? table.group_experts : n_experts; }  // those one address reaches
};
// w's experts where `table` says (none: w itself).
ExpertMat with_table(ExpertMat w, const ExpertGroupTable& table);
struct MoeTask {
  int expert;  // expert index in [0, n_experts)
  int p0;      // starting index in pairs[]
  int nb;      // count of pairs in this tile (1..BM)
};
// How a GEMM's (row, expert) pairs go into tasks: the experts in n classes by the rows each has, class k the experts of
// more than hi[k - 1] rows and at most hi[k] (the last: the rest), in tasks of tok[k] rows, at off[k] of
// MoeScratch::tasks, at most cap[k] of them (a class's launch: its grid), their count at n_tasks[k].  One class (n 1):
// every expert's pairs in tasks of tok[0] rows.  Every task shape gives a row the same bits on the MXFP4 pass kernels.
constexpr int kMoeTaskClasses = 3;
struct MoeTaskPlan {
  int n = 0;
  int hi[kMoeTaskClasses] = {};
  int tok[kMoeTaskClasses] = {};
  int off[kMoeTaskClasses] = {};
  int cap[kMoeTaskClasses] = {};
};
inline MoeTaskPlan moe_task_plan(int tok, int cap) {  // one class
  MoeTaskPlan p;
  p.n = 1;
  p.hi[0] = INT_MAX;
  p.tok[0] = tok;
  p.cap[0] = cap;
  return p;
}
// A plan's code, what moe_gate_up returns for moe_down to take its tasks: one class its rows a task, else a negative
// code of its classes' rows a task (the plans come from one rule: their classes' rows decide them).
inline int moe_task_plan_code(const MoeTaskPlan& p) {
  if (p.n == 1) return p.tok[0];
  int c = 0;
  for (int k = 0; k < p.n; ++k) c = c * 256 + (p.tok[k] & 255);
  return -1 - c;
}
struct MoeScratch {
  int* pairs = nullptr;        // [max(chunk_rows, group_rows) * max_top_k]
  MoeTask* tasks = nullptr;    // [moe_task_room(the table, that many pairs, max_experts, those rows)] (compacted tasks)
  int* n_tasks = nullptr;      // [kMoeTaskClasses]
  float* down_buf = nullptr;   // [max(chunk_rows, group_rows) * max_top_k * H]: the down GEMM's outputs; 2 I a pair
                               // where wider for a gated bf16 experts' pass, its gate | up ahead of their activation
  // A prompt pass's down pairs in binary16 (option moe_pairs_f16; null: float32 in down_buf): at down_buf's address,
  // pair element i at half i.  Every producer of the pass writes them so and its sum reads them so.
  __half* down16 = nullptr;
  // The q8 planes and bf16_a alias one buffer. Each view has its own capacity.
  int8_t* q8_a = nullptr;      // [q8_capacity()]
  float* q8_d = nullptr;       // [q8_capacity() / 32]
  float* q8_s = nullptr;       // [q8_capacity() / 16]
  bf16* bf16_a = nullptr;      // [stage_elems]
  size_t stage_elems = 0;
  // A packed prompt can reserve more 8-bit values than fit in the aliased bf16 view.
  size_t prompt_q8_elems = 0;
  size_t q8_capacity() const { return prompt_q8_elems ? prompt_q8_elems : stage_elems; }
  int chunk_rows = 0;
  int max_experts = 0;
  int max_top_k = 0;
  // The model's MXFP4 experts are gpt-oss's or gateless ones (flyx_bmodel's need.moe_mxfp4_q8_passes; chunk_rows the
  // whole pass): a pass of more than FLYX_MAX_ROWS rows on them with 8-bit inputs takes moe_mxfp4_q8_pass (option
  // moe_mmq=1).  The MXFP4 layers of other models (Gemma 4's among them: GELU is not the clamped SwiGLU) take the
  // 64-row kernel of every moe_mmq_type, with option moe_mmq=0 the kernels with the rounds' bits (tasks of 16 or 32
  // rows).
  bool mxfp4_passes = false;
  // Those passes take MXFP8 inputs in place of 8-bit ones (moe_mxfp4_mxfp8_pass; option moe_pass_mxfp8): the model's
  // gateless experts, each block's up and down MXFP4 of shapes that kernel takes (need.moe_mxfp4_mxfp8_passes).
  bool mxfp8_passes = false;
  // Rows whose pairs and tasks the scratch holds at once (0: chunk_rows): pairs, tasks and down_buf are sized for
  // group_rows * max_top_k pairs.  The prompt passes' NVFP4 kernels group that many rows at a time.
  int group_rows = 0;
  // The inputs of NVFP4 experts with NVFP4 inputs (moe_nvfp4=2): a group's rows as moe_quant_a4 leaves them
  // (moe_a4_fast_bytes of them; null: none, those passes take bf16 inputs).
  uint8_t* a4 = nullptr;
  size_t a4_bytes = 0;
};
// ---- NVFP4 experts with NVFP4 inputs in prompt passes (sm_120a block-scaled FP4 tensor cores; moe_nvfp4=2) ----
// FP4 terms an input value takes: its NVFP4 rounding, then the rounding of what that leaves under the same row scale.
constexpr int kMoeA4Terms = 2;
// The longest row its quantizers take (k_nvfp4_rows_coalesced: 16 warps of nine chunks of 128 values).
constexpr int kMoeA4MaxK = 18432;
// The rows of moe_w4a4's tasks (group_tasks over a prompt pass's routed pairs).
constexpr int kMoeA4Rows = 64;
constexpr int kMoeA4RowsWide = 128;
// Whether this build has the kernels and the device runs them (compute capability 12.0).
bool moe_w4a4_supported();
// float32 rows x [rows][ldx] -> planes of kMoeA4Terms terms (laid out as moe_a4_fast_bytes, moe_prefill_fast.cuh, sizes
// them): the row scale g = 6 * 448 / max|x|, per 16 values an e4m3 scale and e2m1 codes (quantize_rows_nvfp4's
// rounding, bit for bit), then the same of the rest x g - c s in float32.  K > 0 a multiple of 64 up to kMoeA4MaxK, x
// and ldx on boundaries of four values; anything else throws.
void moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L);
// The expert GEMM of a prompt pass's group on those planes (a_rows rows: gate|up the tokens', down the pairs') and
// the experts' NVFP4 planes, over sc's tasks of up to tile_rows (64 or 128) pairs: paired (stacked gate|up, I_or_H = I):
// mact's activation (fuse; MoeAct, its biases by the tasks' experts) or both raw columns of each output; else
// the raw columns [pairs][ld_out] (gate|up) or the down projection into down_buf's rows (is_down).  K % 128 == 0, or
// K % 64 == 0 where it is not paired.
// out16 (is_down): the pairs in binary16 at out (MoeScratch::down16), each rounded once from its float32 value.
// terms: those of the planes (1: moe_quant_a4_4over6's).  act16 (paired && fuse): the activated columns in bf16
// [pairs][ld_out] at out (ld_out counts bf16 columns), each rounded once from the float32 activation.  W_up (paired &&
// fuse, W.N == I_or_H, both in groups): a separately stored up beside W's gate, the bits of the two GEMMs run apart,
// then moe_act_rows.  Gateless experts (FLYX_MOE_RELU2: W.N == I_or_H, K % 128 == 0) in groups take fuse and act16
// without paired: up's relu^2 likewise.
struct MoeAct;
void moe_w4a4(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W, int I_or_H, int K,
              int top_k, const MoeAct& mact, bool fuse, float* out, int ld_out, const MoeScratch* sc, int max_tiles,
              const Launch& L, bool out16 = false, int tile_rows = kMoeA4Rows, int terms = kMoeA4Terms,
              bool act16 = false, const ExpertMat* W_up = nullptr);
// The rows of x in 8 bits where the expert GEMMs on packed blocks read them (sc.q8_a): a scale per 32 values and
// the integers in place, not in round_q8_at's order; mins: also the scale times the sum of each 16 integers, which
// a format with minima takes (moe_q8_mins).
void moe_stage_q8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, cudaStream_t st);
// Scores of the experts for the first row of x. The caller orders the input lifetime independently of the L2 reads.
void moe_guess_scores(const float* x, const float* norm_w, float norm_offset, const bf16* router_b16,
                      const float* router_f32, const float* bias, bool sigmoid, int E, int H, float* scores,
                      cudaStream_t st);
// Prefetch only immutable expert planes from private scores: of the n best-scored experts (0 or less: all top_k), the
// planes the bits of `planes` name (gate|up codes 1, their scales 2, down codes 4, their scales 8), but those of an
// expert `resident` marks absent (null: none is).
void moe_prefetch(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gu, const ExpertMat& down,
                  const uint8_t* resident, int planes, int n, cudaStream_t st);
// Byte ranges for L2 (l2_warm): asks L2 for them on st and returns; changes no result.  As many ranges as a round
// group's runs have payloads and scales.  blocks: that many blocks of threads ask at most (blocks_ahead), 0 a thread
// a piece of 16 KB.  False, nothing launched: a GPU before sm_90, no bytes.
struct L2Ranges {
  static constexpr int kMax = 2 * kRoundGroupRuns;
  const void* p[kMax] = {};
  size_t n[kMax] = {};
  int count = 0;
  void add(const void* ptr, size_t bytes) {
    if (ptr && bytes && count < kMax) p[count] = ptr, n[count++] = bytes;
  }
  void add(const BlockMat& W, int K);  // a packed [W.rows][K]: its payloads, then its scales
};
bool l2_warm(const L2Ranges& r, cudaStream_t st, int blocks = 0);
// Bytes of weights a later launch reads, asked of L2 ahead of it on L's stream: where the bus is idle before that
// launch (the kernels before it read little), the launch then finds its weights in L2 instead of waiting for them.
// l2_warm's pieces from `blocks` blocks at most, as many as the GPU's bus keeps up with (the backend: the count of the
// GPU's table or the options for the weights asked, KernelOptions::ahead_blocks a relative attention group's input
// projections', gdn_ahead_blocks a gated delta net's output projection's, mixer_ahead_blocks a gated delta net or
// attention block's input projection's); the kernel ends once its pieces are in, so the stream is one no other work
// queues on.  False, nothing launched: no blocks to ask from (0), a GPU before sm_90,
// no bytes.  Changes no result.
bool blocks_ahead(const L2Ranges& r, const Launch& L, int blocks);
// logit_bias [E] (null: none): added to each row's logits before the gating (gpt-oss's router bias); bias shifts the
// selection alone.  expert_scale [E] (null: none): each routed weight times its expert's scale, after the
// normalization and route_scale (Gemma 4's per-expert scale).  bias_on_logits (the MoE block's router_bias_on_logits,
// NemoChonk's Flash; not beside logit_bias): the selection adds bias to the logits, not to the gated scores, the
// weights from the gated scores without it (ops::moe_route's bias_on_logits).
void moe_route(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
               bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out, const Launch& L,
               const float* logit_bias = nullptr, bool force_generic = false, const float* expert_scale = nullptr,
               bool bias_on_logits = false);
// A prefill pass's router W [n_experts, K] (exact weights: linear_f32_pass's) on rows x and moe_route after it, in one
// launch but where logits says: the same experts and weights.  False (nothing launched) where moe_route_pass_takes
// says no: not a pass (rows <= FLYX_MAX_ROWS or Launch::round_rows), no exact weights (W.f32 and W.b16 null), fewer
// than 1 or more than 128 experts, top_k outside 1 .. min(n_experts, 32), K % 8, or rows or weights off 16 bytes (x,
// ldx, the weights).
bool moe_route_pass_takes(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                          const Launch& L);
// logits: scratch for rows x n_experts floats (a pass of up to 256 rows of more than 32 experts takes the router's
// logits by linear_f32_pass, then moe_route).
bool moe_route_pass(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                    const float* bias, bool gating_sigmoid, bool norm_weights, float norm_eps, float route_scale,
                    int* idx_out, float* w_out, float* logits, const Launch& L, const float* logit_bias = nullptr);
// exact: situ_exact.h's sequence (moe_situ_exact) instead of tanhf and __expf.
void situ_rows(const float* gu, int ld_gu, int I, float beta, float linear_beta, float* out, int ld_out, int rows,
               cudaStream_t st, bool exact = false);
// The activation an expert's gate value g and up value u go through (kind a flyx_moe_act): SWIGLU silu(g) u; SITU
// with a, b its betas; SWIGLU_OAI with a its alpha and b its limit; GELU_TANH gelu_tanh(g) u; RELU2 relu(u)^2, an
// expert with no gate, whose up GEMM is I rows wide and never fuses its activation (moe_layer), b its limit (an
// act_limit; 0: the plain square, device.cuh relu2).  bias (null: none): the experts' gate | up biases [E, 2 I], gate's
// I then up's, added to g and u first.
struct MoeAct {
  int kind = FLYX_MOE_SWIGLU;
  float a = 0.f, b = 0.f;
  const float* bias = nullptr;
};
// Whether SiTU's two betas (moe_situ_beta, moe_situ_linear_beta) say all of an activation: SiTU, SwiGLU (0) and GELU's
// tanh form (kMoeGeluBeta: SiTU has no beta below zero), with no biases.  Every expert kernel's instances without a
// MoeAct and the kernels taking betas (hybrid_finish, the CPU path, situ_rows) read it so, on every format, and
// moe_situ=exact's sequence applies to it.  The others (gpt-oss's clamped SwiGLU, gate|up biases) take instances of
// their own, on MXFP4 blocks, NVFP4 planes outside their q8 rounds and bf16 rows alone (bind.cpp refuses them on the
// others).
constexpr float kMoeGeluBeta = -1.f;
inline bool moe_act_base(const MoeAct& a) {
  return !a.bias && (a.kind == FLYX_MOE_SWIGLU || a.kind == FLYX_MOE_SITU || a.kind == FLYX_MOE_GELU_TANH);
}
inline float moe_situ_beta(const MoeAct& a) {
  return a.kind == FLYX_MOE_SITU ? a.a : a.kind == FLYX_MOE_GELU_TANH ? kMoeGeluBeta : 0.f;
}
inline float moe_situ_linear_beta(const MoeAct& a) { return a.kind == FLYX_MOE_SITU ? a.b : 0.f; }
inline float moe_relu2_limit(const MoeAct& a) { return a.kind == FLYX_MOE_RELU2 ? a.b : 0.f; }
// rows (r: a row and one of its experts, eidx[r]) of gate | up [2 I] -> act's activation [I]; one its betas say
// (moe_act_base) as situ_rows writes it, exact as it takes it, the others with no exact form.
void moe_act_rows(const float* gu, int ld_gu, int I, const MoeAct& act, const int* eidx, float* out, int ld_out,
                  int rows, cudaStream_t st, bool exact = false);
// The staged packed expert dp4a GEMMs' configurations (variants/candidates.toml, moe_dp4a), all with the same bits:
// output columns a warp (gate/up pairs where the activation is fused) and K/32 units a lane has in flight; columns 0
// and units 0, the original tiles, which every block type compiles (kMoeDp4aTypes compile the others).  _name:
// "original" or "<columns>x<units>"; _compiled: whether this build compiles configuration `cfg` for block type
// `dtype`, op kind (`fused_gate_up`) and row band (`rows == 1` vs `rows > 1`) on the loaded device architecture (with
// FLYX_TUNE_CANDIDATES every one of kMoeDp4aTypes for all ops/rows, else the fused gate|up rules reached on this
// architecture); moe_gate_up_dp4a: the configuration the rules (moe_gate_up) give a fused gate|up GEMM of `rows` rows
// of block type `dtype` on a GPU of tuning table `tuning`; moe_down_dp4a: the full-warp configuration the rules
// (moe_down) give a down GEMM of `rows` rows and inner dimension `K` (skipping half-warp rules); moe_down_half: the
// half-warp output columns per half-warp C in {1, 2, 4} the rules give for `K <= kMoeDownHalfMaxK` (keeping C = 2 on
// original 32-value tables-free types), or 0 for full-warp; moe_down_half_compiled: whether this build compiles
// k_moe_blocks_q8_dp4a_half<dtype, C> for `rows` (`rows == 1` vs `rows > 1`) on the loaded device architecture.
struct MoeDp4aConfig {
  int columns, units;
};
extern const MoeDp4aConfig kMoeDp4aConfigs[];
extern const int kMoeDp4aConfigCount;
const char* moe_dp4a_name(int cfg);
bool moe_dp4a_compiled(int dtype, int cfg, bool fused_gate_up = true, int rows = 2, bool is_down = false);
int moe_gate_up_dp4a(int tuning, int dtype, int rows);
int moe_down_dp4a(int tuning, int dtype, int rows, int K = INT_MAX);
int moe_down_half(int tuning, int dtype, int rows, int K);
const char* moe_down_half_name(int cfg);
bool moe_down_half_compiled(int dtype, int c, int rows = 2);
// What one of a fused round's MoE kernels may leave for the next without a staging launch between them, the
// round's 1..16 rows in one chunk of the scratch.  moe_round_q8: the gate|up GEMM on W reads rows staged in 8 bits
// (q8_ready below: staged already, by rmsnorm_moe_q8); moe_round_bf16_down: the NVFP4 down GEMM on the
// tensor cores (kNvfp4RoundsMma) reads bf16 rows (MoeGateUp::out16: where the gate|up GEMM wrote them).
bool moe_q8_mins(const ExpertMat& W);
// The kernels NVFP4 experts take in a call of `rows` rows (kNvfp4Rounds*): KernelOptions::moe_nvfp4_rounds for a
// round's rows (Launch::round_rows) and a pass of 16 rows or fewer (Launch::pass_rows where the caller names it, else
// the call's rows), so plain decoding, verification and the passes that compute as rounds share one order (numerics
// classes R and K); a longer prompt pass the tensor cores.
int moe_nvfp4_rounds_kind(const Launch& L, int rows);
// Whether a call of `rows` rows over W computes the activation as situ_exact.h does: option moe_situ=exact, W's rounds
// on 8-bit inputs (GGML blocks, NVFP4 under moe_nvfp4_rounds=q8) or W held as bf16 rows, in a round
// (Launch::round_rows) or a pass of 16 rows or fewer, the rows the CPU path computes too; situ_rows takes it for the
// unfused rows of such a call.
bool moe_situ_exact(const Launch& L, int rows, const ExpertMat& W);
// An NVFP4 ExpertMat as the packed 8-bit block type the q8 rounds take (FLYX_DT_GGML_NVFP4: its Q plane the payload,
// its S plane the scales, two e4m3 bytes a 32-value block, its gains): what moe_gate_up and moe_down run
// in a call moe_nvfp4_rounds_kind gives kNvfp4RoundsQ8.  Other mats unchanged.
ExpertMat nvfp4_q8_view(const ExpertMat& W);
bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc);
// The same for the kernels a call of these options takes: NVFP4 experts too where their rounds take 8-bit inputs.
bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
// Whether a round of `rows` rows over bf16 rows W groups a bank's pairs in sc (moe_gate_up and moe_down with a
// BankRange: a round that hands some of them to the CPU), and leaves its down pairs in sc->down_buf.
bool moe_round_bf16(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc);
bool moe_round_q8_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
bool moe_round_bf16_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
// SwiGLU directly into MoeScratch's contiguous 8-bit layout (sc.q8_a/q8_d/q8_s) for packed expert down projections
// (I % 32 == 0, and I % 128 == 0 when mins is true; bit-identical to swiglu followed by moe_stage_q8).  act
// FLYX_MOE_RELU2: a gateless expert's, gu its up [I] a row, limit its MoeAct's (moe_relu2_limit; moe_act_rows then
// moe_stage_q8, bit for bit).
void swiglu_moe_q8(const float* gu, int ld_gu, int I, int rows, const MoeScratch& sc, bool mins, cudaStream_t st,
                   int act = FLYX_MOE_SWIGLU, float limit = 0.f);
// MXFP4 experts with MXFP8 inputs (FLYX_ACT_MXFP8) on sm_120a's block-scaled tensor cores (moe_mxfp4_mxfp8.cu; a stub
// where sm_120 is not built): whether the current device runs them (each device's own answer, kept per device), and
// the expert GEMM over the tasks sc holds (grouped by moe_gate_up / moe_down, bm rows a task: moe_mxfp4_bm) of the
// inputs xa (e4m3 [rows][K]) with their scales xs (ue8m0 [rows][K/32]): is_down the down projection (to sc's
// down_buf), else gate | up, fuse_act its activation.  The weights' exponents from W.blk.e8 (this kernel's and the
// passes' below).
bool moe_mxfp4_mxfp8_supported();
void moe_mxfp4_mxfp8_mma(bool fuse_act, bool is_down, int bm, const uint8_t* xa, const uint8_t* xs, const ExpertMat& W,
                         int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact,
                         float* out, int ld_out, const Launch& L);
// The same products for a prefill pass (more than FLYX_MAX_ROWS rows): one float32 sum an output in K's order, every
// tile shape the same bits (within float32 sums of the rounds' kernel above); the rows a task by the rows an expert
// has (moe_mxfp4_mxfp8_pass_rows), the tasks grouped so; offsets in 32 bits (kernel_limits).
// oq, os (gate|up with its activation alone, I_or_H % 32 == 0): the activations staged for the down pass as
// k_moe_stage_mxfp8 stages them (e4m3 codes [pairs][I_or_H], ue8m0 exponents [pairs][I_or_H / 32]), in place of out.
// Experts without the exponents' plane (W.blk.e8 null: 8-bit rounds' experts, MoeScratch::mxfp8_passes) give them by
// their blocks' scales, the same bits: gateless ones alone (mact FLYX_MOE_RELU2: staged so alone, fuse_act without oq
// is refused), at shapes moe_mxfp4_mxfp8_scales_fit takes.
void moe_mxfp4_mxfp8_pass(bool fuse_act, bool is_down, int tok, const uint8_t* xa, const uint8_t* xs,
                          const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles,
                          int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, uint8_t* oq = nullptr,
                          uint8_t* os = nullptr);
// The scales read in pairs of blocks, the codes (K / 2 bytes a row) by 32-bit offsets.
inline bool moe_mxfp4_mxfp8_scales_fit(int64_t n_experts, int64_t N, int64_t K) {
  return n_experts > 0 && N > 0 && K > 0 && K % 64 == 0 && n_experts <= UINT32_MAX && N <= UINT32_MAX / n_experts &&
         n_experts * N <= int64_t(UINT32_MAX) / (K / 2);
}
// MXFP4 experts with bf16 inputs (FLYX_ACT_BF16) on the bf16 tensor cores (moe_mxfp4_bf16.cu): float32 rows staged as
// bf16 with each 32-value block's values in the pairs (c, c + 16) (K a multiple of 32); the rows a task of the MXFP4
// expert GEMMs (these and moe_mxfp4_mxfp8_mma) for `pairs` (row, expert) pairs over n_experts (16 or 32: the same
// bits); and the expert GEMM over the tasks sc holds (grouped bm rows a task) of the staged rows xa [rows][K]: is_down
// the down projection, else gate | up, fuse_act its activation.
void moe_mxfp4_bf16_stage(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L);
int moe_mxfp4_bm(int pairs, int n_experts);
void moe_mxfp4_bf16_mma(bool fuse_act, bool is_down, int bm, const bf16* xa, const ExpertMat& W, int N_work, int I_or_H,
                    int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                    const Launch& L);
// The same products for a prefill pass (more than FLYX_MAX_ROWS rows): one float32 sum an output in K's order, every
// tile shape the same bits (within float32 sums of the rounds' kernel above); tok rows a task, the tasks grouped so
// (moe_mxfp4_bf16_pass_plan: a launch a class of experts, sc the class's tasks).
// out16 (gate|up with its activation alone): the activations written in bf16 as moe_mxfp4_bf16_stage lays them out
// (the down GEMM's input, ld_out a row), in place of out.
void moe_mxfp4_bf16_pass(bool fuse_act, bool is_down, int tok, const bf16* xa, const ExpertMat& W, int N_work,
                         int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out,
                         int ld_out, const Launch& L, bf16* out16 = nullptr);
// Whether a pass of `rows` on these MXFP4 experts with bf16 inputs takes its gate|up's activations in bf16 straight
// into the down GEMM (MoeGateUp::out16, MoeDown::act16; the same bits as staging them).
bool moe_mxfp4_bf16_act_staged(const ExpertMat& W, int rows, const Launch& L);
// Whether the MXFP4 pass kernels with bf16 or 8-bit inputs (moe_mxfp4_bf16_pass, moe_mxfp4_q8_pass) reach a GEMM's
// sources by their copies' 32-bit offsets: n_experts experts of N rows of K values, K / 32 units a row, at most
// 2^32 - 1 units; rows rows of top_k pairs of K staged values, fewer than 2^32 - 1 values (~0u marks a row past a
// task's).  kernel_limits refuses a model past it whose passes may take them (bf16 inputs; 8-bit inputs where every
// MoE block's down experts are MXFP4) before a load allocates (rows kMaxPrefillRows, the most a pass's scratch holds,
// top_k the largest of the model's MoE blocks); the kernels' launches assert it of their scratch (chunk_rows,
// max_top_k).
inline bool moe_mxfp4_pass_offsets_fit(int64_t n_experts, int64_t N, int64_t K, int64_t rows, int64_t top_k) {
  constexpr uint64_t kLast = 0xFFFFFFFFu;  // the largest 32-bit offset
  if (n_experts < 0 || N < 0 || K < 0 || rows < 0 || top_k < 0 || uint64_t(n_experts) > kLast ||
      uint64_t(N) > kLast || uint64_t(K) > kLast || uint64_t(rows) > kLast || uint64_t(top_k) > kLast)
    return false;
  const uint64_t weight_rows = uint64_t(n_experts) * uint64_t(N), units = uint64_t(K) / 32;
  const uint64_t pairs = uint64_t(rows) * uint64_t(top_k);
  return (units == 0 || weight_rows <= kLast / units) && (K == 0 || pairs <= (kLast - 1) / uint64_t(K));
}
// MXFP4 experts with 8-bit inputs (FLYX_ACT_Q8) in a prefill pass on a scratch of MoeScratch::mxfp4_passes
// (moe_mxfp4_q8.cu): the rows as moe_stage_q8 stages them (xa int8 [rows][K], xs a float32 scale a block of 32), the GGML values in int8 on mma.sync s8, a unit's exact
// sum times both scales added unit after unit in K's order: every tile shape the same bits; the rows a task
// (moe_mxfp4_q8_pass_rows: 32, 64 or 128 by the rows an expert averages for the down pass and a gate|up pass staging
// its activations, 32 or 64 for a gate|up pass writing float32: f32_gate_up), the tasks grouped so.
// oq, os (gate|up with its activation alone, I_or_H % 32 == 0): the activations staged for the down pass as
// moe_stage_q8 stages them (int8 [pairs][I_or_H], float32 scales [pairs][I_or_H / 32]), in place of out.  A gateless
// expert's (mact FLYX_MOE_RELU2, W its up of I_or_H rows) are staged so alone: fuse_act without oq is refused.
// Its copies' offsets are 32-bit, as moe_mxfp4_bf16_pass's (moe_mxfp4_pass_offsets_fit).
int moe_mxfp4_q8_pass_rows(int pairs, int n_experts, bool f32_gate_up);
void moe_mxfp4_q8_pass(bool fuse_act, bool is_down, int tok, const int8_t* xa, const float* xs, const ExpertMat& W,
                       int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact,
                       float* out, int ld_out, const Launch& L, int8_t* oq = nullptr, float* os = nullptr);
// Whether a pass of `rows` on these MXFP4 experts with MXFP8 or 8-bit inputs (8-bit: the pass kernel's, sc's
// mxfp4_passes and option moe_mmq) takes its gate|up's activations staged for the down GEMM by the gate|up pass kernel
// (MoeGateUp::out_q8, MoeDown::act_q8; the same bits as staging them).
bool moe_mxfp4_act8_staged(const ExpertMat& W, int rows, const Launch& L, const MoeScratch* sc);
// The tasks of the MXFP4 pass kernels for `pairs` (row, expert) pairs over n_experts in a pass of `rows` rows:
// moe_mxfp4_bf16_pass's by the GPU's tuning table (`tuning`, gemm_tuning_bf16_pass_tasks): one class, 32, 64 or 128
// rows a task by the rows an expert averages, or two classes by the rows each expert has, experts of up to 112 rows in
// tasks of 32, the others in tasks of 128; moe_mxfp4_mxfp8_pass's by the rows an expert averages (16, 64 or 128).
MoeTaskPlan moe_mxfp4_bf16_pass_plan(int tuning, int pairs, int n_experts, int rows);
// The most tasks any plan above makes on the GPU of `tuning` for up to `pairs` pairs over n_experts in passes of up to
// `rows` rows: the pairs' count, or moe_mxfp4_bf16_pass_plan's two classes' caps where those are more and its table
// gives such passes the two classes (MoeScratch::tasks' room).
int moe_task_room(int tuning, int pairs, int n_experts, int rows);
int moe_mxfp4_mxfp8_pass_rows(int pairs, int n_experts);
// BF16 experts in a prefill pass (more than FLYX_MAX_ROWS rows, not a round) on bf16 tensor cores (gemm_prefill.cu,
// k_gemm_tc's tiles): the rows xa in bf16 [..][K] (is_down: a pair's row, else its token's), W's weights
// [n_experts][N][K], out [pair][ld_out] (N columns) times W.rs[expert] (null: 1), over the tasks sc holds (grouped
// kMoeBf16PassRows rows a task, max_tiles of them at most).  A row's sums are the same MMAs in any pass and on every
// configuration of kMoeBf16PassConfigs (those of kTcConfigs with block tiles of 64 rows; KernelOptions::moe_tc, by
// default 7, 64 x 128 in k-tiles of 64, where the GPU's table says moe_bf16_k64, else 0, 64 x 128 in 2 stages of
// 32).  moe_bf16_pass_takes: whether they take rows of K values (their 16-byte loads); other widths keep the
// CUDA-core kernels.
constexpr int kMoeBf16PassRows = 64;
bool moe_bf16_pass_takes(int K);
void moe_bf16_pass(bool is_down, const bf16* xa, const ExpertMat& W, int N, int K, const MoeScratch& sc, int max_tiles,
                   int top_k, float* out, int ld_out, const Launch& L);
// Reduce unweighted GPU and CPU slots in the router's original order.
// pairs16 (a prompt pass's MoeScratch::down16): the slots in binary16 there instead, the same FMAs on their values.
// bias [E, H] (null: none): the experts' down biases, added by eidx (the pairs' experts, not a bank's slots) on float32
// slots with the weighted sum's BIAS instance, the one moe_down takes on a layer with down biases.
void moe_sum_slots(const float* slots, const float* weights, int rows, int top_k, int hidden, float* out,
                   bool accumulate, cudaStream_t st, bool fast = false, const __half* pairs16 = nullptr,
                   const int* eidx = nullptr, const float* bias = nullptr);
// Option moe_pairs_f16: whether every expert kernel a prompt pass of pass_rows rows takes for down projections of this
// format writes its pairs in binary16 (NVFP4 experts on NVFP4 inputs, moe_nvfp4=2's W4A4 kernel; Q8_0 experts on
// moe_q8_fast's prompt kernel).  nvfp4: NVFP4 weights; else packed blocks of blk_dtype (blk_q8: 8-bit inputs).
bool moe_down_pairs16(bool nvfp4, int blk_dtype, bool blk_q8, int pass_rows, int top_k, int H, int K,
                      const MoeScratch* sc, const Launch& L);
// moe_down_pairs16's packed blocks as their format and the options decide it, moe_pairs_f16 asked apart: the prompt
// kernel of a block type that writes binary16 pairs, K wide.
bool moe_blocks_pairs16(int blk_dtype, bool blk_q8, int K, const KernelOptions& o);
struct NextNorm {
  const float* w = nullptr;
  float offset = 0.f, eps = 0.f;
};
// The weighted sum of a pass's down rows (k_moe_weighted_sum's: out[r] (=|+=) sum_k ew[r, k] (down[r, k] +
// bias[eidx[r, k]]), its sums column by column) and the norm of the rows it leaves in 8 bits (rmsnorm_split's q8 rows,
// k_rmsnorm's sums), the rows r0 .. r0 + rows of a pass of total_rows: more than 16, H % 32 == 0, H <= 8192, any top_k
// (up to 8 its weights in registers, past 8 read as the sum reaches them: the same FMAs).
void moe_weighted_sum_norm(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                           bool accumulate, const int* eidx, const float* bias, const NextNorm& norm, int rows, int r0,
                           int total_rows, const Launch& L);

// A round's plan for gathering only its host-resident experts (ids: physical experts of `pairs` pairs, at most
// kGatherPlanPairs).  Pair p keeps its id where resident[id], or once `copies` copies are taken; else its expert's
// copy is `rank`, the experts' order of first occurrence, and p's id becomes split + rank.  copy_slot[p]: the copy pair
// p makes (its expert's first pair), -1 none.  One block.
constexpr int kGatherPlanPairs = 1024;
void gather_plan(const int* ids, int pairs, const uint8_t* resident, int split, int copies, int* out_ids,
                 int* copy_slot, cudaStream_t st);
// A prompt pass's plan for copying the experts it routes to that are off the device (regions/paged_pass_gather.h,
// pass_gather_copy).  ids: the pass's `pairs` routed experts of `experts`; an expert that resident[] marks absent and
// some pair routes to is a copy, the first `copies` of them in expert order: order[rank] = expert, *count = the copies,
// and each of its pairs' gathered id (out_ids) is experts + rank.  Every other pair's out_id is its id (an expert's
// past the copies, a router's invalid one).  One block; experts at most kPassGatherExperts.
constexpr int kPassGatherExperts = 8192;
void pass_gather_plan(const int* ids, int pairs, const uint8_t* resident, int experts, int copies, int* out_ids,
                      int* order, int* count, cudaStream_t st);

// ---- hybrid cold experts (hybrid.cu, weight-offload.md) ----------------------------------------------------------
// A round of up to kHybridMaxRows rows hands the gate|up of some of its host-resident experts to the CPU through a
// sequence's mailbox: hybrid_publish picks them and rings, the GPU's gate|up GEMM runs on ids_out (their pairs -1),
// hybrid_wait takes the CPU's answer or, past wait_us, gives up on it, and hybrid_finish writes those pairs' gate|up
// (the CPU's sums, or its own) where the GEMM writes the others'.
struct HybridPublish {
  const int* slots = nullptr;   // the round's pairs' expert slots (moe_idx), rows * top_k
  int rows = 0, top_k = 0, experts = 0;
  const uint8_t* cpu_ok = nullptr;  // [experts] by slot: the CPU can read the expert's gate|up pages
  flyx_cold_split split{};  // optional post-routing policy, by value for graph capture
  const int8_t* q8_a = nullptr;     // the round's staged 8-bit inputs and their groups' scales (MoeScratch)
  const float* q8_d = nullptr;
  const float* q8_s = nullptr;      // [rows][K / 16] sub-block sums, saved into box->ds() for late whole-expert Q4_K
  const float* xf = nullptr;        // bf16 rows: the round's float32 inputs [rows][K] instead
  int K = 0, N = 0, dtype = 0;      // inputs, gate|up columns (2 I), block type (FLYX_DT_GGML_NVFP4: 3D NVFP4 experts)
  // The gate|up (or gate) weights (ExpertMat::blk.data and .scales; NVFP4: nvfp4_q8_view's) and an expert's bytes of each.
  const uint8_t* payload = nullptr;
  const void* scales = nullptr;
  size_t expert_payload = 0, expert_scales = 0;
  const float* gains = nullptr;       // ExpertMat::rs
  // Separately stored up weights (up_dtype != 0; N = 2*I, gate and up each hold I rows).
  int up_dtype = 0;
  const uint8_t* up_payload = nullptr;
  const void* up_scales = nullptr;
  size_t up_expert_payload = 0, up_expert_scales = 0;
  const float* up_gains = nullptr;
  // Whole-expert mode (down_dtype != 0): CPU computes gate|up -> exact SiTU -> q8 -> down into box->out().
  int down_dtype = 0, down_N = 0, I = 0;
  float situ_beta = 0.f, situ_linear_beta = 0.f;
  bool gateless = false;  // whole experts of up alone (N == I), relu2 of act_limit (0: the plain square) for SiTU
  float act_limit = 0.f;
  const uint8_t* down_payload = nullptr;
  const void* down_scales = nullptr;
  size_t down_expert_payload = 0, down_expert_scales = 0;
  const float* down_gains = nullptr;
  // Optional paged Class 4 expert_group table (non-null: resolve per-expert host pointers from paged slabs).
  const uint8_t* const* paged_group_hosts = nullptr;
  int paged_group_experts = 0;
  int paged_gu_has_rs = 0;
  int paged_up_has_rs = 0;
  int paged_dn_has_rs = 0;
  size_t paged_gu_data_off = 0, paged_gu_scales_off = 0, paged_gu_rs_off = 0;
  size_t paged_up_data_off = 0, paged_up_scales_off = 0, paged_up_rs_off = 0;
  size_t paged_dn_data_off = 0, paged_dn_scales_off = 0, paged_dn_rs_off = 0;
  HybridMailbox* box = nullptr;       // the sequence's mailbox (mapped host memory)
  uint32_t box_K = 0, box_N = 0;      // the widest layer it takes
  HybridVisit* visit = nullptr;
  int* ids_out = nullptr;
  volatile uint32_t* cache_busy = nullptr;  // the cache layer's host places, until the CPU answers
};
void hybrid_publish(const HybridPublish& a, cudaStream_t st);
void hybrid_wait(HybridMailbox* box, HybridVisit* visit, int wait_us, cudaStream_t st);
// One projection's planes inside each group's object (PagedGroupLayout's offsets and strides), and the table of `w`'s
// groups with them: none where the groups do not all hold group_experts experts (0: a layer's last group is smaller).
struct PagedProjectionPlanes {
  size_t data_off = 0, scales_off = 0, rs_off = 0;
  size_t data_stride = 0, scales_stride = 0;
};
inline ExpertGroupTable expert_group_table(const uint8_t* const* group_base, int group_experts, bool has_rs,
                                           const ExpertMat& w, const PagedProjectionPlanes& p) {
  if (!group_base || group_experts <= 0) return {};
  return {group_base, p.data_off, p.scales_off, p.rs_off, group_experts, int(has_rs && w.rs != nullptr)};
}
struct HybridFinish {
  const HybridMailbox* box = nullptr;
  const HybridVisit* visit = nullptr;
  const int8_t* q8_a = nullptr;  // the round's staged inputs, for the pairs the GPU computes itself
  const float* q8_d = nullptr;
  const float* q8_s = nullptr;
  const float* xf = nullptr;     // bf16 rows: the round's float32 inputs [rows][K]
  bool pair_rows = false;        // xf holds a row a pair (a bf16 down's activations), not one a round row
  const uint8_t* W = nullptr;    // the gate|up (or gate) weights (ExpertMat::blk.data, .scales, .rs; NVFP4:
                                 // nvfp4_q8_view's; bf16 rows: ::w, ::rs)
  const uint16_t* D = nullptr;
  const float* RS = nullptr;
  const uint8_t* W_up = nullptr;  // separately stored up weights for fused late fallback (packed / NVFP4 q8 / bf16)
  const uint16_t* D_up = nullptr;
  const float* RS_up = nullptr;
  int N = 0, I = 0, K = 0, top_k = 0;
  int col_off = 0;               // unfused mailbox column offset (0 for stacked or gate, I for separately stored up)
  float situ_beta = 0.f, situ_linear_beta = 0.f;
  bool exact_situ = false;       // the activation as the round's GEMM computes it (moe_situ_exact)
  bool only_if_late = false;     // whole-expert mode: skip when !visit->late (CPU already computed down into box->out)
  float* out = nullptr;          // the gate|up GEMM's fused moe_act or raw rows, or the down GEMM's pairs
  int ld_out = 0;
  // Optional paged Class 4 expert_group table (group_base != nullptr: late GPU fallback resolves per-group pointers).
  ExpertGroupTable gt{};
  ExpertGroupTable gt_up{};
};
// pairs: a bound on the visit's CPU pairs (its grid's).  Only the types the pool takes (cold_split_dot_type).
void hybrid_finish(const HybridFinish& a, int dtype, bool fuse_act, int pairs, cudaStream_t st);
// Whole-expert mode late fallback: stage moe_act[visit->pair[q]] into sc.q8_a/q8_d (and q8_s when mins) only when
// visit->late != 0.  gateless: act holds the raw up rows of experts with no gate (hybrid_finish unfused, N == I), and
// relu2 of act_limit of them is staged, as swiglu_moe_q8 stages the round's.
void hybrid_stage_q8_late(const HybridVisit* visit, const float* act, int ld_act, int K, const MoeScratch& sc,
                          int pairs, cudaStream_t st, bool mins = false, bool gateless = false, float act_limit = 0.f);
// Whole-expert mode down landing: copy box->out()[q] into down_buf[pair] when !late, else compute down from sc.q8.
void hybrid_finish_down(const HybridFinish& a, int dtype, int pairs, cudaStream_t st);

void moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid, cudaStream_t st);
// A prompt pass's grouping of its M routed pairs (eidx [M]; first >= 0: only those of experts [first, first + E), a
// bank's) into sc's tasks of bm pairs (option moe_group_wide): one block of 1024 threads, or a cluster of such blocks
// (passes take it where moe_group_cluster_takes(E)).  The same tasks either way; each expert's pairs fill its range in
// an order of their own.  Explicit paths for tests; a cluster moe_group_cluster_takes refuses throws std::logic_error.
void moe_group_pairs(const int* eidx, int M, int E, int bm, int first, const MoeScratch* sc, cudaStream_t st,
                     bool cluster);
// Whether the cluster groups E experts' pairs: sm_90 or later, a block's 3 E counts within the shared memory it may opt
// in to, and a device that holds the cluster's eight blocks at once (a MIG slice may not).  Decided once for each E
// (single-GPU backend).
bool moe_group_cluster_takes(int E);

// ---- The expert GEMMs: moe_gate_up, moe_down ---------------------------------------------------------------------
// What a MoE stage buffer (MoeScratch's aliased q8_a / bf16_a / a4 views) holds of one projection's inputs, whole:
// nothing, the two-term FP4 planes (moe_quant_a4), the one-term ones (moe_quant_a4_4over6), the bf16 rows (in MXFP4
// blocks' pairs: moe_mxfp4_bf16_stage), or the 8-bit rows without or with their 16-value sums, or the MXFP8 rows.
enum class MoeStaged : int { none = 0, a4, a4_one, bf16, bf16_pairs, q8, q8_mins, mxfp8 };
// The experts [first, first + count) alone, W theirs: pairs of the others are left out.  first < 0: every expert.  Its
// ids are slots, not the experts biases are indexed by: biases on a bank are refused.
struct BankRange {
  int first = -1, count = 0;
};
// A pair's activations in the 8 bits the down GEMM reads (moe_stage_q8's rows; MXFP4 experts with MXFP8 inputs: e4m3
// codes, the scales ue8m0 bytes), outside the scratch.
struct MoeQ8Out {
  int8_t* q8_a = nullptr;  // [M * I]
  float* q8_d = nullptr;   // [M * (I / 32)]
  float* q8_s = nullptr;   // [M * (I / 16)] where down takes minima (moe_q8_mins), else null
  explicit operator bool() const { return q8_a != nullptr; }
};
// M pairs of I in `moe_act` (4 * M * I bytes).  MXFP8's down pass reads a row's scales of a span as the 4-byte words
// holding them, up to 19 bytes past the last row's last, so the storage holds 20 bytes past the scales.
inline MoeQ8Out moe_q8_out_in(float* moe_act, int M, int I, bool mins) {
  auto* base = reinterpret_cast<uint8_t*>(moe_act);
  const size_t a_bytes = size_t(M) * size_t(I);
  const size_t d_off = (a_bytes + 15u) & ~size_t(15u);
  const size_t d_bytes = size_t(M) * size_t(I / 32) * sizeof(float);
  const size_t s_off = d_off + ((d_bytes + 15u) & ~size_t(15u));
  return {reinterpret_cast<int8_t*>(base), reinterpret_cast<float*>(base + d_off),
          mins ? reinterpret_cast<float*>(base + s_off) : nullptr};
}
// A gated shared expert's product added in the weighted sum of a pass's binary16 pairs (moe_sum_slots_shared): x[r] =
// sum + sigmoid(input[r] . router) expert[r].  Safe in place (x == input): each row's block finishes reading input[r]
// first.
struct SharedExpertSum {
  float* x = nullptr;
  const float* input = nullptr;
  const float* router = nullptr;
  const float* expert = nullptr;
  explicit operator bool() const { return x || input || router || expert; }
  SharedExpertSum offset(size_t elements) const {
    return *this ? SharedExpertSum{x + elements, input + elements, router, expert + elements} : SharedExpertSum{};
  }
};

// gate|up of each row's routed experts: [pair][ld_out] the 2 I raw columns (W.N of them), or with fuse_act the
// activation's I, computed in registers (the bits of the raw ones, then moe_act_rows).  Every format of W, on the
// device or in groups (ExpertMat::table), in rounds and passes: moe.cu and the files it names choose the kernels.
struct MoeGateUp {
  const float* x = nullptr;  // [rows][ldx], K values a row
  int ldx = 0;
  ExpertMat W;                 // [n_experts][2 I][K], gate then up; one of them alone, or a gateless expert's up: [I]
  const int* eidx = nullptr;   // [rows][top_k]; with a bank those outside it, a negative id too, are left out
  int rows = 0, top_k = 0, I = 0, K = 0;
  MoeAct act{};
  bool fuse_act = false;
  float* out = nullptr;
  int ld_out = 0;
  // The activations where and as the down GEMM reads them, not in out (fuse_act): in bf16, each rounded to nearest as
  // staging rounds it (a round of 8-bit inputs, moe_round_q8; a pass of MXFP4 experts with bf16 inputs,
  // moe_mxfp4_bf16_act_staged; one on NVFP4 planes, moe_nvfp4_act16_takes), or in 8 bits (moe_dp4a_q8out_takes,
  // moe_mmq_fast_q8out_takes, moe_mxfp4_act8_staged).  Storage of their own: the scratch's staged rows are being read.
  bf16* out16 = nullptr;
  MoeQ8Out out_q8{};
  ExpertMat W_up{};           // up, where W is the gate alone (fuse_act; n_experts 0: none)
  bool q8_ready = false;      // the scratch holds the rows in 8 bits already (moe_round_q8)
  int grouped = 0;            // moe_gate_up's return for these eidx, rows and bank, the scratch's tasks untouched since
  BankRange bank{};
  MoeStaged* staged = nullptr;  // the caller's record of the stage buffer, shared by the calls that read these rows:
                                // one that takes them whole stages nothing where it says they are there
  int terms = kMoeA4Terms;    // the FP4 terms an input takes where it takes those (moe_w4a4)

  const ExpertMat* up() const { return W_up.n_experts ? &W_up : nullptr; }
  MoeGateUp part(int r0, int n) const {  // rows [r0, r0 + n), to stage and group apart (out_q8 stays the whole call's)
    MoeGateUp p = *this;
    const size_t pair = size_t(r0) * top_k;
    p.x += size_t(r0) * ldx;
    p.eidx += pair;
    p.rows = n;
    if (out) p.out += pair * ld_out;
    if (out16) p.out16 += pair * ld_out;
    p.grouped = 0;
    p.staged = nullptr;
    return p;
  }
};
// Returns the code of the tasks it leaves in the scratch for all the rows at once (moe_task_plan_code: a task's rows;
// 0 none), what a later call takes as `grouped`.
int moe_gate_up(const MoeGateUp& p, const MoeScratch* sc, const Launch& L);

// Weighted down projection: out[r, n] (=|+=) sum_k ew[r, k] * (down_{eidx[r, k]}(act[r * top_k + k])[n] + bias[eidx[r,
// k], n]).
struct MoeDown {
  const float* act = nullptr;  // [rows * top_k][ld_act], K values a pair
  int ld_act = 0;
  ExpertMat W;                 // [n_experts][H][K]
  const int* eidx = nullptr;
  const float* ew = nullptr;   // [rows][top_k]
  int rows = 0, top_k = 0, H = 0, K = 0;
  float* out = nullptr;
  int ld_out = 0;
  bool accumulate = false;
  const bf16* act16 = nullptr;  // the activations as moe_gate_up's out16 or out_q8 left them, in place of act
  MoeQ8Out act_q8{};
  bool q8_ready = false;      // the scratch holds them in 8 bits (swiglu_moe_q8)
  int grouped = 0;            // as moe_gate_up's
  BankRange bank{};
  MoeStaged* staged = nullptr;
  int terms = kMoeA4Terms;
  const float* bias = nullptr;  // [n_experts][H], by the pairs' experts
  bool defer_reduce = false;    // leave every pair in the scratch's down_buf, for one sum after the last bank
  // The next block's norm of the rows out holds after, in 8 bits as rmsnorm_split writes them (its q8): in the weighted
  // sum's launch where that can (moe_weighted_sum_norm), else after it.  The same bits.
  NextNorm then{};
  SharedExpertSum shared{};  // a pass of binary16 pairs: its sum takes the shared expert's product
  bool keep_pairs = false;   // and may leave the pairs in down16 for the caller to sum so (true returned)

  MoeDown part(int r0, int n) const {  // as MoeGateUp's (act_q8 stays the whole call's)
    MoeDown p = *this;
    const size_t pair = size_t(r0) * top_k;
    if (act) p.act += pair * ld_act;
    if (act16) p.act16 += pair * ld_act;
    p.eidx += pair;
    p.ew += pair;
    p.rows = n;
    if (out) p.out += size_t(r0) * ld_out;
    p.shared = shared.offset(size_t(r0) * H);
    p.grouped = 0;
    p.staged = nullptr;
    return p;
  }
};
// Whether it left the pairs unsummed (keep_pairs: one part of a pass held every row).
bool moe_down(const MoeDown& p, const MoeScratch* sc, const Launch& L);

// Whether moe_gate_up (fuse_act; inter I) and moe_down over W in a prompt pass of `rows` rows take the 64-row
// MMQ prompt kernel, or moe_mxfp4_q8_pass (its bits), whatever a bank's count of experts (moe_mma_rows): a row's
// bits the same in a bank of copies as through the group table (regions/paged_pass_gather.h).
bool moe_pass_mmq_takes(const ExpertMat& W, int rows, bool fuse_act, int I, const MoeScratch* sc, const Launch& L);
// The part of moe_pass_mmq_takes that W's format and the options decide, before any pass: what a sequence's sizing
// reads (paged_pass_gathers).
bool moe_pass_mmq_weights(const ExpertMat& W, const KernelOptions& o);
}  // namespace flyx::cuda
