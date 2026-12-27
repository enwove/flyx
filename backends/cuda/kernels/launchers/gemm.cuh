// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Linear layers with bf16, NVFP4 and FP8 weights: rounds, prompt passes, their tuning tables' choices, and
// quantization on the device (gemm.cu, gemm_decode*.cu, gemm_prefill.cu, gemm_w4a4.cu, gemm_q8_tma.cu, norm_nvfp4.cu).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

// y[r, n] (=|+=) sum_k x[r, k] * W[n, k].  K % 8 == 0.  Chooses CUDA-core or tensor-core path by rows: 1..16 the
// skinny kernel (gemm_rows where it does not fit, or with option row_gemms); more, the prefill kernels, or a round's
// rows (Launch::round_rows: a linear's bf16 weights, regions/linear.cpp, and a head's bf16 rows, head_gemm)
// k_gemm_skinny_mt in three parts (up to kMtMostRows rows; else the 1..16-row choice 16 rows at a time).
void gemm(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
          const Launch& L);
// Whether gemm gives 1..16 of these rows to the skinny kernel, which reads each value as three bf16 parts (the
// rows' and the weight's alignment, K % 32; never with option gemm=rows): a producer that writes those parts itself
// then gives gemm_presplit gemm's bits.
bool gemm_skinny_takes(const float* x, int ldx, const bf16* W, int K, const Launch& L);
// Explicit paths (for tests).
void gemm_rows(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
               cudaStream_t st);
void gemm_mma(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
              cudaStream_t st);
// rows <= 16, K % 32 == 0, x and W 16-byte aligned, ldx % 4 == 0.
void gemm_skinny(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                 const Launch& L);
// Prefill GEMMs, pipelined tensor cores (bf16 activations); used by gemm() /
// gemm_fp4() for more than 16 rows.  Explicit entry points for tests and
// benchmarks: cfg picks one of kTcConfigs compiled configurations (all give
// the same bits), -1 the default.
// block tiles 64 x 128, 128 x 128, 64 x 64, 64 x 32; 64 x 128 in 4 stages; 64 x 64, 64 x 32, 64 x 128 in k-tiles of
// 64 (bf16 weights, K % 64 == 0); kTcTma (gemm_prefill.cu)
constexpr int kTcConfigs = 9;
void gemm_tc(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int M, bool accumulate,
             const Launch& L, int cfg = -1);
void gemm_fp4_tc(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                 int ldy, int M, bool accumulate, const Launch& L, int cfg = -1);
// The configuration whose GEMMs of bf16 weights run on gemm_tc_tma's kernels where the device and the call allow it
// (elsewhere, and with NVFP4 weights, on k_gemm_tc's 128 x 128 block tiles).
constexpr int kTcTma = 8;
// Whether the current device runs gemm_tc_tma's kernels (CC 12.0, sm_120a; false in builds without sm_120).
bool gemm_tc_tma_supported();
// bf16 rows a [M][K] against bf16 weights W [N][K] on a warp-specialized TMA pipeline (K % 8 == 0, a and W 16-byte
// aligned): y [M][ldy] (=|+=) a W^T, or with glu (W a gate|up weight, N = 2 I, I % 8 == 0) glu [M][I] =
// bf16(act(g) u), act glu_act, and y unused.  Every output the bits k_gemm_tc's configurations give it.  False,
// launching nothing, where it cannot run.
bool gemm_tc_tma(const bf16* a, const bf16* W, int N, int K, float* y, int ldy, int M, bool accumulate,
                 cudaStream_t st, bf16* glu = nullptr, int glu_act = FLYX_MOE_SWIGLU);

// Benchmarks: one of the compiled skinny configurations (tile, warps, unroll),
// listed in backends/cuda/variants/candidates.toml; the carveout the options say (KernelOptions::skinny_l1), where
// they leave it to the table its default.
void gemm_skinny_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                     bool accumulate, const Launch& L);
struct Bf16Config {
  int nt, warps, unroll;
};
extern const Bf16Config kBf16Configs[];
extern const int kSkinnyConfigs;
// The preferred carveout (percent of an SM's shared memory) a launch of configuration cfg at this many rows takes
// with the least shared memory that keeps its occupancy (skinny_l1), -1 where it cannot be had: the driver's.
int gemm_skinny_least_carveout(int cfg, int rows);
// k_gemm_skinny_mt's rows in three parts (a round's, 64 a grid row): what gemm_skinny_mt_cfg takes at most.
constexpr int kMtMostRows = 64 * 64;
// 17..64 rows of bf16 weights a launch (backends/cuda/variants/candidates.toml, bf16_mt; parts 3: any rows up to
// kMtMostRows, 64 a grid row): each span of weights read once for every 16-row tile, every row the bits the
// 1..16-row kernel gives it (chunks 16; the kernel splits the float32 rows x itself).
struct MtConfig {
  int nt, chunks, unroll, parts;
};
extern const MtConfig kMtConfigs[];
extern const int kMtConfigCount;
void gemm_skinny_mt_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                        bool accumulate, const Launch& L);

// Tuning tables (backends/cuda/variants/<arch>/tables): the one for this
// device (KernelOptions::tuning): its own by name, else the one that serves its
// compute capability cc (major * 10 + minor; *by_arch then true),
// -1 if none; the table of that sku name (-1: none); every table's name; a table's name.
int gemm_tuning_for(const char* device_name, int cc, bool* by_arch = nullptr);
int gemm_tuning_named(const char* name);
std::string gemm_tuning_names();
const char* gemm_tuning_name(int tuning);
// Bytes into a session's round set's scratch where an NVFP4 stack's 1..16-row GEMMs' planes start on this table's
// GPU (its nvfp4_planes_kib; 0 without a table or where it says none): those GEMMs read the high plane alone.
size_t gemm_tuning_nvfp4_planes_at(int tuning);
// The floats of the NVFP4 TMA GEMM's split schedule a session's round set holds on this table's GPU
// (ScratchRoom::fp4_parts): the most any of its shape rules naming a split configuration takes at once
// (gemm_fp4_tma_split_floats of its N, bn, chunks and rows), its own and those of the tables it inherits; 0 without a
// table or where none names one (every such GEMM whole tiles, the same bits).
size_t gemm_tuning_nvfp4_split_floats(int tuning);
// Whether tuning table `tuning` has its kernels compiled for compute capability `cc` (always true with FLYX_TUNE_CANDIDATES).
bool gemm_tuning_compiled_for(int tuning, int cc);
// Whether kernels launch as programmatic dependents on the GPU of this table unless the options say.
bool gemm_tuning_pdl(int tuning);
// The blocks a launch's weights are asked of L2 from at once on the GPU this table names (blocks_ahead; the table's
// own ahead_blocks, which no table inherits): the count its rounds were timed with.  0, none are asked: without a
// table and where it says none.  A launch's GPU asks by own_table.  A relative attention group's input projections.
int gemm_tuning_ahead_blocks(int tuning);
// The same for a gated delta net's output projection in GGML blocks, asked as its mixer starts: the table's own
// gdn_ahead_blocks, timed on gated delta nets' rounds (ahead_blocks is a relative attention group's count).
int gemm_tuning_gdn_ahead_blocks(int tuning);
// The same for a gated delta net or attention block's input projection in GGML blocks, asked as the MoE block before
// it ends: the table's own mixer_ahead_blocks, timed on rounds of a model whose MoE blocks precede its mixers.
int gemm_tuning_mixer_ahead_blocks(int tuning);
// Whether a round's side stream goes ahead of the stream it forks from on the GPU this table names (the table's own
// side_ahead, which no table inherits: BackendOptions::side_ahead, the schedule its rounds were timed with); false
// without a table and where it says none.  The backend asks by own_table (take_table_counts).
bool gemm_tuning_side_ahead(int tuning);
// The tile configuration gemm_w4a4 takes for a prompt pass of M rows on this table's GPU: 4 (the TMA pipeline) from
// its w4a4_tma_rows where K % 256 == 0, else -1 (gemm_w4a4's own choice).  Every configuration gives the same bits.
int gemm_w4a4_cfg(int tuning, int M, int K);
// Whether a Q8_0 prompt pass of `rows` rows on N x K weights takes the per-row INT8 TMA GEMM on this table's GPU (its
// [[i8_row_tma]] rules, any of them; without any from 512 rows): that path requantizes the weights per row on each call
// and rounds the rows otherwise than the Q8_0 kernels.
bool gemm_i8_row_takes(int tuning, int rows, int N, int K);
// The bf16 MXFP4 expert passes' tasks on the GPU of this table (its mxfp4_bf16_pass rules, inherited as a family, else
// the defaults'), for `pairs` (row, expert) pairs over n_experts in a pass of `rows` rows: 32, 64 or 128 rows a task
// for every expert, 0 the two classes (moe_mxfp4_bf16_pass_plan); and whether a pass of `rows` rows or fewer may take
// the two classes (moe_task_room).
int gemm_tuning_bf16_pass_tasks(int tuning, int pairs, int n_experts, int rows);
bool gemm_tuning_bf16_pass_classes(int tuning, int rows);
// The rows from which Q8_0 linears' prompt passes with 8-bit inputs take gemm_q8_0_pass on the GPU of this table (its
// q8_0_pass rule, inherited as a family, else the defaults').
int gemm_tuning_q8_0_pass_rows(int tuning);
// The guessed experts a round asks L2 for before a sparse MoE on the GPU of this table, a one-row round (its
// guess_experts) and a round of more rows (its prefetch_experts): the table's own, 0 without a table or where it
// says none.  They are for the GPUs the table names: one that runs it as its architecture's table takes none
// (take_table_counts, backend.h).
int gemm_tuning_guess_experts(int tuning);
int gemm_tuning_prefetch_experts(int tuning);
// The rows times controllers of a loop_control launch from which a block of its gate kernel takes two outputs and
// four on the GPU this table names (its loop_gate_two and loop_gate_four, a table's own, which no table inherits):
// the rule its visits were timed with.  0, no count: without a table and where it names none.  A launch's GPU asks
// by own_table.
void gemm_tuning_loop_gate(int tuning, int* two, int* four);
// The far key tiles of relative-position attention on the GPU this table names: the tiles from which a round's row
// takes them on binary16 tensor cores (its attn_round_far: other bits for such a row, so a table names it for the
// GPUs it was timed on, with the count its accuracy was held with, and for no other) and the rows times far keys
// from which a prompt pass takes them on a kernel of their own (its attn_far_pairs: the same bits).  A table's own
// counts, which no table inherits.  0, never: without a table and where it names none.  A launch's GPU asks by
// own_table.
void gemm_tuning_attn_far(int tuning, int* round_far, int* far_pairs);
// Whether the 1..16-row bf16 GEMM takes the least carveout that keeps its occupancy (KernelOptions::skinny_l1) on the
// GPU of this table where the rule that serves it does not say: the table's default.
bool gemm_tuning_skinny_l1(int tuning);
// Whether a 1..16-row bf16 GEMM of this shape and row count takes it with this table: its rule's (the shape's, else the
// rules for shapes no table lists) skinny_l1, else the table's default; listed = false as gemm_config's.
bool gemm_skinny_l1(int tuning, int N, int K, int rows, bool listed = true);
// Whether bf16 experts' prefill passes (moe_bf16_pass) take k-tiles of 64 on the GPU of this table where
// KernelOptions::moe_tc does not say: the table's moe_bf16_k64.
bool gemm_tuning_moe_bf16_k64(int tuning);
// Whether moe_q8_fast's prompt kernel (k_moe_q8_0_mmq_fast) launches with shared memory for one block an SM, the rest
// of it L1 (one_block_carveout), on the GPU of this table: the table's moe_q8_l1.  The driver's choice holds two.
bool gemm_tuning_moe_q8_l1(int tuning);
// The table a device runs unless the options name one or none (option tuning=table; the engine and cuda_bench alike):
// the device's own (gemm_tuning_for, by its name, else by its compute capability device_cc), where the loaded code
// (compute capability code_cc, compiled_arch) has its kernels; else the loaded code's architecture's table, where it
// has them; else -1 (the defaults).  *arch_cc (optional): the compute capability whose table it is when it is one by
// architecture, device_cc or code_cc; 0 for a table by name, or none.  compiled: whether a table's kernels are
// compiled for a compute capability (null: gemm_tuning_compiled_for; tests pass their own).
int gemm_tuning_auto(const char* device_name, int device_cc, int code_cc, int* arch_cc = nullptr,
                     bool (*compiled)(int tuning, int cc) = nullptr);
// What gemm_tuning_auto's answer is, for a log: "none (defaults)", the table's name, and where arch_cc says it is a
// table by architecture which one: "(this architecture's: sm_120)" on a device of that architecture, "(the loaded
// code's architecture's: sm_80)" on another.
std::string gemm_tuning_label(int tuning, int arch_cc, int device_cc);
// The configuration index a GEMM gets (fmt 0 = bf16, 1 = nvfp4; 17..64 rows on k_gemm_skinny_mt, a
// kMtConfigs index: 3 = a round's) with a tuning table; listed = false, as a shape no table
// lists (the rules for the rest, whatever the tables list: cuda_bench place).
int gemm_config(int tuning, int fmt, int N, int K, int rows, bool listed = true);
bool gemm_skinny_cfg_compiled(int cfg, int rows);
bool gemm_fp4_cfg_compiled(int cfg, int rows);
bool gemm_mt_cfg_compiled(int cfg);  // a kMtConfigs index

// NVFP4 weights (W4A16): Q [N, K/2] two e2m1 per byte (low nibble first),
// S [N, K/16] e4m3 block scales, RS [N] per-output-column scale (the tensor's
// scale2; stacked matrices may differ per row).  K % 32 == 0 (K % 64 for the
// 1..16-row path, which is bit-identical across row counts and configurations).
// NVFP4 copy (codes Q [N][K/2], e4m3 block scales S [N][K/16], row scales RS [N],
// the layout gemm_fp4 reads) of a bf16 matrix W [N, K], K % 16 == 0; values
// round to nearest.
void quantize_nvfp4(const bf16* W, int N, int K, uint8_t* Q, uint8_t* S, float* RS, cudaStream_t st);
// Q8_0 copy of a bf16 matrix W [N, K], K % 32 == 0, as the block kernels hold a GGUF's Q8_0 weights (payload [N][K /
// 32][32] codes, scales [N][K / 32] binary16): d = binary16(max |w| / 127) a block of 32, q = round(w / d).
void quantize_q8_0(const bf16* W, int N, int K, uint8_t* payload, uint16_t* scales, cudaStream_t st);
// Whether this build has code the current device can run (its architecture or PTX it can compile).
bool device_supported();
void gemm_fp4(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
              int ldy, int rows, bool accumulate, const Launch& L);
void gemm_fp4_skinny_cfg(int cfg, const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N,
                         int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
// An MLP's NVFP4 gate|up GEMM on 1..16 rows with its GLU in the epilogue: W [2 I, K] (Q, S, RS; rows 0..I-1 the
// gates, I..2 I-1 the ups) times the rows (x as gemm_fp4 reads it, or null: the launch's split scratch, as
// gemm_fp4_presplit reads it), and out [rows][I] (bf16, a row every I values) = act(g) u for each gate g and up u
// with the high part swiglu_split leaves for the down GEMM (eval_glu_act, rounded to bf16 once): no float32 gate|up
// rows, no kernel of its own.  g and u are the bits gemm_fp4 gives them (configuration cfg, which gemm_fp4_glu picks
// as gemm_fp4 does for 2 I outputs: the same K partition, kernel and bits for every row count), so out is
// swiglu_split's high plane on gemm_fp4's 2 I columns bit for bit.  Only where gemm_fp4_glu_takes says so (aborts
// elsewhere).  out must not overlap the rows or the scratch planes.
void gemm_fp4_glu_cfg(int cfg, const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int I,
                      int K, bf16* out, int rows, int act, bool exact, const Launch& L);
void gemm_fp4_glu(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int I, int K, bf16* out,
                  int rows, int act, bool exact, const Launch& L);
// Whether gemm_fp4_glu takes the call: option round_glu (KernelOptions), 1..16 rows, I % 8 == 0, K % 64 == 0, out on
// 16 bytes, a scratch; x (null: presplit) where gemm_fp4 runs its 1..16-row kernels on it (an even row stride, 8-byte
// aligned).  False: gemm_fp4 or gemm_fp4_presplit, swiglu_split, the same bits in more launches.
bool gemm_fp4_glu_takes(const float* x, int ldx, const bf16* out, int I, int K, int rows, const Launch& L);
// A round's NVFP4 GEMM of any number of rows, every row's bits those of the 1..16-row kernels (the shape's K
// partition): 17..64 rows (staged in the scratch's prefill rows) decode each span of weights once for up to four
// tiles of 16 rows (k_gemm_skinny_fp4_mt);
// more, or a configuration it is not compiled for, 16 rows at a time.  Rows gemm_fp4 keeps from those kernels (a K
// that is no multiple of 64, an odd stride, rows not 8-byte aligned) go through gemm_fp4, 16 rows at a time, whatever
// cfg: with such a K on gemm_fp4_mma, each row the bits it has alone.  For rounds of large trees (phase 2).  cfg: a
// 1..16-row configuration (tests), -1 the shape's for 9..16 rows.
void gemm_fp4_rows(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K,
                   float* y, int ldy, int rows, bool accumulate, const Launch& L, int cfg = -1);
void gemm_fp4_mma(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                  int ldy, int rows, bool accumulate, cudaStream_t st);
// The compiled NVFP4 1..16-row configurations: (span, chunks) decide the bits,
// (tile, warps, unroll) only the speed.  bn != 0: the wide-tile TMA kernel
// (gemm_fp4_tma: bn weight rows a block, cw consumer warps, stages, split) where
// the GPU and the call allow it, else k_gemm_skinny_fp4 with (nt, warps, unroll):
// the same bits.  wa != 0 (nt even): 1..8 rows on k_gemm_skinny_fp4_wa, the
// weights the MMA's A operand, where gemm_fp4_wa_takes says, else
// k_gemm_skinny_fp4 with (nt, warps, unroll): the same bits.
struct Fp4Config {
  int span, chunks, nt, warps, unroll, bn, cw, stages, split, wa;
};
extern const Fp4Config kFp4Configs[];
extern const int kFp4ConfigCount;
// Whether gemm_fp4_skinny_cfg runs configuration cfg on its weights-as-A kernel for `rows` (Fp4Config::wa, 1..8 rows,
// on code compiled for sm_120 that holds it) rather than on its plain kernel: the same bits either way.
bool gemm_fp4_wa_takes(int cfg, int rows);
// Whether the current device runs gemm_fp4_tma's kernels (CC 12.0, sm_120a; false in builds without sm_120).
bool gemm_fp4_tma_supported();
// The floats gemm_fp4_tma's split schedule keeps for N columns of configuration c at `rows` rows (Scratch::fp4_parts):
// every chunk of every tile of c.bn weight rows, each consumer warp's accumulators as its lanes hold them (a tile
// c.bn x 8 rows of each tile of 8 rows the kernel takes: one for 1..8 rows, two for 9..16), so c.chunks x tiles x
// c.bn x 8 or 16; 0 where it keeps none (no TMA tile, whole tiles, rows outside 1..16, or more tiles x consumer warps
// than the scratch's counters).  gen_gemm_tables.py's nvfp4_split_floats is the same rule (gen_gemm_tables_test).
constexpr size_t gemm_fp4_tma_split_floats(int N, int rows, const Fp4Config& c) {
  if (!c.bn || !c.split || N < 1 || rows < 1 || rows > 16) return 0;
  const size_t tiles = (size_t(N) + size_t(c.bn) - 1) / size_t(c.bn);
  return tiles * size_t(c.cw) <= kRoundCounts ? size_t(c.chunks) * tiles * size_t(c.bn) * (rows > 8 ? 16 : 8) : 0;
}
// 1..16 rows of NVFP4 weights on the wide-tile TMA kernel of configuration c (c.bn != 0, c.span 128; K % 256 == 0;
// xh: the rows' bf16 high parts [rows][K], xh, Q and S 16-byte aligned): the bits k_gemm_skinny_fp4 gives with c's span
// and chunks.  c.split: persistent blocks share the tiles' chunks evenly through the launch's fp4_parts and
// round_count where they hold the call (gemm_fp4_tma_split_floats), else each block whole tiles (the same bits).
// False, launching nothing, where it cannot run.
bool gemm_fp4_tma(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                  int ldy, int rows, bool accumulate, const Fp4Config& c, const Launch& L);
// gemm_fp4_tma's kernel with gemm_fp4_glu's epilogue (W [2 I, K], out [rows][I]): each block's tile BN / 2 gates and
// the BN / 2 ups I rows on, a consumer warp's MMA tile 8 of each (A rows g and g + 8: gate j and up j), so a lane
// holds g and u of its outputs; whole tiles a block (the split schedule's bits).  The same conditions as gemm_fp4_tma
// (and an even cw); false, launching nothing, where it cannot run (gemm_fp4_glu then runs the plain kernel's GLU).
bool gemm_fp4_tma_glu(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int I, int K, bf16* out,
                      int rows, int act, bool exact, const Fp4Config& c, const Launch& L);
int gemm_tuning_round_wide(int tuning);
// The least blocks a wide round's relative attention launch gives a row and KV head on the GPUs tuning table `tuning`
// names (the table's own rel_round_wide_least, which no table inherits: KernelOptions::rel_wide_least, rel_round_ctas
// in kernels/rel_attention.cu); 0 without a table or where it says none: the rule of a round of 16 rows or fewer.  It is
// for the GPUs the table names (take_table_counts).
int gemm_tuning_rel_round_wide_least(int tuning);
// The widest row of 8-bit inputs of which a one-row round's sandwich norm is one launch on the GPUs tuning table
// `tuning` names (the table's own round_sandwich_q8, which no table inherits: KernelOptions::round_sandwich_q8,
// sandwich_q8_takes in launchers/rows.cuh); 0 without a table or where it says none: a prompt pass's width.  It is
// for the GPUs the table names (take_table_counts).
int gemm_tuning_round_sandwich_q8(int tuning);
// The rows from which a round's Hyper-Connection down projection takes its K in 8 slices over clusters of 8 blocks
// (hc_down_silu_q8), and the rows up to which its up projection of 5 rows or more takes 4 rows a block of 32 columns
// (hc_up_mix_q8), on the GPUs tuning table `tuning` names (the table's own hc_down_slices and hc_up_rows4, which no
// table inherits: KernelOptions::hc_down_slices, hc_up_rows4); 0 without a table or where it says none: never, and 8
// rows a block.  For the GPUs the table names (take_table_counts).
int gemm_tuning_hc_down_slices(int tuning);
int gemm_tuning_hc_up_rows4(int tuning);
// Whether a DFlash2 session holds its selector walk's table of scores on the GPUs tuning table `tuning` names (the
// table's own selector_pairs, which no table inherits: KernelOptions::selector_pairs, selector_walk's pairs); false
// without a table or where it says none: the walk a step at a time.  It is for the GPUs the table names
// (take_table_counts).
bool gemm_tuning_selector_pairs(int tuning);
// Whether draft_select_cands' partitioned selector reads a scanner's row over 4 threads, each with up to 16 loads in
// flight, on the GPUs tuning table `tuning` names (the table's own select_loads16, which no table inherits:
// KernelOptions::select_loads16); false without a table or where it says none: one thread of 2, as the one-block
// selector.  The same pool either way.  It is for the GPUs the table names (take_table_counts), unless option
// select_loads16 says.
bool gemm_tuning_select_loads16(int tuning);
// Whether a target's Q8_0 head is held as planes, a drafted round's greedy choice screening it (BackendOptions::
// head_screen, head_planes.cuh), on the GPUs tuning table `tuning` names (the table's own head_screen, which no table
// inherits); false without a table or where it says none: the head as the file lays it out.  It is for the GPUs the
// table names (take_table_counts).
bool gemm_tuning_head_screen(int tuning);
// Whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a lane in flight
// (KernelOptions::moe_gu_units2) on the GPUs tuning table `tuning` names (the table's own moe_gu_units2, which no
// table inherits); false without a table or where it says none: one unit a lane.  It is for the GPUs the table names
// (take_table_counts).
bool gemm_tuning_moe_gu_units2(int tuning);
// Whether a MoE round's Hyper-Connection scatter after the routed experts reads its inputs but their rows, and computes
// the shared expert's gate, before it waits for their down projection (BackendOptions::scatter_ahead,
// hc_moe_scatter_rmsnorm's inputs_ahead), on the GPUs tuning table `tuning` names (the table's own scatter_ahead, which
// no table inherits: the schedule its rounds were timed with); false without a table or where it says none: after the
// wait.  It is for the GPUs the table names (take_table_counts).
bool gemm_tuning_scatter_ahead(int tuning);
// Whether a DFlash2 drafter's round runs its context step on the rows kept on the side stream beside the drafter's
// first layer (KernelOptions::context_beside, kept_context), on the GPUs tuning table `tuning` names (the table's own
// context_beside, which no table inherits); false without a table or where it says none: ahead of the drafting.  It
// is for the GPUs the table names (take_table_counts).
bool gemm_tuning_context_beside(int tuning);
// The W4A4 prefill GEMM on the float32 rows a fused producer left (Scratch::af32) into bf16 rows y16 [M][ldy], each
// value the float32 product (accumulate: its sum with y16's value) rounded once (prefill rows vLLM and SGLang hold in
// bf16): false where these weights do not take NVFP4 inputs here (the caller runs gemm_tc_staged into float32).
bool gemm_staged_bf16(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, bf16* y16, int ldy, int M,
                      const Launch& L, bool accumulate = false);
// gemm_on_glu into bf16 rows y16 (accumulate: the float32 sum with y16's value, rounded once): false where the last
// gemm_glu_staged did not run W4A4 or these weights do not take NVFP4 inputs here.
bool gemm_on_glu_bf16(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, bf16* y16, int ldy, int M,
                      bool accumulate, const Launch& L);
void gemm_presplit(const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
// An adapter's stacked down-projection matrix A [n, K]: either dense BF16 (w != nullptr) or packed 4-bit +
// optional 8-bit anchor split-plane tables (ABI 146, packed == true, n = n4 + n8, rows 0..n4-1 in 4-bit q4/s4 and
// rows n4..n4+n8-1 in 8-bit q8/s8).
struct LoraDownMat {
  const bf16* w = nullptr;
  const uint8_t* q4 = nullptr;   // [n4, K/2] packed signed 4-bit nibbles (low nibble first)
  const uint16_t* s4 = nullptr;  // [n4, ceil(K/64)] BF16 block scales
  const int8_t* q8 = nullptr;    // [n8, K] signed 8-bit codes
  const uint16_t* s8 = nullptr;  // [n8, ceil(K/64)] BF16 block scales
  int n4 = 0;
  int n8 = 0;
  bool packed = false;
  explicit operator bool() const { return packed ? (n4 + n8 > 0) : (w != nullptr); }
};
// A low-rank adapter's first product beside a linear (backend_abi.h flyx_lora): u [rows][ldu] = scale (x a^T), a
// [n, K] bf16 (the a's of the linears that read x, stacked), on the float32 rows the linear read, through gemm() (a
// prefill pass's past kLoraEarlyRows rows).  The second product, y += u b^T, is gemm() on u, or lora_up /
// lora_up_rows.  The scale is one float32 product after the sums (none for scale 1).
void lora_down(const float* x, int ldx, LoraDownMat a, int n, int K, float scale, float* u, int ldu, int rows,
               const Launch& L);
// An adapter's first product for a head or standalone call (any number of rows, a row's bits alone; one launch): one
// block an output, up to 64 rows a block, each row's sum in an order K alone sets (k = 8 (t + 256 s) a thread, then
// the 256 sums warp by warp).
void lora_down_round(const float* x, int ldx, LoraDownMat a, int n, int K, float* u, int ldu, int rows,
                     cudaStream_t st);
// A block's adapters' first product for rounds and prefill passes up to kLoraEarlyRows (any number of rows: a row's
// bits alone), no scratch (so it may run on a side stream beside the linear's own GEMM): u [rows][ldu] = x a^T,
// unscaled (lora_up takes the scale), a [n, K] bf16, x float32, K % 8 == 0; in slices of 256 of K, each row's slice
// sums added in order: a row's bits whatever the rows.  When slices > 1 and tiles * groups < 128, splits over the
// slices (their sums in part, lora_down_part_floats of them for part_rows rows), bit-identical to single-pass.
int lora_down_part_floats(int n, int K, int rows);
void lora_down_rows(const float* x, int ldx, LoraDownMat a, int n, int K, float* u, int ldu, int rows, float* part,
                    int part_rows, cudaStream_t st);
// The second products of a block's adapters in one launch (any number of rows): y[r][y_col[i] + n] += sum_k
// (scale[i] u[r][u_col[i] + k]) b[i][n][k] for every linear i and output n, the products scale[i] u[r][.] rounded to
// float32 (lora_down's scale step, done here: its u unscaled) and the sum in an order that linear's own rank sets
// (lora_lanes(rank[i])), one row at a time: a row's bits whatever the rows beside it.  Every active linear in a
// lora_up launch must share the same lane count G = lora_lanes(rank[i], opts(L).lora_lanes).  b[i] [n[i], rank[i]]
// bf16, rank[i] % 8 == 0, u_col[i] % 4 == 0; u's rows on 16 bytes.
struct LoraUp {
  const bf16* b[5] = {};
  int n[5] = {}, u_col[5] = {}, y_col[5] = {};
  int rank[5] = {};
  float scale[5] = {};
  int linears = 0;
  // Packed B^T [r, b_cols] split-plane fields (ABI 146; active when packed == true, b[i] unused).
  // b_cols[i]: stored columns per B^T row (0 -> n[i]; > n[i] for padded-vocab heads where n[i] == vocab_out).
  bool packed = false;
  int b_cols[5] = {};
  const uint8_t* q4[5] = {};
  const uint16_t* s4[5] = {};
  int rank4[5] = {};
  int u_col4[5] = {};
  const int8_t* q8[5] = {};
  const uint16_t* s8[5] = {};
  int rank8[5] = {};
  int u_col8[5] = {};
};
void lora_up(const float* u, int ldu, const LoraUp& up, float* y, int ldy, int rows, const Launch& L);
// The same for a prefill pass's many rows (tiles of 64 rows by 64 outputs, a launch a linear; not a row's bits alone).
void lora_up_rows(const float* u, int ldu, const LoraUp& up, float* y, int ldy, int rows, const Launch& L);
void gemm_fp4_presplit(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y, int ldy, int rows,
                       bool accumulate, const Launch& L);
// A prefill MLP's gate|up GEMM with the gate's activation in its epilogue (rows > 16, I % 8 == 0): the
// bf16 rows a fused producer left in the scratch times W [2 I, K] (gate rows, then up;
// bf16 W, or NVFP4 Q/S/RS) -> scratch glu [rows][I] = bf16(act(g) u), act Launch::glu_act.  Same bits as the
// GEMM into float32 followed by swiglu_split; W4A4 under KernelOptions::prefill_fp4 as
// gemm_fp4_presplit.  cfg: a k_gemm_tc configuration (tests), -1 the default.  Then
// gemm_on_glu: the next GEMM (the down projection) on those rows, NVFP4 inputs rounded from them where its own
// weights take them (whatever the gate|up weights are), as gemm_fp4_tc on the rows in float32.
void gemm_glu_staged(const bf16* W, const uint8_t* Q, const uint8_t* S, const float* RS, int I, int K, int rows,
                     const Launch& L, int cfg = -1);
void gemm_on_glu(const bf16* W, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y, int ldy,
                 int rows, bool accumulate, const Launch& L);

// ---- W4A4 prefill GEMM (sm_120a block-scaled FP4 tensor cores; KernelOptions::prefill_fp4) ----
// Whether this build has it and the device runs it (compute capability 12.0).
bool gemm_w4a4_supported();
// Whether a prefill pass's GEMM of K on NVFP4 weights Q takes NVFP4 inputs from rows a fused producer left in the
// scratch, and so writes bf16 rows where it can (gemm_staged_bf16, gemm_glu_staged's activated rows).
bool prefill_rows_bf16(const Launch& L, const uint8_t* Q, int K);
// float32 rows x [M][ldx] (K % 128 == 0) -> NVFP4, one rounding: q [M][K/2], block scales s [M][K/16], inv [M] =
// 1 / g (device.cuh: kNvfp4RowRange, nvfp4_block_scale, e2m1_nearest).
void quantize_rows_nvfp4(const float* x, int ldx, int M, int K, uint8_t* q, uint8_t* s, float* inv, cudaStream_t st);
// The same from bf16 rows whose largest |value| per row is amax [M] (the activated rows gemm_w4a4 leaves: one read), or
// found where amax is null: the codes quantize_rows_nvfp4 gives on the rows as float32.
void quantize_rows_nvfp4_bf16(const bf16* x, int ldx, int M, int K, const float* amax, uint8_t* q, uint8_t* s,
                              float* inv, cudaStream_t st);
// Whether rmsnorm_nvfp4 takes rows of n values: the W4A4 kernels run here (gemm_w4a4_supported), n % 128 == 0 and n up
// to 8,192 (a row's values one a thread in registers, as rmsnorm_split's prompt-pass kernel holds them).
bool rmsnorm_nvfp4_takes(int n);
// rmsnorm_split's prompt-pass rows of x (float32 or bf16 [rows][ldx]) straight into NVFP4 in one launch: q [rows][n/2],
// block scales s [rows][n/16], inv [rows], the bytes quantize_rows_nvfp4 makes of the float32 rows rmsnorm_split
// writes, bit for bit (its sums in its order, then the same row maximum, block scales and e2m1 conversions); f32
// non-null: those float32 rows too, [rows][n].  A prompt pass's norm whose staged rows only W4A4 GEMMs read
// (regions/layers.cpp: into the scratch's q4 planes, Launch::a4_k), which then round no float32 rows.  n: as
// rmsnorm_nvfp4_takes says.
void rmsnorm_nvfp4(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, uint8_t* q,
                   uint8_t* s, float* inv, float* f32, cudaStream_t st);
void rmsnorm_nvfp4(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, uint8_t* q,
                   uint8_t* s, float* inv, float* f32, cudaStream_t st);
// y [M, N] (=|+=) dequant(A) dequant(W)^T on NVFP4 rows A and NVFP4 weights (Q, S, RS).
// cfg: a tile configuration (0: 128 x 128, 4 stages; 1: 128 x 256, 3; 2: 128 x 128, 2; 3: 128 x 128, 2 stages of 256
// values of K, where K % 256 == 0, else 2; 4: 256 x 128 on a warp-specialized TMA pipeline, where K % 256 == 0, else
// 3's rule), all the same bits; -1: 2 where K % 256 != 0, else 4 past 512 rows (with glu past 128), else 3
// (gemm_w4a4_cfg: a GPU table's own cut).
// glu non-null: W is a gate|up weight [N = 2 I, K], glu [M][I] = bf16(act(g) u), act glu_act, and glu_amax [M] each
// row's largest |stored value| (gemm_glu_staged; quantize_rows_nvfp4_bf16 rounds them for the down projection, as
// vLLM's and SGLang's bf16 SwiGLU rows are rounded), y unused.  y16 non-null (a plain product): the product, or with
// accumulate the float32 sum of y16's value and the product, rounded once to bf16 into y16 [M][ldy] instead of y
// (prefill rows vLLM and SGLang hold in bf16: projections, the residual).
void gemm_w4a4(const uint8_t* Aq, const uint8_t* As, const float* Ar, const uint8_t* Q, const uint8_t* S,
               const float* RS, int N, int K, float* y, int ldy, int M, bool accumulate, cudaStream_t st,
               int cfg = -1, bf16* glu = nullptr, float* glu_amax = nullptr, bf16* y16 = nullptr,
               int glu_act = FLYX_MOE_SWIGLU);  // glu_act: the gate's activation, as swiglu's

// ---- Q8_0 prefill GEMM on 8-bit inputs with TMA loads (sm_120a; KernelOptions::q8_tma) ----
// Whether this build has it and the device runs it (compute capability 12.x).
bool gemm_q8_0_tma_supported();
// y [M][ldy] (=|+=) A W^T: A the rows in 8 bits (codes [M][K], float32 scales [M][K/32]), W Q8_0 (codes [N][K],
// binary16 scales [N][K/32]); K added up in `runs` runs of whole 256-value windows (gemm_blocks_q8_runs), the bits of
// k_gemm_blocks_q8<FQ8_0> in every configuration.  tile: 0 its wave estimate's tile, 64 or 128 that tile (tests and
// benchmarks; the same bits).  false (nothing launched): the shapes or pointers do not fit it.
bool gemm_q8_0_tma(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, int N, int K,
                   float* y, int ldy, int M, bool accumulate, int runs, cudaStream_t st, int tile = 0);
// A Hyper-Connection block's up projection fused with its stream mix (FLYX_HC_MIX, FLYX_HC_COLLAPSE) for prefill
// passes: x [M][H] = (sum over c ascending of norm[r][c][i] / (1 + exp(-gain[r][c][i]))) / streams, gain the column
// c H + i of A W^T as gemm_q8_0_tma computes it at the same runs (W Q8_0 [streams H][K]) and norm, the row's
// normalized stream, either hc_norm [M][streams][H] (inv_rms null) or computed as hc_scatter_rmsnorm rounds it from
// wide [M][streams][H], norm_w [streams][H], norm_offset and inv_rms [M][streams] (its inv_rms_out): the bits of
// gemm_q8_0_tma into [M][streams H] then hc_rows, without the gains' round trip.  false (nothing launched): the
// shapes or pointers do not fit it.
bool gemm_q8_0_tma_hc_mix(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale,
                          const float* wide, const float* norm_w, float norm_offset, const float* inv_rms,
                          const float* hc_norm, float* x, int M, int streams, int H, int K, int runs, cudaStream_t st);
// The controllers' down projections in one launch: gate[c] [rows][rank] = [cur[c] | msg[c]] down[c]^T, cur[c] and
// msg[c] those planes, down[c] [rank][2 H] in bf16.  An output adds its 32-wide tiles of the 2 H inputs in turn from
// zero, 16 inputs an MMA: gemm_tc's sums, the bits of gemm_presplit on loop_ctrl_prep_bf16's rows.
struct LoopDown {
  const bf16* cur[kLoopCtrls] = {};
  const bf16* msg[kLoopCtrls] = {};
  const bf16* w[kLoopCtrls] = {};
  float* gate[kLoopCtrls] = {};
};
// Which kernel runs a pass's down projections: loop_ctrl_down (one tile on every GPU, no table configures it) unless
// the GPU's table names a tensor-core configuration for a controller's own down GEMM at these rows ([[prefill_tc]],
// variants/prefill_shapes.h: rank columns over 2 H).  Such an entry is that GPU's measured choice for the shape, so
// there each controller runs its own GEMM (gemm_presplit) by it, one after the other.  loop_ctrl_down_ruled: whether
// the table names one.
bool loop_ctrl_down_ruled(int rank, int rows, int H, const Launch& L);
// Whether loop_ctrl_down takes these controllers: a pass (more than 16 rows, not a round's) whose down projections no
// table configures (loop_ctrl_down_ruled), H % 32 == 0, every plane, weight and gate 16-byte aligned.
bool loop_ctrl_down_takes(const LoopDown& d, int n, int rank, int rows, int H, const Launch& L);
void loop_ctrl_down(const LoopDown& d, int n, int rank, int rows, int H, cudaStream_t st);
inline constexpr int kMoeBf16PassConfigs[] = {0, 2, 3, 4, 5, 6, 7};

}  // namespace flyx::cuda
