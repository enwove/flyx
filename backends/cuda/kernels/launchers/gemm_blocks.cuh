// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Linear layers with GGML block weights (GGUF files) packed on the device (gemm_blocks*.cu, gemm_q8_0_pass.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

struct Scratch;  // scratch.cuh

// Builds the device tables the decoders read (ggml's codebooks as selectors
// of their rows' magnitudes, bit fields and scales as binary16), once per
// process.  The launchers below build them on first use; a backend calls
// this when it loads block weights, so that the first use is not inside a
// graph capture.
void blocks_init();
// Whether the kernels take a [N, K] weight of this type (a GGML block type, rows of whole blocks).
bool blocks_supported(int dtype, int K);
// Host: n blocks as the file stores them -> their payloads and scales (scales null: the payloads alone).
void blocks_pack(int dtype, const uint8_t* file, size_t n, uint8_t* payload, uint16_t* scales);
// Host: n MXFP4 blocks as the file stores them -> their E8M0 exponents, a byte each (BlockMat::e8's rows).
void blocks_e8m0(const uint8_t* file, size_t n, uint8_t* e8);
// y[r, n] (=|+=) sum_k a(x)[r, k] W[n, k] with W's exact weights, a(x) the
// rows as the kernels hold them: rounded to bf16, then binary16 over a power
// of two per row (ops/linear/ref.h: linear_a16h).  Any number of rows (1..16:
// one kernel whose bits depend neither on the row count nor on the
// configuration; more: tiles whose bits do not depend on the pass's length).
// K % 32 == 0, x 8-byte aligned, ldx even.  The rows are staged once per
// input, from float32 (blocks_stage) or from the bf16 rows a fused producer
// left in the launch's scratch (blocks_stage_presplit); then each weight
// that shares the input runs on them (gemm_blocks_staged).  gemm_blocks is
// blocks_stage and gemm_blocks_staged.  bias (W.rows values, or null): added onto y after the GEMM, add_bias's add
// (gemm_q8_0_pass's epilogue where that kernel runs it).
void gemm_blocks(const float* x, int ldx, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                 const Launch& L);
void blocks_stage(const float* x, int ldx, int K, int rows, const Launch& L, bool q8 = false);
void blocks_stage_presplit(int K, int rows, const Launch& L, bool q8 = false);
void gemm_blocks_staged(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                        const float* bias = nullptr);
// A stack's n runs on the same staged rows, their columns side by side in y: a launch a run, or in rounds two or three
// neighbouring runs in one where their types are compiled together (gemm_blocks_ops.h) and the first run's rules run
// it on dp4a (KernelOptions::stacks): the fewest launches.  In a round with a side stream (Launch::side,
// KernelOptions::side_stream), launches of up to kSideColumns columns go there, beside the wider ones.  The same bits
// either way.  bias: the stack's columns' (or null), as gemm_blocks_staged adds it.
void gemm_blocks_staged_runs(const BlockMat* W, int n, int K, float* y, int ldy, int rows, bool accumulate,
                             const Launch& L, const float* bias = nullptr);
// Whether a round of `rows` rows on a gate|up stack (runs W[0..n-1], 2 I columns, input width K when non-zero)
// writes its GLU as well (Launch::glu): 1..kRoundGluRows rows, 8-bit inputs, every run in a launch of its own whose
// rules run it on the dp4a kernel in a configuration compiled with the GLU (one part of the rows, at most
// kRoundGluRows of them, not in windows), where a block takes a group of 32 outputs' columns at a time.  Multi-row
// rounds (2..kRoundGluRows) fuse stacked gate|up (n == 1) only when a block covers all 64 group columns in one pass
// (NW * effC >= 64) and, when K > 0, staged rows fit opt-in shared memory.  KernelOptions::round_glu.
bool gemm_blocks_round_glu_takes(const BlockMat* W, int n, int rows, int I, const Launch& L, int K = 0);
// Benchmarks and tests: one of the compiled 1..16-row configurations
// (backends/cuda/variants/candidates.toml), on staged rows.  All give the same bits.
// False, and nothing run: the configuration has no room for this many rows on this device.
// Passes of more than 16 rows with inputs in 8 bits (W.q8, staged by blocks_stage(..., true)): every
// compiled configuration (bn columns and bm rows a block of threads, tiles of rows qk values of K long) gives the
// same bits, and so does every spread of a shape's runs of K: -1 as the launch chooses, 0 one block a tile taking
// the runs in turn, 1 a block a run (their sums through the scratch where it holds them, else folded onto y in order).
// runs: 0 the shape's (gemm_blocks_q8_runs); more,
// that many (at most a run a window): other bits, for choosing the table (cuda_bench q8runs).
struct BlocksQ8Config {
  int bn, qk, bm;
};
extern const BlocksQ8Config kBlocksQ8Configs[];
extern const int kBlocksQ8ConfigCount;
void gemm_blocks_q8_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                        const Launch& L, int spread = -1, int runs = 0);
bool gemm_blocks_q8_cfg_compiled(int dtype, int cfg);
bool gemm_blocks_cfg_compiled(int cfg);
// On a GPU of tuning table `tuning` (gemm_tuning_for; -1 the defaults): the runs of K a pass with inputs in 8 bits
// adds a layer of N columns up in (fixed per shape), and the configuration a pass of `rows` rows runs by default on a
// layer of block type `dtype`.
int gemm_blocks_q8_runs(int tuning, int N, int K);
// Prefill passes on Q8_0 weights with 8-bit inputs (gemm_q8_0_pass.cu), those gemm_q8_0_pass_takes on the GPU of tuning
// table `tuning` (-1 the defaults): from its q8_0_pass rows (gemm_tuning_q8_0_pass_rows) on weights of 1,024 columns or
// more, K a multiple of 64 (gemm_blocks_staged leaves to option q8_tma's kernel those it runs).  And on Q5_0, Q4_0 and
// IQ4_NL weights the shapes and rows the GPU's table names ([[q5_0_pass]], [[q4_0_pass]], [[iq4_nl_pass]]; none
// without), K a multiple of 128 (Q4_0: of 64).  k_gemm_blocks_q8's
// sums bit for bit (each block of 32 values of K an exact integer sum, fmaf'd in K's order, the shape's runs of K added
// onto y in order) on tiles of 128 x 128 that keep the tensor cores busier; the rows as blocks_stage(..., true) leaves
// them in the scratch.  For the tests, as gemm_blocks_q8_cfg's: mbar 1 the stages handed over by mbarriers (sm_90 on,
// refused below), 0 by a barrier a span, -1 the device's (mbarriers from sm_90 on); runs 0 the shape's
// (gemm_blocks_q8_runs), more that many (at most a run a window); band 0 the order of the tiles the weights' size and
// the device's L2 give, more that many tiles of rows a band (1: the column tiles fastest).  The same bits either way
// at the same runs.  bias (N values, or null): added onto y after the last run, add_bias's add.
bool gemm_q8_0_pass_takes(int tuning, const BlockMat& W, int K, int rows);
void gemm_q8_0_pass(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                    int mbar = -1, int runs = 0, const float* bias = nullptr, int band = 0);
// An MLP's gate|up pass on those tiles with its activation in the epilogue: W gate's I rows then up's (2 I x K), the
// activated rows eval_glu_act(act, false, gate, up) written in 8 bits where the down projection reads a pass's (q8:
// int8 [rows][I] on 16 bytes; q8_d: a scale a group of 32, [rows][I / 32]), as gemm_q8_0_pass then swiglu_split leave
// them in the scratch, bit for bit, and no float32 gate|up rows.  Takes: a shape gemm_q8_0_pass_takes whose sums are
// one run of K (gemm_blocks_q8_runs), I a multiple of 64, K of 128.  mbar and band as gemm_q8_0_pass's.
bool gemm_q8_0_pass_glu_takes(int tuning, const BlockMat& W, int K, int I, int rows);
void gemm_q8_0_pass_glu(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act, const Launch& L,
                        int mbar = -1, int band = 0);
// ... for a pass's gate|up GEMM (not a wide round's rows) that gemm_blocks_staged would run on those tiles or on
// decode-once's (gemm_blocks_decode_once_glu), and the GEMM on the one it would run.
bool gemm_blocks_pass_glu_takes(const BlockMat& W, int K, int I, int rows, const Launch& L);
void gemm_blocks_pass_glu(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act,
                          const Launch& L);
// Decode-once + exact block-scaled int8 GEMM (gemm_blocks_decode_once.cu) for large prefill passes on GGML block
// weights of 256 values (kSub=32: IQ3_XXS, IQ3_S, IQ4_XS, IQ2_XXS, IQ1_S, Q4_K, Q5_K; kSub=16: IQ2_S, IQ2_XS, Q3_K,
// Q6_K, IQ1_M): decodes the packed weight matrix once into Scratch::w_stage_q8 / w_stage_scale (Q4_K's and Q5_K's minimums
// after their scales; Q4_K's codes are read from its blocks, so its codes take no staging) and multiplies with
// L2-swizzled 128x128 int8 tensor-core tiles, producing k_gemm_blocks_q8's exact bits (0 bit diffs).
bool gemm_blocks_decode_once_supported(int dtype, int K);
int gemm_blocks_decode_once_min_rows(int tuning, int dtype, int N, int K);
bool gemm_blocks_decode_once_takes(int tuning, const BlockMat& W, int K, int rows, const Scratch* sc);
size_t gemm_blocks_decode_once_codes_bytes(int dtype, int N, int K);
size_t gemm_blocks_decode_once_scales_bytes(int dtype, int N, int K);
void gemm_blocks_decode_once(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                             int runs = 0, const float* bias = nullptr);
// An MLP's gate|up pass on decode-once's tiles with its activation in the epilogue, as gemm_q8_0_pass_glu on its own:
// W gate's I rows then up's, q8 and q8_d as there, gemm_blocks_decode_once then swiglu_split bit for bit.  Takes: a
// type and K decode-once takes whose sums are one run of K (gemm_blocks_q8_runs), I a multiple of 64.
bool gemm_blocks_decode_once_glu_takes(int tuning, const BlockMat& W, int K, int I);
void gemm_blocks_decode_once_glu(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act,
                                 const Launch& L);
int gemm_blocks_q8_default(int tuning, int dtype, int N, int rows);
// The bit of a type's tensor-core round kernels (tables' kReachRoundTc) that says the split kernel of a wide round's
// rows is compiled for an architecture (blocks_round_wide; bits 0 to 11 are the rounds' of 16 rows or fewer).
constexpr int kRoundWideTcBit = 12;
constexpr int kRoundParts16 = FLYX_MAX_WIDE_ROWS / 16;  // the most parts of a round
struct RoundPart {
  int row0 = 0, rows = 0;  // its first row and its rows
};
// The rows a launch of a wide round takes (16 or kRoundWideRows), and the parts of a round of `rows` rows
// (parts[kRoundParts16]; their number): one part up to 16 rows.
int round_wide_rows(const Launch& L);
int round_parts(int rows, const Launch& L, RoundPart* parts);
// Rounds (1..16 rows) with inputs in 8 bits on rows staged by blocks_stage(..., true): kernel 0 dp4a, 1 the integer
// tensor cores with the rows in the MMA's first operand, 2 with the columns there (8 rows; more: kernel 1), 3 and 4
// the streams split among blocks of threads (rows, columns there), 5 among a block's warps (the types
// gemm_blocks_round_warps_takes; others run kernel 3); the same bits (gemm_blocks_staged picks by the rules).  The dp4a kernel's compiled configurations (variants/candidates.toml,
// blocks_round: the rows it holds, columns a warp takes at once, groups a lane loads ahead per column, 0 by the
// type's unit, warps a block, the rows staged in shared memory or not) give the same bits too; _cfg runs one (rows: at most its own); _default_kernel names the kernel a round
// of `rows` rows on a layer of type `dtype` and N columns runs by default on a GPU of tuning table `tuning` whose own
// table is `own` (options.cuh's own_table: the rules a table marks as its GPU's own hold where it is that table),
// _default its dp4a configuration (-1 when the kernel is another).
void gemm_blocks_round_q8_kernel(int kernel, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                                 const Launch& L);
bool gemm_blocks_round_warps_takes(int dtype);
struct BlocksRoundConfig {
  int rows, columns, ahead, warps, staged, parts;
};
extern const BlocksRoundConfig kBlocksRoundConfigs[];
extern const int kBlocksRoundConfigCount;
void gemm_blocks_round_q8_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                              const Launch& L);
bool gemm_blocks_round_cfg_compiled(int dtype, int cfg);
bool gemm_blocks_round_kernel_compiled(int dtype, int kernel, int rows);
bool gemm_blocks_round_glu_compiled(int dtype, int cfg);
// A stack's n runs (2 or 3; their columns side by side in y) in one launch, the first run in configuration cfg;
// false, and nothing run, where their types are not compiled together (gemm_blocks_round_stack_compiled) or cfg not
// for stacks (only the configurations a rule gives the first run's type are).
bool gemm_blocks_round_stack_compiled(const int* dtype, int n);
bool gemm_blocks_round_q8_stack_cfg(int cfg, const BlockMat* W, int n, int K, float* y, int ldy, int rows,
                                    bool accumulate, const Launch& L);
int gemm_blocks_round_default(int tuning, int own, int dtype, int N, int rows);
int gemm_blocks_round_default_kernel(int tuning, int own, int dtype, int N, int rows);
// A round's GEMMs on several weights of one block type in one launch: run i's columns
// y[r ldy + n] = sum_k a(x)[r, k] W[n, k] over the rows of one of the launch's `inputs` staged inputs, each run into
// rows of its own.  The scratch holds the inputs as a round of inputs x rows rows, input g's row r the staged row
// g rows + r (each input's rows as blocks_stage or a producer in 8 bits leaves them: group_input).  A column is
// computed as its run's own launch computes it (gemm_blocks_staged on the input's rows: the same streams, order and
// tree), so its bits are that launch's.  One launch where the runs' block type is compiled for it, the rules for the
// type, the round's rows and the runs' columns together are not dp4a in windows and the kernel or dp4a configuration
// they give the group is compiled for the loaded code's architecture (gemm_blocks_round_group_takes), and the launch
// has room: the rules' kernel where the group has it (dp4a, the streams split among blocks), else the split kernel;
// a launch a run elsewhere.  A wide round's rows (17 and more): a part of them a launch (round_parts), the scratch
// holding the parts one after the other, each as a round of inputs x the part's rows (part p's row r of input g:
// the staged row inputs p.row0 + g p.rows + r - p.row0); a part of more than 16 rows the split kernel's launch
// where that kernel is compiled for the loaded code's architecture and the launch has room (a block's shared memory
// for its share of every input's rows, the scratch's partial sums).
struct RoundGroupRun {
  BlockMat W;          // [W.rows][K], its inputs in 8 bits (W.q8)
  int input = 0;       // which of the launch's inputs its rows are
  float* y = nullptr;  // its columns [rows][ldy]
  int ldy = 0;
};
// asked: the runs' weights were asked of L2 ahead (blocks_ahead), so the launch sends none of them before it waits
// for the kernel before it: loads of bytes still on their way would hold up that kernel's (the same bits either way).
void gemm_blocks_round_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L,
                             bool asked = false);
bool gemm_blocks_round_group_takes(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L);
// The block types whose runs one launch takes.
bool gemm_blocks_round_group_compiled(int dtype);
// Benchmarks and tests: the runs in one launch of the dp4a kernel in configuration cfg (rows: at most its own), or of
// the kernel that splits the streams among blocks (columns: the columns in the MMA's first operand, up to 8 rows).
// False, and nothing run: the type or the configuration is not compiled for groups (a configuration in windows is
// not), the configuration or the split kernel is not compiled for the loaded code's architecture, or the launch has
// no room (the split kernel's shared memory and partial sums).  The same bits.
bool gemm_blocks_round_group_cfg(int cfg, const RoundGroupRun* runs, int n, int inputs, int K, int rows,
                                 const Launch& L, bool asked = false);
bool gemm_blocks_round_group_split(bool columns, const RoundGroupRun* runs, int n, int inputs, int K, int rows,
                                   const Launch& L, bool asked = false);
struct BlocksConfig {
  int nt, nw, kw;  // tiles of 8 columns a warp; warps that share a window; runs of K at once
};
extern const BlocksConfig kBlocksConfigs[];
extern const int kBlocksConfigCount;
bool gemm_blocks_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
// The configuration `rows` rows of a layer of N columns run by default on a GPU of tuning table `tuning`.
int gemm_blocks_default(int tuning, int N, int rows);
// x[r] = W[tokens[r]] for r < rows: rows of a table of block weights (W: [vocab, H]), as float32.
void embed_blocks(const int* tokens, const BlockMat& W, int H, float* x, int rows, cudaStream_t st);
// out[r ld + c] = W[idx[r ld + c]] . x[r] for r < rows, c < count[r ld] (<= cap): dots of rows of a table of block
// weights (W: [vocab, K], its values as embed_blocks gives them) with rows of x, lanes over K 4 values at a time in
// order, then a fixed tree; idx, count and out at the same stride ld (elements).
void dots_blocks(const BlockMat& W, int K, const int* idx, const int* count, float* out, size_t ld, int cap,
                 const float* x, int ldx, int rows, cudaStream_t st, const Launch* L = nullptr);

}  // namespace flyx::cuda
