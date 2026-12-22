// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA kernels for the generic (untuned) path, as host-callable launchers.
//
// Conventions
//   * activations are float32 row-major [rows, n]; weights bf16 [N, K] row-major
//   * anything that changes between rounds (positions, anchor, ring slot, the
//     recurrent-state slot) is read on the device from DevParams, so a round
//     can be captured once in a CUDA graph and replayed
//   * every launcher takes the stream to enqueue on and never synchronizes
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

using bf16 = __nv_bfloat16;
// The K/V caches' element: binary16, llama.cpp's default. bf16 would keep 8 significant bits of
// each key and value where binary16 keeps 11; keys and values stay far inside binary16's range.
using kv16 = __half;

// Per-sequence values that rounds read and advance on the device.
struct DevParams {
  int position;      // tokens in the state
  int anchor;        // next input token (emitted, not yet processed)
  int round;         // rounds committed; the next round starts from slot flyx_round_slot(round)
  int stopped;
  int last_n;        // drafts accepted by the last round
  int last_slot;     // slot the last round started from
  int start;         // position at the start of the last round
  int noop;          // the last launched round did nothing (already stopped)
  unsigned long long seq_no;
  int rope_delta;    // scalar MRoPE offset for decode / text turns after multimodal prefill
  int oracle_len;
  int last_round;    // round index that started at last_slot (for replay slot indexing)
};

struct DevGen {
  float temperature;  // 0 = greedy (see ops/sampling/sampling.h)
  float top_p;
  int top_k;
  int mask;  // 1: row 0's choice is restricted to the bitmask passed to choose_rows
  unsigned long long seed;
  int n_stop;
  int stop[FLYX_MAX_STOP_IDS];
  int limit;         // stop once position >= limit (0 = none)
  int max_ctx;       // the sequence's length: stop when no round fits after (flyx_room)
  float presence;    // penalties on tokens the reply already has (ops/sampling/sampling.h); 0 = off
  float frequency;
  float accept_min_p;    // relaxed acceptance (flyx_gen_params; ops::relaxed_qualifies); 0 = off
  float accept_typical;
};

// The reply so far as the penalties count it: how often each token was
// chosen, and the tokens chosen at least once (so a pass touches those only).
struct Reply {
  int* count;   // [vocab], one count per occurrence in the reply
  int* seen;    // the distinct tokens, in the order they first appeared
  int* n_seen;  // [1]
};

constexpr int kRing = 8;  // device ring entries (more than rounds in flight)
static_assert(kRing > FLYX_MAX_IN_FLIGHT, "a round in flight writes an entry not yet read");

// Which recurrent-state slot a kernel uses.  kSlotNext: the slot the round in
// progress commits into (only for rounds that always accept all their rows).
enum SlotSel : int { kSlotCur = 0, kSlotLast = 1, kSlotAfterLast = 2, kSlotNext = 3 };
// When a round-path kernel does nothing: never; when P->noop (commit after a
// stopped round); when P->stopped (the pass of a round that will be a no-op:
// it must not write a ring slot the rewind window still holds).
enum SkipWhen : int { kSkipNever = 0, kSkipIfNoop = 1, kSkipIfStopped = 2 };
// Where a kernel takes its base position from.
enum PosSel : int { kPosPosition = 0, kPosStart = 1 };

// ---- what a launch needs besides its operands --------------------------------------------
// Choices the shapes do not settle: one set per loaded model (the backend's
// options), the defaults in tests and benchmarks.
enum AttnImpl : int { kAttnAuto = 0, kAttnSplit = 1, kAttnPerHead = 2 };
// The block types the staged packed expert dp4a GEMMs compile every configuration for (variants/candidates.toml,
// moe_dp4a; tools/codegen/gen_gemm_tables.py's MOE_DP4A_TYPES says the same): the other types the original tiles
// alone.  Also those cuda_bench and cuda_op_test exercise.
inline constexpr int kMoeDp4aTypes[] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ2_XXS,
                                        FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_Q4_K,
                                        FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_NVFP4};
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool has_moe_dp4a_variants(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ3_XXS:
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
// The selection's chunks: kStrataSelDefaultChunk pairs each by default (8192 positions; PER=8 registers/thread,
// zero spills), at most kStrataSelChunks chunks; past 1M positions a chunk grows up to kStrataSelChunk pairs
// (32/thread), so a session's context is at most kStrataSelChunk * kStrataSelChunks pairs (4M positions).
constexpr int kStrataSelChunk = 16384, kStrataSelDefaultChunk = 4096, kStrataSelChunks = 128;
// Every weight KernelOptions::warm can warm: its bits.
inline constexpr int kWarmAll = 1 | 2 | 4 | 16;
// The kernels NVFP4 experts take in rounds and in prompt passes of 16 rows or fewer (KernelOptions::moe_nvfp4_rounds,
// option moe_nvfp4_rounds): each its own arithmetic contract (numerics.md), never a tuning.
// The kernels' value is the one a load resolved (resolve_nvfp4_decode: q8 on an NVFP4 expert file unless given, else
// mma, the value here):
//   kNvfp4RoundsMma: bf16 inputs on the tensor cores, the prompt passes' kernel at every width;
//   kNvfp4RoundsVec: float32 inputs on the column-at-a-time vector kernels (k_moe_nvfp4_vec), an order the hybrid's
//                    CPU reproduces;
//   kNvfp4RoundsQ8:  the GGML rounds' 8-bit inputs on their dp4a tile over the planes (moe_blocks_nvfp4.cu: an exact
//                    integer sum a 16-value group, one fused multiply-add a group into a lane, the xor tree), the
//                    order of llama.cpp's MMVQ on GGML's NVFP4 and one a CPU reproduces with integer SIMD.
inline constexpr int kNvfp4RoundsMma = 0, kNvfp4RoundsVec = 1, kNvfp4RoundsQ8 = 2;
// The experts' and a dense SwiGLU MLP's activation in the 8-bit rounds' kernels (KernelOptions::moe_situ, option
// moe_situ): kSituFast tanhf and __expf; kSituExact situ_exact.h's sequence of rounded binary32 operations, which a
// CPU reproduces (the CPU path's GPU order, expert_cpu_order=gpu).  Another arithmetic contract, not a tuning.  A
// load resolves it with the rounds (resolve_nvfp4_decode: unless given, exact on an NVFP4 expert file under the q8
// rounds and on a dense Q4_K SwiGLU file, else fast).
inline constexpr int kSituFast = 0, kSituExact = 1;
// The most block rows of a group of drafting sequences whose kernels run together (DSpark in a round of several
// sequences, regions/batch_rel.cpp): the rows a launch of the drafter's projections takes with a row's own bits (the
// 1..16-row kernels).  A drafting sequence has two of them and more (its anchor's and a draft's), so a group has
// kDraftGroupSeqs sequences at most.
constexpr int kDraftGroupRows = 16;
constexpr int kDraftGroupSeqs = kDraftGroupRows / 2;
// A prompt pass's QSA attention at head dim 256 over FP8 caches (KernelOptions::qsa_union, option qsa_union): the
// BlockUnion kernel on the e4m3 tensor cores where its code is sm_90's or later, else the per-row kernels (auto, e4m3);
// on binary16 tensor cores on every GPU (f16); or never (off: every pass on the per-row kernels).  Other bits, not a
// tuning: measurement and tests.
inline constexpr int kQsaUnionAuto = -1, kQsaUnionOff = 0, kQsaUnionF16 = 1, kQsaUnionE4m3 = 2;
struct KernelOptions {
  int tuning = -1;            // GEMM tuning table (gemm_tuning_for), -1 = the defaults
  int tuning_arch = 0;        // the compute capability whose table `tuning` is where the GPU runs it as an
                              // architecture's (gemm_tuning_auto's arch_cc: a GPU no table names); 0: the GPU's own
                              // table, or the one the options name.  A table's rules that are its own GPU's
                              // measurements ([[rel_flash_block]]: own_table) hold only then
  bool row_gemms = false;     // every GEMM on the CUDA-core row path (debugging)
  int attention = kAttnAuto;  // kAttnSplit: no tensor-core prefill; kAttnPerHead: no KV-head grouping (and no FP8 K/V)
  bool pdl = false;           // programmatic dependent launch (launch_dependent); the backend: the GPU table's
                              // default (gemm_tuning_pdl) unless option pdl says
  int skinny_l1 = -1;         // the 1..16-row bf16 GEMM's (k_gemm_skinny's) preferred shared memory carveout, a
                              // launch's own (the same bits): 1 the least that keeps its blocks an SM, the rest of the
                              // SM's L1 / shared memory L1; 0 the driver's; -1 the tuning table's, its rule's for the
                              // shape and the row count (gemm_skinny_l1; an explicit configuration, gemm_skinny_cfg:
                              // the table's default, gemm_tuning_skinny_l1)
  bool gdn_round = true;      // a GDN layer's round in one kernel (up to 4 rows)
  bool gdn_round_cluster = true;  // ... that kernel in clusters of blocks on sm_90 and later (false: one CTA a head,
                                  // k_gdn_round_nocluster, the only one below sm_90; the same bits)
  bool stacks = true;         // a stack's run and the next of another block type in one round launch where compiled
                              // (gemm_blocks_staged_runs)
  bool round_glu = true;      // a round's GLU, act(gate) up, in its dp4a gate|up GEMM (gemm_blocks_round_glu_takes)
                              // or its NVFP4 one of 1..16 rows (gemm_fp4_glu_takes): the same bits
  int moe_tc = -1;            // measurement: bf16 experts' prefill GEMMs on this of kMoeBf16PassConfigs (kTcConfigs
                              // numbers; -1: moe_bf16_pass's default, the GPU table's: gemm_tuning_moe_bf16_k64)
  int moe_dp4a = -1;          // measurement: every packed expert dp4a GEMM of a type that compiles it in this
                              // configuration (moe_dp4a_name); -1: the tables' rules (moe_gate_up_dp4a)
  bool side_stream = true;    // a round's narrow GEMMs of a stack on the launch's side stream (gemm_blocks_staged_runs)
  int lora_lanes = 0;         // measurement: an adapter's second product with this many lanes an output (lora_lanes)
  bool lora_glu = true;       // the SwiGLU takes gate's and up's adapter products, for ranks of one lane (LoraGlu)
  bool log_shapes = false;    // the backend prints every GEMM shape once
  bool prefill_fp4 = false;   // NVFP4 weights in prefill GEMMs take NVFP4 activations (W4A4, sm_120a; gemm_w4a4):
                              // set from the model's weights (FLYX_ACT_NVFP4_BF16), not an option
  bool head_fp8 = false;      // the target's output head in FP8 (e4m3 per row; gemm_fp8_skinny)
  bool rows_mma = true;       // decode and verification attention on tensor cores, binary16 caches (attention_rows_mma)
  int rows_mma_from = 8192;   // ... for rows of this many keys or more (by the row's own position; fewer: float32)
  int rows_mma_parts = 0;     // ... q and p as this many binary16 parts (1 to 3; 0: kernel default -- 1 for dense
                              // attention_rows_mma at every head dim, 3 for QSA qsa_decode_tc_parts)
  bool rows_mma_q8 = false;   // ... over FP8 caches, q as e4m3 and the scores on FP8 tensor cores
  bool fp8_mma = false;       // FP8 tensor cores summing in float32 (sm_90 and later; not sm_89): set at load
  int act_group = 32;         // measurement: the staging kernels' 8-bit scale covers this many values (64, 128, 256:
                              // coarser scales, written into each group of 32; producers that round their own
                              // outputs keep 32, so run with fusion=0 and round_glu=0)
  int act_fp4 = 0;            // measurement: the staging kernels first round each value as an NVFP4 (1) or
                              // MXFP8 (2) activation
  int strata_denom = -1;      // strata attention refines one in this many pairs of positions a row (-1: 16 with a
                              // 2-bit copy, 64 with 3 or 4 bits), at least
  int strata_least = kv_storage::kStrataLeast;      // this many (StrataSel)
  int strata_recent = 0;      // ... and the last this many positions
  int strata_most = kv_storage::kStrataMost;      // ... and at most this many pairs (0: no bound), so the refinement stops growing with
                              // the context
  int strata_chunk = kStrataSelDefaultChunk;  // the selection's pairs a chunk (tests: small, for many chunks)
  int strata_hot = 2048;      // pairs a KV head strata attention keeps on the device of those it re-reads from host
                              // memory (a power of two; 0: none)
  int strata_from = -1;       // FLYX_KV_AUTO: the user's switch (backend option strata_from), above every layout's
                              // (-1: none given)
  int strata_grid = 0;        // the low-bit copy's grid (KvRef::grid)
  bool strata_mma = true;     // the copy's scan on tensor cores (false: the float32 kernel, for measurement)
  bool strata_cta2 = true;    // ... a 2-bit copy's of rows over two warps' columns or more on the CTA-packed kernel
                              // (head dims 128 and 256; false: a warp each), as 3 and 4 bits are.  Same bits
  bool stage_ahead = true;    // K/V in tiers: a cache's positions in host memory copied to its staging beside the
                              // layers before its attention, two stagings taking turns (flyx_seq::stage_begin)
  int stage_blocks = 4;       // ... by this many blocks (kv_stage): fewer leave the bus idle, more take SMs from the
                              // layers (63K tokens on the 27B, 30K in host memory, 5070 Ti: 2 blocks 41.2 tok/s,
                              // 3 45.6, 4 45.5, 8 42.6, 16 33.3, 32 28.2)
  int mtp_window = 4096;      // the MTP layer's draft steps read its last N positions exactly (0: its
                              // every position, the whole cache on the device), when the context is past 8 N
  int mtp_sink = 64;          // ... and its first N exactly, without a copy
  int mtp_copy = 2;           // ... and every position through a copy of this many bits (2 to 4; strata attention over
                              // the MTP layer's cache; 0: none, only the positions above)
  bool mtp_ring = true;       // ... which a ring of slots holds (false: a slot a position, for tests)
  bool dflash_ring = true;    // a sliding-window DFlash2 context cache as a ring of slots (false: flat, for tests)
  int stage_window = 16384;   // FLYX_KV_STRATA / AUTO: a staging's positions, a multiple of kFlashWindowAlign; a
                              // prefill whose keys go past them reads them a window at a time
  // Inkling-2 (the options' legacy environment spellings: backend.cpp's kEnvAliases).
  bool attn_round_lean = true; // a round's relative attention at head dim 128, three query heads a KV head and
                              // relative dim 16 (k_rel_round_gqa): the key loop without a test a key, two keys'
                              // logits summed abreast, the cache's slots stepped from key to key.  Same bits
  int attn_round_ctas = 0;    // ... the blocks a row's splits of one KV head are dealt over, 1 to the splits
                              // (kAttnRelMaxSplits); 0: by the row's kind, the launch's rows and the blocks the GPU
                              // runs at once (rel_round_ctas).  Same bits.  The op and e2e tests set both to hold
                              // every form of the kernel to the bits of the loop with its tests and a block a split
  int attn_round_far = 0;     // ... a row of a layer without a sliding window takes its key tiles of 32 keys that lie
                              // wholly beyond the bias extent on binary16 tensor cores (k_rel_round_far) where they
                              // number this many or more (the row's own position decides), and the float32 kernel
                              // the keys after them; 0: every key the float32 kernel.  Other bits for such a row,
                              // so 0 but on the GPUs whose own table names the tiles they were measured and their
                              // accuracy held with (gemm_tuning_attn_far; the backend, unless option attn_round_far
                              // says)
  int sc_cluster = 8;         // a fused sublayer's float4 row over a cluster of this many blocks, 4 or 8 (sm_90 and
                              // later, where the device fits it); 1: one block a row.  Same bits
  int loop_gate_outs = 0;     // loop_control: the outputs a block of its gate kernel takes, 1, 2 or 4; 0: by the
                              // launch's rows times its controllers where loop_gate_two or loop_gate_four names a
                              // count, else two for several controllers on four rows and more (loop_gate_outs()).
                              // Same bits
  int loop_gate_two = 0;      // the rows times controllers of a loop_control launch from which a gate block takes
  int loop_gate_four = 0;     // two outputs, and four (0: no count); the backend: the GPU's own table's
                              // (gemm_tuning_loop_gate)
  bool moe_vec = false;       // NVFP4 experts: float32 inputs and column-at-a-time vector kernels at every width,
                              // instead of bf16 inputs on tensor cores (another arithmetic contract, not a tuning)
  int moe_situ = kSituFast;   // the experts' and a dense SwiGLU MLP's activation in the 8-bit rounds and passes of
                              // 16 rows or fewer (moe_situ_exact, mlp_body_impl): tanhf and __expf, or the
                              // CPU-reproducible sequence (kSituExact)
  int moe_nvfp4_rounds = kNvfp4RoundsMma;  // NVFP4 experts in rounds and in passes of 16 rows or fewer: which kernels
                              // (kNvfp4Rounds*: moe_nvfp4_rounds_kind); longer prompt passes keep the
                              // tensor cores (moe_nvfp4).  Another arithmetic contract each, not a tuning
  bool moe_mmq = true;        // GGML block experts in prompt passes of more than 16 rows: 64-row tensor-core tiles, one
                              // float32 sum a K order (0: 16-row tiles with the rounds' 32-stream bits, where dense)
  int moe_nvfp4 = 2;          // NVFP4 experts in prompt passes of more than 16 rows: 1, the 16-row kernel over the
                              // whole pass (MoeScratch::group_rows), the rounds' bits; 0, its 256-row chunks, the same
                              // bits; 2 (the default), NVFP4 inputs (kMoeA4Terms FP4 terms) on the block-scaled FP4
                              // tensor cores where they run (moe_w4a4_supported: sm_120a), another arithmetic contract
                              // (numerics.md), else as 1
  bool moe_a4_half = false;   // ... 2 also where an expert's K ends inside a 128-value stage (K % 128 == 64), else bf16
                              // inputs there: on at load for gateless experts alone (resolve_nvfp4_decode)
  int moe_nvfp4_tile = 64;    // ... moe_nvfp4 1 (and 2 where its FP4 inputs do not run) on bf16 rows: tasks of this
                              // many rows an expert, 64 (k_moe_nvfp4_mma_wide) or 16 (k_moe_nvfp4_mma).  Same bits
  int warm = kWarmAll;        // rounds: L2 warming on the expert stream, a mask: the next MoE's router (1), loop
                              // controller (2), residual query and norm (4); the next attention's small weights
                              // (16).  0: none.  Same bits
  int expert_prefetch = 2;    // rounds that prefetch the next MoE's experts, guessed from the first row's mixed
                              // residual on the expert stream, once the attention's output projection is done: 0
                              // none, 1 rounds of 1 to 16 rows (a one-row round's guess below then stays out), 2
                              // rounds of 2 to 16 rows.  Where the boundary before the attention is not the fused
                              // one, a round of 2 to 16 rows guesses from the first row's residual before the mix
                              // and a one-row round does not guess.  Same bits
  int prefetch = 3;           // ... the planes they ask for (low 4 bits: gate|up codes 1, scales 2, down codes 4,
                              // scales 8); 0: none.  These planes and the requests' place were timed against the
                              // others on an RTX PRO 6000 Blackwell and an RTX 5090 (their tables' guess_experts and
                              // prefetch_experts).  Same bits
  int prefetch_k = 0;         // ... of the best-scored this many experts (0: top_k); the backend: the GPU's own
                              // table's where it says (gemm_tuning_prefetch_experts) unless option prefetch_k does.
                              // Same bits
  int guess = 5;              // a one-row round's guess, requested as its attention ends: the planes it prefetches
                              // (low 4 bits as prefetch's); 0: none.  Same bits
  int guess_k = 4;            // ... of the best-scored this many experts (0: all top_k); the backend: the GPU's own
                              // table's where it says (gemm_tuning_guess_experts) unless option guess_k does.  Same bits
  bool side_loop_msg = true;  // side stream (with side_stream): the loop messages beside the sublayer's mix
  bool side_companion = true; // ... a sink or tap projection beside the wide GEMM that shares its input
  bool side_kv = true;        // ... a sliding-window round's K and V projections beside the q path
  int round_wide = 16;        // a wide round's rows (17 and more) of a GEMM on packed weights with 8-bit inputs: the
                              // rows a launch takes, 16 (a launch of the rules' kernel every 16 rows, each reading
                              // the weights) or kRoundWideRows (the split kernel's launch, a slice of 16 rows an MMA:
                              // the weights read once); the backend: the GPU's own table's where it says
                              // (gemm_tuning_round_wide) unless option round_wide does.  Same bits
  int rel_wide_least = 0;     // a wide round's relative attention (rel_round_ctas): the least blocks it gives a row
                              // and KV head, as many as kRelRoundWaves waves of the blocks the GPU runs at once
                              // hold; 0: the rule of a round of 16 rows or fewer.  The backend and cuda_bench: the
                              // GPU's own table's (gemm_tuning_rel_round_wide_least).  Same bits
  bool attn_group = true;     // a round's relative attention block whose input projections are all packed with 8-bit
                              // inputs (q|gate|rel, sink, k, v, a global block's taps): each input's norm staged
                              // once and the projections in one launch (gemm_blocks_round_group).  Same bits
  int ahead_blocks = 0;       // the blocks of threads weights are asked of L2 from ahead of a launch (blocks_ahead:
                              // the input projections' of a block that attn_group takes, as the block starts), 0:
                              // none are asked; the backend: the GPU's own table's (gemm_tuning_ahead_blocks) unless
                              // option ahead_blocks says.  Same bits
  int index_prec = 2;         // materialized QSA group_keys precision: 0 = fp32, 1 = fp16, 2 = fp8 (IndexPrec)
  int qsa_union = kQsaUnionAuto;  // a prompt pass's QSA BlockUnion kernel and its tensor cores (kQsaUnion*)
  // Prompt-pass MoE options, each the same bits as without it (decode rounds untouched), on by default:
  bool moe_stage_once = true;  // CPU path's staged pass: a projection's inputs staged once for all its banks, and
                                // the stage buffer sized for a whole pass of cold 8-bit inputs
  bool moe_q8_fast = true;     // Q8_0 and Q5_0 experts' prompt MMQ: 64x128x64 tiles, 3-stage cp.async (Q8_0's codes
                                // read by a swizzled ldmatrix, Q5_0's blocks decoded by the lane that takes them);
                                // the weighted sums of the down pairs in float4
  bool moe_w4a4_fast = true;   // moe_nvfp4=2's input quantization (moe_quant_a4): one pass, values in registers,
                                // sm_120a e2m1x2 conversions
  bool moe_group_wide = true;   // a prompt pass's routed pairs grouped into expert tiles by 1024 threads, the
                                // experts' ids read once in one batch (group_tasks)
  bool moe_pairs_f16 = false;   // a prompt pass's MoE down pairs in binary16 where its expert kernels write them so
                                // (moe_down_pairs16): auto resolves to on for NVFP4 expert files and off for GGML-type
                                // MoE files (numerics.md, moe_pairs_f16)
  // Prompt-pass fusion and launch options, each the same bits as without it, on by default:
  bool norm_a4 = true;             // a block's input norm whose rows only W4A4 GEMMs read written in NVFP4 where they
                                   // read it (rmsnorm_nvfp4), not as float32 rows each GEMM rounds again
  bool prefill_proj_fuse = true;   // Inkling-2 prefill: LoopCtrl's normed concat and the MoE router's input written
                                   // in bf16 by their producers, float4 ShortConv and LoopCtrl apply
  bool attn_rb_stage = true;      // relative attention's prefill: a key tile's bias rows staged in shared memory
  bool attn_kv_prefetch = true;   // ... FP8 caches: the next key tile's rows read during this tile's compute
  int attn_gqa_block = -1;         // ... a block takes a key/value head's whole query group (each key tile read once):
                                   // 1 with 64 rows of each head where the bias rows fit (d_rel <= 32) and the pass
                                   // has more than 32 rows, else 32; 0 a head a block; -1 the block the GPU's table
                                   // gives the pass (rel_flash_block: 1 without a rule)
  bool attn_full_tiles = true;     // ... a warp's key tiles whose pairs are all in range and all or none biased: the
                                   // logits without a branch a pair
  bool attn_far_tiles = true;      // ... a global layer's key tiles beyond the bias extent on a kernel without the bias
                                   // (12 warps a block), its softmax state handed to the other (RelWindow::far_state)
  int attn_far_pairs = 0;          // ... in the passes whose rows times the keys their last row has beyond the bias
                                   // extent number this many or more (rel_far_pass); 0: in no pass.  The backend: the
                                   // GPU's own table's (gemm_tuning_attn_far) unless option attn_far_pairs says
  bool attn_prep_warp = true;      // ... its prep (clips, norms, K/V cache writes, at head dim 128 a low-bit copy of
                                   // up to 16 words on either grid): a warp a (row, head), no barriers
  bool attn_out_q8 = true;         // ... FP8 caches: the flash kernel writes the out projection's 8-bit rows
  bool attn_res_lean = true;       // Inkling-2 prompt passes: the Block Attention Residuals mixes of four queries in
                                   // a kernel that fits two blocks an SM
  bool loop_ctrl_up_fuse = true;   // Inkling-2 prompt passes: LoopCtrl's up projection and its apply in one kernel
  bool loop_ctrl_stack = true;     // ... a block's controllers together: their inputs normed once into bf16 planes,
                                   // their down projections in one launch
  bool proj_norm_q8 = true;        // ... its q (and global k, v) projections and their companions: the norm writes the
                                   // 8-bit rows both GEMMs read, staged once
  bool q8_tma = true;              // Q8_0 weights' prefill GEMM on 8-bit inputs: TMA-fed warp-specialized tiles
                                   // (sm_120a; gemm_q8_0_tma), else the configured k_gemm_blocks_q8
};
// Elements from one of the three bf16 planes a 1..16-row GEMM on rows of K values reads to the next, in a session's
// round set (launch.cu: the rule and what it was measured on).
size_t plane_gap(int K);
// scratch_bytes' and scratch_carve's planes_at: the 1..16-row GEMMs' three planes first, that many bytes into the
// scratch (a multiple of 256), plane_gap(K) apart (a session's round set: 0, or its tuning table's for an NVFP4 stack,
// gemm_tuning_nvfp4_planes_at), or, kPlanesStaged, among its round staging, one after the other (any other scratch).
constexpr size_t kPlanesStaged = ~size_t(0);
// Device scratch for GEMM inputs: the split activations of the 1..16-row
// GEMMs (three bf16 planes, plane()) and the bf16 rows of the prefill GEMMs.
// The backend owns it: each session one for its rounds, the model one for
// prefill passes; the kernels of one stream use it in turn.
constexpr int kQ8Tiles = 4096;  // tiles of a prefill GEMM in 8 bits whose runs of K can go side by side
constexpr size_t kRoundCounts = 4608;  // the zero-between-launches counters every scratch holds (Scratch::round_count)
struct Scratch {
  // The 1..16-row GEMMs' three planes, from `planes`: up to planes_rows rows of up to planes_k values each,
  // plane_gap(K) apart (a session's round set: lay_out), or planes_gap apart where it is set (the other scratches,
  // one plane after the other; cuda_bench planes, a spacing to time).  Every address in them comes from plane().
  bf16* planes = nullptr;
  int planes_rows = 0, planes_k = 0;
  size_t planes_gap = 0;
  // The i-th plane (0 the high parts, 1 the middle ones, 2 the low ones) of `rows` rows of K values, a row every K
  // values; aborts where the scratch holds no such rows (a sizing bug in the backend; `what`: the kernel that asked).
  bf16* plane(int i, int rows, int K, const char* what) const;
  bf16* abuf = nullptr;
  size_t abuf_cap = 0;
  // GEMMs on GGML block weights (gemm_blocks.cu): 1..16 rows as binary16 in pairs of rows (pairs_cap values),
  // and every row's scale; their prefill rows are binary16 in abuf, with the sums of each row's runs of 16
  // values [rows][K / 16].
  uint16_t* pairs = nullptr;
  size_t pairs_cap = 0;
  float* row_scale = nullptr;
  float* run_sums = nullptr;
  // ... or, with inputs in 8 bits (W.q8), the rows as int8 [rows][K] and a scale per 32 [rows][K / 32]; a
  // round's (q8_round_cap values: 16 rows of k_max, or what ScratchRoom::round_q8 asks for past that: a group launch's
  // inputs one after the other, gemm_blocks_round_group; a wide round's 17..FLYX_MAX_WIDE_ROWS rows, round_rows_from)
  // laid out for its kernel, with the scale times the sum of each
  // 16 integers [rows][K / 16].  Between GEMMs on the same stream, draft_pick's partitioned selector may reuse
  // q8 (up to q8_round_cap bytes) as temporary per-row candidate pool keys/indices.
  int8_t* q8 = nullptr;
  float* q8_scale = nullptr;
  float* q8_sums = nullptr;
  size_t q8_round_cap = 0;
  // A prefill GEMM in 8 bits whose runs of K go side by side (gemm_blocks.cu): each run's sums [runs][rows][N]
  // (q8_parts_cap floats), and a counter per tile of the output (kQ8Tiles), zero between GEMMs.
  float* q8_parts = nullptr;
  size_t q8_parts_cap = 0;
  int* q8_count = nullptr;
  // A round's GEMM in 8 bits whose streams are split among blocks of threads (k_round_blocks_split): each set's sums
  // a tile of 8 columns (round_parts_cap floats), and a counter per tile (round_count_cap), zero between launches.
  // k_rel_round_gqa and DIRECT_R1 k_moe_nvfp4_mma also share round_count as zero-between-launch combine counters, and
  // the NVFP4 experts' prompt tiles (k_moe_w4a4_tiles) its first two as their tile queue, zero between launches too.
  float* round_parts = nullptr;
  size_t round_parts_cap = 0;
  int* round_count = nullptr;
  size_t round_count_cap = 0;
  // The split schedule of the 1..16-row NVFP4 TMA GEMM (gemm_fp4_tma, Fp4Config::split): its tiles' chunk sums
  // (fp4_parts_cap floats, gemm_fp4_tma_split_floats), with round_count as the tiles' counters.  Apart from every
  // staging area (no union aliases it), and only where ScratchRoom::fp4_parts asks (a round set whose GPU's table
  // names a split configuration: gemm_tuning_nvfp4_split_floats); none on a side stream (side_scratch).
  float* fp4_parts = nullptr;
  size_t fp4_parts_cap = 0;
  // The same for a launch on a launch's side stream (side_scratch; kSideColumns a launch): two split launches at once
  // take sums and counters of their own.
  float* side_parts = nullptr;
  size_t side_parts_cap = 0;
  int* side_count = nullptr;
  size_t side_count_cap = 0;
  // A round's GLU written by its gate|up GEMM (Launch::glu): 8-bit rows laid out as a round's q8 (q8_glu_cap values,
  // 16 rows of the scratch's widest K whatever q8 holds; their scales and sums), which the down GEMM reads
  // (glu_inputs) while q8 is still the gate|up GEMM's input.
  int8_t* q8_glu = nullptr;
  float* q8_glu_scale = nullptr;
  float* q8_glu_sums = nullptr;
  size_t q8_glu_cap = 0;
  // The prefill rows in NVFP4 (gemm_w4a4): codes [rows][K/2], block scales [rows][K/16], row factors [rows].
  uint8_t *q4 = nullptr, *q4_scale = nullptr;
  float* q4_inv = nullptr;
  // The activated rows of gemm_glu_staged [rows][I], the input of gemm_on_glu (abuf holds the GEMM's input then).
  bf16* glu = nullptr;
  size_t glu_cap = 0;
  // With NVFP4 inputs (scratch_*'s f32_rows; KernelOptions::prefill_fp4): a prefill pass's rows in float32, where
  // fused producers leave them (split_out), abuf_cap values, which the W4A4 kernels round once; and
  // each activated row's largest |value| [rows], which the W4A4 gate|up GEMM leaves beside its bf16 rows in glu.
  float* af32 = nullptr;
  float* glu_amax = nullptr;
  // Whether the last gemm_glu_staged ran W4A4 (glu_amax holds its rows' maxima; host state of the launches).
  mutable bool glu_w4a4 = false;
  // Conditional decode-once prefill weight staging (gemm_blocks_decode_once.cu): decoded int8 codes [N][K]
  // and per-subblock float32 scales [N][K/kSub], allocated inside prefill workspace only when active.
  int8_t* w_stage_q8 = nullptr;
  float* w_stage_scale = nullptr;
  size_t w_stage_q8_cap = 0;
  size_t w_stage_scale_cap = 0;
  // Target-only scratch bounds for prefill dispatch predicates (Gate 4: a drafter's wider k_max or glu inflates
  // physical scratch without altering which kernels target blocks pick).  ~size_t(0): unrestricted.
  size_t pass_abuf_cap = ~size_t(0);
  size_t pass_reg_b_bytes = ~size_t(0);
  size_t pass_f32_tail_bytes = ~size_t(0);
  size_t dispatch_abuf_cap() const { return std::min(abuf_cap, pass_abuf_cap); }
  size_t dispatch_reg_b_bytes(uintptr_t lo, uintptr_t hi) const {
    return hi > lo ? std::min(size_t(hi - lo), pass_reg_b_bytes) : 0;
  }
  size_t dispatch_f32_tail_bytes(uintptr_t lo, uintptr_t hi) const {
    return hi > lo ? std::min(size_t(hi - lo), pass_f32_tail_bytes) : 0;
  }
};
// Scratch for passes of up to `rows` rows whose GEMMs have K <= k_max: its
// bytes, and its buffers carved from `bytes` of memory at a 256-byte boundary
// (one layout does both; memory too small is a bug and aborts).  q8_parts:
// room for the runs of K of prefill GEMMs in 8 bits side by side (else they
// take them in turn).  planes_at: where the 1..16-row GEMMs' planes lie (a
// session's round set's first, carved where its arena starts: build_seq).
// room: what the scratch holds beyond that, each by its name (ScratchRoom).
// scratch_carve() does no device work; scratch_in() also sets the tiles'
// counters to zero, which memory that starts zeroed already has.
struct ScratchRoom {
  // The values a round stages in 8 bits at most (Scratch::q8_round_cap), where that is more than 16 rows of k_max (a
  // group launch's inputs: gemm_blocks_round_group; a wide round's rows).
  size_t round_q8 = 0;
  // The rows a wide round's launch of the split kernel takes at once (kRoundWideRows at most; 0: none past 16): the
  // partial sums of that many rows (Scratch::round_parts_cap).
  int wide_rows = 0;
  // The floats of the NVFP4 TMA GEMM's split schedule (Scratch::fp4_parts; 0: none, every such GEMM whole tiles).
  size_t fp4_parts = 0;
};
size_t scratch_bytes(int rows, int k_max, bool q8_parts = true, bool f32_rows = false, bool need_glu = true,
                     bool need_q4 = true, size_t planes_at = kPlanesStaged, const ScratchRoom& room = {});
Scratch scratch_carve(void* mem, size_t bytes, int rows, int k_max, bool q8_parts = true, bool f32_rows = false,
                      bool need_glu = true, bool need_q4 = true, size_t planes_at = kPlanesStaged,
                      const ScratchRoom& room = {});
Scratch scratch_in(void* mem, size_t bytes, int rows, int k_max, bool q8_parts = true, bool f32_rows = false,
                   size_t planes_at = kPlanesStaged, const ScratchRoom& room = {});
// A round's gate|up rows gu [rows][ld] (gate columns 0..I-1, up I..2I-1): the GEMM that writes them also leaves
// act(gate) * up in 8 bits in its scratch (Scratch::q8_glu), the bits swiglu_split(..., q8) gives with that act.
struct RoundGlu {
  const float* gu;
  int ld, I;
  int act = FLYX_MOE_SWIGLU;  // the gate's activation, as swiglu's
  bool exact = false;         // moe_situ=exact: binary32 situ_exact::situ(g, u, 0, 0) matching CPU dense Q4_K MLP (0 ULP)
};
// A second stream a launch may fork work onto and join back from (a round's narrow GEMMs of a stack beside its wide
// one, gemm_blocks_staged_runs; a captured round's graph runs them as parallel branches), with its two events.
struct SideStream {
  cudaStream_t st = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
};
// The most columns a launch on the side stream takes (the split kernel's sums and counters there: Scratch::side_*).
constexpr int kSideColumns = 2048;
// Where a launch runs and what it may use: stream, scratch (only launchers
// that stage GEMM inputs need it), options (null: the defaults); glu: a round's
// gate|up GEMM on block weights that also writes the GLU (only where
// gemm_blocks_round_glu_takes says it can); side: a stream to fork onto (none: null).
struct Launch {
  cudaStream_t st = nullptr;
  const Scratch* scratch = nullptr;
  const KernelOptions* opt = nullptr;
  const RoundGlu* glu = nullptr;
  const SideStream* side = nullptr;
  // A round's rows (a sequence's own buffers): every row the bits of the 1..16-row kernels however many rows there
  // are (a wide lookup round's up to FLYX_MAX_WIDE_ROWS), never the prefill kernels'.
  bool round_rows = false;
  // A prompt pass's rows where its caller splits them into several calls, or calls them as pairs (a row a routed pair,
  // top_k 1), 0: the call's rows: a GGML block expert GEMM picks its kernel by the pass, so a split changes no row's
  // bits and a pass of 16 rows or fewer takes the rounds' kernels however many pairs (moe.cu's moe_mma_rows,
  // numerics class K).
  int pass_rows = 0;
  // A prompt pass's rows a fused norm left in the scratch in NVFP4 alone (rmsnorm_nvfp4 into q4, q4_scale and q4_inv;
  // nothing in af32): their K, 0 none.  The W4A4 GEMMs on staged rows (gemm_tc_staged, gemm_glu_staged,
  // gemm_staged_bf16) read those planes as they are instead of rounding af32; a launch that carries them to any other
  // reader of the staged rows (another K, weights that take no NVFP4 inputs here) aborts: it would read rows nobody
  // wrote.
  int a4_k = 0;
  // A gate|up GEMM's epilogue activation (gemm_glu_staged), as swiglu's.  The last member: a braced Launch names the
  // ones before it by place.
  int glu_act = FLYX_MOE_SWIGLU;
};
// The launch's options (the defaults when it has none).
const KernelOptions& opts(const Launch& L);
// The scratch whose 8-bit rows are the GLU a gate|up GEMM left (Launch::glu): the down GEMM's input.  Its
// q8_round_cap is those rows' room (Scratch::q8_glu_cap).
Scratch glu_inputs(const Scratch& s);
// The scratch of a launch on the side stream: the same rows, the split kernel's sums and counters of its own.
Scratch side_scratch(const Scratch& s);
// The scratch whose three planes (Scratch::plane) are `rows` rows of K values from `planes`, one plane after the other
// (3 rows K bf16 values): a down GEMM's input where gemm_fp4_glu left its high parts (an MLP's gate|up rows, free
// past it); the rest of s's buffers as they are.
Scratch planes_scratch(const Scratch& s, bf16* planes, int rows, int K);
// The scratch whose 8-bit rows are input `input` of a group's (gemm_blocks_round_group: `rows` rows of K values an
// input, one input after the other): what a launch of one run on those rows takes.
Scratch group_input(const Scratch& s, int input, int rows, int K);
// The scratch whose 8-bit rows are a round's from row `row0` on (rows of K values, one after the other): what a
// launch on some of a wide round's rows takes.
Scratch round_rows_from(const Scratch& s, size_t row0, int K);
// Both the current device and its kernel image support sm_90 instructions.
bool sm90_or_newer();
// Cache per-kernel cluster feasibility for KernelOptions::sc_cluster before a sequence captures its first round.
void prepare_sublayer_clusters(int cluster);

// y[r, n] (=|+=) sum_k x[r, k] * W[n, k].  K % 8 == 0.  Chooses CUDA-core or tensor-core path by rows: 1..16 the
// skinny kernel (gemm_rows where it does not fit, or with option row_gemms); more, the prefill kernels, or a round's
// rows (Launch::round_rows: a linear's bf16 weights, regions/linear.cpp) k_gemm_skinny_mt in three
// parts (up to kMtMostRows rows; else the 1..16-row choice 16 rows at a time).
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
// 64 (bf16 weights, K % 64 == 0) (gemm_prefill.cu)
constexpr int kTcConfigs = 8;
void gemm_tc(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int M, bool accumulate,
             const Launch& L, int cfg = -1);
void gemm_fp4_tc(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                 int ldy, int M, bool accumulate, const Launch& L, int cfg = -1);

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
// table and where it says none.  A launch's GPU asks by own_table.
int gemm_tuning_ahead_blocks(int tuning);
int gemm_tuning_expert_prefill(int tuning);
// The tile configuration gemm_w4a4 takes for a prompt pass of M rows on this table's GPU: 4 (the TMA pipeline) from
// its w4a4_tma_rows where K % 256 == 0, else -1 (gemm_w4a4's own choice).  Every configuration gives the same bits.
int gemm_w4a4_cfg(int tuning, int M, int K);
// Whether a Q8_0 prompt pass of `rows` rows on N x K weights takes the per-row INT8 TMA GEMM on this table's GPU (its
// [[i8_row_tma]] rules, any of them; without any from 512 rows): that path requantizes the weights per row on each call
// and rounds the rows otherwise than the Q8_0 kernels.
bool gemm_i8_row_takes(int tuning, int rows, int N, int K);
// Automatic prefill passes wider than the engine's own for a model of MXFP4 pass experts (mxfp4_pass_model) on the
// GPU of this table (its wide_prefill rules, inherited as a family): the rule an expert's rows of such a pass fall in
// (rows * top_k / n_experts on average), its passes' rows and the device memory the weights must leave for them, in
// bytes.  false: none.
bool gemm_tuning_wide_prefill(int tuning, int top_k, int n_experts, int* rows, uint64_t* free_bytes);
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
// The table whose own rules a launch's GPU takes (one GPU's measurements, which no table inherits and which a launch
// reads by the table): its tuning table, or -1, none, where the GPU runs that table as an architecture's
// (KernelOptions::tuning_arch).
inline int own_table(const KernelOptions& o) { return o.tuning_arch ? -1 : o.tuning; }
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
// The compute capability (major * 10 + minor, e.g. 80, 89, 120) the loaded device image was compiled for, or 0.
int compiled_arch();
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
// more, or a configuration it is not compiled for, 16 rows at a time.  For rounds of large trees (phase 2).  cfg:
// a 1..16-row configuration (tests), -1 the shape's for 9..16 rows.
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
// FP8 weights for the output head (opt-in, KernelOptions::head_fp8): Q [N, K]
// e4m3 codes, RS [N] = max|W[n]| / 448 (quantize_fp8_rows rounds to nearest).
void quantize_fp8_rows(const bf16* W, int N, int K, uint8_t* Q, float* RS, cudaStream_t st);
// gemm_fp8_skinny: 1..16 rows, K % 32 == 0. The sliced kernel reads only the bf16 high part of x.
__host__ __device__ constexpr bool gemm_fp8_skinny_rounds_input(int K) { return K % 256 == 0; }
void gemm_fp8_skinny(const float* x, int ldx, const uint8_t* W, const float* RS, int N, int K, float* y, int ldy,
                     int rows, bool accumulate, const Launch& L);
// ---- GGML block weights (GGUF files) packed on the device (gemm_blocks.cu) ----
// A [rows, K] weight of a GGML block type (flyx_dtype), K / values blocks a
// row: per block its payload (the file's block without the binary16 scales
// that lead or trail it, so its fields are aligned) and those scales as bits
// in a plane of their own; Q4_K's and Q5_K's fields are aligned in the file's
// block, which is their payload, its scales in it and no plane beside it.
// blocks_pack lays the file's blocks out that way.
struct BlockMat {
  const uint8_t* data = nullptr;    // [rows * K / values] payloads
  const uint16_t* scales = nullptr; // their binary16 scales (null where the payloads have them, blocks_layout's scales
                                    // 0, and on MXFP4 experts with MXFP8 inputs alone: e8)
  int dtype = 0;
  int rows = 0;
  bool q8 = false;                  // every pass takes its inputs in 8 bits (FLYX_ACT_Q8)
  bool bf16 = false;                // every pass takes its inputs in bf16 (FLYX_ACT_BF16; MXFP4 experts)
  bool mxfp8 = false;                 // ... in MXFP8 (FLYX_ACT_MXFP8; MXFP4 experts on sm_120a, moe_mxfp4_mxfp8.cu)
  bool mxfp8_q8 = false;              // MXFP8 in passes of more than FLYX_MAX_ROWS rows, 8 bits in the others
                                    // (FLYX_ACT_MXFP8_Q8)
  const uint8_t* e8 = nullptr;      // mxfp8, mxfp8_q8: the blocks' E8M0 exponents, rows of mxfp4_e8_pitch(K) bytes
                                    // (blocks_e8m0), which the MXFP8 kernels read (moe_mxfp4_mxfp8.cu)
};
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
// Whether a round of `rows` rows on a gate|up stack (runs W[0..n-1], 2 I columns) writes its GLU as well
// (Launch::glu): one row (decoding), 8-bit inputs, every run in a launch of its own whose rules run it on the dp4a
// kernel in a configuration compiled with the GLU (one part of the rows, at most kRoundGluRows of them, not in
// windows), where a block takes a group of 32 outputs' columns at a time.  KernelOptions::round_glu.
bool gemm_blocks_round_glu_takes(const BlockMat* W, int n, int rows, int I, const Launch& L);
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
// more, K a multiple of 64 (gemm_blocks_staged leaves to option q8_tma's kernel those it runs).  And on Q5_0 weights, K
// a multiple of 128, the shapes and rows the GPU's table names ([[q5_0_pass]]; none without).  k_gemm_blocks_q8's
// sums bit for bit (each block of 32 values of K an exact integer sum, fmaf'd in K's order, the shape's runs of K added
// onto y in order) on tiles of 128 x 128 that keep the tensor cores busier; the rows as blocks_stage(..., true) leaves
// them in the scratch.  For the tests, as gemm_blocks_q8_cfg's: mbar 1 the stages handed over by mbarriers (sm_90 on,
// refused below), 0 by a barrier a span, -1 the device's (mbarriers from sm_90 on); runs 0 the shape's
// (gemm_blocks_q8_runs), more that many (at most a run a window).  The same bits either way at the same runs.  bias (N
// values, or null): added onto y after the last run, add_bias's add.
bool gemm_q8_0_pass_takes(int tuning, const BlockMat& W, int K, int rows);
void gemm_q8_0_pass(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                    int mbar = -1, int runs = 0, const float* bias = nullptr);
// Decode-once + exact block-scaled int8 GEMM (gemm_blocks_decode_once.cu) for large prefill passes on MINS=0 GGML
// block weights (kSub=32: IQ3_XXS, IQ3_S, IQ4_XS, IQ2_XXS, IQ1_S; kSub=16: IQ2_S, IQ2_XS, Q3_K, IQ1_M): decodes the
// packed weight matrix once into Scratch::w_stage_q8 / w_stage_scale and multiplies with L2-swizzled 128x128 int8
// tensor-core tiles, producing k_gemm_blocks_q8's exact bits (0 bit diffs).
bool gemm_blocks_decode_once_supported(int dtype, int K);
int gemm_blocks_decode_once_min_rows(int tuning, int dtype, int N, int K);
bool gemm_blocks_decode_once_takes(int tuning, const BlockMat& W, int K, int rows, const Scratch* sc);
size_t gemm_blocks_decode_once_codes_bytes(int dtype, int N, int K);
size_t gemm_blocks_decode_once_scales_bytes(int dtype, int N, int K);
void gemm_blocks_decode_once(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                             int runs = 0, const float* bias = nullptr);
int gemm_blocks_q8_default(int tuning, int dtype, int N, int rows);
// A wide round's rows (17 to FLYX_MAX_WIDE_ROWS, Launch::round_rows) with inputs in 8 bits: blocks_stage stages them
// as a round's, one row after the other, where the scratch holds them (Scratch::q8_round_cap), and
// gemm_blocks_staged runs them a part a launch (round_parts: KernelOptions::round_wide rows a part, the last part
// the rest), a part of more than 16 rows the split kernel's launch with a slice of 16 rows an MMA (kRoundWideRows at
// most: the weights read once), a part of 16 rows or fewer by the rules.  Every row has the bits of a round of 1..16
// rows.  Where the type's kernel is not compiled for the loaded code's architecture (gemm_blocks_round_kernel_compiled:
// kernel 3 at these rows) or the launch has no room (a block's shared memory for its share of the rows, the scratch's
// partial sums), gemm_blocks_staged runs the part 16 rows a launch.
// gemm_tuning_round_wide: the rows a launch takes on the GPUs tuning table `tuning` names (the table's own
// blocks_round_wide, which no table inherits; 16 without a table or where it says none).  It is for the GPUs the
// table names: one that runs it as its architecture's table takes 16 (take_table_counts, backend.h).
constexpr int kRoundWideRows = 32;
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
int gemm_tuning_round_wide(int tuning);
// The least blocks a wide round's relative attention launch gives a row and KV head on the GPUs tuning table `tuning`
// names (the table's own rel_round_wide_least, which no table inherits: KernelOptions::rel_wide_least, rel_round_ctas
// in kernels/inkling2.cu); 0 without a table or where it says none: the rule of a round of 16 rows or fewer.  It is
// for the GPUs the table names (take_table_counts).
int gemm_tuning_rel_round_wide_least(int tuning);
// Rounds (1..16 rows) with inputs in 8 bits on rows staged by blocks_stage(..., true): kernel 0 dp4a, 1 the integer
// tensor cores with the rows in the MMA's first operand, 2 with the columns there (8 rows; more: kernel 1), 3 and 4
// the streams split among blocks of threads (rows, columns there), 5 among a block's warps (the types
// gemm_blocks_round_warps_takes; others run kernel 3); the same bits (gemm_blocks_staged picks by the rules).  The dp4a kernel's compiled configurations (variants/candidates.toml,
// blocks_round: the rows it holds, columns a warp takes at once, groups a lane loads ahead per column, 0 by the
// type's unit, warps a block, the rows staged in shared memory or not) give the same bits too; _cfg runs one (rows: at most its own); _default_kernel names the kernel a round
// of `rows` rows on a layer of type `dtype` and N columns runs by default on a GPU of tuning table `tuning`,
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
int gemm_blocks_round_default(int tuning, int dtype, int N, int rows);
int gemm_blocks_round_default_kernel(int tuning, int dtype, int N, int rows);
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
constexpr int kRoundGroupRuns = 6, kRoundGroupInputs = 3;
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

// Draft tokens from a two-stage head (draft_head.cu): a 1-bit copy of the
// head W [N][K] (K % 128 == 0, any width: the exact scores read a candidate's bf16 row 4096 values a pass) gives
// rough scores of every token, the kDraftCands best of a row are scored exactly against the bf16 rows of W,
// and their top k (high to low, the lowest index on ties) come out as idx
// [rows][k] and val [rows][k] (val may be null).  rough: scratch of rows x
// max(N, kDraftPickFloats) floats.  For drafts only: the target verifies every one.
// kDraftCandCap: the most candidates scored exactly (the kDraftCands best and their ties).
constexpr int kDraftCands = 256, kDraftPickFloats = 1025, kDraftCandCap = 512;
// The most candidates a row a selector walk takes (the draft head's exact candidates, a wide pick's, or topk_rows's).
constexpr int kWalkMax = 1024;
struct SignHead {
  uint32_t* bits = nullptr;  // word w of row n at sign_word_at: bit j set when weight 32 w + j >= +0
  bf16* scales = nullptr;    // scale g of row n at sign_scale_at: mean |w| of weights 64 g .. 64 g + 63
};
// Tiles of 256 rows x 128 weights, each a tile's rows one after another
// (whole tiles: allocate for N rounded up to 256 rows).
__host__ __device__ inline size_t sign_word_at(int n, int w, int K) {
  return ((size_t(n >> 8) * (K / 128) + (w >> 2)) * 256 + (n & 255)) * 4 + (w & 3);
}
__host__ __device__ inline size_t sign_scale_at(int n, int g, int K) {
  return ((size_t(n >> 8) * (K / 128) + (g >> 1)) * 256 + (n & 255)) * 2 + (g & 1);
}
size_t sign_head_bytes(int N, int K);  // bits and scales
void make_sign_head(const bf16* W, int N, int K, SignHead* h, cudaStream_t st);
// One row: float32 activations on CUDA cores; two rows and more: bf16 activations on tensor cores, a row's bits the
// same at any count; exact_1row: each of several rows the bits of a launch of its own (one row's).
void gemm_sign_rough(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                     const Launch& L, bool exact_1row = false);
// The rows as a launch of two and more scores them (bf16 activations on tensor cores), a launch of one row too: a
// row has the bits it has among several, whatever rows run with it.
void gemm_sign_rough_rows(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                          const Launch& L);
// y[r][n] += rough(x[r], h)[n] + (bias ? bias[n] : 0) for r < rows (x ldx apart, y ldy apart), L2-caching h for small
// tables reused across steps: each row the bits of a launch of its own, whatever rows run with it.
void gemm_sign_rough_add(const float* x, int ldx, const SignHead& h, const float* bias, int N, int K, float* y,
                         int ldy, int rows, const Launch& L);
// Shared two-stage candidate-set primitives over rough [rows][ld] (ld >= max(V, kDraftPickFloats)), a row's
// candidates laid out where its rough scores were ([cap] indices, [cap] exact scores, the count): select the `want`
// best per row with their ties (kDraftCands in kDraftCandCap; more in a wider layout, as draft_pick takes them),
// score survivors against any bf16 matrix (overwrite or accumulate + bias + softcap), combine a packed dots_blocks
// candidate vector + bias + softcap, and pick top-k with prob/margin.
void draft_select_cands(float* rough, int ld, int V, int rows, const Launch& L, int want = kDraftCands,
                        int cap = kDraftCandCap);
// How many of `rows` rows a caller gives draft_select_cands at a time so that every launch scans its rows spread
// over the GPU (the partitioned selector, which takes the rows the launch's scratch holds): `rows` where one launch
// takes them all, or where no launch is partitioned.  Any split selects the same candidates for a row.
int draft_select_rows(const Launch& L, int V, int rows);
// draft_pick from rough scores already in `rough` (rows x ld, ld >= max(V, kDraftPickFloats)): the `want` best of
// each row's V (and their ties, up to kDraftCandCap; want <= kDraftCands) scored exactly with the bf16 rows of W
// [V, K] against x, then their top k (draft_pick_topk).  EAGLE-4's candidate head, its rough scores low-rank.
void draft_pick_rough(const float* x, int ldx, const bf16* W, int V, int K, int rows, int want, int k, int* idx,
                      float* val, float* rough, const Launch& L, float* prob = nullptr, float* margin = nullptr);
void draft_score_bf16(const float* x, int ldx, const bf16* W, const float* bias, int K, int rows, float* rough, int ld,
                      bool accumulate, float softcap, cudaStream_t st, int cap = kDraftCandCap,
                      const Launch* L = nullptr);
void draft_combine_cands(const float* add, int ld_add, const float* bias, float softcap, int rows, float* rough, int ld,
                         cudaStream_t st, const Launch* L = nullptr);
void draft_pick_topk(float* rough, int ld, int rows, int k, int* idx, float* val, cudaStream_t st,
                     float* prob = nullptr, float* margin = nullptr, const DevParams* P = nullptr, int pos_add = 0,
                     const DevGen* G = nullptr, int cap = kDraftCandCap, const Launch* L = nullptr);
// A group of drafting sequences whose kernels run together, a launch of each for all of them (DSpark's draft steps;
// a round of several sequences: regions/batch_rel.cpp; kDraftGroupRows block rows, kDraftGroupSeqs sequences at
// most): each sequence's own values, an entry a sequence, which a launch takes by value.
struct DSparkSeq {
  const DevParams* P;  // its position, anchor and oracle
  const DevGen* G;     // its sampling parameters (a sampled draft's noise)
  const float* hring;  // its hidden ring
  const int* oracle;   // the test oracle's drafts by position
  int* drafts;         // its drafts, one a step
  float* prob;         // each draft's confidence and margin (null: not kept)
  float* margin;
};
struct DSparkSeqs {
  DSparkSeq e[kDraftGroupSeqs];
};
// draft_pick_topk's best candidate (k = 1) of `rows` rows, a row a sequence (row r: seqs.e[r]): chosen at that
// sequence's position + pos_add with its sampling parameters, into idx[r], its confidence and margin into the
// sequence's prob[at] and margin[at].  Each row what draft_pick_topk gives it as the one row of a launch.
void draft_pick_topk_seqs(float* rough, int ld, int rows, const DSparkSeqs& seqs, int pos_add, int at, int* idx,
                          cudaStream_t st);
// k past kDraftCands (a wide walk's, up to kWalkMax): that many candidates scored exactly, as far as the rows' room
// allows.
void draft_pick(const float* x, int ldx, const SignHead& h, const bf16* W, int V, int K, int rows, int k, int* idx,
                float* val, float* rough, const Launch& L, bool exact_1row = false, float* prob = nullptr,
                float* margin = nullptr);
// The same for a head of packed GGML blocks W [V][K] (any K % 128 == 0): its 1-bit copy made from its rows as
// float32 (embed_blocks, a run of rows n0 .. n0 + n - 1 at a time: W [n][K]), and the candidates of every row
// scored in float32 from the packed rows in one launch (dots_blocks).
void make_sign_head_rows(const float* W, int n0, int n, int K, SignHead* h, cudaStream_t st);
void draft_pick_blocks(const float* x, int ldx, const SignHead& h, const BlockMat& W, int V, int K, int rows, int k,
                       int* idx, float* val, float* rough, const Launch& L, bool exact_1row = false,
                       float* prob = nullptr, float* margin = nullptr);
// The same for an NVFP4 head (Q [V][K / 2], S [V][K / 16], RS [V], as gemm_fp4 reads it; K % 64 == 0): a row's
// values as float32 are e2m1 x e4m3 (exact) times its row scale, rounded once (embed_fp4: x[r] = W[tokens[r]], a
// thread per 16 values), its 1-bit copy made from those rows (make_sign_head_rows), and the candidates of every row
// scored from the packed rows in one launch (dots_fp4: out[r ld + c] = W[idx[r ld + c]] . x[r] for c < count[r ld],
// a warp a dot, lane l the 16-value groups l, l + 32, .. in order, then a fixed tree; x read 4 floats at a time where
// ldx % 4 == 0 and x is on 16 bytes, the same bits; a row's dots its own whatever rows the launch takes).
void embed_fp4(const int* tokens, const uint8_t* Q, const uint8_t* S, const float* RS, int K, float* x, int rows,
               cudaStream_t st);
void dots_fp4(const uint8_t* Q, const uint8_t* S, const float* RS, int K, const int* idx, const int* count, float* out,
              size_t ld, int cap, const float* x, int ldx, int rows, cudaStream_t st, const Launch* L = nullptr);
void draft_pick_fp4(const float* x, int ldx, const SignHead& h, const uint8_t* Q, const uint8_t* S, const float* RS,
                    int V, int K, int rows, int k, int* idx, float* val, float* rough, const Launch& L,
                    bool exact_1row = false, float* prob = nullptr, float* margin = nullptr);
// Tests: decode n words of 8 e2m1 codes into 4 bf16x2 each.
void fp4_decode_test(const uint32_t* in, uint32_t* out, int n, cudaStream_t st);

// y = x * rsqrt(mean(x^2) + eps) * (offset + w) per row.  y may be x (ldy == ldx: the rows normed in place); x and y
// do not overlap otherwise.
void rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st);
// The same of bf16 rows (a prefill pass's bf16 residual): the values of the float32 rows they convert to.
void rmsnorm(const bf16* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st);
// rmsnorm of 1..kDraftGroupRows rows picked from x (a group's drafts among its block rows): y's row r is the norm of
// x's row at[r] (host memory), rmsnorm's bits.
void rmsnorm_rows(const float* x, int ldx, const int* at, const float* w, float offset, float eps, float* y, int ldy,
                  int rows, int n, cudaStream_t st);

// x[r] = E[tokens[r]] for r < rows.
void embed(const int* tokens, const bf16* E, int H, float* x, int rows, cudaStream_t st);
void embed(const int* tokens, const bf16* E, int H, bf16* x, int rows, cudaStream_t st);  // bf16 rows, as they are
// tokens = [P.anchor, fill...] when fill >= 0, else [P.anchor, drafts[0..rows-1)]
void build_rows(const DevParams* P, const int* drafts, int fill, int* tokens, int rows, cudaStream_t st);

using kv_storage::PageGatherReq;
using kv_storage::tiered_device_bytes;
using kv_storage::tiered_device_positions;

struct PageGatherCtx {
  // Cold host K/V in ordinary pageable memory (VirtualAlloc / mmap; not page-locked).
  const uint8_t* k_page = nullptr;
  const uint8_t* v_page = nullptr;
  const float* ks_page = nullptr;
  const float* vs_page = nullptr;
  // Requests and bounce buffers have host and device views of the same mapped pinned allocation.
  PageGatherReq* req_host = nullptr;
  PageGatherReq* req_dev = nullptr;
  int32_t* miss_count_host = nullptr;
  int32_t* miss_count_dev = nullptr; // device counter copied to miss_count_host before the gather callback
  int32_t* miss_map = nullptr;       // device buffer [FLYX_MAX_ROWS][nkv][sel_stride]: bounce index or -1
  uint8_t* bounce_kv_host = nullptr;
  uint8_t* bounce_kv_dev = nullptr;
  float* bounce_scale_host = nullptr;
  float* bounce_scale_dev = nullptr;
  int nkv = 0, hd = 0;
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  int max_misses = 0;
  int cap = 0;
  int device_positions = 0;          // k_page/v_page/ks_page/vs_page start at position device_positions
};

// Descriptor for draining a pageable layer's newly committed rows from its GPU tail ring into a per-round-slot mapped
// pinned drain buffer at the end of a round (read_result copies them into pageable RAM on the host).
struct PageDrainLayer {
  const uint8_t *k = nullptr, *v = nullptr;
  const float *ks = nullptr, *vs = nullptr;
  uint8_t *drain_k = nullptr, *drain_v = nullptr;  // device pointer to [kRing][max_rows][row_bytes]
  float *drain_ks = nullptr, *drain_vs = nullptr;  // device pointer to [kRing][max_rows][nkv] (FP8/NVFP4 scaled caches)
  uint8_t *drain_k_host = nullptr, *drain_v_host = nullptr;
  float *drain_ks_host = nullptr, *drain_vs_host = nullptr;
  size_t row_bytes = 0;
  int nkv = 0, device_positions = 0, ring_base = 0, ring = 0;
  __host__ __device__ int slot_of(int pos) const {
    return ring <= 0 || pos < device_positions ? pos
                                               : ring_base + (pos - device_positions) % (ring - ring_base);
  }
};

struct KvRef {
  void* k = nullptr;
  void* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  // The low-bit copy strata attention reads (null: none): every position's K and V rotated by the
  // normalized Walsh-Hadamard transform and quantized uniformly to `bits` bits per position and head, `words` 32-bit
  // words of codes each, laid out as StrataLayout says, and its (lo, step) in binary16
  // ([cap][nkv]; the codes chosen on that grid): a code c stands for lo + (c + 1/2) step.
  uint32_t* kq = nullptr;
  uint32_t* vq = nullptr;
  __half2* kqs = nullptr;
  __half2* vqs = nullptr;
  int bits = 0, words = 0;
  // The copy's grid: 0 from the head's smallest to its largest value; 1 a step fitted to a normal distribution of
  // the head's mean and deviation (the rotated values are near one), the codes clamped at its ends.
  int grid = 0;
  // Pairs of positions in host memory strata attention re-read lately, kept on the device (null:
  // none): per KV head 2^hot_bits slots, a pair q in slot hot_slot(q); a slot's tag the pair it holds (-1: none), its
  // bytes [K, V][2 positions][row_bytes(1, hd, fmt)] (FP8/NVFP4 scaled caches and pageable layers), hot_claim the
  // winning pair * rows + row (kHotFree: none).
  // host_from: the first position in host memory.
  int32_t* hot_tag = nullptr;
  int32_t* hot_claim = nullptr;
  uint8_t* hot = nullptr;
  int hot_bits = 0;
  int host_from = INT32_MAX;
  // A cache of `ring` slots (the MTP layer's), its first `sink` positions in the first slots for good,
  // the others in turn in the rest; 0: a slot a position.
  int ring = 0, sink = 0;
  // FP8 scales where the positions are: ks and vs hold those of positions [0, scale_split), ks_far
  // and vs_far the others' (in host memory, or staged with the K/V); both indexed by position.  hot_scale: the scales
  // of the pairs kept on the device, [KV head][slot][K 2q, K 2q + 1, V 2q, V 2q + 1].
  float* ks_far = nullptr;
  float* vs_far = nullptr;
  int scale_split = INT32_MAX;
  float* hot_scale = nullptr;
  // Pageable host K/V layer (null for GPU / pinned host layers): cold positions [host_from, ring_lo) live in pageable
  // RAM and are gathered via a CUDA graph host node; positions >= ring_lo = max(host_from, (P_hot->pos - ring_safe) & ~1)
  // are live in the GPU tail ring (slot_of).
  PageGatherCtx* page_ctx = nullptr;
  int ring_safe = 0;
  // Optional gap slots skipped between `sink` and the tail ring start (1 when VMM `dev` is not a multiple of row
  // bytes so the first tail-ring slot never aliases the device VMM handle shared with the staged view).
  int ring_pad = 0;
  // A block drafter's binary16 cache: values past it saturate at +-65504 (kv16_of); the target's keep the rounding.
  bool saturate = false;
  // A pass's writes go to host memory too (K/V past the device part, a copy in host memory): the writer fences them
  // (host_writes_done) before it ends.
  bool host_writes = false;
  // Data-plane format when ks != nullptr: fp8 (default for legacy {k, v, ks, vs} initializers) or nvfp4.
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  __host__ __device__ bool scaled() const { return ks != nullptr; }
  __host__ __device__ bool nvfp4() const { return fmt == kv_storage::KvFormat::nvfp4; }
  __host__ __device__ bool fp8() const { return ks != nullptr && fmt != kv_storage::KvFormat::nvfp4; }
  __host__ __device__ kv_storage::KvFormat format() const {
    return nvfp4() ? kv_storage::KvFormat::nvfp4
                   : (ks != nullptr ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16);
  }
  __host__ __device__ static int nvfp4_row(int nkv, int hd) {
    return int(kv_storage::row_bytes(nkv, hd, kv_storage::KvFormat::nvfp4));
  }
  // Whether the low-bit copy has the compact layout (the strata kernels' Compact): head dim 256 at three bits in 24
  // words a position, the codes of dimensions 240 to 255 in the words' spare bits 15 and 31 (pack_strata_words).
  __host__ __device__ bool compact(int hd) const { return hd == 256 && bits == 3 && words == 24; }
  __host__ __device__ float* kscales(int pos) const { return pos < scale_split ? ks : ks_far; }
  __host__ __device__ float* vscales(int pos) const { return pos < scale_split ? vs : vs_far; }
  __host__ __device__ int slot_of(int pos) const {
    if (ring <= 0 || pos < sink) return pos;
    const int base = sink + ring_pad;
    return base + (pos - sink) % (ring - base);
  }
  // Fibonacci hashing: pairs near one another spread over the slots.
  __host__ __device__ int hot_slot(int q) const { return int((uint32_t(q) * 2654435761u) >> (32 - hot_bits)); }
};
constexpr int32_t kHotFree = 0x7f7f7f7f;  // a slot no pair claims (what a memset of 0x7f bytes leaves)

// The strata copy's layout, made for the tensor-core scan, whose warps decode their own fragments: a
// word holds pairs of codes as two 16-bit lanes (slot s of a word: the pair's first code at bit s bits, its second 16
// bits above), cph pairs a word, and 16 positions of a KV head keep their words together ([cap / 16][nkv][16 words])
// so that every word slot of a warp's 32 lanes is one 128-byte line.  K: the dims (2P, 2P + 1) are pair j = P / 4 of
// lane group t = P % 4 (lanes 4 g + t of an MMA's A fragment hold them, for keys g and g + 8 of 16); V: the dims
// (16 m + g, 16 m + g + 8) pair m of lane group g (the A fragment of V^T, keys 2 t, 2 t + 1, 2 t + 8, 2 t + 9).  A
// group's pairs fill words of its own; those left over share words, kgpw (vgpw) groups a word.
struct StrataLayout {
  int bits = 0, cph = 0, kown = 0, kleft = 0, kgpw = 1, ksh = 0, vown = 0, vleft = 0, vgpw = 1, vsh = 0;
  __host__ __device__ constexpr StrataLayout(int hd, int b) {
    bits = b;
    cph = 16 / b;
    kown = hd / 8 / cph;
    kleft = hd / 8 - kown * cph;
    kgpw = kleft ? cph / kleft : 1;
    ksh = kleft ? (4 + kgpw - 1) / kgpw : 0;
    vown = hd / 16 / cph;
    vleft = hd / 16 - vown * cph;
    vgpw = vleft ? cph / vleft : 1;
    vsh = vleft ? (8 + vgpw - 1) / vgpw : 0;
  }
  __host__ __device__ constexpr int kwords() const { return 4 * kown + ksh; }
  __host__ __device__ constexpr int vwords() const { return 8 * vown + vsh; }
  __host__ __device__ constexpr int words() const { return kwords() > vwords() ? kwords() : vwords(); }
  // K pair j of lane group t (V pair j of lane group g): the position's word w holding it, and its slot.
  __host__ __device__ constexpr void k_at(int t, int j, int* w, int* s) const {
    if (j < kown * cph) *w = t * kown + j / cph, *s = j % cph;
    else *w = 4 * kown + t / kgpw, *s = (t % kgpw) * kleft + (j - kown * cph);
  }
  __host__ __device__ constexpr void v_at(int g, int j, int* w, int* s) const {
    if (j < vown * cph) *w = g * vown + j / cph, *s = j % cph;
    else *w = 8 * vown + g / vgpw, *s = (g % vgpw) * vleft + (j - vown * cph);
  }
  // Word w of the position at p16 (0-15) of its 16, within their 16 words: K's own words in lane order, slot i of
  // keys g and g + 8 for lanes 4 g + t; V's for keys 2 t + e + 8 h.
  __host__ __device__ constexpr int k_index(int p16, int w) const {
    const int g = p16 & 7, h = p16 >> 3;
    if (w < 4 * kown) return ((w % kown) * 2 + h) * 32 + g * 4 + w / kown;
    return kown * 64 + (h * 8 + g) * ksh + (w - 4 * kown);
  }
  __host__ __device__ constexpr int v_index(int p16, int w) const {
    const int h = p16 >> 3, t = (p16 & 7) >> 1, e = p16 & 1;
    if (w < 8 * vown) return (((w % vown) * 2 + h) * 2 + e) * 32 + (w / vown) * 4 + t;
    return vown * 128 + ((h * 2 + e) * 4 + t) * vsh + (w - 8 * vown);
  }
  // Where dim d of the position at p16 is: its word's index among the 16 positions' words, and the code's shift.
  __host__ __device__ constexpr void k_code(int p16, int d, int* index, int* shift) const {
    int w = 0, s = 0;
    k_at((d >> 1) & 3, d >> 3, &w, &s);
    *index = k_index(p16, w);
    *shift = (d & 1) * 16 + s * bits;
  }
  __host__ __device__ constexpr void v_code(int p16, int d, int* index, int* shift) const {
    int w = 0, s = 0;
    v_at(d & 7, d >> 4, &w, &s);
    *index = v_index(p16, w);
    *shift = ((d >> 3) & 1) * 16 + s * bits;
  }
};
// The first word of position pos's 16 for KV head h; the positions a copy of cap positions takes (whole tiles of the
// scan's 32); and the positions whose words hold the first pos positions' (whole 16s).
__host__ __device__ inline size_t strata_words_at(int pos, int h, int nkv, int words) {
  return (size_t(pos >> 4) * nkv + h) * 16 * size_t(words);
}
__host__ __device__ inline int strata_positions(int cap) { return (cap + 31) / 32 * 32; }
__host__ __device__ inline int strata_span(int pos) { return (pos + 15) / 16 * 16; }
// How many pairs of positions a row's strata attention refines: one in `denom` of a row's pairs, at
// least `least`; every pair when that is all of them; none when denom is 0.  The row's own position decides it.
struct StrataSel {
  int denom = 128, least = kv_storage::kStrataLeast;
  int recent = 0;  // and the pairs of the last `recent` positions, whatever their scores
  int most = 0;    // at most this many pairs (0: no bound), so that the refinement stops growing with the context
  __host__ __device__ static int pairs(int positions) { return positions / 2 + (positions & 1); }
  // A full quota of recent pairs leaves no place for a scored pair (the MTP window).
  bool recent_only() const { return denom > 0 && most > 0 && most == pairs(recent) && least <= most; }
  __host__ __device__ int recent_pairs(int total) const {
    const int ng = pairs(total), r = pairs(recent);
    return r < ng ? r : ng;
  }
  __host__ __device__ int groups(int total) const {
    return kv_storage::strata_groups(total, denom, least, recent_pairs(total), most);
  }
};
// A sequence's scratch for strata attention: the scan's log-sum-exp per pair and query head ([rows][nh][lse_stride],
// binary16) and the pairs the selection picked ([rows][nkv][sel_stride], their number [rows][nkv]).
// The correction's slices: a row's selected positions split among this many blocks a KV head, their changes summed in
// order after ([rows][nkv][kStrataSlices][G][2 hd + 1] floats in `delta`).
constexpr int kStrataSlices = 16;
struct StrataScratch {
  __half* lse = nullptr;  // null for recent_only(): the selected pairs need no scores or candidate lists
  int* sel = nullptr;
  int* sel_n = nullptr;
  // When chunks > 1, each chunk's best pairs and their keys ([rows][nkv][chunks][sel_stride],
  // their number [rows][nkv][chunks]); unused (null) when chunks == 1 (direct-to-sel fast path).
  int* cand = nullptr;
  uint32_t* cand_key = nullptr;
  int* cand_n = nullptr;
  int chunks = 1;
  float* delta = nullptr;
  float* qr = nullptr;  // the rows' query vectors in the copy's basis ([rows][nh][hd])
  int lse_stride = 0, sel_stride = 0;
  StrataSel how;
};
// A round's draft tree (docs/design/tree-verification.md): row r (0 the anchor, r >= 1 draft r - 1) at depth[r],
// and the row of its ancestor at every depth, path[r][d] for d <= depth[r] (path[r][depth[r]] = r). n = 0: a chain
// (depth r, path d), which every kernel then runs as it runs a chain. accept_tree() writes the accepted path's rows
// taken[0 .. n_taken]; the compactions move them to rows 0 .. n_taken, so what runs after sees a chain.
// Up to FLYX_MAX_WIDE_ROWS rows (a wide round's).
struct TreeRows {
  int n;
  int depth[FLYX_MAX_WIDE_ROWS];
  unsigned char path[FLYX_MAX_WIDE_ROWS][FLYX_MAX_WIDE_ROWS];
  int taken[FLYX_MAX_WIDE_ROWS];
  int n_taken;
};
__host__ __device__ inline bool tree_on(const TreeRows* t) { return t != nullptr && t->n > 0; }
__host__ __device__ inline int tree_depth(const TreeRows* t, int r) { return tree_on(t) ? t->depth[r] : r; }
// The row of row r's ancestor at depth d.
__host__ __device__ inline int tree_row(const TreeRows* t, int r, int d) { return tree_on(t) ? t->path[r][d] : d; }
// Row r's key j of a round whose anchor is at position `base`: the slot it is read from (its ancestor's).
__host__ __device__ inline int tree_slot(const TreeRows* t, int r, int base, int j) {
  return tree_on(t) && j >= base ? base + t->path[r][j - base] : j;
}

// EAGLE-4's draft tree as it grows (kernels/eagle4.cu): node u (0 the round's anchor) its token, parent, depth, path
// score and K/V slot (-1: a leaf no step continued from; else its K/V and normed output at P->position - 1 + slot);
// every candidate a step scored is a node, the frontier (front[0 .. fn - 1], one depth, slots f0 ..) the best `beam`
// of them; the frontier's tokens and the two trees its step runs with (prep for attn_prep, att for attention, by
// slot); the node on the oracle's path, and the end of the trunk: the drafter's chain (each node's best child), kept in
// the frontier so that the tree's first drafts are its chain's.
// kEagleTrunk: the chain a tree's first drafts are (Model::block_drafts of a sequential drafter, 7)
constexpr int kEagleSlots = FLYX_MAX_WIDE_ROWS, kEagleNodes = 512, kEagleBeamMax = 8, kEagleTrunk = FLYX_SEQUENTIAL_TRUNK;
struct EagleTree {
  int n, f0, fn, oracle_node, trunk_node;
  int tok[kEagleNodes], parent[kEagleNodes], depth[kEagleNodes], slot[kEagleNodes];
  float score[kEagleNodes];
  bool on_trunk[kEagleNodes];  // the root and the chain's drafts after it (trunk_node the last)
  int front[kEagleBeamMax], tokbuf[kEagleBeamMax];
  TreeRows prep, att;
};
// The root's children (its kc best candidates: cand, val, prob as draft_pick_topk gives them; kc at least beam and
// min(kMtpCands, vocab)), the anchor its root: its `beam` best and the chain's draft (mtp_choose's, by G and the
// reply's counts); then the frontier's rows: hbuf [fn][H] its parents' normed outputs (gnode [slot][H]).
void eagle_tree_start(EagleTree* t, const DevParams* P, const DevGen* G, const int* reply_count, const int* oracle,
                      const int* anchor, const int* cand, const float* val, const float* prob, int kc, int beam,
                      int vocab, const float* gnode, float* hbuf, int H, cudaStream_t st);
// A step's children of the frontier (its rows' kc best candidates each, as the root's), the best `beam` and the
// trunk's the next frontier.
void eagle_tree_grow(EagleTree* t, const DevParams* P, const DevGen* G, const int* reply_count, const int* oracle,
                     const int* cand, const float* val, const float* prob, int kc, int beam, int vocab,
                     const float* gnode, float* hbuf, int H, cudaStream_t st);
// The round's `width` drafts and their tree (TreeRows) from the nodes, the chain's first `trunk` first.
void eagle_tree_finish(const EagleTree* t, int width, int trunk, int* drafts, TreeRows* tree, cudaStream_t st);

// The keys [ks, ke) that split `split` of `splits` gives a row attending to `total` keys: as many splits as its
// keys fill, kAttnMinSplitKeys or more each, starting on 32-key boundaries.  It depends on the row's own position
// only, so a row gets the same splits whatever rows a round has.
constexpr int kAttnMinSplitKeys = 128;
constexpr int kAttnCoresSplits = 32;  // the most of a grid's splits the float32 kernels use (the rest: empty partials)
__host__ __device__ inline int attn_split_used(int total, int splits) {  // the splits [0, used) a row's keys fill
  const int fill = (total + kAttnMinSplitKeys - 1) / kAttnMinSplitKeys;
  return splits < (fill > 1 ? fill : 1) ? splits : (fill > 1 ? fill : 1);
}
__host__ __device__ inline void attn_split_range(int total, int split, int splits, int* ks, int* ke) {
  const int used = attn_split_used(total, splits);
  const int chunk = ((total + used - 1) / used + 31) & ~31;
  *ks = total < split * chunk ? total : split * chunk;
  *ke = total < *ks + chunk ? total : *ks + chunk;
}
// Key splits of a round's attention (the partials' slots): the tensor-core kernel uses up to 64, the float32 ones up
// to kAttnCoresSplits (fewer at short contexts); a relative attention's round kernel its 48 and the 16 of its far
// key tiles after them (kRelRoundPartSplits).
constexpr int kRoundSplits = 64;
// A round's key splits for an attention layer of head dim hd over nkv K/V heads: kRoundSplits, but at head dim 512
// (Gemma 4's global layers: one to four K/V heads, up to a few GB of them a token at 200K keys) one wave of the rows
// kernel's blocks (one an SM there): the device's SMs over the K/V heads, at most kRoundSplitsWide.  64 left blocks of
// a nearly empty second wave (cuda_bench attn, RTX PRO 6000, 200K keys: four K/V heads 1263 -> 1502 GB/s with 47,
// one 826 -> 1322 with 128; RTX 5060 Ti, one at 4K keys: 47 -> 29 us a layer with 36).  Fixed per layer and device:
// a row's splits are its own keys' (attn_split_range), whatever rows its round has.
constexpr int kRoundSplitsWide = 128;
int round_splits(int hd, int nkv);
// The head dims every attention kernel takes (split, grouped, flash; binary16 or FP8 caches): 32, 64, 128 and 256.
// The backend refuses blocks with others at load (regions/plan.cpp), an attention block's 512 excepted.
bool attention_head_dim(int hd);
// The head dims an attention block (FLYX_BLOCK_ATTN) may have: attention_head_dim's, and 512 (Gemma 4's global
// layers) on binary16 caches, which no float32 grouped kernel takes: a prefill pass on the tensor-core kernel
// (attention_flash; a sliding window too, on a cache that keeps no first positions for good), a round's rows on
// attention_rows_mma from attention_rows_mma_from's keys and on the per-head kernel below them.
bool attention_block_head_dim(int hd);
// The keys from which attention_split runs a row on the tensor-core rows kernel (attention_rows_mma, where the options
// turn it on; sliding-window layers at head dim <= 256 switch at min(rows_mma_from, 512) active keys per row), by the
// row's own active key count: rows_mma_from on the shapes the float32 grouped kernel takes with G <= 8; at head dim
// 512, which none takes, min(rows_mma_from, 16384 / nh), the per-head kernel below (where the two cross:
// attention.cu); 0 (every row) on the others (including G = 16 at head dim 128, keeping k_attention_gqa<128, 16, 1>
// for rows_attention=cores).
int attention_rows_mma_from(const KernelOptions& opt, int nh, int nkv, int hd);
// Whether decode, verification and prefill can read an FP8 cache of this shape.
bool kv_fp8_supported(const KernelOptions& opt, int nh, int nkv, int hd);
// Whether decode, verification and prefill can read an NVFP4 cache of this shape.
bool kv_nvfp4_supported(const KernelOptions& opt, int nh, int nkv, int hd);

// YaRN rotary frequency scaling (ABI 77): active when factor > 1.0 (default: inactive / plain RoPE).
struct RopeYaRN {
  double factor = 0.0;
  int orig_ctx = 0;
  int truncate = 1;
  double beta_fast = 32.0;
  double beta_slow = 1.0;
  double attn_factor = 1.0;
  double ext_factor = 1.0;
  __host__ __device__ bool active() const { return factor > 1.0; }
  __host__ __device__ float mscale() const { return active() ? float(attn_factor) : 1.f; }
  bool operator==(const RopeYaRN& o) const {
    if (!active() && !o.active()) return true;
    return factor == o.factor && orig_ctx == o.orig_ctx && truncate == o.truncate &&
           beta_fast == o.beta_fast && beta_slow == o.beta_slow &&
           attn_factor == o.attn_factor && ext_factor == o.ext_factor;
  }
  static RopeYaRN from(const flyx_rope_yarn& y) {
    if (y.factor <= 1.0) return {};
    const double af = y.attn_factor > 0.0 ? y.attn_factor : (0.1 * std::log(y.factor) + 1.0);
    return {y.factor, y.orig_ctx, y.truncate, y.beta_fast > 0.0 ? y.beta_fast : 32.0,
            y.beta_slow > 0.0 ? y.beta_slow : 1.0, af, y.ext_factor};
  }
};

// 3D Multimodal RoPE (Qwen3.5/3.8 interleaved or contiguous sections): active when any sec[i] > 0.
// During multimodal prefill, pos_3d holds [rows, 3] device ints (t, h, w); during decode or pure-text
// passes, pos_3d is null and every axis uses scalar pos + P->rope_delta.
// Optional YaRN scaling rides alongside and applies to both 1D and 3D rotary passes when yarn.active().
struct MRoPE {
  int sec[3] = {0, 0, 0};
  int interleaved = 0;
  const int32_t* pos_3d = nullptr;
  RopeYaRN yarn{};
  __host__ __device__ bool active() const { return sec[0] > 0 || sec[1] > 0 || sec[2] > 0; }
};

struct PleWindow {
  float *win, *replay;
  size_t w_stride, r_stride;
};
void ple_hash(flyx_ple_block b, PleWindow w, const int* tokens, int* ids, int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st);
void ple_decode(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count, float* out, cudaStream_t st, float scale = 1.f);
void ple_gates(const float* key, const float* query, const float* value, int h, int streams, int rows, float* y, cudaStream_t st);
void ple_convolve(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, float* wide,
                  const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next,
                  int snap, int snap_rows, cudaStream_t st);
void ple_compact(PleWindow w, int channels, const DevParams* p, const TreeRows* tree, cudaStream_t st);

// QSA (qsa_*, indexed_attention): rows a tile scores and selects at once (kIndexTile, at most kIndexTileMax where the
// scores' buffer takes them), the splits of the decode attention, and the chunks of the 2-stage select (past
// kQsaSelectSplitMin groups).  A QSA cache (QsaCache) prepares and attends kQsaCacheTile rows of a tile at a time: its
// misses and the session's spill cells hold that many rows' groups.
constexpr int kIndexTile = 64;
constexpr int kIndexTileMax = 512;
constexpr size_t kQsaScoreBudget = 32ull << 20;
constexpr int kQsaCacheTile = 8;
constexpr int kQsaDecodeSplits = 32;
constexpr int kQsaSelectChunks = 32;
constexpr int kQsaSelectSplitMin = 16384;

// Full-capacity score tile: the most rows (at least FLYX_MAX_ROWS, at most kIndexTileMax) whose full-cap score rows
// fit within kQsaScoreBudget bytes.
inline int qsa_static_score_tile(int cap_stride) {
  const size_t row_bytes = size_t(std::max(1, cap_stride)) * sizeof(float);
  const size_t fit = kQsaScoreBudget / row_bytes;
  return std::clamp(int(std::min<size_t>(fit, size_t(kIndexTileMax))), FLYX_MAX_ROWS, kIndexTileMax);
}

struct QsaPassTiling {
  int stride = 1;       // score matrix row stride in floats
  int score_tile = 1;   // rows per qsa_score_and_select launch
  int attend_tile = 1;  // rows per qsa_selected_attention launch
};

// Size score_stride, score_tile, and attend_tile for a pass within the session's already-allocated index_scores_bytes
// and index_selected_cap. When dynamic_pos is false (CUDA graph capture / tree rounds, where device P->position varies
// across replays), keeps full-capacity stride and static_tile. When dynamic_pos is true (direct prefill pass at known
// host pos_end = position + rows), shrinks stride to the pass's actual group count (even-aligned when below cap_stride
// for 8-byte stores) so large-context sessions keep wide tiles at short/medium positions, while attend_tile stays up to
// selected_cap so qsa_selected_attention saturates SMs even when score_tile shrinks at very long contexts.
inline QsaPassTiling qsa_pass_tiling(int cap_stride, int static_tile, size_t scores_bytes, int selected_cap, int group,
                                     int pos_end, bool dynamic_pos) {
  const int cap_s = std::max(1, cap_stride);
  const int att = std::max(1, selected_cap > 0 ? selected_cap : std::max(1, static_tile));
  if (!dynamic_pos || group <= 0 || scores_bytes == 0) {
    return {cap_s, std::clamp(static_tile, 1, att), att};
  }
  const int need = std::max(1, std::max(0, pos_end) / group + 1);
  const int stride = std::min(cap_s, (need + 1) & ~1);
  const size_t row_bytes = size_t(stride) * sizeof(float);
  const int fit = int(std::min<size_t>(size_t(att), scores_bytes / row_bytes));
  return {stride, std::clamp(fit, 1, att), att};
}

enum IndexPrec : int { kIndexFp32 = 0, kIndexFp16 = 1, kIndexFp8 = 2 };

// Materialized QSA indexer state: completed groups [0..max_groups) hold pooled, normalized, rotated keys in `groups`
// (fp32, fp16, or e4m3 with per-group float32 `group_scales`); `raw` is a fixed-size ring (multiple of ix.group)
// holding raw unpooled keys + 3 rotary coords for the current incomplete group, active pass rows, tree drafts, and
// rollback window.
struct IndexCache {
  void* groups = nullptr;
  float* group_scales = nullptr;
  float* raw = nullptr;
  int raw_ring = 0;
  int max_groups = 0;
  int prec = kIndexFp32;
};

constexpr size_t qsa_select_scratch_bytes(int max_rows, int keep) {
  return size_t(max_rows) * kQsaSelectChunks * (size_t(keep) * (sizeof(float) + sizeof(int)) + sizeof(int));
}

// Whether QSA kernels take an indexer of `heads` heads of `dim` dims (dims at most 256).
bool index_fits(int heads, int dim);
struct SparseIndex {
  int dim, heads, group, keep, rot;
  double theta;
  MRoPE rope;
  const float *qn, *kn;
  float eps, offset;
};
// A QSA layer's K/V in host memory, read by selection (qsa_cache.cu): every position in page-locked host memory
// (host_k, host_v: [cap][nkv][hd] binary16 or e4m3; host_ks, host_vs: FP8 scales [cap][nkv], null for binary16), and
// on the device the KvRef the layer writes and its attention reads: positions [0, sink) whole, then `slots` slots of a
// group's positions each, then a ring of `tail` cells (KvRef::slot_of: ring = sink + slots * group + tail, ring_pad
// = slots * group).  map (group_to_slot, [cap / group + 1]): the cell of group g's first position where g is cached
// or below sink, -2 - its first cell in `spill` where the tile reads it there (no slot left: spill, the session's,
// holds a tile's groups past the slots, kQsaCacheTile * keep at most), else -1; owner and stamp a slot's group (-1:
// none) and the tile that last read it.  The ring holds a
// pass's rows, what qsa_flush has not yet copied to host memory, and before P->position as many positions as the rows
// of this pass and of a round before it (wide_rows) leave of its tail, less a group: a selected group from there on is
// read in the ring (`window`, when set, at most that many: an ablation).  trace (qsa_trace, null: none): per tile its
// first row's position and selected groups, trace_cap tiles round.
// QSA host store modes: auto (-1, resolves by qsa_store_resolve: q4_0 over a binary16 cache, exact over an FP8 or
// NVFP4 one), exact (0), sym4 (1, emulated: 32 values a scale, amax/7), q4_0 (2, packed: WHT + ggml Q4_0, 18 B per 32
// vals), k8v4 (3, packed: K native FP8 when kv_fp8 else INT8 64-val blocks, V packed WHT + Q4_0), nvfp4 (4, emulated:
// E2M1 codes, E4M3 scale per 16, K transformed).  The transform and formats follow Basalt's kv_q4 / kv_q8 / kv_fp4
// (docs/prior-art.md).
constexpr int kQsaStoreAuto = -1, kQsaStoreExact = 0, kQsaStoreSym4 = 1, kQsaStoreQ4_0 = 2, kQsaStoreK8V4 = 3,
              kQsaStoreNvfp4 = 4;
__host__ __device__ inline bool qsa_store_packed(int mode) {
  return mode == kQsaStoreQ4_0 || mode == kQsaStoreK8V4;
}
// auto: q4_0 over a binary16 cache (power-of-two head dims 32..256; exact otherwise); exact over FP8 and NVFP4 caches
// (over FP8, q4_0 or k8v4 added rounding past the owner's bar at 256K; NVFP4 is already 4-bit packed in host memory).
inline int qsa_store_resolve(int opt_mode, int hd, kv_storage::KvFormat fmt) {
  const bool valid_hd = hd >= 32 && hd <= 256 && (hd & (hd - 1)) == 0;
  if (opt_mode == kQsaStoreAuto)
    return valid_hd && fmt == kv_storage::KvFormat::binary16 ? kQsaStoreQ4_0 : kQsaStoreExact;
  return opt_mode;
}
__host__ __device__ inline int qsa_host_k_row(int mode, int nkv, int hd, kv_storage::KvFormat fmt) {
  if (mode == kQsaStoreQ4_0) return nkv * (hd / 32) * 18;
  if (mode == kQsaStoreK8V4) {
    if (fmt == kv_storage::KvFormat::fp8) return nkv * hd;
    const int blk = hd >= 64 ? 64 : hd;
    return nkv * (hd / blk) * (2 + blk);
  }
  return int(kv_storage::row_bytes(nkv, hd, fmt));
}
__host__ __device__ inline int qsa_host_v_row(int mode, int nkv, int hd, kv_storage::KvFormat fmt) {
  if (mode == kQsaStoreQ4_0 || mode == kQsaStoreK8V4) return nkv * (hd / 32) * 18;
  return int(kv_storage::row_bytes(nkv, hd, fmt));
}
// Reuse distances of a tile's groups that the cache keeps (not below sink, not in the ring's window): how many tiles
// since the group was last selected, in log2 buckets (bucket b: [2^b, 2^(b+1)) tiles), groups never selected before
// apart (cold); a round's tiles and a prompt pass's apart.  The working sets they give price the cache
// (qsa_round_bytes, qsa_prompt_bytes).
constexpr int kQsaReuseBuckets = 24;
struct QsaCtl {
  int hand, now, host_hi, n_miss, done;  // now: the tiles prepared
  int round;                             // the tile is a round's (a pass of at most wide_rows rows)
  int n_spill;                           // the tile's groups in spill
  // Groups found and missed (fetched into slots, or into spill: overflow); positions copied to host memory; of those,
  // the rounds' tiles and what they missed.
  unsigned long long hits, missed, overflow, flushed;
  unsigned long long round_tiles, round_missed, round_overflow;
  unsigned long long reuse[kQsaReuseBuckets], reuse_cold, reuse_n;
  unsigned long long prompt_reuse[kQsaReuseBuckets], prompt_cold, prompt_n, prompt_tiles, prompt_rows;
};
struct QsaCache {
  void *host_k = nullptr, *host_v = nullptr;
  float *host_ks = nullptr, *host_vs = nullptr;
  int *map = nullptr, *owner = nullptr, *stamp = nullptr;
  int* misses = nullptr;  // [kQsaCacheTile * keep]: a tile's missed groups, then their slots (placed)
  int* placed = nullptr;   // a miss's slot, or -2 - its group's place in spill
  KvRef spill;             // device cells, kQsaCacheTile * keep groups (null k: none)
  QsaCtl* ctl = nullptr;
  int sink = 0, slots = 0, group = 0, tail = 0, window = 0, keep = 0, wide_rows = 0;
  int protect = 0;  // tiles a slot read lately stays (0: the hand takes any slot this tile did not read)
  int nkv = 0, row = 0;            // bytes a position of device k (and of v)
  int host_k_row = 0, host_v_row = 0;  // bytes a position of host_k and host_v (packed when qsa_store_packed(host_store))
  int host_store = 0;    // qsa_host_store: query-relative exact window (p < sink || p >= q - exact_window exact; else rounded)
  int exact_window = 0;  // W = keep * group when host_store != 0 (0 when host_store == 0)
  int* trace = nullptr;
  int trace_cap = 0;
  int* last = nullptr;  // [cap / group + 1]: the tile that last selected group g (0: none), for the reuse distances
  __host__ __device__ bool packed_host() const { return qsa_store_packed(host_store); }
  // The positions before P->position the ring holds for reading in a pass writing `reach` rows past it.
  __host__ __device__ int ring_window(int reach) const {
    const int w = tail - (reach > wide_rows ? reach : wide_rows) - group;
    return window > 0 && window < w ? window : w;
  }
};
// Query-relative exact window for qsa_host_store (host_store == 0: disabled, zero extra work).
// When host_store != 0: for query at absolute position q attending to position p,
//   p < sink || p >= q - window  -> exact (device ring / sink),
//   sink <= p < q - window       -> store-rounded (cache slot / far spill, or on-the-fly rounded fallback).
// round_fallback: set when a narrow/round pass may attend to an uncached position in [sink, q - window)
// (e.g., rows > window - group + 1 on tiny models or direct calls without group_to_slot).
struct QsaExactWindow {
  int sink = 0;
  int window = 0;
  int host_store = 0;
  bool round_fallback = false;
};
// Before a pass writes (its rows take ring cells that positions before it may hold) or after (a prompt pass, whose
// rows are final): the positions [host_hi, P->position + add) from the device cells to host memory; a position below
// host_hi (a rewind) drops the cached groups from it on first.  host_hi is then P->position + add + coming: the
// `coming` positions past them the caller copies to host memory itself (flyx_seq::qsa_copy), ordered before anything
// reads them there.
void qsa_flush(const QsaCache& c, const KvRef& kv, const DevParams* p, int add, int coming, cudaStream_t st);
// Between a tile's selection and its attention: the groups its rows selected that neither sink nor the ring holds,
// into slots (from host memory), map updated (rows first .. first + n, n at most kQsaCacheTile, of a pass of `reach`
// rows past P->position; `selected` those rows').  With host_store != 0, fetches every selected group with any position
// in [sink, q - exact_window) (up to host_hi) into the cache slot or spill cell (decoding packed host_k/host_v when
// packed_host(), else rounding), leaving the exact device ring untouched.
void qsa_prepare(const QsaCache& c, const int* selected, int first, int n, int reach, const KvRef& kv,
                 const DevParams* p, const TreeRows* tree, cudaStream_t st);
// Outside a pass: positions [host_hi, committed) to host memory, then every cached group from `pos` on forgotten and
// host_hi = pos (a rewind, a restore, a snapshot loaded: position pos); `pos` 0 forgets every cached group.
void qsa_sync(const QsaCache& c, const KvRef& kv, int committed, int pos, cudaStream_t st);
// The map and the slots as allocated: no group cached, host_hi 0.
void qsa_init(const QsaCache& c, int groups, cudaStream_t st);
// Prefill staging map for groups covering [0, base): groups below `sink` map in place to device `kv` (g * group),
// groups from `sink` up to `base` map into the staged `far` buffer (-2 - (g * group - sink)).
void qsa_stage_map(int* map, int sink, int base, int group, cudaStream_t st);
// Apply qsa_store_round to staged prefill positions [pos_lo, pos_hi) in `dst` (at row `pos - c.sink`), reading
// in-place from `dst` when !from_ring or from `src_kv.slot_of(pos)` when from_ring (same-pass rows with R > W).
void qsa_stage_round(const QsaCache& c, const KvRef& dst, const KvRef& src_kv, int pos_lo, int pos_hi, bool from_ring,
                     cudaStream_t st);
// Encode exact GPU ring rows [pos_lo, pos_hi) into packed contiguous device staging buffers (enc_k / enc_v) for
// async D2H DMA on qsa_side.st.  For k8v4 + fp8, K is copied as native FP8 (only V is WHT+Q4_0 encoded).
void qsa_encode(const QsaCache& c, const KvRef& kv, void* enc_k, void* enc_v, int pos_lo, int pos_hi, cudaStream_t st);
// Decode `count` packed host rows staged on device (`src_k`, `src_v`) into `dst` starting at row `dst_row_off`
// (scales dst.ks/dst.vs already copied to dst when fp8).  When skip_k is true (k8v4 + fp8 where K was DMA'd directly
// into dst.k), only V is decoded.
void qsa_stage_decode(const QsaCache& c, const KvRef& dst, const void* src_k, const void* src_v, int dst_row_off,
                      int count, bool skip_k, cudaStream_t st);

// Stage 1: rotate indexer queries in `proj`, write raw keys into `cache.raw`, and (when not in a tree) materialize any
// newly completed groups into `cache.groups`.
void qsa_write_index(SparseIndex index, float* proj, IndexCache cache, int rows, const DevParams* p,
                     const TreeRows* tree, cudaStream_t st, const Launch* L = nullptr);
// Stage 2: score materialized `cache.groups` (and tree-crossing groups from `cache.raw`) for rows [first, first + n)
// and select top-`index.keep` groups into `selected[n, index.keep]` in ascending logical group order: the scores
// (qsa_score_groups: `scores[n, score_stride]`, a row's groups 0 .. its count - 1), then the select
// (qsa_select_groups, past kQsaSelectSplitMin groups in chunks where `select_scratch` takes them).
void qsa_score_groups(SparseIndex index, const float* proj, IndexCache cache, int first, int n, float* scores,
                      int score_stride, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                      bool prefill_tc = false, const Launch* L = nullptr);
void qsa_select_groups(SparseIndex index, const float* scores, int score_stride, int* selected, int first, int n,
                       const DevParams* p, const TreeRows* tree, cudaStream_t st, void* select_scratch = nullptr,
                       const Launch* L = nullptr);
void qsa_score_and_select(SparseIndex index, const float* proj, IndexCache cache, int first, int n, float* scores,
                          int score_stride, int* selected, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                          bool prefill_tc = false, void* select_scratch = nullptr, const Launch* L = nullptr);
// Stage 3: attend rows [first, first + n) over their selected groups and the trailing partial group (binary16 or FP8
// K/V; `selected` those rows').  Where a position is: a selected group's position before P->position, with
// `group_to_slot` (QsaCache::map; null: none), at group_to_slot[g] + pos % group in `kv` where that is >= 0 and at
// -2 - group_to_slot[g] + pos % group in `far` (QsaCache::spill) where it is <= -2; every other position (a group
// mapped -1, the rows' own, the trailing partial group, every position without a map) at kv.slot_of(tree_slot(pos)).
// With exact_win.host_store != 0: positions p < exact_win.sink or p >= q - exact_win.window read exact kv.slot_of;
// positions sink <= p < q - exact_win.window read store-rounded values from group_to_slot/far (or on-the-fly fallback).
// Which cells hold a position changes no bit of the output.  `part` (float32 split-K partials, `max_splits` at most)
// takes the decode / narrow kernel's splits for FLYX_MAX_ROWS rows; prefill_tc: the wide prompt pass's tensor-core
// kernel (no tree).  decode_tc_parts: the decode / narrow kernel on the tensor cores (KernelOptions::rows_mma) where
// qsa_decode_tc_parts takes the shape and exact_win.host_store is 0 (a rounded host store keeps the float32 kernel at
// every row count, its on-the-fly rounding the float32 kernel's alone), q and p in that many binary16 parts:
// 0 the float32 kernel, -1 the default (three parts, 33-bit precision), 1 to 3 that many (rows_attention_parts).
// Split-K partition count for QSA decode / narrow attention (depends only on keep, group, and max_splits).
int qsa_decode_splits(int keep, int group, int max_splits);
void qsa_selected_attention(SparseIndex index, const int* selected, const float* q, KvRef kv, int nh, int nkv, int hd,
                            const float* gate, int gate_stride, float* out, int first, int n, const DevParams* p,
                            const TreeRows* tree, cudaStream_t st, float* part = nullptr, int max_splits = 0,
                            bool prefill_tc = false, const int* group_to_slot = nullptr, KvRef far = {},
                            QsaExactWindow exact_win = {}, int decode_tc_parts = 0, const Launch* L = nullptr,
                            bool stage_q8 = false, int total_rows = 0);
// stage_q8 with prefill_tc (a prompt pass of more than FLYX_MAX_ROWS rows; L's act_group 32, no act_fp4): the rows
// [first, first + n) of an enclosing pass of eff_rows = total_rows > 0 ? total_rows : first + n rows also in 8 bits
// where split_out(*L, eff_rows, nh hd, true) puts them, k_stage_q8's bits (the BlockUnion kernel writes them in place
// of `out`, which is then scratch; the others write `out` and stage it).  Tiled callers (e.g. hosted-QSA kQsaCacheTile
// chunks or multi-tile qsa_stage) pass the enclosing pass's row count in total_rows so split_out selects pass layout.
// The binary16 parts the QSA decode / narrow tensor-core kernel takes q and p in for `decode_tc_parts` (as
// qsa_selected_attention's) at a shape: 1 to 3, or 0 where it runs the float32 kernel (more than 8 query heads a KV
// head, head dims other than 128 and 256).
int qsa_decode_tc_parts(int decode_tc_parts, int nh, int nkv, int hd);
// Stages 1-3: scores and selects in mini-tiles of `tile` rows into `selected[attend_tile, keep]`, then attends each
// `attend_tile` batch at once (defaulting `attend_tile` to `tile` when 0).  With `qsa` (a QSA layer's K/V in host
// memory): `kv` is the cache's cells, each batch's rows prepared (qsa_prepare) and attended kQsaCacheTile at a time,
// its groups found through qsa->map and qsa->spill.
void indexed_attention(SparseIndex index, float* proj, IndexCache cache, float* scores, int score_stride,
                       int* selected, const float* q, KvRef kv, int nh, int nkv, int hd, const float* gate,
                       int gate_stride, float* out, int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                       int tile = kIndexTile, float* part = nullptr, int max_splits = 0, bool prefill_tc = false,
                       void* select_scratch = nullptr, const QsaCache* qsa = nullptr, int decode_tc_parts = 0,
                       int attend_tile = 0, const Launch* L = nullptr, bool stage_q8 = false);
// Writes raw keys, materializes completed groups, and rotates queries for dense prefix rows (no tree).
void index_keys(SparseIndex index, float* proj, IndexCache cache, int rows, const DevParams* p, cudaStream_t st);
// Compacts accepted tree rows in `cache.raw` and materializes newly completed groups into `cache.groups`.
void compact_index(SparseIndex index, IndexCache cache, const DevParams* p, const TreeRows* tree, cudaStream_t st);

// Attention input prep for one projection output row block:
//   qkv rows: [q heads (nh*hd) | other (skip) | k (nkv*hd) | v (nkv*hd)] at the given column offsets.
//   q -> rmsnorm(q_norm) -> rope -> q_out [rows, nh, hd]
//   k -> rmsnorm(k_norm) -> rope -> Kc[pos], v -> Vc[pos]    (a block drafter's binary16 caches [cap, nkv, hd],
//   saturating: KvRef::saturate)
// A null q_norm or k_norm: no norm, the heads go to the rotary as projected (Llama).
// pos = base + pos_add + r, base from P (PosSel); rows at a negative position
// write no K/V.  Skipped entirely if skip_if_noop and P->noop.
void attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, kv16* Kc, kv16* Vc,
               cudaStream_t st, int pos_add = 0);
// strata_base: 16-aligned base slot subtracted from Strata output offsets (requires kv.ring == 0 and slot >= strata_base)
// so prefill can stage host-pinned Strata writes contiguously from offset 0 before flushing via cudaMemcpyAsync.
// tree: rotary positions by depth, K/V by row.
// rope_cs: no q, but the rows' rotary factors ([rows][hd]: each pair's cosine, then their sines) for the attention to
// make q itself (FlashForms::cs), where a pass's kernel takes the heads (more than 16 rows of nh + nkv <= 96 heads of
// 64 dims with no norm of q, k or v, rotated whole by a registered table (rope, or rope_register's) into a binary16
// cache with no low-bit copy; no tree or MRoPE): true then, else q in q_out as without it.
bool attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, KvRef kv, cudaStream_t st,
               int pos_add = 0, const TreeRows* tree = nullptr, int strata_base = 0, MRoPE mrope = {},
               const float* bias = nullptr,  // bias: added to the qkv row as read (at q_off, k_off, v_off: its layout)
               float* rope_cs = nullptr,
               float v_eps = 0.f,  // > 0: each head's v RMS-normed without a weight at this eps (Gemma 4)
               // rope: the pairs' factors [rot_dim / 2] in device memory where they are not rope_table's for theta,
               // rot_dim and mrope.yarn (proportional rotary's, Gemma 4: no YaRN beside it); null: rope_table's
               const double* rope = nullptr);
// The MTP layer's positions a draft step reads: its first src.sink positions and its last `window`,
// [max(0, q - window + 1), q] (q = P->position + pos_add), of src (where src.slot_of says), K, V and their scales,
// copied in order to dst's first rows; *P_out = *P but for the position at which an attention at pos_add reads
// exactly those rows.
void kv_window(const KvRef& src, const KvRef& dst, int nkv, int hd, int window, const DevParams* P, DevParams* P_out,
               int pos_add, cudaStream_t st);
// *P_out = *P with the position pos_add on: a kernel that reads P->position + row then reads a draft step's row.
void params_at(const DevParams* P, DevParams* P_out, int pos_add, cudaStream_t st);

// Attention of rows queries (q [rows, nh, hd]) against cached keys.
//   causal:  row r sees keys [0, base + r]           (base = P->position + pos_add)
//   else:    every row sees keys [0, base + extra)
//   window > 0: of those, row r only the keys j with |base + r - j| < window (a drafter's sliding window).
// out[r, h*hd + d] = softmax(q k^T * scale) v, times sigmoid(gate[r, h*hd + d]) if gate.
void attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
               int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
               float* partial, int splits, const Launch& L, int pos_add = 0, int window = 0, bool q8 = false);
// tree (rows <= FLYX_MAX_WIDE_ROWS, causal): row r at position base + its depth, its round's keys its ancestors'
// (TreeRows); never the prefill kernels.
// sinks [nh] (null: none): a logit per head in the denominator of each of its rows' softmax (gpt-oss).
// forms: what the prefill kernel for heads of 64 on binary16 caches reads and writes besides float32 (FlashForms),
// which a caller asks for where attention_takes_forms says a pass's causal rows run on it.
struct FlashForms {
  // cs set: q is the projection's rows (q's columns first, ld_q apart), from which the kernel makes q as attn_prep does
  // (q_bias added, each pair rotated by the row's factors that attn_prep left in cs: its rope_cs)
  const float* cs = nullptr;
  const float* q_bias = nullptr;
  int ld_q = 0;
  bool q8 = false;  // out null: the rows in 8 bits where split_out puts them, as blocks_stage rounds the float32 ones
};
void attention(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
               const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial, int splits,
               const Launch& L, int pos_add = 0, int window = 0, const TreeRows* tree = nullptr,
               const float* sinks = nullptr, FlashForms forms = {}, bool q8 = false);
// Whether attention() gives a pass's causal rows to the tensor-core prefill kernels: more rows than a round
// has (no Launch::round_rows), unless the options ask for the float32 kernel, of a shape attention_flash takes
// (attention_head_dim's head dims on binary16 or FP8 caches, 512 on binary16 ones; a sliding window, at every head
// dim, on binary16 caches that keep no first positions for good).  Those kernels write the out projection's input where
// split_out puts it (out null); a pass of more than 16 rows at head dim 512 that they do not take attention() runs 16
// rows at a time, into float32 rows alone (out given).
bool attention_flash_takes(const KvRef& kv, int hd, int rows, int window, const Launch& L);
bool attention_takes_forms(const KvRef& kv, int hd, int rows, int window, const Launch& L);
size_t attention_partial_floats(int rows, int nh, int hd, int splits);
// The inverse rotary frequencies of a (theta, rot_dim, yarn) tuple live in device memory, made once at load
// with the kernels' own rope_inv. attn_prep and draft_ctx_kv can read the same bits without recomputing
// them at launch. rope_table returns nullptr for an unregistered configuration.
void rope_register(double theta, int rot_dim, RopeYaRN yarn = {});
const double* rope_table(double theta, int rot_dim, RopeYaRN yarn = {});
// The two implementations attention() chooses from: float32 split-K over the
// keys (any shape; decode, verification, drafting), and tensor cores for
// causal prefill of more than 16 rows (head dims 32/64/128/256, and 512 on binary16 caches without a sliding window;
// q and the probabilities rounded to binary16 like the caches, fp32 accumulation).
// attention_flash returns false for a shape it does not take.
// Windowed split-K attention across staging windows [k_lo, k_hi) (k_lo a multiple of kFlashWindowAlign): carries the
// in-flight split's warp state across window boundaries (at most one split per (row, head) straddles any boundary) so
// pageable short prefills (rows <= FLYX_MAX_ROWS) reproduce single-pass attention_split bit-for-bit.  A launch has two
// boundaries: the split that began before k_lo reads what the launch before left, and the split that goes on past
// k_hi leaves its own.  Where a split ends inside the window these are two blocks of one launch, running in no
// order, so what is read (`carry`) and what is written (`state`) are two buffers, which the caller swaps from one
// launch to the next.
__host__ __device__ constexpr int kSplitStateFloats(int hd) { return 4 * (hd + 40); }
struct SplitWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;        // [rows][nh][kSplitStateFloats(hd)]: written by the split that goes on past k_hi
  const float* carry = nullptr;  // the same of the launch before, read by the split that began before k_lo (k_lo > 0)
  bool first = true, last = true;
};
void attention_split(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
                     int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out,
                     int ld_out, float* partial, int splits, const Launch& L, int pos_add = 0, int window = 0,
                     bool q8 = false);
void attention_split(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial,
                     int splits, const Launch& L, int pos_add = 0, int window = 0, const TreeRows* tree = nullptr,
                     const SplitWindow& sw = SplitWindow{}, const float* sinks = nullptr, bool q8 = false);
bool attention_flash(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, const Launch& L,
                     int pos_add = 0);
// attention_split's partials on tensor cores (binary16 and FP8 caches; KernelOptions::rows_mma) for the rows of `from`
// active keys or more (the others' partials untouched): q and p as binary16 parts, the same splits; window > 0 attends
// to keys j with |p - j| < window, reading physical slots key % kv.ring when kv.ring > 0 (requires sink == 0); false
// (nothing launched): a shape it does not take.
bool attention_rows_mma(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra,
                        float scale, const DevParams* P, float* partial, int splits, const Launch& L, int pos_add,
                        int from, const TreeRows* tree = nullptr, const SplitWindow& sw = SplitWindow{},
                        int window = 0);
// A prefill's attention a window of keys at a time: the keys [k_lo, k_hi) of each row's (k_lo a multiple
// of kFlashWindowAlign; kv need hold only those), carrying each (row, head)'s softmax state (its maximum, its four
// lanes' sums, its deferred FP8 value-scale exponent bit-cast in slot 5 for grouped FP8 kernels, and its output,
// kFlashStateFloats(hd) floats) in `state` from one window to the next: first, the state
// starts empty; last, the output is written, else the state.  The tiles are the ones a single pass takes, so the
// windows give its bits.  The default: every key, one pass.
constexpr int kFlashWindowAlign = 64;
__host__ __device__ constexpr int kFlashStateFloats(int hd) { return hd + 8; }
struct FlashWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;  // [rows][nh][kFlashStateFloats(hd)]
  bool first = true, last = true;
  bool history = false;  // Every key in the window precedes the first query.
  const float* sinks = nullptr;  // [nh]: attention()'s sinks, joining the last window's denominators
  // A sliding window (attention()'s window, binary16 caches): a query at p attends to keys (p - sliding, p], held in
  // a ring of `ring` slots (key p at p % ring; 0: at p; heads of 64: 64 slots or more).  Grouped binary16 prefill
  // (k_flash_gqa EXT) takes sliding windows and rings without sinks at head dims 128 and 256 when nh % (4 * nkv) == 0;
  // heads of 64 take k_flash_prefill_pipe; sinks and all other shapes take k_flash_prefill's EXT instance (two query
  // heads of a KV head a block where it packs them: the same bits).
  int sliding = 0, ring = 0;
};
// forms: FlashForms, on binary16 caches and heads of 64 alone (attention_takes_forms).
bool attention_flash(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                     const float* gate, int ld_gate, float* out, int ld_out, const Launch& L, int pos_add = 0,
                     const FlashWindow& win = FlashWindow{}, FlashForms forms = {});
// The FP8 24:4, HD 256 grouped kernel with 2, 3 or 6 query heads per block (tuner and bit tests).
bool attention_flash_gqa_cfg(int hb, const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                             const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, const Launch& L,
                             int pos_add = 0, const FlashWindow& win = FlashWindow{}, bool partial_history = false);
// The per-head prefill kernel (k_flash_prefill) whatever grouped kernel attention_flash would take the shape to, with
// `heads` query heads of a KV head a block: 1, or 2 (GQA packing: the tiles read once for both) where G >= 2 and the
// device has the packed block's shared memory (bit tests and cuda_bench flash_pack).  False (nothing launched): a shape
// or a packing it does not take (head dims 32 to 256, 64 on FP8 caches alone; no sliding window or ring on FP8 caches).
bool attention_flash_prefill_cfg(int heads, const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                                 const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
                                 const Launch& L, int pos_add = 0, const FlashWindow& win = FlashWindow{});
// Strata attention for a round's causal rows at P->position + r: the low-bit copy's attention for
// every position, each row's StrataScratch::how pairs most attended to replaced by the cache's own values (kv.k / kv.v,
// FP8 or binary16, in device or host memory).  The shapes strata_supported names; `partial` as attention_split's.
// Only the rows at position `from` or past it are written (the others are exact attention's).
// Optional relative-position bias table and per-query virtual sink for Strata attention (Inkling-2 Global layers).
struct RelStrata {
  const float* btab = nullptr;  // [rows, nh, extent] precomputed rel_bias @ r_q
  int extent = 0;               // bias table extent (dist >= extent adds 0)
  const float* sink = nullptr;  // [rows, ld_sink] per-query virtual sink logit
  int ld_sink = 0;
};
// A low-bit copy read a chunk of the scan's key splits at a time from device buffers (a copy in host memory: the
// session's copy ring, runtime/tiers.cpp): chunk c is splits [split[c], split[c + 1]) of the scan's
// strata_scan_splits(slots, ...), its codes and grids `view[c]` addressed by absolute position: positions from lo[c]
// (a multiple of 32; INT_MAX: none) to its splits' last key are there.  before(c) runs on the attention's stream
// before the chunk's scan is launched (the chunk's copy there), after(c) after it (its buffer free for another), and
// for the last chunk after the pairs refined: they read the codes and grids of positions from lo[n - 1] on in its view
// (a copy whole in one chunk: every pair's), the others' from `kv` (the home).  The scan's splits, their keys and
// their order are the copy whole's, and a pair's codes are the same wherever they are read, so are its bits (rule 4).
constexpr int kStrataMaxChunks = 64;
struct StrataChunks {
  struct View {
    uint32_t *kq = nullptr, *vq = nullptr;
    __half2 *kqs = nullptr, *vqs = nullptr;
  };
  int n = 0;
  int split[kStrataMaxChunks + 1] = {};
  int lo[kStrataMaxChunks] = {};
  View view[kStrataMaxChunks] = {};
  std::function<void(int)> before, after;
};
// The splits the scan of a round's strata attention takes of `slots`: the tensor-core scan all of them, the float32 one
// (KernelOptions::strata_mma false: measurement) kAttnCoresSplits at most.
inline int strata_scan_splits(int slots, bool mma) {
  return mma || slots < kAttnCoresSplits ? slots : kAttnCoresSplits;
}
void attention_strata(const float* q, KvRef kv, const StrataScratch& scratch, int nh, int nkv, int hd, int rows,
                      float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
                      float* partial, int slots, const Launch& L, int from = 0, cudaEvent_t second_ready = nullptr,
                      const DevParams* P_hot = nullptr, RelStrata rel = {}, const StrataChunks* chunks = nullptr);
bool strata_supported(int nh, int nkv, int hd, int bits);
int strata_words(int hd, int bits);  // 32-bit words of codes a position and head (StrataLayout)

// A timed probe's gate (runtime/startup_probe.cpp): `st` waits until the host writes nonzero to *open (mapped host
// memory), 2 s at most, so the work queued behind it runs back to back once the host has queued all of it.
void probe_gate(const int* open, cudaStream_t st);

// out = act(a) * b, a and b are column blocks of the same rows (act: an MLP block's, flyx_moe_act FLYX_MOE_SWIGLU
// for SiLU or FLYX_MOE_GELU_TANH for GELU's tanh form; device.cuh glu_act; exact: binary32 situ_exact::situ for
// FLYX_MOE_SWIGLU matching CPU dense Q4_K MLP at 0 ULP).  FLYX_MOE_RELU2: no gate, out = relu(a)^2 of the rows' one
// block (a gateless shared expert's).
void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, cudaStream_t st,
            int act = FLYX_MOE_SWIGLU, bool exact = false);
// x = (x + rmsnorm(y) (offset + w)) * scale (scale null: 1; on the device), n values of each of `rows` rows: a norm
// after a projection, before the residual add (Gemma's), and its layer scalar.
void norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
              const float* scale, int rows, int n, cudaStream_t st);
// x = (x + rmsnorm(y) (post_offset + post_w)) * scale (scale null: 1; on the device), then stages
// rmsnorm(x) (next_offset + next_w) for the next GEMM (as rmsnorm_split does; also non-null: float32 normed rows
// beside the staged ones; hi_only: for 1..16-row NVFP4 GEMMs that read plane 0 alone, omit planes 1 and 2).
// Bit-identical to norm_add followed by rmsnorm_split for every row count.
void norm_add_rmsnorm_split(float* x, int ldx, const float* y, int ldy, const float* post_w, float post_offset,
                            float post_eps, const float* scale, const float* next_w, float next_offset,
                            float next_eps, int rows, int n, const Launch& L, bool q8 = false, float* also = nullptr,
                            bool hi_only = false);
// x *= s, n values of each of `rows` rows, each the float32 product (none at s = 1): an embedding's scale; on a Launch,
// launched after the kernel before it (launch_dependent), an adapter's (lora_down's) on its GEMM's product.
void scale_rows(float* x, int ld, int n, float s, int rows, cudaStream_t st);
void scale_rows(float* x, int ld, int n, float s, int rows, const Launch& L);
// Gemma 4's per-layer inputs (E2B, E4B, ABI 91): over each of a row's `layers` dim-wide slices, pli = (rmsnorm(y)
// (offset + w) + pli * table_scale) * mix, y the row's projection already scaled, pli its table row (in place).
void per_layer_inputs(const float* y, int ldy, float* pli, int ldp, int layers, int dim, const float* w, float offset,
                      float eps, float table_scale, float mix, int rows, cudaStream_t st);
// Gemma 4's clustered assistant head (E2B / E4B, ABI 91): the tokens of a row's top_k clusters into cand ([top_k *
// per], cluster by cluster as ranked; order: each cluster's per tokens, int32); out[i] = W[rows[i]] . x (bf16 rows,
// H wide; a warp a row, lane-strided products in ascending k, a xor tree); out[i] = ids[pos[i]].
void cluster_candidates(const int* clusters, int top_k, const int* order, int per, int* cand, cudaStream_t st);
void gather_logits(const bf16* W, int H, const int* rows, int n, const float* x, float* out, cudaStream_t st);
void map_ids(const int* pos, const int* ids, int n, int* out, cudaStream_t st);
// g = act(g) * p, dim values a row (act as swiglu's): an MLP's per-layer gate over its layer's input.
void per_layer_gate(float* g, int ldg, const float* p, int ldp, int dim, int act, int rows, cudaStream_t st);
// Each of n values of `rows` rows x [rows][ld] rounded to bf16 in place (the generic regions' rows where a fused
// producer keeps bf16 ones: prefill_rows_bf16, layers.cpp); add_rows_bf16: x + y first, the float32 sum rounded
// once (a bf16 residual's add, as gemm_staged_bf16's accumulate makes it).
void round_rows_bf16(float* x, int ld, int n, int rows, cudaStream_t st);
void add_rows_bf16(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st);

struct MoeScratch;
void hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain,
             int rows, int streams, int hidden, cudaStream_t st, float* wide_copy = nullptr);
void hc_down_silu(float* x, int64_t elements, int streams, cudaStream_t st);
// Split stacked [down (rank) | inject (streams)] rows [rows, ld_src] into act[r, k] = silu(src[r, k] / streams)
// and inject[r, c] = src[r, rank + c] (inject may be null to discard it in FLYX_HC_COLLAPSE).
void hc_down_silu_split(const float* src, int ld_src, float* act, float* inject, int rows, int rank, int streams,
                        cudaStream_t st);
// Per-stream RMSNorm over [rows, streams, hidden] in one launch (bit-identical to `streams` rmsnorm calls).
void hc_rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                int streams, int hidden, cudaStream_t st);
// Optional HC scatter (wide += (2 / (1 + exp(-inject / streams))) * x_scat; wide_copy if non-null) fused with
// per-stream RMSNorm -> hc_norm [rows, streams * hidden], optionally staging into L.scratch (stage, q8) beside it.
// hc_norm may be null where stage is set (the staged rows alone).  inv_rms_out (or null): each (row, stream)'s
// 1 / rms [rows][streams], from which gemm_q8_0_tma_hc_mix recomputes hc_norm's values bit for bit.
void hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w,
                        float offset, float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L,
                        bool stage = false, bool q8 = false, float* inv_rms_out = nullptr);
// Fused MoE routed slot weighted sum + scalar-gated shared expert add + HC scatter (safe in-place when x == moe_input):
// updates both x and wide (and optional wide_copy), bit-identical to moe_sum_slots_shared + hc_rows(FLYX_HC_SCATTER).
void hc_moe_scatter(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                    const float* shared_router, const float* shared_expert, float* x, const float* inject, float* wide,
                    float* wide_copy, int rows, int streams, int hidden, const Launch& L);
// Fused MoE routed slot weighted sum + scalar-gated shared expert add + HC scatter + per-stream RMSNorm (optional
// Q8 staging, wide_copy, inv_rms_out) for decode rounds (hidden <= 2048, hidden % 4 == 0, top_k <= kMoeRouteMaxTopK):
// eliminates the rv.b.x global write/4x-read round-trip and is bit-identical to moe_sum_slots_shared +
// hc_scatter_rmsnorm.
void hc_moe_scatter_rmsnorm(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                            const float* shared_router, const float* shared_expert, const float* inject, float* wide,
                            float* wide_copy, const float* w, float offset, float eps, float* hc_norm, int rows,
                            int streams, int hidden, const Launch& L, bool stage = false, bool q8 = false,
                            float* inv_rms_out = nullptr);
// Fused Q8_0 HC down-projection + scaled SiLU(v / streams) + optional inject projection (stacked Q8_0, separate
// Q8_0, or BF16 reading float32 hc_norm) for 1..16 rows (W = streams * hidden multiple of 32).  Reads pre-staged
// Q8_0 activations from L.scratch (written by hc_scatter_rmsnorm or blocks_stage).
void hc_down_silu_q8(const BlockMat& down_q8, const BlockMat* inject_q8, const bf16* inject_bf16, const float* hc_norm,
                     float* act, float* inject_out, int rows, int streams, int hidden, int rank, const Launch& L);
// Fused HC up-projection + sigmoid mix + optional next-layer input staging for 1..16 rows (rank <= 1024):
//   x[r, i] = (1 / streams) * sum_c hc_norm[r, c*H + i] / (1 + exp(-dot(up_w[c*H + i], act[r]))).
// Optionally stages x into L.scratch (stage_lin, stage_q8) and/or moe_sc (contiguous Q8 for experts).
void hc_up_mix(const float* act, const bf16* up_w, const float* hc_norm, float* x, int rows, int streams, int hidden,
               int rank, const Launch& L, bool stage_lin = false, bool stage_q8 = false,
               const MoeScratch* moe_sc = nullptr, bool moe_mins = false);
// Q8_0 variant of hc_up_mix (up_q8.dtype == FLYX_DT_GGML_Q8_0, rank % 32 == 0): quantizes act rows to Q8_0 in shared
// memory and evaluates up-projection via dp4a before sigmoid stream mixing and optional next-layer input staging.
void hc_up_mix_q8(const float* act, const BlockMat& up_q8, const float* hc_norm, float* x, int rows, int streams,
                  int hidden, int rank, const Launch& L, bool stage_lin = false, bool stage_q8 = false,
                  const MoeScratch* moe_sc = nullptr, bool moe_mins = false);
// x (or base) + sigmoid(input . router) expert a row; router null: the expert's rows added as they are
void shared_expert_add(float* x, const float* input, const float* router, const float* expert, int rows, int hidden,
                       cudaStream_t st, const float* base = nullptr, const Launch* L = nullptr);

// ---- gated delta net ------------------------------------------------------------
// Mamba-2's mixer (flyx_gdn_rule FLYX_GDN_RULE_SSM) runs on the same launchers, dims and buffers with ssm set: nk its
// groups, nv its heads, dk its state size; the conv's channels v | k | q (x | B | C) with bufs.conv_b, gdn_prep the
// gates alone (beta: dt; a unread), gdn_conv_prep the fused conv+gates (k_ssm_conv_gates), gdn_chunk the TF32
// tensor-core chunked SSD prefill (dk in {64, 128}, dv % 32 == 0), gdn_recur the scalar recurrence with bufs.D,
// gdn_round the sm_90+ cluster-CS fused round (k_ssm_round), ssm_round_recur the universal sm_80+ fused conv+gates+
// recur round, and gdn_gated_norm the gate then the group norm (w [nv dv]).  The bf16-only o16/all16 paths take none.
struct GdnDims {
  int nk, nv, dk, dv, ck;   // heads, head dims, conv kernel
  int tiled = 0;            // how value heads map to key heads (flyx_gdn_head_order)
  int sigmoid_output = 0;
  int ssm = 0;              // flyx_gdn_rule
  __host__ __device__ int C() const { return 2 * nk * dk + nv * dv; }
  __host__ __device__ int rep() const { return nv / nk; }  // value heads to a key head
  // The key head value head h reads; value head i (0 .. rep() - 1) of key head kh; whether h is a key head's first.
  __host__ __device__ int key_head(int h) const { return tiled ? h % nk : h / rep(); }
  __host__ __device__ int value_head(int kh, int i) const { return tiled ? i * nk + kh : kh * rep() + i; }
  __host__ __device__ bool first_of_key(int h) const { return tiled ? h < nk : h % rep() == 0; }
};

// Selects a recurrent-state slot on the device.  sel >= kSlotExplicit picks slot sel - kSlotExplicit.
constexpr int kSlotExplicit = 16;
// Replay-input slots per GDN layer: one per in-flight round (FLYX_MAX_IN_FLIGHT = 2).
constexpr int kGdnReplaySlots = FLYX_MAX_IN_FLIGHT;

// One layer's per-row inputs of the recurrence, kept so a round can be folded
// or rewound later: pre-conv rows (rounds only; slot_stride > 0), conv value
// output (v), normalised q and k (written into by conv, normalised in place by
// gdn_prep), beta, g.  Prefill uses a single set (slot_stride == 0) where the
// leading region holds gdn_chunk's per-chunk intermediates (T, A, gam, beta).
constexpr int kGdnChunkSize = 32;
struct GdnBufs {
  float* base = nullptr;
  size_t slot_stride = 0;  // floats between slots (0 = prefill)
  int rows_cap = 0;
  GdnDims d{};
  float* qn = nullptr;     // external normalized-q scratch for rounds (never replayed); null = in-slot (prefill)
  const float* conv_b = nullptr;  // Mamba-2's conv bias [C] (null: none) and skip weights [nv] (d.ssm; a fold reads
  const float* D = nullptr;       // neither)
  __host__ __device__ size_t o_v() const {
    if (slot_stride) return size_t(rows_cap) * d.C();
    // gdn_chunk stores T and A as bf16 (2 * kChunk^2 * sizeof(bf16) = kChunk^2 floats) plus fp32 gam and beta
    // (2 * kChunk floats): 1088 floats per (chunk, head), 16-byte aligned.
    const size_t max_chunks = size_t(rows_cap + 2 * kGdnChunkSize - 2) / kGdnChunkSize;
    return max_chunks * size_t(d.nv) * (kGdnChunkSize * kGdnChunkSize + 2 * kGdnChunkSize);
  }
  __host__ __device__ size_t o_qn() const { return o_v() + size_t(rows_cap) * d.nv * d.dv; }
  __host__ __device__ size_t o_kn() const {
    return o_v() + size_t(rows_cap) * d.nv * d.dv + (slot_stride ? 0 : size_t(rows_cap) * d.nk * d.dk);
  }
  __host__ __device__ size_t o_beta() const { return o_kn() + size_t(rows_cap) * d.nk * d.dk; }
  __host__ __device__ size_t o_g() const { return o_beta() + size_t(rows_cap) * d.nv; }
  __host__ __device__ size_t floats() const { return o_g() + size_t(rows_cap) * d.nv; }
  __host__ __device__ float* qn_ptr(float* slot) const { return qn ? qn : slot + o_qn(); }
  __host__ __device__ const float* qn_ptr(const float* slot) const { return qn ? qn : slot + o_qn(); }
  static GdnBufs prefill(int rows, GdnDims dims) { return {nullptr, 0, rows, dims, nullptr}; }
  static GdnBufs round(int rows, GdnDims dims) {
    GdnBufs b{nullptr, 1, rows, dims, nullptr};
    b.slot_stride = (b.floats() + 3) / 4 * 4;
    return b;
  }
};

// Causal conv (+SiLU) of `rows` rows of `mixed` against the window of slot win_sel.
// Writes the conv output to bufs.conv (slot bufs_sel) and, for rounds (slot_stride > 0),
// copies the rows to bufs.mixed for a later fold.
// win_out_sel >= 0: write the advanced window to that slot (win_sel itself in
// prefill; kSlotNext in plain decoding), not if skip (a SkipWhen) says so.
// win: [4][ck-1][C].
// snap_sel >= 0: the window before row snap_row (0 <= snap_row <= rows) also goes to that slot.
void gdn_conv(const float* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, int skip, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st,
              int snap_sel = -1, int snap_row = -1, const TreeRows* tree = nullptr);  // tree: a row's last inputs
                                                                                       // are its ancestors' 
// The same on a prefill pass's bf16 in-projection rows (gemm_staged_bf16): no tree, the window not skipped.
void gdn_conv(const bf16* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st,
              int snap_sel = -1, int snap_row = -1);
// q,k l2-normalised (q also * 1/sqrt(dk)); beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias).
void gdn_prep(GdnBufs bufs, int bufs_sel, const float* b, const float* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku = -1);
void gdn_prep(GdnBufs bufs, int bufs_sel, const bf16* b, const bf16* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku = -1);  // bf16 rows (gdn_conv's)
// gdn_conv then gdn_prep in one kernel for a prefill pass (bufs.slot_stride 0, dk <= 128, ck <= 8; else false and
// nothing launched): the bits of the two, without the raw q and k rows in memory.  r_step: rows a block takes (0 =
// the launcher's choice; any value gives the same bits).
bool gdn_conv_prep(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel = -1, int snap_row = -1, int r_step = 0);
bool gdn_conv_prep(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel = -1, int snap_row = -1, int r_step = 0);
// Whether the kernels take a Mamba-2 block of these dimensions (d.ssm; its state 16-byte aligned).
bool ssm_takes(const GdnDims& d);
// Recurrence over rows.  S: [4][nv][dv][dk].  Reads slot in_sel, writes slot out_sel (skip if < 0).
// out [rows, nv*dv] may be null (fold).  rows = rows_dev ? *rows_dev + 1 : rows.
// skip: a SkipWhen (true = kSkipIfNoop).
void gdn_recur(float* S, size_t s_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
               float* out, int rows, const int* rows_dev, int skip, cudaStream_t st);
// A tree round's recurrence: row r from its parent's state, every row's arithmetic gdn_recur's (where a row's parent
// is not the row before it, the slot's state again and the parent's path replayed); no state written.  False: shapes
// it does not take (gdn_recur's lanes kernel's: key dims 16 to 128, an aligned state; up to 16 rows).
bool gdn_recur_tree(const float* S, size_t s_stride, int in_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
                    float* out, int rows, const TreeRows* tree, cudaStream_t st);
// Prefill: the recurrence over `rows` rows in chunks of gdn_chunk_align()
// positions aligned to absolute positions (pos0: the position of row 0), on
// bf16 tensor cores (each product's inputs split into a high part and its
// remainder, three products) with a float32 state: reads and writes slot `sel` of S,
// writes out [rows, nv*dv].  A row's results do not depend on where the pass
// ends, and a pass that starts at a multiple of the alignment gives the bits
// of a longer pass over the same positions.  bufs: the prefill set
// (slot_stride 0); its pre-conv area holds the chunks' intermediates.  false:
// shapes it does not take (then nothing ran).
// snap_sel >= 0: the state at row snap_row (a chunk boundary inside the pass)
// also goes to that slot.
bool gdn_chunk(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out, int rows,
               cudaStream_t st, int snap_sel = -1, int snap_row = -1);
int gdn_chunk_align();
// Whether gdn_chunk takes a GDN block of these dimensions (on this device).
bool gdn_chunk_takes(const GdnDims& d);
// Whether this GPU prefills the GDN in chunks at all: the GPUs llama.cpp runs its own chunked kernel on (sm_86, 89,
// 120, 121).  Elsewhere (A100, H100, B200) llama.cpp keeps the float32 recurrence, and so does this backend: never
// coarser than llama.cpp on the same GPU.
bool gdn_chunk_device();
// The rows a prefill set needs at least, so that the intermediates fit for every pass (Qwen3.5 shapes).
int gdn_chunk_rows();
// Window after `rows` (or *rows_dev + 1) rows of bufs.mixed: slot in_sel -> slot out_sel.
void gdn_conv_fold(float* win, size_t win_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel,
                   const DevParams* P, int rows, const int* rows_dev, bool skip_if_noop, cudaStream_t st);
// A round's commit for every gated delta net of a sequence in two launches, not two a layer: gdn_recur (no output,
// kSkipIfNoop) and gdn_conv_fold (skip if noop) of each, the same arithmetic, with each layer's state, window and
// replay buffers from `layers` (device memory, n of them, alike: the same dims, slot strides and rows) and bufs' dims
// and slot stride. False (nothing launched): key dims the lanes kernels do not take.
struct GdnLayer {
  float* S;
  float* win;
  float* replay;
};
bool gdn_fold_layers(const GdnLayer* layers, int n, size_t s_stride, size_t w_stride, GdnBufs bufs, int in_sel,
                     int out_sel, int bufs_sel, const DevParams* P, const int* rows_dev, cudaStream_t st);
// After a tree round's accept: its replay rows (slot kSlotLast) of the accepted path to rows 0 .. n_taken, for the
// commit and rewinds.  layers non-null: all n of them (bufs: their dims and strides), else bufs' own.
void gdn_compact(const GdnLayer* layers, int n, GdnBufs bufs, const DevParams* P, const TreeRows* tree,
                 cudaStream_t st);
// y = rmsnorm(o per head, w) * silu(z)   (o: [rows, nv*dv])
void gdn_gated_norm(const float* o, const float* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st, int sku = -1);
// A round's whole mixer between the two projections in one kernel (rows <=
// 16): gdn_conv, gdn_prep, gdn_recur with outputs and gdn_gated_norm on the
// proj rows [mixed | z | b | a], with the same bits (for Mamba-2, d.ssm:
// portable sm_90+ cluster-CS fusion k_ssm_round over CS = nv / nk in 1..8,
// dv in {32, 64, 96, 128}, CS * dv <= 512, rows 1..16 with optional tree).
// Reads window, state and buffers of slot kSlotCur; next_sel >= 0 (plain
// decoding, one row, non-tree): writes the advanced window and state to that
// slot unless P->stopped.  y null: the output goes to the split buffer (for
// gemm_presplit; q8: in 8 bits, for block weights that take 8-bit inputs).
// false: shapes it does not take (then nothing ran).
// True when gdn_round() supports this block's dimensions, row count, alignment, and input rounding.
bool gdn_round_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L, bool q8 = false,
                    bool tree = false);
// Fused GDN/SSM round (conv + prep/gates + recur + gated norm + staging). When y is null, writes into
// split_out_slice(L, total_rows > 0 ? total_rows : rows, row_offset, vd, q8) for gemm_presplit.
bool gdn_round(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
               size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw, float eps,
               GdnBufs bufs, const DevParams* P, int rows, float* y, const Launch& L, bool q8 = false,
               int total_rows = 0, int row_offset = 0, float* also = nullptr, const TreeRows* tree = nullptr);
// Universal Mamba-2 round fallback (every SM arch >= 80, any dv / group size): fuses gdn_conv (+ conv_b + SiLU),
// k_ssm_gates, and k_gdn_recur_lanes (+ D skip) into one PDL-overlapping kernel writing float32 out [rows, nv*dv]
// (followed by gdn_gated_norm_split / gdn_gated_norm).  Supports rows 1..16 and optional tree rounds.
bool ssm_round_recur_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L,
                          bool tree = false, int next_sel = -1);
bool ssm_round_recur(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                     size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, GdnBufs bufs,
                     const DevParams* P, float* out, int rows, const Launch& L, const TreeRows* tree = nullptr);

// ---- head, drafter, round bookkeeping -----------------------------------------------
// out[r] = argmax_v logits[r, v] (lowest index on ties).
void argmax_rows(const float* logits, int ld, int V, int* out, int rows, float* scratch, int* iscratch,
                 cudaStream_t st);
// Token choice per row as defined in ops/sampling/sampling.h, with the parameters in G
// (greedy when G->temperature <= 0).  Row r's token goes to position
// P->position + base_add + r.  When G->mask, row 0 chooses among the tokens set
// in mask (ceil(V / 32) words).  cz/ci: scratch of rows * V floats / ints.
void choose_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, float* scratch, int* iscratch, int* out, cudaStream_t st,
                 const TreeRows* tree = nullptr, int tree_from = 0);
// Sampling-only half of choose_rows (no-op when G->temperature <= 0; used by DSpark's full-vocab fallback path).
void sample_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, int* out, cudaStream_t st,
                 const TreeRows* tree = nullptr, int tree_from = 0);
// tree: row r samples position P->position + base_add + depth - tree_from, its depth the tree's row tree_from + r's
// (a wide round's 16 rows at a time from row tree_from, base_add = tree_from + 1).
// The penalties of ops/sampling/sampling.h, in place and before choose_rows:
// logits[r][v] -= penalty(count of v), for the tokens the reply has.  drafts
// (a round; null for the pass that chooses a reply's first token): row r also
// counts drafts[0..r), the tokens it was given after the reply's.  Does
// nothing when G has no penalty.
void penalize_rows(float* logits, int ld, int V, int rows, const DevGen* G, Reply reply, const int* drafts,
                   cudaStream_t st, const TreeRows* tree = nullptr, int tree_from = 0);
// tree: a row's drafts before it: its ancestors.  tree_from: logits row r is the round's row tree_from + r (a wide
// round's 16 rows at a time).
// Top-k per row, sorted high to low (lowest index on ties).  k <= kWalkMax.  k <= 16: with part buffers of
// kTopkParts * 16 entries a row for up to part_rows rows, each row's slices in parallel, then their candidates merged
// (the same top-k: the order is total); else one block a row.  k > 16: a radix select a block a row.
constexpr int kTopkParts = 24;
void topk_rows(const float* logits, int ld, int V, int k, int* idx, float* val, int rows, cudaStream_t st,
               float* part_v = nullptr, int* part_i = nullptr, int part_rows = 0, float* prob = nullptr,
               float* margin = nullptr);
// DFlash2 grouped dynamic causal conv; rows are one block (position = row index).
//   y (=|+=) conv(x) with coef[t][c] = base[t][c] + delta[r][t][c / group]
void grouped_conv(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                  int group, float* y, int ldy, int rows, bool accumulate, cudaStream_t st);
// Fused producer form of non-accumulating grouped_conv writing straight into L's split/q8 GEMM staging buffer
// (q8 requires H % 32 == 0; hi_only omits planes 1 and 2 for 1..16-row NVFP4 consumers), bit-identical to
// grouped_conv(accumulate=false) followed by staging.
void grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                        int group, int rows, const Launch& L, bool q8 = false, bool hi_only = false);
// Fused accumulating grouped_conv (y += conv(x) for all `rows` rows) + downstream RMSNorm over rows
// [norm_from, norm_from + norm_rows) into norm_y (stride ld_norm) and, when `stage` is true, L's split/q8 GEMM staging
// buffer (q8 requires H % 32 == 0; staged norm_y requires ld_norm == H; hi_only omits planes 1 and 2 for 1..16-row
// NVFP4 consumers).  Bit-identical (0 ULP) to grouped_conv(accumulate=true) followed by rmsnorm / rmsnorm_split.
void grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                              int taps, int group, float* y, int ldy, int rows, const float* norm_w, float norm_offset,
                              float norm_eps, int norm_from, int norm_rows, float* norm_y, int ld_norm,
                              const Launch& L, bool stage = false, bool q8 = false, bool hi_only = false);
// Candidate walk over k <= kWalkMax candidates a row; writes `width` drafts.  Uses oracle tokens when
// P->oracle_len > 0.  With G sampling (temperature > 0), each step takes the best ops::coupled_draft_score: the draft
// at position P->position + 1 + s coupled to the target's noise there; else the best score.  When prob_out or
// margin_out is non-null, writes each step's post-selector truncated softmax probability and top-2 score margin
// (for s < FLYX_MAX_ROWS).
void selector_walk(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, const int* oracle, int* drafts, cudaStream_t st,
                   float softcap, int softcap_mode, const DevGen* G, float* prob_out = nullptr,
                   float* margin_out = nullptr);
// The candidates (k <= kWalkMax a position) as a tree of `width` drafts, best first by the selector's scores as calib
// (a device copy of the launch's flyx_tree_calibration; null: the identity) rates their edges (ops/draft/ref.h
// best_first_tree; sampling, the coupled scores), candidates at `depths` positions: drafts in chain-first order (the
// walk's chain as far as the tree reaches down it, selector_walk's), the round's TreeRows, and when not null each
// draft's own edge probability (prob_out) and a margin of 0 (margin_out).  The oracle tokens as a chain when
// P->oracle_len > 0.
void selector_tree(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, int depths, const int* oracle, int* drafts,
                   TreeRows* tree, cudaStream_t st, float softcap, int softcap_mode, const DevGen* G,
                   const flyx_tree_calibration* calib = nullptr, float* prob_out = nullptr,
                   float* margin_out = nullptr);
// DSpine (kernels/dspine.cu, ops/dspine/ref.h; regions/layers.cpp's dspine_block runs them between its GEMMs).
// The bridge's write after a layer: per row rms = sqrt(mean(x^2)) and xn = x / (rms + eps) (the read GEMM's input);
// the read rows' codes in place (row 0: sqrt(C) codebook[P->anchor]; else sqrt(C) u / (|u| + eps)); the messages
// from the gate | pred | prev rows [rows][3R] (m_0 = 0, m_r = sigmoid(q_r + s_{r-1} + bias) * v_{r-1}; g, when not
// null, each row's q); x_r += rms_r d_r for r >= 1 (before, when not null, x as it was).
void dspine_normalize(const float* x, int H, float eps, int rows, float* xn, float* rms, cudaStream_t st);
void dspine_codes(float* codes, int C, const bf16* codebook, const DevParams* P, float eps, int rows,
                  cudaStream_t st);
void dspine_message(const float* gates, int R, const float* bias, int rows, float* msg, float* g, cudaStream_t st);
void dspine_apply(float* x, const float* d, const float* rms, int H, int rows, float* before, cudaStream_t st);
// The walk.  For the n = rows * k candidates cand (row t's at t k): heads[i] = head[cand[i]] * nw (W null: heads holds
// the rows already, embed_blocks') and base[i] = <before_{t+1}, heads[i]>; the senders' codes (0: the anchor's, i >= 1
// candidate i - 1's); for each sender the best candidate of the row after it (pick; sv the codes' pred | prev
// [senders][2R], tg the candidates' heads through the last write [n][R], g and rms the rows' before it); the chain of
// `width` drafts from the picks (the test's oracle tokens when P->oracle_len > 0).
void dspine_heads(const int* cand, const bf16* W, const float* nw, const float* before, int H, int k, int n,
                  float* heads, float* base, cudaStream_t st);
void dspine_senders(const DevParams* P, const int* cand, const bf16* codebook, int C, int senders, float* codes,
                    cudaStream_t st);
void dspine_scores(const float* g, const float* sv, const float* bias, const float* tg, const float* base,
                   const float* rms, int R, int k, int senders, int* pick, cudaStream_t st);
// The largest rank dspine_scores takes: a sender's message (R floats) beside its FLYX_DSPINE_MAX_TOPK scores in the
// 48 KiB of shared memory a launch has without opting in, a multiple of 8 (its GEMMs' K).
constexpr int kDSpineMaxRank = (48 * 1024 / int(sizeof(float)) - FLYX_DSPINE_MAX_TOPK) / 8 * 8;
void dspine_walk(const DevParams* P, const int* cand, const int* pick, int k, int width, const int* oracle,
                 int* drafts, cudaStream_t st);
// Copy rows of x into feats at column block `slot` (taps); streams > 1 averages `streams` HC streams of x [rows, streams, H].
void tap_copy(const float* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st, int streams = 1);
void tap_copy(const bf16* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st);
// Gather rows [row_offset, row_offset + rows) across `n_taps` separate [*, H] tap planes into contiguous
// [rows, ld_out] output (`t * H` offset per tap). Exact float32 copy for DFlash2 context GEMM staging.
void tap_pack_rows(const float* const* taps, int n_taps, int row_offset, int rows, int H, float* out, int ld_out,
                   cudaStream_t st);
// Draft context K/V: kv rows [rows, layers * 2 * nkv * hd] = per layer [k | v]; k -> rmsnorm -> rope -> dK[layer][slot].
// ring > 0: slot = pos % ring (sliding-window DFlash2 context ring; rotary still uses logical pos).
void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, kv16* dK, kv16* dV,
                  size_t layer_stride, cudaStream_t st, int ring = 0);
constexpr int kRoundSeqs = FLYX_MAX_ROWS;  // a shared round's most sequences (launch_batch)
// draft_ctx_kv of several sequences' rows in one launch (a round of several sequences, regions/batch_rel.cpp): an
// entry a sequence, which a launch takes by value: its parameters, its rows [first, first + rows) of kv, its caches
// with their layer stride and ring; the other operands are draft_ctx_kv's.  Each sequence's cache rows what
// draft_ctx_kv writes for its rows alone.  kRoundSeqs sequences at most (more: refused).
struct CtxKvSeq {
  const DevParams* P;
  kv16* dK;
  kv16* dV;
  size_t layer_stride;
  int first, rows, ring;
};
struct CtxKvSeqs {
  CtxKvSeq e[kRoundSeqs];
};
void draft_ctx_kv_seqs(const CtxKvSeq* seqs, int n, const float* kv, int ld, const float* k_norms, float eps,
                       double theta, int layers, int nkv, int hd, int pos_sel, bool skip_if_noop, cudaStream_t st);
// Compare drafts with choices, advance P, write the ring entry.  With a
// penalty in G the tokens emitted are counted in `reply`.
void accept(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
            flyx_round_result* ring, Reply reply, cudaStream_t st, const float* draft_prob = nullptr,
            const float* draft_margin = nullptr);
// accept of several sequences in one launch (a round of several sequences on a stack of relative-position attention,
// regions/batch_rel.cpp, whose sequences hold no gated delta net): an entry a sequence, accept's operands for it,
// which a launch takes by value; each sequence's parameters, ring entry and reply counts what accept gives it.
// kRoundSeqs sequences at most (more: refused).
struct AcceptSeq {
  DevParams* P;
  const DevGen* G;
  const int* drafts;
  const int* choice;
  flyx_round_result* ring;
  Reply reply;
  const float* draft_prob;  // null: not kept
  const float* draft_margin;
  int width;
};
struct AcceptSeqs {
  AcceptSeq e[kRoundSeqs];  // 1.4 KB of parameters
};
void accept_seqs(const AcceptSeq* seqs, int n, cudaStream_t st);
// A round's accept by ops::accept_tree: the rows of a tree (tree non-null; writes tree->taken), else a chain; with
// the request's relaxed rules when logits and stats (row_stats) are given, else exact matching.  The same ring entry
// and position bookkeeping as accept().  ld 0: logits holds each draft's logit in its parent's row (child_logits: a
// wide round's, whose head keeps 16 rows of logits at a time).  The tokens emitted stop at the context's end
// (G->max_ctx): a round past 16 rows started where flyx_room holds leaves the sequence there at most, so the round in
// flight behind it writes inside the K/V cap.
void accept_tree(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                 flyx_round_result* ring, Reply reply, TreeRows* tree, const float* logits, int ld,
                 const float* stats, cudaStream_t st, const float* draft_prob = nullptr,
                 const float* draft_margin = nullptr);
// Each row's distribution for the relaxed acceptance rules: stats[3 r ..] = {max logit, Z, entropy} (k_row_stats);
// nothing when the request has none.
void row_stats(const float* logits, int ld, int V, int rows, const DevGen* G, float* stats, cudaStream_t st);
// z[c - 1] = logits[(parent(c) - from) * ld + drafts[c - 1]] for every draft c (1..width) whose parent row (tree,
// else c - 1) is one of the rows from .. from + rows - 1 the logits hold: what accept_tree's relaxed rules read of a
// wide round's logits, gathered as its choice goes 16 rows at a time.
void child_logits(const float* logits, int ld, int from, int rows, const int* drafts, int width, const TreeRows* tree,
                  float* z, cudaStream_t st);
// After a tree round's accept, the accepted path's rows to rows 0 .. n_taken, so what runs after sees a chain: the
// round's K/V slots P->start + taken[d] -> P->start + d of every cache in the table (bytes a position: row_bytes;
// e4m3 caches' scales too), and per-row buffers rows taken[d] -> d (`words` 32-bit words a row, stride ld words).
// Nothing for a round that was a no-op.
struct KvRows {
  int row_bytes, nkv;
  KvRef where;     // where a position's row and scales are (KvRef::slot_of, kscales)
};
void compact_kv(const KvRows* table, int n, int most_row_bytes, const DevParams* P, const TreeRows* tree,
                cudaStream_t st);
void compact_rows(void* rows, size_t ld_words, int words, const DevParams* P, const TreeRows* tree, cudaStream_t st);

// ---- MTP drafter ------------------------------------------------------------------
constexpr int kHring = 64;  // target hidden kept for the last kHring positions (MTP input after a rollback)

// MTP input rows: cat[r] = [rmsnorm(E[tokens[r]]) * (offset + we) | rmsnorm(h_r) * (offset + wh)] with
// h_0 = h0 if given, else hring[base - 1]; h_r = hn[r - 1] for r > 0 (base from P, PosSel).
// emb (E null): the rows' embeddings already looked up, [rows, H] (embed_blocks).
// streams > 1: HC mode writing rows * streams output rows of [norm_emb(e_r) | norm_hidden_c(h_{r,c})] starting at row_offset.
void mtp_gather(const DevParams* P, int pos_sel, bool skip_if_noop, const float* h0, const float* hring,
                const float* hn, int ldh, const int* tokens, const bf16* E, const float* emb, const float* we,
                const float* wh, float offset, float eps, int H, int rows, float* cat, cudaStream_t st,
                int streams = 1, int row_offset = 0);
// hring[(base + r) % kHring] = hn[r] for the last kHring of `rows` rows.
void hring_put(const DevParams* P, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int rows, float* hring,
               int H, cudaStream_t st);
// hring_put of several sequences' rows in one launch, an entry a sequence as draft_ctx_kv_seqs': its parameters, its
// rows [first, first + rows) of hn and its ring, which holds what hring_put writes for its rows alone.
struct HringSeq {
  const DevParams* P;
  float* hring;
  int first, rows;
};
struct HringSeqs {
  HringSeq e[kRoundSeqs];
};
void hring_put_seqs(const HringSeq* seqs, int n, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int H,
                    cudaStream_t st);
// out = the hidden row 0 of mtp_gather reads: h0, else hring's at base - 1 (EAGLE-4's residual of a draft step).
void pair_hidden(const DevParams* P, int pos_sel, const float* h0, const float* hring, int H, float* out,
                 cudaStream_t st);
// Test hook: mtok[step + 1] = oracle[P->position + 1 + step] when P->oracle_len > 0.
void mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok, cudaStream_t st);
// Draft step `step`'s token, mtok[step + 1], from the head's k best (k <= min(ops::kMtpCands, vocab); cand, val: best
// first): ops::draft_choice with the reply's penalties (reply_count and the drafts before it), G's sampling and the
// noise at the draft's position P->position + 1 + step; a candidate outside [0, vocab) is read as none.
void mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand, const float* val, int k,
                int vocab, int step, int* mtok, cudaStream_t st);
// A round's given drafts: drafts[i] = oracle[P->position + 1 + i] (0 past P->oracle_len), i < width.
// dst = *P with its position add further on: a wide round's rows a..a+15 run as the round's rows 0..15 of a pass
// at P->position + a (attention_strata takes up to FLYX_MAX_ROWS rows).
void shift_params(const DevParams* P, DevParams* dst, int add, cudaStream_t st);
void given_drafts(const DevParams* P, const int* oracle, int width, int* drafts, cudaStream_t st);
void copy_ints(const int* src, int* dst, int n, cudaStream_t st);
// K/V in tiers: copies positions of a layer's K and V caches (`row` bytes a position, a multiple of
// 16) from host memory to their views, the staging an attention then reads.  With at = P->position + pos_add, the
// attention of rows [at, at + span) reads positions [from, min(cap, at + span)); kv_stage copies them all
// (kStageAll), those written before the pass (kStageBefore: [from, at), ahead of the attention on a stream of their
// own), or the pass's rows (kStagePass: [max(from, at), min(cap, at + span))).  `blocks` blocks of 256 threads: the
// bus, not the GPU, sets the speed, and a few leave the rest of it to the layers beside.  A row of `per_row`
// positions (strata's copy: 16) is copied whole when it holds one of them. Scales (FP8):
// the same positions' nkv floats from ks to vks and vs to vvs (indexed by position), when given.
enum KvStagePart { kStageAll, kStageBefore, kStagePass };
struct KvStageScales {
  const float *ks = nullptr, *vs = nullptr;
  float *vks = nullptr, *vvs = nullptr;
  int nkv = 0;
};
void kv_stage(const void* k, void* vk, const void* v, void* vv, size_t row, int from, int cap, const DevParams* P,
              int pos_add, int span, KvStagePart part, int blocks, cudaStream_t st, int per_row = 1,
              const KvStageScales& scales = KvStageScales{});
// Copy positions written by the current pass from a pageable layer's GPU tail ring (slot_of) into a linear staging
// window (vk/vv, scales).
void kv_stage_ring(const void* k, void* vk, const void* v, void* vv, size_t row, int sink, int ring_base, int ring,
                   int from, int cap, const DevParams* P, int pos_add, int span, KvStagePart part, int blocks,
                   cudaStream_t st, const KvStageScales& scales = KvStageScales{});
// At round end (before copy_ring): copy each pageable layer's newly committed rows [pos - n_tokens, pos) from its GPU
// tail ring into its mapped pinned drain slot (P->seq_no % kRing).
void kv_drain_pageable(const PageDrainLayer* layers, int n_layers, const DevParams* P, const flyx_round_result* ring_dev,
                       int max_rows, cudaStream_t st);
// The pass's entry of the result ring [kRing] (P->seq_no % kRing, where new_entry wrote it) to its pinned host mirror
// (`host`: the mirror's mapped device address), stored by a kernel and fenced for the host: the last node of a round,
// which a copy node would start only some time after.  The other entries stay as they are: the host may be reading the
// entry before (two passes in flight).
void ring_publish(const flyx_round_result* ring, flyx_round_result* host, const DevParams* P, cudaStream_t st);

// After a prefill chunk: advance the position; optionally set the anchor from
// choice[0] and emit it (counted in `reply` when G has a penalty).
void prefill_done(DevParams* P, int n, const int* choice, int sample, flyx_round_result* ring, const DevGen* G,
                  Reply reply, cudaStream_t st);
// The W4A4 prefill GEMM on the float32 rows a fused producer left (Scratch::af32) into bf16 rows y16 [M][ldy], each
// value the float32 product (accumulate: its sum with y16's value) rounded once (prefill rows vLLM and SGLang hold in
// bf16): false where these weights do not take NVFP4 inputs here (the caller runs gemm_tc_staged into float32).
bool gemm_staged_bf16(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, bf16* y16, int ldy, int M,
                      const Launch& L, bool accumulate = false);
// gemm_on_glu into bf16 rows y16 (accumulate: the float32 sum with y16's value, rounded once): false where the last
// gemm_glu_staged did not run W4A4 or these weights do not take NVFP4 inputs here.
bool gemm_on_glu_bf16(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, bf16* y16, int ldy, int M,
                      bool accumulate, const Launch& L);

// Fused producers (rows <= 16): write their output already split into the
// skinny GEMMs' scratch (stride = the output width), so the next GEMM skips
// its split kernel; gemm_presplit / gemm_fp4_presplit then read it.  Same
// bits as the unfused pair.  attention() with out == nullptr does the same.
// q8: for GGML block weights whose inputs are 8 bits, the output in 8 bits
// where the block kernels read it (blocks_stage's work, the same bits; the
// width a multiple of 32, of 64 for SwiGLU); gemm_presplit then stages nothing.  A wide round's rows
// (Launch::round_rows, 17 to FLYX_MAX_WIDE_ROWS) in 8 bits too, laid out as a round's.  also: the same values in
// float32 [rows][n] beside them (a block's adapters read those; null: none).  hi_only: for 1..16-row NVFP4 GEMMs
// that read plane 0 alone, omit planes 1 and 2.
void rmsnorm_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8 = false, float* also = nullptr, bool hi_only = false);
// The same of bf16 rows (a prefill pass's bf16 residual), more than 16 rows.
void rmsnorm_split(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8 = false);
// A round's 1..16 rows (n % 32 == 0) for two GEMMs that read them in different forms, in one launch: in 8 bits
// (rmsnorm_split's q8 rows) and as the skinny GEMM's three bf16 parts, which lie apart in the scratch.
void rmsnorm_q8_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n,
                      const Launch& L);
// A round's 1..16 rows (n % 32 == 0) of up to kRoundGroupInputs inputs, each through its own norm, in 8 bits in one
// launch: input g's rows the staged rows g rows .. of the scratch (rmsnorm_split's q8 rows of each input, the same
// bits), as a group launch reads them (gemm_blocks_round_group).  A wide round's rows (Launch::round_rows): a part of
// them a launch, the parts one after the other in the scratch (round_parts), as its group's launches read them.
struct NormRows {
  const float* x = nullptr;  // [rows][ldx]
  int ldx = 0;
  const float* w = nullptr;
  float offset = 0.f, eps = 0.f;
};
void rmsnorm_q8_inputs(const NormRows* in, int inputs, int rows, int n, const Launch& L);
// An MLP's adapters' second products on gate and up (lora_up's, the same bits) taken by the SwiGLU as it reads them:
// u [rows][ldu] (gate's at 0, up's at rank, unscaled), gate and up their b's [I, rank].  rank 0: none.
struct LoraGlu {
  const float* u = nullptr;
  int ldu = 0;
  const bf16 *gate = nullptr, *up = nullptr;
  int rank = 0;
  float scale = 1.f;
};
void swiglu_split(const float* gu, int ld, int I, int rows, const Launch& L, bool q8 = false, float* also = nullptr,
                  const LoraGlu& lora = {}, int act = FLYX_MOE_SWIGLU, bool exact = false);  // act/exact: as swiglu's
void gdn_gated_norm_split(const float* o, const float* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8 = false);
void gdn_gated_norm_split(const float* o, const bf16* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8 = false);  // z: bf16 rows (gdn_conv's bf16 overload)
void gemm_presplit(const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
// A low-rank adapter's first product beside a linear (backend_abi.h flyx_lora): u [rows][ldu] = scale (x a^T), a
// [n, K] bf16 (the a's of the linears that read x, stacked), on the float32 rows the linear read, through gemm() (a
// prefill pass's past kLoraEarlyRows rows).  The second product, y += u b^T, is gemm() on u, or lora_up /
// lora_up_rows.  The scale is one float32 product after the sums (none for scale 1).
void lora_down(const float* x, int ldx, const bf16* a, int n, int K, float scale, float* u, int ldu, int rows,
               const Launch& L);
// An adapter's first product for a round (any number of rows, a row's bits alone; one launch): one block an output,
// up to 64 rows a block, each row's sum in an order K alone sets (k = 8 (t + 256 s) a thread, then the 256 sums warp
// by warp).
void lora_down_round(const float* x, int ldx, const bf16* a, int n, int K, float* u, int ldu, int rows,
                     cudaStream_t st);
// A block's adapters' first product for a prefill pass's rows (any number: a row's bits alone), no scratch (so it may
// run on a side stream beside the linear's own GEMM): u [rows][ldu] = x a^T, unscaled (lora_up takes the scale), a [n, K]
// bf16, x float32, K % 8 == 0; in slices of 256 of K, each row's slice sums added in order: a row's bits whatever the
// rows.  A few rows split over the slices (their sums in part, lora_down_part_floats of them for part_rows rows).
int lora_down_part_floats(int n, int K, int rows);
void lora_down_rows(const float* x, int ldx, const bf16* a, int n, int K, float* u, int ldu, int rows, float* part,
                    int part_rows, cudaStream_t st);
// The second products of a block's adapters in one launch (any number of rows): y[r][col_i + n] += sum_k
// (scale u[r][u_i + k]) b_i[n][k] for every linear i and output n, the products scale u[r][.] rounded to float32
// (lora_down's scale step, done here: its u unscaled) and the sum in an order the rank alone sets, one row at a time:
// a row's bits whatever the rows beside it.  b_i [n_i, rank] bf16, rank % 8 == 0; u's rows on 16 bytes.
// The lanes lora_up gives an output for a rank (each 16 bytes of its b row a step, two steps at least, up to 8): its
// order of the sum, which every kernel taking an adapter's second product keeps (LoraGlu).  want (option lora_lanes,
// measurement): that many instead, or the most below it that divide the steps.
inline int lora_lanes(int rank, int want = 0) {
  const int c = rank / 8;
  if (want > 0) {
    int g = 8;
    while (g > 1 && (g > want || c % g)) g /= 2;
    return g;
  }
  return c % 16 == 0 ? 8 : c % 8 == 0 ? 4 : c % 4 == 0 ? 2 : 1;
}
struct LoraUp {
  const bf16* b[5] = {};
  int n[5] = {}, u_col[5] = {}, y_col[5] = {};
  int linears = 0;
};
void lora_up(const float* u, int ldu, int rank, float scale, const LoraUp& up, float* y, int ldy, int rows,
             const Launch& L);
// The same for a prefill pass's many rows (tiles of 64 rows by 64 outputs, a launch a linear; not a row's bits alone).
void lora_up_rows(const float* u, int ldu, int rank, float scale, const LoraUp& up, float* y, int ldy, int rows,
                  const Launch& L);
// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora; ops/moe/ref.h moe_lora_gate_up and
// moe_lora_down), on the (row, expert) pairs p = r top_k + k of `ids` (expert ids [rows][top_k], not a mapped layer's
// slots), each output's sum in one thread in the order the reference takes, whatever the rows: a row's bits alone.
// moe_lora_gate_up: gate's and up's second products in one launch, y[p][n] += sum_j (scale u[r][j]) b_gate[ids[p]][n][j]
// and y[p][N + n] += sum_j (scale u[r][rank + j]) b_up[ids[p]][n][j] for n < N (the MoE layer's gate|up rows, y
// [pairs][2 N]), b [E, N, rank] bf16, u the rows' first products, gate's then up's (their a's: lora_down_round), scale
// on u first (one float32 product).
void moe_lora_gate_up(const float* u, int ldu, const int* ids, int rows, int top_k, const bf16* b_gate,
                      const bf16* b_up, int N, int rank, float scale, float* y, int ldy, cudaStream_t st);
// moe_lora_down: down's first product weighted by the routing, v[r][j] = sum_k ew[r][k] (a[ids[p]][j] . x[p]) with
// a [E, rank, K] bf16 and x the pairs' activations [rows top_k][ldx], K a multiple of 8 (a block a (row, j), a warp a
// pair: its lanes' sums over their 8 values at a time in order, then warp_sum; the pairs in k's order).  Its second
// product, scale b v, is lora_up / lora_up_rows on v.
void moe_lora_down(const float* x, int ldx, const int* ids, const float* ew, int rows, int top_k, const bf16* a, int K,
                   int rank, float* v, int ldv, cudaStream_t st);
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

// ---- Device-side intra-round confidence stopping (CUDA conditional graphs) ----
struct DevStopState {
  float survival;
  int32_t decision;
  int32_t verify_bucket;
};
// h[j]: verify branch j's conditional (0: none).  tail[j]: the same branch's second part where the round's target pass
// runs in two parts (adaptive_graph.cpp: around a PLE block whose rows are read between them), set with h[j].
struct StopCondHandles {
  unsigned long long h[FLYX_MAX_STOP_BUCKETS];
  unsigned long long tail[FLYX_MAX_STOP_BUCKETS];
};
void stop_decide_step(const float* prob, const float* margin, const flyx_stop_policy* pol, DevStopState* state,
                      int bucket, int cur_w, unsigned long long h_next_draft, StopCondHandles h_ver,
                      bool earlier_prefix, cudaStream_t st);
void stop_decide_block(const float* prob, const float* margin, const flyx_stop_policy* pol, DevStopState* state,
                       StopCondHandles h_ver, cudaStream_t st);

// ---- Vision encoder & multimodal prefill kernels (vision.cu) ----
// Standard LayerNorm: y = (x - mean) * rsqrt(var + eps) * (w ? w : 1) + (b ? b : 0) per row.
void layernorm(const float* x, int ldx, const float* w, const float* b, float eps, float* y, int ldy, int rows, int n,
               cudaStream_t st);
// y[r, c] += b[c] for r < rows, c < cols.
void add_bias(float* y, int ldy, const float* b, int rows, int cols, cudaStream_t st);
// x[r, c] += scale ? y[r, c] * scale[c] : y[r, c] (plain residual or LayerScale).
void vision_residual_add(float* x, const float* y, const float* scale, int rows, int cols, cudaStream_t st);
// In-place activation (flyx_vact_kind: GELU_TANH, GELU, SILU, QUICK_GELU) on n elements.
void vact_apply(float* x, size_t n, int act, cudaStream_t st);
// Gated activation: out[i] = vact(gate[i], act) * up[i] on n elements.
void vact_gated(const float* gate, const float* up, float* out, size_t n, int act, cudaStream_t st);
// Zero columns [valid_cols, ld) in every row of x [rows, ld] (for padded quantized K dimensions).
void vision_zero_tail(float* x, int rows, int valid_cols, int ld, cudaStream_t st);
// Float32 GEMM: y[r, n] (=|+=) sum_k x[r, k] * W[n, k], arbitrary K (patch Conv2d/3d stem with F32 weights).
void gemm_f32(const float* x, int ldx, const float* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
              cudaStream_t st);
// Add fixed position embedding table pos [pos_rows, H] modulo pos_rows to x [rows, H].
void vision_pos_embed_add(float* x, const float* pos, int pos_rows, int H, int rows, cudaStream_t st);
// Add bilinearly interpolated 2D position embedding from [pos_h, pos_w, H] using per-row coords and grid dims
// (half-pixel centers: clamped to the table's border, or zero_pad: a tap outside it weighing 0).
void vision_pos_embed_bilinear_add(float* x, const float* pos, int pos_h, int pos_w, int H, const int32_t* coords_h,
                                   const int32_t* coords_w, const int32_t* row_gh, const int32_t* row_gw, int rows,
                                   cudaStream_t st, bool half_pixel = false, bool zero_pad = false);
// Rows in another order: dst's row i is src's row order[i] (gather), or with scatter src's row i goes to dst's row
// order[i]; cols floats a row (a windowed ViT attention's rows grouped by window, ops vision_window_order).
void vision_permute_rows(const float* src, int ld_src, const int32_t* order, int rows, int cols, float* dst, int ld_dst,
                         bool scatter, cudaStream_t st);
// merge_size^2 consecutive rows as one row of their channels interleaved: out[b, c * group + j] = x[b * group + j, c].
void vision_interleave_blocks(const float* x, int n_blocks, int group, int hidden, float* out, cudaStream_t st);
// 2D axial Vision RoPE in-place on Q and K heads inside qkv [rows, ld] at offsets q_off, k_off.
void vision_rope_2d(float* qkv, int ld, int q_off, int k_off, int nh, int hd, double theta, const int32_t* coords_h,
                    const int32_t* coords_w, int rows, cudaStream_t st, bool pairwise_wh = false);
// Bidirectional block-diagonal vision attention (arbitrary hd <= 256, float32 online softmax) over cu_seqlens segments.
void vision_attention(const float* qkv, int ld, int q_off, int k_off, int v_off, int nh, int hd,
                      const int32_t* cu_seqlens, int n_segs, int rows, float scale, float* out, int ld_out,
                      cudaStream_t st);
// Average-pool contiguous groups of `group` rows: out[b, c] = mean_{g < group} x[b * group + g, c].
void vision_avg_pool_blocks(const float* x, int n_blocks, int group, int hidden, float* out, cudaStream_t st);
// Overwrite selected rows embed_rows[i] of x (float32) or x16 (bf16) with embeds[i * H .. (i + 1) * H).
void embed_scatter(float* x, bf16* x16, int H, const float* embeds, const int32_t* embed_rows, int n_embeds,
                   cudaStream_t st);

// ---- Inkling-2 target ops (inkling2.cu, moe.cu) ---------------------------------------------
// The kernels' hard limits, which a load checks before it allocates (kernel_limits): the experts a MoE row routes to
// (moe_route's top list) and those it chooses among (their scores in its shared memory), and the states an AttnRes
// mix reads, the bank's blocks and the current one (attn_res_mix, shortconv_res_mix_norm).
constexpr int kMoeRouteMaxTopK = 64, kMoeRouteMaxExperts = 4096, kAttnResMaxStates = 64;
// In-place logit scaling and softcapping: z = scale * z, then z = cap * tanh(z / cap) where cap > 0, for finite z
// (leaves -inf untouched).
void softcap_rows(float* logits, int ld, int V, int rows, float cap, cudaStream_t st, float scale = 1.f);

// Block Attention Residuals depth-wise mixing (ops/attnres/ref.h):
//   bank [n_blocks, rows, H] (may be null when n_blocks == 0), cur [rows, H], queries [n_queries, H]
//   -> out [n_queries, rows, H] (query-major so each query's output is contiguous [rows, H]).
// lean (option attn_res_lean, passes of more than 16 rows): groups of four queries the same bits from a kernel that
// fits two blocks an SM.
void attn_res_mix(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries, int rows,
                  int H, float* out, cudaStream_t st, bool lean = false);

// Cross-pass loop gate controller prep and apply (ops/attnres/ref.h):
//   prep:  cat_out [rows, 2*H] = [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]
//   apply: out [rows, H] = cur - tanh(forget) * cur + tanh(gain) * msg  (out may alias cur)
//   apply_norm: fused prefill apply + downstream rmsnorm -> y (exact k_rmsnorm 512-thread sum order)
void loop_ctrl_prep(const float* cur, const float* msg, int rows, int H, float* cat_out, cudaStream_t st);
void loop_ctrl_prep_bf16(const float* cur, const float* msg, int rows, int H, bf16* cat_out, cudaStream_t st);
void loop_ctrl_apply(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                     int ld_forget, int rows, int H, float* out, cudaStream_t st, bool fast = false);
void loop_ctrl_apply_norm(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                          int ld_forget, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                          float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// Option loop_ctrl_up_fuse (prompt passes): whether loop_ctrl_up_apply gives gemm's bits for this up projection (gemm
// takes k_gemm_tc for it: more than 16 rows, not a round's; rank % 32 == 0, up to 128; H % 64 == 0).
bool loop_ctrl_up_apply_takes(const float* gate, const bf16* W, const float* cur, const float* msg, const float* out,
                              int rank, int rows, int H, const Launch& L);
// The up projection gate [rows][rank] -> gain | forget (W: the stacked bf16 [2 H][rank]) and loop_ctrl_apply in one
// kernel: out [rows][H] (may alias cur), the bits of gemm + loop_ctrl_apply.
void loop_ctrl_up_apply(const float* gate, const bf16* W, int rank, const float* cur, const float* msg, int rows,
                        int H, float* out, cudaStream_t st);
// loop_ctrl_apply_norm's norm on rows v [rows][H] the apply already wrote: its bits.
void loop_ctrl_norm_rows(const float* v, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                         float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// Option loop_ctrl_stack (prompt passes): a block's controllers, up to kLoopCtrls over the same rows, together.
constexpr int kLoopCtrls = 3;
// The unit-RMS rows (eps 1e-6) of n inputs src[i] [rows][H] in bf16 planes dst[i] [rows][H], each
// loop_ctrl_prep_bf16's half of its input: controllers that share an input share its plane.
struct LoopPlanes {
  const float* src[2 * kLoopCtrls] = {};
  bf16* dst[2 * kLoopCtrls] = {};
};
void loop_ctrl_prep_planes(const LoopPlanes& p, int n, int rows, int H, cudaStream_t st);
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
// A row-major matrix for a float32 dot product. Exactly one pointer is set on a bound weight.
// b16 holds the high words when every float32 value in the matrix has a zero low word.
struct RoundWeight {
  const float* f32 = nullptr;
  const bf16* b16 = nullptr;
};
// The same controllers as rounds run them (ops/attnres/ref.h loop_control): up to kLoopGates of them over the same
// rows in two launches (an attention block's q, k and v at once), with float32 inputs, weights and sums:
//   gate = down . [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]            [rank]
//   out  = cur - tanh(forget . gate) * cur + tanh(gain . gate) * msg   [H]
// A gate output is a block's 128 threads, each its inputs 128 apart in order, then the block's tree (cur's half and
// msg's half apart, each times its norm's scale); an output a warp, its lanes 32 of the rank apart, then their tree.
// A row has the same bits whatever rows and controllers run with it, and whatever outputs a gate block takes
// (loop_gate_outs).  out may be its own controller's cur; no controller's out may be another's cur or msg.  The two
// kernels are programmatic dependents of the kernels before them where L's options say (pdl): in their 8-element
// forms (H and rank multiples of 8, the rank no more than 128, aligned) they ask for their weights before they wait.
constexpr int kLoopGates = 3;
struct LoopGate {
  const float *cur = nullptr, *msg = nullptr;  // [rows][H]
  RoundWeight down, gain, forget;              // [rank][2 H], [H][rank], [H][rank]
  float* out = nullptr;                        // [rows][H]
};
// Floats of scratch a row of one controller takes: the down projection's two half sums an output, the two norms'
// sums of squares.
__host__ __device__ constexpr size_t loop_row_floats(int rank) { return 2 * size_t(rank) + 2; }
// scratch: n * rows * loop_row_floats(rank) floats.
void loop_control(const LoopGate* g, int n, int rows, int H, int rank, float* scratch, const Launch& L);
// The outputs a block of loop_control's gate kernel takes for `rows` rows of `n` controllers of this rank (down_f32:
// a controller's down matrix is in float32), 1, 2 or 4, as loop_control launches it: KernelOptions::loop_gate_outs
// where it names a count; else by the products rows * n from which a block takes two and four outputs
// (KernelOptions::loop_gate_two and loop_gate_four: the GPU's own table's, loop_gate_two and loop_gate_four in
// variants/<arch>/tables/<sku>.toml), where neither names a count two for several controllers on four rows and
// more, else one, and of either rule two at most with a down matrix in float32.  No more outputs than the rank.
int loop_gate_outs(const Launch& L, int rows, int n, int rank, bool down_f32);
// A sparse MoE's router of more than 128 outputs as rounds run it: y[r][n] = sum_k W[n][k] x[r][k], linear_f32's sums
// (below: an output a warp) bit for bit from a kernel that is a programmatic dependent of the kernel before it where
// L's options say (pdl): with 8-element chunks (K a multiple of 8, aligned) a lane asks for the weights of its chunks
// at once, before it waits for the rows.  On 128 outputs or fewer its sums are not linear_f32's (eight warps an
// output there): gemm_router leaves those routers to linear_f32.
void router_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, const Launch& L);
// y[r][n] (+)= sum_k W[n][k] x[r][k] with the exact float32 values of W [N][K] (a sparse MoE's router, an
// attention sink, a dynamic-tap projection, as rounds run them): an output a warp, its lanes 32 values of K apart in
// order, then their tree; where N <= 128 an output 8 warps, each every 8th run of K, their trees summed in order.  A
// row has the same bits whatever rows run with it.
void linear_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                cudaStream_t st, const Launch* L = nullptr);
// A prefill pass's float32 linear of any N (the routers of up to 128 experts moe_route_pass takes, and theirs with
// fusion=0): ops::linear on W as linear_f32 reads it, a row's bits the same in a pass of any length (numerics.md K), not
// linear_f32's.
void linear_f32_pass(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                     cudaStream_t st);

// Causal depthwise short convolution with residual scaling and optional per-head dynamic taps (ops/shortconv/ref.h).
// win: [FLYX_ROUND_SLOTS][conv - 1][ch_total]; replay (rounds): [kGdnReplaySlots][replay_rows][ch_total].
// res_src (optional, when accumulate=true): read the residual to add from res_src instead of out (for ping-pong flush).
struct ShortConvLayer {
  float* win;
  float* replay;
};
void shortconv_pass(const float* x, int ldx, const float* w, const float* dyn, float* win, size_t win_stride,
                    int in_sel, int next_sel, int skip, float* replay, size_t replay_stride, int replay_sel,
                    int ch_off, int ch_total, int C, int conv, int n_heads, const DevParams* P, int rows, float* out,
                    int ldo, cudaStream_t st, bool accumulate = false, const float* res_src = nullptr,
                    bool fast = false);
void shortconv_fold(const ShortConvLayer* layers, int n, size_t win_stride, size_t replay_stride, int in_sel,
                    int out_sel, int replay_sel, int channels, int conv, const DevParams* P, int rows,
                    const int* rows_dev, bool skip_if_noop, cudaStream_t st);
// shortconv_fold of several sequences in one launch (a round of several sequences, regions/batch_rel.cpp): an entry
// a sequence, which a launch takes by value: its `n` layers (laid out alike for all of them: the strides, channels
// and conv) and its parameters; each one folded to the rows its last round accepted (its P->last_n + 1), its windows
// what shortconv_fold with rows_dev = &P->last_n writes them.  kRoundSeqs sequences at most (more: refused).
struct FoldSeq {
  const ShortConvLayer* layers;
  const DevParams* P;
};
struct FoldSeqs {
  FoldSeq e[kRoundSeqs];
};
void shortconv_fold_seqs(const FoldSeq* seqs, int n_seqs, int n, size_t win_stride, size_t replay_stride, int in_sel,
                         int out_sel, int replay_sel, int channels, int conv, bool skip_if_noop, cudaStream_t st);

// Optional fused K/V ShortConv parameters for rel_attn_prep in rounds (replaces 2 separate shortconv_pass launches).
struct KvShortConv {
  const float *k_w = nullptr, *v_w = nullptr;      // [kv_dim][conv]
  const float *k_dyn = nullptr, *v_dyn = nullptr;  // [rows][nkv][conv] (null for SWA)
  float* win = nullptr;
  size_t win_stride = 0;
  int in_sel = 0, next_sel = -1, skip = 0;
  float* replay = nullptr;
  size_t replay_stride = 0;
  int replay_sel = 0;
  int ch_total = 0, conv = 0;
};

// Fused Inkling-2 sublayer boundary for rounds (1..16 rows, a wide round's up to FLYX_MAX_WIDE_ROWS except with the
// norm in three bf16 parts; H <= 5120):
// shortconv_pass(post_raw) + residual update (+ optional res_push to bank) + attn_res_mix (+ optional rmsnorm).
// A row runs on 512 threads: one block, or on sm_90 and later a float4 row over a cluster of blocks
// (KernelOptions::sc_cluster of them).  Bit-identical to separate shortconv_pass + res_push + attn_res_mix +
// rmsnorm(_q8_split / _moe_q8; AttnQ8: rmsnorm_split's rows in 8 bits alone, for projections that all read them so).
struct SublayerPostConv {
  const float* post_raw = nullptr;
  const float* conv_w = nullptr;
  float* win = nullptr;
  size_t win_stride = 0;
  int in_sel = 0, next_sel = -1, skip = 0;
  float* replay = nullptr;
  size_t replay_stride = 0;
  int replay_sel = 0;
  int ch_off = 0, ch_total = 0, conv = 0;
  bool res_push = false;
};
enum class SublayerNorm { None, F32, MoeQ8, AttnQ8Split, AttnQ8 };
struct MoeScratch;
void shortconv_res_mix_norm(const SublayerPostConv& sc, const float* x_src, float* x_dst, float* bank, int n_blocks,
                            const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                            const float* norm_w, float norm_offset, float norm_eps, float* norm_y, int ldy,
                            const MoeScratch* msc, bool moe_mins, const DevParams* P, int rows, int H,
                            const Launch& L);
// shortconv_res_mix_norm of a round's rows for several sequences in one launch, the table as rel_attn_prep_seqs' (an
// entry a row: the RelSeq of the row's sequence, rows 0: none, the row left alone; the host's copy and the device's,
// written before the launch runs).  Row r of a sequence is row first + r of the launch's `rows` rows: of post_raw,
// x_src, x_dst, each bank block (blocks `rows` rows apart), each query's rows of mix_out (queries `rows` rows apart)
// and the norm's outputs (norm_y, the MoE scratch's 8-bit rows, the launch's split_out rows), convolved through its
// sequence's window and replay (RelSeq::win, replay) by its next_sel and skip with its parameters; sc gives post_raw,
// the weights, the strides, in_sel, replay_sel, the channels, conv and res_push (its win, replay, next_sel and skip
// are not read).  Each row, replay row and window the bits shortconv_res_mix_norm gives in a launch of the sequence's
// own rows.  Nothing of the table picks the kernel or a launch parameter (the host checks its entries, the kernel
// reads them): the launch is the same for every table, which a caller that keeps it for other tables relies on.
struct RelSeq;
void shortconv_res_mix_norm_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const SublayerPostConv& sc,
                                 const float* x_src, float* x_dst, float* bank, int n_blocks, const float* queries,
                                 int n_queries, float* mix_out, SublayerNorm norm_mode, const float* norm_w,
                                 float norm_offset, float norm_eps, float* norm_y, int ldy, const MoeScratch* msc,
                                 bool moe_mins, int H, const Launch& L);
// The blocks a float4 row of shortconv_res_mix_norm (seqs: of shortconv_res_mix_norm_seqs) runs over on this device
// under option sc_cluster = requested, for the kernel of this norm mode, query count and H: the cluster's size, or 1
// where the row takes one block (an image or a device before sm_90, a size other than 4 and 8, a kernel the device
// does not run over that many blocks).  A row that is not float4s takes one block whatever the option.
int sublayer_cluster(SublayerNorm norm_mode, int n_queries, int H, int requested, bool seqs);

// Relative-position-bias attention prep & attention (ops/attention/ref.h: l2_clip, log_pos_scale, attend_rel).
// prep: clips Q (with q_clip_w) and R (with r_clip_w), applies global log_pos_scale tau to Q & R, clips K,
// no-gamma RMSNorms V, and writes K/V to kv.slot_of(pos) (supports ring KV, binary16/FP8, and Strata low-bit copy).
void rel_attn_prep(const float* q_in, int ldq, const float* k_in, int ldk, const float* v_in, int ldv,
                   const float* r_in, int ldr, const float* q_clip_w, const float* r_clip_w, float qk_clip,
                   float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel,
                   int rows, const DevParams* P, int pos_sel, bool is_swa, float* q_out, float* r_out, KvRef kv,
                   cudaStream_t st, int pos_add = 0, int strata_base = 0, const KvShortConv* kv_sc = nullptr,
                   bool warp_heads = false);
// Materialize Strata low-bit codes and quantization grids for positions [pos_begin, pos_end) directly from exact
// K/V planes (FP8+scales or binary16, resident GPU or GPU-accessible pinned host memory).
void materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, cudaStream_t st,
                                int src_base = 0);
// Precompute relative-position bias table out[r, h, dist] = dot(rel_bias[dist], r_q[r, h]) for Strata attention.
void rel_bias_table(const float* r_q, const float* rel_bias, int nh, int d_rel, int rel_extent, int rows, float* out,
                    cudaStream_t st);
// Prefill window state for windowed host-RAM staged rel_attention (mirrors FlashWindow).
struct RelWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;  // [rows][nh][kFlashStateFloats(hd)]: M, L, A[hd] carried across windows
  bool first = true, last = true;
  // A prompt pass without key windows (state null) whose rows have keys beyond the bias extent: room for the rows'
  // softmax state, [rows][nh][kFlashStateFloats(hd)], with which the far key tiles run on a kernel of their own
  // (option attn_far_tiles; rel_far_pass says which passes gain).  Null: every tile on one kernel.  The same bits.
  float* far_state = nullptr;
};
// Whether a prompt pass of `rows` rows from `position` takes the far kernel on the launch's GPU: its rows times the
// keys its last row has beyond the bias extent are the launch's attn_far_pairs or more (KernelOptions: the pairs
// from which the second launch pays on that GPU, its own table's; 0: no pass does).  A group of 16 rows without far
// keys takes no part in it.
bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window);
// k_rel_round_gqa's split cap, fixed whatever the GPU and the rows of a launch (up to 2 splits/lane in
// rel_round_output): identical reduction order across GPUs and across plain vs speculative rounds (Gate 4).
constexpr int kAttnRelMaxSplits = 48;
// The splits of a round's partials with which rel_attention's kernel at head dim 128 has room for a row's far key
// tiles (option attn_round_far): its kAttnRelMaxSplits near splits and the 16 far ones after them.
constexpr int kRelRoundPartSplits = 64;
static_assert(kRoundSplits >= kRelRoundPartSplits, "a round's partials hold rel_attention's far partials too");
// Causal relative-position-bias attention with per-query sink, virtual 0 sink, optional sliding window & ring KV,
// optional prefill key windowing, and optional sigmoid(gate) multiply. out == nullptr writes fused split_out.
// q8 (a round's rows: 1..16, or a wide round's, Launch::round_rows; out == nullptr, no window state): the outputs
// in 8 bits where the output projection reads them, a warp a group of 32 within a head, not as bf16 parts.
// `partial` holds attention_partial_floats(rows, nh, hd, splits) floats.  A round's launch at head dim 128, three
// query heads a KV head and relative dim 16 over a cache of a slot a position takes a row's far key tiles on tensor
// cores (option attn_round_far) only with kRelRoundPartSplits splits or more: the far partials follow the
// kAttnRelMaxSplits near ones there.  With fewer splits every key of such a row goes to the float32 kernel: other
// bits for that row.
void rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                   const float* gate, int ld_gate, int nh, int nkv, int hd, int d_rel, int rel_extent, int window,
                   int rows, const DevParams* P, float* out, int ld_out, float* partial, int splits, const Launch& L,
                   int pos_add = 0, const RelWindow& win = {}, bool q8 = false);
// A sequence of a round of several (rel_attn_prep_seqs, rel_attention_seqs): its rows [first, first + rows) of the
// launch's row buffers, the cache its rows' K/V go to and its attention reads, its parameters, and its fused K/V
// ShortConv's window and replay buffers with their selectors (KvShortConv's win, replay, next_sel and skip).
struct RelSeq {
  KvRef kv;
  const DevParams* P = nullptr;
  float* win = nullptr;
  float* replay = nullptr;
  int first = 0, rows = 0;
  int next_sel = -1, skip = 0;
};
// rel_attn_prep of a round's rows (positions from P->position on) for several sequences in one launch.  The launch's
// table has an entry a row: entry r the RelSeq of the sequence row r belongs to (rows 0: none, the row's blocks do
// nothing).  `seqs` is the host's copy of it, `dev` the same entries in device memory, written before the launch
// runs: the kernels read their row's entry there, so their parameters name no sequence.  Row r of a sequence is
// row first + r of q_in, k_in, v_in, r_in, q_out, r_out and of kv_sc's dynamic taps, at position P->position + r,
// its K/V into its sequence's cache; kv_sc gives the weights, strides, channels and in_sel / replay_sel of the fused
// K/V ShortConv, each sequence its own window, replay, next_sel and skip.  Each row the bits rel_attn_prep gives it
// in a launch of its sequence's own.  false (nothing ran): sequences one launch does not take together (FP8 and
// binary16 caches, low-bit copies of different layouts).  What of the table picks its kernel or a launch parameter
// is part of rel_seqs_kernels.
bool rel_attn_prep_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q_in, int ldq, const float* k_in,
                        int ldk, const float* v_in, int ldv, const float* r_in, int ldr, const float* q_clip_w,
                        const float* r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor,
                        float log_alpha, int nh, int nkv, int hd, int d_rel, bool is_swa, float* q_out, float* r_out,
                        cudaStream_t st, const KvShortConv* kv_sc = nullptr);
// rel_attention of a round's rows (no prompt pass's kernels, no key windows) for several sequences in one launch of
// each of its kernels, the table as rel_attn_prep_seqs': row r of a sequence is row first + r of q, r, sink, gate,
// the partials and the output (out, or with out == nullptr the fused split_out of the launch's rows: q8 as
// rel_attention's), at position P->position + r over its sequence's keys.  Each row the bits rel_attention gives it
// in a launch of its sequence's own (the same kernels and splits; the per-head kernel with one row a block, which
// gives a row the same bits as four).  false (nothing ran; rel_attention_seqs_takes): FP8 and binary16 caches
// together; a head dim rel_attention does not take; or, where a sequence's own launch would take far key tiles on
// tensor cores (option attn_round_far: rel_attention's condition), caches of a slot a position together with ring
// caches, whose launch has no far kernel.  What of the table picks its kernels or a launch parameter is part of
// rel_seqs_kernels.
bool rel_attention_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q, const float* r,
                        const float* rel_bias, const float* sink, int ld_sink, const float* gate, int ld_gate, int nh,
                        int nkv, int hd, int d_rel, int rel_extent, int window, float* out, int ld_out, float* partial,
                        int splits, const Launch& L, bool q8 = false);
// rel_attention_seqs' rule, which it asks first: whether it takes the rows of table `seqs` together with these
// parameters (false where it returns false), for a caller that must know ahead of the launch (a graph of a round's
// rows: regions/batch_rel.cpp rel_one_launch).
bool rel_attention_seqs_takes(const RelSeq* seqs, int rows, int nh, int nkv, int hd, int d_rel, int rel_extent,
                              int window, int splits, const Launch& L);

// What of a table (the host's copy, `rows` entries) picks the kernels and launch parameters of rel_attn_prep_seqs
// and of rel_attention_seqs with `splits` splits: its sequences' caches' kind (FP8 or binary16, with a low-bit copy
// or without, the copy's layout, a slot a position, a ring or both kinds, the lean key loop's or not).  Tables of
// equal values launch the same kernels, to read their own entries: a caller that keeps a launch for other tables (a
// graph of a round's rows) keeps it for those.  -1: sequences neither takes together (they return false); rings
// beside caches of a slot a position, which rel_attention_seqs alone refuses where a sequence's own launch would
// take far key tiles (rel_attention_seqs_takes), have a value of their own.  A launcher of several sequences' rows
// that comes to pick a kernel or a launch parameter by something else of its table gives that a part of this value
// in the same change.
int rel_seqs_kernels(const RelSeq* seqs, int rows, int hd, int splits);

// shortconv_pass of a round's rows (1..FLYX_MAX_ROWS) for several sequences in one launch, the table as
// rel_attn_prep_seqs' (an entry a row, the host's copy and the device's): row r of a sequence is row first + r of x,
// dyn, out and res_src, convolved through the sequence's own window and replay (RelSeq::win, replay) by its next_sel
// and skip, with its parameters; the other operands are shortconv_pass's.  Each row, replay row and window the bits
// shortconv_pass gives in a launch of the sequence's own.  Nothing of the table picks the kernel or a launch
// parameter: the launch is the same for every table.
void shortconv_pass_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* x, int ldx, const float* w,
                         const float* dyn, size_t win_stride, int in_sel, size_t replay_stride, int replay_sel,
                         int ch_off, int ch_total, int C, int conv, int n_heads, float* out, int ldo, cudaStream_t st,
                         bool accumulate = false, const float* res_src = nullptr);

// Sparse MoE routing, SiTU activation, and row-independent expert GEMMs (ops/moe/ref.h, ops/activation/ref.h).
struct ExpertMat {
  int n_experts = 0;
  int N = 0;
  const bf16* w = nullptr;
  const uint8_t* q = nullptr;
  const uint8_t* s = nullptr;
  const float* rs = nullptr;  // [n_experts] per-expert F32 scale
  BlockMat blk{};             // packed GGML blocks, rows = n_experts * N
  bool packed() const { return blk.data != nullptr; }
};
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
  float* down_buf = nullptr;   // [max(chunk_rows, group_rows) * max_top_k * max(H, 2 I)]: the down GEMM's outputs, and
                               // a bf16 experts' pass's gate | up ahead of their activation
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
  // Every MoE layer gpt-oss's (flyx_bmodel's need.moe_mxfp4: mxfp4_pass_moe; chunk_rows the whole pass): a pass of
  // more than FLYX_MAX_ROWS rows on MXFP4 experts with 8-bit inputs takes moe_mxfp4_q8_pass (option moe_mmq=1).  The
  // MXFP4 layers of other models (Gemma 4's among them: GELU is not the clamped SwiGLU) take the 64-row kernel of every
  // moe_mmq_type, with option moe_mmq=0 the kernels with the rounds' bits (tasks of 16 or 32 rows).
  bool mxfp4_passes = false;
  // Rows whose pairs and tasks the scratch holds at once (0: chunk_rows): pairs, tasks and down_buf are sized for
  // group_rows * max_top_k pairs.  The prompt passes' NVFP4 kernels group that many rows at a time.
  int group_rows = 0;
  // The inputs of NVFP4 experts with NVFP4 inputs (moe_nvfp4=2): a group's rows as moe_quant_a4 leaves them
  // (moe_a4_bytes of them; null: none, those passes take bf16 inputs).
  uint8_t* a4 = nullptr;
  size_t a4_bytes = 0;
};
// ---- NVFP4 experts with NVFP4 inputs in prompt passes (sm_120a block-scaled FP4 tensor cores; moe_nvfp4=2) ----
// FP4 terms an input value takes: its NVFP4 rounding, then the rounding of what that leaves under the same row scale.
constexpr int kMoeA4Terms = 2;
// The rows of moe_w4a4's tasks (group_tasks over a prompt pass's routed pairs).
constexpr int kMoeA4Rows = 64;
constexpr int kMoeA4RowsWide = 128;
// Whether this build has the kernels and the device runs them (compute capability 12.0).
bool moe_w4a4_supported();
// The bytes moe_quant_a4 writes for `rows` rows of K values: codes [kMoeA4Terms][rows][K/2], block scales
// [kMoeA4Terms][rows][K/16] (each part at a 256-byte boundary), the rows' 1 / g [rows].
size_t moe_a4_bytes(int rows, int K);
// float32 rows x [rows][ldx] (K % 16 == 0) -> those planes: the row scale g = 6 * 448 / max|x|, per 16 values an e4m3
// scale and e2m1 codes (quantize_rows_nvfp4's rounding, bit for bit), then the same of the rest x g - c s in float32.
void moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L);
// The expert GEMM of a prompt pass's group on those planes (a_rows rows: gate|up the tokens', down the pairs') and
// the experts' NVFP4 planes, over sc's tasks of up to tile_rows (64 or 128) pairs: paired (stacked gate|up, I_or_H = I):
// mact's activation (fuse; kernels.cuh MoeAct, its biases by the tasks' experts) or both raw columns of each output; else
// the raw columns [pairs][ld_out] (gate|up) or the down projection into down_buf's rows (is_down).  K % 128 == 0, or
// K % 64 == 0 where it is not paired.
// out16 (is_down): the pairs in binary16 at out (MoeScratch::down16), each rounded once from its float32 value.
struct MoeAct;
void moe_w4a4(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W, int I_or_H, int K,
              int top_k, const MoeAct& mact, bool fuse, float* out, int ld_out, const MoeScratch* sc, int max_tiles,
              const Launch& L, bool out16 = false, int tile_rows = kMoeA4Rows);
// The rows of x in 8 bits where the expert GEMMs on packed blocks read them (sc.q8_a): a scale per 32 values and
// the integers in place, not in round_q8_at's order; mins: also the scale times the sum of each 16 integers, which
// a format with minima takes (moe_q8_mins).
void moe_stage_q8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, cudaStream_t st);
// A round's norm before a sparse MoE for both its readers at once (1..16 rows, n % 32 == 0): the float32 rows the
// router reads (y), rmsnorm's bits, and what moe_stage_q8 makes of them for the gate|up GEMM.
void rmsnorm_moe_q8(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                    int n, const MoeScratch& sc, bool mins, cudaStream_t st);
// Scores of the experts for the first row of x. The caller orders the input lifetime independently of the L2 reads.
void moe_guess_scores(const float* x, const float* norm_w, float norm_offset, const bf16* router_b16,
                      const float* router_f32, const float* bias, bool sigmoid, int E, int H, float* scores,
                      cudaStream_t st);
// Prefetch only immutable expert planes from private scores: of the n best-scored experts (0 or less: all top_k), the
// planes the bits of `planes` name (gate|up codes 1, their scales 2, down codes 4, their scales 8).
void moe_prefetch(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gu, const ExpertMat& down,
                  int planes, int n, cudaStream_t st);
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
// l2_warm's pieces from KernelOptions::ahead_blocks blocks at most, as many as the GPU's bus keeps up with; the
// kernel ends once its pieces are in, so the stream is one no other work queues on.  False, nothing launched: no
// blocks to ask from (ahead_blocks 0), a GPU before sm_90, no bytes.  Changes no result.
bool blocks_ahead(const L2Ranges& r, const Launch& L);
// logit_bias [E] (null: none): added to each row's logits before the gating (gpt-oss's router bias); bias shifts the
// selection alone.  expert_scale [E] (null: none): each routed weight times its expert's scale, after the
// normalization and route_scale (Gemma 4's per-expert scale).
void moe_route(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
               bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out, const Launch& L,
               const float* logit_bias = nullptr, bool force_generic = false, const float* expert_scale = nullptr);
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
// expert with no gate, whose up GEMM is I rows wide and never fuses its activation (moe_layer).  bias (null: none):
// the experts' gate | up biases [E, 2 I], gate's I then up's, added to g and u first.
struct MoeAct {
  int kind = FLYX_MOE_SWIGLU;
  float a = 0.f, b = 0.f;
  const float* bias = nullptr;
};
// Whether an activation is SwiGLU or SiTU with no biases: SiTU's two betas (moe_situ_beta, moe_situ_linear_beta: 0
// for SwiGLU) say all of it, as the expert kernels' instances without a MoeAct and the kernels taking betas
// (hybrid_finish, the CPU path, situ_rows) read it, and moe_situ=exact's sequence applies to it.  The others (gpt-oss's
// clamped SwiGLU, GELU's tanh form, gate|up biases) take instances of their own, on MXFP4 blocks, NVFP4 planes outside
// their q8 rounds and bf16 rows alone (bind.cpp refuses them on the others), but GELU with no biases on GGML blocks:
// every block type's instances without a MoeAct take it as a beta below zero (moe_blocks_impl.cuh kMoeGeluBeta), so
// bind.cpp lets it through on all of them.
inline bool moe_act_base(const MoeAct& a) {
  return !a.bias && (a.kind == FLYX_MOE_SWIGLU || a.kind == FLYX_MOE_SITU);
}
inline float moe_situ_beta(const MoeAct& a) { return a.kind == FLYX_MOE_SITU ? a.a : 0.f; }
inline float moe_situ_linear_beta(const MoeAct& a) { return a.kind == FLYX_MOE_SITU ? a.b : 0.f; }
// rows (r: a row and one of its experts, eidx[r]) of gate | up [2 I] -> act's activation [I]; SwiGLU and SiTU with
// no biases (moe_act_base) as situ_rows writes them, exact as it takes it, the others with no exact form.
void moe_act_rows(const float* gu, int ld_gu, int I, const MoeAct& act, const int* eidx, float* out, int ld_out,
                  int rows, cudaStream_t st, bool exact = false);
// The staged packed expert dp4a GEMMs' configurations (variants/candidates.toml, moe_dp4a), all with the same bits:
// output columns a warp (gate/up pairs where the activation is fused) and K/32 units a lane has in flight; columns 0
// and units 0, the original tiles, which every block type compiles (kMoeDp4aTypes compile the others).  _name:
// "original" or "<columns>x<units>"; _compiled: whether this build compiles configuration `cfg` for block type
// `dtype`, op kind (`fused_gate_up`) and row band (`rows == 1` vs `rows > 1`) on the loaded device architecture (with
// FLYX_TUNE_CANDIDATES every one of kMoeDp4aTypes for all ops/rows, else the fused gate|up rules reached on this
// architecture); moe_gate_up_dp4a: the configuration the rules (moe_gate_up) give a fused gate|up GEMM of `rows` rows
// of block type `dtype` on a GPU of tuning table `tuning`.  Down GEMMs and unfused projections take the original
// tiles, unless KernelOptions::moe_dp4a says otherwise.
struct MoeDp4aConfig {
  int columns, units;
};
extern const MoeDp4aConfig kMoeDp4aConfigs[];
extern const int kMoeDp4aConfigCount;
const char* moe_dp4a_name(int cfg);
bool moe_dp4a_compiled(int dtype, int cfg, bool fused_gate_up = true, int rows = 2, bool is_down = false);
int moe_gate_up_dp4a(int tuning, int dtype, int rows);
int moe_down_dp4a(int tuning, int dtype, int rows);
// What one of a fused round's MoE kernels may leave for the next without a staging launch between them, the
// round's 1..16 rows in one chunk of the scratch.  moe_round_q8: the gate|up GEMM on W reads rows staged in 8 bits
// (q8_ready below: staged already, by rmsnorm_moe_q8); moe_round_bf16_down: the NVFP4 down GEMM in MMA mode (L's
// options without moe_vec) reads bf16 rows (act_bf16 below: where the gate|up GEMM wrote them).
bool moe_q8_mins(const ExpertMat& W);
// The kernels the options give NVFP4 experts' rounds: moe_vec's vector kernels, else moe_nvfp4_rounds.
inline int nvfp4_rounds_of(const KernelOptions& k) { return k.moe_vec ? kNvfp4RoundsVec : k.moe_nvfp4_rounds; }
// The kernels NVFP4 experts take in a call of `rows` rows (kNvfp4Rounds*): option moe_vec's vector kernels at every
// width; else KernelOptions::moe_nvfp4_rounds for a round's rows (Launch::round_rows) and a pass of 16 rows or fewer
// (Launch::pass_rows where the caller names it, else the call's rows), so plain decoding, verification and the passes
// that compute as rounds share one order (numerics classes R and K); a longer prompt pass the tensor cores.
// moe_nvfp4_vec: whether that is the vector kernels, whose order a CPU can reproduce.
int moe_nvfp4_rounds_kind(const Launch& L, int rows);
bool moe_nvfp4_vec(const Launch& L, int rows);
// Whether a call of `rows` rows over W computes the activation as situ_exact.h does: option moe_situ=exact, W's rounds
// on 8-bit inputs (GGML blocks, NVFP4 under moe_nvfp4_rounds=q8), in a round (Launch::round_rows) or a pass of 16 rows
// or fewer, the rows the CPU path computes too; situ_rows takes it for the unfused rows of such a call.
bool moe_situ_exact(const Launch& L, int rows, const ExpertMat& W);
// An NVFP4 ExpertMat as the packed 8-bit block type the q8 rounds take (FLYX_DT_GGML_NVFP4: its Q plane the payload,
// its S plane the scales, two e4m3 bytes a 32-value block, its gains): what moe_bank_gate_up and moe_bank_down run
// in a call moe_nvfp4_rounds_kind gives kNvfp4RoundsQ8.  Other mats unchanged.
ExpertMat nvfp4_q8_view(const ExpertMat& W);
bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc);
// The same for the kernels a call of these options takes: NVFP4 experts too where their rounds take 8-bit inputs.
bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
bool moe_round_q8_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
bool moe_round_bf16_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);
// gate_up over selected experts eidx [rows, top_k]: fuse_act=false writes [rows*top_k, 2*I];
// fuse_act=true applies act in registers and writes [rows*top_k, I] (bit-identical to unfused + moe_act_rows).
// act_bf16 (with fuse_act and moe_round_q8): the activations there in bf16, each rounded to nearest as staging
// rounds it, not in out; storage of its own, as sc->bf16_a lies over the 8-bit rows this GEMM is reading.
// act8 (with fuse_act and moe_mxfp4_act8_staged): the activations there as moe_down's staging would leave them for
// its pass kernel, not in out: [rows * top_k][I] bytes (e4m3 codes, or int8), then their scales [rows * top_k][I / 32]
// (ue8m0 bytes, or float32); storage of its own too, on 16 bytes.  MXFP8's: the down pass reads a row's scales of a
// span as the 4-byte words holding them, up to 19 bytes past the last row's last, so the storage holds 20 bytes past
// the scales; and each chunk of sc's chunk_rows rows starts its scales on a 4-byte word (chunk_rows top_k I / 32 a
// multiple of 4 where rows > chunk_rows: refused otherwise).
// Returns the rows a work tile holds of the grouping by expert it leaves in sc for all `rows` at once (0: none),
// what moe_down takes as `grouped` for the same eidx and rows.
// SwiGLU directly into MoeScratch's contiguous 8-bit layout (sc.q8_a/q8_d/q8_s) for packed expert down projections
// (I % 32 == 0, and I % 128 == 0 when mins is true; bit-identical to swiglu followed by moe_stage_q8).  act
// FLYX_MOE_RELU2: a gateless expert's, gu its up [I] a row (moe_act_rows then moe_stage_q8, bit for bit).
void swiglu_moe_q8(const float* gu, int ld_gu, int I, int rows, const MoeScratch& sc, bool mins, cudaStream_t st,
                   int act = FLYX_MOE_SWIGLU);
int moe_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                const MoeAct& act, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                bool q8_ready = false, bf16* act_bf16 = nullptr, uint8_t* act8 = nullptr,
                const ExpertMat* W_up = nullptr);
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
void moe_mxfp4_mxfp8_pass(bool fuse_act, bool is_down, int tok, const uint8_t* xa, const uint8_t* xs,
                          const ExpertMat& W, int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles,
                          int top_k, MoeAct mact, float* out, int ld_out, const Launch& L, uint8_t* oq = nullptr,
                          uint8_t* os = nullptr);
// MXFP4 experts with bf16 inputs (FLYX_ACT_BF16) on the bf16 tensor cores (moe_mxfp4_bf16.cu): float32 rows staged as
// bf16 with each 32-value block's values in the pairs (c, c + 16) (K a multiple of 32); the rows a task of the MXFP4
// expert GEMMs (these and moe_mxfp4_mxfp8_mma) for `pairs` (row, expert) pairs over n_experts (16 or 32: the same
// bits); and the expert GEMM over the tasks sc holds (grouped bm rows a task) of the staged rows xa [rows][K]: is_down
// the down projection, else gate | up, fuse_act its activation.
struct ExpertGroupTable;

void moe_mxfp4_bf16_stage(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L);
int moe_mxfp4_bm(int pairs, int n_experts);
void moe_mxfp4_bf16_mma(bool fuse_act, bool is_down, int bm, const bf16* xa, const ExpertMat& W, int N_work, int I_or_H,
                    int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out, int ld_out,
                    const Launch& L, const ExpertGroupTable* gt = nullptr);
// The same products for a prefill pass (more than FLYX_MAX_ROWS rows): one float32 sum an output in K's order, every
// tile shape the same bits (within float32 sums of the rounds' kernel above); tok rows a task, the tasks grouped so
// (moe_mxfp4_bf16_pass_plan: a launch a class of experts, sc the class's tasks).
// out16 (gate|up with its activation alone): the activations written in bf16 as moe_mxfp4_bf16_stage lays them out
// (the down GEMM's input, ld_out a row), in place of out.
void moe_mxfp4_bf16_pass(bool fuse_act, bool is_down, int tok, const bf16* xa, const ExpertMat& W, int N_work,
                         int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact, float* out,
                         int ld_out, const Launch& L, bf16* out16 = nullptr, const ExpertGroupTable* gt = nullptr);
// Whether a pass of `rows` on these MXFP4 experts with bf16 inputs takes its gate|up's activations in bf16 straight
// into the down GEMM (moe_gate_up's and moe_down's act_bf16; the same bits as staging them).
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
// moe_stage_q8 stages them (int8 [pairs][I_or_H], float32 scales [pairs][I_or_H / 32]), in place of out.
// Its copies' offsets are 32-bit, as moe_mxfp4_bf16_pass's (moe_mxfp4_pass_offsets_fit).
int moe_mxfp4_q8_pass_rows(int pairs, int n_experts, bool f32_gate_up);
void moe_mxfp4_q8_pass(bool fuse_act, bool is_down, int tok, const int8_t* xa, const float* xs, const ExpertMat& W,
                       int N_work, int I_or_H, int K, const MoeScratch& sc, int max_tiles, int top_k, MoeAct mact,
                       float* out, int ld_out, const Launch& L, int8_t* oq = nullptr, float* os = nullptr,
                       const ExpertGroupTable* gt = nullptr);
// Whether a pass of `rows` on these MXFP4 experts with MXFP8 or 8-bit inputs (8-bit: the pass kernel's, sc's
// mxfp4_passes and option moe_mmq) takes its gate|up's activations staged for the down GEMM by the gate|up pass kernel
// (moe_gate_up's and moe_down's act8; the same bits as staging them).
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
inline constexpr int kMoeBf16PassConfigs[] = {0, 2, 3, 4, 5, 6, 7};
bool moe_bf16_pass_takes(int K);
void moe_bf16_pass(bool is_down, const bf16* xa, const ExpertMat& W, int N, int K, const MoeScratch& sc, int max_tiles,
                   int top_k, float* out, int ld_out, const Launch& L);
// Weighted down-projection: out[r, n] (=|+=) sum_{k=0..top_k-1} ew[r, k] * (down_{eidx[r, k]}(act[r * top_k + k])[n]
// + bias[eidx[r, k], n]) (bias [E, H], null: none).
// act_bf16 (with moe_round_bf16_down): its input [rows*top_k, K] in bf16 already, read in place of act.
// act8 (with moe_mxfp4_act8_staged): its input staged already, as moe_gate_up's act8 leaves it (its storage and
// chunks, for this K), read in place of act.
// grouped: moe_gate_up's return for these eidx and rows, sc untouched since; its work tiles are taken where they are
// the ones this GEMM would group (0: group them here).
// q8_ready: sc->q8_a/q8_d/q8_s already holds the staged 8-bit activations (e.g. from swiglu_moe_q8).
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
// then (w set): the next block's norm of the rows out holds after, in 8 bits as rmsnorm_split writes them (its q8): in
// the weighted sum's launch (moe_weighted_sum_norm) on more than 16 rows of MXFP4 experts with bf16 or MXFP8 inputs, or
// a pass's 8-bit ones, where H % 32 == 0, H <= 8192 (any top_k), ld_out % 4 == 0 and out and bias lie on 16 bytes;
// else by rmsnorm_split after it.  The same bits either way.
struct NextNorm {
  const float* w = nullptr;
  float offset = 0.f, eps = 0.f;
};
void moe_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
              int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
              const bf16* act_bf16 = nullptr, int grouped = 0, const float* bias = nullptr,
              const uint8_t* act8 = nullptr, NextNorm then = {}, bool q8_ready = false);
// The weighted sum of a pass's down rows (k_moe_weighted_sum's: out[r] (=|+=) sum_k ew[r, k] (down[r, k] +
// bias[eidx[r, k]]), its sums column by column) and the norm of the rows it leaves in 8 bits (rmsnorm_split's q8 rows,
// k_rmsnorm's sums), the rows r0 .. r0 + rows of a pass of total_rows: more than 16, H % 32 == 0, H <= 8192, any top_k
// (up to 8 its weights in registers, past 8 read as the sum reaches them: the same FMAs).
void moe_weighted_sum_norm(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                           bool accumulate, const int* eidx, const float* bias, const NextNorm& norm, int rows, int r0,
                           int total_rows, const Launch& L);

// Cold slots use a valid temporary expert until the CPU result replaces them.
struct ResidentRoutes {
  int* ids = nullptr;
  int experts = 0;
  int* host_ids = nullptr;
  const float* input = nullptr;
  float* host_input = nullptr;
  int width = 0;
  uint32_t* ticket = nullptr;
  uint32_t generation = 0;
};
// A round's plan for gathering only its host-resident experts (ids: physical experts of `pairs` pairs, at most
// kGatherPlanPairs).  Pair p keeps its id where resident[id], or once `copies` copies are taken; else its expert's
// copy is `rank`, the experts' order of first occurrence, and p's id becomes split + rank.  copy_slot[p]: the copy pair
// p makes (its expert's first pair), -1 none.  One block.
constexpr int kGatherPlanPairs = 1024;
void gather_plan(const int* ids, int pairs, const uint8_t* resident, int split, int copies, int* out_ids,
                 int* copy_slot, cudaStream_t st);

// ---- hybrid cold experts (hybrid.cu, weight-offload.md) ----------------------------------------------------------
// A round of up to kHybridMaxRows rows hands the gate|up of some of its host-resident experts to the CPU through a
// sequence's mailbox: hybrid_publish picks them and rings, the GPU's gate|up GEMM runs on ids_out (their pairs -1),
// hybrid_wait takes the CPU's answer or, past wait_us, gives up on it, and hybrid_finish writes those pairs' gate|up
// (the CPU's sums, or its own) where the GEMM writes the others'.
constexpr int kHybridPublishPairs = 256;  // a round's pairs a publish takes: its block's threads
struct HybridPublish {
  const int* slots = nullptr;   // the round's pairs' expert slots (moe_idx), rows * top_k
  const int* ids = nullptr;     // the gate|up GEMM's expert ids for them (the slots, or gather_plan's)
  const int* copies = nullptr;  // gather_plan's copy slots (null: no gather)
  int rows = 0, top_k = 0, experts = 0;
  const uint8_t* cpu_ok = nullptr;  // [experts] by slot: the CPU can read the expert's gate|up pages
  flyx_cold_split split{};  // optional post-routing policy, by value for graph capture
  HybridTake take;  // how many of a visit's candidates the CPU takes, by their count
  const int8_t* q8_a = nullptr;     // the round's staged 8-bit inputs and their groups' scales (MoeScratch)
  const float* q8_d = nullptr;
  const float* q8_s = nullptr;      // [rows][K / 16] sub-block sums, saved into box->ds() for late whole-expert Q4_K
  const float* xf = nullptr;        // NVFP4 vector rounds: the round's float32 inputs [rows][K] instead
  int K = 0, N = 0, dtype = 0;      // inputs, gate|up columns (2 I), block type (FLYX_DT_NVFP4: 3D NVFP4 experts)
  // The gate|up (or gate) weights (ExpertMat::blk.data and .scales; NVFP4: ::q and ::s) and an expert's bytes of each.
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
  int* copies_out = nullptr;          // gather_plan's copy slots without the CPU's (with copies)
};
void hybrid_publish(const HybridPublish& a, cudaStream_t st);
void hybrid_wait(HybridMailbox* box, HybridVisit* visit, int wait_us, cudaStream_t st);
// Device-side lookup table for resolving physical expert `e` across per-group fixed-VA buffers:
//   g = e / group_experts, local_e = e % group_experts
//   base = group_base[g] (either rec.device_ptr() for resident/streamed groups or rec.host_ptr() for host_read)
//   W = base + data_off, D = base + scales_off, RS = has_rs ? (base + rs_off) : nullptr.
struct ExpertGroupTable {
  const uint8_t* const* group_base = nullptr;
  size_t data_off = 0;
  size_t scales_off = 0;
  size_t rs_off = 0;
  int group_experts = 0;
  int has_rs = 0;
};
struct HybridFinish {
  const HybridMailbox* box = nullptr;
  const HybridVisit* visit = nullptr;
  const int8_t* q8_a = nullptr;  // the round's staged inputs, for the pairs the GPU computes itself
  const float* q8_d = nullptr;
  const float* q8_s = nullptr;
  const float* xf = nullptr;     // NVFP4: the round's float32 inputs [rows][K]
  const uint8_t* W = nullptr;    // the gate|up (or gate) weights (ExpertMat::blk.data, .scales, .rs; NVFP4: ::q, ::s, ::rs)
  const uint16_t* D = nullptr;
  const uint8_t* S = nullptr;    // NVFP4: the e4m3 scales
  const float* RS = nullptr;
  const uint8_t* W_up = nullptr;  // separately stored up weights for fused late fallback (packed / NVFP4 q8)
  const uint16_t* D_up = nullptr;
  const float* RS_up = nullptr;
  int N = 0, I = 0, K = 0, top_k = 0;
  int col_off = 0;               // unfused mailbox column offset (0 for stacked or gate, I for separately stored up)
  float situ_beta = 0.f, situ_linear_beta = 0.f;
  bool exact_situ = false;       // the 8-bit types' activation as the round's GEMM computes it (moe_situ_exact)
  bool only_if_late = false;     // whole-expert mode: skip when !visit->late (CPU already computed down into box->out)
  float* out = nullptr;          // as the gate|up GEMM writes: fused moe_act (or act_bf16), else the raw rows
  int ld_out = 0;
  bf16* act_bf16 = nullptr;
  // Optional paged Class 4 expert_group table (group_base != nullptr: late GPU fallback resolves per-group pointers).
  ExpertGroupTable gt{};
  ExpertGroupTable gt_up{};
};
// pairs: a bound on the visit's CPU pairs (its grid's).  Only the types the pool takes (cold_split_dot_type); NVFP4
// takes the vector kernel's products (k_moe_nvfp4_vec), whose rounds the CPU reproduces.
void hybrid_finish(const HybridFinish& a, int dtype, bool fuse_act, int pairs, cudaStream_t st);
// Whole-expert mode late fallback: stage moe_act[visit->pair[q]] into sc.q8_a/q8_d (and q8_s when mins) only when
// visit->late != 0.
void hybrid_stage_q8_late(const HybridVisit* visit, const float* act, int ld_act, int K, const MoeScratch& sc,
                          int pairs, cudaStream_t st, bool mins = false);
// Whole-expert mode down landing: copy box->out()[q] into down_buf[pair] when !late, else compute down from sc.q8.
void hybrid_finish_down(const HybridFinish& a, int dtype, int pairs, cudaStream_t st);

void moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid, cudaStream_t st,
                   ResidentRoutes resident = {});

// What a MoE stage buffer (MoeScratch's aliased q8_a / bf16_a / a4 views) holds of one projection's inputs, whole:
// nothing, the FP4 planes (moe_quant_a4), the bf16 rows, or the 8-bit rows without or with their 16-value sums.
enum class MoeStaged : int { none = 0, a4, bf16, q8, q8_mins };
// For a bank, group just its routed pairs and leave down rows in sc->down_buf for one final ordered reduction.
struct BankRange {
  int first = -1, count = 0;
  // Option moe_stage_once: the caller's record of what the stage buffer holds of this projection's inputs, shared by
  // the bank calls of one projection of one layer, which all read the same rows (gate|up the normed rows, down the
  // activations).  A call that takes its rows in one chunk stages nothing when an earlier call left them whole in the
  // form it reads; every staging updates the record.  null: each call stages its own (the same values either way).
  MoeStaged* staged = nullptr;
};
struct BankDispatch {
  BankRange range;
  bool defer_reduce = false;
};
// A bank's ids are its slots, not experts: biases (act.bias, the down's) on a bank are refused.
bool moe_grouped_blocks_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                              const Launch& L);
int moe_bank_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                     const MoeAct& act, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                     bool q8_ready, bf16* act_bf16, BankRange bank, uint8_t* act8 = nullptr,
                     const ExpertMat* W_up = nullptr, const ExpertGroupTable* gt = nullptr,
                     const ExpertGroupTable* gt_up = nullptr, int grouped_in = 0);
void moe_bank_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, BankDispatch dispatch,
                   const float* bias = nullptr, bool q8_ready = false, const ExpertGroupTable* gt = nullptr,
                   const uint8_t* act8 = nullptr);

// ---- DSpark drafter kernels (dspark.cu) -----------------------------------------------------
// Maximum feature_tap planes passed by value to dspark_ctx_mix_norm_taps.
constexpr int kMaxPagedTaps = 32;
// Weighted sum of n_taps tapped features [rows, ld_feats] -> RMSNorm -> out [rows, H].
void dspark_ctx_mix_norm(const float* feats, int ld_feats, const float* mix, const float* norm_w, float eps, int n_taps,
                         int rows, int H, float* out, cudaStream_t st);
// Paged variant of dspark_ctx_mix_norm reading separate [rows, H] tap planes with identical FMA/sum order.
void dspark_ctx_mix_norm_taps(const float* const* taps, const float* mix, const float* norm_w, float eps, int n_taps,
                              int rows, int H, float* out, cudaStream_t st);
// Initialize DSpark draft block: row 0 = rmsnorm(anchor_emb, tok_norm), rows 1..B-1 = mask_embd[0..B-2],
// *prev_out = P->anchor, state_out[0..markov_rank) = 0.
void dspark_prep_block(const DevParams* P, const float* anchor_emb, const float* tok_norm_w, float eps,
                       const float* mask_embd, int B, int H, float* dx, int* prev_out, float* state_out,
                       int markov_rank, cudaStream_t st);
// Non-causal block-uniform attention over context [max(0, P->position - window + 1), P->position) plus B block rows.
void dspark_block_attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int B, int window,
                            float scale, const DevParams* P, float* out, int ld_out, float* partial, int splits,
                            const Launch& L, int ring = 0);
// The blocks of several sequences in one launch of each kernel (a group of a round's sequences that draft together,
// regions/batch_rel.cpp): the sequences' block rows one after the other in the launch's rows, an entry a sequence,
// which a launch takes by value: its parameters, its rows of the launch (first, rows) and, for a layer's attention,
// its drafter cache of that layer, the layer's window, the cache's ring and sink.  A sequence's rows are what the
// launches of that sequence alone give.
struct DSparkBlockSeq {
  const DevParams* P;
  kv16* K;
  kv16* V;
  int first, rows;
  int window, ring, sink;
};
struct DSparkBlockSeqs {
  int n;
  DSparkBlockSeq e[kDraftGroupSeqs];
};
// Sequence i's anchor (its P->anchor) into tokens[i]: the rows of the anchors' embedding.
void dspark_anchors(const DSparkBlockSeqs& seqs, int* tokens, cudaStream_t st);
// dspark_prep_block of every sequence's block: its rows of dx (from row `first`), from anchor_emb's row i (ld_emb
// apart), with prev_out[i] and state_out's row i (markov_rank apart).
void dspark_prep_block_seqs(const DSparkBlockSeqs& seqs, const float* anchor_emb, int ld_emb, const float* tok_norm_w,
                            float eps, const float* mask_embd, int H, float* dx, int* prev_out, float* state_out,
                            int markov_rank, cudaStream_t st);
// attn_prep of every sequence's block rows (qkv's rows [q heads | k | v] at the column offsets, the rotary over the
// whole head): a sequence's row at its position + (the row within its block), q into q_out's rows, K and V into the
// sequence's binary16 cache (saturating; its ring's slot where it has one).
void dspark_attn_prep_seqs(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm,
                           const float* k_norm, float norm_offset, float eps, double theta, int nh, int nkv, int hd,
                           const DSparkBlockSeqs& seqs, float* q_out, cudaStream_t st);
// dspark_block_attention of every sequence's block rows, each over its own cache from its own position; q, out and
// partial hold the launch's rows.
void dspark_block_attention_seqs(const float* q, int nh, int nkv, int hd, const DSparkBlockSeqs& seqs, float scale,
                                 float* out, int ld_out, float* partial, int splits, const Launch& L);
// The draft steps' kernels take `rows` sequences in a launch, a row a sequence (row r: seqs.e[r]; the sequences'
// state, joint and Markov rows one after the other): a row is what a launch of that sequence alone gives.
// Pack the Markov RNN's input rows [state (Rk) | w1_row (Rk, untouched if w1_rows is null) | hidden (H) | f_rnn (H:
// the sequence's hidden ring at its position - 1)] into joint_out, 2 Rk + 2 H a row.
void dspark_markov_pack(const DSparkSeqs& seqs, int rows, const float* state, const float* w1_rows,
                        const float* hidden, int Rk, int H, float* joint_out, cudaStream_t st);
// Markov RNN gate update: joint = joint_out + joint_bias -> update state [rows][Rk] in place and write markov_out
// [rows][Rk] (joint_out 3 Rk a row).
void dspark_markov_gate(const float* joint_out, const float* joint_bias, int Rk, float* state, float* markov_out,
                        int rows, cudaStream_t st);
// Combine base + bias + w2_b (nullable), apply optional softcap, write to out (may alias base).
void dspark_combine_logits(const float* base, const float* bias, const float* w2_b, int V, float softcap, float* out,
                           cudaStream_t st);
// Commit each sequence's picked token prev_tok[r] (or its oracle's when its P->oracle_len > 0) to its drafts[step]
// and prev_tok[r].
void dspark_pick_step(const DSparkSeqs& seqs, int rows, int step, int* prev_tok, cudaStream_t st);

}  // namespace flyx::cuda
