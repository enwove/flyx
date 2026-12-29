// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The choices the shapes do not settle (KernelOptions, one set per loaded model).  Apart from types.cuh, where
// a Launch only points at them, so that a new option rebuilds the kernels that read options and no others.
#pragma once

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

// Choices the shapes do not settle: one set per loaded model (the backend's
// options), the defaults in tests and benchmarks.
enum AttnImpl : int { kAttnAuto = 0, kAttnSplit = 1, kAttnPerHead = 2 };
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
// The experts' and a dense SwiGLU MLP's activation in the rounds' kernels of 8-bit inputs and of experts held as bf16
// rows (KernelOptions::moe_situ, option moe_situ): kSituFast tanhf and __expf; kSituExact situ_exact.h's sequence of
// rounded binary32 operations, which a CPU reproduces (the CPU path's GPU order, expert_cpu_order=gpu).  Another
// arithmetic contract, not a tuning.  A load resolves it with the rounds (resolve_nvfp4_decode: unless given, exact on
// an NVFP4 expert file under the q8 rounds, on a file of bf16 experts the CPU has a kernel for (bf16_expert_file) and
// on a dense Q4_K SwiGLU file, else fast).
inline constexpr int kSituFast = 0, kSituExact = 1;

// The kernels some values below ask for alone are compiled with the tuning candidates (FLYX_TUNE_CANDIDATES): a release
// build leaves them out and refuses the option that names such a value (backend.cpp with_candidates).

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
                              // measurements ([[rel_flash_block]], blocks_round's own = true: own_table) hold only then
  bool row_gemms = false;     // every GEMM on the CUDA-core row path (debugging)
  int attention = kAttnAuto;  // kAttnSplit: no tensor-core prefill; kAttnPerHead: no KV-head grouping (and no FP8 K/V)
  bool pdl = false;           // programmatic dependent launch (launch_dependent); the backend: the GPU table's
                              // default (gemm_tuning_pdl) unless option pdl says
  int skinny_l1 = -1;         // the 1..16-row bf16 GEMM's (k_gemm_skinny's) preferred shared memory carveout, a
                              // launch's own (the same bits): 1 the least that keeps its blocks an SM, the rest of the
                              // SM's L1 / shared memory L1; 0 the driver's; -1 the tuning table's, its rule's for the
                              // shape and the row count (gemm_skinny_l1; an explicit configuration, gemm_skinny_cfg:
                              // the table's default, gemm_tuning_skinny_l1)
  bool gdn_round = true;      // a GDN layer's round in one kernel (up to 8 rows; a gated delta product's up to 4,
                              // Mamba-2's up to 16)
  bool gdn_round_cluster = true;  // ... that kernel in clusters of blocks on sm_90 and later (false: one CTA a head,
                                  // k_gdn_round_nocluster, the only one below sm_90, whose code alone has it in a
                                  // release build: a round there takes the kernels of gdn_round=0; the same bits)
  bool round_glu = true;      // a round's GLU, act(gate) up, in its dp4a gate|up GEMM (gemm_blocks_round_glu_takes)
                              // or its NVFP4 one of 1..16 rows (gemm_fp4_glu_takes): the same bits
  int moe_tc = -1;            // measurement: bf16 experts' prefill GEMMs on this of kMoeBf16PassConfigs (kTcConfigs
                              // numbers; -1: moe_bf16_pass's default, the GPU table's: gemm_tuning_moe_bf16_k64)
  int moe_dp4a = -1;          // measurement: every packed expert dp4a GEMM of a type that compiles it in this
                              // configuration (moe_dp4a_name); -1: the tables' rules (moe_gate_up_dp4a)
  int moe_down_half = -1;     // measurement: half-warp packed expert dp4a down tile (k_moe_blocks_q8_dp4a_half,
                              // K <= 512): -1 default (consult the GPU table's moe_down rules, keeping C = 2 on
                              // original 32-value tables-free types and full-warp elsewhere), 0 off (force
                              // full-warp), or 1/2/4 columns per half-warp (2/4/8 outputs per warp; forcing across
                              // all half-capable types requires FLYX_TUNE_CANDIDATES=ON)
  bool side_stream = true;    // a round's narrow GEMMs of a stack on the launch's side stream (gemm_blocks_staged_runs)
  int lora_lanes = 0;         // measurement: an adapter's second product with this many lanes an output (lora_lanes)
  bool lora_glu = true;       // the SwiGLU takes gate's and/or up's adapter products, for ranks <= 32 (LoraGlu)
  bool log_shapes = false;    // the backend prints every GEMM shape once
  bool prefill_fp4 = false;   // NVFP4 weights in prefill GEMMs take NVFP4 activations (W4A4, sm_120a; gemm_w4a4):
                              // set from the model's weights (FLYX_ACT_NVFP4_BF16), not an option
  bool rows_mma = true;       // decode and verification attention on tensor cores, binary16 caches (attention_rows_mma)
  int rows_mma_from = 8192;   // ... for rows of this many keys or more (by the row's own position; fewer: float32)
  int rows_mma_parts = 0;     // ... q and p as this many binary16 parts (1 to 3; 0: kernel default -- 1 for dense
                              // attention_rows_mma at every head dim, 3 for QSA qsa_decode_tc_parts)
  bool rows_mma_q8 = false;   // ... over FP8 caches, q as e4m3 and the scores on FP8 tensor cores
  int rows_mma_cfg = -1;      // measurement: attention_rows_mma launch configuration (-1: GPU table's
                              // [[attention_rows]] or default; 0: kAttentionRowsDefault; 1..:
                              // kAttentionRowsConfigs[cfg - 1], option rows_attention_cfg).  Same bits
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
  bool kept_taps = true;      // a round keeps its taps for its block drafter's context step (false: runs it; tests)
  bool selector_pairs = false; // a DFlash2 session with a selector holds its walk's table of scores
                              // (flyx_seq::walk_pairs), so a walk over codebooks on the device scores every
                              // step's pairs at once (selector_walk's pairs); the backend: the GPU's own table's
                              // (gemm_tuning_selector_pairs).  Same bits
  bool select_loads16 = false; // draft_select_cands' partitioned selector: a scanner's row over 4 threads, each
                              // with up to 16 loads in flight (false: one thread of 2, as the one-block selector); the
                              // backend: the GPU's own table's (gemm_tuning_select_loads16) unless option
                              // select_loads16 says.  Same bits
  bool fold_ahead = true;     // a drafted round leaves its gated delta nets' fold to the next round, which runs it
                              // beside its drafting (false: the round folds them; tests)
  bool context_beside = false; // a DFlash2 drafter's round's context step on the rows kept (kept_context) on the
                              // launch's side stream beside the drafter's first layer, joined at that layer's
                              // attention (a DSpine drafter's: ahead of its block); the backend: the GPU's own
                              // table's (gemm_tuning_context_beside) unless option context_beside says.  Same bits
  int stage_window = 16384;   // FLYX_KV_STRATA / AUTO: a staging's positions, a multiple of kFlashWindowAlign; a
                              // prefill whose keys go past them reads them a window at a time
  int flash_sums = 0;         // what a prompt pass's attention over an FP8 or NVFP4 cache at head dims 128 and 256
                              // sums in: 16 binary16 (its sums into float32 every few), 32 float32; 0: binary16
                              // where float32 sums halve the tensor cores' rate (tensor_cores_halve_f32).  Other
                              // bits: every pass of a session takes the same
  bool flash_fp8 = false;     // ... on FP8 tensor cores, q, p and NVFP4's values rounded to e4m3 and the sums in
                              // binary16 (k_flash_gqa_fp8: twice the products a cycle of binary16 inputs;
                              // Inkling-2's far key tiles, k_rel_flash_prefill_far_fp8, with attn_far_tiles).  A DSA
                              // indexer's scores in prompt passes too, over any K/V (indexer_fp8.cu).  Other bits;
                              // the backend keeps it to GPUs and code of sm_89 and later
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
  int moe_situ = kSituFast;   // the experts' and a dense SwiGLU MLP's activation in the 8-bit (and bf16 experts')
                              // rounds and passes of 16 rows or fewer (moe_situ_exact, mlp_body_impl): tanhf and
                              // __expf, or the CPU-reproducible sequence (kSituExact)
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
  bool moe_gu_units2 = false; // the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows (nvfp4_q8_gu_q8out): two units a
                              // lane in flight, as at one row, not one.  The backend and cuda_bench: the GPU's own
                              // table's (gemm_tuning_moe_gu_units2).  Same bits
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
  int round_sandwich_q8 = 0;  // a one-row round's sandwich norm with 8-bit staged rows (sandwich_q8_takes in
                              // rows.cuh): the widest row one launch takes (norm_add_rmsnorm_split); 0: a prompt
                              // pass's width (kSandwichQ8).  The backend: the GPU's own table's
                              // (gemm_tuning_round_sandwich_q8).  Same bits
  int hc_down_slices = 0;     // a round's Hyper-Connection down projection (hc_down_silu_q8) from this many rows: its
                              // K in 8 slices over clusters of 8 blocks on sm_90 and later; 0: never.  The backend
                              // and cuda_bench: the GPU's own table's (gemm_tuning_hc_down_slices).  Same bits
  int hc_up_rows4 = 0;        // a round's Hyper-Connection up projection (hc_up_mix_q8) of 5 rows up to this many:
                              // 4 rows a block of 32 columns, not 8; 0: 8 from 5 rows.  The backend and cuda_bench:
                              // the GPU's own table's (gemm_tuning_hc_up_rows4).  Same bits
  bool attn_group = true;     // a round's relative attention block whose input projections are all packed with 8-bit
                              // inputs (q|gate|rel, sink, k, v, a global block's taps): each input's norm staged
                              // once and the projections in one launch (gemm_blocks_round_group).  Same bits
  int ahead_blocks = 0;       // the blocks of threads weights are asked of L2 from ahead of a launch (blocks_ahead:
                              // the input projections' of a block that attn_group takes, as the block starts), 0:
                              // none are asked; the backend: the GPU's own table's (gemm_tuning_ahead_blocks) unless
                              // option ahead_blocks says.  Same bits
  int gdn_ahead_blocks = 0;   // the same for a gated delta net's output projection in GGML blocks, as its mixer
                              // starts (gdn_layer); the backend: the GPU's own table's (gemm_tuning_gdn_ahead_blocks)
                              // unless option gdn_ahead_blocks says.  Same bits
  int mixer_ahead_blocks = 0; // the same for a gated delta net or attention block's input projection in GGML blocks,
                              // as the MoE block before it ends (before_node); the backend: the GPU's own table's
                              // (gemm_tuning_mixer_ahead_blocks) unless option mixer_ahead_blocks says.  Same bits
  int index_prec = 2;         // materialized QSA group_keys precision: 0 = fp32, 1 = fp16, 2 = fp8 (IndexPrec)
  int qsa_union = kQsaUnionAuto;  // a prompt pass's QSA BlockUnion kernel and its tensor cores (kQsaUnion*)
  // Prompt-pass MoE options, each the same bits as without it (decode rounds untouched), on by default:
  bool moe_q8_fast = true;     // Q8_0 and Q5_0 experts' prompt MMQ: 64x128x64 tiles, 3-stage cp.async (Q8_0's codes
                                // read by a swizzled ldmatrix, Q5_0's blocks decoded by the lane that takes them);
                                // the weighted sums of the down pairs in float4
  bool moe_group_wide = true;   // a prompt pass's routed pairs grouped into expert tiles by 1024 threads, the
                                // experts' ids read once in one batch (group_tasks)
  bool moe_tables = true;       // a paged MoE layer's experts read through its group tables where a kernel takes them;
                                // off (tests): each group at its own address (the per-group loop)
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
                                   // (12 warps a block), its softmax state handed to the other (RelWindow::far_state);
                                   // under flash_fp8 in a load that keeps an FP8 cache on the device, in e4m3, other
                                   // bits (RelWindow::far_e4m3)
  int attn_far_pairs = 0;          // ... in the passes whose rows times the keys their last row has beyond the bias
                                   // extent number this many or more (rel_far_pass); 0: in no pass.  In e4m3 every
                                   // pass with a far key takes them, whatever this says.  The backend: the GPU's own
                                   // table's (gemm_tuning_attn_far) unless option attn_far_pairs says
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
  int i8_row = 1;                  // with q8_tma, the Q8_0 layers whose prefill GEMMs run on a scale a row
                                   // instead (sm_120a; by shape, at every width): 1, N and K from 2,048
                                   // (gemm_i8_row_takes) and a hyper-connection's of rank 256 (hc_layer); 2, every
                                   // layer the kernels take; 0, none
};
// The launch's options (the defaults when it has none).
const KernelOptions& opts(const Launch& L);
// The table whose own rules a launch's GPU takes (one GPU's measurements, which no table inherits and which a launch
// reads by the table): its tuning table, or -1, none, where the GPU runs that table as an architecture's
// (KernelOptions::tuning_arch).
inline int own_table(const KernelOptions& o) { return o.tuning_arch ? -1 : o.tuning; }
// The kernels the options give NVFP4 experts' rounds: moe_vec's vector kernels, else moe_nvfp4_rounds.
inline int nvfp4_rounds_of(const KernelOptions& k) { return k.moe_vec ? kNvfp4RoundsVec : k.moe_nvfp4_rounds; }

}  // namespace flyx::cuda
