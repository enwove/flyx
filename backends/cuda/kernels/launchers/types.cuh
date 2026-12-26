// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What every launcher takes: the launch itself (stream, scratch, options), the device's per-sequence values, and the
// plain structs and limits more than one kernel family names.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "flyx/backend_types.h"

namespace flyx::cuda {

struct KernelOptions;  // options.cuh
struct Scratch;        // scratch.cuh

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
  // The last round left its gated delta nets' fold to the next round's start (accept's fold_due): gdn_fold_due folds
  // and clears it.
  int fold_due;
  int oracle_len;
  int last_round;    // round index that started at last_slot (for replay slot indexing)
  // A block drafter whose rounds keep their taps (flyx_seq::KeptTaps): the position below which its context step ran
  // (set_params leaves it to kept_context_below, past the bytes it uploads).
  int context_end;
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
  int want_logprobs;     // 1 = compute logprobs_rows + gather_accepted_logprobs; 0 = off (ABI 145)
  int top_logprobs;      // 0..FLYX_MAX_TOP_LOGPROBS (read when want_logprobs != 0)
};
// Whether G's rows choose the largest logit with no mask: a drafted round's choice on a head held as planes is then
// the screen's (head_screen_pick with HeadPick::G), else choose_rows' on the logits.
__host__ __device__ inline bool screens(const DevGen* G) { return !(G->temperature > 0.f) && !G->mask; }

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
// it must not write a ring slot the rewind window still holds); unless
// P->fold_due (the fold a round left to the next round's start).
enum SkipWhen : int { kSkipNever = 0, kSkipIfNoop = 1, kSkipIfStopped = 2, kSkipUnlessFoldDue = 3 };
// Where a kernel takes its base position from.
// kPosKept: P->position + r as kPosPosition, the rows below P->context_end left as they are.
enum PosSel : int { kPosPosition = 0, kPosStart = 1, kPosKept = 2 };
// The most block rows of a group of drafting sequences whose kernels run together (DSpark in a round of several
// sequences, regions/batch_rel.cpp): the rows a launch of the drafter's projections takes with a row's own bits (the
// 1..16-row kernels).  A drafting sequence has two of them and more (its anchor's and a draft's), so a group has
// kDraftGroupSeqs sequences at most.
constexpr int kDraftGroupRows = 16;
constexpr int kDraftGroupSeqs = kDraftGroupRows / 2;
// A round's gate|up rows gu [rows][ld] (gate columns 0..I-1, up I..2I-1): the GEMM that writes them also leaves
// act(gate) * up in 8 bits in its scratch (Scratch::q8_glu), the bits swiglu_split(..., q8) gives with that act.
// also non-null: also writes the activated float32 rows [rows][I] (a down-only adapter's input beside q8_glu).
// write_y false (default): skips dead float32 gate|up writes to y inside the fused GLU launch (for separate gate and
// up runs, the plain gate launch still writes gate columns to gu so the up launch reads them via __ldcg).
struct RoundGlu {
  const float* gu;
  int ld, I;
  int act = FLYX_MOE_SWIGLU;  // the gate's activation, as swiglu's
  bool exact = false;         // moe_situ=exact: binary32 situ_exact::situ(g, u, 0, 0) matching CPU dense Q4_K MLP (0 ULP)
  float* also = nullptr;
  bool write_y = false;       // write float32 gate|up sums to y beside q8_glu (false: skip dead FP32 stores)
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
// Both the current device and its kernel image support sm_90 instructions.
bool sm90_or_newer();
// The compute capability (major * 10 + minor, e.g. 80, 89, 120) the loaded device image was compiled for, or 0.
int compiled_arch();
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
  bool planes = false;              // a Q8_0 head's payloads as high and low planes (head_planes.cuh): its kernels
                                    // alone read them
};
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
// The most runs and inputs of a round's GEMMs on several weights in one launch (gemm_blocks.cuh, RoundGroupRun).
constexpr int kRoundGroupRuns = 6, kRoundGroupInputs = 3;
// The most candidates a row a selector walk takes (the draft head's exact candidates, a wide pick's, or topk_rows's).
constexpr int kWalkMax = 1024;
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

// Selects a recurrent-state slot on the device.  sel >= kSlotExplicit picks slot sel - kSlotExplicit.
constexpr int kSlotExplicit = 16;
// Replay-input slots per GDN layer: one per in-flight round (FLYX_MAX_IN_FLIGHT = 2).
constexpr int kGdnReplaySlots = FLYX_MAX_IN_FLIGHT;

constexpr int kRoundSeqs = FLYX_MAX_ROWS;  // a shared round's most sequences (launch_batch)
// The lanes lora_up gives an output for a rank (each 16 bytes of its b row a step, threshold-based up to 8): its
// order of the sum, which every kernel taking an adapter's second product keeps (LoraGlu).  want (option lora_lanes,
// measurement): that many instead, clamped to the rank's 8-element steps (at most 8).  0 for rank < 8 (inactive).
inline int lora_lanes(int rank, int want = 0) {
  const int c = rank / 8;
  if (c <= 0) return 0;
  if (want > 0) {
    int g = 8;
    while (g > 1 && (g > want || g > c)) g /= 2;
    return g;
  }
  return c >= 8 ? 8 : c >= 4 ? 4 : c >= 2 ? 2 : 1;
}
// Option loop_ctrl_stack (prompt passes): a block's controllers, up to kLoopCtrls over the same rows, together.
constexpr int kLoopCtrls = 3;
// The selection's chunks: kStrataSelDefaultChunk pairs each by default (8192 positions; PER=8 registers/thread,
// zero spills), at most kStrataSelChunks chunks; past 1M positions a chunk grows up to kStrataSelChunk pairs
// (32/thread), so a session's context is at most kStrataSelChunk * kStrataSelChunks pairs (4M positions).
constexpr int kStrataSelChunk = 16384, kStrataSelDefaultChunk = 4096, kStrataSelChunks = 128;
// A row-major matrix for a float32 dot product. Exactly one pointer is set on a bound weight.
// b16 holds the high words when every float32 value in the matrix has a zero low word.
struct RoundWeight {
  const float* f32 = nullptr;
  const bf16* b16 = nullptr;
};

}  // namespace flyx::cuda
