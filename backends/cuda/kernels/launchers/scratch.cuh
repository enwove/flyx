// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device scratch of a launch (Scratch) and how a session or a pass carves it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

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
  // The rows its prompt pass's areas are carved for (abuf_cap = pass_rows x k_max; more than 16, else 0): the per-row
  // INT8 GEMM checks q8's room a row of them (gemm_blocks_i8_row_takes), so its choice is the shapes', never the
  // pass's width.
  int pass_rows = 0;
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
  // A round's GEMM in 8 bits whose streams are split among blocks of threads (k_round_blocks_split, and k_planes_split
  // on a head's planes): each set's sums a tile of 8 columns (round_parts_cap floats), and a counter per tile
  // (round_count_cap), zero between launches.  k_rel_round_gqa and DIRECT_R1 k_moe_nvfp4_mma also share round_count
  // as zero-between-launch combine counters, head_screen_pick's k_head_pick its first `rows` as each row's count of
  // chunks done (the last block chooses and sets it back to zero), and the NVFP4 experts' prompt tiles
  // (k_moe_w4a4_tiles) its first two as their tile queue, zero between launches too.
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
// The scratch whose 8-bit rows are the GLU a gate|up GEMM left (Launch::glu): the down GEMM's input.  Its
// q8_round_cap is those rows' room (Scratch::q8_glu_cap).
Scratch glu_inputs(const Scratch& s);
// A pass's rows in 8 bits kept outside the scratch, in `mem` (on 16 bytes, pass_rows_bytes of it: the codes
// [rows][K], then on 16 bytes again a scale a group of 32): the scratch as their producer and the one GEMM that reads
// them see it, while that GEMM writes the scratch's own (gemm_q8_0_pass_glu: an MLP's normed rows, read while the
// activated ones are written).  Only q8 and q8_scale move: no kernel that takes room past the scratch's rows
// (the row-scaled TMA pass) may run on it.
inline size_t pass_rows_bytes(int rows, int K) {
  return (size_t(rows) * K + 15) / 16 * 16 + size_t(rows) * (K / 32) * sizeof(float);
}
Scratch pass_rows_at(const Scratch& s, void* mem, int rows, int K);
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

}  // namespace flyx::cuda
