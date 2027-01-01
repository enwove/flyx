// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hyper-connections and the n-gram input (PLE) of their streams (hyper_connection.cu, hc_static.cu, ple.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

struct MoeScratch;  // moe.cuh

struct PleWindow {
  float *win, *replay;
  size_t w_stride, r_stride;
};
// A round's words with the host for table rows that are off the device (runtime/ple_prefetch.h), in page-locked memory,
// each the one side's to write: a kernel rings `asked` once the ids are there, a thread of the host's that watches it
// reads the rows and sets `answered`, which the stream waits for.  No call of the driver's lies between: a host
// function takes 45 to 70 us there and back on Windows, and now and then several hundred, these words about 5.
struct PleHandover {
  alignas(64) volatile uint32_t asked;     // the round's first rows whose ids are in; kPleLastAsk with them: all of them
  volatile uint32_t late;                  // the device's: 1 where it went on without an answer, on rows it does not have
  alignas(64) volatile uint32_t answered;  // the host's: 1 once the rows of a last ask are read, or could not be
};
constexpr uint32_t kPleLastAsk = 1u << 31;
struct PleAsk {
  PleHandover* to = nullptr;
  bool last = true;
};
// ids: rows of them, on the device or in page-locked host memory.  ask: rung once they are all in (host memory).
void ple_hash(flyx_ple_block b, PleWindow w, const int* tokens, int* ids, int rows, const DevParams* p,
              const TreeRows* tree, cudaStream_t st, const Launch* L = nullptr, PleAsk ask = {});
// st's later work waits for the answer to its last ask, for `ns` at most: then h->late.  By several kernels in a row,
// none of which comes near the 2 s after which Windows resets a display's device; a while node of the graph in their
// place would hold back its next launch (some 250 us of a round's graph on Windows).
constexpr int kPleWaits = 4;
void ple_await(PleHandover* h, cudaStream_t st, unsigned long long ns = kPleWaits * 1'000'000'000ull);
void ple_decode(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count, float* out,
                cudaStream_t st, float scale = 1.f, const Launch* L = nullptr);
void ple_gates(const float* key, const float* query, const float* value, int h, int streams, int rows, float* y,
               cudaStream_t st, const Launch* L = nullptr);
void ple_convolve(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, float* wide,
                  const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next,
                  int snap, int snap_rows, cudaStream_t st, const Launch* L = nullptr);
void ple_compact(PleWindow w, int channels, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                 const Launch* L = nullptr);
// fast_mix: the MIX and COLLAPSE sums take the bf16-stream mix kernels' sigmoid (hc_mix_term_fast), for their bits.
void hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain,
             int rows, int streams, int hidden, cudaStream_t st, float* wide_copy = nullptr, bool fast_mix = false);
void hc_down_silu(float* x, int64_t elements, int streams, cudaStream_t st);
// Split stacked [down (rank) | inject (streams)] rows [rows, ld_src] into act[r, k] = silu(src[r, k] / streams)
// and inject[r, c] = src[r, rank + c] (inject may be null to discard it in FLYX_HC_COLLAPSE).
void hc_down_silu_split(const float* src, int ld_src, float* act, float* inject, int rows, int rank, int streams,
                        cudaStream_t st);
// Every launcher below whose rows a kernel takes four values at a time (all but hc_rows, hc_down_silu* and hc_rmsnorm)
// throws std::invalid_argument where hidden % 4 != 0 or a row is off 16 bytes (bf16: 8).
// Per-stream RMSNorm over [rows, streams, hidden] in one launch (bit-identical to `streams` rmsnorm calls).
// L: launched as a programmatic dependent under pdl (preloading static norm weights before pdl_wait), else plainly on st.
void hc_rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                int streams, int hidden, cudaStream_t st, const Launch* L = nullptr);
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
// hc_scatter_rmsnorm.  inputs_ahead: ew, moe_input, inject and wide hold their values before the kernel this launch
// follows can trigger (a kernel between their writers and it waits before it triggers, as the routed experts' down
// projection does), so the kernel reads them and computes the shared expert's gate before pdl_wait: the same bits.
// A round's HC block asks for it where the GPU's own tuning table names scatter_ahead, the schedule its rounds were
// timed with (the RTX 5090's), or option scatter_ahead=1 says (BackendOptions::scatter_ahead).
void hc_moe_scatter_rmsnorm(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                            const float* shared_router, const float* shared_expert, const float* inject, float* wide,
                            float* wide_copy, const float* w, float offset, float eps, float* hc_norm, int rows,
                            int streams, int hidden, const Launch& L, bool stage = false, bool q8 = false,
                            float* inv_rms_out = nullptr, bool inputs_ahead = false);
// Fused Q8_0 HC down-projection + scaled SiLU(v / streams) + optional inject projection (stacked Q8_0, separate
// Q8_0, or BF16 reading float32 hc_norm) for 1..16 rows (W = streams * hidden multiple of 32).  Reads pre-staged
// Q8_0 activations from L.scratch (written by hc_scatter_rmsnorm or blocks_stage).  From KernelOptions::hc_down_slices
// rows (sm_90+, no BF16 inject), K in 8 slices over clusters of 8 blocks: the same bits.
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
// Rounds of 5 rows up to KernelOptions::hc_up_rows4 take 4 rows a block, not 8: the same bits.
// When inv_rms is non-null (hc_norm may be null), recomputes each stream's normalized value in registers as
// __fmul_rn(hc_wide[r, c, i] * inv_rms[r, c], norm_offset + norm_w[c, i]), bit-identical (0 ULP) to reading hc_norm.
void hc_up_mix_q8(const float* act, const BlockMat& up_q8, const float* hc_norm, float* x, int rows, int streams,
                  int hidden, int rank, const Launch& L, bool stage_lin = false, bool stage_q8 = false,
                  const MoeScratch* moe_sc = nullptr, bool moe_mins = false, const float* hc_wide = nullptr,
                  const float* norm_w = nullptr, float norm_offset = 0.f, const float* inv_rms = nullptr);
// x (or base) + sigmoid(input . router) expert a row; router null: the expert's rows added as they are.  hidden and the
// rows as the launchers above.
void shared_expert_add(float* x, const float* input, const float* router, const float* expert, int rows, int hidden,
                       cudaStream_t st, const float* base = nullptr, const Launch* L = nullptr);

// ---- HC READ and WRITE: the wide residual's static read and write (hc_static.cu) ----
// ops/hc/ref.h's arithmetic in float32 on streams [rows][streams][hidden] (ld streams * hidden).
// A READ: per row m = fmaf(w[s], X_s, m) for s = 0 .. streams - 1 from m = -0 (the sum's identity: each product is
// rounded once into it), then y = rmsnorm(m) (norm_w null: y = m) with rmsnorm's sums and scale (rows.cu's rms_inv
// order and block tree, the product rounded: rms_value<true>), so a read of one stream of weight 1 is rmsnorm bit for
// bit.  y goes to out [rows][ld_out] and, where stage is set, where the next GEMM reads it, as rmsnorm_split leaves
// its rows (split_out: in 8 bits where q8, hidden % 32 == 0; else up to 16 rows' bf16 parts, more rows' high part).
// One block a row: a row's bits whatever the rows.  hidden: a multiple of 4 up to 8192, rows on 16 bytes, else
// std::invalid_argument.
struct HcRead {
  const float* w = nullptr;       // [streams], on the device
  const float* norm_w = nullptr;  // [hidden]; null: no norm
  float offset = 0.f, eps = 0.f;
  float* out = nullptr;           // [rows][ld_out]; may be null where stage or i8_row is set
  int ld_out = 0;
  bool stage = false, q8 = false;
  // The rows in per-row INT8 in the scratch's q8 and row_scale, i8_row_quant_f32's bytes of the float32 ones (not with
  // stage; where hc_read_i8_row_takes says so).
  bool i8_row = false;
};
// The read `main` and, where side is non-null (an HC READ with has_side), the second read of the same streams into
// side->out (its stage not taken), in one launch that reads the streams once: the bits of two reads.
void hc_read(const float* wide, int rows, int streams, int hidden, const HcRead& main, const HcRead* side,
             const Launch& L);
// A WRITE in place: X_s = fmaf(w[s], x, r[s] * X_s), the product r[s] X_s rounded first; r the retention's diagonal
// ([streams] float32: bind takes it from the file's [streams, streams], BF16 widened exactly), x [rows][ldx].
// L: launched with its options (a programmatic dependent under pdl), else plainly on st.
void hc_write(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams, int hidden,
              cudaStream_t st, const Launch* L = nullptr);
// hc_write, then hc_read of the written streams, in one launch (a row's sums kept in registers): the bits of the two.
// x and main.out may be the same rows (a thread reads its values of x before it writes them).
void hc_write_read(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams,
                   int hidden, const HcRead& main, const HcRead* side, const Launch& L);
// Whether hc_read (x null) or hc_write_read (x, rows ldx apart) takes these reads with main.i8_row.
bool hc_read_i8_row_takes(const float* wide, const float* x, int ldx, int hidden, const HcRead& main,
                          const HcRead* side, const Launch& L);

}  // namespace flyx::cuda
