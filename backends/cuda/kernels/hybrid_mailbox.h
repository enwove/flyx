// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' mailbox (weight-offload.md): a sequence's mapped host memory through which a round's MoE
// layer hands some of its host-resident experts' gate|up to the CPU's workers (runtime/offload/hybrid_pool.h).  The
// GPU writes the jobs and the round's inputs (8-bit, or float32 for bf16 rows), then
// `doorbell` with the visit's generation; the CPU writes the jobs' raw gate|up, or their down, into `out`, then
// `ticket` (with kHybridRefused set where it will not compute them).  Plain data for both compilers.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/interfaces/hybrid_limits.h"
#include "flyx/backend_types.h"

#if defined(__CUDACC__)
#define FLYX_HYBRID_HD __host__ __device__
#else
#define FLYX_HYBRID_HD
#endif

namespace flyx::cuda {

constexpr int kHybridMaxRows = 16;  // a round's rows (FLYX_MAX_ROWS)
using interfaces::kHybridMaxJobs;  // experts one layer visit hands the CPU at most (the planner prices the same)
// A visit's CPU pairs: an expert takes a row at most once.
constexpr int kHybridMaxPairs = kHybridMaxJobs * kHybridMaxRows;
constexpr int kHybridPublishPairs = 256;  // a round's pairs a publish takes: its block's threads
constexpr uint32_t kHybridRefused = 0x80000000u;  // ticket: the CPU did not compute this generation
constexpr uint32_t kHybridWaitedLate = 0xffffffffu;  // HybridMailbox::waited_ns of an answer late or refused
// The generation after `gen`: 31 bits, from 1, past 0x7fffffff back to 1 (0: a new mailbox, nothing rung), so a
// refused ticket (gen | kHybridRefused) never equals an answered one however long a sequence decodes.  Unmasked, the
// 2^31st visit's generation was its own refusal: a refusal then read as an answer, landing the mailbox's old sums.
FLYX_HYBRID_HD inline uint32_t hybrid_next_gen(uint32_t gen) {
  const uint32_t next = (gen + 1) & ~kHybridRefused;
  return next ? next : 1;
}

struct HybridJob {
  uint64_t payload = 0, scales = 0;            // gate|up (or gate) first row and scales (host pages)
  uint64_t up_payload = 0, up_scales = 0;      // separately stored up first row and scales (up_dtype != 0)
  uint64_t down_payload = 0, down_scales = 0;  // down first row and scales (whole-expert mode; 0: gate|up only)
  float gain = 1.f;                            // gate|up (or gate) gain (ExpertMat::rs), 1 without one
  float up_gain = 1.f;                         // separately stored up gain (ExpertMat::rs), 1 without one
  float down_gain = 1.f;                       // down gain (ExpertMat::rs), 1 without one
  int32_t rows = 0;
  int32_t x_rows[kHybridMaxRows]{};    // the round rows whose inputs it takes
  int32_t out_rows[kHybridMaxRows]{};  // its rows' places in `out`: the visit's CPU pairs (HybridVisit)
};

struct HybridMailbox {
  alignas(64) volatile uint32_t doorbell;  // the GPU's: the generation it asks for
  alignas(64) volatile uint32_t ticket;    // the CPU's: the generation it answered
  alignas(64) int32_t dtype, K, N, jobs, active_rows;  // the visit's block type, inputs, gate|up columns, jobs and active rows
  int32_t up_dtype;                        // 0: stacked gate|up; else separately stored up block type (N/2 rows each)
  int32_t work_kind;                       // 0: cold experts; anything else is refused
  int32_t down_dtype, down_N, I;           // down_dtype == 0: gate|up only; else whole-expert -> down in `out`
  float situ_beta, situ_linear_beta;
  // Whole experts without a gate (1): N == I up columns, relu2 of act_limit (0: the plain square) in place of SiTU.
  int32_t gateless;
  float act_limit;
  // The GPU's, once it has waited for a visit: its generation and how long it waited for the CPU's answer
  // (0: the answer was there; kHybridWaitedLate: late or refused), for the CPU's online take (HybridPool::tune).
  alignas(64) volatile uint32_t waited_gen, waited_ns;
  // Where the inputs and outputs start (bytes from the mailbox) and the outputs' row length in floats, fixed when the
  // mailbox is made for the widest layer it serves.
  uint32_t x_at, dx_at, ds_at, out_at, ld_out, rows, K_max, N_max;
  HybridJob job[kHybridMaxJobs];
  // [rows][K] staged 8-bit inputs, or [rows][K] float32 inputs (cold_split_f32_input)
  FLYX_HYBRID_HD int8_t* x() const { return const_cast<int8_t*>(reinterpret_cast<const int8_t*>(this)) + x_at; }
  FLYX_HYBRID_HD float* dx() const { return reinterpret_cast<float*>(x() - x_at + dx_at); }    // [rows][K / 32]
  FLYX_HYBRID_HD float* ds() const { return reinterpret_cast<float*>(x() - x_at + ds_at); }    // [rows][K / 16]
  FLYX_HYBRID_HD float* out() const { return reinterpret_cast<float*>(x() - x_at + out_at); }  // [pairs][ld_out]
};

// How many of a visit's candidate experts the CPU takes, by their count n (at most kHybridTakeEntries - 1 counted):
// measured at load for the layer and the round's rows (the visit times with and without handing k of them over,
// mapped_experts.cpp), or a share of them (option expert_hybrid_share).  At most kHybridMaxJobs.
constexpr int kHybridTakeEntries = 129;
constexpr int kHybridTakeWideRows = 4;  // rounds of this many rows or more: a layer's second table
struct HybridTake {
  uint8_t k[kHybridTakeEntries] = {};
};
FLYX_HYBRID_HD inline int hybrid_take(int n, const HybridTake& t) {
  const int k = t.k[n < 0 ? 0 : n < kHybridTakeEntries ? n : kHybridTakeEntries - 1];
  return k < kHybridMaxJobs ? k : kHybridMaxJobs;
}
FLYX_HYBRID_HD inline int hybrid_effective_take(int candidates, const HybridTake& t, uint8_t share) {
  if (candidates <= 0 || share == 0) return 0;
  const int table_take = hybrid_take(candidates, t);
  if (table_take <= 0) return 0;
  const int part = (candidates * int(share) + 128) >> 8;
  const int take = part < table_take ? part : table_take;
  return take <= 0 ? 0 : take < candidates ? (take < kHybridMaxJobs ? take : kHybridMaxJobs) : candidates;
}
// share_milli thousandths of n, rounded.
inline HybridTake hybrid_share_take(int share_milli) {
  HybridTake t;
  for (int n = 0; n < kHybridTakeEntries; ++n) {
    const int k = (n * share_milli + 500) / 1000;
    t.k[n] = uint8_t(k < 0 ? 0 : k > n ? n : k > 255 ? 255 : k);
  }
  return t;
}
// Rows held as bfloat16 in the block-type fields here (HybridMailbox::dtype, up_dtype, down_dtype, HybridPublish's):
// a number of its own, for 0 is none there and FLYX_DT_BF16 is 0.  No flyx_dtype has it.
constexpr int kColdBf16Rows = 64;

// The hybrid workers' fast whole-expert CPU dots (cold_q8.cpp / cold_dot.cpp, Gate 4): block types read from the
// mapped pages' split planes (payload codes, then their scales; Q4_K's payload is its whole block) in a fixed
// ascending K order (Gate 4: KL stays close across placements and paths; no GPU-bits claim), and rows held as bfloat16
// (kColdBf16Rows, no scales; cold_bf16.cpp: the round kernels' bits). Every other block type stays on the GPU (refusal
// path). The byte counts below are layout facts used for mailbox sizing, admission, and bounds checks.
constexpr int kColdSplitMaxK = 32768;  // a wider visit exceeds the in-graph mailbox the pool was sized for
FLYX_HYBRID_HD constexpr bool cold_split_dot_type(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_GGML_MXFP4:
    case FLYX_DT_GGML_NVFP4:
    case kColdBf16Rows: return true;
    default: return false;
  }
}
FLYX_HYBRID_HD inline int cold_split_block_align(int dtype) {
  switch (dtype) {
    case kColdBf16Rows:
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_GGML_MXFP4: return 32;
    case FLYX_DT_GGML_NVFP4: return 64;
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS: return 256;
    default: return 0;
  }
}
FLYX_HYBRID_HD constexpr bool cold_hybrid_down_type(int dtype) {
  return dtype == FLYX_DT_GGML_NVFP4 || dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_Q4_K ||
         dtype == FLYX_DT_GGML_IQ3_XXS || dtype == FLYX_DT_GGML_MXFP4;
}
// Whether the type's mailbox rows are float32 (bf16 rows) rather than staged 8-bit rows.
FLYX_HYBRID_HD constexpr bool cold_split_f32_input(int dtype) { return dtype == kColdBf16Rows; }
// Whether a gate and an up stored apart read the visit's inputs in one form (bf16 rows' are packed for their kernel).
FLYX_HYBRID_HD inline bool cold_hybrid_same_inputs(int gate, int up) {
  return (gate == kColdBf16Rows) == (up == kColdBf16Rows);
}
// Whether the workers take a whole pair, a down of `down` rows after a gate|up of `gate_up`: bf16 rows after bf16
// rows, the activations in float32; else both on 8-bit rows.
FLYX_HYBRID_HD inline bool cold_hybrid_whole_pair(int gate_up, int down) {
  if (gate_up == kColdBf16Rows || down == kColdBf16Rows) return gate_up == down;
  return cold_hybrid_down_type(down);
}
// A gateless visit hands over a whole expert on 8-bit inputs. The bf16 workers compute gated activations only.
FLYX_HYBRID_HD inline bool cold_hybrid_gateless(int dtype, int up, int down, float limit) {
  return !cold_split_f32_input(dtype) && !up && down && limit >= 0.f;
}
FLYX_HYBRID_HD inline size_t cold_row_payload_bytes(int dtype, int K) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return size_t(K / 256) * 48;
    case FLYX_DT_GGML_IQ2_XXS: return size_t(K / 256) * 64;
    case FLYX_DT_GGML_IQ2_XS: return size_t(K / 256) * 72;
    case FLYX_DT_GGML_IQ2_S: return size_t(K / 256) * 80;
    case FLYX_DT_GGML_IQ3_XXS: return size_t(K / 256) * 96;
    case FLYX_DT_GGML_Q4_K: return size_t(K / 256) * 144;
    case FLYX_DT_GGML_Q8_0: return size_t(K);
    case kColdBf16Rows: return size_t(K) * 2;
    case FLYX_DT_GGML_MXFP4:
    case FLYX_DT_GGML_NVFP4: return size_t(K) / 2;
    default: return 0;
  }
}
FLYX_HYBRID_HD inline size_t cold_row_scale_bytes(int dtype, int K) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS: return size_t(K / 256) * 2;
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_GGML_MXFP4: return size_t(K / 32) * 2;
    case FLYX_DT_GGML_NVFP4: return size_t(K) / 16;
    default: return 0;
  }
}

// The bytes of a mailbox for layers of up to K inputs and N gate|up columns, and its layout: room for float32 inputs.
inline size_t hybrid_mailbox_layout(int K, int N, HybridMailbox* layout) {
  auto align = [](size_t b) { return (b + 63) / 64 * 64; };
  const size_t x = align(sizeof(HybridMailbox)), dx = align(x + size_t(kHybridMaxRows) * K * sizeof(float));
  const size_t ds = align(dx + size_t(kHybridMaxRows) * (K / 32) * sizeof(float));
  const size_t out = align(ds + size_t(kHybridMaxRows) * (K / 16) * sizeof(float));
  layout->x_at = uint32_t(x), layout->dx_at = uint32_t(dx), layout->ds_at = uint32_t(ds),
  layout->out_at = uint32_t(out);
  layout->ld_out = uint32_t(N), layout->rows = kHybridMaxRows, layout->active_rows = 0;
  layout->K_max = uint32_t(K), layout->N_max = uint32_t(N);
  return align(out + size_t(kHybridMaxPairs) * N * sizeof(float));
}

// The GPU's record of a sequence's visits (device memory): the last generation it rang; this visit's CPU pairs (their
// round pair index r * top_k + k and expert slot, in the order of `out`); and whether it computes them itself (late:
// the CPU did not answer in time, refused, or was still busy).
struct HybridVisit {
  uint32_t gen = 0;
  int32_t count = 0, late = 0, jobs = 0;  // jobs: this visit's CPU experts
  uint32_t handed = 0, landed_late = 0;  // the visits that handed the CPU pairs, and those the GPU then computed
  // Since the sequence was built: the experts of either, the time waited for the CPU's answers, and the experts the
  // decode cache copied in the rounds that split its misses with the CPU (ExpertCacheSplit).
  uint64_t experts = 0, late_experts = 0, waited_ns = 0, copied = 0;
  int32_t pair[kHybridMaxPairs]{};
  int32_t slot[kHybridMaxPairs]{};
};

}  // namespace flyx::cuda
