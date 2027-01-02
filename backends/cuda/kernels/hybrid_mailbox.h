// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' mailbox (weight-offload.md): a sequence's mapped host memory through which a round's MoE
// layer hands some of its host-resident experts' gate|up to the CPU's workers (runtime/offload/hybrid_pool.h).  The
// GPU writes the jobs and the round's inputs (8-bit, or float32 for bf16 rows), then
// `doorbell` with the visit's generation; the CPU writes the jobs' raw gate|up, or their down, into `out`, then
// `ticket` (with kHybridRefused set where it will not compute them).  Plain data for both compilers.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "flyx/cold_split.h"

#if defined(__CUDACC__)
#define FLYX_HYBRID_HD __host__ __device__
#else
#define FLYX_HYBRID_HD
#endif

namespace flyx::cuda {

using cold_split::kHybridMaxJobs;
using cold_split::kHybridMaxRows;
using cold_split::kHybridPublishPairs;
// A visit's CPU pairs: an expert takes a row at most once.
constexpr int kHybridMaxPairs = kHybridMaxJobs * kHybridMaxRows;
constexpr uint32_t kHybridRefused = 0x80000000u;  // ticket: the CPU did not compute this generation
// The generation after `gen`: 31 bits, from 1, past 0x7fffffff back to 1 (0: a new mailbox, nothing rung), so a
// refused ticket (gen | kHybridRefused) never equals an answered one however long a sequence decodes.  Unmasked, the
// 2^31st visit's generation was its own refusal: a refusal then read as an answer, landing the mailbox's old sums.
FLYX_HYBRID_HD inline uint32_t hybrid_next_gen(uint32_t gen) {
  const uint32_t next = (gen + 1) & ~kHybridRefused;
  return next ? next : 1;
}

// One matrix of an expert where the CPU reads it: its first row and their scales (host pages), and its gain
// (ExpertMat::rs).
struct HybridPlanes {
  uint64_t payload = 0, scales = 0;
  float gain = 1.f;
};
struct HybridJob {
  HybridPlanes gate_up, up, down;  // gate|up, or the gate and its up; down where the CPU computes it (HybridWork)
  int32_t rows = 0;
  int32_t x_rows[kHybridMaxRows]{};    // the round rows whose inputs it takes
  int32_t out_rows[kHybridMaxRows]{};  // its rows' places in `out`: the visit's CPU pairs (HybridVisit)
};

// What a visit asks for of each of its experts.
struct HybridWork {
  int32_t dtype = 0, K = 0, N = 0;  // gate|up's block type, inputs and columns
  int32_t up_dtype = 0;  // 0: one gate|up matrix; else the block type of an up stored apart (N / 2 rows each)
  int32_t down_dtype = 0, down_N = 0, I = 0;  // down_dtype 0: gate|up only; else the whole expert, its down in `out`
  float situ_beta = 0.f, situ_linear_beta = 0.f;
  // Whole experts without a gate (1): N == I up columns, relu2 of act_limit (0: the plain square) in place of SiTU.
  int32_t gateless = 0;
  float act_limit = 0.f;
  int half() const { return up_dtype ? N / 2 : N; }  // the columns of gate|up's one matrix, or of each of its two
};

struct HybridMailbox : HybridWork {
  alignas(64) volatile uint32_t doorbell;  // the GPU's: the generation it asks for
  volatile uint32_t* cache_busy;  // the layer's mapped flag, or null for experts outside the cache
  alignas(64) volatile uint32_t ticket;    // the CPU's: the generation it answered
  alignas(64) int32_t jobs, active_rows;   // the visit's
  int32_t work_kind;                       // 0: cold experts; anything else is refused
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

// The last worker has finished reading every handed expert, or the pool refused the visit.
// Release its host places before the ticket lets the GPU publish a new visit to this mailbox.
inline void hybrid_answer(HybridMailbox* box, uint32_t ticket) {
  if (auto* busy = box->cache_busy) {
    box->cache_busy = nullptr;
    std::atomic_thread_fence(std::memory_order_release);
    *busy = 0;
  }
  std::atomic_thread_fence(std::memory_order_release);
  box->ticket = ticket;
}

// Rows held as bfloat16 in the block-type fields here (HybridWork::dtype, up_dtype, down_dtype): a number of its own,
// for 0 is none there and FLYX_DT_BF16 is 0.  No flyx_dtype has it.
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
    case FLYX_DT_GGML_Q8_0: return size_t(K / 32) * 2;
    case FLYX_DT_GGML_MXFP4: return size_t(K / 32);
    case FLYX_DT_GGML_NVFP4: return size_t(K) / 16;
    default: return 0;
  }
}

// Whether the CPU computes such experts, in a mailbox for rows of up to K_max inputs and N_max outputs.
inline bool hybrid_work_fits(const HybridWork& w, uint32_t K_max, uint32_t N_max) {
  const auto whole_blocks = [](int dtype, int cols) {
    const int align = cold_split_block_align(dtype);
    return align > 0 && cols > 0 && cols <= kColdSplitMaxK && cols % align == 0;
  };
  const int out = w.down_dtype ? w.down_N : w.N;
  if (!whole_blocks(w.dtype, w.K) || uint32_t(w.K) > K_max || w.N <= 0 || out <= 0 || uint32_t(out) > N_max)
    return false;
  if (w.up_dtype &&
      (!whole_blocks(w.up_dtype, w.K) || !cold_hybrid_same_inputs(w.dtype, w.up_dtype) || w.N % 2 != 0))
    return false;
  if (w.gateless && !cold_hybrid_gateless(w.dtype, w.up_dtype, w.down_dtype, w.act_limit)) return false;
  return !w.down_dtype || (cold_hybrid_whole_pair(w.dtype, w.down_dtype) && whole_blocks(w.down_dtype, w.I) &&
                           (w.gateless ? w.I : 2 * w.I) == w.N);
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

// Only rounds that split cache misses with the CPU (ExpertCacheSplit), across all layouts of this sequence.
struct CacheSplitStats {
  uint64_t experts = 0, late_experts = 0, waited_ns = 0, copied = 0;
  uint64_t timeout_wait_ns = 0, refusal_wait_ns = 0;
  uint32_t visits = 0, timeouts = 0, refusals = 0;
};

// A cache copy and a CPU handoff can both finish during the layer's other work. Time the
// whole interval on the device, including the GPU-only case. Compare the
// covered handoff with a larger one. Each sequence owns its own samples.
struct CacheSplitTiming {
  // A covered prefix is a prediction, not a minimum. A late one also rules out
  // larger handoffs on this pool, even in layers with a different miss count.
  static constexpr unsigned kPeriod = 32;
  struct Retry {
    int failed = 0;
    unsigned delay = 0, remaining = 0;

    FLYX_HYBRID_HD void finish(int jobs, bool late) {
      if (late) {
        failed = jobs;
        delay = !delay ? 1 : delay < kPeriod ? 2 * delay : kPeriod;
        remaining = delay;
      } else if (failed && jobs >= failed) {
        *this = {};
      } else if (remaining) {
        --remaining;
      }
    }
  };
  struct Pair {
    uint32_t ns[2]{}, visits = 0;
    uint16_t base = 0, trial = 0;
  };
  // Above mailbox capacity, group by both candidates. Trial t has t possible
  // covered prefixes [0, t), so its buckets follow 1 + ... + (t - 1) others.
  static constexpr int kWidePairs = kHybridMaxJobs * (kHybridMaxJobs + 1) / 2;
  Pair samples[kHybridMaxRows][kHybridMaxJobs + kWidePairs]{};
  Retry retry[kHybridMaxRows]{};
  uint64_t start = 0;
  int rows = 0, bucket = 0, extra = 0, offered = 0;
  uint16_t pending_base = 0, pending_trial = 0;

  FLYX_HYBRID_HD int compare(int m, int base, int trial) {
    bucket = m > kHybridMaxJobs ? kHybridMaxJobs + trial * (trial - 1) / 2 + base : m - 1;
    const Pair& p = samples[rows - 1][bucket];
    // Another pair can share this bucket. Replace it only when the new pair has a sample.
    pending_base = uint16_t(base);
    pending_trial = uint16_t(trial);
    // Reverse successive pairs so a fixed order of layers doesn't pin every other layer to the CPU.
    const unsigned n = p.base == base && p.trial == trial ? p.visits : 0;
    if (n < 8 || n % kPeriod < 2)
      extra = int((n ^ (n < 8 ? n >> 1 : n / kPeriod)) & 1);
    else
      extra = p.ns[1] && p.ns[1] < p.ns[0];
    return extra ? trial : base;
  }

  FLYX_HYBRID_HD int begin(int r, int m, int base, int trial, uint64_t now) {
    rows = r;
    start = now;
    bucket = -1;
    offered = base == trial ? base : compare(m, base, trial);
    const Retry& b = retry[rows - 1];
    // Keep reduced visits and recovery probes out of the original comparison.
    // Retry the failed count before going above it, even on a larger trial.
    if (b.failed && offered >= b.failed) {
      bucket = -1;
      offered = b.failed - int(b.remaining != 0);
    }
    return offered;
  }

  FLYX_HYBRID_HD void finish(uint64_t now, int jobs, bool late) {
    if (!start) return;
    const uint64_t elapsed = now - start;
    start = 0;
    if (jobs != offered) return;
    // A failed trial has its own, smaller alternative in the pair.
    if (!late || bucket < 0 || !extra) retry[rows - 1].finish(jobs, late);
    if (bucket < 0 || !elapsed || elapsed > UINT32_MAX || (late && !extra)) return;
    Pair& p = samples[rows - 1][bucket];
    if (p.base != pending_base || p.trial != pending_trial) {
      p = {};
      p.base = pending_base;
      p.trial = pending_trial;
    }
    uint32_t& ns = p.ns[extra];
    // A refusal can return immediately but the GPU still has to do the CPU's work.
    if (late) {
      ns = 0;  // A successful probe must earn the handoff again.
    } else {
      ns = ns ? uint32_t((7ull * ns + elapsed) / 8) : uint32_t(elapsed);
    }
    ++p.visits;
  }
};

// The GPU's record of a sequence's visits (device memory): the last generation it rang; this visit's CPU pairs (their
// round pair index r * top_k + k and expert slot, in the order of `out`); and whether it computes them itself (late:
// the CPU did not answer in time, refused, or was still busy).
struct HybridVisit {
  uint32_t gen = 0;
  int32_t count = 0, late = 0, cache_jobs = 0;  // this visit's CPU experts from a cache split, zero otherwise
  uint32_t handed = 0, landed_late = 0;  // the visits that handed the CPU pairs, and those the GPU then computed
  CacheSplitStats cache{};
  int32_t pair[kHybridMaxPairs]{};
  int32_t slot[kHybridMaxPairs]{};
  CacheSplitTiming timing{};
};

}  // namespace flyx::cuda
