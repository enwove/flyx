// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time one walked prefill pass takes: the speeds it is priced at, its timeline, and what the return to decode adds.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/move_in.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Measured hardware speeds used to price one walk pass.
struct PrefillStepSpeeds {
  std::vector<double> step_compute_ms;   // GPU compute time per manifest step
  double pcie_h2d_bytes_per_ms = 0.0;    // measured pinned PCIe H2D rate (B/ms)
  double pcie_d2h_bytes_per_ms = 0.0;    // measured pinned PCIe D2H rate (B/ms)
  double stage_bytes_per_ms = 0.0;       // measured CPU pageable->pinned staging rate (B/ms)
  double decode_pageable_copy_bytes_per_ms = 0.0;  // multi-thread CPU pageable->pinned copy-back rate (0 = stage rate)
  // Explicit host DDR cap as priced by price_walk_pass (distinct from a derived estimate such as
  // HardwareSpeeds::effective_host_ddr_bytes_per_ms): a finite positive value hard-caps the stage, copy and in-place
  // read lanes together and each lane alone, and is never raised toward a lane's own peak; 0/negative/non-finite = off.
  double host_ddr_bytes_per_ms = 0.0;
  // Rate of Keep::host_read in-place reads (B/ms): a single-path rate, one GPU kernel reading mapped pinned host
  // memory with nothing else on the link (HardwareSpeeds::mapped_read_bytes_per_ms, the rate price_host_read_ms
  // uses), never a joint bound. 0/negative/non-finite = pcie_h2d_bytes_per_ms. price_walk_pass runs these reads on the
  // host-to-device link beside the H2D pulls, capped together at the faster of the two single-path rates.
  double pcie_mapped_bytes_per_ms = 0.0;
  // Per step, the rate of its in-place reads of expert groups (StepWalk::host_read_expert_bytes) where it is not
  // pcie_mapped_bytes_per_ms: a prompt pass's expert GEMM reading them in place
  // (HardwareSpeeds::pass_expert_read_bytes_per_ms).  Empty, or one per step; 0 at a step: pcie_mapped_bytes_per_ms.
  std::vector<double> pass_expert_read_bytes_per_ms;
  std::optional<VmmCostModel> vmm;       // optional measured per-granule VMM costs (PagedRuntime::probe_vmm_cost)
  double host_pin_alloc_bytes_per_ms = 0.0;  // HardwareSpeeds::host_pin_alloc_bytes_per_ms (0 = unmeasured)

  // ---- The roofline behind step_compute_ms, so an in-place read leaves device memory (build_step_speeds_from_hardware
  // fills these; a hand-filled step_compute_ms has none and is priced as given) ----
  // One step's price in the terms HardwareSpeeds::price_step_compute_ms combines: attention (its FLOPs against its K/V
  // read), then the GPU GEMM (its FLOPs against weight + activation reads) beside any CPU cold experts, then the launch
  // floor.  price_ms(0, 0) is that price; price_ms(w, kv) reads w fewer weight bytes and kv fewer K/V bytes from device
  // memory and changes nothing else (FLOPs, activations, CPU cold experts, launches).
  struct StepParts {
    double priced_ms = 0.0;  // price_ms(0, 0): the step_compute_ms built from them (another value there drops them)
    double hbm_bytes_per_ms = 0.0;
    double attn_compute_ms = 0.0;
    double kv_bytes = 0.0;      // K/V bytes the attention term reads from device memory
    double gemm_compute_ms = 0.0;
    double weight_bytes = 0.0;  // weight bytes the GEMM term reads from device memory
    double act_bytes = 0.0;     // activation bytes beside them: never credited
    bool has_cpu_cold = false;
    double cpu_cold_ms = 0.0;   // CPU cold experts: overlap the GPU GEMM term only
    double floor_ms = 0.0;      // launch floor
    double price_ms(double weight_credit_bytes, double kv_credit_bytes) const {
      const double kv = kv_credit_bytes > 0.0 ? larger(0.0, kv_bytes - kv_credit_bytes) : kv_bytes;
      const double weights = weight_credit_bytes > 0.0 ? larger(0.0, weight_bytes - weight_credit_bytes) : weight_bytes;
      const double attn_ms = larger(attn_compute_ms, kv / hbm_bytes_per_ms);
      const double ffn_gpu_ms = larger(gemm_compute_ms, (weights + act_bytes) / hbm_bytes_per_ms);
      const double ffn_ms = has_cpu_cold ? larger(ffn_gpu_ms, cpu_cold_ms) : ffn_gpu_ms;
      return larger(attn_ms + ffn_ms + floor_ms, 1e-4);
    }
    static double larger(double a, double b) { return a < b ? b : a; }  // std::max's argument order and NaN rule
  };
  // One object a step reads (one entry per object with link bytes): `mapped_bytes`, what the walk reads over the link
  // when a candidate keeps it Keep::host_read (each piece's read_in_place_bytes, else its read range); `credit_bytes`,
  // what the step's roofline counted as device-memory reads of those same pieces, at most their mapped bytes, in the
  // K/V term when `kv`, else the weight term (0 for activations and other kinds).
  struct HbmCredit {
    int object = -1;
    bool kv = false;
    double credit_bytes = 0.0;
    uint64_t mapped_bytes = 0;
  };
  std::vector<StepParts> step_parts;       // empty, or one per step
  std::vector<HbmCredit> hbm_credits;      // step s's: [hbm_credit_begin[s], hbm_credit_begin[s + 1])
  std::vector<uint32_t> hbm_credit_begin;  // empty, or one more than the steps
  // Steps with weight or K/V uses whose estimate gave no per-use split (StepWorkEstimate::use_read_bytes): none of
  // their in-place reads leaves device memory, so such a step is priced as it was before (both reads counted).
  int hbm_unattributed_steps = 0;

  // ---- A session's hosted K/V caches (KvHome::hosted_qsa): no manifest object, the backend's own model-level quote
  // placed on the steps that read them (attribute_hosted_fetch, core/plan/prefill_pricing.h) ----
  // Bytes step s fetches from host memory into its hosted caches' device cells before its attention reads them: the
  // backend's k_qsa_fetch* kernels, launched on the step's own compute stream between its selection and the attention
  // (CUDA qsa_prepare inside indexed_attention), reading page-locked host memory in place.  So they are in-place reads:
  // price_walk_pass runs them on the in-place lane right after the step's Keep::host_read bytes and before its compute,
  // sharing the host-to-device link with the H2D pulls and the host DDR cap with every lane, and never hidden behind
  // the step's own compute.  Empty (no hosted fetch: every price is as before), or one per step.
  std::vector<uint64_t> hosted_read_bytes;
  // Their single-path rate (B/ms); 0/negative/non-finite = pcie_h2d_bytes_per_ms (the rate the hosted quote has always
  // been priced at: hosted_fetch_ms).
  double hosted_read_bytes_per_ms = 0.0;
};

// Priced timeline and breakdown for one step of the walk.
struct StepTiming {
  int step_index = 0;
  double compute_ms = 0.0;           // GPU compute time (plus in-place host_read time if any)
  double h2d_ms = 0.0;               // H2D time of pull_for_next issued at this step
  double d2h_ms = 0.0;               // D2H time of write_back issued at end of this step
  double stage_ms = 0.0;             // CPU staging time of stage issued at this step
  double vmm_ms = 0.0;               // per-step workspace delta + Keep::lent VMM time
  double exposed_transfer_ms = 0.0;  // stall before compute starts waiting on this step's pull/stage
  double step_ms = 0.0;              // wall-clock contribution of this step (comp_end - prev_comp_end)
  double comp_start_ms = 0.0;
  double comp_end_ms = 0.0;
  double pull_start_ms = 0.0;
  double pull_end_ms = 0.0;
  double stage_start_ms = 0.0;
  double stage_end_ms = 0.0;
  double wb_end_ms = 0.0;
  double hosted_read_ms = 0.0;       // of compute_ms: the hosted caches' fetch (PrefillStepSpeeds::hosted_read_bytes)
};

// Priced timeline for the whole walk pass under a priced model of StepExecutor's ring overlap (not a
// replay: executor lookahead beyond nominal issue points stays outside).
struct PassTiming {
  bool valid = false;
  std::string error;
  double total_ms = 0.0;                   // makespan of the pass (including startup pull/stage and final D2H drain)
  double compute_total_ms = 0.0;           // sum of compute_ms across all steps
  double exposed_transfer_total_ms = 0.0;  // sum of exposed_transfer_ms + trailing D2H drain
  double startup_stall_ms = 0.0;           // time before step 0 compute starts (stage_before_first + pull_before_first)
  double h2d_total_ms = 0.0;               // total H2D busy time (pull_before_first + all pull_for_next)
  double d2h_total_ms = 0.0;               // total D2H busy time (all write_backs)
  double stage_total_ms = 0.0;             // total CPU staging busy time (stage_before_first + all stage)
  double vmm_pass_total_ms = 0.0;          // workspace delta + Keep::lent VMM inside the pass
  double vmm_publish_ms = 0.0;             // one-time resident + streaming-arena map at plan publish (informational)
  double pass_ms = 0.0;                    // prefill pass makespan alone (max(t_gpu, t_copy, t_stage))
  double decode_copy_back_ms = 0.0;        // non-overlappable decode-only weight copy-back before decode step 0
  double kv_reload_ms = 0.0;               // reload of decode-resident kv_exact / recurrent_state after prefill
  double transition_vmm_ms = 0.0;          // prefill<->decode VMM unmap/map/access for non-overlapped + arena granules
  double ttft_ms = 0.0;                    // pass_ms + decode_copy_back_ms + kv_reload_ms + transition_vmm_ms
  uint64_t decode_only_weight_bytes = 0;   // decode-resident weight bytes not kept resident in prefill
  uint64_t tail_overlapped_decode_bytes = 0;  // decode-only weight bytes overlapped via idle VRAM headroom during pass
  uint64_t non_overlappable_pinned_bytes = 0;
  uint64_t non_overlappable_pageable_bytes = 0;
  uint64_t kv_reload_bytes = 0;
  uint64_t stage_bytes_total = 0;          // total bytes copied pageable->pinned during the pass
  // The hosted caches' fetch inside the pass (PrefillStepSpeeds::hosted_read_bytes): its bytes, and its busy time on
  // the in-place lane (contended where it shared the link or the DDR cap), part of compute_total_ms and of pass_ms.
  uint64_t hosted_read_bytes_total = 0;
  double hosted_read_total_ms = 0.0;
  std::vector<StepTiming> steps;
  // Set by the solver's candidate scoring when ResidencySolverInput::price_move_in holds (never by price_walk_pass):
  // then total_ms = ttft_ms + move_in.ms, so every comparison sees the move from the bound layout exactly once.
  MoveInCost move_in;
};

// Optional decode-phase transition context for pricing non-overlappable decode weight copy-back, KV/ShortConv reload,
// and prefill<->decode VMM transition cost into TTFT (empty = single-phase prefill pass only).
struct DecodeTransitionContext {
  std::span<const uint8_t> decode_resident_in_other_phase;
  uint64_t decode_held_peak_bytes = 0;
  uint64_t held_granule_bytes = 2ull << 20;
  // Shared pre-mapped phase pool (WalkOptions::pack_resident_weights_in_pool): pool VA granules stay mapped across
  // phase=0 <-> phase=1, so returning to decode touches VMM only for fixed-VA KV reloads and net pool growth.
  bool pack_resident_weights_in_pool = false;
};

// Prices a WalkResult under a priced three-timeline model of StepExecutor's ring (nominal issue points;
// not replayed, so any executor lookahead stays outside the model):
//   - CPU staging thread executes stage_before_first and step[s].stage sequentially at stage_bytes_per_ms;
//   - PCIe copy stream executes pull_before_first, step[s].pull_for_next (H2D) and step[s].write_back (D2H) in FIFO
//     order, step s's write-back once its compute has ended (the fence of a step that only releases arena ranges has
//     no bytes and moves nothing: it is not modeled);
//   - GPU compute stream starts step s at max(prev_comp_end + step_vmm_ms, pull_end[issuer(s)]) where
//     issuer(s) = (s < pull_ahead) ? -1 : (s - pull_ahead), reads step s's Keep::host_read bytes in place first
//     (pcie_mapped_bytes_per_ms alone), then its hosted caches' fetch (speeds.hosted_read_bytes, at
//     hosted_read_bytes_per_ms), then runs its compute; the in-place reads share the host-to-device link with the H2D
//     pulls (a D2H write-back runs the other direction).  Uncontended, a step's compute is its kernel time plus each
//     read's bytes / rate, the additive price verbatim; otherwise its kernel follows the last read's end.
// A finite positive speeds.host_ddr_bytes_per_ms is an explicit hard cap on the stage, copy and in-place read lanes
// together and on each lane alone. Refuses a plan whose CPU reads a Keep::host_read object in place
// (compute_target CPU): those are host DDR reads, not link traffic. When `transition` supplies decode residency, adds
// non-overlappable decode
// copy-back, KV reload, and transition VMM
// into `ttft_ms` and `total_ms` (keeping `pass_ms` for the pass makespan alone).
PassTiming price_walk_pass(const interfaces::ResourceManifest& manifest, const WalkPlan& plan,
                           const WalkResult& walk_result, const PrefillStepSpeeds& speeds,
                           const DecodeTransitionContext* transition = nullptr);

// The one-time publish map priced out of step 0: the streaming arena plus each resident object rounded to granules on
// its own (never the resident total rounded once).  price_walk_pass publishes exactly this and
// propose_deeper_prefill_depth subtracts exactly this, so the two never disagree about how much of step 0's VMM is
// publish rather than pass time.  0 without a VMM model.
double publish_vmm_ms(const interfaces::ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                      const PrefillStepSpeeds& speeds);

// The rate step `step`'s in-place reads run at alone: `mapped_rate`, or where the step reads its expert groups at a
// pass rate (PrefillStepSpeeds::pass_expert_read_bytes_per_ms), the one that moves all its bytes in the time they take
// at the two rates.  `speeds` states no such rates or one per step.
double in_place_read_rate(const StepWalk& walked, const PrefillStepSpeeds& speeds, size_t step, double mapped_rate);

}  // namespace flyx::plan
