// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill residency solver over a model's resource manifest and walk (core/plan/resource_walk.h).
//
// Given a manifest, real memory budgets (held VRAM, pinned host RAM, available private host RAM), measured speeds
// (per-step GPU compute time from SpeedTable, measured pinned PCIe H2D/D2H rates, measured CPU pageable->pinned
// staging rate, optional VMM cost model), and which objects another session phase (e.g. decode layout) moves off the
// GPU, solves per weight object:
//   - resident for the pass vs streamed;
//   - for streamed weights: pinned vs pageable host home;
//   - ring depth (pull_ahead, stage_ahead).
//
// Constraints (walk formulas):
//   held_vram_bytes        = walk.arena_peak_bytes <= budgets.device_bytes
//   pinned_peak_bytes      = walk.host_peak_bytes  <= budgets.pinned_bytes
//   private_host_ram_bytes = walk.host_peak_bytes + walk.pageable_bytes <= budgets.ram_bytes
//
// Objective: minimum priced prefill pass makespan under a model of StepExecutor's ring: the CPU staging thread and
// the PCIe copy stream (H2D pulls, D2H write-backs) as FIFO lanes issued at their nominal begin_step / end_step
// points and sharing an optional host DDR cap, the GPU compute stream, plus per-step VMM. The model is priced, not
// replayed: in-place host reads, mapped reads, and executor lookahead stay outside it. Ties break deterministically
// on total transferred + staged bytes and private host RAM.
//
// Pure C++ in core/plan: knows no model family, layer kind special cases, or backend internals.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// Counts how each GPU stage in extract_prefill_step_speeds was priced from SpeedTable.
struct SpeedExtractionStats {
  int exact_stages = 0;               // exact measured point in SpeedTable
  int interpolated_stages = 0;        // bracketed two-rule bound between measured points
  int extrapolated_rows_stages = 0;   // roofline affine continuation above max measured rows
  int extrapolated_ctx_stages = 0;    // affine continuation above max measured context_pos
  int extrapolated_attn_split_stages = 0;  // causal split across max_ctx_rows (with affine ctx if needed)
};

// Measured hardware speeds used to price one walk pass.
struct PrefillStepSpeeds {
  std::vector<double> step_compute_ms;   // GPU compute time per manifest step (from SpeedTable)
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
  std::optional<VmmCostModel> vmm;       // optional measured per-granule VMM costs (PagedRuntime::probe_vmm_cost)
  SpeedExtractionStats stats;

  // ---- The roofline behind step_compute_ms, so an in-place read leaves device memory (build_step_speeds_from_hardware
  // fills these; a hand-filled or SpeedTable step_compute_ms has none and is priced as given) ----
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

// Caller-supplied model work callback for one step at (rows, context_pos); keeps core/plan independent of models/.
using StepWorkFn = std::function<std::optional<interfaces::LayerWork>(int step_index, int rows, int context_pos)>;

// Populates PrefillStepSpeeds from a measured SpeedTable (via TimeSource) and a model's layer_work callback.
// Returns false with an error naming any unmeasured scope.
bool extract_prefill_step_speeds(const interfaces::ResourceManifest& manifest, const SpeedTable& speed,
                                 const StepWorkFn& step_work, double stage_bytes_per_ms,
                                 const std::optional<VmmCostModel>& vmm, PrefillStepSpeeds* out,
                                 std::string* err = nullptr);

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

// Codes of ResidencySolverInput::move_in_source: where a shared weight's valid copy is when the request starts, read
// from the bound layout (RuntimeStateSnapshot::active_weights), never from a seed or a plan's intent.
inline constexpr uint8_t kMoveInNoDeviceCopy = 0;  // known absent: a candidate keeping it resident pays a whole H2D
inline constexpr uint8_t kMoveInDeviceCopy = 1;    // known resident, its host copy clean: leaving costs no D2H
inline constexpr uint8_t kMoveInDeviceOnly = 2;    // known resident under single_copy: leaving saves it whole (D2H)
inline constexpr uint8_t kMoveInUnknown = 3;       // the snapshot does not cover its class: priced as absent
inline constexpr uint8_t kMoveInUnpriced = 4;      // its class is not migrated (outside the active classes): no move
inline constexpr uint8_t kMoveInDisk = 5;          // cold load from Tier::Disk: initial placement pays no RAM->VRAM move-in

// The move from the bound layout into one candidate, before its first step. Weight objects only: KV, recurrent state
// and pass objects are never missing here (their reload belongs to the walk and the return home). It holds no part of
// the pass or of the return home, so pass_ms + home + move-in counts every byte once.
struct MoveInCost {
  uint64_t h2d_pinned_bytes = 0;    // entering residents whose host copy is pinned
  uint64_t h2d_pageable_bytes = 0;  // entering residents whose host copy is pageable (copied through the stage)
  uint64_t d2h_bytes = 0;           // leaving single-copy residents saved whole to host: an estimate (see `estimated`)
  uint64_t leave_bytes = 0;         // every leaving resident (clean ones only unmap)
  uint64_t map_granules = 0;        // entering residents' granules (rounding: count_move_in)
  uint64_t unmap_granules = 0;      // leaving residents' granules
  uint64_t unknown_bytes = 0;       // weight bytes whose source the snapshot does not cover (kMoveInUnknown)
  int entered_objects = 0;
  int left_objects = 0;
  // Part of the price is a conservative estimate: a single-copy exit is priced as a whole D2H although the runtime may
  // move less (file-backed external_host pages, a high-zone survivor, a partly populated range, a slot swap: none is
  // visible to the planner), or some source was unknown (priced as absent).
  bool estimated = false;
  double ms = 0.0;                  // price_move_in_ms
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
};

// Prices a WalkResult under a priced three-timeline model of StepExecutor's ring (nominal issue points;
// not replayed, so any executor lookahead stays outside the model):
//   - CPU staging thread executes stage_before_first and step[s].stage sequentially at stage_bytes_per_ms;
//   - PCIe copy stream executes pull_before_first, step[s].pull_for_next (H2D) and step[s].write_back (D2H) in FIFO
//     order, with end_step(s) fencing copy_stream after compute_done[s] whenever step s writes back or releases arena
//     ranges;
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

// A deeper ring than a solved candidate's own (pull_ahead, stage_ahead) worth one more joint solve: a heuristic, never
// a proof, and never a price (the caller re-solves residency at the proposed depth and prices every pass as usual).
// `manifest` is the manifest `walk` was made over (only its objects' sizes are read, for the publish map below).
// Read from `walk`, the candidate's walk under `plan`, and `speeds` of the same manifest: per use step u, its pull
// (h2d bytes / pcie_h2d_bytes_per_ms; a pull issued at step s is used at s + plan.pull_ahead, the before-first ones
// kept whole in the startup pull), its stage (pageable bytes / stage_bytes_per_ms) and each step's write-back
// (d2h bytes / pcie_d2h_bytes_per_ms, on the same copy FIFO as the pulls). Step 0's VMM is reduced by exactly the
// publish map price_walk_pass subtracts (each resident object rounded to granules on its own, plus the streaming
// arena), so a startup pull is never hidden behind publish time the pricer does not count.
//
// Depths are not swept exhaustively. For a sweep from lo to hi the candidates are lo+1, lo+2, lo+4, ... (geometric
// spacing, the neighbour first), the coverage estimate below when it lies inside, and hi itself, deduplicated:
// O(log n) depths, each replayed in O(n), O(n log n) overall, with no monotonicity assumed and the strict minimum
// kept (the smallest depth within the tie band). The coverage estimate for a pull is the fewest steps of compute
// right before its use that cover its pull time, max over uses (for a stage: right before its pull's issue step, at
// the pull depth just chosen); it ignores work ahead of it on its lane (write-backs on the FIFO), so it is a
// candidate only -- neither a strict upper bound (lane waits can need more) nor ever the search limit. The pull
// sweep runs deeper than the source pull at the source stage, bounded by pull_limit and the step count; the stage
// sweep then runs deeper than the source stage at that pull, to at most the step count, and only when something is
// staged at a measurable stage rate. The replay is price_walk_pass's three lanes at their nominal issue points
// (GPU, copy FIFO, CPU stage; the startup is one merged pull every step below the pull depth waits for in full),
// with no prev write-back stage clamp, no host DDR cap, and in-place reads (Keep::host_read and the hosted caches'
// fetch, speeds.hosted_read_bytes) priced additively off the link.
// nullopt: nothing deeper replays faster, no transfer to hide, or inputs it cannot read (no steps, speeds of
// another length -- hosted_read_bytes included --, a non-finite or negative step time, no H2D rate, a pull past the
// last step).
struct DeeperDepthProposal {
  int pull_ahead = 1;
  int stage_ahead = 0;          // the source's raw stage_ahead when nothing is pageable (0 = pull_ahead)
  double replay_ms = 0.0;       // the replay at the proposal (heuristic, never compared with a quote)
  double source_replay_ms = 0.0;  // the replay at the source depths
};
std::optional<DeeperDepthProposal> propose_deeper_prefill_depth(const interfaces::ResourceManifest& manifest,
                                                                 const WalkPlan& plan, const WalkResult& walk,
                                                                const PrefillStepSpeeds& speeds, int pull_limit);

// Serializes a HandPlan into the canonical JSON schema accepted by parse_hand_plan_json (tools/plans/*.json).
std::string format_hand_plan_json(const HandPlan& plan, const std::string& description = {});

// Export the selected walk without solving again. Refuse JSON that changes a decision on replay.
bool export_hand_plan(const interfaces::ResourceManifest& manifest, const WalkPlan& walk, const HandPlanShape& shape,
                      const std::string& name, const std::string& model, const std::string& description,
                      HandPlan* plan, std::string* json, std::string* err);

// True for weight object kinds whose residency/host-tier the solver decides.
bool is_weight_object_kind(interfaces::ObjectKind kind);

class HardwareSpeeds;

// Granule a move-in rounds to: the priced VMM model's, else the walk's held granule.
uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& vmm, uint64_t held_granule_bytes);

// Counts the move from `source` (one kMoveIn* code per manifest object; empty: every object unknown) into `wp`, plus
// `outside` (residents the source holds that the manifest does not name, which every candidate of it retires). Only
// weight objects move; must_be_resident ones never do. A resident entering from an absent or unknown source pays a
// whole H2D from its host tier (wp.host_pageable); one leaving unmaps, and under single_copy also saves itself whole.
// Granules: with `packed` (resident weights packed into one pool) the entering and leaving bytes each round up once,
// as the pool maps them; otherwise every object rounds up alone. Prices nothing (ms stays 0).
MoveInCost count_move_in(const interfaces::ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed);

// Prices a counted move with the HardwareSpeeds transition pricer: entering H2D (pageable through the copy rate) runs
// beside the leaving D2H (full duplex), then VMM maps entering granules (map + access) and unmaps leaving ones. Both
// overloads give the same price for speeds built by build_step_speeds_from_hardware.
double price_move_in_ms(const MoveInCost& cost, const HardwareSpeeds& speeds);
double price_move_in_ms(const MoveInCost& cost, const PrefillStepSpeeds& speeds);

// Primary budget bottleneck when solve_prefill_residency fails to find a feasible plan.
enum class ResidencyFailKind : uint8_t { none = 0, vram = 1, pinned = 2, ram = 3, other = 4 };

// Summary of one candidate pass shape evaluated during joint shape + residency search.
struct ShapeCandidateSummary {
  HandPlanShape shape;
  bool feasible = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  double total_ms = 0.0;
  double pass_ms = 0.0;
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double move_in_ms = 0.0;  // the winner's move from the bound layout (included in total_ms when priced)
  double compute_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;
  uint64_t held_vram_bytes = 0;
  uint64_t resident_weight_bytes = 0;
  int resident_weight_objects = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t private_host_ram_bytes = 0;
  uint64_t h2d_total_bytes = 0;
  uint64_t d2h_total_bytes = 0;
  uint64_t stage_bytes_total = 0;
  int pull_ahead = 1;
  int stage_ahead = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  bool budget_exhausted = false;  // this shape's search stopped early on ResidencySolverInput::max_walks
  SpeedExtractionStats speed_stats;
};

// Generates the default power-of-2 candidate shapes (pass_rows x sub_rows) from request_rows down to min_rows,
// capping step sub-batch rows (and pass_by_pass pass_rows) at max_sub_rows when max_sub_rows > 0.
std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows = 512, int max_sub_rows = 0);

using ManifestBuilderFn = std::function<interfaces::ResourceManifest(const HandPlanShape&)>;
using SpeedBuilderFn = std::function<bool(const interfaces::ResourceManifest&, const HandPlanShape&,
                                          PrefillStepSpeeds*, std::string*)>;
using OtherPhaseMaskFn = std::function<std::vector<uint8_t>(const interfaces::ResourceManifest&)>;
using BudgetForShapeFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

class PrefillPricing;  // core/plan/prefill_pricing.h
struct PrefillQuote;

struct ResidencySolverInput {
  const interfaces::ResourceManifest* manifest = nullptr;
  HandPlanShape shape;
  PrefillBudgets budgets;
  PrefillStepSpeeds speeds;
  // Optional per-object flag (empty = single-phase): 1 if another plan in the session (e.g. decode layout) moves the
  // object off GPU, forcing a host copy even when prefill keeps it resident.
  std::vector<uint8_t> moves_off_device_in_other_phase;
  // Optional per-object flag: 1 if another phase reads the object directly from GPU (Keep::host_read), forcing its
  // host copy (when not resident) onto pinned host memory rather than pageable RAM.
  std::vector<uint8_t> pinned_in_other_phase;
  // Optional per-object flag: 1 if decode keeps the object Keep::resident (weights + visit kv_exact / recurrent_state).
  // Used together with decode_held_peak_bytes to price non-overlappable decode copy-back, KV reload, and transition VMM.
  std::vector<uint8_t> decode_resident_in_other_phase;
  // Optional per-object flag (non-empty when runtime HostSlabs are already allocated at load phase=2):
  // 1 if the object's host slab is pageable, 0 if pinned. When set, the solver respects the exact live host slab
  // tiers (never emitting tier mismatches) and evaluates one exact walk instead of searching host-tier splits.
  std::vector<uint8_t> fixed_host_pageable;
  // Optional per-object flag: 1 if the object is session-permanent resident on GPU with no host copy
  // (session_resident_no_host); solver must always keep it Keep::resident with 0 host backing.
  std::vector<uint8_t> must_be_resident;
  // Optional per-object code for where the object's valid copy starts this pass (empty = unknown, every object alike):
  // 0 = no valid device copy, 1 = a valid device copy is already resident (RuntimeStateSnapshot::active_weights);
  // other values name further sources (kMoveIn*). Priced only under price_move_in; objects with different codes never
  // share an equivalence class, so move-in pricing by source keeps the class search exact.
  std::vector<uint8_t> move_in_source;
  // When true, every candidate's PassTiming::total_ms adds its move from move_in_source (count_move_in with
  // move_in_outside, packed as pack_resident_weights_in_pool, priced by price_move_in_ms) before any comparison: exact,
  // knapsack, ring depth and shape alike. False: codes only split classes.
  bool price_move_in = false;
  // Residents of the source the manifest does not name, retired by every candidate of it (count_move_in's `outside`).
  MoveInCost move_in_outside;
  // Every non-empty per-object vector above must hold one entry per manifest object; the solve fails otherwise.
  bool single_copy_experts = false;  // keep the load's ownership when a pass promotes a group
  uint64_t decode_held_peak_bytes = 0;
  // Optional joint shape-search callbacks. When build_manifest and build_speeds are set, solve_prefill_residency
  // searches over candidate_shapes (or default_candidate_shapes(shape.rows, min_shape_rows) when empty) jointly with
  // weight residency, host tier, and ring depth.
  ManifestBuilderFn build_manifest;
  SpeedBuilderFn build_speeds;
  OtherPhaseMaskFn build_other_phase_mask;
  OtherPhaseMaskFn build_pinned_in_other_phase_mask;
  OtherPhaseMaskFn build_decode_resident_mask;
  OtherPhaseMaskFn build_fixed_host_pageable_mask;
  OtherPhaseMaskFn build_must_be_resident_mask;
  OtherPhaseMaskFn build_move_in_source_mask;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> build_move_in_outside;
  BudgetForShapeFn budget_for_shape;
  std::vector<HandPlanShape> candidate_shapes;
  int min_shape_rows = 512;
  int max_shape_rows = 0;  // 0 = uncapped (up to shape.rows); >0 caps sub-pass rows (e.g. CUDA kMaxPrefillRows=16384)
  size_t max_seed_walks = 120;  // per-seed walk cap for marginal-gain knapsack (0 = default 120)
  // Optional deterministic budget over every real walk() of this one solve (0 = unlimited, the default: the search
  // below is then exactly as before).  When positive, all shapes of a joint search, every normalized ring depth,
  // every member/row-hold leaf, both knapsack seeds and every repair share this one cap: each candidate's walk over
  // the solved manifest and each pass walk of its quote are charged at the call site (a refused walk counts, a
  // reused one-pass walk is counted once).  The budget is never crossed: the walk that would cross it is not made,
  // the search stops there (a candidate whose quote stops mid-way is never feasible, a complete feasible winner
  // already found is kept), and the result reports budget_exhausted with exact = false.  A search whose last walk
  // exactly spends the budget but which otherwise traverses its whole domain is not truncated: budget_exhausted
  // stays false and exact keeps its meaning.
  size_t max_walks = 0;
  // Candidate ring depths to search. Empty defaults to {1, 2} for pull_ahead and {1, 2} for stage_ahead.
  // Pull candidates outside [1, U] (U: the minimum over the source manifest and every actual pass of
  // max(1, steps)) are dropped, an explicit list with none legal refuses the shape, and duplicates are searched
  // once (first-seen order). Stage candidates follow per pull: 0 reads as that pull depth, duplicates of the
  // effective depth are searched once, negative depths are dropped, and an explicit list of nothing else refuses.
  // Every normalized (pull, stage) pair is searched: a winner staging nothing at one stage never skips another.
  std::vector<int> candidate_pull_ahead;
  std::vector<int> candidate_stage_ahead;
  // When true (default), per-object row_result hold_between_uses (hold on GPU vs spill to host and re-pull) is a
  // solver decision variable competing for held VRAM alongside resident weights and shape.
  bool optimize_row_result_hold = true;
  // Informational metadata stamped into the emitted HandPlan JSON.
  std::string plan_name = "solved-prefill";
  std::string model_name;
  // Mask passed to WalkOptions::stream_arena_kind_mask (~0u = all kinds).
  uint32_t stream_arena_kind_mask = ~0u;
  // Passed to WalkOptions::include_lent_in_arena (true when backend packs prefill Keep::lent slices into arena).
  bool include_lent_in_arena = false;
  // Passed to WalkOptions::pack_resident_weights_in_pool (true when backend packs resident weights 256B-aligned).
  bool pack_resident_weights_in_pool = false;
  // When false, skips building HandPlan rules / JSON text (UnifiedPlanner consumes walk_plan/walk_result directly).
  bool emit_hand_plan_json = true;
  // Granule size passed to WalkOptions::held_granule_bytes (default 2 MiB CUDA VMM granule).
  uint64_t held_granule_bytes = 2ull << 20;
  // Optional: the work's passes under one solved shape (prefill_pricing.h), asked once per solved shape (input.shape
  // and *manifest, or each candidate shape of a joint search with the manifest built for it). The manifest is lent
  // for that shape's solve only: the pricing may alias it (a one-pass split whose pass manifest is that object reuses
  // the candidate's walk) and is dropped when the shape's solve ends. Unset: every candidate is its one walk over the
  // manifest against `budgets` (the standalone and CLI path, unchanged). Set: nullptr, a throw or a pricing that is not
  // ok() refuses the shape (fail_kind other); nothing falls back to the one-walk rule. Every candidate is then walked
  // under pricing.walk_options() (the bind's contract) and quoted over every pass before anything compares it:
  //   - candidates, ring depths and shapes compare by better_keys on the quote's keys (the move-in and the return home
  //     once each); feasibility is the quote's (each pass inside its own shape's budgets), and under max_walks every
  //     pass walk charges the one shared budget at its call site;
  //   - repairs and refusals read the quote: each budget's fit over every pass, the largest pass's peaks, the worst
  //     pass's shortfall and the tightest pass's device room; `budgets` is not read;
  //   - the device prune is a pass's (resident bytes plus that pass's largest step workspace over its device budget,
  //     on passes that hold every searched weight at its bytes), so `exact` keeps its meaning over every pass.
  // Each candidate costs its walk plus one projection, walk and price per pass (a one-pass split reusing its walk);
  // walks_evaluated counts them all, so max_seed_walks bounds the knapsack's walks, not its candidates.
  std::function<std::shared_ptr<const PrefillPricing>(const HandPlanShape&, const interfaces::ResourceManifest&)>
      build_prefill_pricing;
};

struct ResidencySolverResult {
  bool ok = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  // One of:
  //   "exact_branch_and_bound": every subset of the searched weight objects (each one's keep chosen on its own);
  //   "restricted_class_count_branch_and_bound": one resident count per weight equivalence class, its first members in
  //     part order resident. Equal class keys leave position apart (expert range, object order): which members stay
  //     streamed decides which neighbours coalesce in the stream arena, so other member choices can be faster, fit
  //     where none of these do, or tie on time with less held VRAM;
  //   "marginal_gain_knapsack": a bounded greedy over class counts and row_result holds.
  // The member search runs when its subsets (each class's resident count capped by the device prune) times the
  // row_result holds number at most 4096, those points times the searched objects at most 4096 x 12 (what a 12-object
  // domain prices), and the class counts would number at most 4096 too; else the class search when its counts do;
  // else the knapsack. Either branch and bound prices at most 4096 points per ring depth.
  std::string search_method;
  // True when no feasible plan in the searched domain beats the returned one on every key of the plan order (on
  // failure: the domain holds no feasible plan). Only the member search can claim it. The domain: every resident
  // subset of the weight objects with uses (must_be_resident ones always resident), every row_result hold, the
  // normalized ring depths (candidate_pull_ahead x candidate_stage_ahead after the [1, U] filter, the stage-0
  // reading and dedup above; no other depth), and every candidate shape of a joint search. Host tiers come from
  // fixed_host_pageable, else all pinned; ownership and KV placement follow the fixed policy. Pruning drops only
  // points whose resident bytes plus the largest step workspace exceed device_bytes. A point whose domain
  // placement misses a budget may return a fallback (HostTierAllocator split, single-copy ownership, smaller
  // stage ring, pageable or resident KV); fallbacks are not searched exhaustively. False for the class-count
  // search and the knapsack (their failures only say none was found), when any leaf was invalid or unpriced
  // (its walk did not price over the source manifest, or its quote was refused or unpriced on a fitting pass,
  // so it was proven neither feasible nor infeasible), or when a candidate shape could not be built or priced.
  // False whenever max_walks truncated the search (budget_exhausted below); a budget spent exactly by the final
  // candidate of a traversal that otherwise completes does not truncate it and exact may still hold.
  bool exact = false;
  // True when max_walks stopped this solve before its search had evaluated everything it would otherwise evaluate
  // (a walk at the cap was refused).  walks_evaluated then holds the walks actually made (never more than
  // max_walks), a complete feasible winner found before the stop is still returned, and a failure reports only
  // that none was found, never that none fits.  False for an unlimited solve, and when the final candidate exactly
  // spends the budget with the traversal otherwise complete.
  bool budget_exhausted = false;
  HandPlan hand_plan;
  std::string plan_json;
  WalkPlan walk_plan;
  WalkResult walk_result;
  PassTiming timing;
  uint64_t held_vram_bytes = 0;         // walk_result.arena_peak_bytes
  uint64_t pinned_peak_bytes = 0;       // walk_result.host_peak_bytes
  uint64_t private_host_ram_bytes = 0;  // walk_result.host_peak_bytes + walk_result.private_pageable_bytes
  uint64_t resident_weight_bytes = 0;
  uint64_t streamed_pinned_weight_bytes = 0;
  uint64_t streamed_pageable_weight_bytes = 0;
  int resident_weight_objects = 0;
  int streamed_pinned_weight_objects = 0;
  int streamed_pageable_weight_objects = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  SpeedExtractionStats speed_stats;
  std::vector<ShapeCandidateSummary> evaluated_shapes;
  // With build_prefill_pricing: the winner's quote over the work's passes, its `first` cleared (no manifest, projection
  // or walk: the caller binds walk_plan, its source decisions, over each pass). walk_plan and walk_result stay the
  // candidate's own decisions and walk over the solved manifest (what an allocator projects from, never the first
  // pass's projection). timing carries the quote's totals (total_ms = keys.total_ms with move_in once, pass_ms, compute,
  // exposed, in-pass VMM, the return home, ttft, stage bytes; no per-step timeline or lane times: each pass's price is
  // in passes), and held_vram_bytes, pinned_peak_bytes and private_host_ram_bytes are its largest pass's.
  // row_result_pinned_peak_bytes stays walk_result's. Null without a pricing, or when the solve failed.
  std::shared_ptr<const PrefillQuote> prefill_quote;
};

// Solves per-weight-object residency (resident vs streamed), host tier (pinned vs pageable), and ring depth
// (pull_ahead, stage_ahead) for the fastest prefill pass that fits all three real budgets.
ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input);

}  // namespace flyx::plan
