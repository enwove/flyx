// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where NVFP4 expert offload computes its cold experts (option expert_path, weight-offload.md): the mapped path (the
// GPU reads their host pages over the link: the GPU's bits), the mapped path with part of each round's host gate|up
// on the CPU (the hybrid cold experts, plan A: the GPU's bits too), or the CPU cold-expert path (the CPU computes
// them: its own arithmetic, so the output depends on the placement and on the machine).  auto, the default, chooses
// for a model whose offloaded experts are mostly NVFP4 from this machine's measured rates: the link's (pinned host
// to device copies), the CPU path's NVFP4 dots on its threads over host memory, and the hybrid's exact NVFP4 gate|up
// on its workers.  Once a complete probe succeeds for a machine configuration, its rates are kept in process memory
// and persisted in a versioned, checksummed disk file keyed by the GPU, its PCI slot and driver, the CPU, thread
// counts, and runtime mode flags (option expert_path_cache); incomplete probes may be retried on a later load, and
// live host-memory or Windows commit headroom can still steer auto away from the CPU path for the same round shape.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

struct BackendOptions;

enum class ExpertPath { automatic = 0, mapped = 1, hybrid = 2, cpu = 3 };
const char* expert_path_name(ExpertPath path);

// Wide round row count measured by the visit-level CPU path probe (plain 1-row vs 4-row verify rounds).
constexpr int kPathProbeWideRows = 4;

// A machine's rates, GB/s of expert bytes (0: not measured), every choice's from one probe. v5 measures the active
// CPU path (ggml order) and both hybrid NVFP4 paths (q8 and vec); the removed GPU-order CPU fields stay 0 and old
// v4 records are rejected.
struct PathRates {
  double link = 0;   // pinned host memory to the device
  double cpu = 0;    // the CPU path's NVFP4 dots (its kernels, one input row) on cpu_threads over host memory, in the
                     // active order (select_active_rates: always ggml's now)
  double exact = 0;  // the hybrid's fast NVFP4 gate|up (one row) on hybrid_threads, for the options' rounds
                     // (exact_q8 or exact_vec; 0 under mma tensor-core rounds, which take no CPU visits)
  double cpu_ggml = 0, cpu_gpu = 0;    // the CPU path's NVFP4 dot in ggml's order (cpu_gpu: removed GPU order, 0)
  double exact_vec = 0, exact_q8 = 0;  // the hybrid's fast NVFP4 gate|up under the vector and the q8 rounds
  // Visit-level CPU path rates (GB/s) at 1 and kPathProbeWideRows round rows, including the GPU<->Host ticket handoff
  // and ColdPool dispatch over cold DRAM. Active selection (cpu_r1, cpu_r4) follows cpu_gpu vs cpu_ggml.
  double cpu_r1 = 0, cpu_r4 = 0;
  double cpu_ggml_r1 = 0, cpu_ggml_r4 = 0;
  double cpu_gpu_r1 = 0, cpu_gpu_r4 = 0;
  // Solo GPU mapped-page read rate and concurrent GPU mapped-read + hybrid CPU gate|up rates (GB/s) over shared DDR.
  // Active selection (hybrid_link, hybrid_exact) follows exact_q8 vs exact_vec (0 under mma).
  double link_mapped = 0;
  double hybrid_link = 0, hybrid_exact = 0;
  double hybrid_link_vec = 0, hybrid_exact_vec = 0;
  double hybrid_link_q8 = 0, hybrid_exact_q8 = 0;
  // Multi-row (L2-resident weight slice) CPU cold-expert compute ceiling in GFLOP/s for vec and q8 rounds.
  double exact_vec_gflops = 0, exact_q8_gflops = 0;
  int cpu_threads = 0, hybrid_threads = 0;
};

// One choice of NVFP4 offload arithmetic (weight-offload.md, numerics.md), what a chooser picks per request
// (unified-planner A3): where the cold experts compute, the NVFP4 rounds' kernels, and the 8-bit rounds' SiTU.  Each
// combination is its own arithmetic contract: within one, the CPU path's output still depends on the placement (its
// own arithmetic: Gate 4, KL close to the mapped path, not bits), and the hybrid's on worker timing; tokens change
// between two.  Switching rounds or SiTU rebuilds the rounds' graphs; switching the path also moves the placement
// (the CPU path ranks residents its own way).
struct ExpertChoice {
  ExpertPath path = ExpertPath::mapped;  // mapped, hybrid or cpu (not automatic)
  int rounds = 0;                        // moe_nvfp4_rounds: 0 mma (tensor cores), 1 vec, 2 q8 (kNvfp4Rounds*)
  bool cpu_gpu_order = false;            // deprecated no-op (expert_cpu_order=gpu; the GPU-order kernels were
                                         // removed in Gate 4: the CPU path always uses its own arithmetic)
  bool exact_situ = false;               // moe_situ=exact (the 8-bit rounds' kernels only)
};
// The backend options that pin c (comma-separated, for --backend-opt or a /v1/load field).
std::string expert_choice_options(const ExpertChoice& c);
// Whether c's output is the same at every placement of the resident experts: the mapped path only (the GPU computes
// every expert the same way). The CPU path uses its own arithmetic (Gate 4), and the hybrid's answer depends on
// worker timing, so neither is placement-invariant anymore.
bool expert_choice_placement_invariant(const ExpertChoice& c);
// What c leaves out ("" if nothing): the hybrid hands no NVFP4 gate|up to the CPU under tensor-core mma rounds
// (its workers take q8 and vec visits only); expert_cpu_order=gpu is a deprecated no-op; the exact SiTU acts only on
// 8-bit rounds (GGML blocks, NVFP4 under q8); the CPU path's output depends on the placement.
std::string expert_choice_caveat(const ExpertChoice& c);
// The predicted seconds per GB of a round's cold experts under c, from the rates (expert_path_times with c's own
// CPU-side rates); infinity where a rate it needs is not measured.
double expert_choice_seconds_per_gb(const PathRates& r, const ExpertChoice& c, int round_rows = 1,
                                    double gu_share = 2.0 / 3.0);

// The CPU path where its effective visit-level rate at the load's round row count clears its threshold against the
// fastest non-CPU path (mapped or hybrid).  Against mapped it needs kCpuPathRatio of the mapped read rate: its cold
// dots overlap the GPU's resident work instead of stalling it, and its placement by routes leaves it fewer cold bytes.
// Where the hybrid beats mapped by kHybridPathMargin, the hybrid already runs CPU workers alongside the GPU on
// gate|up, so the CPU path needs kCpuVsHybridRatio of the hybrid's predicted cold-read rate.  At 1-row plain rounds,
// per-visit GPU<->Host handoff and small-batch pool dispatch lower the effective visit rate (especially on Windows
// WDDM); at wider verify rounds (e.g. DSpark 4 rows), handoff amortizes and larger batches raise the visit rate.
constexpr double kCpuPathRatio = 0.7, kCpuVsHybridRatio = 0.85, kHybridPathMargin = 1.25;
// Visit-level CPU path rate (GB/s): interpolates reciprocal rate (1/rate) linearly in 1/round_rows between cpu_r1 and
// cpu_r4, capped at max(r.cpu, r.cpu_r1, r.cpu_r4) (falling back to available endpoints or r.cpu when missing).
double cpu_rate_at(const PathRates& r, int round_rows = 1);
// The choice from the rates at round_rows.  cpu false: the faster of mapped and hybrid (CPU path refused).
ExpertPath choose_expert_path(const PathRates& r, int round_rows, bool cpu = true, double gu_share = 2.0 / 3.0);
ExpertPath choose_expert_path(const PathRates& r, bool cpu = true);
// Whether the CPU path's host bytes (its pinned bank planes, and the CPU kernels' own copy of the cold experts in the
// file's blocks, pageable: twice the mapped path's pages) fit in kCpuPathHostShare of the host room the core gives
// (BackendOptions::host_room; 0: not given, no limit).  Past it auto takes the faster of the other two paths.  At
// 71/128 the copy is some 7 GiB (Linux: 6.97 GiB anonymous beside 7.26 GiB of pinned planes; Windows: 7.1 GiB more in
// RAM than the mapped path).  The rest of the room is left to the sessions' host K/V and to what a first request
// allocates past its plan.
constexpr double kCpuPathHostShare = 0.75;
bool cpu_path_fits_host(uint64_t cpu_host_bytes, uint64_t host_room);
// Windows also charges the process's device allocations to its commit (WDDM: cudaMalloc and cuMemCreate device
// memory, some 11 GiB at 71/128 on a 16 GB card), so system commit is host memory and VRAM together: on a 31 GB host
// with a 59 GiB commit limit it reached the limit, the pagefile grew, and the CPU path's pageable copy was paged out
// (45-53 tok/s against the mapped path's 87-89).  There the CPU path's host bytes and the device memory the load may
// take must fit in kCpuPathHostShare of the commit headroom (the commit limit less the commit charge; 0: not
// measured, no limit).
bool cpu_path_fits_commit(uint64_t cpu_host_bytes, uint64_t device_bytes, uint64_t commit_headroom);
// The predicted seconds per GB of each path at round_rows, for the report.
void expert_path_times(const PathRates& r, int round_rows, double* mapped, double* hybrid, double* cpu,
                       double gu_share = 2.0 / 3.0);
void expert_path_times(const PathRates& r, double* mapped, double* hybrid, double* cpu);

// What of an MoE layer no cold-expert path takes, with commas between; empty where one may take it (load_layout.h,
// which declares it too, names the texts and says why).  Its definition is expert_path.cpp's, which the device-free
// tests compile without load_layout.cpp: declared here so that file sees its own declaration.  Such a layer has no
// cold expert at any split, so nvfp4_expert_offload, nvfp4_expert_gu_share and expert_path_ticket_eligible count none.
std::string cold_refusal(const flyx_moe_block& f);
// Whether NVFP4 planes (GGUF NVFP4 experts) hold at least half of the bytes of the model's offloadable experts, gate|up
// and down, and some experts are left past the residency cap: the layers the CPU path computes (a stored gate|up, or
// gate and up run apart, of SiTU or SwiGLU with no expert bias; the others keep every expert on the GPU off mapped
// pages).
bool nvfp4_expert_offload(const flyx_model_desc& d, int gpu_experts);
// Fraction of cold expert bytes held by hybrid-eligible gate|up (or gate + up) projections vs total cold expert bytes
// across MoE blocks under mapped_cold_split placement; ineligible gate|up bytes are charged to the serial bucket so
// unsupported shapes/layouts cannot inflate hybrid speedup.  Defaults to 2/3 only when no cold bytes exist.
double nvfp4_expert_gu_share(const flyx_model_desc& d, int gpu_experts, bool packed_blocks = true, int rounds = 2);

// Whether the model's routed experts are an NVFP4 expert file's: every MoE block's gate|up (or gate and up) and down
// GGUF NVFP4 or Q8_0, some NVFP4 (ggml-org's Inkling-2-Mini NVFP4: NVFP4 in layers 0-19, Q8_0 after), its activation
// SwiGLU or SiTU with no expert bias (not gpt-oss's).  Not a file of other GGML blocks beside them (UD-Q2_K_XL, whose
// downs are NVFP4 in 11 layers), nor one of Q8_0 experts alone, nor flyx's own NVFP4 planes (FLYX_DT_NVFP4, which the
// CPU path's GPU order does not read).
// With the packed-blocks option supplied, also require Q8_0 experts to remain packed and take Q8 inputs.
bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks = std::nullopt);
// The NVFP4 decode options a load leaves to auto (option values "auto", the default; resolve_nvfp4_decode in
// expert_path_rates.cpp sets them): on an NVFP4 expert file the q8 rounds and the exact SiTU (the q8exact bundle),
// elsewhere the tensor-core rounds and the fast SiTU. The CPU path always uses its own arithmetic now (the GPU-order
// kernels were removed in Gate 4: expert_cpu_order is a deprecated no-op). An option given keeps its value; one left
// to auto follows the bundle only where it still holds (the exact SiTU under q8 rounds).
struct Nvfp4Decode {
  int rounds;          // moe_nvfp4_rounds (kNvfp4Rounds*)
  bool exact_situ;     // moe_situ=exact
  bool cpu_gpu_order;  // deprecated no-op (expert_cpu_order=gpu; always resolved to false)
};
// The choice for a file (q8exact bundle or not) from the options given (-1: left to auto; rounds kNvfp4Rounds*).
Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given, int gpu_order_given);

// "0": none; "auto": beside the decode profiles; else that folder.
std::filesystem::path expert_path_folder(const std::string& option);
// The file of a machine (its identity: the caller's text) and its text: a version line, the key, the rates, a checksum.
// The rest of this header is CUDA-free (tests run it on the CPU); the last two need the device (expert_path_rates.cpp).
uint64_t expert_path_key(const std::string& machine);
// Stable machine ID for plan calibrations (core/plan/chooser.h), decoupled from the rates cache version so bumping the
// rates file schema does not invalidate existing calibrations; returns 0 on an empty identity string.
uint64_t expert_path_machine_id_from_string(const std::string& machine);
std::filesystem::path expert_path_file(const std::filesystem::path& folder, uint64_t key);
std::string encode_path_rates(uint64_t key, const PathRates& r);
bool decode_path_rates(const std::string& text, uint64_t key, PathRates* r);

// This machine's rates: in memory after the first look this process, else the cache's file, else measured and written
// there (expert_path_rates.cpp; needs the device).  source: "cached", "measured" or "kept" (this process's).
PathRates expert_path_rates(const BackendOptions& o, const char** source = nullptr);
// Stable machine identity key for plan calibrations (needs the device; 0 if device properties cannot be queried).
uint64_t expert_path_machine_key(const BackendOptions& o);

// o's choice, and o set to c (expert_path, moe_nvfp4_rounds, expert_cpu_order, moe_situ): the same as the options
// expert_choice_options(c) give (expert_path_rates.cpp).
ExpertChoice expert_choice_of(const BackendOptions& o);
void apply_expert_choice(const ExpertChoice& c, BackendOptions* o);

// o's NVFP4 decode options where left to auto (nvfp4_decode_for over nvfp4_expert_file(d)); the given ones as they
// are.  Before resolve_expert_path, whose auto reads the CPU-side rates of the order and rounds this gives.  why: what
// auto chose, for the verbose report ("" where nothing was left to auto).
void resolve_nvfp4_decode(const flyx_model_desc& d, BackendOptions* o, std::string* why = nullptr);

// Removed with the GPU-bits reproduction kernels in Gate 4: no CPU arithmetic reproduces the mapped path's bits
// anymore (cpu_path_bit_identical was its check). The CPU path always uses its own arithmetic; see cpu_path_moves_tokens
// (loader/bind.cpp) and resolve_expert_path's plain-shape pricing (expert_path_rates.cpp).

// Whether this model, option set, and decode round width can actually use the deferred ticketed CPU handoff at
// runtime (matching load_layout.cpp placement_blocks and hybrid_moe.cpp direct/ticketed/deferred gates).
bool expert_path_ticket_eligible(const flyx_model_desc& d, const BackendOptions& o, int round_rows);

// Test hook: when non-null, expert_path_rates returns *rates (with active order/round selection applied) without
// probing or touching disk.  Pass nullptr to restore normal behavior.
void expert_path_rates_override_for_test(const PathRates* rates);
// Test hook: when non-null, commit_headroom() returns *headroom instead of querying the OS; pass nullptr to restore
// normal behavior.
void expert_path_commit_headroom_override_for_test(const std::optional<uint64_t>* headroom);
// Test hook: optional callback invoked inside probe worker threads (stage: 0 = best_pass, 1 = hybrid concurrent,
// 2 = ticketed visit driver; worker: 0-based worker index).  Pass nullptr to clear.
using ProbeWorkerHook = void (*)(int stage, int worker, void* ctx);
void expert_path_probe_worker_hook_for_test(ProbeWorkerHook hook, void* ctx = nullptr);
// Whether a CUDA runtime error code indicates a sticky/context-fatal failure (not safe to clear or swallow).
bool is_cuda_context_fatal_code(int cuda_error);
// Test hook: inject a CUDA runtime error code into expert_path_rates' link probe (0 = none).
void expert_path_probe_cuda_error_for_test(int cuda_error);
// Test hook: inject a CUDA runtime error code into expert_path_rates' capability query (0 = none).
void expert_path_probe_cap_error_for_test(int cuda_error);
// Test helper: v4 rates cache key for the given options (0 if device properties cannot be queried).
uint64_t expert_path_rates_key_for_test(const BackendOptions& o);

// Check whether a CPU cold-expert plan of `bytes` host memory fits the host-room and (on Windows) commit-headroom
// guards (device_vram: hypothetical VRAM budget for estimate_load, 0 queries live free VRAM).  Returns true when
// allowed; false when refused (populating *why if non-null).
bool check_cpu_path_host_commit(const BackendOptions& o, uint64_t bytes, uint64_t device_vram = 0,
                                std::string* why = nullptr);

// o's path: expert_path, or with auto (neither expert_direct nor expert_hybrid given) the choice above where the
// model's offload is NVFP4 expert offload over mapped pages; it sets expert_direct and expert_hybrid.  why: what was
// chosen and from what, for the verbose report ("" where auto left the options as they were).  held_pinned: pinned
// bytes held by already-open models that will close before this load; device_vram: hypothetical VRAM budget for
// estimate_load (0 queries live free VRAM).
void resolve_expert_path(const flyx_model_desc& d, BackendOptions* o, std::string* why = nullptr,
                         size_t held_pinned = 0, uint64_t device_vram = 0);

}  // namespace flyx::cuda
