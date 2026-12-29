// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Machine-rate probing, caching, and option resolution for MoE cold-expert offload (weight-offload.md): the PCIe link,
// solo GPU mapped-page reads, CPU NVFP4 dots (ggml order), and hybrid split-plane NVFP4 or MXFP4 bandwidth and L2
// compute ceiling (q8 rounds).  Once a complete probe succeeds for a machine configuration, its rates are
// kept in process memory and persisted in a versioned, checksummed disk file keyed by the GPU, its PCI slot and
// driver, the CPU, thread counts, and ISA limits (option expert_path_cache).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "core/interfaces/atomic_file.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

struct BackendOptions;

enum class ExpertPath { automatic = 0, mapped = 1, hybrid = 2 };
const char* expert_path_name(ExpertPath path);

// A machine's rates, GB/s of expert bytes (0: not measured).
struct PathRates {
  double link = 0;          // pinned host memory to the device (GB/s)
  double link_mapped = 0;   // solo GPU mapped-page read rate (GB/s)
  double cpu_ggml = 0, cpu_gpu = 0;    // the CPU path's NVFP4 dot in ggml's order (cpu_gpu: the GPU's order, 0)
  double exact_q8 = 0;  // hybrid NVFP4 gate|up or both MXFP4 projections under the q8 rounds
  // Multi-row (L2-resident weight slice) CPU cold-expert compute ceiling in GFLOP/s for the q8 rounds.
  double exact_q8_gflops = 0;
  int cpu_threads = 0, hybrid_threads = 0;
};

// Whether a target MoE block of the model has latent experts (latent > 0, NemoChonk's), whose cold experts no plan gives
// the CPU (cold_cpu_projection_fit).  An MTP layer's MoE is the drafter's, never a cold layer.
bool latent_experts(const flyx_model_desc& d);
// Why the CPU computes none of the model's experts: "moe block N: its experts have no CPU path (latent experts)", for
// its first target MoE block of latent experts that are not squared-ReLU MXFP4 ones on 8-bit inputs, the ones whose
// expert cache may leave the CPU part of its misses (paged::cache_split_fit); "" where it has none.  Such a layer pages
// through the GPU's paths all the same; open refuses the options that ask the CPU for its experts.  Squared-ReLU
// experts on hidden rows (Nemotron-H's) have no CPU path either; open takes those options for them, the planner giving
// the CPU none of their work.
std::string cpu_path_refusal(const flyx_model_desc& d);
// The blocks that are an MTP layer's MoE: draft-only experts, which plain decoding never runs (a flag a block; d's
// blocks given).
std::vector<char> draft_moe_blocks(const flyx_model_desc& d);
// Whether the model's routed experts are an NVFP4 expert file's: every MoE block's gate|up (or gate and up) and down
// GGUF NVFP4 or Q8_0, some NVFP4 (ggml-org's Inkling-2-Mini NVFP4: NVFP4 in layers 0-19, Q8_0 after), its activation
// SwiGLU, SiTU or a gateless expert's relu^2, with no expert bias (not gpt-oss's).  Not a file of other GGML blocks
// beside them (UD-Q2_K_XL, whose downs are NVFP4 in 11 layers), nor one of Q8_0 experts alone, nor flyx's own NVFP4
// planes (FLYX_DT_NVFP4).
// With the packed-blocks option supplied, also require Q8_0 experts to remain packed and take Q8 inputs.
bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks = std::nullopt);
// Whether the model is a dense Q4_K SwiGLU model (no target MoE blocks; at least one target FLYX_BLOCK_MLP whose
// gate, up and down weights are Q4_K with Q8 activations, hidden % 256 == 0, inter % 256 == 0, SwiGLU, no body_only,
// per_layer, or LoRA).  resolve_nvfp4_decode auto-enables moe_situ=exact on such files so GPU round SwiGLU and CPU
// Q4_K panel dense MLP agree at 0 ULP (Gate 4).
bool dense_q4k_file(const flyx_model_desc& d, std::optional<bool> packed_blocks = std::nullopt);
// The NVFP4 decode options a load leaves to auto (option values "auto", the default; resolve_nvfp4_decode in
// expert_path_rates.cpp sets them): on an NVFP4 expert file the q8 rounds and the exact SiTU (the q8exact bundle),
// elsewhere the tensor-core rounds and the fast SiTU (the exact one on dense_q4k_file's and bf16_expert_file's).  An
// option given keeps its value; one left to auto follows the bundle only where it still holds (the exact SiTU under q8
// rounds).
struct Nvfp4Decode {
  int rounds;       // moe_nvfp4_rounds (kNvfp4Rounds*)
  bool exact_situ;  // moe_situ=exact
};
// The choice for a file (q8exact bundle or not) from the options given (-1: left to auto; rounds kNvfp4Rounds*).
Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given);

// "0": none; "auto": beside the decode profiles; else that folder.
std::filesystem::path expert_path_folder(const std::string& option);
// The rest of this header is CUDA-free (tests run it on the CPU); the last two need the device (expert_path_rates.cpp).
uint64_t expert_path_key(const std::string& machine);
// Stable machine ID, decoupled from the rates' version so bumping it does not change the ID; 0 on an empty string.
uint64_t expert_path_machine_id_from_string(const std::string& machine);
// `what`'s `n` rates of the machine and shape `id` names, as `measure` reads them (empty: nothing worth keeping): this
// process's first look, which is the folder's file `<what>-v<version>-<key>.txt` and the reading it was due
// (interfaces::kept_rate_readings).  source: "kept" (this process's), "cached" (the file's) or "measured".
std::vector<interfaces::RateReading> machine_rate_readings(const std::string& folder, const char* what,
                                                           const std::string& id, size_t n,
                                                           const std::function<std::vector<double>()>& measure,
                                                           const char** source = nullptr);

// This machine's rates (machine_rate_readings; needs the device).
// expert_k: the K of the model's cold experts' gate|up dots (its MoE blocks' hidden size), the K the CPU probes' dots
// run over where their kernels take it (whole 64-value blocks, at most kColdSplitMaxK); else, and with 0 (no model),
// a K of 4096.  The rates (and their cache's file) are a machine's for that K.
// A positive mxfp4_inter selects the gateless MXFP4 projections of widths expert_k and mxfp4_inter
// for the q8 measurements. Their cache key includes both widths.
PathRates expert_path_rates(const BackendOptions& o, const char** source = nullptr, int expert_k = 0,
                            int mxfp4_inter = 0);
// Cached CPU-only Q4_K 16-row panel rates, the cold experts' kernel (in-memory + disk cache beside expert_paths; ~0 ms
// after first load).
Q4KPanelRates cached_q4k_panel_rates(const BackendOptions& o, const char** source = nullptr);
// The same for the cold experts' kernel over rows held as bfloat16 (cold_bf16_project).
Q4KPanelRates cached_cold_bf16_rates(const BackendOptions& o, const char** source = nullptr);
// The same for the kernel of the dense MLPs the CPU runs (dense_cpu_mlp_layout): the raw rows read in place
// (q4k_rows_cuda_exact, in its own file), or the panels.
Q4KPanelRates cached_dense_cpu_mlp_rates(const BackendOptions& o, const char** source = nullptr);
// Stable machine identity key for plan calibrations (needs the device; 0 if device properties cannot be queried).
uint64_t expert_path_machine_key(const BackendOptions& o);

// o's NVFP4 decode options where left to auto (nvfp4_decode_for over nvfp4_expert_file(d)); the given ones as they
// are.  why: what auto chose, for the verbose report ("" where nothing was left to auto).
void resolve_nvfp4_decode(const flyx_model_desc& d, BackendOptions* o, std::string* why = nullptr);

// Test hook: optional callback invoked inside probe worker threads (stage: 0 = best_pass; worker: 0-based worker
// index).  Pass nullptr to clear.
using ProbeWorkerHook = void (*)(int stage, int worker, void* ctx);
void expert_path_probe_worker_hook_for_test(ProbeWorkerHook hook, void* ctx = nullptr);
// Whether a CUDA runtime error code indicates a sticky/context-fatal failure (not safe to clear or swallow).
bool is_cuda_context_fatal_code(int cuda_error);
// Test hook: inject a CUDA runtime error code into expert_path_rates' link probe (0 = none).
void expert_path_probe_cuda_error_for_test(int cuda_error);
// Test hook: inject a CUDA runtime error code into expert_path_rates' capability query (0 = none).
void expert_path_probe_cap_error_for_test(int cuda_error);
// Test helper: current rates cache key for the given options and expert_k (as expert_path_rates'; 0 if device
// properties cannot be queried).
uint64_t expert_path_rates_key_for_test(const BackendOptions& o, int expert_k = 0, int mxfp4_inter = 0);

// o's path: expert_path=mapped clears expert_hybrid, hybrid sets it (at least 1); auto leaves it as given.  why: what
// the option chose, for the verbose report ("" under auto).
void resolve_expert_path(BackendOptions* o, std::string* why = nullptr);

}  // namespace flyx::cuda
