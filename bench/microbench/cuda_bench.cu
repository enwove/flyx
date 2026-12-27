// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel timings: the numbers behind the tuning tables and the kernels' own choices.
//
//   cuda_bench NAME [ARGS]
//
// `cuda_bench help` lists them: each file here gives its own (bench.cuh), a benchmark's comment saying what it measures
// and what its arguments are.
//
// Weights rotate through enough copies to exceed the L2 cache, as in a real forward pass where every weight is read
// once per round.  Kernels launch as the engine launches them on this GPU, by its tuning table; these say otherwise:
//   FLYX_BENCH_TUNING=NAME     that table (the option tuning=NAME)
//   FLYX_BENCH_PDL=0|1         launches as programmatic dependents
//   FLYX_BENCH_SKINNY_L1=0|1   the 1..16-row bf16 GEMM's shared memory carveout: the driver's, or the least that keeps
//                              its occupancy
//   FLYX_BENCH_MOE_Q8_FAST=0|1 Q8_0 and Q5_0 experts' prompt passes on moe_q8_fast's kernel
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/runtime/module_loading.h"
#include "bench/microbench/bench.cuh"

using namespace flyx::cuda;
using namespace flyx::bench;

namespace flyx::bench {
Scratch g_bench_scratch;
KernelOptions g_bench_opts;

// static, not an unnamed namespace: nvcc refuses a second unnamed namespace at file scope below (one inside
// flyx::bench and one outside make _NV_ANON_NAMESPACE ambiguous).
static void* g_bench_scratch_mem = nullptr;
static ScratchShape g_bench_scratch_shape;  // what g_bench_scratch is laid out for (none before the first reserve)

bool bench_scratch_reserve(int rows, int K, size_t fp4_parts) {
  const ScratchShape asked{rows, K, fp4_parts};
  ScratchShape cover;
  if (!scratch_cover(g_bench_scratch_shape, asked, &cover)) {
    std::fprintf(stderr, "cuda_bench: no scratch for %d rows of K = %d\n", rows, K);
    return false;
  }
  if (scratch_holds(g_bench_scratch_shape, asked)) return true;
  ScratchRoom room;
  room.fp4_parts = cover.fp4_parts;
  const size_t bytes = scratch_bytes(cover.rows, cover.k, true, false, true, true, kPlanesStaged, room);
  void* mem = nullptr;
  if (const cudaError_t e = cudaMalloc(&mem, bytes); e != cudaSuccess) {
    (void)cudaGetLastError();  // an allocation's failure leaves the device usable: clear it for the launches after
    size_t free_bytes = 0, total_bytes = 0;
    (void)cudaMemGetInfo(&free_bytes, &total_bytes);
    std::fprintf(stderr,
                 "cuda_bench: a scratch for %d rows of K = %d takes %.1f MB of device memory, %.1f MB of %.1f MB "
                 "free (%s)\n",
                 cover.rows, cover.k, bytes / 1e6, free_bytes / 1e6, total_bytes / 1e6, cudaGetErrorString(e));
    return false;
  }
  CK(cudaDeviceSynchronize());  // no launch in flight still reads the scratch this one replaces
  if (g_bench_scratch_mem) CK(cudaFree(g_bench_scratch_mem));
  g_bench_scratch = scratch_in(mem, bytes, cover.rows, cover.k, true, false, kPlanesStaged, room);
  g_bench_scratch_mem = mem;
  g_bench_scratch_shape = cover;
  return true;
}

bool has_candidates([[maybe_unused]] const char* name) {
#if FLYX_TUNE_CANDIDATES
  return true;
#else
  std::fprintf(stderr, "cuda_bench %s requires all tuning candidates; reconfigure with -DFLYX_TUNE_CANDIDATES=ON\n",
               name);
  return false;
#endif
}
}  // namespace flyx::bench

namespace {

// Inkling-2-Mini's and Qwen4-35B-A3B's layers.
std::vector<Benchmark> layer_benchmarks() {
  return {
      {"inkling", "[--ops a,b] [--rows r,r] [--reps N] [--ctx N] [--list]", "Inkling-2-Mini's prompt-pass ops",
       kOwnMemory, bench_inkling},
      {"relflash", "[ROWS [CTX [probe]]]", "its relative-position attention in a prompt pass", kScratch,
       [](int c, char** v) { return bench_relflash(c, v), 0; }},
      {"relround", "[CTX [FLUSH_MB [REPS [FORMS [KIND [KV [SEQS]]]]]]]", "its relative-position attention in a round",
       kScratch, [](int c, char** v) { return bench_relround(c, v), 0; }},
      {"sublayer", "[ROWS[,ROWS ...] [FLUSH_MB [REPS [WARM [SC_CLUSTER]]]]]", "its fused sublayer boundary in a round",
       kScratch, [](int c, char** v) { return bench_sublayer(c, v), 0; }},
      {"loopctl", "[ROWS[,ROWS ...] [FLUSH_MB [REPS [f32]]]]", "its loop gate controllers and router in a round",
       kScratch, [](int c, char** v) { return bench_loopctl(c, v), 0; }},
      {"qwen4", "[--ops a,b] [--rows r,r] [--reps N] [--list]", "Qwen4-35B-A3B's prefill projections, HC and router",
       kOwnMemory, bench_qwen4},
  };
}
std::vector<Benchmark> tune_benchmarks() {
  return {
      {"tune", "[FAMILIES] [--nvfp4] [FILE...] [[bf16:|nvfp4:]NxK...]", "this GPU's tuning table (TOML)",
       kScratch | kCandidates, [](int c, char** v) { return tune(c - 2, v + 2); }},
  };
}

// The benchmarks that run without the GPU, before the driver is up.
const Benchmark kHostBenchmarks[] = {
    {"cold_dot", "COLUMNS PROJECTION_ROWS THREADS ACTIVATION_ROWS", "the CPU's dot products of streamed experts",
     kOwnMemory, [](int c, char** v) { return cold_dot_bench(c - 2, v + 2); }},
    {"tune strata_placement", "MEASUREMENTS", "a table's strata_placement entry from recorded decode timings",
     kOwnMemory, [](int c, char** v) { return tune(c - 2, v + 2); }},
};

// The others, in the order `cuda_bench help` lists them.
std::vector<Benchmark> benchmarks() {
  std::vector<Benchmark> all;
  for (const std::vector<Benchmark>& of : {gemm_benchmarks(), block_benchmarks(), moe_benchmarks(),
                                           attention_benchmarks(), layer_benchmarks(), head_benchmarks(),
                                           hardware_benchmarks(), tune_benchmarks()})
    all.insert(all.end(), of.begin(), of.end());
  return all;
}

int usage() {
  std::printf("usage: cuda_bench NAME [ARGS]\n");
  for (const Benchmark& b : benchmarks()) std::printf("  %s %s\n      %s\n", b.name, b.args, b.what);
  for (const Benchmark& b : kHostBenchmarks) std::printf("  %s %s\n      %s\n", b.name, b.args, b.what);
  return 2;
}

// The launches' options as the engine's on this GPU, or as the FLYX_BENCH_* variables say.  false: no such table.
bool set_options() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  // The table the engine takes for this device (backend.cpp, option tuning=table), or the one named.
  int arch_cc = 0;
  g_bench_opts.tuning = gemm_tuning_auto(prop.name, prop.major * 10 + prop.minor, compiled_arch(), &arch_cc);
  if (const char* e = std::getenv("FLYX_BENCH_TUNING"); e && *e) {
    g_bench_opts.tuning = gemm_tuning_named(e);
    arch_cc = 0;
    if (g_bench_opts.tuning < 0) {
      std::fprintf(stderr, "FLYX_BENCH_TUNING: no tuning table named \"%s\" (%s)\n", e, gemm_tuning_names().c_str());
      return false;
    }
  }
  g_bench_opts.tuning_arch = arch_cc;
  g_bench_opts.pdl = gemm_tuning_pdl(g_bench_opts.tuning);
  if (const char* e = std::getenv("FLYX_BENCH_PDL")) g_bench_opts.pdl = std::string(e) == "1";
  if (const char* e = std::getenv("FLYX_BENCH_MOE_Q8_FAST")) g_bench_opts.moe_q8_fast = std::string(e) == "1";
  if (const char* e = std::getenv("FLYX_BENCH_SKINNY_L1")) g_bench_opts.skinny_l1 = std::string(e) == "1" ? 1 : 0;
  const int own = own_table(g_bench_opts);
  gemm_tuning_loop_gate(own, &g_bench_opts.loop_gate_two, &g_bench_opts.loop_gate_four);
  gemm_tuning_attn_far(own, &g_bench_opts.attn_round_far, &g_bench_opts.attn_far_pairs);
  // A wide round's relative attention deals its blocks as the engine does here: by the GPU's own table's least
  // blocks, or the named table's (a GPU that runs a table as its architecture's: the rule of a round of 16 rows).
  g_bench_opts.rel_wide_least = gemm_tuning_rel_round_wide_least(own);
  // A round's Hyper-Connection projections launch as the engine's here: by the GPU's own table's counts.
  g_bench_opts.hc_down_slices = gemm_tuning_hc_down_slices(own);
  g_bench_opts.hc_up_rows4 = gemm_tuning_hc_up_rows4(own);
  // A round's routed gate|up on NVFP4 planes in 8 bits as the engine's: the GPU's own table's units a lane.
  g_bench_opts.moe_gu_units2 = gemm_tuning_moe_gu_units2(own);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  configure_module_loading();  // the driver's loader threads, before the first CUDA call (module_loading.h)
  const std::string name = argc > 1 ? argv[1] : "gemm";
  if (name == "help") {  // the list asked for: status 0 (a name it does not know: the usage and 2)
    usage();
    return 0;
  }
  for (const Benchmark& b : kHostBenchmarks)
    if (name == b.name || (argc > 2 && name + " " + argv[2] == b.name)) return b.run(argc, argv);
  for (const Benchmark& b : benchmarks()) {
    if (name != b.name) continue;
    if ((b.needs & kCandidates) && !has_candidates(b.name)) return 2;
    if (!set_options()) return 2;
    if ((b.needs & kScratch) && !bench_scratch_reserve(kBenchScratchDefault.rows, kBenchScratchDefault.k)) return 2;
    return b.run(argc, argv);
  }
  return usage();
}
