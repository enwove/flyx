// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel timings for the shapes of Qwen3.5-4B (the numbers behind the tuning tables).
//
//   cuda_bench gemm        weight bandwidth of each GEMM path by row count
//   cuda_bench inkling     Inkling-2-Mini NVFP4's prompt-pass ops over 1..32768 rows (inkling_prefill.cu)
//   cuda_bench qwen4       Qwen4-35B-A3B NVFP4's Q8_0 prefill projections, HC decode kernels, 256-expert router
//                          (qwen4_bench.cu)
//   cuda_bench skinny      every compiled skinny configuration, per shape and row count
//   cuda_bench fp4         the same for NVFP4 weights
//   cuda_bench tune [FAMILIES] [FILE...]  measure every family, print this GPU's tuning table (TOML; tune.cu)
//   cuda_bench gdn [27b]   a GDN layer between its projections: four kernels or one (the 4B's, or the 27B's)
//   cuda_bench decode      the NVFP4 decode GEMMs in graphs, against a read of their bytes
//   cuda_bench tc [NxK ...] [ROWS ...]  the prefill GEMM's configurations by shape and rows (the 4B's shapes at
//                          32..2048 rows unless given)
//   cuda_bench tcg [ROWS...]  the same on Gemma 4's dense shapes at a short prompt's rows (24..256 by default), us
//   cuda_bench attn        decode attention by context length, against a read of the K/V
//   cuda_bench flash       prefill attention of one long prompt in 1024-row passes, per pass and in all
//   cuda_bench flash_pack  the same passes on k_flash_prefill, a query head a block against two of a KV head (GQA
//                          packing): ms each way and whether they gave the same bits
//   cuda_bench relflash [ROWS [CTX [probe]]]  Inkling-2-Mini's relative-position attention in a prompt pass: a
//                          sliding-window visit, a global one and its far key tiles, per block shape (relflash.cu)
//   cuda_bench relround [CTX [FLUSH_MB [REPS [FORMS [KIND [KV [SEQS]]]]]]]  Inkling-2-Mini's relative-position
//                          attention core in a round: the prep, the attention and the pair, us a visit by rows, the
//                          attention's kernel in other forms, a round of several sequences (relround.cu)
//   cuda_bench sublayer [ROWS[,ROWS ...] [FLUSH_MB [REPS [WARM [SC_CLUSTER]]]]]  Inkling-2-Mini's fused sublayer
//                          boundary in a graph of a round's visits: us a visit by norm mode and rows, for one sequence,
//                          for several in one launch and in a launch each, and with the projections that read its rows
//                          (sublayer.cu)
//   cuda_bench loopctl [ROWS[,ROWS ...] [FLUSH_MB [REPS [f32]]]]  Inkling-2-Mini's loop gate controllers (three and
//                          one, a gate block's outputs 1, 2, 4 and the options') and its router in a graph of a
//                          round's visits: us a visit by rows (loopctl.cu)
//   cuda_bench seqs [SEQS [ROWS [CTX [REPS [KV [MODEL]]]]]]  a round of several sequences on a GDN layer and an
//                          attention block: a launch a sequence against one launch for all of them, the kernels
//                          and us a layer and whether both left the same bytes (round_seqs.cu)
//   cuda_bench strata a round's strata attention over a long context, ms a layer
//   cuda_bench place KMAX [unlisted:]NxK...  the 1..16-row GEMMs at 8 placements of a scratch for 16 rows of
//                          KMAX values, in graphs: bf16 in the table's configuration (unlisted: as a shape no table
//                          lists) with the driver's carveout and with skinny_l1, the table's marked
//   cuda_bench pick        the drafts' two-stage head (1-bit rough GEMM, draft_pick) against the NVFP4 head
//   cuda_bench sample [V]  choose_rows (greedy and sampled: top_k/top_p/temp) by row count, stream and CUDA graph
//   cuda_bench host_read the GPU reading pinned host memory in place, mapped and write-combined
//   cuda_bench w4a4        NVFP4 prefill GEMMs: bf16 activations against NVFP4 ones (W4A4, sm_120a)
//   cuda_bench w4a4glu     its gate|up GEMM with the activation in the epilogue, by rows and tile configuration
//   cuda_bench mlp a round's MLP as four kernels and as one persistent kernel
//   cuda_bench blocks [T [configs]]  the GEMMs on packed GGML block weights, per type (or type T), on the layers
//                          of Qwen3.8-27B and Qwen3.5-4B; with `configs`, every compiled configuration
//   cuda_bench q8runs [T [table]]  the prefill GEMM in 8 bits on those layers: every configuration, K in 1..16 runs
//                          in turn and side by side, at 32, 64, 128 and 512 rows (the numbers behind blocks_q8_runs);
//                          with `table`, each configuration with the table's runs only (behind blocks_q8)
//   cuda_bench passtiles T NxK...  a prompt pass of a Q8_0, Q5_0, Q4_0 or IQ4_NL layer on gemm_q8_0_pass's tiles
//                          against the blocks_q8 rules' configuration, 24..8192 rows (behind q8_0_pass, q5_0_pass,
//                          q4_0_pass and iq4_nl_pass)
//   cuda_bench passbands T NxK...  the orders of gemm_q8_0_pass's tiles on such a layer, 1024..8192 rows: the column
//                          tiles fastest, bands of 8 to 64 tiles of rows, and the order the launcher takes
//   cuda_bench decode_once [TYPE[,TYPE...]|all] [NxK|LAYER ...] [--rows R1,R2,...] [--samples S] [--reps R]
//                          blocks_q8 vs gemm_blocks_decode_once across prefill row counts (17..2048 by default) on
//                          any GGML block type and shape: bit-equivalence / max diff, workspace bytes, and crossover
//   cuda_bench rounds [T]  rounds of 1, 2, 4 and 8 rows in 8 bits on dp4a on those layers: every compiled
//                          configuration (columns a warp, groups ahead; the numbers behind blocks_round)
//   cuda_bench moe [TYPE[,TYPE...]|all|all_blocks] [gu|down|both] [inkling|qwen4|E:top:H:I] [ROWS,...]
//                          fused gate|up and weighted down projections on Inkling-2-Mini, Qwen4-35B-A3B, or custom
//                          E:top:H:I, per dp4a variant and rows (1..16, and wide rounds 17..48), with bit-identity
//                          checksums across every dp4a variant (defaults: all kMoeDp4aTypes, both ops, inkling)
//   cuda_bench moe_pass MODE [E [N ...]]  gpt-oss's expert GEMMs in a prefill pass (MXFP4 experts, MODE mxfp8, bf16
//                          or q8 inputs) on every tile of the pass kernels, N rows an expert (behind
//                          moe_mxfp4_mxfp8_pass_rows, moe_mxfp4_bf16_pass_plan and moe_mxfp4_q8_pass_rows)
//   cuda_bench route E K TOP softmax|sigmoid [ROWS ...]  a prefill pass's router and its routing: moe_route_pass,
//                          its fusion=0 launches and the bf16 GEMM with moe_route (behind moe_route_pass's shapes)
//   cuda_bench moe_prefill [gptoss|q8_0|mxfp4|bf16] [ROWS...]  experts in prefill passes of many rows, each model's
//                          activation fused: Gemma 4 26B-A4B's (Q4_K/Q5_1, Q8_0, MXFP4, BF16), gpt-oss-20b's
//                          (MXFP4); MXFP4 on the gpt-oss pass kernels (moe_mxfp4_q8_pass)
//   cuda_bench round T LAYER ROWS [KERNEL [CFG]]  one round on one layer, 43 launches (for a profiler); 17 to 48
//                          rows: a wide round's, 16 rows a launch and the rows a launch takes (option round_wide)
//   cuda_bench pass T LAYER ROWS  one prefill pass's GEMM (inputs in 8 bits) on one layer (for a profiler)
//   cuda_bench stack ROWS K T:N [T:N ...]  a stack of projections of one input, one launch per run of a block type,
//                          against each run alone
//   cuda_bench group T K N:IN[,N:IN ...] [ROWS[,ROWS ...]]  a group's runs of block type T (run i: N columns on input
//                          IN) in one launch (gemm_blocks_round_group): as the rules run it, in every dp4a
//                          configuration and on the split kernels, against a launch a run and, with FLYX_BENCH_BUS,
//                          the bytes' bus time; 17 to 48 rows: a wide round's, a launch a run and 16 rows against the
//                          rows a launch takes (option round_wide), a run and the group
//   cuda_bench mma        peak rate of each tensor-core instruction the GEMMs could use (ours: f16 -> f32;
//                          llama.cpp's batches on GGML blocks: s8 -> s32), and the host's clock against the GPU's
//   cuda_bench stream      reading memory: GB/s against the bytes an SM has on their way (in registers, in a
//                          cp.async ring), all SMs reading or 60% of them
//   cuda_bench graphs [K]  what an instantiated graph takes of the device's memory, by the nodes it holds (graphs.cu)
//   cuda_bench expert_cache  the decode expert cache: a layer's plan in a graph of 28 layers, and its copies' rate
//                          by their count and blocks against the copy engine's (expert_cache.cu)
//   cuda_bench paging KIND STEP [PIECE [FILL_TO]]  where the driver stops keeping allocations of a size on the GPU
//                          (Windows pages them to host memory), one cudaMalloc or VMM pieces a step (paging.cu)
//   cuda_bench granules [RANGE]  mapping, making accessible and unmapping RANGE MiB of device memory, by the size of
//                          the handles it is mapped from (paging.cu)
//   cuda_bench mt [ROWS [N K]]  bf16 GEMMs of 17..64 rows on MiniCPM5-1B's layers and head, or on the shape given
//                          (a head's: its vocabulary by its hidden size): the prefill kernel, the 1..16-row kernel a
//                          tile of 16 rows at a time (a wide round's head 16 rows at a time), a round's GEMM by this
//                          GPU's table (its head's rows at once), and every k_gemm_skinny_mt configuration (bf16_mt),
//                          us and GB/s of weights
//   cuda_bench planes N K ROWS K_MAX [PAGES [KIB,...]]  the 1..16-row bf16 GEMM (this GPU's table's configuration)
//                          on the planes a producer leaves it from the start of each of PAGES 2 MiB pages (8),
//                          plane_gap(K) apart (a session's round set: lay_out) and each spacing listed apart (KiB),
//                          against planes 16 rows of K_MAX values apart from random 256-byte offsets of the pages
//   cuda_bench planes4 N K ROWS K_MAX [PAGES [KIB,...]]  the same for the NVFP4 GEMM, which reads the high plane
//                          alone: that plane where an NVFP4 stack's round set has it (lay_out: the GPU's table's
//                          nvfp4_planes_kib into a page) and at each offset listed from each page's start
//
// Weights rotate through enough copies to exceed the L2 cache, as in a real
// forward pass where every weight is read once per round.  Kernels launch as
// the engine launches them: as programmatic dependents where the GPU's table
// says so (FLYX_BENCH_PDL=0|1 otherwise), the 1..16-row bf16 GEMM with the
// carveout its rule in the table gives it, in an explicit configuration the
// table's default (FLYX_BENCH_SKINNY_L1=0|1: every one the driver's / the least
// that keeps its occupancy); the configurations are the GPU's table's, or
// FLYX_BENCH_TUNING's (a table's name: the option tuning=NAME).  Q8_0 and Q5_0
// experts' prompt passes take moe_q8_fast's kernel (FLYX_BENCH_MOE_Q8_FAST=0: not).
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/runtime/module_loading.h"
#include "bench/microbench/bench.cuh"
#include "bench/microbench/mlp_persistent.h"

using namespace flyx::cuda;
using namespace flyx::bench;

int bench_inkling(int argc, char** argv, const KernelOptions& base);  // inkling_prefill.cu
int bench_qwen4(int argc, char** argv, const KernelOptions& base);    // qwen4_bench.cu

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
}  // namespace flyx::bench

namespace {

const Shape kShapes[] = {{"attn qkv", 10240, 2560}, {"gdn in", 12352, 2560},    {"mlp gate|up", 18432, 2560},
                         {"mlp down", 2560, 9216},  {"attn/gdn out", 2560, 4096}, {"lm_head", 248320, 2560}};

// Random 32-bit words (codes of a low-bit copy).
__global__ void k_fill_words(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    uint32_t h = uint32_t(i) * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    p[i] = h;
  }
}

// Copies of a weight matrix, more than L2 holds together, so a GEMM reads its
// weights from DRAM: zeros, or random values.
struct Weights {
  std::vector<bf16*> copies;
  size_t i = 0;
  Weights(const Shape& s, bool random = false) {
    const size_t bytes = size_t(s.N) * s.K * 2;
    const size_t n = std::max<size_t>(1, (512ull << 20) / bytes + 1);  // > 512 MB in total
    for (size_t k = 0; k < n; ++k) {
      bf16* w;
      CK(cudaMalloc(&w, bytes));
      if (random) k_fill_bf16<<<1024, 256>>>(w, bytes / 2, 101u + uint32_t(k), -0.05f, 0.1f);
      else CK(cudaMemset(w, 0, bytes));
      copies.push_back(w);
    }
  }
  ~Weights() {
    for (auto* w : copies) cudaFree(w);
  }
  bf16* next() { return copies[i++ % copies.size()]; }
};

constexpr int kMaxBenchRows = 16;

void bench_gemm() {
  header();
  std::printf("%-14s %6s %5s      | %-20s %-20s %-20s\n", "shape", "N", "K", "rows path GB/s (us)", "skinny GB/s (us)",
              "mma GB/s (us)");
  for (const auto& s : kShapes) {
    Weights W(s);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(2048) * s.K * 4));
    CK(cudaMemset(x, 0, size_t(2048) * s.K * 4));
    CK(cudaMalloc(&y, size_t(2048) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : {1, 2, 4, 8, 16, 64, 256, 512, 1024, 2048}) {
      auto fmt = [&](double ms) {
        char buf[64];
        if (rows > 16)  // compute bound: report TFLOPS
          std::snprintf(buf, sizeof(buf), "%6.1f (%8.1f)", 2.0 * rows * s.N * s.K / (ms / 1e3) / 1e12, ms * 1e3);
        else
          std::snprintf(buf, sizeof(buf), "%6.0f (%8.1f)", gb / (ms / 1e3), ms * 1e3);
        return std::string(buf);
      };
      std::string a = "-", b = "-", c = "-";
      if (rows <= 16) {
        a = fmt(time_ms([&] { gemm_rows(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, 0); }, 20));
        b = fmt(time_ms([&] { gemm_skinny(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
      }
      if (rows >= 16) c = fmt(time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 10));
      std::printf("%-14s %6d %5d r%-3d | %-20s %-20s %-20s\n", s.name, s.N, s.K, rows, a.c_str(), b.c_str(), c.c_str());
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

void bench_skinny() {
  header();
  std::printf("GB/s of weights streamed, per skinny configuration\n%-14s %-5s", "shape", "rows");
  for (int c = 0; c < kSkinnyConfigs; ++c) std::printf("  cfg%-3d", c);
  std::printf("\n");
  for (const auto& s : kShapes) {
    Weights W(s);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(16) * s.K * 4));
    CK(cudaMemset(x, 0, size_t(16) * s.K * 4));
    CK(cudaMalloc(&y, size_t(16) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : {1, 4, 8, 16}) {
      std::printf("%-14s r%-4d", s.name, rows);
      for (int c = 0; c < kSkinnyConfigs; ++c) {
        double ms = time_ms([&] { gemm_skinny_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20);
        std::printf("  %6.0f", gb / (ms / 1e3));
      }
      std::printf("\n");
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

// Inkling-2-Mini's MoE layers: a bank of 128 experts, 8 a token (make_moe_routes).
constexpr int kMoeExperts = 128, kMoeTopK = 8;

uint64_t fnv1a_bytes(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t next = s.find(',', pos);
    const std::string tok = s.substr(pos, next == std::string::npos ? s.size() - pos : next - pos);
    if (!tok.empty()) out.push_back(tok);
    if (next == std::string::npos) break;
    pos = next + 1;
  }
  return out;
}

std::vector<int> parse_rows_csv(const std::string& s, int lo, int hi, const char* cmd) {
  std::vector<int> rows;
  for (const std::string& tok : split_csv(s)) {
    char* end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) {
      std::fprintf(stderr, "%s: invalid row count \"%s\" (expected %d..%d)\n", cmd, tok.c_str(), lo, hi);
      std::exit(2);
    }
    rows.push_back(int(v));
  }
  if (rows.empty()) {
    std::fprintf(stderr, "%s: empty row list\n", cmd);
    std::exit(2);
  }
  return rows;
}

const char* moe_dtype_name(int dtype) {
  if (dtype == FLYX_DT_GGML_NVFP4) return "NVFP4";
  if (dtype == FLYX_DT_GGML_Q2_0) return "Q2_0";
  const char* name = block_type_name(dtype);
  return name ? name : "unknown";
}

int parse_moe_dtype(const std::string& name) {
  if (name == "NVFP4") return FLYX_DT_GGML_NVFP4;
  if (name == "Q2_0") return FLYX_DT_GGML_Q2_0;
  for (const BlockType& b : kBlockTypes)
    if (name == b.name) return b.dtype;
  return -1;
}

struct MoeShape {
  const char* label;
  int E, top, H, I;
};

int bench_moe_projection(int dtype, bool down, const MoeShape& shape, const std::vector<int>& rows_list) {
  const int E = shape.E, top = shape.top, H = shape.H, I = shape.I;
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  const int max_pairs = max_rows * top;
  const bool nvfp4 = dtype == FLYX_DT_GGML_NVFP4;
  const int N = down ? H : 2 * I;
  const int blk_vals = nvfp4 ? 64 : blocks_layout(dtype).values;
  const int align_k = (!nvfp4 && (dtype == FLYX_DT_GGML_Q4_1 || dtype == FLYX_DT_GGML_Q5_1)) ? 128 : blk_vals;
  const int raw_k = down ? I : H;
  const int K = ((raw_k + align_k - 1) / align_k) * align_k;
  const size_t input_elems = size_t(down ? max_pairs : max_rows) * size_t(K);
  const char* fmt_name = moe_dtype_name(dtype);
  MoeBenchBuffers mem;
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  W.rs = rs;
  size_t expert_bytes = sizeof(float);  // include the per-expert scale
  std::vector<BlockMat> packed;
  if (nvfp4) {
    const size_t values = size_t(E) * N * K;
    uint8_t* q = mem.alloc<uint8_t>(values / 2);
    uint8_t* s = mem.alloc<uint8_t>(values / 16);
    k_fill<<<1024, 256>>>(q, values / 2, 101u, 0, 0);
    k_fill<<<1024, 256>>>(s, values / 16, 103u, 16, 32);
    W.q = q;
    W.s = s;
    expert_bytes += size_t(N) * (K / 2 + K / 16);
  } else {
    packed = block_copies(dtype, E * N, K);
    W.blk = packed.front();
    W.blk.q8 = true;
    const BlockLayout l = blocks_layout(dtype);
    expert_bytes += size_t(N) * (K / l.values) * (l.stride + sizeof(uint16_t) * l.scales);
  }

  MoeScratch sc{};
  sc.chunk_rows = max_rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.pairs = mem.alloc<int>(max_pairs);
  sc.tasks = mem.alloc<MoeTask>(size_t(kMoeTaskClasses) * (size_t(max_pairs) + size_t(E)));
  sc.n_tasks = mem.alloc<int>(kMoeTaskClasses);
  sc.stage_elems = input_elems;
  sc.q8_a = mem.alloc<int8_t>(input_elems);
  sc.q8_d = mem.alloc<float>(input_elems / 32);
  sc.q8_s = mem.alloc<float>(input_elems / 16);
  sc.down_buf = mem.alloc<float>(size_t(max_pairs) * size_t(std::max(H, 2 * I)));
  float* x = mem.alloc<float>(input_elems);
  k_fill_f<<<64, 256>>>(x, input_elems, 31u, -1.f, 2.f);
  bf16* act = mem.alloc<bf16>(std::max(size_t(max_pairs) * size_t(I), nvfp4 ? input_elems : size_t(0)));
  if (nvfp4) {
    k_fill_bf16<<<64, 256>>>(act, input_elems, 31u, -1.f, 2.f);
    sc.bf16_a = act;
  }
  float* y = mem.alloc<float>(size_t(max_rows) * size_t(H));
  float* act_f32 = nvfp4 ? mem.alloc<float>(size_t(max_pairs) * size_t(std::max(I, K))) : nullptr;  // NVFP4's float32 rows
  if (act_f32) k_fill_f<<<64, 256>>>(act_f32, size_t(max_pairs) * size_t(std::max(I, K)), 37u, -1.f, 2.f);
  // gate|up's float32 rows: the fused activations [pairs][I], or a wide round's gate|up [pairs][2 I] and, apart, its
  // activations
  float* gu_out = mem.alloc<float>(size_t(max_pairs) * 2 * size_t(I));
  float* situ_out = mem.alloc<float>(size_t(max_pairs) * size_t(I));
  int* indices = mem.alloc<int>(size_t(kMoeRouteSets) * size_t(max_pairs));
  float* ew = mem.alloc<float>(max_pairs);
  k_fill_f<<<1, 256>>>(ew, max_pairs, 23u, 0.1f, 0.05f);
  CK(cudaDeviceSynchronize());

  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions options = g_bench_opts;
  const Launch launch{st, nullptr, &options};

  auto verify_f32 = [&](const float* dev, size_t n, uint64_t* hash_out) {
    std::vector<float> host(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
    bool finite = true;
    for (float v : host)
      if (!std::isfinite(v)) {
        finite = false;
        break;
      }
    *hash_out = fnv1a_bytes(host.data(), n * sizeof(float));
    return finite;
  };
  auto verify_bf16 = [&](const bf16* dev, size_t n, uint64_t* hash_out) {
    std::vector<uint16_t> host(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(host.data(), dev, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool finite = true;
    for (uint16_t b : host)
      if ((b & 0x7F80u) == 0x7F80u) {
        finite = false;
        break;
      }
    *hash_out = fnv1a_bytes(host.data(), n * sizeof(uint16_t));
    return finite;
  };

  int mismatches = 0;
  for (int rows : rows_list) {
    const int distinct = make_moe_routes(indices, rows, E, top);
    const size_t bytes = size_t(distinct) * expert_bytes;
    // A wide round's rows (past 16; Launch::round_rows: the rounds' kernels), every call staging its rows: gate|up
    // and its activations apart, as the generic layer runs them (situ_rows).
    auto run_wide = [&](int rounds_kind, const char* label) {
      if (nvfp4) options.moe_nvfp4_rounds = rounds_kind;
      options.moe_dp4a = -1;
      Launch on = launch;
      on.round_rows = true;
      const float* in = nvfp4 ? act_f32 : x;
      auto call = [&](const int* eidx) {
        if (down) {
          moe_down(in, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc, on);
        } else {
          moe_gate_up(in, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, false, gu_out, 2 * I, &sc,
                      on);
          situ_rows(gu_out, 2 * I, I, 6.f, 8.f, situ_out, I, rows * top, st, moe_situ_exact(on, rows, W));
        }
      };
      if (down) {
        CK(cudaMemsetAsync(y, 0xFF, size_t(rows) * size_t(H) * sizeof(float), st));
      } else {
        CK(cudaMemsetAsync(gu_out, 0xFF, size_t(rows) * size_t(top) * 2 * size_t(I) * sizeof(float), st));
        CK(cudaMemsetAsync(situ_out, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(float), st));
      }
      try {
        call(indices);  // (a launcher that does not take these rows says so here, outside a capture)
      } catch (const std::exception& e) {
        std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s  not run: %s\n", down ? "down" : "gate|up", fmt_name, N, K,
                    rows, distinct, bytes / 1e6, label, e.what());
        return;
      }
      uint64_t hash = 0;
      const bool finite = down ? verify_f32(y, size_t(rows) * size_t(H), &hash)
                               : verify_f32(situ_out, size_t(rows) * size_t(top) * size_t(I), &hash);
      if (!finite) ++mismatches;
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < kMoeRouteSets; ++i) call(indices + size_t(i) * size_t(rows) * size_t(top));
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));
      const double ms = time_ms([&] { CK(cudaGraphLaunch(exec, 0)); }, 5) / kMoeRouteSets;
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(graph));
      std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s %10.2f %9.1f  %016llx  %s\n", down ? "down" : "gate|up",
                  fmt_name, N, K, rows, distinct, bytes / 1e6, label, ms * 1e3, bytes / (ms * 1e6),
                  static_cast<unsigned long long>(hash), finite ? "ok" : "NAN/INF");
    };
    if (rows > 16) {
      const int kind = nvfp4 ? kNvfp4RoundsQ8 : kNvfp4RoundsMma;  // (GGML block experts: the option does not matter)
      run_wide(kind, "wide");
      if (nvfp4) run_wide(kNvfp4RoundsMma, "mma");
      std::fflush(stdout);
      continue;
    }
    std::optional<uint64_t> ref_hash;
    auto run_case = [&](int rounds_kind, int dp4a_cfg, const char* label, bool check_ref) {
      if (nvfp4) options.moe_nvfp4_rounds = rounds_kind;
      options.moe_dp4a = dp4a_cfg;
      const bool q8 = nvfp4 && rounds_kind == kNvfp4RoundsQ8;
      // q8 gate|up reads rows the norm staged (as rounds do); its down stages the activation itself.
      if (!down) {
        if (q8) moe_stage_q8(act_f32, K, K, rows, sc, false, st);
        else if (!nvfp4) moe_stage_q8(x, K, K, rows, sc, moe_q8_mins(W), st);
      }
      auto invoke_one = [&](const int* eidx) {
        if (nvfp4 && down)
          moe_down(rounds_kind == kNvfp4RoundsMma ? x : act_f32, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc,
                   launch, rounds_kind == kNvfp4RoundsMma ? act : nullptr);
        else if (nvfp4)
          moe_gate_up(act_f32, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, gu_out, I, &sc,
                      launch, q8, nullptr);
        else if (down)
          moe_down(x, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc, launch, nullptr);
        else
          moe_gate_up(x, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, nullptr, I, &sc, launch,
                      true, act);
      };
      if (down)
        CK(cudaMemsetAsync(y, 0xFF, size_t(rows) * size_t(H) * sizeof(float), st));
      else if (nvfp4)
        CK(cudaMemsetAsync(gu_out, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(float), st));
      else
        CK(cudaMemsetAsync(act, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(bf16), st));
      invoke_one(indices);
      uint64_t hash = 0;
      const bool finite = down ? verify_f32(y, size_t(rows) * size_t(H), &hash)
                               : (nvfp4 ? verify_f32(gu_out, size_t(rows) * size_t(top) * size_t(I), &hash)
                                        : verify_bf16(act, size_t(rows) * size_t(top) * size_t(I), &hash));
      const char* status = "ok";
      if (!finite) {
        status = "NAN/INF";
        ++mismatches;
      } else if (check_ref) {
        if (!ref_hash) {
          ref_hash = hash;
        } else if (hash != *ref_hash) {
          status = "DIFF!";
          ++mismatches;
        }
      }
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < kMoeRouteSets; ++i) invoke_one(indices + size_t(i) * size_t(rows) * size_t(top));
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));
      const double ms = time_ms([&] { CK(cudaGraphLaunch(exec, 0)); }, 5) / kMoeRouteSets;
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(graph));
      std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s %10.2f %9.1f  %016llx  %s\n", down ? "down" : "gate|up",
                  fmt_name, N, K, rows, distinct, bytes / 1e6, label, ms * 1e3, bytes / (ms * 1e6),
                  static_cast<unsigned long long>(hash), status);
    };
    if (nvfp4) {
      run_case(kNvfp4RoundsMma, -1, "mma", false);
      run_case(kNvfp4RoundsVec, -1, "vec", false);
      for (int c = -1; c < kMoeDp4aConfigCount; ++c) {
        if (c >= 0 && !moe_dp4a_compiled(dtype, c, !down, rows, down)) continue;
        const std::string name = c < 0 ? "q8" : (std::string("q8:") + moe_dp4a_name(c));
        run_case(kNvfp4RoundsQ8, c, name.c_str(), true);
      }
    } else {
      for (int c = -1; c < kMoeDp4aConfigCount; ++c) {
        if (c >= 0 && !moe_dp4a_compiled(dtype, c, !down, rows, down)) continue;
        run_case(kNvfp4RoundsMma, c, moe_dp4a_name(c), true);
      }
    }
    std::fflush(stdout);
  }
  CK(cudaStreamDestroy(st));
  free_copies(packed);
  return mismatches;
}

void bench_moe(int argc, char** argv) {
  auto usage = [] {
    std::fprintf(stderr,
                 "usage: cuda_bench moe [TYPE[,TYPE...]|all|all_blocks] [gu|down|both] "
                 "[inkling|qwen4|E:top:H:I] [ROWS,...]\n");
  };
  if (argc > 2 && (std::string(argv[2]) == "-h" || std::string(argv[2]) == "--help")) {
    usage();
    std::exit(0);
  }
  const std::string type_arg = argc > 2 ? argv[2] : "all";
  const std::string which = argc > 3 ? argv[3] : "both";
  const std::string shape_arg = argc > 4 ? argv[4] : "inkling";
  if (which != "gu" && which != "down" && which != "both") {
    usage();
    std::exit(2);
  }
  std::vector<int> dtypes;
  if (type_arg == "all" || type_arg == "dp4a") {
    for (int dt : kMoeDp4aTypes)
      if (dt != FLYX_DT_GGML_NVFP4) dtypes.push_back(dt);
    dtypes.push_back(FLYX_DT_GGML_NVFP4);
  } else if (type_arg == "all_blocks") {
    for (const BlockType& b : kBlockTypes) dtypes.push_back(b.dtype);
    dtypes.push_back(FLYX_DT_GGML_Q2_0);
    dtypes.push_back(FLYX_DT_GGML_NVFP4);
  } else {
    for (const std::string& tok : split_csv(type_arg)) {
      const int dt = parse_moe_dtype(tok);
      if (dt < 0) {
        std::fprintf(stderr, "moe: unknown block type \"%s\"\n", tok.c_str());
        std::exit(2);
      }
      dtypes.push_back(dt);
    }
    if (dtypes.empty()) {
      usage();
      std::exit(2);
    }
  }
  MoeShape shape{"Inkling-2-Mini", kMoeExperts, kMoeTopK, 2304, 1152};
  if (shape_arg == "inkling") {
    // default
  } else if (shape_arg == "qwen4") {
    shape = {"Qwen4-35B-A3B", 256, 8, 2048, 512};
  } else {
    int E = 0, top = 0, H = 0, I = 0;
    if (std::sscanf(shape_arg.c_str(), "%d:%d:%d:%d", &E, &top, &H, &I) != 4 || E < 1 || E > kMoeRouteMaxExperts ||
        top < 1 || top > E || top > kMoeRouteMaxTopK || H < 64 || I < 32 || H % 32 != 0 || I % 32 != 0) {
      std::fprintf(stderr, "moe: invalid shape \"%s\" (expected inkling, qwen4, or E:top:H:I with H,I%%32==0)\n",
                   shape_arg.c_str());
      std::exit(2);
    }
    shape = {"custom", E, top, H, I};
  }
  const std::vector<int> rows_list =
      argc > 5 ? parse_rows_csv(argv[5], 1, kWideBenchRows, "moe") : std::vector<int>{1, 2, 4, 6, 8, 16, 24, 32, 40, 48};

  header();
  int driver;
  CK(cudaDriverGetVersion(&driver));
  std::printf("%s, E=%d top=%d H=%d I=%d, CUDA driver API %d\n"
              "32 calls per graph, rotating expert sets, 3 warmup replays and 5 timed replays. "
              "Effective GB/s uses the distinct packed expert bytes per call.\n"
              "Gate|up reads pre-staged Q8 and writes fused SiTU in BF16 (NVFP4: float32). Down includes the weighted "
              "sum and reads staged BF16 (NVFP4 mma) or stages Q8 (packed / NVFP4 q8). Each call builds its grouping "
              "when rows > 1.\n"
              "Rows past 16 are a wide round's (the rounds' kernels as the generic layer runs them: gate|up and its "
              "SiTU apart), every call staging its rows: `wide` 8-bit inputs (NVFP4: moe_nvfp4_rounds=q8), `mma` "
              "NVFP4 on bf16 inputs (moe_nvfp4_rounds=mma).\n"
              "K rounds up to each format's block alignment (256-weight blocks: next multiple of 256; Q4_1/Q5_1: 128; "
              "NVFP4: 64; 32-weight blocks: 32). Every dp4a variant is verified bit-identical on route set 0.\n"
              "op      format      N    K rows experts  distinct_MB variant        us/call  eff_GB/s  checksum          "
              "check\n",
              shape.label, shape.E, shape.top, shape.H, shape.I, driver);
  blocks_init();
  int mismatches = 0;
  if (which == "gu" || which == "both")
    for (int dtype : dtypes) mismatches += bench_moe_projection(dtype, false, shape, rows_list);
  if (which == "down" || which == "both")
    for (int dtype : dtypes) mismatches += bench_moe_projection(dtype, true, shape, rows_list);
  if (mismatches > 0) {
    std::fprintf(stderr, "moe: %d checksum/finiteness mismatch(es) detected\n", mismatches);
    std::exit(1);
  }
}

// Inkling-2-Mini's (or Qwen4-35B-A3B's) prefill MoE projections on GGML block experts and NVFP4 ones (GGML NVFP4's
// planes, random codes): cuda_bench moepf [TYPE|all] [ROWS] [gu|down|both] [mmq|mma16|fp4] [inkling|qwen4]
// [f32|f16] (mmq: the prompt passes' kernels; mma16: options moe_mmq=0 and moe_nvfp4=0, the kernels with the rounds'
// bits; fp4: NVFP4 experts with NVFP4 inputs; f16: the down pairs in binary16, option moe_pairs_f16, where the kernel
// writes them so).  mma16's kernel on GGML blocks is the one moe_blocks_impl.cuh's launch_mma_q8 picks for the pass,
// not the 16-row MMA kernel alone: the wide kernel (k_moe_blocks_q8_wide, tasks of 16 or 32 rows) for every type here
// but Q8_0, IQ4_NL and MXFP4 over K past 1024 on 16-row tasks, which keep k_moe_blocks_q8_mma (Q8_0 and IQ4_NL: under
// 49 rows an expert), and dp4a under 2 rows an expert; on NVFP4 planes it is their 16-row kernel.  A speed given
// against the 16-row MMA kernel (docs/design/numerics.md's are) is not one against mma16 where the wide kernel runs.
// Inkling-2-Mini: a bank of 128 experts, 8 a row, gate|up K = 2304 with fused SiTU in float32, down
// K = 1152 into its slots and the weighted sum; Qwen4-35B-A3B: 256 experts, 8 a row, gate|up K = 2048, down K = 512.
// Rows routed with a fixed skew (Zipf 0.8 over a shuffled bank, as real routers favour some experts); a type whose
// blocks do not divide K is skipped.  3 warm-up and 10 timed calls, and the FNV-1a hash of the outputs (a kernel
// change that keeps the bits keeps it).
void bench_moe_prefill(int argc, char** argv) {
  const std::string type = argc > 2 ? argv[2] : "all";
  const int rows = argc > 3 ? std::atoi(argv[3]) : 1024;
  const std::string which = argc > 4 ? argv[4] : "both";
  const std::string kernel = argc > 5 ? argv[5] : "mmq";
  const std::string shape = argc > 6 ? argv[6] : "inkling";
  const std::string pairs_as = argc > 7 ? argv[7] : "f32";
  if (rows < 17 || rows > 8192 || (kernel != "mmq" && kernel != "mma16" && kernel != "fp4") ||
      (shape != "inkling" && shape != "qwen4") || (pairs_as != "f32" && pairs_as != "f16")) {
    std::printf("usage: cuda_bench moepf [TYPE|all] [ROWS 17..8192] [gu|down|both] [mmq|mma16|fp4] [inkling|qwen4] "
                "[f32|f16]\n");
    std::exit(2);
  }
  const bool qwen4 = shape == "qwen4";
  const int H = qwen4 ? 2048 : 2304, I = qwen4 ? 512 : 1152, E = qwen4 ? 256 : kMoeExperts, top = kMoeTopK;
  struct Case {
    int dtype;
    const char* name;
    bool down;
  };
  const Case cases[] = {{FLYX_DT_GGML_IQ2_S, "IQ2_S", false},     {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS", false},
                        {FLYX_DT_GGML_IQ1_S, "IQ1_S", false},     {FLYX_DT_GGML_IQ2_XS, "IQ2_XS", false},
                        {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS", false}, {FLYX_DT_GGML_Q4_K, "Q4_K", false},
                        {FLYX_DT_GGML_Q2_0, "Q2_0", true},        {FLYX_DT_GGML_MXFP4, "MXFP4", true},
                        {FLYX_DT_GGML_IQ4_NL, "IQ4_NL", true},    {FLYX_DT_GGML_Q8_0, "Q8_0", false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0", true},        {FLYX_DT_GGML_NVFP4, "NVFP4", false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4", true},      {FLYX_DT_GGML_IQ4_XS, "IQ4_XS", false},
                        {FLYX_DT_GGML_Q5_K, "Q5_K", false},       {FLYX_DT_GGML_IQ3_S, "IQ3_S", false},
                        {FLYX_DT_GGML_Q3_K, "Q3_K", false},       {FLYX_DT_GGML_Q6_K, "Q6_K", false},
                        {FLYX_DT_GGML_Q4_K, "Q4_K", true},        {FLYX_DT_GGML_Q5_K, "Q5_K", true},
                        {FLYX_DT_GGML_Q6_K, "Q6_K", true},        {FLYX_DT_GGML_IQ4_XS, "IQ4_XS", true},
                        {FLYX_DT_GGML_Q5_0, "Q5_0", false},       {FLYX_DT_GGML_Q5_0, "Q5_0", true}};
  header();
  std::printf("%s prefill experts, H=%d I=%d E=%d top=%d, %d rows, Zipf 0.8 routes, down pairs %s\n"
              "op      format    rows       us   eff_TOPS  checksum\n",
              qwen4 ? "Qwen4-35B-A3B" : "Inkling-2-Mini", H, I, E, top, rows, pairs_as.c_str());
  blocks_init();
  // Routes: each row takes `top` distinct experts drawn with weights 1 / (rank + 1)^0.8 of a shuffled bank.
  std::vector<int> routes(size_t(rows) * top);
  {
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    auto next = [&] {
      seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
      return seed;
    };
    std::vector<int> bank(E);
    std::iota(bank.begin(), bank.end(), 0);
    for (int i = E - 1; i > 0; --i) std::swap(bank[size_t(i)], bank[size_t(next() % uint64_t(i + 1))]);
    std::vector<double> cdf(E);
    double total = 0;
    for (int i = 0; i < E; ++i) cdf[size_t(i)] = total += 1.0 / std::pow(double(i + 1), 0.8);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < top; ++k) {
        int e;
        do {
          const double u = double(next() >> 11) * (1.0 / 9007199254740992.0) * total;
          e = bank[size_t(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin())];
        } while (std::find(routes.begin() + ptrdiff_t(r) * top, routes.begin() + ptrdiff_t(r) * top + k, e) !=
                 routes.begin() + ptrdiff_t(r) * top + k);
        routes[size_t(r) * top + size_t(k)] = e;
      }
  }
  MoeBenchBuffers mem;
  const size_t pairs = size_t(rows) * top;
  int* eidx = mem.alloc<int>(pairs);
  CK(cudaMemcpy(eidx, routes.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
  float* ew = mem.alloc<float>(pairs);
  k_fill_f<<<64, 256>>>(ew, pairs, 23u, 0.05f, 0.1f);
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  MoeScratch sc{};
  sc.chunk_rows = rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.pairs = mem.alloc<int>(pairs);
  sc.tasks = mem.alloc<MoeTask>(pairs + E);
  sc.n_tasks = mem.alloc<int>(1);
  sc.stage_elems = pairs * std::max(H, I);
  sc.q8_a = mem.alloc<int8_t>(sc.stage_elems * sizeof(bf16));
  sc.q8_d = mem.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = mem.alloc<float>(sc.stage_elems / 16);
  sc.down_buf = mem.alloc<float>(pairs * H);
  float* x = mem.alloc<float>(size_t(rows) * H);
  k_fill_f<<<256, 256>>>(x, size_t(rows) * H, 31u, -1.f, 2.f);
  float* act = mem.alloc<float>(pairs * I);
  k_fill_f<<<256, 256>>>(act, pairs * I, 37u, -1.f, 2.f);
  float* gu_out = mem.alloc<float>(pairs * I);
  float* y = mem.alloc<float>(size_t(rows) * H);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions options = g_bench_opts;
  options.moe_mmq = kernel == "mmq";
  options.moe_pairs_f16 = pairs_as == "f16";  // down: the pairs in binary16 where the kernel writes them so
  options.moe_nvfp4 = kernel == "fp4" ? 2 : kernel == "mmq" ? 1 : 0;  // NVFP4: FP4 or bf16 inputs, or the 16-row
  // A prompt pass's launch scratch (its zero-between-launches counters: the experts' tile queue), the rest unused.
  const size_t scratch_size = scratch_bytes(16, int(std::max(H, I)));
  const Scratch scratch = scratch_in(mem.alloc<uint8_t>(scratch_size), scratch_size, 16, int(std::max(H, I)));
  const Launch launch{st, &scratch, &options};
  auto hash_of = [&](const float* p, size_t n) {
    std::vector<float> host(n);
    CK(cudaMemcpy(host.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    const auto* b = reinterpret_cast<const uint8_t*>(host.data());
    uint64_t h = 14695981039346656037ull;
    for (size_t j = 0; j < n * sizeof(float); ++j) h = (h ^ b[j]) * 1099511628211ull;
    return h;
  };
  for (const Case& c : cases) {
    if (type != "all" && type != c.name) continue;
    const bool down = c.down;
    if ((which == "gu" && down) || (which == "down" && !down)) continue;
    const int N = down ? H : 2 * I, K = down ? I : H;
    const bool nvfp4 = c.dtype == FLYX_DT_GGML_NVFP4;  // the planes NVFP4 experts load into, random codes and scales
    const BlockLayout l = blocks_layout(c.dtype);
    if (!nvfp4 && K % l.values) continue;
    std::vector<BlockMat> packed;
    ExpertMat W{};
    W.n_experts = E;
    W.N = N;
    W.rs = rs;
    uint8_t *fp4_q = nullptr, *fp4_s = nullptr;
    if (nvfp4) {
      const size_t values = size_t(E) * N * K;
      CK(cudaMalloc(&fp4_q, values / 2));
      CK(cudaMalloc(&fp4_s, values / 16));
      k_fill<<<1024, 256>>>(fp4_q, values / 2, 101u, 0, 0);
      k_fill<<<1024, 256>>>(fp4_s, values / 16, 103u, 16, 32);
      W.q = fp4_q;
      W.s = fp4_s;
      sc.bf16_a = reinterpret_cast<bf16*>(sc.q8_a);  // the 16-row kernel's staged rows (stage_elems * 2 bytes)
      if (kernel == "fp4" && !sc.a4 && moe_w4a4_supported()) {  // the FP4 inputs' planes (moe_quant_a4)
        sc.a4_bytes = std::max(moe_a4_bytes(rows, H), moe_a4_bytes(int(pairs), I));
        sc.a4 = mem.alloc<uint8_t>(sc.a4_bytes);
      }
    } else {
      packed = block_copies(c.dtype, E * N, K);
      W.blk = packed.front();
      W.blk.q8 = true;
    }
    const double macs = double(pairs) * N * K;
    {
      // Binary16 pairs (option moe_pairs_f16) as moe_layer takes them: where this pass's down kernel writes them so.
      MoeScratch sc16 = sc;
      const bool pairs16 = down && options.moe_pairs_f16 &&
                           moe_down_pairs16(nvfp4, nvfp4 ? -1 : c.dtype, !nvfp4, rows, top, H, K, &sc, launch);
      if (pairs16) sc16.down16 = reinterpret_cast<__half*>(sc.down_buf);
      if (down && options.moe_pairs_f16 && !pairs16) std::printf("(float32 pairs: this kernel writes no binary16 ones)\n");
      auto call = [&] {
        if (down) moe_down(act, I, W, eidx, ew, rows, top, H, K, y, H, false, pairs16 ? &sc16 : &sc, launch);
        else moe_gate_up(x, H, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, gu_out, I, &sc, launch);
      };
      CK(cudaStreamSynchronize(st));
      double ms = 0;
      {
        for (int i = 0; i < 3; ++i) call();
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < 10; ++i) call();
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        ms = t / 10;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
      }
      const uint64_t h = down ? hash_of(y, size_t(rows) * H) : hash_of(gu_out, pairs * I);
      std::printf("%-7s %-8s %5d %8.1f %9.2f  %016llx\n", down ? "down" : "gate|up", c.name, rows, ms * 1e3,
                  2 * macs / (ms * 1e9), static_cast<unsigned long long>(h));
      std::fflush(stdout);
    }
    if (nvfp4) {
      CK(cudaFree(fp4_q));
      CK(cudaFree(fp4_s));
    } else {
      free_copies(packed);
    }
  }
  CK(cudaStreamDestroy(st));
}

// MXFP4 experts' exponents as the loader keeps them for the passes: a byte a block on rows of `pitch` (e8), and the
// bf16 scales 2^(e - 128) (scales); either null.  e in 118..123: scales 2^-10 to 2^-5.
__global__ void k_fill_mxfp4_exps(uint8_t* e8, int pitch, uint16_t* scales, size_t rows, int units, uint32_t seed) {
  const size_t n = rows * units;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t e = 118u + weight_hash(i, seed) % 6u;
    if (e8) e8[(i / units) * pitch + i % units] = uint8_t(e);
    if (scales) scales[i] = uint16_t((e - 1u) << 7);
  }
}

// gpt-oss's expert GEMMs in a prefill pass on every tile of a mode's pass kernels, the numbers behind
// moe_mxfp4_mxfp8_pass_rows, moe_mxfp4_bf16_pass_plan and moe_mxfp4_q8_pass_rows:
//   cuda_bench moe_pass MODE [E [N ...]]
// MODE mxfp8, bf16 or q8 (--activations); E experts (32: gpt-oss-20b's, 128: gpt-oss-120b's) of H = I = 2880 in the
// planes the loader makes for MODE; N rows an expert on average (N E / 4 rows, each routed to 4 experts drawn at random,
// the same draws every run).  The rows staged as moe_gate_up stages them, the tasks a tile each as moe_gate_up groups
// them (bf16: also as the table's plan groups them, a launch a class); then per tile the gate|up pass writing the down
// pass's inputs (moe_gate_up's act8 / act_bf16) and the down pass, in turn, 10 times after 3: us a call of each and
// their sum, * the tasks the rule picks.
void bench_moe_pass(int argc, char** argv) {
  const std::string mode = argc > 2 ? argv[2] : "";
  const int E = argc > 3 ? std::atoi(argv[3]) : 32;
  std::vector<int> per;
  for (int i = 4; i < argc; ++i) per.push_back(std::atoi(argv[i]));
  if (per.empty()) per = {16, 20, 24, 32, 64, 72, 80, 96, 128, 192, 256};
  constexpr int top_k = 4, H = 2880, I = 2880;
  const bool mx = mode == "mxfp8", b16 = mode == "bf16", q8 = mode == "q8";
  const int most = *std::max_element(per.begin(), per.end());
  bool rows_ok = size_t(most) * E / top_k <= 16384;  // a prefill pass's rows (kMaxPrefillRows), more than 16
  for (int n : per) rows_ok = rows_ok && n * E % top_k == 0 && n * E / top_k > FLYX_MAX_ROWS;
  if ((!mx && !b16 && !q8) || E < top_k || E > 256 || !rows_ok) {
    std::printf("usage: cuda_bench moe_pass mxfp8|bf16|q8 [E [ROWS_AN_EXPERT ...]]  (E 4..256; N E / 4 rows: "
                "17..16384)\n");
    std::exit(2);
  }
  if (mx && !moe_mxfp4_mxfp8_supported()) {
    std::printf("MXFP8 inputs need sm_120's block-scaled tensor cores\n");
    std::exit(2);
  }
  header();
  blocks_init();
  std::vector<void*> mem;
  auto alloc = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    mem.push_back(p);
    return p;
  };
  // the experts: random codes, their exponents in the planes MODE reads (mxfp8: E8M0 alone; bf16, q8: the scales)
  auto experts = [&](int N, int K, uint32_t seed) {
    const size_t rows = size_t(E) * N, units = size_t(K / 32), pitch = size_t(mxfp4_e8_pitch(K));
    ExpertMat W{};
    W.n_experts = E;
    W.N = N;
    auto* data = static_cast<uint8_t*>(alloc(rows * units * 16));
    k_fill<<<1024, 256>>>(data, rows * units * 16, seed, 0, 0);
    auto* e8 = mx ? static_cast<uint8_t*>(alloc(rows * pitch)) : nullptr;
    auto* scales = mx ? nullptr : static_cast<uint16_t*>(alloc(rows * units * 2));
    k_fill_mxfp4_exps<<<1024, 256>>>(e8, int(pitch), scales, rows, int(units), seed + 1);
    W.blk = BlockMat{data, scales, FLYX_DT_GGML_MXFP4, int(rows)};
    W.blk.e8 = e8;
    W.blk.mxfp8 = mx;
    W.blk.bf16 = b16;
    W.blk.q8 = q8;
    return W;
  };
  const ExpertMat w_gu = experts(2 * I, H, 101u), w_dn = experts(H, I, 201u);
  auto* bias = static_cast<float*>(alloc(size_t(E) * 2 * I * 4));
  k_fill_f<<<64, 256>>>(bias, size_t(E) * 2 * I, 7u, -0.5f, 1.f);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, bias};
  const int R_max = most * E / top_k, M_max = R_max * top_k;
  MoeScratch sc{};
  sc.pairs = static_cast<int*>(alloc(size_t(M_max) * 4));
  const int room = moe_task_room(g_bench_opts.tuning, M_max, E, R_max);  // the table's plans' (FLYX_BENCH_TUNING)
  sc.tasks = static_cast<MoeTask*>(alloc(size_t(room) * sizeof(MoeTask)));
  sc.n_tasks = static_cast<int*>(alloc(kMoeTaskClasses * sizeof(int)));
  sc.down_buf = static_cast<float*>(alloc(size_t(M_max) * 2 * I * 4));
  sc.stage_elems = std::max(size_t(R_max) * H, size_t(M_max) * I);
  const size_t q8_a = (sc.stage_elems + 255) / 256 * 256, q8_d = (sc.stage_elems / 32 * 4 + 255) / 256 * 256;
  auto* stage = static_cast<uint8_t*>(alloc(std::max(sc.stage_elems * 2, q8_a + 2 * q8_d)));
  sc.q8_a = reinterpret_cast<int8_t*>(stage);
  sc.q8_d = reinterpret_cast<float*>(stage + q8_a);
  sc.q8_s = reinterpret_cast<float*>(stage + q8_a + q8_d);
  sc.bf16_a = reinterpret_cast<bf16*>(stage);
  sc.chunk_rows = R_max;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.mxfp4_passes = true;  // gpt-oss's scratch (state.cpp): its passes' pass kernels
  auto* x = static_cast<float*>(alloc(size_t(R_max) * H * 4));
  k_fill_f<<<64, 256>>>(x, size_t(R_max) * H, 31u, -1.f, 2.f);
  auto* staged = static_cast<uint8_t*>(alloc(size_t(M_max) * I * 2 + 64));  // the down pass's inputs
  auto* eidx = static_cast<int*>(alloc(size_t(M_max) * 4));
  const Launch L = BL(0);
  const std::vector<int> tiles = mx ? std::vector<int>{16, 64, 128} : std::vector<int>{32, 64, 128};
  std::printf("gpt-oss's experts, E %d, top-4, H = I = 2880, %s passes: us a call, 10 runs after 3\n"
              "rows/expert   rows  tile   gate|up      down       sum\n", E, mode.c_str());
  for (int n : per) {
    const int R = n * E / top_k, M = R * top_k;
    std::vector<int> route(static_cast<size_t>(M));
    uint32_t h = 12345u + uint32_t(n);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < top_k; ++k) {  // 4 experts apart
        int e = 0;
        do {
          h = h * 1664525u + 1013904223u;
          e = int((h >> 8) % uint32_t(E));
        } while (std::find(route.begin() + r * top_k, route.begin() + r * top_k + k, e) != route.begin() + r * top_k + k);
        route[size_t(r) * top_k + k] = e;
      }
    CK(cudaMemcpy(eidx, route.data(), size_t(M) * 4, cudaMemcpyHostToDevice));
    // the rows staged where the passes read them (and a pass as the engine runs it)
    uint8_t* a8 = q8 || mx ? staged : nullptr;
    bf16* a16 = b16 ? reinterpret_cast<bf16*>(staged) : nullptr;
    moe_gate_up(x, H, w_gu, eidx, R, top_k, I, H, act, true, nullptr, I, &sc, L, false, a16, a8);
    const int rule = mx ? moe_mxfp4_mxfp8_pass_rows(M, E) : q8 ? moe_mxfp4_q8_pass_rows(M, E, false) : 0;
    std::vector<int> cnt(static_cast<size_t>(E), 0);
    for (int e : route) ++cnt[size_t(e)];
    // the plan's tasks as moe_gate_up groups them (ascending experts, an expert's pairs in row order), a class's
    // launch at a time
    auto run_plan = [&](const MoeTaskPlan& plan, const std::string& label, bool picked) {
      std::vector<int> pairs;
      std::vector<MoeTask> tasks(size_t(plan.off[plan.n - 1] + plan.cap[plan.n - 1]));
      std::vector<int> n_tasks(static_cast<size_t>(plan.n), 0);
      for (int e = 0; e < E; ++e) {
        const int p0 = int(pairs.size());
        for (int i = 0; i < M; ++i)
          if (route[size_t(i)] == e) pairs.push_back(i);
        const int c = int(pairs.size()) - p0;
        int k = 0;
        while (k + 1 < plan.n && c > plan.hi[k]) ++k;
        for (int off = 0; off < c; off += plan.tok[k])
          tasks[size_t(plan.off[k] + n_tasks[size_t(k)]++)] = MoeTask{e, p0 + off, std::min(plan.tok[k], c - off)};
      }
      CK(cudaMemcpy(sc.pairs, pairs.data(), pairs.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(sc.tasks, tasks.data(), tasks.size() * sizeof(MoeTask), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(sc.n_tasks, n_tasks.data(), n_tasks.size() * 4, cudaMemcpyHostToDevice));
      auto gemms = [&](bool gu) {
        for (int k = 0; k < plan.n; ++k) {
          MoeScratch sk = sc;
          sk.tasks = sc.tasks + plan.off[k];
          sk.n_tasks = sc.n_tasks + k;
          const int tok = plan.tok[k], mt = plan.cap[k];
          if (gu && mx)
            moe_mxfp4_mxfp8_pass(true, false, tok, reinterpret_cast<const uint8_t*>(sc.q8_a),
                                 reinterpret_cast<const uint8_t*>(sc.q8_d), w_gu, I, I, H, sk, mt, top_k, act, nullptr,
                                 I, L, staged, staged + size_t(M) * I);
          else if (gu && q8)
            moe_mxfp4_q8_pass(true, false, tok, sc.q8_a, sc.q8_d, w_gu, I, I, H, sk, mt, top_k, act, nullptr, I, L,
                              reinterpret_cast<int8_t*>(staged), reinterpret_cast<float*>(staged + size_t(M) * I));
          else if (gu)
            moe_mxfp4_bf16_pass(true, false, tok, sc.bf16_a, w_gu, I, I, H, sk, mt, top_k, act, nullptr, I, L, a16);
          else if (mx)
            moe_mxfp4_mxfp8_pass(false, true, tok, staged, staged + size_t(M) * I, w_dn, H, H, I, sk, mt, top_k,
                                 MoeAct{}, sc.down_buf, H, L);
          else if (q8)
            moe_mxfp4_q8_pass(false, true, tok, reinterpret_cast<const int8_t*>(staged),
                              reinterpret_cast<const float*>(staged + size_t(M) * I), w_dn, H, H, I, sk, mt, top_k,
                              MoeAct{}, sc.down_buf, H, L);
          else moe_mxfp4_bf16_pass(false, true, tok, a16, w_dn, H, H, I, sk, mt, top_k, MoeAct{}, sc.down_buf, H, L);
        }
      };
      constexpr int kWarm = 3, kRuns = 10;
      cudaEvent_t ev[3 * kRuns];
      for (cudaEvent_t& e : ev) CK(cudaEventCreate(&e));
      for (int i = 0; i < kWarm + kRuns; ++i) {
        const int t = i - kWarm;
        if (t >= 0) CK(cudaEventRecord(ev[3 * t]));
        gemms(true);
        if (t >= 0) CK(cudaEventRecord(ev[3 * t + 1]));
        gemms(false);
        if (t >= 0) CK(cudaEventRecord(ev[3 * t + 2]));
      }
      CK(cudaDeviceSynchronize());
      double gu = 0, dn = 0;
      for (int t = 0; t < kRuns; ++t) {
        float a = 0, b = 0;
        CK(cudaEventElapsedTime(&a, ev[3 * t], ev[3 * t + 1]));
        CK(cudaEventElapsedTime(&b, ev[3 * t + 1], ev[3 * t + 2]));
        gu += a, dn += b;
      }
      for (cudaEvent_t& e : ev) CK(cudaEventDestroy(e));
      gu *= 1e3 / kRuns, dn *= 1e3 / kRuns;
      std::printf("%11d %6d %5s %9.1f %9.1f %9.1f%s\n", n, R, label.c_str(), gu, dn, gu + dn, picked ? " *" : "");
    };
    for (int tok : tiles) {
      const int k_max = std::min(E, M);
      run_plan(moe_task_plan(tok, k_max + (M - k_max) / tok), std::to_string(tok), tok == rule);
    }
    if (b16) {  // the table's plan: one class, or the experts in classes by their rows, a launch a class
      const MoeTaskPlan plan = moe_mxfp4_bf16_pass_plan(g_bench_opts.tuning, M, E, R);
      std::string label;
      for (int k = 0; k < plan.n; ++k) label += (k ? "/" : "") + std::to_string(plan.tok[k]);
      run_plan(plan, label, true);
    }
    std::fflush(stdout);
  }
  for (void* p : mem) CK(cudaFree(p));
}

// A prefill pass's router on exact weights and its routing, the numbers behind moe_route_pass's shapes:
//   cuda_bench route E K TOP softmax|sigmoid [ROWS ...]
// E experts over K, the TOP best (gpt-oss-120b: 128 2880 4 softmax, with a logit bias; Inkling-2-Mini: 128 2304 8
// sigmoid, with a selection bias), the router's values bf16 values (read 16 bits a value, as both models' are), a
// pass of ROWS rows: moe_route_pass, linear_f32_pass then moe_route (its fusion=0, the same experts and weights,
// checked), and the bf16 GEMM then moe_route (a router moe_route_pass does not take), us a call, 20 runs after 3.
void bench_route(int argc, char** argv) {
  const int E = argc > 2 ? std::atoi(argv[2]) : 128, K = argc > 3 ? std::atoi(argv[3]) : 2880,
            top = argc > 4 ? std::atoi(argv[4]) : 4;
  const bool sigmoid = argc > 5 && std::string(argv[5]) == "sigmoid";
  std::vector<int> rows_list;
  for (int i = 6; i < argc; ++i) rows_list.push_back(std::atoi(argv[i]));
  if (rows_list.empty()) rows_list = {17, 64, 256, 1023, 1024, 2048, 4096, 8192, 16384};
  const int most = *std::max_element(rows_list.begin(), rows_list.end());
  if (E < 1 || E > kMoeRouteMaxExperts || top < 1 || top > E || K < 8 || K % 8 || most > 16384) {
    std::printf("usage: cuda_bench route E K TOP softmax|sigmoid [ROWS ...]  (K %% 8 == 0, rows up to 16384)\n");
    std::exit(2);
  }
  header();
  std::vector<void*> mem;
  auto alloc = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    mem.push_back(p);
    return p;
  };
  const size_t sbytes = scratch_bytes(most, K);
  Scratch sc = scratch_in(alloc(sbytes), sbytes, most, K);
  Launch L = BL(0);
  L.scratch = &sc;
  auto* x = static_cast<float*>(alloc(size_t(most) * K * 4));
  k_fill_f<<<256, 256>>>(x, size_t(most) * K, 11u, -2.f, 4.f);
  auto* w16 = static_cast<bf16*>(alloc(size_t(E) * K * 2));
  k_fill_bf16<<<256, 256>>>(w16, size_t(E) * K, 12u, -0.1f, 0.2f);
  auto* lb = static_cast<float*>(alloc(size_t(E) * 4));
  k_fill_f<<<4, 256>>>(lb, size_t(E), 13u, -0.5f, 1.f);
  const float* logit_bias = sigmoid ? nullptr : lb;  // gpt-oss: the router's bias; Inkling-2: a selection bias
  const float* sel_bias = sigmoid ? lb : nullptr;
  const RoundWeight rw{nullptr, w16};
  auto* logits = static_cast<float*>(alloc(size_t(most) * E * 4));
  auto* scratch = static_cast<float*>(alloc(size_t(most) * E * 4));  // moe_route_pass's
  auto* i1 = static_cast<int*>(alloc(size_t(most) * top * 4));
  auto* i2 = static_cast<int*>(alloc(size_t(most) * top * 4));
  auto* w1 = static_cast<float*>(alloc(size_t(most) * top * 4));
  auto* w2 = static_cast<float*>(alloc(size_t(most) * top * 4));
  CK(cudaDeviceSynchronize());
  std::printf("router of %d experts over %d, the %d best (%s), bf16 values: us a call\n"
              "   rows  moe_route_pass  linear_f32_pass+moe_route  bf16 GEMM+moe_route  same\n",
              E, K, top, sigmoid ? "sigmoid" : "softmax");
  for (int R : rows_list) {
    auto route = [&](int* idx, float* w) {
      moe_route(logits, sel_bias, R, E, top, sigmoid, true, 1e-20f, 1.f, idx, w, L, logit_bias);
    };
    const bool takes = moe_route_pass_takes(x, K, rw, R, E, K, top, L);
    const double fused = takes ? 1e3 * time_ms([&] {
      moe_route_pass(x, K, rw, R, E, K, top, sel_bias, sigmoid, true, 1e-20f, 1.f, i2, w2, scratch, L, logit_bias);
    }, 20) : 0.0;
    const double apart = 1e3 * time_ms([&] {
      linear_f32_pass(x, K, rw, E, K, logits, E, R, false, 0);
      route(i1, w1);
    }, 20);
    bool same = false;
    if (takes) {
      std::vector<int> a(size_t(R) * top), b(a.size());
      std::vector<float> c(a.size()), d(a.size());
      CK(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), i2, b.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(c.data(), w1, c.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.data(), w2, d.size() * 4, cudaMemcpyDeviceToHost));
      same = a == b && std::memcmp(c.data(), d.data(), c.size() * 4) == 0;
    }
    const double bf16_path = 1e3 * time_ms([&] {
      gemm(x, K, w16, E, K, logits, E, R, false, L);
      route(i1, w1);
    }, 20);
    std::printf("%7d  %14.1f  %25.1f  %19.1f  %s\n", R, fused, apart, bf16_path,
                takes ? (same ? "yes" : "NO") : "-");
    std::fflush(stdout);
  }
  for (void* p : mem) CK(cudaFree(p));
}

// Experts in prefill passes (`cuda_bench moe_prefill [gptoss|q8_0|mxfp4|bf16] [ROWS...]`, by default 256 1024 4096 rows):
// Gemma 4 26B-A4B's (128 experts, 8 a row, H 2816, I 704; gate|up in Q4_K and down in Q5_1, the UD-Q4_K_M file's
// types, or both in Q8_0, MXFP4 or BF16, its Q8_0, MXFP4_MOE and BF16 files') or gpt-oss-20b's (32 experts, 4 a
// row, H = I = 2880, MXFP4); the rows' experts random, gate|up with the model's activation fused (Gemma 4's GELU
// (tanh), gpt-oss's clamped SwiGLU); us a call (the rows' 8-bit staging and grouping included) and TOPS.  MXFP4
// experts' passes take the gpt-oss pass kernels (moe_mxfp4_q8_pass), the other GGML types moe_blocks_q8's, BF16
// experts moe_bf16_pass: the default (the GPU table's, moe_bf16_k64), then each configuration of kMoeBf16PassConfigs.
void bench_moe_prefill_models(int argc, char** argv) {
  header();
  const std::string shape = argc > 2 && !std::isdigit(static_cast<unsigned char>(argv[2][0])) ? argv[2] : "";
  const bool gptoss = shape == "gptoss";
  const int H = gptoss ? 2880 : 2816, I = gptoss ? 2880 : 704, E = gptoss ? 32 : 128, top = gptoss ? 4 : 8;
  const int one = shape == "q8_0" ? FLYX_DT_GGML_Q8_0 : shape == "mxfp4" || gptoss ? FLYX_DT_GGML_MXFP4 : 0;
  const int gu_type = one ? one : FLYX_DT_GGML_Q4_K, dn_type = one ? one : FLYX_DT_GGML_Q5_1;
  std::vector<int> list;
  for (int i = shape.empty() ? 2 : 3; i < argc; ++i) list.push_back(std::atoi(argv[i]));
  if (list.empty()) list = {256, 1024, 4096};
  const int max_rows = *std::max_element(list.begin(), list.end()), max_pairs = max_rows * top;
  MoeBenchBuffers mem;
  const bool bf = shape == "bf16";
  std::vector<BlockMat> gu, dn;
  if (!bf) gu = block_copies(gu_type, E * 2 * I, H), dn = block_copies(dn_type, E * H, I);
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  ExpertMat Wgu{}, Wdn{};
  Wgu.n_experts = Wdn.n_experts = E;
  Wgu.N = 2 * I;
  Wdn.N = H;
  Wgu.rs = Wdn.rs = rs;
  if (bf) {
    bf16* wg = mem.alloc<bf16>(size_t(E) * 2 * I * H);
    bf16* wd = mem.alloc<bf16>(size_t(E) * H * I);
    k_fill_bf16<<<1024, 256>>>(wg, size_t(E) * 2 * I * H, 41u, -0.05f, 0.1f);
    k_fill_bf16<<<1024, 256>>>(wd, size_t(E) * H * I, 43u, -0.05f, 0.1f);
    Wgu.w = wg;
    Wdn.w = wd;
  } else {
    Wgu.blk = gu.front();
    Wdn.blk = dn.front();
    Wgu.blk.q8 = Wdn.blk.q8 = true;
  }
  MoeScratch sc{};
  sc.chunk_rows = max_rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.mxfp4_passes = one == FLYX_DT_GGML_MXFP4;  // every expert MXFP4 (state.cpp): its passes' pass kernels
  sc.pairs = mem.alloc<int>(max_pairs);
  sc.tasks = mem.alloc<MoeTask>(max_pairs);
  sc.n_tasks = mem.alloc<int>(1);
  sc.stage_elems = std::max(size_t(max_rows) * H, size_t(max_pairs) * I);
  sc.q8_a = mem.alloc<int8_t>(sc.stage_elems);
  sc.q8_d = mem.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = mem.alloc<float>(sc.stage_elems / 16);
  sc.bf16_a = mem.alloc<bf16>(sc.stage_elems);  // (bf16 experts)
  sc.down_buf = mem.alloc<float>(size_t(max_pairs) * std::max(H, 2 * I));
  float* x = mem.alloc<float>(size_t(max_rows) * H);
  k_fill_f<<<256, 256>>>(x, size_t(max_rows) * H, 31u, -1.f, 2.f);
  float* act = mem.alloc<float>(size_t(max_pairs) * I);
  float* y = mem.alloc<float>(size_t(max_rows) * H);
  float* ew = mem.alloc<float>(max_pairs);
  k_fill_f<<<64, 256>>>(ew, max_pairs, 23u, 0.1f, 0.05f);
  int* eidx = mem.alloc<int>(max_pairs);
  std::vector<int> routes(max_pairs);
  std::mt19937 rng(5);
  for (int r = 0; r < max_rows; ++r) {
    std::vector<int> e(E);
    for (int i = 0; i < E; ++i) e[i] = i;
    for (int k = 0; k < top; ++k) {
      std::swap(e[k], e[k + rng() % (E - k)]);
      routes[size_t(r) * top + k] = e[k];
    }
  }
  CK(cudaMemcpy(eidx, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
  const Launch launch{0, nullptr, &g_bench_opts};
  std::printf("%s experts (E %d, top %d, H %d, I %d): gate|up %s fused, down %s\n"
              "   rows   gate|up us  TOPS     down us  TOPS\n", gptoss ? "gpt-oss-20b" : "Gemma 4 26B-A4B", E, top, H, I,
              bf ? "BF16" : block_type_name(gu_type), bf ? "BF16" : block_type_name(dn_type));
  const MoeAct mact = gptoss ? MoeAct{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, nullptr}  // alpha, limit
                             : MoeAct{FLYX_MOE_GELU_TANH, 0.f, 0.f, nullptr};
  std::vector<int> configs = {-1};  // the default; bf16 experts: then every configuration of their GEMMs
  if (bf) configs.insert(configs.end(), std::begin(kMoeBf16PassConfigs), std::end(kMoeBf16PassConfigs));
  for (int rows : list)
    for (const int c : configs) {
      g_bench_opts.moe_tc = c;
      const double pairs = double(rows) * top;
      const double gu_ms = time_ms([&] {
        moe_gate_up(x, H, Wgu, eidx, rows, top, I, H, mact, true, act, I, &sc, launch);
      }, 10);
      const double dn_ms = time_ms([&] { moe_down(act, I, Wdn, eidx, ew, rows, top, H, I, y, H, false, &sc, launch); },
                                   10);
      std::printf("  %5d %11.1f %5.1f %11.1f %5.1f", rows, gu_ms * 1e3, 2 * pairs * 2 * I * H / (gu_ms * 1e9),
                  dn_ms * 1e3, 2 * pairs * H * I / (dn_ms * 1e9));
      std::printf(c >= 0 ? "  (configuration %d)\n" : "\n", c);
    }
  g_bench_opts.moe_tc = -1;
  free_copies(gu);
  free_copies(dn);
}

// NVFP4 weights: bytes streamed are K/2 + K/16 (+4) per output column.
void bench_fp4() {
  header();
  std::printf("NVFP4 GB/s of weights streamed, per skinny configuration (and the prefill path)\n%-14s %-5s",
              "shape", "rows");
  for (int c = 0; c < kSkinnyConfigs; ++c) std::printf("  cfg%-3d", c);
  std::printf("  mma\n");
  for (const auto& s : kShapes) {
    if (s.N == 248320) continue;  // the head stays bf16
    const size_t qb = size_t(s.N) * s.K / 2, sb = size_t(s.N) * s.K / 16;
    const size_t copies = std::max<size_t>(1, (512ull << 20) / (qb + sb) + 1);
    std::vector<uint8_t*> Q(copies), S(copies);
    for (size_t i = 0; i < copies; ++i) {
      CK(cudaMalloc(&Q[i], qb));
      CK(cudaMemset(Q[i], 0x11, qb));
      CK(cudaMalloc(&S[i], sb));
      CK(cudaMemset(S[i], 0x38, sb));
    }
    float *rs, *x, *y;
    CK(cudaMalloc(&rs, size_t(s.N) * 4));
    CK(cudaMemset(rs, 0, size_t(s.N) * 4));
    CK(cudaMalloc(&x, size_t(256) * s.K * 4));
    CK(cudaMemset(x, 0, size_t(256) * s.K * 4));
    CK(cudaMalloc(&y, size_t(256) * s.N * 4));
    const double gb = double(qb + sb) / 1e9;
    size_t it = 0;
    for (int rows : {1, 4, 8, 16, 256}) {
      std::printf("%-14s r%-4d", s.name, rows);
      for (int c = 0; c < kSkinnyConfigs; ++c) {
        if (rows > 16) {
          std::printf("  %6s", "-");
          continue;
        }
        double ms = time_ms([&] {
          const size_t i = it++ % copies;
          gemm_fp4_skinny_cfg(c, x, s.K, Q[i], S[i], rs, s.N, s.K, y, s.N, rows, false, BL(0));
        }, 20);
        std::printf("  %6.0f", gb / (ms / 1e3));
      }
      double ms = time_ms([&] {
        const size_t i = it++ % copies;
        gemm_fp4_mma(x, s.K, Q[i], S[i], rs, s.N, s.K, y, s.N, rows, false, 0);
      }, 10);
      std::printf("  %6.0f\n", gb / (ms / 1e3));
    }
    for (size_t i = 0; i < copies; ++i) {
      cudaFree(Q[i]);
      cudaFree(S[i]);
    }
    cudaFree(rs);
    cudaFree(x);
    cudaFree(y);
  }
}

void bench_gdn_prefill(int rows, int layers, bool bf16_rows);

// One GDN layer's round path between the projections (Qwen3.5-4B shapes): the
// four kernels against the one-kernel path, replayed as CUDA graphs of 24
// layers (so launch gaps count as in a round).
void bench_gdn(bool big) {
  header();
  // Qwen3.5-4B's gated delta nets (24 layers), or with `27b` Qwen3.8-27B's (48 layers, 48 value heads)
  const GdnDims d{16, big ? 48 : 32, 128, 128, 4};
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv, layers = big ? 48 : 24;
  std::printf("%s: %d key heads, %d value heads of %d x %d, %d layers; plain decoding reads and writes the state: "
              "%.2f MB a layer\n", big ? "Qwen3.8-27B" : "Qwen3.5-4B", d.nk, d.nv, d.dk, d.dv, layers,
              2.0 * d.nv * d.dv * d.dk * 4 / 1e6);
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  std::vector<float*> S(layers), W(layers), B(layers);
  GdnBufs bf = GdnBufs::round(16, d);
  for (int i = 0; i < layers; ++i) {
    CK(cudaMalloc(&S[i], 4 * s_stride * 4));
    CK(cudaMemset(S[i], 0, 4 * s_stride * 4));
    CK(cudaMalloc(&W[i], 4 * w_stride * 4));
    CK(cudaMemset(W[i], 0, 4 * w_stride * 4));
    CK(cudaMalloc(&B[i], 4 * bf.slot_stride * 4));
  }
  float *proj, *cw, *al, *dt, *gw, *o;
  CK(cudaMalloc(&proj, size_t(16) * ld * 4));
  CK(cudaMemset(proj, 0, size_t(16) * ld * 4));
  CK(cudaMalloc(&cw, size_t(C) * d.ck * 4));
  CK(cudaMemset(cw, 0, size_t(C) * d.ck * 4));
  CK(cudaMalloc(&al, d.nv * 4));
  CK(cudaMemset(al, 0, d.nv * 4));
  CK(cudaMalloc(&dt, d.nv * 4));
  CK(cudaMemset(dt, 0, d.nv * 4));
  CK(cudaMalloc(&gw, d.dv * 4));
  CK(cudaMemset(gw, 0, d.dv * 4));
  CK(cudaMalloc(&o, size_t(16) * vd * 4));
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  CK(cudaMemset(P, 0, sizeof(DevParams)));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 50);  // time_ms records on stream 0
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / layers;
  };
  std::printf("us per layer (graph of %d layers): rows | four kernels | one kernel | one kernel, no cluster | plain "
              "(next slot): four | one | one, no cluster\n",
              layers);
  KernelOptions nocluster_opts = g_bench_opts;
  nocluster_opts.gdn_round_cluster = false;
  for (int rows : {1, 2, 4, 8, 16}) {
    auto four = [&](int next) {
      return graph_us([&] {
        for (int i = 0; i < layers; ++i) {
          GdnBufs b = bf;
          b.base = B[i];
          gdn_conv(proj, ld, cw, W[i], w_stride, kSlotCur, next, kSkipIfStopped, b, kSlotCur, P, rows, st);
          gdn_prep(b, kSlotCur, proj + C + vd, proj + C + vd + d.nv, ld, al, dt, P, rows, st);
          gdn_recur(S[i], s_stride, kSlotCur, next, b, kSlotCur, P, o, rows, nullptr,
                    next >= 0 ? kSkipIfStopped : kSkipNever, st);
          gdn_gated_norm_split(o, proj + C, ld, gw, 1e-6f, rows, d, BL(st));
        }
      });
    };
    bool ran = true;  // false: rows the one-kernel path does not take
    // cluster: the GPU's own form (clusters of blocks on sm_90 and later); false: one CTA a head, what GPUs before
    // sm_90 run (option gdn_round_cluster=0)
    auto one = [&](int next, bool cluster) {
      Launch l = BL(st);
      if (!cluster) l.opt = &nocluster_opts;
      return graph_us([&] {
        for (int i = 0; i < layers; ++i) {
          GdnBufs b = bf;
          b.base = B[i];
          ran &= gdn_round(proj, ld, cw, W[i], w_stride, S[i], s_stride, next, al, dt, gw, 1e-6f, b, P, rows, nullptr,
                           l);
        }
      });
    };
    const double a = four(-1), b = one(-1, true), n = one(-1, false);
    if (!ran) {
      std::printf("  r%-2d | %6.2f |      - |      - |\n", rows, a);
    } else if (rows == 1) {
      const double c = four(kSlotNext), e = one(kSlotNext, true), f = one(kSlotNext, false);
      const double mb = 2.0 * d.nv * d.dv * d.dk * 4 / 1e6;
      std::printf("  r%-2d | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f (the state at %.0f GB/s)\n", rows, a, b, n,
                  c, e, f, mb / e * 1e3);
    } else {
      std::printf("  r%-2d | %6.2f | %6.2f | %6.2f |\n", rows, a, b, n);
    }
  }
  if (!big) {
    bench_gdn_prefill(1024, 24, false);
    bench_gdn_prefill(8192, 4, false);
    bench_gdn_prefill(8192, 4, true);
  }
}

// A GDN layer's prefill pass between its projections, kernel by kernel (graphs of `layers` layers, states and buffers
// per layer).  `bf16_rows` times the BF16 in-projection path used by Q8/NVFP4 prefill passes.
void bench_gdn_prefill(int rows, int layers, bool bf16_rows) {
  const GdnDims d{16, 32, 128, 128, 4};
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  GdnBufs bf = GdnBufs::prefill(rows, d);
  std::vector<float*> S(layers), W(layers), B(layers), proj(layers);
  std::vector<bf16*> proj16(layers);
  for (int i = 0; i < layers; ++i) {
    CK(cudaMalloc(&S[i], 4 * s_stride * 4));
    CK(cudaMemset(S[i], 0, 4 * s_stride * 4));
    CK(cudaMalloc(&W[i], 4 * w_stride * 4));
    CK(cudaMemset(W[i], 0, 4 * w_stride * 4));
    CK(cudaMalloc(&B[i], bf.floats() * 4));
    if (bf16_rows) {
      CK(cudaMalloc(&proj16[i], size_t(rows) * ld * sizeof(bf16)));
      CK(cudaMemset(proj16[i], 0, size_t(rows) * ld * sizeof(bf16)));
    } else {
      CK(cudaMalloc(&proj[i], size_t(rows) * ld * 4));
      CK(cudaMemset(proj[i], 0, size_t(rows) * ld * 4));
    }
  }
  float *cw, *al, *dt, *gw, *o, *yv, *z_f32 = nullptr;
  if (bf16_rows) {
    CK(cudaMalloc(&z_f32, size_t(rows) * vd * 4));
    CK(cudaMemset(z_f32, 0, size_t(rows) * vd * 4));
  }
  CK(cudaMalloc(&cw, size_t(C) * d.ck * 4));
  CK(cudaMemset(cw, 0, size_t(C) * d.ck * 4));
  CK(cudaMalloc(&al, d.nv * 4));
  CK(cudaMemset(al, 0, d.nv * 4));
  CK(cudaMalloc(&dt, d.nv * 4));
  CK(cudaMemset(dt, 0, d.nv * 4));
  CK(cudaMalloc(&gw, d.dv * 4));
  CK(cudaMemset(gw, 0, d.dv * 4));
  CK(cudaMalloc(&o, size_t(rows) * vd * 4));
  CK(cudaMalloc(&yv, size_t(rows) * vd * 4));
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  CK(cudaMemset(P, 0, sizeof(DevParams)));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < layers; ++i) body(i);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 10);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / layers;
  };
  auto bufs = [&](int i) {
    GdnBufs b = bf;
    b.base = B[i];
    return b;
  };
  auto run_conv = [&](int i) {
    if (bf16_rows) gdn_conv(proj16[i], ld, cw, W[i], w_stride, kSlotCur, kSlotCur, bufs(i), kSlotCur, P, rows, st);
    else gdn_conv(proj[i], ld, cw, W[i], w_stride, kSlotCur, kSlotCur, kSkipNever, bufs(i), kSlotCur, P, rows, st);
  };
  auto run_prep = [&](int i) {
    if (bf16_rows) gdn_prep(bufs(i), kSlotCur, proj16[i] + C + vd, proj16[i] + C + vd + d.nv, ld, al, dt, P, rows, st);
    else gdn_prep(bufs(i), kSlotCur, proj[i] + C + vd, proj[i] + C + vd + d.nv, ld, al, dt, P, rows, st);
  };
  auto run_gnorm = [&](int i) {
    if (bf16_rows) gdn_gated_norm(o, z_f32, vd, gw, 1e-6f, yv, rows, d, st);
    else gdn_gated_norm(o, proj[i] + C, ld, gw, 1e-6f, yv, rows, d, st);
  };
  const double conv = graph_us(run_conv);
  const double prep = graph_us(run_prep);
  const double recur =
      rows <= 1024 ? graph_us([&](int i) { gdn_recur(S[i], s_stride, kSlotCur, kSlotCur, bufs(i), kSlotCur, P, o, rows, nullptr, kSkipNever, st); }) : 0.0;
  const double gnorm = graph_us(run_gnorm);
  bool chunk_ok = true;
  const double chunked =
      graph_us([&](int i) { chunk_ok &= gdn_chunk(S[i], s_stride, kSlotCur, bufs(i), P, 0, o, rows, st); });
  std::printf("prefill, %d rows (%s), us per layer: conv %.1f | prep %.1f |", rows, bf16_rows ? "bf16" : "fp32", conv,
              prep);
  if (rows <= 1024) std::printf(" recurrence %.1f |", recur);
  std::printf(" gated norm %.1f | chunked %.1f\n", gnorm, chunked);
  // conv and prep in one kernel (gdn_conv_prep, what a prefill pass runs): the launcher's rows a block, then others
  // (the same bits at any).
  auto conv_prep = [&](int i, int r_step) {
    if (bf16_rows)
      return gdn_conv_prep(proj16[i], ld, proj16[i] + C + vd, proj16[i] + C + vd + d.nv, ld, cw, W[i], w_stride,
                           kSlotCur, kSlotCur, bufs(i), kSlotCur, al, dt, P, rows, st, -1, -1, r_step);
    return gdn_conv_prep(proj[i], ld, proj[i] + C + vd, proj[i] + C + vd + d.nv, ld, cw, W[i], w_stride, kSlotCur,
                         kSlotCur, bufs(i), kSlotCur, al, dt, P, rows, st, -1, -1, r_step);
  };
  bool fused_ok = true;
  const double fused = graph_us([&](int i) { fused_ok &= conv_prep(i, 0); });
  if (fused_ok) {
    std::printf("  conv+prep fused %.1f (conv + prep %.1f) | rows a block:", fused, conv + prep);
    for (const int r_step : {16, 32, 64, 128})
      std::printf(" %d %.1f", r_step, graph_us([&](int i) { conv_prep(i, r_step); }));
    std::printf("\n");
  }
  // The layer as a prefill pass runs it (each kernel reads what the one before wrote).
  auto layer = [&](int i, bool chunk, bool fuse) {
    if (!fuse || !conv_prep(i, 0)) {
      run_conv(i);
      run_prep(i);
    }
    if (!chunk || !gdn_chunk(S[i], s_stride, kSlotCur, bufs(i), P, 0, o, rows, st))
      gdn_recur(S[i], s_stride, kSlotCur, kSlotCur, bufs(i), kSlotCur, P, o, rows, nullptr, kSkipNever, st);
    run_gnorm(i);
  };
  const double chunk_layer = graph_us([&](int i) { layer(i, true, false); });
  const double fused_layer = graph_us([&](int i) { layer(i, true, true); });
  if (rows <= 1024) {
    const double seq_layer = graph_us([&](int i) { layer(i, false, false); });
    std::printf("  layer in order, us: row by row %.1f | chunked %.1f | chunked, conv+prep fused %.1f\n", seq_layer,
                chunk_layer, fused_layer);
  } else {
    std::printf("  layer in order, us: chunked %.1f | chunked, conv+prep fused %.1f (%.1f us saved)\n", chunk_layer,
                fused_layer, chunk_layer - fused_layer);
  }
  for (int i = 0; i < layers; ++i) {
    cudaFree(S[i]);
    cudaFree(W[i]);
    cudaFree(B[i]);
    if (bf16_rows) cudaFree(proj16[i]);
    else cudaFree(proj[i]);
  }
  cudaFree(cw);
  cudaFree(al);
  cudaFree(dt);
  cudaFree(gw);
  cudaFree(o);
  cudaFree(yv);
  if (z_f32) cudaFree(z_f32);
  cudaFree(P);
  cudaStreamDestroy(st);
}

// The prefill GEMM's configurations (gemm_tc cfg) by shape and rows, TFLOPS, bf16 and NVFP4 weights, then the
// default's choice (auto: the GPU table's rule for the shape, else tc_auto_config's); "-" for kTcTma where
// gemm_tc_tma's kernels do not run (NVFP4 weights, a device without them: it would time configuration 1's tile).
// Each call includes the float32 -> bf16 rounding of the activations (k_to_bf16), which a prefill pass mostly leaves
// to the producer kernels (gemm_tc_staged): the trace of a real pass shows the GEMM alone (bench/trace).
// cuda_bench tc [NxK ...] [ROWS ...]: the shapes given (kShapes unless any) at the rows given (32..2048 unless any).
void bench_tc(int argc, char** argv) {
  header();
  std::vector<Shape> shapes;
  std::vector<int> rows_list;
  bool usage = false;
  for (int i = 2; i < argc; ++i) {
    int n = 0, k = 0;
    if (std::sscanf(argv[i], "%dx%d", &n, &k) == 2) {
      shapes.push_back({argv[i], n, k});
      usage |= n < 1 || k < 32 || k % 32 != 0;
    } else {
      rows_list.push_back(std::atoi(argv[i]));
      usage |= rows_list.back() < 17;
    }
  }
  if (usage) {
    std::printf("usage: cuda_bench tc [NxK ...] [ROWS ...]  (K %% 32 == 0, ROWS >= 17)\n");
    std::exit(2);
  }
  if (shapes.empty())
    for (const auto& s : kShapes)
      if (s.N != 248320) shapes.push_back(s);
  if (rows_list.empty()) rows_list = {32, 64, 128, 256, 512, 1024, 2048};
  const int most = *std::max_element(rows_list.begin(), rows_list.end());
  int k_most = 0;
  for (const auto& s : shapes) k_most = std::max(k_most, s.K);
  if (!bench_scratch_reserve(most, k_most)) std::exit(2);  // any rows: the scratch grows to them
  std::printf("prefill GEMM TFLOPS per configuration, then the default's (bf16 | nvfp4), random weights and "
              "activations\n");
  for (const auto& s : shapes) {
    Weights W(s, true);
    const size_t qb = size_t(s.N) * s.K / 2, sb = size_t(s.N) * s.K / 16;
    uint8_t *q, *sc;
    float *rs, *x, *y;
    CK(cudaMalloc(&q, qb));
    k_fill<<<1024, 256>>>(q, qb, 7u, 0, 0);
    CK(cudaMalloc(&sc, sb));
    k_fill<<<1024, 256>>>(sc, sb, 13u, 0x28, 0x18);  // e4m3 scales around 0.125 .. 1
    CK(cudaMalloc(&rs, size_t(s.N) * 4));
    k_fill_f<<<64, 256>>>(rs, size_t(s.N), 17u, 0.01f, 0.01f);
    CK(cudaMalloc(&x, size_t(most) * s.K * 4));
    k_fill_f<<<1024, 256>>>(x, size_t(most) * s.K, 19u, -2.f, 4.f);
    CK(cudaMalloc(&y, size_t(most) * s.N * 4));
    for (int rows : rows_list) {
      std::printf("%-14s r%-5d", s.name, rows);
      const double tf = 2.0 * rows * s.N * s.K / 1e12;
      for (int fp4 = 0; fp4 < 2; ++fp4) {
        for (int c = 0; c <= kTcConfigs; ++c) {  // the default's (cfg -1) last
          const int cfg = c < kTcConfigs ? c : -1;
          if (cfg == kTcTma && (fp4 || !gemm_tc_tma_supported())) {
            std::printf(" cfg%d     -", cfg);
            continue;
          }
          const double ms = time_ms([&] {
            if (fp4) gemm_fp4_tc(x, s.K, q, sc, rs, s.N, s.K, y, s.N, rows, true, BL(0), cfg);
            else gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, true, BL(0), cfg);
          }, 10);
          if (cfg >= 0) std::printf(" cfg%d %5.1f", cfg, tf / (ms / 1e3));
          else std::printf(" auto %5.1f", tf / (ms / 1e3));
        }
        std::printf(fp4 ? "\n" : "  |");
      }
    }
    cudaFree(q);
    cudaFree(sc);
    cudaFree(rs);
    cudaFree(x);
    cudaFree(y);
  }
}

// The prefill GEMM's configurations on Gemma 4's dense shapes at the row counts of short prompts
// (`cuda_bench tcg [ROWS...]`): us a call and the weights' GB/s, bf16 weights; auto: the default's choice; "-" for
// kTcTma where gemm_tc_tma's kernels do not run.
void bench_tcg(int argc, char** argv) {
  header();
  const Shape shapes[] = {{"12B qkv", 8192, 3840},    {"12B o", 3840, 4096},     {"12B gate|up", 30720, 3840},
                          {"12B down", 3840, 15360},  {"31B qkv", 16384, 5376},  {"31B o", 5376, 8192},
                          {"31B gate|up", 43008, 5376}, {"31B down", 5376, 21504}, {"E4B qkv", 3072, 2560},
                          {"E4B gate|up", 20480, 2560}, {"E4B down", 2560, 10240}, {"E2B gate|up", 12288, 1536},
                          {"E2B down", 1536, 6144}};
  std::vector<int> rows_list;
  for (int i = 2; i < argc; ++i) rows_list.push_back(std::atoi(argv[i]));
  if (rows_list.empty()) rows_list = {24, 48, 64, 96, 128, 160, 192, 256};
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  int max_k = 0;
  for (const auto& s : shapes) max_k = std::max(max_k, s.K);
  if (*std::min_element(rows_list.begin(), rows_list.end()) < 1) {
    std::printf("usage: cuda_bench tcg [ROWS...]  (ROWS >= 1)\n");
    std::exit(2);
  }
  if (!bench_scratch_reserve(max_rows, max_k)) std::exit(2);  // any rows: the scratch grows to them
  std::printf("us a call (GB/s of weights): auto, then cfg 0..%d\n", kTcConfigs - 1);
  for (const auto& s : shapes) {
    Weights W(s, true);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * s.K * 4));
    k_fill_f<<<1024, 256>>>(x, size_t(max_rows) * s.K, 19u, -2.f, 4.f);
    CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : rows_list) {
      std::printf("%-12s r%-4d", s.name, rows);
      for (int c = -1; c < kTcConfigs; ++c) {
        if (c == kTcTma && !gemm_tc_tma_supported()) {  // it would time configuration 1's tile
          std::printf(" %13s", "-");
          continue;
        }
        const double ms =
            time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0), c); }, 20);
        std::printf(" %s%7.1f(%4.0f)", c < 0 ? "auto" : "", ms * 1e3, gb / (ms / 1e3));
      }
      std::printf("\n");
    }
    cudaFree(x);
    cudaFree(y);
  }
}

// NVFP4 prefill GEMMs: bf16 activations on bf16 tensor cores (gemm_fp4_tc,
// configuration 0, the one used) against NVFP4 activations on FP4 tensor
// cores (quantize_rows_nvfp4 + gemm_w4a4), TFLOPS.
// cuda_bench w4a4 [ROWS,ROWS,...]: each shape at those rows (512, 1024, 2048, 4096 unless given; any rows), the clocks
// settled on the first shape first; the quantization's us alone (quantize_rows_nvfp4) beside the GEMMs.
void bench_w4a4(const char* rows_arg) {
  header();
  if (!gemm_w4a4_supported()) {
    std::printf("no W4A4 GEMM on this device or build\n");
    return;
  }
  std::vector<int> row_list = {512, 1024, 2048, 4096};
  if (rows_arg) {
    row_list.clear();
    for (const char* p = rows_arg; *p;) {
      const int r = std::atoi(p);
      if (r >= 1) row_list.push_back(r);
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  }
  if (row_list.empty()) {
    std::printf("usage: cuda_bench w4a4 [ROWS,ROWS,...]  (ROWS >= 1)\n");
    std::exit(2);
  }
  std::printf("NVFP4 prefill GEMM TFLOPS: bf16 activations | W4A4 with quantization (the engine's tiles) | W4A4 GEMM alone"
              " | quantization us\n");
  bool warmed = false;
  const Shape shapes[] = {{"gdn in", 12352, 2560},      {"attn in", 10240, 2560},     {"mlp gate|up", 18432, 2560},
                          {"mlp down", 2560, 9216},      {"out", 2560, 4096},          {"27B gdn in", 16480, 5120},
                          {"27B attn in", 14336, 5120},  {"27B gate|up", 34816, 5120}, {"27B down", 5120, 17408},
                          {"27B out", 5120, 6144}};
  // The buffers hold the most rows asked, and the rows the clocks come up at at least.
  constexpr int kWarmRows = 4096;
  const int buf_rows = std::max(kWarmRows, *std::max_element(row_list.begin(), row_list.end()));
  // The bf16 path stages its rows in the scratch: grown to the most rows asked of the longest K, or, where the device
  // has not the memory for that, timed at the rows of a shape the scratch holds.
  int max_k = 0;
  for (const auto& sh : shapes) max_k = std::max(max_k, sh.K);
  bench_scratch_reserve(*std::max_element(row_list.begin(), row_list.end()), max_k);
  for (const auto& sh : shapes) {
    const size_t qb = size_t(sh.N) * sh.K / 2, sb = size_t(sh.N) * sh.K / 16;
    uint8_t *q, *sc, *aq, *as;
    float *rs, *x, *y, *ainv;
    CK(cudaMalloc(&q, qb));
    CK(cudaMemset(q, 0x37, qb));
    CK(cudaMalloc(&sc, sb));
    CK(cudaMemset(sc, 0x38, sb));
    CK(cudaMalloc(&rs, size_t(sh.N) * 4));
    CK(cudaMemset(rs, 0, size_t(sh.N) * 4));
    CK(cudaMalloc(&x, size_t(buf_rows) * sh.K * 4));
    CK(cudaMemset(x, 0x3f, size_t(buf_rows) * sh.K * 4));  // 0.747 each
    CK(cudaMalloc(&aq, size_t(buf_rows) * sh.K / 2));
    CK(cudaMalloc(&as, size_t(buf_rows) * sh.K / 16));
    CK(cudaMalloc(&ainv, size_t(buf_rows) * 4));
    CK(cudaMalloc(&y, size_t(buf_rows) * sh.N * 4));
    if (!warmed) {  // the clocks up before the first timing
      for (int i = 0; i < 200; ++i) gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, kWarmRows, true, 0);
      CK(cudaDeviceSynchronize());
      warmed = true;
    }
    for (int rows : row_list) {
      const double tf = 2.0 * rows * sh.N * sh.K / 1e12;
      const double a = size_t(rows) * sh.K <= g_bench_scratch.abuf_cap ? time_ms([&] {
        gemm_fp4_tc(x, sh.K, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, BL(0), 0);
      }, 10) : 1e30;
      const double b = time_ms([&] {
        quantize_rows_nvfp4(x, sh.K, rows, sh.K, aq, as, ainv, 0);
        gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, 0,
                  gemm_w4a4_cfg(g_bench_opts.tuning, rows, sh.K));
      }, 10);
      std::printf("%-12s r%-5d %6.1f | %6.1f |", sh.name, rows, tf / (a / 1e3), tf / (b / 1e3));
      for (int cfg = 0; cfg < 5; ++cfg) {
        const double c = time_ms([&] { gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, 0, cfg); }, 10);
        std::printf(" cfg%d %6.1f", cfg, tf / (c / 1e3));
      }
      const double qt = time_ms([&] { quantize_rows_nvfp4(x, sh.K, rows, sh.K, aq, as, ainv, 0); }, 10);
      std::printf(" | q %5.1f us  (%.0f -> %.0f us)\n", qt * 1e3, a * 1e3, b * 1e3);
    }
    for (void* p : {(void*)q, (void*)sc, (void*)rs, (void*)x, (void*)aq, (void*)as, (void*)ainv, (void*)y})
      cudaFree(p);
  }
}

// cuda_bench w4a4glu [ROWS,ROWS,...]: the NVFP4 gate|up GEMM with its activation in the epilogue (gemm_glu_staged's
// W4A4 path) in each tile configuration, us, at those rows (short passes by default; at most 4096).
void bench_w4a4_glu(const char* rows_arg) {
  header();
  if (!gemm_w4a4_supported()) {
    std::printf("no W4A4 GEMM on this device or build\n");
    return;
  }
  std::vector<int> row_list = {17, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 1024};
  if (rows_arg) {
    row_list.clear();
    for (const char* p = rows_arg; *p;) {
      const int r = std::atoi(p);
      if (r >= 1 && r <= 4096) row_list.push_back(r);
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  }
  constexpr int kMaxRows = 4096;
  const Shape shapes[] = {{"4B gate|up", 18432, 2560}, {"27B gate|up", 34816, 5120}, {"Muse gate|up", 39936, 6656}};
  for (const auto& sh : shapes) {
    const size_t qb = size_t(sh.N) * sh.K / 2, sb = size_t(sh.N) * sh.K / 16;
    uint8_t *q, *sc, *aq, *as;
    float *rs, *ainv, *amax;
    bf16* glu;
    CK(cudaMalloc(&q, qb));
    CK(cudaMemset(q, 0x37, qb));
    CK(cudaMalloc(&sc, sb));
    CK(cudaMemset(sc, 0x38, sb));
    CK(cudaMalloc(&rs, size_t(sh.N) * 4));
    CK(cudaMemset(rs, 0, size_t(sh.N) * 4));
    CK(cudaMalloc(&aq, size_t(kMaxRows) * sh.K / 2));
    CK(cudaMemset(aq, 0x25, size_t(kMaxRows) * sh.K / 2));
    CK(cudaMalloc(&as, size_t(kMaxRows) * sh.K / 16));
    CK(cudaMemset(as, 0x38, size_t(kMaxRows) * sh.K / 16));
    CK(cudaMalloc(&ainv, kMaxRows * 4));
    CK(cudaMemset(ainv, 0, kMaxRows * 4));
    CK(cudaMalloc(&amax, kMaxRows * 4));
    CK(cudaMalloc(&glu, size_t(kMaxRows) * (sh.N / 2) * sizeof(bf16)));
    auto run = [&](int rows, int cfg) {
      gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, nullptr, sh.N, rows, false, 0, cfg, glu, amax);
    };
    for (int i = 0; i < 100; ++i) run(1024, 4);  // the clocks up before the first timing
    CK(cudaDeviceSynchronize());
    for (int rows : row_list) {
      std::printf("%-12s r%-5d", sh.name, rows);
      for (int cfg : {0, 2, 3, 4}) std::printf(" cfg%d %7.1f us", cfg, time_ms([&] { run(rows, cfg); }, 20) * 1e3);
      std::printf("\n");
    }
    for (void* p : {(void*)q, (void*)sc, (void*)rs, (void*)aq, (void*)as, (void*)ainv, (void*)amax, (void*)glu})
      cudaFree(p);
  }
}

// Reads n 16-byte words and keeps a value that depends on all of them (the read ceiling).
__global__ void k_read(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned a = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcs(p + i);
    a ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (a == 0x9e3779b9u) *sink = a;
}

// The decode GEMMs as a round runs them (NVFP4, input already split, one
// row), each shape as a CUDA graph of 24 calls on rotating weights, against a
// streaming read of the same bytes in a graph: what a call costs beyond its
// bytes.
void bench_decode() {
  header();
  struct D {
    const char* name;
    int N, K;
  };
  const D shapes[] = {{"gdn in", 12352, 2560},      {"attn in", 10240, 2560},     {"mlp gate|up", 18432, 2560},
                      {"mlp down", 2560, 9216},      {"out", 2560, 4096},          {"27B gdn in", 16480, 5120},
                      {"27B attn in", 14336, 5120},  {"27B gate|up", 34816, 5120}, {"27B down", 5120, 17408},
                      {"27B out", 5120, 6144}};
  const int calls = 24;
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  unsigned* sink;
  CK(cudaMalloc(&sink, 4));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  std::printf("us per call (graph of %d), rows 1     |  GEMM    GB/s |  read    GB/s | GEMM - read\n", calls);
  for (const auto& d : shapes) {
    const size_t qb = size_t(d.N) * d.K / 2, sb = size_t(d.N) * d.K / 16;
    std::vector<uint8_t*> Q(calls), S(calls);
    for (int i = 0; i < calls; ++i) {
      CK(cudaMalloc(&Q[i], qb + sb));
      CK(cudaMemset(Q[i], 0x11, qb));
      S[i] = Q[i] + qb;
      CK(cudaMemset(S[i], 0x38, sb));
    }
    float *rs, *y;
    CK(cudaMalloc(&rs, size_t(d.N) * 4));
    CK(cudaMemset(rs, 0, size_t(d.N) * 4));
    CK(cudaMalloc(&y, size_t(16) * d.N * 4));
    const double gemm = graph_us([&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_presplit(Q[i], S[i], rs, d.N, d.K, y, d.N, 1, true, BL(st));
    });
    const double read = graph_us([&] {
      for (int i = 0; i < calls; ++i)
        k_read<<<sms * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(Q[i]), (qb + sb) / 16, sink);
    });
    const double gb = double(qb + sb) / 1e3;  // bytes / 1e3 / us = GB/s
    std::printf("%-12s %6d x %5d %5.1f MB | %5.1f %5.0f  | %5.1f %5.0f  | %+5.1f\n", d.name, d.N, d.K,
                (qb + sb) / 1e6, gemm, gb / gemm, read, gb / read, gemm - read);
    for (auto* q : Q) cudaFree(q);
    cudaFree(rs);
    cudaFree(y);
  }
  cudaFree(sink);
}

// Every NVFP4 configuration of one shape as decoding runs it: a graph of 24 calls on rotating weights (copies of
// 768 MB together, at least two, so none stays in L2), launched as the engine launches them on this GPU (its tuning
// table's options: programmatic dependent launch on the RTX 5090 and RTX 5070 Ti), rows 1, 2, 4, 8, 12, 16: GB/s.
//   cuda_bench fp4cfgs N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]
// cfgs, rows: only those configurations and row counts.  hold: each configuration and row count for SECONDS of graphs
// back to back instead (the clocks a long decode settles at under the board's power limit): us a call over the last
// three quarters of it, GB/s, and NVML's mean and lowest SM clock and mean board power over them.
void bench_fp4cfgs(int argc, char** argv) {
  header();
  auto usage = [] {
    std::printf("usage: cuda_bench fp4cfgs N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]  (K %% 64 == 0; rows "
                "1..16)\n");
  };
  if (argc < 4) return usage();
  const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), calls = 24;
  std::vector<int> rows_list = {1, 2, 4, 8, 12, 16}, only;
  double hold = 0;
  auto ints = [](const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
      char* e;
      v.push_back(int(std::strtol(p, &e, 10)));
      p = *e ? e + 1 : e;
    }
    return v;
  };
  for (int a = 4; a < argc; ++a) {
    const std::string arg = argv[a];
    if (arg.rfind("cfgs=", 0) == 0) only = ints(argv[a] + 5);
    else if (arg.rfind("rows=", 0) == 0) rows_list = ints(argv[a] + 5);
    else if (arg.rfind("hold=", 0) == 0) hold = std::atof(argv[a] + 5);
    else return usage();
  }
  if (N < 1 || K < 64 || K % 64 || rows_list.empty()) return usage();
  for (int rows : rows_list)
    if (rows < 1 || rows > 16) return usage();
  // The staged input: the scratch's planes, 16 rows of K (any K: the scratch grows to it); and the split
  // configurations' partial sums (fp4_parts), as a round set holds them where its table names one.
  size_t parts = 0;
  for (int c = 0; c < kFp4ConfigCount; ++c)
    if (K % kFp4Configs[c].span == 0 && (only.empty() || std::find(only.begin(), only.end(), c) != only.end()))
      parts = std::max(parts, gemm_fp4_tma_split_floats(N, 16, kFp4Configs[c]));
  if (!bench_scratch_reserve(16, K, parts)) std::exit(2);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  const int copies = int(std::clamp<size_t>((768ull << 20) / (qb + sb) + 1, 2, calls));
  std::vector<uint8_t*> Q(copies), S(copies);
  for (int i = 0; i < copies; ++i) {
    CK(cudaMalloc(&Q[i], qb + sb));
    CK(cudaMemset(Q[i], 0x11, qb));
    S[i] = Q[i] + qb;
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs, *x, *y;
  CK(cudaMalloc(&rs, size_t(N) * 4));
  CK(cudaMemset(rs, 0, size_t(N) * 4));
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  CK(cudaMemset(x, 0, size_t(16) * K * 4));
  CK(cudaMalloc(&y, size_t(16) * N * 4));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);  // time_ms's events are on stream 0
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  // `hold` seconds of the graph back to back, three in flight: us a call over the last three quarters, and NVML's
  // SM clock (mean, lowest) and board power (mean) sampled every 50 ms over them.
  auto held = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t ev[3], t0, t1;
    for (auto& e : ev) CK(cudaEventCreate(&e));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    auto since = [&] { return std::chrono::duration<double>(clock::now() - start).count(); };
    long launched = 0, window_from = -1;
    double mhz_sum = 0, w_sum = 0, next_sample = 0;
    unsigned mhz_min = ~0u;
    int samples = 0;
    while (since() < hold) {
      if (launched >= 3) CK(cudaEventSynchronize(ev[launched % 3]));
      CK(cudaGraphLaunch(ge, st));
      CK(cudaEventRecord(ev[launched % 3], st));
      ++launched;
      const double now = since();
      if (window_from < 0 && now >= hold / 4) {
        CK(cudaEventRecord(t0, st));
        window_from = launched;
      }
      if (window_from >= 0 && now >= next_sample) {
        unsigned mhz;
        double w;
        if (gpu_clock_power(&mhz, &w)) mhz_sum += mhz, w_sum += w, mhz_min = std::min(mhz_min, mhz), ++samples;
        next_sample = now + 0.05;
      }
    }
    CK(cudaEventRecord(t1, st));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    if (window_from >= 0) CK(cudaEventElapsedTime(&ms, t0, t1));
    for (auto& e : ev) cudaEventDestroy(e);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    struct Held {
      double us, mhz, mhz_min, watts;
    };
    const long graphs = window_from >= 0 ? launched - window_from : 0;
    return Held{graphs ? ms * 1e3 / (double(graphs) * calls) : 0.0, samples ? mhz_sum / samples : 0.0,
                samples ? double(mhz_min) : 0.0, samples ? w_sum / samples : 0.0};
  };
  const double gb = double(qb + sb) / 1e3;
  std::printf("%d x %d (%.1f MB, %d copies), GB/s by rows; span chunks nt warps unroll bn cw stages split wa\n", N, K,
              (qb + sb) / 1e6, copies);
  for (int c = 0; c < kFp4ConfigCount; ++c) {
    const Fp4Config& f = kFp4Configs[c];
    if (K % f.span || (!only.empty() && std::find(only.begin(), only.end(), c) == only.end())) continue;
    auto body = [&](int rows) {
      return [&, rows] {
        for (int i = 0; i < calls; ++i)  // staged input
          gemm_fp4_skinny_cfg(c, nullptr, K, Q[i % copies], S[i % copies], rs, N, K, y, N, rows, false, BL(st));
      };
    };
    const auto keys = [&] {
      std::printf("cfg %2d: %3d %2d %d %2d %d %3d %d %d %d %d |", c, f.span, f.chunks, f.nt, f.warps, f.unroll, f.bn,
                  f.cw, f.stages, f.split, f.wa);
    };
    if (hold > 0) {
      for (int rows : rows_list) {
        const auto h = held(body(rows));
        CK(cudaGetLastError());
        keys();
        std::printf(" r%-2d %8.1f us %5.0f GB/s  SM %4.0f MHz (lowest %4.0f)  %5.1f W\n", rows, h.us,
                    h.us > 0 ? gb / h.us : 0.0, h.mhz, h.mhz_min, h.watts);
        std::fflush(stdout);
      }
      continue;
    }
    keys();
    for (int rows : rows_list) {
      const double us = graph_us(body(rows));
      CK(cudaGetLastError());
      std::printf(" r%-2d %5.0f", rows, gb / us);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  for (auto* q : Q) cudaFree(q);
  cudaFree(rs);
  cudaFree(x);
  cudaFree(y);
}

// A round's NVFP4 GEMM of many rows (gemm_fp4_rows: up to four 16-row tiles a weight decode, phase 2 of tree rounds)
// against 16 rows at a time, as decoding runs them (a graph of 24 calls on rotating weights): us a call and GB/s of
// weights.  cuda_bench fp4rows N K
void bench_fp4rows(int argc, char** argv) {
  header();
  const int N = argc > 3 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0, calls = 24;
  if (N < 1 || K < 64 || K % 64) {
    std::printf("usage: cuda_bench fp4rows N K  (K %% 64 == 0: gemm_fp4's 1..16-row path)\n");
    return;
  }
  // Up to 64 rows staged at once (gemm_fp4_rows), 16 at a time otherwise (any K: the scratch grows to it).
  if (!bench_scratch_reserve(64, K)) std::exit(2);
  cudaStream_t st;  // captured on, launched on stream 0 (time_ms's events)
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  std::vector<uint8_t*> Q(calls), S(calls);
  for (int i = 0; i < calls; ++i) {
    CK(cudaMalloc(&Q[i], qb + sb));
    CK(cudaMemset(Q[i], 0x11, qb));
    S[i] = Q[i] + qb;
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs, *x, *y;
  CK(cudaMalloc(&rs, size_t(N) * 4));
  CK(cudaMemset(rs, 0, size_t(N) * 4));
  CK(cudaMalloc(&x, size_t(64) * K * 4));
  CK(cudaMemset(x, 0, size_t(64) * K * 4));
  CK(cudaMalloc(&y, size_t(64) * N * 4));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  const double gb = double(qb + sb) / 1e3;
  std::printf("%d x %d (%.1f MB): us a call (GB/s of weights)\n", N, K, (qb + sb) / 1e6);
  // W4A4 (NVFP4 activations on the FP4 tensor cores, sm_120a): the rows quantized, then the GEMM
  uint8_t *aq = nullptr, *as = nullptr;
  float* ainv = nullptr;
  const bool w4a4 = gemm_w4a4_supported();
  if (w4a4) {
    CK(cudaMalloc(&aq, size_t(64) * K / 2));
    CK(cudaMalloc(&as, size_t(64) * K / 16));
    CK(cudaMalloc(&ainv, 64 * 4));
  }
  std::printf("rows | many rows       | 16 at a time    | W4A4 (rows in 4 bits)\n");
  for (int rows : {1, 16, 24, 32, 40, 48, 64}) {
    const double many = graph_us([&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_rows(x, K, Q[i], S[i], rs, N, K, y, N, rows, false, BL(st));
    });
    const double slices = graph_us([&] {
      for (int i = 0; i < calls; ++i)
        for (int r0 = 0; r0 < rows; r0 += 16)
          gemm_fp4(x + size_t(r0) * K, K, Q[i], S[i], rs, N, K, y + size_t(r0) * N, N, std::min(16, rows - r0), false,
                   BL(st));
    });
    const double a4 = !w4a4 ? 0.0 : graph_us([&] {
      for (int i = 0; i < calls; ++i) {
        quantize_rows_nvfp4(x, K, rows, K, aq, as, ainv, st);
        gemm_w4a4(aq, as, ainv, Q[i], S[i], rs, N, K, y, N, rows, false, st);
      }
    });
    CK(cudaGetLastError());
    std::printf("%4d | %7.1f (%5.0f) | %7.1f (%5.0f) | %7.1f (%5.0f)\n", rows, many, gb / many, slices, gb / slices, a4,
                a4 > 0 ? gb / a4 : 0.0);
    std::fflush(stdout);
  }
  for (void* p : {(void*)aq, (void*)as, (void*)ainv}) cudaFree(p);
  for (auto* q : Q) cudaFree(q);
  cudaFree(rs);
  cudaFree(x);
  cudaFree(y);
}

// Decode attention (one row, Qwen3.5-4B: 16 query heads, 4 KV heads, head dim
// 256, 32 key splits) over 8 layers' caches in a graph, by context length,
// against a streaming read of the same K/V bytes.
// cuda_bench attn [NH [SPLITS [CTX [NKV HD]]]]: NH query heads over NKV KV heads of HD (4 of 256 by default; 16:
// Qwen3.5-4B, 24: Qwen3.8-27B; Gemma 4's global layers 32 4 512 (31B), 16 2 512 (26B-A4B), 8 1 512 (E2B)), SPLITS the
// partials' slots (32; rounds run 64, kRoundSplits); CTX: only the short-context part, 1 row at that context (its last
// launch is the one a profiler takes).  Long contexts (to 200K) on 2 layers' caches.
void bench_attn(int nh, int splits, int only_ctx, int nkv, int hd) {
  header();
  // FLYX_BENCH_ROWS_MMA=0: rounds' rows on the float32 kernels (head dim 512: the per-head one) at every length
  if (const char* e = std::getenv("FLYX_BENCH_ROWS_MMA")) g_bench_opts.rows_mma = std::string(e) != "0";
  // FLYX_BENCH_WINDOW=W: the short contexts' rows over their last W keys alone (a sliding-window layer's)
  const int window = std::getenv("FLYX_BENCH_WINDOW") ? std::atoi(std::getenv("FLYX_BENCH_WINDOW")) : 0;
  // FLYX_BENCH_FLUSH=0: the short contexts' caches left in L2 (no write between the layers)
  const bool flushes = !std::getenv("FLYX_BENCH_FLUSH") || std::atoi(std::getenv("FLYX_BENCH_FLUSH")) != 0;
  flyx::kv_storage::KvFormat kv_fmt = flyx::kv_storage::KvFormat::binary16;
  if (const char* e = std::getenv("FLYX_BENCH_KV")) {
    const std::string v = e;
    if (v == "fp8") kv_fmt = flyx::kv_storage::KvFormat::fp8;
    else if (v == "nvfp4") kv_fmt = flyx::kv_storage::KvFormat::nvfp4;
    else if (v != "16" && v != "fp16") {
      std::fprintf(stderr, "FLYX_BENCH_KV: expected 16, fp8, or nvfp4 (got %s)\n", e);
      std::exit(2);
    }
  }
  const bool kv_scaled = kv_fmt != flyx::kv_storage::KvFormat::binary16;
  const size_t kv_row = size_t(flyx::kv_storage::row_bytes(nkv, hd, kv_fmt));
  const char* kv_label = kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? "nvfp4"
                         : kv_fmt == flyx::kv_storage::KvFormat::fp8 ? "fp8"
                                                                     : "binary16";
  const int layers = 8;
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  unsigned* sink;
  CK(cudaMalloc(&sink, 4));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  float *q, *out, *part;
  CK(cudaMalloc(&q, size_t(nh) * hd * 4));
  CK(cudaMemset(q, 0, size_t(nh) * hd * 4));
  CK(cudaMalloc(&out, size_t(nh) * hd * 4));
  CK(cudaMalloc(&part, attention_partial_floats(1, nh, hd, splits) * 4));
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 20);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / layers;
  };
  std::printf("decode attention (%s), us per layer (graph of %d) | K/V MB | attention GB/s | read GB/s\n", kv_label,
              layers);
  for (int ctx : {1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000}) {
    if (only_ctx) break;
    const size_t plane_bytes = size_t(ctx) * kv_row;
    const size_t sc_bytes = kv_scaled ? size_t(ctx) * size_t(nkv) * sizeof(float) : 0;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (4 * (plane_bytes + sc_bytes) > free_b) break;  // two layers' K and V
    const int ls = ctx > 32768 ? 2 : layers;
    std::vector<uint8_t*> K(ls), V(ls);
    std::vector<float*> Ks(ls, nullptr), Vs(ls, nullptr);
    std::vector<KvRef> refs(ls);
    for (int i = 0; i < ls; ++i) {
      CK(cudaMalloc(&K[i], plane_bytes));
      CK(cudaMemset(K[i], kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? 0x38 : 0, plane_bytes));
      CK(cudaMalloc(&V[i], plane_bytes));
      CK(cudaMemset(V[i], kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? 0x38 : 0, plane_bytes));
      if (kv_scaled) {
        CK(cudaMalloc(&Ks[i], sc_bytes));
        k_fill_f<<<64, 256>>>(Ks[i], size_t(ctx) * nkv, 19u + i, 0.01f, 0.02f);
        CK(cudaMalloc(&Vs[i], sc_bytes));
        k_fill_f<<<64, 256>>>(Vs[i], size_t(ctx) * nkv, 23u + i, 0.01f, 0.02f);
      }
      refs[i] = KvRef{K[i], V[i], Ks[i], Vs[i]};
      refs[i].fmt = kv_fmt;
    }
    DevParams hp{};
    hp.position = ctx - 1;  // the row at position ctx - 1 sees ctx keys
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    const double att = graph_us([&] {
      for (int i = 0; i < layers; ++i)
        attention(q, refs[i % ls], nh, nkv, hd, 1, true, 0, 0.0625f, P, nullptr, 0, out, nh * hd, part, splits,
                  BL(st), 0);
    });
    const double rd = graph_us([&] {
      for (int i = 0; i < layers; ++i) {
        k_read<<<sms * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(K[i % ls]), plane_bytes / 16, sink);
        k_read<<<sms * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(V[i % ls]), plane_bytes / 16, sink);
      }
    });
    const double mb = 2.0 * double(plane_bytes + sc_bytes) / 1e6;
    std::printf("  ctx %6d | %7.1f us | %7.1f | %5.0f | %5.0f\n", ctx, att, mb, mb * 1e3 / att, mb * 1e3 / rd);
    for (int i = 0; i < ls; ++i) {
      cudaFree(K[i]);
      cudaFree(V[i]);
      if (Ks[i]) cudaFree(Ks[i]);
      if (Vs[i]) cudaFree(Vs[i]);
    }
  }
  // Short contexts as decoding meets them: the cache comes from DRAM (a 96 MB
  // write before each layer evicts the 48 MB L2, as the weights do in a
  // round); us per layer = (write + attention) - write alone.  Rows 1 (plain
  // decoding) and 4 (a verification round).
  void* flush;
  const size_t flush_bytes = size_t(96) << 20;
  CK(cudaMalloc(&flush, flush_bytes));
  float* q4;
  CK(cudaMalloc(&q4, size_t(4) * nh * hd * 4));
  k_fill_f<<<256, 256>>>(q4, size_t(4) * nh * hd, 29u, -1.f, 2.f);
  float* out4;
  CK(cudaMalloc(&out4, size_t(4) * nh * hd * 4));
  float* part4;
  CK(cudaMalloc(&part4, attention_partial_floats(4, nh, hd, splits) * 4));
  std::printf("short contexts (%s), cache from DRAM: us per layer, rows 1 | rows 4\n", kv_label);
  for (int ctx : {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}) {
    if (only_ctx) ctx = only_ctx;
    const size_t n = size_t(ctx) * nkv * hd;
    const size_t plane_bytes = size_t(ctx) * kv_row;
    const size_t sc_bytes = kv_scaled ? size_t(ctx) * size_t(nkv) * sizeof(float) : 0;
    std::vector<uint8_t*> K(layers), V(layers);
    std::vector<float*> Ks(layers, nullptr), Vs(layers, nullptr);
    std::vector<KvRef> refs(layers);
    for (int i = 0; i < layers; ++i) {
      CK(cudaMalloc(&K[i], plane_bytes));
      CK(cudaMalloc(&V[i], plane_bytes));
      if (kv_fmt == flyx::kv_storage::KvFormat::binary16) {
        k_fill_kv<<<256, 256>>>(reinterpret_cast<kv16*>(K[i]), n, 31u + i, -1.f, 2.f);
        k_fill_kv<<<256, 256>>>(reinterpret_cast<kv16*>(V[i]), n, 37u + i, -1.f, 2.f);
      } else {
        k_fill<<<256, 256>>>(K[i], plane_bytes, 31u + i, 0x20, 0x40);
        k_fill<<<256, 256>>>(V[i], plane_bytes, 37u + i, 0x20, 0x40);
        CK(cudaMalloc(&Ks[i], sc_bytes));
        k_fill_f<<<64, 256>>>(Ks[i], size_t(ctx) * nkv, 41u + i, 0.01f, 0.02f);
        CK(cudaMalloc(&Vs[i], sc_bytes));
        k_fill_f<<<64, 256>>>(Vs[i], size_t(ctx) * nkv, 43u + i, 0.01f, 0.02f);
      }
      refs[i] = KvRef{K[i], V[i], Ks[i], Vs[i]};
      refs[i].fmt = kv_fmt;
    }
    DevParams hp{};
    hp.position = ctx - 4;  // rows 4: the last row sees ctx keys
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    const double base = !flushes ? 0. : graph_us([&] {
      for (int i = 0; i < layers; ++i) CK(cudaMemsetAsync(flush, i, flush_bytes, st));
    });
    std::printf("  ctx %5d |", ctx);
    for (int rows : {1, 4}) {
      if (only_ctx && rows != 1) break;
      const double t = graph_us([&] {
        for (int i = 0; i < layers; ++i) {
          if (flushes) CK(cudaMemsetAsync(flush, i, flush_bytes, st));
          attention(q4, refs[i], nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out4, nh * hd, part4, splits,
                    BL(st), 0, window);
        }
      });
      std::printf(" %6.1f us", t - base);
    }
    std::printf("\n");
    if (only_ctx) {  // the outputs' FNV-1a hash (rows 1 and 4 on the first layer's cache): builds compare their bits
      std::printf("  checksum");
      for (int rows : {1, 4}) {
        attention(q4, refs[0], nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out4, nh * hd, part4, splits,
                  BL(st), 0, window);
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> o(size_t(rows) * nh * hd * 4);
        CK(cudaMemcpy(o.data(), out4, o.size(), cudaMemcpyDeviceToHost));
        uint64_t h = 14695981039346656037ull;
        for (uint8_t b : o) h = (h ^ b) * 1099511628211ull;
        std::printf(" rows %d %016llx", rows, static_cast<unsigned long long>(h));
      }
      std::printf("\n");
    }
    for (int i = 0; i < layers; ++i) {
      cudaFree(K[i]);
      cudaFree(V[i]);
      if (Ks[i]) cudaFree(Ks[i]);
      if (Vs[i]) cudaFree(Vs[i]);
    }
    if (only_ctx) break;
  }
  for (void* p : {flush, (void*)q4, (void*)out4, (void*)part4}) cudaFree(p);
}


// A round's MLP (Qwen3.5-4B shapes, NVFP4) as the four kernels a fused region
// runs and as one persistent kernel (mlp_persistent.cu): same
// bits?  Time per layer in a graph of 32 layers on distinct weights, against a
// streaming read of their bytes.  MLP_PREFETCH=1, MLP_MODE=1|2 (one phase
// alone), MLP_BPS=n (blocks per SM) vary the persistent kernel.
void bench_mlp() {
  header();
  const int H = 2560, I = 9216, layers = 32;
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  KernelOptions opt;
  int arch_cc = 0;
  opt.tuning = gemm_tuning_auto(prop.name, prop.major * 10 + prop.minor, compiled_arch(), &arch_cc);
  std::printf("tuning table: %s\n", gemm_tuning_label(opt.tuning, arch_cc, prop.major * 10 + prop.minor).c_str());
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const Launch L{st, &g_bench_scratch, &opt};
  struct Layer {
    uint8_t *qgu, *sgu, *qd, *sd;
    float *rsgu, *rsd, *nw;
  };
  const size_t qgu = size_t(2 * I) * H / 2, sgu = size_t(2 * I) * H / 16;
  const size_t qd = size_t(H) * I / 2, sd = size_t(H) * I / 16;
  std::vector<Layer> Ls(layers);
  for (int l = 0; l < layers; ++l) {
    auto& w = Ls[l];
    CK(cudaMalloc(&w.qgu, qgu + sgu));
    CK(cudaMalloc(&w.qd, qd + sd));
    w.sgu = w.qgu + qgu;
    w.sd = w.qd + qd;
    CK(cudaMalloc(&w.rsgu, size_t(2 * I) * 4));
    CK(cudaMalloc(&w.rsd, size_t(H) * 4));
    CK(cudaMalloc(&w.nw, size_t(H) * 4));
    k_fill<<<1024, 256>>>(w.qgu, qgu, 11u + l, 0, 0);
    k_fill<<<1024, 256>>>(w.sgu, sgu, 23u + l, 0x28, 0x18);  // e4m3 scales around 0.125 .. 1
    k_fill<<<1024, 256>>>(w.qd, qd, 37u + l, 0, 0);
    k_fill<<<1024, 256>>>(w.sd, sd, 41u + l, 0x28, 0x18);
    k_fill_f<<<64, 256>>>(w.rsgu, size_t(2 * I), 53u + l, 0.01f, 0.01f);
    k_fill_f<<<64, 256>>>(w.rsd, size_t(H), 59u + l, 0.002f, 0.002f);
    k_fill_f<<<64, 256>>>(w.nw, size_t(H), 61u + l, -0.3f, 0.6f);
  }
  float *x, *x2, *x0, *proj;
  bf16* act;
  unsigned* sync;
  CK(cudaMalloc(&act, size_t(kMaxBenchRows) * I * 2));
  CK(cudaMalloc(&sync, 64));
  CK(cudaMemset(sync, 0, 64));
  auto bench_env_int = [](const char* primary, const char* legacy, int fallback) {
    const char* v = std::getenv(primary);
    if (!v || !*v) v = std::getenv(legacy);
    return v && *v ? std::atoi(v) : fallback;
  };
  MlpPersistentOptions po;
  po.prefetch = bench_env_int("FLYX_BENCH_MLP_PREFETCH", "MLP_PREFETCH", 0) != 0;
  po.mode = bench_env_int("FLYX_BENCH_MLP_MODE", "MLP_MODE", 3);
  po.blocks_per_sm = bench_env_int("FLYX_BENCH_MLP_BPS", "MLP_BPS", 0);
  int bps = 0;
  CK(cudaMalloc(&x, size_t(kMaxBenchRows) * H * 4));
  CK(cudaMalloc(&x2, size_t(kMaxBenchRows) * H * 4));
  CK(cudaMalloc(&x0, size_t(kMaxBenchRows) * H * 4));
  CK(cudaMalloc(&proj, size_t(kMaxBenchRows) * 2 * I * 4));
  k_fill_f<<<64, 256>>>(x0, size_t(kMaxBenchRows) * H, 71u, -2.f, 4.f);
  CK(cudaDeviceSynchronize());
  auto generic = [&](const Layer& w, float* xr, int rows) {
    rmsnorm_split(xr, H, w.nw, 1.f, 1e-6f, rows, H, L);
    gemm_fp4_presplit(w.qgu, w.sgu, w.rsgu, 2 * I, H, proj, 2 * I, rows, false, L);
    swiglu_split(proj, 2 * I, I, rows, L);
    gemm_fp4_presplit(w.qd, w.sd, w.rsd, H, I, xr, H, rows, true, L);
  };
  auto fused = [&](const Layer& w, float* xr, int rows) {
    bps = mlp_persistent(xr, H, w.nw, 1.f, 1e-6f, w.qgu, w.sgu, w.rsgu, w.qd, w.sd, w.rsd, I, rows, act, sync,
                         opt.tuning, po, st);
    if (!bps) {
      std::printf("the persistent kernel does not take rows %d\n", rows);
      std::exit(1);
    }
  };
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / layers;
  };
  unsigned* sink;
  CK(cudaMalloc(&sink, 4));
  const double read = graph_us([&] {
    for (const auto& w : Ls) {
      k_read<<<prop.multiProcessorCount * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(w.qgu), (qgu + sgu) / 16,
                                                           sink);
      k_read<<<prop.multiProcessorCount * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(w.qd), (qd + sd) / 16, sink);
    }
  });
  const double mb = double(qgu + sgu + qd + sd) / 1e6;
  std::printf("MLP %d x %d, %.1f MB of weights per layer; streaming read %.1f us (%.0f GB/s)\n", H, I, mb, read,
              mb * 1e3 / read);
  std::printf("persistent kernel: prefetch %d, phases %d%s\n", po.prefetch ? 1 : 0, po.mode,
              po.mode != 3 ? " (not the whole MLP: its bits differ)" : "");
  std::printf("rows | same bits (%d layers) | four kernels us | one kernel us | saved | blocks per SM\n", layers);
  for (int rows : {1, 2, 4, 8}) {
    const size_t bytes = size_t(rows) * H * 4;
    CK(cudaMemcpy(x, x0, bytes, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(x2, x0, bytes, cudaMemcpyDeviceToDevice));
    for (const auto& w : Ls) {
      generic(w, x, rows);
      fused(w, x2, rows);
    }
    CK(cudaStreamSynchronize(st));
    std::vector<float> a(size_t(rows) * H), b(size_t(rows) * H);
    CK(cudaMemcpy(a.data(), x, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), x2, bytes, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    const double t4 = graph_us([&] {
      for (const auto& w : Ls) generic(w, x, rows);
    });
    const double t1 = graph_us([&] {
      for (const auto& w : Ls) fused(w, x2, rows);
    });
    std::printf("%4d | %s (%zu of %zu differ) | %6.1f (%4.0f GB/s) | %6.1f (%4.0f GB/s) | %+.1f us | %d\n", rows,
                diff ? "NO " : "yes", diff, a.size(), t4, mb * 1e3 / t4, t1, mb * 1e3 / t1, t1 - t4, bps);
  }
  for (auto& w : Ls) {
    cudaFree(w.qgu);
    cudaFree(w.qd);
    cudaFree(w.rsgu);
    cudaFree(w.rsd);
    cudaFree(w.nw);
  }
  cudaFree(x);
  cudaFree(x2);
  cudaFree(x0);
  cudaFree(proj);
  cudaFree(act);
  cudaFree(sync);
  cudaFree(sink);
}


// Prefill attention of one long prompt in 1024-row passes (by default Qwen3.5-4B: 16 query heads over 4 KV heads,
// head dim 256, the 5760-token prefill of the perf records; `cuda_bench flash NH NKV TOKENS CHUNK [HD [WINDOW]]`
// another: the 27B 24 4, Gemma 4 26B-A4B's global layers 16 2 200000 4096 512; WINDOW > 0 a sliding window of that
// many keys, FlashWindow's, on the binary16 cache alone), random queries, keys and values, over a binary16 cache and an
// FP8 one (e4m3, a scale per position and head: the default; not at head dim 512 nor with a window); ms per pass and
// in all.
// pack (`cuda_bench flash_pack`, the same arguments): the per-head kernel k_flash_prefill whatever kernel
// attention_flash takes the shape to, a query head a block against two of a KV head a block
// (attention_flash_prefill_cfg, GQA packing), ms each way and whether the two gave the same bits (`-`: a layout the
// shape or the device does not take).
void bench_flash(int argc, char** argv, bool pack = false) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 16, nkv = argc > 3 ? std::atoi(argv[3]) : 4;
  const int total = argc > 4 ? std::atoi(argv[4]) : 5760, chunk = argc > 5 ? std::atoi(argv[5]) : 1024;
  const int hd = argc > 6 ? std::atoi(argv[6]) : 256, window = argc > 7 ? std::atoi(argv[7]) : 0;
  const int caches_n = hd > 256 || window > 0 ? 1 : 3;
  FlashWindow fw;
  fw.sliding = window;
  // the (query, key) pairs rows [p0, p0 + rows) attend to: causal, within the window
  auto pairs_of = [&](int p0, int rows) {
    if (window <= 0) return double(rows) * p0 + double(rows) * (rows + 1) / 2;
    double n = 0;
    for (int r = 0; r < rows; ++r) n += std::min(p0 + r + 1, window);
    return n;
  };
  float *q, *out, *out2, *gate, *ks, *vs;
  kv16 *K, *V;
  uint8_t *K8, *V8, *K4 = nullptr, *V4 = nullptr;
  CK(cudaMalloc(&q, size_t(chunk) * nh * hd * 4));
  k_fill_f<<<1024, 256>>>(q, size_t(chunk) * nh * hd, 3u, -2.f, 4.f);
  CK(cudaMalloc(&gate, size_t(chunk) * nh * hd * 4));
  k_fill_f<<<1024, 256>>>(gate, size_t(chunk) * nh * hd, 5u, -2.f, 4.f);
  CK(cudaMalloc(&out, size_t(chunk) * nh * hd * 4));
  CK(cudaMalloc(&out2, size_t(chunk) * nh * hd * 4));
  CK(cudaMalloc(&K, size_t(total) * nkv * hd * 2));
  k_fill_kv<<<1024, 256>>>(K, size_t(total) * nkv * hd, 7u, -2.f, 4.f);
  CK(cudaMalloc(&V, size_t(total) * nkv * hd * 2));
  k_fill_kv<<<1024, 256>>>(V, size_t(total) * nkv * hd, 11u, -2.f, 4.f);
  CK(cudaMalloc(&K8, size_t(total) * nkv * hd));
  k_fill<<<1024, 256>>>(K8, size_t(total) * nkv * hd, 13u, 0x20, 0x40);  // positive e4m3 values, no NaN
  CK(cudaMalloc(&V8, size_t(total) * nkv * hd));
  k_fill<<<1024, 256>>>(V8, size_t(total) * nkv * hd, 17u, 0x20, 0x40);
  if (caches_n >= 3) {
    const size_t b4 = size_t(total) * size_t(KvRef::nvfp4_row(nkv, hd));
    CK(cudaMalloc(&K4, b4));
    k_fill<<<1024, 256>>>(K4, b4, 29u, 0x20, 0x40);
    CK(cudaMalloc(&V4, b4));
    k_fill<<<1024, 256>>>(V4, b4, 31u, 0x20, 0x40);
  }
  CK(cudaMalloc(&ks, size_t(total) * nkv * 4));
  k_fill_f<<<64, 256>>>(ks, size_t(total) * nkv, 19u, 0.01f, 0.02f);
  CK(cudaMalloc(&vs, size_t(total) * nkv * 4));
  k_fill_f<<<64, 256>>>(vs, size_t(total) * nkv, 23u, 0.01f, 0.02f);
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  CK(cudaMemset(P, 0, sizeof(DevParams)));
  const float scale = float(1.0 / std::sqrt(double(hd)));
  KvRef caches[3] = {KvRef{K, V, nullptr, nullptr}, KvRef{K8, V8, ks, vs}, KvRef{K4, V4, ks, vs}};
  caches[1].fmt = flyx::kv_storage::KvFormat::fp8;
  caches[2].fmt = flyx::kv_storage::KvFormat::nvfp4;
  double sum[3] = {0, 0, 0}, sum2[3] = {0, 0, 0};
  if (pack)
    std::printf("prefill attention on k_flash_prefill, %d tokens in %d-row passes: ms per pass, a head a block / two "
                "heads a block, binary16 | FP8 | NVFP4 cache\n",
                total, chunk);
  else
    std::printf("prefill attention, %d tokens in %d-row passes%s: ms per pass (TFLOPS), binary16 | FP8 | NVFP4 cache\n",
                total, chunk, window > 0 ? (", a window of " + std::to_string(window)).c_str() : "");
  std::vector<float> h1, h2;
  for (int p0 = 0; p0 < total; p0 += chunk) {
    const int rows = std::min(chunk, total - p0);
    const double pairs = pairs_of(p0, rows);
    std::printf("  rows %5d at %5d:", rows, p0);
    for (int c = 0; c < caches_n; ++c) {
      if (pack) {
        auto run = [&](int heads, float* o) {
          return attention_flash_prefill_cfg(heads, q, caches[c], nh, nkv, hd, rows, scale, P, gate, nh * hd, o,
                                             nh * hd, BL(0), p0, fw);
        };
        if (!run(1, out) || !run(2, out2)) {
          CK(cudaDeviceSynchronize());
          std::printf(" %s -", c ? "|" : "");
          continue;
        }
        const double ms1 = time_ms([&] { run(1, out); }, 10), ms2 = time_ms([&] { run(2, out2); }, 10);
        h1.resize(size_t(rows) * nh * hd);
        h2.resize(h1.size());
        CK(cudaMemcpy(h1.data(), out, h1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(), out2, h2.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
        std::printf(" %s %7.3f / %7.3f ms%s", c ? "|" : "", ms1, ms2, same ? "" : " (bits differ)");
        sum[c] += ms1;
        sum2[c] += ms2;
        continue;
      }
      const double ms = time_ms([&] {
        attention_flash(q, caches[c], nh, nkv, hd, rows, scale, P, gate, nh * hd, out, nh * hd, BL(0), p0, fw);
      }, 10);
      std::printf(" %s %7.3f ms (%5.1f TFLOPS)", c ? "|" : "", ms, 4.0 * pairs * hd * nh / (ms * 1e9));
      sum[c] += ms;
    }
    std::printf("\n");
  }
  const double pairs = pairs_of(0, total);
  std::printf("  all:");
  for (int c = 0; c < caches_n; ++c)
    if (pack) std::printf(" %s%.3f / %.3f ms", c ? "| " : "", sum[c], sum2[c]);
    else std::printf(" %s%.3f ms (%.1f TFLOPS)", c ? "| " : "", sum[c], 4.0 * pairs * hd * nh / (sum[c] * 1e9));
  std::printf(" a layer\n");
  for (void* p : {(void*)q, (void*)gate, (void*)out, (void*)out2, (void*)K, (void*)V, (void*)K8, (void*)V8, (void*)K4,
                  (void*)V4, (void*)ks, (void*)vs, (void*)P})
    if (p) cudaFree(p);
}
// Fill materialized group keys directly for microbenchmarking (FP32, FP16, or FP8 E4M3 + per-group scale).
__global__ void k_fill_group_keys(IndexCache cache, int groups, int dim, uint32_t seed) {
  const size_t n = size_t(groups) * dim;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const float v = float(weight_hash(i, seed) >> 8) * (2.f / 16777216.f) - 1.f;
    if (cache.prec == kIndexFp32) static_cast<float*>(cache.groups)[i] = v;
    else if (cache.prec == kIndexFp16) static_cast<kv16*>(cache.groups)[i] = __float2half_rn(v);
    else {
      const float sc = 1.f / 448.f;
      if (i % dim == 0) cache.group_scales[i / dim] = sc;
      static_cast<uint8_t*>(cache.groups)[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
          fminf(fmaxf(v / sc, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3));
    }
  }
}

__global__ void k_fill_index_raw(float* raw, int raw_ring, int dim, uint32_t seed) {
  const size_t width = size_t(dim) + 3, n = size_t(raw_ring) * width;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const size_t pos = i / width, d = i % width;
    raw[i] = d < size_t(dim) ? float(weight_hash(i, seed) >> 8) * (2.f / 16777216.f) - 1.f : __int_as_float(int(pos));
  }
}

// cuda_bench qsa [ROWS...] [prec=fp32|fp16|fp8] [kv=fp16|fp8] [stages=1] [host=1] [slots=N]
//   [store=exact|sym4|q4_0|k8v4|nvfp4] [nh=16] [nkv=2] [hd=256] [keep=512] [decode_tc=-1|0|1|2|3]
//   [union=auto|off|f16|e4m3] [q8=1]:
// QSA (indexed attention, kernels/indexed_attention.cu) per layer at 6K..1M positions.  decode_tc: a round's attention
// (16 rows or fewer) as qsa_selected_attention's decode_tc_parts (-1, the default, the backend's under
// rows_attention=mma: one binary16 part or three by the shape; 0 the float32 kernel; a rounded store always the float32
// kernel).  stages=1 also times a round's attention alone on each: att (the float32 kernel), att_tc1 (one part),
// att_tc3 (three parts).  union=auto|off|f16|e4m3 also times the layer under that qsa_union form ("form"), and q8=1
// a prompt pass's out projection inputs in 8 bits: its float32 rows staged after it ("+stage_q8", blocks_stage) and
// the pass writing them itself ("fused q8", stage_q8).
void bench_qsa(int argc, char** argv) {
  header();
  int nh = 16, nkv = 2, hd = 256, dim = 128, heads = 4, group = 4, keep = 2048 / group;
  int prec = kIndexFp32, store = 0, slots_opt = 0, decode_tc = -1;
  bool kv_fp8 = false, stages = false, use_host = false, q8_out = false;
  int union_form = -2;  // -2: no Launch, the engine's default form; else option qsa_union
  std::vector<int> row_counts, ctxs;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "prec=fp32") prec = kIndexFp32;
    else if (arg == "union=auto") union_form = kQsaUnionAuto;
    else if (arg == "union=off") union_form = kQsaUnionOff;
    else if (arg == "union=f16") union_form = kQsaUnionF16;
    else if (arg == "union=e4m3") union_form = kQsaUnionE4m3;
    else if (arg == "q8=1") q8_out = true;
    else if (arg == "prec=fp16") prec = kIndexFp16;
    else if (arg == "prec=fp8") prec = kIndexFp8;
    else if (arg == "kv=fp16") kv_fp8 = false;
    else if (arg == "kv=fp8") kv_fp8 = true;
    else if (arg == "stages=1") stages = true;
    else if (arg == "host=1") use_host = true;
    else if (arg == "store=exact") store = 0;
    else if (arg == "store=sym4") store = kQsaStoreSym4, use_host = true;
    else if (arg == "store=q4_0") store = kQsaStoreQ4_0, use_host = true;
    else if (arg == "store=k8v4") store = kQsaStoreK8V4, use_host = true;
    else if (arg == "store=nvfp4") store = kQsaStoreNvfp4, use_host = true;
    else if (arg.rfind("slots=", 0) == 0) slots_opt = std::atoi(arg.c_str() + 6), use_host = true;
    else if (arg.rfind("nh=", 0) == 0) nh = std::atoi(arg.c_str() + 3);
    else if (arg.rfind("nkv=", 0) == 0) nkv = std::atoi(arg.c_str() + 4);
    else if (arg.rfind("hd=", 0) == 0) hd = std::atoi(arg.c_str() + 3);
    else if (arg.rfind("keep=", 0) == 0) keep = std::atoi(arg.c_str() + 5);
    else if (arg.rfind("decode_tc=", 0) == 0) decode_tc = std::atoi(arg.c_str() + 10);
    else if (arg.rfind("ctx=", 0) == 0) {
      size_t p = 4;
      while (p < arg.size()) {
        const size_t c = arg.find(',', p);
        ctxs.push_back(std::atoi(arg.substr(p, c == std::string::npos ? c : c - p).c_str()));
        if (c == std::string::npos) break;
        p = c + 1;
      }
    } else row_counts.push_back(std::atoi(argv[i]));
  }
  if (row_counts.empty()) row_counts = {1, 8, 1024};
  if (ctxs.empty()) ctxs = {6144, 32768, 131072, 262144, 524288, 1048576};
  cudaStream_t st = nullptr;
  const int max_rows = *std::max_element(row_counts.begin(), row_counts.end());
  float* ones;
  CK(cudaMalloc(&ones, dim * 4));
  k_fill_f<<<1, 128>>>(ones, dim, 1u, 1.f, 0.f);
  SparseIndex ix{dim, heads, group, keep, 64, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  float *proj, *q, *gate, *out;
  CK(cudaMalloc(&proj, size_t(max_rows) * (heads + 1) * dim * 4));
  CK(cudaMalloc(&q, size_t(max_rows) * nh * hd * 4));
  CK(cudaMalloc(&gate, size_t(max_rows) * nh * hd * 4));
  CK(cudaMalloc(&out, size_t(max_rows) * nh * hd * 4));
  k_fill_f<<<256, 256>>>(q, size_t(max_rows) * nh * hd, 41u, -1.f, 2.f);
  k_fill_f<<<256, 256>>>(gate, size_t(max_rows) * nh * hd, 43u, -1.f, 2.f);
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  const char* snames[5] = {"exact", "sym4", "q4_0", "k8v4", "nvfp4"};
  const size_t kv_bytes = size_t(2) * nkv * hd * (kv_fp8 ? 1 : 2) + (kv_fp8 ? size_t(2) * nkv * 4 : 0);
  const size_t grp_bytes = prec == kIndexFp32 ? size_t(dim) * 4
                           : prec == kIndexFp16 ? size_t(dim) * 2
                                                : size_t(dim) + sizeof(float);
  const double index_bpt = double(grp_bytes) / double(group);
  std::printf("QSA layer (%d x %d heads over %d, indexer %d x %d, groups of %d, top %d, kv=%s, index_prec=%s%s%s, "
              "rounds' attention %s): us a layer; a position keeps %.1f B (K/V %zu, group_keys %.2f)\n",
              nh, hd, nkv, heads, dim, group, keep * group, kv_fp8 ? "fp8" : "fp16", pnames[prec],
              use_host ? ", host=1, store=" : "", use_host ? snames[store] : "",
              qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 0 || store ? "float32"
              : qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 1 ? "tensor cores, 1 part"
              : qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 2 ? "tensor cores, 2 parts"
                                                                 : "tensor cores, 3 parts",
              double(kv_bytes) + index_bpt, kv_bytes, index_bpt);
  const int raw_ring = ((max_rows + 128 + group - 1) / group) * group;
  for (int ctx : ctxs) {
    const int max_groups = ctx / group + 2;
    const int stride = ctx / group + 1;
    const size_t score_budget = size_t(32) << 20;
    const int tile = std::max(FLYX_MAX_ROWS, std::min(kIndexTileMax, int(score_budget / (size_t(stride) * 4))));
    KvRef kv{};
    QsaCache qc{};
    const QsaCache* qsa_ptr = nullptr;
    void *K = nullptr, *V = nullptr;
    float *ks = nullptr, *vs = nullptr;
    if (use_host) {
      qc.group = group;
      qc.keep = keep;
      qc.sink = (keep + 1) * group;
      qc.host_store = store;
      qc.exact_window = store ? keep * group : 0;
      qc.wide_rows = FLYX_MAX_ROWS;
      qc.tail = (std::max(max_rows, FLYX_MAX_ROWS) + qc.exact_window + 3 * group - 1) / group * group;
      qc.slots = slots_opt > 0 ? slots_opt : std::min(ctx / group + 1, std::max(keep * 8, 4096));
      qc.slots = std::max(qc.slots, keep);
      qc.nkv = nkv;
      qc.row = int(size_t(nkv) * hd * (kv_fp8 ? 1 : sizeof(kv16)));
      const int dev_cells = qc.sink + qc.slots * group + qc.tail;
      const size_t dev_elems = size_t(dev_cells) * nkv * hd;
      const size_t host_bytes = size_t(ctx) * qc.row;
      CK(cudaHostAlloc(&qc.host_k, host_bytes, cudaHostAllocMapped));
      CK(cudaHostAlloc(&qc.host_v, host_bytes, cudaHostAllocMapped));
      std::memset(qc.host_k, kv_fp8 ? 0x38 : 0x3c, host_bytes);
      std::memset(qc.host_v, kv_fp8 ? 0x38 : 0x3c, host_bytes);
      if (kv_fp8) {
        CK(cudaHostAlloc(&qc.host_ks, size_t(ctx) * nkv * 4, cudaHostAllocMapped));
        CK(cudaHostAlloc(&qc.host_vs, size_t(ctx) * nkv * 4, cudaHostAllocMapped));
        for (size_t i = 0; i < size_t(ctx) * nkv; ++i) qc.host_ks[i] = 0.015f, qc.host_vs[i] = 0.015f;
        CK(cudaMalloc(&K, dev_elems));
        CK(cudaMalloc(&V, dev_elems));
        CK(cudaMalloc(&ks, size_t(dev_cells) * nkv * 4));
        CK(cudaMalloc(&vs, size_t(dev_cells) * nkv * 4));
        k_fill<<<1024, 256>>>(static_cast<uint8_t*>(K), dev_elems, 31u, 0x20, 0x40);
        k_fill<<<1024, 256>>>(static_cast<uint8_t*>(V), dev_elems, 37u, 0x20, 0x40);
        k_fill_f<<<256, 256>>>(ks, size_t(dev_cells) * nkv, 59u, 0.01f, 0.01f);
        k_fill_f<<<256, 256>>>(vs, size_t(dev_cells) * nkv, 61u, 0.01f, 0.01f);
        kv.ks = ks;
        kv.vs = vs;
      } else {
        CK(cudaMalloc(&K, dev_elems * 2));
        CK(cudaMalloc(&V, dev_elems * 2));
        k_fill_kv<<<1024, 256>>>(static_cast<kv16*>(K), dev_elems, 31u, -1.f, 2.f);
        k_fill_kv<<<1024, 256>>>(static_cast<kv16*>(V), dev_elems, 37u, -1.f, 2.f);
      }
      kv.k = K;
      kv.v = V;
      kv.ring = dev_cells;
      kv.sink = qc.sink;
      kv.ring_pad = qc.slots * group;
      CK(cudaMalloc(&qc.map, size_t(max_groups) * 4));
      CK(cudaMalloc(&qc.owner, size_t(qc.slots) * 4));
      CK(cudaMalloc(&qc.stamp, size_t(qc.slots) * 4));
      CK(cudaMalloc(&qc.misses, size_t(kQsaCacheTile) * keep * 4));
      CK(cudaMalloc(&qc.placed, size_t(kQsaCacheTile) * keep * 4));
      CK(cudaMalloc(&qc.ctl, sizeof(QsaCtl)));
      const size_t spill_cells = size_t(kQsaCacheTile) * keep * group;
      CK(cudaMalloc(&qc.spill.k, spill_cells * qc.row));
      CK(cudaMalloc(&qc.spill.v, spill_cells * qc.row));
      if (kv_fp8) {
        CK(cudaMalloc(&qc.spill.ks, spill_cells * nkv * 4));
        CK(cudaMalloc(&qc.spill.vs, spill_cells * nkv * 4));
      }
      qsa_init(qc, max_groups, st);
      CK(cudaMemcpy(&qc.ctl->host_hi, &ctx, sizeof ctx, cudaMemcpyHostToDevice));
      qsa_ptr = &qc;
    } else {
      const size_t cells = size_t(ctx) * nkv * hd;
      if (kv_fp8) {
        CK(cudaMalloc(&K, cells));
        CK(cudaMalloc(&V, cells));
        CK(cudaMalloc(&ks, size_t(ctx) * nkv * 4));
        CK(cudaMalloc(&vs, size_t(ctx) * nkv * 4));
        k_fill<<<1024, 256>>>(static_cast<uint8_t*>(K), cells, 31u, 0x20, 0x40);
        k_fill<<<1024, 256>>>(static_cast<uint8_t*>(V), cells, 37u, 0x20, 0x40);
        k_fill_f<<<256, 256>>>(ks, size_t(ctx) * nkv, 59u, 0.01f, 0.01f);
        k_fill_f<<<256, 256>>>(vs, size_t(ctx) * nkv, 61u, 0.01f, 0.01f);
        kv.k = K;
        kv.v = V;
        kv.ks = ks;
        kv.vs = vs;
      } else {
        CK(cudaMalloc(&K, cells * 2));
        CK(cudaMalloc(&V, cells * 2));
        k_fill_kv<<<1024, 256>>>(static_cast<kv16*>(K), cells, 31u, -1.f, 2.f);
        k_fill_kv<<<1024, 256>>>(static_cast<kv16*>(V), cells, 37u, -1.f, 2.f);
        kv.k = K;
        kv.v = V;
      }
    }
    IndexCache cache{};
    cache.max_groups = max_groups;
    cache.raw_ring = raw_ring;
    cache.prec = prec;
    const size_t g_elem = prec == kIndexFp32 ? 4 : prec == kIndexFp16 ? 2 : 1;
    CK(cudaMalloc(&cache.groups, size_t(max_groups) * dim * g_elem));
    if (prec == kIndexFp8) CK(cudaMalloc(&cache.group_scales, size_t(max_groups) * 4));
    CK(cudaMalloc(&cache.raw, size_t(raw_ring) * (dim + 3) * 4));
    k_fill_group_keys<<<1024, 256>>>(cache, max_groups, dim, 53u);
    k_fill_index_raw<<<256, 256>>>(cache.raw, raw_ring, dim, 55u);
    float *scores, *part;
    int* selected;
    void* sel_scratch = nullptr;
    const int att_tile = std::max(tile, kIndexTileMax);
    CK(cudaMalloc(&scores, size_t(tile) * stride * 4));
    CK(cudaMalloc(&selected, size_t(att_tile) * keep * 4));
    CK(cudaMalloc(&part, size_t(std::max(tile, FLYX_MAX_ROWS)) * nh * kQsaDecodeSplits * (hd + 2) * 4));
    if (stride > kQsaSelectSplitMin) CK(cudaMalloc(&sel_scratch, qsa_select_scratch_bytes(tile, keep)));
    std::printf("  ctx %7d (tile %3d/%3d) |", ctx, tile, att_tile);
    for (int rows : row_counts) {
      const bool prefill_tc = rows > FLYX_MAX_ROWS;
      DevParams hp{};
      hp.position = ctx - rows;
      CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
      const int iters = rows > 64 ? 3 : 20;
      const double fill = 1e3 * time_ms(
                                    [&] {
                                      k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f,
                                                                   2.f);
                                    },
                                    20);
      const double us = 1e3 * time_ms(
                                  [&] {
                                    k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                                    indexed_attention(ix, proj, cache, scores, stride, selected, q, kv, nh, nkv, hd,
                                                      gate, nh * hd, out, rows, P, nullptr, st, tile, part,
                                                      kQsaDecodeSplits, prefill_tc, sel_scratch, qsa_ptr,
                                                      prefill_tc ? 0 : decode_tc, att_tile);
                                  },
                                  iters);
      std::printf(" rows %4d %10.1f us |", rows, us - fill);
      if (union_form != -2 || q8_out) {
        // Option qsa_union's form (union=), and with q8=1 the out projection's 8-bit inputs: the pass's epilogue
        // writing them (stage_q8) against its float32 rows staged after it (blocks_stage, k_stage_q8).
        KernelOptions uo = g_bench_opts;
        if (union_form != -2) uo.qsa_union = union_form;
        const Launch ul{st, &g_bench_scratch, &uo};
        auto run = [&](bool fused_q8, bool staged_q8) {
          return 1e3 * time_ms(
                           [&] {
                             k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                             indexed_attention(ix, proj, cache, scores, stride, selected, q, kv, nh, nkv, hd, gate,
                                               nh * hd, out, rows, P, nullptr, st, tile, part, kQsaDecodeSplits,
                                               prefill_tc, sel_scratch, qsa_ptr, prefill_tc ? 0 : decode_tc,
                                               att_tile, &ul, fused_q8);
                             if (staged_q8) blocks_stage(out, nh * hd, nh * hd, rows, ul, true);
                           },
                           iters) -
                 fill;
        };
        std::printf(" form %7.1f us |", run(false, false));
        if (q8_out && prefill_tc && rows <= 2048) {
          std::printf(" +stage_q8 %7.1f us | fused q8 %7.1f us |", run(false, true), run(true, false));
        }
      }
      if (stages) {
        const double w_us =
            1e3 * time_ms(
                      [&] {
                        k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                        qsa_write_index(ix, proj, cache, rows, P, nullptr, st);
                      },
                      iters) -
            fill;
        const double ss_us =
            1e3 * time_ms(
                      [&] {
                        for (int f = 0; f < rows; f += tile)
                          qsa_score_and_select(ix, proj, cache, f, std::min(tile, rows - f), scores, stride, selected,
                                               P, nullptr, st, prefill_tc, sel_scratch);
                      },
                      iters);
        // The scores and the select alone (sel: every tile selects over the scores the last scored tile left, whose
        // rows score as many groups give or take a tile's).
        const double sc_us = 1e3 * time_ms(
                                       [&] {
                                         for (int f = 0; f < rows; f += tile)
                                           qsa_score_groups(ix, proj, cache, f, std::min(tile, rows - f), scores,
                                                            stride, P, nullptr, st, prefill_tc);
                                       },
                                       iters);
        const double sel_us = 1e3 * time_ms(
                                        [&] {
                                          for (int f = 0; f < rows; f += tile)
                                            qsa_select_groups(ix, scores, stride, selected, f,
                                                              std::min(tile, rows - f), P, nullptr, st, sel_scratch);
                                        },
                                        iters);
        QsaExactWindow ew{};
        if (qsa_ptr && qsa_ptr->host_store) {
          ew.sink = qsa_ptr->sink;
          ew.window = qsa_ptr->exact_window;
          ew.host_store = qsa_ptr->host_store;
          ew.round_fallback = rows > qsa_ptr->exact_window - ix.group + 1;
        }
        // The selected attention alone, a round's on the float32 kernel (tc_parts 0) or the tensor cores.
        auto att_us = [&](int tc_parts) {
          return 1e3 * time_ms(
                           [&] {
                             for (int f = 0; f < rows; f += att_tile) {
                               const int n = std::min(att_tile, rows - f);
                               if (!qsa_ptr) {
                                 qsa_selected_attention(ix, selected, q, kv, nh, nkv, hd, gate, nh * hd, out, f, n, P,
                                                        nullptr, st, part, kQsaDecodeSplits, prefill_tc, nullptr, {},
                                                        {}, tc_parts);
                               } else {
                                 for (int at = 0; at < n; at += kQsaCacheTile) {
                                   const int m = std::min(kQsaCacheTile, n - at);
                                   const int* rsel = selected + size_t(at) * ix.keep;
                                   qsa_prepare(*qsa_ptr, rsel, f + at, m, rows, kv, P, nullptr, st);
                                   qsa_selected_attention(ix, rsel, q, kv, nh, nkv, hd, gate, nh * hd, out, f + at, m,
                                                          P, nullptr, st, part, kQsaDecodeSplits, prefill_tc,
                                                          qsa_ptr->map, qsa_ptr->spill, ew, tc_parts);
                                 }
                               }
                             }
                           },
                           iters);
        };
        const double a_us = att_us(0);
        std::printf(" [w=%.1f ss=%.1f (sc=%.1f sel=%.1f) att=%.1f", w_us, ss_us, sc_us, sel_us, a_us);
        if (!prefill_tc && rows <= FLYX_MAX_ROWS && !ew.host_store && qsa_decode_tc_parts(1, nh, nkv, hd))
          std::printf(" att_tc1=%.1f att_tc3=%.1f", att_us(1), att_us(3));
        std::printf("] |");
      }
    }
    std::printf("\n");
    if (use_host) {
      cudaFreeHost(qc.host_k);
      cudaFreeHost(qc.host_v);
      cudaFreeHost(qc.host_ks);
      cudaFreeHost(qc.host_vs);
      cudaFree(qc.map);
      cudaFree(qc.owner);
      cudaFree(qc.stamp);
      cudaFree(qc.misses);
      cudaFree(qc.placed);
      cudaFree(qc.ctl);
      cudaFree(qc.spill.k);
      cudaFree(qc.spill.v);
      cudaFree(qc.spill.ks);
      cudaFree(qc.spill.vs);
    }
    cudaFree(K);
    cudaFree(V);
    cudaFree(ks);
    cudaFree(vs);
    cudaFree(cache.groups);
    cudaFree(cache.group_scales);
    cudaFree(cache.raw);
    cudaFree(scores);
    cudaFree(selected);
    cudaFree(part);
    cudaFree(sel_scratch);
  }
  cudaFree(ones);
  cudaFree(proj);
  cudaFree(q);
  cudaFree(gate);
  cudaFree(out);
  cudaFree(P);
}

// A round's exact attention over an FP8 cache in page-locked host memory: `cuda_bench attnhost
// NH NKV CTX` (by default the 27B: 24 query heads over 4 KV heads, head dim 256, 116,999 positions).  For 1 to 16
// rows: the attention reading the cache from device memory, reading it from host memory over the bus, and the copy
// of its host memory to a device staging (kv_stage, 256 blocks, as an attention that waits for it); us and GB/s.
void bench_attn_host(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 24, nkv = argc > 3 ? std::atoi(argv[3]) : 4, hd = 256;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 116999;
  const size_t bytes = size_t(ctx) * nkv * hd;  // of K, and of V
  const cudaStream_t st = 0;  // time_ms's
  float *q, *out, *part, *ks, *vs;
  uint8_t *Kd, *Vd, *Kh, *Vh, *Ks, *Vs;
  CK(cudaMalloc(&q, size_t(16) * nh * hd * 4));
  k_fill_f<<<256, 256>>>(q, size_t(16) * nh * hd, 3u, -2.f, 4.f);
  CK(cudaMalloc(&out, size_t(16) * nh * hd * 4));
  CK(cudaMalloc(&part, attention_partial_floats(16, nh, hd, 64) * 4));
  CK(cudaMalloc(&ks, size_t(ctx) * nkv * 4));
  CK(cudaMalloc(&vs, size_t(ctx) * nkv * 4));
  k_fill_f<<<256, 256>>>(ks, size_t(ctx) * nkv, 5u, 0.01f, 0.02f);
  k_fill_f<<<256, 256>>>(vs, size_t(ctx) * nkv, 7u, 0.01f, 0.02f);
  for (uint8_t** p : {&Kd, &Vd, &Ks, &Vs}) {
    CK(cudaMalloc(p, bytes));
    CK(cudaMemset(*p, 0x38, bytes));  // e4m3 1.0
  }
  for (uint8_t** p : {&Kh, &Vh}) {
    CK(cudaHostAlloc(p, bytes, cudaHostAllocMapped));
    std::memset(*p, 0x38, bytes);
  }
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  const double gb = 2.0 * bytes / 1e9;
  std::printf("round attention over %d positions (FP8, %d over %d heads): us | GB/s of K and V (%.2f GB)\n", ctx, nh,
              nkv, gb);
  std::printf("  rows | device memory   | host memory     | staging copy\n");
  for (int rows : {1, 4, 8, 16}) {
    DevParams hp{};
    hp.position = ctx - rows;
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    auto attn = [&](uint8_t* K, uint8_t* V) {
      return 1e3 * time_ms([&] {
        attention(q, KvRef{K, V, ks, vs}, nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out, nh * hd, part, 64,
                  BL(st), 0);
      }, 10);
    };
    const double dev = attn(Kd, Vd), host = attn(Kh, Vh);
    const double copy = 1e3 * time_ms([&] {
      kv_stage(Kh, Ks, Vh, Vs, size_t(nkv) * hd, 0, ctx, P, 0, rows, kStageAll, 256, st);
    }, 10);
    std::printf("  %4d | %7.0f %6.1f  | %7.0f %6.1f  | %7.0f %6.1f\n", rows, dev, gb * 1e6 / dev, host, gb * 1e6 / host,
                copy, gb * 1e6 / copy);
  }
  for (void* p : {(void*)q, (void*)out, (void*)part, (void*)ks, (void*)vs, (void*)Kd, (void*)Vd, (void*)Ks, (void*)Vs,
                  (void*)P})
    cudaFree(p);
  cudaFreeHost(Kh);
  cudaFreeHost(Vh);
}

// Strata attention of one round over a long context: `cuda_bench strata NH NKV CTX ROWS BITS` (by
// default the 27B: 24 query heads over 4 KV heads, head dim 256, 531,072 positions, 7 rows, a 3-bit copy), random
// queries, copy and FP8 cache (every position on the device), 1 pair in 64 refined, at most 256 a row; ms a round.
// Under the CUPTI tracer the scan, selection and correction show apart.  FLYX_BENCH_STRATA=check also compares the
// tensor-core scan with the float32 one (strata_scan=cores): the heads' combined outputs and the pairs' log-sum-exps.
void bench_strata(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 24, nkv = argc > 3 ? std::atoi(argv[3]) : 4, hd = 256;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 531072, rows = argc > 5 ? std::atoi(argv[5]) : 7;
  const int bits = argc > 6 ? std::atoi(argv[6]) : 3;
  if (!strata_supported(nh, nkv, hd, bits)) {
    std::printf("strata: not compiled for %d over %d at %d bits\n", nh, nkv, bits);
    return;
  }
  const int cap = ctx + rows + 16, words = strata_words(hd, bits), slots = 64;
  const size_t pos = size_t(cap) * nkv;
  float *q, *out, *part, *ks, *vs;
  uint8_t *K, *V;
  uint32_t *kq, *vq;
  __half2 *kqs, *vqs;
  CK(cudaMalloc(&q, size_t(rows) * nh * hd * 4));
  k_fill_f<<<256, 256>>>(q, size_t(rows) * nh * hd, 3u, -2.f, 4.f);
  CK(cudaMalloc(&out, size_t(rows) * nh * hd * 4));
  CK(cudaMalloc(&part, attention_partial_floats(rows, nh, hd, slots) * 4));
  CK(cudaMalloc(&K, pos * hd));
  CK(cudaMalloc(&V, pos * hd));
  CK(cudaMemset(K, 0x30, pos * hd));  // e4m3 0.75: finite
  CK(cudaMemset(V, 0x38, pos * hd));
  CK(cudaMalloc(&ks, pos * 4));
  CK(cudaMalloc(&vs, pos * 4));
  k_fill_f<<<1024, 256>>>(ks, pos, 5u, 0.01f, 0.02f);
  k_fill_f<<<1024, 256>>>(vs, pos, 6u, 0.01f, 0.02f);
  const size_t pos_copy = size_t(strata_positions(cap)) * nkv;  // whole tiles
  CK(cudaMalloc(&kq, pos_copy * words * 4));
  CK(cudaMalloc(&vq, pos_copy * words * 4));
  k_fill_words<<<1024, 256>>>(kq, pos_copy * words, 7u);
  k_fill_words<<<1024, 256>>>(vq, pos_copy * words, 8u);
  CK(cudaMalloc(&kqs, pos * 4));
  CK(cudaMalloc(&vqs, pos * 4));
  {
    std::vector<__half2> sl(pos, __halves2half2(__float2half(-1.5f), __float2half(3.f / (1 << bits))));
    CK(cudaMemcpy(kqs, sl.data(), pos * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(vqs, sl.data(), pos * 4, cudaMemcpyHostToDevice));
  }
  KvRef kv{K, V, ks, vs, kq, vq, kqs, vqs, bits, words, 0};
  StrataScratch sc;
  sc.how.denom = 64;
  sc.how.least = 32;
  sc.how.most = 256;
  sc.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
  sc.sel_stride = std::max(1, sc.how.groups(cap));
  sc.chunks = std::clamp((sc.lse_stride + g_bench_opts.strata_chunk - 1) / g_bench_opts.strata_chunk, 1,
                         kStrataSelChunks);
  CK(cudaMalloc(&sc.lse, size_t(rows) * nh * sc.lse_stride * 2));
  CK(cudaMalloc(&sc.sel, size_t(rows) * nkv * sc.sel_stride * 4));
  CK(cudaMalloc(&sc.sel_n, size_t(rows) * nkv * 4));
  CK(cudaMalloc(&sc.cand, size_t(rows) * nkv * sc.chunks * sc.sel_stride * 4));
  CK(cudaMalloc(&sc.cand_key, size_t(rows) * nkv * sc.chunks * sc.sel_stride * 4));
  CK(cudaMalloc(&sc.cand_n, size_t(rows) * nkv * sc.chunks * 4));
  CK(cudaMalloc(&sc.delta, size_t(rows) * nkv * kStrataSlices * (nh / nkv) * (2 * hd + 1) * 4));
  CK(cudaMalloc(&sc.qr, size_t(rows) * nh * hd * 4));
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  CK(cudaMemset(P, 0, sizeof(DevParams)));
  CK(cudaMemcpy(&P->position, &ctx, sizeof(int), cudaMemcpyHostToDevice));
  if (const char* e = std::getenv("FLYX_BENCH_STRATA"); e && std::string(e) == "check") {
    const size_t np = attention_partial_floats(rows, nh, hd, slots), nl = size_t(rows) * nh * sc.lse_stride;
    std::vector<float> pa(np), pr(np);
    std::vector<uint16_t> la(nl), lr(nl);
    for (int cores = 0; cores < 2; ++cores) {
      g_bench_opts.strata_mma = cores == 0;
      CK(cudaMemset(sc.lse, 0x7f, nl * 2));
      attention_strata(q, kv, sc, nh, nkv, hd, rows, 1.f / 16.f, P, nullptr, 0, out, nh * hd, part, slots, BL(0), 0);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(cores ? pr.data() : pa.data(), part, np * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(cores ? lr.data() : la.data(), sc.lse, nl * 2, cudaMemcpyDeviceToHost));
    }
    g_bench_opts.strata_mma = true;
    auto combined = [&](const std::vector<float>& pp, int splits, int r, int h, std::vector<double>& o) {
      const int used = attn_split_used(ctx + r + 1, splits);
      double M = -std::numeric_limits<double>::infinity(), L = 0;
      for (int sp = 0; sp < used; ++sp) M = std::max(M, double(pp[((size_t(r) * nh + h) * slots + sp) * (hd + 2)]));
      o.assign(hd, 0.0);
      for (int sp = 0; sp < used; ++sp) {
        const float* x = &pp[((size_t(r) * nh + h) * slots + sp) * (hd + 2)];
        if (std::isinf(x[0])) continue;
        const double f = std::exp(double(x[0]) - M);
        L += x[1] * f;
        for (int d = 0; d < hd; ++d) o[d] += x[2 + d] * f;
      }
      for (int d = 0; d < hd; ++d) o[d] /= L;
    };
    double worst = 0, mean = 0, lworst = 0, lmean = 0;
    size_t n = 0, nn = 0;
    std::vector<double> oa, orf;
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        combined(pa, slots, r, h, oa);
        combined(pr, kAttnCoresSplits, r, h, orf);
        double big = 0, d = 0;
        for (int i = 0; i < hd; ++i) big = std::max(big, std::fabs(orf[i])), d = std::max(d, std::fabs(oa[i] - orf[i]));
        worst = std::max(worst, d / big), mean += d / big, ++n;
      }
    for (size_t i = 0; i < nl; ++i) {
      if (lr[i] == 0x7f7f) continue;
      const double x = __half2float(__ushort_as_half(lr[i])), y = __half2float(__ushort_as_half(la[i]));
      if (!std::isfinite(x)) continue;
      lworst = std::max(lworst, std::fabs(x - y)), lmean += std::fabs(x - y), ++nn;
    }
    std::printf("tensor-core scan against the float32 one: the heads' outputs %.2e worst, %.2e mean (relative to the "
                "largest value); the pairs' log-sum-exps %.2e worst, %.2e mean\n",
                worst, mean / n, lworst, lmean / nn);
  }
  const double ms = time_ms([&] {
    attention_strata(q, kv, sc, nh, nkv, hd, rows, 1.f / 16.f, P, nullptr, 0, out, nh * hd, part, slots, BL(0), 0);
  }, 10);
  std::printf("strata attention: %d over %d heads, %d positions, %d rows, %d bits: %.3f ms a round (a layer)\n", nh,
              nkv, ctx, rows, bits, ms);
  for (void* p : {(void*)q, (void*)out, (void*)part, (void*)K, (void*)V, (void*)ks, (void*)vs, (void*)kq, (void*)vq,
                  (void*)kqs, (void*)vqs, (void*)sc.lse, (void*)sc.sel, (void*)sc.sel_n,
                  (void*)sc.cand, (void*)sc.cand_key, (void*)sc.cand_n,
                  (void*)sc.delta, (void*)sc.qr, (void*)P})
    cudaFree(p);
}
// The 1..16-row GEMMs where a session's scratch lands.  Every block of them reads all of its rows' K values, a few
// hundred lines of the scratch's three planes, and which L2 slices serve those lines follows their physical
// addresses: here the planes of a round set's scratch for 16 rows of KMAX values (first in it, plane_gap(K) apart, as
// a session's are: lay_out), at 8 placements of the scratch 256 KB apart in a 2 MB page, the rows presplit there as a
// fused producer leaves them (Scratch::plane).  Each shape and row count in its configuration from this GPU's table
// (unlisted:NxK, the rules for shapes no table lists whatever the tables list), timed as graphs of launches over
// weights past the L2: us a launch, the best, median and worst placement, with the driver's carveout and with
// skinny_l1 (the least carveout that keeps the blocks an SM, its percent), and the one the table's rule gives the
// shape at those rows.
void bench_place(int argc, char** argv) {
  header();
  const int kmax = argc > 2 ? std::atoi(argv[2]) : 0;
  if (kmax <= 0 || kmax % 32) {
    std::printf("usage: cuda_bench place KMAX [unlisted:]NxK...\n");
    return;
  }
  constexpr int kPlacements = 8;
  const size_t page = size_t(2) << 20, sbytes = scratch_bytes(16, kmax, false, false, true, true, 0);
  char* region = nullptr;
  CK(cudaMalloc(&region, sbytes + 2 * page));
  const uintptr_t base = (reinterpret_cast<uintptr_t>(region) + page - 1) / page * page;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  float* y = nullptr;
  KernelOptions off = g_bench_opts, on = g_bench_opts;
  off.skinny_l1 = 0;
  on.skinny_l1 = 1;
  // us a launch of `launches` calls of f(i) as one graph (captured as the engine captures a round's): the median of
  // three timings of three replays
  auto graph_us = [&](int launches, auto&& f) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < launches; ++i) f(i);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    double t[3];
    for (double& v : t) v = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 3) * 1e3 / launches;
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    std::sort(t, t + 3);
    return t[1];
  };
  auto spread = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    char s[64];
    std::snprintf(s, sizeof s, "%7.2f %7.2f %7.2f", v.front(), v[v.size() / 2], v.back());
    return std::string(s);
  };
  std::printf("a round set's planes for 16 rows of %d values (plane_gap(K) apart), %d placements 256 KB apart; us a "
              "launch: best, median, worst placement\n", kmax, kPlacements);
  for (int a = 3; a < argc; ++a) {
    const std::string arg = argv[a];
    const bool listed = arg.rfind("unlisted:", 0) != 0;
    int N = 0, K = 0;
    if (std::sscanf(arg.c_str() + (listed ? 0 : 9), "%dx%d", &N, &K) != 2 || N <= 0 || K <= 0 || K > kmax ||
        K % 32) {
      std::printf("%s: not a shape this scratch takes\n", arg.c_str());
      continue;
    }
    CK(cudaMalloc(&y, size_t(16) * N * 4));
    std::vector<bf16*> W;  // bf16 copies past the L2
    const size_t wbytes = size_t(N) * K * 2;
    for (size_t i = 0, copies = std::max<size_t>(2, (size_t(384) << 20) / wbytes + 1); i < copies; ++i) {
      bf16* w = nullptr;
      CK(cudaMalloc(&w, wbytes));
      k_fill_bf16<<<1024, 256>>>(w, size_t(N) * K, 11u + uint32_t(i), -0.05f, 0.1f);
      W.push_back(w);
    }
    // times[rows][0 the driver's carveout, 1 skinny_l1][placement]
    const int rows_of[] = {1, 4, 8, 16};
    std::vector<std::vector<std::vector<double>>> times(4, std::vector<std::vector<double>>(2));
    for (int p = 0; p < kPlacements; ++p) {
      const Scratch sc = scratch_carve(reinterpret_cast<void*>(base + p * (page / kPlacements)), sbytes, 16, kmax,
                                       false, false, true, true, 0);
      k_fill_bf16<<<1024, 256>>>(sc.planes, 2 * plane_gap(kmax) + size_t(16) * kmax, 7u, -1.f, 2.f);
      CK(cudaDeviceSynchronize());
      for (int r = 0; r < 4; ++r) {
        const int rows = rows_of[r];
        const int cfg = gemm_config(g_bench_opts.tuning, 0, N, K, rows, listed);
        const int launches = int(std::clamp<size_t>((size_t(2048) << 20) / wbytes, 20, 400));
        std::vector<double> t[2];
        for (int rep = 0; rep < 3; ++rep)  // the two in turn, each first in turn
          for (int m = 0; m < 2; ++m) {
            const int l1 = (rep + m) % 2;
            const Launch L{st, &sc, l1 ? &on : &off};
            t[l1].push_back(graph_us(launches, [&](int i) {
              gemm_skinny_cfg(cfg, nullptr, K, W[size_t(i) % W.size()], N, K, y, N, rows, false, L);
            }));
          }
        for (int l1 = 0; l1 < 2; ++l1) {
          std::sort(t[l1].begin(), t[l1].end());
          times[r][l1].push_back(t[l1][1]);
        }
      }
    }
    for (int r = 0; r < 4; ++r) {
      const int rows = rows_of[r];
      const int cfg = gemm_config(g_bench_opts.tuning, 0, N, K, rows, listed);
      int slower = 0;  // placements where skinny_l1 takes over 1% longer
      for (int p = 0; p < kPlacements; ++p) slower += times[r][1][p] > 1.01 * times[r][0][p];
      std::printf("%s %5d x %5d r%-2d cfg%d | driver's %s | skinny_l1 (%2d%%) %s | %d slower | the table's: %s\n",
                  listed ? "bf16    " : "unlisted", N, K, rows, cfg, spread(times[r][0]).c_str(),
                  gemm_skinny_least_carveout(cfg, rows), spread(times[r][1]).c_str(), slower,
                  gemm_skinny_l1(g_bench_opts.tuning, N, K, rows, listed) ? "skinny_l1" : "driver's");
    }
    std::fflush(stdout);
    for (bf16* w : W) cudaFree(w);
    cudaFree(y);
  }
  cudaStreamDestroy(st);
  cudaFree(region);
}

// GEMMs on packed GGML block weights, per block type, on the
// shapes of Qwen3.8-27B: us per GEMM and GB/s of the packed bytes it reads,
// for 1, 4 and 16 rows (the input staged once; weights from DRAM).  Random
// bytes are valid blocks of every type; only the head is timed in one type.
// `cuda_bench blocks [TYPE [configs]]`: the default configuration, or with `configs` every compiled one.
void bench_blocks(const char* only, bool configs) {
  header();
  const int k_max = 17408;
  void* mem = nullptr;
  const int prefill_rows = 512;  // a prefill pass: the other kernel
  const size_t bytes = scratch_bytes(prefill_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, prefill_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(prefill_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(prefill_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(prefill_rows) * 17408 * 4));  // (the head runs 16 rows at most: 16 x 248320 fits too)
  for (const BlockType& t : kBlockTypes) {
    if (only && std::string(only) != t.name) continue;
    const BlockLayout l = blocks_layout(t.dtype);
    for (const Shape& s : kBlockShapes) {
      const bool head = s.N > 100000;
      if (head && t.dtype != FLYX_DT_GGML_Q4_K && !only) continue;
      const size_t bytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
      std::vector<BlockMat> w = block_copies(t, s);
      for (int cfg = -1; cfg < (configs ? kBlocksConfigCount : 0); ++cfg) {
        if (cfg < 0) std::printf("%-8s %-13s %6d x %5d  %5.1f MB", t.name, s.name, s.N, s.K, bytes / 1e6);
        else std::printf("    nt %d nw %-2d kw %d                          ", kBlocksConfigs[cfg].nt, kBlocksConfigs[cfg].nw, kBlocksConfigs[cfg].kw);
        for (int rows : {1, 4, 8, 16}) {
          blocks_stage(x, k_max, s.K, rows, L);
          size_t i = 0;
          bool fits = true;
          const double ms = time_ms(
              [&] {
                const BlockMat& m = w[i++ % w.size()];
                if (cfg < 0) gemm_blocks_staged(m, s.K, y, s.N, rows, false, L);
                else fits = gemm_blocks_cfg(cfg, m, s.K, y, s.N, rows, false, L);
              },
              30);
          if (fits) std::printf(" | r%-2d %7.0f us %4.0f GB/s", rows, ms * 1e3, bytes / (ms * 1e6));
          else std::printf(" | r%-2d       no room     ", rows);
        }
        if (cfg < 0) {  // rounds with inputs in 8 bits (FLYX_ACT_Q8): GB/s of the dp4a kernel / the tensor cores'
                        // with the rows in the MMA's first operand / with the columns there
          std::printf(" | in 8 bits, dp4a / mma / cols");
          for (int rows : {1, 2, 4, 8, 16}) {
            blocks_stage(x, k_max, s.K, rows, L, true);
            std::printf(" r%-2d", rows);
            for (int kernel : {0, 1, 2}) {
              size_t i = 0;
              const double ms = time_ms(
                  [&] {
                    BlockMat b = w[i++ % w.size()];
                    b.q8 = true;
                    gemm_blocks_round_q8_kernel(kernel, b, s.K, y, s.N, rows, false, L);
                  },
                  30);
              std::printf("%s%4.0f", kernel ? " / " : " ", bytes / (ms * 1e6));
            }
          }
        }
        if (cfg < 0 && !head) {  // the prefill kernel: TFLOPS of 2 M N K
          blocks_stage(x, k_max, s.K, prefill_rows, L);
          size_t i = 0;
          const double ms = time_ms([&] { gemm_blocks_staged(w[i++ % w.size()], s.K, y, s.N, prefill_rows, false, L); }, 10);
          std::printf(" | r%d %6.2f ms %5.1f TFLOPS", prefill_rows, ms, 2.0 * prefill_rows * s.N * s.K / (ms * 1e9));
          blocks_stage(x, k_max, s.K, prefill_rows, L, true);  // the same rows in 8 bits (FLYX_ACT_Q8)
          const double ms8 = time_ms([&] {
            BlockMat b = w[i++ % w.size()];
            b.q8 = true;
            gemm_blocks_staged(b, s.K, y, s.N, prefill_rows, false, L);
          }, 10);
          std::printf(" | in 8 bits %6.2f ms %5.1f TOPS", ms8, 2.0 * prefill_rows * s.N * s.K / (ms8 * 1e9));
          if (const int runs = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K); runs > 1) {  // in turn / side by side
            std::printf(" | %d runs", runs);
            for (int spread : {0, 1}) {
              const double msr = time_ms([&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                gemm_blocks_q8_cfg(gemm_blocks_q8_default(g_bench_opts.tuning, t.dtype, s.N, prefill_rows), b, s.K, y,
                                   s.N, prefill_rows, false, L, spread);
              }, 10);
              std::printf("%s%.3f ms", spread ? " / " : " ", msr);
            }
          }
          for (int c = 0; configs && c < kBlocksQ8ConfigCount; ++c) {
            const double msc = time_ms([&] {
              BlockMat b = w[i++ % w.size()];
              b.q8 = true;
              gemm_blocks_q8_cfg(c, b, s.K, y, s.N, prefill_rows, false, L);
            }, 10);
            std::printf(" bn%d/qk%d/bm%d %.3f", kBlocksQ8Configs[c].bn, kBlocksQ8Configs[c].qk, kBlocksQ8Configs[c].bm,
                        msc);
          }
        }
        std::printf("\n");
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// Rounds with inputs in 8 bits on the layers above (type T, else every type): GB/s of every compiled configuration of
// the dp4a kernel (variants blocks_round: columns a warp x groups ahead, 0 by the type's unit) whose kernel holds the
// round's 1, 2, 4, 6 or 8 rows (and the kernel of 2 rows for 1 row: a round of 1 row can run it), and of the two
// tensor-core kernels (mma: the rows in the MMA's first operand, cols: the columns there); * the defaults'.  The
// numbers behind blocks_round (bench/microbench/round_rules.py).
void bench_rounds(const char* only) {
  header();
  const int k_max = 17408, max_rows = 16;
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * 248320 * 4));
  std::printf("GB/s of the weights a round; rRxCxU: the kernel of R rows, C columns a warp, U groups ahead (0: by the "
              "type's unit); * the default\n");
  for (const BlockType& t : kBlockTypes) {
    if (only && std::string(only) != t.name) continue;
    const BlockLayout l = blocks_layout(t.dtype);
    for (const Shape& s : kBlockShapes) {
      const bool head_type = t.dtype == FLYX_DT_GGML_Q4_K || t.dtype == FLYX_DT_GGML_Q6_K;
      if (s.N > 100000 && !head_type && !only) continue;  // the head: the types files give it
      const size_t wbytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
      std::vector<BlockMat> w = block_copies(t, s);
      for (int rows : {1, 2, 4, 6, 8}) {
        blocks_stage(x, k_max, s.K, rows, L, true);
        std::printf("%-8s %-13s %6d x %5d r%d", t.name, s.name, s.N, s.K, rows);
        const int def_kernel = gemm_blocks_round_default_kernel(g_bench_opts.tuning, t.dtype, s.N, rows);
        const int def = def_kernel == 0 ? gemm_blocks_round_default(g_bench_opts.tuning, t.dtype, s.N, rows) : -1;
        const int held = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
        // the candidates: dp4a configurations (>= 0) and the tensor-core kernels (-1 mma, -2 cols, -3 split)
        std::vector<int> cands;
        for (int c = 0; c < kBlocksRoundConfigCount; ++c)
          if (kBlocksRoundConfigs[c].rows == held || (rows == 1 && kBlocksRoundConfigs[c].rows == 2)) cands.push_back(c);
        cands.push_back(-1);
        cands.push_back(-2);
        cands.push_back(-3);
        if (rows <= 8) cands.push_back(-4);
        size_t i = 0;
        auto timed = [&](int c, int reps) {
          return time_ms(
              [&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                if (c >= 0) gemm_blocks_round_q8_cfg(c, b, s.K, y, s.N, rows, false, L);
                else gemm_blocks_round_q8_kernel(-c, b, s.K, y, s.N, rows, false, L);
              },
              reps);
        };
        // The clocks settle first; then every candidate twice, in order and in reverse, the faster of the two.
        timed(def_kernel == 0 ? def : -def_kernel, 200);
        std::vector<double> best(cands.size(), 1e30);
        for (int pass = 0; pass < 2; ++pass)
          for (size_t j = 0; j < cands.size(); ++j) {
            const size_t k = pass ? cands.size() - 1 - j : j;
            best[k] = std::min(best[k], timed(cands[k], 100));
          }
        for (size_t k = 0; k < cands.size(); ++k) {
          const int c = cands[k];
          const double gbs = wbytes / (best[k] * 1e6);
          if (c >= 0) {
            const BlocksRoundConfig& cf = kBlocksRoundConfigs[c];
            std::printf(" | r%dx%dx%d%s%s%s %4.0f", cf.rows, cf.columns, cf.ahead,
                        cf.staged == 2 ? (cf.warps == 16 ? "w16" : "w") : cf.staged ? (cf.warps == 16 ? "s16" : "s") : "", cf.parts > 1 ? (cf.parts == 2 ? "p2" : "p4") : "",
                        def_kernel == 0 && c == def ? "*" : " ", gbs);
          } else {
            std::printf(" | %s%s %4.0f", c == -1 ? "mma" : c == -2 ? "cols" : c == -3 ? "split" : "splitc", def_kernel == -c ? "*" : " ", gbs);
          }
        }
        std::printf("\n");
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// One round on one layer, for a profiler: cuda_bench round TYPE LAYER ROWS [KERNEL [CFG]], LAYER an index into the
// benchmarks' layers (0: the 27B's mlp gate, up) or NxK, KERNEL 0 dp4a, 1 the rows in the MMA's first operand, 2 the
// columns there, 3 the rows there and the streams split among blocks, 4 the columns there and the streams split (up to
// 8 rows), 5 the streams split among a block's warps (the types it takes; others: 3), -1 the rules' (the default), CFG
// the dp4a configuration (-1 the rules').  23 launches to settle, then 20 timed; us and GB/s; then one more on the
// first copy of the weights, whose outputs' FNV-1a hash it prints (a profiler that replaces that launch checks it gave
// the same bits).  Under Nsight Compute the 31st, say:
//   ncu --kernel-name regex:k_round_blocks --launch-skip 30 --launch-count 1 --set full cuda_bench round Q4_K 0 8 2
// Under eprofilier's region probes the last:
//   eprofilier run sass-regions --binary cuda_bench --kernel k_round_blocks --occurrence -1 --check checksum
//     --region ... --output DIR -- cuda_bench round Q4_K 0 8 2
// ROWS 17 to 48: a wide round's rows (Launch::round_rows, no KERNEL or CFG), staged at once: 16 rows a launch, each
// reading the weights (option round_wide=16), then the rows a launch takes (round_wide=32: the split kernel's launch,
// a slice of 16 rows an MMA), each with its checksum (the same bits).
void bench_round(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  Shape s{"NxK", 0, 0};
  if (argc > 3 && std::sscanf(argv[3], "%dx%d", &s.N, &s.K) != 2) {
    const int layer = std::atoi(argv[3]);
    if (layer >= 0 && layer < int(std::size(kBlockShapes))) s = kBlockShapes[layer];
  }
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0;
  const int kernel = argc > 5 ? std::atoi(argv[5]) : -1, cfg = argc > 6 ? std::atoi(argv[6]) : -1;
  const bool wide = rows > 16;  // a wide round's rows
  if (!t || s.N < 1 || s.K < 256 || s.K % 256 || rows < 1 || rows > kWideBenchRows || kernel > 5 ||
      cfg >= kBlocksRoundConfigCount || (cfg >= 0 && rows > kBlocksRoundConfigs[cfg].rows) ||
      (wide && (kernel >= 0 || cfg >= 0))) {
    std::printf("usage: cuda_bench round TYPE LAYER|NxK ROWS [KERNEL [CFG]]  (ROWS 1..16, at most CFG's, or a wide "
                "round's 17..%d; K %% 256 == 0)\n", kWideBenchRows);
    std::exit(2);
  }
  header();
  const int k_max = s.K, max_rows = kWideBenchRows;  // the scratch for the shape asked, any N x K
  void* mem = nullptr;
  const Scratch scratch = round_scratch(size_t(max_rows) * s.K, k_max, &mem);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
  // A wide round's launches: 16 rows each, or as many as a launch takes.
  KernelOptions strips = g_bench_opts, at_once = g_bench_opts;
  strips.round_wide = 16;
  at_once.round_wide = kRoundWideRows;
  Launch LS{0, &scratch, &strips}, LW{0, &scratch, &at_once};
  LS.round_rows = LW.round_rows = true;
  blocks_stage(x, k_max, s.K, rows, wide ? LW : L, true);
  const BlockLayout l = blocks_layout(t->dtype);
  const size_t wbytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
  std::vector<BlockMat> w = block_copies(*t, s);
  auto timed = [&](const Launch& on, const char* how) {
    size_t i = 0;
    auto run = [&] {
      BlockMat b = w[i++ % w.size()];
      b.q8 = true;
      if (cfg >= 0) gemm_blocks_round_q8_cfg(cfg, b, s.K, y, s.N, rows, false, on);
      else if (kernel >= 0) gemm_blocks_round_q8_kernel(kernel, b, s.K, y, s.N, rows, false, on);
      else gemm_blocks_staged(b, s.K, y, s.N, rows, false, on);
    };
    for (int k = 0; k < 20; ++k) run();
    const double ms = time_ms(run, 20);
    if (how)
      std::printf("%s %s %d x %d, %d rows, %s: %.1f us, %.0f GB/s\n", t->name, s.name, s.N, s.K, rows, how, ms * 1e3,
                  wbytes / (ms * 1e6));
    else
      std::printf("%s %s %d x %d, %d rows, kernel %d, configuration %d: %.1f us, %.0f GB/s\n", t->name, s.name, s.N,
                  s.K, rows, kernel, cfg, ms * 1e3, wbytes / (ms * 1e6));
    i = 0;
    run();
    std::vector<float> out(size_t(rows) * s.N);
    const size_t output_bytes = out.size() * sizeof(float);
    CK(cudaMemcpy(out.data(), y, output_bytes, cudaMemcpyDeviceToHost));
    if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); })) {
      std::fprintf(stderr, "non-finite output in %s round benchmark\n", t->name);
      std::exit(2);
    }
    const auto* bytes_out = reinterpret_cast<const uint8_t*>(out.data());
    uint64_t hash = 14695981039346656037ull;
    for (size_t j = 0; j < output_bytes; ++j) hash = (hash ^ bytes_out[j]) * 1099511628211ull;
    std::printf("checksum %016llx\n", static_cast<unsigned long long>(hash));
  };
  if (wide) {
    timed(LS, "16 rows a launch");
    const std::string how = std::to_string(kRoundWideRows) + " rows a launch";
    timed(LW, how.c_str());
  } else {
    timed(L, nullptr);
  }
  free_copies(w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// A round's MLP gate|up GEMM and its SwiGLU in 8 bits: cuda_bench glu GATE[:UP] I K ROWS.  us for the GEMM alone, the
// GEMM and swiglu_split, and the GEMM writing the SwiGLU itself (Launch::glu), whose 8-bit rows it checks against
// swiglu_split's, bit for bit.  UP: the up projection's own type (a launch each), else one run of 2 I columns.
void bench_glu(int argc, char** argv) {
  const BlockType *tg = nullptr, *tu = nullptr;
  const std::string types = argc > 2 ? argv[2] : "";
  const size_t colon = types.find(':');
  for (const BlockType& b : kBlockTypes) {
    if (types.substr(0, colon) == b.name) tg = &b;
    if (colon != std::string::npos && types.substr(colon + 1) == b.name) tu = &b;
  }
  const int I = argc > 3 ? std::atoi(argv[3]) : 0, K = argc > 4 ? std::atoi(argv[4]) : 0;
  const int rows = argc > 5 ? std::atoi(argv[5]) : 1;
  if (!tg || (colon != std::string::npos && !tu) || I < 64 || I % 64 || K < 256 || K % 256 || rows < 1 ||
      rows > 16) {
    std::printf("usage: cuda_bench glu GATE[:UP] I K ROWS  (I %% 64 == 0, K %% 256 == 0, ROWS 1..16)\n");
    std::exit(2);
  }
  header();
  // The round's rows in 8 bits (K values each) and its SwiGLU's (I each): the scratch grows to the wider.
  if (!bench_scratch_reserve(rows, std::max(I, K))) std::exit(2);
  const Launch L{0, &g_bench_scratch, &g_bench_opts};
  const Scratch& sc = g_bench_scratch;
  float *x, *y;
  CK(cudaMalloc(&x, size_t(rows) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(rows) * K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(rows) * 2 * I * 4));
  const int n = tu ? 2 : 1;
  std::vector<std::vector<BlockMat>> w(static_cast<size_t>(n));  // copies of each run, more than L2 holds
  const BlockType* ts[2] = {tg, tu};
  for (int r = 0; r < n; ++r) w[size_t(r)] = block_copies(*ts[r], Shape{"glu", n == 1 ? 2 * I : I, K});
  size_t i = 0;
  auto runs = [&] {
    std::vector<BlockMat> W;
    for (int r = 0; r < n; ++r) {
      BlockMat b = w[size_t(r)][i % w[size_t(r)].size()];
      b.q8 = true;
      W.push_back(b);
    }
    ++i;
    return W;
  };
  const RoundGlu glu{y, 2 * I, I};
  Launch fused = L;
  fused.glu = &glu;
  {  // the engine takes it at one row (gemm_blocks_round_glu_takes); the kernel, wherever the rules give a
     // configuration compiled with it
    const std::vector<BlockMat> W = runs();
    for (const BlockMat& b : W) {
      const int tuning = g_bench_opts.tuning;
      const BlocksRoundConfig& c = kBlocksRoundConfigs[std::max(0, gemm_blocks_round_default(tuning, b.dtype, b.rows,
                                                                                             rows))];
      if (gemm_blocks_round_default_kernel(tuning, b.dtype, b.rows, rows) != 0 || c.rows > 4 || c.parts != 1 ||
          c.staged == 2 || (n == 2 && I <= 2048)) {
        std::printf("the rules do not run this GEMM in a dp4a configuration compiled with a SwiGLU\n");
        std::exit(1);
      }
    }
    if (!gemm_blocks_round_glu_takes(W.data(), n, rows, I, L)) std::printf("(the engine takes it at one row only)\n");
  }
  auto gemm = [&](const Launch& on) {
    blocks_stage(x, K, K, rows, L, true);
    const std::vector<BlockMat> W = runs();
    gemm_blocks_staged_runs(W.data(), n, K, y, 2 * I, rows, false, on);
  };
  auto staging = [&] { blocks_stage(x, K, K, rows, L, true); };
  auto alone = [&] { gemm(L); };
  auto apart = [&] {
    gemm(L);
    swiglu_split(y, 2 * I, I, rows, L, true);
  };
  auto together = [&] { gemm(fused); };
  for (int k = 0; k < 20; ++k) apart(), together();
  const double t_stage = time_ms(staging, 50), t_alone = time_ms(alone, 50) - t_stage,
               t_apart = time_ms(apart, 50) - t_stage, t_fused = time_ms(together, 50) - t_stage;
  std::printf("%s%s%s I %d K %d, %d rows: GEMM %.1f us, GEMM + swiglu %.1f us, fused %.1f us (%+.1f)\n", tg->name,
              tu ? ":" : "", tu ? tu->name : "", I, K, rows, t_alone * 1e3, t_apart * 1e3, t_fused * 1e3,
              (t_fused - t_apart) * 1e3);
  auto q8_bytes = [&](const int8_t* q, const float* d, const float* s) {
    std::vector<uint8_t> b(size_t(rows) * I + size_t(rows) * I / 32 * 4 + size_t(rows) * I / 16 * 4);
    CK(cudaMemcpy(b.data(), q, size_t(rows) * I, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data() + size_t(rows) * I, d, size_t(rows) * I / 32 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data() + size_t(rows) * I * 9 / 8, s, size_t(rows) * I / 16 * 4, cudaMemcpyDeviceToHost));
    return b;
  };
  i = 0;
  apart();
  const std::vector<uint8_t> want = q8_bytes(sc.q8, sc.q8_scale, sc.q8_sums);
  i = 0;
  together();
  const bool same = q8_bytes(sc.q8_glu, sc.q8_glu_scale, sc.q8_glu_sums) == want;
  std::printf("%s: the fused SwiGLU's 8-bit rows are swiglu_split's\n", same ? "same bits" : "DIFFERENT");
  for (auto& c : w) free_copies(c);
  for (void* q : {(void*)x, (void*)y}) cudaFree(q);
  if (!same) std::exit(1);
}

// A stack of projections of one input (rows of different block types side by side) on the rows staged once, as the
// engine runs it (regions/linear.cpp gemm_packed: gemm_blocks_staged_runs): cuda_bench stack ROWS K TYPE:N [TYPE:N
// ...].  us for each run alone; for the stack a launch a run (KernelOptions::stacks off), what the runs after the
// first add to it against what their bytes take at the first run's rate (one launch for the whole stack could cost no
// less); and the stack as the engine runs it, with a run and the next in one launch where that pair is compiled,
// whose outputs it checks against the first's, bit for bit.
void bench_stack(int argc, char** argv) {
  struct Run {
    const BlockType* t = nullptr;
    int N = 0;
    std::vector<BlockMat> w;
    size_t bytes = 0;
  };
  const int rows = argc > 2 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0;
  std::vector<Run> runs;
  bool ok = rows >= 1 && rows <= 16 && K >= 256 && K % 256 == 0 && argc > 4;
  long long columns = 0;  // the outputs' row: every run's columns side by side (an int stride)
  for (int a = 4; ok && a < argc; ++a) {
    const std::string arg = argv[a];
    const size_t colon = arg.find(':');
    Run r;
    for (const BlockType& b : kBlockTypes)
      if (colon != std::string::npos && arg.substr(0, colon) == b.name) r.t = &b;
    r.N = colon == std::string::npos ? 0 : std::atoi(arg.c_str() + colon + 1);
    columns += r.N;
    ok = r.t && r.N >= 1 && columns <= std::numeric_limits<int>::max();
    runs.push_back(std::move(r));
  }
  if (!ok) {
    std::printf("usage: cuda_bench stack ROWS K TYPE:N [TYPE:N ...]  (ROWS 1..16; K %% 256 == 0)\n");
    std::exit(2);
  }
  header();
  const int k_max = K, max_rows = 16;  // the scratch for the shape asked, any K
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  int ldy = 0;
  for (Run& r : runs) {
    const BlockLayout l = blocks_layout(r.t->dtype);
    r.bytes = size_t(r.N) * K / l.values * (l.stride + 2 * l.scales);
    r.w = block_copies(r.t->dtype, r.N, K);
    ldy += r.N;
  }
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * ldy * 4));
  blocks_stage(x, k_max, K, rows, L, true);
  size_t i = 0;
  auto one = [&](size_t r, int n0) {
    BlockMat b = runs[r].w[i % runs[r].w.size()];
    b.q8 = true;
    gemm_blocks_staged(b, K, y + n0, ldy, rows, false, L);
  };
  std::vector<BlockMat> mats(runs.size());
  auto engine = [&] {
    for (size_t r = 0; r < runs.size(); ++r) {
      mats[r] = runs[r].w[i % runs[r].w.size()];
      mats[r].q8 = true;
    }
    gemm_blocks_staged_runs(mats.data(), int(mats.size()), K, y, ldy, rows, false, L);
    ++i;
  };
  auto outputs = [&](bool stacks) {  // the first copies' outputs
    g_bench_opts.stacks = stacks;
    CK(cudaMemset(y, 0xFF, size_t(rows) * ldy * 4));
    i = 0;
    engine();
    std::vector<float> out(size_t(rows) * ldy);
    CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
    return out;
  };
  const std::vector<float> apart = outputs(false), merged_out = outputs(true);
  const bool same = std::memcmp(apart.data(), merged_out.data(), apart.size() * 4) == 0;
  std::vector<double> alone;
  for (size_t r = 0; r < runs.size(); ++r) {
    auto run = [&] {
      one(r, 0);
      ++i;
    };
    for (int k = 0; k < 20; ++k) run();
    alone.push_back(time_ms(run, 40) * 1e3);
  }
  auto stack = [&] {
    int n0 = 0;
    for (size_t r = 0; r < runs.size(); ++r) {
      one(r, n0);
      n0 += runs[r].N;
    }
    ++i;
  };
  for (int k = 0; k < 20; ++k) stack();
  const double together = time_ms(stack, 40) * 1e3;
  g_bench_opts.stacks = true;
  for (int k = 0; k < 20; ++k) engine();
  const double merged = time_ms(engine, 40) * 1e3;
  size_t rest = 0;
  double sum = 0;
  for (size_t r = 0; r < runs.size(); ++r) {
    std::printf("  %s:%d alone %.2f us, %.0f GB/s\n", runs[r].t->name, runs[r].N, alone[r],
                runs[r].bytes / (alone[r] * 1e3));
    sum += alone[r];
    if (r) rest += runs[r].bytes;
  }
  const double at_first = rest / (runs[0].bytes / alone[0]);
  std::printf("stack, %d rows, K %d: %.2f us (alone, summed: %.2f); the runs after the first add %.2f us, their bytes "
              "at the first's rate %.2f; as the engine runs it %.2f us (%s bits)\n", rows, K, together, sum,
              together - alone[0], at_first, merged, same ? "the same" : "OTHER");
  for (Run& r : runs) free_copies(r.w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  if (!same) std::exit(1);
}

// A group's runs in one round launch: cuda_bench group TYPE K N:IN[,N:IN ...] [ROWS[,ROWS ...]] (run i: N columns on
// the rows of input IN, 0..2; K % 256 == 0; ROWS: 1, 2, 3, 4, 6, 8 and 16 unless given).  Per row count, us and GB/s
// of weights: a launch a run by each run's own rules (in turn, on one stream), the group as the rules run it (the
// kernel they name for the runs' columns together), every dp4a configuration that holds the rows and the split
// kernels either way round; and, with FLYX_BENCH_BUS, what the weights' bytes take at that many GB/s plus a
// microsecond.  The sets of weights rotate through more than L2 holds (FLYX_BENCH_L2 set: one set, read from
// L2, and the group launched as one whose weights were asked ahead, blocks_ahead); every launch's outputs are
// checked against a launch a run's on the first set (the same bits).  ROWS 17 to 48: a wide round's rows
// (Launch::round_rows): a launch a run and 16 rows (every such launch reads its run's weights), a launch a run of
// the rows a launch takes (option round_wide=32), the group in one launch of the split kernel (up to 32 rows), and
// the group as a wide round runs it with the option at 16 and at 32: a part of the rows a launch (round_parts).
void bench_group(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  const int K = argc > 3 ? std::atoi(argv[3]) : 0;
  std::vector<int> widths, input_of, row_counts;
  auto list = [](const char* arg, auto&& item) {  // the comma-separated items of arg
    std::stringstream in(arg);
    for (std::string part; std::getline(in, part, ',');) item(part);
  };
  int inputs = 0, columns = 0;
  if (argc > 4)
    list(argv[4], [&](const std::string& part) {
      int n = 0, in = 0;
      if (std::sscanf(part.c_str(), "%d:%d", &n, &in) < 1) n = 0;
      widths.push_back(n);
      input_of.push_back(in);
      inputs = std::max(inputs, in + 1);
      columns += n;
    });
  if (argc > 5) list(argv[5], [&](const std::string& part) { row_counts.push_back(std::atoi(part.c_str())); });
  else row_counts = {1, 2, 3, 4, 6, 8, 16};
  bool ok = t && K >= 256 && K % 256 == 0 && !widths.empty() && int(widths.size()) <= kRoundGroupRuns &&
            inputs <= kRoundGroupInputs && gemm_blocks_round_group_compiled(t ? t->dtype : 0);
  for (size_t i = 0; i < widths.size(); ++i) ok = ok && widths[i] >= 1 && widths[i] <= 65536 && input_of[i] >= 0;
  for (int rows : row_counts) ok = ok && rows >= 1 && rows <= kWideBenchRows;
  if (!ok) {
    std::printf("usage: cuda_bench group TYPE K N:IN[,N:IN ...] [ROWS[,ROWS ...]]  (a type compiled for groups; "
                "K %% 256 == 0; 1..%d runs on inputs 0..%d; ROWS 1..%d)\n", kRoundGroupRuns,
                kRoundGroupInputs - 1, kWideBenchRows);
    std::exit(2);
  }
  header();
  const int n = int(widths.size()), max_rows = kWideBenchRows;
  void* mem = nullptr;  // every input's rows of the widest round, staged one input after the other, any K
  const Scratch scratch = round_scratch(size_t(inputs) * max_rows * K, K, &mem);
  const Launch L{0, &scratch, &g_bench_opts};
  const BlockLayout l = blocks_layout(t->dtype);
  const size_t bytes = size_t(columns) * K / l.values * (l.stride + 2 * l.scales);
  const bool in_l2 = std::getenv("FLYX_BENCH_L2") != nullptr;
  const size_t sets = in_l2 ? 1 : (512ull << 20) / bytes + 1;  // more than L2 holds
  std::vector<std::vector<BlockMat>> w(n);
  for (int i = 0; i < n; ++i) {
    const size_t blocks = size_t(widths[i]) * K / l.values;
    for (size_t c = 0; c < sets; ++c) {
      uint8_t* data;
      uint16_t* scales;
      CK(cudaMalloc(&data, blocks * l.stride));
      CK(cudaMalloc(&scales, blocks * l.scales * 2));
      k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + uint32_t(c) + 977u * uint32_t(i), 0, 0);
      k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + uint32_t(c) + 977u * uint32_t(i));
      w[i].push_back({data, scales, t->dtype, widths[i], true});
    }
  }
  float *x, *y;
  CK(cudaMalloc(&x, size_t(inputs) * max_rows * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(inputs) * max_rows * K, 7u, -1.f, 2.f);
  std::vector<int> at(n);
  int floats = 0;
  for (int i = 0; i < n; ++i) at[i] = floats, floats += max_rows * widths[i];
  CK(cudaMalloc(&y, size_t(floats) * 4));
  std::printf("%s, K %d, %d runs (", t->name, K, n);
  for (int i = 0; i < n; ++i) std::printf("%s%d:%d", i ? ", " : "", widths[i], input_of[i]);
  std::printf("), %d inputs, %d columns, %.2f MB of weights", inputs, columns, bytes / 1e6);
  if (const char* given = std::getenv("FLYX_BENCH_BUS")) {
    const double bus = std::atof(given);
    std::printf(": %.2f us at %.0f GB/s plus 1 us", bytes / (bus * 1e3) + 1, bus);
  }
  std::printf("\n");
  size_t set = 0;
  RoundGroupRun runs[kRoundGroupRuns];
  auto take = [&](size_t c) {
    for (int i = 0; i < n; ++i) runs[i] = RoundGroupRun{w[i][c % sets], input_of[i], y + at[i], widths[i]};
  };
  for (int rows : row_counts) {
    // Input g's rows 16 at a time, where the group reads them (one input's after the other's, a row after the
    // other): staged as a round stages 16, and launched so by the rules.
    auto strips = [&](int g, auto&& strip) {
      for (int r0 = 0; r0 < rows; r0 += 16) {
        const Scratch in = round_rows_from(scratch, size_t(g) * rows + r0, K);
        Launch on = L;
        on.scratch = &in;
        strip(r0, std::min(16, rows - r0), on);
      }
    };
    for (int g = 0; g < inputs; ++g)
      strips(g, [&](int r0, int count, const Launch& on) {
        blocks_stage(x + (size_t(g) * max_rows + r0) * K, K, K, count, on, true);
      });
    auto alone = [&] {
      take(set++);
      for (int i = 0; i < n; ++i)
        strips(input_of[i], [&](int r0, int count, const Launch& on) {
          gemm_blocks_staged(runs[i].W, K, runs[i].y + size_t(r0) * runs[i].ldy, runs[i].ldy, count, false, on);
        });
    };
    auto outputs = [&](auto&& launch) {  // the first set's outputs
      CK(cudaMemset(y, 0xFF, size_t(floats) * 4));
      set = 0;
      launch();
      CK(cudaDeviceSynchronize());
      std::vector<float> out(static_cast<size_t>(floats));
      CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
      return out;
    };
    const std::vector<float> want = outputs(alone);
    bool same = true;
    // us of a way to run the group (0: it did not run), its outputs first held to a launch a run's.
    auto timed = [&](auto&& launch) {
      bool ran = true;
      const std::vector<float> got = outputs([&] {
        take(set++);
        ran = launch();
      });
      if (!ran) return 0.0;
      same = same && std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
      auto run = [&] {
        take(set++);
        launch();
      };
      for (int k = 0; k < 40; ++k) run();
      double best = 1e30;
      for (int pass = 0; pass < 3; ++pass) best = std::min(best, time_ms(run, 100) * 1e3);
      return best;
    };
    auto line = [&](const std::string& what, double us) {
      if (us > 0) std::printf("  %2d rows  %-44s %7.2f us  %5.0f GB/s\n", rows, what.c_str(), us, bytes / (us * 1e3));
    };
    for (int k = 0; k < 40; ++k) alone();
    double alone_us = 1e30;
    for (int pass = 0; pass < 3; ++pass) alone_us = std::min(alone_us, time_ms(alone, 100) * 1e3);
    line(rows > 16 ? "a launch a run and 16 rows (each run's rules)" : "a launch a run (each run's rules)", alone_us);
    if (rows > 16) {  // a wide round's rows: the launches the option gives them
      KernelOptions at_once = g_bench_opts, strips16 = g_bench_opts;
      at_once.round_wide = kRoundWideRows;
      strips16.round_wide = 16;
      Launch LW{0, &scratch, &at_once}, LS{0, &scratch, &strips16};
      LW.round_rows = LS.round_rows = true;
      char wide_name[96];
      std::snprintf(wide_name, sizeof wide_name, "a launch a run, %d rows a launch", kRoundWideRows);
      line(wide_name, timed([&] {
        for (int i = 0; i < n; ++i) {
          const Scratch in = round_rows_from(scratch, size_t(input_of[i]) * rows, K);
          Launch on = LW;
          on.scratch = &in;
          gemm_blocks_staged(runs[i].W, K, runs[i].y, runs[i].ldy, rows, false, on);
        }
        return true;
      }));
      if (rows <= kRoundWideRows)  // (one part: every input's rows one after the other, as staged above)
        line("the group in one launch (split, 16 rows a slice)",
             timed([&] { return gemm_blocks_round_group_split(false, runs, n, inputs, K, rows, LW); }));
      // The group as a wide round runs it: the rows staged a part after the other (round_parts), a part's inputs one
      // after the other, and a part a launch.
      auto parts_of = [&](const Launch& on) {
        RoundPart parts[kRoundParts16];
        const int count = round_parts(rows, on, parts);
        for (int p = 0; p < count; ++p)
          for (int g = 0; g < inputs; ++g)
            for (int a = 0; a < parts[p].rows; a += 16) {
              const Scratch in = round_rows_from(
                  scratch, size_t(inputs) * parts[p].row0 + size_t(g) * parts[p].rows + a, K);
              Launch to = L;
              to.scratch = &in;
              blocks_stage(x + (size_t(g) * max_rows + parts[p].row0 + a) * K, K, K, std::min(16, parts[p].rows - a),
                           to, true);
            }
        return count;
      };
      for (const Launch* on : {&LS, &LW}) {
        const int count = parts_of(*on);
        std::snprintf(wide_name, sizeof wide_name, "the group, %d rows a launch (%d launch%s%s)", round_wide_rows(*on),
                      count, count == 1 ? "" : "es",
                      gemm_blocks_round_group_takes(runs, n, inputs, K, rows, *on) ? "" : ", or a launch a run");
        line(wide_name, timed([&] {
          gemm_blocks_round_group(runs, n, inputs, K, rows, *on);
          return true;
        }));
      }
      std::printf("  %2d rows  %s bits as a launch a run and 16 rows\n", rows, same ? "the same" : "OTHER");
      if (!same) std::exit(1);
      continue;
    }
    const int kernel = gemm_blocks_round_default_kernel(g_bench_opts.tuning, t->dtype, columns, rows);
    const int rule = gemm_blocks_round_default(g_bench_opts.tuning, t->dtype, columns, rows);
    char name[96];
    std::snprintf(name, sizeof name, "the rules' (kernel %d, configuration %d): %s", kernel, rule,
                  gemm_blocks_round_group_takes(runs, n, inputs, K, rows, L) ? "one launch" : "a launch a run");
    line(name, timed([&] {
      gemm_blocks_round_group(runs, n, inputs, K, rows, L, in_l2);
      return true;
    }));
    for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
      const BlocksRoundConfig& cfg = kBlocksRoundConfigs[c];
      if (rows > cfg.rows) continue;
      std::snprintf(name, sizeof name, "dp4a %2d: rows %d columns %d ahead %d warps %d staged %d parts %d", c, cfg.rows,
                    cfg.columns, cfg.ahead, cfg.warps, cfg.staged, cfg.parts);
      line(name, timed([&] { return gemm_blocks_round_group_cfg(c, runs, n, inputs, K, rows, L, in_l2); }));
    }
    line("split", timed([&] { return gemm_blocks_round_group_split(false, runs, n, inputs, K, rows, L, in_l2); }));
    line("split, the columns in the MMA's first operand",
         timed([&] { return gemm_blocks_round_group_split(true, runs, n, inputs, K, rows, L, in_l2); }));
    std::printf("  %2d rows  %s bits as a launch a run\n", rows, same ? "the same" : "OTHER");
    if (!same) std::exit(1);
  }
  for (auto& copies : w) free_copies(copies);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// gemm_q8_0_pass's tiles against the configuration the table's blocks_q8 rules give k_gemm_blocks_q8, by rows: the
// median of 7 timings in turns, us a GEMM, and whether the two gave the same bits.
void bench_passtiles(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  if (!t || argc < 4 ||
      (t->dtype != FLYX_DT_GGML_Q8_0 && t->dtype != FLYX_DT_GGML_Q5_0 && t->dtype != FLYX_DT_GGML_Q4_0 &&
       t->dtype != FLYX_DT_GGML_IQ4_NL)) {
    std::fprintf(stderr, "usage: cuda_bench passtiles Q8_0|Q5_0|Q4_0|IQ4_NL NxK...\n");
    std::exit(2);
  }
  header();
  const int max_rows = 8192;
  for (int a = 3; a < argc; ++a) {
    int N = 0, K = 0;
    const int whole = t->dtype == FLYX_DT_GGML_Q8_0 || t->dtype == FLYX_DT_GGML_Q4_0 ? 64 : 128;  // the kernel's K
    if (std::sscanf(argv[a], "%dx%d", &N, &K) != 2 || N < 1024 || K < 128 || K % whole) {
      std::fprintf(stderr, "passtiles: %s is no NxK of 1,024 columns or more and K a multiple of %d\n", argv[a], whole);
      std::exit(2);
    }
    void* mem = nullptr;
    const size_t bytes = scratch_bytes(max_rows, K);
    CK(cudaMalloc(&mem, bytes));
    const Scratch scratch = scratch_in(mem, bytes, max_rows, K);
    const Launch L{0, &scratch, &g_bench_opts};
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * K * 4));
    CK(cudaMalloc(&y, size_t(max_rows) * N * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * K, 7u, -1.f, 2.f);
    std::vector<BlockMat> w = block_copies(t->dtype, N, K);
    for (BlockMat& b : w) b.q8 = true;
    for (int rows : {24, 32, 64, 96, 128, 192, 256, 384, 512, 588, 1024, 2048, 4096, 8192}) {
      blocks_stage(x, K, K, rows, L, true);
      const int cfg = gemm_blocks_q8_default(g_bench_opts.tuning, t->dtype, N, rows);
      size_t i = 0;
      auto blocks = [&] { gemm_blocks_q8_cfg(cfg, w[i++ % w.size()], K, y, N, rows, false, L); };
      auto tiles = [&] { gemm_q8_0_pass(w[i++ % w.size()], K, y, N, rows, false, L); };
      std::vector<double> tb, tp;
      for (int n = 0; n < 7; ++n) tb.push_back(time_ms(blocks, 10)), tp.push_back(time_ms(tiles, 10));
      std::sort(tb.begin(), tb.end()), std::sort(tp.begin(), tp.end());
      auto result = [&](auto&& gemm) {
        i = 0;
        gemm();
        std::vector<uint8_t> out(size_t(rows) * N * 4);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
        return out;
      };
      const bool same = result(blocks) == result(tiles);
      std::printf("%-5s %6d x %5d r%-5d blocks_q8 %8.1f us, pass tiles %8.1f us (%+5.1f%%), %s bits\n", t->name, N, K,
                  rows, tb[3] * 1e3, tp[3] * 1e3, 100 * (tp[3] / tb[3] - 1), same ? "the same" : "OTHER");
    }
    free_copies(w);
    for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  }
}

// The orders of gemm_q8_0_pass's tiles on one layer, by rows: the column tiles fastest (band 1), bands of 8 to 64
// tiles of rows, and the launcher's own choice (pass_band: by the weights' size and the device's L2); medians of 7
// timings in turns, us a GEMM, and whether every order gave the first one's bits.
void bench_passbands(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  if (!t || argc < 4 ||
      (t->dtype != FLYX_DT_GGML_Q8_0 && t->dtype != FLYX_DT_GGML_Q5_0 && t->dtype != FLYX_DT_GGML_Q4_0 &&
       t->dtype != FLYX_DT_GGML_IQ4_NL)) {
    std::fprintf(stderr, "usage: cuda_bench passbands Q8_0|Q5_0|Q4_0|IQ4_NL NxK...\n");
    std::exit(2);
  }
  header();
  const int max_rows = 8192;
  const int bands[] = {1, 8, 16, 32, 64, 0};  // 0: the launcher's
  for (int a = 3; a < argc; ++a) {
    int N = 0, K = 0;
    if (std::sscanf(argv[a], "%dx%d", &N, &K) != 2 || N < 1024 || K < 128 || K % 128) {
      std::fprintf(stderr, "passbands: %s is no NxK of 1,024 columns or more and K a multiple of 128\n", argv[a]);
      std::exit(2);
    }
    void* mem = nullptr;
    const size_t bytes = scratch_bytes(max_rows, K);
    CK(cudaMalloc(&mem, bytes));
    const Scratch scratch = scratch_in(mem, bytes, max_rows, K);
    const Launch L{0, &scratch, &g_bench_opts};
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * K * 4));
    CK(cudaMalloc(&y, size_t(max_rows) * N * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * K, 7u, -1.f, 2.f);
    std::vector<BlockMat> w = block_copies(t->dtype, N, K);
    for (BlockMat& b : w) b.q8 = true;
    const BlockLayout layout = blocks_layout(t->dtype);
    const size_t weights = size_t(N) * (K / layout.values) * layout.bytes;
    std::printf("%-5s %6d x %5d, weights %.1f MB; us a GEMM: columns fastest | bands of 8 | 16 | 32 | 64 | "
                "the launcher's\n",
                t->name, N, K, weights / 1e6);
    for (int rows : {1024, 2048, 4096, 8192}) {
      blocks_stage(x, K, K, rows, L, true);
      size_t i = 0;
      std::vector<double> ms[std::size(bands)];
      for (int n = 0; n < 7; ++n)
        for (size_t b = 0; b < std::size(bands); ++b)
          ms[b].push_back(time_ms(
              [&] { gemm_q8_0_pass(w[i++ % w.size()], K, y, N, rows, false, L, -1, 0, nullptr, bands[b]); }, 10));
      std::vector<uint8_t> first;
      bool same = true;
      for (const int band : bands) {
        gemm_q8_0_pass(w[0], K, y, N, rows, false, L, -1, 0, nullptr, band);
        std::vector<uint8_t> out(size_t(rows) * N * 4);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
        if (first.empty()) first = std::move(out);
        else same = same && out == first;
      }
      std::printf("  r%-5d", rows);
      for (auto& m : ms) {
        std::sort(m.begin(), m.end());
        std::printf(" %9.1f", m[3] * 1e3);
      }
      std::printf("  %s bits\n", same ? "the same" : "OTHER");
    }
    free_copies(w);
    for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  }
}

// Prefill blocks_q8 vs gemm_blocks_decode_once across row counts for any GGML block type and (N, K) shape:
// verifies bit-equivalence / max diff vs blocks_q8, prints decode-once workspace bytes, and computes the crossover
// row count (behind [[blocks_decode_once]] in per-GPU tables).
void bench_decode_once(int argc, char** argv) {
  auto usage = [] {
    std::fprintf(stderr,
                 "usage: cuda_bench decode_once [TYPE[,TYPE...]|all] [NxK|LAYER ...] "
                 "[--rows R1,R2,...] [--samples S] [--reps R]\n");
  };
  std::vector<int> rows_list{17, 32, 64, 96, 128, 192, 256, 384, 512, 1024, 2048};
  int samples = 7, reps = 10;
  std::vector<std::string> pos;
  for (int a = 2; a < argc; ++a) {
    const std::string arg = argv[a];
    if (arg == "-h" || arg == "--help") {
      usage();
      std::exit(0);
    }
    if (arg == "--rows") {
      if (a + 1 >= argc) {
        usage();
        std::exit(2);
      }
      rows_list = parse_rows_csv(argv[++a], 17, 16384, "decode_once");
    } else if (arg == "--samples") {
      if (a + 1 >= argc || (samples = std::atoi(argv[++a])) < 1) {
        std::fprintf(stderr, "decode_once: --samples requires an integer >= 1\n");
        std::exit(2);
      }
    } else if (arg == "--reps") {
      if (a + 1 >= argc || (reps = std::atoi(argv[++a])) < 1) {
        std::fprintf(stderr, "decode_once: --reps requires an integer >= 1\n");
        std::exit(2);
      }
    } else if (arg.rfind("--", 0) == 0) {
      std::fprintf(stderr, "decode_once: unknown option \"%s\"\n", arg.c_str());
      usage();
      std::exit(2);
    } else {
      pos.push_back(arg);
    }
  }
  std::sort(rows_list.begin(), rows_list.end());
  rows_list.erase(std::unique(rows_list.begin(), rows_list.end()), rows_list.end());

  const std::string type_arg = pos.empty() ? "all" : pos[0];
  std::vector<const BlockType*> types;
  if (type_arg == "all") {
    for (const BlockType& b : kBlockTypes)
      if (gemm_blocks_decode_once_supported(b.dtype, 256)) types.push_back(&b);
  } else {
    for (const std::string& tok : split_csv(type_arg)) {
      const BlockType* found = nullptr;
      for (const BlockType& b : kBlockTypes)
        if (tok == b.name) found = &b;
      if (!found) {
        std::fprintf(stderr, "decode_once: unknown GGML block type \"%s\"\n", tok.c_str());
        std::exit(2);
      }
      types.push_back(found);
    }
    if (types.empty()) {
      usage();
      std::exit(2);
    }
  }

  struct NamedShape {
    std::string name;
    int N, K;
  };
  std::vector<NamedShape> shapes;
  if (pos.size() > 1) {
    for (size_t k = 1; k < pos.size(); ++k) {
      const std::string& arg = pos[k];
      int N = 0, K = 0;
      if (std::sscanf(arg.c_str(), "%dx%d", &N, &K) == 2) {
        if (N < 1 || K < 32 || K % 32 != 0) {
          std::fprintf(stderr, "decode_once: invalid shape \"%s\" (expected NxK with N>=1, K%%32==0)\n", arg.c_str());
          std::exit(2);
        }
        shapes.push_back({arg, N, K});
      } else {
        char* end = nullptr;
        const long layer = std::strtol(arg.c_str(), &end, 10);
        if (!end || *end != '\0' || layer < 0 || layer >= long(std::size(kBlockShapes))) {
          std::fprintf(stderr, "decode_once: invalid shape or layer index \"%s\"\n", arg.c_str());
          std::exit(2);
        }
        const Shape& ks = kBlockShapes[size_t(layer)];
        shapes.push_back({ks.name, ks.N, ks.K});
      }
    }
  } else {
    const Shape defaults[] = {
        {"27b gate|up", 34816, 5120}, {"27b gate/up", 17408, 5120}, {"27b down", 5120, 17408},
        {"27b attn q", 12288, 5120},  {"27b gdn qkv", 10240, 5120}, {"27b gdn z", 6144, 5120},
        {"27b gdn out", 5120, 6144},  {"27b attn k", 1024, 5120},   {"4b gate/up", 9216, 2560},
        {"4b down", 2560, 9216},
    };
    for (const Shape& ks : defaults) shapes.push_back({ks.name, ks.N, ks.K});
  }

  header();
  blocks_init();
  std::printf("blocks_q8 vs gemm_blocks_decode_once: median of %d interleaved samples (%d reps each), "
              "rotating weight copies (>512 MiB)\n",
              samples, reps);
  const int max_rows = rows_list.back();
  int failures = 0;

  for (const BlockType* t : types) {
    const BlockLayout layout = blocks_layout(t->dtype);
    for (const NamedShape& s : shapes) {
      if (s.K % layout.values != 0) {
        std::printf("\n== %-7s %-12s %6d x %-5d  skipped: K=%d is not a multiple of block size %d ==\n", t->name,
                    s.name.c_str(), s.N, s.K, s.K, layout.values);
        continue;
      }
      const bool supported = gemm_blocks_decode_once_supported(t->dtype, s.K);
      const size_t codes_bytes = supported ? gemm_blocks_decode_once_codes_bytes(t->dtype, s.N, s.K) : 0;
      const size_t scales_bytes = supported ? gemm_blocks_decode_once_scales_bytes(t->dtype, s.N, s.K) : 0;
      const size_t work_bytes = codes_bytes + scales_bytes;
      const int runs = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K);
      const int min_rows = supported ? gemm_blocks_decode_once_min_rows(g_bench_opts.tuning, t->dtype, s.N, s.K)
                                     : std::numeric_limits<int>::max();
      const std::string min_str =
          min_rows == std::numeric_limits<int>::max() ? "off" : std::to_string(min_rows);
      if (supported) {
        std::printf("\n== %-7s %-12s %6d x %-5d  runs=%d  table_min=%s  "
                    "workspace=%zu B (%.2f MiB: codes %zu B + scales %zu B) ==\n"
                    "  rows     q8_us     do_us  speedup  q8_TOPS  do_TOPS  bit_diffs    max_diff  checksum          "
                    "check\n",
                    t->name, s.name.c_str(), s.N, s.K, runs, min_str.c_str(), work_bytes,
                    double(work_bytes) / (1024.0 * 1024.0), codes_bytes, scales_bytes);
      } else {
        std::printf("\n== %-7s %-12s %6d x %-5d  runs=%d  decode_once unsupported "
                    "(requires MINS=0, kValues=256, K%%256==0; timing blocks_q8 only) ==\n"
                    "  rows     q8_us  q8_TOPS  checksum          check\n",
                    t->name, s.name.c_str(), s.N, s.K, runs);
      }

      void* sc_mem = nullptr;
      const size_t sc_bytes = scratch_bytes(max_rows, s.K);
      CK(cudaMalloc(&sc_mem, sc_bytes));
      Scratch scratch = scratch_in(sc_mem, sc_bytes, max_rows, s.K);
      int8_t* w_q8 = nullptr;
      float* w_sc = nullptr;
      if (supported) {
        CK(cudaMalloc(&w_q8, codes_bytes));
        CK(cudaMalloc(&w_sc, scales_bytes));
        scratch.w_stage_q8 = w_q8;
        scratch.w_stage_scale = w_sc;
        scratch.w_stage_q8_cap = codes_bytes;
        scratch.w_stage_scale_cap = scales_bytes;
      }
      const Launch L{0, &scratch, &g_bench_opts};
      float *x = nullptr, *y = nullptr;
      CK(cudaMalloc(&x, size_t(max_rows) * size_t(s.K) * sizeof(float)));
      CK(cudaMalloc(&y, size_t(max_rows) * size_t(s.N) * sizeof(float)));
      k_fill_f<<<64, 256>>>(x, size_t(max_rows) * size_t(s.K), 7u, -1.f, 2.f);
      std::vector<BlockMat> w = block_copies(t->dtype, s.N, s.K);
      for (BlockMat& b : w) b.q8 = true;

      struct RowOutcome {
        int rows;
        bool do_faster;
      };
      std::vector<RowOutcome> outcomes;
      for (int rows : rows_list) {
        blocks_stage(x, s.K, s.K, rows, L, true);
        const int cfg = gemm_blocks_q8_default(g_bench_opts.tuning, t->dtype, s.N, rows);
        size_t idx = 0;
        auto run_q8 = [&] { gemm_blocks_q8_cfg(cfg, w[idx++ % w.size()], s.K, y, s.N, rows, false, L); };
        auto capture_copy0 = [&](auto&& fn, std::vector<float>& host_out) {
          const size_t n = size_t(rows) * size_t(s.N);
          CK(cudaMemset(y, 0xFF, n * sizeof(float)));
          idx = 0;
          fn();
          CK(cudaDeviceSynchronize());
          host_out.resize(n);
          CK(cudaMemcpy(host_out.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost));
        };

        std::vector<float> ref;
        capture_copy0(run_q8, ref);
        const double ops = 2.0 * double(rows) * double(s.N) * double(s.K);

        if (!supported) {
          bool finite = true;
          for (float v : ref)
            if (!std::isfinite(v)) {
              finite = false;
              break;
            }
          if (!finite) ++failures;
          const uint64_t ref_hash = fnv1a_bytes(ref.data(), ref.size() * sizeof(float));
          std::vector<double> t_q8;
          t_q8.reserve(size_t(samples));
          for (int k = 0; k < samples; ++k) t_q8.push_back(time_ms(run_q8, reps));
          std::sort(t_q8.begin(), t_q8.end());
          const double q8_ms = t_q8[size_t(samples / 2)];
          std::printf("%6d %9.1f %8.2f  %016llx  %s\n", rows, q8_ms * 1e3, ops / (q8_ms * 1e9),
                      static_cast<unsigned long long>(ref_hash), finite ? "ok" : "NAN/INF");
          std::fflush(stdout);
          continue;
        }

        auto run_do = [&] { gemm_blocks_decode_once(w[idx++ % w.size()], s.K, y, s.N, rows, false, L); };
        std::vector<float> got;
        capture_copy0(run_do, got);
        size_t bit_diffs = 0, non_finite = 0;
        float max_diff = 0.f;
        for (size_t k = 0; k < ref.size(); ++k) {
          if (!std::isfinite(ref[k]) || !std::isfinite(got[k])) ++non_finite;
          uint32_t a_bits = 0, b_bits = 0;
          std::memcpy(&a_bits, &ref[k], sizeof(uint32_t));
          std::memcpy(&b_bits, &got[k], sizeof(uint32_t));
          if (a_bits != b_bits) {
            ++bit_diffs;
            const float d = std::fabs(ref[k] - got[k]);
            if (d > max_diff) max_diff = d;
          }
        }
        const uint64_t got_hash = fnv1a_bytes(got.data(), got.size() * sizeof(float));
        const char* status = non_finite ? "NAN/INF" : (bit_diffs ? "DIFF!" : "ok");
        if (bit_diffs > 0 || non_finite > 0) ++failures;

        std::vector<double> t_q8, t_do;
        t_q8.reserve(size_t(samples));
        t_do.reserve(size_t(samples));
        for (int k = 0; k < samples; ++k) {
          if ((k & 1) == 0) {
            t_q8.push_back(time_ms(run_q8, reps));
            t_do.push_back(time_ms(run_do, reps));
          } else {
            t_do.push_back(time_ms(run_do, reps));
            t_q8.push_back(time_ms(run_q8, reps));
          }
        }
        std::sort(t_q8.begin(), t_q8.end());
        std::sort(t_do.begin(), t_do.end());
        const double q8_ms = t_q8[size_t(samples / 2)];
        const double do_ms = t_do[size_t(samples / 2)];
        const double speedup = q8_ms / do_ms;
        outcomes.push_back({rows, do_ms < q8_ms});
        std::printf("%6d %9.1f %9.1f %7.3fx %8.2f %8.2f %10zu %11.3e  %016llx  %s\n", rows, q8_ms * 1e3, do_ms * 1e3,
                    speedup, ops / (q8_ms * 1e9), ops / (do_ms * 1e9), bit_diffs, double(max_diff),
                    static_cast<unsigned long long>(got_hash), status);
        std::fflush(stdout);
      }

      if (supported && !outcomes.empty()) {
        int first_win = -1, last_lose = -1, stable_win = -1;
        for (const RowOutcome& o : outcomes) {
          if (o.do_faster && first_win < 0) first_win = o.rows;
          if (!o.do_faster) last_lose = o.rows;
        }
        for (size_t k = 0; k < outcomes.size(); ++k) {
          bool all_win = true;
          for (size_t j = k; j < outcomes.size(); ++j)
            if (!outcomes[j].do_faster) {
              all_win = false;
              break;
            }
          if (all_win) {
            stable_win = outcomes[k].rows;
            break;
          }
        }
        const std::string fw_str = first_win < 0 ? "none" : std::to_string(first_win);
        const std::string ll_str = last_lose < 0 ? "none" : std::to_string(last_lose);
        if (stable_win < 0) {
          std::printf("  crossover: none (decode_once slower at max sampled rows %d; first_win=%s, table_min=%s)\n",
                      outcomes.back().rows, fw_str.c_str(), min_str.c_str());
        } else {
          std::printf("  crossover: stable_win >= %d (first_win=%s, last_lose=%s, table_min=%s)\n", stable_win,
                      fw_str.c_str(), ll_str.c_str(), min_str.c_str());
        }
        std::fflush(stdout);
      }

      free_copies(w);
      CK(cudaFree(x));
      CK(cudaFree(y));
      CK(cudaFree(sc_mem));
      if (w_q8) CK(cudaFree(w_q8));
      if (w_sc) CK(cudaFree(w_sc));
    }
  }
  if (failures > 0) {
    std::fprintf(stderr, "decode_once: %d bit-equivalence/finiteness failure(s) detected\n", failures);
    std::exit(1);
  }
}

// One prefill pass's GEMM on one layer with inputs in 8 bits, for a profiler: cuda_bench pass TYPE LAYER|NxK ROWS
// (LAYER as for `round`, ROWS 17..8192): 10 runs to settle, 10 timed (ms and int8 TOPS of 2 M N K), then one more on
// the first copy of the weights whose outputs' FNV-1a hash it prints, as `round` does.
void bench_pass(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  Shape s{"NxK", 0, 0};
  if (argc > 3 && std::sscanf(argv[3], "%dx%d", &s.N, &s.K) != 2) {
    const int layer = std::atoi(argv[3]);
    if (layer >= 0 && layer < int(std::size(kBlockShapes))) s = kBlockShapes[layer];
  }
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0;
  if (!t || s.N < 1 || s.K < 256 || s.K % 256 || rows < 17 || rows > 8192) {
    std::printf("usage: cuda_bench pass TYPE LAYER|NxK ROWS  (ROWS 17..8192; K %% 256 == 0)\n");
    std::exit(2);
  }
  header();
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(rows, s.K);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, rows, s.K);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(rows) * s.K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(rows) * s.K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(rows) * s.N * 4));
  blocks_stage(x, s.K, s.K, rows, L, true);
  std::vector<BlockMat> w = block_copies(*t, s);
  size_t i = 0;
  auto run = [&] {
    BlockMat b = w[i++ % w.size()];
    b.q8 = true;
    gemm_blocks_staged(b, s.K, y, s.N, rows, false, L);
  };
  for (int k = 0; k < 10; ++k) run();
  const double ms = time_ms(run, 10);
  std::printf("%s %s %d x %d, %d rows: %.3f ms, %.1f TOPS\n", t->name, s.name, s.N, s.K, rows, ms,
              2.0 * rows * s.N * s.K / (ms * 1e9));
  i = 0;
  run();
  std::vector<uint8_t> out(size_t(rows) * s.N * 4);
  CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
  uint64_t hash = 14695981039346656037ull;
  for (uint8_t b : out) hash = (hash ^ b) * 1099511628211ull;
  std::printf("checksum %016llx\n", static_cast<unsigned long long>(hash));
  free_copies(w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// The prefill GEMM with inputs in 8 bits on the layers above (type T, else IQ2_XXS): every configuration with K in
// 1, 2, 4, 8 and 16 runs, in turn / side by side, at passes of 32, 64, 128 and 512 rows; ms a GEMM.  The numbers behind
// variants' blocks_q8 and blocks_q8_runs: runs other than the table's give other bits, and are only timed here.
// table_only: each configuration with the table's runs, run as the launch chooses (the numbers behind blocks_q8).
void bench_q8runs(const char* only, bool table_only) {
  header();
  const int k_max = 17408, max_rows = 512;
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * 17408 * 4));
  std::printf("ms a GEMM; runs R: in turn/side by side (/= the scratch cannot hold the parts: in turn);\n"
              "* the defaults' configuration, [R] the table's runs\n");
  for (const BlockType& t : kBlockTypes) {
    if (only ? std::string(only) != t.name : t.dtype != FLYX_DT_GGML_IQ2_XXS) continue;
    for (const Shape& s : kBlockShapes) {
      if (s.N > 100000) continue;  // the head runs as rounds
      std::vector<BlockMat> w = block_copies(t, s);
      size_t i = 0;
      const int table = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K), windows = (s.K + 255) / 256;
      for (int rows : {32, 64, 128, 512}) {
        blocks_stage(x, k_max, s.K, rows, L, true);
        for (int c = 0; c < kBlocksQ8ConfigCount; ++c) {
          std::printf("%-8s %-13s %6d x %5d r%-4d bn%-3d qk%-3d bm%-3d%s", t.name, s.name, s.N, s.K, rows,
                      kBlocksQ8Configs[c].bn, kBlocksQ8Configs[c].qk, kBlocksQ8Configs[c].bm,
                      c == gemm_blocks_q8_default(g_bench_opts.tuning, t.dtype, s.N, rows) ? "*" : " ");
          if (table_only) {
            const double ms = time_ms([&] {
              BlockMat b = w[i++ % w.size()];
              b.q8 = true;
              gemm_blocks_q8_cfg(c, b, s.K, y, s.N, rows, false, L);
            }, 10);
            std::printf(" | the table's %d runs %.3f\n", table, ms);
            continue;
          }
          for (int runs : {1, 2, 4, 8, 16}) {
            if (runs > windows) break;
            std::printf(" |%s%d%s", runs == table ? "[" : " ", runs, runs == table ? "]" : " ");
            for (int spread : {0, 1}) {
              if (runs == 1 && spread) break;
              if (spread && size_t(runs) * rows * s.N > scratch.q8_parts_cap) {
                std::printf("/=    ");
                break;
              }
              const double ms = time_ms([&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                gemm_blocks_q8_cfg(c, b, s.K, y, s.N, rows, false, L, spread, runs);
              }, 10);
              std::printf("%s%.3f", spread ? "/" : " ", ms);
            }
          }
          std::printf("\n");
        }
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// The drafts' two-stage head on Qwen3.5's head shape: the 1-bit rough GEMM
// and the whole draft_pick, against the NVFP4 head GEMM they replace; us.
// The drafts' exact candidate scores on a packed head (dots_blocks, draft_pick_blocks' second stage): the 27B's
// Q4_K head (248320 x 5120), 512 candidates a row at random, rows 1 and 7 (an MTP draft; a DFlash2 block's); us.
void bench_dots() {
  header();
  const int N = 248320, K = 5120, cap = kDraftCandCap;
  std::vector<BlockMat> w = block_copies(FLYX_DT_GGML_Q4_K, N, K);
  const size_t ld = 3 * cap;
  std::vector<int> buf(16 * ld, 0);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < cap; ++c) buf[r * ld + c] = int((uint32_t(r * 7919 + c) * 2654435761u) % uint32_t(N));
    buf[r * ld + 2 * cap] = cap;
  }
  int* dbuf;
  CK(cudaMalloc(&dbuf, buf.size() * 4));
  CK(cudaMemcpy(dbuf, buf.data(), buf.size() * 4, cudaMemcpyHostToDevice));
  float* x;
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(16) * K, 7u, -1.f, 2.f);
  std::printf("dots_blocks, the 27B's Q4_K head, %d candidates a row, us:", cap);
  for (int rows : {1, 7}) {
    const double ms = time_ms([&] { dots_blocks(w[0], K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap),
                                                ld, cap, x, K, rows, 0); }, 20);
    std::printf(" %d rows %.1f%s", rows, ms * 1e3, rows == 7 ? "\n" : ",");
  }
  free_copies(w);
  for (void* q : {(void*)dbuf, (void*)x}) cudaFree(q);
}

void bench_pick() {
  header();
  const int N = 248320, K = 2560;
  bf16* w;
  CK(cudaMalloc(&w, size_t(N) * K * 2));
  k_fill_bf16<<<1024, 256>>>(w, size_t(N) * K, 101u, -0.05f, 0.1f);
  SignHead h;
  CK(cudaMalloc(&h.bits, sign_head_bytes(N, K)));
  CK(cudaMalloc(&h.scales, sign_head_bytes(N, K)));
  make_sign_head(w, N, K, &h, 0);
  uint8_t *q, *s;
  float* rs;
  CK(cudaMalloc(&q, size_t(N) * K / 2));
  CK(cudaMalloc(&s, size_t(N) * K / 16));
  CK(cudaMalloc(&rs, size_t(N) * 4));
  quantize_nvfp4(w, N, K, q, s, rs, 0);
  float *x, *rough;
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(16) * K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&rough, size_t(16) * N * 4));
  int* idx;
  float* val;
  CK(cudaMalloc(&idx, 16 * 16 * 4));
  CK(cudaMalloc(&val, 16 * 16 * 4));
  std::printf("draft head %d x %d, us: NVFP4 head GEMM | 1-bit rough GEMM | draft_pick (rough + pick)\n", N, K);
  for (int rows : {1, 4, 7, 15}) {
    const double a = time_ms([&] { gemm_fp4(x, K, q, s, rs, N, K, rough, N, rows, false, BL(0)); }, 20);
    const double b = time_ms([&] { gemm_sign_rough(x, K, h, N, K, rough, N, rows, BL(0)); }, 20);
    const double c = time_ms([&] { draft_pick(x, K, h, w, N, K, rows, rows == 1 ? 1 : 16, idx, val, rough, BL(0)); }, 20);
    std::printf("  rows %2d: %7.1f | %7.1f | %7.1f\n", rows, a * 1e3, b * 1e3, c * 1e3);
  }
  {  // the 27B's hidden size (its head packed: the rough GEMM alone, on a 1-bit copy of random signs)
    const int K2 = 5120;
    SignHead h2;
    CK(cudaMalloc(&h2.bits, sign_head_bytes(N, K2)));
    CK(cudaMalloc(&h2.scales, sign_head_bytes(N, K2)));
    k_fill_f<<<1024, 256>>>(reinterpret_cast<float*>(h2.bits), sign_head_bytes(N, K2) / 4, 11u, -1.f, 2.f);
    k_fill_bf16<<<1024, 256>>>(h2.scales, sign_head_bytes(N, K2) / 2, 13u, 0.f, 0.01f);
    float* x2;
    CK(cudaMalloc(&x2, size_t(16) * K2 * 4));
    k_fill_f<<<64, 256>>>(x2, size_t(16) * K2, 7u, -1.f, 2.f);
    std::printf("1-bit rough GEMM %d x %d, us:", N, K2);
    for (int rows : {1, 3, 7, 15})
      std::printf(" %d rows %.1f%s", rows,
                  1e3 * time_ms([&] { gemm_sign_rough(x2, K2, h2, N, K2, rough, N, rows, BL(0)); }, 20),
                  rows == 15 ? "\n" : ",");
    for (void* p : {(void*)h2.bits, (void*)h2.scales, (void*)x2}) cudaFree(p);
  }
  for (void* p : {(void*)w, (void*)h.bits, (void*)h.scales, (void*)q, (void*)s, (void*)rs, (void*)x, (void*)rough,
                  (void*)idx, (void*)val})
    cudaFree(p);
}

// ---- peak rates of the tensor cores' instructions ------------------------------------------------
// One instruction at a time, issued as the GEMMs issue it (mma.sync, operands in registers, nothing from memory):
// 16 warps a block, a block an SM, kMmaChains independent sums a warp so that no instruction waits for the one
// before.  An instruction is 2 m n k operations.  Each block reads its SM's cycle counter, so operations per clock
// and SM do not depend on the clock the GPU runs at; the times come from the GPU's events.
enum MmaKind { kMmaF16F32, kMmaBf16F32, kMmaF16F16, kMmaS8S32, kMmaE4m3F32 };
constexpr int kMmaChains = 8, kMmaWarps = 16;

// Operand bits: random signs and mantissas, magnitudes small enough that no sum overflows.
template <int KIND>
__device__ uint32_t mma_operand(uint32_t x) {
  x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
  if (KIND == kMmaF16F32 || KIND == kMmaF16F16) {  // two binary16 values of 2^-8 .. 2^-5
    const auto half = [](uint32_t h) { return (h & 0x83FFu) | ((7u + ((h >> 10) & 3u)) << 10); };
    return half(x & 0xFFFFu) | half(x >> 16) << 16;
  }
  if (KIND == kMmaBf16F32) {
    const auto bf = [](uint32_t h) { return (h & 0x807Fu) | ((119u + ((h >> 7) & 3u)) << 7); };
    return bf(x & 0xFFFFu) | bf(x >> 16) << 16;
  }
  if (KIND == kMmaE4m3F32) {  // four e4m3 values of 2^-4 .. 2^-1
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = (x >> (8 * i)) & 0xFFu;
      v |= ((b & 0x87u) | ((3u + ((b >> 3) & 3u)) << 3)) << (8 * i);
    }
    return v;
  }
  return x;  // four int8 values
}

template <int KIND>
__global__ void __launch_bounds__(32 * kMmaWarps) k_mma_peak(int iters, uint32_t seed, float* sink, long long* cycles,
                                                             int* sm) {
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = mma_operand<KIND>(seed + 6 * id + i);
#pragma unroll
  for (int i = 0; i < 2; ++i) b[i] = mma_operand<KIND>(seed + 6 * id + 4 + i);
  float cf[kMmaChains][4] = {};
  uint32_t cu[kMmaChains][4] = {};
  __syncthreads();
  const long long t0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int c = 0; c < kMmaChains; ++c) {
      if constexpr (KIND == kMmaF16F32)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaBf16F32)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaF16F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(cu[c][0]), "+r"(cu[c][1])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaS8S32)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+r"(cu[c][0]), "+r"(cu[c][1]), "+r"(cu[c][2]), "+r"(cu[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        __trap();  // e4m3 operands are sm_89's: bench_mma skips the row below it
#else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
      }
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    cycles[blockIdx.x] = t1 - t0;
    sm[blockIdx.x] = int(s);
  }
  float keep = 0.f;
#pragma unroll
  for (int c = 0; c < kMmaChains; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) keep += cf[c][e] + __uint_as_float(cu[c][e]);
  if (keep == 1234.5f) sink[id] = keep;  // the sums stay live (practically never stored)
}

template <int KIND>
void launch_mma_peak(int blocks, int iters, float* sink, long long* cycles, int* sm) {
  k_mma_peak<KIND><<<blocks, 32 * kMmaWarps>>>(iters, 12345u, sink, cycles, sm);
}

void bench_mma() {
  header();
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, 0));
  const int sms = p.multiProcessorCount, iters = 1 << 16, runs = 5;
  float* sink;
  long long* cycles;
  int* sm;
  CK(cudaMalloc(&sink, size_t(sms) * 32 * kMmaWarps * sizeof(float)));
  CK(cudaMalloc(&cycles, sms * sizeof(long long)));
  CK(cudaMalloc(&sm, sms * sizeof(int)));
  const struct {
    const char* name;
    int k;
    void (*run)(int, int, float*, long long*, int*);
    int min_cc;  // compute capability the instruction needs, as 10 * major + minor
  } kinds[] = {
      {"f16 x f16 -> f32    m16n8k16  (ours)", 16, launch_mma_peak<kMmaF16F32>, 80},
      {"bf16 x bf16 -> f32  m16n8k16", 16, launch_mma_peak<kMmaBf16F32>, 80},
      {"f16 x f16 -> f16    m16n8k16", 16, launch_mma_peak<kMmaF16F16>, 80},
      {"s8 x s8 -> s32      m16n8k32  (llama.cpp's batches)", 32, launch_mma_peak<kMmaS8S32>, 80},
      {"e4m3 x e4m3 -> f32  m16n8k32", 32, launch_mma_peak<kMmaE4m3F32>, 89},
  };
  std::printf("tensor-core instructions, mma.sync, operands in registers: %d blocks x %d warps x %d chains, "
              "best of %d runs\n", sms, kMmaWarps, kMmaChains, runs);
  std::printf("%-52s %9s %13s %9s %9s\n", "instruction", "T(FL)OPS", "ops/clk/SM", "vs ours", "SM clock");
  double ours = 0;
  std::vector<long long> host_cycles(sms);
  std::vector<int> host_sm(sms);
  for (const auto& kind : kinds) {
    if (10 * p.major + p.minor < kind.min_cc) {
      std::printf("%-52s (needs sm_%d)\n", kind.name, kind.min_cc);
      continue;
    }
    const double ops_per_block = 2.0 * 16 * 8 * kind.k * kMmaChains * kMmaWarps * double(iters);
    double best_ms = 1e30, best_cycles = 0;
    for (int r = 0; r < runs + 1; ++r) {  // the first run warms up
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a));
      CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a));
      kind.run(sms, iters, sink, cycles, sm);
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      CK(cudaGetLastError());
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, b));
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      CK(cudaMemcpy(host_cycles.data(), cycles, sms * sizeof(long long), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(host_sm.data(), sm, sms * sizeof(int), cudaMemcpyDeviceToHost));
      std::vector<int> seen = host_sm;
      std::sort(seen.begin(), seen.end());
      if (std::unique(seen.begin(), seen.end()) != seen.end()) std::printf("  (two blocks shared an SM in this run)\n");
      std::vector<long long> c = host_cycles;
      std::sort(c.begin(), c.end());
      if (r > 0 && ms < best_ms) best_ms = ms, best_cycles = double(c[c.size() / 2]);
    }
    const double rate = ops_per_block * sms / (best_ms * 1e9), per_clock = ops_per_block / best_cycles;
    if (ours == 0) ours = per_clock;
    std::printf("%-52s %9.1f %13.0f %8.2fx %6.2f GHz\n", kind.name, rate, per_clock, per_clock / ours,
                best_cycles / (best_ms * 1e6));
  }
  // The host's clock against the GPU's over the same stretch (WSL's clock was seen running fast against Windows').
  {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaDeviceSynchronize());
    const auto h0 = std::chrono::steady_clock::now();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 20; ++i) kinds[0].run(sms, iters, sink, cycles, sm);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    const auto h1 = std::chrono::steady_clock::now();
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double host_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
    std::printf("host clock over GPU clock, %.0f ms of GPU time: %.4f\n", ms, host_ms / ms);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  cudaFree(sink);
  cudaFree(cycles);
  cudaFree(sm);
}

// ---- reading host memory in place ----------------------------------------------
// A kernel sums a buffer of pinned, mapped host memory where it lies: what the GPU reads over the bus, and
// whether a buffer's device address is its host address (with UVA it is; write-combined memory under WSL is not).
__global__ void k_sum_words(const uint32_t* p, size_t n, unsigned long long* out) {
  unsigned long long s = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) s += p[i];
  atomicAdd(out, s);
}

// Transfer ceiling for the layer ring. Allocate and touch pinned memory before the timed interval.
void bench_h2d() {
  cudaStream_t stream;
  cudaEvent_t begin, end;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  constexpr size_t capacity = size_t(256) << 20;
  uint8_t *host, *device;
  CK(cudaMallocHost(&host, capacity));
  CK(cudaMalloc(&device, capacity));
  std::memset(host, 0x5a, capacity);
  for (size_t bytes : {size_t(4) << 20, size_t(32) << 20, capacity}) {
    const int repetitions = int(4 * capacity / bytes);
    CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(begin, stream));
    for (int i = 0; i < repetitions; ++i)
      CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(end, stream));
    CK(cudaEventSynchronize(end));
    float ms;
    CK(cudaEventElapsedTime(&ms, begin, end));
    std::printf("pinned H2D %zu MiB x %d: %.3f GB/s (%.2f ms)\n", bytes >> 20, repetitions,
                bytes * double(repetitions) / (ms * 1e6), ms);
  }
  CK(cudaFree(device));
  CK(cudaFreeHost(host));
  CK(cudaEventDestroy(begin));
  CK(cudaEventDestroy(end));
  CK(cudaStreamDestroy(stream));
}

void bench_host_read() {
  unsigned long long* out = nullptr;
  CK(cudaMalloc(&out, 8));
  for (const unsigned flags : {unsigned(cudaHostAllocMapped), unsigned(cudaHostAllocMapped | cudaHostAllocWriteCombined)})
    for (const size_t mb : {size_t(64), size_t(512)}) {
      const size_t bytes = mb << 20, n = bytes / 4;
      void* h = nullptr;
      CK(cudaHostAlloc(&h, bytes, flags));
      auto* w = static_cast<uint32_t*>(h);
      unsigned long long want = 0;
      for (size_t i = 0; i < n; ++i) {  // written once, never read back (slow on write-combined memory)
        const uint32_t v = uint32_t(i & 0xFF);
        w[i] = v;
        want += v;
      }
      void* d = nullptr;
      CK(cudaHostGetDevicePointer(&d, h, 0));
      const auto* p = static_cast<const uint32_t*>(d);
      unsigned long long got = 0;
      CK(cudaMemset(out, 0, 8));
      k_sum_words<<<280, 256>>>(p, n, out);
      CK(cudaMemcpy(&got, out, 8, cudaMemcpyDeviceToHost));
      const double ms = time_ms([&] { k_sum_words<<<280, 256>>>(p, n, out); }, 4);
      std::printf("%-22s %4zu MB: %5.1f GB/s, sum %s, device address %s the host's\n",
                  flags & cudaHostAllocWriteCombined ? "mapped, write-combined" : "mapped", mb, bytes / (ms * 1e6),
                  got == want ? "right" : "WRONG", d == h ? "is" : "is not");
      CK(cudaFreeHost(h));
    }
  CK(cudaFree(out));
}

// ---- memory: bandwidth against the bytes an SM has on their way ----------------------------------
// Little's law: bandwidth = bytes in flight / latency.  How many bytes an SM must have on their way for the GPU to
// read at its full bandwidth, kept two ways: in registers (every thread U loads of 16 bytes, then their use, as the
// round kernels hold their weights) and in shared memory (every warp a ring of S slots of 512 bytes filled by
// cp.async, S - 1 on their way, nothing held in registers); with all the SMs reading or only 60% of them (a kernel's
// last wave).  One block an SM (its shared memory keeps others off), 512 MB read once a launch (L2 holds 96 MB).
template <int U>
__global__ void k_stream_regs(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
  extern __shared__ uint4 keep_off[];  // (only its size counts)
  uint32_t acc = 0;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i + (U - 1) * stride < n16; i += U * stride) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = __ldcs(p + i + u * stride);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9e3779b9u) *out = acc + keep_off[0].x;  // (practically never: the loads stay)
}

template <int S>
__global__ void k_stream_ring(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
  extern __shared__ uint4 ring[];  // [warps][S][32]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  uint4* mine = ring + size_t(warp) * S * 32;
  const size_t w = blockIdx.x * size_t(warps) + warp, nw = size_t(gridDim.x) * warps, chunks = n16 / 32;
  // the warp's chunks of 512 bytes: w, w + nw, w + 2 nw, ...
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    const size_t c = w + s * nw;
    if (c < chunks) cp_async16(&mine[s * 32 + lane], p + c * 32 + lane);
    cp_async_commit();
  }
  uint32_t acc = 0;
  for (size_t k = 0; w + k * nw < chunks; ++k) {
    const size_t c = w + (k + S - 1) * nw;
    if (c < chunks) cp_async16(&mine[((k + S - 1) % S) * 32 + lane], p + c * 32 + lane);
    cp_async_commit();
    cp_async_wait<S - 1>();  // chunk k is in (each lane reads only what it copied)
    const uint4 v = mine[(k % S) * 32 + lane];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *out = acc;
}

void bench_stream() {
  header();
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, 0));
  const int sms = p.multiProcessorCount;
  const size_t bytes = size_t(512) << 20, n16 = bytes / 16;
  uint4* buf;
  uint32_t* out;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMalloc(&out, 4));
  k_fill<<<1024, 256>>>(reinterpret_cast<uint8_t*>(buf), bytes, 5u, 0, 0);
  const size_t keep_off = 64 << 10;  // shared memory a block: one block an SM
  auto run = [&](auto kernel, int warps, int blocks, size_t smem) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const double ms = time_ms([&] { kernel<<<blocks, 32 * warps, smem>>>(buf, n16, out); }, 10);
    CK(cudaGetLastError());
    return bytes / (ms * 1e6);
  };
  std::printf("GB/s reading 512 MB; KB: bytes on their way an SM; all %d SMs / %d of them\n", sms, sms * 6 / 10);
  for (int warps : {4, 8, 16, 32}) {
    std::printf("in registers, %2d warps an SM:", warps);
    auto regs = [&](auto kernel, int u) {
      const double a = run(kernel, warps, sms, keep_off), b = run(kernel, warps, sms * 6 / 10, keep_off);
      std::printf(" | U%d %4.0f KB %5.0f / %5.0f", u, warps * 32 * 16 * u / 1024.0, a, b);
    };
    regs(k_stream_regs<1>, 1);
    regs(k_stream_regs<2>, 2);
    regs(k_stream_regs<4>, 4);
    regs(k_stream_regs<8>, 8);
    std::printf("\n");
  }
  for (int warps : {4, 8, 16, 32}) {
    std::printf("cp.async ring, %2d warps an SM:", warps);
    auto ring = [&](auto kernel, int s) {
      const size_t smem = std::max(keep_off, size_t(warps) * s * 512);
      if (smem > size_t(p.sharedMemPerBlockOptin)) return;
      const double a = run(kernel, warps, sms, smem), b = run(kernel, warps, sms * 6 / 10, smem);
      std::printf(" | S%-2d %4.0f KB %5.0f / %5.0f", s, warps * (s - 1) * 512 / 1024.0, a, b);
    };
    ring(k_stream_ring<2>, 2);
    ring(k_stream_ring<4>, 4);
    ring(k_stream_ring<8>, 8);
    ring(k_stream_ring<16>, 16);
    std::printf("\n");
  }
  cudaFree(buf);
  cudaFree(out);
}

// MiniCPM5-1B's bf16 GEMMs: what a tree round's verify pass runs over 17..64 rows.
const Shape kRowsShapes[] = {{"w_in q|k|v", 2560, 1536}, {"w_out", 1536, 2048}, {"w_gu", 9216, 1536},
                             {"w_down", 1536, 4608},     {"head", 130560, 1536}};

void bench_mt(int argc, char** argv) {
  header();
  std::vector<int> rows_list = {17, 32, 48, 64};
  if (argc > 2) rows_list = {std::atoi(argv[2])};
  // A shape of the command line (a head's: N its vocabulary, K its hidden size) in place of MiniCPM5-1B's.
  std::vector<Shape> shapes(std::begin(kRowsShapes), std::end(kRowsShapes));
  if (argc > 4) shapes = {{"N x K", std::atoi(argv[3]), std::atoi(argv[4])}};
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  if (*std::min_element(rows_list.begin(), rows_list.end()) < 1 || max_rows > kMtMostRows || argc == 4 ||
      shapes[0].N < 1 || shapes[0].K < 32 || shapes[0].K % 32 != 0) {
    std::printf("usage: cuda_bench mt [ROWS [N K]]  (ROWS 1..%d, K a multiple of 32)\n", kMtMostRows);
    std::exit(2);
  }
  int max_k = 0;
  for (const auto& s : shapes) max_k = std::max(max_k, s.K);
  if (!bench_scratch_reserve(max_rows, max_k)) std::exit(2);  // the prefill GEMM's rows staged
  std::printf("us (GB/s of weights) per GEMM: prefill = gemm_tc, tiles = the 1..16-row kernel 16 rows at a time, "
              "round = a round's GEMM of these rows by this GPU's table (gemm, Launch::round_rows: a head's bf16 "
              "rows at once); mt c = bf16_mt configuration c (nt, chunks, unroll, parts)\n");
  for (int c = 0; c < kMtConfigCount; ++c)
    std::printf("  mt %2d: nt %d, chunks %2d, unroll %d, parts %d\n", c, kMtConfigs[c].nt, kMtConfigs[c].chunks,
                kMtConfigs[c].unroll, kMtConfigs[c].parts);
  Launch as_round = BL(0);
  as_round.round_rows = true;
  for (const auto& s : shapes) {
    Weights W(s, true);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * s.K * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * s.K, 7u, -1.f, 2.f);
    CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : rows_list) {
      auto cell = [&](double ms) { std::printf(" %7.1f (%3.0f)", ms * 1e3, gb / (ms / 1e3)); };
      std::printf("%-13s %6d x %5d r%-3d prefill", s.name, s.N, s.K, rows);
      cell(time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
      std::printf(" tiles");
      cell(time_ms([&] {
        bf16* w = W.next();
        for (int r0 = 0; r0 < rows; r0 += 16)
          gemm_skinny(x + size_t(r0) * s.K, s.K, w, s.N, s.K, y + size_t(r0) * s.N, s.N, std::min(16, rows - r0),
                      false, BL(0));
      }, 20));
      std::printf(" round");
      cell(time_ms([&] { gemm(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, as_round); }, 20));
      std::printf("\n%-38s", "");
      for (int c = 0; c < kMtConfigCount; ++c) {
        std::printf(" mt%d", c);
        cell(time_ms([&] { gemm_skinny_mt_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
        if (c % 6 == 5 && c + 1 < kMtConfigCount) std::printf("\n%-38s", "");
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

// The planes' place (lay_out: a session's round set's 1..16-row GEMMs' planes first in its arena, plane_gap(K) apart):
// the GEMM on inputs a producer left (gemm_presplit) with its planes from the start of each of PAGES 2 MiB pages
// (physical pages of their own), plane_gap(K) apart and every spacing of the list apart (KiB), against the same planes
// 16 rows of K_MAX values apart from 24 random 256-byte offsets of each page (a scratch anywhere in a page, its planes
// one after the other); every placement in a shuffled order, three times, the median of each.  fp4 (planes4): the
// NVFP4 GEMM (gemm_fp4_presplit), which reads the high plane alone: that plane where an NVFP4 stack's round set has it
// in a scratch at each page's start (gemm_tuning_nvfp4_planes_at on), and at every offset of the list (KiB) from each
// page's start.
void bench_planes(int argc, char** argv, bool fp4) {
  const int N = argc > 2 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0;
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0, k_max = argc > 5 ? std::atoi(argv[5]) : 0;
  const int pages = argc > 6 ? std::atoi(argv[6]) : 8;
  std::vector<size_t> list{0};  // bytes: a spacing (bf16) or an offset (fp4), after the engine's placement
  for (const char* at = argc > 7 ? argv[7] : ""; *at;) {
    char* stop = nullptr;
    const long kib = std::strtol(at, &stop, 10);
    if (stop == at || kib < 0) break;
    list.push_back(size_t(kib) * 1024);
    at = *stop == ',' ? stop + 1 : stop;
  }
  bool fit = true;
  for (size_t i = 1; i < list.size(); ++i)
    fit = fit && (fp4 ? list[i] % 256 == 0 : list[i] >= size_t(rows) * K * sizeof(bf16));
  if (N < 1 || rows < 1 || rows > 16 || K < 64 || K % 64 || k_max % 64 || K > k_max || pages < 1 || !fit) {
    std::printf("usage: cuda_bench planes|planes4 N K ROWS K_MAX [PAGES [KIB,...]]  (ROWS 1..16, K %% 64 == 0, K <= "
                "K_MAX, K_MAX %% 64 == 0; planes: each spacing ROWS x K values or more; planes4: offsets)\n");
    return;
  }
  header();
  constexpr size_t kPage = size_t(2) << 20;
  constexpr int kRandom = 24;
  // where an NVFP4 stack's round set, or another's, has them on this GPU
  const size_t where = fp4 ? gemm_tuning_nvfp4_planes_at(g_bench_opts.tuning) : 0;
  const size_t bytes = scratch_bytes(16, k_max, false, false, true, true, where);
  const size_t most = *std::max_element(list.begin(), list.end()) + 2 * plane_gap(k_max) * sizeof(bf16);
  const size_t span = size_t(pages + 1) * kPage + 2 * most + size_t(96) * k_max + bytes;
  unsigned char* raw = nullptr;
  CK(cudaMalloc(&raw, span + kPage));
  unsigned char* region = raw + (kPage - reinterpret_cast<uintptr_t>(raw) % kPage) % kPage;
  k_fill_bf16<<<1024, 256>>>(reinterpret_cast<bf16*>(region), span / sizeof(bf16), 7u, -1.f, 2.f);
  // bf16 weights, or NVFP4 codes, block scales and row factors, in copies past the L2
  std::optional<Weights> W;
  if (!fp4) W.emplace(Shape{"", N, K}, true);
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  const size_t copies = fp4 ? std::max<size_t>(1, (512ull << 20) / (qb + sb) + 1) : 0;
  std::vector<uint8_t*> Q(copies), S(copies);
  for (size_t i = 0; i < copies; ++i) {
    CK(cudaMalloc(&Q[i], qb));
    CK(cudaMemset(Q[i], 0x11, qb));
    CK(cudaMalloc(&S[i], sb));
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs = nullptr, *y = nullptr;
  CK(cudaMalloc(&rs, size_t(N) * sizeof(float)));
  CK(cudaMemset(rs, 0, size_t(N) * sizeof(float)));
  CK(cudaMalloc(&y, size_t(16) * N * sizeof(float)));
  std::vector<Scratch> at;  // a page's: its list's, then its random offsets'
  uint32_t h = 12345u;
  for (int p = 0; p < pages; ++p) {
    unsigned char* page = region + size_t(p) * kPage;
    const Scratch sc = scratch_carve(page, bytes, 16, k_max, false, false, true, true, where);
    for (size_t j = 0; j < list.size(); ++j) {  // the first the engine's placement, the rest the list's
      Scratch s = sc;
      if (j && fp4) {  // the high plane at page + list[j]
        s.planes = reinterpret_cast<bf16*>(page + list[j]);
      } else if (j) {
        s.planes_gap = list[j] / sizeof(bf16);
      }
      at.push_back(s);
    }
    for (int i = 0; i < kRandom; ++i) {
      h = h * 1664525u + 1013904223u;
      Scratch r = sc;
      r.planes = reinterpret_cast<bf16*>(page + size_t(h >> 8) % (kPage / 256) * 256);
      r.planes_gap = size_t(16) * k_max;
      at.push_back(r);
    }
  }
  std::vector<std::vector<double>> us(at.size());
  std::vector<size_t> order(at.size());
  std::iota(order.begin(), order.end(), size_t(0));
  size_t next = 0;
  for (int rep = 0; rep < 3; ++rep) {
    for (size_t i = order.size(); i > 1; --i) {  // a shuffle of its own: the same order on every run
      h = h * 1664525u + 1013904223u;
      std::swap(order[i - 1], order[size_t(h >> 8) % i]);
    }
    for (size_t i : order) {
      const Launch L{nullptr, &at[i], &g_bench_opts};
      us[i].push_back(1e3 * time_ms([&] {
        if (fp4) {
          const size_t c = next++ % copies;
          gemm_fp4_presplit(Q[c], S[c], rs, N, K, y, N, rows, false, L);
        } else {
          gemm_presplit(W->next(), N, K, y, N, rows, false, L);
        }
      }, 48));
    }
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const size_t per_page = list.size() + kRandom;
  std::vector<double> random;
  for (size_t i = 0; i < at.size(); ++i)
    if (i % per_page >= list.size()) random.push_back(median(us[i]));
  std::sort(random.begin(), random.end());
  const double mean = std::accumulate(random.begin(), random.end(), 0.0) / double(random.size());
  auto pct = [&](double t) { return 100.0 * (t / mean - 1.0); };
  const char* table = gemm_tuning_name(g_bench_opts.tuning);
  const int c = gemm_config(g_bench_opts.tuning, fp4 ? 1 : 0, N, K, rows);
  if (fp4)
    std::printf("%d x %d, %d rows, NVFP4 (table %s: configuration %d): us a launch, the median of 3, on %d pages\n", N,
                K, rows, table ? table : "defaults", c, pages);
  else
    std::printf("%d x %d, %d rows (table %s: nt %d, %d warps, unroll %d): us a launch, the median of 3, on %d pages\n",
                N, K, rows, table ? table : "defaults", kBf16Configs[c].nt, kBf16Configs[c].warps,
                kBf16Configs[c].unroll, pages);
  for (size_t v = 0; v < list.size(); ++v) {
    std::vector<double> t;
    for (int p = 0; p < pages; ++p) t.push_back(median(us[size_t(p) * per_page + v]));
    const double m = std::accumulate(t.begin(), t.end(), 0.0) / double(t.size());
    const double worst = *std::max_element(t.begin(), t.end());
    const unsigned char* page0 = region;
    if (fp4)
      std::printf("  high plane at %4zu KiB%s from each page's start:",
                  size_t(reinterpret_cast<const unsigned char*>(at[v].plane(0, rows, K, "planes4")) - page0) / 1024,
                  v ? "" : " (lay_out)");
    else
      std::printf("  %4zu KiB apart%s from each page's start:", (v ? list[v] : plane_gap(K) * sizeof(bf16)) / 1024,
                  v ? "" : " (plane_gap)");
    for (double x : t) std::printf(" %.2f", x);
    std::printf("  mean %.2f (%+.1f%%) worst %.2f (%+.1f%%)\n", m, pct(m), worst, pct(worst));
  }
  std::printf("  %zu random offsets, planes %zu KiB apart: min %.2f (%+.1f%%) mean %.2f p90 %.2f (%+.1f%%) max %.2f "
              "(%+.1f%%)\n", random.size(), size_t(32) * k_max / 1024, random.front(), pct(random.front()), mean,
              random[random.size() * 9 / 10], pct(random[random.size() * 9 / 10]), random.back(), pct(random.back()));
  for (size_t i = 0; i < copies; ++i) {
    CK(cudaFree(Q[i]));
    CK(cudaFree(S[i]));
  }
  CK(cudaFree(rs));
  CK(cudaFree(y));
  CK(cudaFree(raw));
}

void bench_sample(int argc, char** argv) {
  header();
  const int V = argc > 2 ? std::max(64, std::atoi(argv[2])) : 248320;
  const int max_rows = 16;
  const int chunks = (V + 4095) / 4096;
  std::vector<float> h_logits(size_t(max_rows) * V);
  for (int r = 0; r < max_rows; ++r) {
    float* row = h_logits.data() + size_t(r) * V;
    for (int v = 0; v < V; ++v) {
      // Realistic LLM logit distribution: bulk in [-8, 8], top ~64 logits up to ~18 so nc ~= V at T=1.
      const uint32_t h1 = uint32_t((uint64_t(r) * 1000003ULL + uint64_t(v) * 2654435761ULL) ^ 0x9E3779B9u);
      const uint32_t h2 = (h1 ^ (h1 >> 15)) * 2246822519u;
      const float u = float(h2 >> 8) * (1.f / 16777216.f);  // [0, 1)
      row[v] = -8.f + 16.f * u;
    }
    for (int j = 0; j < 64 && j < V; ++j) {
      const int idx = int((uint64_t(r) * 131 + uint64_t(j) * 3877 + 17) % uint64_t(V));
      row[idx] = 18.f - 0.12f * float(j);
    }
  }
  float *d_logits = nullptr, *d_cz = nullptr, *d_sv = nullptr;
  int *d_ci = nullptr, *d_si = nullptr, *d_out = nullptr;
  DevParams* d_P = nullptr;
  DevGen* d_G = nullptr;
  CK(cudaMalloc(&d_logits, size_t(max_rows) * V * sizeof(float)));
  CK(cudaMalloc(&d_cz, size_t(max_rows) * V * sizeof(float)));
  CK(cudaMalloc(&d_ci, size_t(max_rows) * V * sizeof(int)));
  CK(cudaMalloc(&d_sv, size_t(max_rows) * chunks * sizeof(float)));
  CK(cudaMalloc(&d_si, size_t(max_rows) * chunks * sizeof(int)));
  CK(cudaMalloc(&d_out, size_t(max_rows) * sizeof(int)));
  CK(cudaMalloc(&d_P, sizeof(DevParams)));
  CK(cudaMalloc(&d_G, sizeof(DevGen)));
  CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  DevParams hp{};
  hp.position = 1024;
  CK(cudaMemcpy(d_P, &hp, sizeof(hp), cudaMemcpyHostToDevice));

  struct Cfg {
    const char* name;
    float T, top_p;
    int top_k;
  } cfgs[] = {
      {"greedy (T=0)", 0.f, 1.f, 0},
      {"chat (T=1 k=20 p=.95)", 1.f, 0.95f, 20},
      {"top_p (T=1 k=0 p=.95)", 1.f, 0.95f, 0},
      {"temp (T=1 k=0 p=1)", 1.f, 1.f, 0},
      {"top_k (T=.7 k=40 p=1)", 0.7f, 1.f, 40},
  };
  const int row_counts[] = {1, 4, 8, 16};
  std::printf("choose_rows V=%d (us / call, CUDA graph replay)\n", V);
  std::printf("  %-24s", "config");
  for (int nr : row_counts) std::printf(" %9s", (std::to_string(nr) + " rows").c_str());
  std::printf("\n");

  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  for (const Cfg& c : cfgs) {
    DevGen hg{};
    hg.temperature = c.T;
    hg.top_p = c.top_p;
    hg.top_k = c.top_k;
    hg.seed = 42;
    CK(cudaMemcpy(d_G, &hg, sizeof(hg), cudaMemcpyHostToDevice));
    std::printf("  %-24s", c.name);
    for (int nr : row_counts) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      choose_rows(d_logits, V, V, nr, d_P, 1, d_G, nullptr, d_cz, d_ci, d_sv, d_si, d_out, st);
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CK(cudaGraphDestroy(graph));
      for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(exec, st));
      CK(cudaStreamSynchronize(st));
      const int reps = 50;
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a));
      CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a, st));
      for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(exec, st));
      CK(cudaEventRecord(b, st));
      CK(cudaEventSynchronize(b));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, a, b));
      CK(cudaEventDestroy(a));
      CK(cudaEventDestroy(b));
      CK(cudaGraphExecDestroy(exec));
      std::printf(" %7.1f us", (ms * 1000.f) / reps);
    }
    std::printf("\n");
  }
  CK(cudaStreamDestroy(st));
  CK(cudaFree(d_logits));
  CK(cudaFree(d_cz));
  CK(cudaFree(d_ci));
  CK(cudaFree(d_sv));
  CK(cudaFree(d_si));
  CK(cudaFree(d_out));
  CK(cudaFree(d_P));
  CK(cudaFree(d_G));
}

}  // namespace

namespace flyx::bench {
int cold_dot_bench(int argc, char** argv);
}

int main(int argc, char** argv) {
  configure_module_loading();  // the driver's loader threads, before the first CUDA call (module_loading.h)
  std::string what = argc > 1 ? argv[1] : "gemm";
  // This tuning family uses the recorded decode timings from real model runs.
  if (what == "cold_dot") return flyx::bench::cold_dot_bench(argc - 2, argv + 2);
  if (what == "tune" && argc > 2 && std::string(argv[2]) == "strata_placement") return tune(argc - 2, argv + 2);
#if !FLYX_TUNE_CANDIDATES
  if (what == "skinny" || what == "fp4" || what == "fp4cfgs" || what == "fp4rows" || what == "tune" ||
      (what == "blocks" && argc > 3) || what == "q8runs" || what == "rounds" || what == "glu") {
    std::fprintf(stderr, "cuda_bench %s requires all tuning candidates; reconfigure with -DFLYX_TUNE_CANDIDATES=ON\n",
                 what.c_str());
    return 2;
  }
#endif
  {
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
        return 2;
      }
    }
    // Kernels launch as the engine launches them on this GPU; FLYX_BENCH_PDL=0|1 and FLYX_BENCH_SKINNY_L1=0|1 say
    // otherwise.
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
  }
  if (what == "h2d") {
    bench_h2d();
    return 0;
  }
  if (what == "moe") {  // uses its own routing and staging scratch
    bench_moe(argc, argv);
    return 0;
  }
  if (what == "decode_once") {  // allocates its own per-shape scratch and weight staging
    bench_decode_once(argc, argv);
    return 0;
  }
  if (what == "moepf") {  // likewise, prefill row counts
    bench_moe_prefill(argc, argv);
    return 0;
  }
  if (what == "moe_pass") {  // the same
    bench_moe_pass(argc, argv);
    return 0;
  }
  if (what == "route") {  // its own scratch, for its passes' rows
    bench_route(argc, argv);
    return 0;
  }
  if (what == "moe_prefill") {  // the same
    bench_moe_prefill_models(argc, argv);
    return 0;
  }
  if (what == "paging") return bench_paging(argc, argv);  // the device's memory as it is, no scratch beside it
  if (what == "granules") return bench_granules(argc, argv);  // the same
  if (what == "sample") {
    bench_sample(argc, argv);
    return 0;
  }
  if (what == "inkling") return bench_inkling(argc, argv, g_bench_opts);  // its own buffers, for passes to 32K rows
  if (what == "qwen4") return bench_qwen4(argc, argv, g_bench_opts);      // the same
  // The fixed-shape benchmarks' scratch; one whose shapes or rows come from its command line grows it to them.
  if (!bench_scratch_reserve(kBenchScratchDefault.rows, kBenchScratchDefault.k)) return 2;
  if (what == "gemm") bench_gemm();
  else if (what == "skinny") bench_skinny();
  else if (what == "fp4") bench_fp4();
  else if (what == "tune") return tune(argc - 2, argv + 2);
  else if (what == "gdn") bench_gdn(argc > 2 && std::string(argv[2]) == "27b");
  else if (what == "decode") bench_decode();
  else if (what == "fp4cfgs") bench_fp4cfgs(argc, argv);
  else if (what == "fp4rows") bench_fp4rows(argc, argv);
  else if (what == "tc") bench_tc(argc, argv);
  else if (what == "tcg") bench_tcg(argc, argv);
  else if (what == "attn") bench_attn(argc > 2 ? std::atoi(argv[2]) : 16, argc > 3 ? std::atoi(argv[3]) : 32,
                                       argc > 4 ? std::atoi(argv[4]) : 0, argc > 5 ? std::atoi(argv[5]) : 4,
                                       argc > 6 ? std::atoi(argv[6]) : 256);
  else if (what == "mlp") bench_mlp();
  else if (what == "w4a4") bench_w4a4(argc > 2 ? argv[2] : nullptr);
  else if (what == "w4a4glu") bench_w4a4_glu(argc > 2 ? argv[2] : nullptr);
  else if (what == "flash") bench_flash(argc, argv);
  else if (what == "flash_pack") bench_flash(argc, argv, true);
  else if (what == "relflash") bench_relflash(argc, argv);
  else if (what == "relround") bench_relround(argc, argv);
  else if (what == "strata") bench_strata(argc, argv);
  else if (what == "attnhost") bench_attn_host(argc, argv);
  else if (what == "qsa") bench_qsa(argc, argv);
  else if (what == "place") bench_place(argc, argv);
  else if (what == "pick") bench_pick();
  else if (what == "dots") bench_dots();
  else if (what == "blocks") bench_blocks(argc > 2 ? argv[2] : nullptr, argc > 3);
  else if (what == "q8runs") bench_q8runs(argc > 2 ? argv[2] : nullptr, argc > 3 && std::string(argv[3]) == "table");
  else if (what == "rounds") bench_rounds(argc > 2 ? argv[2] : nullptr);
  else if (what == "round") bench_round(argc, argv);
  else if (what == "glu") bench_glu(argc, argv);
  else if (what == "pass") bench_pass(argc, argv);
  else if (what == "passtiles") bench_passtiles(argc, argv);
  else if (what == "passbands") bench_passbands(argc, argv);
  else if (what == "stack") bench_stack(argc, argv);
  else if (what == "group") bench_group(argc, argv);
  else if (what == "sublayer") bench_sublayer(argc, argv);
  else if (what == "loopctl") bench_loopctl(argc, argv);
  else if (what == "seqs") bench_seqs(argc, argv);
  else if (what == "mma") bench_mma();
  else if (what == "host_read") bench_host_read();
  else if (what == "stream") bench_stream();
  else if (what == "graphs") bench_graphs(argc, argv);
  else if (what == "expert_cache") bench_expert_cache();
  else if (what == "mt") bench_mt(argc, argv);
  else if (what == "planes" || what == "planes4") bench_planes(argc, argv, what == "planes4");
  else {
    std::printf("usage: cuda_bench "
                "gemm|inkling|qwen4|skinny|fp4|fp4cfgs|fp4rows|tune|gdn|decode|tc|tcg|attn|flash|flash_pack|relflash|"
                "relround|strata|mlp|w4a4|place|pick|dots|blocks|q8runs|rounds|sublayer|loopctl|seqs|round|moe|moepf|"
                "cold_dot|moe_pass|route|moe_prefill|glu|pass|passtiles|passbands|decode_once|stack|group|mma|"
                "host_read|stream|graphs|expert_cache|paging|"
                "sample|"
                "mt|qsa|planes|planes4|granules\n");
    return 2;
  }
  return 0;
}
