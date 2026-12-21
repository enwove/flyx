// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What cuda_bench's benchmarks and its tuner (tune.cu) share: timing (of calls and of graph replays), random weights,
// a read that pushes what a benchmark times out of L2, the launches' scratch and options, the GGML block types and
// layers they measure, the routes of their MoE layers, and device buffers freed together.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/kernels.cuh"
#include "bench/microbench/scratch_cover.h"

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);    \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

namespace flyx::bench {

using namespace flyx::cuda;

struct Shape {
  const char* name;
  int N, K;
};

// Random-looking weights the benchmarks can rebuild from their index and seed.
static __device__ __forceinline__ uint32_t weight_hash(size_t i, uint32_t seed) {
  uint32_t h = uint32_t(i) * 2654435761u ^ seed;
  h ^= h >> 15;
  h *= 2246822519u;
  return h ^ (h >> 13);
}

static __global__ void k_fill(uint8_t* p, size_t n, uint32_t seed, uint8_t lo, uint8_t span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t h = weight_hash(i, seed);
    p[i] = span ? uint8_t(lo + h % span) : uint8_t(h);
  }
}

// Binary16 scales with a random sign and significand, magnitude in [1/128, 1/64).
static __global__ void k_fill_block_scales(uint16_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = uint16_t(0x2000u | (weight_hash(i, seed) & 0x83ffu));
}
// Such scales, two at the head of each block of `stride` bytes (the block types whose payloads have their scales).
static __global__ void k_fill_block_heads(uint8_t* p, size_t blocks, int stride, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < blocks; i += size_t(gridDim.x) * blockDim.x)
    for (int s = 0; s < 2; ++s)
      reinterpret_cast<uint16_t*>(p + i * stride)[s] = uint16_t(0x2000u | (weight_hash(2 * i + s, seed) & 0x83ffu));
}
// Floats in [lo, lo + span).
static __global__ void k_fill_f(float* p, size_t n, uint32_t seed, float lo, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t h = weight_hash(i, seed);
    p[i] = lo + span * float(h >> 8) * (1.f / 16777216.f);
  }
}
// K/V cache values (binary16) in [lo, lo + span).
static __global__ void k_fill_kv(kv16* p, size_t n, uint32_t seed, float lo, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t h = weight_hash(i, seed);
    p[i] = __float2half_rn(lo + span * float(h >> 8) * (1.f / 16777216.f));
  }
}
// bf16 values in [lo, lo + span).
static __global__ void k_fill_bf16(bf16* p, size_t n, uint32_t seed, float lo, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t h = weight_hash(i, seed);
    p[i] = __float2bfloat16(lo + span * float(h >> 8) * (1.f / 16777216.f));
  }
}
// Reads n 16-byte words, not kept in L1: the bytes other kernels of a round read between two of the visits a
// benchmark times, which push a visit's data out of L2.
static __global__ void k_flush_l2(const uint4* p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = ldg_stream(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;  // keeps the reads (practically never stored)
}

// Reads n 16-byte words and keeps a value that depends on all of them (the read ceiling).
static __global__ void k_read(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned a = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcs(p + i);
    a ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (a == 0x9e3779b9u) *sink = a;
}

// Launches of the benchmarks: a scratch laid out for kBenchScratchDefault (cuda_bench's main) or what a benchmark grew
// it to (bench_scratch_reserve), the default options with this GPU's tuning table (cuda_bench's main), so what a
// launch picks is what the engine picks here.
extern Scratch g_bench_scratch;
extern KernelOptions g_bench_opts;
inline Launch BL(cudaStream_t st) { return Launch{st, &g_bench_scratch, &g_bench_opts}; }
// Lays g_bench_scratch out anew where it does not serve passes of `rows` rows of K values: for those and for what it
// served (scratch_cover).  A benchmark whose shapes or rows come from its command line calls it before it launches or
// captures anything on the scratch, which may move.  false, with what the scratch needs, where the device has not the
// memory (the scratch kept as it was) or the ask is no shape.
bool bench_scratch_reserve(int rows, int K, size_t fp4_parts = 0);

// FNV-1a of a buffer's bytes: the same as long as the bits are.
inline uint64_t fnv1a_bytes(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

inline std::vector<std::string> split_csv(const std::string& s) {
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

inline std::vector<int> parse_rows_csv(const std::string& s, int lo, int hi, const char* cmd) {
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

// The most rows of a wide round the benchmarks take (one sequence's given drafts; the engine's most:
// FLYX_MAX_WIDE_ROWS).
constexpr int kWideBenchRows = 48;
// A scratch of its own (in *mem, for cudaFree) whose rounds stage up to `values` values in 8 bits, K up to k_max,
// and hold the partial sums of a wide round's launch (kRoundWideRows rows).
inline Scratch round_scratch(size_t values, int k_max, void** mem) {
  ScratchRoom room;
  room.round_q8 = values;
  room.wide_rows = kRoundWideRows;
  const size_t bytes = scratch_bytes(16, k_max, true, false, true, true, kPlanesStaged, room);
  CK(cudaMalloc(mem, bytes));
  CK(cudaMemset(*mem, 0, bytes));  // the tiles' counters start at zero
  return scratch_carve(*mem, bytes, 16, k_max, true, false, true, true, kPlanesStaged, room);
}

// ms a call of f: three calls first, then the mean of `reps`.
template <class F>
double time_ms(F&& f, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < 3; ++i) f();
  CK(cudaEventRecord(a));
  for (int i = 0; i < reps; ++i) f();
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms / reps;
}

// us a replay of the graph `body` captures on st: three replays first, then the mean of `reps` in a row.
template <class F>
double graph_us(cudaStream_t st, F&& body, int reps) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  body();
  CK(cudaStreamEndCapture(st, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(exec, st));
  CK(cudaStreamSynchronize(st));
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(exec, st));
  CK(cudaStreamSynchronize(st));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  return us;
}

inline void header() {
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, 0));
  std::printf("%s, %d SMs, L2 %d MB\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20);
}

// GGML block types and the layers their benchmarks run: Qwen3.8-27B's, then Qwen3.5-4B's.
struct BlockType {
  int dtype;
  const char* name;
};
inline const BlockType kBlockTypes[] = {{FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS"}, {FLYX_DT_GGML_IQ2_S, "IQ2_S"},
                                        {FLYX_DT_GGML_IQ1_S, "IQ1_S"},     {FLYX_DT_GGML_IQ2_XS, "IQ2_XS"},
                                        {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"}, {FLYX_DT_GGML_IQ3_S, "IQ3_S"},
                                        {FLYX_DT_GGML_Q4_K, "Q4_K"},       {FLYX_DT_GGML_IQ1_M, "IQ1_M"},
                                        {FLYX_DT_GGML_Q2_K, "Q2_K"},       {FLYX_DT_GGML_IQ4_XS, "IQ4_XS"},
                                        {FLYX_DT_GGML_Q8_0, "Q8_0"},       {FLYX_DT_GGML_Q3_K, "Q3_K"},
                                        {FLYX_DT_GGML_Q5_K, "Q5_K"},       {FLYX_DT_GGML_Q6_K, "Q6_K"},
                                        {FLYX_DT_GGML_Q4_0, "Q4_0"},       {FLYX_DT_GGML_IQ4_NL, "IQ4_NL"},
                                        {FLYX_DT_GGML_Q4_1, "Q4_1"},       {FLYX_DT_GGML_Q5_0, "Q5_0"},
                                        {FLYX_DT_GGML_Q5_1, "Q5_1"},       {FLYX_DT_GGML_MXFP4, "MXFP4"}};
inline const char* block_type_name(int dtype) {
  for (const BlockType& t : kBlockTypes)
    if (t.dtype == dtype) return t.name;
  return nullptr;
}
inline const Shape kBlockShapes[] = {{"mlp gate, up", 17408, 5120}, {"mlp down", 5120, 17408}, {"gdn out", 5120, 6144},
                                     {"attention q", 12288, 5120},  {"gdn qkv", 10240, 5120},  {"gdn z", 6144, 5120},
                                     {"attention k", 1024, 5120},   {"gdn a", 48, 5120},       {"head", 248320, 5120},
                                     {"4b gate, up", 9216, 2560},   {"4b down", 2560, 9216},   {"4b qkv", 8192, 2560},
                                     {"4b out", 2560, 4096},        {"4b gdn a", 32, 2560}};

// Copies of a block matrix of `dtype` and N x K, more than L2 holds together (one of a head of more than 100000
// columns), from random bytes: valid blocks of every type.
inline std::vector<BlockMat> block_copies(int dtype, int N, int K) {
  const BlockLayout l = blocks_layout(dtype);
  const size_t blocks = size_t(N) * K / l.values, bytes = blocks * (l.stride + 2 * l.scales);
  const size_t copies = N > 100000 ? 1 : (512ull << 20) / bytes + 1;
  std::vector<BlockMat> w;
  for (size_t c = 0; c < copies; ++c) {
    uint8_t* data;
    uint16_t* scales = nullptr;
    CK(cudaMalloc(&data, blocks * l.stride));
    k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + uint32_t(c), 0, 0);
    if (l.scales) {
      CK(cudaMalloc(&scales, blocks * l.scales * 2));
      k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + uint32_t(c));
    } else {
      k_fill_block_heads<<<1024, 256>>>(data, blocks, l.stride, 7u + uint32_t(c));
    }
    w.push_back({data, scales, dtype, N});
  }
  return w;
}
inline std::vector<BlockMat> block_copies(const BlockType& t, const Shape& s) { return block_copies(t.dtype, s.N, s.K); }
inline void free_copies(std::vector<BlockMat>& w) {
  for (auto& m : w) {
    cudaFree(const_cast<uint8_t*>(m.data));
    cudaFree(const_cast<uint16_t*>(m.scales));
  }
  w.clear();
}

// The experts kMoeRouteSets calls of `rows` rows take from a bank of E, top a row (top <= E): consecutive
// rows keep two experts (or top if smaller) and slide the rest four a row; consecutive calls rotate sets over the
// bank by a permutation (stride >= 37 coprime to E).  With 128 experts and 8 a row, 32 calls complete a whole number
// of rotations at every measured row count, including the wrap from one graph replay to the next.  Returns the
// distinct experts a call reads.
constexpr int kMoeRouteSets = 32;
inline int make_moe_routes(int* indices, int rows, int E, int top) {
  const int pool = std::max(top, E / 2);
  const int distinct = std::min(pool, top + 4 * (rows - 1));
  const int keep = std::min(2, top);
  const int rest = pool - keep;
  int stride = 37;
  while (E > 1 && std::gcd(stride, E) != 1) ++stride;
  std::vector<int> routes(size_t(kMoeRouteSets) * rows * top);
  for (int i = 0; i < kMoeRouteSets; ++i)
    for (int r = 0; r < rows; ++r)
      for (int slot = 0; slot < top; ++slot) {
        const int expert = slot < keep || rest <= 0 ? slot : keep + (4 * r + slot - keep) % rest;
        routes[(size_t(i) * rows + r) * top + slot] = int((int64_t(stride) * (expert + int64_t(i) * distinct)) % E);
      }
  CK(cudaMemcpy(indices, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
  return distinct;
}

// Device buffers freed together.
struct MoeBenchBuffers {
  std::vector<void*> buffers;
  template <class T>
  T* alloc(size_t count) {
    T* p;
    CK(cudaMalloc(&p, count * sizeof(T)));
    buffers.push_back(p);
    return p;
  }
  template <class T>
  T* zeroed(size_t count) {
    T* p = alloc<T>(count);
    CK(cudaMemset(p, 0, count * sizeof(T)));
    return p;
  }
  ~MoeBenchBuffers() {
    for (void* p : buffers) CK(cudaFree(p));
  }
};
// n floats in [lo, lo + span), in mem.
inline float* rand_f(MoeBenchBuffers& mem, size_t n, uint32_t seed, float lo, float span) {
  float* p = mem.zeroed<float>(n);
  k_fill_f<<<256, 256>>>(p, n, seed, lo, span);
  return p;
}

// k_flush_l2's reads over a pool of 1 GiB in mem, two blocks an SM: `mb` megabytes a read (none where mb is 0 or
// less), each from where the last one ended, or from the pool's start where it would run past the end.
struct L2Flush {
  static constexpr size_t kPoolWords = (size_t(1) << 30) / sizeof(uint4);
  uint4* pool = nullptr;
  uint32_t* out = nullptr;
  size_t words = 0, at = 0;
  unsigned blocks = 0;

  L2Flush(MoeBenchBuffers& mem, int mb) {
    if (mb <= 0) return;
    pool = mem.zeroed<uint4>(kPoolWords);
    out = mem.zeroed<uint32_t>(1);
    words = (size_t(mb) << 20) / sizeof(uint4);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    blocks = 2 * unsigned(prop.multiProcessorCount);
  }
  // A read on st.
  void operator()(cudaStream_t st) {
    if (!words) return;
    if (at + words > kPoolWords) at = 0;
    k_flush_l2<<<blocks, 256, 0, st>>>(pool + at, words, out);
    at += words;
  }
  // The next read from the pool's start.
  void restart() { at = 0; }
};

// ---- the benchmarks --------------------------------------------------------------------------------
enum Needs : unsigned {
  kOwnMemory = 0,   // allocates what it needs itself
  kScratch = 1,     // g_bench_scratch laid out for the fixed shapes; one whose shapes come from its arguments grows it
  kCandidates = 2,  // every tuning candidate compiled (FLYX_TUNE_CANDIDATES)
};
struct Benchmark {
  const char *name, *args, *what;
  unsigned needs;
  int (*run)(int argc, char** argv);  // the exit code
};
// false, and why on stderr, in a build without every tuning candidate.
bool has_candidates(const char* name);
inline const char* arg_or(int argc, char** argv, int i, const char* otherwise) { return argc > i ? argv[i] : otherwise; }

// A file's benchmarks, as `cuda_bench help` lists them.
std::vector<Benchmark> gemm_benchmarks();      // gemm.cu
std::vector<Benchmark> block_benchmarks();     // blocks.cu
std::vector<Benchmark> moe_benchmarks();       // moe.cu
std::vector<Benchmark> attention_benchmarks(); // attention.cu
std::vector<Benchmark> head_benchmarks();      // heads.cu
std::vector<Benchmark> hardware_benchmarks();  // hardware.cu
// The benchmarks with a file of their own.
int tune(int argc, char** argv);             // tune.cu; argv from its first argument on
int cold_dot_bench(int argc, char** argv);   // cold_dot.cpp; likewise
void bench_expert_cache();                   // expert_cache.cu
void bench_graphs(int argc, char** argv);    // graphs.cu
int bench_inkling(int argc, char** argv);    // inkling_prefill.cu
void bench_loopctl(int argc, char** argv);   // loopctl.cu
int bench_paging(int argc, char** argv);     // paging.cu
int bench_granules(int argc, char** argv);   // paging.cu
int bench_qwen4(int argc, char** argv);      // qwen4_bench.cu
void bench_relflash(int argc, char** argv);  // relflash.cu
void bench_relround(int argc, char** argv);  // relround.cu
void bench_sublayer(int argc, char** argv);  // sublayer.cu
// The GPU's SM clock (MHz) and board power (W) now, from NVML's library, opened once (paging.cu): false where NVML
// cannot say.
bool gpu_clock_power(unsigned* sm_mhz, double* watts);

}  // namespace flyx::bench
