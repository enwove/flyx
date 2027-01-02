// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What cuda_bench's benchmarks and its tuner (tune.cu) share: buffers and their random contents, a read that pushes
// what a benchmark times out of L2, the launches' scratch and options, timing (of calls and of graph replays), the hash
// of a kernel's outputs, the GGML block types and layers they measure, the routes of their MoE layers, and the list of
// the benchmarks with their arguments.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <sstream>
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

// Buffers freed together, in device memory but for pinned ones.
struct Buffers {
  std::vector<void*> device, host;
  Buffers() = default;
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  ~Buffers() {
    for (void* p : device) CK(cudaFree(p));
    for (void* p : host) CK(cudaFreeHost(p));
  }
  template <class T>
  T* alloc(size_t n) {  // null for none (a staging plane a type does not have)
    if (n == 0) return nullptr;
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    device.push_back(p);
    return p;
  }
  // Every byte `byte`.
  template <class T>
  T* filled(size_t n, int byte) {
    T* p = alloc<T>(n);
    CK(cudaMemset(p, byte, n * sizeof(T)));
    return p;
  }
  template <class T>
  T* zeroed(size_t n) {
    return filled<T>(n, 0);
  }
  template <class T>
  T* copy(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  // Host memory the device reads in place.
  template <class T>
  T* pinned(size_t n) {
    T* p;
    CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
    host.push_back(p);
    return p;
  }
  // Random values in [lo, lo + span); of bytes, span 0: any.
  float* floats(size_t n, uint32_t seed, float lo, float span) {
    float* p = alloc<float>(n);
    k_fill_f<<<1024, 256>>>(p, n, seed, lo, span);
    return p;
  }
  bf16* bf16s(size_t n, uint32_t seed, float lo, float span) {
    bf16* p = alloc<bf16>(n);
    k_fill_bf16<<<1024, 256>>>(p, n, seed, lo, span);
    return p;
  }
  kv16* kv16s(size_t n, uint32_t seed, float lo, float span) {
    kv16* p = alloc<kv16>(n);
    k_fill_kv<<<1024, 256>>>(p, n, seed, lo, span);
    return p;
  }
  uint8_t* bytes(size_t n, uint32_t seed, uint8_t lo = 0, uint8_t span = 0) {
    uint8_t* p = alloc<uint8_t>(n);
    k_fill<<<1024, 256>>>(p, n, seed, lo, span);
    return p;
  }
};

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

// The most rows of a wide round the benchmarks take (one sequence's given drafts; the engine's most:
// FLYX_MAX_WIDE_ROWS).
constexpr int kWideBenchRows = 48;
// A scratch of its own in mem, for passes of `rows` rows of up to k_max values.
inline Scratch pass_scratch(Buffers& mem, int rows, int k_max) {
  const size_t bytes = scratch_bytes(rows, k_max);
  return scratch_in(mem.alloc<uint8_t>(bytes), bytes, rows, k_max);
}
// One whose rounds stage up to `values` values in 8 bits, K up to k_max, and hold the partial sums of a wide round's
// launch (kRoundWideRows rows).
inline Scratch round_scratch(Buffers& mem, size_t values, int k_max) {
  ScratchRoom room;
  room.round_q8 = values;
  room.wide_rows = kRoundWideRows;
  const size_t bytes = scratch_bytes(16, k_max, true, false, true, true, kPlanesStaged, room);
  // (zeroed: the tiles' counters start at zero)
  return scratch_carve(mem.zeroed<uint8_t>(bytes), bytes, 16, k_max, true, false, true, true, kPlanesStaged, room);
}

// ms a call of f, whose launches are on st: three calls first, then the mean of `reps`.
template <class F>
double time_ms(F&& f, int reps, cudaStream_t st = 0) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < 3; ++i) f();
  CK(cudaEventRecord(a, st));
  for (int i = 0; i < reps; ++i) f();
  CK(cudaEventRecord(b, st));
  CK(cudaEventSynchronize(b));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return ms / reps;
}

// The launches `body` makes on st, captured as the engine captures a round's.
struct Graph {
  cudaStream_t st;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  template <class F>
  Graph(cudaStream_t st, F&& body) : st(st) {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
  }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() {
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
  }
  void launch() const { CK(cudaGraphLaunch(exec, st)); }
};
// us a replay of the graph `body` captures on st (time_ms).
template <class F>
double graph_us(cudaStream_t st, F&& body, int reps) {
  const Graph graph(st, body);
  return 1e3 * time_ms([&] { graph.launch(); }, reps, st);
}

// The FNV-1a hash of n bytes, or of n values on the device: builds compare the bits their kernels give.
inline uint64_t fnv1a(const void* p, size_t n, uint64_t h = 14695981039346656037ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
  return h;
}
template <class T>
uint64_t device_fnv1a(const T* d, size_t n, uint64_t h = 14695981039346656037ull) {
  std::vector<T> v(n);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return fnv1a(v.data(), n * sizeof(T), h);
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
// The type named so, or null.
inline const BlockType* block_type(const std::string& name) {
  for (const BlockType& t : kBlockTypes)
    if (name == t.name) return &t;
  return nullptr;
}
inline const Shape kBlockShapes[] = {{"mlp gate, up", 17408, 5120}, {"mlp down", 5120, 17408}, {"gdn out", 5120, 6144},
                                     {"attention q", 12288, 5120},  {"gdn qkv", 10240, 5120},  {"gdn z", 6144, 5120},
                                     {"attention k", 1024, 5120},   {"gdn a", 48, 5120},       {"head", 248320, 5120},
                                     {"4b gate, up", 9216, 2560},   {"4b down", 2560, 9216},   {"4b qkv", 8192, 2560},
                                     {"4b out", 2560, 4096},        {"4b gdn a", 32, 2560}};

// The bytes a block matrix of N x K takes, scales and all.
inline size_t block_bytes(int dtype, int N, int K) {
  const BlockLayout l = blocks_layout(dtype);
  return size_t(N) * K / l.values * (l.stride + 2 * l.scales);
}
// A block matrix of random bytes, valid blocks of every type.
inline BlockMat block_matrix(Buffers& mem, int dtype, int N, int K, uint32_t seed) {
  const BlockLayout l = blocks_layout(dtype);
  const size_t blocks = size_t(N) * K / l.values;
  uint8_t* data = mem.bytes(blocks * l.stride, 101u + seed);
  uint16_t* scales = nullptr;
  if (l.scales) {
    scales = mem.alloc<uint16_t>(blocks * l.scales);
    k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + seed);
  } else {
    k_fill_block_heads<<<1024, 256>>>(data, blocks, l.stride, 7u + seed);
  }
  return {data, scales, dtype, N};
}
// Copies of one, more than L2 holds together (one of a head of more than 100000 columns).
inline std::vector<BlockMat> block_copies(Buffers& mem, int dtype, int N, int K) {
  const size_t copies = N > 100000 ? 1 : (512ull << 20) / block_bytes(dtype, N, K) + 1;
  std::vector<BlockMat> w;
  for (size_t c = 0; c < copies; ++c) w.push_back(block_matrix(mem, dtype, N, K, uint32_t(c)));
  return w;
}
inline std::vector<BlockMat> block_copies(Buffers& mem, const BlockType& t, const Shape& s) {
  return block_copies(mem, t.dtype, s.N, s.K);
}

// Copies of an NVFP4 matrix N x K, every code pair `codes` and its scales and row factors finite: q[i]'s scales s[i]
// lie after it.
struct Fp4Copies {
  std::vector<uint8_t*> q, s;
  float* rs;
  size_t bytes;  // a copy's codes and scales
};
inline Fp4Copies fp4_copies(Buffers& mem, int N, int K, size_t copies, int codes = 0x11) {
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  Fp4Copies w{{}, {}, mem.zeroed<float>(N), qb + sb};
  for (size_t i = 0; i < copies; ++i) {
    w.q.push_back(mem.filled<uint8_t>(qb + sb, codes));
    w.s.push_back(w.q.back() + qb);
    CK(cudaMemset(w.s.back(), 0x38, sb));
  }
  return w;
}

struct MoeShape {
  const char* label;
  int E, top, H, I;
};
inline constexpr MoeShape kNano{"NemoChonk Nano", 512, 10, 768, 4096};

inline size_t expert_block_bytes(int dtype, int N, int K) {
  const BlockLayout l = blocks_layout(dtype);
  const size_t blocks = size_t(N) * K / l.values;
  return blocks * l.stride + l.expert_scale_bytes(dtype, blocks);
}

// E8M0 exponents in 118..123, giving scales of 2^-10 to 2^-5 for the doubled codes.
static __global__ void k_fill_mxfp4_exps(uint8_t* p, size_t pitch, size_t rows, size_t units, uint32_t seed) {
  const size_t n = rows * units;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[(i / units) * pitch + i % units] = uint8_t(118u + weight_hash(i, seed) % 6u);
}

// Only the separate MXFP8 plane pads the exponent rows.
inline BlockMat mxfp4_expert_matrix(Buffers& mem, int N, int K, uint32_t seed, bool mxfp8) {
  const BlockLayout l = blocks_layout(FLYX_DT_GGML_MXFP4);
  const size_t units = size_t(K / l.values), pitch = mxfp8 ? size_t(mxfp4_e8_pitch(K)) : units;
  auto* data = mem.bytes(size_t(N) * units * l.stride, seed);
  auto* exps = mem.zeroed<uint8_t>(size_t(N) * pitch);
  k_fill_mxfp4_exps<<<1024, 256>>>(exps, pitch, N, units, seed + 1);
  BlockMat w{data, mxfp8 ? nullptr : reinterpret_cast<const uint16_t*>(exps), FLYX_DT_GGML_MXFP4, N};
  if (mxfp8) w.e8 = exps;
  w.mxfp8 = mxfp8;
  return w;
}

// E experts N x K of random weights: NVFP4's planes, or a block type's with 8-bit inputs.
inline ExpertMat expert_matrix(Buffers& mem, int dtype, int E, int N, int K, uint32_t seed = 0) {
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  W.rs = mem.floats(E, 7u, 0.5f, 0.5f);
  if (dtype == FLYX_DT_GGML_NVFP4) {
    const size_t values = size_t(E) * N * K;
    W.q = mem.bytes(values / 2, 101u + seed);
    W.s = mem.bytes(values / 16, 103u + seed, 16, 32);
  } else {
    W.blk = dtype == FLYX_DT_GGML_MXFP4 ? mxfp4_expert_matrix(mem, E * N, K, 101u + seed, false)
                                         : block_matrix(mem, dtype, E * N, K, seed);
    W.blk.q8 = true;
  }
  return W;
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

// The experts of `rows` rows, `top` distinct ones of E a row, drawn with weights 1 / (rank + 1)^0.8 of a shuffled bank.
inline std::vector<int> zipf_routes(int rows, int E, int top) {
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
  std::vector<int> routes(size_t(rows) * top);
  for (int r = 0; r < rows; ++r) {
    int* row = &routes[size_t(r) * top];
    for (int k = 0; k < top; ++k) do {
        const double u = double(next() >> 11) * (1.0 / 9007199254740992.0) * total;
        row[k] = bank[size_t(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin())];
      } while (std::find(row, row + k, row[k]) != row + k);
  }
  return routes;
}

// k_flush_l2's reads over a pool of 1 GiB in mem, two blocks an SM: `mb` megabytes a read (none where mb is 0 or
// less), each from where the last one ended, or from the pool's start where it would run past the end.
struct L2Flush {
  static constexpr size_t kPoolWords = (size_t(1) << 30) / sizeof(uint4);
  uint4* pool = nullptr;
  uint32_t* out = nullptr;
  size_t words = 0, at = 0;
  unsigned blocks = 0;

  L2Flush(Buffers& mem, int mb) {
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
// The items of a comma-separated list, and those of a list of numbers.
inline std::vector<std::string> items(const std::string& list) {
  std::vector<std::string> out;
  std::stringstream in(list);
  for (std::string item; std::getline(in, item, ',');)
    if (!item.empty()) out.push_back(item);
  return out;
}
inline std::vector<int> ints(const std::string& list) {
  std::vector<int> out;
  for (const std::string& item : items(list)) out.push_back(std::atoi(item.c_str()));
  return out;
}
// The numbers given from argument i on, or `otherwise`.
inline std::vector<int> ints_from(int argc, char** argv, int i, std::vector<int> otherwise) {
  if (argc <= i) return otherwise;
  std::vector<int> out;
  for (; i < argc; ++i) out.push_back(std::atoi(argv[i]));
  return out;
}

// The row counts of a list, each from lo to hi; a usage error otherwise.
inline std::vector<int> parse_rows_csv(const std::string& s, int lo, int hi, const char* cmd) {
  std::vector<int> rows;
  for (const std::string& tok : items(s)) {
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
