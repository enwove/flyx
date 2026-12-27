// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernel tests share (op_test*.cu): inputs, transfers, the check against a reference, the scratch
// main() sets up; and the tests, one file per family of kernels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp8.h>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "ops/ops.h"

namespace flyx::cuda {
struct Lin;       // backends/cuda/blocks.h
struct MlpBlock;
}  // namespace flyx::cuda

namespace flyx::optest {

using namespace flyx;
using namespace flyx::cuda;
using Vec = std::vector<double>;

inline int g_fail = 0;

// Whether a Linux process's GPU is a Windows host's (WSL2; op_test_host.cpp, by core/os).
bool windows_hosts_gpu();

// The checks on what a kernel before a programmatic dependent writes late (op_test_inkling2.cu).
// Device bytes such a kernel writes, and what it writes into them.
struct LateSpan {
  void* dst;
  const void* src;
  size_t bytes;
};
// The spans poisoned (0xff), then each source written into its span late on `st`, as the kernel before a round's
// dependent writes what that one reads: on entry the kernel lets a programmatic dependent launched after it start, as
// every kernel of a round does, spends `spins` FMAs one after the other (2 ns each on an RTX PRO 6000 Blackwell), then
// copies.  A dependent launched next on st that reads the spans before it waits takes the poison where it starts
// early: CUDA lets it and never promises it, and under WDDM it may not (expect_dependents_start_early).  Outside a
// capture the device is synchronized first: st orders nothing with the tests' other streams.  6 spans at most.
void write_late(const LateSpan* spans, int n, cudaStream_t st, int spins = 400000);
// The stream of the checks on what is written late: one of its own, as a session's rounds have.
cudaStream_t late_stream();
// Whether the device's work is scheduled under WDDM: a Windows display device (not TCC), or a Windows host's GPU in a
// Linux process (WSL2).
bool wddm_device();
// Whether a dependent launched after write_late starts before the spans are written, on a stream and in a captured
// graph: so on sm_90 and later, where the checks on what is written late then tell a kernel that reads before it
// waits; never before sm_90, where every launch is an ordinary one (ok, or FAIL).  Not asked under WDDM, where the
// driver may run a dependent after: its skip line says those checks hold the bits alone, not that a kernel waits.
// Each test with such checks asks it first.
void expect_dependents_start_early();

// Every test draws its inputs from a sequence of its own, seeded by its name and parameters (FNV-1a of them), so a
// test added, changed or reordered leaves the other tests' inputs as they were.  FLYX_OPS_SEED=S gives every
// test other inputs (a tolerance is for any inputs, not for one set).
inline std::mt19937 rng;

// cuda_op_test --bits FILE: every buffer a test copies back from the device (cuda_copy, cuda_copy_async), which is how
// every output reaches the check, is hashed (FNV-1a 64) into FILE as "<seed key> #<n> <hash>", n counting the copies
// since the test's seed().
// A change that must leave existing kernels' bits alone (a template's new parameter, a launcher's new mode) shows it
// with equal files from the tree before and after, on one GPU and build configuration (tools/compare_bits.py).
inline FILE* g_bits = nullptr;
inline std::string g_bits_key = "(before the first seed)";
inline int g_bits_copies = 0;
inline void record_bits(const void* p, size_t bytes) {
  if (!g_bits) return;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
  std::fprintf(g_bits, "%s #%d %016llx\n", g_bits_key.c_str(), g_bits_copies++, static_cast<unsigned long long>(h));
}
// The copy's destination is host memory (cudaMemcpyDefault names no direction).
inline bool to_host(void* dst, cudaMemcpyKind kind) {
  if (kind == cudaMemcpyDeviceToHost) return true;
  if (kind != cudaMemcpyDefault) return false;
  cudaPointerAttributes a{};
  if (cudaPointerGetAttributes(&a, dst) != cudaSuccess) {
    cudaGetLastError();  // an unregistered host pointer, on older runtimes
    return true;
  }
  return a.type == cudaMemoryTypeHost || a.type == cudaMemoryTypeUnregistered;
}
// The tests' cudaMemcpy and cudaMemcpyAsync: a copy into host memory recorded (--bits).
inline cudaError_t cuda_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, kind);
  if (e == cudaSuccess && g_bits && to_host(dst, kind)) record_bits(dst, bytes);
  return e;
}
inline cudaError_t cuda_copy_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t stream = 0) {
  const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, stream);
  if (e == cudaSuccess && g_bits && to_host(dst, kind)) {
    const cudaError_t s = cudaStreamSynchronize(stream);  // the bytes are there once the copy is
    if (s != cudaSuccess) return s;
    record_bits(dst, bytes);
  }
  return e;
}

template <class... A>
inline void seed(const char* test, A... params) {
  std::string key = test;
  ((key += " " + std::to_string(params)), ...);
  if (const char* s = std::getenv("FLYX_OPS_SEED")) key += std::string(" seed ") + s;
  uint32_t h = 2166136261u;
  for (const unsigned char c : key) h = (h ^ c) * 16777619u;
  rng.seed(h);
  g_bits_key = key;
  g_bits_copies = 0;
}

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

inline Vec randv(size_t n, double scale = 1.0) {
  std::normal_distribution<double> d(0.0, scale);
  Vec v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

inline uint16_t to_bf16(double x) {
  float f = float(x);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
inline double from_bf16(uint16_t h) { return ops::bf16_to_double(h); }
inline void round_bf16(Vec& v) {
  for (auto& x : v) x = from_bf16(to_bf16(x));
}
// binary16 (the K/V caches), nearest even.
inline uint16_t to_f16(double x) {
  const __half h = __float2half_rn(float(x));
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
inline double from_f16(uint16_t u) {
  __half h;
  std::memcpy(&h, &u, 2);
  return double(__half2float(h));
}
inline void round_f16(Vec& v) {
  for (auto& x : v) x = from_f16(to_f16(x));
}

template <class T>
T* dev(size_t n) {
  T* p;
  CK(cudaMalloc(&p, n * sizeof(T) + 16));
  CK(cudaMemset(p, 0, n * sizeof(T) + 16));
  return p;
}
inline std::vector<float> as_f32(const Vec& v) {
  std::vector<float> f(v.size());
  std::transform(v.begin(), v.end(), f.begin(), [](double x) { return float(x); });
  return f;
}
inline float* up(const Vec& v) {
  const auto f = as_f32(v);
  float* p = dev<float>(f.size());
  CK(cuda_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
  return p;
}
inline bf16* up_bf16(const Vec& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = to_bf16(v[i]);
  bf16* p = dev<bf16>(h.size());
  CK(cuda_copy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return p;
}
inline kv16* up_f16(const Vec& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = to_f16(v[i]);
  kv16* p = dev<kv16>(h.size());
  CK(cuda_copy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return p;
}
// A host vector's elements on the device as they are (nullptr for none: a plane the kernel must not read).
template <class T>
T* up_plane(const std::vector<T>& v) {
  if (v.empty()) return nullptr;
  T* d = dev<T>(v.size());
  CK(cuda_copy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
inline Vec down(const float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<float> f(n);
  CK(cuda_copy(f.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return Vec(f.begin(), f.end());
}
inline Vec down_f16(const kv16* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> h(n);
  CK(cuda_copy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  Vec v(n);
  for (size_t i = 0; i < n; ++i) v[i] = from_f16(h[i]);
  return v;
}
inline Vec down_bf16(const bf16* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> h(n);
  CK(cuda_copy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  Vec v(n);
  for (size_t i = 0; i < n; ++i) v[i] = from_bf16(h[i]);
  return v;
}
inline std::vector<int> down_i(const int* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<int> v(n);
  CK(cuda_copy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return v;
}
// Device memory as it is.
inline std::vector<uint8_t> down_bytes(const void* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> b(n);
  if (n) CK(cuda_copy(b.data(), p, n, cudaMemcpyDeviceToHost));
  return b;
}

// max |a-b| / max(|b|) for a pair of finite outputs.
inline double relative_error(const Vec& got, const Vec& want) {
  if (got.size() != want.size()) return std::numeric_limits<double>::infinity();
  double err = 0, scale = 1e-30;
  for (size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return std::numeric_limits<double>::infinity();
    err = std::max(err, std::fabs(got[i] - want[i]));
    scale = std::max(scale, std::fabs(want[i]));
  }
  return err / scale;
}
inline void expect(const std::string& what, const Vec& got, const Vec& want, double tol) {
  const double err = relative_error(got, want);
  const bool ok = err <= tol;
  std::printf("  %-4s %-48s rel err %.2e (tol %.0e)\n", ok ? "ok" : "FAIL", what.c_str(), err, tol);
  if (!ok) ++g_fail;
}

// The buffers of one case held to the same bytes as another launch's (a float's zeros of either sign and its NaNs
// told apart): one line for the case, naming the buffers that differ.
struct SameBytes {
  std::string differ;
  size_t bytes = 0;
  void add(const std::string& buffer, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
    bytes += want.size();
    if (got != want) differ += (differ.empty() ? "" : ", ") + buffer;
  }
  void report(const std::string& what) {
    const std::string result = differ.empty() ? "the same " + std::to_string(bytes) + " bytes" : "differ: " + differ;
    std::printf("  %-4s %s: %s\n", differ.empty() ? "ok" : "FAIL", what.c_str(), result.c_str());
    if (!differ.empty()) ++g_fail;
  }
};

// Launches of the tests: the default stream, the scratch set up in main(), the default options.
inline Launch TL;

// The backend's regions as it runs them, from a host translation unit (op_test_regions.cpp: the region headers include
// core headers, which no CUDA translation unit includes): gemm on a weight of any format (regions/linear.cpp) and an
// MLP block (regions/layers.cpp mlp_body; branch: down's rows into it, not added to x, as beside experts).
void region_gemm(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                 const Launch& L);
void region_mlp_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
                     const Launch& L, bool fused, float* branch = nullptr);

// The kernel of every launch of a call on `st`, as the kernel nodes of its graph name them, in the graph's order of
// its nodes (the call captured: nothing runs).
template <class F>
std::vector<void*> captured_kernels(cudaStream_t st, F&& call) {
  cudaGraph_t g;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  call();
  CK(cudaStreamEndCapture(st, &g));
  size_t count = 0;
  CK(cudaGraphGetNodes(g, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CK(cudaGraphGetNodes(g, nodes.data(), &count));
  std::vector<void*> kernels;
  for (cudaGraphNode_t n : nodes) {
    cudaGraphNodeType type;
    CK(cudaGraphNodeGetType(n, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams p{};
    CK(cudaGraphKernelNodeGetParams(n, &p));
    kernels.push_back(p.func);
  }
  CK(cudaGraphDestroy(g));
  return kernels;
}
// The kernels a call launches on `st` (captured_kernels').
template <class F>
std::set<void*> launched_kernels(cudaStream_t st, F&& call) {
  const std::vector<void*> kernels = captured_kernels(st, call);
  return {kernels.begin(), kernels.end()};
}
// The kernel launches of a call on `st`, each one counted (captured_kernels').
template <class F>
int kernel_launches(cudaStream_t st, F&& call) {
  return int(captured_kernels(st, call).size());
}
// The kernels of a launch within the parameters a round graph's kernel node is priced with (backends/cuda/backend.h:
// kGraphParamBytes, which the round graphs' device-memory tests hold every kernel of a round to), by the driver's own
// figure of each (cuFuncGetParamInfo, from CUDA 12.4; a skip where it has none).
void expect_graph_params(const std::string& what, const std::set<void*>& kernels);

// GGML block weights (op_test_blocks.cu): a type and where a file block of it keeps its binary16 scales; n random
// blocks of it as a file stores them; the file's blocks on the device as the kernels read them.
struct BlockType {
  int dtype;
  const char* name;
  std::vector<int> scales_at;
};
extern const BlockType kBlockTypes[21];
const BlockType& block_type(int dtype);
std::vector<uint8_t> random_blocks(const BlockType& bt, size_t n);
BlockMat up_blocks(int dtype, const std::vector<uint8_t>& file, int rows, bool host = false);

// The test scratch's rows x K in 8 bits as a fused producer or blocks_stage left them: the integers, the scales
// and a round's sums (up to 16 rows; round: a wide round's rows, Launch::round_rows, which have them too).
struct Q8Rows {
  std::vector<int8_t> q;
  std::vector<float> d, sums;
  bool operator==(const Q8Rows& o) const {
    auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    return q == o.q && same_bits(d, o.d) && same_bits(sums, o.sums);
  }
};
// A scratch's rows [first_row, first_row + rows) of K in 8 bits: the integers, the scales and (sums) a round's sums.
inline Q8Rows q8_rows_of(const Scratch& sc, size_t first_row, int rows, int K, bool sums) {
  CK(cudaDeviceSynchronize());
  const size_t at = first_row * size_t(K), count = size_t(rows) * size_t(K);
  Q8Rows r;
  r.q.resize(count);
  r.d.resize(count / 32);
  CK(cuda_copy(r.q.data(), sc.q8 + at, count, cudaMemcpyDeviceToHost));
  CK(cuda_copy(r.d.data(), sc.q8_scale + at / 32, r.d.size() * 4, cudaMemcpyDeviceToHost));
  if (sums) {
    r.sums.resize(count / 16);
    CK(cuda_copy(r.sums.data(), sc.q8_sums + at / 16, r.sums.size() * 4, cudaMemcpyDeviceToHost));
  }
  return r;
}
inline Q8Rows q8_rows(int rows, int K, bool round = false) {
  const Scratch& sc = *TL.scratch;
  if (round && size_t(rows) * K > sc.q8_round_cap)
    throw std::logic_error("the test scratch holds no such round in 8 bits");
  return q8_rows_of(sc, 0, rows, K, rows <= 16 || round);
}
// A scratch's first `count` values in 8 bits, their scales and their sums: bytes no producer writes.
inline void poison_q8(const Scratch& sc, size_t count) {
  CK(cudaMemset(sc.q8, 0x80, count));
  CK(cudaMemset(sc.q8_scale, 0xff, count / 32 * sizeof(float)));
  CK(cudaMemset(sc.q8_sums, 0xff, count / 16 * sizeof(float)));
}
// What a fused producer stages for the next GEMM of `rows` rows of K values, where split_out puts them (the 8-bit rows
// with a round's sums, or the bf16 parts or float32 rows), overwritten: no check passes on what an earlier launch left
// there.
inline void poison_staged(int rows, int K, bool q8) {
  const Out o = split_out(TL, rows, K, q8);
  const size_t n = size_t(rows) * K;
  CK(cudaDeviceSynchronize());
  if (q8) {
    CK(cudaMemset(o.q8, 0x5a, n));
    CK(cudaMemset(o.q8_d, 0x5a, n / 32 * sizeof(float)));
    if (o.q8_sums) CK(cudaMemset(o.q8_sums, 0x5a, n / 16 * sizeof(float)));
  } else {
    for (bf16* p : {o.hi, o.mid, o.lo})
      if (p) CK(cudaMemset(p, 0x5a, n * sizeof(bf16)));
    if (o.f32) CK(cudaMemset(o.f32, 0x5a, n * sizeof(float)));
  }
}

// What a round's 8-bit producer writes of rows of K values by the float64 reference (ops::round_q8 a row): the
// integers where round_q8_at puts them and each group's scale times the sum of each 16.  Non-finite groups (where
// ops::round_q8 zeros the scale while kernels keep m / 127) and subnormal edge groups are held to blocks_stage's bytes
// (test_rmsnorm_q8_split).
inline Q8Rows reference_round_q8(const Vec& values, int K) {
  Q8Rows out;
  out.q.resize(values.size());
  out.d.resize(values.size() / 32);
  out.sums.resize(values.size() / 16);
  std::vector<int8_t> row(static_cast<size_t>(K));
  for (size_t base = 0; base < values.size(); base += K) {
    ops::round_q8(values.data() + base, K, row.data(), out.d.data() + base / 32);
    // Within each span of up to 32 groups, all first halves precede all second halves.
    for (int first = 0; first < K / 32; first += 32) {
      const int groups = std::min(32, K / 32 - first);
      for (int half = 0; half < 2; ++half) {
        for (int g = 0; g < groups; ++g) {
          const int group = first + g;
          const int8_t* src = row.data() + 32 * group + 16 * half;
          std::copy_n(src, 16, out.q.data() + base + first * 32 + (half * groups + g) * 16);
          int sum = 0;
          for (int i = 0; i < 16; ++i) sum += src[i];
          out.sums[base / 16 + group * 2 + half] = out.d[base / 32 + group] * float(sum);
        }
      }
    }
  }
  return out;
}

inline DevParams* params(int position, int round = 0) {
  DevParams p{};
  p.position = position;
  p.round = round;
  DevParams* d = dev<DevParams>(1);
  CK(cuda_copy(d, &p, sizeof(p), cudaMemcpyHostToDevice));
  return d;
}

// Which of a row's n scores k_select_long's bracket samples: min(n, 4096) of them (its kLongSample), evenly spaced.
// The select tests put a row's largest scores off them or on them, where the bracket misses.
inline std::vector<char> select_long_sampled(int n) {
  constexpr int kSample = 4096;
  const int S = std::min(n, kSample);
  std::vector<char> sampled(size_t(n), 0);
  for (int j = 0; j < S; ++j) sampled[size_t(int64_t(j) * n / S)] = 1;
  return sampled;
}

// `bytes` of device memory copied to page-locked host memory the device reads in place (a copy in host memory's home).
template <class T>
T* host_mapped(const T* src, size_t n) {
  void* h = nullptr;
  CK(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
  CK(cuda_copy(h, src, n * sizeof(T), cudaMemcpyDeviceToHost));
  return static_cast<T*>(h);
}

// A copy read in `n` chunks of the scan's `splits` (StrataChunks), as the runtime's copy ring reads a copy in host
// memory: chunk c holds the keys its splits read for rows at positions [position, position + rows) (whole 32-key
// tiles), a buffer of its own addressed by position, copied there from the whole copy `src` (on the device) on `st`
// before its scan.  `cap`: the copy's positions; `words`: its 32-bit words a position and KV head.
inline StrataChunks chunked_copy(const KvRef& src, int nkv, int cap, int words, int position, int rows, int splits,
                                 int n, cudaStream_t st) {
  StrataChunks ch;
  ch.n = n;
  const size_t group = size_t(nkv) * 16 * size_t(words) * sizeof(uint32_t), grid = size_t(nkv) * sizeof(__half2);
  struct Chunk {
    int lo = 0, hi = 0;
    StrataChunks::View v;
  };
  auto chunks = std::make_shared<std::vector<Chunk>>(size_t(n));
  for (int c = 0; c < n; ++c) {
    const int s0 = c * splits / n, s1 = (c + 1) * splits / n;
    int lo = INT_MAX, hi = 0;
    for (int r = 0; r < rows; ++r) {
      int a = 0, b = 0, x = 0, y = 0;
      attn_split_range(position + r + 1, s0, splits, &a, &b);
      attn_split_range(position + r + 1, s1 - 1, splits, &x, &y);
      lo = std::min(lo, a);
      hi = std::max(hi, y);
    }
    lo = lo / 32 * 32;
    hi = std::max(hi, lo);
    const int top = std::min((hi + 31) / 32 * 32, strata_positions(cap));
    const size_t codes = size_t(std::max(32, top - lo) / 16) * group, grids = size_t(std::max(32, hi - lo)) * grid;
    uint8_t* at = dev<uint8_t>(2 * codes + 2 * grids);
    auto back = [](uint8_t* p, size_t off) { return reinterpret_cast<uintptr_t>(p) - off; };
    const size_t code_off = size_t(lo / 16) * group, grid_off = size_t(lo) * grid;
    Chunk& k = (*chunks)[size_t(c)];
    k.lo = lo;
    k.hi = hi;
    k.v.kq = reinterpret_cast<uint32_t*>(back(at, code_off));
    k.v.vq = reinterpret_cast<uint32_t*>(back(at + codes, code_off));
    k.v.kqs = reinterpret_cast<__half2*>(back(at + 2 * codes, grid_off));
    k.v.vqs = reinterpret_cast<__half2*>(back(at + 2 * codes + grids, grid_off));
    ch.split[c] = s0;
    ch.view[c] = k.v;
    ch.lo[c] = hi > lo ? lo : INT_MAX;
  }
  ch.split[n] = splits;
  ch.before = [=](int c) {
    const Chunk& k = (*chunks)[size_t(c)];
    if (k.hi <= k.lo) return;
    const int top = std::min((k.hi + 31) / 32 * 32, strata_positions(cap));
    const size_t code_off = size_t(k.lo / 16) * group, codes = size_t((top - k.lo) / 16) * group;
    const size_t grid_off = size_t(k.lo) * grid, grids = size_t(k.hi - k.lo) * grid;
    auto copy = [&](const void* from, void* to, size_t off, size_t bytes) {
      CK(cuda_copy_async(static_cast<uint8_t*>(to) + off, static_cast<const uint8_t*>(from) + off, bytes,
                         cudaMemcpyDeviceToDevice, st));
    };
    copy(src.kq, k.v.kq, code_off, codes);
    copy(src.vq, k.v.vq, code_off, codes);
    copy(src.kqs, k.v.kqs, grid_off, grids);
    copy(src.vqs, k.v.vqs, grid_off, grids);
  };
  ch.after = [](int) {};
  return ch;
}

inline flyx_tensor_view view_of(const Vec& w, std::vector<uint16_t>* store, int N, int K) {
  store->resize(w.size());
  for (size_t i = 0; i < w.size(); ++i) (*store)[i] = to_bf16(w[i]);
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_BF16;
  t.ndim = 2;
  t.shape[0] = N;
  t.shape[1] = K;
  t.data = store->data();
  return t;
}

// The expert GEMMs' scratch for R rows of top_k experts of E (H wide, I an expert), as the engine sizes it: the
// pairs and their tasks, down_buf max(H, 2 I) floats a pair (the down GEMM's outputs, and a bf16 experts' pass's
// gate | up ahead of their activation), and one buffer for the staged rows (8-bit with their scales and sums, or
// bf16).
inline MoeScratch moe_scratch(int R, int top_k, int E, int H, int I) {
  MoeScratch msc{};
  msc.pairs = dev<int>(size_t(R) * top_k);
  // the defaults' room (the tests' options), the most any table's plans take: one size's tasks need only the pairs
  msc.tasks = dev<MoeTask>(size_t(moe_task_room(-1, R * top_k, E, R)));
  msc.n_tasks = dev<int>(kMoeTaskClasses);
  msc.down_buf = dev<float>(size_t(R) * top_k * std::max(H, 2 * I));
  msc.stage_elems = std::max(size_t(R) * H, size_t(R) * top_k * I);
  const size_t q8_a = (msc.stage_elems + 255) / 256 * 256;
  const size_t q8_d = (((msc.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
  const size_t q8_s = (((msc.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
  uint8_t* stage = dev<uint8_t>(std::max(msc.stage_elems * sizeof(bf16), q8_a + q8_d + q8_s));
  msc.q8_a = reinterpret_cast<int8_t*>(stage);
  msc.q8_d = reinterpret_cast<float*>(stage + q8_a);
  msc.q8_s = reinterpret_cast<float*>(stage + q8_a + q8_d);
  msc.bf16_a = reinterpret_cast<bf16*>(stage);
  msc.chunk_rows = R;
  msc.max_experts = E;
  msc.max_top_k = top_k;
  return msc;
}
// E NVFP4 experts [N][K] of random values as the loader holds a GGML NVFP4 file's (ExpertMat::q, s, rs: codes, e4m3
// block scales, an expert's scale; each expert's scale a factor of its own), and their float64 values
// (op_test_gpt_oss.cu).
ExpertMat nvfp4_experts(int E, int N, int K, Vec* f64);
inline void free_scratch(const MoeScratch& msc) {  // q8_a: the staging buffer's start
  for (void* p : {static_cast<void*>(msc.pairs), static_cast<void*>(msc.tasks), static_cast<void*>(msc.n_tasks),
                  static_cast<void*>(msc.down_buf), static_cast<void*>(msc.q8_a)})
    CK(cudaFree(p));
}
// A row as GGML block weights take it in 8 bits (FLYX_ACT_Q8, ops::round_q8): each value its integer times its
// group's scale.
inline void round_q8_row(double* row, int K) {
  std::vector<int8_t> p(static_cast<size_t>(K));
  std::vector<float> d(static_cast<size_t>(K / 32));
  ops::round_q8(row, K, p.data(), d.data());
  for (int i = 0; i < K; ++i) row[i] = double(p[size_t(i)]) * double(d[size_t(i / 32)]);
}

void test_gemm();
void test_gemm_fp4_glu();
void test_gemm_round();
void test_gemm_tables_compiled();
void test_gemm_tuning_auto();
void test_rmsnorm();
void test_round_rows_bf16();
void test_gather_f32_rows();
void test_swiglu_vec4();
void test_blocks();
void test_q8_0_pass();
void test_blocks_decode_once();
void test_blocks_decode_once_pdl();
void test_blocks_decode_once_glu();
void test_blocks_round_stacks();
void test_blocks_round_glu();
void test_blocks_round_side();
void test_blocks_round_group();
void test_blocks_round_group_long_k();
void test_blocks_round_wide();
void test_rmsnorm_q8_inputs();
void test_attention(int hd, int rot, int nh, int nkv, int rows, int ctx, bool causal, double theta, int window = 0,
                    bool qk_norm = true);
void test_attention_staged(int nh, int nkv, int ctx);
void test_attention_fp8(int hd, int rot, int nh, int nkv, int rows, int ctx, double theta, bool qk_norm = true);
void test_attention_nvfp4(int hd, int rot, int nh, int nkv, int rows, int ctx, double theta, bool qk_norm = true);
void test_flash_sums_range(int hd, bool nvfp4);
void test_attention_tree(int hd, int nh, int nkv, int ctx);
void test_attention_seqs();
void test_attention_seqs_shapes();
void test_kv16_saturation();
void test_draft_ctx_kv_quantized();
void test_attn_prep_pdl_and_nvfp4();
void test_strata(int hd, int nh, int nkv, int rows, int ctx, int bits, kv_storage::KvFormat fmt);
void test_strata(int hd, int nh, int nkv, int rows, int ctx, int bits, bool fp8);
void test_strata_cta2_rows(int hd, int nh, int nkv, int ctx);
void test_pageable_kv_ops();
void test_ring_publish();
void test_quantize_nvfp4();
void test_quantize_rows_nvfp4_widths();
void test_rmsnorm_nvfp4();
void test_hc();
void test_hc_prefill_tma_mix();
void test_sparse_index();
void test_sparse_index_wide(kv_storage::KvFormat fmt, bool rotary, bool yarn = false);
void test_sparse_index_indirection();
void test_sparse_index_prefill_tc();
void test_qsa_dynamic_tiling();
void test_sparse_index_rollback_and_prec();
void test_qsa_decode_tc();
void test_qsa_select();
void test_qsa_score_tc_fp8();
void test_qsa_score_tc_bits();
void test_qsa_score_vec();
void test_qsa_rope_table();
void test_qsa_cache(kv_storage::KvFormat fmt, bool overflow);
void test_qsa_store_bits();
void test_ple();
void test_gdn(const GdnDims d, const int rows, const double tol);
void test_gdn_seqs(const GdnDims d);
void test_gdn_fold_piece();
void test_gdn_chunk(const GdnDims d, const int rows, const int pos0, const double tol);
void test_gdn_conv_prep(const GdnDims d, const bool bf16_rows);
void test_gemm_glu(int M, int I, int K);
void test_gemm_tc_units();
void test_gemm_w4a4(int M, int N, int K);
void test_draft_pick(int V, int K, bool plant, bool pick = true);
void test_draft_pick_rough(int V, int K);
void test_draft_pick_seqs();
void test_draft_pick_seqs_shapes();
void test_draft_step_seqs();
void test_draft_step_seqs_shapes();
void test_draft_pick_blocks();
void test_draft_pick_fp4();
void test_head_screen();
void test_quantize_q8_0();
void test_fused_producers();
void test_lora();
void test_lora_kernels();
void test_lora_packed();
void test_moe_lora();
void test_grouped_conv();
void test_fp4();
void sweep_hybrid_split();
void test_expert_cache();
void test_hybrid_gate_up();  // op_test_hybrid.cu
void test_dense_cpu_mlp_exact();  // op_test_hybrid.cu
void test_penalize();
void test_wide_rows_choice();
void test_sample();
void test_select();
void test_selector_walk_pairs();
void test_selector_tree_pairs();
void test_stop_decide();
void test_logprobs_rows();
void test_accept();
void test_dspine();
void test_layernorm();
void test_add_bias();
void test_vact();
void test_gemm_f32();
void test_vision_pos_embed();
void test_vision_rope_2d();
void test_vision_attention();
void test_vision_avg_pool();
void test_vision_windows();
void test_vision_interleave();
void test_embed_scatter();
void test_mrope();
void test_inkling2_softcap();
void test_inkling2_attn_res();
void test_inkling2_loop_ctrl();
void test_inkling2_loop_control();
void test_inkling2_router_f32();
void test_inkling2_linear_f32();
void test_linear_f32_pass();
void test_inkling2_shortconv();
void test_inkling2_shortconv_seqs();
void test_inkling2_accept_seqs();
void test_inkling2_shortconv_fold_seqs();
void test_inkling2_context_seqs();
void test_inkling2_sublayer_fusion();
void test_inkling2_sublayer_seqs();
void test_inkling2_rel_prep_kv_sc();
void test_inkling2_materialize_strata();
void test_inkling2_rel_attn();
void test_inkling2_rel_seqs();
void test_inkling2_rel_round();
void test_inkling2_rel_round_far();
void test_inkling2_rel_strata();
void test_inkling2_moe();
void test_moe_prompt_fast();
void test_moe_separate_gate_up();  // op_test_separate.cu
void test_dspark();
void test_gpt_oss();
void test_gemma4();
void test_nemotron_h();
void test_prefill_shapes();  // op_test_prefill_shapes.cu

// NemoChonk's families, shard nemochonk: one section a family, its tests in its own file, each unit adding inside its
// section alone.
// ---- HC READ/WRITE (op_test_nemochonk_wr.cu) ----
void test_hc_read_write();
// ---- GDP (op_test_nemochonk_gdp.cu) ----
void test_gdp_recur();
void test_gdp_round();
void test_gdp_tree_fold();
void test_gdp_gated_norm();
void test_gdp_gated_norm_fours();
void test_gdp_prefill();
void test_gdp_chunk_extreme();
// ---- DSA (op_test_nemochonk_dsa.cu) ----
void test_attention_mqa256();
void test_dsa_index();
void test_dsa_select();
void test_dsa_attention();
void test_dsa_context();
// ---- RELU2, latent MoE, F32 (op_test_nemochonk_moe.cu) ----
void test_linear_f32_act();
void test_moe_route_logit_bias();
void test_relu2();
void test_mlp_relu2();
void test_relu2_experts();
void test_pass_gather();
void test_moe_latent();
// ---- end of NemoChonk's families ----

}  // namespace flyx::optest
