// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench loopctl [ROWS[,ROWS ...] [FLUSH_MB [REPS]]]: a round's cross-pass loop gate controllers (loop_control)
// and its float32 router (linear_f32) at Inkling-2-Mini's shape (hidden 2304, rank 64, 128 experts; every matrix in
// bf16 values, 16 bits a value), as a round's graph replays them: the launches of 24 visits one after the other,
// each visit its own weights, for rounds of 1, 2, 4, 8, 16, 24, 32 and 48 rows:
//   an attention block's three controllers and a MoE block's one, the gate's blocks taking 1, 2 and 4 outputs
//   (option loop_gate_outs) and as the options are (0); the router.
// us a visit.  FLUSH_MB (200): megabytes a kernel reads between two visits, as a round's GEMMs between two blocks'
// controllers read their weights and push these kernels' out of L2; its own time, measured apart, is taken off.
// REPS (300): the replays timed.  The kernels are programmatic dependents as the GPU's table says (FLYX_BENCH_PDL).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

constexpr int kH = 2304, kRank = 64, kExperts = 128, kMaxRows = 64, kVisits = 24;

// Reads n 16-byte words (the bytes other kernels of a round read between two visits).
__global__ void k_loopctl_flush(const uint4* p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = ldg_stream(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;  // keeps the reads (practically never stored)
}

template <class T>
T* take(std::vector<void*>& owned, size_t n) {
  T* p;
  CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  owned.push_back(p);
  return p;
}
float* rand_f(std::vector<void*>& owned, size_t n, uint32_t seed, float lo, float span) {
  float* p = take<float>(owned, n);
  k_fill_f<<<256, 256>>>(p, n, seed, lo, span);
  return p;
}
bf16* rand_b16(std::vector<void*>& owned, size_t n, uint32_t seed, float lo, float span) {
  bf16* p = take<bf16>(owned, n);
  k_fill_bf16<<<256, 256>>>(p, n, seed, lo, span);
  return p;
}

// A visit's weights: three controllers' (an attention block's q, k and v; a MoE block's takes the first) and a router.
struct Visit {
  bf16 *down[kLoopGates], *gain[kLoopGates], *forget[kLoopGates], *router;
};

struct Bench {
  std::vector<void*> owned;
  cudaStream_t st = nullptr;
  float *cur, *msg, *out, *scratch, *logits;
  std::vector<Visit> visits;
  uint4* flush = nullptr;
  uint32_t* flush_out = nullptr;
  size_t flush_words = 0, flush_at = 0;
  static constexpr size_t kFlushPool = size_t(1) << 30;

  explicit Bench(int flush_mb) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cur = rand_f(owned, size_t(kLoopGates) * kMaxRows * kH, 11, -1.f, 2.f);
    msg = rand_f(owned, size_t(kLoopGates) * kMaxRows * kH, 12, -0.5f, 1.f);
    out = take<float>(owned, size_t(kLoopGates) * kMaxRows * kH);
    scratch = take<float>(owned, size_t(kLoopGates) * kMaxRows * loop_row_floats(kRank));
    logits = take<float>(owned, size_t(kMaxRows) * kExperts);
    for (int v = 0; v < kVisits; ++v) {
      Visit q{};
      const uint32_t seed = 100u + 16u * uint32_t(v);
      for (int c = 0; c < kLoopGates; ++c) {
        q.down[c] = rand_b16(owned, size_t(kRank) * 2 * kH, seed + 3u * uint32_t(c), -0.05f, 0.1f);
        q.gain[c] = rand_b16(owned, size_t(kH) * kRank, seed + 3u * uint32_t(c) + 1u, -0.1f, 0.2f);
        q.forget[c] = rand_b16(owned, size_t(kH) * kRank, seed + 3u * uint32_t(c) + 2u, -0.1f, 0.2f);
      }
      q.router = rand_b16(owned, size_t(kExperts) * kH, seed + 9u, -0.2f, 0.4f);
      visits.push_back(q);
    }
    if (flush_mb > 0) {
      flush = take<uint4>(owned, kFlushPool / sizeof(uint4));
      flush_out = take<uint32_t>(owned, 1);
      flush_words = (size_t(flush_mb) << 20) / sizeof(uint4);
    }
    control(visits[0], 1, 1);  // once outside a graph: what the launches set up on their first call
    route(visits[0], 1);
    CK(cudaDeviceSynchronize());
  }
  ~Bench() {
    for (void* p : owned) cudaFree(p);
    cudaStreamDestroy(st);
  }
  void between() {
    if (!flush_words) return;
    const size_t pool = kFlushPool / sizeof(uint4);
    if (flush_at + flush_words > pool) flush_at = 0;
    k_loopctl_flush<<<376, 256, 0, st>>>(flush + flush_at, flush_words, flush_out);
    flush_at += flush_words;
  }
  // n controllers of the visit over `rows` rows, each on its own rows of cur and msg.
  void control(const Visit& v, int n, int rows) {
    LoopGate g[kLoopGates];
    for (int c = 0; c < n; ++c) {
      const size_t at = size_t(c) * kMaxRows * kH;
      g[c] = LoopGate{cur + at, msg + at, {nullptr, v.down[c]}, {nullptr, v.gain[c]}, {nullptr, v.forget[c]}, out + at};
    }
    loop_control(g, n, rows, kH, kRank, scratch, BL(st));
  }
  void route(const Visit& v, int rows) {
    linear_f32(cur, kH, {nullptr, v.router}, kExperts, kH, logits, kExperts, rows, false, BL(st));
  }
  // us a replay of the graph `body` captures: three replays first, then the mean of `reps` in a row.
  template <class F>
  double graph_us(F&& body, int reps) {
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
};

}  // namespace

void bench_loopctl(int argc, char** argv) {
  header();
  std::vector<int> row_counts;
  if (argc > 2) {
    std::stringstream in(argv[2]);
    for (std::string part; std::getline(in, part, ',');) row_counts.push_back(std::atoi(part.c_str()));
  } else {
    row_counts = {1, 2, 4, 8, 16, 24, 32, 48};
  }
  const int flush_mb = argc > 3 ? std::atoi(argv[3]) : 200;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 300;
  for (int rows : row_counts)
    if (rows < 1 || rows > kMaxRows) {
      std::printf("usage: cuda_bench loopctl [ROWS[,ROWS ...] [FLUSH_MB [REPS]]]  (ROWS 1..%d)\n", kMaxRows);
      std::exit(2);
    }
  Bench b(flush_mb);
  const int given = g_bench_opts.loop_gate_outs;
  std::printf("a round's loop gate controllers and router, hidden %d, rank %d, %d experts, %d visits a graph; %d MB read "
              "between two visits; pdl %d; us a visit (the mean of %d replays)\n", kH, kRank, kExperts, kVisits,
              flush_mb, int(g_bench_opts.pdl), reps);
  std::printf("%5s | %-39s | %-39s | %7s\n%5s | %9s %9s %9s %9s | %9s %9s %9s %9s |\n", "rows",
              "three controllers, a gate block's outputs", "one controller, a gate block's outputs", "router", "",
              "1", "2", "4", "option 0", "1", "2", "4", "option 0");
  for (int rows : row_counts) {
    auto visits_us = [&](auto&& launch) {
      return b.graph_us([&] {
        for (int v = 0; v < kVisits; ++v) {
          b.between();
          launch(b.visits[size_t(v)]);
        }
      }, reps);
    };
    const double base = visits_us([](const Visit&) {});
    auto per_visit = [&](double us) { return (us - base) / kVisits; };
    std::printf("%5d |", rows);
    for (int n : {kLoopGates, 1}) {
      for (int outs : {1, 2, 4, 0}) {
        g_bench_opts.loop_gate_outs = outs;
        std::printf(" %9.2f", per_visit(visits_us([&](const Visit& v) { b.control(v, n, rows); })));
        std::fflush(stdout);
      }
      std::printf(" |");
    }
    g_bench_opts.loop_gate_outs = given;
    std::printf(" %7.2f\n", per_visit(visits_us([&](const Visit& v) { b.route(v, rows); })));
    std::fflush(stdout);
  }
}

}  // namespace flyx::bench
