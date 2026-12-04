// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench loopctl [ROWS[,ROWS ...] [FLUSH_MB [REPS [f32]]]]: a round's cross-pass loop gate controllers
// (loop_control) and its float32 router (router_f32) at Inkling-2-Mini's shape (hidden 2304, rank 64, 128 experts;
// every matrix in bf16 values, 16 bits a value, or with f32 in float32), as a round's graph replays them: the
// launches of 24 visits one after the other, each visit its own weights, for rounds of 1, 2, 4, 8, 16, 24, 32 and 48
// rows:
//   an attention block's three controllers and a MoE block's one, the gate's blocks taking 1, 2 and 4 outputs
//   (option loop_gate_outs) and as the options and this GPU's table have it (the count in brackets); the router.
// us a visit.  FLUSH_MB (200): megabytes a kernel reads between two visits, as a round's GEMMs between two blocks'
// controllers read their weights and push these kernels' out of L2; then a kernel that writes the visit's rows, as the
// mix, the sublayer boundary or the norm before a round's controllers and router does: it lets a programmatic
// dependent start as it starts.  Every graph of a row count reads the same bytes, and the time of the two kernels,
// measured apart before and after the row's columns, is taken off (the last column: how far the two are apart, us a
// visit).  REPS (300): the replays timed.  The kernels are programmatic dependents as the GPU's table says
// (FLYX_BENCH_PDL).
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

// Writes the first n values of each controller's rows again (the kernel before a round's controllers or router: its
// dependents may start while it runs).  A plane of blocks a controller, their rows `stride` values apart.
__global__ void k_loopctl_rows(float* rows, size_t stride, size_t n) {
  pdl_trigger();
  float* mine = rows + blockIdx.y * stride;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    mine[i] = static_cast<volatile float*>(mine)[i];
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
  RoundWeight down[kLoopGates], gain[kLoopGates], forget[kLoopGates], router;
};

struct Bench {
  std::vector<void*> owned;
  cudaStream_t st = nullptr;
  float *cur, *msg, *out, *scratch, *logits;
  std::vector<Visit> visits;
  uint4* flush = nullptr;
  uint32_t* flush_out = nullptr;
  size_t flush_words = 0, flush_at = 0;
  unsigned flush_blocks = 0;
  static constexpr size_t kFlushPool = size_t(1) << 30;

  // f32: the matrices in float32, else in bf16 values, 16 bits a value.
  Bench(int flush_mb, bool f32) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    flush_blocks = 2 * unsigned(prop.multiProcessorCount);
    auto weight = [&](size_t n, uint32_t seed, float lo, float span) {
      return f32 ? RoundWeight{rand_f(owned, n, seed, lo, span), nullptr}
                 : RoundWeight{nullptr, rand_b16(owned, n, seed, lo, span)};
    };
    cur = rand_f(owned, size_t(kLoopGates) * kMaxRows * kH, 11, -1.f, 2.f);
    msg = rand_f(owned, size_t(kLoopGates) * kMaxRows * kH, 12, -0.5f, 1.f);
    out = take<float>(owned, size_t(kLoopGates) * kMaxRows * kH);
    scratch = take<float>(owned, size_t(kLoopGates) * kMaxRows * loop_row_floats(kRank));
    logits = take<float>(owned, size_t(kMaxRows) * kExperts);
    for (int v = 0; v < kVisits; ++v) {
      Visit q{};
      const uint32_t seed = 100u + 16u * uint32_t(v);
      for (int c = 0; c < kLoopGates; ++c) {
        q.down[c] = weight(size_t(kRank) * 2 * kH, seed + 3u * uint32_t(c), -0.05f, 0.1f);
        q.gain[c] = weight(size_t(kH) * kRank, seed + 3u * uint32_t(c) + 1u, -0.1f, 0.2f);
        q.forget[c] = weight(size_t(kH) * kRank, seed + 3u * uint32_t(c) + 2u, -0.1f, 0.2f);
      }
      q.router = weight(size_t(kExperts) * kH, seed + 9u, -0.2f, 0.4f);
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
  // Between two visits: the bytes other kernels read, then the kernel that writes the rows of n controllers.
  void between(int n, int rows) {
    if (flush_words) {
      const size_t pool = kFlushPool / sizeof(uint4);
      if (flush_at + flush_words > pool) flush_at = 0;
      k_loopctl_flush<<<flush_blocks, 256, 0, st>>>(flush + flush_at, flush_words, flush_out);
      flush_at += flush_words;
    }
    k_loopctl_rows<<<dim3(16, n), 256, 0, st>>>(cur, size_t(kMaxRows) * kH, size_t(rows) * kH);
  }
  // n controllers of the visit over `rows` rows, each on its own rows of cur and msg.
  void control(const Visit& v, int n, int rows) {
    LoopGate g[kLoopGates];
    for (int c = 0; c < n; ++c) {
      const size_t at = size_t(c) * kMaxRows * kH;
      g[c] = LoopGate{cur + at, msg + at, v.down[c], v.gain[c], v.forget[c], out + at};
    }
    loop_control(g, n, rows, kH, kRank, scratch, BL(st));
  }
  void route(const Visit& v, int rows) {
    // (the router as a round launches it: its kExperts = 128 outputs are linear_f32's, gemm_router's are more)
    linear_f32(cur, kH, v.router, kExperts, kH, logits, kExperts, rows, false, st);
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
  const bool f32 = argc > 5 && std::string(argv[5]) == "f32";
  bool usage = argc > 6 || (argc > 5 && !f32);
  for (int rows : row_counts) usage = usage || rows < 1 || rows > kMaxRows;
  if (usage) {
    std::printf("usage: cuda_bench loopctl [ROWS[,ROWS ...] [FLUSH_MB [REPS [f32]]]]  (ROWS 1..%d)\n", kMaxRows);
    std::exit(2);
  }
  Bench b(flush_mb, f32);
  const int given = g_bench_opts.loop_gate_outs;
  std::printf("a round's loop gate controllers and router, hidden %d, rank %d, %d experts, the matrices in %s, %d "
              "visits a graph; %d MB read between two visits; pdl %d; us a visit (the mean of %d replays)\n", kH, kRank,
              kExperts, f32 ? "float32" : "bf16 values (16 bits a value)", kVisits, flush_mb, int(g_bench_opts.pdl),
              reps);
  std::printf("%5s | %-43s | %-43s | %7s | %s\n%5s | %9s %9s %9s %13s | %9s %9s %9s %13s | %7s |\n", "rows",
              "three controllers, a gate block's outputs", "one controller, a gate block's outputs", "router",
              "between two visits, after - before", "", "1", "2", "4", "the options'", "1", "2", "4", "the options'",
              "");
  for (int rows : row_counts) {
    // us a replay of a graph of the visits: what is between two of them for n controllers, then `launch`
    auto visits_us = [&](int n, auto&& launch) {
      b.flush_at = 0;  // every graph of the row: the same bytes between its visits
      return b.graph_us([&] {
        for (int v = 0; v < kVisits; ++v) {
          b.between(n, rows);
          launch(b.visits[size_t(v)]);
        }
      }, reps);
    };
    auto nothing = [](const Visit&) {};
    const int counts[] = {kLoopGates, 1};
    double before[2], after[2];
    for (int i = 0; i < 2; ++i) before[i] = visits_us(counts[i], nothing);
    std::vector<double> us;
    for (int n : counts)
      for (int outs : {1, 2, 4, 0}) {
        g_bench_opts.loop_gate_outs = outs;
        us.push_back(visits_us(n, [&](const Visit& v) { b.control(v, n, rows); }));
      }
    g_bench_opts.loop_gate_outs = given;
    us.push_back(visits_us(1, [&](const Visit& v) { b.route(v, rows); }));
    for (int i = 0; i < 2; ++i) after[i] = visits_us(counts[i], nothing);
    auto per_visit = [&](double t, int i) { return (t - 0.5 * (before[i] + after[i])) / kVisits; };
    std::printf("%5d |", rows);
    size_t at = 0;
    for (int i = 0; i < 2; ++i) {
      for (int k = 0; k < 3; ++k) std::printf(" %9.2f", per_visit(us[at++], i));
      // (the outputs the options' launch takes: the rule's, float32 weights two at most, or the count the option names)
      const int rule = loop_gate_outs(BL(b.st), rows, counts[i]);
      std::printf(" %9.2f (%d) |", per_visit(us[at++], i), given > 0 || !f32 ? rule : std::min(rule, 2));
    }
    std::printf(" %7.2f | %+.2f %+.2f\n", per_visit(us[at], 1), (after[0] - before[0]) / kVisits,
                (after[1] - before[1]) / kVisits);
    std::fflush(stdout);
  }
}

}  // namespace flyx::bench
