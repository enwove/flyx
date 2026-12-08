// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench sublayer [ROWS[,ROWS ...] [FLUSH_MB [REPS]]]: a round's fused sublayer boundary (shortconv_res_mix_norm)
// at Inkling-2-Mini's shape (hidden 2304, a convolution of 4 taps over 6656 channels of state, a bank of 5 blocks), as
// a round's graph replays it: the launches of 46 visits one after the other, each visit its own ShortConv window and
// replay rows, convolution weights, queries and norm weights, for rounds of 1, 2, 4, 8 and 16 rows:
//   each norm mode a round takes (none with one query and with three, the MoE's norm with its 8-bit rows, the
//   attention's 8-bit rows, and those with their bf16 parts beside two more queries' mixes), us a visit of
//     one sequence's launch,
//     the launch for the rows of several sequences (shortconv_res_mix_norm_seqs: every row a sequence of its own, with
//     its own window and replay rows), and
//     a launch a sequence for those;
//   and the attention's boundary with the projections that read its 8-bit rows (gemm_blocks_round_group on Q8_0
//   weights: q|gate|rel 6528, sink 24, k 1024 and v 1024 columns): the projections alone, and the pair.
// FLUSH_MB (12): megabytes a kernel reads between two visits, as a round's GEMMs between two boundaries read their
// weights and push a visit's state out of L2; its own time, measured apart, is taken off.  The queries and norm
// weights of a visit are asked into L2 beside that read (l2_warm, as a round asks for them); FLYX_BENCH_WARM (0) asks
// for more of what the visit reads: 1 the convolution's weights, 2 its sequences' windows (their sum: both).
// REPS (300): the replays timed.  Option sc_cluster: FLYX_BENCH_SC_CLUSTER (8).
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

constexpr int kH = 2304, kConv = 4, kHist = kConv - 1, kKvDim = 1024, kChannels = 2 * kKvDim + 2 * kH;
constexpr int kBank = 5, kQueries = 3, kMaxRows = 16, kVisits = 46;
constexpr size_t kWinStride = size_t(kHist) * kChannels, kReplayStride = size_t(kMaxRows) * kChannels;

// Reads n 16-byte words (the bytes other kernels of a round read between two boundaries).
__global__ void k_sublayer_flush(const uint4* p, size_t n, uint32_t* out) {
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

struct Mode {
  const char* name;
  SublayerNorm norm;
  int queries;
};
constexpr Mode kAttnRows{"the attention's 8-bit rows", SublayerNorm::AttnQ8, 1};  // what the projections read
constexpr Mode kModes[] = {{"no norm, 1 query", SublayerNorm::None, 1},
                           {"no norm, 3 queries", SublayerNorm::None, 3},
                           {"the MoE's norm and 8-bit rows", SublayerNorm::MoeQ8, 1},
                           kAttnRows,
                           {"its 8-bit rows and bf16 parts, 3 q", SublayerNorm::AttnQ8Split, 3}};

// A visit's weights and its sequences' states: the first sequence's window and replay hold a round's 16 rows (one
// sequence's launch), every sequence's a row (the launch of several).
struct Visit {
  float *conv_w, *queries, *norm_w;
  float *win[kMaxRows], *replay[kMaxRows];
  RelSeq* table;  // [kMaxRows]: entry r the sequence of row r, each a round of one row that writes its next window
  std::vector<RelSeq> host;
};

struct Bench {
  std::vector<void*> owned;
  cudaStream_t st = nullptr, side = nullptr;  // side: the L2 requests beside the round's stream, as a round forks them
  cudaEvent_t fork = nullptr, join = nullptr;
  DevParams* P[kMaxRows];
  float *post_raw, *x[2], *bank, *mix, *norm_y, *proj;
  MoeScratch msc{};
  std::vector<Visit> visits;
  std::vector<std::vector<BlockMat>> weights;  // [set][run]
  uint4* flush = nullptr;
  uint32_t* flush_out = nullptr;
  size_t flush_words = 0, flush_at = 0, set = 0;
  int warm = 0;  // FLYX_BENCH_WARM
  static constexpr size_t kFlushPool = size_t(1) << 30;
  static constexpr int kRuns = 4;
  static constexpr int kWidths[kRuns] = {6528, 24, 1024, 1024};

  Bench(int flush_mb) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    for (int i = 0; i < kMaxRows; ++i) P[i] = take<DevParams>(owned, 1);
    post_raw = rand_f(owned, size_t(kMaxRows) * kH, 11, -1.f, 2.f);
    x[0] = rand_f(owned, size_t(kMaxRows) * kH, 12, -1.f, 2.f);
    x[1] = rand_f(owned, size_t(kMaxRows) * kH, 13, -1.f, 2.f);
    bank = rand_f(owned, size_t(kBank + 1) * kMaxRows * kH, 14, -1.f, 2.f);
    mix = take<float>(owned, size_t(kQueries) * kMaxRows * kH);
    norm_y = take<float>(owned, size_t(kMaxRows) * kH);
    msc.q8_a = take<int8_t>(owned, size_t(kMaxRows) * kH);
    msc.q8_d = take<float>(owned, size_t(kMaxRows) * kH / 32);
    msc.q8_s = take<float>(owned, size_t(kMaxRows) * kH / 16);
    int columns = 0;
    for (int n : kWidths) columns += n;
    proj = take<float>(owned, size_t(kMaxRows) * columns);
    for (int v = 0; v < kVisits; ++v) {
      Visit q{};
      const uint32_t seed = 100u + 16u * uint32_t(v);
      q.conv_w = rand_f(owned, size_t(kH) * kConv, seed, -0.3f, 0.6f);
      q.queries = rand_f(owned, size_t(kQueries) * kH, seed + 1, -0.5f, 1.f);
      q.norm_w = rand_f(owned, kH, seed + 2, 0.5f, 1.f);
      q.host.resize(kMaxRows);
      for (int i = 0; i < kMaxRows; ++i) {
        q.win[i] = rand_f(owned, FLYX_ROUND_SLOTS * kWinStride, seed + 3 + uint32_t(i), -0.5f, 1.f);
        q.replay[i] = take<float>(owned, kGdnReplaySlots * (i ? size_t(kChannels) : kReplayStride));
        RelSeq& e = q.host[size_t(i)];
        e.P = P[i];
        e.win = q.win[i];
        e.replay = q.replay[i];
        e.first = i;
        e.rows = 1;
        e.next_sel = kSlotNext;
        e.skip = kSkipIfStopped;
      }
      q.table = take<RelSeq>(owned, kMaxRows);
      CK(cudaMemcpy(q.table, q.host.data(), kMaxRows * sizeof(RelSeq), cudaMemcpyHostToDevice));
      visits.push_back(q);
    }
    // The projections' weights, more sets than L2 holds.
    const BlockLayout l = blocks_layout(FLYX_DT_GGML_Q8_0);
    const size_t bytes = size_t(columns) * kH / l.values * (l.stride + 2 * l.scales);
    for (size_t c = 0; c < (512ull << 20) / bytes + 1; ++c) {
      std::vector<BlockMat> w;
      for (int i = 0; i < kRuns; ++i) {
        const size_t blocks = size_t(kWidths[i]) * kH / l.values;
        uint8_t* data = take<uint8_t>(owned, blocks * l.stride);
        uint16_t* scales = take<uint16_t>(owned, blocks * l.scales);
        k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + uint32_t(c) + 977u * uint32_t(i), 0, 0);
        k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + uint32_t(c) + 977u * uint32_t(i));
        w.push_back({data, scales, FLYX_DT_GGML_Q8_0, kWidths[i], true});
      }
      weights.push_back(w);
    }
    if (flush_mb > 0) {
      flush = take<uint4>(owned, kFlushPool / sizeof(uint4));
      flush_out = take<uint32_t>(owned, 1);
      flush_words = (size_t(flush_mb) << 20) / sizeof(uint4);
    }
    if (const char* e = std::getenv("FLYX_BENCH_WARM")) warm = std::atoi(e);
    // Once outside a graph: what the launches set up on their first call (a capture allocates nothing).
    one(visits[0], kAttnRows, 1, 0);
    project(1);
    CK(cudaDeviceSynchronize());
  }
  ~Bench() {
    for (void* p : owned) cudaFree(p);
    cudaEventDestroy(fork);
    cudaEventDestroy(join);
    cudaStreamDestroy(st);
    cudaStreamDestroy(side);
  }

  // The bytes between two visits, and beside them the next visit's small weights into L2 (and what FLYX_BENCH_WARM
  // names: the windows of the `rows` sequences a launch of several reads, the first's being the one sequence's).
  void between(const Visit& v, int rows) {
    L2Ranges r, windows[2];
    r.add(v.queries, size_t(kQueries) * kH * 4);
    r.add(v.norm_w, size_t(kH) * 4);
    if (warm & 1) r.add(v.conv_w, size_t(kH) * kConv * 4);
    if (warm & 2)
      for (int i = 0; i < rows; ++i) windows[i / 8].add(v.win[i], FLYX_ROUND_SLOTS * kWinStride * 4);
    CK(cudaEventRecord(fork, st));
    CK(cudaStreamWaitEvent(side, fork, 0));
    l2_warm(r, side);
    for (const L2Ranges& w : windows)
      if (w.count) l2_warm(w, side);
    if (!flush_words) return;
    const size_t pool = kFlushPool / sizeof(uint4);
    if (flush_at + flush_words > pool) flush_at = 0;
    k_sublayer_flush<<<376, 256, 0, st>>>(flush + flush_at, flush_words, flush_out);
    flush_at += flush_words;
  }
  SublayerPostConv post_conv(const Visit& v, int seq, bool direct) const {
    return SublayerPostConv{post_raw, v.conv_w, v.win[seq], kWinStride, kSlotCur, direct ? int(kSlotNext) : -1,
                            direct ? int(kSkipIfStopped) : int(kSkipNever), v.replay[seq],
                            seq ? size_t(kChannels) : kReplayStride, kSlotCur, 2 * kKvDim, kChannels, kConv, false};
  }
  // One sequence's launch of `rows` rows (the visit's first sequence), residual from x[from] to the other buffer.
  void one(const Visit& v, const Mode& m, int rows, int from) {
    const bool normed = m.norm != SublayerNorm::None;
    shortconv_res_mix_norm(post_conv(v, 0, rows == 1), x[from], x[from ^ 1], bank, kBank, v.queries, m.queries,
                           normed && m.queries == 1 ? nullptr : mix, m.norm, v.norm_w, 0.f, 1e-6f, norm_y, kH,
                           m.norm == SublayerNorm::MoeQ8 ? &msc : nullptr, false, P[0], rows, kH, BL(st));
  }
  // The launch for `rows` sequences of a row each.
  void several(const Visit& v, const Mode& m, int rows, int from) {
    const bool normed = m.norm != SublayerNorm::None;
    SublayerPostConv sc = post_conv(v, 0, true);
    sc.replay_stride = size_t(kChannels);  // a row of replay a sequence (the first's holds 16: its first row)
    shortconv_res_mix_norm_seqs(v.host.data(), v.table, rows, sc, x[from], x[from ^ 1], bank, kBank, v.queries,
                                m.queries, normed && m.queries == 1 ? nullptr : mix, m.norm, v.norm_w, 0.f, 1e-6f,
                                norm_y, kH, m.norm == SublayerNorm::MoeQ8 ? &msc : nullptr, false, kH, BL(st));
  }
  // A launch a sequence for them: each on its row of the row buffers (its own bank and mix rows: a row apart).
  void each(const Visit& v, const Mode& m, int rows, int from) {
    const bool normed = m.norm != SublayerNorm::None;
    for (int i = 0; i < rows; ++i) {
      SublayerPostConv sc = post_conv(v, i, true);
      sc.post_raw = post_raw + size_t(i) * kH;
      sc.replay_stride = size_t(kChannels);
      shortconv_res_mix_norm(sc, x[from] + size_t(i) * kH, x[from ^ 1] + size_t(i) * kH, bank, kBank, v.queries,
                             m.queries, normed && m.queries == 1 ? nullptr : mix, m.norm, v.norm_w, 0.f, 1e-6f,
                             norm_y + size_t(i) * kH, kH, m.norm == SublayerNorm::MoeQ8 ? &msc : nullptr, false,
                             P[i], 1, kH, BL(st));
    }
  }
  // The projections on the 8-bit rows the attention's boundary left in the scratch.
  void project(int rows) {
    const std::vector<BlockMat>& w = weights[set++ % weights.size()];
    RoundGroupRun runs[kRuns];
    int at = 0;
    for (int i = 0; i < kRuns; ++i) {
      runs[i] = RoundGroupRun{w[size_t(i)], 0, proj + size_t(at) * kMaxRows, kWidths[i]};
      at += kWidths[i];
    }
    gemm_blocks_round_group(runs, kRuns, 1, kH, rows, BL(st));
  }

  // us a replay of the graph `body` captures (the side stream joined at its end): three replays first, then the mean
  // of `reps` in a row.
  template <class F>
  double graph_us(F&& body, int reps) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    CK(cudaEventRecord(join, side));
    CK(cudaStreamWaitEvent(st, join, 0));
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

void bench_sublayer(int argc, char** argv) {
  header();
  std::vector<int> row_counts;
  if (argc > 2) {
    std::stringstream in(argv[2]);
    for (std::string part; std::getline(in, part, ',');) row_counts.push_back(std::atoi(part.c_str()));
  } else {
    row_counts = {1, 2, 4, 8, 16};
  }
  const int flush_mb = argc > 3 ? std::atoi(argv[3]) : 12;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 300;
  for (int rows : row_counts)
    if (rows < 1 || rows > kMaxRows) {
      std::printf("usage: cuda_bench sublayer [ROWS[,ROWS ...] [FLUSH_MB [REPS]]]  (ROWS 1..16)\n");
      std::exit(2);
    }
  if (const char* e = std::getenv("FLYX_BENCH_SC_CLUSTER")) g_bench_opts.sc_cluster = std::atoi(e);
  prepare_sublayer_clusters(g_bench_opts.sc_cluster);
  Bench b(flush_mb);
  std::printf("a round's fused sublayer boundary, hidden %d, %d bank blocks, %d visits a graph; %d MB read between two "
              "visits (FLYX_BENCH_WARM %d); sc_cluster %d, pdl %d; us a visit (the mean of %d replays)\n", kH, kBank,
              kVisits, flush_mb, b.warm, g_bench_opts.sc_cluster, int(g_bench_opts.pdl), reps);
  for (int rows : row_counts) {
    // every graph through the visits in order, the residual from one buffer to the other and back
    auto visits_us = [&](auto&& launch) {
      return b.graph_us([&] {
        for (int v = 0; v < kVisits; ++v) {
          b.between(b.visits[size_t(v)], rows);
          launch(b.visits[size_t(v)], v & 1);
        }
      }, reps);
    };
    const double base = visits_us([](const Visit&, int) {});
    auto per_visit = [&](double us) { return (us - base) / kVisits; };
    std::printf("\n%d rows (the bytes between two visits alone: %.2f us)\n%-34s %10s %12s %12s\n", rows, base / kVisits,
                "", "a sequence", "one launch,", "a launch a");
    std::printf("%-34s %10s %12s %12s\n", "", "of them", "a row each", "row");
    std::fflush(stdout);
    for (const Mode& m : kModes) {
      const double one = per_visit(visits_us([&](const Visit& v, int from) { b.one(v, m, rows, from); }));
      const double several = per_visit(visits_us([&](const Visit& v, int from) { b.several(v, m, rows, from); }));
      const double each = per_visit(visits_us([&](const Visit& v, int from) { b.each(v, m, rows, from); }));
      std::printf("%-34s %10.2f %12.2f %12.2f\n", m.name, one, several, each);
      std::fflush(stdout);
    }
    // the attention's boundary and the projections that read its rows
    const Mode& attn = kAttnRows;
    b.one(b.visits[0], attn, rows, 0);  // the rows the projections alone read
    const double proj = per_visit(visits_us([&](const Visit&, int) { b.project(rows); }));
    const double pair = per_visit(visits_us([&](const Visit& v, int from) {
      b.one(v, attn, rows, from);
      b.project(rows);
    }));
    const double pair_seqs = per_visit(visits_us([&](const Visit& v, int from) {
      b.several(v, attn, rows, from);
      b.project(rows);
    }));
    std::printf("%-34s %10.2f\n%-34s %10.2f %12.2f\n", "the projections on those rows", proj,
                "the boundary and the projections", pair, pair_seqs);
    std::fflush(stdout);
  }
}

}  // namespace flyx::bench
