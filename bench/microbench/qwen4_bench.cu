// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B NVFP4's hotspots, the dense ones and a round's routed experts, each at its shape and called as the
// backend's regions call it (regions/), over a sweep of row counts:
//
//   cuda_bench qwen4 [--ops a,b,...] [--rows r,r,...] [--reps N] [--routes FILE] [--list]
//
// --ops takes groups (q8_prefill, hc_decode, hc_prefill, router, experts) or the ops in them (--list); every op when
// left out.
//   q8_prefill  the seven Q8_0 dense projections of a prompt pass (inputs staged once in 8 bits, blocks_stage(..., true))
//               on each kernel that can run them: blocks_q8 (k_gemm_blocks_q8 in the table's configuration, q8_tma
//               off: the reference bits), q8_pass (gemm_q8_0_pass, called directly wherever K % 64 == 0, also under
//               the 1,024 columns gemm_q8_0_pass_takes asks for), q8_tma (gemm_q8_0_tma, called directly),
//               dispatch (gemm_blocks_staged with the engine's options: what a pass takes on this GPU),
//               q8_tma64 / q8_tma128 (gemm_q8_0_tma on that tile whatever its wave estimate picks), and the per-row
//               INT8 GEMM (other bits by design; dispatch's too on the layers option i8_row gives it): i8_row (the
//               staged rows and the weights repacked a pass, gemm_i8_row_tma), i8_row_q8w (the staged rows repacked,
//               the weights' codes converted in the GEMM's registers, gemm_i8_row_tma_q8w), i8_row_f32 (the float32
//               rows quantized a row, the weights repacked), and each GEMM alone on operands repacked once
//               (i8_row_gemm, i8_row_q8w_gemm; i8_row_q8w64 / i8_row_q8w128 on that tile).  hc_down_inj also times
//               gemm_i8_row_tma_hc_down on each way (hc_down_fused: W repacked and the fused tile; hc_down_q8w: the
//               q8w GEMM and the split; act in per-row INT8, y not its output: bits n/a).  Rows > 16.
//   hc_decode   a Hyper-Connection block of a round (4 streams of 2048, rank 256, Q8_0 weights): hc_scatter_rmsnorm
//               (scatter, staged in 8 bits), hc_moe_scatter_rmsnorm (the same after a MoE: its 8 experts' rows
//               weighted and the gated shared expert's added on the way), hc_down_silu_q8 (the stacked 260 x 8192
//               down | inject), hc_up_mix_q8 (8192 x 256, the next input staged in 8 bits) and the three back to back.
//               Rows 1..16.
//   hc_prefill  a Hyper-Connection block of a prompt pass (the same shapes), unfused (the layer's path off sm_120a:
//               hc_scatter_rmsnorm into hc_norm, gemm_q8_0_tma into the [rows][8192] gains, hc_rows) against fused
//               (gemm_q8_0_tma_hc_mix reading hc_norm, or recomputing it from wide and inv_rms): hc_up_mix the up
//               projection and mix alone (the act staged once), hc_block also the norm and its staging in 8 bits for
//               the down projection (unfused: hc_norm then blocks_stage of it; fused: staged by the norm, no hc_norm),
//               the down GEMM itself left out (the same in both).  hc_up_mix also on bf16 streams (hc_wide16) with
//               act in per-row INT8, gemm_i8_row_tma_hc_mix_wide16 on each way: i8_row_w (W repacked, the tile on its
//               per-row form), i8_row_q8w (W's codes converted in the tile's registers).  Rows > 16; bits against
//               unfused, i8_row_q8w's against i8_row_w's (other bits by design).
//   router      the 256-expert router over 2048 (bf16 weights, softmax, top 8, weights normalized): route_round
//               (linear_f32 + moe_route, rows <= 16: a round's), route_pass (linear_f32_pass + moe_route),
//               route_gemm (the bf16 GEMM + moe_route, rows > 16: a pass's, moe_route_pass takes 128 experts at most),
//               route_group (router_f32 + moe_route_counted: a round's, with its histogram and tasks) and route_counted
//               (moe_route_counted alone).  Rows <= 16 for the last two.
//   experts     a round's routed experts (256 of 2048 x 512, 8 a token, on NVFP4 planes in 8 bits): gate_up, down and
//               chain (the routing, then the two) over 64 calls at most, a sample one graph of them all, its time a
//               call's (model_ms: 40 layers'); gate_up's lanes with one unit in flight and with two (units1, units2).
//               Rows 2..16.
//
// CSV on stdout: group,op,path,rows,us_median,us_mean,us_min,us_max,calls_a_sample,samples,tflops,gbps,model_ms,
// speedup_vs_pass,fnv1a,bits.  A sample is enough calls back to back to last 0.3 ms (one at least), three calls first,
// timed by events; --reps samples (10).  Weights (and the HC blocks' activations) come from copies in turn, 128 MiB of
// them at least, so a call reads them from DRAM as a layer visit does.  gbps: the bytes a call must move at least
// (weights, its rows in and out) over its median; model_ms: the median times the op's calls a token or pass in the
// model (q8_prefill: its layers; hc_decode: 80 blocks, hc_moe_scatter_rmsnorm 40 MoE layers; router: 40 layers).
// fnv1a: FNV-1a of the outputs of one call on the first copy; bits: against the op's reference path at those rows
// (q8_prefill: blocks_q8, which every other path must match bit for bit, but for dispatch where it takes the per-row
// INT8 kernel, gemm_i8_row_tma, whose weights are requantized; router: route_round at <= 16 rows, route_pass beyond,
// which give other bits by design, numerics.md K, so there `differs` says only that their experts or weights differ
// somewhere).  speedup_vs_pass: q8_pass's median over this path's (hc_prefill: unfused's).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "bench/microbench/bench.cuh"
#include "tests/backends/cuda/moe_calls.h"

using namespace flyx::cuda;
using namespace flyx::bench;

namespace {

constexpr int H = 2048;                // hidden
constexpr int kStreams = 4;            // Hyper-Connection streams
constexpr int kWide = kStreams * H;    // 8192: a HC block's input
constexpr int kRank = 256;             // HC rank
constexpr int kExperts = 256, kTopK = 8;
constexpr int kHcBlocks = 80, kMoeLayers = 40;
constexpr float kEps = 1e-6f;
constexpr size_t kFlushBytes = 128ull << 20;  // copies read in turn: well past any L2 (48 MiB on the 5070 Ti)

// A Q8_0 matrix [N][K] of random codes and scales, read with 8-bit inputs.
BlockMat q8_matrix(Buffers& mem, int N, int K, uint32_t seed) {
  BlockMat m = block_matrix(mem, FLYX_DT_GGML_Q8_0, N, K, seed);
  m.q8 = true;
  return m;
}

// Copies of `bytes` each, enough of them to leave L2 (2 at least, 64 at most).
int copies_for(size_t bytes) {
  return int(std::clamp<size_t>((kFlushBytes + bytes - 1) / std::max<size_t>(bytes, 1) + 1, 2, 64));
}

struct Sample {
  double med = 0, mean = 0, lo = 0, hi = 0;
  int calls = 0, n = 0;
};

Sample time_op(const std::function<void()>& f, cudaStream_t st, int reps, bool in_graph = false) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  auto timed_stream = [&](int calls) {
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < calls; ++i) f();
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return double(ms) * 1e3 / calls;
  };
  for (int i = 0; i < 3; ++i) f();
  CK(cudaStreamSynchronize(st));
  const double once = timed_stream(1);
  const int calls = int(std::clamp(std::ceil(300.0 / std::max(once, 1.0)), 1.0, 128.0));
  std::vector<double> v;
  if (in_graph) {
    const Graph graph(st, [&] { for (int i = 0; i < calls; ++i) f(); });
    for (int i = 0; i < 2; ++i) graph.launch();
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < reps; ++i) {
      CK(cudaEventRecord(a, st));
      graph.launch();
      CK(cudaEventRecord(b, st));
      CK(cudaEventSynchronize(b));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, b));
      v.push_back(double(ms) * 1e3 / calls);
    }
  } else {
    for (int i = 0; i < reps; ++i) v.push_back(timed_stream(calls));
  }
  std::sort(v.begin(), v.end());
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  Sample s;
  s.med = v[v.size() / 2];
  s.lo = v.front();
  s.hi = v.back();
  for (double x : v) s.mean += x;
  s.mean /= double(v.size());
  s.calls = calls;
  s.n = reps;
  return s;
}

// Clocks up before an op's first row count: the op itself, 200 ms.
void warm_clocks(const std::function<void()>& f, cudaStream_t st) {
  for (const auto t0 = std::chrono::steady_clock::now();
       std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200);) {
    for (int i = 0; i < 4; ++i) f();
    CK(cudaStreamSynchronize(st));
  }
}

struct Args {
  std::vector<std::string> ops;
  std::vector<int> rows;
  int reps = 10;
  std::string routes;  // experts: the calls' experts (--routes)
  bool wants(const std::string& group, const std::string& op) const {
    return ops.empty() || std::find(ops.begin(), ops.end(), group) != ops.end() ||
           std::find(ops.begin(), ops.end(), op) != ops.end();
  }
  bool wants_group(const std::string& group, const std::vector<std::string>& members) const {
    for (const std::string& m : members)
      if (wants(group, m)) return true;
    return false;
  }
};

// One CSV row.  Blank columns: "" (tflops/gbps/model_ms/speedup < 0, fnv 0).
struct Row {
  const char* group;
  std::string op, path;
  int rows;
  Sample s;
  double tflops = -1, gbps = -1, model_ms = -1, speedup = -1;
  uint64_t fnv = 0;
  std::string bits;
};
void print_header() {
  std::printf("group,op,path,rows,us_median,us_mean,us_min,us_max,calls_a_sample,samples,tflops,gbps,model_ms,"
              "speedup_vs_pass,fnv1a,bits\n");
}
void print(const Row& r) {
  auto num = [](double v, const char* fmt) {
    if (v < 0) return std::string();
    char b[48];
    std::snprintf(b, sizeof(b), fmt, v);
    return std::string(b);
  };
  char fnv[24] = "";
  if (r.fnv) std::snprintf(fnv, sizeof(fnv), "%016llx", static_cast<unsigned long long>(r.fnv));
  std::printf("%s,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%s,%s,%s,%s,%s,%s\n", r.group, r.op.c_str(), r.path.c_str(),
              r.rows, r.s.med, r.s.mean, r.s.lo, r.s.hi, r.s.calls, r.s.n, num(r.tflops, "%.2f").c_str(),
              num(r.gbps, "%.1f").c_str(), num(r.model_ms, "%.4f").c_str(), num(r.speedup, "%.3f").c_str(), fnv,
              r.bits.c_str());
  std::fflush(stdout);
}

// Scratch and options of one op's launches.
struct Bench {
  Buffers mem;
  KernelOptions opt;
  Scratch scratch;
  cudaStream_t st = nullptr;
  Bench(int rows, int k_max) : opt(g_bench_opts) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int r = std::max(rows, FLYX_MAX_ROWS);
    const size_t bytes = scratch_bytes(r, k_max);
    scratch = scratch_in(mem.zeroed<uint8_t>(bytes), bytes, r, k_max);
  }
  ~Bench() {
    cudaStreamSynchronize(st);
    cudaStreamDestroy(st);
  }
  Launch launch(const KernelOptions* o = nullptr) const {
    Launch L;
    L.st = st;
    L.scratch = &scratch;
    L.opt = o ? o : &opt;
    return L;
  }
};

// ---- q8_prefill ---------------------------------------------------------------------------------------------------

struct Q8Shape {
  const char* name;
  int N, K, count;  // count: the model's layers (or HC blocks) with this projection
};
// Qwen4-35B-A3B NVFP4. Time the stacked Q8_0 projections as launched, including the GDN scalars and K/V.
constexpr Q8Shape kQ8Shapes[] = {
    {"gdn_in", 12288 + 2 * 32, H, 30},    // qkv | z | b | a
    {"out_proj", H, 4096, 40},            // GDN and attention out projections
    {"attn_qkv", 8192 + 2 * 512, H, 10},  // (q | gate) | k | v
    {"hc_up", kWide, kRank, 80},     // a HC block's up projection
    {"hc_down_inj", kRank + kStreams, kWide, 80},  // a HC block's stacked down | inject
    {"shexp_gu", 1024, 2048, 40},    // the shared expert's gate | up
    {"shexp_dn", 2048, 512, 40},     // the shared expert's down
};

void bench_q8_prefill(const Args& a) {
  if (std::none_of(std::begin(kQ8Shapes), std::end(kQ8Shapes),
                   [&](const Q8Shape& s) { return a.wants("q8_prefill", s.name); }))
    return;
  std::vector<int> rows;
  for (int r : a.rows)
    if (r > FLYX_MAX_ROWS) rows.push_back(r);
    else std::fprintf(stderr, "qwen4 q8_prefill: %d rows skipped (a pass: > %d)\n", r, FLYX_MAX_ROWS);
  if (rows.empty()) return;
  const int most = rows.back();
  const bool tma_ok = gemm_q8_0_tma_supported();
  if (!tma_ok) std::fprintf(stderr, "qwen4 q8_prefill: gemm_q8_0_tma does not run here (sm_120a only)\n");
  for (const Q8Shape& sh : kQ8Shapes) {
    if (!a.wants("q8_prefill", sh.name)) continue;
    Bench b(most, sh.K);
    KernelOptions blocks_opt = b.opt;
    blocks_opt.q8_tma = false;  // launch_q8 tries the TMA kernel first otherwise
    const size_t wbytes = block_bytes(FLYX_DT_GGML_Q8_0, sh.N, sh.K);
    std::vector<BlockMat> w;
    for (int c = 0, n = copies_for(wbytes); c < n; ++c) w.push_back(q8_matrix(b.mem, sh.N, sh.K, uint32_t(c)));
    float* x = b.mem.floats(size_t(most) * sh.K, 31u, -1.f, 2.f);
    float* y = b.mem.zeroed<float>(size_t(most) * sh.N);
    const int runs = gemm_blocks_q8_runs(b.opt.tuning, sh.N, sh.K);
    // The per-row INT8 GEMM's operands: a pass's rows and the weights in per-row codes and scales.
    const bool i8_ok = gemm_i8_row_tma_supported() && sh.K % 64 == 0;
    auto* a_row = b.mem.alloc<int8_t>(size_t(most) * sh.K);
    auto* a_rs = b.mem.alloc<float>(size_t(most));
    auto* w_row = b.mem.alloc<int8_t>(size_t(sh.N) * sh.K);
    auto* w_rs = b.mem.alloc<float>(size_t(sh.N));
    auto* act_i8 = b.mem.alloc<int8_t>(size_t(most) * kRank);
    auto* act_rs = b.mem.alloc<float>(size_t(most));
    auto* inject = b.mem.alloc<float>(size_t(most) * kStreams);
    I8RowSplit q8w_split;
    q8w_split.parts_bytes = size_t(16) << 20;
    q8w_split.parts = b.mem.alloc<uint8_t>(q8w_split.parts_bytes);
    q8w_split.count_n = 4096;
    q8w_split.counts = b.mem.alloc<int>(size_t(q8w_split.count_n));
    CK(cudaMemset(q8w_split.counts, 0, size_t(q8w_split.count_n) * sizeof(int)));
    CK(cudaDeviceSynchronize());

    struct Path {
      const char* name;
      std::function<bool(const BlockMat&, int)> run;  // false: it does not take this shape (nothing launched)
      bool y = true;                                  // y its output (its bits compared)
      std::function<bool(const BlockMat&, int)> prepare{};  // once, before both the comparison and the timer
    };
    const bool hc_down = std::string(sh.name) == "hc_down_inj";
    const auto hc_route = [&](const BlockMat& W, int R, int route) {
      return hc_down && i8_ok &&
             gemm_i8_row_tma_hc_down(a_row, a_rs, W.data, W.scales, kRank, kStreams, sh.K, w_row, w_rs, y, q8w_split,
                                     nullptr, act_i8, act_rs, inject, R, b.st, route);
    };
    const auto repack_i8 = [&](const BlockMat& W, int R) {
      return i8_ok && i8_row_repack_a_q8_0(b.scratch.q8, b.scratch.q8_scale, R, sh.K, a_row, a_rs, b.st) &&
             i8_row_repack_w_q8_0(W.data, W.scales, sh.N, sh.K, w_row, w_rs, b.st);
    };
    const Launch L = b.launch(), LB = b.launch(&blocks_opt);
    const std::vector<Path> paths = {
        {"blocks_q8",
         [&](const BlockMat& W, int R) {
           const int cfg = gemm_blocks_q8_default(b.opt.tuning, FLYX_DT_GGML_Q8_0, sh.N, R);
           if (!gemm_blocks_q8_cfg_compiled(FLYX_DT_GGML_Q8_0, cfg)) return false;
           gemm_blocks_q8_cfg(cfg, W, sh.K, y, sh.N, R, false, LB);
           return true;
         }},
        {"q8_pass",
         [&](const BlockMat& W, int R) {
           if (sh.K % 64) return false;
           gemm_q8_0_pass(W, sh.K, y, sh.N, R, false, L);
           return true;
         }},
        {"q8_tma",
         [&](const BlockMat& W, int R) {
           return tma_ok && gemm_q8_0_tma(b.scratch.q8, b.scratch.q8_scale, W.data, W.scales, sh.N, sh.K, y, sh.N, R,
                                          false, runs, b.st);
         }},
        {"dispatch",
         [&](const BlockMat& W, int R) {
           gemm_blocks_staged(W, sh.K, y, sh.N, R, false, L);
           return true;
         }},
        // q8_tma on each of its tiles whatever its wave estimate picks (with runs: 64 x 64 x 2-stage and
        // 128 x 64 x 3-stage, both keeping the runs' totals in registers).
        {"q8_tma64",
         [&](const BlockMat& W, int R) {
           return tma_ok && gemm_q8_0_tma(b.scratch.q8, b.scratch.q8_scale, W.data, W.scales, sh.N, sh.K, y, sh.N, R,
                                          false, runs, b.st, 64);
         }},
        {"q8_tma128",
         [&](const BlockMat& W, int R) {
           return tma_ok && gemm_q8_0_tma(b.scratch.q8, b.scratch.q8_scale, W.data, W.scales, sh.N, sh.K, y, sh.N, R,
                                          false, runs, b.st, 128);
         }},
        {"i8_row",
         [&](const BlockMat& W, int R) {
           return repack_i8(W, R) &&
                  gemm_i8_row_tma(a_row, a_rs, w_row, w_rs, sh.N, sh.K, y, sh.N, R, false, b.st);
         }},
        {"i8_row_f32",
         [&](const BlockMat& W, int R) {
           return i8_ok && i8_row_quant_f32(x, R, sh.K, a_row, a_rs, b.st) &&
                  i8_row_repack_w_q8_0(W.data, W.scales, sh.N, sh.K, w_row, w_rs, b.st) &&
                  gemm_i8_row_tma(a_row, a_rs, w_row, w_rs, sh.N, sh.K, y, sh.N, R, false, b.st);
         }},
        {"i8_row_q8w",
         [&](const BlockMat& W, int R) {
           return i8_ok && i8_row_repack_a_q8_0(b.scratch.q8, b.scratch.q8_scale, R, sh.K, a_row, a_rs, b.st) &&
                  gemm_i8_row_tma_q8w(a_row, a_rs, W.data, W.scales, sh.N, sh.K, y, nullptr, sh.N, R, false,
                                      q8w_split, b.st);
         }},
        {"i8_row_q8w_gemm",
         [&](const BlockMat& W, int R) {
           return i8_ok && gemm_i8_row_tma_q8w(a_row, a_rs, W.data, W.scales, sh.N, sh.K, y, nullptr, sh.N, R, false,
                                               q8w_split, b.st);
         }},
        {"i8_row_gemm",
         [&](const BlockMat&, int R) {
           return gemm_i8_row_tma(a_row, a_rs, w_row, w_rs, sh.N, sh.K, y, sh.N, R, false, b.st);
         }, true,
         // The preceding timers rotate through weight copies. Repack the first one for a reproducible hash.
         repack_i8},
        {"i8_row_q8w64",
         [&](const BlockMat& W, int R) {
           return i8_ok && gemm_i8_row_tma_q8w(a_row, a_rs, W.data, W.scales, sh.N, sh.K, y, nullptr, sh.N, R, false,
                                               q8w_split, b.st, 0, 64);
         }},
        {"i8_row_q8w128",
         [&](const BlockMat& W, int R) {
           return i8_ok && gemm_i8_row_tma_q8w(a_row, a_rs, W.data, W.scales, sh.N, sh.K, y, nullptr, sh.N, R, false,
                                               q8w_split, b.st, 0, 128);
         }},
        {"hc_down_fused", [&](const BlockMat& W, int R) { return hc_route(W, R, 1); }, false},
        {"hc_down_q8w", [&](const BlockMat& W, int R) { return hc_route(W, R, 2); }, false},
    };
    size_t at = 0;
    bool warmed = false;
    for (const int R : rows) {
      blocks_stage(x, sh.K, sh.K, R, L, true);
      CK(cudaStreamSynchronize(b.st));
      if (!warmed) {
        warm_clocks([&] { paths[3].run(w[at++ % w.size()], R); }, b.st);
        warmed = true;
      }
      std::vector<Row> out;
      uint64_t ref = 0;
      double pass_us = -1;
      for (const Path& p : paths) {
        CK(cudaMemsetAsync(y, 0xff, size_t(R) * sh.N * sizeof(float), b.st));
        if ((p.prepare && !p.prepare(w[0], R)) || !p.run(w[0], R)) {
          std::fprintf(stderr, "qwen4 q8_prefill: %s does not take %s (%d x %d) at %d rows\n", p.name, sh.name, sh.N,
                       sh.K, R);
          continue;
        }
        CK(cudaGetLastError());
        Row r{"q8_prefill", sh.name, p.name, R};
        r.fnv = p.y ? device_fnv1a(y, size_t(R) * sh.N) : 0;
        if (!ref) ref = r.fnv;
        r.bits = !p.y ? "n/a" : r.fnv == ref ? (out.empty() ? "ref" : "same") : "DIFF";
        r.s = time_op([&] { p.run(w[at++ % w.size()], R); }, b.st, a.reps);
        CK(cudaGetLastError());
        const double moved = double(wbytes) + double(R) * sh.K * (1.0 + 4.0 / 32) + double(R) * sh.N * 4;
        r.tflops = 2.0 * R * sh.N * sh.K / r.s.med / 1e6;
        r.gbps = moved / r.s.med / 1e3;
        r.model_ms = r.s.med * sh.count / 1e3;
        if (std::string(p.name) == "q8_pass") pass_us = r.s.med;
        out.push_back(r);
      }
      for (Row& r : out) {
        if (pass_us > 0) r.speedup = pass_us / r.s.med;
        print(r);
      }
    }
  }
}

// ---- hc_decode ----------------------------------------------------------------------------------------------------

// A HC block's buffers: its two Q8_0 matrices and its rows (sized for 16), one set of each copy; the MoE's before it:
// its experts' rows (down_buf, [rows][top 8][hidden]) and weights, its input, the shared expert's router and rows.
struct HcSet {
  BlockMat down, up;  // [rank + streams][wide] (down | inject), [wide][rank]
  float *x_scat, *inject, *wide, *norm_w, *hc_norm, *act, *x_out;
  float *down_buf, *ew, *moe_in, *shared_router, *shared_out;
};
// Bytes of a HC block's Q8_0 weights: 4,491,264.
size_t hc_weight_bytes() {
  return block_bytes(FLYX_DT_GGML_Q8_0, kRank + kStreams, kWide) + block_bytes(FLYX_DT_GGML_Q8_0, kWide, kRank);
}

void bench_hc_decode(const Args& a) {
  const std::vector<std::string> ops = {"hc_scatter_rmsnorm", "hc_moe_scatter_rmsnorm", "hc_down_silu_q8",
                                        "hc_up_mix_q8", "hc_full_block"};
  if (!a.wants_group("hc_decode", ops)) return;
  std::vector<int> rows;
  for (int r : a.rows)
    if (r <= FLYX_MAX_ROWS) rows.push_back(r);
    else std::fprintf(stderr, "qwen4 hc_decode: %d rows skipped (a round's: 1..%d)\n", r, FLYX_MAX_ROWS);
  if (rows.empty()) return;
  constexpr int most = FLYX_MAX_ROWS;
  const size_t act_bytes = sizeof(float) * size_t(most) * (H + kStreams + kWide + kWide + kRank + H) + 4 * kWide +
                           sizeof(float) * (size_t(most) * (kTopK * H + kTopK + H + H) + H);
  const int n = copies_for(hc_weight_bytes() + act_bytes);
  for (const std::string& op : ops) {
    if (!a.wants("hc_decode", op)) continue;
    Bench b(most, kWide);
    std::vector<HcSet> sets;
    for (int c = 0; c < n; ++c) {
      HcSet s;
      s.down = q8_matrix(b.mem, kRank + kStreams, kWide, 2u * c);
      s.up = q8_matrix(b.mem, kWide, kRank, 2u * c + 1);
      s.x_scat = b.mem.floats(size_t(most) * H, 31u + c, -1.f, 2.f);
      s.inject = b.mem.floats(size_t(most) * kStreams, 37u + c, -1.f, 2.f);
      s.wide = b.mem.floats(size_t(most) * kWide, 41u + c, -1.f, 2.f);
      s.norm_w = b.mem.floats(kWide, 43u + c, 0.5f, 1.f);
      s.hc_norm = b.mem.floats(size_t(most) * kWide, 47u + c, -1.f, 2.f);
      s.act = b.mem.floats(size_t(most) * kRank, 53u + c, -1.f, 2.f);
      s.x_out = b.mem.zeroed<float>(size_t(most) * H);
      s.down_buf = b.mem.floats(size_t(most) * kTopK * H, 59u + c, -1.f, 2.f);
      s.ew = b.mem.floats(size_t(most) * kTopK, 61u + c, 0.f, 0.25f);
      s.moe_in = b.mem.floats(size_t(most) * H, 67u + c, -1.f, 2.f);
      s.shared_router = b.mem.floats(H, 71u + c, -0.05f, 0.1f);
      s.shared_out = b.mem.floats(size_t(most) * H, 73u + c, -1.f, 2.f);
      sets.push_back(s);
    }
    CK(cudaDeviceSynchronize());
    const Launch L = b.launch();
    auto scatter = [&](const HcSet& s, int R) {
      hc_scatter_rmsnorm(s.x_scat, s.inject, s.wide, nullptr, s.norm_w, 0.f, kEps, s.hc_norm, R, kStreams, H, L, true,
                         true);
    };
    // as a round's HC block calls it after the routed experts' down projection on this GPU: its inputs but their rows
    // read before its wait where the GPU's own table names scatter_ahead (BackendOptions::scatter_ahead)
    const bool inputs_ahead = gemm_tuning_scatter_ahead(own_table(b.opt));
    auto moe_scatter = [&](const HcSet& s, int R) {
      hc_moe_scatter_rmsnorm(s.down_buf, s.ew, kTopK, s.moe_in, s.shared_router, s.shared_out, s.inject, s.wide,
                             nullptr, s.norm_w, 0.f, kEps, s.hc_norm, R, kStreams, H, L, true, true, nullptr,
                             inputs_ahead);
    };
    auto down = [&](const HcSet& s, int R) {
      hc_down_silu_q8(s.down, nullptr, nullptr, nullptr, s.act, s.inject, R, kStreams, H, kRank, L);
    };
    auto up = [&](const HcSet& s, int R) {
      hc_up_mix_q8(s.act, s.up, s.hc_norm, s.x_out, R, kStreams, H, kRank, L, true, true);
    };
    std::function<void(const HcSet&, int)> run;
    // the bytes a call must move at least at R rows
    std::function<double(int)> moved;
    // What a call writes: the streams (wide, hc_norm), the down's outputs (act, inject), x_out, the rows it stages in
    // 8 bits (staged_k wide); stage_first: it reads the rows hc_scatter_rmsnorm stages.
    struct Writes {
      bool streams, down_out, x, staged;
      size_t staged_k;
      bool stage_first;
    } writes{};
    const double scat_rows = 4.0 * (H + kStreams + 2 * kWide + kWide) + kWide * (1.0 + 4.0 / 32 + 4.0 / 32);
    // x_scat's row read as the experts' rows and weights, the MoE's input and the shared expert's row
    const double moe_scat_rows = scat_rows - 4.0 * H + 4.0 * (kTopK * H + kTopK + 2 * H);
    const double down_rows = kWide * (1.0 + 4.0 / 32) + 4.0 * (kRank + kStreams);
    const double up_rows = 4.0 * (kRank + kWide + H) + H * (1.0 + 4.0 / 32);
    if (op == "hc_scatter_rmsnorm") {
      run = scatter;
      writes = {true, false, false, true, size_t(kWide), false};
      moved = [&](int R) { return 4.0 * kWide + R * scat_rows; };
    } else if (op == "hc_moe_scatter_rmsnorm") {
      run = moe_scatter;
      writes = {true, false, false, true, size_t(kWide), false};
      moved = [&](int R) { return 4.0 * (kWide + H) + R * moe_scat_rows; };
    } else if (op == "hc_down_silu_q8") {
      run = down;
      writes = {false, true, false, false, 0, true};
      moved = [&](int R) { return double(block_bytes(FLYX_DT_GGML_Q8_0, kRank + kStreams, kWide)) + R * down_rows; };
    } else if (op == "hc_up_mix_q8") {
      run = up;
      writes = {false, false, true, true, size_t(H), false};
      moved = [&](int R) { return double(block_bytes(FLYX_DT_GGML_Q8_0, kWide, kRank)) + R * up_rows; };
    } else {
      run = [&](const HcSet& s, int R) {
        scatter(s, R);
        down(s, R);
        up(s, R);
      };
      writes = {true, true, true, true, size_t(H), false};
      moved = [](int) { return double(hc_weight_bytes()); };  // the block's weights alone, the bound a round is held to
    }
    // The first copy's buffers the calls write, as they were made (the same seeds), to start the hashed call from.
    const HcSet& s0 = sets[0];
    const size_t wide_n = size_t(most) * kWide;
    const float* wide0 = b.mem.floats(wide_n, 41u, -1.f, 2.f);
    const float* inject0 = b.mem.floats(size_t(most) * kStreams, 37u, -1.f, 2.f);
    const float* hc_norm0 = b.mem.floats(wide_n, 47u, -1.f, 2.f);
    const float* act0 = b.mem.floats(size_t(most) * kRank, 53u, -1.f, 2.f);
    CK(cudaDeviceSynchronize());  // filled on the default stream
    // FNV-1a of what one call writes at R rows (writes), from those inputs.
    auto outputs_fnv = [&](int R) {
      const Scratch& sc = b.scratch;
      CK(cudaMemcpyAsync(s0.wide, wide0, wide_n * sizeof(float), cudaMemcpyDeviceToDevice, b.st));
      CK(cudaMemcpyAsync(s0.inject, inject0, size_t(most) * kStreams * sizeof(float), cudaMemcpyDeviceToDevice, b.st));
      CK(cudaMemcpyAsync(s0.hc_norm, hc_norm0, wide_n * sizeof(float), cudaMemcpyDeviceToDevice, b.st));
      CK(cudaMemcpyAsync(s0.act, act0, size_t(most) * kRank * sizeof(float), cudaMemcpyDeviceToDevice, b.st));
      CK(cudaMemsetAsync(s0.x_out, 0, size_t(most) * H * sizeof(float), b.st));
      if (writes.stage_first) scatter(s0, R);
      run(s0, R);
      CK(cudaStreamSynchronize(b.st));
      uint64_t h = 14695981039346656037ull;
      if (writes.streams) {
        h = device_fnv1a(s0.wide, size_t(R) * kWide, h);
        h = device_fnv1a(s0.hc_norm, size_t(R) * kWide, h);
      }
      if (writes.down_out) {
        h = device_fnv1a(s0.act, size_t(R) * kRank, h);
        h = device_fnv1a(s0.inject, size_t(R) * kStreams, h);
      }
      if (writes.x) h = device_fnv1a(s0.x_out, size_t(R) * H, h);
      if (writes.staged) {
        h = device_fnv1a(sc.q8, size_t(R) * writes.staged_k, h);
        h = device_fnv1a(sc.q8_scale, size_t(R) * writes.staged_k / 32, h);
        h = device_fnv1a(sc.q8_sums, size_t(R) * writes.staged_k / 16, h);
      }
      return h;
    };
    size_t at = 0;
    warm_clocks([&] { run(sets[at++ % sets.size()], most); }, b.st);
    for (const int R : rows) {
      // hc_down_silu_q8 reads the rows hc_scatter_rmsnorm staged in 8 bits: stage R of them first
      if (op == "hc_down_silu_q8") scatter(sets[0], R);
      CK(cudaStreamSynchronize(b.st));
      Row r{"hc_decode", op, op == "hc_full_block" ? "scatter+down+up" : "fused", R};
      r.s = time_op([&] { run(sets[at++ % sets.size()], R); }, b.st, a.reps, true);
      CK(cudaGetLastError());
      r.gbps = moved(R) / r.s.med / 1e3;
      r.model_ms = r.s.med * (op == "hc_moe_scatter_rmsnorm" ? kMoeLayers : kHcBlocks) / 1e3;
      r.fnv = outputs_fnv(R);
      print(r);
    }
  }
}

// ---- hc_prefill ---------------------------------------------------------------------------------------------------

void bench_hc_prefill(const Args& a) {
  const std::vector<std::string> ops = {"hc_up_mix", "hc_block"};
  if (!a.wants_group("hc_prefill", ops)) return;
  if (!gemm_q8_0_tma_supported()) {
    std::fprintf(stderr, "qwen4 hc_prefill: gemm_q8_0_tma does not run here (sm_120a only)\n");
    return;
  }
  std::vector<int> rows;
  for (int r : a.rows)
    if (r > FLYX_MAX_ROWS) rows.push_back(r);
    else std::fprintf(stderr, "qwen4 hc_prefill: %d rows skipped (a pass: > %d)\n", r, FLYX_MAX_ROWS);
  if (rows.empty()) return;
  const int most = rows.back();
  for (const std::string& op : ops) {
    if (!a.wants("hc_prefill", op)) continue;
    Bench b(most, kWide);
    std::vector<BlockMat> up;
    for (int c = 0, n = copies_for(block_bytes(FLYX_DT_GGML_Q8_0, kWide, kRank)); c < n; ++c)
      up.push_back(q8_matrix(b.mem, kWide, kRank, 2u * c + 1));
    float* wide = b.mem.floats(size_t(most) * kWide, 41u, -1.f, 2.f);
    float* norm_w = b.mem.floats(kWide, 43u, 0.5f, 1.f);
    float* act = b.mem.floats(size_t(most) * kRank, 53u, -1.f, 2.f);
    float* hc_norm = b.mem.zeroed<float>(size_t(most) * kWide);
    float* inv = b.mem.zeroed<float>(size_t(most) * kStreams);
    float* gains = b.mem.zeroed<float>(size_t(most) * kWide);
    float* x = b.mem.zeroed<float>(size_t(most) * H);
    int8_t *a_row = nullptr, *w_row = nullptr;  // the per-row INT8 paths' (hc_up_mix)
    float *a_rs = nullptr, *w_rs = nullptr;
    bf16* wide16 = nullptr;
    CK(cudaDeviceSynchronize());
    const Launch L = b.launch();
    const Scratch& sc = b.scratch;
    const int runs = gemm_blocks_q8_runs(b.opt.tuning, kWide, kRank);
    auto norm = [&](int R, bool skip) {
      hc_scatter_rmsnorm(nullptr, nullptr, wide, nullptr, norm_w, 0.f, kEps, skip ? nullptr : hc_norm, R, kStreams, H,
                         L, skip, skip, skip ? inv : nullptr);
    };
    // The act staged where gemm stages it, then the up projection and mix: unfused (gains through memory, hc_rows)
    // or fused, reading hc_norm or inv_rms.
    auto up_mix = [&](const BlockMat& W, int R, int path, bool stage_act) {
      if (stage_act) blocks_stage(act, kRank, kRank, R, L, true);
      if (path == 0) {
        gemm_q8_0_tma(sc.q8, sc.q8_scale, W.data, W.scales, kWide, kRank, gains, kWide, R, false, runs, b.st);
        hc_rows(FLYX_HC_MIX, x, wide, hc_norm, nullptr, gains, R, kStreams, H, b.st);
      } else {
        gemm_q8_0_tma_hc_mix(sc.q8, sc.q8_scale, W.data, W.scales, wide, norm_w, 0.f, path == 2 ? inv : nullptr,
                             path == 2 ? nullptr : hc_norm, x, R, kStreams, H, kRank, runs, b.st);
      }
    };
    struct Path {
      const char* name;
      std::function<void(const BlockMat&, int)> run;
      double moved_rows;  // bytes a row moves at least (activations; the weights besides)
    };
    std::vector<Path> paths;
    const double act_q8 = kRank * (1.0 + 4.0 / 32), wide_q8 = kWide * (1.0 + 4.0 / 32);
    if (op == "hc_up_mix") {
      paths = {{"unfused", [&](const BlockMat& W, int R) { up_mix(W, R, 0, false); },
                act_q8 + 4.0 * (kWide + kWide + kWide + H)},
               {"fused_norm", [&](const BlockMat& W, int R) { up_mix(W, R, 1, false); }, act_q8 + 4.0 * (kWide + H)},
               {"fused_inv", [&](const BlockMat& W, int R) { up_mix(W, R, 2, false); },
                act_q8 + 4.0 * (kWide + kStreams + H)}};
      if (gemm_i8_row_tma_supported()) {
        a_row = b.mem.zeroed<int8_t>(size_t(most) * kRank);
        a_rs = b.mem.zeroed<float>(size_t(most));
        w_row = b.mem.zeroed<int8_t>(size_t(kWide) * kRank);
        w_rs = b.mem.zeroed<float>(kWide);
        wide16 = b.mem.zeroed<bf16>(size_t(most) * kWide);
        hc_rows_bf16(FLYX_HC_EXPAND, wide, wide16, nullptr, most, kStreams, H, b.st);
        i8_row_quant_f32(act, most, kRank, a_row, a_rs, b.st);
        for (const auto& [name, route] : {std::pair{"i8_row_w", 1}, std::pair{"i8_row_q8w", 2}})
          paths.push_back({name, [&, route = route](const BlockMat& W, int R) {
                             if (!gemm_i8_row_tma_hc_mix_wide16(a_row, a_rs, W.data, W.scales, wide16, norm_w, 0.f,
                                                                inv, x, R, kStreams, H, kRank, w_row, w_rs, b.st,
                                                                nullptr, nullptr, route))
                               throw std::logic_error("qwen4 hc_up_mix: the per-row INT8 mix refused the shape");
                           },
                           kRank + 4.0 + 2.0 * kWide + 4.0 * (kStreams + H)});
      }
    } else {
      paths = {{"unfused",
                [&](const BlockMat& W, int R) {
                  norm(R, false);
                  blocks_stage(hc_norm, kWide, kWide, R, L, true);  // hc.down's input, as gemm stages it
                  up_mix(W, R, 0, true);
                },
                4.0 * (kWide + 3 * kWide) + wide_q8 + 4.0 * kRank + act_q8 + 4.0 * (kWide + kWide + kWide + H)},
               {"fused",
                [&](const BlockMat& W, int R) {
                  norm(R, true);
                  up_mix(W, R, 2, true);
                },
                4.0 * (kWide + kStreams) + wide_q8 + 4.0 * kRank + act_q8 + 4.0 * (kWide + kStreams + H)}};
    }
    // The unfused path's hc_norm for the fused_norm path, and the act staged, at the most rows.
    norm(most, false);
    norm(most, true);
    blocks_stage(act, kRank, kRank, most, L, true);
    CK(cudaStreamSynchronize(b.st));
    size_t at = 0;
    warm_clocks([&] { paths[0].run(up[at++ % up.size()], most); }, b.st);
    for (const int R : rows) {
      std::vector<Row> out;
      uint64_t ref = 0;
      double unfused_us = -1;
      for (const Path& p : paths) {
        norm(most, false);
        norm(most, true);
        blocks_stage(act, kRank, kRank, most, L, true);
        CK(cudaMemsetAsync(x, 0xff, size_t(R) * H * sizeof(float), b.st));
        p.run(up[0], R);
        CK(cudaGetLastError());
        Row r{"hc_prefill", op, p.name, R};
        r.fnv = device_fnv1a(x, size_t(R) * H);
        const bool new_ref = out.empty() || std::string(p.name) == "i8_row_w";
        if (new_ref) ref = r.fnv;
        r.bits = new_ref ? "ref" : r.fnv == ref ? "same" : "DIFF";
        r.s = time_op([&] { p.run(up[at++ % up.size()], R); }, b.st, a.reps);
        CK(cudaGetLastError());
        r.tflops = 2.0 * R * kWide * kRank / r.s.med / 1e6;
        r.gbps = (double(block_bytes(FLYX_DT_GGML_Q8_0, kWide, kRank)) + R * p.moved_rows) / r.s.med / 1e3;
        r.model_ms = r.s.med * kHcBlocks / 1e3;
        if (out.empty()) unfused_us = r.s.med;
        out.push_back(r);
      }
      for (Row& r : out) {
        if (unfused_us > 0) r.speedup = unfused_us / r.s.med;
        print(r);
      }
    }
  }
}

// ---- router -------------------------------------------------------------------------------------------------------

void bench_router(const Args& a) {
  const std::vector<std::string> ops = {"route_round", "route_pass", "route_gemm"};
  if (!a.wants_group("router", ops)) return;
  const int most = a.rows.back();
  Bench b(most, H);
  std::vector<bf16*> w;
  for (int c = 0, n = copies_for(size_t(kExperts) * H * 2); c < n; ++c)
    w.push_back(b.mem.bf16s(size_t(kExperts) * H, 12u + c, -0.1f, 0.2f));
  float* x = b.mem.floats(size_t(most) * H, 11u, -2.f, 4.f);
  float* logits = b.mem.zeroed<float>(size_t(most) * kExperts);
  int* idx = b.mem.zeroed<int>(size_t(most) * kTopK);
  float* ew = b.mem.zeroed<float>(size_t(most) * kTopK);
  CK(cudaDeviceSynchronize());
  const Launch L = b.launch();
  // Qwen4's routing: softmax over every expert, the top 8 kept, their weights normalized, no bias or scale
  // (models/qwen4exp: route_scale 1, norm_eps left at 0).
  auto route = [&](int R) {
    moe_route(logits, nullptr, R, kExperts, kTopK, false, true, 0.f, 1.f, idx, ew, L);
  };
  struct Path {
    const char* name;
    bool round, pass;  // rows it runs at: <= 16, > 16
    std::function<void(const bf16*, int)> logits;
  };
  const std::vector<Path> paths = {
      {"route_round", true, false,
       [&](const bf16* W, int R) {
         linear_f32(x, H, RoundWeight{nullptr, W}, kExperts, H, logits, kExperts, R, false, Launch{b.st});
       }},
      {"route_pass", true, true,
       [&](const bf16* W, int R) {
         linear_f32_pass(x, H, RoundWeight{nullptr, W}, kExperts, H, logits, kExperts, R, false, b.st);
       }},
      {"route_gemm", false, true,
       [&](const bf16* W, int R) { gemm(x, H, W, kExperts, H, logits, kExperts, R, false, L); }},
  };
  size_t at = 0;
  for (const Path& p : paths) {
    if (!a.wants("router", p.name)) continue;
    bool warmed = false;
    for (const int R : a.rows) {
      if (R <= FLYX_MAX_ROWS ? !p.round : !p.pass) continue;
      if (!warmed) {
        warm_clocks(
            [&] {
              p.logits(w[at++ % w.size()], R);
              route(R);
            },
            b.st);
        warmed = true;
      }
      // the reference at these rows: what the engine's path would be for a 128-expert router
      const char* ref_name = R <= FLYX_MAX_ROWS ? "route_round" : "route_pass";
      const bool gemm = std::string(p.name) == "route_gemm";
      Row r{"router", p.name, gemm ? "gemm+moe_route" : "linear+moe_route", R};
      p.logits(w[0], R);
      route(R);
      r.fnv = device_fnv1a(ew, size_t(R) * kTopK, device_fnv1a(idx, size_t(R) * kTopK));
      if (std::string(p.name) == ref_name) r.bits = "ref";
      else {
        for (const Path& q : paths)
          if (std::string(q.name) == ref_name) q.logits(w[0], R);
        route(R);
        const uint64_t ref = device_fnv1a(ew, size_t(R) * kTopK, device_fnv1a(idx, size_t(R) * kTopK));
        r.bits = ref == r.fnv ? "same" : "differs";
      }
      r.s = time_op(
          [&] {
            p.logits(w[at++ % w.size()], R);
            route(R);
          },
          b.st, a.reps, R <= FLYX_MAX_ROWS);
      CK(cudaGetLastError());
      r.tflops = 2.0 * R * kExperts * H / r.s.med / 1e6;
      r.gbps = (double(kExperts) * H * 2 + double(R) * H * 4 + double(R) * kTopK * 8) / r.s.med / 1e3;
      r.model_ms = r.s.med * kMoeLayers / 1e3;
      print(r);
    }
  }
}

// A round's routing as MoeRun::route launches it on a bf16 router of 256 experts (KernelOptions::pdl the GPU table's,
// a graph's calls back to back): route_group, router_f32 (gemm_router's) then moe_route_counted, the experts'
// histogram and at 2..16 rows the tasks of 4 rows the expert GEMMs read in the same launch; route_counted,
// moe_route_counted alone on logits already written, each call waiting for the one before it (the routing's own
// latency).  fnv1a: the experts and weights of a call on the first copy's logits.
void bench_route_rounds(const Args& a) {
  const std::vector<std::string> ops = {"route_group", "route_counted"};
  if (!a.wants_group("router", ops)) return;
  std::vector<int> rows;
  for (int r : a.rows)
    if (r <= FLYX_MAX_ROWS) rows.push_back(r);
  if (rows.empty()) return;
  const int most = rows.back();
  Bench b(most, H);
  std::vector<bf16*> w;
  for (int c = 0, n = copies_for(size_t(kExperts) * H * 2); c < n; ++c)
    w.push_back(b.mem.bf16s(size_t(kExperts) * H, 12u + c, -0.1f, 0.2f));
  float* x = b.mem.floats(size_t(most) * H, 11u, -2.f, 4.f);
  float* logits = b.mem.zeroed<float>(size_t(most) * kExperts);
  int* idx = b.mem.zeroed<int>(size_t(most) * kTopK);
  float* ew = b.mem.zeroed<float>(size_t(most) * kTopK);
  auto* counts = b.mem.zeroed<uint32_t>(kExperts);
  MoeScratch sc{};
  sc.pairs = b.mem.zeroed<int>(size_t(most) * kTopK);
  sc.tasks = b.mem.zeroed<MoeTask>(size_t(most) * kTopK);
  sc.n_tasks = b.mem.zeroed<int>(kMoeTaskClasses);
  CK(cudaDeviceSynchronize());
  const Launch L = b.launch();
  auto route = [&](int R) {
    moe_route_counted(logits, nullptr, R, kExperts, kTopK, false, true, 0.f, 1.f, idx, ew, counts, L,
                      R >= 2 ? &sc : nullptr, R >= 2 ? 4 : 0);
  };
  size_t at = 0;
  for (const std::string& op : ops) {
    if (!a.wants("router", op)) continue;
    const bool alone = op == "route_counted";
    bool warmed = false;
    for (const int R : rows) {
      auto call = [&] {
        if (!alone) router_f32(x, H, RoundWeight{nullptr, w[at++ % w.size()]}, kExperts, H, logits, kExperts, R, L);
        route(R);
      };
      if (!warmed) {
        warm_clocks(call, b.st);
        warmed = true;
      }
      Row r{"router", op, alone ? "moe_route_counted" : "router_f32+moe_route_counted", R};
      router_f32(x, H, RoundWeight{nullptr, w[0]}, kExperts, H, logits, kExperts, R, L);
      route(R);
      r.fnv = device_fnv1a(ew, size_t(R) * kTopK, device_fnv1a(idx, size_t(R) * kTopK));
      r.s = time_op(call, b.st, a.reps, true);
      CK(cudaGetLastError());
      r.model_ms = r.s.med * kMoeLayers / 1e3;
      print(r);
    }
  }
}

// ---- experts ------------------------------------------------------------------------------------------------------

// A round's routed experts as MoeRun::direct_experts runs them on Qwen4-35B-A3B NVFP4 (planes in 8 bits, q8 rounds,
// moe_situ=exact, SwiGLU): gate_up, moe_gate_up on the call's tasks of 4 rows (the activations in 8 bits for
// down: out_q8); down, moe_down on them (a pair's row into down_buf, the HC scatter's sum deferred); chain,
// moe_route_counted on logits that pick the call's experts, then the two, as a round launches them.  The calls'
// experts: --routes FILE (a line a call: its rows, then each row's 8 experts; up to 64 calls of each row count), else
// make_moe_routes' sets.  Each call has its own tasks (gate_up and down: routed before they are timed) and reads the
// next of 4 copies of the experts, from DRAM as a layer's call does; the experts lie in one group (ExpertGroupTable),
// as a paged model's are read.  gbps: the distinct experts' bytes of the projections timed over the median; fnv1a:
// every call's activations in 8 bits, then (down, chain) every call's down rows.  The paths: gate_up's lanes with one
// unit in flight at 2..16 rows (units1) and with two (units2, KernelOptions::moe_gu_units2), their samples in turn
// (A B B A); bits: units2's against units1's.
struct ExpertCopy {
  ExpertMat gu, dn;
  ExpertGroupTable gt_gu, gt_dn;
};

ExpertMat experts_in_group(Buffers& mem, int N, int K, uint32_t seed, ExpertGroupTable& gt) {
  const size_t values = size_t(kExperts) * N * K, qb = values / 2, sb = values / 16;
  uint8_t* base = mem.bytes(qb + sb + kExperts * sizeof(float), 101u + seed);
  k_fill<<<1024, 256>>>(base + qb, sb, 103u + seed, 16, 32);
  k_fill_f<<<64, 256>>>(reinterpret_cast<float*>(base + qb + sb), kExperts, 7u + seed, 0.5f, 0.5f);
  ExpertMat W{};
  W.n_experts = kExperts;
  W.N = N;
  W.q = base;
  W.s = base + qb;
  W.rs = reinterpret_cast<float*>(base + qb + sb);
  gt = ExpertGroupTable{mem.copy(std::vector<const uint8_t*>{base}), 0, qb, qb + sb, kExperts, 1};
  return W;
}

// The calls of `rows` rows: from the routes file, else make_moe_routes' sets.
std::vector<std::vector<int>> expert_calls(const std::string& file, int rows) {
  std::vector<std::vector<int>> calls;
  if (!file.empty()) {
    FILE* f = std::fopen(file.c_str(), "r");
    if (!f) {
      std::fprintf(stderr, "cuda_bench qwen4: cannot read %s\n", file.c_str());
      std::exit(2);
    }
    int r = 0;
    while (calls.size() < 64 && std::fscanf(f, "%d", &r) == 1) {
      std::vector<int> e(size_t(r) * kTopK);
      for (int& v : e)
        if (std::fscanf(f, "%d", &v) != 1) v = 0;
      if (r == rows) calls.push_back(std::move(e));
    }
    std::fclose(f);
    return calls;
  }
  Buffers tmp;
  int* d = tmp.alloc<int>(size_t(kMoeRouteSets) * rows * kTopK);
  make_moe_routes(d, rows, kExperts, kTopK);
  std::vector<int> all(size_t(kMoeRouteSets) * rows * kTopK);
  CK(cudaMemcpy(all.data(), d, all.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < kMoeRouteSets; ++i)
    calls.emplace_back(all.begin() + size_t(i) * rows * kTopK, all.begin() + size_t(i + 1) * rows * kTopK);
  return calls;
}

void bench_experts(const Args& a) {
  const std::vector<std::string> ops = {"gate_up", "down", "chain"};
  if (!a.wants_group("experts", ops)) return;
  constexpr int I = 512, kCopies = 4, kMaxPairs = FLYX_MAX_ROWS * kTopK;
  Bench b(FLYX_MAX_ROWS, H);
  b.opt.moe_nvfp4_rounds = kNvfp4RoundsQ8;
  b.opt.moe_situ = kSituExact;
  std::vector<ExpertCopy> copies(kCopies);
  for (int c = 0; c < kCopies; ++c) {
    copies[size_t(c)].gu = experts_in_group(b.mem, 2 * I, H, 11u * c, copies[size_t(c)].gt_gu);
    copies[size_t(c)].dn = experts_in_group(b.mem, H, I, 11u * c + 5u, copies[size_t(c)].gt_dn);
  }
  const size_t gu_bytes = size_t(2 * I) * (H / 2 + H / 16), dn_bytes = size_t(H) * (I / 2 + I / 16);
  MoeScratch base{};
  base.chunk_rows = FLYX_MAX_ROWS;
  base.max_experts = kExperts;
  base.max_top_k = kTopK;
  base.stage_elems = size_t(FLYX_MAX_ROWS) * H;
  base.q8_a = b.mem.zeroed<int8_t>(base.stage_elems);
  base.q8_d = b.mem.zeroed<float>(base.stage_elems / 32);
  base.q8_s = b.mem.zeroed<float>(base.stage_elems / 16);
  base.down_buf = b.mem.zeroed<float>(size_t(kMaxPairs) * H);
  float* x = b.mem.floats(size_t(FLYX_MAX_ROWS) * H, 11u, -2.f, 4.f);
  auto* counts = b.mem.zeroed<uint32_t>(kExperts);
  const MoeAct swiglu{FLYX_MOE_SWIGLU, 0.f, 0.f};
  CK(cudaDeviceSynchronize());
  const Launch L = b.launch();
  moe_stage_q8(x, H, H, FLYX_MAX_ROWS, base, false, b.st);
  struct Call {
    MoeScratch sc, down_sc;
    MoeQ8Out act;
    float* logits;
    int* idx;
    float* ew;
  };
  for (const int R : a.rows) {
    if (R < 2 || R > FLYX_MAX_ROWS) continue;
    const std::vector<std::vector<int>> picks = expert_calls(a.routes, R);
    if (picks.empty()) continue;
    Buffers cm;
    std::vector<Call> calls(picks.size());
    double distinct = 0;
    for (size_t i = 0; i < picks.size(); ++i) {
      Call& c = calls[i];
      std::vector<float> lg(size_t(R) * kExperts);
      std::vector<char> used(kExperts, 0);
      for (int r = 0; r < R; ++r)
        for (int e = 0; e < kExperts; ++e) lg[size_t(r) * kExperts + size_t(e)] = -4.f - 0.001f * float(e);
      for (int r = 0; r < R; ++r)
        for (int k = 0; k < kTopK; ++k) {
          const int e = picks[i][size_t(r) * kTopK + size_t(k)];
          lg[size_t(r) * kExperts + size_t(e)] = 8.f - 0.25f * float(k);
          used[size_t(e)] = 1;
        }
      distinct += double(std::count(used.begin(), used.end(), 1));
      c.logits = cm.copy(lg);
      c.idx = cm.zeroed<int>(size_t(R) * kTopK);
      c.ew = cm.zeroed<float>(size_t(R) * kTopK);
      c.sc = base;
      c.sc.pairs = cm.zeroed<int>(kMaxPairs);
      c.sc.tasks = cm.zeroed<MoeTask>(size_t(kMaxPairs) + kExperts);
      c.sc.n_tasks = cm.zeroed<int>(kMoeTaskClasses);
      c.act = moe_q8_out_in(cm.zeroed<float>(size_t(kMaxPairs) * I), R * kTopK, I, false);
      c.down_sc = moe_down_scratch(c.sc, c.act, R * kTopK, I);
    }
    distinct /= double(calls.size());
    auto route = [&](const Call& c) {
      moe_route_counted(c.logits, nullptr, R, kExperts, kTopK, false, true, 0.f, 1.f, c.idx, c.ew, counts, L, &c.sc, 4);
    };
    auto gate_up = [&](const Call& c, const ExpertCopy& w) {
      moe_gate_up(nullptr, H, with_table(w.gu, w.gt_gu), c.idx, R, kTopK, I, H, swiglu, true, nullptr, I, &c.sc, L,
                  [&](MoeGateUp& p) { p.out_q8 = c.act; p.q8_ready = true; p.grouped = 4; });
    };
    auto down = [&](const Call& c, const ExpertCopy& w) {
      moe_down(nullptr, I, with_table(w.dn, w.gt_dn), c.idx, c.ew, R, kTopK, H, I, nullptr, H, false, &c.down_sc, L,
               [&](MoeDown& p) { p.q8_ready = true; p.grouped = 4; p.defer_reduce = true; });
    };
    for (const Call& c : calls) route(c);
    const size_t pairs = size_t(R) * kTopK;
    // every call's 8-bit activations, then each call's down rows, hashed in turn
    auto outputs_fnv = [&](bool with_down) {
      for (size_t i = 0; i < calls.size(); ++i) gate_up(calls[i], copies[i % kCopies]);
      uint64_t h = 14695981039346656037ull;
      for (const Call& c : calls)
        h = device_fnv1a(c.act.q8_d, pairs * (I / 32), device_fnv1a(c.act.q8_a, pairs * I, h));
      if (with_down)
        for (size_t i = 0; i < calls.size(); ++i) {
          down(calls[i], copies[i % kCopies]);
          h = device_fnv1a(base.down_buf, pairs * H, h);
        }
      return h;
    };
    struct Path {
      const char* name;
      bool units2;
      uint64_t fnv;
      std::vector<double> us;
    };
    Path paths[] = {{"units1", false, 0, {}}, {"units2", true, 0, {}}};
    for (const std::string& op : ops) {
      if (!a.wants("experts", op)) continue;
      // a sample: a replay of every call once, the calls in turn on the copies; a path's graph holds its units
      std::unique_ptr<Graph> graphs[2];
      for (int p = 0; p < 2; ++p) {
        b.opt.moe_gu_units2 = paths[p].units2;
        paths[p].fnv = outputs_fnv(op != "gate_up");
        paths[p].us.clear();
        graphs[p] = std::make_unique<Graph>(b.st, [&] {
          for (size_t i = 0; i < calls.size(); ++i) {
            const Call& c = calls[i];
            const ExpertCopy& w = copies[i % kCopies];
            if (op == "chain") route(c);
            if (op != "down") gate_up(c, w);
            if (op != "gate_up") down(c, w);
          }
        });
      }
      warm_clocks([&] { graphs[0]->launch(); graphs[1]->launch(); }, b.st);
      // the paths' samples in turn, A B B A, so a drift of the clocks or the heat falls on both alike
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      for (int i = 0; i < 2 * a.reps; ++i) {
        const int at = (i ^ (i >> 1)) & 1;  // 0 1 1 0 0 1 1 0 ...
        CK(cudaEventRecord(e0, b.st));
        graphs[at]->launch();
        CK(cudaEventRecord(e1, b.st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        paths[at].us.push_back(double(ms) * 1e3 / double(calls.size()));
      }
      CK(cudaEventDestroy(e0));
      CK(cudaEventDestroy(e1));
      CK(cudaGetLastError());
      for (Path& p : paths) {
        std::vector<double>& v = p.us;
        std::sort(v.begin(), v.end());
        Row r{"experts", op, std::string(p.name), R};
        r.s.med = v[v.size() / 2];
        r.s.lo = v.front();
        r.s.hi = v.back();
        for (double x : v) r.s.mean += x / double(v.size());
        r.s.calls = int(calls.size());
        r.s.n = a.reps;
        const double bytes =
            distinct * double(op == "gate_up" ? gu_bytes : (op == "down" ? dn_bytes : gu_bytes + dn_bytes));
        r.gbps = bytes / r.s.med / 1e3;
        r.model_ms = r.s.med * kMoeLayers / 1e3;
        r.fnv = p.fnv;
        char note[96];
        std::snprintf(note, sizeof(note), "%s distinct %.1f calls %zu",
                      p.units2 ? (p.fnv == paths[0].fnv ? "same" : "DIFFERS") : "ref", distinct, calls.size());
        r.bits = note;
        print(r);
      }
    }
  }
}

void list_ops() {
  for (const Q8Shape& s : kQ8Shapes)
    std::printf("q8_prefill %-20s Q8_0 %dx%d, x%d (blocks_q8, q8_pass, q8_tma, dispatch, q8_tma64, q8_tma128, "
                "i8_row, i8_row_f32, i8_row_q8w, i8_row_q8w_gemm, i8_row_gemm, i8_row_q8w64, i8_row_q8w128%s)\n",
                s.name, s.N, s.K, s.count, std::string(s.name) == "hc_down_inj" ? ", hc_down_fused, hc_down_q8w" : "");
  std::printf("hc_decode  %-20s scatter + per-stream RMSNorm, staged in 8 bits, 4 x 2048\n", "hc_scatter_rmsnorm");
  std::printf("hc_decode  %-20s the same after a MoE: 8 experts' rows weighted + the gated shared expert's\n",
              "hc_moe_scatter_rmsnorm");
  std::printf("hc_decode  %-20s Q8_0 down | inject 260x8192 + SiLU\n", "hc_down_silu_q8");
  std::printf("hc_decode  %-20s Q8_0 up 8192x256 + sigmoid mix, next input staged in 8 bits\n", "hc_up_mix_q8");
  std::printf("hc_decode  %-20s the three back to back, x80 a token\n", "hc_full_block");
  std::printf("hc_prefill %-20s up 8192x256 + mix: unfused, fused_norm, fused_inv, i8_row_w, i8_row_q8w (> 16 rows)\n",
              "hc_up_mix");
  std::printf("hc_prefill %-20s norm + down's 8-bit input + up + mix: unfused, fused, x80 a pass\n", "hc_block");
  std::printf("router     %-20s linear_f32 + moe_route, 256 experts over 2048 (<= 16 rows)\n", "route_round");
  std::printf("router     %-20s linear_f32_pass + moe_route\n", "route_pass");
  std::printf("router     %-20s bf16 gemm + moe_route (> 16 rows)\n", "route_gemm");
  std::printf("router     %-20s router_f32 + moe_route_counted, histogram and tasks (<= 16 rows)\n", "route_group");
  std::printf("router     %-20s moe_route_counted alone (<= 16 rows)\n", "route_counted");
  std::printf("experts    %-20s moe_gate_up with out_q8 on a call's tasks (2..16 rows; --routes FILE)\n", "gate_up");
  std::printf("experts    %-20s moe_down on gate_up's activations\n", "down");
  std::printf("experts    %-20s moe_route_counted, gate_up and down as a round launches them\n", "chain");
}

}  // namespace

int flyx::bench::bench_qwen4(int argc, char** argv) {
  Args a;
  bool rows_given = false;
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
    if (k == "--list") {
      list_ops();
      return 0;
    }
    if (!v || (k != "--ops" && k != "--rows" && k != "--reps" && k != "--routes")) {
      std::fprintf(stderr, "usage: cuda_bench qwen4 [--ops a,b] [--rows r,r] [--reps N] [--routes FILE] [--list]\n");
      return 2;
    }
    ++i;
    if (k == "--routes") a.routes = v;
    else if (k == "--ops") a.ops = items(v);
    else if (k == "--rows") {
      a.rows = ints(v);
      rows_given = true;
    } else a.reps = std::max(3, std::atoi(v));
  }
  const std::vector<std::string> known = {"q8_prefill", "hc_decode", "hc_prefill", "router", "hc_scatter_rmsnorm",
                                          "hc_moe_scatter_rmsnorm", "hc_down_silu_q8", "hc_up_mix_q8",
                                          "hc_full_block", "hc_up_mix", "hc_block", "route_round", "route_pass",
                                          "route_gemm", "route_group", "route_counted", "experts", "gate_up", "down",
                                          "chain"};
  for (const std::string& want : a.ops) {
    const bool shape = std::any_of(std::begin(kQ8Shapes), std::end(kQ8Shapes),
                                   [&](const Q8Shape& s) { return want == s.name; });
    if (!shape && std::find(known.begin(), known.end(), want) == known.end()) {
      std::fprintf(stderr, "cuda_bench qwen4: no op named %s (--list)\n", want.c_str());
      return 2;
    }
  }
  if (rows_given) {
    std::sort(a.rows.begin(), a.rows.end());
    a.rows.erase(std::unique(a.rows.begin(), a.rows.end()), a.rows.end());
    a.rows.erase(std::remove_if(a.rows.begin(), a.rows.end(), [](int r) { return r < 1 || r > 32768; }),
                 a.rows.end());
    if (a.rows.empty()) {
      std::fprintf(stderr, "cuda_bench qwen4: --rows takes 1..32768\n");
      return 2;
    }
  }
  {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::fprintf(stderr, "%s, %d SMs, L2 %d MB, sm_%d%d; tuning %d, q8_tma %d\n", p.name, p.multiProcessorCount,
                 p.l2CacheSize >> 20, p.major, p.minor, g_bench_opts.tuning,
                 int(g_bench_opts.q8_tma));
  }
  blocks_init();
  print_header();
  Args q8 = a, hc = a, hcp = a, rt = a, ex = a;
  if (!rows_given) {
    q8.rows = {256, 512, 1024, 2048, 4096, 8192, 16384};
    hc.rows = {1, 2, 4, 8, 16};
    hcp.rows = {1024, 4096, 8192};
    rt.rows = {1, 4, 8, 1024, 4096, 8192};
    ex.rows = {2, 3, 4, 5, 6, 7, 8, 16};
  }
  bench_q8_prefill(q8);
  bench_hc_decode(hc);
  bench_hc_prefill(hcp);
  bench_router(rt);
  bench_route_rounds(rt);
  bench_experts(ex);
  return 0;
}
