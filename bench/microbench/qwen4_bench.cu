// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B NVFP4's dense hotspots outside the routed experts, each at its shape and called as the backend's
// regions call it (regions/layers.cpp), over a sweep of row counts:
//
//   cuda_bench qwen4 [--ops a,b,...] [--rows r,r,...] [--reps N] [--list]
//
// --ops takes groups (q8_prefill, hc_decode, hc_prefill, router) or the ops in them (--list); every op when left out.
//   q8_prefill  the seven Q8_0 dense projections of a prompt pass (inputs staged once in 8 bits, blocks_stage(..., true))
//               on each kernel that can run them: blocks_q8 (k_gemm_blocks_q8 in the table's configuration, q8_tma
//               off: the reference bits), q8_pass (gemm_q8_0_pass, called directly wherever K % 64 == 0, also under
//               the 1,024 columns gemm_q8_0_pass_takes asks for), q8_tma (gemm_q8_0_tma, called directly),
//               dispatch (gemm_blocks_staged with the engine's options: what a pass takes on this GPU), and
//               q8_tma64 / q8_tma128 (gemm_q8_0_tma on that tile whatever its wave estimate picks).  Rows > 16.
//   hc_decode   a Hyper-Connection block of a round (4 streams of 2048, rank 256, Q8_0 weights): hc_scatter_rmsnorm
//               (scatter, staged in 8 bits), hc_down_silu_q8 (the stacked 260 x 8192 down | inject), hc_up_mix_q8
//               (8192 x 256, the next input staged in 8 bits) and the three back to back.  Rows 1..16.
//   hc_prefill  a Hyper-Connection block of a prompt pass (the same shapes), unfused (the layer's path off sm_120a:
//               hc_scatter_rmsnorm into hc_norm, gemm_q8_0_tma into the [rows][8192] gains, hc_rows) against fused
//               (gemm_q8_0_tma_hc_mix reading hc_norm, or recomputing it from wide and inv_rms): hc_up_mix the up
//               projection and mix alone (the act staged once), hc_block also the norm and its staging in 8 bits for
//               the down projection (unfused: hc_norm then blocks_stage of it; fused: staged by the norm, no hc_norm),
//               the down GEMM itself left out (the same in both).  Rows > 16; bits against unfused.
//   router      the 256-expert router over 2048 (bf16 weights, softmax, top 8, weights normalized): route_round
//               (linear_f32 + moe_route, rows <= 16: a round's), route_pass (linear_f32_pass + moe_route),
//               route_gemm (the bf16 GEMM + moe_route, rows > 16: a pass's, moe_route_pass takes 128 experts at most).
//
// CSV on stdout: group,op,path,rows,us_median,us_mean,us_min,us_max,calls_a_sample,samples,tflops,gbps,model_ms,
// speedup_vs_pass,fnv1a,bits.  A sample is enough calls back to back to last 0.3 ms (one at least), three calls first,
// timed by events; --reps samples (10).  Weights (and the HC blocks' activations) come from copies in turn, 128 MiB of
// them at least, so a call reads them from DRAM as a layer visit does.  gbps: the bytes a call must move at least
// (weights, its rows in and out) over its median; model_ms: the median times the op's calls a token or pass in the
// model (q8_prefill: its layers; hc_decode: 80 blocks; router: 40 layers).  fnv1a: FNV-1a of the outputs of one call
// on the first copy; bits: against the op's reference path at those rows (q8_prefill: blocks_q8, which every other
// path must match bit for bit; router: route_round at <= 16 rows, route_pass beyond, which give other bits by design,
// numerics.md K, so there `differs` says only that their experts or weights differ somewhere).  speedup_vs_pass:
// q8_pass's median over this path's (hc_prefill: unfused's).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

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

struct Mem {
  std::vector<void*> dev;
  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    dev.push_back(p);
    return static_cast<T*>(p);
  }
  float* floats(size_t n, uint32_t seed, float lo, float span) {
    float* p = alloc<float>(n);
    k_fill_f<<<256, 256>>>(p, n, seed, lo, span);
    return p;
  }
  bf16* bf16s(size_t n, uint32_t seed, float lo, float span) {
    bf16* p = alloc<bf16>(n);
    k_fill_bf16<<<256, 256>>>(p, n, seed, lo, span);
    return p;
  }
  ~Mem() {
    for (void* p : dev) cudaFree(p);
  }
};

// Bytes of a Q8_0 matrix [N][K] (34 a block of 32).
size_t q8_bytes(int N, int K) {
  const BlockLayout l = blocks_layout(FLYX_DT_GGML_Q8_0);
  return size_t(N) * K / l.values * (l.stride + 2 * l.scales);
}

// A Q8_0 matrix [N][K] of random codes and scales, read with 8-bit inputs.
BlockMat q8_matrix(Mem& mem, int N, int K, uint32_t seed) {
  const BlockLayout l = blocks_layout(FLYX_DT_GGML_Q8_0);
  const size_t blocks = size_t(N) * K / l.values;
  uint8_t* data = mem.alloc<uint8_t>(blocks * l.stride);
  uint16_t* scales = mem.alloc<uint16_t>(blocks * l.scales);
  k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + seed, 0, 0);
  k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + seed);
  BlockMat m{data, scales, FLYX_DT_GGML_Q8_0, N};
  m.q8 = true;
  return m;
}

// Copies of `bytes` each, enough of them to leave L2 (2 at least, 64 at most).
int copies_for(size_t bytes) {
  return int(std::clamp<size_t>((kFlushBytes + bytes - 1) / std::max<size_t>(bytes, 1) + 1, 2, 64));
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
template <class T>
uint64_t device_fnv1a(const T* d, size_t n, cudaStream_t st, uint64_t h = 1469598103934665603ull) {
  std::vector<T> v(n);
  CK(cudaStreamSynchronize(st));
  CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return fnv1a(v.data(), n * sizeof(T), h);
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
    cudaGraph_t g = nullptr;
    cudaGraphExec_t gx = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < calls; ++i) f();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g));
    for (int i = 0; i < 2; ++i) CK(cudaGraphLaunch(gx, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < reps; ++i) {
      CK(cudaEventRecord(a, st));
      CK(cudaGraphLaunch(gx, st));
      CK(cudaEventRecord(b, st));
      CK(cudaEventSynchronize(b));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, b));
      v.push_back(double(ms) * 1e3 / calls);
    }
    CK(cudaGraphExecDestroy(gx));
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
  Mem mem;
  KernelOptions opt;
  Scratch scratch;
  cudaStream_t st = nullptr;
  Bench(const KernelOptions& base, int rows, int k_max) : opt(base) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int r = std::max(rows, FLYX_MAX_ROWS);
    const size_t bytes = scratch_bytes(r, k_max);
    scratch = scratch_in(mem.alloc<uint8_t>(bytes), bytes, r, k_max);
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

void bench_q8_prefill(const Args& a, const KernelOptions& base) {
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
    Bench b(base, most, sh.K);
    KernelOptions blocks_opt = b.opt;
    blocks_opt.q8_tma = false;  // launch_q8 tries the TMA kernel first otherwise
    const size_t wbytes = q8_bytes(sh.N, sh.K);
    std::vector<BlockMat> w;
    for (int c = 0, n = copies_for(wbytes); c < n; ++c) w.push_back(q8_matrix(b.mem, sh.N, sh.K, uint32_t(c)));
    float* x = b.mem.floats(size_t(most) * sh.K, 31u, -1.f, 2.f);
    float* y = b.mem.alloc<float>(size_t(most) * sh.N);
    const int runs = gemm_blocks_q8_runs(b.opt.tuning, sh.N, sh.K);
    CK(cudaDeviceSynchronize());

    struct Path {
      const char* name;
      std::function<bool(const BlockMat&, int)> run;  // false: it does not take this shape (nothing launched)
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
        if (!p.run(w[0], R)) {
          std::fprintf(stderr, "qwen4 q8_prefill: %s does not take %s (%d x %d) at %d rows\n", p.name, sh.name, sh.N,
                       sh.K, R);
          continue;
        }
        CK(cudaGetLastError());
        Row r{"q8_prefill", sh.name, p.name, R};
        r.fnv = device_fnv1a(y, size_t(R) * sh.N, b.st);
        if (!ref) ref = r.fnv;
        r.bits = r.fnv == ref ? (out.empty() ? "ref" : "same") : "DIFF";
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

// A HC block's buffers: its two Q8_0 matrices and its rows (sized for 16), one set of each copy.
struct HcSet {
  BlockMat down, up;  // [rank + streams][wide] (down | inject), [wide][rank]
  float *x_scat, *inject, *wide, *norm_w, *hc_norm, *act, *x_out;
};
// Bytes of a HC block's Q8_0 weights: 4,491,264.
size_t hc_weight_bytes() { return q8_bytes(kRank + kStreams, kWide) + q8_bytes(kWide, kRank); }

void bench_hc_decode(const Args& a, const KernelOptions& base) {
  const std::vector<std::string> ops = {"hc_scatter_rmsnorm", "hc_down_silu_q8", "hc_up_mix_q8", "hc_full_block"};
  if (!a.wants_group("hc_decode", ops)) return;
  std::vector<int> rows;
  for (int r : a.rows)
    if (r >= 1 && r <= FLYX_MAX_ROWS) rows.push_back(r);
    else std::fprintf(stderr, "qwen4 hc_decode: %d rows skipped (a round's: 1..%d)\n", r, FLYX_MAX_ROWS);
  if (rows.empty()) return;
  constexpr int most = FLYX_MAX_ROWS;
  const size_t act_bytes = sizeof(float) * size_t(most) * (H + kStreams + kWide + kWide + kRank + H) + 4 * kWide;
  const int n = copies_for(hc_weight_bytes() + act_bytes);
  for (const std::string& op : ops) {
    if (!a.wants("hc_decode", op)) continue;
    Bench b(base, most, kWide);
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
      s.x_out = b.mem.alloc<float>(size_t(most) * H);
      sets.push_back(s);
    }
    CK(cudaDeviceSynchronize());
    const Launch L = b.launch();
    auto scatter = [&](const HcSet& s, int R) {
      hc_scatter_rmsnorm(s.x_scat, s.inject, s.wide, nullptr, s.norm_w, 0.f, kEps, s.hc_norm, R, kStreams, H, L, true,
                         true);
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
    const double scat_rows = 4.0 * (H + kStreams + 2 * kWide + kWide) + kWide * (1.0 + 4.0 / 32 + 4.0 / 32);
    const double down_rows = kWide * (1.0 + 4.0 / 32) + 4.0 * (kRank + kStreams);
    const double up_rows = 4.0 * (kRank + kWide + H) + H * (1.0 + 4.0 / 32);
    if (op == "hc_scatter_rmsnorm") {
      run = scatter;
      moved = [&](int R) { return 4.0 * kWide + R * scat_rows; };
    } else if (op == "hc_down_silu_q8") {
      run = down;
      moved = [&](int R) { return double(q8_bytes(kRank + kStreams, kWide)) + R * down_rows; };
    } else if (op == "hc_up_mix_q8") {
      run = up;
      moved = [&](int R) { return double(q8_bytes(kWide, kRank)) + R * up_rows; };
    } else {
      run = [&](const HcSet& s, int R) {
        scatter(s, R);
        down(s, R);
        up(s, R);
      };
      moved = [](int) { return double(hc_weight_bytes()); };  // the block's weights alone, the bound a round is held to
    }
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
      r.model_ms = r.s.med * kHcBlocks / 1e3;
      print(r);
    }
  }
}

// ---- hc_prefill ---------------------------------------------------------------------------------------------------

void bench_hc_prefill(const Args& a, const KernelOptions& base) {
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
    Bench b(base, most, kWide);
    std::vector<BlockMat> up;
    for (int c = 0, n = copies_for(q8_bytes(kWide, kRank)); c < n; ++c)
      up.push_back(q8_matrix(b.mem, kWide, kRank, 2u * c + 1));
    float* wide = b.mem.floats(size_t(most) * kWide, 41u, -1.f, 2.f);
    float* norm_w = b.mem.floats(kWide, 43u, 0.5f, 1.f);
    float* act = b.mem.floats(size_t(most) * kRank, 53u, -1.f, 2.f);
    float* hc_norm = b.mem.alloc<float>(size_t(most) * kWide);
    float* inv = b.mem.alloc<float>(size_t(most) * kStreams);
    float* gains = b.mem.alloc<float>(size_t(most) * kWide);
    float* x = b.mem.alloc<float>(size_t(most) * H);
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
        r.fnv = device_fnv1a(x, size_t(R) * H, b.st);
        if (!ref) ref = r.fnv;
        r.bits = r.fnv == ref ? (out.empty() ? "ref" : "same") : "DIFF";
        r.s = time_op([&] { p.run(up[at++ % up.size()], R); }, b.st, a.reps);
        CK(cudaGetLastError());
        r.tflops = 2.0 * R * kWide * kRank / r.s.med / 1e6;
        r.gbps = (double(q8_bytes(kWide, kRank)) + R * p.moved_rows) / r.s.med / 1e3;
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

void bench_router(const Args& a, const KernelOptions& base) {
  const std::vector<std::string> ops = {"route_round", "route_pass", "route_gemm"};
  if (!a.wants_group("router", ops)) return;
  const int most = a.rows.back();
  Bench b(base, most, H);
  std::vector<bf16*> w;
  for (int c = 0, n = copies_for(size_t(kExperts) * H * 2); c < n; ++c)
    w.push_back(b.mem.bf16s(size_t(kExperts) * H, 12u + c, -0.1f, 0.2f));
  float* x = b.mem.floats(size_t(most) * H, 11u, -2.f, 4.f);
  float* logits = b.mem.alloc<float>(size_t(most) * kExperts);
  int* idx = b.mem.alloc<int>(size_t(most) * kTopK);
  float* ew = b.mem.alloc<float>(size_t(most) * kTopK);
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
         linear_f32(x, H, RoundWeight{nullptr, W}, kExperts, H, logits, kExperts, R, false, b.st);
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
      if (R < 1 || (R <= FLYX_MAX_ROWS ? !p.round : !p.pass)) continue;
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
      Row r{"router", p.name, "linear+moe_route", R};
      p.logits(w[0], R);
      route(R);
      r.fnv = device_fnv1a(ew, size_t(R) * kTopK, b.st, device_fnv1a(idx, size_t(R) * kTopK, b.st));
      if (std::string(p.name) == ref_name) r.bits = "ref";
      else {
        for (const Path& q : paths)
          if (std::string(q.name) == ref_name) q.logits(w[0], R);
        route(R);
        const uint64_t ref = device_fnv1a(ew, size_t(R) * kTopK, b.st, device_fnv1a(idx, size_t(R) * kTopK, b.st));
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

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i <= s.size()) {
    const size_t j = std::min(s.find(',', i), s.size());
    if (j > i) out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

void list_ops() {
  for (const Q8Shape& s : kQ8Shapes)
    std::printf("q8_prefill %-20s Q8_0 %dx%d, x%d (blocks_q8, q8_pass, q8_tma, dispatch)\n", s.name, s.N, s.K,
                s.count);
  std::printf("hc_decode  %-20s scatter + per-stream RMSNorm, staged in 8 bits, 4 x 2048\n", "hc_scatter_rmsnorm");
  std::printf("hc_decode  %-20s Q8_0 down | inject 260x8192 + SiLU\n", "hc_down_silu_q8");
  std::printf("hc_decode  %-20s Q8_0 up 8192x256 + sigmoid mix, next input staged in 8 bits\n", "hc_up_mix_q8");
  std::printf("hc_decode  %-20s the three back to back, x80 a token\n", "hc_full_block");
  std::printf("hc_prefill %-20s up 8192x256 + mix: unfused, fused_norm, fused_inv (> 16 rows)\n", "hc_up_mix");
  std::printf("hc_prefill %-20s norm + down's 8-bit input + up + mix: unfused, fused, x80 a pass\n", "hc_block");
  std::printf("router     %-20s linear_f32 + moe_route, 256 experts over 2048 (<= 16 rows)\n", "route_round");
  std::printf("router     %-20s linear_f32_pass + moe_route\n", "route_pass");
  std::printf("router     %-20s bf16 gemm + moe_route (> 16 rows)\n", "route_gemm");
}

}  // namespace

int bench_qwen4(int argc, char** argv, const KernelOptions& base) {
  Args a;
  bool rows_given = false;
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
    if (k == "--list") {
      list_ops();
      return 0;
    }
    if (!v || (k != "--ops" && k != "--rows" && k != "--reps")) {
      std::fprintf(stderr, "usage: cuda_bench qwen4 [--ops a,b] [--rows r,r] [--reps N] [--list]\n");
      return 2;
    }
    ++i;
    if (k == "--ops") a.ops = split(v);
    else if (k == "--rows") {
      for (const auto& r : split(v)) a.rows.push_back(std::atoi(r.c_str()));
      rows_given = true;
    } else a.reps = std::max(3, std::atoi(v));
  }
  const std::vector<std::string> known = {"q8_prefill", "hc_decode", "hc_prefill", "router", "hc_scatter_rmsnorm",
                                          "hc_down_silu_q8", "hc_up_mix_q8", "hc_full_block", "hc_up_mix", "hc_block",
                                          "route_round", "route_pass", "route_gemm"};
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
                 p.l2CacheSize >> 20, p.major, p.minor, base.tuning, int(base.q8_tma));
  }
  blocks_init();
  print_header();
  Args q8 = a, hc = a, hcp = a, rt = a;
  if (!rows_given) {
    q8.rows = {256, 512, 1024, 2048, 4096, 8192, 16384};
    hc.rows = {1, 2, 4, 8, 16};
    hcp.rows = {1024, 4096, 8192};
    rt.rows = {1, 4, 8, 1024, 4096, 8192};
  }
  bench_q8_prefill(q8, base);
  bench_hc_decode(hc, base);
  bench_hc_prefill(hcp, base);
  bench_router(rt, base);
  return 0;
}
