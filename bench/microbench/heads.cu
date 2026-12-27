// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafts' heads and the choice of a round's tokens.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// The drafts' two-stage head on Qwen3.5's head shape: the 1-bit rough GEMM and the whole draft_pick, against the NVFP4
// head GEMM they replace; us.
void bench_pick() {
  header();
  const int N = 248320, K = 2560;
  Buffers mem;
  bf16* w = mem.bf16s(size_t(N) * K, 101u, -0.05f, 0.1f);
  SignHead h;
  h.bits = mem.alloc<uint32_t>(sign_head_bytes(N, K) / sizeof(uint32_t));
  h.scales = mem.alloc<bf16>(sign_head_bytes(N, K) / sizeof(bf16));
  make_sign_head(w, N, K, &h, 0);
  uint8_t* q = mem.alloc<uint8_t>(size_t(N) * K / 2);
  uint8_t* s = mem.alloc<uint8_t>(size_t(N) * K / 16);
  float* rs = mem.alloc<float>(size_t(N));
  quantize_nvfp4(w, N, K, q, s, rs, 0);
  float* x = mem.floats(size_t(16) * K, 7u, -1.f, 2.f);
  float* rough = mem.alloc<float>(size_t(16) * N);
  int* idx = mem.alloc<int>(16 * 16);
  float* val = mem.alloc<float>(16 * 16);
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
    h2.bits = reinterpret_cast<uint32_t*>(mem.floats(sign_head_bytes(N, K2) / 4, 11u, -1.f, 2.f));
    h2.scales = mem.bf16s(sign_head_bytes(N, K2) / 2, 13u, 0.f, 0.01f);
    float* x2 = mem.floats(size_t(16) * K2, 7u, -1.f, 2.f);
    std::printf("1-bit rough GEMM %d x %d, us:", N, K2);
    for (int rows : {1, 3, 7, 15})
      std::printf(" %d rows %.1f%s", rows,
                  1e3 * time_ms([&] { gemm_sign_rough(x2, K2, h2, N, K2, rough, N, rows, BL(0)); }, 20),
                  rows == 15 ? "\n" : ",");
  }
}

// The drafts' exact candidate scores on a packed head (dots_blocks, draft_pick_blocks' second stage): the 27B's
// Q4_K head (248320 x 5120), 512 candidates a row at random, rows 1 and 7 (an MTP draft; a DFlash2 block's); us.
void bench_dots() {
  header();
  const int N = 248320, K = 5120, cap = kDraftCandCap;
  Buffers mem;
  const std::vector<BlockMat> w = block_copies(mem, FLYX_DT_GGML_Q4_K, N, K);
  const size_t ld = 3 * cap;
  std::vector<int> buf(16 * ld, 0);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < cap; ++c) buf[r * ld + c] = int((uint32_t(r * 7919 + c) * 2654435761u) % uint32_t(N));
    buf[r * ld + 2 * cap] = cap;
  }
  int* dbuf = mem.copy(buf);
  float* x = mem.floats(size_t(16) * K, 7u, -1.f, 2.f);
  std::printf("dots_blocks, the 27B's Q4_K head, %d candidates a row, us:", cap);
  for (int rows : {1, 7}) {
    const double ms = time_ms([&] { dots_blocks(w[0], K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap),
                                                ld, cap, x, K, rows, 0); }, 20);
    std::printf(" %d rows %.1f%s", rows, ms * 1e3, rows == 7 ? "\n" : ",");
  }
}

// A round's tokens chosen on the GPU (choose_rows), greedy and sampled, us a graph replay by row count:
//   cuda_bench sample [V]   (a vocabulary of 248320 by default)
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
  Buffers mem;
  float* d_logits = mem.copy(h_logits);
  float* d_cz = mem.alloc<float>(size_t(max_rows) * V);
  int* d_ci = mem.alloc<int>(size_t(max_rows) * V);
  float* d_sv = mem.alloc<float>(size_t(max_rows) * chunks);
  int* d_si = mem.alloc<int>(size_t(max_rows) * chunks);
  int* d_out = mem.alloc<int>(max_rows);
  DevParams* d_P = mem.alloc<DevParams>(1);
  DevGen* d_G = mem.alloc<DevGen>(1);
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
      const double us = graph_us(st, [&] {
        choose_rows(d_logits, V, V, nr, d_P, 1, d_G, nullptr, d_cz, d_ci, d_sv, d_si, d_out, st);
      }, 50);
      std::printf(" %7.1f us", us);
    }
    std::printf("\n");
  }
  CK(cudaStreamDestroy(st));
}

// A drafted round's choice on a Q8_0 head held as planes, the round graph's (up to kHeadScreenRows rows
// head_screen_pick with the request and choose_rows told so; past them the planes' GEMM and choose_rows), against the
// head's GEMM and choose_rows it stands for, for a greedy request (the screen chooses) and a sampled one (the planes'
// GEMM and choose_rows); the planes' GEMM against the file layout's, and the candidates' dots of a draft pick on each;
// us a graph replay by row count.  Then a wide round's GEMM (Launch::round_rows, up to FLYX_MAX_WIDE_ROWS rows): the
// file layout's kRoundWideRows rows a launch against the planes' 16 and kRoundWideRows, and whether all three gave
// the same bits.  The head: random codes and scales but row r's token r N / 16 + 7, its inputs' own codes (126 x /
// the group's largest |x|) at scale 1/16, the largest logit by far, as a trained head's argmax stands out of its
// bounds.
//   cuda_bench screen [NxK]   (Qwen4's head, 248320 x 2048, by default)
void bench_screen(int argc, char** argv) {
  int N = 248320, K = 2048;
  if (argc > 2 && std::sscanf(argv[2], "%dx%d", &N, &K) != 2) N = 0;
  if (N < 16 * 64 || !head_planes_fit(FLYX_DT_GGML_Q8_0, K)) {
    std::printf("usage: cuda_bench screen [NxK]  (N >= 1024, K a multiple of 32 up to %d)\n", kHeadPlanesMostK);
    std::exit(2);
  }
  header();
  blocks_init();  // the block tables, before a capture
  const int most = FLYX_MAX_ROWS, wide = FLYX_MAX_WIDE_ROWS, units = K / 32;
  const int chunks = (N + kHeadPickChunk - 1) / kHeadPickChunk;
  Buffers mem;
  const Scratch scratch = round_scratch(mem, size_t(wide) * K, K);
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  const Launch L{st, &scratch, &g_bench_opts};
  std::vector<float> hx(size_t(wide) * K);
  uint32_t h = 7u;
  for (float& v : hx) {  // in [-1, 1)
    h = h * 1664525u + 1013904223u;
    v = float(h >> 8) * (2.f / 16777216.f) - 1.f;
  }
  float* x = mem.copy(hx);
  BlockMat W = block_matrix(mem, FLYX_DT_GGML_Q8_0, N, K, 0);
  W.q8 = true;
  std::vector<uint8_t> codes(size_t(units) * 32);
  const std::vector<uint16_t> sixteenth(size_t(units), uint16_t(0x2C00u));
  for (int r = 0; r < most; ++r) {
    const size_t t = size_t(r) * (N / most) + 7;
    for (int u = 0; u < units; ++u) {
      float amax = 0.f;
      for (int e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(hx[size_t(r) * K + 32 * u + e]));
      for (int e = 0; e < 32; ++e)
        codes[size_t(u) * 32 + e] = uint8_t(int8_t(std::lrint(126.f * hx[size_t(r) * K + 32 * u + e] / amax)));
    }
    CK(cudaMemcpy(const_cast<uint8_t*>(W.data) + t * codes.size(), codes.data(), codes.size(), cudaMemcpyDefault));
    CK(cudaMemcpy(const_cast<uint16_t*>(W.scales) + t * units, sixteenth.data(), units * 2, cudaMemcpyDefault));
  }
  BlockMat P = W;
  {
    std::vector<uint8_t> payload(size_t(N) * K);
    CK(cudaMemcpy(payload.data(), W.data, payload.size(), cudaMemcpyDeviceToHost));
    head_planes_pack(payload.data(), size_t(N), units);
    P.data = mem.copy(payload);
    P.planes = true;
  }
  float* y = mem.alloc<float>(size_t(wide) * N);
  float* cz = mem.alloc<float>(size_t(most) * N);
  int* ci = mem.alloc<int>(size_t(most) * N);
  float* sv = mem.alloc<float>(size_t(most) * chunks);
  int* si = mem.alloc<int>(size_t(most) * chunks);
  int* want = mem.alloc<int>(most);
  HeadPick pick;
  pick.bounds = mem.alloc<float>(size_t(most) * head_screen_parts(N));
  pick.part_v = mem.alloc<float>(size_t(most) * chunks);
  pick.part_i = mem.alloc<int>(size_t(most) * chunks);
  pick.choice = mem.alloc<int>(most);
  int* sampled_want = mem.alloc<int>(most);
  DevParams* dP = mem.zeroed<DevParams>(1);
  DevGen* dG = mem.zeroed<DevGen>(1);  // temperature 0: greedy
  std::vector<DevGen> sampling(1, DevGen{});
  sampling[0].temperature = 0.8f;
  sampling[0].top_p = 0.9f;
  sampling[0].seed = 4242;
  DevGen* dS = mem.copy(sampling);
  const int cap = kDraftCandCap;
  const size_t ld = 3 * cap;
  std::vector<int> buf(size_t(most) * ld, 0);
  for (int r = 0; r < most; ++r) {
    for (int c = 0; c < cap; ++c) buf[size_t(r) * ld + c] = int((uint32_t(r * 7919 + c) * 2654435761u) % uint32_t(N));
    buf[size_t(r) * ld + 2 * cap] = cap;
  }
  int* dbuf = mem.copy(buf);
  std::printf("Q8_0 head %d x %d, us a graph: greedy GEMM + choose_rows | the planes' round graph (head_screen_pick "
              "up to %d rows); sampled (temperature 0.8, top_p 0.9) the same two | GEMM | GEMM on the planes | "
              "dots_blocks of %d candidates | on the planes; tokens greedy, sampled\n", N, K, kHeadScreenRows, cap);
  for (int rows : {1, 2, 3, 4, 6, 8, 12, 16}) {
    blocks_stage(x, K, K, rows, L, true);
    // The head as a round graph runs it for a request G: the file layout's, and the planes' (the engine's head():
    // the screen with G and choose_rows told so up to kHeadScreenRows rows).
    const auto file_round = [&](const DevGen* G, int* out) {
      gemm_blocks_staged(W, K, y, N, rows, false, L);
      choose_rows(y, N, N, rows, dP, 1, G, nullptr, cz, ci, sv, si, out, st);
    };
    const auto planes_round = [&](const DevGen* G) {
      if (rows <= kHeadScreenRows) {
        HeadPick with = pick;
        with.G = G;
        head_screen_pick(P, K, N, rows, y, N, with, L);
        choose_rows(y, N, N, rows, dP, 1, G, nullptr, cz, ci, sv, si, pick.choice, st, nullptr, 0, ChooseBy::either,
                    true);
      } else {
        gemm_blocks_staged(P, K, y, N, rows, false, L);
        choose_rows(y, N, N, rows, dP, 1, G, nullptr, cz, ci, sv, si, pick.choice, st);
      }
    };
    const auto full_body = [&] { file_round(dG, want); };
    const auto screen_body = [&] { planes_round(dG); };
    const auto full_sampled_body = [&] { file_round(dS, sampled_want); };
    const auto screen_sampled_body = [&] { planes_round(dS); };
    const auto gemm_body = [&] { gemm_blocks_staged(W, K, y, N, rows, false, L); };
    const auto planes_body = [&] { gemm_blocks_staged(P, K, y, N, rows, false, L); };
    const auto dots_body = [&] {
      dots_blocks(W, K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap), ld, cap, x, K, rows, st, &L);
    };
    const auto dots_planes_body = [&] {
      dots_blocks(P, K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap), ld, cap, x, K, rows, st, &L);
    };
    // Each body once outside a capture first: whatever a launcher sets up on first use is set up.
    full_body(), screen_body(), full_sampled_body(), screen_sampled_body(), gemm_body(), planes_body(), dots_body(),
        dots_planes_body();
    CK(cudaStreamSynchronize(st));
    const double full = graph_us(st, full_body, 50);
    const double screen = graph_us(st, screen_body, 50);
    std::vector<int> a(rows), b(rows), c(rows), d(rows);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(a.data(), want, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), pick.choice, b.size() * 4, cudaMemcpyDeviceToHost));
    const double full_sampled = graph_us(st, full_sampled_body, 50);
    const double screen_sampled = graph_us(st, screen_sampled_body, 50);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(c.data(), sampled_want, c.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(d.data(), pick.choice, d.size() * 4, cudaMemcpyDeviceToHost));
    const double gemm = graph_us(st, gemm_body, 50);
    const double planes = graph_us(st, planes_body, 50);
    const double dots = graph_us(st, dots_body, 50);
    const double dots_planes = graph_us(st, dots_planes_body, 50);
    std::printf("  rows %2d: %7.1f | %7.1f; %7.1f | %7.1f | %7.1f | %7.1f | %6.1f | %6.1f; %s, %s\n", rows, full,
                screen, full_sampled, screen_sampled, gemm, planes, dots, dots_planes,
                a == b ? "the same" : "DIFFERENT", c == d ? "the same" : "DIFFERENT");
  }
  // A wide round's GEMM: launches of 16 rows (option round_wide=16) and of kRoundWideRows.
  KernelOptions strips = g_bench_opts, at_once = g_bench_opts;
  strips.round_wide = 16;
  at_once.round_wide = kRoundWideRows;
  Launch LS{st, &scratch, &strips}, LW{st, &scratch, &at_once};
  LS.round_rows = LW.round_rows = true;
  std::printf("a wide round's GEMM, us a graph: the file layout's, %d rows a launch | on the planes 16 rows a launch "
              "| %d rows a launch; outputs\n", kRoundWideRows, kRoundWideRows);
  for (int rows : {24, 32, 48, 64}) {
    if (rows > wide) continue;
    blocks_stage(x, K, K, rows, LW, true);
    // the file layout's, the planes' 16 rows a launch, the planes' kRoundWideRows
    const BlockMat* head[3] = {&W, &P, &P};
    const Launch* on[3] = {&LW, &LS, &LW};
    uint64_t sums[3];
    double us[3];
    for (int i = 0; i < 3; ++i) {
      const auto body = [&] { gemm_blocks_staged(*head[i], K, y, N, rows, false, *on[i]); };
      body();
      sums[i] = device_fnv1a(y, size_t(rows) * N);
      us[i] = graph_us(st, body, 50);
    }
    std::printf("  rows %2d: %7.1f | %7.1f | %7.1f; %s\n", rows, us[0], us[1], us[2],
                sums[0] == sums[1] && sums[0] == sums[2] ? "the same bits" : "DIFFERENT");
  }
  CK(cudaStreamDestroy(st));
}

}  // namespace

std::vector<Benchmark> head_benchmarks() {
  return {
      {"pick", "", "the drafts' two-stage head against the NVFP4 head", kScratch,
       [](int, char**) { return bench_pick(), 0; }},
      {"dots", "", "the drafts' exact candidate scores on a packed head", kScratch,
       [](int, char**) { return bench_dots(), 0; }},
      {"sample", "[V]", "choose_rows, greedy and sampled, by row count", kOwnMemory,
       [](int c, char** v) { return bench_sample(c, v), 0; }},
      {"screen", "[NxK]", "a drafted round's choice on a Q8_0 head held as planes against its GEMM and choice",
       kOwnMemory, [](int c, char** v) { return bench_screen(c, v), 0; }},
  };
}

}  // namespace flyx::bench
