// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: GGML block weights, packed: every type and kernel against their float64 values.
#include "tests/backends/cuda/op_test.cuh"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/gemm_internal.h"

#include <cstring>
#include <stdexcept>
#include <tuple>

namespace flyx::optest {

// ---- GGML block weights kept packed (gemm_blocks.cu) -------------------------------------------
const BlockType kBlockTypes[21] = {
    {FLYX_DT_GGML_Q4_0, "Q4_0", {0}},       {FLYX_DT_GGML_Q4_1, "Q4_1", {0, 2}},
    {FLYX_DT_GGML_Q5_0, "Q5_0", {0}},       {FLYX_DT_GGML_Q5_1, "Q5_1", {0, 2}},
    {FLYX_DT_GGML_Q8_0, "Q8_0", {0}},       {FLYX_DT_GGML_MXFP4, "MXFP4", {}},
    {FLYX_DT_GGML_Q2_0, "Q2_0", {0}},       {FLYX_DT_GGML_Q2_K, "Q2_K", {80, 82}},
    {FLYX_DT_GGML_Q3_K, "Q3_K", {108}},     {FLYX_DT_GGML_Q4_K, "Q4_K", {0, 2}},
    {FLYX_DT_GGML_Q5_K, "Q5_K", {0, 2}},    {FLYX_DT_GGML_Q6_K, "Q6_K", {208}},
    {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS", {0}}, {FLYX_DT_GGML_IQ2_XS, "IQ2_XS", {0}},
    {FLYX_DT_GGML_IQ2_S, "IQ2_S", {0}},     {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS", {0}},
    {FLYX_DT_GGML_IQ3_S, "IQ3_S", {0}},     {FLYX_DT_GGML_IQ1_S, "IQ1_S", {0}},
    {FLYX_DT_GGML_IQ1_M, "IQ1_M", {}},      {FLYX_DT_GGML_IQ4_NL, "IQ4_NL", {0}},
    {FLYX_DT_GGML_IQ4_XS, "IQ4_XS", {0}}};

const BlockType& block_type(int dtype) {
  for (const BlockType& bt : kBlockTypes)
    if (bt.dtype == dtype) return bt;
  std::printf("no block type %d in the tests' list\n", dtype);
  std::exit(2);
}

// n blocks as a file stores them: every payload bit random, the scales finite (1/128 to 1/8, both signs).
std::vector<uint8_t> random_blocks(const BlockType& bt, size_t n) {
  const size_t bytes = size_t(flyx_block_bytes(bt.dtype));
  std::vector<uint8_t> file(n * bytes);
  for (auto& b : file) b = uint8_t(rng());
  auto scale = [] { return uint16_t((rng() & 0x83FFu) | ((8u + rng() % 4u) << 10)); };
  for (size_t i = 0; i < n; ++i) {
    uint8_t* b = file.data() + i * bytes;
    for (int at : bt.scales_at) {
      const uint16_t h = scale();
      std::memcpy(b + at, &h, 2);
    }
    if (bt.dtype == FLYX_DT_GGML_IQ1_M) {  // its scale: the top nibbles of the four scale words
      const uint16_t h = scale();
      for (int j = 0; j < 4; ++j) b[49 + 2 * j] = uint8_t((b[49 + 2 * j] & 0x0F) | (((h >> (4 * j)) & 0xF) << 4));
    }
    if (bt.dtype == FLYX_DT_GGML_MXFP4) {  // E8M0 exponent: finite scales ~1/128..1/8 (e in 120..124)
      b[0] = uint8_t(120u + (rng() % 5u));
    }
  }
  return file;
}

// The file's blocks on the device as the kernels read them (scales null where the payload has them); host: in pinned,
// mapped host memory the kernels read over the bus, as the backend keeps an embedding no head reads (freed with
// cudaFreeHost).
BlockMat up_blocks(int dtype, const std::vector<uint8_t>& file, int rows, bool host) {
  const BlockLayout l = blocks_layout(dtype);
  const size_t n = file.size() / size_t(l.bytes);
  std::vector<uint8_t> payload(n * size_t(l.stride));
  std::vector<uint16_t> scales(n * size_t(l.scales));
  blocks_pack(dtype, file.data(), n, payload.data(), scales.data());
  std::vector<uint8_t> restored(file.size());
  blocks_unpack(dtype, payload.data(), scales.data(), n, restored.data());
  if (restored != file) throw std::runtime_error("expert eviction changed file blocks of dtype " + std::to_string(dtype));
  uint8_t* dp = nullptr;
  uint16_t* ds = nullptr;
  if (host) {  // the device's pointers (the host's are the same here: mapped, not write-combined)
    CK(cudaHostAlloc(&dp, payload.size(), cudaHostAllocMapped));
    void *d1 = nullptr, *d2 = nullptr;
    CK(cudaHostGetDevicePointer(&d1, dp, 0));
    if (!scales.empty()) {
      CK(cudaHostAlloc(&ds, scales.size() * 2, cudaHostAllocMapped));
      CK(cudaHostGetDevicePointer(&d2, ds, 0));
    }
    if (d1 != dp || d2 != ds) {
      std::printf("mapped host memory has other addresses on the device here\n");
      std::exit(2);
    }
  } else {
    dp = dev<uint8_t>(payload.size());
    if (!scales.empty()) ds = dev<uint16_t>(scales.size());
  }
  CK(cuda_copy(dp, payload.data(), payload.size(), cudaMemcpyDefault));
  if (ds) CK(cuda_copy(ds, scales.data(), scales.size() * 2, cudaMemcpyDefault));
  return {dp, ds, dtype, rows};
}

// Q5_0, Q4_0 and IQ4_NL weights on gemm_q8_0_pass's tiles (a GPU table's [[q5_0_pass]] / [[q4_0_pass]] /
// [[iq4_nl_pass]]): the float64 reference, and k_gemm_blocks_q8's bits from every configuration at the shape's runs of
// K and at three, written and onto y, with either hand-over of the stages, a bias in the epilogue or after it, the
// tiles in every order (the column tiles fastest, bands of 2 and of 3 tiles of rows: whole bands and a last one part
// full); a last tile of columns and of rows part full, an odd count of columns into rows of an odd ldy from a y off 8
// bytes, K of one span.  K past whole spans: Q4_0's last span of two blocks and of one (its 16-byte blocks are whole
// chunks), refused for Q5_0 and IQ4_NL.
void q5_0_pass_cases() {
  seed("q5_0_pass");
  std::vector<int> handovers{0};
  if (sm90_or_newer()) handovers.push_back(1);
  struct Case {
    int n, k, ldy, off, rows;
  };
  for (const int dtype : {int(FLYX_DT_GGML_Q5_0), int(FLYX_DT_GGML_Q4_0), int(FLYX_DT_GGML_IQ4_NL)}) {
    const BlockType& bt = block_type(dtype);
    const bool part_spans = dtype == FLYX_DT_GGML_Q4_0;
    std::vector<Case> cases{{1320, 2688, 1320, 0, 600}, {1031, 128, 1033, 1, 300}};
    if (part_spans) cases.insert(cases.end(), {{1160, 2112, 1160, 0, 300}, {1031, 416, 1033, 1, 200}});
    for (const Case& c : cases) {
    const auto file = random_blocks(bt, size_t(c.n) * c.k / 32);
    flyx_tensor_view view{};
    view.dtype = bt.dtype;
    view.ndim = 2;
    view.shape[0] = c.n;
    view.shape[1] = c.k;
    view.data = file.data();
    view.nbytes = file.size();
    BlockMat W = up_blocks(bt.dtype, file, c.n);
    W.q8 = true;
    const Vec x = randv(size_t(c.rows) * c.k);
    Vec want(size_t(c.rows) * c.n);
    ops::linear_a8(x.data(), c.rows, c.k, &view, c.n, want.data());
    const size_t span = size_t(c.rows) * c.ldy + c.off;
    const Vec y0 = randv(span);
    const std::vector<float> y0f(y0.begin(), y0.end());
    float *dx = up(x), *db = up(randv(size_t(c.n))), *buf = dev<float>(span), *y = buf + c.off;
    blocks_stage(dx, c.k, c.k, c.rows, TL, true);
    auto after = [&](auto&& gemm) {  // the whole buffer, the columns past N with it
      CK(cuda_copy(buf, y0f.data(), span * sizeof(float), cudaMemcpyHostToDevice));
      gemm();
      CK(cudaGetLastError());
      return down(buf, span);
    };
    const std::string tag = std::string(bt.name) + " pass tiles, " + std::to_string(c.rows) + " rows " +
                            std::to_string(c.n) + "x" + std::to_string(c.k);
    bool bits = true, biased = true, orders = true;
    for (const int runs : {0, 3})
      for (const bool acc : {false, true}) {
        const Vec ref = after([&] { gemm_q8_0_pass(W, c.k, y, c.ldy, c.rows, acc, TL, 0, runs, nullptr, 1); });
        if (!acc && !runs) {
          Vec got(want.size());
          for (int r = 0; r < c.rows; ++r)
            for (int i = 0; i < c.n; ++i) got[size_t(r) * c.n + i] = ref[c.off + size_t(r) * c.ldy + i];
          expect(tag, got, want, 2e-5);
        }
        for (int cfg = 0; cfg < kBlocksQ8ConfigCount; ++cfg)
          if (gemm_blocks_q8_cfg_compiled(W.dtype, cfg))
            bits = bits && after([&] {
                             gemm_blocks_q8_cfg(cfg, W, c.k, y, c.ldy, c.rows, acc, TL, runs ? -1 : 0, runs);
                           }) == ref;
        const Vec ref_b = after([&] {
          gemm_q8_0_pass(W, c.k, y, c.ldy, c.rows, acc, TL, 0, runs);
          add_bias(y, c.ldy, db, c.rows, c.n, 0);
        });
        for (const int mbar : handovers) {
          bits = bits && after([&] { gemm_q8_0_pass(W, c.k, y, c.ldy, c.rows, acc, TL, mbar, runs); }) == ref;
          biased = biased && after([&] { gemm_q8_0_pass(W, c.k, y, c.ldy, c.rows, acc, TL, mbar, runs, db); }) == ref_b;
          for (const int band : {2, 3}) {
            auto banded = [&](const float* b) {
              return after([&] { gemm_q8_0_pass(W, c.k, y, c.ldy, c.rows, acc, TL, mbar, runs, b, band); });
            };
            orders = orders && banded(nullptr) == ref && banded(db) == ref_b;
          }
        }
      }
    std::printf("  %-4s %s: k_gemm_blocks_q8's bits, either hand-over, onto y or not\n", bits ? "ok" : "FAIL",
                tag.c_str());
    std::printf("  %-4s %s: a bias in the GEMM, the GEMM then add_bias's bits\n", biased ? "ok" : "FAIL", tag.c_str());
    std::printf("  %-4s %s: the same bits in bands of 2 and of 3 tiles of rows\n", orders ? "ok" : "FAIL", tag.c_str());
    g_fail += !bits + !biased + !orders;
    if (!part_spans) {
      bool refused = false;
      try {
        gemm_q8_0_pass(W, c.k - 64, y, c.ldy, c.rows, false, TL);
      } catch (const std::runtime_error&) {
        refused = true;
      }
      std::printf("  %-4s %s: K past whole spans refused\n", refused ? "ok" : "FAIL", tag.c_str());
      g_fail += !refused;
    }
    for (void* p : {static_cast<void*>(dx), static_cast<void*>(db), static_cast<void*>(buf),
                    static_cast<void*>(const_cast<uint8_t*>(W.data)),
                    static_cast<void*>(const_cast<uint16_t*>(W.scales))})
      CK(cudaFree(p));
    }
  }
}

// A linear's bias on a Q8_0 GEMM of R rows (gemm_blocks_staged with the bias: in gemm_q8_0_pass's epilogue where that
// kernel runs it, with either hand-over of its stages and runs of K forced to 3 as well) against the GEMM, then
// add_bias: the same bits, written and onto y, in float pairs and one by one (an odd row stride), whatever the runs.
void q8_0_bias_case(int N, int K, int R) {
  seed("q8_0_bias", N, K, R);
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(N) * K / 32), N);
  W.q8 = true;
  const int tuning = TL.opt ? TL.opt->tuning : -1;
  const int runs = gemm_blocks_q8_runs(tuning, N, K);
  const bool pass = gemm_q8_0_pass_takes(tuning, W, K, R);
  const std::string tag = std::to_string(R) + " rows " + std::to_string(N) + "x" + std::to_string(K) + ", " +
                          std::to_string(runs) + (runs == 1 ? " run" : " runs") +
                          (pass ? ", gemm_q8_0_pass" : ", k_gemm_blocks_q8");
  float* dx = up(randv(size_t(R) * K));
  float* db = up(randv(size_t(N)));
  blocks_stage(dx, K, K, R, TL, true);
  std::vector<int> handovers{0};
  if (sm90_or_newer()) handovers.push_back(1);
  for (int ldy : {N, N + 1}) {
    const std::vector<float> y0 = [&] {
      const Vec v = randv(size_t(R) * ldy);
      return std::vector<float>(v.begin(), v.end());
    }();
    float* dy = dev<float>(y0.size());
    float* dz = dev<float>(y0.size());
    for (bool acc : {false, true}) {
      auto same = [&](auto with, auto without) {
        CK(cuda_copy(dy, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(dz, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice));
        with();
        without();
        add_bias(dz, ldy, db, R, N, 0);
        CK(cudaGetLastError());
        return down(dy, y0.size()) == down(dz, y0.size());
      };
      bool bits = same([&] { gemm_blocks_staged(W, K, dy, ldy, R, acc, TL, db); },
                       [&] { gemm_blocks_staged(W, K, dz, ldy, R, acc, TL); });
      if (pass)
        for (int mbar : handovers)
          for (int forced : {0, 3})
            bits = bits && same([&] { gemm_q8_0_pass(W, K, dy, ldy, R, acc, TL, mbar, forced, db); },
                                [&] { gemm_q8_0_pass(W, K, dz, ldy, R, acc, TL, mbar, forced); });
      std::printf("  %-4s Q8_0 bias in the GEMM %s%s%s: the GEMM then add_bias's bits\n", bits ? "ok" : "FAIL",
                  tag.c_str(), acc ? ", onto y" : "", ldy & 1 ? ", one by one" : "");
      g_fail += !bits;
    }
    CK(cudaFree(dy));
    CK(cudaFree(dz));
  }
  CK(cudaFree(dx));
  CK(cudaFree(db));
  CK(cudaFree(const_cast<uint8_t*>(W.data)));
  CK(cudaFree(const_cast<uint16_t*>(W.scales)));
}

// gemm_q8_0_tma (option q8_tma, sm_120a's TMA-fed tiles) against k_gemm_blocks_q8 at the same runs of K, bit for bit
// (memcmp: a zero's sign too) and the whole of y, into it and onto it (y random: ((y + run 0) + run 1) + ...), on
// each tile (64 x 64, 128 x 128 for one run or 128 x 64 for multiple runs) and the wave estimate's, from a
// single row or a single valid column of a pair to partial final tiles, K of one window to 32 in 1, 2, 3, 4
// and 8 runs (Qwen4's shared expert's, out projection's and HC block's stacked down | inject shapes at their runs
// among them), y's rows ldy N apart, N + 1 (8-byte stores then a column at a time on every other row), and N from a y
// off 4 bytes (a column at a time where N is even).  K of half a window, more runs than windows or a tile of 32:
// refused, y untouched.  gemm_q8_0_tma_bf16 (into y, never onto it) on every tile: each output those bits rounded once
// to bf16 (to nearest even), 4-byte pairs or a column at a time (a y16 off 2 bytes), the rest of y16 untouched.
void q8_0_tma_cases() {
  if (!gemm_q8_0_tma_supported()) {
    std::printf("  skip gemm_q8_0_tma: it runs on sm_120a only\n");
    return;
  }
  seed("q8_0_tma");
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  int cfg0 = 0;
  while (cfg0 < kBlocksQ8ConfigCount && !gemm_blocks_q8_cfg_compiled(bt.dtype, cfg0)) ++cfg0;
  if (cfg0 == kBlocksQ8ConfigCount) {
    std::printf("  skip gemm_q8_0_tma: no configuration of k_gemm_blocks_q8 compiled for Q8_0\n");
    return;
  }
  auto down_f = [](const float* d, size_t n) {
    std::vector<float> h(n);
    CK(cuda_copy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
  };
  auto bf16_rn = [](float f) {  // finite f to bf16 (round to nearest even): __float2bfloat16_rn's bits
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
  };
  struct Shape {
    int M, N, K;
  };
  struct Layout {
    int extra_ld, off;  // ldy N + extra_ld, y off floats into the buffer
  };
  bool refused_checked = false;
  for (const Shape sh : {Shape{65, 65, 256}, Shape{1, 129, 512}, Shape{129, 130, 512}, Shape{130, 129, 2048},
                         Shape{200, 1030, 768}, Shape{8200, 1030, 2048}, Shape{777, 1024, 2048},
                         Shape{300, 2048, 512}, Shape{333, 2048, 4096}, Shape{1000, 260, 8192}, Shape{17, 1, 1280}}) {
    const size_t sbytes = scratch_bytes(sh.M, sh.K, false);
    unsigned char* smem = dev<unsigned char>(sbytes);
    Scratch sc = scratch_in(smem, sbytes, sh.M, sh.K, false);
    Launch L = TL;  // its options: q8_tma off, so gemm_blocks_q8_cfg runs k_gemm_blocks_q8 itself
    L.scratch = &sc;
    BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(sh.N) * sh.K / 32), sh.N);
    W.q8 = true;
    float* dx = up(randv(size_t(sh.M) * sh.K));
    blocks_stage(dx, sh.K, sh.K, sh.M, L, true);
    CK(cudaGetLastError());
    std::vector<int> runs_list;
    for (int runs : {1, 2, 3, 4, 8})
      if (runs <= sh.K / 256) runs_list.push_back(runs);
    bool bits = true;
    for (const Layout lay : {Layout{0, 0}, Layout{1, 0}, Layout{0, 1}}) {
      const int ldy = sh.N + lay.extra_ld;
      const size_t span = size_t(sh.M) * ldy + lay.off;
      const Vec yv = randv(span);
      const std::vector<float> y0(yv.begin(), yv.end());
      float* dy = dev<float>(span);
      float* dz = dev<float>(span);
      if (!refused_checked) {  // nothing launched, y untouched
        refused_checked = true;
        CK(cuda_copy(dy, y0.data(), span * sizeof(float), cudaMemcpyHostToDevice));
        const bool half_window =
            gemm_q8_0_tma(sc.q8, sc.q8_scale, W.data, W.scales, sh.N, 128, dy, ldy, sh.M, false, 1, L.st);
        const bool too_many_runs = gemm_q8_0_tma(sc.q8, sc.q8_scale, W.data, W.scales, sh.N, sh.K, dy, ldy, sh.M,
                                                 false, sh.K / 256 + 1, L.st);
        const bool tile_32 =
            gemm_q8_0_tma(sc.q8, sc.q8_scale, W.data, W.scales, sh.N, sh.K, dy, ldy, sh.M, false, 1, L.st, 32);
        CK(cudaGetLastError());
        const bool refused = !half_window && !too_many_runs && !tile_32 && down_f(dy, span) == y0;
        std::printf("  %-4s Q8_0 TMA: K 128, more runs than windows and a tile of 32 refused, y untouched\n",
                    refused ? "ok" : "FAIL");
        g_fail += !refused;
      }
      for (const int runs : runs_list)
        for (bool acc : {false, true}) {
          CK(cuda_copy(dz, y0.data(), span * sizeof(float), cudaMemcpyHostToDevice));
          gemm_blocks_q8_cfg(cfg0, W, sh.K, dz + lay.off, ldy, sh.M, acc, L, 0, runs);
          CK(cudaGetLastError());
          const std::vector<float> want = down_f(dz, span);
          for (const int tile : {0, 64, 128}) {
            CK(cuda_copy(dy, y0.data(), span * sizeof(float), cudaMemcpyHostToDevice));
            const bool ran = gemm_q8_0_tma(sc.q8, sc.q8_scale, W.data, W.scales, sh.N, sh.K, dy + lay.off, ldy,
                                           sh.M, acc, runs, L.st, tile);
            CK(cudaGetLastError());
            const std::vector<float> got = down_f(dy, span);
            const bool same = ran && std::memcmp(got.data(), want.data(), span * sizeof(float)) == 0;
            if (!same)
              std::printf("    Q8_0 TMA %d x %d x %d, tile %d, ldy %d, y off %d, %d run%s%s: %s\n", sh.M, sh.N,
                          sh.K, tile, ldy, lay.off, runs, runs > 1 ? "s" : "", acc ? ", onto y" : "",
                          ran ? "different bits" : "not launched");
            bits = bits && same;
          }
          if (acc) continue;
          bf16* d16 = dev<bf16>(span);
          for (const int tile : {0, 64, 128}) {
            CK(cudaMemset(d16, 0xff, span * sizeof(bf16)));
            const bool ran = gemm_q8_0_tma_bf16(sc.q8, sc.q8_scale, W.data, W.scales, d16 + lay.off, ldy, sh.M, sh.N,
                                                sh.K, runs, L.st, tile);
            CK(cudaGetLastError());
            std::vector<uint16_t> got16(span);
            CK(cuda_copy(got16.data(), d16, span * sizeof(bf16), cudaMemcpyDeviceToHost));
            bool same16 = ran;
            for (size_t e = 0; e < span && same16; ++e) {
              const bool in = e >= size_t(lay.off) && int((e - lay.off) % ldy) < sh.N;
              same16 = in ? got16[e] == bf16_rn(want[e]) : got16[e] == 0xffffu;
            }
            if (!same16)
              std::printf("    Q8_0 TMA bf16 %d x %d x %d, tile %d, ldy %d, y off %d, %d run%s: %s\n", sh.M, sh.N,
                          sh.K, tile, ldy, lay.off, runs, runs > 1 ? "s" : "", ran ? "different bits" : "not launched");
            bits = bits && same16;
          }
          CK(cudaFree(d16));
        }
      CK(cudaFree(dy));
      CK(cudaFree(dz));
    }
    std::printf("  %-4s Q8_0 TMA %d rows x %d columns, K %d: k_gemm_blocks_q8's bits in %d to %d runs on tiles 64, "
                "128 and the estimate's, into y and onto it, ldy N, N + 1 and y off 4 bytes; bf16 outputs those bits "
                "rounded\n",
                bits ? "ok" : "FAIL", sh.M, sh.N, sh.K, runs_list.front(), runs_list.back());
    g_fail += !bits;
    CK(cudaFree(dx));
    CK(cudaFree(smem));
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  }
}

// Its stages handed over either way (a barrier a span on every GPU, mbarriers from sm_90 on), its tiles in either
// order (the column tiles fastest, bands of tiles of rows); runs of K forced to 3
// and 5; K of one span and of a short one; an odd count of columns into rows of odd ldy from a y off 8 bytes (the runs
// added a column at a time); the passes either side of each tuning table's rows (q8_0_pass), under its options.
void test_q8_0_pass() {
  std::printf("Q8_0 passes of many rows (gemm_q8_0_pass)\n");
  seed("q8_0_pass");
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  const int N = 1280 + 40, K = 2880, R = 600;  // a last tile of columns and of rows part full
  const auto file = random_blocks(bt, size_t(N) * K / 32);
  flyx_tensor_view view{};
  view.dtype = bt.dtype;
  view.ndim = 2;
  view.shape[0] = N;
  view.shape[1] = K;
  view.data = file.data();
  view.nbytes = file.size();
  BlockMat W = up_blocks(bt.dtype, file, N);
  W.q8 = true;
  const Vec x = randv(size_t(R) * K);
  Vec want(size_t(R) * N);
  ops::linear_a8(x.data(), R, K, &view, N, want.data());
  float* dx = up(x);
  float* dy = dev<float>(want.size());
  const int tuning = TL.opt ? TL.opt->tuning : -1, from = gemm_tuning_q8_0_pass_rows(tuning);
  const bool takes = gemm_q8_0_pass_takes(tuning, W, K, R) && gemm_q8_0_pass_takes(tuning, W, K, from) &&
                     !gemm_q8_0_pass_takes(tuning, W, K, from - 1);
  std::printf("  %-4s %d and %d rows take it, %d do not (the defaults' rows)\n", takes ? "ok" : "FAIL", R, from,
              from - 1);
  g_fail += !takes;
  CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
  gemm_blocks(dx, K, W, K, dy, N, R, false, TL);
  CK(cudaGetLastError());
  const Vec got = down(dy, want.size());
  expect("Q8_0 600 rows, inputs in 8 bits", got, want, 2e-5);
  const Vec y0 = randv(want.size());
  CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.end()).data(), want.size() * sizeof(float),
               cudaMemcpyHostToDevice));
  gemm_blocks(dx, K, W, K, dy, N, R, true, TL);
  const Vec got_acc = down(dy, want.size());
  bool same = true, same_acc = true;
  for (int cfg = 0; cfg < kBlocksQ8ConfigCount; ++cfg) {  // the rows staged by the pass above (blocks_stage)
    if (!gemm_blocks_q8_cfg_compiled(W.dtype, cfg)) continue;
    CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
    gemm_blocks_q8_cfg(cfg, W, K, dy, N, R, false, TL, 0, 0);
    same = same && down(dy, want.size()) == got;
    CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.end()).data(), want.size() * sizeof(float),
                 cudaMemcpyHostToDevice));
    gemm_blocks_q8_cfg(cfg, W, K, dy, N, R, true, TL, 0, 0);
    same_acc = same_acc && down(dy, want.size()) == got_acc;
  }
  CK(cudaGetLastError());
  std::printf("  %-4s Q8_0 600 rows: k_gemm_blocks_q8's bits from every configuration\n", same ? "ok" : "FAIL");
  std::printf("  %-4s Q8_0 600 rows onto y: k_gemm_blocks_q8's bits from every configuration\n",
              same_acc ? "ok" : "FAIL");
  g_fail += !same + !same_acc;
  // the hand-overs this GPU runs; below sm_90 the mbarriers refused before a launch
  std::vector<int> handovers{0};
  if (sm90_or_newer()) {
    handovers.push_back(1);
  } else {
    bool refused = false;
    try {
      gemm_q8_0_pass(W, K, dy, N, R, false, TL, 1);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    std::printf("  %-4s Q8_0 600 rows: the stages handed over by mbarriers refused below sm_90\n",
                refused ? "ok" : "FAIL");
    g_fail += !refused;
  }
  bool hands = true;
  for (int mbar : handovers)
    for (int band : {0, 1, 2, 3}) {  // the tiles in the launcher's order, the column tiles fastest, in bands
      CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
      gemm_q8_0_pass(W, K, dy, N, R, false, TL, mbar, 0, nullptr, band);
      hands = hands && down(dy, want.size()) == got;
      CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.end()).data(), want.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
      gemm_q8_0_pass(W, K, dy, N, R, true, TL, mbar, 0, nullptr, band);
      hands = hands && down(dy, want.size()) == got_acc;
    }
  std::printf("  %-4s Q8_0 600 rows: the stages handed over by a barrier a span%s, the tiles in bands of rows or the "
              "columns fastest: the same bits, onto y or not\n",
              hands ? "ok" : "FAIL", handovers.size() > 1 ? " and by mbarriers" : "");
  g_fail += !hands;
  // runs of K forced to 3 and 5 (of K's 12 windows): k_gemm_blocks_q8's bits at those runs, every configuration's
  for (int runs : {3, 5}) {
    Vec ref;
    bool forced = true;
    for (int cfg = 0; cfg < kBlocksQ8ConfigCount; ++cfg) {
      if (!gemm_blocks_q8_cfg_compiled(W.dtype, cfg)) continue;
      CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
      gemm_blocks_q8_cfg(cfg, W, K, dy, N, R, false, TL, -1, runs);
      const Vec v = down(dy, want.size());
      if (ref.empty()) ref = v;
      forced = forced && v == ref;
    }
    for (int mbar : handovers) {
      CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
      gemm_q8_0_pass(W, K, dy, N, R, false, TL, mbar, runs);
      forced = forced && !ref.empty() && down(dy, want.size()) == ref;
    }
    std::printf("  %-4s Q8_0 600 rows in %d runs of K: k_gemm_blocks_q8's bits, either hand-over\n",
                forced ? "ok" : "FAIL", runs);
    g_fail += !forced;
  }
  // K of one span (128) and of a short one (64, two blocks); an odd count of columns into rows of an odd ldy from a y
  // off 8 bytes: the float64 reference, and k_gemm_blocks_q8's bits from every configuration and either hand-over,
  // onto y or not, the columns past N untouched
  for (const auto& shape : {std::tuple{1031, 64, 1033, 1}, std::tuple{1280, 128, 1280, 0}}) {
    // plain variables: the lambdas below capture them, which C++17 does not allow of structured bindings
    const int n2 = std::get<0>(shape), k2 = std::get<1>(shape), ld2 = std::get<2>(shape), off = std::get<3>(shape);
    const int r2 = 300;
    const auto f2 = random_blocks(bt, size_t(n2) * k2 / 32);
    flyx_tensor_view v2 = view;
    v2.shape[0] = n2;
    v2.shape[1] = k2;
    v2.data = f2.data();
    v2.nbytes = f2.size();
    BlockMat W2 = up_blocks(bt.dtype, f2, n2);
    W2.q8 = true;
    const Vec x2 = randv(size_t(r2) * k2);
    Vec want2(size_t(r2) * n2);
    ops::linear_a8(x2.data(), r2, k2, &v2, n2, want2.data());
    const size_t span = size_t(r2) * ld2 + off;
    const Vec yb = randv(span);
    const std::vector<float> yb32(yb.begin(), yb.end());
    float *dx2 = up(x2), *buf = dev<float>(span), *y2 = buf + off;
    blocks_stage(dx2, k2, k2, r2, TL, true);
    // the whole buffer after a GEMM onto it (from yb) or into it (bytes 0x55: a finite pattern the floats it leaves
    // keep, compared as numbers)
    auto into = [&](bool acc, auto&& gemm) {
      if (acc) CK(cuda_copy(buf, yb32.data(), span * sizeof(float), cudaMemcpyHostToDevice));
      else CK(cudaMemset(buf, 0x55, span * sizeof(float)));
      gemm(acc);
      return down(buf, span);
    };
    const std::string tag = "Q8_0 " + std::to_string(r2) + " rows, N " + std::to_string(n2) + ", K " +
                            std::to_string(k2) + ", ldy " + std::to_string(ld2) + (off ? ", y off 8 bytes" : "");
    bool bits = gemm_q8_0_pass_takes(tuning, W2, k2, r2);
    for (bool acc : {false, true}) {
      const Vec ref = into(acc, [&](bool a) { gemm_q8_0_pass(W2, k2, y2, ld2, r2, a, TL); });
      if (!acc) {
        Vec got2(want2.size());
        for (int r = 0; r < r2; ++r)
          for (int c = 0; c < n2; ++c) got2[size_t(r) * n2 + c] = ref[off + size_t(r) * ld2 + c];
        expect(tag, got2, want2, 2e-5);
      }
      for (int cfg = 0; cfg < kBlocksQ8ConfigCount; ++cfg)
        if (gemm_blocks_q8_cfg_compiled(W2.dtype, cfg))
          bits = bits && into(acc, [&](bool a) { gemm_blocks_q8_cfg(cfg, W2, k2, y2, ld2, r2, a, TL, 0, 0); }) == ref;
      for (int mbar : handovers)
        bits = bits && into(acc, [&](bool a) { gemm_q8_0_pass(W2, k2, y2, ld2, r2, a, TL, mbar); }) == ref;
    }
    CK(cudaGetLastError());
    std::printf("  %-4s %s: k_gemm_blocks_q8's bits, either hand-over, onto y or not\n", bits ? "ok" : "FAIL",
                tag.c_str());
    g_fail += !bits;
    CK(cudaFree(dx2));
    CK(cudaFree(buf));
    CK(cudaFree(const_cast<uint8_t*>(W2.data)));
    CK(cudaFree(const_cast<uint16_t*>(W2.scales)));
  }
  const int short_rows = from - 1;  // k_gemm_blocks_q8's pass
  CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
  gemm_blocks(dx, K, W, K, dy, N, short_rows, false, TL);
  expect("Q8_0 " + std::to_string(short_rows) + " rows of it: the bits of 600", down(dy, size_t(short_rows) * N),
         Vec(got.begin(), got.begin() + size_t(short_rows) * N), 0);
  // Each tuning table's rows (its q8_0_pass rule, else the defaults'): a pass of that many rows takes gemm_q8_0_pass
  // and one row fewer k_gemm_blocks_q8, each row the bits of a 600-row pass under the table's options (its runs of K
  // decide them); the tables whose kernels this build has for this GPU
  {
    int dev = 0, major = 0, minor = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    const std::string names = gemm_tuning_names();
    std::vector<int> tables = {-1};
    for (size_t i = 0; i < names.size();) {
      const size_t e = std::min(names.find(", ", i), names.size());
      if (const int t = gemm_tuning_named(names.substr(i, e - i).c_str()); t >= 0) tables.push_back(t);
      i = e + 2;
    }
    int checked = 0;
    std::string fails;
    for (int t : tables) {
      if (t >= 0 && !gemm_tuning_compiled_for(t, major * 10 + minor)) continue;
      KernelOptions ko = TL.opt ? *TL.opt : KernelOptions{};
      ko.tuning = t;
      Launch Lt = TL;
      Lt.opt = &ko;
      const int at = gemm_tuning_q8_0_pass_rows(t);
      bool ok = at > 16 && at < R && gemm_q8_0_pass_takes(t, W, K, at) && !gemm_q8_0_pass_takes(t, W, K, at - 1);
      CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
      gemm_blocks(dx, K, W, K, dy, N, R, false, Lt);
      const Vec all = down(dy, want.size());
      for (int rows : {at - 1, at}) {
        CK(cudaMemset(dy, 0xFF, want.size() * sizeof(float)));
        gemm_blocks(dx, K, W, K, dy, N, rows, false, Lt);
        ok = ok && down(dy, size_t(rows) * N) == Vec(all.begin(), all.begin() + size_t(rows) * N);
      }
      CK(cudaGetLastError());
      ++checked;
      if (!ok) fails += std::string(" ") + (t >= 0 ? gemm_tuning_name(t) : "defaults") + "@" + std::to_string(at);
    }
    std::printf("  %-4s Q8_0 passes either side of each table's rows (%d tables): the bits of 600 rows%s\n",
                fails.empty() ? "ok" : "FAIL", checked, fails.c_str());
    g_fail += !fails.empty();
  }
  CK(cudaFree(dx));
  CK(cudaFree(dy));
  CK(cudaFree(const_cast<uint8_t*>(W.data)));
  CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  // a linear's bias in the pass's epilogue: over the shape's runs of K (two here), one run (gpt-oss's out projection's
  // K, 4096, on 5,184 columns), and the pass's rows k_gemm_blocks_q8 runs, the bias after it
  q8_0_bias_case(N, K, R);
  q8_0_bias_case(5184, 4096, 300);
  q8_0_bias_case(N, K, from - 1);
  // the same bits from the TMA-fed kernel (option q8_tma) where it runs
  q8_0_tma_cases();
  q5_0_pass_cases();
}

// Every type: the weights the kernels decode are the reference's, bit for bit;
// the GEMMs against the float64 reference on activations rounded as the
// kernels hold them (linear_a16h); a row's result whatever rows run with it
// and whatever configuration runs it.
void test_blocks() {
  std::printf("GGML block weights, packed\n");
  seed("blocks");
  for (const BlockType& bt : kBlockTypes) {
    const int per = flyx_block_values(bt.dtype), N = 40, K = 3 * per;  // three blocks a row: uneven chunks, a partial tile
    const auto file = random_blocks(bt, size_t(N) * 3);
    flyx_tensor_view view{};
    view.dtype = bt.dtype;
    view.ndim = 2;
    view.shape[0] = N;
    view.shape[1] = K;
    view.data = file.data();
    view.nbytes = file.size();
    const BlockMat W = up_blocks(bt.dtype, file, N);
    const std::string tag = std::string(bt.name) + " ";
    const bool takes = blocks_supported(bt.dtype, K) && !blocks_supported(bt.dtype, K + 16) && !blocks_supported(FLYX_DT_BF16, K);
    std::printf("  %-4s %sis a type the kernels take, in whole blocks\n", takes ? "ok" : "FAIL", tag.c_str());
    g_fail += !takes;

    {  // rows of the table, out of order
      std::vector<int> tokens(N);
      for (int i = 0; i < N; ++i) tokens[i] = (i * 7 + 3) % N;
      int* dt = dev<int>(N);
      CK(cuda_copy(dt, tokens.data(), N * sizeof(int), cudaMemcpyHostToDevice));
      float* dx = dev<float>(size_t(N) * K);
      embed_blocks(dt, W, K, dx, N, 0);
      Vec want(size_t(N) * K);
      for (int r = 0; r < N; ++r)
        for (int k = 0; k < K; ++k) want[size_t(r) * K + k] = double(float(ops::load(&view, size_t(tokens[r]) * K + k)));
      expect(tag + "weights: the reference's, to the bit", down(dx, want.size()), want, 0);
      const BlockMat H = up_blocks(bt.dtype, file, N, true);
      CK(cudaMemset(dx, 0xFF, size_t(N) * K * sizeof(float)));
      embed_blocks(dt, H, K, dx, N, 0);
      CK(cudaGetLastError());
      expect(tag + "weights from a table in host memory: the same bits", down(dx, want.size()), want, 0);
      CK(cudaFreeHost(const_cast<uint8_t*>(H.data)));
      CK(cudaFreeHost(const_cast<uint16_t*>(H.scales)));
      CK(cudaFree(dt));
      CK(cudaFree(dx));
    }

    const int R = 70;
    const Vec x = randv(size_t(R) * K), y0 = randv(size_t(R) * N);
    Vec want(size_t(R) * N);
    ops::linear_a16h(x.data(), R, K, &view, N, want.data());
    float* dx = up(x);
    float* dy = dev<float>(want.size());
    auto run = [&](int rows, bool accumulate = false) {
      if (accumulate) CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.end()).data(), size_t(rows) * N * 4, cudaMemcpyHostToDevice));
      gemm_blocks(dx, K, W, K, dy, N, rows, accumulate, TL);
      return down(dy, size_t(rows) * N);
    };
    auto first = [&](const Vec& v, int rows) { return Vec(v.begin(), v.begin() + size_t(rows) * N); };
    const Vec y16 = run(16), y70 = run(R);
    expect(tag + "16 rows", y16, first(want, 16), 2e-5);
    expect(tag + "70 rows", y70, want, 2e-5);
    for (int rows : {1, 2, 8, 9}) expect(tag + std::to_string(rows) + " rows: the bits of 16", run(rows), first(y16, rows), 0);
    for (int rows : {17, 64, 65}) expect(tag + std::to_string(rows) + " rows: the bits of 70", run(rows), first(y70, rows), 0);
    Vec want_acc = want;
    for (size_t i = 0; i < want.size(); ++i) want_acc[i] += y0[i];
    expect(tag + "accumulate, 5 rows", run(5, true), first(want_acc, 5), 2e-5);
    expect(tag + "accumulate, 33 rows", run(33, true), first(want_acc, 33), 2e-5);
    {  // Inputs in 8 bits (FLYX_ACT_Q8), every pass, against linear_a8: a round's rows (1..16) with the same
       // bits whatever rows run with them, a prefill pass's whatever its length.
      BlockMat W8 = W;
      W8.q8 = true;
      Vec want8(size_t(R) * N);
      ops::linear_a8(x.data(), R, K, &view, N, want8.data());
      auto run8 = [&](int rows, bool accumulate = false) {
        if (accumulate) CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.end()).data(), size_t(rows) * N * 4, cudaMemcpyHostToDevice));
        else CK(cudaMemset(dy, 0xFF, size_t(rows) * N * 4));
        gemm_blocks(dx, K, W8, K, dy, N, rows, accumulate, TL);
        CK(cudaGetLastError());
        return down(dy, size_t(rows) * N);
      };
      const Vec y8 = run8(R), r8 = run8(16);
      expect(tag + "70 rows, inputs in 8 bits", y8, want8, 2e-5);
      expect(tag + "16 rows, inputs in 8 bits", r8, first(want8, 16), 2e-5);
      for (int rows : {1, 2, 3, 5, 8, 9})
        expect(tag + std::to_string(rows) + " rows, inputs in 8 bits: the bits of 16", run8(rows), first(r8, rows), 0);
      {  // every round kernel (dp4a, the integer tensor cores either way round, the streams split among blocks either way
         // round, among a block's warps) at every row count: those bits
        bool same = true;
        for (int kernel : {0, 1, 2, 3, 4, 5, 6, 7})
          for (int rows : {1, 3, 8, 9, 16}) {
            if (!gemm_blocks_round_kernel_compiled(W8.dtype, kernel, rows)) continue;
            CK(cudaMemset(dy, 0xFF, size_t(rows) * N * 4));
            blocks_stage(dx, K, K, rows, TL, true);
            gemm_blocks_round_q8_kernel(kernel, W8, K, dy, N, rows, false, TL);
            CK(cudaGetLastError());
            same = same && down(dy, size_t(rows) * N) == first(r8, rows);
          }
        std::printf("  %-4s %sinputs in 8 bits: every round kernel gives the bits of 16 rows\n", same ? "ok" : "FAIL",
                    tag.c_str());
        g_fail += !same;
        same = true;  // every compiled configuration of the dp4a kernel (columns a warp, groups ahead), at the rows it holds
        for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
          if (!gemm_blocks_round_cfg_compiled(W8.dtype, c)) continue;
          for (int rows : {1, 2, 3, 5, 8, 9, 16}) {
            if (rows > kBlocksRoundConfigs[c].rows) continue;
            CK(cudaMemset(dy, 0xFF, size_t(rows) * N * 4));
            blocks_stage(dx, K, K, rows, TL, true);
            gemm_blocks_round_q8_cfg(c, W8, K, dy, N, rows, false, TL);
            CK(cudaGetLastError());
            same = same && down(dy, size_t(rows) * N) == first(r8, rows);
          }
        }
        std::printf("  %-4s %sinputs in 8 bits: every round configuration gives the bits of 16 rows\n",
                    same ? "ok" : "FAIL", tag.c_str());
        g_fail += !same;
      }
      for (int rows : {17, 64, 65})
        expect(tag + std::to_string(rows) + " rows, inputs in 8 bits: the bits of 70", run8(rows), first(y8, rows), 0);
      Vec want8_acc = want8;
      for (size_t i = 0; i < want8.size(); ++i) want8_acc[i] += y0[i];
      expect(tag + "accumulate, 5 rows, inputs in 8 bits", run8(5, true), first(want8_acc, 5), 2e-5);
      expect(tag + "accumulate, 33 rows, inputs in 8 bits", run8(33, true), first(want8_acc, 33), 2e-5);
    }
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));

    // Every compiled configuration, on a longer row: 11 blocks of 256 (runs of K of one and of two windows), or 24
    // blocks of 32 (three whole windows, whose scales are loaded eight at once).
    {
      const int N2 = 100, nb = per == 32 ? 24 : 11, K2 = nb * per, R2 = 11;
      const auto file2 = random_blocks(bt, size_t(N2) * nb);
      const BlockMat W2 = up_blocks(bt.dtype, file2, N2);
      flyx_tensor_view view2 = view;
      view2.shape[0] = N2, view2.shape[1] = K2, view2.data = file2.data(), view2.nbytes = file2.size();
      const Vec x2 = randv(size_t(R2) * K2);
      Vec want2(size_t(R2) * N2);
      ops::linear_a16h(x2.data(), R2, K2, &view2, N2, want2.data());
      float* dx2 = up(x2);
      float* dy2 = dev<float>(want2.size());
      blocks_stage(dx2, K2, K2, R2, TL);
      Vec y_first;
      bool same = true;
      for (int cfg = 0; cfg < kBlocksConfigCount; ++cfg) {
        if (!gemm_blocks_cfg_compiled(cfg)) continue;
        CK(cudaMemset(dy2, 0xFF, want2.size() * sizeof(float)));  // NaNs: a configuration that did not run shows
        if (!gemm_blocks_cfg(cfg, W2, K2, dy2, N2, R2, false, TL)) continue;  // no room for 11 rows on this device
        CK(cudaGetLastError());
        const Vec got = down(dy2, want2.size());
        if (y_first.empty()) y_first = got;
        else same = same && got == y_first;
      }
      expect(tag + "11 rows of a longer row", y_first, want2, 2e-5);
      std::printf("  %-4s %sthe same bits from every configuration\n", same ? "ok" : "FAIL", tag.c_str());
      g_fail += !same;
      {  // a round with inputs in 8 bits on it (spans of 32 groups, the last one short), against linear_a8
        BlockMat W8 = W2;
        W8.q8 = true;
        Vec want8(size_t(R2) * N2);
        ops::linear_a8(x2.data(), R2, K2, &view2, N2, want8.data());
        auto round8 = [&](int rows) {
          CK(cudaMemset(dy2, 0xFF, want8.size() * sizeof(float)));
          gemm_blocks(dx2, K2, W8, K2, dy2, N2, rows, false, TL);
          CK(cudaGetLastError());
          return down(dy2, size_t(rows) * N2);
        };
        const Vec r11 = round8(R2);
        expect(tag + "11 rows of a longer row, inputs in 8 bits", r11, want8, 2e-5);
        for (int rows : {1, 4})
          expect(tag + std::to_string(rows) + " rows of a longer row, inputs in 8 bits: the bits of 11", round8(rows),
                 Vec(r11.begin(), r11.begin() + size_t(rows) * N2), 0);
        bool same = true;  // every round kernel
        for (int kernel : {0, 1, 2, 3, 4, 5, 6, 7})
          for (int rows : {2, R2}) {
            if (!gemm_blocks_round_kernel_compiled(W8.dtype, kernel, rows)) continue;
            CK(cudaMemset(dy2, 0xFF, want8.size() * sizeof(float)));
            blocks_stage(dx2, K2, K2, rows, TL, true);
            gemm_blocks_round_q8_kernel(kernel, W8, K2, dy2, N2, rows, false, TL);
            CK(cudaGetLastError());
            same = same && down(dy2, size_t(rows) * N2) == Vec(r11.begin(), r11.begin() + size_t(rows) * N2);
          }
        std::printf("  %-4s %sa longer row, inputs in 8 bits: every round kernel gives the same bits\n",
                    same ? "ok" : "FAIL", tag.c_str());
        g_fail += !same;
        same = true;  // every configuration of the dp4a kernel; 100 columns: a warp's last columns past N
        for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
          if (!gemm_blocks_round_cfg_compiled(W8.dtype, c)) continue;
          for (int rows : {1, 4, R2}) {
            if (rows > kBlocksRoundConfigs[c].rows) continue;
            CK(cudaMemset(dy2, 0xFF, want8.size() * sizeof(float)));
            blocks_stage(dx2, K2, K2, rows, TL, true);
            gemm_blocks_round_q8_cfg(c, W8, K2, dy2, N2, rows, false, TL);
            CK(cudaGetLastError());
            same = same && down(dy2, size_t(rows) * N2) == Vec(r11.begin(), r11.begin() + size_t(rows) * N2);
          }
        }
        std::printf("  %-4s %sa longer row, inputs in 8 bits: every round configuration gives the same bits\n",
                    same ? "ok" : "FAIL", tag.c_str());
        g_fail += !same;
      }
      CK(cudaFree(dx2));
      CK(cudaFree(dy2));

      // A prefill pass over several tiles of rows, of columns and of K, against the reference (the weights decoded
      // once for it), and the same bits for the rows of a shorter pass.
      {
        const int R3 = 150;
        const Vec w2 = ops::to_vec(&view2);
        flyx_tensor_view dense = view2;
        dense.dtype = FLYX_DT_F64, dense.data = w2.data(), dense.nbytes = w2.size() * sizeof(double);
        const Vec x3 = randv(size_t(R3) * K2);
        Vec want3(size_t(R3) * N2);
        ops::linear_a16h(x3.data(), R3, K2, &dense, N2, want3.data());
        float* dx3 = up(x3);
        float* dy3 = dev<float>(want3.size());
        auto pass = [&](int rows) {
          CK(cudaMemset(dy3, 0xFF, want3.size() * sizeof(float)));
          gemm_blocks(dx3, K2, W2, K2, dy3, N2, rows, false, TL);
          CK(cudaGetLastError());
          return down(dy3, size_t(rows) * N2);
        };
        const Vec y150 = pass(R3);
        expect(tag + "150 rows of a longer row", y150, want3, 2e-5);
        for (int rows : {17, 129})
          expect(tag + std::to_string(rows) + " rows of it: the bits of 150", pass(rows),
                 Vec(y150.begin(), y150.begin() + size_t(rows) * N2), 0);
        BlockMat W8 = W2;
        W8.q8 = true;
        ops::linear_a8(x3.data(), R3, K2, &dense, N2, want3.data());
        auto pass8 = [&](int rows) {
          CK(cudaMemset(dy3, 0xFF, want3.size() * sizeof(float)));
          gemm_blocks(dx3, K2, W8, K2, dy3, N2, rows, false, TL);
          CK(cudaGetLastError());
          return down(dy3, size_t(rows) * N2);
        };
        const Vec y8 = pass8(R3);
        expect(tag + "150 rows of a longer row, inputs in 8 bits", y8, want3, 2e-5);
        // Every compiled configuration, its runs of K in turn or side by side (their sums through the scratch, or with
        // no room there folded onto y in order), onto y or not: one set of bits.  For the table's runs (the bits of the
        // pass above), and for one, two and a run a window (other bits, by the same rules).
        const int windows = (K2 + 255) / 256;
        Scratch no_parts = *TL.scratch;
        no_parts.q8_parts_cap = 0;
        Launch TL_in_order = TL;
        TL_in_order.scratch = &no_parts;
        const Vec y0 = randv(want3.size());
        Vec want_acc(want3.size());
        for (size_t i = 0; i < want3.size(); ++i) want_acc[i] = double(float(y0[i])) + want3[i];
        for (int want_runs : {0, 1, 2, windows}) {
          const int runs =
              want_runs ? std::min(want_runs, windows) : gemm_blocks_q8_runs(TL.opt ? TL.opt->tuning : -1, N2, K2);
          const std::string in_runs = "K in " + std::to_string(runs) + (want_runs ? " runs" : " runs (the table's)");
          Vec base = want_runs ? Vec() : y8, acc8;
          bool same8 = true, same_acc = true;
          for (int cfg = 0; cfg < kBlocksQ8ConfigCount; ++cfg) {
            if (!gemm_blocks_q8_cfg_compiled(W8.dtype, cfg)) continue;
            for (int way : {0, 1, 2}) {  // in turn; side by side; side by side, in order
              const int spread = way ? 1 : 0;
              const Launch& L = way == 2 ? TL_in_order : TL;
              CK(cudaMemset(dy3, 0xFF, want3.size() * sizeof(float)));
              gemm_blocks_q8_cfg(cfg, W8, K2, dy3, N2, R3, false, L, spread, want_runs);
              CK(cudaGetLastError());
              const Vec got = down(dy3, want3.size());
              if (base.empty()) base = got;
              same8 = same8 && got == base;
              CK(cuda_copy(dy3, std::vector<float>(y0.begin(), y0.end()).data(), want3.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
              gemm_blocks_q8_cfg(cfg, W8, K2, dy3, N2, R3, true, L, spread, want_runs);
              CK(cudaGetLastError());
              const Vec on_y = down(dy3, want3.size());
              if (acc8.empty()) acc8 = on_y;
              same_acc = same_acc && on_y == acc8;
            }
          }
          // Q8_0 with option q8_tma (sm_120a's TMA-fed tiles), where it runs: the same bits, onto y or not.
          if (W8.dtype == FLYX_DT_GGML_Q8_0 && gemm_q8_0_tma_supported()) {
            KernelOptions tma = opts(TL);
            tma.q8_tma = true;
            Launch Lt = TL;
            Lt.opt = &tma;
            int cfg0 = 0;
            while (cfg0 < kBlocksQ8ConfigCount && !gemm_blocks_q8_cfg_compiled(W8.dtype, cfg0)) ++cfg0;
            CK(cudaMemset(dy3, 0xFF, want3.size() * sizeof(float)));
            gemm_blocks_q8_cfg(cfg0, W8, K2, dy3, N2, R3, false, Lt, -1, want_runs);
            CK(cudaGetLastError());
            const bool same_tma = down(dy3, want3.size()) == base;
            CK(cuda_copy(dy3, std::vector<float>(y0.begin(), y0.end()).data(), want3.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
            gemm_blocks_q8_cfg(cfg0, W8, K2, dy3, N2, R3, true, Lt, -1, want_runs);
            CK(cudaGetLastError());
            const bool same_tma_acc = down(dy3, want3.size()) == acc8;
            std::printf("  %-4s %sq8_tma, %s: the bits of the configured kernels (onto y: %s)\n",
                        same_tma && same_tma_acc ? "ok" : "FAIL", tag.c_str(), in_runs.c_str(),
                        same_tma_acc ? "same" : "DIFFER");
            g_fail += !(same_tma && same_tma_acc);
          }
          std::printf("  %-4s %sinputs in 8 bits, %s: the same bits from every configuration, in turn or side by "
                      "side\n", same8 ? "ok" : "FAIL", tag.c_str(), in_runs.c_str());
          g_fail += !same8;
          if (want_runs) expect(tag + "150 rows, inputs in 8 bits, " + in_runs, base, want3, 2e-5);
          expect(tag + "150 rows onto y, inputs in 8 bits, " + in_runs, acc8, want_acc, 2e-5);
          std::printf("  %-4s %sonto y, %s: the same bits from every configuration and spread\n",
                      same_acc ? "ok" : "FAIL", tag.c_str(), in_runs.c_str());
          g_fail += !same_acc;
        }
        for (int rows : {17, 129})
          expect(tag + std::to_string(rows) + " rows of it, inputs in 8 bits: the bits of 150", pass8(rows),
                 Vec(y8.begin(), y8.begin() + size_t(rows) * N2), 0);
        {
          constexpr int full_rows = 640;
          const Vec x = randv(size_t(full_rows) * K2), initial = randv(size_t(full_rows) * N2);
          const std::vector<float> residual(initial.begin(), initial.end());
          float* dx = up(x);
          float* dy = dev<float>(residual.size());
          for (bool accumulate : {false, true}) {
            auto pass = [&](int rows) {
              CK(cuda_copy(dy, residual.data(), residual.size() * sizeof(float), cudaMemcpyHostToDevice));
              gemm_blocks(dx, K2, W8, K2, dy, N2, rows, accumulate, TL);
              CK(cudaGetLastError());
              std::vector<float> out(size_t(rows) * N2);
              CK(cuda_copy(out.data(), dy, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
              return out;
            };
            const auto reference = pass(full_rows);
            for (int rows : {32, 33, 38, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 640}) {
              const auto out = pass(rows);
              const bool same = std::memcmp(out.data(), reference.data(), out.size() * sizeof(float)) == 0;
              std::printf("  %-4s %sq8 %d rows, %s, compared bitwise with %d: %s\n", same ? "ok" : "FAIL", tag.c_str(),
                          rows, accumulate ? "residual" : "overwrite", full_rows,
                          same ? "0.00e+00 drift" : "different bits");
              g_fail += !same;
            }
          }
          CK(cudaFree(dx));
          CK(cudaFree(dy));
        }
        CK(cudaFree(dx3));
        CK(cudaFree(dy3));
      }
      CK(cudaFree(const_cast<uint8_t*>(W2.data)));
      CK(cudaFree(const_cast<uint16_t*>(W2.scales)));
    }
  }

  // Combined Fix #1 (L2 CTA banding >= 1024 rows) + Fix #4A (predicated short last tile):
  // Run a real >= 1024-row unaligned shape where bands > 1 AND a short last tile execute together,
  // verifying 0.00e+00 bitwise drift for both overwrite and residual accumulation against both
  // the aligned banded pass and an unbanded 129-row pass.
  {
    const BlockType* iq3 = nullptr;
    for (const BlockType& bt : kBlockTypes)
      if (bt.dtype == FLYX_DT_GGML_IQ3_XXS) iq3 = &bt;
    if (iq3) {
      constexpr int N = 5120;  // Qwen3.8 FFN down width (n_tiles = 80 at BN=64, BM=128)
      const int block_values = blocks_layout(iq3->dtype).values;
      int dev_id = 0, l2_bytes_i = 0;
      CK(cudaGetDevice(&dev_id));
      CK(cudaDeviceGetAttribute(&l2_bytes_i, cudaDevAttrL2CacheSize, dev_id));
      const size_t l2_bytes = l2_bytes_i > 0 ? size_t(l2_bytes_i) : size_t(0);

      // Try Qwen3.8's K=17408 first (breaks early at <= 4096 rows on Ada/Blackwell consumer GPUs, and probes up
      // to 32768 rows on huge-L2 GPUs). Where gemm_blocks_q8_band_tiles() returns 0 (a resident wave's
      // double-buffered output + weight working set exceeds L2 for every band size >= slots / n_tiles: small-L2
      // GPUs such as the RTX 3090 at K=17408, and high-SM / moderate-L2 datacenter GPUs such as the A100 and
      // H100), launch_q8 runs bands of kBandRowsUnfit rows, which the probes reach. Narrower K (8192, 4096,
      // 2048) where no probe the free VRAM holds runs in bands at 17408.
      int chosen_K = 0, band_rows = 0, band_bm = 128;
      BlockMat W{};
      for (int K : {17408, 8192, 4096, 2048}) {
        if (l2_bytes == 0) break;
        const auto file = random_blocks(*iq3, size_t(N) * (K / block_values));
        BlockMat W_try = up_blocks(iq3->dtype, file, N);
        W_try.q8 = true;
        // Any non-zero cap from gemm_blocks_q8_band_tiles() satisfies cap * BM * row_bytes < l2_bytes, and a 0
        // gives bands of kBandRowsUnfit rows. Bound probe_cap by the larger of that L2 activation ceiling and
        // kBandRowsUnfit (2x when runs > 1 in case side_by_side fires once at a band's rows + 1) and by free VRAM.
        const size_t row_bytes = size_t(K) + size_t(K / 32) * sizeof(float);
        const int runs = gemm_blocks_q8_runs(TL.opt ? TL.opt->tuning : -1, N, K);
        int max_probe = kBandRowsUnfit;
        const size_t l2_row_cap = l2_bytes / row_bytes;
        while (size_t(max_probe) * 2 <= l2_row_cap && max_probe < 32768) max_probe *= 2;
        if (runs > 1) max_probe = std::min(32768, max_probe * 2);
        // Probe the smallest power-of-two band boundary >= 1024 where band_rows + 1 triggers bands > 1.
        for (int probe_cap : {1024, 2048, 4096, 8192, 16384, 32768}) {
          if (probe_cap > max_probe) break;
          const int test_r = probe_cap + 1;
          const int full_r = probe_cap + 128;
          const size_t need_bytes = scratch_bytes(full_r, K, true, false, true, true, 0) +
                                    (size_t(full_r) * K + size_t(full_r) * N) * sizeof(float);
          size_t free_vram = 0, total_vram = 0;
          CK(cudaMemGetInfo(&free_vram, &total_vram));
          (void)total_vram;
          if (need_bytes > free_vram / 2) break;
          const size_t sc_bytes = scratch_bytes(test_r, K, true, false, true, true, 0);
          unsigned char* sc_mem = dev<unsigned char>(sc_bytes);
          Scratch sc = scratch_in(sc_mem, sc_bytes, test_r, K, true, false, 0);
          Launch L = TL;
          L.scratch = &sc;
          float* dx_p = dev<float>(size_t(test_r) * K);
          float* dy_p = dev<float>(size_t(test_r) * N);
          CK(cudaMemset(dx_p, 0, size_t(test_r) * K * sizeof(float)));
          CK(cudaMemset(dy_p, 0, size_t(test_r) * N * sizeof(float)));
          gemm_blocks(dx_p, K, W_try, K, dy_p, N, test_r, false, L);
          CK(cudaDeviceSynchronize());
          const auto info = gemm_blocks_q8_last_launch();
          CK(cudaFree(dx_p));
          CK(cudaFree(dy_p));
          CK(cudaFree(sc_mem));
          if (info.bands > 1) {
            chosen_K = K;
            band_rows = probe_cap;
            band_bm = info.bm > 0 ? info.bm : 128;
            W = W_try;
            break;
          }
        }
        if (band_rows > 0) break;
        CK(cudaFree(const_cast<uint8_t*>(W_try.data)));
        CK(cudaFree(const_cast<uint16_t*>(W_try.scales)));
      }
      if (band_rows == 0) {
        std::printf("  skip IQ3_XXS banded+tail q8: no probe the free VRAM holds ran in bands (L2 = %.1f MiB)\n",
                    double(l2_bytes) / (1024.0 * 1024.0));
      } else {
        const int K = chosen_K;
        const int full_rows = band_rows + band_bm;
        const size_t sc_bytes = scratch_bytes(full_rows, K, true, false, true, true, 0);
        unsigned char* sc_mem = dev<unsigned char>(sc_bytes);
        Scratch sc = scratch_in(sc_mem, sc_bytes, full_rows, K, true, false, 0);
        Launch L = TL;
        L.scratch = &sc;
        auto randf = [](size_t n) {
          std::normal_distribution<double> d(0.0, 1.0);
          std::vector<float> f(n);
          for (float& v : f) v = float(d(rng));
          return f;
        };
        float* dx = nullptr;
        {
          const std::vector<float> xf = randf(size_t(full_rows) * K);
          dx = dev<float>(xf.size());
          CK(cuda_copy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        const std::vector<float> residual = randf(size_t(full_rows) * N);
        float* dy = dev<float>(residual.size());
        for (bool accumulate : {false, true}) {
          auto pass = [&](int rows, GemmBlocksQ8LaunchInfo* out_info) {
            CK(cuda_copy(dy, residual.data(), residual.size() * sizeof(float), cudaMemcpyHostToDevice));
            gemm_blocks(dx, K, W, K, dy, N, rows, accumulate, L);
            CK(cudaGetLastError());
            if (out_info) *out_info = gemm_blocks_q8_last_launch();
            std::vector<float> out(size_t(rows) * N);
            CK(cuda_copy(out.data(), dy, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            return out;
          };
          GemmBlocksQ8LaunchInfo ref_info{}, unbanded_info{};
          const auto reference = pass(full_rows, &ref_info);
          const auto unbanded = pass(129, &unbanded_info);
          for (int rows : {band_rows + 1, band_rows + 33}) {
            GemmBlocksQ8LaunchInfo info{};
            const auto out = pass(rows, &info);
            const bool triggered = info.bands > 1 && info.short_last_tile && unbanded_info.bands == 1;
            const bool same_ref = std::memcmp(out.data(), reference.data(), out.size() * sizeof(float)) == 0;
            const bool same_unbanded = std::memcmp(out.data(), unbanded.data(), unbanded.size() * sizeof(float)) == 0;
            const bool ok = triggered && same_ref && same_unbanded;
            std::printf("  %-4s IQ3_XXS banded+tail q8 K=%d %d rows (bands=%d, final=%d, tail=%d), %s, bitwise vs %d & 129: %s\n",
                        ok ? "ok" : "FAIL", K, rows, info.bands, info.final_band_rows, int(info.short_last_tile),
                        accumulate ? "residual" : "overwrite", full_rows,
                        !triggered      ? "did not trigger bands>1 + short last tile"
                        : !same_ref     ? "different bits vs aligned banded"
                        : !same_unbanded ? "different bits vs unbanded 129"
                                        : "0.00e+00 drift");
            g_fail += !ok;
          }
        }
        CK(cudaFree(dx));
        CK(cudaFree(dy));
        CK(cudaFree(sc_mem));
        CK(cudaFree(const_cast<uint8_t*>(W.data)));
        CK(cudaFree(const_cast<uint16_t*>(W.scales)));
      }
    }
  }

  // A row with values far below its largest: binary16 over the row's scale drops bits of them (the reference
  // rounds the same way), and a row whose values are all tiny or all huge loses nothing.
  {
    const BlockType& bt = kBlockTypes[10];  // IQ2_XXS
    const int N = 24, K = 512, R = 4;
    const auto file = random_blocks(bt, size_t(N) * 2);
    const BlockMat W = up_blocks(bt.dtype, file, N);
    flyx_tensor_view view{};
    view.dtype = bt.dtype, view.ndim = 2, view.shape[0] = N, view.shape[1] = K;
    view.data = file.data(), view.nbytes = file.size();
    Vec x = randv(size_t(R) * K);
    for (int k = 0; k < K; ++k) {
      x[k] *= std::ldexp(1.0, -(k % 48));       // row 0: 48 binades
      x[size_t(K) + k] *= 1e-30;                // row 1: all tiny
      x[2 * size_t(K) + k] *= 1e30;             // row 2: all huge
      if (k % 7) x[3 * size_t(K) + k] = 0;      // row 3: mostly zeros
    }
    x[5] = 3e4;
    Vec want(size_t(R) * N);
    ops::linear_a16h(x.data(), R, K, &view, N, want.data());
    float* dx = up(x);
    float* dy = dev<float>(want.size());
    gemm_blocks(dx, K, W, K, dy, N, R, false, TL);
    const Vec got = down(dy, want.size());
    for (int r = 0; r < R; ++r)
      expect(std::string("rows over their scales: ") + (r == 0 ? "48 binades" : r == 1 ? "tiny" : r == 2 ? "huge" : "sparse"),
             Vec(got.begin() + size_t(r) * N, got.begin() + size_t(r + 1) * N),
             Vec(want.begin() + size_t(r) * N, want.begin() + size_t(r + 1) * N), 2e-5);
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  }
  {  // MXFP4's E8M0 exponents, all 256 (e < 2: a subnormal scale): blocks_pack's codes with the scales or without them;
     // its scales exact (2^(e - 128): GGML's values are twice the e2m1 codes); blocks_e8m0's bytes e, the E8M0 exponent
     // of that scale too (its bf16 exponent field plus one, the two subnormals' from the mantissa).  The planes of
     // experts with MXFP8 inputs (BlockMat::e8, the scales beside them where rounds take 8 bits) say the same.
    const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
    const size_t bytes = size_t(flyx_block_bytes(bt.dtype));
    std::vector<uint8_t> file = random_blocks(bt, 256);
    for (size_t e = 0; e < 256; ++e) file[e * bytes] = uint8_t(e);
    std::vector<uint8_t> codes(256 * 16), bare(256 * 16), e8(256);
    std::vector<uint16_t> scales(256);
    blocks_pack(bt.dtype, file.data(), 256, codes.data(), scales.data());
    blocks_pack(bt.dtype, file.data(), 256, bare.data(), nullptr);
    blocks_e8m0(file.data(), 256, e8.data());
    bool ok = codes == bare;
    for (int e = 0; e < 256; ++e) {
      const uint32_t s = scales[size_t(e)], field = (s >> 7) & 0xFFu;
      const uint32_t of_scale = field ? field + 1 : (s & 0x40u) ? 1u : 0u;
      ok = ok && e8[size_t(e)] == e && of_scale == uint32_t(e) && from_bf16(uint16_t(s)) == std::ldexp(1.0, e - 128);
    }
    std::printf("  %-4s MXFP4 exponents 0..255: the codes with or without the scales, the scales 2^(e - 128), the E8M0 "
                "plane e\n", ok ? "ok" : "FAIL");
    g_fail += !ok;
  }

  // Wide-K round verification (K = 19968, Muse 30B MLP down width: 78 blocks of 256, 20 spans with a short last span
  // of 16 groups): verifies S=1 -> S=2 windowed SMEM fallback (including U=4 -> WU=2 clamp), SplitLayout::fit
  // (Q4_K/Q5_K/Q2_K/IQ3_XXS fitting under 99 KiB at R=16), and WarpsType (warps / warps8) for IQ2_S, IQ2_XS,
  // IQ3_XXS, IQ3_S — all 0-ULP bit-identical across R = 1, 4, 8, 12, 16 and vs float64 linear_a8.
  {
    std::printf("GGML block weights, wide-K (K=19968) rounds: S=1->S=2, SplitLayout, IQ warps/warps8\n");
    seed("blocks_wide_k_19968");
    constexpr int K = 19968, N = 101, R = 16;
    const size_t sc_bytes = scratch_bytes(R, K, true, false, true, true, 0);
    unsigned char* sc_mem = dev<unsigned char>(sc_bytes);
    Scratch sc = scratch_in(sc_mem, sc_bytes, R, K, true, false, 0);
    Launch L = TL;
    L.scratch = &sc;
    const Vec x = randv(size_t(R) * K), y0 = randv(size_t(R) * N);
    const std::vector<float> y0f = as_f32(y0);
    float* dx = up(x);
    float* dy = dev<float>(size_t(R) * N);
    auto down_f32 = [&](int rows) {
      CK(cudaDeviceSynchronize());
      std::vector<float> out(size_t(rows) * N);
      CK(cuda_copy(out.data(), dy, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      return out;
    };
    const int wide_types[] = {FLYX_DT_GGML_Q4_K,    FLYX_DT_GGML_Q5_K,   FLYX_DT_GGML_Q6_K,
                              FLYX_DT_GGML_Q2_K,    FLYX_DT_GGML_IQ2_S,  FLYX_DT_GGML_IQ2_XS,
                              FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S};
    for (int dt : wide_types) {
      const BlockType& bt = block_type(dt);
      const std::string tag = std::string(bt.name) + " K=19968 ";
      const bool expect_warps = dt != FLYX_DT_GGML_Q2_K;
      const bool warps_ok = gemm_blocks_round_warps_takes(dt) == expect_warps;
      if (!warps_ok) {
        std::printf("  FAIL %swarps_takes=%d (expected %d)\n", tag.c_str(), int(gemm_blocks_round_warps_takes(dt)),
                    int(expect_warps));
        ++g_fail;
      }
      const auto file = random_blocks(bt, size_t(N) * (K / 256));
      flyx_tensor_view view{};
      view.dtype = bt.dtype, view.ndim = 2, view.shape[0] = N, view.shape[1] = K;
      view.data = file.data(), view.nbytes = file.size();
      BlockMat W = up_blocks(bt.dtype, file, N);
      W.q8 = true;
      Vec want(size_t(R) * N);
      ops::linear_a8(x.data(), R, K, &view, N, want.data());

      // Baseline: unstaged S=0 R=16 dp4a configuration where compiled, else default 16-row dispatch.
      int base_cfg = -1;
      for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
        if (kBlocksRoundConfigs[c].rows == 16 && kBlocksRoundConfigs[c].staged == 0 &&
            gemm_blocks_round_cfg_compiled(W.dtype, c)) {
          base_cfg = c;
          break;
        }
      }
      blocks_stage(dx, K, K, R, L, true);
      CK(cudaMemset(dy, 0xFF, size_t(R) * N * sizeof(float)));
      if (base_cfg >= 0) gemm_blocks_round_q8_cfg(base_cfg, W, K, dy, N, R, false, L);
      else gemm_blocks_staged(W, K, dy, N, R, false, L);
      CK(cudaGetLastError());
      const std::vector<float> ref16_f = down_f32(R);
      const Vec ref16(ref16_f.begin(), ref16_f.end());
      expect(tag + "16 rows vs float64 linear_a8", ref16, want, 2e-5);

      CK(cuda_copy(dy, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
      if (base_cfg >= 0) gemm_blocks_round_q8_cfg(base_cfg, W, K, dy, N, R, true, L);
      else gemm_blocks_staged(W, K, dy, N, R, true, L);
      CK(cudaGetLastError());
      const std::vector<float> ref16_acc = down_f32(R);

      bool cfgs_ok = true, kernels_ok = true, acc_ok = true;
      int cfg_launches = 0, kernel_launches = 0;
      for (int rows : {1, 4, 8, 12, 16}) {
        blocks_stage(dx, K, K, rows, L, true);
        for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
          if (rows > kBlocksRoundConfigs[c].rows || !gemm_blocks_round_cfg_compiled(W.dtype, c)) continue;
          CK(cudaMemset(dy, 0xFF, size_t(rows) * N * sizeof(float)));
          gemm_blocks_round_q8_cfg(c, W, K, dy, N, rows, false, L);
          CK(cudaGetLastError());
          const auto got = down_f32(rows);
          const bool eq = std::memcmp(got.data(), ref16_f.data(), got.size() * sizeof(float)) == 0;
          if (!eq && cfgs_ok)
            std::printf("    first diff: %scfg=%d (R=%d C=%d S=%d P=%d) at rows=%d\n", tag.c_str(), c,
                        kBlocksRoundConfigs[c].rows, kBlocksRoundConfigs[c].columns, kBlocksRoundConfigs[c].staged,
                        kBlocksRoundConfigs[c].parts, rows);
          cfgs_ok = cfgs_ok && eq;
          ++cfg_launches;
        }
        for (int kernel : {0, 1, 2, 3, 4, 5, 6, 7}) {
          if (!gemm_blocks_round_kernel_compiled(W.dtype, kernel, rows)) continue;
          CK(cudaMemset(dy, 0xFF, size_t(rows) * N * sizeof(float)));
          gemm_blocks_round_q8_kernel(kernel, W, K, dy, N, rows, false, L);
          CK(cudaGetLastError());
          const auto got = down_f32(rows);
          const bool eq = std::memcmp(got.data(), ref16_f.data(), got.size() * sizeof(float)) == 0;
          if (!eq && kernels_ok)
            std::printf("    first diff: %skernel=%d at rows=%d\n", tag.c_str(), kernel, rows);
          kernels_ok = kernels_ok && eq;
          ++kernel_launches;
        }
      }
      // Accumulate bit-identity at R=16 across split, warps, warps8, and staged=1 (S=1->S=2 fallback).
      blocks_stage(dx, K, K, R, L, true);
      for (int kernel : {3, 5, 6, 7}) {
        if (!gemm_blocks_round_kernel_compiled(W.dtype, kernel, R)) continue;
        CK(cuda_copy(dy, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
        gemm_blocks_round_q8_kernel(kernel, W, K, dy, N, R, true, L);
        CK(cudaGetLastError());
        const auto got = down_f32(R);
        acc_ok = acc_ok && std::memcmp(got.data(), ref16_acc.data(), got.size() * sizeof(float)) == 0;
      }
      for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
        if (kBlocksRoundConfigs[c].rows != 16 || kBlocksRoundConfigs[c].staged != 1 ||
            !gemm_blocks_round_cfg_compiled(W.dtype, c))
          continue;
        CK(cuda_copy(dy, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
        gemm_blocks_round_q8_cfg(c, W, K, dy, N, R, true, L);
        CK(cudaGetLastError());
        const auto got = down_f32(R);
        acc_ok = acc_ok && std::memcmp(got.data(), ref16_acc.data(), got.size() * sizeof(float)) == 0;
      }
      const bool all_ok = warps_ok && cfgs_ok && kernels_ok && acc_ok;
      std::printf("  %-4s %s0-ULP across %d dp4a cfgs (S=1->S=2), %d tc/split/warps kernels, acc=%s\n",
                  all_ok ? "ok" : "FAIL", tag.c_str(), cfg_launches, kernel_launches, acc_ok ? "ok" : "FAIL");
      g_fail += !all_ok;
      CK(cudaFree(const_cast<uint8_t*>(W.data)));
      CK(cudaFree(const_cast<uint16_t*>(W.scales)));
    }
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    CK(cudaFree(sc_mem));
  }
}

// The DFlash2 drafter's Q8_0 copy of its bf16 projections (quantize_q8_0): every code and scale as the
// host computes them from the bf16 rows, laid out as blocks_pack lays out a GGUF's Q8_0 blocks; a block of zeros
// takes d = 0 and codes 0.
// A stack's runs in one round launch (gemm_blocks_ops.h: round_stack_ops_<group>): for every stack of two or three
// types compiled together, every configuration of the dp4a kernel compiled for it, at the rows it holds, gives each
// run's columns the bits of the run alone; so does a stack as the engine runs it (a run before the stack's), and
// accumulating.
void test_blocks_round_stacks() {
  std::printf("GGML block weights, a stack's runs in one round launch\n");
  seed("blocks round stacks");
  const int K = 11 * 256, R = 16, widths[3] = {70, 37, 29};  // every run ends in a warp's columns past N
  const int ld = 70 + 37 + 29 + 70;                         // room for a run before the stack
  const Vec x = randv(size_t(R) * K), y0 = randv(size_t(R) * ld);
  float* dx = up(x);
  float* dy = dev<float>(size_t(R) * ld);
  auto fill = [&](int rows, bool accumulate) {
    if (accumulate)
      CK(cuda_copy(dy, std::vector<float>(y0.begin(), y0.begin() + size_t(rows) * ld).data(), size_t(rows) * ld * 4,
                   cudaMemcpyHostToDevice));
    else CK(cudaMemset(dy, 0xFF, size_t(rows) * ld * 4));
    blocks_stage(dx, K, K, rows, TL, true);
  };
  auto same_rows = [&](const Vec& got, const Vec& want, int columns, bool accumulate) {
    for (size_t i = 0; i < want.size(); ++i) {
      if (int(i % ld) < columns) {
        if (!std::isfinite(got[i]) || got[i] != want[i]) return false;
      } else if (accumulate) {
        if (got[i] != float(y0[i]) || want[i] != float(y0[i])) return false;
      } else if (!std::isnan(got[i]) || !std::isnan(want[i])) {
        return false;  // neither launch may write a padding column
      }
    }
    return true;
  };
  int stacks = 0;
  const int nt = int(std::size(kBlockTypes));
  for (int n : {2, 3})
    for (int code = 0; code < (n == 2 ? nt * nt : nt * nt * nt); ++code) {
      const BlockType* t[3] = {&kBlockTypes[code % nt], &kBlockTypes[code / nt % nt], &kBlockTypes[code / nt / nt % nt]};
      const int dtype[3] = {t[0]->dtype, t[1]->dtype, t[2]->dtype};
      if (!gemm_blocks_round_stack_compiled(dtype, n)) continue;
      ++stacks;
      BlockMat W[4];  // the stack's runs, then (W[n]) the first again, the run before it in the engine's stack
      for (int r = 0; r <= n; ++r) {
        const BlockType& bt = *t[r < n ? r : 0];
        W[r] = up_blocks(bt.dtype, random_blocks(bt, size_t(widths[r < n ? r : 0]) * K / flyx_block_values(bt.dtype)),
                         widths[r < n ? r : 0]);
        W[r].q8 = true;
      }
      int cols = 0;
      for (int r = 0; r < n; ++r) cols += W[r].rows;
      std::string tag;
      for (int r = 0; r < n; ++r) tag += std::string(r ? " then " : "") + t[r]->name;
      tag += ": ";
      auto alone = [&](const BlockMat* runs, int count, int rows, bool accumulate) {  // a launch a run
        fill(rows, accumulate);
        for (int r = 0, n0 = 0; r < count; n0 += runs[r].rows, ++r)
          gemm_blocks_staged(runs[r], K, dy + n0, ld, rows, accumulate, TL);
        CK(cudaGetLastError());
        return down(dy, size_t(rows) * ld);
      };
      bool same = true;
      int ran = 0;
      for (int rows : {1, 2, 3, 5, 8, 9, 16}) {
        const Vec want = alone(W, n, rows, false);
        for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
          if (rows > kBlocksRoundConfigs[c].rows) continue;
          fill(rows, false);
          if (!gemm_blocks_round_q8_stack_cfg(c, W, n, K, dy, ld, rows, false, TL)) continue;
          CK(cudaGetLastError());
          ++ran;
          same = same && same_rows(down(dy, size_t(rows) * ld), want, cols, false);
        }
      }
      same = same && ran > 0;
      std::printf("  %-4s %severy configuration compiled for it (%d launches) gives the bits of a launch a run\n",
                  same ? "ok" : "FAIL", tag.c_str(), ran);
      g_fail += !same;
      BlockMat engine[4] = {W[n]};  // the first type's run, then the stack
      for (int r = 0; r < n; ++r) engine[r + 1] = W[r];
      for (bool accumulate : {false, true})
        for (int rows : {1, 4, 8}) {
          const Vec want = alone(engine, n + 1, rows, accumulate);
          fill(rows, accumulate);
          gemm_blocks_staged_runs(engine, n + 1, K, dy, ld, rows, accumulate, TL);
          CK(cudaGetLastError());
          const bool match = same_rows(down(dy, size_t(rows) * ld), want, W[n].rows + cols, accumulate);
          std::printf("  %-4s %safter a run of the first type, as the engine runs it, %d rows%s\n",
                      match ? "ok" : "FAIL", tag.c_str(), rows, accumulate ? ", accumulating" : "");
          g_fail += !match;
        }
      for (int r = 0; r <= n; ++r) {
        CK(cudaFree(const_cast<uint8_t*>(W[r].data)));
        CK(cudaFree(const_cast<uint16_t*>(W[r].scales)));
      }
    }
  std::printf("  %-4s stacks compiled: %d\n", stacks ? "ok" : "FAIL", stacks);
  g_fail += !stacks;
  CK(cudaFree(dx));
  CK(cudaFree(dy));
}

// A round's GLU in its gate|up GEMM (Launch::glu): the 8-bit rows swiglu_split leaves, bit for bit (integers,
// scales, sums), and the gate|up rows as without it (when write_y = true) or untouched poisoned dy (when write_y =
// false), from every dp4a configuration compiled with the GLU that holds the round's rows (up to 8 rows), the gate
// and up of one type (one run, one launch) or of two (a launch each); as the engine runs it where
// gemm_blocks_round_glu_takes says it can; and Muse-like K = 6656 at rows = 8 with SMEM and cap guards.
void test_blocks_round_glu() {
  std::printf("GGML block weights, a round's GLU in its gate|up GEMM\n");
  seed("blocks round glu");
  int dev_id = 0, sm_count = 0;
  CK(cudaGetDevice(&dev_id));
  CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev_id));
  int gpu_tuning_arch = 0;
  const int gpu_tuning = gemm_tuning_auto(prop.name, prop.major * 10 + prop.minor, compiled_arch(), &gpu_tuning_arch);
  // Wide I fills all device SMs (I / 32 >= sm_count), exceeds 2048 so up is never stacked after gate, and puts
  // 2 * I > 5120 so wide-layer R = 5..8 one-pass dp4a rules (r8x0x0s16) activate in the engine check.
  const int K = 4 * 256, I = std::max(3072, ((sm_count + 1) / 2) * 64), ld = 2 * I + 64;
  unsigned char* local_sc_mem = nullptr;
  Scratch local_sc{};
  Launch base_L = TL;
  if (TL.scratch->q8_glu_cap < size_t(8) * size_t(I) || TL.scratch->q8_round_cap < size_t(8) * size_t(K)) {
    const int sc_k = std::max(K, I);
    const size_t sc_bytes = scratch_bytes(16, sc_k, true, false, true, true, 0);
    local_sc_mem = dev<unsigned char>(sc_bytes);
    local_sc = scratch_in(local_sc_mem, sc_bytes, 16, sc_k, true, false, 0);
    base_L.scratch = &local_sc;
  }
  const Scratch& sc = *base_L.scratch;
  const Vec x = randv(size_t(16) * K);
  float* dx = up(x);
  float* dy = dev<float>(size_t(16) * ld);
  float* d_act_ref = dev<float>(size_t(16) * I);
  float* d_act_got = dev<float>(size_t(16) * I);
  auto read_bits = [&](const float* p, size_t cnt) {
    std::vector<uint32_t> bits(cnt);
    CK(cuda_copy(bits.data(), p, cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return bits;
  };
  struct Q8Bytes {
    std::vector<int8_t> q;
    std::vector<float> d, s;
    bool operator==(const Q8Bytes& o) const {
      return q == o.q && d.size() == o.d.size() && !std::memcmp(d.data(), o.d.data(), d.size() * 4) &&
             s.size() == o.s.size() && !std::memcmp(s.data(), o.s.data(), s.size() * 4);
    }
  };
  auto read_q8 = [&](const int8_t* q, const float* d, const float* s, int rows, int inter) {
    Q8Bytes b;
    b.q.resize(size_t(rows) * inter);
    b.d.resize(size_t(rows) * inter / 32);
    b.s.resize(size_t(rows) * inter / 16);
    CK(cuda_copy(b.q.data(), q, b.q.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(b.d.data(), d, b.d.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(b.s.data(), s, b.s.size() * 4, cudaMemcpyDeviceToHost));
    return b;
  };
  auto check_y = [&](const std::vector<uint32_t>& want_y, int rows, int inter, int n, bool write_y) {
    const std::vector<uint32_t> got = read_bits(dy, size_t(rows) * ld);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < 2 * inter; ++c) {
        const uint32_t g = got[size_t(r) * ld + c];
        const bool expect_written = write_y || (n == 2 && c < inter);
        const uint32_t w = expect_written ? want_y[size_t(r) * ld + c] : 0xFFFFFFFFu;
        if (g != w) return false;
      }
      for (int c = 2 * inter; c < ld; ++c)
        if (got[size_t(r) * ld + c] != 0xFFFFFFFFu) return false;
    }
    return true;
  };
  auto start = [&](const Launch& on, int rows, int inter) {  // the round's staged rows, the outputs poisoned
    const Scratch& s_on = *on.scratch;
    blocks_stage(dx, K, K, rows, on, true);
    CK(cudaMemset(dy, 0xFF, size_t(rows) * ld * 4));
    CK(cudaMemset(d_act_got, 0xA5, size_t(rows) * inter * 4));
    CK(cudaMemset(s_on.q8_glu, 0x55, size_t(rows) * inter));
    CK(cudaMemset(s_on.q8_glu_scale, 0x55, size_t(rows) * inter / 32 * 4));
    CK(cudaMemset(s_on.q8_glu_sums, 0x55, size_t(rows) * inter / 16 * 4));
  };
  const int pairs[][2] = {{FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_XXS},
                          {FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ3_S},
                          {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q6_K},
                          {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_Q4_0}};
  for (const auto& pr : pairs) {
    const BlockType &bg = block_type(pr[0]), &bu = block_type(pr[1]);
    const int n = pr[0] == pr[1] ? 1 : 2;
    BlockMat W[2];
    if (n == 1) {
      W[0] = up_blocks(bg.dtype, random_blocks(bg, size_t(2) * I * K / flyx_block_values(bg.dtype)), 2 * I);
    } else {
      W[0] = up_blocks(bg.dtype, random_blocks(bg, size_t(I) * K / flyx_block_values(bg.dtype)), I);
      W[1] = up_blocks(bu.dtype, random_blocks(bu, size_t(I) * K / flyx_block_values(bu.dtype)), I);
    }
    for (int r = 0; r < n; ++r) W[r].q8 = true;
    const std::string tag = std::string(bg.name) + (n == 1 ? " gate|up: " : std::string(" gate, ") + bu.name + " up: ");
    bool same = true;
    int ran = 0, engine = 0;
    for (const int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH}) {
      for (int rows : {1, 2, 4, 5, 8}) {
        start(base_L, rows, I);
        gemm_blocks_staged_runs(W, n, K, dy, ld, rows, false, base_L);
        swiglu_split(dy, ld, I, rows, base_L, true, d_act_ref, {}, act);
        CK(cudaGetLastError());
        const Q8Bytes want_q8 = read_q8(sc.q8, sc.q8_scale, sc.q8_sums, rows, I);
        const std::vector<uint32_t> want_y = read_bits(dy, size_t(rows) * ld);
        const std::vector<uint32_t> want_act = read_bits(d_act_ref, size_t(rows) * I);
        for (const bool write_y : {false, true}) {
          const RoundGlu glu{dy, ld, I, act, false, d_act_got, write_y};
          Launch L = base_L;
          L.glu = &glu;
          for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
            const BlocksRoundConfig& k = kBlocksRoundConfigs[c];
            if (rows > k.rows || k.rows > 8 || k.parts != 1 || k.staged == 2) continue;
            const bool compiled = n == 1 ? gemm_blocks_round_glu_compiled(W[0].dtype, c)
                                         : (gemm_blocks_round_cfg_compiled(W[0].dtype, c) &&
                                            gemm_blocks_round_glu_compiled(W[1].dtype, c));
            if (!compiled) continue;
            start(base_L, rows, I);
            for (int r = 0, n0 = 0; r < n; n0 += W[r].rows, ++r)
              gemm_blocks_round_q8_cfg(c, W[r], K, dy + n0, ld, rows, false, L);
            CK(cudaGetLastError());
            ++ran;
            const bool ok = read_q8(sc.q8_glu, sc.q8_glu_scale, sc.q8_glu_sums, rows, I) == want_q8 &&
                            read_bits(d_act_got, size_t(rows) * I) == want_act && check_y(want_y, rows, I, n, write_y);
            if (!ok && same)
              std::printf("  (first difference: %d rows, cfg %d, act %d, write_y %d)\n", rows, c, act, int(write_y));
            same = same && ok;
          }
          const int tunings[2] = {-1, gpu_tuning};
          const int n_tunings = gpu_tuning >= 0 ? 2 : 1;
          for (int ti = 0; ti < n_tunings; ++ti) {
            const int tuning = tunings[ti];
            KernelOptions o = *base_L.opt;
            o.tuning = tuning;
            o.tuning_arch = tuning >= 0 ? gpu_tuning_arch : 0;
            o.pdl = tuning >= 0 && gemm_tuning_pdl(tuning);
            Launch eng_base = base_L;
            eng_base.opt = &o;
            if (!gemm_blocks_round_glu_takes(W, n, rows, I, eng_base, K)) continue;
            Launch eng_L = eng_base;
            eng_L.glu = &glu;
            start(eng_base, rows, I);
            gemm_blocks_staged_runs(W, n, K, dy, ld, rows, false, eng_L);
            CK(cudaGetLastError());
            ++engine;
            const bool ok = read_q8(sc.q8_glu, sc.q8_glu_scale, sc.q8_glu_sums, rows, I) == want_q8 &&
                            read_bits(d_act_got, size_t(rows) * I) == want_act && check_y(want_y, rows, I, n, write_y);
            if (!ok && same)
              std::printf("  (first difference: %d rows, engine tuning %d, act %d, write_y %d)\n", rows, tuning, act,
                          int(write_y));
            same = same && ok;
          }
        }
      }
    }
    same = same && ran > 0;
    std::printf("  %-4s %sswiglu_split's 8-bit rows (R=1..8, write_y off/on, SiLU/GELU; %d launches, %d engine)\n",
                same ? "ok" : "FAIL", tag.c_str(), ran, engine);
    g_fail += !same;
    for (int r = 0; r < n; ++r) {
      CK(cudaFree(const_cast<uint8_t*>(W[r].data)));
      CK(cudaFree(const_cast<uint16_t*>(W[r].scales)));
    }
  }

  // Muse-like K = 6656 at rows = 8: verifies opt-in SMEM launch (65-77 KB on 99 KiB GPUs), 0-ULP q8_glu with
  // write_y = false (untouched poisoned dy), and SMEM overflow / q8_glu_cap multi-row rejection guards.
  {
    const int K_muse = 6656, I_muse = std::max(4096, ((sm_count + 1) / 2) * 64), ld_muse = 2 * I_muse;
    const int sc_k = std::max(K_muse, I_muse);
    const size_t sc_bytes = scratch_bytes(16, sc_k, true, false, true, true, 0);
    unsigned char* sc_mem = dev<unsigned char>(sc_bytes);
    Scratch muse_sc = scratch_in(sc_mem, sc_bytes, 16, sc_k, true, false, 0);
    Launch muse_L = base_L;
    muse_L.scratch = &muse_sc;
    const Vec xm = randv(size_t(8) * K_muse);
    float* dxm = up(xm);
    float* dym = dev<float>(size_t(8) * ld_muse);
    KernelOptions tuned_opt = *base_L.opt;
    tuned_opt.tuning = gpu_tuning;
    tuned_opt.tuning_arch = gpu_tuning >= 0 ? gpu_tuning_arch : 0;
    tuned_opt.pdl = gpu_tuning >= 0 && gemm_tuning_pdl(gpu_tuning);
    Launch muse_tuned = muse_L;
    muse_tuned.opt = &tuned_opt;
    for (const int dt : {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_Q4_K}) {
      const BlockType& bt = block_type(dt);
      BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(2) * I_muse * K_muse / flyx_block_values(bt.dtype)),
                             2 * I_muse);
      W.q8 = true;
      blocks_stage(dxm, K_muse, K_muse, 8, muse_L, true);
      CK(cudaMemset(dym, 0xFF, size_t(8) * ld_muse * 4));
      gemm_blocks_staged_runs(&W, 1, K_muse, dym, ld_muse, 8, false, muse_L);
      swiglu_split(dym, ld_muse, I_muse, 8, muse_L, true);
      CK(cudaGetLastError());
      const Q8Bytes want_q8 = read_q8(muse_sc.q8, muse_sc.q8_scale, muse_sc.q8_sums, 8, I_muse);
      const RoundGlu glu{dym, ld_muse, I_muse, FLYX_MOE_SWIGLU, false, nullptr, false};
      Launch L = muse_L;
      L.glu = &glu;
      bool bit_ok = true;
      int ran = 0;
      for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
        const BlocksRoundConfig& k = kBlocksRoundConfigs[c];
        if (k.rows != 8 || k.parts != 1 || k.staged == 2 || !gemm_blocks_round_glu_compiled(W.dtype, c)) continue;
        blocks_stage(dxm, K_muse, K_muse, 8, muse_L, true);
        CK(cudaMemset(dym, 0xFF, size_t(8) * ld_muse * 4));
        CK(cudaMemset(muse_sc.q8_glu, 0x55, size_t(8) * I_muse));
        CK(cudaMemset(muse_sc.q8_glu_scale, 0x55, size_t(8) * I_muse / 32 * 4));
        CK(cudaMemset(muse_sc.q8_glu_sums, 0x55, size_t(8) * I_muse / 16 * 4));
        gemm_blocks_round_q8_cfg(c, W, K_muse, dym, ld_muse, 8, false, L);
        CK(cudaGetLastError());
        ++ran;
        const std::vector<uint32_t> y_bits = read_bits(dym, size_t(8) * ld_muse);
        const bool y_clean = std::all_of(y_bits.begin(), y_bits.end(), [](uint32_t v) { return v == 0xFFFFFFFFu; });
        bit_ok = bit_ok && y_clean &&
                 (read_q8(muse_sc.q8_glu, muse_sc.q8_glu_scale, muse_sc.q8_glu_sums, 8, I_muse) == want_q8);
      }
      // Engine check on this GPU's tuning table (including SMEM overflow guard and q8_glu_cap guard).
      bool guard_ok = true;
      if (gemm_blocks_round_glu_takes(&W, 1, 8, I_muse, muse_tuned, K_muse)) {
        Launch L_eng = muse_tuned;
        L_eng.glu = &glu;
        blocks_stage(dxm, K_muse, K_muse, 8, muse_tuned, true);
        CK(cudaMemset(dym, 0xFF, size_t(8) * ld_muse * 4));
        CK(cudaMemset(muse_sc.q8_glu, 0x55, size_t(8) * I_muse));
        CK(cudaMemset(muse_sc.q8_glu_scale, 0x55, size_t(8) * I_muse / 32 * 4));
        CK(cudaMemset(muse_sc.q8_glu_sums, 0x55, size_t(8) * I_muse / 16 * 4));
        gemm_blocks_staged_runs(&W, 1, K_muse, dym, ld_muse, 8, false, L_eng);
        CK(cudaGetLastError());
        const std::vector<uint32_t> y_bits = read_bits(dym, size_t(8) * ld_muse);
        const bool y_clean = std::all_of(y_bits.begin(), y_bits.end(), [](uint32_t v) { return v == 0xFFFFFFFFu; });
        bit_ok = bit_ok && y_clean &&
                 (read_q8(muse_sc.q8_glu, muse_sc.q8_glu_scale, muse_sc.q8_glu_sums, 8, I_muse) == want_q8);
        // Oversized K (32768 -> >= 294 KB SMEM at R=8) must be rejected by staged SMEM guard.
        guard_ok = guard_ok && !gemm_blocks_round_glu_takes(&W, 1, 8, I_muse, muse_tuned, 32768);
      }
      // q8_glu_cap sized for 1 row alone must reject multi-row rounds.
      Scratch tight_sc = muse_sc;
      tight_sc.q8_glu_cap = size_t(I_muse);
      Launch L_tight = muse_tuned;
      L_tight.scratch = &tight_sc;
      guard_ok = guard_ok && !gemm_blocks_round_glu_takes(&W, 1, 2, I_muse, L_tight, K_muse) &&
                 !gemm_blocks_round_glu_takes(&W, 1, 8, I_muse, L_tight, K_muse);
      const bool ok = bit_ok && guard_ok;
      std::printf("  %-4s %s Muse K=%d R=8 write_y=0 + SMEM/cap guards (%d launches)\n", ok ? "ok" : "FAIL", bt.name,
                  K_muse, ran);
      g_fail += !ok;
      CK(cudaFree(const_cast<uint8_t*>(W.data)));
      CK(cudaFree(const_cast<uint16_t*>(W.scales)));
    }
    CK(cudaFree(dxm));
    CK(cudaFree(dym));
    CK(cudaFree(sc_mem));
  }

  // Narrow intermediate (I = 640, e.g. Flash-Next shared expert): gemm_blocks_round_glu_takes rejects when
  // I / 32 < sm_count, and the fused RoundGlu vs unfused gemm_blocks_staged_runs + swiglu_split paths remain
  // bit-identical.
  {
    const int I_narrow = 640;
    for (const int dt : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_Q4_K}) {
      const BlockType& bt = block_type(dt);
      BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(2) * I_narrow * K / flyx_block_values(bt.dtype)),
                             2 * I_narrow);
      W.q8 = true;
      const bool takes = gemm_blocks_round_glu_takes(&W, 1, 1, I_narrow, base_L, K);
      const bool occ_ok = (I_narrow / 32 < sm_count) ? !takes : true;
      start(base_L, 1, I_narrow);
      gemm_blocks_staged_runs(&W, 1, K, dy, ld, 1, false, base_L);
      swiglu_split(dy, ld, I_narrow, 1, base_L, true);
      CK(cudaGetLastError());
      const Q8Bytes want_q8 = read_q8(sc.q8, sc.q8_scale, sc.q8_sums, 1, I_narrow);
      const RoundGlu glu{dy, ld, I_narrow};
      Launch L = base_L;
      L.glu = &glu;
      bool bit_ok = true;
      int ran = 0;
      for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
        const BlocksRoundConfig& k = kBlocksRoundConfigs[c];
        if (k.rows > 8 || k.parts != 1 || k.staged == 2 || !gemm_blocks_round_glu_compiled(W.dtype, c)) continue;
        start(base_L, 1, I_narrow);
        gemm_blocks_round_q8_cfg(c, W, K, dy, ld, 1, false, L);
        CK(cudaGetLastError());
        ++ran;
        const std::vector<uint32_t> y_bits = read_bits(dy, size_t(ld));
        const bool y_clean = std::all_of(y_bits.begin(), y_bits.end(), [](uint32_t v) { return v == 0xFFFFFFFFu; });
        bit_ok = bit_ok && y_clean && (read_q8(sc.q8_glu, sc.q8_glu_scale, sc.q8_glu_sums, 1, I_narrow) == want_q8);
      }
      const bool ok = occ_ok && bit_ok && ran > 0;
      std::printf("  %-4s %s narrow I=%d occupancy (%s on %d SMs) & bit-identity (%d launches)\n",
                  ok ? "ok" : "FAIL", bt.name, I_narrow, takes ? "fused" : "unfused", sm_count, ran);
      g_fail += !ok;
      CK(cudaFree(const_cast<uint8_t*>(W.data)));
      CK(cudaFree(const_cast<uint16_t*>(W.scales)));
    }
  }
  if (local_sc_mem) CK(cudaFree(local_sc_mem));
  CK(cudaFree(dx));
  CK(cudaFree(dy));
  CK(cudaFree(d_act_ref));
  CK(cudaFree(d_act_got));
}

// A stack's narrow launches on a side stream beside its wide ones (Launch::side): the bits of one stream, with the
// defaults' rules and with this GPU's table (where its rounds of 9-16 rows take the split kernel, whose sums and
// counters on the side stream are its own: side_scratch).
void test_blocks_round_side() {
  std::printf("GGML block weights, a stack's narrow launches on a side stream\n");
  seed("blocks round side");
  const int K = 4 * 256, n = 3, widths[n] = {3072, 96, 1024};  // a wide run, then narrow ones of other types
  const int dtypes[n] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_IQ4_XS};
  const int ld = 3072 + 96 + 1024;
  BlockMat W[n];
  for (int r = 0; r < n; ++r) {
    const BlockType& bt = block_type(dtypes[r]);
    W[r] = up_blocks(bt.dtype, random_blocks(bt, size_t(widths[r]) * K / flyx_block_values(bt.dtype)), widths[r]);
    W[r].q8 = true;
  }
  const Vec x = randv(size_t(16) * K);
  float* dx = up(x);
  float* dy = dev<float>(size_t(16) * ld);
  SideStream side;
  CK(cudaStreamCreateWithFlags(&side.st, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&side.fork, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&side.join, cudaEventDisableTiming));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  for (int tuning : {-1, gemm_tuning_for(prop.name, prop.major * 10 + prop.minor)}) {
    KernelOptions o;
    o.tuning = tuning;
    o.pdl = tuning >= 0 && gemm_tuning_pdl(tuning);
    Launch one = TL, two = TL;
    one.opt = two.opt = &o;
    two.side = &side;
    for (int rows : {1, 4, 8, 9, 16}) {
      auto run = [&](const Launch& on) {
        blocks_stage(dx, K, K, rows, on, true);
        CK(cudaMemset(dy, 0xFF, size_t(rows) * ld * 4));
        gemm_blocks_staged_runs(W, n, K, dy, ld, rows, false, on);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        return down(dy, size_t(rows) * ld);
      };
      const Vec want = run(one), got = run(two);
      expect(std::string("tuning ") + std::to_string(tuning) + ", " + std::to_string(rows) +
                 " rows: the bits of one stream",
             got, want, 0);
    }
  }
  CK(cudaEventDestroy(side.fork));
  CK(cudaEventDestroy(side.join));
  CK(cudaStreamDestroy(side.st));
  for (int r = 0; r < n; ++r) {
    CK(cudaFree(const_cast<uint8_t*>(W[r].data)));
    CK(cudaFree(const_cast<uint16_t*>(W[r].scales)));
  }
  CK(cudaFree(dx));
  CK(cudaFree(dy));
}

namespace {
// The group tests' six runs: each run's columns and the input whose rows it reads.
constexpr int kGroupWidths[kRoundGroupRuns] = {70, 5, 37, 9, 29, 12};
constexpr int kGroupInputOf[kRoundGroupRuns] = {0, 0, 1, 1, 2, 2};

// n floats on the device as their bits, once the device's work is done.
std::vector<uint32_t> device_words(const float* p, size_t n) {
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<uint32_t> v(n);
  CK(cuda_copy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return v;
}
}  // namespace

// A group's runs in one round launch (gemm_blocks_round_group): for every block type compiled for it, six runs (and
// one, and four) whose widths end in a warp's columns and in a tile's columns past N, on the rows of three inputs
// (and one, and two) staged one after the other, each run into rows of its own.  Every dp4a configuration compiled
// for groups at the rows it holds, the split kernels either way round and the launch the rules choose (the GPU's
// table's, and the defaults', whose tensor-core kernels a group does not have it runs as one split launch) give each
// run's columns the bits of a launch of that run alone on its input's rows (gemm_blocks_staged), and write nothing
// past a run's columns; a round's rows are the first rows of a round of 16; and 16 rows agree with float64.
void test_blocks_round_group() {
  std::printf("GGML block weights, a group's runs in one round launch\n");
  seed("blocks round group");
  int types = 0;
  for (const BlockType& bt : kBlockTypes) {
    if (!gemm_blocks_round_group_compiled(bt.dtype)) continue;
    ++types;
    constexpr int kRuns = kRoundGroupRuns, kInputs = kRoundGroupInputs, R = 16;
    const int K = 11 * 256;  // 88 groups of 32: three spans, the last one short
    BlockMat W[kRuns];
    std::vector<uint8_t> file[kRuns];
    flyx_tensor_view view[kRuns];
    int at[kRuns], ld[kRuns], floats = 0;  // run i's rows: R of ld[i] floats from at[i], three columns past its own
    for (int i = 0; i < kRuns; ++i) {
      file[i] = random_blocks(bt, size_t(kGroupWidths[i]) * K / flyx_block_values(bt.dtype));
      W[i] = up_blocks(bt.dtype, file[i], kGroupWidths[i]);
      W[i].q8 = true;
      view[i] = {};
      view[i].dtype = bt.dtype, view[i].ndim = 2, view[i].shape[0] = kGroupWidths[i], view[i].shape[1] = K;
      view[i].data = file[i].data(), view[i].nbytes = file[i].size();
      ld[i] = kGroupWidths[i] + 3;
      at[i] = floats;
      floats += R * ld[i];
    }
    Vec x[kInputs];
    float* dx[kInputs];
    for (int g = 0; g < kInputs; ++g) dx[g] = up(x[g] = randv(size_t(R) * K));
    float* dy = dev<float>(size_t(floats));
    const std::string tag = std::string(bt.name) + ": ";
    auto on_input = [&](int g, int rows, auto&& f) {  // f on the scratch whose rows are input g's
      const Scratch in = group_input(*TL.scratch, g, rows, K);
      Launch L = TL;
      L.scratch = &in;
      f(L);
    };
    auto bits = [&] { return device_words(dy, size_t(floats)); };  // every run's rows, the columns past them too
    std::vector<uint32_t> full;  // 6 runs of 3 inputs, 16 rows, a launch a run
    const int cases[][2] = {{6, 3}, {6, 1}, {4, 2}, {1, 1}};  // runs, inputs
    for (const auto& c : cases) {
      const int n = c[0], inputs = c[1];
      RoundGroupRun runs[kRuns];
      for (int i = 0; i < n; ++i) runs[i] = RoundGroupRun{W[i], kGroupInputOf[i] % inputs, dy + at[i], ld[i]};
      auto fresh = [&](int rows) {  // the inputs staged, every output a NaN
        CK(cudaMemset(dy, 0xFF, size_t(floats) * 4));
        for (int g = 0; g < inputs; ++g)
          on_input(g, rows, [&](const Launch& L) { blocks_stage(dx[g], K, K, rows, L, true); });
      };
      bool same_cfg = true, same_split = true, same_rules = true, same_defaults = true, rows_of_16 = true,
           asks = true;
      int ran_cfg = 0, ran_split = 0, one_launch = 0, lacked = 0, lacked_one = 0;
      // blocks_ahead asks from the blocks its caller gives (a GPU's table's count in the backend): 8 here.
      // The defaults' rules (no GPU's table), which name the rows in the MMA's first operand for these columns from 7
      // rows on: a kernel a group does not have, so the group runs the split kernel there.
      KernelOptions defaults_opts = opts(TL);
      defaults_opts.tuning = -1;
      Launch DL = TL;
      DL.opt = &defaults_opts;
      int columns = 0;
      for (int i = 0; i < n; ++i) columns += kGroupWidths[i];
      for (int rows : {16, 1, 2, 3, 4, 5, 8, 9}) {
        fresh(rows);
        for (int i = 0; i < n; ++i)
          on_input(runs[i].input, rows, [&](const Launch& L) {
            gemm_blocks_staged(runs[i].W, K, runs[i].y, runs[i].ldy, rows, false, L);
          });
        const std::vector<uint32_t> want = bits();
        if (n == 6 && inputs == 3 && rows == 16) full = want;
        if (n == 6 && inputs == 3)
          for (int i = 0; i < n; ++i)
            rows_of_16 = rows_of_16 && std::equal(want.begin() + at[i], want.begin() + at[i] + rows * ld[i],
                                                  full.begin() + at[i]);
        // Each way as a launch of its own and as one whose weights were asked of L2 ahead (blocks_ahead: the
        // runs' payloads and scales, and ranges it asks nothing or less of: off a 16-byte boundary, a ragged end).
        for (bool asked : {false, true}) {
          auto ask = [&] {
            if (!asked) return;
            L2Ranges r;
            for (int i = 0; i < n && i < 4; ++i) r.add(runs[i].W, K);
            r.add(runs[0].W.data + 4, 1000);
            r.add(runs[0].W.data, 16390);
            r.add(nullptr, 64);
            asks = asks && blocks_ahead(r, TL, 8) == sm90_or_newer();
          };
          for (int cfg = 0; cfg < kBlocksRoundConfigCount; ++cfg) {
            fresh(rows);
            ask();
            if (!gemm_blocks_round_group_cfg(cfg, runs, n, inputs, K, rows, TL, asked)) continue;
            ++ran_cfg;
            same_cfg = same_cfg && bits() == want;
          }
          for (bool columns : {false, true}) {
            fresh(rows);
            ask();
            if (!gemm_blocks_round_group_split(columns, runs, n, inputs, K, rows, TL, asked)) continue;
            ++ran_split;
            same_split = same_split && bits() == want;
          }
          fresh(rows);
          ask();
          one_launch += !asked && gemm_blocks_round_group_takes(runs, n, inputs, K, rows, TL);
          gemm_blocks_round_group(runs, n, inputs, K, rows, TL, asked);
          same_rules = same_rules && bits() == want;
          fresh(rows);
          ask();
          const int rule_kernel = gemm_blocks_round_default_kernel(-1, -1, bt.dtype, columns, rows);
          if (!asked && rule_kernel != 0 && rule_kernel != 3 && rule_kernel != 4 &&
              gemm_blocks_round_kernel_compiled(bt.dtype, 3, rows)) {
            ++lacked;
            lacked_one += gemm_blocks_round_group_takes(runs, n, inputs, K, rows, DL);
          }
          gemm_blocks_round_group(runs, n, inputs, K, rows, DL, asked);
          same_defaults = same_defaults && bits() == want;
        }
      }
      const std::string what = tag + std::to_string(n) + " runs on " + std::to_string(inputs) + " inputs: ";
      // A split launch is asked for where the loaded code has a split kernel of the type at one of these rows (a
      // pruned build compiles them by the tables that its code runs, and may compile none).
      const bool need_split = gemm_blocks_round_kernel_compiled(bt.dtype, 3, 8) ||
                              gemm_blocks_round_kernel_compiled(bt.dtype, 3, 16) ||
                              gemm_blocks_round_kernel_compiled(bt.dtype, 4, 8);
      const bool split_ok = same_split && (ran_split > 0 || !need_split);
      std::printf("  %-4s %severy dp4a configuration compiled for groups (%d launches, half of them asked ahead) "
                  "gives the bits of a launch a run\n", same_cfg && ran_cfg ? "ok" : "FAIL", what.c_str(), ran_cfg);
      std::printf("  %-4s %sthe split kernels (%d launches, half of them asked ahead) give the bits of a launch a "
                  "run\n", split_ok ? "ok" : "FAIL", what.c_str(), ran_split);
      std::printf("  %-4s %sas the rules run it (one launch at %d of 8 row counts), asked ahead or not: the bits of "
                  "a launch a run\n", same_rules ? "ok" : "FAIL", what.c_str(), one_launch);
      const bool defaults_ok = same_defaults && lacked_one == lacked && (lacked > 0 || !need_split);
      std::printf("  %-4s %sas the defaults' rules run it, asked ahead or not: the bits of a launch a run, and one "
                  "launch at each of the %d row counts whose rule names a tensor-core kernel a group does not have\n",
                  defaults_ok ? "ok" : "FAIL", what.c_str(), lacked);
      {  // with no blocks to ask from (the options' default count) or no bytes, nothing is launched
        L2Ranges some, none;
        some.add(runs[0].W, K);
        asks = asks && !blocks_ahead(some, TL, 0) && !blocks_ahead(none, TL, 8);
        CK(cudaGetLastError());
      }
      std::printf("  %-4s %sblocks_ahead asks where it has blocks to ask from and bytes (sm_90 on), else launches "
                  "nothing\n", asks ? "ok" : "FAIL", what.c_str());
      g_fail += !(same_cfg && ran_cfg) + !split_ok + !same_rules + !defaults_ok + !asks;
      if (n == 6 && inputs == 3) {
        std::printf("  %-4s %sa round's rows are the first rows of a round of 16\n", rows_of_16 ? "ok" : "FAIL",
                    what.c_str());
        g_fail += !rows_of_16;
      }
    }
    for (int i = 0; i < kRuns; ++i) {  // those bits against float64, each run's input rounded to 8 bits (linear_a8)
      Vec want(size_t(R) * kGroupWidths[i]), got(want.size());
      ops::linear_a8(x[kGroupInputOf[i]].data(), R, K, &view[i], kGroupWidths[i], want.data());
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < kGroupWidths[i]; ++c) {
          float v;
          std::memcpy(&v, &full[size_t(at[i]) + size_t(r) * ld[i] + c], 4);
          got[size_t(r) * kGroupWidths[i] + c] = v;
        }
      expect(tag + "run " + std::to_string(i) + " (" + std::to_string(kGroupWidths[i]) + " columns, input " +
                 std::to_string(kGroupInputOf[i]) + "), 16 rows",
             got, want, 2e-5);
    }
    for (int i = 0; i < kRuns; ++i) {
      CK(cudaFree(const_cast<uint8_t*>(W[i].data)));
      CK(cudaFree(const_cast<uint16_t*>(W[i].scales)));
    }
    for (int g = 0; g < kInputs; ++g) CK(cudaFree(dx[g]));
    CK(cudaFree(dy));
  }
  std::printf("  %-4s block types compiled for groups: %d\n", types ? "ok" : "FAIL", types);
  g_fail += !types;
}

// A group's split launch whose inputs' rows a block cannot hold with their scales (SplitLayout::fit): K 8192 (eight
// spans), three inputs of 16 rows (and of 9) are 112,512 bytes with the scales, 99,840 without, so a GPU with 99 KiB
// a block (sm_86, sm_89, sm_120) reads every tile's scales from its own input's rows where they lie.  Six runs give
// each run's columns the bits of a launch of that run alone on its input's rows (gemm_blocks_staged) and write
// nothing past them.
void test_blocks_round_group_long_k() {
  std::printf("GGML block weights, a group's split launch past a block's shared memory\n");
  seed("blocks round group long k");
  constexpr int kRuns = kRoundGroupRuns, kInputs = kRoundGroupInputs, R = 16;
  const int K = 32 * 256;
  int optin = 0;
  CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  // A scratch of its own whose round stages the three inputs' 16 rows of K.
  ScratchRoom room;
  room.round_q8 = size_t(kInputs) * R * K;
  const size_t bytes = scratch_bytes(16, K, true, false, true, true, kPlanesStaged, room);
  unsigned char* mem = dev<unsigned char>(bytes);
  CK(cudaMemset(mem, 0, bytes));  // the tiles' counters start at zero
  const Scratch sc = scratch_carve(mem, bytes, 16, K, true, false, true, true, kPlanesStaged, room);
  Launch GL = TL;
  GL.scratch = &sc;
  for (const BlockType& bt : kBlockTypes) {
    // (a pruned build compiles the split kernel by the tables that its code runs, and may compile none)
    if (!gemm_blocks_round_group_compiled(bt.dtype) || !gemm_blocks_round_kernel_compiled(bt.dtype, 3, R)) continue;
    BlockMat W[kRuns];
    std::vector<uint8_t> file[kRuns];
    int at[kRuns], ld[kRuns], floats = 0;  // run i's rows: R of ld[i] floats from at[i], three columns past its own
    for (int i = 0; i < kRuns; ++i) {
      file[i] = random_blocks(bt, size_t(kGroupWidths[i]) * K / flyx_block_values(bt.dtype));
      W[i] = up_blocks(bt.dtype, file[i], kGroupWidths[i]);
      W[i].q8 = true;
      ld[i] = kGroupWidths[i] + 3;
      at[i] = floats;
      floats += R * ld[i];
    }
    float* dx[kInputs];
    for (int g = 0; g < kInputs; ++g) dx[g] = up(randv(size_t(R) * K));
    float* dy = dev<float>(size_t(floats));
    RoundGroupRun runs[kRuns];
    for (int i = 0; i < kRuns; ++i) runs[i] = RoundGroupRun{W[i], kGroupInputOf[i], dy + at[i], ld[i]};
    auto on_input = [&](int g, int rows, auto&& f) {  // f on the scratch whose rows are input g's
      const Scratch in = group_input(sc, g, rows, K);
      Launch L = GL;
      L.scratch = &in;
      f(L);
    };
    auto fresh = [&](int rows) {  // the inputs staged, every output a NaN
      CK(cudaMemset(dy, 0xFF, size_t(floats) * 4));
      for (int g = 0; g < kInputs; ++g)
        on_input(g, rows, [&](const Launch& L) { blocks_stage(dx[g], K, K, rows, L, true); });
    };
    auto bits = [&] { return device_words(dy, size_t(floats)); };  // every run's rows, the columns past them too
    bool same = true;
    int ran = 0;
    for (int rows : {16, 9}) {
      fresh(rows);
      for (int i = 0; i < kRuns; ++i)
        on_input(runs[i].input, rows, [&](const Launch& L) {
          gemm_blocks_staged(runs[i].W, K, runs[i].y, runs[i].ldy, rows, false, L);
        });
      const std::vector<uint32_t> want = bits();
      fresh(rows);
      if (!gemm_blocks_round_group_split(false, runs, kRuns, kInputs, K, rows, GL)) continue;
      ++ran;
      same = same && bits() == want;
    }
    const bool ok = same && ran == 2;
    std::printf("  %-4s %s: 6 runs on 3 inputs, K %d, 16 rows and 9 (%d bytes of shared memory a block): %d of 2 "
                "split launches, the bits of a launch a run\n", ok ? "ok" : "FAIL", bt.name, K, optin, ran);
    g_fail += !ok;
    for (int i = 0; i < kRuns; ++i) {
      CK(cudaFree(const_cast<uint8_t*>(W[i].data)));
      CK(cudaFree(const_cast<uint16_t*>(W[i].scales)));
    }
    for (int g = 0; g < kInputs; ++g) CK(cudaFree(dx[g]));
    CK(cudaFree(dy));
  }
  CK(cudaFree(mem));
}

// A wide round's rows (17 to FLYX_MAX_WIDE_ROWS) with inputs in 8 bits, for every block type: the rows staged at
// once are the rows staged 16 at a time; gemm_blocks_staged with option round_wide at the rows a launch takes (the
// split kernel: a slice of 16 rows an MMA, the weights read once) and at 16, and for the types compiled for groups a
// group's runs in one such launch, give every row the bits of a launch of the rules' kernel on it among 16 rows or
// fewer, and write nothing past the rows and columns; where a block's share of the rows does not fit its shared
// memory the rows go 16 a launch.  32 rows agree with float64.
void test_blocks_round_wide() {
  std::printf("GGML block weights, a wide round's rows\n");
  seed("blocks round wide");
  constexpr int R = FLYX_MAX_WIDE_ROWS, kInputs = kRoundGroupInputs, kRuns = kRoundGroupRuns;
  constexpr int kGroupRows = 48;  // a group's most rows here: a launch of kRoundWideRows and one of 16
  const int K = 11 * 256;  // 88 groups of 32: three spans, the last one short
  const int k_long = 17408;  // (a block's share of 32 rows of it: past a block's shared memory on sm_120 and sm_89)
  // A scratch of its own whose rounds stage a wide round's rows and a group's inputs of them.
  ScratchRoom room;
  room.round_q8 = std::max(size_t(kInputs) * kGroupRows * K, size_t(kRoundWideRows) * k_long);
  room.wide_rows = kRoundWideRows;
  const size_t bytes = scratch_bytes(16, k_long, true, false, true, true, kPlanesStaged, room);
  unsigned char* mem = dev<unsigned char>(bytes);
  CK(cudaMemset(mem, 0, bytes));  // the tiles' counters start at zero
  const Scratch sc = scratch_carve(mem, bytes, 16, k_long, true, false, true, true, kPlanesStaged, room);
  KernelOptions strips = *TL.opt, at_once = *TL.opt;
  strips.round_wide = 16;
  at_once.round_wide = kRoundWideRows;
  Launch L16 = TL, LW = TL;  // a round's launches: 16 rows a launch, and the rows a launch takes
  L16.scratch = LW.scratch = &sc;
  L16.round_rows = LW.round_rows = true;
  L16.opt = &strips;
  LW.opt = &at_once;
  auto from = [&](const Launch& L, size_t row0, int k, auto&& f) {  // f on the scratch's rows from row0 on
    const Scratch part = round_rows_from(sc, row0, k);
    Launch on = L;
    on.scratch = &part;
    f(on);
  };
  int types = 0;
  for (const BlockType& bt : kBlockTypes) {
    ++types;
    // A tile's columns past N; columns past a row's own, the rows on 8 bytes (an even stride: a lane's two
    // columns of a row in one store) for every other type and three columns past (a store a column) for the rest.
    const int N = 70, ld = N + (types % 2 ? 2 : 3);
    const auto file = random_blocks(bt, size_t(N) * K / flyx_block_values(bt.dtype));
    flyx_tensor_view view{};
    view.dtype = bt.dtype, view.ndim = 2, view.shape[0] = N, view.shape[1] = K;
    view.data = file.data(), view.nbytes = file.size();
    BlockMat W = up_blocks(bt.dtype, file, N);
    W.q8 = true;
    const std::string tag = std::string(bt.name) + ": ";
    const Vec x = randv(size_t(R) * K), y0 = randv(size_t(R) * ld);
    float* dx = up(x);
    float* dy = dev<float>(size_t(R + 1) * ld);
    auto fresh = [&](bool accumulate) {  // every output a NaN, or the rows to add to
      if (accumulate) {
        const std::vector<float> rows0(y0.begin(), y0.end());
        CK(cuda_copy(dy, rows0.data(), rows0.size() * 4, cudaMemcpyHostToDevice));
      } else {
        CK(cudaMemset(dy, 0xFF, size_t(R + 1) * ld * 4));
      }
    };
    auto bits = [&](int rows) {  // the rows and the row past them, the columns past N too
      return device_words(dy, size_t(rows + 1) * ld);
    };
    // The rows staged 16 at a time, then at once: the same integers, scales and sums.
    for (int r0 = 0; r0 < R; r0 += 16)
      from(L16, size_t(r0), K, [&](const Launch& on) { blocks_stage(dx + size_t(r0) * K, K, K, 16, on, true); });
    const Q8Rows by16 = q8_rows_of(sc, 0, R, K, true);
    CK(cudaMemset(sc.q8, 0, size_t(R) * K));
    blocks_stage(dx, K, K, R, LW, true);
    const bool same_rows = q8_rows_of(sc, 0, R, K, true) == by16;
    std::printf("  %-4s %sa wide round's rows staged at once are the rows staged 16 at a time\n",
                same_rows ? "ok" : "FAIL", tag.c_str());
    g_fail += !same_rows;
    // Every row among 16 rows or fewer by the rules' kernel: what a wide round's launches are held to.
    auto by_rules = [&](int rows, bool accumulate) {
      fresh(accumulate);
      for (int r0 = 0; r0 < rows; r0 += 16)
        from(L16, size_t(r0), K, [&](const Launch& on) {
          gemm_blocks_staged(W, K, dy + size_t(r0) * ld, ld, std::min(16, rows - r0), accumulate, on);
        });
      return bits(rows);
    };
    bool same_staged = true;
    for (bool accumulate : {false, true}) {
      for (int rows : {17, 31, 32, 33, 40, 48, 63, 64})
        for (const Launch* L : {&LW, &L16}) {
          const std::vector<uint32_t> want = by_rules(rows, accumulate);
          fresh(accumulate);
          gemm_blocks_staged(W, K, dy, ld, rows, accumulate, *L);
          same_staged = same_staged && bits(rows) == want;
        }
    }
    std::printf("  %-4s %s17 to %d rows by the option's launches, %d rows and 16 a launch: the same bits\n",
                same_staged ? "ok" : "FAIL", tag.c_str(), R, kRoundWideRows);
    g_fail += !same_staged;
    {  // 32 rows against float64, the input rounded to 8 bits (linear_a8)
      Vec want(size_t(kRoundWideRows) * N), got(want.size());
      ops::linear_a8(x.data(), kRoundWideRows, K, &view, N, want.data());
      fresh(false);
      gemm_blocks_staged(W, K, dy, ld, kRoundWideRows, false, LW);
      const Vec all = down(dy, size_t(kRoundWideRows) * ld);
      for (int r = 0; r < kRoundWideRows; ++r)
        for (int c = 0; c < N; ++c) got[size_t(r) * N + c] = all[size_t(r) * ld + c];
      expect(tag + std::to_string(kRoundWideRows) + " rows, inputs in 8 bits", got, want, 2e-5);
    }
    if (gemm_blocks_round_group_compiled(bt.dtype)) {  // a group's runs on three inputs' rows
      BlockMat Wg[kRuns];
      int at[kRuns], lds[kRuns], floats = 0;
      for (int i = 0; i < kRuns; ++i) {
        Wg[i] = up_blocks(bt.dtype, random_blocks(bt, size_t(kGroupWidths[i]) * K / flyx_block_values(bt.dtype)),
                          kGroupWidths[i]);
        Wg[i].q8 = true;
        // (runs 0, 3 and 4: their rows on 8 bytes with an even stride, a lane's two columns of a row in one store;
        // run 1 an odd stride, run 2 an odd start, run 5 both: a store a column)
        const bool even_ld = i != 1 && i != 5, even_at = i != 2 && i != 5;
        lds[i] = kGroupWidths[i] + 2 + (((kGroupWidths[i] + 2) % 2 == 0) == even_ld ? 0 : 1);
        at[i] = floats + ((floats % 2 == 0) == even_at ? 0 : 1);
        floats = at[i] + (kGroupRows + 1) * lds[i];
      }
      float* dg = dev<float>(size_t(floats));
      float* dxg[kInputs];
      for (int g = 0; g < kInputs; ++g) dxg[g] = up(randv(size_t(kGroupRows) * K));
      auto group_bits = [&] { return device_words(dg, size_t(floats)); };
      bool same_split = true, same_group = true;
      int ran_split = 0, one_launch = 0, counts = 0;
      const int cases[][2] = {{6, 3}, {4, 2}, {2, 1}};  // runs, inputs
      for (const auto& c : cases)
        for (int rows : {17, 24, 32, 33, 40, kGroupRows}) {
          const int n = c[0], inputs = c[1];
          counts += rows <= kRoundWideRows;
          RoundGroupRun runs[kRuns];
          for (int i = 0; i < n; ++i) runs[i] = RoundGroupRun{Wg[i], kGroupInputOf[i] % inputs, dg + at[i], lds[i]};
          // input g's rows staged after input g - 1's, 16 at a time
          for (int g = 0; g < inputs; ++g)
            for (int r0 = 0; r0 < rows; r0 += 16)
              from(L16, size_t(g) * rows + r0, K, [&](const Launch& on) {
                blocks_stage(dxg[g] + size_t(r0) * K, K, K, std::min(16, rows - r0), on, true);
              });
          CK(cudaMemset(dg, 0xFF, size_t(floats) * 4));
          for (int i = 0; i < n; ++i)  // a launch a run and 16 rows
            for (int r0 = 0; r0 < rows; r0 += 16)
              from(L16, size_t(runs[i].input) * rows + r0, K, [&](const Launch& on) {
                gemm_blocks_staged(runs[i].W, K, runs[i].y + size_t(r0) * runs[i].ldy, runs[i].ldy,
                                   std::min(16, rows - r0), false, on);
              });
          const std::vector<uint32_t> want = group_bits();
          // Each way as a launch of its own and as one told that its weights were asked of L2 ahead.
          for (bool asked : {false, true}) {
            CK(cudaMemset(dg, 0xFF, size_t(floats) * 4));
            if (rows <= kRoundWideRows && gemm_blocks_round_group_split(false, runs, n, inputs, K, rows, LW, asked)) {
              ++ran_split;
              same_split = same_split && group_bits() == want;
            }
          }
          for (const Launch* L : {&LW, &L16}) {
            // the rows as a wide round's group takes them: a part after the other, a part's inputs one after the other
            RoundPart parts[kRoundParts16];
            const int n_parts = round_parts(rows, *L, parts);
            for (int p = 0; p < n_parts; ++p)
              for (int g = 0; g < inputs; ++g)
                for (int a = 0; a < parts[p].rows; a += 16)
                  from(L16, size_t(inputs) * parts[p].row0 + size_t(g) * parts[p].rows + a, K, [&](const Launch& on) {
                    blocks_stage(dxg[g] + size_t(parts[p].row0 + a) * K, K, K, std::min(16, parts[p].rows - a), on,
                                 true);
                  });
            one_launch += gemm_blocks_round_group_takes(runs, n, inputs, K, rows, *L);
            for (bool asked : {false, true}) {
              CK(cudaMemset(dg, 0xFF, size_t(floats) * 4));
              gemm_blocks_round_group(runs, n, inputs, K, rows, *L, asked);
              same_group = same_group && group_bits() == want;
            }
          }
        }
      const bool need = gemm_blocks_round_kernel_compiled(bt.dtype, 3, kRoundWideRows);
      std::printf("  %-4s %sa group's runs on 17 to %d rows of each input in one launch (%d launches of %d row "
                  "counts and groups, half of them as asked ahead): the bits of a launch a run and 16 rows\n",
                  same_split && (ran_split > 0 || !need) ? "ok" : "FAIL", tag.c_str(), kRoundWideRows, ran_split,
                  counts);
      std::printf("  %-4s %sa group's runs on 17 to %d rows a part a launch, %d rows and 16 a part (a launch a part "
                  "%d times), as asked ahead or not: the same bits\n", same_group ? "ok" : "FAIL", tag.c_str(),
                  kGroupRows, kRoundWideRows, one_launch);
      g_fail += !(same_split && (ran_split > 0 || !need)) + !same_group;
      for (int i = 0; i < kRuns; ++i) {
        CK(cudaFree(const_cast<uint8_t*>(Wg[i].data)));
        CK(cudaFree(const_cast<uint16_t*>(Wg[i].scales)));
      }
      for (int g = 0; g < kInputs; ++g) CK(cudaFree(dxg[g]));
      CK(cudaFree(dg));
    }
    {  // rows of K 17408: a launch of 32 of them where a block's shared memory holds its share, else 16 a launch
      const int n_long = 20, ldl = n_long + (types % 2 ? 2 : 3), rows = kRoundWideRows;
      BlockMat Wl =
          up_blocks(bt.dtype, random_blocks(bt, size_t(n_long) * k_long / flyx_block_values(bt.dtype)), n_long);
      Wl.q8 = true;
      float* dxl = up(randv(size_t(rows) * k_long));
      float* dyl = dev<float>(size_t(rows + 1) * ldl);
      auto long_bits = [&] { return device_words(dyl, size_t(rows + 1) * ldl); };
      blocks_stage(dxl, k_long, k_long, rows, LW, true);
      CK(cudaMemset(dyl, 0xFF, size_t(rows + 1) * ldl * 4));
      for (int r0 = 0; r0 < rows; r0 += 16)
        from(L16, size_t(r0), k_long, [&](const Launch& on) {
          gemm_blocks_staged(Wl, k_long, dyl + size_t(r0) * ldl, ldl, 16, false, on);
        });
      const std::vector<uint32_t> want = long_bits();
      CK(cudaMemset(dyl, 0xFF, size_t(rows + 1) * ldl * 4));
      gemm_blocks_staged(Wl, k_long, dyl, ldl, rows, false, LW);
      const bool same = long_bits() == want;
      std::printf("  %-4s %s%d rows of K %d: the bits of 16 rows a launch\n", same ? "ok" : "FAIL", tag.c_str(), rows,
                  k_long);
      g_fail += !same;
      CK(cudaFree(const_cast<uint8_t*>(Wl.data)));
      CK(cudaFree(const_cast<uint16_t*>(Wl.scales)));
      CK(cudaFree(dxl));
      CK(cudaFree(dyl));
    }
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
  }
  std::printf("  %-4s block types: %d\n", types ? "ok" : "FAIL", types);
  g_fail += !types;
  CK(cudaFree(mem));
}

void test_quantize_q8_0() {
  std::printf("Q8_0 copy of bf16 rows\n");
  seed("quantize_q8_0");
  const int N = 37, K = 256, nb = N * (K / 32);
  Vec w = randv(size_t(N) * K, 3.0);
  for (int e = 0; e < 32; ++e) w[size_t(3) * K + e] = 0.0;  // row 3's first block: zeros
  bf16* dw = up_bf16(w);
  uint8_t* dpay = dev<uint8_t>(size_t(nb) * 32);
  uint16_t* dsc = dev<uint16_t>(size_t(nb));
  quantize_q8_0(dw, N, K, dpay, dsc, 0);
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> pay(size_t(nb) * 32), file(size_t(nb) * 34), want_pay(pay.size());
  std::vector<uint16_t> sc(nb), want_sc(nb);
  CK(cuda_copy(pay.data(), dpay, pay.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(sc.data(), dsc, sc.size() * 2, cudaMemcpyDeviceToHost));
  for (int b = 0; b < nb; ++b) {  // the host's blocks as a GGUF holds them: binary16 d, then 32 codes
    float v[32], amax = 0.f;
    for (int e = 0; e < 32; ++e) {
      v[e] = float(from_bf16(to_bf16(w[size_t(b) * 32 + e])));
      amax = std::max(amax, std::fabs(v[e]));
    }
    const uint16_t d16 = to_f16(double(amax / 127.f));
    const float d = float(from_f16(d16)), inv = d > 0.f ? 1.f / d : 0.f;
    std::memcpy(&file[size_t(b) * 34], &d16, 2);
    for (int e = 0; e < 32; ++e) {
      const int q = std::max(-127, std::min(127, int(std::nearbyint(v[e] * inv))));
      file[size_t(b) * 34 + 2 + e] = uint8_t(int8_t(q));
    }
  }
  blocks_pack(FLYX_DT_GGML_Q8_0, file.data(), size_t(nb), want_pay.data(), want_sc.data());
  const bool same = pay == want_pay && sc == want_sc;
  std::printf("  %-4s %-60s\n", same ? "ok" : "FAIL", "codes and scales as the host's, as blocks_pack lays them out");
  g_fail += !same;

  // Row-chunked streaming quantization on a stream must match whole-matrix quantization bit for bit.
  uint8_t* dpay2 = dev<uint8_t>(size_t(nb) * 32);
  uint16_t* dsc2 = dev<uint16_t>(size_t(nb));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  for (int r0 = 0; r0 < N; r0 += 7) {
    const int nr = std::min(7, N - r0);
    quantize_q8_0(dw + size_t(r0) * K, nr, K, dpay2 + size_t(r0) * K, dsc2 + size_t(r0) * (K / 32), st);
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaStreamDestroy(st));
  std::vector<uint8_t> pay2(pay.size());
  std::vector<uint16_t> sc2(nb);
  CK(cuda_copy(pay2.data(), dpay2, pay2.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(sc2.data(), dsc2, sc2.size() * 2, cudaMemcpyDeviceToHost));
  const bool same_chunk = pay == pay2 && sc == sc2;
  std::printf("  %-4s %-60s\n", same_chunk ? "ok" : "FAIL", "chunked streaming == whole matrix (bit-identical)");
  g_fail += !same_chunk;
  for (void* p : std::initializer_list<void*>{dw, dpay, dsc, dpay2, dsc2}) CK(cudaFree(p));
}

// The drafts' two-stage head on a packed head (draft_pick_blocks): the 1-bit copy made from the rows
// embed_blocks decodes, in two runs of rows as the backend makes it a run at a time, against the host's from the
// rows' values; with every token a candidate (V <= kDraftCands) the exact top 16 over the vocabulary, in order, and
// their logits against float64.  A K-quant and an IQ type, K = 512 (two blocks a row, four spans of 128).
void test_draft_pick_blocks() {
  std::printf("draft_pick on packed blocks\n");
  seed("draft_pick_blocks");
  const int V = 200, K = 512, k = 16;
  for (const BlockType& bt : kBlockTypes) {
    if (bt.dtype != FLYX_DT_GGML_Q4_K && bt.dtype != FLYX_DT_GGML_IQ2_S) continue;
    const std::string tag = std::string(bt.name) + " ";
    const auto file = random_blocks(bt, size_t(V) * (K / flyx_block_values(bt.dtype)));
    flyx_tensor_view view{};
    view.dtype = bt.dtype, view.ndim = 2, view.shape[0] = V, view.shape[1] = K;
    view.data = file.data(), view.nbytes = file.size();
    const BlockMat W = up_blocks(bt.dtype, file, V);
    std::vector<float> w(size_t(V) * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(ops::load(&view, i));

    std::vector<int> ids(V);
    for (int i = 0; i < V; ++i) ids[size_t(i)] = i;
    int* dids = dev<int>(V);
    CK(cuda_copy(dids, ids.data(), sizeof(int) * V, cudaMemcpyHostToDevice));
    float* drows = dev<float>(size_t(V) * K);
    embed_blocks(dids, W, K, drows, V, 0);
    SignHead h;
    const size_t tiled = size_t(V + 255) / 256 * 256;
    h.bits = dev<uint32_t>(tiled * K / 32);
    h.scales = dev<bf16>(tiled * K / 64);
    make_sign_head_rows(drows, 0, V / 2, K, &h, 0);
    make_sign_head_rows(drows + size_t(V / 2) * K, V / 2, V - V / 2, K, &h, 0);
    std::vector<uint32_t> bits(tiled * K / 32);
    std::vector<uint16_t> sc(tiled * K / 64);
    CK(cudaDeviceSynchronize());
    CK(cuda_copy(bits.data(), h.bits, bits.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(sc.data(), h.scales, sc.size() * 2, cudaMemcpyDeviceToHost));
    bool same = true;
    for (int n = 0; n < V; ++n)
      for (int g = 0; g < K / 64; ++g) {
        float s = 0.f;
        for (int j = 0; j < 64; ++j) s += std::fabs(w[size_t(n) * K + 64 * g + j]);
        same = same && to_bf16(s / 64) == sc[sign_scale_at(n, g, K)];
        for (int j = 0; j < 64; ++j) {
          const int q = 64 * g + j;
          const bool pos = !std::signbit(w[size_t(n) * K + q]);
          same = same && pos == bool((bits[sign_word_at(n, q / 32, K)] >> (q % 32)) & 1);
        }
      }
    std::printf("  %-4s %s%-44s\n", same ? "ok" : "FAIL", tag.c_str(), "the 1-bit copy as the host makes it");
    g_fail += !same;

    // Three rows (a DFlash2 block's drafts; an MTP step has one).
    const int rows = 3;
    const Vec x = randv(size_t(rows) * K);
    float* dx = up(x);
    {  // dots_blocks: bit for bit the dots of the rows embed_blocks decodes, read 4 values a lane in order, then the
       // warp's tree; rows of fewer dots than the cap (nothing past them written), indices in any order
      const int cap = 24, counts[rows] = {cap, 17, 1};
      const size_t ld = 3 * cap;  // a row: indices [0, cap), dots [cap, 2 cap), its count at 2 cap
      std::vector<int> buf(size_t(rows) * ld, 0);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cap; ++c) buf[size_t(r) * ld + c] = (r * 37 + c * 53 + 11) % V;
        buf[size_t(r) * ld + 2 * cap] = counts[r];
      }
      int* dbuf = dev<int>(buf.size());
      CK(cuda_copy(dbuf, buf.data(), sizeof(int) * buf.size(), cudaMemcpyHostToDevice));
      dots_blocks(W, K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap), ld, cap, dx, K, rows, 0);
      std::vector<uint32_t> got(buf.size());
      std::vector<float> wf(size_t(V) * K), xf(x.begin(), x.end());
      CK(cuda_copy(got.data(), dbuf, sizeof(int) * got.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(wf.data(), drows, sizeof(float) * wf.size(), cudaMemcpyDeviceToHost));
      bool exact = true;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cap; ++c) {
          float want_bits = 0.f;  // past the count: as it was
          if (c < counts[r]) {
            const float* wr = wf.data() + size_t(buf[size_t(r) * ld + c]) * K;
            const float* xr = xf.data() + size_t(r) * K;
            float s[32];
            for (int l = 0; l < 32; ++l) {
              s[l] = 0.f;
              for (int q = l; q < K / 4; q += 32)
                for (int e = 0; e < 4; ++e) s[l] = std::fmaf(wr[4 * q + e], xr[4 * q + e], s[l]);
            }
            for (int o = 16; o > 0; o >>= 1) {
              float t[32];
              for (int l = 0; l < 32; ++l) t[l] = s[l] + s[l ^ o];
              std::copy(t, t + 32, s);
            }
            want_bits = s[0];
          }
          uint32_t want;
          std::memcpy(&want, &want_bits, 4);
          exact = exact && got[size_t(r) * ld + cap + c] == want;
        }
      std::printf("  %-4s %s%-44s\n", exact ? "ok" : "FAIL", tag.c_str(), "dots_blocks: the decoded rows' dots, bit for bit");
      g_fail += !exact;
      CK(cudaFree(dbuf));
    }
    float* rough = dev<float>(size_t(rows) * std::max(V, kDraftPickFloats));
    int* di = dev<int>(size_t(rows) * k);
    float* dv = dev<float>(size_t(rows) * k);
    draft_pick_blocks(dx, K, h, W, V, K, rows, k, di, dv, rough, TL);
    std::vector<int> gi(size_t(rows) * k);
    CK(cuda_copy(gi.data(), di, sizeof(int) * gi.size(), cudaMemcpyDeviceToHost));
    bool order = true;
    Vec want(size_t(rows) * k);
    for (int r = 0; r < rows; ++r) {
      std::vector<std::pair<double, int>> ex(V);
      for (int n = 0; n < V; ++n) {
        double a = 0;
        for (int q = 0; q < K; ++q) a += x[size_t(r) * K + q] * double(w[size_t(n) * K + q]);
        ex[size_t(n)] = {-a, n};
      }
      std::partial_sort(ex.begin(), ex.begin() + k, ex.end());
      for (int j = 0; j < k; ++j) {
        order = order && gi[size_t(r) * k + j] == ex[size_t(j)].second;
        want[size_t(r) * k + j] = -ex[size_t(j)].first;
      }
    }
    std::printf("  %-4s %s%-44s\n", order ? "ok" : "FAIL", tag.c_str(),
                "the exact top 16 over the vocabulary, in order, 3 rows");
    g_fail += !order;
    expect(tag + "their exact logits", down(dv, size_t(rows) * k), want, 1e-5);
    for (void* p : std::initializer_list<void*>{dids, drows, h.bits, h.scales, dx, rough, di, dv}) CK(cudaFree(p));
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  }
}

void test_blocks_decode_once() {
  std::printf("Decode-once + block-scaled int8 GEMM (gemm_blocks_decode_once)\n");
  seed("blocks_decode_once");
  const int types[] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_IQ2_XXS,
                       FLYX_DT_GGML_IQ1_S,   FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_Q3_K,
                       FLYX_DT_GGML_Q6_K,    FLYX_DT_GGML_IQ1_M, FLYX_DT_GGML_Q4_K,   FLYX_DT_GGML_Q5_K};
  // Non-multiple-of-128 M and odd N so both full tiles and edge predicates / scalar epilogue are exercised.
  const int N = 263, K = 1024, R = 149;
  const Vec x = randv(size_t(R) * K);
  const Vec y0 = randv(size_t(R) * N);
  const Vec bias_v = randv(size_t(N));
  float* dx = up(x);
  float* dy = dev<float>(size_t(R) * N);
  float* dy_ref = dev<float>(size_t(R) * N);
  float* dbias = up(bias_v);
  int8_t* w_q8 = dev<int8_t>(size_t(N) * K);
  float* w_sc = dev<float>(size_t(N) * (K / 16));  // a scale for each 16, or a scale and a minimum for each 32

  Scratch sc = *TL.scratch;
  sc.w_stage_q8 = w_q8;
  sc.w_stage_scale = w_sc;
  sc.w_stage_q8_cap = size_t(N) * K;
  sc.w_stage_scale_cap = size_t(N) * (K / 16) * sizeof(float);
  Launch L = TL;
  L.scratch = &sc;

  blocks_stage(dx, K, K, R, L, true);
  CK(cudaGetLastError());

  const bool unsupported_ok =
      !gemm_blocks_decode_once_supported(FLYX_DT_GGML_Q2_K, K) &&
      !gemm_blocks_decode_once_supported(FLYX_DT_GGML_IQ3_XXS, 320) &&
      gemm_blocks_decode_once_min_rows(-1, FLYX_DT_GGML_IQ3_XXS, N, K) == INT_MAX &&
      gemm_blocks_decode_once_scales_bytes(FLYX_DT_GGML_Q4_K, N, K) == size_t(N) * (K / 16) * sizeof(float) &&
      gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_Q4_K, N, K) == 0 &&
      gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_Q5_K, N, K) == size_t(N) * K;
  std::printf("  %-4s unsupported type / non-256 K / defaults rejected; Q4_K's minimums staged, its codes not\n",
              unsupported_ok ? "ok" : "FAIL");
  g_fail += !unsupported_ok;

  for (int dt : types) {
    const BlockType& bt = block_type(dt);
    const std::string tag = std::string(bt.name) + ": ";
    const auto file = random_blocks(bt, size_t(N) * (K / 256));
    flyx_tensor_view view{};
    view.dtype = bt.dtype;
    view.ndim = 2;
    view.shape[0] = N;
    view.shape[1] = K;
    view.data = file.data();
    view.nbytes = file.size();
    BlockMat W = up_blocks(bt.dtype, file, N);
    W.q8 = true;
    // No codes staging where a type stages none (Q4_K reads its codes from its blocks), as the runtime carves it.
    const size_t codes = gemm_blocks_decode_once_codes_bytes(bt.dtype, N, K);
    sc.w_stage_q8 = codes > 0 ? w_q8 : nullptr;
    sc.w_stage_q8_cap = codes;

    Vec want(size_t(R) * N);
    ops::linear_a8(x.data(), R, K, &view, N, want.data());

    for (int runs : {1, 4}) {
      for (bool acc : {false, true}) {
        const float* use_bias = (runs == 1 && !acc) ? dbias : nullptr;
        if (acc) {
          std::vector<float> y0f(y0.begin(), y0.end());
          CK(cuda_copy(dy, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
          CK(cuda_copy(dy_ref, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
          CK(cudaMemset(dy, 0xFF, size_t(R) * N * sizeof(float)));
          CK(cudaMemset(dy_ref, 0xFF, size_t(R) * N * sizeof(float)));
        }
        gemm_blocks_q8_cfg(gemm_blocks_q8_default(L.opt ? L.opt->tuning : -1, W.dtype, N, R), W, K, dy_ref, N, R, acc,
                           L, 0, runs);
        if (use_bias) add_bias(dy_ref, N, use_bias, R, N, L.st);
        gemm_blocks_decode_once(W, K, dy, N, R, acc, L, runs, use_bias);
        CK(cudaGetLastError());
        const Vec got = down(dy, size_t(R) * N);
        const Vec ref = down(dy_ref, size_t(R) * N);
        const bool exact = (got == ref);
        const std::string lbl = tag + "runs=" + std::to_string(runs) + (acc ? " acc" : "") + (use_bias ? " bias" : "");
        std::printf("  %-4s %-40s (0-bit vs blocks_q8)\n", exact ? "ok" : "FAIL", lbl.c_str());
        g_fail += !exact;
        if (runs == 1 && !acc && !use_bias) {
          expect(tag + "vs float64 linear_a8", got, want, 2e-5);
        }
      }
    }
    // Check runs=1 no-bias against float64 linear_a8 explicitly too.
    CK(cudaMemset(dy, 0xFF, size_t(R) * N * sizeof(float)));
    gemm_blocks_decode_once(W, K, dy, N, R, false, L, 1, nullptr);
    CK(cudaGetLastError());
    expect(tag + "vs float64 linear_a8", down(dy, size_t(R) * N), want, 2e-5);

    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  }

  for (void* p : std::initializer_list<void*>{dx, dy, dy_ref, dbias, w_q8, w_sc}) CK(cudaFree(p));
}

// An MLP's gate|up pass on decode-once's tiles with the activation in their epilogue (gemm_blocks_decode_once_glu), as
// the fused MLP runs it (the norm's 8-bit rows outside the scratch, pass_rows_at), against gemm_blocks_decode_once then
// swiglu_split: the activated rows in 8 bits and their scales, bit for bit, for every type it takes, SiLU and GELU
// (tanh), three column tiles and a part tile of rows; and its rule (one run of K, I a multiple of 64).
void test_blocks_decode_once_glu() {
  std::printf("Decode-once gate|up with the activation in its epilogue (gemm_blocks_decode_once_glu)\n");
  seed("blocks_decode_once_glu");
  const int types[] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_IQ2_XXS,
                       FLYX_DT_GGML_IQ1_S,   FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_Q3_K,
                       FLYX_DT_GGML_Q6_K,    FLYX_DT_GGML_IQ1_M, FLYX_DT_GGML_Q4_K,   FLYX_DT_GGML_Q5_K};
  const int I = 192, H = 512, R = 149;
  float* x = up(randv(size_t(R) * H));
  float* gain = up(randv(size_t(H), 1.0));
  float* proj = dev<float>(size_t(R) * 2 * I);
  int8_t* w_q8 = dev<int8_t>(size_t(2 * I) * H);
  float* w_sc = dev<float>(size_t(2 * I) * (H / 16));
  void* normed_rows = dev<uint8_t>(pass_rows_bytes(R, H));
  Scratch sc = *TL.scratch;
  sc.w_stage_scale = w_sc;
  sc.w_stage_scale_cap = size_t(2 * I) * (H / 16) * sizeof(float);
  Launch L = TL;
  L.scratch = &sc;
  const size_t codes = size_t(R) * I, groups = codes / 32;
  auto bytes = [](const void* p, size_t n) {
    std::vector<uint8_t> v(n);
    CK(cuda_copy(v.data(), p, n, cudaMemcpyDeviceToHost));
    return v;
  };

  BlockMat meta{};
  meta.dtype = FLYX_DT_GGML_Q4_K;
  meta.q8 = true;
  meta.rows = 2 * 2688;
  const bool one_run = gemm_blocks_q8_runs(-1, 2 * 2688, 4096) == 1 && gemm_blocks_q8_runs(-1, 2 * I, H) > 1;
  bool rule = one_run && gemm_blocks_decode_once_glu_takes(-1, meta, 4096, 2688) &&
              !gemm_blocks_decode_once_glu_takes(-1, meta, 4096 + 32, 2688);
  meta.rows = 2 * (2688 - 32);
  rule = rule && !gemm_blocks_decode_once_glu_takes(-1, meta, 4096, 2688 - 32);
  meta.rows = 2 * I;
  const bool runs_rule = !gemm_blocks_decode_once_glu_takes(-1, meta, H, I);  // the defaults' runs of 2I x H: two
  std::printf("  %-4s one run of K, I a multiple of 64, K decode-once takes\n", rule && runs_rule ? "ok" : "FAIL");
  g_fail += !(rule && runs_rule);

  for (int dt : types) {
    const BlockType& bt = block_type(dt);
    BlockMat gu = up_blocks(bt.dtype, random_blocks(bt, size_t(2 * I) * (H / 256)), 2 * I);
    gu.q8 = true;
    const size_t need = gemm_blocks_decode_once_codes_bytes(bt.dtype, 2 * I, H);
    sc.w_stage_q8 = need > 0 ? w_q8 : nullptr;
    sc.w_stage_q8_cap = need;
    bool same = true;
    for (const int act : {int(FLYX_MOE_SWIGLU), int(FLYX_MOE_GELU_TANH)}) {
      rmsnorm_split(x, H, gain, 0.f, 1e-6f, R, H, L, true);
      gemm_blocks_decode_once(gu, H, proj, 2 * I, R, false, L, 1);
      swiglu_split(proj, 2 * I, I, R, L, true, nullptr, {}, act, false);
      const auto want_q = bytes(sc.q8, codes), want_d = bytes(sc.q8_scale, groups * sizeof(float));
      CK(cudaMemset(sc.q8, 0x55, codes));
      CK(cudaMemset(sc.q8_scale, 0xFF, groups * sizeof(float)));
      const Scratch normed = pass_rows_at(sc, normed_rows, R, H);
      Launch in = L;
      in.scratch = &normed;
      rmsnorm_split(x, H, gain, 0.f, 1e-6f, R, H, in, true);
      gemm_blocks_decode_once_glu(gu, H, I, sc.q8, sc.q8_scale, R, act, in);
      CK(cudaGetLastError());
      same = same && bytes(sc.q8, codes) == want_q && bytes(sc.q8_scale, groups * sizeof(float)) == want_d;
    }
    std::printf("  %-4s %-8s SiLU and GELU (tanh): decode-once then swiglu_split's rows in 8 bits\n",
                same ? "ok" : "FAIL", bt.name);
    g_fail += !same;
    CK(cudaFree(const_cast<uint8_t*>(gu.data)));
    CK(cudaFree(const_cast<uint16_t*>(gu.scales)));
  }
  for (void* p : std::initializer_list<void*>{x, gain, proj, w_q8, w_sc, normed_rows}) CK(cudaFree(p));
}

// Two decode-once matrices of different types one after the other on one stream with PDL on, sharing one Scratch's
// staging buffers and no synchronization between them: stage 1 of the second (k_decode_once) writes the codes and
// scales that stage 2 of the first (k_gemm_q8_f32_pass) reads, which the first's pdl_trigger lets it overlap, so
// stage 1 must pdl_wait before its first store.  (Qwen3.8's attention projections in a pass: IQ3_XXS N = 6,144 and
// IQ3_S N = 10,240 over K = 5,120 at 512 rows, the shapes of the review's repro.)  Both outputs must keep the
// bits of blocks_q8, in every repeat and in either order.
void test_blocks_decode_once_pdl() {
  std::printf("Decode-once stage 1 against the previous matrix's stage 2 under PDL (shared staging)\n");
  seed("blocks_decode_once_pdl");
  constexpr int K = 5120, R = 512, kGroups = 4, kRepeats = 6;
  struct Shape {
    int dtype, N;
  };
  const Shape shapes[2] = {{FLYX_DT_GGML_IQ3_XXS, 6144}, {FLYX_DT_GGML_IQ3_S, 10240}};
  const Vec x = randv(size_t(R) * K);
  float* dx = up(x);
  size_t codes = 0, scales = 0;
  BlockMat mats[2];
  std::vector<std::vector<uint8_t>> files(2);
  for (int g = 0; g < 2; ++g) {
    const BlockType& bt = block_type(shapes[g].dtype);
    files[g] = random_blocks(bt, size_t(shapes[g].N) * (K / 256));
    mats[g] = up_blocks(bt.dtype, files[g], shapes[g].N);
    mats[g].q8 = true;
    codes = std::max(codes, gemm_blocks_decode_once_codes_bytes(bt.dtype, shapes[g].N, K));
    scales = std::max(scales, gemm_blocks_decode_once_scales_bytes(bt.dtype, shapes[g].N, K));
  }
  Scratch sc = *TL.scratch;
  sc.w_stage_q8 = static_cast<int8_t*>(static_cast<void*>(dev<uint8_t>(codes)));
  sc.w_stage_scale = static_cast<float*>(static_cast<void*>(dev<uint8_t>(scales)));
  sc.w_stage_q8_cap = codes;
  sc.w_stage_scale_cap = scales;
  KernelOptions pdl_on = TL.opt ? *TL.opt : KernelOptions{}, pdl_off = pdl_on;
  pdl_on.pdl = true;
  pdl_off.pdl = false;
  Launch L = TL, Lref = TL;
  L.scratch = Lref.scratch = &sc;
  L.opt = &pdl_on;
  Lref.opt = &pdl_off;

  blocks_stage(dx, K, K, R, Lref, true);
  CK(cudaGetLastError());
  float* want[2];
  for (int g = 0; g < 2; ++g) {
    want[g] = dev<float>(size_t(R) * shapes[g].N);
    CK(cudaMemset(want[g], 0xFF, size_t(R) * shapes[g].N * sizeof(float)));
    gemm_blocks_q8_cfg(gemm_blocks_q8_default(pdl_off.tuning, mats[g].dtype, shapes[g].N, R), mats[g], K, want[g],
                       shapes[g].N, R, false, Lref, 0, 1);
  }
  CK(cudaDeviceSynchronize());
  const Vec ref[2] = {down(want[0], size_t(R) * shapes[0].N), down(want[1], size_t(R) * shapes[1].N)};

  float* out[kGroups];
  for (int i = 0; i < kGroups; ++i) out[i] = dev<float>(size_t(R) * shapes[i & 1].N);
  int bad = 0;
  for (int rep = 0; rep < kRepeats; ++rep) {
    for (int i = 0; i < kGroups; ++i) CK(cudaMemset(out[i], 0xFF, size_t(R) * shapes[i & 1].N * sizeof(float)));
    CK(cudaDeviceSynchronize());
    // A, B, A, B back to back: no readback and no synchronization until every launch is queued.
    for (int i = 0; i < kGroups; ++i)
      gemm_blocks_decode_once(mats[i & 1], K, out[i], shapes[i & 1].N, R, false, L, 1, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < kGroups; ++i)
      if (down(out[i], size_t(R) * shapes[i & 1].N) != ref[i & 1]) ++bad;
  }
  std::printf("  %-4s %d groups x %d repeats, pdl on, shared staging: %d outputs differ from blocks_q8\n",
              bad ? "FAIL" : "ok", kGroups, kRepeats, bad);
  g_fail += bad != 0;
  for (void* p : std::initializer_list<void*>{dx, sc.w_stage_q8, sc.w_stage_scale, out[0], out[1], out[2], out[3],
                                              want[0], want[1]})
    CK(cudaFree(p));
  for (int g = 0; g < 2; ++g) {
    CK(cudaFree(const_cast<uint8_t*>(mats[g].data)));
    CK(cudaFree(const_cast<uint16_t*>(mats[g].scales)));
  }
}

}  // namespace flyx::optest
