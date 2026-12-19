// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's FFNs (ABI 142 FLYX_ACT_F32, router bias on the logits, squared ReLU, latent experts) against
// ops/linear/ref.h, ops/activation/ref.h and ops/moe/ref.h.  The squared ReLU and latent experts are empty until their
// CUDA commit (the design's U4, C19).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {

// A float32 matrix [N][K] as a model file holds one (the reference reads these very values).
flyx_tensor_view view_f32(const std::vector<float>& w, int N, int K) {
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_F32;
  t.ndim = 2;
  t.shape[0] = N;
  t.shape[1] = K;
  t.data = w.data();
  t.nbytes = w.size() * sizeof(float);
  return t;
}

std::vector<float> randf(size_t n, double scale) { return as_f32(randv(n, scale)); }

float* up_f(const std::vector<float>& v) {
  float* p = dev<float>(v.size());
  CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return p;
}

void expect_true(const std::string& what, bool ok) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

void expect_bits(const std::string& what, const Vec& a, const Vec& b) {
  bool ok = a.size() == b.size();
  for (size_t i = 0; ok && i < a.size(); ++i) {
    const float fa = float(a[i]), fb = float(b[i]);
    ok = std::memcmp(&fa, &fb, sizeof(float)) == 0;
  }
  std::printf("  %-4s %-48s %s\n", ok ? "ok" : "FAIL", what.c_str(), ok ? "bit-identical" : "BIT MISMATCH");
  if (!ok) ++g_fail;
}

void expect_device_bits(const std::string& what, const float* got, const float* want, size_t count) {
  std::vector<uint32_t> a(count), b(count);
  CK(cudaMemcpy(a.data(), got, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), want, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  const auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
  if (mismatch.first == a.end()) {
    std::printf("  ok   %-48s bit-identical\n", what.c_str());
  } else {
    std::printf("  FAIL %-48s word %zu: %08x != %08x\n", what.c_str(), size_t(mismatch.first - a.begin()),
                unsigned(*mismatch.first), unsigned(*mismatch.second));
    ++g_fail;
  }
}

// What gemm() runs on a FLYX_ACT_F32 weight (regions/linear.cpp, Lin::f32_inputs; cuda_op_test links no regions, so
// its branch is spelled out here): linear_f32 in rounds and passes of up to FLYX_MAX_ROWS rows, linear_f32_pass in
// longer passes, both on the float32 rows as they are.
void act_f32_linear(const float* x, RoundWeight w, int N, int K, float* y, int rows) {
  if (rows <= FLYX_MAX_ROWS) linear_f32(x, K, w, N, K, y, N, rows, false, 0);
  else linear_f32_pass(x, K, w, N, K, y, N, rows, false, 0);
}

}  // namespace

// gemm()'s FLYX_ACT_F32 branch on NemoChonk's router (512 outputs over 3,072) against ops::linear in float64 on the
// float32 rows as they are, in passes of 1, 16, 17, 128, 300, 4,096 and 4,100 rows (linear_f32_pass's blocks of 2, 4
// and 8 rows, and float32 weights' 32 past 4,096): R, a row alone the bits it has among 16 (linear_f32); K, a row the
// bits it has in the pass of 4,096 in every longer or shorter pass, from row 0 and from rows off a block's
// (linear_f32_pass); an F32 weight whose values are off bf16 (RoundWeight::f32, as bind holds it) and a BF16 one (its
// 16 bits, RoundWeight::b16: the bits of the same values in 32).
void test_linear_f32_act() {
  std::printf("linear_f32_act\n");
  constexpr int N = 512, K = 3072, kRows = 4100, kPass = 4096;
  seed("linear_f32_act", N, K, kRows);
  const std::vector<float> x = randf(size_t(kRows) * K, 1.0);  // float32 rows, never rounded to bf16
  float* dx = up_f(x);
  // The rows the float64 reference computes: every row of the short passes, a sample of the others, the passes' ends.
  std::vector<int> sample;
  for (int r = 0; r <= FLYX_MAX_ROWS; ++r) sample.push_back(r);
  for (int r = 97; r < kRows; r += 211) sample.push_back(r);
  for (int r : {127, 128, 299, 300, kPass - 1, kPass, kRows - 1}) sample.push_back(r);
  std::sort(sample.begin(), sample.end());
  sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
  Vec xs(sample.size() * K);
  for (size_t i = 0; i < sample.size(); ++i)
    std::copy_n(x.begin() + ptrdiff_t(sample[i]) * K, K, xs.begin() + ptrdiff_t(i) * K);

  const std::vector<float> off_bf16 = randf(size_t(N) * K, 0.02);
  Vec on_bf16 = randv(size_t(N) * K, 0.02);
  round_bf16(on_bf16);
  float* y = dev<float>(size_t(kRows) * N);
  float* pass = dev<float>(size_t(kPass) * N);
  float* row = dev<float>(size_t(N));
  for (const bool b16 : {false, true}) {
    const std::vector<float> w = b16 ? as_f32(on_bf16) : off_bf16;
    const std::string at = b16 ? " BF16" : " F32";
    const flyx_tensor_view view = view_f32(w, N, K);
    Vec want(sample.size() * N);
    ops::linear(xs.data(), int(sample.size()), K, &view, N, want.data());
    float* d32 = up_f(w);
    bf16* d16 = b16 ? up_bf16(on_bf16) : nullptr;
    const RoundWeight rw = b16 ? RoundWeight{nullptr, d16} : RoundWeight{d32};

    act_f32_linear(dx, rw, N, K, pass, kPass);
    for (const int rows : {1, 16, 17, 128, 300, kPass, kRows}) {
      act_f32_linear(dx, rw, N, K, y, rows);
      const Vec all = down(y, size_t(rows) * N);
      Vec got, ref;
      for (size_t i = 0; i < sample.size() && sample[i] < rows; ++i) {
        got.insert(got.end(), all.begin() + ptrdiff_t(sample[i]) * N, all.begin() + ptrdiff_t(sample[i] + 1) * N);
        ref.insert(ref.end(), want.begin() + ptrdiff_t(i) * N, want.begin() + ptrdiff_t(i + 1) * N);
      }
      expect("linear_f32_act" + at + " rows " + std::to_string(rows), got, ref, 2e-5);
      if (rows > FLYX_MAX_ROWS)
        expect_device_bits("linear_f32_act" + at + " rows " + std::to_string(rows) + ": the 4096-row pass's bits", y,
                           pass, size_t(std::min(rows, kPass)) * N);
    }
    // R: a row alone, as among 16 (a round's or a short pass's linear_f32)
    act_f32_linear(dx, rw, N, K, y, FLYX_MAX_ROWS);
    for (const int r : {0, 9, FLYX_MAX_ROWS - 1}) {
      act_f32_linear(dx + size_t(r) * K, rw, N, K, row, 1);
      expect_device_bits("linear_f32_act" + at + ": row " + std::to_string(r) + " alone = among 16", row,
                         y + size_t(r) * N, size_t(N));
    }
    // K: passes of their own from rows off a block's, the pass of 4,096's rows
    struct Part {
      int from, rows;
    };
    for (const Part p : {Part{7, 17}, Part{7, 300}, Part{1000, 128}, Part{3796, 300}, Part{3, 4097}}) {
      act_f32_linear(dx + size_t(p.from) * K, rw, N, K, y, p.rows);
      expect_device_bits("linear_f32_act" + at + ": rows " + std::to_string(p.from) + ".." +
                             std::to_string(p.from + p.rows) + " as a pass of their own",
                         y, pass + size_t(p.from) * N, size_t(std::min(p.rows, kPass - p.from)) * N);
    }
    if (b16) {  // the 16 bits against the same values in 32, linear_f32 and linear_f32_pass (blocks of 8 and 32)
      for (const int rows : {FLYX_MAX_ROWS, kPass, kRows}) {
        act_f32_linear(dx, RoundWeight{d32}, N, K, y, rows);
        float* y16 = dev<float>(size_t(rows) * N);
        act_f32_linear(dx, rw, N, K, y16, rows);
        expect_device_bits("linear_f32_act BF16 rows " + std::to_string(rows) + ": 16 bits = 32", y16, y,
                           size_t(rows) * N);
        cudaFree(y16);
      }
    }
    cudaFree(d32);
    if (d16) cudaFree(d16);
  }
  cudaFree(dx);
  cudaFree(y);
  cudaFree(pass);
  cudaFree(row);
}

// moe_route with bias_on_logits (ABI 142's router_bias_on_logits, NemoChonk's Flash): the selection by the logit plus
// the bias, the weights the gated scores', against ops::moe_route(..., bias_on_logits) on the float32 values the
// device reads: Flash's routing (512 experts, top 10, sigmoid gating, p / sum p with no epsilon, times the scale) and
// the tiny model's (24, top 6), and softmax gating (which open refuses beside it: the launcher's instances alone).
// k_moe_route_512 = k_moe_route (force_generic) bit for bit; a row alone the bits it has among 11 (Gate 4); rows where
// the bias on the logits picks other experts than the bias on the scores; exact ties to the lower expert, across warps;
// a NaN logit never chosen (sigmoid); expert scales on k_moe_route.
void test_moe_route_logit_bias() {
  std::printf("moe_route_logit_bias\n");
  struct Route {
    int E, top_k, sig;
  };
  for (const Route rt : {Route{512, 10, 1}, Route{24, 6, 1}, Route{512, 10, 0}, Route{24, 6, 0}}) {
    constexpr int R = 11;
    constexpr float kScale = 2.5f;
    const int E = rt.E, K = rt.top_k;
    const bool sig = rt.sig != 0;
    seed("moe_route_logit_bias", rt.sig, R, E, K);
    const std::string what = std::string("moe_route ") + (sig ? "sigmoid" : "softmax") + " bias on the logits E=" +
                             std::to_string(E) + " k=" + std::to_string(K);
    auto as_float = [](Vec v) {
      for (double& d : v) d = double(float(d));
      return v;
    };
    Vec logits = as_float(randv(size_t(R) * E, 1.5));
    Vec bias = as_float(randv(size_t(E), 1.0));  // of the logits' scale: it moves the selection
    // Row 0: two experts in warps apart whose keys tie exactly (3.75 + 1 = 4.25 + 0.5), the lower ranked first.
    const int ea = 3, eb = E > 64 ? 70 : E - 2;
    bias[size_t(ea)] = 1.0, bias[size_t(eb)] = 0.5;
    logits[size_t(ea)] = 9.75, logits[size_t(eb)] = 10.25;
    // Row 1: every third expert's key exactly 12 (the bias of eighths), more of them than are chosen: the lowest ids.
    for (int e = 0; e < E; e += 3) {
      if (e != ea && e != eb) bias[size_t(e)] = double((e / 3) % 8) / 8.0 - 0.5;
      logits[size_t(E) + e] = 12.0 - bias[size_t(e)];
    }
    // Row 2 (sigmoid): NaN logits, the row's best among them, never chosen.
    Vec ref_logits = logits;
    if (sig) {
      int best = 0;
      for (int e = 1; e < E; ++e)
        if (logits[size_t(2) * E + e] + bias[size_t(e)] > logits[size_t(2) * E + best] + bias[size_t(best)]) best = e;
      for (const int e : {0, 1, best}) {
        logits[size_t(2) * E + e] = std::numeric_limits<double>::quiet_NaN();
        ref_logits[size_t(2) * E + e] = -std::numeric_limits<double>::infinity();
      }
    }
    Vec escale = as_float(randv(size_t(E), 0.3));
    for (double& s : escale) s = double(float(1.0 + s));

    auto reference = [&](bool on_logits, const double* expert_scale, std::vector<int>& idx, Vec& w) {
      idx.assign(size_t(R) * K, -1);
      w.assign(size_t(R) * K, 0.0);
      for (int r = 0; r < R; ++r)
        ops::moe_route(&ref_logits[size_t(r) * E], bias.data(), E, K, sig, true, 0.0, double(kScale),
                       &idx[size_t(r) * K], &w[size_t(r) * K], expert_scale, on_logits);
    };
    std::vector<int> want_i, scores_i;
    Vec want_w, scores_w;
    reference(true, nullptr, want_i, want_w);
    reference(false, nullptr, scores_i, scores_w);

    float* dl = up(logits);
    float* db = up(bias);
    float* ds = up(escale);
    int* di = dev<int>(size_t(R) * K);
    float* dw = dev<float>(size_t(R) * K);
    auto route = [&](const float* l, int rows, bool generic, const float* scale, int* idx, float* w) {
      moe_route(l, db, rows, E, K, sig, true, 0.f, kScale, idx, w, TL, nullptr, generic, scale, true);
    };
    auto check = [&](const std::string& name, const std::vector<int>& got_i, const Vec& got_w,
                     const std::vector<int>& ref_i, const Vec& ref_w) {
      expect_true(name + " experts", got_i == ref_i);
      expect(name + " weights", got_w, ref_w, 1e-5);
    };

    route(dl, R, false, nullptr, di, dw);  // k_moe_route_512
    const std::vector<int> got_i = down_i(di, size_t(R) * K);
    const Vec got_w = down(dw, size_t(R) * K);
    check(what, got_i, got_w, want_i, want_w);
    int moved = 0;
    for (int r = 3; r < R; ++r)
      moved += !std::equal(want_i.begin() + ptrdiff_t(r) * K, want_i.begin() + ptrdiff_t(r + 1) * K,
                           scores_i.begin() + ptrdiff_t(r) * K);
    expect_true(what + ": other experts than on the scores in " + std::to_string(moved) + " of " +
                    std::to_string(R - 3) + " random rows",
                moved > 0);
    expect_true(what + ": row 0's tie to the lower expert",
                std::find(got_i.begin(), got_i.begin() + K, ea) - got_i.begin() + 1 ==
                    std::find(got_i.begin(), got_i.begin() + K, eb) - got_i.begin());
    std::vector<int> thirds;
    for (int k = 0; k < K; ++k) thirds.push_back(3 * k);
    expect_true(what + ": row 1's ties, the lowest ids", std::equal(thirds.begin(), thirds.end(), got_i.begin() + K));

    // k_moe_route (force_generic): the same bits
    int* gi = dev<int>(size_t(R) * K);
    float* gw = dev<float>(size_t(R) * K);
    route(dl, R, true, nullptr, gi, gw);
    expect_true(what + " k_moe_route_512 = k_moe_route experts", down_i(gi, size_t(R) * K) == got_i);
    expect_bits(what + " k_moe_route_512 = k_moe_route weights", down(gw, size_t(R) * K), got_w);

    // Gate 4: a row alone, on either kernel
    int* i1 = dev<int>(size_t(K));
    float* w1 = dev<float>(size_t(K));
    for (const int r : {0, 2, R - 1}) {
      for (const bool generic : {false, true}) {
        route(dl + size_t(r) * E, 1, generic, nullptr, i1, w1);
        const std::string alone = what + (generic ? " k_moe_route" : "") + " row " + std::to_string(r) + " alone";
        expect_true(alone + " experts", std::equal(got_i.begin() + ptrdiff_t(r) * K,
                                                   got_i.begin() + ptrdiff_t(r + 1) * K,
                                                   down_i(i1, size_t(K)).begin()));
        expect_bits(alone + " weights", down(w1, size_t(K)),
                    Vec(got_w.begin() + ptrdiff_t(r) * K, got_w.begin() + ptrdiff_t(r + 1) * K));
      }
    }

    // the experts' scales (k_moe_route alone takes them)
    reference(true, escale.data(), want_i, want_w);
    route(dl, R, false, ds, gi, gw);
    check(what + " expert_scale", down_i(gi, size_t(R) * K), down(gw, size_t(R) * K), want_i, want_w);

    cudaFree(dl);
    cudaFree(db);
    cudaFree(ds);
    cudaFree(di);
    cudaFree(dw);
    cudaFree(gi);
    cudaFree(gw);
    cudaFree(i1);
    cudaFree(w1);
  }
}

void test_relu2() { std::printf("relu2\n"); }
void test_mlp_relu2() { std::printf("mlp_relu2\n"); }
void test_relu2_experts() { std::printf("relu2_experts\n"); }
void test_moe_latent() { std::printf("moe_latent\n"); }

}  // namespace flyx::optest
