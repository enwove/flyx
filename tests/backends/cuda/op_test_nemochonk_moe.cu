// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's FFNs (FLYX_ACT_F32, router bias on the logits, squared ReLU, latent experts) against
// ops/linear/ref.h, ops/norm/ref.h, ops/activation/ref.h and ops/moe/ref.h.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tests/backends/cuda/op_test.cuh"
#include "tests/backends/cuda/moe_calls.h"

#include "backends/cuda/blocks.h"
#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/prefill_workspace_layout.h"
#include "ops/dtype/ggml.h"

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
  CK(cuda_copy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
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
  CK(cuda_copy(a.data(), got, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cuda_copy(b.data(), want, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  const auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
  if (mismatch.first == a.end()) {
    std::printf("  ok   %-48s bit-identical\n", what.c_str());
  } else {
    std::printf("  FAIL %-48s word %zu: %08x != %08x\n", what.c_str(), size_t(mismatch.first - a.begin()),
                unsigned(*mismatch.first), unsigned(*mismatch.second));
    ++g_fail;
  }
}

// gemm() (regions/linear.cpp) on a FLYX_ACT_F32 weight (Lin::f32_inputs) of w's values: linear_f32 in rounds and in
// passes of up to 16 rows, in longer passes router_f32_pass where it takes the weight, else linear_f32_pass, all held
// to the float32 rows as they are.
void act_f32_linear(const float* x, RoundWeight w, int N, int K, float* y, int rows) {
  Lin lin;
  lin.round = w;
  lin.f32_inputs = true;
  region_gemm(x, K, lin, N, K, y, N, rows, false, TL);
}

}  // namespace

// gemm()'s FLYX_ACT_F32 branch on NemoChonk's router (512 outputs over 3,072) against ops::linear in float64 on the
// float32 rows as they are, in passes of 1, 16, 17, 128, 300, 4,096 and 4,100 rows: R, a row alone the bits it has
// among 16 (linear_f32); K, a row the bits it has in the pass of 4,096 in every longer or shorter pass, from row 0 and
// from rows off a block's; an F32 weight whose values are off bf16 (RoundWeight::f32, as bind holds it:
// linear_f32_pass) and a BF16 one (its 16 bits, RoundWeight::b16: router_f32_pass; up to 16 rows the bits of the same
// values in 32).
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
    if (b16) {  // the 16 bits against the same values in 32 (linear_f32); a longer pass router_f32_pass's bits
      act_f32_linear(dx, RoundWeight{d32}, N, K, y, FLYX_MAX_ROWS);
      act_f32_linear(dx, rw, N, K, pass, FLYX_MAX_ROWS);
      expect_device_bits("linear_f32_act BF16: 16 bits = 32", pass, y, size_t(FLYX_MAX_ROWS) * N);
      act_f32_linear(dx, rw, N, K, y, FLYX_MAX_ROWS + 1);
      router_f32_pass(dx, K, rw, N, K, pass, N, FLYX_MAX_ROWS + 1, TL);
      expect_device_bits("linear_f32_act BF16: a pass's router on tensor cores", y, pass,
                         size_t(FLYX_MAX_ROWS + 1) * N);
    }
    cudaFree(d32);
    if (d16) cudaFree(d16);
  }
  cudaFree(dx);
  cudaFree(y);
  cudaFree(pass);
  cudaFree(row);
}

// router_f32_pass (a pass's router of more than 128 outputs, bf16-valued weights, on tensor cores) against ops::linear
// in float64 on its inputs' two bf16 parts, and on the float32 rows as they are at the same tolerance: outputs and rows
// that end inside a block and a warp, one stage of K, rows apart in memory, inputs of magnitudes 2^-20 to 2^20 in a
// row; K, a row the same bits in passes of other lengths and starts, which take blocks of both shapes (257 outputs:
// 2,100 rows fill 198 blocks of 32 x 128, more than a GPU's SMs); nothing written past a row's outputs or the pass's
// rows; what it does not take.
void test_router_f32_pass() {
  std::printf("router_f32_pass\n");
  struct Shape {
    int N, K, R;
  };
  for (const Shape sh : {Shape{129, 32, 200}, Shape{257, 96, 2100}, Shape{384, 2880, 150}, Shape{512, 3072, 129}}) {
    const int N = sh.N, K = sh.K, R = sh.R, ldx = K + 4, ldy = N + 3;
    seed("router_f32_pass", N, K, R);
    const std::string at = "router_f32_pass " + std::to_string(N) + "x" + std::to_string(K);
    std::vector<float> x = randf(size_t(R) * ldx, 1.0);
    for (size_t i = 0; i < x.size(); ++i)
      if (i / size_t(ldx) % 2) x[i] = std::ldexp(x[i], int(i * 7 % 41) - 20);
    Vec exact(size_t(R) * K);
    for (int r = 0; r < R; ++r)
      std::copy_n(x.begin() + ptrdiff_t(r) * ldx, K, exact.begin() + ptrdiff_t(r) * K);
    Vec parts(exact.size());
    for (size_t i = 0; i < exact.size(); ++i) {
      const double high = from_bf16(to_bf16(exact[i]));
      parts[i] = high + from_bf16(to_bf16(exact[i] - high));
    }
    Vec w = randv(size_t(N) * K, 0.02);
    round_bf16(w);
    const std::vector<float> w32 = as_f32(w);
    const flyx_tensor_view view = view_f32(w32, N, K);
    Vec want_parts(size_t(R) * N), want_exact(want_parts.size());
    ops::linear(parts.data(), R, K, &view, N, want_parts.data());
    ops::linear(exact.data(), R, K, &view, N, want_exact.data());
    float* dx = up_f(x);
    const RoundWeight rw{nullptr, up_bf16(w)};
    const size_t held = size_t(R + 32) * ldy;  // a block's rows past the longest pass
    float* y = dev<float>(held);
    expect_true(at + " taken", router_f32_pass_takes(dx, ldx, rw, N, K));
    auto rows_of = [&](int from, int rows) {
      CK(cudaMemset(y, 0xFF, held * sizeof(float)));  // NaNs
      router_f32_pass(dx + size_t(from) * ldx, ldx, rw, N, K, y, ldy, rows, TL);
      const Vec padded = down(y, held);
      Vec out;
      bool kept = true;
      for (size_t i = 0; i < held; ++i) {
        if (i / size_t(ldy) < size_t(rows) && i % size_t(ldy) < size_t(N)) out.push_back(padded[i]);
        else kept = kept && std::isnan(padded[i]);
      }
      expect_true(at + ": " + std::to_string(rows) + " rows from " + std::to_string(from) +
                      " write nothing past their outputs",
                  kept);
      return out;
    };
    const Vec all = rows_of(0, R);
    for (const int parity : {0, 1}) {  // rows of one magnitude, and of many: each held to its own scale
      auto alternate = [&](const Vec& v) {
        Vec out;
        for (int r = parity; r < R; r += 2)
          out.insert(out.end(), v.begin() + ptrdiff_t(r) * N, v.begin() + ptrdiff_t(r + 1) * N);
        return out;
      };
      const std::string inputs = at + (parity ? ", inputs of many magnitudes" : "");
      expect(inputs, alternate(all), alternate(want_parts), 2e-5);
      expect(inputs + ", on the float32 rows", alternate(all), alternate(want_exact), 2e-5);
    }
    struct Part {
      int from, rows;
    };
    for (const Part p : {Part{0, 1}, Part{0, 17}, Part{5, 64}, Part{1, 128}, Part{R - 23, 23}, Part{3, R - 3}})
      expect_bits(at + ": rows " + std::to_string(p.from) + ".." + std::to_string(p.from + p.rows) +
                      " as a pass of their own",
                  rows_of(p.from, p.rows),
                  Vec(all.begin() + ptrdiff_t(p.from) * N, all.begin() + ptrdiff_t(p.from + p.rows) * N));
    expect_true(at + ": 128 outputs, K off 32, rows off 16 bytes and float32 weights refused",
                !router_f32_pass_takes(dx, ldx, rw, 128, K) && !router_f32_pass_takes(dx, ldx, rw, N, K - 8) &&
                    !router_f32_pass_takes(dx + 1, ldx, rw, N, K) &&
                    !router_f32_pass_takes(dx, ldx, RoundWeight{dx}, N, K));
    cudaFree(dx);
    cudaFree(const_cast<bf16*>(rw.b16));
    cudaFree(y);
  }
}

// moe_route with bias_on_logits (router_bias_on_logits, NemoChonk's Flash): the selection by the logit plus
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
    // Row 0: two experts in warps apart whose keys tie exactly (9.75 + 1 = 10.25 + 0.5), the lower ranked first.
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

// ---- the squared ReLU (FLYX_MOE_RELU2): an MLP's and the experts' ----

namespace {

constexpr float kLimit = 16.f;  // NemoChonk's act_limit

// The largest |got - want| / max(|want|, float32's least normal): an error relative to each value, from 1e-30 to 1e30
// in magnitude (a value under the least normal held to that step).
void expect_each(const std::string& what, const Vec& got, const Vec& want, double tol) {
  const double least = double(std::numeric_limits<float>::min()), inf = std::numeric_limits<double>::infinity();
  double err = got.size() == want.size() ? 0.0 : inf;
  for (size_t i = 0; i < want.size() && std::isfinite(err); ++i)
    err = std::isfinite(got[i]) && std::isfinite(want[i])
              ? std::max(err, std::fabs(got[i] - want[i]) / std::max(std::fabs(want[i]), least))
              : inf;
  const bool ok = err <= tol;
  std::printf("  %-4s %-48s rel err each %.2e (tol %.0e)\n", ok ? "ok" : "FAIL", what.c_str(), err, tol);
  if (!ok) ++g_fail;
}

// n floats with every bit set (NaN): what a path leaves unwritten cannot pass for another path's bits.
void poison(float* p, size_t n) { CK(cudaMemset(p, 0xFF, n * sizeof(float))); }
float* poisoned(size_t n) {
  float* p = dev<float>(n);
  poison(p, n);
  return p;
}
void free_all(std::initializer_list<const void*> device) {
  for (const void* p : device) CK(cudaFree(const_cast<void*>(p)));
}

// `rows` rows of n packed floats copied to rows ld apart, on the device.
float* spread(const float* packed, int rows, int n, int ld) {
  float* p = poisoned(size_t(rows) * ld);
  CK(cudaMemcpy2D(p, size_t(ld) * sizeof(float), packed, size_t(n) * sizeof(float), size_t(n) * sizeof(float),
                  size_t(rows), cudaMemcpyDeviceToDevice));
  return p;
}

// relu2's three regimes among up values u, each at least 5% of them (the rest u <= 0): its square (0 < u <= limit / 2),
// its bend (limit / 2 < u <= 2 limit) and past it.
void expect_regimes(const std::string& what, const Vec& u) {
  double square = 0, bend = 0, past = 0;
  for (const double v : u) {
    if (v > 2 * kLimit) past += 1;
    else if (v > kLimit / 2) bend += 1;
    else if (v > 0) square += 1;
  }
  const double n = std::max(1.0, double(u.size()));
  const bool ok = square >= 0.05 * n && bend >= 0.05 * n && past >= 0.05 * n;
  std::printf("  %-4s %-48s %.0f%% in the square, %.0f%% the bend, %.0f%% past it\n", ok ? "ok" : "FAIL",
              what.c_str(), 100 * square / n, 100 * bend / n, 100 * past / n);
  if (!ok) ++g_fail;
}

double rms_of(const Vec& v) {
  double s = 0;
  for (const double a : v) s += a * a;
  return std::sqrt(s / std::max(1.0, double(v.size())));
}
// The power of two nearest v: a scale the 8-bit rows follow exactly.
double pow2_near(double v) { return std::ldexp(1.0, int(std::lround(std::log2(v)))); }

// A GGML file's blocks as float64 values (ops::ggml::value): n of them from value `from`, a share a thread.
Vec ggml_values(int dtype, const std::vector<uint8_t>& raw, size_t n, size_t from = 0) {
  Vec v(n);
  const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (size_t i = n * t / threads; i < n * (t + 1) / threads; ++i)
        v[i] = ops::ggml::value(dtype, raw.data(), from + i);
    });
  for (std::thread& t : pool) t.join();
  return v;
}

int* up_i(const std::vector<int>& v) {
  int* p = dev<int>(v.size());
  CK(cuda_copy(p, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
  return p;
}

Vec slice(const Vec& v, size_t from, size_t n) {
  return Vec(v.begin() + ptrdiff_t(from), v.begin() + ptrdiff_t(from + n));
}

// Whether call throws std::logic_error (a launcher's refusal, before any launch).
template <class F>
bool refused(F&& call) {
  try {
    call();
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

}  // namespace

// relu2 (swiglu's FLYX_MOE_RELU2 with a limit, rows.cu swiglu_row) against ops::relu2 in float64 on the float32 values
// it reads, limit 16 (NemoChonk's act_limit): rows of 4,096 values N(0, 24) (about the limit and past it) and a row of
// magnitudes from 1e-30 to 1e30 of either sign, each value within 1e-6 of its own; 0, -0, -1, -1e30, -inf and 1e-30
// (its square under float32's least value) +0, inf and 1e30 the limit's square exactly, a NaN kept; in 1, 16, 17 and
// 300 rows; rows apart (ld past the width on both sides) the packed rows' bits; a dependent launch (a Launch whose
// options take PDL) swiglu's bits; R, a row alone the bits it has among 16; an odd width (a lone last value);
// swiglu_split's of a width of pairs not one of fours (its rows go in pairs, as the loader takes no odd K: a down
// weight's K is a multiple of 8) swiglu's bits in `also`.  swiglu_split's RELU2 (F): relu2's values in the down GEMM's
// staged input as the GEMM stages its own, in 1, 5, 16 and 40 rows: q8 blocks_stage's 8-bit rows (a round's layout with
// its sums up to 16 rows, a pass's past them), and a bf16 GEMM, an NVFP4 GEMM and a Q8_0 GEMM on what it stages the
// bits of the GEMM on relu2's float32 rows; `also` relu2's bits, beside 8-bit rows and bf16 ones.
void test_relu2() {
  std::printf("relu2\n");
  constexpr int I = 4096, kRows = 300, N = 192, kPass = 40;
  seed("relu2", I, kRows);
  Vec u = randv(size_t(kRows) * I, 24.0);
  std::uniform_real_distribution<double> decade(-30.0, 30.0);
  for (int i = 0; i < I; ++i) u[size_t(I) + i] = (i % 2 ? -1.0 : 1.0) * std::pow(10.0, decade(rng));
  const double inf = std::numeric_limits<double>::infinity();
  const Vec specials{0.0, -0.0, -1.0, -1e30, -inf, 1e-30, inf, 1e30, std::nan("")};
  const float square = kLimit * kLimit;
  const std::vector<float> special_out{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, square, square, std::nanf("")};
  std::copy(specials.begin(), specials.end(), u.begin());
  const std::vector<float> uf = as_f32(u);  // what the device reads
  Vec want(uf.size());
  for (size_t i = 0; i < uf.size(); ++i) want[i] = ops::relu2(double(uf[i]), kLimit);
  const size_t ns = specials.size();
  float* du = up_f(uf);
  float* out = poisoned(size_t(kRows) * I);
  for (const int rows : {1, 16, 17, kRows}) {
    const std::string tag = " rows " + std::to_string(rows);
    poison(out, size_t(kRows) * I);
    swiglu(du, I, I, out, I, rows, 0, FLYX_MOE_RELU2, false, kLimit);
    const Vec got = down(out, size_t(rows) * I);
    bool exact = true;
    for (size_t i = 0; i < ns; ++i) {
      const float g = float(got[i]), w = special_out[i];
      exact = exact && (std::isnan(w) ? std::isnan(g) : std::memcmp(&g, &w, sizeof g) == 0);
    }
    expect_true("relu2 of 0, -0, -1, -1e30, -inf, 1e-30, inf, 1e30, NaN: +0 (5), +0, 256, 256, NaN" + tag, exact);
    expect_each("relu2" + tag, slice(got, ns, size_t(rows) * I - ns), slice(want, ns, size_t(rows) * I - ns), 1e-6);
  }
  {  // rows apart; R; an odd width
    swiglu(du, I, I, out, I, 16, 0, FLYX_MOE_RELU2, false, kLimit);
    KernelOptions o_pdl = opts(TL);
    o_pdl.pdl = true;
    Launch L_pdl = TL;
    L_pdl.opt = &o_pdl;
    float* dependent = poisoned(size_t(16) * I);
    swiglu(du, I, I, dependent, I, 16, L_pdl, FLYX_MOE_RELU2, false, kLimit);
    expect_device_bits("relu2 as a dependent launch = swiglu's (16 rows)", dependent, out, size_t(16) * I);
    float* wide_u = spread(du, 16, I, I + 96);
    float* wide_out = poisoned(size_t(16) * (I + 32));
    swiglu(wide_u, I + 96, I, wide_out, I + 32, 16, 0, FLYX_MOE_RELU2, false, kLimit);
    float* packed = poisoned(size_t(16) * I);
    CK(cudaMemcpy2D(packed, size_t(I) * sizeof(float), wide_out, size_t(I + 32) * sizeof(float),
                    size_t(I) * sizeof(float), 16, cudaMemcpyDeviceToDevice));
    expect_device_bits("relu2 rows apart = packed (16 rows)", packed, out, size_t(16) * I);
    float* one = poisoned(size_t(I));
    for (const int r : {0, 9, 15}) {
      swiglu(du + size_t(r) * I, I, I, one, I, 1, 0, FLYX_MOE_RELU2, false, kLimit);
      expect_device_bits("relu2 row " + std::to_string(r) + " alone = among 16", one, out + size_t(r) * I, size_t(I));
    }
    constexpr int kOdd = 777, kPairs = 778;
    float* odd = poisoned(size_t(3) * kOdd);
    swiglu(du + size_t(2) * I, I, kOdd, odd, kOdd, 3, 0, FLYX_MOE_RELU2, false, kLimit);
    Vec want_odd;
    for (int r = 2; r < 5; ++r) {
      const Vec row = slice(want, size_t(r) * I, kOdd);
      want_odd.insert(want_odd.end(), row.begin(), row.end());
    }
    expect_each("relu2 of 777 values a row", down(odd, size_t(3) * kOdd), want_odd, 1e-6);
    float* pairs = poisoned(size_t(3) * kPairs);
    float* also = poisoned(size_t(3) * kPairs);
    swiglu(du + size_t(2) * I, I, kPairs, pairs, kPairs, 3, 0, FLYX_MOE_RELU2, false, kLimit);
    swiglu_split(du + size_t(2) * I, I, kPairs, 3, TL, false, also, {}, FLYX_MOE_RELU2, false, kLimit);
    expect_device_bits("swiglu_split RELU2 of 778 values a row: also = swiglu's", also, pairs, size_t(3) * kPairs);
    for (float* p : {wide_u, wide_out, packed, one, odd, pairs, also, dependent}) CK(cudaFree(p));
  }

  // swiglu_split's RELU2 (F), on rows of N(0, 24) values (row 2 on)
  Vec w = randv(size_t(N) * I, 1.0 / 64);
  round_bf16(w);
  bf16* bw = up_bf16(w);
  uint8_t* fq = dev<uint8_t>(size_t(N) * I / 2);
  uint8_t* fs = dev<uint8_t>(size_t(N) * I / 16);
  float* frs = dev<float>(size_t(N));
  quantize_nvfp4(bw, N, I, fq, fs, frs, 0);
  const BlockType& q8_0 = block_type(FLYX_DT_GGML_Q8_0);
  BlockMat qw = up_blocks(q8_0.dtype, random_blocks(q8_0, size_t(N) * I / 32), N);
  qw.q8 = true;
  const float* src = du + size_t(2) * I;
  float* act = poisoned(size_t(kPass) * I);
  float* also = poisoned(size_t(kPass) * I);
  float* y1 = poisoned(size_t(kPass) * N);
  float* y2 = poisoned(size_t(kPass) * N);
  for (const int rows : {1, 5, 16, kPass}) {
    const std::string tag = " (" + std::to_string(rows) + " rows)";
    auto same = [&](const std::string& what) { expect_device_bits(what + tag, y2, y1, size_t(rows) * N); };
    auto fresh = [&] {
      poison(y1, size_t(rows) * N);
      poison(y2, size_t(rows) * N);
      poison(also, size_t(rows) * I);
    };
    fresh();
    swiglu(src, I, I, act, I, rows, 0, FLYX_MOE_RELU2, false, kLimit);
    gemm(act, I, bw, N, I, y1, N, rows, false, TL);
    poison_staged(rows, I, false);
    swiglu_split(src, I, I, rows, TL, false, also, {}, FLYX_MOE_RELU2, false, kLimit);
    gemm_presplit(bw, N, I, y2, N, rows, false, TL);
    same("swiglu_split RELU2, bf16 GEMM = relu2, GEMM");
    expect_device_bits("swiglu_split RELU2's also = relu2's" + tag, also, act, size_t(rows) * I);
    fresh();
    gemm_fp4(act, I, fq, fs, frs, N, I, y1, N, rows, false, TL);
    poison_staged(rows, I, false);
    swiglu_split(src, I, I, rows, TL, false, nullptr, {}, FLYX_MOE_RELU2, false, kLimit);
    gemm_fp4_presplit(fq, fs, frs, N, I, y2, N, rows, false, TL);
    same("swiglu_split RELU2, NVFP4 GEMM = relu2, GEMM");
    fresh();
    blocks_stage(act, I, I, rows, TL, true);
    const Q8Rows staged = q8_rows(rows, I);
    gemm_blocks_staged(qw, I, y1, N, rows, false, TL);
    poison_staged(rows, I, true);
    swiglu_split(src, I, I, rows, TL, true, also, {}, FLYX_MOE_RELU2, false, kLimit);
    expect_true("swiglu_split RELU2 in 8 bits: blocks_stage's rows" + tag, q8_rows(rows, I) == staged);
    gemm_blocks_staged(qw, I, y2, N, rows, false, TL);
    same("swiglu_split RELU2 in 8 bits, Q8_0 GEMM = relu2, GEMM");
    expect_device_bits("swiglu_split RELU2 in 8 bits' also = relu2's" + tag, also, act, size_t(rows) * I);
  }
  // rows off 16 bytes (k_swiglu, two values a thread) and aligned in fours (k_relu2_4, four): the same bits, plain
  // (with a limit and without), split and in 8 bits
  for (const int rows : {1, 5, kPass}) {
    seed("RELU2 off 16 bytes", rows);
    const std::string tag = " (" + std::to_string(rows) + " rows)";
    const size_t n = size_t(rows) * I;
    float *off = poisoned(n + 1), *off_out = poisoned(n + 1);
    CK(cuda_copy(off + 1, src, n * sizeof(float), cudaMemcpyDeviceToDevice));
    swiglu(src, I, I, act, I, rows, 0, FLYX_MOE_RELU2, false, kLimit);
    swiglu(off + 1, I, I, off_out + 1, I, rows, 0, FLYX_MOE_RELU2, false, kLimit);
    expect_device_bits("swiglu RELU2 off 16 bytes = aligned" + tag, off_out + 1, act, n);
    swiglu(src, I, I, act, I, rows, 0, FLYX_MOE_RELU2, false, 0.f);
    swiglu(off + 1, I, I, off_out + 1, I, rows, 0, FLYX_MOE_RELU2, false, 0.f);
    expect_device_bits("swiglu RELU2 without a limit off 16 bytes = aligned" + tag, off_out + 1, act, n);
    swiglu_split(src, I, I, rows, TL, false, nullptr, {}, FLYX_MOE_RELU2, false, kLimit);
    gemm_presplit(bw, N, I, y1, N, rows, false, TL);
    poison_staged(rows, I, false);
    swiglu_split(off + 1, I, I, rows, TL, false, nullptr, {}, FLYX_MOE_RELU2, false, kLimit);
    gemm_presplit(bw, N, I, y2, N, rows, false, TL);
    expect_device_bits("swiglu_split RELU2 off 16 bytes, bf16 GEMM = aligned" + tag, y2, y1, size_t(rows) * N);
    swiglu_split(src, I, I, rows, TL, true, nullptr, {}, FLYX_MOE_RELU2, false, kLimit);
    const Q8Rows staged = q8_rows(rows, I);
    poison_staged(rows, I, true);
    swiglu_split(off + 1, I, I, rows, TL, true, nullptr, {}, FLYX_MOE_RELU2, false, kLimit);
    expect_true("swiglu_split RELU2 in 8 bits off 16 bytes = aligned" + tag, q8_rows(rows, I) == staged);
    free_all({off, off_out});
  }
  free_all({du, out, bw, fq, fs, frs, act, also, y1, y2, qw.data, qw.scales});
}

// The squared-ReLU MLP (regions/mlp.cpp mlp: x += down(relu2(up(rmsnorm(x))))) of NemoChonk's
// widths (3,072 wide, 4,096 inner, act_limit 16) on Q8_0 up and down in 8 bits.  F: fusion=0's rmsnorm, gemm, relu2,
// gemm onto x and the fused rmsnorm_split, gemm_presplit, swiglu_split, gemm_presplit give the same bits, in 1, 4, 16,
// 17 and 300 rows, and in 520 with q8_tma on (on sm_120 both GEMMs on per-row INT8 from float32 rows, fused too).
// Against float64 in 16 and 300 rows (a sample of them), each stage on the GPU's input to it rounded as its GEMM takes
// it: the norm 1e-5, up 5e-5, relu2 1e-6 of each value, x 5e-5; up's values about the limit and past it.  R: a row
// alone the bits it has among 16, either way.
void test_mlp_relu2() {
  std::printf("mlp_relu2\n");
  constexpr int H = 3072, I = 4096, kRows = 300;
  constexpr float kEps = 1e-5f;
  seed("mlp_relu2", H, I, kRows);
  const BlockType& q8_0 = block_type(FLYX_DT_GGML_Q8_0);
  const std::vector<uint8_t> raw_up = random_blocks(q8_0, size_t(I) * H / 32);
  const std::vector<uint8_t> raw_dn = random_blocks(q8_0, size_t(H) * I / 32);
  const Vec f_up = ggml_values(q8_0.dtype, raw_up, size_t(I) * H);
  const Vec f_dn = ggml_values(q8_0.dtype, raw_dn, size_t(H) * I);
  BlockMat w_up = up_blocks(q8_0.dtype, raw_up, I), w_dn = up_blocks(q8_0.dtype, raw_dn, H);
  w_up.q8 = w_dn.q8 = true;
  // the norm's weights: up's values about twice the limit
  Vec wn = randv(size_t(H), pow2_near(2 * kLimit / (std::sqrt(double(H)) * rms_of(f_up))));
  Vec x = randv(size_t(kRows) * H, 1e4);
  for (Vec* v : {&wn, &x})
    for (double& a : *v) a = double(float(a));
  float* dx = up(x);
  float* dwn = up(wn);
  float* xa = poisoned(size_t(kRows) * H);
  float* xb = poisoned(size_t(kRows) * H);
  float* h = poisoned(size_t(kRows) * H);
  float* pa = poisoned(size_t(kRows) * I);
  float* pb = poisoned(size_t(kRows) * I);
  float* act = poisoned(size_t(kRows) * I);
  MlpBlock mlp;
  mlp.hidden = H;
  mlp.inter = I;
  mlp.norm = Norm{dwn, 0.f, kEps};
  mlp.w_gu.blk = {w_up};
  mlp.w_down.blk = {w_dn};
  mlp.act = FLYX_MOE_RELU2;
  mlp.act_limit = kLimit;
  // x0's rows into xo, the MLP on them (its up projection into proj, the norm's rows into h and relu2's into act where
  // fusion=0 writes them)
  auto run = [&](bool fused, const float* x0, int rows, float* xo, float* proj) {
    CK(cuda_copy(xo, x0, size_t(rows) * H * sizeof(float), cudaMemcpyDeviceToDevice));
    region_mlp(xo, mlp, rows, h, proj, I, act, I, TL, fused);
  };
  auto unfused = [&](const float* x0, int rows, float* xo, float* proj) { run(false, x0, rows, xo, proj); };
  auto fused = [&](const float* x0, int rows, float* xo, float* proj) { run(true, x0, rows, xo, proj); };
  for (const int rows : {1, 4, 16, 17, kRows}) {
    const std::string tag = " rows " + std::to_string(rows);
    for (float* p : {xa, xb, h, pa, pb, act}) poison(p, size_t(kRows) * (p == xa || p == xb || p == h ? H : I));
    unfused(dx, rows, xa, pa);
    fused(dx, rows, xb, pb);
    expect_device_bits("mlp_relu2 fused up = fusion=0's" + tag, pb, pa, size_t(rows) * I);
    expect_device_bits("mlp_relu2 fused = fusion=0" + tag, xb, xa, size_t(rows) * H);
    if (rows != 16 && rows != kRows) continue;
    std::vector<int> sample;
    if (rows == 16)
      for (int r = 0; r < 16; ++r) sample.push_back(r);
    else
      sample = {0, 1, 16, 17, 150, 298, 299};
    const Vec hg = down(h, size_t(rows) * H), pg = down(pa, size_t(rows) * I), ag = down(act, size_t(rows) * I);
    const Vec yg = down(xa, size_t(rows) * H);
    Vec got_h, want_h, got_u, want_u, got_a, want_a, got_y, want_y;
    Vec u_out(static_cast<size_t>(I)), d_out(static_cast<size_t>(H));
    auto append = [](Vec& to, const Vec& from) { to.insert(to.end(), from.begin(), from.end()); };
    for (const int r : sample) {
      const Vec xr = slice(x, size_t(r) * H, H), hr = slice(hg, size_t(r) * H, H);
      const Vec pr = slice(pg, size_t(r) * I, I), ar = slice(ag, size_t(r) * I, I);
      double ss = 0;
      for (const double v : xr) ss += v * v;
      const double inv = 1.0 / std::sqrt(ss / H + double(kEps));
      for (int k = 0; k < H; ++k) want_h.push_back(xr[size_t(k)] * inv * wn[size_t(k)]);
      append(got_h, hr);
      Vec hq = hr;
      round_q8_row(hq.data(), H);
      ops::linear_expert_f64(hq.data(), H, f_up.data(), 0, I, u_out.data());
      append(want_u, u_out);
      append(got_u, pr);
      for (const double v : pr) want_a.push_back(ops::relu2(v, kLimit));
      append(got_a, ar);
      Vec aq = ar;
      round_q8_row(aq.data(), I);
      ops::linear_expert_f64(aq.data(), I, f_dn.data(), 0, H, d_out.data());
      for (int c = 0; c < H; ++c) want_y.push_back(xr[size_t(c)] + d_out[size_t(c)]);
      append(got_y, slice(yg, size_t(r) * H, H));
    }
    expect("mlp_relu2 norm" + tag, got_h, want_h, 1e-5);
    expect("mlp_relu2 up" + tag, got_u, want_u, 5e-5);
    expect_each("mlp_relu2 relu2" + tag, got_a, want_a, 1e-6);
    expect("mlp_relu2 x + down" + tag, got_y, want_y, 5e-5);
    expect_regimes("mlp_relu2 up's values" + tag, got_u);
  }
  // R: a row alone, as among 16
  unfused(dx, 16, xa, pa);
  float* x1 = poisoned(size_t(H));
  float* p1 = poisoned(size_t(I));
  for (const int r : {0, 7, 15}) {
    const std::string tag = " row " + std::to_string(r) + " alone = among 16";
    unfused(dx + size_t(r) * H, 1, x1, p1);
    expect_device_bits("mlp_relu2" + tag, x1, xa + size_t(r) * H, size_t(H));
    poison(x1, size_t(H));
    fused(dx + size_t(r) * H, 1, x1, p1);
    expect_device_bits("mlp_relu2 fused" + tag, x1, xa + size_t(r) * H, size_t(H));
  }
  // F in a pass of 520 rows with q8_tma on: sm_120 takes up's and down's float32 rows to per-row INT8 (layers of N and
  // K from 2,048 at every width, gemm_i8_row_takes), so fusion=0's GEMMs read them so and the fused MLP gives
  // their bits.  Its scratch is carved for 2,048 rows, which leaves the repacked weights room in its float32 tail.
  constexpr int kWide = 520, kScratchRows = 2048;
  const size_t sc_bytes = scratch_bytes(kScratchRows, I);
  void* sc_mem = dev<uint8_t>(sc_bytes);
  Scratch sc = scratch_carve(sc_mem, sc_bytes, kScratchRows, I);
  CK(cudaMemset(sc.q8_count, 0, kQ8Tiles * sizeof(int)));
  CK(cudaMemset(sc.round_count, 0, sc.round_count_cap * sizeof(int)));
  CK(cudaMemset(sc.side_count, 0, sc.side_count_cap * sizeof(int)));
  KernelOptions ko = opts(TL);
  ko.q8_tma = true;
  Launch wide = TL;
  wide.opt = &ko;
  wide.scratch = &sc;
  if (gemm_i8_row_tma_supported())
    expect_true("mlp_relu2 rows 520: up and down take float32 rows to per-row INT8",
                gemm_blocks_i8_row_f32_takes(w_up, H, kWide, wide) &&
                    gemm_blocks_i8_row_f32_takes(w_dn, I, kWide, wide));
  Vec xw = randv(size_t(kWide) * H, 1e4);
  for (double& a : xw) a = double(float(a));
  float* dxw = up(xw);
  float* wa = poisoned(size_t(kWide) * H);
  float* wb = poisoned(size_t(kWide) * H);
  float* wh = poisoned(size_t(kWide) * H);
  float* wpa = poisoned(size_t(kWide) * I);
  float* wpb = poisoned(size_t(kWide) * I);
  float* wact = poisoned(size_t(kWide) * I);
  for (const bool f : {false, true}) {
    CK(cuda_copy(f ? wb : wa, dxw, size_t(kWide) * H * sizeof(float), cudaMemcpyDeviceToDevice));
    region_mlp(f ? wb : wa, mlp, kWide, wh, f ? wpb : wpa, I, wact, I, wide, f);
  }
  expect_device_bits("mlp_relu2 fused up = fusion=0's rows 520 (q8_tma)", wpb, wpa, size_t(kWide) * I);
  expect_device_bits("mlp_relu2 fused = fusion=0 rows 520 (q8_tma)", wb, wa, size_t(kWide) * H);
  free_all({dx, dwn, xa, xb, h, pa, pb, act, x1, p1, w_up.data, w_up.scales, w_dn.data, w_dn.scales, sc_mem, dxw, wa,
            wb, wh, wpa, wpb, wact});
}

namespace {

// E experts [N][K] of a GGML block type in 8 bits (FLYX_ACT_Q8): the file's blocks, their float64 values (values: all
// of them; else none, an expert's decoded where it is read), the matrix in device memory.
struct ExpertSet {
  int dtype = 0, E = 0, N = 0, K = 0;
  std::vector<uint8_t> raw;
  Vec f64;
  ExpertMat w;
  std::vector<float> gains;  // per-expert gains (ExpertMat::rs, with_gains), none by default
  Vec expert(int e) const { return ggml_values(dtype, raw, size_t(N) * K, size_t(e) * N * K); }
};
ExpertSet expert_set(int dtype, int E, int N, int K, bool values = true) {
  ExpertSet s;
  s.dtype = dtype, s.E = E, s.N = N, s.K = K;
  s.raw = random_blocks(block_type(dtype), size_t(E) * N * K / size_t(flyx_block_values(dtype)));
  if (values) s.f64 = ggml_values(dtype, s.raw, size_t(E) * N * K);
  s.w.n_experts = E;
  s.w.N = N;
  s.w.blk = up_blocks(dtype, s.raw, E * N);
  s.w.blk.q8 = true;
  return s;
}
// Per-expert gains on s (ExpertMat::rs: each expert's outputs times its gain), between 1/2 and 2, in device memory.
void with_gains(ExpertSet& s) {
  const Vec g = randv(size_t(s.E), 1.0);
  s.gains.resize(size_t(s.E));
  for (int e = 0; e < s.E; ++e) s.gains[size_t(e)] = float(std::exp2(g[size_t(e)]));
  float* d = dev<float>(size_t(s.E));
  CK(cuda_copy(d, s.gains.data(), s.gains.size() * sizeof(float), cudaMemcpyHostToDevice));
  s.w.rs = d;
}
// The same matrix in mapped host memory, which the GEMMs read over the bus.
ExpertMat mapped_of(const ExpertSet& s) {
  ExpertMat m = s.w;
  m.blk = up_blocks(s.dtype, s.raw, s.E * s.N, true);
  m.blk.q8 = true;
  return m;
}
void free_mat(const ExpertMat& m, bool host) {
  for (const void* p : {static_cast<const void*>(m.blk.data), static_cast<const void*>(m.blk.scales)})
    CK(host ? cudaFreeHost(const_cast<void*>(p)) : cudaFree(const_cast<void*>(p)));
}

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

// A file's blocks as the device holds them: their codes and their binary16 scales (as bytes).
void pack_planes(int dtype, const std::vector<uint8_t>& raw, std::vector<uint8_t>* codes,
                 std::vector<uint8_t>* scales) {
  const BlockLayout l = blocks_layout(dtype);
  const size_t n = raw.size() / size_t(l.bytes);
  std::vector<uint16_t> s(n * size_t(l.scales));
  codes->assign(n * size_t(l.stride), 0);
  blocks_pack(dtype, raw.data(), n, codes->data(), s.empty() ? nullptr : s.data());
  scales->assign(s.size() * sizeof(uint16_t), 0);
  if (!s.empty()) std::memcpy(scales->data(), s.data(), scales->size());
}

// A paged layer's experts as its expert_group objects hold them (moe_layer's paged paths): groups of G experts, a
// group's object up's codes, up's scales, down's codes and down's scales, each at a 256-byte boundary, an expert's
// planes as the whole matrix holds them; the groups below dev_groups in device memory, the others read in place from
// mapped host memory.  bases: what the GEMMs read (ExpertGroupTable's); hosts: every group's host copy, which a
// gathered round copies from.
struct PagedExperts {
  int G = 0, groups = 0;
  size_t up_ds = 0, up_ss = 0, dn_ds = 0, dn_ss = 0;  // an expert's bytes of codes and of scales, up's and down's
  size_t up_data = 0, up_scales = 0, dn_data = 0, dn_scales = 0, bytes = 0;  // where a group holds them; its size
  bool has_rs = false;                                 // the per-expert gains' planes (the sets' gains)
  size_t up_rs = 0, dn_rs = 0;
  std::vector<uint8_t*> host, vram;
  std::vector<const uint8_t*> base_of;
  const uint8_t** bases = nullptr;
  const uint8_t** hosts = nullptr;
  ExpertGroupTable up_table() const { return {bases, up_data, up_scales, up_rs, G, int(has_rs)}; }
  ExpertGroupTable down_table() const { return {bases, dn_data, dn_scales, dn_rs, G, int(has_rs)}; }
  // group g of a projection as a matrix of its own (moe_layer's per-group loop: a bank a group); a type without
  // binary16 scales (MXFP4) keeps the whole matrix's scales pointer, which its kernels never read
  ExpertMat group(const ExpertMat& whole, int g, bool is_down) const {
    ExpertMat v = whole;
    v.n_experts = G;
    v.blk.data = base_of[size_t(g)] + (is_down ? dn_data : up_data);
    if (is_down ? dn_ss : up_ss)
      v.blk.scales = reinterpret_cast<const uint16_t*>(base_of[size_t(g)] + (is_down ? dn_scales : up_scales));
    if (has_rs) v.rs = reinterpret_cast<const float*>(base_of[size_t(g)] + (is_down ? dn_rs : up_rs));
    v.blk.rows = G * whole.N;
    return v;
  }
};
PagedExperts paged_experts(const ExpertSet& wu, const ExpertSet& wd, int G, int dev_groups) {
  PagedExperts pg;
  pg.G = G;
  pg.groups = wu.E / G;
  std::vector<uint8_t> uc, us, dc, ds;
  pack_planes(wu.dtype, wu.raw, &uc, &us);
  pack_planes(wd.dtype, wd.raw, &dc, &ds);
  pg.up_ds = uc.size() / size_t(wu.E), pg.up_ss = us.size() / size_t(wu.E);
  pg.dn_ds = dc.size() / size_t(wd.E), pg.dn_ss = ds.size() / size_t(wd.E);
  pg.up_scales = align256(size_t(G) * pg.up_ds);
  pg.dn_data = align256(pg.up_scales + size_t(G) * pg.up_ss);
  pg.dn_scales = align256(pg.dn_data + size_t(G) * pg.dn_ds);
  pg.bytes = align256(pg.dn_scales + size_t(G) * pg.dn_ss);
  pg.has_rs = !wu.gains.empty() && !wd.gains.empty();
  if (pg.has_rs) {
    pg.up_rs = pg.bytes;
    pg.dn_rs = align256(pg.up_rs + size_t(G) * sizeof(float));
    pg.bytes = align256(pg.dn_rs + size_t(G) * sizeof(float));
  }
  std::vector<const uint8_t*> mapped;
  for (int g = 0; g < pg.groups; ++g) {
    uint8_t* h = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h), pg.bytes, cudaHostAllocMapped));
    std::memset(h, 0, pg.bytes);
    const size_t e0 = size_t(g) * G;
    auto put = [&](size_t at, const std::vector<uint8_t>& plane, size_t stride) {
      if (stride) std::memcpy(h + at, plane.data() + e0 * stride, size_t(G) * stride);
    };
    put(pg.up_data, uc, pg.up_ds);
    put(pg.up_scales, us, pg.up_ss);
    put(pg.dn_data, dc, pg.dn_ds);
    put(pg.dn_scales, ds, pg.dn_ss);
    if (pg.has_rs) {
      std::memcpy(h + pg.up_rs, wu.gains.data() + e0, size_t(G) * sizeof(float));
      std::memcpy(h + pg.dn_rs, wd.gains.data() + e0, size_t(G) * sizeof(float));
    }
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, h, 0));
    pg.host.push_back(h);
    mapped.push_back(static_cast<const uint8_t*>(d));
    if (g < dev_groups) {
      uint8_t* v = dev<uint8_t>(pg.bytes);
      CK(cuda_copy(v, h, pg.bytes, cudaMemcpyHostToDevice));
      pg.vram.push_back(v);
      pg.base_of.push_back(v);
    } else {
      pg.base_of.push_back(mapped.back());
    }
  }
  pg.bases = dev<const uint8_t*>(size_t(pg.groups));
  pg.hosts = dev<const uint8_t*>(size_t(pg.groups));
  CK(cuda_copy(pg.bases, pg.base_of.data(), size_t(pg.groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CK(cuda_copy(pg.hosts, mapped.data(), size_t(pg.groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  return pg;
}
void free_paged(const PagedExperts& pg) {
  for (uint8_t* h : pg.host) CK(cudaFreeHost(h));
  for (uint8_t* v : pg.vram) CK(cudaFree(v));
  CK(cudaFree(pg.bases));
  CK(cudaFree(pg.hosts));
}

// A gathered round's copies of one projection (paged_gather.h run_paged_gather's append_copies): `copies` experts'
// codes, then their scales from the next 256-byte boundary, in the one buffer the gate|up and the down copies take in
// turn; a matrix of `copies` experts (the ids gather_plan gives their pairs, from E on) and the planes
// gather_copy_grouped fills from the groups' host copies.
ExpertMat gather_copies(const ExpertMat& whole, const PagedExperts& pg, bool is_down, int copies, uint8_t* buf,
                        GroupedGatherPlanes* planes) {
  const size_t codes = is_down ? pg.dn_ds : pg.up_ds, scales = is_down ? pg.dn_ss : pg.up_ss;
  const size_t scales_at = align256(codes * size_t(copies));
  *planes = {};
  planes->group_experts = pg.G;
  auto add = [&](size_t group_off, size_t stride, size_t at) {
    if (!stride) return;
    const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
    planes->plane[planes->count++] = {pg.hosts, group_off, buf + at, stride, blocks};
    planes->blocks += blocks;
  };
  add(is_down ? pg.dn_data : pg.up_data, codes, 0);
  add(is_down ? pg.dn_scales : pg.up_scales, scales, scales_at);
  ExpertMat c = whole;
  c.n_experts = copies;
  c.blk.data = buf;
  if (scales) c.blk.scales = reinterpret_cast<const uint16_t*>(buf + scales_at);
  c.blk.rows = copies * whole.N;
  return c;
}
size_t gather_bytes(const PagedExperts& pg, int copies) {
  const size_t n = size_t(copies);
  return std::max(align256(pg.up_ds * n) + align256(pg.up_ss * n), align256(pg.dn_ds * n) + align256(pg.dn_ss * n));
}

// The rows' experts by float64 routing (softmax, top_k, the weights normalized) on random logits, the weights float32.
void route_rows(int rows, int E, int top_k, std::vector<int>* eidx, Vec* ew) {
  const Vec logits = randv(size_t(rows) * E, 1.0);
  eidx->assign(size_t(rows) * top_k, -1);
  ew->assign(size_t(rows) * top_k, 0.0);
  for (int r = 0; r < rows; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &(*eidx)[size_t(r) * top_k],
                   &(*ew)[size_t(r) * top_k]);
  for (double& w : *ew) w = double(float(w));
}

// The first `rows` rows from some row whose experts are some resident (below `resident`) and some not, two of those
// apart where there are any (a gathered round of one copy then reads the other in place from host memory).
int mixed_rows(const std::vector<int>& eidx, int top_k, int rows, int total, int resident) {
  int fallback = -1;
  for (int r0 = 0; r0 + rows <= total; ++r0) {
    std::vector<int> cold;
    bool vram = false;
    for (int p = r0 * top_k; p < (r0 + rows) * top_k; ++p) {
      const int e = eidx[size_t(p)];
      if (e < resident) vram = true;
      else if (std::find(cold.begin(), cold.end(), e) == cold.end()) cold.push_back(e);
    }
    if (vram && cold.size() >= 2) return r0;
    if (vram && !cold.empty() && fallback < 0) fallback = r0;
  }
  return std::max(fallback, 0);
}

// The expert GEMMs' 8-bit rows where moe_stage_q8 leaves them (MoeScratch's q8_a, q8_d and, with minima, q8_s): the
// integers, the scale of each 32 and the sums of each 16.
Q8Rows moe_q8_planes(const MoeScratch& sc, int rows, int K, bool mins) {
  CK(cudaDeviceSynchronize());
  Q8Rows r;
  r.q.resize(size_t(rows) * K);
  r.d.resize(size_t(rows) * K / 32);
  CK(cuda_copy(r.q.data(), sc.q8_a, r.q.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(r.d.data(), sc.q8_d, r.d.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (mins) {
    r.sums.resize(size_t(rows) * K / 16);
    CK(cuda_copy(r.sums.data(), sc.q8_s, r.sums.size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
  return r;
}
void poison_moe_q8(const MoeScratch& sc, int rows, int K) {
  CK(cudaMemset(sc.q8_a, 0x55, size_t(rows) * K));
  CK(cudaMemset(sc.q8_d, 0x55, size_t(rows) * K / 32 * sizeof(float)));
  CK(cudaMemset(sc.q8_s, 0x55, size_t(rows) * K / 16 * sizeof(float)));
}

// The fused 8-bit outputs of gateless experts (Q8_0 in rounds and passes, MXFP4 in rounds),
// relu2 of the limit in their epilogues: the dp4a GEMM's in rounds of 1–4 and 16 rows (moe_gate_up with out_q8,
// moe_dp4a_q8out_takes) and the prompt kernel's in a pass of 40 (moe_mmq_fast_q8out_takes,
// moe_q8_fast) give the bits of the raw up GEMM, then swiglu_moe_q8 of the same limit, with and without minima; limit
// 0 (the plain square) gives other rows, so the limit is not dropped.
void q8out_limit_case(const ExpertSet& wu, const float* d_x, const int* d_eidx, float* raw, const MoeScratch& msc,
                      const std::string& tag) {
  constexpr int top_k = 2;
  const int H = wu.K, I = wu.N;
  const bool fast_type = wu.dtype == FLYX_DT_GGML_Q8_0;
  KernelOptions opt_fast = opts(TL);
  opt_fast.moe_q8_fast = true;
  Launch Lfast = TL;
  Lfast.opt = &opt_fast;
  const MoeAct act{FLYX_MOE_RELU2, 0.f, kLimit, nullptr}, square{FLYX_MOE_RELU2, 0.f, 0.f, nullptr};
  for (const int rows : {1, 2, 3, 4, 16, 40}) {
    const bool pass = rows > FLYX_MAX_ROWS;
    const Launch& L = pass ? Lfast : TL;
    const bool takes = pass ? moe_mmq_fast_q8out_takes(wu.w, rows, top_k, I, H, &msc, L, FLYX_MOE_RELU2)
                            : moe_dp4a_q8out_takes(wu.w, rows, top_k, I, H, &msc, L, nullptr, FLYX_MOE_RELU2);
    const std::string rt = tag + " rows " + std::to_string(rows);
    const std::string kernel = pass ? "mmq_q8out" : "dp4a_q8out";
    if (fast_type) expect_true("gateless " + kernel + " takes the RELU2 experts" + rt, takes);
    if (!pass && wu.dtype == FLYX_DT_GGML_MXFP4)
      expect_true("gateless MXFP4 q8out needs whole octets within a warp" + rt, takes == (H % 256 == 0 && H <= 1024));
    if (!takes) continue;
    const int M = rows * top_k;
    moe_gate_up(d_x, H, wu.w, d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, L);
    float* buf = poisoned(size_t(M) * I);
    for (const bool mins : {false, true}) {
      MoeScratch sc = msc;
      poison_moe_q8(sc, M, I);
      swiglu_moe_q8(raw, I, I, M, sc, mins, 0, FLYX_MOE_RELU2, kLimit);
      const Q8Rows want = moe_q8_planes(sc, M, I, mins);
      auto fused = [&](const MoeAct& a) {
        poison(buf, size_t(M) * I);
        const MoeQ8Out qo = moe_q8_out_in(buf, M, I, mins);
        moe_gate_up(d_x, H, wu.w, d_eidx, rows, top_k, I, H, a, true, nullptr, I, &msc, L,
                    [&](MoeGateUp& p) { p.out_q8 = qo; });
        sc.q8_a = qo.q8_a, sc.q8_d = qo.q8_d, sc.q8_s = qo.q8_s;
        return moe_q8_planes(sc, M, I, mins);
      };
      const std::string m = mins ? " with minima" : "";
      expect_true("gateless " + kernel + " of the limit = up GEMM, swiglu_moe_q8" + m + rt, fused(act) == want);
      expect_true("gateless " + kernel + " of limit 0 differs" + m + rt, !(fused(square) == want));
    }
    CK(cudaFree(buf));
  }
}

// The layer tests cover three octets and an input wider than a warp. Exercise the remaining
// MXFP4 layouts on small matrices, including a partial octet that must keep the separate epilogue.
void mxfp4_q8out_widths() {
  constexpr int E = 4, R = 40, top = 2, I = 128;
  for (int H : {96, 256, 512, 1024}) {
    seed("mxfp4_q8out", H);
    const ExpertSet wu = expert_set(FLYX_DT_GGML_MXFP4, E, I, H);
    const double scale = pow2_near(2 * kLimit / (std::sqrt(double(H)) * rms_of(wu.f64)));
    float* x = up(randv(R * H, scale));
    std::vector<int> ids;
    Vec ew;
    route_rows(R, E, top, &ids, &ew);
    int* d_ids = up_i(ids);
    float* raw = dev<float>(R * top * I);
    MoeScratch sc = moe_scratch(R, top, E, H, I);
    q8out_limit_case(wu, x, d_ids, raw, sc, " MXFP4 H " + std::to_string(H));
    free_all({x, d_ids, raw});
    free_scratch(sc);
    free_mat(wu.w, false);
  }
}

// What the expert GEMMs gave: the raw up rows, relu2 of them, the layer's output.
struct ExpertRun {
  Vec u, a, y;
};

// A pass of RELU2 MXFP4 experts with MXFP8 inputs (MoeScratch::mxfp8_passes, moe_mxfp4_mxfp8_pass by the blocks'
// scales): `rows` rows of E experts [I][H] and [H][I], tasks of `tile` rows (moe_mxfp4_mxfp8_pass_rows).  Against
// float64 on rows rounded by ops::round_mxfp8; the bits of passes of 17 rows (and a last one of up to 33) over the same
// rows; up staging relu2 itself (act8) the down rows' bits staged from the float32 ones; and through the tables of
// groups in device and in mapped host memory the resident experts' bits.
void relu2_mxfp8_pass_case(int E, int top_k, int H, int I, int rows, int tile, float limit) {
  constexpr int G = 2;
  const int mx = FLYX_DT_GGML_MXFP4, M = rows * top_k;
  seed("relu2_mxfp8_pass", E, top_k, H, I, rows);
  const std::string tag = " (E " + std::to_string(E) + " top " + std::to_string(top_k) + ", H " + std::to_string(H) +
                          ", I " + std::to_string(I) + ", rows " + std::to_string(rows) +
                          ", limit " + std::to_string(limit) + ")";
  expect_true("RELU2 experts with MXFP8 inputs: tasks of " + std::to_string(tile) + " rows" + tag,
              moe_mxfp4_mxfp8_pass_rows(M, E) == tile);
  const ExpertSet wu = expert_set(mx, E, I, H), wd = expert_set(mx, E, H, I);
  const MoeAct act{FLYX_MOE_RELU2, 0.f, limit, nullptr};
  Vec x = randv(size_t(rows) * H, pow2_near(2 * kLimit / (std::sqrt(double(H)) * rms_of(wu.f64))));
  for (double& v : x) v = double(float(v));
  std::vector<int> eidx;
  Vec ew;
  route_rows(rows, E, top_k, &eidx, &ew);
  float *d_x = up(x), *d_ew = up(ew);
  int* d_eidx = up_i(eidx);
  MoeScratch msc = moe_scratch(rows, top_k, E, H, I);
  msc.mxfp4_passes = msc.mxfp8_passes = true;
  float *raw = poisoned(size_t(M) * I), *av = poisoned(size_t(M) * I), *y = poisoned(size_t(rows) * H);
  float* nan_act = poisoned(size_t(M) * I);
  // the pass of rows r0 .. r0 + R, up's float32 rows read by the activation and the down GEMM's own staging
  auto pass = [&](int r0, int R) {
    const int* ids = d_eidx + size_t(r0) * top_k;
    float *u = raw + size_t(r0) * top_k * I, *a = av + size_t(r0) * top_k * I;
    const int g = moe_gate_up(d_x + size_t(r0) * H, H, wu.w, ids, R, top_k, I, H, act, false, u, I, &msc, TL);
    moe_act_rows(u, I, I, act, ids, a, I, R * top_k, 0);
    moe_down(a, I, wd.w, ids, d_ew + size_t(r0) * top_k, R, top_k, H, I, y + size_t(r0) * H, H, false, &msc, TL,
             [&](MoeDown& p) { p.grouped = g; });
  };
  auto result = [&] {
    const ExpertRun r{down(raw, size_t(M) * I), down(av, size_t(M) * I), down(y, size_t(rows) * H)};
    poison(raw, size_t(M) * I);
    poison(av, size_t(M) * I);
    poison(y, size_t(rows) * H);
    return r;
  };
  pass(0, rows);
  const ExpertRun run = result();
  // The unfused down GEMM staged all rows in one chunk. Save its codes and exponents before the
  // narrow passes reuse the scratch. The read margin, unused capacity and a guard must stay untouched.
  MoePairWidths widths{};
  widths.take(H, 0, I, /*gateless=*/true, /*stages_up=*/true);
  const size_t capacity = moe_activation_bytes(rows, top_k, I, widths, /*prefill=*/true);
  const size_t codes = size_t(M) * I, scales = codes / 32;
  if (capacity < codes + scales + 20) throw std::logic_error("MXFP8 activation buffer lacks its read margin");
  std::vector<uint8_t> staged(capacity + 32, 0xff), got(staged.size());
  CK(cuda_copy(staged.data(), msc.q8_a, codes, cudaMemcpyDeviceToHost));
  CK(cuda_copy(staged.data() + codes, msc.q8_d, scales, cudaMemcpyDeviceToHost));
  Vec want_u(size_t(M) * I), want_y(size_t(rows) * H, 0.0), yo(static_cast<size_t>(H));
  for (int p = 0; p < M; ++p) {
    const int e = eidx[size_t(p)], r = p / top_k;
    Vec xr = slice(x, size_t(r) * H, H), ar = slice(run.a, size_t(p) * I, I);
    ops::round_mxfp8(xr.data(), H);
    ops::linear_expert_f64(xr.data(), H, wu.f64.data(), e, I, &want_u[size_t(p) * I]);
    ops::round_mxfp8(ar.data(), I);
    ops::linear_expert_f64(ar.data(), I, wd.f64.data(), e, H, yo.data());
    for (int c = 0; c < H; ++c) want_y[size_t(r) * H + c] += ew[size_t(p)] * yo[size_t(c)];
  }
  expect("RELU2 experts with MXFP8 inputs: up" + tag, run.u, want_u, 5e-5);
  expect("RELU2 experts with MXFP8 inputs: output" + tag, run.y, want_y, 5e-5);
  expect_regimes("RELU2 experts with MXFP8 inputs: up values" + tag, run.u);

  for (int r0 = 0; r0 < rows;) {
    const int R = rows - r0 < 34 ? rows - r0 : 17;
    pass(r0, R);
    r0 += R;
  }
  const ExpertRun narrow = result();
  expect_bits("RELU2 experts with MXFP8 inputs: up = passes of 17 rows" + tag, run.u, narrow.u);
  expect_bits("RELU2 experts with MXFP8 inputs: output = passes of 17 rows" + tag, run.y, narrow.y);

  // up staging relu2, resident and through the tables
  const PagedExperts pg = paged_experts(wu, wd, G, E / G / 2);
  const ExpertGroupTable up_gt = pg.up_table(), dn_gt = pg.down_table();
  uint8_t* act8 = dev<uint8_t>(staged.size());
  for (const bool paged : {false, true}) {
    const std::string rt = (paged ? ", paged groups" : "") + tag;
    CK(cudaMemsetAsync(act8, 0xff, staged.size(), TL.st));
    const MoeQ8Out rows8 = moe_act8_in(act8, M, I);
    const int g = moe_gate_up(d_x, H, paged ? with_table(wu.w, up_gt) : wu.w, d_eidx, rows, top_k, I, H, act, true,
                              nullptr, I, &msc, TL, [&](MoeGateUp& p) { p.out_q8 = rows8; });
    moe_down(nan_act, I, paged ? with_table(wd.w, dn_gt) : wd.w, d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
             [&](MoeDown& p) { p.act_q8 = rows8; p.grouped = g; });
    expect_bits("RELU2 experts with MXFP8 inputs: up staging relu2 into the down GEMM" + rt,
                down(y, size_t(rows) * H), run.y);
    CK(cuda_copy(got.data(), act8, got.size(), cudaMemcpyDeviceToHost));
    expect_true("RELU2 experts with MXFP8 inputs: staged bytes and guard" + rt, got == staged);
    poison(y, size_t(rows) * H);
    if (!paged) continue;
    moe_gate_up(d_x, H, with_table(wu.w, up_gt), d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, TL);
    expect_bits("RELU2 experts with MXFP8 inputs: up" + rt, down(raw, size_t(M) * I), run.u);
  }
  expect_true("RELU2 experts with MXFP8 inputs: int8 rows staged for the down GEMM refused" + tag, refused([&] {
                moe_down(nan_act, I, wd.w, d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
                         [&](MoeDown& p) { p.q8_ready = true; });
              }));
  free_paged(pg);
  free_all({d_x, d_ew, d_eidx, raw, av, y, nan_act, act8});
  free_scratch(msc);
  free_mat(wu.w, false);
  free_mat(wd.w, false);
}

// RELU2 experts of one shape on every GPU path moe_layer takes for them (test_relu2_experts): up [E][I][H] of up_dtype
// and down [E][H][I] of dn_dtype in 8 bits, H the experts' width (the latent's, or the hidden's).
void relu2_experts_case(int up_dtype, int dn_dtype, int H, int I) {
  constexpr int E = 16, top_k = 2, kRows = 40, G = 4, kDevGroups = 2;
  seed("relu2_experts", up_dtype, dn_dtype, H, I);
  const std::string tag = std::string(" (") + block_type(up_dtype).name + " up, " + block_type(dn_dtype).name +
                          " down, H " + std::to_string(H) + ", I " + std::to_string(I) + ")";
  const ExpertSet wu = expert_set(up_dtype, E, I, H), wd = expert_set(dn_dtype, E, H, I);
  const MoeAct act{FLYX_MOE_RELU2, 0.f, kLimit, nullptr};
  // the rows: up's values about twice the limit
  const double x_scale = pow2_near(2 * kLimit / (std::sqrt(double(H)) * rms_of(wu.f64)));
  Vec x = randv(size_t(kRows) * H, 1.0);
  for (double& v : x) v = double(float(v * x_scale));
  std::vector<int> eidx;
  Vec ew;
  route_rows(kRows, E, top_k, &eidx, &ew);
  // The same MXFP4 down rows must agree in a singleton, a full two-row tile and a four-row tile.
  if (dn_dtype == FLYX_DT_GGML_MXFP4)
    for (int r = 1; r < 4; ++r) std::copy_n(eidx.begin(), top_k, eidx.begin() + r * top_k);
  float* d_x = up(x);
  float* d_ew = up(ew);
  int* d_eidx = up_i(eidx);
  MoeScratch msc = moe_scratch(kRows, top_k, E, H, I);
  const size_t pairs = size_t(kRows) * top_k;
  float* raw = poisoned(pairs * I);
  float* av = poisoned(pairs * I);
  float* y = poisoned(size_t(kRows) * H);
  float* nan_act = poisoned(pairs * I);  // a down GEMM's float32 input it must not read (q8_ready)
  auto poison_all = [&] {
    poison(raw, pairs * I);
    poison(av, pairs * I);
    poison(y, size_t(kRows) * H);
  };
  auto result = [&](int rows) {
    const size_t M = size_t(rows) * top_k;
    return ExpertRun{down(raw, M * I), down(av, M * I), down(y, size_t(rows) * H)};
  };
  // moe_layer on resident experts (MoeRun::resident_experts): the raw up rows, relu2 after them, the down GEMM and its
  // sum
  auto unified = [&](const ExpertMat& u_m, const ExpertMat& d_m, int rows, int r0) {
    poison_all();
    const int* ids = d_eidx + size_t(r0) * top_k;
    const int g = moe_gate_up(d_x + size_t(r0) * H, H, u_m, ids, rows, top_k, I, H, act, false, raw, I, &msc, TL);
    moe_act_rows(raw, I, I, act, ids, av, I, rows * top_k, 0);
    moe_down(av, I, d_m, ids, d_ew + size_t(r0) * top_k, rows, top_k, H, I, y, H, false, &msc, TL,
             [&](MoeDown& p) { p.grouped = g; });
    return result(rows);
  };
  std::vector<ExpertRun> res(size_t(kRows) + 1);
  for (const int rows : {1, 2, 4, 8, 16, kRows}) res[size_t(rows)] = unified(wu.w, wd.w, rows, 0);

  // float64, each GEMM on the 8-bit rows it takes of its input
  auto against_f64 = [&](const ExpertRun& run, int rows, const std::string& how, bool mxfp8 = false) {
    const auto round_row = [&](double* row, int K) {
      if (mxfp8) ops::round_mxfp8(row, K);
      else round_q8_row(row, K);
    };
    const int M = rows * top_k;
    Vec want_u(size_t(M) * I), want_a(size_t(M) * I), want_y(size_t(rows) * H, 0.0), yo(static_cast<size_t>(H));
    for (int p = 0; p < M; ++p) {
      const int e = eidx[size_t(p)], r = p / top_k;
      Vec xr = slice(x, size_t(r) * H, H), ar = slice(run.a, size_t(p) * I, I);
      round_row(xr.data(), H);
      ops::linear_expert_f64(xr.data(), H, wu.f64.data(), e, I, &want_u[size_t(p) * I]);
      for (int i = 0; i < I; ++i) want_a[size_t(p) * I + i] = ops::relu2(run.u[size_t(p) * I + i], kLimit);
      round_row(ar.data(), I);
      ops::linear_expert_f64(ar.data(), I, wd.f64.data(), e, H, yo.data());
      for (int c = 0; c < H; ++c) want_y[size_t(r) * H + c] += ew[size_t(p)] * yo[size_t(c)];
    }
    const std::string rt = how + tag + " rows " + std::to_string(rows);
    expect("RELU2 experts' up" + rt, run.u, want_u, 5e-5);
    expect_each("RELU2 experts' relu2" + rt, run.a, want_a, 1e-6);
    expect("RELU2 experts' output" + rt, run.y, want_y, 5e-5);
  };
  for (const int rows : {16, kRows}) against_f64(res[size_t(rows)], rows, "");
  expect_regimes("RELU2 experts' up values" + tag, res[kRows].u);
  // the 8-bit MXFP4 pass kernel (MoeScratch::mxfp4_passes, moe_mxfp4_q8_pass) in the pass of 40: against float64, and
  // the prompt MMQ kernel's bits of each projection that has MXFP4 blocks
  const bool pass_kernel = dn_dtype == FLYX_DT_GGML_MXFP4;
  if (pass_kernel) {
    msc.mxfp4_passes = true;
    const int M = kRows * top_k;
    const std::string rt = tag + " rows " + std::to_string(kRows);
    const ExpertRun run = unified(wu.w, wd.w, kRows, 0);
    against_f64(run, kRows, " on the 8-bit pass kernel");
    expect_bits("RELU2 experts on the 8-bit pass kernel: up = the MMQ kernel's" + rt, run.u, res[kRows].u);
    expect_bits("RELU2 experts on the 8-bit pass kernel: output = the MMQ kernel's" + rt, run.y, res[kRows].y);
    // its input from swiglu_moe_q8 (q8_ready: the float32 rows unread)
    poison(y, size_t(kRows) * H);
    const int g = moe_gate_up(d_x, H, wu.w, d_eidx, kRows, top_k, I, H, act, false, raw, I, &msc, TL);
    swiglu_moe_q8(raw, I, I, M, msc, false, 0, FLYX_MOE_RELU2, kLimit);
    const Q8Rows want = moe_q8_planes(msc, M, I, false);
    moe_down(nan_act, I, wd.w, d_eidx, d_ew, kRows, top_k, H, I, y, H, false, &msc, TL,
             [&](MoeDown& p) { p.q8_ready = true; p.grouped = g; });
    expect_bits("RELU2 experts on the 8-bit pass kernel: swiglu_moe_q8 into the down GEMM" + rt,
                down(y, size_t(kRows) * H), res[kRows].y);
    // up's activations staged by its own GEMM (act8)
    const bool staged = moe_mxfp4_act8_staged(wu.w, kRows, TL, &msc) && moe_mxfp4_act8_staged(wd.w, kRows, TL, &msc);
    expect_true("moe_mxfp4_act8_staged takes MXFP4 experts alone" + rt, staged == (up_dtype == FLYX_DT_GGML_MXFP4));
    if (staged) {
      const MoeQ8Out rows8 = moe_q8_out_in(av, M, I, /*mins=*/false);
      poison_all();
      poison_moe_q8(msc, M, I);
      const int ga = moe_gate_up(d_x, H, wu.w, d_eidx, kRows, top_k, I, H, act, true, nullptr, I, &msc, TL,
                                 [&](MoeGateUp& p) { p.out_q8 = rows8; });
      const MoeScratch got = moe_down_scratch(msc, rows8, M, I);
      expect_true("RELU2 experts' up staging relu2 = up GEMM, swiglu_moe_q8" + rt,
                  moe_q8_planes(got, M, I, false) == want);
      moe_down(nan_act, I, wd.w, d_eidx, d_ew, kRows, top_k, H, I, y, H, false, &msc, TL,
               [&](MoeDown& p) { p.act_q8 = rows8; p.grouped = ga; });
      expect_bits("RELU2 experts' up staging relu2 into the down GEMM = the MMQ kernels'" + rt,
                  down(y, size_t(kRows) * H), res[kRows].y);
    }
    msc.mxfp4_passes = false;
  }
  // the pass of 40 with MXFP8 inputs (MoeScratch::mxfp8_passes) against float64
  ExpertRun mxfp8_run;
  const bool mxfp8_kernel = up_dtype == FLYX_DT_GGML_MXFP4 && pass_kernel && moe_mxfp4_mxfp8_supported();
  if (mxfp8_kernel) {
    msc.mxfp4_passes = msc.mxfp8_passes = true;
    mxfp8_run = unified(wu.w, wd.w, kRows, 0);
    against_f64(mxfp8_run, kRows, " with MXFP8 inputs", true);
    msc.mxfp4_passes = msc.mxfp8_passes = false;
  }
  // the kernels a pass of kRows runs on, with the resident experts' results
  struct PassKernel {
    const char* name;
    bool mxfp4, mxfp8;
    const ExpertRun* resident;
  };
  std::vector<PassKernel> pass_kernels = {{"", false, false, &res[kRows]}};
  if (pass_kernel) pass_kernels.push_back({", the 8-bit pass kernel", true, false, &res[kRows]});
  if (mxfp8_kernel) pass_kernels.push_back({", the MXFP8 pass kernel", true, true, &mxfp8_run});
  {  // moe_act_rows = relu2; R: the first rows of 16 and a row alone, the bits they have among 16
    const int M = 16 * top_k;
    float* du = up(res[16].u);
    float* r2 = poisoned(size_t(M) * I);
    swiglu(du, I, I, r2, I, M, 0, FLYX_MOE_RELU2, false, kLimit);
    expect_bits("RELU2 experts' moe_act_rows = relu2" + tag, down(r2, size_t(M) * I), res[16].a);
    for (const int rows : {1, 2, 4, 8}) {
      const size_t m = size_t(rows) * top_k;
      const std::string rt = tag + ": rows " + std::to_string(rows) + " = among 16";
      expect_bits("RELU2 experts' up" + rt, res[size_t(rows)].u, slice(res[16].u, 0, m * I));
      expect_bits("RELU2 experts' relu2" + rt, res[size_t(rows)].a, slice(res[16].a, 0, m * I));
      expect_bits("RELU2 experts' output" + rt, res[size_t(rows)].y, slice(res[16].y, 0, size_t(rows) * H));
    }
    const ExpertRun alone = unified(wu.w, wd.w, 1, 13);
    const std::string rt = tag + ": row 13 alone = among 16";
    expect_bits("RELU2 experts' up" + rt, alone.u, slice(res[16].u, size_t(13) * top_k * I, size_t(top_k) * I));
    expect_bits("RELU2 experts' output" + rt, alone.y, slice(res[16].y, size_t(13) * H, size_t(H)));

    // swiglu_moe_q8's RELU2 = moe_act_rows then moe_stage_q8 (F)
    float* da = up(res[16].a);
    Q8Rows plain;
    for (const bool mins : {false, true}) {
      poison_moe_q8(msc, M, I);
      moe_stage_q8(da, I, I, M, msc, mins, 0);
      const Q8Rows staged = moe_q8_planes(msc, M, I, mins);
      poison_moe_q8(msc, M, I);
      swiglu_moe_q8(du, I, I, M, msc, mins, 0, FLYX_MOE_RELU2, kLimit);
      expect_true(std::string("swiglu_moe_q8 RELU2 = moe_act_rows, moe_stage_q8") + (mins ? " with minima" : "") + tag,
                  moe_q8_planes(msc, M, I, mins) == staged);
      if (!mins) plain = staged;
    }
    // rows of more than 1024 values, a block each 1024 of them: M / 5 rows of 5 I
    for (const bool mins : {false, true}) {
      const int W = 5 * I, Mw = M / 5;
      poison_moe_q8(msc, Mw, W);
      moe_stage_q8(da, W, W, Mw, msc, mins, 0);
      const Q8Rows staged = moe_q8_planes(msc, Mw, W, mins);
      poison_moe_q8(msc, Mw, W);
      swiglu_moe_q8(du, W, W, Mw, msc, mins, 0, FLYX_MOE_RELU2, kLimit);
      expect_true("swiglu_moe_q8 RELU2 of rows of " + std::to_string(W) + " = moe_act_rows, moe_stage_q8" +
                      (mins ? " with minima" : "") + tag,
                  moe_q8_planes(msc, Mw, W, mins) == staged);
    }
    float* wide = spread(du, M, I, I + 1);
    poison_moe_q8(msc, M, I);
    swiglu_moe_q8(wide, I + 1, I, M, msc, false, 0, FLYX_MOE_RELU2, kLimit);
    expect_true("swiglu_moe_q8 RELU2 of rows apart off 16 bytes" + tag, moe_q8_planes(msc, M, I, false) == plain);
    for (float* p : {du, r2, da, wide}) CK(cudaFree(p));
  }
  // rounds: relu2 into the down GEMM's 8-bit rows (swiglu_moe_q8, q8_ready) where moe_round_q8_down takes them, the
  // bits of moe_act_rows' path even when the next launch can start before its producer finishes
  KernelOptions dependent = opts(TL);
  dependent.pdl = true;
  Launch round = TL;
  round.opt = &dependent;
  round.round_rows = true;
  for (const int rows : {1, 2, 4, 16}) {
    const std::string rt = tag + " rows " + std::to_string(rows);
    const bool takes = moe_round_q8_down(wd.w, rows, top_k, I, &msc, round);
    expect_true("moe_round_q8_down takes the RELU2 experts' down" + rt, takes);
    if (!takes) continue;
    poison_all();
    const int g = moe_gate_up(d_x, H, wu.w, d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, round);
    swiglu_moe_q8(raw, I, I, rows * top_k, msc, moe_q8_mins(wd.w), 0, FLYX_MOE_RELU2, kLimit);
    moe_down(nan_act, I, wd.w, d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, round,
             [&](MoeDown& p) { p.q8_ready = true; p.grouped = g; });
    expect_bits("RELU2 experts' swiglu_moe_q8 into the down GEMM = moe_act_rows" + rt, down(y, size_t(rows) * H),
                res[size_t(rows)].y);
  }
  q8out_limit_case(wu, d_x, d_eidx, raw, msc, tag);

  {  // mapped: the whole matrices in mapped host memory
    const ExpertMat mu = mapped_of(wu), md = mapped_of(wd);
    for (const int rows : {4, 16, kRows}) {
      const ExpertRun m = unified(mu, md, rows, 0);
      const std::string rt = tag + " rows " + std::to_string(rows);
      expect_bits("RELU2 experts mapped: up = resident" + rt, m.u, res[size_t(rows)].u);
      expect_bits("RELU2 experts mapped: output = resident" + rt, m.y, res[size_t(rows)].y);
    }
    free_mat(mu, true);
    free_mat(md, true);
  }

  // paged groups: groups of G, kDevGroups of them in device memory, the others read in place from mapped host memory
  const PagedExperts pg = paged_experts(wu, wd, G, kDevGroups);
  const ExpertGroupTable up_gt = pg.up_table(), dn_gt = pg.down_table();
  expect_true("moe_gate_up refuses RELU2 fused in the GEMM of experts in groups" + tag, refused([&] {
                moe_gate_up(d_x, H, with_table(wu.w, up_gt), d_eidx, 4, top_k, I, H, act, true, av, I, &msc, TL);
              }));
  for (const int rows : {1, 4, 16}) {  // rounds: the grouped dp4a GEMMs (GroupedMoe::dp4a)
    const int M = rows * top_k;
    const std::string rt = tag + " rows " + std::to_string(rows);
    const bool takes = moe_grouped_dp4a_takes(wu.w, rows, top_k, H, &msc, TL) &&
                       moe_grouped_dp4a_takes(wd.w, rows, top_k, I, &msc, TL);
    expect_true("RELU2 experts in paged groups: the grouped dp4a GEMMs take their rounds" + rt, takes);
    if (!takes) continue;
    poison_all();
    const int g =
        moe_gate_up(d_x, H, with_table(wu.w, up_gt), d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, TL);
    moe_act_rows(raw, I, I, act, d_eidx, av, I, M, 0);
    moe_down(av, I, with_table(wd.w, dn_gt), d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
             [&](MoeDown& p) { p.grouped = g; });
    const ExpertRun p = result(rows);
    expect_bits("RELU2 experts in paged groups: up = resident" + rt, p.u, res[size_t(rows)].u);
    expect_bits("RELU2 experts in paged groups: output = resident" + rt, p.y, res[size_t(rows)].y);
    poison(y, size_t(rows) * H);
    swiglu_moe_q8(raw, I, I, M, msc, moe_q8_mins(wd.w), 0, FLYX_MOE_RELU2, kLimit);
    moe_down(nan_act, I, with_table(wd.w, dn_gt), d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
             [&](MoeDown& p) { p.q8_ready = true; p.grouped = g; });
    expect_bits("RELU2 experts in paged groups: swiglu_moe_q8 into the down GEMM" + rt, down(y, size_t(rows) * H),
                res[size_t(rows)].y);
  }
  // a pass: the group tables where moe_grouped_blocks_takes (MXFP4 too) (GroupedMoe::blocks), else a bank a group; on
  // the prompt MMQ kernels, then MXFP4 blocks on the 8-bit and the MXFP8 pass kernels
  for (const PassKernel& k : pass_kernels) {
    msc.mxfp4_passes = k.mxfp4;
    msc.mxfp8_passes = k.mxfp8;
    const ExpertRun& want = *k.resident;
    const int rows = kRows, M = rows * top_k;
    poison_all();
    int grouped = 0;
    const bool up_table = moe_grouped_blocks_takes(wu.w, rows, top_k, &msc, true);
    if (up_table)
      grouped = moe_gate_up(d_x, H, with_table(wu.w, up_gt), d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, TL);
    else
      for (int g = 0; g < pg.groups; ++g)
        moe_gate_up(d_x, H, pg.group(wu.w, g, false), d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, TL,
                    [&](MoeGateUp& p) { p.bank = {g * G, G}; });
    moe_act_rows(raw, I, I, act, d_eidx, av, I, M, 0);
    const bool dn_table = moe_grouped_blocks_takes(wd.w, rows, top_k, &msc, true);
    if (dn_table) {
      moe_down(av, I, with_table(wd.w, dn_gt), d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
               [&](MoeDown& p) { p.grouped = grouped; });
    } else {
      for (int g = 0; g < pg.groups; ++g)
        moe_down(av, I, pg.group(wd.w, g, true), d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
                 [&](MoeDown& p) { p.bank = {g * G, G}; p.defer_reduce = true; });
      moe_sum_slots(msc.down_buf, d_ew, rows, top_k, H, y, false, 0, true, msc.down16, d_eidx, nullptr);
    }
    const ExpertRun p = result(rows);
    const std::string rt = tag + " rows " + std::to_string(rows) + k.name +
                           (up_table ? ", up's tables" : ", up a bank a group") +
                           (dn_table ? ", down's tables" : ", down a bank a group");
    expect_bits("RELU2 experts in paged groups, a pass: up = resident" + rt, p.u, want.u);
    expect_bits("RELU2 experts in paged groups, a pass: output = resident" + rt, p.y, want.y);
    if (k.mxfp4 && up_table && dn_table && moe_mxfp4_act8_staged(wu.w, rows, TL, &msc)) {
      poison_all();
      const MoeQ8Out rows8 = moe_q8_out_in(av, M, I, /*mins=*/false);
      grouped = moe_gate_up(d_x, H, with_table(wu.w, up_gt), d_eidx, rows, top_k, I, H, act, true, nullptr, I, &msc, TL,
                            [&](MoeGateUp& p) { p.out_q8 = rows8; });
      moe_down(nan_act, I, with_table(wd.w, dn_gt), d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL,
               [&](MoeDown& p) { p.act_q8 = rows8; p.grouped = grouped; });
      expect_bits("RELU2 experts in paged groups, a pass, up staging relu2: output = resident" + rt,
                  down(y, size_t(rows) * H), want.y);
    }
  }
  msc.mxfp4_passes = msc.mxfp8_passes = false;
  {  // a pass gathered (paged_pass_gather.h): the cold experts it routes to copied in waves of every one, 3 and 1; then
     // half of them alone, the layer having fewer on the device than its layout left there
    const int rows = kRows, M = rows * top_k, dev_experts = kDevGroups * G;
    std::vector<uint8_t> resident(size_t(E), 0);
    std::fill_n(resident.begin(), dev_experts, uint8_t(1));
    uint8_t* d_res = dev<uint8_t>(size_t(E));
    CK(cuda_copy(d_res, resident.data(), size_t(E), cudaMemcpyHostToDevice));
    PassGatherLayer l;
    l.layer.gate = wu.w;
    l.layer.down = wd.w;
    l.layer.gate_planes = {pg.up_data, pg.up_scales, 0, pg.up_ds, pg.up_ss};
    l.layer.down_planes = {pg.dn_data, pg.dn_scales, 0, pg.dn_ds, pg.dn_ss};
    l.layer.group_bases = pg.bases;
    l.layer.resident = d_res;
    l.layer.group_experts = G;
    l.layer.hidden = H, l.layer.inter = I, l.layer.n_experts = E, l.layer.top_k = top_k;
    l.layer.act = act;
    l.cold_experts = E - dev_experts;
    StageLane lane;
    lane.create(kPassGatherLaneEvents, /*high_priority=*/false);
    PassGatherSlice r;
    r.x = d_x, r.ids = d_eidx, r.weights = d_ew, r.rows = rows;
    r.gu = raw, r.ld_gu = I, r.act = av, r.out = y;
    r.sc = &msc;
    r.L = TL;
    r.lane = &lane;
    std::vector<int> cold;  // the cold experts the rows route to, in expert order: the plan's copies
    for (int p = 0; p < M; ++p)
      if (!resident[size_t(eidx[size_t(p)])]) cold.push_back(eidx[size_t(p)]);
    std::sort(cold.begin(), cold.end());
    cold.erase(std::unique(cold.begin(), cold.end()), cold.end());
    auto ring_for = [&](int slots) {
      return pass_gather_header_bytes(E, M) + 2 * std::max(pass_gather_half_bytes(l.layer.gate_planes, false, slots),
                                                           pass_gather_half_bytes(l.layer.down_planes, false, slots));
    };
    const int all_cold = l.cold_experts, half_cold = std::max(1, int(cold.size()) / 2);
    for (const PassKernel& k : pass_kernels) {
      msc.mxfp4_passes = k.mxfp4;
      msc.mxfp8_passes = k.mxfp8;
      const ExpertRun& want = *k.resident;
      for (const auto [known, slots] : {std::pair{all_cold, all_cold}, {all_cold, 3}, {all_cold, 1}, {half_cold, 1}}) {
        l.cold_experts = known;
        r.ring_bytes = ring_for(slots);
        r.ring = dev<uint8_t>(r.ring_bytes);
        const std::string rt = tag + " rows " + std::to_string(rows) + k.name + ", waves of " +
                               std::to_string(slots) + (known < all_cold ? ", half of the experts" : "");
        const char* why = paged_pass_gather_refusal(l, r);
        expect_true("RELU2 experts in paged groups, a pass gathered: taken" + rt +
                        (why ? std::string(" (") + why + ")" : ""),
                    !why);
        expect_true("RELU2 experts in paged groups, a pass gathered: its ring holds the waves" + rt,
                    pass_gather_slots(l, M, r.ring_bytes) == slots);
        if (!why) {
          poison_all();
          run_paged_pass_gather(l, r);
          const ExpertRun p = result(rows);
          expect_bits("RELU2 experts in paged groups, a pass gathered: up = resident" + rt, p.u, want.u);
          expect_bits("RELU2 experts in paged groups, a pass gathered: relu2 = resident" + rt, p.a, want.a);
          expect_bits("RELU2 experts in paged groups, a pass gathered: output = resident" + rt, p.y, want.y);
          if (k.mxfp4 && moe_mxfp4_act8_staged(wu.w, rows, TL, &msc) && moe_mxfp4_act8_staged(wd.w, rows, TL, &msc)) {
            // up staging relu2 for down in act's place, no raw row written (gu null)
            poison_all();
            PassGatherSlice staged = r;
            staged.act_q8 = moe_q8_out_in(av, M, I, /*mins=*/false);
            staged.gu = nullptr;
            run_paged_pass_gather(l, staged);
            expect_bits("RELU2 experts in paged groups, a pass gathered, up staging relu2: output = resident" + rt,
                        down(y, size_t(rows) * H), want.y);
          }
          // the plan in the ring's header: the copies, their experts in expert order, each pair's id (a copy's from
          // E on)
          int count = -1;
          std::vector<int> order(static_cast<size_t>(E)), gids(static_cast<size_t>(M));
          const uint8_t* at = r.ring;
          CK(cuda_copy(&count, at, sizeof(int), cudaMemcpyDeviceToHost));
          at += checkpoint_align(sizeof(int));
          CK(cuda_copy(order.data(), at, order.size() * sizeof(int), cudaMemcpyDeviceToHost));
          at += checkpoint_align(order.size() * sizeof(int));
          CK(cuda_copy(gids.data(), at, gids.size() * sizeof(int), cudaMemcpyDeviceToHost));
          bool plan = count == std::min(known, int(cold.size()));
          for (int i = 0; plan && i < count; ++i) plan = order[size_t(i)] == cold[size_t(i)];
          for (int q = 0; plan && q < M; ++q) {
            const int e = eidx[size_t(q)], gid = gids[size_t(q)];
            const int rank = int(std::lower_bound(cold.begin(), cold.end(), e) - cold.begin());
            plan = gid == (resident[size_t(e)] || rank >= count ? e : E + rank);
          }
          expect_true("pass_gather_plan: " + std::to_string(count) + " copies of " + std::to_string(cold.size()) +
                          " cold experts routed to" + rt,
                      plan && count > 0);
        }
        CK(cudaFree(r.ring));
      }
    }
    msc.mxfp4_passes = msc.mxfp8_passes = false;
    l.cold_experts = all_cold;
    // refused: a ring of no whole copy; a round's rows (not the prompt MMQ kernel's); every expert on the device
    r.ring_bytes = ring_for(1) - 1;
    r.ring = dev<uint8_t>(r.ring_bytes);
    bool refusals = paged_pass_gather_refusal(l, r) != nullptr;
    r.ring_bytes = ring_for(1);
    PassGatherSlice round = r;
    round.rows = FLYX_MAX_ROWS;
    refusals &= paged_pass_gather_refusal(l, round) != nullptr;
    PassGatherLayer warm = l;
    warm.cold_experts = 0;
    refusals &= paged_pass_gather_refusal(warm, r) != nullptr;
    expect_true("paged_pass_gather_refusal: a ring of no copy, a round, every expert on the device" + tag, refusals);
    CK(cudaFree(r.ring));
    free_all({d_res});
  }
  {  // gathered rounds: every cold expert of the round copied, then one alone (the others read in place)
    std::vector<uint8_t> resident(size_t(E), 0);
    std::fill_n(resident.begin(), kDevGroups * G, uint8_t(1));
    uint8_t* d_res = dev<uint8_t>(size_t(E));
    CK(cuda_copy(d_res, resident.data(), size_t(E), cudaMemcpyHostToDevice));
    int* d_ids = dev<int>(size_t(E));
    int* d_slot = dev<int>(size_t(E));
    uint8_t* gathered = dev<uint8_t>(gather_bytes(pg, E));
    int copied = 0, in_vram = 0, in_host = 0;
    for (const int rows : {1, 4, 8}) {
      const int M = rows * top_k;
      const int r0 = mixed_rows(eidx, top_k, rows, kRows, kDevGroups * G);
      const ExpertRun want = unified(wu.w, wd.w, rows, r0);
      const float* xs = d_x + size_t(r0) * H;
      const int* es = d_eidx + size_t(r0) * top_k;
      const float* ws = d_ew + size_t(r0) * top_k;
      for (const int copies : {M, 1}) {
        gather_plan(es, M, d_res, E, copies, d_ids, d_slot, 0);
        GroupedGatherPlanes planes;
        const ExpertMat up_copies = gather_copies(wu.w, pg, false, copies, gathered, &planes);
        gather_copy_grouped(planes, es, d_slot, M, 0);
        poison_all();
        moe_gate_up(xs, H, with_table(wu.w, up_gt), d_ids, rows, top_k, I, H, act, false, raw, I, &msc, TL,
                    [&](MoeGateUp& p) { p.bank = {0, E}; });
        moe_gate_up(xs, H, up_copies, d_ids, rows, top_k, I, H, act, false, raw, I, &msc, TL,
                    [&](MoeGateUp& p) { p.q8_ready = true; p.bank = {E, copies}; });
        const ExpertMat dn_copies = gather_copies(wd.w, pg, true, copies, gathered, &planes);
        gather_copy_grouped(planes, es, d_slot, M, 0);
        moe_act_rows(raw, I, I, act, d_ids, av, I, M, 0);
        moe_down(av, I, with_table(wd.w, dn_gt), d_ids, ws, rows, top_k, H, I, y, H, false, &msc, TL,
                 [&](MoeDown& p) { p.bank = {0, E}; p.defer_reduce = true; });
        moe_down(av, I, dn_copies, d_ids, ws, rows, top_k, H, I, y, H, false, &msc, TL,
                 [&](MoeDown& p) { p.q8_ready = true; p.bank = {E, copies}; p.defer_reduce = true; });
        moe_sum_slots(msc.down_buf, ws, rows, top_k, H, y, false, 0);
        const ExpertRun got = result(rows);
        for (const int id : down_i(d_ids, size_t(M))) {
          if (id >= E) ++copied;
          else if (resident[size_t(id)]) ++in_vram;
          else ++in_host;
        }
        const std::string rt = tag + " rows " + std::to_string(r0) + ".." + std::to_string(r0 + rows) + ", " +
                               std::to_string(copies) + (copies == 1 ? " copy" : " copies");
        expect_bits("RELU2 experts gathered: up = resident" + rt, got.u, want.u);
        expect_bits("RELU2 experts gathered: relu2 = resident" + rt, got.a, want.a);
        expect_bits("RELU2 experts gathered: output = resident" + rt, got.y, want.y);
      }
    }
    expect_true("RELU2 experts gathered" + tag + ": " + std::to_string(copied) + " pairs on copies, " +
                    std::to_string(in_vram) + " in device memory, " + std::to_string(in_host) +
                    " in place in host memory",
                copied > 0 && in_vram > 0 && in_host > 0);
    free_all({d_res, d_ids, d_slot, gathered});
  }
  {  // the gathered round as the layer runs it (paged_gather.h): the direct round and the gathered one, every cold
     // expert of the round copied and one alone, unfused and fused (fused: up's activations in 8 bits where
     // moe_dp4a_q8out_takes them, MoeGateUp::out_q8), the resident experts' bits
    std::vector<uint8_t> resident(size_t(E), 0);
    std::fill_n(resident.begin(), kDevGroups * G, uint8_t(1));
    uint8_t* d_res = dev<uint8_t>(size_t(E));
    CK(cuda_copy(d_res, resident.data(), size_t(E), cudaMemcpyHostToDevice));
    PagedGatherLayer l;
    l.gate = wu.w;
    l.down = wd.w;
    l.gate_planes = {pg.up_data, pg.up_scales, 0, pg.up_ds, pg.up_ss};
    l.down_planes = {pg.dn_data, pg.dn_scales, 0, pg.dn_ds, pg.dn_ss};
    l.group_bases = pg.bases;
    l.group_hosts = pg.hosts;
    l.resident = d_res;
    l.group_experts = G;
    l.hidden = H;
    l.inter = I;
    l.n_experts = E;
    l.top_k = top_k;
    l.act = act;
    PagedGatherRound r;
    r.gu = raw;
    r.act = av;
    r.out = y;
    r.sc = &msc;
    r.L = TL;
    r.gather_ids = dev<int>(size_t(E));
    r.gather_slot = dev<int>(size_t(E));
    r.gathered_bytes = paged_layer_gather_bytes(l, E, /*fuse=*/true);
    r.gathered = dev<uint8_t>(r.gathered_bytes);
    CK(cudaStreamCreateWithFlags(&r.side.st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&r.side.fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&r.side.join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&r.copied, cudaEventDisableTiming));
    int copied = 0, in_vram = 0, in_host = 0, q8_out = 0;
    for (const int rows : {1, 4, 8}) {
      const int M = rows * top_k;
      const int r0 = mixed_rows(eidx, top_k, rows, kRows, kDevGroups * G);
      const ExpertRun want = unified(wu.w, wd.w, rows, r0);
      r.x = d_x + size_t(r0) * H;
      r.ids = d_eidx + size_t(r0) * top_k;
      r.weights = d_ew + size_t(r0) * top_k;
      r.rows = rows;
      const std::string rt = tag + " rows " + std::to_string(r0) + ".." + std::to_string(r0 + rows);
      const char* why = paged_gather_refusal(l, rows, &msc, TL);
      expect_true("RELU2 experts' gathered round admitted" + rt + (why ? std::string(": ") + why : ""), !why);
      if (why) continue;
      for (const bool fuse : {false, true}) {
        const MoeGateUp gu = gate_up_of(l, r, fuse);
        q8_out += bool(gu.out_q8);
        const std::string how = rt + (fuse ? (gu.out_q8 ? ", fused, up's activations in 8 bits" : ", fused") : "");
        auto expect_run = [&](const std::string& what) {
          if (!gu.fuse_act) {
            expect_bits(what + ": up = resident" + how, down(raw, size_t(M) * I), want.u);
            expect_bits(what + ": relu2 = resident" + how, down(av, size_t(M) * I), want.a);
          }
          expect_bits(what + ": output = resident" + how, down(y, size_t(rows) * H), want.y);
        };
        poison_all();
        run_paged_direct(l, r, fuse);
        expect_run("RELU2 experts' direct round");
        for (const int copies : {M, 1}) {
          r.max_copies = copies;
          poison_all();
          CK(cudaMemset(r.gathered, 0xee, r.gathered_bytes));
          int waits = 0;
          run_paged_gather(l, r, [&] { ++waits; }, fuse);
          expect_run("RELU2 experts' gathered round, " + std::to_string(copies) + (copies == 1 ? " copy" : " copies"));
          expect_true("RELU2 experts' gathered round waits once for down's copies" + how, waits == 1);
          if (fuse) continue;
          for (const int id : down_i(r.gather_ids, size_t(M))) {
            if (id >= E) ++copied;
            else if (resident[size_t(id)]) ++in_vram;
            else ++in_host;
          }
        }
      }
    }
    expect_true("RELU2 experts' gathered rounds" + tag + ": " + std::to_string(copied) + " pairs on copies, " +
                    std::to_string(in_vram) + " in device memory, " + std::to_string(in_host) +
                    " in place in host memory; " + std::to_string(q8_out) +
                    " fused rounds with up's activations in 8 bits",
                copied > 0 && in_vram > 0 && in_host > 0);
    CK(cudaEventDestroy(r.copied));
    CK(cudaEventDestroy(r.side.join));
    CK(cudaEventDestroy(r.side.fork));
    CK(cudaStreamDestroy(r.side.st));
    free_all({d_res, r.gather_ids, r.gather_slot, r.gathered});
  }
  free_paged(pg);
  free_all({d_x, d_ew, d_eidx, raw, av, y, nan_act});
  free_scratch(msc);
  free_mat(wu.w, false);
  free_mat(wd.w, false);
}

// One expert per group. Experts 1 and 33 arrived this round, but both projections have already landed.
// The tasks cross warp boundaries and split two experts across tiles. The CPU's pairs (-1) have no GPU task.
void resident_first_case() {
  constexpr int E = 65, R = 6, K = 3, M = R * K, H = 64, I = 64, dtype = FLYX_DT_GGML_MXFP4;
  seed("resident_first", E);
  const ExpertSet wu = expert_set(dtype, E, I, H, false), wd = expert_set(dtype, E, H, I, false);
  const PagedExperts pg = paged_experts(wu, wd, 1, E);
  ExpertGroupTable gu = pg.up_table(), dn = pg.down_table();
  const std::vector<int> ids = {1, 32, 64, 64, -1, 1, 33, 1, 64, 1, 32, 64, 33, 64, 1, -1, 33, 64};
  int* d_ids = up_i(ids);
  float* x = up(randv(R * H, 1.0));
  float* raw = dev<float>(M * I);
  MoeScratch sc = moe_scratch(R, K, E, H, I);
  const BankRange bank{0, E};
  const MoeAct act{FLYX_MOE_RELU2, 0.f, kLimit, nullptr};
  auto run = [&] {
    CK(cudaMemset(raw, 0, M * I * sizeof(float)));  // The CPU's pairs have no up result.
    const int grouped = moe_gate_up(x, H, with_table(wu.w, gu), d_ids, R, K, I, H, act, false, raw, I, &sc, TL,
                                    [&](MoeGateUp& p) { p.bank = bank; });
    swiglu_moe_q8(raw, I, I, M, sc, false, TL.st, FLYX_MOE_RELU2, kLimit);
    poison(sc.down_buf, M * H);
    moe_down(raw, I, with_table(wd.w, dn), d_ids, nullptr, R, K, H, I, nullptr, H, false, &sc, TL,
             [&](MoeDown& p) { p.q8_ready = true; p.grouped = grouped; p.bank = bank; p.defer_reduce = true; });
    return down(sc.down_buf, M * H);
  };
  const Vec ref = run();
  std::vector<uint32_t> state(E + 1);  // due[E], then the landed chunk counter
  state[1] = state[33] = kExpertInRoom;
  uint32_t* due = up_plane(state);
  gu.arrivals = {due, due + E, pg.hosts, kExpertAheadDue};
  dn.arrivals = {due, due + E, pg.hosts, kExpertAheadDue | kExpertDownDue};
  expect_bits("resident-first down slots = expert order", run(), ref);

  // Down reuses up's tasks. The pair runs stay in expert order, with arbitrary order inside a run.
  constexpr MoeTask want[] = {{32, 5, 2}, {64, 10, 4}, {64, 14, 2}, {1, 0, 4}, {1, 4, 1}, {33, 7, 3}};
  MoeTask got[std::size(want)];
  CK(cuda_copy(got, sc.tasks, sizeof(got), cudaMemcpyDeviceToHost));
  const auto pairs = down_i(sc.pairs, M);
  bool seen[M]{};
  bool ok = down_i(sc.n_tasks, 1)[0] == int(std::size(want));
  for (size_t i = 0; i < std::size(want); ++i) {
    const auto& t = want[i];
    ok &= got[i].expert == t.expert && got[i].p0 == t.p0 && got[i].nb == t.nb;
    for (int j = 0; j < t.nb; ++j) {
      const int p = pairs[size_t(t.p0 + j)];
      if (p < 0 || p >= M || seen[p] || ids[size_t(p)] != t.expert) ok = false;
      else seen[p] = true;
    }
  }
  for (int p = 0; p < M; ++p) {
    ok &= seen[p] == (ids[size_t(p)] >= 0);
    for (int j = 0; j < H; ++j) ok &= std::isfinite(ref[size_t(p) * H + j]) == seen[p];
  }
  expect_true("resident-first tasks and original pair slots reused by down", ok);
  free_all({x, raw, d_ids, due});
  free_scratch(sc);
  free_paged(pg);
  free_mat(wu.w, false);
  free_mat(wd.w, false);
}

// run_paged_pass_gather's test hooks (PassGatherProbe): each half of the ring poisoned (0xFF bytes: NaN scales) as
// soon as a copy into it may start, and the GEMMs or the copies then held back about a tenth of a millisecond before
// each one, so that a GEMM that does not wait for its copies, or a copy that does not wait for the GEMMs reading its
// half, reads poison or another wave's experts and changes the output.  The waves' GEMMs are counted.
__global__ void k_spin(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}
struct PassHolds {
  bool gemms = false, copies = false;
  int gemms_seen = 0;
};
void hold_gemms(cudaStream_t st, void* ctx) {
  auto* h = static_cast<PassHolds*>(ctx);
  ++h->gemms_seen;
  if (h->gemms) k_spin<<<1, 1, 0, st>>>(300000);
}
void poison_half(cudaStream_t side, uint8_t* half, size_t bytes, void* ctx) {
  CK(cudaMemsetAsync(half, 0xFF, bytes, side));
  if (static_cast<const PassHolds*>(ctx)->copies) k_spin<<<1, 1, 0, side>>>(300000);
}

// The pass gather (paged_pass_gather.h) on SwiGLU experts of one shape in paged groups (G experts a group, kDevGroups
// of them in device memory, the others read in place from mapped host memory), bit for bit the pass over the whole
// matrices in device memory: the activation in the gate|up GEMM (fuse_act) or after it (moe_act_rows); with per-expert
// gains where `gains`; the down sum added to what out holds (accumulate); in slices, the second's rows from r0 > 0
// (MoeRun's slices); two layers back to back on one ring and one lane, the host waiting between them for each one's
// count of copies alone; every half poisoned before a copy into it while the GEMMs or the copies are held back; and a
// router that sends one pair off the device, whose pass launches one wave of each projection.  The host waits for the
// count only where more than one wave could run; without the count (count_host null) every wave the layer's experts
// off the device could fill runs, those past the copies over nothing, for the same bits, as where the router sends no
// pair off the device; a stream being captured is refused a slice that would wait.
void pass_gather_case(int up_dtype, int dn_dtype, bool gains, int H, int I) {
  constexpr int E = 16, top_k = 2, kRows = 48, G = 4, kDevGroups = 2, kSlice = 24;
  seed("pass_gather", up_dtype, dn_dtype, int(gains), H, I);
  const std::string tag = std::string(" (") + block_type(up_dtype).name + " gate|up, " + block_type(dn_dtype).name +
                          " down" + (gains ? ", gains" : "") + ", H " + std::to_string(H) + ", I " +
                          std::to_string(I) + ")";
  // two layers' experts: the second runs right after the first on the same ring
  ExpertSet wu[2] = {expert_set(up_dtype, E, 2 * I, H, false), expert_set(up_dtype, E, 2 * I, H, false)};
  ExpertSet wd[2] = {expert_set(dn_dtype, E, H, I, false), expert_set(dn_dtype, E, H, I, false)};
  if (gains)
    for (ExpertSet* s : {&wu[0], &wu[1], &wd[0], &wd[1]}) with_gains(*s);
  const MoeAct act{FLYX_MOE_SWIGLU, 0.f, 0.f, nullptr};
  const Vec x = randv(size_t(kRows) * H, 1.0), base = randv(size_t(kRows) * H, 1.0);
  std::vector<int> eidx;
  Vec ew;
  route_rows(kRows, E, top_k, &eidx, &ew);
  float* d_x = up(x);
  float* d_base = up(base);
  float* d_ew = up(ew);
  int* d_eidx = up_i(eidx);
  MoeScratch msc = moe_scratch(kRows, top_k, E, H, I);
  const size_t pairs = size_t(kRows) * top_k;
  float* raw = poisoned(pairs * 2 * I);
  float* av = poisoned(pairs * I);
  float* y = poisoned(size_t(kRows) * H);
  float* y2 = poisoned(size_t(kRows) * H);
  // out's rows r0 .. r0 + rows before a pass: base's where it adds to them, else poison
  auto prime = [&](float* out, bool accumulate, int r0, int rows) {
    if (accumulate)
      CK(cuda_copy(out + size_t(r0) * H, d_base + size_t(r0) * H, size_t(rows) * H * sizeof(float),
                   cudaMemcpyDeviceToDevice));
    else
      poison(out + size_t(r0) * H, size_t(rows) * H);
  };
  // the pass over the whole matrices in device memory, rows r0 .. r0 + rows: its output rows
  auto resident = [&](int layer, bool fuse, bool accumulate, int r0, int rows) {
    poison(raw, pairs * 2 * I);
    poison(av, pairs * I);
    prime(y, accumulate, r0, rows);
    const int* ids = d_eidx + size_t(r0) * top_k;
    const float* xs = d_x + size_t(r0) * H;
    const float* ws = d_ew + size_t(r0) * top_k;
    float* ys = y + size_t(r0) * H;
    int g = 0;
    if (fuse) {
      g = moe_gate_up(xs, H, wu[layer].w, ids, rows, top_k, I, H, act, true, av, I, &msc, TL);
    } else {
      g = moe_gate_up(xs, H, wu[layer].w, ids, rows, top_k, I, H, act, false, raw, 2 * I, &msc, TL);
      moe_act_rows(raw, 2 * I, I, act, ids, av, I, rows * top_k, 0);
    }
    moe_down(av, I, wd[layer].w, ids, ws, rows, top_k, H, I, ys, H, accumulate, &msc, TL,
             [&](MoeDown& p) { p.grouped = g; });
    return down(ys, size_t(rows) * H);
  };

  const PagedExperts pg[2] = {paged_experts(wu[0], wd[0], G, kDevGroups), paged_experts(wu[1], wd[1], G, kDevGroups)};
  std::vector<uint8_t> resident_flags(size_t(E), 0);
  std::fill_n(resident_flags.begin(), kDevGroups * G, uint8_t(1));
  uint8_t* d_res = dev<uint8_t>(size_t(E));
  CK(cuda_copy(d_res, resident_flags.data(), size_t(E), cudaMemcpyHostToDevice));
  auto layer_of = [&](int layer) {
    PassGatherLayer l;
    l.layer.gate = wu[layer].w;
    l.layer.down = wd[layer].w;
    const PagedExperts& p = pg[layer];
    l.layer.gate_planes = {p.up_data, p.up_scales, p.up_rs, p.up_ds, p.up_ss};
    l.layer.down_planes = {p.dn_data, p.dn_scales, p.dn_rs, p.dn_ds, p.dn_ss};
    l.layer.group_bases = p.bases;
    l.layer.resident = d_res;
    l.layer.group_experts = G;
    l.layer.has_rs = p.has_rs;
    l.layer.hidden = H, l.layer.inter = I, l.layer.n_experts = E, l.layer.top_k = top_k;
    l.layer.act = act;
    l.cold_experts = E - kDevGroups * G;
    return l;
  };
  const PassGatherLayer layers[2] = {layer_of(0), layer_of(1)};
  PassHolds holds;
  PassGatherProbe probe;
  probe.before_gemm = hold_gemms;
  probe.before_copy = poison_half;
  probe.ctx = &holds;
  PassGatherSlice r;
  r.weights = d_ew;
  r.ld_gu = 2 * I;
  r.gu = raw;
  r.act = av;
  r.sc = &msc;
  r.L = TL;
  r.probe = &probe;
  StageLane lane;
  lane.create(kPassGatherLaneEvents, /*high_priority=*/false);
  r.lane = &lane;
  CK(cudaEventCreateWithFlags(&r.counted, cudaEventDisableTiming));
  CK(cudaHostAlloc(reinterpret_cast<void**>(&r.count_host), sizeof(int), cudaHostAllocDefault));
  // the slice of rows r0 .. r0 + rows of a layer's pass, into out
  auto slice_of = [&](bool fuse, bool accumulate, int r0, int rows, float* out) {
    PassGatherSlice s = r;
    s.x = d_x + size_t(r0) * H;
    s.ids = d_eidx + size_t(r0) * top_k;
    s.weights = d_ew + size_t(r0) * top_k;
    s.rows = rows;
    s.fuse_act = fuse;
    s.out = out + size_t(r0) * H;
    s.accumulate = accumulate;
    return s;
  };
  auto ring_for = [&](int slots) {
    size_t half = 0;
    for (const PassGatherLayer& l : layers)
      half = std::max({half, pass_gather_half_bytes(l.layer.gate_planes, l.layer.has_rs, slots),
                       pass_gather_half_bytes(l.layer.down_planes, l.layer.has_rs, slots)});
    return pass_gather_header_bytes(E, int(pairs)) + 2 * half;
  };
  for (const bool fuse : {true, false}) {
    const std::string ft = tag + (fuse ? ", SwiGLU in the GEMM" : ", SwiGLU after it");
    const Vec want = resident(0, fuse, false, 0, kRows), want_acc = resident(0, fuse, true, 0, kRows);
    const Vec want2 = resident(1, fuse, false, 0, kRows);
    const Vec want_s0 = resident(0, fuse, true, 0, kSlice), want_s1 = resident(0, fuse, true, kSlice, kRows - kSlice);
    for (const int slots : {layers[0].cold_experts, 3, 1}) {
      r.ring_bytes = ring_for(slots);
      r.ring = dev<uint8_t>(r.ring_bytes);
      const std::string rt = ft + ", waves of " + std::to_string(slots);
      const PassGatherSlice whole = slice_of(fuse, false, 0, kRows, y);
      const char* why = paged_pass_gather_refusal(layers[0], whole);
      expect_true("pass gather: taken" + rt + (why ? std::string(" (") + why + ")" : ""), !why);
      if (why) {
        CK(cudaFree(r.ring));
        continue;
      }
      expect_true("pass gather: the ring holds the waves" + rt, pass_gather_slots(layers[0], int(pairs), r.ring_bytes) ==
                                                                     slots);
      for (const PassHolds h : {PassHolds{}, PassHolds{true, false}, PassHolds{false, true}}) {
        holds = h;
        const std::string ht = rt + (h.gemms ? ", the GEMMs held back" : h.copies ? ", the copies held back" : "");
        poison(raw, pairs * 2 * I);
        poison(av, pairs * I);
        prime(y, false, 0, kRows);
        const bool waited = run_paged_pass_gather(layers[0], whole);
        expect_bits("pass gather: output = resident" + ht, down(y, size_t(kRows) * H), want);
        expect_true("pass gather: the host waits for the count only where more than one wave could run" + ht,
                    waited == (slots < layers[0].cold_experts));
        // accumulate: the sum added to out's rows
        prime(y, true, 0, kRows);
        run_paged_pass_gather(layers[0], slice_of(fuse, true, 0, kRows, y));
        expect_bits("pass gather, accumulating: output = resident" + ht, down(y, size_t(kRows) * H), want_acc);
        // slices: rows 0 .. kSlice then kSlice .. kRows, one after the other
        prime(y, true, 0, kRows);
        run_paged_pass_gather(layers[0], slice_of(fuse, true, 0, kSlice, y));
        run_paged_pass_gather(layers[0], slice_of(fuse, true, kSlice, kRows - kSlice, y));
        const Vec got = down(y, size_t(kRows) * H);
        expect_bits("pass gather, in slices: the first's rows = resident" + ht, slice(got, 0, size_t(kSlice) * H),
                    want_s0);
        expect_bits("pass gather, in slices: the second's rows (from r0 " + std::to_string(kSlice) + ") = resident" +
                        ht,
                    slice(got, size_t(kSlice) * H, size_t(kRows - kSlice) * H), want_s1);
        // two layers back to back on the ring, no host sync between them
        prime(y, false, 0, kRows);
        prime(y2, false, 0, kRows);
        run_paged_pass_gather(layers[0], slice_of(fuse, false, 0, kRows, y));
        run_paged_pass_gather(layers[1], slice_of(fuse, false, 0, kRows, y2));
        expect_bits("pass gather, two layers back to back: the first's output = resident" + ht,
                    down(y, size_t(kRows) * H), want);
        expect_bits("pass gather, two layers back to back: the second's output = resident" + ht,
                    down(y2, size_t(kRows) * H), want2);
      }
      // one pair routed off the device, every other to the experts on the device: one wave of each projection
      // launched, however many the ring's waves of the layer's experts off the device would take
      std::vector<int> few(pairs);
      for (size_t p = 0; p < pairs; ++p) few[p] = int(p % size_t(kDevGroups * G));
      few[pairs / 2] = kDevGroups * G;
      CK(cuda_copy(d_eidx, few.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
      const Vec want_few = resident(0, fuse, false, 0, kRows);
      holds = {};
      prime(y, false, 0, kRows);
      run_paged_pass_gather(layers[0], whole);
      expect_bits("pass gather, one pair off the device: output = resident" + rt, down(y, size_t(kRows) * H),
                  want_few);
      expect_true("pass gather, one pair off the device: one wave of each projection launched" + rt + " (" +
                      std::to_string(holds.gemms_seen) + " GEMMs)",
                  holds.gemms_seen == 2);
      // without the count: every wave the layer's experts off the device could fill, the host never waiting
      const int fill = (layers[0].cold_experts + slots - 1) / slots;
      PassGatherSlice blind = whole;
      blind.count_host = nullptr;
      blind.counted = nullptr;
      holds = {};
      prime(y, false, 0, kRows);
      const bool blind_waited = run_paged_pass_gather(layers[0], blind);
      expect_bits("pass gather without the count, one pair off the device: output = resident" + rt,
                  down(y, size_t(kRows) * H), want_few);
      expect_true("pass gather without the count: every wave the experts off the device fill launched, no wait" + rt +
                      " (" + std::to_string(holds.gemms_seen) + " GEMMs)",
                  !blind_waited && holds.gemms_seen == 2 * fill);
      // no pair off the device: no wave where the host read the count, one of each projection where it did not
      std::vector<int> none(pairs);
      for (size_t p = 0; p < pairs; ++p) none[p] = int((p * 5) % size_t(kDevGroups * G));
      CK(cuda_copy(d_eidx, none.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
      const Vec want_none = resident(0, fuse, false, 0, kRows);
      holds = {};
      prime(y, false, 0, kRows);
      const bool none_waited = run_paged_pass_gather(layers[0], whole);
      expect_bits("pass gather, no pair off the device: output = resident" + rt, down(y, size_t(kRows) * H),
                  want_none);
      expect_true("pass gather, no pair off the device: the waves the count leaves launched" + rt + " (" +
                      std::to_string(holds.gemms_seen) + " GEMMs)",
                  none_waited == (slots < layers[0].cold_experts) && holds.gemms_seen == (none_waited ? 0 : 2));
      if (slots < layers[0].cold_experts) {
        // a slice that would wait for its count, on a stream being captured: refused before it queues anything
        cudaStream_t cap = nullptr;
        CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
        PassGatherSlice captured = whole;
        captured.L.st = cap;
        CK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal));
        bool logic = false;
        try {
          (void)run_paged_pass_gather(layers[0], captured);
        } catch (const std::logic_error&) {
          logic = true;
        } catch (const std::exception&) {
        }
        cudaGraph_t g = nullptr;
        (void)cudaStreamEndCapture(cap, &g);
        size_t nodes = 0;
        if (g) {
          CK(cudaGraphGetNodes(g, nullptr, &nodes));
          CK(cudaGraphDestroy(g));
        }
        (void)cudaGetLastError();
        CK(cudaStreamDestroy(cap));
        expect_true("pass gather: a captured slice that would wait for its count refused, nothing queued" + rt +
                        " (" + std::to_string(nodes) + " nodes)",
                    logic && g && nodes == 0);
      }
      CK(cuda_copy(d_eidx, eidx.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
      holds = {};
      CK(cudaFree(r.ring));
    }
  }
  CK(cudaEventDestroy(r.counted));
  CK(cudaFreeHost(r.count_host));
  for (const PagedExperts& p : pg) free_paged(p);
  free_all({d_x, d_base, d_ew, d_eidx, raw, av, y, y2, d_res});
  free_scratch(msc);
  for (ExpertSet* s : {&wu[0], &wu[1], &wd[0], &wd[1]}) {
    free_mat(s->w, false);
    if (s->w.rs) CK(cudaFree(const_cast<float*>(s->w.rs)));
  }
}

// RELU2 experts in bf16 rows (bind's bf16 experts, an F32, BF16 or F16 file's: the tiny model's): float32 inputs in
// rounds, bf16 in a pass (moe_bf16_pass), against float64 at 3e-5; R in rounds; the fused call refused.
void relu2_bf16_experts_case(int H, int I) {
  constexpr int E = 8, top_k = 2, kRows = 40;
  seed("relu2_bf16_experts", H, I);
  const std::string tag = " (bf16 rows, H " + std::to_string(H) + ", I " + std::to_string(I) + ")";
  Vec fu = randv(size_t(E) * I * H, 1.0 / std::sqrt(double(H)));
  Vec fd = randv(size_t(E) * H * I, 1.0 / std::sqrt(double(I)));
  round_bf16(fu);
  round_bf16(fd);
  ExpertMat w_up{}, w_dn{};
  w_up.n_experts = w_dn.n_experts = E;
  w_up.N = I;
  w_dn.N = H;
  w_up.w = up_bf16(fu);
  w_dn.w = up_bf16(fd);
  Vec x = randv(size_t(kRows) * H, 2.0 * kLimit);  // up's values about twice the limit
  for (double& v : x) v = double(float(v));
  std::vector<int> eidx;
  Vec ew;
  route_rows(kRows, E, top_k, &eidx, &ew);
  float* d_x = up(x);
  float* d_ew = up(ew);
  int* d_eidx = up_i(eidx);
  MoeScratch msc = moe_scratch(kRows, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_RELU2, 0.f, kLimit, nullptr};
  const size_t pairs = size_t(kRows) * top_k;
  float* raw = poisoned(pairs * I);
  float* av = poisoned(pairs * I);
  float* y = poisoned(size_t(kRows) * H);
  std::vector<ExpertRun> res(size_t(kRows) + 1);
  for (const int rows : {1, 4, 16, kRows}) {
    const int M = rows * top_k;
    poison(raw, pairs * I);
    poison(av, pairs * I);
    poison(y, size_t(kRows) * H);
    const int g = moe_gate_up(d_x, H, w_up, d_eidx, rows, top_k, I, H, act, false, raw, I, &msc, TL);
    moe_act_rows(raw, I, I, act, d_eidx, av, I, M, 0);
    moe_down(av, I, w_dn, d_eidx, d_ew, rows, top_k, H, I, y, H, false, &msc, TL, [&](MoeDown& p) { p.grouped = g; });
    res[size_t(rows)] = ExpertRun{down(raw, size_t(M) * I), down(av, size_t(M) * I), down(y, size_t(rows) * H)};
  }
  for (const int rows : {16, kRows}) {
    const bool pass = rows > FLYX_MAX_ROWS;
    auto round_in = [&](Vec& v) {
      if (pass)
        for (double& a : v) a = ops::round_bf16(a);
    };
    const ExpertRun& run = res[size_t(rows)];
    const int M = rows * top_k;
    Vec want_u(size_t(M) * I), want_a(size_t(M) * I), want_y(size_t(rows) * H, 0.0), yo(static_cast<size_t>(H));
    for (int p = 0; p < M; ++p) {
      const int e = eidx[size_t(p)], r = p / top_k;
      Vec xr = slice(x, size_t(r) * H, H), ar = slice(run.a, size_t(p) * I, I);
      round_in(xr);
      ops::linear_expert_f64(xr.data(), H, fu.data(), e, I, &want_u[size_t(p) * I]);
      for (int i = 0; i < I; ++i) want_a[size_t(p) * I + i] = ops::relu2(run.u[size_t(p) * I + i], kLimit);
      round_in(ar);
      ops::linear_expert_f64(ar.data(), I, fd.data(), e, H, yo.data());
      for (int c = 0; c < H; ++c) want_y[size_t(r) * H + c] += ew[size_t(p)] * yo[size_t(c)];
    }
    const std::string rt = tag + " rows " + std::to_string(rows);
    expect("RELU2 experts' up" + rt, run.u, want_u, 3e-5);
    expect_each("RELU2 experts' relu2" + rt, run.a, want_a, 1e-6);
    expect("RELU2 experts' output" + rt, run.y, want_y, 3e-5);
    if (rows == kRows) expect_regimes("RELU2 experts' up values" + tag, run.u);
  }
  for (const int rows : {1, 4}) {
    const size_t m = size_t(rows) * top_k;
    const std::string rt = tag + ": rows " + std::to_string(rows) + " = among 16";
    expect_bits("RELU2 experts' up" + rt, res[size_t(rows)].u, slice(res[16].u, 0, m * I));
    expect_bits("RELU2 experts' output" + rt, res[size_t(rows)].y, slice(res[16].y, 0, size_t(rows) * H));
  }
  free_all({d_x, d_ew, d_eidx, raw, av, y, w_up.w, w_dn.w});
  free_scratch(msc);
}

}  // namespace

// RELU2 experts (gateless experts: up alone, I rows an expert) on every GPU path moe_layer takes for them, in
// the launchers it calls (moe_layer runs on a whole Pass): the raw up GEMM (fuse_act false, N = I), relu2 after it
// (moe_act_rows), the down GEMM and its weighted sum; NemoChonk's widths (the latent's 768 and the hidden's 3,072) on
// MXFP4 up and down, Q2_K up with MXFP4 down, and Q8_0, all in 8 bits.  Against float64 (up and output 5e-5 on the
// 8-bit rows the GEMMs take, relu2 1e-6 of each value; up's values about the limit and past it) in 16 and 40 rows;
// moe_act_rows relu2's bits; R, the first rows of 16 and a row alone the bits they have among 16; swiglu_moe_q8 the
// bits of moe_act_rows then moe_stage_q8 (with and without minima, rows apart off 16 bytes), and in rounds where
// moe_round_q8_down takes the down experts the down GEMM on those rows (q8_ready, its float32 input NaN: unread) the
// bits of moe_act_rows' path; the fused 8-bit outputs of the limit (q8out_limit_case), and moe_gate_up's
// refusal of an activation fused in the GEMM, in groups or not.  Every path the bits of the resident experts':
// mapped (the whole matrices in mapped host memory) in 4, 16 and 40 rows; paged groups (of 4, two in device memory and
// two read in place from mapped host memory, through ExpertGroupTable): the grouped dp4a GEMMs' rounds of 1, 4 and 16
// rows (and swiglu_moe_q8 into the grouped down GEMM's rows), a pass of 40 on the group tables where
// moe_grouped_blocks_takes (MXFP4 too), else a bank a group and moe_sum_slots; the pass gathered (paged_pass_gather.h:
// the cold experts it routes to copied in waves of all of them, of 3 and of 1, the device's experts read through the
// tables, its plan checked; refused for a ring of no copy, a round's rows and no cold expert); gathered rounds (a
// decode round that copies its cold experts: gather_plan, gather_copy_grouped's copies in one buffer, gate|up's then
// down's, the grouped GEMMs in place over every expert and a bank on the copies, moe_sum_slots) of 1, 4 and 8 rows,
// every cold expert of the round copied, then one alone (the others read in place from host memory).  A pass of 40 with
// MXFP4 blocks on the 8-bit pass kernel (MoeScratch::mxfp4_passes) too: against float64 and the prompt MMQ kernel's
// bits, resident, on the group tables and gathered, its down GEMM's input from moe_act_rows, from swiglu_moe_q8 and, up
// MXFP4 too, staged by the up GEMM (act8).  MXFP4 up and down with MXFP8 inputs (MoeScratch::mxfp8_passes) likewise,
// and at every task size (relu2_mxfp8_pass_case).  Then bf16 rows (bind's bf16 experts).
void test_relu2_experts() {
  std::printf("relu2_experts\n");
  resident_first_case();
  mxfp4_q8out_widths();
  struct Types {
    int up, down;
  };
  for (const int H : {768, 3072})
    for (const Types t : {Types{FLYX_DT_GGML_MXFP4, FLYX_DT_GGML_MXFP4}, Types{FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_MXFP4},
                          Types{FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0}})
      relu2_experts_case(t.up, t.down, H, H == 768 ? 1024 : 256);
  if (moe_mxfp4_mxfp8_supported()) {
    // Plain square, a divisor with no exact reciprocal, and exact power-of-two scaling.
    for (const float limit : {0.f, 10.f, kLimit}) relu2_mxfp8_pass_case(4, 2, 64, 128, 24, 16, limit);
    relu2_mxfp8_pass_case(4, 2, 768, 256, 96, 64, kLimit);
    relu2_mxfp8_pass_case(4, 2, 768, 4096, 200, 128, kLimit);
    relu2_mxfp8_pass_case(4, 2, 3072, 256, 200, 128, kLimit);
  } else {
    std::printf("  skip MXFP8 inputs on RELU2 experts: this build or GPU has no such pass kernel\n");
  }
  relu2_bf16_experts_case(768, 512);
}

void test_pass_gather() {
  std::printf("pass_gather\n");
  pass_gather_case(FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0, true, 256, 128);
  pass_gather_case(FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q6_K, false, 512, 256);
  pass_gather_case(FLYX_DT_GGML_MXFP4, FLYX_DT_GGML_MXFP4, true, 256, 256);
}

namespace {

// A latent MoE layer of one shape (moe_layer's latent path, NemoChonk's): its widths, routing and MLP.
struct LatentCase {
  int H, E, K, Lt, F, I;  // hidden; experts and top_k; the latent; an expert's inter; the MLP's inter
  bool on_logits;          // the router's bias on its logits (Flash's), else on its gated scores
  bool from_side;          // the router and latent_down read side rows (routed_from_side), else the block's normed rows
  bool bodies;             // the MoE and its MLP bodies (an HC layer's: x = mlp(x) + routed), else x += mlp + routed
};

// Where a run's routed experts are read: one matrix in device memory (MoeRun::resident_experts: an MTP layer's MoE);
// paged groups through their ExpertGroupTable, half of them in device memory and half read in place from mapped host
// memory (a target layer's); a gathered round: the cold experts' copies beside the table.
enum class Experts { resident, paged, gathered };

struct LatentRun {
  bool fused, round;
  Experts ex = Experts::resident;
};

// A fusion=0 run's stages as the device left them, for the float64 reference.
struct LatentStages {
  Vec r_in, logits, w, lin, up, act, lout, normed, mlp, mlp_act, y;
  std::vector<int> idx;
};

void append(Vec& to, const Vec& from) { to.insert(to.end(), from.begin(), from.end()); }

void latent_case(const LatentCase& c) {
  const int H = c.H, E = c.E, K = c.K, Lt = c.Lt, F = c.F, I = c.I;
  constexpr int kRows = 64;
  constexpr float kEps = 1e-5f, kScale = 2.5f;
  seed("moe_latent", H, E, K, Lt, F, I, int(c.on_logits), int(c.from_side), int(c.bodies));
  const std::string tag = " (H " + std::to_string(H) + ", E " + std::to_string(E) + " top " + std::to_string(K) +
                          ", latent " + std::to_string(Lt) + ", F " + std::to_string(F) + ", MLP " +
                          std::to_string(I) + (c.on_logits ? ", bias on logits" : "") +
                          (c.from_side ? ", side rows" : "") + (c.bodies ? ", bodies" : "") + ")";
  // latent_down [Lt][H], latent_up [H][Lt] and the MLP's up [I][H] and down [H][I]: Q8_0 in 8 bits (ggml-org's files)
  const BlockType& q8_0 = block_type(FLYX_DT_GGML_Q8_0);
  struct Mat {
    std::vector<uint8_t> raw;
    Vec f64;
    BlockMat w;
  };
  auto mat = [&](int N, int Kd) {
    Mat m;
    m.raw = random_blocks(q8_0, size_t(N) * Kd / 32);
    m.f64 = ggml_values(q8_0.dtype, m.raw, size_t(N) * Kd);
    m.w = up_blocks(q8_0.dtype, m.raw, N);
    m.w.q8 = true;
    return m;
  };
  const Mat ldown = mat(Lt, H), lup = mat(H, Lt), mup = mat(I, H), mdown = mat(H, I);
  // the experts: MXFP4 up [E][F][Lt] and down [E][Lt][F], an expert's values decoded where the reference reads it
  const int mx = FLYX_DT_GGML_MXFP4;
  const ExpertSet wu = expert_set(mx, E, F, Lt, false), wd = expert_set(mx, E, Lt, F, false);
  const MoeAct act{FLYX_MOE_RELU2, 0.f, kLimit, nullptr};
  // the scales: the experts' up values and the MLP's about twice the limit, the router's logits about 1.5
  const double z_rms = 2 * kLimit / (std::sqrt(double(Lt)) * rms_of(wu.expert(0)));
  const double in_rms = pow2_near(z_rms / (std::sqrt(double(H)) * rms_of(ldown.f64)));
  auto floats = [](Vec v) {
    for (double& a : v) a = double(float(a));
    return v;
  };
  const Vec x = floats(randv(size_t(kRows) * H, 1.0));
  const Vec side = floats(randv(size_t(kRows) * H, in_rms));
  const Vec wn = floats(randv(size_t(H), in_rms));  // the MoE's norm: its rows the side rows' scale
  const Vec wm = floats(randv(size_t(H), pow2_near(2 * kLimit / (std::sqrt(double(H)) * rms_of(mup.f64)))));
  const Vec wl = floats(randv(size_t(Lt), 1.0));
  const Vec router = floats(randv(size_t(E) * H, pow2_near(1.5 / (std::sqrt(double(H)) * in_rms))));
  const Vec bias = floats(randv(size_t(E), c.on_logits ? 1.0 : 0.1));
  const std::vector<float> router32 = as_f32(router);
  float* d_x = up(x);
  float* d_side = up(side);
  float* d_wn = up(wn);
  float* d_wm = up(wm);
  float* d_wl = up(wl);
  float* d_bias = up(bias);
  float* d_router = up_f(router32);
  const RoundWeight rw{d_router};
  MoeScratch msc = moe_scratch(kRows, K, E, Lt, F);
  const size_t pairs = size_t(kRows) * K;
  float* xo = poisoned(size_t(kRows) * H);
  float* h = poisoned(size_t(kRows) * H);
  float* post = poisoned(size_t(kRows) * H);  // post_raw: the MLP's output beside the experts
  float* mh = poisoned(size_t(kRows) * H);
  float* proj = poisoned(size_t(kRows) * I);
  float* mact = poisoned(size_t(kRows) * I);
  float* logits = poisoned(size_t(kRows) * E);
  float* w = poisoned(pairs);
  int* idx = dev<int>(pairs);
  float* lin = poisoned(size_t(kRows) * Lt);
  float* lout = poisoned(size_t(kRows) * Lt);
  float* raw = poisoned(pairs * F);
  float* av = poisoned(pairs * F);
  float* nan_act = poisoned(pairs * F);  // a down GEMM's float32 input it must not read (q8_ready)
  // paged groups of G experts, half the groups in device memory; a gathered round's resident flags, plan and copies
  const int G = E >= 256 ? 16 : 4, dev_groups = E / G / 2;
  const PagedExperts pg = paged_experts(wu, wd, G, dev_groups);
  const ExpertGroupTable up_gt = pg.up_table(), dn_gt = pg.down_table();
  std::vector<uint8_t> resident(size_t(E), 0);
  std::fill_n(resident.begin(), dev_groups * G, uint8_t(1));
  uint8_t* d_res = dev<uint8_t>(size_t(E));
  CK(cuda_copy(d_res, resident.data(), size_t(E), cudaMemcpyHostToDevice));
  constexpr int kGatherRows = 4;
  int* g_ids = dev<int>(std::max(pairs, size_t(E)));
  int* g_slot = dev<int>(std::max(pairs, size_t(E)));
  uint8_t* gathered = dev<uint8_t>(gather_bytes(pg, kGatherRows * K));
  int copied = 0, in_vram = 0;

  // The routed experts of a run's R rows: latent_in -> latent_out, as moe_layer's path for them runs
  auto experts = [&](int R, const LatentRun& run) {
    const int M = R * K;
    if (run.ex == Experts::gathered) {  // MoeRun::gathered_round: every cold expert of the round copied
      gather_plan(idx, M, d_res, E, M, g_ids, g_slot, 0);
      GroupedGatherPlanes planes;
      const ExpertMat up_copies = gather_copies(wu.w, pg, false, M, gathered, &planes);
      gather_copy_grouped(planes, idx, g_slot, M, 0);
      MoeStaged gu_staged = MoeStaged::none, dn_staged = MoeStaged::none;
      moe_gate_up(lin, Lt, with_table(wu.w, up_gt), g_ids, R, K, F, Lt, act, false, raw, F, &msc, TL,
                  [&](MoeGateUp& p) { p.staged = &gu_staged; p.bank = {0, E}; });
      moe_gate_up(lin, Lt, up_copies, g_ids, R, K, F, Lt, act, false, raw, F, &msc, TL,
                  [&](MoeGateUp& p) { p.q8_ready = true; p.staged = &gu_staged; p.bank = {E, M}; });
      const ExpertMat dn_copies = gather_copies(wd.w, pg, true, M, gathered, &planes);
      gather_copy_grouped(planes, idx, g_slot, M, 0);
      moe_act_rows(raw, F, F, act, g_ids, av, F, M, 0);
      moe_down(av, F, with_table(wd.w, dn_gt), g_ids, w, R, K, Lt, F, lout, Lt, false, &msc, TL,
               [&](MoeDown& p) { p.staged = &dn_staged; p.bank = {0, E}; p.defer_reduce = true; });
      moe_down(av, F, dn_copies, g_ids, w, R, K, Lt, F, lout, Lt, false, &msc, TL,
               [&](MoeDown& p) { p.q8_ready = true; p.staged = &dn_staged; p.bank = {E, M}; p.defer_reduce = true; });
      moe_sum_slots(msc.down_buf, w, R, K, Lt, lout, false, 0);
      for (const int id : down_i(g_ids, size_t(M))) {
        if (id >= E) ++copied;
        else if (resident[size_t(id)]) ++in_vram;
      }
      return;
    }
    const bool q8_down = run.fused && run.round && moe_round_q8_down(wd.w, R, K, F, &msc, TL);
    int g = 0;
    if (run.ex == Experts::resident) g = moe_gate_up(lin, Lt, wu.w, idx, R, K, F, Lt, act, false, raw, F, &msc, TL);
    else if (run.round)  // the grouped dp4a GEMMs on the tables (GroupedMoe::dp4a)
      g = moe_gate_up(lin, Lt, with_table(wu.w, up_gt), idx, R, K, F, Lt, act, false, raw, F, &msc, TL);
    else  // GroupedMoe::blocks: the group tables (moe_grouped_blocks_takes (MXFP4 too))
      g = moe_gate_up(lin, Lt, with_table(wu.w, up_gt), idx, R, K, F, Lt, act, false, raw, F, &msc, TL);
    if (q8_down) swiglu_moe_q8(raw, F, F, M, msc, moe_q8_mins(wd.w), 0, FLYX_MOE_RELU2, kLimit);
    else moe_act_rows(raw, F, F, act, idx, av, F, M, 0);
    const float* a = q8_down ? nan_act : av;
    if (run.ex == Experts::resident)
      moe_down(a, F, wd.w, idx, w, R, K, Lt, F, lout, Lt, false, &msc, TL,
               [&](MoeDown& p) { p.q8_ready = q8_down; p.grouped = g; });
    else if (run.round)
      moe_down(a, F, with_table(wd.w, dn_gt), idx, w, R, K, Lt, F, lout, Lt, false, &msc, TL,
               [&](MoeDown& p) { p.q8_ready = q8_down; p.grouped = g; });
    else
      moe_down(a, F, with_table(wd.w, dn_gt), idx, w, R, K, Lt, F, lout, Lt, false, &msc, TL,
               [&](MoeDown& p) { p.grouped = g; });
  };
  // The MLP beside the experts (regions/mlp.cpp mlp): a body (x = mlp(x)) or normed
  MlpBlock mlp_block;
  mlp_block.hidden = H;
  mlp_block.inter = I;
  mlp_block.body_only = c.bodies;
  if (!c.bodies) mlp_block.norm = Norm{d_wm, 0.f, kEps};
  mlp_block.w_gu.blk = {mup.w};
  mlp_block.w_down.blk = {mdown.w};
  mlp_block.act = FLYX_MOE_RELU2;
  mlp_block.act_limit = kLimit;
  // moe_layer's latent path on rows r0 .. r0 + R of x, in the launchers it calls (moe_layer runs on a whole Pass: a
  // bound model and a sequence's rows) and the MLP's region: x's rows after it, its stages into st where given
  auto layer = [&](int R, int r0, const LatentRun& run, LatentStages* st) {
    const int M = R * K;
    for (float* p : {xo, h, post, mh}) poison(p, size_t(kRows) * H);
    for (float* p : {proj, mact}) poison(p, size_t(kRows) * I);
    for (float* p : {lin, lout}) poison(p, size_t(kRows) * Lt);
    for (float* p : {raw, av}) poison(p, pairs * F);
    poison(logits, size_t(kRows) * E);
    poison(w, pairs);
    CK(cuda_copy(xo, d_x + size_t(r0) * H, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice));
    const bool fused = run.fused;
    // the MLP: normed rows into post_raw first (its branch), or a body's x = mlp(x) after latent_down
    auto mlp = [&](float* branch) {
      region_mlp(xo, mlp_block, R, mh, proj, I, mact, I, TL, fused, branch);
      if (st) {
        st->mlp = down(branch ? branch : xo, size_t(R) * H);
        st->mlp_act = down(mact, size_t(R) * I);
      }
    };
    if (!c.bodies) mlp(post);
    if (!c.bodies && !c.from_side) rmsnorm(xo, H, d_wn, 0.f, kEps, h, H, R, H, 0);
    const float* r_rows = c.from_side ? d_side + size_t(r0) * H : c.bodies ? xo : h;
    if (st) st->r_in = down(r_rows, size_t(R) * H);
    // the router: moe_route_pass where it takes a fused pass with the bias on the scores, else its logits and moe_route
    const bool route_pass = moe_route_pass_takes(r_rows, H, rw, R, E, H, K, TL);
    if (route_pass && fused && !c.on_logits) {
      moe_route_pass(r_rows, H, rw, R, E, H, K, d_bias, true, true, 0.f, kScale, idx, w, logits, TL);
    } else {
      if (route_pass) linear_f32_pass(r_rows, H, rw, E, H, logits, E, R, false, 0);
      else act_f32_linear(r_rows, rw, E, H, logits, R);
      moe_route(logits, d_bias, R, E, K, true, true, 0.f, kScale, idx, w, TL, nullptr, false, nullptr, c.on_logits);
    }
    if (st) {
      st->logits = down(logits, size_t(R) * E);
      st->idx = down_i(idx, size_t(M));
      st->w = down(w, size_t(M));
    }
    gemm_blocks(r_rows, H, ldown.w, H, lin, Lt, R, false, TL);  // latent_down
    if (st) st->lin = down(lin, size_t(R) * Lt);
    if (c.bodies) mlp(nullptr);
    experts(R, run);
    if (st) {
      st->up = down(raw, size_t(M) * F);
      st->act = down(av, size_t(M) * F);
      st->lout = down(lout, size_t(R) * Lt);
    }
    // the tail: latent_norm, latent_up added to x (a body's: x = mlp(x)) or to the MLP's output, then that to x
    float* dst = c.bodies ? xo : post;
    if (fused && Lt % 32 == 0) {
      rmsnorm_split(lout, Lt, d_wl, 0.f, kEps, R, Lt, TL, true);
      gemm_blocks_staged_runs(&lup.w, 1, Lt, dst, H, R, true, TL);
    } else {
      rmsnorm(lout, Lt, d_wl, 0.f, kEps, lin, Lt, R, Lt, 0);
      gemm_blocks(lin, Lt, lup.w, Lt, dst, H, R, true, TL);
    }
    if (st) st->normed = down(lin, size_t(R) * Lt);
    if (!c.bodies) add_rows(xo, H, post, H, H, R, 0);
    const Vec y = down(xo, size_t(R) * H);
    if (st) st->y = y;
    return y;
  };
  auto name = [](const LatentRun& run, int R) {
    return std::string(run.round ? " round " : " pass ") + std::to_string(R) + (run.fused ? "" : " fusion=0");
  };

  // F: fused = fusion=0 (resident), in rounds of 1, 4 and 16 rows and passes of 17 and 64; float64 (fusion=0's
  // stages) in the round of 16 and the pass of 64
  std::vector<Vec> rounds(17), rounds0(17);
  LatentStages st16, st64;
  for (const int R : {1, 4, 16}) {
    rounds0[size_t(R)] = layer(R, 0, {false, true}, R == 16 ? &st16 : nullptr);
    rounds[size_t(R)] = layer(R, 0, {true, true}, nullptr);
    expect_bits("moe_latent fused = fusion=0" + tag + name({true, true}, R), rounds[size_t(R)], rounds0[size_t(R)]);
  }
  Vec pass64;
  for (const int R : {17, kRows}) {
    const Vec y0 = layer(R, 0, {false, false}, R == kRows ? &st64 : nullptr);
    const Vec y = layer(R, 0, {true, false}, nullptr);
    expect_bits("moe_latent fused = fusion=0" + tag + name({true, false}, R), y, y0);
    if (R == kRows) pass64 = y;
  }
  auto reference = [&](const LatentStages& s, const std::vector<int>& sample, const std::string& rt) {
    const flyx_tensor_view rv = view_f32(router32, E, H);
    Vec got_h, want_h, got_lg, want_lg, got_w, want_w, got_z, want_z, got_u, want_u, got_a, want_a, got_o, want_o;
    Vec got_n, want_n, got_m, want_m, got_y, want_y;
    bool same_experts = true;
    for (const int r : sample) {
      const Vec ri = slice(s.r_in, size_t(r) * H, H);
      if (!c.bodies && !c.from_side) {  // the MoE's normed rows
        const Vec xr = slice(x, size_t(r) * H, H);
        Vec hr(static_cast<size_t>(H));
        ops::rmsnorm(xr.data(), wn.data(), H, double(kEps), 0.0, hr.data());
        append(want_h, hr), append(got_h, ri);
      }
      Vec lg(static_cast<size_t>(E));  // the router's logits, then the routing on the device's
      ops::linear(ri.data(), 1, H, &rv, E, lg.data());
      append(want_lg, lg), append(got_lg, slice(s.logits, size_t(r) * E, E));
      std::vector<int> ei(static_cast<size_t>(K));
      Vec ew(static_cast<size_t>(K));
      ops::moe_route(&s.logits[size_t(r) * E], bias.data(), E, K, true, true, 0.0, double(kScale), ei.data(),
                     ew.data(), nullptr, c.on_logits);
      same_experts = same_experts && std::equal(ei.begin(), ei.end(), s.idx.begin() + ptrdiff_t(r) * K);
      append(want_w, ew), append(got_w, slice(s.w, size_t(r) * K, K));
      Vec rq = ri, z(static_cast<size_t>(Lt));  // latent_down on its 8-bit rows
      round_q8_row(rq.data(), H);
      ops::linear_expert_f64(rq.data(), H, ldown.f64.data(), 0, Lt, z.data());
      append(want_z, z), append(got_z, slice(s.lin, size_t(r) * Lt, Lt));
      Vec zq = slice(s.lin, size_t(r) * Lt, Lt), sum(static_cast<size_t>(Lt), 0.0), u(static_cast<size_t>(F)),
          o(static_cast<size_t>(Lt));
      round_q8_row(zq.data(), Lt);
      for (int k = 0; k < K; ++k) {  // the experts, each GEMM on the 8-bit rows it takes of the device's input
        const size_t p = size_t(r) * K + size_t(k);
        const int e = s.idx[p];
        ops::linear_expert_f64(zq.data(), Lt, wu.expert(e).data(), 0, F, u.data());
        append(want_u, u), append(got_u, slice(s.up, p * F, F));
        for (int i = 0; i < F; ++i) want_a.push_back(ops::relu2(s.up[p * F + size_t(i)], kLimit));
        append(got_a, slice(s.act, p * F, F));
        Vec aq = slice(s.act, p * F, F);
        round_q8_row(aq.data(), F);
        ops::linear_expert_f64(aq.data(), F, wd.expert(e).data(), 0, Lt, o.data());
        for (int j = 0; j < Lt; ++j) sum[size_t(j)] += s.w[p] * o[size_t(j)];
      }
      append(want_o, sum), append(got_o, slice(s.lout, size_t(r) * Lt, Lt));
      const Vec lo = slice(s.lout, size_t(r) * Lt, Lt);  // latent_norm, latent_up on its 8-bit rows
      Vec nr(static_cast<size_t>(Lt)), routed(static_cast<size_t>(H)), m(static_cast<size_t>(H));
      ops::rmsnorm(lo.data(), wl.data(), Lt, double(kEps), 0.0, nr.data());
      append(want_n, nr), append(got_n, slice(s.normed, size_t(r) * Lt, Lt));
      Vec nq = slice(s.normed, size_t(r) * Lt, Lt);
      round_q8_row(nq.data(), Lt);
      ops::linear_expert_f64(nq.data(), Lt, lup.f64.data(), 0, H, routed.data());
      Vec mq = slice(s.mlp_act, size_t(r) * I, I);  // the MLP's down on its relu2 rows in 8 bits
      round_q8_row(mq.data(), I);
      ops::linear_expert_f64(mq.data(), I, mdown.f64.data(), 0, H, m.data());
      append(want_m, m), append(got_m, slice(s.mlp, size_t(r) * H, H));
      for (int j = 0; j < H; ++j) {  // x + (mlp + routed), a body's mlp + routed
        const size_t at = size_t(r) * H + size_t(j);
        want_y.push_back((c.bodies ? 0.0 : x[at]) + (s.mlp[at] + routed[size_t(j)]));
      }
      append(got_y, slice(s.y, size_t(r) * H, H));
    }
    if (!want_h.empty()) expect("moe_latent norm" + rt, got_h, want_h, 1e-5);
    expect("moe_latent router logits" + rt, got_lg, want_lg, 2e-5);
    expect_true("moe_latent routing's experts" + rt, same_experts);
    expect("moe_latent routing's weights" + rt, got_w, want_w, 1e-5);
    expect("moe_latent latent_down" + rt, got_z, want_z, 5e-5);
    expect("moe_latent experts' up" + rt, got_u, want_u, 5e-5);
    expect_each("moe_latent experts' relu2" + rt, got_a, want_a, 1e-6);
    expect("moe_latent experts' sum" + rt, got_o, want_o, 5e-5);
    expect("moe_latent latent_norm" + rt, got_n, want_n, 1e-5);
    expect("moe_latent MLP" + rt, got_m, want_m, 5e-5);
    expect("moe_latent output" + rt, got_y, want_y, 5e-5);
    expect_regimes("moe_latent experts' up values" + rt, got_u);
  };
  const bool wide = H > 1024;  // the real widths: a sample of the rows
  std::vector<int> all16(16), all64(kRows);
  std::iota(all16.begin(), all16.end(), 0);
  std::iota(all64.begin(), all64.end(), 0);
  reference(st16, wide ? std::vector<int>{0, 5, 10, 15} : all16, tag + " round 16");
  reference(st64, wide ? std::vector<int>{0, 17, 40, 63} : all64, tag + " pass 64");

  // R: a row alone the bits it has among 16, fused and fusion=0
  for (const bool fused : {true, false})
    for (const int r : {0, 9, 15}) {
      const Vec y = layer(1, r, {fused, true}, nullptr);
      expect_bits("moe_latent row " + std::to_string(r) + " alone = among 16" + tag + (fused ? "" : " fusion=0"), y,
                  slice(fused ? rounds[16] : rounds0[16], size_t(r) * H, H));
    }
  // x + (mlp + routed) in float32, rounded once (add_rows): the fused round of 16's x from its MLP's sum
  if (!c.bodies) {
    layer(16, 0, {true, true}, nullptr);
    const Vec sum = down(post, size_t(16) * H);
    Vec want(sum.size());
    for (size_t i = 0; i < want.size(); ++i) {
      const float s = float(x[i]) + float(sum[i]);
      want[i] = double(s);
    }
    expect_bits("moe_latent add_rows: x + (mlp + routed) in float32" + tag, rounds[16], want);
  }

  // The tables (no per-expert addresses baked on the host): the grouped dp4a GEMMs take every round, the group tables
  // every pass (moe_grouped_blocks_takes (MXFP4 too)), the bits of the resident experts'
  bool tables = moe_grouped_blocks_takes(wu.w, kRows, K, &msc, true) &&
                moe_grouped_blocks_takes(wd.w, kRows, K, &msc, true);
  for (const int R : {1, 4, 16})
    tables = tables && moe_grouped_dp4a_takes(wu.w, R, K, Lt, &msc, TL) &&
             moe_grouped_dp4a_takes(wd.w, R, K, F, &msc, TL);
  expect_true("moe_latent paged experts read their tables in every round and pass" + tag, tables);
  for (const bool fused : {true, false}) {
    for (const int R : {1, 4, 16})
      expect_bits("moe_latent paged = resident" + tag + name({fused, true}, R),
                  layer(R, 0, {fused, true, Experts::paged}, nullptr), fused ? rounds[size_t(R)] : rounds0[size_t(R)]);
    const Vec y = layer(kRows, 0, {fused, false, Experts::paged}, nullptr);
    if (fused) expect_bits("moe_latent paged = resident" + tag + name({fused, false}, kRows), y, pass64);
    else expect_bits("moe_latent paged = resident" + tag + name({fused, false}, kRows), y, st64.y);
  }
  // Experts::gathered: rounds of rows whose experts are some in device memory and some not, the resident experts' bits
  for (const bool fused : {true, false})
    for (const int R : {1, kGatherRows}) {
      const int r0 = mixed_rows(st64.idx, K, R, kRows, dev_groups * G);
      const Vec want = layer(R, r0, {fused, true}, nullptr);
      expect_bits("moe_latent gathered = resident" + tag + name({fused, true}, R) + " from row " + std::to_string(r0),
                  layer(R, r0, {fused, true, Experts::gathered}, nullptr), want);
    }
  expect_true("moe_latent gathered" + tag + ": " + std::to_string(copied) + " pairs on copies, " +
                  std::to_string(in_vram) + " in device memory",
              copied > 0 && in_vram > 0);

  free_paged(pg);
  free_all({d_x, d_side, d_wn, d_wm, d_wl, d_bias, d_router, xo, h, post, mh, proj, mact, logits, w, idx, lin, lout,
            raw, av, nan_act, d_res, g_ids, g_slot, gathered});
  for (const Mat* m : {&ldown, &lup, &mup, &mdown}) free_all({m->w.data, m->w.scales});
  free_scratch(msc);
  free_mat(wu.w, false);
  free_mat(wd.w, false);
}

}  // namespace

// A latent MoE layer (latent experts, NemoChonk's: moe_layer's latent path) in the launchers moe_layer calls
// (it runs on a whole Pass) and the MLP's region (mlp): the router (FLYX_ACT_F32, sigmoid gating, the bias on the
// scores or the logits) and latent_down on side rows (routed_from_side) or the block's normed rows; RELU2 experts
// latent wide (MXFP4 up and down, in 8 bits) into their sum; latent_norm and latent_up added to x beside a squared-ReLU
// MLP (Q8_0): both bodies (an HC layer's, x = mlp(x) + routed, the MLP after latent_down) or not (the MLP first into
// post_raw, latent_up onto it, add_rows: x + (mlp + routed)).  NemoChonk's routing (E 512, top 10, latent 768 over
// 3,072; the experts' F cut to 256 and the MLP's to 1,024) and the tiny fixture's (E 16 top 4 latent 64, E 24 top 6
// latent 96, over 256), each both ways.  F: fused (moe_route_pass, rmsnorm_split and the staged GEMMs, swiglu_moe_q8
// RELU2 into a round's down GEMM) = fusion=0, rounds of 1, 4 and 16 rows and passes of 17 and 64.  Against float64
// (fusion=0's stages, each on the device's input to it rounded as its GEMM takes it): the norm 1e-5, the logits 2e-5,
// the routing on the device's logits (the same experts, weights 1e-5), latent_down, up, the experts' sum, the MLP and
// the output 5e-5, relu2 1e-6 of each value, latent_norm 1e-5; up's values about the limit and past it.  R: a row alone
// the bits it has among 16. add_rows' sum x + (mlp + routed) rounded once.  The tables (no per-expert addresses baked
// on the host): the grouped dp4a GEMMs take every round and moe_grouped_blocks_takes (MXFP4 too) every pass; paged
// groups (Experts::paged: half in device memory, half read in place from mapped host memory) through them, rounds of 1,
// 4 and 16 and the pass of 64, and gathered rounds (Experts::gathered) of 1 and 4 rows, the resident experts' bits.
void test_moe_latent() {
  std::printf("moe_latent\n");
  // NemoChonk's: Flash's bias on the logits beside HC bodies on side rows, and the other way about
  latent_case({3072, 512, 10, 768, 256, 1024, true, true, true});
  latent_case({3072, 512, 10, 768, 256, 1024, false, false, false});
  // the fixture's: nano (E 16, top 4, latent 64, F 128, MLP 192, bias on the scores) and flash (24, 6, 96, 160, 224,
  // bias on the logits)
  latent_case({256, 16, 4, 64, 128, 192, false, true, true});
  latent_case({256, 16, 4, 64, 128, 192, false, false, false});
  latent_case({256, 24, 6, 96, 160, 224, true, true, true});
  latent_case({256, 24, 6, 96, 160, 224, true, false, false});
}

}  // namespace flyx::optest
