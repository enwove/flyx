// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ops::moe_route's bias_on_logits (flyx_moe_block.router_bias_on_logits, NemoChonk's Flash): the router's bias added
// to the logits for the selection, sel = z + b, in place of the gated scores, sel = p + b; the weights the same
// function of p either way.  A case where the two choose different experts, ties to the lower expert in both, and, on
// random routers of 16 and 512 experts (Nano and Flash have 512, top 10), both against a selection written here; with
// bias_on_logits false (the default) under every gating, normalization, bias and expert scale, that selection and its
// weights bit for bit (written with moe_route's operations in its order).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "ops/moe/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

struct Route {
  std::vector<int32_t> idx;
  std::vector<double> w;
};

// moe_route with sigmoid gating, normalized weights, norm_eps 0 (NemoChonk's) and route_scale `scale`.
Route route(const std::vector<double>& z, const std::vector<double>& b, int top_k, double scale, bool on_logits) {
  Route r{std::vector<int32_t>(size_t(top_k)), std::vector<double>(size_t(top_k))};
  flyx::ops::moe_route(z.data(), b.data(), int(z.size()), top_k, true, true, 0.0, scale, r.idx.data(), r.w.data(),
                       nullptr, on_logits);
  return r;
}

double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// The selection written out: the experts by key, largest first, ties to the lower expert (a stable sort of the ids);
// the weights p / sum(p) * scale over the chosen (+ norm_eps), p summed in rank order, each operation rounded where
// moe_route rounds it, so that the weights can be compared bit for bit.
Route naive(const std::vector<double>& z, const std::vector<double>* b, int top_k, bool gating_sigmoid,
            bool norm_weights, double norm_eps, double scale, bool on_logits) {
  const size_t E = z.size();
  std::vector<double> p(E);
  if (gating_sigmoid) {
    for (size_t e = 0; e < E; ++e) p[e] = sigmoid(z[e]);
  } else {
    const double mx = *std::max_element(z.begin(), z.end());
    double sum = 0.0;
    for (size_t e = 0; e < E; ++e) sum += (p[e] = std::exp(z[e] - mx));
    for (double& v : p) v /= sum;
  }
  std::vector<double> key(E);
  for (size_t e = 0; e < E; ++e) key[e] = (on_logits ? z[e] : p[e]) + (b ? (*b)[e] : 0.0);
  std::vector<int32_t> order(E);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return key[size_t(x)] > key[size_t(y)]; });
  Route r{std::vector<int32_t>(order.begin(), order.begin() + top_k), std::vector<double>(size_t(top_k))};
  double sum = 0.0;
  for (int k = 0; k < top_k; ++k) sum += p[size_t(r.idx[size_t(k)])];
  for (int k = 0; k < top_k; ++k)
    r.w[size_t(k)] = p[size_t(r.idx[size_t(k)])] / (norm_weights ? sum + norm_eps : 1.0) * scale;
  return r;
}

bool weights_near(const std::vector<double>& got, const std::vector<double>& want) {
  for (size_t k = 0; k < got.size(); ++k)
    if (!(std::fabs(got[k] - want[k]) <= 1e-15 * std::fabs(want[k]))) return false;
  return true;
}

std::string ids(const std::vector<int32_t>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return s + "]";
}

}  // namespace

int main() {
  // The two spaces choose differently: p = sigmoid(z) = [0.881 0.5 0.269], so p + b = [0.881 1.0 2.269] ranks
  // 2, 1, 0 and z + b = [2.0 0.5 1.0] ranks 0, 2, 1.
  {
    const std::vector<double> z = {2.0, 0.0, -1.0}, b = {0.0, 0.5, 2.0};
    const std::vector<double> p = {sigmoid(2.0), sigmoid(0.0), sigmoid(-1.0)};
    const Route scores = route(z, b, 2, 2.5, false), logits = route(z, b, 2, 2.5, true);
    check(scores.idx == std::vector<int32_t>{2, 1}, "bias on the scores chooses experts 2, 1: " + ids(scores.idx));
    check(logits.idx == std::vector<int32_t>{0, 2}, "bias on the logits chooses experts 0, 2: " + ids(logits.idx));
    check(weights_near(scores.w, {p[2] / (p[2] + p[1]) * 2.5, p[1] / (p[2] + p[1]) * 2.5}),
          "bias on the scores: weights p / sum(p) * route_scale, the bias in none");
    check(weights_near(logits.w, {p[0] / (p[0] + p[2]) * 2.5, p[2] / (p[0] + p[2]) * 2.5}),
          "bias on the logits: weights p / sum(p) * route_scale, the same function of p");
    check(route(z, b, 1, 1.0, false).idx[0] == 2 && route(z, b, 1, 1.0, true).idx[0] == 0,
          "top 1: expert 2 on the scores, expert 0 on the logits");
  }
  // Ties go to the lower expert in both spaces: z + b = [1 1 1] ties all three (logits: 0, 1), while p + b =
  // [1.122 0.731 1.5] (scores: 2, 0); equal logits and biases tie in both (experts 1 and 2: 1 first).
  {
    const std::vector<double> z = {0.5, 1.0, 0.0}, b = {0.5, 0.0, 1.0};
    check(route(z, b, 2, 1.0, true).idx == std::vector<int32_t>{0, 1}, "a three-way tie on the logits: 0, then 1");
    check(route(z, b, 2, 1.0, false).idx == std::vector<int32_t>{2, 0}, "the same router on the scores: 2, then 0");
    const std::vector<double> z2 = {-1.0, 3.0, 3.0, 0.5}, b2 = {0.0, 0.25, 0.25, 0.0};
    for (bool on_logits : {false, true}) {
      const std::string space = on_logits ? "on the logits" : "on the scores";
      check(route(z2, b2, 1, 1.0, on_logits).idx[0] == 1, "a tie of experts 1 and 2 " + space + ": 1 first");
      check(route(z2, b2, 2, 1.0, on_logits).idx == std::vector<int32_t>{1, 2}, "the tie " + space + ": 1, then 2");
    }
  }
  // Random routers: Nano's and Flash's 512 experts top 10, and 16 top 4; logits and biases of either scale ruling.
  std::mt19937_64 rng(135);
  int differ = 0;
  for (int t = 0; t < 200; ++t) {
    const int E = t % 2 ? 512 : 16, K = E == 512 ? 10 : 4;
    std::normal_distribution<double> zd(0.0, t % 4 < 2 ? 3.0 : 0.3), bd(0.0, t % 3 ? 0.5 : 0.05);
    std::vector<double> z(static_cast<size_t>(E)), b(static_cast<size_t>(E));
    for (double& v : z) v = zd(rng);
    for (double& v : b) v = bd(rng);
    const double scale = t % 5 ? 2.5 : 1.0;
    const std::string what = "random router " + std::to_string(t) + " (" + std::to_string(E) + " experts)";
    const Route scores = route(z, b, K, scale, false), logits = route(z, b, K, scale, true);
    const Route want_scores = naive(z, &b, K, true, true, 0.0, scale, false);
    const Route want_logits = naive(z, &b, K, true, true, 0.0, scale, true);
    check(scores.idx == want_scores.idx && weights_near(scores.w, want_scores.w), what + ": the bias on the scores");
    check(logits.idx == want_logits.idx && weights_near(logits.w, want_logits.w), what + ": the bias on the logits");
    differ += scores.idx != logits.idx;
    // bias_on_logits false: every gating, normalization and scale, the bias or none, the experts' scales; the call
    // without the argument (the default) the same bits
    for (int variant = 0; variant < 4; ++variant) {
      const bool sigmoid_gating = variant & 1, norm_weights = variant & 2;
      const double norm_eps = norm_weights && t % 2 ? 1e-6 : 0.0;
      const std::vector<double>* bias = t % 7 ? &b : nullptr;
      std::vector<double> expert_scale(static_cast<size_t>(E));
      for (double& v : expert_scale) v = 0.5 + std::fabs(bd(rng));
      const double* es = variant == 3 ? expert_scale.data() : nullptr;
      std::vector<int32_t> i0(static_cast<size_t>(K)), i1(static_cast<size_t>(K));
      std::vector<double> w0(static_cast<size_t>(K)), w1(static_cast<size_t>(K));
      flyx::ops::moe_route(z.data(), bias ? bias->data() : nullptr, E, K, sigmoid_gating, norm_weights, norm_eps,
                           scale, i0.data(), w0.data(), es);
      flyx::ops::moe_route(z.data(), bias ? bias->data() : nullptr, E, K, sigmoid_gating, norm_weights, norm_eps,
                           scale, i1.data(), w1.data(), es, false);
      Route want = naive(z, bias, K, sigmoid_gating, norm_weights, norm_eps, scale, false);
      if (es)
        for (int k = 0; k < K; ++k) want.w[size_t(k)] *= es[want.idx[size_t(k)]];
      const std::string v = what + ", gating " + (sigmoid_gating ? "sigmoid" : "softmax") +
                            (norm_weights ? ", normalized" : "") + (bias ? ", a bias" : "") +
                            (es ? ", expert scales" : "");
      check(i0 == i1 && w0 == w1, v + ": the default call is bias_on_logits false's, experts and weights");
      check(i0 == want.idx && w0 == want.w,
            v + ": the selection on the scores (p + b, ties to the lower expert) and its weights, bit for bit");
    }
  }
  check(differ > 20, "the two bias spaces choose differently on " + std::to_string(differ) + " of 200 random routers");
  return flyx::test::finish("route_logit_test");
}
