// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <vector>

#include "ops/ple/ref.h"
#include "ops/qsa/ref.h"
#include "ops/rope/ref.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::ops;

int main() {
  constexpr uint64_t m[] = {23703573157769, 20109073645365, 8052911324071};
  constexpr uint64_t mod[] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                              20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
  constexpr uint64_t off[] = {0,         20000003,  40000026,  60000059,  80000106,  100000165, 120000228, 140000297,
                              160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
  flyx_ple_block b{};
  b.ngram = 3;
  b.heads_per_order = 8;
  b.eos = 248044;
  b.multipliers = m;
  b.moduli = mod;
  b.offsets = off;
  auto hash = [&](int token, std::vector<int32_t> ancestors) {
    std::array<int32_t, 16> rows;
    ple_indices(token, ancestors.data(), int(ancestors.size()), b, rows.data());
    return rows;
  };
  using Rows = std::array<int32_t, 16>;
  const Rows start = {4064167,   21428206,  43851727,  63435096,  89826284,  106088217, 121229381, 156147803,
                      175176707, 188463481, 216828809, 228933352, 248448227, 269188956, 283041664, 314347972};
  check(hash(42, {}) == start, "start pads both orders with PLE EOS");
  check(hash(44, {43, 42}) == Rows{15934461, 32323911, 40518776, 71991788, 81825914, 105104047, 130021251, 156577564,
                                   173528038, 186094676, 214089569, 222648464, 248932794, 275217214, 290645427,
                                   307786149},
        "three consumed tokens");
  check(hash(42, {248044, 43}) == start, "previous PLE EOS resets every older ID");
  check(hash(42, {248046, 43}) == Rows{3992284, 21066846, 53345660, 78726454, 92943978, 105148023, 134202424, 141005001,
                                       166755275, 182786099, 206028157, 239370916, 256814368, 275155726, 281469046,
                                       314532156},
        "generation stop is an ordinary hash ID");
  check(hash('f', {'d', 'c'}) == Rows{5527960, 27586526, 58619162, 66068517, 95314331, 111730334, 126354973, 159189119,
                                      179335413, 195869619, 215162970, 230307016, 258581424, 266856363, 289614987,
                                      303408442},
        "path c,d,f excludes sibling e");
  for (int t = 0; t < 10; ++t) {
    double window[9]{}, current = t == 0 ? 1.0 : 0;
    if (t > 0) window[9 - t] = 1.0;
    const double weights[] = {1, 2, 3, 4};
    check(ple_shortconv(window, &current, weights, 0, 1, 4, 3) == (t % 3 ? 0 : silu(4 - t / 3)),
          "nine-step dilated convolution impulse response");
  }
  for (int visible = 8; visible <= 15; ++visible) {
    std::vector<double> scores(visible / 4, 0);
    scores.front() = -1;
    const auto selected = qsa_positions(scores, visible, 4, 8);
    std::vector<int> wanted;
    for (int i = visible < 12 ? 0 : 4; i < visible; ++i) wanted.push_back(i);
    check(selected == wanted, "complete groups and unconditionally visible trailing tokens in KV order");
  }
  check(qsa_positions({1, 1, 1}, 12, 4, 8) == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}), "stable tied groups");
  {
    // Uneven [11, 11, 10] interleaved 3-axis MRoPE with distinct per-axis coordinates (T, H, W).
    constexpr int rot = 64, half = rot / 2, sec[3] = {11, 11, 10}, pos[3] = {17, 53, 91};
    constexpr double theta = 10000000.0;
    int counts[3] = {0, 0, 0};
    for (int i = 0; i < half; ++i) ++counts[mrope_axis(i, sec, true)];
    check(counts[0] == 11 && counts[1] == 11 && counts[2] == 10 && mrope_axis(30, sec, true) == 0 &&
              mrope_axis(31, sec, true) == 1 && mrope_axis(29, sec, true) == 2,
          "uneven [11, 11, 10] interleaved MRoPE axis counts and tail boundary");
    std::vector<double> x(rot), orig(rot);
    for (int i = 0; i < rot; ++i) orig[i] = x[i] = std::sin(0.37 * (i + 1));
    rope_3d(x.data(), pos[0], pos[1], pos[2], theta, rot, sec, true);
    bool exact = true;
    for (int i = 0; i < half; ++i) {
      const int axis = (i % 3 == 1 && i < 33) ? 1 : ((i % 3 == 2 && i < 30) ? 2 : 0);
      const double a = pos[axis] / std::pow(theta, (2.0 * i) / rot);
      const double c = std::cos(a), s = std::sin(a);
      exact = exact && std::abs(x[i] - (orig[i] * c - orig[i + half] * s)) < 1e-14 &&
              std::abs(x[i + half] - (orig[i + half] * c + orig[i] * s)) < 1e-14;
    }
    check(exact, "uneven [11, 11, 10] 3-axis MRoPE rotates each pair by its distinct axis coordinate");

    // YaRN rotary scaling: extrapolation, ramp blend, interpolation, mscale, and non-rotary invariance.
    const flyx_rope_yarn yarn = rope_yarn_params(4.0, 2048, 32.0, 1.0, 0.0, 1.0, 1);
    const double want_mscale = 0.1 * std::log(4.0) + 1.0;
    check(std::abs(rope_yarn_mscale(yarn) - want_mscale) < 1e-15, "YaRN default mscale matches 0.1 * ln(factor) + 1");
    const flyx_rope_yarn yarn_custom = rope_yarn_params(4.0, 2048, 32.0, 1.0, 1.25, 1.0, 1);
    check(std::abs(rope_yarn_mscale(yarn_custom) - 1.25) < 1e-15, "YaRN explicit attn_factor overrides default mscale");
    const double inv0 = rope_inv_freq(0, 10000.0, rot, yarn);
    const double inv_last = rope_inv_freq(half - 1, 10000.0, rot, yarn);
    const double base0 = 1.0;
    const double base_last = 1.0 / std::pow(10000.0, double(2 * (half - 1)) / rot);
    check(std::abs(inv0 - base0) < 1e-14, "YaRN preserves high-frequency pair 0 (extrapolation)");
    check(std::abs(inv_last - base_last / 4.0) < 1e-14, "YaRN scales low-frequency last pair by 1 / factor");
    const flyx_rope_yarn yarn_linear = rope_yarn_params(4.0, 2048, 32.0, 1.0, 0.0, 0.0, 1);
    check(std::abs(rope_inv_freq(0, 10000.0, rot, yarn_linear) - 0.25) < 1e-14,
          "YaRN ext_factor=0 reduces frequency scaling to pure linear interpolation");

    // Apply YaRN 3D MRoPE to a 96-dim head (rot=64, 32 non-rotary dims): rotary dims scale by mscale, tail untouched.
    constexpr int hd = 96;
    std::vector<double> yh(hd), yorig(hd);
    for (int i = 0; i < hd; ++i) yorig[i] = yh[i] = std::cos(0.29 * (i + 1));
    rope_3d(yh.data(), pos[0], pos[1], pos[2], 10000.0, rot, sec, true, yarn);
    bool yarn_ok = true;
    for (int i = 0; i < half; ++i) {
      const int axis = (i % 3 == 1 && i < 33) ? 1 : ((i % 3 == 2 && i < 30) ? 2 : 0);
      const double a = pos[axis] * rope_inv_freq(i, 10000.0, rot, yarn);
      const double c = std::cos(a) * want_mscale, s = std::sin(a) * want_mscale;
      yarn_ok = yarn_ok && std::abs(yh[i] - (yorig[i] * c - yorig[i + half] * s)) < 1e-14 &&
                std::abs(yh[i + half] - (yorig[i + half] * c + yorig[i] * s)) < 1e-14;
    }
    for (int i = rot; i < hd; ++i) yarn_ok = yarn_ok && yh[i] == yorig[i];
    check(yarn_ok, "YaRN 3D MRoPE scales rotary dims by mscale and leaves non-rotary dims unchanged");
  }
  return flyx::test::finish("qwen4exp");
}
