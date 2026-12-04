// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Float weights to Q4_K and IQ4_XS blocks (ops/dtype/quantize.h), read back through the float64 decoder
// (ops/dtype/ggml.h): seeded weight-like rows (normal values, some groups wider, an outlier, a zero group, a block of
// one sign) come back within each type's error, no worse than the plain largest-magnitude rounding, every value
// within a step of its group, a zero block as zeros, and the same bits each time.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ops/dtype/ggml.h"
#include "ops/dtype/quantize.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr int kN = ops::kQuantBlockValues;

std::vector<float> weights(uint32_t seed, int blocks) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, 0.02f);
  std::vector<float> x(size_t(blocks) * kN);
  for (auto& v : x) v = normal(rng);
  for (int b = 0; b < blocks; ++b) {
    float* blk = x.data() + size_t(b) * kN;
    for (int i = 64; i < 96; ++i) blk[i] *= 4.f;  // a wider group
    blk[(b * 37) % kN] = (b % 2 ? -1.f : 1.f) * 0.2f;  // an outlier
    if (b % 3 == 0)
      for (int i = 160; i < 192; ++i) blk[i] = 0.f;  // a zero group
    if (b % 5 == 1)
      for (int i = 0; i < kN; ++i) blk[i] = std::fabs(blk[i]);  // one sign
  }
  return x;
}

double decoded(int dtype, const std::vector<uint8_t>& q, size_t i) { return ops::ggml::value(dtype, q.data(), i); }

// The plain rounding for comparison: IQ4_XS with each group's largest magnitude at the table's end, Q4_K from the
// group's range, neither refit.
double plain_error(int dtype, const float* x) {
  double err = 0;
  for (int g = 0; g < 8; ++g) {
    const float* v = x + 32 * g;
    float lo = 0, hi = 0, amax = 0;
    for (int i = 0; i < 32; ++i) lo = std::min(lo, v[i]), hi = std::max(hi, v[i]), amax = std::max(amax, std::fabs(v[i]));
    for (int i = 0; i < 32; ++i) {
      double r = 0;
      if (dtype == FLYX_DT_GGML_IQ4_XS && amax > 0) {
        const double s = amax / 127.0;
        double best = INFINITY;
        for (int c = 0; c < 16; ++c) best = std::min(best, std::fabs(v[i] - s * ops::ggml::kvalues_iq4nl[c]));
        r = best;
      } else if (dtype == FLYX_DT_GGML_Q4_K && hi > lo) {
        const double a = (hi - lo) / 15.0;
        r = std::fabs(v[i] - (std::clamp(std::nearbyint((v[i] - lo) / a), 0.0, 15.0) * a + lo));
      }
      err += r * r;
    }
  }
  return err;
}

void type(int dtype, const char* name, double rel_bound) {
  const int blocks = 96;
  const std::vector<float> x = weights(0x51ab + uint32_t(dtype), blocks);
  const size_t bytes = size_t(flyx_block_bytes(dtype));
  std::vector<uint8_t> q(blocks * bytes), again(blocks * bytes);
  for (int b = 0; b < blocks; ++b) ops::quantize_block(dtype, x.data() + size_t(b) * kN, q.data() + b * bytes);
  for (int b = 0; b < blocks; ++b) ops::quantize_block(dtype, x.data() + size_t(b) * kN, again.data() + b * bytes);
  check(q == again, std::string(name) + ": the same bits each time");

  double err = 0, ref = 0, plain = 0;
  int outside = 0, zeros = 0;
  for (int b = 0; b < blocks; ++b) {
    const float* blk = x.data() + size_t(b) * kN;
    plain += plain_error(dtype, blk);
    for (int g = 0; g < 8; ++g) {
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[32 * g + i]));
      for (int i = 0; i < 32; ++i) {
        const size_t at = size_t(b) * kN + size_t(32 * g + i);
        const double d = decoded(dtype, q, at) - x[at];
        err += d * d, ref += double(x[at]) * x[at];
        // within a step: a 4-bit code's step is at most about 2/15 of the group's range (IQ4's widest gap: 24/240)
        if (std::fabs(d) > 0.2 * amax + 1e-6) ++outside;
        if (amax == 0 && decoded(dtype, q, at) != 0) ++zeros;
      }
    }
  }
  const double rel = std::sqrt(err / ref);
  std::printf("%s: relative RMS error %.4f (plain rounding %.4f)\n", name, rel, std::sqrt(plain / ref));
  check(rel < rel_bound, std::string(name) + ": relative RMS error under " + std::to_string(rel_bound));
  check(err <= plain, std::string(name) + ": no worse than the plain rounding");
  check(outside == 0, std::string(name) + ": every value within a step of its group (" + std::to_string(outside) + ")");
  check(zeros == 0, std::string(name) + ": a zero group decodes to zeros (" + std::to_string(zeros) + ")");

  std::vector<float> zero(kN, 0.f);
  std::vector<uint8_t> z(bytes);
  ops::quantize_block(dtype, zero.data(), z.data());
  bool all_zero = true;
  for (int i = 0; i < kN; ++i) all_zero = all_zero && decoded(dtype, z, size_t(i)) == 0;
  check(all_zero, std::string(name) + ": a zero block decodes to zeros");
}

}  // namespace

int main() {
  check(ops::quantize_supported(FLYX_DT_GGML_Q4_K) && ops::quantize_supported(FLYX_DT_GGML_IQ4_XS) &&
            !ops::quantize_supported(FLYX_DT_GGML_Q5_K),
        "Q4_K and IQ4_XS are written, nothing else");
  type(FLYX_DT_GGML_IQ4_XS, "IQ4_XS", 0.10);
  type(FLYX_DT_GGML_Q4_K, "Q4_K", 0.12);
  return flyx::test::finish("quantize_test");
}
