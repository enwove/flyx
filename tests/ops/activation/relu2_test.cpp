// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ops::relu2 (flyx_moe_act FLYX_MOE_RELU2): of limit 0 the plain square relu(v)^2 (Nemotron-H's), and NemoChonk's
// clamped smoothly (its limit act_limit 16), (limit tanh(max(v, 0) / limit))^2, against values worked out to 25
// digits (mpmath at 40), its zeros, its square for small inputs, its ceiling limit^2 for large ones, NaN kept, and
// that it never falls on a grid.

#include <cmath>
#include <limits>
#include <string>

#include "ops/activation/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * std::fabs(want); }

std::string at(double v, double limit) {
  return "relu2(" + std::to_string(v) + ", " + std::to_string(limit) + ")";
}

}  // namespace

int main() {
  using flyx::ops::relu2;
  constexpr double kLimit = 16.0;  // NemoChonk's (the reference's ACT_CLAMP)

  // nothing below zero: exact zeros
  for (double v : {-1.0, -1e4, -0.0, 0.0})
    check(relu2(v, kLimit) == 0.0 && !std::signbit(relu2(v, kLimit)), at(v, kLimit) + " is +0");
  // (limit tanh(v / limit))^2 at 25 digits, within libm's tanh error and one rounding: glibc documents tanh within
  // 2 ulp (4.4e-16 relative at most), which the square doubles, and the square rounds once more (1.1e-16); the limits
  // here are powers of two, so the scalings by them are exact: 1e-15
  constexpr double kTanhSquared = 1e-15;
  check(near(relu2(1.0, kLimit), 0.9974015860557066512225425, kTanhSquared), at(1.0, kLimit));
  check(near(relu2(16.0, kLimit), 148.4865685468093262350088, kTanhSquared), at(16.0, kLimit) + " = (16 tanh 1)^2");
  check(near(relu2(3.0, 2.0), 3.27717344430540587761024, kTanhSquared), at(3.0, 2.0) + ": another limit");
  // the square for small inputs (tanh(x) = x - x^3/3 + ...: relative gap 2 v^2 / (3 limit^2)), within the same
  // error: at 1e-8 the gap is below one rounding, and a compiler that contracts to FMA takes v * v unrounded
  for (double v : {1e-8, 1e-4, 0.01})
    check(near(relu2(v, kLimit), v * v, v * v / (kLimit * kLimit) + kTanhSquared),
          at(v, kLimit) + " is about its square");
  // the ceiling limit^2 for large inputs, never above it
  check(std::fabs(relu2(1e4, kLimit) - kLimit * kLimit) <= 1e-12, at(1e4, kLimit) + " is within 1e-12 of 256");
  check(relu2(std::numeric_limits<double>::infinity(), kLimit) == kLimit * kLimit, "relu2(inf, 16) is 256");
  check(std::isnan(relu2(std::numeric_limits<double>::quiet_NaN(), kLimit)), "relu2(NaN, 16) stays NaN");

  // limit 0 (and the default): the plain square, NaN kept
  for (double v : {-2.0, -0.0, 0.0, 0.5, 3.0, 1e4})
    check(relu2(v, 0.0) == (v < 0.0 ? 0.0 : v * v) && relu2(v) == relu2(v, 0.0), at(v, 0.0) + " is relu(v)^2");
  check(std::isnan(relu2(std::numeric_limits<double>::quiet_NaN(), 0.0)), "relu2(NaN, 0) stays NaN");

  // never falls, and never passes limit^2, on a grid from -4 to 200 and around the bend
  bool rises = true, under = true;
  double prev = relu2(-4.0, kLimit);
  for (int i = 1; i <= 204000; ++i) {
    const double v = -4.0 + i * 1e-3, y = relu2(v, kLimit);
    rises = rises && y >= prev;
    under = under && y <= kLimit * kLimit;
    prev = y;
  }
  check(rises, "relu2(., 16) never falls on [-4, 200] by 1e-3");
  check(under, "relu2(., 16) never passes 256 on [-4, 200]");
  return flyx::test::finish("relu2_test");
}
