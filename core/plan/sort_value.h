// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <limits>

namespace flyx::plan {

// A price or density as a sort compares it: rounded to float, so two values equal but for rounding (the same reads a
// byte, of objects of two sizes) tie and the sort's next key decides.  The rounding is each value's own, which keeps
// the comparison a strict weak order.  "Equal when they differ by less than a tolerance" is none: a = b and b = c with
// a > c, and std::sort is undefined on it.  NaN sorts below every number.
inline float sort_value(double v) { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : float(v); }

}  // namespace flyx::plan
