// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::make_work_key (core/plan/work_key.h): batch kind + total rows R +
// attention work A = sum(r_i*c_i + r_i(r_i+1)/2); 1+3 vs 2+2 rows at the same
// context price differently.
#include <utility>
#include <vector>

#include "core/plan/work_key.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void attention_work_formula() {
  // One prompt: 4 rows at context 100.
  const plan::WorkKey k = plan::make_single_key(4, 100);
  check(k.kind == plan::BatchKind::single, "single kind kept");
  check(k.rows == 4, "R sums rows");
  check(k.attention_work == 4.0 * 100.0 + 4.0 * 5.0 / 2.0, "A = r*c + r(r+1)/2");
  // Empty unit.
  const plan::WorkKey e = plan::make_single_key(0, 0);
  check(e.rows == 0 && e.attention_work == 0.0, "empty request contributes nothing");
  // Non-positive rows skipped.
  const plan::WorkKey s = plan::make_work_key(plan::BatchKind::single, {{0, 5}, {2, 3}});
  check(s.rows == 2 && s.attention_work == 2.0 * 3.0 + 3.0, "non-positive rows skipped");
}

void fused_rows_share_attention() {
  // 1+3 rows at context 0: (0 + 1) + (0 + 6) = 7 new causal pairs.
  const plan::WorkKey a = plan::make_work_key(plan::BatchKind::fused_decode, {{1, 0}, {3, 0}});
  // 2+2 rows at context 0: (0 + 3) + (0 + 3) = 6.
  const plan::WorkKey b = plan::make_work_key(plan::BatchKind::fused_decode, {{2, 0}, {2, 0}});
  check(a.kind == plan::BatchKind::fused_decode && b.kind == plan::BatchKind::fused_decode, "fused kind kept");
  check(a.rows == 4 && b.rows == 4, "same total rows");
  check(a.attention_work == 7.0 && b.attention_work == 6.0, "1+3 vs 2+2 price differently at the same context");
  // Context adds linearly per request.
  const plan::WorkKey c = plan::make_work_key(plan::BatchKind::fused_decode, {{1, 10}, {3, 20}});
  check(c.attention_work == (10.0 + 1.0) + (60.0 + 6.0), "A sums r*c plus causal pairs per request");
}

}  // namespace

int main() {
  attention_work_formula();
  fused_rows_share_attention();
  return flyx::test::finish("work_key_test");
}
