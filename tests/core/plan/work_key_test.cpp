// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::make_work_key (core/plan/work_key.h): single uses (context_length,
// rows); fused_decode carries the launch's real geometry as a zero-alloc
// std::span<const RequestShape> (context_length, rows, session) with no (R, A)
// summary key.
#include <array>
#include <string>

#include "core/plan/work_key.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void single_key_fields() {
  const plan::WorkKey k = plan::make_single_key(4, 100);
  check(k.kind == plan::BatchKind::single, "single kind kept");
  check(k.rows == 4 && k.context_length == 100 && k.requests.empty(), "single key carries (rows, context_length)");
  const plan::WorkKey e = plan::make_single_key(0, 0);
  check(e.rows == 0 && e.context_length == 0, "empty request contributes nothing");
  const std::array<plan::RequestShape, 2> s_reqs = {plan::RequestShape{5, 0, 0}, plan::RequestShape{3, 2, 1}};
  const plan::WorkKey s = plan::make_work_key(plan::BatchKind::single, s_reqs);
  check(s.rows == 2 && s.context_length == 3, "non-positive rows skipped on single");
}

void fused_key_carries_real_geometry() {
  // 1+3 vs 2+2 rows at context 0 stay distinct by their exact RequestShape spans.
  const std::array<plan::RequestShape, 2> r13 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{0, 3, 1}};
  const std::array<plan::RequestShape, 2> r22 = {plan::RequestShape{0, 2, 0}, plan::RequestShape{0, 2, 1}};
  const plan::WorkKey a = plan::make_work_key(r13);
  const plan::WorkKey b = plan::make_work_key(r22);
  check(a.kind == plan::BatchKind::fused_decode && b.kind == plan::BatchKind::fused_decode, "fused kind kept");
  check(a.rows == 4 && b.rows == 4, "same total rows R=4");
  check(a.requests.size() == 2 && b.requests.size() == 2 && !(a == b),
        "1+3 vs 2+2 keep distinct real request spans");
  // [0, 4] vs [2, 2] carry distinct contexts and session ids (no (R, A) collapse).
  const std::array<plan::RequestShape, 2> r04 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{4, 1, 2}};
  const std::array<plan::RequestShape, 2> r22c = {plan::RequestShape{2, 1, 0}, plan::RequestShape{2, 1, 2}};
  const plan::WorkKey k04 = plan::make_work_key(r04);
  const plan::WorkKey k22c = plan::make_work_key(r22c);
  check(k04.rows == 2 && k22c.rows == 2 && !(k04 == k22c), "[0,4] vs [2,2] never collapse");
  check(k04.requests[1].context_length == 4 && k04.requests[1].session == 2,
        "RequestShape preserves exact context_length and session id");
  check(std::string(plan::work_key_implementation_name()) == "single_ctx_rows_and_fused_requests",
        "work_key seam records its implementation name");
}

}  // namespace

int main() {
  single_key_fields();
  fused_key_carries_real_geometry();
  return flyx::test::finish("work_key_test");
}
