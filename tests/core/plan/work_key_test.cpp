// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Each form of the key identifies the work and the sessions that requested it.
#include <array>
#include <string>

#include "core/plan/work_key.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void single_key_fields() {
  const plan::WorkKey k = plan::make_single_key(4, 100);
  check(k.kind == plan::BatchKind::single, "single kind kept");
  check(k.rows == 4 && k.session == 100 && k.requests.empty(), "single key carries (rows, session)");
  const plan::WorkKey e = plan::make_single_key(0);
  check(e.rows == 0 && e.session == 0, "empty request contributes nothing");
  const std::array<plan::RequestShape, 2> s_reqs = {plan::RequestShape{0, 0}, plan::RequestShape{2, 1}};
  const plan::WorkKey s = plan::make_work_key(plan::BatchKind::single, s_reqs);
  check(s.rows == 2 && s.session == 1, "non-positive rows skipped on single");
}

void fused_key_carries_real_geometry() {
  // 1+3 vs 2+2 rows at context 0 stay distinct by their exact RequestShape spans.
  const std::array<plan::RequestShape, 2> r13 = {plan::RequestShape{1, 0}, plan::RequestShape{3, 1}};
  const std::array<plan::RequestShape, 2> r22 = {plan::RequestShape{2, 0}, plan::RequestShape{2, 1}};
  const plan::WorkKey a = plan::make_work_key(r13);
  const plan::WorkKey b = plan::make_work_key(r22);
  check(a.kind == plan::BatchKind::fused_decode && b.kind == plan::BatchKind::fused_decode, "fused kind kept");
  check(a.rows == 4 && b.rows == 4, "same total rows R=4");
  check(a.requests.size() == 2 && b.requests.size() == 2 && !(a == b),
        "1+3 vs 2+2 keep distinct real request spans");
  const std::array<plan::RequestShape, 2> other_sessions = {plan::RequestShape{2, 0}, plan::RequestShape{2, 2}};
  check(!(b == plan::make_work_key(other_sessions)), "fused key distinguishes sessions with equal row counts");
  check(!(plan::make_single_key(4, 100) == plan::make_single_key(4, 101)),
        "single key distinguishes sessions with equal row counts");
  check(std::string(plan::work_key_implementation_name()) == "single_rows_session_and_fused_requests",
        "work_key seam records its implementation name");
}

}  // namespace

int main() {
  single_key_fields();
  fused_key_carries_real_geometry();
  return flyx::test::finish("work_key_test");
}
