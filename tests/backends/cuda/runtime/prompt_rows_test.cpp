// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which rows of a prompt pass a request names (backends/cuda/runtime/prompt_rows.h), against counts made row by row.
// No GPU.
#include "backends/cuda/runtime/prompt_rows.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda;

namespace {

// Ascending values of [0, end), each taken with chance `share`.
std::vector<int32_t> some_of(std::mt19937& rng, int end, double share) {
  std::vector<int32_t> out;
  std::bernoulli_distribution take(share);
  for (int i = 0; i < end; ++i)
    if (take(rng)) out.push_back(i);
  return out;
}

void sub_pass_rows(std::mt19937& rng) {
  bool found = true, whole = true;
  int empty = 0;
  for (int round = 0; round < 5000; ++round) {
    const int n = 1 + int(rng() % 200);
    std::vector<int> bounds = {0};
    for (int cut : some_of(rng, n, 0.05))
      if (cut > 0) bounds.push_back(cut);
    bounds.push_back(n);
    const std::vector<int32_t> rows = some_of(rng, n, round % 7 == 0 ? 0.01 : 0.3);
    const SubPassRows split = split_rows(rows.data(), int32_t(rows.size()), bounds);
    whole = whole && split.rows.size() == rows.size() && split.first.size() == bounds.size() &&
            split.first.front() == 0 && split.first.back() == int(rows.size());
    if (!whole) break;
    for (size_t j = 0; j + 1 < bounds.size(); ++j) {
      std::vector<int32_t> expected;
      for (int row = bounds[j]; row < bounds[j + 1]; ++row)
        if (std::find(rows.begin(), rows.end(), row) != rows.end()) expected.push_back(row - bounds[j]);
      empty += expected.empty();
      found = found && expected == std::vector<int32_t>(split.rows.begin() + split.first[j],
                                                        split.rows.begin() + split.first[j + 1]);
    }
  }
  check(whole, "sub-passes: a slice each, together every listed row");
  check(found, "sub-passes: each lists its own rows, counted from its first");
  check(empty > 0, "sub-passes: some list none");
}

void captured_positions(std::mt19937& rng) {
  bool same = true;
  for (int round = 0; round < 5000; ++round) {
    const std::vector<int32_t> at = some_of(rng, 120, 0.2);
    const int from = int(rng() % 130), to = from + 1 + int(rng() % 60);
    const PositionRange got = positions_in(at.data(), int32_t(at.size()), from, to);
    const auto before = std::count_if(at.begin(), at.end(), [&](int32_t p) { return p < from; });
    const auto inside = std::count_if(at.begin(), at.end(), [&](int32_t p) { return p >= from && p < to; });
    same = same && got.first == int32_t(before) && got.count == int32_t(inside);
  }
  check(same, "captured positions: those of the pass, after the ones of the passes before it");
}

void drafter_positions(std::mt19937& rng) {
  bool same = true;
  for (int n : {1, 2, 3, 17, 64}) {
    std::vector<int32_t> pos(size_t(n) * 3);
    for (int32_t& p : pos) p = int32_t(rng() % 1000);
    const std::array<int32_t, 3> before = {7, 8, 9};
    const std::vector<int32_t> got = with_drafter_positions(pos.data(), n, before);
    same = same && got.size() == pos.size() * 2;
    for (int row = 0; same && row < n; ++row)
      for (int axis = 0; axis < 3; ++axis) {
        const size_t at = size_t(row) * 3 + size_t(axis);
        same = same && got[at] == pos[at] &&
               got[pos.size() + at] == (row == 0 ? before[size_t(axis)] : pos[at - 3]);
      }
  }
  check(same, "3D positions: the pass's own, then every row's predecessor's");
}

void snapshots() {
  bool asked_kept = true, last = true, reach = true;
  for (int align : {1, 4, 64})
    for (int from = 0; from < 200; from += align)
      for (int n = 1; n <= 150; ++n)
        for (int lag : {0, 3, 64, 1000}) {
          const int end = from + n;
          int expected = -1;
          for (int at = from; at < end; ++at)
            if (at % align == 0) expected = at;
          if (align == 1 || end % align == 0) expected = -1;  // the pass ends at one: its end's state is the one kept
          if (expected >= 0 && end - expected > lag) expected = -1;
          last = last && pass_snapshot(-1, from, n, align, lag) == expected;
          const int asked = from + n / 2 / align * align;
          const int got = pass_snapshot(asked, from, n, align, lag);
          asked_kept = asked_kept && snapshot_in_pass(asked, from, n, align) && (end - asked > lag || got == asked);
          reach = reach && (end - asked <= lag || got == -1);
        }
  check(last, "snapshot: with none asked for, the last multiple before the pass's end, within the rings' reach");
  check(asked_kept, "snapshot: the position asked for, where the rings reach it");
  check(reach, "snapshot: none further back than the rings reach");
  check(!snapshot_in_pass(-1, 0, 8, 1) && !snapshot_in_pass(8, 0, 8, 1) && !snapshot_in_pass(6, 0, 8, 4) &&
            snapshot_in_pass(0, 0, 8, 4) && snapshot_in_pass(7, 0, 8, 1),
        "snapshot: inside the pass, at a multiple of the alignment");
}

}  // namespace

int main() {
  std::mt19937 rng(20261228);
  sub_pass_rows(rng);
  captured_positions(rng);
  drafter_positions(rng);
  snapshots();
  return flyx::test::finish("prompt_rows_test");
}
