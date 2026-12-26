// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// gemm_tc_tma's walk (backends/cuda/kernels/common/tc_tma_units.h): for a GEMM of any rows and columns on any count of
// SMs, the units of the launch's blocks cover every 128 x 128 cell of the outputs once, each unit's copies start
// inside the matrices, only the half past a last odd column tile is no unit, and running units in halves adds no wave.
#include "backends/cuda/kernels/common/tc_tma_units.h"

#include <string>
#include <vector>

#include "tests/common/check.h"

using namespace flyx::cuda::tc_tma;
using flyx::test::check;

namespace {

void walk(int M, int N, int sms) {
  const std::string at = " (M " + std::to_string(M) + ", N " + std::to_string(N) + ", " + std::to_string(sms) + " SMs)";
  const Walk w = walk_of(M, N, sms);
  const int cm = (M + kBoxA - 1) / kBoxA, cn = (N + kBN - 1) / kBN;  // the outputs in cells of 128 x 128
  std::vector<int> units_of(size_t(cm) * cn, 0);
  int none = 0, outside = 0, misplaced = 0;
  for (int u = 0; u < w.total; ++u) {
    const Unit t = unit_of(w, u);
    if (t.n0 >= N) {  // no unit: the second half of a split half
      none += 1;
      misplaced += t.kind != kHalf || t.n0 != cn * kBN || cn % 2 == 0;
      continue;
    }
    const int dm = t.kind == kFull ? 2 : 1, dn = t.kind == kWide ? 2 : 1;
    // every copy of A (128 rows) and of W (a column tile) starts inside its matrix; a wide unit and a half hold the
    // m-tile's rows whole (the last m-tile of at most 128 rows, or a full tile's half)
    if (t.m0 < 0 || t.n0 < 0 || t.m0 % kBoxA || t.n0 % kBN || t.m0 + (dm - 1) * kBoxA >= M ||
        t.n0 + (dn - 1) * kBN >= N) {
      outside += 1;
      continue;
    }
    for (int i = 0; i < dm; ++i)
      for (int j = 0; j < dn; ++j) units_of[size_t(t.m0 / kBoxA + i) * cn + t.n0 / kBN + j] += 1;
  }
  int wrong = 0;
  for (const int n : units_of) wrong += n != 1;
  check(outside == 0, "every unit's copies start inside the rows and the columns" + at);
  check(wrong == 0, "every cell of the outputs is one unit's" + at);
  check(none <= 1 && misplaced == 0, "no unit: only the half past a last odd column tile" + at);
  // a block an SM at most, each with a unit; the halves take the waves the whole units would
  const int units = w.split_from + (w.total - w.split_from) / 2;
  check(w.blocks >= 1 && w.blocks <= sms && w.blocks <= w.total, "a block an SM at most, each with a unit" + at);
  check(w.split_from >= 0 && w.split_from <= w.total && (w.total - w.split_from) % 2 == 0,
        "the split units are the walk's last ones, two halves each" + at);
  check((w.total + w.blocks - 1) / w.blocks == (units + sms - 1) / sms, "units in halves add no wave" + at);
}

}  // namespace

int main() {
  // rows: below, at and past the 128-row copies and the 256-row tiles, and a long prompt's passes; columns the same
  // around the column tiles and their pairs, and the widths of Qwen3.8-27B's GEMMs
  const int rows[] = {1, 17, 127, 128, 129, 255, 256, 257, 300, 384, 385, 512, 1000, 1600, 3392, 3968, 4096};
  const int cols[] = {1, 64, 127, 128, 129, 130, 200, 256, 257, 300, 333, 384, 640, 2000, 5120, 14336, 16480, 34816};
  const int sms[] = {1, 2, 3, 7, 24, 46, 64, 70, 82, 84, 132, 144, 170, 176, 188, 1000};
  for (const int M : rows)
    for (const int N : cols)
      for (const int s : sms) walk(M, N, s);

  // The three regimes on 170 SMs.  16 m-tiles x 40 column tiles: 640 units, a last wave of 130 whole units (twice
  // them do not fit).  13 m-tiles and a last one of 64 rows x 129 column tiles: 64 pairs of 27 units and 14 for the
  // last column tile, 1742 units, a last wave of 42 as 84 halves.  2 m-tiles x 50 column tiles: 100 units, a block
  // each.  1 m-tile x 80 column tiles: 80 units as 160 halves.
  {
    const Walk a = walk_of(4096, 5120, 170);
    check(a.blocks == 170 && a.total == 640 && a.split_from == 640,
          "whole units where the last wave's do not fit twice");
    const Walk b = walk_of(3392, 16480, 170);
    check(b.blocks == 170 && b.split_from == 1700 && b.total == 1784, "the last partial wave in halves");
    const Walk c = walk_of(512, 6400, 170);
    check(c.blocks == 100 && c.total == 100 && c.split_from == 100,
          "fewer units than SMs, more than half: a block each");
    const Walk d = walk_of(256, 10240, 170);
    check(d.blocks == 160 && d.total == 160 && d.split_from == 0, "at most half the SMs: every unit in halves");
    // a wide unit, then the full tiles of its pair of column tiles, rows fastest; a split wide unit's column tiles
    const Walk e = walk_of(300, 512, 1);
    const Unit e0 = unit_of(e, 0), e1 = unit_of(e, 1), e2 = unit_of(e, 2), e3 = unit_of(e, 3);
    check(e.total == 6 && e.group == 3 && e0.kind == kWide && e0.m0 == 256 && e0.n0 == 0 && e1.kind == kFull &&
              e1.m0 == 0 && e1.n0 == 0 && e2.kind == kFull && e2.m0 == 0 && e2.n0 == 128 && e3.kind == kWide &&
              e3.n0 == 256,
          "a pair of column tiles: its wide unit, then the full tiles of each");
    const Walk f = walk_of(100, 256, 170);
    const Unit f0 = unit_of(f, 0), f1 = unit_of(f, 1);
    check(f.total == 2 && f.split_from == 0 && f0.kind == kHalf && f0.n0 == 0 && f1.kind == kHalf && f1.n0 == 128 &&
              f0.m0 == 0 && f1.m0 == 0,
          "a split wide unit: its column tiles");
  }
  return flyx::test::finish("tc_tma_units_test");
}
