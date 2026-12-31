// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which of a prompt pass's rows a request names: the ones it embeds itself, captures or keeps a state at, counted the
// way the pass runs them.  Host only, no CUDA.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace flyx::cuda {

// Listed rows of a pass, each counted from the first row of the sub-pass it is in (regions/pass.cpp).
struct SubPassRows {
  std::vector<int32_t> rows;
  std::vector<int> first;  // sub-pass j lists rows [first[j], first[j + 1])
};

// `rows` ascend within the pass; `bounds`: every sub-pass's first row, then the pass's end.
inline SubPassRows split_rows(const int32_t* rows, int32_t n, const std::vector<int>& bounds) {
  SubPassRows out;
  out.rows.resize(size_t(n));
  out.first.reserve(bounds.size());
  int32_t i = 0;
  for (size_t j = 0; j + 1 < bounds.size(); ++j) {
    out.first.push_back(i);
    for (; i < n && rows[i] < bounds[j + 1]; ++i) out.rows[size_t(i)] = rows[i] - bounds[j];
  }
  out.first.push_back(i);
  return out;
}

struct PositionRange {
  int32_t first = 0, count = 0;
};

// Which of the ascending `positions` lie in [from, to).
inline PositionRange positions_in(const int32_t* positions, int32_t n, int32_t from, int32_t to) {
  const int32_t* const lo = std::lower_bound(positions, positions + n, from);
  const int32_t* const hi = std::lower_bound(lo, positions + n, to);
  return {int32_t(lo - positions), int32_t(hi - lo)};
}

// The 3D positions of a pass's rows, then those its drafter reads them at: each row's predecessor's, `before` the
// first row's.
inline std::vector<int32_t> with_drafter_positions(const int32_t* pos_3d, int32_t n,
                                                   const std::array<int32_t, 3>& before) {
  const size_t own = size_t(n) * 3;
  std::vector<int32_t> out(own * 2);
  std::memcpy(out.data(), pos_3d, own * sizeof(int32_t));
  std::copy(before.begin(), before.end(), out.begin() + ptrdiff_t(own));
  if (n > 1) std::memcpy(out.data() + own + 3, pos_3d, (own - 3) * sizeof(int32_t));
  return out;
}

// Whether a pass of `n` rows at `from` runs through the position a snapshot was asked for at.
inline bool snapshot_in_pass(int asked, int from, int n, int align) {
  return asked >= from && asked < from + n && asked % align == 0;
}

// The position inside the pass whose state it keeps for a checkpoint: the one asked for, else its last multiple of
// `align`; -1 where that is the pass's end, or further before the end than the session's rings reach (`lag`).
inline int pass_snapshot(int asked, int from, int n, int align, int lag) {
  const int end = from + n;
  const int at = snapshot_in_pass(asked, from, n, align) ? asked : end / align * align;
  return at >= from && at < end && end - at <= lag ? at : -1;
}

}  // namespace flyx::cuda
