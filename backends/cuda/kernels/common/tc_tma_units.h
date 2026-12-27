// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The units gemm_tc_tma's persistent blocks walk (gemm_prefill_tma.cu): which block computes which outputs of a GEMM
// of M rows and N columns on a GPU of so many SMs.  Pure, for the host and the device, so a test walks any shape on
// any count of SMs (tests/backends/cuda/tc_tma_units_test.cpp).
//
// A unit is a tile of 256 rows x 128 columns (full); or, where the last m-tile has at most 128 rows, that m-tile of
// a pair of column tiles at once (wide, 128 x 256: a full tile's work, so no block takes more than its share), a half
// (128 x 128) for a last odd column tile.  The walk takes the pairs of column tiles in turn, each its wide unit, then
// the full m-tiles of its first column tile and of its second, rows fastest, so the blocks that run together share a
// weight tile and the rows stay in L2.  Block b of the launch takes the units b, b + blocks, ...  The units of the last
// partial wave run as two halves each (a full tile's 128-row halves, a wide unit's column tiles) where the halves
// fit one wave, and every unit does where twice the units fit the SMs, so more of the SMs work.
#pragma once

#ifdef __CUDACC__
#define FLYX_TC_TMA_FN __host__ __device__ __forceinline__
#else
#define FLYX_TC_TMA_FN inline
#endif

namespace flyx::cuda::tc_tma {

constexpr int kBM = 256, kBN = 128;              // a full unit's rows and columns
constexpr int kBoxA = kBM / 2, kBoxB = kBN / 2;  // the rows of a TMA copy: of A, of W

enum Kind { kFull, kWide, kHalf };

struct Walk {
  int m_full;      // the m-tiles of 256 rows (a last one of at most 128 rows not counted)
  int tail;        // 1: such a last m-tile (a wide unit a pair of column tiles, a half for a last odd one)
  int n_tiles;     // column tiles of 128
  int group;       // the units of a pair of column tiles: tail + 2 m_full
  int split_from;  // the units from here run as two halves each
  int total;       // the units of the walk, each split one counted twice
  int blocks;      // the launch's blocks
};
struct Unit {
  int m0, n0, kind;  // its first row and column; n0 >= N: none (the half past a last odd column tile)
};

// The walk of a GEMM of M rows and N columns (both at least 1) on sms SMs (at least 1): a block an SM; the last
// partial wave in halves where twice its units fit one wave; every unit in halves where twice them fit the SMs.
FLYX_TC_TMA_FN Walk walk_of(int M, int N, int sms) {
  Walk w{};
  const int halves = (M + kBoxA - 1) / kBoxA;
  w.m_full = halves / 2, w.tail = halves % 2, w.n_tiles = (N + kBN - 1) / kBN, w.group = w.tail + 2 * w.m_full;
  const int units = w.n_tiles / 2 * w.group + w.n_tiles % 2 * (w.tail + w.m_full);
  w.split_from = w.total = units, w.blocks = sms;
  if (units >= sms) {
    const int rem = units % sms;
    if (rem && 2 * rem <= sms) w.split_from = units - rem, w.total = units + rem;
  } else if (2 * units > sms) {
    w.blocks = units;
  } else {
    w.split_from = 0, w.total = w.blocks = 2 * units;
  }
  return w;
}

// Unit u of the walk (u < total): a split unit's halves one after the other.
FLYX_TC_TMA_FN Unit unit_of(const Walk& w, int u) {
  int h = -1;
  if (u >= w.split_from) h = (u - w.split_from) & 1, u = w.split_from + ((u - w.split_from) >> 1);
  const int g = u / w.group, j = u - g * w.group;
  Unit t;
  if (j < w.tail) {
    t = {w.m_full * kBM, 2 * g * kBN, 2 * g + 1 < w.n_tiles ? kWide : kHalf};
  } else {
    const int f = j - w.tail, c = f / w.m_full;
    t = {(f - c * w.m_full) * kBM, (2 * g + c) * kBN, kFull};
  }
  if (h >= 0) {
    if (t.kind == kFull) t.m0 += h * kBoxA;
    else t.n0 += h * kBN;
    t.kind = kHalf;
  }
  return t;
}

}  // namespace flyx::cuda::tc_tma
