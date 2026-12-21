// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The shape cuda_bench's shared launch scratch (g_bench_scratch, bench.cuh) is laid out for and how a benchmark grows
// it: host arithmetic alone, which a build without CUDA tests (tests/bench/scratch_cover_test.cpp).
#pragma once

#include <cstddef>

namespace flyx::bench {

// Passes of up to `rows` rows whose GEMMs have K <= k: what scratch_bytes(rows, k) lays out; and fp4_parts floats of
// the NVFP4 TMA GEMM's split partial sums (ScratchRoom::fp4_parts, fp4cfgs' split configurations; 0: none).
struct ScratchShape {
  int rows = 0, k = 0;
  std::size_t fp4_parts = 0;
};

// The fixed-shape benchmarks' scratch, which cuda_bench's main lays out before it runs one: prefill rows up to 2048,
// and K up to the widest K of their shape tables (Gemma 4 31B's MLP down projection, 21504, in `tcg`).  A benchmark
// whose shapes or rows come from its command line grows it to those (bench_scratch_reserve), whatever they are.
constexpr ScratchShape kBenchScratchDefault{2048, 21504};

// Whether a scratch laid out for `held` serves passes of `asked`.
inline bool scratch_holds(ScratchShape held, ScratchShape asked) {
  return asked.rows <= held.rows && asked.k <= held.k && asked.fp4_parts <= held.fp4_parts;
}

// The shape a scratch laid out for `held` takes to serve `asked` too: each at the larger of the two, so a benchmark
// that grows it keeps every shape it served before.  false (cover untouched) where `asked` is no shape: rows or K
// not positive.
inline bool scratch_cover(ScratchShape held, ScratchShape asked, ScratchShape* cover) {
  if (asked.rows < 1 || asked.k < 1) return false;
  cover->rows = asked.rows > held.rows ? asked.rows : held.rows;
  cover->k = asked.k > held.k ? asked.k : held.k;
  cover->fp4_parts = asked.fp4_parts > held.fp4_parts ? asked.fp4_parts : held.fp4_parts;
  return true;
}

}  // namespace flyx::bench
