// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for bench/microbench/scratch_cover.h: the shape cuda_bench's shared launch scratch grows to when
// a benchmark asks for rows or a K it does not hold (fp4cfgs at the DFlash2 fc's K = 33280 and wider, glu, tcg, mt,
// w4a4) or the partial sums of NVFP4 split configurations (fp4cfgs), and that it keeps every shape it served before.
#include <initializer_list>

#include "bench/microbench/scratch_cover.h"
#include "tests/common/check.h"

namespace {

using flyx::bench::kBenchScratchDefault;
using flyx::bench::scratch_cover;
using flyx::bench::scratch_holds;
using flyx::bench::ScratchShape;
using flyx::test::check;

bool same(ScratchShape a, ScratchShape b) { return a.rows == b.rows && a.k == b.k && a.fp4_parts == b.fp4_parts; }

void test_default_holds_fixed_tables() {
  // The fixed-shape benchmarks' widest K (tcg's Gemma 4 31B down projection) and their 2048 prefill rows.
  check(scratch_holds(kBenchScratchDefault, {2048, 21504}), "the default holds 2048 rows of K = 21504");
  check(scratch_holds(kBenchScratchDefault, {16, 17408}), "the default holds the 27B's 1..16-row GEMMs");
  check(!scratch_holds(kBenchScratchDefault, {2049, 21504}), "one row past the default is not held");
  check(!scratch_holds(kBenchScratchDefault, {16, 21760}), "one K step past the default is not held");
}

void test_grows_to_any_k() {
  // Wave 77's DFlash2 fc (6656 x 33280), which the fixed 21504 refused, and K wider still.
  for (const int K : {21760, 33280, 65536, 262144}) {
    ScratchShape cover;
    check(scratch_cover(kBenchScratchDefault, {16, K}, &cover), "a planes-only ask past the default is a shape");
    check(same(cover, {kBenchScratchDefault.rows, K}), "the cover takes the asked K and keeps the default's rows");
    check(scratch_holds(cover, {16, K}) && scratch_holds(cover, kBenchScratchDefault),
          "the grown scratch serves the ask and every shape the default served");
  }
}

void test_grows_to_any_rows() {
  ScratchShape cover;
  check(scratch_cover(kBenchScratchDefault, {16384, 5120}, &cover), "a prefill ask past 2048 rows is a shape");
  check(same(cover, {16384, kBenchScratchDefault.k}), "the cover takes the asked rows and keeps the default's K");
  check(scratch_cover(kBenchScratchDefault, {4096, 33280}, &cover) && same(cover, {4096, 33280}),
        "rows and K past the default together");
}

void test_held_ask_keeps_shape() {
  ScratchShape cover{-1, -1};
  check(scratch_cover(kBenchScratchDefault, {64, 4096}, &cover) && same(cover, kBenchScratchDefault),
        "an ask the scratch holds leaves its shape as it is");
  check(scratch_holds(kBenchScratchDefault, {64, 4096}), "and it is held: no new layout");
}

void test_first_reserve() {
  // Before main's first reserve the scratch is laid out for nothing: no ask is held, the cover is the ask.
  const ScratchShape none{};
  ScratchShape cover;
  check(!scratch_holds(none, {1, 1}), "an empty scratch holds no shape");
  check(scratch_cover(none, kBenchScratchDefault, &cover) && same(cover, kBenchScratchDefault),
        "the first reserve lays out exactly what it asks");
}

void test_successive_grows_are_monotonic() {
  ScratchShape held = kBenchScratchDefault, cover;
  const ScratchShape asks[] = {{16, 33280}, {64, 8192}, {8192, 4096}, {1, 65536}};
  for (const ScratchShape& ask : asks) {
    check(scratch_cover(held, ask, &cover), "each ask is a shape");
    check(scratch_holds(cover, held) && scratch_holds(cover, ask), "a grown scratch keeps what it held and the ask");
    held = cover;
  }
  check(same(held, {8192, 65536}), "after the asks: the most rows and the widest K of them all");
}

void test_grows_to_split_parts() {
  // fp4cfgs on Muse Glimmer's down projection (6656 x 19968): 16 chunks of 104 tiles of 64 at 16 rows
  // (gemm_fp4_tma_split_floats), then a narrower ask; the default holds none.
  const std::size_t down = std::size_t(16) * 104 * 64 * 16;
  check(!scratch_holds(kBenchScratchDefault, {16, 19968, down}), "the default holds no split partial sums");
  ScratchShape cover;
  check(scratch_cover(kBenchScratchDefault, {16, 19968, down}, &cover) &&
            same(cover, {kBenchScratchDefault.rows, kBenchScratchDefault.k, down}),
        "the cover takes the asked partial sums and keeps the default's rows and K");
  ScratchShape again;
  check(scratch_cover(cover, {16, 33280, down / 4}, &again) && same(again, {cover.rows, 33280, down}),
        "a smaller ask keeps the partial sums held, a wider K grows");
  check(scratch_holds(again, {16, 4096, down}) && !scratch_holds(again, {16, 4096, down + 1}),
        "held up to the floats laid out, not one past");
}

void test_refuses_no_shape() {
  const ScratchShape untouched{7, 9};
  for (const ScratchShape& ask : {ScratchShape{0, 4096}, ScratchShape{16, 0}, ScratchShape{-1, 4096},
                                  ScratchShape{16, -33280}}) {
    ScratchShape cover = untouched;
    check(!scratch_cover(kBenchScratchDefault, ask, &cover), "rows or K not positive is no shape");
    check(same(cover, untouched), "a refused ask leaves the cover untouched");
  }
}

}  // namespace

int main() {
  test_default_holds_fixed_tables();
  test_grows_to_any_k();
  test_grows_to_any_rows();
  test_held_ask_keeps_shape();
  test_first_reserve();
  test_successive_grows_are_monotonic();
  test_grows_to_split_parts();
  test_refuses_no_shape();
  return flyx::test::finish("scratch_cover_test");
}
