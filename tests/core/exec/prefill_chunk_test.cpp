// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// prefill_chunk_for and auto_max_prefill_rows (core/exec/engine.h): the rows of a prefill pass of an automatic size, by
// the device memory the weights leave: 4096 from 16 GB, 2048 from 8 GB, else 1024, bound by kAutoMaxPrefillRows; and
// wider passes where the backend names them (flyx_load_estimate::wide_prefill_rows, ABI 88) and the weights leave the
// memory it names for them (wide_prefill_free), the bound then theirs; a caller's max_rows (the device's
// max_prefill_rows) bounds either.  A backend that names none (cpu_ref; CUDA on a GPU whose table has no rule, or for a
// model no rule names: a Qwen4-35B-A3B MXFP4_MOE, gpt-oss on an L40S, loader_test's wide_prefill_rules) leaves the
// engine's own rule.  The rule alone (no model, no backend).
#include <cstdint>
#include <string>

#include "core/exec/engine.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

int rows(double free_gb, flyx::WidePrefill wide = {}, int max_rows = 0) {
  return flyx::prefill_chunk_for(uint64_t(free_gb * 1e9), wide, max_rows);
}

// The engine's own rule at these sizes, as main has it.
bool own_rule(flyx::WidePrefill wide, const std::string& what) {
  const bool ok = rows(96, wide) == 4096 && rows(16, wide) == 4096 && rows(15.99, wide) == 2048 &&
                  rows(8, wide) == 2048 && rows(7.99, wide) == 1024 && rows(0, wide) == 1024;
  check(ok, what + ": 4096 rows from 16 GB, 2048 from 8 GB, else 1024");
  return ok;
}

}  // namespace

int main() {
  using flyx::WidePrefill;
  check(flyx::kAutoMaxPrefillRows == 4096, "the engine's own automatic passes: 4096 rows at most");
  // No rule: main's.
  own_rule({}, "no wider passes named");
  check(flyx::auto_max_prefill_rows({}) == 4096, "no wider passes named: bound 4096");
  own_rule({0, 30'000'000'000ull}, "0 rows named (none)");
  check(flyx::auto_max_prefill_rows({0, 30'000'000'000ull}) == 4096, "0 rows named: bound 4096");

  // gpt-oss-120b on an RTX PRO 6000 (the rtxpro6000 table's: 8192 rows from 24.69 GB): the wider passes from the
  // memory named, the engine's rule under it.
  const WidePrefill rtx{8192, 24'690'000'000ull};
  check(rows(96, rtx) == 8192 && rows(24.7, rtx) == 8192, "8192 rows where the weights leave 24.69 GB or more");
  check(rows(24.68, rtx) == 4096 && rows(16, rtx) == 4096 && rows(15.99, rtx) == 2048 && rows(7.99, rtx) == 1024,
        "under the memory named the engine's own rule");
  check(flyx::auto_max_prefill_rows(rtx) == 8192, "the bound: the wider passes' rows");
  check(rows(96, rtx, 4096) == 4096 && rows(96, rtx, 6144) == 6144 && rows(10, rtx, 1024) == 1024,
        "a device's max_prefill_rows bounds the wider passes and the engine's alike");

  // gpt-oss-120b on an H100 (the h100sxm table's: from 16.2 GB left after its weights): the boundary to the byte.
  const WidePrefill h100{8192, 16'200'000'000ull};
  check(flyx::prefill_chunk_for(16'200'000'000ull, h100) == 8192 &&
            flyx::prefill_chunk_for(16'199'999'999ull, h100) == 4096,
        "the memory named is the least that takes the wider passes");

  // Passes no wider than the engine's own at that memory change nothing; wider ones replace its narrower ones
  // wherever the memory named is left.
  const WidePrefill narrow{2048, 1'000'000'000ull};
  check(rows(96, narrow) == 4096 && rows(10, narrow) == 2048, "2048 named: the engine's 4096 and 2048 stand");
  check(rows(5, narrow) == 2048 && rows(0.99, narrow) == 1024, "2048 named from 1 GB: 2048 at 5 GB, 1024 under it");
  check(flyx::auto_max_prefill_rows(narrow) == 4096, "a narrower rule leaves the bound at 4096");
  const WidePrefill widest{16384, 60'000'000'000ull};
  check(rows(60, widest) == 16384 && rows(59.99, widest) == 4096 && flyx::auto_max_prefill_rows(widest) == 16384,
        "16384 rows named from 60 GB");
  return flyx::test::finish("prefill_chunk_test");
}
