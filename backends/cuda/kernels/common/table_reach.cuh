// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which GPU tables' kernel configurations the code for a compute capability holds.  A release build
// (FLYX_TUNE_CANDIDATES off) compiles a configuration that only a GPU table names into the code a GPU of that table
// runs, and an unreachable instance into the others' as a trap; a build that compiles every candidate (cuda_bench
// tune, the tests) holds them all.  A launcher asks the same question of compiled_arch() before it takes a table's
// configuration, so it never launches a trap, whatever the tables say.
#pragma once

#include "flyx/gemm_tables.inc"

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {

// Whether the code for compute capability cc runs the tables of GPU table `sku`: its own architecture's, sm_80's also
// sm_86's and, where the build has no sm_89 cubin, sm_89's (tables::bucket_runs), any where the table names none.
// gemm_tuning_compiled_for's rule (gemm.cu), which picks a GPU's table only where it holds, so a configuration a
// picked table names is always compiled.  Host code (the tables are host arrays): a kernel reads its answer as a
// constant (a constexpr variable template of its configuration).
constexpr bool table_runs_on(int sku, int cc) {
  if (sku < 0 || sku >= tables::kSkuCount) return false;
  const int sa = tables::kSkuArch[sku];
  return sa == 0 || sa == cc || (cc == 80 && tables::bucket_runs(tables::arch_bucket(80), sa));
}

}  // namespace flyx::cuda
