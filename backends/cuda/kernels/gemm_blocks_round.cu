// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds (1..16 rows: decoding, verifying drafts) on GGML block weights whose inputs are 8 bits (FLYX_ACT_Q8):
// which kernel, which configuration of the dp4a one (variants/candidates.toml, blocks_round), and
// the dispatch to the kernels of the weights' group of block types (gemm_blocks_round_impl.cuh: the kernels and
// how they add up a column, the same bits whatever the kernel, configuration or rows).  A wide round's rows (17 and
// more): the launches that take them, each row the bits of a round of 1..16 rows.
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_ops.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/gemm_tables.inc"

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {

namespace {

// The rows a configuration's kernel holds.
constexpr int kRoundRows[] = {
#define X(i, R, C, U, NW, S, P) R,
    FLYX_BLOCKS_ROUND(X)
#undef X
};
// The parts of the rows a configuration's warps hold apart.
constexpr int kRoundParts[] = {
#define X(i, R, C, U, NW, S, P) P,
    FLYX_BLOCKS_ROUND(X)
#undef X
};
// Whether a configuration's rows go through shared memory a window of K at a time (one run a launch, no stack).
constexpr bool kRoundWindows[] = {
#define X(i, R, C, U, NW, S, P) S == 2,
    FLYX_BLOCKS_ROUND(X)
#undef X
};

// The rules a round on a GPU of table `tuning` follows: the first that matches the layer's type `dtype`, the round's
// rows (1..16) and the layer's N columns, among this GPU's table's (or the one it inherits) or else the defaults
// (variants/candidates.toml); a rule its table marks as its GPU's own (own = true) only where that table is `own`,
// the GPU's own table (options.cuh's own_table: none where the GPU runs `tuning` as its architecture's); `dp4a`: only
// the rules that run the dp4a kernel.
const tables::BlocksRoundRule* round_rule(int tuning, int own, int dtype, int N, int rows, bool dp4a = false) {
  const int s = tables::rules_sku(tuning, tables::kFamilyBlocksRound);
  for (const tables::BlocksRoundRule& r : tables::kBlocksRound)
    if (r.sku == s && (!r.own || own == s) && (r.dtype == dtype || r.dtype < 0) && rows >= r.lo && rows <= r.hi &&
        N > r.n_min && N <= r.n_max && (!dp4a || r.kernel == 0))
      return &r;
  return nullptr;
}

const tables::BlocksRoundRule& default_round_rule(int tuning, int own, int dtype, int N, int rows) {
  if (const tables::BlocksRoundRule* r = round_rule(tuning, own, dtype, N, rows)) return *r;
  std::fprintf(stderr, "flyx-cuda: no blocks_round rule for %d rows (variants)\n", rows);
  std::abort();
}

// The rule a launch's GPU follows: its options' table's, and its own table's own rules.
const tables::BlocksRoundRule& launch_round_rule(const Launch& L, int dtype, int N, int rows) {
  const KernelOptions& o = opts(L);
  return default_round_rule(o.tuning, own_table(o), dtype, N, rows);
}

// The launcher of a wide round's rows on a layer of this type (gemm_blocks_ops.h); nullptr for a type without one.
RoundWideFn round_wide_ops(int dtype) {
  for (RoundWideFn (*group)(int) : {round_wide_ops_legacy, round_wide_ops_k, round_wide_ops_iq_low,
                                    round_wide_ops_iq_high})
    if (const RoundWideFn launch = group(dtype)) return launch;
  return nullptr;
}

// The launcher of a stack's n runs of these types in one launch; nullptr where they are not compiled together.
RoundStackFn round_stack_ops(const int* dtype, int n) {
  for (RoundStackFn (*group)(const int*, int) : {round_stack_ops_legacy, round_stack_ops_k, round_stack_ops_iq_low,
                                                  round_stack_ops_iq_high})
    if (const RoundStackFn launch = group(dtype, n)) return launch;
  return nullptr;
}

// The widest run after the first that a launch takes: those are taken a column a turn, and a wide one loses what its
// own configuration shares among a warp's columns (a row's values loaded once for them): the GDN's z (6144 columns)
// after qkv, of another type, went 19.1 -> 20.2 us at 1 row and 30.3 -> 33.9 at 8 on the 27B's 2-bit file, where
// attention's k and v (1024 columns each) after q went 22.1 -> 14.0 and 40.2 -> 24.0.
constexpr int kStackNextColumns = 2048;

// A stack's n runs in one launch: its launcher and the first run's dp4a configuration by the rules (the first run's
// columns go as they would alone); -1 where the types are not compiled together, the round has more rows than
// stacks are compiled for (tables::kRoundStackRows: in wider rounds the side stream takes the narrow runs as well),
// a run after the first is wider than kStackNextColumns, or the rules run the first run on the tensor cores.
int stack_cfg(const BlockMat* W, int n, int rows, const Launch& L, RoundStackFn* launch) {
  if (n < 2 || n > 3 || rows < 1 || rows > tables::kRoundStackRows || L.glu || W[0].rows <= 2048 ||
      W[0].rows > 65536)
    return -1;
  int dtype[3];
  for (int i = 0; i < n; ++i) {
    if (!W[i].q8 || (i > 0 && W[i].rows > kStackNextColumns)) return -1;
    dtype[i] = W[i].dtype;
  }
  *launch = round_stack_ops(dtype, n);
  if (!*launch) return -1;
  const tables::BlocksRoundRule& rule = launch_round_rule(L, W[0].dtype, W[0].rows, rows);
  return rule.kernel == 0 && !kRoundWindows[rule.cfg] ? rule.cfg : -1;
}

// A round's kernel: 0 dp4a, 1 the tensor cores with the rows in the MMA's first operand, 2 with the columns there
// (all give the same bits), -1 the rules'.  The dp4a kernel's configuration: `cfg`, or the rules'.
void round_q8(int kernel, int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
              const Launch& L) {
  if (rows < 1 || rows > 16 || K % 32 || (cfg >= 0 && (cfg >= FLYX_BLOCKS_ROUND_COUNT || rows > kRoundRows[cfg]))) {
    std::fprintf(stderr, "flyx-cuda: a round on block weights takes 1..16 rows (at most a configuration's) and "
                         "K %% 32 == 0 (rows %d, K %d, configuration %d)\n", rows, K, cfg);
    std::abort();
  }
  const int tuning = opts(L).tuning, own = own_table(opts(L));
  if (kernel < 0) {
    const tables::BlocksRoundRule& rule = default_round_rule(tuning, own, W.dtype, W.rows, rows);
    kernel = rule.kernel;
    if (cfg < 0) cfg = rule.cfg;
  }
  if (kernel == 0 && cfg < 0) {  // dp4a asked for, the rules a tensor-core kernel: the first dp4a rule that matches
    if (const tables::BlocksRoundRule* r = round_rule(tuning, own, W.dtype, W.rows, rows, true)) {
      if (gemm_blocks_round_cfg_compiled(W.dtype, r->cfg)) cfg = r->cfg;
    }
    if (cfg < 0) {  // a compiled configuration that holds the round's rows
      for (int i = 0; i < FLYX_BLOCKS_ROUND_COUNT; ++i)
        if (kRoundRows[i] >= rows && gemm_blocks_round_cfg_compiled(W.dtype, i) &&
            (cfg < 0 || kRoundRows[i] < kRoundRows[cfg]))
          cfg = i;
    }
  }
  if (L.glu) {
    if (!(kernel == 0 && !kRoundWindows[cfg] && kRoundParts[cfg] == 1 && kRoundRows[cfg] <= kRoundGluRows)) {
      // gemm_blocks_round_glu_takes said so
      std::fprintf(stderr, "flyx-cuda: a round's GLU in a GEMM whose kernel does not write it (kernel %d, "
                           "configuration %d)\n", kernel, cfg);
      std::abort();
    }
    if (round_glu(cfg, W, K, y, ldy, rows, accumulate, L)) return;
  }
  for (RoundFn (*group)(int) : {round_ops_legacy, round_ops_k, round_ops_iq_low, round_ops_iq_high})
    if (const RoundFn launch = group(W.dtype)) return launch(kernel, cfg, W, K, y, ldy, rows, accumulate, L);
  std::fprintf(stderr, "flyx-cuda: a round on dtype %d, which is not a GGML block type the kernels take\n", W.dtype);
  std::abort();
}

}  // namespace

const BlocksRoundConfig kBlocksRoundConfigs[] = {
#define X(i, R, C, U, NW, S, P) {R, C, U, NW, S, P},
    FLYX_BLOCKS_ROUND(X)
#undef X
};
const int kBlocksRoundConfigCount = FLYX_BLOCKS_ROUND_COUNT;

int gemm_blocks_round_default(int tuning, int own, int dtype, int N, int rows) {
  return default_round_rule(tuning, own, dtype, N, rows).cfg;
}
int gemm_blocks_round_default_kernel(int tuning, int own, int dtype, int N, int rows) {
  return default_round_rule(tuning, own, dtype, N, rows).kernel;
}

// The rows of a wide round one launch takes: KernelOptions::round_wide, 16 or kRoundWideRows.
int round_wide_rows(const Launch& L) { return opts(L).round_wide; }

namespace {
// The launcher of 17..kRoundWideRows rows of a wide round on a layer of this type; nullptr where the type has none
// or the split kernel that holds them is not compiled for the loaded code's architecture (a pruned build keeps it
// in an architecture's code where a table that this code runs names it, tables::bucket_runs: its instance
// elsewhere must not be launched).
RoundWideFn wide_launcher(int dtype) {
  return gemm_blocks_round_kernel_compiled(dtype, 3, kRoundWideRows) ? round_wide_ops(dtype) : nullptr;
}
}  // namespace

int round_parts(int rows, const Launch& L, RoundPart* parts) {
  const int take = rows <= 16 ? 16 : round_wide_rows(L);
  int n = 0;
  for (int r0 = 0; r0 < rows; r0 += take) parts[n++] = {r0, std::min(take, rows - r0)};
  return n;
}

void gemm_blocks_round_q8(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  if (rows <= 16) return round_q8(-1, -1, W, K, y, ldy, rows, accumulate, L);
  if (rows > FLYX_MAX_WIDE_ROWS) {
    std::fprintf(stderr, "flyx-cuda: a wide round on block weights takes up to %d rows (rows %d)\n",
                 FLYX_MAX_WIDE_ROWS, rows);
    std::abort();
  }
  // A wide round's rows, staged one after the other: a part of them a launch (round_parts), each on its own rows of
  // the scratch.  A part of more than 16 rows is the split kernel's, which reads the weights once for them; where it
  // does not run (the type's kernel not compiled for the loaded code's architecture, its block's shared memory, the
  // scratch's partial sums), 16 rows a launch by the rules.  A row's bits are those of a round of 1..16 rows either
  // way.
  RoundPart parts[kRoundParts16];
  const int n_parts = round_parts(rows, L, parts);
  const RoundWideFn wide = wide_launcher(W.dtype);
  auto part = [&](int r0, int n) {  // rows r0 .. r0 + n - 1; false: nothing run
    const Scratch from = round_rows_from(scratch(L), size_t(r0), K);
    Launch on = L;
    on.scratch = &from;
    float* yr = y + size_t(r0) * ldy;
    if (n > 16) return wide && wide(W, K, yr, ldy, n, accumulate, on);
    round_q8(-1, -1, W, K, yr, ldy, n, accumulate, on);
    return true;
  };
  for (int p = 0; p < n_parts; ++p)
    if (!part(parts[p].row0, parts[p].rows))
      for (int a = 0; a < parts[p].rows; a += 16) part(parts[p].row0 + a, std::min(16, parts[p].rows - a));
}

void gemm_blocks_round_q8_kernel(int kernel, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                                 const Launch& L) {
  round_q8(kernel, -1, W, K, y, ldy, rows, accumulate, L);
}

void gemm_blocks_round_q8_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                              const Launch& L) {
  round_q8(0, cfg, W, K, y, ldy, rows, accumulate, L);
}

bool gemm_blocks_round_warps_takes(int dtype) {
  return round_warps_legacy(dtype) || round_warps_k(dtype) || round_warps_iq_low(dtype) || round_warps_iq_high(dtype);
}

bool gemm_blocks_round_cfg_compiled(int dtype, int cfg) {
#if FLYX_TUNE_CANDIDATES
  (void)dtype, (void)cfg;
  return true;
#else
  const int arch = compiled_arch();
  const int di = tables::ggml_type_index(dtype);
  return arch > 0 && di >= 0 && cfg >= 0 && cfg < FLYX_BLOCKS_ROUND_COUNT &&
         (tables::kReachRoundDp4a[tables::arch_bucket(arch)][di] & (1u << cfg)) != 0;
#endif
}

bool gemm_blocks_round_glu_compiled(int dtype, int cfg) {
#if FLYX_TUNE_CANDIDATES
  (void)dtype, (void)cfg;
  return true;
#else
  const int arch = compiled_arch();
  const int di = tables::ggml_type_index(dtype);
  return arch > 0 && di >= 0 && cfg >= 0 && cfg < FLYX_BLOCKS_ROUND_COUNT &&
         (tables::kReachRoundGlu[tables::arch_bucket(arch)][di] & (1u << cfg)) != 0;
#endif
}

bool gemm_blocks_round_kernel_compiled(int dtype, int kernel, int rows) {
#if FLYX_TUNE_CANDIDATES
  (void)dtype;
  return rows <= 16 || (kernel == 3 && rows <= kRoundWideRows);
#else
  const int arch = compiled_arch();
  const int di = tables::ggml_type_index(dtype);
  if (arch <= 0 || di < 0) return false;
  const int b = tables::arch_bucket(arch);
  if (kernel == 0) {
    const unsigned m = tables::kReachRoundDp4a[b][di];
    for (int i = 0; i < FLYX_BLOCKS_ROUND_COUNT; ++i)
      if ((m & (1u << i)) && kRoundRows[i] >= rows) return true;
    return false;
  }
  const unsigned tc = tables::kReachRoundTc[b][di];
  // (a wide round's rows: the split kernel's slices)
  if (rows > 16) return kernel == 3 && rows <= kRoundWideRows && (tc & (1u << kRoundWideTcBit)) != 0;
  if (kernel == 6) return (tc & (1u << (rows <= 8 ? 8 : 9))) != 0;
  if (kernel == 7) {
    if (gemm_blocks_round_warps_takes(dtype)) return (tc & (1u << (rows <= 8 ? 10 : 11))) != 0;
    kernel = 3;
  }
  if (kernel == 5) {
    if (gemm_blocks_round_warps_takes(dtype)) return (tc & (1u << (rows <= 8 ? 6 : 7))) != 0;
    kernel = 3;
  }
  if (kernel == 4) return (tc & (1u << (rows <= 8 ? 5 : 4))) != 0;
  if (kernel == 3) return (tc & (1u << (rows <= 8 ? 3 : 4))) != 0;
  if (kernel == 2) return (tc & (1u << (rows <= 8 ? 2 : 1))) != 0;
  if (kernel == 1) return (tc & (1u << (rows <= 8 ? 0 : 1))) != 0;
  return false;
#endif
}

bool gemm_blocks_round_q8_stack_takes(const BlockMat* W, int n, int rows, const Launch& L) {
  RoundStackFn launch = nullptr;
  return stack_cfg(W, n, rows, L, &launch) >= 0;
}

void gemm_blocks_round_q8_stack(const BlockMat* W, int n, int K, float* y, int ldy, int rows, bool accumulate,
                                const Launch& L) {
  RoundStackFn launch = nullptr;
  const int cfg = stack_cfg(W, n, rows, L, &launch);
  if (cfg < 0 || K % 32 || !launch(cfg, W, K, y, ldy, rows, accumulate, L)) {
    std::fprintf(stderr, "flyx-cuda: a stack of %d runs that one round launch does not take (rows %d, K %d)\n", n,
                 rows, K);
    std::abort();
  }
}

bool gemm_blocks_round_glu_takes(const BlockMat* W, int n, int rows, int I, const Launch& L, int K) {
  // Single-row decode takes any dp4a GLU configuration (one part, not windowed). Multi-row rounds (2..kRoundGluRows)
  // fuse stacked gate|up (n == 1) only when a block covers all 64 group columns in one pass (NW * effC >= 64, e.g.
  // r2x4x0s16 / r8x0x0s16) and staged rows fit opt-in SMEM, preventing multi-pass (R=2..4, NW=8) regressions and
  // unstaged fallbacks while eliminating k_swiglu_vec4 + dead FP32 gate|up writes.
  if (!opts(L).round_glu || !L.scratch || n < 1 || n > 2 || rows < 1 || rows > kRoundGluRows || I % 64 ||
      size_t(rows) * size_t(I) > L.scratch->q8_glu_cap)
    return false;
  if (rows > 1 && n != 1) return false;
  // Fused RoundGlu launches one CTA per 32-output group (I / 32 CTAs total).  When that leaves SMs idle, unfused
  // gemm_presplit + swiglu_split launches more CTAs while preserving bit-identical K reduction order and 8-bit rows.
  if (I / 32 < device_sm_count()) return false;
  int columns = 0;
  for (int i = 0; i < n; ++i) {
    // a run after the first that could share a launch with the one before (gemm_blocks_staged_runs): none
    if (!W[i].q8 || (i > 0 && W[i].rows <= kStackNextColumns) || (n == 2 && W[i].rows != I)) return false;
    const tables::BlocksRoundRule& r = launch_round_rule(L, W[i].dtype, W[i].rows, rows);
    if (r.kernel != 0 || kRoundWindows[r.cfg] || kRoundParts[r.cfg] != 1 || kRoundRows[r.cfg] > kRoundGluRows ||
        rows > kRoundRows[r.cfg])
      return false;
    const bool glu_run = (n == 1) || (i == n - 1);
    if (glu_run) {
      if (!gemm_blocks_round_glu_compiled(W[i].dtype, r.cfg) || !round_glu_fits(W[i].dtype, r.cfg, K, rows > 1))
        return false;
    } else if (!gemm_blocks_round_cfg_compiled(W[i].dtype, r.cfg)) {
      return false;
    }
    columns += W[i].rows;
  }
  return columns == 2 * I;
}

namespace {

// The kernel one launch runs a group's runs on, by the rules for their type, the round's rows and their columns
// together: dp4a in a configuration not in windows (*kernel 0, *cfg), or the streams split among blocks (*kernel 3,
// or 4 with the columns in the MMA's first operand).  Where the rules name another tensor-core kernel, which a group
// does not have, the split kernel: its one launch beats a launch a run (an attention's 8600 Q8_0 columns on an RTX
// PRO 6000, whose rules take the rows in the MMA's first operand from 9 to 16 rows: 19-20 us against 37-42 us,
// `cuda_bench group Q8_0 2304 6528:0,24:0,1024:1,1024:2 9,12,16`).  false: no one launch (the runs not a group's,
// their type not compiled for groups, the rules dp4a in windows, or the kernel or dp4a configuration not compiled for
// the loaded code's architecture).
bool group_kernel(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, int* kernel,
                  int* cfg) {
  if (!L.scratch || L.glu || n < 1 || n > kRoundGroupRuns || inputs < 1 || inputs > kRoundGroupInputs || rows < 1 ||
      rows > FLYX_MAX_WIDE_ROWS || K % 32 || size_t(inputs) * rows * K > L.scratch->q8_round_cap)
    return false;
  int columns = 0;
  for (int i = 0; i < n; ++i) {
    const RoundGroupRun& r = runs[i];
    if (!r.W.q8 || r.W.dtype != runs[0].W.dtype || r.W.rows < 1 || r.input < 0 || r.input >= inputs || !r.y)
      return false;
    columns += r.W.rows;
  }
  const int dtype = runs[0].W.dtype;
  if (!round_group_ops(dtype)) return false;
  if (rows > 16) {  // a part of a wide round's rows: the split kernel's launch
    *kernel = 3;
    *cfg = -1;
    return rows <= kRoundWideRows && gemm_blocks_round_kernel_compiled(dtype, 3, rows);
  }
  const tables::BlocksRoundRule& rule = launch_round_rule(L, dtype, columns, rows);
  *cfg = rule.cfg;
  if (rule.kernel == 0) {
    *kernel = 0;
    return !kRoundWindows[rule.cfg] && gemm_blocks_round_cfg_compiled(dtype, rule.cfg);
  }
  *kernel = rule.kernel == 4 ? 4 : 3;
  return gemm_blocks_round_kernel_compiled(dtype, *kernel, rows);
}

void check_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows) {
  bool ok = n >= 1 && n <= kRoundGroupRuns && inputs >= 1 && inputs <= kRoundGroupInputs && rows >= 1 &&
            rows <= FLYX_MAX_WIDE_ROWS && K % 32 == 0;
  for (int i = 0; ok && i < n; ++i) ok = runs[i].W.q8 && runs[i].input >= 0 && runs[i].input < inputs && runs[i].y;
  if (ok) return;
  std::fprintf(stderr, "flyx-cuda: a group of round GEMMs takes 1..%d runs with inputs in 8 bits on 1..%d rows of "
                       "1..%d inputs, K %% 32 == 0 (%d runs, %d inputs, rows %d, K %d)\n", kRoundGroupRuns,
               FLYX_MAX_WIDE_ROWS, kRoundGroupInputs, n, inputs, rows, K);
  std::abort();
}

}  // namespace

bool gemm_blocks_round_group_compiled(int dtype) { return round_group_ops(dtype) != nullptr; }

bool gemm_blocks_round_group_takes(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L) {
  if (!L.scratch || rows < 1 || rows > FLYX_MAX_WIDE_ROWS || size_t(inputs) * rows * K > L.scratch->q8_round_cap)
    return false;
  RoundPart parts[kRoundParts16];
  const int n_parts = round_parts(rows, L, parts);
  for (int p = 0; p < n_parts; ++p) {
    int kernel = 0, cfg = -1;
    if (!group_kernel(runs, n, inputs, K, parts[p].rows, L, &kernel, &cfg)) return false;
  }
  return true;
}

void gemm_blocks_round_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L,
                             bool asked) {
  check_group(runs, n, inputs, K, rows);
  // A part of the rows a launch (1..16 rows: the one part), on the part's rows of every input.
  RoundPart parts[kRoundParts16];
  const int n_parts = round_parts(rows, L, parts);
  for (int p = 0; p < n_parts; ++p) {
    const RoundPart part = parts[p];
    const Scratch from = round_rows_from(scratch(L), size_t(inputs) * part.row0, K);
    Launch on = L;
    on.scratch = &from;
    RoundGroupRun mine[kRoundGroupRuns];
    for (int i = 0; i < n; ++i) {
      mine[i] = runs[i];
      mine[i].y += size_t(part.row0) * runs[i].ldy;
    }
    int kernel = 0, cfg = -1;
    if (group_kernel(mine, n, inputs, K, part.rows, on, &kernel, &cfg) &&
        round_group_ops(runs[0].W.dtype)(kernel, cfg, mine, n, inputs, K, part.rows, on, asked))
      continue;
    // A launch a run, on its input's rows (more than 16: 16 at a time).
    for (int i = 0; i < n; ++i)
      for (int a = 0; a < part.rows; a += 16) {
        const Scratch in = round_rows_from(group_input(from, mine[i].input, part.rows, K), size_t(a), K);
        Launch one = L;
        one.scratch = &in;
        round_q8(-1, -1, mine[i].W, K, mine[i].y + size_t(a) * mine[i].ldy, mine[i].ldy, std::min(16, part.rows - a),
                 false, one);
      }
  }
}

bool gemm_blocks_round_group_cfg(int cfg, const RoundGroupRun* runs, int n, int inputs, int K, int rows,
                                 const Launch& L, bool asked) {
  check_group(runs, n, inputs, K, rows);
  const RoundGroupFn launch = round_group_ops(runs[0].W.dtype);
  if (!launch || cfg < 0 || cfg >= FLYX_BLOCKS_ROUND_COUNT || rows > kRoundRows[cfg] || kRoundWindows[cfg] ||
      !gemm_blocks_round_cfg_compiled(runs[0].W.dtype, cfg))
    return false;
  for (int i = 1; i < n; ++i)
    if (runs[i].W.dtype != runs[0].W.dtype) return false;
  return launch(0, cfg, runs, n, inputs, K, rows, L, asked);
}

bool gemm_blocks_round_group_split(bool columns, const RoundGroupRun* runs, int n, int inputs, int K, int rows,
                                   const Launch& L, bool asked) {
  check_group(runs, n, inputs, K, rows);
  const RoundGroupFn launch = round_group_ops(runs[0].W.dtype);
  const int kernel = columns ? 4 : 3;
  if (!launch || (columns && rows > 8) || !gemm_blocks_round_kernel_compiled(runs[0].W.dtype, kernel, rows))
    return false;
  for (int i = 1; i < n; ++i)
    if (runs[i].W.dtype != runs[0].W.dtype) return false;
  return launch(kernel, -1, runs, n, inputs, K, rows, L, asked);
}

bool gemm_blocks_round_stack_compiled(const int* dtype, int n) {
  return n >= 2 && n <= 3 && round_stack_ops(dtype, n) != nullptr;
}

bool gemm_blocks_round_q8_stack_cfg(int cfg, const BlockMat* W, int n, int K, float* y, int ldy, int rows,
                                    bool accumulate, const Launch& L) {
  if (rows < 1 || rows > 16 || K % 32 || cfg < 0 || cfg >= FLYX_BLOCKS_ROUND_COUNT || rows > kRoundRows[cfg]) {
    std::fprintf(stderr, "flyx-cuda: a round on a stack takes 1..16 rows (at most the configuration's) and K %% 32 "
                         "== 0 (rows %d, K %d, configuration %d)\n", rows, K, cfg);
    std::abort();
  }
  int dtype[3] = {0, 0, 0};
  for (int i = 0; i < n && i < 3; ++i) dtype[i] = W[i].dtype;
  const RoundStackFn launch = n >= 2 && n <= 3 ? round_stack_ops(dtype, n) : nullptr;
  return launch && launch(cfg, W, K, y, ldy, rows, accumulate, L);
}

}  // namespace flyx::cuda
