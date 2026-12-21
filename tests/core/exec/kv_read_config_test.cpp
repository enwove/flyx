// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a load's sessions read their K/V (core/exec/kv_read_config.h): --kv-method auto's switch, the one the open locks
// and the planner's floor under it, and what the planner is told to force:
//   - auto with no switch (no --kv-gpu where K/V may take host memory, no strata_from) has none inside any context: the
//     open locks INT32_MAX, the indexer is never read (min_read_ctx INT32_MAX), the choice the planner's;
//   - --kv-gpu N with host memory for K/V sets the switch at N, --kv-ram 0 keeps it past every context;
//   - an explicit strata_from sets it (FLYX_STRATA_AT_ZERO: position 0), and inside the context forces the copy; one at
//     or past the context forces nothing and floors the planner past the context;
//   - --kv-method strata forces the copy with no floor; no indexer (exact, draft trees) forces exact.
// No backend.
#include "core/exec/kv_read_config.h"

#include <climits>
#include <optional>

#include "core/interfaces/kv_indexer.h"
#include "tests/common/check.h"

using flyx::exec::KvReadConfig;
using flyx::interfaces::KvIndexerSpec;
using flyx::test::check;

namespace {

constexpr int kCtx = 32768;

KvReadConfig auto_config(int gpu, int64_t ram, int strata_from) {
  KvReadConfig c;
  c.gpu = gpu;
  c.ram = ram;
  c.method = FLYX_KV_AUTO;
  c.method_arg = 2;
  c.strata_from = strata_from;
  c.take_indexer(KvIndexerSpec::pair_indexer("strata-2bit", 2));
  return c;
}

void auto_without_switch() {
  const KvReadConfig c = auto_config(/*gpu=*/-1, /*ram=*/-1, FLYX_STRATA_INHERIT);
  check(c.open_auto_from() == INT32_MAX, "auto, no --kv-gpu: the open locks no switch");
  check(c.auto_switch() == INT32_MAX, "auto, no switch: none inside any context");
  check(c.indexer && c.indexer->min_read_ctx == INT32_MAX, "auto, no switch: the planner never reads the copy");
  check(c.indexer && c.indexer->min_quality_ctx == 4096, "auto: the indexer's quality floor stays its own");
  check(c.force_indexed(kCtx) == std::nullopt, "auto, no switch: the planner chooses (exact or hosted K/V)");
  const flyx_seq_layout sl = c.layout(kCtx);
  check(sl.method == FLYX_KV_AUTO && sl.strata_from == 0, "auto, no switch: the layout inherits the open's switch");
}

void auto_with_kv_gpu() {
  const KvReadConfig c = auto_config(/*gpu=*/8192, /*ram=*/-1, FLYX_STRATA_INHERIT);
  check(c.open_auto_from() == 8192 && c.auto_switch() == 8192, "auto, --kv-gpu 8192 with host K/V: the switch at 8192");
  check(c.indexer && c.indexer->min_read_ctx == 8192, "auto, --kv-gpu 8192: the planner reads no copy below it");
  check(c.force_indexed(kCtx) == std::nullopt, "auto, --kv-gpu: nothing forced");
  check(c.layout(kCtx).device_positions == 8192, "auto, --kv-gpu: the layout's device positions");
  const KvReadConfig ram0 = auto_config(8192, /*ram=*/0, FLYX_STRATA_INHERIT);
  check(ram0.open_auto_from() == INT32_MAX && ram0.indexer->min_read_ctx == INT32_MAX,
        "auto, --kv-gpu 8192 --kv-ram 0: every position on the GPU, no switch");
}

void auto_with_explicit_switch() {
  const KvReadConfig inside = auto_config(-1, -1, /*strata_from=*/4096);
  check(inside.auto_switch() == 4096 && inside.indexer->min_read_ctx == 4096, "auto, strata_from=4096: the switch");
  check(inside.force_indexed(kCtx) == std::optional<bool>(true), "auto, a switch inside the context: the copy forced");
  check(inside.layout(kCtx).strata_from == 4096, "auto, strata_from=4096: the layout's switch");
  const KvReadConfig zero = auto_config(-1, -1, FLYX_STRATA_AT_ZERO);
  check(zero.auto_switch() == 0 && zero.indexer->min_read_ctx == 0, "auto, strata_from=0: the switch at position 0");
  check(zero.force_indexed(kCtx) == std::optional<bool>(true), "auto, strata_from=0: the copy forced");
  const KvReadConfig past = auto_config(-1, -1, /*strata_from=*/1 << 20);
  check(past.auto_switch() == (1 << 20) && past.indexer->min_read_ctx == (1 << 20),
        "auto, a switch past the context: the planner never reads the copy");
  check(past.force_indexed(kCtx) == std::nullopt, "auto, a switch past the context forces nothing");
  check(past.force_indexed(1 << 21) == std::optional<bool>(true), "the same switch inside a longer load: forced");
  // The user's switch wins over --kv-gpu's, as take_method's does.
  const KvReadConfig both = auto_config(/*gpu=*/8192, -1, /*strata_from=*/16384);
  check(both.open_auto_from() == 8192 && both.auto_switch() == 16384, "auto: strata_from wins over --kv-gpu");
}

// The load splits the caches itself (--auto): the switch is where the GPU's part ends, whatever the open locked.
void auto_split_by_the_load() {
  KvReadConfig c = auto_config(/*gpu=*/-1, /*ram=*/-1, FLYX_STRATA_INHERIT);
  c.split_at(12288);
  const flyx_seq_layout sl = c.layout(kCtx);
  check(sl.device_positions == 12288 && sl.strata_from == 12288, "split at 12288: the GPU's part and the switch");
  check(c.indexer->min_read_ctx == 12288, "split at 12288: the planner reads no copy below it");
  check(c.force_indexed(kCtx) == true, "split at 12288: past it a round reads the copy");
  check(c.layout(8192).device_positions == 8192 && c.layout(8192).strata_from == 8192,
        "a session inside the GPU's part: exact, no switch inside it");
}

void strata_and_exact() {
  KvReadConfig strata;
  strata.method = FLYX_KV_STRATA;
  strata.method_arg = 2;
  strata.take_indexer(KvIndexerSpec::pair_indexer("strata-2bit", 2));
  check(strata.indexer && strata.indexer->min_read_ctx == 0, "strata: no floor, the copy from position 0");
  check(strata.force_indexed(kCtx) == std::optional<bool>(true), "strata: the copy forced");
  KvReadConfig exact;
  check(!exact.indexer && exact.force_indexed(kCtx) == std::optional<bool>(false), "exact: no indexer, exact forced");
  check(exact.layout(kCtx).strata_from == kCtx, "exact: the layout's switch past every position");
}

}  // namespace

int main() {
  auto_without_switch();
  auto_with_kv_gpu();
  auto_with_explicit_switch();
  auto_split_by_the_load();
  strata_and_exact();
  return flyx::test::finish("kv_read_config_test");
}
