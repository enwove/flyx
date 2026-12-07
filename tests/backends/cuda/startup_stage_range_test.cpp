// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Focused unit test for StageRangeWriter's 24-slot ABI 90 capacity guard in startup_query_switches().
#include <cstdio>
#include <string>

#include "backends/cuda/runtime/stage_range_writer.h"
#include "tests/common/check.h"

using flyx::cuda::StageRangeWriter;
using flyx::test::check;

int main() {
  // 1. Exact capacity (24 distinct entries) plus duplicate pushes from subsequent layers must succeed.
  {
    flyx_startup_switch_info info{};
    StageRangeWriter writer(&info);
    for (int i = 0; i < StageRangeWriter::kCapacity; ++i) {
      const std::string sid = "stage_" + std::to_string(i);
      const std::string kname = "kernel_" + std::to_string(i);
      check(writer.push(sid.c_str(), kname.c_str(), 1, i + 1), "push within capacity succeeds");
    }
    check(info.n_stage_ranges == 24, "exactly 24 stage ranges recorded");
    check(!writer.overflowed(), "no overflow at exact 24/24 capacity");
    check(writer.overflow_error().empty(), "no overflow error message at 24/24");

    // Repeated layers pushing identical entries at 24/24 must deduplicate cleanly without overflow.
    check(writer.push("stage_0", "kernel_0", 1, 1), "duplicate first entry at capacity succeeds");
    check(writer.push("stage_23", "kernel_23", 1, 24), "duplicate last entry at capacity succeeds");
    check(info.n_stage_ranges == 24, "count stays at 24 after duplicates");
    check(!writer.overflowed(), "duplicates at 24/24 do not trigger overflow");
  }

  // 2. Pushing a 25th distinct entry (e.g., attn_o) triggers a loud error naming stage, kernel, and count.
  {
    flyx_startup_switch_info info{};
    StageRangeWriter writer(&info);
    for (int i = 0; i < 24; ++i) {
      const std::string sid = "stage_" + std::to_string(i);
      const std::string kname = "kernel_" + std::to_string(i);
      check(writer.push(sid.c_str(), kname.c_str(), 1, i + 1), "fill 24 slots");
    }
    check(!writer.push("attn_o", "cuda_attn_o", 1, 2147483647), "25th distinct range fails push");
    check(writer.overflowed(), "overflow flag set on 25th distinct range");
    check(info.n_stage_ranges == 24, "ABI 90 array never exceeds 24 entries");
    check(writer.total_distinct() == 25, "distinct count reports 25");

    // Repeated layers pushing the same overflowed entry must not inflate the distinct count.
    check(!writer.push("attn_o", "cuda_attn_o", 1, 2147483647), "duplicate overflowed range still returns false");
    check(writer.total_distinct() == 25, "duplicate overflowed range does not inflate distinct count");

    const std::string err = writer.overflow_error();
    check(err.find("25/24") != std::string::npos, "overflow error includes 25/24 count: " + err);
    check(err.find("attn_o") != std::string::npos, "overflow error names dropped stage attn_o: " + err);
    check(err.find("cuda_attn_o") != std::string::npos, "overflow error names dropped kernel cuda_attn_o: " + err);

    // A 26th distinct entry increments the count while preserving the first dropped stage in the message.
    check(!writer.push("ple", "cuda_ple", 1, 2147483647), "26th distinct range fails push");
    check(writer.total_distinct() == 26, "distinct count reports 26");
    const std::string err2 = writer.overflow_error();
    check(err2.find("26/24") != std::string::npos, "overflow error includes 26/24 count: " + err2);
    check(err2.find("attn_o") != std::string::npos, "overflow error preserves first dropped stage: " + err2);
  }

  return flyx::test::finish("startup_stage_range_test");
}
