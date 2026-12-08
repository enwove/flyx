// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' measured take tables kept between loads on this machine (option expert_hybrid_cache), as
// the decode profile keeps routes: the file a machine and model's key names, its text, and where it is.  A load that
// finds its tables there skips their calibration (5 to 6 s); one that finds none, or a file of another key, version or
// a broken checksum, measures them as before and writes the file.  Nothing here touches the device.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"

namespace flyx::cuda {

// What a row class's table is worth, measured beside it: by candidate count, the time a visit saves with the table's
// take handed to the CPU (us; 0 where the table hands none), and what the hybrid's kernels cost a visit that hands
// none (idle_us).  Unmeasured (a share): the kernels stay in every round the table hands some in.
struct HybridValue {
  bool measured = false;
  float idle_us = 0;
  float save_us[kHybridTakeEntries] = {};
};
// A visit's expected saving (us) with the hybrid's kernels in its round, against without: its `pairs` routes each on a
// host expert with probability host_share (the layer's host share of its routes), the measured saving where the take
// hands some, the kernels' cost where it hands none.  Unmeasured: +1.
double hybrid_visit_gain(const HybridTake& take, const HybridValue& value, int pairs, double host_share);

// A gate|up shape the CPU computes, its layer's host experts at calibration, and its tables and their values (rounds
// of fewer than kHybridTakeWideRows rows, and of more).
struct HybridTakeEntry {
  int dtype = 0, N = 0, K = 0, host = 0;
  bool separate = false;
  HybridTake take[2];
  HybridValue value[2];
  bool matches(int type, int n, int k, bool split) const {
    return dtype == type && N == n && K == k && separate == split;
  }
};

// Kernel dispatch knobs that affect calibrate_take's round timings: fused vs unfused round GEMM, moe_dp4a override, the
// active GEMM tuning table name (empty or "defaults" for built-in defaults), and the options moe_expert_tasks and
// moe_expert_spread where they override that table's rules (-1: the table's).
struct HybridCacheKernel {
  bool fusion = true;
  int moe_dp4a = -1;
  std::string tuning;
  int moe_expert_tasks = -1, moe_expert_spread = -1;
};

// "0": none; "auto": the cache's own folder (beside the decode profiles); else that folder.
std::filesystem::path hybrid_cache_folder(const std::string& option);
// The key: the machine's identity (the GPU, its PCI slot and driver, the CPU and the workers it runs; the caller's
// text), the kernel configuration (fusion, moe_dp4a, active tuning table, the whole-expert options that override it)
// and the shapes the model's layers calibrate.
uint64_t hybrid_cache_key(const std::string& machine, const HybridCacheKernel& kernel,
                          const std::vector<HybridTakeEntry>& shapes);
std::filesystem::path hybrid_cache_file(const std::filesystem::path& folder, uint64_t key);
// The text: a version line, the key, a line a shape, a checksum.  decode: false, and *out as it was, unless the text is
// a whole file of this key.
std::string encode_hybrid_takes(uint64_t key, const std::vector<HybridTakeEntry>& entries);
bool decode_hybrid_takes(const std::string& text, uint64_t key, std::vector<HybridTakeEntry>* out);
bool load_hybrid_takes(const std::filesystem::path& file, uint64_t key, std::vector<HybridTakeEntry>* out);
// Written beside, then renamed over the file, so a reader never sees half of one; false where it could not.
bool save_hybrid_takes(const std::filesystem::path& file, uint64_t key, const std::vector<HybridTakeEntry>& entries);

}  // namespace flyx::cuda
