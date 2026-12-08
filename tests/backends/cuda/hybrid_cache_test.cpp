// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid's take tables kept between loads, and what they are worth to a layer's rounds
// (backends/cuda/runtime/offload/hybrid_cache.h), without CUDA.
#include "backends/cuda/runtime/offload/hybrid_cache.h"
#include "backends/cuda/runtime/offload/expert_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using namespace flyx::cuda;

int main() {
  // The hybrid's take tables between loads (hybrid_cache.h): a file of this key and its shapes, whole, or nothing.
  std::vector<HybridTakeEntry> entries(2);
  entries[0].dtype = 16, entries[0].N = 2048, entries[0].K = 2560, entries[0].host = 59;
  entries[1].dtype = 29, entries[1].N = 2048, entries[1].K = 2560, entries[1].host = 59;
  for (int n = 0; n < kHybridTakeEntries; ++n) {
    entries[0].take[0].k[n] = uint8_t(std::min(n / 2, 4));
    entries[1].take[1].k[n] = uint8_t(n % 9);
    entries[0].value[0].save_us[n] = n / 2 ? 0.1f * float(n) : 0.f;
  }
  entries[0].value[0].measured = true;
  entries[0].value[0].idle_us = 4.3f;
  const std::string machine = "RTX 5070 Ti|ab12|0000:01:00|13000|AMD Ryzen 9 5950X|15|1|2000";
  const HybridCacheKernel kernel{true, -1, "rtx5070ti"};
  const uint64_t key = hybrid_cache_key(machine, kernel, entries);
  auto separate = entries;
  separate[0].separate = true;
  const uint64_t separate_key = hybrid_cache_key(machine, kernel, separate);
  std::vector<HybridTakeEntry> separate_back;
  check(separate_key != key && decode_hybrid_takes(encode_hybrid_takes(separate_key, separate), separate_key,
                                                &separate_back) && separate_back.size() == entries.size() &&
            separate_back[0].matches(entries[0].dtype, entries[0].N, entries[0].K, true) &&
            !separate_back[0].matches(entries[0].dtype, entries[0].N, entries[0].K, false) && !separate_back[1].separate,
        "hybrid take cache: separate gate/up must have a distinct key and round-trip its layout");
  const std::string text = encode_hybrid_takes(key, entries);
  std::vector<HybridTakeEntry> back;
  const bool round = decode_hybrid_takes(text, key, &back) && back.size() == 2 && back[0].host == 59 &&
                     back[1].dtype == 29 && std::equal(std::begin(back[0].take[0].k), std::end(back[0].take[0].k),
                                                       std::begin(entries[0].take[0].k)) &&
                     back[1].take[1].k[17] == 17 % 9 && back[0].value[0].measured && back[0].value[0].idle_us == 4.3f &&
                     std::abs(back[0].value[0].save_us[17] - 1.7f) < 1e-4f && back[0].value[0].save_us[1] == 0 &&
                     !back[0].value[1].measured && !back[1].value[0].measured;
  std::vector<HybridTakeEntry> untouched(1);
  std::string flipped = text;
  flipped[text.find("shape") + 8] ^= 1;  // a digit of the first shape's dtype
  std::string old_v3 = "flyx hybrid takes 3\n" + text.substr(text.find('\n') + 1);
  old_v3 = old_v3.substr(0, old_v3.rfind("sum "));
  char old_sum[32];
  std::snprintf(old_sum, sizeof(old_sum), "sum %016llx\n",
                static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, old_v3.data(), old_v3.size())));
  old_v3 += old_sum;
  const bool refused = !decode_hybrid_takes(text, key + 1, &untouched) && !decode_hybrid_takes(flipped, key, &untouched) &&
                       !decode_hybrid_takes(old_v3, key, &untouched) &&
                       !decode_hybrid_takes(text.substr(0, text.rfind("sum")), key, &untouched) &&
                       !decode_hybrid_takes("", key, &untouched) && untouched.size() == 1;
  const bool keyed = hybrid_cache_key("another machine", kernel, entries) != key &&
                     hybrid_cache_key(machine, kernel, {entries[0]}) != key &&
                     hybrid_cache_key(machine, {false, -1, "rtx5070ti"}, entries) != key &&
                     hybrid_cache_key(machine, {true, 0, "rtx5070ti"}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, "rtx4090"}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, "rtx5070ti", 2, -1}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, "rtx5070ti", -1, 0}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, "rtx5070ti", -1, -1}, entries) == key &&
                     hybrid_cache_key(machine, {true, -1, ""}, entries) ==
                         hybrid_cache_key(machine, {true, -1, "defaults"}, entries) &&
                     hybrid_cache_key(machine, {true, -1, "defaults"}, entries) != key;
  check(round && refused && keyed && hybrid_cache_folder("0").empty() &&
            hybrid_cache_folder("/tmp/x") == std::filesystem::path("/tmp/x"),
        "hybrid take cache: the text round-trips; another key, kernel config, changed byte or missing checksum is refused");
  const auto folder = std::filesystem::temp_directory_path() / "flyx_hybrid_cache_test";
  std::filesystem::remove_all(folder);
  const auto file = hybrid_cache_file(folder, key);
  std::vector<HybridTakeEntry> loaded;
  check(!load_hybrid_takes(file, key, &loaded) && save_hybrid_takes(file, key, entries) &&
            load_hybrid_takes(file, key, &loaded) && loaded.size() == 2 && save_hybrid_takes(file, key, entries) &&
            !std::filesystem::exists(std::filesystem::path(file.string() + ".tmp")),
        "hybrid take cache: none before, kept and read back, rewritten in place without its temporary");
  std::filesystem::remove_all(folder);

  // Whether a layer's rounds take the hybrid's kernels (hybrid_visit_gain): a visit's expected saving with them, its
  // routes on host experts as often as the layer's go there, the measured saving where the take hands some and the
  // kernels' cost where it hands none.  One row of 8 routes, the table handing 1 from 3 candidates on (13 us saved) and
  // the kernels 4 us: at a host share of 0.15 (P(n >= 3) = 0.105) the visit loses 2.2 us, at 0.5 (0.855) it saves 10.5.
  HybridTake from3;
  HybridValue v;
  v.measured = true, v.idle_us = 4;
  for (int n = 3; n < kHybridTakeEntries; ++n) from3.k[n] = 1, v.save_us[n] = 13;
  const double rare = hybrid_visit_gain(from3, v, 8, 0.15), often = hybrid_visit_gain(from3, v, 8, 0.5);
  const double none = hybrid_visit_gain(from3, v, 8, 0), all = hybrid_visit_gain(from3, v, 8, 1);
  check(std::abs(rare - (0.10522 * 13 - 0.89478 * 4)) < 1e-3 && std::abs(often - (0.85547 * 13 - 0.14453 * 4)) < 1e-3 &&
            none == -4 && all == 13 && hybrid_visit_gain(from3, HybridValue{}, 8, 0.15) > 0,
        "hybrid_visit_gain: a binomial visit's saving with the kernels, against their cost where none is handed");
  return flyx::test::finish("hybrid_cache_test");
}
