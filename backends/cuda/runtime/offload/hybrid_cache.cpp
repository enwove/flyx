// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_cache.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <system_error>

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "core/interfaces/atomic_file.h"

namespace flyx::cuda {
namespace {
// The calibration's method as well as the file's: 2 measures takes up to kHybridMaxJobs (1 up to 4) and keeps what
// each saves and the kernels' idle cost; 3 distinguishes separate and stacked gate/up; 4 versions the restored 9-type
// fast integer/float worker kernels under ColdWorkExecutor.
constexpr unsigned kVersion = 4;
constexpr const char* kMagic = "flyx hybrid takes";

std::string hex_take(const HybridTake& t) {
  static const char* digits = "0123456789abcdef";
  std::string s;
  for (uint8_t k : t.k) s += digits[k >> 4], s += digits[k & 15];
  return s;
}

bool unhex_take(const std::string& s, HybridTake* t) {
  if (s.size() != 2 * kHybridTakeEntries) return false;
  auto nibble = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
  for (int i = 0; i < kHybridTakeEntries; ++i) {
    const int hi = nibble(s[size_t(2 * i)]), lo = nibble(s[size_t(2 * i + 1)]);
    if (hi < 0 || lo < 0) return false;
    t->k[i] = uint8_t(hi * 16 + lo);
  }
  return true;
}
// A value's times in tenths of a microsecond: the idle cost, then 4 hex digits a count; "-" unmeasured.
std::string encode_value(const HybridValue& v) {
  if (!v.measured) return "-";
  auto tenths = [](float us) { return unsigned(us <= 0 ? 0 : us >= 6553.5f ? 65535 : int(us * 10 + 0.5f)); };
  char buf[8];
  std::string s = std::to_string(tenths(v.idle_us)) + ":";
  for (float us : v.save_us) {
    std::snprintf(buf, sizeof(buf), "%04x", tenths(us));
    s += buf;
  }
  return s;
}

bool decode_value(const std::string& s, HybridValue* v) {
  *v = HybridValue{};
  if (s == "-") return true;
  const size_t colon = s.find(':');
  if (colon == std::string::npos || colon == 0 || colon > 5 || s.size() != colon + 1 + 4 * size_t(kHybridTakeEntries))
    return false;
  unsigned idle = 0;
  for (size_t i = 0; i < colon; ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
    idle = idle * 10 + unsigned(s[i] - '0');
  }
  if (idle > 65535) return false;
  v->idle_us = float(idle) / 10;
  for (int n = 0; n < kHybridTakeEntries; ++n) {
    unsigned t = 0;
    for (size_t i = 0; i < 4; ++i) {
      const char c = s[colon + 1 + 4 * size_t(n) + i];
      const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
      if (d < 0) return false;
      t = t * 16 + unsigned(d);
    }
    v->save_us[n] = float(t) / 10;
  }
  v->measured = true;
  return true;
}
}  // namespace

double hybrid_visit_gain(const HybridTake& take, const HybridValue& value, int pairs, double host_share) {
  if (!value.measured) return 1;
  const double p = host_share < 0 ? 0 : host_share > 1 ? 1 : host_share;
  pairs = pairs < 0 ? 0 : pairs;
  // The binomial's terms from n = 0: (1 - p)^pairs, then each from the one before (p = 1: all at n = pairs).
  double gain = 0, mass = p < 1 ? std::pow(1 - p, pairs) : 0;
  for (int n = 0; n <= pairs; ++n) {
    if (p >= 1) mass = n == pairs;
    const int at = n < kHybridTakeEntries ? n : kHybridTakeEntries - 1;
    gain += mass * (hybrid_take(n, take) > 0 ? double(value.save_us[at]) : -double(value.idle_us));
    if (p < 1) mass *= double(pairs - n) / double(n + 1) * p / (1 - p);
  }
  return gain;
}

std::filesystem::path hybrid_cache_folder(const std::string& option) {
  if (option == "0") return {};
  if (option != "auto") return std::filesystem::path(std::u8string(option.begin(), option.end()));
  const auto profiles = expert_profile_folder("auto");
  return profiles.empty() ? std::filesystem::path() : profiles.parent_path() / "hybrid_takes";
}

uint64_t hybrid_cache_key(const std::string& machine, const HybridCacheKernel& kernel,
                          const std::vector<HybridTakeEntry>& shapes) {
  uint64_t h = fingerprint_bytes(kFingerprintSeed, machine.data(), machine.size());
  const std::string tuning = kernel.tuning.empty() ? "defaults" : kernel.tuning;
  const int64_t kwords[] = {kernel.fusion ? 1 : 0, kernel.moe_dp4a, int64_t(tuning.size())};
  h = fingerprint_bytes(h, kwords, sizeof(kwords));
  h = fingerprint_bytes(h, tuning.data(), tuning.size());
  if (kernel.moe_expert_tasks >= 0 || kernel.moe_expert_spread >= 0) {  // the options in place of the table's rules
    const int64_t whole[] = {kernel.moe_expert_tasks, kernel.moe_expert_spread};
    h = fingerprint_bytes(h, whole, sizeof(whole));
  }
  for (const auto& e : shapes) {
    const int64_t words[] = {e.dtype, e.N, e.K, e.host, e.separate};
    h = fingerprint_bytes(h, words, sizeof(words));
  }
  return h;
}

std::filesystem::path hybrid_cache_file(const std::filesystem::path& folder, uint64_t key) {
  char name[40];
  std::snprintf(name, sizeof(name), "v%u-%016llx.txt", kVersion, static_cast<unsigned long long>(key));
  return folder / name;
}

std::string encode_hybrid_takes(uint64_t key, const std::vector<HybridTakeEntry>& entries) {
  std::ostringstream s;
  char line[64];
  std::snprintf(line, sizeof(line), "%s %u\nkey %016llx\n", kMagic, kVersion, static_cast<unsigned long long>(key));
  s << line;
  for (const auto& e : entries)
    s << "shape " << e.dtype << ' ' << e.N << ' ' << e.K << ' ' << e.host << ' ' << e.separate << ' '
      << hex_take(e.take[0]) << ' ' << hex_take(e.take[1]) << ' ' << encode_value(e.value[0]) << ' '
      << encode_value(e.value[1]) << '\n';
  const std::string body = s.str();
  std::snprintf(line, sizeof(line), "sum %016llx\n",
                static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, body.data(), body.size())));
  return body + line;
}

bool decode_hybrid_takes(const std::string& text, uint64_t key, std::vector<HybridTakeEntry>* out) {
  const size_t sum_at = text.rfind("sum ");
  if (sum_at == std::string::npos || (sum_at && text[sum_at - 1] != '\n')) return false;
  unsigned long long sum = 0;
  if (std::sscanf(text.c_str() + sum_at, "sum %llx", &sum) != 1 ||
      sum != fingerprint_bytes(kFingerprintSeed, text.data(), sum_at))
    return false;
  std::istringstream lines(text.substr(0, sum_at));
  std::string line;
  unsigned version = 0;
  unsigned long long file_key = 0;
  if (!std::getline(lines, line) || line.rfind(kMagic, 0) != 0 ||
      std::sscanf(line.c_str() + std::strlen(kMagic), " %u", &version) != 1 || version != kVersion)
    return false;
  if (!std::getline(lines, line) || std::sscanf(line.c_str(), "key %llx", &file_key) != 1 || file_key != key)
    return false;
  std::vector<HybridTakeEntry> entries;
  while (std::getline(lines, line)) {
    std::istringstream f(line);
    std::string word, one, wide, one_value, wide_value, rest;
    HybridTakeEntry e;
    if (!(f >> word >> e.dtype >> e.N >> e.K >> e.host >> e.separate >> one >> wide >> one_value >> wide_value) ||
        (f >> rest) ||
        word != "shape" || !unhex_take(one, &e.take[0]) || !unhex_take(wide, &e.take[1]) ||
        !decode_value(one_value, &e.value[0]) || !decode_value(wide_value, &e.value[1]))
      return false;
    entries.push_back(e);
  }
  *out = std::move(entries);
  return true;
}

bool load_hybrid_takes(const std::filesystem::path& file, uint64_t key, std::vector<HybridTakeEntry>* out) {
  const auto text = interfaces::read_small_file(file, 64u << 10);
  return text ? decode_hybrid_takes(*text, key, out) : false;
}

bool save_hybrid_takes(const std::filesystem::path& file, uint64_t key, const std::vector<HybridTakeEntry>& entries) {
  return interfaces::write_file_atomic(file, encode_hybrid_takes(key, entries));
}

}  // namespace flyx::cuda
