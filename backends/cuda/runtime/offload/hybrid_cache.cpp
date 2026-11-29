// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_cache.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <system_error>

#include "backends/cuda/runtime/offload/expert_profile.h"

namespace flyx::cuda {
namespace {
// The calibration's method as well as the file's: 2 measures takes up to kHybridMaxJobs (1 up to 4), so tables 1
// measured are measured again.
constexpr unsigned kVersion = 2;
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
}  // namespace

std::filesystem::path hybrid_cache_folder(const std::string& option) {
  if (option == "0") return {};
  if (option != "auto") return std::filesystem::path(std::u8string(option.begin(), option.end()));
  const auto profiles = expert_profile_folder("auto");
  return profiles.empty() ? std::filesystem::path() : profiles.parent_path() / "hybrid_takes";
}

uint64_t hybrid_cache_key(const std::string& machine, const std::vector<HybridTakeEntry>& shapes) {
  uint64_t h = fingerprint_bytes(kFingerprintSeed, machine.data(), machine.size());
  for (const auto& e : shapes) {
    const int64_t words[] = {e.dtype, e.N, e.K, e.host};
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
    s << "shape " << e.dtype << ' ' << e.N << ' ' << e.K << ' ' << e.host << ' ' << hex_take(e.take[0]) << ' '
      << hex_take(e.take[1]) << '\n';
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
    std::string word, one, wide;
    HybridTakeEntry e;
    if (!(f >> word >> e.dtype >> e.N >> e.K >> e.host >> one >> wide) || word != "shape" ||
        !unhex_take(one, &e.take[0]) || !unhex_take(wide, &e.take[1]))
      return false;
    entries.push_back(e);
  }
  *out = std::move(entries);
  return true;
}

bool load_hybrid_takes(const std::filesystem::path& file, uint64_t key, std::vector<HybridTakeEntry>* out) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return false;
  std::ostringstream s;
  s << in.rdbuf();
  return decode_hybrid_takes(s.str(), key, out);
}

bool save_hybrid_takes(const std::filesystem::path& file, uint64_t key, const std::vector<HybridTakeEntry>& entries) {
  std::error_code ec;
  std::filesystem::create_directories(file.parent_path(), ec);
  auto temp = file;
  temp += ".tmp";
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << encode_hybrid_takes(key, entries);
    if (!out) return false;
  }
  std::filesystem::rename(temp, file, ec);
  if (ec) std::filesystem::remove(temp, ec);
  return !ec;
}

}  // namespace flyx::cuda
