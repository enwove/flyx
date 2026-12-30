// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Atomic whole-file replacement and bounded reads for small cache records shared by core and backends:
// stages bytes in a unique exclusively created sibling file, checks write, flush, and close,
// renames over the target (with bounded Windows sharing-violation retry), and removes the staging
// file on any failure.  Also the record both keep of the rates they measured on this machine (kept_rate_readings).
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <istream>
#include <locale>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace flyx::interfaces {

// Reads a small binary/text payload from `in`, rejecting empty streams, streams larger than
// `max_bytes` (without buffering past `max_bytes + 1`), or stream I/O errors (`in.bad()`). Never throws.
// Reads in 64 KiB chunks, so a small payload costs its own size, not `max_bytes`.
inline std::optional<std::string> read_small_stream(std::istream& in, size_t max_bytes) noexcept {
  if (!in || max_bytes == 0 || max_bytes == SIZE_MAX) return std::nullopt;
  try {
    constexpr size_t kChunk = size_t(64) << 10;
    std::string text;
    for (;;) {
      const size_t at = text.size(), want = std::min(kChunk, max_bytes + 1 - at);
      text.resize(at + want);
      in.read(text.data() + at, std::streamsize(want));
      if (in.bad()) return std::nullopt;
      text.resize(at + size_t(in.gcount()));
      if (text.size() > max_bytes) return std::nullopt;
      if (text.size() < at + want) break;  // the end
    }
    if (text.empty()) return std::nullopt;
    return text;
  } catch (...) {
    return std::nullopt;
  }
}

// Reads a small binary/text cache file, rejecting empty files, files larger than `max_bytes`
// without buffering past `max_bytes + 1`, or I/O errors (`in.bad()`). Never throws.
inline std::optional<std::string> read_small_file(const std::filesystem::path& path, size_t max_bytes) noexcept {
  if (path.empty() || max_bytes == 0) return std::nullopt;
  try {
    std::ifstream in(path, std::ios::binary);
    return read_small_stream(in, max_bytes);
  } catch (...) {
    return std::nullopt;
  }
}

// Writes `content` to `target` atomically via a unique exclusively created sibling file.
// Creates missing parent directories, preserves native wide paths on Windows via
// std::filesystem::path::operator+=, retries transient Windows sharing violations on rename,
// never throws, and removes the temp file on failure.
inline bool write_file_atomic(const std::filesystem::path& target, std::string_view content) noexcept {
  if (target.empty()) return false;
  try {
    std::error_code ec;
    const auto parent = target.parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent, ec);
      if (ec) return false;
    }
    struct Staging {
      std::filesystem::path path;
      std::FILE* f = nullptr;
      bool placed = false;
      ~Staging() {
        if (f) std::fclose(f);
        std::error_code ignored;
        if (!path.empty() && !placed) std::filesystem::remove(path, ignored);
      }
    };
    Staging staging;
    std::random_device rd;
    static std::atomic<uint32_t> seq{0};
    for (int attempt = 0; attempt < 16 && !staging.f; ++attempt) {
      char suffix[32];
      const uint32_t hi = uint32_t(rd());
      const uint32_t lo = uint32_t(rd()) ^ seq.fetch_add(1, std::memory_order_relaxed);
      std::snprintf(suffix, sizeof(suffix), ".%08x%08x.tmp", unsigned(hi), unsigned(lo));
      std::filesystem::path p = target;
      p += suffix;
      errno = 0;
#ifdef _WIN32
      std::FILE* f = _wfopen(p.c_str(), L"wbx");
#else
      std::FILE* f = std::fopen(p.c_str(), "wbx");
#endif
      if (f) {
        staging.f = f;
        staging.path = std::move(p);
      } else if (errno != EEXIST) {
        return false;
      }
    }
    if (!staging.f) return false;
    std::FILE* f = staging.f;
    const bool wrote =
        (content.empty() || std::fwrite(content.data(), 1, content.size(), f) == content.size()) &&
        std::fflush(f) == 0;
    staging.f = nullptr;
    const bool closed = std::fclose(f) == 0;
    if (!wrote || !closed) return false;
#ifdef _WIN32
    // On Windows, a concurrent reader holding `target` open without FILE_SHARE_DELETE causes MoveFileExW
    // (std::filesystem::rename) to fail transiently with ERROR_ACCESS_DENIED (5) or ERROR_SHARING_VIOLATION (32).
    // Retry a bounded number of times with short exponential backoff; fail immediately if `target` is a directory.
    for (int retry = 0;; ++retry) {
      ec.clear();
      std::filesystem::rename(staging.path, target, ec);
      if (!ec) break;
      std::error_code dir_ec;
      if (std::filesystem::is_directory(target, dir_ec)) return false;
      const int code = ec.value();
      const bool transient = code == 5 /*ERROR_ACCESS_DENIED*/ || code == 32 /*ERROR_SHARING_VIOLATION*/;
      if (!transient || retry >= 8) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1 << std::min(retry, 4)));
    }
#else
    std::filesystem::rename(staging.path, target, ec);
    if (ec) return false;
#endif
    staging.placed = true;
    return true;
  } catch (...) {
    return false;
  }
}

// One measurement of this machine: when it was taken (seconds since 1970) and the rates it read, 0 where it read none.
struct RateReading {
  int64_t taken = 0;
  std::vector<double> rates;
};

// Whatever else runs while a rate is measured only lowers it, so no one reading is believed for good: each use of a
// file adds one until it holds kFirstRateReadings, later uses one a day, and the best of the last kKeptRateReadings is
// the rate.  A machine that did become slower is believed once its older readings are dropped.
inline constexpr size_t kFirstRateReadings = 4, kKeptRateReadings = 8;
inline constexpr int64_t kRateReadingAge = 24 * 60 * 60;

// A record's readings, the oldest first: a line "flyx rates 1 <key>", then one a reading, its time and its `n` rates.
// None of any other text.
inline std::vector<RateReading> parse_rate_readings(const std::string& text, uint64_t key, size_t n) {
  if (text.empty() || text.back() != '\n') return {};
  std::istringstream lines(text);
  std::string line, magic, what;
  std::vector<RateReading> out;
  for (bool first = true; std::getline(lines, line); first = false) {
    std::istringstream in(line);
    in.imbue(std::locale::classic());
    if (first) {
      int version = 0;
      uint64_t of = 0;
      if (!(in >> magic >> what >> version >> std::hex >> of) || magic != "flyx" || what != "rates" || version != 1 ||
          of != key || !(in >> std::ws).eof())
        return {};
      continue;
    }
    RateReading r;
    r.rates.resize(n);
    if (!(in >> r.taken)) return {};
    for (double& rate : r.rates)
      if (!(in >> rate) || !std::isfinite(rate) || rate < 0) return {};
    if (!(in >> std::ws).eof()) return {};
    out.push_back(std::move(r));
  }
  return out;
}

inline std::string format_rate_readings(const std::vector<RateReading>& readings, uint64_t key) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "flyx rates 1 " << std::hex << key << std::dec << std::setprecision(9) << '\n';
  for (const RateReading& r : readings) {
    out << r.taken;
    for (const double rate : r.rates) out << ' ' << rate;
    out << '\n';
  }
  return out.str();
}

// The readings of `n` rates kept in `file` under `key`, with one more from `measure` where one is due (empty: nothing
// worth keeping, and the file stays as it is).  Without a file, `measure`'s alone.
template <class Measure>
std::vector<RateReading> kept_rate_readings(const std::filesystem::path& file, uint64_t key, size_t n,
                                            Measure&& measure,
                                            int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                                                              std::chrono::system_clock::now().time_since_epoch())
                                                              .count()) {
  std::vector<RateReading> kept;
  if (const auto text = read_small_file(file, size_t(64) << 10)) kept = parse_rate_readings(*text, key, n);
  if (kept.size() >= kFirstRateReadings && now >= kept.back().taken && now - kept.back().taken < kRateReadingAge)
    return kept;
  RateReading taken{now, measure()};
  if (taken.rates.size() != n) return kept;
  kept.push_back(std::move(taken));
  if (kept.size() > kKeptRateReadings) kept.erase(kept.begin(), kept.end() - ptrdiff_t(kKeptRateReadings));
  (void)write_file_atomic(file, format_rate_readings(kept, key));
  return kept;
}

// Each rate's best reading; empty where there is none.
inline std::vector<double> best_rates(const std::vector<RateReading>& readings) {
  std::vector<double> best;
  for (const RateReading& r : readings) {
    best.resize(r.rates.size());
    for (size_t i = 0; i < r.rates.size(); ++i) best[i] = std::max(best[i], r.rates[i]);
  }
  return best;
}

}  // namespace flyx::interfaces
