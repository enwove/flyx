// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rates kept of this machine (core/interfaces/atomic_file.h: kept_rate_readings, best_rates):
//   * a reading taken while the machine was busy does not stay: the next uses measure again and the best is the rate;
//   * the first uses each add a reading, later ones one a day, and a file holds the last kKeptRateReadings of them;
//   * a machine that became slower is believed once its older readings are dropped;
//   * a failed measurement leaves the file's readings, and any other text is read as none.
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "core/interfaces/atomic_file.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::interfaces;

namespace {

constexpr uint64_t kKey = 0x695a03e3ca280bcfull;
constexpr int64_t kNow = 1'798'000'000;

struct Folder {
  std::filesystem::path path = std::filesystem::temp_directory_path() / "flyx_kept_rates_test";
  Folder() { clear(); }
  ~Folder() { clear(); }
  void clear() const {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void test_busy_reading_does_not_stay(const std::filesystem::path& file) {
  int measured = 0;
  const auto use = [&](std::vector<double> reads, int64_t now) {
    return best_rates(kept_rate_readings(
        file, kKey, 2,
        [&] {
          ++measured;
          return reads;
        },
        now));
  };
  const std::vector<double> busy{3.1e6, 50e6}, quiet{16.5e6, 52e6}, best{16.5e6, 52e6};
  check(use(busy, kNow) == busy, "the only reading there is");
  check(use(quiet, kNow + 60) == best, "the next use measures again: the busy reading is gone");
  check(use(busy, kNow + 120) == best && use(busy, kNow + 180) == best, "a later busy reading lowers nothing");
  check(measured == 4, "one reading a use until there are kFirstRateReadings");
  check(use(quiet, kNow + 240) == best && measured == 4, "then the file alone, within a day of the last");
  check(use(busy, kNow + 180 + kRateReadingAge) == best && measured == 5, "a day later one more");
  check(use(busy, kNow) == best && measured == 6, "a last reading from the future (a clock set back) is no reason to wait");

  // The machine became slower for good: a reading a day until the last from before is dropped.
  int64_t day = kNow + 10 * kRateReadingAge;
  size_t days = 0;
  while (use(busy, day) != busy && days < 100) day += kRateReadingAge, ++days;
  check(days > 0 && days < kKeptRateReadings, "believed within kKeptRateReadings readings");
}

void test_only_its_own_text(const std::filesystem::path& file) {
  const std::vector<RateReading> two{{kNow, {1.25, 0.0}}, {kNow + 5, {2.5e9, 3}}};
  const std::string text = format_rate_readings(two, kKey);
  const auto back = parse_rate_readings(text, kKey, 2);
  check(back.size() == 2 && back[0].taken == kNow && back[0].rates == two[0].rates && back[1].rates == two[1].rates,
        "the text's readings come back");
  check(parse_rate_readings(text, kKey + 1, 2).empty(), "another machine's");
  check(parse_rate_readings(text, kKey, 3).empty() && parse_rate_readings(text, kKey, 1).empty(), "another count of rates");
  check(parse_rate_readings(text.substr(0, text.size() - 3), kKey, 2).empty(), "a cut file");
  check(parse_rate_readings("schema=4\npcie_h2d_bpms=1\n", kKey, 2).empty(), "an older format");
  for (const char* bad : {"5 1 -2\n", "5 1 nan\n", "5 1 2 3\n", "5 one 2\n", "\n"})
    check(parse_rate_readings(text + bad, kKey, 2).empty(), "a line that is no reading");

  const auto failed = [] { return std::vector<double>{}; };
  check(kept_rate_readings(file, kKey, 2, failed, kNow).empty() && !std::filesystem::exists(file),
        "a failed measurement with none kept: none, and no file");
  check(write_file_atomic(file, text), "the two readings' file");
  check(best_rates(kept_rate_readings(file, kKey, 2, failed, kNow)) == std::vector<double>{2.5e9, 3.0},
        "a failed measurement leaves the readings kept before");
  check(read_small_file(file, 4096) == text, "and their file");
  check(kept_rate_readings({}, kKey, 2, [] { return std::vector<double>{7, 8}; }, kNow).size() == 1,
        "no file: the measurement alone");
}

}  // namespace

int main() {
  const Folder folder;
  test_busy_reading_does_not_stay(folder.path / "busy.txt");
  test_only_its_own_text(folder.path / "text.txt");
  return flyx::test::finish("kept_rates_test");
}
