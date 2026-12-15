// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/disk_bytes.h"

#include <algorithm>
#include <charconv>

namespace flyx::os {

DiskBytes parse_diskstats(std::string_view text, const std::function<bool(std::string_view name)>& whole_disk) {
  DiskBytes out;
  constexpr uint64_t kSector = 512;
  while (!text.empty()) {
    const size_t end = text.find('\n');
    std::string_view line = text.substr(0, end);
    text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    std::string_view field[10];
    int n = 0;
    while (n < 10) {
      const size_t at = line.find_first_not_of(" \t\r");
      if (at == std::string_view::npos) break;
      line.remove_prefix(at);
      const size_t len = std::min(line.find_first_of(" \t\r"), line.size());
      field[n++] = line.substr(0, len);
      line.remove_prefix(len);
    }
    if (n < 10 || !whole_disk(field[2])) continue;
    uint64_t read = 0, written = 0;
    const auto number = [](std::string_view s, uint64_t* v) {
      const auto r = std::from_chars(s.data(), s.data() + s.size(), *v);
      return r.ec == std::errc() && r.ptr == s.data() + s.size();
    };
    if (!number(field[5], &read) || !number(field[9], &written)) continue;
    out.read += read * kSector;
    out.written += written * kSector;
    out.known = true;
  }
  return out;
}

}  // namespace flyx::os
