// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/map_room.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

namespace flyx::cuda {

uint64_t map_reserve(uint64_t max_map_count) { return std::max<uint64_t>(4096, max_map_count / 16); }

uint64_t pinned_map_cap(uint64_t max_map_count, uint64_t other_maps, uint64_t granule) {
  if (max_map_count == 0 || granule == 0) return std::numeric_limits<uint64_t>::max();
  const uint64_t taken = other_maps + map_reserve(max_map_count);
  if (taken >= max_map_count) return 0;
  const uint64_t granules = max_map_count - taken;
  return granules > std::numeric_limits<uint64_t>::max() / granule ? std::numeric_limits<uint64_t>::max()
                                                                    : granules * granule;
}

uint64_t count_maps(std::string_view proc_maps) {
  uint64_t lines = uint64_t(std::count(proc_maps.begin(), proc_maps.end(), '\n'));
  if (!proc_maps.empty() && proc_maps.back() != '\n') ++lines;  // a last line without its newline
  return lines;
}

uint64_t other_maps(uint64_t listed_maps, uint64_t held_bytes, uint64_t granule) {
  const uint64_t held_maps = granule ? (held_bytes + granule - 1) / granule : 0;
  return listed_maps > held_maps ? listed_maps - held_maps : 0;
}

PinnedMapRoom pinned_map_room(uint64_t held_bytes, uint64_t granule) {
  PinnedMapRoom room;
  room.held = held_bytes;
#if defined(__linux__)
  if (granule == 0) return room;
  static std::once_flag once;
  static uint64_t cap = 0;  // 0: not known
  std::call_once(once, [&] {
    uint64_t max_map_count = 0;
    if (std::ifstream f("/proc/sys/vm/max_map_count"); !(f >> max_map_count)) return;
    std::ifstream maps("/proc/self/maps");
    if (!maps) return;
    std::ostringstream text;
    text << maps.rdbuf();
    const uint64_t c = pinned_map_cap(max_map_count, other_maps(count_maps(text.str()), held_bytes, granule), granule);
    cap = c == std::numeric_limits<uint64_t>::max() ? 0 : std::max<uint64_t>(c, 1);
  });
  room.cap = cap;
#else
  (void)granule;
#endif
  return room;
}

}  // namespace flyx::cuda
