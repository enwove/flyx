// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Session-room cache key tests: byte-identical with core/exec's key.
#include "core/plan/session_room.h"

#include <string>

#include "tests/common/check.h"

using namespace flyx;

namespace {

void key_is_deterministic_and_sensitive() {
  const auto a = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2, 3, false,
                                             "mtp", "o=1", 10, 20, 30);
  const auto b = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2, 3, false,
                                             "mtp", "o=1", 10, 20, 30);
  check(a == b, "same inputs give same key");
  const auto c = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2, 3, false,
                                             "none", "o=1", 10, 20, 30);
  check(a != c, "drafter changes the key");
  const auto d = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 2048, 1, 2, 3, false,
                                             "mtp", "o=1", 10, 20, 30);
  check(a != d, "ctx changes the key");
  const auto e = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2, 3, true,
                                             "mtp", "o=1", 10, 20, 30);
  check(a != e && e.find("rounds lookup mtp") != std::string::npos, "lookup prefixes rounds");
  check(a.find("|kv 1 2:3|rounds mtp|") != std::string::npos, "kv segment format matches engine");
  check(a.rfind("flyx session room 1|files 7|device GPU 100 sm 12.0", 0) == 0,
        "key header format matches engine");
}

void filename_hash_is_stable() {
  const std::string f1 = plan::session_room_filename("k");
  const std::string f2 = plan::session_room_filename("k");
  check(f1 == f2 && f1.size() == 34 && f1.rfind("/session-room-", 0) == 0, "stable filename");
  check(plan::session_room_filename("k2") != f1, "different key different file");
}

void stable_variant_drops_estimate_suffix() {
  const std::string full = plan::make_session_room_key(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2, 3,
                                                       false, "mtp", "o=1", 10, 20, 30);
  const std::string stable = plan::make_session_room_key_stable(7, "GPU", 100, 12, 0, 90u, "b1", 32768, 1, 2,
                                                                3, false, "mtp", "o=1");
  check(full.rfind(stable, 0) == 0, "stable is the full key prefix");
  check(full.size() > stable.size(), "full key carries the estimate suffix");
}

}  // namespace

int main() {
  key_is_deterministic_and_sensitive();
  filename_hash_is_stable();
  stable_variant_drops_estimate_suffix();
  return flyx::test::finish("session_room_test");
}
