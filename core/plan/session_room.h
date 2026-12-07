// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Session-room cache keys (2D offload): the file name for a load
// configuration's measured session room past the load estimate (the round
// graphs' room, sized once the plans are lowered). Pure string building:
// no backend calls, no clocks, no file IO (IO stays in core/exec).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace flyx::plan {

// FNV-1a 64-bit (matches core/exec session_room_path).
inline uint64_t session_room_hash(const std::string& key) {
  uint64_t h = 1469598103934665603ull;
  for (const char c : key) h = (h ^ uint64_t(uint8_t(c))) * 1099511628211ull;
  return h;
}

// Cache file name for a key (session-room-<16 hex>.txt).
inline std::string session_room_filename(const std::string& key) {
  char name[48];
  std::snprintf(name, sizeof(name), "/session-room-%016llx.txt",
                static_cast<unsigned long long>(session_room_hash(key)));
  return name;
}

// Canonical cache key for a load configuration. Must stay byte-identical
// with the key core/exec builds when reading (a mismatch orphans records).
// kv_opt is opt_.kv; lookup prefixes "lookup " when speculative+lookup.
// estimate_* are the load estimate bytes the room was measured against.
inline std::string make_session_room_key(uint64_t files_id, const std::string& device_name,
                                         uint64_t device_total, int sm_major, int sm_minor,
                                         uint64_t abi_version, const std::string& backend_build, int ctx,
                                         int kv_opt, int kv_method, int kv_method_arg, bool lookup_prefix,
                                         const std::string& drafter, const std::string& backend_opts,
                                         uint64_t est_session_bytes, uint64_t est_session_row_bytes,
                                         uint64_t est_gather_row_bytes) {
  return "flyx session room 1|files " + std::to_string(files_id) + "|device " + device_name + " " +
         std::to_string(device_total) + " sm " + std::to_string(sm_major) + "." + std::to_string(sm_minor) +
         "|abi " + std::to_string(abi_version) + "|build " + backend_build + "|ctx " + std::to_string(ctx) +
         "|kv " + std::to_string(kv_opt) + " " + std::to_string(kv_method) + ":" +
         std::to_string(kv_method_arg) + "|rounds " + (lookup_prefix ? "lookup " : "") + drafter + "|options " +
         backend_opts + "|estimate " + std::to_string(est_session_bytes) + " " +
         std::to_string(est_session_row_bytes) + " " + std::to_string(est_gather_row_bytes);
}

// Stable key variant for the straight-line new-planner path: same identity
// minus the estimate suffix. The estimate moves with backend/model (both
// keyed), so staleness is bounded; new-planner loads write through the
// measured open delta on every open, keeping the record fresh without the
// elastic path's deadband machinery. Never mix with estimate-suffixed keys.
inline std::string make_session_room_key_stable(uint64_t files_id, const std::string& device_name,
                                                uint64_t device_total, int sm_major, int sm_minor,
                                                uint64_t abi_version, const std::string& backend_build, int ctx,
                                                int kv_opt, int kv_method, int kv_method_arg, bool lookup_prefix,
                                                const std::string& drafter, const std::string& backend_opts) {
  return "flyx session room 1|files " + std::to_string(files_id) + "|device " + device_name + " " +
         std::to_string(device_total) + " sm " + std::to_string(sm_major) + "." + std::to_string(sm_minor) +
         "|abi " + std::to_string(abi_version) + "|build " + backend_build + "|ctx " + std::to_string(ctx) +
         "|kv " + std::to_string(kv_opt) + " " + std::to_string(kv_method) + ":" +
         std::to_string(kv_method_arg) + "|rounds " + (lookup_prefix ? "lookup " : "") + drafter + "|options " +
         backend_opts;
}

}  // namespace flyx::plan
