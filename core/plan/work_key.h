// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Work key (2D offload): what decides the plan. Sections 1, 5, and 13 of
// docs/design/offload-plan.md:
// - single (one request: a prompt or one decode round): (context_length c,
//   rows r) against that session's table;
// - fused_decode (launch_batch, at most FLYX_MAX_ROWS rows): the launch's real
//   geometry as a zero-alloc std::span<const RequestShape> (each request's
//   context_length, rows, and session whose per-layer KV split comes from the
//   baked state). No (R, A) summary key and no table: equal (R, A) can still
//   differ in host KV reads or sliding-window pairs.
// Each kind is priced only from measurements of that kind. Pure plain data +
// pure arithmetic: no backend calls, no clocks, zero heap allocations.
#pragma once

#include <cstdint>
#include <span>

#include "flyx/backend_abi.h"

namespace flyx::plan {

// Batch kind is discrete: single (one request: a prompt or one decode round)
// or fused_decode (launch_batch, at most FLYX_MAX_ROWS rows).
enum class BatchKind { single = 0, fused_decode = 1 };

// One request in a fused_decode launch (sections 1, 13, 14): its KV already
// present, its rows (1 + drafts), and its session (which selects that
// session's per-layer KV split in BakedState::session_kv_layouts).
struct RequestShape {
  int64_t context_length = 0;
  int rows = 0;
  uint64_t session = 0;
  bool operator==(const RequestShape&) const = default;
};

struct WorkKey {
  BatchKind kind = BatchKind::single;
  int rows = 0;                               // total rows of the unit
  int64_t context_length = 0;                 // single: KV already present
  std::span<const RequestShape> requests{};   // fused_decode: caller-owned real launch geometry

  bool operator==(const WorkKey& o) const {
    if (kind != o.kind || rows != o.rows || context_length != o.context_length ||
        requests.size() != o.requests.size()) {
      return false;
    }
    for (size_t i = 0; i < requests.size(); ++i) {
      if (!(requests[i] == o.requests[i])) return false;
    }
    return true;
  }
};

// Sections 1, 5, and 13 seam (one implementation + dedicated unit tests in
// tests/core/plan/work_key_test.cpp).
inline const char* work_key_implementation_name() { return "single_ctx_rows_and_fused_requests"; }

// Convenience for the single-request case (one prompt or one decode round).
inline WorkKey make_single_key(int rows, int64_t context_length) {
  WorkKey key;
  key.kind = BatchKind::single;
  if (rows > 0) {
    key.rows = rows;
    key.context_length = context_length;
  }
  return key;
}

// Single-request WorkKey overload.
inline WorkKey make_work_key(int rows, int64_t context_length) {
  return make_single_key(rows, context_length);
}

// Fused-decode WorkKey from a caller-owned span of RequestShape (zero-alloc).
inline WorkKey make_work_key(BatchKind kind, std::span<const RequestShape> requests) {
  WorkKey key;
  key.kind = kind;
  if (kind == BatchKind::single) {
    for (const auto& req : requests) {
      if (req.rows > 0) {
        key.rows = req.rows;
        key.context_length = req.context_length;
        break;
      }
    }
    return key;
  }
  key.requests = requests;
  for (const auto& req : requests) {
    if (req.rows > 0) key.rows += req.rows;
  }
  return key;
}

inline WorkKey make_work_key(std::span<const RequestShape> requests) {
  return make_work_key(BatchKind::fused_decode, requests);
}

}  // namespace flyx::plan
