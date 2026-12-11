// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include "flyx/backend_abi.h"

namespace flyx::plan {

enum class BatchKind { single = 0, fused_decode = 1 };

struct RequestShape {
  int rows = 0;
  uint64_t session = 0;
  bool operator==(const RequestShape&) const = default;
};

// Work to fill now. Session state supplies the positions already written.
struct WorkKey {
  BatchKind kind = BatchKind::single;
  int rows = 0;
  uint64_t session = 0;                      // single
  std::span<const RequestShape> requests{};  // fused_decode, caller-owned

  bool operator==(const WorkKey& o) const {
    return kind == o.kind && rows == o.rows && session == o.session &&
           std::ranges::equal(requests, o.requests);
  }
};

inline const char* work_key_implementation_name() { return "single_rows_session_and_fused_requests"; }

inline WorkKey make_single_key(int rows, uint64_t session = 0) {
  return {BatchKind::single, std::max(0, rows), session, {}};
}

inline WorkKey make_work_key(BatchKind kind, std::span<const RequestShape> requests) {
  WorkKey key;
  key.kind = kind;
  if (kind == BatchKind::single) {
    for (const auto& request : requests) {
      if (request.rows > 0) return make_single_key(request.rows, request.session);
    }
    return key;
  }
  key.requests = requests;
  for (const auto& request : requests) {
    if (request.rows > 0) key.rows += request.rows;
  }
  return key;
}

inline WorkKey make_work_key(std::span<const RequestShape> requests) {
  return make_work_key(BatchKind::fused_decode, requests);
}

}  // namespace flyx::plan
