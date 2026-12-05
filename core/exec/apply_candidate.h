// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate execution entry (2D offload, sections 7 and 8).
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"

namespace flyx::plan {

struct MemoryReservation {
  std::string candidate_id;
  std::string quote_id;
  uint64_t quote_epoch = 0;
  uint64_t device_bytes = 0;
  uint64_t host_pinned_bytes = 0;
  uint64_t host_pageable_bytes = 0;
  uint64_t return_bytes = 0;
  int committed_sessions = 0;
  int full_context_tokens = 0;
  uint64_t full_context_bytes = 0;
  bool pre_open = false;
  bool valid = false;
  bool operator==(const MemoryReservation&) const = default;
};

enum class ApplyStatus { applied, rejected, return_later, isolated };

struct ApplyResult {
  ApplyStatus status = ApplyStatus::rejected;
  std::string reason;
  ChosenCandidate active;
  std::string published_quote_id;
  uint64_t published_epoch = 0;
  uint64_t published_device_free = 0;
  std::optional<uint64_t> published_host_free;
  std::optional<uint64_t> published_host_pinned_free;
  std::optional<uint64_t> published_host_pageable_free;
  bool return_reserved = false;
};

struct ApplyBackend {
  struct Snapshot {
    uint64_t epoch = 0;
    std::string quote_id;
    ChosenCandidate candidate;
    std::optional<uint64_t> device_free;
    std::optional<uint64_t> host_pinned_free;
    std::optional<uint64_t> host_pageable_free;
    int committed_sessions = 0;  // authoritative load requirement for pre-open
    bool operator==(const Snapshot&) const = default;
  };
  std::function<int()> move;
  std::function<bool()> verify_old;
  std::function<bool()> verify_new;
  std::function<std::optional<Snapshot>()> snapshot;
  std::function<bool()> barrier_held;
  // Authoritative L2 bill lookup by (quote_epoch, quote_id). Must resolve
  // from L2's issued record (e.g. MemoryTable::resolve_quote); nullopt
  // means unknown or stale and refuses before any move.
  std::function<std::optional<MemoryNeeded::CandidateQuote>(
      uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason)>
      resolve_quote;
  static std::function<std::optional<MemoryNeeded::CandidateQuote>(
      uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason)>
  quote_resolver(const MemoryTable& table) {
    return [&table](uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason) {
      return table.resolve_quote(quote_epoch, quote_id, refuse_reason);
    };
  }
};

struct ApplyRequest {
  ChosenCandidate current;
  ChosenCandidate desired;
  MemoryReservation reservation;
  std::optional<MemoryNeeded::CandidateQuote> quote;
  uint64_t current_epoch = 0;
  bool move_requested = false;
  bool quiescent = false;
  bool another_request_open = false;
};

ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend);
ApplyResult settle_return(const ApplyRequest& req, const ApplyBackend& backend);

}  // namespace flyx::plan
