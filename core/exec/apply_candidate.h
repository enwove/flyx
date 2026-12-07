// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate execution entry (2D offload, sections 7 and 8).
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/plan/candidate_source.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"

namespace flyx::plan {

// The selected placement now active on the backend (L4's record of what runs):
// the lossless L2 candidate identity plus the priced OffloadPlan it was quoted
// on. present=false: no placement established yet.
struct ChosenCandidate {
  bool present = false;
  std::string candidate_id;
  OffloadPlan placement;
  uint64_t device_bytes = 0;
  bool operator==(const ChosenCandidate&) const = default;
};

struct MemoryReservation {
  std::string candidate_id;
  std::string quote_id;
  uint64_t quote_version = 0;
  uint64_t device_bytes = 0;
  uint64_t pinned_ram_bytes = 0;
  uint64_t pageable_ram_bytes = 0;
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
  uint64_t published_quote_version = 0;
  uint64_t published_device_free = 0;
  std::optional<uint64_t> published_host_free;
  std::optional<uint64_t> published_host_pinned_free;
  std::optional<uint64_t> published_host_pageable_free;
  bool return_reserved = false;
};

struct ApplyBackend {
  struct Snapshot {
    uint64_t quote_version = 0;
    std::string quote_id;
    ChosenCandidate candidate;
    std::optional<uint64_t> device_free;
    std::optional<uint64_t> host_pinned_free;
    std::optional<uint64_t> host_pageable_free;
    std::optional<uint64_t> host_total_free;
    int committed_sessions = 0;  // authoritative load requirement for pre-open
    uint64_t resource_version = 0;
    std::optional<uint64_t> device_free_before_reserve;
    std::optional<uint64_t> device_total;
    std::optional<uint64_t> disk_staging_budget;
    std::optional<uint64_t> free_pinned_ram_bytes;
    bool operator==(const Snapshot&) const = default;
  };
  std::function<int()> move;
  std::function<int(const MemoryTable::SizingInputs&)> move_with_sizing;
  std::function<bool()> verify_old;
  std::function<bool()> verify_new;
  std::function<std::optional<Snapshot>()> snapshot;
  std::function<bool()> barrier_held;
  std::function<MemoryTable::ObservedCandidateSizing(const QuoteRequest&, const MemoryTable::SizingInputs&)>
      observe_sizing;
  // Authoritative L2 MemoryTable for pure admission of the issued bill.
  const MemoryTable* memory_table = nullptr;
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

// Post-outward return handoff: after outward apply_candidate succeeds and
// advances the quote version (v0 -> v1), L4 cannot submit the pre-apply v0
// return_quote directly (it is stale on v1). prepare_return_apply_request
// re-quotes the exact planned return edge (outward.active -> planned_return_quote)
// against the live MemoryTable and backend snapshot at v1, verifies candidate
// identity, epoch alignment, and return-fence headroom, and builds a fresh
// ApplyRequest ready for settle_return / apply_candidate (v1 -> v2).
struct ReturnHandoffInput {
  ApplyResult outward_result;
  QuoteRef planned_return_quote;
  QuoteRequest return_quote_request;
  OffloadPlan return_plan;
  uint64_t return_fence_bytes = 0;
  bool quiescent = true;
  bool another_request_open = false;
};

struct PreparedReturnApply {
  bool ok = false;
  std::string reason;
  ApplyRequest request;
  MemoryNeeded::CandidateQuote quote;
};

PreparedReturnApply prepare_return_apply_request(const ReturnHandoffInput& in, const ApplyBackend& backend);

// Step A/B boundary (P4-Q4): validates a candidate's borrow_target against
// the current borrow_target encoding (borrow_target_to_id_text /
// borrow_target_from_id_text) without duplicating Track D's state machine.
// Step A refuses any present borrow_target (returns false with the named
// reason); Step B consumes Track D's borrow/return entry once it lands and
// reuses this encoding check. L4's four states (applied / rejected /
// return_later / isolated) are unchanged.
bool check_borrow_target_for_step_b(const std::optional<std::string>& borrow_target,
                                    std::string* refuse_reason);

}  // namespace flyx::plan
