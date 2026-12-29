// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The move from the layout a request finds on the device into a plan's own: what enters, what leaves, and its price.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

class HardwareSpeeds;
struct PrefillStepSpeeds;

// Codes of ResidencySolverInput::move_in_source: where a shared weight's valid copy is when the request starts, read
// from the bound layout (RuntimeStateSnapshot::active_weights), never from a seed or a plan's intent.
inline constexpr uint8_t kMoveInNoDeviceCopy = 0;  // known absent: a candidate keeping it resident pays a whole H2D
inline constexpr uint8_t kMoveInDeviceCopy = 1;    // known resident, its host copy clean: leaving costs no D2H
inline constexpr uint8_t kMoveInDeviceOnly = 2;    // known resident under single_copy: leaving saves it whole (D2H)
inline constexpr uint8_t kMoveInUnknown = 3;       // the snapshot does not cover its class: priced as absent
inline constexpr uint8_t kMoveInUnpriced = 4;      // its class is not migrated (outside the active classes): no move
inline constexpr uint8_t kMoveInDisk = 5;          // cold load from Tier::Disk: the first placement pays no move-in

// The move from the bound layout into one candidate, before its first step. Weight objects only: KV, recurrent state
// and pass objects are never missing here (their reload belongs to the walk and the return home). It holds no part of
// the pass or of the return home, so pass_ms + home + move-in counts every byte once.
struct MoveInCost {
  uint64_t h2d_pinned_bytes = 0;    // entering residents whose host copy is pinned
  uint64_t h2d_pageable_bytes = 0;  // entering residents whose host copy is pageable (copied through the stage)
  uint64_t d2h_bytes = 0;           // leaving single-copy residents saved whole to pinned host: an estimate (see
                                    // `estimated`)
  uint64_t d2h_pageable_bytes = 0;  // the same, saved to a pageable host copy (wp.host_pageable / host_tier)
  uint64_t stage_ring_alloc_bytes = 0;  // the pinned stage ring the candidate page-locks before its first pull
                                        // (walk_stage_ring_alloc_bytes); set by the caller, never by count_move_in
  uint64_t leave_bytes = 0;         // every leaving resident (clean ones only unmap)
  uint64_t map_granules = 0;        // entering residents' granules (rounding: count_move_in)
  uint64_t unmap_granules = 0;      // leaving residents' granules
  uint64_t unknown_bytes = 0;       // weight bytes whose source the snapshot does not cover (kMoveInUnknown)
  int entered_objects = 0;
  int left_objects = 0;
  // Part of the price is a conservative estimate: a single-copy exit is priced as a whole D2H although the runtime may
  // move less (file-backed external_host pages, a high-zone survivor, a partly populated range, a slot swap: none is
  // visible to the planner), or some source was unknown (priced as absent).
  bool estimated = false;
  double ms = 0.0;                  // price_move_in_ms
};
// Granule a move-in rounds to: the priced VMM model's, else the walk's held granule.
uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& vmm, uint64_t held_granule_bytes);

// Counts the move from `source` (one kMoveIn* code per manifest object; empty: every object unknown) into `wp`, plus
// `outside` (residents the source holds that the manifest does not name, which every candidate of it retires). Only
// weight objects move; must_be_resident ones never do. A resident entering from an absent or unknown source pays a
// whole H2D from its host tier (wp.host_pageable); one leaving unmaps, and under single_copy also saves itself whole.
// Granules: with `packed` (shared pre-mapped phase pool), leaving weights do not unmap pool granules and entering
// weights reuse them, so only net pool growth (`enter > leave`) maps granules; otherwise every object rounds up alone.
// Prices nothing (ms stays 0).
MoveInCost count_move_in(const interfaces::ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed);

// Prices a counted move with the HardwareSpeeds transition pricer: entering H2D (pageable through the copy rate) runs
// beside the leaving D2H (full duplex; pageable D2H through the copy rate, and both pageable directions share the one
// CPU copy), then the stage ring's pinned allocation, then VMM maps entering granules (map + access) and unmaps
// leaving ones. Both overloads give the same price for speeds built by build_step_speeds_from_hardware.
double price_move_in_ms(const MoveInCost& cost, const HardwareSpeeds& speeds);
double price_move_in_ms(const MoveInCost& cost, const PrefillStepSpeeds& speeds);

}  // namespace flyx::plan
