// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which pinned weights move to pageable memory when a plan with published host tiers exceeds the pinned budget, and
// how many of them close a deficit once the staging ring they need is paid for.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/use_timeline.h"

namespace flyx::plan {

class TierDemotion {
 public:
  struct Candidate {
    int id = -1;
    bool pageable = false;     // already there: only its staging counts
    bool keep_pinned = false;  // another phase reads it in place
    bool device_only = false;  // its one copy is on the device: it retires to pageable memory, no host copy moves
  };

  // `ring_steps`: the steps whose staged bytes the ring holds at once (pull_ahead + stage_ahead).
  TierDemotion(const interfaces::ResourceManifest& manifest, const UseTimeline& uses,
               const std::vector<Candidate>& weights, int ring_steps);

  bool exhausted() const { return next_ == order_.size(); }

  // The next weights to demote so that `target` bytes leave pinned memory net of the ring they add; `*freed` is their
  // size.  At least one, and no more than about twice the target even where the ring eats what they free.
  std::vector<int> take(uint64_t target, uint64_t* freed);

 private:
  const interfaces::ResourceManifest& manifest_;
  const UseTimeline& uses_;
  uint64_t ring_steps_;
  std::vector<int> order_;
  size_t next_ = 0;
  // The pageable bytes the ring stages for each step (by first use), and their maximum.
  std::unordered_map<int, uint64_t> staged_at_;
  uint64_t staged_peak_ = 0;
};

}  // namespace flyx::plan
