// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host memory of a walk (core/plan/resource_walk.h): which objects need a copy in RAM, from which step to which,
// and the most of it live at once, pinned and pageable.
#pragma once

#include <cstdint>
#include <vector>

#include "core/plan/byte_spans.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

class HostCopies {
 public:
  HostCopies(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options);

  // An object whose copies live in pageable RAM: WalkPlan::host_tier where it says, else host_pageable.
  bool pageable(size_t id) const;

  // What the walk finds, in any order.
  void need(size_t id) { objects_[id].needed = true; }
  void used(size_t id, int first_step, int last_step) { objects_[id].uses.add(first_step, last_step); }
  void pulled(size_t id, int step) {
    objects_[id].needed = true;
    objects_[id].pulls.add(step, step);
  }
  void written_back(size_t id, int step) {
    objects_[id].needed = true;
    objects_[id].write_backs.add(step, step);
  }
  // The bytes of a piece the host copy holds after the pass.
  void holds(size_t id, const ByteSpans& spans);

  // Writes the walk's host totals and peaks (its stage ring's bytes included, set before) and the steps' release_host.
  void measure(WalkResult& r) const;

 private:
  struct Steps {
    int first = -1, last = -1;
    bool any() const { return last >= 0; }
    void add(int from, int to);
  };
  struct Object {
    bool needed = false;
    Steps uses, pulls, write_backs;
    ByteSpans held;
  };

  uint64_t bytes_of(size_t id, uint64_t granule) const;
  Steps life_of(size_t id, int n_steps) const;

  const WalkIndex& index_;
  const WalkPlan& plan_;
  const WalkOptions& options_;
  std::vector<Object> objects_;
};

}  // namespace flyx::plan
