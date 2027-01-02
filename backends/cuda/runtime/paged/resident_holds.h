// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a plan holds resident: ranges mapped at their objects' own addresses, and whole objects in slots of the phase
// pool.  An object is in one of the two.
#pragma once

#include "backends/cuda/runtime/paged/step_lists.h"

#include <cstddef>
#include <vector>

namespace flyx::cuda::paged {

class ResidentHolds {
 public:
  const std::vector<StepPiece>& fixed() const { return fixed_; }
  const std::vector<StepPiece>& pool() const { return pool_; }
  // The object's resident bytes; 0: it is not.
  size_t bytes(int object) const {
    return object >= 0 && size_t(object) < bytes_.size() ? bytes_[size_t(object)] : 0;
  }

  void set(std::vector<StepPiece> fixed, std::vector<StepPiece> pool);
  void set_fixed(std::vector<StepPiece> fixed);
  void add_fixed(const StepPiece& piece);
  void add_pool(const StepPiece& piece);
  // The object's fixed ranges become `pieces`.
  void replace_fixed(int object, const std::vector<StepPiece>& pieces);
  // Takes the object off; what it held at its own address.
  std::vector<StepPiece> remove(int object);
  void clear();

 private:
  void count(const StepPiece& piece);

  std::vector<StepPiece> fixed_, pool_;
  std::vector<size_t> bytes_;  // by object
};

}  // namespace flyx::cuda::paged
