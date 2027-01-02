// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/resident_holds.h"

#include <algorithm>
#include <utility>

namespace flyx::cuda::paged {

void ResidentHolds::count(const StepPiece& piece) {
  if (piece.object < 0) return;
  if (bytes_.size() <= size_t(piece.object)) bytes_.resize(size_t(piece.object) + 1, 0);
  bytes_[size_t(piece.object)] += piece.bytes;
}

void ResidentHolds::clear() {
  fixed_.clear();
  pool_.clear();
  bytes_.clear();
}

void ResidentHolds::set(std::vector<StepPiece> fixed, std::vector<StepPiece> pool) {
  fixed_ = std::move(fixed);
  pool_ = std::move(pool);
  bytes_.clear();
  for (const StepPiece& p : fixed_) count(p);
  for (const StepPiece& p : pool_) count(p);
}

void ResidentHolds::set_fixed(std::vector<StepPiece> fixed) {
  for (const StepPiece& p : fixed_)
    if (p.object >= 0) bytes_[size_t(p.object)] = 0;
  fixed_ = std::move(fixed);
  for (const StepPiece& p : fixed_) count(p);
}

void ResidentHolds::add_fixed(const StepPiece& piece) {
  fixed_.push_back(piece);
  count(piece);
}

void ResidentHolds::add_pool(const StepPiece& piece) {
  pool_.push_back(piece);
  count(piece);
}

void ResidentHolds::replace_fixed(int object, const std::vector<StepPiece>& pieces) {
  (void)remove(object);
  for (const StepPiece& p : pieces) add_fixed(p);
}

std::vector<StepPiece> ResidentHolds::remove(int object) {
  if (!bytes(object)) return {};
  const auto others = [&](const StepPiece& p) { return p.object != object; };
  const auto own = std::stable_partition(fixed_.begin(), fixed_.end(), others);
  std::vector<StepPiece> removed(own, fixed_.end());
  fixed_.erase(own, fixed_.end());
  pool_.erase(std::stable_partition(pool_.begin(), pool_.end(), others), pool_.end());
  bytes_[size_t(object)] = 0;
  return removed;
}

}  // namespace flyx::cuda::paged
