// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_copies.h"

#include <algorithm>
#include <cstring>

namespace flyx::cuda::paged {

namespace {

template <class Copies>
bool any_of_object(const Copies& copies, int object) {
  return std::any_of(copies.begin(), copies.end(), [&](const auto& copy) { return copy.object == object; });
}

template <class Copies>
void subtract(const Copies& copies, int object, Intervals* ranges) {
  for (const auto& copy : copies)
    if (copy.object == object) subtract_interval(*ranges, copy.offset, copy.offset + copy.bytes);
}

}  // namespace

StepCopies::Slot::Slot() {
  pulled.create(cudaEventDisableTiming | cudaEventBlockingSync);
  written.create(cudaEventDisableTiming | cudaEventBlockingSync);
}

void StepCopies::resize(int pull_ahead) {
  const size_t want = size_t(pull_ahead) + 1;
  if (slots_.size() == want) return;
  slots_.clear();
  slots_.resize(want);
}

void StepCopies::settle_pull(size_t slot) {
  Slot& s = slots_[slot];
  if (s.pulls.empty()) return;
  CK(cudaEventSynchronize(s.pulled));
  for (const StepPiece& p : s.pulls) table_.clear_dirty_range(p.object, p.offset, p.bytes);
  s.pulls.clear();
  pull_over_(slot);
}

void StepCopies::settle_writes(size_t slot) {
  Slot& s = slots_[slot];
  if (s.writes.empty()) return;
  CK(cudaEventSynchronize(s.written));
  for (const WriteBack& w : s.writes) {
    uint8_t* const host = table_.get(w.object).host_ptr();
    if (w.bounce && host) std::memcpy(host + w.offset, w.bounce, w.bytes);
    table_.add_host_valid_range(w.object, w.offset, w.bytes);
    table_.clear_dirty_range(w.object, w.offset, w.bytes);
  }
  s.writes.clear();
}

void StepCopies::settle_pulls() {
  for (size_t slot = 0; slot < slots_.size(); ++slot) settle_pull(slot);
}

void StepCopies::settle_writes() {
  for (size_t slot = 0; slot < slots_.size(); ++slot) settle_writes(slot);
}

void StepCopies::settle_pulls_of(int object) {
  for (size_t slot = 0; slot < slots_.size(); ++slot)
    if (any_of_object(slots_[slot].pulls, object)) settle_pull(slot);
}

void StepCopies::settle_writes_of(int object) {
  for (size_t slot = 0; slot < slots_.size(); ++slot)
    if (any_of_object(slots_[slot].writes, object)) settle_writes(slot);
}

void StepCopies::poll_pulls() {
  for (size_t slot = 0; slot < slots_.size(); ++slot) {
    if (slots_[slot].pulls.empty()) continue;
    const cudaError_t over = cudaEventQuery(slots_[slot].pulled);
    if (over == cudaErrorNotReady) continue;
    CK(over);
    settle_pull(slot);
  }
}

void StepCopies::land_writes() noexcept {
  for (size_t slot = 0; slot < slots_.size(); ++slot) {
    try {
      settle_writes(slot);
    } catch (...) {
      slots_[slot].writes.clear();
    }
  }
}

void StepCopies::forget() noexcept {
  for (Slot& s : slots_) {
    s.pulls.clear();
    s.writes.clear();
    s.awaited = false;
  }
}

bool StepCopies::writing() const {
  return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return !s.writes.empty(); });
}

bool StepCopies::busy() const {
  return writing() || std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.awaited; });
}

void StepCopies::subtract_writes(int object, Intervals* ranges) const {
  for (const Slot& s : slots_) subtract(s.writes, object, ranges);
}

void StepCopies::subtract_pulls(int object, Intervals* ranges) const {
  for (const Slot& s : slots_) subtract(s.pulls, object, ranges);
}

}  // namespace flyx::cuda::paged
