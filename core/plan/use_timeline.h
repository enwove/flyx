// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

// One manifest's time axis. Shared weights have multiple visits. Private state
// is indexed by object (including session identity), never by layer number.
class UseTimeline {
 public:
  static constexpr int kNever = std::numeric_limits<int>::max();
  struct History {
    std::span<const int> visits, pulls;
    bool written, whole_reads;
    int first_use() const { return visits.empty() ? -1 : visits.front(); }
  };

  // Flat slices avoid a pair of heap allocations per expert. Each object has room for at most
  // one visit and one new pull per use. Duplicate reads in one step share a visit, but still
  // take the interval walk (as do partial, sliced and mutable uses).
  explicit UseTimeline(const interfaces::ResourceManifest& m)
      : manifest_(&m), by_id_(m.objects.size()), count_(int(m.steps.size())) {
    for (const auto& step : m.steps) {
      for (const auto& u : step.uses) {
        if (u.object < 0 || u.object >= objects()) valid_references_ = false;
        else ++by_id_[size_t(u.object)].offset;
      }
    }
    size_t size = 0;
    for (auto& h : by_id_) {
      const size_t n = h.offset;
      h.offset = size;
      size += n;
    }
    visits_.resize(size);
    pulls_.resize(size);
    for (int step = 0; step < count_; ++step) {
      for (const auto& u : m.steps[size_t(step)].uses) {
        if (u.object < 0 || u.object >= objects()) continue;  // walk validates references
        auto& h = by_id_[size_t(u.object)];
        const int last = h.n ? visits_[h.offset + h.n - 1] : -1;
        h.written |= (uint8_t(u.access) & uint8_t(interfaces::Access::write)) != 0;
        h.whole_reads &= last != step && !u.slice && !u.offset && u.bytes &&
                         u.bytes == m.objects[size_t(u.object)].bytes && u.access == interfaces::Access::read;
        if (last == step) continue;
        if (!h.n || last + 1 < step) pulls_[h.offset + h.runs++] = step;
        visits_[h.offset + h.n++] = step;
      }
    }
  }

  bool indexes(const interfaces::ResourceManifest& m) const { return manifest_ == &m; }
  bool valid_references() const { return valid_references_; }
  int objects() const { return int(by_id_.size()); }
  History operator[](size_t id) const {
    const auto& h = by_id_[id];
    return {std::span(visits_).subspan(h.offset, h.n), std::span(pulls_).subspan(h.offset, h.runs),
            h.written, h.whole_reads && h.n != 0};
  }
  std::span<const int> uses(int id) const {
    if (id < 0 || id >= objects()) return {};
    return (*this)[size_t(id)].visits;
  }
  int next_use(int id, int step) const {
    const auto visits = uses(id);
    const auto it = std::lower_bound(visits.begin(), visits.end(), step);
    return it == visits.end() ? kNever : *it;
  }
  int cyclic_distance(int id, int step) const {
    const auto visits = uses(id);
    if (visits.empty()) return kNever;
    const int next = next_use(id, step);
    return next == kNever ? (count_ - step) + visits.front() : next - step;
  }
  bool live(int id, int step, int ahead, bool held) const {
    const auto visits = uses(id);
    if (visits.empty()) return false;
    if (held) return visits.front() - ahead <= step && step <= visits.back();
    const int next = next_use(id, step);
    return next != kNever && next - step <= ahead;
  }

 private:
  struct Range {
    size_t offset = 0;
    int n = 0, runs = 0;
    bool written = false, whole_reads = true;
  };
  const interfaces::ResourceManifest* manifest_;
  std::vector<Range> by_id_;
  std::vector<int> visits_, pulls_;
  int count_;
  bool valid_references_ = true;
};

}  // namespace flyx::plan
