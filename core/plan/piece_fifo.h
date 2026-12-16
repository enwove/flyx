// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <unordered_map>
#include <vector>

#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Match releases and pulls to the oldest open lifetime or staging job for the same byte range.
// Only an object's simultaneous pieces can compete. Keep those in issue order and reuse a
// slot as soon as its consumer arrives, even when another slice is still in flight.
class PieceFifo {
 public:
  explicit PieceFifo(const interfaces::ResourceManifest& manifest) : object_count_(manifest.objects.size()) {}

  bool empty() const { return pending_ == 0; }

  // IDs are nonnegative indices in the caller's list of jobs or lifetimes.
  void push(const Piece& p, int id) {
    if (by_object_.empty() && size_t(p.object) < object_count_) by_object_.resize(object_count_);
    Queue& q = size_t(p.object) < object_count_ ? by_object_[size_t(p.object)] : synthetic_[p.object];
    int i = free_;
    if (i < 0) {
      i = int(slots_.size());
      slots_.push_back({p, id});
    } else {
      free_ = slots_[size_t(i)].next;
      slots_[size_t(i)] = {p, id};
    }
    if (q.last < 0) q.first = i;
    else slots_[size_t(q.last)].next = i;
    q.last = i;
    ++pending_;
  }

  int pop(const Piece& p) {
    if (empty()) return -1;
    if (size_t(p.object) < by_object_.size()) return pop(by_object_[size_t(p.object)], p);
    auto it = synthetic_.find(p.object);
    return it == synthetic_.end() ? -1 : pop(it->second, p);
  }

 private:
  struct Queue {
    int first = -1, last = -1;
  };
  struct Entry {
    Piece piece;
    int id;
    int next = -1;
  };

  int pop(Queue& q, const Piece& p) {
    int prev = -1;
    for (int i = q.first; i >= 0; i = slots_[size_t(i)].next) {
      Entry& e = slots_[size_t(i)];
      if (e.piece == p) {
        if (prev < 0) q.first = e.next;
        else slots_[size_t(prev)].next = e.next;
        if (q.last == i) q.last = prev;
        e.next = free_;
        free_ = i;
        --pending_;
        return e.id;
      }
      prev = i;
    }
    return -1;
  }

  const size_t object_count_;
  size_t pending_ = 0;
  std::vector<Queue> by_object_;
  std::unordered_map<int, Queue> synthetic_;  // synthetic keys outside the manifest
  std::vector<Entry> slots_;
  int free_ = -1;
};

}  // namespace flyx::plan
