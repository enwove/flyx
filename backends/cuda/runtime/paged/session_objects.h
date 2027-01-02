// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Each session's own K/V and state objects.  The load's are their templates: they say the largest sizes, and back
// nothing themselves.  A set whose session ended is the next one's, at the same addresses.
#pragma once

#include "backends/cuda/runtime/paged/object_table.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

class SessionObjects {
 public:
  explicit SessionObjects(ObjectTable& table) : table_(table) {}

  // Throws std::logic_error for a session there is; after a failure there is none.
  void attach(uint64_t id);
  // The objects it had, now without a key; none: there is no such session.  Their memory is the caller's to give back.
  std::vector<int> detach(uint64_t id);

  // The session's object made after `template_tid`; session 0 has the templates.
  int object(uint64_t id, int template_tid) const { return id ? sessions_.at(id).at(template_tid) : template_tid; }
  // By object: the session it belongs to, 0 for one of a set at rest.  Objects every session shares have no entry.
  const std::unordered_map<int, uint64_t>& owners() const { return owners_; }
  // Adds what the other sessions' objects hold.
  void other_bytes(uint64_t id, uint64_t& device, uint64_t& pinned, uint64_t& pageable) const;

 private:
  using Set = std::unordered_map<int, int>;  // by template

  ObjectTable& table_;
  std::unordered_map<uint64_t, Set> sessions_;
  std::vector<Set> at_rest_;
  std::unordered_map<int, uint64_t> owners_;
};

}  // namespace flyx::cuda::paged
