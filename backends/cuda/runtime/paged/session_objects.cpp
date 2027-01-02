// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/session_objects.h"

#include "core/interfaces/resource_manifest.h"

#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

void SessionObjects::attach(uint64_t id) {
  if (!id || sessions_.count(id)) throw std::logic_error("invalid or duplicate paged session");
  Set& objects = sessions_[id];
  if (!at_rest_.empty()) {
    objects = std::move(at_rest_.back());
    at_rest_.pop_back();
  }
  try {
    const std::vector<int> templates = table_.non_weight_objects();  // a copy: the loop adds objects
    for (int i : templates) {
      const ObjectRecord& base = table_.get(i);
      if (!is_kv_or_state_kind(base.kind) || owners_.count(i)) continue;
      const auto key = interfaces::scoped_object_key(interfaces::ObjectKind(base.kind),
          {interfaces::OwnerKind(base.owner_kind), base.owner_index}, base.part, interfaces::ObjectScope::session, id);
      if (table_.find_by_key(key) >= 0) throw std::logic_error("duplicate scoped session key");
      int tid;
      if (const auto it = objects.find(i); it != objects.end()) {
        tid = it->second;
        table_.set_key(tid, key);
        table_.set_logical_bytes(tid, base.logical_bytes);
      } else {
        ObjectDesc d = base;
        d.id = -1;
        d.key = key;
        // The session's first plan says these of it.
        d.release_host_on_move = false;
        d.planned_host_tier = HostTier::none;
        d.compute_target = 0;
        tid = table_.add_object(d);
        objects.emplace(i, tid);
      }
      owners_[tid] = id;
    }
  } catch (...) {
    (void)detach(id);
    throw;
  }
}

std::vector<int> SessionObjects::detach(uint64_t id) {
  const auto it = sessions_.find(id);
  if (it == sessions_.end()) return {};
  std::vector<int> objects;
  for (const auto& [unused, tid] : it->second) {
    table_.set_key(tid, 0);
    owners_[tid] = 0;
    objects.push_back(tid);
  }
  at_rest_.push_back(std::move(it->second));
  sessions_.erase(it);
  return objects;
}

void SessionObjects::other_bytes(uint64_t id, uint64_t& device, uint64_t& pinned, uint64_t& pageable) const {
  for (const auto& [other, objects] : sessions_) {
    if (other == id) continue;
    for (const auto& [unused, tid] : objects) {
      const ObjectRecord& rec = table_.get(tid);
      device += rec.mapped_bytes();
      pinned += rec.pinned.backed_bytes();
      pageable += rec.pageable.backed_bytes();
    }
  }
}

}  // namespace flyx::cuda::paged
