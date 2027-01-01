// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Objects' places in the streaming arena, and where an object is on the device now.
#include "backends/cuda/runtime/paged/object_table.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

namespace {

std::string range_text(size_t begin, size_t end) {
  return "[" + std::to_string(begin) + ", " + std::to_string(end) + ")";
}

}  // namespace

void ObjectTable::check_arena_range(const char* op, const ObjectRecord& rec, int own, size_t offset,
                                    size_t bytes) const {
  const auto what = [&] {
    return std::string("paged ObjectTable::") + op + ": pool range " + range_text(offset, offset + bytes) + " for '" +
           rec.name + "' ";
  };
  if (rec.mapped_bytes() > 0)
    throw std::logic_error(what() + "cannot mix with the object's pages at its own addresses");
  const size_t mapped = arena_.mapped_bytes();
  if (!arena_.ptr() || offset > mapped || bytes > mapped - offset)
    throw std::out_of_range(what() + "exceeds mapped streaming arena (" + std::to_string(mapped) + " B)");
  const auto other = arena_.overlap(offset, offset + bytes, own);
  if (other == arena_.spans().end()) return;
  throw std::logic_error(what() + "overlaps " +
                         (other->second.resident ? "resident pool range " : "live arena binding ") +
                         range_text(other->first, other->second.end) + " of '" +
                         objects_[size_t(other->second.id)].name + "'");
}

void ObjectTable::bind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset) {
  auto& rec = change(id);
  if (bytes == 0) return;
  rec.check_range(piece_offset, bytes, "bind_arena_range");
  if (rec.is_pool_resident()) {
    throw std::logic_error("paged ObjectTable::bind_arena_range: object '" + rec.name +
                           "' is bound in the shared phase pool; cannot mix pool residency with an arena binding");
  }
  check_arena_range("bind_arena_range", rec, -1, arena_offset, bytes);
  rec.arena_bindings.push_back({piece_offset, bytes, arena_offset});
  arena_.add(arena_offset, {arena_offset + bytes, id, false});
}

void ObjectTable::unbind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset) {
  auto& rec = change(id);
  if (bytes == 0) return;
  rec.check_range(piece_offset, bytes, "unbind_arena_range");

  // The newest binding of exactly this range, or else whatever the newest ones hold of it.
  const bool match_arena = arena_offset != ~size_t(0);
  for (auto it = rec.arena_bindings.rbegin(); it != rec.arena_bindings.rend(); ++it) {
    if (it->piece_offset == piece_offset && it->bytes == bytes && (!match_arena || it->arena_offset == arena_offset)) {
      arena_.remove(it->arena_offset);
      rec.arena_bindings.erase(std::next(it).base());
      return;
    }
  }
  size_t remaining = bytes;
  const size_t piece_end = piece_offset + bytes;
  std::vector<ArenaBinding> kept;
  for (auto it = rec.arena_bindings.rbegin(); it != rec.arena_bindings.rend(); ++it) {
    const ArenaBinding b = *it;
    const size_t end = b.piece_offset + b.bytes;
    const size_t lo = std::max(b.piece_offset, piece_offset), hi = std::min(end, piece_end);
    if (remaining == 0 || lo >= hi) {
      kept.push_back(b);
      continue;
    }
    remaining -= std::min(remaining, hi - lo);
    if (b.piece_offset < lo) kept.push_back({b.piece_offset, lo - b.piece_offset, b.arena_offset});
    if (hi < end) kept.push_back({hi, end - hi, b.arena_offset + (hi - b.piece_offset)});
  }
  if (remaining > 0) {
    throw std::logic_error("paged ObjectTable::unbind_arena_range: range " + range_text(piece_offset, piece_end) +
                           " is not bound in streaming arena for " + rec.name);
  }
  for (const ArenaBinding& b : rec.arena_bindings) arena_.remove(b.arena_offset);
  rec.arena_bindings.assign(kept.rbegin(), kept.rend());
  for (const ArenaBinding& b : rec.arena_bindings) arena_.add(b.arena_offset, {b.arena_offset + b.bytes, id, false});
}

void ObjectTable::clear_all_arena_bindings() noexcept {
  if (arena_.count(/*resident=*/false) == 0) return;  // each binding has its span
  for (auto& rec : objects_) {
    if (rec.arena_bindings.empty()) continue;
    if (is_weight_object_kind(rec.kind)) ++weight_changes_;
    rec.arena_bindings.clear();
  }
  arena_.remove_all(/*resident=*/false);
}

void ObjectTable::bind_resident_pool_range(int id, size_t pool_offset, size_t bytes) {
  auto& rec = change(id);
  if (bytes == 0) return;
  if (rec.is_arena_bound()) {
    throw std::logic_error("paged ObjectTable::bind_resident_pool_range: object '" + rec.name +
                           "' has active streaming-arena bindings");
  }
  check_arena_range("bind_resident_pool_range", rec, id, pool_offset, bytes);
  if (rec.is_pool_resident()) arena_.remove(rec.resident_pool_offset);
  rec.resident_pool_offset = pool_offset;
  rec.resident_pool_bytes = bytes;
  arena_.add(pool_offset, {pool_offset + bytes, id, true});
}

void ObjectTable::unbind_resident_pool_range(int id) noexcept {
  if (id < 0 || size_t(id) >= objects_.size()) return;
  auto& rec = objects_[size_t(id)];
  if (!rec.is_pool_resident()) return;
  arena_.remove(rec.resident_pool_offset);
  if (is_weight_object_kind(rec.kind)) ++weight_changes_;
  rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
  rec.resident_pool_bytes = 0;
}

void ObjectTable::clear_all_resident_pool_bindings() noexcept {
  ++weight_changes_;
  for (auto& rec : objects_) {
    rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
    rec.resident_pool_bytes = 0;
  }
  arena_.remove_all(/*resident=*/true);
}

namespace {

// Where in the arena bytes [offset, offset + bytes) of an object are, or ~0 where its bindings do not hold them in one
// stretch: one binding has them all, or several that lie in the arena as in the object.
size_t arena_offset_of(const std::vector<ArenaBinding>& bindings, size_t offset, size_t bytes) {
  const size_t end = offset + bytes;
  // (The object's offset 0 as the arena would have it: what two bindings that lie alike share.)
  const auto origin = [](const ArenaBinding& b) { return b.arena_offset - b.piece_offset; };
  for (const ArenaBinding& b : bindings)
    if (b.piece_offset <= offset && end <= b.piece_offset + b.bytes) return origin(b) + offset;
  if (bytes == 0) return ~size_t(0);
  for (const ArenaBinding& from : bindings) {
    if (from.piece_offset > offset || from.piece_offset + from.bytes <= offset) continue;
    size_t covered = from.piece_offset + from.bytes;
    for (bool more = true; more && covered < end;) {
      more = false;
      for (const ArenaBinding& b : bindings) {
        if (b.piece_offset > covered || b.piece_offset + b.bytes <= covered || origin(b) != origin(from)) continue;
        covered = b.piece_offset + b.bytes;
        more = true;
      }
    }
    if (covered >= end) return origin(from) + offset;
  }
  return ~size_t(0);
}

}  // namespace

uint8_t* ObjectTable::current_device_ptr(int id, size_t offset, size_t bytes) const {
  const auto& rec = get(id);
  if (rec.is_arena_bound()) {
    const size_t at = arena_offset_of(rec.arena_bindings, offset, bytes);
    if (at == ~size_t(0)) {
      throw std::logic_error("paged ObjectTable::current_device_ptr: range " + range_text(offset, offset + bytes) +
                             " is not contiguously bound in streaming arena for " + rec.name);
    }
    return arena_.ptr() + at;
  }
  if (rec.is_pool_resident()) {
    if (offset > rec.resident_pool_bytes || bytes > rec.resident_pool_bytes - offset) {
      throw std::out_of_range("paged ObjectTable::current_device_ptr: range " + range_text(offset, offset + bytes) +
                              " exceeds resident pool slot (" + std::to_string(rec.resident_pool_bytes) + " B) for " +
                              rec.name);
    }
    return arena_.ptr() + rec.resident_pool_offset + offset;
  }
  return rec.fixed_device_ptr() + offset;
}

uint8_t* ObjectTable::current_device_base_ptr(int id) const {
  const auto& rec = get(id);
  if (rec.is_arena_bound()) {
    const ArenaBinding& first = rec.arena_bindings.front();
    for (const ArenaBinding& b : rec.arena_bindings) {
      if (b.arena_offset - b.piece_offset != first.arena_offset - first.piece_offset) {
        throw std::logic_error("paged ObjectTable::current_device_base_ptr: object '" + rec.name +
                               "' has non-contiguous arena bindings; use current_device_ptr(id, offset, bytes)");
      }
    }
    return arena_.ptr() + (ptrdiff_t(first.arena_offset) - ptrdiff_t(first.piece_offset));
  }
  return rec.is_pool_resident() ? arena_.ptr() + rec.resident_pool_offset : rec.fixed_device_ptr();
}

bool ObjectTable::device_range_resident_or_bound(int id, size_t offset, size_t bytes) const {
  const auto& rec = get(id);
  if (bytes == 0) return true;
  if (rec.is_arena_bound()) return arena_offset_of(rec.arena_bindings, offset, bytes) != ~size_t(0);
  if (rec.is_pool_resident()) return offset <= rec.resident_pool_bytes && bytes <= rec.resident_pool_bytes - offset;
  return rec.device_range_mapped(offset, bytes);
}

}  // namespace flyx::cuda::paged
