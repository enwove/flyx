// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ZIP archives (PKWARE's APPNOTE) in memory, as Office Open XML files are: the members' names, and a member's bytes,
// stored or deflated, checked against its CRC-32.  What a member may expand to is bounded (kMaxMember, and the
// document's Budget), and a member claiming far more bytes than it compresses to (a "zip bomb") is refused before
// anything is inflated.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace flyx::document {

struct Budget;

class Zip {
 public:
  static constexpr uint64_t kMaxMember = uint64_t(64) << 20;   // bytes one member expands to
  static constexpr uint64_t kBombFloor = uint64_t(1) << 20;    // members smaller than this are never called bombs
  static constexpr uint64_t kMaxRatio = 500;                   // expanded / compressed bytes, above kBombFloor

  // False (and *err) where `data` is not a ZIP archive this reads (ZIP64, split, or damaged directories).  The first
  // member of a name counts (a central directory has at most 65534 entries: 0xffff means ZIP64).
  bool open(const uint8_t* data, size_t n, std::string* err);
  // Whether the archive has a member of this name (ASCII case ignored, as OPC part names are).
  bool has(std::string_view name) const;
  // Appends the member's bytes to *out, spending them (and the steps to inflate them) from *b.  False (and *err)
  // where the member is missing, encrypted, compressed some other way than stored or deflated, damaged, larger than
  // kMaxMember or a zip bomb (b->hit then says the limit refused it), or *b runs out.
  bool read(std::string_view name, std::string* out, Budget* b, std::string* err) const;

 private:
  struct Member {
    uint16_t flags = 0, method = 0;
    uint32_t crc = 0;
    uint64_t packed = 0, size = 0, offset = 0;
  };
  const Member* find(std::string_view name) const;
  const uint8_t* data_ = nullptr;
  size_t n_ = 0;
  std::unordered_map<std::string, Member> members_;  // by the name in lower case
};

}  // namespace flyx::document
