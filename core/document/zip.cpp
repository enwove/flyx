// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/zip.h"

#include <algorithm>

#include "core/document/formats.h"
#include "core/document/inflate.h"
#include "core/document/text.h"

namespace flyx::document {
namespace {

uint32_t u16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
uint32_t u32(const uint8_t* p) { return u16(p) | u16(p + 2) << 16; }

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

}  // namespace

bool Zip::open(const uint8_t* data, size_t n, std::string* err) {
  data_ = data;
  n_ = n;
  members_.clear();
  // The end of central directory record: the last one, within its comment's reach of the end.
  constexpr size_t kEnd = 22;
  if (n < kEnd) return *err = "not a ZIP archive (too short)", false;
  size_t end = std::string::npos;
  const size_t lowest = n > kEnd + 65535 ? n - kEnd - 65535 : 0;
  for (size_t i = n - kEnd + 1; i-- > lowest;)
    if (u32(data + i) == 0x06054b50u) {
      end = i;
      break;
    }
  if (end == std::string::npos) return *err = "not a ZIP archive (no central directory)", false;
  const uint8_t* e = data + end;
  const uint32_t disk = u16(e + 4), cd_disk = u16(e + 6), count = u16(e + 10);
  const uint64_t cd_size = u32(e + 12), cd_offset = u32(e + 16);
  if (count == 0xffff || cd_size == 0xffffffffu || cd_offset == 0xffffffffu)
    return *err = "ZIP64 archives are not supported", false;
  if (disk != 0 || cd_disk != 0) return *err = "split ZIP archives are not supported", false;
  if (cd_offset > end || cd_size > end - cd_offset) return *err = "damaged ZIP archive (central directory)", false;
  members_.reserve(count);
  size_t at = size_t(cd_offset);
  const size_t stop = size_t(cd_offset + cd_size);
  for (uint32_t i = 0; i < count; ++i) {
    if (stop - at < 46 || u32(data + at) != 0x02014b50u) return *err = "damaged ZIP archive (directory entry)", false;
    const uint8_t* c = data + at;
    Member m;
    m.flags = uint16_t(u16(c + 8));
    m.method = uint16_t(u16(c + 10));
    m.crc = u32(c + 16);
    m.packed = u32(c + 20);
    m.size = u32(c + 24);
    const size_t name_len = u16(c + 28), extra = u16(c + 30), comment = u16(c + 32);
    m.offset = u32(c + 42);
    if (stop - at - 46 < name_len + extra + comment) return *err = "damaged ZIP archive (directory entry)", false;
    if (m.packed == 0xffffffffu || m.size == 0xffffffffu || m.offset == 0xffffffffu)
      return *err = "ZIP64 archives are not supported", false;
    members_.try_emplace(ascii_lower(std::string_view(reinterpret_cast<const char*>(c + 46), name_len)), m);
    at += 46 + name_len + extra + comment;
  }
  return true;
}

const Zip::Member* Zip::find(std::string_view name) const {
  if (!name.empty() && name.front() == '/') name.remove_prefix(1);
  const auto it = members_.find(ascii_lower(name));
  return it == members_.end() ? nullptr : &it->second;
}

bool Zip::has(std::string_view name) const { return find(name) != nullptr; }

bool Zip::read(std::string_view name, std::string* out, Budget* b, std::string* err) const {
  const Member* m = find(name);
  if (!m) return *err = "the archive has no " + std::string(name), false;
  auto what = [&] { return "member " + std::string(name); };
  if (m->flags & 1) return *err = what() + " is encrypted", false;
  if (m->method != 0 && m->method != 8) return *err = what() + " uses an unsupported compression method", false;
  auto refuse = [&](const std::string& why) {
    if (b->ok()) b->hit = Budget::kExpand;
    *err = what() + " " + why;
    return false;
  };
  if (m->size > kMaxMember) return refuse("expands to more than " + mib(kMaxMember));
  if (m->size > b->expand) return refuse("expands past what one document may (" + mib(b->expand) + " left)");
  if (m->size > kBombFloor && m->size / std::max<uint64_t>(m->packed, 1) > kMaxRatio)
    return refuse("expands " + std::to_string(m->size / std::max<uint64_t>(m->packed, 1)) +
                  " times its compressed size (a zip bomb)");
  if (m->offset > n_ || n_ - m->offset < 30 || u32(data_ + m->offset) != 0x04034b50u)
    return *err = what() + " is damaged (local header)", false;
  const uint8_t* local = data_ + m->offset;
  const uint64_t header = 30 + uint64_t(u16(local + 26)) + u16(local + 28);
  if (n_ - m->offset < header || n_ - m->offset - header < m->packed) return *err = what() + " is truncated", false;
  const uint8_t* packed = local + header;
  if (m->method == 0) {
    if (m->packed != m->size) return *err = what() + " is damaged (stored sizes differ)", false;
    if (crc32(packed, size_t(m->packed)) != m->crc) return *err = what() + " is damaged (CRC mismatch)", false;
    if (!b->take(&b->expand, m->packed, Budget::kExpand)) return *err = what(), false;
    out->append(reinterpret_cast<const char*>(packed), size_t(m->packed));
    return true;
  }
  std::vector<uint8_t> bytes;
  bytes.reserve(size_t(m->size));
  const Inflated r = inflate(packed, size_t(m->packed), false, size_t(m->size), &bytes, &b->work);
  if (r == Inflated::kWork) return b->hit = Budget::kWork, *err = what(), false;
  if (r == Inflated::kLimit) return refuse("expands past the size it declares");
  if (r != Inflated::kOk || bytes.size() != m->size) return *err = what() + " is damaged (deflate data)", false;
  if (crc32(bytes.data(), bytes.size()) != m->crc) return *err = what() + " is damaged (CRC mismatch)", false;
  if (!b->take(&b->expand, bytes.size(), Budget::kExpand)) return *err = what(), false;
  out->append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return true;
}

}  // namespace flyx::document
