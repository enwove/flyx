// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-server/table_parts.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

#include "core/interfaces/model.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

namespace fs = std::filesystem;

using os::from_path;
using os::to_path;

// What a part of a split holds of `table`, by its header (`prefix`, its first bytes): its data where it holds that
// tensor alone, else 0; nullopt where the header cannot be read.
std::optional<uint64_t> table_in_part(std::string prefix, uint64_t size, const std::string& table) {
  const GgufPeek peek = gguf_peek_prefix(std::move(prefix));
  if (!peek.valid) return std::nullopt;
  return peek.tensors == 1 && peek.first_tensor == table && peek.data_offset && peek.data_offset <= size
             ? size - peek.data_offset
             : 0;
}

// The first 64 KiB of a file on disk of `size` bytes (a part's header): "" where it cannot be read.
std::string file_head(const fs::path& file, uint64_t size) {
  std::string head(size_t(std::min<uint64_t>(size, 64 << 10)), '\0');
  std::ifstream in(file, std::ios::binary);
  return in.read(head.data(), std::streamsize(head.size())) ? head : std::string();
}

// table_in_part of a part on disk, kept while the file keeps its size and time: a listing made again (each dashboard
// refresh, a --models-dir on a network share) reads none of the headers it read; one that could not be read is read
// again.
std::optional<uint64_t> local_table_in_part(const fs::path& file, uint64_t size, const std::string& table) {
  static std::mutex mu;
  static std::map<std::string, std::tuple<uint64_t, fs::file_time_type, uint64_t>> known;  // "path|table" -> its bytes
  std::error_code ec;
  const fs::file_time_type modified = fs::last_write_time(file, ec);
  if (ec) return table_in_part(file_head(file, size), size, table);
  const std::string key = from_path(file) + "|" + table;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (const auto it = known.find(key);
        it != known.end() && std::get<0>(it->second) == size && std::get<1>(it->second) == modified)
      return std::get<2>(it->second);
  }
  const std::optional<uint64_t> here = table_in_part(file_head(file, size), size, table);
  if (here) {
    std::lock_guard<std::mutex> lock(mu);
    if (known.size() >= 2048 && known.find(key) == known.end()) known.clear();
    known[key] = {size, modified, *here};
  }
  return here;
}

// A Hub GGUF's TableBytes of `table` (the tensor its architecture's model reads from the file): each part past the
// first, by its header, from the cached file or a 64 KiB range of it (none for a repository read from the cache).  A
// part's answer is kept for the server's life by its commit and path (what pins its bytes), so a listing opened again
// asks the Hub nothing; one whose header was not read is asked again.
TableBytes table_bytes(const hub::Repo& r, const hub::GgufChoice& c, const std::string& table,
                       const apps::PathAllowFn& allow) {
  static std::mutex mu;
  static std::map<std::string, uint64_t> known;  // "org/name@commit:path" -> the part's table bytes (0: no table)
  TableBytes out;
  const std::string snapshot = hub::snapshot_dir(r);
  for (size_t i = 1; i < c.parts.size(); ++i) {
    const hub::RepoFile& part = c.parts[i];
    const std::string key = r.commit.empty() ? std::string() : r.id + "@" + r.commit + ":" + part.path + "|" + table;
    if (!key.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      if (const auto it = known.find(key); it != known.end()) {
        out.bytes += it->second;
        continue;
      }
    }
    std::string prefix;
    const fs::path local = snapshot.empty() ? fs::path() : to_path(snapshot) / to_path(part.path);
    std::error_code ec;
    if (!local.empty() && (!allow || allow(from_path(local))) && fs::file_size(local, ec) == part.size && !ec)
      prefix = file_head(local, part.size);
    else
      prefix = hub::gguf_prefix(r, part, allow);
    const std::optional<uint64_t> here = table_in_part(std::move(prefix), part.size, table);
    if (!here) {
      out.unread = std::max(out.unread, part.size);
      continue;
    }
    out.bytes += *here;
    if (!key.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      known.emplace(key, *here);
    }
  }
  return out;
}

}  // namespace

TableBytes local_table_bytes(const std::vector<std::string>& parts, const std::string& arch,
                             const apps::PathAllowFn& allow) {
  TableBytes out;
  const std::string table = arch.empty() ? std::string() : interfaces::ple_table_name(arch);
  if (!arch.empty() && table.empty()) return out;  // an architecture that reads no such table
  for (size_t i = 1; i < parts.size(); ++i) {
    std::error_code ec;
    const uint64_t size = fs::file_size(to_path(parts[i]), ec);
    if (ec) continue;
    std::optional<uint64_t> here;
    if (!table.empty() && (!allow || allow(parts[i])))
      here = local_table_in_part(to_path(parts[i]), size, table);
    if (here) out.bytes += *here;
    else out.unread = std::max(out.unread, size);
  }
  return out;
}

TableBytes split_table(const hub::Repo& r, const hub::GgufChoice& c, const std::string& arch,
                       const apps::PathAllowFn& allow) {
  TableBytes out;
  if (c.parts.size() < 2) return out;
  if (arch.empty()) {
    for (size_t i = 1; i < c.parts.size(); ++i) out.unread = std::max(out.unread, c.parts[i].size);
    return out;
  }
  const std::string table = interfaces::ple_table_name(arch);
  return table.empty() ? out : table_bytes(r, c, table, allow);
}

}  // namespace flyx::server
