// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Internal helpers shared across core/hub/{hub_names,hub_cache,hub_fetch}.cpp.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/ascii.h"
#include "core/hub/hub.h"

namespace flyx::hub::detail {

inline std::string lower(std::string_view s) { return ascii_lower(s); }
// A path as a case-insensitive / normalizing file system (NTFS, APFS/HFS+) names it: per segment, Unicode case-folded
// and canonically decomposed (NFD) with default-ignorable code points and Win32 trailing spaces and dots stripped:
// paths with one key can share a single snapshot entry there.
std::string fs_key(const std::string& path);
// The paths of `files` whose fs_key another's is.
std::vector<std::string> aliased_paths(const std::vector<RepoFile>& files);
bool valid_repo(const std::string& r);
bool valid_word(const std::string& w);
// A repository's file path that stays inside a snapshot: '/' separated, no "..", nothing absolute.
bool safe_path(const std::string& p);
std::string url_path(const std::string& p);   // percent-encoded, '/' kept
std::string url_query(const std::string& s);  // percent-encoded query parameter value
std::string url_decode(const std::string& s);
bool hex_id(const std::string& s);
bool is_commit(const std::string& s);
std::string base_name(const std::string& path);
std::string format_gb(uint64_t n);

std::string hf_home();
std::vector<std::string> auth_headers(const ResolvedSetting& ep);
std::filesystem::path repo_dir(const std::string& repo);
std::string read_text(const std::filesystem::path& p);
bool has_size(const std::filesystem::path& path, uint64_t size);
// Whether a and b hold the same first `size` bytes (a standalone copy has no link back to its blob).
bool same_contents(const std::filesystem::path& a, const std::filesystem::path& b, uint64_t size);
// A revision's snapshot as the cache holds it; false where there is none, or (*why says so) its record of the Hub's
// paths that are one name on a case-insensitive file system (write_aliased's) cannot be read.
bool from_cache(const std::string& repo, const std::string& revision, Repo* out, const PathAllowFn& allow_path = {},
                const CacheFs* fs_ops = nullptr, std::string* why = nullptr);
void write_ref(const Repo& r);
// r.aliased (from the Hub's listing) kept beside the repository's snapshots (flyx-aliased/<commit>, written whole or
// not at all), for from_cache to read back offline; nothing written where the repository is not in the cache, and
// where r has none, a record there removed where it can be.  false: r's could not be kept (allow_path refuses it, a
// link at the repository, the record's directory or the record, a failed write).
bool write_aliased(const Repo& r, const PathAllowFn& allow_path);
bool place(const std::filesystem::path& blob, const std::filesystem::path& dst, std::string* err);

// A file's blob in the cache (blobs/<id>) and the file's length.
struct BlobFile {
  std::filesystem::path blob;
  uint64_t size = 0;
};
// Whether `available` bytes of free disk hold what fetching `files` still writes: each one's length, less what is on
// disk already (a whole blob all of it; a partial file a fetch resumes, its pieces in or the clusters it holds where
// that is more); false (*err says how much it needs and has) where they do not.
bool has_room(const std::string& repo, const std::vector<BlobFile>& files, uint64_t available, std::string* err);

}  // namespace flyx::hub::detail
