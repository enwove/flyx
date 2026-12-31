// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/fs_ops.h"

namespace flyx::os {

namespace fs = std::filesystem;

bool is_symlink_or_junction(const fs::path& p, std::error_code& ec) {
  const fs::file_status st = fs::symlink_status(p, ec);
  if (st.type() == fs::file_type::not_found) {
    ec.clear();
    return false;
  }
  if (ec) return false;
  if (fs::is_symlink(st)) return true;
#if defined(_MSC_VER)
  if (st.type() == fs::file_type::junction) return true;
#endif
  // Fallback for Windows STLs where NTFS directory junctions report a non-directory, non-regular file_type.
  if (st.type() != fs::file_type::directory && st.type() != fs::file_type::regular) {
    std::error_code e2;
    return fs::is_directory(p, e2) && !e2;
  }
  return false;
}

void for_each_dir_entry(const fs::path& p, const std::function<bool(const fs::path&)>& visit, std::error_code& ec) {
  for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec))
    if (!visit(it->path())) return;
}

}  // namespace flyx::os
