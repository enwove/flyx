// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The file system as code asks it whose policy is tested without one (what of a model cache or a models directory is
// touched, links, bounds): every member is the real operation until a test replaces it.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <system_error>

namespace flyx::os {

// A symbolic link or, on Windows, a directory junction; false for a path that does not exist.
bool is_symlink_or_junction(const std::filesystem::path& p, std::error_code& ec);
// The entries of directory `p`, one by one, until `visit` returns false.  `ec`: what kept some of them from it.
void for_each_dir_entry(const std::filesystem::path& p, const std::function<bool(const std::filesystem::path&)>& visit,
                        std::error_code& ec);

struct FsOps {
  using path = std::filesystem::path;
  using error = std::error_code;

  std::function<bool(const path&, error&)> is_symlink = is_symlink_or_junction;
  std::function<bool(const path&, error&)> is_directory = [](const path& p, error& ec) {
    return std::filesystem::is_directory(p, ec);
  };
  std::function<bool(const path&, error&)> is_regular_file = [](const path& p, error& ec) {
    return std::filesystem::is_regular_file(p, ec);
  };
  std::function<uint64_t(const path&, error&)> file_size = [](const path& p, error& ec) {
    return uint64_t(std::filesystem::file_size(p, ec));
  };
  std::function<std::filesystem::file_time_type(const path&, error&)> last_write_time = [](const path& p, error& ec) {
    return std::filesystem::last_write_time(p, ec);
  };
  std::function<path(const path&, error&)> weakly_canonical = [](const path& p, error& ec) {
    return std::filesystem::weakly_canonical(p, ec);
  };
  std::function<void(const path&, const std::function<bool(const path&)>&, error&)> for_each_dir_entry =
      os::for_each_dir_entry;
};

}  // namespace flyx::os
