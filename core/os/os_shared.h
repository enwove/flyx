// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What os_posix.cpp and os_windows.cpp share of os.h's functions (os.cpp).
#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace flyx::os {

// The first non-empty answer of `in_dir`, asked of `sibling_dir`, then of each entry of `path_env` (`separator` between
// them); "" where none has one.
std::string first_in_dirs(std::string_view sibling_dir, std::string_view path_env, char separator,
                          const std::function<std::string(std::string_view dir)>& in_dir);

// Where capture_stderr's lines go: its reader thread feeds the bytes as they come, any thread may replace the sink.
class CapturedLines {
 public:
  using Sink = std::function<void(const std::string& line)>;
  void set_sink(Sink sink);
  // Hands every line that ends in these bytes to the sink, without its line end.
  void feed(const char* bytes, size_t n);
  // The bytes after the last line end, a line too.
  void finish();

 private:
  void deliver();
  std::mutex mu_;  // guards sink_
  Sink sink_;
  std::string line_;  // the reader thread's
};

}  // namespace flyx::os
