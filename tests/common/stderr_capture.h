// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The process's stderr (file descriptor 2) into `file` from a StderrCapture's construction to its first finish() or,
// where none was called, its destruction, the process's id in the file's name: tests that run at once and name the same
// file keep apart.  finish() gives what was written there, the engine's log lines
// (core/os/log.h) and a backend's verbose report among it.  The backend's ABI gives no count of the rounds of
// several sequences the CUDA backend ran: a test that does not link the backend in has it from that report alone.
#pragma once

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace flyx::test {

class StderrCapture {
 public:
  explicit StderrCapture(const std::filesystem::path& file) : file_(file.string() + "." + std::to_string(process())) {
    std::fflush(stderr);
#ifdef _WIN32
    saved_ = _dup(2);
    const int fd = _open(file_.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY, 0644);
    _dup2(fd, 2);
    _close(fd);
#else
    saved_ = dup(2);
    const int fd = open(file_.string().c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    dup2(fd, 2);
    close(fd);
#endif
  }
  std::string finish() {
    restore();
    std::ifstream in(file_);
    std::string text(std::istreambuf_iterator<char>(in), {});
    in.close();
    std::error_code gone;
    std::filesystem::remove(file_, gone);
    return text;
  }
  ~StderrCapture() { restore(); }

 private:
  static int process() {
#ifdef _WIN32
    return _getpid();
#else
    return getpid();
#endif
  }
  // fd 2 back to what it was, once.
  void restore() {
    if (saved_ < 0) return;
    std::fflush(stderr);
#ifdef _WIN32
    _dup2(saved_, 2);
    _close(saved_);
#else
    dup2(saved_, 2);
    close(saved_);
#endif
    saved_ = -1;
  }

  std::filesystem::path file_;
  int saved_ = -1;
};

// The number the backend's report (verbose) gives right before `key`, summed over the report's
// lines that have it; -1 where none does.
inline long reported_before(const std::string& log, const std::string& key) {
  long total = -1;
  for (size_t at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    size_t b = at;
    while (b > 0 && log[b - 1] >= '0' && log[b - 1] <= '9') --b;
    if (b < at) total = std::max(total, 0L) + std::stol(log.substr(b, at - b));
  }
  return total;
}

}  // namespace flyx::test

using flyx::test::StderrCapture;
using flyx::test::reported_before;
