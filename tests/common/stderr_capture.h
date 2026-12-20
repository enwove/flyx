// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The process's stderr (file descriptor 2) into `file` from a StderrCapture's construction to its first finish() or,
// where none was called, its destruction; finish() gives what was written there, the engine's log lines
// (core/os/log.h) and a backend's verbose report among it.  The backend's ABI gives no count of the rounds of
// several sequences the CUDA backend ran: a test that does not link the backend in has it from that report alone.
#pragma once

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace flyx::test {

class StderrCapture {
 public:
  explicit StderrCapture(const std::filesystem::path& file) : file_(file) {
    std::fflush(stderr);
#ifdef _WIN32
    saved_ = _dup(2);
    const int fd = _open(file.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY, 0644);
    _dup2(fd, 2);
    _close(fd);
#else
    saved_ = dup(2);
    const int fd = open(file.string().c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    dup2(fd, 2);
    close(fd);
#endif
  }
  std::string finish() {
    restore();
    std::ifstream in(file_);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }
  ~StderrCapture() { restore(); }

 private:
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

}  // namespace flyx::test

using flyx::test::StderrCapture;
