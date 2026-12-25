// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A small file's whole text, as the runtime reads /proc and /sys files (Linux).  Header-only so the CPU-only tests
// that build one runtime source alone share it.
#pragma once

#include <fstream>
#include <sstream>
#include <string>

namespace flyx::cuda {

// The file's bytes; empty where it cannot be opened.
inline std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

}  // namespace flyx::cuda
