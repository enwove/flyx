// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which bytes of a split GGUF are a table the load keeps off the GPU (host memory or a disk mapping), read from its
// parts' headers alone: what says whether the model fits this machine.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "apps/common/model_source.h"

namespace flyx::server {

// A table the load reads from a GGUF's file (interfaces::ple_table_name; llama.cpp's PLE-only split, as Qwen4's GGUFs
// keep their n-gram table in their last file) as its split's parts past the first say it: the bytes of the part that
// holds nothing but it, and the largest part whose header was not read (that table or weights: plan::FileBytes).
struct TableBytes {
  uint64_t bytes = 0, unread = 0;
};

// The table a GGUF on disk keeps in parts of its own (`parts`: every file of it, as gguf_part_paths names them), of
// architecture `arch` (its first part's; "" where not read: every later part may hold the table).
TableBytes local_table_bytes(const std::vector<std::string>& parts, const std::string& arch,
                             const apps::PathAllowFn& allow);

// The table a Hub GGUF `c` keeps in parts of its own, its GGUFs of architecture `arch` ("" where not known: every part
// past the first may hold the table).
TableBytes split_table(const hub::Repo& r, const hub::GgufChoice& c, const std::string& arch,
                       const apps::PathAllowFn& allow);

}  // namespace flyx::server
