// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>
#include "core/interfaces/model.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct Plans {
  flyx_plan* prefill = nullptr;
  flyx_plan* vision = nullptr;

  std::vector<int> widths;
  std::vector<int> drafters;
  std::vector<bool> drafter_trees;
  std::vector<flyx_plan*> rounds;

  std::vector<int> given_widths;
  std::vector<flyx_plan*> given;

  std::vector<int> tree_widths;
  std::vector<flyx_plan*> trees;

  std::vector<flyx_plan*> adaptive;
  std::vector<std::vector<int>> adaptive_checkpoints;

  bool oom = false;

  int widest() const;

  int widest_round_rows() const;
  void clear_handles();
};

const std::vector<int>& given_widths();
const std::vector<int>& wide_given_widths();
const std::vector<int>& tree_widths();
const std::vector<int>& draft_tree_widths();
int expected_round_rows(const interfaces::Model&, bool speculative, int fixed_width, bool adaptive);

}  // namespace flyx::plan
