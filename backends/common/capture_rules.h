// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a prompt pass may copy of its activations (flyx_prefill_input::capture), for every backend in one place.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "core/interfaces/projections.h"
#include "flyx/backend_abi.h"

namespace flyx::backends {

class CaptureRules {
 public:
  CaptureRules() = default;
  explicit CaptureRules(const flyx_model_desc& d) : blocks_(size_t(d.n_blocks)) {
    for (size_t b = 0; b < blocks_.size(); ++b)
      for (size_t proj = 0; proj < blocks_[b].size(); ++proj)
        blocks_[b][proj] = interfaces::projection(d.blocks[b], int32_t(proj));
  }

  // A hook's projection, of a capture that refusal() took.
  const interfaces::Projection& projection(const flyx_activation_hook& h) const {
    return blocks_[size_t(h.block)][size_t(h.proj)];
  }

  // Why a pass cannot give `cap`; empty where it can, or where there is none.
  std::string refusal(const flyx_activation_capture* cap) const {
    if (!cap) return {};
    if (cap->n_hooks < 0 || (cap->n_hooks > 0 && !cap->hooks)) return "invalid capture hooks";
    if (cap->n_positions < 0 || (cap->n_positions > 0 && !cap->positions)) return "invalid capture positions";
    for (int32_t i = 0; i < cap->n_positions; ++i)
      if (cap->positions[i] < 0 || (i > 0 && cap->positions[i] <= cap->positions[i - 1]))
        return "capture positions must be non-negative and strictly ascending";
    for (int32_t i = 0; i < cap->n_hooks; ++i)
      if (const std::string why = refusal(cap->hooks[i]); !why.empty())
        return "capture hook " + std::to_string(i) + ": " + why;
    return {};
  }

 private:
  static bool flag(int32_t v) { return v == 0 || v == 1; }

  std::string refusal(const flyx_activation_hook& h) const {
    if (h.block < 0 || size_t(h.block) >= blocks_.size()) return "block out of range";
    if (!flag(h.want_in) || !flag(h.want_out) || (!h.want_in && !h.want_out)) return "want_in/want_out invalid";
    if ((h.want_in && !h.in_dst) || (h.want_out && !h.out_dst)) return "no destination buffer";
    if (h.proj < 0 || size_t(h.proj) >= kProjections) return "projection out of range";
    const char* const missing = projection(h).missing;
    if (!missing) return {};
    return "block " + std::to_string(h.block) + " has no projection " + std::to_string(h.proj) + ": " + missing;
  }

  static constexpr size_t kProjections = size_t(FLYX_PROJ_MLP_DOWN) + 1;
  std::vector<std::array<interfaces::Projection, kProjections>> blocks_;  // by block and flyx_proj_kind
};

}  // namespace flyx::backends
