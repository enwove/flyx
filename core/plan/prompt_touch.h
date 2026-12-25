// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The share of a layer's routed experts a prompt pass touches, as measured (core/plan/).
//
// A pass of N rows routes each row to top_k of a layer's experts, and a pass that reads the cold experts from host
// memory moves the ones it touches at all.  The model's share (op_sizing::expected_expert_touch_share) takes the rows
// as independent uniform draws; a prompt's rows route alike, so its passes touch fewer: about two thirds of a large
// model's cold experts at 1K rows, where the uniform share is 1.  This table keeps, per layer and per power of two of
// a pass's rows, how often each expert was touched by the passes of that size (the router's hit counts the backend
// reports, read once a prompt: only a prompt that ran as one pass gives a pass's touch), and answers the expected
// share of a range of experts a pass of that size touches.  A size with no pass measured has no answer: its passes
// keep the model's share.
//
// Pure math: no model family, no backend.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

class PromptTouchTable {
 public:
  // One prompt pass of `rows` rows on `phys_layer`: counts[e] > 0 marks expert e touched.  A pass that routed nothing
  // on the layer is no observation.
  void observe(int phys_layer, int rows, std::span<const uint64_t> counts);

  // The expected share of experts [first, first + count) of `phys_layer` that a pass of `rows` rows touches, from the
  // passes measured at the same power of two of rows; nullopt where none was.
  std::optional<double> share(int phys_layer, int rows, int first, int count) const;

  // Moves when the shares answered change: a size's first prompt, its mean share moving by more than kRepriceDrift,
  // or every kWindow of its prompts.  What was priced with the table holds until it moves.
  uint64_t version() const { return version_; }
  bool empty() const { return buckets_.empty(); }
  void clear();

  static constexpr int kWindow = 8;              // the last kWindow prompts of a size weigh alike
  static constexpr double kRepriceDrift = 0.02;  // of a size's mean touched share

 private:
  struct Bucket {
    std::vector<double> touched;  // per expert: the share of the size's prompts that touched it (running mean)
    std::vector<double> priced;   // what share() answers: `touched` when the version last moved
    double priced_mean = 0.0;
    int prompts = 0;
  };
  std::map<std::pair<int, int>, Bucket> buckets_;  // (physical layer, floor(log2(rows)))
  uint64_t version_ = 0;
};

// A prompt manifest's routed experts read in place billed at the measured share a pass of the step's rows touches
// (`touch`), where prompts of that size were measured: each expert use's read_in_place_bytes becomes its bytes times
// that share.  A step of more rows than one MoE slice (op_sizing::kMoePrefillSliceRows), and a size not measured,
// keep the model's share.
void price_measured_expert_touch(interfaces::ResourceManifest* manifest, const PromptTouchTable& touch);

}  // namespace flyx::plan
