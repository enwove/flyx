// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The programs of a model: what runs around its layers is the same for every architecture, which gives the layers.
#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "models/common/model_tree_builder.h"
#include "models/drafters/registry.h"
#include "models/model.h"

namespace flyx::models::common {

class ProgramModel : public Model {
 public:
  using Model::Model;

  // A prompt pass: the embedding, the layers, the head on the last row, and the drafters' contexts.
  std::vector<flyx_node> prefill_program() const final {
    std::vector<flyx_node> p = {{FLYX_NODE_RUN, embed_, 0, 0}};
    add_layers(&p, /*prefill=*/true);
    if (!tap_objects_) drafters_reg_.emit_contexts(&p);
    p.push_back({FLYX_NODE_RUN, head_, 1, 0});
    if (tap_objects_) drafters_reg_.emit_contexts(&p);
    return p;
  }
  // Plain decoding (width 0), a round of given drafts (prompt lookup) or of drafter `d`'s.
  std::vector<flyx_node> round_program(int width, int d, bool given) const final {
    std::vector<flyx_node> p;
    if (width > 0)
      p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                        : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
    p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
    add_layers(&p, /*prefill=*/false);
    p.push_back({FLYX_NODE_RUN, head_, 0, 0});
    p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
    p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
    drafters_reg_.emit_contexts(&p);
    return p;
  }

 protected:
  // What runs between the embedding and the head, with the drafters' taps, in a prompt pass or in a round.
  virtual void add_layers(std::vector<flyx_node>* p, bool prefill) const = 0;

  // The drafters the options choose, their own configs checked before the target's tensors are bound, and how its NVFP4
  // weights read their inputs.  False with *err where the options name what the model does not have.
  bool choose(const ModelFile& file, const ModelOptions& o, const drafters::TargetSpec& target,
              std::vector<Drafter>* chosen, std::string* err) {
    if (!choose_drafters(o, drafters_reg_.sources(), chosen, err)) return false;
    drafters_reg_.validate_selected(file, *chosen, target);
    return tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err);
  }
  // The chosen drafters' blocks, once the target's embedding and head are.
  void attach(const std::vector<Drafter>& chosen, const ModelFile& file, drafters::TargetSpec& target,
              const drafters::MtpHooks* mtp = nullptr) {
    target.embed = embed_;
    target.head = head_;
    for (Drafter kind : chosen) {
      DrafterReach reach;
      const int block = drafters_reg_.attach(kind, file, tables_, target, mtp, &reach);
      add_drafter(kind, block, reach);
    }
  }

  // The distinct taps of a prompt pass in the program's order, as the backends number them, each with the visits begun
  // before it (`opens`: whether a block is the first of a visit).
  std::vector<FeatureTap> feature_taps(const std::function<bool(int block)>& opens) const {
    std::vector<FeatureTap> out;
    std::vector<std::pair<int, int>> seen;
    int visits = 0;
    for (const flyx_node& n : prefill_program()) {
      if (n.kind == FLYX_NODE_RUN && opens(n.block)) ++visits;
      const std::pair<int, int> at{visits, n.arg1};
      if (n.kind != FLYX_NODE_TAP || std::find(seen.begin(), seen.end(), at) != seen.end()) continue;
      seen.push_back(at);
      out.push_back({visits, (n.arg1 & FLYX_TAP_NORMED) != 0});
    }
    return out;
  }

  int embed_ = -1, head_ = -1;
  drafters::DrafterRegistry drafters_reg_;
  // Whether the manifests state the drafters' taps as objects, each written in the step it runs in (else they are rows
  // the pass keeps).  The head's step begins with one then (of the rows after the output norm), and a prompt pass's
  // contexts, which read the taps alone, come after the head, so that the step stays whole.
  bool tap_objects_ = false;
};

}  // namespace flyx::models::common
