// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The programs of a model: what runs around its layers is the same for every architecture, which gives the layers.
#pragma once

#include <string>
#include <vector>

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
    if (!tap_opens_head_) drafters_reg_.emit_contexts(&p);
    p.push_back({FLYX_NODE_RUN, head_, 1, 0});
    if (tap_opens_head_) drafters_reg_.emit_contexts(&p);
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

  int embed_ = -1, head_ = -1;
  drafters::DrafterRegistry drafters_reg_;
  // The head's step begins with a tap (of the rows after the output norm): a prompt pass's contexts, which read the
  // taps alone, come after the head, so that the step stays whole.
  bool tap_opens_head_ = false;
};

}  // namespace flyx::models::common
