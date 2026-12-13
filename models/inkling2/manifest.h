// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2's resource manifest (core/interfaces/resource_manifest.h): the objects it owns and the steps it runs, in
// execution order, with sizes as functions of the plan's variables.
//
// 48 logical visits of 24 physical layers: the prelude (physical layers 0..core_start - 1) once, the core
// (core_start..core_end - 1) n_passes times, the coda (core_end..) once.  A visit is one layer step: attention and
// the routed MoE, with their bank mixing and (in the looped passes) loop control inside it.  Ownership:
//   * dense weights and expert groups: the physical layer (its visits read the same objects);
//   * K/V (exact, and the 2-bit draft where used) and ShortConv state: the visit;
//   * the rows a visit outputs (hidden, and the pending post-convolution rows the next visit's first kernel folds
//     in): the visit.  Nothing is copied: the AttnRes bank entries, the prelude copy, the loop bank and the loop
//     output are the hidden rows of the visits that produced them, and the visits that read them name those
//     objects (`bank_entries`, `loop_entries`).  A pushing visit's entry is its own input rows.
//   * feature taps (a drafter's input): the visit that writes them; read by the drafter's steps only;
//   * the step's workspace: the largest of its ops, beside the loop messages that live through the whole layer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"

namespace flyx::models::inkling2 {

// One logical visit, from the blocks of the description.
struct VisitShape {
  int physical_layer = 0;
  int pass = 0;               // 0: prelude, first pass of the core and coda; 1.. the looped passes of the core
  bool res_push = false;      // the visit's input rows join the AttnRes bank
  int window = 0;             // sliding-window layer: its window; 0: global
  int loop_rank = 0;          // > 0: a looped visit (loop messages, loop control)
  int n_heads = 0, n_kv = 0, head_dim = 0, d_rel = 0, conv = 0;
  int n_experts = 0, top_k = 0, inter = 0;
};

// A tap a drafter reads: the rows after `after_visits` visits (0: the embedding's output), through the output norm
// where `normed` (then after the last visit's bank mixing, in the head's step).
struct TapShape {
  int after_visits = 0;
  bool normed = false;
};

// A DSpark block drafter (hidden, heads and tap count as its block declares them).
// One drafter_weights object: a drafter block's shared weights or one of its layers'
// (models/drafters/drafter_tree.h, DrafterWeightPart), in the binding's order.
struct DrafterPartShape {
  std::string name;
  uint64_t bytes = 0;
  bool read_by_context = true;  // the prefill context step reads it (the draft round reads every part)
  bool context_reads_target_head = false;
  interfaces::EmbedRead draft_embed_read = interfaces::EmbedRead::none;
  interfaces::EmbedRead context_embed_read = interfaces::EmbedRead::none;
};

struct DrafterShape {
  bool present = false;
  int hidden = 0, n_heads = 0, n_kv = 0, head_dim = 0, inter = 0, layers = 0, block = 0, n_taps = 0;
  int markov_rank = 0, vocab_out = 0;
  int stage_taps = 0, ckv_layers = 1;
  std::vector<int> window;       // per layer, 0: full
  std::vector<DrafterPartShape> parts;  // its weights, one object each (part = index)
};

struct Layout {
  int hidden = 0, vocab = 0;
  int core_start = 0, core_end = 0, n_passes = 0;
  std::vector<VisitShape> visits;
  std::vector<uint64_t> dense_bytes;    // per physical layer: everything but the routed experts
  std::vector<uint64_t> expert_bytes;   // per physical layer: all its routed experts, scales included
  uint64_t embed_bytes = 0, head_bytes = 0;
  std::vector<TapShape> taps;
  DrafterShape drafter;
};

// The manifest for `request`: a prefill's row chunks (pass by pass or layer by layer) or one decode round, every
// visit a step.
interfaces::ResourceManifest build_manifest(const Layout& layout, const interfaces::ManifestRequest& request);

// Bytes of one visit's workspace ops for `rows` rows, for tests and the audit's detail tables.
std::vector<interfaces::WorkspaceOp> visit_workspace_ops(const VisitShape& v, int hidden, int rows, bool prefill);

}  // namespace flyx::models::inkling2
