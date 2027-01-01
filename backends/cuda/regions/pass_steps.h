// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prefill pass's steps (step_spans.h): which of its nodes run and on which rows, the workspace each carves, and the
// steps its traversal (pass.cpp) opens for them, in order.
#pragma once

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/regions/step_spans.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"

#include <cstddef>
#include <span>
#include <vector>

namespace flyx::cuda {

// A prefill pass that samples nothing skips the blocks only the head reads (FLYX_RUN_SAMPLED), unless a drafter's ring
// keeps a row of it, activation capture is active, or teacher-forcing scoring is active.
bool skipped_node(const Pass& ps, size_t i);

// The rows a pass that samples runs those blocks on, its last: the fewest that compute as a pass and not as a round
// (numerics.md: K), so the row it samples has the bits every row of the pass would give it.
inline constexpr int kSampledRows = FLYX_MAX_ROWS + 1;

// A pass that samples runs those blocks on its last kSampledRows rows alone, as a sub-pass of those rows at its
// position: the head reads the last row of them and no other, and no cache holds any.  The nodes of [begin, end) it
// runs so, marked (none: empty).  Where every block updates the one float32 residual in place and the blocks are
// attentions over caches on the device and MLPs.  Elsewhere they run on every row, the same bits: option
// sampled_last=0, residual banks, hyper-connection streams or a bf16 residual, K/V in host memory or an indexed
// attention (the pass stages them for all its rows), and a row a drafter's ring keeps.
std::vector<char> last_rows_nodes(const Pass& ps, size_t begin, size_t end);

// A node's workspace op on `rows` rows (leave: none, the node runs on what is bound).
struct NodeOp {
  WorkspaceOpKind kind = WorkspaceOpKind::generic;
  bool is_global = true, has_loop = false, leave = false;
  int moe_experts = 0, op_rows = 0;
  bool operator==(const NodeOp&) const = default;
};

NodeOp node_op(const flyx_bmodel* m, const flyx_node& nd, const Block* blk, int rows);
// What it carves, of a pass of `enclosing` rows (0: its own).
size_t op_bytes(const flyx_bmodel* m, const NodeOp& op, int enclosing);

// The rows a node runs on in a (sub-)pass of `rows` from pass row `first`: a DFlash2/DSpine context, the rows of its
// pass's tap window (draft_context; paged taps or not, the last op_sizing::ring_context_rows of the pass beside a
// context ring; 0: the slice opens no context step, as its manifest has none), else every row.
int node_rows(const PagedTapWindow& taps, const flyx_node& nd, const Block* blk, int first, int rows);

bool hc_side_read(const Block* b);

// A prefill pass's steps: its spans (node indices relative to the pass's first node) and, in the order the traversal
// opens them, every step's identity and the workspace its nodes carve at their widest (op_bytes).
// PagedPassScope::admit checks the list against the plan before any of the pass's work; the traversal opens each step
// with its entry, in turn.
struct PrefillSteps {
  StepPlan plan;
  std::vector<paged::StepNeed> needs;
  std::vector<size_t> first_need, need_count;  // per span: its entries of needs
  std::vector<char> need_loop;                 // per span: its anchor's loop rows (PagedRowPassScope::bind_step)
  std::vector<char> idle;                      // per span (pass by pass): the pass skips every node of it
};

// Pass by pass: each span once, as slice 0, at its nodes' widest carve (a node the pass skips carves nothing, one it
// runs on its last rows alone, last_rows_nodes, those rows').
PrefillSteps pass_prefill_steps(const Pass& ps, size_t begin, size_t end, const std::vector<char>& skipped,
                                const std::vector<char>& last_rows, const PagedTapWindow& taps);

// The steps a prefill pass over `nodes` opens, each at the widest carve of its nodes on `rows` rows of a pass of
// `pass_rows`: what a plan reserves for the pass's steps before there is a pass.  No list above needs more: a pass
// skips nodes or runs them on fewer rows.  Throws where the backend runs no such program.
std::vector<flyx_step_workspace> step_workspaces(const flyx_bmodel* m, std::span<const flyx_node> nodes, int rows,
                                                 int pass_rows);

// The head of the pass's last row runs in a layer-major pass's last sub-pass alone.
bool last_row_head(const flyx_node& nd, const Block* blk);

// The streams collapsed into the head's input, a head span's lead: output_hc's COLLAPSE, or a static wide residual's
// READ (the head's: a body's READ runs in its layer's span).
bool head_hc_collapse(const flyx_node& nd, const Block* blk);

// When a head span holds only its collapse (output_hc's COLLAPSE, the head's READ) and a last-row HeadBlock (no
// post-norm tap or res_mix reading collapsed x on earlier sub-passes), the collapse also runs on the last sub-pass
// alone, matching tree_steps.cpp's single-slice head step.
bool span_skips_collapse_before_last(const flyx_plan* p, const StepSpan& sp);

// Layer-major: each span over the sub-passes in turn, one step a sub-pass any of its nodes runs in, at the widest carve
// of the nodes it runs there.  The layer-major refusal's topologies (layer_major_model_takes) are refused here again:
// a pass of them is not written for sub-passes, whatever chose it.
PrefillSteps layer_major_prefill_steps(const Pass& ps, const std::vector<Pass>& sub, const std::vector<int>& first,
                                       const PagedTapWindow& taps);

// The step `sp` opens next: needs[cursor], which the traversal consumes in order (the list its admission checked).
const paged::StepNeed& take_need(const PrefillSteps& steps, size_t* cursor, const StepSpan& sp, int slice);

}  // namespace flyx::cuda
