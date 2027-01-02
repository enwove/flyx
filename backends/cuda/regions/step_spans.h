// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prefill steps a program's nodes run in (paged::PagedPassScope's begin_step / end_step): which nodes each step
// covers, so that the pass-by-pass traversal (forward_nodes) and the layer-major one (forward_layer_major) open and
// close the same steps at the same nodes.
//
// A layer's step is bound for one weight layer: the blocks the load packs and binds together (weight_layers(),
// backends/cuda/loader/weight_layout.cpp: a mixer, the FFN after it, the hyper-connection MIX or READ before either and
// the WRITE after either, the PLE before the mixer's MIX or READ (or before the mixer), an MLP beside the experts).
// Its step therefore covers every node of that layer, from the first to the last, with whatever runs between them (an
// HC SCATTER, a tap), and then the rows the visit leaves (its taps, a SCATTER): no node of a layer runs outside the
// step bound for it, whatever the program puts between its blocks.  The embedding's step takes the rows after it (the
// HC EXPAND of its rows into the streams, the taps); the head's begins at its input (the AttnRes mix, output_hc's
// COLLAPSE or the head's HC READ, a tap through the head's norm) and ends at the head; the paged drafters' contexts
// share one.  output_hc's COLLAPSE and the head's READ are head leads: their weights are the head layer's (the head
// object's), and each runs in the head's step when the node right after it opens that step (a tap through the head's
// norm or the head), or in the drafters' contexts' where they follow it right away and read the head object too (an
// MTP's context takes the rows through the target head's norm: context_reads_head), so that the step binds it and the
// rows are there for every sub-pass's context; one that neither takes runs outside every step, where the head's weights
// are not bound, which leads_outside_steps names (pass_steps.cpp refuses a pass that leaves the head's READ there).  A
// PLE no weight layer takes, and the block that makes every layer's input of its own (Gemma 4's E2B / E4B), which none
// takes either (a layer_lead), runs in the step of the visit whose first node follows it right away.  Every other node,
// and a lead no such step follows, runs outside every step (pass.cpp maps its workspace apart: map_workspace_only).
// The manifests price the PLE in its layer's step and the COLLAPSE in the head's (models/common/decoder_tree.cpp).
//
// Plain C++ on block and node shapes: tests/backends/cuda/regions/step_spans_test.cpp checks it without a GPU.
#pragma once

#include "flyx/backend_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace flyx::cuda {

// ---- weight layers over blocks (weight_layers(), backends/cuda/loader/weight_layout.cpp) ---------------------------
enum class LayerPart : uint8_t { none, mixer, ffn, hc_mix, hc_tail, lead };
// the mixer or FFN itself, the HC MIX or READ before it, the HC WRITE after it, a beside MLP, a mixer's lead (PLE)
enum class LayerMember : uint8_t { none, anchor, hc_mix, tail, beside, lead };

// A block as the weight layers read it.
struct LayerBlock {
  // an attention, GDN or relative attention mixer; an MLP or MoE; an HC MIX, or a READ that is not the head's (a
  // body's input from the streams); an HC WRITE (a body's output into them); a PLE (a mixer's lead)
  LayerPart part = LayerPart::none;
  bool target = false;               // a target block the program runs (a drafter's blocks are not)
  int beside = -1;                   // an MoE's MLP beside its experts (Gemma 4's), a block of the MoE's layer
};

// The weight layer a block belongs to and the half of it the block runs in (an HC MIX: the half of the block after it).
struct LayerOwner {
  int layer = -1;
  LayerPart half = LayerPart::none;  // mixer or ffn
  LayerMember member = LayerMember::none;
};

struct WeightLayers {
  std::vector<LayerOwner> owner;         // per block
  std::vector<std::vector<int>> blocks;  // per dense layer: its blocks, in weight_layers()' order
  std::vector<char> has_mixer, has_ffn;  // per dense layer
  // The MTP block whose context opens a drafter context step (its layer two drafter_weights parts:
  // paged::paged_mtp_part_block), -1: none (an MTP context then runs outside every step, as before).
  int mtp_context_block = -1;
  // The MTP's context reads the head layer's weights (the target head's norm), so its step binds the head object, and a
  // head lead right before the contexts runs there.
  bool context_reads_head = false;
};

// weight_layers()' rule: a target mixer starts a layer, an FFN joins the mixer before it (else starts one of its own),
// the HC MIX or READ right before either (in block order) joins it, a target lead (PLE) right before a mixer's MIX or
// READ (or right before the mixer without one) joins the mixer's half, an MoE's beside MLP joins the MoE, and the HC
// WRITE after either (its next target block that is no beside MLP) joins its half as the tail.
inline WeightLayers block_weight_layers(const std::vector<LayerBlock>& b) {
  const int n = int(b.size());
  WeightLayers out;
  out.owner.assign(size_t(n), LayerOwner{});
  std::vector<char> beside(size_t(n), 0);
  for (int i = 0; i < n; ++i)
    if (b[size_t(i)].part == LayerPart::ffn && b[size_t(i)].beside >= 0 && b[size_t(i)].beside < n)
      beside[size_t(b[size_t(i)].beside)] = 1;
  bool awaiting_ffn = false;
  for (int i = 0; i < n; ++i) {
    const LayerBlock& blk = b[size_t(i)];
    if (!blk.target || beside[size_t(i)]) continue;
    if (blk.part != LayerPart::mixer && blk.part != LayerPart::ffn) continue;
    const bool mixer = blk.part == LayerPart::mixer;
    if (mixer || !awaiting_ffn) {
      out.blocks.emplace_back();
      out.has_mixer.push_back(0);
      out.has_ffn.push_back(0);
    }
    const int layer = int(out.blocks.size()) - 1;
    const bool mix = i > 0 && b[size_t(i - 1)].target && b[size_t(i - 1)].part == LayerPart::hc_mix;
    const int lead = mix ? i - 2 : i - 1;
    if (mixer && lead >= 0 && b[size_t(lead)].target && b[size_t(lead)].part == LayerPart::lead) {
      out.owner[size_t(lead)] = {layer, LayerPart::mixer, LayerMember::lead};
      out.blocks.back().push_back(lead);
    }
    if (mix) {
      out.owner[size_t(i - 1)] = {layer, blk.part, LayerMember::hc_mix};
      out.blocks.back().push_back(i - 1);
    }
    out.owner[size_t(i)] = {layer, blk.part, LayerMember::anchor};
    out.blocks.back().push_back(i);
    (mixer ? out.has_mixer : out.has_ffn).back() = 1;
    if (!mixer && blk.beside >= 0 && blk.beside < n) {
      out.owner[size_t(blk.beside)] = {layer, LayerPart::ffn, LayerMember::beside};
      out.blocks.back().push_back(blk.beside);
    }
    int next = i + 1;
    while (next < n && (!b[size_t(next)].target || beside[size_t(next)])) ++next;
    if (next < n && b[size_t(next)].part == LayerPart::hc_tail) {
      out.owner[size_t(next)] = {layer, blk.part, LayerMember::tail};
      out.blocks.back().push_back(next);
    }
    awaiting_ffn = mixer;
  }
  return out;
}

// ---- steps over a program's nodes ---------------------------------------------------------------------------------
enum class NodeKind : uint8_t {
  run,              // a RUN node of a block that is no embedding, head or SCATTER: its weight layer's (a PLE, an HC
                    // MIX, READ or WRITE the layer holds too), or free
  embed,            // the embedding
  head,             // the head
  scatter,          // an HC SCATTER (no weights): rows of the visit before it
  hc_expand,        // an HC EXPAND (no weights): the embedding's rows into the streams, the embedding step's tail
  layer_lead,       // a PLE no weight layer holds, every layer's inputs (Gemma 4's E2B / E4B): in the step of the
                    // visit whose first node follows it right away
  head_lead,        // output_hc's COLLAPSE or the head's HC READ (the head layer's weights): in the head's step, or in
                    // that of contexts that read the head's weights, when its first node follows right away; else
                    // outside every step (leads_outside_steps)
  tap,              // a feature tap of the rows as they are
  normed_tap,       // a tap through the head's norm (FLYX_TAP_NORMED): the head's input
  res_mix,          // the final AttnRes mix: the head's input
  pass_through,     // RES_RESET, LOOP_PRELUDE: a step neither begins nor ends at it
  loop_next,        // LOOP_NEXT, and any node no step runs across
  drafter_context,  // a paged drafter's context (its own step)
  other,            // runs outside every step (another context)
};

struct ProgramNode {
  NodeKind kind = NodeKind::other;
  int block = -1;  // run: the block (WeightLayers::owner's index)
};

inline constexpr size_t kNoNode = ~size_t(0);

struct StepSpan {
  int kind = FLYX_RES_STEP_LAYER;  // FLYX_RES_STEP_LAYER, _EMBED, _HEAD or _DRAFTER_CONTEXT
  int visit = -1;                  // a layer's: its visit, counted in program order from 0
  int layer = -1;                  // a layer's: its weight layer
  size_t begin = 0, end = 0;       // nodes [begin, end)
  size_t anchor = 0;               // a layer's mixer (else its first FFN, else its first node): classifies its loop rows
  size_t last_member = 0;          // the span's last node of its own (past it: the rows it leaves)
  size_t ffn_begin = kNoNode;      // a layer's first node of the FFN half, its HC MIX or READ where it has one (a
                                   // leaf-granularity plan's second step; the mixer's WRITE stays in the first)
};

struct StepPlan {
  std::vector<StepSpan> spans;
  std::vector<int> span_of;  // per node: the span covering it, -1 outside every step
  std::string error;         // a traversal no step order takes: the spans are not to be run
};

namespace step_spans_detail {
// The rows a span leaves after its last node of its own: a visit's taps and SCATTER, the embedding's taps, and the
// RES_RESET or LOOP_PRELUDE between them (a span ends at its last tail node, never at a pass-through).
inline bool tail_of(int span_kind, NodeKind k) {
  if (span_kind == FLYX_RES_STEP_LAYER)
    return k == NodeKind::scatter || k == NodeKind::tap || k == NodeKind::pass_through;
  if (span_kind == FLYX_RES_STEP_EMBED)
    return k == NodeKind::hc_expand || k == NodeKind::tap || k == NodeKind::pass_through;
  return false;
}
}  // namespace step_spans_detail

// The steps of a program's nodes in order.  Nodes between two nodes of one span are the span's (a free block's
// weights stay resident: no weight layer holds them); nodes past a span's last node of its own are its tail while they
// are rows it leaves, and outside every step from the first that is not.  A lead is the span's first node when the node
// right after it opens the span (of the lead's own kind: a visit for PLE; the head, or contexts that read the head's
// weights, for a COLLAPSE or the head's READ), else outside.
inline StepPlan plan_steps(const std::vector<ProgramNode>& nodes, const WeightLayers& wl) {
  using step_spans_detail::tail_of;
  StepPlan out;
  const size_t n = nodes.size();
  out.span_of.assign(n, -1);
  int open = -1;
  bool has_mixer = false, has_ffn = false;  // the open layer span's mixer and FFN, seen
  int visits = 0;
  auto fail = [&](const std::string& why) {
    if (out.error.empty()) out.error = why;
  };
  auto close = [&](size_t upto) {
    if (open < 0) return;
    StepSpan& sp = out.spans[size_t(open)];
    size_t end = sp.last_member + 1;
    for (size_t k = end; k < upto && tail_of(sp.kind, nodes[k].kind); ++k)
      if (nodes[k].kind != NodeKind::pass_through) end = k + 1;
    sp.end = end;
    if (sp.kind == FLYX_RES_STEP_LAYER) {
      const size_t l = size_t(sp.layer);
      if (wl.has_mixer[l] && !has_mixer)
        fail("visit " + std::to_string(sp.visit) + " of weight layer " + std::to_string(sp.layer) +
             " runs none of its mixer: the mixer runs outside the step bound for the layer");
      if (wl.has_ffn[l] && !has_ffn)
        fail("visit " + std::to_string(sp.visit) + " of weight layer " + std::to_string(sp.layer) +
             " ends before its FFN: the FFN runs outside the step bound for the layer");
    }
    for (size_t k = sp.begin; k < end; ++k) out.span_of[k] = open;
    open = -1;
  };
  // The lead right before node i, when it is of `kind` (PLE for a visit; a COLLAPSE or the head's READ for the head and
  // for contexts that read its weights): the span's first.
  auto lead_of = [&](size_t i, NodeKind kind) { return i > 0 && nodes[i - 1].kind == kind ? i - 1 : i; };
  auto start = [&](int kind, size_t i, size_t from) {
    close(from);
    StepSpan sp;
    sp.kind = kind;
    sp.begin = from;
    sp.anchor = sp.last_member = i;
    out.spans.push_back(sp);
    open = int(out.spans.size()) - 1;
  };
  auto in_open = [&](int kind) { return open >= 0 && out.spans[size_t(open)].kind == kind; };
  for (size_t i = 0; i < n; ++i) {
    const ProgramNode& nd = nodes[i];
    switch (nd.kind) {
      case NodeKind::run: {
        const LayerOwner own =
            nd.block >= 0 && size_t(nd.block) < wl.owner.size() ? wl.owner[size_t(nd.block)] : LayerOwner{};
        if (own.layer < 0) break;  // a free block: the open span's if one of its nodes follows
        const bool mixer_half = own.half == LayerPart::mixer;
        // A node of a half the open visit has run already is the layer's next visit (a loop over the same blocks); a
        // half's beside MLP and its WRITE, which run after its body, never are.
        const bool again = own.member != LayerMember::beside && own.member != LayerMember::tail &&
                           (mixer_half ? has_mixer || has_ffn : has_ffn);
        if (!in_open(FLYX_RES_STEP_LAYER) || out.spans[size_t(open)].layer != own.layer || again) {
          start(FLYX_RES_STEP_LAYER, i, lead_of(i, NodeKind::layer_lead));
          StepSpan& sp = out.spans.back();
          sp.visit = visits++;
          sp.layer = own.layer;
          has_mixer = has_ffn = false;
          if (!mixer_half && wl.has_mixer[size_t(own.layer)])
            fail("visit " + std::to_string(sp.visit) + " of weight layer " + std::to_string(own.layer) +
                 " begins in its FFN half: the layer's mixer runs in another step");
        }
        StepSpan& sp = out.spans[size_t(open)];
        sp.last_member = i;
        if (!mixer_half && sp.ffn_begin == kNoNode) sp.ffn_begin = i;
        if (own.member == LayerMember::anchor) {
          if (mixer_half) {
            has_mixer = true;
            sp.anchor = i;
          } else {
            if (!has_mixer && !has_ffn) sp.anchor = i;
            has_ffn = true;
          }
        }
        break;
      }
      case NodeKind::embed: start(FLYX_RES_STEP_EMBED, i, i); break;
      case NodeKind::res_mix: start(FLYX_RES_STEP_HEAD, i, i); break;
      case NodeKind::normed_tap:
      case NodeKind::head:
        if (in_open(FLYX_RES_STEP_HEAD)) out.spans[size_t(open)].last_member = i;
        else start(FLYX_RES_STEP_HEAD, i, lead_of(i, NodeKind::head_lead));
        break;
      case NodeKind::drafter_context:
        if (in_open(FLYX_RES_STEP_DRAFTER_CONTEXT)) out.spans[size_t(open)].last_member = i;
        else start(FLYX_RES_STEP_DRAFTER_CONTEXT, i, wl.context_reads_head ? lead_of(i, NodeKind::head_lead) : i);
        break;
      case NodeKind::loop_next: close(i); break;
      default: break;  // scatter, hc_expand, a lead, tap, pass_through, other: the open span's interior, its tail, a
                       // span's lead (taken by the node after it), or outside
    }
  }
  close(n);
  return out;
}

// The leads of `kind` (layer_lead, head_lead) a plan leaves outside every step: each runs where no step binds the
// weights of the layer it leads, so a lead whose weights a weight layer holds (output_hc's COLLAPSE and the head's
// READ, the head's) must never be one of them.
inline std::vector<size_t> leads_outside_steps(const std::vector<ProgramNode>& nodes, const StepPlan& plan,
                                               NodeKind kind) {
  std::vector<size_t> out;
  for (size_t i = 0; i < nodes.size() && i < plan.span_of.size(); ++i)
    if (nodes[i].kind == kind && plan.span_of[i] < 0) out.push_back(i);
  return out;
}

// Lookahead for node `i` on one sub-pass of a layer-major pass (regions/pass.cpp forward_layer_major):
//   none        clear every lookahead field (no valid next node, or crossing a boundary where nothing carries);
//   same_span   the next node executing on this sub-pass runs immediately next inside the same StepSpan with no other
//               sub-pass in between, so full lookahead applies (matching forward_nodes);
//   hc_scatter  node `i` is FLYX_HC_SCATTER and the next node executing on this sub-pass lies in a later span (or is a
//               free node) and consumes a deferred scatter (fused HC_MIX / HC_COLLAPSE / PLE).  Carried per-sub-pass
//               buffers (b.x, b.hc_wide, b.hc_inject) survive across span boundaries whenever Class 5 paged rows are
//               inactive (!rows_active), while scratch buffers (L.scratch, moe_sc) do not, so only the HC-scatter
//               lookahead is exposed across that boundary.
enum class LayerMajorLookaheadKind : uint8_t { none, same_span, hc_scatter };

struct LayerMajorLookahead {
  LayerMajorLookaheadKind kind = LayerMajorLookaheadKind::none;
  size_t next_node = kNoNode;
};

template <class RunsFn, class TakesScatterFn>
inline LayerMajorLookahead layer_major_lookahead(size_t i, size_t nodes, const std::vector<int>& span_of,
                                                 bool allow_same_span, bool rows_active, bool cur_is_hc_scatter,
                                                 RunsFn&& runs_for_sub, TakesScatterFn&& takes_hc_scatter) {
  size_t next_i = kNoNode;
  for (size_t k = i + 1; k < nodes; ++k) {
    if (runs_for_sub(k)) {
      next_i = k;
      break;
    }
  }
  if (next_i == kNoNode) return {};
  const int cur_span = i < span_of.size() ? span_of[i] : -1;
  const int next_span = next_i < span_of.size() ? span_of[next_i] : -1;
  if (allow_same_span && cur_span >= 0 && cur_span == next_span)
    return {LayerMajorLookaheadKind::same_span, next_i};
  if (!rows_active && cur_is_hc_scatter && takes_hc_scatter(next_i))
    return {LayerMajorLookaheadKind::hc_scatter, next_i};
  return {};
}

}  // namespace flyx::cuda
