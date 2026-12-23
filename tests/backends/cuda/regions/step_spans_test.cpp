// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prefill steps of a program's nodes (backends/cuda/regions/step_spans.h): every node of a weight layer runs while
// a step bound for that layer is open, whatever the program puts between the layer's blocks (an HC SCATTER, a tap, an
// HC MIX before the FFN; a PLE its layer holds; a static wide residual's READ before a body and WRITE after it; a lead
// -- a PLE no layer holds, a COLLAPSE, the head's READ -- right before a step's first node (the head's, or the
// contexts' that read the head's weights), an HC EXPAND after the embedding), checked by walking the nodes the way
// PagedPassScope binds a step's weights; the layers are the load's weight_layers() (a PLE in its mixer's layer; a READ
// and WRITE in their body's), checked against weight_layers() itself on NemoChonk's description, with open's rules of
// READ and WRITE that the layers rest on, and the step work's visits on it (core/plan/step_work.cpp); a COLLAPSE or
// head's READ left outside the head's step is named (leads_outside_steps); programs no step order takes are refused.
// No GPU.
#include "backends/cuda/regions/step_spans.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/cuda/loader/weight_layout.h"
#include "core/interfaces/abi_checks.h"
#include "core/plan/step_work.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda;

namespace {

// A model's blocks and a program over them, built the way plan.cpp's program_nodes() reads a plan: a block of a weight
// layer runs as NodeKind::run, any other node as the kind it is.
struct Program {
  std::vector<LayerBlock> blocks;
  std::vector<ProgramNode> nodes;

  int block(LayerPart part, bool target = true, int beside = -1) {
    blocks.push_back({part, target, beside});
    return int(blocks.size()) - 1;
  }
  int free_block() { return block(LayerPart::none); }
  size_t run(int b) {
    nodes.push_back({NodeKind::run, b});
    return nodes.size() - 1;
  }
  size_t node(NodeKind k, int b = -1) {
    nodes.push_back({k, b});
    return nodes.size() - 1;
  }
};

// The step a node runs in, the way the traversals open them: a step bound at its first node for its kind and (a
// layer's) weight layer, unbound after its last.  A node of a weight layer that runs while no step bound for that
// layer is open reads weights nothing bound: counted here, with the node.
struct Binding {
  int unbound = 0;          // weight-layer nodes outside a step bound for their layer
  int first_unbound = -1;   // the first of them
  int steps = 0;            // steps opened
  int nested = 0;           // a step opened while another was open
};

Binding walk(const Program& p, const WeightLayers& wl, const StepPlan& plan) {
  Binding out;
  int open = -1;  // the open step's span
  for (size_t i = 0; i < p.nodes.size(); ++i) {
    for (size_t k = 0; k < plan.spans.size(); ++k)
      if (plan.spans[k].begin == i) {
        if (open >= 0) ++out.nested;
        open = int(k);
        ++out.steps;
      }
    const ProgramNode& nd = p.nodes[i];
    if (nd.kind == NodeKind::run && nd.block >= 0 && wl.owner[size_t(nd.block)].layer >= 0) {
      const int layer = wl.owner[size_t(nd.block)].layer;
      const bool bound = open >= 0 && plan.spans[size_t(open)].kind == FLYX_RES_STEP_LAYER &&
                         plan.spans[size_t(open)].layer == layer;
      if (!bound) {
        ++out.unbound;
        if (out.first_unbound < 0) out.first_unbound = int(i);
      }
    }
    if (open >= 0 && plan.spans[size_t(open)].end == i + 1) open = -1;
  }
  return out;
}

// The rule the traversals used before the steps: a mixer opens a layer step and keeps it open through the node right
// after it when that is an FFN (then through the taps after it); every other node runs outside unless it is a tap after
// one.  Only what it binds is modeled (the counting it got right is the trap).
StepPlan legacy_plan(const Program& p) {
  StepPlan out;
  out.span_of.assign(p.nodes.size(), -1);
  int visit = 0;
  auto part = [&](size_t i) {
    const ProgramNode& n = p.nodes[i];
    return n.kind == NodeKind::run && n.block >= 0 ? p.blocks[size_t(n.block)].part : LayerPart::none;
  };
  for (size_t i = 0; i < p.nodes.size(); ++i) {
    if (part(i) != LayerPart::mixer) continue;
    StepSpan sp;
    sp.kind = FLYX_RES_STEP_LAYER;
    sp.visit = visit++;
    sp.begin = i;
    size_t end = i + 1;
    if (end < p.nodes.size() && part(end) == LayerPart::ffn) ++end;
    while (end < p.nodes.size() && p.nodes[end].kind == NodeKind::tap) ++end;
    sp.end = end;
    out.spans.push_back(sp);
  }
  return out;
}

// What legacy_plan's spans bind: the layer of each one's first node (its mixer).
void bind_legacy_layers(const Program& p, const WeightLayers& wl, StepPlan* plan) {
  for (StepSpan& sp : plan->spans) sp.layer = wl.owner[size_t(p.nodes[sp.begin].block)].layer;
}

std::vector<std::pair<int, int>> identities(const StepPlan& plan) {
  std::vector<std::pair<int, int>> out;
  for (const StepSpan& sp : plan.spans) out.push_back({sp.kind, sp.visit});
  return out;
}

// ---- programs --------------------------------------------------------------------------------------------------

// Qwen4exp's trunk (models/qwen4exp): embed, HC EXPAND, the position-0 taps; per layer its DSpark and HC-mean taps,
// PLE, HC MIX(attn), the block-input taps, the mixer, SCATTER, HC MIX(ffn), the MoE, SCATTER, its taps; COLLAPSE,
// the taps through the head's norm, then the head and the drafter's contexts (`contexts_first`: the contexts before
// the head, as Decoder::prefill_program emits them).  PLE's weights are its layer's (a lead block of the mixer's
// half, run as a layer node), output_hc's COLLAPSE the head layer's (a head lead), EXPAND has none; each kind is the
// one plan.cpp's program_nodes() gives the node.
struct Qwen4exp {
  Program p;
  int layers = 0;
  std::vector<size_t> hc_attn, block_in_tap, mixer, scatter_a, hc_ffn, moe, scatter_f, ple;
  size_t embed = 0, expand = 0, pos0_tap = 0, collapse = 0, normed_tap = 0, head = 0, ctx0 = 0, ctx1 = 0;
};

Qwen4exp qwen4exp(int layers, bool contexts_first = false) {
  Qwen4exp q;
  Program& p = q.p;
  q.layers = layers;
  const int embed_b = p.free_block(), expand_b = p.free_block();
  std::vector<int> ple_b, hca_b, attn_b, sca_b, hcf_b, moe_b, scf_b;
  for (int l = 0; l < layers; ++l) {
    ple_b.push_back(p.block(LayerPart::lead));
    hca_b.push_back(p.block(LayerPart::hc_mix));
    attn_b.push_back(p.block(LayerPart::mixer));
    sca_b.push_back(p.free_block());
    hcf_b.push_back(p.block(LayerPart::hc_mix));
    moe_b.push_back(p.block(LayerPart::ffn));
    scf_b.push_back(p.free_block());
  }
  const int collapse_b = p.free_block(), head_b = p.free_block(), dspark_b = p.free_block();
  q.embed = p.node(NodeKind::embed, embed_b);
  q.expand = p.node(NodeKind::hc_expand, expand_b);
  q.pos0_tap = p.node(NodeKind::tap, dspark_b);
  for (int l = 0; l < layers; ++l) {
    p.node(NodeKind::tap, dspark_b);  // pre-visit DSpark tap
    p.node(NodeKind::tap, dspark_b);  // HC mean tap
    q.ple.push_back(p.run(ple_b[size_t(l)]));
    q.hc_attn.push_back(p.run(hca_b[size_t(l)]));
    q.block_in_tap.push_back(p.node(NodeKind::tap, dspark_b));
    q.mixer.push_back(p.run(attn_b[size_t(l)]));
    q.scatter_a.push_back(p.node(NodeKind::scatter, sca_b[size_t(l)]));
    q.hc_ffn.push_back(p.run(hcf_b[size_t(l)]));
    q.moe.push_back(p.run(moe_b[size_t(l)]));
    q.scatter_f.push_back(p.node(NodeKind::scatter, scf_b[size_t(l)]));
    p.node(NodeKind::tap, dspark_b);  // the visit's taps
  }
  q.collapse = p.node(NodeKind::head_lead, collapse_b);
  q.normed_tap = p.node(NodeKind::normed_tap, dspark_b);
  if (!contexts_first) q.head = p.node(NodeKind::head, head_b);
  q.ctx0 = p.node(NodeKind::drafter_context, dspark_b);
  q.ctx1 = p.node(NodeKind::drafter_context, dspark_b);
  if (contexts_first) q.head = p.node(NodeKind::head, head_b);
  return q;
}

void qwen4exp_hc_layers() {
  const Qwen4exp q = qwen4exp(3);
  const WeightLayers wl = block_weight_layers(q.p.blocks);
  check(wl.blocks.size() == 3, "qwen4exp: one weight layer a trunk layer");
  for (int l = 0; l < 3; ++l) {
    // weight_layers(): PLE, HC MIX(attn), the mixer, HC MIX(ffn), the MoE
    const auto& b = wl.blocks[size_t(l)];
    check(b.size() == 5, "qwen4exp: a layer holds its PLE, both HC mixes, the mixer and the MoE");
    check(wl.owner[size_t(q.p.nodes[q.hc_attn[size_t(l)]].block)].half == LayerPart::mixer,
          "qwen4exp: HC MIX(attn) runs in the mixer's half");
    check(wl.owner[size_t(q.p.nodes[q.hc_ffn[size_t(l)]].block)].half == LayerPart::ffn,
          "qwen4exp: HC MIX(ffn) runs in the FFN's half");
    check(wl.owner[size_t(q.p.nodes[q.scatter_a[size_t(l)]].block)].layer < 0, "qwen4exp: SCATTER is in no layer");
    const LayerOwner ple = wl.owner[size_t(q.p.nodes[q.ple[size_t(l)]].block)];
    check(ple.layer == l && ple.half == LayerPart::mixer && ple.member == LayerMember::lead,
          "qwen4exp: PLE is its layer's, a lead of the mixer's half");
    check(b.front() == q.p.nodes[q.ple[size_t(l)]].block, "qwen4exp: PLE first, in block order");
  }
  const StepPlan plan = plan_steps(q.p.nodes, wl);
  check(plan.error.empty(), "qwen4exp: the trunk takes a step order");
  const std::vector<std::pair<int, int>> want = {{FLYX_RES_STEP_EMBED, -1},
                                                 {FLYX_RES_STEP_LAYER, 0},
                                                 {FLYX_RES_STEP_LAYER, 1},
                                                 {FLYX_RES_STEP_LAYER, 2},
                                                 {FLYX_RES_STEP_HEAD, -1},
                                                 {FLYX_RES_STEP_DRAFTER_CONTEXT, -1}};
  check(identities(plan) == want, "qwen4exp: the manifest's mode-A order (embed, a visit a layer, head, contexts)");
  const Binding bound = walk(q.p, wl, plan);
  check(bound.unbound == 0, "qwen4exp: every HC mix, mixer and MoE runs in the step bound for its layer");
  check(bound.nested == 0, "qwen4exp: no step opens inside another");
  for (int l = 0; l < 3; ++l) {
    const StepSpan& sp = plan.spans[size_t(1 + l)];
    check(sp.layer == l, "qwen4exp: visit l binds weight layer l");
    check(sp.begin == q.ple[size_t(l)], "qwen4exp: a visit's step opens at its PLE, right before HC MIX(attn)");
    check(sp.anchor == q.mixer[size_t(l)], "qwen4exp: a visit's anchor is its mixer");
    check(sp.ffn_begin == q.hc_ffn[size_t(l)], "qwen4exp: the FFN half begins at HC MIX(ffn) (leaf cut point)");
    check(sp.last_member == q.moe[size_t(l)], "qwen4exp: the MoE is the visit's last node of its own");
    check(plan.span_of[q.scatter_a[size_t(l)]] == 1 + l, "qwen4exp: the SCATTER between the halves is the visit's");
    check(plan.span_of[q.scatter_f[size_t(l)]] == 1 + l, "qwen4exp: the SCATTER after the MoE is the visit's tail");
    check(plan.span_of[q.block_in_tap[size_t(l)]] == 1 + l, "qwen4exp: the block-input taps run in visit l");
    check(plan.span_of[q.ple[size_t(l)]] == 1 + l, "qwen4exp: PLE runs in its layer's visit");
  }
  // the visit's own taps and the next layer's pre-visit taps are rows it leaves: its tail, up to PLE
  check(plan.span_of[q.ple[1] - 1] == 1 && plan.span_of[q.ple[1] - 3] == 1, "qwen4exp: taps up to PLE end visit 0");
  check(plan.spans[3].end == q.collapse, "qwen4exp: the last visit ends at COLLAPSE");
  check(plan.spans[0].begin == q.embed && plan.spans[0].end == q.ple[0],
        "qwen4exp: the embed step runs from the embed through the taps before layer 0's PLE");
  check(plan.span_of[q.expand] == 0 && plan.span_of[q.pos0_tap] == 0,
        "qwen4exp: EXPAND and the position-0 taps after it run in the embed step");
  check(plan.span_of[q.collapse] == 4, "qwen4exp: COLLAPSE runs in the head's step");
  check(plan.spans[4].begin == q.collapse && plan.spans[4].end == q.head + 1,
        "qwen4exp: the head's step opens at COLLAPSE and ends at the head");
  for (size_t i = 0; i < q.p.nodes.size(); ++i)
    check(plan.span_of[i] >= 0, "qwen4exp: no node runs outside every step (none maps its workspace apart)");
  check(plan.spans[5].begin == q.ctx0 && plan.spans[5].end == q.ctx1 + 1, "qwen4exp: the contexts share one step");

  // The adjacency rule before the steps opened the same number of visits, and bound them wrong: HC MIX(attn) ran
  // before its step, the MoE after it.
  StepPlan legacy = legacy_plan(q.p);
  bind_legacy_layers(q.p, wl, &legacy);
  check(legacy.spans.size() == 3, "legacy: the old rule counted the visits right");
  const Binding old = walk(q.p, wl, legacy);
  check(old.unbound == 4 * 3,
        "legacy: PLE, HC MIX(attn), HC MIX(ffn) and the MoE of every layer ran outside its step");
  check(old.first_unbound == int(q.ple[0]), "legacy: the first unbound node is layer 0's PLE");
}

// Decoder::prefill_program with a drafter: the contexts between the taps through the head's norm and the head.  COLLAPSE
// leads the head's step the normed tap opens; the contexts close it and the head opens a second one, as it did before
// (the plan-free path: such a program has no tree manifest).
void qwen4exp_spec_prefill_order() {
  const Qwen4exp q = qwen4exp(2, /*contexts_first=*/true);
  const WeightLayers wl = block_weight_layers(q.p.blocks);
  const StepPlan plan = plan_steps(q.p.nodes, wl);
  check(plan.error.empty(), "qwen4exp spec: the trunk takes a step order");
  const std::vector<std::pair<int, int>> want = {{FLYX_RES_STEP_EMBED, -1},
                                                 {FLYX_RES_STEP_LAYER, 0},
                                                 {FLYX_RES_STEP_LAYER, 1},
                                                 {FLYX_RES_STEP_HEAD, -1},
                                                 {FLYX_RES_STEP_DRAFTER_CONTEXT, -1},
                                                 {FLYX_RES_STEP_HEAD, -1}};
  check(identities(plan) == want, "qwen4exp spec: head steps around the contexts, as before");
  check(plan.spans[3].begin == q.collapse && plan.spans[3].end == q.normed_tap + 1,
        "qwen4exp spec: COLLAPSE leads the normed tap's head step");
  check(plan.spans[5].begin == q.head && plan.spans[5].end == q.head + 1, "qwen4exp spec: the head alone after");
  const Binding bound = walk(q.p, wl, plan);
  check(bound.unbound == 0 && bound.nested == 0, "qwen4exp spec: every layer node bound, no step nested");
}

// The tree route's program (read_qwen4_trunk: no drafter, no taps): embed, EXPAND; per layer PLE (the one PLE layer
// alone), HC MIX(attn), the mixer, SCATTER, HC MIX(ffn), the FFN, SCATTER; COLLAPSE; the head.  Every node in a step
// the manifest prices: EXPAND the embedding's, PLE its layer's, COLLAPSE the head's (model_tree.cpp's ops).
void qwen4exp_tree_route() {
  Program p;
  const int layers = 4, ple_layer = 1;
  const int embed_b = p.free_block(), expand_b = p.free_block();
  std::vector<int> ple_b(layers, -1), hca_b, attn_b, sca_b, hcf_b, ffn_b, scf_b;
  for (int l = 0; l < layers; ++l) {
    if (l == ple_layer) ple_b[size_t(l)] = p.block(LayerPart::lead);
    hca_b.push_back(p.block(LayerPart::hc_mix));
    attn_b.push_back(p.block(LayerPart::mixer));
    sca_b.push_back(p.free_block());
    hcf_b.push_back(p.block(LayerPart::hc_mix));
    ffn_b.push_back(p.block(LayerPart::ffn));
    scf_b.push_back(p.free_block());
  }
  const int collapse_b = p.free_block(), head_b = p.free_block();
  const size_t embed = p.node(NodeKind::embed, embed_b), expand = p.node(NodeKind::hc_expand, expand_b);
  std::vector<size_t> first(layers), last(layers);
  size_t ple = 0;
  for (int l = 0; l < layers; ++l) {
    if (l == ple_layer) ple = p.run(ple_b[size_t(l)]);
    first[size_t(l)] = p.run(hca_b[size_t(l)]);
    p.run(attn_b[size_t(l)]);
    p.node(NodeKind::scatter, sca_b[size_t(l)]);
    p.run(hcf_b[size_t(l)]);
    p.run(ffn_b[size_t(l)]);
    last[size_t(l)] = p.node(NodeKind::scatter, scf_b[size_t(l)]);
  }
  const size_t collapse = p.node(NodeKind::head_lead, collapse_b), head = p.node(NodeKind::head, head_b);
  const WeightLayers wl = block_weight_layers(p.blocks);
  const StepPlan plan = plan_steps(p.nodes, wl);
  check(plan.error.empty() && plan.spans.size() == size_t(layers) + 2, "tree route: embed, a visit a layer, head");
  check(plan.spans[0].begin == embed && plan.spans[0].end == expand + 1, "tree route: EXPAND ends the embed step");
  for (int l = 0; l < layers; ++l) {
    const StepSpan& sp = plan.spans[size_t(1 + l)];
    check(sp.kind == FLYX_RES_STEP_LAYER && sp.visit == l && sp.layer == l, "tree route: visit l binds layer l");
    check(sp.begin == (l == ple_layer ? ple : first[size_t(l)]),
          "tree route: the PLE layer's step opens at PLE, every other at HC MIX(attn)");
    check(sp.end == last[size_t(l)] + 1, "tree route: a visit ends at its last SCATTER");
    check(sp.anchor == first[size_t(l)] + 1, "tree route: the anchor is the mixer (a lead never is)");
  }
  check(plan.span_of[ple] == 1 + ple_layer, "tree route: PLE runs in its layer's step");
  check(plan.spans.back().kind == FLYX_RES_STEP_HEAD && plan.spans.back().begin == collapse &&
            plan.spans.back().end == head + 1,
        "tree route: the head step runs from COLLAPSE through the head");
  for (size_t i = 0; i < p.nodes.size(); ++i)
    check(plan.span_of[i] >= 0, "tree route: every node in a step (none maps its workspace apart)");
  const Binding bound = walk(p, wl, plan);
  check(bound.unbound == 0 && bound.nested == 0 && bound.steps == layers + 2, "tree route: all bound, none nested");
  check(wl.owner[size_t(ple_b[size_t(ple_layer)])].layer == ple_layer && wl.blocks[size_t(ple_layer)].size() == 5,
        "tree route: the PLE layer's weights hold its PLE");
  check(leads_outside_steps(p.nodes, plan, NodeKind::head_lead).empty(),
        "tree route: COLLAPSE runs in the head's step (its weights the head's)");
}

// The weights the load used to keep resident (each PLE layer's, output_hc's COLLAPSE) as their owners' members:
// weight_layers()' rule for a PLE, a PLE layer node bound whatever runs between it and the HC MIX (where a lead fell
// outside every step), and a COLLAPSE outside the head's step named for plan.cpp to refuse.
void fixed_weight_members() {
  {
    Program p;  // PLE, HC MIX, mixer, FFN: the PLE leads the mixer's half
    const int ple = p.block(LayerPart::lead), hc = p.block(LayerPart::hc_mix), a = p.block(LayerPart::mixer);
    const int f = p.block(LayerPart::ffn);
    const WeightLayers wl = block_weight_layers(p.blocks);
    check(wl.blocks.size() == 1 && wl.blocks[0] == std::vector<int>({ple, hc, a, f}),
          "members: PLE, HC MIX, mixer and FFN in one layer, in block order");
  }
  {
    Program p;  // PLE right before a mixer with no HC MIX
    const int ple = p.block(LayerPart::lead), a = p.block(LayerPart::mixer);
    const WeightLayers wl = block_weight_layers(p.blocks);
    check(wl.owner[size_t(ple)].layer == 0 && wl.owner[size_t(ple)].member == LayerMember::lead &&
              wl.owner[size_t(a)].layer == 0,
          "members: a PLE right before its mixer joins it");
  }
  {
    Program p;  // a PLE before an FFN, one a free block away from the HC MIX, a drafter's: none joins
    const int a0 = p.block(LayerPart::mixer);
    const int before_ffn = p.block(LayerPart::lead);
    const int f0 = p.block(LayerPart::ffn);
    const int far = p.block(LayerPart::lead);
    p.free_block();
    p.block(LayerPart::hc_mix);
    const int a1 = p.block(LayerPart::mixer);
    const int drafts = p.block(LayerPart::lead, /*target=*/false);
    const int a2 = p.block(LayerPart::mixer);
    const WeightLayers wl = block_weight_layers(p.blocks);
    check(wl.owner[size_t(before_ffn)].layer < 0 && wl.owner[size_t(f0)].layer == wl.owner[size_t(a0)].layer,
          "members: a PLE before an FFN leads no layer");
    check(wl.owner[size_t(far)].layer < 0 && wl.owner[size_t(a1)].layer >= 0,
          "members: a PLE not right before the mixer's HC MIX leads no layer");
    check(wl.owner[size_t(drafts)].layer < 0 && wl.owner[size_t(a2)].layer >= 0,
          "members: a drafter's PLE leads no layer");
  }
  {
    // A tap between the PLE and the HC MIX: the PLE as its layer's node opens the visit's step and stays bound; as a
    // lead of resident weights (the old rule) it ran outside every step there, which only resident weights allow.
    auto program = [](bool member) {
      Program p;
      const int ple = member ? p.block(LayerPart::lead) : p.free_block();
      const int hc = p.block(LayerPart::hc_mix), a = p.block(LayerPart::mixer), f = p.block(LayerPart::ffn);
      if (member) p.run(ple);
      else p.node(NodeKind::layer_lead, ple);
      p.node(NodeKind::tap, ple);
      p.run(hc);
      p.run(a);
      p.run(f);
      return p;
    };
    const Program now = program(true), old = program(false);
    const WeightLayers wn = block_weight_layers(now.blocks);
    const StepPlan pn = plan_steps(now.nodes, wn);
    const StepPlan po = plan_steps(old.nodes, block_weight_layers(old.blocks));
    check(pn.error.empty() && pn.spans.size() == 1 && pn.spans[0].begin == 0 && pn.span_of[0] == 0 &&
              pn.span_of[1] == 0,
          "members: the PLE's step opens at the PLE, the tap after it inside");
    check(walk(now, wn, pn).unbound == 0, "members: the PLE bound in its layer's step");
    check(po.error.empty() && po.span_of[0] == -1, "members: the old lead ran outside every step there");
  }
  // COLLAPSE: a plain tap between it and the head leaves it outside the head's step, where the head's weights are not
  // bound (named: plan.cpp refuses it when the ring holds the COLLAPSE); a tap through the head's norm keeps it in.
  for (bool normed : {false, true}) {
    Program p;
    const int c = p.free_block(), h = p.free_block(), t = p.free_block();
    const size_t collapse = p.node(NodeKind::head_lead, c);
    p.node(normed ? NodeKind::normed_tap : NodeKind::tap, t);
    p.node(NodeKind::head, h);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    const std::vector<size_t> out = leads_outside_steps(p.nodes, plan, NodeKind::head_lead);
    if (normed)
      check(out.empty() && plan.span_of[collapse] >= 0, "members: COLLAPSE before a normed tap runs in the head's step");
    else
      check(out == std::vector<size_t>{collapse} && plan.span_of[collapse] == -1,
            "members: COLLAPSE before a plain tap is named outside every step");
  }
}

// Gemma 4's E2B / E4B: the block that makes every layer's input runs right after the embedding and no weight layer
// holds it.  The embedding's step ends before it and the first visit's begins at it, so it carves in that step's
// workspace; the visits after it begin at their mixers.
void per_layer_inputs_lead() {
  Program p;
  const int e = p.free_block(), q = p.free_block();
  const int a0 = p.block(LayerPart::mixer), f0 = p.block(LayerPart::ffn);
  const int a1 = p.block(LayerPart::mixer), f1 = p.block(LayerPart::ffn);
  const int h = p.free_block();
  const size_t embed = p.node(NodeKind::embed, e);
  const size_t inputs = p.node(NodeKind::layer_lead, q);
  const size_t first = p.run(a0);
  p.run(f0);
  const size_t second = p.run(a1);
  const size_t last = p.run(f1);
  const size_t head = p.node(NodeKind::head, h);
  const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
  check(plan.error.empty() && plan.spans.size() == 4, "per-layer inputs: the embedding, two visits, the head");
  if (plan.spans.size() != 4) return;
  check(plan.spans[0].kind == FLYX_RES_STEP_EMBED && plan.spans[0].begin == embed && plan.spans[0].end == inputs,
        "per-layer inputs: the embedding's step ends before them");
  check(plan.spans[1].kind == FLYX_RES_STEP_LAYER && plan.spans[1].visit == 0 && plan.spans[1].begin == inputs &&
            plan.spans[1].anchor == first && plan.span_of[inputs] == 1,
        "per-layer inputs: in the first visit's step, whose anchor is the layer's mixer");
  check(plan.spans[2].begin == second && plan.spans[2].end == last + 1 && plan.spans[3].begin == head,
        "per-layer inputs: the next visit begins at its mixer");
}

// A lead joins a step only when the node right after it opens that step: otherwise it runs outside, as before.
void leads_fall_back() {
  {
    Program p;  // a tap between PLE and the visit's first node
    const int ple = p.free_block(), a = p.block(LayerPart::mixer), f = p.block(LayerPart::ffn);
    const size_t lead = p.node(NodeKind::layer_lead, ple);
    p.node(NodeKind::tap, ple);
    const size_t at = p.run(a);
    p.run(f);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.spans.size() == 1 && plan.spans[0].begin == at && plan.span_of[lead] == -1,
          "leads: PLE not right before its visit runs outside");
  }
  {
    Program p;  // COLLAPSE, a drafter context, the head
    const int c = p.free_block(), h = p.free_block(), d = p.free_block();
    const size_t lead = p.node(NodeKind::head_lead, c);
    p.node(NodeKind::drafter_context, d);
    const size_t head = p.node(NodeKind::head, h);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.spans.size() == 2 && plan.spans[1].begin == head && plan.span_of[lead] == -1,
          "leads: COLLAPSE not right before the head's step runs outside");
  }
  {
    Program p;  // a lead of the other kind: PLE before the head, COLLAPSE before a visit
    const int c = p.free_block(), a = p.block(LayerPart::mixer), h = p.free_block();
    const size_t wrong_head = p.node(NodeKind::head_lead, c);
    const size_t at = p.run(a);
    const size_t wrong_ple = p.node(NodeKind::layer_lead, c);
    const size_t head = p.node(NodeKind::head, h);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.spans.size() == 2 && plan.spans[0].begin == at && plan.spans[1].begin == head &&
              plan.span_of[wrong_head] == -1 && plan.span_of[wrong_ple] == -1,
          "leads: a lead opens only its own kind's step");
  }
  {
    Program p;  // EXPAND with no embedding before it, and one past a free node
    const int e = p.free_block(), x = p.free_block(), o = p.free_block();
    const size_t lone = p.node(NodeKind::hc_expand, x);
    const size_t embed = p.node(NodeKind::embed, e);
    p.node(NodeKind::other, o);
    const size_t late = p.node(NodeKind::hc_expand, x);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.spans.size() == 1 && plan.spans[0].begin == embed && plan.spans[0].end == embed + 1 &&
              plan.span_of[lone] == -1 && plan.span_of[late] == -1,
          "leads: EXPAND is the embed step's only right after it (through taps)");
  }
}

// Inkling-2's trunk (models/inkling2): embed, RES_RESET, the position-0 taps; per visit its relative attention, its
// compact MoE, its taps; LOOP_PRELUDE and the taps after it; LOOP_NEXT between passes; RES_MIX, the normed taps, the
// head, the drafter's contexts.  Each visit has blocks of its own.
void inkling_layers() {
  Program p;
  const int embed_b = p.free_block(), head_b = p.free_block(), ds = p.free_block();
  std::vector<int> attn_b, moe_b;
  for (int v = 0; v < 4; ++v) {
    attn_b.push_back(p.block(LayerPart::mixer));
    moe_b.push_back(p.block(LayerPart::ffn));
  }
  const size_t embed = p.node(NodeKind::embed, embed_b);
  const size_t reset = p.node(NodeKind::pass_through);
  const size_t tap0 = p.node(NodeKind::tap, ds);
  std::vector<size_t> attn, moe;
  // pass 0: visits 0, 1 (prelude after visit 0); LOOP_NEXT; pass 1: visits 2, 3
  attn.push_back(p.run(attn_b[0]));
  moe.push_back(p.run(moe_b[0]));
  const size_t tap_v0 = p.node(NodeKind::tap, ds);
  const size_t prelude = p.node(NodeKind::pass_through);
  const size_t tap_after_prelude = p.node(NodeKind::tap, ds);
  attn.push_back(p.run(attn_b[1]));
  moe.push_back(p.run(moe_b[1]));
  const size_t loop_next = p.node(NodeKind::loop_next);
  const size_t tap_after_next = p.node(NodeKind::tap, ds);
  attn.push_back(p.run(attn_b[2]));
  moe.push_back(p.run(moe_b[2]));
  attn.push_back(p.run(attn_b[3]));
  moe.push_back(p.run(moe_b[3]));
  const size_t res_mix = p.node(NodeKind::res_mix);
  const size_t normed = p.node(NodeKind::normed_tap, ds);
  const size_t head = p.node(NodeKind::head, head_b);
  const size_t ctx = p.node(NodeKind::drafter_context, ds);

  const WeightLayers wl = block_weight_layers(p.blocks);
  const StepPlan plan = plan_steps(p.nodes, wl);
  check(plan.error.empty(), "inkling: the trunk takes a step order");
  const std::vector<std::pair<int, int>> want = {{FLYX_RES_STEP_EMBED, -1}, {FLYX_RES_STEP_LAYER, 0},
                                                 {FLYX_RES_STEP_LAYER, 1},  {FLYX_RES_STEP_LAYER, 2},
                                                 {FLYX_RES_STEP_LAYER, 3},  {FLYX_RES_STEP_HEAD, -1},
                                                 {FLYX_RES_STEP_DRAFTER_CONTEXT, -1}};
  check(identities(plan) == want, "inkling: embed, one visit a mixer and MoE pair, head, contexts");
  check(walk(p, wl, plan).unbound == 0, "inkling: every attention and MoE runs in its layer's step");
  check(plan.spans[0].begin == embed && plan.spans[0].end == tap0 + 1 && plan.span_of[reset] == 0,
        "inkling: the embed step takes RES_RESET and the position-0 taps");
  check(plan.spans[1].begin == attn[0] && plan.spans[1].anchor == attn[0] && plan.spans[1].ffn_begin == moe[0],
        "inkling: a visit opens at its attention, its FFN half at its MoE");
  check(plan.span_of[tap_v0] == 1 && plan.span_of[prelude] == 1 && plan.span_of[tap_after_prelude] == 1,
        "inkling: LOOP_PRELUDE and the taps after it end visit 0's step");
  check(plan.spans[2].end == moe[1] + 1, "inkling: a step never runs across LOOP_NEXT");
  check(plan.span_of[loop_next] == -1 && plan.span_of[tap_after_next] == -1,
        "inkling: LOOP_NEXT and the taps after it run outside every step");
  check(plan.spans[5].begin == res_mix && plan.span_of[normed] == 5 && plan.spans[5].end == head + 1,
        "inkling: the head's step opens at RES_MIX and takes the normed taps and the head");
  check(plan.spans[6].begin == ctx, "inkling: the context's step");
  // the adjacency rule bound these pairs right: the steps keep its visits
  StepPlan legacy = legacy_plan(p);
  bind_legacy_layers(p, wl, &legacy);
  check(walk(p, wl, legacy).unbound == 0, "legacy: adjacent pairs were bound right");
  for (size_t v = 0; v < 4; ++v)
    check(legacy.spans[v].visit == plan.spans[1 + v].visit && legacy.spans[v].begin == plan.spans[1 + v].begin,
          "inkling: the steps open the old rule's visits at the same nodes");
}

// Qwen3.5's trunk: GDN and attention mixers each with an MLP or MoE after it, taps after the last visit, the taps
// through the head's norm, the head.
void qwen35_layers() {
  Program p;
  const int embed_b = p.free_block(), head_b = p.free_block(), ds = p.free_block();
  std::vector<int> mixer_b, ffn_b;
  for (int l = 0; l < 4; ++l) {
    mixer_b.push_back(p.block(LayerPart::mixer));
    ffn_b.push_back(p.block(LayerPart::ffn));
  }
  p.node(NodeKind::embed, embed_b);
  for (int l = 0; l < 4; ++l) {
    p.run(mixer_b[size_t(l)]);
    p.run(ffn_b[size_t(l)]);
    if (l % 2 == 1) p.node(NodeKind::tap, ds);
  }
  const size_t last_tap = p.nodes.size() - 1;
  const size_t normed = p.node(NodeKind::normed_tap, ds);
  const size_t head = p.node(NodeKind::head, head_b);
  const WeightLayers wl = block_weight_layers(p.blocks);
  const StepPlan plan = plan_steps(p.nodes, wl);
  check(plan.error.empty() && plan.spans.size() == 6, "qwen35: embed, four visits, head");
  check(walk(p, wl, plan).unbound == 0, "qwen35: every mixer and FFN in its layer's step");
  check(plan.spans[4].end == last_tap + 1, "qwen35: the last visit's taps are its tail");
  check(plan.spans[5].kind == FLYX_RES_STEP_HEAD && plan.spans[5].begin == normed && plan.spans[5].end == head + 1,
        "qwen35: the taps through the head's norm open the head's step, not the last visit's");

  // a head with no tap before it opens its own step
  Program h;
  const int a = h.block(LayerPart::mixer), f = h.block(LayerPart::ffn), hb = h.free_block();
  h.run(a);
  h.run(f);
  const size_t hn = h.node(NodeKind::head, hb);
  const StepPlan hp = plan_steps(h.nodes, block_weight_layers(h.blocks));
  check(hp.spans.size() == 2 && hp.spans[1].kind == FLYX_RES_STEP_HEAD && hp.spans[1].begin == hn,
        "a head alone opens the head's step");
}

// A loop over the same blocks: each pass over them is a visit of its own, of the same weight layer.
void repeated_visits() {
  Program p;
  const int a = p.block(LayerPart::mixer), f = p.block(LayerPart::ffn);
  p.run(a);
  p.run(f);
  p.run(a);
  p.run(f);
  const WeightLayers wl = block_weight_layers(p.blocks);
  const StepPlan plan = plan_steps(p.nodes, wl);
  check(plan.error.empty() && plan.spans.size() == 2, "repeat: two visits of one layer");
  check(plan.spans[0].layer == 0 && plan.spans[1].layer == 0 && plan.spans[1].visit == 1,
        "repeat: the second pass is visit 1 of the same layer");
  check(plan.spans[0].end == 2 && plan.spans[1].begin == 2, "repeat: the second visit opens at its mixer");
  check(walk(p, wl, plan).unbound == 0, "repeat: both visits bound");

  // the same with hyper-connections: the second visit opens at HC MIX(attn)
  Program h;
  const int hca = h.block(LayerPart::hc_mix), at = h.block(LayerPart::mixer), sc = h.free_block(),
            hcf = h.block(LayerPart::hc_mix), mo = h.block(LayerPart::ffn);
  for (int pass = 0; pass < 2; ++pass) {
    h.run(hca);
    h.run(at);
    h.node(NodeKind::scatter, sc);
    h.run(hcf);
    h.run(mo);
    h.node(NodeKind::scatter, sc);
  }
  const WeightLayers hw = block_weight_layers(h.blocks);
  const StepPlan hp = plan_steps(h.nodes, hw);
  check(hp.error.empty() && hp.spans.size() == 2, "repeat hc: two visits");
  check(hp.spans[0].end == 6 && hp.spans[1].begin == 6 && hp.spans[1].end == 12,
        "repeat hc: each visit from its HC MIX(attn) to its SCATTER");
  check(walk(h, hw, hp).unbound == 0, "repeat hc: both visits bound");
}

// Layers of one half: an FFN with no mixer before it, a mixer with no FFN after it.
void one_half_layers() {
  Program p;
  const int f0 = p.block(LayerPart::ffn), a1 = p.block(LayerPart::mixer), a2 = p.block(LayerPart::mixer),
            f2 = p.block(LayerPart::ffn);
  p.run(f0);
  p.run(a1);
  p.run(a2);
  p.run(f2);
  const WeightLayers wl = block_weight_layers(p.blocks);
  check(wl.blocks.size() == 3, "one half: an FFN-only layer, an attention-only layer, a pair");
  const StepPlan plan = plan_steps(p.nodes, wl);
  check(plan.error.empty() && plan.spans.size() == 3, "one half: three visits");
  check(plan.spans[0].anchor == 0 && plan.spans[0].ffn_begin == 0, "one half: an FFN-only visit anchors at its FFN");
  check(plan.spans[1].end == 2 && plan.spans[1].ffn_begin == kNoNode, "one half: an attention-only visit");
  check(walk(p, wl, plan).unbound == 0, "one half: all bound");
}

// An MLP beside an MoE's experts (Gemma 4): one layer with the MoE, wherever the program runs it.
void beside_mlp() {
  for (int order = 0; order < 2; ++order) {
    Program p;
    const int a = p.block(LayerPart::mixer);
    const int mlp = p.block(LayerPart::ffn);
    const int moe = p.block(LayerPart::ffn, true, mlp);
    p.run(a);
    if (order == 0) {
      p.run(mlp);
      p.run(moe);
    } else {
      p.run(moe);
      p.run(mlp);
    }
    const WeightLayers wl = block_weight_layers(p.blocks);
    check(wl.blocks.size() == 1 && wl.blocks[0].size() == 3, "beside: the MLP joins the MoE's layer");
    const StepPlan plan = plan_steps(p.nodes, wl);
    check(plan.error.empty() && plan.spans.size() == 1 && plan.spans[0].end == 3, "beside: one visit of all three");
    check(walk(p, wl, plan).unbound == 0, "beside: all bound");
  }
}

// weight_layers()' own rules, beyond the trunks above.
void weight_layer_rules() {
  Program p;
  const int hc_far = p.block(LayerPart::hc_mix);  // an HC MIX not right before a mixer or FFN joins nothing
  p.free_block();
  const int a = p.block(LayerPart::mixer);
  const int draft_attn = p.block(LayerPart::mixer, /*target=*/false);
  const int draft_hc = p.block(LayerPart::hc_mix, /*target=*/false);
  const int f = p.block(LayerPart::ffn);  // after a drafter's blocks: still the FFN awaited by the mixer
  const WeightLayers wl = block_weight_layers(p.blocks);
  check(wl.owner[size_t(hc_far)].layer < 0, "rules: an HC MIX two blocks before the mixer joins no layer");
  check(wl.owner[size_t(draft_attn)].layer < 0 && wl.owner[size_t(draft_hc)].layer < 0,
        "rules: a drafter's blocks are in no layer");
  check(wl.owner[size_t(a)].layer == 0 && wl.owner[size_t(f)].layer == 0,
        "rules: the FFN joins the mixer before it across a drafter's blocks");
  check(wl.owner[size_t(draft_hc)].layer < 0 && wl.blocks[0].size() == 2,
        "rules: a drafter's HC MIX before the FFN does not join");

  // a drafter's attention run as a node is free: it neither opens a step nor breaks the visit around it
  Program q;
  const int qa = q.block(LayerPart::mixer), qd = q.block(LayerPart::mixer, false), qf = q.block(LayerPart::ffn);
  q.run(qa);
  q.node(NodeKind::other, qd);
  q.run(qf);
  const WeightLayers qw = block_weight_layers(q.blocks);
  const StepPlan qp = plan_steps(q.nodes, qw);
  check(qp.error.empty() && qp.spans.size() == 1 && qp.span_of[1] == 0,
        "rules: a free node between a layer's halves runs in its step");
}

// A span never ends at a pass-through, and stops at the first node that is no row the visit leaves.
void tails() {
  Program p;
  const int a = p.block(LayerPart::mixer), f = p.block(LayerPart::ffn), other = p.free_block();
  p.run(a);
  p.run(f);
  const size_t prelude = p.node(NodeKind::pass_through);
  const size_t o = p.node(NodeKind::other, other);
  const size_t tap = p.node(NodeKind::tap, other);
  const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
  check(plan.spans.size() == 1 && plan.spans[0].end == 2, "tails: a trailing pass-through is left outside");
  check(plan.span_of[prelude] == -1 && plan.span_of[o] == -1 && plan.span_of[tap] == -1,
        "tails: nothing past a free node is the visit's");
}

// Programs no step order takes: refused, never run with a layer's node outside the step bound for it.
void refused() {
  auto two_layers = [] {
    Program p;
    p.block(LayerPart::mixer);  // 0: layer A
    p.block(LayerPart::ffn);    // 1
    p.block(LayerPart::mixer);  // 2: layer B
    p.block(LayerPart::ffn);    // 3
    return p;
  };
  {
    Program p = two_layers();  // A's mixer, B's mixer, A's FFN: interleaved
    p.run(0);
    p.run(2);
    p.run(1);
    p.run(3);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(!plan.error.empty(), "refused: interleaved layers");
    check(plan.error.find("ends before its FFN") != std::string::npos, "refused: the interleaved visit names its FFN");
  }
  {
    Program p = two_layers();  // a visit that starts in its FFN half
    p.run(1);
    p.run(0);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.error.find("begins in its FFN half") != std::string::npos, "refused: an FFN before its own mixer");
  }
  {
    Program p = two_layers();  // LOOP_NEXT between a layer's halves
    p.run(0);
    p.node(NodeKind::loop_next);
    p.run(1);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(!plan.error.empty(), "refused: LOOP_NEXT splitting a visit");
  }
  {
    Program p;  // an HC MIX whose mixer never runs in its visit
    const int hc = p.block(LayerPart::hc_mix), a = p.block(LayerPart::mixer), b = p.block(LayerPart::mixer);
    (void)a;
    p.run(hc);
    p.run(b);
    const StepPlan plan = plan_steps(p.nodes, block_weight_layers(p.blocks));
    check(plan.error.find("runs none of its mixer") != std::string::npos, "refused: an HC MIX without its mixer");
  }
}

// Layer-major lookahead & HC_SCATTER fusion parity (layer_major_lookahead):
//   - Intra-span HC_SCATTER(attn) -> HC_MIX(ffn): same_span lookahead on every sub-pass (both rows_active=false/true).
//   - Cross-span HC_SCATTER(ffn) -> PleBlock / HC_MIX(attn): hc_scatter lookahead when !rows_active and fused; blocked
//     when rows_active=true (Class 5 x_cur may rebind/release at end_step) or unfused.
//   - Cross-span HC_SCATTER(ffn) -> output_hc (HC_COLLAPSE):
//       * when head span skips collapse before the last sub-pass (no post-norm tap): never defers on j < subs - 1
//         (even when an MTP context follows the head and reads hc_wide), defers on j == subs - 1;
//       * when a post-norm tap keeps collapse active on every sub-pass: defers on every sub-pass.
//   - Tap flush (DSpark FLYX_TAP_HC_MEAN after HC_SCATTER): next node is the tap itself (never skips past it to PLE).
//   - Non-scatter node at span end (MoE): never exposes cross-span lookahead (L.scratch/moe_sc do not survive sub-passes).
//   - Free HC_SCATTER outside any span: carries into fused consumer iff !rows_active.
void layer_major_hc_scatter_lookahead() {
  // 1. Tree route: 3 layers with PLE on layer 1, no taps, plus optional MTP context after head.
  for (bool has_mtp_ctx : {false, true}) {
    Program p;
    const int embed_b = p.free_block(), expand_b = p.free_block();
    std::vector<int> ple_b(3, -1), hca_b, attn_b, sca_b, hcf_b, ffn_b, scf_b;
    for (int l = 0; l < 3; ++l) {
      if (l == 1) ple_b[size_t(l)] = p.block(LayerPart::lead);
      hca_b.push_back(p.block(LayerPart::hc_mix));
      attn_b.push_back(p.block(LayerPart::mixer));
      sca_b.push_back(p.free_block());
      hcf_b.push_back(p.block(LayerPart::hc_mix));
      ffn_b.push_back(p.block(LayerPart::ffn));
      scf_b.push_back(p.free_block());
    }
    const int collapse_b = p.free_block(), head_b = p.free_block(), mtp_b = p.free_block();
    p.node(NodeKind::embed, embed_b);
    p.node(NodeKind::hc_expand, expand_b);
    size_t ple1 = kNoNode;
    std::vector<size_t> hca, sca, hcf, ffn, scf;
    for (int l = 0; l < 3; ++l) {
      if (l == 1) ple1 = p.run(ple_b[size_t(l)]);
      hca.push_back(p.run(hca_b[size_t(l)]));
      p.run(attn_b[size_t(l)]);
      sca.push_back(p.node(NodeKind::scatter, sca_b[size_t(l)]));
      hcf.push_back(p.run(hcf_b[size_t(l)]));
      ffn.push_back(p.run(ffn_b[size_t(l)]));
      scf.push_back(p.node(NodeKind::scatter, scf_b[size_t(l)]));
    }
    const size_t collapse = p.node(NodeKind::head_lead, collapse_b);
    const size_t head = p.node(NodeKind::head, head_b);
    const size_t mtp_ctx = has_mtp_ctx ? p.node(NodeKind::drafter_context, mtp_b) : kNoNode;
    (void)mtp_ctx;

    const WeightLayers wl = block_weight_layers(p.blocks);
    const StepPlan plan = plan_steps(p.nodes, wl);
    check(plan.error.empty(), "lm lookahead tree: valid step plan");
    const size_t n = p.nodes.size();
    auto is_consumer = [&](size_t k, bool fused) {
      if (!fused || k >= n) return false;
      if (k == ple1 || k == collapse) return true;
      for (int l = 0; l < 3; ++l)
        if (k == hca[size_t(l)] || k == hcf[size_t(l)]) return true;
      return false;
    };
    const int subs = 3;
    for (int j = 0; j < subs; ++j) {
      // Head span has only COLLAPSE + last-row HeadBlock => skipped on j < subs - 1.
      auto runs = [&](size_t k) { return !((k == collapse || k == head) && j + 1 != subs); };

      // Intra-span HC_SCATTER(attn) -> HC_MIX(ffn): same_span regardless of rows_active.
      for (bool rows_active : {false, true}) {
        const auto la = layer_major_lookahead(sca[0], n, plan.span_of, true, rows_active, true, runs,
                                              [&](size_t k) { return is_consumer(k, true); });
        check(la.kind == LayerMajorLookaheadKind::same_span && la.next_node == hcf[0],
              "lm lookahead: intra-span HC_SCATTER(attn) -> HC_MIX(ffn)");
      }

      // Cross-span HC_SCATTER(ffn, L0) -> PleBlock(L1): hc_scatter iff !rows_active && fused.
      {
        const auto la_ok = layer_major_lookahead(scf[0], n, plan.span_of, true, false, true, runs,
                                                 [&](size_t k) { return is_consumer(k, true); });
        check(la_ok.kind == LayerMajorLookaheadKind::hc_scatter && la_ok.next_node == ple1,
              "lm lookahead: cross-span HC_SCATTER(ffn) -> PleBlock");
        const auto la_rows = layer_major_lookahead(scf[0], n, plan.span_of, true, true, true, runs,
                                                   [&](size_t k) { return is_consumer(k, true); });
        check(la_rows.kind == LayerMajorLookaheadKind::none,
              "lm lookahead: rows_active blocks cross-span HC_SCATTER -> PleBlock");
        const auto la_unfused = layer_major_lookahead(scf[0], n, plan.span_of, true, false, true, runs,
                                                      [&](size_t k) { return is_consumer(k, false); });
        check(la_unfused.kind == LayerMajorLookaheadKind::none,
              "lm lookahead: fusion=0 blocks cross-span HC_SCATTER -> PleBlock");
      }

      // Cross-span HC_SCATTER(ffn, L1) -> HC_MIX(attn, L2).
      {
        const auto la_ok = layer_major_lookahead(scf[1], n, plan.span_of, true, false, true, runs,
                                                 [&](size_t k) { return is_consumer(k, true); });
        check(la_ok.kind == LayerMajorLookaheadKind::hc_scatter && la_ok.next_node == hca[2],
              "lm lookahead: cross-span HC_SCATTER(ffn) -> next layer HC_MIX(attn)");
      }

      // Cross-span HC_SCATTER(ffn, L2) -> output_hc (HC_COLLAPSE): only on last sub-pass when collapse is skipped.
      {
        const auto la = layer_major_lookahead(scf[2], n, plan.span_of, true, false, true, runs,
                                              [&](size_t k) { return is_consumer(k, true); });
        if (j + 1 == subs) {
          check(la.kind == LayerMajorLookaheadKind::hc_scatter && la.next_node == collapse,
                "lm lookahead: last sub-pass fuses final HC_SCATTER -> HC_COLLAPSE");
        } else {
          check(la.kind == LayerMajorLookaheadKind::none,
                "lm lookahead: earlier sub-pass never defers into skipped HC_COLLAPSE (even with MTP context)");
        }
      }

      // Non-scatter FFN at span end (if scatter were absent) must not leak lookahead across spans.
      {
        auto runs_no_scf0 = [&](size_t k) { return k != scf[0] && runs(k); };
        const auto la = layer_major_lookahead(ffn[0], n, plan.span_of, true, false, false, runs_no_scf0,
                                              [&](size_t k) { return is_consumer(k, true); });
        check(la.kind == LayerMajorLookaheadKind::none,
              "lm lookahead: non-scatter node never exposes cross-span lookahead");
      }
    }
  }

  // 2. Tapped HC model (DSpark FLYX_TAP_HC_MEAN after HC_SCATTER, plus post-norm tap keeping collapse on all slices).
  {
    const Qwen4exp q = qwen4exp(2);
    const WeightLayers wl = block_weight_layers(q.p.blocks);
    const StepPlan plan = plan_steps(q.p.nodes, wl);
    check(plan.error.empty(), "lm lookahead tapped: valid step plan");
    const size_t n = q.p.nodes.size();
    auto is_consumer = [&](size_t k) {
      if (k == q.collapse) return true;
      for (int l = 0; l < 2; ++l)
        if (k == q.ple[size_t(l)] || k == q.hc_attn[size_t(l)] || k == q.hc_ffn[size_t(l)]) return true;
      return false;
    };
    const int subs = 3;
    for (int j = 0; j < subs; ++j) {
      // Head span has COLLAPSE + normed_tap + head => collapse runs on every sub-pass, only head skips before last.
      auto runs = [&](size_t k) { return !(k == q.head && j + 1 != subs); };
      // Layer 0 HC_SCATTER(ffn) is followed by a visit tap inside layer 0's span: lookahead stops at the tap,
      // never skipping past it to layer 1's PLE!
      const auto la_tap = layer_major_lookahead(q.scatter_f[0], n, plan.span_of, true, false, true, runs, is_consumer);
      check(la_tap.kind == LayerMajorLookaheadKind::same_span && la_tap.next_node == q.scatter_f[0] + 1 &&
                q.p.nodes[la_tap.next_node].kind == NodeKind::tap,
            "lm lookahead tapped: HC_SCATTER stops at FLYX_NODE_TAP, never skipping past it to PLE");
      // Without the trailing visit tap after layer 1, HC_SCATTER(ffn, L1) fuses into COLLAPSE on ALL sub-passes.
      auto runs_no_l1_tap = [&](size_t k) {
        return !(k > q.scatter_f[1] && k < q.collapse) && runs(k);
      };
      const auto la_col =
          layer_major_lookahead(q.scatter_f[1], n, plan.span_of, true, false, true, runs_no_l1_tap, is_consumer);
      check(la_col.kind == LayerMajorLookaheadKind::hc_scatter && la_col.next_node == q.collapse,
            "lm lookahead tapped: post-norm tap keeps COLLAPSE active so every sub-pass fuses final HC_SCATTER");
    }
  }

  // 3. Free HC_SCATTER outside any span (allow_same_span=false): carries into fused consumer iff !rows_active.
  {
    const std::vector<int> span_of = {-1, 0, 0};  // node 0 free HC_SCATTER, node 1 PLE in span 0
    auto runs = [](size_t) { return true; };
    auto takes = [](size_t k) { return k == 1; };
    const auto la_ok = layer_major_lookahead(0, 3, span_of, false, false, true, runs, takes);
    check(la_ok.kind == LayerMajorLookaheadKind::hc_scatter && la_ok.next_node == 1,
          "lm lookahead free: free HC_SCATTER carries into next span consumer when !rows_active");
    const auto la_rows = layer_major_lookahead(0, 3, span_of, false, true, true, runs, takes);
    check(la_rows.kind == LayerMajorLookaheadKind::none,
          "lm lookahead free: rows_active blocks free HC_SCATTER carry");
    const auto la_tap = layer_major_lookahead(0, 3, span_of, false, false, true, runs, [](size_t) { return false; });
    check(la_tap.kind == LayerMajorLookaheadKind::none,
          "lm lookahead free: free HC_SCATTER does not carry into non-consumer");
  }
}

// ---- a static wide residual: an HC READ before each body, an HC WRITE after it (NemoChonk) --------------------------

// NemoChonk's trunk (models/nemochonk): embed, HC EXPAND; per GGUF block its READ, mixer and WRITE and, where it has an
// FFN, the FFN's READ, body and WRITE (an MoE's shared expert, the MLP beside its experts, after that WRITE and never
// run); the head's READ, the MTP drafter's context, the head; the MTP drafter's blocks after them.  The blocks M- (a
// gated delta product and a dense MLP), *E (an attention and an MoE), ME (a gated delta product and an MoE) and M (a
// gated delta product alone), each as plan.cpp's classification gives it: a READ before a body an HC MIX's part, a
// WRITE hc_tail, the head's READ none (its node a head lead).
struct Nemo {
  Program p;
  std::vector<char> has_ffn;
  std::vector<int> read_a_b, mixer_b, write_a_b, read_f_b, ffn_b, write_f_b, shared_b;  // blocks, -1 where none
  std::vector<size_t> read_a, mixer, write_a, read_f, ffn, write_f;                    // nodes, kNoNode where none
  int read_head_b = -1, mtp_attn_b = -1, mtp_ffn_b = -1;
  size_t embed = 0, expand = 0, read_head = 0, head = 0, ctx = kNoNode;
  size_t last_write(size_t l) const { return has_ffn[l] ? write_f[l] : write_a[l]; }
};

Nemo nemochonk(bool mtp_context) {
  Nemo q;
  Program& p = q.p;
  const int embed_b = p.free_block(), expand_b = p.free_block();
  for (const std::string kind : {"M-", "*E", "ME", "M"}) {
    const bool ffn = kind.size() == 2, moe = ffn && kind[1] == 'E';
    q.has_ffn.push_back(ffn);
    q.read_a_b.push_back(p.block(LayerPart::hc_mix));
    q.mixer_b.push_back(p.block(LayerPart::mixer));
    q.write_a_b.push_back(p.block(LayerPart::hc_tail));
    q.read_f_b.push_back(ffn ? p.block(LayerPart::hc_mix) : -1);
    q.ffn_b.push_back(ffn ? p.block(LayerPart::ffn) : -1);
    q.write_f_b.push_back(ffn ? p.block(LayerPart::hc_tail) : -1);
    q.shared_b.push_back(moe ? p.block(LayerPart::ffn, /*target=*/false) : -1);  // never RUN: no target block
    if (moe) p.blocks[size_t(q.ffn_b.back())].beside = q.shared_b.back();
  }
  q.read_head_b = p.block(LayerPart::none);
  const int head_b = p.free_block();
  q.mtp_attn_b = p.block(LayerPart::mixer, /*target=*/false);
  q.mtp_ffn_b = p.block(LayerPart::ffn, /*target=*/false);
  const int mtp_shared_b = p.block(LayerPart::ffn, /*target=*/false);
  p.blocks[size_t(q.mtp_ffn_b)].beside = mtp_shared_b;
  const int mtp_b = p.block(LayerPart::none, /*target=*/false);
  q.embed = p.node(NodeKind::embed, embed_b);
  q.expand = p.node(NodeKind::hc_expand, expand_b);
  for (size_t l = 0; l < q.has_ffn.size(); ++l) {
    q.read_a.push_back(p.run(q.read_a_b[l]));
    q.mixer.push_back(p.run(q.mixer_b[l]));
    q.write_a.push_back(p.run(q.write_a_b[l]));
    q.read_f.push_back(q.has_ffn[l] ? p.run(q.read_f_b[l]) : kNoNode);
    q.ffn.push_back(q.has_ffn[l] ? p.run(q.ffn_b[l]) : kNoNode);
    q.write_f.push_back(q.has_ffn[l] ? p.run(q.write_f_b[l]) : kNoNode);
  }
  q.read_head = p.node(NodeKind::head_lead, q.read_head_b);  // program_nodes: an HC READ no layer holds
  if (mtp_context) q.ctx = p.node(NodeKind::drafter_context, mtp_b);
  q.head = p.node(NodeKind::head, head_b);
  return q;
}

void nemochonk_shaped_layers() {
  for (bool mtp_context : {false, true}) {
    const Nemo q = nemochonk(mtp_context);
    WeightLayers wl = block_weight_layers(q.p.blocks);
    wl.context_reads_head = mtp_context;  // program_weight_layers: the MTP borrows the target's head, its norm with it
    check(wl.blocks.size() == 4, "nemochonk: one weight layer a GGUF block");
    for (size_t l = 0; l < q.has_ffn.size() && l < wl.blocks.size(); ++l) {
      auto owned = [&](int b, LayerPart half, LayerMember member) {
        const LayerOwner o = wl.owner[size_t(b)];
        return o.layer == int(l) && o.half == half && o.member == member;
      };
      check(owned(q.read_a_b[l], LayerPart::mixer, LayerMember::hc_mix), "nemochonk: the mixer's READ leads its half");
      check(owned(q.mixer_b[l], LayerPart::mixer, LayerMember::anchor), "nemochonk: the mixer anchors its half");
      check(owned(q.write_a_b[l], LayerPart::mixer, LayerMember::tail), "nemochonk: the mixer's WRITE, its half's tail");
      std::vector<int> blocks = {q.read_a_b[l], q.mixer_b[l], q.write_a_b[l]};
      if (q.has_ffn[l]) {
        check(owned(q.read_f_b[l], LayerPart::ffn, LayerMember::hc_mix), "nemochonk: the FFN's READ leads its half");
        check(owned(q.ffn_b[l], LayerPart::ffn, LayerMember::anchor), "nemochonk: the FFN anchors its half");
        check(owned(q.write_f_b[l], LayerPart::ffn, LayerMember::tail), "nemochonk: the FFN's WRITE, its half's tail");
        blocks.push_back(q.read_f_b[l]);
        blocks.push_back(q.ffn_b[l]);
        if (q.shared_b[l] >= 0) {
          check(owned(q.shared_b[l], LayerPart::ffn, LayerMember::beside),
                "nemochonk: the shared expert (the MLP beside the experts) is the MoE's");
          blocks.push_back(q.shared_b[l]);
        }
        blocks.push_back(q.write_f_b[l]);
      }
      check(wl.blocks[l] == blocks, "nemochonk: a layer's blocks in weight_layers()' order (the beside MLP with its MoE)");
      check(wl.has_mixer[l] && wl.has_ffn[l] == q.has_ffn[l], "nemochonk: M-, *E and ME hold both halves, M one");
    }
    check(wl.owner[size_t(q.read_head_b)].layer < 0, "nemochonk: the head's READ is no dense layer's");
    check(wl.owner[size_t(q.mtp_attn_b)].layer < 0 && wl.owner[size_t(q.mtp_ffn_b)].layer < 0,
          "nemochonk: the MTP drafter's blocks are in no layer");

    const StepPlan plan = plan_steps(q.p.nodes, wl);
    check(plan.error.empty(), "nemochonk: the trunk takes a step order");
    std::vector<std::pair<int, int>> want = {{FLYX_RES_STEP_EMBED, -1}, {FLYX_RES_STEP_LAYER, 0},
                                             {FLYX_RES_STEP_LAYER, 1},  {FLYX_RES_STEP_LAYER, 2},
                                             {FLYX_RES_STEP_LAYER, 3}};
    if (mtp_context) want.push_back({FLYX_RES_STEP_DRAFTER_CONTEXT, -1});
    want.push_back({FLYX_RES_STEP_HEAD, -1});
    check(identities(plan) == want, "nemochonk: embed, a visit a GGUF block, (the MTP's context,) the head");
    if (identities(plan) != want) continue;
    for (size_t l = 0; l < 4; ++l) {
      const StepSpan& sp = plan.spans[1 + l];
      check(sp.layer == int(l) && sp.begin == q.read_a[l] && sp.end == q.last_write(l) + 1,
            "nemochonk: a visit's step from its mixer's READ through its last WRITE");
      check(sp.anchor == q.mixer[l] && sp.last_member == q.last_write(l),
            "nemochonk: the mixer anchors a visit, its last WRITE is the visit's last node of its own");
      check(sp.ffn_begin == q.read_f[l],
            "nemochonk: the FFN half begins at its READ (a leaf plan's second step), the mixer's WRITE in the first");
      for (size_t w : {q.write_a[l], q.write_f[l]}) {
        if (w == kNoNode) continue;
        check(plan.span_of[w] == int(1 + l), "nemochonk: a WRITE runs in its body's visit");
        for (const StepSpan& other : plan.spans) check(other.begin != w, "nemochonk: no step opens at a WRITE");
      }
    }
    const Binding bound = walk(q.p, wl, plan);
    check(bound.unbound == 0 && bound.nested == 0 && bound.steps == int(plan.spans.size()),
          "nemochonk: every READ, body and WRITE runs in the step bound for its layer, none nested");
    check(plan.spans[0].begin == q.embed && plan.spans[0].end == q.expand + 1, "nemochonk: EXPAND ends the embed step");
    check(plan.spans[5].begin == q.read_head && plan.span_of[q.read_head] == 5,
          "nemochonk: the step after the trunk opens at the head's READ (a head lead: the head object's weights)");
    check(leads_outside_steps(q.p.nodes, plan, NodeKind::head_lead).empty(), "nemochonk: no head lead outside a step");
    if (mtp_context) {
      check(plan.spans[5].end == q.ctx + 1 && plan.spans[5].last_member == q.ctx,
            "nemochonk: the MTP's context, which reads the head's norm, in the step the head's READ leads");
      check(plan.spans[6].begin == q.head && plan.spans[6].end == q.head + 1, "nemochonk: the head, its own step");
      // An MTP with a head of its own reads none of the head object in its context: the READ is no lead of that step,
      // and named outside every step (plan.cpp refuses the pass).
      WeightLayers own = wl;
      own.context_reads_head = false;
      const StepPlan apart = plan_steps(q.p.nodes, own);
      check(apart.error.empty() && apart.spans.size() == 7 && apart.spans[5].begin == q.ctx &&
                leads_outside_steps(q.p.nodes, apart, NodeKind::head_lead) == std::vector<size_t>{q.read_head},
            "nemochonk: a context that reads none of the head's weights leaves the head's READ outside every step");
    } else {
      check(plan.spans[5].end == q.head + 1, "nemochonk: the head's step ends at the head");
    }
    for (size_t i = 0; i < q.p.nodes.size(); ++i) check(plan.span_of[i] >= 0, "nemochonk: every node in a step");
  }

  // Layer-major (plan.cpp forward_layer_major; it refuses NemoChonk's MTP, so no context): each span over the
  // sub-passes in turn.  The head's span holds the head's READ and the last row's head alone, so both run on the last
  // sub-pass alone (span_skips_collapse_before_last, as model_tree_builder.cpp's head step of the last slice).
  {
    const Nemo q = nemochonk(false);
    const WeightLayers wl = block_weight_layers(q.p.blocks);
    const StepPlan plan = plan_steps(q.p.nodes, wl);
    const size_t n = q.p.nodes.size();
    const int subs = 3;
    auto runs = [&](size_t k, int j) { return !((k == q.read_head || k == q.head) && j + 1 != subs); };
    // The steps the pass opens (layer_major_prefill_steps: a span's on each sub-pass one of its nodes runs on), each
    // with the first and last of its nodes run there.
    using Step = std::tuple<int, int, int, size_t, size_t>;  // kind, visit, slice, first node, last node
    std::vector<Step> steps, want;
    for (const StepSpan& sp : plan.spans)
      for (int j = 0; j < subs; ++j) {
        size_t first = kNoNode, last = kNoNode;
        for (size_t i = sp.begin; i < sp.end; ++i)
          if (runs(i, j)) {
            if (first == kNoNode) first = i;
            last = i;
          }
        if (first != kNoNode) steps.emplace_back(sp.kind, sp.visit, j, first, last);
      }
    for (int j = 0; j < subs; ++j) want.emplace_back(FLYX_RES_STEP_EMBED, -1, j, q.embed, q.expand);
    for (size_t l = 0; l < 4; ++l)
      for (int j = 0; j < subs; ++j) want.emplace_back(FLYX_RES_STEP_LAYER, int(l), j, q.read_a[l], q.last_write(l));
    want.emplace_back(FLYX_RES_STEP_HEAD, -1, subs - 1, q.read_head, q.head);
    check(plan.error.empty() && steps == want,
          "nemochonk layer-major: each visit's step on every sub-pass from its READ through its last WRITE, the head's "
          "on the last alone from the head's READ");
    for (int j = 0; j < subs; ++j) {
      auto runs_j = [&](size_t k) { return runs(k, j); };
      auto takes = [](size_t) { return true; };
      for (size_t l = 0; l < 4; ++l) {
        // The mixer's WRITE sees the FFN's READ next in its step on every sub-pass, as pass by pass (the fused WRITE
        // and READ); a visit's last WRITE leaves nothing pending past its step (no SCATTER: it runs unfused there).
        if (q.has_ffn[l]) {
          const LayerMajorLookahead mid =
              layer_major_lookahead(q.write_a[l], n, plan.span_of, true, false, false, runs_j, takes);
          check(mid.kind == LayerMajorLookaheadKind::same_span && mid.next_node == q.read_f[l],
                "nemochonk layer-major: the mixer's WRITE, then the FFN's READ in the same step");
        }
        const LayerMajorLookahead end =
            layer_major_lookahead(q.last_write(l), n, plan.span_of, true, false, false, runs_j, takes);
        check(end.kind == LayerMajorLookaheadKind::none, "nemochonk layer-major: no lookahead past a visit's WRITE");
      }
    }
  }

  // A loop over the same READ, body and WRITE blocks: each pass over them a visit of its own, opened at the mixer's
  // READ; a WRITE, which runs after its body has, never opens one.
  {
    Program h;
    const int ra = h.block(LayerPart::hc_mix), a = h.block(LayerPart::mixer), wa = h.block(LayerPart::hc_tail);
    const int rf = h.block(LayerPart::hc_mix), f = h.block(LayerPart::ffn), wf = h.block(LayerPart::hc_tail);
    for (int pass = 0; pass < 2; ++pass)
      for (int b : {ra, a, wa, rf, f, wf}) h.run(b);
    const WeightLayers hw = block_weight_layers(h.blocks);
    const StepPlan hp = plan_steps(h.nodes, hw);
    check(hp.error.empty() && hp.spans.size() == 2 && hp.spans[0].begin == 0 && hp.spans[0].end == 6 &&
              hp.spans[1].begin == 6 && hp.spans[1].end == 12 && hp.spans[1].visit == 1,
          "nemochonk repeat: two visits, each from its READ through its WRITE");
    check(walk(h, hw, hp).unbound == 0, "nemochonk repeat: both visits bound");
  }
}

// NemoChonk's description as weight_layers() reads it, in models/nemochonk/'s order (a WRITE right after its body):
// embed, HC EXPAND, the blocks M-, *E, ME, M (each its READ, mixer, WRITE and, with an FFN, the FFN's READ, body and
// WRITE; an MoE's shared MLP after them; the READ of a block with experts with side rows, its MoE routed from them),
// the head's READ (no norm), the head, then the MTP drafter (its attention, its MoE and the MLP beside it, the MTP
// block); and its prefill program (every target block but the beside MLPs, the head on the last row, the MTP's
// context).  Each READ and WRITE weight is a tensor of 2^k bytes of its own (k >= 10), so a sum of them names the set;
// the fields READ and WRITE do not read (a READ's side read without has_side, its retention; a WRITE's norm) name one
// weight of 1 byte; the bodies and the head read none (weight 0, every zeroed field's, has no tensor).
struct NemoDesc {
  std::vector<flyx_block> blocks;
  std::vector<char> draft;
  std::deque<flyx_tensor_view> views;  // the weights' tensors (a deque: their addresses stay put)
  std::vector<flyx_weight> weights = std::vector<flyx_weight>(1);
  std::vector<flyx_node> program;
  int unread = -1;
  uint64_t next_bytes = uint64_t(1) << 10;
  int embed = -1, expand = -1, read_head = -1, head = -1, mtp_attn = -1, mtp_moe = -1, mtp_shared = -1, mtp = -1;
  std::vector<int> read_a, mixer, write_a, read_f, ffn, write_f, shared;  // -1 where none

  NemoDesc() = default;
  NemoDesc(NemoDesc&&) = default;
  NemoDesc(const NemoDesc&) = delete;

  int tensor(uint64_t bytes) {
    flyx_tensor_view& v = views.emplace_back();
    v.nbytes = bytes;
    flyx_weight w{};
    w.t = &v;
    weights.push_back(w);
    return int(weights.size()) - 1;
  }
  int counted() {
    const int w = tensor(next_bytes);
    next_bytes <<= 1;
    return w;
  }
  // An HC weight of the shape open's rules take (core/interfaces/abi_checks.h): [streams] F32, or [streams, streams]
  // F32 for a retention.
  int hc_weight(int ndim) {
    const int w = counted();
    flyx_tensor_view& v = views.back();
    v.dtype = FLYX_DT_F32;
    v.ndim = ndim;
    v.shape[0] = v.shape[1] = 3;
    return w;
  }
  int add(int32_t kind) {
    flyx_block b{};
    b.kind = kind;
    blocks.push_back(b);
    draft.push_back(0);
    return int(blocks.size()) - 1;
  }
  int hc(int32_t phase) {
    const int i = add(FLYX_BLOCK_HC);
    blocks[size_t(i)].hc.phase = phase;
    blocks[size_t(i)].hc.streams = 3;
    return i;
  }
  int read(bool norm, bool side) {
    const int i = hc(FLYX_HC_READ);
    flyx_hc_block& h = blocks[size_t(i)].hc;
    h.weights = hc_weight(1);
    h.norm.w = norm ? counted() : -1;
    h.has_side = side;
    h.side_weights = side ? hc_weight(1) : unread;
    h.side_norm.w = side ? counted() : unread;
    h.retain = unread;
    return i;
  }
  int write() {
    const int i = hc(FLYX_HC_WRITE);
    flyx_hc_block& h = blocks[size_t(i)].hc;
    h.weights = hc_weight(1);
    h.retain = hc_weight(2);
    h.norm.w = h.side_weights = h.side_norm.w = unread;
    return i;
  }
  double nbytes(int w) const {
    return w > 0 && w < int(weights.size()) && weights[size_t(w)].t ? double(weights[size_t(w)].t->nbytes) : 0.0;
  }
  // A block's READ or WRITE weights as a layer holds them (decoder_tree.cpp's dense bytes, step_work.cpp's visits): a
  // READ's weights, norm and, with has_side, side read; a WRITE's weights and retention.
  double hc_bytes(int b) const {
    const flyx_block& blk = blocks[size_t(b)];
    if (blk.kind != FLYX_BLOCK_HC) return 0.0;
    const flyx_hc_block& h = blk.hc;
    if (h.phase == FLYX_HC_READ)
      return nbytes(h.weights) + nbytes(h.norm.w) + (h.has_side ? nbytes(h.side_weights) + nbytes(h.side_norm.w) : 0.0);
    if (h.phase == FLYX_HC_WRITE) return nbytes(h.weights) + nbytes(h.retain);
    return 0.0;
  }
  flyx_model_desc desc() const {
    flyx_model_desc d{};
    d.hidden = 8;
    d.vocab = 16;
    d.n_weights = int32_t(weights.size());
    d.n_blocks = int32_t(blocks.size());
    d.weights = weights.data();
    d.blocks = blocks.data();
    return d;
  }
};

NemoDesc nemo_desc() {
  NemoDesc n;
  n.unread = n.tensor(1);
  n.embed = n.add(FLYX_BLOCK_EMBED);
  n.expand = n.hc(FLYX_HC_EXPAND);
  for (const std::string kind : {"M-", "*E", "ME", "M"}) {
    const bool ffn = kind.size() == 2, moe = ffn && kind[1] == 'E';
    n.read_a.push_back(n.read(/*norm=*/true, /*side=*/moe));
    n.mixer.push_back(n.add(kind[0] == '*' ? FLYX_BLOCK_ATTN : FLYX_BLOCK_GDN));
    n.write_a.push_back(n.write());
    n.read_f.push_back(ffn ? n.read(/*norm=*/true, /*side=*/false) : -1);
    n.ffn.push_back(ffn ? n.add(moe ? FLYX_BLOCK_MOE : FLYX_BLOCK_MLP) : -1);
    n.write_f.push_back(ffn ? n.write() : -1);
    n.shared.push_back(moe ? n.add(FLYX_BLOCK_MLP) : -1);
    if (moe) {
      flyx_moe_block& m = n.blocks[size_t(n.ffn.back())].moe;
      m.has_mlp = 1;
      m.mlp = n.shared.back();
      m.routed_from_side = 1;
    }
  }
  n.read_head = n.read(/*norm=*/false, /*side=*/false);
  n.head = n.add(FLYX_BLOCK_HEAD);
  n.blocks[size_t(n.head)].head.hidden = 8;
  n.blocks[size_t(n.head)].head.vocab = 16;
  n.mtp_attn = n.add(FLYX_BLOCK_ATTN);
  n.mtp_moe = n.add(FLYX_BLOCK_MOE);
  n.mtp_shared = n.add(FLYX_BLOCK_MLP);
  n.mtp = n.add(FLYX_BLOCK_MTP);
  flyx_moe_block& mm = n.blocks[size_t(n.mtp_moe)].moe;
  mm.has_mlp = 1;
  mm.mlp = n.mtp_shared;
  mm.routed_from_side = 1;  // the MTP block's own side rows
  flyx_mtp_block& t = n.blocks[size_t(n.mtp)].mtp;
  t.attn = n.mtp_attn;
  t.mlp = n.mtp_moe;
  t.embed = n.embed;
  t.head = n.head;
  for (int d : {n.mtp_attn, n.mtp_moe, n.mtp}) n.draft[size_t(d)] = 1;  // as bind's drafter_blocks() marks them
  auto run = [&](int b, int32_t last_row = 0) {
    if (b >= 0) n.program.push_back({FLYX_NODE_RUN, b, last_row, 0});
  };
  run(n.embed);
  run(n.expand);
  for (size_t l = 0; l < n.read_a.size(); ++l)
    for (int b : {n.read_a[l], n.mixer[l], n.write_a[l], n.read_f[l], n.ffn[l], n.write_f[l]}) run(b);
  run(n.read_head);
  run(n.head, 1);
  n.program.push_back({FLYX_NODE_CONTEXT, n.mtp, 0, 0});
  return n;
}

// plan.cpp's classification of the blocks a program runs (program_weight_layers): a target block is one the program
// runs and no drafter's; a READ before a body has an HC MIX's part, the head's READ (its next target block the head)
// none, a WRITE hc_tail.
std::vector<LayerBlock> classify(const NemoDesc& n) {
  const size_t nb = n.blocks.size();
  std::vector<char> runs(nb, 0);
  for (const flyx_node& nd : n.program)
    if (nd.kind == FLYX_NODE_RUN) runs[size_t(nd.block)] = 1;
  std::vector<LayerBlock> lb(nb);
  for (size_t i = 0; i < nb; ++i) {
    const flyx_block& b = n.blocks[i];
    LayerBlock& o = lb[i];
    o.target = runs[i] && !n.draft[i];
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN) {
      o.part = LayerPart::mixer;
    } else if (b.kind == FLYX_BLOCK_MLP) {
      o.part = LayerPart::ffn;
    } else if (b.kind == FLYX_BLOCK_MOE) {
      o.part = LayerPart::ffn;
      o.beside = b.moe.has_mlp ? b.moe.mlp : -1;
    } else if (b.kind == FLYX_BLOCK_HC && (b.hc.phase == FLYX_HC_MIX || b.hc.phase == FLYX_HC_READ)) {
      o.part = LayerPart::hc_mix;
    } else if (b.kind == FLYX_BLOCK_HC && b.hc.phase == FLYX_HC_WRITE) {
      o.part = LayerPart::hc_tail;
    } else if (b.kind == FLYX_BLOCK_PLE) {
      o.part = LayerPart::lead;
    }
  }
  for (size_t i = 0; i < nb; ++i) {
    if (n.blocks[i].kind != FLYX_BLOCK_HC || n.blocks[i].hc.phase != FLYX_HC_READ || !lb[i].target) continue;
    size_t next = i + 1;
    while (next < nb && !lb[next].target) ++next;
    if (next < nb && n.blocks[next].kind == FLYX_BLOCK_HEAD) lb[i].part = LayerPart::none;
  }
  return lb;
}

// weight_layers() on NemoChonk's description: the layers block_weight_layers() gives over plan.cpp's classification,
// the head's READ with the head.  The layers rest on open's rules of READ and WRITE (core/interfaces/abi_checks.h
// hc_read_write_refusal), which take NemoChonk's description and refuse, in their words, a WRITE not right after its
// body and a READ's side rows no single MoE of its layer reads.
void nemochonk_weight_layers() {
  namespace checks = flyx::interfaces::abi_checks;
  auto open_refusal = [](const NemoDesc& n) { return checks::hc_read_write_refusal(n.desc()); };
  {
    const NemoDesc n = nemo_desc();
    check(open_refusal(n).empty(), "open's rules take NemoChonk's description");
    const std::vector<WeightLayer> layers = weight_layers(n.desc(), n.draft);
    check(layers.size() == 6, "weight_layers: the embedding's, a dense layer a GGUF block, the head's");
    if (layers.size() == 6) {
      check(layers.front().kind == WeightLayerKind::embed && layers.front().blocks == std::vector<int>{n.embed},
            "weight_layers: the embedding's layer (EXPAND has no weights)");
      check(layers.back().kind == WeightLayerKind::head && layers.back().blocks == std::vector<int>{n.read_head, n.head},
            "weight_layers: the head's READ with the head");
      const WeightLayers mirror = block_weight_layers(classify(n));
      check(mirror.blocks.size() == 4, "weight_layers: block_weight_layers() gives as many layers");
      for (size_t l = 0; l < 4 && l < mirror.blocks.size(); ++l)
        check(layers[1 + l].kind == WeightLayerKind::dense_layer && layers[1 + l].blocks == mirror.blocks[l],
              "weight_layers: each dense layer as block_weight_layers() gives it over plan.cpp's classification");
      check(layers[2].blocks == std::vector<int>{n.read_a[1], n.mixer[1], n.write_a[1], n.read_f[1], n.ffn[1],
                                                 n.shared[1], n.write_f[1]},
            "weight_layers: *E's READ, attention, WRITE, READ, MoE with its shared MLP, WRITE");
    }
  }
  auto write_refused = [](int i) { return checks::block_refusal(FLYX_BLOCK_HC, i, checks::kHcWriteAfterBody); };
  auto side_refused = [](int i) { return checks::block_refusal(FLYX_BLOCK_HC, i, checks::kHcSideReader); };
  auto give_side = [](NemoDesc& c, int read) {  // *E's side read on another READ
    flyx_hc_block& h = c.blocks[size_t(read)].hc;
    h.has_side = 1;
    h.side_weights = c.blocks[size_t(c.read_a[1])].hc.side_weights;
    h.side_norm = c.blocks[size_t(c.read_a[1])].hc.side_norm;
  };
  {
    NemoDesc c = nemo_desc();  // M-'s mixer a second READ: its WRITE right after a READ
    c.blocks[size_t(c.mixer[0])] = c.blocks[size_t(c.read_a[0])];
    check(open_refusal(c) == write_refused(c.write_a[0]), "open's rules: a WRITE right after a READ is refused");
  }
  {
    NemoDesc c = nemo_desc();  // *E's FFN WRITE after the MLP beside its experts
    std::swap(c.blocks[size_t(c.write_f[1])], c.blocks[size_t(c.shared[1])]);
    c.blocks[size_t(c.ffn[1])].moe.mlp = c.write_f[1];
    check(open_refusal(c) == write_refused(c.shared[1]),
          "open's rules: a WRITE after the MoE's beside MLP (not right after its body) is refused");
  }
  {
    NemoDesc c = nemo_desc();  // ME's MoE not routed from the side rows its READ writes
    c.blocks[size_t(c.ffn[2])].moe.routed_from_side = 0;
    check(open_refusal(c) == side_refused(c.read_a[2]), "open's rules: side rows no MoE reads are refused");
  }
  {
    NemoDesc c = nemo_desc();  // *E's FFN READ a second side writer, between its mixer's READ and the MoE
    give_side(c, c.read_f[1]);
    check(open_refusal(c) == side_refused(c.read_a[1]),
          "open's rules: side rows another side writer comes after before the MoE are refused");
  }
  {
    NemoDesc c = nemo_desc();  // side rows on M-'s READ, none on *E's: *E's MoE is the next layer's
    give_side(c, c.read_a[0]);
    c.blocks[size_t(c.read_a[1])].hc.has_side = 0;
    check(open_refusal(c) == side_refused(c.read_a[0]),
          "open's rules: side rows only the next layer's MoE would read are refused");
  }
  {
    NemoDesc c = nemo_desc();  // side rows on M's READ: no MoE before the head
    give_side(c, c.read_a[3]);
    check(open_refusal(c) == side_refused(c.read_a[3]), "open's rules: side rows of a layer with no MoE refused");
  }
  {
    NemoDesc c = nemo_desc();  // side rows on the head's READ
    give_side(c, c.read_head);
    check(open_refusal(c) == side_refused(c.read_head), "open's rules: side rows on the head's READ refused");
  }
  {
    // A dynamic wide residual (qwen4exp's): PLE, HC MIX, attention, SCATTER, HC MIX, MoE, SCATTER; output_hc's
    // COLLAPSE; the head.  The PLE and both MIXes with their layer's bodies, the COLLAPSE with the head.
    NemoDesc c;
    const int e = c.add(FLYX_BLOCK_EMBED);
    c.hc(FLYX_HC_EXPAND);
    const int ple = c.add(FLYX_BLOCK_PLE), mix_a = c.hc(FLYX_HC_MIX), a = c.add(FLYX_BLOCK_ATTN);
    const int scatter_a = c.hc(FLYX_HC_SCATTER), mix_f = c.hc(FLYX_HC_MIX), f = c.add(FLYX_BLOCK_MOE);
    const int scatter_f = c.hc(FLYX_HC_SCATTER), collapse = c.hc(FLYX_HC_COLLAPSE), h = c.add(FLYX_BLOCK_HEAD);
    const std::vector<WeightLayer> layers = weight_layers(c.desc(), c.draft);
    check(layers.size() == 3 && layers[0].blocks == std::vector<int>{e} &&
              layers[1].blocks == std::vector<int>{ple, mix_a, a, mix_f, f} &&
              layers[2].blocks == std::vector<int>{collapse, h},
          "weight_layers: qwen4exp's layers (PLE and the MIXes with their bodies, COLLAPSE with the head)");
    for (int s : {scatter_a, scatter_f})
      for (const WeightLayer& l : layers)
        check(std::find(l.blocks.begin(), l.blocks.end(), s) == l.blocks.end(), "weight_layers: a SCATTER in none");
  }
}

// core/plan/step_work.cpp's visits over NemoChonk's description: a visit a weight layer, holding the layer's READ and
// WRITE weights (a READ's norm and, with side rows, its side read; a WRITE's retention, never the fields they do not
// read), and the head's READ in the head's bytes.
void nemochonk_visit_work() {
  const NemoDesc n = nemo_desc();
  const flyx_model_desc d = n.desc();
  const std::vector<WeightLayer> layers = weight_layers(d, n.draft);
  const auto work = flyx::plan::ExactStepWorkModel::from_desc(d, n.program);
  check(work && work->visit_count() == 4, "step work: a visit a GGUF block");
  if (!work || work->visit_count() != 4 || layers.size() != 6) return;
  for (size_t l = 0; l < 4; ++l) {
    double held = 0.0;
    for (int b : layers[1 + l].blocks) held += n.hc_bytes(b);
    check(held > 0.0 && work->visits()[l].dense_weight_bytes == held,
          "step work: a visit's dense bytes are its weight layer's READ and WRITE weights");
  }
  // a pass of one row holds the head's weights and one embedding row (2 bytes a hidden value)
  check(work->prefill_pass_work(1, 0, 1).held_bytes - 2.0 * d.hidden == n.hc_bytes(n.read_head),
        "step work: the head's READ weights are the head's");
  // The dense layer's MLP: a product a matrix, RELU2's up and down alone (gate -1).
  for (const int gate : {0, -1}) {
    NemoDesc m = nemo_desc();
    flyx_mlp_block& f = m.blocks[size_t(m.ffn[0])].mlp;
    f.hidden = 8;
    f.inter = 32;
    f.gate = gate;
    const auto priced = flyx::plan::ExactStepWorkModel::from_desc(m.desc(), m.program);
    check(priced && priced->visit_count() == 4 &&
              priced->visits()[0].dense_flops_per_row == 2.0 * (gate < 0 ? 2.0 : 3.0) * 8.0 * 32.0,
          std::string("step work: ") + (gate < 0 ? "a squared-ReLU MLP is two products" : "a gated MLP is three products"));
  }
}

}  // namespace

int main() {
  qwen4exp_hc_layers();
  qwen4exp_spec_prefill_order();
  qwen4exp_tree_route();
  fixed_weight_members();
  per_layer_inputs_lead();
  leads_fall_back();
  inkling_layers();
  qwen35_layers();
  repeated_visits();
  one_half_layers();
  beside_mlp();
  weight_layer_rules();
  tails();
  refused();
  layer_major_hc_scatter_lookahead();
  nemochonk_shaped_layers();
  nemochonk_weight_layers();
  nemochonk_visit_work();
  return flyx::test::finish("step_spans_test");
}
