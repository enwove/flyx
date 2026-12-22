// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prefill steps of a program's nodes (backends/cuda/regions/step_spans.h): every node of a weight layer runs while
// a step bound for that layer is open, whatever the program puts between the layer's blocks (an HC SCATTER, a tap, an
// HC MIX before the FFN; a PLE its layer holds; a lead -- a PLE no layer holds, a COLLAPSE -- right before a step's
// first node, an HC EXPAND after the embedding), checked by walking the nodes the way PagedPassScope binds a step's
// weights; the layers are LayerRing's weight_layers() (a PLE in its mixer's layer); a COLLAPSE left outside the head's
// step is named (leads_outside_steps); programs no step order takes are refused.  No GPU.
#include "backends/cuda/regions/step_spans.h"

#include <string>
#include <vector>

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
  return flyx::test::finish("step_spans_test");
}
