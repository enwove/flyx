// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2's resource manifest on a small synthetic layout (2 prelude layers, 2 core layers run 3 times, 1 coda
// layer: 9 visits): the steps in execution order, one owner for every object, the bank and loop-state reads, sizes as
// functions of the plan's variables, and the walk over it.
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>

#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "models/inkling2/manifest.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using namespace flyx::models::inkling2;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::StepKind;

namespace {

Layout small_layout(bool drafter) {
  Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  const int physical = 5;
  L.dense_bytes.assign(size_t(physical), 1000);
  L.expert_bytes.assign(size_t(physical), 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    VisitShape v;
    v.physical_layer = layer;
    v.pass = pass;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4, v.n_kv = 2, v.head_dim = 16, v.d_rel = 4, v.conv = 4;
    v.n_experts = 16, v.top_k = 2, v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, 0, true, 8, 0);
  visit(1, 0, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, pass, pass == 0, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  if (drafter) {
    L.taps = {{3, false}, {9, true}};
    L.drafter.present = true;
    L.drafter.hidden = 64, L.drafter.n_heads = 4, L.drafter.n_kv = 2, L.drafter.head_dim = 16, L.drafter.inter = 64;
    L.drafter.layers = 2, L.drafter.block = 8, L.drafter.n_taps = 2, L.drafter.vocab_out = 100;
    L.drafter.window = {0, 16};
    // DFlash2-like: the shared part (its context step's) and two layers only the round reads.
    L.drafter.parts = {{"drafter shared", 3000, true}, {"drafter layer 0", 2000, false}, {"drafter layer 1", 2000, false}};
  }
  return L;
}

const interfaces::ResourceObject* find_object(const ResourceManifest& m, const std::string& name) {
  for (const auto& o : m.objects)
    if (o.name == name) return &o;
  return nullptr;
}

bool step_reads(const ResourceManifest& m, const interfaces::ResourceStep& st, const std::string& object) {
  for (const auto& u : st.uses)
    if (m.objects[size_t(u.object)].name == object && (int(u.access) & int(interfaces::Access::read))) return true;
  return false;
}

}  // namespace

int main() {
  const Layout L = small_layout(true);
  ManifestRequest req;
  req.rows = 1000;
  req.context = 1200;

  {  // a prompt pass: embedding, the 9 visits in order, the head
    const ResourceManifest m = build_manifest(L, req);
    check(m.visits == 9, "9 visits");
    check(m.steps.size() == 11, "embedding, 9 visits and the head are 11 steps");
    check(m.steps.front().kind == StepKind::embed && m.steps.back().kind == StepKind::head, "embedding first, head last");
    std::vector<int> layers;
    for (const auto& st : m.steps)
      if (st.kind == StepKind::layer) layers.push_back(st.physical_layer);
    check(layers == std::vector<int>({0, 1, 2, 3, 2, 3, 2, 3, 4}), "the core's two layers run three times in order");

    // one owner each, in range; weights belong to a layer, K/V and ShortConv to a visit, taps to the tapped visit
    std::set<std::string> names;
    std::set<uint64_t> keys;
    bool owners_ok = true, names_unique = true, keys_unique = true;
    for (const auto& o : m.objects) {
      names_unique = names_unique && names.insert(o.name).second;
      keys_unique = keys_unique && o.key != 0 && keys.insert(o.key).second;
      switch (o.kind) {
        case ObjectKind::dense_weights:
        case ObjectKind::expert_group: owners_ok = owners_ok && o.owner.kind == OwnerKind::layer && o.owner.index < 5; break;
        case ObjectKind::kv_exact:
        case ObjectKind::kv_draft:
        case ObjectKind::recurrent_state: owners_ok = owners_ok && o.owner.kind == OwnerKind::visit && o.owner.index < 9; break;
        case ObjectKind::embed_weights:
        case ObjectKind::head_weights: owners_ok = owners_ok && o.owner.kind == OwnerKind::model; break;
        default: break;
      }
    }
    check(owners_ok, "weights belong to layers, K/V and state to visits, embedding and head to the model");
    check(names_unique, "no two objects share a name (each is one object with one owner)");
    check(keys_unique, "every object has a unique non-zero stable identity key");
    int dense = 0, groups = 0, kv = 0;
    for (const auto& o : m.objects) {
      dense += o.kind == ObjectKind::dense_weights;
      groups += o.kind == ObjectKind::expert_group;
      kv += o.kind == ObjectKind::kv_exact;
    }
    check(dense == 5, "dense weights once per physical layer (not per visit)");
    check(groups == 5 * 2, "16 experts on the 8-expert grid: two groups a layer");
    check(kv == 18, "K/V objects two per visit (K with scales, V with scales)");
    uint64_t expert_sum = 0;
    for (const auto& o : m.objects)
      if (o.kind == ObjectKind::expert_group && o.owner.index == 3) expert_sum += o.bytes;
    check(expert_sum == 16000, "a layer's groups sum to its expert bytes");

    // the repeat visits of a physical layer read the same weights; each visit its own K/V
    const auto& first = m.steps[3];   // visit 2 (layer 2, first pass)
    const auto& second = m.steps[5];  // visit 4 (layer 2, second pass)
    check(first.physical_layer == 2 && second.physical_layer == 2, "visits 2 and 4 are layer 2");
    check(step_reads(m, first, "L2 dense") && step_reads(m, second, "L2 dense"), "both read L2's dense weights");
    check(step_reads(m, first, "K/V visit 2 (L2) K") && !step_reads(m, second, "K/V visit 2 (L2) K") &&
              step_reads(m, second, "K/V visit 4 (L2) K"),
          "each visit reads its own K/V");

    // the bank and loop state: a pass's first visit starts from the prelude's last output; a looped visit reads the
    // visit that ended the pass before
    check(step_reads(m, second, "output of visit 1"), "the second pass starts from the prelude's last output");
    check(step_reads(m, second, "output of visit 3"), "the second pass reads the first pass's last output (loop state)");
    check(!step_reads(m, first, "output of visit 3"), "the first pass reads no loop state");
    check(step_reads(m, m.steps.back(), "output of visit 8"), "the head reads the last visit's output");
    // no copies: no object is named a bank entry or a loop output
    bool copies = false;
    for (const auto& o : m.objects) copies = copies || o.name.find("bank") != std::string::npos || o.name.find("copy") != std::string::npos;
    check(!copies, "the bank, prelude copy and loop output are other visits' rows, not objects");
    // the loop messages live through a looped visit's step
    check(m.steps[3].workspace_carry_bytes == 0 && m.steps[5].workspace_carry_bytes == 4ull * 1000 * 64 * 4,
          "a looped visit carries four loop messages through its step; others none");
    check(m.steps[5].workspace_bytes() ==
              m.steps[5].workspace_carry_bytes + std::max({m.steps[5].workspace_ops[0].bytes, m.steps[5].workspace_ops[1].bytes,
                                                           m.steps[5].workspace_ops[2].bytes}),
          "the workspace is the carry and the largest op");
  }

  {  // sizes follow the plan's variables
    const auto rows_of = [&](int rows) {
      ManifestRequest r = req;
      r.rows = rows;
      return build_manifest(L, r);
    };
    const ResourceManifest a = rows_of(500), b = rows_of(1000);
    check(a.steps[3].workspace_bytes() < b.steps[3].workspace_bytes(), "the workspace grows with the rows");
    const auto* out_a = find_object(a, "output of visit 0");
    const auto* out_b = find_object(b, "output of visit 0");
    check(out_a && out_b && out_b->bytes == 2 * out_a->bytes && out_b->bytes == 1000ull * 64 * 4, "a row result is rows x hidden x 4 B");
    ManifestRequest longer = req;
    longer.context = 5000;
    const ResourceManifest c = build_manifest(L, longer);
    check(find_object(c, "K/V visit 1 (L1) K")->bytes > find_object(b, "K/V visit 1 (L1) K")->bytes,
          "a global layer's K/V grows with the context");
    check(find_object(c, "K/V visit 0 (L0) K")->bytes == find_object(b, "K/V visit 0 (L0) K")->bytes,
          "a window layer's ring does not");
    ManifestRequest fp16 = req;
    fp16.kv_fp8 = false;
    check(find_object(build_manifest(L, fp16), "K/V visit 1 (L1) K")->bytes > find_object(b, "K/V visit 1 (L1) K")->bytes,
          "16-bit K/V is larger than FP8");
    ManifestRequest draft = req;
    draft.kv_draft = true;
    bool has_draft = false;
    for (const auto& o : build_manifest(L, draft).objects) has_draft = has_draft || o.kind == ObjectKind::kv_draft;
    check(has_draft, "the 2-bit draft K/V exists only when asked for");
  }

  {  // layer by layer: the sub-batches of a visit are consecutive steps sharing the layer's weights
    ManifestRequest lbl = req;
    lbl.order = ManifestOrder::layer_by_layer;
    lbl.sub_rows = 400;
    const ResourceManifest m = build_manifest(L, lbl);
    int layer_steps = 0;
    for (const auto& st : m.steps) layer_steps += st.kind == StepKind::layer;
    check(layer_steps == 9 * 3, "1000 rows in sub-batches of 400: 3 steps a visit");
    // the embedding is a step per sub-batch too: steps 0..2, then visit 0's three, then visit 1's
    check(m.steps[3].visit == 0 && m.steps[4].visit == 0 && m.steps[5].visit == 0 && m.steps[6].visit == 1,
          "visit-major: a visit's sub-batches run in turn");
    check(m.steps[3].rows == 400 && m.steps[5].rows == 200, "the last sub-batch holds the rest");
    plan::WalkPlan wp;
    wp.keep.assign(m.objects.size(), plan::Keep::streamed);
    const auto r = plan::walk(m, wp);
    check(r.valid, "the walk accepts the manifest");
    check(r.peak_step >= 0 && r.peak_bytes > 0, "it names a peak step");
    // a layer's weights are pulled once for its sub-batches, not per sub-batch
    uint64_t dense1 = 0;
    for (const auto& step : r.steps)
      for (const auto& p : step.pull_for_next)
        if (m.objects[size_t(p.object)].name == "L1 dense") dense1 += p.bytes;
    check(dense1 == 1000, "L1's dense weights are pulled once for three sub-batches");
    // sub-batch 1 of embedding output carries its real byte offset (400 * 64 * 4 = 102400)
    bool found_sb1_offset = false;
    for (const auto& u : m.steps[1].uses) {
      if (m.objects[size_t(u.object)].name == "embedding output" && u.slice == 1) {
        found_sb1_offset = (u.offset == 400ull * 64 * 4 && u.write_offset == 400ull * 64 * 4);
      }
    }
    check(found_sb1_offset, "sub-batch 1 row_result carries real byte offset");
  }

  {  // one decode round, with the drafter as its own step first
    ManifestRequest dec = req;
    dec.phase = ManifestPhase::decode;
    dec.round_rows = 8;
    dec.speculation = true;
    const ResourceManifest m = build_manifest(L, dec);
    check(m.steps.front().kind == StepKind::drafter_round, "the drafter's round is the first step of a round");
    int taps = 0;
    for (const auto& o : m.objects) taps += o.kind == ObjectKind::feature_tap;
    check(taps == 2, "taps exist while speculating");
    ManifestRequest plain = dec;
    plain.speculation = false;
    const ResourceManifest p = build_manifest(L, plain);
    taps = 0;
    for (const auto& o : p.objects) taps += o.kind == ObjectKind::feature_tap;
    check(taps == 0 && p.steps.front().kind != StepKind::drafter_round, "without speculation: no taps, no drafter step");
    // The drafter's weights: one object per part, the round reading each whole; a prompt's context step its shared
    // part alone (the layers' parts never come to a prompt); none without speculation.
    std::map<int, uint64_t> round_reads;
    for (const auto& u : m.steps.front().uses)
      if (m.objects[size_t(u.object)].kind == ObjectKind::drafter_weights)
        round_reads[m.objects[size_t(u.object)].part] += u.bytes;
    check(round_reads == std::map<int, uint64_t>{{0, 3000}, {1, 2000}, {2, 2000}},
          "the round reads its three drafter parts, each whole");
    int unspec_parts = 0;
    for (const auto& o : p.objects) unspec_parts += o.kind == ObjectKind::drafter_weights;
    check(unspec_parts == 0, "without speculation: no drafter part");
    ManifestRequest pre = req;
    pre.phase = ManifestPhase::prefill;
    pre.speculation = true;
    const ResourceManifest pm = build_manifest(L, pre);
    int ctx_steps = 0;
    bool header_only = true;
    for (const auto& st2 : pm.steps)
      for (const auto& u : st2.uses)
        if (pm.objects[size_t(u.object)].kind == ObjectKind::drafter_weights)
          header_only = header_only && st2.kind == StepKind::drafter_context && pm.objects[size_t(u.object)].part == 0;
    for (const auto& st2 : pm.steps) ctx_steps += st2.kind == StepKind::drafter_context;
    check(ctx_steps > 0 && header_only, "a prompt: only its context steps read a drafter part, the shared one");
    // a round reads in place only the experts its rows route to
    const auto& st = m.steps[2];
    uint64_t in_place = 0, full = 0;
    for (const auto& use : st.uses) {
      if (m.objects[size_t(use.object)].kind != ObjectKind::expert_group) continue;
      in_place += use.read_in_place_bytes;
      full += use.bytes;
    }
    check(in_place > 0 && in_place < full, "8 rows touch some of a layer's experts, not all");
  }

  {  // K/V reads/writes follow the backend layout (KvRef::slot_of): only positions that exist are read,
     // new rows are written at their positions, and a ring visit's ranges wrap as real slot intervals.
    const auto find_step = [](const ResourceManifest& m, const std::string& name) {
      for (size_t i = 0; i < m.steps.size(); ++i)
        if (m.steps[i].name == name) return int(i);
      return -1;
    };
    const auto pieces_named = [&](const ResourceManifest& m, const std::vector<plan::Piece>& pieces,
                                  const std::string& object) {
      std::vector<plan::Piece> out;
      for (const auto& p : pieces)
        if (m.objects[size_t(p.object)].name == object) out.push_back(p);
      return out;
    };
    const auto any_pull_for = [&](const ResourceManifest& m, const plan::WalkResult& r, const std::string& object) {
      for (const auto& p : pieces_named(m, r.pull_before_first, object)) return true;
      for (const auto& st : r.steps)
        if (!pieces_named(m, st.pull_for_next, object).empty()) return true;
      return false;
    };

    {  // fresh 32768-row prompt, one step a visit: visit 0 (window 8) is a 320-slot ring (window plus the
       // 256-row sequence span, in whole 64s), 40 B per K/V plane slot in FP8 (32 B data + 8 B scale); its step
       // writes more rows than the ring holds, so it reads and writes the whole ring and pulls nothing.
      ManifestRequest fresh;
      fresh.rows = 32768;
      fresh.pass_rows = 32768;
      fresh.context = 33280;
      const ResourceManifest m = build_manifest(L, fresh);
      const int v0 = find_step(m, "visit 0 L0");
      check(v0 > 0, "fresh 32768: visit 0 step exists");
      const auto r = plan::walk(m, plan::floor_plan(m));
      check(r.valid, "fresh 32768 walk is valid");
      check(!any_pull_for(m, r, "K/V visit 0 (L0) K"),
            "fresh 32768: no KV pull at all for visit 0 (no earlier rows exist)");
      const auto alloc = pieces_named(m, r.steps[size_t(v0)].allocate, "K/V visit 0 (L0) K");
      // SWA rel_attn layers keep FP8 K/V when req.kv_fp8=true (bind.cpp:132,3727,3743): 32 B payload + 8 B scale.
      check(alloc.size() == 1 && alloc[0].bytes == 320ull * 40 && alloc[0].offset == 0,
            "fresh 32768: visit 0 K object allocated whole-ring at slot 0 (320 slots x 40 B fp8 plane+scales)");
      ManifestRequest fresh_bf16 = fresh;
      fresh_bf16.kv_fp8 = false;
      const ResourceManifest m_bf16 = build_manifest(L, fresh_bf16);
      const auto r_bf16 = plan::walk(m_bf16, plan::floor_plan(m_bf16));
      const auto alloc_bf16 = pieces_named(m_bf16, r_bf16.steps[size_t(find_step(m_bf16, "visit 0 L0"))].allocate,
                                           "K/V visit 0 (L0) K");
      check(alloc_bf16.size() == 1 && alloc_bf16[0].bytes == 320ull * 64 && alloc_bf16[0].offset == 0,
            "fresh 32768 bf16: visit 0 K object allocated whole-ring at slot 0 (320 slots x 64 B bf16 plane)");
    }
    {  // second pass with existing context, window layer past its window: the ring is pulled whole (all
       // of it was written back) and nothing is allocated. Rows 1000 in two 500-row chunks; visit 0's
       // ring holds 320 slots at 40 B per K/V plane slot in FP8.
      ManifestRequest second;
      second.rows = 1000;
      second.pass_rows = 500;
      second.context = 1200;
      const ResourceManifest m = build_manifest(L, second);
      const int v0c1 = find_step(m, "visit 0 L0 chunk 1");
      const int embc1 = v0c1 - 1;
      check(v0c1 > 0 && m.steps[size_t(embc1)].name.find("embedding") != std::string::npos,
            "second pass: chunk 1 visit 0 follows its embedding");
      const auto r = plan::walk(m, plan::floor_plan(m));
      check(r.valid, "second pass walk is valid");
      // chunk 1 reads positions [493, 1000), more than the ring's 320 slots: the whole FP8 ring, written back whole.
      const auto pull = pieces_named(m, r.steps[size_t(embc1)].pull_for_next, "K/V visit 0 (L0) K");
      check(pull.size() == 1 && pull[0].bytes == 320ull * 40 && pull[0].offset == 0,
            "second pass: the written-back ring is pulled whole (320 slots x 40 B fp8 plane+scales)");
      const auto alloc = pieces_named(m, r.steps[size_t(v0c1)].allocate, "K/V visit 0 (L0) K");
      check(alloc.empty(), "second pass: no ring range is allocated (the pull covers it)");
      // global layer (visit 1): chunk 1 pulls only chunk 0's two sparse planes (data [0, 500*32) + scales
      // [scale_base, scale_base + 500*8)) and allocates the new data [500*32, 1000*32) plus the
      // new scales tail [scale_base + 500*8, scale_base + 1000*8) without pulling the empty gap.
      const int v1c1 = find_step(m, "visit 1 L1 chunk 1");
      const auto g_pull = pieces_named(m, r.steps[size_t(v1c1 - 1)].pull_for_next, "K/V visit 1 (L1) K");
      const auto g_alloc = pieces_named(m, r.steps[size_t(v1c1)].allocate, "K/V visit 1 (L1) K");
      check(g_pull.size() == 2 && g_pull[0].offset == 0 && g_pull[0].bytes == 500ull * 32 &&
                g_pull[1].offset == 1232ull * 32 && g_pull[1].bytes == 500ull * 8,
            "second pass global: pulls only chunk 0 data + scales planes (no empty gap)");
      check(g_alloc.size() == 2 && g_alloc[0].offset == 500ull * 32 && g_alloc[0].bytes == 500ull * 32 &&
                g_alloc[1].offset == 1232ull * 32 + 500ull * 8 && g_alloc[1].bytes == 500ull * 8,
            "second pass global: allocates exactly 500 new data and scale rows, leaving the gap untouched");
    }
    {  // a window layer whose position passes its window (fresh, 100 rows, window 8): reads only [0,100)
       // under kv_fp8=true (union of data [0, 3200) and scales [320*32, 320*32 + 800)) and kv_fp8=false (bf16 [0, 6400)).
      ManifestRequest small;
      small.rows = 100;
      small.pass_rows = 100;
      small.context = 1000;
      const ResourceManifest m_fp8 = build_manifest(L, small);
      const int v0_fp8 = find_step(m_fp8, "visit 0 L0");
      const auto r_fp8 = plan::walk(m_fp8, plan::floor_plan(m_fp8));
      check(r_fp8.valid && !any_pull_for(m_fp8, r_fp8, "K/V visit 0 (L0) K"),
            "window passed, fresh (fp8): no KV pulled for visit 0");
      const auto alloc_fp8 = pieces_named(m_fp8, r_fp8.steps[size_t(v0_fp8)].allocate, "K/V visit 0 (L0) K");
      check(alloc_fp8.size() == 2 && alloc_fp8[0].bytes == 100ull * 32 && alloc_fp8[0].offset == 0 &&
                alloc_fp8[1].bytes == 100ull * 8 && alloc_fp8[1].offset == 320ull * 32,
            "window passed, fresh (fp8): visit 0 acquires 100 rows at each plane's first slot");

      small.kv_fp8 = false;
      const ResourceManifest m_bf16 = build_manifest(L, small);
      const int v0_bf16 = find_step(m_bf16, "visit 0 L0");
      const auto r_bf16 = plan::walk(m_bf16, plan::floor_plan(m_bf16));
      check(r_bf16.valid && !any_pull_for(m_bf16, r_bf16, "K/V visit 0 (L0) K"),
            "window passed, fresh (bf16): no KV pulled for visit 0");
      const auto alloc_bf16 = pieces_named(m_bf16, r_bf16.steps[size_t(v0_bf16)].allocate, "K/V visit 0 (L0) K");
      check(alloc_bf16.size() == 1 && alloc_bf16[0].bytes == 100ull * 64 && alloc_bf16[0].offset == 0,
            "window passed, fresh (bf16): visit 0 K object allocates its 100 bf16 rows at slot 0");
    }
    {  // Continuation prefill pass (pos_begin > 0, e.g. chunk 1 of prefill_chunk=8 or turn 2 after decode):
       // walk() must pull prior ShortConv state (never zero-allocate) and pull prior KV [0, prev_end) + allocate tail.
      ManifestRequest cont;
      cont.rows = 8;
      cont.pass_rows = 8;
      cont.pos_begin = 8;
      cont.context = 1000;
      const ResourceManifest m = build_manifest(L, cont);
      const int v0 = find_step(m, "visit 0 L0");
      const int v1 = find_step(m, "visit 1 L1");
      const auto r = plan::walk(m, plan::floor_plan(m));
      check(r.valid, "continuation pass walk is valid");
      const auto sc0_pull = pieces_named(m, r.steps[size_t(v0 - 1)].pull_for_next, "ShortConv visit 0 (L0)");
      const auto sc0_alloc = pieces_named(m, r.steps[size_t(v0)].allocate, "ShortConv visit 0 (L0)");
      check(sc0_pull.size() == 1 && sc0_alloc.empty(),
            "continuation pass: ShortConv is pulled from prior host state, not zero-allocated");
      const auto g_pull = pieces_named(m, r.steps[size_t(v1 - 1)].pull_for_next, "K/V visit 1 (L1) K");
      const auto g_alloc = pieces_named(m, r.steps[size_t(v1)].allocate, "K/V visit 1 (L1) K");
      const uint64_t g_slots = 1000ull + 32ull;
      check(g_pull.size() == 2 && g_pull[0].offset == 0 && g_pull[0].bytes == 8ull * 32ull &&
                g_pull[1].offset == g_slots * 32ull && g_pull[1].bytes == 8ull * 8ull,
            "continuation pass global FP8 KV pulls only prior data [0, 8*prow) + scales [scale_base, scale_base + 8*srow)");
      check(g_alloc.size() == 2 && g_alloc[0].offset == 8ull * 32ull &&
                g_alloc[0].bytes == 8ull * 32ull &&
                g_alloc[1].offset == g_slots * 32ull + 8ull * 8ull && g_alloc[1].bytes == 8ull * 8ull,
            "continuation pass global FP8 KV allocates only the 8 new rows of data and scales");
    }
    {  // Wrapped SWA ring (pos_begin near ring boundary so valid_spans splits into two segments):
       // K/V plane objects must share slice 0 so walk() and plan_stream_arena() keep one linear
       // arena base (arena_offset - piece_offset) for KvBuf::k/v + ks/vs pointer rebinding.
      for (bool kv_fp8 : {true, false}) {
        ManifestRequest wrap;
        wrap.rows = 8;
        wrap.pass_rows = 8;
        wrap.pos_begin = 316;  // ring_slots = 320 -> [309, 320) + [0, 4) wraps across 0
        wrap.context = 1000;
        wrap.kv_fp8 = kv_fp8;
        const ResourceManifest m = build_manifest(L, wrap);
        const auto* kv0 = find_object(m, "K/V visit 0 (L0) K");
        check(kv0 != nullptr && kv0->slices == 1,
              std::string("wrapped SWA ring (") + (kv_fp8 ? "fp8" : "bf16") + ") K object uses a single slice");
        const auto pl = plan::floor_plan(m);
        const auto w = plan::walk(m, pl);
        const auto ar = plan::plan_stream_arena(m, pl, w);
        check(w.valid && ar.valid,
              std::string("wrapped SWA ring (") + (kv_fp8 ? "fp8" : "bf16") + ") walk and arena plan valid");
        bool one_base = true;
        for (int s = 0; s < int(m.steps.size()); ++s) {
          bool have = false;
          int64_t base = 0;
          for (const auto& lt : ar.lifetimes) {
            if (lt.object != kv0->id || lt.first_live_step > s || s > lt.release_step) continue;
            const int64_t b = int64_t(lt.arena_offset) - int64_t(lt.piece_offset);
            if (!have) {
              base = b;
              have = true;
            } else if (b != base) {
              one_base = false;
            }
          }
        }
        check(one_base,
              std::string("wrapped SWA ring (") + (kv_fp8 ? "fp8" : "bf16") +
                  ") K object has one linear arena base per step");
      }
    }
  }

  {  // B2: expert_group objects carry exact [expert_first, expert_count) at both G=8 and G=1 (per-expert objects).
    for (int g : {8, 1}) {
      ManifestRequest req;
      req.rows = 1;
      req.phase = ManifestPhase::decode;
      req.context = 64;
      req.expert_group = g;
      const ResourceManifest m = build_manifest(L, req);
      const size_t n_phys = L.dense_bytes.size();
      std::vector<std::vector<std::pair<uint32_t, uint32_t>>> ranges(n_phys);
      for (const auto& o : m.objects) {
        if (o.kind != ObjectKind::expert_group) continue;
        check(o.owner.kind == OwnerKind::layer && o.owner.index >= 0 && size_t(o.owner.index) < n_phys,
              "expert_group owner valid at G=" + std::to_string(g));
        ranges[size_t(o.owner.index)].emplace_back(o.expert_first, o.expert_count);
      }
      const int E = L.visits[0].n_experts;
      bool ok = true;
      for (size_t p = 0; p < n_phys; ++p) {
        const auto& r = ranges[p];
        const int expect_groups = (E + g - 1) / g;
        if (int(r.size()) != expect_groups) ok = false;
        uint32_t cur = 0;
        for (const auto& [first, count] : r) {
          if (first != cur || count == 0 || int(count) > g) ok = false;
          cur += count;
        }
        if (int(cur) != E) ok = false;
      }
      check(ok, "expert_group [expert_first, expert_count) contiguous and exact at G=" + std::to_string(g));
    }
  }

  {  // An explicit FLYX_PAGED_KV_OFF session through the real Inkling-2 builder (build_manifest -> the shared
     // generator): visit K/V, the 2-bit draft and ShortConv recurrent state are published for an owner/unknown
     // geometry and not at all for an OFF one, whose quote already priced them in the session's own memory.
    const auto geo = [](std::vector<interfaces::KvHome> homes, interfaces::PagedKvMode mode) {
      auto g = std::make_shared<interfaces::SessionKvGeometry>();
      g->kv_cap = 8192;
      g->rows_cap = INT32_MAX;
      g->wide_rows = 16;
      g->cache_home = std::move(homes);
      g->paged_kv_mode = mode;
      return g;
    };
    using GeoPtr = std::shared_ptr<const interfaces::SessionKvGeometry>;
    // One home per visit-K/V the tree declares (9 visits, loop repeats included).
    const GeoPtr owner_geo = geo(std::vector<interfaces::KvHome>(9, interfaces::KvHome::paged), interfaces::PagedKvMode::unknown);
    const GeoPtr off_geo = geo(std::vector<interfaces::KvHome>(9, interfaces::KvHome::arena), interfaces::PagedKvMode::off);
    const GeoPtr unknown_geo = geo(std::vector<interfaces::KvHome>(9, interfaces::KvHome::arena), interfaces::PagedKvMode::unknown);
    ManifestRequest base;
    base.rows = 64, base.context = 128, base.kv_draft = true, base.speculation = true;
    const auto build = [&](ManifestRequest r, const GeoPtr& g) {
      r.kv_geometry = g;
      return build_manifest(L, r);
    };
    const auto is_visit_state = [](const interfaces::ResourceObject& o) {
      return o.owner.kind == OwnerKind::visit &&
             (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft ||
              o.kind == ObjectKind::recurrent_state);
    };
    const auto count_state = [&](const ResourceManifest& m, ObjectKind kind) {
      int n = 0;
      for (const auto& o : m.objects) n += is_visit_state(o) && o.kind == kind;
      return n;
    };
    const auto uses_in_range = [](const ResourceManifest& m) {
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (u.object < 0 || size_t(u.object) >= m.objects.size()) return false;
      return true;
    };
    const auto state_uses = [&](const ResourceManifest& m) {
      int n = 0;
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (is_visit_state(m.objects[size_t(u.object)])) ++n;
      return n;
    };
    const auto keys_of = [](const ResourceManifest& m) {
      std::set<uint64_t> keys;
      for (const auto& o : m.objects) keys.insert(o.key);
      return keys;
    };
    const auto model_kv = [](const ResourceManifest& m) {
      int n = 0;
      for (const auto& o : m.objects) n += o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::model;
      return n;
    };
    const auto weights_bytes = [](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
            o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights ||
            o.kind == ObjectKind::drafter_weights)
          b += o.bytes;
      return b;
    };

    const ResourceManifest owner_m = build(base, owner_geo);
    const ResourceManifest off_m = build(base, off_geo);
    const ResourceManifest owner_again = build(base, owner_geo);
    check(owner_m.refusal.empty() && count_state(owner_m, ObjectKind::kv_exact) == 18 &&
              count_state(owner_m, ObjectKind::kv_draft) == 5 && count_state(owner_m, ObjectKind::recurrent_state) == 9,
          "OFF Inkling, owner: 18 K/V planes, 5 drafts and 9 ShortConv windows published");
    check(off_m.refusal.empty() && count_state(off_m, ObjectKind::kv_exact) == 0 &&
              count_state(off_m, ObjectKind::kv_draft) == 0 && count_state(off_m, ObjectKind::recurrent_state) == 0 &&
              uses_in_range(owner_m) && state_uses(owner_m) > 0 && uses_in_range(off_m) && state_uses(off_m) == 0 &&
              model_kv(off_m) == model_kv(owner_m) &&
              model_kv(owner_m) == 2 && weights_bytes(off_m) == weights_bytes(owner_m) &&
              off_m.steps.size() == owner_m.steps.size(),
          "OFF Inkling: no visit K/V, draft or ShortConv object or use; drafter K/V, weights and steps stand");
    std::set<uint64_t> want_keys = keys_of(owner_m);
    uint64_t state_bytes = 0, total_owner = 0, total_off = 0;
    for (const auto& o : owner_m.objects) {
      total_owner += o.bytes;
      if (is_visit_state(o)) {
        want_keys.erase(o.key);
        state_bytes += o.bytes;
      }
    }
    for (const auto& o : off_m.objects) total_off += o.bytes;
    check(keys_of(off_m) == want_keys && keys_of(owner_again) == keys_of(owner_m) &&
              total_owner - total_off == state_bytes,
          "OFF Inkling: retained keys are the owner's minus the visit state's, charged exactly once less");
    const ResourceManifest unknown_m = build(base, unknown_geo);
    check(unknown_m.refusal.empty() && count_state(unknown_m, ObjectKind::kv_exact) == 18 &&
              count_state(unknown_m, ObjectKind::recurrent_state) == 9,
          "OFF Inkling: all-arena homes under an unknown mode publish as before (never inferred)");

    std::vector<interfaces::KvHome> mixed_homes(9, interfaces::KvHome::arena);
    mixed_homes[8] = interfaces::KvHome::paged;
    const ResourceManifest mixed_off = build(base, geo(mixed_homes, interfaces::PagedKvMode::off));
    check(mixed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && mixed_off.objects.empty(),
          "OFF Inkling: an OFF geometry with a paged home is refused (" + mixed_off.refusal + ")");

    ManifestRequest indexed = base;
    indexed.phase = ManifestPhase::decode, indexed.round_rows = 8;
    indexed.kv_indexed = true;
    const ResourceManifest indexed_owner = build(indexed, owner_geo);
    int draft_uses = 0;
    for (const auto& st : indexed_owner.steps)
      for (const auto& u : st.uses)
        if (indexed_owner.objects[size_t(u.object)].kind == ObjectKind::kv_draft) ++draft_uses;
    check(indexed_owner.refusal.empty() && draft_uses > 0,
          "OFF Inkling, owner indexed: the draft plane is published and read as before");
    const ResourceManifest indexed_off = build(indexed, off_geo);
    check(indexed_off.refusal.find("indexed") != std::string::npos &&
              indexed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && indexed_off.objects.empty(),
          "OFF Inkling: indexed under OFF refuses instead of pretending a draft plane ran (" +
              indexed_off.refusal + ")");
    ManifestRequest round_req = base;
    round_req.phase = ManifestPhase::decode, round_req.round_rows = 8;
    const ResourceManifest round_off = build(round_req, off_geo);
    int graphs = 0;
    for (const auto& o : round_off.objects) graphs += o.kind == ObjectKind::graph;
    check(round_off.refusal.empty() && !round_off.objects.empty() && graphs == 0 &&
              count_state(round_off, ObjectKind::kv_exact) == 0,
          "OFF Inkling decode: neither the round graph (the session's graph room pays it) nor the visit K/V is an "
          "object");
  }

  return flyx::test::finish("inkling2_manifest_test");
}
