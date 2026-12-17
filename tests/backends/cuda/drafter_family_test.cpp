// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA backend's drafters by paradigm (backends/cuda/drafter_family.h), no device: the traits table, a model's
// table of drafter blocks, which drafter a block heads, the feature taps' offsets, and the layer scratch a block
// drafter's pass takes (a sequence's and a batch's, BatchDFlash, from the one allocator).
#include "backends/cuda/drafter_family.h"
#include "tests/common/check.h"

#include <vector>

namespace {

using namespace flyx::cuda;
using flyx::test::check;

void traits() {
  for (int i = 0; i < kDrafterCount; ++i) {
    check(int(kAllDrafters[i]) == i, "kAllDrafters in the enum's order");
    check(int(drafter_traits(kAllDrafters[i]).kind) == i, "the traits table in the enum's order");
  }
  for (DrafterKind k : {DrafterKind::kMtp, DrafterKind::kKvSharedMtp, DrafterKind::kEagle4})
    check(drafter_traits(k).paradigm == DrafterParadigm::kStep, "MTP, KV-shared MTP and EAGLE-4 draft a step a draft");
  for (DrafterKind k : {DrafterKind::kDFlash, DrafterKind::kDSpark, DrafterKind::kDSpine})
    check(drafter_traits(k).paradigm == DrafterParadigm::kBlock, "DFlash2, DSpark and DSpine draft a block a pass");
  int trees = 0, shared = 0;
  for (const DrafterTraits& t : kDrafterTraits) {
    trees += t.has_tree;
    shared += t.shares_target_kv;
  }
  check(trees == 2 && drafter_traits(DrafterKind::kDFlash).has_tree && drafter_traits(DrafterKind::kEagle4).has_tree,
        "DFlash2 and EAGLE-4 draft trees, no other");
  check(shared == 1 && drafter_traits(DrafterKind::kKvSharedMtp).shares_target_kv,
        "the KV-shared MTP alone reads the target's K/V");
}

void model_drafters() {
  ModelDrafters d;
  check(!d.any() && d.active_count() == 0 && d.dflash_block() == -1, "none by default");
  check(!d.has_paradigm(DrafterParadigm::kStep) && !d.has_paradigm(DrafterParadigm::kBlock), "  no paradigm");
  d.set(DrafterKind::kMtp, 7);
  check(d.has(DrafterKind::kMtp) && d.block_of(DrafterKind::kMtp) == 7, "an MTP layer at block 7");
  check(d.has_paradigm(DrafterParadigm::kStep) && !d.has_paradigm(DrafterParadigm::kBlock), "  a step drafter only");
  d.set(DrafterKind::kDSpark, 12);
  check(d.active_count() == 2 && d.has_paradigm(DrafterParadigm::kBlock), "and DSpark's block beside it");
  std::vector<int> seen;
  d.for_each_active([&](const DrafterTraits& t, int block) {
    seen.push_back(int(t.kind));
    seen.push_back(block);
  });
  check(seen == std::vector<int>{int(DrafterKind::kMtp), 7, int(DrafterKind::kDSpark), 12},
        "for_each_active: every drafter held, in the kinds' order");
  check(d.dflash_block() == -1, "no DFlashBlock");
  d.set(DrafterKind::kDSpine, 30);
  check(d.dflash_block() == 30, "DSpine's block is the DFlashBlock");
  d.set(DrafterKind::kDFlash, 20);
  check(d.dflash_block() == 30, "  of DFlash2's and DSpine's, the later one bound (block order)");
}

void blocks() {
  check(drafter_of(Block{AttnBlock{}}) == nullptr && drafter_of(Block{DFlashLayer{}}) == nullptr,
        "target blocks and drafter layers head no drafter");
  check(drafter_of(Block{MtpBlock{}})->kind == DrafterKind::kMtp, "MtpBlock: MTP");
  check(drafter_of(Block{KvSharedMtpBlock{}})->kind == DrafterKind::kKvSharedMtp, "KvSharedMtpBlock: KV-shared MTP");
  check(drafter_of(Block{Eagle4Block{}})->kind == DrafterKind::kEagle4, "Eagle4Block: EAGLE-4");
  check(drafter_of(Block{DSparkBlock{}})->kind == DrafterKind::kDSpark, "DSparkBlock: DSpark");
  DFlashBlock f;
  check(drafter_of(Block{f})->kind == DrafterKind::kDFlash, "DFlashBlock: DFlash2");
  f.dspine.code = 8;
  check(drafter_of(Block{f})->kind == DrafterKind::kDSpine, "  with the code bridge: DSpine");
  check(drafter_paradigm(Block{f}) == DrafterParadigm::kBlock, "drafter_paradigm by the traits");
  check(drafter_paradigm(Block{MtpBlock{}}) == DrafterParadigm::kStep, "  MTP's: a step");
  check(drafter_paradigm(Block{HeadBlock{}}) == DrafterParadigm::kNone, "  none for any other block");
}

void feature_taps() {
  std::vector<Block> b;
  DFlashBlock f;
  f.n_taps = 3;
  f.target_hidden = 10;
  DSparkBlock ds;
  ds.n_taps = 2;
  Eagle4Block e;
  e.n_taps = 4;
  e.target_hidden = 5;
  b.emplace_back(AttnBlock{});
  b.emplace_back(f);
  b.emplace_back(ds);
  b.emplace_back(MlpBlock{});
  b.emplace_back(e);
  assign_feature_taps(b, 7);
  check(std::get<DFlashBlock>(b[1]).feats_offset == 0, "the first tap reader at 0");
  check(std::get<DSparkBlock>(b[2]).feats_offset == 30, "  DSpark's after DFlash2's 3 x 10");
  check(std::get<Eagle4Block>(b[4]).feats_offset == 44, "  EAGLE-4's after DSpark's 2 x the model's 7");
}

void layer_scratch() {
  DFlashBlock b;
  b.hidden = 64;
  b.nh = 4;
  b.nkv = 2;
  b.hd = 16;
  b.inter = 96;
  b.conv_taps = 3;
  b.conv_group = 8;
  std::vector<size_t> sizes;
  std::vector<float> backing(1);
  DFlashLayerScratch s;
  s.alloc(b, 16, [&](size_t n) {
    sizes.push_back(n);
    return backing.data() + sizes.size();
  });
  check(s.ld_dproj == 192 && s.ld_dact == 96, "projection rows: max(q|k|v, gate|up); activations max(q, inter)");
  check(sizes == std::vector<size_t>{16 * 64, 16 * 64, 16 * 64, 16 * 64, 16 * 192, 16 * 96, 16 * 2 * 24, 16 * 64},
        "x, h, conv input, o / down, projections, activations, conv deltas, queries: in that order");
  check(s.dx == backing.data() + 1 && s.dq == backing.data() + 8, "  each from the allocator in turn");
}

}  // namespace

int main() {
  traits();
  model_drafters();
  blocks();
  feature_taps();
  layer_scratch();
  return flyx::test::finish("drafter_family_test");
}
