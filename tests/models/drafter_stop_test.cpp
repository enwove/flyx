// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How each drafter kind's adaptive rounds stop (models/model.h: drafter_stop, Model::stop_mode and
// Model::adaptive_checkpoints): the stop mode the round program carries (flyx_program::stop_mode) and its verify
// checkpoints, on targets whose verify cost climbs with width (a sparse MoE) and on dense ones; and which targets
// draft a drafter's trees by default (models::target_drafts_trees_by_default), by their blocks.  No model file.
#include <initializer_list>
#include <string>
#include <vector>

#include "models/model.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using models::Drafter;
using models::drafter_stop;
using models::DrafterStop;

namespace {

std::string show(const std::vector<int>& v) {
  std::string s = "{";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "}";
}

// A target of these block kinds (an MoE with or without a ShortConv state), its drafters' blocks after it.
std::vector<flyx_block> target_of(std::initializer_list<int> kinds, bool moe_sconv = false) {
  std::vector<flyx_block> blocks;
  for (int k : kinds) {
    flyx_block b{};
    b.kind = k;
    if (k == FLYX_BLOCK_MOE) b.moe.sconv = moe_sconv ? 0 : -1;
    if (k == FLYX_BLOCK_REL_ATTN) b.rel_attn.sconv = 0;
    blocks.push_back(b);
  }
  return blocks;
}

// Trees by default follow the target's blocks and its drafters, never the architecture by name: an attention-only
// target (Qwen3, Llama, Muse Glimmer, a dense or sparse MoE one) drafts DFlash2's, DSpark's and EAGLE-4's trees; beside
// a gated delta net (Qwen3.5, Qwen4) EAGLE-4's alone; a target whose layers read a round's rows in order (relative-
// position attention, a ShortConv: Inkling-2) none, whatever its drafter; MTP, DFlash and DSpine draft chains.  The
// drafters' own blocks (FLYX_BLOCK_DFLASH2 ...) are not the target's.
void trees_by_default() {
  using models::target_drafts_trees_by_default;
  const auto attn = target_of({FLYX_BLOCK_EMBED, FLYX_BLOCK_ATTN, FLYX_BLOCK_MLP, FLYX_BLOCK_HEAD, FLYX_BLOCK_DFLASH2,
                               FLYX_BLOCK_DFLASH2_LAYER});
  const auto moe = target_of({FLYX_BLOCK_EMBED, FLYX_BLOCK_ATTN, FLYX_BLOCK_MOE, FLYX_BLOCK_HEAD});
  const auto gdn = target_of({FLYX_BLOCK_EMBED, FLYX_BLOCK_GDN, FLYX_BLOCK_ATTN, FLYX_BLOCK_MLP, FLYX_BLOCK_HEAD});
  const auto rel = target_of({FLYX_BLOCK_EMBED, FLYX_BLOCK_REL_ATTN, FLYX_BLOCK_MOE, FLYX_BLOCK_HEAD});
  const auto conv = target_of({FLYX_BLOCK_EMBED, FLYX_BLOCK_ATTN, FLYX_BLOCK_MOE, FLYX_BLOCK_HEAD}, true);
  for (Drafter d : {Drafter::kDFlash2, Drafter::kDSpark, Drafter::kEagle4}) {
    const std::string who = models::drafter_title(d);
    check(target_drafts_trees_by_default(attn, {d}) && target_drafts_trees_by_default(moe, {d}),
          who + ": trees by default on attention-only targets (dense and MoE)");
    check(target_drafts_trees_by_default(gdn, {d}) == (d == Drafter::kEagle4),
          who + (d == Drafter::kEagle4 ? ": trees by default beside a gated delta net too"
                                       : ": chains by default beside a gated delta net"));
    check(!target_drafts_trees_by_default(rel, {d}) && !target_drafts_trees_by_default(conv, {d}),
          who + ": no trees by default where the target reads a round's rows in order (relative attention, ShortConv)");
  }
  for (Drafter d : {Drafter::kMtp, Drafter::kDFlash, Drafter::kDSpine})
    check(!target_drafts_trees_by_default(attn, {d}), std::string(models::drafter_title(d)) + ": chains by default");
  check(target_drafts_trees_by_default(attn, {Drafter::kMtp, Drafter::kDFlash2}) &&
            !target_drafts_trees_by_default(attn, {}),
        "any drafter of the model's that drafts trees by default decides; none without a drafter");
}

void expect(Drafter d, const std::vector<int>& widths, int max_drafts, bool scales, flyx_stop_mode mode,
            const std::vector<int>& cps, const std::string& what) {
  const DrafterStop got = drafter_stop(d, widths, max_drafts, scales);
  check(got.mode == mode && got.checkpoints == cps,
        what + ": mode " + std::to_string(int(got.mode)) + ", checkpoints " + show(got.checkpoints));
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // DFlash2 (and DFlash, DSpine): a block drafted at once.  On a sparse MoE its stop may verify none of it (0 first);
  // its widths there 1, 2, 3, 5, 7, 15 (Model::draft_widths), a block of 16 trained: 15 drafts.
  const std::vector<int> moe_block = {1, 2, 3, 5, 7, 15};
  expect(Drafter::kDFlash2, moe_block, 15, true, FLYX_STOP_BLOCK, {0, 1, 2, 3, 5, 7, 15},
         "DFlash2 on a sparse MoE: block stop from 0");
  expect(Drafter::kDFlash, moe_block, 15, true, FLYX_STOP_BLOCK, {0, 1, 2, 3, 5, 7, 15}, "DFlash: as DFlash2");
  expect(Drafter::kDSpine, moe_block, 15, true, FLYX_STOP_BLOCK, {0, 1, 2, 3, 5, 7, 15}, "DSpine: as DFlash2");
  // A block stretched past its trained drafts keeps its adaptive rounds within them.
  expect(Drafter::kDFlash2, {1, 2, 3, 5, 7, 15}, 7, true, FLYX_STOP_BLOCK, {0, 1, 2, 3, 5, 7},
         "DFlash2 of 7 trained drafts stretched to 15: checkpoints up to 7");
  expect(Drafter::kDFlash2, {1}, 1, true, FLYX_STOP_BLOCK, {0, 1}, "DFlash2 of one draft: 0 or 1");
  // Dense targets: verify cost nearly flat across widths, no adaptive plan (QUASAR NVFP4 27B + DFlash2).
  expect(Drafter::kDFlash2, {3, 7, 15}, 15, false, FLYX_STOP_NONE, {}, "DFlash2 on a dense target: fixed widths");
  // MTP and EAGLE-4: a step a draft, on any target; tensor-core aligned checkpoints and the widest.
  expect(Drafter::kMtp, {1, 3, 5, 7}, 7, false, FLYX_STOP_STEP, {1, 3, 5, 7}, "MTP on a dense target");
  expect(Drafter::kMtp, {1, 3, 5, 7}, 7, true, FLYX_STOP_STEP, {1, 3, 5, 7}, "MTP on a sparse MoE");
  expect(Drafter::kMtp, {1, 3}, 3, true, FLYX_STOP_STEP, {1, 3}, "MTP of 3 drafts");
  expect(Drafter::kMtp, {1}, 1, true, FLYX_STOP_NONE, {}, "MTP of one draft: nothing to stop");
  expect(Drafter::kEagle4, {1, 3, 5, 7}, 7, false, FLYX_STOP_STEP, {1, 3, 5, 7}, "EAGLE-4");
  // DSpark: a block refined a draft at a time, a stop may verify an earlier checkpoint; on a sparse MoE only, and of
  // its block's widths the step checkpoints (no 2).
  expect(Drafter::kDSpark, {1, 2, 3, 5, 7}, 7, true, FLYX_STOP_STEP_EARLIER, {1, 3, 5, 7}, "DSpark on a sparse MoE");
  expect(Drafter::kDSpark, {3, 7}, 7, false, FLYX_STOP_NONE, {}, "DSpark on a dense target: fixed widths");
  expect(Drafter::kNone, {1, 3}, 3, true, FLYX_STOP_NONE, {}, "no drafter");
  // Every adaptive plan's checkpoints fit the policy's buckets, and only a block may start at 0.
  for (Drafter d : {Drafter::kMtp, Drafter::kDFlash2, Drafter::kDFlash, Drafter::kDSpark, Drafter::kDSpine,
                    Drafter::kEagle4}) {
    const DrafterStop s = drafter_stop(d, moe_block, 15, true);
    check(s.checkpoints.size() >= 2 && s.checkpoints.size() <= size_t(FLYX_MAX_STOP_BUCKETS) &&
              (s.checkpoints.front() == 0) == (s.mode == FLYX_STOP_BLOCK) && s.checkpoints.back() == 15,
          std::string(models::drafter_title(d)) + ": checkpoints within FLYX_MAX_STOP_BUCKETS, 0 first for a block only");
  }
  trees_by_default();
  return flyx::test::finish("drafter_stop_test");
}
