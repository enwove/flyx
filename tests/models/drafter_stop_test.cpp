// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How each drafter kind's adaptive rounds stop (models/model.h: drafter_stop, Model::stop_mode and
// Model::adaptive_checkpoints) on the widths it offers (models::drafter_widths, Model::draft_widths): the stop mode the
// round program carries (flyx_program::stop_mode) and its verify checkpoints, on targets whose verify cost climbs with
// width (a sparse MoE) and on dense ones; and which targets draft a drafter's trees by default
// (models::target_drafts_trees_by_default), by their blocks.  No model file.
#include <initializer_list>
#include <string>
#include <utility>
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

// The widths a drafter of this reach offers (models::drafter_widths, Model::draft_widths), then its adaptive rounds'
// stop mode and checkpoints on them, as Model::stop finds them.
void expect_widths(Drafter d, models::DrafterReach reach, bool scales, const std::vector<int>& widths,
                   flyx_stop_mode mode, const std::vector<int>& cps, const std::string& what) {
  const std::vector<int> got = models::drafter_widths(d, reach, scales);
  check(got == widths, what + ": widths " + show(got));
  expect(d, got, reach.max_drafts, scales, mode, cps, what);
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // DFlash2 (and DFlash, DSpine): a block drafted at once.  On a sparse MoE its stop may verify none of it (0 first),
  // and its widths up to its trained drafts are its checkpoints: 1, 2, 3, 5 and 7, then 4 and 6 while
  // FLYX_MAX_STOP_BUCKETS holds them beside 0 and the widest.  A block of 16 trained (15 drafts) offers 1 to 5, 7 and
  // 15 (6 would overflow the buckets), a block of 8 every width.
  for (Drafter d : {Drafter::kDFlash2, Drafter::kDFlash, Drafter::kDSpine})
    expect_widths(d, {15, false}, true, {1, 2, 3, 4, 5, 7, 15}, FLYX_STOP_BLOCK, {0, 1, 2, 3, 4, 5, 7, 15},
                  std::string(models::drafter_title(d)) + " of a block of 16 on a sparse MoE: block stop from 0");
  expect_widths(Drafter::kDSpine, {7, false}, true, {1, 2, 3, 4, 5, 6, 7}, FLYX_STOP_BLOCK, {0, 1, 2, 3, 4, 5, 6, 7},
                "DSpine of a block of 8 on a sparse MoE: every width");
  expect_widths(Drafter::kDFlash2, {3, false}, true, {1, 2, 3}, FLYX_STOP_BLOCK, {0, 1, 2, 3},
                "DFlash2 of 3 drafts on a sparse MoE");
  expect_widths(Drafter::kDFlash2, {1, false}, true, {1}, FLYX_STOP_BLOCK, {0, 1}, "DFlash2 of one draft: 0 or 1");
  // A block stretched past its trained drafts keeps its adaptive rounds within them.
  expect_widths(Drafter::kDFlash2, {7, true}, true, {1, 2, 3, 4, 5, 6, 7, 15}, FLYX_STOP_BLOCK,
                {0, 1, 2, 3, 4, 5, 6, 7}, "DFlash2 of 7 trained drafts stretched to 15: checkpoints up to 7");
  // Dense targets: verify cost nearly flat across widths, no adaptive plan (QUASAR NVFP4 27B + DFlash2).
  expect_widths(Drafter::kDFlash2, {15, false}, false, {3, 7, 15}, FLYX_STOP_NONE, {},
                "DFlash2 on a dense target: fixed widths");
  // MTP and EAGLE-4: a step a draft, on any target; tensor-core aligned checkpoints and the widest.
  expect_widths(Drafter::kMtp, {7, false}, false, {1, 3, 5, 7}, FLYX_STOP_STEP, {1, 3, 5, 7}, "MTP on a dense target");
  expect_widths(Drafter::kMtp, {7, false}, true, {1, 3, 5, 7}, FLYX_STOP_STEP, {1, 3, 5, 7}, "MTP on a sparse MoE");
  expect_widths(Drafter::kMtp, {3, false}, true, {1, 3}, FLYX_STOP_STEP, {1, 3}, "MTP of 3 drafts");
  expect_widths(Drafter::kMtp, {1, false}, true, {1}, FLYX_STOP_NONE, {}, "MTP of one draft: nothing to stop");
  expect_widths(Drafter::kEagle4, {7, false}, false, {1, 3, 5, 7}, FLYX_STOP_STEP, {1, 3, 5, 7}, "EAGLE-4");
  // DSpark: a block refined a draft at a time, a stop may verify an earlier checkpoint; on a sparse MoE only, and of
  // its block's widths the step checkpoints (no 2).
  expect_widths(Drafter::kDSpark, {7, false}, true, {1, 2, 3, 5, 7}, FLYX_STOP_STEP_EARLIER, {1, 3, 5, 7},
                "DSpark on a sparse MoE");
  expect_widths(Drafter::kDSpark, {7, false}, false, {3, 7}, FLYX_STOP_NONE, {},
                "DSpark on a dense target: fixed widths");
  expect(Drafter::kNone, {1, 3}, 3, true, FLYX_STOP_NONE, {}, "no drafter");
  // Every drafter's adaptive rounds on a sparse MoE, its block of 8 or 16 stretched or not: its own stop mode, 2 to
  // FLYX_MAX_STOP_BUCKETS checkpoints up to the most it drafts as trained, 0 first for a block only.  A ladder whose
  // checkpoints overflow the buckets leaves its drafter no adaptive rounds (drafter_stop gives none).
  const std::pair<Drafter, flyx_stop_mode> stops[] = {
      {Drafter::kMtp, FLYX_STOP_STEP},      {Drafter::kEagle4, FLYX_STOP_STEP},
      {Drafter::kDFlash2, FLYX_STOP_BLOCK}, {Drafter::kDFlash, FLYX_STOP_BLOCK},
      {Drafter::kDSpine, FLYX_STOP_BLOCK},  {Drafter::kDSpark, FLYX_STOP_STEP_EARLIER},
  };
  for (const auto& [d, mode] : stops)
    for (int max_drafts : {7, 15})
      for (bool stretch : {false, true}) {
        const DrafterStop s = drafter_stop(d, models::drafter_widths(d, {max_drafts, stretch}, true), max_drafts, true);
        check(s.mode == mode && s.checkpoints.size() >= 2 && s.checkpoints.size() <= size_t(FLYX_MAX_STOP_BUCKETS) &&
                  (s.checkpoints.front() == 0) == (mode == FLYX_STOP_BLOCK) && s.checkpoints.back() == max_drafts,
              std::string(models::drafter_title(d)) + " of " + std::to_string(max_drafts) + " drafts" +
                  (stretch ? ", stretched," : "") + " on a sparse MoE: mode " + std::to_string(int(s.mode)) +
                  ", checkpoints " + show(s.checkpoints) + " within FLYX_MAX_STOP_BUCKETS, 0 first for a block only");
      }
  trees_by_default();
  return flyx::test::finish("drafter_stop_test");
}
