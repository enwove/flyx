// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How each drafter kind's adaptive rounds stop (models/model.h: drafter_stop, Model::stop_mode and
// Model::adaptive_checkpoints): the stop mode the round program carries (flyx_program::stop_mode) and its verify
// checkpoints, on targets whose verify cost climbs with width (a sparse MoE) and on dense ones.  No model file.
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
  // DV: trees over its canvas, never a chain to stop.
  expect(Drafter::kDv, {15, 31}, 31, true, FLYX_STOP_NONE, {}, "DV: no adaptive rounds");
  expect(Drafter::kNone, {1, 3}, 3, true, FLYX_STOP_NONE, {}, "no drafter");
  // Every adaptive plan's checkpoints fit the policy's buckets, and only a block may start at 0.
  for (Drafter d : {Drafter::kMtp, Drafter::kDFlash2, Drafter::kDFlash, Drafter::kDSpark, Drafter::kDSpine,
                    Drafter::kEagle4}) {
    const DrafterStop s = drafter_stop(d, moe_block, 15, true);
    check(s.checkpoints.size() >= 2 && s.checkpoints.size() <= size_t(FLYX_MAX_STOP_BUCKETS) &&
              (s.checkpoints.front() == 0) == (s.mode == FLYX_STOP_BLOCK) && s.checkpoints.back() == 15,
          std::string(models::drafter_title(d)) + ": checkpoints within FLYX_MAX_STOP_BUCKETS, 0 first for a block only");
  }
  return flyx::test::finish("drafter_stop_test");
}
