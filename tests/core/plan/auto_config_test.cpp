// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// --auto's choice of a load's setup (core/plan/auto_config.h) from given measurements and quotes: which K/V formats a
// level allows, the order they are tried in, and which one a machine's quotes take.
#include <string>
#include <vector>

#include "core/plan/auto_config.h"
#include "tests/common/check.h"

using namespace flyx::plan;
using flyx::kv_storage::KvFormat;
using flyx::test::check;

namespace {

constexpr int kFull = 262144;
constexpr ModelShape kModel{"arch", 5120}, kKin{"arch", 2560}, kOther{"other", 5120};

// Measured and checked to the full context; the other model of the architecture not checked, and worse.
constexpr KvSetup kFp8{KvFormat::fp8, false}, kCopy{KvFormat::fp8, true}, kNvfp4{KvFormat::nvfp4, false};
const std::vector<PrecisionRecord> kVerified = {{kModel, kNvfp4, 0.006, 0, 8192, kFull},
                                                {kKin, kNvfp4, 0.02, 0, 4096, 0}};
const std::vector<PrecisionRecord> kBoth = {{kModel, kNvfp4, 0.006, 0, 8192, kFull},
                                            {kModel, kCopy, 0.008, 0, kFull, kFull}};

SetupFacts facts(AutoLevel level = AutoLevel::kDefault) {
  SetupFacts f;
  f.level = level;
  f.model = kModel;
  f.ctx = kFull;
  f.copy_allowed = true;
  return f;
}

std::string names(const std::vector<SetupOption>& options) {
  std::string all;
  for (const SetupOption& o : options) all += (all.empty() ? "" : " | ") + setup_name(o.setup) + (o.fallback ? "?" : "");
  return all;
}

SetupQuote quote(int ctx, double start_ms, double end_ms, bool all_on_gpu, bool weights_on_gpu = true) {
  return {ctx, all_on_gpu ? ctx : 100000, start_ms, end_ms, weights_on_gpu, all_on_gpu};
}

void test_levels() {
  AutoLevel level = AutoLevel::kDefault;
  check(parse_auto_level("aggressive", &level) && level == AutoLevel::kAggressive && !parse_auto_level("fast", &level),
        "the levels' words");
  const auto allowed = [](AutoLevel l, ModelShape m, int ctx, const std::vector<PrecisionRecord>& r) {
    return kv_precision(l, m, kNvfp4, ctx, r).allowed;
  };
  const auto kD = AutoLevel::kDefault, kA = AutoLevel::kAggressive;
  check(allowed(kD, kModel, kFull, kVerified) && !allowed(kD, kModel, kFull + 1, kVerified),
        "default: to the context verified and no further");
  check(allowed(kA, kModel, kFull + 1, kVerified), "aggressive: past it too");
  check(!allowed(kD, kKin, 1024, kVerified) && allowed(kA, kKin, 1024, kVerified),
        "a model measured but not verified: aggressive alone");
  check(!allowed(kD, {"arch", 64}, 1024, kVerified) && allowed(kA, {"arch", 64}, 1024, kVerified),
        "another model of the architecture: aggressive alone");
  check(!allowed(kA, kOther, 1024, kVerified), "an architecture never measured: at no level");
  const std::vector<PrecisionRecord> lossy = {{kModel, kNvfp4, 0.012, 0, kFull, kFull}};
  const std::vector<PrecisionRecord> noisy = {{kModel, kNvfp4, 0.012, 0.013, kFull, kFull}};
  const std::vector<PrecisionRecord> worse = {{kModel, kNvfp4, 0.031, 0, kFull, kFull}};
  check(!allowed(kD, kModel, 1024, lossy) && allowed(kA, kModel, 1024, lossy), "default's loss is under 0.01");
  check(allowed(kD, kModel, 1024, noisy), "or within the model's own noise");
  check(!allowed(kA, kModel, 1024, worse), "aggressive's is under 0.03");
  for (const PrecisionRecord& r : precision_records())
    check(r.kl > 0 && r.measured_ctx > 0 && r.verified_ctx >= 0 && !r.model.arch.empty(), "a record is a measurement");
}

void test_setups() {
  SetupFacts f = facts();
  check(names(load_setups(f, kVerified)) == "FP8 K/V | binary16 K/V? | NVFP4 K/V", "the least lossy first");
  check(names(load_setups(f, {})) == "FP8 K/V | binary16 K/V?", "nothing measured: nothing lossier");
  f.copy_named = true;
  f.copy_allowed = false;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | binary16 K/V?", "strata reads named: no 4-bit K/V");
  f = facts();
  check(names(load_setups(f, kBoth)) ==
            "FP8 K/V | binary16 K/V? | FP8 K/V in host memory read through a 2-bit copy | NVFP4 K/V",
        "the copy measured: a setup of its own");
  f.kv_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V", "--kv named: that one, no fallback");
  check(names(load_setups(f, kBoth)) == "FP8 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "--kv named: how it is read stays open");
  f = facts();
  f.kv = KvFormat::nvfp4;
  check(names(load_setups(f, kBoth)) == "NVFP4 K/V | FP8 K/V? | binary16 K/V?",
        "a model that starts from 4-bit K/V: the finer formats where it does not open");
  f = facts();
  f.draft_trees = true;
  f.kv_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees | FP8 K/V", "trees by default may go");
  f.draft_trees_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees", "trees asked for stay");
}

// Opens every setup next() gives with its quote; the setup taken.
LoadSetup walk(SetupSearch& search, const std::vector<std::pair<LoadSetup, SetupQuote>>& machine) {
  while (const LoadSetup* s = search.next()) {
    const LoadSetup setup = *s;
    const SetupQuote* q = nullptr;
    for (const auto& [at, quoted] : machine)
      if (at == setup) q = &quoted;
    if (!q) search.refuse(SetupSearch::Refusal::kLoad, setup_name(setup) + " does not fit");
    else if (search.take(*q)) return setup;
  }
  return {};
}

void test_search() {
  const LoadSetup fp8{kFp8}, trees{kFp8, true}, nvfp4{kNvfp4}, wide{{KvFormat::binary16, false}},
      copy{kCopy};
  const auto search = [&](SetupFacts f = facts(), const std::vector<PrecisionRecord>& r = kVerified) {
    return SetupSearch(load_setups(f, r), f.ctx);
  };
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {nvfp4, quote(kFull, 5, 6, true)}}) == fp8 && s.opened() == 1 &&
              s.chosen() && s.reason().empty(),
          "all on the GPU: the first setup, one open");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 &&
              s.opened() == 2 && s.reason().find("KL 0.0060") != std::string::npos,
          "K/V off the GPU: the smaller format where it keeps it there");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {nvfp4, quote(kFull, 10, 39, false)}}) == fp8 &&
              s.opened() == 3,
          "no precision given for a gain of 2%: the first setup, opened again");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(90000, 10, 12, true)}, {nvfp4, quote(150000, 10, 13, true)}}) == nvfp4,
          "a context longer by far, rounds as fast");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 && s.reason().find("does not fit") != std::string::npos,
          "the context fits the smaller format alone");
  }
  {
    SetupSearch s = search();
    walk(s, {});
    check(!s.chosen() && !s.undecided() && !s.next() && s.refusal() == "FP8 K/V does not fit" && s.opened() == 2,
          "nothing fits: the first setup's reason, binary16 not tried");
  }
  {
    SetupSearch s = search();
    check(*s.next() == fp8, "FP8 first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && !s.take(quote(kFull, 10, 40, false)) && *s.next() == nvfp4,
          "FP8 refused by the backend: binary16, then what is lossier");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    s.next();
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && !s.take(quote(kFull, 10, 40, false)) && *s.next() == nvfp4,
          "a format refused is not tried again through its copy");
  }
  {
    SetupFacts f = facts();
    f.kv = KvFormat::nvfp4;
    SetupSearch s = search(f);
    check(*s.next() == nvfp4, "the model's 4-bit K/V first");
    s.refuse(SetupSearch::Refusal::kFormat, "no NVFP4 kernels");
    check(*s.next() == fp8, "then FP8");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && s.take(quote(kFull, 10, 40, false)), "then binary16");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    SetupQuote split = quote(kFull, 10, 37, false);
    split.kv_on_gpu = 57344;
    check(walk(s, {{fp8, quote(kFull, 10, 160, false)}, {copy, split}, {nvfp4, quote(kFull, 10, 80, false)}}) == copy &&
              s.opened() == 4 && s.reason().find("57344 of them on the GPU") != std::string::npos,
          "the copy where it is the fastest");
  }
  SetupFacts with_trees = facts();
  with_trees.draft_trees = true;
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, quote(kFull, 10, 12, true)}, {fp8, quote(kFull, 8, 9, true)}}) == trees && s.opened() == 1,
          "every weight on the GPU beside the trees: trees");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, quote(kFull, 10, 12, false, false)}, {fp8, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.reason().find("draft trees left out") != std::string::npos,
          "weights off the GPU beside the trees: chains");
  }
}

}  // namespace

int main() {
  test_levels();
  test_setups();
  test_search();
  return flyx::test::finish("auto_config_test");
}
