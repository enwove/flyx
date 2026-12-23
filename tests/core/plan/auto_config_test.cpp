// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// --auto's choice of a load's setup (core/plan/auto_config.h) from given measurements and quotes: which K/V formats a
// level allows, the order they are tried in, which one a machine's quotes take, where block drafters nobody named
// stay, and where the MTP layer beside them does, the engine's model for each setup; the records kept under the
// architecture a file opens as.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/plan/auto_config.h"
#include "tests/common/check.h"

using namespace flyx::plan;
using flyx::kv_storage::KvFormat;
using flyx::test::check;

namespace {

constexpr int kFull = 262144;
constexpr uint64_t kMiB = 1 << 20;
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

// off_start, off_end: what a round reads over the link where a conversation starts, and where the context ends.
SetupQuote quote(int ctx, double start_ms, double end_ms, bool all_on_gpu, uint64_t off_start = 0,
                 uint64_t off_end = 0) {
  return {ctx, ctx, start_ms, end_ms, off_start, off_end, all_on_gpu};
}

void test_levels() {
  AutoLevel level = AutoLevel::kDefault;
  check(parse_auto_level("aggressive", &level) && level == AutoLevel::kAggressive && !parse_auto_level("fast", &level),
        "the levels' words");
  const auto allowed = [](AutoLevel l, ModelShape m, int ctx, const std::vector<PrecisionRecord>& r) {
    return kv_precision(l, m, kNvfp4, kFp8, ctx, r).allowed;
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
  // A loss is counted from the model's own format read exactly, measured in the same runs.
  const std::vector<PrecisionRecord> over_fp8 = {{kModel, kFp8, 0.014, 0.008, kFull, kFull},
                                                 {kModel, kNvfp4, 0.015, 0.008, kFull, kFull}};
  check(allowed(kD, kModel, 1024, over_fp8) && !allowed(kD, kModel, 1024, {over_fp8[1]}),
        "default: 0.001 over FP8, not the 0.015 against binary16");
  const std::string why = kv_precision(kD, kModel, kNvfp4, kFp8, 1024, over_fp8).why;
  check(why.find("0.0010 more than FP8 K/V") != std::string::npos, "the log names the loss and what it counts from");
  const std::vector<PrecisionRecord> copy_over = {{kModel, kFp8, 0.014, 0.008, kFull, kFull},
                                                  {kModel, kCopy, 0.025, 0.008, kFull, kFull}};
  check(!kv_precision(kD, kModel, kCopy, kFp8, 1024, copy_over).allowed &&
            kv_precision(kA, kModel, kCopy, kFp8, 1024, copy_over).allowed,
        "0.011 over FP8: aggressive alone");
  const std::vector<PrecisionRecord> texts = {{kModel, kFp8, 0.014, 0.008, kFull, kFull, "code"},
                                              {kModel, kNvfp4, 0.015, 0.008, kFull, kFull, "code"},
                                              {kModel, kFp8, 0.002, 0.002, kFull, kFull, "prose"},
                                              {kModel, kNvfp4, 0.013, 0.002, kFull, kFull, "prose"}};
  check(!allowed(kD, kModel, 1024, texts) &&
            kv_precision(kD, kModel, kNvfp4, kFp8, 1024, texts).why.find("0.0110 more than FP8 K/V on prose") !=
                std::string::npos,
        "a loss text by text: the largest, not the largest KL's");
  const std::vector<PrecisionRecord> kin_base = {{kKin, kFp8, 0.014, 0, kFull, 0}, {kKin, kNvfp4, 0.02, 0, kFull, 0},
                                                 {kModel, kFp8, 0.001, 0, kFull, kFull}};
  check(kv_precision(kA, {"arch", 64}, kNvfp4, kFp8, 1024, kin_base).why.find("0.0060 more") != std::string::npos,
        "another model's record: the base of its own runs");
  for (const PrecisionRecord& r : precision_records())
    check(r.kl > 0 && r.measured_ctx > 0 && r.verified_ctx >= 0 && !r.model.arch.empty(), "a record is a measurement");
}

// Prompt passes' attention inputs in e4m3: allowed by the records of them over the K/V setup taken, which say nothing of
// the K/V setup itself, their loss counted from the model's own format with the backend's rounding.
void test_prompt_e4m3() {
  const auto kD = AutoLevel::kDefault, kA = AutoLevel::kAggressive;
  const std::vector<PrecisionRecord> records = {
      {kModel, kFp8, 0.014, 0.008, kFull, kFull, "code"},
      {kModel, kFp8, 0.032, 0.008, kFull, 0, "code", true},
      {kModel, kFp8, 0.002, 0.002, kFull, kFull, "prose"},
      {kModel, kFp8, 0.006, 0.002, kFull, 0, "prose", true}};
  const PrecisionVerdict a = prompt_e4m3_precision(kA, kModel, kFp8, kFp8, 1024, records);
  check(a.allowed && a.why.find("0.0180 more than FP8 K/V on code") != std::string::npos,
        "aggressive: 0.018 over FP8 read with the backend's rounding, the larger text's");
  check(!prompt_e4m3_precision(kD, kModel, kFp8, kFp8, 1024, records).allowed, "default: not verified");
  check(!prompt_e4m3_precision(kA, kModel, kNvfp4, kFp8, 1024, records).allowed, "over other K/V: not measured");
  check(!kv_precision(kA, kModel, kNvfp4, kFp8, 1024, records).allowed &&
            kv_precision(kA, kModel, kFp8, kFp8, 1024, records).why.find("e4m3") == std::string::npos,
        "a K/V setup's own verdict reads no record of e4m3 prompts");
  const std::vector<PrecisionRecord> worse = {{kModel, kFp8, 0.002, 0.002, kFull, kFull, "code"},
                                              {kModel, kFp8, 0.035, 0.002, kFull, 0, "code", true}};
  check(!prompt_e4m3_precision(kA, kModel, kFp8, kFp8, 1024, worse).allowed, "aggressive's is under 0.03");
  const ModelShape qwen38{"qwen35", 5120};
  check(prompt_e4m3_precision(kD, qwen38, kFp8, kFp8, 262144).allowed &&
            !prompt_e4m3_precision(kA, qwen38, kNvfp4, kFp8, 262144).allowed,
        "Qwen3.8-27B's records: e4m3 prompts over FP8 K/V, verified at its whole context");
  const ModelShape inkling2_mini{"inkling2_loop", 2304};
  const PrecisionVerdict inkling = prompt_e4m3_precision(kA, inkling2_mini, kFp8, kFp8, 262144);
  check(inkling.allowed && inkling.why.find("0.0003 less than FP8 K/V on prose") != std::string::npos &&
            !prompt_e4m3_precision(kD, inkling2_mini, kFp8, kFp8, 262144).allowed,
        "Inkling-2-Mini's records: e4m3 prompts over FP8 K/V, closer to exact than FP8 alone, aggressive only");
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
            "FP8 K/V | binary16 K/V? | NVFP4 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "the copy measured: a setup of its own, after the setup that loses less");
  const std::vector<PrecisionRecord> copy_first = {{kModel, kNvfp4, 0.008, 0, 8192, kFull},
                                                   {kModel, kCopy, 0.006, 0, kFull, kFull}};
  check(names(load_setups(f, copy_first)) ==
            "FP8 K/V | binary16 K/V? | FP8 K/V in host memory read through a 2-bit copy | NVFP4 K/V",
        "the lossy setups in order of their measured loss");
  SetupFacts qwen38 = facts(AutoLevel::kAggressive);
  qwen38.model = {"qwen35", 5120};
  check(names(load_setups(qwen38)) ==
            "FP8 K/V | binary16 K/V? | NVFP4 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "Qwen3.8-27B's records, aggressive: NVFP4 K/V adds 0.0024 to FP8's KL, the copy 0.0105");
  qwen38.level = AutoLevel::kDefault;
  check(names(load_setups(qwen38)) == "FP8 K/V | binary16 K/V? | NVFP4 K/V",
        "and default: the copy's loss is past 0.01");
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

  f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | FP8 K/V, no block drafter",
        "block drafters nobody named: each setup without them next");
  f.draft_trees = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees | FP8 K/V | FP8 K/V, no block drafter",
        "trees by default are their drafters'");
  f.draft_trees_given = true;
  check(names(load_setups(f, kBoth)) == "FP8 K/V with draft trees | FP8 K/V with draft trees, no block drafter",
        "trees asked for: with the MTP layer too, and no copy");

  f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  f.mtp_layer_offered = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | FP8 K/V, no MTP layer | FP8 K/V, no block drafter",
        "the MTP layer beside them measured: each setup with them also without it, next");
  f.draft_trees = true;
  check(names(load_setups(f, kVerified)) ==
            "FP8 K/V with draft trees | FP8 K/V with draft trees, no MTP layer | FP8 K/V | FP8 K/V, no MTP layer | FP8 "
            "K/V, no block drafter",
        "trees and chains alike");
}

// Opens every setup next() gives with its quote, `open` first (what the engine does to open it); the setup taken.
LoadSetup walk(SetupSearch& search, const std::vector<std::pair<LoadSetup, SetupQuote>>& machine,
               const std::function<void(const LoadSetup&)>& open = {}) {
  while (const LoadSetup* s = search.next()) {
    const LoadSetup setup = *s;
    if (open) open(setup);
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
    check(*s.next() == wide && !s.take(quote(kFull, 10, 40, false)) && *s.next() == nvfp4 &&
              !s.take(quote(kFull, 10, 39, false)) && *s.next() == wide,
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
              s.opened() == 3 && s.reason().find("57344 of them on the GPU") != std::string::npos,
          "the copy where it is the fastest");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    SetupQuote split = quote(kFull, 10, 13.5, false);
    split.kv_on_gpu = 57344;
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {copy, split}, {nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 &&
              s.opened() == 2 && s.chosen(),
          "4-bit K/V all on the GPU: taken before the copy that loses more, its rounds within 5%");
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
    check(walk(s, {{trees, quote(kFull, 10, 12, false, 512 * kMiB)}, {fp8, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.reason().find("draft trees left out") != std::string::npos,
          "weights off the GPU beside the trees: chains");
  }
}

// Block drafters nobody named stay where they cost the model nothing on the GPU, against the same caches without them,
// or where their rounds, measured on the model, give more tokens a second.
void test_block_drafters() {
  const std::vector<DraftRecord> rounds = {
      {kModel, "dflash2", 3.6, "code"}, {kModel, "dflash2", 2.9, "prose"}, {kKin, "dflash2", 5, "code"}};
  check(draft_tokens(kModel, "dflash2", rounds) == 2.9 && draft_tokens(kModel, "mtp+dflash2", rounds) == 0 &&
            draft_tokens(kOther, "dflash2", rounds) == 0 && draft_tokens(kModel, "", rounds) == 1,
        "a round's tokens: the least measured on the model with those drafters, a token without one");
  const LoadSetup fp8{kFp8}, fp8_mtp{kFp8, false, false}, nvfp4{kNvfp4}, nvfp4_mtp{kNvfp4, false, false};
  SetupFacts f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  const auto search = [](const SetupFacts& facts) { return SetupSearch(load_setups(facts, kVerified), facts.ctx); };
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 1 && s.reason().empty(),
          "all on the GPU beside them: kept, one open");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 2 &&
              s.reason().find("block drafters left out: with them 800 MiB more read over the link a round where a "
                              "conversation starts") != std::string::npos,
          "weights pushed off the GPU: left out");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 900 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8_mtp &&
              s.reason().find("300 MiB more") != std::string::npos,
          "more of the model off the GPU where the context ends: left out");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8 &&
              s.opened() == 3 && s.chosen(),
          "K/V off the GPU with them or without: kept, opened again");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(200000, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.reason().find("a context of 200000 tokens, 262144 without them") != std::string::npos,
          "a shorter context: left out");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)}}) == fp8 && s.chosen(),
          "the model without them does not open: they stay");
  }
  {
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    SetupSearch s = search(lossier);
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 9, 11, true)}, {nvfp4_mtp, quote(kFull, 7, 8, true)}}) == nvfp4 &&
              s.opened() == 3,
          "a lossier setup the level allows holds them: it drafts with them");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {3.5, 1});
    check(walk(s, {{fp8, quote(kFull, 20, 40, false, 0, 600 * kMiB)}, {fp8_mtp, quote(kFull, 8, 12, true)}}) == fp8 &&
              s.opened() == 3 &&
              s.reason().find("block drafters kept: with them 600 MiB more read over the link a round where the "
                              "context ends, 3.50 tokens a round in 30.0 ms against 1.00 in 10.0") != std::string::npos,
          "rounds measured that pay for what they cost the model: kept");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {2, 1});
    check(walk(s, {{fp8, quote(kFull, 20, 40, false, 0, 600 * kMiB)}, {fp8_mtp, quote(kFull, 8, 12, true)}}) ==
                  fp8_mtp &&
              s.reason().find("block drafters left out: with them 600 MiB more") != std::string::npos &&
              s.reason().find("2.00 tokens a round in 30.0 ms against 1.00 in 10.0") != std::string::npos,
          "rounds measured that do not pay: left out");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {3.5, 1});
    check(walk(s, {{fp8, quote(200000, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp,
          "a shorter context: left out whatever their rounds give");
  }
  {
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {1.2, 1});
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 9, 11, true)}, {nvfp4_mtp, quote(kFull, 7, 8, true)}}) == fp8_mtp,
          "a lossier setup that holds them, its rounds slower in tokens a second: not taken");
  }
  {
    SetupSearch s = search(f);
    check(*s.next() == fp8, "with them first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels for the drafter");
    check(*s.next() == fp8_mtp && s.take(quote(kFull, 8, 9, true)), "a format refused with them: tried without");
  }
  // Draft trees nobody asked for beside them, which leave something off the GPU where the context ends: the same
  // caches with them in chains are quoted next.
  SetupFacts with_trees = f;
  with_trees.draft_trees = true;
  const LoadSetup trees{kFp8, true};
  const SetupQuote trees_off_at_end = quote(kFull, 10, 14, false, 0, 500 * kMiB);
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 10, 12, true)},
                   {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 2 && s.chosen() &&
              s.reason().find("draft trees left out: with them 500 MiB more read over the link a round where the "
                              "context ends") != std::string::npos,
          "chains with them that leave nothing off the GPU: taken, the trees left out");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 10, 13, false, 0, 200 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 500 MiB more") != std::string::npos,
          "chains with them that leave something off too: the trees weighed against the caches without them");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp && s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 500 MiB more") != std::string::npos,
          "chains with them that do not load: the trees weighed against the caches without them");
  }
}

// Beside the block drafters, the MTP layer stays where the rounds of the two, measured on the model, give more tokens a
// second than the block drafters' alone, against the same caches without it; where their records alone cannot, the
// setup with both is not opened.
void test_mtp_layer() {
  const LoadSetup every{kFp8}, alone{kFp8, false, true, false}, mtp{kFp8, false, false};
  SetupFacts f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  f.mtp_layer_offered = true;
  const DraftTokens tokens{4.2, 3.8, 3.9};
  const auto search = [&](DraftTokens t) { return SetupSearch(load_setups(f, kVerified), f.ctx, t); };
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 4.4, 4.4, true)},
                   {mtp, quote(kFull, 4.2, 4.2, true)}}) == alone &&
              s.opened() == 2 && s.chosen() &&
              s.reason().find("FP8 K/V, no MTP layer (262144 tokens, 4.4 ms a round at the start, 4.4 at the end), MTP "
                              "layer left out beside the block drafters: with it 4.20 tokens a round in 5.7 ms against "
                              "3.90 in 4.4") != std::string::npos,
          "the MTP layer pushes weights off the GPU and its rounds do not pay: left out, two opens");
  }
  {
    SetupSearch s = search({4.6, 3.8, 3.9});
    check(walk(s, {{every, quote(kFull, 4.8, 4.8, true)}, {alone, quote(kFull, 4.4, 4.4, true)}}) == every &&
              s.opened() == 3 && s.chosen() &&
              s.reason().find("MTP layer kept beside the block drafters: 4.60 tokens a round in 4.8 ms against 3.90 in "
                              "4.4") != std::string::npos,
          "rounds with the MTP layer that pay for it: kept, opened again");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 4.7, 4.7, true)}, {alone, quote(kFull, 4.4, 4.4, true)}}) == alone,
          "as many tokens a second: the fewer drafters");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 4.8, 4.8, true)}}) == every && s.chosen() && s.opened() == 3 &&
              s.reason().find("FP8 K/V, no MTP layer left out: FP8 K/V, no MTP layer does not fit") !=
                  std::string::npos,
          "the model without the MTP layer does not open: it stays");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 5, 5, false, 900 * kMiB)},
                   {mtp, quote(kFull, 4.2, 4.2, true)}}) == mtp &&
              s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 900 MiB more read over the link a round where a "
                              "conversation starts, 3.90 tokens a round in 5.0 ms against 3.80 in 4.2") !=
                  std::string::npos,
          "weights off the GPU without the MTP layer too: against the model without the block drafters");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 4, 4, false, 100 * kMiB)},
                   {mtp, quote(kFull, 4.6, 4.6, true)}}) == alone &&
              s.opened() == 4 && s.chosen() &&
              s.reason().find("MTP layer left out beside the block drafters: with it 4.20 tokens a round in 5.7 ms "
                              "against 3.90 in 4.0, block drafters kept: with them 100 MiB more") != std::string::npos,
          "the block drafters alone pay where they push weights off the GPU: theirs, opened again");
  }
  {
    SetupSearch s = search(tokens);
    check(*s.next() == every, "every drafter first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels for the drafter");
    check(*s.next() == mtp && s.take(quote(kFull, 4.2, 4.2, true)),
          "a format refused with the block drafters: refused without the MTP layer too");
  }
  {
    SetupSearch s = search({4, 3.8, 3.9});
    check(*s.next() == alone, "records of the two within 5% of the block drafters' alone: their twin first");
  }
  {
    SetupSearch s = search({4, 3.8, 3.9});
    check(walk(s, {{every, quote(kFull, 4.4, 4.4, true)}, {alone, quote(kFull, 4.4, 4.4, false, 1880 * kMiB)},
                   {mtp, quote(kFull, 5.5, 5.5, false, 1880 * kMiB)}}) == alone &&
              s.opened() == 3 && s.chosen() &&
              s.reason().find("FP8 K/V, no MTP layer (262144 tokens, 4.4 ms a round at the start, 4.4 at the end), MTP "
                              "layer left out beside the block drafters, not opened: 4.00 tokens a round with it against "
                              "3.90, not 5% more for a round that costs no less") != std::string::npos,
          "rounds of the two that cannot pay: never opened, three opens as without the MTP layer");
  }
  {
    // The engine's models through that walk (SetupModels): each setup opened swaps in the model with its drafters, the
    // others wait in their places, and the load ends holding the block drafters alone (it logs the MTP layer left out).
    using Models = SetupModels<std::unique_ptr<std::string>>;
    const auto model = [](const char* drafters) { return std::make_unique<std::string>(drafters); };
    SetupSearch s = search({4, 3.8, 3.9});
    auto held = model("mtp+dflash2");
    Models models(model("mtp"), model("dflash2"));
    std::string opened;
    const auto open = [&](const LoadSetup& setup) {
      models.swap_in(setup, held);
      opened += (opened.empty() ? "" : ", ") + *held;
    };
    check(setup_drafters(every) == SetupDrafters::kEvery && setup_drafters(alone) == SetupDrafters::kNoMtpLayer &&
              setup_drafters(mtp) == SetupDrafters::kNoBlockDrafters,
          "a setup's model: every drafter, the block drafters alone, or none of the block drafters");
    check(walk(s,
               {{alone, quote(kFull, 4.4, 4.4, false, 1880 * kMiB)}, {mtp, quote(kFull, 5.5, 5.5, false, 1880 * kMiB)}},
               open) == alone &&
              opened == "dflash2, mtp, dflash2" && models.in() == SetupDrafters::kNoMtpLayer &&
              *models.parked(SetupDrafters::kEvery) == "mtp+dflash2" &&
              *models.parked(SetupDrafters::kNoBlockDrafters) == "mtp" && !models.parked(SetupDrafters::kNoMtpLayer),
          "the models a walk opens: the block drafters alone, without them, and alone again, every drafter parked");
    models.swap_in(every, held);
    check(*held == "mtp+dflash2" && models.in() == SetupDrafters::kEvery && !models.parked(SetupDrafters::kEvery) &&
              *models.parked(SetupDrafters::kNoBlockDrafters) == "mtp" &&
              *models.parked(SetupDrafters::kNoMtpLayer) == "dflash2",
          "every drafter swapped back in: each other model in its place");
  }
}

// The records are kept under the architecture a file opens as, the name the engine looks them up by: Qwen4-35B-A3B's
// rounds hold for its GGUF, whose general.architecture llama.cpp's converter writes as qwen4moe.
void test_record_names() {
  using flyx::interfaces::canonical_architecture;
  for (const PrecisionRecord& r : precision_records())
    check(canonical_architecture(r.model.arch) == r.model.arch, std::string(r.model.arch) + ": a loss's record");
  for (const DraftRecord& r : draft_records())
    check(canonical_architecture(r.model.arch) == r.model.arch, std::string(r.model.arch) + ": a round's record");
  const std::string qwen4moe = canonical_architecture("qwen4moe");
  check(draft_tokens({qwen4moe, 2048}, "mtp+dflash2") > 0 && draft_tokens({qwen4moe, 2048}, "dflash2") > 0 &&
            draft_tokens({qwen4moe, 2048}, "mtp") > 0,
        "Qwen4-35B-A3B's rounds for a file of qwen4moe");
}

}  // namespace

int main() {
  test_levels();
  test_prompt_e4m3();
  test_setups();
  test_search();
  test_block_drafters();
  test_mtp_layer();
  test_record_names();
  return flyx::test::finish("auto_config_test");
}
