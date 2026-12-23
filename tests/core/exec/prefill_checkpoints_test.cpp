// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The checkpoints of a prompt's prefill (core/exec/prefill_checkpoints.h), each case's whole table against the one
// written out here: message boundaries where passes end and inside them, a backend that keeps one state a pass,
// anchors, round tails, images, a prompt reused whole and a cancelled one (pure CPU, no backend).
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

#include "core/exec/prefill_checkpoints.h"
#include "flyx/backend_abi.h"

namespace {

using namespace flyx;
using plan::PrefillPass;

int g_checks = 0;
int g_fails = 0;

template <class T>
void same(const T& got, const T& want, const char* what, int line, std::string (*text)(const T&)) {
  ++g_checks;
  if (got == want) return;
  ++g_fails;
  std::fprintf(stderr, "FAIL prefill_checkpoints_test.cpp:%d: %s\n--- got\n%s\n--- want\n%s\n", line, what,
               text(got).c_str(), text(want).c_str());
}
std::string text_of(const std::string& s) { return s; }
std::string text_of(const std::vector<int>& v) {
  std::string s;
  for (int at : v) s += std::to_string(at) + " ";
  return s;
}
#define TABLE(got, want) same<std::string>(got, want, #got, __LINE__, text_of)
#define CUTS(got, ...) same<std::vector<int>>(got, std::vector<int>{__VA_ARGS__}, #got, __LINE__, text_of)

std::vector<interfaces::MediaSpan> images(std::initializer_list<std::pair<int, int>> at) {
  std::vector<interfaces::MediaSpan> out;
  for (const auto& [pos, tokens] : at) {
    interfaces::MediaSpan span;
    span.token_pos = pos;
    span.n_tokens = tokens;
    out.push_back(span);
  }
  return out;
}

// The table of a prompt [0, n), or [reused, n), whose passes end at `ends`.
PrefillCheckpoints prompt(int n, std::vector<int> cuts = {}, int reused = 0) {
  PrefillCheckpoints t;
  t.reused = reused;
  t.n = n;
  t.keeps_inside = t.replays_head = true;
  t.cuts = std::move(cuts);
  return t;
}

std::string text_of(const CheckpointTake& take) {
  std::string s = take.kind == CkptKind::kPromptEnd    ? "take end"
                  : take.kind == CkptKind::kMessage    ? "take message"
                  : take.kind == CkptKind::kDivergence ? "take divergence"
                  : take.kind == CkptKind::kSystem     ? "take system"
                                                       : "take ?";
  if (take.inside >= 0) s += " at " + std::to_string(take.inside);
  if (take.anchor == Session::Anchor::System) s += ", system anchor";
  if (take.anchor == Session::Anchor::Prefix) s += ", prefix anchor";
  if (take.keep) s += ", kept";
  if (take.share) s += ", shared";
  if (take.optional) s += ", optional";
  return s;
}

struct SessionFacts {
  int tail = -1;            // Session::round_tail's start for the last pass
  int system = -1;          // Session::system_checkpoint
  int max_snap_lag = 1024;  // flyx_seq_limits
};

// The table, a line a pass with what comes before it, then the prompt's end.
std::string table(const PrefillCheckpoints& t, const std::vector<int>& ends, const SessionFacts& s = {}) {
  std::string out;
  std::vector<PrefillPass> passes;
  int pos = t.reused;
  for (int end : ends) {
    PrefillPass p;
    p.index = int(passes.size());
    p.pos = pos;
    p.rows = end - pos;
    p.last = end == t.n;
    for (int cut : t.cuts)
      if (cut > pos && cut < end) p.crossed.at[size_t(p.crossed.count++)] = cut;
    passes.push_back(p);
    pos = end;
  }
  const PrefillPass* ran = nullptr;
  for (const PrefillPass& p : passes) {
    if (ran)
      for (const auto& take : t.before(*ran, &p, p.last ? s.tail : -1)) out += text_of(take) + "\n";
    out += std::to_string(p.pos) + "-" + std::to_string(p.end());
    const PassSnapshot kept = t.inside(p, [&] { return s.max_snap_lag; });
    if (kept.tell && *kept.tell == FLYX_PREFILL_SNAP_NONE) out += " keeps none";
    else if (kept.at >= 0) out += " keeps " + std::to_string(kept.at);
    out += "\n";
    ran = &p;
  }
  if (ran)
    for (const auto& take : t.crossed(*ran)) out += text_of(take) + "\n";
  for (const auto& take : t.at_end(ran, s.tail, s.system)) out += text_of(take) + "\n";
  return out;
}

void test_message_boundaries() {
  // No boundary: the prompt's end alone.
  TABLE(table(prompt(1200), {512, 1024, 1200}), "0-512\n512-1024\n1024-1200\ntake end\n");
  // Passes that end at them: each before the next pass, the kept one marked.
  PrefillCheckpoints t = prompt(1200, {300, 900});
  t.keep = 900;
  TABLE(table(t, {300, 812, 900, 1200}),
        "0-300\ntake message\n300-812\n812-900\ntake message, kept\n900-1200\ntake end\n");
  // One inside a pass is named before it; several are named once it has run.  The last pass's come at the prompt's end.
  TABLE(table(t, {600, 1200}), "0-600 keeps 300\ntake message\n600-1200 keeps 900\ntake message, kept\ntake end\n");
  TABLE(table(t, {1200}), "0-1200\ntake message at 300\ntake message at 900, kept\ntake end\n");
  // A divergence learned from earlier prompts, and the prompt's end as the kept one.
  t.divergences = {300};
  t.keep = 1200;
  TABLE(table(t, {300, 1200}), "0-300\ntake divergence\n300-1200 keeps 900\ntake message\ntake message, kept\n");
  // The last pass's start, where the prompt only prefills or the conversation ends with it.
  t = prompt(1200);
  t.keeps_last_start = true;
  TABLE(table(t, {512, 1024, 1200}), "0-512\n512-1024\ntake end\n1024-1200\ntake end\n");
  TABLE(table(t, {1200}), "0-1200\ntake end\n");  // the state it reuses may be a decode's: none before a first pass
}

void test_one_state_a_pass() {
  // An alignment above 1: the backend's checkpoint is at the state it keeps inside each pass, the cut the pass crossed
  // or the last multiple of the alignment.
  PrefillCheckpoints t = prompt(1200, {576});
  t.align = 64;
  t.keep = 576;
  TABLE(table(t, {512, 1024, 1200}),
        "0-512\n512-1024 keeps 576\ntake message, kept\n1024-1200 keeps 1152\ntake end\n");
  // Crossed by the last pass, it is the checkpoint of the prompt's end.
  TABLE(table(t, {512, 1200}), "0-512\n512-1200 keeps 576\ntake message, kept\n");
  t.divergences = {576};
  t.keep = -1;
  TABLE(table(t, {512, 1200}), "0-512\n512-1200 keeps 576\ntake divergence\n");

  // keeps_last_start with align > 1: only when n is a multiple of align.
  t = prompt(1200);
  t.align = 64;
  t.keeps_last_start = true;
  TABLE(table(t, {512, 1024, 1200}), "0-512\n512-1024\n1024-1200 keeps 1152\ntake end\n");
  t = prompt(1216);
  t.align = 64;
  t.keeps_last_start = true;
  TABLE(table(t, {512, 1024, 1216}), "0-512\n512-1024\ntake end\n1024-1216\ntake end\n");

  // at_end() with align > 1: a cache_prefixes mark in [at, n) promotes the end checkpoint to a prefix anchor.
  t = prompt(1200, {576});
  t.align = 64;
  const std::vector<int32_t> in_tail{700};
  t.cache_prefixes = in_tail;
  TABLE(table(t, {1200}), "0-1200 keeps 576\ntake end, prefix anchor\n");
  const std::vector<int32_t> before_cut{575};
  t.cache_prefixes = before_cut;
  TABLE(table(t, {1200}), "0-1200 keeps 576\ntake end\n");
}

void test_anchors() {
  // The template's opening: the last pass start before its end, or a cut exactly there.
  PrefillCheckpoints t = prompt(2000);
  t.system_end = 700;
  TABLE(table(t, {512, 1024, 2000}, {.system = 512}),
        "0-512\ntake system, system anchor\n512-1024\n1024-2000\ntake end\n");
  // None of the passes started in it: the state a round's rows short of its end, where the backend still holds it.
  TABLE(table(t, {1024, 2000}),
        "0-1024\n1024-2000\ntake system at 684, system anchor, optional\ntake end\n");
  t.cuts = {700};
  TABLE(table(t, {2000}, {.system = 700}), "0-2000 keeps 700\ntake system, system anchor\ntake end\n");
  // A checkpoint in the client's system prompt is shared at once, and the last start before each of its cache marks is
  // an anchor.
  t = prompt(2000);
  t.system_end = t.share_system_prefix = 600;
  const std::vector<int32_t> marks{1500};
  t.cache_prefixes = marks;
  TABLE(table(t, {512, 1024, 2000}, {.system = 512}),
        "0-512\ntake system, system anchor, shared\n512-1024\ntake message, prefix anchor\n1024-2000\ntake end\n");
  // Sessions that go to disk keep one each kAnchorTokens too.
  t = prompt(25000);
  t.disk_cache = true;
  TABLE(table(t, {8192, 16384, 24576, 25000}),
        "0-8192\ntake message, prefix anchor\n8192-16384\ntake message, prefix anchor\n16384-24576\n"
        "24576-25000\ntake end, prefix anchor\n");

  // Multi-cut crossed() (ran.crossed.count >= 2): cache_prefixes between cuts and share_system_prefix matching a cut.
  t = prompt(1200, {200, 500, 900});
  t.divergences = {500};
  t.keep = 900;
  t.share_system_prefix = 500;
  const std::vector<int32_t> between_cuts{350, 1050};
  t.cache_prefixes = between_cuts;
  TABLE(table(t, {1200}),
        "0-1200\ntake message at 200, prefix anchor\ntake divergence at 500, shared\n"
        "take message at 900, prefix anchor, kept\ntake end\n");
}

void test_round_tail() {
  // A last pass that computes as a round: its start is the restore point, the end's serves the same prompt again.
  PrefillCheckpoints t = prompt(1034);
  t.keep = 1034;
  TABLE(table(t, {512, 1024, 1034}, {.tail = 1024}),
        "0-512\n512-1024\ntake end, kept\n1024-1034\ntake end, kept\n");
  t.replays_head = false;
  TABLE(table(t, {512, 1024, 1034}, {.tail = 1024}), "0-512\n512-1024\ntake end, kept\n1024-1034\n");
  // On disk it is the anchor the prompt's end would have been.
  t = prompt(12298);
  t.disk_cache = true;
  TABLE(table(t, {4096, 12288, 12298}, {.tail = 12288}),
        "0-4096\ntake message, prefix anchor\n4096-12288\ntake message, prefix anchor\n12288-12298\ntake end\n");
  // One that began before the pass has its restore point already.
  t = prompt(1034, {}, 1024);
  TABLE(table(t, {1034}, {.tail = 1020}), "1024-1034\ntake end\n");
  // before(): tail == pos on a cancelled or non-last pass does not trigger tail_starts.
  t = prompt(1200, {512});
  t.keep = 1200;
  t.disk_cache = true;
  PrefillPass ran0, mid1;
  ran0.pos = 0;
  ran0.rows = 512;
  mid1.pos = 512;
  mid1.rows = 512;
  mid1.last = false;
  auto fmt = [](const std::vector<CheckpointTake>& takes) {
    std::string out;
    for (const auto& take : takes) out += text_of(take) + "\n";
    return out;
  };
  TABLE(fmt(t.before(ran0, nullptr, 512)), "take message\n");
  TABLE(fmt(t.before(ran0, &mid1, 512)), "take message\n");
}

void test_images() {
  // No checkpoint inside an image, the cut a pass crossed before it aside.
  const auto media = images({{500, 600}});
  PrefillCheckpoints t = prompt(1300, {448});
  t.media = &media;
  t.disk_cache = true;
  TABLE(table(t, {512, 1024, 1300}), "0-512 keeps 448\ntake message\n512-1024\n1024-1300\ntake end\n");
  // With an alignment above 1, the state the backend keeps is moved out of the image as well.
  t.align = 64;
  TABLE(table(t, {512, 1030, 1300}),
        "0-512 keeps 448\ntake message\n512-1030 keeps none\n1030-1300 keeps 1280\ntake end\n");
  t.cuts.clear();
  TABLE(table(t, {600, 1300}), "0-600 keeps 448\n600-1300 keeps 1280\ntake end\n");
  TABLE(table(t, {600, 1300}, {.max_snap_lag = 100}), "0-600 keeps none\n600-1300 keeps 1280\ntake end\n");

  // align > 1 + crossed_one + in_media(pos): the cut before the image is taken, but share stays false while pos is in
  // media (whereas without media, share is true).
  const auto span = images({{500, 100}});
  t = prompt(1200, {448});
  t.align = 64;
  t.share_system_prefix = 512;
  t.media = &span;
  TABLE(table(t, {512, 1024, 1200}), "0-512 keeps 448\ntake message\n512-1024\n1024-1200 keeps 1152\ntake end\n");
  t.media = nullptr;
  TABLE(table(t, {512, 1024, 1200}),
        "0-512 keeps 448\ntake message, shared\n512-1024\n1024-1200 keeps 1152\ntake end\n");

  // inside() with align > 1 where media walkback reaches at == 0 must return FLYX_PREFILL_SNAP_NONE, not 0.
  const auto early = images({{10, 140}});
  t = prompt(300);
  t.align = 64;
  t.media = &early;
  TABLE(table(t, {150, 300}), "0-150 keeps none\n150-300 keeps 256\ntake end\n");
}

void test_whole_and_cancelled() {
  // Reused whole, no pass runs: the end's alone, and none of the passes'.
  PrefillCheckpoints t = prompt(1200, {}, 1200);
  t.keep = 1200;
  t.keeps_last_start = true;
  TABLE(table(t, {}), "take message, kept\n");
  // Cancelled between passes: what the pass that ran owes, no anchor and no last start.
  t = prompt(1200, {300, 512});
  t.keep = 512;
  t.keeps_last_start = t.disk_cache = true;
  t.system_end = 520;
  PrefillPass ran;
  ran.rows = 512;
  ran.crossed.count = 1;
  ran.crossed.at[0] = 300;
  std::string got;
  for (const auto& take : t.before(ran, nullptr, -1)) got += text_of(take) + "\n";
  TABLE(got, "take message\ntake message, kept\n");
}

void test_cuts() {
  const std::vector<interfaces::MediaSpan> none;
  const std::vector<int32_t> boundaries{900, 100, 300, 300, 1200};
  CUTS(message_cuts(boundaries, 0, 1200, 1, none), 300, 900);  // the last two inside the prompt
  CUTS(message_cuts(boundaries, 300, 1200, 1, none), 900);
  CUTS(message_cuts(boundaries, 0, 1200, 64, none), 896, 1152);  // the prompt's end, aligned, is inside it
  CUTS(message_cuts(boundaries, 0, 1200, 1, images({{800, 200}})), 100, 300);

  const std::vector<int> matches{200, 700, 1195}, cuts{900};
  // Every pass around one is longer than a round's rows: 1195 moves off the prompt's end.
  CUTS(divergence_cuts(matches, cuts, 0, 1200, 1, 512, 0, none), 200, 700, 1200 - FLYX_MAX_ROWS - 1);
  CUTS(divergence_cuts(matches, cuts, 0, 1200, 1, 512, 500, none), 700, 1200 - FLYX_MAX_ROWS - 1);
  CUTS(divergence_cuts(matches, cuts, 700, 1200, 1, 512, 0, none), 1200 - FLYX_MAX_ROWS - 1);
  // ... and one a few rows past a whole pass moves back to its end.
  CUTS(divergence_cuts(std::vector<int>{520}, {}, 0, 1200, 1, 512, 0, none), 512);
  // As many as a prefill takes beside the message's, the last ones.
  const std::vector<int> many{100, 200, 300, 400, 500, 600};
  CUTS(divergence_cuts(many, cuts, 0, 1200, 1, 512, 0, none), 400, 500, 600);
  // after < n remainder rejection: 380 leaves 520 = 512 + 8 (<= FLYX_MAX_ROWS) before cut 900, so it is dropped,
  // while 370 (530 = 512 + 18) and 388 (512 exact) stay; with after == n (no cut after), 680 (1200 - 680 = 520) stays.
  CUTS(divergence_cuts(std::vector<int>{370, 380, 388}, cuts, 0, 1200, 1, 512, 0, none), 370, 388);
  CUTS(divergence_cuts(std::vector<int>{680}, {}, 0, 1200, 1, 512, 0, none), 680);
  // Reverse-spacing filter from the last match back: drops 690 (gap 10 <= FLYX_MAX_ROWS to 700) and 180 (gap 520 =
  // 512 + 8 <= FLYX_MAX_ROWS to 700), keeping 100 (gap 600 = 512 + 88) and 700; an exact multiple of base also stays.
  CUTS(divergence_cuts(std::vector<int>{100, 180, 690, 700}, {}, 0, 1600, 1, 512, 0, none), 100, 700);
  CUTS(divergence_cuts(std::vector<int>{180, 1204}, {}, 0, 1600, 1, 512, 0, none), 180, 1204);
}

}  // namespace

int main() {
  test_message_boundaries();
  test_one_state_a_pass();
  test_anchors();
  test_round_tail();
  test_images();
  test_whole_and_cancelled();
  test_cuts();
  std::printf("prefill_checkpoints: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails != 0;
}
