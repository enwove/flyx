// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// spec::costs_plausible (core/speculation/calibrate.h): round costs timed at load at two contexts that a device can
// take, and those another program's work on the machine made up, which the load times again.  The costs are
// MiniCPM5-1B's DV rounds (plain decoding, DV's trees of 15 and 31, its warm-up) on an RTX 5060 Ti, at 64 and 1024
// tokens, on a quiet machine and while every core ran other work.  And spec::time_rounds against a backend whose read
// fails at each call in turn (the warm-up's, a timed round's, the last drain of one): a round it says it timed had
// every read of its launches succeed; the others keep the 1.0 ms stand-in and say so; a round of any kind that finds the
// device's context failed fails the load.  No model.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/os/os.h"
#include "core/speculation/calibrate.h"
#include "tests/common/check.h"

using flyx::spec::costs_plausible;

namespace {

struct Fake {
  int reads = 0, fail_at = -1;
  int prefill_rc = 0;                  // what every prefill returns (a device that cannot run the prompt: nonzero)
  flyx_plan* refused_launch = nullptr;  // a round whose launch fails, FLYX_ERR_OOM or -1 (launch_rc)
  int launch_rc = -1;
  uint64_t free = 0;              // the device's free memory memory() reports once a sequence is made (0: no device)
  int prefills = 0, freed = 0;    // prefill calls, sequences freed
  int fail_long_prefills = 0;     // fail the first N prefills with len > 3
  std::deque<flyx_plan*> flight;  // launches not read yet, oldest first
  std::set<flyx_plan*> failed;    // the rounds a failed read belonged to
  double fake_ms = 1000.0;
  bool use_fake_clock = false;
  bool saw_restore = false;
  double cur_read_ms = 0.0;
  int seq_len = 0;
  std::map<flyx_plan*, std::deque<double>> rep_ms;  // per-restore per-round ms queue
} g;

double fake_now_ms() { return g.fake_ms; }

flyx_seq* const kSeq = reinterpret_cast<flyx_seq*>(uintptr_t(0x10));

int seq_new(flyx_bmodel*, int32_t, flyx_seq** out) {
  *out = kSeq;
  return 0;
}
void seq_free(flyx_seq*) { ++g.freed; }
int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};
  out->free = g.free;
  out->total = g.free ? 16ull << 30 : 0;
  return 0;
}
int rewind(flyx_seq*, int32_t pos, int32_t) {
  g.seq_len = pos;
  return 1;
}
int prefill(flyx_plan*, flyx_seq*, const int32_t*, int32_t len, const flyx_gen_params*) {
  ++g.prefills;
  if (len > 3 && g.fail_long_prefills > 0) {
    --g.fail_long_prefills;
    return -1;
  }
  g.seq_len += len;
  return g.prefill_rc;
}
int checkpoint(flyx_seq*, int32_t) { return g.seq_len; }
int restore(flyx_seq*, int32_t, int32_t) {
  g.saw_restore = true;
  return g.seq_len;
}
int launch(flyx_plan* p, flyx_seq*, const flyx_gen_params*) {
  if (p == g.refused_launch) return g.launch_rc;
  if (g.use_fake_clock && g.saw_restore) {
    g.saw_restore = false;
    auto it = g.rep_ms.find(p);
    if (it != g.rep_ms.end() && !it->second.empty()) {
      g.cur_read_ms = it->second.front();
      it->second.pop_front();
    }
  }
  g.flight.push_back(p);
  return 0;
}
int read(flyx_seq*, flyx_round_result* r) {
  flyx_plan* p = g.flight.empty() ? nullptr : g.flight.front();
  if (!g.flight.empty()) g.flight.pop_front();
  if (++g.reads == g.fail_at) {
    if (p) g.failed.insert(p);
    return -1;
  }
  if (g.use_fake_clock) g.fake_ms += g.cur_read_ms;
  *r = {};
  r->n_tokens = 1;
  return 0;
}
const char* last_error() { return "fake"; }

void timed_rounds_had_no_failed_read() {
  flyx_backend_api api{};
  api.seq_new = seq_new;
  api.seq_free = seq_free;
  api.rewind = rewind;
  api.prefill = prefill;
  api.checkpoint = checkpoint;
  api.restore = restore;
  api.launch = launch;
  api.read = read;
  api.last_error = last_error;
  std::vector<flyx_plan*> rounds = {reinterpret_cast<flyx_plan*>(uintptr_t(0x100)),
                                    reinterpret_cast<flyx_plan*>(uintptr_t(0x200))};
  const std::vector<std::string> labels = {"plain", "mtp 3"};
  const std::vector<int32_t> prompt = {1, 2, 3};
  g = Fake{};
  std::vector<double> ms;
  std::vector<bool> timed;
  flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {{&rounds, &labels, "round", &ms, 1, &timed}}, 0);
  const int all = g.reads;
  check(timed == std::vector<bool>({true, true}), "every read succeeding: both rounds timed");
  int failures_in_rounds = 0;
  for (int at = 1; at <= all; ++at) {
    g = Fake{};
    g.fail_at = at;
    flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {{&rounds, &labels, "round", &ms, 1, &timed}}, 0);
    bool honest = true;
    for (size_t i = 0; i < rounds.size(); ++i) {
      if (timed[i] && g.failed.count(rounds[i])) honest = false;
      if (!timed[i] && ms[i] != 1.0) honest = false;  // the stand-in, said to be one
    }
    failures_in_rounds += !g.failed.empty();
    check(honest, "read " + std::to_string(at) + " of " + std::to_string(all) +
                      " failing: no round it belonged to said timed (" + std::to_string(int(timed[0])) +
                      std::to_string(int(timed[1])) + ")");
  }
  check(failures_in_rounds > 0, "some failing reads were a round's own (the drains among them)");

  // What the load does with it (Engine::round_refused): the prompt's prefill or plain decoding's round failing is the
  // status returned (the load fails: a device that cannot run them serves no request); a later round's failure keeps
  // the 1.0 stand-in and returns 0, as before.  warm_rounds (one plan, no lookup) the same.
  const auto time = [&] {
    return flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {{&rounds, &labels, "round", &ms, 1, &timed}}, 0,
                                   0);
  };
  g = Fake{};
  check(time() == 0, "every call succeeding: 0");
  g = Fake{};
  g.prefill_rc = -1;
  check(time() == -1 && timed == std::vector<bool>({false, false}), "the prompt's prefill failing: its status");
  g = Fake{};
  g.refused_launch = rounds[0];
  g.launch_rc = FLYX_ERR_OOM;
  check(time() == FLYX_ERR_OOM, "plain decoding's round refused for memory: FLYX_ERR_OOM (the elastic load's)");
  g = Fake{};
  g.refused_launch = rounds[1];
  check(time() == 0 && timed == std::vector<bool>({true, false}) && ms[1] == 1.0,
        "a drafter's round failing: 0, its stand-in kept");
  g = Fake{};
  g.prefill_rc = -1;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt, 0) == -1, "warm-up: the prefill failing");
  g = Fake{};
  g.refused_launch = rounds[1];
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt, 0) == 0,
        "warm-up: a later round failing: 0");
  g = Fake{};
  g.refused_launch = rounds[0];
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt, 1) == 0,
        "warm-up: a round not plain decoding's failing first (a tree a backend does not run): 0");
  g = Fake{};
  g.refused_launch = rounds[0];
  check(flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {{&rounds, &labels, "round", &ms, 1, &timed}}, 0,
                                1) == 0,
        "a round before plain decoding's failing (plain decoding's never ran): 0");

  // A round that finds the device's context failed (FLYX_ERR_DEVICE), whichever it is: its status, and nothing more
  // runs (the prompt's timed prefill after the rounds among it).  Qwen4-35B, a 16 GB card under WDDM: the first lookup
  // round ran out of memory and the context with it; returning 0 there, the load went on with every call failing.
  std::vector<flyx_plan*> lookup = {reinterpret_cast<flyx_plan*>(uintptr_t(0x300))};
  const std::vector<std::string> lookup_labels = {"3"};
  std::vector<double> lookup_ms;
  const auto with_lookup = [&] {
    return flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt,
                                   {{&rounds, &labels, "round", &ms, 1, &timed},
                                    {&lookup, &lookup_labels, "lookup round", &lookup_ms}},
                                   0, 0);
  };
  g = Fake{};
  check(with_lookup() == 0 && lookup_ms.size() == 1 && lookup_ms[0] != 1.0, "lookup rounds timed: 0");
  g = Fake{};
  g.refused_launch = lookup[0];
  check(with_lookup() == 0 && lookup_ms[0] == 1.0, "a lookup round failing otherwise: 0, its stand-in kept");
  g = Fake{};
  g.refused_launch = lookup[0];
  g.launch_rc = FLYX_ERR_DEVICE;
  double prefill_ms = -1;
  const int lost = flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt,
                                           {{&rounds, &labels, "round", &ms, 1, &timed},
                                            {&lookup, &lookup_labels, "lookup round", &lookup_ms}},
                                           0, 0, 0, nullptr, &prefill_ms);
  check(lost == FLYX_ERR_DEVICE && prefill_ms == 0 && g.freed == 1,
        "a lookup round finding the context failed: FLYX_ERR_DEVICE, no timed prefill, the sequence freed");
  g = Fake{};
  g.refused_launch = rounds[1];
  g.launch_rc = FLYX_ERR_DEVICE;
  check(time() == FLYX_ERR_DEVICE, "a drafter's round finding the context failed: FLYX_ERR_DEVICE");
  g = Fake{};
  g.refused_launch = rounds[1];
  g.launch_rc = FLYX_ERR_DEVICE;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt, 0) == FLYX_ERR_DEVICE,
        "warm-up: a later round finding the context failed: FLYX_ERR_DEVICE");

  // The scratch sequence leaving the device less than the plan's reserve: FLYX_ERR_OOM (the elastic load's retry)
  // before any prefill runs, the sequence freed, the bytes it lacks said; leaving it or more, or no memory reading, as
  // before.  NVFP4 at 105 experts a layer: a sequence that fitted with a few MiB to spare faulted the next kernel.
  api.memory = memory;
  const auto kept = [&](uint64_t keep, uint64_t* short_by) {
    return flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {{&rounds, &labels, "round", &ms, 1, &timed}}, 0,
                                   0, keep, short_by);
  };
  uint64_t short_by = 0;
  g = Fake{};
  g.free = 100ull << 20;
  check(kept(400ull << 20, &short_by) == FLYX_ERR_OOM && short_by == (300ull << 20) && g.prefills == 0 && g.freed == 1,
        "the scratch sequence under the reserve: FLYX_ERR_OOM, 300 MiB short, no prefill, the sequence freed");
  g = Fake{};
  g.free = 100ull << 20;
  short_by = 0;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt, 0, 400ull << 20, &short_by) ==
                FLYX_ERR_OOM &&
            short_by == (300ull << 20) && g.prefills == 0,
        "warm-up: the scratch sequence under the reserve, the same");
  g = Fake{};
  g.free = 400ull << 20;
  short_by = 0;
  check(kept(400ull << 20, &short_by) == 0 && short_by == 0 && g.prefills > 0, "the reserve left whole: timed");
  g = Fake{};
  check(kept(400ull << 20, &short_by) == 0, "no memory reading (total 0): unchecked");
  g = Fake{};
  g.free = 100ull << 20;
  check(kept(0, nullptr) == 0, "no reserve asked: unchecked");
}

void skewed_mean_se_and_retry_pairing() {
  flyx_backend_api api{};
  api.seq_new = seq_new;
  api.seq_free = seq_free;
  api.rewind = rewind;
  api.prefill = prefill;
  api.checkpoint = checkpoint;
  api.restore = restore;
  api.launch = launch;
  api.read = read;
  api.last_error = last_error;

  flyx_plan* p0 = reinterpret_cast<flyx_plan*>(uintptr_t(0x100));
  flyx_plan* p1 = reinterpret_cast<flyx_plan*>(uintptr_t(0x200));
  const std::vector<flyx_plan*> rounds = {p0, p1};
  const std::vector<std::string> labels = {"plain", "draft"};
  const std::vector<int32_t> prompt = {1, 2, 3};
  const std::vector<int32_t> long_ctx(64, 1);

  auto prev_clock = flyx::os::set_now_ms_for_test(&fake_now_ms);
  // (a) M8: Skewed 5-rep timing series [10, 10, 10, 10, 50] ms -> arithmetic mean 18.0 ms (not median 10.0 ms),
  // paired with exact sample-mean SE sqrt((4*64 + 1024) / (4*5)) = 8.0 ms.
  {
    g = Fake{};
    g.use_fake_clock = true;
    // Wake burst runs right after prefill (checkpoint, not restore); the 5 restores pop the 5 repetitions.
    g.rep_ms[p0] = {10.0, 10.0, 10.0, 10.0, 50.0};
    g.rep_ms[p1] = {20.0, 20.0, 20.0, 20.0, 20.0};
    std::vector<double> ms, se;
    std::vector<bool> timed;
    const int rc = flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt,
                                           {{&rounds, &labels, "round", &ms, flyx::spec::kOffloadTimingReps, &timed, &se,
                                             3}},
                                           0, 0);
    check(rc == 0 && timed == std::vector<bool>({true, true}) && std::abs(ms[0] - 18.0) < 1e-6 &&
              std::abs(se[0] - 8.0) < 1e-6 && std::abs(ms[1] - 20.0) < 1e-6 && std::abs(se[1] - 0.0) < 1e-6,
          "M8: skewed 5-rep timing reports sample mean (18.0) paired with sample-mean SE (8.0), got mean=" +
              std::to_string(ms[0]) + ", se=" + std::to_string(se[0]));
    // With p=1 on w=1 (E[T]=2.0) and drafted round at 56 ms (28 ms/tok, SE=0), excess over mean 18.0 is 10.0
    // (< 2.132 * 8.0 = 17.056 -> KEPT), whereas against median 10.0 excess 18.0 > 17.056 would falsely drop!
    flyx::spec::OffloadAcceptStats st;
    st.chain_accepted = {100000};
    st.chain_trials = {100000};
    const auto ev = flyx::spec::evaluate_offload_drafter({0, 1}, {-1, 0}, {false, false}, {0, 0}, {ms[0], 56.0},
                                                         {se[0], 0.0}, {true, true}, 0, ms[0], 1, st,
                                                         flyx::spec::kOffloadTimingReps);
    check(ev.keep_round[1], "M8: Student-t guard uses paired mean+SE consistently on skewed timing series");
  }
  // (b) M8: Restarting-drafter retry after an implausible first timing keeps (round_ms, round_ms_se) paired.
  // Initial short timing had disturbed plain (mean 30.0, SE 12.0) and clean draft (mean 20.0, SE 0.5).
  // Long-context timing sees plain=11.0, draft=21.0 -> implausible (30 > 20 and 11 < 30) -> triggers retry.
  // Retry measures near plain=[10,10,10,10,10] (mean 10.0, SE 0.0 < 30.0 -> replaces BOTH ms[0] and se[0])
  // and near draft=[24,24,24,24,24] (mean 24.0 > 20.0 -> keeps BOTH original ms[1]=20.0 and se[1]=0.5).
  {
    g = Fake{};
    g.use_fake_clock = true;
    // Call 1 (initial long_ctx): 5 reps at 11.0 / 21.0
    // Call 2 (retry near prompt): 5 reps at 10.0 / 24.0
    // Call 3 (retry long_ctx): 5 reps at 11.0 / 21.0
    g.rep_ms[p0] = {11.0, 11.0, 11.0, 11.0, 11.0, 10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 11.0, 11.0};
    g.rep_ms[p1] = {21.0, 21.0, 21.0, 21.0, 21.0, 24.0, 24.0, 24.0, 24.0, 24.0, 21.0, 21.0, 21.0, 21.0, 21.0};
    std::vector<double> round_ms = {30.0, 20.0};
    std::vector<double> round_se = {12.0, 0.5};
    std::vector<bool> round_timed = {true, true};
    std::vector<double> per_tok;
    const bool plausible = flyx::spec::time_rounds_at_long_context(
        &api, nullptr, nullptr, 16, rounds, labels, prompt, long_ctx, 0, flyx::spec::kOffloadTimingReps, 0, 0,
        &round_ms, &round_se, &round_timed, &per_tok);
    check(plausible && std::abs(round_ms[0] - 10.0) < 1e-6 && std::abs(round_se[0] - 0.0) < 1e-6 &&
              std::abs(round_ms[1] - 20.0) < 1e-6 && std::abs(round_se[1] - 0.5) < 1e-6 && per_tok.size() == 2 &&
              per_tok[0] > 0.0,
          "M8: restarting-drafter retry updates round_ms and round_ms_se together when replaced and preserves both "
          "when kept (p0=" +
              std::to_string(round_ms[0]) + "±" + std::to_string(round_se[0]) + ", p1=" + std::to_string(round_ms[1]) +
              "±" + std::to_string(round_se[1]) + ")");
  }
  // (c) Failed first long measurement (1.0 ms placeholder) must be replaced unconditionally by a valid 16.1 / 32.2 ms
  // retry rather than keeping min(1.0, 16.1) = 1.0 and zeroing the context slope.
  {
    g = Fake{};
    g.use_fake_clock = true;
    g.fail_long_prefills = 1;  // initial long_ctx fails -> time_rounds leaves 1.0 ms placeholders with timed=false
    // Call 2 (retry near prompt): 5 reps at 10.0 / 20.0
    // Call 3 (retry long_ctx): 5 reps at 16.1 / 32.2 (delta = 6.1 / 12.2 over 61 tokens -> slopes 0.1 / 0.2 ms/tok)
    g.rep_ms[p0] = {10.0, 10.0, 10.0, 10.0, 10.0, 16.1, 16.1, 16.1, 16.1, 16.1};
    g.rep_ms[p1] = {20.0, 20.0, 20.0, 20.0, 20.0, 32.2, 32.2, 32.2, 32.2, 32.2};
    std::vector<double> round_ms = {10.0, 20.0};
    std::vector<double> round_se = {0.2, 0.3};
    std::vector<bool> round_timed = {true, true};
    std::vector<double> per_tok;
    const bool plausible = flyx::spec::time_rounds_at_long_context(
        &api, nullptr, nullptr, 16, rounds, labels, prompt, long_ctx, 0, flyx::spec::kOffloadTimingReps, 0, 0,
        &round_ms, &round_se, &round_timed, &per_tok);
    check(plausible && per_tok.size() == 2 && std::abs(per_tok[0] - 0.1) < 1e-6 && std::abs(per_tok[1] - 0.2) < 1e-6,
          "failed first long measurement is displaced by a valid retry and yields true context slopes (plausible=" +
              std::to_string(int(plausible)) + ", slope0=" + std::to_string(per_tok.empty() ? -1.0 : per_tok[0]) +
              ", slope1=" + std::to_string(per_tok.size() < 2 ? -1.0 : per_tok[1]) + ")");
  }
  // (d) Unmeasured long-context placeholders (1.0 ms) must not look plausible against sub-1 ms near timings or yield
  // nonzero slopes.
  {
    g = Fake{};
    g.use_fake_clock = true;
    g.fail_long_prefills = 10;  // every long_ctx measurement fails
    g.rep_ms[p0] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    g.rep_ms[p1] = {0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8};
    std::vector<double> round_ms = {0.5, 0.8};
    std::vector<double> round_se = {0.0, 0.0};
    std::vector<bool> round_timed = {true, true};
    std::vector<double> per_tok = {9.0, 9.0};
    const bool plausible = flyx::spec::time_rounds_at_long_context(
        &api, nullptr, nullptr, 16, rounds, labels, prompt, long_ctx, 0, flyx::spec::kOffloadTimingReps, 0, 0,
        &round_ms, &round_se, &round_timed, &per_tok);
    check(!plausible && per_tok.size() == 2 && per_tok[0] == 0.0 && per_tok[1] == 0.0,
          "unmeasured long-context placeholders stay implausible with zero slope (plausible=" +
              std::to_string(int(plausible)) + ", slope0=" + std::to_string(per_tok.empty() ? -1.0 : per_tok[0]) + ")");
  }
  // (e) round_repeats: a kept MTP's round (no Student-t guard reads it) is timed once as without the guard, no SE;
  // plain decoding's beside it keeps its 5 repetitions, mean and SE.
  {
    g = Fake{};
    g.use_fake_clock = true;
    g.rep_ms[p0] = {10.0, 10.0, 10.0, 10.0, 50.0};
    g.rep_ms[p1] = {30.0, 20.0, 20.0, 20.0, 20.0};
    std::vector<double> ms, se;
    std::vector<bool> timed;
    const std::vector<int> once = {0, 1};
    flyx::spec::TimedGroup grp{&rounds, &labels, "round", &ms, flyx::spec::kOffloadTimingReps, &timed, &se, 3};
    grp.round_repeats = &once;
    const int rc = flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt, {grp}, 0, 0);
    check(rc == 0 && timed == std::vector<bool>({true, true}) && std::abs(ms[0] - 18.0) < 1e-6 &&
              std::abs(se[0] - 8.0) < 1e-6 && std::abs(ms[1] - 30.0) < 1e-6 && se[1] == 0.0 &&
              g.rep_ms[p1].size() == 4,
          "round_repeats: the unpriced round timed once (30.0, no SE) beside plain's 5 (18.0 +- 8.0), got " +
              std::to_string(ms[1]) + " with " + std::to_string(5 - int(g.rep_ms[p1].size())) + " timings");
  }
  flyx::os::set_now_ms_for_test(prev_clock);
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  using V = std::vector<double>;
  // Plain decoding first, as the plans have it.
  check(costs_plausible(V{4.35, 13.13, 15.42, 11.77}, V{4.41, 14.50, 17.38, 12.77}, 0), "a quiet machine's costs");
  check(costs_plausible(V{4.40, 13.10, 15.40, 11.80}, V{4.39, 14.50, 17.40, 12.80}, 0),
        "a round a little cheaper after the longer context, within the timings' spread");
  check(!costs_plausible(V{4.50, 13.06, 15.32, 11.91}, V{14.55, 14.41, 17.53, 12.78}, 0),
        "plain decoding's round dearer than DV's at 1024 tokens (one disturbed timing)");
  check(!costs_plausible(V{31.71, 45.45, 47.50, 58.03}, V{24.95, 22.64, 19.94, 22.20}, 0),
        "every round cheaper after the longer context (a build on every core)");
  check(!costs_plausible(V{4.41, 13.67, 16.49, 13.45}, V{5.65, 14.77, 18.17, 13.02}, 0),
        "the warm-up 3% cheaper after the longer context");
  check(!costs_plausible(V{4.35, 13.13}, V{4.41}, 0) && !costs_plausible(V{4.35}, V{4.41}, 1),
        "costs that do not pair up, or no plain decoding's round among them");
  flyx::test::print_passes = false;
  timed_rounds_had_no_failed_read();
  skewed_mean_se_and_retry_pairing();
  return flyx::test::finish("calibrate_test");
}
