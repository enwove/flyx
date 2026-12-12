// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// spec::costs_plausible (core/speculation/calibrate.h): round costs timed at load at two contexts that a device can
// take, and those another program's work on the machine made up, which the load times again.  The costs are
// MiniCPM5-1B's DV rounds (plain decoding, DV's trees of 15 and 31, its warm-up) on an RTX 5060 Ti, at 64 and 1024
// tokens, on a quiet machine and while every core ran other work.  And spec::time_rounds against a backend whose read
// fails at each call in turn (the warm-up's, a timed round's, the last drain of one): a round it says it timed had
// every read of its launches succeed; the others keep the 1.0 ms stand-in and say so; a round of any kind that finds the
// device's context failed fails the load.  No model.  And the scratch sequence's layout: a temporary built through
// seq_new_in with FLYX_PAGED_KV_OFF (a given layout's placement and method kept, max_ctx the prompt's and the room's;
// no layout: seq_new's with OFF), never the model's paged slots -- against a 544-slot manifest (512 + 32 backend
// rows) a 64-token prompt's LIVE build needs 608 positions and is refused, its dry OOM quote taken from that same
// OFF layout, and a table without seq_new_in built through seq_new as before.
#include <cstdint>
#include <cstdio>
#include <deque>
#include <set>
#include <string>
#include <vector>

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
  uint64_t total_mem = 0;         // memory()'s total where given (0: 16 GiB when free is, else 0, as before)
  int prefills = 0, freed = 0;    // prefill calls, sequences freed
  std::deque<flyx_plan*> flight;  // launches not read yet, oldest first
  std::set<flyx_plan*> failed;    // the rounds a failed read belonged to
  // The layouts a build and a dry sizing were asked for, and how often each entry point was used.
  int seq_new_calls = 0, seq_new_in_calls = 0, seq_size_calls = 0;
  int32_t seq_new_ctx = 0;
  flyx_seq_layout seen{}, dry{};
  int new_rc = 0;             // seq_new_in's refusal, where set
  uint64_t dry_device = 0;    // seq_size's device bytes
  bool slot_limited = false;  // a 544-slot manifest (512 + 32 backend rows): a LIVE build past it is refused
} g;

flyx_seq* const kSeq = reinterpret_cast<flyx_seq*>(uintptr_t(0x10));

int seq_new(flyx_bmodel*, int32_t n, flyx_seq** out) {
  ++g.seq_new_calls;
  g.seq_new_ctx = n;
  *out = kSeq;
  return 0;
}
int seq_new_in_capture(flyx_bmodel*, const flyx_seq_layout* layout, flyx_seq** out) {
  ++g.seq_new_in_calls;
  g.seen = *layout;
  // The tiny model's binding (the 608-of-544 load failure): past the manifest's slots, a build that takes them is
  // refused; one in its own memory (OFF) is not sized by them at all.
  if (g.slot_limited && layout->paged_kv != FLYX_PAGED_KV_OFF && layout->max_ctx + 32 > 544) return -1;
  if (g.new_rc) return g.new_rc;
  *out = kSeq;
  return 0;
}
int seq_size_capture(flyx_bmodel*, const flyx_seq_layout* layout, flyx_seq_size* out) {
  ++g.seq_size_calls;
  g.dry = *layout;
  *out = {};
  out->device = g.dry_device;
  return 0;
}
void seq_free(flyx_seq*) { ++g.freed; }
int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};
  out->free = g.free;
  out->total = g.total_mem ? g.total_mem : (g.free ? 16ull << 30 : 0);
  return 0;
}
int rewind(flyx_seq*, int32_t, int32_t) { return 1; }
int prefill(flyx_plan*, flyx_seq*, const int32_t*, int32_t, const flyx_gen_params*) {
  ++g.prefills;
  return g.prefill_rc;
}
int checkpoint(flyx_seq*, int32_t) { return 3; }  // the prompt's 3 tokens
int restore(flyx_seq*, int32_t, int32_t) { return 3; }
int launch(flyx_plan* p, flyx_seq*, const flyx_gen_params*) {
  if (p == g.refused_launch) return g.launch_rc;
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

// A temporary sequence (timed, warmed rounds, warmed prefill alike) never takes the model's paged slots: built
// through seq_new_in with FLYX_PAGED_KV_OFF, a given layout's placement and method kept and only max_ctx its own
// (the prompt's and the room's: 64 + 512, 512 + 512), no layout seq_new's with OFF; against the 544-slot manifest
// a LIVE build of the 64-token prompt needs 608 positions (64 short of its slots once the room and backend rows
// count) and is refused where the OFF build runs.  A build refused for memory is quoted from that same OFF layout,
// and a table with no seq_new_in is built through seq_new, as before.
void scratch_never_takes_paged_slots() {
  flyx_backend_api api{};
  api.seq_new = seq_new;
  api.seq_new_in = seq_new_in_capture;
  api.seq_size = seq_size_capture;
  api.seq_free = seq_free;
  api.memory = memory;
  api.rewind = rewind;
  api.prefill = prefill;
  api.checkpoint = checkpoint;
  api.restore = restore;
  api.launch = launch;
  api.read = read;
  api.last_error = last_error;
  std::vector<flyx_plan*> rounds = {reinterpret_cast<flyx_plan*>(uintptr_t(0x100))};
  const std::vector<std::string> labels = {"plain"};
  const std::vector<int32_t> prompt64(64, 1), prompt512(512, 1), tiny{1, 2, 3};
  std::vector<double> ms;
  std::vector<bool> timed;
  // A given layout: its own placement and method (even an OWNER ask), max_ctx a placeholder the prompt replaces.
  const int32_t dev_per[2] = {111, 222}, copy_per[1] = {7};
  const flyx_seq_layout given{0, 1234, FLYX_KV_AUTO, 7, 3, FLYX_STRATA_AT_ZERO, 2, dev_per, 1, copy_per,
                              FLYX_PAGED_KV_OWNER};
  const auto preserved = [&](bool skip_off) {
    return g.seen.device_positions == 1234 && g.seen.method == FLYX_KV_AUTO && g.seen.method_arg == 7 &&
           g.seen.copy_host == 3 && g.seen.strata_from == FLYX_STRATA_AT_ZERO && g.seen.n_device_positions == 2 &&
           g.seen.device_positions_per_cache == dev_per && g.seen.n_copy_host == 1 &&
           g.seen.copy_host_per_cache == copy_per && (skip_off || g.seen.paged_kv == FLYX_PAGED_KV_OFF);
  };

  g = Fake{};
  g.slot_limited = true;  // 544 slots: LIVE, the 64-token prompt's build (608 positions) would be refused
  check(flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt64, {{&rounds, &labels, "round", &ms, 1, &timed}},
                                 0, 0, 0, nullptr, nullptr, &given) == 0 &&
            timed == std::vector<bool>({true}),
        "timed against the 544-slot manifest: the OFF build runs and the round is timed");
  check(g.seq_new_in_calls == 1 && g.seq_new_calls == 0 && g.seen.paged_kv == FLYX_PAGED_KV_OFF &&
            g.seen.max_ctx == 64 + 512 && preserved(true),
        "given layout kept (placement, method, per-cache), max_ctx 64 + 512 and paged_kv OFF (even over OWNER)");

  g = Fake{};
  g.slot_limited = true;
  check(flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt512, {{&rounds, &labels, "round", &ms}}, 0, 0) ==
                0 &&
            g.seen.max_ctx == 512 + 512 && g.seen.paged_kv == FLYX_PAGED_KV_OFF,
        "512-token prompt: max_ctx 512 + 512, OFF, timed against the same 544 slots");
  check(g.seen.device_positions == INT32_MAX && g.seen.method == FLYX_KV_READ_ALL && g.seen.method_arg == 0 &&
            g.seen.copy_host == 0 && g.seen.strata_from == FLYX_STRATA_INHERIT && g.seen.n_device_positions == 0 &&
            g.seen.device_positions_per_cache == nullptr && g.seen.n_copy_host == 0 &&
            g.seen.copy_host_per_cache == nullptr,
        "no layout: seq_new's (all positions the device reads exactly), with OFF in place of LIVE");

  g = Fake{};
  g.slot_limited = true;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt64, 0) == 0 &&
            g.seq_new_in_calls == 1 && g.seq_new_calls == 0 && g.seen.paged_kv == FLYX_PAGED_KV_OFF &&
            g.seen.max_ctx == 64 + 512 && g.seen.method == FLYX_KV_READ_ALL,
        "warm-up rounds: no layout, the OFF default build, 64 + 512");
  g = Fake{};
  g.slot_limited = true;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt64, 0, 0, nullptr, nullptr, nullptr,
                                 &given) == 0 &&
            g.seen.max_ctx == 64 + 512 && preserved(false),
        "warm-up rounds: a given layout kept, OFF");

  g = Fake{};
  g.slot_limited = true;
  check(flyx::spec::warm_prefill(&api, nullptr, nullptr, {512}, tiny) == "" && g.seq_new_in_calls == 1 &&
            g.seq_new_calls == 0 && g.seen.paged_kv == FLYX_PAGED_KV_OFF && g.seen.max_ctx == 512 + 64 &&
            g.prefills == 1 && g.freed == 1,
        "warm-up prefill of 512 rows: the OFF default build (512 + 64), run and freed");
  g = Fake{};
  check(flyx::spec::warm_prefill(&api, nullptr, nullptr, {512}, tiny, &given) == "" && g.seen.max_ctx == 512 + 64 &&
            preserved(false),
        "warm-up prefill: a given layout kept, OFF");

  // Refused for memory: the shortfall is the same OFF layout's quote plus the reserve past the device's free.
  const auto oom = [&](uint64_t* short_by) {
    return flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt64, {{&rounds, &labels, "round", &ms}}, 0, 0,
                                   500, short_by, nullptr, &given);
  };
  uint64_t short_by = 0;
  g = Fake{};
  g.new_rc = FLYX_ERR_OOM;
  g.dry_device = 1000;
  g.free = 1200;
  g.total_mem = 10000;
  check(oom(&short_by) == FLYX_ERR_OOM && short_by == 1000 + 500 - 1200 && g.prefills == 0 && g.seq_size_calls == 1 &&
            g.dry.paged_kv == FLYX_PAGED_KV_OFF && g.dry.max_ctx == 64 + 512 && g.dry.device_positions == 1234 &&
            g.dry.method == FLYX_KV_AUTO && g.dry.method_arg == 7 && g.dry.copy_host == 3 &&
            g.dry.strata_from == FLYX_STRATA_AT_ZERO && g.dry.device_positions_per_cache == dev_per,
        "timed build refused: FLYX_ERR_OOM, 300 short quoted from the same OFF layout, no prefill");
  g = Fake{};
  g.new_rc = FLYX_ERR_OOM;
  g.dry_device = 1000;
  g.free = 1200;
  g.total_mem = 10000;
  short_by = 0;
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt64, 0, 500, &short_by, nullptr, nullptr,
                                 &given) == FLYX_ERR_OOM &&
            short_by == 300 && g.dry.paged_kv == FLYX_PAGED_KV_OFF && g.dry.max_ctx == 64 + 512,
        "warm-up build refused: the same OFF quote, 300 short");

  // No seq_new_in (an older table): seq_new with the context, as before, layout or none.
  api.seq_new_in = nullptr;
  g = Fake{};
  check(flyx::spec::time_rounds(&api, nullptr, nullptr, 16, prompt64, {{&rounds, &labels, "round", &ms}}, 0, 0, 0,
                                 nullptr, nullptr, &given) == 0 &&
            g.seq_new_calls == 1 && g.seq_new_ctx == 64 + 512 && g.seq_new_in_calls == 0,
        "no seq_new_in: seq_new(64 + 512), layout given");
  g = Fake{};
  check(flyx::spec::warm_rounds(&api, nullptr, nullptr, 16, rounds, prompt64, 0) == 0 && g.seq_new_calls == 1 &&
            g.seq_new_ctx == 64 + 512,
        "no seq_new_in: warm-up rounds fall back the same");
  g = Fake{};
  check(flyx::spec::warm_prefill(&api, nullptr, nullptr, {512}, tiny, &given) == "" && g.seq_new_calls == 1 &&
            g.seq_new_ctx == 512 + 64 && g.freed == 1,
        "no seq_new_in: warm-up prefill falls back (512 + 64), run and freed");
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
  scratch_never_takes_paged_slots();
  return flyx::test::finish("calibrate_test");
}
