// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A paged prefill's steps checked before any of its work (backends/cuda/runtime/paged/step_preflight.h): each step the
// traversal opens against the plan's step at its place, its workspace against the arena bytes the plan packed or the
// fixed-VA bytes it declared and reserved, to the byte (a need under 256 B past the declaration is refused: no
// alignment slack hides it), the plan's step count against the traversal's; and the pass's start gated on that check,
// a start that throws partway undoing what it began.  No GPU.
#include "backends/cuda/runtime/paged/step_preflight.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

constexpr int kLayer = 0, kEmbed = 1, kHead = 2, kContext = 3;  // FLYX_RES_STEP_*

// A mode-A plan of `visits` layer steps between the embedding's and the head's, each declaring `ws` bytes.
std::vector<DeclaredStep> plan(int visits, size_t ws, bool in_arena) {
  std::vector<DeclaredStep> out;
  out.push_back({kEmbed, -1, 0, 0, false});
  for (int v = 0; v < visits; ++v) out.push_back({kLayer, v, 0, ws, in_arena});
  out.push_back({kHead, -1, 0, ws / 2, in_arena});
  return out;
}

std::vector<StepNeed> needs(int visits, size_t ws) {
  std::vector<StepNeed> out;
  out.push_back({kEmbed, -1, 0, 0});
  for (int v = 0; v < visits; ++v) out.push_back({kLayer, v, 0, ws});
  out.push_back({kHead, -1, 0, ws / 2});
  return out;
}

void exact_fit() {
  for (const bool arena : {true, false}) {
    const StepPreflight r = preflight_steps(plan(3, 1 << 20, arena), needs(3, 1 << 20), true, 4u << 20, true);
    check(r.error.empty(), "fit: needs equal to the declarations pass");
    check(r.checked == 5 && !r.stopped, "fit: every step checked");
    check(arena ? (r.arena == 4 && r.fixed == 1) : (r.arena == 0 && r.fixed == 5),
          "fit: arena and fixed-VA steps counted apart");
  }
}

// One byte, and 255 bytes, past what a step declared: refused, at that step, as a workspace that does not fit.
void past_declared() {
  for (const bool arena : {true, false})
    for (const size_t over : {size_t(1), size_t(255)}) {
      std::vector<StepNeed> n = needs(3, 1 << 20);
      n[2].workspace_bytes += over;  // visit 1
      const StepPreflight r = preflight_steps(plan(3, 1 << 20, arena), n, true, 4u << 20, true);
      check(!r.error.empty() && r.workspace, "past: a need under 256 B past the declaration is refused");
      check(r.error.find("step 2 (kind 0, visit 1") != std::string::npos, "past: the refusal names the step");
      check(r.error.find(arena ? "arena" : "fixed-VA") != std::string::npos, "past: and where its workspace is");
      check(r.checked == 2, "past: the steps before it checked, none after");
    }
  // the head's step declares half a layer's: its need past that is refused even with room on the VA
  std::vector<StepNeed> n = needs(2, 1 << 20);
  n.back().workspace_bytes = (1 << 19) + 1;
  const StepPreflight r = preflight_steps(plan(2, 1 << 20, false), n, true, 8u << 20, true);
  check(r.workspace && r.error.find("kind 2") != std::string::npos, "past: the head's own declaration binds it");
}

// A fixed-VA step that declared nothing is held to the workspace's reserved address space alone, to the byte.
void fixed_va_reservation() {
  std::vector<DeclaredStep> d = plan(2, 0, false);
  std::vector<StepNeed> n = needs(2, 3u << 20);
  StepPreflight r = preflight_steps(d, n, true, 3u << 20, true);
  check(r.error.empty() && r.fixed == 4, "va: a need equal to the reservation fits");
  n[1].workspace_bytes = (3u << 20) + 1;
  r = preflight_steps(d, n, true, 3u << 20, true);
  check(r.workspace && r.error.find("address space") != std::string::npos, "va: one byte past the reservation");
  r = preflight_steps(d, n, /*has_va=*/false, 0, true);
  check(r.error.empty(), "va: no workspace object, no reservation to check");
  // an arena step is held to its packed bytes, not the VA
  std::vector<DeclaredStep> a = plan(1, 2u << 20, true);
  std::vector<StepNeed> an = needs(1, 2u << 20);
  r = preflight_steps(a, an, true, 1u << 20, true);
  check(r.error.empty() && r.arena == 2, "va: an arena step's room is its packed bytes");
}

// A step the plan lists elsewhere: refused with paged weights (strict: begin_step would refuse it there), else the check
// stops there and leaves the rest to begin_step.
void identities() {
  std::vector<StepNeed> n = needs(3, 1 << 20);
  n[2].visit = 2;  // visit 1 skipped
  StepPreflight r = preflight_steps(plan(3, 1 << 20, true), n, true, 4u << 20, /*strict=*/true);
  check(!r.error.empty() && !r.workspace, "identity: strict refuses a step listed elsewhere");
  check(r.error.find("visit 2") != std::string::npos && r.error.find("lists step 2 (kind 0, visit 1") != std::string::npos,
        "identity: the refusal names both steps");
  r = preflight_steps(plan(3, 1 << 20, true), n, true, 4u << 20, /*strict=*/false);
  check(r.error.empty() && r.stopped && r.checked == 2, "identity: not strict, the check stops at the mismatch");

  n = needs(3, 1 << 20);
  n[1].slice = 1;
  r = preflight_steps(plan(3, 1 << 20, true), n, true, 4u << 20, true);
  check(!r.error.empty(), "identity: the slice is part of a step's identity");

  n = needs(3, 1 << 20);
  n.push_back({kContext, -1, 0, 0});
  r = preflight_steps(plan(3, 1 << 20, true), n, true, 4u << 20, true);
  check(r.error.find("lists no more steps") != std::string::npos, "identity: a step past the plan's is refused");

  r = preflight_steps(plan(3, 1 << 20, true), needs(2, 1 << 20), true, 4u << 20, true);
  check(!r.error.empty(), "identity: a traversal of fewer visits meets the head where the plan has visit 2");
}

// A plan step past the traversal's (a drafter's context the pass does not run): strict, refused, naming the first step
// never opened (its pulls, stagings and the tail preload's last step would otherwise reach finish_pass after every
// kernel); not strict, left to begin_step and finish_pass as any other mismatch.
void step_count() {
  std::vector<DeclaredStep> d = plan(2, 1 << 20, true);
  d.push_back({kContext, -1, 0, 4096, true});
  StepPreflight r = preflight_steps(d, needs(2, 1 << 20), true, 4u << 20, /*strict=*/true);
  check(!r.error.empty() && !r.workspace, "count: strict refuses a plan step the traversal never opens");
  check(r.error.find("lists 5 steps, the traversal opens 4") != std::string::npos &&
            r.error.find("step 4 (kind 3, visit -1, slice 0)") != std::string::npos,
        "count: the refusal names both counts and the first step never opened");
  check(r.checked == 4, "count: every step the traversal opens was checked first");
  r = preflight_steps(d, needs(2, 1 << 20), true, 4u << 20, /*strict=*/false);
  check(r.error.empty() && r.checked == 4 && !r.stopped, "count: not strict, plan steps past the needs pass");
  r = preflight_steps(plan(2, 1 << 20, true), {}, true, 4u << 20, true);
  check(r.error.find("the traversal opens 0") != std::string::npos, "count: a traversal of no steps under a plan");
}

// A refusal as the admission throws it: out_of_range for a workspace, logic_error (and no out_of_range) for a step.
void refusal_types() {
  std::vector<StepNeed> n = needs(2, 1 << 20);
  n[1].workspace_bytes += 1;
  bool range = false;
  try {
    throw_if_refused(preflight_steps(plan(2, 1 << 20, true), n, true, 4u << 20, true));
  } catch (const std::out_of_range& e) {
    range = std::string(e.what()).rfind("PagedPassScope: prefill preflight:", 0) == 0;
  }
  check(range, "types: a workspace refusal is std::out_of_range, prefixed as the scope's");
  n = needs(2, 1 << 20);
  n[2].visit = 0;
  bool logic = false, as_range = false;
  try {
    throw_if_refused(preflight_steps(plan(2, 1 << 20, true), n, true, 4u << 20, true));
  } catch (const std::out_of_range&) {
    as_range = true;
  } catch (const std::logic_error&) {
    logic = true;
  }
  check(logic && !as_range, "types: a step refusal is std::logic_error, not std::out_of_range");
  throw_if_refused(preflight_steps(plan(2, 1 << 20, true), needs(2, 1 << 20), true, 4u << 20, true));  // no throw
}

// The pass's start gated on its check (start_checked, as PagedPassScope's constructor starts a pass): what a pass starts
// is recorded in order; a refused pass records nothing, a start that throws partway leaves nothing it began.
struct PassLog {
  std::vector<std::string> events;
  bool tail_held = false, in_pass = false;
  void prepare_tail() {
    events.push_back("tail");
    tail_held = true;
  }
  void start_pass(bool fails) {
    if (fails) throw std::runtime_error("start_pass refused (atomically: no pass begun)");
    events.push_back("pulls");
    in_pass = true;
  }
  void cancel_tail() noexcept {
    events.push_back("cancel");
    tail_held = false;
  }
};

void start_after_check() {
  // refused: nothing of the pass runs, whichever rule refused it
  for (const bool workspace : {true, false}) {
    std::vector<StepNeed> n = needs(2, 1 << 20);
    if (workspace) n[1].workspace_bytes += 1;
    std::vector<DeclaredStep> d = plan(2, 1 << 20, true);
    if (!workspace) d.push_back({kContext, -1, 0, 0, false});  // a step count past the traversal's
    PassLog log;
    bool threw = false;
    try {
      start_checked(
          preflight_steps(d, n, true, 4u << 20, true),
          [&] {
            log.prepare_tail();
            log.start_pass(false);
          },
          [&]() noexcept { log.cancel_tail(); });
    } catch (const std::logic_error&) {
      threw = true;
    }
    check(threw, "order: a refused check throws out of the start");
    check(log.events.empty() && !log.tail_held && !log.in_pass,
          "order: a refused pass prepares no tail preload and issues no pull");
  }
  // the start throws after the tail preload: undone before the exception leaves, so the next pass finds no tail
  PassLog log;
  bool threw = false;
  try {
    start_checked(
        preflight_steps(plan(2, 1 << 20, true), needs(2, 1 << 20), true, 4u << 20, true),
        [&] {
          log.prepare_tail();
          log.start_pass(true);
        },
        [&]() noexcept { log.cancel_tail(); });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "order: the start's own exception leaves unchanged");
  check(log.events == std::vector<std::string>{"tail", "cancel"} && !log.tail_held && !log.in_pass,
        "order: a start that throws partway undoes the tail preload it prepared");
  // admitted: started once, nothing undone
  PassLog ok;
  start_checked(
      preflight_steps(plan(2, 1 << 20, true), needs(2, 1 << 20), true, 4u << 20, true),
      [&] {
        ok.prepare_tail();
        ok.start_pass(false);
      },
      [&]() noexcept { ok.cancel_tail(); });
  check(ok.events == std::vector<std::string>{"tail", "pulls"} && ok.tail_held && ok.in_pass,
        "order: an admitted pass starts once, undoing nothing");
}

// The first failing step is the one reported (later ones are not reached).
void first_failure() {
  std::vector<StepNeed> n = needs(3, 1 << 20);
  n[1].workspace_bytes += 1;
  n[3].visit = 7;
  const StepPreflight r = preflight_steps(plan(3, 1 << 20, true), n, true, 4u << 20, true);
  check(r.workspace && r.error.find("visit 0") != std::string::npos, "first: the earlier workspace failure wins");
}

// Layer-major: one step a sub-pass, slices in turn within each visit (the plan's order 1).
void layer_major_order() {
  std::vector<DeclaredStep> d;
  std::vector<StepNeed> n;
  for (int s = 0; s < 3; ++s) {
    d.push_back({kEmbed, -1, s, 512, true});
    n.push_back({kEmbed, -1, s, 0});
  }
  for (int v = 0; v < 2; ++v)
    for (int s = 0; s < 3; ++s) {
      const size_t ws = s == 2 ? 3000 : 4096;  // the last sub-pass is shorter
      d.push_back({kLayer, v, s, ws, true});
      n.push_back({kLayer, v, s, ws});
    }
  d.push_back({kHead, -1, 2, 2048, true});  // the last row's head: the last sub-pass alone
  n.push_back({kHead, -1, 2, 2048});
  StepPreflight r = preflight_steps(d, n, true, 1 << 20, true);
  check(r.error.empty() && r.checked == d.size(), "layer-major: every sub-pass step checked");
  n[8].workspace_bytes = 3001;  // visit 0 is steps 3..5, visit 1 steps 6..8: visit 1's short sub-pass
  r = preflight_steps(d, n, true, 1 << 20, true);
  check(r.workspace && r.error.find("visit 1, slice 2") != std::string::npos,
        "layer-major: a short sub-pass's own declaration binds it");
}

}  // namespace

int main() {
  exact_fit();
  past_declared();
  fixed_va_reservation();
  identities();
  step_count();
  refusal_types();
  start_after_check();
  first_failure();
  layer_major_order();
  return flyx::test::finish("step_preflight_test");
}
