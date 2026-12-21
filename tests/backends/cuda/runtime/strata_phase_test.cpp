// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a round's attention reads of a cache with a low-bit copy (backends/cuda/runtime/strata_phase.h):
//   - a sequence whose own method reads every position exactly (FLYX_KV_AUTO with its switch at or past the context:
//     no --kv-gpu, no strata_from, or one past the context) reads the cache whatever a plan bound: the planner's
//     indexed candidate, which an exact plan no longer fitting VRAM tips into once a drafter's bytes join it (the
//     4,183-position session whose 51st token turned with DFlash2 on), changes nothing it reads (Gate 4);
//   - --kv-method strata reads the copy from position 0, paged or kept by the sequence;
//   - FLYX_KV_AUTO with a switch inside the context reads the cache below it, both across it, and the copy past it, the
//     user's switch for a paged copy (the copy whole where its caches are in pageable host memory);
//   - a paged copy no plan bound is not read.
// No GPU.
#include "backends/cuda/runtime/strata_phase.h"

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda;

namespace {

StrataPhaseFacts at(StrataPhaseFacts f, long long first, int rows) {
  f.first = first;
  f.last = first + rows - 1;
  return f;
}

// An AUTO sequence whose switch is at or past the context: take_method left it exact.
void auto_switch_past_context_reads_exact() {
  for (const bool paged : {false, true}) {
    for (const bool bound : {false, true}) {
      for (const int option : {-1, 8192, 1 << 30}) {  // unset, at the context, past it
        for (const bool pageable : {false, true}) {
          StrataPhaseFacts f;
          f.kv_method = FLYX_KV_READ_ALL;
          f.paged_copy = paged;
          f.paged_copy_bound = paged && bound;
          f.option_from = option;
          f.pageable_layers = pageable;
          for (const long long pos : {0LL, 4095LL, 4183LL, 8000LL}) {
            check(strata_phase_of(at(f, pos, 1)) == kStrataNone,
                  "auto, switch past the context: every round reads the cache, whatever the plan bound");
            check(strata_phase_of(at(f, pos, 16)) == kStrataNone,
                  "auto, switch past the context: a 16-row round reads the cache too");
          }
        }
      }
    }
  }
}

// The Wave 81 case: plain decoding left the paged copies unbound, DFlash2's bytes tipped the planner's choice into
// binding them.  The sequence's facts are otherwise the same, and so is every round's read.
void drafter_placement_changes_no_read() {
  StrataPhaseFacts plain;
  plain.kv_method = FLYX_KV_READ_ALL;
  plain.paged_copy = true;
  plain.paged_copy_bound = false;
  StrataPhaseFacts drafted = plain;
  drafted.paged_copy_bound = true;
  bool same = true;
  for (long long pos = 4183; pos < 4183 + 64; ++pos) {
    for (const int rows : {1, 4, 16}) {
      same &= strata_phase_of(at(plain, pos, rows)) == strata_phase_of(at(drafted, pos, rows));
    }
  }
  check(same, "a plan binding the copies (a drafter's bytes) changes no round's read of an exact sequence");
}

void explicit_strata_reads_copy() {
  StrataPhaseFacts f;
  f.kv_method = FLYX_KV_STRATA;
  f.strata_from = 0;
  check(strata_phase_of(at(f, 0, 1)) == kStrataAll, "strata, the sequence's own copy: the copy from position 0");
  check(strata_phase_of(at(f, 5000, 16)) == kStrataAll, "strata, the sequence's own copy: the copy later too");
  f.paged_copy = true;
  f.paged_copy_bound = true;
  check(strata_phase_of(at(f, 0, 1)) == kStrataAll, "strata, a paged copy the plan bound: the copy from position 0");
  check(strata_phase_of(at(f, 5000, 16)) == kStrataAll, "strata, a paged copy the plan bound: the copy later too");
  f.pageable_layers = true;
  check(strata_phase_of(at(f, 0, 1)) == kStrataAll, "strata, a paged copy beside pageable caches: the copy");
  f.pageable_layers = false;
  f.paged_copy_bound = false;
  check(strata_phase_of(at(f, 5000, 1)) == kStrataNone, "strata, a paged copy no plan bound: not read");
}

void auto_switch_inside_context() {
  constexpr int kSwitch = 4096;
  StrataPhaseFacts own;  // the copy the sequence keeps (an eager or host-tiered session)
  own.kv_method = FLYX_KV_STRATA;
  own.strata_from = kSwitch;
  StrataPhaseFacts paged = own;  // paged copies, the switch the user's option
  paged.strata_from = 0;
  paged.paged_copy = paged.paged_copy_bound = true;
  paged.option_from = kSwitch;
  for (const StrataPhaseFacts& f : {own, paged}) {
    check(strata_phase_of(at(f, 0, 1)) == kStrataNone, "auto, switch inside: the cache below it");
    check(strata_phase_of(at(f, kSwitch - 16, 16)) == kStrataNone, "auto, switch inside: a round ending before it");
    check(strata_phase_of(at(f, kSwitch - 8, 16)) == kStrataBoth, "auto, switch inside: both across it");
    check(strata_phase_of(at(f, kSwitch, 1)) == kStrataAll, "auto, switch inside: the copy at it");
    check(strata_phase_of(at(f, kSwitch + 100, 16)) == kStrataAll, "auto, switch inside: the copy past it");
  }
  paged.pageable_layers = true;
  check(strata_phase_of(at(paged, 0, 1)) == kStrataAll,
        "auto, switch inside, paged copies beside pageable caches: the copy whole");
  paged.pageable_layers = false;
  paged.paged_copy_bound = false;
  check(strata_phase_of(at(paged, kSwitch + 100, 1)) == kStrataNone,
        "auto, switch inside, a paged copy no plan bound: not read");
}

}  // namespace

int main() {
  auto_switch_past_context_reads_exact();
  drafter_placement_changes_no_read();
  explicit_strata_reads_copy();
  auto_switch_inside_context();
  return flyx::test::finish("strata_phase_test");
}
