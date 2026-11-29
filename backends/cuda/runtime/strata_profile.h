// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_KV_AUTO's measured switch (ABI 59, prepare_strata_advice): what a round's attention costs at a few depths, read
// exactly and through the low-bit copy, and the depth past which the copy pays.  The probe (runtime/strata_probe.cpp)
// measures one layer of each attention shape eagerly and fills Evidence; decide() turns it into a switch for a
// placement, which advise_switch (runtime/state.cpp) reports to FLYX_STRATA_ADVISE; a record in the user's cache keeps
// it for the next load of the same machine, model and placement.  Host only (tests/backends/cuda/strata_profile_test.cpp).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace flyx::cuda::strata_profile {

// The probe's, the record's and the rule's version: a record of another version is a miss.
constexpr int kVersion = 1;
// The positions read exactly from 0 at least (advise_switch's floor), a measured switch's too.
constexpr int kExactFloor = 4096;
// The rule prefers exact attention by 10%: the switch moves to a depth where a primary round is this much faster
// through the copy, no width's more than this much slower; it stays past a depth where the copy at its best saves
// less.
constexpr double kPreferExact = 1.10;
// The probe's host time: the schedule's target, and the deadline past which it starts no further depth.
constexpr double kTargetMs = 150, kBudgetMs = 250;
// The deep depths one probe measures at most (the short one, at the rounds' calibration, apart).
constexpr int kMaxDepths = 4;

enum class Mode { automatic, off, nocache };  // backend option strata_profile=auto|off|nocache
bool parse_mode(std::string_view text, Mode* out);
const char* mode_name(Mode m);

struct Width {
  int rows = 1;         // a round's rows: 1 for plain decoding, 1 + drafts for a verify round
  double round_ms = 0;  // the whole round, timed at load at Evidence::round_at positions; 0: not timed
};

// One depth and one width: every attention visit of a round that reads a copy (a layer's time times the visits of
// its shape, summed over the shapes), the round's rows at positions [depth, depth + rows).
struct Point {
  int depth = 0, rows = 1;
  double exact_ms = 0;   // exact attention, every key from device memory (a staging's view reads as the device's part)
  double strata_ms = 0;  // strata attention from position 0: the copy on the device, its exact pairs past the
                         // placement's device part in host memory as the placement keeps them
  double spread = 0;     // the paired samples' relative disagreement, the larger method's (0: they agree)
};

struct Evidence {
  int ctx = 0, device_positions = 0, hosted_copies = 0;  // the placement measured
  int visits = 0;          // a round's attention visits that read a copy
  double exact_bytes = 0;  // a position's exact K and V summed over those visits: what the stagings copy past D
  double copy_bytes = 0;   // a position's copy of one visit (codes and grids, K's and V's): what the copy ring copies
  double stage_gbps = 0;   // host to device, the stagings' path (pinned; pageable where the placement pages)
  double copy_gbps = 0;    // host to device, the copy ring's
  int round_at = 0;        // the positions Width::round_ms was timed at, the short Point's depth
  std::vector<Width> widths;  // [0]: plain decoding's (rows 1); then the primary verify width(s)
  std::vector<Point> points;  // the short depth's for every width, then each deep depth's for every width
  bool complete = false;      // every depth scheduled measured before the deadline
  double wall_ms = 0;         // the probe's host time
};

// What the evidence is asked about: a flyx_seq_layout's placement.
struct Placement {
  int ctx = 0, device_positions = 0, hosted_copies = 0;
};

struct Decision {
  int strata_from = -1;  // the measured switch; -1: the evidence says nothing here (the fallback's stands)
  std::string why;
};

// The switch the evidence gives a placement whose switch without it is `fallback` (advise_switch's).  A round at a
// depth is priced from the calibrated round less its attention at round_at (the rest of the round), plus the
// attention measured at the depth, its stagings (positions past the device part) and hosted copies' DMA both serial
// and fully overlapped.  The copy wins at a depth where, at its worst (exact overlapped, the copy serial, the spread
// against it), every primary width is kPreferExact faster through it and no width more than kPreferExact slower; exact
// holds where, at the copy's best, the primary width is no more than kPreferExact faster.  The switch: the fallback
// kept inside the bracket the measurements give (the deepest depth exact holds at before the first the copy wins at,
// and that one); exact holding at every depth of a complete probe moves it to the deepest.  kExactFloor (the context,
// if shorter) at least; the context or more: every position exact.
Decision decide(const Evidence& e, const Placement& p, int fallback);

// The depths worth measuring for a placement whose switch without evidence is `fallback`, rounds of `rows` rows at
// most, timed at load at `round_at` positions: round_at first (the rest of the round is priced from it), then up to
// kMaxDepths deep ones, nearest the fallback and the device part first (powers of two from 8192, and the deepest a
// round's rows fit before the context's end).  None where nothing measured could move the switch: a fallback at the
// floor, a context no deeper than it, or no calibration.
std::vector<int> schedule(const Placement& p, int fallback, int rows, int round_at);

// A record's key: what the evidence depends on, as name=value pairs the backend names (the device and its driver,
// the link, the model's attention, the copy's settings, the placement, the widths, the engine's plan); equal text,
// the same evidence.
struct Key {
  std::vector<std::pair<std::string, std::string>> fields;
  Key& add(std::string name, std::string value);
  Key& add(std::string name, long long value);
  std::string text() const;  // name=value;... in the order added, the version first
  uint64_t hash() const;     // of text(): the record's file name
};

// The record's file in `dir`: <hash>.strata (hex).
std::string record_path(const std::string& dir, const Key& key);
std::string serialize(const Key& key, const Evidence& e);
// false: the text is not a record of this version and key, or is damaged (any field missing or out of range).
bool parse(std::string_view text, const Key& key, Evidence* out);
// A record's evidence: false (a miss) where there is none, it does not parse, or it is another version's or key's.
bool load(const std::string& dir, const Key& key, Evidence* out);
// Writes the record through a file of its own renamed over the record (another load reads the old one or the new one,
// never a part); false where the directory or the file cannot be written (the load goes on without it).
bool store(const std::string& dir, const Key& key, const Evidence& e);

}  // namespace flyx::cuda::strata_profile
