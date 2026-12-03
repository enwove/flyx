// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_KV_AUTO's measured switch (ABI 60, prepare_strata_advice): what a round's attention costs at a few depths, read
// exactly and through the low-bit copy, and the depth from which the copy pays.  The probe (runtime/strata_probe.cpp)
// measures one layer of each attention shape eagerly and fills Evidence; decide() turns it into a switch for the
// placement it was measured on, which advise_switch (runtime/state.cpp) reports to FLYX_STRATA_ADVISE; a record in the
// user's cache keeps it for the next load of the same machine, model and placement (prepare()).  Host only
// (tests/backends/cuda/strata_profile_test.cpp).
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace flyx::cuda::strata_profile {

// The probe's, the record's and the rule's version: a record of another version is a miss.
constexpr int kVersion = 4;
// The positions read exactly from 0 at least (advise_switch's floor), a measured switch's too.
constexpr int kExactFloor = 4096;
// The rule prefers exact attention by 10%: the switch moves earlier, to a depth where every primary round is this
// much faster through the copy at its worst, only where no round of any width is more than this much slower through
// it there or at any depth measured up to the switch it replaces.
constexpr double kPreferExact = 1.10;
// The probe's host time for a load (every call of it shared): the schedule's target, and the deadline past which it
// starts no further depth.  A driver call already running when the deadline passes can still overrun it; evidence
// measured past the deadline is not used.  The first launch of each kernel the probe measures (its module loaded:
// CUDA's lazy loading, 0.5 s for attention_strata's on an RTX 5090 with driver 620.70.10) is not measurement and is
// outside it (ProbeFn's warm_ms): a load pays it once, where a session past its switch would pay it at its first round
// there, and a load that finds a record pays none.
constexpr double kTargetMs = 150, kBudgetMs = 250;
// The deep depths one probe measures at most (the short one, at the rounds' calibration, apart).
constexpr int kMaxDepths = 4;
// A probe whose deep points' paired samples disagree by more than this decides its own load (the spread already makes
// the rule conservative) but is not kept: a later, quieter load measures again.  An RTX 5090's first load after its
// files left the page cache timed the copy 30-50% slow, its pairs 25-42% apart; its quiet loads 9% at most.
constexpr double kMaxKeptSpread = 0.2;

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
  double spread = 0;     // the paired samples' relative disagreement, the larger method's (0: they agree); at
                         // round_at, where the probe times several passes, the middle ones' range over their median
};

struct Evidence {
  // The placement measured, as the layout gave it: the evidence answers for that placement alone.
  int ctx = 0, device_positions = 0, hosted_copies = 0;
  int staged_from = 0;      // the device part as the backend placed it (its granularity): stagings copy from here
  int visits = 0;           // a round's attention visits that read a copy
  double exact_bytes = 0;   // a position's exact K and V over those visits: what the stagings copy past staged_from
  double hosted_bytes = 0;  // a position's codes and grids over the visits of the caches whose copy is in host memory
                            // (each its own shape's): what the copy ring copies a round
  double stage_gbps = 0;    // host to device, the stagings' path
  double copy_gbps = 0;     // host to device, the copy ring's
  int round_at = 0;         // the positions Width::round_ms was timed at, the short Point's depth
  std::vector<Width> widths;  // [0]: plain decoding's (rows 1); then the primary verify widths
  std::vector<Point> points;  // the short depth's for every width, then each deep depth's for every width
  bool complete = false;      // every depth scheduled measured before the deadline
  double wall_ms = 0;         // the probe's host time, its kernels' first launches (ProbeFn's warm_ms) apart
};

// What the evidence is asked about: a flyx_seq_layout's placement.
struct Placement {
  int ctx = 0, device_positions = 0, hosted_copies = 0;
};

struct Decision {
  int strata_from = -1;  // the measured switch; -1: the evidence moves nothing here (the fallback stands)
  std::string why;
};

// The deepest position a round of the evidence's, or of a schedule's depths with rounds of up to `rows` rows, reads.
int reach(const Evidence& e);
int reach(const std::vector<int>& depths, int rows);
// A device part as evidence measured to `reach` depends on it: no further than the reach.  Past every position a
// measured round reads, the device part changes nothing measured (no round stages or gathers a position there), and a
// load's free memory moves it there and back (499,712 or 493,568 positions of an RTX 5090's 1M context).
int keyed_device(int device_positions, int reach);

// The switch the evidence gives the placement it was measured on (the context, the copies in host memory and the
// device part keyed at the evidence's reach), whose switch without it is `fallback` (advise_switch's: the latest any
// layout's advice may be).  A round at a depth is priced from the calibrated round less its attention at round_at (the
// rest of the round), plus the attention measured at the depth, its stagings (positions past the device part) and
// hosted copies' DMA, both serial and fully overlapped.  At its worst (exact overlapped, the copy serial; round_at's
// spread as time, the rest of the round that much more or less, and the depth's own spread as a ratio against the
// copy) the copy wins at a depth where every primary width is more than kPreferExact faster through it and no width
// more than kPreferExact slower; it is safe at a depth where no width is more than kPreferExact slower.  The switch:
// the shallowest depth before the fallback (and the context) the copy wins at, where it is safe at every deeper depth
// measured before the fallback; kExactFloor at least.  Never later than the fallback: a measurement only moves the
// switch earlier.  None of that (evidence of another placement, a round not timed, a width unmeasured, an incomplete
// probe): -1.
Decision decide(const Evidence& e, const Placement& p, int fallback);

// The depths worth measuring for a placement whose switch without evidence is `fallback`, rounds of `rows` rows at
// most, timed at load at `round_at` positions: round_at first (the rest of the round is priced from it), then up to
// kMaxDepths deep ones before the fallback (and the context's end), the deepest first, on a grid of their own (powers
// of two from 8192): a fallback that moves by a few rows from one load to the next (the open's lock follows the free
// memory: 140,258 to 142,430 on one RTX 5090) keeps the same depths, and so the record's key.  The device part plays
// no part.  None where nothing measured could move the switch: a fallback at the floor, no deep depth before it, or
// no calibration.
std::vector<int> schedule(const Placement& p, int fallback, int rows, int round_at);

// Whether evidence is what a probe of `rows` (the widths' rows, in order) at `depths` (schedule's) measured: those
// widths once each, a point for every depth and width and no other, depths and rows within its context, every value
// finite and not negative.  `why`: what is not.
bool valid(const Evidence& e, const std::vector<int>& rows, const std::vector<int>& depths, std::string* why);

// A record's key: what the evidence depends on, as name=value pairs the backend names (the device and its driver,
// the link, the model's files and caches, the copy's and the stagings' settings, the placement as the backend
// resolved it, the rows, the schedule); equal text, the same evidence.  Not the fallback: decide() takes each load's.
struct Key {
  std::vector<std::pair<std::string, std::string>> fields;
  Key& add(std::string name, std::string value);
  Key& add(std::string name, long long value);
  std::string text() const;  // name=value;... in the order added, the version first
  uint64_t hash() const;     // of text(): the record's file name
};

// The options a probe's kernels and the stagings it prices depend on, as the backend has them (its KernelOptions
// and BackendOptions): a record's key names every one, so another option's measurements are never reused.
struct Options {
  int strata_denom = 0, strata_least = 0, strata_recent = 0, strata_most = 0, strata_hot = 0, strata_chunk = 0;
  int strata_grid = 0;
  bool strata_mma = false, strata_cta2 = false;
  bool rows_attention = false, rows_attention_q8 = false;  // exact attention's own kernels (rows_attention*)
  int rows_attention_from = 0, rows_attention_parts = 0;
  // a relative attention's exact round kernels (attn_round_*; pdl: the float32 kernel abreast of the far kernel)
  bool attn_round_lean = false, pdl = false;
  int attn_round_ctas = 0, attn_round_far = 0;
  int attention = 0, tuning = 0;
  bool stage_ahead = false, stage_dma = false, compact = false, fusion = false;
  int stage_blocks = 0, stage_window = 0, copy_slots = 0, copy_chunks = 0, pageable_kv = 0, pinned_host_mb = 0;
};
void add_options(Key* key, const Options& o);
// The placement and the schedule: the context, the device part keyed at the schedule's reach (keyed_device), the
// copies in host memory, the backend's resolution of the placement (`resolved`: its text, its own device part keyed
// the same way by the caller; which copies are hosted, which K/V pageable, the copy ring), the widths' rows, round_at
// and the depths.
void add_schedule(Key* key, const Placement& p, const std::string& resolved, const std::vector<int>& rows,
                  int round_at, const std::vector<int>& depths);

// The record's file in `dir`: <hash>.strata (hex).
std::string record_path(const std::string& dir, const Key& key);
std::string serialize(const Key& key, const Evidence& e);
// false: the text is not a record of this version and key, is damaged, or is not valid() for `rows` and `depths`.
bool parse(std::string_view text, const Key& key, const std::vector<int>& rows, const std::vector<int>& depths,
           Evidence* out);
// A record's evidence: false (a miss) where there is none, it does not parse, or it is another version's or key's.
bool load(const std::string& dir, const Key& key, const std::vector<int>& rows, const std::vector<int>& depths,
          Evidence* out);
// Writes the record through a file of its own renamed over the record (a reader sees the old one or the new one, on
// a filesystem whose rename replaces; no promise past a crash); false where the directory or the file cannot be
// written (the load goes on without it), or where `deadline` has passed once the file is written: the rename, which
// commits the record, is then not done and the file is removed.
bool store(const std::string& dir, const Key& key, const Evidence& e,
           std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max());

// The evidence a load decides with, and where it came from.
struct Prepared {
  std::shared_ptr<const Evidence> evidence;  // null: none (the switch without measurements stands)
  bool cached = false;                       // read from a record, not measured now
  double warm_ms = 0;                        // the probe's kernels' first launches (ProbeFn's): outside left_ms
  std::string why;
};
// The evidence for `depths` of rounds of `widths` (their round_ms this load's) within `left_ms`, the load's time left
// when it is called: a record that is valid() (Mode::automatic), its rounds re-priced with this load's (and no probe,
// so no kernel of it launched or loaded); else, on a miss, `probe`, called once with what is left after the lookup,
// which fills the evidence or says why not, and sets `warm_ms` to the time its kernels' first launches took (their
// modules loaded): that much of the call is not the measurement's, so outside `left_ms`.  Only evidence that is
// complete and valid(), with the whole call (lookup, probe and checks) but the warm-up still inside `left_ms`, is
// used, and only a probe's is stored (Mode::automatic, a directory named), and not where a deep point's spread passes
// kMaxKeptSpread.  Never throws: a filesystem or allocation error is a miss, or no evidence.
using ProbeFn = std::function<bool(double budget_ms, Evidence* out, double* warm_ms, std::string* why)>;
Prepared prepare(Mode mode, const std::string& dir, const Key& key, const std::vector<Width>& widths,
                 const std::vector<int>& depths, double left_ms, const ProbeFn& probe) noexcept;

}  // namespace flyx::cuda::strata_profile
