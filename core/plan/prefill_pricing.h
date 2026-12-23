// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One price for a prefill candidate over the passes its work really runs (OFFLOAD_REFACTOR R5): the same quote for a
// stay-at-home, a manual and a streaming plan, so all three are compared on one footing.
//
// A candidate is its decisions (WalkSource: a walk plan over its manifest, a manual plan's rules, or key sets).  Each
// pass of the work's split (prefill_passes.h) gets what PlanAllocator::prepare gives that pass: project_pass_walk_plan
// onto the pass's own manifest with the session's host-tier facts, walk() under pass_walk_options, check_hand_plan_fit
// against the budgets of that pass's own shape (device, pinned, private RAM); then price_walk_pass over
// build_step_speeds_from_hardware's speeds, which price every step at the absolute position its manifest states.
//
// Passes are fenced: each is walked, checked and timed alone, and nothing of one is live in or overlaps another.  So a
// peak is the largest pass's (max), while traffic and time add up over the passes (sum).  The move from the bound
// layout is counted once, into the first pass's projected walk plan (count_move_in, price_move_in_ms); the return home
// once, after the prompt's last pass and only when decode resumes (DecodeTransitionContext, the decode layout read by
// stable key on that pass's manifest).  price_walk_pass already holds a pass's own VMM inside its pass_ms and the
// return home inside the last pass's ttft: neither is added again.  No flat WalkResult of several passes is made: what
// may be bound is the first pass's own projection and walk (PrefillFirstPass).
//
// PrefillPricing is built once per (work, shape): pass manifests, step speeds, budgets (one query per distinct pass
// shape), the decode mask and the move-in codes are read there, never per candidate.  What a pass manifest alone
// decides (its step speeds, its hosted fetch's placement, its WalkIndex) is read once per manifest object however many
// pricings price it, through the request's PrefillPassMemo.  quote() is const and pure (safe from several threads):
// per pass one projection, one walk, one fit check and one price.  The passes are computed apart, up to
// PrefillPricingInputs::threads at once (each walk held until its pass is read, the first pass's kept as binding data),
// and read in pass order exactly as one thread reads them (the walk budget charged, the first refusal stopping the
// quote), so a quote is the same to the bit for every thread count.  A one-pass split whose manifest is the
// candidate's own manifest object is not walked again when the caller hands the walk it made under walk_options() and
// the projection reproduces the candidate's walk plan field for field (same_as_source).
//
// A session's hosted K/V caches (KvHome::hosted_qsa) are no manifest object: the backend quotes their fetch for the
// whole model (SessionKvGeometry::hosted_prompt_row_bytes, a prompt row's, every hosted cache together).  Each pass
// places that quote on its own transfer timeline (attribute_hosted_fetch): the bytes of a slice's rows go to the steps
// that read that slice by a native selection, as in-place reads price_walk_pass runs beside the pass's pulls and
// write-backs (PrefillStepSpeeds::hosted_read_bytes).  Only a pass with no such step, or whose readers' rows do not
// tile it, takes the quote as one serial block after its walk price (the old rule).  Never both: a pass's fetch is
// priced once, on the timeline or after it.
//
// A pass after the first publishes its bind before its first step, and the GPU waits through it
// (HardwareSpeeds::pass_publish_price): a fixed part, and the K/V granules its rows add to the resident K/V of its walk
// plan.  A pass of the split's width after another of it shares its prompt's bind (PlanAllocator) where its walk plan
// keeps every K/V and state object on the device: the bind it shares maps its granules, at the same cost a granule,
// and it pays no fixed part.  The second pass after a first bound under the plan's own shape (not narrowed, in the
// plan's order) binds the shared manifest under its own shape and pays the fixed part.  The bind may still refuse to
// share where that K/V does not fit beside the pool the decode left, which only the live pool shows.  The first pass's
// bind is the plan's own allocation: it maps the first pass's K/V granules at the same cost a granule (every candidate
// pays for each granule once, however many passes it takes), and its fixed part is no candidate's.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/key_set.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {

// Only the placement lookup may refer to a previous session. Execution, KV contents,
// source residency and the manifest always use the current session's actual key.
inline uint64_t decode_placement_key(const interfaces::ResourceObject& o, std::optional<uint64_t> session) {
  if (o.scope == interfaces::ObjectScope::session && session) {
    const auto key = [&](uint64_t id) { return interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, id); };
    if (!o.key || o.key == key(o.session_id)) return key(*session);
  }
  return object_key_of(o);
}

class PrefillPassMemo;

// Everything one (work, shape) is priced against, read once.
struct PrefillPricingInputs {
  // The work's passes under the shape (PrefillPassSplit::make with the shape as planned).  Read here only.
  const PrefillPassSplit* split = nullptr;
  // A pass's manifest as that pass's bind builds it (its rows, order, sub-batch and absolute position).  Called once a
  // pass, here only; nullptr, an empty manifest or a throw refuses the shape.
  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const PrefillPass&)> pass_manifest;
  const HardwareSpeeds* speeds = nullptr;  // read here only
  // PlanRequest::estimate_step_work (unset: estimate_manifest_step_work).
  std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step, int rows, int64_t ctx_pos)>
      estimate_step_work;
  PassWalkContract contract;  // the bind's walk contract; phase 0 (a prefill pass)
  // A pass shape's budgets (prefill_pass_shape), asked once a distinct shape: nullopt or a throw refuses the shape.
  // Unset: `budgets` serve every pass.
  BudgetForShapeFn budget_for_shape;
  PrefillBudgets budgets;
  HostTierFacts facts;  // the session's host-tier facts; the sets it points to must outlive the pricing
  // The decode layout resumed after the prompt's last pass (decode layout's resident keys) and its held peak.  nullptr or
  // empty: decode does not resume here, no return home is priced.
  const KeySet* decode_resident_keys = nullptr;
  std::optional<uint64_t> decode_placement_session;
  uint64_t decode_held_peak_bytes = 0;
  // The move from the bound layout (ResidencySolverInput's build_move_in_source_mask, build_must_be_resident_mask
  // and build_move_in_outside), each read once on the first pass's manifest.  move_in_source unset: no move priced.
  OtherPhaseMaskFn move_in_source;
  OtherPhaseMaskFn must_be_resident;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> move_in_outside;
  // The request's own session geometry, read here only for its price: its hosted caches' prompt-row fetch quote
  // (SessionKvGeometry::hosted_prompt_row_bytes, all of them once) billed per pass for the rows past each pass
  // manifest's native dense prefix, placed on that pass's timeline (attribute_hosted_fetch).  null, no hosted cache
  // or a zero quote: nothing billed, every price as without it.
  std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry;
  // The manifest the candidates quoted here are planned on (nullable): every pass's projection index map from it is
  // built once here (build_projection_index_map) and held with it, so quoting a candidate on this very manifest never
  // re-keys the pass manifests.  Any other source is projected as project_pass_walk_plan projects it.
  std::shared_ptr<const interfaces::ResourceManifest> source_manifest;
  // The request's memo of pass bases (nullable: every basis read here, for this pricing alone).  Read and filled while
  // the pricing is built, never by a quote; the pricing holds the bases it uses, the memo need not outlive it.  With a
  // memo, pass_manifest hands out owning pointers only (PrefillPassMemo::keep).
  PrefillPassMemo* pass_memo = nullptr;
  // Threads a quote computes its passes on, the caller's own among them (1: every pass on the caller's thread).  A pass
  // past a refusal that stops the quote may still be computed (at most threads - 1 of them), never read.
  int threads = 1;
};

// The time the hosted caches take to fetch `bytes` from host memory alone: their in-place reads at the H2D rate, as the
// old chooser's qsa bytes / rates.link.  The rate price_walk_pass runs a placed fetch at
// (PrefillStepSpeeds::hosted_read_bytes_per_ms) and the price of a pass that places it serially.  0 when the speeds are
// not valid.
inline double hosted_fetch_ms(double bytes, const HardwareSpeeds& speeds) {
  return bytes > 0.0 && speeds.valid() ? bytes / speeds.pcie_h2d_bytes_per_ms : 0.0;
}

// Where one pass's hosted fetch goes on its timeline.
enum class HostedFetchPlacement : uint8_t {
  none,    // nothing fetched: no geometry, no hosted cache, a zero quote, or every row inside the dense prefix
  steps,   // on the steps that read a native selection (HostedFetchAttribution::step_bytes), in place
  serial,  // one block after the pass's walk price (the old rule): no step to place it on (serial_reason)
};

// One pass's hosted fetch placed on its steps.
//
// What is known.  The quote is a prompt row's bytes for every hosted cache together (the backend's qsa_row_bytes sums
// its caches), fetched for each row at or past the manifest's native dense prefix (SessionKvGeometry::
// hosted_fetch_bytes).  The backend fetches a tile's selected groups inside the attention of a layer whose cache is
// hosted, on that step's compute stream, before the attention reads them.  A hosted cache is a QSA layer's: only a
// step that reads by a native selection (ResourceManifest::kv_indexer_of: native, with a dense prefix) can fetch.  A
// step states the rows it runs (pos_begin, rows), so a slice's rows -- and their bytes, the quote being per row -- are
// the slice's own.
//
// What is not known, and the rule for it.  The manifest does not say which native readers' caches are hosted (the
// geometry's homes are per cache, the manifest's steps per visit, and a hosted cache states no object), nor how the
// quote splits between caches (their budgets, heads and stores differ).  Rule: a slice's bytes are split evenly over
// that slice's native readers, in step order, the remainder a byte each to the first ones.  So:
//   - the bytes are exact per slice and in total (sum of step_bytes == bytes == the pass's hosted_fetch_bytes): never
//     counted twice, never moved to another slice's rows;
//   - each byte is read on the compute stream of a step of its own slice, never hidden behind any compute;
//   - between the readers of one slice the split is an assumption.  It moves only how the fetch overlaps or contends
//     with the transfers in flight (pulls share the link, every lane the DDR cap); uncontended, the pass costs
//     exactly its walk price plus bytes / rate whatever the split.
// The pass falls back to `serial` (the old rule: one block after the walk price, contending with nothing) when no
// step reads by a native selection, a reader states no rows (pos_begin < 0 or rows <= 0), or the readers' slices do
// not tile [pos, pos + rows) exactly (pos and rows the pass's; rows <= 0: the readers' own span, which must then be
// contiguous).
struct HostedFetchAttribution {
  HostedFetchPlacement placement = HostedFetchPlacement::none;
  uint64_t bytes = 0;                // the pass's whole fetch, whatever the placement
  std::vector<uint64_t> step_bytes;  // placement steps: one per manifest step, summing to `bytes`; else empty
  int reader_steps = 0;              // steps reading by a native selection with a dense prefix
  int slices = 0;                    // distinct row ranges among them (placement steps)
  std::string serial_reason;         // placement serial: why no step carries the fetch
};
// A device-only reader must neither start the hosted charge early nor share its bytes.
int64_t hosted_sparse_prefix(const interfaces::ResourceManifest& m, const interfaces::SessionKvGeometry& g);
HostedFetchAttribution attribute_hosted_fetch(const interfaces::ResourceManifest& m,
                                              const interfaces::SessionKvGeometry* geometry, int64_t pos,
                                              int64_t rows);

// What PrefillPricing reads of one pass manifest beyond the manifest itself, which that manifest and the pass's
// position and rows alone decide once the request's speeds, step-work estimate and session geometry are fixed: its
// step speeds, its hosted fetch's placement (attribute_hosted_fetch) and its WalkIndex, built by the first quote that
// walks the pass (thread-safe: once).
struct PrefillPassBasis {
  PrefillStepSpeeds speeds;
  HostedFetchAttribution hosted;
  double hosted_serial_ms = 0.0;  // the hosted fetch placed serially: its time after the walk price (else 0)
  const WalkIndex& index(const interfaces::ResourceManifest& m) const;

 private:
  mutable std::once_flag index_once_;
  mutable std::shared_ptr<const WalkIndex> index_;
};

// The bases of one request's pass manifests (PrefillPricingInputs::pass_memo), for every pricing of that request: a
// pass manifest several pricings share (the same object, handed to each) is read once.  Keyed by the manifest object
// and the pass's position and rows.  keep() takes owning pointers only: the memo holds the manifest, so while kept its
// address names no other object (a non-owning pointer, a no-op deleter's, would let a later manifest at the same
// address find this one's basis).  It must not serve two requests (their speeds, estimates or geometry may differ).
// Not thread-safe: pricings are built one at a time; quotes only read the bases they hold.
class PrefillPassMemo {
 public:
  PrefillPassMemo() = default;
  PrefillPassMemo(const PrefillPassMemo&) = delete;
  PrefillPassMemo& operator=(const PrefillPassMemo&) = delete;

  std::shared_ptr<const PrefillPassBasis> find(const interfaces::ResourceManifest* m, const PrefillPass& p) const;
  void keep(std::shared_ptr<const interfaces::ResourceManifest> m, const PrefillPass& p,
            std::shared_ptr<const PrefillPassBasis> basis);

 private:
  struct Key {
    const interfaces::ResourceManifest* manifest;
    int64_t pos;
    int rows;
    bool operator<(const Key& o) const {
      if (manifest != o.manifest) return std::less<const interfaces::ResourceManifest*>()(manifest, o.manifest);
      if (pos != o.pos) return pos < o.pos;
      return rows < o.rows;
    }
  };
  struct Entry {
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    std::shared_ptr<const PrefillPassBasis> basis;
  };
  std::map<Key, Entry> entries_;
};

// A shared budget over the walk() calls quotes read, charged at the call site in pass order: exactly the walks a
// one-thread quote makes.  max_walks = 0 means unlimited (the default everywhere: no walk is ever refused).  take()
// charges one pass's walk: a walk refused by walk() itself still counts, a reused walk (PrefillPricing::quote's
// one-pass reuse) is never charged again, and once walks_used reaches a positive max_walks the next take() refuses
// and latches `exhausted`; a pass the budget refuses is never walked.  A quote on several threads
// (PrefillPricingInputs::threads) may walk a pass before charging it, and up to threads - 1 passes past a refusal
// that stops the quote are walked, never charged.  Exhaustion is sticky and caller-owned: quote() with a budget
// mutates it, so one budget must not be shared across threads (without one, quote() stays const and pure).
struct PrefillWalkBudget {
  size_t max_walks = 0;    // 0 = unlimited
  size_t walks_used = 0;   // walks read under this budget, refused ones included
  bool exhausted = false;  // latched when a take() at the cap refused a walk (the search was truncated there)
  bool take() {
    if (max_walks != 0 && walks_used >= max_walks) {
      exhausted = true;
      return false;
    }
    ++walks_used;
    return true;
  }
  bool spent() const { return max_walks != 0 && walks_used >= max_walks; }
};

// What candidates are compared by, in residency_solver's better_plan order.
struct PrefillQuoteKeys {
  double total_ms = 0.0;           // move-in + every pass + the return home
  uint64_t traffic_bytes = 0;      // H2D + D2H + staged bytes, the move-in's H2D and D2H included (a sum)
  uint64_t private_ram_bytes = 0;  // host_peak + private_pageable (the largest pass's)
  uint64_t held_vram_bytes = 0;    // held peak, else arena peak (the largest pass's)
  uint64_t pinned_peak_bytes = 0;  // host_peak (the largest pass's)
};

// a before b: total_ms first (ties within 1e-9 ms), then traffic, private RAM, held VRAM, pinned peak.  Both must be
// feasible; feasibility is the caller's gate.
bool better_keys(const PrefillQuoteKeys& a, const PrefillQuoteKeys& b);
// The keys of one walked and priced pass (a single-walk candidate's: timing.total_ms and timing.move_in as the solver
// set them), so a one-walk candidate and a quote compare by the same rule.
PrefillQuoteKeys keys_of(const PassTiming& timing, const WalkResult& walk);

// One pass of a quote.
struct PrefillPassPrice {
  PrefillPass pass;
  bool fits = false;               // inside its own shape's budgets (check_hand_plan_fit)
  bool priced = false;             // price_walk_pass priced it (only while every pass before it fit and priced)
  // Its makespan alone (no move-in, no return home), hosted_kv_ms and publish_ms included.
  double pass_ms = 0.0;
  // The publish of its bind before its first step (HardwareSpeeds::pass_publish_price), the resident K/V granules
  // its rows add (mapped by its own bind, by the one it shares, or for the first pass by the plan's own allocation),
  // and whether it shares its prompt's bind (file comment).  The first pass pays its granules alone.
  double publish_ms = 0.0;
  uint64_t publish_granules = 0;
  bool shares_bind = false;
  // Its hosted caches' fetch (PrefillPricingInputs::kv_geometry): on its steps, their busy time on the in-place lane
  // (inside the walk price's makespan, contended or not); placed serially, the block added after it.
  double hosted_kv_ms = 0.0;
  uint64_t hosted_bytes = 0;
  HostedFetchPlacement hosted_placement = HostedFetchPlacement::none;
  uint64_t device_need_bytes = 0;  // what check_hand_plan_fit compares with the device budget
  uint64_t held_vram_bytes = 0;    // the key's held VRAM
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t traffic_bytes = 0;      // its H2D + D2H + staged bytes (0 when not priced)
};

// The first pass as its bind would take it.
struct PrefillFirstPass {
  PrefillPass pass;
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  PassProjection projection;  // projection.wp: the walk plan bound for the pass; where its decisions came from
  WalkResult walk;            // its walk (empty when reused_walk: the caller's walk is it)
  bool reused_walk = false;
};

struct PrefillQuote {
  bool valid = false;     // every pass projected and walked: the peaks below are whole (budget repair reads them)
  bool feasible = false;  // valid, every pass inside its own budgets, and every pass priced
  std::string error;      // why not
  // The first refusal in pass order: vram, pinned or ram (a pass over that budget: need and budget), or other (a
  // projection, walk or price refused, the pricing itself unusable, or a callback that threw or answered nothing).
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  // The walk() calls this quote read in pass order (a one-thread quote's walks), settled at each call site on every
  // return (refused quotes included): a walk refused by walk() counts, a pass refused before its walk (projection,
  // depth) does not, and a reused source walk is never counted here (the caller already made it), nor is a pass
  // walked on another thread past a refusal that stopped the quote (threads - 1 at most).  budget_exhausted: a
  // PrefillWalkBudget refused a pass walk and the quote stopped mid-way; its peaks are then partial (valid/feasible
  // stay false).
  size_t walks_evaluated = 0;
  bool budget_exhausted = false;
  int fail_pass = -1;
  uint64_t fail_need_bytes = 0;
  uint64_t fail_budget_bytes = 0;
  // Each budget alone over every walked pass (each pass against its own shape's budget).
  bool device_fits = true;
  bool pinned_fits = true;
  bool ram_fits = true;

  // Peaks: the largest pass's (max over passes), on every valid quote.
  uint64_t device_need_bytes = 0;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;  // max over passes of that pass's host_peak + private_pageable
  uint64_t pageable_bytes = 0;
  uint64_t stage_ring_bytes = 0;

  // Flows and times: added over passes (sum).  Set on feasible quotes only.
  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t stage_bytes = 0;
  uint64_t host_read_bytes = 0;
  double pass_ms = 0.0;              // the passes one after another (each its makespan, in-pass VMM inside)
  double publish_ms = 0.0;           // part of pass_ms: the passes' publishes, summed
  double hosted_kv_ms = 0.0;         // part of pass_ms (and of keys.total_ms): the hosted caches' fetches, summed
  uint64_t hosted_bytes = 0;         // what they fetch, summed (never in traffic_bytes: the same for every candidate)
  double hosted_serial_ms = 0.0;     // of hosted_kv_ms: the passes that placed it serially (no reader step)
  double compute_ms = 0.0;           // parts of pass_ms, summed for telemetry
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;
  // Once.  Set on feasible quotes only.
  MoveInCost move_in;                // into the first pass (move_in.ms is part of total_ms); zero when unpriced
  double decode_copy_back_ms = 0.0;  // after the last pass, when decode resumes
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double home_ms() const { return decode_copy_back_ms + kv_reload_ms + transition_vmm_ms; }

  // keys.total_ms = every pass but the last's pass_ms + the last's ttft + move_in.ms + the last's serially placed
  // hosted fetch and its publish (a one-pass candidate's keys_of and its publish, to the bit without a serial fetch).
  // A fetch placed on the last pass's steps is inside its ttft already.
  PrefillQuoteKeys keys;
  std::vector<PrefillPassPrice> passes;
  PrefillFirstPass first;  // set once the first pass is walked
  // The deepest pull_ahead legal for every segment this quote priced: the source segment's bound when the source
  // carries a walk plan over a known manifest, and every actual pass's own bound, the minimum over all of them.
  // Complete (>= 1) on a valid quote, which walked every pass; on a refused quote it covers the source and the
  // passes reached before the refusal (0 when none was reached) and must not drive a search. A depth search on a
  // feasible winner reads it instead of re-deriving a bound from the source manifest alone (a short tail may
  // admit less than the source).
  int pull_ahead_limit = 0;
};

class PrefillPricing {
 public:
  // Reads everything a quote needs; any refusal or throw leaves ok() false and every quote refused.
  explicit PrefillPricing(const PrefillPricingInputs& in);

  bool ok() const { return ok_; }
  const std::string& error() const { return error_; }

  // The quote of `src`'s decisions over every pass.  `walked`, `walked_with`: see the file comment (else ignored).
  // A pull_ahead outside [1, max(1, steps)] for the source manifest (when known) or for a pass's own manifest is
  // refused (valid false, fail_kind other, the error naming that segment): the bound pass runs under exactly that
  // bound (paged_runtime.cpp's load_plan and step_executor.cpp's start_pass).  With `budget`, each pass walk is
  // charged to it at the call site (a reused source walk is not charged again); a refusal stops the quote at once
  // (walks_evaluated counts the walks actually made, feasible stays false, the peaks gathered so far are partial).
  PrefillQuote quote(const WalkSource& src, const WalkResult* walked = nullptr,
                     const WalkOptions* walked_with = nullptr, PrefillWalkBudget* budget = nullptr) const;

  // The deepest pull_ahead every actual pass admits: the minimum over the passes of max(1, that pass's step count).
  // 1 when there is no pass (a refused pricing: every quote is refused anyway). A caller searching ring depths
  // takes the minimum of this and its own source manifest's max(1, steps) and searches no deeper.
  int max_pull_ahead() const;

  const WalkOptions& walk_options() const { return wopt_; }  // pass_walk_options(contract)
  int passes() const { return int(passes_.size()); }
  const PrefillPass& pass(int k) const { return passes_[size_t(k)].pass; }
  const std::shared_ptr<const interfaces::ResourceManifest>& manifest(int k) const {
    return passes_[size_t(k)].manifest;
  }
  const PrefillBudgets& budgets(int k) const { return passes_[size_t(k)].budgets; }

 private:
  struct PassFacts {
    PrefillPass pass;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    PrefillBudgets budgets;
    // `manifest`'s step speeds, hosted fetch and WalkIndex.  The hosted fetch: on its steps (speeds.hosted_read_bytes,
    // priced inside the walk), or serial: then hosted_serial_ms, the same for every candidate (no object moves it), is
    // added after the walk price.  Shared (PrefillPassMemo), so PassFacts / PrefillPricing stay copyable and movable.
    std::shared_ptr<const PrefillPassBasis> basis;
    ProjectionIndexMap from_source;  // source_manifest_ -> this pass's manifest (built only with a source manifest)
  };
  struct PassQuote;  // one pass's part of a quote, computed apart (prefill_pricing.cpp)
  void build(const PrefillPricingInputs& in);
  bool refuse(std::string why);
  PassQuote quote_pass(size_t k, const WalkSource& src, const WalkResult* walked, const WalkOptions* walked_with,
                       bool may_walk) const;

  bool ok_ = false;
  int threads_ = 1;
  std::string error_;
  std::vector<PassFacts> passes_;
  std::shared_ptr<const interfaces::ResourceManifest> source_manifest_;  // held: its address keys from_source
  WalkOptions wopt_;
  HostTierFacts facts_;
  std::vector<uint8_t> decode_resident_;  // per object of the last pass's manifest; empty: no return home
  uint64_t decode_held_peak_bytes_ = 0;
  PassPublishPrice publish_;               // HardwareSpeeds::pass_publish_price
  int width_ = 0;                          // the split's width: its passes of it may share a bind
  bool first_binds_planned_shape_ = false;  // PrefillPassSplit::first_binds_planned_shape: the second pass binds again
  bool price_move_in_ = false;
  std::vector<uint8_t> move_in_source_;    // per object of the first pass's manifest
  std::vector<uint8_t> must_be_resident_;  // idem (empty: none)
  MoveInCost move_in_outside_;
  uint64_t move_in_granule_bytes_ = 0;
};

}  // namespace flyx::plan
