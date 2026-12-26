// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill candidate pricing over a work's passes: definitions. See prefill_pricing.h.
#include "core/plan/prefill_pricing.h"
#include "core/plan/walk_index.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <thread>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::SessionKvGeometry;

constexpr double kMsEps = 1e-9;  // better_plan's tie band

uint64_t private_ram_of(const WalkResult& w) { return w.host_peak_bytes + w.private_pageable_bytes; }

// The publish granules of the K/V a pass's walk plan keeps resident (committed: the positions its steps touch), what
// its own bind maps of them.
uint64_t resident_kv_granules(const WalkIndex& index, const WalkPlan& wp) {
  constexpr uint64_t g = HardwareSpeeds::publish_granule_bytes;
  uint64_t n = 0;
  for (const auto& o : index.manifest().objects) {
    const size_t id = size_t(o.id);
    const bool kv = o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft;
    if (!kv || o.bytes == 0 || id >= wp.keep.size() || wp.keep[id] != Keep::resident) continue;
    n += (index.committed_bytes(id, g) + g - 1) / g;
  }
  return n;
}

bool same_shape(const HandPlanShape& a, const HandPlanShape& b) {
  return a.rows == b.rows && a.order == b.order && a.sub_rows == b.sub_rows && a.pass_rows == b.pass_rows;
}

// Two option sets walk every plan alike (`detail` only adds the live lists).
bool same_walk_options(const WalkOptions& a, const WalkOptions& b) {
  const bool same_vmm =
      a.vmm.has_value() == b.vmm.has_value() &&
      (!a.vmm || (a.vmm->granule_bytes == b.vmm->granule_bytes && a.vmm->map_ms_per_granule == b.vmm->map_ms_per_granule &&
                  a.vmm->unmap_ms_per_granule == b.vmm->unmap_ms_per_granule &&
                  a.vmm->access_ms_per_granule == b.vmm->access_ms_per_granule));
  return same_vmm && a.stream_arena_kind_mask == b.stream_arena_kind_mask &&
         a.include_workspace_in_arena == b.include_workspace_in_arena &&
         a.include_lent_in_arena == b.include_lent_in_arena && a.held_granule_bytes == b.held_granule_bytes &&
         a.exclude_decode_lent_rows == b.exclude_decode_lent_rows &&
         a.pack_resident_weights_in_pool == b.pack_resident_weights_in_pool &&
         a.stage_bw_bytes_per_ms == b.stage_bw_bytes_per_ms &&
         a.carried_prefill_bytes == b.carried_prefill_bytes && a.stage_ring_floor_bytes == b.stage_ring_floor_bytes;
}

std::string pass_name(const PrefillPass& p) {
  return "pass " + std::to_string(p.index) + " [" + std::to_string(p.pos) + ", " + std::to_string(p.end()) + ")";
}

// The deepest pull_ahead a manifest of this many steps admits, the bound the paged runtime enforces per actual
// pass (load_plan and StepExecutor::start_pass): at least 1, at most the step count.
int pull_ahead_limit(const ResourceManifest& m) { return std::max(1, int(m.steps.size())); }

std::string pull_ahead_refusal(int pull_ahead, const ResourceManifest& m) {
  return "pull_ahead " + std::to_string(pull_ahead) + " is outside [1, " + std::to_string(pull_ahead_limit(m)) +
         "] for " + std::to_string(m.steps.size()) + " steps";
}

PrefillQuote refused(PrefillQuote q, int pass, std::string why) {
  q.valid = false;
  q.feasible = false;
  q.fail_kind = ResidencyFailKind::other;
  q.fail_pass = pass;
  q.error = std::move(why);
  return q;
}

// Runs task(0) .. task(n - 1), each once, on up to `threads` threads (the caller's among them), and returns when all
// are done.  A helper that cannot be started (no thread, or no memory for its state) leaves its share to the others.
// `task` must not throw.
template <class Task>
void run_tasks(size_t n, int threads, const Task& task) {
  const size_t workers = std::min(n, size_t(std::max(threads, 1)));
  if (workers <= 1) {
    for (size_t i = 0; i < n; ++i) task(i);
    return;
  }
  std::atomic<size_t> next{0};
  const auto drain = [&] {
    for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) task(i);
  };
  std::vector<std::thread> helpers;
  helpers.reserve(workers - 1);
  for (size_t w = 1; w < workers; ++w) {
    try {
      helpers.emplace_back(drain);
    } catch (...) {
      break;
    }
  }
  drain();
  for (std::thread& t : helpers) t.join();
}

// The sums a feasible quote publishes, gathered aside so a refused one publishes none.
struct Sums {
  uint64_t h2d = 0, d2h = 0, stage = 0, host_read = 0, hosted_bytes = 0;
  double pass_ms = 0.0, compute_ms = 0.0, exposed_ms = 0.0, vmm_ms = 0.0;
  double before_last_ms = 0.0;  // the pass_ms of every pass but the last
  double hosted_ms = 0.0;       // every pass's hosted_kv_ms (inside pass_ms)
  double hosted_serial_ms = 0.0;     // every pass's serially placed fetch (inside hosted_ms)
  double last_hosted_serial_ms = 0.0;  // the last pass's (not in its ttft; added to the total after it)
  double publish_ms = 0.0;             // every later pass's publish (inside pass_ms)
  double last_publish_ms = 0.0;        // the last pass's (not in its ttft; added to the total after it)
};

// A step that may fetch from a hosted cache: a layer step reading by a native selection with a dense prefix (only
// such a step's cache can be hosted: KvHome::hosted_qsa is a QSA cache's).  A low-bit (Strata) selection never is.
bool reads_hosted_selection(const ResourceManifest& m, const ResourceStep& st, const SessionKvGeometry& g) {
  if (st.kind != interfaces::StepKind::layer) return false;
  if (st.indexed_cache >= 0 && (size_t(st.indexed_cache) >= g.cache_home.size() ||
                              g.cache_home[size_t(st.indexed_cache)] != interfaces::KvHome::hosted_qsa))
    return false;
  const interfaces::KvIndexerSpec* spec = m.kv_indexer_of(st);
  return spec && spec->native && spec->sparse_from_tokens() > 0;
}

// The quote's bytes for rows [pos, pos + rows): an integer (a per-row quote times whole rows), carried exactly by the
// double hosted_fetch_bytes computes below 2^53.
uint64_t fetch_bytes(const SessionKvGeometry& g, int64_t dense_prefix, int64_t pos, int64_t rows) {
  const double b = g.hosted_fetch_bytes(dense_prefix, pos, rows, /*decode=*/false);
  return b > 0.0 ? uint64_t(std::llround(b)) : 0;
}

}  // namespace

int64_t hosted_sparse_prefix(const ResourceManifest& m, const SessionKvGeometry& g) {
  if (!g.has_hosted_cache()) return 0;
  int64_t first = 0;
  for (const auto& st : m.steps) {
    if (!reads_hosted_selection(m, st, g)) continue;
    const int64_t f = m.kv_indexer_of(st)->sparse_from_tokens();
    if (!first || f < first) first = f;
  }
  return first ? first : m.native_sparse_from_tokens();
}

HostedFetchAttribution attribute_hosted_fetch(const ResourceManifest& m, const SessionKvGeometry* g, int64_t pos,
                                              int64_t rows) {
  HostedFetchAttribution a;
  if (!g || !g->has_hosted_cache() || g->hosted_prompt_row_bytes == 0) return a;
  const int64_t prefix = hosted_sparse_prefix(m, *g);

  // The readers and their slices (distinct row ranges, in first-step order).
  struct Slice {
    int64_t pos = 0;
    int64_t rows = 0;
    std::vector<int> steps;
  };
  std::vector<Slice> slices;
  std::string why;
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const ResourceStep& st = m.steps[s];
    if (!reads_hosted_selection(m, st, *g)) continue;
    ++a.reader_steps;
    if (st.pos_begin < 0 || st.rows <= 0) {
      if (why.empty()) why = "reader step " + std::to_string(s) + " states no rows";
      continue;
    }
    auto it = std::find_if(slices.begin(), slices.end(),
                           [&](const Slice& x) { return x.pos == st.pos_begin && x.rows == int64_t(st.rows); });
    if (it == slices.end()) {
      slices.push_back(Slice{st.pos_begin, int64_t(st.rows), {}});
      it = slices.end() - 1;
    }
    it->steps.push_back(int(s));
  }
  if (a.reader_steps == 0) why = "no step reads by a native selection";

  // The slices must tile the pass: sorted by position, each starting where the previous ended.
  int64_t begin = pos, end = pos + rows;
  if (why.empty()) {
    std::vector<const Slice*> order;
    for (const Slice& x : slices) order.push_back(&x);
    std::sort(order.begin(), order.end(), [](const Slice* x, const Slice* y) { return x->pos < y->pos; });
    if (rows <= 0) {
      begin = order.front()->pos;
      end = order.back()->pos + order.back()->rows;
    }
    // Every slice starts where the previous one ended (so none overlaps another), from the pass's first row to its end.
    int64_t at = begin;
    bool tiles = true;
    for (const Slice* x : order) {
      tiles = tiles && x->pos == at;
      at = x->pos + x->rows;
    }
    if (!tiles || at != end) {
      why = "the readers' rows do not tile [" + std::to_string(begin) + ", " + std::to_string(end) + ")";
    }
  }

  if (!why.empty()) {
    // No step carries it: the whole pass's fetch, one serial block.
    a.bytes = rows > 0 ? fetch_bytes(*g, prefix, pos, rows) : 0;
    if (a.bytes == 0) return a;  // nothing fetched: nothing to place
    a.placement = HostedFetchPlacement::serial;
    a.serial_reason = std::move(why);
    return a;
  }

  a.step_bytes.assign(m.steps.size(), 0);
  for (const Slice& x : slices) {
    const uint64_t b = fetch_bytes(*g, prefix, x.pos, x.rows);
    a.bytes += b;
    const uint64_t k = uint64_t(x.steps.size());
    const uint64_t each = b / k, extra = b % k;
    for (uint64_t i = 0; i < k; ++i) a.step_bytes[size_t(x.steps[size_t(i)])] = each + (i < extra ? 1 : 0);
  }
  a.slices = int(slices.size());
  if (a.bytes == 0) {  // every row inside the dense prefix
    a.step_bytes.clear();
    a.slices = 0;
    return a;
  }
  a.placement = HostedFetchPlacement::steps;
  return a;
}

const WalkIndex& PrefillPassBasis::index(const ResourceManifest& m) const {
  std::call_once(index_once_, [&] { index_ = std::make_shared<const WalkIndex>(m); });
  return *index_;
}

std::shared_ptr<const PrefillPassBasis> PrefillPassMemo::find(const ResourceManifest* m, const PrefillPass& p) const {
  const auto it = entries_.find(Key{m, p.pos, p.rows});
  return it == entries_.end() ? nullptr : it->second.basis;
}

void PrefillPassMemo::keep(std::shared_ptr<const ResourceManifest> m, const PrefillPass& p,
                           std::shared_ptr<const PrefillPassBasis> basis) {
  const Key key{m.get(), p.pos, p.rows};
  entries_.insert_or_assign(key, Entry{std::move(m), std::move(basis)});
}

bool better_keys(const PrefillQuoteKeys& a, const PrefillQuoteKeys& b) {
  if (a.total_ms + kMsEps < b.total_ms) return true;
  if (b.total_ms + kMsEps < a.total_ms) return false;
  if (a.traffic_bytes != b.traffic_bytes) return a.traffic_bytes < b.traffic_bytes;
  if (a.private_ram_bytes != b.private_ram_bytes) return a.private_ram_bytes < b.private_ram_bytes;
  if (a.held_vram_bytes != b.held_vram_bytes) return a.held_vram_bytes < b.held_vram_bytes;
  return a.pinned_peak_bytes < b.pinned_peak_bytes;
}

PrefillQuoteKeys keys_of(const PassTiming& t, const WalkResult& w) {
  PrefillQuoteKeys k;
  k.total_ms = t.total_ms;
  k.traffic_bytes = w.h2d_total + w.d2h_total + t.stage_bytes_total + t.move_in.h2d_pinned_bytes +
                    t.move_in.h2d_pageable_bytes + t.move_in.d2h_bytes + t.move_in.d2h_pageable_bytes;
  k.private_ram_bytes = private_ram_of(w);
  k.held_vram_bytes = walk_held_vram(w);
  k.pinned_peak_bytes = w.host_peak_bytes;
  return k;
}

PrefillPricing::PrefillPricing(const PrefillPricingInputs& in) {
  try {
    build(in);
  } catch (const std::exception& e) {
    refuse(std::string("a pricing input threw: ") + e.what());
  } catch (...) {
    refuse("a pricing input threw");
  }
}

bool PrefillPricing::refuse(std::string why) {
  ok_ = false;
  error_ = std::move(why);
  passes_.clear();
  return false;
}

void PrefillPricing::build(const PrefillPricingInputs& in) {
  if (!in.split || in.split->passes() <= 0) return (void)refuse("no pass split");
  if (!in.pass_manifest) return (void)refuse("no pass manifest builder");
  if (!in.speeds || !in.speeds->valid()) return (void)refuse("HardwareSpeeds not measured");
  if (in.contract.phase != 0) return (void)refuse("prices prefill passes only (walk contract phase 0)");
  wopt_ = pass_walk_options(in.contract);
  facts_ = in.facts;
  decode_held_peak_bytes_ = in.decode_held_peak_bytes;
  threads_ = std::max(in.threads, 1);
  publish_ = in.speeds->pass_publish_price();
  width_ = in.split->width();
  first_binds_planned_shape_ = in.split->first_binds_planned_shape();

  // Budgets once a distinct pass shape: a long prompt's passes come in a few widths.
  std::vector<std::pair<HandPlanShape, PrefillBudgets>> shape_budgets;
  passes_.reserve(size_t(in.split->passes()));
  PrefillPassCursor at = in.split->start();
  PrefillPass p;
  while (in.split->next(&at, &p)) {
    PassFacts pf;
    pf.pass = p;
    pf.manifest = in.pass_manifest(p);
    if (!pf.manifest) {
      return (void)refuse(pass_name(p) + " has no manifest");
    }
    // A refused manifest states no objects or steps, and nothing is priced from one -- including one that
    // unexpectedly carries data. Name the pass and keep the model's/backend's reason verbatim.
    if (!pf.manifest->refusal.empty()) {
      return (void)refuse(pass_name(p) + ": manifest refused: " + pf.manifest->refusal);
    }
    if (pf.manifest->objects.empty() || pf.manifest->steps.empty()) {
      return (void)refuse(pass_name(p) + " has no manifest");
    }
    const ResourceManifest& m = *pf.manifest;
    pf.basis = in.pass_memo ? in.pass_memo->find(&m, p) : nullptr;
    if (!pf.basis) {
      auto basis = std::make_shared<PrefillPassBasis>();
      StepWorkEstimateFn work;
      if (in.estimate_step_work) {
        work = [&](int step, int rows, int64_t ctx) { return in.estimate_step_work(m, step, rows, ctx); };
      }
      std::string why;
      if (!build_step_speeds_from_hardware(m, *in.speeds, work, &basis->speeds, &why)) {
        return (void)refuse(pass_name(p) + ": " + why);
      }
      // The pass's hosted fetch on its own timeline (attribute_hosted_fetch): on its reader steps as in-place reads at
      // the rate hosted_fetch_ms prices, else one serial block after its walk price.
      basis->hosted = attribute_hosted_fetch(m, in.kv_geometry.get(), p.pos, p.rows);
      if (basis->hosted.placement == HostedFetchPlacement::steps) {
        basis->speeds.hosted_read_bytes = basis->hosted.step_bytes;
        basis->speeds.hosted_read_bytes_per_ms = in.speeds->pcie_h2d_bytes_per_ms;
      } else if (basis->hosted.placement == HostedFetchPlacement::serial) {
        basis->hosted_serial_ms = hosted_fetch_ms(double(basis->hosted.bytes), *in.speeds);
      }
      pf.basis = std::move(basis);
      if (in.pass_memo) in.pass_memo->keep(pf.manifest, p, pf.basis);
    }
    const HandPlanShape shape = prefill_pass_shape(p);
    const auto known = std::find_if(shape_budgets.begin(), shape_budgets.end(),
                                    [&](const auto& e) { return same_shape(e.first, shape); });
    if (known != shape_budgets.end()) {
      pf.budgets = known->second;
    } else {
      if (in.budget_for_shape) {
        const std::optional<PrefillBudgets> b = in.budget_for_shape(shape);
        if (!b) return (void)refuse(pass_name(p) + ": its shape has no budget");
        pf.budgets = *b;
      } else {
        pf.budgets = in.budgets;
      }
      shape_budgets.emplace_back(shape, pf.budgets);
    }
    passes_.push_back(std::move(pf));
  }
  if (int(passes_.size()) != in.split->passes() || !passes_.back().pass.last) {
    return (void)refuse("the split's passes do not reach the prompt's end");
  }
  wopt_.carried_prefill_bytes = passes_.front().budgets.carried_prefill_bytes;

  // Each pass's index map from the candidates' manifest, once: every quote of a candidate planned on it reuses them.
  if (in.source_manifest) {
    source_manifest_ = in.source_manifest;
    for (PassFacts& pf : passes_) pf.from_source = build_projection_index_map(source_manifest_.get(), *pf.manifest);
  }

  // The decode layout by stable key on the last pass's manifest.
  if (in.decode_resident_keys && !in.decode_resident_keys->empty()) {
    const ResourceManifest& last = *passes_.back().manifest;
    decode_resident_.assign(last.objects.size(), 0);
    for (size_t i = 0; i < last.objects.size(); ++i) {
      const auto key = decode_placement_key(last.objects[i], in.decode_placement_session);
      decode_resident_[i] = in.decode_resident_keys->count(key) != 0;
    }
  }

  // The move-in's sources on the first pass's manifest.
  if (in.move_in_source) {
    const ResourceManifest& first = *passes_.front().manifest;
    const size_t n = first.objects.size();
    move_in_source_ = in.move_in_source(first);
    if (move_in_source_.size() != n) return (void)refuse("move-in source codes not sized for the first pass");
    if (in.must_be_resident) {
      must_be_resident_ = in.must_be_resident(first);
      if (!must_be_resident_.empty() && must_be_resident_.size() != n) {
        return (void)refuse("must-be-resident mask not sized for the first pass");
      }
    }
    if (in.move_in_outside) move_in_outside_ = in.move_in_outside(first);
    price_move_in_ = true;
  }
  move_in_granule_bytes_ = move_in_granule_bytes(passes_.front().basis->speeds.vmm, wopt_.held_granule_bytes);
  ok_ = true;
}

int PrefillPricing::max_pull_ahead() const {
  int limit = 1;
  for (size_t k = 0; k < passes_.size(); ++k) {
    const int pa = pull_ahead_limit(*passes_[k].manifest);
    limit = k == 0 ? pa : std::min(limit, pa);
  }
  return limit;
}

// One pass's part of a quote, computed apart from the others (quote_pass): everything that pass alone decides, as
// far as it gets on its own.  quote() reads it in pass order and decides what of it counts.
struct PrefillPricing::PassQuote {
  // Where the pass stopped on its own: its manifest refused; its projection, or its depth against its own steps,
  // refused; its walk refused; or not walked, as the walk budget refuses it before its walk.
  enum class Stop : uint8_t { none, manifest, projection, walk, unwalked };
  // Where computing it threw: before its walk would be charged, in the walk, its fit, its misfit's reason, its price
  // or its move-in.
  enum class Stage : uint8_t { before_walk, walk, fit, misfit, price, move_in };
  Stop stop = Stop::none;
  std::string why;   // a stop's reason, the pass named
  int limit = 0;     // the deepest pull_ahead its own steps admit
  PassProjection proj;
  bool reuse = false;  // the caller's walk stands for it
  WalkResult own;      // its own walk (none when reused)
  PrefillPassPrice pp;  // its peaks and fit; the priced fields are quote()'s to set
  bool dev_ok = true, pin_ok = true, ram_ok = true;
  std::string misfit;  // !pp.fits: check_hand_plan_fit's reason, the pass named
  PassTiming timing;   // its price, made when it fits (quote() reads it only while every pass before it fit and priced)
  MoveInCost move_in;  // pass 0 with price_move_in_: the move from the bound layout, made when it priced
  // Made when it priced: the publish granules of the K/V its walk plan keeps resident and, of several passes, whether
  // that plan keeps every K/V and state object on the device (a shared bind's condition).  quote() prices its publish
  // from them and the pass before's granules.
  uint64_t kv_granules = 0;
  bool keeps_state = false;
  std::exception_ptr thrown;
  Stage thrown_at = Stage::before_walk;
};

PrefillPricing::PassQuote PrefillPricing::quote_pass(size_t k, const WalkSource& src, const WalkResult* walked,
                                                     const WalkOptions* walked_with, bool may_walk) const {
  PassQuote r;
  const PassFacts& pf = passes_[k];
  const ResourceManifest& m = *pf.manifest;
  PassQuote::Stage stage = PassQuote::Stage::before_walk;
  try {
    if (!m.refusal.empty()) {
      r.stop = PassQuote::Stop::manifest;
      r.why = pass_name(pf.pass) + ": manifest refused: " + m.refusal;
      return r;
    }
    r.limit = pull_ahead_limit(m);
    r.proj = src.manifest && src.manifest == source_manifest_.get()
                 ? project_by_index_map(src, m, pf.from_source, /*target_kv_indexed=*/false, facts_)
                 : project_pass_walk_plan(src, m, /*target_kv_indexed=*/false, facts_);
    if (!r.proj.ok) {
      r.stop = PassQuote::Stop::projection;
      r.why = pass_name(pf.pass) + ": " + r.proj.error;
      return r;
    }
    // This pass's own depth against this pass's own steps (a narrowed tail may be pass-major with fewer steps than a
    // long pass): the first pass that cannot run this depth refuses the quote, naming that pass.
    if (r.proj.wp.pull_ahead < 1 || r.proj.wp.pull_ahead > r.limit) {
      r.stop = PassQuote::Stop::projection;
      r.why = pass_name(pf.pass) + ": " + pull_ahead_refusal(r.proj.wp.pull_ahead, m);
      return r;
    }
    WalkOptions pass_wopt = wopt_;
    pass_wopt.carried_prefill_bytes = pf.budgets.carried_prefill_bytes;
    r.reuse = passes_.size() == 1 && walked && walked_with && walked->valid && src.manifest == &m &&
              r.proj.same_as_source && same_walk_options(*walked_with, pass_wopt);
    if (!r.reuse) {
      if (!may_walk) {
        r.stop = PassQuote::Stop::unwalked;
        return r;
      }
      stage = PassQuote::Stage::walk;
      r.own = walk(pf.basis->index(m), r.proj.wp, pass_wopt);
    }
    const WalkResult& wr = r.reuse ? *walked : r.own;
    if (!wr.valid) {
      r.stop = PassQuote::Stop::walk;
      r.why = pass_name(pf.pass) + ": walk refused: " + (wr.error ? wr.error : "?");
      return r;
    }

    // The three peaks against this pass's own budgets.
    stage = PassQuote::Stage::fit;
    PrefillPassPrice& pp = r.pp;
    pp.pass = pf.pass;
    pp.device_need_bytes = walk_pool_need(wr);  // what check_hand_plan_fit compares with the device budget
    pp.held_vram_bytes = walk_held_vram(wr);
    pp.pinned_peak_bytes = wr.host_peak_bytes;
    pp.private_ram_bytes = private_ram_of(wr);
    pp.fits = check_hand_plan_fit(wr, m, pf.budgets, nullptr);
    const PrefillBudgets& b = pf.budgets;
    r.dev_ok = b.device_bytes == 0 || pp.device_need_bytes <= b.device_bytes;
    r.pin_ok = b.pinned_cap().holds(pp.pinned_peak_bytes);
    r.ram_ok = b.ram_bytes == 0 || pp.private_ram_bytes <= b.ram_bytes;
    if (!pp.fits) {
      stage = PassQuote::Stage::misfit;
      std::string why;
      check_hand_plan_fit(wr, m, b, &why);
      r.misfit = pass_name(pf.pass) + ": " + why;
      return r;  // never priced: the passes run one after another, each behind the previous one's end
    }

    stage = PassQuote::Stage::price;
    const bool last = k + 1 == passes_.size();
    DecodeTransitionContext home;
    home.decode_resident_in_other_phase = decode_resident_;
    home.decode_held_peak_bytes = decode_held_peak_bytes_;
    home.held_granule_bytes = wopt_.held_granule_bytes;
    home.pack_resident_weights_in_pool = wopt_.pack_resident_weights_in_pool;
    r.timing =
        price_walk_pass(m, r.proj.wp, wr, pf.basis->speeds, last && !decode_resident_.empty() ? &home : nullptr);
    if (r.timing.valid) {
      r.kv_granules = resident_kv_granules(pf.basis->index(m), r.proj.wp);
      if (passes_.size() > 1) r.keeps_state = keeps_state_on_device(m, r.proj.wp);
    }
    if (r.timing.valid && k == 0 && price_move_in_) {
      stage = PassQuote::Stage::move_in;
      r.move_in = count_move_in(m, r.proj.wp, move_in_source_, must_be_resident_, move_in_outside_,
                                move_in_granule_bytes_, wopt_.pack_resident_weights_in_pool);
      r.move_in.stage_ring_alloc_bytes = walk_stage_ring_alloc_bytes(wr);  // as the one-walk eval prices it, bit for bit
      r.move_in.ms = price_move_in_ms(r.move_in, pf.basis->speeds);
    }
  } catch (...) {
    r.thrown = std::current_exception();
    r.thrown_at = stage;
  }
  return r;
}

PrefillQuote PrefillPricing::quote(const WalkSource& src, const WalkResult* walked,
                                   const WalkOptions* walked_with, PrefillWalkBudget* budget) const {
  PrefillQuote q;
  if (!ok_) return refused(std::move(q), -1, "prefill pricing: " + error_);
  // A refused source manifest prices nothing, data or none: refuse this candidate before any projection or walk,
  // keeping its reason (the passes' own shapes may still price other sources).
  if (src.manifest && !src.manifest->refusal.empty()) {
    return refused(std::move(q), -1, "source: manifest refused: " + src.manifest->refusal);
  }
  // The source segment, when the source manifest is known: its depth (the depth every projection carries, a
  // manual plan's own depth being priced per pass below) must be legal for the source's steps as well as for
  // every pass's, so the searched bound is the minimum over the source and each actual pass.
  if (src.manifest && src.walk_plan) {
    const int pa = src.walk_plan->pull_ahead;
    const int src_limit = pull_ahead_limit(*src.manifest);
    q.pull_ahead_limit = src_limit;
    if (pa < 1 || pa > src_limit) {
      return refused(std::move(q), -1, "source: " + pull_ahead_refusal(pa, *src.manifest));
    }
  }
  q.passes.reserve(passes_.size());
  Sums sum;
  PassTiming last_timing;
  bool priced_all = true;  // every pass so far fit and was priced
  uint64_t kv_granules_before = 0;  // the resident K/V granules of the pass before
  // The walks `budget` still allows.  Every pass read charges one in pass order (a reused walk, never charged, is a
  // one-pass split's only pass), so a pass from this index on is never walked: its charge refuses first.
  const size_t walk_room = budget && budget->max_walks != 0
                               ? (budget->walks_used < budget->max_walks ? budget->max_walks - budget->walks_used : 0)
                               : passes_.size();

  // The passes are computed apart, threads_ at a time, then read in pass order as one thread would read them: a pass
  // is charged to the budget, stops the quote, adds its peaks or its price exactly where it would.  What a pass threw
  // is thrown where computing it in that order would have thrown.
  const size_t batch = size_t(threads_);
  std::vector<PassQuote> computed;
  for (size_t begin = 0; begin < passes_.size(); begin += batch) {
    const size_t end = std::min(passes_.size(), begin + batch);
    computed.clear();
    computed.resize(end - begin);
    run_tasks(end - begin, threads_, [&](size_t i) {
      computed[i] = quote_pass(begin + i, src, walked, walked_with, begin + i < walk_room);
    });
    for (size_t k = begin; k < end; ++k) {
      PassQuote& r = computed[k - begin];
      const PassFacts& pf = passes_[k];
      const auto rethrow_at = [&r](PassQuote::Stage stage) {
        if (r.thrown && r.thrown_at == stage) std::rethrow_exception(r.thrown);
      };
      rethrow_at(PassQuote::Stage::before_walk);
      if (r.stop == PassQuote::Stop::manifest) return refused(std::move(q), int(k), std::move(r.why));
      // This pass's own bound joins the quote's common bound here, before any refusal below can stop the quote.
      q.pull_ahead_limit = q.pull_ahead_limit == 0 ? r.limit : std::min(q.pull_ahead_limit, r.limit);
      if (r.stop == PassQuote::Stop::projection) return refused(std::move(q), int(k), std::move(r.why));
      if (!r.reuse) {
        // Charge before the walk, at the call site: a walk() that refuses still counts (its cost was paid), and at
        // the cap the walk is not made at all and the quote stops here, partial (never feasible, peaks gathered so
        // far are not whole).  A reused source walk was charged by its maker and is not charged again.
        if (budget && !budget->take()) {
          PrefillQuote stopped = refused(std::move(q), int(k),
                                         pass_name(pf.pass) + ": walk budget exhausted at " +
                                             std::to_string(budget->max_walks) + " walks");
          stopped.budget_exhausted = true;
          return stopped;
        }
        ++q.walks_evaluated;
      }
      rethrow_at(PassQuote::Stage::walk);
      if (r.stop == PassQuote::Stop::walk) return refused(std::move(q), int(k), std::move(r.why));
      rethrow_at(PassQuote::Stage::fit);
      const WalkResult& wr = r.reuse ? *walked : r.own;

      PrefillPassPrice pp = r.pp;
      q.device_fits = q.device_fits && r.dev_ok;
      q.pinned_fits = q.pinned_fits && r.pin_ok;
      q.ram_fits = q.ram_fits && r.ram_ok;
      q.device_need_bytes = std::max(q.device_need_bytes, pp.device_need_bytes);
      q.held_vram_bytes = std::max(q.held_vram_bytes, pp.held_vram_bytes);
      q.pinned_peak_bytes = std::max(q.pinned_peak_bytes, pp.pinned_peak_bytes);
      q.private_ram_bytes = std::max(q.private_ram_bytes, pp.private_ram_bytes);
      q.pageable_bytes = std::max(q.pageable_bytes, wr.pageable_bytes);
      q.stage_ring_bytes = std::max(q.stage_ring_bytes, wr.stage_ring_bytes);
      if (!pp.fits && q.fail_kind == ResidencyFailKind::none) {
        rethrow_at(PassQuote::Stage::misfit);
        const PrefillBudgets& b = pf.budgets;
        q.fail_pass = int(k);
        if (!r.dev_ok) {
          q.fail_kind = ResidencyFailKind::vram;
          q.fail_need_bytes = pp.device_need_bytes;
          q.fail_budget_bytes = b.device_bytes;
        } else if (!r.pin_ok) {
          q.fail_kind = ResidencyFailKind::pinned;
          q.fail_need_bytes = pp.pinned_peak_bytes;
          q.fail_budget_bytes = b.pinned_bytes;
        } else {
          q.fail_kind = r.ram_ok ? ResidencyFailKind::other : ResidencyFailKind::ram;
          q.fail_need_bytes = pp.private_ram_bytes;
          q.fail_budget_bytes = b.ram_bytes;
        }
        q.error = std::move(r.misfit);
      }

      // Priced only while every pass so far fit: the passes run one after another, each behind the previous one's end.
      priced_all = priced_all && pp.fits;
      if (priced_all) {
        rethrow_at(PassQuote::Stage::price);
        const bool last = k + 1 == passes_.size();
        PassTiming& t = r.timing;
        if (!t.valid) {
          priced_all = false;
          if (q.fail_kind == ResidencyFailKind::none) {
            q.fail_kind = ResidencyFailKind::other;
            q.fail_pass = int(k);
            q.error = pass_name(pf.pass) + ": price refused: " + t.error;
          }
        } else {
          const PrefillPassBasis& basis = *pf.basis;
          pp.priced = true;
          // The hosted fetch: placed on the pass's steps, inside the walk price already (t.hosted_read_total_ms of its
          // makespan); placed serially, after it (0 without one: every sum below is then bit for bit the walk's own).
          pp.hosted_kv_ms = t.hosted_read_total_ms + basis.hosted_serial_ms;
          pp.hosted_bytes = basis.hosted.bytes;
          pp.hosted_placement = basis.hosted.placement;
          // Every pass's publish maps the K/V granules its rows add to the pass before's (the first pass's, all of
          // its own), so a split pays for each granule once however many passes it takes.  A pass after the first
          // publishes its own bind before its first step and pays the fixed part too, unless it is one of the split's
          // width after another and shares its prompt's bind (the runtime's PlanAllocator) where its walk plan keeps
          // every K/V and state object on the device: the bind it shares maps its granules, at the same cost a granule.
          // The second pass after a first bound under the plan's own shape binds the shared manifest itself.
          pp.publish_granules = r.kv_granules > kv_granules_before ? r.kv_granules - kv_granules_before : 0;
          if (k > 0)
            pp.shares_bind = pf.pass.rows == width_ && passes_[k - 1].pass.rows == width_ &&
                             !(k == 1 && first_binds_planned_shape_) && r.keeps_state;
          pp.publish_ms = publish_.ms(pp.publish_granules, k == 0 || pp.shares_bind);
          kv_granules_before = r.kv_granules;
          pp.pass_ms = t.pass_ms + basis.hosted_serial_ms + pp.publish_ms;
          pp.traffic_bytes = wr.h2d_total + wr.d2h_total + t.stage_bytes_total;
          sum.h2d += wr.h2d_total;
          sum.d2h += wr.d2h_total;
          sum.stage += t.stage_bytes_total;
          sum.host_read += wr.host_read_total;
          sum.pass_ms += pp.pass_ms;
          sum.hosted_ms += pp.hosted_kv_ms;
          sum.hosted_serial_ms += basis.hosted_serial_ms;
          sum.hosted_bytes += basis.hosted.bytes;
          sum.compute_ms += t.compute_total_ms;
          sum.exposed_ms += t.exposed_transfer_total_ms;
          sum.vmm_ms += t.vmm_pass_total_ms;
          sum.publish_ms += pp.publish_ms;
          if (!last) sum.before_last_ms += pp.pass_ms;
          if (last) sum.last_hosted_serial_ms = basis.hosted_serial_ms;
          if (last) sum.last_publish_ms = pp.publish_ms;
          if (k == 0 && price_move_in_) {
            rethrow_at(PassQuote::Stage::move_in);
            q.move_in = r.move_in;
          }
          if (last) last_timing = std::move(t);
        }
      }
      q.passes.push_back(pp);
      if (k == 0) {
        q.first.pass = pf.pass;
        q.first.manifest = pf.manifest;
        q.first.reused_walk = r.reuse;
        if (!r.reuse) q.first.walk = std::move(r.own);
        q.first.projection = std::move(r.proj);
      }
    }
  }

  q.valid = true;
  q.feasible = priced_all && q.fail_kind == ResidencyFailKind::none;
  if (!q.feasible) {
    q.move_in = {};
    return q;
  }
  q.h2d_bytes = sum.h2d;
  q.d2h_bytes = sum.d2h;
  q.stage_bytes = sum.stage;
  q.host_read_bytes = sum.host_read;
  q.pass_ms = sum.pass_ms;
  q.hosted_kv_ms = sum.hosted_ms;
  q.hosted_bytes = sum.hosted_bytes;
  q.hosted_serial_ms = sum.hosted_serial_ms;
  q.compute_ms = sum.compute_ms;
  q.exposed_transfer_ms = sum.exposed_ms;
  q.vmm_pass_ms = sum.vmm_ms;
  q.publish_ms = sum.publish_ms;
  q.decode_copy_back_ms = last_timing.decode_copy_back_ms;
  q.kv_reload_ms = last_timing.kv_reload_ms;
  q.transition_vmm_ms = last_timing.transition_vmm_ms;
  // In the order a one-pass candidate is totalled (price_walk_pass's total, then its move-in), so one pass is that
  // number to the bit and then its publish (the last pass's serially placed hosted fetch, 0 without one, adds nothing
  // then; a fetch placed on its steps is inside last_timing.total_ms, never added again).
  q.keys.total_ms = sum.before_last_ms + last_timing.total_ms + q.move_in.ms + sum.last_hosted_serial_ms +
                    sum.last_publish_ms;
  q.keys.traffic_bytes =
      sum.h2d + sum.d2h + sum.stage + q.move_in.h2d_pinned_bytes + q.move_in.h2d_pageable_bytes + q.move_in.d2h_bytes +
      q.move_in.d2h_pageable_bytes;
  q.keys.private_ram_bytes = q.private_ram_bytes;
  q.keys.held_vram_bytes = q.held_vram_bytes;
  q.keys.pinned_peak_bytes = q.pinned_peak_bytes;
  return q;
}

}  // namespace flyx::plan
