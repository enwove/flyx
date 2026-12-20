// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/placement.h"

namespace flyx::plan {
using namespace interfaces;
uint64_t decode_placement_key(const ResourceObject& o, std::optional<uint64_t> session) {
  return session && o.scope == ObjectScope::session ? scoped_object_key(o.kind, o.owner, o.part, o.scope, *session)
                                                    : object_key_of(o);
}
double hosted_fetch_ms(double b, const HardwareProbe& s) {
  return s.pcie_h2d_bytes_per_ms > 0 ? b / s.pcie_h2d_bytes_per_ms : 0;
}
namespace {
bool hosted(const ResourceStep& s, const SessionKvGeometry& g) {
  return s.indexed_cache < 0 ||
         (size_t(s.indexed_cache) < g.cache_home.size() && g.cache_home[s.indexed_cache] == KvHome::hosted_qsa);
}
}  // namespace
int64_t hosted_sparse_prefix(const ResourceManifest& m, const SessionKvGeometry& g) {
  int64_t from = INT64_MAX;
  for (auto& s : m.steps)
    if (auto idx = m.kv_indexer_of(s); idx && idx->native && hosted(s, g))
      from = std::min(from, idx->sparse_from_tokens());
  return from == INT64_MAX ? m.native_sparse_from_tokens() : from;
}
HostedFetchAttribution attribute_hosted_fetch(const ResourceManifest& m, const SessionKvGeometry* g, int64_t pos,
                                              int64_t rows) {
  HostedFetchAttribution a;
  if (!g) return a;
  if (rows <= 0) {
    int64_t start = INT64_MAX, end = 0;
    for (auto& s : m.steps)
      if (s.pos_begin >= 0 && s.rows > 0 && hosted(s, *g)) {
        start = std::min(start, s.pos_begin);
        end = std::max(end, s.pos_begin + s.rows);
      }
    if (start >= end) return a;
    pos = start;
    rows = end - start;
  }
  auto first = hosted_sparse_prefix(m, *g);
  a.bytes = uint64_t(g->hosted_fetch_bytes(first, pos, rows, false));
  if (!a.bytes) return a;
  auto serial = [&](const char* reason) {
    a.serial_reason = reason;
    a.placement = HostedFetchPlacement::serial;
    a.step_bytes.clear();
    return a;
  };
  std::map<std::pair<int64_t, int>, std::vector<size_t>> groups;
  for (size_t i = 0; i < m.steps.size(); ++i) {
    auto& s = m.steps[i];
    auto idx = m.kv_indexer_of(s);
    if (!idx || !idx->native || !hosted(s, *g)) continue;
    if (s.rows <= 0) return serial("missing reader rows");
    groups[{s.pos_begin, s.rows}].push_back(i);
    ++a.reader_steps;
  }
  if (groups.empty()) return serial("no native readers");
  a.step_bytes.resize(m.steps.size());
  int64_t at = pos;
  for (auto& [slice, ids] : groups) {
    auto [start, n] = slice;
    if (start != at) return serial("slices do not cover pass");
    auto b = uint64_t(g->hosted_fetch_bytes(first, at, n, false));
    for (size_t i = 0; i < ids.size(); i++) a.step_bytes[ids[i]] = b / ids.size() + (i < b % ids.size());
    at += n;
    ++a.slices;
  }
  if (at != pos + rows) return serial("incomplete coverage");
  a.placement = HostedFetchPlacement::steps;
  return a;
}
bool WalkBudget::take() {
  if (spent()) {
    exhausted = true;
    return false;
  }
  ++walks_used;
  return true;
}
bool better_keys(const PlanQuoteKeys& a, const PlanQuoteKeys& b) {
  if (std::abs(a.total_ms - b.total_ms) > 1e-9) return a.total_ms < b.total_ms;
  auto rank = [](const auto& x) {
    return std::tie(x.traffic_bytes, x.private_ram_bytes, x.held_vram_bytes, x.pinned_peak_bytes);
  };
  return rank(a) < rank(b);
}
PlanQuoteKeys keys_of(const PassTiming& t, const WalkResult& w) {
  return {t.total_ms,
          w.h2d_total + w.d2h_total + w.host_read_total + t.stage_bytes_total + t.move_in.h2d_pinned_bytes +
              t.move_in.h2d_pageable_bytes + t.move_in.d2h_bytes,
          w.host_peak_bytes + w.private_pageable_bytes, walk_held_vram(w), w.host_peak_bytes};
}
PlanQuote quote_or_refuse(const PlanQuoteFn& f, const WalkSource& s, const WalkResult* w, const WalkOptions* o) {
  PlanQuote q;
  q.fail_kind = ResidencyFailKind::other;
  try {
    if (f)
      if (auto answer = f(s, w, o)) return std::move(*answer);
    q.error = "pricing callback answered nothing";
  } catch (const std::exception& e) {
    q.error = std::string("quote callback threw: ") + e.what();
  }
  return q;
}
PassPricing::PassPricing(const PlacementInput& in, const WalkOptions& options)
    : wopt_(options),
      decode_resident_(in.decode_resident_in_other_phase),
      decode_held_peak_bytes_(in.decode_held_peak_bytes),
      price_move_in_(in.price_move_in),
      move_in_source_(in.move_in_source),
      must_be_resident_(in.must_be_resident),
      move_in_outside_(in.move_in_outside),
      move_in_granule_bytes_(in.held_granule_bytes) {
  // A prebuilt walk already owns its manifest for this placement search.
  auto& f = passes_.emplace_back();
  f.manifest = std::shared_ptr<const ResourceManifest>(std::shared_ptr<const ResourceManifest>{}, in.manifest);
  f.pass.rows = in.shape.rows;
  f.pass.last = true;
  f.budgets = in.budgets;
  f.speeds = in.speeds;
  ok_ = true;
}
PassPricing::PassPricing(const PassPricingInputs& in) {
  try {
    build(in);
  } catch (const std::exception& e) {
    refuse(std::string("pricing input threw: ") + e.what());
  }
}
bool PassPricing::refuse(std::string msg) {
  passes_.clear();
  error_ = std::move(msg);
  ok_ = false;
  return false;
}
int PassPricing::max_pull_ahead() const {
  if (!ok_) return 1;
  int d = INT_MAX;
  for (auto& p : passes_) d = std::min(d, int(p.manifest->steps.size()));
  return std::max(1, d);
}
void PassPricing::build(const PassPricingInputs& in) {
  if (!in.split || !in.speeds || !in.pass_manifest) {
    refuse("incomplete pass pricing inputs");
    return;
  }
  facts_ = in.facts;
  source_manifest_ = in.source_manifest;
  stage_rounds_ = in.stage_rounds;
  wopt_ = pass_walk_options(in.contract);
  std::map<std::tuple<int, int, int, ManifestOrder>, Limits> budgets;
  auto cursor = in.split->start();
  RowPass pass;
  while (in.split->next(&cursor, &pass)) {
    auto& f = passes_.emplace_back();
    f.pass = pass;
    f.manifest = in.pass_manifest(pass);
    if (!f.manifest || !f.manifest->refusal.empty()) {
      refuse("pass " + std::to_string(pass.index) + " [" + std::to_string(pass.pos) + ", " +
             std::to_string(pass.end()) +
             "): " + (f.manifest ? "manifest refused: " + f.manifest->refusal : "has no manifest"));
      return;
    }
    f.budgets = in.budgets;
    if (in.budget_for_shape) {
      auto shape = pass_shape(pass);
      auto [it, fresh] = budgets.try_emplace({shape.rows, shape.pass_rows, shape.sub_rows, shape.order});
      if (fresh) {
        auto b = in.budget_for_shape(shape);
        if (!b) {
          refuse("no budget for pass " + std::to_string(pass.index));
          return;
        }
        it->second = *b;
      }
      f.budgets = it->second;
    }
    auto& m = *f.manifest;
    auto estimate = [&](int i, int rows, int64_t pos) {
      if (m.steps[i].pos_begin < 0) pos += pass.pos;
      return in.estimate_step_work ? in.estimate_step_work(m, i, rows, pos) : estimate_manifest_step_work(m, i, pos);
    };
    if (in.source_speeds && &m == source_manifest_.get())
      f.speeds = *in.source_speeds;
    else if (!build_step_speeds_from_hardware(m, *in.speeds, estimate, &f.speeds, &error_, in.heat))
      return;
    wopt_.stage_bw_bytes_per_ms = f.speeds.stage_bytes_per_ms;
    if (in.contract.phase && in.kv_geometry) {
      auto& g = *in.kv_geometry;
      f.hosted.bytes = uint64_t(g.hosted_fetch_bytes(hosted_sparse_prefix(m, g), pass.pos, in.launch_rows, true));
      if (f.hosted.bytes) f.hosted.placement = HostedFetchPlacement::serial;
    } else {
      f.hosted = attribute_hosted_fetch(m, in.kv_geometry.get(), pass.pos, pass.rows);
    }
    f.speeds.hosted_read_bytes = f.hosted.step_bytes;
    f.speeds.hosted_read_bytes_per_ms = in.speeds->pcie_h2d_bytes_per_ms;
    if (f.hosted.placement == HostedFetchPlacement::serial)
      f.hosted_serial_ms = hosted_fetch_ms(double(f.hosted.bytes), *in.speeds);
    f.from_source = build_projection_index_map(source_manifest_.get(), m);
  }
  if (passes_.empty()) {
    refuse("empty split");
    return;
  }
  decode_held_peak_bytes_ = in.decode_held_peak_bytes;
  if (in.decode_resident_keys)
    for (auto& o : passes_.back().manifest->objects)
      decode_resident_.push_back(
          in.decode_resident_keys->contains(decode_placement_key(o, in.decode_placement_session)));
  auto& first = *passes_.front().manifest;
  if (in.move_in_source) {
    move_in_source_ = in.move_in_source(first);
    price_move_in_ = true;
  }
  if (in.must_be_resident) must_be_resident_ = in.must_be_resident(first);
  if (in.move_in_outside) move_in_outside_ = in.move_in_outside(first);
  if ((price_move_in_ && move_in_source_.size() != first.objects.size()) ||
      (!must_be_resident_.empty() && must_be_resident_.size() != first.objects.size())) {
    refuse("move-in sources do not match first manifest");
    return;
  }
  move_in_granule_bytes_ = move_in_granule_bytes(passes_.front().speeds.vmm, wopt_.held_granule_bytes);
  ok_ = true;
}
PlanQuote PassPricing::quote(const WalkSource& src, const WalkResult* walked, const WalkOptions* original,
                             WalkBudget* budget, bool retain_first) const {
  PlanQuote q;
  q.error = error_;
  if (!ok_) {
    q.fail_kind = ResidencyFailKind::other;
    return q;
  }
  q.fail_kind = ResidencyFailKind::other;
  if (!src.walk_plan) {
    q.error = "missing source";
    return q;
  }
  if (src.manifest && !src.manifest->refusal.empty()) {
    q.error = "source: manifest refused: " + src.manifest->refusal;
    return q;
  }
  auto depth = src.walk_plan->pull_ahead;
  int source_limit = src.manifest ? std::max(1, int(src.manifest->steps.size())) : INT_MAX;
  q.pull_ahead_limit = std::min(max_pull_ahead(), source_limit);
  if (depth < 1 || depth > q.pull_ahead_limit) {
    std::string name = "source";
    int limit = source_limit;
    if (depth >= 1 && depth <= source_limit)
      for (auto& f : passes_)
        if (depth > int(f.manifest->steps.size())) {
          limit = int(f.manifest->steps.size());
          q.fail_pass = f.pass.index;
          name = "pass " + std::to_string(f.pass.index) + " [" + std::to_string(f.pass.pos) + ", " +
                 std::to_string(f.pass.end()) + ")";
          break;
        }
    q.error = name + ": pull_ahead " + std::to_string(depth) + " outside [1, " + std::to_string(limit) + "] for " +
              std::to_string(limit) + " steps";
    return q;
  }
  q.fail_kind = ResidencyFailKind::none;
  for (auto& f : passes_) {
    auto& m = *f.manifest;
    PassPrice pp;
    pp.pass = f.pass;
    PassProjection projection;
    const bool direct = !retain_first && src.manifest == &m && !facts_.fixed &&
                        (!facts_.session_pinned_keys || facts_.session_pinned_keys->empty()) &&
                        (!facts_.other_phase_off_gpu_keys || facts_.other_phase_off_gpu_keys->empty());
    if (!direct) {
      projection = src.manifest == source_manifest_.get()
                       ? project_by_index_map(src, m, f.from_source, src.kv_indexed, facts_)
                       : project_pass_walk_plan(src, m, src.kv_indexed, facts_);
      if (!projection.ok) {
        q.error = "pass " + std::to_string(f.pass.index) + ": " + projection.error;
        return q;
      }
    }
    const auto& plan = direct ? *src.walk_plan : projection.wp;
    auto opts = wopt_;
    opts.carried_prefill_bytes = f.budgets.carried_prefill_bytes;
    bool reuse = passes_.size() == 1 && walked && original && src.manifest == &m && (direct || projection.same_as_source) &&
                 original->held_granule_bytes == opts.held_granule_bytes &&
                 original->include_workspace_in_arena == opts.include_workspace_in_arena &&
                 original->stage_bw_bytes_per_ms == opts.stage_bw_bytes_per_ms &&
                 original->exclude_decode_lent_rows == opts.exclude_decode_lent_rows &&
                 original->carried_prefill_bytes == opts.carried_prefill_bytes &&
                 original->include_lent_in_arena == opts.include_lent_in_arena &&
                 original->stream_arena_kind_mask == opts.stream_arena_kind_mask &&
                 original->pack_resident_weights_in_pool == opts.pack_resident_weights_in_pool;
    WalkResult temp;
    if (!reuse) {
      if (budget && !budget->take()) {
        q.error = "walk budget was exhausted";
        q.budget_exhausted = true;
        return q;
      }
      temp = walk(m, plan, opts);
      if (temp.valid && stage_rounds_.round_rows > 0)
        temp.pageable_stage_bytes = decode_pageable_stage_bytes(m, plan, stage_rounds_);
      ++q.walks_evaluated;
    }
    auto& w = reuse ? *walked : temp;
    if (!w.valid) {
      q.error = "pass " + std::to_string(f.pass.index) + ": walk refused: " + w.error;
      return q;
    }
    DecodeTransitionContext back{decode_resident_, decode_held_peak_bytes_, opts.held_granule_bytes};
    PassTiming t;
    if (q.fail_pass < 0)
      t = price_walk_pass(m, plan, w, f.speeds, f.pass.last ? &back : nullptr);
    else
      t.valid = true;
    if (!t.valid) {
      q.error = t.error;
      return q;
    }
    if (!f.pass.index)
      for (auto& step : t.steps) q.exposed_ms.push_back(step.exposed_transfer_ms);
    pp.priced = q.fail_pass < 0;
    pp.fits = true;
    pp.pass_ms = t.pass_ms + f.hosted_serial_ms;
    pp.hosted_bytes = f.hosted.bytes;
    pp.hosted_placement = f.hosted.placement;
    pp.hosted_kv_ms = t.hosted_read_total_ms + f.hosted_serial_ms;
    pp.held_vram_bytes = walk_held_vram(w);
    pp.device_need_bytes = walk_device_need(w);
    pp.pinned_peak_bytes = w.host_peak_bytes;
    pp.private_ram_bytes = w.host_peak_bytes + w.private_pageable_bytes;
    pp.traffic_bytes = keys_of(t, w).traffic_bytes;
    auto fits = [&](uint64_t n, uint64_t cap, ResidencyFailKind kind, const char* msg) {
      if (!cap || n <= cap) return true;
      pp.fits = false;
      // A search retry must cover the largest shortfall across the whole
      // schedule. A diagnostic quote still reports the first failing pass.
      if (q.fail_pass < 0 ||
          (!retain_first && kind == q.fail_kind && n - cap > q.fail_need_bytes - q.fail_budget_bytes)) {
        q.fail_pass = f.pass.index;
        q.fail_need_bytes = n;
        q.fail_budget_bytes = cap;
        q.fail_kind = kind;
        q.error = "pass " + std::to_string(f.pass.index) + " [" + std::to_string(f.pass.pos) + ", " +
                  std::to_string(f.pass.end()) + "): " + msg;
      }
      return false;
    };
    q.device_fits &=
        fits(pp.device_need_bytes, f.budgets.device_bytes, ResidencyFailKind::vram, "VRAM budget exceeded");
    q.pinned_fits &=
        fits(pp.pinned_peak_bytes, f.budgets.pinned_bytes, ResidencyFailKind::pinned, "pinned budget exceeded");
    q.ram_fits &= fits(pp.private_ram_bytes, f.budgets.ram_bytes, ResidencyFailKind::ram, "RAM budget exceeded");
    q.passes.push_back(pp);
    if (!retain_first && q.fail_pass >= 0 && q.fail_kind != ResidencyFailKind::pinned) {
      q.valid = true;
      return q;
    }
    q.keys.total_ms += t.total_ms + f.hosted_serial_ms;
    q.pass_ms += pp.pass_ms;
    q.hosted_bytes += pp.hosted_bytes;
    q.hosted_kv_ms += pp.hosted_kv_ms;
    q.hosted_serial_ms += f.hosted_serial_ms;
    q.h2d_bytes += w.h2d_total;
    q.d2h_bytes += w.d2h_total;
    q.stage_bytes += t.stage_bytes_total;
    q.host_read_bytes += w.host_read_total;
    q.compute_ms += t.compute_total_ms;
    q.exposed_transfer_ms += t.exposed_transfer_total_ms;
    q.vmm_pass_ms += t.vmm_pass_total_ms;
    q.held_vram_bytes = std::max(q.held_vram_bytes, pp.held_vram_bytes);
    q.device_need_bytes = std::max(q.device_need_bytes, pp.device_need_bytes);
    q.pinned_peak_bytes = std::max(q.pinned_peak_bytes, pp.pinned_peak_bytes);
    q.private_ram_bytes = std::max(q.private_ram_bytes, pp.private_ram_bytes);
    q.pageable_bytes = std::max(q.pageable_bytes, w.pageable_bytes);
    q.stage_ring_bytes = std::max(q.stage_ring_bytes, w.stage_ring_bytes);
    q.decode_copy_back_ms = t.decode_copy_back_ms;
    q.kv_reload_ms = t.kv_reload_ms;
    q.transition_vmm_ms = t.transition_vmm_ms;
    if (!f.pass.index) {
      if (price_move_in_) {
        q.move_in = count_move_in(m, plan, move_in_source_, must_be_resident_, move_in_outside_, move_in_granule_bytes_,
                                  opts.pack_resident_weights_in_pool);
        q.move_in.stage_ring_alloc_bytes = w.stage_ring_bytes;
        q.move_in.ms = price_move_in_ms(q.move_in, f.speeds);
      }
      if (retain_first) q.first = {f.pass, f.manifest, std::move(projection), w, reuse};
    }
  }
  if (q.fail_pass >= 0) {
    q.valid = true;
    q.keys = {};
    q.move_in = {};
    return q;
  }
  q.keys = {q.keys.total_ms + q.move_in.ms,
            q.h2d_bytes + q.d2h_bytes + q.host_read_bytes + q.stage_bytes + q.move_in.h2d_pinned_bytes +
                q.move_in.h2d_pageable_bytes + q.move_in.d2h_bytes,
            q.private_ram_bytes, q.held_vram_bytes, q.pinned_peak_bytes};
  q.valid = true;
  q.feasible = q.fail_pass < 0;
  return q;
}
}  // namespace flyx::plan
