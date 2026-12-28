// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's decode rounds: what a round of each layout costs, by the model's work and the backend's timings, and which
// layout the sessions decode on.
#include "core/exec/engine.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/resource_walk.h"
#include "core/speculation/calibrate.h"

namespace flyx {

namespace {

int first_qsa_sink(const flyx_model_desc& d) {
  int sink = INT32_MAX;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_ATTN) continue;
    const auto& a = d.blocks[i].attn;
    if (!a.has_indexer || a.group_size <= 0 || a.token_budget < a.group_size || a.kv < 0 || a.kv >= d.n_states ||
        d.states[a.kv].draft)
      continue;
    sink = std::min(sink, (a.token_budget / a.group_size + 1) * a.group_size);
  }
  return sink == INT32_MAX ? 0 : sink;
}

}  // namespace

void Engine::rebuild_dense_cpu_fits() {
  dense_cpu_fits_.clear();
  const auto& caps = hardware_speeds_.cold_layer_caps;
  if (placement_.disable_dense_cpu || !step_work_model_ || caps.empty()) return;
  std::unordered_set<int> seen;
  for (const plan::LayerStepGeometry& g : step_work_model_->visits()) {
    const int p = g.physical_layer;
    if (g.mlp_flops_per_row <= 0.0 || size_t(p) >= caps.size() || !seen.insert(p).second) continue;
    const uint32_t c = caps[size_t(p)];
    if ((c & FLYX_COLD_CAP_DENSE_MLP_CPU) == 0) continue;
    plan::DenseCpuFit fit;
    fit.physical_layer = p;
    fit.mlp_bytes = uint64_t(g.mlp_bytes);
    // Once placed, the bytes its packing gives the MLP, which the decode dense ring leaves on the host
    // (flyx_res_layout::out_object_cpu_mlp_bytes): a layer whose packing has no such span has no CPU path.
    if (!packed_cpu_mlp_bytes_.empty()) {
      const auto packed = packed_cpu_mlp_bytes_.find(p);
      fit.mlp_bytes = packed == packed_cpu_mlp_bytes_.end() ? 0 : packed->second;
    }
    if (fit.mlp_bytes == 0) continue;
    fit.mlp_flops_per_row = g.mlp_flops_per_row;
    fit.hidden = g.mlp_hidden;
    fit.executable = true;
    fit.bit_exact = (c & FLYX_COLD_CAP_DENSE_MLP_EXACT) != 0;
    dense_cpu_fits_.push_back(fit);
  }
}

void Engine::begin_round_prices(int context) {
  std::vector<int> block_drafts(size_t(model_->drafters()));
  for (size_t d = 0; d < block_drafts.size(); ++d) block_drafts[d] = model_->block_drafts(int(d));
  prices_.begin(plans_, block_drafts, context);
  scratch_keep_ = scratch_short_ = 0;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total)
    scratch_keep_ = plan::effective_device_reserve(mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                   mi.reserve_floor);
}

void Engine::seed_unified_round_costs(const plan::UnifiedPlan& decode_plan,
                                      const interfaces::ResourceManifest& manifest) {
  begin_round_prices(plan::kLayoutPriceContext);
  install_round_prices(unified_planner_.price_published_layouts(layout_rounds(), decode_plan, manifest, prices_.at,
                                                                plan_allocator_.expert_cache_live_layers()));
  if (opt_.verbose) {
    const size_t plain = plain_round();
    const std::vector<double>& ms = prices_.ms;
    const double plain_ms = plain < ms.size() ? ms[plain] : (ms.empty() ? 0.0 : ms[0]);
    log::info("flyx: seeded %zu round cost prior(s) from equations (plain %.2f ms, online learning %s)", ms.size(),
              plain_ms, opt_.learn_costs ? "on" : "off");
  }
}

namespace {

// The bytes a draft step reads as the model's description states them: the expert weights of its MoE MTPs
// (plan::LayoutRounds::described_drafter_bytes).
double described_drafter_bytes(const flyx_model_desc& d) {
  double bytes = 0.0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MTP || b.mtp.mlp < 0 || b.mtp.mlp >= d.n_blocks) continue;
    const auto& mb = d.blocks[b.mtp.mlp];
    if (mb.kind != FLYX_BLOCK_MOE) continue;
    for (int w : {mb.moe.gate_up, mb.moe.gate, mb.moe.up, mb.moe.down})
      if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
  }
  return bytes;
}

}  // namespace

plan::LayoutRounds Engine::layout_rounds() const {
  plan::LayoutRounds rounds;
  rounds.plans.reserve(plans_.widths.size());
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    plan::LayoutRoundPlan p;
    p.width = plans_.widths[i];
    p.drafter = plans_.drafters[i];
    p.sequential = p.drafter >= 0 && model_->drafts_sequentially(p.drafter);
    p.draft_tree = plans_.drafter_trees[i];
    p.tokens = SpecController::layout_tokens(prices_.tokens, p.drafter, p.width);
    rounds.plans.push_back(p);
  }
  rounds.lookup_widths = plans_.given_widths;
  rounds.context_read_rows = context_read_rows_;
  rounds.described_drafter_bytes = described_drafter_bytes(model_->desc());
  if (step_work_model_) rounds.estimate = step_work_model_->make_planner_callback();
  rounds.heat = &expert_heat_;
  rounds.speeds = &hardware_speeds_;
  rounds.dense_cpu = &dense_cpu_fits_;
  rounds.model_tree = model_->model_tree();
  return rounds;
}

void Engine::install_round_prices(const plan::LayoutRoundPrices& p) {
  prices_.ms = p.ms;
  prices_.timed.assign(p.ms.size(), true);
  prices_.lookup_ms = p.lookup_ms;
  prices_.finish(plans_, /*strict=*/true);
  round_prices_epoch_.fetch_add(1);
}

double Engine::quoted_rate(const plan::UnifiedPlan& layout, int context) const {
  if (!layout.ok || !layout.manifest) return 0.0;
  const plan::LayoutRounds rounds = layout_rounds();
  const auto prices = plan::price_layout_rounds(rounds, layout, *layout.manifest, context, layout.expert_cache_layers);
  return plan::layout_rate(rounds, prices, {});
}

plan::ReplyObjective Engine::reply_objective(const GenerateRequest& req) const {
  return plan::reply_objective(opt_.workload, req.workload, req.streams, req.shows_output());
}

std::string Engine::workload_text() const {
  // What the load's choice gives a request with none of its own, streamed and whole: the text says the planner's rules
  // and states none itself.
  const plan::ReplyObjective streamed =
      plan::reply_objective(opt_.workload, {}, /*streams=*/true, /*shows_output=*/true);
  const plan::ReplyObjective whole =
      plan::reply_objective(opt_.workload, {}, /*streams=*/false, /*shows_output=*/true);
  const auto weight = [](const plan::ReplyObjective& objective) {
    char text[32];
    // 15 significant digits: a weight given in as many reads back as it was given, not as one rounded off.
    std::snprintf(text, sizeof text, "%.15g", objective.first_output_weight);
    return std::string(text);
  };
  std::string text = std::string(plan::workload_kind_name(plan::workload_in_force(opt_.workload, {}))) + ": ";
  if (streamed.first_output_weight != whole.first_output_weight)
    text += "a streamed reply's first output weighs " + weight(streamed) + ", a whole reply's " + weight(whole);
  else
    text += "a reply's first output weighs " + weight(streamed);
  if (!streamed.queue_counts) text += ", the queue's wait not counted";
  return text;
}

plan::HomeAsk Engine::weigh_decode_layouts(const std::function<plan::PlanRequest()>& request, int budget,
                                           const plan::ReplyObjective& objective, bool first_output_shown, int given) {
  const double weighed_at = os::now_ms();
  const plan::DecodeHomeChoice c =
      unified_planner_.weigh_decode_layouts({.budget = budget,
                                             .request = request,
                                             .rounds = [this] { return layout_rounds(); },
                                             .prices_at = prices_.at,
                                             .cache_layers = plan_allocator_.expert_cache_live_layers(),
                                             .objective = objective,
                                             .first_output_shown = first_output_shown,
                                             .given = given});
  if (opt_.verbose) log_decode_home(c, os::now_ms() - weighed_at);
  if (c.taken) bump_decode_state_epoch();  // the layouts are solved for another count of sessions
  if (c.install) install_round_prices(*c.install);
  return c.ask();
}

namespace {
// The rounds a class's layout is solved for.
const char* rounds_name(plan::ReplyClass cls) {
  switch (cls) {
    case plan::ReplyClass::drafted: return "drafted";
    case plan::ReplyClass::plain: return "plain";
    case plan::ReplyClass::lookup: return "lookup";
  }
  return "";
}
}  // namespace

void Engine::log_decode_home(const plan::DecodeHomeChoice& c, double took_ms) const {
  const auto when = [](plan::MoveTiming timing) {
    switch (timing) {
      case plan::MoveTiming::now: return ": moving";
      case plan::MoveTiming::once_shown: return ": moving once the reply's first output is shown";
      case plan::MoveTiming::stay: break;
    }
    return "";
  };
  if (const auto& s = c.sessions)
    log::info("flyx: %d session%s decoding together: the layout for %d %.1f tokens/s, for %d %.1f tokens/s: lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              s->to, s->to == 1 ? "" : "s", s->from, 1000.0 * s->rate, s->to, 1000.0 * s->other, s->lost_ms,
              s->move_ms, s->ahead, when(s->timing));
  if (c.taken) log_layouts_taken(*c.taken);
  if (const auto& d = c.drafters) {
    // Two layouts of one class: the entered one, and the one prepared again for the workload measured since.
    const bool one_class = d->from_class == d->to_class;
    const auto place = [&](plan::ReplyClass cls, uint16_t room_mib, const char* solved_for) -> std::string {
      const std::string which = std::string(rounds_name(cls)) + " rounds" + (one_class ? solved_for : "");
      if (d->from_room_mib == 0 && d->to_room_mib == 0) return which;
      return which + ", " + std::to_string(room_mib) + " MiB left to a prompt's pass";
    };
    log::info("flyx: decode layout for %s (%.1f tokens/s, %.2fx its prices), else for %s (%.1f tokens/s, %.2fx): "
              "lost %.1f of a %.1f ms move, %.0f tokens ahead%s",
              place(d->from_class, d->from_room_mib, " as entered").c_str(), 1000.0 * d->rate, d->factor,
              place(d->to_class, d->to_room_mib, " as measured since").c_str(), 1000.0 * d->other, d->other_factor,
              d->lost_ms, d->move_ms, d->ahead, when(d->timing));
  }
  if (c.settled) log_workload_settled(*c.settled);
  if (c.prepared) log_layouts_prepared(*c.prepared, took_ms);
}

void Engine::log_workload_settled(const plan::DecodeHomeChoice::WorkloadSettled& s) const {
  std::string text;
  const auto add = [&](const char* format, auto... values) {
    char part[192];
    std::snprintf(part, sizeof part, format, values...);
    text += part;
  };
  double margin = std::numeric_limits<double>::infinity();
  for (size_t k = 0; k < plan::kReplyClasses; ++k) {
    if (!s.closed[k]) continue;
    add("%s%.0f rounds in the layout for %s ones, ", text.empty() ? "" : "; ", s.rounds[k],
        rounds_name(plan::ReplyClass(k)));
    if (s.passes[k] > 0.0)
      add("prompt passes of %d rows, %d rounds a pass (%.0f passes)", s.now.prompt_rows[k], s.now.reply_rounds[k],
          s.passes[k]);
    else
      add("no prompt pass, taken to come every %d rounds", s.now.reply_rounds[k]);
    if (s.now.prompt_rows[k] > 0) margin = std::min(margin, s.shed_margin[k]);
  }
  for (size_t k = 0; k < plan::kReplyClasses; ++k)
    if (s.kind_rounds[k] > 0.0)
      add("%s%s rounds of %d rows (%.0f rounds)", text.empty() ? "" : "; ", rounds_name(plan::ReplyClass(k)),
          s.now.round_width[k] + 1, s.kind_rounds[k]);
  if (s.replies > 0.0)
    add("%sa reply's first output weighs %.15g (%.0f replies)", text.empty() ? "" : "; ", s.now.first_output_weight,
        s.replies);
  using Preparation = plan::DecodeHomeChoice::WorkloadSettled::Preparation;
  switch (s.prepare) {
    case Preparation::now: text += ": decode layouts to be prepared again"; break;
    case Preparation::once_shown:
      text += ": decode layouts to be prepared again once the reply's first output is shown";
      break;
    case Preparation::with_sessions: text += ": decode layouts prepared again for the sessions' move"; break;
    case Preparation::none:
      text += ": no decode layout changes for it";
      if (std::isfinite(margin)) add(" (a resident saves at least %.3g times its copy back)", margin);
      break;
  }
  log::info("flyx: workload measured: %s", text.c_str());
}

void Engine::log_layouts_prepared(const plan::DecodeHomeChoice::LayoutsPrepared& p, double took_ms) const {
  if (!p.error.empty()) {
    log::info("flyx: decode layouts not prepared again: %s", p.error.c_str());
    return;
  }
  std::string text;
  for (size_t i = 0; i < p.classes.size(); ++i) {
    text += (i == 0 ? "for " : ", for ") + std::string(rounds_name(p.classes[i])) + " rounds" +
            (p.kept[i] ? " kept" : " solved anew");
    if (p.room_mib[i] > 0) text += ", leaving " + std::to_string(p.room_mib[i]) + " MiB to a prompt's pass";
  }
  if (p.stale >= 0)
    text += "; decoding stays in the one for " + std::string(rounds_name(p.classes[size_t(p.stale)])) +
            " rounds it is in until another pays its move";
  log::info("flyx: decode layouts prepared again in %.1f ms: %s", took_ms, text.c_str());
}

void Engine::log_layouts_taken(const plan::LayoutsTaken& taken) const {
  if (!opt_.verbose) return;
  if (taken.rates.size() > 1) {
    std::string text;
    for (size_t i = 0; i < taken.layouts.size(); ++i) {
      const auto& l = taken.layouts[i];
      char part[128];
      std::snprintf(part, sizeof part, "%sfor %s rounds %.1f tokens/s", i ? "; " : "", rounds_name(l.round.cls),
                    1000.0 * taken.rates[i]);
      text += part;
      const char* before = " (a move ";
      for (size_t to = 0; to < taken.layouts.size(); ++to) {
        if (to == i) continue;
        std::snprintf(part, sizeof part, "%sto %s %.1f ms", before, rounds_name(taken.layouts[to].round.cls),
                      l.move_ms[to]);
        text += part;
        before = ", ";
      }
      text += ")";
    }
    log::info("flyx: decode layouts by the acceptance a session starts from: %s: decoding starts in the one for %s "
              "rounds",
              text.c_str(), rounds_name(taken.layouts[size_t(taken.entered)].round.cls));
  }
  for (const plan::LayoutsTaken::Layout& l : taken.layouts) {
    if (!l.pass.quoted) continue;
    const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
    char other[96] = "none weighed";
    if (l.passed_over.quoted)
      std::snprintf(other, sizeof other, "%.1f MiB and %.1f MiB, %.1f cost-ms", mib(l.passed_over.displaced_bytes),
                    mib(l.passed_over.link_read_bytes), l.passed_over.reply_ms);
    log::info("flyx: the decode layout for %s rounds leaves a prompt's pass %d MiB: a %d-row pass displaces %.1f MiB "
              "of its weights and reads %.1f MiB over the link, a reply %.1f cost-ms; the other budget's: %s",
              rounds_name(l.round.cls), int(l.round.pass_room_mib), l.pass.pass_rows,
              mib(l.pass.displaced_bytes), mib(l.pass.link_read_bytes), l.pass.reply_ms, other);
  }
}

// The rounds' costs the speculation chooser starts from, timed on this load's lowered plans (a host backend's; CUDA
// seeds them from its measured rates, seed_unified_round_costs): never a placeholder, so a chooser never compares
// widths it has no cost for.
bool Engine::time_load_rounds(std::string* err) {
  begin_round_prices(/*context=*/0);
  // The rounds are timed where this prompt ends, on the drafts that follow it.  Prose, not a count: after "1, 2, 3, 4,
  // 5, 6," the drafts are digits and commas, and a sparse-MoE target routes a round of those few tokens to few experts,
  // so its wide rounds timed cheap (Inkling-2-Mini: 2 -> 3 drafts +0.7 ms timed, +1.5 ms on chat prompts).  A tokenizer
  // that makes more than 64 tokens of it keeps its end.
  std::vector<int32_t> prompt = calibration_prompt();
  std::vector<std::string> labels, given_labels;
  for (size_t i = 0; i < plans_.widths.size(); ++i) labels.push_back(round_name(i));
  for (int k : plans_.given_widths) given_labels.push_back(std::to_string(k));
  // Every round runs at load, timed where the costs choose among them: a kernel's first launch loads its module, and
  // the first request of a process waited for that (the 27B's 2-bit file, plain decoding: 200 to 350 ms of its first
  // rounds).  Their scratch sequence leaves the device the reserve the memory plan keeps (checked after this): those
  // modules and the driver's other allocations need room.
  if (plans_.widths.size() > 1 || !plans_.given.empty()) {
    // Every round timed once at the prompt's context, the costs their choice was measured with (timed twice and again
    // after a longer context, Qwen3.5-4B NVFP4's rounds, plain decoding and MTP 1 to 7, took 3.8 s of a 5.6 s load
    // instead of 1.2 of 3.1, the costs at 1024 tokens within 0.4 ms of those at 64).
    std::vector<spec::TimedGroup> groups = {{&plans_.rounds, &labels, "round", &prices_.ms, &prices_.timed}};
    if (!plans_.given.empty()) groups.push_back({&plans_.given, &given_labels, "lookup round", &prices_.lookup_ms});
    if (const int rc = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt, groups, opt_.verbose,
                                         plain_round(), scratch_keep_, &scratch_short_))
      return round_refused(rc, err);
    prices_.at = static_cast<int>(prompt.size());
  } else if (const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, prompt,
                                              plain_round(), scratch_keep_, &scratch_short_)) {
    return round_refused(rc, err);
  }
  // A round can find the device lost with no status saying so here: a round whose failure keeps its
  // stand-in passes on its own status.  Nothing more runs on such a device.
  if (std::string lost; device_failed(&lost)) return round_refused(FLYX_ERR_DEVICE, err);
  // The costs the controller chooses by from here: these timings, then what the rounds read teach (RoundCosts).
  prices_.finish(plans_, /*strict=*/false);
  return true;
}

// None where the options fix the hosting (qsa_host) or an exact store, the context stays within the sink, there is no
// device, or --kv-ram 0 keeps every position on the GPU.  Else the store the backend sizes for the hosted positions:
// none (no QSA cache it would host) never rounds, and an automatic store rounds where the backend sizes it otherwise
// than an exact one (it resolves auto to exact over FP8 K/V or head sizes its packed stores do not take).  A size the
// backend does not give cannot rule a rounded store out.
int Engine::qsa_auto_rounding_sink() const {
  const flyx_model_desc& target = model_->desc();
  const int ctx = opt_.max_ctx;
  const auto qsa_host = interfaces::backend_opt_get(loaded_open_text_, "qsa_host");
  const auto qsa_store = interfaces::backend_opt_get(loaded_open_text_, "qsa_host_store");
  const int sink = first_qsa_sink(target);
  if (!(sink > 0 && ctx > sink && device_.mem_total > 0 && opt_.kv_ram != 0 &&
        (qsa_host.empty() || qsa_host == "auto") && qsa_store != "exact" && qsa_store != "0"))
    return 0;
  bool rounds = true;
  flyx_open_options opened = loaded_open_;
  opened.options = loaded_open_text_.c_str();
  opened.max_ctx = ctx;
  uint64_t bytes = 0;
  if (api_->qsa_host_bytes_per_position && api_->qsa_host_bytes_per_position(&target, &opened, &bytes) == 0) {
    rounds = bytes > 0;
    if (rounds && (qsa_store.empty() || qsa_store == "auto")) {
      // The backend resolves auto to either an exact or a packed store. Ask it to size both.
      const std::string base = interfaces::backend_opt_strip(loaded_open_text_, "qsa_host_store");
      const std::string exact = base.empty() ? "qsa_host_store=exact" : base + ",qsa_host_store=exact";
      opened.options = exact.c_str();
      uint64_t exact_bytes = 0;
      if (api_->qsa_host_bytes_per_position(&target, &opened, &exact_bytes) == 0) rounds = bytes != exact_bytes;
    }
  }
  return rounds ? sink : 0;
}

}  // namespace flyx
