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
  begin_round_prices(/*context=*/64);
  // The drafter layout entered and the other one both on the layers the published cache serves, so that what
  // weigh_draft_layout weighs between them is where the drafter's weights are, not two sets of cache layers.
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  const plan::LayoutRoundPrices seeded = price_layout_rounds(decode_plan, manifest, prices_.at, cache_layers);
  install_round_prices(seeded);
  if (prepared_.size() > 1) {
    const plan::LayoutRounds rounds = layout_rounds();
    plan::price_prepared_layout(&prepared_[size_t(layout_)], rounds, decode_plan, manifest, prices_.at, cache_layers,
                                &seeded);
    // A layout not entered is held until now, for this price alone.
    for (size_t i = 0; i < prepared_.size(); ++i) {
      if (int(i) == layout_) continue;
      if (const plan::UnifiedPlan other = std::exchange(prepared_[i].plan, {}); other.ok && other.manifest)
        plan::price_prepared_layout(&prepared_[i], rounds, other, *other.manifest, prices_.at, cache_layers);
    }
  }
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

plan::LayoutRoundPrices Engine::price_layout_rounds(const plan::UnifiedPlan& decode_plan,
                                                    const interfaces::ResourceManifest& manifest, int context,
                                                    const std::vector<int>& cache_layers, int sessions) const {
  return plan::price_layout_rounds(layout_rounds(), decode_plan, manifest, context, cache_layers, sessions);
}

void Engine::install_round_prices(const plan::LayoutRoundPrices& p) {
  prices_.ms = p.ms;
  prices_.timed.assign(p.ms.size(), true);
  prices_.lookup_ms = p.lookup_ms;
  prices_.finish(plans_, /*strict=*/true);
  round_prices_epoch_.fetch_add(1);
}

double Engine::layout_rate(const plan::LayoutRoundPrices& p, const plan::DecodedMix& mix, int sessions) const {
  return plan::layout_rate(layout_rounds(), p, mix, sessions);
}

double Engine::quoted_rate(const plan::UnifiedPlan& layout, int context) const {
  if (!layout.ok || !layout.manifest) return 0.0;
  return layout_rate(price_layout_rounds(layout, *layout.manifest, context, layout.expert_cache_layers), {}, 1);
}

void Engine::note_decoded(const plan::DecodedMix& mix) const {
  std::lock_guard<std::mutex> lock(decoded_mu_);
  decoded_.add(mix);
  if (mix.ms > 0.0) timed_.add(mix);
  generation_tokens_ += mix.tokens;
  ++generations_decoded_;
}

double Engine::tokens_per_generation() const {
  std::lock_guard<std::mutex> lock(decoded_mu_);
  return generations_decoded_ > 0 ? generation_tokens_ / double(generations_decoded_) : 0.0;
}

plan::ReplyObjective Engine::reply_objective(const GenerateRequest& req) const {
  return plan::reply_objective(opt_.workload, req.workload, req.streams);
}

std::string Engine::workload_text() const {
  // What the load's choice gives a request with none of its own, streamed and whole: the text says the planner's rules
  // and states none itself.
  const plan::ReplyObjective streamed = plan::reply_objective(opt_.workload, {}, /*streams=*/true);
  const plan::ReplyObjective whole = plan::reply_objective(opt_.workload, {}, /*streams=*/false);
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

void Engine::note_decoding(double now_ms, int decoding) {
  std::lock_guard<std::mutex> lock(concurrency_mu_);
  concurrency_.note(now_ms, decoding);
}

bool Engine::weigh_decode_layouts(const std::function<plan::PlanRequest()>& request, int budget) {
  plan::DecodedMix mix, timed;
  {
    std::lock_guard<std::mutex> lock(decoded_mu_);
    std::swap(mix, decoded_);
    std::swap(timed, timed_);
  }
  if (mix.tokens <= 0.0) return false;  // nothing decoded since the last weighing
  const double ahead = std::min(tokens_per_generation(), double(std::max(budget, 0)));
  int together = 0;
  {
    std::lock_guard<std::mutex> lock(concurrency_mu_);
    together = concurrency_.take();
  }
  // The sessions first: a move there prepares the layouts again for them.  None measured (no scheduler counts them:
  // the C API's generations): the layouts stay solved for one.
  if (together > 0 && together != workload_.sessions) {
    if (weigh_decode_sessions(request(), together, mix, ahead)) return true;
  } else {
    sessions_rental_.forget();  // the current layout is the one for them
  }
  return weigh_draft_layout(mix, timed, ahead);
}

bool Engine::weigh_decode_sessions(const plan::PlanRequest& request, int together, const plan::DecodedMix& mix,
                                   double ahead) {
  const int current = workload_.sessions;
  plan::PlanRequest here = request, there = request;
  // Both on the whole decode budget: the room for a prompt pass is weighed as the layouts are prepared.
  plan::DecodeLayoutRound whole = plan::class_round(workload_, plan::reply_class(request.work));
  whole.stamp(&here);
  whole.sessions = together;
  whole.stamp(&there);
  const int64_t post_ctx = request.work.post_ctx();
  const plan::UnifiedPlan from = unified_planner_.solve_decode_layout(here, post_ctx);
  plan::UnifiedPlan to = unified_planner_.solve_decode_layout(there, post_ctx);
  if (!from.ok || !to.ok || !from.manifest || !to.manifest) return false;
  // Both for the sessions that decoded together (the tokens a millisecond of all of them), on the layers the published
  // expert cache serves (seed_unified_round_costs').
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  const double rate = layout_rate(price_layout_rounds(from, *from.manifest, 64, cache_layers, together), mix, together);
  const double other = layout_rate(price_layout_rounds(to, *to.manifest, 64, cache_layers, together), mix, together);
  const double move_ms = plan::layout_move_ms(from, to, hardware_speeds_, dense_cpu_fits_) + layout_solve_ms_;
  const bool move = sessions_rental_.leave(mix.tokens, rate, other, move_ms, ahead);
  if (opt_.verbose)
    log::info("flyx: %d session%s decoding together: the layout for %d %.1f tokens/s, for %d %.1f tokens/s: lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              together, together == 1 ? "" : "s", current, 1000.0 * rate, together, 1000.0 * other,
              move ? move_ms : sessions_rental_.lost_ms(), move_ms, ahead, move ? ": moving" : "");
  if (!move) return false;
  // The count is stamped before the decode state's epoch moves (a runtime snapshot reads it), the layout once the
  // planner has prepared the layouts for that many sessions: decoding in the one a load starts in, the rounds priced
  // as that layout's.
  workload_.sessions = together;
  decode_round_ = plan::class_round(workload_, decode_round_.load().cls);
  bump_decode_state_epoch();
  draft_rental_ = {};
  const plan::LayoutRounds rounds = layout_rounds();
  take_decode_layouts(unified_planner_.prepare_decode_layouts(there, post_ctx, std::move(to), workload_, rounds,
                                                              prices_.at, &cache_layers),
                      rounds);
  install_round_prices(prepared_[size_t(layout_)].prices);
  // Priced on the layers the published expert cache serves, no plan is read again.
  for (plan::PreparedLayout& layout : prepared_) layout.plan = {};
  return true;
}

void Engine::price_decode_layout(const plan::PlanRequest& request, int64_t post_ctx, plan::UnifiedPlan* layout) {
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  const auto rounds = layout_rounds();
  take_decode_layouts(unified_planner_.prepare_decode_layouts(request, post_ctx, std::move(*layout), workload_, rounds,
                                                             prices_.at, &cache_layers), rounds);
  install_round_prices(prepared_[size_t(layout_)].prices);
  for (auto& p : prepared_) p.plan = {};
}

bool Engine::weigh_draft_layout(const plan::DecodedMix& mix, const plan::DecodedMix& timed, double ahead) {
  if (prepared_.size() < 2) return false;
  const plan::PreparedLayout& in = prepared_[size_t(layout_)];
  plan::LayoutTimes& in_times = layout_times_[size_t(layout_)];
  // A generation timed decoded alone: its rounds at a session's prices of them.
  in_times.note(timed.ms, plan::rounds_ms(timed, in.prices.ms, in.prices.lookup_ms, 1));
  const std::vector<double> rates = plan::prepared_rates(prepared_, layout_rounds(), mix, layout_times_);
  const int there = plan::fastest_layout(rates, layout_);
  const double rate = rates[size_t(layout_)], other = rates[size_t(there)];
  const double move_ms = in.move_ms[size_t(there)] + layout_solve_ms_;
  const bool move = draft_rental_.leave(mix.tokens, rate, other, move_ms, ahead);
  if (opt_.verbose) {
    const bool held = in.round.cls == plan::ReplyClass::drafted;
    log::info("flyx: drafter weights %s (%.1f tokens/s, %.2fx its prices), else %s (%.1f tokens/s, %.2fx): lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              held ? "held" : "in host memory", 1000.0 * rate, in_times.factor(), held ? "in host memory" : "held",
              1000.0 * other, layout_times_[size_t(there)].factor(), move ? move_ms : draft_rental_.lost_ms(),
              move_ms, ahead, move ? ": moving" : "");
  }
  if (!move) return false;
  enter_decode_layout(there);
  install_round_prices(prepared_[size_t(there)].prices);
  return true;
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
