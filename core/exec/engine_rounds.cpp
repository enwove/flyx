// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's decode rounds: what a round of each layout costs, by the model's work and the backend's timings, and which
// layout the sessions decode on.
#include "core/exec/engine.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/interfaces/options.h"
#include "core/interfaces/target_blocks.h"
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
  if (placement_.disable_dense_cpu || !model_ || hardware_speeds_.cold_layer_caps.empty()) return;
  const flyx_model_desc& d = model_->desc();
  if (d.n_blocks <= 0 || !d.blocks || d.n_weights <= 0 || !d.weights) return;

  const std::vector<char> beside = interfaces::blocks_beside_target_layers(d);

  std::vector<int32_t> run_blocks;
  if (!prefill_nodes_.empty()) {
    run_blocks.reserve(prefill_nodes_.size());
    for (const flyx_node& n : prefill_nodes_) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) run_blocks.push_back(n.block);
    }
  } else {
    const std::vector<flyx_node> prog = model_->prefill_program();
    run_blocks.reserve(prog.size());
    for (const flyx_node& n : prog) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) run_blocks.push_back(n.block);
    }
  }
  if (run_blocks.empty()) {
    run_blocks.reserve(size_t(d.n_blocks));
    for (int32_t i = 0; i < d.n_blocks; ++i) run_blocks.push_back(i);
  }

  auto weight_bytes = [&](int w) -> uint64_t {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
    uint64_t b = d.weights[w].t->nbytes;
    if (d.weights[w].scale) b += d.weights[w].scale->nbytes;
    if (d.weights[w].scale2) b += d.weights[w].scale2->nbytes;
    return b;
  };

  std::unordered_map<int32_t, int> opener_to_phys;
  std::unordered_set<int> seen_phys;
  int next_phys = 0;
  int cur_phys = -1;
  const auto& caps = hardware_speeds_.cold_layer_caps;
  for (int32_t bi : run_blocks) {
    const flyx_block& blk = d.blocks[bi];
    if (blk.kind == FLYX_BLOCK_ATTN || blk.kind == FLYX_BLOCK_REL_ATTN || blk.kind == FLYX_BLOCK_GDN) {
      auto [it, ins] = opener_to_phys.emplace(bi, next_phys);
      if (ins) ++next_phys;
      cur_phys = it->second;
      continue;
    }
    if (blk.kind != FLYX_BLOCK_MLP || beside[size_t(bi)]) continue;
    int p = cur_phys;
    if (p < 0) {
      auto [it, ins] = opener_to_phys.emplace(bi, next_phys);
      if (ins) ++next_phys;
      p = it->second;
    }
    if (p < 0 || size_t(p) >= caps.size() || !seen_phys.insert(p).second) continue;
    const uint32_t c = caps[size_t(p)];
    if ((c & FLYX_COLD_CAP_DENSE_MLP_CPU) == 0) continue;
    const auto& f = blk.mlp;
    uint64_t mlp_bytes = weight_bytes(f.gate) + weight_bytes(f.up) + weight_bytes(f.down);
    // Once placed, the bytes its packing gives the MLP, which the decode dense ring leaves on the host
    // (flyx_res_layout::out_object_cpu_mlp_bytes): a layer whose packing has no such span has no CPU path.
    if (!packed_cpu_mlp_bytes_.empty()) {
      const auto packed = packed_cpu_mlp_bytes_.find(p);
      mlp_bytes = packed == packed_cpu_mlp_bytes_.end() ? 0 : packed->second;
    }
    if (mlp_bytes == 0 || f.hidden <= 0 || f.inter <= 0) continue;
    plan::DenseCpuFit fit;
    fit.physical_layer = p;
    fit.mlp_bytes = mlp_bytes;
    fit.mlp_flops_per_row = 6.0 * double(f.hidden) * double(f.inter);
    fit.hidden = f.hidden;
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
  const LayoutRoundPrices seeded = price_layout_rounds(decode_plan, manifest, prices_.at, cache_layers);
  install_round_prices(seeded);
  if (draft_layouts_apart_) {
    const int here = draft_share_ > 0.0 ? 1 : 0;
    price_draft_layout(draft_layouts_[here], decode_plan, manifest, prices_.at, cache_layers, &seeded);
    // The layout not entered is held until now, for this price alone.
    if (const plan::UnifiedPlan other = std::exchange(draft_layouts_[1 - here].plan, {}); other.ok && other.manifest)
      price_draft_layout(draft_layouts_[1 - here], other, *other.manifest, prices_.at, cache_layers);
  }
  if (opt_.verbose) {
    const size_t plain = plain_round();
    const std::vector<double>& ms = prices_.ms;
    const double plain_ms = plain < ms.size() ? ms[plain] : (ms.empty() ? 0.0 : ms[0]);
    log::info("flyx: seeded %zu round cost prior(s) from equations (plain %.2f ms, online learning %s)", ms.size(),
              plain_ms, opt_.learn_costs ? "on" : "off");
  }
}

Engine::LayoutRoundPrices Engine::price_layout_rounds(const plan::UnifiedPlan& decode_plan,
                                                      const interfaces::ResourceManifest& manifest, int context,
                                                      const std::vector<int>& cache_layers, int sessions) const {
  // The target's share of a round: the decode placement's layers priced as the planner prices them
  // (plan::price_decode_round: heat-skewed distinct expert reads, the CPU/GPU split's overlap, native sparse K/V).
  // RoundCosts::observe() learns any context growth online.
  const double hbm_bpms = std::max(hardware_speeds_.gpu_hbm_bytes_per_ms, 50.0e6);
  const double launch_ms = std::max(hardware_speeds_.gpu_launch_overhead_ms, 0.002);
  plan::DecodeRoundModel round_model;
  round_model.manifest = decode_plan.manifest ? decode_plan.manifest.get() : &manifest;
  if (decode_plan.ok && round_model.manifest == decode_plan.manifest.get()) {
    round_model.walk = &decode_plan.walk_plan;
    round_model.locations = &decode_plan.object_locations;
  }
  if (step_work_model_) round_model.estimate = step_work_model_->make_planner_callback();
  round_model.heat = &expert_heat_;
  round_model.speeds = &hardware_speeds_;
  round_model.dense_cpu = &dense_cpu_fits_;
  round_model.cache_layers = &cache_layers;
  round_model.tree = model_->model_tree();
  std::map<int, double> target_prices;  // by verified rows
  const auto target = [&](int verify_rows) -> double {
    const int r = std::max(1, verify_rows);
    if (const auto it = target_prices.find(r); it != target_prices.end()) return it->second;
    double ms = 0.05;
    const plan::DecodeRoundPrice near = plan::price_decode_round(round_model, r, context);
    if (near.ok) ms = std::max(0.05, near.ms);
    return target_prices.emplace(r, ms).first->second;
  };
  // Every one of `sessions` sessions' rounds of `rows` rows once: where the layout's rounds share a launch, as many as
  // a launch of FLYX_MAX_ROWS rows holds go out together, the weights read once for them; else one after another.
  const int together = sessions;
  const bool shared = together > 1 && plan::rounds_share_launch(decode_plan);
  const auto target_all = [&](int rows) -> double {
    const int r = std::max(1, rows);
    if (!shared) return double(together) * target(r);
    const int per_launch = std::max(1, FLYX_MAX_ROWS / r);
    const int full = together / per_launch, rest = together % per_launch;
    return double(full) * target(per_launch * r) + (rest > 0 ? target(rest * r) : 0.0);
  };

  // The drafters' weights where the placement keeps them (plan::price_drafter_reads): every round reads those their
  // context step reads, a plain or a lookup round too, but those whose context step may wait where the backend keeps
  // the taps (context_read_rows_): a round of no drafts reads them once in so many of its rows.  A drafted round reads
  // every part in each of its steps, and each step the routed experts of a drafter's own expert layer (an MTP's) it
  // touches.
  // A manifest with none (a drafter whose weights the target's description holds): its MoE MTP's from the
  // description, from device memory.
  plan::DrafterReadPrice drafter = plan::price_drafter_reads(round_model);
  if (drafter.bytes <= 0.0) {
    double bytes = 0.0;
    const flyx_model_desc& d = model_->desc();
    for (int i = 0; i < d.n_blocks; ++i) {
      const auto& b = d.blocks[i];
      if (b.kind != FLYX_BLOCK_MTP || b.mtp.mlp < 0 || b.mtp.mlp >= d.n_blocks) continue;
      const auto& mb = d.blocks[b.mtp.mlp];
      if (mb.kind != FLYX_BLOCK_MOE) continue;
      for (int w : {mb.moe.gate_up, mb.moe.gate, mb.moe.up, mb.moe.down})
        if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
    }
    drafter.draft_ms = drafter.draft_hbm_ms = bytes / hbm_bpms;
  }
  auto predict_draft_ms = [&](int drafter_idx, int width) -> double {
    if (drafter_idx < 0 || width <= 0) return 0.0;
    const bool seq = model_->drafts_sequentially(drafter_idx);
    // A step of a sequential MoE MTP reads its attention and ~top_k/E of its experts where they are among its parts;
    // where they are an expert layer of their own, its parts whole and the experts it touches (experts_ms).  A block
    // drafter's pass reads all of its weights once, and each row more of its block costs 4% of a pass from device
    // memory.
    const double share = seq && !drafter.own_experts ? 0.12 : 1.0;
    const double least_ms = double(8ull << 20) / hbm_bpms;
    const double step_ms = std::max(drafter.draft_ms * share, least_ms) + 12.0 * launch_ms;
    if (seq) return double(width) * (step_ms + drafter.experts_ms);
    return step_ms + 0.04 * double(width) * (std::max(drafter.draft_hbm_ms * share, least_ms) + 12.0 * launch_ms);
  };

  auto undrafted_context_ms = [&](int rows) {
    if (context_read_rows_ <= 0) return drafter.context_ms;
    return drafter.context_ms - drafter.waiting_ms + drafter.waiting_ms * double(rows) / double(context_read_rows_);
  };
  LayoutRoundPrices out;
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    const int w = plans_.widths[i];
    const bool drafts = plans_.drafters[i] >= 0 && w > 0;
    const double context_ms = drafts ? drafter.context_ms : undrafted_context_ms(w + 1);
    out.ms.push_back(std::max(0.05, target_all(w + 1) +
                                        double(together) * (context_ms + predict_draft_ms(plans_.drafters[i], w))));
  }
  for (const int k : plans_.given_widths)
    out.lookup_ms.push_back(target_all(k + 1) + double(together) * undrafted_context_ms(k + 1));
  return out;
}

void Engine::install_round_prices(const LayoutRoundPrices& p) {
  prices_.ms = p.ms;
  prices_.timed.assign(p.ms.size(), true);
  prices_.lookup_ms = p.lookup_ms;
  prices_.finish(plans_, /*strict=*/true);
  round_prices_epoch_.fetch_add(1);
}

double Engine::layout_rate(const LayoutRoundPrices& p, const plan::DecodedMix& mix, int sessions) const {
  double chain = 0.0;
  for (size_t i = 0; i < p.ms.size(); ++i) {
    if (plans_.drafter_trees[i]) continue;
    chain = std::max(chain, SpecController::layout_tokens(prices_.tokens, plans_.drafters[i], plans_.widths[i]) / p.ms[i]);
  }
  return plan::mixed_rate(mix, double(sessions) * chain, p.ms, p.lookup_ms, sessions);
}

double Engine::quoted_rate(const plan::UnifiedPlan& layout, int context) const {
  if (!layout.ok || !layout.manifest) return 0.0;
  return layout_rate(price_layout_rounds(layout, *layout.manifest, context, layout.expert_cache_layers), {}, 1);
}

void Engine::price_draft_layout(DraftLayout& d, const plan::UnifiedPlan& plan,
                                const interfaces::ResourceManifest& manifest, int context,
                                const std::vector<int>& cache_layers, const LayoutRoundPrices* one) const {
  d.sessions = decode_sessions_.load();
  d.prices = one ? *one : price_layout_rounds(plan, manifest, context, cache_layers);
  d.together = d.sessions > 1 ? price_layout_rounds(plan, manifest, context, cache_layers, d.sessions) : d.prices;
}

double Engine::draft_layout_rate(const DraftLayout& d, const plan::DecodedMix& mix) const {
  return layout_rate(d.together, mix, d.sessions);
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
  // The sessions first: a move there weighs the drafters' layouts again for them.  None measured (no scheduler counts
  // them: the C API's generations): the layouts stay solved for one.
  if (together > 0 && together != decode_sessions_.load()) {
    if (weigh_decode_sessions(request(), together, mix, ahead)) return true;
  } else {
    sessions_rental_.forget();  // the current layout is the one for them
  }
  return weigh_draft_layout(mix, timed, ahead);
}

bool Engine::weigh_decode_sessions(const plan::PlanRequest& request, int together, const plan::DecodedMix& mix,
                                   double ahead) {
  const int current = decode_sessions_.load();
  plan::PlanRequest here = request, there = request;
  here.state.decode_sessions = current;
  there.state.decode_sessions = together;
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
  decode_sessions_ = together;
  bump_decode_state_epoch();
  price_decode_layout(there, post_ctx, &to);
  return true;
}

void Engine::price_decode_layout(const plan::PlanRequest& request, int64_t post_ctx, plan::UnifiedPlan* layout) {
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  draft_rental_ = {};
  if (has_drafter()) choose_draft_layouts(request, post_ctx, layout, &cache_layers);
  if (draft_layouts_apart_) {
    install_round_prices(draft_layouts_[draft_share_ > 0.0 ? 1 : 0].prices);
  } else {
    install_round_prices(price_layout_rounds(*layout, *layout->manifest, prices_.at, cache_layers));
  }
}

bool Engine::weigh_draft_layout(const plan::DecodedMix& mix, const plan::DecodedMix& timed, double ahead) {
  if (!draft_layouts_apart_) return false;
  const int here = draft_share_ > 0.0 ? 1 : 0, there = 1 - here;
  DraftLayout& in = draft_layouts_[here];
  const DraftLayout& out = draft_layouts_[there];
  // A generation timed decoded alone: its rounds at a session's prices of them.
  in.times.note(timed.ms, plan::rounds_ms(timed, in.prices.ms, in.prices.lookup_ms, 1));
  const double here_factor = in.times.factor(out.times), there_factor = out.times.factor(in.times);
  const double rate = draft_layout_rate(in, mix) / here_factor;
  const double other = draft_layout_rate(out, mix) / there_factor;
  const double move_ms = in.move_ms + layout_solve_ms_;
  const bool move = draft_rental_.leave(mix.tokens, rate, other, move_ms, ahead);
  if (opt_.verbose)
    log::info("flyx: drafter weights %s (%.1f tokens/s, %.2fx its prices), else %s (%.1f tokens/s, %.2fx): lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              here ? "held" : "in host memory", 1000.0 * rate, here_factor, here ? "in host memory" : "held",
              1000.0 * other, there_factor, move ? move_ms : draft_rental_.lost_ms(), move_ms, ahead,
              move ? ": moving" : "");
  if (!move) return false;
  draft_share_ = double(there);
  install_round_prices(draft_layouts_[there].prices);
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
