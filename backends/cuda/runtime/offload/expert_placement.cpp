// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>

namespace flyx::cuda {
ExpertAddressSpace& OffloadRuntime::mapped_experts() {
  if (!mapped_) mapped_ = std::make_unique<ExpertAddressSpace>();
  return *mapped_;
}
OffloadRuntime::OffloadRuntime() = default;
OffloadRuntime::~OffloadRuntime() = default;
bool OffloadRuntime::allows_graphs() const {
  return (!layers_ || (!layers_->active() && !layers_->has_movable_staging())) && !cold_;
}
LayerRing& OffloadRuntime::init_layers(size_t blocks, bool bounce) {
  layers_ = std::make_unique<LayerRing>(blocks, bounce, stats_);
  return *layers_;
}
bool OffloadRuntime::wraps_node(size_t block) const { return layers_ && layers_->wraps_node(block); }
void OffloadRuntime::count_fully_resident(size_t routes) {
  if (mapped_) return mapped_->count_resident(routes);
  std::lock_guard lock(cold_->mutex);
  stats_.decode_slots += routes;
}
void OffloadRuntime::decode_counts(uint64_t* pairs, uint64_t* cold, uint64_t* cpu_bytes, double* cpu_seconds,
                                   double* resident, uint64_t* cpu_path_cold) const {
  *pairs = *cold = *cpu_bytes = *cpu_path_cold = 0;
  *cpu_seconds = *resident = 0;
  if (mapped_) {
    uint64_t hits = 0;
    mapped_->decode_counts(pairs, &hits, cpu_path_cold);
    *cold = *pairs - std::min(*pairs, hits);
    return;
  }
  if (!cold_) return;
  std::lock_guard lock(cold_->mutex);
  *pairs = stats_.decode_slots;
  *cold = stats_.decode_cold;
  *cpu_bytes = stats_.decode_bytes;
  *cpu_seconds = stats_.decode_cpu;
  double hot = 0;
  for (const auto& [_, p] : cold_->placements) hot += p.gate_up ? p.gate_up->first : 0;
  if (!cold_->placements.empty()) *resident = hot / double(cold_->placements.size());
}

void OffloadRuntime::switch_counts(double* pool_seconds, double* exchange_seconds, uint64_t* exchanges,
                                   double* redistribute_seconds, uint64_t* pages) const {
  *pool_seconds = *exchange_seconds = *redistribute_seconds = 0;
  *exchanges = *pages = 0;
  if (mapped_) mapped_->switch_counts(redistribute_seconds, pages);
  if (!cold_) return;
  std::lock_guard lock(cold_->mutex);
  *pool_seconds = stats_.pool_start_seconds;
  *exchange_seconds = stats_.exchange_seconds;
  *exchanges = stats_.exchanges;
}

void OffloadRuntime::report(FILE* file) {
  if (cold_ && cold_->driver) cold_->driver->drain();  // its visits' counters
  if (mapped_) mapped_->report(file);
  if (layers_) layers_->finish_samples();
  stats_.report(file, cold_ ? (cold_->cold_pool ? size_t(cold_->cold_pool->threads()) : cold_->pool.threads()) : 0);
}

void OffloadRuntime::init_experts(flyx_bmodel* m, const LoadLayout& plan) {
  // The unified cold-path default for later per-layer refinement (cold_work_executor.h): the CPU path computes whole
  // experts on the CPU, a hybrid load splits them through the mailbox, otherwise the GPU reads host pages. Recorded
  // only (no per-layer policies are set here, so the dispatch keeps the placement-driven behavior); the planner owns
  // per-layer refinement. A negative hybrid share (auto, tuned, measured) starts at half until the online take tunes
  // it (HybridPool::tune); shares stay per layer, never one global scalar.
  {
    ColdLayerSplit policy;
    if (!m->opt.expert_direct) {
      policy.path = ColdExpertPath::cpu;
      policy.cpu_share_of_255 = 255;
    } else if (m->opt.expert_hybrid) {
      policy.path = ColdExpertPath::gpu_and_cpu;
      const int share = m->opt.expert_hybrid_share;
      policy.cpu_share_of_255 = uint8_t(share >= 0 ? std::min(255, (share * 255 + 50) / 100) : 128);
    }
    cold_executor_.set_default_policy(policy);
  }
  const auto& shape = plan.cold;
  const size_t threads = m->opt.expert_threads ? std::min<size_t>(size_t(m->opt.expert_threads),
                                                                  std::max(1u, std::thread::hardware_concurrency()))
                                               : row_pool_threads(m->opt);
  auto w = std::make_unique<ColdWorkspace>(threads, stats_);
  if (m->opt.expert_cpu_pool) {
    const int n = m->opt.expert_threads ? m->opt.expert_threads : cpu_pool_threads(m->opt.cpu_cap);
    const auto started = std::chrono::steady_clock::now();
    w->cold_pool = std::make_unique<ColdPool>(n, m->opt.expert_cpu_spin_us, m->opt.cpu_cap);
    stats_.pool_start_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (m->verbose)
      std::fprintf(stderr, "flyx-cuda: CPU cold experts on %d threads (expert_cpu_pool, spin %d us)\n",
                   w->cold_pool->threads(), m->opt.expert_cpu_spin_us);
  }
  w->stats.verbose = m->verbose;
  w->stats.profile = m->opt.profile;
  if (w->stats.profile)
    for (auto& event : w->timer) event.create(cudaEventDefault);
  if (shape.bank_bytes)
    w->staging.allocate(m, {shape.slot_bytes(0), shape.slot_bytes(1), shape.slot_bytes(2)}, shape.bounce, &w->pool);
  w->resident_ids = m->alloc<int>(shape.pairs);
  if (shape.bank_bytes && m->opt.expert_adapt) {
    // A layer's visits a token (expert_cold_routes): every MoE block on its weights, though only its first is placed
    // (placement_blocks), as the estimate (estimate_cold_routes) and the mapped path count them.
    for (size_t k = 0; k < plan.placement_blocks.size(); ++k) {
      auto* f = &std::get<MoeBlock>(m->blocks.at(size_t(plan.placement_blocks[k])));
      auto [it, added] = w->placements.try_emplace(f->cold_gu.get(), *f);
      if (!added) {
        it->second.visits += plan.placement_visits[k];
        continue;
      }
      auto& placement = it->second;
      placement.visits = plan.placement_visits[k];
      const size_t n = f->n_experts;
      placement.slots = m->alloc<int>(n);
      placement.counts = m->alloc<uint32_t>(n);
      CK(cudaMemset(placement.counts, 0, n * sizeof(uint32_t)));
      CK(cudaMemcpy(placement.slots, placement.order.slot.data(), n * sizeof(int), cudaMemcpyHostToDevice));
      m->host_bytes += n * (2 * sizeof(int) + sizeof(uint64_t) + sizeof(uint32_t));
    }
  }
  int device = 0, can_map = 0;
  CK(cudaGetDevice(&device));
  CK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device));
  w->ids = m->host_pinned<int>(shape.pairs, can_map ? &w->mapped_ids : nullptr);
  w->input = m->host_pinned<float>(shape.inputs, can_map ? &w->mapped_input : nullptr);
  w->cpu_slots = m->host_pinned<float>(shape.outputs, can_map && m->opt.expert_mapped_output ? &w->mapped_output : nullptr);
  w->ticket = m->host_pinned<uint32_t>(1, can_map && m->opt.expert_ticket ? &w->mapped_ticket : nullptr);
  *w->ticket = 0;
  if (can_map && m->opt.expert_ticket && m->opt.expert_mapped_output && m->opt.expert_cpu_handoff) {
    w->published = m->host_pinned<uint32_t>(1, &w->mapped_published);
    *w->published = 0;
    if (m->opt.expert_cpu_driver)
      w->driver = std::make_unique<ColdDriver>(w->ticket, w->published, m->opt.expert_cpu_spin_us,
                                               [ws = w.get()](const ColdDriver::Visit& v, double waited) {
                                                 cold_visit_host(*ws, v, waited);
                                               });
  }
  w->gpu_slots = m->alloc<float>(shape.outputs);
  w->ones = m->alloc<float>(shape.pairs);
  std::vector<float> ones(shape.pairs, 1.f);
  CK(cudaMemcpy(w->ones, ones.data(), shape.pairs * sizeof(float), cudaMemcpyHostToDevice));
  w->act.resize(shape.activations);
  w->gu_q8.resize((shape.inputs + 31) / 32);
  w->down_q8.resize((shape.activations + 31) / 32);
  m->host_bytes += shape.quant_bytes();
  w->cold.reserve(shape.pairs);
  m->host_bytes += shape.activations * sizeof(float) + shape.pairs * sizeof(int);
  w->handoff.create();
  w->ready.create();
  CK(cudaEventRecord(w->ready, nullptr));
  cold_ = std::move(w);
  if (m->opt.expert_cpu_profile) place_from_profile(m, plan);
  init_cold_executor(m);
}

void OffloadRuntime::init_cold_executor(flyx_bmodel* m) {
  if (!m) return;
  HybridPool* pool = hybrid();
  cold_executor_.bind_hybrid_pool(pool);
  const int opt_share = m->opt.expert_hybrid_share;
  const bool auto_hybrid = opt_share < 0;
  const uint8_t hybrid_share =
      auto_hybrid ? uint8_t(255) : uint8_t(std::clamp((opt_share * 255 + 50) / 100, 0, 255));
  for (auto& blk : m->blocks) {
    auto* f = std::get_if<MoeBlock>(&blk);
    if (!f) continue;
    cold_executor_.bind_layer_mechanics(
        f, ColdLayerMechanics{f->mapped != nullptr, f->cold_gu != nullptr,
                              f->mapped != nullptr && f->mapped->cpu_ok != nullptr && pool != nullptr,
                              f->mapped ? f->mapped->stage_min_rows : INT_MAX});
    if (f->cold_gu) {
      cold_executor_.set_layer_policy(f, {ColdExpertPath::cpu, 255});
    } else if (f->mapped && f->mapped->cpu_ok && pool) {
      if (f->mapped->hybrid_index >= 0) cold_executor_.bind_layer_hybrid_index(f, f->mapped->hybrid_index);
      if (auto_hybrid)
        cold_executor_.init_layer_policy(f, {ColdExpertPath::gpu_and_cpu, hybrid_share});
      else
        cold_executor_.set_layer_policy(f, {ColdExpertPath::gpu_and_cpu, hybrid_share});
    } else {
      if (f->mapped && f->mapped->hybrid_index >= 0) cold_executor_.bind_layer_hybrid_index(f, f->mapped->hybrid_index);
      cold_executor_.set_layer_policy(f, {ColdExpertPath::gpu_reads_ram, 0});
    }
  }
}

// expert_cpu_profile: each layer's resident experts the ones the local decode profile routed to most, from the plan's
// reading of the file (read_cpu_profile, before any session: plain decoding and speculation load the same placement).
// A missing, untrained or other model's profile leaves the placement as it was.
void OffloadRuntime::place_from_profile(flyx_bmodel* m, const LoadLayout& plan) {
  auto& ws = *cold_;
  if (plan.cpu_profile.empty()) return;
  std::lock_guard lock(ws.mutex);
  size_t swaps = 0, layers = 0;
  const auto started = std::chrono::steady_clock::now();
  std::set<const ExpertResidency*> placed;
  try {
    for (size_t k = 0; k < plan.placement_blocks.size(); ++k) {
      const auto* f = &std::get<MoeBlock>(m->blocks.at(size_t(plan.placement_blocks[k])));
      const auto it = ws.placements.find(f->cold_gu.get());
      const auto routes = plan.cpu_profile.find(plan.placement_weights[k]);
      if (it == ws.placements.end() || routes == plan.cpu_profile.end() || !placed.insert(&it->second).second) continue;
      auto& p = it->second;
      if (routes->second.size() != p.order.scores.size()) continue;
      p.order.scores = routes->second;
      const int total = int(p.order.slot.size());
      const size_t changed = p.order.update(
          p.gate_up->first, p.order.scores.data(),
          [&](int hot, int cold) {
            p.gate_up->exchange(hot, cold, total, ws.staging.bounce(0));
            if (p.up) p.up->exchange(hot, cold, total, ws.staging.bounce(0));
            p.down->exchange(hot, cold, total, ws.staging.bounce(0));
          },
          true);
      if (changed) {
        CK(cudaMemcpy(p.slots, p.order.slot.data(), p.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<uint8_t> logical_resident(size_t(total), 0);
        for (int e = 0; e < total; ++e)
          logical_resident[size_t(e)] = p.order.slot[size_t(e)] < p.gate_up->first ? 1 : 0;
        p.router_unit.on_residency_published(logical_resident);
      }
      swaps += changed;
      ++layers;
    }
  } catch (...) {
    ws.failed = true;
    throw;
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  stats_.exchange_seconds += seconds;
  stats_.exchanges += swaps;
  if (m->verbose)
    std::fprintf(stderr,
                 "flyx-cuda: CPU cold experts placed from the local decode profile (%zu layers, %zu exchanges, "
                 "%.1f ms)\n", layers, swaps, seconds * 1e3);
}

void OffloadRuntime::finish_prompt(cudaStream_t stream, int decode_limit, int context_room) {
  if (mapped_) mapped_->finish_prompt(stream, decode_limit, context_room);
}

void OffloadRuntime::start_rounds(cudaStream_t stream) {
  if (mapped_) mapped_->start_rounds(stream);
}

void OffloadRuntime::report_first_decode_routes(int rounds) {
  if (mapped_) mapped_->report_first_decode_routes(rounds);
}

uint64_t OffloadRuntime::gather_gen() const { return mapped_ ? mapped_->gather_gen() : 0; }

HybridPool* OffloadRuntime::hybrid() const {
  return paged_hybrid_ ? paged_hybrid_ : (mapped_ ? mapped_->hybrid() : nullptr);
}

bool OffloadRuntime::has_hybrid_down() const {
  return paged_hybrid_ ? paged_hybrid_down_ : (mapped_ && mapped_->has_hybrid_down());
}

bool OffloadRuntime::has_dynamic_hybrid_down() const {
  // Deterministic paged hybrid locks whole-pair mode permanently and never toggles between gate|up-only and whole-pair
  // CUDA graphs at runtime; only legacy mapped HybridTuner needs room for both graphs simultaneously.
  return !paged_hybrid_ && mapped_ && mapped_->has_hybrid_down();
}

int OffloadRuntime::hybrid_K() const {
  return paged_hybrid_ ? paged_hybrid_K_ : (mapped_ ? mapped_->hybrid_K() : 0);
}

int OffloadRuntime::hybrid_N() const {
  return paged_hybrid_ ? paged_hybrid_N_ : (mapped_ ? mapped_->hybrid_N() : 0);
}

void OffloadRuntime::set_paged_hybrid(HybridPool* pool, bool has_down, int hybrid_K, int hybrid_N) {
  paged_hybrid_ = pool;
  paged_hybrid_down_ = pool && has_down;
  paged_hybrid_K_ = pool ? hybrid_K : 0;
  paged_hybrid_N_ = pool ? hybrid_N : 0;
  cold_executor_.bind_hybrid_pool(pool);
}

void OffloadRuntime::hybrid_wake(bool hands_off) const {
  if (auto* pool = hybrid()) pool->wake(hands_off);
}

bool OffloadRuntime::request_boundary(int begin, cudaStream_t stream) {
  const bool applied = mapped_ ? mapped_->request_boundary(begin, stream) : begin != 2;
  if (cold_ && begin == 1) {
    std::lock_guard lock(cold_->mutex);
    cold_->user_started = true;
  }
  return applied;
}

int OffloadRuntime::set_expert_residency(flyx_bmodel* m, int experts, flyx_residency_cost* out) {
  return mapped_ ? mapped_->set_resident(m, experts, out) : 2;  // cold experts on the CPU or exchanged
}

void OffloadRuntime::take_cold_error(const flyx_seq* sequence) {
  if (cold_ && cold_->driver) cold_->driver->take_error(sequence);
}

bool OffloadRuntime::cold_error_pending(const flyx_seq* sequence) {
  return cold_ && cold_->driver && cold_->driver->has_error(sequence);
}

void OffloadRuntime::reset_cold_driver(const flyx_seq* sequence) {
  if (!cold_ || !cold_->driver) return;
  std::lock_guard submit(cold_->submit_mutex);
  cold_->driver->reset(sequence);
}

int OffloadRuntime::expert_cold_routes(int rows, double* out, int n_out) {
  if (mapped_) return mapped_->cold_routes(rows, out, n_out);
  if (!cold_ || n_out <= 0 || rows <= 0) return 0;
  // The CPU path's: each placed layer's experts in its placement's order (its scores, most first: the experts it keeps
  // on the device at a count are the first ones), the routes past the first n that `rows` rows take, every visit of a
  // layer counted, as ExpertAddressSpace::cold_routes counts the mapped path's.  A layer the placement does not track
  // (expert_adapt off, no staging bank) is not counted: 0 where none is.
  std::lock_guard lock(cold_->mutex);
  int most = 0;
  for (const auto& [_, p] : cold_->placements) most = std::max(most, int(p.order.scores.size()));
  if (!most) return 0;
  const int n = std::min(n_out, most + 1);
  std::fill(out, out + n, 0.0);
  for (const auto& [_, p] : cold_->placements) {
    const std::vector<double> tail = route_tail(p.order.scores, p.top_k, rows);
    const int e = int(tail.size()) - 1;
    for (int experts = 0; experts < n; ++experts) out[experts] += double(p.visits) * tail[size_t(std::min(experts, e))];
  }
  return n;
}

ExpertResidency::ExpertResidency(const MoeBlock& f)
    : gate_up(f.cold_gu),
      up(f.cold_up),
      down(f.cold_down),
      order(f.n_experts),
      top_k(f.top_k),
      router_unit(size_t(std::max(0, f.n_experts))) {
  if (f.n_experts > 0 && gate_up) {
    std::vector<uint8_t> logical_resident(size_t(f.n_experts), 0);
    for (int e = 0; e < f.n_experts; ++e) logical_resident[size_t(e)] = order.slot[size_t(e)] < gate_up->first ? 1 : 0;
    router_unit.on_residency_published(logical_resident);
  }
}

int OffloadRuntime::cold_expert_host_copy(const MoeBlock& moe, int expert) const {
  if (!cold_ || !moe.cold_gu || !moe.cold_down || expert < 0 || expert >= moe.n_experts) return -1;
  std::lock_guard lock(cold_->mutex);
  const auto has_host_matrix = [](const std::shared_ptr<ColdMatrix>& mat, int slot) -> int {
    if (!mat) return 1;
    if (mat->archive_data() != nullptr) return 1;
    return slot >= mat->first ? 1 : 0;
  };
  int slot = expert;
  if (const auto it = cold_->placements.find(moe.cold_gu.get());
      it != cold_->placements.end() && expert < int(it->second.order.slot.size())) {
    slot = it->second.order.slot[size_t(expert)];
  }
  const int gu = has_host_matrix(moe.cold_gu, slot);
  const int up = has_host_matrix(moe.cold_up, slot);
  const int dn = has_host_matrix(moe.cold_down, slot);
  return (gu == 1 && up == 1 && dn == 1) ? 1 : 0;
}

int OffloadRuntime::cold_router_hits(const MoeBlock& moe, uint64_t* out_distinct, uint64_t* out_rows,
                                     uint64_t* per_expert, int32_t n_per_expert) const {
  if (!cold_ || !moe.cold_gu || moe.n_experts <= 0) return -1;
  std::lock_guard lock(cold_->mutex);
  const auto it = cold_->placements.find(moe.cold_gu.get());
  if (it == cold_->placements.end() || !it->second.counts || int(it->second.order.slot.size()) != moe.n_experts)
    return -1;
  const ExpertResidency& p = it->second;
  const int n = moe.n_experts;
  std::vector<uint32_t> live(size_t(n), 0);
  if (cudaMemcpy(live.data(), p.counts, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
  const int first = p.gate_up ? p.gate_up->first : 0;
  return p.router_unit.summarize(
      p.order.slot, live.data(), nullptr, [first](size_t slot) { return int(slot) < first; }, out_distinct, out_rows,
      per_expert, n_per_expert);
}

std::shared_lock<std::shared_mutex> OffloadRuntime::expert_reads() {
  return mapped_ ? mapped_->reading() : std::shared_lock<std::shared_mutex>();
}

void OffloadRuntime::on_session_open(flyx_bmodel* m, cudaStream_t stream) {
  if (mapped_) mapped_->open();
  if (!cold_) return;
  auto& ws = *cold_;
  std::lock_guard submit(ws.submit_mutex);
  if (ws.driver) ws.driver->drain();
  std::lock_guard lock(ws.mutex);
  if (ws.failed) throw std::runtime_error("expert exchange failed on this model");
  maintain_locked(m, ws);
  CK(cudaStreamWaitEvent(stream, ws.ready));
  ++ws.sessions;
}

void OffloadRuntime::maintain(flyx_bmodel* m) {
  if (!cold_) return;
  std::lock_guard submit(cold_->submit_mutex);
  if (cold_->driver) cold_->driver->drain();
  std::lock_guard lock(cold_->mutex);
  maintain_locked(m, *cold_);
}

void OffloadRuntime::maintain_locked(flyx_bmodel* m, ColdWorkspace& ws) {
  if (ws.sessions || !ws.pending_counts) return;
  CK(cudaEventSynchronize(ws.ready));
  if (!ws.user_started) {
    // Routes of the load's calibration passes only (raw API, before any request): an engine with a drafter times
    // other passes than plain decoding's, and on the CPU an expert's arithmetic depends on where it is, so they
    // must not move one (Gate 4).
    clear_calibration_routes(
        ws.placements, [](auto& p) { CK(cudaMemset(p.counts, 0, p.order.counts.size() * sizeof(uint32_t))); },
        [&] { CK(cudaEventRecord(ws.ready, nullptr)); });  // The next pass writes counts on a non-blocking stream.
    ws.pending_counts = false;
    return;
  }
  size_t swaps = 0;
  const auto started = std::chrono::steady_clock::now();
  try {
    for (auto& [_, p] : ws.placements) {
      auto& o = p.order;
      CK(cudaMemcpy(o.counts.data(), p.counts, o.counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < o.counts.size(); ++i) p.router_unit.record_drained(i, o.counts[i]);
      CK(cudaMemset(p.counts, 0, o.counts.size() * sizeof(uint32_t)));
      o.observe();
    }
    for (auto& [_, p] : ws.placements) {
      const int total = int(p.order.slot.size());
      const size_t changed = p.order.update(p.gate_up->first, p.order.scores.data(), [&](int hot, int cold) {
        p.gate_up->exchange(hot, cold, total, ws.staging.bounce(0));
        if (p.up) p.up->exchange(hot, cold, total, ws.staging.bounce(0));
        p.down->exchange(hot, cold, total, ws.staging.bounce(0));
      });
      if (changed) {
        CK(cudaMemcpy(p.slots, p.order.slot.data(), p.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<uint8_t> logical_resident(size_t(total), 0);
        for (int e = 0; e < total; ++e)
          logical_resident[size_t(e)] = p.order.slot[size_t(e)] < p.gate_up->first ? 1 : 0;
        p.router_unit.on_residency_published(logical_resident);
      }
      swaps += changed;
    }
    CK(cudaEventRecord(ws.ready, nullptr));  // Publish the exchanged planes, slot maps and count resets.
    CK(cudaEventSynchronize(ws.ready));
  } catch (...) {
    // An interrupted pair exchange must never expose the old logical map to a new session.
    ws.failed = true;
    throw;
  }
  ws.stats.exchange_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  ws.stats.exchanges += swaps;
  if (ws.stats.verbose) std::fprintf(stderr, "flyx-cuda: promoted %zu experts between sessions\n", swaps);
  ws.pending_counts = false;
}

void OffloadRuntime::on_session_close(flyx_bmodel* m, const flyx_seq* sequence) {
  if (auto* pool = hybrid(); pool && sequence && sequence->own.hybrid_box) {
    pool->remove(sequence->own.hybrid_box);
    HybridVisit v{};
    const bool read =
        m && m->verbose && cudaMemcpy(&v, sequence->own.hybrid_visit, sizeof(v), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (read) {
      const auto t = pool->tune_stats();
      std::fprintf(stderr,
                   "flyx-cuda: hybrid cold experts: a session's layer visits handed the CPU %u times, %u of them "
                   "computed by the GPU (late or refused); the online take: %llu answers measured, %llu late, %llu "
                   "slow, raised %llu, lowered %llu, %llu probes, share %d%% to %d%%; cap %d%% (lowest %d%%), %llu "
                   "trials, %llu moved\n",
                   v.handed, v.landed_late, (unsigned long long)t.visits, (unsigned long long)t.late,
                   (unsigned long long)t.slow, (unsigned long long)t.raised, (unsigned long long)t.lowered,
                   (unsigned long long)t.probes, t.low > t.high ? 0 : (t.low * 100 + 127) / 255,
                   (t.high * 100 + 127) / 255, (t.cap * 100 + 127) / 255, (t.cap_low * 100 + 127) / 255,
                   (unsigned long long)t.trials, (unsigned long long)t.moves);
    }
    if (m && m->verbose && pool->timed()) {
      const auto t = pool->tune_stats();
      std::fprintf(stderr,
                   "flyx-cuda: hybrid per token: %llu rounds plain (%.3f s), %llu probes from zero, %llu trials, "
                   "%llu moved, cap %d%%; the trials spent %.3f ms of their budget; mode %s, %llu mode trials, "
                   "%llu moved, the last %d pairs, the other mode %+.2f%% (t %.1f)\n",
                   (unsigned long long)t.plain_rounds, t.plain_ns * 1e-9, (unsigned long long)t.zero_probes,
                   (unsigned long long)t.trials, (unsigned long long)t.moves, (t.cap * 100 + 127) / 255,
                   t.explore_ns * 1e-6, t.whole ? "whole pairs" : "gate|up", (unsigned long long)t.mode_trials,
                   (unsigned long long)t.mode_moves, t.mode_pairs, 100 * t.mode_effect, t.mode_t);
    }
  }
  if (mapped_) mapped_->close(sequence);
  if (!cold_) return;
  auto& ws = *cold_;
  std::lock_guard submit(ws.submit_mutex);
  if (ws.driver) {
    ws.driver->drain();  // its rounds' visits, before their stream and the owner's fence go
    ws.driver->forget(sequence);
  }
  std::lock_guard lock(ws.mutex);
  if (sequence && ws.owner_sequence == sequence) {
    if (cudaEventRecord(ws.ready, ws.owner) != cudaSuccess) {
      cudaStreamSynchronize(ws.owner);
      ws.failed = true;
    }
    ws.owner = nullptr;
    ws.owner_sequence = nullptr;
  }
  if (--ws.sessions == 0 && ws.stats.verbose && ws.stats.decode_slots > ws.stats.last_decode_slots) {
    const auto slots = ws.stats.decode_slots - ws.stats.last_decode_slots;
    const auto cold = ws.stats.decode_cold - ws.stats.last_decode_cold;
    std::fprintf(stderr, "flyx-cuda: session decode expert cache hit rate %.2f%% (%llu/%llu routed slots)\n",
                 100. * (slots - cold) / slots, static_cast<unsigned long long>(slots - cold),
                 static_cast<unsigned long long>(slots));
    ws.stats.last_decode_slots = ws.stats.decode_slots;
    ws.stats.last_decode_cold = ws.stats.decode_cold;
  }
}

}  // namespace flyx::cuda
