// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The core's layouts taken: addresses reserved for one, the weights placed as another says, and the plan of a prompt or
// of the decode rounds entered.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/kept_state.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace flyx::cuda {

void drain_model_weight_streams(flyx_bmodel* m) {
  if (!m) return;
  if (m->paged) m->paged->executor().drain();
  paged::drain_paged_weight_streams(m);
  if (m->batch) {
    if (m->batch->st) CK(cudaStreamSynchronize(m->batch->st));
    if (m->batch->side.st) CK(cudaStreamSynchronize(m->batch->side.st));
    m->batch->drain_seq_sides();
  }
  {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    for (flyx_seq* seq : m->active_seqs) {
      if (seq) seq->drain();
    }
  }
  paged::sync_expert_cache(m);  // the rounds are done: the object table names the experts they left on the device
}

size_t compute_live_pinned_ceiling(const flyx_bmodel* m) {
  uint64_t pin_use = 0, pin_cap = 0;
  if (host_pinned(&pin_use, &pin_cap) != 0 || pin_cap == 0) return std::numeric_limits<size_t>::max();
  const size_t gran = vmm_supported() ? vmm_granularity() : size_t(1);
  // Reserve 256 MiB below live OS pinned headroom for stage_ring / bounce allocations outside host_pool_
  // so retiring single-copy weights spill cleanly to PageablePool instead of tripping WDDM pinned OOM.
  const uint64_t pin_margin = uint64_t(256) << 20;
  const uint64_t pin_room = pin_cap > pin_use + pin_margin ? (pin_cap - pin_use - pin_margin) : 0;
  const size_t cur_host_created = m->paged->host_pool().created_bytes() +
                                  m->paged->transfer_engine().total_accounted_pinned_bytes();
  const size_t pool_ceiling =
      cur_host_created > std::numeric_limits<size_t>::max() - size_t(pin_room)
          ? std::numeric_limits<size_t>::max()
          : (cur_host_created + size_t(pin_room));
  const size_t bounded = std::min(pool_ceiling, m->paged->observed_pinned_ceiling());
  return (bounded / gran) * gran;
}

namespace {

// A layout from the core with its objects as the backend packs them: a weight that packs smaller than the core thought
// takes its size, and the slots and spans that hold it are cut to match.
struct MeasuredLayout {
  flyx_res_layout layout;  // reads the vectors below where they are filled
  std::vector<flyx_res_object> objects;
  std::vector<flyx_res_piece> spans;
  std::vector<flyx_res_slot> slots;
  MeasuredLayout(flyx_bmodel* m, const flyx_res_layout& given);
  MeasuredLayout(const MeasuredLayout&) = delete;
  MeasuredLayout& operator=(const MeasuredLayout&) = delete;
};

MeasuredLayout::MeasuredLayout(flyx_bmodel* m, const flyx_res_layout& given) : layout(given) {
  if (!given.objects || given.n_objects == 0) return;
  objects.assign(given.objects, given.objects + given.n_objects);
  paged::probe_packed_weight_bytes(m, &objects);
  layout.objects = objects.data();
  std::unordered_map<int32_t, uint64_t> shrunk_bytes;
  for (uint32_t i = 0; i < given.n_objects; ++i) {
    if (objects[i].bytes < given.objects[i].bytes) shrunk_bytes.emplace(objects[i].id, objects[i].bytes);
  }
  // Clip core-assigned resident slots alongside resident_spans so first-pack pool slots and fixed-VA checks match
  // the shrunken logical_bytes (shrinking a slot preserves alignment and cannot introduce slot overlaps).
  if (!shrunk_bytes.empty() && given.resident && given.n_resident > 0) {
    slots.assign(given.resident, given.resident + given.n_resident);
    for (flyx_res_slot& slot : slots) {
      const auto it = shrunk_bytes.find(slot.object);
      if (it != shrunk_bytes.end() && slot.bytes > it->second) slot.bytes = it->second;
    }
    layout.resident = slots.data();
  }
  if (!shrunk_bytes.empty() && given.resident_spans && given.n_resident_spans > 0) {
    spans.assign(given.resident_spans, given.resident_spans + given.n_resident_spans);
    for (flyx_res_piece& fp : spans) {
      const auto it = shrunk_bytes.find(fp.object);
      if (it == shrunk_bytes.end()) continue;
      const uint64_t new_b = it->second;
      if (fp.offset >= new_b) {
        fp.offset = 0;
        fp.bytes = 0;
      } else if (fp.bytes > new_b - fp.offset) {
        fp.bytes = new_b - fp.offset;
      }
    }
    layout.resident_spans = spans.data();
  }
}

// The CPU threads the model's staging copies take beside the GPU's DMA: its DDR envelope's, once plan_facts measured it
// (0 before), for the placement or the passes that follow.
void stage_beside_dma(flyx_bmodel* m) {
  std::lock_guard<std::mutex> lock(m->plan_rates_mu);
  m->paged->transfer_engine().set_stripes_beside_dma(size_t(threads_beside_gpu_reads(m->ddr)));
}

// Why a layout or pass plan is not taken at all (the call's error, set), 0 where it is.
int refused(const flyx_bmodel* m, const void* given, const std::string& at, const char* what) {
  if (!m) return fail(at + "null model");
  if (!given) return fail(at + "null " + what);
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail(at + "CUDA VMM is not supported on this device");
  return 0;
}

// reserve_resources and place_weights: `take` binds a layout from the core as the backend measures it, once `ready`
// (0, or the call's error) has run.  The model's weight streams drain first where a plan of another phase than the
// call's is bound.
template <class Ready, class Take>
int take_layout(flyx_bmodel* m, const flyx_res_layout* given, const char* op, uint32_t phase, Ready&& ready,
                       Take&& take) {
  const std::string at = std::string(op) + ": ";
  if (const int code = refused(m, given, at, "layout"); code != 0) return code;
  // Both locks are held through the handler: launch, prefill, rewind and checkpoint read the plan it clears under
  // residency_mu shared, and every other user of the direct K/V holds it gives back takes prefill_mu.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  // Under the exclusive lock, so no graph captured beside the call (residency_mu shared) records the new value against
  // the layout it replaces.  A call refused before this point changes nothing bound.
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);
  try {
    paged::ensure_runtime(m);
    if (paged::has_paged_weights(m) && m->paged->has_plan() && m->paged->plan_phase() != phase)
      drain_model_weight_streams(m);
    if (const int rc = ready()) return rc;
    const void* arena = m->paged->objects().arena().ptr();
    const MeasuredLayout measured(m, *given);
    take(measured.layout);
    if (arena && m->paged->objects().arena().ptr() != arena)
      throw std::logic_error(at + "fixed DevicePool VA unexpectedly relocated");
    if (given->out_object_bytes)
      for (size_t i = 0; i < measured.objects.size(); ++i) given->out_object_bytes[i] = measured.objects[i].bytes;
    if (given->out_active_classes_mask) *given->out_active_classes_mask = m->paged->active_classes_mask();
    return 0;
  } catch (const std::exception& e) {
    if (m->paged && !paged::has_paged_weights(m)) {
      m->paged->clear();
      paged::on_paged_plan_cleared(m);
    }
    return fail_exception(e, at);
  }
}

constexpr size_t kUnbounded = std::numeric_limits<size_t>::max();
constexpr uint32_t kPrefillPhase = 0, kDecodePhase = 1;

int fail_entering(const std::exception& e, const std::string& at) {
  const int code = fail_exception(e, at);
  return code == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : code;
}

// What still runs on the weights the plan moves, done: the streams on this model that can access migrating weight
// objects, and only when the resident pin set or bound weight base pointers actually change (B3: never
// cudaDeviceSynchronize).
void drain_for_plan(flyx_bmodel* m, const flyx_res_pass_plan& plan, uint32_t phase) {
  // A prefill plan may stream the block drafter's weights its context step reads, which have no device pages
  // outside that plan's steps: the rows every sequence kept (flyx_seq::KeptTaps) settle first, on the decode
  // layout's weights, and the drain waits for them.  A prefill pass then has none to settle.
  if (phase == kPrefillPhase && m->kept_tap_rows > 0) {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    for (flyx_seq* seq : m->active_seqs) settle_kept(seq);
  }
  const bool other_phase = m->paged->has_plan() && m->paged->plan_phase() != phase;
  if (paged::has_paged_weights(m) &&
      (paged::expert_cache_dirty(m) || other_phase || paged::plan_changes_paged_weights(m, &plan, phase)))
    drain_model_weight_streams(m);
  if (m->prefill_ev && other_phase) CK(cudaEventSynchronize(m->prefill_ev));
}

// The bytes of the buffers a prompt's passes carry rows between that the model does not have yet.
size_t missing_carried_bytes(const flyx_bmodel* m, const flyx_res_pass_plan& plan) {
  const int rows = plan.pass_rows > 0 && plan.pass_rows < plan.rows ? plan.pass_rows : plan.rows;
  LayerMajor lm{};
  if (plan.order == 1 && plan.sub_rows > 0 && rows > plan.sub_rows) lm = prefill_layout(m, rows, plan.sub_rows, lm);
  const size_t granule = vmm_granularity();
  const size_t wanted = (prefill_carried_bytes(m, rows, lm, nullptr) + granule - 1) / granule * granule;
  size_t held = m->owned_prefill_bytes.load(std::memory_order_relaxed);
  if (held == 0 && rows <= m->prefill_rows && (lm.sub_rows > 0) == m->prefill_lm_active) held = m->prefill_mem.bytes();
  return wanted > held ? wanted - held : 0;
}

// The most the device pool may take for a prompt's plan: what is free and what the pool has for this session, less what
// stays outside it.
size_t prompt_pool_ceiling(const flyx_bmodel* m, const flyx_res_pass_plan& plan) {
  size_t free = 0, total = 0;
  if (plan.rows <= 0 || !gpu_memory(&free, &total)) return kUnbounded;
  // The backend's own floor: the reserve the core keeps (--vram-reserve's) is off plan.device_budget_bytes.
  size_t outside = wddm_budget_reserve(free, device_reserve_floor());
  if (plan.carried_prefill_bytes == 0) outside += missing_carried_bytes(m, plan) + (size_t(256) << 20);
  const size_t created = m->paged->device_pool().created_bytes();
  const size_t others = m->external_pool_bytes.load(std::memory_order_relaxed) +
                        m->paged->other_session_device_bytes(plan.session_id);
  const size_t room = free + (created > others ? created - others : 0);
  return room > outside ? room - outside : 0;
}

// Reclaim single-copy host spans freed by bind_active_class_objects() outside Request 1's TTFT:
// enter_decode()/enter_prefill() ran before bind populated newly-resident single-copy objects and
// released their host backing into HostSpanPool. On load (session_id == 0) return those one-time
// load-staging granules immediately; on live sessions trim only when created bytes exceed the live
// pinned ceiling / warm pool cap so warm phase-switch handles are retained.
void trim_idle_spans(flyx_bmodel* m, const flyx_res_pass_plan& plan, size_t pinned_ceiling) {
  if (m->paged->objects().host_arena(paged::HostTier::pinned).idle_bytes() == 0) return;
  if (plan.session_id == 0) return m->paged->trim_host_pool_reclaiming(0);
  const size_t cap = std::min(pinned_ceiling, m->paged->warm_pinned_cap(plan.pinned_peak_bytes));
  if (cap == kUnbounded) return;
  const size_t outside = m->paged->transfer_engine().total_accounted_pinned_bytes();
  const size_t pool = cap > outside ? cap - outside : 0;
  if (m->paged->host_pool().created_bytes() <= pool) return;
  const size_t lent = m->paged->active_host_lent_bytes();
  m->paged->trim_host_pool_reclaiming(pool > lent ? pool - lent : 0);
}

// The steps of a plan entered, for its report: when each ended, and the driver's mapping calls by then.
struct EnterLog {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = Clock::now(), drained, loaded, bound;
  paged::VmmStats vmm_drained, vmm_loaded;
};

void report_entered(const flyx_bmodel* m, const flyx_res_pass_plan& plan, uint32_t phase, const EnterLog& log) {
  const auto end = EnterLog::Clock::now();
  const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
  using ull = unsigned long long;
  const auto& ld = m->paged->last_load_diag();
  const auto dev = m->paged->device_pool().usage();
  const auto pin = m->paged->host_pool().usage();
  const auto& transfers = m->paged->transfer_engine();
  const auto ts = transfers.staging_stats();
  std::fprintf(stderr, "flyx-cuda: staging totals limit=%zu transient=%zu peak=%llu redirect=%llu "
                       "ring_waits=%llu lease_wait_ns=%llu",
               transfers.transient_pin_limit(), transfers.transient_pinned_bytes(), ull(ts.peak_transient_bytes),
               ull(ts.ring_redirect_bytes), ull(ts.ring_slot_waits), ull(ts.lease_wait_ns));
  for (size_t i = 0; i < ts.kReasons; ++i)
    std::fprintf(stderr, " %s=%llu", paged::staging_fallback_name(paged::StagingFallback(i)),
                 ull(ts.unstaged_bytes[i]));
  std::fputc('\n', stderr);
  std::fprintf(stderr,
               "flyx-cuda: publish bytes device=%d epoch=%llu session=%llu phase=%u walk=%llu budget=%llu limit=%zu "
               "required_arena=%zu outside=%zu mapped=%zu lent=%zu idle=%zu pinned_lent=%zu pinned_idle=%zu "
               "transfer=%zu stage=%zu evicting=%llu held=%zu\n",
               m->paged->device_pool().device(), ull(m->paged->backing_epoch()), ull(plan.session_id), phase,
               ull(plan.held_peak_bytes), ull(plan.device_budget_bytes), ld.device.limit, ld.device.required_arena,
               ld.device.outside_arena, m->paged->stream_arena_mapped_bytes(), dev.lent, dev.idle, pin.lent, pin.idle,
               transfers.total_accounted_pinned_bytes(), m->paged->executor().stage_ring_bytes(),
               ull(ld.async_evict_bytes), m->paged->objects().arena().held_bytes());
  // The load's own driver calls (inside load=[...]); vmm_calls counts the whole publish's, the binds and the trim
  // after the load included.
  const paged::VmmStats load = log.vmm_loaded.since(log.vmm_drained);
  const paged::VmmStats all = m->paged->load_vmm_stats().since(log.vmm_drained);
  std::fprintf(stderr,
               "flyx-cuda: paged publish (phase=%u): total=%.2f ms (drain=%.2f load=%.2f "
               "[map=%llu g/%.2f unmap=%llu g/%.2f acc=%llu g/%.2f create=%.2f rel=%.2f | "
               "lay=%.1f hz=%zu(%.0fM) ret=%zu/%.1f aev=%zu(%.0fM:pin=%.0fM,pg=%.0fM,seg=%zu)/%.2f "
               "promo=%zu(%.0fM) reloc=%zu(%.0fM)/%.1f stepC=%zu(%.0fM)/%.1f retier=%.1f swb=%.1f sring=%.1f] "
               "bind=%.2f trim=%.2f%s) publish vmm_calls map/unmap/access=%llu/%llu/%llu\n",
               phase, ms(log.start, end), ms(log.start, log.drained), ms(log.drained, log.loaded),
               ull(load.map_granules), load.map_ms, ull(load.unmap_granules), load.unmap_ms,
               ull(load.access_granules), load.access_ms, load.create_ms, load.release_ms, ld.layout_ms,
               ld.high_zone_surviving_count, mib(ld.high_zone_surviving_bytes), ld.retire_count, ld.retire_d2h_ms,
               ld.async_evict_count, mib(ld.async_evict_bytes), mib(ld.async_evict_pinned_bytes),
               mib(ld.async_evict_pageable_bytes), ld.async_evict_segments, ld.async_evict_arm_ms,
               ld.promoted_in_place_count, mib(ld.promoted_in_place_bytes), ld.reloc_count, mib(ld.reloc_bytes),
               ld.reloc_d2h_ms, ld.stepc_count, mib(ld.stepc_bytes), ld.stepc_h2d_ms, ld.retier_ms, ld.scratch_wb_ms,
               ld.stage_ring_ms, ms(log.loaded, log.bound), ms(log.bound, end),
               ld.weights_stayed ? " weights=stay" : "", ull(all.map_calls), ull(all.unmap_calls),
               ull(all.access_calls));
}

// A plan that failed on its way in: a model without paged weights holds none from here on; one with them keeps what the
// failure left bound, its idle memory given back and the objects' tiers as they are told to the core.
void leave_failed_plan(flyx_bmodel* m, const flyx_res_pass_plan& plan, const char* op, const std::exception& e) {
  if (!m->paged) return;
  if (!paged::has_paged_weights(m)) {
    m->paged->clear();
    paged::on_paged_plan_cleared(m);
    return;
  }
  if (m->verbose) {
    const auto mib = [](size_t bytes) { return double(bytes) / double(1 << 20); };
    size_t free = 0, total = 0;
    const cudaError_t told = cudaMemGetInfo(&free, &total);
    if (told != cudaSuccess) (void)cudaGetLastError();
    const auto &device = m->paged->device_pool(), &host = m->paged->host_pool();
    std::fprintf(stderr,
                 "flyx-cuda: %s failed (%s): dev_pool=%.1f/%.1fM (free=%.1fM) host_pool=%.1f/%.1fM "
                 "sring=%.1fM cudaMemGetInfo=%d(free=%.1fM)\n",
                 op, e.what(), mib(device.lent_bytes()), mib(device.created_bytes()), mib(device.free_bytes()),
                 mib(host.lent_bytes()), mib(host.created_bytes()), mib(m->paged->executor().stage_ring_bytes()),
                 int(told), mib(free));
  }
  m->paged->reclaim_emergency_pinned_memory(size_t(256) << 20);
  try {
    if (m->paged->device_pool().free_bytes() > 0) m->paged->device_pool().trim(0);
  } catch (...) {
  }
  try {
    m->paged->fill_live_host_tier(plan.objects, plan.n_objects, plan.out_object_host_tier);
  } catch (...) {
  }
  // release_pageable_stage() quiesced the decode dense ring ahead of enter_decode/enter_prefill; re-arm the
  // surviving decode plan's ring so subsequent rounds and seq_size() dry captures still have an active ring.
  paged::restore_decode_dense_ring_after_failed_publish(m);
}

// The plan's objects where it says, the blocks bound to them, and what the layout before left idle given back.
void move_in(flyx_bmodel* m, const flyx_res_pass_plan& plan, uint32_t phase, bool keep_state, EnterLog* log) {
  const bool decode = phase == kDecodePhase;
  if (auto* pool = m->cpu_workers()) pool->quiesce();
  paged::release_pageable_stage(m);
  log->vmm_drained = m->paged->load_vmm_stats();
  const void* arena = m->paged->objects().arena().ptr();
  const size_t pool_ceiling = decode ? kUnbounded : prompt_pool_ceiling(m, plan);
  const size_t pinned_ceiling = compute_live_pinned_ceiling(m);
  if (decode) m->paged->enter_decode(plan, keep_state, pinned_ceiling);
  else m->paged->enter_prefill(plan, keep_state, pool_ceiling, pinned_ceiling);
  if (arena && m->paged->objects().arena().ptr() != arena)
    throw std::logic_error("fixed DevicePool VA unexpectedly relocated");
  log->vmm_loaded = m->paged->load_vmm_stats();
  log->loaded = EnterLog::Clock::now();

  paged::bind_active_class_objects(m, &plan);
  if (decode) paged::settle_paged_weights(m, plan);
  if (decode && (m->paged_any_cpu_decode || m->paged_cache_split_decode))
    if (auto* pool = m->cpu_workers()) pool->resume();
  m->paged->fill_live_host_tier(plan.objects, plan.n_objects, plan.out_object_host_tier);
  log->bound = EnterLog::Clock::now();
  if (plan.out_active_classes_mask) *plan.out_active_classes_mask = m->paged->active_classes_mask();
  if (decode) {
    paged::take_pageable_stage(m);
    m->paged->trim_device_pool_after_decode_bind();
  } else if (plan.carried_prefill_bytes == 0 && m->paged->device_pool().free_bytes() > 0) {
    m->paged->trim_device_pool(0);
  }
  trim_idle_spans(m, plan, pinned_ceiling);
}

int enter_plan(flyx_bmodel* m, const flyx_res_pass_plan* given, uint32_t phase) {
  const char* op = phase == kDecodePhase ? "enter_decode" : "enter_prefill";
  const std::string at = std::string(op) + ": ";
  if (const int code = refused(m, given, at, "pass plan"); code != 0) return code;
  const flyx_res_pass_plan& plan = *given;
  // Both locks are held through the handler, as in take_layout: it clears the plan or, with paged weights,
  // reclaims pinned memory, trims the device pool and reports the objects' live host tiers.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  // The round graphs this decode plan's rounds do not capture: the core gave their room to the plan's weights.  They
  // go before the weights move in (and before prefill_mu: the lock order), and no round captures one from here on;
  // a kind the plan adds is captured once the plan is bound.
  if (const uint32_t dropped = phase == kDecodePhase ? m->capturing_graphs & ~plan.round_graphs : 0u) {
    try {
      drop_round_graphs(m, dropped);
    } catch (const std::exception& e) {
      return fail_exception(e, at);
    }
    m->capturing_graphs &= ~dropped;
  }
  std::lock_guard lock(m->prefill_mu);
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);  // published, or left unknown where it fails (take_layout)
  try {
    paged::ensure_runtime(m);
    stage_beside_dma(m);
    EnterLog log;
    drain_for_plan(m, plan, phase);
    log.drained = EnterLog::Clock::now();
    const bool keep_state = [&] {
      std::lock_guard<std::mutex> slock(m->active_seqs_mu);
      return paged::publish_keeps_state(m->active_seqs, plan.session_id, m->paged->direct_seq(),
                                        [](const flyx_seq& seq) { seq.drain(); });
    }();
    if (m->batch) m->batch->drain_seq_sides();
    try {
      paged::prepare_cpu_cold_experts(m, plan.objects, plan.n_objects, plan.cold_splits, plan.n_cold_splits, op);
    } catch (const std::exception& e) {
      return fail_entering(e, at);  // before anything moved: the layout bound stays
    }
    move_in(m, plan, phase, keep_state, &log);
    if (phase == kDecodePhase)
      m->capturing_graphs = plan.round_graphs & (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH);
    if (m->verbose) report_entered(m, plan, phase, log);
    return 0;
  } catch (const std::exception& e) {
    leave_failed_plan(m, plan, op, e);
    return fail_entering(e, at);
  }
}

}  // namespace

int reserve_resources(flyx_bmodel* m, const flyx_res_layout* layout) {
  return take_layout(m, layout, "reserve_resources", 3u, [] { return 0; },
                     [&](const flyx_res_layout& measured) { m->paged->reserve(measured); });
}

int place_weights(flyx_bmodel* m, const flyx_res_layout* layout) {
  const auto ready = [&] {
    stage_beside_dma(m);
    try {
      paged::prepare_cpu_cold_experts(m, layout->objects, layout->n_objects, layout->cold_splits,
                                      layout->n_cold_splits, "place_weights");
    } catch (const std::exception& e) {
      return fail_exception(e, "place_weights: ");
    }
    if (auto* pool = m->cpu_workers()) pool->quiesce();
    return 0;
  };
  return take_layout(m, layout, "place_weights", 2u, ready, [&](const flyx_res_layout& measured) {
    // ABI 114: core's reader for deferred expert packing, scoped strictly to this call.
    struct PackReads {
      flyx_bmodel* m;
      ~PackReads() { m->file_reads = nullptr; }
    } pack_reads{m};
    m->file_reads = layout->file_reads;
    m->paged->place(measured);
    paged::bind_active_class_objects(m, nullptr);
    m->paged->fill_live_host_tier(measured.objects, measured.n_objects, measured.out_object_host_tier);
    paged::report_dense_parts(m, layout->objects, layout->n_objects, layout->out_object_cpu_mlp_bytes,
                              layout->out_object_lead_bytes);
  });
}

int enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) { return enter_plan(m, plan, kPrefillPhase); }

int enter_decode(flyx_bmodel* m, const flyx_res_pass_plan* plan) { return enter_plan(m, plan, kDecodePhase); }

int prepare_decode_growth(flyx_bmodel* m, uint64_t target_arena_bytes, uint64_t pool_limit_bytes,
                          uint64_t step_bytes, uint64_t* ready_bytes) try {
  if (!m || !ready_bytes) return fail("prepare_decode_growth: missing model or output");
  *ready_bytes = 0;
  if (device_lost()) return fail_device_lost();
  // A launch has released these locks by the time its kernels run. Only the unused tail changes:
  // no drain, change of bindings, or invalidation of graphs using the published prefix.
  std::unique_lock residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  if (!m->paged || !m->paged->has_plan() || m->paged->plan_phase() != kDecodePhase) return 1;
  auto& pool = m->paged->device_pool();
  auto& arena = m->paged->objects().arena();
  const auto usage = pool.usage();
  // As in memory(), external loans are already charged to their owners. Held pages are idle,
  // counted in the pool and available to a K/V draw between any two calls.
  const size_t external = m->external_pool_bytes.load(std::memory_order_relaxed);
  const size_t active = usage.lent - std::min(usage.lent, external);
  const size_t room = pool_limit_bytes > active ? size_t(pool_limit_bytes - active) : 0;
  const size_t granule = pool.granule();
  if (!target_arena_bytes && step_bytes && usage.idle > room) pool.trim(room, nullptr, step_bytes);
  const size_t mapped = arena.mapped_bytes();
  const size_t ready = mapped + arena.held_bytes();
  *ready_bytes = ready;
  if (!target_arena_bytes) return 0;
  if (active + usage.idle > pool_limit_bytes || target_arena_bytes > arena.va_bytes()) return 1;
  if (target_arena_bytes <= ready) return 0;
  const size_t target = vmm::round_up(size_t(target_arena_bytes), granule);
  const size_t step = size_t(step_bytes / granule) * granule;
  if (target - mapped > room || !step) return 1;
  const size_t next = ready + std::min(target - ready, step);
  const size_t needed = next - mapped;
  if (needed > usage.idle && needed - usage.idle > device_spare(pieces_floor())) return 1;
  try {
    arena.ensure(next);
  } catch (...) {
    // ensure takes the held run before acquiring new pages. Restore it even on a partial allocation.
    arena.shrink(mapped);
    pool.trim(usage.idle, nullptr, next - ready);
    throw;
  }
  arena.shrink(mapped);
  *ready_bytes = mapped + arena.held_bytes();
  return 0;
} catch (const OutOfDeviceMemory&) {
  return 1;
} catch (const std::exception& e) {
  return fail_exception(e, "prepare_decode_growth: ");
}

}  // namespace flyx::cuda
