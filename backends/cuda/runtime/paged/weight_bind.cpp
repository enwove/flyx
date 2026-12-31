// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/weight_publish.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/paged/plan_translate.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

namespace {

size_t find_expert_layer_for_moe(const flyx_bmodel* m, const PagedWeightsState& st, const MoeBlock* moe) {
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    for (int blk : st.expert_layers[li].moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) return li;
    }
  }
  return st.expert_layers.size();
}
}  // namespace

flyx_cold_split split_for(const flyx_res_pass_plan* pass, int physical_layer) {
  if (pass && pass->cold_splits && uint32_t(physical_layer) < pass->n_cold_splits)
    return pass->cold_splits[physical_layer];
  return {};
}

WeightPublish::WeightPublish(flyx_bmodel* model, PagedWeightsState& state, const flyx_res_pass_plan* plan)
    : m(model), rt(*model->paged), tbl(rt.objects()), lanes(rt.lanes()), st(state), pass(plan),
      has_steps(!rt.lists().steps.empty()) {
  if (!decode() || !pass || !pass->expert_fill) return;
  const auto& table = rt.manifest_to_table();
  if (pass->n_objects != table.size()) throw std::logic_error("expert fills do not match the published manifest");
  demand.resize(tbl.size());
  for (size_t i = 0; i < table.size(); ++i) {
    const int tid = table[i];
    if (tid >= 0 && pass->expert_fill[i] == FLYX_EXPERT_ON_DEMAND) demand[size_t(tid)] = &pass->expert_fill[i];
  }
}

// Binds a plan whose publish left every weight in its decode slot (PagedRuntime::weights_stayed): each block reads it
// there already, so what is left is the state a plan with nothing cold, streamed or on the CPU sets.
static void bind_stayed_weights(flyx_bmodel* m, PagedWeightsState& st) {
  const PagedRuntime& rt = *m->paged;
  if (st.hybrid_planes_pending) sync_hybrid_planes(st, rt.objects());
  st.hybrid_planes_pending = false;
  if (rt.plan_phase() == 0u) {
    st.initial_high_zone_populated = true;
  } else {
    if (st.dense_cpu_mlp) st.dense_cpu_mlp->release_all();
    st.hist_cached_for_gather = false;
  }
  m->paged_any_cpu_dense_decode = false;
  m->paged_any_cpu_decode = false;
  m->paged_cache_split_decode = false;
  if (st.from_test) return;
  m->pinned_weight_bytes.store(rt.objects().weight_pinned_host_bytes(), std::memory_order_relaxed);
  m->paged_any_pageable_decode = false;
  m->paged_pass_unread = false;
  plan_decode_dense_ring(m, st);
  st.pageable_stage_planned = 0;
  hold_pageable_stage(m, st, 0);
}

// Whether this model's manifest declares any weight objects.
static bool declares_weights(const ObjectTable& tbl) {
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const ObjectRecord& rec = tbl.get(tid);
    if (rec.active && is_weight_class(rec.kind)) return true;
  }
  return false;
}

static PagedWeightsState& migrated_weights(flyx_bmodel* m) {
  if (!m->paged_weights) m->paged_weights.reset(new PagedWeightsState());
  PagedWeightsState& st = *m->paged_weights;
  if (!st.migrated) {
    if (!m->skeleton) throw std::logic_error("paged weights require a skeleton for initial materialization");
    materialize_from_disk(m, st);
  }
  return st;
}

// Finish any in-flight tail-of-pass decode preload jobs and commit their populated tids before checking
// resident_populated / copying any remaining non-overlapped decode-resident weights.
static void finish_tail_preload(PagedRuntime& rt, PagedWeightsState& st) {
  std::vector<RestoreDone> completed;
  std::exception_ptr err = rt.transfers().background().drain(/*stop_low_zone=*/false, &completed);
  // The publish's copies (the critical lane) and the decode work after them follow every copy the lane issued: the
  // restores drain returned and any it stopped part-way (their slots may be reused).
  rt.lanes().order_after_background(FenceStream::kH2DCritical);
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  if (err) std::rethrow_exception(err);
  for (const RestoreDone& done : completed) {
    rt.mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
    st.resident_populated[done.tid] = done.bytes;
  }
}

// Marks the objects the plan's steps pull, before the first step or for the next.
static void find_pulled(WeightPublish& pub) {
  pub.pulled.assign(pub.tbl.size(), 0);
  const auto mark = [&](const std::vector<StepPiece>& pieces) {
    for (const StepPiece& p : pieces) {
      if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < pub.pulled.size()) pub.pulled[size_t(p.object)] = 1;
    }
  };
  const auto& lists = pub.rt.lists();
  mark(lists.pull_before_first);
  for (const auto& step : lists.steps) mark(step.pull_for_next);
}

// Drop resident_populated entries for any object that is no longer resident, was overwritten in the shared pool,
// or whose logical size changed (M4).
static void forget_lost_residents(WeightPublish& pub) {
  std::erase_if(pub.st.resident_populated, [&](const auto& entry) {
    const auto& [tid, bytes] = entry;
    const ObjectRecord& rec = pub.tbl.get(tid);
    if (!pub.resident(tid) || bytes != rec.logical_bytes) return true;
    return rec.is_pool_resident() ? !pub.rt.is_pool_contents_valid(tid, bytes) : rec.mapped_bytes < rec.logical_bytes;
  });
}

bool ResidentWeights::holds(int tid, const ObjectRecord& rec) {
  const size_t n = rec.logical_bytes;
  if (rec.is_pool_resident()) return pub_.rt.is_pool_contents_valid(tid, n);
  auto& populated = pub_.st.resident_populated;
  if (pub_.rt.is_runtime_populated(tid, n)) {
    populated[tid] = n;
    return true;
  }
  const auto it = populated.find(tid);
  return it != populated.end() && it->second == n;
}

bool ResidentWeights::populate(int tid, const uint8_t* host_ptr, bool host_gpu_accessible) {
  if (!pub_.resident(tid)) return false;
  PagedRuntime& rt = pub_.rt;
  const ObjectRecord& rec = pub_.tbl.get(tid);
  const size_t n = rec.logical_bytes;
  if (!holds(tid, rec)) {
    if (!host_ptr)
      throw std::logic_error("paged bind_weights: resident object " + rec.name +
                             " has no host copy (cannot repopulate after eviction)");
    // The lane's later copies into the object follow the evictions still reading its slot (a pinned host copy's
    // D2H; a CPU read of the host copy waits here).
    const size_t pool_off = rec.is_pool_resident() ? rec.resident_pool_offset : ObjectRecord::kNoPoolOffset;
    (void)pub_.lanes.h2d([&](cudaStream_t s) {
      wait_evictions_before_copy(rt, s, tid, pool_off, n, host_gpu_accessible);
      if (host_gpu_accessible) copy_resident_object(rt, tid, host_ptr, n, true, s);
    });
    if (!host_gpu_accessible) {
      pageable_.push_back({tid, host_ptr, n});
      pageable_bytes_ += n;
    }
    if (rec.is_pool_resident()) rt.mark_pool_contents_valid(tid, rec.resident_pool_offset, n);
    else rt.mark_runtime_populated(tid, n);
    pub_.st.resident_populated[tid] = n;
    pub_.any_copy = true;
    copied_bytes_ += n;
  }
  // Single-copy ownership (M2/M3): once this resident object is populated on GPU, release its host backing
  // right after the critical lane synchronizes — except low-prefix dual-copy pool weights kept for 0-D2H prefill.
  if (!pub_.st.from_test && rec.release_host_on_move && rec.has_host_backing() && !rt.is_dual_copy_host(tid))
    release_.push_back(tid);
  return true;
}

void ResidentWeights::copy_pageable() {
  for (; queued_ < pageable_.size(); ++queued_) {
    const Pageable& p = pageable_[queued_];
    (void)pub_.lanes.h2d([&](cudaStream_t s) { copy_resident_object(pub_.rt, p.tid, p.host_ptr, p.bytes, false, s); });
  }
}

ResidentWeights::~ResidentWeights() {
  for (; queued_ < pageable_.size(); ++queued_) {
    const int tid = pageable_[queued_].tid;
    pub_.rt.forget_contents(tid);
    pub_.st.resident_populated.erase(tid);
  }
}

void ResidentWeights::release_hosts() {
  if (release_.empty()) return;
  const std::unordered_set<int> released(release_.begin(), release_.end());
  for (int tid : released) pub_.tbl.release_host_backing(tid);
  // Refresh cached host_ptr / dev_hosts on any expert layer whose resident experts released host backing.
  bool uploaded = false;
  for (ExpertLayer& el : pub_.st.expert_layers) {
    bool touched = false;
    for (ExpertGroupEntry& ge : el.groups) {
      if (released.count(ge.tid) == 0) continue;
      refresh_expert_group_host(ge, pub_.tbl.get(ge.tid), pub_.st.from_test);
      touched = true;
    }
    if (touched && upload_layer_dev_hosts(pub_.lanes, el)) uploaded = true;
  }
  if (uploaded) pub_.lanes.sync(FenceStream::kH2DCritical);
  pub_.hosts_changed = true;
  pub_.m->pinned_weight_bytes.store(pub_.tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
}

namespace {

// The decode expert cache (expert_cache.h) is the plan's being bound: its slots are the residents bound here.  A bind
// that throws leaves no layer live, none planning on tables it did not upload.
class CacheRebind {
 public:
  CacheRebind(flyx_bmodel* m, PagedWeightsState& st) : m_(m), st_(st) { retire_expert_cache(st); }
  ~CacheRebind() {
    if (bound_) return;
    retire_expert_cache(st_);
    for (Block& b : m_->blocks)
      if (auto* moe = std::get_if<MoeBlock>(&b)) {
        moe->paged_cache = nullptr;
        moe->paged_cache_handed = nullptr;
      }
  }
  CacheRebind(const CacheRebind&) = delete;
  CacheRebind& operator=(const CacheRebind&) = delete;

  void upload(WeightPublish& pub) {
    if (!upload_expert_cache(m_, st_)) return;
    pub.any_copy = true;
    if (m_->verbose && !std::exchange(st_.expert_cache.told, true))
      std::fprintf(stderr, "flyx-cuda: decode expert cache: %d layers, %zu experts the rounds may replace (%.1f MiB)\n",
                   st_.expert_cache.live_layers, st_.expert_cache.live_slots,
                   double(st_.expert_cache.slot_bytes) / double(1 << 20));
  }
  void done() { bound_ = true; }

 private:
  flyx_bmodel* const m_;
  PagedWeightsState& st_;
  bool bound_ = false;
};

// The decode's weights in the shared pool outside the prefill's arena, filled by the first prefill publish.
struct HighZone {
  std::unordered_map<int, uint8_t*> at;  // by table id
  size_t copied_bytes = 0;
};

// When publishing prefill (phase 0) with the shared phase pool active, pre-populate any decode-resident weight
// objects in the high zone (the pool outside the prefill's arena) that are not yet valid in VRAM.  On load's
// phase=0 publish this populates the high zone ONCE outside request 0's timer; on warm phase=1 -> phase=0
// transitions every high-zone object is already valid so 0 bytes are copied and warm passes have 0 tail drain.
HighZone fill_high_zone(WeightPublish& pub) {
  HighZone zone;
  PagedRuntime& rt = pub.rt;
  uint8_t* const pool = pub.tbl.stream_arena_ptr();
  if (rt.plan_phase() != 0u || !rt.has_shared_phase_pool() || !pool || pub.st.initial_high_zone_populated) return zone;
  pub.st.initial_high_zone_populated = true;
  const auto slots = rt.high_zone_decode_pool_weights();
  if (slots.empty()) return zone;
  const auto hosts = build_weight_host_map(pub.st, pub.tbl);
  for (const auto& slot : slots) {
    uint8_t* const to = pool + slot.offset;
    zone.at[slot.tid] = to;
    if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
    const auto host = hosts.find(slot.tid);
    if (host == hosts.end() || !host->second.ptr) continue;
    const WeightHostRef from = host->second;
    (void)pub.lanes.h2d([&](cudaStream_t s) {
      wait_evictions_before_copy(rt, s, slot.tid, slot.offset, slot.bytes, from.gpu_accessible);
      copy_resident_bytes(to, from.ptr, slot.bytes, from.gpu_accessible, rt.transfer_engine(), s);
    });
    rt.mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
    pub.any_copy = true;
    zone.copied_bytes += slot.bytes;
  }
  return zone;
}

// Whether the decode plan the load chose hands experts it does not keep on the device to the CPU.
bool decode_uses_cpu(const WeightPublish& pub) {
  std::unordered_set<int> kept;
  for (const auto& hold : pub.rt.last_decode_resident_holds()) kept.insert(hold.object);
  for (const ExpertLayer& el : pub.st.expert_layers) {
    for (const ExpertGroupEntry& ge : el.groups) {
      if (ge.host_ptr && ge.gpu_accessible && kept.count(ge.tid) == 0 &&
          pub.tbl.get(ge.tid).compute_target == FLYX_RES_COMPUTE_CPU)
        return true;
    }
  }
  return false;
}

// Run the one-time paged gather probe and pre-start the CPU hybrid worker pool during load (phase=0) using the
// already-populated high-zone decode experts so Request 0's phase=0 -> phase=1 transition never pays ~30 ms of
// probe + thread-pool creation latency inside prefill wall-clock.
void prepare_first_decode(WeightPublish& pub, const HighZone& zone) {
  PagedWeightsState& st = pub.st;
  if (st.from_test || zone.at.empty() || st.expert_layers.empty()) return;
  // A failure to start the workers is the decode plan's to refuse when it is published (prepare_cpu_cold_experts),
  // not this prefill publish's.
  if (!st.workers() && decode_uses_cpu(pub)) (void)ensure_paged_hybrid_pool(pub.m, st);
  if (!st.paged_gather_measured) measure_paged_gather(pub.m, st, &zone.at);
}

// What the model says of the bound plan, and the pageable expert stage its rounds take: taken by the publish once the
// pool gave back the pages the plan does not hold (take_pageable_stage); any plan but a decode one holds none.
void publish_facts(WeightPublish& pub, const ColdExperts& cold) {
  flyx_bmodel* const m = pub.m;
  PagedWeightsState& st = pub.st;
  m->paged_any_cpu_decode = pub.decode() && cold.any_cpu;
  m->paged_cache_split_decode = pub.decode() && cold.cache_split;
  if (st.from_test) return;
  m->pinned_weight_bytes.store(pub.tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  m->paged_any_pageable_decode = pub.decode() && cold.any_pageable;
  m->paged_pass_unread = pub.decode() && cold.pass_unread;
  plan_decode_dense_ring(m, st);
  st.pageable_stage_planned = pub.decode() ? cold.stage_bytes : 0;
  if (st.pageable_stage_planned == 0) hold_pageable_stage(m, st, 0);
  if (m->verbose && st.pageable_stage_planned > 0)
    std::fprintf(stderr,
                 "flyx-cuda: pageable expert stage %.1f MiB (rounds of %d rows; experts read from host memory: %d "
                 "pageable, %d pinned)\n",
                 double(cold.stage_bytes) / double(1 << 20), cold.stage_rows, cold.pageable, cold.pinned);
}

void publish_epochs(WeightPublish& pub) {
  if (!pub.decode()) {
    if (pub.pointers_changed && pub.rt.plan_phase() != 0u)
      pub.m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (!pub.st.from_test && !pub.st.paged_gather_measured && !pub.st.expert_layers.empty())
    measure_paged_gather(pub.m, pub.st);
  update_paged_gather_flags(pub.m, pub.st, &pub.pointers_changed);
  publish_decode_signature(pub);
}

double mib(size_t bytes) { return double(bytes) / double(1 << 20); }

void report_tail_preload(WeightPublish& pub, const ResidentWeights& residents, double ms) {
  PagedWeightsState& st = pub.st;
  std::fprintf(stderr,
               "flyx-cuda: paged weights populated %.1f MiB (pageable %.1f MiB) in %.2f ms (tail-overlapped %.1f / "
               "%.1f MiB, headroom %.1f MiB)\n",
               mib(residents.copied_bytes()), mib(residents.pageable_bytes()), ms, mib(st.tail_preloaded_bytes),
               mib(st.tail_scheduled_bytes), mib(st.tail_headroom_bytes));
  const RestoreTelemetry& tel = pub.rt.transfers().background().telemetry();
  std::fprintf(stderr,
               "flyx-cuda: tail preload chunks %llu (%.1f MiB, last %.1f MiB at %.2f GB/s measured), waits: %llu "
               "behind critical pulls %.2f ms, %llu pacing %.2f ms\n",
               (unsigned long long)tel.chunks.load(), double(tel.bytes.load()) / double(1 << 20),
               double(tel.chunk_bytes.load()) / double(1 << 20), double(tel.link_bytes_per_ms.load()) / 1e6,
               (unsigned long long)tel.critical_waits.load(), double(tel.critical_wait_ns.load()) / 1e6,
               (unsigned long long)tel.pace_waits.load(), double(tel.pace_wait_ns.load()) / 1e6);
  clear_tail_stats(st);
}

void report_population(WeightPublish& pub, const ResidentWeights& residents, const HighZone& zone, double ms) {
  if (!pub.m->verbose) return;
  if (pub.st.tail_preloaded_bytes > 0) {
    report_tail_preload(pub, residents, ms);
  } else if (zone.copied_bytes > 0) {
    std::fprintf(stderr,
                 "flyx-cuda: paged weights populated %.1f MiB newly resident + %.1f MiB high-zone decode in %.2f ms "
                 "(shared_pool=%.1f MiB, prefill_end=%.1f MiB, decode_end=%.1f MiB)\n",
                 mib(residents.copied_bytes()), mib(zone.copied_bytes), ms, mib(pub.tbl.stream_arena_mapped_bytes()),
                 mib(pub.rt.shared_pool_prefill_end_bytes()), mib(pub.rt.shared_pool_decode_end_bytes()));
  } else if (residents.copied_bytes() > 0) {
    std::fprintf(stderr, "flyx-cuda: paged weights populated %.1f MiB of newly resident objects in %.2f ms\n",
                 mib(residents.copied_bytes()), ms);
  }
}

}  // namespace

void bind_paged_weights(flyx_bmodel* m, const flyx_res_pass_plan* pass) {
  if (!m || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  // Phase 3 (early load VA reservation + VMM cost probe) populates ObjectTable fixed VAs only: defer
  // weight migration until phase 2 (final load publish after the startup probes) or an executable plan
  // (phase 0/1) so load calibration rounds still see WeightPages.
  if (!declares_weights(rt.objects()) || rt.plan_phase() == 3u) return;

  PagedWeightsState& st = migrated_weights(m);
  finish_tail_preload(rt, st);
  st.last_retier_moves = 0;
  st.last_retier_bytes = 0;
  st.last_retier_ms = 0.0;
  if (rt.weights_stayed()) {
    bind_stayed_weights(m, st);
    return;
  }

  WeightPublish pub(m, st, pass);
  find_pulled(pub);
  forget_lost_residents(pub);
  // The checks and the moves between host tiers come before any resident object or baseline pointer changes, so a
  // pinned-budget refusal leaves the state untouched.
  check_weight_homes(pub);
  const auto start = std::chrono::steady_clock::now();
  retier_weights(pub);

  ResidentWeights residents(pub);
  const CpuMlps cpu_mlps = bind_dense_weights(pub, residents);
  // Workers for CPU cold experts were prepared, or the plan refused, by prepare_cpu_cold_experts before load_plan.
  if (st.hybrid_planes_pending) sync_hybrid_planes(st, pub.tbl);
  st.hybrid_planes_pending = false;
  CacheRebind cache(m, st);
  const ColdExperts cold = bind_expert_weights(pub, residents);
  if (m->verbose && st.expert_cache.deferred_bytes)
    std::fprintf(stderr, "flyx-cuda: decode expert cache deferred %.1f MiB until routed\n",
                 double(st.expert_cache.deferred_bytes) / double(1 << 20));

  const HighZone zone = fill_high_zone(pub);
  cache.upload(pub);
  residents.copy_pageable();
  lay_out_cpu_mlps(pub, cpu_mlps);
  if (pub.any_copy) {
    pub.lanes.sync(FenceStream::kH2DCritical);
    rt.transfer_engine().clear_wc_ring_pending();
  }
  prepare_first_decode(pub, zone);
  residents.release_hosts();
  if (pub.hosts_changed) sync_hybrid_planes(st, pub.tbl);
  publish_facts(pub, cold);
  publish_epochs(pub);
  const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
  report_population(pub, residents, zone, took.count());
  cache.done();
}

void settle_paged_weights(flyx_bmodel* m, const flyx_res_pass_plan& plan) {
  if (!has_paged_weights(m) || !m->paged) return;
  m->paged->settle_weights(plan);
}

bool has_paged_weights(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->migrated;
}

bool pass_waits_for_counts(const flyx_bmodel* m) {
  return m && !(m->paged_weights && m->paged_weights->expert_cache.live_layers);
}

bool plan_changes_paged_weights(const flyx_bmodel* m, const flyx_res_pass_plan* plan, uint32_t phase) {
  if (!has_paged_weights(m) || !m->paged) return false;
  if (!plan) return true;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  const PagedWeightsState& st = *m->paged_weights;
  if (!st.tail_schedule.empty()) return true;
  if (rt.plan_keeps_weights(*plan, phase)) return false;

  std::unordered_map<int, uint64_t> next_resident_bytes;
  std::unordered_map<int, int32_t> next_compute_target;
  std::vector<int> manifest_to_tid(plan->n_objects, -1);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const uint64_t key = fo.key ? fo.key : fallback_object_key(fo);
    const int tid = rt.find_object_by_key(key);
    if (fo.id >= 0 && uint32_t(fo.id) < manifest_to_tid.size()) manifest_to_tid[size_t(fo.id)] = tid;
    else manifest_to_tid[i] = tid;
    if (tid >= 0) next_compute_target[tid] = fo.compute_target;
    if (tid >= 0 && fo.resident != 0 && fo.bytes > 0) next_resident_bytes[tid] = fo.bytes;
  }
  std::unordered_set<int> next_streamed;
  auto mark_piece = [&](const flyx_res_piece& fp) {
    if (fp.bytes == 0 || fp.object < 0 || size_t(fp.object) >= manifest_to_tid.size()) return;
    const int tid = manifest_to_tid[size_t(fp.object)];
    if (tid >= 0) next_streamed.insert(tid);
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) mark_piece(plan->pull_before_first[i]);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const auto& fs = plan->steps[i];
    for (uint32_t k = 0; k < fs.pull_count && uint64_t(fs.pull_offset) + k < plan->n_pieces; ++k) {
      mark_piece(plan->pieces[fs.pull_offset + k]);
    }
  }

  if (rt.has_shared_phase_pool() && phase != rt.plan_phase()) return true;
  if (phase == 1u && !st.from_test) {
    uint8_t* const pool = tbl.stream_arena_ptr();
    uint8_t* const next_ring_base =
        (pool && plan->stream_arena_bytes > 0) ? (pool + plan->stream_arena_offset) : nullptr;
    if (next_ring_base != st.dense_ring.base) return true;
  }
  // Where a resident will be bound: its shared-pool slot (the pool's VA is fixed once mapped) or its own fixed VA, as
  // bind_weights takes it from current_device_base_ptr. Comparing a pool resident with its fixed VA read every publish
  // on a shared-pool model as a change. nullptr (no pool VA yet) never matches a bound base.
  std::unordered_map<int, uint64_t> next_pool_offset;
  for (uint32_t i = 0; i < plan->n_resident; ++i) {
    const flyx_res_slot& slot = plan->resident[i];
    if (slot.object < 0 || size_t(slot.object) >= manifest_to_tid.size() || slot.bytes == 0) continue;
    const int tid = manifest_to_tid[size_t(slot.object)];
    if (tid >= 0) next_pool_offset[tid] = slot.pool_offset;
  }
  auto resident_base = [&](int tid, const ObjectRecord& rec) -> uint8_t* {
    const auto pit = next_pool_offset.find(tid);
    if (pit == next_pool_offset.end() || pit->second == FLYX_RES_FIXED_VA) return rec.fixed_device_ptr();
    uint8_t* pool = tbl.stream_arena_ptr();
    return pool ? pool + pit->second : nullptr;
  };
  auto object_changes = [&](int tid, bool was_res, bool gpu_acc, const uint8_t* last_base,
                            bool* out_will_res = nullptr, bool* out_will_stream = nullptr,
                            int32_t* out_ct = nullptr) -> bool {
    const auto& rec = tbl.get(tid);
    const auto it = next_resident_bytes.find(tid);
    const bool will_res = (it != next_resident_bytes.end());
    if (will_res != was_res) return true;
    if (will_res && it->second != rec.logical_bytes) return true;
    const bool will_stream = !will_res && next_streamed.count(tid) != 0;
    if (!will_res && !will_stream && !gpu_acc) return true;  // B2 re-tier needed
    const uint8_t* will_base = will_res      ? resident_base(tid, rec)
                               : will_stream ? rec.fixed_device_ptr()
                                             : (gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr());
    if (!will_base || will_base != last_base) return true;
    const auto ct_it = next_compute_target.find(tid);
    if (ct_it != next_compute_target.end() && int8_t(ct_it->second) != rec.compute_target) return true;
    if (out_will_res) *out_will_res = will_res;
    if (out_will_stream) *out_will_stream = will_stream;
    if (out_ct) *out_ct = (ct_it != next_compute_target.end()) ? ct_it->second : -1;
    return false;
  };
  for (const auto& obj : st.dense_objs) {
    const bool gpu_acc = dense_gpu_accessible(obj, tbl.get(obj.tid), st.from_test);
    bool will_res = false, will_stream = false;
    int32_t next_ct = -1;
    if (object_changes(obj.tid, obj.currently_resident, gpu_acc, obj.last_bound_base, &will_res, &will_stream,
                       &next_ct)) {
      return true;
    }
    const bool will_cpu = (phase == 1u) && !will_res && !will_stream && next_ct == FLYX_RES_COMPUTE_CPU &&
                          obj.kind == ObjectClass::dense_weights && obj.layer_index >= 0;
    if (will_cpu != obj.currently_cpu_mlp) return true;
  }
  for (const auto& el : st.expert_layers) {
    if (phase == 1u && !el.moe_blocks.empty()) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
      const auto next = split_for(plan, el.physical_layer);
      if (std::memcmp(&moe.paged_split, &next, sizeof(next))) return true;
    }
    const int n_groups = int(el.groups.size());
    if (int(el.last_bases.size()) != n_groups) return true;
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      if (object_changes(ge.tid, is_object_resident(rt, ge.tid), ge.gpu_accessible, el.last_bases[size_t(gi)]))
        return true;
    }
  }
  return false;
}

bool fetch_route_histograms(PagedWeightsState& st) {
  // Every layer's small counters in one pinned transfer on a stream of their own: one wait, beside a tail preload.
  if (!st.hist_stream && cudaStreamCreateWithFlags(&st.hist_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  st.hist_offsets.assign(st.expert_layers.size(), 0);
  size_t total_u32 = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    st.hist_offsets[li] = total_u32;
    if (st.expert_layers[li].route_histogram && st.expert_layers[li].n_experts > 0)
      total_u32 += size_t(st.expert_layers[li].n_experts) * 2u;
  }
  if (!st.host_hist_pinned.ensure(total_u32)) return false;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    if (!el.route_histogram || el.n_experts <= 0) continue;
    if (cudaMemcpyAsync(st.host_hist_pinned.data + st.hist_offsets[li], el.route_histogram,
                        size_t(el.n_experts) * 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        st.hist_stream) != cudaSuccess)
      return false;
  }
  return cudaStreamSynchronize(st.hist_stream) == cudaSuccess;
}

int read_paged_router_hits(const flyx_bmodel* m, const MoeBlock* moe, uint64_t* out_distinct, uint64_t* out_rows,
                           uint64_t* per_expert, int32_t n_per_expert) {
  if (!has_paged_weights(m) || !moe || !moe->route_histogram || moe->n_experts <= 0) return -1;
  if (n_per_expert < 0 || (n_per_expert > 0 && !per_expert)) return -1;
  auto& st = *m->paged_weights;
  const size_t found_idx = find_expert_layer_for_moe(m, st, moe);
  if (found_idx >= st.expert_layers.size()) return -1;
  const ExpertLayer* found = &st.expert_layers[found_idx];
  const int E = moe->n_experts;
  // One transfer of every layer's counters serves Engine::ingest_router_hits' reads of all of them.
  if (st.hist_valid.size() != st.expert_layers.size()) {
    st.hist_valid.assign(st.expert_layers.size(), 0);
  }
  if (!st.hist_valid[found_idx]) {
    if (!fetch_route_histograms(st)) return -1;
    std::fill(st.hist_valid.begin(), st.hist_valid.end(), uint8_t(1));
    st.hist_cached_for_gather = true;
  }
  const uint32_t* live = st.host_hist_pinned.data + st.hist_offsets[found_idx];
  st.hist_valid[found_idx] = 0;
  uint64_t cold_distinct = 0;
  uint64_t cold_rows = 0;
  for (int e = 0; e < E; ++e) {
    const uint64_t hits = uint64_t(live[size_t(e)]) + uint64_t(live[size_t(E + e)]);
    if (per_expert && e < n_per_expert) per_expert[size_t(e)] = hits;
    const bool is_res = (size_t(e) < found->last_resident.size() && found->last_resident[size_t(e)] != 0);
    if (!is_res && hits > 0) {
      ++cold_distinct;
      cold_rows += hits;
    }
  }
  if (out_distinct) *out_distinct = cold_distinct;
  if (out_rows) *out_rows = cold_rows;
  return 0;
}

bool is_paged_block_dense_resident(const flyx_bmodel* m, int block_index) {
  if (!has_paged_weights(m)) return true;
  const auto& st = *m->paged_weights;
  auto it = st.block_to_dense.find(block_index);
  if (it == st.block_to_dense.end()) return true;
  return st.dense_objs[it->second].currently_resident;
}

int drafter_expert_block(const flyx_bmodel* m) {
  if (!m) return -1;
  if (!has_paged_weights(m)) return m->skeleton ? m->skeleton->drafter_expert_block : -1;  // before the pack
  const auto& st = *m->paged_weights;
  const auto it = st.phys_to_expert.find(st.drafter_expert_layer);
  if (st.drafter_expert_layer < 0 || it == st.phys_to_expert.end()) return -1;
  const auto& blocks = st.expert_layers[it->second].moe_blocks;
  return blocks.empty() ? -1 : blocks.front();
}

void release_pageable_stage(flyx_bmodel* m) {
  if (m && m->paged_weights) {
    hold_pageable_stage(m, *m->paged_weights, 0);
    quiesce_decode_dense_ring(m, *m->paged_weights);
  }
}

void take_pageable_stage(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  const size_t want = m->paged_weights->pageable_stage_planned;
  if (want == 0) {
    hold_pageable_stage(m, *m->paged_weights, 0);
    return;
  }
  try {
    hold_pageable_stage(m, *m->paged_weights, want);
  } catch (const OutOfDeviceMemory&) {
    // Pre-allocating the worst-case bound for the widest speculative round can exceed tight free VRAM when
    // runtime-spilled pageable decode experts appear under a plan that priced no stage. Claim whatever idle
    // pool + spare headroom fits now and let `stage_pageable_decode_experts` grow on demand instead of
    // refusing `enter_decode`.
    (void)cudaGetLastError();
    size_t avail = 0;
    if (m->paged && vmm_supported()) {
      const size_t gran = m->paged->device_pool().granule();
      const size_t raw = m->paged->device_pool().free_bytes() + device_spare(pieces_floor());
      avail = (raw / gran) * gran;
    }
    if (avail > 0) {
      try {
        hold_pageable_stage(m, *m->paged_weights, std::min(want, avail));
      } catch (const OutOfDeviceMemory&) {
        (void)cudaGetLastError();
      }
    }
  }
}

void on_paged_plan_cleared(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  m->paged_weights->pageable_stage_planned = 0;
  release_pageable_stage(m);
  cancel_tail_decode_preload(m);
  m->paged_any_pageable_decode = false;
  m->paged_pass_unread = false;
  m->paged_any_cpu_decode = false;
  m->paged_cache_split_decode = false;
  m->paged_streamed_dense_decode = false;
  m->paged_any_cpu_dense_decode = false;
  for (auto& obj : m->paged_weights->dense_objs) {
    obj.currently_cpu_mlp = false;
    obj.cpu_split = false;
    obj.last_bound_split = false;
    for (int blk : obj.blocks) {
      if (blk >= 0 && size_t(blk) < m->blocks.size()) {
        if (auto* mlp = std::get_if<MlpBlock>(&m->blocks[size_t(blk)])) {
          mlp->paged_cpu_mlp = false;
          mlp->paged_cpu_mlp_layer = -1;
        }
      }
    }
  }
  if (m->paged_weights->dense_cpu_mlp) m->paged_weights->dense_cpu_mlp->release_all();
  m->paged_weights->resident_populated.clear();
  m->paged_weights->has_decode_sig = false;
  m->paged_weights->initial_high_zone_populated = false;
  m->paged_weights->hist_cached_for_gather = false;
  m->paged_weights->last_decode_dense_bases.clear();
  m->paged_weights->last_decode_dense_cpu.clear();
  m->paged_weights->last_decode_expert_bases.clear();
  m->paged_weights->last_decode_expert_gather.clear();
  m->paged_weights->last_decode_ring_base = nullptr;
  m->paged_weights->last_decode_ring_slots = {};
  m->paged_weights->last_decode_ring_objs.clear();
}

void stage_pageable_decode_experts(flyx_bmodel* m, const MoeBlock* moe, const int* moe_idx_dev, int n_pairs,
                                   cudaStream_t st) {
  if (!has_paged_weights(m) || !moe || !moe->paged_any_pageable_cold || !moe_idx_dev || n_pairs <= 0) return;
  auto& wst = *m->paged_weights;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  const size_t found_idx = find_expert_layer_for_moe(m, wst, moe);
  if (found_idx >= wst.expert_layers.size()) return;
  ExpertLayer* found = &wst.expert_layers[found_idx];
  if (found->group_experts <= 0) return;

  // Read routed expert IDs (32-512 bytes) after router completes on `st`.
  std::vector<int> ids(size_t(n_pairs), -1);
  copy_on_stream(ids.data(), moe_idx_dev, size_t(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, st);
  CK(cudaStreamSynchronize(st));

  // Deduplicate routed expert groups that live in PageablePool (!resident && !gpu_accessible).
  std::vector<int> hit_groups;
  hit_groups.reserve(size_t(n_pairs));
  size_t total_bytes = 0;
  for (int e : ids) {
    if (e < 0 || e >= found->n_experts) continue;
    const int gi = e / found->group_experts;
    if (gi < 0 || size_t(gi) >= found->groups.size()) continue;
    const auto& ge = found->groups[size_t(gi)];
    if (is_object_resident(rt, ge.tid) || ge.gpu_accessible) continue;
    const auto& rec = tbl.get(ge.tid);
    if (!rec.host_ptr() || ge.slab_bytes == 0) continue;
    if (std::find(hit_groups.begin(), hit_groups.end(), gi) == hit_groups.end()) {
      hit_groups.push_back(gi);
      total_bytes = pageable_stage_next(total_bytes, ge.slab_bytes);
    }
  }
  if (hit_groups.empty()) return;

  if (total_bytes > wst.pageable_decode_buf_bytes) {
    // The publish sized the stage for the widest lowered round (hold_pageable_stage), so a round reaches here only
    // past it: a round plan lowered after that publish, or a round under a plan that priced no stage.  It still runs
    // (grown once to the layer's bound for its pairs, never per new routing) and the next publish sizes it again;
    // the routes' read above synchronized `st`, so the previous layers' kernels reading the old buffer are done.
    std::vector<size_t> slabs;
    for (const auto& ge : found->groups) {
      if (ge.slab_bytes == 0 || ge.gpu_accessible || is_object_resident(rt, ge.tid)) continue;
      if (!tbl.get(ge.tid).host_ptr()) continue;
      slabs.push_back(ge.slab_bytes);
    }
    const size_t want = pageable_stage_capacity(wst.pageable_decode_buf_bytes, total_bytes,
                                                pageable_stage_bound(std::move(slabs), n_pairs));
    if (m->verbose)
      std::fprintf(stderr,
                   "flyx-cuda: pageable expert stage grows past its publish: %.1f -> %.1f MiB (a round of %d pairs "
                   "packs %.1f MiB)\n",
                   double(wst.pageable_decode_buf_bytes) / double(1 << 20), double(want) / double(1 << 20), n_pairs,
                   double(total_bytes) / double(1 << 20));
    try {
      hold_pageable_stage(m, wst, want);
    } catch (const OutOfDeviceMemory&) {
      if (want <= total_bytes) throw;
      (void)cudaGetLastError();
      hold_pageable_stage(m, wst, total_bytes);
    }
  }

  std::vector<const uint8_t*> patched_bases = found->baseline_bases;
  size_t off = 0;
  // The staged groups go on the critical lane, ordered on `st` as if issued there: after the router, before the
  // table upload and the round's experts.
  (void)m->paged->lanes().h2d(
      [&](cudaStream_t lane) {
        for (int gi : hit_groups) {
          const auto& ge = found->groups[size_t(gi)];
          const auto& rec = tbl.get(ge.tid);
          off = pageable_stage_align(off);
          uint8_t* dst = wst.pageable_decode_buf + off;
          m->paged->transfer_engine().copy_pageable_h2d(dst, rec.host_ptr(), ge.slab_bytes, lane, /*parallel=*/true);
          patched_bases[size_t(gi)] = dst;
          off = pageable_stage_next(off, ge.slab_bytes);
        }
      },
      st);
  // Upload patched dev_bases table on `st` (same kernel stream, strictly ordered after staged copies).
  write_paged_ptr_table(found->dev_bases.get(), patched_bases.data(), int(patched_bases.size()), st);
  found->last_bases = std::move(patched_bases);
}

}  // namespace flyx::cuda::paged
