// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sequences: what one holds, sized from the blocks and the state table, how it is built and freed.
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/demand_slots.h"
#include "backends/cuda/runtime/device_budget.h"
#include "backends/cuda/runtime/kv_cache_rules.h"
#include "backends/cuda/runtime/kv_tier_plan.h"
#include "backends/cuda/runtime/prefill_width.h"
#include "backends/cuda/runtime/state_parts.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/row_buffers.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/kv_slot_policy.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/kv_storage.h"
#include "ops/sampling/sampling.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

void flyx_seq::DemandBufDeleter::operator()(flyx::cuda::VmmDemandBuf* p) const noexcept { delete p; }

namespace flyx::cuda::paged {
void PoolVmmBufDeleter::operator()(PoolVmmBuf* p) const noexcept { delete p; }
}  // namespace flyx::cuda::paged

namespace flyx::cuda {

namespace {
size_t demand_bytes(const flyx_seq::DemandBufEntry& d, int64_t end) {
  return cuda::demand_bytes(end, d.elem_stride, d.max_slots, d.group, d.pad_slots);
}
}  // namespace

int kv_pool_usage(flyx_bmodel* m, uint64_t session_id, int64_t end, flyx_kv_pool_usage* out) {
  if (!m || !out || end < 0) return -1;
  *out = {};
  std::lock_guard lock(m->prefill_mu);
  if (m->paged)
    m->paged->other_session_bytes(session_id, out->other_device, out->other_pinned, out->other_pageable);
  std::lock_guard<std::mutex> sequences(m->active_seqs_mu);
  for (const auto* seq : m->active_seqs) {
    const size_t live = seq->demand_live.load(std::memory_order_relaxed);
    if (!session_id || seq->session_id != session_id) {
      out->other_device += live;
      continue;
    }
    out->demand_live = live;
    if (end > 0)
      for (const auto& d : seq->demand_bufs)
        out->demand_target += vmm::round_up(demand_bytes(d, end), d.buf->granule());
  }
  return 0;
}

void ensure_seq_demand_buffers(flyx_seq* s, int64_t active_end, cudaStream_t stream) {
  if (!s || s->dry) return;
  for (auto& d : s->demand_bufs)
    d.buf->ensure(demand_bytes(d, std::max<int64_t>(active_end, 1)), d.zero_on_grow ? stream : nullptr);
}

bool would_shrink_seq_demand_buffers(const flyx_seq* s, int64_t active_pos) {
  if (!s || s->dry) return false;
  for (const auto& d : s->demand_bufs)
    if (d.buf->would_shrink(demand_bytes(d, active_pos))) return true;
  return false;
}

bool shrink_seq_demand_buffers(flyx_seq* s, int64_t active_pos) {
  if (!s || s->dry) return false;
  bool any = false;
  for (auto& d : s->demand_bufs)
    if (d.buf->shrink(demand_bytes(d, active_pos))) any = true;
  return any;
}

void build_seq(flyx_bmodel* m, int32_t max_ctx, flyx_seq* s);  // under prefill_mu

namespace {

// Whether strata attention's kernels take every attention block that reads a cache in tiers, at `bits` bits (none
// with sinks, which the low-bit copy's kernels do not take, nor with rotary factors of its own, AttnBlock::rope:
// proportional rotary, behind which no low-bit copy has been read).
bool strata_takes(const flyx_bmodel* m, int bits) {
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      const KvSpec& k = m->states.kv[size_t(a->kv)];
      if (tiered_cache(m, k) && (a->sinks || a->rope || !strata_supported(a->nh, a->nkv, a->hd, bits)))
        return false;
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const KvSpec& k = m->states.kv[size_t(r->kv)];
      if (tiered_cache(m, k) && (k.nvfp4() || !strata_supported(r->nh, r->nkv, r->hd, bits))) return false;
    }
  }
  return true;
}

// FLYX_KV_AUTO's advice (FLYX_STRATA_ADVISE), its two bounds: the earlier one is the switch.
//
// Resident: the latest switch a layout's every position on the device takes.  Exact attention over many positions
// is slower than the copy's scan even with all of them on the device (RTX 5090, Inkling-2-Mini at 1M: plain rounds
// 14% slower at 150k than through the copy, 29% at 300k; DSpark's rounds of up to 8 rows 50% and 71%), and where
// it starts to lose is a measurement of the GPU, the shapes and the rounds, none of which is here yet.  Until it is,
// the switch the open locked (flyx_bmodel::auto_from: the engine's compatibility estimate, as before ABI 60), and
// none without one.  Measured per-SKU cost profiles are what replace this function.
int resident_switch(const flyx_bmodel* m, const flyx_seq_layout*) {
  return m->auto_from >= 0 ? m->auto_from : INT32_MAX;
}

// The host: a row before the switch reads every position, those past the device's part over the bus every round
// (Qwen3.8-27B: 33 MB for every 1,000 positions, ~1.3 ms on PCIe 5.0 x8), so no later than the device's part.  A
// device part shorter than kAutoExactFloor still keeps the first kAutoExactFloor positions exact (the context, if
// shorter): a short conversation reads them over the bus for as long as it is short (136 MB a round at 4,096 on the
// 27B, ~5 ms) and keeps exact attention's output.  The device holding every position: no bound.
constexpr int kAutoExactFloor = 4096;
int host_switch(const flyx_seq_layout* l) {
  const int ctx = std::max(0, l->max_ctx);
  const int dev = std::clamp(l->device_positions, 0, ctx);  // INT32_MAX: every position on the device
  if (dev >= ctx) return ctx;
  return dev >= kAutoExactFloor ? dev : std::min(ctx, kAutoExactFloor);
}

// Helper: count the target's KV caches (non-draft KvSpecs in layer order).
int target_kv_count(const flyx_bmodel* m) {
  int n = 0;
  for (const KvSpec& k : m->states.kv)
    if (!k.draft) ++n;
  return n;
}

int effective_device_positions(const flyx_seq_layout* l, const flyx_seq* s) {
  if (s && !s->device_positions_per_cache.empty()) {
    return *std::min_element(s->device_positions_per_cache.begin(), s->device_positions_per_cache.end());
  }
  if (l && l->n_device_positions > 0 && l->device_positions_per_cache) {
    int mn = INT32_MAX;
    for (int32_t i = 0; i < l->n_device_positions; ++i) mn = std::min(mn, std::max(0, l->device_positions_per_cache[i]));
    return mn;
  }
  return l ? std::max(0, l->device_positions) : 0;
}

int effective_copy_host(const flyx_seq_layout* l) {
  if (l && l->n_copy_host > 0 && l->copy_host_per_cache) {
    int count = 0;
    for (int32_t i = 0; i < l->n_copy_host; ++i) count += (l->copy_host_per_cache[i] != 0) ? 1 : 0;
    return count;
  }
  return l ? std::max(0, l->copy_host) : 0;
}

void apply_layout_boundaries(const flyx_seq_layout* l, flyx_seq* s) {
  s->device_positions = effective_device_positions(l, s);
  s->copy_host = effective_copy_host(l);
}

// The earlier of the two bounds: the switch the open locked (resident_switch) and the host's (host_switch).
int advise_switch(const flyx_bmodel* m, const flyx_seq_layout* l) {
  return std::min(resident_switch(m, l), host_switch(l));
}

}  // namespace

// The layout's method for the sequence: exact, strata with a low-bit copy of 2 to 4 bits, or exact below a switch
// and strata past it.  FLYX_KV_AUTO's switch, the first match of: a backend option's strata_from (the user's); the
// layout's strata_from (ABI 60: a position, -1 for 0, FLYX_STRATA_ADVISE for advise_switch's); the switch the open
// locked; the device's part plus kStrataHostExact.  seq_size and seq_new_in both take it from here, so a session
// built from the layout a size was asked for has the same switch, stagings and bytes.  A session whose every position
// is exact keeps no copy, and so does one of a model whose attention strata's kernels do not take (MiniCPM5-1B's 8
// query heads a KV head): exact is the method auto has left.
bool take_method(const flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq* s) {
  if (!layout || !m) return false;
  if (layout->n_device_positions < 0 || layout->n_copy_host < 0) return false;
  if (!paged::paged_kv_mode_known(layout->paged_kv)) return false;  // ABI 113: no such FLYX_PAGED_KV_*
  if (layout->bound_pass_rows < 0) return false;
  s->paged_kv_mode = layout->paged_kv;
  s->own.bound_pass_rows = layout->bound_pass_rows;  // build_seq clamps it to the passes the sequence takes
  const int t_kv = target_kv_count(m);
  s->device_positions_per_cache.clear();
  if (layout->n_device_positions > 0) {
    if (!layout->device_positions_per_cache || layout->n_device_positions != t_kv) return false;
    s->device_positions_per_cache.reserve(size_t(t_kv));
    for (int32_t i = 0; i < layout->n_device_positions; ++i) {
      if (layout->device_positions_per_cache[i] < 0) return false;
      s->device_positions_per_cache.push_back(layout->device_positions_per_cache[i]);
    }
  }
  s->copy_host_per_cache.clear();
  if (layout->n_copy_host > 0) {
    if (!layout->copy_host_per_cache || layout->n_copy_host != t_kv) return false;
    s->copy_host_per_cache.reserve(size_t(t_kv));
    for (int32_t i = 0; i < layout->n_copy_host; ++i) {
      if (layout->copy_host_per_cache[i] < 0) return false;
      s->copy_host_per_cache.push_back(layout->copy_host_per_cache[i]);
    }
  }
  if (layout->strata_from < FLYX_STRATA_ADVISE) return false;  // no such switch
  if (layout->method == FLYX_KV_READ_ALL) return true;
  const int bits = layout->method_arg ? layout->method_arg : 2;
  if (bits < 2 || bits > 4) return false;  // the copy's bits, asked for whether auto then keeps a copy or not
  if (layout->method == FLYX_KV_AUTO) {
    int from = 0;
    if (const int user = m->opt.kernels.strata_from; user >= 0) {
      from = user;
    } else if (layout->strata_from > 0) {
      from = layout->strata_from;
    } else if (layout->strata_from == FLYX_STRATA_AT_ZERO) {
      from = 0;
    } else if (layout->strata_from == FLYX_STRATA_ADVISE) {
      from = advise_switch(m, layout);
    } else if (m->auto_from >= 0) {
      from = m->auto_from;
    } else {
      const long long past = (long long)effective_device_positions(layout, s) + kStrataHostExact;
      from = int(std::min<long long>(INT32_MAX, past));
    }
    if (from >= layout->max_ctx || !strata_takes(m, bits)) return true;
    s->strata_from = from;
  } else if (layout->method != FLYX_KV_STRATA) {
    return false;
  }
  s->kv_method = FLYX_KV_STRATA;
  s->kv_bits = bits;
  return true;
}

uint64_t query_pinned_budget(const BackendOptions& options) {
  if (options.pinned_host_mb >= 0) return uint64_t(options.pinned_host_mb) << 20;
  return host_pinned_budget();
}

namespace {
size_t quote_paged_draft(const flyx_bmodel* m, flyx_seq* s);

// build_sequence holds prefill_mu through the quote, optional trim and arena allocation.
// The already-priced draft scratch is a future loan, not more bytes in the external arena.
void admit_session_arena(flyx_bmodel* m, flyx_seq& probe, uint64_t session) {
  auto& pool = m->paged->device_pool();
  const size_t gran = vmm_supported() ? vmm_granularity() : 0;
  const size_t need = gran ? vmm::round_up(probe.arena_dev_bytes, gran) : probe.arena_dev_bytes;
  const size_t pooled = gran ? quote_paged_draft(m, &probe) : 0;
  const size_t returned = reclaim_idle_for(pool, need, [] { return device_spare(pieces_floor()); }, pooled);
  if (m->verbose) {
    const auto usage = pool.usage();
    std::fprintf(stderr, "flyx-cuda: session bytes device=%d epoch=%llu session=%llu arena=%zu deferred=%zu "
                         "returned=%zu lent=%zu idle=%zu\n", pool.device(), (unsigned long long)m->paged->backing_epoch(),
                 (unsigned long long)session, need, pooled, returned, usage.lent, usage.idle);
  }
}

// The pinned host memory a session's K/V may take: none, unlimited or the pinned budget, by pageable_kv.
uint64_t kv_pinned_budget(const BackendOptions& options) {
  if (options.pageable_kv == PageableKvMode::off) return UINT64_MAX;
  if (options.pageable_kv == PageableKvMode::on) return 0;
  return query_pinned_budget(options);
}

int new_seq(flyx_bmodel* m, const flyx_seq_layout* layout, bool capture_only, flyx_seq** out) {
  if (out) *out = nullptr;
  if (device_lost()) return fail_device_lost();
  // Every sequence, a capture-only one (count_round_graphs) too: its rounds would visit MoE layers that hold no planes
  // yet.  seq_size prices the plans no session counted at their ceiling until the pack (graphs.cpp), never asking.
  if (m->skeleton != nullptr)
    return fail("seq_new: publish the load resource plan to pack expert weights before opening a sequence");
  // Sample the WDDM pinned budget once so dry-run sizing and real allocation choose the identical hybrid split.
  const uint64_t pinned_budget = kv_pinned_budget(m->opt);
  // Dry-run first to measure the exact arena sizes so the real build performs one device and one host allocation
  // instead of hundreds of per-layer cudaMalloc/cudaHostAlloc calls.
  flyx_seq probe;
  if (!take_method(m, layout, &probe)) return fail("seq_new: a K/V layout this backend does not read");
  probe.dry = true;
  probe.pinned_budget = pinned_budget;
  apply_layout_boundaries(layout, &probe);
  const bool allow_paged_kv = paged::build_takes_slots(layout->paged_kv, capture_only, m->paged != nullptr);
  if (allow_paged_kv && !layout->session_id)
    return fail("seq_new: a FLYX_PAGED_KV_OWNER sequence needs a session id to bind paged K/V of its own");
  probe.allow_paged_kv = allow_paged_kv;
  auto s = std::make_unique<flyx_seq>();
  if (!take_method(m, layout, s.get())) return fail("seq_new: a K/V layout this backend does not read");
  s->capture_only = capture_only;
  s->allow_paged_kv = allow_paged_kv;
  s->pinned_budget = pinned_budget;
  apply_layout_boundaries(layout, s.get());
  try {
    build_sequence(m->prefill_mu, probe, *s, [&](flyx_seq& seq) {
      if (&seq == s.get() && !capture_only && m->paged) admit_session_arena(m, probe, layout->session_id);
      // The dry run sizes against the load template. Only a real sequence reserves private VAs.
      if (&seq == s.get() && allow_paged_kv) {
        m->paged->attach_session(layout->session_id);
        seq.session_id = layout->session_id;
      }
      build_seq(m, layout->max_ctx, &seq);
    });
    if (m->cpu_execution && !capture_only) {
      if (auto* pool = m->cpu_workers(); pool && s->own.hybrid_box) pool->add(s->own.hybrid_box);
    }
  } catch (const std::exception& e) {
    if (s->session_id) {
      std::lock_guard lock(m->prefill_mu);
      m->paged->detach_session(s->session_id);
    }
    s.reset();
    // The session's page-locked memory refused (OutOfHostMemory: its arena, its pinned buffers) is FLYX_ERR_HOST_OOM:
    // a server releases a session at rest for it, or answers a request it cannot serve now (503).  Not FLYX_ERR_OOM,
    // which the load (its elastic fit) reads as the device's room, keeping fewer experts on it, which asks more of the
    // host; nor anywhere but here (fail_exception's -1 elsewhere).
    const int rc = fail_exception(e, "seq_new: ");
    return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
  }
  // Capture-only scratch sequences (count_round_graphs) never execute kernels and are destroyed
  // directly via delete without calling seq_free; registering them in active_seqs leaves a dangling
  // flyx_seq* whose destroyed cudaStream_t crashes drain_model_weight_streams in nvcuda64.dll.
  if (!capture_only) {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    m->active_seqs.push_back(s.get());
  }
  *out = s.release();
  return 0;
}

}  // namespace

int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  return new_seq(m, layout, false, out);
}

int seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const flyx_seq_layout all{max_ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  return seq_new_in(m, &all, out);
}

int seq_new_capture(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const flyx_seq_layout all{max_ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  return new_seq(m, &all, true, out);
}

namespace {

// The groups a row (a round's, or a prompt pass's) fetches into a QSA layer's cache of `slots` groups, from the
// reuse distances measured on the model's tiles of that kind: the cache holds about the groups selected in the last
// T tiles, T where their count (n x the sum over t < T of P(distance > t), Denning's working set) reaches the slots,
// and a tile of n groups misses n x P(distance > T), shared by its rows.  Before any tile of the kind was measured, as
// if each row's `keep` groups were drawn at random from the context's `groups`.
double qsa_fetched(const flyx_bmodel::QsaReuse& r, int slots, int keep, int groups) {
  if (r.n == 0 || r.tiles == 0 || r.rows == 0)
    return keep * std::max(0.0, 1.0 - double(slots) / double(std::max(1, groups)));
  const double per_row = double(r.tiles) / double(r.rows);  // a tile's misses, a row's share
  const double n = double(r.n) / double(r.tiles), total = double(r.n);
  auto survival = [&](double t) {  // P(distance > t): integer distances uniform within a bucket [2^b, 2^(b+1))
    double above = double(r.cold);
    for (int b = 0; b < kQsaReuseBuckets; ++b) {
      const double lo = std::ldexp(1.0, b), hi = std::ldexp(1.0, b + 1);
      if (t < lo) above += double(r.hist[b]);
      else if (t < hi - 1) above += double(r.hist[b]) * (hi - 1 - t) / (hi - lo);
    }
    return above / total;
  };
  const double end = std::ldexp(1.0, kQsaReuseBuckets);
  double w = 0, t = 0, s = survival(0);
  while (t < end) {
    const double next = t < 16 ? t + 1 : t * 1.0905077326652577;  // 2^(1/8)
    const double s_next = survival(next), add = n * (s + s_next) / 2 * (next - t);
    if (w + add >= slots) return per_row * n * (s + (s_next - s) * (slots - w) / add);
    w += add, t = next, s = s_next;
  }
  return per_row * n * s;  // the cache outlasts every distance measured: the cold groups alone
}


// What a row of a decode round, and of a prompt pass, reads into the caches of the QSA layers in host memory
// (flyx_seq_size::qsa_round_bytes, qsa_prompt_bytes).
void qsa_row_bytes(flyx_bmodel* m, const flyx_seq& s, uint64_t* round, uint64_t* prompt) {
  flyx_bmodel::QsaReuse r, p;
  {
    std::lock_guard<std::mutex> lock(m->qsa_mu);
    r = m->qsa_reuse, p = m->qsa_prompt_reuse;
  }
  double a = 0, b = 0;
  for (const KvBuf& kb : s.kv) {
    if (!kb.qsa_host()) continue;
    const QsaCache& c = kb.qsa;
    const double group =
        double(c.group) * (double(c.host_k_row) + double(c.host_v_row) + (kb.ks ? 2.0 * c.nkv * sizeof(float) : 0.0));
    const int groups = std::max(1, s.max_ctx / c.group);
    a += qsa_fetched(r, c.slots, c.keep, groups) * group;
    b += qsa_fetched(p, c.slots, c.keep, groups) * group;
  }
  *round = uint64_t(a + 0.5), *prompt = uint64_t(b + 0.5);
}

}  // namespace

int seq_size_with_reuse(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, size_t* gather_pool,
                        size_t* gather_lse, std::vector<int8_t>* homes) {
  std::shared_lock residency(m->residency_mu);
  flyx_seq s;
  if (!take_method(m, layout, &s)) return fail("a K/V layout this backend does not read");
  s.dry = true;
  s.dry_demand_end = layout->demand_end;
  s.allow_paged_kv = paged::dry_takes_slots(layout->paged_kv, m->paged != nullptr, vmm_supported());
  s.pinned_budget = kv_pinned_budget(m->opt);
  apply_layout_boundaries(layout, &s);
  size_t lazy_device = 0;
  GraphRoom room;  // for its round graphs: the device memory the driver takes for them
  try {
    {
      std::lock_guard lock(m->prefill_mu);
      build_seq(m, layout->max_ctx, &s);
      lazy_device = quote_paged_draft(m, &s);
    }
    // Plans no session captured yet sized first (graphs.cpp); before the experts open deferred are packed, estimated
    // from their programs (no round of them may be captured then), and counted on the packed layers at the next.
    room = graph_room(s, true);
  } catch (const std::exception& e) {
    return fail_exception(e);
  }
  *out = {};
  // Include the VMM granularity rounding of the device arena so --vram-reserve 0 does not undercount the last piece.
  size_t arena_pad = 0;
  if (vmm_supported() && (s.arena_dev_bytes || s.page_spill_vram))
    arena_pad = arena_padding(s.arena_dev_bytes, s.page_spill_vram, vmm_granularity());
  out->device = s.dry_bytes + arena_pad + s.page_spill_vram + room.total() + lazy_device;
  out->host = s.dry_host_bytes + s.page_spill_host;
  out->host_mapped = s.dry_mapped_bytes;
  // What the session pins past the room the process may still pin: its host bytes but the K/V's pageable layers (the
  // split above already put as many K/V layers there as it takes to fit, so the rest is what no spill gives back: the
  // low-bit copies its rounds stream, the checkpoints and the staging).  seq_new's cudaHostAlloc of them fails there:
  // Qwen4-35B UD-Q5_K_XL under `flyx serve` defaults on an RTX 5070 Ti with 32 GB of RAM left 0 to 665 MB of Windows'
  // budget after the expert pages and published 391K to 1M tokens, whose session no request could make.  The room is
  // the live budget (Windows' lend less the process's usage, the weights' pins among it; unlimited elsewhere), never
  // an explicit pinned_host_mb: that caps the K/V's page-locked layers (kv_pinned_budget, the split above), not the
  // checkpoints and staging every session pins, so pinned_host_mb=0 off Windows refused every context.
  const uint64_t pinned_room = host_pinned_budget();
  const uint64_t locked = s.dry_host_bytes - std::min(s.dry_host_bytes, s.dry_pageable_bytes);
  out->pinned_short = pinned_room != UINT64_MAX && locked > pinned_room ? locked - pinned_room : 0;
  out->pinned = locked;
  out->demand_device = s.dry_demand_bytes;
  out->unpaged_device =
      s.arena_dev_bytes + s.dry_tier_bytes + arena_pad + s.page_spill_vram + room.total() + lazy_device;
  out->graph_device = room.own;
  out->graph_batch_device = room.batch;
  out->device_positions = std::min(s.device_positions, layout->max_ctx);
  out->strata_from = s.kv_method == FLYX_KV_STRATA ? s.strata_from : layout->max_ctx;
  out->copies = s.copies;
  // ABI 113: the capacity the build gave it, whether it bound the slots' objects, and its caches' homes: the target's,
  // then the drafters' (ABI 147), each list in state order, which for the drafters' is their drafter ordinal.
  out->kv_cap = s.cap;
  out->rows_cap = s.rows_cap;
  out->wide_rows = m->wide_rows;
  out->draft_ring_slots = s.dring.slots();
  out->paged = s.binds_paged_slots() ? 1 : 0;
  out->n_kv_home = target_kv_count(m);
  out->n_draft_kv_home = int32_t(m->states.kv.size()) - out->n_kv_home;
  if (homes) {
    homes->clear();
    if (s.kv_home.size() != m->states.kv.size()) return fail("seq_kv_geometry: a cache the build placed nowhere");
    for (bool draft : {false, true})
      for (size_t i = 0; i < s.kv_home.size(); ++i)
        if (m->states.kv[i].draft == draft) homes->push_back(s.kv_home[i]);
  }
  qsa_row_bytes(m, s, &out->qsa_round_bytes, &out->qsa_prompt_bytes);
  if (gather_pool) *gather_pool = s.transient_pool_bytes;
  if (gather_lse) *gather_lse = s.strata.lse ? s.strata_lse_bytes : 0;
  return 0;
}

int seq_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
  return seq_size_with_reuse(m, layout, out, nullptr, nullptr);
}

int seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes,
                    int32_t n) try {
  if (!m || !layout || !out) return fail("seq_kv_geometry: null argument");
  if (n < 0 || (n > 0 && !homes)) return fail("seq_kv_geometry: homes holds no " + std::to_string(n) + " entries");
  std::vector<int8_t> placed;
  if (const int r = seq_size_with_reuse(m, layout, out, nullptr, nullptr, &placed); r != 0) return r;
  for (size_t i = 0; i < placed.size() && i < size_t(n); ++i) homes[i] = placed[i];
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "seq_kv_geometry: ");
}

int memory(flyx_bmodel* m, flyx_memory_info* out) {
  *out = {};
  if (device_lost()) return fail_device_lost();  // an engine asks after a failure (FLYX_ERR_DEVICE)
  std::shared_lock residency(m->residency_mu);
  out->weights = m->bytes;
  {
    std::lock_guard lock(m->prefill_mu);
    out->workspace = m->prefill_bytes + m->owned_prefill_bytes.load(std::memory_order_relaxed) +
                     m->qsa_stage_held.load(std::memory_order_acquire) +
                     m->prefill_embeds_cap * sizeof(float) +
                     m->prefill_embed_rows_cap * sizeof(int32_t) +
                     m->prefill_pos3d_cap * sizeof(int32_t);
  }
  size_t fr = 0, tot = 0;
  if (!gpu_memory(&fr, &tot)) return fail("cudaMemGetInfo failed");
  out->free = fr;
  out->total = tot;
  out->process = gpu_process_memory();
  out->reserve_floor = device_reserve_floor();
  // Live WDDM local-segment headroom (every load's paged residency) so temporary prefill allocations and the solver
  // share the exact same live DXGI limit.
  out->reserve_floor = wddm_budget_reserve(fr, out->reserve_floor);
  out->granularity = vmm_piece_bytes();
  // Exclude live external PoolVmmBuf allocations (session Strata scratch / SparseKvFetcher + persistent
  // workspace prefill_vmm / qsa_stage_vmm, already accounted in session / workspace) from reclaimable paged_device.
  // Non-VMM fallback pageable_stage_bytes (0 when backed by DevicePool) is added alongside.
  const size_t paged_dev = m->paged_dev_bytes.load(std::memory_order_relaxed);
  const size_t ext_dev = m->external_pool_bytes();
  out->paged_device = (paged_dev > ext_dev ? (paged_dev - ext_dev) : 0) +
                      m->pageable_stage_bytes.load(std::memory_order_relaxed);
  out->paged_pinned = m->paged ? (uint64_t(m->paged->host_pool().created_bytes()) +
                                  uint64_t(m->paged->transfer_engine().total_accounted_pinned_bytes()))
                               : m->pinned_weight_bytes.load(std::memory_order_relaxed);
  out->paged_pageable = m->pageable_weight_bytes.load(std::memory_order_relaxed);
  out->reclaimable_device = 0;
  return 0;
}

namespace {
// Where the arrays of a strata scratch lie in its one block, whoever allocates it.
struct StrataScratchLayout {
  size_t sel = 0, sel_n = 0, lse = 0, cand = 0, cand_key = 0, cand_n = 0, qr = 0, delta = 0;
  size_t lse_bytes = 0;  // 0: no scores (StrataSel::recent_only)
  size_t bytes = 0;
};

// The layout for `rows` rows of `shape` over `cap` positions, `st.how` and `st.slices` set; sets st's strides and
// chunks.
StrataScratchLayout lay_out_strata(const flyx_bmodel* m, int cap, const StrataShape& shape, int rows,
                                    StrataScratch& st) {
  st.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
  st.sel_stride = std::max(1, st.how.groups(cap));
  // the selection's chunks: about strata_chunk pairs each (default kStrataSelDefaultChunk = 4096),
  // capped at kStrataSelChunks so contexts past 1M scale up to kStrataSelChunk (4M positions max)
  const int per = m->opt.kernels.strata_chunk;
  st.chunks = int(std::clamp<int64_t>((int64_t(st.lse_stride) + per - 1) / per, 1, kStrataSelChunks));
  if ((st.lse_stride + st.chunks - 1) / st.chunks > kStrataSelChunk)  // past 4M positions
    throw std::runtime_error("flyx-cuda: strata attention takes contexts up to " +
                             std::to_string(2 * kStrataSelChunk * kStrataSelChunks) + " positions");
  StrataScratchLayout l;
  const auto reserve = [&l](size_t bytes) {
    return std::exchange(l.bytes, size_add(l.bytes, checkpoint_align(bytes)));
  };
  const size_t heads = size_t(rows) * shape.nkv;
  l.sel = reserve(heads * st.sel_stride * sizeof(int));
  l.sel_n = reserve(heads * sizeof(int));
  if (!st.how.recent_only()) {
    l.lse_bytes = size_t(rows) * shape.nh * st.lse_stride * sizeof(__half);
    l.lse = reserve(l.lse_bytes);
    if (st.chunks > 1) {
      const size_t candidates = heads * st.chunks * st.sel_stride;
      l.cand = reserve(candidates * sizeof(int));
      l.cand_key = reserve(candidates * sizeof(uint32_t));
      l.cand_n = reserve(heads * st.chunks * sizeof(int));
    }
  }
  l.qr = reserve(size_t(rows) * shape.nh * shape.hd * sizeof(float));
  const int g_hd = shape.g_hd > 0 ? shape.g_hd : shape.nh / shape.nkv * shape.hd;
  const size_t delta_bytes = heads * st.slices * (2 * size_t(g_hd) + 8) * sizeof(float);
  // k_strata_select_part is the last reader of st.lse; k_strata_delta only writes st.delta afterward.
  l.delta = l.lse_bytes >= delta_bytes ? l.lse : reserve(delta_bytes);
  return l;
}

void place_strata(const StrataScratchLayout& l, uint8_t* base, StrataScratch& st) {
  const bool scores = l.lse_bytes > 0, candidates = scores && st.chunks > 1;
  st.sel = reinterpret_cast<int*>(base + l.sel);
  st.sel_n = reinterpret_cast<int*>(base + l.sel_n);
  st.lse = scores ? reinterpret_cast<__half*>(base + l.lse) : nullptr;
  st.cand = candidates ? reinterpret_cast<int*>(base + l.cand) : nullptr;
  st.cand_key = candidates ? reinterpret_cast<uint32_t*>(base + l.cand_key) : nullptr;
  st.cand_n = candidates ? reinterpret_cast<int*>(base + l.cand_n) : nullptr;
  st.qr = reinterpret_cast<float*>(base + l.qr);
  st.delta = reinterpret_cast<float*>(base + l.delta);
}
}  // namespace

void strata_scratch(const flyx_bmodel* m, flyx_seq* s, StrataScratch& st, const StrataShape& shape, int rows) {
  const StrataScratchLayout l = lay_out_strata(m, s->cap, shape, rows, st);
  place_strata(l, s->alloc<uint8_t>(l.bytes), st);
  if (&st == &s->strata) s->strata_lse_bytes = l.lse_bytes;
}

namespace {
// The scratch of low-bit copies the plan moves, allocated apart from the arena once one is active.
StrataScratchLayout paged_strata_layout(const flyx_bmodel* m, const flyx_seq* s, int rows, StrataScratch& st) {
  st.how = strata_selection(m, /*bits=*/2);
  return lay_out_strata(m, s->cap, s->paged_strata, rows, st);
}

void allocate_paged_strata(const flyx_bmodel* m, flyx_seq* s, size_t total) {
  if (m->paged && vmm_supported()) {
    if (!s->paged_strata_vmm) s->paged_strata_vmm.reset(new paged::PoolVmmBuf());
    const size_t prev_mapped = s->paged_strata_vmm_bytes;
    s->paged_strata_vmm->allocate(&m->paged->device_pool(), total);
    const size_t now_mapped = s->paged_strata_vmm->mapped_bytes();
    if (now_mapped >= prev_mapped) {
      m->paged_session_ext_dev_bytes.fetch_add(now_mapped - prev_mapped, std::memory_order_relaxed);
    } else {
      m->paged_session_ext_dev_bytes.fetch_sub(prev_mapped - now_mapped, std::memory_order_relaxed);
    }
    s->paged_strata_vmm_bytes = now_mapped;
    s->paged_strata_buf = s->paged_strata_vmm->bytes_ptr();
  } else {
    CK(cuda_alloc_device(&s->paged_strata_buf, total));
  }
  s->paged_strata_buf_bytes = total;
}

// Count separately from the arena. Adding this to the arena probe would allocate it twice.
size_t quote_paged_draft(const flyx_bmodel* m, flyx_seq* s) {
  if (s->paged_strata.nh <= 0) return 0;
  int layers = 0;
  size_t row_most = 0, head_bytes_most = 0;
  bool scaled = false;
  for (const KvBuf& kb : s->kv) {
    if (kb.paged_draft_id < 0) continue;
    ++layers;
    row_most = std::max(row_most, kb.row);
    head_bytes_most = std::max(head_bytes_most, size_t(kv_storage::row_bytes(1, kb.paged_kv_hd, kb.fmt)));
    if (kb.paged_k_scale_off > 0) scaled = true;
  }
  if (!layers) return 0;
  const int rows = std::clamp(m->round_rows, 1, FLYX_MAX_ROWS);
  StrataScratch st{};
  const size_t gran = vmm_supported() ? vmm_granularity() : size_t(1);
  auto round_vmm = [gran](size_t b) -> size_t {
    return (b > 0 && gran > 1) ? ((b + gran - 1) / gran * gran) : b;
  };
  const size_t scratch = round_vmm(paged_strata_layout(m, s, rows, st).bytes);
  const int nkv = s->paged_strata.nkv;
  // The fetcher's rings and gather, and the one staging its materializations reuse (at the session's capacity): the
  // device buffers sync_bindings and materialize_from_pageable allocate past the arena (each one PoolVmmBuf when VMM
  // is active, rounded up to a VMM granule).
  const size_t fetcher = size_add(
      round_vmm(paged::SparseKvFetcher::estimate_vram_bytes_row(layers, nkv, row_most, scaled, rows, st.sel_stride)),
      round_vmm(paged::SparseKvFetcher::estimate_materialize_bytes_row(s->cap, nkv, row_most, scaled)));
  const size_t pinned = paged::SparseKvFetcher::estimate_pinned_bytes_row(
      layers, nkv, row_most, head_bytes_most, scaled, rows, std::max(m->wide_rows, 1), st.sel_stride);
  s->dry_host_bytes = size_add(s->dry_host_bytes, pinned);
  return size_add(scratch, fetcher);
}
}  // namespace

bool ensure_paged_strata_scratch(const flyx_bmodel* m, flyx_seq* s, int want_rows) {
  if (!m || !s || s->dry || s->paged_strata.nh <= 0 || s->paged_strata.nkv <= 0 || s->paged_strata.hd <= 0)
    return false;
  const int rows = std::clamp(std::max({want_rows, m->round_rows, 1}), 1, FLYX_MAX_ROWS);
  if (s->paged_strata_buf && s->strata_rows >= rows) return false;
  if (s->paged_strata_buf) {
    CK(cudaStreamSynchronize(s->st));
    if (s->paged_strata_vmm) {
      m->paged_session_ext_dev_bytes.fetch_sub(s->paged_strata_vmm_bytes, std::memory_order_relaxed);
      s->paged_strata_vmm->release();
      s->paged_strata_vmm_bytes = 0;
    } else {
      cudaFree(s->paged_strata_buf);
    }
    s->paged_strata_buf = nullptr;
    s->paged_strata_buf_bytes = 0;
  }
  s->strata = {};
  const StrataScratchLayout l = paged_strata_layout(m, s, rows, s->strata);
  allocate_paged_strata(m, s, l.bytes);
  place_strata(l, s->paged_strata_buf, s->strata);
  s->strata_rows = rows;
  s->strata_lse_bytes = l.lse_bytes;
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: lazy paged strata scratch allocated: %.1f MiB (rows=%d, cap=%d)\n",
                 double(l.bytes) / double(1 << 20), rows, s->cap);
  return true;
}

// The bytes of a checkpoint's slot in host memory (ensure_checkpoint_slot lays it out): per gated delta net its
// state and convolution window, per ring of slots the K and V (and their FP8 scales) of its sink and window
// (window_ring_keep_rows), per ShortConv its window, and the hidden ring's row, each 256-byte aligned.  The pinned
// budget's split (alloc_state) and the dry sizing count FLYX_CHECKPOINTS of them, which the checkpoints take as they
// are made.
size_t checkpoint_slot_bytes(const flyx_bmodel* m, const flyx_seq* s) {
  size_t n = 0;
  auto add = [&](size_t bytes, size_t copies = 1) { n = size_add(n, size_mul(copies, checkpoint_align(bytes))); };
  const TargetKvVisits ckpt_kv_visit = target_kv_visits(m);
  int target_ord = 0;
  auto kv_part = [&](size_t i) {
    // A LIVE-bound window cache's ring is the manifest's slot count (alloc_state takes it, linear at or past the
    // cap), so its checkpoint slot is sized by the same count; any other ring is swa_ring_of's (live_manifest_ring).
    SwaRing ring = swa_ring_of(m, s, i);
    {
      const int v_idx = ckpt_kv_visit.of(i, target_ord);
      if (const int64_t slots = live_manifest_ring(m, s, i, v_idx); slots > 0)
        ring.slots = slots < s->cap ? int(slots) : 0;
    }
    const int ord_i = m->states.kv[i].draft ? -1 : target_ord;
    if (!m->states.kv[i].draft) ++target_ord;
    if (ring.slots) {
      const KvSpec& k = m->states.kv[i];
      const size_t rows = window_ring_keep_rows(ring.slots, ring.sink, ring.window);
      add(size_mul(rows, kv_row_bytes(k)), 2);
      if (k.scaled()) add(size_mul(size_mul(rows, size_t(k.nkv)), sizeof(float)), 2);
    } else if (m->states.kv[i].sparse) {
      const KvSpec& k = m->states.kv[i];
      const QsaShape qs = qsa_shape(m, int(i));
      const int mode = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
      // Hosted as alloc_state hosts it: by the cache's own device part (cache_device_positions), never the
      // sequence's scalar (the least of the tiered caches' parts), which can leave a hosted QSA cache's window out
      // (ensure_checkpoint_slot then refuses the checkpoint) or count one kept on the device.
      const int dp = paged::cache_device_positions(s->device_positions_per_cache, ord_i, s->device_positions, s->cap);
      const int v_idx = ckpt_kv_visit.of(i, ord_i);
      if (!qsa_uses_paged(m, s, int(i), v_idx) && qsa_hosted(m, s, qs, dp) && mode != kQsaStoreExact) {
        const size_t rows = size_t(qs.keep * qs.group);
        add(size_mul(rows, kv_row_bytes(k)), 2);
        if (k.scaled()) add(size_mul(size_mul(rows, size_t(k.nkv)), sizeof(float)), 2);
      }
    }
  };
  for_each_state_part(m, kCheckpointOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::gdn: {
        const GdnDims& gd = m->states.gdn[i];
        add(size_mul(size_mul(size_mul(gd.nv, gd.dv), gd.dk), sizeof(float)));
        add(size_mul(size_mul(gd.ck - 1, gd.C()), sizeof(float)));  // the window, gd.updates steps a row wide
        break;
      }
      case StatePart::sconv: {
        const ShortConvSpec& sc = m->states.sconv[i];
        add(size_mul(size_mul(sc.conv - 1, sc.channels), sizeof(float)));
        break;
      }
      case StatePart::index: {
        const IndexSpec& ix = m->states.index[i];
        add(size_mul(size_mul(size_t(std::max(1, ix.group)), size_t(ix.dim + 3)), sizeof(float)));
        break;
      }
      case StatePart::kv: kv_part(i); break;
      case StatePart::ring:
        if (m->states.ring_width) add(size_mul(m->states.ring_width, sizeof(float)));
        break;
      case StatePart::head:
        if (m->hidden > 0) add(size_mul(size_t(m->hidden), sizeof(float)));
        break;
    }
  });
  return n;
}

static HybridMailbox* allocate_hybrid_box(flyx_bmodel* m, flyx_seq* s) {
  const int k = m->cpu_execution ? m->cpu_execution->max_k() : 0;
  const int n = m->cpu_execution ? m->cpu_execution->max_n() : 0;
  HybridMailbox layout{};
  const size_t bytes = hybrid_mailbox_layout(k, n, &layout);
  auto* box = reinterpret_cast<HybridMailbox*>(s->host_alloc<uint8_t>(bytes));
  if (s->dry) return nullptr;
  void* device = nullptr;
  CK(cudaHostGetDevicePointer(&device, box, 0));
  if (device != box) throw std::runtime_error("hybrid cold experts: mapped host memory at another device address");
  box->x_at = layout.x_at;
  box->dx_at = layout.dx_at;
  box->ds_at = layout.ds_at;
  box->out_at = layout.out_at;
  box->ld_out = layout.ld_out;
  box->rows = layout.rows;
  box->K_max = layout.K_max;
  box->N_max = layout.N_max;
  box->cache_busy = nullptr;
  box->doorbell = box->ticket = 0;
  return box;
}

// Derive a wider session rows_cap for paged models with hosted QSA caches when no explicit --prefill-chunk
// fixed the pass width (qsa_rows_cap != 0 and plan_rows is unset or the 256-row default base plan).
// Bounded by each hosted QSA cache's remaining device-position headroom past sink + exact_window + 3*group
// + min_slots*group (reserving at least half of that headroom for decode LRU slots so b.qsa_cells() never
// overflows cache_dp and c.slots is never starved), max_ctx, a 64 MiB ceiling on extra ring memory, and 2048
// rows (matching qsa_enc_cap), floored to a power of two >= 256. Runs identically in dry and live build_seq.
int hosted_qsa_prefill_rows_cap(const flyx_bmodel* m, const flyx_seq* s) {
  constexpr int kDefaultCap = 256;
  constexpr int kMaxCap = 2048;
  constexpr size_t kExtraRingBudget = size_t(64) << 20;
  if (!m || !s || s->max_ctx <= kDefaultCap) return 0;

  const TargetKvVisits kv_visit = target_kv_visits(m);
  bool any_hosted_qsa = false;
  int min_tail_budget = std::min(s->max_ctx, kMaxCap);
  size_t bytes_per_row = 0;
  size_t max_enc_k_row = 0;
  size_t max_enc_v_row = 0;
  int ord = 0;
  for (size_t i = 0; i < m->states.kv.size(); ++i) {
    const KvSpec& k = m->states.kv[i];
    const int ord_i = k.draft ? -1 : ord++;
    const int cache_dp =
        paged::cache_device_positions(s->device_positions_per_cache, ord_i, s->device_positions, s->cap);
    const QsaShape qs = k.sparse ? qsa_shape(m, int(i)) : QsaShape{};
    const int paged_v = kv_visit.of(i, ord_i);
    const bool qsa = !qsa_uses_paged(m, s, int(i), paged_v) && qsa_hosted(m, s, qs, cache_dp);
    const size_t layers = size_t(std::max(1, k.layers));
    const size_t kv_row =
        size_mul(layers, 2 * kv_row_bytes(k) + (k.scaled() ? 2 * size_t(k.nkv) * sizeof(float) : 0));
    if (qsa) {
      any_hosted_qsa = true;
      const int store = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
      const int64_t sink = kv_storage::qsa_sink(qs.group, qs.keep);
      const int64_t exact_window = store ? int64_t(qs.keep) * qs.group : 0;
      const int64_t min_slots = std::max(qs.keep, m->opt.qsa_slots > 0 ? m->opt.qsa_slots : qs.keep);
      const int64_t fixed_overhead = sink + exact_window + 3ll * qs.group + min_slots * qs.group;
      if (cache_dp >= 0 && cache_dp < s->max_ctx) {
        const int64_t avail_tail = int64_t(cache_dp) > fixed_overhead ? (int64_t(cache_dp) - fixed_overhead) : 0;
        const int layer_tail_cap = int(std::min<int64_t>(int64_t(kMaxCap), avail_tail / 2));
        min_tail_budget = std::min(min_tail_budget, layer_tail_cap);
      }
      bytes_per_row = size_add(bytes_per_row, kv_row);
      if (store != kQsaStoreExact) {
        if (!(store == kQsaStoreK8V4 && k.fp8()))
          max_enc_k_row = std::max(max_enc_k_row, size_t(qsa_host_k_row(store, k.nkv, k.hd, k.fmt)));
        max_enc_v_row = std::max(max_enc_v_row, size_t(qsa_host_v_row(store, k.nkv, k.hd, k.fmt)));
      }
    } else if (k.window > 0 || k.draft || tiered_cache(m, k)) {
      bytes_per_row = size_add(bytes_per_row, kv_row);
    }
  }
  if (!any_hosted_qsa) return 0;

  for (const IndexSpec& ix : m->states.index) {
    bytes_per_row = size_add(bytes_per_row, size_mul(size_t(ix.dim + 3), sizeof(float)));
  }
  bytes_per_row = size_add(bytes_per_row, size_add(max_enc_k_row, max_enc_v_row));

  const int mem_extra =
      bytes_per_row > 0 ? int(std::min<size_t>(size_t(kMaxCap), kExtraRingBudget / bytes_per_row)) : kMaxCap;
  const int mem_cap = std::min(kMaxCap, kDefaultCap + mem_extra);
  const int upper = std::min({s->max_ctx, kMaxCap, min_tail_budget, mem_cap});
  if (upper <= kDefaultCap) return kDefaultCap;
  int cap = kDefaultCap;
  while (cap <= upper / 2) cap *= 2;
  return cap;
}

namespace {

// The streams and events of a sequence that is run or captured.
void open_streams(flyx_bmodel* m, flyx_seq* s) {
  CK(create_stream_flags(&s->st, cudaStreamNonBlocking));
  create_side(&s->side, m->opt.side_ahead);
  if (m->need.max_bank) prepare_sublayer_clusters(m->opt.kernels.sc_cluster);
  if (m->need.moe_experts && sm90_or_newer()) {
    create_side(&s->expert_side);
    CK(create_event_flags(&s->expert_read, cudaEventDisableTiming));
  }
  // Weights asked of L2 ahead, where the GPU's table or the options name the blocks to ask them from: an attention
  // group's input projections (ahead_blocks), a gated delta net's output projection in GGML blocks
  // (gdn_ahead_blocks), a gated delta net or attention block's input projection in GGML blocks after a MoE block
  // (mixer_ahead_blocks).
  const KernelOptions& ko = m->opt.kernels;
  if (((m->need.round_q8 && ko.ahead_blocks > 0) || (m->need.gdn_out_blocks && ko.gdn_ahead_blocks > 0) ||
       (m->need.mixer_in_blocks && m->need.moe_experts > 0 && ko.mixer_ahead_blocks > 0)) &&
      sm90_or_newer())
    create_side(&s->ahead_side);
  if (paged_gather_bytes(m, 1) > 0) {
    create_side(&s->gather_side);
    if (m->opt.expert_cache && m->opt.expert_overlap) {
      create_side(&s->experts_in, /*ahead=*/true);
      create_side(&s->experts_out);
    }
    CK(create_event_flags(&s->gather_gate, cudaEventDisableTiming));
    s->pass_lane.create(kPassGatherLaneEvents, /*high_priority=*/false);
    CK(create_event_flags(&s->pass_counted, cudaEventDisableTiming));
  }
  if (!m->states.gdn.empty() && m->opt.kernels.fold_ahead) create_side(&s->fold_side);
  for (auto& e : s->ev) CK(create_event_flags(&e, cudaEventDisableTiming));
  CK(create_event_flags(&s->idle_ev, cudaEventDisableTiming));
  CK(create_event_flags(&s->ready_ev, cudaEventDisableTiming));
}

// Its device and host arenas, of the bytes a dry sizing counted.
void open_arenas(flyx_seq* s) {
  if (s->arena_dev_bytes > 0) {
    // In pieces where the driver maps memory (Windows places them as allocations that small: kPiecesFloor); a
    // sequence only captured, never run, over one piece; else one allocation.
    void* p = s->capture_only ? device_alias(s->arena_dev_bytes, &s->arena_pieces)
                              : device_pieces(s->arena_dev_bytes, &s->arena_pieces);
    if (!p) {
      s->allocs.reserve(s->allocs.size() + 1);
      p = device_malloc(s->arena_dev_bytes);
      s->allocs.push_back(p);
    }
    if (!s->capture_only) CK(cudaMemsetAsync(p, 0, s->arena_dev_bytes, s->st));
    s->dev_arena = static_cast<unsigned char*>(p);
    s->dev_arena_cap = s->arena_dev_bytes;
  }
  if (s->arena_host_bytes > 0) {
    s->host_arena = static_cast<unsigned char*>(s->host_arena_alloc(s->arena_host_bytes));
    s->host_arena_cap = s->arena_host_bytes;
  }
}

// The rows it takes: its K/V's positions, a prompt pass's rows and the rows its rings take at a time.
void set_row_limits(const flyx_bmodel* m, int32_t max_ctx, flyx_seq* s) {
  s->max_ctx = max_ctx;
  // past the context: a round's rows, and EAGLE-4's tree nodes (P->position - 1 + node, eagle4_draft_tree)
  s->cap = max_ctx + std::max({2 * FLYX_MAX_ROWS, m->wide_rows, m->drafters.tree_slots()});
  const int plan_rows = sequence_prefill_width(m->prefill_plans, m->prefill_rows);
  const int sub_rows = m->layer_major.sub_rows;
  s->pass_cap = std::max(plan_rows > 0 ? plan_rows : 256, FLYX_MAX_ROWS);
  if (m->opt.qsa_rows_cap != 0 && (plan_rows == 0 || plan_rows == 256) && sub_rows == 0 &&
      m->owned_prefill_widths.empty())
    s->pass_cap = std::max(s->pass_cap, hosted_qsa_prefill_rows_cap(m, s));
  // A layer-major pass writes its rows to a ring a sub-pass at a time (LayerMajor): the rings hold a sub-pass's rows.
  s->rows_cap = sub_rows ? std::min(s->pass_cap, std::max(sub_rows, FLYX_MAX_ROWS)) : s->pass_cap;
  if (!m->owned_prefill_widths.empty()) s->rows_cap = std::max(s->rows_cap, *m->owned_prefill_widths.rbegin());
}

// The pinned blocks its launches write and its rounds' results come back in.
void alloc_launch_slots(const flyx_bmodel* m, flyx_seq* s) {
  s->params_host = s->pinned_alloc<DevParams>(1);
  s->gen_host = s->pinned_alloc<DevGen>(1);
  s->mask_host = s->pinned_alloc<uint32_t>(size_t((m->vocab + 31) / 32));
  s->drafts_host = s->pinned_alloc<int>(size_t(flyx_seq::kDraftSlots) * (FLYX_MAX_WIDE_ROWS + 1));
  s->tree_host = s->pinned_alloc<TreeRows>(size_t(flyx_seq::kDraftSlots));
  s->stop_host = s->pinned_alloc<flyx_stop_policy>(size_t(flyx_seq::kDraftSlots));
  s->tree_cal_host = s->pinned_alloc<flyx_tree_calibration>(size_t(flyx_seq::kDraftSlots));
  s->ring_host = s->pinned_alloc<flyx_round_result>(size_t(kRing));
  if (!s->dry) CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->ring_host_dev), s->ring_host, 0));
  s->tok_host = s->pinned_alloc<int>(size_t(s->pass_cap));
}

// The rows of its rounds (flyx_bmodel::wide_rows: up to FLYX_MAX_WIDE_ROWS for a wide lookup round; a prompt pass runs
// in the model's).
void alloc_round_rows(flyx_bmodel* m, flyx_seq* s) {
  s->ld_proj = m->need.proj;
  s->ld_act = m->need.act;
  // The mapped experts' gather rows before take_round_rows, which sizes gathered, gather_ids and gather_slot by them;
  // none where no layer gathers (avoiding hundreds of MiB of unused multi-row gather scratch that displaces resident
  // experts).  A dry sizing (seq_size) and a live build read the same reserve here, and build_sequence
  // copies the probe's rows into the live sequence, so the priced scratch is the built scratch.  The paged reserve
  // itself (max_paged_gather_rows) reads the separate class's measured rates, not the decode flags a first session
  // has not published yet; the paged_gather_bytes(m, 1) guard stays: it is the size source take_round_rows prices the
  // copies from, and the paged fits check repeats it per layer at its own pair count.
  if (s->own.gather_rows < 0) {
    const bool gathers = m->opt.expert_gather && paged_gather_bytes(m, 1) > 0;
    s->own.gather_rows =
        gathers ? paged::max_paged_gather_rows(m, std::min(FLYX_MAX_ROWS, std::max(1, m->round_rows))) : 0;
  }
  take_round_rows(m, m->wide_rows, &s->own,
                  [s](size_t bytes) { return static_cast<void*>(s->alloc<unsigned char>(bytes)); });
}

// The CPU's cold experts: the records its device side keeps and the mapped mailbox.
void alloc_hybrid(flyx_bmodel* m, flyx_seq* s) {
  if (m->need.moe_topk <= 0) return;
  // The device's records in seq_bytes whenever the model may compute experts on the CPU, so that a later prefill ->
  // decode phase switch that lazily activates the worker pool never allocates VRAM outside seq_bytes.
  if (m->cpu_execution) {
    s->own.hybrid_visit = s->alloc<HybridVisit>(1);
    s->own.hybrid_ids = s->alloc<int>(size_t(FLYX_MAX_ROWS * m->need.moe_topk));
    if (!s->dry) CK(cudaMemset(s->own.hybrid_visit, 0, sizeof(HybridVisit)));
  }
  // Charge the mapped mailbox to the host arena even if a later plan first enables CPU work.
  if (m->cpu_workers() || (s->dry && m->cpu_execution && m->cpu_execution->max_k() > 0))
    s->own.hybrid_box = allocate_hybrid_box(m, s);
}

// A prompt pass on the bound decode layout (seq_limits' bound_rows), as wide as the layout asks and one pass of the
// sequence takes; and the ring a pass gathers its paged experts in, which covers that pass too.
void alloc_bound_pass(flyx_bmodel* m, flyx_seq* s) {
  s->own.bound_pass_rows = bound_pass_rows(m, s->own.bound_pass_rows, s->max_pass_rows);
  if (s->own.pass_ring_bytes < 0)
    s->own.pass_ring_bytes =
        int64_t(paged_pass_gather_bytes(m, std::max({s->pass_cap, s->rows_cap, s->own.bound_pass_rows})));
  if (!s->dry) m->pass_ring_bytes.store(uint64_t(s->own.pass_ring_bytes), std::memory_order_relaxed);
  if (s->own.pass_ring_bytes > 0) s->pass_count_host = s->pinned_alloc<int>(1);
  if (s->own.bound_pass_rows <= 0) return;
  // Its workspace is carved here, beside everything a pass reads (PagedPassScope's own_ws_), and where the pass is
  // wider than the shared prefill buffers (pass_cap) its row buffers too, laid out as a temporary plan's of one pass
  // (with the pass rings max_pass_rows counts on): nothing is mapped for either, and the sequence's bytes count both.
  s->own.bound_ws_bytes = checkpoint_align(prefill_pass_workspace_bytes(m, s->own.bound_pass_rows));
  s->own.bound_ws = s->alloc<uint8_t>(s->own.bound_ws_bytes);
  if (s->own.bound_pass_rows > s->pass_cap) {
    LayerMajor one_pass;
    one_pass.pass_rings = true;
    s->bound_bufs_bytes = prefill_carried_bytes(m, s->own.bound_pass_rows, one_pass, nullptr);
    TakeFrom bound{s->alloc<uint8_t>(s->bound_bufs_bytes)};
    carve_prefill(m, s->own.bound_pass_rows, &one_pass, &s->bound_bufs, std::ref(bound));
  }
  if (!s->dry) {  // a session's room (not seq_size's quote, nor a scratch sequence)
    m->bound_ws_bytes.store(s->own.bound_ws_bytes, std::memory_order_relaxed);
    m->bound_bufs_bytes.store(s->bound_bufs_bytes, std::memory_order_relaxed);
    m->bound_pass_rows.store(s->own.bound_pass_rows, std::memory_order_relaxed);
  }
}

// The scratch no two of which are live at once, each over the strata's sums (strata.lse) where they are large enough,
// else over one pool:
//   1. head / draft head: logits + cz + ci (live in *_draft, head, choose_rows, and post-round read_logits); where the
//      sums hold only one of the two, the logits or cz + ci
//   2. QSA indexer: index_scores + index_select_scratch (live only in qsa_score_and_select)
//   3. attention: qsa_spill + own.part (live together inside qsa_selected_attention; own.part stays outside the pool
//      when strata.lse is present because attention_strata reads strata.lse and own.part concurrently)
//   4. MoE gather: own.gathered (live only inside moe_layer / gathered_experts during R > 1 rounds and prompt passes:
//      the larger of the rounds' copies and the passes' ring, paged_pass_gather_bytes)
//   5. NVFP4 split-K TMA partial sums: own.scratch.fp4_parts (live only during a single main-stream gemm_fp4_tma
//      launch; side_scratch clears it). Aliases cz+ci (always disjoint from logits) at 0 extra VRAM whenever
//      cz+ci >= fp4_parts_b and MoE gather cannot overlap an NVFP4 shared expert (gather_b == 0 || !n.moe_shared_fp4);
//      otherwise carved dedicatedly inside seq_bytes.
void share_transients(const flyx_bmodel* m, flyx_seq* s) {
  const RowNeeds& n = m->need;
  const int V = m->vocab, head_rows = s->top_rows;
  // The rows `logits` holds of a round's head: a round's 16 (or a block drafter's rows), or a wide round's where the
  // head scores them at once (flyx_bmodel::head_once_rows).
  const int logit_rows = std::max(head_rows, m->head_once_rows);
  const int logit_cols = std::max(V, m->drafters.any() ? kDraftPickFloats : 0);
  const size_t logits_b = checkpoint_align(size_t(logit_rows) * logit_cols * sizeof(float));
  const size_t cz_b = checkpoint_align(size_t(head_rows) * V * sizeof(float));
  const size_t ci_b = checkpoint_align(size_t(head_rows) * V * sizeof(int));
  const size_t pass_ring_b = size_t(s->own.pass_ring_bytes);
  const size_t gather_b = checkpoint_align(std::max(s->own.gather_buf_bytes, pass_ring_b));
  const size_t fp4_parts_floats =
      (n.fp4 || n.fp4_lin) ? gemm_tuning_nvfp4_split_floats(m->opt.kernels.tuning) : 0;
  const bool fp4_shares_cz = fp4_parts_floats > 0 && (gather_b == 0 || !n.moe_shared_fp4);
  const size_t choice_b =
      std::max(cz_b + ci_b, fp4_shares_cz ? checkpoint_align(fp4_parts_floats * sizeof(float)) : size_t(0));
  const size_t idx_scores_b = checkpoint_align(s->index_scores_bytes);
  const size_t idx_b = idx_scores_b + checkpoint_align(s->index_select_scratch_bytes);
  const size_t spill_kv_b = checkpoint_align(s->qsa_spill_kv_bytes);
  const size_t spill_sc_b = checkpoint_align(s->qsa_spill_scale_bytes);
  const size_t spill_b = 2 * spill_kv_b + 2 * spill_sc_b;
  const size_t part_b = checkpoint_align(s->own.part_floats * sizeof(float));

  unsigned char* const lse = reinterpret_cast<unsigned char*>(s->strata.lse);
  auto in_lse = [&](size_t bytes) { return lse && bytes > 0 && s->strata_lse_bytes >= bytes; };
  const bool choice_lse = in_lse(choice_b);
  const bool logits_lse = in_lse(logits_b + choice_b) || (!choice_lse && in_lse(logits_b));
  const bool idx_lse = in_lse(idx_b), spill_lse = in_lse(spill_b), gather_lse = in_lse(gather_b);

  if (lse && part_b > 0) s->own.part = s->alloc<float>(s->own.part_floats);
  s->transient_pool_bytes = std::max({(logits_lse ? 0 : logits_b) + (choice_lse ? 0 : choice_b), idx_lse ? 0 : idx_b,
                                      (spill_lse ? 0 : spill_b) + (lse ? 0 : part_b)});
  const size_t pool_b = std::max(s->transient_pool_bytes, gather_lse ? 0 : gather_b);
  unsigned char* const pool = pool_b ? s->alloc<unsigned char>(pool_b) : nullptr;
  auto place = [&](bool over_lse) { return over_lse ? lse : pool; };

  s->logits = reinterpret_cast<float*>(place(logits_lse));
  s->logits_bytes = s->logits ? logits_b : 0;
  unsigned char* const choice = place(choice_lse) + (choice_lse == logits_lse ? logits_b : 0);
  s->cz = reinterpret_cast<float*>(choice);
  s->ci = reinterpret_cast<int*>(choice + cz_b);
  if (fp4_parts_floats > 0) {
    s->own.scratch.fp4_parts_cap = fp4_parts_floats;
    s->own.scratch.fp4_parts = fp4_shares_cz ? s->cz : s->alloc<float>(fp4_parts_floats);
  }
  if (idx_scores_b > 0) s->index_scores = reinterpret_cast<float*>(place(idx_lse));
  if (idx_b > idx_scores_b) s->index_select_scratch = place(idx_lse) + idx_scores_b;
  if (spill_b > 0) {
    unsigned char* const base = place(spill_lse);
    s->qsa_spill.k = base;
    s->qsa_spill.v = base + spill_kv_b;
    if (spill_sc_b) {
      s->qsa_spill.ks = reinterpret_cast<float*>(base + 2 * spill_kv_b);
      s->qsa_spill.vs = reinterpret_cast<float*>(base + 2 * spill_kv_b + spill_sc_b);
    }
    for (int qi : s->qsa_layers) {
      KvBuf& kb = s->kv[size_t(qi)];
      kb.qsa.spill = s->qsa_spill;
      kb.qsa.spill.fmt = kb.fmt;
    }
  }
  if (!lse && part_b > 0) s->own.part = reinterpret_cast<float*>(pool + spill_b);
  if (gather_b > 0) s->own.gathered = place(gather_lse);
  s->pass_gathered_bytes = pass_ring_b > 0 ? gather_b : 0;
}

// The head's scratch: a round's 16 rows, or a block drafter's.
void alloc_head(const flyx_bmodel* m, flyx_seq* s, int rows) {
  const size_t slices = size_t(rows) * ((m->vocab + 4095) / 4096), parts = size_t(rows) * kTopkParts * 16;
  s->argv = s->alloc<float>(slices);
  s->argi = s->alloc<int>(slices);
  s->top_rows = rows;
  s->topv = s->alloc<float>(parts);
  s->topi = s->alloc<int>(parts);
}

// DFlash2's or DSpine's block and its selector.
void alloc_dflash(const flyx_bmodel* m, flyx_seq* s, const DFlashBlock& d) {
  const size_t B = size_t(std::max(d.block, FLYX_MAX_ROWS));  // a wide block's rows
  auto floats = [s](size_t count) { return s->alloc<float>(count); };
  s->ld_feats = m->need.feats;
  s->ld_ckv = m->need.ckv;
  s->dtok = s->alloc<int>(B);
  s->cand = s->alloc<int>(B * d.sel_topk);
  s->unary = floats(B * d.sel_topk);
  s->hid = floats(B * d.sel_rank);
  // The selector walk's table of scores (selector_walk's pairs), where the GPU's own table names it.
  if (!d.dspine && d.selector() && m->opt.kernels.selector_pairs && walk_pair_floats(d.sel_topk) > 0)
    s->walk_pairs = floats(walk_pair_floats(d.sel_topk));
  s->drafter.block.dflash.alloc(d, B, floats);
  if (m->kept_tap_rows > 0)
    s->kept_taps.taps = floats(size_t(m->kept_tap_rows) * size_t(d.n_taps) * size_t(d.target_hidden));
  if (d.dspine) s->drafter.block.dspine.alloc(d, floats, [s](size_t count) { return s->alloc<int>(count); });
}

void alloc_dspark(const flyx_bmodel* m, flyx_seq* s, const DSparkBlock& d) {
  s->ld_feats = m->need.feats;
  s->ld_ckv = m->need.ckv;
  if (!s->dtok) s->dtok = s->alloc<int>(size_t(d.block));
  s->drafter.block.dspark.alloc(d, size_t(d.block), 1, size_t(m->vocab),
                                [s](size_t count) { return s->alloc<float>(count); },
                                [s](size_t count) { return s->alloc<int>(count); });
}

void alloc_eagle4(const flyx_bmodel* m, flyx_seq* s, const Eagle4Block& e) {
  StepDrafterScratch& step = s->drafter.step;
  s->ld_feats = m->need.feats;
  step.ez = s->alloc<float>(size_t(kEagleBeamMax) * e.cand_rank);
  step.etree = s->alloc<EagleTree>(1);
  step.egnode = s->alloc<float>(size_t(kEagleSlots) * m->hidden);
  step.ehbuf = s->alloc<float>(size_t(kEagleBeamMax) * m->hidden);
  const size_t cands = size_t(kEagleBeamMax) * std::max(kEagleBeamMax, ops::kMtpCands);  // eagle4_tree_cands
  step.ecand = s->alloc<int>(cands);
  step.eval = s->alloc<float>(cands);
  step.eprob = s->alloc<float>(size_t(kEagleBeamMax));
}

// MTP's step loop, which every step drafter runs.
void alloc_steps(const flyx_bmodel* m, flyx_seq* s) {
  StepDrafterScratch& step = s->drafter.step;
  step.mg = s->alloc<float>(std::max(m->hidden, m->states.ring_width));
  step.mtok = s->alloc<int>(FLYX_MAX_ROWS + 1);
  step.mcand = s->alloc<int>(ops::kMtpCands);
  step.mval = s->alloc<float>(ops::kMtpCands);
}

// Drafts by position: the test oracle's and the given drafts of a round (gen.drafts), which a model with no drafter
// takes too.  Mapped host memory: only read when a round carries given drafts or the test oracle.
void alloc_given_drafts(flyx_seq* s) {
  s->oracle_cap = s->cap;
  int* const host = s->host_alloc<int>(s->cap);
  if (!s->dry && host)
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->oracle), host, 0));
  else
    s->oracle = host;
}

// Tree rounds and relaxed acceptance (runner.cpp).
void alloc_accept(const flyx_bmodel* m, flyx_seq* s) {
  s->tree = s->alloc<TreeRows>(1);
  s->tree_kv = s->alloc<KvRows>(std::max<size_t>(m->states.kv.size(), 1));
  s->accept_stats = s->alloc<float>(3 * size_t(m->wide_rows));  // a wide round's every row (its choice 16 at a time)
  if (m->wide_rows > FLYX_MAX_ROWS) s->child_z = s->alloc<float>(FLYX_MAX_WIDE_ROWS);
  s->draft_prob = s->alloc<float>(FLYX_MAX_ROWS);
  s->draft_margin = s->alloc<float>(FLYX_MAX_ROWS);
  s->stop_dev = s->alloc<flyx_stop_policy>(1);
  s->stop_state = s->alloc<DevStopState>(1);
  s->tree_cal_dev = s->alloc<flyx_tree_calibration>(1);
}

}  // namespace

// A sequence's buffers in the order they lie in its arena: the round's rows first, their scratch at its start
// (take_round_rows): their GEMMs' planes the same offsets into the arena whatever the context and the prefill passes,
// and the same places in a 2 MiB page where the arena is mapped in pieces (device_pieces: from a boundary of the
// granularity; device_malloc's has none).  What only some rounds read comes last (alloc_accept): the buffers before it
// keep the addresses they have without it.
void build_seq(flyx_bmodel* m, int32_t max_ctx, flyx_seq* s) {
  const audit::Scope audit_scope("session", "session arena");
  const int dflash_at = m->drafters.dflash_block(), dspark_at = m->drafters.block_of(DrafterKind::kDSpark);
  const DFlashBlock* d = dflash_at >= 0 ? &block<DFlashBlock>(m, dflash_at) : nullptr;
  const DSparkBlock* ds = dspark_at >= 0 ? &block<DSparkBlock>(m, dspark_at) : nullptr;
  s->m = m;
  s->profile = m->opt.profile;
  s->graphs = m->opt.graphs;
  set_row_limits(m, max_ctx, s);
  if (!s->dry) {
    open_streams(m, s);
    open_arenas(s);
  }
  alloc_launch_slots(m, s);
  alloc_round_rows(m, s);
  s->P = s->alloc<DevParams>(1);
  s->G = s->alloc<DevGen>(1);
  s->mask_words = (m->vocab + 31) / 32;
  s->mask = s->alloc<uint32_t>(size_t(s->mask_words));
  s->reply.count = s->alloc<int>(size_t(m->vocab));
  s->reply.seen = s->alloc<int>(size_t(std::min(s->cap, m->vocab)));
  s->reply.n_seen = s->alloc<int>(1);
  s->ring_dev = s->alloc<flyx_round_result>(kRing);
  if (m->hidden > 0) s->head_h = s->alloc<float>(size_t(m->hidden));
  alloc_state(m, s);
  alloc_hybrid(m, s);
  s->drafts = s->alloc<int>(size_t(m->wide_rows));
  s->P_shift = s->alloc<DevParams>(1);
  alloc_head(m, s, std::max({FLYX_MAX_ROWS, d ? d->block : 1, ds ? ds->block : 1}));
  alloc_bound_pass(m, s);
  share_transients(m, s);
  if (d) alloc_dflash(m, s, *d);
  if (ds) alloc_dspark(m, s, *ds);
  alloc_given_drafts(s);
  if (const int at = m->drafters.block_of(DrafterKind::kEagle4); at >= 0) alloc_eagle4(m, s, block<Eagle4Block>(m, at));
  if (m->drafters.has_paradigm(DrafterParadigm::kStep)) alloc_steps(m, s);
  alloc_accept(m, s);
  if (!s->dry) set_params(s, 0, 0, 0);  // the device arena is already zeroed on s->st
}

namespace {

// What its QSA caches found, fetched and copied to host memory over the session, for the model's count of their reuse.
// Collected with a copy the device can refuse, and the error is let go as every other here is: seq_free is called from
// destructors (Session's), where an exception ends the process.  WDDM refused that copy for memory as Qwen4-35B's
// first request freed the 1M-context session held at load for it, while another process had held most of the machine's
// free memory pinned, and the server exited (0xC0000409).
void collect_qsa_reuse(flyx_seq* s) {
  try {
    s->qsa_collect();
  } catch (const std::exception& e) {
    // A non-sticky error CK left as the runtime's last error (it clears out of memory itself); the session's last
    // reuse counts are not added.
    (void)cudaGetLastError();
    if (s->m->verbose)
      std::fprintf(stderr, "flyx-cuda: a session freed without its QSA caches' last reuse counts (%s)\n", e.what());
  }
}

// qsa_trace=N: a cache's last N tiles' selections, qsa-trace-kvK.bin in the working directory (int32: keep, group,
// tiles, the first tile's index; then a tile's position and its first row's keep groups, in the order they ran).
bool write_qsa_trace(const QsaCache& c, int kv, int tiles) {
  const int kept = std::min(tiles, c.trace_cap), first = tiles - kept;
  std::vector<int> rows(size_t(c.trace_cap) * (c.keep + 1));
  if (cudaMemcpy(rows.data(), c.trace, rows.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  const std::string name = "qsa-trace-kv" + std::to_string(kv) + ".bin";
  if (FILE* f = std::fopen(name.c_str(), "wb")) {
    const int head[4] = {c.keep, c.group, kept, first};
    std::fwrite(head, sizeof head, 1, f);
    for (int i = first; i < tiles; ++i)
      std::fwrite(rows.data() + size_t(i % c.trace_cap) * (c.keep + 1), sizeof(int), size_t(c.keep + 1), f);
    std::fclose(f);
  }
  return true;
}

// qsa_stats=1: a line a QSA layer's cache; and the traces.
void report_qsa(flyx_seq* s) {
  const BackendOptions& opt = s->m->opt;
  cudaStreamSynchronize(s->st);
  for (int idx : s->qsa_layers) {
    const QsaCache& c = s->kv[size_t(idx)].qsa;
    QsaCtl ctl{};
    if (cudaMemcpy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost) != cudaSuccess) break;
    const double group_mib = double(c.group) * c.row * 2 / 1048576.0;  // a group's K and V
    if (opt.qsa_stats)
      std::fprintf(stderr, "flyx-cuda: qsa cache kv %d: %d slots of %d, window %d (a round), tail %d; %d tiles: %llu "
                           "groups found, %llu missed (%llu of them into spill; %.1f MiB), %llu positions to host "
                           "memory (%.1f MiB); rounds: %llu tiles, %llu missed (%llu into spill), %.3f MiB a round\n",
                   idx, c.slots, c.group, c.host_store ? c.exact_window : c.ring_window(1), c.tail, ctl.now, ctl.hits,
                   ctl.missed, ctl.overflow,
                   double(ctl.missed) * group_mib, ctl.flushed, double(ctl.flushed) * c.row * 2 / 1048576.0,
                   ctl.round_tiles, ctl.round_missed, ctl.round_overflow,
                   ctl.round_tiles ? double(ctl.round_missed) * group_mib / double(ctl.round_tiles) : 0.0);
    if (c.trace && !write_qsa_trace(c, idx, ctl.now)) break;
  }
  if (opt.qsa_stats && s->qsa_staged_passes)
    std::fprintf(stderr, "flyx-cuda: qsa stage: %llu layer passes, %.1f MiB staged (%d slots, %.1f MiB cap)\n",
                 s->qsa_staged_passes, double(s->qsa_staged_bytes) / 1048576.0, s->m->qsa_stage_slots,
                 double(s->m->qsa_stage_cap_bytes) / 1048576.0);
}

// The graphs of batch rounds it ran in hold its buffers: they go first, once the batch's stream is done.  The wait
// for the batch's seq_sides is here too, under the batch's mutex (drain_seq_sides) and not under prefill_mu: a
// round takes graph_mu under the batch's mutex (target_class, make_batch_room), and seq_size's count of the round
// graphs takes prefill_mu under graph_mu.  Returns what the wait threw, for leave_model.
std::exception_ptr leave_batch(BatchRounds& B, flyx_seq* s) {
  std::lock_guard<std::mutex> lock(B.mu);
  if (B.last_lead == s) B.last_lead = nullptr;  // (its logits held the last batch round's rows)
  auto uses = [s](const auto& key) {
    return std::any_of(key.seqs, key.seqs + key.n, [s](const auto& q) { return q.seq == uintptr_t(s); });
  };
  bool synced = false;
  for (auto it = B.graphs.begin(); it != B.graphs.end();)
    it = uses(it->first) ? drop_batch_graph(B, it, &synced, true) : std::next(it);  // the others' shares back
  std::erase_if(B.hits, [&](const auto& hit) { return uses(hit.first); });
  try {
    B.drain_seq_sides();
  } catch (const std::exception&) {
    (void)cudaGetLastError();  // what CK left as the runtime's last error, as for the QSA caches (collect_qsa_reuse)
    return std::current_exception();
  }
  return nullptr;
}

// Out of the model's list of sequences, its paged objects retired once its work is done.  What the wait for the batch
// threw (leave_batch) is rethrown where the session's pages are retired, and let go where it has none to retire.
void leave_model(flyx_bmodel* m, flyx_seq* s, std::exception_ptr sides_failed) {
  std::lock_guard plock(m->prefill_mu);
  {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    std::erase(m->active_seqs, s);
  }
  if (!m->paged || (!s->session_id && s->demand_bufs.empty())) return;
  try {
    if (sides_failed) std::rethrow_exception(sides_failed);
    s->drain();
    if (m->paged->direct_seq() == s) m->paged->release_direct_kv_holds();
    if (s->session_id) m->paged->detach_session(s->session_id);
  } catch (const std::exception& e) {
    if (m->verbose) std::fprintf(stderr, "flyx-cuda: retiring session pages: %s\n", e.what());
  }
}

}  // namespace

void seq_free(flyx_seq* s) {
  if (flyx_bmodel* const m = s ? s->m : nullptr) {
    if (!s->dry && s->st && !s->qsa_layers.empty()) {
      collect_qsa_reuse(s);
      if (m->opt.qsa_stats || m->opt.qsa_trace > 0) report_qsa(s);
    }
    // -v: what its rounds ran from (a run's rounds without a graph: the sum of these lines).
    if (m->verbose && m->allows_graphs() && (s->graph_stats.from_graph || s->graph_stats.without_graph))
      std::fprintf(stderr, "flyx-cuda: a session's rounds: %llu from a graph, %llu without; %llu graphs made, %.2f MiB "
                           "held of its room's %.2f\n", (unsigned long long)s->graph_stats.from_graph,
                   (unsigned long long)s->graph_stats.without_graph, (unsigned long long)s->graph_stats.captured,
                   double(s->graph_held) / 1048576.0, graph_room(*s).total() / 1048576.0);
    const std::exception_ptr sides_failed = m->batch ? leave_batch(*m->batch, s) : nullptr;
    if (!s->capture_only) {
      leave_model(m, s, sides_failed);
      if (m->cpu_execution) detach_cpu_session(m, s);
      paged::leave_expert_cache(m, s->st);
    }
  }
  delete s;
}

void ensure_seq_hybrid_box(flyx_bmodel* m, flyx_seq* s) {
  if (!m || !s || s->dry || s->own.hybrid_box || !m->cpu_workers() || m->need.moe_topk <= 0) return;
  // build_seq charged the device records even if the first CPU work arrived on a later plan.
  if (!s->own.hybrid_visit || !s->own.hybrid_ids)
    throw std::logic_error("missing per-session CPU work buffers");
  auto* box = allocate_hybrid_box(m, s);
  m->cpu_workers()->add(box);
  s->own.hybrid_box = box;
}

void* ensure_capture_scratch(flyx_seq* s, size_t bytes) {
  if (!s || bytes == 0) return nullptr;
  if (s->capture_buf && s->capture_buf_bytes >= bytes) return s->capture_buf;
  if (s->capture_buf) {
    CK(cudaStreamSynchronize(s->st));
    cudaFree(s->capture_buf);
    s->capture_buf = nullptr;
    s->capture_buf_bytes = 0;
  }
  void* p = device_malloc(bytes);
  s->capture_buf = p;
  s->capture_buf_bytes = bytes;
  return p;
}

void free_capture_scratch(flyx_seq* s) {
  if (!s || !s->capture_buf) return;
  cudaStreamSynchronize(s->st);
  cudaFree(s->capture_buf);
  s->capture_buf = nullptr;
  s->capture_buf_bytes = 0;
}

void ensure_logprobs_scratch(flyx_seq* s) {
  if (!s || s->dry || s->lp_row_dev) return;
  const size_t row_bytes = size_t(FLYX_MAX_WIDE_ROWS) * sizeof(flyx_token_logprob);
  const size_t ring_bytes = size_t(kRing) * row_bytes;
  void* row_dev = device_malloc(row_bytes);
  void* ring_dev = nullptr;
  void* ring_host = nullptr;
  void* ring_host_dev = nullptr;
  try {
    ring_dev = device_malloc(ring_bytes);
    CK(host_alloc_mapped(&ring_host, ring_bytes));
    CK(host_device_pointer(&ring_host_dev, ring_host));
    std::memset(ring_host, 0, ring_bytes);
  } catch (...) {
    if (ring_host) cudaFreeHost(ring_host);
    if (ring_dev) cudaFree(ring_dev);
    cudaFree(row_dev);
    throw;
  }
  s->lp_row_dev = static_cast<flyx_token_logprob*>(row_dev);
  s->lp_ring_dev = static_cast<flyx_token_logprob*>(ring_dev);
  s->lp_ring_host = static_cast<flyx_token_logprob*>(ring_host);
  s->lp_ring_host_dev = static_cast<flyx_token_logprob*>(ring_host_dev);
}

void ensure_score_scratch(flyx_seq* s, size_t rows) {
  if (!s || s->dry || rows == 0) return;
  if (s->score_cap_rows >= rows && s->score_targets_dev && s->score_out_dev) return;
  if (s->score_targets_dev || s->score_out_dev) {
    CK(cudaStreamSynchronize(s->st));
    if (s->score_targets_dev) {
      cudaFree(s->score_targets_dev);
      s->score_targets_dev = nullptr;
    }
    if (s->score_out_dev) {
      cudaFree(s->score_out_dev);
      s->score_out_dev = nullptr;
    }
    s->score_cap_rows = 0;
  }
  void* t_dev = device_malloc(size_mul(rows, sizeof(int32_t)));
  void* o_dev = nullptr;
  try {
    o_dev = device_malloc(size_mul(rows, sizeof(flyx_token_logprob)));
  } catch (...) {
    cudaFree(t_dev);
    throw;
  }
  s->score_targets_dev = static_cast<int32_t*>(t_dev);
  s->score_out_dev = static_cast<flyx_token_logprob*>(o_dev);
  s->score_cap_rows = rows;
}

void free_score_scratch(flyx_seq* s) noexcept {
  if (!s || (!s->score_targets_dev && !s->score_out_dev)) return;
  cudaStreamSynchronize(s->st);
  if (s->score_targets_dev) {
    cudaFree(s->score_targets_dev);
    s->score_targets_dev = nullptr;
  }
  if (s->score_out_dev) {
    cudaFree(s->score_out_dev);
    s->score_out_dev = nullptr;
  }
  s->score_cap_rows = 0;
}

void alloc_batch(flyx_bmodel* m) {
  auto B = std::make_unique<BatchRounds>();
  auto alloc = [&](size_t bytes) {
    unsigned char* p = m->alloc<unsigned char>(bytes);
    CK(cudaMemset(p, 0, bytes));
    return static_cast<void*>(p);
  };
  const DFlashBlock* d = nullptr;
  for (const Block& blk : m->blocks)
    if (const auto* df = std::get_if<DFlashBlock>(&blk)) {
      d = df;
      break;
    }
  if (d && d->groups()) {  // DSpine's and a block without convolutions draft a sequence at a time
    auto af = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
    B->dflash.dtok = static_cast<int*>(alloc(size_t(FLYX_MAX_ROWS) * sizeof(int)));
    B->dflash.alloc(*d, size_t(FLYX_MAX_ROWS), af);
    B->dflash.cand = static_cast<int*>(alloc(size_t(FLYX_MAX_ROWS) * d->sel_topk * sizeof(int)));
    B->dflash.unary = af(size_t(FLYX_MAX_ROWS) * d->sel_topk);
    B->dflash.hid = af(size_t(FLYX_MAX_ROWS) * d->sel_rank);
  }
  B->stack = shared_stack(m);
  // A stack of relative-position attention: the tables its sequences' kernels find their rows' sequence in
  // (regions/batch_rel.cpp seq_tables), a table a ShortConv state, which holds the K/V cache of the one attention
  // block whose visit the state is (rel_model).
  if (B->stack == &kRelStack) {
    // The rounds' rows lie in their lead sequence's buffers and logits: FLYX_MAX_ROWS in all.
    B->seq_entries = m->states.sconv.size() * size_t(FLYX_MAX_ROWS);
    B->seq_dev = m->alloc<RelSeq>(B->seq_entries);
    B->seq_host = m->host_pinned<RelSeq>(B->seq_entries * BatchRounds::kSeqSlots);
    for (cudaEvent_t& e : B->seq_ev) CK(create_event_flags(&e, cudaEventDisableTiming));
    // DSpark beside that stack, whose rounds' drafting sequences draft as one group (regions/batch_rel.cpp
    // rel_draft): the block rows of a round's drafting sequences, and a row a sequence.
    for (const Block& blk : m->blocks)
      if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
        BatchDSpark& d = B->dspark;
        const size_t S = size_t(FLYX_MAX_ROWS / 2), Rk = size_t(ds->markov_rank);
        auto floats = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
        auto ints = [&](size_t count) { return static_cast<int*>(alloc(count * sizeof(int))); };
        d.alloc(*ds, size_t(FLYX_MAX_ROWS), S, size_t(kDraftCandCap), floats, ints);
        d.part =
            floats(attention_partial_floats(FLYX_MAX_ROWS, ds->nh, ds->hd, std::min(kRoundSplits, kAttnCoresSplits)));
        d.tok = ints(S);
        d.emb = floats(S * size_t(block<EmbedBlock>(m, ds->embed).hidden));
        d.w1 = floats(S * Rk);
        break;
      }
  }
  CK(create_stream_flags(&B->st, cudaStreamNonBlocking));
  create_side(&B->side, m->opt.side_ahead);
  CK(create_event_flags(&B->done, cudaEventDisableTiming));
  m->batch = std::move(B);
}

}  // namespace flyx::cuda
