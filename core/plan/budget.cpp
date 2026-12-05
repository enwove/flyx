// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/budget.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "core/interfaces/memory_policy.h"
#include "core/os/os.h"

namespace flyx::plan {

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged) {
  // Windows pages a process's GPU memory out rather than refuse it, and does so before the GPU is full, the earlier
  // the larger the allocation (backends/cuda/runtime/device_stats.cpp): a 27B session filling the budget on a 16 GB
  // card under WSL2 (15.8 of 16.3 GB in use) prefilled 12 times slower, one with 0.15 GB less ran as fast as ever;
  // allocations of 256 MiB to 1 GiB start paging around 420-690 MiB free.  Under WSL2 (gpu_paged) the backend sees
  // none of it: hold at least 768 MiB + a 64 MiB desktop cushion there, without stacking on top of base.  Natively the
  // CUDA backend refuses an allocation past Windows' floor for its size, and makes what it allocates once the weights
  // are in (a session's arena and K/V, the prefill and staging pools) of pieces of 8 MiB at most, which stay on the
  // GPU to 120-140 MiB free: base keeps 250 MiB past that, as the 832 MiB did past the large allocations' floor.
  const uint64_t base = std::max<uint64_t>(384ull << 20, total_vram / 40);
  constexpr uint64_t kPagedReserve = (768ull + 64ull) << 20;
  return gpu_paged ? std::max(base, kPagedReserve) : base;
}

uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes, uint64_t min_floor,
                                  uint64_t paid) {
  const uint64_t wanted = override_bytes >= 0 ? uint64_t(override_bytes) : device_reserve(total_vram, gpu_paged);
  return std::max(wanted - std::min(wanted, paid), min_floor);
}

// What holds the GPU besides the model (weights + workspace): where the system reports this process's share
// (Windows DXGI/NVML, mi.process >= model), subtract mi.process from used so flyx's own CUDA context and driver
// modules (~0.3-0.7 GB) are separated from other apps; elsewhere the runtime stays folded into `others`.
GpuHeld held_of(const flyx_memory_info& mi) {
  GpuHeld h;
  h.total = mi.total;
  const uint64_t model = mi.weights + mi.workspace;
  if (mi.process > 0 && mi.process >= model && mi.total >= mi.free + mi.process) {
    h.runtime_known = true;
    h.runtime = mi.process - model;
    h.others = mi.total - mi.free - mi.process;
  } else if (mi.total > mi.free + model) {
    h.others = mi.total - mi.free - model;
  }
  return h;
}

// The host memory K/V may take: as asked, or what the machine and its cgroup can pin (less host_keep() or
// tiers.ram_reserve, tiers.reserved, and measured proportional pinning overhead).  When tiers.pageable_host is true
// (CPU backend or --kv-ram 0 checkpoints), also cap by pageable availability so idle cuMemCreate(HOST) driver-pool
// headroom is never granted to allocations that cannot reuse it.
uint64_t host_budget(const KvTiers& tiers, const os::HostMemory& mem) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  const uint64_t pinned =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/true);
  if (!tiers.pageable_host) return pinned;
  const uint64_t pageable =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/false);
  return std::min(pinned, pageable);
}

uint64_t host_budget(const KvTiers& tiers) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  return host_budget(tiers, os::host_memory());
}

uint64_t host_pageable_budget(const KvTiers& tiers, const os::HostMemory& mem) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  const uint64_t pinned =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/true);
  const uint64_t pageable =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/false);
  return std::min(pinned, pageable);
}

uint64_t host_pageable_budget(const KvTiers& tiers) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  return host_pageable_budget(tiers, os::host_memory());
}

namespace {

// Host bytes of a sequence not allocated via cuMemCreate(HOST) (cudaHostAlloc checkpoints/copies, pageable K/V).
uint64_t unmapped_host(const flyx_seq_size& s) {
  return s.host > s.host_mapped ? s.host - s.host_mapped : 0;
}

// pinned: a session that pins more than the process may still pin (pinned_short, Windows' WDDM budget) does not fit
// either: seq_new could not make it, whatever host memory is free.
bool session_fits_host(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget, bool pinned = false) {
  return s.host <= total_budget && unmapped_host(s) <= pageable_budget && (!pinned || !s.pinned_short);
}

uint64_t host_shortfall(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget, bool pinned = false) {
  const uint64_t total_short = s.host > total_budget ? s.host - total_budget : 0;
  const uint64_t pg_short = unmapped_host(s) > pageable_budget ? unmapped_host(s) - pageable_budget : 0;
  return std::max({total_short, pg_short, pinned ? s.pinned_short : 0});
}

// The host bytes fit, but the session pins more than the process may still pin.
bool pinned_only_short(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget) {
  return s.pinned_short && session_fits_host(s, total_budget, pageable_budget);
}

std::string pinned_short_note(const flyx_seq_size& s) {
  return "its session would pin " + gb(s.pinned_short) +
         " more host memory than the process may still pin (the pinned host memory budget: on Windows about half the "
         "RAM, less what the offloaded weights pin)";
}

// The layout of a session's K/V at `ctx` with as many positions on the GPU as `available` bytes hold (in steps of
// 1024), at most tiers.gpu; false when not even its fixed state fits (*why: the backend's error, if it gave one).  When
// none fits with the low-bit copy of every layer on the GPU, the copies of the fewest layers that make it fit go to
// host memory too, or as many as tiers.copy_gpu leaves.
bool tiered(const flyx_backend_api* api, flyx_bmodel* bm, int ctx, const KvTiers& tiers, uint64_t available,
            flyx_seq_layout* layout, flyx_seq_size* size, std::string* why, int min_device_positions = 0) {
  auto size_of = [&](int dev, int copy_host, flyx_seq_size* s) {
    const flyx_seq_layout l{ctx, dev, tiers.method, tiers.method_arg, copy_host, tiers.strata_from};
    *s = {};
    const int r = api->seq_size(bm, &l, s);
    if (r != 0) *why = api->last_error();
    return r == 0;
  };
  auto fits = [&](int dev, int copy_host, flyx_seq_size* s) {
    return size_of(dev, copy_host, s) && s->device <= available;
  };
  // The most positions on the GPU, in steps of 1024 (plus non-1024-aligned endpoints so a VMM boundary or
  // explicit --kv-gpu cap is never truncated below min_device_positions), with copy_host copies in host memory.
  int sized_positions = 0;
  auto most = [&](int copy_host, flyx_seq_size* out) {
    const int cap = std::min(ctx, tiers.gpu >= 0 ? tiers.gpu : ctx);
    if (min_device_positions > cap) return false;
    int lo = (min_device_positions + 1023) / 1024, hi = cap / 1024, best_pos = -1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      flyx_seq_size s{};
      if (fits(mid * 1024, copy_host, &s)) {
        best_pos = mid * 1024;
        *out = s;
        sized_positions = best_pos;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (cap > best_pos && (cap % 1024) != 0) {
      flyx_seq_size s{};
      if (fits(cap, copy_host, &s)) {
        best_pos = cap;
        *out = s;
        sized_positions = cap;
      }
    }
    if (best_pos < 0 && min_device_positions < cap && (min_device_positions % 1024) != 0) {
      flyx_seq_size s{};
      if (fits(min_device_positions, copy_host, &s)) {
        best_pos = min_device_positions;
        *out = s;
        sized_positions = min_device_positions;
      }
    }
    return best_pos >= 0;
  };
  const bool copy = tiers.method != FLYX_KV_READ_ALL;
  flyx_seq_size all{};  // every copy in host memory: how many there are
  int copy_host = 0;
  if (copy && tiers.copy_gpu >= 0 && size_of(0, INT32_MAX, &all)) copy_host = std::max(0, all.copies - tiers.copy_gpu);
  // Every position asked for on the GPU and no copy in host memory: try the whole-on-GPU layout (INT32_MAX, as
  // account() places one that fits) before binary-searching tiered placements.  A tiered placement (dev < ctx) adds
  // host-K/V staging buffers on the GPU, so seq_size(dev) can peak above seq_size(INT32_MAX) at intermediate dev
  // (e.g. 3072 > 4096) and cause the monotone binary search to stop at a smaller dev even when all ctx positions fit
  // whole on the GPU.
  const int cap = std::min(ctx, tiers.gpu >= 0 ? tiers.gpu : ctx);
  if (min_device_positions <= cap && cap >= ctx && copy_host == 0) {
    flyx_seq_size whole{};
    if (fits(INT32_MAX, 0, &whole) && (!copy || tiers.copy_gpu < 0 || whole.copies <= tiers.copy_gpu)) {
      *layout = {ctx, INT32_MAX, tiers.method, tiers.method_arg, 0, tiers.strata_from};
      *size = whole;
      return true;
    }
  }
  flyx_seq_size best_size{};
  bool placed = most(copy_host, &best_size);
  if (!placed && copy && tiers.copy_gpu < 0 && fits(min_device_positions, INT32_MAX, &all) && all.copies > 0) {
    int lo = 1, hi = all.copies;  // the fewest host copies that leave room for the required device positions
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      flyx_seq_size s{};
      if (fits(min_device_positions, mid, &s)) hi = mid;
      else lo = mid + 1;
    }
    copy_host = lo;
    placed = most(copy_host, &best_size);
  }
  if (!placed) return false;
  // Every position asked for on the GPU and no copy in host memory: the session placed whole (INT32_MAX, as account()
  // places one that fits) wherever that fits too.  A device part ending at the context is a layout in tiers to a
  // backend whose sessions hold more positions than max_ctx (a round's rows past it): the CUDA backend then pools the
  // copies over the prefill workspace, moving them to host memory and back around every prefill (an RTX 4090's
  // prefill 4-9% slower at --ctx 262144 than with the same switch placed whole).
  if (sized_positions >= ctx && std::min(copy_host, best_size.copies) == 0) {
    flyx_seq_size whole{};
    if (fits(INT32_MAX, 0, &whole)) {
      *layout = {ctx, INT32_MAX, tiers.method, tiers.method_arg, 0, tiers.strata_from};
      *size = whole;
      return true;
    }
  }
  *layout = {ctx,          best_size.device_positions, tiers.method, tiers.method_arg, std::min(copy_host, best_size.copies),
             tiers.strata_from};
  // A backend can round different caches at different granularities. Asking every cache for the common
  // boundary can change the host bytes and AUTO's switch from the probe that produced that boundary.
  if (layout->device_positions != sized_positions || layout->copy_host != copy_host)
    return fits(layout->device_positions, layout->copy_host, size);
  *size = best_size;
  return true;
}

// FLYX_KV_AUTO when its copy does not fit beside what stays on the GPU: every position read exactly.
KvTiers exact_of(KvTiers t) {
  t.method = FLYX_KV_READ_ALL;
  t.method_arg = 0;
  return t;
}

// A session's device bytes at `ctx` with every K/V position on the GPU, read by the tiers' method.
bool device_bytes(const flyx_backend_api* api, flyx_bmodel* bm, int ctx, const KvTiers& tiers, uint64_t* out,
                  std::string* err = nullptr, bool* oom = nullptr, flyx_seq_size* size = nullptr) {
  if (oom) *oom = false;
  const flyx_seq_layout l{ctx, INT32_MAX, tiers.method, tiers.method_arg, 0, tiers.strata_from};
  flyx_seq_size s{};
  if (const int rc = api->seq_size(bm, &l, &s); rc != 0) {
    if (oom) *oom = rc == FLYX_ERR_OOM;
    if (err) {
      const char* msg = api->last_error ? api->last_error() : nullptr;
      *err = (msg && *msg) ? msg : "could not size a session";
    }
    return false;
  }
  *out = s.device;
  if (size) *size = s;
  return true;
}

// "3.88" for 3.88e9 bytes (matching gb()'s decimal GB without the unit, for "3.88 / 17.09 GB").
std::string gb_num(uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", bytes / 1e9);
  return buf;
}

// One short sentence of actionable options when VRAM is short.
std::string vram_fix(const GpuHeld& held, uint64_t missing, bool has_drafter, bool mostly_bf16) {
  std::string alt;
  if (has_drafter) alt += ", disable speculative decoding";
  alt += mostly_bf16 ? ", or use NVFP4 weights" : ", or use a smaller quantization";
  if (closable(held)) {
    if (missing) return "Close other apps to free at least " + gb(missing) + " VRAM" + alt + ".";
    return "Close other apps" + alt + ".";
  }
  if (has_drafter)
    return std::string("Disable speculative decoding or use ") +
           (mostly_bf16 ? "NVFP4 weights." : "a smaller quantization.");
  return mostly_bf16 ? "Use NVFP4 weights." : "Use a smaller quantization.";
}

// Short, itemized VRAM refusal message: other-app usage (or GPU size), minimum needed breakdown, and fix.
std::string vram_short_error(const GpuHeld& held, uint64_t weights, uint64_t session, uint64_t overhead,
                             uint64_t missing, bool has_drafter, bool mostly_bf16) {
  const uint64_t need = weights + session + overhead;
  std::string msg;
  if (closable(held) && held.total > 0)
    msg = "Not enough VRAM: " + gb_num(held.others) + " / " + gb(held.total) + " used by other apps. ";
  else if (held.total > 0)
    msg = "Not enough VRAM: " + gb(held.total) + " GPU, " + gb(missing) + " short. ";
  else
    msg = "Not enough VRAM: " + gb(missing) + " short. ";
  if (session > 0)
    msg += "Loading needs at least " + gb(need) + " (" + gb(weights) + " weights + " + gb(session) + " session + " +
           gb(overhead) + " runtime/reserve). ";
  else
    msg += "Loading needs at least " + gb(need) + " (" + gb(weights) + " weights + " + gb(overhead) +
           " runtime/reserve). ";
  return msg + vram_fix(held, missing, has_drafter, mostly_bf16);
}

bool init_device_budget(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, bool has_drafter,
                        bool mostly_bf16, ResourceLedger* ledger, Budget* out, flyx_memory_info* mi,
                        uint64_t* reserve_out, std::string* err) {
  *mi = {};
  *reserve_out = 0;
  const bool reported = api->memory(bm, mi) == 0 && mi->total > 0;
  out->held = held_of(*mi);
  const uint64_t ws_reserve = std::max(mi->workspace, tiers.min_workspace);
  uint64_t reserve = 0;
  auto fail_vram = [&] {
    out->oom = true;
    const uint64_t ws_extra = ws_reserve > mi->workspace ? ws_reserve - mi->workspace : 0;
    const uint64_t overhead = ws_reserve + out->held.runtime + reserve;
    const uint64_t missing = reserve + ws_extra > mi->free ? reserve + ws_extra - mi->free : 0;
    *err = vram_short_error(out->held, mi->weights, 0, overhead, missing, has_drafter, mostly_bf16);
    return false;
  };
  if (reported) {
    const uint64_t floor = std::max(tiers.min_vram_reserve, mi->reserve_floor);
    reserve = effective_device_reserve(mi->total, tiers.gpu_paged, tiers.vram_reserve, floor, tiers.vram_reserve_paid);
    *reserve_out = reserve;
    out->device_reserve = reserve;
    if (mi->weights > UINT64_MAX - mi->workspace || mi->free > UINT64_MAX - mi->weights - mi->workspace) {
      *err = "backend memory report exceeds the addressable byte budget";
      return false;
    }
    const uint64_t have = mi->free + mi->weights + mi->workspace;
    // Zero is the ledger's sentinel for a backend that does not report a budget.
    if (have <= reserve) return fail_vram();
    ledger->set_budget(have - reserve);
  }
  std::string why;
  out->weights = ledger->reserve("weights", "model", mi->weights, &why);
  if (!out->weights) return fail_vram();
  out->workspace = ledger->reserve("workspace", "kernels", ws_reserve, &why);
  if (!out->workspace) return fail_vram();
  out->sessions_room = ledger->budget() ? ledger->available() : 0;
  return true;
}

// Places a session's K/V caches across GPU and host memory.
struct TierPlacer {
  const flyx_backend_api* api;
  flyx_bmodel* bm;
  const KvTiers& tiers;
  uint64_t room;
  Budget* out;

  // *by, where given: which memory did not hold it, when it is not placed.
  bool place(int ctx, flyx_seq_layout* l, flyx_seq_size* s, std::string* note, bool exact_ok = true,
             CtxLimit* by = nullptr) const {
    std::string e;
    if (by) *by = CtxLimit::kNone;
    bool placed = tiered(api, bm, ctx, tiers, room, l, s, &e);
    out->auto_exact = false;
    const auto fits_host = [&](const flyx_seq_size& sz) {
      return session_fits_host(sz, out->host_budget, out->host_pageable_budget, out->pinned_counted);
    };
    const auto pinned_short = [&](const flyx_seq_size& sz) {
      return out->pinned_counted && pinned_only_short(sz, out->host_budget, out->host_pageable_budget);
    };
    if (tiers.allow_auto_exact && exact_ok && (!placed || !fits_host(*s)) && tiers.method == FLYX_KV_AUTO) {
      const bool pg_limited = placed && s->host <= out->host_budget;
      out->copy_note = !placed            ? "it does not fit on the GPU"
                       : pinned_short(*s) ? pinned_short_note(*s)
                                          : "it would take " + gb(pg_limited ? unmapped_host(*s) : s->host) +
                                                " of host memory, " +
                                                gb(pg_limited ? out->host_pageable_budget : out->host_budget) +
                                                " can be spared";
      flyx_seq_layout le{};
      flyx_seq_size se{};
      if (tiered(api, bm, ctx, exact_of(tiers), room, &le, &se, &e) && (!placed || fits_host(se)))
        *l = le, *s = se, placed = true, out->auto_exact = true;
    }
    if (!placed) {
      out->pinned_limited = false;
      *note = !e.empty() ? "the backend cannot place it there: " + e
                         : std::string("what stays on the GPU does not fit there (the fixed state, the "
                                       "positions' scales and the staging, which grow with the context)");
      if (by) *by = CtxLimit::kGpu;
      return false;
    }
    if (!fits_host(*s)) {
      const bool pg_limited = s->host <= out->host_budget;
      out->pinned_limited = pinned_short(*s);
      *note = out->pinned_limited ? pinned_short_note(*s)
                                  : "it would take " + gb(pg_limited ? unmapped_host(*s) : s->host) +
                                        " of host memory, " +
                                        gb(pg_limited ? out->host_pageable_budget : out->host_budget) +
                                        " can be spared (--kv-ram GB gives more)";
      if (by) *by = CtxLimit::kHost;
      return false;
    }
    return true;
  }

  // What the next context past `ctx` (1024 more, `max_ctx` at most) does not fit in, placed as `ctx` was; *out's
  // notes stay those of `ctx`.
  CtxLimit limit_past(int ctx, int max_ctx, bool exact_ok) const {
    const bool auto_exact = out->auto_exact;
    const std::string copy_note = out->copy_note;
    flyx_seq_layout l{};
    flyx_seq_size s{};
    std::string note;
    CtxLimit by = CtxLimit::kNone;
    place(std::min(ctx + 1024, max_ctx), &l, &s, &note, exact_ok, &by);
    out->auto_exact = auto_exact;
    out->copy_note = copy_note;
    return by;
  }

  // Extra bytes on one side that would place wanted_ctx under --ctx max, or zero if no candidate does.  On the GPU's
  // side, where host memory cannot hold wanted_ctx's part past the GPU (every exact position there, the copies as the
  // tiers keep them), the GPU's shortfall for the longest context it can hold instead, a multiple of 1,024 tokens
  // longer than `above` (*host_cap; with a smaller split's room more positions stay on the GPU, so the load can place
  // more than it): a split the GPU cut short to 1,024 tokens otherwise stayed there whenever host memory could not
  // hold the model's whole context.
  uint64_t need_more_for(int wanted_ctx, CtxLimit by, bool exact_ok, int above = 0, int* host_cap = nullptr) const {
    if (host_cap) *host_cap = 0;
    if (by == CtxLimit::kNone || wanted_ctx <= 0) return 0;
    if (by == CtxLimit::kGpu && room == UINT64_MAX) return 0;
    const auto fits_host = [&](const flyx_seq_size& sz) {
      return session_fits_host(sz, out->host_budget, out->host_pageable_budget, out->pinned_counted);
    };
    // The GPU's side's candidate layout of `ctx`: every exact position in host memory, the copies as the tiers keep
    // them; false where the backend sizes none.
    auto gpu_side = [&](const KvTiers& t, int ctx, flyx_seq_layout* l, flyx_seq_size* s) {
      int copy_host = t.method == FLYX_KV_READ_ALL ? 0 : INT32_MAX;
      if (copy_host && t.copy_gpu >= 0) {
        flyx_seq_size all{};
        const flyx_seq_layout la{ctx, 0, t.method, t.method_arg, INT32_MAX, t.strata_from};
        if (api->seq_size(bm, &la, &all) != 0) return false;
        copy_host = std::max(0, all.copies - t.copy_gpu);
      }
      *l = {ctx, 0, t.method, t.method_arg, copy_host, t.strata_from};
      return api->seq_size(bm, l, s) == 0;
    };
    // The context the GPU's side aims at: wanted_ctx where host memory holds its candidate, else the longest it holds.
    auto aim = [&](const KvTiers& t) {
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (by != CtxLimit::kGpu || !gpu_side(t, wanted_ctx, &l, &s) || fits_host(s)) return wanted_ctx;
      int lo = 0, hi = (wanted_ctx - 1) / 1024;  // in units of 1,024 tokens: lo holds (0: none yet), hi + 1 does not
      while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (gpu_side(t, mid * 1024, &l, &s) && fits_host(s)) lo = mid;
        else hi = mid - 1;
      }
      return lo * 1024 > above ? lo * 1024 : 0;
    };
    auto shortfall = [&](const KvTiers& t, int ctx) -> uint64_t {
      if (ctx <= 0) return 0;
      uint64_t device = room;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      std::string why;
      if (by == CtxLimit::kGpu) {
        if (!gpu_side(t, ctx, &l, &s) || !fits_host(s) || s.device <= room) return 0;
        device = s.device;
      }
      if (!tiered(api, bm, ctx, t, device, &l, &s, &why)) return 0;
      if (by == CtxLimit::kGpu) return fits_host(s) ? device - room : 0;
      return host_shortfall(s, out->host_budget, out->host_pageable_budget, out->pinned_counted);
    };
    auto quote = [&](uint64_t bytes, int ctx) {
      if (host_cap && bytes && ctx < wanted_ctx) *host_cap = ctx;
      return bytes;
    };
    const int at = aim(tiers);
    const uint64_t need = shortfall(tiers, at);
    if (!exact_ok || tiers.method != FLYX_KV_AUTO) return quote(need, at);
    const KvTiers exact_tiers = exact_of(tiers);
    const int exact_at = aim(exact_tiers);
    const uint64_t exact = shortfall(exact_tiers, exact_at);
    if (!exact || (need && need <= exact)) return quote(need, at);

    // More memory can enable a shorter Strata context, which --ctx max prefers to exact at the one aimed at.
    Budget probe;
    probe.pinned_counted = out->pinned_counted;
    probe.host_budget = out->host_budget + (by == CtxLimit::kHost ? exact : 0);
    probe.host_pageable_budget =
        out->host_pageable_budget == UINT64_MAX
            ? UINT64_MAX
            : out->host_pageable_budget + (by == CtxLimit::kHost ? exact : 0);
    const TierPlacer replay{api, bm, tiers, room + (by == CtxLimit::kGpu ? exact : 0), &probe};
    flyx_seq_layout l{};
    flyx_seq_size s{};
    std::string why;
    if (!replay.place(exact_at, &l, &s, &why, false) && replay.longest_placed(exact_at, &l, &s, false))
      return quote(need, at);
    return quote(exact, exact_at);
  }

  // The longest context below max_ctx, a multiple of 1024, that the GPU and host memory hold together (0: none): a
  // binary search, then the next 16 steps one by one (placing is not monotone everywhere: past auto's switch a copy
  // appears).  Placed again at the end, so *out's notes are that context's.
  int longest_placed(int max_ctx, flyx_seq_layout* l, flyx_seq_size* s, bool exact_ok = true) const {
    int lo = 1, hi = (max_ctx - 1) / 1024, best = 0;
    std::string note;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      if (place(mid * 1024, l, s, &note, exact_ok)) best = mid, lo = mid + 1;
      else hi = mid - 1;
    }
    for (int k = best + 1; k <= std::min(best + 16, (max_ctx - 1) / 1024); ++k)
      if (place(k * 1024, l, s, &note, exact_ok)) best = k;
    return best > 0 && place(best * 1024, l, s, &note, exact_ok) ? best * 1024 : 0;
  }
};

// The longest GPU-only context in [min_ctx, max_ctx) that fits in `available` bytes, in steps of 1024, its host bytes
// (checkpoints, a hosted store: a GPU-only layout's too) in host memory (`host_holds`).
template <class HostHolds>
bool fit_gpu_only(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, uint64_t available, int max_ctx,
                  int min_ctx, int* fitted_ctx, Budget* out, HostHolds host_holds) {
  int lo = (min_ctx + 1023) / 1024, hi = (max_ctx - 1) / 1024, best = 0;
  uint64_t best_bytes = 0;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    uint64_t b = 0;
    flyx_seq_size s{};
    if (device_bytes(api, bm, mid * 1024, tiers, &b, nullptr, nullptr, &s) && b <= available && host_holds(s)) {
      best = mid, best_bytes = b;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (best <= 0) return false;
  *fitted_ctx = best * 1024;
  out->layout.max_ctx = *fitted_ctx;  // the sessions' context too
  out->session_bytes = best_bytes;
  return true;
}

// The device bytes of the shortest session there is (kLeastCtx tokens): `in_host`, with its K/V and their copies in
// host memory, which is the least a session keeps on the GPU; else wholly on the GPU.  0: the backend sizes none.
uint64_t least_session(const TierPlacer& placer, bool in_host) {
  uint64_t bytes = 0;
  if (!in_host) return device_bytes(placer.api, placer.bm, kLeastCtx, placer.tiers, &bytes) ? bytes : 0;
  // FLYX_KV_AUTO falls back to exact when Strata copies do not fit, so the true floor is exact.
  const bool exact = placer.tiers.allow_auto_exact && placer.tiers.method == FLYX_KV_AUTO;
  const KvTiers t = exact ? exact_of(placer.tiers) : placer.tiers;
  const flyx_seq_layout l{kLeastCtx, 0, t.method, t.method_arg, INT32_MAX, t.strata_from};
  flyx_seq_size s{};
  return placer.api->seq_size(placer.bm, &l, &s) == 0 ? s.device : 0;
}

std::string format_oom_error(const TierPlacer& placer, const flyx_memory_info& mi, uint64_t reserve, int max_ctx,
                             bool has_drafter, bool mostly_bf16, bool tiers_on) {
  const GpuHeld& held = placer.out->held;
  const uint64_t left = placer.room;
  int fit_ctx = 0;
  if (tiers_on) {  // the longest the GPU and host memory hold together
    flyx_seq_layout l{};
    flyx_seq_size placed{};
    fit_ctx = placer.longest_placed(max_ctx, &l, &placed);
  }
  if (!fit_ctx) {
    int lo = 1, hi = (max_ctx - 1) / kLeastCtx;
    while (lo <= hi) {
      const int mid = lo + (hi - lo) / 2;
      uint64_t b = 0;
      if (device_bytes(placer.api, placer.bm, mid * kLeastCtx, placer.tiers, &b) && b <= left) {
        fit_ctx = mid * kLeastCtx;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
  }
  // No context fits: the context asked for is not what is in the way.  What the shortest session keeps on the GPU
  // is, and how much of it is missing says how far off the load is.
  const uint64_t least = !fit_ctx ? least_session(placer, tiers_on) : 0;
  const uint64_t missing = least > left ? least - left : 0;
  if (missing) {
    const uint64_t overhead = mi.workspace + held.runtime + reserve;
    return vram_short_error(held, mi.weights, least, overhead, missing, has_drafter, mostly_bf16);
  }
  std::string msg = "Not enough VRAM for " + std::to_string(max_ctx) + "-token context (needs " +
                    gb(placer.out->session_bytes) + ", " + gb(left) + " free after weights). ";
  if (fit_ctx > 0) msg += "Max supported context: " + std::to_string(fit_ctx) + " tokens. ";
  return msg + vram_fix(held, 0, has_drafter, mostly_bf16);
}

// pinned: the session pins need_host more than the process may still pin (avail_host unused).
std::string format_host_oom_error(const TierPlacer& placer, int max_ctx, uint64_t need_host, uint64_t avail_host,
                                  bool exact_ok, bool pinned = false) {
  flyx_seq_layout l{};
  flyx_seq_size placed{};
  const int fit_ctx = placer.longest_placed(max_ctx, &l, &placed, exact_ok);
  std::string msg = pinned ? "Not enough pinned host memory for " + std::to_string(max_ctx) +
                                 "-token context: its session would pin " + gb(need_host) +
                                 " more than the process may still pin (the pinned host memory budget: on Windows "
                                 "about half the RAM, less what the offloaded weights pin)."
                           : "Not enough host memory for " + std::to_string(max_ctx) + "-token context (needs " +
                                 gb(need_host) + ", " + gb(avail_host) +
                                 " available for K/V; --kv-ram GB gives more).";
  if (fit_ctx > 0) msg += " Max supported context: " + std::to_string(fit_ctx) + " tokens.";
  return msg;
}

}  // namespace

bool refit_workspace(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, uint64_t sessions,
                     uint64_t host_room, ResourceLedger* ledger, Budget* out, uint64_t host_pageable_room) {
  flyx_seq_size size{};
  if (!sessions || api->seq_size(bm, &out->layout, &size) != 0 || size.host_mapped > size.host) return false;
  const uint64_t pg_per_session = host_pageable_room == UINT64_MAX ? UINT64_MAX : host_pageable_room / sessions;
  if (!session_fits_host(size, host_room / sessions, pg_per_session, out->pinned_counted) ||
      !device_bytes(api, bm, out->layout.max_ctx, tiers, &out->whole_bytes))
    return false;
  flyx_memory_info mi{};
  uint64_t reserve = 0;
  std::string err;
  out->weights.release();
  out->workspace.release();
  if (!init_device_budget(api, bm, tiers, false, false, ledger, out, &mi, &reserve, &err) || !mi.total ||
      size.device > out->sessions_room / sessions) return false;
  out->session_bytes = size.device;
  out->session_host_bytes = size.host;
  out->session_host_mapped = size.host_mapped;
  return true;
}

SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room, uint64_t host_pageable_room) {
  if (capacity <= 0 || capacity >= full.layout.max_ctx) return full;
  SessionPlan short_plan{full.layout, {}, full.sizing_epoch};
  short_plan.layout.max_ctx = capacity;
  auto& size = short_plan.size;
  if (api->seq_size(bm, &short_plan.layout, &size) != 0) return full;
  if (full.layout.method == FLYX_KV_AUTO &&
      (std::min(size.strata_from, capacity) != std::min(full.size.strata_from, capacity) ||
       (capacity > full.size.strata_from && size.copies != full.size.copies))) return full;
  if (full.layout.method == FLYX_KV_STRATA && size.copies != full.size.copies) return full;
  // Shorter layouts can cost more, e.g. when the backend keeps extra checkpoint ring slots.
  if (size.device > std::min(device_room, full.size.device) || size.host > std::min(host_room, full.size.host) ||
      size.host_mapped > size.host ||
      unmapped_host(size) > std::min(host_pageable_room, unmapped_host(full.size)))
    return full;
  return short_plan;
}

std::string held_note(const GpuHeld& h) {
  if (!h.total || !h.others) return "";
  if (!h.runtime_known)
    return "other programs, the driver and flyx's own runtime hold " + gb(h.others) + " of its " + gb(h.total);
  return "other programs and the driver hold " + gb(h.others) + " of its " + gb(h.total) +
         (h.runtime ? ", flyx's own runtime " + gb(h.runtime) : "");
}

bool closable(const GpuHeld& h) {
  return h.others >= (h.runtime_known ? interfaces::kClosableOthersKnownBytes : interfaces::kClosableOthersUnknownBytes);
}

std::string oom_fix_advice(bool has_others, bool has_drafter) {
  if (has_others) {
    return std::string("Close other apps") + (has_drafter ? ", disable speculative decoding" : "") +
           ", or use a smaller quantization.";
  }
  return has_drafter ? "Disable speculative decoding or use a smaller quantization." : "Use a smaller quantization.";
}

std::string ctx_limit_note(const Budget& b) {
  if (b.ctx_limit == CtxLimit::kHost && b.pinned_limited)
    return "the host memory the process may pin limits the context to " + std::to_string(b.layout.max_ctx) +
           " tokens: a longer one's session pins more than the pinned host memory budget leaves beside the offloaded "
           "weights (on Windows about half the RAM)" +
           (b.ctx_need_more ? " (" + gb(b.ctx_need_more) + " more of it needed for max context)" : "");
  if (b.ctx_limit == CtxLimit::kHost)
    return "host memory limits the context to " + std::to_string(b.layout.max_ctx) +
           " tokens: a longer one does not fit the " + gb(b.host_budget) +
           " of it that can be spared for K/V (--kv-ram GB gives more)" +
           (b.ctx_need_more ? " (" + gb(b.ctx_need_more) + " more RAM needed for max context)" : "");
  if (b.ctx_limit != CtxLimit::kGpu) return "";
  const std::string others = held_note(b.held);
  const std::string more =
      !b.ctx_need_more  ? ""
      : b.ctx_host_cap ? "; " + gb(b.ctx_need_more) + " more VRAM needed for " + std::to_string(b.ctx_host_cap) +
                             " tokens, the longest host memory holds"
                        : "; " + gb(b.ctx_need_more) + " more VRAM needed for max context";
  return "a longer context does not fit the GPU: the sessions have " + gb(b.sessions_room) +
         " of it after the weights" + (others.empty() ? "" : "; " + others) + more +
         (closable(b.held) ? " (closing other programs gives a longer context)" : "");
}

bool account(const flyx_backend_api* api, flyx_bmodel* bm, bool has_drafter, bool mostly_bf16, int* fitted_ctx,
             int min_ctx, const KvTiers& tiers, ResourceLedger* ledger, Budget* out, std::string* err, bool longest) {
  const int max_ctx = *fitted_ctx;
  *out = Budget{};  // a call before held leases: reserved again beside them, the weights would count twice
  out->pinned_counted = true;  // the load's sessions: none holds pins yet, so one that pins past the budget never is
  out->layout = {max_ctx, INT32_MAX, tiers.method, tiers.method_arg, 0, tiers.strata_from};
  const os::HostMemory hmem = tiers.ram < 0 ? os::host_memory() : os::HostMemory{};
  out->host_budget = host_budget(tiers, hmem);
  out->host_pageable_budget = host_pageable_budget(tiers, hmem);
  flyx_memory_info mi{};
  uint64_t reserve = 0;
  if (!init_device_budget(api, bm, tiers, has_drafter, mostly_bf16, ledger, out, &mi, &reserve, err)) return false;
  uint64_t sb = 0;
  flyx_seq_size whole{};
  if (!device_bytes(api, bm, max_ctx, tiers, &sb, err, &out->oom, &whole)) {
    // Not even a session's fixed state fits beside the weights (a round's graphs are sized on one): what makes room.
    if (out->oom)
      *err = "Not enough VRAM for a session beside the weights (" + *err + "). " +
             vram_fix(out->held, 0, has_drafter, mostly_bf16);
    return false;
  }
  out->session_bytes = out->whole_bytes = sb;
  // What a session keeps in host memory wherever its K/V lies (checkpoints, a hosted QSA store), bounded as the load's
  // final bill bounds it: by the K/V's host budget, or under --kv-ram 0 (K/V on the GPU, not these) by what the machine
  // leaves.  A GPU-only layout past it fails the whole load after the fit, where a shorter context would hold.
  uint64_t compulsory_host = out->host_budget, compulsory_pageable = out->host_pageable_budget;
  if (tiers.ram == 0) {
    KvTiers machine = tiers;
    machine.ram = -1;
    machine.pageable_host = true;
    compulsory_host = compulsory_pageable = host_budget(machine, os::host_memory());
  }
  const auto host_holds = [&](const flyx_seq_size& s) {
    return session_fits_host(s, compulsory_host, compulsory_pageable, true);
  };

  const TierPlacer placer{api, bm, tiers, ledger->budget() ? ledger->available() : UINT64_MAX, out};
  const bool tiers_on = tiers.ram != 0 && out->host_budget > 0;
  const bool limited = tiers.gpu >= 0 && tiers.gpu < max_ctx;
  CtxLimit place_by = CtxLimit::kNone;
  bool place_pinned = false;  // place_by kHost: the session pins past the pinned budget
  uint64_t place_need_host = 0;
  uint64_t place_avail_host = out->host_budget;
  if (limited || out->session_bytes > placer.room) {
    flyx_seq_layout l{};
    flyx_seq_size s{};
    if (tiers.ram == 0) {
      out->tier_note = "--kv-ram 0";
    } else if (out->host_budget == 0) {
      out->tier_note = "no host memory to spare for it (--kv-ram GB gives some)";
    } else if (placer.place(max_ctx, &l, &s, &out->tier_note, !longest, &place_by)) {
      out->layout = l;
      out->session_bytes = s.device;
      out->session_host_bytes = s.host;
      out->session_host_mapped = s.host_mapped;
      return true;
    } else {
      if (place_by == CtxLimit::kHost && out->pinned_limited) {
        place_pinned = true;
        place_need_host = s.pinned_short;  // what it pins past the budget: the shortfall the refusal names
        place_avail_host = 0;
      } else if (place_by == CtxLimit::kHost) {
        const bool pg_limited = s.host <= out->host_budget;
        place_need_host = pg_limited ? unmapped_host(s) : s.host;
        place_avail_host = pg_limited ? out->host_pageable_budget : out->host_budget;
      }
      if (longest) {
        // --ctx max, in place of a refusal: the longest the two hold with auto's copy (every position exact past the
        // GPU's part would have each step read all of it over the bus: a deep conversation at the bus's speed); only
        // when the copy fits nowhere, every position exact.
        bool exact_ok = false;
        int ctx = placer.longest_placed(max_ctx, &l, &s, exact_ok);
        if (ctx == 0 && tiers.allow_auto_exact) {
          exact_ok = true;
          ctx = placer.place(max_ctx, &l, &s, &out->tier_note) ? max_ctx : placer.longest_placed(max_ctx, &l, &s);
        }
        if (ctx > 0) {
          *fitted_ctx = ctx;
          out->layout = l;
          out->session_bytes = s.device;
          out->session_host_bytes = s.host;
          out->session_host_mapped = s.host_mapped;
          out->tier_note.clear();
          if (ctx < max_ctx) {
            out->ctx_limit = placer.limit_past(ctx, max_ctx, exact_ok);
            out->ctx_need_more = placer.need_more_for(max_ctx, out->ctx_limit, exact_ok, ctx, &out->ctx_host_cap);
          }
          return true;
        }
      }
    }
  }
  if (out->session_bytes > placer.room) {
    if (min_ctx > 0 && fit_gpu_only(api, bm, tiers, placer.room, max_ctx, min_ctx, fitted_ctx, out, host_holds)) {
      out->ctx_limit = CtxLimit::kGpu;
      // With host memory for K/V, what the GPU lacks for the context asked for placed in tiers: a session with any
      // position in host memory keeps more on the GPU than its K/V's device part (its fixed state, the positions'
      // scales and the stagings), so where that is more than the room, no tiered placement holds even the shortest
      // context, while a short one wholly on the GPU fits.  The load can then trade experts for it (the engine's
      // context trade needs the quote): Inkling-2-Mini NVFP4's default plain server on an RTX 5070 Ti kept 111
      // experts and a 2,048-token context, refusing every longer prompt, where 0.1 GB more held the model's 1M.
      // Where host memory cannot hold more than the GPU's own context, none (need_more_for: nothing to quote).
      out->ctx_need_more = tiers_on ? placer.need_more_for(max_ctx, CtxLimit::kGpu, tiers.allow_auto_exact,
                                                          *fitted_ctx, &out->ctx_host_cap)
                                    : sb - placer.room;
      return true;
    }
    out->oom = true;
    if (place_by == CtxLimit::kHost) {
      out->ctx_limit = CtxLimit::kHost;
      out->pinned_limited = place_pinned;
      out->ctx_need_more = place_need_host > place_avail_host ? place_need_host - place_avail_host : 0;
      *err = format_host_oom_error(placer, max_ctx, place_need_host, place_avail_host, !longest, place_pinned);
    } else {
      out->ctx_need_more =
          tiers_on ? placer.need_more_for(max_ctx, CtxLimit::kGpu, tiers.allow_auto_exact, 0, &out->ctx_host_cap)
                   : sb - placer.room;
      *err = format_oom_error(placer, mi, reserve, max_ctx, has_drafter, mostly_bf16, tiers_on);
    }
    if (tiers_on && tiers.method == FLYX_KV_AUTO && !tiers.allow_auto_exact) {
      const flyx_seq_layout al{max_ctx, 0, FLYX_KV_AUTO, tiers.method_arg, INT32_MAX, tiers.strata_from};
      flyx_seq_size as{};
      if (api->seq_size(bm, &al, &as) == 0 && as.copies > 0)
        *err += " The requested context must keep the target model's AUTO attention switch.";
    }
    return false;
  }
  if (!host_holds(whole)) {
    // Every position on the GPU, yet what the session keeps in host memory anyway does not fit there: the longest
    // context whose GPU and host bills both hold, where the context is the load's to choose.
    const uint64_t short_by = host_shortfall(whole, compulsory_host, compulsory_pageable, true);
    const bool pinned = pinned_only_short(whole, compulsory_host, compulsory_pageable);
    if (min_ctx > 0 && fit_gpu_only(api, bm, tiers, placer.room, max_ctx, min_ctx, fitted_ctx, out, host_holds)) {
      out->ctx_limit = CtxLimit::kHost;
      out->pinned_limited = pinned;
      out->ctx_need_more = short_by;
      return true;
    }
    out->oom = true;
    out->ctx_limit = CtxLimit::kHost;
    out->pinned_limited = pinned;
    out->ctx_need_more = short_by;
    if (pinned) {
      *err = "Not enough pinned host memory for " + std::to_string(max_ctx) + "-token context: a session pins " +
             gb(short_by) + " more beside its K/V on the GPU (checkpoints, a hosted store) than the process may still "
             "pin (the pinned host memory budget: on Windows about half the RAM, less what the offloaded weights pin).";
      return false;
    }
    *err = "Not enough host memory for " + std::to_string(max_ctx) + "-token context: a session keeps " +
           gb(whole.host) + " there beside its K/V on the GPU (checkpoints, a hosted store), " + gb(short_by) +
           " more than the host memory left.";
    return false;
  }
  return true;
}

int copy_words(int head_dim, int bits) {
  if (bits < 2 || bits > 4 || head_dim <= 0) return 0;
  // StrataLayout's arithmetic (backends/cuda/kernels/kernels.cuh): K's head_dim / 8 groups of codes over 4 lanes'
  // words, V's head_dim / 16 over 8, 16 / bits groups a word, the remainder in words that lanes share.
  const int per = 16 / bits;
  auto words = [per](int pairs, int lanes) {
    const int own = pairs / per, left = pairs - own * per;
    const int share = left ? per / left : 1;  // lanes a shared word holds
    return lanes * own + (left ? (lanes + share - 1) / share : 0);
  };
  return std::max(words(head_dim / 8, 4), words(head_dim / 16, 8));
}

namespace {

// A cache's copy: K's and V's codes of each KV head, and their binary16 (lo, step) pairs.
uint64_t layer_copy_bytes(const flyx_state& st, int bits) {
  const uint64_t words = uint64_t(copy_words(st.head_dim, bits));
  return uint64_t(st.n_kv) * (2 * words * sizeof(uint32_t) + 2 * 2 * sizeof(uint16_t));
}

}  // namespace

uint64_t copy_position_bytes(const flyx_model_desc& model, int bits) {
  if (bits < 2 || bits > 4) return 0;
  for (int i = 0; i < model.n_states; ++i) {
    const flyx_state& st = model.states[i];
    if (st.kind != FLYX_STATE_KV || st.draft || st.layers != 1 || st.window > 0 || st.n_kv <= 0 || st.head_dim <= 0)
      continue;
    return layer_copy_bytes(st, bits);
  }
  return 0;
}

int auto_kv_switch(const flyx_load_estimate& target, uint64_t device_room) {
  for (uint64_t held : {target.weights_bytes, target.min_runtime_bytes}) device_room -= std::min(device_room, held);
  const uint64_t row = target.target_kv_bytes_per_position + target.window_kv_bytes_per_position;
  return row ? int(std::min<uint64_t>(INT32_MAX, device_room / row)) : INT32_MAX;
}

bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, uint64_t host_budget, flyx_seq_layout* layout, flyx_seq_size* size, int max_ctx,
                   int32_t strata_from, std::optional<uint64_t> host_pageable_budget) {
  KvTiers t = tiers;
  t.method = budget.layout.method;
  t.method_arg = budget.layout.method_arg;
  t.strata_from = budget.layout.method != FLYX_KV_AUTO   ? budget.layout.strata_from
                  : strata_from != FLYX_STRATA_ADVISE ? strata_from
                                                      : FLYX_STRATA_ADVISE;
  Budget b;  // the placer's notes; it reads the host budget
  b.host_budget = host_budget;
  b.host_pageable_budget = host_pageable_budget.value_or(budget.host_pageable_budget);
  const TierPlacer placer{api, bm, t, room, &b};
  std::string note;
  return placer.place(max_ctx > 0 ? max_ctx : budget.layout.max_ctx, layout, size, &note, false);
}

bool speed_frees_copies(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                        uint64_t speed, uint64_t copy_round) {
  const flyx_seq_layout& l = budget.layout;
  if (speed == 0 || copy_round < kCopyRoundFloor || l.copy_host <= 0 || l.method == FLYX_KV_READ_ALL ||
      tiers.gpu >= 0 || tiers.copy_gpu >= 0 || budget.sessions_room == 0)
    return false;
  KvTiers t = tiers;
  t.method = l.method;
  t.method_arg = l.method_arg;
  t.strata_from = l.strata_from;
  const uint64_t room = budget.sessions_room > UINT64_MAX - speed ? UINT64_MAX : budget.sessions_room + speed;
  flyx_seq_layout more{};
  flyx_seq_size size{};
  std::string why;
  return tiered(api, bm, l.max_ctx, t, room, &more, &size, &why) && more.copy_host < l.copy_host &&
         session_fits_host(size, budget.host_budget, budget.host_pageable_budget, budget.pinned_counted);
}

namespace {

// A switch as flyx_seq_layout::strata_from holds a literal one: position 0 is FLYX_STRATA_AT_ZERO.
int32_t literal_switch(int position) { return position > 0 ? position : FLYX_STRATA_AT_ZERO; }

// What fit_second_session makes of a session placed as `l` (sized `size`), dry: whether two sessions then fit, and the
// device part and host bytes each takes.
struct PairFit {
  bool two = false;
  int device_positions = 0;
  uint64_t host = 0;
};
PairFit dry_pair(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const ResourceLedger& ledger,
                 const flyx_seq_layout& l, const flyx_seq_size& size, uint64_t host_budget,
                 uint64_t host_pageable_budget, bool preserve) {
  Budget b;  // no leases: fit_second_session reads and writes the layout and its bytes alone
  b.layout = l;
  b.session_bytes = size.device;
  b.session_host_bytes = size.host;
  b.session_host_mapped = size.host_mapped;
  b.host_budget = host_budget;
  b.host_pageable_budget = host_pageable_budget;
  fit_second_session(api, bm, tiers, ledger, &b, preserve);
  const uint64_t device = ledger.budget() ? ledger.available() / 2 : UINT64_MAX;
  const uint64_t host_pg = host_pageable_budget == UINT64_MAX ? UINT64_MAX : host_pageable_budget / 2;
  const uint64_t unmapped =
      b.session_host_bytes > b.session_host_mapped ? b.session_host_bytes - b.session_host_mapped : 0;
  return {b.session_bytes <= device && b.session_host_bytes <= host_budget / 2 && unmapped <= host_pg,
          b.layout.device_positions, b.session_host_bytes};
}

}  // namespace

void freeze_auto_switch(const flyx_backend_api* api, flyx_bmodel* bm, KvTiers* tiers, Budget* budget,
                        const flyx_strata_request* measure, const ResourceLedger* ledger, int session_limit) {
  budget->switch_measured = false;
  budget->switch_report = flyx_strata_report{};
  flyx_seq_layout& kept = budget->layout;
  // Whatever an earlier pass prepared (a reserve-floor retry, another placement) answers for nothing frozen now.  The
  // forgetting says whether a backend option sets the switch (FLYX_STRATA_PINNED): one at or past the context keeps no
  // copy, which seq_size alone cannot tell from a model the backend keeps none for.
  bool pinned = false;
  if (api->prepare_strata_advice) {
    flyx_strata_report forgot{};
    pinned = api->prepare_strata_advice(bm, &kept, nullptr, &forgot) == 0 && forgot.source == FLYX_STRATA_PINNED;
  }
  if (kept.method != FLYX_KV_AUTO) return;
  const int ctx = kept.max_ctx;
  flyx_seq_size now{};
  if (api->seq_size(bm, &kept, &now) != 0) return;  // as placed: the open's switch reads it
  bool prepared = false;  // the backend measured (or found measurements) for a candidate placement
  // Freezes `l` (sized `size`).  `candidate`: the placement the backend prepared its advice for; any other leaves its
  // measurements unused, so the backend forgets them and the report says the switch is not theirs.
  auto freeze = [&](const flyx_seq_layout& l, const flyx_seq_size& size, const char* why, bool candidate = false) {
    const int at = std::min(size.strata_from, ctx);  // ctx: none (every position exact)
    budget->layout = l;
    budget->layout.strata_from = literal_switch(at);
    budget->session_bytes = size.device;
    budget->session_host_bytes = size.host;
    budget->session_host_mapped = size.host_mapped;
    budget->switch_note = why;
    tiers->strata_from = budget->layout.strata_from;
    if (!prepared) return;
    flyx_strata_report& r = budget->switch_report;
    // The advice accepted for the frozen placement is the measurements' only where it is the switch they gave (the
    // backend's advice for the prepared placement): another answer is the backend's without them (its placement check
    // turned them down), and the report says so.
    const bool from_measurements = r.source == FLYX_STRATA_MEASURED || r.source == FLYX_STRATA_CACHED;
    if (candidate && from_measurements && at != std::min(r.strata_from, ctx)) {
      candidate = false;
      why = "the backend's for this placement (not the measured one)";
      budget->switch_note = why;
    }
    if (!candidate) {
      flyx_strata_report forgot{};
      api->prepare_strata_advice(bm, &budget->layout, nullptr, &forgot);
      if (r.source != FLYX_STRATA_DEFAULT) {
        const std::string note = std::string("not used: ") + why + "; " + r.note;
        std::snprintf(r.note, sizeof(r.note), "%s", note.c_str());
      }
      r.source = FLYX_STRATA_DEFAULT;
    }
    r.strata_from = at;
  };
  const bool whole = std::min(now.device_positions, ctx) >= ctx;
  // A layout asking for position 1 that reads from another: a backend option naming the switch outranks every
  // layout's, or the backend keeps no copy for this model (every position exact whatever the switch).
  flyx_seq_layout one = kept;
  one.strata_from = 1;
  if (flyx_seq_size at_one{}; ctx > 1 && api->seq_size(bm, &one, &at_one) == 0 && at_one.strata_from != 1) {
    // A switch an option sets is priced against nothing, but rounds past it read the copy: the backend is asked once
    // all the same, so it loads what reads it (CUDA launches the probe's kernels, their modules loaded here and not in
    // a request's first rounds: a 2.9K request on a load that pinned its switch ran 22% slower without).
    if (measure && api->prepare_strata_advice && pinned && at_one.strata_from < ctx) {
      budget->switch_measured = api->prepare_strata_advice(bm, &kept, measure, &budget->switch_report) == 0;
      budget->switch_report.note[sizeof(budget->switch_report.note) - 1] = '\0';
      if (!budget->switch_measured) budget->switch_report = flyx_strata_report{};
    }
    return freeze(kept, now,
                  at_one.strata_from < ctx || pinned ? "a backend option" : "the backend keeps no copy for this model");
  }
  if (tiers->gpu >= 0) return freeze(kept, now, "--kv-gpu");
  if (tiers->ram == 0 || budget->host_budget == 0) return freeze(kept, now, "no host memory for K/V");
  // A backend that measures (prepare_strata_advice) may find the copy faster even with every position on the GPU: a
  // session read exactly there is tried with the copy too, kept only where the copy costs it no position on the GPU,
  // the load's second session (as fit_second_session would seat it) does no worse, and the measurements put the
  // switch before its end.
  const bool measures = measure && api->prepare_strata_advice;
  const bool resident = whole && now.strata_from >= ctx;
  constexpr const char* kExact = "every position on the GPU, read exactly";
  if (resident && !measures) return freeze(kept, now, kExact);
  // The placement with the copy, its rounds past position 0 through it: the device part a copied session has.
  const uint64_t room = budget->sessions_room ? budget->sessions_room : UINT64_MAX;
  KvTiers t = *tiers;
  t.strata_from = FLYX_STRATA_AT_ZERO;
  flyx_seq_layout probe{};
  flyx_seq_size probed{};
  std::string why;
  // The exact session's pair, as the load would seat it (session_limit 0: preserving its placement; 2: as asked).
  PairFit exact_pair;
  const bool pairs = resident && ledger && session_limit != 1;
  if (pairs) {
    flyx_seq_layout exact = kept;
    exact.strata_from = literal_switch(std::min(now.strata_from, ctx));
    exact_pair = dry_pair(api, bm, *tiers, *ledger, exact, now, budget->host_budget, budget->host_pageable_budget,
                          session_limit == 0);
  }
  // Where the trial would leave the GPU: positions to host memory, or a second session worse seated than the exact
  // session's (not seated, fewer of its positions on the GPU, more of its bytes in host memory).
  const auto leaves = [&](const flyx_seq_layout& l, const flyx_seq_size& size) {
    if (std::min(l.device_positions, ctx) < ctx) return true;
    if (!pairs || !exact_pair.two) return false;
    const PairFit copied = dry_pair(api, bm, *tiers, *ledger, l, size, budget->host_budget,
                                    budget->host_pageable_budget, session_limit == 0);
    return !copied.two || std::min(copied.device_positions, ctx) < std::min(exact_pair.device_positions, ctx) ||
           copied.host > exact_pair.host;
  };
  if (!tiered(api, bm, ctx, t, room, &probe, &probed, &why) ||
      !session_fits_host(probed, budget->host_budget, budget->host_pageable_budget, budget->pinned_counted))
    return freeze(kept, now, resident ? kExact : "the load's estimate (no placement with the copy fits)");
  if (resident) {
    flyx_seq_layout at_zero = probe;
    at_zero.strata_from = FLYX_STRATA_AT_ZERO;
    if (leaves(at_zero, probed)) return freeze(kept, now, kExact);
  }
  if (measures) {
    prepared = true;
    budget->switch_measured = api->prepare_strata_advice(bm, &probe, measure, &budget->switch_report) == 0;
    budget->switch_report.note[sizeof(budget->switch_report.note) - 1] = '\0';
    if (!budget->switch_measured) budget->switch_report = flyx_strata_report{};
  }
  const char* placed_why = budget->switch_measured && budget->switch_report.source != FLYX_STRATA_DEFAULT
                               ? "measured for this placement"
                               : "the backend's for this placement";
  for (int tries = 0; tries < 2; ++tries) {
    flyx_seq_layout ask = probe;
    ask.strata_from = FLYX_STRATA_ADVISE;
    flyx_seq_size advice{};
    if (api->seq_size(bm, &ask, &advice) != 0) break;
    if (resident && advice.strata_from >= ctx) return freeze(kept, now, kExact);
    // The switch it recommends, placed as a fixed position: its stagings and device part priced as they will be.
    t.strata_from = literal_switch(std::min(advice.strata_from, ctx));
    flyx_seq_layout placed{};
    flyx_seq_size size{};
    if (!tiered(api, bm, ctx, t, room, &placed, &size, &why) ||
        !session_fits_host(size, budget->host_budget, budget->host_pageable_budget, budget->pinned_counted))
      break;
    if (resident && leaves(placed, size)) break;
    flyx_seq_layout again = placed;
    again.strata_from = FLYX_STRATA_ADVISE;
    flyx_seq_size check{};
    if (api->seq_size(bm, &again, &check) != 0) break;
    if (std::min(check.strata_from, ctx) == std::min(advice.strata_from, ctx))
      return freeze(placed, size, placed_why, true);
    probe = placed;  // another device part: its advice, once
  }
  freeze(kept, now, resident ? kExact : "the load's estimate (the advice did not hold its placement)");
}

bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, flyx_seq_layout* layout, flyx_seq_size* size) {
  const flyx_seq_layout& l = budget.layout;
  KvTiers t = tiers;
  t.method = l.method;
  t.method_arg = l.method_arg;
  std::string why;
  flyx_seq_layout placed{};
  flyx_seq_size s{};
  if (!tiered(api, bm, l.max_ctx, t, room, &placed, &s, &why) || s.host > budget.host_budget) return false;
  *layout = placed;
  *size = s;
  return true;
}

void fit_second_session(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers,
                        const ResourceLedger& ledger, Budget* budget, bool preserve_placement) {
  budget->declined_pair_host_rows = 0;
  budget->declined_pair_copies = 0;
  const uint64_t device = ledger.budget() ? ledger.available() / 2 : UINT64_MAX;
  const uint64_t host = budget->host_budget / 2;
  const uint64_t host_pg = budget->host_pageable_budget == UINT64_MAX ? UINT64_MAX : budget->host_pageable_budget / 2;
  const uint64_t cur_unmapped = budget->session_host_bytes > budget->session_host_mapped
                                    ? budget->session_host_bytes - budget->session_host_mapped
                                    : 0;
  if (!host || (budget->session_bytes <= device && budget->session_host_bytes <= host && cur_unmapped <= host_pg))
    return;

  const int ctx = budget->layout.max_ctx;
  KvTiers pair = tiers;
  pair.method = budget->layout.method;
  pair.method_arg = budget->layout.method_arg;
  pair.strata_from = budget->layout.strata_from;  // the load's switch: a pair reads as the one session does
  flyx_seq_size original{};
  if (api->seq_size(bm, &budget->layout, &original) != 0) return;
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  std::string why;
  if (!tiered(api, bm, ctx, pair, device, &layout, &size, &why)) return;
  if (!session_fits_host(size, host, host_pg, budget->pinned_counted)) return;
  // A switch measured for the one session's placement answers for that placement alone (prepare_strata_advice): a
  // pair placed otherwise (another device part, more copies in host memory) takes the switch the backend gives the
  // one session's placement without the measurements, and is placed again at it.
  const flyx_strata_report& report = budget->switch_report;
  const bool measured = budget->switch_measured &&
                        (report.source == FLYX_STRATA_MEASURED || report.source == FLYX_STRATA_CACHED);
  bool unmeasured = false;
  if (measured && api->prepare_strata_advice &&
      (std::min(layout.device_positions, ctx) != std::min(budget->layout.device_positions, ctx) ||
       layout.copy_host != budget->layout.copy_host)) {
    flyx_strata_report forgot{};
    api->prepare_strata_advice(bm, &budget->layout, nullptr, &forgot);
    flyx_seq_layout ask = budget->layout;
    ask.strata_from = FLYX_STRATA_ADVISE;
    flyx_seq_size advice{};
    if (api->seq_size(bm, &ask, &advice) != 0) return;
    pair.strata_from = literal_switch(std::min(advice.strata_from, ctx));
    if (!tiered(api, bm, ctx, pair, device, &layout, &size, &why) ||
        !session_fits_host(size, host, host_pg, budget->pinned_counted))
      return;
    unmeasured = true;
  }
  if (preserve_placement) {
    // Positions before AUTO's switch past the GPU's part, read exactly over the bus every round, or more layers'
    // copies in host memory (a copy whole past the switch: 604 MB a layer at 1M positions for Inkling-2-Mini): the
    // second session's room is used only while two long conversations run at once.  A wholly exact session counts
    // too: a pair that moves its positions to host memory reads them over the bus.  Each at its own switch.
    if (pair.method == FLYX_KV_AUTO) {
      const int one = std::max(0, std::min(original.strata_from, ctx) - std::min(original.device_positions, ctx));
      const int two = std::max(0, std::min(size.strata_from, ctx) - std::min(size.device_positions, ctx));
      if (two > one) budget->declined_pair_host_rows = two - one;
    }
    if (layout.copy_host > budget->layout.copy_host)
      budget->declined_pair_copies = layout.copy_host - budget->layout.copy_host;
    if (budget->declined_pair_host_rows || budget->declined_pair_copies) return;
  }
  budget->layout = layout;
  budget->session_bytes = size.device;
  budget->session_host_bytes = size.host;
  budget->session_host_mapped = size.host_mapped;
  budget->tier_note.clear();
  if (unmeasured) {
    flyx_strata_report& r = budget->switch_report;
    const std::string note = std::string("not used: the pair is placed otherwise; ") + r.note;
    std::snprintf(r.note, sizeof(r.note), "%s", note.c_str());
    r.source = FLYX_STRATA_DEFAULT;
    r.strata_from = std::min(size.strata_from, ctx);
    budget->switch_note = "the backend's for the one session's placement (the pair is not the one measured)";
  }
}

}  // namespace flyx::plan
