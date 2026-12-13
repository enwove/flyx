// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend-calling legacy budget placement functions (core/exec: only core/exec calls flyx_backend_api).
#include "core/exec/budget.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "core/interfaces/memory_policy.h"
#include "core/os/os.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

std::optional<HostMemoryClass> observed_qsa_host_memory_class(bool cuda_storage,
                                                           const std::optional<flyx_seq_size>& size) {
  // CUDA's QSA source buffers use page-locked host_alloc, even if other session buffers are pageable.
  if (cuda_storage && size && size->pinned > 0 && (size->qsa_round_bytes > 0 || size->qsa_prompt_bytes > 0)) {
    return HostMemoryClass::pinned;
  }
  return std::nullopt;
}

namespace {

uint64_t unmapped_host(const flyx_seq_size& s) {
  return s.host > s.host_mapped ? s.host - s.host_mapped : 0;
}

bool session_fits_host(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget, bool pinned = false) {
  return s.host <= total_budget && unmapped_host(s) <= pageable_budget && (!pinned || !s.pinned_short);
}

uint64_t host_shortfall(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget, bool pinned = false) {
  const uint64_t total_short = s.host > total_budget ? s.host - total_budget : 0;
  const uint64_t pg_short = unmapped_host(s) > pageable_budget ? unmapped_host(s) - pageable_budget : 0;
  return std::max({total_short, pg_short, pinned ? s.pinned_short : 0});
}

bool pinned_only_short(const flyx_seq_size& s, uint64_t total_budget, uint64_t pageable_budget) {
  return s.pinned_short && session_fits_host(s, total_budget, pageable_budget);
}

std::string pinned_short_note(const flyx_seq_size& s) {
  return "its session would pin " + gb(s.pinned_short) +
         " more host memory than the process may still pin (the pinned host memory budget: on Windows about half the "
         "RAM, less what the offloaded weights pin)";
}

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
  flyx_seq_size all{};
  int copy_host = 0;
  if (copy && tiers.copy_gpu >= 0 && size_of(0, INT32_MAX, &all)) copy_host = std::max(0, all.copies - tiers.copy_gpu);
  flyx_seq_size best_size{};
  bool placed = most(copy_host, &best_size);
  if (!placed && copy && tiers.copy_gpu < 0 && fits(min_device_positions, INT32_MAX, &all) && all.copies > 0) {
    int lo = 1, hi = all.copies;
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
  if (layout->device_positions != sized_positions || layout->copy_host != copy_host)
    return fits(layout->device_positions, layout->copy_host, size);
  *size = best_size;
  return true;
}

KvTiers exact_of(KvTiers t) {
  t.method = FLYX_KV_READ_ALL;
  t.method_arg = 0;
  return t;
}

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

std::string gb_num(uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", bytes / 1e9);
  return buf;
}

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

struct TierPlacer {
  const flyx_backend_api* api;
  flyx_bmodel* bm;
  const KvTiers& tiers;
  uint64_t room;
  Budget* out;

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

  uint64_t need_more_for(int wanted_ctx, CtxLimit by, bool exact_ok, int above = 0, int* host_cap = nullptr) const {
    if (host_cap) *host_cap = 0;
    if (by == CtxLimit::kNone || wanted_ctx <= 0) return 0;
    if (by == CtxLimit::kGpu && room == UINT64_MAX) return 0;
    const auto fits_host = [&](const flyx_seq_size& sz) {
      return session_fits_host(sz, out->host_budget, out->host_pageable_budget, out->pinned_counted);
    };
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
    auto aim = [&](const KvTiers& t) {
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (by != CtxLimit::kGpu || !gpu_side(t, wanted_ctx, &l, &s) || fits_host(s)) return wanted_ctx;
      int lo = 0, hi = (wanted_ctx - 1) / 1024;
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
  out->layout.max_ctx = *fitted_ctx;
  out->session_bytes = best_bytes;
  return true;
}

uint64_t least_session(const TierPlacer& placer, bool in_host) {
  uint64_t bytes = 0;
  if (!in_host) return device_bytes(placer.api, placer.bm, kLeastCtx, placer.tiers, &bytes) ? bytes : 0;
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
  if (tiers_on) {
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

int32_t literal_switch(int position) { return position > 0 ? position : FLYX_STRATA_AT_ZERO; }

struct PairFit {
  bool two = false;
  int device_positions = 0;
  uint64_t host = 0;
};
PairFit dry_pair(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const ResourceLedger& ledger,
                 const flyx_seq_layout& l, const flyx_seq_size& size, uint64_t host_budget,
                 uint64_t host_pageable_budget, bool preserve) {
  Budget b;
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
  if (api->kv_pool_usage) short_plan.layout.paged_kv = FLYX_PAGED_KV_SESSION;
  if (api->seq_size(bm, &short_plan.layout, &size) != 0) return full;
  // Compare like-for-like leases. Full capacity already excludes shared pool pages.
  if (api->kv_pool_usage && (size.paged || size.demand_device))
    size.device = session_device_bill(size, true);
  if (full.layout.method == FLYX_KV_AUTO &&
      (std::min(size.strata_from, capacity) != std::min(full.size.strata_from, capacity) ||
       (capacity > full.size.strata_from && size.copies != full.size.copies))) return full;
  if (full.layout.method == FLYX_KV_STRATA && size.copies != full.size.copies) return full;
  if (size.device > std::min(device_room, full.size.device) || size.host > std::min(host_room, full.size.host) ||
      size.host_mapped > size.host ||
      unmapped_host(size) > std::min(host_pageable_room, unmapped_host(full.size)))
    return full;
  return short_plan;
}

bool account(const flyx_backend_api* api, flyx_bmodel* bm, bool has_drafter, bool mostly_bf16, int* fitted_ctx,
             int min_ctx, const KvTiers& tiers, ResourceLedger* ledger, Budget* out, std::string* err, bool longest) {
  const int max_ctx = *fitted_ctx;
  *out = Budget{};
  out->pinned_counted = true;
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
    if (out->oom)
      *err = "Not enough VRAM for a session beside the weights (" + *err + "). " +
             vram_fix(out->held, 0, has_drafter, mostly_bf16);
    return false;
  }
  out->session_bytes = out->whole_bytes = sb;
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
  bool place_pinned = false;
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
        place_need_host = s.pinned_short;
        place_avail_host = 0;
      } else if (place_by == CtxLimit::kHost) {
        const bool pg_limited = s.host <= out->host_budget;
        place_need_host = pg_limited ? unmapped_host(s) : s.host;
        place_avail_host = pg_limited ? out->host_pageable_budget : out->host_budget;
      }
      if (longest) {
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

bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, uint64_t host_budget, flyx_seq_layout* layout, flyx_seq_size* size, int max_ctx,
                   int32_t strata_from, std::optional<uint64_t> host_pageable_budget) {
  KvTiers t = tiers;
  t.method = budget.layout.method;
  t.method_arg = budget.layout.method_arg;
  t.strata_from = budget.layout.method != FLYX_KV_AUTO   ? budget.layout.strata_from
                  : strata_from != FLYX_STRATA_ADVISE ? strata_from
                                                      : FLYX_STRATA_ADVISE;
  Budget b;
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

void freeze_auto_switch(const flyx_backend_api* api, flyx_bmodel* bm, KvTiers* tiers, Budget* budget,
                        const flyx_strata_request* measure, const ResourceLedger* ledger, int session_limit) {
  budget->switch_measured = false;
  budget->switch_report = flyx_strata_report{};
  flyx_seq_layout& kept = budget->layout;
  bool pinned = false;
  if (api->prepare_strata_advice) {
    flyx_strata_report forgot{};
    pinned = api->prepare_strata_advice(bm, &kept, nullptr, &forgot) == 0 && forgot.source == FLYX_STRATA_PINNED;
  }
  if (kept.method != FLYX_KV_AUTO) return;
  const int ctx = kept.max_ctx;
  flyx_seq_size now{};
  if (api->seq_size(bm, &kept, &now) != 0) return;
  bool prepared = false;
  auto freeze = [&](const flyx_seq_layout& l, const flyx_seq_size& size, const char* why, bool candidate = false) {
    const int at = std::min(size.strata_from, ctx);
    budget->layout = l;
    budget->layout.strata_from = literal_switch(at);
    budget->session_bytes = size.device;
    budget->session_host_bytes = size.host;
    budget->session_host_mapped = size.host_mapped;
    budget->switch_note = why;
    tiers->strata_from = budget->layout.strata_from;
    if (!prepared) return;
    flyx_strata_report& r = budget->switch_report;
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
  flyx_seq_layout one = kept;
  one.strata_from = 1;
  if (flyx_seq_size at_one{}; ctx > 1 && api->seq_size(bm, &one, &at_one) == 0 && at_one.strata_from != 1) {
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
  const bool measures = measure && api->prepare_strata_advice;
  const bool resident = whole && now.strata_from >= ctx;
  constexpr const char* kExact = "every position on the GPU, read exactly";
  if (resident && !measures) return freeze(kept, now, kExact);
  const uint64_t room = budget->sessions_room ? budget->sessions_room : UINT64_MAX;
  KvTiers t = *tiers;
  t.strata_from = FLYX_STRATA_AT_ZERO;
  flyx_seq_layout probe{};
  flyx_seq_size probed{};
  std::string why;
  PairFit exact_pair;
  const bool pairs = resident && ledger && session_limit != 1;
  if (pairs) {
    flyx_seq_layout exact = kept;
    exact.strata_from = literal_switch(std::min(now.strata_from, ctx));
    exact_pair = dry_pair(api, bm, *tiers, *ledger, exact, now, budget->host_budget, budget->host_pageable_budget,
                          session_limit == 0);
  }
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
    probe = placed;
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
  pair.strata_from = budget->layout.strata_from;
  flyx_seq_size original{};
  if (api->seq_size(bm, &budget->layout, &original) != 0) return;
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  std::string why;
  if (!tiered(api, bm, ctx, pair, device, &layout, &size, &why)) return;
  if (!session_fits_host(size, host, host_pg, budget->pinned_counted)) return;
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
