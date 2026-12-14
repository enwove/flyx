// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CPU-backed prefill borrow fixture for Inkling. Tracks movement, residency and injected failures.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/prefill_width.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/chooser.h"
#include "core/plan/residency_fitter.h"
#include "core/session/prefix_cache.h"
#include "core/session/session.h"
#include "flyx/backend_abi.h"

namespace flyx::test::fake_borrow {
struct FakeBorrowState {
  const flyx_backend_api* cpu = nullptr;
  std::mutex mu;
  uint64_t total_vram = 16ull << 30;
  uint64_t free_vram = 0;
  uint64_t base_weights = 2ull << 30;
  uint64_t expert_bytes = 512ull << 20;
  uint64_t extra_growth = 0;
  uint64_t ws_fixed = 32ull << 20;
  uint64_t ws_per_row = 1ull << 20;
  uint64_t session_bytes = 64ull << 20;
  int total_experts = 4;
  int current_experts = 2;
  int max_prefill_rows = 2048;
  int seq_max_rows = 0;  // seq_limits' max_rows (0: INT32_MAX), above which prefill fails as CUDA's does
  int refuse_seq_rows = 0;
  bool refuse_seq_limits = false;
  bool fail_after_temporary_lower = false;
  bool fail_after_probe_shrink = false;
  int opened_dense_layers = -1;
  int session_switch = INT32_MAX;
  int pcie_width = 16;
  uint64_t granularity = 0;          // memory()'s device piece granularity (the seed's step)
  double temporary_lower_ms = 0;     // a temporary plan's lowering takes this long (its allocation, timed at load)
  int base_prefill_rows = 0;
  uint64_t base_ws = 0;
  uint64_t borrow_ws = 0;
  uint64_t live_session_bytes = 0;
  std::unordered_map<flyx_seq*, uint64_t> seq_bytes_map;
  int live_sessions = 0;
  int borrow_plans_live = 0;
  int requests = 0;
  bool prefill_quiesced = false;
  int oom_above_rows = 0;
  int boundary2_calls = 0;
  int refused_residency_calls = 0;
  std::unordered_map<flyx_plan*, std::pair<int, bool>> plans;  // plan -> {max_rows, is_borrow}
  std::vector<int> residency_history;
  struct PrefillCall {
    int rows = 0;
    int experts = 0;
    bool is_borrow = false;
  };
  std::vector<PrefillCall> prefill_calls;
  std::vector<int> decode_experts;
  std::atomic<int> route_queries{0};
  std::function<void(int rows, bool is_borrow, int call_idx)> on_prefill;
  std::function<int()> on_ready;
  std::function<void()> before_borrow_shrink;
  std::function<void(flyx_seq*)> on_check_replay;
  std::function<void()> before_prefill_barrier;
  std::string last_err;
  // keep_lent_pages' state, and the borrow's moves in order, each with it: s shrink, g grow, l a temporary plan lowered,
  // x one refused, f one freed, p a borrow pass; '+' kept, '-' not (borrow_moves()).
  bool keeping = false;
  std::string moves;

  uint64_t ws_for(int rows) const { return ws_fixed + uint64_t(std::max(0, rows)) * ws_per_row; }
  uint64_t seq_bytes_for(int ctx) const {
    return std::max<uint64_t>(8ull << 20, session_bytes * uint64_t(std::max(1, ctx)) / 2048);
  }

  void reset(int max_rows = 2048) {
    std::lock_guard<std::mutex> lock(mu);
    const uint64_t reserve = plan::device_reserve(total_vram, os::gpu_memory_paged());
    // Fit 2 of 4 experts + 256-row workspace (288 MiB) + 2 full-context sessions (128 MiB) + 32 MiB slack
    // (160 MiB < 256 MiB delta to 512-row workspace, so base prefill settles at 256 rows while 2 sessions fit).
    free_vram = reserve + base_weights + 2 * expert_bytes + ws_for(256) + 2 * session_bytes + (32ull << 20);
    current_experts = 2;
    extra_growth = 0;
    max_prefill_rows = max_rows;
    seq_max_rows = 0;
    refuse_seq_rows = 0;
    refuse_seq_limits = false;
    fail_after_temporary_lower = false;
    fail_after_probe_shrink = false;
    opened_dense_layers = -1;
    session_switch = INT32_MAX;
    pcie_width = 16;
    granularity = 0;
    temporary_lower_ms = 0;
    base_prefill_rows = 0;
    base_ws = 0;
    borrow_ws = 0;
    live_session_bytes = 0;
    seq_bytes_map.clear();
    live_sessions = 0;
    borrow_plans_live = 0;
    requests = 0;
    prefill_quiesced = false;
    oom_above_rows = 0;
    boundary2_calls = 0;
    refused_residency_calls = 0;
    plans.clear();
    residency_history.clear();
    prefill_calls.clear();
    decode_experts.clear();
    route_queries = 0;
    on_prefill = nullptr;
    on_ready = nullptr;
    before_borrow_shrink = nullptr;
    on_check_replay = nullptr;
    before_prefill_barrier = nullptr;
    last_err.clear();
    keeping = false;
    moves.clear();
  }
  void note_move(char what) {  // under mu
    moves += what;
    moves += keeping ? '+' : '-';
  }
};

inline FakeBorrowState g_fake_borrow;
inline flyx_backend_api g_fake_borrow_api{};

inline const char* fake_borrow_last_error() {
  if (!g_fake_borrow.last_err.empty()) return g_fake_borrow.last_err.c_str();
  return g_fake_borrow.cpu->last_error();
}

inline int fake_borrow_probe(flyx_device_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::snprintf(out->name, sizeof(out->name), "mock-borrow-gpu-4e");
  out->mem_total = g_fake_borrow.total_vram;
  out->mem_free = g_fake_borrow.free_vram;
  out->max_prefill_rows = g_fake_borrow.max_prefill_rows;
  return 0;
}

inline int fake_borrow_device_stats(flyx_device_stats* out) {
  std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  out->mem_total = g_fake_borrow.total_vram;
  const uint64_t used = g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes +
                        g_fake_borrow.base_ws + g_fake_borrow.borrow_ws + g_fake_borrow.live_session_bytes;
  out->mem_used = used;
  out->pcie_gen = 5;
  out->pcie_width = g_fake_borrow.pcie_width;
  return 0;
}

inline int fake_borrow_link_rate(double* out) {
  // Tiny test model experts are a few KiB; scale link rate proportionally so cold expert transfer dominates borrow/return.
  *out = 100.0;
  return 0;
}

inline int fake_borrow_estimate_load(const flyx_model_desc*, const flyx_open_options* opts, uint64_t, uint64_t,
                            flyx_load_estimate* out) {
  std::memset(out, 0, sizeof(*out));
  const int cap = opts ? flyx_decode_cap(opts->gpu_experts_plus_one) : -1;
  const int e = cap >= 0 ? std::min(cap, g_fake_borrow.total_experts) : 2;
  out->experts_per_layer = e;
  out->dense_layers = 0;
  out->weights_bytes = g_fake_borrow.base_weights + uint64_t(e) * g_fake_borrow.expert_bytes;
  out->offload_pinned_bytes = uint64_t(g_fake_borrow.total_experts - e) * g_fake_borrow.expert_bytes;
  out->min_runtime_bytes = 0;
  out->session_bytes = g_fake_borrow.session_bytes;
  out->prefill_fixed_bytes = g_fake_borrow.ws_fixed;
  out->prefill_row_bytes = g_fake_borrow.ws_per_row;
  out->cpu_experts = 0;
  return 0;
}

inline int fake_borrow_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  flyx_open_options cpu_opts = opts ? *opts : flyx_open_options{};
  cpu_opts.options = nullptr;
  const int rc = g_fake_borrow.cpu->open(desc, &cpu_opts, out);
  if (rc != 0) return rc;
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  const int cap = opts ? flyx_decode_cap(opts->gpu_experts_plus_one) : -1;
  g_fake_borrow.current_experts = cap >= 0 ? std::min(cap, g_fake_borrow.total_experts) : 2;
  g_fake_borrow.opened_dense_layers = opts ? flyx_decode_cap(opts->gpu_layers_plus_one) : -1;
  g_fake_borrow.base_prefill_rows = 0;
  g_fake_borrow.base_ws = 0;
  g_fake_borrow.borrow_ws = 0;
  g_fake_borrow.live_session_bytes = 0;
  g_fake_borrow.seq_bytes_map.clear();
  g_fake_borrow.live_sessions = 0;
  g_fake_borrow.borrow_plans_live = 0;
  g_fake_borrow.requests = 0;
  g_fake_borrow.prefill_quiesced = false;
  g_fake_borrow.plans.clear();
  return 0;
}

inline int fake_borrow_memory(flyx_bmodel*, flyx_memory_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (g_fake_borrow.fail_after_temporary_lower && g_fake_borrow.borrow_plans_live > 0) {
    g_fake_borrow.fail_after_temporary_lower = false;
    throw std::bad_alloc();  // simulate a host allocation failure in the probe after lowering the temporary plan
  }
  if (g_fake_borrow.fail_after_probe_shrink && g_fake_borrow.live_sessions > 0 &&
      g_fake_borrow.current_experts < 2) {
    g_fake_borrow.fail_after_probe_shrink = false;
    throw std::bad_alloc();  // probe shrink happened inside time_borrow_passes (scratch sequence is live)
  }
  out->total = g_fake_borrow.total_vram;
  out->weights = g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes;
  if (g_fake_borrow.current_experts == 1) out->weights -= g_fake_borrow.extra_growth;
  out->workspace = g_fake_borrow.base_ws + g_fake_borrow.borrow_ws;
  out->granularity = g_fake_borrow.granularity;
  const uint64_t used = out->weights + out->workspace + g_fake_borrow.live_session_bytes;
  out->free = g_fake_borrow.free_vram > used ? g_fake_borrow.free_vram - used : 0;
  return 0;
}

inline int fake_borrow_seq_size(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  std::memset(out, 0, sizeof(*out));
  const int ctx = l && l->max_ctx > 0 ? l->max_ctx : 2048;
  out->device = g_fake_borrow.seq_bytes_for(ctx);
  out->device_positions = ctx;
  out->host = 0;
  out->strata_from = l && l->method == FLYX_KV_AUTO ? g_fake_borrow.session_switch : INT32_MAX;
  return 0;
}

inline int fake_borrow_seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  if (max_ctx == g_fake_borrow.refuse_seq_rows) return FLYX_ERR_OOM;
  const int rc = g_fake_borrow.cpu->seq_new(m, max_ctx, out);
  if (rc == 0) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    const uint64_t b = g_fake_borrow.seq_bytes_for(max_ctx);
    g_fake_borrow.seq_bytes_map[*out] = b;
    g_fake_borrow.live_session_bytes += b;
    ++g_fake_borrow.live_sessions;
  }
  return rc;
}

inline int fake_borrow_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
  const int ctx = l && l->max_ctx > 0 ? l->max_ctx : 2048;
  const int rc = g_fake_borrow.cpu->seq_new(m, ctx, out);
  if (rc == 0) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    const uint64_t b = g_fake_borrow.seq_bytes_for(ctx);
    g_fake_borrow.seq_bytes_map[*out] = b;
    g_fake_borrow.live_session_bytes += b;
    ++g_fake_borrow.live_sessions;
  }
  return rc;
}

inline void fake_borrow_seq_free(flyx_seq* s) {
  if (s) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (const auto it = g_fake_borrow.seq_bytes_map.find(s); it != g_fake_borrow.seq_bytes_map.end()) {
      g_fake_borrow.live_session_bytes -= std::min(g_fake_borrow.live_session_bytes, it->second);
      g_fake_borrow.seq_bytes_map.erase(it);
    }
    if (g_fake_borrow.live_sessions > 0) --g_fake_borrow.live_sessions;
  }
  g_fake_borrow.cpu->seq_free(s);
}

inline int fake_borrow_lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (prog->phase == FLYX_PHASE_PREFILL) {
      if (prog->max_rows > g_fake_borrow.max_prefill_rows) {
        g_fake_borrow.last_err = "mock: prefill rows exceed max_prefill_rows";
        return -1;
      }
      if (g_fake_borrow.oom_above_rows > 0 && prog->max_rows > g_fake_borrow.oom_above_rows) {
        g_fake_borrow.last_err = "mock: injected OOM for wide borrow plan";
        if (prog->temporary) g_fake_borrow.note_move('x');
        return FLYX_ERR_OOM;
      }
      const bool is_borrow = prog->temporary != 0;
      const uint64_t ws = g_fake_borrow.ws_for(prog->max_rows);
      const uint64_t weights =
          g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes;
      const uint64_t sess = g_fake_borrow.live_session_bytes;
      const uint64_t reserve = plan::device_reserve(g_fake_borrow.total_vram, os::gpu_memory_paged());
      const uint64_t next_ws = is_borrow ? g_fake_borrow.base_ws + g_fake_borrow.borrow_ws + ws : ws;
      if (weights + next_ws + sess + reserve > g_fake_borrow.free_vram) {
        g_fake_borrow.last_err = "mock: OOM lowering prefill plan";
        return FLYX_ERR_OOM;
      }
    }
  }
  if (prog->phase == FLYX_PHASE_PREFILL && prog->temporary && g_fake_borrow.temporary_lower_ms > 0)
    os::sleep_us(int64_t(g_fake_borrow.temporary_lower_ms * 1000));
  const int rc = g_fake_borrow.cpu->lower(m, prog, out);
  if (rc != 0) return rc;
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (prog->phase == FLYX_PHASE_PREFILL) {
    const bool is_borrow = prog->temporary != 0;
    if (is_borrow) {
      g_fake_borrow.borrow_ws += g_fake_borrow.ws_for(prog->max_rows);
      ++g_fake_borrow.borrow_plans_live;
      g_fake_borrow.note_move('l');
    } else if (prog->max_rows > g_fake_borrow.base_prefill_rows) {
      g_fake_borrow.base_prefill_rows = prog->max_rows;
      g_fake_borrow.base_ws = g_fake_borrow.ws_for(prog->max_rows);
    }
    g_fake_borrow.plans[*out] = {prog->max_rows, is_borrow};
  }
  return 0;
}

inline void fake_borrow_plan_free(flyx_plan* p) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (const auto it = g_fake_borrow.plans.find(p); it != g_fake_borrow.plans.end()) {
      if (it->second.second) {
        const uint64_t ws = g_fake_borrow.ws_for(it->second.first);
        g_fake_borrow.borrow_ws -= std::min(g_fake_borrow.borrow_ws, ws);
        if (g_fake_borrow.borrow_plans_live > 0) --g_fake_borrow.borrow_plans_live;
        g_fake_borrow.note_move('f');
      }
      g_fake_borrow.plans.erase(it);
    }
  }
  g_fake_borrow.cpu->plan_free(p);
}

inline int fake_borrow_request_boundary(flyx_seq*, int32_t begin) {
  if (begin == 2 && g_fake_borrow.before_prefill_barrier) g_fake_borrow.before_prefill_barrier();
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (begin == 1) {
    ++g_fake_borrow.requests;
    g_fake_borrow.prefill_quiesced = false;
  } else if (begin == 2) {
    if (g_fake_borrow.requests != 1) return 1;  // not set: another request is open (the CUDA backend's contract)
    g_fake_borrow.prefill_quiesced = true;
    ++g_fake_borrow.boundary2_calls;
  } else {
    if (g_fake_borrow.requests > 0) --g_fake_borrow.requests;
    g_fake_borrow.prefill_quiesced = false;
  }
  return 0;
}

inline int fake_borrow_set_expert_residency(flyx_bmodel*, int32_t experts, flyx_residency_cost* out) {
  // Track D deleted the KeepLentPages scope guard, so nothing sets keeping
  // anymore: fire the shrink hook on every shrink (the test needs a hook
  // inside the borrow while the engine holds the borrow lock).
  if (g_fake_borrow.before_borrow_shrink && experts >= 0 && experts < g_fake_borrow.current_experts)
    g_fake_borrow.before_borrow_shrink();
  if (out) std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  // Enforce the exact CUDA ABI contract: residency moves only at quiescence or request_boundary(2) sole barrier.
  if (g_fake_borrow.requests > 0 && !(g_fake_borrow.requests == 1 && g_fake_borrow.prefill_quiesced)) {
    ++g_fake_borrow.refused_residency_calls;
    return 1;
  }
  if (experts == -1) return 0;
  if (experts < 0 || experts > g_fake_borrow.total_experts) return -1;
  const int diff = std::abs(experts - g_fake_borrow.current_experts);
  const uint64_t bytes = uint64_t(diff) * g_fake_borrow.expert_bytes;
  const bool shrink = experts < g_fake_borrow.current_experts;
  if (diff > 0) g_fake_borrow.note_move(shrink ? 's' : 'g');
  g_fake_borrow.current_experts = experts;
  g_fake_borrow.residency_history.push_back(experts);
  if (out) {
    out->pages = uint32_t(bytes / (2ull << 20));
    out->bytes = bytes;
    // Asymmetric: shrink (borrow) faster than grow (return).
    out->ms = diff > 0 ? (shrink ? 2.0 * diff : 8.0 * diff) : 0.0;
  }
  return 0;
}

inline int fake_borrow_ready(flyx_seq* seq) {
  return g_fake_borrow.on_ready ? g_fake_borrow.on_ready() : g_fake_borrow.cpu->ready(seq);
}

inline int32_t fake_borrow_expert_cold_routes(flyx_bmodel*, int32_t, double*, int32_t) {
  ++g_fake_borrow.route_queries;
  return 0;  // keep the uniform route estimate
}

inline int fake_borrow_replay_head(flyx_plan* plan, flyx_seq* seq, const flyx_gen_params* gen) {
  if (!gen && g_fake_borrow.on_check_replay) g_fake_borrow.on_check_replay(seq);
  return g_fake_borrow.cpu->replay_head(plan, seq, gen);
}

inline int fake_borrow_seq_limits(flyx_seq*, flyx_seq_limits* out) {
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (g_fake_borrow.refuse_seq_limits) return -1;
  out->max_rows = g_fake_borrow.seq_max_rows > 0 ? g_fake_borrow.seq_max_rows : INT32_MAX;
  out->max_snap_lag = INT32_MAX;
  return 0;
}

inline int fake_borrow_prefill(flyx_plan* plan, flyx_seq* seq, const int32_t* tokens, int32_t n, const flyx_gen_params* gen) {
  bool is_borrow = false;
  int call_idx = 0;
  std::function<void(int, bool, int)> cb;
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (g_fake_borrow.seq_max_rows > 0 && n > g_fake_borrow.seq_max_rows) {
      g_fake_borrow.last_err = "prefill chunk size out of range";
      return -1;
    }
    g_fake_borrow.prefill_quiesced = false;
    if (const auto it = g_fake_borrow.plans.find(plan); it != g_fake_borrow.plans.end()) is_borrow = it->second.second;
    call_idx = int(g_fake_borrow.prefill_calls.size());
    g_fake_borrow.prefill_calls.push_back({n, g_fake_borrow.current_experts, is_borrow});
    if (is_borrow) g_fake_borrow.note_move('p');
    cb = g_fake_borrow.on_prefill;
  }
  if (cb) cb(n, is_borrow, call_idx);
  return g_fake_borrow.cpu->prefill(plan, seq, tokens, n, gen);
}

inline int fake_borrow_launch(flyx_plan* plan, flyx_seq* seq, const flyx_gen_params* gen) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    g_fake_borrow.prefill_quiesced = false;
    g_fake_borrow.decode_experts.push_back(g_fake_borrow.current_experts);
  }
  return g_fake_borrow.cpu->launch(plan, seq, gen);
}

inline int fake_borrow_launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                           int32_t n) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    g_fake_borrow.prefill_quiesced = false;
    g_fake_borrow.decode_experts.push_back(g_fake_borrow.current_experts);
  }
  if (g_fake_borrow.cpu->launch_batch) return g_fake_borrow.cpu->launch_batch(plans, seqs, gens, n);
  for (int32_t i = 0; i < n; ++i)
    if (const int rc = g_fake_borrow.cpu->launch(plans[i], seqs[i], gens[i]); rc != 0) return rc;
  return 0;
}

inline int fake_borrow_keep_lent_pages(flyx_bmodel*, int32_t on) {
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  g_fake_borrow.keeping = on != 0;
  return 0;
}

const flyx_backend_api* fake_borrow_entry() { return &g_fake_borrow_api; }

}  // namespace flyx::test::fake_borrow
