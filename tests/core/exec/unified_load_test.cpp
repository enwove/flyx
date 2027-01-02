// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A CUDA-shaped backend with cpu_ref storage, no exact-open ABI and observable failure points.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/os/os.h"
#include "core/plan/hand_plan.h"
#include "core/plan/plans.h"
#include "core/plan/pool_layout.h"
#include "core/resources/core_ledger.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {
const flyx_backend_api* host;
flyx_backend_api probe;
int opens, closes, reserves, publishes;
int fp8_opens;  // of the opens, those asking for FP8 target caches (flyx_open_options::kv_fp8)
// -1: open refuses; -3: open refuses FP8 target caches, with kFp8Refusal (as CUDA refuses a shape its FP8 kernels
// lack: regions/plan.cpp supported); 0..3: the resource plan's phase that refuses.
int reject_phase;
constexpr const char* kFp8Refusal = "an FP8 KV cache needs other query heads per KV head (injected)";
const flyx_model_desc* opened_desc;
const flyx_model_desc* fp8_desc;  // the description the last FP8 open was given
int reads_offered, tickets;
const flyx_backend_api* entry() { return &probe; }

constexpr const char* kUnknownOption = "no_such_option=1";
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool cuda = std::string(argv[1]) == "--cuda";
  EngineOptions o;
  o.backend = cuda ? "cuda" : "cpu_ref";
  o.max_ctx = 512;
  o.speculative = false;
  o.drafter = "none";
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(o, &lib, &host, &device, &err)) {
    check(false, err);
    return test::finish("unified_load");
  }
  // The backend layout and both planner phases must use the same effective KV settings.
  {
    auto e = std::make_unique<Engine>();
    auto opts = o;
    auto verify = [&](const char* method, int mode, int bits, std::optional<bool> forced,
                      int start, int denom, int recent) {
      opts.kv_method = method;
      if (!e->load(cuda ? argv[2] : argv[1], opts, &err)) return check(false, std::string(method) + " load: " + err);
      const auto& sl = e->kv_layout();
      check(sl.method == mode && sl.method_arg == bits && sl.strata_from == start,
            std::string(method) + " session method, precision and switch");
      for (const bool decode : {false, true}) {
        auto work = e->make_unified_work_batch(decode ? 1 : 32, 0, decode);
        check(work.force_kv_indexed == forced && work.kv_draft == (bits != 0) &&
                  work.kv_indexer.has_value() == (bits != 0),
              std::string(method) + " indexer policy");
        if (work.kv_indexer) {
          const auto& idx = *work.kv_indexer;
          check(idx.bits_per_elem == sl.method_arg && idx.select_denom == denom && idx.recent_tokens == recent,
                std::string(method) + " planner prices the configured copy and refinement");
        }
      }
    };
    verify("auto", FLYX_KV_AUTO, 2, std::nullopt, FLYX_STRATA_INHERIT, 16, 0);
    verify("auto:3", FLYX_KV_AUTO, 3, std::nullopt, FLYX_STRATA_INHERIT, 64, 0);
    verify("strata:4", FLYX_KV_STRATA, 4, true, FLYX_STRATA_INHERIT, 64, 0);
    if (cuda) {
      opts.backend_options = "strata_from=256,strata_from=96,strata_denom=8,strata_recent=12";
      verify("auto:4", FLYX_KV_AUTO, 4, true, 96, 8, 12);
      opts.backend_options = "strata_from=96,strata_from=0";
      verify("auto", FLYX_KV_AUTO, 2, true, FLYX_STRATA_AT_ZERO, 16, 0);
      opts.backend_options.clear();
    }
    verify("exact", FLYX_KV_READ_ALL, 0, false, opts.max_ctx, 0, 0);
    opts.draft_trees = opts.draft_trees_given = true;
    verify("auto:4", FLYX_KV_READ_ALL, 0, false, opts.max_ctx, 0, 0);
    opts.kv_method = "strata:4";
    const bool loaded = e->load(cuda ? argv[2] : argv[1], opts, &err);
    check(!loaded && err.find("--draft-trees") != std::string::npos, "reject explicit Strata with draft trees");
  }

  if (cuda) {
    flyx_model_desc desc{};
    {
      flyx_open_options oo{};
      oo.options = kUnknownOption;
      flyx_bmodel* m = nullptr;
      const int rc = host->open(&desc, &oo, &m);
      check(rc != 0 && !m && std::string(host->last_error()).find("unknown option") != std::string::npos,
            "CUDA refuses an unknown option");
      if (m) host->close(m);
    }
    {
      flyx_open_options oo{};
      oo.options = "expert_path=cpu";
      flyx_bmodel* m = nullptr;
      const int rc = host->open(&desc, &oo, &m);
      const std::string why = host->last_error();
      check(rc != 0 && !m && why.find("expert_path takes ") != std::string::npos &&
                why.find("not \"cpu\"") != std::string::npos,
            "CUDA rejects expert_path=cpu: " + why);
      if (m) host->close(m);
    }
    return test::finish("cuda_unified_load");
  }
  probe = *host;
  probe.name = "cuda";
  probe.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
    ++opens;
    opened_desc = desc;
    check(opts && !opts->file_reads, "the skeleton does not consume materialization reads");
    const auto& cores = resources::CoreLedger::process();
    check(opts && opts->cpu_cap && opts->cpu_cap == cores.cap() && *opts->cpu_cap == cores.pools(),
          "open is given the process ledger's CPU cap word");
    check(opts && opts->cpu_brand && cores.brand() == opts->cpu_brand, "open is given the ledger's CPU brand");
    check(opts && opts->cpu_quota_milli == cores.quota_milli(), "open is given the ledger's CPU quota");
    if (opts && opts->kv_format == int32_t(kv_storage::KvFormat::fp8)) ++fp8_opens, fp8_desc = desc;
    if (reject_phase == -1 || (reject_phase == -3 && opts && opts->kv_format == int32_t(kv_storage::KvFormat::fp8)))
      return -1;
    auto copy = *opts;
    copy.options = nullptr;
    return host->open(desc, &copy, out);
  };
  probe.close = [](flyx_bmodel* m) { ++closes; host->close(m); };
  probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size,
                             int32_t* homes, int32_t n) {
    int rc = host->seq_kv_geometry(m, layout, size, homes, n);
    if (!rc) size->kv_cap += 2 * FLYX_MAX_ROWS;
    return rc;
  };
  probe.last_error = []() { return reject_phase == -3 ? kFp8Refusal : "injected plan rejection"; };
  probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
    if (layout) {
      ++reserves;
      check(!layout->file_reads, "only materialization may borrow file reads");
    }
    if (reject_phase == 3) return -1;
    return host->reserve_resources(m, layout);
  };
  probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
    if (layout) {
      ++publishes;
      if (const auto* reads = layout->file_reads) {
        ++reads_offered;
        for (int i = 0; i < opened_desc->n_weights; ++i) {
          const auto* v = opened_desc->weights[i].t;
          if (!v || !v->data || !v->nbytes || v->nbytes > FLYX_FILE_READS_MAX_BYTES) continue;
          const int64_t ticket = reads->begin(reads->ctx, v->data, v->nbytes);
          if (!ticket) continue;
          ++tickets;
          const void* p = reads->wait(reads->ctx, ticket);
          check(!p || !std::memcmp(p, v->data, size_t(v->nbytes)), "read bytes match the mapped tensor");
          reads->end(reads->ctx, ticket);
          break;
        }
      }
    }
    if (reject_phase == 2) return -1;
    return host->place_weights(m, layout);
  };
  probe.enter_prefill = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
    if (reject_phase == 0) return -1;
    return host->enter_prefill(m, plan);
  };
  probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
    if (reject_phase == 1) return -1;
    return host->enter_decode(m, plan);
  };
  register_builtin_backend("unified-probe", entry);
  bool without_tree = false;
  for (const auto path : {argv[1], argv[2]}) {
    auto e = std::make_unique<Engine>();
    err.clear();
    const bool ok = e->load(path, o, &err);
    check(ok && e->bmodel() && e->backend_name() == o.backend && !e->unified_manifest_load(),
          "host materialization through unified load: " + err);
    if (ok && path == argv[2]) without_tree = !e->model().model_tree();
  }

  // The 4096-token fixture has a known per-position footprint. Give two sessions room
  // for exactly 1537 positions each, including the fixed state. No 1K rounding.
  {
    auto e = std::make_unique<Engine>();
    auto automatic = o;
    automatic.max_ctx = 0;
    if (!e->load(argv[1], automatic, &err)) {
      check(false, err);
      return test::finish("unified_load");
    }
    check(e->options().max_ctx == 4096, "an omitted context is capped by the training length");
    auto layout = e->full_session().layout;
    layout.max_ctx = 1537;
    flyx_seq_size size{};
    check(host->seq_size(e->bmodel(), &layout, &size) == 0 && size.host > 0, "host cache has a physical bill");
    automatic.kv_ram = 2 * size.host;
    for (bool explicit_max : {false, true}) {
      auto fitted = std::make_unique<Engine>();
      automatic.ctx_given = automatic.ctx_max = explicit_max;
      const bool ok = fitted->load(argv[1], automatic, &err, 2);
      check(ok && fitted->options().max_ctx == 1537 && fitted->full_session().layout.max_ctx == 1537 &&
                fitted->budget().layout.max_ctx == 1537 && fitted->full_session().size.host == size.host,
            "automatic context fits two sessions at the exact host boundary: " + err);
    }
    auto exact = std::make_unique<Engine>();
    automatic.ctx_max = false;
    automatic.max_ctx = 1538;
    const bool loaded = exact->load(argv[1], automatic, &err, 2);
    check(!loaded && !exact->bmodel() && err.find("--ctx 1538") != std::string::npos,
          "one more token must fail without shrinking: " + err);
    automatic.max_ctx = 5000;
    automatic.kv_ram = 0;
    check(exact->load(argv[1], automatic, &err) && exact->options().max_ctx == 5000,
          "an explicit length can exceed the training length when it fits: " + err);
  }

  o.backend = "unified-probe";
  auto reject = [&](const char* model, EngineOptions options, std::string why) {
    auto e = std::make_unique<Engine>();
    err.clear();
    const bool ok = e->load(model, options, &err);
    check(!ok && !e->bmodel() && err.find(why) != std::string::npos, "expected " + why + ", got " + err);
  };
  if (without_tree) reject(argv[2], o, "ModelTree");
  {
    auto options = o;
    options.backend_options = "expert_profile=auto";
    reject(argv[1], options, "expert_profile");
  }
  {
    auto options = o;
    options.backend = "cpu_ref";
    options.backend_options = kUnknownOption;
    reject(argv[1], options, "unknown option \"" + std::string(kUnknownOption) + "\"");
  }
  const auto publish = probe.place_weights;
  probe.place_weights = nullptr;
  reject(argv[1], o, "resource plan");
  check(opens == 0, "unsupported inputs are refused before backend open");
  probe.place_weights = publish;
  for (const char* name : {"", "all", "dflash2", "mtp"}) {
    auto drafted = o;
    drafted.drafter = name;
    drafted.speculative = true;
    opens = closes = reserves = publishes = fp8_opens = 0;
    reject_phase = -1;
    reject(argv[1], drafted, "injected plan rejection");
    // The default's FP8 caches are a preference: the refused open is asked once more with binary16 ones, of the same
    // description (its drafters too), and refused as well.
    check(opens == 2 && fp8_opens == 1 && fp8_desc == opened_desc && !closes && !reserves && !publishes,
          "open failure cannot replace or drop a drafter");
  }
  for (int phase : {3, 2}) {
    opens = closes = reserves = publishes = 0;
    reject_phase = phase;
    reject(argv[1], o, "injected plan rejection");
    check(opens == 1 && closes == 1, "one skeleton open, one close, no fallback");
    check(reserves == 1 && publishes == (phase == 2 ? 1 : 0), "stop at the failed publish");
  }
  for (const int enabled : {1, -1}) {
    opens = closes = reserves = publishes = reads_offered = tickets = 0;
    reject_phase = 2;
    auto options = o;
    options.load_reads = enabled;
    reject(argv[1], options, "injected plan rejection");
    check(opens == 1 && closes == 1 && publishes == 1, "failed packing cleans up after a single publish");
    check(reads_offered == int(enabled > 0) && tickets == int(enabled > 0),
          "load_reads controls phase-2 reads independently of skeleton open");
  }

  // Post-publish context reconciliation: when live memory tightens during place_weights (e.g., non-pool
  // allocations or OS/WDDM drift after fit_load_context ran), --ctx max must lower max_ctx to fit the
  // frozen steady_decode_budgets_ so shared-KV admission can serve full-context requests, while an
  // explicit --ctx N must fail load instead of starting a server that refuses unbounded requests.
  {
    reject_phase = -2;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kTotalVram = 4096ull * kMiB;
    constexpr uint64_t kInitialFree = 2048ull * kMiB;
    constexpr uint64_t kDropInPublish = 512ull * kMiB;
    static uint64_t s_free_vram = kInitialFree;
    static uint64_t s_drop_vram = 0;
    static uint64_t session_pin = 0, session_target = 0;
    static int memory_reads = 0;
    static double clock_ms = 0.0;
    static auto demand_for = [](const flyx_seq_layout* layout) -> uint64_t {
      if (!layout || layout->max_ctx <= 0) return 0;
      const int64_t eff = layout->demand_end > 0
                              ? std::min<int64_t>(layout->demand_end, layout->max_ctx)
                              : int64_t(layout->max_ctx);
      return uint64_t((eff + 63) / 64) * 32ull * kMiB;
    };

    const auto orig_memory = probe.memory;
    const auto orig_seq_size = probe.seq_size;
    const auto orig_seq_kv_geometry = probe.seq_kv_geometry;
    const auto orig_kv_pool_usage = probe.kv_pool_usage;
    const auto orig_place_weights = probe.place_weights;

    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      ++memory_reads;
      clock_ms += 1.0;
      *out = {};
      out->total = kTotalVram;
      out->free = s_free_vram;
      out->granularity = 2ull * kMiB;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc != 0) return rc;
      out->paged = 1;
      out->device = 0;
      out->unpaged_device = 0;
      out->host = out->pinned = session_pin;
      out->host_mapped = 0;
      out->demand_device = demand_for(layout);
      return 0;
    };
    probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size,
                               int32_t* homes, int32_t n) {
      const int rc = host->seq_kv_geometry(m, layout, size, homes, n);
      if (rc != 0) return rc;
      size->kv_cap += 2 * FLYX_MAX_ROWS;
      size->paged = 1;
      size->device = 0;
      size->unpaged_device = 0;
      size->host = size->pinned = session_pin;
      size->host_mapped = 0;
      size->demand_device = demand_for(layout);
      for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_PAGED;
      return 0;
    };
    probe.kv_pool_usage = [](flyx_bmodel*, uint64_t session, int64_t end, flyx_kv_pool_usage* out) {
      *out = {};
      if (session && end) out->demand_target = session_target;
      return 0;
    };
    probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      if (s_drop_vram && s_free_vram > s_drop_vram) s_free_vram -= s_drop_vram;
      const int rc = host->place_weights(m, layout);
      if (!rc && layout->out_vmm_cost) {
        auto& cost = *layout->out_vmm_cost;
        cost.map_ms_per_granule = cost.access_ms_per_granule = cost.unmap_ms_per_granule = 0.25;
      }
      return rc;
    };

    // Whether the engine's decode budget follows the device's memory now, whenever its next reading is due.
    const auto follows = [](Engine& e) {
      e.take_device_memory();
      return e.device_budget_moved();
    };

    EngineOptions auto_opts = o;
    auto_opts.max_ctx = 0;
    auto_opts.ctx_max = true;
    auto_opts.vram_reserve = 256ull * kMiB;

    // 1. Baseline with no drift: record the pre-drift context that fits.
    s_free_vram = kInitialFree;
    s_drop_vram = 0;
    int baseline_ctx = 0;
    {
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], auto_opts, &err);
      check(ok, "post-publish baseline load: " + err);
      if (ok) {
        baseline_ctx = e->options().max_ctx;
        Engine::KvForecast fc{};
        check(baseline_ctx > 256 && baseline_ctx < 4096, "baseline --ctx max is bounded inside (256, 4096)");
        check(e->fits_shared_kv(baseline_ctx, nullptr, {}, &fc),
              "baseline full context passes fits_shared_kv");
        // Other programs take memory with the context at the most the budget holds: moved, the budget would refuse it.
        s_free_vram -= 512 * kMiB;
        check(!follows(*e), "the budget stays where the context served would not fit the memory left");
        check(e->fits_shared_kv(baseline_ctx, nullptr, {}, &fc), "  and the context is still admitted");
        Session session(e.get());
        check(session.init(&err), "session after a refused shrink: " + err);
        exec::UnifiedExecutionLoop loop;
        loop.bind(e->make_unified_loop_context(session.plan_session_id(), 40), unified_session_binding(*e, session, 0));
        const auto epoch = e->decode_state_epoch();
        const auto prompt = e->make_unified_work_batch(40, 0, false, session.plan_session_id());
        check(loop.prepare_step(prompt).ok && e->decode_state_epoch() == epoch,
              "a prompt does not retry a refused full-context solve before the next poll");
      }
    }

    // The decode budget follows the device's memory while a model is loaded: taken by other programs or given back.
    if (baseline_ctx > 0) {
      s_free_vram = kInitialFree;
      EngineOptions half = auto_opts;
      half.ctx_max = false;
      half.max_ctx = baseline_ctx / 2;
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], half, &err);
      check(ok, "load at half the context: " + err);
      if (ok) {
        Engine::KvForecast fc{};
        // A 1 ms memory reading leaves a deterministic window before the next poll.
        os::ScopedNowMsForTest clock([] { return clock_ms; });
        // The first poll is due immediately after load. A preview must leave it for the first reply.
        s_free_vram -= 512 * kMiB;
        exec::PrefillPreview initial_preview;
        const auto step = Generation::preview_prefill(*e, 40, initial_preview);
        check(step.ok && !e->device_budget_moved(), "preview leaves the decode budget alone: " + step.error);
        s_free_vram += 384 * kMiB;
        memory_reads = 0;
        check(!e->follow_device_memory({}) && memory_reads == 1, "the first reply polls and ignores a small drop");
        s_free_vram -= 512 * kMiB;
        check(follows(*e), "the budget follows what other programs took");
        check(e->fits_shared_kv(half.max_ctx, nullptr, {}, &fc), "  and the context served is still admitted");
        check(e->device_budget_moved(), "  the decode layout bound is of the budget before");
        e->decode_home_solved();
        check(!follows(*e), "  once");
        s_free_vram += 512 * kMiB;
        check(follows(*e), "the budget follows what they gave back");
        e->decode_home_solved();

        // Memory falls between the reply's poll and its prompt. The prompt sees it first. The round must
        // not ask the backend for the pages the prompt just gave up, even on a hit for the old decode layout.
        Session session(e.get());
        check(session.init(&err), "session for a budget change during prefill: " + err);
        const auto id = session.plan_session_id();
        exec::UnifiedExecutionLoop loop;
        auto ctx = e->make_unified_loop_context(id, 40);
        uint64_t quoted = 0;
        ctx.snapshot_state = [&, snapshot = ctx.snapshot_state](const plan::WorkBatch& work) {
          auto state = snapshot(work);
          if (!work.is_decode_round) quoted = state.decode_budgets.value().device_bytes;
          return state;
        };
        loop.bind(ctx, unified_session_binding(*e, session, 0));
        const auto prompt = e->make_unified_work_batch(40, 0, false, id);
        const auto round = e->make_unified_work_batch(1, 40, true, id);
        const auto ceiling = [&] { return loop.plan_request(round).state.budgets.device_bytes; };
        const uint64_t before = ceiling();
        s_free_vram -= 512 * kMiB;
        exec::PrefillPreview preview;
        check(loop.prepare_step(prompt, {}, &preview).ok && ceiling() == before && !e->device_budget_moved(),
              "a preview cannot change the loaded budget");
        memory_reads = 0;
        const auto pass = loop.prepare_step(prompt);
        check(pass.ok, "prompt with less device room: " + pass.error);
        check(memory_reads == 1, "one device reading for the prompt and its return to decode");
        check(quoted == before - 512 * kMiB && ceiling() == quoted && e->device_budget_moved(),
              "the prompt prices the return and the round binds on the same reduced budget");
        static uint64_t published = 0;
        const auto enter = probe.enter_decode;
        probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
          published = plan->device_budget_bytes;
          return host->enter_decode(m, plan);
        };
        const auto decoded = loop.prepare_step(round);
        probe.enter_decode = enter;
        check(decoded.ok && memory_reads == 1, "decode uses the new ceiling without another poll: " + decoded.error);
        check(published == quoted + e->decode_pool_fragment_room() + decoded.plan.lent_graph_bytes,
              "the backend gets the reduced ceiling with the round's own pool and graph room");
        e->decode_home_solved();
        s_free_vram += 512 * kMiB;
        e->unified_planner().generation_decoded(128, 127);
        memory_reads = 0;
        const auto epoch = e->decode_state_epoch();
        check(loop.prepare_step(prompt).ok && ceiling() == before - 512 * kMiB && !e->device_budget_moved(),
              "a prompt leaves new room unused until the first output");
        exec::DecodeGrowth preparation;
        const auto reply = [&](bool shown) {
          return plan::DecodeHome{.budget = 127,
                                  .request = [&] { return loop.plan_request(round); },
                                  .first_output_shown = shown};
        };
        const auto return_to_decode = [&](bool shown) {
          auto home = reply(shown);
          home.prompt.emplace();
          return e->weigh_decode_layouts(std::move(home), &preparation);
        };
        const auto poll = [&](bool shown) {
          return e->poll_decode_memory([&] { return reply(shown); }, preparation, shown);
        };
        check(return_to_decode(false) == plan::MoveTiming::stay && !preparation.check_on_show,
              "when the weights already fit, a buffered first token needs neither a drain nor another quote");
        // Exercise the pending check a profitable prompt quote would have requested.
        preparation.check_on_show = true;
        check(!poll(false) && preparation.check_on_show && memory_reads == 1 && e->decode_state_epoch() == epoch,
              "wait for the first visible output without another memory reading");
        check(!poll(true) && !preparation.check_on_show && memory_reads == 2 &&
                  ceiling() == before - 512 * kMiB && e->decode_state_epoch() == epoch,
              "recheck once but keep the bound state when the weights already fit");
        check(!poll(true) && memory_reads == 2, "later rounds do not repeat the first-output check");
        return_to_decode(true);
        check(memory_reads == 2, "no repeated reading without another growth observation");
        check(loop.prepare_step(prompt).ok, "the prompt sees the room again");
        clock_ms += 1000;
        check(return_to_decode(false) == plan::MoveTiming::stay && !preparation.check_on_show,
              "the scheduled poll can already make this check");
        const auto last_token = [&] {
          return plan::DecodeHome{.budget = 1, .request = [&] { return loop.plan_request(round); }};
        };
        memory_reads = 0;
        check(!e->poll_decode_memory(last_token, preparation) && ceiling() == before - 512 * kMiB && memory_reads == 1,
              "a due poll cannot buy an unprofitable move during a reply");
        check(!e->poll_decode_memory(last_token, preparation) && memory_reads == 1,
              "a declined poll still pays for its reading");
        check(!e->follow_device_memory({}) && ceiling() == before - 512 * kMiB && memory_reads == 2,
              "admission must not spend the growth the previous reply declined");
        clock_ms += 1001;
        check(!e->follow_device_memory({}) && ceiling() == before - 512 * kMiB && memory_reads == 3,
              "time alone does not pay for growth at the next scheduled admission");
        check(follows(*e) && ceiling() == before, "a forced refresh returns to the original ceiling");
        e->decode_home_solved();
        s_free_vram -= 512 * kMiB;
        clock_ms += 1001;
        check(e->poll_decode_memory(last_token, preparation) && ceiling() == before - 512 * kMiB,
              "even the last token follows a drop");
        e->decode_home_solved();
        s_free_vram += 512 * kMiB;
        clock_ms += 1001;
        const auto buffered = [&] {
          auto home = last_token();
          home.first_output_shown = false;
          home.request = {};
          return home;
        };
        check(!e->poll_decode_memory(buffered, preparation), "do not even quote a move before first output");
        s_free_vram -= 512 * kMiB;
        memory_reads = 0;
        check(!e->follow_device_memory({}) && ceiling() == before - 512 * kMiB && memory_reads == 1,
              "admission never spends room that went away after a deferred poll");
        check(!e->follow_device_memory({}) && memory_reads == 1, "the reading consumed the hint");
        s_free_vram += 512 * kMiB;
        check(follows(*e) && ceiling() == before, "the ceiling recovers after the last token");
        e->decode_home_solved();
        s_free_vram += 512 * kMiB;
        check(loop.prepare_step(prompt).ok, "another prompt sees room");
        preparation.check_on_show = true;
        s_free_vram -= 1024 * kMiB;
        check(poll(true) && !preparation.check_on_show && ceiling() == before - 512 * kMiB,
              "a drop before the first visible round supersedes the prompt's growth observation");
        e->decode_home_solved();
        s_free_vram += 512 * kMiB;
        check(follows(*e) && ceiling() == before, "a poll restores the ceiling after a late drop");
        e->decode_home_solved();

        s_free_vram += 512 * kMiB;
        e->set_running_kv_check([] { return false; });
        check(!follows(*e), "a refused increase keeps the lower ceiling");
        e->set_running_kv_check({});
        const auto refused = e->decode_state_epoch();
        check(loop.prepare_step(prompt).ok && !e->device_budget_moved() && e->decode_state_epoch() == refused,
              "a prompt does not retry a refused increase");
        s_free_vram -= 1024 * kMiB;
        check(loop.prepare_step(prompt).ok && e->device_budget_moved() && ceiling() == before - 512 * kMiB,
              "a refused increase cannot mask a subsequent drop");
        e->decode_home_solved();
        s_free_vram += 512 * kMiB;
        check(follows(*e) && ceiling() == before, "a poll can restore the budget again after the drop");
        e->decode_home_solved();

        // One physical page to learn the cost, then only what the oldest round can hide.
        {
          constexpr uint64_t g = 2 * kMiB;
          static uint64_t end = 0, stepped = 0;
          static int trims = 0;
          const auto original = probe.prepare_decode_growth;
          probe.prepare_decode_growth = [](flyx_bmodel*, uint64_t target, uint64_t limit, uint64_t step,
                                            uint64_t* ready) {
            if (!target) {
              ++trims;
              check(limit == 0 && step >= end, "return the new pages within the first round's allowance");
              end = 0;
            } else {
              if (target > limit) return 1;
              stepped = step;
              end += step;
              clock_ms += double(step / g) * 2.0;
            }
            *ready = end;
            return 0;
          };
          e->generation_began();
          const auto advance = [&](double slack) { return e->prepare_growth(preparation, clock_ms + slack); };
          // The memory reading takes 1 ms. Six new pages take 1.5 ms to unmap, even when
          // the first page alone takes just 0.5 ms to prepare.
          preparation = {.target = 6 * g, .limit = before};
          check(advance(2) == 0 && !preparation.active() && !end && !trims,
                "decline the entire tail before mapping if cancellation would exceed one round");
          preparation = {.target = 6 * g, .limit = before};
          check(advance(1) == 0 && !stepped, "the live memory check can use up the round");
          check(advance(11) == 0 && stepped == g && !preparation.complete(), "sample a single page");
          const uint64_t allowance = preparation.rollback_bytes;
          check(allowance == 40 * g, "one round pays for all new pages at the measured return price");
          const int reads = memory_reads;
          check(advance(1) == 0 && end == g && memory_reads == reads,
                "do not read memory when even a single measured page cannot fit");
          check(advance(6) == 0 && stepped == 2 * g && end == 3 * g, "a slow page cuts the next step");
          check(advance(20) == 0 && stepped == 3 * g && preparation.complete(), "stop at the compact target");
          check(preparation.rollback_bytes == allowance, "later rounds cannot extend the cancellation allowance");
          check(!e->poll_decode_memory(last_token, preparation) && trims == 1 && !preparation.active(),
                "completion rechecks live memory before publishing and returns idle pages if the room is gone");
          preparation = {.target = 6 * g, .limit = before};
          check(advance(10) == 0 && end == g, "a new preparation starts without the old pages");
          s_free_vram -= 512 * kMiB;
          check(advance(10) == 0 && !preparation.active() && trims == 2, "a drop interrupts the next step");
          check(e->poll_decode_memory(last_token, preparation) && ceiling() == before - 512 * kMiB,
                "a drop during preparation triggers an immediate poll");
          e->decode_home_solved();
          s_free_vram += 512 * kMiB;
          check(follows(*e), "restore the budget after the interrupted preparation");
          e->decode_home_solved();
          preparation = {.target = 6 * g, .limit = before};
          check(advance(10) == 0 && end == g, "another partial preparation");
          e->generation_began();
          check(advance(10) == 0 && trims == 3 && !preparation.active(), "another request takes precedence");
          e->generation_ended();
          e->generation_ended();
          preparation = {.target = 6 * g, .limit = before};
          preparation.begin(e->plan_allocator().epoch(), 6 * g, 0.1, {.granule_bytes = g,
                                                                   .unmap_ms_per_granule = 0.05,
                                                                   .create_release_ms_per_granule = 0.2});
          check(preparation.pool_limit(before) == 6 * g, "existing idle pages fit even with no new handles allowed");
          preparation.ready = 6 * g;
          e->cancel_growth(preparation);
          check(trims == 3, "cancel does not trim pages that were already idle");
          preparation = {.epoch = e->plan_allocator().epoch() + 1, .target = 6 * g, .rollback_bytes = g, .ready = g};
          e->cancel_growth(preparation);
          check(trims == 3 && !preparation.active(), "do not trim a new binding to the old limit");
          probe.prepare_decode_growth = original;
        }

        // The same change between two passes, after the planner chose the split. Only the actual bind
        // can change the budget, even if compilation of the second pass sees the smaller reading.
        auto split = prompt;
        split.prefill_passes = plan::PrefillPassInputs{.end = 40, .explicit_chunk = 24};
        s_free_vram -= 128 * kMiB;
        const auto first = loop.prepare_step(split);
        check(first.ok && first.passes && first.passes->passes() == 2 && ceiling() == before,
              "the first pass ignores small changes in free memory: " + first.error);
        if (first.passes && first.passes->passes() == 2) {
          plan::PrefillPassCursor cursor{first.passes->first().end(), 1};
          plan::PrefillPass pass2;
          check(first.passes->next(&cursor, &pass2), "the split covers the rest of the prompt");
          const auto work = e->make_unified_work_batch(pass2.rows, pass2.pos, false, id);
          s_free_vram -= 384 * kMiB;
          {
            auto ahead = loop.compile_prefill_pass_ahead(work, first.plan, pass2, *first.passes);
            check(!e->plan_allocator().ahead_joined(), "the narrower tail starts its own compilation");
            check(!e->device_budget_moved() && ceiling() == before, "compiling a pass cannot move the budget");
          }
          memory_reads = 0;
          const auto second = loop.prepare_prefill_pass(work, first.plan, pass2, *first.passes);
          check(second.ok && memory_reads == 1 && ceiling() == before - 512 * kMiB,
                "a later pass follows a drop with its own single reading: " + second.error);
        }
      }
    }

    // The live reading already accounts for sessions opened beyond the one committed at load.
    if (baseline_ctx > 0) {
      const auto host_pinned = probe.host_pinned;
      static uint64_t used = 0;
      session_pin = 64 * kMiB;
      probe.host_pinned = [](uint64_t* usage, uint64_t* cap) {
        *usage = used;
        *cap = 1024 * kMiB;
        return 0;
      };
      os::ScopedHostMemoryForTest memory([] {
        os::HostMemory hm{};
        hm.total = hm.host_total = 8192 * kMiB;
        hm.available = hm.host_available = 4096 * kMiB - used;
        return hm;
      });
      s_free_vram = kInitialFree;
      EngineOptions opts = auto_opts;
      opts.ctx_max = false;
      opts.max_ctx = baseline_ctx * 3 / 8;
      opts.ram_reserve = 0;
      opts.host_reserved = 0;
      const auto verify = [&] {
        auto e = std::make_unique<Engine>();
        err.clear();
        const bool ok = e->load(argv[1], opts, &err, /*session_limit=*/0);
        check(ok, "load for an extra session: " + err);
        if (!ok) return;
        Session a(e.get()), b(e.get());
        const bool both = a.init(&err) && b.init(&err);
        check(both, "open a session past the committed one: " + err);
        if (!both) return;
        used = 2 * session_pin;
        const auto id = a.plan_session_id();
        exec::UnifiedExecutionLoop loop;
        loop.bind(e->make_unified_loop_context(id, 40), unified_session_binding(*e, a, 0));
        const auto round = e->make_unified_work_batch(1, 40, true, id);
        const auto before = loop.plan_request(round).state.budgets;
        s_free_vram -= 512 * kMiB;
        const auto pass = loop.prepare_step(e->make_unified_work_batch(40, 0, false, id));
        const auto after = loop.plan_request(round).state.budgets;
        check(pass.ok && e->device_budget_moved(), "shrink with an extra session: " + pass.error);
        check(before.pinned_bytes == 1024 * kMiB - used && after.pinned_bytes == before.pinned_bytes,
              "the extra session's pinned memory is charged once across a move");
        check(after.ram_bytes == before.ram_bytes, "the extra session's RAM is charged once across a move");

        // Both requests were admitted before either mapped any K/V. One full context still fits after
        // the drop but the two requests together would not.
        e->decode_home_solved();
        s_free_vram = kInitialFree;
        check(follows(*e), "restore the budget before admitting both requests");
        e->decode_home_solved();
        Engine::KvForecast first, next;
        check(e->fits_shared_kv(opts.max_ctx, nullptr, {}, &first), "admit the first long request");
        first.session_id = id;
        session_target = first.demand_device;
        const auto together = [&] { return e->fits_shared_kv(opts.max_ctx, &b, {first}, &next, &b.plan()); };
        check(together(), "admit the second long request beside the first");
        e->set_running_kv_check(together);
        s_free_vram -= before.device_bytes * 2 / 5;
        const auto prompt = loop.prepare_step(e->make_unified_work_batch(40, 0, false, id));
        check(prompt.ok && together() && !e->device_budget_moved(), "a move must preserve both admissions");
        e->set_running_kv_check({});
        check(follows(*e) && !together(), "the same drop fits one request when the other ends");
      };
      verify();
      probe.host_pinned = host_pinned;
      session_pin = session_target = 0;
    }

    // 2. --ctx max with 512 MiB drop during place_weights: must reconcile down and pass fits_shared_kv.
    s_free_vram = kInitialFree;
    s_drop_vram = kDropInPublish;
    {
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], auto_opts, &err);
      check(ok, "post-publish --ctx max reconciles after budget drop: " + err);
      if (ok) {
        const int adjusted = e->options().max_ctx;
        Engine::KvForecast fc{};
        check(adjusted > 0 && adjusted < baseline_ctx,
              "post-publish --ctx max lowers max_ctx below pre-publish selection");
        check(e->full_session().layout.max_ctx == adjusted && e->budget().layout.max_ctx == adjusted,
              "adjusted max_ctx stays synchronized across full_session and budget layouts");
        check(e->budget().ctx_limit == plan::CtxLimit::kGpu,
              "post-publish GPU shortfall records kGpu ctx_limit");
        check(e->fits_shared_kv(adjusted, nullptr, {}, &fc),
              "adjusted max_ctx passes fits_shared_kv for at least one full-context session");
        check(!e->fits_shared_kv(adjusted + 1, nullptr, {}, &fc),
              "adjusted max_ctx sits at the exact post-publish boundary");
      }
    }

    // 3. Explicit --ctx N (at baseline_ctx) with 512 MiB drop during place_weights: must fail load cleanly.
    if (baseline_ctx > 0) {
      s_free_vram = kInitialFree;
      s_drop_vram = kDropInPublish;
      EngineOptions fixed_opts = auto_opts;
      fixed_opts.ctx_max = false;
      fixed_opts.ctx_given = true;
      fixed_opts.max_ctx = baseline_ctx;
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], fixed_opts, &err);
      check(!ok && !e->bmodel() &&
                err.find("--ctx " + std::to_string(baseline_ctx)) != std::string::npos &&
                err.find("after loading weights") != std::string::npos,
            "explicit --ctx fails load when post-publish steady budgets cannot admit it: " + err);
    }

    // 4. Host RAM drift during place_weights (--ctx max): weights + KV spill to host and available RAM drops
    //    inside place_weights, mirroring a host-RAM-bound Windows load where --ctx max must lower post-publish.
    {
      static uint64_t s_host_avail = 0;
      static uint64_t s_drop_host = 0;
      static bool s_zero_demand = false;
      const auto orig_reserve = probe.reserve_resources;
      const auto prev_seq_size = probe.seq_size;
      const auto prev_seq_kv_geom = probe.seq_kv_geometry;
      const auto prev_place = probe.place_weights;

      probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
        const int rc = host->seq_size(m, layout, out);
        if (rc != 0) return rc;
        out->paged = 1;
        out->device = out->unpaged_device = out->host = out->pinned = out->host_mapped = 0;
        out->demand_device = s_zero_demand ? 0 : demand_for(layout);
        return 0;
      };
      probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size,
                                 int32_t* homes, int32_t n) {
        const int rc = host->seq_kv_geometry(m, layout, size, homes, n);
        if (rc != 0) return rc;
        size->kv_cap += 2 * FLYX_MAX_ROWS;
        size->paged = 1;
        size->device = size->unpaged_device = size->host = size->pinned = size->host_mapped = 0;
        size->demand_device = s_zero_demand ? 0 : demand_for(layout);
        for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_PAGED;
        return 0;
      };
      static auto fill_small_vmm = [](const flyx_res_layout* layout) {
        if (layout && layout->out_vmm_cost) {
          layout->out_vmm_cost->granule_bytes = 4096;
          layout->out_vmm_cost->map_ms_per_granule = 0.001;
          layout->out_vmm_cost->unmap_ms_per_granule = 0.001;
          layout->out_vmm_cost->access_ms_per_granule = 0.001;
        }
      };
      probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
        const int rc = host->reserve_resources(m, layout);
        if (rc == 0) fill_small_vmm(layout);
        return rc;
      };
      probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
        if (s_drop_host && s_host_avail > s_drop_host) s_host_avail -= s_drop_host;
        const int rc = host->place_weights(m, layout);
        if (rc == 0) fill_small_vmm(layout);
        return rc;
      };

      s_zero_demand = true;
      const uint64_t pad = plan::steady_headroom_pad(256ull * kMiB, os::gpu_memory_paged(), /*asked=*/true);
      // Keep device room below all-weights + 4K KV so strata:2 keeps kv_exact on host RAM.
      s_free_vram = 256ull * kMiB + pad + 1024ull * 1024;
      s_drop_vram = 0;

      os::ScopedHostMemoryForTest mock_host([]() {
        os::HostMemory hm{};
        hm.total = hm.host_total = 4096ull * kMiB;
        hm.available = hm.host_available = s_host_avail;
        return hm;
      });

      EngineOptions host_opts = auto_opts;
      host_opts.kv_method = "strata:2";
      host_opts.ram_reserve = 0;
      host_opts.host_reserved = 0;

      // Measure host KV + offloaded weight footprint at full 4096 context via fits_shared_kv.
      s_host_avail = 1024ull * kMiB;
      s_drop_host = 0;
      uint64_t full_ram_need = 0;
      {
        auto e = std::make_unique<Engine>();
        err.clear();
        const bool ok = e->load(argv[1], host_opts, &err);
        check(ok, "host-drift probe load: " + err);
        if (ok) {
          Engine::KvForecast fc{};
          const bool fits = e->fits_shared_kv(e->options().max_ctx, nullptr, {}, &fc);
          check(fits, "host-drift probe full context fits");
          if (fits) full_ram_need = fc.pages.ram_bytes;
        }
      }
      check(full_ram_need > 64 * 1024, "host-drift probe spills KV to host RAM");
      if (full_ram_need > 64 * 1024) {
        // Measure total host RAM needed at 1 token (offloaded weights floor) so start_ram sits cleanly
        // between weights-only and weights + full KV without hardcoding tiny.flyx's weight size.
        uint64_t lo_ram = 0, hi_ram = 16ull * kMiB;
        EngineOptions min_opts = host_opts;
        min_opts.ctx_max = false;
        min_opts.ctx_given = true;
        min_opts.max_ctx = 1;
        while (hi_ram - lo_ram > 16 * 1024) {
          const uint64_t mid_ram = lo_ram + (hi_ram - lo_ram) / 2;
          s_host_avail = mid_ram;
          s_drop_host = 0;
          auto e = std::make_unique<Engine>();
          std::string probe_err;
          if (e->load(argv[1], min_opts, &probe_err)) hi_ram = mid_ram;
          else lo_ram = mid_ram;
        }
        const uint64_t start_ram = hi_ram + (full_ram_need * 3) / 4;
        const uint64_t drop_ram = full_ram_need / 3;
        s_host_avail = start_ram;
        s_drop_host = 0;
        int host_before = 0;
        {
          auto e = std::make_unique<Engine>();
          err.clear();
          const bool ok = e->load(argv[1], host_opts, &err);
          check(ok, "host-drift baseline load: " + err);
          if (ok) host_before = e->options().max_ctx;
        }
        s_host_avail = start_ram;
        s_drop_host = drop_ram;
        {
          auto e = std::make_unique<Engine>();
          err.clear();
          const bool ok = e->load(argv[1], host_opts, &err);
          check(ok, "post-publish --ctx max reconciles after host RAM drop: " + err);
          if (ok) {
            const int adjusted = e->options().max_ctx;
            Engine::KvForecast fc{};
            check(adjusted > 0 && adjusted < host_before,
                  "host RAM drop lowers --ctx max below pre-publish selection");
            check(e->budget().ctx_limit == plan::CtxLimit::kHost,
                  "post-publish host RAM shortfall records kHost ctx_limit");
            check(e->fits_shared_kv(adjusted, nullptr, {}, &fc),
                  "host-RAM-adjusted max_ctx passes fits_shared_kv");
            check(!e->fits_shared_kv(adjusted + 1, nullptr, {}, &fc),
                  "host-RAM-adjusted max_ctx sits at the exact post-publish boundary");
          }
        }
      }

      s_zero_demand = false;
      probe.reserve_resources = orig_reserve;
      probe.seq_size = prev_seq_size;
      probe.seq_kv_geometry = prev_seq_kv_geom;
      probe.place_weights = prev_place;
    }

    probe.memory = orig_memory;
    probe.seq_size = orig_seq_size;
    probe.seq_kv_geometry = orig_seq_kv_geometry;
    probe.kv_pool_usage = orig_kv_pool_usage;
    probe.place_weights = orig_place_weights;
  }

  // The first decode publish may enable scratch every session then holds (the cold experts' gather), which its layout
  // was solved without.  Sessions that no longer fit beside it: the layout is solved and published once more with their
  // new bills, and only a load that still leaves them short is refused.  Sessions that fit: one publish.
  {
    reject_phase = -2;
    constexpr uint64_t kMiB = 1ull << 20;
    static int s_decodes = 0;
    static uint64_t s_scratch = 0;       // a session's, from the first decode publish on
    static uint64_t s_free_again = 0;    // free memory once a second publish shrank the pool
    const auto orig_memory = probe.memory;
    const auto orig_seq_size = probe.seq_size;
    const auto orig_enter_decode = probe.enter_decode;
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = 4096ull * kMiB;
      out->free = s_decodes == 0 ? 2048ull * kMiB : s_decodes == 1 ? 1024ull * kMiB : s_free_again;
      out->granularity = 2ull * kMiB;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc != 0) return rc;
      out->device = out->unpaged_device = (s_decodes ? s_scratch : 0) + 64ull * kMiB;
      return 0;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      const int rc = host->enter_decode(m, plan);
      if (rc == 0) ++s_decodes;
      return rc;
    };
    EngineOptions opts = o;
    opts.vram_reserve = 512ull * kMiB;
    struct Case {
      const char* what;
      uint64_t scratch, free_again;
      bool loads;
      int decodes;
    };
    for (const Case& c : {Case{"scratch that fits", 128ull * kMiB, 0, true, 1},
                          Case{"scratch past the room, given by a smaller pool", 768ull * kMiB, 1792ull * kMiB, true, 2},
                          Case{"scratch past the room, not given", 768ull * kMiB, 1024ull * kMiB, false, 2}}) {
      s_decodes = 0;
      s_scratch = c.scratch;
      s_free_again = c.free_again;
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], opts, &err);
      check(ok == c.loads && s_decodes == c.decodes,
            std::string(c.what) + ": loads " + std::to_string(ok) + " after " + std::to_string(s_decodes) +
                " decode publishes " + err);
      if (!c.loads)
        check(err.find("too little GPU memory") != std::string::npos, "the refusal names the sessions' room: " + err);
      if (ok) {
        check(e->budget().session_bytes >= c.scratch, "the budget holds the sessions with their scratch");
        check(e->plan_allocator().decode_pool_fragment_bytes() == e->decode_pool_fragment_room(),
              std::string(c.what) + ": PlanAllocator fragment room stays synced after publish");
        check(!e->round_ms().empty() && e->round_ms()[0] > 0.0,
              std::string(c.what) + ": round cost priors populated after publish");
        // Verify PlanAllocator::other_phase_off_gpu_keys() carries no stale entries from pass 1: every resident
        // object in the final published decode layout must not be marked off-GPU for decode.
        const auto& off = e->plan_allocator().other_phase_off_gpu_keys();
        const auto& res = e->plan_allocator().last_decode_resident_keys();
        bool overlap = false;
        for (uint64_t k : res)
          if (off.count(k) != 0) overlap = true;
        check(!overlap, std::string(c.what) + ": final resident keys are disjoint from other_phase_off_gpu_keys");
      }
    }
    // Also verify PlanAllocator::set_other_phase_off_gpu_keys clears stale pass-1 entries on replacement.
    {
      exec::PlanAllocator pa;
      pa.seed_session_keys({101}, {201, 202});
      const uint64_t v1 = pa.inputs_version();
      pa.set_other_phase_off_gpu_keys({202, 203});
      check(pa.other_phase_off_gpu_keys().size() == 2 && pa.other_phase_off_gpu_keys().count(201) == 0 &&
                pa.other_phase_off_gpu_keys().count(202) == 1 && pa.other_phase_off_gpu_keys().count(203) == 1 &&
                pa.inputs_version() > v1,
            "PlanAllocator::set_other_phase_off_gpu_keys drops stale pass-1 keys and bumps inputs_version");
    }
    probe.memory = orig_memory;
    probe.seq_size = orig_seq_size;
    probe.enter_decode = orig_enter_decode;
  }

  // A backend that gives the load's decode layout an expert cache (flyx_backend_api::expert_cache_layers): the load's
  // publish learns its live layers, as a session's does, so the rounds' priors (seed_unified_round_costs) and the
  // first rounds price and learn the cache before any session publishes.
  {
    reject_phase = -2;
    const auto orig_stats = probe.expert_cache_stats;
    const auto orig_layers = probe.expert_cache_layers;
    probe.expert_cache_stats = [](flyx_bmodel*, flyx_expert_cache_stats* out) {
      *out = {};
      out->enabled = 1;
      return 0;
    };
    probe.expert_cache_layers = [](flyx_bmodel*, flyx_expert_cache_layer* out, uint32_t capacity, uint32_t* n) {
      *n = 1;
      if (capacity > 0) out[0] = {0, 1};
      return 0;
    };
    auto e = std::make_unique<Engine>();
    err.clear();
    const bool ok = e->load(argv[1], o, &err);
    check(ok, "load with a live expert cache: " + err);
    if (ok)
      check(e->plan_allocator().expert_cache_live_layers() == std::vector<int>{0},
            "the load's decode publish learns the layers its expert cache is live on");
    probe.expert_cache_stats = orig_stats;
    probe.expert_cache_layers = orig_layers;
  }

  // Drafter "none" string-comparison fix (not pointer equality) and cached WorkBatch flags:
  // Even when model_->drafters() > 0 and drafter round plans exist, drafter() == "none" / opt.drafter == "none"
  // must yield speculation == false and round_width == 0.
  {
    auto e = std::make_unique<Engine>();
    EngineOptions mtp_opts = o;
    mtp_opts.backend = "cpu_ref";
    mtp_opts.speculative = true;
    mtp_opts.drafter = "mtp";
    mtp_opts.width = 3;
    mtp_opts.backend_options.clear();
    err.clear();
    const bool loaded = e->load(argv[1], mtp_opts, &err);
    check(loaded, "load tiny model with MTP drafter: " + err);
    if (loaded) {
      Session s(e.get());
      check(s.init(&err), "session init for drafter check: " + err);
      check(e->model().drafters() > 0, "tiny model exposes MTP drafter");
      check(e->has_drafter(), "has_drafter() true when MTP active");
      const plan::WorkBatch wb_on = e->make_unified_work_batch(1, 0, true, s.plan_session_id());
      const interfaces::SessionBinding sb_on = unified_session_binding(*e, s, 0);
      check(wb_on.speculation && wb_on.round_width == 3 && wb_on.draft_share == 1.0 && sb_on.speculation,
            "active drafter enables speculation and round_width, its rounds drafting");
      check(wb_on.allow_host_compute && !wb_on.force_host_compute,
            "default backend_options sets allow_host_compute=true, force_host_compute=false");

      // Override drafter to "none" while model_->drafters() > 0 (pointer != literal "none"):
      // the buggy pointer comparison `drafter() == "none"` / `!= "none"` would fail every check below.
      e->set_drafter_for_test("none", "none");
      check(e->model().drafters() > 0, "model_->drafters() remains > 0 during drafter==none check");
      check(!e->has_drafter(), "has_drafter() false when drafter==none with model_->drafters() > 0");
      const plan::WorkBatch wb_off = e->make_unified_work_batch(1, 0, true, s.plan_session_id());
      const interfaces::SessionBinding sb_off = unified_session_binding(*e, s, 0);
      check(!wb_off.speculation && wb_off.round_width == 0 && wb_off.draft_share == 0.0 && !sb_off.speculation,
            "drafter==none yields speculation==false, round_width==0 and draft_share==0 despite drafters() > 0");
    }

    // Auto width (-1) uses expected_round_rows - 1 (never hardcoded <= 4): check both Engine auto width and a
    // DFlash2-shaped drafter ({3, 7, 15} widths / {3, 7, 11, 15} adaptive checkpoints -> round_width 7 > 4).
    {
      auto e_auto = std::make_unique<Engine>();
      EngineOptions auto_opts = o;
      auto_opts.backend = "cpu_ref";
      auto_opts.speculative = true;
      auto_opts.drafter = "mtp";
      auto_opts.width = -1;
      auto_opts.backend_options.clear();
      err.clear();
      check(e_auto->load(argv[1], auto_opts, &err), "load tiny model with auto width: " + err);
      const int exp_w = std::max(
          0, plan::expected_round_rows(e_auto->model(), true, -1, auto_opts.adaptive, auto_opts.draft_trees) - 1);
      const plan::WorkBatch wb_auto = e_auto->make_unified_work_batch(1, 0, true, 0);
      check(wb_auto.speculation && wb_auto.round_width == exp_w && wb_auto.draft_share == 1.0,
            "auto decode round_width matches expected_round_rows - 1, its rounds drafting");

      struct DFlash2StubModel final : interfaces::Model {
        flyx_model_desc d{};
        bool seq = false;
        std::vector<int> cps;
        const flyx_model_desc& desc() const override { return d; }
        int drafters() const override { return 1; }
        const char* drafter_name(int) const override { return seq ? "mtp" : "dflash2"; }
        const char* drafter() const override { return seq ? "mtp" : "dflash2"; }
        std::vector<int> draft_widths(int) const override { return {3, 7, 15}; }
        std::vector<int> adaptive_checkpoints(int) const override { return cps; }
        bool drafts_sequentially(int) const override { return seq; }
        int block_drafts(int) const override { return 15; }
        int trained_ctx() const override { return 16384; }
        kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::fp8; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      } dense_df, moe_df, seq_stub;
      // Dense model + DFlash2: empty adaptive_checkpoints() -> full block width 15 under both adaptive=true and false.
      // Sparse MoE + adaptive DFlash2: adaptive_checkpoints()={0,1,2,3,5,7,15} -> median checkpoint 3 when
      // adaptive=true, full block width 15 when adaptive=false.
      moe_df.cps = {0, 1, 2, 3, 5, 7, 15};
      seq_stub.seq = true;
      seq_stub.cps = {3, 7, 11, 15};
      const int dense_ad = plan::expected_round_rows(dense_df, true, -1, true, false) - 1;
      const int dense_no_ad = plan::expected_round_rows(dense_df, true, -1, false, false) - 1;
      const int dense_plain = plan::expected_round_rows(dense_df, false, -1, true, false) - 1;
      const int moe_ad = plan::expected_round_rows(moe_df, true, -1, true, false) - 1;
      const int moe_no_ad = plan::expected_round_rows(moe_df, true, -1, false, false) - 1;
      const int seq_ad = plan::expected_round_rows(seq_stub, true, -1, true, false) - 1;
      check(dense_ad == 15 && dense_no_ad == 15 && dense_plain == 0 && moe_ad == 3 && moe_no_ad == 15 && seq_ad == 7,
            "DFlash2 dense yields full block width 15, adaptive sparse MoE yields median checkpoint 3 (15 non-adaptive), "
            "sequential yields median 7, plain 0");
      // Two drafters, a block drafter and one that drafts a step at a time: the round is as wide as the block, and the
      // sequential drafter's steps are its own drafts (Engine's WorkBatch::draft_steps), never the block's.
      struct BothStubModel final : interfaces::Model {
        flyx_model_desc d{};
        const flyx_model_desc& desc() const override { return d; }
        int drafters() const override { return 2; }
        const char* drafter_name(int i) const override { return i ? "mtp" : "dflash2"; }
        const char* drafter() const override { return "all"; }
        std::vector<int> draft_widths(int i) const override {
          return i ? std::vector<int>{1, 3, 5} : std::vector<int>{3, 7, 15};
        }
        bool drafts_sequentially(int i) const override { return i == 1; }
        int block_drafts(int i) const override { return i ? 0 : 15; }
        int trained_ctx() const override { return 16384; }
        kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::fp8; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      } both;
      check(plan::expected_round_rows(both, true, -1, true, false) == 16 &&
                plan::expected_draft_rows(both, 0, true, -1, true, false) == 15 &&
                plan::expected_draft_rows(both, 1, true, -1, true, false) == 3 &&
                plan::expected_draft_rows(both, 1, false, -1, true, false) == 0,
            "two drafters: a round of 16 rows, the block drafter's 15 drafts, the sequential drafter's own 3");
    }

    // Real load with opt.drafter = "none" and cached expert_path option parsing on unified-probe.
    EngineOptions mapped_opts = o;
    mapped_opts.backend = "unified-probe";
    mapped_opts.speculative = true;
    mapped_opts.drafter = "none";
    mapped_opts.backend_options = "expert_path=mapped";
    check(e->load(argv[1], mapped_opts, &err), "load tiny model with opt.drafter=none, expert_path=mapped: " + err);
    const plan::WorkBatch wb_mapped = e->make_unified_work_batch(1, 0, true, 0);
    check(!e->has_drafter() && !wb_mapped.speculation && wb_mapped.round_width == 0 && wb_mapped.draft_share == 0.0,
          "real load with opt.drafter=none yields speculation==false, round_width==0 and draft_share==0");
    check(!wb_mapped.allow_host_compute && !wb_mapped.force_host_compute,
          "cached expert_path=mapped sets allow_host_compute=false, force_host_compute=false");

    EngineOptions hybrid_opts = mapped_opts;
    hybrid_opts.backend_options = "expert_path=hybrid";
    check(e->load(argv[1], hybrid_opts, &err), "load tiny model with expert_path=hybrid: " + err);
    const plan::WorkBatch wb_hybrid = e->make_unified_work_batch(1, 0, true, 0);
    check(wb_hybrid.allow_host_compute && wb_hybrid.force_host_compute,
          "cached expert_path=hybrid sets allow_host_compute=true, force_host_compute=true");
  }

  // The default's FP8 K/V caches are a preference (engine_load.cpp load_unified): where the backend refuses them for a
  // model (CUDA, a shape its FP8 kernels lack: Qwen3-14B's 5 query heads a KV head), the model loads with binary16
  // ones, which its planner and sessions then price and bind as under --kv 16; an explicit --kv fp8 is refused with
  // the backend's reason, never retried.
  {
    const int saved_phase = reject_phase;
    reject_phase = -3;
    EngineOptions kv_opts = o;
    kv_opts.backend = "unified-probe";
    plan::SessionPlan fallback_session, plain_session;
    bool fallback_ok = false, plain_ok = false;
    {
      auto e = std::make_unique<Engine>();
      opens = closes = fp8_opens = 0;
      err.clear();
      fallback_ok = e->load(argv[1], kv_opts, &err);
      check(fallback_ok && e->model().default_kv_format() == kv_storage::KvFormat::fp8 &&
                e->options().kv == FLYX_KV_16 && opens == 2 && fp8_opens == 1 && fp8_desc == opened_desc && !closes,
            "the default K/V refused in FP8 by the backend: binary16 caches from a second open of the model: " + err);
      if (fallback_ok) {
        fallback_session = e->full_session();
        for (const bool decode : {false, true})
          check(e->make_unified_work_batch(decode ? 1 : 32, 0, decode).kv_format == kv_storage::KvFormat::binary16,
                std::string("the planner prices binary16 K/V rows in ") + (decode ? "rounds" : "prompt passes"));
        Session s(e.get());
        check(s.init(&err) && unified_session_binding(*e, s, 0).kv_format == kv_storage::KvFormat::binary16,
              "a session binds binary16 K/V: " + err);
      }
    }
    {
      auto e = std::make_unique<Engine>();
      kv_opts.kv = FLYX_KV_16;
      opens = fp8_opens = 0;
      err.clear();
      plain_ok = e->load(argv[1], kv_opts, &err);
      check(plain_ok && opens == 1 && fp8_opens == 0, "--kv 16: one open of binary16 caches: " + err);
      if (plain_ok) plain_session = e->full_session();
    }
    if (fallback_ok && plain_ok)
      check(fallback_session.layout.max_ctx == plain_session.layout.max_ctx &&
                fallback_session.size.device == plain_session.size.device &&
                fallback_session.size.host == plain_session.size.host &&
                fallback_session.size.kv_cap == plain_session.size.kv_cap,
            "the binary16 fallback's session is --kv 16's: its context, device and host bytes");
    kv_opts.kv = FLYX_KV_FP8;
    opens = closes = fp8_opens = 0;
    reject(argv[1], kv_opts, kFp8Refusal);
    check(opens == 1 && fp8_opens == 1 && !closes, "--kv fp8 refused by the backend: one open, no binary16 retry");
    reject_phase = saved_phase;
  }

  // Prefill budget snapshot: api_->memory is queried ONCE across multiple candidate shapes in a single prepare_step,
  // and queried fresh on a subsequent prepare_step.
  {
    static int s_memory_calls = 0;
    static int s_ws_calls = 0;
    const auto orig_memory = probe.memory;
    const auto orig_carried_ws = probe.prefill_carried_workspace;
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      ++s_memory_calls;
      *out = {};
      out->total = 16ull << 30;
      out->free = 12ull << 30;
      out->granularity = 2ull << 20;
      return 0;
    };
    probe.prefill_carried_workspace = [](flyx_bmodel*, const flyx_program* prog, uint64_t* ws, uint64_t* cpr) {
      ++s_ws_calls;
      const uint64_t rows = prog && prog->max_rows > 0 ? uint64_t(prog->max_rows) : 1ull;
      if (ws) *ws = rows * 4096ull;
      if (cpr) *cpr = 4096ull;
      return 0;
    };

    auto e = std::make_unique<Engine>();
    EngineOptions snap_opts = o;
    snap_opts.backend = "unified-probe";
    snap_opts.max_ctx = 1024;
    err.clear();
    const bool ok = e->load(argv[1], snap_opts, &err);
    check(ok, "load unified-probe for prefill budget snapshot test: " + err);
    if (ok && e->unified_loop_available()) {
      Session s(e.get());
      check(s.init(&err), "session init for prefill budget snapshot test: " + err);
      exec::UnifiedExecutionLoop loop;
      loop.bind(e->make_unified_loop_context(s.plan_session_id(), 512), unified_session_binding(*e, s, 0));

      plan::WorkBatch wb = e->make_unified_work_batch(512, 0, /*is_decode_round=*/false, s.plan_session_id());
      exec::PrefillPreview preview;
      preview.candidates = {
          {512, interfaces::ManifestOrder::pass_by_pass, 0, 128},
          {512, interfaces::ManifestOrder::pass_by_pass, 0, 256},
          {512, interfaces::ManifestOrder::pass_by_pass, 0, 512},
          {512, interfaces::ManifestOrder::layer_by_layer, 128, 512},
      };
      s_memory_calls = 0;
      s_ws_calls = 0;
      const exec::PreparedStep p1 = loop.prepare_step(wb, {}, &preview);
      check(p1.ok, "prefill preview with 4 candidate shapes succeeded: " + p1.error);
      check(preview.evaluated_shapes.size() >= 3,
            "prefill preview evaluated multiple candidate shapes (" + std::to_string(preview.evaluated_shapes.size()) + ")");
      check(s_memory_calls == 1,
            "api_->memory queried exactly once across all candidate shapes in a single prepare_step (got " +
                std::to_string(s_memory_calls) + ")");
      check(s_ws_calls >= 3,
            "prefill_carried_workspace still queried per candidate shape (got " + std::to_string(s_ws_calls) + ")");

      // A second prepare_step captures a fresh snapshot (queries api_->memory once more).
      const exec::PreparedStep p2 = loop.prepare_step(wb, {}, &preview);
      check(p2.ok && s_memory_calls == 2,
            "second prepare_step refreshes api_->memory snapshot once (got " + std::to_string(s_memory_calls) + ")");

      // Full prepare_step (including Stage 3 PlanAllocator::prepare live budget check) also queries api_->memory once.
      s_memory_calls = 0;
      const exec::PreparedStep p3 = loop.prepare_step(wb);
      check(p3.ok && s_memory_calls == 1,
            "full prepare_step (plan + allocate) queries api_->memory exactly once (got " +
                std::to_string(s_memory_calls) + ")");
    }
    probe.memory = orig_memory;
    probe.prefill_carried_workspace = orig_carried_ws;
  }

  // Load-time VA reservation vs layer-by-layer prefill pass rows: when the single-launch pass cap (hosted QSA
  // rows_cap or backend prefill_launch_rows) is narrower than max_ctx (e.g. 256 < 4096), reserve_resources must
  // still reserve row_result / feature_tap / workspace VAs for full-context layer_by_layer passes (sliced at the
  // launch cap), so enter_prefill never fails with "object 'embedding output' need (...) exceeds reserved VA (...)".
  {
    static std::unordered_map<uint64_t, uint64_t> s_reserved_va;
    static std::unordered_map<uint64_t, std::string> s_reserved_name;
    static uint64_t s_reserved_ws_va = 0;
    static std::string s_va_err;
    static int s_cap_rows = 256;
    static bool s_hosted_qsa = true;
    static int s_enter_prefill_calls = 0;

    const auto orig_memory = probe.memory;
    const auto orig_seq_kv_geom = probe.seq_kv_geometry;
    const auto orig_abilities = probe.backend_abilities;
    const auto orig_carried_ws = probe.prefill_carried_workspace;
    const auto orig_reserve = probe.reserve_resources;
    const auto orig_enter_prefill = probe.enter_prefill;
    const auto orig_last_error = probe.last_error;

    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = 16ull << 30;
      out->free = 12ull << 30;
      out->granularity = 2ull << 20;
      return 0;
    };
    probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size,
                               int32_t* homes, int32_t n) {
      const int rc = host->seq_kv_geometry(m, layout, size, homes, n);
      if (rc != 0) return rc;
      size->kv_cap += 2 * FLYX_MAX_ROWS;
      size->rows_cap = s_cap_rows;
      for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) {
        homes[i] = s_hosted_qsa ? FLYX_KV_HOME_HOSTED_QSA : FLYX_KV_HOME_PAGED;
      }
      return 0;
    };
    probe.backend_abilities = [](flyx_bmodel*, flyx_backend_abilities* out) {
      *out = {};
      out->prefill_launch_rows = s_hosted_qsa ? 65535 : s_cap_rows;
      return 0;
    };
    probe.prefill_carried_workspace = [](flyx_bmodel*, const flyx_program* prog, uint64_t* ws, uint64_t* cpr) {
      const uint64_t rows = prog && prog->max_rows > 0 ? uint64_t(prog->max_rows) : 1ull;
      if (ws) *ws = rows * 4096ull;
      if (cpr) *cpr = 4096ull;
      return 0;
    };
    probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      s_reserved_va.clear();
      s_reserved_name.clear();
      s_reserved_ws_va = 0;
      if (layout && layout->objects) {
        for (uint32_t i = 0; i < layout->n_objects; ++i) {
          const flyx_res_object& fo = layout->objects[i];
          const uint64_t va = std::max(fo.max_bytes, fo.bytes);
          s_reserved_va[fo.key] = va;
          s_reserved_name[fo.key] = fo.name ? fo.name : "";
        }
        s_reserved_ws_va = layout->max_workspace_bytes;
      }
      return host->reserve_resources(m, layout);
    };
    probe.enter_prefill = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      ++s_enter_prefill_calls;
      s_va_err.clear();
      if (plan && plan->objects) {
        for (uint32_t i = 0; i < plan->n_objects; ++i) {
          const flyx_res_object& fo = plan->objects[i];
          const auto it = s_reserved_va.find(fo.key);
          const uint64_t need = std::max(fo.max_bytes, fo.bytes);
          if (it != s_reserved_va.end() && need > it->second) {
            s_va_err = "paged PagedRuntime::load_plan: object '" + s_reserved_name[fo.key] + "' need (" +
                       std::to_string(need) + " B) exceeds reserved VA (" + std::to_string(it->second) + " B)";
            return -1;
          }
        }
        if (s_reserved_ws_va > 0 && plan->max_workspace_bytes > s_reserved_ws_va) {
          s_va_err = "paged PagedRuntime::load_plan: workspace need (" + std::to_string(plan->max_workspace_bytes) +
                     " B) exceeds load-time reserved VA (" + std::to_string(s_reserved_ws_va) + " B)";
          return -1;
        }
      }
      return host->enter_prefill(m, plan);
    };
    probe.last_error = []() { return s_va_err.empty() ? "injected plan rejection" : s_va_err.c_str(); };

    for (const bool hosted : {true, false}) {
      s_hosted_qsa = hosted;
      s_cap_rows = 256;
      const std::string tag = hosted ? "hosted_qsa rows_cap=256" : "prefill_launch_rows=256";
      auto e = std::make_unique<Engine>();
      EngineOptions va_opts = o;
      va_opts.backend = "unified-probe";
      va_opts.max_ctx = 4096;
      va_opts.prefill_chunk = 0;  // automatic: no --prefill-chunk override
      err.clear();
      const bool ok = e->load(argv[1], va_opts, &err);
      check(ok, tag + ": load succeeded: " + err);
      if (ok && e->unified_loop_available()) {
        const uint64_t emb_key = interfaces::default_object_key(
            interfaces::ObjectKind::row_result, {interfaces::OwnerKind::model, 0}, 0);
        const auto it = s_reserved_va.find(emb_key);
        const uint64_t expected_full_ctx_bytes =
            uint64_t(va_opts.max_ctx) * uint64_t(e->model().desc().hidden) * sizeof(float);
        check(it != s_reserved_va.end() && it->second >= expected_full_ctx_bytes,
              tag + ": reserve_resources reserves full-context VA for 'embedding output' (" +
                  std::to_string(it != s_reserved_va.end() ? it->second : 0) + " B >= " +
                  std::to_string(expected_full_ctx_bytes) + " B)");

        Session s(e.get());
        check(s.init(&err), tag + ": session init: " + err);
        exec::UnifiedExecutionLoop loop;
        loop.bind(e->make_unified_loop_context(s.plan_session_id(), 1536), unified_session_binding(*e, s, 0));

        // Submit a 1536-row layer-by-layer prefill pass sliced at sub_rows=256 (wider than the 256-row pass cap,
        // matching the live Qwen4 5779-row pass over a 256-row hosted-QSA ring).
        plan::WorkBatch wb = e->make_unified_work_batch(1536, 0, /*is_decode_round=*/false, s.plan_session_id());
        plan::PrefillPassInputs ppi;
        ppi.begin = 0;
        ppi.end = 1536;
        ppi.align = 1;
        ppi.base_chunk = e->prefill_base();
        ppi.limits = plan::PrefillPassLimits{256, 256};
        wb.prefill_passes = ppi;

        const plan::HandPlan lbl_hp = [] {
          plan::HandPlan hp;
          hp.shape = {1536, interfaces::ManifestOrder::layer_by_layer, 256, 1536};
          return hp;
        }();
        auto lctx = e->make_unified_loop_context(s.plan_session_id(), 1536);
        lctx.hand_plan_override = &lbl_hp;
        loop.bind(lctx, unified_session_binding(*e, s, 0));

        s_enter_prefill_calls = 0;
        const exec::PreparedStep step = loop.prepare_step(wb);
        check(step.ok && s_enter_prefill_calls > 0 &&
                  step.bound_shape.order == interfaces::ManifestOrder::layer_by_layer &&
                  step.bound_shape.rows == 1536 && step.bound_shape.sub_rows == 256,
              tag + ": 1536-row layer_by_layer (sub_rows=256) enter_prefill fits reserved VA: " + step.error);

        // Automatic UnifiedPlanner solve (no hand plan) over the same 1536-row prompt also passes enter_prefill VA
        // checks.
        loop.bind(e->make_unified_loop_context(s.plan_session_id(), 1536), unified_session_binding(*e, s, 0));
        s_enter_prefill_calls = 0;
        const exec::PreparedStep auto_step = loop.prepare_step(wb);
        check(auto_step.ok && s_enter_prefill_calls > 0,
              tag + ": automatic 1536-row prefill enter_prefill fits reserved VA: " + auto_step.error);
      }
    }

    probe.memory = orig_memory;
    probe.seq_kv_geometry = orig_seq_kv_geom;
    probe.backend_abilities = orig_abilities;
    probe.prefill_carried_workspace = orig_carried_ws;
    probe.reserve_resources = orig_reserve;
    probe.enter_prefill = orig_enter_prefill;
    probe.last_error = orig_last_error;
  }

  // WDDM auto (--vram-reserve auto, reserve_floor = 256 MiB, granularity = 2 MiB) post-gather retry with realistic
  // live `paged_device` tracking and nonzero decode pool fragment room:
  //   (a) retry enter_decode receives device_budget_bytes <= B2 (compacted without spending swap fragment room on
  //       stale pass-1 holes), while pass 1 kept B1 + frag;
  //   (b) PlanAllocator::decode_pool_fragment_bytes() is restored to decode_pool_fragment_room() after load;
  //   (c) tail committed_room_at admits cleanly without double-charging already-occupied fragment room, and still
  //       refuses when live free truly falls below the WDDM reserve plus committed sessions.
  {
    reject_phase = -2;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kTotal = 16ull * kGiB;
    constexpr uint64_t kFloor = 256ull * kMiB;
    constexpr uint64_t kGranule = 2ull * kMiB;
    constexpr uint64_t kBaseUsable = 14800ull * kMiB;
    constexpr uint64_t kBaseSession = 100ull * kMiB;
    constexpr uint64_t kGatherScratch = 400ull * kMiB;
    constexpr uint64_t kPostGatherSession = kBaseSession + kGatherScratch;
    constexpr uint64_t kFrag = 160ull * kMiB;
    constexpr uint64_t kPass1Overhead = 180ull * kMiB;
    // Platform-independent WDDM auto math (granularity > 0 && reserve_floor > 0 => kept == 256 MiB, wddm == true,
    // session_room_device_reserve == 768 MiB, steady_headroom_pad == 768 MiB, kept + pad == 1024 MiB).
    constexpr uint64_t kKeptPlusPad = 1024ull * kMiB;
    constexpr uint64_t kB1 = kBaseUsable - kKeptPlusPad - kBaseSession - kFrag;                 // 13516 MiB
    constexpr uint64_t kUsableAfterPass1 = kBaseUsable - kPass1Overhead;                        // 14620 MiB
    constexpr uint64_t kB2 = kUsableAfterPass1 - kKeptPlusPad - kPostGatherSession - kFrag;     // 12936 MiB

    static int s_decodes = 0;
    static uint64_t s_free = 0;
    static uint64_t s_paged = 0;
    static uint64_t s_retry_extra_paged = 0;
    static uint64_t s_retry_post_overhead = 0;
    static std::vector<uint64_t> s_enter_budgets;

    const auto orig_memory = probe.memory;
    const auto orig_seq_size = probe.seq_size;
    const auto orig_reserve = probe.reserve_resources;
    const auto orig_place = probe.place_weights;
    const auto orig_enter_decode = probe.enter_decode;

    os::ScopedHostMemoryForTest mock_host([]() {
      os::HostMemory hm{};
      hm.total = hm.host_total = 64ull * kGiB;
      hm.available = hm.host_available = 64ull * kGiB;
      return hm;
    });

    // Scale dense weight objects to ~13.2 GiB total (between B2 = 12936 MiB and B1 = 13516 MiB) so pass 1
    // keeps all layers resident and post-gather retry pass 2 genuinely shrinks the decode layout.
    static auto scale_dense_weights = [](const flyx_res_layout* layout) {
      if (!layout || !layout->objects || !layout->out_object_bytes) return;
      uint32_t n_dense = 0;
      for (uint32_t i = 0; i < layout->n_objects; ++i) {
        if (layout->objects[i].kind == FLYX_RES_OBJ_DENSE_WEIGHTS) ++n_dense;
      }
      if (n_dense == 0) return;
      const uint64_t each = (((13200ull * kMiB) / n_dense) / kGranule) * kGranule;
      for (uint32_t i = 0; i < layout->n_objects; ++i) {
        if (layout->objects[i].kind == FLYX_RES_OBJ_DENSE_WEIGHTS) layout->out_object_bytes[i] = each;
      }
    };
    probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->reserve_resources(m, layout);
      if (rc == 0) scale_dense_weights(layout);
      return rc;
    };
    probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->place_weights(m, layout);
      if (rc == 0) scale_dense_weights(layout);
      return rc;
    };
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = kTotal;
      out->free = s_free;
      out->paged_device = s_paged;
      out->reserve_floor = kFloor;
      out->granularity = kGranule;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc != 0) return rc;
      out->device = out->unpaged_device = kBaseSession + (s_decodes > 0 ? kGatherScratch : 0);
      return 0;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      const int rc = host->enter_decode(m, plan);
      if (rc == 0) {
        s_enter_budgets.push_back(plan ? plan->device_budget_bytes : 0);
        ++s_decodes;
        if (s_decodes == 1) {
          s_paged = kB1;
          s_free = kBaseUsable - s_paged - kPass1Overhead;
        } else {
          const uint64_t target = plan && plan->device_budget_bytes > 0
                                      ? plan->device_budget_bytes + s_retry_extra_paged
                                      : s_paged;
          s_paged = std::min(s_paged, target);
          const uint64_t used = s_paged + s_retry_post_overhead;
          s_free = kUsableAfterPass1 > used ? kUsableAfterPass1 - used : 0;
        }
      }
      return rc;
    };

    EngineOptions wddm_opts = o;
    wddm_opts.vram_reserve = -1;  // --vram-reserve auto

    struct WddmRetryCase {
      const char* name;
      uint64_t extra_paged;
      uint64_t post_overhead;
      bool expect_ok;
    };
    for (const WddmRetryCase& tc : {
             WddmRetryCase{"compacted retry within B2", 0, 200ull * kMiB, true},
             WddmRetryCase{"retry pool past B2 avoids double-charging frag", 120ull * kMiB, 180ull * kMiB, true},
             WddmRetryCase{"genuinely short free VRAM still refused", 0, 500ull * kMiB, false},
         }) {
      s_decodes = 0;
      s_free = kBaseUsable;
      s_paged = 0;
      s_retry_extra_paged = tc.extra_paged;
      s_retry_post_overhead = tc.post_overhead;
      s_enter_budgets.clear();

      auto e = std::make_unique<Engine>();
      e->set_decode_pool_fragment_room_for_test(kFrag);
      err.clear();
      const bool ok = e->load(argv[1], wddm_opts, &err);
      check(ok == tc.expect_ok && s_decodes == 2 && s_enter_budgets.size() == 2,
            std::string("WDDM auto retry (") + tc.name + "): ok=" + std::to_string(ok) + " decodes=" +
                std::to_string(s_decodes) + " err=" + err);
      if (s_enter_budgets.size() == 2) {
        check(s_enter_budgets[0] == kB1 + kFrag,
              std::string("WDDM auto retry (") + tc.name + "): pass 1 keeps B1 + frag budget");
        check(s_enter_budgets[1] <= kB2 && s_enter_budgets[1] == kB2,
              std::string("WDDM auto retry (") + tc.name + "): retry enter_decode compacted to <= B2 (" +
                  std::to_string(s_enter_budgets[1] >> 20) + " MiB vs B2 " + std::to_string(kB2 >> 20) + " MiB)");
      }
      if (tc.expect_ok && ok) {
        check(e->decode_pool_fragment_room() == kFrag &&
                  e->plan_allocator().decode_pool_fragment_bytes() == kFrag,
              std::string("WDDM auto retry (") + tc.name +
                  "): PlanAllocator::decode_pool_fragment_bytes restored after retry");
        check(e->budget().paged_device == s_paged && e->budget().sessions_room >= kPostGatherSession,
              std::string("WDDM auto retry (") + tc.name + "): tail committed_room_at admits with paged_device synced");
      } else if (!tc.expect_ok) {
        check(err.find("too little GPU memory") != std::string::npos,
              std::string("WDDM auto retry (") + tc.name + "): refusal names GPU session room: " + err);
      }
    }

    probe.memory = orig_memory;
    probe.seq_size = orig_seq_size;
    probe.reserve_resources = orig_reserve;
    probe.place_weights = orig_place;
    probe.enter_decode = orig_enter_decode;
  }

  // Compact retry post-publish bill invalidation: when pass-2 enter_load_layout(..., compact=true) changes
  // seq_size (e.g., more or fewer cold layers needing gather scratch), settle_load must invalidate cached
  // post-pass-1 session bills before sync_steady_decode_budgets() so steady_decode_budgets_ reflects the
  // updated post-pass-2 session bill rather than stale post-pass-1 bills cached during pass-2 solve_load_decode().
  // Also verifies decode_pool_fragment_bytes is restored on success and cleared to 0 on failed retry load.
  {
    reject_phase = -2;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kTotal = 16ull * kGiB;
    constexpr uint64_t kFloor = 256ull * kMiB;
    constexpr uint64_t kGranule = 2ull * kMiB;
    constexpr uint64_t kBaseUsable = 14800ull * kMiB;
    constexpr uint64_t kBaseSession = 100ull * kMiB;
    constexpr uint64_t kPass1Session = 500ull * kMiB;
    constexpr uint64_t kFrag = 160ull * kMiB;
    constexpr uint64_t kPass1Overhead = 180ull * kMiB;
    constexpr uint64_t kPass2Overhead = 100ull * kMiB;
    constexpr uint64_t kKeptPlusPad = 1024ull * kMiB;
    constexpr uint64_t kB1 = kBaseUsable - kKeptPlusPad - kBaseSession - kFrag;
    constexpr uint64_t kUsableAfterPass1 = kBaseUsable - kPass1Overhead;
    constexpr uint64_t kB2 = kUsableAfterPass1 - kKeptPlusPad - kPass1Session - kFrag;
    constexpr uint64_t kUsableAfterPass2 = kUsableAfterPass1 - kPass2Overhead;

    static int s_decodes = 0;
    static uint64_t s_free = 0;
    static uint64_t s_paged = 0;
    static uint64_t s_pass2_session = 0;
    static bool s_fail_pass2 = false;

    const auto orig_memory = probe.memory;
    const auto orig_seq_size = probe.seq_size;
    const auto orig_reserve = probe.reserve_resources;
    const auto orig_place = probe.place_weights;
    const auto orig_enter_decode = probe.enter_decode;

    os::ScopedHostMemoryForTest mock_host([]() {
      os::HostMemory hm{};
      hm.total = hm.host_total = 64ull * kGiB;
      hm.available = hm.host_available = 64ull * kGiB;
      return hm;
    });

    static auto scale_dense_weights = [](const flyx_res_layout* layout) {
      if (!layout || !layout->objects || !layout->out_object_bytes) return;
      uint32_t n_dense = 0;
      for (uint32_t i = 0; i < layout->n_objects; ++i) {
        if (layout->objects[i].kind == FLYX_RES_OBJ_DENSE_WEIGHTS) ++n_dense;
      }
      if (n_dense == 0) return;
      const uint64_t each = (((13200ull * kMiB) / n_dense) / kGranule) * kGranule;
      for (uint32_t i = 0; i < layout->n_objects; ++i) {
        if (layout->objects[i].kind == FLYX_RES_OBJ_DENSE_WEIGHTS) layout->out_object_bytes[i] = each;
      }
    };
    probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->reserve_resources(m, layout);
      if (rc == 0) scale_dense_weights(layout);
      return rc;
    };
    probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->place_weights(m, layout);
      if (rc == 0) scale_dense_weights(layout);
      return rc;
    };
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = kTotal;
      out->free = s_free;
      out->paged_device = s_paged;
      out->reserve_floor = kFloor;
      out->granularity = kGranule;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc != 0) return rc;
      out->device = out->unpaged_device =
          s_decodes == 0 ? kBaseSession : (s_decodes == 1 ? kPass1Session : s_pass2_session);
      return 0;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      if (s_decodes == 1 && s_fail_pass2) return -1;
      const int rc = host->enter_decode(m, plan);
      if (rc == 0) {
        ++s_decodes;
        if (s_decodes == 1) {
          s_paged = kB1;
          s_free = kBaseUsable - s_paged - kPass1Overhead;
        } else {
          s_paged = plan && plan->device_budget_bytes > 0 ? std::min(s_paged, plan->device_budget_bytes) : s_paged;
          s_free = kUsableAfterPass2 > s_paged ? kUsableAfterPass2 - s_paged : 0;
        }
      }
      return rc;
    };

    EngineOptions retry_opts = o;
    retry_opts.vram_reserve = -1;  // --vram-reserve auto

    struct PostPass2BillCase {
      const char* name;
      uint64_t pass2_session;
    };
    constexpr uint64_t kStalePost1Budget = kUsableAfterPass2 - kKeptPlusPad - kPass1Session - kFrag;
    for (const PostPass2BillCase& tc : {
             PostPass2BillCase{"pass-2 increases session bill", 650ull * kMiB},
             PostPass2BillCase{"pass-2 decreases session bill", 300ull * kMiB},
         }) {
      s_decodes = 0;
      s_free = kBaseUsable;
      s_paged = 0;
      s_pass2_session = tc.pass2_session;
      s_fail_pass2 = false;

      auto e = std::make_unique<Engine>();
      e->set_decode_pool_fragment_room_for_test(kFrag);
      err.clear();
      const bool ok = e->load(argv[1], retry_opts, &err);
      check(ok && s_decodes == 2,
            std::string("compact retry bills (") + tc.name + "): loaded after 2 decode publishes: " + err);
      if (ok) {
        const uint64_t expected_post2 = kUsableAfterPass2 - kKeptPlusPad - tc.pass2_session - kFrag;
        const plan::RuntimeStateSnapshot snap =
            e->make_unified_loop_context().snapshot_state(e->make_unified_work_batch(1, 0, true));
        plan::PrefillBudgets live_post2{};
        std::string berr;
        check(e->prefill_budgets({0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &live_post2, &berr),
              std::string("compact retry bills (") + tc.name + "): prefill_budgets post-load: " + berr);
        check(snap.budgets.device_bytes == expected_post2 &&
                  snap.budgets.device_bytes == live_post2.device_bytes &&
                  snap.budgets.device_bytes != kStalePost1Budget,
              std::string("compact retry bills (") + tc.name +
                  "): sync_steady_decode_budgets uses fresh post-pass-2 bill (got " +
                  std::to_string(snap.budgets.device_bytes >> 20) + " MiB, expected " +
                  std::to_string(expected_post2 >> 20) + " MiB, stale pass-1 " +
                  std::to_string(kStalePost1Budget >> 20) + " MiB)");
        check(e->budget().session_bytes == tc.pass2_session && e->budget().paged_device == kB2,
              std::string("compact retry bills (") + tc.name +
                  "): budget records post-pass-2 session bill and compacted paged_device");
        check(e->plan_allocator().decode_pool_fragment_bytes() == kFrag,
              std::string("compact retry bills (") + tc.name + "): decode_pool_fragment_bytes restored after retry");
      }
    }

    // Failed compact retry load clears PlanAllocator state including decode_pool_fragment_bytes.
    {
      s_decodes = 0;
      s_free = kBaseUsable;
      s_paged = 0;
      s_pass2_session = kPass1Session;
      s_fail_pass2 = true;
      auto e = std::make_unique<Engine>();
      e->set_decode_pool_fragment_room_for_test(kFrag);
      err.clear();
      const bool ok = e->load(argv[1], retry_opts, &err);
      check(!ok && !e->bmodel() && e->plan_allocator().decode_pool_fragment_bytes() == 0,
            "failed compact retry clears PlanAllocator::decode_pool_fragment_bytes: " + err);
    }

    probe.memory = orig_memory;
    probe.seq_size = orig_seq_size;
    probe.reserve_resources = orig_reserve;
    probe.place_weights = orig_place;
    probe.enter_decode = orig_enter_decode;
  }

  // Looped-MoE decode pool fragment room deduplication: multiple logical FLYX_BLOCK_MOE visits sharing the same
  // physical gate_up/gate/up/down weight tensor indices (e.g., Inkling-2-Mini unfolding 24 physical layers into 48
  // visits) must count each physical expert bank once, never twice.
  {
    auto make_tensor = [](int64_t nbytes) {
      flyx_tensor_view t{};
      t.nbytes = nbytes;
      return t;
    };
    auto make_moe_block = [](int n_experts, int gate_up, int gate, int up, int down) {
      flyx_block b{};
      b.kind = FLYX_BLOCK_MOE;
      b.moe.n_experts = n_experts;
      b.moe.gate_up = gate_up;
      b.moe.gate = gate;
      b.moe.up = up;
      b.moe.down = down;
      return b;
    };

    // 1. Two unfolded FLYX_BLOCK_MOE visits sharing fused gate_up + down (Inkling-2-Mini pattern).
    {
      constexpr int kExperts = 64;
      constexpr int64_t kGateUpPerExp = 3000000;
      constexpr int64_t kDownPerExp = 1500000;
      flyx_tensor_view t_gu = make_tensor(kExperts * kGateUpPerExp);
      flyx_tensor_view t_dn = make_tensor(kExperts * kDownPerExp);
      flyx_weight weights[2] = {{&t_gu, nullptr, nullptr, 0, 0}, {&t_dn, nullptr, nullptr, 0, 0}};
      flyx_block blocks[2] = {
          make_moe_block(kExperts, /*gate_up=*/0, -1, -1, /*down=*/1),
          make_moe_block(kExperts, /*gate_up=*/0, -1, -1, /*down=*/1),
      };
      flyx_model_desc desc{};
      desc.weights = weights;
      desc.n_weights = 2;
      desc.blocks = blocks;
      desc.n_blocks = 2;
      const uint64_t once = plan::decode_pool_fragment_bytes({uint64_t(kGateUpPerExp + kDownPerExp)});
      const uint64_t got = Engine::compute_decode_pool_fragment_room(desc);
      check(got == once && got > 0,
            "looped MoE sharing gate_up/down counts physical bank once (" + std::to_string(got) + " vs " +
                std::to_string(once) + ")");
    }

    // 2. Two unfolded FLYX_BLOCK_MOE visits sharing separate gate, up, and down tensors.
    {
      constexpr int kExperts = 32;
      constexpr int64_t kPerExp = 1000000;
      flyx_tensor_view t_g = make_tensor(kExperts * kPerExp);
      flyx_tensor_view t_u = make_tensor(kExperts * kPerExp);
      flyx_tensor_view t_d = make_tensor(kExperts * kPerExp);
      flyx_weight weights[3] = {
          {&t_g, nullptr, nullptr, 0, 0},
          {&t_u, nullptr, nullptr, 0, 0},
          {&t_d, nullptr, nullptr, 0, 0},
      };
      flyx_block blocks[2] = {
          make_moe_block(kExperts, -1, /*gate=*/0, /*up=*/1, /*down=*/2),
          make_moe_block(kExperts, -1, /*gate=*/0, /*up=*/1, /*down=*/2),
      };
      flyx_model_desc desc{};
      desc.weights = weights;
      desc.n_weights = 3;
      desc.blocks = blocks;
      desc.n_blocks = 2;
      const uint64_t once = plan::decode_pool_fragment_bytes({uint64_t(3 * kPerExp)});
      check(Engine::compute_decode_pool_fragment_room(desc) == once,
            "looped MoE sharing separate gate/up/down counts physical bank once");
    }

    // 3. Prelude + 2x looped core + epilogue: counts 3 distinct physical banks, not 4 visits.
    {
      constexpr int kExperts = 16;
      flyx_tensor_view t0 = make_tensor(kExperts * 1000000);
      flyx_tensor_view t1 = make_tensor(kExperts * 2000000);
      flyx_tensor_view t2 = make_tensor(kExperts * 4000000);
      flyx_weight weights[3] = {
          {&t0, nullptr, nullptr, 0, 0},
          {&t1, nullptr, nullptr, 0, 0},
          {&t2, nullptr, nullptr, 0, 0},
      };
      flyx_block blocks[4] = {
          make_moe_block(kExperts, 0, -1, -1, -1),  // prelude
          make_moe_block(kExperts, 1, -1, -1, -1),  // core pass 0
          make_moe_block(kExperts, 1, -1, -1, -1),  // core pass 1 (shared)
          make_moe_block(kExperts, 2, -1, -1, -1),  // epilogue
      };
      flyx_model_desc desc{};
      desc.weights = weights;
      desc.n_weights = 3;
      desc.blocks = blocks;
      desc.n_blocks = 4;
      const uint64_t expected = plan::decode_pool_fragment_bytes({1000000, 2000000, 4000000});
      check(Engine::compute_decode_pool_fragment_room(desc) == expected,
            "prelude + 2x looped core + epilogue counts each distinct physical bank once");
    }

    // 4. Empty / non-routed blocks return 0.
    {
      flyx_model_desc empty{};
      check(Engine::compute_decode_pool_fragment_room(empty) == 0, "empty model desc has zero fragment room");
      flyx_tensor_view t = make_tensor(4096);
      flyx_weight w = {&t, nullptr, nullptr, 0, 0};
      flyx_block single = make_moe_block(/*n_experts=*/1, 0, -1, -1, -1);
      flyx_model_desc one_exp{};
      one_exp.weights = &w;
      one_exp.n_weights = 1;
      one_exp.blocks = &single;
      one_exp.n_blocks = 1;
      check(Engine::compute_decode_pool_fragment_room(one_exp) == 0, "single-expert MoE block has zero fragment room");
    }
  }

  // The sessions' bills grow at the load's decode publish: CUDA's publish runs the gather probe, which turns gather rows
  // on, and every session then reserves their copies.  Where the grown sessions no longer fit beside the published
  // layout, the load solves the layout again at their bills and publishes that one; sessions that keep their bills get
  // one publish.  The probe's device takes the bytes a published layout holds off its free memory (as a paged pool
  // does), has kRoom past the reserve and the steady pad for the layout (more than the 10 MiB the model holds on a
  // roomy one), and its sessions hold `s_growth` more device bytes once a decode layout is published.
  {
    constexpr uint64_t kMiB = 1ull << 20;
    static uint64_t s_room = 0, s_growth = 0, s_held = 0;
    static std::vector<uint64_t> s_entered;  // what each decode layout entered holds
    const flyx_backend_api saved = probe;
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = 4096 * kMiB;
      out->paged_device = s_held;
      out->free = s_room > s_held ? s_room - s_held : 0;
      out->granularity = 4096;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc != 0) return rc;
      out->paged = 1;
      out->host = out->pinned = out->host_mapped = 0;
      out->device = out->unpaged_device = s_entered.empty() ? 0 : s_growth;
      out->demand_device = 0;
      return 0;
    };
    probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size, int32_t* homes,
                               int32_t n) {
      const int rc = host->seq_kv_geometry(m, layout, size, homes, n);
      if (rc != 0) return rc;
      size->kv_cap += 2 * FLYX_MAX_ROWS;
      size->paged = 1;
      size->host = size->pinned = size->host_mapped = 0;
      size->device = size->unpaged_device = s_entered.empty() ? 0 : s_growth;
      size->demand_device = 0;
      for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_PAGED;
      return 0;
    };
    probe.kv_pool_usage = [](flyx_bmodel*, uint64_t, int64_t, flyx_kv_pool_usage* out) {
      *out = {};
      return 0;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      const int rc = host->enter_decode(m, plan);
      if (rc == 0 && plan) {
        s_held = plan->held_peak_bytes;
        s_entered.push_back(plan->held_peak_bytes);
      }
      return rc;
    };
    EngineOptions grow_opts = o;
    grow_opts.max_ctx = 512;
    grow_opts.vram_reserve = 256 * kMiB;
    const uint64_t kept = 256 * kMiB + plan::steady_headroom_pad(256 * kMiB, os::gpu_memory_paged(), /*asked=*/true);
    constexpr uint64_t kRoom = 32 * kMiB;
    auto load_with = [&](uint64_t growth) {
      s_room = kept + kRoom;
      s_growth = growth;
      s_held = 0;
      s_entered.clear();
      auto e = std::make_unique<Engine>();
      err.clear();
      return e->load(argv[1], grow_opts, &err);
    };
    check(load_with(0) && s_entered.size() == 1, "sessions that keep their bills: one decode layout at load: " + err);
    const uint64_t first = s_entered.empty() ? 0 : s_entered[0];
    // grown by every byte the device has free: beside no layout, so the load is refused once the layout is solved again
    const bool grown = load_with(kept + kRoom);
    check(!grown && s_entered.size() == 2 && s_entered[0] == first && s_entered[1] < first,
          "sessions grown at the decode publish past their room: the layout solved again at their bills, holding "
          "less (" + std::to_string(s_entered.size()) + " publishes), and the load refused: " + err);

    // Windows counts a mapping a while after it returns, the process's own use at once: the free memory read right after
    // the publish still holds the layout's bytes.  The load reads it once they are counted: sessions grown to all that
    // is free without the layout (less the reserve and the 16 MiB kept for the load's end) get it solved again.
    static int s_uncounted = 0;  // readings after the publish that do not count its mapping yet
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = 4096 * kMiB;
      out->paged_device = s_held;
      out->process = 64 * kMiB + s_held;
      const uint64_t counted = !s_entered.empty() && s_uncounted > 0 ? (--s_uncounted, 0) : s_held;
      out->free = s_room > counted ? s_room - counted : 0;
      out->granularity = 4096;
      return 0;
    };
    s_uncounted = 5;
    const bool late = load_with(kept + kRoom - (256 + 16) * kMiB);
    check(!late && s_entered.size() == 2 && s_uncounted == 0,
          "a mapping counted late is waited for (" + std::to_string(s_entered.size()) + " publishes, " +
              std::to_string(s_uncounted) + " readings left): " + err);
    probe = saved;
  }

  // The room every session keeps for prompt passes on its bound decode layout is priced at the end of the served context
  // with the K/V a session maps outside the manifest as it grows (flyx_seq_size::demand_device).  The device holds the
  // layout, the room and half of that K/V: without the K/V the room is free and kept, with it the room would push
  // weights to host memory at the end.
  {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kPassRoom = 4 * kMiB;
    static uint64_t s_room = 0, s_demand = 0, s_held = 0;
    const flyx_backend_api saved = probe;
    static const auto bill = [](const flyx_seq_layout* layout, flyx_seq_size* size) {
      size->paged = 1;
      size->host = size->pinned = size->host_mapped = 0;
      size->device = size->unpaged_device = layout->bound_pass_rows > 0 ? kPassRoom : 0;
      const int64_t end = layout->demand_end > 0 ? std::min<int64_t>(layout->demand_end, layout->max_ctx) : layout->max_ctx;
      size->demand_device = layout->max_ctx > 0 ? s_demand * uint64_t(end) / uint64_t(layout->max_ctx) : 0;
    };
    probe.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {};
      out->total = 4096 * kMiB;
      out->paged_device = s_held;
      out->free = s_room > s_held ? s_room - s_held : 0;
      out->granularity = 4096;
      return 0;
    };
    probe.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
      const int rc = host->seq_size(m, layout, out);
      if (rc == 0) bill(layout, out);
      return rc;
    };
    probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size, int32_t* homes,
                               int32_t n) {
      const int rc = host->seq_kv_geometry(m, layout, size, homes, n);
      if (rc != 0) return rc;
      size->kv_cap += 2 * FLYX_MAX_ROWS;
      bill(layout, size);
      for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_PAGED;
      return 0;
    };
    probe.kv_pool_usage = [](flyx_bmodel*, uint64_t, int64_t, flyx_kv_pool_usage* out) {
      *out = {};
      return 0;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      const int rc = host->enter_decode(m, plan);
      if (rc == 0 && plan) s_held = plan->held_peak_bytes;
      return rc;
    };
    EngineOptions room_opts = o;
    room_opts.max_ctx = 512;
    room_opts.vram_reserve = 256 * kMiB;
    const uint64_t kept = 256 * kMiB + plan::steady_headroom_pad(256 * kMiB, os::gpu_memory_paged(), /*asked=*/true);
    // The rows of the room the load keeps, -1 where it fails, with `free` bytes past the reserve and the pad.
    const auto rows_kept = [&](uint64_t free, uint64_t demand) {
      s_room = kept + free;
      s_demand = demand;
      s_held = 0;
      auto e = std::make_unique<Engine>();
      err.clear();
      return e->load(argv[1], room_opts, &err) ? e->full_session().layout.bound_pass_rows : -1;
    };
    const int roomy = rows_kept(256 * kMiB, 0);
    check(roomy > 0, "a roomy device keeps room for prompt passes: " + std::to_string(roomy) + " rows: " + err);
    const uint64_t layout_bytes = s_held;
    constexpr uint64_t kGrown = 4 * kMiB;
    const uint64_t tight = layout_bytes + kPassRoom + kGrown / 2;
    const int without = rows_kept(tight, 0), with = rows_kept(tight, kGrown);
    check(without > 0, "nothing outside the manifest: the room is kept: " + std::to_string(without) + " rows: " + err);
    check(with == 0, "K/V outside the manifest leaves the room no place at the end of the context: not kept: " +
                         std::to_string(with) + " rows: " + err);
    probe = saved;
  }

  // Backend-shrunk out_object_bytes (embed_weights, head_weights, dense_weights): when reserve_resources reports
  // smaller exact slab sizes (e.g., LoRA adapters carved outside paged slabs), Engine must propagate those shrunken
  // sizes through place_weights and enter_decode (both plan->objects and resident slots) and reproduce baseline
  // greedy generation bit-for-bit.
  {
    const flyx_backend_api saved = probe;
    const int saved_reject = reject_phase;
    reject_phase = -2;

    auto run_greedy = [&](Engine& eng, std::vector<int32_t>* out, std::string* gerr) {
      out->clear();
      Session s(&eng);
      if (!s.init(gerr)) return false;
      GenerateRequest rq;
      rq.prompt = {1, 2, 3, 4};
      rq.max_new_tokens = 8;
      rq.ignore_eos = true;
      rq.sampling.temperature = 0.f;
      GenerateResult res{};
      const TextSink sink = [out](std::string_view, const int32_t* t, int n) {
        out->insert(out->end(), t, t + n);
        return true;
      };
      return generate(s, rq, sink, &res, gerr) == 0 && int(out->size()) == rq.max_new_tokens;
    };

    // 1. Baseline load + greedy generation without shrinking.
    std::vector<int32_t> baseline_tokens;
    {
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], o, &err);
      check(ok, "shrunk-bytes baseline load: " + err);
      if (ok) check(run_greedy(*e, &baseline_tokens, &err), "shrunk-bytes baseline greedy generation: " + err);
    }

    // 2. Load where reserve_resources shrinks embed_weights, head_weights, and dense_weights.
    static std::unordered_map<uint64_t, uint64_t> s_shrunk;
    static int s_embed_shrunk = 0, s_head_shrunk = 0, s_dense_shrunk = 0;
    static bool s_saw_place = false, s_saw_decode = false;
    static bool s_place_objs_ok = true, s_place_slots_ok = true;
    static bool s_decode_objs_ok = true, s_decode_slots_ok = true;
    static size_t s_place_checked = 0, s_decode_objs_checked = 0, s_decode_slots_checked = 0;
    s_shrunk.clear();
    s_embed_shrunk = s_head_shrunk = s_dense_shrunk = 0;
    s_saw_place = s_saw_decode = false;
    s_place_objs_ok = s_place_slots_ok = s_decode_objs_ok = s_decode_slots_ok = true;
    s_place_checked = s_decode_objs_checked = s_decode_slots_checked = 0;

    probe.reserve_resources = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->reserve_resources(m, layout);
      if (rc == 0 && layout && layout->objects && layout->out_object_bytes) {
        for (uint32_t i = 0; i < layout->n_objects; ++i) {
          const flyx_res_object& fo = layout->objects[i];
          if (fo.bytes <= 1) continue;
          const bool target_kind = fo.kind == FLYX_RES_OBJ_EMBED_WEIGHTS || fo.kind == FLYX_RES_OBJ_HEAD_WEIGHTS ||
                                   fo.kind == FLYX_RES_OBJ_DENSE_WEIGHTS;
          if (!target_kind) continue;
          if (const auto it = s_shrunk.find(fo.key); it != s_shrunk.end()) {
            layout->out_object_bytes[i] = it->second;
            continue;
          }
          const uint64_t half = (fo.bytes / 2u) & ~uint64_t(255u);
          const uint64_t shrunk = (half > 0 && half < fo.bytes) ? half : (fo.bytes / 2u);
          layout->out_object_bytes[i] = shrunk;
          s_shrunk[fo.key] = shrunk;
          if (fo.kind == FLYX_RES_OBJ_EMBED_WEIGHTS) ++s_embed_shrunk;
          else if (fo.kind == FLYX_RES_OBJ_HEAD_WEIGHTS) ++s_head_shrunk;
          else if (fo.kind == FLYX_RES_OBJ_DENSE_WEIGHTS) ++s_dense_shrunk;
        }
      }
      return rc;
    };
    probe.place_weights = [](flyx_bmodel* m, const flyx_res_layout* layout) {
      const int rc = host->place_weights(m, layout);
      if (rc == 0 && layout && layout->objects) {
        s_saw_place = true;
        std::unordered_map<int32_t, uint64_t> id_to_key;
        size_t matched = 0;
        for (uint32_t i = 0; i < layout->n_objects; ++i) {
          const flyx_res_object& fo = layout->objects[i];
          id_to_key[fo.id] = fo.key;
          const auto it = s_shrunk.find(fo.key);
          if (it == s_shrunk.end()) continue;
          ++matched;
          if (fo.bytes != it->second) s_place_objs_ok = false;
          if (layout->out_object_bytes) layout->out_object_bytes[i] = it->second;
        }
        if (matched != s_shrunk.size()) s_place_objs_ok = false;
        s_place_checked = matched;
        if (layout->resident) {
          for (uint32_t i = 0; i < layout->n_resident; ++i) {
            const flyx_res_slot& sl = layout->resident[i];
            const auto kid = id_to_key.find(sl.object);
            if (kid == id_to_key.end()) continue;
            const auto sit = s_shrunk.find(kid->second);
            if (sit != s_shrunk.end() && sl.bytes != sit->second) s_place_slots_ok = false;
          }
        }
      }
      return rc;
    };
    probe.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
      if (plan && plan->objects) {
        s_saw_decode = true;
        std::unordered_map<int32_t, uint64_t> id_to_key;
        size_t matched_objs = 0;
        for (uint32_t i = 0; i < plan->n_objects; ++i) {
          const flyx_res_object& fo = plan->objects[i];
          id_to_key[fo.id] = fo.key;
          const auto it = s_shrunk.find(fo.key);
          if (it == s_shrunk.end()) continue;
          ++matched_objs;
          if (fo.bytes != it->second) s_decode_objs_ok = false;
        }
        if (matched_objs != s_shrunk.size()) s_decode_objs_ok = false;
        s_decode_objs_checked = matched_objs;
        if (plan->resident) {
          for (uint32_t i = 0; i < plan->n_resident; ++i) {
            const flyx_res_slot& sl = plan->resident[i];
            const auto kid = id_to_key.find(sl.object);
            if (kid == id_to_key.end()) continue;
            const auto sit = s_shrunk.find(kid->second);
            if (sit == s_shrunk.end()) continue;
            ++s_decode_slots_checked;
            if (sl.bytes != sit->second) s_decode_slots_ok = false;
          }
        }
      }
      return host->enter_decode(m, plan);
    };

    {
      auto e = std::make_unique<Engine>();
      err.clear();
      const bool ok = e->load(argv[1], o, &err);
      check(ok, "shrunk-bytes load succeeded: " + err);
      check(s_embed_shrunk > 0 && s_head_shrunk > 0 && s_dense_shrunk > 0,
            "reserve_resources shrank embed_weights, head_weights, and dense_weights (" +
                std::to_string(s_embed_shrunk) + "/" + std::to_string(s_head_shrunk) + "/" +
                std::to_string(s_dense_shrunk) + ")");
      check(s_saw_place && s_place_objs_ok && s_place_slots_ok && s_place_checked == s_shrunk.size(),
            "place_weights received exact shrunken bytes for embed, head, and dense weights");
      check(s_saw_decode && s_decode_objs_ok && s_decode_slots_ok &&
                s_decode_objs_checked == s_shrunk.size() && s_decode_slots_checked > 0,
            "enter_decode received exact shrunken object bytes and matching resident_slots bytes");
      if (ok) {
        std::vector<int32_t> shrunk_tokens;
        check(run_greedy(*e, &shrunk_tokens, &err), "shrunk-bytes greedy generation: " + err);
        check(shrunk_tokens == baseline_tokens && !baseline_tokens.empty(),
              "shrunk-bytes greedy generation matches baseline token-for-token");
      }
    }

    probe = saved;
    reject_phase = saved_reject;
  }
  return test::finish("unified_load");
}
