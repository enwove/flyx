// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's cost model (core/plan/chooser.h) on figures shaped like Inkling-2-Mini's at 71/128 on a PCIe 5.0
// x16 link: the plan that ran predicts itself exactly at its own length; a hosted copy past the switch costs its
// bytes over the link a round; the layout decides between the paths (a path hosting more copies loses at 1M, not at
// 4K); the drafter's memory given back can keep a copy on the GPU and make plain decoding the faster plan; a slower
// prompt on the CPU path fails the TTFT guardrail while the per-phase plan (prompt mapped, decode on the CPU path)
// keeps the prompt's time; hysteresis keeps the incumbent for small or switch-dominated gains; a calibration file
// reads back what it wrote.
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "core/exec/plan_shadow.h"
#include "core/plan/chooser.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

class ShadowModel : public interfaces::Model {
 public:
  ShadowModel() {
    desc_.states = states;
    desc_.n_states = 2;
    states[0].kind = states[1].kind = FLYX_STATE_KV;
    states[0].layers = 1;
    states[0].n_kv = 4;
    states[0].head_dim = 256;
    states[1].layers = 5;
    states[1].n_kv = states[0].n_kv;
    states[1].head_dim = states[0].head_dim;
    states[1].window = 256;
    desc_.blocks = &attention;
    attention.kind = FLYX_BLOCK_ATTN;
    attention.attn.kv = 0;
    attention.attn.group_size = 64;
    attention.attn.token_budget = 512;
  }
  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 8192; }
  bool kv_fp8_by_default() const override { return false; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }

  flyx_state states[4]{};
  flyx_block attention{};
  flyx_model_desc desc_{};
};

void shadow_kv_pricing() {
  constexpr int ctx = 8192;
  constexpr uint64_t exact = 4096;
  constexpr uint64_t index = 8;
  constexpr double link = 1e6;  // one millisecond per thousand bytes
  ShadowModel model;
  flyx_backend_api api{};
  api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* f) {
    f->choice = 1;
    f->path = plan::kMapped;
    f->link = link;
    return 0;
  };
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* sz) {
    sz->device_positions = std::min(l->device_positions, l->max_ctx);
    sz->strata_from = l->method == FLYX_KV_READ_ALL ? l->max_ctx : 4096;
    sz->copies = l->method == FLYX_KV_READ_ALL ? 0 : 1;
    return 0;
  };
  plan::Budget budget;
  budget.sessions_room = 1ull << 30;
  PlanShadow::LoadState load;
  load.api = &api;
  load.bm = reinterpret_cast<flyx_bmodel*>(&model);
  load.budget = &budget;
  load.model = &model;
  load.max_ctx = ctx;
  load.tiers.gpu = 2048;
  load.tiers.copy_gpu = 0;
  load.estimate = [](const std::string&, bool, flyx_load_estimate* e) {
    e->target_kv_bytes_per_position = exact;
    e->window_kv_bytes_per_position = 5 * exact;
    return true;
  };
  auto measure = [&](int depth, const plan::SessionPlan* session = nullptr) {
    PlanShadow shadow;
    if (!shadow.init(load)) {
      check(false, "shadow pricing mock fits");
      return plan::Forecast{};
    }
    const auto begin = shadow.begin(&api, load.bm, depth - 2, 1, 2, session);
    const auto r = shadow.end(&api, load.bm, begin, depth - 2, 1, 1, 200, 1, 2, 1, 10000);
    return r.matched.empty() ? plan::Forecast{} : r.matched.front();
  };
  budget.layout = {ctx, 2048, FLYX_KV_READ_ALL};
  check(near(measure(3072).exact_ms, 1024 * exact / 1000.0),
        "the exact host scan uses all global bytes and no window bytes");
  check(near(measure(ctx).exact_ms, (ctx - 2048) * exact / 1000.0),
        "an exact-only layout still scans host rows at the full context");
  for (const int bits : {3, 4}) {
    budget.layout = {ctx, 2048, FLYX_KV_AUTO, bits, 1, 4096};
    const double row = double(plan::copy_position_bytes(model.desc(), bits));
    check(near(measure(6144).scan_ms, 6144 * row / 1000.0),
          "hosted copies use the layout's " + std::to_string(bits) + "-bit row size");
  }
  budget.layout = {ctx, ctx, FLYX_KV_READ_ALL};
  load.tiers.gpu = ctx;
  load.cuda_storage = true;
  model.attention.attn.has_indexer = 1;
  model.desc_.n_blocks = 1;
  load.estimate = [](const std::string&, bool, flyx_load_estimate* e) {
    e->target_kv_bytes_per_position = exact + index;
    e->qsa_index_bytes_per_position = index;
    e->qsa_host_bytes_per_position = 512;
    return true;
  };
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* sz) {
    sz->device_positions = std::min(l->device_positions, l->max_ctx);
    sz->strata_from = l->max_ctx;
    sz->qsa_round_bytes = 40000;  // hosting may be forced even with a full ordinary placement
    sz->qsa_prompt_bytes = 6000;
    return 0;
  };
  check(near(measure(6144).exact_ms, 40), "forced hosted QSA charges the reported selected groups");
  check(near(measure(128).exact_ms, 0), "a decode round within the QSA sink reads no selected groups from host");
  check(near(measure(1089).exact_ms, 0) && near(measure(1090).exact_ms, 40),
        "QSA decode charges no selected-group read through query 1088 and can charge query 1089");
  {
    PlanShadow shadow;
    check(shadow.init(load), "the QSA exact-window prompt forecast mock fits");
    const auto b = shadow.begin(&api, load.bm, 1087, 3, 1);
    shadow.end(&api, load.bm, b, 1087, 3, 1, 100, 1, 1, 1, 200);
    const auto next = shadow.begin(&api, load.bm, 1086, 3, 1);
    check(!next.at_start.empty() && near(next.at_start.front().prefill_ms, 94),
          "a prompt ending at query 1088 omits the one rounded-host read in the observed prompt");
  }
  load.qsa_host_store = "exact";
  load.qsa_window = 20;
  check(near(measure(597).exact_ms, 0) && near(measure(598).exact_ms, 40),
        "the exact-store ring cap governs its first eligible one-row host fetch");
  load.qsa_host_store.clear();
  plan::SessionPlan short_session{{2048, 2048, FLYX_KV_READ_ALL}, {}};
  short_session.size.device_positions = short_session.size.strata_from = 2048;
  const auto short_round = measure(1536, &short_session);
  check(short_round.layout.ctx == 2048 && near(short_round.exact_ms, 0),
        "matched telemetry prices the short session's resident QSA instead of the full load's hosted cache");
  {
    PlanShadow shadow;
    const bool initialized = shadow.init(load);
    check(initialized, "the cross-session QSA forecast mock fits");
    if (initialized) {
      const auto small = shadow.begin(&api, load.bm, 1534, 1, 2, &short_session);
      shadow.end(&api, load.bm, small, 1534, 1, 1, 200, 1, 2, 1, 10000);
      const auto next = shadow.begin(&api, load.bm, 6142, 1, 2);
      check(!next.at_start.empty() && near(next.at_start.front().round_ms, 10040),
            "a large session's start forecast anchors GPU time to the previous resident session's observation");
    }
  }
  budget.layout.device_positions = 2048;
  load.tiers.gpu = 2048;
  check(near(measure(6144).exact_ms, 40), "hosted QSA does not also pay a linear scan of older positions");
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* sz) {
    sz->device_positions = l->max_ctx;
    sz->strata_from = l->max_ctx;
    return 0;
  };
  load.tiers.gpu = ctx;
  budget.layout.device_positions = ctx;
  check(near(measure(6144).exact_ms, 0), "resident QSA has no host-fetch bill");
}

void shadow_storage_and_reload() {
  ShadowModel model;
  model.states[2] = model.states[0];
  model.states[3] = model.states[0];
  model.states[3].head_dim = 128;
  model.desc_.n_states = 4;
  constexpr int ctx = 8192;
  constexpr uint64_t cpu_weights = 1u << 20;
  constexpr uint64_t target_row = 2 * 4096 + 2048;
  constexpr uint64_t window_row = 5 * 4096;
  flyx_backend_api api{};
  api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* f) {
    f->choice = 1;
    f->path = plan::kMapped;
    f->link = 1e6;
    f->cpu_dot[0] = 1e6;
    return 0;
  };
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* size) {
    size->device_positions = std::min(l->max_ctx, l->device_positions);
    size->strata_from = l->method == FLYX_KV_AUTO ? std::max(0, l->strata_from) : l->max_ctx;
    size->copies = size->strata_from < l->max_ctx ? 2 : 0;
    return 0;
  };
  plan::Budget budget;
  budget.layout = {ctx, 2048, FLYX_KV_AUTO, 3, 1, 4096};
  budget.sessions_room = 1ull << 30;
  PlanShadow::LoadState load;
  load.api = &api;
  load.bm = reinterpret_cast<flyx_bmodel*>(&model);
  load.budget = &budget;
  load.model = &model;
  load.max_ctx = ctx;
  load.tiers.gpu = 2048;
  load.tiers.copy_gpu = 1;
  load.estimate = [](const std::string& opts, bool, flyx_load_estimate* e) {
    e->weights_bytes = opts == "expert_path=cpu" ? cpu_weights : 0;
    e->target_kv_bytes_per_position = target_row;
    e->window_kv_bytes_per_position = window_row;
    return true;
  };
  load.cuda_storage = true;
  load.compact_hosted_copies = true;
  load.auto_switch_room = cpu_weights + 3072 * (target_row + window_row);
  PlanShadow shadow;
  if (!shadow.init(load)) {
    check(false, "the CUDA storage and reload mock fits");
    return;
  }
  auto measure = [&](int depth) {
    const auto b = shadow.begin(&api, load.bm, depth - 2, 1, 2);
    return shadow.end(&api, load.bm, b, depth - 2, 1, 1, 200, 1, 2, 1, 50000);
  };
  const auto exact = measure(3584);
  const auto scan = measure(6144);
  check(near(exact.matched.front().exact_ms, (3584 - 2048) * 8192 / 1000.0),
        "the exact host scan leaves out the unique-width global cache that stays resident");
  check(near(scan.matched.front().scan_ms, 6144 * 800 / 1000.0),
        "the compact hosted HD256 3-bit copy prices 800 bytes per position");
  bool cpu_reload = false, cpu_decode = false;
  for (const auto& f : exact.matched) {
    if (!f.feasible || f.plan.decode_path != plan::kCpuPath || f.plan.lent_scratch) continue;
    if (f.plan.prefill_path == plan::kCpuPath)
      cpu_reload |= f.layout.strata_from == 3072 && f.scan_ms > 0 && near(f.exact_ms, 0);
    if (f.plan.prefill_path == plan::kMapped)
      cpu_decode |= f.layout.strata_from == 4096 && near(f.scan_ms, 0) && f.exact_ms > 0;
  }
  check(cpu_reload && cpu_decode, "a CPU reload prices its own AUTO switch, while the phase-only switch keeps the layout");
  const auto long_reply = shadow.begin(&api, load.bm, 99, 1, 12);
  shadow.end(&api, load.bm, long_reply, 99, 1, 1, 200, 11, 12, 11, 110);
  const auto next = shadow.begin(&api, load.bm, 99, 1, 0);
  check(!next.at_start.empty() && next.at_start.front().round_ms > 0 &&
            near(next.at_start.front().decode_ms, 5 * next.at_start.front().ms_per_token),
        "the next reply estimate gives the latest observation weight 0.3 (2 tokens -> 12 tokens -> 5 tokens)");
}

void shadow_alternative_placement() {
  constexpr int ctx = 16384, short_ctx = 3072, physical_tail = 128;
  constexpr uint64_t row = 4096;
  enum class ShortCase { Resident, DeviceOver, HostOver, PageableOver, Incompatible };
  struct Mock : ShadowModel {
    ShortCase short_case = ShortCase::Resident;
    bool switch_pinned = false;
  } model;
  flyx_backend_api api{};
  api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* f) {
    f->choice = 1;
    f->path = plan::kMapped;
    f->link = f->cpu_dot[0] = 1e6;
    return 0;
  };
  api.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* size) {
    const auto& mock = *reinterpret_cast<Mock*>(bm);
    const int cap = l->max_ctx + physical_tail;
    const int device = std::min(l->device_positions, cap);
    size->device_positions = std::min(device, l->max_ctx);
    size->strata_from = l->method == FLYX_KV_STRATA ? 0
                        : l->strata_from == FLYX_STRATA_AT_ZERO ? 0
                        : l->strata_from == FLYX_STRATA_ADVISE ? 4096
                        : std::max(0, l->strata_from);
    if (l->method == FLYX_KV_READ_ALL) size->strata_from = l->max_ctx;
    if (l->method == FLYX_KV_AUTO && mock.switch_pinned) size->strata_from = std::min(l->max_ctx, 8192);
    size->copies = size->strata_from < l->max_ctx ? 2 : 0;
    size->device = device * row;
    size->host_mapped = (cap - device) * row;
    size->host = 4096 + size->host_mapped + (device < cap && l->copy_host > 0 && size->copies ? cap * row : 0);
    if (l->max_ctx == short_ctx) {
      if (mock.short_case == ShortCase::DeviceOver) size->device += 1ull << 30;
      if (mock.short_case == ShortCase::HostOver) size->host += 1ull << 30;
      if (mock.short_case == ShortCase::PageableOver) size->host = 1ull << 28;
      if (mock.short_case == ShortCase::Incompatible) size->copies = 1;
    }
    return 0;
  };
  plan::Budget budget;
  budget.layout = {ctx, 8192, FLYX_KV_STRATA, 3, 1, FLYX_STRATA_AT_ZERO};
  budget.sessions_room = 8192 * row;
  budget.host_budget = 1ull << 28;
  budget.host_pageable_budget = 1ull << 27;
  PlanShadow::LoadState load;
  load.api = &api;
  load.bm = reinterpret_cast<flyx_bmodel*>(&model);
  load.budget = &budget;
  load.model = &model;
  load.max_ctx = ctx;
  load.cuda_storage = true;
  load.tiers.gpu = 8192;
  load.tiers.copy_gpu = 1;
  load.estimate = [](const std::string&, bool, flyx_load_estimate* e) {
    e->target_kv_bytes_per_position = row;
    return true;
  };
  const plan::SessionPlan short_session{{short_ctx, INT32_MAX, FLYX_KV_STRATA, 3}, {}};
  auto alternative = [&](const plan::SessionPlan* session) {
    PlanShadow shadow;
    if (!shadow.init(load)) return plan::Layout{};
    const auto b = shadow.begin(&api, load.bm, 3000, 50, 2, session);
    for (size_t i = 0; i < b.layouts.size(); ++i) {
      const auto& c = shadow.candidates()[i];
      if (c.prefill_path == plan::kCpuPath && c.decode_path == plan::kCpuPath && c.pass_rows == load.prefill_chunk)
        return b.layouts[i];
    }
    return plan::Layout{};
  };
  auto projected = alternative(&short_session);
  check(projected.fits && projected.ctx == short_ctx && projected.copies == 2 && projected.hosted == 0,
        "a finite device cap covering the short session's physical capacity leaves no hosted copy");
  for (const auto problem : {ShortCase::DeviceOver, ShortCase::HostOver, ShortCase::PageableOver,
                             ShortCase::Incompatible}) {
    model.short_case = problem;
    projected = alternative(&short_session);
    check(projected.fits && projected.ctx == ctx && projected.hosted == 1,
          "an oversized or incompatible short alternative falls back to its verified full layout");
  }
  model.short_case = ShortCase::Resident;
  budget.layout = {ctx, 2048, FLYX_KV_AUTO, 3, 1, 8192};
  budget.sessions_room = 2048 * row;
  load.tiers.gpu = -1;
  load.auto_switch_room = 8192 * row;
  const auto reload = alternative(nullptr);
  check(reload.fits && reload.strata_from == 4096 && reload.device_positions == 2048 && reload.hosted == 1,
        "a reload freezes the allocator's 4096 placement switch below its target-only bound of 8192");
  load.loaded_switch_pinned = model.switch_pinned = true;
  const auto from_pinned = alternative(nullptr);
  check(from_pinned.fits && from_pinned.strata_from == 4096,
        "dry reload advice bypasses the incumbent's fitted backend pin");
  const auto before_switch = alternative(&short_session);
  check(before_switch.fits && before_switch.ctx == short_ctx && before_switch.strata_from == short_ctx &&
            before_switch.copies == 0,
        "a compatible short reload below the frozen switch allocates no low-bit copies");
}

void hypothetical_lending() {
  std::vector<plan::Forecast> forecasts(2);
  forecasts[0].feasible = forecasts[1].feasible = true;
  forecasts[0].whole_ms = 100;
  forecasts[1].whole_ms = 50;
  forecasts[1].plan.lent_scratch = true;
  check(plan::choose(&forecasts, 0) == 0 && forecasts[1].feasible,
        "unwritten KV capacity still has a forecast, but cannot win the recommendation as a prefill loan");
}

void shadow_reload_host_budget_and_rounding() {
  constexpr int ctx = 65536, shorter = 8192, cpu_device = 16384;
  constexpr uint64_t gib = 1ull << 30;
  struct Mock : ShadowModel {
    int path = plan::kMapped;
    bool mapped_refused = false, cpu_archive = false;
  } model;
  flyx_backend_api api{};
  api.plan_facts = [](flyx_bmodel* bm, flyx_plan_facts* f) {
    f->choice = 1;
    f->path = reinterpret_cast<Mock*>(bm)->path;
    f->link = f->cpu_dot[0] = 1e6;
    return 0;
  };
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* layout, flyx_seq_size* size) {
    size->device_positions = std::min(layout->max_ctx, layout->device_positions);
    size->device = uint64_t(size->device_positions) * (1 << 16);
    size->strata_from = layout->max_ctx;
    if (size->device_positions < layout->max_ctx) {
      size->host = 2 * gib;
      size->qsa_prompt_bytes = 512;
      size->qsa_round_bytes = 1024;
    }
    return 0;
  };
  plan::Budget budget;
  budget.layout = {ctx, INT32_MAX, FLYX_KV_READ_ALL};
  budget.sessions_room = 4 * gib;
  budget.host_budget = 8 * gib;
  budget.host_pageable_budget = 3 * gib;
  PlanShadow::LoadState load;
  load.api = &api;
  load.bm = reinterpret_cast<flyx_bmodel*>(&model);
  load.model = &model;
  load.budget = &budget;
  load.max_ctx = ctx;
  load.qsa_auto_rounded_sink = 2052;
  load.estimate = [&](const std::string& opts, bool, flyx_load_estimate* e,
                      plan::ResidencyFitter::OffloadHostBytes* host) {
    const bool cpu = opts == "expert_path=cpu" || model.mapped_refused;
    e->cold_path = cpu ? plan::kCpuPath : plan::kMapped;
    e->cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
    e->weights_bytes = cpu ? 3 * gib : 0;
    if (host && cpu && model.cpu_archive) host->non_pool = 2 * gib;
    return true;
  };
  const plan::SessionPlan short_session{{shorter, INT32_MAX, FLYX_KV_READ_ALL}, {}};
  auto alternate = [&](int path, const plan::SessionPlan* session) {
    PlanShadow shadow;
    if (!shadow.init(load)) return plan::Layout{};
    const auto b = shadow.begin(&api, load.bm, 7000, 1, 1, session);
    const auto r = shadow.end(&api, load.bm, b, 7000, 1, 1, 100, 1, 2, 1, 10);
    for (const auto& f : r.matched)
      if (f.plan.prefill_path == path && f.plan.decode_path == path && f.plan.pass_rows == load.prefill_chunk)
        return f.layout;
    return plan::Layout{};
  };
  model.cpu_archive = true;
  check(!alternate(plan::kCpuPath, nullptr).fits,
        "a CPU archive leaves only 1 GiB of the 3 GiB pageable budget for a 2 GiB QSA arena");
  model.cpu_archive = false;
  const auto keep = alternate(plan::kCpuPath, &short_session);
  check(keep.fits && keep.ctx == ctx && keep.device_positions == cpu_device && keep.qsa_round_bytes != 0,
        "an 8K request keeps the reload's 64K session when shortening its 16K device part would remove QSA rounding");
  model.path = plan::kCpuPath;
  model.mapped_refused = true;
  check(!alternate(plan::kMapped, nullptr).fits, "an estimate falling back to CPU dots rejects the mapped reload");
}

void staged_qsa_prompt() {
  plan::ChooserInputs in;
  in.loaded_pass_rows = 2048;
  in.loaded_drafter = false;
  in.rates.link = 1e6;
  plan::Layout layout;
  layout.fits = true;
  layout.ctx = layout.device_positions = layout.strata_from = 65536;
  layout.qsa_sink = 2052;
  layout.qsa_round_bytes = 1024;
  layout.qsa_prompt_bytes = 1024;
  layout.qsa_stage_row_bytes = 576;
  auto wide = plan::loaded_candidate(in);
  auto narrow = wide;
  narrow.pass_rows = 1024;
  plan::Observed o;
  o.path = plan::kMapped;
  o.round_ms = 10;
  o.length = 34816;
  o.prompt_start = 32768;
  o.prompt_rows = 2048;
  o.passes = 1;
  o.prompt_ms = 100;
  const plan::RequestShape req{32768, 2048, 2};
  const auto fs = plan::forecast(in, o, req, {wide, narrow}, {layout, layout}, &layout);
  check(near(fs[0].prefill_ms, 100) && near(fs[1].prefill_ms, 100 + 31740 * 576 / 1000.0),
        "two 1024-row staged passes copy the 30716- and 31740-position prefixes, vs one 30716-position copy");
}

plan::ChooserInputs inkling_like() {
  plan::ChooserInputs in;
  in.shape.moe_visits = 48;
  in.shape.topk = 8;
  in.shape.states = 8;
  in.shape.expert_bytes = 4.48e6;
  in.shape.cold_set_bytes = 10e9;
  in.shape.copy_bytes = 576;
  in.shape.kv_bytes = 2112;
  in.rates.link = 45.7e9;
  in.rates.cpu[0] = 30e9;
  in.rates.cpu[1] = 25e9;
  in.loaded_path = plan::kMapped;
  in.loaded_pass_rows = 1024;
  in.loaded_drafter = true;
  return in;
}

plan::Layout layout(int hosted, int device_positions, int strata_from, int ctx = 1048576) {
  plan::Layout l;
  l.fits = true;
  l.ctx = ctx;
  l.device_positions = device_positions;
  l.strata_from = strata_from;
  l.copies = 8;
  l.hosted = hosted;
  return l;
}

plan::Candidate cand(int prefill, int decode, bool drafter = true, bool freed = false, int rows = 1024) {
  plan::Candidate c;
  c.prefill_path = prefill;
  c.decode_path = decode;
  c.drafter = drafter;
  c.drafter_freed = freed;
  c.pass_rows = rows;
  return c;
}

void self_prediction() {
  const auto in = inkling_like();
  plan::Observed o;
  o.path = plan::kMapped;
  o.rows = 4;
  o.length = 1048576;
  o.round_ms = 92.2;
  o.tokens_per_round = 2.277;
  o.cold_pairs = 48 * 32 * 0.466 / 4;  // gathered: a distinct cold expert read once a round
  const std::vector<plan::Candidate> cs{cand(plan::kMapped, plan::kMapped)};
  const std::vector<plan::Layout> ls{layout(3, 12288, 43325)};
  plan::RequestShape req;
  req.prompt_start = 1048576 - 256;  // a decode of 0 outputs: its length is the observed one
  req.outputs = 0;
  req.rows = 4;
  req.tokens_per_round = 2.277;
  const auto f = plan::forecast(in, o, req, cs, ls);
  check(f.size() == 1 && f[0].feasible, "the plan that ran has a forecast");
  // G is the observed round less its path's part; at the same length and layout the forecast is the round itself.
  plan::Observed same = o;
  same.length = req.prompt_start;
  const auto g = plan::forecast(in, same, req, cs, ls);
  check(near(g[0].round_ms, 92.2), "the plan that ran predicts its own round at its own length");
  check(near(g[0].ms_per_token, 92.2 / 2.277), "... and its milliseconds a committed token");
  // A hosted copy past the switch: 576 B a position a round over the link.
  const double one_copy_ms = 576.0 * req.prompt_start / 45.7e9 * 1e3;
  check(near(g[0].scan_ms, 3 * one_copy_ms), "three hosted copies scan 3 x 576 B x L a round");
}

void qsa_layout_delta() {
  const auto in = inkling_like();
  plan::Observed o;
  o.path = plan::kMapped;
  o.rows = 4;
  o.round_ms = 10;
  o.prompt_ms = 100;
  o.prompt_start = 7936;
  o.prompt_rows = 256;
  o.length = 8192;
  const plan::RequestShape request{7936, 256, 0, 4, 1};
  auto hosted = layout(0, 8192, 8192, 8192);
  hosted.qsa_round_bytes = 45700000;
  hosted.qsa_prompt_bytes = 457000;
  hosted.qsa_sink = 576;
  const auto resident = layout(0, 8192, 8192, 8192);
  auto alternative = plan::loaded_candidate(in);
  alternative.rounds = 1;
  const auto costs = plan::forecast(in, o, request, {plan::loaded_candidate(in), alternative}, {hosted, resident});
  check(near(costs[0].round_ms, 10) && near(costs[1].round_ms, 6),
        "the hosted layout charges QSA reads for each decode row, while the resident layout removes them");
  check(near(costs[0].prefill_ms, 100) && near(costs[1].prefill_ms, 100 - 256 * 0.01),
        "a move to resident QSA removes only the selected-group prefill traffic from the observed cost");
  o.prompt_start = 0;
  o.prompt_rows = o.length = 128;
  const plan::RequestShape short_request{0, 128, 0, 4, 1};
  const auto short_costs = plan::forecast(in, o, short_request, {plan::loaded_candidate(in), alternative},
                                         {hosted, resident});
  check(near(short_costs[0].exact_ms, 0) && near(short_costs[1].prefill_ms, 100),
        "the device QSA sink makes the short prompt and decode independent of the hosted fetch bill");
  plan::Forecast crossing;
  plan::round_ms(in, plan::kMapped, 0, false, hosted, 577, 4, 0, 0, &crossing);
  check(near(crossing.exact_ms, 1), "only one of four priced decode rows falls past the device sink");
  o.prompt_start = 560;
  o.prompt_rows = 32;
  o.length = 592;
  const plan::RequestShape crosses_sink{560, 32, 0, 4, 1};
  const auto crossing_costs = plan::forecast(in, o, crosses_sink, {plan::loaded_candidate(in), alternative},
                                            {hosted, resident});
  check(near(crossing_costs[1].prefill_ms, 100 - 16 * 0.01), "only prompt rows past the device sink have a fetch bill");
  o.prompt_start = 8191;
  o.prompt_rows = o.passes = 1;
  o.prompt_ms = 10;
  o.length = 8192;
  hosted.qsa_prompt_bytes = 914000000;
  const auto matched = plan::forecast(in, o, {8191, 1, 0, 4, 1}, {plan::loaded_candidate(in)}, {hosted});
  check(near(matched.front().prefill_ms, 10), "the matched prompt keeps its observed 10 ms with a 20 ms QSA estimate");
}

// x16 at 1M: the mapped load hosts 3 copies, the CPU path's 1; with every scan exposed the CPU path decodes faster
// (fewer cold bytes over the link) though its prompt is slower; at 4K (no hosted copy, L < S) mapped wins.
void layout_decides() {
  auto in = inkling_like();
  in.calib.pass_ms[plan::kCpuPath] = 228;  // a 1,024-row pass's extra on the CPU path (its staging)
  in.calib.pass_row_ms = 1.8;
  plan::Observed o;
  o.path = plan::kMapped;
  o.rows = 4;
  o.tokens_per_round = 2.277;
  o.length = 1048576 - 128;
  o.round_ms = 92.2;
  o.cold_pairs = 48 * 32 * 0.466 / 4;  // gathered: a distinct cold expert read once a round
  o.prompt_rows = 1048304;
  o.passes = 1024;
  o.prompt_ms = 1934.8e3;
  const std::vector<plan::Candidate> cs{cand(plan::kMapped, plan::kMapped), cand(plan::kCpuPath, plan::kCpuPath),
                                        cand(plan::kMapped, plan::kCpuPath)};
  const std::vector<plan::Layout> ls{layout(3, 12288, 43325), layout(1, 2048, 52896), layout(3, 12288, 43325)};
  plan::RequestShape req;
  req.prompt_rows = 1048304;
  req.outputs = 256;
  req.rows = 4;
  req.tokens_per_round = 2.277;
  auto f = plan::forecast(in, o, req, cs, ls);
  check(f[1].round_ms < f[0].round_ms, "at 1M the CPU path's layout (1 hosted copy) decodes faster than mapped's (3)");
  check(f[1].prefill_ms > 1.05 * f[0].prefill_ms, "... but its prompt is more than 5% slower");
  check(near(f[2].prefill_ms, f[0].prefill_ms), "the per-phase plan keeps the mapped prompt");
  check(f[2].layout.hosted == 3, "... and the layout its request started on");
  const int c = plan::choose(&f, 0, 0.05, 0.0);
  check(c != 1, "the CPU path throughout fails the TTFT guardrail");
  check(f[1].why.find("guardrail") != std::string::npos, "... and says so");
  // Where the load gave the CPU path up beside the drafter (its split rule), its candidates with the drafter are
  // forecast as refused, never chosen.
  std::vector<plan::Layout> refused = ls;
  refused[1].refused = refused[2].refused = true;
  auto r = plan::forecast(in, o, req, cs, refused);
  check(!r[1].feasible && !r[2].feasible && r[1].why.find("plain decoding's split") != std::string::npos &&
            plan::choose(&r, 0, 1.0, 0.0) == 0,
        "the CPU path the load refused beside the drafter is never chosen");

  // FLYX_PLAN=live: on a hybrid load a plan differing only in the decode path between mapped and the hybrid restarts
  // the hybrid's take (0 for mapped, the hybrid's split for the hybrid); everything else needs a reload.
  auto hy = inkling_like();
  hy.loaded_path = plan::kHybrid;
  hy.loaded_rounds = 2;
  hy.rates.hybrid[2] = 30e9;
  plan::Candidate loaded = plan::loaded_candidate(hy);
  plan::Candidate mapped = loaded;  // as the shadow names it: a hybrid load's prompt is the mapped path's
  mapped.prefill_path = mapped.decode_path = plan::kMapped;
  plan::Candidate hybrid = mapped;
  hybrid.decode_path = plan::kHybrid;
  plan::Candidate cpu = loaded;
  cpu.decode_path = plan::kCpuPath;
  plan::Candidate vec = mapped;
  vec.rounds = 1;
  plan::Candidate wide = mapped;
  wide.pass_rows = 4096;
  const double split = plan::hybrid_share(hy.rates, 2);
  const auto to_mapped = plan::live_action(hy, mapped), back = plan::live_action(hy, hybrid);
  check(split > 0 && split <= 1 && to_mapped.live && to_mapped.hybrid_start == 0 && back.live &&
            back.hybrid_start == int(std::lround(255 * split)),
        "live: mapped restarts the hybrid's take at 0, the hybrid at its split's share");
  check(!plan::live_action(hy, cpu).live && !plan::live_action(hy, vec).live && !plan::live_action(hy, wide).live &&
            plan::live_action(hy, cpu).why.find("archive") != std::string::npos,
        "live: the CPU path's archive, another rounds kernel and wider passes are not live");
  check(!plan::live_action(inkling_like(), mapped).live, "live: a mapped load has no hybrid take to restart");
  check(plan::same_plan_live(hybrid, loaded) && !plan::same_plan_live(mapped, loaded),
        "live: the hybrid named with the mapped prompt is the loaded hybrid");
  // The hybrid's whole pairs (expert_hybrid=2, a hybrid candidate in the GPU's order): their own split of whole pairs
  // at the CPU path's GPU-order rate; on a gate|up load they are another mode (a reload), on a whole-pair load live.
  hy.rates.cpu[0] = hy.rates.cpu[1] = 60e9;  // a CPU whose GPU-order dots outrun the link (x8-class)
  plan::Candidate whole = hybrid;
  whole.gpu_order = true;
  const double wr = plan::whole_pair_ratio(hy.rates), ws = plan::whole_pair_share(hy.rates);
  check(wr > 0 && wr < 1 && ws > 0 && ws < 1 && !plan::live_action(hy, whole).live &&
            plan::live_action(hy, whole).why.find("other mode") != std::string::npos,
        "live: whole pairs are another mode on a gate|up hybrid load");
  hy.loaded_gpu_order = true;  // a whole-pair load
  const auto w = plan::live_action(hy, whole), m = plan::live_action(hy, mapped);
  check(w.live && w.hybrid_start == int(std::lround(255 * ws)) && m.live && m.hybrid_start == 0 &&
            w.hybrid_mode == -1 && m.hybrid_mode == -1 && to_mapped.hybrid_mode == -1 &&
            plan::candidate_name(whole).find("-whole") != std::string::npos,
        "live: on a whole-pair load its take restarts at the whole-pair split, the mapped path's at 0");
  // Where the load takes both modes (K5: the online take chooses the mode per row class), the mode is a prior too: the
  // whole pairs and the gate|up share are live on the same load, each seeding its mode; mapped seeds the share alone.
  hy.loaded_gpu_order = false;
  hy.loaded_hybrid_modes = (1 << 1) | (1 << 2);
  const auto wb = plan::live_action(hy, whole), gb = plan::live_action(hy, hybrid), mb = plan::live_action(hy, mapped);
  check(wb.live && wb.hybrid_mode == 2 && wb.hybrid_start == int(std::lround(255 * ws)) && gb.live &&
            gb.hybrid_mode == 1 && mb.live && mb.hybrid_mode == -1 && mb.hybrid_start == 0,
        "live: where the load takes both hybrid modes, each mode is a prior the take may overrule");

  // At 4K nothing is hosted and the rows before the switch are on the device: mapped's cold reads are the round.
  plan::Observed s = o;
  s.length = 4096;
  s.round_ms = 36.8;
  s.prompt_rows = 3840;
  s.passes = 4;
  s.prompt_ms = 1800;
  const std::vector<plan::Layout> short_ls{layout(0, 4128, 43325, 4128), layout(0, 4128, 52896, 4128),
                                           layout(0, 4128, 43325, 4128)};
  plan::RequestShape sreq = req;
  sreq.prompt_rows = 3840;
  auto g = plan::forecast(in, s, sreq, cs, short_ls);
  check(g[0].scan_ms == 0 && g[0].exact_ms == 0, "at 4K a round reads nothing hosted");
  in.rates.cpu[0] = 5e9;  // a slow CPU
  auto h = plan::forecast(in, s, sreq, cs, short_ls);
  check(h[1].round_ms > h[0].round_ms, "with a slow CPU the mapped path keeps the short context");
  check(plan::choose(&h, 0) == 0, "... and the chooser keeps it");
}

// The drafter's footprint hosts a copy: plain decoding on the drafter-free layout (all copies on the GPU) beats DSpark
// on the CPU path at 1M.
void drafter_footprint() {
  auto in = inkling_like();
  in.loaded_path = plan::kCpuPath;
  in.calib.gpu_rows = 0.5;
  plan::Observed o;
  o.path = plan::kCpuPath;
  o.rows = 4;
  o.tokens_per_round = 2.257;
  o.length = 1048576 - 128;
  o.round_ms = 65.9;
  o.cold_pairs = 48 * 32 * 0.168;
  o.cpu_ms = 27.4;
  const std::vector<plan::Candidate> cs{cand(plan::kCpuPath, plan::kCpuPath),
                                        cand(plan::kCpuPath, plan::kCpuPath, false, false),
                                        cand(plan::kCpuPath, plan::kCpuPath, false, true)};
  const std::vector<plan::Layout> ls{layout(1, 2048, 52896), layout(1, 2048, 52896), layout(0, 16384, 52896)};
  plan::RequestShape req;
  req.prompt_start = 1048576 - 256;
  req.outputs = 256;
  req.rows = 4;
  req.tokens_per_round = 2.257;
  auto f = plan::forecast(in, o, req, cs, ls);
  check(f[2].scan_ms == 0, "the drafter-free layout scans no hosted copy");
  check(f[2].round_ms < f[1].round_ms, "... and its plain round is shorter than plain decoding's on the loaded layout");
  check(f[0].round_ms > f[1].round_ms, "a drafted round is longer than a plain one");
}

void hysteresis() {
  std::vector<plan::Forecast> f(3);
  for (auto& x : f) x.feasible = true, x.prefill_ms = 100, x.round_ms = 50;
  f[0].whole_ms = 1000;
  f[1].whole_ms = 990;  // 1% faster: under the 2% floor
  f[2].whole_ms = 1500;
  check(plan::choose(&f, 0) == 0, "a 1% gain keeps the incumbent");
  f[1].whole_ms = 900;
  f[1].switch_ms = 40;  // saves 100 ms, less than 3 x 40
  check(plan::choose(&f, 0) == 0, "a gain under three times the switch keeps the incumbent");
  f[1].switch_ms = 30;
  check(plan::choose(&f, 0) == 0, "a switch before the prompt counts in its TTFT (130 against 100 ms: past 5%)");
  f[1].prefill_ms = 70;
  check(plan::choose(&f, 0) == 1, "a gain of more than three times the switch and 2% takes the other plan");
  f[1].round_ms = 60;  // 20% longer rounds: inter-token time past the guardrail
  check(plan::choose(&f, 0) == 0, "longer rounds than the guardrail allows keep the incumbent");
  f[0].feasible = false;
  f[1].round_ms = 50;
  check(plan::choose(&f, 0) == 1, "without a feasible incumbent the fastest feasible plan");
}

void calibration_text() {
  plan::Calibration c;
  c.machine = 0x0123456789abcdefull;
  c.mapped_eff = 0.745;
  c.cpu_miss = 0.8;
  c.pass_ms[plan::kCpuPath] = 228;
  c.switch_ms[plan::kMapped][plan::kCpuPath] = 310;
  c.gpu_strata_ms = 9.5;
  c.pass_row_extra_ms[plan::kCpuPath] = 0.0975;
  plan::Calibration d;
  check(plan::decode_calibration(plan::encode_calibration(c), &d), "a calibration reads back");
  check(d.machine == c.machine && near(d.mapped_eff, 0.745) && near(d.cpu_miss, 0.8) &&
            near(d.pass_ms[plan::kCpuPath], 228) && near(d.switch_ms[plan::kMapped][plan::kCpuPath], 310) &&
            near(d.gpu_strata_ms, 9.5) && near(d.pass_row_extra_ms[plan::kCpuPath], 0.0975),
        "... with its figures");
  // A prompt row's path extra: the model's prompt on the CPU path grows by it a row, beside its per-pass extra.
  plan::Calibration m;
  m.pass_fixed_ms = 90;
  m.pass_row_ms = 0.2;
  m.pass_ms[plan::kCpuPath] = -40;
  m.pass_row_extra_ms[plan::kCpuPath] = 0.1;
  plan::ChooserInputs in;
  in.calib = m;
  plan::Observed none;
  const double mapped = plan::prompt_ms(in, none, plan::kMapped, 1024, 0, 4096),
               cpu = plan::prompt_ms(in, none, plan::kCpuPath, 1024, 0, 4096);
  check(near(mapped, 4 * 90 + 0.2 * 4096) && near(cpu, mapped + 4 * -40 + 0.1 * 4096),
        "the prompt model adds a path's per-row extra beside its per-pass one");
  check(!plan::decode_calibration("not a calibration\n", &d), "another file is refused");
  check(!plan::decode_calibration("flyx plan calibration 1\nunknown_key 3\n", &d), "an unknown key is refused");
  for (const char* bad : {"flyx plan calibration 1\nmapped_eff nan\n",
                          "flyx plan calibration 1\nmapped_eff inf\n",
                          "flyx plan calibration 1\nmapped_eff -0.5\n",
                          "flyx plan calibration 1\ncpu_miss 0\n",
                          "flyx plan calibration 1\nswitch_ms 1 3 -1\n",
                          "flyx plan calibration 1\nswitch_ms 1 3 nan\n",
                          "flyx plan calibration 1\npass_fixed_ms -2\n",
                          "flyx plan calibration 1\npass_ms 0 nan 0 0\n",
                          "flyx plan calibration 1\nmapped_eff 0.8 trailing\n",
                          "flyx plan calibration 1\nmachine\n",
                          "flyx plan calibration 1\nmachine xyz\n",
                          "flyx plan calibration 1\nmachine 0\n",
                          "flyx plan calibration 1\nmachine -1\n",
                          "flyx plan calibration 1\nmachine 1234 extra\n"})
    check(!plan::decode_calibration(bad, &d), std::string("malformed calibration rejected: ") + bad);
  check(plan::decode_calibration("flyx plan calibration 1\nhybrid_rows -0.2\ngpu_rows_mpos -0.1\n"
                                 "pass_ms 0 0 0 -40\npass_row_extra_ms 0 0 0 -0.05\n",
                                 &d) &&
            near(d.hybrid_rows, -0.2) && near(d.gpu_rows_mpos, -0.1) && near(d.pass_ms[3], -40) &&
            near(d.pass_row_extra_ms[3], -0.05),
        "signed finite delta/exponent calibration fields are still accepted");
  check(plan::prompt_ms(in, none, plan::kMapped, 0, 0, 4096) == 0 &&
            plan::prompt_ms(in, none, plan::kMapped, -16, 0, 4096) == 0,
        "modelled_prompt_ms returns 0 on non-positive pass_rows instead of looping forever");
  {
    std::vector<plan::Forecast> nf(2);
    nf[0].feasible = true, nf[0].prefill_ms = 100, nf[0].round_ms = 50, nf[0].whole_ms = 1000;
    nf[1].feasible = true, nf[1].prefill_ms = std::numeric_limits<double>::quiet_NaN(), nf[1].round_ms = 50,
    nf[1].whole_ms = 500;
    check(plan::choose(&nf, 0) == 0 && !nf[1].feasible,
          "non-finite forecast cannot bypass TTFT/inter-token guardrails");
  }
  check(plan::candidate_name(cand(plan::kMapped, plan::kCpuPath)) == "mapped>cpu-ggml mma 1024 w",
        "a per-phase plan's name");
}

}  // namespace

int main() {
  shadow_kv_pricing();
  shadow_storage_and_reload();
  shadow_alternative_placement();
  hypothetical_lending();
  shadow_reload_host_budget_and_rounding();
  staged_qsa_prompt();
  self_prediction();
  qsa_layout_delta();
  layout_decides();
  drafter_footprint();
  hysteresis();
  calibration_text();
  return flyx::test::finish("plan_chooser_test");
}
