// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::CandidateSource (core/plan/candidate_source.h): width grid W =
// {1,2,4,...,w_max} from workspace vs free VRAM, largest fitting
// experts_per_layer per width, backend-reported cold paths, orders,
// own_row_buffers, host-copy-aware move bytes, graph flag. Unknown refuses.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/candidate_source.h"
#include "core/plan/plan_prices.h"
#include "tests/common/check.h"
#include "tests/common/memory_table_test_adapter.h"

using namespace flyx;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static void set_entries(MemoryTable& t, std::vector<MemoryEntry> e) { t.set_entries(std::move(e)); }
  static void set_size_calculator(MemoryTable& t, MemorySizeCalculator s) { t.set_size_calculator(std::move(s)); }
  static std::optional<MemoryNeeded> quote_supported_candidates(const flyx::test::ObservedMemoryTable& t,
                                                                const MemoryTable::CandidatesToQuote& opts,
                                                                const flyx_seq_layout& layout, std::string* r) {
    t.prepare_load_sizing(opts, layout);
    const auto snap = t.prov.resource_snapshot ? t.prov.resource_snapshot() : std::nullopt;
    return t.mt.quote_supported_candidates(opts, layout, snap, r);
  }
};
}  // namespace flyx::plan
using TestMT = flyx::plan::MemoryTableTestAccess;

namespace {

uint64_t g_free_vram = 5ull << 30;
std::optional<std::string> g_borrow_target;

std::string start_cand_id() {
  return plan::format_candidate_id(1, 8, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass,
                                   interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, 128);
}

test::FakeSizingProvider make_backend() {
  test::FakeSizingProvider be;
  be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
    plan::MemoryTable::AvailableMemory s;
    s.free_vram = g_free_vram;
    s.pinned_host_budget = 16ull << 30;
    s.pageable_host_budget = 16ull << 30;
    s.total_host_budget = 48ull << 30;
    s.disk_staging_budget = 4ull << 30;
    return s;
  };
  // Placement allow-list: the backend's supported grid (experts x widths x
  // orders x cold paths at the test layout) plus the start/end return residency.
  be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
    std::vector<plan::QuoteRequest> out;
    {
      plan::QuoteRequest start_r;
      start_r.layout = layout;
      start_r.layout.strata_from = 0;
      start_r.gpu_layers = 1;
      start_r.gpu_experts_per_layer = 8;
      start_r.rows_per_pass = 128;
      start_r.order = interfaces::PrefillOrder::pass_by_pass;
      start_r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      start_r.kv_full_precision_rows = 0;
      start_r.committed_sessions = 1;
      start_r.borrow_target = g_borrow_target;
      out.push_back(start_r);
    }
    for (int experts : {8, 4, 0}) {
      for (int rows : {256, 512, 768, 1024}) {
        for (auto order : {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer}) {
          for (auto path : {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu}) {
            plan::QuoteRequest r;
            r.layout = layout;
            r.layout.strata_from = 0;
            r.gpu_layers = 1;
            r.gpu_experts_per_layer = experts;
            r.rows_per_pass = rows;
            r.order = order;
            r.cold_path = path;
            r.kv_full_precision_rows = 0;
            r.committed_sessions = 1;
            r.borrow_target = g_borrow_target;
            out.push_back(r);
          }
        }
      }
    }
    return out;
  };
  be.main_model_memory = [](const plan::QuoteRequest& req) -> std::optional<plan::MemoryTable::MainModelMemory> {
    plan::MemoryTable::MainModelMemory tc;
    // Resident weights shrink as experts evict: 8->10 GiB, 4->6 GiB, 0->2 GiB.
    tc.device_bytes = req.gpu_experts_per_layer >= 8 ? 10ull << 30
                      : req.gpu_experts_per_layer >= 4 ? 6ull << 30
                                                     : 2ull << 30;
    return tc;
  };
  be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    s.device = 1ull << 30;  // reserved session state (KV + runtime)
    s.host = 0;
    s.pinned = 0;
    s.device_positions = 2048;
    s.copies = 0;
    s.strata_from = 0;
    s.qsa_round_bytes = 0;
    s.qsa_prompt_bytes = 0;
    return s;
  };
  be.workspace_quote = [](const plan::QuoteRequest& req) -> std::optional<uint64_t> {
    return uint64_t(req.rows_per_pass) * (4ull << 20);  // 4 MiB a row
  };
  be.move_bytes = [](const plan::QuoteRequest& req) {
    // Return edge back to start residency (L1/E8/R128): small reload fitting tight VRAM.
    if (req.gpu_experts_per_layer == 8 && req.rows_per_pass == 128) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(0), uint64_t(256ull << 20)};
    }
    // Outward edge: download = (8 - E) GiB, upload = 8 GiB (E=8), 3 GiB (E=4), 0 (E=0).
    const uint64_t up = req.gpu_experts_per_layer >= 8 ? (8ull << 30)
                        : req.gpu_experts_per_layer >= 4 ? (3ull << 30)
                                                         : 0ull;
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
        uint64_t(8 - req.gpu_experts_per_layer) << 30, up};
  };
  return be;
}

void quote_return_bills_to_start(test::ObservedMemoryTable& tbl,
                                 const std::vector<plan::MemoryNeeded::CandidateQuote>& outward,
                                 const flyx_seq_layout& base_layout) {
  for (const auto& b : outward) {
    if (b.candidate_id == start_cand_id()) continue;
    plan::QuoteRequest ret;
    ret.layout = base_layout;
    ret.layout.strata_from = 0;
    ret.gpu_layers = 1;
    ret.gpu_experts_per_layer = 8;
    ret.rows_per_pass = 128;
    ret.order = interfaces::PrefillOrder::pass_by_pass;
    ret.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    ret.kv_full_precision_rows = 0;
    ret.committed_sessions = 1;
    ret.current_candidate_id = b.candidate_id;
    ret.source_layout = ret.layout;
    std::string r;
    check(tbl.memory_needed(ret, &r).has_value(), "return L2 bill quotes (" + r + ")");
  }
}

std::vector<plan::MemoryEntry> eight_experts() {
  std::vector<plan::MemoryEntry> out;
  for (int e = 0; e < 8; ++e) {
    plan::MemoryEntry en;
    en.layer = 0;
    en.expert = e;
    en.kind = plan::MemoryEntry::Kind::moe_expert;
    out.push_back(en);
  }
  return out;
}

test::ObservedMemoryTable quoted_table(bool with_return_bills = true) {
  g_borrow_target.reset();
  test::ObservedMemoryTable full(make_backend());
  TestMT::set_entries(full, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(full, shape);
  plan::MemoryTable::CandidatesToQuote opts;
  opts.gpu_layers = {1};
  opts.gpu_experts = {8, 4, 0};
  opts.base_rows = 256;
  opts.align_rows = 256;
  opts.max_rows = 1024;  // legal widths {256, 512, 768, 1024}; 768 is not a power of 2
  opts.orders = {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer};
  opts.paths = {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu};
  opts.kv_rows = {0};
  opts.committed_sessions = 1;
  flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
  opts.current_candidate_id = start_cand_id();
  opts.source_layout = base_layout;
  std::string reason;
  auto need = TestMT::quote_supported_candidates(full, opts, base_layout, &reason);
  check(need.has_value(), "grid quotes (" + reason + ")");
  if (need && with_return_bills) {
    quote_return_bills_to_start(full, need->candidates, base_layout);
  }
  return full;
}

plan::BakedState baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 8, 2048}};
  b.shared_row_buffers = 512;
  b.start_candidate_id = start_cand_id();
  return b;
}

const plan::QuotedCandidate* find_q(const std::vector<plan::QuotedCandidate>& qs, int width,
                                    interfaces::PrefillOrder order, interfaces::ColdExpertPath path) {
  for (const auto& q : qs) {
    if (q.plan.rows_per_pass == width && q.plan.order == order && q.plan.cold_path == path) return &q;
  }
  return nullptr;
}

void grid_and_eviction() {
  g_free_vram = 5ull << 30;
  test::ObservedMemoryTable full = quoted_table();
  std::string reason;
  auto qs = plan::CandidateSource::enumerate(baked(), full, &reason);
  check(!qs.empty(), "grid enumerates (" + reason + ")");
  // Width grid holds powers of two only: 768 drops out.
  for (const auto& q : qs) {
    check(q.plan.rows_per_pass == 256 || q.plan.rows_per_pass == 512 || q.plan.rows_per_pass == 1024,
          "W = {1, 2, 4, ...} widths only");
    check(q.fits, "emitted candidates fit");
    check(!q.plan.own_row_buffers == (q.plan.rows_per_pass <= 512), "own_row_buffers = (w > shared width)");
    check(q.outward_quote.valid() && q.return_quote.valid(), "both outward and return live L2 quote refs bound");
    check(q.return_quote.candidate_id == start_cand_id(), "return_quote binds exact end_candidate_id");
  }
  // Largest fitting experts per width: R(256) = 4, R(512) = 4, R(1024) = 0.
  const plan::QuotedCandidate* w256 =
      find_q(qs, 256, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
  const plan::QuotedCandidate* w1024 =
      find_q(qs, 1024, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
  check(w256 && w256->plan.experts_per_layer == 4, "R(256) = 4");
  check(w1024 && w1024->plan.experts_per_layer == 0, "R(1024) = 0");
  check(w256 && w256->workspace_bytes == 256ull * (4ull << 20), "workspace_bytes(w) quoted");
  // Move bytes follow the bill: download = evict, upload = reload.
  check(w256 && w256->evict_bytes == 4ull << 30, "evict bytes are the download quote");
  check(w256 && w256->reload_bytes == 3ull << 30, "reload bytes are the upload quote");
  check(w256 && w256->return_evict_bytes == 0 && w256->return_reload_bytes == (256ull << 20),
        "return move bytes come strictly from the exact L2 return bill");
  check(w256 && !w256->invalidates_graph, "no backend invalidation signal: graphs stay valid");
  // 3 widths x 2 orders x 2 cold paths.
  check(qs.size() == 12, "grid covers widths x orders x cold paths");
  check(std::string(plan::CandidateSource::implementation_name()) ==
            "width_grid_x_expert_eviction_x_cold_path_x_order",
        "the table records which implementation built the candidates");
}

void tight_vram_drops_widths() {
  g_free_vram = 1536ull << 20;  // 1.5 GiB: only w=256 e=0 (1 GiB) + return (768 MiB) fits
  test::ObservedMemoryTable full = quoted_table();
  auto qs = plan::CandidateSource::enumerate(baked(), full);
  check(!qs.empty(), "tight VRAM still enumerates the fitting width");
  for (const auto& q : qs) {
    check(q.plan.rows_per_pass == 256 && q.plan.experts_per_layer == 0, "wider widths drop when 0 experts fit");
  }
  g_free_vram = 512ull << 20;  // 0.5 GiB: nothing fits
  test::ObservedMemoryTable empty = quoted_table();
  std::string reason;
  check(plan::CandidateSource::enumerate(baked(), empty, &reason).empty() && !reason.empty(),
        "nothing fits anywhere: refused naming the gap");
  g_free_vram = 5ull << 30;
}

void unknown_refuses() {
  test::ObservedMemoryTable full = quoted_table();
  // Unknown shared width: the own_row_buffers flag would change execution.
  plan::BakedState no_shared = baked();
  no_shared.shared_row_buffers = 0;
  std::string reason;
  check(plan::CandidateSource::enumerate(no_shared, full, &reason).empty() && !reason.empty(),
        "unknown shared width refuses");
  // No issued bills: nothing to enumerate from.
  test::ObservedMemoryTable bare(make_backend());
  check(plan::CandidateSource::enumerate(baked(), bare, &reason).empty() && !reason.empty(),
        "no authoritative bills refuses");
}

void non_residency_bills_skipped() {
  g_free_vram = 9ull << 30;
  g_borrow_target = "B1";
  test::ObservedMemoryTable full(make_backend());
  TestMT::set_entries(full, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(full, shape);
  plan::MemoryTable::CandidatesToQuote opts;
  opts.gpu_layers = {1};
  opts.gpu_experts = {8};
  opts.base_rows = 256;
  opts.align_rows = 256;
  opts.max_rows = 256;
  opts.orders = {interfaces::PrefillOrder::pass_by_pass};
  opts.paths = {interfaces::ColdExpertPath::gpu_reads_ram};
  opts.kv_rows = {0};
  opts.committed_sessions = 1;
  opts.borrow_target = "B1";  // every bill is a transient loan target
  flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
  std::string reason;
  check(TestMT::quote_supported_candidates(full, opts, base_layout, &reason).has_value(), "borrowed bills quote");
  g_borrow_target.reset();
  std::string reason2;
  check(plan::CandidateSource::enumerate(baked(), full, &reason2).empty() && !reason2.empty(),
        "borrow-target bills are not unit residencies");

  // pre_open bills are admission variants and are skipped too.
  test::ObservedMemoryTable pre_open_tbl(make_backend());
  TestMT::set_entries(pre_open_tbl, eight_experts());
  TestMT::set_size_calculator(pre_open_tbl, shape);
  opts.borrow_target.reset();
  opts.pre_open = true;
  opts.return_bytes = 1ull << 20;
  check(TestMT::quote_supported_candidates(pre_open_tbl, opts, base_layout, &reason).has_value(),
        "pre_open bills quote");
  std::string reason3;
  check(plan::CandidateSource::enumerate(baked(), pre_open_tbl, &reason3).empty() && !reason3.empty(),
        "pre_open bills are not unit residencies");
}

void shadow_and_table_build() {
  g_free_vram = 5ull << 30;
  // Shadow tables still enumerate unit candidates (shadow_only only blocks apply_plan).
  auto be = make_backend();
  test::ObservedMemoryTable shadow_tbl(std::move(be), eight_experts(), [] {
    plan::MemorySizeCalculator s;
    s.moe_visits = 4;
    s.topk = 2;
    s.experts = 8;
    s.expert_bytes = 1e6;
    return s;
  }(), {}, /*shadow_only=*/true);
  plan::MemoryTable::CandidatesToQuote opts;
  opts.gpu_layers = {1};
  opts.gpu_experts = {8, 4, 0};
  opts.base_rows = 256;
  opts.align_rows = 256;
  opts.max_rows = 512;
  opts.orders = {interfaces::PrefillOrder::pass_by_pass};
  opts.paths = {interfaces::ColdExpertPath::gpu_reads_ram};
  opts.kv_rows = {0};
  opts.committed_sessions = 1;
  flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
  opts.current_candidate_id = start_cand_id();
  opts.source_layout = base_layout;
  std::string reason;
  auto shadow_need = TestMT::quote_supported_candidates(shadow_tbl, opts, base_layout, &reason);
  check(shadow_need.has_value(), "shadow table quotes (" + reason + ")");
  if (shadow_need) quote_return_bills_to_start(shadow_tbl, shadow_need->candidates, base_layout);
  const auto qs = plan::CandidateSource::enumerate(baked(), shadow_tbl, &reason);
  check(qs.size() == 2, "shadow table enumerates unit candidates (" + reason + ")");

  // Unquoted move bytes refuse naming the gap.
  auto unquoted_be = make_backend();
  unquoted_be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{std::nullopt, std::nullopt};
  };
  test::ObservedMemoryTable unquoted_tbl(std::move(unquoted_be));
  TestMT::set_entries(unquoted_tbl, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(unquoted_tbl, shape);
  check(TestMT::quote_supported_candidates(unquoted_tbl, opts, base_layout, &reason).has_value(),
        "unquoted move bills quote at L2");
  std::string unquoted_reason;
  check(plan::CandidateSource::enumerate(baked(), unquoted_tbl, &unquoted_reason).empty() &&
            !unquoted_reason.empty(),
        "unquoted move bytes refuse explicitly");

  // PlanTable::build(domain, MemoryTable, ...) wires CandidateSource::enumerate and
  // records CandidateSource::implementation_name() on the built table.
  plan::BakedState b = baked();
  for (const auto& q : qs) {
    plan::MoveByteQuote out_m;
    out_m.from_experts = 8;
    out_m.to_experts = q.plan.experts_per_layer;
    out_m.evict_bytes = q.evict_bytes;
    out_m.reload_bytes = q.reload_bytes;
    out_m.invalidates_graph = q.invalidates_graph;
    b.move_bytes.push_back(out_m);
    if (q.plan.experts_per_layer != 8) {
      plan::MoveByteQuote back_m;
      back_m.from_experts = q.plan.experts_per_layer;
      back_m.to_experts = 8;
      back_m.evict_bytes = 0;
      back_m.reload_bytes = q.reload_bytes > 0 ? q.reload_bytes : (1ull << 30);
      back_m.invalidates_graph = q.invalidates_graph;
      b.move_bytes.push_back(back_m);
    }
    b.cached_graph_plans.push_back(q.plan);
  }
  b.layer_static = {plan::LayerStatic{8, 2, 0.0}};
  b.cpu_threads = 1;
  interfaces::LayerDims ld;
  ld.hidden = 64;
  plan::SpeedTable speed;
  std::string diag;
  for (int ctx = 0; ctx <= 512; ++ctx) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.precision = FLYX_DT_BF16;
    s.device = interfaces::WorkStage::Device::gpu;
    s.kernel = "k";
    s.dims = ld;
    s.cpu_threads = 1;
    s.fixed_context_pos = ctx;
    for (int rows : {1, 256, 512}) {
      plan::MeasurementSeries::Point p;
      p.rows = rows;
      p.context_pos = ctx;
      p.work = double(rows) * 10.0;
      p.min_ms = 0.01 * rows;
      p.max_ms = 0.01 * rows;
      p.sample_count = 2;
      s.points.push_back(p);
    }
    check(plan::insert_measurement_series(speed, s, &diag), "gpu series inserts");
  }
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 20, 1.0 / 1024.0,
                                     1.0 / 1024.0, 2, &diag),
        "shrink point 0 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 30, 1.0, 1.0, 2, &diag),
        "shrink point 1 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 8ull << 30, 8.0, 8.0, 2, &diag),
        "shrink point 2 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 1ull << 20, 1.0 / 1024.0,
                                     1.0 / 1024.0, 2, &diag),
        "grow point 0 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 1ull << 30, 1.0, 1.0, 2, &diag),
        "grow point 1 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 8ull << 30, 8.0, 8.0, 2, &diag),
        "grow point 2 inserts");
  speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 2, "graph_capture", false};

  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::PassPricer pricer(b, speed, plan::BatchKind::single,
                          [ld](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
                            interfaces::LayerWork w;
                            interfaces::WorkStage g;
                            g.stage_id = "g";
                            g.device = interfaces::WorkStage::Device::gpu;
                            g.precision = FLYX_DT_BF16;
                            g.kernel = "k";
                            g.flops = double(in.shape.rows) * 10.0;
                            g.dims = ld;
                            w.stages.push_back(g);
                            return w;
                          });
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 512;
  domain.ctx_max = 512;
  std::string missing;
  auto table = plan::PlanPrices::build(domain, shadow_tbl, pricer, moves, plan::choose, &missing, "candidate-source");
  check(table.has_value() && table->valid, "PlanPrices::build(MemoryTable) succeeds (" + missing + ")");
  if (table) {
    check(std::string(table->seams.candidate_source) == plan::CandidateSource::implementation_name(),
          "PlanTable records CandidateSource implementation name");
    // PickedPlan exposes BOTH live L2 quote refs (outward + return) for L4.
    plan::PickScratch sc;
    table->init_scratch(sc);
    const auto picked = plan::pick_offload_plan(*table, plan::make_single_key(256, 0), sc);
    check(picked.plan != nullptr && picked.outward_quote != nullptr && picked.return_quote != nullptr &&
              picked.outward_quote->valid() && picked.return_quote->valid(),
          "PickedPlan exposes both live outward_quote and return_quote refs for L4");
    if (picked.outward_quote && picked.return_quote) {
      check(picked.return_quote->candidate_id == start_cand_id() &&
                picked.outward_quote->quote_id != picked.return_quote->quote_id,
            "outward_quote and return_quote bind the distinct outward and return L2 bills");
    }
  }
}

void loaded_stay_admission_and_per_layer_quoted_candidate_handoff() {
  // Finding 5 probe A: loaded stay whose total resident bytes (11 GiB) EXCEED
  // current free_vram (2 GiB), with incremental upload_bytes = 0 and return_fence = 0,
  // MUST be admitted by L2's shared CandidateQuote::fits_vram + CandidateSource::enumerate!
  g_free_vram = 2ull << 30;
  auto be = make_backend();
  be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
    plan::QuoteRequest stay_req;
    stay_req.layout = layout;
    stay_req.layout.strata_from = 0;
    stay_req.gpu_layers = 1;
    stay_req.gpu_experts_per_layer = 8;  // matches R0 = 8 (10 GiB weights + 1 GiB seq + 1 GiB ws = 12 GiB > 2 GiB free)
    stay_req.rows_per_pass = 256;
    stay_req.order = interfaces::PrefillOrder::pass_by_pass;
    stay_req.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    stay_req.kv_full_precision_rows = 0;
    stay_req.committed_sessions = 1;
    stay_req.current_candidate_id = plan::format_candidate_id(
        1, 8, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 256);
    return std::vector<plan::QuoteRequest>{stay_req};
  };
  be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(0), uint64_t(0)};
  };
  test::ObservedMemoryTable stay_tbl(std::move(be));
  TestMT::set_entries(stay_tbl, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(stay_tbl, shape);
  flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
  plan::QuoteRequest stay_req;
  stay_req.layout = base_layout;
  stay_req.layout.strata_from = 0;
  stay_req.gpu_layers = 1;
  stay_req.gpu_experts_per_layer = 8;
  stay_req.rows_per_pass = 256;
  stay_req.order = interfaces::PrefillOrder::pass_by_pass;
  stay_req.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  stay_req.kv_full_precision_rows = 0;
  stay_req.committed_sessions = 1;
  stay_req.source_layout = stay_req.layout;
  stay_req.current_candidate_id = plan::format_candidate_id(
      1, 8, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
      std::nullopt, 256);
  std::string reason;
  auto need = stay_tbl.memory_needed(stay_req, &reason);
  check(need.has_value() && !need->candidates.empty(), "loaded stay quotes at L2 (" + reason + ")");
  if (need && !need->candidates.empty()) {
    const auto& cq = need->candidates[0];
    const auto res = cq.memory_to_reserve();
    check(res.has_value() && res->device_admission > g_free_vram,
          "resident admission exceeds free_vram (12 GiB > 2 GiB)");
    check(cq.fits_vram(g_free_vram), "shared L2 fits_vram admits loaded stay when incremental delta == 0");
    // Return fence exceeding free_vram MUST be refused!
    check(!cq.fits_vram(g_free_vram, uint64_t(3ull << 30)),
          "shared L2 fits_vram refuses when return_fence_bytes > free_vram");
  }
  plan::BakedState stay_baked = baked();
  stay_baked.start_candidate_id = *stay_req.current_candidate_id;
  const auto stayed = plan::CandidateSource::enumerate(stay_baked, stay_tbl, &reason);
  check(stayed.size() == 1 && stayed[0].fits && stayed[0].plan.experts_per_layer == 8 &&
            stayed[0].outward_quote.valid() && stayed[0].return_quote == stayed[0].outward_quote,
        "CandidateSource admits loaded stay whose total resident bytes exceed free_vram (" + reason + ")");
  g_free_vram = 5ull << 30;

  // Finding 5 probe B: two QuotedCandidates with EQUAL experts_per_layer (4) and
  // width (64) but distinct per-layer LayerTrafficOverlay (candidate A writes KV
  // to host on layer 0 only; candidate B does not) MUST both survive and price
  // differently without leaking write_kv_to_host to layer 1!
  plan::BakedState b2;
  b2.residency = {plan::LayerResidency{true, 4, 0}, plan::LayerResidency{true, 4, 0}};
  b2.layer_static = {plan::LayerStatic{0, 0, 1024.0}, plan::LayerStatic{0, 0, 1024.0}};
  b2.cpu_threads = 1;
  plan::OffloadPlan p_base;
  p_base.experts_per_layer = 4;
  p_base.rows_per_pass = 64;
  b2.cached_graph_plans = {p_base};

  plan::QuotedCandidate qc_host_kv;
  qc_host_kv.plan = p_base;
  qc_host_kv.candidate_id = "cand_kv_l0";
  qc_host_kv.fits = true;
  qc_host_kv.layer_overlays = {
      plan::LayerTrafficOverlay{0, /*write_kv_to_host=*/true, false, false, 0.0, std::nullopt, std::nullopt},
      plan::LayerTrafficOverlay{1, /*write_kv_to_host=*/false, false, false, 0.0, std::nullopt, std::nullopt}};

  plan::QuotedCandidate qc_gpu_kv;
  qc_gpu_kv.plan = p_base;
  qc_gpu_kv.candidate_id = "cand_kv_none";
  qc_gpu_kv.fits = true;
  qc_gpu_kv.layer_overlays = {
      plan::LayerTrafficOverlay{0, /*write_kv_to_host=*/false, false, false, 0.0, std::nullopt, std::nullopt},
      plan::LayerTrafficOverlay{1, /*write_kv_to_host=*/false, false, false, 0.0, std::nullopt, std::nullopt}};

  interfaces::LayerDims ld;
  ld.hidden = 64;
  plan::SpeedTable sp;
  std::string diag;
  for (int ctx = 0; ctx <= 16; ++ctx) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::rows;
    ms.precision = FLYX_DT_BF16;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.kernel = "k";
    ms.dims = ld;
    ms.cpu_threads = 1;
    ms.fixed_context_pos = ctx;
    for (int rows : {1, 16}) {
      ms.points.push_back(plan::MeasurementSeries::Point{rows, ctx, ctx, double(rows) * 10.0, 0.1 * rows, 0.1 * rows, 4, 0});
    }
    check(plan::insert_measurement_series(sp, ms, &diag), "overlay gpu series inserts");
  }
  plan::MeasurementSeries d2h;
  d2h.varies = plan::MeasurementSeries::Varies::bytes;
  d2h.device = interfaces::WorkStage::Device::pcie_d2h;
  d2h.host_memory_class = plan::HostMemoryClass::pinned;
  d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1024.0, 5.0, 5.0, 4, 1024});
  d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 16384.0, 80.0, 80.0, 4, 16384});
  check(plan::insert_measurement_series(sp, d2h, &diag), "overlay d2h series inserts");
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};

  auto layer_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.layer_index = layer;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = "k";
    g.flops = double(in.shape.rows) * 10.0;
    g.dims = ld;
    w.stages.push_back(g);
    if (in.placement.write_kv_to_host) {
      interfaces::WorkStage wb;
      wb.stage_id = "kv_wb";
      wb.device = interfaces::WorkStage::Device::pcie_d2h;
      wb.precision = FLYX_DT_BF16;
      wb.bytes = double(in.shape.rows) * 1024.0;
      wb.pinned_host = true;
      wb.depends_on.push_back(0);
      wb.dims = ld;
      w.stages.push_back(wb);
    }
    return w;
  };
  plan::TimeSource ts(sp, plan::BatchKind::single);
  plan::PassPricer pricer(b2, sp, plan::BatchKind::single, layer_fn, 1);
  plan::MoveCost moves(ts);
  plan::PlanDomain dom;
  dom.kind = plan::BatchKind::single;
  dom.rows_max = 8;
  dom.ctx_max = 8;
  std::string err;
  auto tbl = plan::PlanPrices::build(dom, std::vector<plan::QuotedCandidate>{qc_host_kv, qc_gpu_kv}, pricer, moves,
                                     plan::choose, &err, "overlay-test");
  check(tbl.has_value() && tbl->valid, "QuotedCandidate handoff prices builds (" + err + ")");
  if (tbl) {
    check(tbl->raw_layer_inputs.size() == 2, "both equal-experts QuotedCandidates preserved");
    check(tbl->raw_layer_inputs[0][0].write_kv_to_host && !tbl->raw_layer_inputs[0][1].write_kv_to_host,
          "per-layer write_kv_to_host set on layer 0 only (never blanket to layer 1)");
    check(!tbl->raw_layer_inputs[1][0].write_kv_to_host && !tbl->raw_layer_inputs[1][1].write_kv_to_host,
          "second equal-experts QuotedCandidate keeps write_kv_to_host=false");
    const auto p_host = plan::price_detailed(b2, qc_host_kv.plan, plan::make_single_key(4, 0), pricer, moves,
                                             b2.split_rules, false, &qc_host_kv);
    const auto p_gpu = plan::price_detailed(b2, qc_gpu_kv.plan, plan::make_single_key(4, 0), pricer, moves,
                                            b2.split_rules, false, &qc_gpu_kv);
    check(p_host.total.ok && p_gpu.total.ok && p_host.total.ms > p_gpu.total.ms + 1.0,
          "equal-experts QuotedCandidates with distinct per-layer KV writeback price differently");
    plan::PickScratch sc;
    tbl->init_scratch(sc);
    const auto p_gpu8 = plan::price_detailed(b2, qc_gpu_kv.plan, plan::make_single_key(8, 0), pricer, moves,
                                             b2.split_rules, false, &qc_gpu_kv);
    const auto picked = plan::pick_offload_plan(*tbl, plan::make_single_key(8, 0), sc);
    check(picked.plan != nullptr && sc.picked_candidate_index == 1 &&
              std::fabs(sc.picked_total_ms - p_gpu8.total.ms) <= 1e-9,
          "PlanPrices picks cheaper equal-experts QuotedCandidate instead of merging them");
  }
}

void exact_l2_quote_binding_and_no_host_kv_broadcast() {
  // Outward bills with mismatched prior_candidate_id are rejected.
  g_free_vram = 5ull << 30;
  test::ObservedMemoryTable full = quoted_table(/*with_return_bills=*/true);
  plan::BakedState wrong_start = baked();
  wrong_start.start_candidate_id = plan::format_candidate_id(
      1, 4, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
      std::nullopt, 999);
  std::string err;
  check(plan::CandidateSource::enumerate(wrong_start, full, &err).empty() &&
            err.find("start_candidate_id") != std::string::npos,
        "mismatched outward prior_candidate_id refuses explicitly");

  // Missing exact L2 return bill refuses (no expert-count-only fallback
  // even when baked.move_bytes has a matching (4 -> 8) entry!).
  test::ObservedMemoryTable no_return_tbl = quoted_table(/*with_return_bills=*/false);
  plan::BakedState with_count_fallback = baked();
  with_count_fallback.move_bytes = {plan::MoveByteQuote{4, 8, 0, 1ull << 30, false},
                                    plan::MoveByteQuote{0, 8, 0, 2ull << 30, false}};
  err.clear();
  check(plan::CandidateSource::enumerate(with_count_fallback, no_return_tbl, &err).empty() &&
            err.find("return quote") != std::string::npos,
        "missing exact L2 return quote refuses without falling back to baked.move_bytes");

  // Host-KV bill without per-layer kv_part cells (and without
  // explicit per-layer baked.layer_static placement) refuses instead of broadcasting
  // write_kv_to_host across all layers!
  auto host_kv_be = make_backend();
  host_kv_be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    s.device = 512ull << 20;
    s.host = 512ull << 20;
    s.pinned = 512ull << 20;  // bill_has_host_kv == true!
    s.device_positions = 1024;
    s.copies = 1;
    s.strata_from = 0;
    return s;
  };
  const std::string host_start_id = plan::format_candidate_id(
      1, 8, 1024, 1, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
      std::nullopt, 128);
  host_kv_be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
    plan::QuoteRequest r;
    r.layout = layout;
    r.layout.strata_from = 0;
    r.gpu_layers = 1;
    r.gpu_experts_per_layer = 8;
    r.rows_per_pass = 128;
    r.order = interfaces::PrefillOrder::pass_by_pass;
    r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    r.kv_full_precision_rows = 0;
    r.committed_sessions = 1;
    return std::vector<plan::QuoteRequest>{r};
  };
  test::ObservedMemoryTable no_kv_parts_tbl(std::move(host_kv_be));
  // Matrix has ONLY moe_expert cells — ZERO kv_part cells!
  TestMT::set_entries(no_kv_parts_tbl, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(no_kv_parts_tbl, shape);
  flyx_seq_layout host_layout{8192, 1024, FLYX_KV_AUTO, 2, 1, 0};
  plan::QuoteRequest stay_host;
  stay_host.layout = host_layout;
  stay_host.layout.strata_from = 0;
  stay_host.gpu_layers = 1;
  stay_host.gpu_experts_per_layer = 8;
  stay_host.rows_per_pass = 128;
  stay_host.order = interfaces::PrefillOrder::pass_by_pass;
  stay_host.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  stay_host.kv_full_precision_rows = 0;
  stay_host.committed_sessions = 1;
  stay_host.current_candidate_id = host_start_id;
  stay_host.source_layout = stay_host.layout;
  check(no_kv_parts_tbl.memory_needed(stay_host, &err).has_value(), "host-KV stay bill quotes at L2 (" + err + ")");
  plan::BakedState host_baked = baked();
  host_baked.start_candidate_id = host_start_id;
  err.clear();
  check(plan::CandidateSource::enumerate(host_baked, no_kv_parts_tbl, &err).empty() &&
            err.find("per-layer KV placement") != std::string::npos,
        "hosted-copy bill without per-layer copy widths refuses instead of broadcasting");

  // Pinned kv_part capacity cell with copies == 0 (primary host-KV split only):
  // MUST NOT infer write_kv_to_host or has_host_kv_copy!
  {
    auto split_be = make_backend();
    split_be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = 512ull << 20;
      s.host = 512ull << 20;
      s.pinned = 512ull << 20;
      s.device_positions = 1024;
      s.copies = 0;  // primary split only, no hosted copy
      s.strata_from = 0;
      return s;
    };
    const std::string split_start_id = plan::format_candidate_id(
        1, 8, 1024, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 128);
    split_be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
      plan::QuoteRequest r;
      r.layout = layout;
      r.layout.strata_from = 0;
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 8;
      r.rows_per_pass = 128;
      r.order = interfaces::PrefillOrder::pass_by_pass;
      r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      r.kv_full_precision_rows = 0;
      r.committed_sessions = 1;
      return std::vector<plan::QuoteRequest>{r};
    };
    test::ObservedMemoryTable split_tbl(std::move(split_be));
    auto entries = eight_experts();
    plan::MemoryEntry kvp;
    kvp.layer = 0;
    kvp.kind = plan::MemoryEntry::Kind::kv_part;
    kvp.location = plan::MemoryLocation::pinned_ram;
    kvp.bytes = 16384;
    kvp.borrowable = false;
    entries.push_back(kvp);
    TestMT::set_entries(split_tbl, std::move(entries));
    TestMT::set_size_calculator(split_tbl, shape);
    flyx_seq_layout split_layout{8192, 1024, FLYX_KV_AUTO, 2, 0, 0};
    plan::QuoteRequest stay_split = stay_host;
    stay_split.layout = split_layout;
    stay_split.current_candidate_id = split_start_id;
    stay_split.source_layout = stay_split.layout;
    err.clear();
    const auto split_need = split_tbl.memory_needed(stay_split, &err);
    check(split_need.has_value(), "primary-split kv_part stay quotes (" + err + ")");
    plan::BakedState split_baked = baked();
    split_baked.start_candidate_id = split_start_id;
    err.clear();
    const auto split_cands = plan::CandidateSource::enumerate(split_baked, split_tbl, &err);
    check(split_cands.size() == 1 && !split_cands[0].write_kv_to_host && !split_cands[0].has_host_kv_copy,
          "pinned kv_part capacity cell with hosted_copies=0 never infers write_kv_to_host or has_host_kv_copy (" +
              err + ")");
  }
}

void non_power_of_two_exact_fused_widths_preserved() {
  // Quote widths {1, 2, 3, 4, 5, 8} in MemoryTable: CandidateSource MUST
  // preserve exact non-power-of-two fused launch widths 3 and 5 (<= FLYX_MAX_ROWS),
  // PlanTable(fused_decode) picks exact launches of width 3 (1+2) and 5 (2+3)
  // while unquoted width 7 refuses with launch_too_wide, and PlanTable(single)
  // stays strictly on the power-of-two grid {1, 2, 4, 8}.
  g_free_vram = 8ull << 30;
  const std::string fused_start = plan::format_candidate_id(
      1, 8, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
      std::nullopt, 1);
  auto be = make_backend();
  be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
    std::vector<plan::QuoteRequest> out;
    for (int rows : {1, 2, 3, 4, 5, 8}) {
      plan::QuoteRequest r;
      r.layout = layout;
      r.layout.strata_from = 0;
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 8;
      r.rows_per_pass = rows;
      r.order = interfaces::PrefillOrder::pass_by_pass;
      r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      r.kv_full_precision_rows = 0;
      r.committed_sessions = 1;
      out.push_back(r);
    }
    return out;
  };
  be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(0), uint64_t(0)};
  };
  test::ObservedMemoryTable tbl(std::move(be));
  TestMT::set_entries(tbl, eight_experts());
  plan::MemorySizeCalculator shape;
  shape.moe_visits = 4;
  shape.topk = 2;
  shape.experts = 8;
  shape.expert_bytes = 1e6;
  TestMT::set_size_calculator(tbl, shape);
  flyx_seq_layout layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
  std::string err;
  // Quote outward bills from fused_start -> each width in {1,2,3,4,5,8} plus exact return bills to fused_start.
  for (int rows : {1, 2, 3, 4, 5, 8}) {
    plan::QuoteRequest r;
    r.layout = layout;
    r.layout.strata_from = 0;
    r.gpu_layers = 1;
    r.gpu_experts_per_layer = 8;
    r.rows_per_pass = rows;
    r.order = interfaces::PrefillOrder::pass_by_pass;
    r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    r.kv_full_precision_rows = 0;
    r.committed_sessions = 1;
    r.current_candidate_id = fused_start;
    r.source_layout = r.layout;
    auto out_q = tbl.memory_needed(r, &err);
    check(out_q.has_value(), "fused exact width outward quotes (" + err + ")");
    if (out_q && out_q->candidates[0].candidate_id != fused_start) {
      plan::QuoteRequest ret = r;
      ret.rows_per_pass = 1;
      ret.current_candidate_id = out_q->candidates[0].candidate_id;
      ret.source_layout = ret.layout;
      check(tbl.memory_needed(ret, &err).has_value(), "fused exact width return quotes (" + err + ")");
    }
  }

  plan::BakedState bk = baked();
  bk.start_candidate_id = fused_start;
  bk.end_candidate_id = fused_start;
  bk.session_kv_layouts = {{2048}};
  bk.layer_static = {plan::LayerStatic{0, 0, 0.0}};
  for (int rows : {1, 2, 3, 4, 5, 8}) {
    plan::OffloadPlan p;
    p.experts_per_layer = 8;
    p.rows_per_pass = rows;
    bk.cached_graph_plans.push_back(p);
  }
  const auto qs = plan::CandidateSource::enumerate(bk, tbl, &err);
  auto has_w = [&](int w) {
    return std::any_of(qs.begin(), qs.end(), [&](const plan::QuotedCandidate& q) { return q.plan.rows_per_pass == w; });
  };
  check(has_w(1) && has_w(2) && has_w(3) && has_w(4) && has_w(5) && has_w(8),
        "CandidateSource preserves exact non-power-of-two fused widths 3 and 5 alongside {1,2,4,8}");
  for (const auto& q : qs) {
    if (q.plan.rows_per_pass == 3 || q.plan.rows_per_pass == 5) {
      check(q.fused_exact_width_only, "non-power-of-two fused widths 3 and 5 tagged fused_exact_width_only");
    } else {
      check(!q.fused_exact_width_only, "power-of-two widths stay eligible for single-request tables");
    }
  }

  interfaces::LayerDims ld;
  ld.hidden = 64;
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  for (auto kind : {plan::BatchKind::single, plan::BatchKind::fused_decode}) {
    for (int ctx = 0; ctx <= 16; ++ctx) {
      plan::MeasurementSeries ms;
      ms.batch = kind;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.precision = FLYX_DT_BF16;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = "kf";
      ms.dims = ld;
      ms.cpu_threads = 1;
      ms.fixed_context_pos = ctx;
      for (int r : {1, 8}) {
        ms.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, 0.1 * r, 0.1 * r, 4, 0});
      }
      check(plan::insert_measurement_series(sp, ms, &diag), "fused width test gpu series inserts");
    }
  }
  sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};
  auto layer_fn = [ld](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = "kf";
    g.flops = double(in.shape.rows) * 10.0;
    g.dims = ld;
    w.stages.push_back(g);
    return w;
  };

  // Fused table picks exact widths 3 (1+2) and 5 (2+3), refuses unquoted width 7!
  plan::TimeSource fts(sp, plan::BatchKind::fused_decode);
  plan::PassPricer fpricer(bk, sp, plan::BatchKind::fused_decode, layer_fn, 1);
  plan::MoveCost fmoves(fts);
  plan::PlanDomain fdom{plan::BatchKind::fused_decode, 8, 16};
  auto ftbl = plan::PlanPrices::build(fdom, tbl, fpricer, fmoves, plan::choose, &err, "fused-exact-w");
  check(ftbl.has_value() && ftbl->valid, "fused table builds from MemoryTable (" + err + ")");
  if (ftbl) {
    plan::PickScratch sc;
    ftbl->init_scratch(sc);
    const std::array<plan::RequestShape, 2> r3 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{2, 2, 0}};
    const std::array<plan::RequestShape, 2> r5 = {plan::RequestShape{0, 2, 0}, plan::RequestShape{2, 3, 0}};
    const std::array<plan::RequestShape, 2> r7 = {plan::RequestShape{0, 3, 0}, plan::RequestShape{2, 4, 0}};
    const auto p3 = plan::pick_offload_plan(*ftbl, plan::make_work_key(r3), sc);
    const auto p5 = plan::pick_offload_plan(*ftbl, plan::make_work_key(r5), sc);
    const auto p7 = plan::pick_offload_plan(*ftbl, plan::make_work_key(r7), sc);
    check(p3.plan && p3.plan->rows_per_pass == 3 && p3.outward_quote && p3.return_quote,
          "fused lookup picks exact width 3 (1+2) with live outward/return quotes");
    check(p5.plan && p5.plan->rows_per_pass == 5 && p5.outward_quote && p5.return_quote,
          "fused lookup picks exact width 5 (2+3) with live outward/return quotes");
    check(p7 == plan::PickedPlan{nullptr, plan::NoPlanReason::launch_too_wide},
          "unquoted width 7 refuses with launch_too_wide (never rewrites width 8)");
  }

  // Single-request table skips fused_exact_width_only candidates (keeps {1,2,4,8} only).
  plan::TimeSource sts(sp, plan::BatchKind::single);
  plan::PassPricer spricer(bk, sp, plan::BatchKind::single, layer_fn, 1);
  plan::MoveCost smoves(sts);
  plan::PlanDomain sdom{plan::BatchKind::single, 8, 16};
  auto stbl = plan::PlanPrices::build(sdom, tbl, spricer, smoves, plan::choose, &err, "single-pow2");
  check(stbl.has_value() && stbl->valid, "single prices builds from MemoryTable (" + err + ")");
  if (stbl) {
    for (const auto& c : stbl->merged_candidates) {
      check(c.plan.rows_per_pass != 3 && c.plan.rows_per_pass != 5,
            "single-request prices stays on power-of-two width grid (excludes 3 and 5)");
    }
  }
  g_free_vram = 5ull << 30;
}

void stay_and_loan_two_admission_rules() {
  // Real-VRAM scenario (Section 3, 2026-12-06):
  // - free_vram = 1.0 GiB after R0=8 load at w=128 (shared_row_buffers=128).
  // - Steady stay (w=128, e=8, download=0, upload=0, return_bytes=0): fits_vram == true.
  // - Steady wide candidate (w=1024 or 2048): workspace 1.5..3.0 GiB > free_vram (1.0 GiB) -> fits_vram == false.
  // - Loan wide candidate (borrow_target="loan", e=4 or e=0): shrinks first, freeing 4 GiB (e=4) or 8 GiB (e=0):
  //   - At w=1024, ws=1.5 GiB, e=4 frees 4 GiB, return_fence=2 GiB:
  //     pre_shrink=0 <= 1.0 GiB, peak=1.5+2.0=3.5 GiB <= 1.0+4.0=5.0 GiB -> LOAN ADMITTED (even though fits_vram is false!).
  //   - At w=4096, ws=6.0 GiB, e=0 frees 8 GiB, return_fence=4 GiB:
  //     peak=6.0+4.0=10.0 GiB > 1.0+8.0=9.0 GiB -> DROPPED by fence!
  //   - Return bill (loan -> start_id) has upload_bytes = 4 GiB (> live free_vram 1.0 GiB before ws freed),
  //     so rb.fits_vram(1.0 GiB) is FALSE, yet loan enumerates because return leg is fenced in outward peak.
  const uint64_t free_vram = 1ull << 30;
  const std::string start_id = start_cand_id();
  test::FakeSizingProvider be;
  be.resource_snapshot = [free_vram]() -> std::optional<plan::MemoryTable::AvailableMemory> {
    plan::MemoryTable::AvailableMemory s;
    s.free_vram = free_vram;
    s.pinned_host_budget = 32ull << 30;
    s.pageable_host_budget = 32ull << 30;
    s.total_host_budget = 64ull << 30;
    return s;
  };
  be.main_model_memory = [](const plan::QuoteRequest& req) -> std::optional<plan::MemoryTable::MainModelMemory> {
    plan::MemoryTable::MainModelMemory m;
    m.device_bytes = (req.gpu_experts_per_layer >= 8 ? 10ull : req.gpu_experts_per_layer >= 4 ? 6ull : 2ull) << 30;
    return m;
  };
  be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    s.device = 512ull << 20;
    s.device_positions = 2048;
    return s;
  };
  be.workspace_quote = [](const plan::QuoteRequest& req) -> std::optional<uint64_t> {
    if (req.rows_per_pass == 128) return 256ull << 20;
    if (req.rows_per_pass == 1024) return 1536ull << 20;  // 1.5 GiB > 1.0 GiB free_vram
    if (req.rows_per_pass == 4096) return 6ull << 30;     // 6.0 GiB
    return uint64_t(req.rows_per_pass) * (2ull << 20);
  };
  be.move_bytes = [](const plan::QuoteRequest& req) {
    if (req.gpu_experts_per_layer == 8 && req.rows_per_pass == 128) {
      // If coming back from a loan, reload = (8 - from) GiB; wait: check current_candidate_id
      if (req.current_candidate_id && req.current_candidate_id->find("/E4/") != std::string::npos) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 4ull << 30};
      }
      if (req.current_candidate_id && req.current_candidate_id->find("/E0/") != std::string::npos) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 8ull << 30};
      }
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
    }
    const uint64_t evict = uint64_t(8 - req.gpu_experts_per_layer) << 30;
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{evict, 0ull};
  };

  auto issue_all = [&](bool with_loan_returns) {
    plan::MemorySizeCalculator shape;
    shape.moe_visits = 4;
    shape.topk = 2;
    shape.experts = 8;
    shape.expert_bytes = 1e6;
    test::ObservedMemoryTable tbl(be, eight_experts(), shape);
    flyx_seq_layout lay{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
    std::string err;

    auto mk = [&](int e, int r, std::optional<std::string> borrow, std::optional<uint64_t> ret_fence,
                  std::optional<std::string> prior) {
      plan::QuoteRequest req;
      req.layout = lay;
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = e;
      req.rows_per_pass = r;
      req.order = interfaces::PrefillOrder::pass_by_pass;
      req.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      req.committed_sessions = 1;
      req.borrow_target = std::move(borrow);
      req.return_bytes = ret_fence;
      req.current_candidate_id = std::move(prior);
      req.source_layout = lay;
      return req;
    };

    // 1. Stay at w=128, e=8.
    check(tbl.memory_needed(mk(8, 128, std::nullopt, std::nullopt, start_id), &err).has_value(), "stay quotes: " + err);
    // 2. Non-borrow wide candidate e=4, w=1024 (fits_vram must reject!).
    check(tbl.memory_needed(mk(4, 1024, std::nullopt, 2ull << 30, start_id), &err).has_value(),
          "steady wide quotes: " + err);
    // 3. Loan e=4 at w=1024 (return_fence=2 GiB): fits ordered peak (1.5+2.0 <= 1.0+4.0).
    auto l4 = tbl.memory_needed(mk(4, 1024, "loan", 2ull << 30, start_id), &err);
    check(l4.has_value(), "loan e=4 w=1024 quotes: " + err);
    // 4. Loan e=0 at w=4096 (return_fence=4 GiB): 6.0+4.0 = 10.0 GiB > 1.0+8.0 = 9.0 GiB -> refused by ordered peak!
    auto l0 = tbl.memory_needed(mk(0, 4096, "loan", 4ull << 30, start_id), &err);
    check(l0.has_value(), "loan e=0 w=4096 quotes: " + err);
    // 5. Loan e=8 (not < R0=8) must NEVER be admitted as loan even if borrow_target is set.
    check(tbl.memory_needed(mk(8, 1024, "loan", 0ull, start_id), &err).has_value(), "loan e=8 quotes: " + err);
    if (with_loan_returns) {
      if (l4) {
        check(tbl.memory_needed(mk(8, 128, std::nullopt, std::nullopt, l4->candidates[0].candidate_id), &err).has_value(),
              "loan e=4 return quotes: " + err);
      }
      if (l0) {
        check(tbl.memory_needed(mk(8, 128, std::nullopt, std::nullopt, l0->candidates[0].candidate_id), &err).has_value(),
              "loan e=0 return quotes: " + err);
      }
    }
    return tbl;
  };

  plan::BakedState bk = baked();
  bk.shared_row_buffers = 128;

  // Case A: end == start, loan return exists -> stay(w=128,e=8) + loan(w=1024,e=4); w=4096 dropped by fence!
  {
    auto tbl = issue_all(/*with_loan_returns=*/true);
    std::string err;
    auto qs = plan::CandidateSource::enumerate(bk, tbl.mt, &err);
    const auto* c128 = find_q(qs, 128, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
    const auto* c1024 = find_q(qs, 1024, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
    const auto* c4096 = find_q(qs, 4096, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
    check(c128 && c128->plan.experts_per_layer == 8 && c128->evict_bytes == 0,
          "stay admitted at w=128 e=8 (" + err + ")");
    check(c1024 && c1024->plan.experts_per_layer == 4 && c1024->evict_bytes == (4ull << 30) &&
              c1024->return_reload_bytes == (4ull << 30),
          "loan admitted at w=1024 e=4 with ordered peak + oversized return quote accepted");
    check(!c4096, "loan at w=4096 dropped because workspace + return fence exceeds free_vram + download");
  }

  // Case B: missing loan return quote -> loan refused (stay still enumerates).
  {
    auto tbl = issue_all(/*with_loan_returns=*/false);
    std::string err;
    auto qs = plan::CandidateSource::enumerate(bk, tbl.mt, &err);
    const auto* c1024 = find_q(qs, 1024, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
    check(!c1024, "loan without exact return quote is refused");
  }

  // Case C: end != start -> loan refused even with borrow-tagged bill & return bill.
  {
    auto tbl = issue_all(/*with_loan_returns=*/true);
    plan::BakedState bk_diff_end = bk;
    bk_diff_end.end_candidate_id = plan::format_candidate_id(
        1, 6, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 128);
    std::string err;
    auto qs = plan::CandidateSource::enumerate(bk_diff_end, tbl.mt, &err);
    const auto* c1024 = find_q(qs, 1024, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram);
    check(!c1024, "loan refused when end_candidate_id != start_candidate_id");
  }
}

}  // namespace

int main() {
  grid_and_eviction();
  tight_vram_drops_widths();
  unknown_refuses();
  non_residency_bills_skipped();
  shadow_and_table_build();
  loaded_stay_admission_and_per_layer_quoted_candidate_handoff();
  exact_l2_quote_binding_and_no_host_kv_broadcast();
  non_power_of_two_exact_fused_widths_preserved();
  stay_and_loan_two_admission_rules();
  return flyx::test::finish("candidate_source_test");
}
