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
#include "core/plan/plan_table.h"
#include "tests/common/check.h"

using namespace flyx;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static void set_entries(MemoryTable& t, std::vector<MemoryEntry> e) { t.set_entries(std::move(e)); }
  static void set_size_calculator(MemoryTable& t, MemorySizeCalculator s) { t.set_size_calculator(std::move(s)); }
  static std::optional<MemoryNeeded> quote_supported_candidates(const MemoryTable& t,
                                                                const MemoryTable::CandidatesToQuote& opts,
                                                                const flyx_seq_layout& layout, std::string* r) {
    return t.quote_supported_candidates(opts, layout, r);
  }
};
}  // namespace flyx::plan
using TestMT = flyx::plan::MemoryTableTestAccess;

namespace {

uint64_t g_free_vram = 9ull << 30;
std::optional<std::string> g_borrow_target;

plan::MemoryTable::Backend make_backend() {
  plan::MemoryTable::Backend be;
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
  // orders x cold paths at the test layout).
  be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
    std::vector<plan::QuoteRequest> out;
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
    // download = device to host (evict), upload = host to device (reload).
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
        uint64_t(8 - req.gpu_experts_per_layer) << 30, uint64_t(req.gpu_experts_per_layer) * (64ull << 20)};
  };
  return be;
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

plan::MemoryTable quoted_table() {
  g_borrow_target.reset();
  plan::MemoryTable full(make_backend());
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
  std::string reason;
  auto need = TestMT::quote_supported_candidates(full, opts, base_layout, &reason);
  check(need.has_value(), "grid quotes (" + reason + ")");
  return full;
}

plan::BakedState baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 8, 2048}};
  b.shared_row_buffers = 512;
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
  g_free_vram = 9ull << 30;
  plan::MemoryTable full = quoted_table();
  std::string reason;
  auto qs = plan::CandidateSource::enumerate(baked(), full, &reason);
  check(!qs.empty(), "grid enumerates (" + reason + ")");
  // Width grid holds powers of two only: 768 drops out.
  for (const auto& q : qs) {
    check(q.plan.rows_per_pass == 256 || q.plan.rows_per_pass == 512 || q.plan.rows_per_pass == 1024,
          "W = {1, 2, 4, ...} widths only");
    check(q.fits, "emitted candidates fit");
    check(!q.plan.own_row_buffers == (q.plan.rows_per_pass <= 512), "own_row_buffers = (w > shared width)");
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
  check(w256 && w256->reload_bytes == 4ull * (64ull << 20), "reload bytes are the upload quote");
  check(w256 && !w256->invalidates_graph, "no backend invalidation signal: graphs stay valid");
  // 3 widths x 2 orders x 2 cold paths.
  check(qs.size() == 12, "grid covers widths x orders x cold paths");
  check(std::string(plan::CandidateSource::implementation_name()) ==
            "width_grid_x_expert_eviction_x_cold_path_x_order",
        "the table records which implementation built the candidates");
}

void tight_vram_drops_widths() {
  g_free_vram = 4ull << 30;
  plan::MemoryTable full = quoted_table();
  auto qs = plan::CandidateSource::enumerate(baked(), full);
  // Only w = 256 with zero resident experts fits (2 + 1 + 1 = 4 GiB).
  check(!qs.empty(), "tight VRAM still enumerates the fitting width");
  for (const auto& q : qs) {
    check(q.plan.rows_per_pass == 256 && q.plan.experts_per_layer == 0, "wider widths drop when 0 experts fit");
  }
  g_free_vram = 1ull << 30;
  plan::MemoryTable empty = quoted_table();
  std::string reason;
  check(plan::CandidateSource::enumerate(baked(), empty, &reason).empty() && !reason.empty(),
        "nothing fits anywhere: refused naming the gap");
  g_free_vram = 9ull << 30;
}

void unknown_refuses() {
  plan::MemoryTable full = quoted_table();
  // Unknown shared width: the own_row_buffers flag would change execution.
  plan::BakedState no_shared = baked();
  no_shared.shared_row_buffers = 0;
  std::string reason;
  check(plan::CandidateSource::enumerate(no_shared, full, &reason).empty() && !reason.empty(),
        "unknown shared width refuses");
  // No issued bills: nothing to enumerate from.
  plan::MemoryTable bare(make_backend());
  check(plan::CandidateSource::enumerate(baked(), bare, &reason).empty() && !reason.empty(),
        "no authoritative bills refuses");
}

void non_residency_bills_skipped() {
  g_free_vram = 9ull << 30;
  g_borrow_target = "B1";
  plan::MemoryTable full(make_backend());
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
  plan::MemoryTable pre_open_tbl(make_backend());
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
  g_free_vram = 9ull << 30;
  // Shadow tables still enumerate unit candidates (shadow_only only blocks apply_plan).
  auto be = make_backend();
  plan::MemoryTable shadow_tbl(std::move(be), eight_experts(), [] {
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
  std::string reason;
  check(TestMT::quote_supported_candidates(shadow_tbl, opts, base_layout, &reason).has_value(),
        "shadow table quotes (" + reason + ")");
  const auto qs = plan::CandidateSource::enumerate(baked(), shadow_tbl, &reason);
  check(qs.size() == 2, "shadow table enumerates unit candidates (" + reason + ")");

  // Unquoted move bytes refuse naming the gap.
  auto unquoted_be = make_backend();
  unquoted_be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{std::nullopt, std::nullopt};
  };
  plan::MemoryTable unquoted_tbl(std::move(unquoted_be));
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
            unquoted_reason.find("move") != std::string::npos,
        "unquoted move bytes refuse naming move");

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
    for (int rows : {256, 512}) {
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
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 30, 1.0, 1.0, 2, &diag),
        "shrink point 1 inserts");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 8ull << 30, 8.0, 8.0, 2, &diag),
        "shrink point 2 inserts");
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
  auto table = plan::PlanTable::build(domain, shadow_tbl, pricer, moves, plan::choose, &missing, "candidate-source");
  check(table.has_value() && table->valid, "PlanTable::build(MemoryTable) succeeds (" + missing + ")");
  if (table) {
    check(std::string(table->seams.candidate_source) == plan::CandidateSource::implementation_name(),
          "PlanTable records CandidateSource implementation name");
  }
}

}  // namespace

int main() {
  grid_and_eviction();
  tight_vram_drops_widths();
  unknown_refuses();
  non_residency_bills_skipped();
  shadow_and_table_build();
  return flyx::test::finish("candidate_source_test");
}
