// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 speed-table ranking tests (CPU-only): dependency-ordered pricing of
// LayerWork stages by SpeedTable rates, L2 fake CandidateQuotes, anti-flap,
// BestCandidateTable/pick_candidate, and the lookup benchmark (--bench, local
// only, never a CI gate).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/plan/rank_candidates.h"
#include "core/plan/speed_table.h"
#include "models/llama/llama.h"
#include "models/qwen4exp/qwen4exp.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

// Allocations during pick_candidate must stay zero: count global new/delete
// while the flag is set (setup and reporting allocate with it off).
static bool g_count_allocs = false;
static int g_alloc_count = 0;
void* operator new(std::size_t n) {
  if (g_count_allocs) ++g_alloc_count;
  void* p = std::malloc(n);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t n) {
  if (g_count_allocs) ++g_alloc_count;
  void* p = std::malloc(n);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

plan::NominalHardware nominal_hw() {
  plan::NominalHardware hw;
  hw.vram_bytes_per_ms = 4e8;     // 400 GB/s
  hw.ram_bytes_per_ms = 3e7;      // 30 GB/s
  hw.gpu_flops_per_ms = 1e11;     // 100 TFLOPS BF16
  hw.gpu_flops_dtype = FLYX_DT_BF16;
  hw.cpu_flops_per_ms = 5e7;      // 50 GFLOPS per thread
  hw.cpu_flops_dtype = FLYX_DT_BF16;
  hw.cpu_threads = 8;
  hw.pcie_h2d_bytes_per_ms = 1.6e7;
  hw.pcie_d2h_bytes_per_ms = 1.6e7;
  hw.disk_read_bytes_per_ms = 3e6;
  hw.pcie_pinned = true;
  hw.copy_start_ms = 0.005;
  hw.sync_ms = 0.005;
  hw.graph_capture_ms = 0.5;
  return hw;
}

plan::SpeedTable test_speed() {
  plan::SpeedTable s = plan::SpeedTable::nominal_estimate(nominal_hw());
  s.version = 42;
  return s;
}

// The same table with every needed input labeled measurement: prices from it
// are authorized for execution.
plan::SpeedTable measured_speed() {
  plan::SpeedTable s = test_speed();
  s.vram_bytes_per_ms.counted_by = plan::TimeCountedBy::measurement;
  s.ram_bytes_per_ms.counted_by = plan::TimeCountedBy::measurement;
  for (auto& [k, v] : s.gpu_flops_per_ms) v.counted_by = plan::TimeCountedBy::measurement;
  for (auto& [k, v] : s.cpu_flops_per_ms) v.counted_by = plan::TimeCountedBy::measurement;
  for (auto* lane : {&s.pcie_bytes_per_ms.h2d_pinned, &s.pcie_bytes_per_ms.h2d_pageable,
                     &s.pcie_bytes_per_ms.d2h_pinned, &s.pcie_bytes_per_ms.d2h_pageable}) {
    for (auto& p : *lane) p.rate.counted_by = plan::TimeCountedBy::measurement;
  }
  s.disk_read_bytes_per_ms.counted_by = plan::TimeCountedBy::measurement;
  s.copy_start_ms.counted_by = plan::TimeCountedBy::measurement;
  s.sync_ms.counted_by = plan::TimeCountedBy::measurement;
  s.graph_capture_ms.counted_by = plan::TimeCountedBy::measurement;
  return s;
}

plan::Placement make_placement(int rows, interfaces::PassOrder order, interfaces::ColdPath cold) {
  plan::Placement p;
  p.gpu_layers = 2;
  p.gpu_experts_per_layer = 8;
  p.rows_per_pass = rows;
  p.order = order;
  p.cold_path = cold;
  p.gpu_kv_positions = 1 << 20;
  p.device_positions = 1 << 20;
  return p;
}

interfaces::LayerWorkInput layer_input(int layer, int rows, int pos, int rows_per_pass, bool streamed,
                                       const interfaces::ExpertRowCounts* expert_rows = nullptr) {
  interfaces::LayerWorkInput in;
  in.layer_index = layer;
  in.shape.rows = rows;
  in.shape.context_pos = pos;
  in.shape.rows_per_pass = rows_per_pass;
  in.shape.attention_q_tile_rows = 64;
  in.shape.cpu_threads = 8;
  in.shape.weight_dtype = FLYX_DT_BF16;
  in.shape.compute_dtype = FLYX_DT_BF16;
  in.shape.kv_dtype = FLYX_DT_BF16;
  in.placement.gpu_kv_positions = 1 << 20;
  in.placement.kv_bytes_per_pos = 0;  // computed from dims
  in.placement.stream_weights = streamed;
  in.expert_rows = expert_rows;
  return in;
}

models::llama::LlamaLayerDims llama_dims() {
  models::llama::LlamaLayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.sliding_window = 0;
  return d;
}

models::qwen4exp::Qwen4ExpLayerDims moe_dims() {
  models::qwen4exp::Qwen4ExpLayerDims d;
  d.hidden = 512;
  d.inter = 0;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.qsa_sink = 0;
  d.qsa_keep = 0;
  d.qsa_group = 0;
  d.n_experts = 8;
  d.top_k = 2;
  d.expert_inter = 256;
  return d;
}

plan::RankCandidateQuote make_quote(const std::string& id, const plan::Placement& pre, const plan::Placement& dec,
                                    std::vector<interfaces::LayerWork> pre_layers,
                                    std::vector<interfaces::LayerWork> dec_layers, uint64_t epoch = 1,
                                    const std::string& qid = "q1") {
  plan::RankCandidateQuote q;
  q.epoch = epoch;
  q.quote_id = qid;
  q.candidate_id = id;
  q.bytes_counted_by = plan::BytesCountedBy::backend_formula;
  q.prefill.placement = pre;
  q.prefill.capacity_known = true;
  q.prefill.fits = true;
  q.prefill.buffer_count = 2;
  q.prefill.layers = std::move(pre_layers);
  q.decode.placement = dec;
  q.decode.capacity_known = true;
  q.decode.fits = true;
  q.decode.buffer_count = 2;
  q.decode.layers = std::move(dec_layers);
  if (!(pre == dec)) {
    plan::SwitchEdgeQuote e;
    e.feasible = true;
    e.from_placement = pre;
    e.to_placement = dec;
    e.capacity_known = true;
    e.coexistence_peak_bytes = 0ULL;
    e.download_bytes = 0ULL;
    e.upload_bytes = 0ULL;
    e.return_bytes = 0ULL;
    q.prefill_to_decode = e;
  }
  return q;
}

std::vector<interfaces::LayerWork> llama_layers(int n, int rows, int pos, int width, bool streamed) {
  std::vector<interfaces::LayerWork> out;
  for (int l = 0; l < n; ++l) out.push_back(models::llama::llama_layer_work(layer_input(l, rows, pos, width, streamed),
                                                                           llama_dims()));
  return out;
}

const plan::OffloadCandidate* find_id(const std::vector<plan::OffloadCandidate>& v, const std::string& id) {
  for (const auto& c : v) {
    if (c.candidate_id == id) return &c;
  }
  return nullptr;
}

bool refused_with(const std::vector<plan::RejectedCandidate>& refused, const std::string& want) {
  for (const auto& f : refused) {
    if (f.reason.find(want) != std::string::npos) return true;
  }
  return false;
}

const interfaces::WorkStage* find_stage(const interfaces::LayerWork& w, const std::string& id) {
  for (const auto& s : w.stages) {
    if (s.stage_id == id) return &s;
  }
  return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;

  {  // 1. Wide prefill picks layer_by_layer vertical streaming.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 4096;
    in.workload.remaining_decode = 0;
    in.cpu_threads = 8;
    const plan::Placement pbp = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::gpu_reads_ram);
    const plan::Placement lbl = make_placement(1024, interfaces::PassOrder::layer_by_layer,
                                               interfaces::ColdPath::gpu_reads_ram);
    in.candidates.push_back(make_quote("pbp", pbp, pbp, llama_layers(2, 1024, 0, 1024, true), {}));
    in.candidates.push_back(make_quote("lbl", lbl, lbl, llama_layers(2, 1024, 0, 1024, true), {}));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 2, "wide streamed prefill ranks both orders");
    if (ranked.size() == 2) {
      check(ranked[0].candidate_id == "lbl", "wide prefill picks layer_by_layer: weights upload once, not per pass");
      check(*ranked[0].whole_ms < *ranked[1].whole_ms, "vertical streaming is strictly cheaper here");
      check(ranked[0].has_estimates, "physics estimates rank, labeled has_estimates");
      check(!ranked[0].authorized_for_execution, "estimates never authorize execution");
    }
    check(plan::rank_candidates(in) == ranked, "ranking twice gives the identical list");
  }

  {  // 2. 1-row decode picks resident layers + CPU experts.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 0;
    in.workload.remaining_decode = 512;
    in.workload.decode_rows = 1;
    in.workload.tokens_per_round = 1;
    in.cpu_threads = 8;
    interfaces::ExpertRowCounts routing = interfaces::ExpertRowCounts::uniform_estimate(2, 8, 1.0, 2);
    auto decode_layers = [&](bool streamed) {
      std::vector<interfaces::LayerWork> out;
      for (int l = 0; l < 2; ++l) {
        auto li = layer_input(l, 1, 1024, 1, streamed, &routing);
        li.placement.cold_path = interfaces::ColdPath::cpu;
        li.placement.gpu_experts = {0, 1, 2, 3};
        li.placement.cold_expert_indices = {4, 5, 6, 7};
        out.push_back(models::qwen4exp::qwen4exp_layer_work(li, moe_dims()));
      }
      return out;
    };
    const plan::Placement res = make_placement(1, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::cpu);
    const plan::Placement off = make_placement(1, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::cpu);
    plan::RankCandidateQuote a = make_quote("resident-cpu", res, res, {}, decode_layers(false), 1, "q1");
    plan::RankCandidateQuote b = make_quote("streamed-cpu", off, off, {}, decode_layers(true), 1, "q2");
    in.candidates.push_back(a);
    in.candidates.push_back(b);
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 2, "1-row decode ranks both expert paths");
    if (ranked.size() == 2)
      check(ranked[0].candidate_id == "resident-cpu", "1-row decode picks resident layers + CPU experts");
    const auto* winner = find_id(ranked, "resident-cpu");
    check(winner && winner->ms_per_token > 0, "decode prices a positive ms_per_token");
    bool has_cpu_stage = false;
    for (const auto& lw : a.decode.layers) {
      if (find_stage(lw, "moe_cpu")) has_cpu_stage = true;
    }
    check(has_cpu_stage, "resident-cpu prices its CPU experts (moe_cpu stage)");
  }

  {  // 3. Longer context allows more offload: resident wins short, only the
    // offloaded candidate fits long (L2 fake quotes encode the fit).
    auto run_at = [&](int prompt_rows, bool resident_fits) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = prompt_rows;
      in.cpu_threads = 8;
      const plan::Placement res = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::gpu_reads_ram);
      const plan::Placement off = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::cpu);
      plan::RankCandidateQuote r = make_quote("resident", res, res, llama_layers(2, 1024, 0, 1024, false), {});
      plan::RankCandidateQuote o = make_quote("offloaded", off, off, llama_layers(2, 1024, 0, 1024, true), {});
      r.prefill.fits = resident_fits;
      in.candidates.push_back(r);
      in.candidates.push_back(o);
      return plan::rank_candidates(in);
    };
    const auto short_ranked = run_at(1024, true);
    check(find_id(short_ranked, "resident") && short_ranked[0].candidate_id == "resident",
          "short context ranks resident first");
    const auto long_ranked = run_at(65536, false);
    check(find_id(long_ranked, "offloaded") && !find_id(long_ranked, "resident"),
          "long context leaves only the offloaded candidate ranked");
  }

  {  // 4. First layer's weight upload and GPU compute do NOT overlap.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                             interfaces::ColdPath::gpu_reads_ram);
    auto layers = llama_layers(1, 1024, 0, 1024, true);
    const interfaces::WorkStage* up = find_stage(layers[0], "weight_upload");
    const interfaces::WorkStage* front = find_stage(layers[0], "attn_qkv");
    check(up && front, "streamed layer has an upload and a front stage");
    in.candidates.push_back(make_quote("streamed", p, p, std::move(layers), {}));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "single streamed layer ranks");
    if (ranked.size() == 1 && up && front) {
      const double upload_ms = up->bytes / 1.6e7 + 0.005;
      const double front_ms = std::max(front->bytes / 4e8, front->flops / 1e11);
      check(*ranked[0].prefill_ms >= upload_ms + front_ms - 1e-9,
            "first layer prices upload before compute: no overlap");
    }
  }

  {  // 5. Host memory contention: CPU compute, PCIe copies, and host staging
    // share one host-RAM timeline while the concurrent rate is unknown.
    auto contended_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      auto add = [&](const char* id, interfaces::WorkStage::Device dev, double bytes, double flops) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.device = dev;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        s.flops = flops;
        w.stages.push_back(s);
        return int(w.stages.size()) - 1;
      };
      const int front = add("front", interfaces::WorkStage::Device::gpu, 1e3, 1e6);
      const int a = add("x_d2h", interfaces::WorkStage::Device::pcie_d2h, 1.6e8, 0);
      const int b = add("x_cpu", interfaces::WorkStage::Device::cpu, 0, 4e9);
      const int m = add("x_merge", interfaces::WorkStage::Device::gpu, 0, 0);
      w.stages[size_t(a)].depends_on.push_back(front);
      w.stages[size_t(b)].depends_on.push_back(front);
      w.stages[size_t(m)].depends_on.push_back(a);
      w.stages[size_t(m)].depends_on.push_back(b);
      w.stages[size_t(m)].needs_sync = true;
      return w;
    };
    auto run_with = [&](plan::SpeedTable speed) {
      plan::RankInputs in;
      in.speed = std::move(speed);
      in.workload.prompt_rows = 256;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                         interfaces::ColdPath::gpu_reads_ram);
      std::vector<interfaces::LayerWork> layers{contended_layers()};
      in.candidates.push_back(make_quote("contended", p, p, std::move(layers), {}));
      return plan::rank_candidates(in);
    };
    const auto shared = run_with(test_speed());
    plan::SpeedTable known = test_speed();
    known.concurrent_ram_bytes_per_ms.value = 3e7;
    known.concurrent_ram_bytes_per_ms.counted_by = plan::TimeCountedBy::measurement;
    const auto separate = run_with(known);
    check(shared.size() == 1 && separate.size() == 1, "contention fixture ranks under both tables");
    if (shared.size() == 1 && separate.size() == 1) {
      // Shared: 10.001 (copy) + 10 (cpu) serial; separate: max of the two.
      check(*shared[0].prefill_ms >= 20.0, "unknown concurrent rate serializes host-RAM users strictly");
      check(*separate[0].prefill_ms <= 11.0, "known concurrent rate lets CPU compute overlap the copy");
      check(*shared[0].prefill_ms > *separate[0].prefill_ms + 5.0, "contention is modeled, not assumed away");
    }
  }

  {  // 6. Anti-flap: (a) short requests never switch, (b) a mid-request
    // bucket crossing switches once, (c) no switch back afterwards, with no
    // double-deducted return cost.
    const plan::SwitchEval short_req = plan::evaluate_switch(10.0, 9.0, 5.0, 0.0, 1.0);
    check(!short_req.should_switch && short_req.conservative_net_saving < 0, "(a) a short request does not switch");
    const plan::SwitchEval crossing = plan::evaluate_switch(100.0, 60.0, 5.0, 2.0, 3.0);
    check(crossing.should_switch && near(crossing.conservative_net_saving, 30.0),
          "(b) a mid-request bucket crossing switches once");
    // The switch already hands VRAM back inside switch_ms: incremental is zero.
    const plan::SwitchEval no_double = plan::evaluate_switch(100.0, 60.0, 5.0, 0.0, 3.0);
    check(no_double.should_switch && near(no_double.conservative_net_saving, 32.0),
          "(c) the return inside switch_ms is never deducted twice");
    const plan::SwitchEval back = plan::evaluate_switch(60.0, 100.0, 5.0, 2.0, 3.0);
    check(!back.should_switch, "(c) no switch back afterwards");
  }

  {  // 7. Unknown required costs refuse as incomplete estimates, never ranked.
    auto run_missing = [&](plan::SpeedTable speed, bool graph_switch) {
      plan::RankInputs in;
      in.speed = std::move(speed);
      in.workload.prompt_rows = 1024;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                         interfaces::ColdPath::gpu_reads_ram);
      // A CPU attention segment, so the merge/sync path is priced too.
      auto li = layer_input(0, 1024, 0, 1024, true);
      li.placement.cpu_kv_begin = 0;
      li.placement.cpu_kv_end = 512;
      std::vector<interfaces::LayerWork> layers{models::llama::llama_layer_work(li, llama_dims())};
      plan::RankCandidateQuote q = make_quote("needs-cost", p, p, std::move(layers), {});
      if (graph_switch) {
        plan::SwitchEdgeQuote e;
        e.feasible = true;
        e.from_placement = p;
        e.to_placement = p;
        e.capacity_known = true;
        e.coexistence_peak_bytes = 0ULL;
        e.download_bytes = 0ULL;
        e.upload_bytes = 0ULL;
        e.return_bytes = 0ULL;
        e.needs_graph_capture = true;
        q.current_to_prefill = e;
        in.has_current = true;
        in.current_placement = p;
      }
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      plan::SpeedTable s = test_speed();
      s.copy_start_ms.counted_by = plan::TimeCountedBy::unknown;
      const auto [ranked, refused] = run_missing(s, false);
      check(ranked.empty() && refused_with(refused, "incomplete estimate"),
            "unknown copy_start_ms refuses as an incomplete estimate, never ranked");
    }
    {
      plan::SpeedTable s = test_speed();
      s.sync_ms.counted_by = plan::TimeCountedBy::unknown;
      const auto [ranked, refused] = run_missing(s, false);
      check(ranked.empty() && refused_with(refused, "incomplete estimate"),
            "unknown sync_ms refuses as an incomplete estimate, never ranked");
    }
    {
      plan::SpeedTable s = test_speed();
      s.graph_capture_ms.counted_by = plan::TimeCountedBy::unknown;
      const auto [ranked, refused] = run_missing(s, true);
      check(ranked.empty() && refused_with(refused, "incomplete estimate"),
            "unknown graph_capture_ms refuses as an incomplete estimate, never ranked");
    }
  }

  {  // 9. BestCandidateTable / pick_candidate: lookup, invalidation, steps,
    // zero heap allocations, and no full scan.
    auto scored = [](const std::string& id, int rows, double sw, double dec, double pre) {
      plan::OffloadCandidate c;
      c.candidate_id = id;
      c.quote_epoch = 7;
      c.quote_id = id;
      c.rows_per_pass = rows;
      c.switch_ms = sw;
      c.decode_ms = dec;
      c.prefill_ms = pre;
      c.whole_ms = sw + dec + pre;
      return c;
    };
    // A: fixed 10, per-row 0.05. B: fixed 30, per-row 0.01 (build rows 1024).
    std::vector<plan::OffloadCandidate> ranked{scored("B", 1024, 10.0, 20.0, 10.24),
                                               scored("A", 256, 4.0, 6.0, 51.2)};
    for (int i = 0; i < 100; ++i) ranked.push_back(scored("F" + std::to_string(i), 256, 500.0, 500.0, 500.0));
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.workload.remaining_decode = 128;
    in.gates.min_tokens_per_second = 50;
    in.cpu_threads = 8;
    plan::BestCandidateTable table = plan::build_best_candidate_table(ranked, in, 1024, 8192);
    check(table.valid, "table builds from a ranking");
    const uint64_t table_ver = test_speed().version;
    auto query = [&](int prompt, double min_tok_s) {
      plan::PickQuery q;
      q.workload = in.workload;
      q.workload.prompt_rows = prompt;
      q.gates = in.gates;
      q.gates.min_tokens_per_second = min_tok_s;
      q.has_current = in.has_current;
      q.current_placement = in.current_placement;
      q.speed_table_version = table_ver;
      q.quote_epoch = 7;
      return q;
    };
    {
      const plan::PickResult r = plan::pick_candidate(table, query(1024, 50));
      check(r.valid, "lookup at the build workload is valid");
      const auto* e = plan::pick_entry(table, r);
      check(e && e->candidate_id == "B", "lookup at build rows picks the cheapest (B)");
      check(r.steps_taken <= plan::kPickMaxSteps, "fixed bounded step count");
      check(r.quote_epoch == 7, "pick returns the winning epoch");
      check(r.quote_id == "B", "pick returns a non-empty string_view quote_id into the winning entry");
    }
    {  // Crossing buckets: cheap-fixed A wins short, cheap-scaling B wins long.
      const plan::PickResult short_r = plan::pick_candidate(table, query(256, 50));
      const plan::PickResult long_r = plan::pick_candidate(table, query(2048, 50));
      const auto* se = plan::pick_entry(table, short_r);
      const auto* le = plan::pick_entry(table, long_r);
      check(short_r.valid && se && se->candidate_id == "A", "short prompt crosses to A inside its bucket");
      check(long_r.valid && le && le->candidate_id == "B", "long prompt crosses to B inside its bucket");
    }
    {
      plan::PickQuery q = query(1024, 50);
      q.speed_table_version = 43;
      check(!plan::pick_candidate(table, q).valid, "a new speed-table version invalidates the table");
      q = query(1024, 50);
      q.quote_epoch = 8;
      check(!plan::pick_candidate(table, q).valid, "a new quote epoch invalidates the table");
      q = query(1024, 50);
      q.has_current = true;
      check(!plan::pick_candidate(table, q).valid, "a changed current placement invalidates the table");
      q = query(1024, 50);
      q.workload.remaining_decode = 64;
      check(!plan::pick_candidate(table, q).valid, "a changed workload remainder invalidates the table");
    }
    {
      g_count_allocs = true;
      g_alloc_count = 0;
      const plan::PickResult r = plan::pick_candidate(table, query(1024, 50));
      const int allocs = g_alloc_count;
      g_count_allocs = false;
      check(r.valid && allocs == 0, "pick_candidate performs zero heap allocations");
      check(r.steps_taken <= plan::kPickMaxSteps, "no full scan: 102 ranked entries, bounded steps");
    }
  }

  {  // 11. measured_stage_ms: context matching, whole-layer counting, gaps.
    auto run_with_samples = [&](plan::SpeedTable speed) {
      plan::RankInputs in;
      in.speed = std::move(speed);
      in.workload.prompt_rows = 256;
      in.workload.reused_prefix = 5000;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                         interfaces::ColdPath::gpu_reads_ram);
      in.candidates.push_back(make_quote("m", p, p, llama_layers(1, 256, 5000, 256, false), {}));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::WiderIsSlower> anomalies;
      auto ranked = plan::rank_candidates(in, &refused, &anomalies);
      return std::tuple(ranked, refused, anomalies);
    };
    const std::string pkey = plan::placement_key(
        make_placement(256, interfaces::PassOrder::pass_by_pass, interfaces::ColdPath::gpu_reads_ram));
    // (a) A short-context sample never replaces a long-context stage.
    plan::SpeedTable short_sample = test_speed();
    {
      plan::MeasuredStageSample s;
      s.placement_key = pkey;
      s.device = interfaces::WorkStage::Device::gpu;
      s.min_context_pos = 0;
      s.max_context_pos = 1000;
      s.min_rows = 1;
      s.max_rows = 4096;
      s.covered_stages = {"attn_gpu"};
      s.ms = 0.001;
      s.sample_count = 4;
      short_sample.measured_stage_ms.push_back(s);
    }
    const auto [short_ranked, short_refused, short_anomalies] = run_with_samples(short_sample);
    const auto [bare_ranked, bare_refused, bare_anomalies] = run_with_samples(test_speed());
    check(short_ranked.size() == 1 && bare_ranked.size() == 1, "both price the long-context pass");
    if (short_ranked.size() == 1 && bare_ranked.size() == 1)
      check(near(*short_ranked[0].prefill_ms, *bare_ranked[0].prefill_ms, 1e-9),
            "(a) a short-context sample does NOT replace a long-context stage");
    // (b) A whole-layer sample declaring its covered stages counts ONCE.
    plan::SpeedTable whole_sample = test_speed();
    {
      plan::MeasuredStageSample s;
      s.placement_key = pkey;
      s.device = interfaces::WorkStage::Device::gpu;
      s.min_context_pos = 4000;
      s.max_context_pos = 6000;
      s.min_rows = 1;
      s.max_rows = 4096;
      s.layer_index = 0;
      s.covered_stages = {"attn_qkv", "attn_gpu", "attn_o", "kv_writeback", "ffn"};
      s.ms = 0.01;
      s.sample_count = 8;
      whole_sample.measured_stage_ms.push_back(s);
    }
    const auto [whole_ranked, whole_refused, whole_anomalies] = run_with_samples(whole_sample);
    check(whole_ranked.size() == 1, "whole-layer sample still ranks");
    if (whole_ranked.size() == 1 && bare_ranked.size() == 1) {
      check(near(*whole_ranked[0].prefill_ms, 0.01, 1e-9),
            "(b) a whole-layer sample is counted ONCE, never added on top of covered stages");
      check(*whole_ranked[0].prefill_ms < *bare_ranked[0].prefill_ms,
            "(b) the measurement replaces the covered formula sum");
    }
    // (c) A formula-vs-measurement gap records an anomaly; ranking uses it.
    plan::SpeedTable gap_sample = test_speed();
    {
      plan::MeasuredStageSample s;
      s.placement_key = pkey;
      s.device = interfaces::WorkStage::Device::gpu;
      s.min_context_pos = 4000;
      s.max_context_pos = 6000;
      s.min_rows = 1;
      s.max_rows = 4096;
      s.layer_index = 0;
      s.covered_stages = {"attn_gpu"};
      s.ms = 0.001;
      s.sample_count = 8;
      gap_sample.measured_stage_ms.push_back(s);
    }
    const auto [gap_ranked, gap_refused, gap_anomalies] = run_with_samples(gap_sample);
    check(gap_ranked.size() == 1 && !gap_anomalies.empty(), "(c) a formula gap records an anomaly");
    if (!gap_anomalies.empty())
      check(gap_anomalies[0].is_formula_gap && gap_anomalies[0].stage_id == "attn_gpu",
            "(c) the anomaly names the mismatching stage");
    if (gap_ranked.size() == 1 && bare_ranked.size() == 1)
      check(*gap_ranked[0].prefill_ms < *bare_ranked[0].prefill_ms,
            "(c) ranking uses the measurement, not the slower formula");
  }

  {  // 12. Changed source/resources after prefill issue a NEW (epoch,
    // quote_id): remaining decode, switch peak, and return re-priced, gates
    // re-checked, while the OLD quote stays completely unchanged.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.workload.remaining_decode = 256;
    in.workload.decode_rows = 1;
    in.workload.tokens_per_round = 1;
    in.cpu_threads = 8;
    in.gates.min_tokens_per_second = 10;  // both old decodes pass; the requote below fails it
    const plan::Placement pre = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::gpu_reads_ram);
    const plan::Placement fast = make_placement(1, interfaces::PassOrder::pass_by_pass,
                                                interfaces::ColdPath::gpu_reads_ram);
    const plan::Placement slow = make_placement(1, interfaces::PassOrder::pass_by_pass,
                                                interfaces::ColdPath::cpu);
    plan::RankCandidateQuote old = make_quote("c", pre, fast, llama_layers(2, 1024, 0, 1024, false),
                                          llama_layers(2, 1, 1024, 1, false), 1, "q1");
    in.candidates.push_back(old);
    const auto old_ranked = plan::rank_candidates(in);
    check(old_ranked.size() == 1, "old quote ranks under the floor");
    // Post-prefill: streamed, CPU-heavy decode under a new epoch.
    plan::PhaseQuote new_decode;
    new_decode.placement = slow;
    new_decode.capacity_known = true;
    new_decode.fits = true;
    new_decode.buffer_count = 1;
    {
      interfaces::ExpertRowCounts routing = interfaces::ExpertRowCounts::uniform_estimate(2, 8, 1.0, 2);
      for (int l = 0; l < 2; ++l) {
        auto li = layer_input(l, 1, 2048, 1, true, &routing);
        li.placement.cold_path = interfaces::ColdPath::cpu;
        new_decode.layers.push_back(models::qwen4exp::qwen4exp_layer_work(li, moe_dims()));
      }
    }
    plan::SwitchEdgeQuote edge;
    edge.feasible = true;
    edge.from_placement = pre;
    edge.to_placement = slow;
    edge.capacity_known = true;
    edge.coexistence_peak_bytes = 0ULL;
    edge.download_bytes = 1ULL << 30;
    edge.upload_bytes = 1ULL << 30;
    edge.return_bytes = 1ULL << 30;
    const plan::RankCandidateQuote fresh =
        plan::requote_decode_after_prefill(old, std::move(new_decode), edge, 2, "q5");
    check(old.epoch == 1 && old.quote_id == "q1", "the OLD (epoch, quote_id) is never mutated in place");
    check(fresh.epoch == 2 && fresh.quote_id == "q5", "the requote carries a NEW (epoch, quote_id)");
    check(fresh.decode.layers.size() == 2 && old.decode.layers.size() == 2, "decode re-priced under the new quote");
    check(fresh.prefill_to_decode && fresh.prefill_to_decode->return_bytes &&
              *fresh.prefill_to_decode->return_bytes == (1ULL << 30),
          "switch peak and return re-quoted on the new quote");
    {
      plan::RankInputs in2 = in;
      in2.candidates = {fresh};
      in2.gates.min_tokens_per_second = 1e9;  // nothing this slow passes
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in2, &refused);
      check(ranked.empty() && refused_with(refused, "decode floor"),
            "gates are re-checked on the new quote");
    }
  }

  {  // 13. Amendment 4: a table built for a lower min_tokens_per_second (or
    // different relative gates) is NEVER reused for a higher/stricter one.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.workload.remaining_decode = 64;
    in.gates.min_tokens_per_second = 100;
    in.cpu_threads = 8;
    plan::OffloadCandidate c;
    c.candidate_id = "g";
    c.quote_epoch = 9;
    c.quote_id = "g";
    c.whole_ms = 12.0;
    c.prefill_ms = 8.0;
    c.decode_ms = 3.0;
    c.switch_ms = 1.0;
    plan::BestCandidateTable table = plan::build_best_candidate_table({c}, in, 1024, 8192);
    auto q_with = [&](double min_tok_s, double dec_bar, double ttft_bar) {
      plan::PickQuery q;
      q.workload = in.workload;
      q.gates.min_tokens_per_second = min_tok_s;
      q.gates.chat_decode_ms_per_token = dec_bar;
      q.gates.chat_ttft_ms = ttft_bar;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 9;
      return q;
    };
    check(plan::pick_candidate(table, q_with(100, 0, 0)).valid, "the exact gate set hits");
    check(!plan::pick_candidate(table, q_with(200, 0, 0)).valid,
          "a higher min_tokens_per_second never reuses the lower table");
    {
      plan::RankInputs in2 = in;
      in2.gates.chat_decode_ms_per_token = 0.5;
      plan::BestCandidateTable t2 = plan::build_best_candidate_table({c}, in2, 1024, 8192);
      plan::PickQuery q;
      q.workload = in2.workload;
      q.gates.chat_decode_ms_per_token = 0.6;  // stricter bar
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 9;
      check(!plan::pick_candidate(t2, q).valid, "a stricter relative gate never reuses the table");
    }
  }

  {  // Estimates rank labeled; measurement authorizes execution.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 256;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                             interfaces::ColdPath::gpu_reads_ram);
    in.candidates.push_back(make_quote("e", p, p, llama_layers(1, 256, 0, 256, false), {}));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1 && ranked[0].has_estimates && !ranked[0].authorized_for_execution,
          "physics estimates rank labeled, never authorized");
    plan::RankInputs in2 = in;
    in2.speed = measured_speed();
    in2.candidates[0].bytes_counted_by = plan::BytesCountedBy::measurement;
    const auto ranked2 = plan::rank_candidates(in2);
    check(ranked2.size() == 1 && !ranked2[0].has_estimates && ranked2[0].authorized_for_execution,
          "measurement-backed prices authorize execution");
  }

  {  // ttft_ms with BOTH switch edges: never double-counts prefill_to_decode.
    // Remaining == 0 skips prefill_to_decode entirely.
    auto both_edges_inputs = [&](int remaining) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = 1024;
      in.workload.remaining_decode = remaining;
      in.workload.decode_rows = 1;
      in.workload.tokens_per_round = 1;
      in.cpu_threads = 8;
      const plan::Placement cur = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::gpu_reads_ram);
      const plan::Placement pre = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::gpu_reads_ram);
      const plan::Placement dec = make_placement(1, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::gpu_reads_ram);
      plan::RankCandidateQuote q = make_quote("both", pre, dec, llama_layers(1, 1024, 0, 1024, true),
                                              llama_layers(1, 1, 1024, 1, true), 1, "qb");
      auto edge = [&](const plan::Placement& from, const plan::Placement& to) {
        plan::SwitchEdgeQuote e;
        e.feasible = true;
        e.from_placement = from;
        e.to_placement = to;
        e.capacity_known = true;
        e.coexistence_peak_bytes = 0ULL;
        e.download_bytes = 100ULL << 20;
        e.upload_bytes = 100ULL << 20;
        e.return_bytes = 0ULL;
        return e;
      };
      q.current_to_prefill = edge(cur, pre);
      // prefill_to_decode is already present from make_quote with zero bytes;
      // give it real bytes to make any double count visible.
      q.prefill_to_decode = edge(pre, dec);
      in.has_current = true;
      in.current_placement = cur;
      in.candidates.push_back(std::move(q));
      return in;
    };
    {
      plan::RankInputs in = both_edges_inputs(64);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.size() == 1, "both-edges candidate ranks");
      if (ranked.size() == 1) {
        const double edge_ms = 2.0 * (100.0 * (1 << 20) / 1.6e7 + 0.005);
        check(near(ranked[0].switch_ms, 2.0 * edge_ms, 1e-9), "switch_ms prices each edge once");
        check(near(ranked[0].ttft_ms, ranked[0].switch_ms + *ranked[0].prefill_ms, 1e-9),
              "ttft_ms never counts prefill_to_decode twice");
        check(near(ranked[0].ttft_ms, 2.0 * edge_ms + *ranked[0].prefill_ms, 1e-9),
              "ttft_ms follows the real path: current switch + prefill + decode switch");
      }
    }
    {
      plan::RankInputs in = both_edges_inputs(0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.size() == 1, "remaining == 0 ranks without decode");
      if (ranked.size() == 1) {
        const double c2p = 100.0 * (1 << 20) / 1.6e7 + 0.005 + 100.0 * (1 << 20) / 1.6e7 + 0.005;
        check(near(ranked[0].switch_ms, c2p, 1e-9), "remaining == 0 skips prefill_to_decode");
        check(near(ranked[0].ttft_ms, ranked[0].switch_ms + *ranked[0].prefill_ms, 1e-9),
              "ttft_ms without decode is the current switch plus prefill");
      }
    }
  }

  {  // OffloadCandidate carries BOTH priced placements, kept distinct.
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.workload.remaining_decode = 64;
    in.workload.decode_rows = 1;
    in.workload.tokens_per_round = 1;
    in.cpu_threads = 8;
    const plan::Placement pre = make_placement(1024, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::gpu_reads_ram);
    plan::Placement dec = pre;
    dec.rows_per_pass = 1;
    dec.cold_path = interfaces::ColdPath::cpu;
    in.candidates.push_back(make_quote("split", pre, dec, llama_layers(2, 1024, 0, 1024, false),
                                       llama_layers(2, 1, 1024, 1, false), 3, "qs"));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "split-placement candidate ranks");
    if (ranked.size() == 1) {
      check(ranked[0].prefill == pre && ranked[0].decode == dec, "prefill and decode placements populated");
      check(!(ranked[0].prefill == ranked[0].decode), "prefill and decode placements stay distinct");
      check(ranked[0].gpu_layers == pre.gpu_layers &&
                ranked[0].gpu_experts_per_layer == pre.gpu_experts_per_layer &&
                ranked[0].rows_per_pass == pre.rows_per_pass,
            "scalar residency fields still track the prefill placement");
    }
  }

  {  // Weight-streaming buffer pool: buffer_count 1 serializes uploads where
    // 2 overlaps them; vertical streaming holds one upload for all chunks.
    auto streamed_inputs = [&](interfaces::PassOrder order, int buffer_count, int layers) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = 2048;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(1024, order, interfaces::ColdPath::gpu_reads_ram);
      p.gpu_layers = layers;
      plan::RankCandidateQuote q =
          make_quote("s", p, p, llama_layers(layers, 1024, 0, 1024, true), {}, 1, "qbuf");
      q.prefill.buffer_count = buffer_count;
      in.candidates.push_back(std::move(q));
      return in;
    };
    const auto ranked1 = plan::rank_candidates(streamed_inputs(interfaces::PassOrder::pass_by_pass, 1, 2));
    const auto ranked2 = plan::rank_candidates(streamed_inputs(interfaces::PassOrder::pass_by_pass, 2, 2));
    check(ranked1.size() == 1 && ranked2.size() == 1, "streamed buffers rank under both pool sizes");
    if (ranked1.size() == 1 && ranked2.size() == 1)
      check(*ranked1[0].prefill_ms > *ranked2[0].prefill_ms,
            "buffer_count 1 serializes uploads where 2 pipelines them");
    {
      // Vertical: layer 0's compute waits for layer 0's upload.
      plan::RankInputs in = streamed_inputs(interfaces::PassOrder::layer_by_layer, 1, 1);
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, "single-layer vertical ranks");
      if (ranked.size() == 1) {
        auto layers = llama_layers(1, 1024, 0, 1024, true);
        const double up = find_stage(layers[0], "weight_upload")->bytes / 1.6e7 + 0.005;
        check(*ranked[0].prefill_ms >= up - 1e-9, "layer_by_layer compute waits for weight_upload");
      }
    }
  }

  {  // Whole-layer samples propagate completion downstream: 2 chunks of a
    // vertical layer each count the sample once; a multi-layer whole-pass
    // sample never replaces a single stage.
    const std::string pkey = plan::placement_key(
        make_placement(256, interfaces::PassOrder::layer_by_layer, interfaces::ColdPath::gpu_reads_ram));
    auto run_samples = [&](const std::vector<plan::MeasuredStageSample>& samples) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.speed.measured_stage_ms = samples;
      in.workload.prompt_rows = 512;
      in.workload.reused_prefix = 4000;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(256, interfaces::PassOrder::layer_by_layer,
                                               interfaces::ColdPath::gpu_reads_ram);
      in.candidates.push_back(make_quote("w", p, p, llama_layers(1, 256, 4000, 256, true), {}));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::WiderIsSlower> anomalies;
      auto ranked = plan::rank_candidates(in, &refused, &anomalies);
      return std::tuple(ranked, refused, anomalies);
    };
    plan::MeasuredStageSample whole;
    whole.placement_key = pkey;
    whole.device = interfaces::WorkStage::Device::gpu;
    whole.min_context_pos = 3000;
    whole.max_context_pos = 6000;
    whole.min_rows = 1;
    whole.max_rows = 4096;
    whole.layer_index = 0;
    whole.covered_stages = {"attn_qkv", "attn_gpu", "attn_o", "kv_writeback", "ffn"};
    whole.ms = 2.0;
    whole.sample_count = 4;
    const auto [ranked, refused, anomalies] = run_samples({whole});
    check(ranked.size() == 1, "whole-layer sample ranks");
    if (ranked.size() == 1) {
      auto layers = llama_layers(1, 256, 4000, 256, true);
      const double up = find_stage(layers[0], "weight_upload")->bytes / 1.6e7 + 0.005;
      // Two chunks of width 256: each counts the 2.0 ms sample once, and the
      // upload streams once for the layer (never t = 0 anywhere).
      check(*ranked[0].prefill_ms >= 2.0 * 2.0 + up - 1e-6,
            "each vertical chunk counts its whole-layer sample once on top of the upload");
    }
    // A multi-layer whole-pass sample (covered stages no single layer holds
    // together) never replaces a single stage; it only cross-checks the pass.
    plan::MeasuredStageSample multi = whole;
    multi.min_context_pos = 0;
    multi.max_context_pos = 100000;
    multi.covered_stages = {"attn_qkv", "no_such_stage"};
    multi.ms = 5000.0;
    const auto [ranked2, refused2, anomalies2] = run_samples({multi});
    const auto [bare, bare_refused, bare_anomalies] = run_samples({});
    check(ranked2.size() == 1 && bare.size() == 1, "multi-layer sample still ranks by formula");
    if (ranked2.size() == 1 && bare.size() == 1)
      check(near(*ranked2[0].prefill_ms, *bare[0].prefill_ms, 1e-9),
            "a multi-layer whole-pass sample never replaces a single stage");
    check(!anomalies2.empty(), "the cross-check records the pass-level gap");
  }

  {  // Switch edge quotes: nullopt move/return bytes refuse; estimates clear
    // authorization; backend_formula + all-measured authorizes; KV moves price.
    auto edge_quote = [&](bool kv_stays, uint64_t kv_move, bool null_download) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = 256;
      in.workload.remaining_decode = 64;
      in.workload.decode_rows = 1;
      in.workload.tokens_per_round = 1;
      in.cpu_threads = 8;
      const plan::Placement pre = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                                 interfaces::ColdPath::gpu_reads_ram);
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::RankCandidateQuote q = make_quote("sw", pre, dec, llama_layers(1, 256, 0, 256, false),
                                              llama_layers(1, 1, 256, 1, false), 1, "qsw");
      auto& e = *q.prefill_to_decode;
      e.kv_stays_in_place = kv_stays;
      e.kv_move_bytes = kv_move;
      if (null_download) e.download_bytes.reset();  // unknown move: never silently 0
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      const auto [ranked, refused] = edge_quote(false, 0, true);
      check(ranked.empty() && refused_with(refused, "was never quoted"),
            "nullopt move/return bytes refuse instead of reading as 0");
    }
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = 256;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::gpu_reads_ram);
      plan::RankCandidateQuote q = make_quote("est", p, p, llama_layers(1, 256, 0, 256, false), {}, 1, "qe");
      q.bytes_counted_by = plan::BytesCountedBy::estimate;
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && ranked[0].has_estimates && !ranked[0].authorized_for_execution,
            "a bytes estimate clears authorized_for_execution");
    }
    {
      plan::RankInputs in;
      in.speed = measured_speed();
      in.workload.prompt_rows = 256;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(256, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::gpu_reads_ram);
      in.candidates.push_back(make_quote("auth", p, p, llama_layers(1, 256, 0, 256, false), {}, 1, "qa"));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution,
            "backend_formula + all-measured SpeedTable sets authorized_for_execution");
    }
    {
      const auto [ranked, refused] = edge_quote(false, 100ULL << 20, false);
      check(ranked.size() == 1, "non-zero kv_move_bytes with !kv_stays_in_place ranks");
      if (ranked.size() == 1)
        check(ranked[0].switch_ms >= 100.0 * (1 << 20) / 1.6e7 - 1e-9,
              "the KV move is priced as a transfer");
    }
  }

  {  // attn_cpu scales with the CPU pool: 8 threads beat 1 thread.
    auto cpu_only_price = [&](int threads) {
      interfaces::LayerWork w;
      w.layer_index = 0;
      interfaces::WorkStage s;
      s.stage_id = "attn_cpu";
      s.device = interfaces::WorkStage::Device::cpu;
      s.precision = FLYX_DT_BF16;
      s.bytes = 0;
      s.flops = 4e9;
      s.needs_sync = false;
      w.stages.push_back(s);
      plan::RankInputs in;
      in.speed = test_speed();
      in.workload.prompt_rows = 64;
      in.cpu_threads = threads;
      const plan::Placement p = make_placement(64, interfaces::PassOrder::pass_by_pass,
                                               interfaces::ColdPath::cpu);
      in.candidates.push_back(make_quote("cpu", p, p, {w}, {}, 1, "qc"));
      return plan::rank_candidates(in);
    };
    const auto one = cpu_only_price(1);
    const auto eight = cpu_only_price(8);
    check(one.size() == 1 && eight.size() == 1, "cpu-only layer ranks under both pools");
    if (one.size() == 1 && eight.size() == 1)
      check(near(*one[0].prefill_ms / *eight[0].prefill_ms, 8.0, 1e-9),
            "attn_cpu scales with cpu_threads (8 threads run 8x faster than 1)");
  }

  {  // BestCandidateTable: candidate #5 outside the build top-4 still wins
    // Bucket 0 at short prompts; out-of-range and ttft-gate mismatches
    // invalidate; the winning quote_id is a non-empty string_view.
    auto scored = [](const std::string& id, double sw, double dec, double pre) {
      plan::OffloadCandidate c;
      c.candidate_id = id;
      c.quote_epoch = 7;
      c.quote_id = id;
      c.switch_ms = sw;
      c.decode_ms = dec;
      c.prefill_ms = pre;
      c.whole_ms = sw + dec + pre;
      return c;
    };
    // Build rows 1024: B 40.24, A 61.2, X 70.24, Y 80.24, E5 61.44 (5th).
    // Prompt 256: E5 15.36 wins over A 22.8 and B 32.56.
    const std::vector<plan::OffloadCandidate> ranked{scored("B", 10.0, 20.0, 10.24), scored("A", 4.0, 6.0, 51.2),
                                                     scored("X", 50.0, 10.0, 10.24), scored("Y", 60.0, 10.0, 10.24),
                                                     scored("E5", 0.0, 0.0, 61.44)};
    plan::RankInputs in;
    in.speed = test_speed();
    in.workload.prompt_rows = 1024;
    in.workload.remaining_decode = 64;
    in.gates.chat_ttft_ms = 500;
    plan::BestCandidateTable table = plan::build_best_candidate_table(ranked, in, 1024, 8192);
    check(table.valid, "bucket-local table builds");
    auto q_at = [&](int prompt) {
      plan::PickQuery q;
      q.workload = in.workload;
      q.workload.prompt_rows = prompt;
      q.gates = in.gates;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 7;
      return q;
    };
    {
      const plan::PickResult r = plan::pick_candidate(table, q_at(256));
      const auto* e = plan::pick_entry(table, r);
      check(r.valid && e && e->candidate_id == "E5",
            "candidate #5 outside the build top-4 enters Bucket 0 and wins at prompt_rows 256");
      check(r.valid && !r.quote_id.empty() && r.quote_id == "E5",
            "pick returns the winning quote_id as a non-empty string_view");
    }
    {
      plan::PickQuery q = q_at(9000);
      const plan::PickResult r = plan::pick_candidate(table, q);
      check(!r.valid, "out-of-range prompt_rows invalidates instead of clamping");
    }
    {
      plan::PickQuery q = q_at(256);
      q.gates.chat_ttft_ms = 400;  // stricter bar
      check(!plan::pick_candidate(table, q).valid, "a stricter ttft gate never reuses the table");
    }
  }

  if (bench) {
    // Local-only lookup latency benchmark (optimized Release build, NOT a CI
    // gate). Times BestCandidateTable build, L2 fake-quote creation,
    // pick_candidate lookups (p50/p95 over >= 10,000), and a mock L4
    // quote-reference check/apply. Command: bin\rank_candidates_test.exe --bench
    const plan::SpeedTable speed = test_speed();
    auto build_inputs = [&] {
      plan::RankInputs in;
      in.speed = speed;
      in.workload.prompt_rows = 2048;
      in.workload.remaining_decode = 128;
      in.workload.decode_rows = 1;
      in.workload.tokens_per_round = 1;
      in.cpu_threads = 8;
      for (int i = 0; i < 64; ++i) {
        plan::Placement p = make_placement(i % 2 ? 512 : 1024,
                                           i % 3 ? interfaces::PassOrder::pass_by_pass
                                                 : interfaces::PassOrder::layer_by_layer,
                                           interfaces::ColdPath::gpu_reads_ram);
        const bool streamed = i % 2 != 0;
        in.candidates.push_back(make_quote("bench-" + std::to_string(i), p, p,
                                           llama_layers(2, 512, 0, 512, streamed),
                                           llama_layers(2, 1, 2048, 1, streamed)));
      }
      return in;
    };
    const auto t0 = std::chrono::steady_clock::now();
    plan::RankInputs in = build_inputs();
    const auto t1 = std::chrono::steady_clock::now();
    const auto ranked = plan::rank_candidates(in);
    const auto t2 = std::chrono::steady_clock::now();
    plan::BestCandidateTable table = plan::build_best_candidate_table(ranked, in, 512, 8192);
    const auto t3 = std::chrono::steady_clock::now();
    plan::PickQuery q;
    q.workload = in.workload;
    q.gates = in.gates;
    q.speed_table_version = speed.version;
    q.quote_epoch = ranked.empty() ? 0 : ranked[0].quote_epoch;
    constexpr int kLookups = 20000;
    std::vector<double> us;
    us.reserve(kLookups);
    for (int i = 0; i < kLookups; ++i) {
      q.workload.prompt_rows = 256 + (i % 16) * 256;
      const auto s = std::chrono::steady_clock::now();
      volatile plan::PickResult r = plan::pick_candidate(table, q);
      const auto e = std::chrono::steady_clock::now();
      (void)r;
      us.push_back(std::chrono::duration<double, std::micro>(e - s).count());
    }
    const auto t4 = std::chrono::steady_clock::now();
    // Mock L4: quote-reference check + apply (epoch/quote match, capacity).
    int applies = 0;
    const auto t5 = std::chrono::steady_clock::now();
    for (int i = 0; i < kLookups; ++i) {
      q.workload.prompt_rows = 256 + (i % 16) * 256;
      const plan::PickResult r = plan::pick_candidate(table, q);
      const auto* e = plan::pick_entry(table, r);
      if (e && e->quote_epoch == q.quote_epoch) ++applies;
    }
    const auto t6 = std::chrono::steady_clock::now();
    std::sort(us.begin(), us.end());
    const double p50 = us[us.size() / 2];
    const double p95 = us[us.size() * 95 / 100];
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("bench: L2 fake-quote creation %.3f ms\n", ms(t0, t1));
    std::printf("bench: rank_candidates %.3f ms\n", ms(t1, t2));
    std::printf("bench: BestCandidateTable build %.3f ms\n", ms(t2, t3));
    std::printf("bench: pick_candidate p50 %.3f us, p95 %.3f us over %d lookups\n", p50, p95, kLookups);
    std::printf("bench: mock L4 quote check/apply %.3f ms for %d (%d applied)\n", ms(t5, t6), kLookups, applies);
  }

  return flyx::test::finish("rank_candidates_test");
}
