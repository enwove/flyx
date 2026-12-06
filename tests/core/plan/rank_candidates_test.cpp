// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 speed-table ranking tests (CPU-only): scoped pass/interval pricing,
// dependency-ordered scheduling with topological sort, cross-pass KV
// visibility, quoted buffer pools, numeric RAM sharing, strict measurement
// matching, execution authorization, exact lower-envelope tables,
// pick_candidate, and the local batched lookup benchmark (--bench, local
// only, never a CI gate).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include "core/plan/rank_candidates.h"
#include "core/plan/best_candidate_table.h"
#include "core/plan/series_bound.h"
#include "core/plan/speed_table.h"
#include "models/layer_work.h"
#include "models/llama/llama.h"
#include "models/qwen4exp/qwen4exp.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

// Allocations during pick_candidate must stay zero: count global new/delete
// while the flag is set (setup and reporting allocate with it off).
static bool g_count_allocs = false;
static int g_alloc_count = 0;
namespace {
void* test_alloc(std::size_t n) {
  if (g_count_allocs) ++g_alloc_count;
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void test_free(void* p) noexcept { std::free(p); }
}  // namespace
void* operator new(std::size_t n) { return test_alloc(n); }
void* operator new[](std::size_t n) { return test_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return test_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return test_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { test_free(p); }
void operator delete[](void* p) noexcept { test_free(p); }
void operator delete(void* p, std::size_t) noexcept { test_free(p); }
void operator delete[](void* p, std::size_t) noexcept { test_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { test_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { test_free(p); }

namespace flyx::plan {
struct QuoteIssuerTestAccess {
  static IssuedQuote mint(uint64_t epoch, std::string quote_id) {
    return QuoteIssuer::issue_quote(epoch, std::move(quote_id));
  }
  static IssuedQuote mint_replacement(uint64_t epoch, std::string quote_id, const Placement& prefill_placement,
                                      const PhaseQuote& new_decode,
                                      const std::optional<PlacementChangeQuote>& new_edge,
                                      int remaining_decode_tokens) {
    return QuoteIssuer::issue_replacement_quote(epoch, std::move(quote_id), prefill_placement, new_decode, new_edge,
                                                remaining_decode_tokens);
  }
};
}  // namespace flyx::plan

namespace {

bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

plan::DiagnosticPeakRates nominal_peaks() {
  plan::DiagnosticPeakRates p;
  p.vram_bytes_per_ms = 4e8;   // 400 GB/s
  p.ram_bytes_per_ms = 3e7;    // 30 GB/s
  p.gpu_flops_per_ms = 1e11;   // 100 TFLOPS BF16
  p.gpu_flops_dtype = FLYX_DT_BF16;
  p.cpu_flops_per_ms = 5e7;    // 50 GFLOPS per thread
  p.cpu_flops_dtype = FLYX_DT_BF16;
  return p;
}

plan::SpeedTable test_speed() {
  plan::SpeedTable s;
  s.version = 42;
  // Fix 5: transfer points live in the ONE canonical series store (no PcieRates).
  // One 1 MB point per PCIe lane at 1.6e7 bytes/ms (measured, 4 samples).
  for (const auto dev : {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::pcie_d2h}) {
    for (const auto mem : {plan::HostMemoryClass::pinned, plan::HostMemoryClass::pageable}) {
      plan::MeasurementSeries lane;
      lane.varies = plan::MeasurementSeries::Varies::bytes;
      lane.device = dev;
      lane.host_memory_class = mem;
      plan::MeasurementSeries::Point pt;
      pt.bytes = 1.0 * (1 << 20);
      pt.work = pt.bytes;
      pt.min_ms = pt.bytes / 1.6e7;
      pt.max_ms = pt.min_ms;
      pt.sample_count = 4;
      lane.points.push_back(pt);
      std::string diag;
      check(plan::insert_measurement_series(s, lane, &diag), "test_speed inserts the PCIe lane point");
    }
  }
  s.disk_read_bytes_per_ms = {3e6, plan::TimeCountedBy::measurement, 4, "disk", false};
  s.shared_ram_bytes_per_ms = {3e7, plan::TimeCountedBy::measurement, 4, "ram", false};
  s.copy_start_ms = {0.005, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  s.sync_ms = {0.005, plan::TimeCountedBy::measurement, 4, "sync", false};
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  return s;
}

plan::SpeedTable measured_speed() {
  return test_speed();
}

// Deterministic synthetic stage time (used ONLY by tests to populate fake
// measured samples in SpeedTable::measured_block_ms; L3 itself never computes
// compute/kernel stage times from peak rates).
double fake_measured_stage_ms(const interfaces::WorkStage& st, int cpu_threads = 8) {
  using Device = interfaces::WorkStage::Device;
  const auto p = nominal_peaks();
  double ms = 0.0;
  if (st.device == Device::gpu) {
    if (st.bytes > 0) ms = std::max(ms, st.bytes / p.vram_bytes_per_ms);
    if (st.flops > 0) ms = std::max(ms, st.flops / p.gpu_flops_per_ms);
  } else if (st.device == Device::cpu) {
    if (!st.cpu_items.empty()) {
      double sum_flops_ms = 0.0, worst_item_ms = 0.0, total_bytes = 0.0;
      for (const auto& item : st.cpu_items) {
        total_bytes += item.bytes;
        const double bm = item.bytes > 0 ? (item.bytes / p.ram_bytes_per_ms) : 0.0;
        const double fm = item.flops > 0 ? (item.flops / p.cpu_flops_per_ms) : 0.0;
        sum_flops_ms += fm;
        worst_item_ms = std::max(worst_item_ms, std::max(bm, fm));
      }
      ms = std::max({total_bytes / p.ram_bytes_per_ms, worst_item_ms, sum_flops_ms / double(std::max(1, cpu_threads))});
    } else {
      if (st.bytes > 0) ms = std::max(ms, st.bytes / p.ram_bytes_per_ms);
      if (st.flops > 0) ms = std::max(ms, st.flops / (p.cpu_flops_per_ms * double(std::max(1, cpu_threads))));
    }
  }
  if (st.needs_sync) ms += 0.005;
  return ms > 0.0 ? ms : 1e-6;
}

plan::Placement make_placement(int rows, interfaces::PrefillOrder order, interfaces::ColdExpertPath cold) {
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

// Shared LayerDims for the plain-GQA dense layer (gate NONE, like Llama).
interfaces::LayerDims llama_dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.sliding_window = 0;
  return d;
}

// Exact L2 fake-quote upload bytes for the llama dims above (bf16): the same
// projection set the hook bills from real weights.
double llama_upload_bytes() {
  return (double((8 + 2 * 2) * 64 * 512 + 8 * 64 * 512 + 3 * 512 * 1024)) * 2.0;
}

// Shared LayerDims for the MoE layer (per-head attention gate, like Qwen4Exp).
interfaces::LayerDims moe_dims() {
  interfaces::LayerDims d;
  d.attn_gate = FLYX_GATE_PER_HEAD;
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
  d.shared_inter = 0;
  return d;
}

// Exact L2 fake-quote upload bytes for moe_dims (bf16, per-head gate doubles
// q): qkv + o + router + all routed experts.
double moe_upload_bytes() {
  const double qkv = double((2 * 8 + 2 * 2) * 64 * 512);
  const double o = double(8 * 64 * 512);
  const double router = double(512 * 8);
  const double experts = double(8 * 3 * 512 * 256);
  return (qkv + o + router + experts) * 2.0;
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
  in.placement.weight_upload_bytes = streamed ? std::optional<double>(llama_upload_bytes()) : std::nullopt;
  in.expert_rows = expert_rows;
  return in;
}

// Fake L2 quote issuer for PR 1 tests: reaches sealed QuoteIssuer ONLY via
// explicit QuoteIssuerTestAccess friend helper (PR 2's MemoryTable becomes the real friend).
struct FakeQuoteIssuer {
  static plan::IssuedQuote mint(uint64_t epoch, std::string quote_id) {
    return plan::QuoteIssuerTestAccess::mint(epoch, std::move(quote_id));
  }
  static plan::IssuedQuote mint_replacement(uint64_t epoch, std::string quote_id,
                                            const plan::Placement& prefill_placement,
                                            const plan::PhaseQuote& new_decode,
                                            const std::optional<plan::PlacementChangeQuote>& new_edge,
                                            int remaining_decode_tokens) {
    return plan::QuoteIssuerTestAccess::mint_replacement(epoch, std::move(quote_id), prefill_placement, new_decode,
                                                         new_edge, remaining_decode_tokens);
  }
};

void supply_stage_kernels(std::vector<interfaces::LayerWork>& layers, const std::string& variant = "") {
  for (auto& lw : layers) {
    for (auto& st : lw.stages) {
      st.kernel = variant.empty() ? st.stage_id : variant;
    }
  }
}

void set_series_store(plan::SpeedTable& speed, std::vector<plan::MeasurementSeries> entries) {
  speed.measurement_series.clear();
  for (auto& ms : entries) {
    std::string diag;
    check(plan::insert_measurement_series(speed, ms, &diag), "series store inserts via the single entry point");
  }
}

void add_fake_samples_for_layers(plan::SpeedTable& speed, const std::vector<interfaces::LayerWork>& layers,
                                 const std::string& pkey, plan::WorkPhase phase, int ctx_lo, int ctx_hi, int rows,
                                 int cpu_threads = 8, bool include_transfers = false) {
  (void)ctx_hi;
  for (const auto& lw : layers) {
    for (const auto& st : lw.stages) {
      const bool is_compute = (st.device == interfaces::WorkStage::Device::gpu ||
                               st.device == interfaces::WorkStage::Device::cpu);
      if (!is_compute && !include_transfers) continue;
      if (st.kernel.empty()) continue;
      if (!is_compute) continue;  // transfers price from the shared lane points in test_speed()
      const double work = plan::stage_work(st);
      if (!(work > 0)) continue;  // zero-work stages price at zero without a point (see stage_schedule).
      // Fix 5: one exact point is a one-point series in the ONE canonical store.
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.phase = phase;
      ms.precision = st.precision;
      ms.placement_id = pkey;
      ms.device = st.device;
      ms.kernel = st.kernel;
      ms.timing_boundary = st.stage_id;
      ms.layer_index = lw.layer_index;
      ms.cpu_threads = cpu_threads;
      ms.dims = st.dims;
      ms.fixed_context_pos = ctx_lo;
      plan::MeasurementSeries::Point pt;
      pt.rows = rows;
      pt.context_pos = ctx_lo;
      pt.work = work;
      pt.min_ms = fake_measured_stage_ms(st, cpu_threads);
      pt.max_ms = pt.min_ms;
      pt.sample_count = 4;
      ms.points.push_back(pt);
      std::string diag;
      check(plan::insert_measurement_series(speed, ms, &diag), "fake layer sample inserts as a one-point series");
    }
  }
}

void add_fake_samples_for_quote(plan::SpeedTable& speed, plan::CandidateQuote& q, int cpu_threads = 8) {
  const std::string pre_key = plan::make_placement_id(q.prefill.placement);
  const std::string dec_key = plan::make_placement_id(q.decode.placement);
  for (auto& pass : q.prefill.passes) {
    for (auto& lw : pass.layers) {
      for (auto& st : lw.stages) {
        if (st.kernel.empty()) st.kernel = st.stage_id;
      }
    }
    add_fake_samples_for_layers(speed, pass.layers, pre_key, plan::WorkPhase::prefill, pass.context_pos,
                                pass.context_pos + pass.rows, pass.rows, cpu_threads);
  }
  for (auto& iv : q.decode.decode_intervals) {
    for (auto& lw : iv.layers) {
      for (auto& st : lw.stages) {
        if (st.kernel.empty()) st.kernel = st.stage_id;
      }
    }
    add_fake_samples_for_layers(speed, iv.layers, dec_key, plan::WorkPhase::decode, iv.context_begin,
                                iv.context_end, iv.decode_rows, cpu_threads);
  }
}

std::vector<interfaces::LayerWork> llama_layers(int n, int rows, int pos, int width, bool streamed) {
  std::vector<interfaces::LayerWork> out;
  for (int l = 0; l < n; ++l)
    out.push_back(models::build_layer_work(layer_input(l, rows, pos, width, streamed), llama_dims()));
  return out;
}

// One prefill pass quote per rows_per_pass chunk: each pass carries its OWN
// layers with their true rows and context positions.
std::vector<plan::PassWorkQuote> llama_passes(int n_layers, int prompt_rows, int rows_per_pass, int reused,
                                              bool streamed) {
  std::vector<plan::PassWorkQuote> passes;
  int pos = reused;
  int left = prompt_rows;
  while (left > 0) {
    const int take = std::min(left, rows_per_pass);
    plan::PassWorkQuote pass;
    pass.context_pos = pos;
    pass.rows = take;
    pass.layers = llama_layers(n_layers, take, pos, rows_per_pass, streamed);
    passes.push_back(std::move(pass));
    pos += take;
    left -= take;
  }
  return passes;
}

// One decode interval quote: its own layers for the interval's round.
std::vector<plan::DecodeIntervalQuote> llama_intervals(int n_layers, int decode_base, int remaining, int decode_rows,
                                                       double tpr, const std::vector<std::pair<int, double>>& spans) {
  std::vector<plan::DecodeIntervalQuote> ivs;
  int pos = decode_base;
  for (const auto& [len, t] : spans) {
    plan::DecodeIntervalQuote iv;
    iv.context_begin = pos;
    iv.context_end = pos + len;
    iv.decode_rows = decode_rows;
    iv.tokens_per_round = t;
    iv.layers = llama_layers(n_layers, decode_rows, pos, decode_rows, false);
    ivs.push_back(std::move(iv));
    pos += len;
  }
  (void)remaining;
  return ivs;
}

std::vector<plan::DecodeIntervalQuote> single_interval(int n_layers, int decode_base, int remaining, int decode_rows,
                                                       double tpr) {
  return llama_intervals(n_layers, decode_base, remaining, decode_rows, tpr, {{remaining, tpr}});
}

plan::PlacementChangeQuote zero_edge(const plan::Placement& from, const plan::Placement& to) {
  plan::PlacementChangeQuote e;
  e.feasible = true;
  e.from_placement = from;
  e.to_placement = to;
  e.capacity_known = true;
  e.coexistence_peak_bytes = 0ULL;
  e.download_bytes = 0ULL;
  e.upload_bytes = 0ULL;
  e.return_bytes = 0ULL;
  e.kv_stays_in_place = true;
  return e;
}

plan::CandidateQuote make_quote(const std::string& id, const plan::Placement& pre, const plan::Placement& dec,
                                std::vector<plan::PassWorkQuote> passes,
                                std::vector<plan::DecodeIntervalQuote> intervals, uint64_t epoch = 1,
                                const std::string& qid = "q1",
                                std::optional<int> buffer_count = std::optional<int>(2)) {
  plan::CandidateQuote q;
  q.epoch = epoch;
  q.quote_id = qid;
  q.issued_quote = FakeQuoteIssuer::mint(epoch, qid);
  q.candidate_id = id;
  q.bytes_counted_by = interfaces::BytesCountedBy::backend_formula;
  q.prefill.placement = pre;
  q.prefill.capacity_known = true;
  q.prefill.fits = true;
  q.prefill.buffer_count = buffer_count;
  q.prefill.passes = std::move(passes);
  q.decode.placement = dec;
  q.decode.capacity_known = true;
  q.decode.fits = true;
  q.decode.buffer_count = buffer_count;
  q.decode.decode_intervals = std::move(intervals);
  if (!(pre == dec)) q.prefill_to_decode = zero_edge(pre, dec);
  return q;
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

int stage_index(const interfaces::LayerWork& w, const std::string& id) {
  for (size_t i = 0; i < w.stages.size(); ++i) {
    if (w.stages[i].stage_id == id) return int(i);
  }
  return -1;
}

// Inserts one exact stage measurement as a one-point MeasurementSeries into
// the ONE canonical store (Fix 5: the flat single-stage store is gone). The
// point's work coordinate comes from the stage itself (stage_work), so it
// matches that stage's query exactly. kernel_override forces the series kernel
// (for mismatch tests); empty (default) uses st.kernel. An empty kernel
// inserts nothing (empty never matches). ctx_hi is accepted for call-site
// symmetry with the old range helper but the point is exact at (rows, ctx_lo:
// the legacy range proof is deleted).
void add_exact_stage_sample(plan::SpeedTable& speed, const interfaces::WorkStage& st, int layer,
                            const std::string& pkey, plan::WorkPhase phase, int ctx_lo, int ctx_hi, int rows,
                            double ms, int cpu_threads = 8, int sample_count = 4,
                            const std::string& kernel_override = {}) {
  (void)ctx_hi;
  const std::string kernel = kernel_override.empty() ? st.kernel : kernel_override;
  if (kernel.empty()) return;
  const double work = plan::stage_work(st);
  if (!(work > 0)) return;  // Zero binding work prices at zero without a point (see stage_schedule).
  plan::MeasurementSeries msrs;
  msrs.varies = plan::MeasurementSeries::Varies::rows;
  msrs.phase = phase;
  msrs.precision = st.precision;
  msrs.placement_id = pkey;
  msrs.device = st.device;
  msrs.kernel = kernel;
  msrs.timing_boundary = st.stage_id;
  msrs.layer_index = layer;
  msrs.cpu_threads = cpu_threads;
  msrs.dims = st.dims;
  msrs.fixed_context_pos = ctx_lo;
  plan::MeasurementSeries::Point pt;
  pt.rows = rows;
  pt.context_pos = ctx_lo;
  pt.work = work;
  pt.min_ms = ms;
  pt.max_ms = ms;
  pt.sample_count = sample_count;
  msrs.points.push_back(pt);
  std::string diag;
  check(plan::insert_measurement_series(speed, msrs, &diag), "exact stage sample inserts as a one-point series");
}

// Inserts a one-point rows series with fully explicit scope (for mismatch
// tests whose point must NOT match: the test varies one scope field). Work is
// a dummy positive coordinate; scope mismatch alone prevents matching.
void add_scope_series_sample(plan::SpeedTable& speed, plan::WorkPhase phase, flyx_dtype precision,
                             interfaces::WorkStage::Device device, const std::string& kernel,
                             const std::string& timing_boundary, int layer, const std::string& pkey,
                             int fixed_context_pos, int rows, double ms,
                             const interfaces::LayerDims& dims = interfaces::LayerDims{}) {
  plan::MeasurementSeries msrs;
  msrs.varies = plan::MeasurementSeries::Varies::rows;
  msrs.phase = phase;
  msrs.precision = precision;
  msrs.placement_id = pkey;
  msrs.device = device;
  msrs.kernel = kernel;
  msrs.timing_boundary = timing_boundary;
  msrs.layer_index = layer;
  msrs.cpu_threads = 8;
  msrs.dims = dims;
  msrs.fixed_context_pos = fixed_context_pos;
  plan::MeasurementSeries::Point pt;
  pt.rows = rows;
  pt.context_pos = fixed_context_pos;
  pt.work = 1e6;
  pt.min_ms = ms;
  pt.max_ms = ms;
  pt.sample_count = 4;
  msrs.points.push_back(pt);
  std::string diag;
  check(plan::insert_measurement_series(speed, msrs, &diag), "mismatch-test series point inserts");
}

// Whole-layer sample: non-empty boundary and block kernel, several listed
// stages with per-stage devices/kernels. Empty kernel matches NOTHING.
plan::MeasuredStageSample whole_layer_sample(const std::string& boundary, int layer, const std::string& pkey,
                                              plan::WorkPhase phase, int ctx_lo, int ctx_hi, int rows_lo, int rows_hi,
                                              double ms, std::vector<std::string> spanned) {
  plan::MeasuredStageSample s;
  s.phase = phase;
  s.precision = FLYX_DT_BF16;
  s.device = interfaces::WorkStage::Device::gpu;
  s.kernel = boundary;
  s.placement_id = pkey;
  s.timing_boundary = boundary;
  s.min_context_pos = ctx_lo;
  s.max_context_pos = ctx_hi;
  s.min_rows = rows_lo;
  s.max_rows = rows_hi;
  s.layer_index = layer;
  s.covered_stages = spanned;
  // Per-stage devices/kernels parallel to covered_stages: default to gpu +
  // stage id (homogeneous) where the caller does not override. Callers with
  // heterogeneous layers overwrite covered_devices/kernels explicitly.
  s.covered_devices.assign(spanned.size(), interfaces::WorkStage::Device::gpu);
  s.covered_kernels = spanned;
  s.cpu_threads = 8;
  s.min_ms = ms;
  s.max_ms = ms;
  s.sample_count = 4;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;

  {  // B1: each pass prices its OWN work: a 65-row prompt with pass 1 = 1 row
    // prices pass 1 at 1-row work, strictly far cheaper than 2x 64-row work.
    auto unit_layers = [](int rows, int pos, double unit) {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = rows;
      w.context_pos = pos;
      interfaces::WorkStage s;
      s.stage_id = "compute";
      s.kernel = "compute";
      s.device = interfaces::WorkStage::Device::gpu;
      s.bytes = unit * double(rows);
      w.stages = {s};
      return w;
    };
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 65;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                            interfaces::ColdExpertPath::gpu_reads_ram);
    std::vector<plan::PassWorkQuote> passes;
    for (const auto& [pos, rows] : {std::pair{0, 64}, {64, 1}}) {
      plan::PassWorkQuote pass;
      pass.context_pos = pos;
      pass.rows = rows;
      pass.layers = {unit_layers(rows, pos, 1.0)};
      passes.push_back(std::move(pass));
    }
    plan::CandidateQuote q = make_quote("split", p, p, std::move(passes), {}, 1, "q65", std::nullopt);
    add_fake_samples_for_quote(in.speed, q);
    in.candidates.push_back(std::move(q));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "65-row two-pass prefill ranks");
    if (ranked.size() == 1) {
      // Pass 1 priced its own 1-row work: 65 units total, far below a replay
      // of pass 0's 64-row work (128 units).
      check(near(*ranked[0].prefill_ms, 65.0 / 4e8, 1e-12),
            "pass 1 is priced at 1-row work, never a replay of pass 0");
    }
  }

  {  // B1: incomplete, gapped, or overlapping prefill spans refuse.
    auto run_passes = [&](std::vector<plan::PassWorkQuote> passes, int prompt_rows) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = prompt_rows;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      in.candidates.push_back(make_quote("g", p, p, std::move(passes), {}));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {  // Only 64 of 65 rows quoted.
      const auto [ranked, refused] = run_passes(llama_passes(2, 64, 64, 0, false), 65);
      check(ranked.empty() && refused_with(refused, "incomplete prefill span"),
            "an incomplete prefill span (64 of 65 rows) refuses");
    }
    {  // Gap: second pass starts at 65 instead of 64.
      auto passes = llama_passes(2, 66, 64, 0, false);
      passes[1].context_pos = 65;
      passes[1].rows = 1;
      for (auto& lw : passes[1].layers) {
        lw.context_pos = 65;
        lw.rows = 1;
      }
      const auto [ranked, refused] = run_passes(std::move(passes), 66);
      check(ranked.empty() && refused_with(refused, "gapped"), "a gapped prefill span refuses");
    }
    {  // Overlap: second pass starts at 63.
      auto passes = llama_passes(2, 65, 64, 0, false);
      passes[1].context_pos = 63;
      for (auto& lw : passes[1].layers) lw.context_pos = 63;
      const auto [ranked, refused] = run_passes(std::move(passes), 65);
      check(ranked.empty() && refused_with(refused, "overlapping"), "an overlapping prefill span refuses");
    }
  }

  {  // B1: multi-interval decode prices each interval's growing cost and
    // enforces the floor on every interval (worst as well as average).
    auto run_decode = [&](double floor, const std::vector<std::pair<int, double>>& spans) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      int total = 0;
      for (const auto& [len, t] : spans) total += len;
      in.request_work.remaining_decode_tokens = total;
      in.request_work.decode_rows = 1;
      in.request_work.tokens_per_round = 1;
      in.cpu_threads = 8;
      in.speed_limits.min_tokens_per_second = floor;
      const plan::Placement p = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      const int base = 0;  // decode_base is reused_prefix + prompt_rows
      plan::CandidateQuote q = make_quote("d", p, p, {}, llama_intervals(1, base, total, 1, 1.0, spans));
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    // Interval 2 yields half a token per round at larger context: its
    // ms/token is far above the average.
    const std::vector<std::pair<int, double>> spans{{100, 1.0}, {100, 0.25}};
    const auto [ranked, refused] = run_decode(0, spans);
    check(ranked.size() == 1, "two-interval decode ranks without a floor");
    if (ranked.size() == 1) {
      // Independent check: price each interval's round alone and combine.
      auto price_one = [&](int ctx, double tpr) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = 0;
        in.request_work.remaining_decode_tokens = 1;
        in.request_work.reused_prefix = ctx;  // the single interval starts at ctx
        in.request_work.decode_rows = 1;
        in.cpu_threads = 8;
        const plan::Placement p0 = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
        auto pre_replay = ctx > 0 ? llama_passes(1, 1, 1, ctx - 1, false) : std::vector<plan::PassWorkQuote>{};
        plan::CandidateQuote q =
            make_quote("o", p0, p0, std::move(pre_replay), llama_intervals(1, ctx, 1, 1, tpr, {{1, tpr}}));
        add_fake_samples_for_quote(in.speed, q);
        in.candidates.push_back(std::move(q));
        const auto r = plan::rank_candidates(in);
        return r.empty() ? -1.0 : r[0].ms_per_token;
      };
      const double m0 = price_one(0, 1.0);
      const double m1 = price_one(100, 0.25);
      check(m0 > 0 && m1 > 0, "single-interval rounds price");
      if (m0 > 0 && m1 > 0) {
        check(near(ranked[0].decode_ms, m0 * 100 + m1 * 100, 1e-6),
              "decode total sums each interval's own round cost");
        check(m1 > m0, "the later interval costs more per token (growing context, lower yield)");
        const double floor_between = 0.5 * (1000.0 / ((m0 * 100 + m1 * 100) / 200) + 1000.0 / m1);
        const auto [ranked2, refused2] = run_decode(floor_between, spans);
        check(ranked2.empty() && refused_with(refused2, "decode floor"),
              "the floor binds the slowest interval, not just the average");
      }
    }
    {  // Gapped decode intervals refuse.
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.remaining_decode_tokens = 200;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      auto ivs = llama_intervals(1, 0, 200, 1, 1.0, {{100, 1.0}, {100, 1.0}});
      ivs[1].context_begin = 101;
      ivs[1].context_end = 201;
      for (auto& lw : ivs[1].layers) lw.context_pos = 101;
      in.candidates.push_back(make_quote("g", p, p, {}, std::move(ivs)));
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(in, &refused).empty() && refused_with(refused, "gapped"),
            "a gapped decode span refuses");
    }
  }

  {  // B2: a reverse-listed dependency still finishes producer-first: 20 ms
    // CPU producer after a 10 ms GPU consumer prices exactly 30 ms.
    auto hand_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      interfaces::WorkStage consumer;
      consumer.stage_id = "gpu_consumer";
      consumer.kernel = "gpu_consumer";
      consumer.device = interfaces::WorkStage::Device::gpu;
      consumer.bytes = 4e8 * 10.0;
      consumer.depends_on = {1};     // listed first, produced second
      interfaces::WorkStage producer;
      producer.stage_id = "cpu_producer";
      producer.kernel = "cpu_producer";
      producer.device = interfaces::WorkStage::Device::cpu;
      producer.bytes = 3e7 * 20.0;
      w.stages = {consumer, producer};
      return w;
    };
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                       interfaces::ColdExpertPath::gpu_reads_ram);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {hand_layers()};
    plan::CandidateQuote q = make_quote("rev", p, p, {std::move(pass)}, {}, 1, "qr", std::nullopt);
    add_fake_samples_for_quote(in.speed, q);
    in.candidates.push_back(std::move(q));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "reverse-listed dependency ranks");
    if (ranked.size() == 1)
      check(near(*ranked[0].prefill_ms, 30.0, 1e-9),
            "a 20 ms CPU producer listed after a 10 ms GPU consumer finishes at exactly 30 ms");
  }

  {  // B2: a cyclic stage graph refuses.
    interfaces::LayerWork w;
    w.layer_index = 0;
    w.rows = 64;
    w.context_pos = 0;
    interfaces::WorkStage a, b;
    a.stage_id = "a";
    a.device = interfaces::WorkStage::Device::gpu;
    a.bytes = 1e6;
    a.depends_on = {1};
    b.stage_id = "b";
    b.device = interfaces::WorkStage::Device::gpu;
    b.bytes = 1e6;
    b.depends_on = {0};
    w.stages = {a, b};
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                            interfaces::ColdExpertPath::gpu_reads_ram);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {w};
    in.candidates.push_back(make_quote("cyc", p, p, {std::move(pass)}, {}, 1, "qc", std::nullopt));
    std::vector<plan::RejectedCandidate> refused;
    check(plan::rank_candidates(in, &refused).empty() && refused_with(refused, "cycle detected"),
          "a cyclic stage graph refuses");
  }

  {  // B2: cross-pass KV visibility: pass 1 attention waits for pass 0's
    // kv_writeback, never reading KV before pass 0 writes it.
    auto pass_layers = [&](int pass, bool slow_writeback) {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = pass * 64;
      if (pass == 0) {
        interfaces::WorkStage kv;
        kv.stage_id = "kv_writeback";
        kv.kernel = "kv_writeback";
        kv.device = interfaces::WorkStage::Device::pcie_d2h;
        kv.bytes = slow_writeback ? 1.6e9 : 1e3;  // ~100 ms vs ~0 ms
        kv.needs_copy_start = true;
        kv.writes_kv_for_next_pass = true;
        w.stages = {kv};
      } else {
        interfaces::WorkStage qkv, cpu;
        qkv.stage_id = "attn_qkv";
        qkv.kernel = "attn_qkv";
        qkv.device = interfaces::WorkStage::Device::gpu;
        qkv.bytes = 1e3;
        qkv.reads_prior_pass_kv = true;
        cpu.stage_id = "attn_cpu";
        cpu.kernel = "attn_cpu";
        cpu.device = interfaces::WorkStage::Device::cpu;
        cpu.bytes = 3e7 * 50.0;  // 50 ms on the CPU timeline
        cpu.reads_prior_pass_kv = true;
        w.stages = {qkv, cpu};
      }
      return w;
    };
    auto run_two_pass = [&](bool slow) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 128;
      in.cpu_threads = 8;
      std::vector<plan::PassWorkQuote> passes;
      for (int k = 0; k < 2; ++k) {
        plan::PassWorkQuote pass;
        pass.context_pos = k * 64;
        pass.rows = 64;
        pass.layers = {pass_layers(k, slow)};
        passes.push_back(std::move(pass));
      }
      plan::Placement pc = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                          interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote q = make_quote("kv", pc, pc, std::move(passes), {}, 1, "qk", std::nullopt);
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      return plan::rank_candidates(in);
    };
    const auto fast = run_two_pass(false);
    const auto slow = run_two_pass(true);
    check(fast.size() == 1 && slow.size() == 1, "two-pass KV quotes rank");
    if (fast.size() == 1 && slow.size() == 1)
      check(*slow[0].prefill_ms > *fast[0].prefill_ms + 90.0,
            "pass 1 attention waits for pass 0 kv_writeback");
  }

  {  // B2: streamed weights with unknown or zero buffer_count refuse.
    auto run_buf = [&](std::optional<int> buf) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote q = make_quote("s", p, p, llama_passes(1, 64, 64, 0, true), {}, 1, "qb", buf);
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    const auto [r0, f0] = run_buf(std::nullopt);
    check(r0.empty() && refused_with(f0, "buffer_count"), "nullopt buffer_count refuses streamed weights");
    const auto [r1, f1] = run_buf(0);
    check(r1.empty() && refused_with(f1, "buffer_count"), "zero buffer_count refuses streamed weights");
    const auto [r2, f2] = run_buf(2);
    check(r2.size() == 1, "an engaged buffer_count ranks");
  }

  {  // 1. Wide prefill picks layer_by_layer vertical streaming.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 4096;
    in.request_work.remaining_decode_tokens = 0;
    in.cpu_threads = 8;
    const plan::Placement pbp = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    const plan::Placement lbl = make_placement(1024, interfaces::PrefillOrder::layer_by_layer,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    plan::CandidateQuote q_pbp = make_quote("pbp", pbp, pbp, llama_passes(2, 4096, 1024, 0, true), {});
    plan::CandidateQuote q_lbl = make_quote("lbl", lbl, lbl, llama_passes(2, 4096, 1024, 0, true), {});
    q_pbp.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    q_lbl.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    add_fake_samples_for_quote(in.speed, q_pbp);
    add_fake_samples_for_quote(in.speed, q_lbl);
    in.candidates.push_back(std::move(q_pbp));
    in.candidates.push_back(std::move(q_lbl));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 2, "wide streamed prefill ranks both orders");
    if (ranked.size() == 2) {
      check(ranked[0].candidate_id == "lbl", "wide prefill picks layer_by_layer: weights upload once, not per pass");
      check(*ranked[0].whole_ms < *ranked[1].whole_ms, "vertical streaming is strictly cheaper here");
      check(!ranked[0].has_estimates && ranked[0].all_stage_times_measured && ranked[0].authorized_for_execution,
            "measured kernel stages + measured PCIe rates + measured quote authorize");
    }
    check(plan::rank_candidates(in) == ranked, "ranking twice gives the identical list");
  }

  {  // 2. 1-row decode picks resident layers + CPU experts.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 0;
    in.request_work.remaining_decode_tokens = 512;
    in.request_work.decode_rows = 1;
    in.request_work.tokens_per_round = 1;
    in.cpu_threads = 8;
    interfaces::ExpertRowCounts routing;
    routing.rows_per_expert = {std::vector<double>(8, 0.25), std::vector<double>(8, 0.25)};
    routing.counted_by = interfaces::BytesCountedBy::measurement;  // router-measured counts
    auto decode_layers = [&](bool streamed) {
      std::vector<interfaces::LayerWork> out;
      for (int l = 0; l < 2; ++l) {
        auto li = layer_input(l, 1, 0, 1, streamed, &routing);
        li.placement.cold_path = interfaces::ColdExpertPath::cpu;
        li.placement.gpu_experts = {0, 1, 2, 3};
        li.placement.cold_expert_indices = {4, 5, 6, 7};
        li.placement.weight_upload_bytes = streamed ? std::optional<double>(moe_upload_bytes()) : std::nullopt;
        interfaces::LayerWork w = models::build_layer_work(li, moe_dims());
        // Decode interval layers carry the interval's context position.
        w.context_pos = 0;
        w.rows = 1;
        out.push_back(std::move(w));
      }
      return out;
    };
    const plan::Placement res = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::cpu);
    const plan::Placement off = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::cpu);
    plan::DecodeIntervalQuote res_iv, off_iv;
    res_iv.context_begin = 0;
    res_iv.context_end = 512;
    res_iv.decode_rows = 1;
    res_iv.tokens_per_round = 1;
    res_iv.layers = decode_layers(false);
    off_iv = res_iv;
    off_iv.layers = decode_layers(true);
    plan::CandidateQuote a = make_quote("resident-cpu", res, res, {}, {res_iv}, 1, "q1");
    plan::CandidateQuote b = make_quote("streamed-cpu", off, off, {}, {off_iv}, 1, "q2");
    add_fake_samples_for_quote(in.speed, a);
    add_fake_samples_for_quote(in.speed, b);
    in.candidates.push_back(a);
    in.candidates.push_back(b);
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 2, "1-row decode ranks both expert paths");
    if (ranked.size() == 2)
      check(ranked[0].candidate_id == "resident-cpu", "1-row decode picks resident layers + CPU experts");
    const auto* winner = find_id(ranked, "resident-cpu");
    check(winner && winner->ms_per_token > 0, "decode prices a positive ms_per_token");
    bool has_cpu_stage = false;
    for (const auto& lw : a.decode.decode_intervals[0].layers) {
      if (find_stage(lw, "moe_cpu")) has_cpu_stage = true;
    }
    check(has_cpu_stage, "resident-cpu prices its CPU experts (moe_cpu stage)");
  }

  {  // 3. Longer context allows more offload: resident wins short, only the
    // offloaded candidate fits long (L2 fake quotes encode the fit).
    auto run_at = [&](int prompt_rows, bool resident_fits) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = prompt_rows;
      in.cpu_threads = 8;
      const plan::Placement res = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      const plan::Placement off = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::cpu);
      plan::CandidateQuote r = make_quote("resident", res, res, llama_passes(2, prompt_rows, 1024, 0, false), {});
      plan::CandidateQuote o = make_quote("offloaded", off, off, llama_passes(2, prompt_rows, 1024, 0, true), {});
      r.prefill.fits = resident_fits;
      add_fake_samples_for_quote(in.speed, r);
      add_fake_samples_for_quote(in.speed, o);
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
    in.request_work.prompt_rows = 1024;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    auto layers = llama_layers(1, 1024, 0, 1024, true);
    supply_stage_kernels(layers);
    const interfaces::WorkStage* up = find_stage(layers[0], "weight_upload");
    const interfaces::WorkStage* front = find_stage(layers[0], "attn_qkv");
    check(up && front, "streamed layer has an upload and a front stage");
    const double upload_ms = up ? up->bytes / 1.6e7 + 0.005 : 0.0;
    const double front_ms = front ? fake_measured_stage_ms(*front) : 0.0;
    plan::CandidateQuote q = make_quote("streamed", p, p, [&] {
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 1024;
      pass.layers = std::move(layers);
      std::vector<plan::PassWorkQuote> out;
      out.push_back(std::move(pass));
      return out;
    }(), {});
    add_fake_samples_for_quote(in.speed, q);
    in.candidates.push_back(std::move(q));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "single streamed layer ranks");
    if (ranked.size() == 1 && upload_ms > 0 && front_ms > 0) {
      check(*ranked[0].prefill_ms >= upload_ms + front_ms - 1e-9,
            "first layer prices upload before compute: no overlap");
    }
  }

  {  // 5. Host memory contention: unknown serializes; numeric B_conc shares.
    auto contended_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 256;
      w.context_pos = 0;
      auto add = [&](const char* id, interfaces::WorkStage::Device dev, double bytes, double flops) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = dev;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        s.flops = flops;
        w.stages.push_back(s);
        return int(w.stages.size()) - 1;
      };
      const int front = add("front", interfaces::WorkStage::Device::gpu, 1e3, 1e6);
      const int a = add("x_d2h", interfaces::WorkStage::Device::pcie_d2h, 3e8, 0);
      const int b = add("x_cpu", interfaces::WorkStage::Device::cpu, 3e8, 4e9);
      const int m = add("x_merge", interfaces::WorkStage::Device::gpu, 0, 0);
      w.stages[size_t(a)].depends_on.push_back(front);
      w.stages[size_t(b)].depends_on.push_back(front);
      w.stages[size_t(m)].depends_on.push_back(a);
      w.stages[size_t(m)].depends_on.push_back(b);
      w.stages[size_t(m)].needs_sync = true;
      return w;
    };
    auto run_with = [&](plan::SpeedTable sp) {
      plan::RankInputs in;
      in.speed = std::move(sp);
      in.request_work.prompt_rows = 256;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 256;
      pass.layers = {contended_layers()};
      plan::CandidateQuote q = make_quote("contended", p, p, {std::move(pass)}, {}, 1, "qx", std::nullopt);
      add_fake_samples_for_quote(in.speed, q);
      // Set x_cpu sample to 14.0 ms (2.14e7 B/ms <= 2.3e7 B/ms) so it stays
      // above sp_low's bus floor while contending with x_d2h (1.6e7 B/ms).
      for (auto& mseries : in.speed.measurement_series) {
        if (mseries.timing_boundary == "x_cpu") {
          for (auto& pt : mseries.points) pt.min_ms = pt.max_ms = 14.0;
        }
      }
      in.candidates.push_back(std::move(q));
      return plan::rank_candidates(in);
    };
    auto sp_shared = test_speed();
    sp_shared.shared_ram_bytes_per_ms = {};  // unknown -> serialize host-RAM users
    const auto shared = run_with(sp_shared);
    auto sp_low = test_speed();
    sp_low.shared_ram_bytes_per_ms = {2.3e7, plan::TimeCountedBy::measurement, 4, "ram", false};
    const auto slowed = run_with(sp_low);
    auto sp_high = test_speed();
    sp_high.shared_ram_bytes_per_ms = {4.6e7, plan::TimeCountedBy::measurement, 4, "ram", false};
    const auto overlapped = run_with(sp_high);
    check(shared.size() == 1 && slowed.size() == 1 && overlapped.size() == 1,
          "contention fixture ranks under all three tables");
    if (shared.size() == 1 && slowed.size() == 1 && overlapped.size() == 1) {
      check(*shared[0].prefill_ms >= 28.0, "unknown concurrent rate serializes host-RAM users strictly");
      check(*slowed[0].prefill_ms < *shared[0].prefill_ms - 1.0, "low numeric B_conc slows contention");
      check(*overlapped[0].prefill_ms < *slowed[0].prefill_ms - 0.5,
            "high numeric B_conc overlaps where the low one contends");
      check(*overlapped[0].prefill_ms <= 19.5, "high numeric B_conc covers the combined demand");
    }
  }

  {  // 6. Anti-flap with an explicit remaining stretch and validated inputs.
    const plan::SwitchSaving short_req = plan::evaluate_switch(10, 10.0, 9.0, 5.0, 0.0, 1.0);
    check(short_req.valid && !short_req.should_switch && short_req.conservative_net_saving < 0,
          "(a) a short request does not switch");
    const plan::SwitchSaving crossing = plan::evaluate_switch(100, 100.0, 60.0, 5.0, 2.0, 3.0);
    check(crossing.valid && crossing.should_switch && near(crossing.conservative_net_saving, 30.0),
          "(b) a mid-request bucket crossing switches once");
    const plan::SwitchSaving no_double = plan::evaluate_switch(100, 100.0, 60.0, 5.0, 0.0, 3.0);
    check(no_double.valid && no_double.should_switch && near(no_double.conservative_net_saving, 32.0),
          "(c) the return inside switch_ms is never deducted twice");
    const plan::SwitchSaving back = plan::evaluate_switch(100, 60.0, 100.0, 5.0, 2.0, 3.0);
    check(back.valid && !back.should_switch, "(c) no switch back afterwards");
    // A negative estimate_error_ms never makes a losing switch pass.
    const plan::SwitchSaving neg_err = plan::evaluate_switch(100, 10.0, 9.0, 5.0, 0.0, -10.0);
    check(!neg_err.valid && !neg_err.should_switch, "a negative estimate_error_ms invalidates, never passes");
    const plan::SwitchSaving neg_stay = plan::evaluate_switch(100, -1.0, 9.0, 5.0, 0.0, 1.0);
    check(!neg_stay.valid && !neg_stay.should_switch, "a negative stay_ms invalidates");
    const plan::SwitchSaving no_stretch = plan::evaluate_switch(0, 100.0, 60.0, 5.0, 2.0, 3.0);
    check(!no_stretch.valid && !no_stretch.should_switch, "a non-positive remaining_tokens invalidates");
    const plan::SwitchSaving nan_in = plan::evaluate_switch(100, 100.0, 60.0, 5.0, 2.0,
                                                          std::numeric_limits<double>::quiet_NaN());
    check(!nan_in.valid && !nan_in.should_switch, "a non-finite input invalidates");
  }

  {  // 7. Unmeasured required transfer rates and fixed costs refuse with scope named.
    auto run_missing = [&](plan::SpeedTable sp, bool graph_switch, bool disk_stage) {
      plan::RankInputs in;
      in.speed = std::move(sp);
      in.request_work.prompt_rows = 1024;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      auto li = layer_input(0, 1024, 0, 1024, true);
      if (disk_stage) {
        li.placement.weight_on_disk = true;
        li.placement.disk_read_bytes = 1 << 20;
        li.placement.host_staging_bytes = 1 << 20;
      } else {
        li.placement.cpu_kv_begin = 0;
        li.placement.cpu_kv_end = 512;
      }
      std::vector<interfaces::LayerWork> layers{models::build_layer_work(li, llama_dims())};
      plan::CandidateQuote q = make_quote("needs-cost", p, p, [&] {
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = 1024;
        pass.layers = std::move(layers);
        return std::vector<plan::PassWorkQuote>{std::move(pass)};
      }(), {});
      add_fake_samples_for_quote(in.speed, q);
      if (graph_switch) {
        plan::PlacementChangeQuote e = zero_edge(p, p);
        e.needs_graph_capture = true;
        q.current_to_prefill = e;
        in.has_current_placement = true;
        in.current_placement = p;
      }
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      auto sp = test_speed();
      sp.copy_start_ms = {};
      const auto [ranked, refused] = run_missing(sp, false, false);
      check(ranked.empty() && refused_with(refused, "unmeasured scope") && refused_with(refused, "copy_start_ms"),
            "unmeasured copy_start_ms refuses with scope named");
    }
    {
      auto sp = test_speed();
      sp.sync_ms = {};
      const auto [ranked, refused] = [&] {
        plan::RankInputs in;
        in.speed = sp;
        in.request_work.prompt_rows = 64;
        in.cpu_threads = 8;
        const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
        plan::CandidateQuote q = make_quote("sync-req", p, p, llama_passes(1, 64, 64, 0, false), {});
        add_fake_samples_for_quote(in.speed, q);
        q.prefill.passes[0].layers[0].stages[0].device = interfaces::WorkStage::Device::pcie_h2d;
        q.prefill.passes[0].layers[0].stages[0].needs_sync = true;
        q.prefill.passes[0].layers[0].stages[0].bytes = 0;
        in.candidates.push_back(std::move(q));
        std::vector<plan::RejectedCandidate> ref;
        auto r = plan::rank_candidates(in, &ref);
        return std::pair(r, ref);
      }();
      check(ranked.empty() && refused_with(refused, "unmeasured scope") && refused_with(refused, "sync_ms"),
            "unmeasured sync_ms refuses with scope named");
    }
    {
      auto sp = test_speed();
      sp.graph_capture_ms = {};
      const auto [ranked, refused] = run_missing(sp, true, false);
      check(ranked.empty() && refused_with(refused, "unmeasured scope") && refused_with(refused, "graph_capture_ms"),
            "unmeasured graph_capture_ms refuses with scope named");
    }
    {
      auto sp = test_speed();
      sp.disk_read_bytes_per_ms = {};
      const auto [ranked, refused] = run_missing(sp, false, true);
      check(ranked.empty() && refused_with(refused, "unmeasured scope") &&
                refused_with(refused, "disk_read_bytes_per_ms"),
            "unmeasured disk_read_bytes_per_ms refuses with scope named");
    }
    {
      auto sp = test_speed();
      sp.shared_ram_bytes_per_ms = {};
      const auto [ranked, refused] = run_missing(sp, false, true);
      check(ranked.empty() && refused_with(refused, "unmeasured scope") &&
                refused_with(refused, "shared_ram_bytes_per_ms"),
            "unmeasured shared_ram_bytes_per_ms for host_ram_stage refuses with scope named");
    }
  }

  {  // B4: strict sample matching: precision, kernel, ranges, and device must
    // agree; mismatched samples never match and unmeasured stages refuse with
    // scope named. Phase does NOT isolate (Step 1: phase is observational,
    // never a scope key). Layer, timing boundary, and placement do NOT
    // isolate either (Fix 1: KernelScope ignores layer_index,
    // timing_boundary, and placement_id).
    const plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(p);
    auto run_with_samples = [&](plan::SpeedTable speed) {
      plan::RankInputs in;
      in.speed = std::move(speed);
      in.request_work.prompt_rows = 256;
      in.request_work.reused_prefix = 5000;
      in.cpu_threads = 8;
      auto passes = llama_passes(1, 256, 256, 5000, false);
      supply_stage_kernels(passes[0].layers);
      in.candidates.push_back(make_quote("m", p, p, std::move(passes), {}));
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    auto base_non_attn = [&]() {
      plan::SpeedTable s = test_speed();
      auto passes = llama_passes(1, 256, 256, 5000, false);
      supply_stage_kernels(passes[0].layers);
      for (const auto& st : passes[0].layers[0].stages) {
        if (st.stage_id != "attn_gpu") {
          add_exact_stage_sample(s, st, 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 1.0);
        }
      }
      return s;
    };
    // (a) A short-context sample never replaces a long-context stage (refuses with scope named).
    plan::SpeedTable short_sample = base_non_attn();
    add_scope_series_sample(short_sample, plan::WorkPhase::prefill, FLYX_DT_BF16,
                            interfaces::WorkStage::Device::gpu, "attn_gpu", "attn_gpu", 0, pkey, 0, 256, 10.0,
                            llama_dims());
    const auto [short_ranked, short_refused] = run_with_samples(short_sample);
    check(short_ranked.empty() && refused_with(short_refused, "unmeasured scope") &&
              refused_with(short_refused, "attn_gpu"),
          "(a) a short-context sample does NOT replace a long-context stage (refuses with scope named)");
    // (b) Wrong-precision and wrong-kernel samples never match (refuse with
    // scope named). Layer and timing boundary do NOT isolate (Fix 1:
    // KernelScope ignores layer_index and timing_boundary), and neither does
    // phase (Step 1: a decode-phase sample serves its identical prefill
    // scope; same-scope time differences are defects, not separate scopes).
    for (const char* name : {"wrong-precision", "wrong-kernel"}) {
      plan::SpeedTable s = base_non_attn();
      flyx_dtype precision = FLYX_DT_BF16;
      std::string kernel = "attn_gpu";
      std::string timing = "attn_gpu";
      int layer = 0;
      if (std::strcmp(name, "wrong-precision") == 0) {
        precision = FLYX_DT_F32;
      } else {
        kernel = "other";
      }
      add_scope_series_sample(s, plan::WorkPhase::prefill, precision, interfaces::WorkStage::Device::gpu, kernel,
                              timing, layer, pkey, 5000, 256, 10.0, llama_dims());
      const auto [r, f] = run_with_samples(s);
      check(r.empty() && refused_with(f, "unmeasured scope") && refused_with(f, "attn_gpu"),
            std::string("(b) a ") + name + " sample never matches (refuses with scope named)");
    }
    {
      // Step 1: a wrong-phase sample serves its identical scope (phase never
      // isolates). The single decode-phase point prices the prefill stage as
      // a typed bound and authorizes (sample_count 4).
      plan::SpeedTable s = base_non_attn();
      add_scope_series_sample(s, plan::WorkPhase::decode, FLYX_DT_BF16, interfaces::WorkStage::Device::gpu,
                              "attn_gpu", "attn_gpu", 0, pkey, 5000, 256, 10.0, llama_dims());
      const auto [r, f] = run_with_samples(s);
      check(r.size() == 1 && r[0].authorized_for_execution,
            "(b) a wrong-phase sample still serves its identical scope (phase never isolates)");
    }
  }

  {  // Step 1: KernelScope matches by kernel + LayerDims (exact struct
    // equality) + device + dtype (+ cpu_threads for CPU stages only).
    // layer_index, placement_id, timing_boundary/stage_id, and phase NEVER
    // isolate: a point measured on layer 5 serves identical-dims layer 6, a
    // point measured under candidate A serves candidate B, and a prefill
    // point serves an identical decode stage. GPU kernels ignore cpu_threads;
    // CPU stages key on it.
    auto run_scope_case = [&](interfaces::LayerDims series_dims, const std::string& series_kernel,
                              interfaces::WorkStage::Device series_dev, flyx_dtype series_prec,
                              plan::WorkPhase series_phase, int series_threads, int series_layer,
                              const std::string& series_pkey, interfaces::LayerDims query_dims,
                              const std::string& query_kernel, interfaces::WorkStage::Device query_dev,
                              flyx_dtype query_prec, int /*query_layer*/) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.phase = series_phase;
      ms.precision = series_prec;
      ms.placement_id = series_pkey;
      ms.device = series_dev;
      ms.kernel = series_kernel;
      ms.timing_boundary = "sg";
      ms.layer_index = series_layer;
      ms.cpu_threads = series_threads;
      ms.dims = series_dims;
      ms.fixed_context_pos = 0;
      ms.points.push_back({64, 0, 0, 1e9, 5.0, 5.0, 4});
      std::string scope_diag;
      check(plan::insert_measurement_series(in.speed, ms, &scope_diag), "scope series inserts");
      const plan::Placement qp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
      interfaces::LayerWork lw;
      lw.layer_index = 0;  // must equal its position in the pass (validation, not scope)
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "sg";
      st.kernel = query_kernel;
      st.device = query_dev;
      st.precision = query_prec;
      st.flops = 1e9;
      st.dims = query_dims;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("scope", qp, qp, {std::move(pass)}, {}, 1, "qscope");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    const plan::Placement pa = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey_a = plan::make_placement_id(pa);
    plan::Placement pb = pa;
    pb.gpu_layers = 1;
    const std::string pkey_b = plan::make_placement_id(pb);
    const interfaces::LayerDims dims_a = llama_dims();
    interfaces::LayerDims dims_b = llama_dims();
    dims_b.hidden = 256;
    using Device = interfaces::WorkStage::Device;
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 5, pkey_a, dims_a, "kern",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution,
            "Fix 1: point on layer 5 serves identical-dims layer 0 (layer never isolates)");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 0, pkey_b, dims_a, "kern",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution,
            "Fix 1: point under candidate A serves candidate B (placement never isolates)");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 0, pkey_a, dims_b, "kern",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Fix 1: differing LayerDims never cross-match");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 0, pkey_a, dims_a, "other",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Fix 1: differing kernel never cross-matches");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 0, pkey_a, dims_a, "kern",
                                                    Device::cpu, FLYX_DT_BF16, 0);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Fix 1: differing device never cross-matches");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 8, 0, pkey_a, dims_a, "kern",
                                                    Device::gpu, FLYX_DT_F32, 0);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Fix 1: differing dtype never cross-matches");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::decode, 8, 0, pkey_a, dims_a, "kern",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution,
            "Step 1: a decode-phase point serves its identical prefill scope (phase never isolates)");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::gpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 1, 0, pkey_a, dims_a, "kern",
                                                    Device::gpu, FLYX_DT_BF16, 0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution,
            "Step 1: GPU kernels ignore cpu_threads (threads never isolate GPU stages)");
    }
    {
      const auto [ranked, refused] = run_scope_case(dims_a, "kern", Device::cpu, FLYX_DT_BF16,
                                                    plan::WorkPhase::prefill, 1, 0, pkey_a, dims_a, "kern",
                                                    Device::cpu, FLYX_DT_BF16, 0);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Step 1: CPU stages still isolate on cpu_threads");
    }
  }

  {  // B4: whole-layer replacement is strict, convex, and footprint-real; a
    // roofline-vs-measurement gap records a diagnostic while ranking the sample.
    auto run_with_samples = [&](plan::SpeedTable speed, bool with_peaks = true) {
      plan::RankInputs in;
      in.speed = std::move(speed);
      if (with_peaks) in.diagnostic_peaks = nominal_peaks();
      in.request_work.prompt_rows = 256;
      in.request_work.reused_prefix = 5000;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      auto passes = llama_passes(1, 256, 256, 5000, false);
      supply_stage_kernels(passes[0].layers);
      in.candidates.push_back(make_quote("m", p, p, std::move(passes), {}));
      std::vector<plan::MeasuredTimeDiff> diffs;
      auto ranked = plan::rank_candidates(in, nullptr, &diffs);
      return std::pair(ranked, diffs);
    };
    const std::string pkey = plan::make_placement_id(
        make_placement(256, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram));
    // (a) A whole-layer sample declaring its stages counts ONCE, with
    // an explicit non-empty boundary.
    plan::SpeedTable whole_sample = test_speed();
    whole_sample.measured_block_ms.push_back(whole_layer_sample(
        "layer_body", 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 256, 10.0,
        {"attn_qkv", "attn_gpu", "attn_o", "kv_writeback", "ffn"}));
    const auto [whole_ranked, whole_diffs] = run_with_samples(whole_sample);
    plan::SpeedTable single_stages = test_speed();
    {
      auto passes = llama_passes(1, 256, 256, 5000, false);
      supply_stage_kernels(passes[0].layers);
      add_fake_samples_for_layers(single_stages, passes[0].layers, pkey, plan::WorkPhase::prefill, 5000, 5256, 256);
    }
    const auto [bare_ranked, bare_diffs] = run_with_samples(single_stages);
    check(whole_ranked.size() == 1, "whole-layer sample still ranks");
    if (whole_ranked.size() == 1 && bare_ranked.size() == 1) {
      check(near(*whole_ranked[0].prefill_ms, 10.0, 1e-9),
            "(a) a whole-layer sample is counted ONCE, never added on top of its stages");
      check(*whole_ranked[0].prefill_ms > *bare_ranked[0].prefill_ms,
            "(a) the whole-layer measurement replaces the sum over the listed stages");
    }
    // (b) A non-convex listed set ignores the replacement: individual stage samples stand.
    {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 256;
      w.context_pos = 5000;
      auto add = [&](const char* id, double bytes, std::vector<int> deps = {}) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = interfaces::WorkStage::Device::gpu;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        s.depends_on = std::move(deps);
        w.stages.push_back(s);
      };
      add("a", 4e8 * 2.0);          // 2 ms
      add("x", 4e8 * 3.0, {0});     // 3 ms, between a and b
      add("b", 4e8 * 4.0, {1});     // 4 ms
      plan::SpeedTable s = test_speed();
      s.measured_block_ms.push_back(whole_layer_sample("layer_body", 0, pkey, plan::WorkPhase::prefill, 5000,
                                                     5256, 256, 256, 10.0, {"a", "b"}));
      add_exact_stage_sample(s, w.stages[0], 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 2.0);
      add_exact_stage_sample(s, w.stages[1], 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 3.0);
      add_exact_stage_sample(s, w.stages[2], 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 4.0);
      plan::RankInputs in;
      in.speed = std::move(s);
      in.request_work.prompt_rows = 256;
      in.request_work.reused_prefix = 5000;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      plan::PassWorkQuote pass;
      pass.context_pos = 5000;
      pass.rows = 256;
      pass.layers = {w};
      in.candidates.push_back(make_quote("nc", p, p, {std::move(pass)}, {}));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 9.0, 1e-9),
            "(b) a non-convex listed set ignores the replacement");
    }
    // (c) The real resource footprint: a whole-layer block covering a CPU
    // stage advances the CPU timeline too.
    {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 256;
      w.context_pos = 5000;
      auto add = [&](const char* id, interfaces::WorkStage::Device dev, double bytes) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = dev;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        w.stages.push_back(s);
      };
      add("a", interfaces::WorkStage::Device::gpu, 4e8 * 1.0);
      add("b", interfaces::WorkStage::Device::cpu, 3e7 * 5.0);
      add("e", interfaces::WorkStage::Device::cpu, 3e7 * 1.0);  // no deps: only the footprint holds it
      plan::SpeedTable s = test_speed();
      plan::MeasuredStageSample m = whole_layer_sample("layer_body", 0, pkey, plan::WorkPhase::prefill, 5000, 5256,
                                                       256, 256, 10.0, {"a", "b"});
      m.device = interfaces::WorkStage::Device::gpu;
      m.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::cpu};
      s.measured_block_ms.push_back(m);
      add_exact_stage_sample(s, w.stages[2], 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 1.0);
      plan::RankInputs in;
      in.speed = std::move(s);
      in.request_work.prompt_rows = 256;
      in.request_work.reused_prefix = 5000;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      plan::PassWorkQuote pass;
      pass.context_pos = 5000;
      pass.rows = 256;
      pass.layers = {w};
      in.candidates.push_back(make_quote("fp", p, p, {std::move(pass)}, {}));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && *ranked[0].prefill_ms >= 10.99,
            "(c) the whole-layer block advances every resource it touches");
    }
    // (d) A roofline-vs-measurement gap records a diagnostic; ranking uses it.
    plan::SpeedTable gap_sample = single_stages;
    for (auto& ms : gap_sample.measurement_series) {
      if (ms.timing_boundary == "attn_gpu") {
        for (auto& pt : ms.points) pt.min_ms = pt.max_ms = 10.0;
      }
    }
    const auto [gap_ranked, gap_diffs] = run_with_samples(gap_sample, true);
    check(gap_ranked.size() == 1 && !gap_diffs.empty(), "(d) a roofline gap records a diagnostic");
    if (!gap_diffs.empty())
      check(gap_diffs[0].has_enough_samples && gap_diffs[0].stage_id == "attn_gpu",
            "(d) the diagnostic names the mismatching stage");
    if (gap_ranked.size() == 1 && bare_ranked.size() == 1)
      check(*gap_ranked[0].prefill_ms > *bare_ranked[0].prefill_ms,
            "(d) ranking uses the measurement, not the faster roofline");
    // (e) A matching sample without diagnostic_peaks (or unpriceable roofline)
    // still prices: the gap is skipped, never a refusal.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.diagnostic_peaks = nominal_peaks();
      in.diagnostic_peaks->vram_bytes_per_ms = 0;  // roofline needs it, the samples do not
      in.request_work.prompt_rows = 256;
      in.request_work.reused_prefix = 5000;  // the pass covers [5000, 5256)
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      auto layers = llama_layers(1, 256, 5000, 256, false);
      supply_stage_kernels(layers);
      for (const auto& st : layers[0].stages) {
        if (st.device == interfaces::WorkStage::Device::gpu)
          add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 5000, 5256, 256, 10.0);
      }
      plan::PassWorkQuote pass;
      pass.context_pos = 5000;
      pass.rows = 256;
      pass.layers = std::move(layers);
      in.candidates.push_back(make_quote("g", p, p, {std::move(pass)}, {}));
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, nullptr, &diffs);
      check(ranked.size() == 1, "(e) a matching sample prices even where the roofline cannot");
      check(diffs.empty(), "(e) the unpriceable roofline gap is skipped, never a refusal");
    }
  }

  {  // B4: authorization is execution proof only. Unmeasured stages refuse;
    // measured samples + measured quote authorize.
    auto auth_layers = [&](const std::string& pkey, plan::SpeedTable& speed, bool with_samples) {
      auto layers = llama_layers(1, 256, 0, 256, false);
      supply_stage_kernels(layers);
      if (with_samples) {
        for (const auto& st : layers[0].stages) {
          if (st.device == interfaces::WorkStage::Device::gpu)
            add_exact_stage_sample(speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 256, 256, 10.0);
        }
      }
      return layers;
    };
    auto run_auth = [&](bool use_samples, bool proven_bound, interfaces::BytesCountedBy bytes, uint64_t epoch) {
      plan::RankInputs in;
      in.speed = measured_speed();
      in.request_work.prompt_rows = 256;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(p);
      auto layers = auth_layers(pkey, in.speed, use_samples && !proven_bound);
      if (proven_bound) {
        for (const auto& st : layers[0].stages) {
          if (st.device != interfaces::WorkStage::Device::gpu) continue;
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::rows;
          ms.phase = plan::WorkPhase::prefill;
          ms.precision = st.precision;
          ms.placement_id = pkey;
          ms.device = st.device;
          ms.kernel = st.kernel;
          ms.timing_boundary = st.stage_id;
          ms.layer_index = 0;
          ms.cpu_threads = 8;
          ms.dims = st.dims;
          ms.fixed_context_pos = 0;
          ms.points = {{128, 0, 0, st.flops > 0 ? st.flops * 0.5 : st.bytes * 0.5, 5.0, 5.0, 4},
                       {512, 0, 0, st.flops > 0 ? st.flops * 2.0 : st.bytes * 2.0, 12.0, 12.0, 4}};
          std::string bound_diag;
          check(plan::insert_measurement_series(in.speed, ms, &bound_diag), "bound series inserts");
        }
      } else if (use_samples) {
        // auth_layers already inserted the exact one-point series above.
      }
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 256;
      pass.layers = std::move(layers);
      plan::CandidateQuote q = make_quote("a", p, p, {std::move(pass)}, {}, epoch, "qa");
      q.bytes_counted_by = bytes;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      const auto [ranked, refused] = run_auth(false, false, interfaces::BytesCountedBy::backend_formula, 1);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "unmeasured compute stages refuse with scope named (never fall back to peak-rate estimates)");
    }
    {
      const auto [ranked, refused] = run_auth(true, false, interfaces::BytesCountedBy::measurement, 1);
      check(ranked.size() == 1 && !ranked[0].has_estimates && ranked[0].authorized_for_execution,
            "elapsed-time samples plus a measured quote authorize execution");
    }
    {
      const auto [ranked, refused] = run_auth(true, true, interfaces::BytesCountedBy::measurement, 1);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution && !ranked[0].stage_time_bounds.empty(),
            "a typed StageTimeBound from MeasurementSeries authorizes execution");
    }
    {
      const auto [ranked, refused] = run_auth(true, false, interfaces::BytesCountedBy::measurement, 0);
      check(ranked.size() == 1 && !ranked[0].authorized_for_execution,
            "epoch 0 never authorizes execution");
    }
    {
      const auto [ranked, refused] = run_auth(true, false, interfaces::BytesCountedBy::estimate, 1);
      check(ranked.size() == 1 && ranked[0].has_estimates && !ranked[0].authorized_for_execution,
            "an estimated byte quote never authorizes execution");
    }
    {  // Estimated routing clears authorization on a MoE layer.
      plan::RankInputs in;
      in.speed = measured_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      interfaces::ExpertRowCounts estimated;
      estimated.rows_per_expert = {std::vector<double>(8, 0.25)};
      estimated.counted_by = interfaces::BytesCountedBy::estimate;
      const plan::Placement p = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(p);
      auto li = layer_input(0, 1, 0, 1, false, &estimated);
      li.placement.gpu_experts = {0, 1, 2, 3, 4, 5, 6, 7};
      li.placement.cold_expert_indices = {};
      std::vector<interfaces::LayerWork> layers{models::build_layer_work(li, moe_dims())};
      supply_stage_kernels(layers);
      layers[0].routing_counted_by = interfaces::BytesCountedBy::estimate;
      plan::DecodeIntervalQuote iv;
      iv.context_begin = 0;
      iv.context_end = 8;
      iv.decode_rows = 1;
      iv.tokens_per_round = 1;
      iv.layers = std::move(layers);
      // Matched elapsed-time samples for every stage: the only unproven
      // input left is the estimated routing.
      for (const auto& st : iv.layers[0].stages) {
        add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::decode, 0, 8, 1, 10.0);
      }
      plan::CandidateQuote q = make_quote("m", p, p, {}, {std::move(iv)}, 1, "qm");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && ranked[0].has_estimates && !ranked[0].authorized_for_execution,
            "estimated routing forces has_estimates and never authorizes execution");
    }
  }

  {  // B5: strict current_to_prefill endpoints: supplied without a verified
    // current placement, or running another change, refuses.
    auto run_edge = [&](bool has_current_placement, const plan::Placement& cur, const plan::Placement& from,
                        const plan::Placement& to) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote q = make_quote("e", pre, pre, llama_passes(1, 64, 64, 0, false), {});
      plan::PlacementChangeQuote e = zero_edge(from, to);
      q.current_to_prefill = e;
      add_fake_samples_for_quote(in.speed, q);
      in.has_current_placement = has_current_placement;
      in.current_placement = cur;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement other = pre;
    other.gpu_layers = 1;
    {
      const auto [ranked, refused] = run_edge(false, pre, pre, pre);
      check(ranked.empty() && refused_with(refused, "without verified current_placement"),
            "a current_to_prefill edge without has_current_placement refuses");
    }
    {
      const auto [ranked, refused] = run_edge(true, pre, other, pre);
      check(ranked.empty() && refused_with(refused, "edge mismatch"),
            "a current_to_prefill edge running another change refuses");
    }
    {
      const auto [ranked, refused] = run_edge(true, other, other, pre);
      check(ranked.size() == 1, "a matching current_to_prefill edge ranks");
    }
  }

  {  // B5: directional KV switch moves price on their own queues; unknown KV
    // is never confused with 0 KV.
    auto run_kv = [&](bool stays, std::optional<uint64_t> down, std::optional<uint64_t> up,
                      std::optional<uint64_t> staging) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::CandidateQuote q =
          make_quote("sw", pre, dec, llama_passes(1, 64, 64, 0, false), single_interval(1, 64, 8, 1, 1.0));
      auto& e = *q.prefill_to_decode;
      e.kv_stays_in_place = stays;
      e.kv_download_bytes = down;
      e.kv_upload_bytes = up;
      e.kv_staging_bytes = staging;
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      return std::pair(plan::rank_candidates(in, &refused), refused);
    };
    {
      const auto [ranked, refused] = run_kv(false, std::nullopt, 0ULL, 0ULL);
      check(ranked.empty() && refused_with(refused, "kv_download_bytes"),
            "a missing KV download quote refuses instead of reading as 0");
    }
    {
      // download 1.6e8 on D2H (10 s? no: 10 ms) + start, upload same on H2D,
      // staging 3e7 on host RAM (1 ms).
      const auto [ranked, refused] =
          run_kv(false, std::optional<uint64_t>(160000000ULL), std::optional<uint64_t>(160000000ULL),
                 std::optional<uint64_t>(30000000ULL));
      check(ranked.size() == 1, "a fully quoted KV move ranks");
      if (ranked.size() == 1) {
        check(near(ranked[0].switch_ms, 2.0 * (160000000.0 / 1.6e7 + 0.005) + 30000000.0 / 3e7, 1e-9),
              "KV download/upload price on their PCIe queues plus copy starts, staging on host RAM");
      }
    }
  }

  {  // B4 gates: invalid inputs refuse everything; the TTFT bar always binds,
    // even with a cached (empty) prompt.
    auto run_gated = [&](plan::SpeedLimits speed_limits, int prompt_rows) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = prompt_rows;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.request_work.tokens_per_round = 1;
      in.cpu_threads = 8;
      in.speed_limits = speed_limits;
      const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote q =
          make_quote("g", p, p, prompt_rows > 0 ? llama_passes(1, prompt_rows, 64, 0, false)
                                                : std::vector<plan::PassWorkQuote>{},
                     single_interval(1, prompt_rows, 8, 1, 1.0), 1, "qg");
      q.prefill_to_decode.reset();  // same placement: no edge needed
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      return std::pair(plan::rank_candidates(in, &refused), refused);
    };
    {
      plan::SpeedLimits g;
      g.min_tokens_per_second = -1;
      const auto [ranked, refused] = run_gated(g, 64);
      check(ranked.empty() && refused_with(refused, "invalid gate"), "a negative gate refuses everything");
    }
    {
      plan::SpeedLimits g;
      g.chat_decode_ms_per_token = std::numeric_limits<double>::quiet_NaN();
      const auto [ranked, refused] = run_gated(g, 64);
      check(ranked.empty() && refused_with(refused, "invalid gate"), "a non-finite gate refuses everything");
    }
    {
      plan::SpeedLimits g;
      g.chat_ttft_ms = 1.0;  // 1 ms baseline: a 50 ms current switch refuses, even cached
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      in.speed_limits = g;
      in.has_current_placement = true;
      const plan::Placement cur = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::cpu);
      const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
      in.current_placement = cur;
      plan::CandidateQuote q =
          make_quote("g", p, p, {}, single_interval(1, 0, 8, 1, 1.0), 1, "qg");
      plan::PlacementChangeQuote e = zero_edge(cur, p);
      e.measured_elapsed_ms = 50.0;  // a 50 ms TTFT against a 1 ms baseline
      q.current_to_prefill = e;
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(in, &refused).empty() && refused_with(refused, "TTFT"),
            "the TTFT bar binds even a cached prompt");
    }
  }

  {  // TTFT is the first-token event per generation.cpp:247,256,644: the
    // transition into prefill (current switch, if any) plus the uncached
    // prompt passes including the tail pass that emits token 1 (and the exact
    // replay step for a fully cached prompt). It never adds the first steady
    // decode round or the prefill->decode switch, which run after the token.
    auto both_edges_inputs = [&](int remaining, double tpr0) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 1024;
      in.request_work.remaining_decode_tokens = remaining;
      in.request_work.decode_rows = 1;
      in.request_work.tokens_per_round = 1;
      in.cpu_threads = 8;
      const plan::Placement cur = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      const plan::Placement pre = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      const plan::Placement dec = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote q = make_quote("both", pre, dec, llama_passes(1, 1024, 1024, 0, false),
                                          remaining > 0 ? llama_intervals(1, 1024, remaining, 1, 1.0,
                                                                           {{remaining / 2, tpr0},
                                                                            {remaining - remaining / 2, 1.0}})
                                                        : std::vector<plan::DecodeIntervalQuote>{});
      auto edge = [&](const plan::Placement& from, const plan::Placement& to) {
        plan::PlacementChangeQuote e = zero_edge(from, to);
        e.measured_elapsed_ms = 3.0;  // measured: prices directly and proves
        return e;
      };
      q.current_to_prefill = edge(cur, pre);
      if (remaining > 0) q.prefill_to_decode = edge(pre, dec);
      add_fake_samples_for_quote(in.speed, q);
      in.has_current_placement = true;
      in.current_placement = cur;
      in.candidates.push_back(std::move(q));
      return in;
    };
    {
      plan::RankInputs in = both_edges_inputs(64, 2.0);
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, "both-edges candidate ranks");
      if (ranked.size() == 1) {
        // First interval: 32 tokens at 2/round over a 1-row round.
        plan::RankInputs one;
        one.speed = test_speed();
        one.request_work.remaining_decode_tokens = 1;
        one.request_work.reused_prefix = 1024;  // decode_base is reused_prefix + prompt_rows
        one.cpu_threads = 8;
        const plan::Placement dec = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                                   interfaces::ColdExpertPath::gpu_reads_ram);
        plan::CandidateQuote qo = make_quote("o", dec, dec, llama_passes(1, 1, 1, 1023, false),
                                             llama_intervals(1, 1024, 1, 1, 2.0, {{1, 2.0}}), 1, "qo");
        add_fake_samples_for_quote(one.speed, qo);
        one.candidates.push_back(std::move(qo));
        const auto r1 = plan::rank_candidates(one);
        check(r1.size() == 1, "first-interval round prices");
        if (r1.size() == 1) {
          check(near(ranked[0].ttft_ms, 3.0 + *ranked[0].prefill_ms, 1e-6),
                "ttft binds first-token emission: current switch + prefill tail (no decode switch/round)");
          check(near(ranked[0].switch_ms, 6.0, 1e-9), "measured switch edges price directly");
        }
      }
    }
    {
      plan::RankInputs in = both_edges_inputs(0, 1.0);
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, "remaining == 0 ranks without decode");
      if (ranked.size() == 1) {
        check(near(ranked[0].switch_ms, 3.0, 1e-9), "remaining == 0 skips prefill_to_decode");
        check(near(ranked[0].ttft_ms, ranked[0].switch_ms + *ranked[0].prefill_ms, 1e-9),
              "ttft without decode is the current switch plus prefill");
      }
    }
  }

  {  // OffloadCandidate carries BOTH priced placements, kept distinct.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 1024;
    in.request_work.remaining_decode_tokens = 64;
    in.request_work.decode_rows = 1;
    in.request_work.tokens_per_round = 1;
    in.cpu_threads = 8;
    const plan::Placement pre = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement dec = pre;
    dec.rows_per_pass = 1;
    dec.cold_path = interfaces::ColdExpertPath::cpu;
    plan::CandidateQuote q = make_quote("split", pre, dec, llama_passes(2, 1024, 1024, 0, false),
                                        single_interval(2, 1024, 64, 1, 1.0), 3, "qs");
    add_fake_samples_for_quote(in.speed, q);
    in.candidates.push_back(std::move(q));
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
    auto streamed_inputs = [&](interfaces::PrefillOrder order, int buffer_count, int layers) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 2048;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(1024, order, interfaces::ColdExpertPath::gpu_reads_ram);
      p.gpu_layers = layers;
      plan::CandidateQuote q =
          make_quote("s", p, p, llama_passes(layers, 2048, 1024, 0, true), {}, 1, "qbuf", buffer_count);
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      return in;
    };
    const auto ranked1 = plan::rank_candidates(streamed_inputs(interfaces::PrefillOrder::pass_by_pass, 1, 2));
    const auto ranked2 = plan::rank_candidates(streamed_inputs(interfaces::PrefillOrder::pass_by_pass, 2, 2));
    check(ranked1.size() == 1 && ranked2.size() == 1, "streamed buffers rank under both pool sizes");
    if (ranked1.size() == 1 && ranked2.size() == 1)
      check(*ranked1[0].prefill_ms > *ranked2[0].prefill_ms,
            "buffer_count 1 serializes uploads where 2 pipelines them");
    {
      plan::RankInputs in = streamed_inputs(interfaces::PrefillOrder::layer_by_layer, 1, 1);
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, "single-layer vertical ranks");
      if (ranked.size() == 1) {
        auto layers = llama_layers(1, 1024, 0, 1024, true);
        const double up = find_stage(layers[0], "weight_upload")->bytes / 1.6e7 + 0.005;
        check(*ranked[0].prefill_ms >= up - 1e-9, "layer_by_layer compute waits for weight_upload");
      }
    }
  }

  {  // B6: a single run builds an exact table ONLY for its own evaluated
    // prompt length: a hit at 64, refusals at 65 and 128. Zero line-fitting,
    // zero extrapolation, zero authorization carry-over.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 64;
    in.request_work.remaining_decode_tokens = 64;
    in.cpu_threads = 8;
    plan::OffloadCandidate c;
    c.candidate_id = "only";
    c.quote_epoch = 7;
    c.quote_id = "only";
    c.switch_ms = 4.0;
    c.decode_ms = 6.0;
    c.prefill_ms = 51.2;
    c.whole_ms = 61.2;
    c.authorized_for_execution = true;
    c.cpu_threads = in.cpu_threads;
    c.speed_table_version = in.speed.version;
    c.speed_limits = in.speed_limits;
    c.request_work = in.request_work;
    c.current_placement = in.current_placement;
    c.has_current_placement = in.has_current_placement;
    plan::BestCandidateTable table = plan::build_best_candidate_table({c}, in, 32);
    check(table.valid, "single-run table builds");
    check(table.min_prompt_rows == 64 && table.max_prompt_rows == 64, "the table covers exactly [64, 64]");
    auto q_at = [&](int prompt) {
      plan::PickQuery q;
      q.request_work = in.request_work;
      q.request_work.prompt_rows = prompt;
      q.speed_limits = in.speed_limits;
      q.cpu_threads = 8;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 7;
      return q;
    };
    {
      const plan::PickResult r = plan::pick_candidate(table, q_at(64));
      const auto* e = plan::picked_candidate(table, r);
      check(r.valid && e && e->candidate_id == "only" && e->authorized_for_execution,
            "a single run hits exactly at its evaluated prompt length");
    }
    check(!plan::pick_candidate(table, q_at(65)).valid, "a single run refuses 65 (no extrapolation)");
    check(!plan::pick_candidate(table, q_at(128)).valid, "a single run refuses 128 (no extrapolation)");
  }

  {  // B6: exact envelopes keep every interior winner; tables are exact in
    // [min_prompt_rows, max_prompt_rows] and refuse everything outside.
    auto scored = [&](const std::string& id, int rows, double sw, double dec, double pre, bool auth = false) {
      plan::OffloadCandidate c;
      c.candidate_id = id;
      c.quote_epoch = 7;
      c.quote_id = id;
      c.rows_per_pass = rows;
      c.switch_ms = sw;
      c.decode_ms = dec;
      c.prefill_ms = pre;
      c.whole_ms = sw + dec + pre;
      c.authorized_for_execution = auth;
      return c;
    };
    // B 40.24 at 1024 (10+30+10.24), A 61.2 (4+6+51.2), X 70.24, Y 80.24,
    // E5 42.72 (6+6+30.72): E5 wins strictly in the interior (19.68 at 256)
    // while A wins short (13.2 at 64) and B long (70.96 at 4096).
    const std::vector<plan::OffloadCandidate> ranked{scored("B", 1024, 10.0, 20.0, 10.24),
                                                     scored("A", 256, 4.0, 6.0, 51.2),
                                                     scored("X", 1024, 50.0, 10.0, 10.24),
                                                     scored("Y", 1024, 60.0, 10.0, 10.24),
                                                     scored("E5", 1024, 6.0, 6.0, 30.72)};
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 1024;
    in.request_work.remaining_decode_tokens = 64;
    in.speed_limits.chat_ttft_ms = 500;
    in.cpu_threads = 8;
    // Proven pieces, one per candidate over [0, 8191]: the exact lower
    // envelope keeps every interior winner (E5 at 256).
    auto piece_of = [&](const plan::OffloadCandidate& c) {
      plan::CandidateCostPiece p;
      p.candidate_id = c.candidate_id;
      p.quote_epoch = c.quote_epoch;
      p.quote_id = c.quote_id;
      p.prefill = c.prefill;
      p.decode = c.decode;
      p.rows_per_pass = c.rows_per_pass;
      p.prompt_lo = 0;
      p.prompt_hi = 8191;
      p.base_ms = c.switch_ms + c.decode_ms;
      p.per_row_ms = (c.prefill_ms ? *c.prefill_ms : 0) / 1024.0;
      p.has_estimates = c.has_estimates;
      p.authorized_for_execution = c.authorized_for_execution;
      p.cpu_threads = in.cpu_threads;
      p.speed_table_version = in.speed.version;
      p.speed_limits = in.speed_limits;
      p.request_work = in.request_work;
      p.current_placement = in.current_placement;
      p.has_current_placement = in.has_current_placement;
      return p;
    };
    std::vector<plan::CandidateCostPiece> pieces;
    for (const auto& c : ranked) pieces.push_back(piece_of(c));
    plan::BestCandidateTable table = plan::build_best_candidate_table_pieces(pieces, in, 1024, 0, 8191);
    check(table.valid, "piece-envelope table builds");
    check(table.min_prompt_rows == 0 && table.max_prompt_rows == 8191, "the table covers its exact range");
    auto q_at = [&](int prompt) {
      plan::PickQuery q;
      q.request_work = in.request_work;
      q.request_work.prompt_rows = prompt;
      q.speed_limits = in.speed_limits;
      q.cpu_threads = 8;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 7;
      return q;
    };
    {
      const plan::PickResult r = plan::pick_candidate(table, q_at(256));
      const auto* e = plan::picked_candidate(table, r);
      check(r.valid && e && e->candidate_id == "E5",
            "candidate #5 outside the build top-4 enters Bucket 0 and wins at prompt_rows 256");
      check(r.valid && !r.quote_id.empty() && r.quote_id == "E5",
            "pick returns the winning quote_id as a non-empty string_view");
      // Independent rank_candidates at the interior point agrees.
      plan::RankInputs indep = in;
      indep.request_work.prompt_rows = 256;
      indep.request_work.remaining_decode_tokens = 0;  // prefill-only probes
      indep.candidates.clear();
      for (const auto& c : ranked) {
        plan::CandidateQuote q;
        q.epoch = 7;
        q.quote_id = c.candidate_id;
        q.candidate_id = c.candidate_id;
        q.prefill.placement = c.prefill;
        q.decode.placement = c.decode;
        q.prefill.capacity_known = q.prefill.fits = true;
        q.decode.capacity_known = q.decode.fits = true;
        q.prefill.buffer_count = q.decode.buffer_count = 2;
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = 256;
        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = 256;
        const double fixed = c.switch_ms + c.decode_ms;
        const std::string pk = plan::make_placement_id(c.prefill);
        {
          interfaces::WorkStage fst;
          fst.stage_id = "fixed";
          fst.kernel = "fixed_" + c.candidate_id;
          fst.device = interfaces::WorkStage::Device::gpu;
          fst.bytes = fixed * 4e8;
          lw.stages.push_back(fst);
          add_exact_stage_sample(indep.speed, fst, 0, pk, plan::WorkPhase::prefill, 0, 256, 256, fixed);
        }
        for (int s = 0; s < 4; ++s) {
          interfaces::WorkStage st;
          st.stage_id = "probe" + std::to_string(s);
          st.kernel = st.stage_id + "_" + c.candidate_id;
          st.device = interfaces::WorkStage::Device::gpu;
          const double seg_ms = (c.prefill_ms ? *c.prefill_ms : 0) / 4.0 * 0.25;
          st.bytes = seg_ms * 4e8;
          st.flops = seg_ms * 1e11;
          if (s > 0) st.depends_on = {s - 1};
          lw.stages.push_back(st);
          add_exact_stage_sample(indep.speed, st, 0, pk, plan::WorkPhase::prefill, 0, 256, 256, seg_ms);
        }
        pass.layers = {lw};
        q.prefill.passes = {pass};
        indep.candidates.push_back(std::move(q));
      }
      const auto ir = plan::rank_candidates(indep);
      check(!ir.empty() && ir[0].candidate_id == "E5", "independent rank_candidates agrees at the interior point");
    }
    {
      // Every bucket holds at most 4 exact envelope segments.
      for (const auto& b : table.buckets) check(b.entries.size() <= 4, "every bucket holds at most 4 pieces");
      // Crossings: cheap-fixed A wins short, cheap-scaling B wins long.
      const plan::PickResult short_r = plan::pick_candidate(table, q_at(64));
      const plan::PickResult long_r = plan::pick_candidate(table, q_at(4096));
      const auto* se = plan::picked_candidate(table, short_r);
      const auto* le = plan::picked_candidate(table, long_r);
      check(short_r.valid && se && se->candidate_id == "A", "short prompt crosses to A inside its bucket");
      check(long_r.valid && le && le->candidate_id == "B", "long prompt crosses to B inside its bucket");
    }
  }

  {  // B6: pieces keep authorization strictly scoped to their own interval.
    // Same candidate, two adjacent pieces: [0, 100] measured (authorized),
    // [101, 200] estimated (not authorized). No bleed either way.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 100;
    in.request_work.remaining_decode_tokens = 64;
    in.cpu_threads = 8;
    auto piece = [&](int lo, int hi, bool auth, const std::string& qid) {
      plan::CandidateCostPiece p;
      p.candidate_id = "K";
      p.quote_epoch = 7;
      p.quote_id = qid;
      p.rows_per_pass = 1;
      p.prompt_lo = lo;
      p.prompt_hi = hi;
      p.base_ms = 12.0;
      p.per_row_ms = 0.03;
      p.has_estimates = !auth;
      p.authorized_for_execution = auth;
      p.cpu_threads = in.cpu_threads;
      p.speed_table_version = in.speed.version;
      p.speed_limits = in.speed_limits;
      p.request_work = in.request_work;
      p.current_placement = in.current_placement;
      p.has_current_placement = in.has_current_placement;
      return p;
    };
    plan::BestCandidateTable table =
        plan::build_best_candidate_table_pieces({piece(0, 100, true, "qA"), piece(101, 200, false, "qB")}, in, 32,
                                               0, 200);
    check(table.valid, "two-piece table builds");
    auto q_at = [&](int prompt) {
      plan::PickQuery q;
      q.request_work = in.request_work;
      q.request_work.prompt_rows = prompt;
      q.speed_limits = in.speed_limits;
      q.cpu_threads = 8;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 7;
      return q;
    };
    {
      const plan::PickResult r50 = plan::pick_candidate(table, q_at(50));
      const auto* e50 = plan::picked_candidate(table, r50);
      check(r50.valid && e50 && e50->authorized_for_execution && r50.quote_id == "qA",
            "the measured piece stays authorized under its own quote");
      const plan::PickResult r150 = plan::pick_candidate(table, q_at(150));
      const auto* e150 = plan::picked_candidate(table, r150);
      check(r150.valid && e150 && !e150->authorized_for_execution && r150.quote_id == "qB",
            "authorization stays scoped to its own piece (no bleed)");
    }
  }

  {  // B6: exact bounds, epochs, pools, and no authorization bleed.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 100;
    in.request_work.remaining_decode_tokens = 64;
    in.speed_limits.min_tokens_per_second = 50;
    in.cpu_threads = 8;
    auto scored = [&](const std::string& id, double sw, double dec, double pre, bool auth, int prompt_rows = 100) {
      plan::OffloadCandidate c;
      c.candidate_id = id;
      c.quote_epoch = 7;
      c.quote_id = id;
      c.switch_ms = sw;
      c.decode_ms = dec;
      c.prefill_ms = pre;
      c.whole_ms = sw + dec + pre;
      c.authorized_for_execution = auth;
      c.cpu_threads = in.cpu_threads;
      c.speed_table_version = in.speed.version;
      c.speed_limits = in.speed_limits;
      c.request_work = in.request_work;
      c.request_work.prompt_rows = prompt_rows;
      c.current_placement = in.current_placement;
      c.has_current_placement = in.has_current_placement;
      return c;
    };
    // Two offline runs: at 100 rows the candidate is measured (authorized,
    // quote q100), at 200 rows the same candidate is estimated (not
    // authorized, quote q200). Nothing interpolates between runs.
    std::vector<plan::RankedRun> runs;
    {
      auto k100 = scored("K", 10.0, 20.0, 5.0, true, 100);
      k100.quote_id = "q100";
      plan::RankedRun r;
      r.prompt_rows = 100;
      r.ranked = {k100};
      r.cpu_threads = in.cpu_threads;
      r.speed_table_version = in.speed.version;
      r.speed_limits = in.speed_limits;
      r.request_work = in.request_work;
      r.request_work.prompt_rows = 100;
      r.current_placement = in.current_placement;
      r.has_current_placement = in.has_current_placement;
      runs.push_back(r);
    }
    {
      auto k200 = scored("K", 10.0, 20.0, 10.0, false, 200);
      k200.quote_id = "q200";
      plan::RankedRun r;
      r.prompt_rows = 200;
      r.ranked = {k200};
      r.cpu_threads = in.cpu_threads;
      r.speed_table_version = in.speed.version;
      r.speed_limits = in.speed_limits;
      r.request_work = in.request_work;
      r.request_work.prompt_rows = 200;
      r.current_placement = in.current_placement;
      r.has_current_placement = in.has_current_placement;
      runs.push_back(r);
    }
    plan::BestCandidateTable table = plan::build_best_candidate_table_runs(runs, in, 32);
    check(table.valid, "two-run table builds");
    check(table.min_prompt_rows == 100 && table.max_prompt_rows == 200, "the range comes from the runs");
    auto q_at = [&](int prompt, int threads = 8, uint64_t epoch = 7) {
      plan::PickQuery q;
      q.request_work = in.request_work;
      q.request_work.prompt_rows = prompt;
      q.speed_limits = in.speed_limits;
      q.cpu_threads = threads;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = epoch;
      return q;
    };
    {
      const auto r100 = plan::pick_candidate(table, q_at(100));
      const auto* e100 = plan::picked_candidate(table, r100);
      check(r100.valid && e100 && e100->authorized_for_execution && r100.quote_id == "q100",
            "the measured run stays authorized under its own quote_id");
      check(!plan::pick_candidate(table, q_at(150)).valid,
            "an unevaluated length between runs refuses (no interpolation)");
      const auto r200 = plan::pick_candidate(table, q_at(200));
      const auto* e200 = plan::picked_candidate(table, r200);
      check(r200.valid && e200 && !e200->authorized_for_execution && r200.quote_id == "q200",
            "the estimated run is not authorized under its own quote_id");
    }
    {
      check(!plan::pick_candidate(table, q_at(99)).valid, "prompt_rows 99 below a 100-row table invalidates");
      check(!plan::pick_candidate(table, q_at(201)).valid, "prompt_rows 201 above a 200-row table invalidates");
    }
    {
      plan::PickQuery q = q_at(100);
      q.cpu_threads = 4;
      check(!plan::pick_candidate(table, q).valid, "a changed cpu_threads invalidates the lookup");
      q = q_at(100, 8, 8);
      check(!plan::pick_candidate(table, q).valid, "a changed quote_epoch invalidates the lookup");
    }
    {  // Mixed epochs (or epoch 0) never build a valid table.
      std::vector<plan::OffloadCandidate> mixed{scored("K", 10.0, 20.0, 5.0, true)};
      mixed[0].quote_epoch = 8;
      mixed.push_back(scored("J", 1.0, 2.0, 3.0, true));
      check(!plan::build_best_candidate_table(mixed, in, 32).valid,
            "mixed quote_epoch across entries refuses to build a valid table");
      std::vector<plan::OffloadCandidate> zero{scored("K", 10.0, 20.0, 5.0, true)};
      zero[0].quote_epoch = 0;
      check(!plan::build_best_candidate_table(zero, in, 32).valid,
            "quote_epoch 0 refuses to build a valid table");
    }
    {  // Bounded steps and zero heap allocations.
      plan::PickQuery qq = q_at(100);
      g_count_allocs = true;
      g_alloc_count = 0;
      const plan::PickResult r = plan::pick_candidate(table, qq);
      const int allocs = g_alloc_count;
      g_alloc_count = false;
      check(r.valid && allocs == 0, "pick_candidate performs zero heap allocations");
      check(r.steps_taken <= plan::kPickMaxSteps, "no full scan: bounded steps");
    }
  }

  {  // 101-row proven pieces refuse 102 and 199.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 101;
    in.request_work.remaining_decode_tokens = 64;
    in.speed_limits.min_tokens_per_second = 100;
    in.cpu_threads = 8;
    plan::CandidateCostPiece piece;
    piece.candidate_id = "g";
    piece.quote_epoch = 9;
    piece.quote_id = "g";
    piece.rows_per_pass = 1;
    piece.prompt_lo = 0;
    piece.prompt_hi = 101;
    piece.base_ms = 4.0;  // switch + decode
    piece.per_row_ms = 8.0 / 101.0;
    piece.cpu_threads = in.cpu_threads;
    piece.speed_table_version = in.speed.version;
    piece.speed_limits = in.speed_limits;
    piece.request_work = in.request_work;
    piece.current_placement = in.current_placement;
    piece.has_current_placement = in.has_current_placement;
    plan::BestCandidateTable table = plan::build_best_candidate_table_pieces({piece}, in, 32, 0, 101);
    check(table.valid, "101-row piece table builds");
    auto q_with = [&](int prompt) {
      plan::PickQuery q;
      q.request_work = in.request_work;
      q.request_work.prompt_rows = prompt;
      q.speed_limits = in.speed_limits;
      q.cpu_threads = 8;
      q.speed_table_version = test_speed().version;
      q.quote_epoch = 9;
      return q;
    };
    check(plan::pick_candidate(table, q_with(101)).valid, "prompt_rows 101 hits");
    check(!plan::pick_candidate(table, q_with(102)).valid, "prompt_rows 102 never reuses the 101-row table");
    check(!plan::pick_candidate(table, q_with(199)).valid, "prompt_rows 199 never reuses the 101-row table");
  }

  {  // 12. Changed source/resources after prefill issue a NEW (epoch,
    // quote_id): remaining decode, switch peak, and return re-priced, gates
    // re-checked, while the OLD quote stays completely unchanged. Invalid
    // reissues return nullopt.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 1024;
    in.request_work.remaining_decode_tokens = 256;
    in.request_work.decode_rows = 1;
    in.request_work.tokens_per_round = 1;
    in.cpu_threads = 8;
    in.speed_limits.min_tokens_per_second = 10;  // both old decodes pass; the requote below fails it
    const plan::Placement pre = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const plan::Placement fast = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
    const plan::Placement slow = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::cpu);
    plan::CandidateQuote old =
        make_quote("c", pre, fast, llama_passes(2, 1024, 1024, 0, false), single_interval(2, 1024, 256, 1, 1.0));
    add_fake_samples_for_quote(in.speed, old);
    in.candidates.push_back(old);
    const auto old_ranked = plan::rank_candidates(in);
    check(old_ranked.size() == 1, "old quote ranks under the floor");
    // Post-prefill: CPU-heavy decode under a new epoch. The remaining decode
    // starts right after the prompt: [reused_prefix + prompt_rows, ...).
    plan::PhaseQuote new_decode;
    new_decode.placement = slow;
    new_decode.capacity_known = true;
    new_decode.fits = true;
    new_decode.buffer_count = 1;
    {
      interfaces::ExpertRowCounts routing;
      routing.rows_per_expert = {std::vector<double>(8, 0.25), std::vector<double>(8, 0.25)};
      routing.counted_by = interfaces::BytesCountedBy::measurement;
      for (int l = 0; l < 2; ++l) {
        auto li = layer_input(l, 1, 1024, 1, true, &routing);
        li.placement.cold_path = interfaces::ColdExpertPath::cpu;
        li.placement.gpu_experts = {0, 1, 2, 3};
        li.placement.cold_expert_indices = {4, 5, 6, 7};
        li.placement.weight_upload_bytes = moe_upload_bytes();
        auto w = models::build_layer_work(li, moe_dims());
        w.context_pos = 1024;
        new_decode.decode_intervals.push_back({1024, 1280, 1, 1.0, {std::move(w), std::move(w)}});
        break;  // one interval built below instead; keep the loop shape simple
      }
      new_decode.decode_intervals.clear();
      for (int l = 0; l < 2; ++l) {
        auto li = layer_input(l, 1, 1024, 1, true, &routing);
        li.placement.cold_path = interfaces::ColdExpertPath::cpu;
        li.placement.gpu_experts = {0, 1, 2, 3};
        li.placement.cold_expert_indices = {4, 5, 6, 7};
        li.placement.weight_upload_bytes = moe_upload_bytes();
        auto w = models::build_layer_work(li, moe_dims());
        w.context_pos = 1024;
        if (l == 0) {
          plan::DecodeIntervalQuote iv;
          iv.context_begin = 1024;
          iv.context_end = 1280;
          iv.decode_rows = 1;
          iv.tokens_per_round = 1.0;
          iv.layers.push_back(std::move(w));
          new_decode.decode_intervals.push_back(std::move(iv));
        } else {
          new_decode.decode_intervals[0].layers.push_back(std::move(w));
        }
      }
    }
    plan::PlacementChangeQuote edge = zero_edge(pre, slow);
    edge.download_bytes = 1ULL << 30;
    edge.upload_bytes = 1ULL << 30;
    edge.return_bytes = 1ULL << 30;
    const auto q_ok = FakeQuoteIssuer::mint_replacement(2, "q5", pre, new_decode, edge, 256);
    const auto q_stale = FakeQuoteIssuer::mint_replacement(1, "q6", pre, old.decode, old.prefill_to_decode, 256);
    const auto q_reused = FakeQuoteIssuer::mint_replacement(2, "q1", pre, old.decode, old.prefill_to_decode, 256);
    const auto fresh_opt = plan::quote_decode_again_after_prefill(old, std::move(new_decode), edge, 256, q_ok);
    check(fresh_opt.has_value(), "a valid reissue returns the new quote");
    check(!plan::quote_decode_again_after_prefill(old, old.decode, old.prefill_to_decode, 256, q_stale).has_value(),
          "a stale epoch refuses the reissue");
    check(!plan::quote_decode_again_after_prefill(old, old.decode, old.prefill_to_decode, 256, plan::IssuedQuote{}).has_value(),
          "an empty/unissued IssuedQuote refuses the reissue");
    check(!plan::quote_decode_again_after_prefill(old, old.decode, old.prefill_to_decode, 256, q_reused).has_value(),
          "a reused quote_id refuses the reissue");
    if (fresh_opt) {
      const plan::CandidateQuote fresh = *fresh_opt;
      check(old.epoch == 1 && old.quote_id == "q1", "the OLD (epoch, quote_id) is never mutated in place");
      check(fresh.epoch == 2 && fresh.quote_id == "q5", "the requote carries a NEW (epoch, quote_id)");
      check(fresh.decode.decode_intervals.size() == 1 && old.decode.decode_intervals.size() == 1,
            "decode re-priced under the new quote");
      check(fresh.prefill_to_decode && fresh.prefill_to_decode->return_bytes &&
                *fresh.prefill_to_decode->return_bytes == (1ULL << 30),
            "switch peak and return re-quoted on the new quote");
      {
        plan::RankInputs in2 = in;
        add_fake_samples_for_quote(in2.speed, const_cast<plan::CandidateQuote&>(fresh));
        in2.candidates = {fresh};
        in2.speed_limits.min_tokens_per_second = 1e9;  // nothing this slow passes
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(in2, &refused);
        check(ranked.empty() && refused_with(refused, "decode floor"), "gates are re-checked on the new quote");
      }
    }
  }

  {  // Unmeasured compute stage refuses (never falls back to peak-rate estimates).
    plan::RankInputs in;
    in.speed = test_speed();
    in.diagnostic_peaks = nominal_peaks();
    in.request_work.prompt_rows = 256;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    in.candidates.push_back(make_quote("e", p, p, llama_passes(1, 256, 256, 0, false), {}));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "unmeasured scope"),
          "unmeasured compute stage refuses with scope named even with diagnostic_peaks set");
  }

  {  // Physical bus limit: 100 MB of CPU reads + 10 MB of PCIe on a
    // 10 MB/ms shared bus finishes at >= 11 ms, never beating
    // total_ram_bytes / shared_ram_bytes_per_ms.
    auto bus_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      auto add = [&](const char* id, interfaces::WorkStage::Device dev, double bytes) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = dev;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        w.stages.push_back(s);
        return int(w.stages.size()) - 1;
      };
      const int front = add("front", interfaces::WorkStage::Device::gpu, 1e3);
      const int a = add("x_cpu", interfaces::WorkStage::Device::cpu, 1e8);
      const int b = add("x_d2h", interfaces::WorkStage::Device::pcie_d2h, 1e7);
      const int m = add("x_merge", interfaces::WorkStage::Device::gpu, 1e3);
      w.stages[size_t(a)].depends_on.push_back(front);
      w.stages[size_t(b)].depends_on.push_back(front);
      w.stages[size_t(m)].depends_on.push_back(a);
      w.stages[size_t(m)].depends_on.push_back(b);
      return w;
    };
    plan::RankInputs in;
    in.speed = test_speed();
    in.speed.shared_ram_bytes_per_ms = {1e7, plan::TimeCountedBy::measurement, 4, "ram", false};
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                       interfaces::ColdExpertPath::gpu_reads_ram);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {bus_layers()};
    plan::CandidateQuote q = make_quote("bus", p, p, {std::move(pass)}, {}, 1, "qbw", std::nullopt);
    add_fake_samples_for_quote(in.speed, q);
    for (auto& ms : in.speed.measurement_series) {
      if (ms.timing_boundary == "x_cpu") {
        for (auto& pt : ms.points) pt.min_ms = pt.max_ms = 14.0;  // matches 100 MB / 10 MB/ms shared bus floor
      }
    }
    in.candidates.push_back(std::move(q));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "bus-limit fixture ranks");
    if (ranked.size() == 1)
      check(*ranked[0].prefill_ms >= 11.0,
            "concurrent RAM stages never beat total_ram_bytes / shared_ram_bytes_per_ms");
  }

  {  // HC layers emit unique stage ids (dense and MoE) and rank.
    auto hc_work = [&](bool moe) {
      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = 64;
      in.shape.context_pos = 0;
      in.shape.rows_per_pass = 64;
      in.shape.cpu_threads = 8;
      interfaces::LayerDims d;
      d.hidden = 32;
      d.n_heads = 4;
      d.n_kv = 2;
      d.head_dim = 8;
      d.attn_gate = FLYX_GATE_PER_HEAD;
      d.hc = true;
      d.hc_streams = 2;
      d.hc_rank = 2;
      d.hc_wide = 64;
      interfaces::ExpertRowCounts routing;
      if (moe) {
        d.n_experts = 2;
        d.top_k = 1;
        d.expert_inter = 16;
        routing.rows_per_expert = {{64.0, 0.0}};  // one layer, two experts
        routing.counted_by = interfaces::BytesCountedBy::measurement;
        in.expert_rows = &routing;
        in.placement.gpu_experts = {0};
        in.placement.cold_expert_indices = {1};
        in.placement.cold_path = interfaces::ColdExpertPath::cpu;
      } else {
        d.inter = 64;
      }
      interfaces::LayerWork w = models::build_layer_work(in, d);
      // Unique stage ids: the mixer and FFN mixes/scatters never collide.
      std::vector<std::string> ids;
      for (const auto& s : w.stages) ids.push_back(s.stage_id);
      std::sort(ids.begin(), ids.end());
      return std::pair(w, ids == std::vector<std::string>(ids.begin(), std::unique(ids.begin(), ids.end())));
    };
    for (bool moe : {false, true}) {
      const auto [w, unique] = hc_work(moe);
      check(w.valid && unique, moe ? "HC+MoE layer emits unique stage ids" : "dense HC layer emits unique stage ids");
      if (w.valid) {
        check(stage_index(w, "hc_attn_mix") >= 0 && stage_index(w, "hc_attn_scatter") >= 0 &&
                  stage_index(w, "hc_ffn_mix") >= 0 && stage_index(w, "hc_ffn_scatter") >= 0,
              "HC mix/scatter stages surround the mixer and the FFN");
        if (moe) {
          const int router = stage_index(w, "moe_router");
          const int ffm = stage_index(w, "hc_ffn_mix");
          bool after = false;
          if (router >= 0) {
            for (int dep : w.stages[size_t(router)].depends_on) {
              if (w.stages[size_t(dep)].stage_id == "hc_ffn_mix") after = true;
            }
          }
          check(router >= 0 && ffm >= 0 && ffm < router && after,
                "moe_router runs after hc_ffn_mix on HC+MoE layers");
        }
      }
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                         interfaces::ColdExpertPath::gpu_reads_ram);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {w};
      plan::CandidateQuote q = make_quote(moe ? "hc-moe" : "hc-dense", p, p, {std::move(pass)}, {});
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, moe ? "HC+MoE layer ranks" : "dense HC layer ranks");
    }
  }

  {  // Weight-streaming buffer pool, vertical hold, and vertical skip of
    // tail-pass uploads: each layer uploads ONCE for all chunks.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 512;
    in.cpu_threads = 8;
    const plan::Placement p = make_placement(256, interfaces::PrefillOrder::layer_by_layer,
                                            interfaces::ColdExpertPath::gpu_reads_ram);
    auto passes = llama_passes(1, 512, 256, 0, true);
    plan::CandidateQuote qv = make_quote("v", p, p, std::move(passes), {});
    add_fake_samples_for_quote(in.speed, qv);
    in.candidates.push_back(std::move(qv));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "two-chunk vertical ranks");
    if (ranked.size() == 1) {
      auto layers = llama_layers(1, 256, 0, 256, true);
      const double up = find_stage(layers[0], "weight_upload")->bytes / 1.6e7 + 0.005;
      // Two chunks of compute plus ONE upload: strictly less than two full
      // uploaded passes (pass_by_pass uploads twice).
      plan::RankInputs in2;
      in2.speed = test_speed();
      in2.request_work.prompt_rows = 512;
      in2.cpu_threads = 8;
      const plan::Placement pbp = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      plan::CandidateQuote qh = make_quote("h", pbp, pbp, llama_passes(1, 512, 256, 0, true), {});
      add_fake_samples_for_quote(in2.speed, qh);
      in2.candidates.push_back(std::move(qh));
      const auto ranked2 = plan::rank_candidates(in2);
      check(ranked2.size() == 1, "two-pass horizontal ranks");
      if (ranked2.size() == 1)
        check(*ranked[0].prefill_ms < *ranked2[0].prefill_ms - up / 2,
              "vertical uploads once for all chunks, never per pass");
    }
  }

  {  // Switch edge quotes: nullopt move/return bytes refuse; KV moves price.
    auto edge_quote = [&](bool kv_stays, std::optional<uint64_t> kv_expected, bool null_download) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 256;
      in.request_work.remaining_decode_tokens = 64;
      in.request_work.decode_rows = 1;
      in.request_work.tokens_per_round = 1;
      in.cpu_threads = 8;
      const plan::Placement pre = make_placement(256, interfaces::PrefillOrder::pass_by_pass,
                                                 interfaces::ColdExpertPath::gpu_reads_ram);
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::CandidateQuote q = make_quote("sw", pre, dec, llama_passes(1, 256, 256, 0, false),
                                          single_interval(1, 256, 64, 1, 1.0), 1, "qsw");
      auto& e = *q.prefill_to_decode;
      e.kv_stays_in_place = kv_stays;
      if (!kv_stays) {
        e.kv_download_bytes = kv_expected;
        e.kv_upload_bytes = 0ULL;
        e.kv_staging_bytes = 0ULL;
      }
      if (null_download) e.download_bytes.reset();  // unknown move: never silently 0
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      const auto [ranked, refused] = edge_quote(false, std::nullopt, false);
      check(ranked.empty() && refused_with(refused, "kv_download_bytes"),
            "unknown KV quotes refuse instead of reading as 0");
    }
    {
      const auto [ranked, refused] = edge_quote(false, 0ULL, true);
      check(ranked.empty() && refused_with(refused, "was never quoted"),
            "nullopt move/return bytes refuse instead of reading as 0");
    }
    {
      const auto [ranked, refused] = edge_quote(false, 100ULL << 20, false);
      check(ranked.size() == 1, "explicit zero-move KV bytes with moves quoted rank");
      if (ranked.size() == 1)
        check(ranked[0].switch_ms >= 100.0 * (1 << 20) / 1.6e7 - 1e-9,
              "the KV download is priced as a transfer");
    }
  }

  {  // attn_cpu binds cpu_threads in measured samples: 8 threads beat 1 thread.
    auto cpu_only_price = [&](int threads) {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      interfaces::WorkStage s;
      s.stage_id = "attn_cpu";
      s.kernel = "attn_cpu";
      s.device = interfaces::WorkStage::Device::cpu;
      s.precision = FLYX_DT_BF16;
      s.bytes = 0;
      s.flops = 4e9;
      s.needs_sync = false;
      w.stages.push_back(s);
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = threads;
      const plan::Placement p = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::cpu);
      const std::string pkey = plan::make_placement_id(p);
      add_exact_stage_sample(in.speed, w.stages[0], 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 80.0, 1);
      add_exact_stage_sample(in.speed, w.stages[0], 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 10.0, 8);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {w};
      in.candidates.push_back(make_quote("cpu", p, p, {std::move(pass)}, {}, 1, "qc", std::nullopt));
      return plan::rank_candidates(in);
    };
    const auto one = cpu_only_price(1);
    const auto eight = cpu_only_price(8);
    check(one.size() == 1 && eight.size() == 1, "cpu-only layer ranks under both pools");
    if (one.size() == 1 && eight.size() == 1)
      check(near(*one[0].prefill_ms / *eight[0].prefill_ms, 8.0, 1e-9),
            "attn_cpu scales with cpu_threads (8 threads run 8x faster than 1)");
  }

  {  // Finding 1a: empty work refuses, never ranks at 0 ms.
    interfaces::LayerWork w;
    w.layer_index = 0;
    w.rows = 1;
    w.context_pos = 0;
    w.valid = true;
    // No stages: missing work.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 1;
    in.cpu_threads = 8;
    const plan::Placement pp = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 1;
    pass.layers = {w};
    in.candidates.push_back(make_quote("empty", pp, pp, {std::move(pass)}, {}, 1, "qe"));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "has no stages"),
          "1-row pass whose only layer has empty stages is refused, never ranked at 0 ms");
    if (!ranked.empty()) check(!ranked[0].authorized_for_execution, "empty work never authorizes");
  }

  {  // Finding 1b (cached): fully cached reply with unchanged placement runs
    // replay_head or tail recomputation before token 1 is delivered (non-zero
    // TTFT, never 0 ms, never an invented transition, and never waits for
    // decode). Missing replay/tail work on a cached reply refuses.
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    // (1) Unchanged placement + replay_head 1-row pass ending at reused_prefix.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.reused_prefix = 1024;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      in.has_current_placement = true;
      in.current_placement = pp;
      interfaces::LayerWork replay_lw;
      replay_lw.layer_index = 0;
      replay_lw.rows = 1;
      replay_lw.context_pos = 1023;
      interfaces::WorkStage st;
      st.stage_id = "replay_head";
      st.kernel = "replay_head_bf16";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.bytes = 4e8 * 2.5;
      replay_lw.stages.push_back(st);
      plan::PassWorkQuote replay_pass;
      replay_pass.context_pos = 1023;
      replay_pass.rows = 1;
      replay_pass.layers = {replay_lw};
      plan::CandidateQuote q =
          make_quote("cached-replay", pp, pp, {std::move(replay_pass)}, single_interval(1, 1024, 8, 1, 1.0), 1, "qcr");
      // Unchanged placement: zero invented transitions.
      check(!q.current_to_prefill.has_value() && !q.prefill_to_decode.has_value(),
            "cached test has unchanged placement with no invented transitions");
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1, "cached prompt with unchanged placement ranks");
      if (ranked.size() == 1) {
        check(near(ranked[0].ttft_ms, 2.5, 1e-9) && ranked[0].ttft_ms > 0.0,
              "cached TTFT prices replay_head work (> 0) with unchanged placement, excluding decode");
        check(near(ranked[0].switch_ms, 0.0, 1e-9), "unchanged placement has zero switch_ms");
      }
    }
    // (2) Cached reply with tail recomputation (replay_head miss -> recomputes
    // tail [960, 1024) per generation.cpp:286-287).
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.reused_prefix = 1024;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      in.has_current_placement = true;
      in.current_placement = pp;
      plan::CandidateQuote q = make_quote("cached-tail", pp, pp, llama_passes(1, 64, 64, 960, false),
                                          single_interval(1, 1024, 8, 1, 1.0), 1, "qct");
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && ranked[0].ttft_ms > 0.0 && near(ranked[0].ttft_ms, *ranked[0].prefill_ms, 1e-9),
            "cached tail recomputation prices real tail work into TTFT");
    }
    // (3) Cached reply with empty prefill passes refuses rather than 0 ms.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 0;
      in.request_work.reused_prefix = 1024;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      in.has_current_placement = true;
      in.current_placement = pp;
      plan::CandidateQuote q = make_quote("cached-empty", pp, pp, {}, single_interval(1, 1024, 8, 1, 1.0), 1, "qce");
      add_fake_samples_for_quote(in.speed, q);
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.empty() && refused_with(refused, "cached prompt"),
            "cached reply with no replay or tail recomputation refuses instead of ranking at 0 ms");
    }
    // (4) Pre-delivery prefill loan return (generation.cpp:648-663) IS priced
    // into TTFT, while post-delivery prefill_to_decode transitions stay excluded.
    {
      auto run_loan_return = [&](bool before_first_token) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = 64;
        in.request_work.remaining_decode_tokens = 8;
        in.request_work.decode_rows = 1;
        in.cpu_threads = 8;
        const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                  interfaces::ColdExpertPath::gpu_reads_ram);
        plan::Placement dec = pre;
        dec.gpu_layers = 1;
        plan::CandidateQuote q =
            make_quote("loan", pre, dec, llama_passes(1, 64, 64, 0, false), single_interval(1, 64, 8, 1, 1.0), 1, "ql");
        plan::PlacementChangeQuote e = zero_edge(pre, dec);
        e.return_bytes = 64ULL << 20;
        e.measured_elapsed_ms = 7.0;
        e.runs_before_first_token = before_first_token;
        q.prefill_to_decode = e;
        add_fake_samples_for_quote(in.speed, q);
        in.candidates.push_back(std::move(q));
        return plan::rank_candidates(in);
      };
      const auto pre_del = run_loan_return(true);
      const auto post_del = run_loan_return(false);
      check(pre_del.size() == 1 && post_del.size() == 1, "both pre-delivery and post-delivery loan transitions rank");
      if (pre_del.size() == 1 && post_del.size() == 1) {
        check(near(pre_del[0].ttft_ms, *pre_del[0].prefill_ms + 7.0, 1e-9),
              "pre-delivery prefill loan return (generation.cpp:648-663) is priced into TTFT");
        check(near(post_del[0].ttft_ms, *post_del[0].prefill_ms, 1e-9),
              "post-delivery prefill_to_decode transition stays excluded from TTFT");
        check(near(pre_del[0].whole_ms.value_or(0), post_del[0].whole_ms.value_or(-1), 1e-9),
              "whole_ms includes switch_ms in both cases");
      }
    }
  }

  {  // Finding 2a: bus contradiction on the measured-block path refuses.
    auto ram_block_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      auto add = [&](const char* id, double bytes) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = interfaces::WorkStage::Device::cpu;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        w.stages.push_back(s);
      };
      add("b0", 5e7);
      add("b1", 5e7);
      return w;
    };
    plan::RankInputs in;
    in.speed = test_speed();
    in.speed.shared_ram_bytes_per_ms = {1e7, plan::TimeCountedBy::measurement, 4, "ram", false};
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    plan::MeasuredStageSample blk = whole_layer_sample("blk", 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64,
                                                       1.0, {"b0", "b1"});
    blk.device = interfaces::WorkStage::Device::cpu;
    blk.covered_devices = {interfaces::WorkStage::Device::cpu, interfaces::WorkStage::Device::cpu};
    blk.covered_kernels = {"b0", "b1"};
    blk.cpu_threads = 8;
    blk.sample_count = 4;
    blk.min_ms = 1.0;
    blk.max_ms = 1.0;
    in.speed.measured_block_ms.push_back(blk);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {ram_block_layers()};
    // Measured quote to isolate the physics refusal (old code would authorize).
    plan::CandidateQuote qq = make_quote("bus-contra", pp, pp, {std::move(pass)}, {}, 1, "qbus");
    qq.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    in.candidates.push_back(std::move(qq));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "physics contradiction"),
          "100 MB RAM block on a 10 MB/ms bus at 1 ms contradicts physics and refuses");
    if (!ranked.empty()) check(!ranked[0].authorized_for_execution, "contradiction never authorizes");
  }

  {  // Finding 2b: valid measured block honors the reservation finish.
    auto ram_block_layers = [] {
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      auto add = [&](const char* id, double bytes) {
        interfaces::WorkStage s;
        s.stage_id = id;
        s.kernel = id;
        s.device = interfaces::WorkStage::Device::cpu;
        s.precision = FLYX_DT_BF16;
        s.bytes = bytes;
        w.stages.push_back(s);
      };
      add("c0", 5e7);
      add("c1", 5e7);
      return w;
    };
    plan::RankInputs in;
    in.speed = test_speed();
    in.speed.shared_ram_bytes_per_ms = {1e7, plan::TimeCountedBy::measurement, 4, "ram", false};
    in.request_work.prompt_rows = 128;
    in.cpu_threads = 8;
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    // Two passes contending on the RAM bus: each 100 MB at 15 ms (>= 10 ms floor).
    for (int k = 0; k < 2; ++k) {
      plan::MeasuredStageSample blk = whole_layer_sample("blk", 0, pkey, plan::WorkPhase::prefill, k * 64,
                                                         k * 64 + 64, 64, 64, 15.0, {"c0", "c1"});
      blk.device = interfaces::WorkStage::Device::cpu;
      blk.covered_devices = {interfaces::WorkStage::Device::cpu, interfaces::WorkStage::Device::cpu};
      blk.covered_kernels = {"c0", "c1"};
      blk.cpu_threads = 8;
      blk.sample_count = 4;
      in.speed.measured_block_ms.push_back(blk);
    }
    std::vector<plan::PassWorkQuote> passes;
    for (int k = 0; k < 2; ++k) {
      plan::PassWorkQuote pass;
      pass.context_pos = k * 64;
      pass.rows = 64;
      auto lw = ram_block_layers();
      lw.context_pos = k * 64;
      pass.layers = {std::move(lw)};
      passes.push_back(std::move(pass));
    }
    in.candidates.push_back(make_quote("bus-honor", pp, pp, std::move(passes), {}, 1, "qhonor"));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1, "valid contended block ranks");
    if (ranked.size() == 1) check(*ranked[0].prefill_ms > 15.0 + 1e-9, "reservation finish is honored under contention");
  }

  {  // Finding 3: QSA has host-PCIe and CPU KV-read partitions, each with its own
    // count and BytesCountedBy tag. Exact 81,920-byte repro: CPU observation
    // only -> GPU-read host traffic is 81,920 bytes estimated (NOT measurement)
    // and blocks authorization.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.qsa_sink = 64;
    d.qsa_keep = 4;
    d.qsa_group = 16;
    interfaces::LayerWorkInput li;
    li.layer_index = 0;
    li.shape.rows = 64;
    li.shape.context_pos = 128;
    li.shape.rows_per_pass = 64;
    li.shape.attention_q_tile_rows = 64;
    li.shape.cpu_threads = 8;
    li.shape.weight_dtype = FLYX_DT_BF16;
    li.shape.compute_dtype = FLYX_DT_BF16;
    li.shape.kv_dtype = FLYX_DT_BF16;
    li.placement.gpu_kv_positions = 0;
    li.placement.cpu_kv_begin = 0;
    li.placement.cpu_kv_end = 32;
    li.placement.measured_cpu_positions = 32.0;
    // No measured_gpu_pcie_kv_positions: GPU-read host-RAM PCIe stays estimated.
    interfaces::LayerWork w = models::build_layer_work(li, d);
    check(w.valid, "QSA 81,920-byte repro work builds");
    if (w.valid) {
      check(near(w.gpu_pcie_kv_bytes, 81920.0, 1e-6),
            "GPU-read host-RAM PCIe partition has 81,920 bytes");
      check(w.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::measurement,
            "CPU partition tags measurement");
      check(w.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::estimate,
            "GPU-read host-RAM PCIe partition stays estimate, not measurement");
      check(w.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
            "whole-pattern summary stays estimate when GPU-read host-RAM is estimated");
      const auto* host_stage = find_stage(w, "kv_host_h2d");
      check(host_stage != nullptr && near(host_stage->bytes, 81920.0, 1e-6),
            "kv_host_h2d carries the 81,920 estimated bytes");
      // Even with measured stage times and measured byte quote, the estimated
      // GPU-read host partition blocks execution authorization.
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.request_work.reused_prefix = 128;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(pp);
      for (auto& st : w.stages) st.kernel = st.stage_id;
      for (const auto& st : w.stages) {
        add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 128, 192, 64, 20.0);
      }
      plan::PassWorkQuote pass;
      pass.context_pos = 128;
      pass.rows = 64;
      pass.layers = {w};
      plan::CandidateQuote q = make_quote("qsa-repro", pp, pp, {std::move(pass)}, {}, 1, "qqsa");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && ranked[0].has_estimates && !ranked[0].authorized_for_execution,
            "estimated 81,920-byte GPU-read host partition blocks authorization in rank_candidates");
    }
  }

  {  // Finding 4a: 8-thread sample never matches a 1-thread pass (refuses unmeasured scope).
    interfaces::LayerWork w;
    w.layer_index = 0;
    w.rows = 64;
    w.context_pos = 0;
    interfaces::WorkStage s;
    s.stage_id = "cpu_stage";
    s.kernel = "cpu_stage";
    s.device = interfaces::WorkStage::Device::cpu;
    s.precision = FLYX_DT_BF16;
    s.bytes = 3e7;
    s.flops = 0;
    w.stages.push_back(s);
    plan::RankInputs in;
    in.speed = test_speed();
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::cpu);
    const std::string pkey = plan::make_placement_id(pp);
    add_exact_stage_sample(in.speed, w.stages[0], 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 10.0, 8, 4);
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 1;
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {w};
    plan::CandidateQuote q = make_quote("thr", pp, pp, {std::move(pass)}, {}, 1, "qthr");
    q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    in.candidates.push_back(std::move(q));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "unmeasured scope") && refused_with(refused, "cpu_threads=1"),
          "8-thread sample does not match 1-thread pass and refuses unmeasured scope");
  }

  {  // Finding 4b: empty kernel matches NOTHING (refuses unmeasured scope).
    interfaces::LayerWork w;
    w.layer_index = 0;
    w.rows = 64;
    w.context_pos = 0;
    interfaces::WorkStage s;
    s.stage_id = "x";
    s.kernel = "";
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.bytes = 4e8;
    w.stages.push_back(s);
    plan::RankInputs in;
    in.speed = test_speed();
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    // No single-stage sample: an empty kernel never matches anything,
    // and single-stage points live only in series (Fix 5). The query
    // refuses as unmeasured.
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {w};
    in.candidates.push_back(make_quote("empty-k", pp, pp, {std::move(pass)}, {}, 1, "qek"));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "unmeasured scope"),
          "empty kernel matches NOTHING and refuses (single-stage)");
    // Whole-layer empty kernel.
    {
      interfaces::LayerWork ww;
      ww.layer_index = 0;
      ww.rows = 64;
      ww.context_pos = 0;
      auto add = [&](const char* id) {
        interfaces::WorkStage ss;
        ss.stage_id = id;
        ss.kernel = "";
        ss.device = interfaces::WorkStage::Device::gpu;
        ss.precision = FLYX_DT_BF16;
        ss.bytes = 4e8;
        ww.stages.push_back(ss);
      };
      add("a");
      add("b");
      plan::RankInputs in2;
      in2.speed = test_speed();
      const std::string pkey2 = plan::make_placement_id(pp);
      plan::MeasuredStageSample wsamp = whole_layer_sample("blk", 0, pkey2, plan::WorkPhase::prefill, 0, 64, 64,
                                                           64, 10.0, {"a", "b"});
      wsamp.kernel = "";
      wsamp.covered_kernels = {"", ""};
      wsamp.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
      wsamp.cpu_threads = 8;
      in2.speed.measured_block_ms.push_back(wsamp);
      in2.request_work.prompt_rows = 64;
      in2.cpu_threads = 8;
      plan::PassWorkQuote p2;
      p2.context_pos = 0;
      p2.rows = 64;
      p2.layers = {ww};
      in2.candidates.push_back(make_quote("empty-w", pp, pp, {std::move(p2)}, {}, 1, "qew"));
      std::vector<plan::RejectedCandidate> ref2;
      const auto r2 = plan::rank_candidates(in2, &ref2);
      check(r2.empty() && refused_with(ref2, "unmeasured scope"),
            "empty kernel matches NOTHING and refuses (whole-layer)");
    }
    // Finding 4a: 1-row sample declared over [1, 2] does NOT authorize 2 rows
    // (legacy range proof deleted); beyond exact observed points, ONLY a typed
    // StageTimeBound from a MeasurementSeries authorizes.
    {
      auto run_rows = [&](int rows, bool with_series, int s_lo, int s_hi) {
        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = rows;
        lw.context_pos = 0;
        interfaces::WorkStage st;
        st.stage_id = "attn_gpu";
        st.kernel = "attn_flash_v2";
        st.device = interfaces::WorkStage::Device::gpu;
        st.precision = FLYX_DT_BF16;
        st.bytes = 4e8 * double(rows);
        lw.stages.push_back(st);
        plan::RankInputs in2;
        in2.speed = test_speed();
        in2.request_work.prompt_rows = rows;
        in2.cpu_threads = 8;
        const plan::Placement pp2 = make_placement(rows, interfaces::PrefillOrder::pass_by_pass,
                                                   interfaces::ColdExpertPath::gpu_reads_ram);
        const std::string pkey2 = plan::make_placement_id(pp2);
        if (with_series) {
          plan::MeasurementSeries ms;
          ms.varies = plan::MeasurementSeries::Varies::rows;
          ms.phase = plan::WorkPhase::prefill;
          ms.precision = FLYX_DT_BF16;
          ms.placement_id = pkey2;
          ms.device = interfaces::WorkStage::Device::gpu;
          ms.kernel = "attn_flash_v2";
          ms.timing_boundary = "attn_gpu";
          ms.layer_index = 0;
          ms.cpu_threads = 8;
          ms.fixed_context_pos = 0;
          ms.points = {{1, 0, 0, 4e8, 3.0, 3.0, 4}, {4, 0, 0, 1.6e9, 5.0, 5.0, 4}};
          std::string with_series_diag;
          check(plan::insert_measurement_series(in2.speed, ms, &with_series_diag), "bound series inserts");
        } else {
          // Fix 5: no flat span exists anymore. With no series point at all,
          // 2 rows refuse as unmeasured (the work-axis bound needs a point).
        }
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = rows;
        pass.layers = {lw};
        plan::CandidateQuote q = make_quote("rng", pp2, pp2, {std::move(pass)}, {}, 1, "qrng");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in2.candidates.push_back(std::move(q));
        std::vector<plan::RejectedCandidate> ref2;
        const auto r2 = plan::rank_candidates(in2, &ref2);
        return std::pair(r2, ref2);
      };
      const auto [unbacked, unbacked_ref] = run_rows(2, false, 1, 2);
      check(unbacked.empty() && refused_with(unbacked_ref, "unmeasured scope"),
            "2 rows with no series point refuse (a work-axis bound needs a point)");
      const auto [with_series, with_series_ref] = run_rows(2, true, 1, 2);
      check(with_series.size() == 1 && with_series[0].authorized_for_execution &&
                !with_series[0].stage_time_bounds.empty() && near(*with_series[0].prefill_ms, 5.0, 1e-9),
            "typed StageTimeBound from MeasurementSeries authorizes 2 rows");
    }
    // Finding 4b (model/backend kernel variant): build_layer_work without
    // stage_kernels leaves kernel empty and refuses as unmeasured; two distinct
    // actual kernel variants for the same stage_id never cross-match.
    {
      auto li_unknown = layer_input(0, 64, 0, 64, false);
      auto lw_unknown = models::build_layer_work(li_unknown, llama_dims());
      bool all_empty = true;
      for (const auto& st : lw_unknown.stages) {
        if (!st.kernel.empty()) all_empty = false;
      }
      check(all_empty, "build_layer_work leaves stage kernel empty when unknown (never copies stage_id)");
      auto run_variant = [&](const std::string& stage_k, const std::string& sample_k) {
        auto li = layer_input(0, 64, 0, 64, false);
        for (const auto& st : lw_unknown.stages) {
          if (st.stage_id != "ffn") {
            li.stage_kernels.push_back({st.stage_id, st.stage_id});
          } else if (!stage_k.empty()) {
            li.stage_kernels.push_back({"ffn", stage_k});
          }
        }
        auto lw = models::build_layer_work(li, llama_dims());
        plan::RankInputs in2;
        in2.speed = test_speed();
        in2.request_work.prompt_rows = 64;
        in2.cpu_threads = 8;
        const std::string pkey2 = plan::make_placement_id(pp);
        for (const auto& st : lw.stages) {
          if (st.stage_id == "ffn") continue;
          if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu) {
            add_exact_stage_sample(in2.speed, st, 0, pkey2, plan::WorkPhase::prefill, 0, 64, 64, 1.0);
          }
        }
        const interfaces::WorkStage* ffn_stage = find_stage(lw, "ffn");
        check(ffn_stage != nullptr, "variant test has an ffn stage");
        if (ffn_stage) {
          add_exact_stage_sample(in2.speed, *ffn_stage, 0, pkey2, plan::WorkPhase::prefill, 0, 64, 64, 20.0, 8, 4,
                                 sample_k);
        }
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = 64;
        pass.layers = {lw};
        in2.candidates.push_back(make_quote("kvar", pp, pp, {std::move(pass)}, {}, 1, "qkv"));
        std::vector<plan::RejectedCandidate> ref2;
        const auto r2 = plan::rank_candidates(in2, &ref2);
        return std::pair(r2, ref2);
      };
      const auto [unk, unk_ref] = run_variant("", "ffn");
      const auto [cross, cross_ref] = run_variant("ffn_cutlass_v2", "ffn_cublas_v1");
      const auto [same, same_ref] = run_variant("ffn_cutlass_v2", "ffn_cutlass_v2");
      check(unk.empty() && refused_with(unk_ref, "unmeasured scope") && refused_with(unk_ref, "stage=ffn"),
            "unknown kernel from build_layer_work refuses measurement with stage=ffn");
      check(cross.empty() && refused_with(cross_ref, "unmeasured scope") && refused_with(cross_ref, "stage=ffn"),
            "two different kernel variants for the same stage do NOT cross-match");
      check(same.size() == 1 && *same[0].prefill_ms >= 20.0 - 1e-9, "matching kernel variant matches measurement");
    }
  }

  {  // Finding 4c: whole-layer device/kernel mismatch never matches (refuses unmeasured scope).
    interfaces::LayerWork w;
    w.layer_index = 0;
    w.rows = 64;
    w.context_pos = 0;
    auto add = [&](const char* id, interfaces::WorkStage::Device dev) {
      interfaces::WorkStage s;
      s.stage_id = id;
      s.kernel = id;
      s.device = dev;
      s.precision = FLYX_DT_BF16;
      s.bytes = 4e8;
      w.stages.push_back(s);
    };
    add("a", interfaces::WorkStage::Device::gpu);
    add("b", interfaces::WorkStage::Device::cpu);
    plan::RankInputs in;
    in.speed = test_speed();
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    plan::MeasuredStageSample wsamp = whole_layer_sample("blk", 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64,
                                                         10.0, {"a", "b"});
    wsamp.device = interfaces::WorkStage::Device::gpu;
    wsamp.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
    wsamp.covered_kernels = {"a", "b"};
    wsamp.cpu_threads = 8;
    in.speed.measured_block_ms.push_back(wsamp);
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {w};
    plan::CandidateQuote q = make_quote("mismatch", pp, pp, {std::move(pass)}, {}, 1, "qmm");
    q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    in.candidates.push_back(std::move(q));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "unmeasured scope"),
          "whole-layer device mismatch refuses unmeasured scope, never authorizes");
  }

  {  // Finding 5a: 1 GiB download at 0 ms contradicts physics.
    auto run_edge = [&](double measured) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.cpu_threads = 8;
      const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::CandidateQuote q =
          make_quote("swz", pre, dec, llama_passes(1, 64, 64, 0, false), single_interval(1, 64, 8, 1, 1.0), 1, "qz");
      supply_stage_kernels(q.prefill.passes[0].layers);
      supply_stage_kernels(q.decode.decode_intervals[0].layers);
      auto& e = *q.prefill_to_decode;
      e.download_bytes = 1ULL << 30;
      e.upload_bytes = 0ULL;
      e.return_bytes = 0ULL;
      e.measured_elapsed_ms = measured;
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      // Cover all compute stages with valid samples so only the edge triggers refusal.
      const std::string pkey = plan::make_placement_id(pre);
      for (const auto& st : q.prefill.passes[0].layers[0].stages) {
        if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu)
          add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 10.0);
      }
      const std::string dkey = plan::make_placement_id(dec);
      for (const auto& st : q.decode.decode_intervals[0].layers[0].stages) {
        if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu)
          add_exact_stage_sample(in.speed, st, 0, dkey, plan::WorkPhase::decode, 64, 72, 1, 10.0);
      }
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      return std::pair(ranked, refused);
    };
    {
      const auto [ranked, refused] = run_edge(0.0);
      check(ranked.empty() && refused_with(refused, "physics contradiction"),
            "1 GiB download at 0 ms refuses, never authorizes");
    }
    {
      const auto [ranked, refused] = run_edge(1.0);
      check(ranked.empty() && refused_with(refused, "physics contradiction"),
            "1 GiB download at 1 ms (below 64 ms floor) refuses");
    }
  }

  {  // Finding 5b: post-prefill requote requires an L2-issued IssuedQuote bound
    // to the new edge and remaining decode work (compile-time construction guard
    // + runtime refusal on unissued/forged/mismatched quotes).
    static_assert(!std::is_constructible_v<plan::IssuedQuote, uint64_t, std::string>,
                  "IssuedQuote cannot be constructed by arbitrary callers");
    plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                        interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement dec = pre;
    dec.gpu_layers = 1;
    plan::CandidateQuote old = make_quote("rq", pre, dec, llama_passes(1, 64, 64, 0, false),
                                          single_interval(1, 64, 8, 1, 1.0), 1, "qold");
    plan::PhaseQuote nd;
    nd.placement = dec;
    nd.capacity_known = true;
    nd.fits = true;
    nd.buffer_count = 2;
    nd.decode_intervals = single_interval(1, 64, 8, 1, 1.0);
    // Missing edge where placements differ.
    const auto q_missing_edge = FakeQuoteIssuer::mint_replacement(2, "qn1", pre, nd, std::nullopt, 8);
    check(!q_missing_edge.valid() &&
              !plan::quote_decode_again_after_prefill(old, nd, std::nullopt, 8, q_missing_edge).has_value(),
          "post-prefill without the new edge refuses");
    // Unissued / default-constructed reference refuses.
    {
      plan::PlacementChangeQuote good_edge = zero_edge(pre, dec);
      check(!plan::quote_decode_again_after_prefill(old, nd, good_edge, 8, plan::IssuedQuote{}).has_value(),
            "post-prefill with an unissued/empty IssuedQuote refuses");
    }
    // Mismatched edge.
    {
      plan::Placement other = pre;
      other.gpu_layers = 0;
      plan::PlacementChangeQuote bad = zero_edge(other, dec);
      plan::PlacementChangeQuote good_edge = zero_edge(pre, dec);
      const auto issued_good = FakeQuoteIssuer::mint_replacement(2, "qn2", pre, nd, good_edge, 8);
      check(!plan::quote_decode_again_after_prefill(old, nd, bad, 8, issued_good).has_value(),
            "post-prefill with a mismatched edge refuses");
      // Mismatched remaining decode work refuses.
      check(!plan::quote_decode_again_after_prefill(old, nd, good_edge, 16, issued_good).has_value(),
            "post-prefill with mismatched remaining_decode_tokens refuses");
      // Cannot reuse quote issued for edge A on edge B (different return_bytes).
      plan::PlacementChangeQuote edge_b = good_edge;
      edge_b.return_bytes = 4096ULL;
      check(!plan::quote_decode_again_after_prefill(old, nd, edge_b, 8, issued_good).has_value(),
            "cannot reuse replacement quote issued for another edge");
    }
    // Forged raw epoch/quote_id on CandidateQuote without IssuedQuote cannot authorize.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      auto layers = llama_layers(1, 64, 0, 64, false);
      supply_stage_kernels(layers);
      const std::string pkey = plan::make_placement_id(pre);
      for (const auto& st : layers[0].stages) {
        add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 10.0);
      }
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = std::move(layers);
      plan::CandidateQuote forged = make_quote("forged", pre, pre, {std::move(pass)}, {}, 1, "qforged");
      forged.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      forged.issued_quote = plan::IssuedQuote{};  // strip L2 authority while keeping raw epoch/quote_id
      in.candidates.push_back(std::move(forged));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && !ranked[0].authorized_for_execution,
            "forged raw epoch/quote_id without L2 IssuedQuote never authorizes");
    }
    // Valid bound quote succeeds.
    {
      plan::PlacementChangeQuote good = zero_edge(pre, dec);
      const auto issued = FakeQuoteIssuer::mint_replacement(2, "qn3", pre, nd, good, 8);
      const auto ok = plan::quote_decode_again_after_prefill(old, nd, good, 8, issued);
      check(ok.has_value() && ok->epoch == 2 && ok->quote_id == "qn3" && ok->issued_quote.valid(),
            "post-prefill with a bound L2 quote succeeds");
    }
  }

  {  // Finding 6: proof relabeling never authorizes via ANY builder/wrapper.
    plan::RankInputs in8;
    in8.speed = test_speed();
    in8.request_work.prompt_rows = 64;
    in8.cpu_threads = 8;
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    auto layers = llama_layers(1, 64, 0, 64, false);
    supply_stage_kernels(layers);
    for (auto& st : layers[0].stages) {
      if (st.device == interfaces::WorkStage::Device::gpu || st.device == interfaces::WorkStage::Device::cpu)
        add_exact_stage_sample(in8.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 10.0);
    }
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = std::move(layers);
    plan::CandidateQuote q = make_quote("rel", pp, pp, {std::move(pass)}, {}, 1, "qrel");
    q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    in8.candidates.push_back(std::move(q));
    const auto ranked8 = plan::rank_candidates(in8);
    check(ranked8.size() == 1 && ranked8[0].authorized_for_execution && ranked8[0].cpu_threads == 8,
          "8-thread run authorizes and stamps cpu_threads=8 on ranked result");
    // Build with 1-thread inputs from the 8-thread run via BOTH builders.
    plan::RankInputs in1 = in8;
    in1.cpu_threads = 1;
    // (a) Single-run wrapper CANNOT relabel an 8-thread ranking as 1-thread.
    plan::BestCandidateTable single_tbl = plan::build_best_candidate_table(ranked8, in1, 32);
    check(!single_tbl.valid, "single-run wrapper refuses 8-thread ranked results under 1-thread inputs");
    // (b) Multi-run builder refuses even if RankedRun header lies about threads.
    std::vector<plan::RankedRun> forged_runs;
    {
      plan::RankedRun r;
      r.prompt_rows = 64;
      r.ranked = ranked8;
      r.cpu_threads = 1;  // attempt to relabel 8-thread ranked8 as 1-thread
      r.speed_table_version = in8.speed.version;
      r.speed_limits = in8.speed_limits;
      r.request_work = in8.request_work;
      r.current_placement = in8.current_placement;
      r.has_current_placement = in8.has_current_placement;
      forged_runs.push_back(r);
    }
    plan::BestCandidateTable forged_tbl = plan::build_best_candidate_table_runs(forged_runs, in1, 32);
    check(!forged_tbl.valid, "build_best_candidate_table_runs refuses relabeled RankedRun");
    // (c) Multi-run builder also refuses mismatched RankedRun key.
    std::vector<plan::RankedRun> runs;
    {
      plan::RankedRun r;
      r.prompt_rows = 64;
      r.ranked = ranked8;
      r.cpu_threads = 8;
      r.speed_table_version = in8.speed.version;
      r.speed_limits = in8.speed_limits;
      r.request_work = in8.request_work;
      r.current_placement = in8.current_placement;
      r.has_current_placement = in8.has_current_placement;
      runs.push_back(r);
    }
    plan::BestCandidateTable table = plan::build_best_candidate_table_runs(runs, in1, 32);
    check(!table.valid, "mismatched threads invalidate the table (no relabeling)");
  }

  {  // Finding 9 + MeasuredTimeDiff producer: spread-based diagnostic (no 25%, no retreat).
    auto run_gap = [&](int count, double min_ms, double max_ms) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.diagnostic_peaks = nominal_peaks();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(pp);
      // One GPU stage with known formula (~1 ms for 400 MB at 400 GB/s).
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      interfaces::WorkStage s;
      s.stage_id = "g";
      s.kernel = "g";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.bytes = 4e8;
      w.stages.push_back(s);
      plan::MeasurementSeries gap_series;
      gap_series.varies = plan::MeasurementSeries::Varies::rows;
      gap_series.phase = plan::WorkPhase::prefill;
      gap_series.precision = FLYX_DT_BF16;
      gap_series.placement_id = pkey;
      gap_series.device = interfaces::WorkStage::Device::gpu;
      gap_series.kernel = "g";
      gap_series.timing_boundary = "g";
      gap_series.layer_index = 0;
      gap_series.cpu_threads = 8;
      gap_series.dims = w.stages[0].dims;
      gap_series.fixed_context_pos = 0;
      gap_series.points.push_back({64, 0, 0, 4e8, min_ms, max_ms, count});
      std::string gap_diag;
      check(plan::insert_measurement_series(in.speed, gap_series, &gap_diag), "gap series inserts");
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {w};
      in.candidates.push_back(make_quote("gap", pp, pp, {std::move(pass)}, {}, 1, "qgap"));
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, nullptr, &diffs);
      return std::pair(ranked, diffs);
    };
    {
      const auto [ranked, diffs] = run_gap(4, 10.0, 10.0);
      check(ranked.size() == 1 && !diffs.empty() && diffs[0].has_enough_samples && ranked[0].timing_looks_wrong,
            ">=2 samples with formula outside [min, max] emits a verdict and sets timing_looks_wrong");
      if (ranked.size() == 1) check(near(*ranked[0].prefill_ms, 10.0, 1e-9), "rank order unchanged (uses measurement)");
    }
    {
      const auto [ranked, diffs] = run_gap(4, 0.9, 1.05);
      check(ranked.size() == 1 && diffs.empty() && !ranked[0].timing_looks_wrong,
            ">=2 samples with formula inside [min, max] emits no verdict");
    }
    {
      const auto [ranked, diffs] = run_gap(1, 2.0, 2.0);
      check(ranked.size() == 1 && diffs.size() == 1 && !diffs[0].has_enough_samples && !ranked[0].timing_looks_wrong,
            "<2 samples reports the ratio with no verdict");
      if (!diffs.empty()) check(near(diffs[0].ratio, 2.0, 1e-9), "ratio is measured/formula");
    }
    // MeasuredTimeDiff(compared_with=narrower_pass) real producer: same stage & layer at 32 rows vs 64 rows.
    // Fix 5: single-stage points live on the work axis in the ONE series store, so a per-unit-time rise is a
    // series rule (b) contradiction: the logical series yields no inferred bounds (the breaking query refuses)
    // while MeasuredTimeDiff stays emitted and other candidates are untouched.
    auto run_wider_pair = [&](double narrow_ms, int narrow_cnt, double narrow_spread, double wide_ms, int wide_cnt,
                              double wide_spread) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(pp);
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 64;
      w.context_pos = 0;
      interfaces::WorkStage s;
      s.stage_id = "attn_gpu";
      s.kernel = "attn_flash_v2";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.flops = 1e9;
      s.bytes = 1e6;
      w.stages.push_back(s);
      plan::MeasurementSeries pair_series;
      pair_series.varies = plan::MeasurementSeries::Varies::rows;
      pair_series.phase = plan::WorkPhase::prefill;
      pair_series.precision = FLYX_DT_BF16;
      pair_series.placement_id = pkey;
      pair_series.device = interfaces::WorkStage::Device::gpu;
      pair_series.kernel = "attn_flash_v2";
      pair_series.timing_boundary = "attn_gpu";
      pair_series.layer_index = 0;
      pair_series.cpu_threads = 8;
      pair_series.fixed_context_pos = 0;
      pair_series.points.push_back({32, 0, 0, 0.5e9, narrow_ms, narrow_ms, narrow_cnt});
      pair_series.points.push_back({64, 0, 0, 1e9, wide_ms, wide_ms, wide_cnt});
      std::string pair_diag;
      check(plan::insert_measurement_series(in.speed, pair_series, &pair_diag), "wider-pair series inserts");
      plan::MeasurementSeries other_series = pair_series;
      other_series.kernel = "attn_other";
      other_series.timing_boundary = "attn_gpu";
      other_series.points.clear();
      other_series.points.push_back({64, 0, 0, 8e9, 20.0, 20.0, 4});
      check(plan::insert_measurement_series(in.speed, other_series, &pair_diag), "other-kernel series inserts");
      // Add a slower second candidate so we verify unaffected candidates still rank.
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {w};
      in.candidates.push_back(make_quote("w-fast", pp, pp, {pass}, {}, 1, "qwf"));
      interfaces::LayerWork w2 = w;
      w2.stages[0].kernel = "attn_other";
      w2.stages[0].flops = 0;
      w2.stages[0].bytes = 8e9;
      plan::PassWorkQuote pass2;
      pass2.context_pos = 0;
      pass2.rows = 64;
      pass2.layers = {w2};
      in.candidates.push_back(make_quote("w-slow", pp, pp, {pass2}, {}, 1, "qws"));
      std::vector<plan::MeasuredTimeDiff> wider;
      const auto ranked = plan::rank_candidates(in, nullptr, &wider);
      wider.erase(std::remove_if(wider.begin(), wider.end(), [](const plan::MeasuredTimeDiff& d) {
                    return d.compared_with != plan::MeasuredTimeDiff::ComparedWith::narrower_pass;
                  }),
                  wider.end());
      return std::pair(ranked, wider);
    };
    {
      // 32 rows @ 3.2 ms over work 0.5e9 vs 64 rows @ 12.8 ms over work 1e9: per-unit time rises, so rule (b)
      // breaks and MeasuredTimeDiff stays emitted; exact observed points stay usable, so both candidates still
      // rank in order with the breaking one flagged.
      const auto [ranked, wider] = run_wider_pair(3.2, 4, 0.32, 12.8, 4, 0.64);
      check(ranked.size() == 2 && ranked[0].candidate_id == "w-fast" && ranked[0].rows_per_pass == 64 &&
                !wider.empty() && ranked[0].timing_looks_wrong,
            "wider-slower rule (b) break emits MeasuredTimeDiff(narrower_pass) and sets timing_looks_wrong without "
            "altering order/width");
      if (!wider.empty()) {
        check(wider[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass &&
                  wider[0].has_enough_samples && wider[0].narrower_rows == 32 && wider[0].wider_rows == 64 &&
                  near(wider[0].narrower_work, 0.5e9, 1e-9) && near(wider[0].wider_work, 1e9, 1e-9),
              "MeasuredTimeDiff(narrower_pass) records narrower/wider rows and work");
      }
    }
    {
      // Equal per-unit time (64 rows @ 6.4 ms over 1e9 matches 32 rows @ 3.2 ms over 0.5e9): no break, both rank.
      const auto [ranked, wider] = run_wider_pair(3.2, 4, 0.32, 6.4, 4, 0.64);
      check(ranked.size() == 2 && wider.empty(), "equal per-unit time does not emit narrower_pass diff");
    }
    {
      // Normal faster-or-equal wider pass (64 rows @ 5.12 ms over 1e9 <= 0.1 ms per 0.5e9): no break, both rank.
      const auto [ranked, wider] = run_wider_pair(3.2, 4, 0.1, 5.12, 4, 0.1);
      check(ranked.size() == 2 && wider.empty(), "normal faster-or-equal wider pass does not emit narrower_pass diff");
    }
  }

  {  // Commit 3 + Round 4: typed MeasurementSeries two-rule physics bound,
     // whole-series invalidation on contradiction, whole-pass wall replacement,
     // and lookup step bound.
    const plan::Placement pp = make_placement(4096, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    auto make_row_series = [&](std::vector<plan::MeasurementSeries::Point> points, const char* kern = "gemm_k1",
                               const char* stage = "st", int fixed_pos = 0) {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.phase = plan::WorkPhase::prefill;
      ms.precision = FLYX_DT_BF16;
      ms.placement_id = pkey;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = kern;
      ms.timing_boundary = stage;
      ms.layer_index = 0;
      ms.cpu_threads = 8;
      ms.fixed_context_pos = fixed_pos;
      ms.points = std::move(points);
      return ms;
    };
    auto make_pt = [&](int rows, int pos, double work_w, double ms, int cnt = 4) {
      plan::MeasurementSeries::Point pt;
      pt.rows = rows;
      pt.context_pos = pos;
      pt.context_length = pos;
      pt.work = work_w;
      pt.min_ms = ms;
      pt.max_ms = ms;
      pt.sample_count = cnt;
      return pt;
    };
    auto run_work_query = [&](double query_work, const std::vector<plan::MeasurementSeries>& series_list,
                              const char* kern = "gemm_k1", int query_rows = 64, int query_pos = 0,
                              double bytes_override = -1.0) {
      plan::RankInputs in;
      in.speed = test_speed();
      set_series_store(in.speed, series_list);
      in.request_work.prompt_rows = query_rows;
      in.request_work.reused_prefix = query_pos;
      in.cpu_threads = 8;
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = query_rows;
      w.context_pos = query_pos;
      interfaces::WorkStage s;
      s.stage_id = "st";
      s.kernel = kern;
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.flops = query_work;
      s.bytes = bytes_override >= 0 ? bytes_override : 1e6;
      w.stages.push_back(s);
      plan::PassWorkQuote pass;
      pass.context_pos = query_pos;
      pass.rows = query_rows;
      pass.layers = {w};
      in.candidates.push_back(make_quote("wk", pp, pp, {std::move(pass)}, {}, 1, "qwk"));
      std::vector<plan::MeasuredTimeDiff> diffs;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, diffs, refused, in);
    };

    // 1. Points at work 256 (rows=256) and 1024 (rows=1024) in one rows series:
    // Case A: t(256)=2.0, t(1024)=4.0 -> both rules hold (2<=4, 4/1024<=2/256).
    // At w=600 (rows=600): rule(a) <= 4.0, rule(b) <= 2.0 * 600 / 256 = 4.6875 -> bound is 4.0.
    {
      const std::vector<plan::MeasurementSeries> pts{make_row_series({make_pt(256, 0, 256.0, 2.0),
                                                                      make_pt(1024, 0, 1024.0, 4.0)})};
      {
        const auto [ranked, diffs, refused, in] = run_work_query(600.0, pts, "gemm_k1", 600);
        check(ranked.size() == 1 && ranked[0].authorized_for_execution && ranked[0].all_stage_times_measured &&
                  !ranked[0].has_estimates && near(*ranked[0].prefill_ms, 4.0, 1e-9),
              "w=600 between 256 and 1024 gets min(t(1024), t(256)*600/256)=4.0 and authorizes");
        const double expected_interp = 2.0 + (4.0 - 2.0) * ((600.0 - 256.0) / (1024.0 - 256.0));
        check(!ranked[0].stage_time_bounds.empty() && !ranked[0].stage_time_bounds[0].bound_from_samples.empty() &&
                  near(ranked[0].stage_time_bounds[0].bound_ms, 4.0, 1e-9) &&
                  near(ranked[0].stage_time_bounds[0].linear_interp_ms, expected_interp, 1e-9) &&
                  *ranked[0].prefill_ms > ranked[0].stage_time_bounds[0].linear_interp_ms,
              "stage_time_bounds records basis and info-only linear interpolation never overriding bound");
      }
      // Where rule(b) is tighter than rule(a): t(256)=2.0, t(1024)=6.0 -> min(6.0, 2.0*600/256=4.6875) = 4.6875.
      {
        const std::vector<plan::MeasurementSeries> pts_b{make_row_series({make_pt(256, 0, 256.0, 2.0),
                                                                          make_pt(1024, 0, 1024.0, 6.0)})};
        const auto [ranked, diffs, refused, in] = run_work_query(600.0, pts_b, "gemm_k1", 600);
        check(ranked.size() == 1 && ranked[0].authorized_for_execution &&
                  near(*ranked[0].prefill_ms, 2.0 * 600.0 / 256.0, 1e-9),
              "w=600 between 256 and 1024 gets rule(b) bound t(256)*600/256 where tighter");
      }
      // At w=2048 (> max measured 1024): t(1024) * 2048 / 1024 = 8.0 via rule(b), authorized.
      {
        const auto [ranked, diffs, refused, in] = run_work_query(2048.0, pts, "gemm_k1", 2048);
        check(ranked.size() == 1 && ranked[0].authorized_for_execution && ranked[0].all_stage_times_measured &&
                  !ranked[0].stage_time_bounds.empty() && !ranked[0].stage_time_bounds[0].bound_from_samples.empty() &&
                  near(*ranked[0].prefill_ms, 8.0, 1e-9),
              "w=2048 > 1024 gets t(1024)*2=8.0 via rule(b) and authorizes with basis");
      }
      // At w=128 (< min measured 256): t(256) = 2.0 via rule(a), authorized.
      {
        const auto [ranked, diffs, refused, in] = run_work_query(128.0, pts, "gemm_k1", 128);
        check(ranked.size() == 1 && ranked[0].authorized_for_execution && ranked[0].all_stage_times_measured &&
                  !ranked[0].stage_time_bounds.empty() && !ranked[0].stage_time_bounds[0].bound_from_samples.empty() &&
                  near(*ranked[0].prefill_ms, 2.0, 1e-9),
              "w=128 < 256 gets t(256)=2.0 via rule(a) and authorizes with basis");
      }
      // Fixed-step lookup remains <= kPickMaxSteps when table is built from bound-authorized results.
      {
        const auto [ranked, diffs, refused, in] = run_work_query(600.0, pts, "gemm_k1", 600);
        const plan::BestCandidateTable tbl = plan::build_best_candidate_table(ranked, in);
        plan::PickQuery pq;
        pq.request_work = in.request_work;
        pq.speed_limits = in.speed_limits;
        pq.cpu_threads = in.cpu_threads;
        pq.speed_table_version = in.speed.version;
        pq.quote_epoch = 1;
        const plan::PickResult pr = plan::pick_candidate(tbl, pq);
        check(pr.valid && pr.steps_taken <= plan::kPickMaxSteps && pr.quote_id == "qwk",
              "lookup after work-axis bound stays within fixed kPickMaxSteps");
      }
    }

    // 2. Attention step uses a context_length series with fixed_rows=32 across p_lo=100, p_mid=500, p_hi=1000.
    {
      const interfaces::LayerDims ld = llama_dims();
      auto attn_work_at = [&](int p) {
        interfaces::LayerWorkInput wi;
        wi.layer_index = 0;
        wi.shape.rows = 32;
        wi.shape.context_pos = p;
        wi.placement.gpu_kv_positions = 1 << 20;
        wi.stage_kernels = {{"attn_gpu", "flash_v1"}};
        const auto lw = models::build_layer_work(wi, ld);
        for (const auto& st : lw.stages) {
          if (st.stage_id == "attn_gpu") return st;
        }
        return interfaces::WorkStage{};
      };
      const auto st_lo = attn_work_at(100);
      const auto st_mid = attn_work_at(500);
      const auto st_hi = attn_work_at(1000);
      check(st_lo.flops > 0 && st_lo.flops < st_mid.flops && st_mid.flops < st_hi.flops,
            "attention FLOP work grows strictly with history position p at identical rows=32");
      plan::RankInputs in;
      in.speed = test_speed();
      const double t_lo = 2.0;
      const double t_hi = 10.0;
      plan::MeasurementSeries attn_series;
      attn_series.varies = plan::MeasurementSeries::Varies::context_length;
      attn_series.phase = plan::WorkPhase::prefill;
      attn_series.precision = FLYX_DT_BF16;
      attn_series.placement_id = pkey;
      attn_series.device = interfaces::WorkStage::Device::gpu;
      attn_series.kernel = "flash_v1";
      attn_series.timing_boundary = "attn_gpu";
      attn_series.layer_index = 0;
      attn_series.cpu_threads = 8;
      attn_series.dims = st_mid.dims;
      attn_series.fixed_rows = 32;
      attn_series.points = {make_pt(32, 100, st_lo.flops, t_lo), make_pt(32, 1000, st_hi.flops, t_hi)};
      std::string attn_diag;
      check(plan::insert_measurement_series(in.speed, attn_series, &attn_diag), "attn series inserts");
      in.request_work.prompt_rows = 32;
      in.request_work.reused_prefix = 500;
      in.cpu_threads = 8;
      interfaces::LayerWork w;
      w.layer_index = 0;
      w.rows = 32;
      w.context_pos = 500;
      w.stages.push_back(st_mid);
      w.stages[0].depends_on.clear();
      plan::PassWorkQuote pass;
      pass.context_pos = 500;
      pass.rows = 32;
      pass.layers = {w};
      in.candidates.push_back(make_quote("attn_w", pp, pp, {std::move(pass)}, {}, 1, "qaw"));
      const auto ranked = plan::rank_candidates(in);
      const double expect = std::min(t_hi, t_lo * (st_mid.flops / st_lo.flops));
      check(ranked.size() == 1 && ranked[0].authorized_for_execution &&
                !ranked[0].stage_time_bounds.empty() && near(*ranked[0].prefill_ms, expect, 1e-9) &&
                *ranked[0].prefill_ms > t_lo + 0.5,
            "attention step binds within Varies::context_length series (fixed_rows=32) on p-dependent work w");
    }

    // 3. Different kernel variant (and empty/unknown kernel) gets no bound and refuses.
    {
      const std::vector<plan::MeasurementSeries> pts{make_row_series({make_pt(256, 0, 256.0, 2.0),
                                                                      make_pt(1024, 0, 1024.0, 4.0)})};
      {
        const auto [ranked, diffs, refused, in] = run_work_query(600.0, pts, "gemm_k2", 600);
        check(ranked.empty() && refused_with(refused, "unmeasured scope"),
              "different kernel variant gets no work-axis bound and refuses");
      }
      {
        const auto [ranked, diffs, refused, in] = run_work_query(600.0, pts, "", 600);
        check(ranked.empty() && refused_with(refused, "unmeasured scope"),
              "empty/unknown kernel gets no work-axis bound and refuses");
      }
    }

    // 4a. Violating rule (a): t(1024) < t(256) records MeasuredTimeDiff, disables bound, and refuses.
    {
      const std::vector<plan::MeasurementSeries> bad_a{make_row_series({make_pt(256, 0, 256.0, 10.0),
                                                                        make_pt(1024, 0, 1024.0, 6.0)})};
      const auto [ranked, diffs, refused, in] = run_work_query(600.0, bad_a, "gemm_k1", 600);
      check(ranked.empty() && refused_with(refused, "unmeasured scope") && !diffs.empty() && diffs[0].stage_id == "st",
            "rule (a) violation records MeasuredTimeDiff, disables bound, and refuses");
    }

    // 4b. Violating rule (b): t(1024)/1024 > t(256)/256 records MeasuredTimeDiff(narrower_pass), disables bound, and refuses.
    {
      const std::vector<plan::MeasurementSeries> bad_b{make_row_series({make_pt(256, 0, 256.0, 4.0),
                                                                        make_pt(1024, 0, 1024.0, 20.0)})};
      const auto [ranked, diffs, refused, in] = run_work_query(600.0, bad_b, "gemm_k1", 600);
      bool has_narrower = false;
      for (const auto& d : diffs) {
        if (d.compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass && d.stage_id == "st") {
          has_narrower = true;
        }
      }
      check(ranked.size() == 1 && ranked[0].authorized_for_execution && has_narrower &&
                  !ranked[0].stage_time_bounds.empty() && near(*ranked[0].prefill_ms, 20.0, 1e-9),
              "rule (b) violation records MeasuredTimeDiff(narrower_pass), drops only the rule (b) ray, and the "
              "rule (a) cap still bounds (20.0)");
    }

    // 5. Whole-pass wall measurement replaces the pass's steps once (measured truth wins),
    // and combined_steps diff is recorded only beyond the measured spread with >= 2 samples.
    {
      auto run_whole_pass = [&](double pass_ms, int sample_cnt, double spread_ms) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = 64;
        in.cpu_threads = 8;
        interfaces::LayerWork w;
        w.layer_index = 0;
        w.rows = 64;
        w.context_pos = 0;
        for (const char* sid : {"s1", "s2"}) {
          interfaces::WorkStage st;
          st.stage_id = sid;
          st.kernel = sid;
          st.device = interfaces::WorkStage::Device::gpu;
          st.precision = FLYX_DT_BF16;
          st.bytes = 4e8 * 5.0;  // 5 ms each -> 10 ms scheduled sum
          w.stages.push_back(st);
          add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 5.0);
        }
        w.stages[1].depends_on = {0};
        plan::MeasuredStageSample wp = whole_layer_sample("", -1, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64,
                                                          pass_ms, {"s1", "s2"});
        wp.kernel = "pass_k";
        wp.sample_count = sample_cnt;
        wp.min_ms = pass_ms - spread_ms;
        wp.max_ms = pass_ms + spread_ms;
        in.speed.measured_block_ms.push_back(wp);
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = 64;
        pass.layers = {w};
        in.candidates.push_back(make_quote("wp", pp, pp, {std::move(pass)}, {}, 1, "qwp"));
        std::vector<plan::MeasuredTimeDiff> diffs;
        const auto ranked = plan::rank_candidates(in, nullptr, &diffs);
        return std::pair(ranked, diffs);
      };
      {
        const auto [ranked, diffs] = run_whole_pass(14.0, 4, 0.5);
        check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 14.5, 1e-9) && diffs.size() == 1 &&
                  diffs[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::combined_steps &&
                  diffs[0].stage_id == "pass" && diffs[0].has_enough_samples && ranked[0].timing_looks_wrong,
              "matching whole-pass wall replaces steps (14.5 > 10.0) and emits combined_steps beyond the interval");
      }
      {
        const auto [ranked, diffs] = run_whole_pass(11.0, 4, 1.5);
        check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 12.5, 1e-9) && diffs.empty() &&
                  !ranked[0].timing_looks_wrong,
              "combined_steps diff with sched inside [min, max] emits nothing while still using wall measurement");
      }
      {
        const auto [ranked, diffs] = run_whole_pass(14.0, 1, 0.0);
        check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 14.0, 1e-9) && diffs.empty() &&
                  !ranked[0].timing_looks_wrong,
              "combined_steps diff with <2 samples emits nothing while still using wall measurement");
      }
    }
  }

  {  // PR3 Fix 2: sample_count >= 2 gates authorization and contradiction checks; per-rule invalidation.
    auto run_q2 = [&](std::vector<plan::MeasurementSeries::Point> points, double query_work, int query_rows) {
      plan::RankInputs in;
      in.speed = test_speed();
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.phase = plan::WorkPhase::prefill;
      ms.precision = FLYX_DT_BF16;
      ms.placement_id = plan::make_placement_id(make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                             interfaces::ColdExpertPath::gpu_reads_ram));
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = "gemm_q2";
      ms.timing_boundary = "st";
      ms.layer_index = 0;
      ms.cpu_threads = 8;
      ms.fixed_context_pos = 0;
      ms.points = std::move(points);
      std::string q2_diag;
      check(plan::insert_measurement_series(in.speed, ms, &q2_diag), "q2 series inserts");
      in.request_work.prompt_rows = query_rows;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      plan::Placement qp_wide = pp;
      qp_wide.rows_per_pass = std::max(64, query_rows);
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = query_rows;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "st";
      st.kernel = "gemm_q2";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.flops = query_work;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = query_rows;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("q2", qp_wide, qp_wide, {std::move(pass)}, {}, 1, "qq2");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, refused, diffs);
    };
    auto mkpt = [&](int rows, double work, double min_ms, double max_ms, int cnt) {
      plan::MeasurementSeries::Point pt;
      pt.rows = rows;
      pt.context_pos = 0;
      pt.work = work;
      pt.min_ms = min_ms;
      pt.max_ms = max_ms;
      pt.sample_count = cnt;
      return pt;
    };
    {
      // sample_count == 1: exact point prices for ranking but never authorizes.
      const auto [ranked, refused, diffs] = run_q2({mkpt(64, 1e9, 5.0, 5.0, 1)}, 1e9, 64);
      check(ranked.size() == 1 && !ranked[0].authorized_for_execution && ranked[0].has_estimates,
            "Fix 2: sample_count == 1 prices for ranking but never authorizes");
    }
    {
      // sample_count == 1 cannot convict a contradiction: two single-sample points that would break
      // rule (a) yield no diagnostic and no bound (refuse as unmeasured).
      const auto [ranked, refused, diffs] = run_q2({mkpt(100, 100.0, 10.0, 10.0, 1), mkpt(200, 200.0, 5.0, 5.0, 1)}, 150.0, 150);
      {
        std::printf("DEBUG q2single: ranked=%d refused=%d diffs=%d\n", (int)ranked.size(), (int)refused.size(), (int)diffs.size());
        for (auto &rr : refused) std::printf("  refuse %s\n", rr.reason.c_str());
        for (auto &dd : diffs) std::printf("  diff %d\n", (int)dd.compared_with);
        std::fflush(stdout);
      }
      check(ranked.empty() && refused_with(refused, "unmeasured scope") && diffs.empty(),
            "Fix 2: single-sample points cannot convict a contradiction (no diagnostic, no bound)");
    }
    {
      // Overlapping [min, max] intervals (normal noise) keep both rules valid with zero contradiction.
      const auto [ranked, refused, diffs] = run_q2({mkpt(100, 100.0, 9.0, 11.0, 4), mkpt(200, 200.0, 19.0, 21.0, 4)}, 150.0, 150);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution && diffs.empty() &&
                near(*ranked[0].prefill_ms, 16.5, 1e-9),
            "Fix 2: overlapping [min, max] intervals keep both rules valid (bound 16.5, no contradiction)");
    }
  }

  {  // Commit 4 regression 1: Peak invariance (diagnostic_peaks never alters
    // ranking order, times, gates, or authorization, and never vetoes).
    const plan::Placement pp_fast = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                   interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement pp_slow = pp_fast;
    pp_slow.gpu_layers = 1;
    auto build_in = [&](std::optional<plan::DiagnosticPeakRates> peaks) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.diagnostic_peaks = peaks;
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 8;
      in.request_work.decode_rows = 1;
      in.speed_limits.min_tokens_per_second = 50.0;
      in.cpu_threads = 8;
      for (const auto& [cand_id, qid, pp, scale] :
           std::vector<std::tuple<std::string, std::string, plan::Placement, double>>{
               {"peak-fast", "qpf", pp_fast, 1.0}, {"peak-slow", "qps", pp_slow, 3.0}}) {
        plan::CandidateQuote q = make_quote(cand_id, pp, pp, llama_passes(1, 64, 64, 0, false),
                                            single_interval(1, 64, 8, 1, 1.0), 1, qid);
        supply_stage_kernels(q.prefill.passes[0].layers);
        supply_stage_kernels(q.decode.decode_intervals[0].layers);
        if (cand_id == "peak-slow") {
          // Fix 1: KernelScope ignores placement, so the slow candidate needs a
          // distinct kernel variant to keep its scaled series from merging with
          // the fast candidate's (identical work at 3x time would contradict).
          for (auto& pass : q.prefill.passes)
            for (auto& lw : pass.layers)
              for (auto& st : lw.stages) st.kernel += "_slow";
          for (auto& iv : q.decode.decode_intervals)
            for (auto& lw : iv.layers)
              for (auto& st : lw.stages) st.kernel += "_slow";
        }
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        const std::string qkey = plan::make_placement_id(pp);
        add_fake_samples_for_quote(in.speed, q, in.cpu_threads);
        for (auto& ms : in.speed.measurement_series) {
          if (ms.placement_id == qkey) {
            for (auto& pt : ms.points) {
          pt.min_ms *= scale;
          pt.max_ms *= scale;
        }
          }
        }
        in.candidates.push_back(std::move(q));
      }
      return in;
    };
    std::vector<plan::RejectedCandidate> base_refused;
    const auto base = plan::rank_candidates(build_in(nominal_peaks()), &base_refused);
    check(base.size() == 2 && base[0].candidate_id == "peak-fast" && base[0].authorized_for_execution &&
              base[1].authorized_for_execution,
          "peak-invariance baseline ranks and authorizes both measured candidates");
    for (const std::optional<plan::DiagnosticPeakRates>& alt :
         std::vector<std::optional<plan::DiagnosticPeakRates>>{
             std::nullopt,
             plan::DiagnosticPeakRates{4e12, 4e11, 2e14, FLYX_DT_BF16, 1e12, FLYX_DT_BF16},
             plan::DiagnosticPeakRates{4e7, 4e6, 2e9, FLYX_DT_BF16, 1e7, FLYX_DT_BF16},
             // Extreme tiny peaks (1 FLOP/ms) must NEVER veto measured stage times.
             plan::DiagnosticPeakRates{1.0, 1.0, 1.0, FLYX_DT_BF16, 1.0, FLYX_DT_BF16},
         }) {
      std::vector<plan::RejectedCandidate> got_refused;
      const auto got = plan::rank_candidates(build_in(alt), &got_refused);
      check(got.size() == base.size() && got_refused.size() == base_refused.size(),
            "peak variation leaves candidate and refusal counts invariant");
      for (size_t i = 0; i < got.size() && i < base.size(); ++i) {
        check(got[i].candidate_id == base[i].candidate_id &&
                  got[i].authorized_for_execution == base[i].authorized_for_execution &&
                  near(got[i].ttft_ms, base[i].ttft_ms, 1e-12) &&
                  near(got[i].ms_per_token, base[i].ms_per_token, 1e-12) &&
                  got[i].prefill_ms.has_value() && base[i].prefill_ms.has_value() &&
                  near(*got[i].prefill_ms, *base[i].prefill_ms, 1e-12) &&
                  near(got[i].decode_ms, base[i].decode_ms, 1e-12) &&
                  near(got[i].switch_ms, base[i].switch_ms, 1e-12),
              "ranking, times, gates, and authorization are completely invariant to diagnostic_peaks");
      }
    }
  }

  {  // Commit 4 regression 2: Unmeasured scope refuses with exact scope named.
    plan::RankInputs in;
    in.speed = test_speed();
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    interfaces::LayerWork lw;
    lw.layer_index = 0;
    lw.rows = 64;
    lw.context_pos = 0;
    interfaces::WorkStage st;
    st.stage_id = "ffn";
    st.kernel = "ffn_k";
    st.device = interfaces::WorkStage::Device::gpu;
    st.precision = FLYX_DT_BF16;
    st.flops = 1e9;
    st.bytes = 1e6;
    lw.stages.push_back(st);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {lw};
    in.candidates.push_back(make_quote("unmeas", pp, pp, {std::move(pass)}, {}, 1, "qum"));
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = plan::rank_candidates(in, &refused);
    check(ranked.empty() && refused_with(refused, "unmeasured scope") && refused_with(refused, "stage=ffn") &&
              refused_with(refused, "layer=0") && refused_with(refused, "device=gpu") &&
              refused_with(refused, "precision=bf16") && refused_with(refused, "kernel=ffn_k") &&
              refused_with(refused, "cpu_threads=8") && refused_with(refused, "phase=prefill"),
          "unmeasured compute stage refuses with exact scope named (no roofline fallback)");
  }

  {  // Commit 4 regression 3: Roofline diagnostic + faster-than-physics rejection preserved.
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    // (a) With diagnostic_peaks supplied, MeasuredTimeDiff(compared_with=formula) is still produced.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.diagnostic_peaks = nominal_peaks();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "g";
      st.kernel = "gk";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.bytes = 4e8;  // 1 ms diagnostic roofline
      lw.stages.push_back(st);
      add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 8.0);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      in.candidates.push_back(make_quote("diag-only", pp, pp, {std::move(pass)}, {}, 1, "qd"));
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, nullptr, &diffs);
      check(ranked.size() == 1 && !diffs.empty() &&
                diffs[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::formula &&
                near(diffs[0].ratio, 8.0, 1e-9),
            "diagnostic_peaks preserves MeasuredTimeDiff(compared_with=formula) ratio");
    }
    // (b) 0 ms sample for nonzero FLOPs/bytes still refuses as physics contradiction.
    {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "g";
      st.kernel = "gk";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.flops = 1e9;
      lw.stages.push_back(st);
      add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 0.0);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      in.candidates.push_back(make_quote("zero-contra", pp, pp, {std::move(pass)}, {}, 1, "qz"));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.empty() && refused_with(refused, "physics contradiction"),
            "0 ms sample for nonzero work still refuses as physics contradiction");
    }
  }

  {  // Commit 6 Round 4 Regression 1: MeasurementSeries exact scope & unbacked range.
    const plan::Placement pp = make_placement(1, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    // Repro 1a: 1-row sample at context 0 with FLOPs = 1e9 (2 ms) must NEVER
    // authorize 2 rows at context 4096 even with identical FLOPs = 1e9.
    {
      auto run_q = [&](int rows, int ctx) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = rows;
        in.request_work.reused_prefix = ctx;
        in.cpu_threads = 8;
        const plan::Placement qp = make_placement(rows, interfaces::PrefillOrder::pass_by_pass,
                                                  interfaces::ColdExpertPath::gpu_reads_ram);
        const std::string qpkey = plan::make_placement_id(qp);
        // Even if the query happens to match an equal-FLOP series or sample
        // under the same kernel/device/stage, rows=1 at ctx=0 is NOT (rows=2, ctx=4096).
        plan::MeasurementSeries s_rows;
        s_rows.varies = plan::MeasurementSeries::Varies::rows;
        s_rows.phase = plan::WorkPhase::prefill;
        s_rows.precision = FLYX_DT_BF16;
        s_rows.placement_id = qpkey;
        s_rows.device = interfaces::WorkStage::Device::gpu;
        s_rows.kernel = "attn_k";
        s_rows.timing_boundary = "st";
        s_rows.layer_index = 0;
        s_rows.cpu_threads = 8;
        s_rows.fixed_context_pos = 0;
        s_rows.points = {{1, 0, 0, 1e9, 2.0, 2.0, 4}};
        plan::MeasurementSeries s_ctx = s_rows;
        s_ctx.varies = plan::MeasurementSeries::Varies::context_length;
        s_ctx.fixed_rows = 1;
        s_ctx.fixed_context_pos = 0;
        s_ctx.points = {{1, 0, 1, 1e9, 2.0, 2.0, 4}};
        set_series_store(in.speed, {s_rows, s_ctx});
        plan::MeasurementSeries one_row_exact;
        one_row_exact.varies = plan::MeasurementSeries::Varies::rows;
        one_row_exact.phase = plan::WorkPhase::prefill;
        one_row_exact.precision = FLYX_DT_BF16;
        one_row_exact.placement_id = pkey;
        one_row_exact.device = interfaces::WorkStage::Device::gpu;
        one_row_exact.kernel = "attn_k";
        one_row_exact.timing_boundary = "st";
        one_row_exact.layer_index = 0;
        one_row_exact.cpu_threads = 8;
        one_row_exact.fixed_context_pos = 0;
        one_row_exact.points.push_back({1, 0, 0, 1e9, 2.0, 2.0, 4});
        std::string one_row_exact_diag;
        check(plan::insert_measurement_series(in.speed, one_row_exact, &one_row_exact_diag),
              "F1a 1-row exact point inserts");

        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = rows;
        lw.context_pos = ctx;
        interfaces::WorkStage st;
        st.stage_id = "st";
        st.kernel = "attn_k";
        st.device = interfaces::WorkStage::Device::gpu;
        st.precision = FLYX_DT_BF16;
        st.flops = 1e9;  // deliberately equal FLOPs across both (1,0) and (2,4096)
        st.bytes = 1e6;
        lw.stages.push_back(st);
        plan::PassWorkQuote pass;
        pass.context_pos = ctx;
        pass.rows = rows;
        pass.layers = {lw};
        plan::CandidateQuote q = make_quote("eqf", qp, qp, {std::move(pass)}, {}, 1, "qeqf");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in.candidates.push_back(std::move(q));
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(in, &refused);
        return std::pair(ranked, refused);
      };
      const auto [exact, exact_ref] = run_q(1, 0);
      check(exact.size() == 1 && exact[0].authorized_for_execution && near(*exact[0].prefill_ms, 2.0, 1e-9),
            "Round 4 F1a: exact 1-row ctx=0 point authorizes at 2.0 ms");
      const auto [cross, cross_ref] = run_q(2, 4096);
      check(cross.empty() && refused_with(cross_ref, "unmeasured scope"),
            "Round 4 F1a: 1-row ctx=0 sample must NOT authorize 2 rows ctx=4096 even with equal FLOPs");
    }
    // Repro 1b: 1-row record declaring [1, 2] with no bound basis must NOT authorize 2 rows,
    // while keeping exact observed point rows=1 usable.
    {
      auto run_unbacked = [&](int rows) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = rows;
        in.cpu_threads = 8;
        const plan::Placement qp = make_placement(rows, interfaces::PrefillOrder::pass_by_pass,
                                                  interfaces::ColdExpertPath::gpu_reads_ram);
        const std::string qpkey = plan::make_placement_id(qp);
        plan::MeasurementSeries one_row_obs;
        one_row_obs.varies = plan::MeasurementSeries::Varies::rows;
        one_row_obs.phase = plan::WorkPhase::prefill;
        one_row_obs.precision = FLYX_DT_BF16;
        one_row_obs.placement_id = qpkey;
        one_row_obs.device = interfaces::WorkStage::Device::gpu;
        one_row_obs.kernel = "kern_r";
        one_row_obs.timing_boundary = "st";
        one_row_obs.layer_index = 0;
        one_row_obs.cpu_threads = 8;
        one_row_obs.fixed_context_pos = 0;
        one_row_obs.points.push_back({1, 0, 0, 1e6, 2.0, 2.0, 4});
        std::string one_row_obs_diag;
        check(plan::insert_measurement_series(in.speed, one_row_obs, &one_row_obs_diag),
              "1-row observation inserts as an exact point");

        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = rows;
        lw.context_pos = 0;
        interfaces::WorkStage st;
        st.stage_id = "st";
        st.kernel = "kern_r";
        st.device = interfaces::WorkStage::Device::gpu;
        st.precision = FLYX_DT_BF16;
        st.bytes = 1e6;
        lw.stages.push_back(st);
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = rows;
        pass.layers = {lw};
        plan::CandidateQuote q = make_quote("rng0", qp, qp, {std::move(pass)}, {}, 1, "qrng0");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in.candidates.push_back(std::move(q));
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(in, &refused);
        return std::pair(ranked, refused);
      };
      const auto [obs1, obs1_ref] = run_unbacked(1);
      check(obs1.size() == 1 && obs1[0].authorized_for_execution && near(*obs1[0].prefill_ms, 2.0, 1e-9),
            "Round 4 F1b: exact observed point rows=1 inside unbacked [1,2] still authorizes");
      const auto [ext2, ext2_ref] = run_unbacked(2);
      check(ext2.empty() && refused_with(ext2_ref, "unmeasured scope"),
            "Round 4 F1b: 1-row [1,2] with no bound basis must NOT authorize 2 rows");
    }
  }

  {  // Commit 6 Round 4 Regression 2: Contradicted MeasurementSeries gives NO inferred bounds
    // anywhere in the series, while keeping exact observed points usable + MeasuredTimeDiff.
    // Exact repro: (100, 10 ms), (200, 5 ms), (400, 10 ms) must refuse at 300 (NO 7.5 ms!).
    auto query_broken = [&](int rows) {
      const plan::Placement pp = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(pp);
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = rows;
      in.cpu_threads = 8;
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.phase = plan::WorkPhase::prefill;
      s.precision = FLYX_DT_BF16;
      s.placement_id = pkey;
      s.device = interfaces::WorkStage::Device::gpu;
      s.kernel = "gemm_series";
      s.timing_boundary = "st";
      s.layer_index = 0;
      s.cpu_threads = 8;
      s.fixed_context_pos = 0;
      s.points = {
          {100, 0, 0, 100.0, 10.0, 10.0, 4},
          {200, 0, 0, 200.0, 5.0, 5.0, 4},
          {400, 0, 0, 400.0, 10.0, 10.0, 4},
      };
      std::string broken_diag;
      check(plan::insert_measurement_series(in.speed, s, &broken_diag), "broken series inserts");

      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = rows;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "st";
      st.kernel = "gemm_series";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.flops = double(rows);
      st.bytes = 1e6;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = rows;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("brk", pp, pp, {std::move(pass)}, {}, 1, "qbrk");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::MeasuredTimeDiff> diffs;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, refused, diffs);
    };
    const auto [r300, ref300, d300] = query_broken(300);
    check(r300.size() == 1 && r300[0].authorized_for_execution && near(*r300[0].prefill_ms, 10.0, 1e-9) &&
          !r300[0].stage_time_bounds.empty() && !d300.empty() &&
          d300[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass,
        "Round 4 F2: rule (a) break excludes BOTH points while healthy neighbour 400 still bounds 300 at 10.0 "
        "and emits MeasuredTimeDiff");
    for (const auto& [r_exact, expected_ms] : std::vector<std::pair<int, double>>{{100, 10.0}, {200, 10.0}, {400, 10.0}}) {
      const auto [r_ok, ref_ok, d_ok] = query_broken(r_exact);
      check(r_ok.size() == 1 && r_ok[0].authorized_for_execution && near(*r_ok[0].prefill_ms, expected_ms, 1e-9) &&
            !d_ok.empty(),
        "Round 4 F2: excluded points do not serve exactly, but the healthy neighbour bounds them while "
        "MeasuredTimeDiff stays emitted");
    }
  }

  {  // Commit 6 Round 4 Regression 3: Whole-pass wall measurement replaces steps (both directions).
    const plan::Placement pp = make_placement(4096, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    auto run_wall_vs_steps = [&](double s1_ms, double s2_ms, double wall_ms) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      auto add = [&](const char* sid, double sms) {
        interfaces::WorkStage st;
        st.stage_id = sid;
        st.kernel = sid;
        st.device = interfaces::WorkStage::Device::gpu;
        st.precision = FLYX_DT_BF16;
        st.bytes = 1e6;
        lw.stages.push_back(st);
        add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, sms);
      };
      add("s1", s1_ms);
      add("s2", s2_ms);
      lw.stages[1].depends_on = {0};
      plan::MeasuredStageSample wp = whole_layer_sample("", -1, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64,
                                                        wall_ms, {"s1", "s2"});
      wp.kernel = "pass_wall";
      wp.sample_count = 4;
      in.speed.measured_block_ms.push_back(wp);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("wall", pp, pp, {std::move(pass)}, {}, 1, "qwl");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, nullptr, &diffs);
      return std::pair(ranked, diffs);
    };
    {
      // Steps sum to 12 ms, matching wall says 20 ms -> MUST use 20 ms, NOT 12 ms.
      const auto [ranked, diffs] = run_wall_vs_steps(6.0, 6.0, 20.0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution && near(*ranked[0].prefill_ms, 20.0, 1e-9) &&
                !diffs.empty() && diffs[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::combined_steps,
            "Round 4 F3a: steps=12ms vs matching wall=20ms prices at 20ms and emits combined_steps");
    }
    {
      // Steps sum to 25 ms, matching wall says 16 ms -> still uses wall 16 ms!
      const auto [ranked, diffs] = run_wall_vs_steps(12.5, 12.5, 16.0);
      check(ranked.size() == 1 && ranked[0].authorized_for_execution && near(*ranked[0].prefill_ms, 16.0, 1e-9) &&
                !diffs.empty() && diffs[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::combined_steps,
            "Round 4 F3b: steps=25ms vs matching wall=16ms uses wall 16ms and emits combined_steps");
    }
  }

  {  // Commit 6 Round 4 Regression 4: Sealed QuoteIssuer + bound decode intervals, rows/round, & bills.
    static_assert(std::is_final_v<plan::QuoteIssuer>, "QuoteIssuer must be final so arbitrary callers cannot derive");
    static_assert(!std::is_default_constructible_v<plan::QuoteIssuer>, "QuoteIssuer ctor must stay private");
    static_assert(!std::is_copy_constructible_v<plan::QuoteIssuer>, "QuoteIssuer cannot be copied");
    const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement dec = pre;
    dec.gpu_layers = 1;
    plan::CandidateQuote old = make_quote("rq4", pre, dec, llama_passes(1, 64, 64, 0, false),
                                          single_interval(1, 64, 8, 1, 1.0), 1, "qold4");
    plan::PhaseQuote dec_a;
    dec_a.placement = dec;
    dec_a.capacity_known = true;
    dec_a.fits = true;
    dec_a.buffer_count = 2;
    dec_a.device_bytes = 64ULL << 20;
    dec_a.decode_intervals = single_interval(1, 64, 8, 1, 1.0);  // [64, 72) at 1 row/round
    const plan::PlacementChangeQuote edge = zero_edge(pre, dec);
    const auto issued_a = FakeQuoteIssuer::mint_replacement(2, "qr4", pre, dec_a, edge, 8);
    check(issued_a.valid(), "replacement quote mints cleanly for valid decode intervals + bills");
    // Repro: quote issued for [64, 72) at 1 row/round MUST refuse [1024, 1032) at 2 rows/round.
    plan::PhaseQuote dec_b = dec_a;
    dec_b.decode_intervals = single_interval(1, 1024, 8, 2, 1.0);  // [1024, 1032) at 2 rows/round
    check(!plan::quote_decode_again_after_prefill(old, dec_b, edge, 8, issued_a).has_value(),
          "Round 4 F4: quote for [64, 72) @ 1 row/round refuses [1024, 1032) @ 2 rows/round");
    // Same context [64, 72) but different rows_per_round (2 vs 1) MUST refuse.
    plan::PhaseQuote dec_rows = dec_a;
    dec_rows.decode_intervals = single_interval(1, 64, 8, 2, 1.0);
    check(!plan::quote_decode_again_after_prefill(old, dec_rows, edge, 8, issued_a).has_value(),
          "Round 4 F4: mismatched decode_rows (rows per round) refuses");
    // Same intervals [64, 72) @ 1 row/round but mutated PhaseQuote bill (device_bytes) MUST refuse.
    plan::PhaseQuote dec_bill = dec_a;
    dec_bill.device_bytes += 4096;
    check(!plan::quote_decode_again_after_prefill(old, dec_bill, edge, 8, issued_a).has_value(),
          "Round 4 F4: mismatched PhaseQuote device_bytes bill refuses");
    // Even bypassing quote_decode_again_after_prefill via rank_candidates directly must refuse auth.
    {
      auto fresh = *plan::quote_decode_again_after_prefill(old, dec_a, edge, 8, issued_a);
      fresh.decode.device_bytes += 4096;
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 8;
      in.cpu_threads = 8;
      add_fake_samples_for_quote(in.speed, fresh);
      in.candidates.push_back(fresh);
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && !ranked[0].authorized_for_execution,
            "Round 4 F4: direct rank_candidates refuses altered bills on replacement quote");
    }
  }

  {  // Commit 6 Round 4 Regression 5: First-token-only reply + pre-delivery return & cached 1-token replay.
    const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pre);
    // (a) First-token-only reply (remaining_decode_tokens == 0):
    // 5 ms prefill + 25 ms pre-delivery return -> priced at 30 ms, NOT 5 ms!
    {
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 0;  // 1-token reply: zero steady decode rounds follow!
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "pre";
      st.kernel = "pre_k";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.bytes = 1e6;
      lw.stages.push_back(st);
      add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 5.0);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("first-only", pre, dec, {std::move(pass)}, {}, 1, "qfo");
      plan::PlacementChangeQuote e = zero_edge(pre, dec);
      e.return_bytes = 64ULL << 20;
      e.measured_elapsed_ms = 25.0;
      e.runs_before_first_token = true;
      q.prefill_to_decode = e;
      in.candidates.push_back(std::move(q));
      const auto ranked = plan::rank_candidates(in);
      check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 5.0, 1e-9) &&
                near(ranked[0].switch_ms, 25.0, 1e-9) && near(ranked[0].ttft_ms, 30.0, 1e-9) &&
                near(*ranked[0].whole_ms, 30.0, 1e-9),
            "Round 4 F5a: first-token-only reply (5ms prefill + 25ms pre-delivery return) prices at 30ms, not 5ms");
    }
    // (b) Cached first-token-only reply (prompt_rows = 0, reused_prefix = 1024, remaining_decode_tokens = 0):
    // Empty passes refuses; replay + pre-delivery return prices both!
    {
      plan::Placement dec = pre;
      dec.gpu_layers = 1;
      plan::RankInputs in_empty;
      in_empty.speed = test_speed();
      in_empty.request_work.prompt_rows = 0;
      in_empty.request_work.reused_prefix = 1024;
      in_empty.request_work.remaining_decode_tokens = 0;
      in_empty.cpu_threads = 8;
      in_empty.has_current_placement = true;
      in_empty.current_placement = pre;
      in_empty.candidates.push_back(make_quote("cached-1tok-empty", pre, pre, {}, {}, 1, "qc1e"));
      std::vector<plan::RejectedCandidate> ref_empty;
      check(plan::rank_candidates(in_empty, &ref_empty).empty() && refused_with(ref_empty, "cached prompt"),
            "Round 4 F5b: cached 1-token reply with empty prefill passes refuses (never 0 ms)");

      plan::RankInputs in_rep = in_empty;
      interfaces::LayerWork rlw;
      rlw.layer_index = 0;
      rlw.rows = 1;
      rlw.context_pos = 1023;
      interfaces::WorkStage rst;
      rst.stage_id = "replay_head";
      rst.kernel = "replay_k";
      rst.device = interfaces::WorkStage::Device::gpu;
      rst.precision = FLYX_DT_BF16;
      rst.bytes = 1e6;
      rlw.stages.push_back(rst);
      add_exact_stage_sample(in_rep.speed, rst, 0, pkey, plan::WorkPhase::prefill, 1023, 1024, 1, 2.5);
      plan::PassWorkQuote rpass;
      rpass.context_pos = 1023;
      rpass.rows = 1;
      rpass.layers = {rlw};
      plan::CandidateQuote qr = make_quote("cached-1tok", pre, dec, {std::move(rpass)}, {}, 1, "qc1");
      plan::PlacementChangeQuote e = zero_edge(pre, dec);
      e.return_bytes = 64ULL << 20;
      e.measured_elapsed_ms = 25.0;
      e.runs_before_first_token = true;
      qr.prefill_to_decode = e;
      in_rep.candidates.push_back(std::move(qr));
      const auto ranked = plan::rank_candidates(in_rep);
      check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 2.5, 1e-9) &&
                near(ranked[0].ttft_ms, 27.5, 1e-9) && near(*ranked[0].whole_ms, 27.5, 1e-9),
            "Round 4 F5b: cached 1-token reply prices replay_head (2.5ms) + pre-delivery return (25ms) = 27.5ms");
    }
  }

  {  // Round 5 Regression 1: Whole-pass wall override cannot beat a measured PCIe/transfer floor.
    // Exact repro: 100 MB upload at 10 MB/ms + 2 ms GPU stage schedules at 12 ms;
    // a 5 ms wall record MUST be rejected, record MeasuredTimeDiff, and NEVER authorize.
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    auto run_wall_floor = [&](double wall_ms, int sample_cnt) {
      plan::RankInputs in;
      in.speed = test_speed();
      in.speed.measurement_series.clear();  // isolate: only the wall lane below (no per-unit contradiction).
      plan::MeasurementSeries wall_lane;
      wall_lane.varies = plan::MeasurementSeries::Varies::bytes;
      wall_lane.device = interfaces::WorkStage::Device::pcie_h2d;
      wall_lane.host_memory_class = plan::HostMemoryClass::pinned;
      wall_lane.points.push_back({0, 0, 0, 1e8, 10.0, 10.0, 4, 1e8});
      std::string wall_lane_diag;
      check(plan::insert_measurement_series(in.speed, wall_lane, &wall_lane_diag), "wall lane inserts");
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage up;
      up.stage_id = "upload";
      up.kernel = "pcie_up_k";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.bytes = 1e8;  // 100 MB @ 10 MB/ms = 10 ms transfer floor
      up.pinned_host = true;
      interfaces::WorkStage gpu;
      gpu.stage_id = "compute";
      gpu.kernel = "gpu_k";
      gpu.device = interfaces::WorkStage::Device::gpu;
      gpu.precision = FLYX_DT_BF16;
      gpu.bytes = 4e8;
      gpu.depends_on = {0};
      lw.stages = {up, gpu};
      add_exact_stage_sample(in.speed, gpu, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 2.0);

      plan::MeasuredStageSample wp =
          whole_layer_sample("", -1, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64, wall_ms, {"upload", "compute"});
      wp.kernel = "pass_wall_floor";
      wp.covered_devices = {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::gpu};
      wp.covered_kernels = {"pcie_up_k", "gpu_k"};
      wp.sample_count = sample_cnt;
      in.speed.measured_block_ms.push_back(wp);

      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("wall-floor", pp, pp, {std::move(pass)}, {}, 1, "qwf");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, refused, diffs);
    };
    for (int sc : {1, 4}) {
      const auto [ranked, refused, diffs] = run_wall_floor(5.0, sc);
      check(ranked.empty() && refused_with(refused, "physics contradiction") && !diffs.empty() &&
                diffs[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::combined_steps &&
                near(diffs[0].formula_ms, 12.0, 1e-9) && near(diffs[0].measured_ms, 5.0, 1e-9),
            "Round 5 F1: 5 ms wall record against 100 MB @ 10 MB/ms + 2 ms GPU (12 ms) is rejected, emits "
            "MeasuredTimeDiff, and never authorizes");
    }
    const auto [ok_ranked, ok_ref, ok_diffs] = run_wall_floor(13.0, 4);
    check(ok_ranked.size() == 1 && ok_ranked[0].authorized_for_execution && near(*ok_ranked[0].prefill_ms, 13.0, 1e-9),
          "Round 5 F1: valid 13 ms wall record above 10 ms transfer floor authorizes cleanly");
  }

  {  // Round 5 Regression 2: Wall record matches ONLY exact interval AND complete stage signature.
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    const std::string pkey = plan::make_placement_id(pp);
    // Repro 2a: Decode interval [64, 72) @ 1 row/round with 12 ms step schedule:
    // 1 ms record for [64, 65) MUST NOT reprice [64, 72); correctly scoped [64, 72) IS used.
    {
      auto run_decode_wall = [&](bool include_64_65, bool include_64_72) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = 64;
        in.request_work.reused_prefix = 0;
        in.request_work.remaining_decode_tokens = 8;
        in.request_work.decode_rows = 1;
        in.cpu_threads = 8;
        interfaces::LayerWork plw;
        plw.layer_index = 0;
        plw.rows = 64;
        plw.context_pos = 0;
        interfaces::WorkStage pst;
        pst.stage_id = "pre";
        pst.kernel = "pre_k";
        pst.device = interfaces::WorkStage::Device::gpu;
        pst.precision = FLYX_DT_BF16;
        pst.bytes = 1e6;
        plw.stages = {pst};
        add_exact_stage_sample(in.speed, pst, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 5.0);
        plan::PassWorkQuote ppass{0, 64, {plw}};

        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = 1;
        lw.context_pos = 64;
        for (const char* sid : {"s1", "s2"}) {
          interfaces::WorkStage st;
          st.stage_id = sid;
          st.kernel = std::string(sid) + "_k";
          st.device = interfaces::WorkStage::Device::gpu;
          st.precision = FLYX_DT_BF16;
          st.bytes = 1e6;
          lw.stages.push_back(st);
          add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::decode, 64, 72, 1, 6.0);
        }
        lw.stages[1].depends_on = {0};
        if (include_64_65) {
          plan::MeasuredStageSample sub =
              whole_layer_sample("pass", -1, pkey, plan::WorkPhase::decode, 64, 65, 1, 1, 1.0, {"s1", "s2"});
          sub.kernel = "dec_pass_k";
          sub.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
          sub.covered_kernels = {"s1_k", "s2_k"};
          in.speed.measured_block_ms.push_back(sub);
        }
        if (include_64_72) {
          plan::MeasuredStageSample exact =
              whole_layer_sample("pass", -1, pkey, plan::WorkPhase::decode, 64, 72, 1, 1, 9.0, {"s1", "s2"});
          exact.kernel = "dec_pass_k";
          exact.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
          exact.covered_kernels = {"s1_k", "s2_k"};
          in.speed.measured_block_ms.push_back(exact);
        }
        plan::DecodeIntervalQuote iv;
        iv.context_begin = 64;
        iv.context_end = 72;
        iv.decode_rows = 1;
        iv.tokens_per_round = 1.0;
        iv.layers = {lw};
        plan::CandidateQuote q = make_quote("dw", pp, pp, {std::move(ppass)}, {std::move(iv)}, 1, "qdw");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in.candidates.push_back(std::move(q));
        return plan::rank_candidates(in);
      };
      const auto sub_only = run_decode_wall(true, false);
      check(sub_only.size() == 1 && near(sub_only[0].ms_per_token, 12.0, 1e-9),
            "Round 5 F2a: 1 ms wall record for [64, 65) does NOT reprice [64, 72) (keeps 12 ms/tok)");
      const auto both = run_decode_wall(true, true);
      check(both.size() == 1 && near(both[0].ms_per_token, 9.0, 1e-9),
            "Round 5 F2a: exact [64, 72) wall record IS used (9 ms/tok), ignoring [64, 65)");
    }
    // Repro 2b: Omitted covered_devices, omitted/empty covered_kernels, or mismatched
    // device/kernel variant matches nothing and does NOT replace a 12 ms schedule.
    {
      auto run_sig = [&](std::vector<interfaces::WorkStage::Device> devs, std::vector<std::string> kerns) {
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = 64;
        in.cpu_threads = 8;
        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = 64;
        lw.context_pos = 0;
        for (const char* sid : {"s1", "s2"}) {
          interfaces::WorkStage st;
          st.stage_id = sid;
          st.kernel = std::string(sid) + "_v2";
          st.device = interfaces::WorkStage::Device::gpu;
          st.precision = FLYX_DT_BF16;
          st.bytes = 1e6;
          lw.stages.push_back(st);
          add_exact_stage_sample(in.speed, st, 0, pkey, plan::WorkPhase::prefill, 0, 64, 64, 6.0);
        }
        lw.stages[1].depends_on = {0};
        plan::MeasuredStageSample wp =
            whole_layer_sample("pass", -1, pkey, plan::WorkPhase::prefill, 0, 64, 64, 64, 1.0, {"s1", "s2"});
        wp.kernel = "pass_k";
        wp.covered_devices = std::move(devs);
        wp.covered_kernels = std::move(kerns);
        in.speed.measured_block_ms.push_back(wp);
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = 64;
        pass.layers = {lw};
        plan::CandidateQuote q = make_quote("sig", pp, pp, {std::move(pass)}, {}, 1, "qsig");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in.candidates.push_back(std::move(q));
        return plan::rank_candidates(in);
      };
      check(near(*run_sig({}, {"s1_v2", "s2_v2"})[0].prefill_ms, 12.0, 1e-9),
            "Round 5 F2b: omitted covered_devices matches nothing (keeps 12 ms)");
      check(near(*run_sig({interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu}, {})[0].prefill_ms,
                 12.0, 1e-9),
            "Round 5 F2b: omitted covered_kernels matches nothing (keeps 12 ms)");
      check(near(*run_sig({interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu}, {"s1_v2", ""})[0]
                      .prefill_ms,
                 12.0, 1e-9),
            "Round 5 F2b: empty covered_kernels element matches nothing (keeps 12 ms)");
      check(near(*run_sig({interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::cpu}, {"s1_v2", "s2_v2"})[0]
                      .prefill_ms,
                 12.0, 1e-9),
            "Round 5 F2b: mismatched covered_devices matches nothing (keeps 12 ms)");
      check(near(*run_sig({interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu},
                          {"s1_v1", "s2_v2"})[0]
                      .prefill_ms,
                 12.0, 1e-9),
            "Round 5 F2b: mismatched covered_kernels variant matches nothing (keeps 12 ms)");
      check(near(*run_sig({interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu},
                          {"s1_v2", "s2_v2"})[0]
                      .prefill_ms,
                 1.0, 1e-9),
            "Round 5 F2b: complete exact device+kernel signature matches and replaces once");
    }
  }

  {  // Round 5 Regression 3: Legacy is_proven_conservative_bound deleted + split MeasurementSeries merged by scope key.
    // Compile-time proof that MeasuredStageSample::is_proven_conservative_bound is gone.
    auto has_legacy_flag = [](auto&& x) -> decltype(x.is_proven_conservative_bound, std::true_type{}) { return {}; };
    (void)has_legacy_flag;
    static_assert(!std::is_invocable_v<decltype(has_legacy_flag), const plan::MeasuredStageSample&>,
                  "MeasuredStageSample::is_proven_conservative_bound must be deleted");
    // 1-row observation declaring [1, 64] cannot authorize 64 rows.
    {
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                                interfaces::ColdExpertPath::gpu_reads_ram);
      const std::string pkey = plan::make_placement_id(pp);
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      plan::MeasurementSeries legacy_one_row;
      legacy_one_row.varies = plan::MeasurementSeries::Varies::rows;
      legacy_one_row.phase = plan::WorkPhase::prefill;
      legacy_one_row.precision = FLYX_DT_BF16;
      legacy_one_row.placement_id = pkey;
      legacy_one_row.device = interfaces::WorkStage::Device::gpu;
      legacy_one_row.kernel = "kern_legacy";
      legacy_one_row.timing_boundary = "st";
      legacy_one_row.layer_index = 0;
      legacy_one_row.cpu_threads = 8;
      legacy_one_row.fixed_context_pos = 0;
      legacy_one_row.points.push_back({1, 0, 0, 1e6, 2.0, 2.0, 4});
      std::string legacy_one_row_diag;
      check(plan::insert_measurement_series(in.speed, legacy_one_row, &legacy_one_row_diag),
            "legacy 1-row observation inserts");
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "st";
      st.kernel = "kern_legacy";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.bytes = 1e6;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      in.candidates.push_back(make_quote("leg", pp, pp, {std::move(pass)}, {}, 1, "qleg"));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Round 5 F3a: 1-row observation declaring [1, 64] cannot authorize 64 rows");
    }
    // Exact repro: splitting (100, 10ms), (200, 5ms), (400, 10ms) across TWO
    // MeasurementSeries entries with identical scope keys MUST disable inferred
    // bounds at 300 (refuse, NO 7.5 ms) and emit MeasuredTimeDiff.
    {
      auto query_split = [&](int rows) {
        const plan::Placement pp = make_placement(1024, interfaces::PrefillOrder::pass_by_pass,
                                                  interfaces::ColdExpertPath::gpu_reads_ram);
        const std::string pkey = plan::make_placement_id(pp);
        plan::RankInputs in;
        in.speed = test_speed();
        in.request_work.prompt_rows = rows;
        in.cpu_threads = 8;
        plan::MeasurementSeries s1;
        s1.varies = plan::MeasurementSeries::Varies::rows;
        s1.phase = plan::WorkPhase::prefill;
        s1.precision = FLYX_DT_BF16;
        s1.placement_id = pkey;
        s1.device = interfaces::WorkStage::Device::gpu;
        s1.kernel = "gemm_split";
        s1.timing_boundary = "st";
        s1.layer_index = 0;
        s1.cpu_threads = 8;
        s1.fixed_context_pos = 0;
        s1.points = {{100, 0, 0, 100.0, 10.0, 10.0, 4}, {400, 0, 0, 400.0, 10.0, 10.0, 4}};
        plan::MeasurementSeries s2 = s1;
        s2.points = {{200, 0, 0, 200.0, 5.0, 5.0, 4}, {400, 0, 0, 400.0, 10.0, 10.0, 4}};
        set_series_store(in.speed, {s1, s2});

        interfaces::LayerWork lw;
        lw.layer_index = 0;
        lw.rows = rows;
        lw.context_pos = 0;
        interfaces::WorkStage st;
        st.stage_id = "st";
        st.kernel = "gemm_split";
        st.device = interfaces::WorkStage::Device::gpu;
        st.precision = FLYX_DT_BF16;
        st.flops = double(rows);
        st.bytes = 1e6;
        lw.stages.push_back(st);
        plan::PassWorkQuote pass;
        pass.context_pos = 0;
        pass.rows = rows;
        pass.layers = {lw};
        plan::CandidateQuote q = make_quote("splt", pp, pp, {std::move(pass)}, {}, 1, "qsplt");
        q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
        in.candidates.push_back(std::move(q));
        std::vector<plan::MeasuredTimeDiff> diffs;
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(in, &refused, &diffs);
        return std::tuple(ranked, refused, diffs);
      };
      const auto [r300, ref300, d300] = query_split(300);
      check(r300.size() == 1 && r300[0].authorized_for_execution && near(*r300[0].prefill_ms, 10.0, 1e-9) &&
              !r300[0].stage_time_bounds.empty() && !d300.empty() &&
              d300[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass,
            "Round 5 F3b: split rule (a) break excludes BOTH points while healthy neighbour 400 still "
            "bounds 300 at 10.0 (no 7.5 ms) and emits MeasuredTimeDiff");
      const auto [r200, ref200, d200] = query_split(200);
      check(r200.size() == 1 && r200[0].authorized_for_execution && near(*r200[0].prefill_ms, 10.0, 1e-9) &&
              !d200.empty(),
            "Round 5 F3b: excluded point 200 does not serve exactly, but the healthy neighbour bounds it "
            "at 10.0 while MeasuredTimeDiff stays emitted");
    }
  }

  {  // Round 5 Regression 4: Transfers on MeasurementSeries (Varies::bytes).
    // Repro 4a: Single 1 MB PCIe point + 100 MB transfer -> typed StageTimeBound
    // (t(1 MB) * 100 with basis recording 1 MB sample), NEVER tagged "measured".
    constexpr double k1MB = 1.0 * (1 << 20);
    constexpr double k100MB = 100.0 * (1 << 20);
    {
      // Fix 5: lane points are series points now (PcieRates deleted). Exact 1 MB
      // stays exact (empty stage_time_bounds); 100 MB from the single 1 MB point
      // is a typed bound carrying its basis, never an exact measurement.
      plan::MeasurementSeries lane;
      lane.varies = plan::MeasurementSeries::Varies::bytes;
      lane.device = interfaces::WorkStage::Device::pcie_h2d;
      lane.host_memory_class = plan::HostMemoryClass::pinned;
      lane.points.push_back({0, 0, 0, k1MB, k1MB / 1e7, k1MB / 1e7, 4, k1MB});
      plan::SpeedTable lane_speed;
      lane_speed.version = 42;
      std::string lane_diag;
      check(plan::insert_measurement_series(lane_speed, lane, &lane_diag), "lane series inserts");
      const auto lane_index = plan::build_measurement_series_index(lane_speed);
      const auto lane_bound = plan::evaluate_two_rule_series_bound(lane_index.front(), k100MB);
      check(lane_bound.ok && near(lane_bound.bound_ms, 100.0 * k1MB / 1e7, 1e-9) &&
                !lane_bound.basis.empty(),
            "Round 5 F4a: 100 MB from single 1 MB series point is a typed bound with basis, never exact");
    }
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                              interfaces::ColdExpertPath::gpu_reads_ram);
    auto run_xfer = [&](double bytes, bool h2d, bool pinned, std::vector<plan::MeasurementSeries> xseries) {
      plan::RankInputs in;
      in.speed = test_speed();
      set_series_store(in.speed, std::move(xseries));
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "xfer";
      st.device = h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
      st.precision = FLYX_DT_BF16;
      st.bytes = bytes;
      st.pinned_host = pinned;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("xf", pp, pp, {std::move(pass)}, {}, 1, "qxf");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, refused, diffs);
    };
    plan::MeasurementSeries s_1mb;
    s_1mb.varies = plan::MeasurementSeries::Varies::bytes;
    s_1mb.device = interfaces::WorkStage::Device::pcie_h2d;
    s_1mb.host_memory_class = plan::HostMemoryClass::pinned;
    s_1mb.points.push_back({0, 0, 0, k1MB, 0.1, 0.1, 4, k1MB});  // 0.1 ms @ 1 MB -> t(100 MB) <= 10.0 ms
    {
      const auto [r_exact, ref_e, d_e] = run_xfer(k1MB, true, true, {s_1mb});
      check(r_exact.size() == 1 && r_exact[0].stage_time_bounds.empty() && near(*r_exact[0].prefill_ms, 0.1, 1e-9),
            "Round 5 F4a: exact 1 MB transfer match has empty stage_time_bounds (measured directly)");
      const auto [r_bound, ref_b, d_b] = run_xfer(k100MB, true, true, {s_1mb});
      check(r_bound.size() == 1 && r_bound[0].stage_time_bounds.size() == 1 &&
                r_bound[0].stage_time_bounds[0].stage_id == "xfer" &&
                near(r_bound[0].stage_time_bounds[0].bound_ms, 10.0, 1e-9) &&
                !r_bound[0].stage_time_bounds[0].bound_from_samples.empty() &&
                near(*r_bound[0].prefill_ms, 10.0, 1e-9),
            "Round 5 F4a: 100 MB transfer from single 1 MB point produces typed StageTimeBound (100 * t(1 MB)) with "
            "basis");
    }
    // Pinned vs pageable and H2D vs D2H do NOT cross-match.
    {
      const auto [r_pg, ref_pg, d_pg] = run_xfer(k1MB, true, false, {s_1mb});
      check(r_pg.empty() && refused_with(ref_pg, "pageable"),
            "Round 5 F4b: pinned transfer series does NOT match pageable transfer");
      const auto [r_d2h, ref_d2h, d_d2h] = run_xfer(k1MB, false, true, {s_1mb});
      check(r_d2h.empty() && refused_with(ref_d2h, "pcie_d2h"),
            "Round 5 F4b: H2D transfer series does NOT match D2H transfer");
    }
    // Contradictory transfer points (including split across two series entries)
    // disable inferred bounds and emit MeasuredTimeDiff.
    {
      plan::MeasurementSeries sx1 = s_1mb;
      sx1.points = {{0, 0, 0, 100.0, 10.0, 10.0, 4, 100.0}, {0, 0, 0, 400.0, 10.0, 10.0, 4, 400.0}};
      plan::MeasurementSeries sx2 = s_1mb;
      sx2.points = {{0, 0, 0, 200.0, 5.0, 5.0, 4, 200.0}, {0, 0, 0, 400.0, 10.0, 10.0, 4, 400.0}};
      const auto [r_brk, ref_brk, d_brk] = run_xfer(300.0, true, true, {sx1, sx2});
      check(r_brk.size() == 1 && near(*r_brk[0].prefill_ms, 10.0, 1e-9) && !d_brk.empty() &&
            d_brk[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass,
          "Round 5 F4c: split rule (a) contradiction excludes BOTH points while healthy neighbour 400 still "
          "bounds 300 at 10.0 and emits MeasuredTimeDiff");
      plan::MeasurementSeries s_bad_b = s_1mb;
      s_bad_b.points = {{0, 0, 0, 100.0, 2.0, 2.0, 4, 100.0}, {0, 0, 0, 400.0, 16.0, 16.0, 4, 400.0}};
      const auto [r_bb, ref_bb, d_bb] = run_xfer(200.0, true, true, {s_bad_b});
      check(r_bb.size() == 1 && near(*r_bb[0].prefill_ms, 16.0, 1e-9) && !d_bb.empty() &&
            d_bb[0].compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass,
          "Round 5 F4c: rule (b) contradiction drops only the ray while the rule (a) cap still bounds 200 at 16.0 "
          "and emits MeasuredTimeDiff");
    }
  }

  {  // Round 5 Regression 5: Replacement quotes bind host memory class (pinned vs pageable)
    // on BOTH prefill_to_decode transition edges AND decode stage transfers.
    // Exact repro: 100 MB copy pinned (~92 ms) -> pageable (~172 ms) MUST refuse replacement.
    constexpr uint64_t k100MB_u64 = 100ULL * 1000ULL * 1000ULL;
    const plan::Placement pre = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
    plan::Placement dec = pre;
    dec.gpu_layers = 1;
    const std::string pre_key = plan::make_placement_id(pre);
    const std::string dec_key = plan::make_placement_id(dec);

    auto make_speed_100mb = [&]() {
      plan::SpeedTable sp = test_speed();
      sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy_start", false};
      // Pinned: 100 MB @ 10 MB/ms = 10 ms; Pageable: 100 MB @ 1.111111... MB/ms = 90 ms (+80 ms delta: 92 -> 172 ms).
      plan::MeasurementSeries s_pin;
      s_pin.varies = plan::MeasurementSeries::Varies::bytes;
      s_pin.device = interfaces::WorkStage::Device::pcie_h2d;
      s_pin.host_memory_class = plan::HostMemoryClass::pinned;
      s_pin.points.push_back({0, 0, 0, double(k100MB_u64), 10.0, 10.0, 4, double(k100MB_u64)});
      plan::MeasurementSeries s_pg = s_pin;
      s_pg.host_memory_class = plan::HostMemoryClass::pageable;
      s_pg.points[0].min_ms = s_pg.points[0].max_ms = 90.0;
      set_series_store(sp, {s_pin, s_pg});
      return sp;
    };

    // Case 5a: Transition edge (prefill_to_decode) 100 MB copy pinned (92 ms) -> pageable (172 ms).
    {
      plan::PhaseQuote dec_q;
      dec_q.placement = dec;
      dec_q.capacity_known = true;
      dec_q.fits = true;
      dec_q.buffer_count = 2;
      interfaces::LayerWork dlw;
      dlw.layer_index = 0;
      dlw.rows = 1;
      dlw.context_pos = 64;
      interfaces::WorkStage dst;
      dst.stage_id = "dec_gpu";
      dst.kernel = "dec_gpu_k";
      dst.device = interfaces::WorkStage::Device::gpu;
      dst.precision = FLYX_DT_BF16;
      dst.bytes = 1e6;
      dlw.stages = {dst};
      plan::DecodeIntervalQuote iv{64, 72, 1, 1.0, {dlw}};  // 8 tokens * 9 ms = 72 ms decode
      dec_q.decode_intervals = {iv};

      interfaces::LayerWork plw;
      plw.layer_index = 0;
      plw.rows = 64;
      plw.context_pos = 0;
      interfaces::WorkStage pst = dst;
      pst.stage_id = "pre_gpu";
      pst.kernel = "pre_gpu_k";
      plw.stages = {pst};
      plan::PassWorkQuote ppass{0, 64, {plw}};  // 10 ms prefill

      plan::CandidateQuote old = make_quote("rep5a", pre, dec, {ppass}, {iv}, 1, "qold5a");
      old.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      plan::PlacementChangeQuote edge_pin = zero_edge(pre, dec);
      edge_pin.upload_bytes = k100MB_u64;
      edge_pin.upload_memory_class = plan::HostMemoryClass::pinned;
      edge_pin.measured_elapsed_ms = 10.0;
      const auto issued_pin = FakeQuoteIssuer::mint_replacement(2, "qr5a", pre, dec_q, edge_pin, 8);
      check(issued_pin.valid(), "Round 5 F5a: replacement quote mints for pinned 100 MB transition edge");

      const auto ok_pin = plan::quote_decode_again_after_prefill(old, dec_q, edge_pin, 8, issued_pin);
      check(ok_pin.has_value(), "Round 5 F5a: pinned replacement edge succeeds");
      {
        plan::RankInputs in;
        in.speed = make_speed_100mb();
        add_scope_series_sample(in.speed, plan::WorkPhase::prefill, FLYX_DT_BF16,
                                        interfaces::WorkStage::Device::gpu, "pre_gpu_k", "pre_gpu", 0,
                                        pre_key, 0, 64, 10.0);
        add_scope_series_sample(in.speed, plan::WorkPhase::decode, FLYX_DT_BF16,
                                        interfaces::WorkStage::Device::gpu, "dec_gpu_k", "dec_gpu", 0,
                                        dec_key, 64, 1, 9.0);
        in.request_work.prompt_rows = 64;
        in.request_work.remaining_decode_tokens = 8;
        in.cpu_threads = 8;
        in.candidates = {*ok_pin};
        const auto ranked = plan::rank_candidates(in);
        check(ranked.size() == 1 && ranked[0].authorized_for_execution && near(*ranked[0].whole_ms, 92.0, 1e-9),
              "Round 5 F5a: pinned replacement prices at 92 ms (10+10+72) and authorizes");

        // Mutate transition copy to pageable (moves request to 172 ms): MUST refuse authorization!
        auto mutated = *ok_pin;
        mutated.prefill_to_decode->upload_memory_class = plan::HostMemoryClass::pageable;
        mutated.prefill_to_decode->measured_elapsed_ms = 90.0;
        in.candidates = {mutated};
        const auto ranked_mut = plan::rank_candidates(in);
        check(ranked_mut.size() == 1 && !ranked_mut[0].authorized_for_execution &&
                  near(*ranked_mut[0].whole_ms, 172.0, 1e-9),
              "Round 5 F5a: mutated pageable transition edge moves request to 172 ms and refuses authorization");
      }

      plan::PlacementChangeQuote edge_pg = edge_pin;
      edge_pg.upload_memory_class = plan::HostMemoryClass::pageable;
      edge_pg.measured_elapsed_ms = 90.0;
      check(!plan::quote_decode_again_after_prefill(old, dec_q, edge_pg, 8, issued_pin).has_value(),
            "Round 5 F5a: quote_decode_again_after_prefill refuses pinned -> pageable change on transition edge");
    }

    // Case 5b: Decode stage transfer 100 MB copy pinned (92 ms) -> pageable (172 ms).
    {
      plan::PhaseQuote dec_pin;
      dec_pin.placement = dec;
      dec_pin.capacity_known = true;
      dec_pin.fits = true;
      dec_pin.buffer_count = 2;
      interfaces::LayerWork dlw;
      dlw.layer_index = 0;
      dlw.rows = 1;
      dlw.context_pos = 64;
      interfaces::WorkStage xfer_st;
      xfer_st.stage_id = "dec_xfer";
      xfer_st.kernel = "dec_xfer_k";
      xfer_st.device = interfaces::WorkStage::Device::pcie_h2d;
      xfer_st.precision = FLYX_DT_BF16;
      xfer_st.bytes = double(k100MB_u64);
      xfer_st.pinned_host = true;
      dlw.stages = {xfer_st};  // 1 round (8 tokens, tpr=8) -> 10 ms pinned vs 90 ms pageable
      plan::DecodeIntervalQuote iv{64, 72, 1, 8.0, {dlw}};
      dec_pin.decode_intervals = {iv};

      interfaces::LayerWork plw;
      plw.layer_index = 0;
      plw.rows = 64;
      plw.context_pos = 0;
      interfaces::WorkStage pst;
      pst.stage_id = "pre_gpu";
      pst.kernel = "pre_gpu_k";
      pst.device = interfaces::WorkStage::Device::gpu;
      pst.precision = FLYX_DT_BF16;
      pst.bytes = 1e6;
      plw.stages = {pst};
      plan::PassWorkQuote ppass{0, 64, {plw}};  // 82 ms prefill -> 82 + 10 = 92 ms pinned, 82 + 90 = 172 ms pageable

      plan::CandidateQuote old = make_quote("rep5b", pre, dec, {ppass}, {iv}, 1, "qold5b");
      old.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      const plan::PlacementChangeQuote edge = zero_edge(pre, dec);
      const auto issued_pin = FakeQuoteIssuer::mint_replacement(2, "qr5b", pre, dec_pin, edge, 8);
      check(issued_pin.valid(), "Round 5 F5b: replacement quote mints for pinned decode stage transfer");

      plan::PhaseQuote dec_pg = dec_pin;
      dec_pg.decode_intervals[0].layers[0].stages[0].pinned_host = false;
      check(!plan::quote_decode_again_after_prefill(old, dec_pg, edge, 8, issued_pin).has_value(),
            "Round 5 F5b: quote_decode_again_after_prefill refuses pinned -> pageable change on decode stage transfer");

      auto ok_pin = *plan::quote_decode_again_after_prefill(old, dec_pin, edge, 8, issued_pin);
      plan::RankInputs in;
      in.speed = make_speed_100mb();
      add_scope_series_sample(in.speed, plan::WorkPhase::prefill, FLYX_DT_BF16,
                                      interfaces::WorkStage::Device::gpu, "pre_gpu_k", "pre_gpu", 0,
                                      pre_key, 0, 64, 82.0);
      in.request_work.prompt_rows = 64;
      in.request_work.remaining_decode_tokens = 8;
      in.cpu_threads = 8;
      in.candidates = {ok_pin};
      const auto ranked_ok = plan::rank_candidates(in);
      check(ranked_ok.size() == 1 && ranked_ok[0].authorized_for_execution && near(*ranked_ok[0].whole_ms, 92.0, 1e-9),
            "Round 5 F5b: pinned decode stage replacement prices at 92 ms and authorizes");

      ok_pin.decode.decode_intervals[0].layers[0].stages[0].pinned_host = false;
      in.candidates = {ok_pin};
      const auto ranked_mut = plan::rank_candidates(in);
      check(ranked_mut.size() == 1 && !ranked_mut[0].authorized_for_execution &&
                near(*ranked_mut[0].whole_ms, 172.0, 1e-9),
            "Round 5 F5b: mutated pageable decode stage moves request to 172 ms and refuses authorization");
    }
  }

  {  // PR3 Fix 8: transfer samples with bytes > 0 && ms <= 0 are rejected on
    // insert with a diagnostic and can never authorize or infer a zero-cost bound.
    std::string diag;
    check(!plan::is_valid_transfer_point(1 << 20, 0.0, &diag) && !diag.empty(),
          "Fix 8: positive-byte zero-duration transfer sample is rejected on insert with diagnostic");
    check(!plan::is_valid_transfer_point(1 << 20, -1.0, nullptr),
          "Fix 8: positive-byte negative-duration transfer sample is rejected on insert");
    check(plan::is_valid_transfer_point(1 << 20, 0.1, nullptr),
          "Fix 8: positive-byte positive-duration transfer sample is accepted");
    check(plan::is_valid_transfer_point(0.0, 0.0, nullptr),
          "Fix 8: zero-byte zero-duration transfer sample is not a positive-byte rejection");
    {
      constexpr double k1MB = 1.0 * (1 << 20);
      plan::RankInputs in;
      in.speed = test_speed();
      in.speed.measurement_series.clear();
      plan::MeasurementSeries bad;
      bad.varies = plan::MeasurementSeries::Varies::bytes;
      bad.device = interfaces::WorkStage::Device::pcie_h2d;
      bad.host_memory_class = plan::HostMemoryClass::pinned;
      bad.points.push_back({0, 0, 0, k1MB, 0.0, 0.0, 4, k1MB});
      std::string bad_diag;
      check(!plan::insert_measurement_series(in.speed, bad, &bad_diag) && !bad_diag.empty(),
            "Fix 8: zero-duration transfer point is rejected at the single insert point with diagnostic");
      size_t bytes_points = 0;
      for (const auto& ls : plan::build_measurement_series_index(in.speed)) {
        if (ls.varies == plan::MeasurementSeries::Varies::bytes) bytes_points += ls.raw.size();
      }
      check(bytes_points == 0, "Fix 8: the rejected point never enters the store");
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "xfer";
      st.device = interfaces::WorkStage::Device::pcie_h2d;
      st.precision = FLYX_DT_BF16;
      st.bytes = k1MB;
      st.pinned_host = true;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("fix8", pp, pp, {std::move(pass)}, {}, 1, "qfix8");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(in, &refused);
      check(ranked.empty() && refused_with(refused, "unmeasured scope"),
            "Fix 8: zero-duration transfer point authorizes nothing and infers no zero-cost bound");
    }
  }

  {  // PR3 Fix 7: physical_min_transfer_ms (bytes / peak_bus_rate) is the ONLY
    // valid transfer lower bound. A 1 MB / 0.1 ms point (10 ms upper bound at
    // 100 MB), a 4 ms exact measurement and a 5 ms wall sample all survive
    // above the floor (peak PCIe 50 MB/ms -> 2 ms at 100 MB); a 1 ms sample
    // below it is refused with MeasuredTimeDiff(compared_with = formula).
    constexpr double k1MB = 1.0 * (1 << 20);
    constexpr double k100MB = 100.0 * (1 << 20);
    plan::DiagnosticPeakRates peaks = nominal_peaks();
    peaks.pcie_bytes_per_ms = 50.0 * (1 << 20) / 1.0;  // 50 MB/ms
    check(near(plan::physical_min_transfer_ms(k100MB, peaks), 2.0, 1e-9),
          "Fix 7: physical_min_transfer_ms is bytes / peak_bus_rate (100 MB @ 50 MB/ms = 2 ms)");
    auto xfer_series = [&](double exact_ms) {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::bytes;
      s.device = interfaces::WorkStage::Device::pcie_h2d;
      s.host_memory_class = plan::HostMemoryClass::pinned;
      s.points.push_back({0, 0, 0, k1MB, 0.1, 0.1, 4, k1MB});
      if (exact_ms >= 0) s.points.push_back({0, 0, 0, k100MB, exact_ms, exact_ms, 4, k100MB});
      return s;
    };
    auto run_100mb = [&](double exact_ms) {
      plan::RankInputs in;
      in.speed = test_speed();
      set_series_store(in.speed, {xfer_series(exact_ms)});
      in.diagnostic_peaks = peaks;
      in.request_work.prompt_rows = 64;
      in.cpu_threads = 8;
      const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                               interfaces::ColdExpertPath::gpu_reads_ram);
      interfaces::LayerWork lw;
      lw.layer_index = 0;
      lw.rows = 64;
      lw.context_pos = 0;
      interfaces::WorkStage st;
      st.stage_id = "xfer";
      st.device = interfaces::WorkStage::Device::pcie_h2d;
      st.precision = FLYX_DT_BF16;
      st.bytes = k100MB;
      st.pinned_host = true;
      lw.stages.push_back(st);
      plan::PassWorkQuote pass;
      pass.context_pos = 0;
      pass.rows = 64;
      pass.layers = {lw};
      plan::CandidateQuote q = make_quote("fix7", pp, pp, {std::move(pass)}, {}, 1, "qfix7");
      q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
      in.candidates.push_back(std::move(q));
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::MeasuredTimeDiff> diffs;
      const auto ranked = plan::rank_candidates(in, &refused, &diffs);
      return std::tuple(ranked, refused, diffs);
    };
    {
      // No exact point: 100 MB from the single 1 MB point bounds at 10 ms, above the 2 ms floor.
      const auto [ranked, refused, diffs] = run_100mb(-1.0);
      check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 10.0, 1e-9),
            "Fix 7: 100 MB from a 1 MB / 0.1 ms point bounds at 10 ms above the 2 ms physics floor");
    }
    {
      // Exact 4 ms at 100 MB survives above the 2 ms floor.
      const auto [ranked, refused, diffs] = run_100mb(4.0);
      bool has_formula = false;
      for (const auto& d : diffs) {
        if (d.compared_with == plan::MeasuredTimeDiff::ComparedWith::formula && d.stage_id == "xfer") {
          has_formula = true;
        }
      }
      check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 4.0, 1e-9) && !has_formula,
            "Fix 7: exact 4 ms transfer measurement survives above physical_min_transfer_ms");
    }
    {
      // Exact 1 ms at 100 MB is below the 2 ms floor: refused with MeasuredTimeDiff(formula).
      const auto [ranked, refused, diffs] = run_100mb(1.0);
      bool has_formula = false;
      for (const auto& d : diffs) {
        if (d.compared_with == plan::MeasuredTimeDiff::ComparedWith::formula && d.stage_id == "xfer" &&
            near(d.formula_ms, 2.0, 1e-9) && near(d.measured_ms, 1.0, 1e-9)) {
          has_formula = true;
        }
      }
      check(ranked.empty() && refused_with(refused, "physics contradiction") && has_formula,
            "Fix 7: 1 ms sample below physical_min_transfer_ms is refused with MeasuredTimeDiff(formula)");
    }
  }

  {  // PR3 Fix 9: no link_id key anywhere (one PCIe link per GPU). Transfer
    // series match cleanly on (device, host_memory_class): split entries with
    // identical scope merge into ONE logical series.
    constexpr double k1MB = 1.0 * (1 << 20);
    plan::RankInputs in;
    in.speed = test_speed();
    plan::MeasurementSeries s1;
    s1.varies = plan::MeasurementSeries::Varies::bytes;
    s1.device = interfaces::WorkStage::Device::pcie_h2d;
    s1.host_memory_class = plan::HostMemoryClass::pinned;
    s1.points.push_back({0, 0, 0, k1MB, 0.1, 0.1, 4, k1MB});
    plan::MeasurementSeries s2 = s1;
    s2.points.push_back({0, 0, 0, 2 * k1MB, 0.2, 0.2, 4, 2 * k1MB});
    set_series_store(in.speed, {s1, s2});
    const auto index = plan::build_measurement_series_index(in.speed);
    size_t bytes_series = 0;
    for (const auto& ls : index) {
      if (ls.varies == plan::MeasurementSeries::Varies::bytes) ++bytes_series;
    }
    check(bytes_series == 1, "Fix 9: split transfer entries merge into ONE logical series with no link_id key");
    in.request_work.prompt_rows = 64;
    in.cpu_threads = 8;
    const plan::Placement pp = make_placement(64, interfaces::PrefillOrder::pass_by_pass,
                                             interfaces::ColdExpertPath::gpu_reads_ram);
    interfaces::LayerWork lw;
    lw.layer_index = 0;
    lw.rows = 64;
    lw.context_pos = 0;
    interfaces::WorkStage st;
    st.stage_id = "xfer";
    st.device = interfaces::WorkStage::Device::pcie_h2d;
    st.precision = FLYX_DT_BF16;
    st.bytes = k1MB;
    st.pinned_host = true;
    lw.stages.push_back(st);
    plan::PassWorkQuote pass;
    pass.context_pos = 0;
    pass.rows = 64;
    pass.layers = {lw};
    plan::CandidateQuote q = make_quote("fix9", pp, pp, {std::move(pass)}, {}, 1, "qfix9");
    q.bytes_counted_by = interfaces::BytesCountedBy::measurement;
    in.candidates.push_back(std::move(q));
    const auto ranked = plan::rank_candidates(in);
    check(ranked.size() == 1 && near(*ranked[0].prefill_ms, 0.1, 1e-9),
          "Fix 9: transfer matching works cleanly without any link_id key");
  }

  if (bench) {
    // Local-only lookup latency benchmark (optimized Release build, NOT a CI
    // gate). Batched timing (200 batches x 1000 varied lookups = 200,000
    // lookups, per-batch elapsed nanoseconds divided by 1000, with a
    // non-optimizable accumulator sink) so p50 and p95 report real positive
    // ns/lookup, never a coarse-timer 0. Command:
    // bin\rank_candidates_test.exe --bench
    auto build_inputs = [&] {
      plan::RankInputs in;
      in.speed = test_speed();
      in.request_work.prompt_rows = 2048;
      in.request_work.remaining_decode_tokens = 128;
      in.request_work.decode_rows = 1;
      in.request_work.tokens_per_round = 1;
      in.cpu_threads = 8;
      for (int i = 0; i < 64; ++i) {
        plan::Placement p = make_placement(i % 2 ? 512 : 1024,
                                           i % 3 ? interfaces::PrefillOrder::pass_by_pass
                                                 : interfaces::PrefillOrder::layer_by_layer,
                                           interfaces::ColdExpertPath::gpu_reads_ram);
        const bool streamed = i % 2 != 0;
        plan::CandidateQuote q =
            make_quote("bench-" + std::to_string(i), p, p, llama_passes(2, 2048, p.rows_per_pass, 0, streamed),
                       single_interval(2, 2048, 128, 1, 1.0), 7, "qb" + std::to_string(i));
        for (auto& pass : q.prefill.passes) supply_stage_kernels(pass.layers);
        for (auto& iv : q.decode.decode_intervals) supply_stage_kernels(iv.layers);
        add_fake_samples_for_quote(in.speed, q, in.cpu_threads);
        in.candidates.push_back(std::move(q));
      }
      return in;
    };
    const auto t0 = std::chrono::steady_clock::now();
    plan::RankInputs in = build_inputs();
    const auto t1 = std::chrono::steady_clock::now();
    const auto ranked = plan::rank_candidates(in);
    const auto t2 = std::chrono::steady_clock::now();
    // Proven pieces spanning the lookup range, one per ranked candidate.
    std::vector<plan::CandidateCostPiece> bench_pieces;
    for (const auto& c : ranked) {
      plan::CandidateCostPiece pc;
      pc.candidate_id = c.candidate_id;
      pc.quote_epoch = c.quote_epoch;
      pc.quote_id = c.quote_id;
      pc.prefill = c.prefill;
      pc.decode = c.decode;
      pc.rows_per_pass = c.rows_per_pass;
      pc.prompt_lo = 0;
      pc.prompt_hi = 8191;
      pc.base_ms = c.switch_ms + c.decode_ms;
      pc.per_row_ms = (c.prefill_ms ? *c.prefill_ms : 0) / 2048.0;
      pc.has_estimates = c.has_estimates;
      pc.authorized_for_execution = c.authorized_for_execution;
      pc.cpu_threads = in.cpu_threads;
      pc.speed_table_version = in.speed.version;
      pc.speed_limits = in.speed_limits;
      pc.request_work = in.request_work;
      pc.current_placement = in.current_placement;
      pc.has_current_placement = in.has_current_placement;
      bench_pieces.push_back(pc);
    }
    plan::BestCandidateTable table = plan::build_best_candidate_table_pieces(bench_pieces, in, 512, 0, 8191);
    const auto t3 = std::chrono::steady_clock::now();
    plan::PickQuery q;
    q.request_work = in.request_work;
    q.speed_limits = in.speed_limits;
    q.cpu_threads = in.cpu_threads;
    q.speed_table_version = in.speed.version;
    q.quote_epoch = ranked.empty() ? 0 : ranked[0].quote_epoch;
    constexpr int kBatches = 200;
    constexpr int kPerBatch = 1000;
    std::vector<double> ns_per_lookup;
    ns_per_lookup.reserve(kBatches);
    volatile std::uint64_t sink = 0;  // non-optimizable accumulator
    for (int b = 0; b < kBatches; ++b) {
      const auto s = std::chrono::steady_clock::now();
      for (int i = 0; i < kPerBatch; ++i) {
        q.request_work.prompt_rows = 256 + ((b * kPerBatch + i) % 16) * 256;
        const plan::PickResult r = plan::pick_candidate(table, q);
        sink += std::uint64_t(r.valid ? r.bucket + r.entry + 1 : 0);
      }
      const auto e = std::chrono::steady_clock::now();
      ns_per_lookup.push_back(std::chrono::duration<double, std::nano>(e - s).count() / double(kPerBatch));
    }
    const auto t4 = std::chrono::steady_clock::now();
    // Mock L4: quote-reference check/apply (epoch/quote match, capacity).
    int applies = 0;
    const auto t5 = std::chrono::steady_clock::now();
    for (int b = 0; b < kBatches; ++b) {
      for (int i = 0; i < kPerBatch; ++i) {
        q.request_work.prompt_rows = 256 + ((b * kPerBatch + i) % 16) * 256;
        const plan::PickResult r = plan::pick_candidate(table, q);
        const auto* e = plan::picked_candidate(table, r);
        if (e && e->quote_epoch == q.quote_epoch) {
          ++applies;
          sink += e->quote_id.size();
        }
      }
    }
    const auto t6 = std::chrono::steady_clock::now();
    (void)sink;
    std::sort(ns_per_lookup.begin(), ns_per_lookup.end());
    const double p50 = ns_per_lookup[ns_per_lookup.size() / 2];
    const double p95 = ns_per_lookup[ns_per_lookup.size() * 95 / 100];
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("bench: L2 fake-quote creation %.3f ms\n", ms(t0, t1));
    std::printf("bench: rank_candidates %.3f ms\n", ms(t1, t2));
    std::printf("bench: BestCandidateTable build %.3f ms\n", ms(t2, t3));
    std::printf("bench: pick_candidate p50 %.1f ns/lookup (%.3f us), p95 %.1f ns/lookup over %d lookups\n", p50,
                p50 / 1000.0, p95, kBatches * kPerBatch);
    std::printf("bench: mock L4 quote check/apply %.3f ms for %d (%d applied)\n", ms(t5, t6), kBatches * kPerBatch,
                applies);
    (void)t4;
  }

  return flyx::test::finish("rank_candidates_test");
}
