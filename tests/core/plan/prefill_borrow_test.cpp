// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for core/plan/prefill_borrow.{h,cpp}: borrow/return priced as the request plans' moves (each way's rate and
// fixed time, scaled by switch_scale), the temporary workspace's fitted alloc/free lines (none: no borrow), every
// multiple of the pass grid's step as a width, 2 MiB VMM plateau binary search, host RAM budget, kJointTie margin,
// measured pass times (PassTimes, PassPrice's bounds: the base's least, the borrow's most), and OOM backoff.
#include "core/plan/prefill_borrow.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <list>

using namespace flyx::plan;

namespace {

int fails = 0;
std::list<PassTimes> g_times;  // the requests' pass times (BorrowRequest holds a pointer)

bool same_ms(double a, double b) { return std::fabs(a - b) < 1e-9; }

double link_ms(const BorrowRequest& req, int rows, int experts) {
  return (round_cold_bytes(req.shape, rows, experts) + req.streamed_bytes) / req.link.bytes_per_ms;
}

// Passes timed at `experts` resident experts a layer: each width's link time or `ms_per_row` a row, the larger (copies
// overlap compute).
const PassTimes* timed(const BorrowRequest& req, int experts, std::vector<int> widths, double ms_per_row) {
  PassTimes t;
  for (const int r : widths) t.add({r, experts, std::max(link_ms(req, r, experts), ms_per_row * r)}, true);
  g_times.push_back(t);
  return &g_times.back();
}

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);             \
      ++fails;                                                                                     \
    }                                                                                              \
  } while (0)

// Realistic Flash-Next UD-IQ2_XS on RTX 5070 Ti 16 GB shape:
// 40 MoE layers, 512 experts/layer, top-10, ~1.2 MB/expert/layer (~48 MB per expert-per-layer across all 40 layers).
// Resident at load: 140 of 512 experts (~6.7 GB resident, ~17.9 GB cold in host memory).
// Workspace: ~350 KB/row -> 256 rows = ~90 MB, 8192 rows = ~2.87 GB, 16384 rows = ~5.73 GB.
BorrowRequest flash_next_request(int prompt_tokens) {
  BorrowRequest req;
  req.shape.experts = 512;
  req.shape.topk = 10;
  req.shape.moe_visits = 40;
  req.shape.expert_bytes = 1.2e6;  // 1.2 MB per expert per layer
  req.shape.kv_bytes = 0;
  req.shape.copy_bytes = 0;

  req.base_point.experts = 140;
  req.base_point.device_positions = 131072;
  req.base_point.hosted = 0;
  req.base_point.strata_from = 131072;

  req.from = 0;
  req.to = prompt_tokens;
  req.base_chunk = 256;
  req.align = 1;
  req.max_rows = 65535;
  req.free_vram = 256ull << 20;      // 256 MiB slack
  req.host_free = 24ull << 30;       // 24 GiB free host RAM

  req.link.bytes_per_ms = 24e6;        // 24 GB/s PCIe Gen4/5 mapped read
  req.link.shrink = {200e6, 10.0};     // fast shrink (unmap/remap + D2H)
  req.link.grow = {22e6, 15.0};        // H2D copy + remap back
  req.workspace.measured = true;
  req.workspace.alloc = {5.0, 1.0 / 500e6};  // cudaMalloc + memset
  req.workspace.free = {2.0, 0.0};

  constexpr uint64_t kPerExpert = 48ull * 1000 * 1000;  // 48 MB per expert-per-layer across 40 layers
  constexpr uint64_t kFixedDev = 3ull << 30;            // 3 GiB non-expert resident weights
  constexpr uint64_t kTotalExpertBytes = uint64_t(512) * kPerExpert;
  req.weights_at = [=](int e) -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (e < 0 || e > 512) return std::nullopt;
    const uint64_t dev = kFixedDev + uint64_t(e) * kPerExpert;
    const uint64_t host = kTotalExpertBytes - uint64_t(e) * kPerExpert;
    return std::make_pair(dev, host);
  };
  req.workspace_at = [](int rows) -> uint64_t {
    return (32ull << 20) + uint64_t(rows) * 350000ull;  // 32 MiB fixed + 350 KB/row
  };
  // Passes timed at load from 256 to 16,384 rows at the base split, link-bound (744 ms) up to 8,192 rows (0.05 ms a
  // row: 819 ms at 16,384).
  req.pass_times = timed(req, req.base_point.experts, {256, 512, 1024, 2048, 4096, 8192, 16384}, 0.05);
  return req;
}

void test_flash_next_lengths() {
  // 32K prompt: base runs 128 passes of 256 rows; borrow should widen to >= 8192 rows and save huge time.
  {
    const BorrowRequest req = flash_next_request(32768);
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(c.go, "32K Flash-Next should take a prefill borrow");
    CHECK(c.rows >= 8192, "32K Flash-Next should widen to at least 8192 rows");
    CHECK(c.experts < req.base_point.experts, "32K borrow should borrow some resident experts");
    CHECK(c.borrow_bytes > 0, "32K borrow should record borrowed bytes");
    CHECK(c.borrow_ms < c.base_ms * 0.2, "32K borrow should cut link time by >5x");
    CHECK(!c.candidates.empty() && c.candidates.front().rows == c.rows,
          "candidates should start with chosen winner");
    for (size_t i = 1; i < c.candidates.size(); ++i)
      CHECK(c.candidates[i].ws_bytes < c.candidates[0].ws_bytes, "backoff candidates must use less workspace");
  }

  // 4K prompt: 16 passes of 256 -> single pass of 4096 rows (~1.47 GB ws, ~1.22 GB borrowed).
  {
    const BorrowRequest req = flash_next_request(4096);
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(c.go, "4K Flash-Next should take a prefill borrow");
    CHECK(c.rows == 4096, "4K Flash-Next should widen to a single 4096-row pass");
    CHECK(c.borrow_ms < c.base_ms * 0.3, "4K borrow should substantially beat 16 narrow passes");
  }

  // 128K prompt: 512 passes of 256 -> widens to ~16K-19K rows (all experts can borrow ~6.7 GB).
  {
    const BorrowRequest req = flash_next_request(131072);
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(c.go, "128K Flash-Next should take a prefill borrow");
    CHECK(c.rows >= 8192, "128K Flash-Next should widen to >= 8192 rows");
    CHECK(c.borrow_ms < c.base_ms * 0.1, "128K borrow should cut link time by >10x");
  }
}

void test_short_prompt_and_all_resident_declined() {
  // Prompt fitting in one base pass: no borrow.
  {
    const BorrowRequest req = flash_next_request(256);
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(!c.go, "single-pass prompt must not take a borrow");
  }

  // Reused prefix leaving only 200 fresh tokens (< base_chunk): no borrow.
  {
    BorrowRequest req = flash_next_request(32768);
    req.from = 32568;
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(!c.go, "short fresh tail must not take a borrow");
  }

  // All experts resident and all K/V on device: base prefill moves 0 link bytes -> no borrow.
  {
    BorrowRequest req = flash_next_request(32768);
    req.base_point.experts = 512;
    const BorrowChoice c = plan_prefill_borrow(req);
    CHECK(!c.go, "all-resident model with GPU K/V moves no link bytes, must not borrow");
  }
}

void test_asymmetric_borrow_return_rates() {
  // Borrow and return are the request plans' residency changes: each way at its own measured rate and fixed time
  // (LinkModel::shrink, grow), scaled by what changes took against that price (switch_scale).
  LinkModel l;
  l.bytes_per_ms = 20e6;
  l.shrink = {100e6, 5.0};  // 100 GB/s -> 1 GB takes 10 ms + 5 ms fixed = 15 ms
  l.grow = {10e6, 20.0};    // 10 GB/s -> 1 GB takes 100 ms + 20 ms fixed = 120 ms
  WorkspaceCost w;
  w.measured = true;
  w.alloc = {3.0, 1.0 / 500e6};  // 1 GB takes 2 ms + 3 ms fixed
  w.free = {4.0, 0.0};           // + 4 ms free = 9 ms

  const uint64_t one_gb = 1000000000ull;
  CHECK(std::fabs(borrow_ms(one_gb, l) - 15.0) < 1e-6, "borrow cost should use the shrink rate + fixed");
  CHECK(std::fabs(return_ms(one_gb, l) - 120.0) < 1e-6, "return cost should use the grow rate + fixed");
  CHECK(std::fabs(w.ms(one_gb) - 9.0) < 1e-6, "alloc/free cost should follow the fitted lines");
  CHECK(borrow_ms(0, l) == 0.0 && return_ms(0, l) == 0.0, "zero borrowed bytes must cost 0 ms");
  CHECK(std::fabs(return_ms(one_gb, l) - pages_ms(one_gb, l, PageWay::grow)) < 1e-9 &&
            std::fabs(borrow_ms(one_gb, l) - pages_ms(one_gb, l, PageWay::shrink)) < 1e-9,
        "a borrow's borrow and return are priced as the request plans' page moves");
  l.switch_scale = 3.0;  // residency changes took three times their price
  CHECK(std::fabs(borrow_ms(one_gb, l) - 45.0) < 1e-6 && std::fabs(return_ms(one_gb, l) - 360.0) < 1e-6,
        "a borrow's borrow and return follow switch_scale, as a request plan's move");

  // Make return rate extremely slow on a tiny 512-token (2-pass) prompt with no free VRAM: borrow must be declined.
  BorrowRequest req = flash_next_request(512);
  req.free_vram = 0;
  req.link.shrink.bytes_per_ms = 200e6;
  req.link.grow.bytes_per_ms = 0.2e6;  // 0.2 GB/s return -> ~1000+ ms to return ~240 MB
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(!c.go, "slow return rate must reject borrow when return cost exceeds saved pass time");

  // Borrowing the measured scale makes unprofitable: a 4K prompt's borrow takes experts at scale 1; at a large one it only
  // widens within the free memory (256 MiB: 512 rows), borrowing none.
  BorrowRequest big = flash_next_request(4096);
  const BorrowChoice at1 = plan_prefill_borrow(big);
  CHECK(at1.go && at1.borrow_bytes > 0, "4K borrow takes experts at switch_scale 1");
  big.link.switch_scale = 1e4;
  const BorrowChoice at_big = plan_prefill_borrow(big);
  CHECK(at_big.go && at_big.borrow_bytes == 0 && at_big.experts == big.base_point.experts && at_big.rows == 512,
        "the measured switch_scale prices a borrow's page moves");
}

void test_workspace_fit_and_unmeasured() {
  // Two load probes: 10 ms at 1 MB, 30 ms at 101 MB -> 9.8 ms + 0.2 ms/MB.
  const CostLine l = fit_cost_line({{1e6, 10.0}, {101e6, 30.0}});
  CHECK(std::fabs(l.fixed_ms - 9.8) < 1e-9 && std::fabs(l.ms_per_byte - 0.2e-6) < 1e-15, "two points give their line");
  const CostLine flat = fit_cost_line({{1e6, 30.0}, {101e6, 10.0}});
  CHECK(flat.ms_per_byte == 0 && std::fabs(flat.fixed_ms - 20.0) < 1e-9, "a negative slope gives the mean");
  const CostLine origin = fit_cost_line({{1e6, 0.0}, {101e6, 100.0}});
  CHECK(origin.fixed_ms == 0 && origin.ms_per_byte > 0, "a negative intercept gives the line through the origin");
  const CostLine one = fit_cost_line({{50e6, 25.0}});
  CHECK(one.fixed_ms == 0 && std::fabs(one.at(50e6) - 25.0) < 1e-9, "one point: through the origin and it");
  // Never timed: no borrow is priced.
  BorrowRequest req = flash_next_request(32768);
  req.workspace.measured = false;
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(!c.go && c.why.find("never timed") != std::string::npos, "an untimed workspace takes no borrow");
}

void test_every_width_multiple() {
  // Every multiple of lcm(base, align) above the base, up to the cap and the prompt.
  const std::vector<int> w = borrow_widths(5000, 256, 64, 65535);
  CHECK(w.size() == 19 && w.front() == 512 && w.back() == 5120, "base 256, align 64: 512..5120 by 256");
  for (size_t i = 1; i < w.size(); ++i) CHECK(w[i] - w[i - 1] == 256, "consecutive multiples of the step");
  const std::vector<int> odd = borrow_widths(5000, 256, 384, 65535);
  CHECK(odd.size() > 1 && odd[0] == 768 && odd[1] == 1536, "lcm(256, 384) = 768");
  CHECK(borrow_widths(5000, 256, 1, 1000) == std::vector<int>({512, 768}), "capped at max_rows' multiple");
  // A width only the full grid holds: the room allows 2,304 rows (9 x 256) and no wider, where a grid of pass counts
  // (1..16, 20..128) and doublings (2x, 1.5x) offers 2,048 at most below it.
  BorrowRequest req = flash_next_request(65536);
  req.free_vram = 0;
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * 1000000ull; };  // 1 MB a row
  constexpr uint64_t kPerExpert = 48ull * 1000 * 1000;
  req.weights_at = [=](int e) -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (e < 0 || e > 512) return std::nullopt;
    // Borrowing every one of 48 resident experts frees 2,304 MB (2,304 rows), and no more.
    const uint64_t dev = (3ull << 30) + uint64_t(std::min(e, 48)) * kPerExpert;
    return std::make_pair(dev, uint64_t(512 - e) * kPerExpert);
  };
  req.base_point.experts = 48;
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows == 2304, "the widest feasible multiple (2,304 rows) is a candidate and wins");
}

void test_alloc_free_overhead_rejects_unprofitable_borrow() {
  // Large fixed alloc/free overhead must make a small-gain borrow unprofitable.
  BorrowRequest req = flash_next_request(512);
  req.free_vram = 2ull << 30;  // enough free VRAM without borrowing any experts
  req.workspace.alloc.fixed_ms = 5000.0;
  req.workspace.free.fixed_ms = 5000.0;
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(!c.go, "large alloc/free overhead must reject borrow");

  // With realistic small alloc/free overhead and free_vram covering 512 rows, it should widen with 0 experts borrowed.
  req.workspace.alloc.fixed_ms = 1.0;
  req.workspace.free.fixed_ms = 1.0;
  const BorrowChoice c2 = plan_prefill_borrow(req);
  CHECK(c2.go, "free_vram covering wider workspace should widen without borrowing experts");
  CHECK(c2.experts == req.base_point.experts && c2.borrow_bytes == 0,
        "when free_vram suffices, zero experts should be borrowed");
}

void test_host_budget_and_vmm_plateau() {
  // Step function weights_at simulating 2 MiB VMM plateaus (blocks of 4 experts share one plateau).
  BorrowRequest req = flash_next_request(4096);
  req.free_vram = 0;
  req.base_point.experts = 64;
  constexpr uint64_t kGranule = 200ull << 20;  // 200 MiB per 4-expert plateau
  req.weights_at = [=](int e) -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (e < 0 || e > 512) return std::nullopt;
    const uint64_t plateaus = uint64_t((e + 3) / 4);
    const uint64_t dev = (1ull << 30) + plateaus * kGranule;
    const uint64_t host = (128ull - plateaus) * kGranule;
    return std::make_pair(dev, host);
  };

  // Exact plateau boundary: 4096 * 100 KiB = 400 MiB = 2 plateaus -> 16 - 2 = 14 plateaus -> largest e = 56.
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * (100ull << 10); };
  req.host_free = 4ull << 30;
  const BorrowChoice c_exact = plan_prefill_borrow(req);
  CHECK(c_exact.go && c_exact.rows == 4096, "exact plateau boundary should choose 4096 rows");
  CHECK(c_exact.experts == 56, "binary search on exact plateau boundary must pick largest valid expert count (56)");

  // Past 2 plateaus: 4096 * 105 KiB = 420 MiB > 400 MiB -> needs 3 plateaus -> 16 - 3 = 13 plateaus -> largest e = 52.
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * (105ull << 10); };
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows == 4096, "plateau model should choose 4096 rows");
  CHECK(c.experts == 52, "binary search on plateau must pick largest valid expert count (52)");

  // With host_free = 100 MiB (less than 1 plateau = 200 MiB), no borrow can offload even 1 plateau.
  req.host_free = 100ull << 20;
  const BorrowChoice c_tight = plan_prefill_borrow(req);
  CHECK(!c_tight.go, "host_free below minimum borrowed host bytes must reject borrow");
}

void test_k_joint_tie_boundary() {
  // Construct a scenario where widening from 256 -> 512 saves slightly less than kJointTie (0.5%) vs slightly more.
  BorrowRequest req = flash_next_request(512);
  req.free_vram = 10ull << 30;  // zero borrowing needed
  req.workspace.alloc = {};
  req.workspace.free = {};

  const BorrowChoice probe = plan_prefill_borrow(req);
  CHECK(probe.go, "probe with 0 overhead should succeed");
  const double raw_gain = probe.base_ms - probe.borrow_ms;
  CHECK(raw_gain > 0, "raw gain must be positive");

  // Leave only 0.4% net gain (< kJointTie = 0.5%): must decline.
  req.workspace.alloc.fixed_ms = raw_gain - probe.base_ms * (kJointTie * 0.8);
  const BorrowChoice c_below = plan_prefill_borrow(req);
  CHECK(!c_below.go, "net gain below kJointTie (0.5%) must be declined");

  // Leave 0.6% net gain (> kJointTie = 0.5%): must accept.
  req.workspace.alloc.fixed_ms = raw_gain - probe.base_ms * (kJointTie * 1.2);
  const BorrowChoice c_above = plan_prefill_borrow(req);
  CHECK(c_above.go, "net gain above kJointTie (0.5%) must be accepted");
}

void test_pass_times_and_bounds() {
  // PassTimes: the load's samples stay, a width's recent ones are its last kRecentPasses; widths ascending.
  PassTimes t;
  t.add({1024, 10, 100.0}, true);
  for (int i = 0; i < int(kRecentPasses) + 3; ++i) t.add({1024, 10, 200.0 + i}, false);
  t.add({512, 10, 0.0}, true);  // no time: not a sample
  t.add({256, 10, 50.0}, false);
  CHECK(t.widths() == std::vector<int>({256, 1024}), "widths are those with samples, ascending");
  const std::vector<PassSample> at = t.at(1024);
  CHECK(at.size() == 1 + kRecentPasses && at.front().ms == 100.0 && at[1].ms == 203.0 && at.back().ms == 200.0 + 10,
        "the load's sample, then the last kRecentPasses of the requests'");

  // PassPrice: copies overlap compute.  A sample of 300 ms where its link took 100 (compute-bound): 50 ms more link
  // at fewer experts adds at most 50 (upper 350) and takes nothing off (lower 300); 50 less (more experts) saves at
  // most 50 (lower 250), never more than the link's own, and adds nothing (upper 300).
  {
    PassTimes s1;
    s1.add({1000, 20, 300.0}, true);
    const PassPrice price(s1, [](int rows, int experts) { return 100.0 + (20 - experts) * 10.0 + 0 * rows; });
    CHECK(same_ms(price.upper_at(1000, 15, 0), 350.0) && same_ms(price.lower_at(1000, 15, 0), 300.0),
          "more link: at most itself more, at least the measured time");
    CHECK(same_ms(price.upper_at(1000, 25, 0), 300.0) && same_ms(price.lower_at(1000, 25, 0), 250.0),
          "less link: at most the measured time, at least it less the link spared");
    CHECK(same_ms(price.upper_at(1000, 20, 40), 340.0) && same_ms(price.lower_at(1000, 20, 40), 300.0),
          "K/V reads past position 0: link added to the upper bound");
    CHECK(std::fabs(price.lower_at(1000, -100, 0) - 1300.0) < 1e-9, "never below the link's own time");
  }
  // A link-bound sample (its time its link's): both bounds are the link at fewer experts.
  {
    PassTimes s2;
    s2.add({1000, 20, 100.0}, true);
    const PassPrice price(s2, [](int, int experts) { return 100.0 + (20 - experts) * 10.0; });
    CHECK(same_ms(price.upper_at(1000, 10, 0), 200.0) && same_ms(price.lower_at(1000, 10, 0), 200.0),
          "link-bound: the link decides both bounds at fewer experts");
  }
  // Rows between measured widths: the upper bound is the wider's, the lower the narrower's; none past
  // the widest; below the narrowest, the narrowest's upper bound and the link's lower.
  {
    PassTimes s3;
    s3.add({1000, 20, 300.0}, true);
    s3.add({2000, 20, 500.0}, true);
    const PassPrice price(s3, [](int, int) { return 10.0; });
    CHECK(price.upper(1500, 20, 0) == 500.0, "upper: the measured width above");
    CHECK(std::fabs(price.lower(1500, 20, 0) - 300.0) < 1e-9, "lower: the measured width below");
    CHECK(!price.upper(2001, 20, 0), "no upper bound past the widest measured");
    CHECK(std::fabs(price.lower(4000, 20, 0) - 500.0) < 1e-9, "lower past the widest: the widest's");
    CHECK(price.upper(500, 20, 0) && std::fabs(*price.upper(500, 20, 0) - 300.0) < 1e-9 &&
              std::fabs(price.lower(500, 20, 0) - 10.0) < 1e-9,
          "below the narrowest: its upper bound, the link's lower");
  }
  {
    PassTimes times;
    times.add({256, 20, 10.0}, true);
    times.add({512, 20, 22.0}, true);
    times.add({1024, 20, 36.0}, true);
    const PassPrice price(times, [](int, int) { return 0.0; });
    CHECK(price.upper(768, 20, 0) > 3 * price.lower(256, 20, 0),
          "an unmeasured 768-row pass cannot be priced below three 256-row passes");
  }
  // A width's samples price it by their lower median, as switch_scale's.
  {
    PassTimes s4;
    s4.add({1000, 20, 300.0}, true);
    s4.add({1000, 20, 360.0}, false);
    s4.add({1000, 20, 330.0}, false);
    const PassPrice price(s4, [](int, int) { return 10.0; });
    CHECK(std::fabs(price.upper_at(1000, 20, 0) - 330.0) < 1e-9, "three samples: the middle one");
    s4.add({1000, 20, 400.0}, false);
    const PassPrice four(s4, [](int, int) { return 10.0; });
    CHECK(std::fabs(four.upper_at(1000, 20, 0) - 330.0) < 1e-9, "four samples: the lower middle one");
  }
}

void test_minimum_gain_precedes_tie_break() {
  BorrowRequest req = flash_next_request(1024);
  req.shape.expert_bytes = 0;
  req.free_vram = 512;
  req.workspace_at = [](int rows) { return uint64_t(rows); };
  req.link.shrink = {1e12, 0.0};
  req.link.grow = {1e12, 0.0};
  req.workspace.alloc = {};
  req.workspace.free = {};
  PassTimes times;
  times.add({256, 140, 25.0}, true);
  times.add({512, 140, 49.9}, true);
  times.add({1024, 139, 99.4}, true);
  req.pass_times = &times;
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows == 1024 && c.candidates.size() == 1,
        "a 0.2% saving cannot win the tie-break against a 0.6% saving");
}

// Qwen3.8 Flash-Next UD-IQ2_XS, 31,078-token prompt, RTX 5070 Ti on PCIe 5 (54.5 GB/s): the request plan's 4,096-row
// passes at 86 experts a layer, measured from position 0 at 2,066 ms (compute: the link is 375 ms), an 8,192-row pass
// at 40 experts at 4,505 ms.  A row costs more in the wider pass, so no borrow, however cheap its moves (PR #142 round
// 4: borrows of 8,192 rows were 1.9-3.0% slower there).  Where the wider pass cost less a row, the borrow is taken.
void test_compute_bound_base() {
  BorrowRequest req = flash_next_request(31078);
  req.link.bytes_per_ms = 54.5e6;
  req.base_point.experts = 86;
  req.base_chunk = 4096;
  req.max_rows = 16384;
  req.free_vram = 64ull << 20;
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * 486000ull; };  // 3.98 GB at 8,192
  PassTimes t;
  t.add({1024, 104, link_ms(req, 1024, 104) + 37.0}, true);
  t.add({2048, 104, 1000.0}, true);
  t.add({4096, 86, 2066.0}, true);
  t.add({8192, 40, 4505.0}, true);
  req.pass_times = &t;
  CHECK(std::fabs(link_ms(req, 4096, 86) - 375.0) < 1.0, "the fixture's link at 86 experts is Flash-Next's");
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(!c.go, "a compute-bound base whose wider pass costs more a row takes no borrow");
  CHECK(c.base_ms > 7 * 2066.0, "the base is priced at its measured passes, not its link");
  t.load[8192] = {{8192, 40, 3600.0}};
  const BorrowChoice faster = plan_prefill_borrow(req);
  CHECK(faster.go && faster.rows > 4096, "a wider pass measured cheaper a row is taken");
  // The base wider than every timed pass: no borrow is priced.
  PassTimes narrow;
  narrow.add({1024, 104, 400.0}, true);
  narrow.add({2048, 104, 1000.0}, true);
  req.pass_times = &narrow;
  const BorrowChoice none = plan_prefill_borrow(req);
  CHECK(!none.go && none.why.find("no pass wider than the base was timed") != std::string::npos,
        "no width past the widest timed is priced");
  req.pass_times = nullptr;
  const BorrowChoice untimed = plan_prefill_borrow(req);
  CHECK(!untimed.go && untimed.why.find("no prompt pass was timed") != std::string::npos, "untimed: no borrow");
}

// Inkling-2-Mini NVFP4, 32,516-token prompt, the same card (Vast 9950X3D): 512-row passes at 103 experts a layer are
// link-bound (112 ms, the link 106), the load's probe timed 1,024 to 8,192 rows each at the split its workspace left.
// Every timed width shows the measured passes; a borrow of 2,048 to 4,096 rows wins (the round-6 run took 3,072 rows at
// 89 experts: 9,580 -> 6,812 ms).
void test_link_bound_base() {
  BorrowRequest req;
  req.shape.experts = 128;
  req.shape.topk = 8;
  req.shape.moe_visits = 40;
  req.shape.expert_bytes = 230.9e6 / 40;
  req.base_point.experts = 103;
  req.base_point.device_positions = 65536;
  req.base_point.strata_from = 65536;
  req.from = 0;
  req.to = 32516;
  req.base_chunk = 512;
  req.align = 1;
  req.max_rows = 16384;
  req.free_vram = 50ull << 20;
  req.host_free = 16ull << 30;
  req.link.bytes_per_ms = 54.5e6;
  req.link.shrink = {4.8e6, 0.0};
  req.link.grow = {8.7e6, 0.0};
  req.workspace.measured = true;
  req.workspace.alloc = {1.0, 0.0};
  req.workspace.free = {1.0, 0.0};
  req.weights_at = [](int e) -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (e < 0 || e > 128) return std::nullopt;
    return std::make_pair((2ull << 30) + uint64_t(e) * 131000000ull, uint64_t(128 - e) * 131000000ull);
  };
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * 615000ull; };
  PassTimes t;
  t.add({512, 103, 112.4}, true);
  t.add({1024, 102, 155.4}, true);
  t.add({2048, 95, 271.4}, true);
  t.add({4096, 83, 531.9}, true);
  t.add({8192, 55, 1099.9}, true);
  req.pass_times = &t;
  CHECK(std::fabs(link_ms(req, 512, 103) - 105.9) < 0.5, "the fixture's link at 103 experts is Inkling's");
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows >= 2048 && c.rows <= 4096, "a link-bound base widens to 2,048-4,096 rows");
  CHECK(c.borrow_ms < c.base_ms * 0.8, "the measured passes promise at least a fifth less time");
  CHECK(std::fabs(c.base_ms - (63 * 112.4 + link_ms(req, 260, 103))) < 1e-6,
        "the base: 63 measured passes and a last one of 260 rows at its link's time");
}

void test_streamed_layers() {
  // Streamed dense-layer bytes are each pass's link: every expert resident, 240 MB a pass (10 ms at 24 GB/s), the
  // passes timed at that split with next to no compute; the base's 16 passes cost 160 ms, one 4,096-row pass 10.
  BorrowRequest req = flash_next_request(4096);
  req.base_point.experts = 512;  // 0 cold experts
  req.free_vram = 2ull << 30;
  req.streamed_bytes = 240e6;
  req.pass_times = timed(req, 512, {256, 512, 1024, 2048, 4096}, 0.0001);
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows == 4096, "streamed dense-layer bytes per pass should drive widening");
  CHECK(std::fabs(c.base_ms - 160.0) < 1e-6, "base_ms should equal 16 passes * streamed_bytes / link_rate");
  // Timed at fewer experts (link-bound there), the passes say nothing of the compute at every expert resident: no borrow.
  req.pass_times = timed(req, 140, {256, 512, 1024, 2048, 4096}, 0.0001);
  const BorrowChoice unknown = plan_prefill_borrow(req);
  CHECK(!unknown.go, "a pass timed link-bound bounds no compute at more experts");
}

void test_max_rows_cap() {
  // Backend reporting max_rows = 4096 must cap chosen width at <= 4096 even on 32K prompt.
  BorrowRequest req = flash_next_request(32768);
  req.max_rows = 4096;
  const BorrowChoice c = plan_prefill_borrow(req);
  CHECK(c.go && c.rows <= 4096, "chosen rows must never exceed backend max_rows");
}

void test_request_cost_after_return() {
  BorrowRequest req = flash_next_request(131072);
  const BorrowChoice borrow = plan_prefill_borrow(req);
  CHECK(borrow.go, "the measured wide passes fund a round-trip borrow");
  if (!borrow.go) return;
  const PlanPoint permanent{borrow.experts, req.base_point.device_positions, 0, req.base_point.strata_from, borrow.rows};
  RequestSpan span{req.from, req.to, req.to + 1, req.base_chunk, 1, 1.0};
  const double move = borrow_ms(borrow.borrow_bytes, req.link) + borrow.candidates.front().alloc_free_ms;
  CHECK(borrow_request_ms(req, borrow, span) == borrow.borrow_ms +
            request_cost(req.shape, req.base_point, span, req.link).decode_ms,
        "the restored split prices decode and both residency legs remain in the borrow bill");
  const auto short_cost = measured_request_cost(req, permanent, span);
  const double short_borrow = borrow_request_ms(req, borrow, span);
  span.end += 32768;
  const auto long_cost = measured_request_cost(req, permanent, span);
  CHECK(short_cost && long_cost && short_borrow > short_cost->total() + move &&
            borrow_request_ms(req, borrow, span) < long_cost->total() + move,
        "a long reply can repay restoring residency where a short reply cannot");
}

void test_long_prompt_host_reads() {
  PassTimes times;
  times.add({512, 97, 350}, true);
  times.add({2048, 97, 470}, true);
  times.add({4096, 97, 950}, true);
  BorrowRequest req;
  req.shape.experts = 128;
  req.shape.topk = 8;
  req.shape.moe_visits = 24;
  req.shape.expert_bytes = 2000;
  req.shape.kv_bytes = 1000;
  req.shape.copy_bytes = 40;
  req.base_point = {97, 24576, 0, 65536, 512};
  req.to = 128000;
  req.base_chunk = 512;
  req.max_rows = 4096;
  req.host_free = 10'000'000;
  req.link.bytes_per_ms = 1'000'000;
  req.workspace.measured = true;
  req.weights_at = [](int e) { return std::make_pair(1'000'000ull * e, 1'000'000ull * (128 - e)); };
  req.workspace_at = [](int rows) { return 1000ull * rows; };
  req.pass_times = &times;
  const RequestSpan span{0, req.to, req.to + 128, req.base_chunk, 1, 1.0};
  PlanPoint permanent = req.base_point;
  permanent.experts = 89;
  permanent.rows = 2048;
  const auto borrow = plan_prefill_borrow(req);
  const auto kept = measured_request_cost(req, permanent, span);
  CHECK(borrow.go && borrow.rows == 4096 && kept && kept->total() > borrow_request_ms(req, borrow, span),
        "comparable host reads favor a wide borrow and restored decode at the same placement");

  req.base_point.hosted = 8;
  permanent.hosted = 3;
  const auto fewer_copies = measured_request_cost(req, permanent, span);
  const RequestCost baseline{borrow.borrow_ms, request_cost(req.shape, req.base_point, span, req.link).decode_ms};
  CHECK(fewer_copies && judge_switch(baseline, *fewer_copies, 8'000'000, PageWay::shrink, 0, req.link, {}, false).go,
        "avoiding hosted copies can still pay for a permanent move");
  permanent.rows = 8192;
  CHECK(!measured_request_cost(req, permanent, span), "a width without a measured upper bound cannot beat the borrow");
}

void test_measured_cost_of_other_requests() {
  // The requests after this one are priced on the same timed passes (plan_estimate's horizon): each by its own prompt,
  // not the one the borrow request was built for.  The base's 512-row pass, 350 ms timed with no K/V in host memory.
  PassTimes times;
  times.add({512, 97, 350}, true);
  BorrowRequest req;
  req.shape.experts = 128;
  req.shape.topk = 8;
  req.shape.moe_visits = 24;
  req.shape.expert_bytes = 2000;
  req.shape.kv_bytes = 1000;
  req.base_point = {97, 1 << 20, 0, 1 << 20, 512};
  req.from = 0;
  req.to = 128000;  // the request the estimate is for
  req.base_chunk = 512;
  req.link.bytes_per_ms = 1'000'000;
  req.pass_times = &times;
  const RequestSpan four_k{0, 4096, 4096 + 64, 512, 1, 1.0}, follow_up{3072, 4096, 4096 + 64, 512, 1, 1.0};
  const auto a = measured_request_cost(req, req.base_point, four_k);
  const auto b = measured_request_cost(req, req.base_point, follow_up);
  CHECK(a && std::fabs(a->prefill_ms - 8 * 350.0) < 1e-6,
        "a 4,096-token request: eight 512-row passes at the timed 350 ms each");
  CHECK(b && std::fabs(b->prefill_ms - 2 * 350.0) < 1e-6, "its follow-up reusing 3,072 tokens: two passes");
  CHECK(a && std::fabs(a->decode_ms - request_cost(req.shape, req.base_point, four_k, req.link).decode_ms) < 1e-9,
        "its decode as the link model prices the span's rounds");
}

}  // namespace

int main() {
  test_flash_next_lengths();
  test_short_prompt_and_all_resident_declined();
  test_asymmetric_borrow_return_rates();
  test_workspace_fit_and_unmeasured();
  test_every_width_multiple();
  test_alloc_free_overhead_rejects_unprofitable_borrow();
  test_host_budget_and_vmm_plateau();
  test_k_joint_tie_boundary();
  test_minimum_gain_precedes_tie_break();
  test_pass_times_and_bounds();
  test_compute_bound_base();
  test_link_bound_base();
  test_streamed_layers();
  test_max_rows_cap();
  test_request_cost_after_return();
  test_long_prompt_host_reads();
  test_measured_cost_of_other_requests();
  if (fails) {
    std::fprintf(stderr, "prefill_borrow_test: %d failures\n", fails);
    return 1;
  }
  std::printf("prefill_borrow_test: ok\n");
  return 0;
}
