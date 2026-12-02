// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for core/plan/prefill_loan.{h,cpp}: asymmetric lend/return pricing, temporary workspace alloc/free
// overhead, 2 MiB VMM plateau binary search, host RAM budget, kJointTie margin, compute_ms hook, and OOM backoff.
#include "core/plan/prefill_loan.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace flyx::plan;

namespace {

int fails = 0;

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
LoanRequest flash_next_request(int prompt_tokens) {
  LoanRequest req;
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

  req.rates.link_bytes_per_ms = 24e6;    // 24 GB/s PCIe Gen4/5 mapped read
  req.rates.lend_bytes_per_ms = 200e6;   // fast shrink (unmap/remap + D2H)
  req.rates.lend_fixed_ms = 10.0;
  req.rates.return_bytes_per_ms = 22e6;  // H2D copy + remap back
  req.rates.return_fixed_ms = 15.0;
  req.rates.alloc_bytes_per_ms = 500e6;  // cudaMalloc + memset
  req.rates.alloc_fixed_ms = 5.0;
  req.rates.free_ms = 2.0;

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
  return req;
}

void test_flash_next_lengths() {
  // 32K prompt: base runs 128 passes of 256 rows; loan should widen to >= 8192 rows and save huge time.
  {
    const LoanRequest req = flash_next_request(32768);
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go, "32K Flash-Next should take a prefill loan");
    CHECK(c.rows >= 8192, "32K Flash-Next should widen to at least 8192 rows");
    CHECK(c.experts < req.base_point.experts, "32K loan should lend some resident experts");
    CHECK(c.lend_bytes > 0, "32K loan should record lent bytes");
    CHECK(c.loan_ms < c.base_ms * 0.2, "32K loan should cut link time by >5x");
    CHECK(!c.candidates.empty() && c.candidates.front().rows == c.rows,
          "candidates should start with chosen winner");
    for (size_t i = 1; i < c.candidates.size(); ++i)
      CHECK(c.candidates[i].ws_bytes < c.candidates[0].ws_bytes, "backoff candidates must use less workspace");
  }

  // 4K prompt: 16 passes of 256 -> single pass of 4096 rows (~1.47 GB ws, ~1.22 GB lent).
  {
    const LoanRequest req = flash_next_request(4096);
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go, "4K Flash-Next should take a prefill loan");
    CHECK(c.rows == 4096, "4K Flash-Next should widen to a single 4096-row pass");
    CHECK(c.loan_ms < c.base_ms * 0.3, "4K loan should substantially beat 16 narrow passes");
  }

  // 128K prompt: 512 passes of 256 -> widens to ~16K-19K rows (all experts can lend ~6.7 GB).
  {
    const LoanRequest req = flash_next_request(131072);
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go, "128K Flash-Next should take a prefill loan");
    CHECK(c.rows >= 8192, "128K Flash-Next should widen to >= 8192 rows");
    CHECK(c.loan_ms < c.base_ms * 0.1, "128K loan should cut link time by >10x");
  }
}

void test_short_prompt_and_all_resident_declined() {
  // Prompt fitting in one base pass: no loan.
  {
    const LoanRequest req = flash_next_request(256);
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(!c.go, "single-pass prompt must not take a loan");
  }

  // Reused prefix leaving only 200 fresh tokens (< base_chunk): no loan.
  {
    LoanRequest req = flash_next_request(32768);
    req.from = 32568;
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(!c.go, "short fresh tail must not take a loan");
  }

  // All experts resident and all K/V on device: base prefill moves 0 link bytes -> no loan.
  {
    LoanRequest req = flash_next_request(32768);
    req.base_point.experts = 512;
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(!c.go, "all-resident model with GPU K/V moves no link bytes, must not loan");
  }
}

void test_asymmetric_lend_return_rates() {
  // Verify lend and return are priced independently, not assumed symmetric or 2x either direction.
  LoanRates r;
  r.link_bytes_per_ms = 20e6;
  r.lend_bytes_per_ms = 100e6;   // 100 GB/s -> 1 GB takes 10 ms + 5 ms fixed = 15 ms
  r.lend_fixed_ms = 5.0;
  r.return_bytes_per_ms = 10e6;  // 10 GB/s -> 1 GB takes 100 ms + 20 ms fixed = 120 ms
  r.return_fixed_ms = 20.0;
  r.alloc_bytes_per_ms = 500e6;  // 1 GB takes 2 ms + 3 ms fixed + 4 ms free = 9 ms
  r.alloc_fixed_ms = 3.0;
  r.free_ms = 4.0;

  const uint64_t one_gb = 1000000000ull;
  CHECK(std::fabs(loan_lend_ms(one_gb, r) - 15.0) < 1e-6, "lend cost should use lend rate + fixed");
  CHECK(std::fabs(loan_return_ms(one_gb, r) - 120.0) < 1e-6, "return cost should use return rate + fixed");
  CHECK(std::fabs(loan_alloc_free_ms(one_gb, r) - 9.0) < 1e-6, "alloc/free cost should use alloc rate + fixed + free");
  CHECK(loan_lend_ms(0, r) == 0.0 && loan_return_ms(0, r) == 0.0, "zero lent bytes must cost 0 ms");

  // Make return rate extremely slow on a tiny 512-token (2-pass) prompt with no free VRAM: loan must be declined.
  LoanRequest req = flash_next_request(512);
  req.free_vram = 0;
  req.rates.lend_bytes_per_ms = 200e6;
  req.rates.return_bytes_per_ms = 0.2e6;  // 0.2 GB/s return -> ~1000+ ms to return ~240 MB
  const LoanChoice c = plan_prefill_loan(req);
  CHECK(!c.go, "slow return rate must reject loan when return cost exceeds saved pass time");
}

void test_alloc_free_overhead_rejects_unprofitable_loan() {
  // Large fixed alloc/free overhead must make a small-gain loan unprofitable.
  LoanRequest req = flash_next_request(512);
  req.free_vram = 2ull << 30;  // enough free VRAM without lending any experts
  req.rates.alloc_fixed_ms = 5000.0;
  req.rates.free_ms = 5000.0;
  const LoanChoice c = plan_prefill_loan(req);
  CHECK(!c.go, "large alloc/free overhead must reject loan");

  // With realistic small alloc/free overhead and free_vram covering 512 rows, it should widen with 0 experts lent.
  req.rates.alloc_fixed_ms = 1.0;
  req.rates.free_ms = 1.0;
  const LoanChoice c2 = plan_prefill_loan(req);
  CHECK(c2.go, "free_vram covering wider workspace should widen without lending experts");
  CHECK(c2.experts == req.base_point.experts && c2.lend_bytes == 0,
        "when free_vram suffices, zero experts should be lent");
}

void test_host_budget_and_vmm_plateau() {
  // Step function weights_at simulating 2 MiB VMM plateaus (blocks of 4 experts share one plateau).
  LoanRequest req = flash_next_request(4096);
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
  const LoanChoice c_exact = plan_prefill_loan(req);
  CHECK(c_exact.go && c_exact.rows == 4096, "exact plateau boundary should choose 4096 rows");
  CHECK(c_exact.experts == 56, "binary search on exact plateau boundary must pick largest valid expert count (56)");

  // Past 2 plateaus: 4096 * 105 KiB = 420 MiB > 400 MiB -> needs 3 plateaus -> 16 - 3 = 13 plateaus -> largest e = 52.
  req.workspace_at = [](int rows) -> uint64_t { return uint64_t(rows) * (105ull << 10); };
  const LoanChoice c = plan_prefill_loan(req);
  CHECK(c.go && c.rows == 4096, "plateau model should choose 4096 rows");
  CHECK(c.experts == 52, "binary search on plateau must pick largest valid expert count (52)");

  // With host_free = 100 MiB (less than 1 plateau = 200 MiB), no loan can offload even 1 plateau.
  req.host_free = 100ull << 20;
  const LoanChoice c_tight = plan_prefill_loan(req);
  CHECK(!c_tight.go, "host_free below minimum lent host bytes must reject loan");
}

void test_k_joint_tie_boundary() {
  // Construct a scenario where widening from 256 -> 512 saves slightly less than kJointTie (0.5%) vs slightly more.
  LoanRequest req = flash_next_request(512);
  req.free_vram = 10ull << 30;  // zero lending needed
  req.rates.alloc_bytes_per_ms = 0;
  req.rates.free_ms = 0;
  req.rates.alloc_fixed_ms = 0;

  const LoanChoice probe = plan_prefill_loan(req);
  CHECK(probe.go, "probe with 0 overhead should succeed");
  const double raw_gain = probe.base_ms - probe.loan_ms;
  CHECK(raw_gain > 0, "raw gain must be positive");

  // Leave only 0.4% net gain (< kJointTie = 0.5%): must decline.
  req.rates.alloc_fixed_ms = raw_gain - probe.base_ms * (kJointTie * 0.8);
  const LoanChoice c_below = plan_prefill_loan(req);
  CHECK(!c_below.go, "net gain below kJointTie (0.5%) must be declined");

  // Leave 0.6% net gain (> kJointTie = 0.5%): must accept.
  req.rates.alloc_fixed_ms = raw_gain - probe.base_ms * (kJointTie * 1.2);
  const LoanChoice c_above = plan_prefill_loan(req);
  CHECK(c_above.go, "net gain above kJointTie (0.5%) must be accepted");
}

void test_pass_compute_curve() {
  // Verify #129 PassCompute C(rows) is priced on both base and loan candidates, including interpolation and
  // extrapolation past the widest probed point.

  // 1) Superlinear compute curve (e.g. quadratic attention past 512 rows): PassCompute::at extrapolates the steep
  // slope past 512 and steers the planner away from >512.
  {
    LoanRequest req = flash_next_request(4096);
    PassCompute pc;
    pc.set(256, 10.0);
    pc.set(512, 20.0);
    pc.set(1024, 50000.0);
    req.pass_compute = &pc;
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(!c.go || c.rows <= 512, "steep PassCompute C(rows) penalty must steer planner away from >512");
  }

  // 2) Sublinear compute curve (fixed per-pass compute overhead amortized by wider passes) can justify a loan even
  // when all experts are resident (zero link bytes) and free VRAM covers the wider workspace.
  {
    LoanRequest req = flash_next_request(4096);
    req.base_point.experts = 512;  // 0 cold experts -> 0 link bytes
    req.free_vram = 2ull << 30;    // enough free VRAM for 4096 rows without lending experts
    PassCompute pc;
    pc.set(256, 40.0);    // 16 passes * 40 ms = 640 ms
    pc.set(512, 55.0);
    pc.set(1024, 85.0);
    pc.set(2048, 145.0);
    pc.set(4096, 265.0);  // 1 pass * 265 ms = 265 ms (saves 375 ms!)
    req.pass_compute = &pc;
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go && c.rows == 4096, "sublinear PassCompute C(rows) should widen even with 0 link bytes");
    CHECK(c.experts == 512 && c.lend_bytes == 0, "no experts need lending when free_vram covers workspace");
    CHECK(std::fabs(c.base_ms - 640.0) < 1e-6, "base_ms should match summed PassCompute C(256) * 16");
  }

  // 3) Extrapolation past max probed width (probed 256..4096, prompt 32768 -> loan widens past 4096 using linear
  // slope from [2048, 4096]).
  {
    LoanRequest req = flash_next_request(32768);
    PassCompute pc;
    pc.set(256, 50.0);
    pc.set(1024, 125.0);
    pc.set(2048, 225.0);
    pc.set(4096, 425.0);  // 25 ms fixed + 0.09765625 ms/row
    req.pass_compute = &pc;
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go && c.rows > 4096, "32K prompt with linear-slope PassCompute should widen past 4096");
    // Exact check on base_ms: link + 128 * C(256).
    const double link_only = prefill_link_bytes(req.shape, req.base_chunk, req.base_point, 0, 32768) /
                             req.rates.link_bytes_per_ms;
    CHECK(std::fabs(c.base_ms - (link_only + 128.0 * 50.0)) < 1e-3,
          "base_ms must equal link time plus 128 * PassCompute::at(256)");
  }

  // 4) Streamed dense-layer bytes per pass are added alongside cold-expert link bytes and PassCompute.
  {
    LoanRequest req = flash_next_request(4096);
    req.base_point.experts = 512;  // 0 cold experts
    req.free_vram = 2ull << 30;
    req.streamed_bytes = 240e6;  // 240 MB/pass -> 10 ms/pass at 24 GB/s (160 ms at 256 vs 10 ms at 4096)
    const LoanChoice c = plan_prefill_loan(req);
    CHECK(c.go && c.rows == 4096, "streamed dense-layer bytes per pass should drive widening");
    CHECK(std::fabs(c.base_ms - 160.0) < 1e-6, "base_ms should equal 16 passes * streamed_bytes / link_rate");
  }
}

void test_max_rows_cap() {
  // Backend reporting max_rows = 4096 must cap chosen width at <= 4096 even on 32K prompt.
  LoanRequest req = flash_next_request(32768);
  req.max_rows = 4096;
  const LoanChoice c = plan_prefill_loan(req);
  CHECK(c.go && c.rows <= 4096, "chosen rows must never exceed backend max_rows");
}

}  // namespace

int main() {
  test_flash_next_lengths();
  test_short_prompt_and_all_resident_declined();
  test_asymmetric_lend_return_rates();
  test_alloc_free_overhead_rejects_unprofitable_loan();
  test_host_budget_and_vmm_plateau();
  test_k_joint_tie_boundary();
  test_pass_compute_curve();
  test_max_rows_cap();
  if (fails) {
    std::fprintf(stderr, "prefill_loan_test: %d failures\n", fails);
    return 1;
  }
  std::printf("prefill_loan_test: ok\n");
  return 0;
}
