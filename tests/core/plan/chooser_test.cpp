// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's cost model (core/plan/chooser.h) on figures shaped like Inkling-2-Mini's at 71/128 on a PCIe 5.0
// x16 link: the plan that ran predicts itself exactly at its own length; a hosted copy past the switch costs its
// bytes over the link a round; the layout decides between the paths (a path hosting more copies loses at 1M, not at
// 4K); the drafter's memory given back can keep a copy on the GPU and make plain decoding the faster plan; a slower
// prompt on the CPU path fails the TTFT guardrail while the per-phase plan (prompt mapped, decode on the CPU path)
// keeps the prompt's time; hysteresis keeps the incumbent for small or switch-dominated gains; a calibration file
// reads back what it wrote.
#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "core/os/path.h"
#include "core/plan/chooser.h"
#include "core/plan/plans.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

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
  check(!plan::decode_calibration("", &d), "empty calibration is refused");
  check(!plan::decode_calibration("not a calibration\n", &d), "another file is refused");
  check(!plan::decode_calibration("flyx plan calibration 1\nunknown_key 3\n", &d), "an unknown key is refused");
  for (const char* bad : {"flyx plan calibration 10\n",
                          "flyx plan calibration 1garbage\n",
                          "flyx plan calibration 1 extra\n",
                          "flyx plan calibration 1\v\n",
                          "flyx plan calibration 1\n # indented comment\n",
                          "flyx plan calibration 1\nmapped_eff 0.5\vmapped_eff 0.6\n",
                          "flyx plan calibration 1\nmapped_eff 0.5\fmapped_eff 0.6\n",
                          "flyx plan calibration 1\nmapped_eff\xc2\xa0""0.5\n",
                          "flyx plan calibration 1\nmapped_eff 0.5\xc2\x85mapped_eff 0.6\n",
                          "flyx plan calibration 1\nmapped_eff 0.5\xe2\x80\xa8mapped_eff 0.6\n",
                          "flyx plan calibration 1\nmapped_eff 0.5\xe2\x80\xa9mapped_eff 0.6\n",
                          "flyx plan calibration 1\nmapped_eff 0x1p0\n",
                          "flyx plan calibration 1\nmapped_eff nan\n",
                          "flyx plan calibration 1\nmapped_eff inf\n",
                          "flyx plan calibration 1\nmapped_eff 1e500\n",
                          "flyx plan calibration 1\nmapped_eff -0.5\n",
                          "flyx plan calibration 1\nmapped_eff 1_0\n",
                          "flyx plan calibration 1\nmapped_eff 1.5_0\n",
                          "flyx plan calibration 1\nmapped_eff 1e1_0\n",
                          "flyx plan calibration 1\ncpu_miss 0\n",
                          "flyx plan calibration 1\npass_fixed_ms -2\n",
                          "flyx plan calibration 1\npass_ms 0 nan 0 0\n",
                          "flyx plan calibration 1\npass_ms 0 1_0 0 0\n",
                          "flyx plan calibration 1\npass_row_extra_ms 0 0 0 0.1_0\n",
                          "flyx plan calibration 1\nswitch_ms 1 3 -1\n",
                          "flyx plan calibration 1\nswitch_ms 1 3 nan\n",
                          "flyx plan calibration 1\nswitch_ms 1 3 1_0\n",
                          "flyx plan calibration 1\nswitch_ms 0_1 3 1.0\n",
                          "flyx plan calibration 1\nswitch_ms 1+2 3.0\n",
                          "flyx plan calibration 1\nmeasured_rounds 1 1_0\n",
                          "flyx plan calibration 1\nmeasured_rounds 0_1 1\n",
                          "flyx plan calibration 1\nmeasured_rounds 1 -1\n",
                          "flyx plan calibration 1\nmeasured_rounds 1 2147483648\n",
                          "flyx plan calibration 1\nmeasured_rounds 1+2\n",
                          "flyx plan calibration 1\nmachine\n",
                          "flyx plan calibration 1\nmachine xyz\n",
                          "flyx plan calibration 1\nmachine 0\n",
                          "flyx plan calibration 1\nmachine 0x0\n",
                          "flyx plan calibration 1\nmachine 0x\n",
                          "flyx plan calibration 1\nmachine -1\n",
                          "flyx plan calibration 1\nmachine -0x1f\n",
                          "flyx plan calibration 1\nmachine +0x1f\n",
                          "flyx plan calibration 1\nmachine 1_f\n",
                          "flyx plan calibration 1\nmachine 0x1_f\n",
                          "flyx plan calibration 1\nmachine 10000000000000000\n",
                          "flyx plan calibration 1\nmachine 1234 extra\n",
                          "flyx plan calibration 1\nmapped_eff 0.8 trailing\n"})
    check(!plan::decode_calibration(bad, &d), std::string("malformed calibration rejected: ") + bad);
  check(plan::decode_calibration("flyx plan calibration 1 \t\r\n# comment\r\n  \t \r\nmachine 0x1f\r\n", &d) &&
            d.machine == 0x1full,
        "header trailing ASCII space, CRLF, column-0 comment, and 0x-prefixed hex machine id accepted");
  {
    const std::string zeros(5000, '0');
    check(plan::decode_calibration("flyx plan calibration 1\nmachine 0x" + zeros + "1f\nmeasured_rounds 1 " + zeros +
                                       "7\n",
                                   &d) &&
              d.machine == 0x1full && d.measured_rounds[1] == 7,
          "long zero-padded hex and int32 values accepted");
  }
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

void expected_round_rows_cases() {
  struct FakeDrafter {
    std::vector<int> widths;
    std::vector<int> cps;
    bool tree_only = false;
  };
  struct FakeModel final : interfaces::Model {
    std::vector<FakeDrafter> ds;
    flyx_model_desc d{};
    const flyx_model_desc& desc() const override { return d; }
    int drafters() const override { return int(ds.size()); }
    const char* drafter_name(int) const override { return "fake"; }
    const char* drafter() const override { return "fake"; }
    std::vector<int> draft_widths(int i) const override { return ds[size_t(i)].widths; }
    std::vector<int> adaptive_checkpoints(int i) const override { return ds[size_t(i)].cps; }
    int block_drafts(int i) const override { return ds[size_t(i)].widths.empty() ? 0 : ds[size_t(i)].widths.back(); }
    int trained_ctx() const override { return 4096; }
    bool drafts_trees(int i) const override { return ds[size_t(i)].tree_only; }
    bool kv_fp8_by_default() const override { return false; }
    std::vector<flyx_node> prefill_program() const override { return {}; }
    std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  };
  // Tree-only drafter (like DV): fixed width pins to min(fixed_width, widths.back()) + 1, not median.
  FakeModel tree_only;
  tree_only.ds.push_back({{3, 7, 15, 31}, {}, true});
  check(plan::expected_round_rows(tree_only, true, 3, true) == 4,
        "pinned tree-only drafter width=3 -> 4 rows");
  check(plan::expected_round_rows(tree_only, true, 15, true) == 16,
        "pinned tree-only drafter width=15 -> 16 rows");
  check(plan::expected_round_rows(tree_only, true, 64, true) == 32,
        "pinned tree-only drafter caps at widths.back() -> 32 rows");
  check(plan::expected_round_rows(tree_only, true, -1, true) == 8,
        "unpinned tree-only drafter uses median widths[(size-1)/2] + 1 == 8");
  check(plan::expected_round_rows(tree_only, true, 0, true) == 1 &&
            plan::expected_round_rows(tree_only, false, 15, true) == 1,
        "width=0 or speculative=false returns 1 row");

  // Mixed chain + tree-only: fixed_width > 0 pins exclusively to the tree-only drafter (matching plans.cpp).
  FakeModel mixed;
  mixed.ds.push_back({{3, 7, 15}, {1, 3, 5, 7}, false});
  mixed.ds.push_back({{3, 7}, {}, true});
  check(plan::expected_round_rows(mixed, true, 12, true) == 8,
        "fixed width pins exclusively to tree-only drafter (capped at its widest 7 -> 8, ignoring wider chain 12 -> 13)");
  check(plan::expected_round_rows(mixed, true, -1, true) == 4,
        "unpinned adaptive takes max across drafters: max(cps[(4-1)/2]=3, widths[(2-1)/2]=3) + 1 == 4");
  // Exact adaptive checkpoint median vs non-adaptive widths median and multi-drafter max.
  FakeModel multi;
  multi.ds.push_back({{1, 3, 7, 15}, {2, 4, 6, 8, 10}, false});  // cps median = 6 -> 7; widths median = 3 -> 4
  multi.ds.push_back({{1, 5, 9}, {1, 2}, false});                // cps median = 1 -> 2; widths median = 5 -> 6
  check(plan::expected_round_rows(multi, true, -1, true) == 7,
        "adaptive multi-drafter takes max of exact checkpoint medians: max(6+1, 1+1) == 7");
  check(plan::expected_round_rows(multi, true, -1, false) == 6,
        "non-adaptive multi-drafter takes max of widths medians: max(3+1, 5+1) == 6");
}

std::string decode_corpus_payload(std::string_view raw) {
  std::string out;
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] != '\\' || i + 1 >= raw.size()) {
      out.push_back(raw[i]);
      continue;
    }
    const char esc = raw[++i];
    if (esc == 'n') out.push_back('\n');
    else if (esc == 'r') out.push_back('\r');
    else if (esc == 't') out.push_back('\t');
    else if (esc == 'v') out.push_back('\v');
    else if (esc == 'f') out.push_back('\f');
    else if (esc == '\\') out.push_back('\\');
    else if (esc == 'x' && i + 2 < raw.size()) {
      const int hi = hex_val(raw[i + 1]), lo = hex_val(raw[i + 2]);
      check(hi >= 0 && lo >= 0, "valid \\xHH escape in calibration corpus");
      out.push_back(char((hi << 4) | lo));
      i += 2;
    } else if (esc == 'R') {
      const size_t colon = raw.find(':', i + 1);
      const size_t semi = colon == std::string_view::npos ? std::string_view::npos : raw.find(';', colon + 1);
      check(colon != std::string_view::npos && semi != std::string_view::npos && semi == colon + 2,
            "valid \\R<count>:<char>; escape in calibration corpus");
      const size_t count = size_t(std::stoull(std::string(raw.substr(i + 1, colon - (i + 1)))));
      out.append(count, raw[colon + 1]);
      i = semi;
    } else {
      check(false, std::string("unknown escape in calibration corpus: \\") + esc);
    }
  }
  return out;
}

void calibration_file_corpus_and_locale(const std::filesystem::path& corpus_path) {
  std::ifstream in(corpus_path, std::ios::binary);
  check(in.good(), "open shared calibration corpus: " + os::from_path(corpus_path));
  struct Case {
    bool expect_ok = false;
    std::string name;
    std::string bytes;
  };
  std::vector<Case> cases;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t sp1 = line.find(' ');
    const size_t sp2 = sp1 == std::string::npos ? std::string::npos : line.find(' ', sp1 + 1);
    check(sp1 != std::string::npos && sp2 != std::string::npos, "corpus line format: " + line);
    const std::string kind = line.substr(0, sp1);
    check(kind == "ok" || kind == "bad", "corpus case kind: " + kind);
    cases.push_back(
        {kind == "ok", line.substr(sp1 + 1, sp2 - (sp1 + 1)), decode_corpus_payload(std::string_view(line).substr(sp2 + 1))});
  }
  check(!cases.empty(), "shared calibration corpus has cases");

  const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "flyx_plan_calib_corpus_case.calib";
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{tmp};

  auto run_all = [&](const std::string& tag) {
    for (const Case& tc : cases) {
      {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(tc.bytes.data(), std::streamsize(tc.bytes.size()));
        check(out.good(), "write corpus case " + tc.name);
      }
      plan::Calibration got;
      const bool ok = plan::read_calibration_file(os::from_path(tmp), &got);
      check(ok == tc.expect_ok,
            "[" + tag + "] corpus case '" + tc.name + "' expected " + (tc.expect_ok ? "ok" : "bad"));
      if (ok && tc.name == "valid_basic")
        check(got.machine == 0x1full && near(got.dedup, 0.5), "[" + tag + "] valid_basic parsed dedup=0.5");
      if (ok && tc.name == "valid_signed_exp")
        check(near(got.hybrid_rows, -0.2) && near(got.mapped_eff, 0.15) && near(got.dedup, 0.25),
              "[" + tag + "] valid_signed_exp parsed signed/exp floats");
      if (ok && tc.name == "valid_underflow")
        check(got.dedup == 0.0, "[" + tag + "] valid_underflow parsed 1e-500 as 0");
    }
  };

  run_all("C");

  // Re-run the entire file-backed corpus under a decimal-comma numeric locale to prove locale-independent parsing.
  const char* prev_loc_raw = std::setlocale(LC_ALL, nullptr);
  const std::string prev_loc = prev_loc_raw ? prev_loc_raw : "C";
  struct LocaleRestore {
    std::string prev;
    ~LocaleRestore() { std::setlocale(LC_ALL, prev.c_str()); }
  } restore{prev_loc};

  const char* active_comma_locale = nullptr;
  for (const char* loc : {"German_Germany.1252", "de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR"}) {
    if (std::setlocale(LC_NUMERIC, loc)) {
      const lconv* lc = std::localeconv();
      if (lc && lc->decimal_point && lc->decimal_point[0] == ',') {
        active_comma_locale = loc;
        break;
      }
    }
  }
#ifdef _WIN32
  check(active_comma_locale != nullptr, "Windows decimal-comma locale (German_Germany.1252) must be available");
#endif
  if (active_comma_locale) run_all(active_comma_locale);
}

}  // namespace

int main(int argc, char** argv) {
  self_prediction();
  layout_decides();
  drafter_footprint();
  hysteresis();
  calibration_text();
  expected_round_rows_cases();
  const std::filesystem::path corpus =
      argc > 1 ? os::to_path(argv[1]) : (std::filesystem::path(__FILE__).parent_path() / "calibration_corpus.txt");
  calibration_file_corpus_and_locale(corpus);
  return flyx::test::finish("plan_chooser_test");
}
