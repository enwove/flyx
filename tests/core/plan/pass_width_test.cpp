// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes against resident experts (core/plan/pass_width.h) on two shapes: Inkling-2-Mini NVFP4's
// (request_plan_test's: 128 experts a layer, eight a token, 48 MoE visits, 4.9 MB an expert a visit) and Qwen3.8
// Flash-Next UD-IQ1_S's (512 experts, ten a token, 48 visits, about 1.5 MB an expert a visit), with the splits an
// RTX 5070 Ti's elastic load finds beside passes of 256, 512 and 1,024 rows (NVFP4: 105, 104, 102 experts; the
// Flash-Next model at --ctx 4096: 168, 163, 159), priced on the reference requests (a 3,584-token fresh prompt and a
// 512-token reply).
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/pass_width.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

plan::JointShape nvfp4() {
  plan::JointShape s;
  s.moe_visits = 48;
  s.topk = 8;
  s.experts = 128;
  s.expert_bytes = 4.9e6;
  s.copy_bytes = 576;
  s.states = 8;
  s.kv_bytes = 16896;
  return s;
}

plan::JointShape flash_next() {
  plan::JointShape s;
  s.moe_visits = 48;
  s.topk = 10;
  s.experts = 512;
  s.expert_bytes = 1.5e6;
  s.states = 12;
  s.kv_bytes = 4096;
  return s;
}

std::string costs_text(const std::vector<double>& c) {
  std::string s;
  for (double v : c) s += (s.empty() ? "" : ", ") + std::to_string(int(v)) + " ms";
  return s;
}

}  // namespace

int main() {
  {
    const std::vector<int> measured{256, 2304, 3072, 4096, 16896};
    check(plan::pass_width_candidates(768, 256, 16384, measured) ==
              std::vector<int>({768, 1536, 2304, 3072, 6144, 12288, 16128}),
          "pass candidates include measured widths and the ceiling on the base grid");
    check(plan::pass_width_candidates(768, 256, 700, measured).empty(),
          "pass candidates respect a session cap below the base width");
  }
  // The Flash-Next model at 4,096 tokens: a 3,584-token prompt in 14, 7 or 4 passes, each reading nearly all of its
  // ~345 cold experts (about 25 GB: 1.5 s at 16 GB/s), against a few experts fewer in each of 512 rounds (each expert
  // about 1.4 MB a round): the widest passes.  (Measured on an RTX 5070 Ti, PCIe 4.0 x8: 17.9 s at 168 experts and
  // 256 rows, 11.0 s at 163 and 512, decode 24.3 and 23.0 tokens/s.)
  {
    const std::vector<plan::PassWidth> c{{168, 256}, {163, 512}, {159, 1024}};
    std::vector<double> costs;
    const int best = plan::cheapest_width(flash_next(), c, 4096, &costs);
    check(best == 2 && costs.size() == 3 && costs[0] > costs[1] && costs[1] > costs[2],
          "Flash-Next at 4,096 tokens: the widest passes, a few experts fewer (" + costs_text(costs) + ")");
    check(costs[0] == plan::pass_width_cost(flash_next(), c[0], 4096), "the costs given are pass_width_cost's");
  }
  // NVFP4: 512-row passes for an expert pay (the 3,584-token prompt's 14 passes halved), 1,024 rows for two more no
  // longer (they cost the rounds as much as they save the prompt: within kJointTie, more experts).  The same at 32K and
  // at 1M: the reference prompt is a turn's fresh tokens, not the context (its rounds there read no cold expert more).
  {
    const std::vector<plan::PassWidth> c{{105, 256}, {104, 512}, {102, 1024}};
    std::vector<double> costs;
    for (const int ctx : {4096, 32768, 1048576})
      check(plan::cheapest_width(nvfp4(), c, ctx, &costs) == 1,
            "NVFP4 at " + std::to_string(ctx) + " tokens: 512 rows for an expert (" + costs_text(costs) + ")");
  }
  // The reference requests: 3,584 fresh tokens and a 512-token reply ending at a conversation's start (4,096), the
  // middle of the context and its end, the rest of it a prefix the cache holds; a shorter context's turn its whole.
  {
    plan::RequestSpan s[3];
    plan::reference_spans(32768, 512, s);
    check(s[0].reused == 0 && s[0].begin == 3584 && s[0].end == 4096 && s[1].reused == 12288 &&
              s[1].begin == 15872 && s[1].end == 16384 && s[2].reused == 28672 && s[2].begin == 32256 &&
              s[2].end == 32768 && s[2].chunk == 512,
          "the reference turns at 32K: the start, the middle and the end, 3,584 fresh tokens each");
    plan::reference_spans(2048, 256, s);
    check(s[0].reused == 0 && s[0].begin == 1536 && s[0].end == 2048 && s[2].begin == 1536,
          "a 2,048-token context: its whole, 1,536 tokens and the reply");
  }
  // A context of one pass at any width: the prompt saves nothing, the most experts stay.
  {
    const std::vector<plan::PassWidth> c{{105, 256}, {104, 512}, {102, 1024}};
    check(plan::cheapest_width(nvfp4(), c, 512) == 0, "a context of one pass: the most experts");
  }
  // Wider passes for no expert always pay; every expert resident reads nothing cold, so the widths tie and the first
  // stands; no candidate, no choice.
  {
    check(plan::cheapest_width(nvfp4(), {{105, 256}, {105, 512}}, 4096) == 1, "wider passes at no expert's cost");
    check(plan::cheapest_width(nvfp4(), {{128, 256}, {128, 1024}}, 4096) == 0, "every expert resident: a tie");
    check(plan::cheapest_width(nvfp4(), {}, 4096) == -1, "no candidate");
  }
  // QSA prefill staging priced against resident experts (Flash-Next-like QSA shape: 10 QSA layers, keep=64, group=64,
  // FP8 K/V 1,040 B/pos/layer): at 128K staging displaces ~7 experts and saves net link time; at 1M staging displaces
  // ~58 experts and costs more link time than unstaged; at 4K (<= sink) staging saves nothing; when not hosted,
  // staging adds no QSA cost.
  {
    plan::JointShape qsa = flash_next();
    qsa.moe_visits = 40;
    qsa.expert_bytes = 0.95e6;
    qsa.qsa_states = 10;
    qsa.qsa_keep = 64;
    qsa.qsa_group = 64;
    qsa.qsa_kv_bytes = 1040;
    qsa.qsa_tile_rows = 8;  // the CUDA backend's scoring tile (kQsaCacheTile)
    // The backend's measured fetch: scattered groups read a lane at a time, a quarter of the link's copies here.
    plan::LinkModel link;
    link.bytes_per_ms = plan::kDefaultLinkBytesPerMs;
    link.qsa_fetch_bytes_per_ms = link.bytes_per_ms / 4;
    std::vector<double> costs;
    const std::vector<plan::PassWidth> at128k{{153, 256, false, true}, {146, 256, true, true}};
    check(plan::cheapest_width(qsa, at128k, 131072, &costs, link) == 1 && costs[1] < costs[0],
          "QSA staging at 128K beats unstaged despite displacing 7 experts (" + costs_text(costs) + ")");
    const std::vector<plan::PassWidth> at1m{{153, 256, false, true}, {95, 256, true, true}};
    check(plan::cheapest_width(qsa, at1m, 1048576, &costs, link) == 0 && costs[0] < costs[1],
          "QSA staging at 1M loses to unstaged when displacing 58 experts (" + costs_text(costs) + ")");
    const std::vector<plan::PassWidth> at4k{{153, 256, false, true}, {152, 256, true, true}};
    check(plan::cheapest_width(qsa, at4k, 4096, &costs, link) == 0,
          "QSA staging at 4K (<= sink) saves nothing and keeps more experts (" + costs_text(costs) + ")");
    check(plan::pass_width_cost(qsa, {153, 256, true, false}, 131072, link) ==
              plan::pass_width_cost(qsa, {153, 256, false, false}, 131072, link),
          "QSA staging cost applies only when QSA K/V is hosted");
    // The unstaged fetch follows the backend's figures: its measured rate (unmeasured: the link's), its tile.
    plan::LinkModel unmeasured;
    unmeasured.bytes_per_ms = link.bytes_per_ms;
    const double slow = plan::pass_width_cost(qsa, at128k[0], 131072, link),
                 at_link = plan::pass_width_cost(qsa, at128k[0], 131072, unmeasured);
    plan::JointShape wide_tile = qsa;
    wide_tile.qsa_tile_rows = 16;
    const double wide = plan::pass_width_cost(wide_tile, at128k[0], 131072, link);
    const double base = plan::pass_width_cost(qsa, {153, 256, false, false}, 131072, link);
    check(at_link < slow && std::fabs((slow - base) - 4 * (at_link - base)) < 1e-6 * slow,
          "an unmeasured QSA fetch is priced at the link's rate (a quarter of the measured fetch's time)");
    check(wide - base >= (slow - base) / 2 - 1e-6 * slow && wide - base < 0.55 * (slow - base),
          "a 16-row tile fetches about half as often as an 8-row one (a pass's last rows a tile of their own)");
    check(plan::pass_width_cost(qsa, at128k[1], 131072, link) ==
              plan::pass_width_cost(qsa, at128k[1], 131072, unmeasured),
          "staged passes copy at the link's rate, whatever the fetch measured");
  }
  {
    plan::JointShape qsa;
    qsa.qsa_layers = qsa.qsa_states = 1;
    qsa.qsa_keep = 62;
    qsa.qsa_group = 128;  // sink at 8064, reached only during the longest reference reply
    qsa.qsa_kv_bytes = 256;
    qsa.qsa_group_bytes = double(qsa.qsa_group) * qsa.qsa_kv_bytes;
    const double resident = plan::pass_width_cost(qsa, {0, 256, false, false}, 8192);
    const double hosted = plan::pass_width_cost(qsa, {0, 256, false, true}, 8192);
    const double staged = plan::pass_width_cost(qsa, {0, 256, true, true}, 8192);
    check(resident == 0 && hosted > 0 && staged == hosted,
          "width pricing charges hosted QSA for reply fetches even when the prompt ends before the sink");
  }
  // Compute curve: a per-row cost higher at narrow widths (like W4A4 prefill on sm_120) moves NVFP4 wider, from 512
  // to 1,024 rows; a zero-fixed linear curve adds the same time to every width (including partial last passes: 3,584 =
  // 3 x 1,024 + 512) and leaves the link-only pick alone.
  {
    const std::vector<plan::PassWidth> c{{105, 256}, {104, 512}, {102, 1024}};
    plan::LinkModel fast;
    fast.bytes_per_ms = 51e6;  // PCIe 5.0 x16
    std::vector<double> link_only;
    check(plan::cheapest_width(nvfp4(), c, 4096, &link_only, fast) == 1,
          "NVFP4 at 51 GB/s link-only: 512 rows (" + costs_text(link_only) + ")");

    plan::PassCompute nonlinear;
    nonlinear.set(256, 70.0);
    nonlinear.set(512, 100.0);
    nonlinear.set(1024, 150.0);
    std::vector<double> with_nl;
    const int pick_nl = plan::cheapest_width(nvfp4(), c, 4096, &with_nl, fast, &nonlinear);
    check(pick_nl == 2 && with_nl.size() == 3 && with_nl[2] < with_nl[1],
          "non-linear compute (higher per-row cost at narrow widths) moves pick wider to 1,024 (" +
              costs_text(with_nl) + ")");
    check(std::fabs(with_nl[2] - plan::pass_width_cost(nvfp4(), c[2], 4096, fast, &nonlinear)) < 1e-9,
          "pass_width_cost matches cheapest_width with compute");

    plan::PassCompute linear;
    linear.set(256, 25.6);   // 0.1 ms/row, zero fixed part
    linear.set(512, 51.2);
    linear.set(1024, 102.4);
    std::vector<double> with_lin;
    const int pick_lin = plan::cheapest_width(nvfp4(), c, 4096, &with_lin, fast, &linear);
    check(pick_lin == 1, "zero-fixed linear compute leaves link-only pick alone (" + costs_text(with_lin) + ")");
    for (size_t i = 0; i < c.size(); ++i)
      check(std::fabs((with_lin[i] - link_only[i]) - 358.4) < 1e-9,
            "zero-fixed linear compute adds identical time to width " + std::to_string(c[i].rows));
    // Same at default 16 GB/s link rate and on Flash-Next.
    check(plan::cheapest_width(nvfp4(), c, 4096, nullptr, {}, &linear) == 1,
          "zero-fixed linear compute at default link rate leaves NVFP4 pick alone");
    const std::vector<plan::PassWidth> fn{{168, 256}, {163, 512}, {159, 1024}};
    check(plan::cheapest_width(flash_next(), fn, 4096, nullptr, {}, &linear) == 2,
          "zero-fixed linear compute leaves Flash-Next pick alone");
    // Empty compute preserves link-only costs bit-for-bit.
    const plan::PassCompute empty;
    std::vector<double> with_empty;
    check(plan::cheapest_width(nvfp4(), c, 4096, &with_empty, fast, &empty) == 1 && with_empty == link_only,
          "empty PassCompute matches link-only costs");
    // Fully resident model: link-only ties at 0 ms, while non-linear compute favours the wider pass.
    check(plan::cheapest_width(nvfp4(), {{128, 256}, {128, 512}, {128, 1024}}, 4096, nullptr, fast, &nonlinear) == 2,
          "fully resident with non-linear compute picks the widest pass");
    // Piecewise-linear interpolation and extrapolation.
    check(std::fabs(nonlinear.at(768) - 125.0) < 1e-9 && std::fabs(nonlinear.at(2048) - 250.0) < 1e-9 &&
              nonlinear.at(0) == 0.0 && empty.at(512) == 0.0,
          "PassCompute piecewise-linear evaluation");
    // Negative-slope clamping symmetrically below points.front().rows and above points.back().rows.
    plan::PassCompute nonmono;
    nonmono.set(256, 100.0);
    nonmono.set(512, 90.0);
    check(std::fabs(nonmono.at(128) - 100.0) < 1e-9 && std::fabs(nonmono.at(1024) - 90.0) < 1e-9 &&
              std::fabs(nonmono.at(384) - 95.0) < 1e-9,
          "PassCompute clamps negative slope symmetrically at both ends");
  }
  return flyx::test::finish("pass_width_test");
}
