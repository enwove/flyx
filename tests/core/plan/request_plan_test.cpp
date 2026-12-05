// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's plan (core/plan/request_plan.h) on Inkling-2-Mini NVFP4's shape (joint_fit_test's): 128 experts a layer,
// eight a token, 48 MoE visits, 4.9 MB an expert a visit, a 2-bit copy of 576 B a position in each of 8 states,
// 16,896 B of exact K/V a position.  The plans are an RTX 5070 Ti's at 1M: the elastic fit's (105 experts, every
// copy in host memory, 4,096 positions, the switch at 1,022) and the joint fit's (67 experts, every copy on the GPU,
// 6,144 positions, the switch there).
#include <cmath>
#include <string>

#include "core/plan/joint_fit.h"
#include "core/plan/pass_width.h"
#include "core/plan/request_plan.h"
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

constexpr plan::PlanPoint kElastic{105, 4096, 8, 1022};
constexpr plan::PlanPoint kJoint{67, 6144, 0, 6144};

plan::RequestSpan span(int prompt, int output, int reused = 0) {
  plan::RequestSpan s;
  s.reused = reused;
  s.begin = prompt;
  s.end = prompt + output;
  s.chunk = 1024;
  return s;
}

bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const plan::JointShape shape = nvfp4();
  const plan::LinkModel link;  // the default rate

  {  // the joint fit prices its three lengths with the same rounds
    plan::JointRequest req;
    req.ctx = 1048576;
    double bytes[3];
    const double mean = plan::joint_bytes(shape, req, 67, 6144, 2, 6144, bytes);
    int lengths[3];
    plan::joint_lengths(req.ctx, lengths);
    const plan::PlanPoint p{67, 6144, 2, 6144};
    bool same = true;
    for (int i = 0; i < 3; ++i) same &= near(bytes[i], plan::round_link_bytes(shape, 1, p, lengths[i]));
    check(same && near(mean, (bytes[0] + bytes[1] + bytes[2]) / 3),
          "joint_bytes is round_link_bytes at the context's three lengths");
  }
  {  // a round: the copies scanned past the switch alone, the exact positions past the device's part before it
    const double below = plan::round_link_bytes(shape, 1, kElastic, 1000);
    const double past = plan::round_link_bytes(shape, 1, kElastic, 524288);
    const double cold = plan::round_link_bytes(shape, 1, {105, 1 << 30, 0, 1 << 30}, 524288);
    check(near(below, cold) && near(past - cold, 8.0 * 576 * 524288),
          "elastic at 1M: below the switch the cold experts alone; past it each hosted copy scanned whole");
    const double exact = plan::round_link_bytes(shape, 1, {105, 4096, 0, 1 << 30}, 10000);
    check(near(exact - cold, (10000.0 - 4096) * 16896), "exact attention reads the positions past the device's part");
  }
  {  // a reply of unknown length: a plan is a candidate only where no round of it, at any length, reads more
    const int begin = 1000, end = 1048576;
    check(!plan::decode_no_slower(shape, 1, kElastic, {80, 4096, 8, 1022}, begin, end) &&
              plan::decode_no_slower(shape, 1, kElastic, kElastic, begin, end) &&
              plan::decode_no_slower(shape, 1, kElastic, {110, 4096, 8, 1022}, begin, end),
          "fewer experts where they are: every round slower; the same or more experts: none");
    // Fewer exact positions on the device, the rest through a copy past 8,192: each end reads no more (below 2,048
    // neither reads a position; at 1M the copy is cheaper than exact attention), between them the positions 2,048 to
    // 4,096 are read over the link where the plan as it is has them on the device.
    const plan::PlanPoint exact{105, 4096, 0, 1 << 30}, through_copy{105, 2048, 1, 8192};
    check(plan::round_link_bytes(shape, 1, through_copy, begin) <= plan::round_link_bytes(shape, 1, exact, begin) &&
              plan::round_link_bytes(shape, 1, through_copy, end) < plan::round_link_bytes(shape, 1, exact, end) &&
              !plan::decode_no_slower(shape, 1, exact, through_copy, begin, end),
          "rounds slower between the ends alone: slower");
  }
  {  // QSA layers (qsa_bytes of kv_bytes): their positions past the device's part are not read whole each round, the
     // layout's cache reads (qsa_round) are, once the round is past the device's part
    plan::JointShape qsa = shape;
    qsa.qsa_bytes = 10000;
    const plan::PlanPoint at{105, 4096, 0, 1 << 30, 0, 3.0e6};
    const double cold = plan::round_link_bytes(qsa, 1, {105, 1 << 30, 0, 1 << 30}, 10000);
    check(near(plan::round_link_bytes(qsa, 1, at, 10000) - cold, (10000.0 - 4096) * (16896 - 10000) + 3.0e6),
          "QSA layers: the other K/V's positions past the device's part, and the cache's reads");
    check(near(plan::round_link_bytes(qsa, 1, at, 4000), cold), "... none while the round is within the device's part");
    qsa.qsa_bytes = qsa.kv_bytes;
    check(near(plan::round_link_bytes(qsa, 1, at, 10000) - cold, 3.0e6), "a model of QSA layers alone: the cache's");
  }
  {
    plan::JointShape qsa;
    qsa.qsa_states = 2;
    qsa.qsa_group = 128;
    qsa.qsa_keep = 3;
    qsa.qsa_kv_bytes = 128;
    constexpr int sink = 512;
    const plan::PlanPoint forced{0, 8192, 0, 8192, 256, 4096, 1024};
    check(plan::round_link_bytes(qsa, 1, forced, sink) == 0 &&
              plan::round_link_bytes(qsa, 1, forced, 1024) == 4096,
          "forced host QSA charges selected groups after its sink with full device positions");
    check(plan::prefill_link_bytes(qsa, 256, forced, 384, 640) == 128 * 1024,
          "unstaged host QSA prices only prompt rows past the sink");
    qsa.qsa_host = plan::JointShape::QsaHost::on;
    qsa.qsa_stage = true;
    auto staged = forced;
    staged.max_ctx = 8192;
    check(plan::prefill_link_bytes(qsa, 256, staged, 768, 1024) == (768 - sink) * 2 * 128 &&
              plan::prefill_link_bytes(qsa, 256, staged, 768, 776) == 8 * 1024,
          "staged QSA prices the old host prefix for a wide pass and selected groups for a short tail");
  }
  {  // prefill: a pass's cold experts (nearly all of them at 1,024 rows) and the exact host positions before its end
    check(plan::prefill_link_bytes(shape, 1024, kJoint, 5000, 5000) == 0, "no prompt rows: no bytes");
    const double one = plan::prefill_link_bytes(shape, 1024, kJoint, 0, 1024);
    const double two = plan::prefill_link_bytes(shape, 1024, kJoint, 0, 2048);
    check(near(two, 2 * one) && one > 61 * 48 * 4.9e6 * 0.99,
          "two passes below the device's part: twice one pass's cold experts, nearly every one of them");
    const double small = plan::prefill_link_bytes(shape, 256, kJoint, 0, 2048);
    check(small > 3.9 * two, "passes of 256 rows read the cold experts four times as often");
    const double host = plan::prefill_link_bytes(shape, 1024, {67, 0, 0, 0}, 0, 2048);
    check(near(host - two, (1024.0 + 2048.0) * 16896), "each pass reads the exact positions before its end");
  }
  {  // a short request (2,884 prompt tokens, 256 out) runs faster on the elastic plan; a long document's decode on the
     // joint plan, where the elastic plan's passes read fewer cold experts
    const auto s = span(2884, 256);
    const auto e = plan::request_cost(shape, kElastic, s, link), j = plan::request_cost(shape, kJoint, s, link);
    check(e.prefill_ms < j.prefill_ms && e.decode_ms < j.decode_ms,
          "a short request: both its prefill and its decode faster on the elastic plan");
    const auto l = span(524288, 4096);
    const auto le = plan::request_cost(shape, kElastic, l, link), lj = plan::request_cost(shape, kJoint, l, link);
    check(lj.decode_ms < le.decode_ms / 3, "a long document's decode: under a third of the time on the joint plan");
    std::printf("       512K + 4,096: elastic %.0f + %.0f s, joint %.0f + %.0f s (prefill + decode, 16 GB/s)\n",
                le.prefill_ms / 1e3, le.decode_ms / 1e3, lj.prefill_ms / 1e3, lj.decode_ms / 1e3);
    const auto reused = span(524400, 256, 524288);
    check(plan::request_cost(shape, kJoint, reused, link).prefill_ms < lj.prefill_ms / 400,
          "a follow-up on a reused document prefills its new rows alone: one pass");
    plan::LinkModel skewed = link;
    skewed.cold_cost = 0.25;
    const auto sj = plan::request_cost(shape, kJoint, s, skewed);
    check(sj.prefill_ms == j.prefill_ms && sj.decode_ms < j.decode_ms / 3,
          "routes that favour the resident experts: fewer cold reads a round, the passes' alike");
  }
  {  // the rounds' costs fitted to measured rounds: x8 (PCIe 5.0 x8), NVFP4 beside DSpark, priced at 16 GB/s
    const plan::RoundFit none = plan::fit_rounds(nullptr, 0);
    check(none.cold == 1 && none.other == 1 && none.compute_ms == 0, "no samples: the reads as priced");
    // 84 experts at 3K: 50 ms against 147 ms of cold reads; 54 at 524K: 95 ms against 247 + 19; 86 at 524K: 121 ms
    // against 140 + 151 (the copies' scans).
    const plan::RoundSample x8[] = {{50, 147, 1}, {95, 247.5, 19}, {121, 140.5, 151}};
    const plan::RoundFit f = plan::fit_rounds(x8, 3);
    check(f.cold > 0.15 && f.cold < 0.45 && f.other > 0.3 && f.other < 0.8,
          "x8: the cold reads and the copies' scans both cheaper than 16 GB/s prices them (cold " +
              std::to_string(f.cold) + ", other " + std::to_string(f.other) + ", compute " + std::to_string(f.compute_ms) +
              " ms)");
    // One sample past the switch: its scans' cost, the cold reads' near their price.  Never the cold cost at its floor
    // because 16 GB/s overprices the scans (the remainder below 0 the previous fit made of it).
    const plan::RoundSample far[] = {{118, 21, 151}};
    const plan::RoundFit g = plan::fit_rounds(far, 1);
    check(g.cold > 0.5 && g.other < 1, "one round past the switch: the scans cheaper, the cold reads near their price (cold " +
                                           std::to_string(g.cold) + ", other " + std::to_string(g.other) + ")");
    // a few experts resident, a round's scattered cold reads under the link's rate (Q2_K_XL with 8 GB free: about 6x)
    const plan::RoundSample slow[] = {{120, 20, 0}, {240, 40, 0}, {180, 30, 0}};
    const plan::RoundFit h = plan::fit_rounds(slow, 3);
    check(h.cold > 4 && h.cold <= 6.01, "cold reads at a sixth of the link's rate: about 6 (" + std::to_string(h.cold) + ")");
    const plan::RoundSample wild[] = {{1e6, 1, 0}, {2e6, 2, 0}};
    check(plan::fit_rounds(wild, 2).cold == plan::kColdMost, "bounded above");
    // Rounds at one split read the same priced bytes: their remainder cannot be told from compute, so the reads keep
    // their prices (Inkling-2-Mini NVFP4 at 4K: 9.0 ms rounds beside 1.2 ms of priced cold reads, the backend's reads
    // in place within 8% of the copy rate; the ridges made 3.2x of it).
    const plan::RoundSample one_split[] = {{9.01, 1.22, 0}, {8.52, 1.22, 0}, {8.81, 1.22, 0}};
    for (int n : {1, 3}) {
      const plan::RoundFit o = plan::fit_rounds(one_split, n);
      check(o.cold == 1 && o.other == 1 && o.compute_ms > 7.2 && o.compute_ms < 7.8,
            "rounds at one split (" + std::to_string(n) + "): the reads at their price, the rest compute (cold " +
                std::to_string(o.cold) + ", compute " + std::to_string(o.compute_ms) + " ms)");
    }
    // ... and rounds at a second split teach it, as before: the reads twice their price.
    const plan::RoundSample two_splits[] = {{9.0, 1.0, 0}, {11.0, 2.0, 0}, {9.1, 1.0, 0}, {10.9, 2.0, 0}};
    const plan::RoundFit t = plan::fit_rounds(two_splits, 4);
    check(t.cold > 1.3, "rounds at two splits teach the cold cost (" + std::to_string(t.cold) + ")");
    // with the cost fitted, fewer experts cost a 4K request's decode six times what the bytes alone say
    plan::LinkModel costly = link;
    costly.cold_cost = 6;
    const double priced = plan::request_cost(shape, kJoint, span(3757, 512), link).decode_ms -
                          plan::request_cost(shape, kElastic, span(3757, 512), link).decode_ms;
    const double fitted = plan::request_cost(shape, kJoint, span(3757, 512), costly).decode_ms -
                          plan::request_cost(shape, kElastic, span(3757, 512), costly).decode_ms;
    check(priced > 0 && std::fabs(fitted / priced - 6) < 0.25,  // the hosted copies' scans are not cold reads
          "a cold cost of 6: the decode 67 experts lose against 105 six times the bytes' (" +
              std::to_string(fitted / priced) + ")");
  }
  {  // the switch rule
    plan::SwitchPolicy policy;
    const uint64_t pages = uint64_t(38) * 123 * 1000 * 1000;  // 38 experts a layer, 4.68 GB
    const auto longer = plan::judge_switch(shape, kElastic, kJoint, span(524288, 4096), pages, 0, link, policy, false);
    check(longer.go, "a long document with a long answer: to the joint plan (" + longer.why + ")");
    // Back to the elastic plan for a short request: as the recent requests say.  After short ones it pays; after long
    // documents (each gaining on the joint plan) it does not.
    const plan::RequestSpan shorts[] = {span(2884, 256), span(3100, 300), span(2500, 200)};
    const plan::RequestSpan longs[] = {span(524288, 4096), span(2884, 256), span(524288, 4096)};
    const double after_shorts = plan::expected_gain(shape, kJoint, kElastic, shorts, 3, link, policy.ewma);
    const double after_longs = plan::expected_gain(shape, kJoint, kElastic, longs, 3, link, policy.ewma);
    check(after_shorts > 0 && after_longs < 0, "a request like the recent ones gains on the elastic plan after short "
                                               "ones, loses after long documents");
    const auto back = plan::judge_switch(shape, kJoint, kElastic, span(2884, 256), pages, after_shorts, link, policy,
                                         false);
    const auto stay = plan::judge_switch(shape, kJoint, kElastic, span(2884, 256), pages, after_longs, link, policy,
                                         false);
    check(back.go && !stay.go, "a short request goes back after short ones (" + back.why + "), not between long "
                               "documents (" + stay.why + ")");
    const auto follow_up = plan::judge_switch(shape, kJoint, kElastic, span(524400, 256, 524288), pages, after_shorts,
                                              link, policy, false);
    check(!follow_up.go, "a document's follow-up stays on the joint plan (" + follow_up.why + ")");
    // A follow-up on the elastic plan after a fresh document: the document's own prefill would lose much on the joint
    // plan, but a request like it moves back at its boundary, for a switch's time: each later one loses that at most.
    const plan::RequestSpan doc_then_shorts[] = {span(524288, 256), span(2884, 256), span(2884, 256)};
    const double uncapped = plan::expected_gain(shape, kElastic, kJoint, doc_then_shorts, 3, link, policy.ewma);
    const double back_ms = plan::switch_ms(pages, link, plan::PageWay::shrink);
    const double capped = plan::expected_gain(shape, kElastic, kJoint, doc_then_shorts, 3, link, policy.ewma, back_ms);
    check(uncapped < -10 * back_ms && capped >= -back_ms && capped < 0,
          "later requests' losses capped at the switch back (" + std::to_string(uncapped) + " ms uncapped, " +
              std::to_string(capped) + " ms capped)");
    {  // A move that took longer than its price scales the next ones' (LinkModel::switch_scale, the most measured).
      plan::LinkModel scaled = link;
      scaled.switch_scale = 2.8;
      check(std::abs(plan::switch_ms(pages, scaled, plan::PageWay::shrink) -
                     2.8 * plan::switch_ms(pages, link, plan::PageWay::shrink)) < 1e-6 &&
                plan::switch_ms(pages, link, plan::PageWay::shrink) == back_ms,
            "a move's price scaled by the most a move took against it");
    }
    plan::LinkModel measured = link;  // a switch's remaps as measured on the mapped path: 1.5 s besides its copies
    measured.grow.fixed_ms = 1500;
    const auto fewer = plan::judge_switch(shape, kJoint, kElastic, span(2884, 16), pages, 0, measured, policy, false);
    check(!fewer.go && fewer.gain_ms > 0,
          "a 16-token reply alone does not pay for a 1.8 s switch (" + fewer.why + ")");
    // the margin: just above 3x the switch's time over the horizon goes, just below it does not; a reversal needs twice
    // that.  A later request is taken to gain half what this one does (a move first repays itself here), so the
    // horizon's boundary lies at a switch below this request's own gain.
    plan::LinkModel exact = link;
    exact.grow.fixed_ms = 0;
    const double later = back.gain_ms / 2;
    const double over = back.gain_ms + (policy.horizon - 1) * later;
    const uint64_t at_margin = uint64_t(over / policy.cost_factor * plan::kDefaultLinkBytesPerMs);
    auto judge = [&](uint64_t bytes, bool reverses, const plan::SwitchPolicy& p) {
      return plan::judge_switch(shape, kJoint, kElastic, span(2884, 256), bytes, later, exact, p, reverses);
    };
    check(judge(at_margin - at_margin / 100, false, policy).go && !judge(at_margin + at_margin / 100, false, policy).go,
          "the gain over the horizon against 3x the switch's time decides");
    check(!judge(at_margin * 2 / 3, true, policy).go && judge(at_margin * 2 / 5, true, policy).go,
          "a switch back soon after another needs twice the margin");
    plan::SwitchPolicy guarded = policy;
    guarded.ttft_guard = 0.05;
    const auto g = judge(at_margin / 4, false, guarded);
    check(!g.go, "the TTFT guard: no switch longer than 5% of the request's prefill (" + g.why + ")");
    check(!plan::judge_switch(shape, kElastic, kElastic, span(2884, 256), 0, 0, exact, policy, false).go,
          "the same plan: nothing to gain");
    // A move's price: its pages at the rate and fixed time scaled by the most a move took against them; its state out
    // and back at the state's own rate, which the scale leaves alone (a long state's legs are not a page's overrun).
    {
      plan::LinkModel m = link;
      m.grow = {4e6, 50};    // 4 GB/s
      m.shrink = {8e6, 25};  // another way's price: what a grow costs is the grow's
      m.state_bytes_per_ms = 1e6;   // 1 GB/s out and back
      const uint64_t gb = 1000000000ull;
      const double plain = plan::switch_ms(gb, m, plan::PageWay::grow), with_state = plan::switch_ms(gb, m, plan::PageWay::grow, 2 * gb);
      m.switch_scale = 4;
      const double scaled = plan::switch_ms(gb, m, plan::PageWay::grow), scaled_state = plan::switch_ms(gb, m, plan::PageWay::grow, 2 * gb);
      check(std::abs(plain - 300) < 1e-6 && std::abs(with_state - plain - 4000) < 1e-6 &&
                std::abs(scaled - 1200) < 1e-6 && std::abs(scaled_state - scaled - 4000) < 1e-6,
            "a move's price: pages scaled by the worst overrun, the state at its own rate (" +
                std::to_string(plain) + ", " + std::to_string(with_state) + ", " + std::to_string(scaled) + ", " +
                std::to_string(scaled_state) + " ms)");
      m.switch_scale = 1;
      m.relayout_ms = 100;  // the rest of a move, unscaled, beside the pages and the state
      check(std::abs(plan::switch_ms(gb, m, plan::PageWay::grow) - 400) < 1e-6 && std::abs(plan::switch_ms(0, m, plan::PageWay::grow) - 150) < 1e-6,
            "a move's relayout time added once, unscaled (" + std::to_string(plan::switch_ms(gb, m, plan::PageWay::grow)) + " ms)");
      m.relayout_ms = 0;
      const auto light = plan::judge_switch(shape, kJoint, kElastic, span(2884, 256), gb / 100, after_shorts, m,
                                            policy, false);
      const auto heavy = plan::judge_switch(shape, kJoint, kElastic, span(2884, 256), gb / 100, after_shorts, m,
                                            policy, false, 20 * gb);
      check(heavy.cost_ms > light.cost_ms + 39000 && !heavy.go,
            "the judge prices the state's legs: a 20 GB state's move does not pay for a short request (" + heavy.why +
                ")");
    }
    const auto again = plan::judge_switch(shape, kElastic, kJoint, span(524288, 4096), pages, 0, link, policy, false);
    check(again.go == longer.go && again.gain_ms == longer.gain_ms && again.why == longer.why,
          "equal inputs, the same verdict");
  }
  {  // The prefill passes' width (PlanPoint::rows): a pass reads every cold expert once, so a prompt's new rows
     // prefill in fewer passes, each a little more cold, on fewer experts at a wider width (an RTX 5070 Ti at 32K:
     // 105 experts in 256-row passes against 100 in 1,024-row ones).  Only the rows the session does not hold are
     // priced: a conversation's follow-up whose new part is one pass stays on the most experts.
    const plan::PlanPoint narrow{105, 32768, 0, 32768, 256}, wide{100, 32768, 0, 32768, 1024};
    plan::RequestSpan s = span(30000, 512);
    s.chunk = 4096;  // the plans' own rows, not the span's
    const auto fresh_n = plan::request_cost(shape, narrow, s, link), fresh_w = plan::request_cost(shape, wide, s, link);
    check(fresh_w.prefill_ms < fresh_n.prefill_ms / 3 && fresh_w.decode_ms > fresh_n.decode_ms &&
              fresh_w.total() < fresh_n.total(),
          "a fresh 30K-token prompt: 100 experts in 1,024-row passes beat 105 in 256-row ones (" +
              std::to_string(int(fresh_w.total())) + " against " + std::to_string(int(fresh_n.total())) + " ms)");
    const plan::RequestSpan follow = span(31500, 512, 30000);  // 1,500 new tokens on 30,000 held
    const auto follow_n = plan::request_cost(shape, narrow, follow, link);
    const auto follow_w = plan::request_cost(shape, wide, follow, link);
    check(follow_n.total() < follow_w.total(),
          "a follow-up of 1,500 new tokens on 30,000 held: the most experts in narrow passes (" +
              std::to_string(int(follow_n.total())) + " against " + std::to_string(int(follow_w.total())) + " ms)");
    const auto same = plan::request_cost(shape, plan::PlanPoint{105, 32768, 0, 32768, 0}, span(30000, 512), link);
    check(near(same.prefill_ms, plan::request_cost(shape, plan::PlanPoint{105, 32768, 0, 32768, 1024},
                                                   span(30000, 512), link).prefill_ms),
          "a plan without its own rows takes the span's");
    // A pass's own time (LinkModel::pass_ms, measured at load): 118 passes of 256 rows against 30 of 1,024.
    plan::LinkModel passes = link;
    passes.pass_ms = 40;
    const double extra_n = plan::request_cost(shape, narrow, s, passes).prefill_ms - fresh_n.prefill_ms;
    const double extra_w = plan::request_cost(shape, wide, s, passes).prefill_ms - fresh_w.prefill_ms;
    check(near(extra_n, 118 * 40.0) && near(extra_w, 30 * 40.0),
          "each prefill pass adds its own time: " + std::to_string(int(extra_n)) + " and " + std::to_string(int(extra_w)) +
              " ms");
  }
  {  // The backend's routing profile (JointShape::cold_touched): the cold experts that many rows route to at each split.
     // The coldest experts take a small share of a skewed profile's routes, so ten fewer of 128 cost a round little
     // where uniform routing counts them at their number's share, and a 256-row pass reads only some of them; between
     // the counts of rows read, on a line in log rows; never more than uniform routing's every cold expert.
    plan::JointShape skewed = shape;
    for (int r = 1; r <= 4096; r *= 2) {
      std::vector<double> t(129, 0.0);
      for (int n = 0; n <= 128; ++n)  // expert k of a layer takes 2^-(k/16) of its routes (normalized), 48 visits
        for (int k = n; k < 128; ++k) {
          double sum = 0;
          for (int j = 0; j < 128; ++j) sum += std::pow(2.0, -double(j) / 16.0);
          const double taken = std::min(1.0, 8 * std::pow(2.0, -double(k) / 16.0) / sum);
          t[size_t(n)] += 48 * (1.0 - std::pow(1.0 - taken, double(r)));
        }
      skewed.cold_rows.push_back(r);
      skewed.cold_touched.push_back(std::move(t));
    }
    const double uniform_105 = plan::round_cold_bytes(shape, 1, 105), uniform_115 = plan::round_cold_bytes(shape, 1, 115);
    const double measured_105 = plan::round_cold_bytes(skewed, 1, 105);
    const double measured_115 = plan::round_cold_bytes(skewed, 1, 115);
    check(near(measured_105, skewed.cold_touched[0][105] * shape.expert_bytes) &&
              measured_105 - measured_115 < (uniform_105 - uniform_115) / 4,
          "ten fewer experts of a skewed profile: a fraction of uniform routing's cold reads (" +
              std::to_string(int((measured_105 - measured_115) / 1e6)) + " against " +
              std::to_string(int((uniform_105 - uniform_115) / 1e6)) + " MB a token)");
    const double at3 = plan::round_cold_bytes(skewed, 3, 105);
    check(at3 > plan::round_cold_bytes(skewed, 2, 105) && at3 < plan::round_cold_bytes(skewed, 4, 105) &&
              plan::round_cold_bytes(skewed, 4, 105) <= plan::round_cold_bytes(shape, 4, 105) &&
              plan::round_cold_bytes(skewed, 9000, 0) <= plan::round_cold_bytes(shape, 9000, 0),
          "between two counts of rows read, between their reads; never more than uniform routing's");
    const plan::RequestSpan s = span(30000, 512);
    const plan::PlanPoint p{105, 32768, 0, 32768, 256};
    check(plan::request_cost(skewed, p, s, link).prefill_ms < plan::request_cost(shape, p, s, link).prefill_ms &&
              plan::request_cost(skewed, p, s, link).decode_ms < plan::request_cost(shape, p, s, link).decode_ms,
          "the profile prices prefill passes and decode rounds alike (a 256-row pass reads only some cold experts)");
  }
  {  // A prompt's passes priced by their rows (Qwen4-35B-A3B UD-IQ4_XS at 32K on an RTX 5070 Ti: 256 experts a layer,
     // 40 visits, 1.87 MB an expert; 170 experts resident at 1,024-row passes against 142 at 4,096, 57.8 GB/s).  Link
     // bytes alone make widening look 3x faster, since each pass reads nearly every cold expert; the rows' own compute
     // does not fall with wider passes, so a flat per-row curve leaves only the cold reads' saving (a 1.2-1.3x prompt).
     const plan::JointShape qwen4 = [] {
       plan::JointShape s;
       s.moe_visits = 40;
       s.topk = 8;
       s.experts = 256;
       s.expert_bytes = 1.87e6;
       return s;
     }();
     plan::LinkModel fast;
     fast.bytes_per_ms = 57.8e6;  // PCIe 5.0 x16
     const plan::PlanPoint narrow{170, 32768, 0, 32768, 1024}, wide{142, 32768, 0, 32768, 4096};
     const plan::RequestSpan s = span(32768, 16);  // one 32K prompt: the reply's few tokens
     const auto link_n = plan::request_cost(qwen4, narrow, s, fast);
     const auto link_w = plan::request_cost(qwen4, wide, s, fast);
     check(link_w.prefill_ms < link_n.prefill_ms / 2.5,
           "the link's reads alone price 4,096-row passes " + std::to_string(link_n.prefill_ms / link_w.prefill_ms) +
               "x faster than 1,024-row ones");
     plan::PassCompute flat;  // 0.19 ms a row at every width: the rows' work is the same however wide the passes
     flat.set(1024, 0.19 * 1024);
     flat.set(4096, 0.19 * 4096);
     plan::LinkModel with_flat = fast;
     with_flat.compute = &flat;
     const auto flat_n = plan::request_cost(qwen4, narrow, s, with_flat);
     const auto flat_w = plan::request_cost(qwen4, wide, s, with_flat);
     check(flat_w.prefill_ms > flat_n.prefill_ms / 1.5 && flat_w.prefill_ms < flat_n.prefill_ms / 1.2 &&
               near(flat_n.prefill_ms - flat_w.prefill_ms, link_n.prefill_ms - link_w.prefill_ms),
           "a flat per-row curve must not predict a 2.9x gain from widening: only the cold reads' " +
               std::to_string(int(link_n.prefill_ms - link_w.prefill_ms)) + " ms of " +
               std::to_string(int(flat_n.prefill_ms)) + " ms (" + std::to_string(flat_n.prefill_ms / flat_w.prefill_ms) +
               "x) remain");
     // The measured curve: 164 ms a 1,024-row pass and 761 ms a 4,096-row one (the 4K and 32K cells), less their cold
     // reads.  The wider plan's rows cost more (190 against 164 us a row), so a 32K prompt's 8 passes save 1.54 s of
     // 8.81 s, a 1.21x gain: the 1.18x the owner measured, not the 2.9x the link bytes alone said.
     plan::PassCompute measured;
     measured.set(1024, 164.0);
     measured.set(4096, 761.0);
     plan::LinkModel with_measured = fast;
     with_measured.compute = &measured;
     const auto measured_n = plan::request_cost(qwen4, narrow, s, with_measured);
     const auto measured_w = plan::request_cost(qwen4, wide, s, with_measured);
     const double ratio = measured_n.prefill_ms / measured_w.prefill_ms;
     check(ratio > 1.15 && ratio < 1.30 && measured_n.prefill_ms - measured_w.prefill_ms > 1400 &&
               measured_n.prefill_ms - measured_w.prefill_ms < 1700,
           "the measured rows' compute prices the 32K widening at " + std::to_string(ratio) + "x (" +
               std::to_string(int(measured_n.prefill_ms - measured_w.prefill_ms)) + " ms of " +
               std::to_string(int(measured_n.prefill_ms)) + " ms), as the machine measured");
     // The switch: the move's pages priced by pages_ms in judge_switch.  A move that saves less than its pages cost is
     // not chosen, even with requests like this one expected to gain the same after it; one that saves more is.
     plan::SwitchPolicy policy;
     plan::LinkModel dear = with_measured;
     dear.shrink = {1e6, 0};  // 1 GB/s of pages: the way a shrink moves them
     const double gain = measured_n.total() - measured_w.total();
     const uint64_t over = uint64_t((gain + 200.0) * dear.shrink.bytes_per_ms);  // the pages cost gain + 200 ms
     const auto refused = plan::judge_switch(qwen4, narrow, wide, s, over, gain, dear, policy, false);
     check(!refused.go && refused.gain_ms > 0 && refused.cost_ms > refused.gain_ms &&
               refused.why.find("under the switch's") != std::string::npos,
           "a move whose gain is below its switch cost must not be chosen (" + refused.why + ")");
     const uint64_t under = uint64_t((gain - 200.0) * dear.shrink.bytes_per_ms);
     check(plan::judge_switch(qwen4, narrow, wide, s, under, gain, dear, policy, false).go,
           "a move whose gain repays its pages over the horizon is chosen");
  }
  return flyx::test::finish("request_plan_test");
}
