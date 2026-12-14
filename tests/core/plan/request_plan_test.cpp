// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's link time on a plan (core/plan/request_plan.h) on Inkling-2-Mini NVFP4's shape (joint_fit_test's): 128 experts a layer,
// eight a token, 48 MoE visits, 4.9 MB an expert a visit, a 2-bit copy of 576 B a position in each of 8 states,
// 16,896 B of exact K/V a position.  The plans are an RTX 5070 Ti's at 1M: the elastic fit's (105 experts, every
// copy in host memory, 4,096 positions, the switch at 1,022) and the joint fit's (67 experts, every copy on the GPU,
// 6,144 positions, the switch there).
#include <cmath>
#include <string>

#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

plan::MemorySizeCalculator nvfp4() {
  plan::MemorySizeCalculator s;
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
  const plan::MemorySizeCalculator shape = nvfp4();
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
  {  // Fewer exact positions on the device, the rest through a copy past 8,192: each end reads no more (below 2,048
     // neither reads a position; at 1M the copy is cheaper than exact attention).
    const int begin = 1000, end = 1048576;
    const plan::PlanPoint exact{105, 4096, 0, 1 << 30}, through_copy{105, 2048, 1, 8192};
    check(plan::round_link_bytes(shape, 1, through_copy, begin) <= plan::round_link_bytes(shape, 1, exact, begin) &&
              plan::round_link_bytes(shape, 1, through_copy, end) < plan::round_link_bytes(shape, 1, exact, end),
          "a copy past the switch: no more at either end");
  }
  {  // QSA layers (qsa_bytes of kv_bytes): their positions past the device's part are not read whole each round, the
     // layout's cache reads (qsa_round) are, once the round is past the device's part
    plan::MemorySizeCalculator qsa = shape;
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
    plan::MemorySizeCalculator qsa;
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
    qsa.qsa_host = plan::MemorySizeCalculator::QsaHost::on;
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
  {  // a measured cold cost (LinkModel::cold_cost):
    // fewer experts cost a 4K request's decode six times what the bytes alone say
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
  {  // The backend's routing profile (MemorySizeCalculator::cold_touched): the cold experts that many rows route to at each split.
     // The coldest experts take a small share of a skewed profile's routes, so ten fewer of 128 cost a round little
     // where uniform routing counts them at their number's share, and a 256-row pass reads only some of them; between
     // the counts of rows read, on a line in log rows; never more than uniform routing's every cold expert.
    plan::MemorySizeCalculator skewed = shape;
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
  return flyx::test::finish("request_plan_test");
}
