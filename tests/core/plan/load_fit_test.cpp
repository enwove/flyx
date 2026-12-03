// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's cost fit (core/plan/load_fit.h) on Inkling-2-Mini NVFP4's shape (request_plan_test's): 128 experts a
// layer, eight a token, 48 MoE visits, 4.9 MB an expert a visit, a 2-bit copy of 576 B a position in each of 8 states,
// 16,896 B of exact K/V a position; a routing profile whose experts take falling shares (the placement keeps the most
// routed on the device); the link at 27 GB/s, the CPU's dots at 54 GB/s; a plain round of 10 ms measured at 64
// positions.  The loads are an RTX 5070 Ti's at 262,144 tokens: the experts-first fit's (110 experts, 256-row passes,
// 7 copies in host memory, 2,048 positions on the GPU, the switch at 703) against splits that keep every copy on the
// GPU; a round's attention as measured there (exact cheaper to 16K, the copy past it).
#include <climits>
#include <cmath>
#include <vector>

#include "core/plan/load_fit.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// Expected distinct cold experts `rows` rows route to over the 48 visits at n experts a layer, the shares falling as
// 1 / (k + 1) (each row takes an expert as often as top_k times its share).
std::vector<double> touched(int rows) {
  constexpr int kExperts = 128, kTopK = 8, kVisits = 48;
  std::vector<double> share(kExperts);
  double total = 0;
  for (int k = 0; k < kExperts; ++k) total += share[size_t(k)] = 1.0 / (k + 1);
  std::vector<double> tail(kExperts + 1, 0.0);
  for (int k = kExperts; k-- > 0;) {
    const double taken = std::min(1.0, kTopK * share[size_t(k)] / total);
    tail[size_t(k)] = tail[size_t(k) + 1] + (rows == 1 ? taken : 1.0 - std::pow(1.0 - taken, rows));
  }
  for (double& t : tail) t *= kVisits;
  return tail;
}

plan::JointShape nvfp4() {
  plan::JointShape s;
  s.moe_visits = 48;
  s.topk = 8;
  s.experts = 128;
  s.expert_bytes = 4.9e6;
  s.copy_bytes = 576;
  s.states = 8;
  s.kv_bytes = 16896;
  for (int r = 1; r <= 4096; r *= 2) {
    s.cold_rows.push_back(r);
    s.cold_touched.push_back(touched(r));
  }
  return s;
}

plan::LinkModel link() {
  plan::LinkModel l;
  l.bytes_per_ms = 27e6;
  l.cold_cost = 27.0 / 54.0;  // a cold byte decoded at the CPU's 54 GB/s, priced as the link's
  l.pass_ms = 40;
  return l;
}

plan::LoadFitCandidate at(int experts, int positions, int hosted, int switch_at, int rows) {
  plan::LoadFitCandidate c;
  c.point = plan::PlanPoint{experts, positions, hosted, switch_at, rows};
  c.fits = true;
  return c;
}

// A round's attention as measured: the copy 1.5 ms dearer than exact at a short context, cheaper from 16K on.
plan::AttentionCost measured() {
  plan::AttentionCost a;
  a.depths = {64, 4096, 16384, 65536};
  a.exact_ms = {0.5, 2.0, 6.0, 22.0};
  a.strata_ms = {2.0, 3.6, 5.0, 9.0};
  return a;
}

}  // namespace

int main() {
  check(plan::LoadFitGuard{}.long_weight == 0.1, "cost_fit_long defaults to the documented long-request weight");
  flyx::test::print_passes = true;
  const plan::JointShape shape = nvfp4();
  plan::LoadFitGuard guard;
  guard.round_ms = 10;  // a plain round at a short context, measured at load
  guard.round_at = 64;
  plan::LoadFitGuard loose = guard;  // the guard out of the way: the prices and the prior alone choose
  loose.decode = loose.ttft = 10;

  {  // the attention's prices: on its lines, past them along the last, a request's rounds summed by the switch
    const plan::AttentionCost a = measured();
    check(a.priced() && !plan::AttentionCost{}.priced(), "two depths or more price the attention");
    check(std::fabs(a.at(4096, false) - 2.0) < 1e-9 && std::fabs(a.at(10240, true) - 4.3) < 1e-9 &&
              std::fabs(a.at(114688, false) - 38.0) < 1e-9,
          "measured depths, between them on the line, past them along the last segment");
    check(std::fabs(a.rounds(4096, 4097, 0) - 3.6) < 1e-9 && std::fabs(a.rounds(4096, 4097, 8192) - 2.0) < 1e-9,
          "a round at the switch or past it reads the copy, one below it exactly");
    const double split = a.rounds(2048, 8192, 4096), whole = a.rounds(2048, 4096, 4096) + a.rounds(4096, 8192, 4096);
    check(std::fabs(split - whole) < 1e-6 && a.rounds(2048, 8192, 4096) < a.rounds(2048, 8192, 0),
          "the rounds split at the switch, exact below it cheaper at a short context");
    check(a.copy_pays_from() == 16384, "the copy pays from the first depth it is faster at and stays faster past");
  }
  {  // 262,144 tokens: copies on the GPU and 1,024-row passes beat the experts-first fit
    const std::vector<plan::LoadFitCandidate> c{at(110, 2048, 7, 703, 256), at(104, 2048, 2, 703, 256),
                                                at(102, 4096, 0, 703, 1024), at(100, 12288, 0, 703, 1024),
                                                at(94, 57344, 0, 703, 2048), at(94, 57344, 0, 703, 4096)};
    std::vector<plan::LoadFitPriced> p;
    plan::LoadFitGuard chat = loose;
    chat.long_weight = 0;  // the chat alone
    const int pick = plan::choose_load_fit(shape, link(), c, 0, 262144, chat, &p);
    check(pick == 2, "a chat alone takes the most experts whose session hosts no copy, in 1,024-row passes");
    check(p[0].full.total() > 2 * p[2].full.total(), "the full request runs much faster there");
    check(p[2].chat_ms_per_token < p[0].chat_ms_per_token, "a chat decodes faster too at the profile's routes");
    check(p[2].fresh_prefill_ms < p[0].fresh_prefill_ms && p[2].turns_prefill_ms < p[0].turns_prefill_ms,
          "a chat's prompts in fewer, wider passes are faster");
    check(p[1].full.total() > p[0].full.total(), "fewer experts at the same narrow passes stage more each pass");
    check(p[5].full.total() < p[2].full.total(), "fewer experts in 4,096-row passes run the full request faster");
    check(p[2].chat_uniform - p[0].chat_uniform > p[2].chat_ms_per_token - p[0].chat_ms_per_token,
          "uniform routing prices the experts given up dearer than the profile does");
    const int weighed = plan::choose_load_fit(shape, link(), c, 0, 262144, loose);
    check(weighed >= 4 && c[size_t(weighed)].point.rows >= 2048, "the prior's long request takes wider passes");
    std::vector<plan::LoadFitPriced> q;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &q) == 0 && !q[2].guarded,
          "the owner's bar at uniform routing's cold reads: no split eight experts off at the same switch");
  }
  {  // the guard's routes: one expert fewer is within 1% at the profile's routes, not at uniform routing's
    const std::vector<plan::LoadFitCandidate> c{at(110, 4096, 0, 703, 1024), at(109, 4096, 0, 703, 1024)};
    std::vector<plan::LoadFitPriced> p;
    plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &p);
    // A round of 10 ms: 1% is 0.1 ms.  The profile's routes: 0.64 pairs more a round (0.06 ms); uniform's: 3 (0.27).
    check(p[1].first_ms_per_token - p[0].first_ms_per_token < 0.08 &&
              p[1].first_uniform - p[0].first_uniform > 0.2 && !p[1].guarded,
          "a split the profile admits, uniform routing does not: the user's text need not route as the profile");
  }
  {  // the moved switch (cost_switch): exact attention to the device's part pays for experts a chat would miss
    const plan::AttentionCost a = measured();
    const std::vector<plan::LoadFitCandidate> c{at(110, 0, 8, 392, 256), at(104, 16384, 0, 16384, 1024),
                                                at(104, 16384, 0, 392, 1024), at(96, 32768, 0, 32768, 2048)};
    std::vector<plan::LoadFitPriced> p;
    const int pick = plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &p, a);
    check(p[1].first_ms_per_token < p[2].first_ms_per_token, "the same split reads a short request faster exactly");
    check(p[1].guarded && !p[3].guarded, "six experts off pass the bar with the switch at the device's part, 14 do not");
    check(pick == 1 && p[1].full.total() < p[0].full.total() / 2,
          "the load takes them: the long request runs at less than half the time");
    std::vector<plan::LoadFitPriced> u;
    plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &u);
    check(u[1].first_ms_per_token == u[2].first_ms_per_token, "unmeasured attention: the switch moves no price");
  }
  {  // a drafter's verify rounds: eight rows a round touch more cold experts, the same split no longer passes
    const plan::AttentionCost a = measured();
    const std::vector<plan::LoadFitCandidate> c{at(110, 0, 8, 392, 256), at(104, 16384, 0, 16384, 1024)};
    plan::LoadFitGuard wide = guard;
    wide.round_rows = 8;
    std::vector<plan::LoadFitPriced> one, eight;
    plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &one, a);
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, wide, &eight, a) == 0 && one[1].guarded &&
              !eight[1].guarded,
          "six experts off pass at plain decoding's rows, not at a drafter's eight");
  }
  {  // the first turn: a fresh request's decode is guarded besides the chat's mean.  Three experts off and no hosted
     // copy, the switch where it was: the hosted scans a later turn saves pay for the cold reads, the first turn's not.
    // (The positions below the switch on the GPU in both: a row past it reads no exact position over the bus.)
    const std::vector<plan::LoadFitCandidate> c{at(110, 2048, 8, 2048, 256), at(107, 2048, 0, 2048, 1024)};
    std::vector<plan::LoadFitPriced> p;
    plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &p);
    check(p[1].chat_uniform < p[0].chat_uniform && p[1].last_uniform < p[0].last_uniform &&
              p[1].first_uniform - p[0].first_uniform > 0.1 && !p[1].guarded,
          "the chat's mean and last turn are faster, its fresh request more than 1% slower: not taken");
  }
  {  // a short context: nothing hosted, the passes whole: fewer experts only add cold reads
    const std::vector<plan::LoadFitCandidate> c{at(110, 4096, 0, 4096, 1024), at(100, 4096, 0, 4096, 1024),
                                                at(100, 4096, 0, 4096, 2048)};
    check(plan::choose_load_fit(shape, link(), c, 0, 4096, guard) == 0, "a 4K load keeps its own split");
  }
  {  // the guard: where a chat's decode would be more than 1% slower a token, the faster full request loses
    const std::vector<plan::LoadFitCandidate> c{at(110, 4096, 0, 703, 1024), at(84, 28672, 0, 703, 4096)};
    std::vector<plan::LoadFitPriced> p;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &p) == 0, "a chat's decode is guarded");
    check(p[1].full.total() < p[0].full.total() && !p[1].guarded, "...though the full request is faster there");
    plan::LoadFitGuard bare = loose;
    bare.long_weight = 1;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, bare) == 1, "a looser bar, the long request alone, takes it");
  }
  {  // the prompt's guard: wider passes are faster, narrower ones are not taken past 5% of a short prompt
    const std::vector<plan::LoadFitCandidate> c{at(110, 2048, 0, 262144, 1024), at(110, 2048, 0, 262144, 256)};
    std::vector<plan::LoadFitPriced> p;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, guard, &p) == 0, "narrower passes are not taken");
    check(!p[1].guarded, "...a chat's prompts are more than 5% slower in them");
  }
  {  // a gain under 2% of the full request moves nothing; within the tie, the most experts
    const std::vector<plan::LoadFitCandidate> c{at(100, 12288, 0, 703, 1024), at(99, 13312, 0, 703, 1024)};
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, loose) == 0, "a split one expert off gains too little");
    const std::vector<plan::LoadFitCandidate> tie{at(110, 2048, 7, 703, 256), at(99, 13312, 0, 703, 1024),
                                                  at(100, 12288, 0, 703, 1024)};
    check(plan::choose_load_fit(shape, link(), tie, 0, 262144, loose) == 2, "within the tie the most experts win");
  }
  {  // nothing to take: no candidate fits, or the load's own does not
    std::vector<plan::LoadFitCandidate> c{at(110, 2048, 7, 703, 256), at(100, 12288, 0, 703, 1024)};
    c[1].fits = false;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, guard) == 0, "an unplaced candidate is never taken");
    c[0].fits = false;
    c[1].fits = true;
    check(plan::choose_load_fit(shape, link(), c, 0, 262144, guard) == -1, "without the load's own nothing is chosen");
  }
  return flyx::test::finish("load_fit_test");
}
