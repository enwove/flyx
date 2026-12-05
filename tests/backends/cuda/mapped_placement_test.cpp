// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure CPU unit tests for the shared VMM-mapped expert placement and pricing model
// (backends/cuda/runtime/offload/mapped_placement.h). Covers every round 7-10 counterexample
// without requiring CUDA.
#include "backends/cuda/runtime/offload/mapped_placement.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tests/common/check.h"

using namespace flyx::cuda;

namespace {

MappedWeightSpec make_bf16_weight(int experts, int rows, int cols) {
  MappedWeightSpec w;
  const size_t bytes = size_t(experts) * size_t(rows) * size_t(cols) * 2;
  w.total_bytes = bytes;
  w.hybrid.rows = rows;
  w.planes.push_back({MappedPlaneRole::kPayload, bytes});
  return w;
}

MappedWeightSpec make_q8_weight(int experts, int rows, int cols, bool with_expert_scales = false) {
  MappedWeightSpec w;
  const size_t n_blocks = size_t(experts) * size_t(rows) * size_t(cols / 32);
  const size_t payload = n_blocks * 32;
  const size_t bscales = n_blocks * 2;
  const size_t escales = with_expert_scales ? size_t(experts) * sizeof(float) : 0;
  w.total_bytes = payload + bscales + escales;
  w.hybrid.packed = true;
  w.hybrid.q8 = true;
  w.hybrid.dtype = FLYX_DT_GGML_Q8_0;
  w.hybrid.rows = rows;
  w.planes.push_back({MappedPlaneRole::kPayload, payload});
  w.planes.push_back({MappedPlaneRole::kBlockScales, bscales});
  if (escales) w.planes.push_back({MappedPlaneRole::kExpertScales, escales});
  return w;
}

uint64_t synthetic_hash_visit(uint64_t h, int visit_idx) {
  uint64_t v = uint64_t(visit_idx + 1) * 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < 8; ++i) {
    h ^= (v >> (i * 8)) & 0xffu;
    h *= 1099511628211ull;
  }
  return h;
}

void add_bf16_bank(MappedModelSpec& spec, int gu_w, int dn_w, int block_idx, int E, int top_k, int H, int I,
                   bool is_draft, std::vector<uint16_t> prior = {}) {
  spec.weights[gu_w] = make_bf16_weight(E, 2 * I, H);
  spec.weights[dn_w] = make_bf16_weight(E, H, I);
  spec.n_weights = std::max(spec.n_weights, std::max(gu_w, dn_w) + 1);
  MappedMoeVisitSpec v;
  v.block_index = block_idx;
  v.n_experts = E;
  v.top_k = top_k;
  v.hidden = H;
  v.inter = I;
  v.gate = gu_w;
  v.down = dn_w;
  v.is_draft = is_draft;
  v.prior = std::move(prior);
  spec.visits.push_back(std::move(v));
}

MappedModelSpec plain_view_of(const MappedModelSpec& full) {
  MappedModelSpec p = full;
  p.visits.clear();
  for (const auto& v : full.visits) {
    if (!v.is_draft) p.visits.push_back(v);
  }
  p.fingerprints.clear();
  precompute_mapped_fingerprints(p, synthetic_hash_visit);
  return p;
}

}  // namespace

int main() {
  constexpr size_t G = 65536;  // 64 KiB VMM granule

  // 1) R10-M2: plain 40-expert mixed-format (BF16 gate|up 10G, Q8_0 down 2.5G payload + small scales < G, flat prior).
  //    At cap=36, plan_load_page_swaps promotes full gate|up page 9 (G) over half-full down page 2 (G/2) -> G/20
  //    (whereas naive unpromoted 9/10 + 3/3 gives G/10).
  {
    constexpr int E = 40, top_k = 4, H = 128, I = 32;  // 40 * 2 * 32 * 128 * 2 = 655360 = 10*G
    MappedModelSpec spec;
    spec.profiles_enabled = true;
    spec.n_weights = 2;
    spec.weights[0] = make_bf16_weight(E, 2 * I, H);
    spec.weights[1] = make_q8_weight(E, H, I);
    MappedMoeVisitSpec v;
    v.block_index = 0;
    v.n_experts = E;
    v.top_k = top_k;
    v.hidden = H;
    v.inter = I;
    v.gate = 0;
    v.down = 1;
    v.prior.assign(E, 100);
    spec.visits.push_back(v);

    const auto p32 = plan_mapped_open(spec, 32, false, G, true);
    const auto pt32 = price_mapped_open(p32, false);
    const auto p36 = plan_mapped_open(spec, 36, false, G, true);
    const auto pt36 = price_mapped_open(p36, false);
    const auto pt36_target = price_mapped_open(plan_mapped_open(spec, 36, true, G, true), false);

    // At cap=36: gate|up has all 10/10 pages on device; down payload has 2/3 pages on device (1 half-page on host).
    size_t gu_hot = 0, dn_hot = 0;
    bool dn_scales_model_mem = false;
    for (const auto& pl : p36.planes) {
      if (pl.weight == 0 && pl.role == MappedPlaneRole::kPayload) {
        for (uint8_t h : pl.hot) gu_hot += h;
      } else if (pl.weight == 1 && pl.role == MappedPlaneRole::kPayload) {
        for (uint8_t h : pl.hot) dn_hot += h;
      } else if (pl.weight == 1 && pl.role == MappedPlaneRole::kBlockScales) {
        dn_scales_model_mem = pl.in_model_memory;
      }
    }
    const double expect_g20 = double(G) / 20.0;
    const double naive_g10 = double(G) / 10.0;
    check(gu_hot == 10 && dn_hot == 2 && dn_scales_model_mem && std::abs(pt36.total - expect_g20) <= 1.0 &&
              std::abs(pt36_target.total - expect_g20) <= 1.0 && pt36.total < naive_g10 * 0.75 &&
              pt32.total > naive_g10,
          "R10-M2 plain 40E cap 32->36 promotes gate|up 10/10 over half-full down 2/3 (G/20 vs naive G/10)");
  }

  // 2) R10-M3: small-plane allocation class (bytes < gran):
  //    4 experts, payload 81920 B/expert (327680 B = 5*G), small scale plane 1024 B/expert (4096 B < G).
  //    At cap=0, small plane is VMM-mapped (in_model_memory=false) -> 81920 + 1024 = 82944 B/tok.
  //    At cap=1..3, small plane moves to model memory (in_model_memory=true) while payload still has 0 resident slots
  //    at cap=1 -> 81920 B/tok (NOT 82944).
  {
    constexpr int E = 4, top_k = 1, H = 128, I = 160;
    MappedMoeVisitSpec v;
    v.block_index = 0;
    v.n_experts = E;
    v.top_k = top_k;
    v.hidden = H;
    v.inter = I;
    v.gate = 0;
    v.down = 1;

    const auto sm0 = plan_mapped_plane(4096, E, 0, 81920, G);
    const auto sm1 = plan_mapped_plane(4096, E, 1, 81920, G);
    check(!sm0.in_model_memory && sm0.total_pages == 1 && sm0.device_pages == 0 && sm1.in_model_memory &&
              sm1.total_pages == 0,
          "R10-M3 plan_mapped_plane switches small plane (< gran) from VMM at cap=0 to model memory at cap>=1");

    MappedModelSpec spec_exact;
    spec_exact.n_weights = 2;
    MappedWeightSpec gu_ex;
    gu_ex.planes.push_back({MappedPlaneRole::kPayload, size_t(E) * 81920});
    gu_ex.total_bytes = size_t(E) * 81920;
    MappedWeightSpec dn_ex;
    dn_ex.planes.push_back({MappedPlaneRole::kPayload, size_t(E) * 1024});  // 4096 B < G
    dn_ex.total_bytes = size_t(E) * 1024;
    spec_exact.weights[0] = gu_ex;
    spec_exact.weights[1] = dn_ex;
    spec_exact.visits.push_back(v);

    const auto p0 = plan_mapped_open(spec_exact, 0, true, G, true);
    const auto p1 = plan_mapped_open(spec_exact, 1, true, G, true);
    const auto p2 = plan_mapped_open(spec_exact, 2, true, G, true);
    const auto p3 = plan_mapped_open(spec_exact, 3, true, G, true);
    const auto pt0 = price_mapped_open(p0, false);
    const auto pt1 = price_mapped_open(p1, false);
    const auto pt2 = price_mapped_open(p2, false);
    const auto pt3 = price_mapped_open(p3, false);
    check(std::abs(pt0.total - 82944.0) <= 1e-6 && std::abs(pt1.total - 81920.0) <= 1e-6 &&
              !p0.planes[1].in_model_memory && p1.planes[1].in_model_memory && p2.planes[1].in_model_memory &&
              p3.planes[1].in_model_memory && pt2.total < pt1.total && pt3.total < pt2.total,
          "R10-M3 small plane (< gran): cap=0 prices 82944 (VMM), cap=1 prices 81920 (model memory)");
  }

  // 3) R8-M2 & R9-M2: 40E mixed-format target + larger draft (2*I) and smaller draft (I/2), target_only=true at cap=36
  //    matches plain open (G/20) in both orientations.
  {
    constexpr int E = 40, top_k = 4, H = 128, I = 32;
    for (const int I_draft : {2 * I, I / 2}) {
      MappedModelSpec spec;
      spec.profiles_enabled = true;
      spec.n_weights = 4;
      spec.weights[0] = make_bf16_weight(E, 2 * I, H);
      spec.weights[1] = make_q8_weight(E, H, I);
      spec.weights[2] = make_bf16_weight(E, 2 * I_draft, H);
      spec.weights[3] = make_bf16_weight(E, H, I_draft);
      MappedMoeVisitSpec vt;
      vt.block_index = 0;
      vt.n_experts = E;
      vt.top_k = top_k;
      vt.hidden = H;
      vt.inter = I;
      vt.gate = 0;
      vt.down = 1;
      vt.prior.assign(E, 100);
      MappedMoeVisitSpec vd;
      vd.block_index = 1;
      vd.n_experts = E;
      vd.top_k = top_k;
      vd.hidden = H;
      vd.inter = I_draft;
      vd.gate = 2;
      vd.down = 3;
      vd.is_draft = true;
      spec.visits = {vt, vd};

      const MappedModelSpec plain = plain_view_of(spec);
      const auto pt_est = price_mapped_open(plan_mapped_open(spec, 36, true, G, true), false);
      const auto pt_plain = price_mapped_open(plan_mapped_open(plain, 36, false, G, true), false);
      const auto pt_drafted = price_mapped_open(plan_mapped_open(spec, 36, false, G, true), false);
      check(std::abs(pt_est.total - pt_plain.total) <= 1e-6 && std::abs(pt_est.total - double(G) / 20.0) <= 1.0 &&
                (I_draft > I ? pt_drafted.total == 0.0 : pt_drafted.total > double(G) / 10.0),
            std::string("R8/R9-M2 40E mixed-format (I_draft=") + std::to_string(I_draft) +
                "): target_only=true matches fresh plain open G/20");
    }
  }

  // 4) R9-M3 + R10-M4: three equal banks A, B (target), D (draft) with ONLY an A/B profile on disk.
  //    Drafted split at cap=26 is (9, 9, 0) -> attaches {A, B} -> matches A/B profile (A hot IDs 0..3 resident -> 0
  //    on A; B has zero profile heat -> uniform on B).
  //    Plain split at cap=26 is (12, 0) -> attaches {A} only -> mismatches A/B profile -> uniform on A (>= G/2).
  //    Plain split at cap=20 is (12, 12) -> attaches {A, B} -> matches A/B profile.
  {
    constexpr int E = 32, top_k = 4;
    MappedModelSpec full;
    full.profiles_enabled = true;
    add_bf16_bank(full, 0, 1, 0, E, top_k, 128, 32, false);  // A
    add_bf16_bank(full, 2, 3, 1, E, top_k, 128, 32, false);  // B
    add_bf16_bank(full, 4, 5, 2, E, top_k, 128, 32, true);   // D
    precompute_mapped_fingerprints(full, synthetic_hash_visit);
    const MappedModelSpec plain = plain_view_of(full);

    // Verify prefix-trie precomputation equals direct hashing for every non-empty attach sequence across cap 0..E.
    bool fp_ok = true;
    for (const bool to : {false, true}) {
      for (int cap = 0; cap <= E; ++cap) {
        const auto split = plan_mapped_bank_split(full, cap, to);
        const auto seq = mapped_attach_sequence(full, split, to);
        if (seq.empty()) continue;
        uint64_t direct = kFingerprintSeed;
        for (int vi : seq) direct = synthetic_hash_visit(direct, vi);
        const auto it = full.fingerprints.find(seq);
        if (it == full.fingerprints.end() || it->second != direct) fp_ok = false;
      }
    }
    check(fp_ok, "precompute_mapped_fingerprints prefix trie matches direct hashing for all caps and modes");

    // Put ONLY the {A, B} profile on "disk": concentrated heat on A IDs 0..3, zero on B.
    const uint64_t ab_print = full.fingerprints.at({0, 1});
    std::vector<uint64_t> heat_a(E, 0);
    for (int e = 0; e < 4; ++e) heat_a[size_t(e)] = 1000;
    const std::vector<ProfileLayer> ab_layers = {{{0, 1}, heat_a}, {{2, 3}, std::vector<uint64_t>(E, 0)}};
    MappedProfileLoader loader = [&](uint64_t fp, std::vector<ProfileLayer>* out) {
      if (fp != ab_print) return false;
      *out = ab_layers;
      return true;
    };

    // R9-M3: drafted cap=26 -> (9,9,0) attaches {A,B} (matches A/B profile); target_only cap=26 -> (12,0) attaches
    // {A} only (mismatches A/B -> uniform >= G/2, matching fresh plain open at cap=26).
    const auto d26 = plan_mapped_open(full, 26, false, G, true, loader);
    const auto t26 = plan_mapped_open(full, 26, true, G, true, loader);
    const auto p26 = plan_mapped_open(plain, 26, false, G, true, loader);
    const auto pt_d26 = price_mapped_open(d26, false);
    const auto pt_t26 = price_mapped_open(t26, false);
    const auto pt_p26 = price_mapped_open(p26, false);
    check(d26.warm_start && !t26.warm_start && !p26.warm_start && pt_t26.total >= 0.5 * double(G) &&
              std::abs(pt_t26.total - pt_p26.total) <= 1e-6,
          "R9-M3 (9,9,0)->(12,0): target_only=true mismatches A/B profile and matches fresh plain open at cap=26");

    // Positive control at cap=20: plain A+B attaches {A, B} -> matches A/B profile and fresh plain open at cap=20.
    const auto t20 = plan_mapped_open(full, 20, true, G, true, loader);
    const auto p20 = plan_mapped_open(plain, 20, false, G, true, loader);
    const auto pt_t20 = price_mapped_open(t20, false);
    const auto pt_p20 = price_mapped_open(p20, false);
    check(t20.warm_start && p20.warm_start && std::abs(pt_t20.total - pt_p20.total) <= 1e-6,
          "R9-M3 positive control: cap=20 matches A/B profile and fresh plain open");

    // R10-M4 lookup refit A+B (+ D) 16 -> 26:
    // Full-descriptor mode (target_only=false) at cap=26 matches fresh drafted A+B+D open;
    // plain A+B lookup refit (16 -> 26) matches fresh plain A+B open (>= G/2).
    const auto d16_to_26 = plan_mapped_open(full, 26, false, G, true, loader);
    const auto p16_to_26 = plan_mapped_open(plain, 26, true, G, true, loader);
    check(std::abs(price_mapped_open(d16_to_26, false).total - pt_d26.total) <= 1e-6 &&
              std::abs(price_mapped_open(p16_to_26, false).total - pt_p26.total) <= 1e-6,
          "R10-M4 lookup refit A+B(+D) 16->26: fresh full and fresh target both match real opens");
  }

  // 5) MTP target banks: nonuniform 1..28 prior, mixed-prior (all-non-draft-have-prior rule), drafted-only B/D profile.
  {
    constexpr int E = 32, top_k = 4, H = 128, I = 32;
    // 5a: Nonuniform 1..28 prior with larger draft (2*I) at cap=28.
    std::vector<uint16_t> sh_prior(E, 0);
    for (int e = 1; e <= 28; ++e) sh_prior[size_t(e)] = 1;
    MappedModelSpec spec;
    spec.profiles_enabled = true;
    add_bf16_bank(spec, 0, 1, 0, E, top_k, H, I, false, sh_prior);
    add_bf16_bank(spec, 2, 3, 1, E, top_k, H, 2 * I, true);
    const MappedModelSpec plain = plain_view_of(spec);
    const auto pt_est = price_mapped_open(plan_mapped_open(spec, 28, true, G, true), false);
    const auto pt_plain = price_mapped_open(plan_mapped_open(plain, 28, false, G, true), false);
    const auto pt_draft = price_mapped_open(plan_mapped_open(spec, 28, false, G, true), false);
    check(pt_draft.total == 0.0 && pt_est.total > 0.0 && std::abs(pt_est.total - pt_plain.total) <= 1e-6,
          "MTP nonuniform 1..28 prior: target_only=true matches fresh plain open (>0) while drafted is 0");

    // 5b: Mixed-prior (A has concentrated prior, B has none) + draft D (3*I).
    std::vector<uint16_t> conc(E, 0);
    for (int e = 0; e < 4; ++e) conc[size_t(e)] = 1000;
    MappedModelSpec mixed;
    mixed.profiles_enabled = true;
    add_bf16_bank(mixed, 0, 1, 0, E, top_k, H, I, false, conc);
    add_bf16_bank(mixed, 2, 3, 1, E, top_k, H, 2 * I, false);
    add_bf16_bank(mixed, 4, 5, 2, E, top_k, H, 3 * I, true);
    const MappedModelSpec mixed_plain = plain_view_of(mixed);
    const auto mp_est = plan_mapped_open(mixed, 26, true, G, true);
    const auto mp_plain = plan_mapped_open(mixed_plain, 26, false, G, true);
    check(!mp_est.has_prior && !mp_plain.has_prior &&
              std::abs(price_mapped_open(mp_est, false).total - price_mapped_open(mp_plain, false).total) <= 1e-6,
          "MTP mixed-prior: all-non-draft-have-prior rule rejects partial prior and matches fresh plain open");

    // 5c: Drafted-only B/D profile (A top_k=4 size I, B top_k=2 size I, D top_k=4 size 2*I).
    MappedModelSpec bd;
    bd.profiles_enabled = true;
    add_bf16_bank(bd, 0, 1, 0, E, 4, H, I, false);
    add_bf16_bank(bd, 2, 3, 1, E, 2, H, I, false);
    add_bf16_bank(bd, 4, 5, 2, E, 4, H, 2 * I, true);
    precompute_mapped_fingerprints(bd, synthetic_hash_visit);
    const MappedModelSpec bd_plain = plain_view_of(bd);
    const uint64_t bd_print = bd.fingerprints.at({1, 2});
    std::vector<uint64_t> heat_b(E, 0);
    heat_b[0] = heat_b[1] = 1000;
    const std::vector<ProfileLayer> bd_layers = {{{2, 3}, heat_b}, {{4, 5}, std::vector<uint64_t>(E, 0)}};
    MappedProfileLoader bd_loader = [&](uint64_t fp, std::vector<ProfileLayer>* out) {
      if (fp != bd_print) return false;
      *out = bd_layers;
      return true;
    };
    const auto bd_d28 = price_mapped_open(plan_mapped_open(bd, 28, false, G, true, bd_loader), false);
    const auto bd_t28 = price_mapped_open(plan_mapped_open(bd, 28, true, G, true, bd_loader), false);
    const auto bd_p28 = price_mapped_open(plan_mapped_open(bd_plain, 28, false, G, true, bd_loader), false);
    check(bd_d28.total == 0.0 && bd_t28.total > 0.0 && std::abs(bd_t28.total - bd_p28.total) <= 1e-6,
          "MTP drafted-only B/D profile: target_only=true mismatches B/D and matches fresh plain A+B open");
  }

  // 6) Hybrid eligibility & R10-M1 host-read refusal: Q8_0 packed target with expert_hybrid=1.
  //    When host_reads_supported=true, cold bytes land in hybrid_gu / hybrid_whole per policy.
  //    When host_reads_supported=false, plan.any_hybrid is false and all cold bytes fall into mapped_only.
  {
    constexpr int E = 32, top_k = 2, H = 256, I = 32;
    MappedModelSpec spec;
    spec.n_weights = 2;
    spec.expert_hybrid = 1;
    spec.weights[0] = make_q8_weight(E, 2 * I, H);
    spec.weights[1] = make_q8_weight(E, H, I);
    MappedMoeVisitSpec v;
    v.block_index = 0;
    v.n_experts = E;
    v.top_k = top_k;
    v.hidden = H;
    v.inter = I;
    v.gate = 0;
    v.down = 1;
    spec.visits.push_back(v);

    const auto p_ok = plan_mapped_open(spec, 8, true, G, true);
    const auto p_refused = plan_mapped_open(spec, 8, true, G, false);
    HybridPolicyLookup pol = [](const PlannedMappedPair&, const PlannedMappedBank&, double) {
      PlannedHybridPolicy p;
      p.eligible = true;
      p.whole_mode = false;
      p.take_1 = hybrid_share_take(255);
      p.share_1 = 255;
      return p;
    };
    const auto pt_ok = price_mapped_open(p_ok, true, pol);
    const auto pt_refused = price_mapped_open(p_refused, true, pol);
    check(p_ok.any_hybrid && pt_ok.total > 0.0 && pt_ok.hybrid_gu > 0.0 && !p_refused.any_hybrid &&
              pt_refused.total > 0.0 && std::abs(pt_refused.mapped_only - pt_refused.total) <= 1e-6 &&
              pt_refused.hybrid_gu == 0.0 && pt_refused.hybrid_gu_down == 0.0 && pt_refused.hybrid_whole == 0.0,
          "R10-M1 hybrid eligibility: host_reads_supported=false forces mapped_only even when hybrid is configured");
  }

  return flyx::test::finish("mapped_placement_test");
}
