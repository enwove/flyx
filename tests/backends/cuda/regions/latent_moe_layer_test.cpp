// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's FFN regions on the CUDA backend, run whole through the backend ABI against the float64 reference
// backend (cpu_ref) on the same description: moe_layer's latent branch (RELU2 latent experts, a sigmoid router of
// FLYX_ACT_F32 with its bias on the logits) with a squared-ReLU MLP beside it, each a body (body_only) or normed, the
// four ways the region places the MLP's rows (both bodies: the MLP writes x itself, mlp_into_x; else its rows apart,
// added after the experts'); and a squared-ReLU MLP alone (relu2_body when a body), a body and normed.  A model of an
// embedding, the FFN and a head, its weights bf16 values (which the backend holds exactly), every object resident
// (place_resident.h).  No block keeps state, so a row's logits are its token's alone: the reference's of every token
// come from one pass, and each CUDA row is held to its token's.  On CUDA a pass of 12 rows (every row's logits) and,
// after a pass of 40 (its last row's), a plain round and a round of two given drafts (three rows): within float32's
// tolerance where the rows are FLYX_MAX_ROWS or fewer (float32 inputs), within bf16 inputs' in the pass of 40 (its
// GEMMs round their inputs to bf16); with fusion=0 (moe_layer's other latent tail, relu2_body's unstaged GEMMs) the
// fused bits.  The latent (64) takes the presplit tail fused.  And the MLP's rows reach the logits: with its down
// projection zero they move by far more than the tolerances.
//
//   cuda_latent_moe_layer_test   (the CUDA and cpu_ref backends; a GPU)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "ops/dtype/ref.h"
#include "tests/backends/cpu_ref/one_block.h"
#include "tests/backends/cpu_ref/place_resident.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using Vec = std::vector<double>;
using Row = std::pair<int32_t, Vec>;  // a row's token and its logits

constexpr int kH = 256, kVocab = 32, kExperts = 16, kTopK = 4, kLatent = 64, kExpertInter = 128, kMlpInter = 192;
constexpr int kEveryRow = 12, kLastRow = 40, kRoundRows = 3, kContext = 64;

// An embedding, the FFN and a head.  moe: latent experts (block 1) with the squared-ReLU MLP (block 2) beside them;
// else that MLP alone (block 1).  Weights drawn from `seed`, each a bf16 value; mlp_down_zero: the MLP's down
// projection zero (its rows nothing).
struct FfnModel : flyx::test::cpu_ref::OneBlock {
  std::vector<flyx_block> blocks;
  int embed = 0, ffn = 1, head = -1, mlp = -1;
  int n_experts = 0;  // the FFN block's routed experts: none where it is the MLP alone

  flyx_norm none() { return flyx_norm{-1, 0, 0.0, 1e-6}; }
  flyx_norm rms(int n) { return flyx_norm{tensor(n), 0, 0.0, 1e-6}; }
  int experts(int64_t n, int64_t rows, int64_t cols) {  // [n, rows, cols]
    const int i = tensor(n * rows, cols);
    views[size_t(i)].ndim = 3;
    views[size_t(i)].shape[0] = n;
    views[size_t(i)].shape[1] = rows;
    views[size_t(i)].shape[2] = cols;
    return i;
  }
  flyx_block relu2_mlp(bool body) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = b.mlp;
    f.hidden = kH;
    f.inter = kMlpInter;
    f.norm = body ? none() : rms(kH);
    f.gate = -1;
    f.up = tensor(kMlpInter, kH);
    f.down = tensor(kH, kMlpInter);
    f.body_only = body;
    f.act = FLYX_MOE_RELU2;
    f.act_limit = 16.f;
    return b;
  }
  flyx_block latent_moe(bool body, int beside) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = b.moe;
    e.hidden = kH;
    e.inter = kExpertInter;
    e.n_experts = kExperts;
    e.top_k = kTopK;
    e.gating = 1;
    e.norm_weights = 1;
    e.route_scale = 2.5f;
    e.norm = body ? none() : rms(kH);
    e.router = tensor(kExperts, kH);
    e.router_bias = tensor(kExperts);
    e.router_bias_on_logits = 1;
    e.gate = e.up = -1;
    e.gate_up = experts(kExperts, kExpertInter, kLatent);  // the experts' up alone
    e.down = experts(kExperts, kLatent, kExpertInter);
    e.post_conv = e.res_query = e.sconv = -1;
    e.gate_b = e.up_b = e.down_b = e.router_logit_b = -1;
    e.shared_gate = e.shared_up = e.shared_down = e.shared_router = -1;
    e.router_in = e.expert_scale = e.out_scale = -1;
    e.router_norm = e.post_norm = e.out_norm = none();
    e.act = FLYX_MOE_RELU2;
    e.act_limit = 16.f;
    e.latent = kLatent;
    e.latent_down = tensor(kLatent, kH);
    e.latent_up = tensor(kH, kLatent);
    e.latent_norm = flyx_norm{tensor(kLatent), 0, 0.0, 1e-5};
    e.has_mlp = 1;
    e.mlp = beside;
    e.body_only = body;
    return b;
  }

  FfnModel(bool moe, bool moe_body, bool mlp_body, uint64_t seed, bool mlp_down_zero = false) {
    blocks.resize(moe ? 4 : 3);
    n_experts = moe ? kExperts : 0;
    head = moe ? 3 : 2;
    mlp = moe ? 2 : 1;
    blocks[size_t(embed)].kind = FLYX_BLOCK_EMBED;
    blocks[size_t(embed)].embed.hidden = kH;
    blocks[size_t(embed)].embed.vocab = kVocab;
    blocks[size_t(embed)].embed.table = tensor(kVocab, kH);
    if (moe) blocks[1] = latent_moe(moe_body, mlp);
    blocks[size_t(mlp)] = relu2_mlp(mlp_body);
    blocks[size_t(head)].kind = FLYX_BLOCK_HEAD;
    flyx_head_block& h = blocks[size_t(head)].head;
    h.hidden = kH;
    h.vocab = kVocab;
    h.norm = rms(kH);
    h.w = tensor(kVocab, kH);
    // vectors (norm weights, the router's bias) near 1 and 0; matrices of gain about 2 (so the squared ReLU's rows
    // are of the residual's size); the embedding's rows of about 1
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    const int table = blocks[size_t(embed)].embed.table, bias = moe ? blocks[1].moe.router_bias : -1;
    for (size_t t = 0; t < data.size(); ++t) {
      const flyx_tensor_view& v = views[t];
      const bool vector = v.ndim == 1;
      const double centre = vector && int(t) != bias ? 1.0 : 0.0;
      const double scale = int(t) == table ? 1.0 : vector ? 0.25 : 2.0 * std::sqrt(3.0 / double(v.shape[v.ndim - 1]));
      for (float& x : data[t]) x = float(flyx::ops::round_bf16(centre + scale * U(rng)));
    }
    if (mlp_down_zero) std::fill(data[size_t(blocks[size_t(mlp)].mlp.down)].begin(),
                                 data[size_t(blocks[size_t(mlp)].mlp.down)].end(), 0.f);
    done();
    if (moe) weights[size_t(blocks[1].moe.router)].activations = FLYX_ACT_F32;
    desc.hidden = kH;
    desc.vocab = kVocab;
    desc.n_blocks = int(blocks.size());
    desc.blocks = blocks.data();
  }
};

// One backend's model: opened (place: every object resident, entered before each pass and round), its programs
// lowered; error empty while every call succeeded.
class Run {
 public:
  Run(const flyx_backend_api* api, const FfnModel& m, bool place, const char* options = nullptr)
      : api_(api), place_(place) {
    flyx_open_options opts{};
    opts.options = options;
    if (api_->open(&m.desc, &opts, &bm_) != 0) {
      error = std::string("open: ") + api_->last_error();
      return;
    }
    if (place_) {
      error = flyx::test::cpu_ref::place_resident(api_, bm_, {m.embed, kLastRow, kRoundRows, kContext, m.n_experts},
                                                  &placed_);
      if (!error.empty()) return;
    }
    const flyx_node every[] = {{FLYX_NODE_RUN, m.embed, 0, 0}, {FLYX_NODE_RUN, m.ffn, 0, 0},
                               {FLYX_NODE_RUN, m.head, 0, 0}};
    const flyx_node last[] = {{FLYX_NODE_RUN, m.embed, 0, 0}, {FLYX_NODE_RUN, m.ffn, 0, 0},
                              {FLYX_NODE_RUN, m.head, 1, 0}};
    const flyx_node plain[] = {{FLYX_NODE_RUN, m.embed, 0, 0}, {FLYX_NODE_RUN, m.ffn, 0, 0},
                               {FLYX_NODE_RUN, m.head, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0},
                               {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_node given[] = {{FLYX_NODE_GIVEN, -1, 2, 0},  {FLYX_NODE_RUN, m.embed, 0, 0},
                               {FLYX_NODE_RUN, m.ffn, 0, 0}, {FLYX_NODE_RUN, m.head, 0, 0},
                               {FLYX_NODE_ACCEPT, -1, 2, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    flyx_program e{}, l{}, r{}, d{};
    e.phase = FLYX_PHASE_PREFILL, e.max_rows = place ? kEveryRow : kVocab, e.n_nodes = 3, e.nodes = every;
    l.phase = FLYX_PHASE_PREFILL, l.max_rows = kLastRow, l.n_nodes = 3, l.nodes = last;
    r.phase = FLYX_PHASE_ROUND, r.max_rows = 1, r.n_nodes = 5, r.nodes = plain;
    d.phase = FLYX_PHASE_ROUND, d.width = 2, d.max_rows = kRoundRows, d.n_nodes = 6, d.nodes = given;
    if (api_->lower(bm_, &e, &every_) || api_->lower(bm_, &l, &last_) || api_->lower(bm_, &r, &plain_) ||
        api_->lower(bm_, &d, &given_))
      error = std::string("lower: ") + api_->last_error();
    gen_.top_p = 1.f;
    gen_.limit = kContext;
  }
  ~Run() {
    for (flyx_seq* s : seqs_) api_->seq_free(s);
    for (flyx_plan* p : {every_, last_, plain_, given_})
      if (p) api_->plan_free(p);
    if (bm_) api_->close(bm_);
  }
  Run(const Run&) = delete;
  Run& operator=(const Run&) = delete;

  std::string error;

  // Every row of one pass of `tokens`, each row's logits.
  std::vector<Row> pass(const std::vector<int32_t>& tokens) {
    std::vector<Row> out;
    flyx_seq* seq = error.empty() ? new_seq() : nullptr;
    if (!seq || !enter_prefill() || api_->prefill(every_, seq, tokens.data(), int(tokens.size()), nullptr) != 0)
      return fail("prefill"), out;
    for (int r = 0; r < int(tokens.size()); ++r) out.push_back({tokens[size_t(r)], row(seq, r)});
    return out;
  }

  // A pass of kLastRow tokens (its last row), then a plain round from the token it chose and a round of two given
  // drafts (the first two tokens) from the round's: the rows in that order, each with the token it ran.
  std::vector<Row> pass_and_rounds(const std::vector<int32_t>& tokens) {
    std::vector<Row> out;
    flyx_seq* seq = error.empty() ? new_seq() : nullptr;
    if (!seq || !enter_prefill() || api_->prefill(last_, seq, tokens.data(), kLastRow, &gen_) != 0)
      return fail("prefill"), out;
    flyx_round_result res{};
    if (api_->read(seq, &res) != 0) return fail("read"), out;
    out.push_back({tokens[size_t(kLastRow) - 1], row(seq, 0)});
    for (int drafts : {0, 2}) {
      const int32_t anchor = res.tokens[res.n_tokens - 1], given[2] = {tokens[0], tokens[1]};
      flyx_gen_params g = gen_;
      g.drafts = drafts ? given : nullptr;
      g.n_drafts = drafts;
      g.drafts_at = res.position + 1;
      if (place_ && api_->enter_decode(bm_, placed_.round.c_pass()) != 0) return fail("enter_decode"), out;
      if (api_->launch(drafts ? given_ : plain_, seq, &g) != 0) return fail("launch"), out;
      if (api_->read(seq, &res) != 0) return fail("read"), out;  // the rows' logits are the last round read's
      for (int r = 0; r <= drafts; ++r) out.push_back({r ? given[r - 1] : anchor, row(seq, r)});
    }
    return out;
  }

 private:
  void fail(const char* what) {
    if (error.empty()) error = std::string(what) + ": " + api_->last_error();
  }
  bool enter_prefill() {
    if (place_ && api_->enter_prefill(bm_, placed_.prefill.c_pass()) != 0) return fail("enter_prefill"), false;
    return true;
  }
  flyx_seq* new_seq() {
    flyx_seq* s = nullptr;
    if (api_->seq_new(bm_, kContext, &s) != 0) return fail("seq_new"), nullptr;
    seqs_.push_back(s);
    return s;
  }
  Vec row(flyx_seq* seq, int r) {
    std::vector<float> f(kVocab);
    if (api_->logits(seq, r, f.data()) != 0) return fail("logits"), Vec(kVocab, 0.0);
    return Vec(f.begin(), f.end());
  }

  const flyx_backend_api* api_;
  bool place_;
  flyx::test::cpu_ref::Placed placed_;
  flyx_bmodel* bm_ = nullptr;
  flyx_plan *every_ = nullptr, *last_ = nullptr, *plain_ = nullptr, *given_ = nullptr;
  std::vector<flyx_seq*> seqs_;
  flyx_gen_params gen_{};
};

// The largest |a - b| / (1 + |b|) over two rows.
double error(const Vec& a, const Vec& b) {
  double e = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) e = std::max(e, std::abs(a[i] - b[i]) / (1.0 + std::abs(b[i])));
  return a.size() == b.size() ? e : INFINITY;
}

// The largest error of each row against its token's in `table`.
double error(const std::vector<Row>& rows, const std::vector<Vec>& table) {
  double e = 0;
  for (const Row& r : rows) {
    const bool known = r.first >= 0 && size_t(r.first) < table.size();
    e = std::max(e, known ? error(r.second, table[size_t(r.first)]) : INFINITY);
  }
  return e;
}

bool same_bits(const std::vector<Row>& a, const std::vector<Row>& b) {
  if (a.size() != b.size()) return false;
  for (size_t r = 0; r < a.size(); ++r)
    if (a[r].first != b[r].first || a[r].second.size() != b[r].second.size() ||
        std::memcmp(a[r].second.data(), b[r].second.data(), a[r].second.size() * sizeof(double)) != 0)
      return false;
  return true;
}

std::string sci(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%.2e", v);
  return s;
}

const flyx_backend_api* backend(const char* name, std::unique_ptr<flyx::os::DynLib>* lib) {
  flyx::EngineOptions eo;
  eo.backend = name;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, lib, &api, &info, &err)) std::fprintf(stderr, "%s: %s\n", name, err.c_str());
  return api;
}

// Every token's logits on the reference.
std::vector<Vec> reference(const flyx_backend_api* ref, const FfnModel& m, std::string* error) {
  std::vector<int32_t> every(kVocab);
  for (int32_t t = 0; t < kVocab; ++t) every[size_t(t)] = t;
  Run run(ref, m, false);
  std::vector<Vec> table;
  for (Row& r : run.pass(every)) table.push_back(std::move(r.second));
  *error = run.error;
  return table;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  std::unique_ptr<flyx::os::DynLib> ref_lib, cuda_lib;
  const flyx_backend_api* ref = backend("cpu_ref", &ref_lib);
  const flyx_backend_api* cuda = backend("cuda", &cuda_lib);
  if (!ref || !cuda) return 1;
  // float32 inputs and sums in their order (FLYX_MAX_ROWS rows or fewer); past them bf16 inputs to the GEMMs
  const double kTol = 1e-5, kTolBf16 = 2e-2;
  std::mt19937_64 rng(20261220);
  std::vector<int32_t> tokens(kLastRow);
  for (int32_t& t : tokens) t = int32_t(rng() % kVocab);
  const std::vector<int32_t> short_pass(tokens.begin(), tokens.begin() + kEveryRow);
  struct Case {
    const char* what;
    bool moe, moe_body, mlp_body;
  };
  const Case cases[] = {
      {"latent experts and the MLP beside them, both bodies (mlp_into_x)", true, true, true},
      {"latent experts a body, the MLP beside them normed", true, true, false},
      {"latent experts normed, the MLP beside them a body", true, false, true},
      {"latent experts and the MLP beside them, both normed", true, false, false},
      {"a squared-ReLU MLP body alone (relu2_body)", false, false, true},
      {"a squared-ReLU MLP normed alone", false, false, false},
  };
  uint64_t seed = 7;
  for (const Case& c : cases) {
    const std::string at = std::string(c.what) + ": ";
    const FfnModel model(c.moe, c.moe_body, c.mlp_body, ++seed), without(c.moe, c.moe_body, c.mlp_body, seed, true);
    std::string ref_error, ref_error2;
    const std::vector<Vec> want = reference(ref, model, &ref_error), alone = reference(ref, without, &ref_error2);
    Run fused(cuda, model, true), unfused(cuda, model, true, "fusion=0");
    std::vector<Row> got = fused.pass(short_pass), got0 = unfused.pass(short_pass);
    for (Row& r : fused.pass_and_rounds(tokens)) got.push_back(std::move(r));
    for (Row& r : unfused.pass_and_rounds(tokens)) got0.push_back(std::move(r));
    const std::string errors = ref_error + ref_error2 + fused.error + unfused.error;
    check(errors.empty(), at + "every call succeeds" + (errors.empty() ? "" : " (" + errors + ")"));
    if (!errors.empty()) continue;
    const bool all = got.size() == size_t(kEveryRow) + 1 + 1 + kRoundRows;
    const auto rows = [&](size_t from, size_t to) {
      return std::vector<Row>(got.begin() + ptrdiff_t(std::min(from, got.size())),
                              got.begin() + ptrdiff_t(std::min(to, got.size())));
    };
    const double e_short = error(rows(0, kEveryRow), want), e_long = error(rows(kEveryRow, kEveryRow + 1), want),
                 e_rounds = error(rows(kEveryRow + 1, got.size()), want);
    check(all && std::max(e_short, e_rounds) <= kTol && e_long <= kTolBf16,
          at + "the reference's logits: a pass of " + std::to_string(kEveryRow) + " rows (max error " + sci(e_short) +
              "), one of " + std::to_string(kLastRow) + " (" + sci(e_long) + "), two rounds (" + sci(e_rounds) + ")");
    check(same_bits(got0, got), at + "fusion=0: the fused bits (" + sci(error(got0, want)) + " from the reference)");
    double moved = 0;
    for (int t = 0; t < kVocab; ++t) moved = std::max(moved, error(alone[size_t(t)], want[size_t(t)]));
    check(moved > 10 * kTolBf16, at + "the MLP's rows reach the logits (without them " + sci(moved) + " apart)");
  }
  return flyx::test::finish("cuda_latent_moe_layer_test");
}
