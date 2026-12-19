// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The float64 reference backend's gated delta product (ABI 142) run through the backend ABI against the formulas
// written out here: an embedding, one GDN block of 3 updates (two key and two value heads, keys of 32 and values of
// 16, q, k and v projected apart, a decay floor the decays reach, the gate before a norm per value head) and a head,
// random weights.  A prompt prefilled in one pass and in two gives the same bits; plain rounds (each folding its row
// at commit), a round of two given drafts of which one is accepted (two rows folded) and a rewind into a round of
// three rows (one folded) each continue from the state the formulas give.  The same with one update and one key head
// for two value heads.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/backends/cpu_ref/one_block.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::cpu_ref::kHidden;
using flyx::test::cpu_ref::OneBlock;
using Vec = std::vector<double>;

constexpr int kVocab = 32, kDk = 32, kDv = 16, kConv = 4;
constexpr double kFloor = -2.0, kNormEps = 1e-6, kL2Eps = 1e-6;

// An embedding, the gated delta product block and a head over one GDN state.
struct GdpModel : OneBlock {
  enum { kEmbed, kGdn, kHead, kBlocks };
  std::vector<flyx_block> blocks = std::vector<flyx_block>(kBlocks);
  int updates, nk, nv;

  GdpModel(int u, int key_heads, int value_heads, uint64_t seed) : updates(u), nk(key_heads), nv(value_heads) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    auto fill = [&](int t, double lo, double hi) {
      for (float& e : data[size_t(t)]) e = float(lo + (hi - lo) * (U(rng) + 1.0) / 2.0);
      return t;
    };
    const double proj = 1.0 / std::sqrt(double(kHidden));
    const int K = nk * kDk, V = nv * kDv;
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = fill(tensor(kVocab, kHidden), -1.0, 1.0);
    blocks[kGdn].kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = blocks[kGdn].gdn;
    g.hidden = kHidden, g.nk = nk, g.nv = nv, g.dk = kDk, g.dv = kDv, g.conv = kConv;
    g.norm = flyx_norm{fill(tensor(kHidden), 0.8, 1.2), 0, 0.0, kNormEps};
    g.out_norm = flyx_norm{fill(tensor(V), 0.5, 1.5), 0, 0.0, kNormEps};  // a value head's own dv weights
    g.qkv = -1;
    g.q = fill(tensor(K, kHidden), -proj, proj);
    g.k = fill(tensor(u * K, kHidden), -proj, proj);
    g.v = fill(tensor(u * V, kHidden), -proj, proj);
    g.z = fill(tensor(V, kHidden), -2 * proj, 2 * proj);
    g.b = fill(tensor(u * nv, kHidden), -2 * proj, 2 * proj);
    g.a = fill(tensor(nv, kHidden), -2 * proj, 2 * proj);
    g.out = fill(tensor(kHidden, V), -1.0 / std::sqrt(double(V)), 1.0 / std::sqrt(double(V)));
    g.conv_w = fill(tensor(K + u * (K + V), kConv), -0.6, 0.6);
    g.A_log = fill(tensor(nv), -4.0, -0.5);  // FLYX_GDN_DECAY_NEG_EXP: A itself
    g.dt_bias = fill(tensor(nv), -0.5, 1.0);
    g.decay = FLYX_GDN_DECAY_NEG_EXP;
    g.head_order = FLYX_GDN_HEADS_GROUPED;
    g.state = 0;
    g.updates = u, g.decay_min = kFloor, g.gate_first = 1, g.out_norm_heads = 1;
    blocks[kHead].kind = FLYX_BLOCK_HEAD;
    blocks[kHead].head.hidden = kHidden;
    blocks[kHead].head.vocab = kVocab;
    blocks[kHead].head.norm = flyx_norm{fill(tensor(kHidden), 0.8, 1.2), 0, 0.0, kNormEps};
    blocks[kHead].head.w = fill(tensor(kVocab, kHidden), -1.0, 1.0);
    flyx_state s{};
    s.kind = FLYX_STATE_GDN;
    s.layers = 1;
    s.nk = nk, s.nv = nv, s.dk = kDk, s.dv = kDv, s.conv = kConv;
    s.head_order = FLYX_GDN_HEADS_GROUPED;
    s.updates = u;
    states.push_back(s);
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }

  // Element i of tensor t (row-major), as a double.
  double w(int t, size_t i) const { return double(data[size_t(t)][i]); }
};

double silu(double v) { return v / (1.0 + std::exp(-v)); }
double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
double softplus(double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); }

// The model token by token, as flyx_gdn_block's text in backend_abi.h says, in the order of operations of the Python
// reference's gated delta product (python/reference/flyx_ref/nemochonk.py _gdp: o = S q / sqrt(dk) after the steps).
class Reference {
 public:
  explicit Reference(const GdpModel& m)
      : m_(&m), S_(size_t(m.nv) * kDv * kDk, 0.0), win_(size_t(kConv - 1) * channels(), 0.0) {}

  int floored = 0, decays = 0;  // the decays the floor raised, of all

  // The logits after `token`, which the state then holds.
  Vec step(int token) {
    const GdpModel& m = *m_;
    const flyx_gdn_block& g = m.blocks[GdpModel::kGdn].gdn;
    const int u = m.updates, nk = m.nk, nv = m.nv, K = nk * kDk, V = nv * kDv, C = channels();
    Vec x(kHidden), h(kHidden);
    const int table = m.blocks[GdpModel::kEmbed].embed.table;
    for (int c = 0; c < kHidden; ++c) x[size_t(c)] = m.w(table, size_t(token) * kHidden + c);
    rms(x.data(), kHidden, g.norm.w, 0, h.data());
    Vec raw(static_cast<size_t>(C)), z(static_cast<size_t>(V)), b(size_t(u) * nv), a(static_cast<size_t>(nv));
    matvec(g.q, K, h, &raw[0]);
    matvec(g.k, u * K, h, &raw[size_t(K)]);
    matvec(g.v, u * V, h, &raw[size_t(K) + size_t(u) * K]);
    matvec(g.z, V, h, z.data());
    matvec(g.b, u * nv, h, b.data());
    matvec(g.a, nv, h, a.data());
    Vec conv(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) {
      double acc = 0;
      for (int i = 0; i < kConv - 1; ++i) acc += win_[size_t(i) * C + c] * m.w(g.conv_w, size_t(c) * kConv + i);
      acc += raw[size_t(c)] * m.w(g.conv_w, size_t(c) * kConv + kConv - 1);
      conv[size_t(c)] = silu(acc);
    }
    std::copy(win_.begin() + C, win_.end(), win_.begin());
    std::copy(raw.begin(), raw.end(), win_.end() - C);
    for (int hk = 0; hk < nk; ++hk) {  // q and every step's key, L2-normed
      l2(&conv[size_t(hk) * kDk]);
      for (int j = 0; j < u; ++j) l2(&conv[size_t(K) + (size_t(j) * nk + hk) * kDk]);
    }
    Vec y(static_cast<size_t>(V));
    for (int hv = 0; hv < nv; ++hv) {
      const int hk = hv / (nv / nk);  // FLYX_GDN_HEADS_GROUPED
      double gd = m.w(g.A_log, size_t(hv)) * softplus(a[size_t(hv)] + m.w(g.dt_bias, size_t(hv)));
      ++decays;
      if (gd < kFloor) gd = kFloor, ++floored;
      double* S = &S_[size_t(hv) * kDv * kDk];
      for (size_t e = 0; e < size_t(kDv) * kDk; ++e) S[e] *= std::exp(gd);
      for (int j = 0; j < u; ++j) {
        const double* k = &conv[size_t(K) + (size_t(j) * nk + hk) * kDk];
        const double* v = &conv[size_t(K) + size_t(u) * K + (size_t(j) * nv + hv) * kDv];
        const double beta = sigmoid(b[size_t(j) * nv + hv]);
        for (int r = 0; r < kDv; ++r) {
          double err = v[r];
          for (int i = 0; i < kDk; ++i) err -= S[size_t(r) * kDk + i] * k[i];
          for (int i = 0; i < kDk; ++i) S[size_t(r) * kDk + i] += beta * err * k[i];
        }
      }
      const double* q = &conv[size_t(hk) * kDk];
      Vec gated(static_cast<size_t>(kDv));
      for (int r = 0; r < kDv; ++r) {
        double o = 0;
        for (int i = 0; i < kDk; ++i) o += S[size_t(r) * kDk + i] * q[i];
        gated[size_t(r)] = o / std::sqrt(double(kDk)) * silu(z[size_t(hv) * kDv + r]);
      }
      rms(gated.data(), kDv, g.out_norm.w, size_t(hv) * kDv, &y[size_t(hv) * kDv]);  // its head's weights
    }
    Vec out(static_cast<size_t>(kHidden));
    matvec(g.out, kHidden, y, out.data());
    for (int c = 0; c < kHidden; ++c) x[size_t(c)] += out[size_t(c)];
    const flyx_head_block& hb = m.blocks[GdpModel::kHead].head;
    rms(x.data(), kHidden, hb.norm.w, 0, h.data());
    Vec logits(static_cast<size_t>(kVocab));
    matvec(hb.w, kVocab, h, logits.data());
    return logits;
  }

 private:
  int channels() const { return m_->nk * kDk + m_->updates * (m_->nk * kDk + m_->nv * kDv); }
  void matvec(int t, int rows, const Vec& x, double* y) const {
    const size_t n = x.size();
    for (int r = 0; r < rows; ++r) {
      double acc = 0;
      for (size_t c = 0; c < n; ++c) acc += m_->w(t, size_t(r) * n + c) * x[c];
      y[r] = acc;
    }
  }
  void rms(const double* x, int n, int w, size_t w_at, double* y) const {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double scale = 1.0 / std::sqrt(ss / n + kNormEps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * m_->w(w, w_at + size_t(i));
  }
  static void l2(double* x) {
    double ss = 0;
    for (int i = 0; i < kDk; ++i) ss += x[i] * x[i];
    for (int i = 0; i < kDk; ++i) x[i] /= std::sqrt(ss + kL2Eps);
  }

  const GdpModel* m_;
  Vec S_, win_;
};

int argmax(const Vec& v) { return int(std::max_element(v.begin(), v.end()) - v.begin()); }

class Run {
 public:
  Run(const flyx_backend_api* api, const GdpModel& m) : api_(api) {
    flyx_open_options opts{};
    if (api_->open(&m.desc, &opts, &bm_) != 0) {
      error = std::string("open: ") + api_->last_error();
      return;
    }
    const flyx_node pre[] = {{FLYX_NODE_RUN, GdpModel::kEmbed, 0, 0}, {FLYX_NODE_RUN, GdpModel::kGdn, 0, 0},
                             {FLYX_NODE_RUN, GdpModel::kHead, 1, 0}};
    const flyx_node plain[] = {{FLYX_NODE_RUN, GdpModel::kEmbed, 0, 0}, {FLYX_NODE_RUN, GdpModel::kGdn, 0, 0},
                               {FLYX_NODE_RUN, GdpModel::kHead, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0},
                               {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_node given[] = {{FLYX_NODE_GIVEN, -1, 2, 0},           {FLYX_NODE_RUN, GdpModel::kEmbed, 0, 0},
                               {FLYX_NODE_RUN, GdpModel::kGdn, 0, 0},  {FLYX_NODE_RUN, GdpModel::kHead, 0, 0},
                               {FLYX_NODE_ACCEPT, -1, 2, 0},          {FLYX_NODE_COMMIT, -1, 0, 0}};
    flyx_program p{};
    p.phase = FLYX_PHASE_PREFILL, p.max_rows = 16, p.n_nodes = 3, p.nodes = pre;
    flyx_program r{};
    r.phase = FLYX_PHASE_ROUND, r.max_rows = 1, r.n_nodes = 5, r.nodes = plain;
    flyx_program d{};
    d.phase = FLYX_PHASE_ROUND, d.width = 2, d.max_rows = 3, d.n_nodes = 6, d.nodes = given;
    if (api_->lower(bm_, &p, &prefill_) || api_->lower(bm_, &r, &plain_) || api_->lower(bm_, &d, &given_) ||
        api_->seq_new(bm_, 64, &seq_))
      error = std::string("lower or seq_new: ") + api_->last_error();
    gen_.top_p = 1.f;
    gen_.limit = 64;
  }
  ~Run() {
    if (seq_) api_->seq_free(seq_);
    for (flyx_plan* p : {prefill_, plain_, given_})
      if (p) api_->plan_free(p);
    if (bm_) api_->close(bm_);
  }
  Run(const Run&) = delete;
  Run& operator=(const Run&) = delete;

  std::string error;  // empty: the backend took the model and its programs
  int position = 0;   // tokens in the sequence's state

  // Prefill `n` tokens; with `sample`, return the token it chose (else -1).
  int prefill(const int32_t* tokens, int n, bool sample) {
    if (api_->prefill(prefill_, seq_, tokens, n, sample ? &gen_ : nullptr) != 0) return fail("prefill");
    position += n;
    return sample ? read().tokens[0] : -1;
  }
  // A round from `anchor`'s row: plain (no drafts) or with the two given drafts; its result.
  flyx_round_result round(const std::vector<int32_t>& drafts = {}) {
    flyx_gen_params g = gen_;
    g.drafts = drafts.empty() ? nullptr : drafts.data();
    g.n_drafts = int32_t(drafts.size());
    g.drafts_at = position + 1;
    if (api_->launch(drafts.empty() ? plain_ : given_, seq_, &g) != 0) return fail("launch"), flyx_round_result{};
    const flyx_round_result r = read();
    position = r.position;
    return r;
  }
  // Row `row`'s logits in the last round.
  Vec logits(int row) {
    std::vector<float> f(kVocab);
    if (api_->logits(seq_, row, f.data()) != 0) return fail("logits"), Vec(kVocab, 0.0);
    return Vec(f.begin(), f.end());
  }
  bool rewind(int pos, int anchor) {
    if (api_->rewind(seq_, pos, anchor) != 1) return fail("rewind"), false;
    position = pos;
    return true;
  }

 private:
  int fail(const char* what) {
    if (error.empty()) error = std::string(what) + ": " + api_->last_error();
    return -1;
  }
  flyx_round_result read() {
    flyx_round_result r{};
    if (api_->read(seq_, &r) != 0) fail("read");
    return r;
  }

  const flyx_backend_api* api_;
  flyx_bmodel* bm_ = nullptr;
  flyx_plan *prefill_ = nullptr, *plain_ = nullptr, *given_ = nullptr;
  flyx_seq* seq_ = nullptr;
  flyx_gen_params gen_{};
};

// The largest |a - b| over 1 + |b|: float32 logits against float64 ones.
double error(const Vec& a, const Vec& b) {
  double e = 0;
  for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::abs(a[i] - b[i]) / (1.0 + std::abs(b[i])));
  return e;
}

std::string sci(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%.3g", v);
  return s;
}

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

void run_model(const flyx_backend_api* api, int updates, int nk, int nv) {
  const std::string at = "updates " + std::to_string(updates) + ", " + std::to_string(nk) + " key and " +
                         std::to_string(nv) + " value heads: ";
  const GdpModel model(updates, nk, nv, 20261219u + uint64_t(updates));
  constexpr double kTol = 2e-6;  // the logits come back as float32
  Run one(api, model), two(api, model);
  if (!one.error.empty() || !two.error.empty()) {
    check(false, at + "the backend runs it (" + one.error + two.error + ")");
    return;
  }
  Reference ref(model);
  std::mt19937_64 rng(7);
  std::vector<int32_t> prompt(11);
  for (int32_t& t : prompt) t = int32_t(rng() % kVocab);
  Vec want;
  for (const int32_t t : prompt) want = ref.step(t);
  // one pass, and two (5 rows, then 6)
  const int anchor = one.prefill(prompt.data(), 11, true);
  two.prefill(prompt.data(), 5, false);
  const int anchor2 = two.prefill(prompt.data() + 5, 6, true);
  check(anchor == argmax(want) && anchor2 == anchor,
        at + "the prompt's next token is the formulas' in one pass and in two");
  int a = anchor;
  double worst = 0;
  bool same = true;
  for (int i = 0; i < 4; ++i) {  // plain rounds: each folds its row at commit
    const flyx_round_result r = one.round(), r2 = two.round();
    want = ref.step(a);
    const Vec got = one.logits(0), got2 = two.logits(0);
    worst = std::max(worst, error(got, want));
    same = same && same_bits(got, got2) && r.tokens[0] == r2.tokens[0];
    check(r.n_tokens == 1 && r.tokens[0] == argmax(want), at + "plain round " + std::to_string(i) +
                                                             ": the formulas' token");
    a = r.tokens[0];
  }
  check(worst <= kTol, at + "plain rounds: the formulas' logits (max error " + sci(worst) + ")");
  check(same, at + "plain rounds after a prompt in two passes: the bits of one pass's");
  {  // two given drafts, the first accepted: the anchor's and the first draft's rows folded
    Reference ahead = ref;
    const Vec la = ahead.step(a);
    const int d1 = argmax(la);
    const Vec l1 = ahead.step(d1);
    const int d2 = (argmax(l1) + 1) % kVocab;
    const Vec l2 = ahead.step(d2);
    const flyx_round_result r = one.round({d1, d2});
    const double e = std::max({error(one.logits(0), la), error(one.logits(1), l1), error(one.logits(2), l2)});
    check(r.n_accepted == 1 && r.n_tokens == 2 && r.tokens[0] == d1 && r.tokens[1] == argmax(l1),
          at + "a round of two given drafts takes the first and the formulas' token after it");
    check(e <= kTol, at + "its three rows: the formulas' logits (max error " + sci(e) + ")");
    ref.step(a);
    want = ref.step(d1);
    a = r.tokens[1];
    const flyx_round_result next = one.round();  // from the state of the two rows folded
    want = ref.step(a);
    check(error(one.logits(0), want) <= kTol && next.tokens[0] == argmax(want),
          at + "the round after it: the formulas' logits and token (two rows folded at commit)");
    a = next.tokens[0];
  }
  {  // two given drafts, both accepted, then a rewind to the anchor's row alone
    Reference ahead = ref;
    const Vec la = ahead.step(a);
    const int d1 = argmax(la);
    const int d2 = argmax(ahead.step(d1));
    const int start = one.position;
    const flyx_round_result r = one.round({d1, d2});
    check(r.n_accepted == 2 && r.n_tokens == 3, at + "a round of two given drafts takes both");
    const int other = (d1 + 3) % kVocab;  // the token the sequence takes after the anchor instead
    check(one.rewind(start + 1, other), at + "a rewind to the round's first row is folded from its replay");
    ref.step(a);
    one.round();
    want = ref.step(other);
    check(error(one.logits(0), want) <= kTol, at + "the round after the rewind: the formulas' logits (one row of "
                                                   "three folded)");
  }
  check(ref.floored > 0 && ref.floored < ref.decays,
        at + "the floor raised " + std::to_string(ref.floored) + " of " + std::to_string(ref.decays) + " decays");
  const std::string errors = one.error + two.error;
  check(errors.empty(), at + "every call succeeds" + (errors.empty() ? "" : " (" + errors + ")"));
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err)) return std::fprintf(stderr, "cpu_ref: %s\n", err.c_str()), 1;
  run_model(api, 3, 2, 2);
  run_model(api, 1, 1, 2);
  return flyx::test::finish("cpu_ref_gdp_test");
}
