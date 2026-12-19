// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The float64 reference backend's gated delta product (ABI 142) run through the backend ABI against the formulas
// written out here: an embedding, one GDN block of 3 updates (two key and two value heads, keys of 32 and values of
// 16, q, k and v projected apart, a decay floor the decays reach, the gate before a norm per value head) and a head,
// random weights.  A prompt prefilled in one pass and in two gives the same bits; plain rounds (each folding its row
// at commit), a round of two given drafts of which one is accepted (two rows folded) and a rewind into a round of
// three rows (one folded) each continue from the state the formulas give.  The same with one update and one key head
// for two value heads.  A float32 backend also runs 3 updates on heads of 128 and 64 dims (the CUDA backend's prefill
// on gdn_chunk's pseudo-rows), fused and under fusion=0.
//
//   cpu_ref_gdp_test [BACKEND]   (cpu_ref; cuda: the CUDA backend's float32 kernels on weights whose values are bf16
//                                 values, which it holds exactly, against the same formulas)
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
#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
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
  int updates, nk, nv, dk, dv;  // dk, dv: a key's and a value's dims

  // bf16_values: every weight's value a bf16 value (a backend that holds its linears in bf16 holds them exactly).
  GdpModel(int u, int key_heads, int value_heads, uint64_t seed, bool bf16_values = false, int key_dim = kDk,
           int value_dim = kDv)
      : updates(u), nk(key_heads), nv(value_heads), dk(key_dim), dv(value_dim) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    auto fill = [&](int t, double lo, double hi) {
      for (float& e : data[size_t(t)]) e = float(lo + (hi - lo) * (U(rng) + 1.0) / 2.0);
      return t;
    };
    const double proj = 1.0 / std::sqrt(double(kHidden));
    const int K = nk * dk, V = nv * dv;
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed.hidden = kHidden;
    blocks[kEmbed].embed.vocab = kVocab;
    blocks[kEmbed].embed.table = fill(tensor(kVocab, kHidden), -1.0, 1.0);
    blocks[kGdn].kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = blocks[kGdn].gdn;
    g.hidden = kHidden, g.nk = nk, g.nv = nv, g.dk = dk, g.dv = dv, g.conv = kConv;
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
    s.nk = nk, s.nv = nv, s.dk = dk, s.dv = dv, s.conv = kConv;
    s.head_order = FLYX_GDN_HEADS_GROUPED;
    s.updates = u;
    states.push_back(s);
    if (bf16_values)
      for (std::vector<float>& t : data)
        for (float& e : t) e = bf16_value(e);
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kBlocks;
    desc.blocks = blocks.data();
  }

  // Element i of tensor t (row-major), as a double.
  double w(int t, size_t i) const { return double(data[size_t(t)][i]); }

 private:
  static float bf16_value(float f) {  // to nearest, ties to even (the values here are finite)
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, sizeof f);
    return f;
  }
};

double silu(double v) { return v / (1.0 + std::exp(-v)); }
double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
double softplus(double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); }

// The model token by token, as flyx_gdn_block's text in backend_abi.h says, in the order of operations of the Python
// reference's gated delta product (python/reference/flyx_ref/nemochonk.py _gdp: o = S q / sqrt(dk) after the steps).
class Reference {
 public:
  explicit Reference(const GdpModel& m)
      : m_(&m), S_(size_t(m.nv) * m.dv * m.dk, 0.0), win_(size_t(kConv - 1) * channels(), 0.0) {}

  int floored = 0, decays = 0;  // the decays the floor raised, of all

  // The logits after `token`, which the state then holds.
  Vec step(int token) {
    const GdpModel& m = *m_;
    const flyx_gdn_block& g = m.blocks[GdpModel::kGdn].gdn;
    const int u = m.updates, nk = m.nk, nv = m.nv, dk = m.dk, dv = m.dv, K = nk * dk, V = nv * dv, C = channels();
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
      l2(&conv[size_t(hk) * dk]);
      for (int j = 0; j < u; ++j) l2(&conv[size_t(K) + (size_t(j) * nk + hk) * dk]);
    }
    Vec y(static_cast<size_t>(V));
    for (int hv = 0; hv < nv; ++hv) {
      const int hk = hv / (nv / nk);  // FLYX_GDN_HEADS_GROUPED
      double gd = m.w(g.A_log, size_t(hv)) * softplus(a[size_t(hv)] + m.w(g.dt_bias, size_t(hv)));
      ++decays;
      if (gd < kFloor) gd = kFloor, ++floored;
      double* S = &S_[size_t(hv) * dv * dk];
      for (size_t e = 0; e < size_t(dv) * dk; ++e) S[e] *= std::exp(gd);
      for (int j = 0; j < u; ++j) {
        const double* k = &conv[size_t(K) + (size_t(j) * nk + hk) * dk];
        const double* v = &conv[size_t(K) + size_t(u) * K + (size_t(j) * nv + hv) * dv];
        const double beta = sigmoid(b[size_t(j) * nv + hv]);
        for (int r = 0; r < dv; ++r) {
          double err = v[r];
          for (int i = 0; i < dk; ++i) err -= S[size_t(r) * dk + i] * k[i];
          for (int i = 0; i < dk; ++i) S[size_t(r) * dk + i] += beta * err * k[i];
        }
      }
      const double* q = &conv[size_t(hk) * dk];
      Vec gated(static_cast<size_t>(dv));
      for (int r = 0; r < dv; ++r) {
        double o = 0;
        for (int i = 0; i < dk; ++i) o += S[size_t(r) * dk + i] * q[i];
        gated[size_t(r)] = o / std::sqrt(double(dk)) * silu(z[size_t(hv) * dv + r]);
      }
      rms(gated.data(), dv, g.out_norm.w, size_t(hv) * dv, &y[size_t(hv) * dv]);  // its head's weights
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
  int channels() const { return m_->nk * m_->dk + m_->updates * (m_->nk * m_->dk + m_->nv * m_->dv); }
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
  void l2(double* x) const {
    double ss = 0;
    for (int i = 0; i < m_->dk; ++i) ss += x[i] * x[i];
    for (int i = 0; i < m_->dk; ++i) x[i] /= std::sqrt(ss + kL2Eps);
  }

  const GdpModel* m_;
  Vec S_, win_;
};

int argmax(const Vec& v) { return int(std::max_element(v.begin(), v.end()) - v.begin()); }

constexpr int kPassRows = 16, kRoundRows = 3, kContext = 64;

// The resource plans of a backend that takes its weights through them (the CUDA backend's load): the model's three
// weight objects, every one resident, for prefill passes and for rounds.
struct Placed {
  flyx::plan::FlatResourcePlan prefill, round;
};

// Reserves and places the model's weights (embedding, the GDN block's, head) and enters prefill; empty or the error.
std::string place_resident(const flyx_backend_api* api, flyx_bmodel* bm, Placed* out) {
  using namespace flyx::interfaces;
  auto manifest = [](const std::vector<uint64_t>* sizes) {
    ResourceManifest m;
    auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int index) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, index};
      const size_t at = m.objects.size();
      o.bytes = sizes && at < sizes->size() && (*sizes)[at] > 0 ? (*sizes)[at] : uint64_t(1024);
      return m.add_object(o);
    };
    const int embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0);
    const int layer = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0);
    const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 1);
    auto step = [&](StepKind kind, const char* name, int visit, int object) {
      ResourceStep s;
      s.kind = kind;
      s.name = name;
      s.visit = visit;
      s.physical_layer = visit;
      s.uses.push_back({object, 0, m.objects[size_t(object)].bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s);
    };
    step(StepKind::embed, "embed", -1, embed);
    step(StepKind::layer, "L0", 0, layer);
    step(StepKind::head, "head", -1, head);
    return m;
  };
  auto resident = [](const ResourceManifest& m) {
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
    return wp;
  };
  auto failed = [&](const char* what) { return std::string(what) + ": " + api->last_error(); };
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = kPassRows;
  req.context = kContext;
  const flyx_node embed{FLYX_NODE_RUN, GdpModel::kEmbed, 0, 0};
  flyx_program pass{};
  pass.phase = FLYX_PHASE_PREFILL;
  pass.max_rows = kPassRows;
  pass.n_nodes = 1;
  pass.nodes = &embed;
  pass.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  uint64_t workspace = 0, carried_per_row = 0;
  if (api->prefill_workspace(bm, &pass, &workspace, &carried_per_row) != 0) return failed("prefill_workspace");
  // the objects' sizes as the backend holds them, then the plans of those
  const ResourceManifest probe_manifest = manifest(nullptr);
  const flyx::plan::WalkPlan probe_wp = resident(probe_manifest);
  const auto probe_walk = flyx::plan::walk(probe_manifest, probe_wp);
  std::vector<uint64_t> sizes(probe_manifest.objects.size(), 0);
  auto probe = flyx::plan::flatten_resource_plan(probe_manifest, probe_walk, req, workspace, nullptr, &probe_wp,
                                                 nullptr);
  flyx_res_layout reserve = probe.make_layout();
  reserve.out_object_bytes = sizes.data();
  if (api->reserve_resources(bm, &reserve) != 0) return failed("reserve_resources");
  const ResourceManifest m = manifest(&sizes);
  const flyx::plan::WalkPlan wp = resident(m);
  const auto walked = flyx::plan::walk(m, wp);
  out->prefill = flyx::plan::flatten_resource_plan(m, walked, req, workspace, nullptr, &wp, nullptr);
  const flyx_res_layout place = out->prefill.make_layout();
  if (api->place_weights(bm, &place) != 0) return failed("place_weights");
  if (api->enter_prefill(bm, out->prefill.c_pass()) != 0) return failed("enter_prefill");
  ManifestRequest round = req;
  round.phase = ManifestPhase::decode;
  round.rows = round.pass_rows = round.round_rows = kRoundRows;
  out->round = flyx::plan::flatten_resource_plan(m, walked, round, 0, nullptr, &wp, nullptr);
  return {};
}

class Run {
 public:
  // place: the backend takes its weights through resource plans (place_resident), entered before each prefill and
  // each round; options: the backend's ("key=value,...").
  Run(const flyx_backend_api* api, const GdpModel& m, bool place, const char* options = nullptr)
      : api_(api), place_(place) {
    flyx_open_options opts{};
    opts.options = options;
    if (api_->open(&m.desc, &opts, &bm_) != 0) {
      error = std::string("open: ") + api_->last_error();
      return;
    }
    if (place_) {
      error = place_resident(api_, bm_, &placed_);
      if (!error.empty()) return;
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
    p.phase = FLYX_PHASE_PREFILL, p.max_rows = kPassRows, p.n_nodes = 3, p.nodes = pre;
    flyx_program r{};
    r.phase = FLYX_PHASE_ROUND, r.max_rows = 1, r.n_nodes = 5, r.nodes = plain;
    flyx_program d{};
    d.phase = FLYX_PHASE_ROUND, d.width = 2, d.max_rows = kRoundRows, d.n_nodes = 6, d.nodes = given;
    if (api_->lower(bm_, &p, &prefill_) || api_->lower(bm_, &r, &plain_) || api_->lower(bm_, &d, &given_) ||
        api_->seq_new(bm_, kContext, &seq_))
      error = std::string("lower or seq_new: ") + api_->last_error();
    gen_.top_p = 1.f;
    gen_.limit = kContext;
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
    if (place_ && api_->enter_prefill(bm_, placed_.prefill.c_pass()) != 0) return fail("enter_prefill");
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
    if (place_ && api_->enter_decode(bm_, placed_.round.c_pass()) != 0)
      return fail("enter_decode"), flyx_round_result{};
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
  bool place_;
  Placed placed_;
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

// float32: the backend computes in float32 (the CUDA backend) on the model's weights as bf16 values.
void run_model(const flyx_backend_api* api, int updates, int nk, int nv, bool float32) {
  const std::string at = "updates " + std::to_string(updates) + ", " + std::to_string(nk) + " key and " +
                         std::to_string(nv) + " value heads: ";
  const GdpModel model(updates, nk, nv, 20261219u + uint64_t(updates), float32);
  // the logits come back as float32; a float32 backend's sums in their order besides
  const double kTol = float32 ? 2e-5 : 2e-6;
  Run one(api, model, float32), two(api, model, float32);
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

// A backend that prefills on gdn_chunk's pseudo-rows (the CUDA backend: dk 128, dv 64 on a GPU gdn_chunk_device
// takes; elsewhere the recurrence token by token): a prompt of 11 tokens in one pass (33 pseudo-rows, two chunks), its
// last row's logits and the plain rounds after it against the formulas within the chunked recurrence's tolerance
// (numerics.md: gdn_chunk, bf16 products), and under fusion=0 (gdn_conv and gdn_prep's token set spread into the rows)
// the bits of the fused pass (gdp_conv_prep).
void run_chunked(const flyx_backend_api* api) {
  const std::string at = "updates 3, 2 key and 2 value heads of 128 and 64 dims: ";
  const GdpModel model(3, 2, 2, 20261219u + 128u, true, 128, 64);
  const double kTol = 1e-2;
  Run fused(api, model, true), unfused(api, model, true, "fusion=0");
  if (!fused.error.empty() || !unfused.error.empty()) {
    check(false, at + "the backend runs it (" + fused.error + unfused.error + ")");
    return;
  }
  Reference ref(model);
  std::mt19937_64 rng(11);
  std::vector<int32_t> prompt(11);
  for (int32_t& t : prompt) t = int32_t(rng() % kVocab);
  Vec want;
  for (const int32_t t : prompt) want = ref.step(t);
  const int anchor = fused.prefill(prompt.data(), 11, true), anchor2 = unfused.prefill(prompt.data(), 11, true);
  const Vec got = fused.logits(0);
  check(error(got, want) <= kTol && anchor == argmax(want),
        at + "the prompt's last row: the formulas' logits (max error " + sci(error(got, want)) + ") and token");
  check(same_bits(unfused.logits(0), got) && anchor2 == anchor, at + "fusion=0: the fused pass's logits' bits");
  int a = anchor;
  double worst = 0;
  bool same = true;
  for (int i = 0; i < 4; ++i) {  // plain rounds from the pass's state
    const flyx_round_result r = fused.round(), r2 = unfused.round();
    want = ref.step(a);
    const Vec l = fused.logits(0);
    worst = std::max(worst, error(l, want));
    same = same && same_bits(unfused.logits(0), l) && r2.tokens[0] == r.tokens[0];
    check(r.n_tokens == 1 && r.tokens[0] == argmax(want), at + "plain round " + std::to_string(i) +
                                                             ": the formulas' token");
    a = r.tokens[0];
  }
  check(worst <= kTol, at + "plain rounds: the formulas' logits (max error " + sci(worst) + ")");
  check(same, at + "plain rounds under fusion=0: the fused pass's bits");
  const std::string errors = fused.error + unfused.error;
  check(errors.empty(), at + "every call succeeds" + (errors.empty() ? "" : " (" + errors + ")"));
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = argc > 1 ? argv[1] : "cpu_ref";
  const bool float32 = eo.backend != "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err))
    return std::fprintf(stderr, "%s: %s\n", eo.backend.c_str(), err.c_str()), 1;
  run_model(api, 3, 2, 2, float32);
  run_model(api, 1, 1, 2, float32);
  if (float32) run_chunked(api);
  return flyx::test::finish(float32 ? "cpu_ref_gdp_test " + eo.backend : std::string("cpu_ref_gdp_test"));
}
