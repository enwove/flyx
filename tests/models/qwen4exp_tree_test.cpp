// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4's model-private tree and no-spec manifests (models/qwen4exp/model_tree.h) on the tiny qwen4exp fixtures
// (tests/e2e/make_qwen4exp.py), opened without speculation and vision:
//   - every description weight claimed once (dense part, experts, embed, head and output_hc, or PLE table), every file
//     tensor's bytes covered once, the MTP layer's left out, a GGUF NVFP4 or F8_E4M3 matrix's calibration input scale
//     (NAME.input_scale, in GGUF's NAME.scale contract beside a claimed NAME.weight) the one tensor left unread, and
//     the rule itself on made-up tensors (check_input_scale_rule: other types, shapes, sizes, suffixes, orphans and a
//     read one stay faults);
//   - each attention layer's target cache: its K/V state's place among the description's non-draft K/V states (the
//     ABI 90 ordinal a session's geometry is indexed by), never its mixer's place (GDN layers count there);
//   - no 2-bit draft K/V and no recurrent_state objects: K/V exact on attention visits only (visit = layer), the GDN,
//     indexer and PLE states unpaged;
//   - those states (and a hosted QSA cache's K and V) as the session's fixed objects (check_fixed_objects): one each,
//     floors from the description, session-scoped keys stable across the session's manifests, never planned, held to
//     the session's own quote, reconciled by the ledger (tampered lists refused), states of another kind refused;
//   - prefill: absolute positions on every step of a continuation (pos_begin > 0) with a short last pass, and a fresh
//     prompt's K/V with nothing valid before it;
//   - decode: open()'s round program read against the trunk (and tampered ones refused), one-row rounds at live
//     positions (first, middle, last) and at the capacity, K/V read [0, pos + 1) and written [pos, pos + 1) in both
//     planes (FP8 with scales, binary16 without), the K/V and weight objects the prefill names (keys and bytes), no
//     graph object (unpaged_device pays its room);
//   - the session's K/V geometry (ManifestRequest::kv_geometry): paged caches of kv_cap slots (+32 and the +64 of a
//     no-spec session with wide rounds, FP8 and binary16), a session that does not own the paged K/V (its arena: no
//     objects), a hosted QSA cache (its visit's objects only dropped), homes mixed in one session (the dropped objects'
//     uses gone, everything else as the all-paged manifest's, placement and compute splits renumbered with them), and
//     kv_draft allowed without draft objects; the same homes under a frozen OFF mode (the shared builder states no
//     visit K/V, hosted still legal, a paged home refused, tiered still refused);
//   - refusals, each reason in ResourceManifest::refusal with no objects or steps: no geometry, a geometry of another
//     cache count (one a layer, one short), an unknown or tiered home, a hosted QSA cache without an indexer, no
//     kv_cap / rows_cap / wide_rows, a cache too small for the context, a pass past a hosted ring, other orders,
//     Mode B, speculation, kv_indexed, wider rounds, positions past the capacity and an unread round program;
//   - the ledger: paged objects as wide as the session's cache, every byte left out with its payer, refusals for a
//     cache of another width and missing facts;
//   - the fixed weights as objects: each PLE layer's key, value, conv and norms in its layer's dense object (the mixer
//     node's "PLE dense" block), output_hc's COLLAPSE in the head object, no fixed device set but the PLE table on
//     the card, and the ledger refusing a manifest that leaves either out of its owner's object (check_fixed_owners);
//   - expert groups of 1, 8 and all, with their prior; the step order; the workspace (an estimate),
//     its generic carve priced against the backend's (carve_prefill_workspace generic branch and
//     prefill_part_floats, QSA splits included) at short, prompt-length and wide passes and one decode row;
//   - Qwen4ManifestSource: its tree, its manifests as generate's, a trunk or a round program that does not read kept
//     as the refusal;
//   - open()'s Decoder: a request without a geometry refused with its reason through both overrides; with one, the
//     paged K/V objects generate_qwen4_manifest names;
//   - the native QSA selection (check_native_pricing), held to the kernel's count read from the trunk: each distinct
//     selection once in ResourceManifest::kv_indexers, on its layer's steps only (plain attention beside it none), the
//     in-place K/V reads past the dense prefix; ExactStepWorkModel's price of a step (flat past the dense prefix, the
//     stamp what prices, a 2-bit draft still Strata's) and calibration's helpers; cheaper than the same model without
//     its selection past the dense prefix and equal before it, through UnifiedPlanner's decode layout and plan(); a hosted
//     cache's quote (SessionKvGeometry::hosted_*_row_bytes) billed once for the model past the dense prefix only,
//     never a layout change.
//
//   qwen4exp_tree_test <qwen4exp assets dir> [a real Qwen4 GGUF's first shard: the same checks, opt-in, and the
//   session of --ctx 8192 --kv 16 --no-spec --ple disk --ple-hot-mb 0 --no-vision]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/step_work.h"
#include "core/plan/unified_planner.h"
#include "models/common/model_tree_builder.h"
#include "models/qwen4exp/model_tree.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::GeneratedManifest;
using interfaces::KvHome;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::PagedKvMode;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::SessionKvGeometry;
using interfaces::StepGranularity;
using interfaces::StepKind;
using models::qwen4exp::generate_qwen4_manifest;
using models::qwen4exp::Qwen4KvHome;
using models::qwen4exp::Qwen4Ledger;
using models::qwen4exp::Qwen4LedgerFacts;
using models::qwen4exp::Qwen4Manifest;
using models::qwen4exp::Qwen4ManifestSource;
using models::qwen4exp::Qwen4Trunk;
using models::qwen4exp::reconcile_qwen4_manifest;
using models::qwen4exp::TrunkLayer;
using Geometry = std::shared_ptr<const SessionKvGeometry>;

namespace {

// The session's capacity on the tiny files (max_ctx; req.context): every K/V object holds its cache's kv_cap slots.
constexpr int64_t kTinyCtx = 256;
// The rows a prompt pass writes at once (CUDA build_seq's default prefill width).
constexpr int kRowsCap = 256;

uint64_t weight_bytes(const flyx_model_desc& d, int w) {
  uint64_t b = 0;
  for (const flyx_tensor_view* v : {d.weights[w].t, d.weights[w].scale, d.weights[w].scale2})
    if (v) b += v->nbytes;
  return b;
}

std::string weight_name(const flyx_model_desc& d, int w) {
  return d.weights[w].t && d.weights[w].t->name ? d.weights[w].t->name : "#" + std::to_string(w);
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool has(const std::string& s, const std::string& p) { return s.find(p) != std::string::npos; }

int attention_layers(const Qwen4Trunk& t) {
  int n = 0;
  for (const TrunkLayer& L : t.layers) n += L.attention;
  return n;
}

// The geometry CUDA's build_seq gives a session of `max_ctx` without EAGLE-4 or DV (cap = max_ctx + max(2
// FLYX_MAX_ROWS, wide_rows)), every target cache at `home`.
Geometry session(const Qwen4Trunk& t, int64_t max_ctx, KvHome home = KvHome::paged, int wide_rows = FLYX_MAX_ROWS,
                 int rows_cap = kRowsCap) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = max_ctx + std::max(2 * FLYX_MAX_ROWS, wide_rows);
  g->rows_cap = rows_cap;
  g->wide_rows = wide_rows;
  g->cache_home.assign(t.kv_cache_layer.size(), home);
  return g;
}

// `g` with one cache's home changed.
Geometry with_home(const Geometry& g, int cache, KvHome home) {
  auto out = std::make_shared<SessionKvGeometry>(*g);
  out->cache_home[size_t(cache)] = home;
  return out;
}

ManifestRequest bound(ManifestRequest r, Geometry g) {
  r.kv_geometry = std::move(g);
  return r;
}

ManifestRequest continuation(int rows, int pass_rows, int64_t pos_begin, int64_t context = kTinyCtx) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = ManifestOrder::pass_by_pass;
  r.rows = rows;
  r.pass_rows = pass_rows;
  r.pos_begin = pos_begin;
  r.context = context;
  r.speculation = false;
  r.kv_draft = false;
  r.kv_indexed = false;
  return r;
}

// One plain round (core's: rows = pass_rows = round_rows = 1) at `pos` (0: the capacity case, at the context's end).
ManifestRequest round_at(int64_t pos, int64_t context, bool kv_fp8 = true) {
  ManifestRequest r;
  r.phase = ManifestPhase::decode;
  r.order = ManifestOrder::pass_by_pass;
  r.rows = 1;
  r.pass_rows = 1;
  r.round_rows = 1;
  r.pos_begin = pos;
  r.context = context;
  r.kv_fp8 = kv_fp8;
  return r;
}

// The PLE table read from disk (--ple disk --ple-hot-mb 0).
Qwen4LedgerFacts ple_disk() {
  Qwen4LedgerFacts f;
  f.ple_placement = FLYX_PLE_DISK;
  f.ple_hot_bytes = 0;
  return f;
}

// Refused with its reason in the manifest, and nothing else stated.
bool refused_with(const Qwen4Manifest& q, const std::string& because) {
  const ResourceManifest& man = q.gen.manifest;
  return q.refused() && has(man.refusal, because) && man.objects.empty() && man.steps.empty() &&
         q.gen.provenance.empty() && q.gen.step_splits.empty();
}

// Every description weight claimed exactly once by the trunk, and the claimed sum.
void check_claims(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t) {
  std::vector<int> count(size_t(d.n_weights), 0);
  auto add = [&](const std::vector<int>& ws) {
    for (int w : ws) ++count[size_t(w)];
  };
  add(t.embed_weights);
  add(t.head_weights);
  add(t.output_hc_weights);
  if (t.ple_table >= 0) ++count[size_t(t.ple_table)];
  for (const TrunkLayer& L : t.layers) {
    add(L.mixer_weights);
    add(L.ffn_weights);
    add(L.expert_weights);
    add(L.ple_weights);
  }
  int twice = 0, never = 0;
  for (int c : count) {
    twice += c > 1;
    never += c == 0;
  }
  check(twice == 0, m + ": no description weight claimed twice");
  check(never == 0 && t.unclaimed_weights.empty(),
        m + ": every description weight claimed (no-spec, no-vision): " + std::to_string(never) + " unclaimed");
  const std::string mtp = "blk." + std::to_string(t.layers.size()) + ".";
  int mtp_weights = 0;
  for (int w = 0; w < d.n_weights; ++w) mtp_weights += starts_with(weight_name(d, w), mtp);
  check(mtp_weights == 0, m + ": the MTP layer's weights are not in the description without speculation");
}
using TensorLookup = std::function<const flyx_tensor_view*(const std::string&)>;

// NAME.input_scale beside a GGUF NVFP4 or F8_E4M3 matrix NAME.weight: W4A4's and W8A8's calibrated input scale, which
// nothing reads (docs/design/gguf.md: inputs are rounded from each row's own values; models/model.cpp, Tables::weight,
// takes NAME.scale alone). Recognized only in the contract GGUF gives that matrix's NAME.scale: float32 [1], or [E]
// beside a 3D stack of E experts, of exactly that many bytes, beside a 2D or 3D NAME.weight of GGML NVFP4 or F8_E4M3
// in the same file. Any other tensor of that suffix (another weight type, no weight, another shape, count or size) is
// not one, and is held to coverage like every other.
bool calibration_input_scale(const std::string& name, const TensorLookup& tensor) {
  constexpr std::string_view kSuffix = ".input_scale";
  if (name.size() <= kSuffix.size() || !name.ends_with(kSuffix)) return false;
  const flyx_tensor_view* s = tensor(name);
  const flyx_tensor_view* w = tensor(name.substr(0, name.size() - kSuffix.size()) + ".weight");
  if (!s || !w) return false;
  if (w->dtype != FLYX_DT_GGML_NVFP4 && w->dtype != FLYX_DT_F8E4M3) return false;
  if (w->ndim != 2 && w->ndim != 3) return false;
  if (s->dtype != FLYX_DT_F32 || s->ndim != 1) return false;
  const int64_t n = s->shape[0];
  if (n != 1 && !(w->ndim == 3 && n == w->shape[0])) return false;
  return s->nbytes == uint64_t(n) * sizeof(float);
}

// A file's tensors against the description's views over them (byte spans from each tensor's start).
using Spans = std::vector<std::pair<uint64_t, uint64_t>>;
struct CoverageTally {
  int bad = 0;                   // a trunk tensor not covered exactly once (calibration input scales aside)
  int mtp_tensors = 0, mtp_hit = 0;
  int calibration = 0;           // calibration input scales set aside: unread, beside a claimed NAME.weight
  uint64_t calibration_bytes = 0;
  int calibration_read = 0;      // calibration input scales a description view reads (never allowed)
  std::vector<std::string> faults;
};

CoverageTally tally_coverage(const std::vector<std::string>& names, const TensorLookup& tensor,
                             std::map<std::string, Spans>& covered, const std::string& mtp) {
  CoverageTally out;
  auto spans_once = [](Spans& c, uint64_t bytes, uint64_t* sum, bool* overlap) {
    std::sort(c.begin(), c.end());
    *sum = 0;
    *overlap = false;
    for (size_t i = 0; i < c.size(); ++i) {
      *sum += c[i].second - c[i].first;
      if (i && c[i].first < c[i - 1].second) *overlap = true;
    }
    return !*overlap && *sum == bytes;
  };
  for (const std::string& n : names) {
    const flyx_tensor_view* v = tensor(n);
    if (!v) continue;
    Spans& c = covered[n];
    if (starts_with(n, mtp)) {
      ++out.mtp_tensors;
      out.mtp_hit += !c.empty();
      continue;
    }
    if (calibration_input_scale(n, tensor)) {
      const std::string weight = n.substr(0, n.size() - std::string_view(".input_scale").size()) + ".weight";
      const auto w = covered.find(weight);
      if (w != covered.end() && !w->second.empty()) {  // its matrix is the description's (held to once below)
        if (!c.empty()) {
          ++out.calibration_read;
          out.faults.push_back(n + " is a calibration input scale, read by the description");
        } else {
          ++out.calibration;
          out.calibration_bytes += v->nbytes;
        }
        continue;
      }
      // Beside a matrix the description does not claim: an orphan, held to coverage (and found uncovered).
    }
    uint64_t sum = 0;
    bool overlap = false;
    if (!spans_once(c, v->nbytes, &sum, &overlap)) {
      ++out.bad;
      out.faults.push_back(n + " covered " + std::to_string(sum) + " of " + std::to_string(v->nbytes) + " bytes" +
                           (overlap ? " (overlapping)" : ""));
    }
  }
  return out;
}

// The rule above on made-up tensors: what it sets aside, and that everything else stays held to coverage.
void check_input_scale_rule() {
  const std::string m = "input scale rule";
  auto view = [](const char* name, int32_t dtype, std::vector<int64_t> shape, uint64_t nbytes) {
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = dtype;
    v.ndim = int32_t(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) v.shape[i] = shape[i];
    v.nbytes = nbytes;
    return v;
  };
  constexpr int64_t E = 256;
  struct Files {
    std::map<std::string, flyx_tensor_view> t;
    TensorLookup lookup() const {
      return [this](const std::string& n) -> const flyx_tensor_view* {
        const auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
      };
    }
  };
  // The real NVFP4 file's expert stack: 3D GGML NVFP4 [E, 512, 2048], NAME.scale and NAME.input_scale float32 [E].
  auto expert_files = [&](int32_t weight_dtype) {
    Files f;
    f.t["blk.0.ffn_up_exps.weight"] = view("w", weight_dtype, {E, 512, 2048}, 4096);
    f.t["blk.0.ffn_up_exps.scale"] = view("s", FLYX_DT_F32, {E}, E * 4);
    f.t["blk.0.ffn_up_exps.input_scale"] = view("i", FLYX_DT_F32, {E}, E * 4);
    return f;
  };
  const std::string is = "blk.0.ffn_up_exps.input_scale";
  {
    const Files f = expert_files(FLYX_DT_GGML_NVFP4);
    check(calibration_input_scale(is, f.lookup()), m + ": GGML NVFP4 3D stack's [E] float32 input scale");
    check(calibration_input_scale(is, expert_files(FLYX_DT_F8E4M3).lookup()), m + ": F8_E4M3's too");
    check(!calibration_input_scale("blk.0.ffn_up_exps.scale", f.lookup()), m + ": NAME.scale is not one");
    check(!calibration_input_scale("blk.0.ffn_up_exps.weight", f.lookup()), m + ": NAME.weight is not one");
  }
  for (int32_t other : {int32_t(FLYX_DT_NVFP4), int32_t(FLYX_DT_GGML_Q8_0), int32_t(FLYX_DT_GGML_Q4_K),
                        int32_t(FLYX_DT_BF16), int32_t(FLYX_DT_F32)})
    check(!calibration_input_scale(is, expert_files(other).lookup()),
          m + ": not beside a weight of dtype " + std::to_string(other));
  {
    Files f;  // 2D: [1] only, never one an expert
    f.t["a.weight"] = view("w", FLYX_DT_GGML_NVFP4, {64, 128}, 4096);
    f.t["a.input_scale"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t["b.weight"] = view("w", FLYX_DT_GGML_NVFP4, {64, 128}, 4096);
    f.t["b.input_scale"] = view("i", FLYX_DT_F32, {64}, 256);
    f.t["c.weight"] = view("w", FLYX_DT_GGML_NVFP4, {128}, 64);
    f.t["c.input_scale"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t["d.weight"] = view("w", FLYX_DT_GGML_NVFP4, {2, 2, 64, 128}, 4096);
    f.t["d.input_scale"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t["e.scale"] = view("s", FLYX_DT_F32, {1}, 4);
    f.t["e.input_scale"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t["x.weight"] = view("w", FLYX_DT_GGML_NVFP4, {64, 128}, 4096);
    f.t["x.input_scales"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t["x.weight_scale_2"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t[".input_scale"] = view("i", FLYX_DT_F32, {1}, 4);
    f.t[".weight"] = view("w", FLYX_DT_GGML_NVFP4, {64, 128}, 4096);
    const TensorLookup l = f.lookup();
    check(calibration_input_scale("a.input_scale", l), m + ": a 2D matrix's [1]");
    check(!calibration_input_scale("b.input_scale", l), m + ": a 2D matrix's [rows] is not one");
    check(!calibration_input_scale("c.input_scale", l), m + ": a 1D weight's is not one");
    check(!calibration_input_scale("d.input_scale", l), m + ": a 4D weight's is not one");
    check(!calibration_input_scale("e.input_scale", l), m + ": without NAME.weight (NAME.scale alone) not one");
    check(!calibration_input_scale("x.input_scales", l) && !calibration_input_scale("x.weight_scale_2", l) &&
              !calibration_input_scale(".input_scale", l) && !calibration_input_scale("z.input_scale", l),
          m + ": other suffixes, an empty base and a missing tensor are not one");
  }
  {
    Files f = expert_files(FLYX_DT_GGML_NVFP4);
    f.t[is] = view("i", FLYX_DT_F32, {E / 2}, E * 2);
    check(!calibration_input_scale(is, f.lookup()), m + ": a count other than the stack's experts is not one");
    f.t[is] = view("i", FLYX_DT_F32, {E}, E * 4 + 4);
    check(!calibration_input_scale(is, f.lookup()), m + ": bytes other than its elements' is not one");
    f.t[is] = view("i", FLYX_DT_F16, {E}, E * 2);
    check(!calibration_input_scale(is, f.lookup()), m + ": not float32 is not one");
    f.t[is] = view("i", FLYX_DT_F32, {1, E}, E * 4);
    check(!calibration_input_scale(is, f.lookup()), m + ": 2D is not one");
  }

  // The tally: the expert stack's weight and scale claimed once, a plain F32 tensor claimed once.
  const std::string w = "blk.0.ffn_up_exps.weight", sc = "blk.0.ffn_up_exps.scale", plain = "blk.0.ssm_a";
  const std::vector<std::string> names = {w, sc, is, plain, "blk.1.ffn_up_exps.input_scale"};
  auto files = [&](int32_t weight_dtype) {
    Files f = expert_files(weight_dtype);
    f.t[plain] = view("p", FLYX_DT_F32, {32}, 128);
    f.t["blk.1.ffn_up_exps.weight"] = view("w", FLYX_DT_GGML_NVFP4, {E, 512, 2048}, 4096);  // the MTP layer's
    f.t["blk.1.ffn_up_exps.input_scale"] = view("i", FLYX_DT_F32, {E}, E * 4);
    return f;
  };
  auto claimed = [&]() {
    std::map<std::string, Spans> c;
    c[w] = {{0, 2048}, {2048, 4096}};  // two row views of a merged tensor
    c[sc] = {{0, E * 4}};
    c[plain] = {{0, 128}};
    return c;
  };
  const std::string mtp = "blk.1.";
  {
    const Files f = files(FLYX_DT_GGML_NVFP4);
    auto c = claimed();
    const CoverageTally t = tally_coverage(names, f.lookup(), c, mtp);
    check(t.bad == 0 && t.calibration == 1 && t.calibration_bytes == uint64_t(E * 4) && t.calibration_read == 0 &&
              t.mtp_tensors == 1 && t.mtp_hit == 0,
          m + ": an unread calibration input scale beside its claimed matrix set aside, nothing else");
  }
  {
    const Files f = files(FLYX_DT_GGML_NVFP4);
    auto c = claimed();
    c[is] = {{0, E * 4}};
    const CoverageTally t = tally_coverage(names, f.lookup(), c, mtp);
    check(t.calibration_read == 1 && t.calibration == 0, m + ": a calibration input scale read is a fault");
  }
  {
    const Files f = files(FLYX_DT_GGML_NVFP4);
    auto c = claimed();
    c.erase(w);
    const CoverageTally t = tally_coverage(names, f.lookup(), c, mtp);
    check(t.bad == 2 && t.calibration == 0, m + ": beside an unclaimed matrix, the input scale and matrix are faults");
  }
  {
    const Files f = files(FLYX_DT_GGML_Q8_0);
    auto c = claimed();
    const CoverageTally t = tally_coverage(names, f.lookup(), c, mtp);
    check(t.bad == 1 && t.calibration == 0, m + ": beside a Q8_0 matrix the input scale is held to coverage");
  }
  {
    const Files f = files(FLYX_DT_GGML_NVFP4);
    auto c = claimed();
    c.erase(sc);
    check(tally_coverage(names, f.lookup(), c, mtp).bad == 1, m + ": NAME.scale still covered once");
    c = claimed();
    c[w].push_back({1024, 1536});
    check(tally_coverage(names, f.lookup(), c, mtp).bad == 1, m + ": NAME.weight covered twice is a fault");
    c = claimed();
    c[w].pop_back();
    check(tally_coverage(names, f.lookup(), c, mtp).bad == 1, m + ": NAME.weight covered in part is a fault");
    c = claimed();
    c[plain] = {{0, 64}, {32, 128}};
    check(tally_coverage(names, f.lookup(), c, mtp).bad == 1, m + ": overlapping views are a fault");
    c = claimed();
    c["blk.1.ffn_up_exps.input_scale"] = {{0, 4}};
    check(tally_coverage(names, f.lookup(), c, mtp).mtp_hit == 1, m + ": an MTP tensor claimed is counted");
  }
  {
    Files f = files(FLYX_DT_GGML_NVFP4);
    f.t["blk.0.ffn_up_exps.input_scales"] = view("i", FLYX_DT_F32, {E}, E * 4);
    f.t["blk.0.ffn_up_exps.weight_scale_2"] = view("i", FLYX_DT_F32, {1}, 4);
    std::vector<std::string> more = names;
    more.push_back("blk.0.ffn_up_exps.input_scales");
    more.push_back("blk.0.ffn_up_exps.weight_scale_2");
    auto c = claimed();
    const CoverageTally t = tally_coverage(more, f.lookup(), c, mtp);
    check(t.bad == 2 && t.calibration == 1, m + ": unknown suffixes uncovered stay faults");
  }
}

// Every file tensor's bytes covered exactly once by the claimed weights' views (row views of merged tensors
// included), the MTP layer's not at all; a GGUF NVFP4 or F8_E4M3 matrix's calibration input scale
// (calibration_input_scale) the one tensor set aside, and only unread beside a matrix the description claims.
void check_file_coverage(const std::string& m, const ModelFile& file, const flyx_model_desc& d, size_t layers) {
  struct Range {
    const uint8_t* begin;
    const uint8_t* end;
    std::string name;
  };
  std::vector<Range> ranges;
  std::vector<std::string> names;
  for (const std::string& n : file.tensor_names()) {
    const flyx_tensor_view* v = file.tensor(n);
    if (!v || !v->data) continue;
    const auto* b = static_cast<const uint8_t*>(v->data);
    ranges.push_back({b, b + v->nbytes, n});
    names.push_back(n);
  }
  std::map<std::string, Spans> covered;
  int unmapped = 0;
  for (int w = 0; w < d.n_weights; ++w) {
    for (const flyx_tensor_view* v : {d.weights[w].t, d.weights[w].scale, d.weights[w].scale2}) {
      if (!v || v->nbytes == 0) continue;
      const auto* b = static_cast<const uint8_t*>(v->data);
      const auto* e = b + v->nbytes;
      const auto at = std::find_if(ranges.begin(), ranges.end(),
                                   [&](const Range& r) { return b >= r.begin && e <= r.end; });
      if (at == ranges.end()) {
        if (++unmapped <= 5) std::printf("  %s: %s is not a view of the file\n", m.c_str(), weight_name(d, w).c_str());
        continue;
      }
      covered[at->name].push_back({uint64_t(b - at->begin), uint64_t(e - at->begin)});
    }
  }
  check(unmapped == 0, m + ": every weight view lies in a file tensor");
  const std::string mtp = "blk." + std::to_string(layers) + ".";
  const CoverageTally t =
      tally_coverage(names, [&](const std::string& n) { return file.tensor(n); }, covered, mtp);
  for (size_t i = 0; i < t.faults.size() && i < 5; ++i) std::printf("  %s: %s\n", m.c_str(), t.faults[i].c_str());
  if (t.calibration)
    std::printf("  %s: %d calibration input scales (%llu bytes) beside claimed NVFP4/F8_E4M3 matrices, unread\n",
                m.c_str(), t.calibration, (unsigned long long)t.calibration_bytes);
  check(t.bad == 0, m + ": every trunk tensor of the file covered once (calibration input scales aside)");
  check(t.calibration_read == 0, m + ": no calibration input scale read by the description");
  check(t.mtp_hit == 0, m + ": no MTP tensor (" + std::to_string(t.mtp_tensors) + " in the file) claimed");
}

void check_tree(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t, const ModuleNode& tree) {
  const auto unfolded = models::common::unfold_model_tree(tree);
  check(unfolded.visits.size() == t.layers.size(), m + ": one visit a layer");
  int kv_on_attention = 0, bad_state = 0;
  for (size_t v = 0; v < unfolded.visits.size(); ++v) {
    const auto& uv = unfolded.visits[v];
    const TrunkLayer& L = t.layers[v];
    check(uv.physical_layer == int(v), m + ": visit " + std::to_string(v) + " is layer " + std::to_string(v));
    check(uv.attn_node && uv.attn_node->kind == (L.attention ? ModuleKind::attention : ModuleKind::gdn),
          m + ": visit " + std::to_string(v) + "'s mixer node is its block's kind");
    kv_on_attention += uv.has_kv && L.attention;
    bad_state += uv.has_kv != L.attention || uv.has_kv_draft || uv.has_recurrent;
    if (L.attention) {
      const flyx_state& s = d.states[L.kv_state];
      check(uv.kv_spec.n_kv == s.n_kv && uv.kv_spec.head_dim == s.head_dim && uv.kv_spec.window == s.window,
            m + ": layer " + std::to_string(v) + "'s K/V as its state");
    }
  }
  check(bad_state == 0, m + ": K/V on attention visits only, no draft K/V, no recurrent state");
  check(kv_on_attention > 0, m + ": the fixture has attention layers");
  // The fixed weights' owners: a PLE layer's mixer node holds its PLE weights (a dense block beside the mixer's), the
  // head node's one block is the head object, output_hc's COLLAPSE with the head's own.
  int ple_nodes = 0;
  for (size_t v = 0; v < unfolded.visits.size(); ++v) {
    const TrunkLayer& L = t.layers[v];
    const ModuleNode* mixer = unfolded.visits[v].attn_node;
    uint64_t ple = 0, dense = 0;
    for (const auto& w : mixer ? mixer->weights : std::vector<interfaces::WeightBlock>{}) {
      check(w.kind == ObjectKind::dense_weights, m + ": the mixer node holds dense weights only");
      dense += w.bytes;
      if (w.name.find("PLE") != std::string::npos) ple += w.bytes;
    }
    ple_nodes += ple > 0;
    check(ple == L.ple_bytes && dense == L.mixer_bytes + L.ple_bytes,
          m + ": layer " + std::to_string(v) + "'s mixer node holds its PLE weights (" + std::to_string(ple) + " of " +
              std::to_string(L.ple_bytes) + ") beside the mixer's");
  }
  int ple_layers = 0;
  for (const TrunkLayer& L : t.layers) ple_layers += L.ple >= 0 && L.ple_bytes > 0;
  check(ple_nodes == ple_layers, m + ": every PLE layer's weights on its own mixer node");
  check(unfolded.head_node && unfolded.head_node->weights.size() == 1 &&
            unfolded.head_node->weights[0].bytes == t.head_bytes + t.output_hc_bytes &&
            t.head_object_bytes() == t.head_bytes + t.output_hc_bytes,
        m + ": the head node's block is the head object: the head's own and output_hc's");
}

// Each attention layer's target cache, counted from the description's states (not from the trunk's layers): the
// non-draft K/V states before its own; every target cache one layer's; apart from the mixer ordinal wherever a GDN
// layer comes first.
void check_cache_ordinals(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t) {
  int target = 0;
  for (int s = 0; s < d.n_states; ++s) target += d.states[s].kind == FLYX_STATE_KV && !d.states[s].draft;
  check(int(t.kv_cache_layer.size()) == target,
        m + ": one geometry entry a target cache (" + std::to_string(t.kv_cache_layer.size()) + " of " +
            std::to_string(target) + ")");
  bool ordinals = true, inverse = true;
  int gdn_seen = 0, apart = 0, want_apart = 0;
  for (const TrunkLayer& L : t.layers) {
    if (!L.attention) {
      gdn_seen += 1;
      ordinals = ordinals && L.kv_cache == -1;
      continue;
    }
    int before = 0;
    for (int s = 0; s < L.kv_state; ++s) before += d.states[s].kind == FLYX_STATE_KV && !d.states[s].draft;
    ordinals = ordinals && L.kv_cache == before;
    inverse = inverse && L.kv_cache >= 0 && size_t(L.kv_cache) < t.kv_cache_layer.size() &&
              t.kv_cache_layer[size_t(L.kv_cache)] == L.layer;
    apart += L.kv_cache != L.mixer_ordinal;
    want_apart += gdn_seen > 0;
  }
  check(ordinals, m + ": each attention layer's cache is its K/V state's place among the non-draft K/V states");
  check(inverse && std::all_of(t.kv_cache_layer.begin(), t.kv_cache_layer.end(), [](int l) { return l >= 0; }),
        m + ": every target cache read by one trunk layer");
  check(apart == want_apart && (gdn_seen == 0 || apart > 0),
        m + ": the cache ordinal is not the mixer ordinal after GDN layers (" + std::to_string(apart) + " apart)");
}

uint64_t sum_kind(const ResourceManifest& man, ObjectKind k) {
  uint64_t s = 0;
  for (const auto& o : man.objects)
    if (o.kind == k) s += o.bytes;
  return s;
}

int count_kind(const ResourceManifest& man, ObjectKind k) {
  int n = 0;
  for (const auto& o : man.objects) n += o.kind == k;
  return n;
}

bool is_weight(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights;
}

// key -> bytes of the objects of one kind family.
std::map<uint64_t, uint64_t> keyed(const ResourceManifest& man, bool weights) {
  std::map<uint64_t, uint64_t> out;
  for (const auto& o : man.objects)
    if (weights ? is_weight(o.kind) : o.kind == ObjectKind::kv_exact) out[o.key] = o.bytes;
  return out;
}

// A manifest generated with some objects left out against the one generated with all of them (the same request on an
// all-paged geometry): the same objects but the left-out ones, in order, renumbered; every step's uses the same but
// the left-out ones'; provenance, compute splits and placement renumbered with them.
void check_left_out(const std::string& m, const GeneratedManifest& got, const GeneratedManifest& all,
                    const std::vector<Qwen4KvHome>& home) {
  auto out_of = [&](const ResourceObject& o) {
    return o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
           home[size_t(o.owner.index)] != Qwen4KvHome::paged_object;
  };
  std::vector<uint64_t> want_keys, got_keys;
  for (const auto& o : all.manifest.objects)
    if (!out_of(o)) want_keys.push_back(o.key);
  for (const auto& o : got.manifest.objects) got_keys.push_back(o.key);
  check(!want_keys.empty() && got_keys == want_keys, m + ": the objects but the left-out K/V, in order");
  bool ids = got.provenance.size() == got.manifest.objects.size();
  for (size_t i = 0; i < got.manifest.objects.size() && ids; ++i)
    ids = got.manifest.objects[i].id == int(i) && got.provenance[i].object_id == int(i);
  check(ids, m + ": ids and provenance renumbered in order");
  using Use = std::tuple<uint64_t, int, uint64_t, int, uint64_t, uint64_t, uint64_t, uint64_t>;
  auto uses = [](const GeneratedManifest& g, size_t s, const auto& keep) {
    std::vector<Use> out;
    for (const auto& u : g.manifest.steps[s].uses) {
      const ResourceObject& o = g.manifest.objects[size_t(u.object)];
      if (keep(o))
        out.push_back({o.key, u.slice, u.bytes, int(u.access), u.write_bytes, u.read_in_place_bytes, u.offset,
                       u.write_offset});
    }
    return out;
  };
  bool steps = got.manifest.steps.size() == all.manifest.steps.size();
  for (size_t s = 0; s < got.manifest.steps.size() && steps; ++s)
    steps = uses(got, s, [](const ResourceObject&) { return true; }) ==
            uses(all, s, [&](const ResourceObject& o) { return !out_of(o); });
  check(steps, m + ": every step's uses but the left-out K/V's, the same");
  bool splits = got.step_splits.size() == all.step_splits.size();
  for (size_t s = 0; s < got.step_splits.size() && splits; ++s) {
    auto keys = [](const GeneratedManifest& g, const std::vector<int>& ids) {
      std::vector<uint64_t> out;
      for (int id : ids) out.push_back(g.manifest.objects[size_t(id)].key);
      return out;
    };
    splits = keys(got, got.step_splits[s].gpu_objects) == keys(all, all.step_splits[s].gpu_objects) &&
             keys(got, got.step_splits[s].cpu_objects) == keys(all, all.step_splits[s].cpu_objects);
  }
  check(splits, m + ": compute splits name the same objects");
  bool placement = got.placement.locations.size() == (all.placement.locations.empty() ? 0 : got_keys.size()) &&
                   got.placement.hold_between_uses.size() == got.placement.locations.size();
  for (size_t i = 0, j = 0; placement && i < all.manifest.objects.size(); ++i) {
    if (out_of(all.manifest.objects[i])) continue;
    if (!all.placement.locations.empty())
      placement = got.placement.locations[j] == all.placement.locations[i] &&
                  got.placement.hold_between_uses[j] == all.placement.hold_between_uses[i];
    ++j;
  }
  check(placement, m + ": placement renumbered with the objects");
}

// The weights the CUDA backend used to keep resident outside every object (each PLE layer's key, value, conv and
// norms; output_hc's COLLAPSE): the ledger names each in its owner's object, and refuses a manifest that leaves them
// out of it -- the old accounting, the layer's dense object of its mixer and FFN alone with the rest a fixed set --
// or that moves them to another owner, whatever the total.
void check_fixed_owners(const std::string& m, const Qwen4Trunk& t, const Qwen4Manifest& q, const ManifestRequest& req,
                        const Qwen4Ledger& led) {
  int ple_lines = 0, hc_lines = 0;
  for (const auto& e : led.entries) {
    if (e.what.find("PLE weights") != std::string::npos)
      ple_lines += e.known && e.payer.find("dense_weights object of layer") != std::string::npos;
    if (e.what.find("output_hc") != std::string::npos)
      hc_lines += e.known && e.bytes == t.output_hc_bytes && e.payer.find("head_weights object") != std::string::npos;
    check(e.what.find("fixed set") == std::string::npos, m + ": no fixed-set line in the ledger: " + e.what);
  }
  int ple_layers = 0;
  for (const TrunkLayer& L : t.layers) ple_layers += L.ple >= 0;
  check(ple_lines == ple_layers, m + ": each PLE layer's weights on its layer's dense object in the ledger");
  check(hc_lines == (t.output_hc >= 0 ? 1 : 0), m + ": output_hc's weights on the head object in the ledger");

  auto tampered = [&](const std::function<void(ResourceManifest&)>& edit) {
    Qwen4Manifest x = q;
    edit(x.gen.manifest);
    return reconcile_qwen4_manifest(x, t, req, ple_disk());
  };
  for (const TrunkLayer& L : t.layers) {
    if (L.ple < 0 || L.ple_bytes == 0) continue;
    const std::string at = m + " L" + std::to_string(L.layer);
    // The old accounting: the PLE weights out of the layer's object (a fixed set the plan adds apart).
    const Qwen4Ledger old = tampered([&](ResourceManifest& man) {
      for (auto& o : man.objects)
        if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer && o.owner.index == L.layer)
          o.bytes -= L.ple_bytes;
    });
    check(!old.ok && has(old.reason, "dense_weights object"),
          at + ": a dense object without the layer's PLE weights is refused: " + old.reason);
    // The same total on another owner: the PLE weights on the head object.
    const Qwen4Ledger moved = tampered([&](ResourceManifest& man) {
      for (auto& o : man.objects) {
        if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer && o.owner.index == L.layer)
          o.bytes -= L.ple_bytes;
        if (o.kind == ObjectKind::head_weights) o.bytes += L.ple_bytes;
      }
    });
    check(!moved.ok, at + ": the PLE weights on another object (same total) are refused");
  }
  if (t.output_hc >= 0 && t.output_hc_bytes > 0) {
    const Qwen4Ledger old = tampered([&](ResourceManifest& man) {
      for (auto& o : man.objects)
        if (o.kind == ObjectKind::head_weights) o.bytes -= t.output_hc_bytes;
    });
    check(!old.ok && has(old.reason, "output_hc"), m + ": a head object without output_hc is refused: " + old.reason);
    const Qwen4Ledger moved = tampered([&](ResourceManifest& man) {
      bool once = false;
      for (auto& o : man.objects) {
        if (o.kind == ObjectKind::head_weights) o.bytes -= t.output_hc_bytes;
        if (!once && o.kind == ObjectKind::dense_weights) o.bytes += t.output_hc_bytes, once = true;
      }
    });
    check(!moved.ok, m + ": output_hc's weights on a layer's object (same total) are refused");
  }
}

void check_manifest(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t, const ModuleNode& tree) {
  const int rows = 37, pass = 16;
  const int64_t pos0 = 11;
  const Geometry geo = session(t, kTinyCtx);
  const ManifestRequest req = bound(continuation(rows, pass, pos0), geo);
  ManifestGenOptions opts;
  const Qwen4Manifest q = generate_qwen4_manifest(tree, t, req, opts);
  check(!q.refused(), m + ": the manifest is generated: " + q.reason());
  if (q.refused()) return;
  const ResourceManifest& man = q.gen.manifest;
  const int V = int(t.layers.size());
  check(man.visits == V, m + ": manifest visits = layers");
  check(q.geometry == geo, m + ": the manifest keeps the request's geometry");
  for (const TrunkLayer& L : t.layers)
    check(L.mixer_ordinal == L.layer, m + ": layer " + std::to_string(L.layer) +
                                          "'s mixer is the description's mixer " + std::to_string(L.mixer_ordinal));

  // Objects: no draft K/V, no recurrent state, no drafter or taps.
  int banned = 0;
  for (const auto& o : man.objects)
    banned += o.kind == ObjectKind::kv_draft || o.kind == ObjectKind::recurrent_state ||
              o.kind == ObjectKind::feature_tap || o.kind == ObjectKind::drafter_weights ||
              o.kind == ObjectKind::graph;
  check(banned == 0, m + ": no kv_draft, recurrent_state, feature_tap, drafter or graph objects");

  // Weights: dense part 0 = mixer + FFN dense per layer; experts in groups of 8; embed; head.
  uint64_t all_weights = 0;
  for (int w = 0; w < d.n_weights; ++w) all_weights += weight_bytes(d, w);
  const uint64_t declared = sum_kind(man, ObjectKind::dense_weights) + sum_kind(man, ObjectKind::expert_group) +
                            sum_kind(man, ObjectKind::embed_weights) + sum_kind(man, ObjectKind::head_weights);
  check(declared + t.ple_table_bytes == all_weights,
        m + ": manifest weights + PLE table = every description weight's bytes, no fixed set beside them (" +
            std::to_string(declared) + " + " + std::to_string(t.ple_table_bytes) + " vs " +
            std::to_string(all_weights) + ")");
  check(count_kind(man, ObjectKind::head_weights) == 1 &&
            sum_kind(man, ObjectKind::head_weights) == t.head_bytes + t.output_hc_bytes,
        m + ": one head object of the head's own and output_hc's bytes");
  for (const TrunkLayer& L : t.layers) {
    const std::string at = m + " L" + std::to_string(L.layer);
    int dense = 0;
    uint64_t dense_bytes = 0, exp_bytes = 0;
    double prior = 0;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto& o : man.objects) {
      if (o.owner.kind != OwnerKind::layer || o.owner.index != L.layer) continue;
      if (o.kind == ObjectKind::dense_weights) {
        ++dense;
        dense_bytes = o.bytes;
        check(o.part == 0, at + ": dense object is part 0");
      } else if (o.kind == ObjectKind::expert_group) {
        exp_bytes += o.bytes;
        prior += o.prior_heat;
        ranges.push_back({o.expert_first, o.expert_count});
      }
    }
    check(dense == 1 && dense_bytes == L.ple_bytes + L.mixer_bytes + L.ffn_bytes && dense_bytes == L.dense_bytes(),
          at + ": one dense object of the PLE, HC mixes, mixer and FFN dense (as weight_layers)");
    if (L.moe) {
      check(exp_bytes == L.expert_bytes, at + ": expert groups hold every routed byte");
      check(int(ranges.size()) == (L.n_experts + 7) / 8, at + ": experts in groups of 8");
      uint32_t next = 0;
      bool contiguous = true;
      for (const auto& [first, n] : ranges) {
        contiguous = contiguous && first == next && n > 0;
        next = first + n;
      }
      check(contiguous && int(next) == L.n_experts, at + ": groups cover [0, E) in order");
      const double want = std::accumulate(L.expert_prior.begin(), L.expert_prior.end(), 0.0);
      check(prior == want, at + ": group priors sum to the layer's prior");
    }
  }

  // K/V: two objects (K, V) per attention visit, owner = visit = layer, sized FP8 with scales over the session cache's
  // kv_cap (max_ctx + 2 FLYX_MAX_ROWS here), earlier positions valid on the host before step 0.
  check(geo->kv_cap == req.context + 2 * FLYX_MAX_ROWS, m + ": the session's cache is max_ctx + 2 FLYX_MAX_ROWS");
  for (const TrunkLayer& L : t.layers) {
    int kv = 0;
    for (const auto& o : man.objects) {
      if (o.kind != ObjectKind::kv_exact || o.owner.index != L.layer) continue;
      ++kv;
      check(o.owner.kind == OwnerKind::visit, m + ": K/V owned by its visit");
      const uint64_t row = uint64_t(L.n_kv) * uint64_t(L.head_dim) + uint64_t(L.n_kv) * 4;
      check(o.bytes == uint64_t(geo->kv_cap) * row, m + ": K/V plane = kv_cap x (FP8 row + scale)");
      check(o.prior_host_valid_bytes > 0, m + ": a continuation's K/V is valid before its first step");
    }
    check(kv == (L.attention ? 2 : 0), m + ": K and V on attention layers only (layer " + std::to_string(L.layer) + ")");
  }

  // Steps: per pass embed, every visit in order, head; positions absolute, the last pass short.
  const std::vector<int> passes = {16, 16, 5};
  size_t s = 0;
  bool order = man.steps.size() == passes.size() * size_t(V + 2);
  bool positions = true, rows_ok = true, ws_ok = true, kv_writes = true, hidden_ok = true;
  for (size_t c = 0; c < passes.size() && order; ++c) {
    const int64_t begin = pos0 + int64_t(c) * pass;
    for (int k = 0; k < V + 2 && order; ++k, ++s) {
      const auto& st = man.steps[s];
      const StepKind want = k == 0 ? StepKind::embed : k == V + 1 ? StepKind::head : StepKind::layer;
      order = order && st.kind == want && st.chunk == int(c) && (want != StepKind::layer || st.visit == k - 1);
      positions = positions && st.pos_begin == begin && st.stated_prefill();
      rows_ok = rows_ok && st.rows == passes[c];
      if (want == StepKind::layer) {
        const TrunkLayer& L = t.layers[size_t(k - 1)];
        ws_ok = ws_ok && st.workspace_bytes() > 0 && st.workspace_ops.size() == 1 &&
                st.workspace_ops[0].name.find("estimate") != std::string::npos;
        int kv_uses = 0, reads = 0, writes = 0;
        for (const auto& use : st.uses) {
          const auto& o = man.objects[size_t(use.object)];
          if (o.kind == ObjectKind::kv_exact) {
            ++kv_uses;
            const uint64_t prow = uint64_t(L.n_kv) * uint64_t(L.head_dim);
            const bool data_plane = use.offset == 0;
            if (data_plane)
              kv_writes = kv_writes && use.write_offset == uint64_t(begin) * prow &&
                          use.write_bytes == uint64_t(passes[c]) * prow &&
                          use.bytes == uint64_t(begin + passes[c]) * prow;
          } else if (o.kind == ObjectKind::row_result) {
            reads += use.access == Access::read;
            writes += use.access == Access::write;
          }
        }
        kv_writes = kv_writes && kv_uses == (L.attention ? 4 : 0);
        hidden_ok = hidden_ok && reads == 1 && writes == 1;
      }
    }
  }
  check(order, m + ": steps per pass: embed, visits 0..V-1, head");
  check(positions, m + ": every step states its pass's absolute position (11, 27, 43) as prefill");
  check(rows_ok, m + ": passes of 16, 16 and a 5-row tail");
  check(ws_ok, m + ": each layer step has one generic workspace op, labelled an estimate");
  check(kv_writes, m + ": attention steps read [0, pos_end) and write [pos_begin, pos_end) of K and V");
  check(hidden_ok, m + ": each layer step reads the previous rows and writes its own");

  if (man.steps.size() > size_t(V + 1)) {
    check(man.steps[size_t(V + 1)].workspace_bytes() > 0, m + ": the head step has workspace");
    check(man.steps[0].workspace_bytes() > 0 || !t.hc, m + ": the embedding step holds HC expand's workspace");
  }

  // A fresh prompt (pos_begin 0): nothing of its K/V is valid before its first step.
  {
    const Qwen4Manifest f = generate_qwen4_manifest(tree, t, bound(continuation(rows, pass, 0), geo), opts);
    bool none_valid = !f.refused() && count_kind(f.gen.manifest, ObjectKind::kv_exact) > 0;
    for (const auto& o : f.gen.manifest.objects)
      if (o.kind == ObjectKind::kv_exact) none_valid = none_valid && o.prior_host_valid_bytes == 0;
    check(none_valid, m + ": a fresh prompt's K/V has nothing valid before its first step");
    check(!f.refused() && keyed(f.gen.manifest, false) == keyed(man, false),
          m + ": a fresh prompt and a continuation of one session name the same K/V objects (keys, bytes)");
  }

  // The ledger: the PLE layer weights and output_hc in their owners' objects, the PLE table, the unpaged states and
  // the HC carry, each with its payer.
  const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, req, ple_disk());
  check(led.ok && led.missing_facts.empty(), m + ": the prefill ledger checks: " + led.reason);
  check(led.fixed_device_bytes == 0, m + ": no fixed device set with the PLE table off the card");
  check_fixed_owners(m, t, q, req, led);
  check(led.ple_table_host_bytes == 0, m + ": --ple disk --ple-hot-mb 0 keeps none of the table on the host");
  bool payers = !led.entries.empty();
  for (const auto& e : led.entries) payers = payers && !e.payer.empty() && (e.known || e.bytes == 0);
  check(payers, m + ": every ledger line names its payer (unknown bytes are the backend's)");
  int gdn = 0, index = 0, ple = 0;
  for (const TrunkLayer& L : t.layers) {
    gdn += !L.attention;
    index += L.qsa;
    ple += L.ple >= 0;
  }
  int states_ok = int(q.unpaged_states.size()) == gdn + index + ple;
  for (int si : q.unpaged_states) {
    const int k = d.states[si].kind;
    states_ok = states_ok && (k == FLYX_STATE_GDN || k == FLYX_STATE_INDEXER || k == FLYX_STATE_PLE);
  }
  check(states_ok, m + ": GDN, indexer and PLE states listed unpaged (" + std::to_string(gdn) + " + " +
                       std::to_string(index) + " + " + std::to_string(ple) + ")");
  size_t state_lines = 0;
  for (const auto& e : led.entries)
    state_lines += e.what.find(" state (state ") != std::string::npos && !e.known &&
                   e.payer.find("unpaged_device") != std::string::npos;
  check(state_lines == q.unpaged_states.size(), m + ": the ledger names each unpaged state's layer and payer");
  check(!t.hc || q.hc_pass_carry_bytes > 0, m + ": the HC residual carry is priced outside the manifest");
  check(!q.estimates.empty(), m + ": the estimates are named");

  // Expert groups of 1 and of E.
  for (int g : {1, 0}) {
    ManifestGenOptions o;
    const int E = t.layers.empty() ? 0 : t.layers[0].n_experts;
    if (E == 0) break;
    o.expert_group_size = g == 0 ? E : g;
    const Qwen4Manifest q2 = generate_qwen4_manifest(tree, t, req, o);
    int groups = 0;
    uint64_t bytes = 0;
    for (const auto& obj : q2.gen.manifest.objects)
      if (obj.kind == ObjectKind::expert_group && obj.owner.index == 0) {
        ++groups;
        bytes += obj.bytes;
      }
    check(!q2.refused() && groups == (g == 0 ? 1 : E) && bytes == t.layers[0].expert_bytes,
          m + ": expert group size " + std::to_string(o.expert_group_size) + " keeps every byte");
  }

  // A prior the tiny files do not carry (theirs come from a router fingerprint): each group's prior_heat is the sum
  // of its experts'.
  {
    Qwen4Trunk tp = t;
    for (TrunkLayer& L : tp.layers) {
      L.expert_prior.resize(size_t(L.n_experts));
      for (int e = 0; e < L.n_experts; ++e) L.expert_prior[size_t(e)] = uint16_t(e + 1 + 3 * L.layer);
    }
    const ModuleNode treep = models::qwen4exp::build_qwen4_model_tree(tp);
    const Qwen4Manifest qp = generate_qwen4_manifest(treep, tp, req, opts);
    int groups = 0;
    bool sums = !qp.refused();
    for (const auto& o : qp.gen.manifest.objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      ++groups;
      double want = 0;
      for (uint32_t e = o.expert_first; e < o.expert_first + o.expert_count; ++e) want += double(e + 1 + 3 * o.owner.index);
      sums = sums && o.prior_heat == want;
    }
    check(sums && groups > 0, m + ": each expert group carries its experts' prior");
  }

  // Disk PLE keeps its row cache on the host (none at 0 hot bytes); GPU puts the table in the fixed set.
  if (t.ple_table >= 0) {
    Qwen4LedgerFacts f = ple_disk();
    f.ple_placement = FLYX_PLE_DISK;
    f.ple_hot_bytes = 4096;
    const Qwen4Ledger h = reconcile_qwen4_manifest(q, t, req, f);
    check(h.ok && h.ple_table_host_bytes == std::min<uint64_t>(4096, t.ple_table_bytes),
          m + ": disk PLE: its row cache");
    f.ple_hot_bytes = 0;
    const Qwen4Ledger d = reconcile_qwen4_manifest(q, t, req, f);
    check(d.ok && d.ple_table_host_bytes == 0, m + ": disk PLE without a row cache: nothing on the host");
    f.ple_placement = FLYX_PLE_GPU;
    const Qwen4Ledger g = reconcile_qwen4_manifest(q, t, req, f);
    check(g.ok && g.fixed_device_bytes == t.ple_table_bytes, m + ": PLE on the GPU: its table alone is fixed");
  }
}

// One plain round's steps: embed, every visit, head, each of one row stated at `pos` as decode; the weights each step
// reads; K/V read [0, pos + 1) and written [pos, pos + 1) in its data plane and (FP8) its scale plane, on the visits
// whose K/V is a manifest object.
void check_round(const std::string& m, const Qwen4Trunk& t, const Qwen4Manifest& q, const ManifestRequest& req,
                 int64_t pos) {
  const ResourceManifest& man = q.gen.manifest;
  const int V = int(t.layers.size());
  const int64_t slots = q.geometry ? q.geometry->kv_cap : 0;
  bool order = man.steps.size() == size_t(V + 2);
  bool stated = true, kv_ok = slots > 0, weights_ok = true, hidden_ok = true;
  for (size_t s = 0; s < man.steps.size() && order; ++s) {
    const auto& st = man.steps[s];
    const int k = int(s);
    const StepKind want = k == 0 ? StepKind::embed : k == V + 1 ? StepKind::head : StepKind::layer;
    order = order && st.kind == want && st.rows == 1 && st.chunk == 0 && (want != StepKind::layer || st.visit == k - 1);
    stated = stated && st.phase == ManifestPhase::decode && st.pos_begin == pos && !st.stated_prefill();
    int dense = 0, experts = 0, embed = 0, head = 0, kv_uses = 0, reads = 0, writes = 0;
    const TrunkLayer* L = want == StepKind::layer ? &t.layers[size_t(k - 1)] : nullptr;
    for (const auto& use : st.uses) {
      const auto& o = man.objects[size_t(use.object)];
      dense += o.kind == ObjectKind::dense_weights;
      experts += o.kind == ObjectKind::expert_group;
      embed += o.kind == ObjectKind::embed_weights;
      head += o.kind == ObjectKind::head_weights;
      if (o.kind == ObjectKind::row_result) {
        reads += use.access == Access::read;
        writes += use.access == Access::write;
      }
      if (o.kind != ObjectKind::kv_exact || !L) continue;
      ++kv_uses;
      const bool fp8 = req.kv_fp8 && L->window == 0;
      const uint64_t prow = uint64_t(L->n_kv) * uint64_t(L->head_dim) * (fp8 ? 1 : 2);
      const uint64_t srow = fp8 ? uint64_t(L->n_kv) * 4 : 0;
      const bool scale_plane = use.offset != 0;
      const uint64_t base = scale_plane ? uint64_t(slots) * prow : 0, row = scale_plane ? srow : prow;
      kv_ok = kv_ok && o.owner.kind == OwnerKind::visit && o.owner.index == L->layer &&
              o.bytes == uint64_t(slots) * (prow + srow) && use.access == Access::read_write && use.offset == base &&
              use.bytes == uint64_t(pos + 1) * row && use.write_offset == base + uint64_t(pos) * row &&
              use.write_bytes == row;
    }
    if (want == StepKind::embed) weights_ok = weights_ok && embed == 1 && writes == 1;
    if (want == StepKind::head) weights_ok = weights_ok && head == 1 && reads == 1;
    if (L) {
      const bool paged = q.kv_home[size_t(L->layer)] == Qwen4KvHome::paged_object;
      const int planes = req.kv_fp8 && L->window == 0 ? 4 : 2;
      kv_ok = kv_ok && kv_uses == (paged ? planes : 0);
      weights_ok = weights_ok && dense == 1 && experts == (L->moe ? (L->n_experts + 7) / 8 : 0);
      hidden_ok = hidden_ok && reads == 1 && writes == 1;
    }
  }
  const std::string at = m + " round at " + std::to_string(pos) + " of " + std::to_string(req.context);
  check(order, at + ": embed, visits 0..V-1, head, one row each");
  check(stated, at + ": every step states the round's position as decode");
  check(weights_ok, at + ": embed, dense, expert groups and head read by their steps");
  check(kv_ok, at + ": K/V of kv_cap slots read [0, pos + 1) and written [pos, pos + 1) in each plane, paged visits only");
  check(hidden_ok, at + ": each layer step reads the previous row and writes its own");
}

// Homes mixed in one session (a hosted QSA cache, the arena's, the rest paged), prefill and decode, against the same
// requests on an all-paged geometry: only the objects of the visits not paged left out (with their uses), the
// placement and compute splits renumbered, each home's ledger line.  `t` holds three caches at least.
void check_mixed(const std::string& m, const Qwen4Trunk& t, const ModuleNode& tree, int64_t ctx, bool kv_fp8) {
  const TrunkLayer* hosted = nullptr;
  const TrunkLayer* arena = nullptr;
  for (const TrunkLayer& L : t.layers)
    if (L.attention && L.qsa && !hosted) hosted = &L;
  for (const TrunkLayer& L : t.layers)
    if (L.attention && &L != hosted && !arena) arena = &L;
  if (!hosted || !arena || attention_layers(t) < 3) {
    check(false, m + ": a trunk of three caches, one QSA");
    return;
  }
  const std::string at = m + " mixed ctx " + std::to_string(ctx) + (kv_fp8 ? " fp8" : " f16");
  const Geometry paged = session(t, ctx);
  const Geometry mixed = with_home(with_home(paged, hosted->kv_cache, KvHome::hosted_qsa), arena->kv_cache, KvHome::arena);
  if (!arena->qsa) {
    const Qwen4Manifest q = generate_qwen4_manifest(
        tree, t, bound(continuation(37, 16, 11, ctx), with_home(mixed, arena->kv_cache, KvHome::hosted_qsa)),
        ManifestGenOptions{});
    check(refused_with(q, "without an indexer"), at + ": a hosted QSA cache without an indexer refused: " + q.reason());
  }
  // Experts computed on the host, the K/V read from it: placement and compute splits name objects by id.
  interfaces::TreePlacementSpec spec;
  spec.default_location = ObjectLocation::resident;
  interfaces::TreePlacementRule experts_on_host;
  experts_on_host.object_kind = ObjectKind::expert_group;
  experts_on_host.location = ObjectLocation::host_compute;
  interfaces::TreePlacementRule kv_on_host;
  kv_on_host.object_kind = ObjectKind::kv_exact;
  kv_on_host.location = ObjectLocation::host_read;
  kv_on_host.hold_between_uses = 1;
  spec.rules = {experts_on_host, kv_on_host};
  ManifestRequest pre = continuation(37, 16, 11, ctx), dec = round_at(48, ctx, kv_fp8);
  pre.kv_fp8 = kv_fp8;
  for (const ManifestRequest& r : {pre, dec}) {
    const std::string here = at + (r.phase == ManifestPhase::decode ? " decode" : " prefill");
    const interfaces::TreePlacementSpec* const places[] = {nullptr, &spec};
    for (const interfaces::TreePlacementSpec* place : places) {
      const std::string there = here + (place ? " placed" : "");
      const Qwen4Manifest all = generate_qwen4_manifest(tree, t, bound(r, paged), ManifestGenOptions{}, place);
      const Qwen4Manifest q = generate_qwen4_manifest(tree, t, bound(r, mixed), ManifestGenOptions{}, place);
      check(!all.refused() && !q.refused(), there + ": generated: " + all.reason() + q.reason());
      if (all.refused() || q.refused()) continue;
      bool homes = true;
      for (const TrunkLayer& L : t.layers)
        homes = homes && q.kv_home[size_t(L.layer)] == (!L.attention    ? Qwen4KvHome::none
                                                        : &L == hosted ? Qwen4KvHome::hosted_qsa
                                                        : &L == arena  ? Qwen4KvHome::session_arena
                                                                       : Qwen4KvHome::paged_object);
      check(homes, there + ": each visit's home from its own cache's");
      check(count_kind(q.gen.manifest, ObjectKind::kv_exact) == 2 * (attention_layers(t) - 2),
            there + ": K/V objects on the paged visits only");
      check_left_out(there, q.gen, all.gen, q.kv_home);
      if (place) {
        bool located = q.gen.placement.locations.size() == q.gen.manifest.objects.size();
        for (size_t i = 0; located && i < q.gen.manifest.objects.size(); ++i) {
          const ObjectKind k = q.gen.manifest.objects[i].kind;
          located = q.gen.placement.locations[i] == (k == ObjectKind::expert_group ? ObjectLocation::host_compute
                                                     : k == ObjectKind::kv_exact   ? ObjectLocation::host_read
                                                                                   : ObjectLocation::resident);
        }
        int cpu = 0;
        for (const auto& sp : q.gen.step_splits)
          for (int id : sp.cpu_objects) cpu += q.gen.manifest.objects[size_t(id)].kind == ObjectKind::expert_group;
        check(located && cpu > 0, there + ": each object's placement its own after the K/V left out");
      }
      if (r.phase == ManifestPhase::decode && !place) check_round(there, t, q, r, 48);
      const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, r, ple_disk());
      int paged_lines = 0, arena_lines = 0, hosted_lines = 0;
      for (const auto& e : led.entries) {
        if (!has(e.what, " K/V")) continue;
        paged_lines += has(e.payer, "kv_exact objects") && e.known;
        arena_lines += has(e.what, "arena") && e.known && e.bytes > 0 && has(e.payer, "unpaged_device");
        hosted_lines += has(e.what, "hosted QSA") && !e.known && has(e.payer, "qsa_round_bytes");
      }
      check(led.ok && paged_lines == attention_layers(t) - 2 && arena_lines == 1 && hosted_lines == 1,
            there + ": the ledger names each home's payer: " + led.reason);
    }
  }
}

// A trunk of the fixture's own and two of its GDN layers turned into plain attention layers like its attention layer
// (synthetic: three caches in one session, which the tiny files do not have), with its tree.
Qwen4Trunk three_caches(const Qwen4Trunk& t) {
  Qwen4Trunk out = t;
  const TrunkLayer* a = nullptr;
  for (const TrunkLayer& L : t.layers)
    if (L.attention && !a) a = &L;
  int turned = 0;
  for (TrunkLayer& L : out.layers) {
    if (L.attention || turned == 2 || !a) continue;
    L.attention = true;
    L.qsa = false;
    L.n_heads = a->n_heads;
    L.n_kv = a->n_kv;
    L.head_dim = a->head_dim;
    L.window = 0;
    L.kv_state = -1;
    L.index_heads = L.index_dim = L.index_group = L.index_budget = 0;
    L.index_state = -1;
    L.gdn_nk = L.gdn_nv = L.gdn_dk = L.gdn_dv = L.gdn_conv = 0;
    L.gdn_state = -1;
    L.mixer_in = a->n_heads * a->head_dim * 2 + 2 * a->n_kv * a->head_dim;
    ++turned;
  }
  out.kv_cache_layer.clear();
  for (TrunkLayer& L : out.layers) {
    L.kv_cache = L.attention ? int(out.kv_cache_layer.size()) : -1;
    if (L.attention) out.kv_cache_layer.push_back(L.layer);
  }
  return out;
}

// Decode against the prefill of one session (max_ctx `ctx`, its cache padded for rounds of `wide_rows`, K/V in FP8 or
// binary16): the capacity case, live positions first to last, the same K/V and weight objects as the prefill, the
// ledger; with `facts`: a session that does not own the paged K/V (its arena), a hosted QSA cache, kv_draft allowed,
// and the decode refusals.
void check_decode(const std::string& m, const Qwen4Trunk& t, const ModuleNode& tree, int64_t ctx, bool kv_fp8,
                  bool facts, int wide_rows = FLYX_MAX_ROWS) {
  const std::string at = m + " ctx " + std::to_string(ctx) + (kv_fp8 ? " fp8" : " f16") + " +" +
                         std::to_string(std::max(2 * FLYX_MAX_ROWS, wide_rows));
  const Geometry geo = session(t, ctx, KvHome::paged, wide_rows);
  ManifestGenOptions opts;
  ManifestRequest pre = continuation(37, 16, 11, ctx);
  pre.kv_fp8 = kv_fp8;
  const Qwen4Manifest p = generate_qwen4_manifest(tree, t, bound(pre, geo), opts);
  check(!p.refused(), at + ": the prefill is generated: " + p.reason());
  if (p.refused()) return;
  const auto kv_keys = keyed(p.gen.manifest, false), weight_keys = keyed(p.gen.manifest, true);
  const int attention = attention_layers(t);
  bool planes = true;
  for (const auto& o : p.gen.manifest.objects) {
    if (o.kind != ObjectKind::kv_exact) continue;
    const TrunkLayer& L = t.layers[size_t(o.owner.index)];
    const bool fp8 = kv_fp8 && L.window == 0;
    const uint64_t row = uint64_t(L.n_kv) * uint64_t(L.head_dim) * (fp8 ? 1 : 2) + (fp8 ? uint64_t(L.n_kv) * 4 : 0);
    planes = planes && o.bytes == uint64_t(geo->kv_cap) * row;
  }
  check(planes && geo->kv_cap == ctx + std::max(2 * FLYX_MAX_ROWS, wide_rows),
        at + ": each K/V plane holds the session cache's kv_cap slots (max_ctx + its rounds' padding)");

  // The capacity case (pos_begin 0: the round at the context's end) and live rounds: the first after a one-token
  // prompt, the one after the prefill above, the last the capacity takes.
  const std::vector<std::pair<int64_t, int64_t>> rounds = {{0, ctx - 1}, {1, 1}, {48, 48}, {ctx - 1, ctx - 1}};
  for (const auto& [given, pos] : rounds) {
    const ManifestRequest req = bound(round_at(given, ctx, kv_fp8), geo);
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, req, opts);
    const std::string here = at + " round " + std::to_string(given);
    check(!q.refused(), here + ": generated: " + q.reason());
    if (q.refused()) continue;
    const ResourceManifest& man = q.gen.manifest;
    check(man.visits == int(t.layers.size()), here + ": visits = layers");
    check(keyed(man, false) == kv_keys && count_kind(man, ObjectKind::kv_exact) == 2 * attention,
          here + ": the prefill's K/V objects (keys, bytes), two an attention visit");
    check(keyed(man, true) == weight_keys, here + ": the prefill's weight objects (keys, bytes)");
    check(count_kind(man, ObjectKind::kv_draft) == 0 && count_kind(man, ObjectKind::recurrent_state) == 0 &&
              count_kind(man, ObjectKind::feature_tap) == 0 && count_kind(man, ObjectKind::drafter_weights) == 0 &&
              count_kind(man, ObjectKind::graph) == 0,
          here + ": no draft K/V, recurrent state, taps, drafter or graph object");
    check_round(m, t, q, req, pos);
    const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, req, ple_disk());
    bool graph_line = false;
    for (const auto& e : led.entries)
      graph_line = graph_line || (e.what == "round graph" && !e.known && has(e.payer, "unpaged_device"));
    check(led.ok && graph_line, here + ": the ledger checks (paged K/V as wide as the session's cache, the round "
                                       "graph's room unpaged_device's): " + led.reason);
  }
  {
    const Qwen4Manifest past = generate_qwen4_manifest(tree, t, bound(round_at(ctx, ctx, kv_fp8), geo), opts);
    check(refused_with(past, "past the context"), at + ": a round at the capacity's end is refused: " + past.reason());
  }
  if (!facts) return;

  const ManifestRequest req = round_at(48, ctx, kv_fp8);
  // A session that does not own the paged K/V: every cache its arena's, no kv_exact object, the same weights, the
  // arena's bytes named in the ledger.
  {
    const ManifestRequest r = bound(req, session(t, ctx, KvHome::arena, wide_rows));
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, r, opts);
    bool homes = !q.refused();
    for (const TrunkLayer& L : t.layers)
      homes = homes && q.kv_home[size_t(L.layer)] == (L.attention ? Qwen4KvHome::session_arena : Qwen4KvHome::none);
    check(homes && count_kind(q.gen.manifest, ObjectKind::kv_exact) == 0 &&
              keyed(q.gen.manifest, true) == weight_keys,
          at + ": the arena's K/V: no kv_exact object, every attention visit's K/V the session's own, the same weights");
    if (!q.refused()) check_round(m + " arena", t, q, r, 48);
    const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, r, ple_disk());
    int arena = 0;
    for (const auto& e : led.entries) {
      if (!has(e.what, "arena") || !has(e.payer, "unpaged_device") || !e.known) continue;
      for (const TrunkLayer& L : t.layers) {
        if (!L.attention || !starts_with(e.what, "layer " + std::to_string(L.layer) + " K/V")) continue;
        const bool fp8 = kv_fp8 && L.window == 0;
        const uint64_t row = uint64_t(L.n_kv) * uint64_t(L.head_dim) * (fp8 ? 1 : 2) + (fp8 ? uint64_t(L.n_kv) * 4 : 0);
        arena += e.bytes == 2 * uint64_t(geo->kv_cap) * row;
      }
    }
    check(led.ok && arena == attention,
          at + ": the arena's K/V paid by unpaged_device, both planes of kv_cap slots counted: " + led.reason);
  }
  // A hosted QSA cache: only its visit's K/V objects go; the others keep their keys and bytes.
  for (const TrunkLayer& H : t.layers) {
    if (!H.qsa) continue;
    const ManifestRequest r = bound(req, with_home(geo, H.kv_cache, KvHome::hosted_qsa));
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, r, opts);
    std::map<uint64_t, uint64_t> want;
    for (const auto& o : p.gen.manifest.objects)
      if (o.kind == ObjectKind::kv_exact && o.owner.index != H.layer) want[o.key] = o.bytes;
    check(!q.refused() && q.kv_home[size_t(H.layer)] == Qwen4KvHome::hosted_qsa && keyed(q.gen.manifest, false) == want,
          at + ": hosted QSA on layer " + std::to_string(H.layer) + ": its K/V objects only dropped: " + q.reason());
    if (!q.refused()) check_round(m + " hosted QSA", t, q, r, 48);
    const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, r, ple_disk());
    bool named = false;
    for (const auto& e : led.entries)
      named = named || (has(e.what, "hosted QSA") && !e.known && has(e.payer, "qsa_round_bytes"));
    check(led.ok && named, at + ": hosted QSA: its cells, host store and fetches named with their payers");
  }
  // kv_draft only allows a draft: generated, no draft object, the same K/V.
  {
    ManifestRequest r = bound(req, geo);
    r.kv_draft = true;
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, r, opts);
    check(!q.refused() && count_kind(q.gen.manifest, ObjectKind::kv_draft) == 0 &&
              keyed(q.gen.manifest, false) == kv_keys,
          at + ": kv_draft allowed: no draft object, the same K/V: " + q.reason());
  }
  auto refused_by = [&](const std::string& what, const ManifestRequest& r, const Qwen4Trunk& tr,
                        const std::string& because) {
    const Qwen4Manifest q = generate_qwen4_manifest(tree, tr, bound(r, geo), opts);
    check(refused_with(q, because), at + ": decode " + what + " refused: " + q.reason());
  };
  ManifestRequest r = req;
  r.kv_indexed = true;
  refused_by("indexed attention", r, t, "indexed");
  r = req;
  r.round_rows = 2;
  refused_by("a two-row round", r, t, "one row");
  r = req;
  r.speculation = true;
  refused_by("speculation", r, t, "speculation");
  {
    Qwen4Trunk unread = t;
    unread.round_read = false;
    refused_by("without the round program read", req, unread, "round program");
  }
  // The ledger: a session cache of another width than the objects', or the PLE placement unknown.
  {
    const ManifestRequest rb = bound(req, geo);
    Qwen4Manifest q = generate_qwen4_manifest(tree, t, rb, opts);
    Qwen4Manifest wider = q;
    auto g = std::make_shared<SessionKvGeometry>(*geo);
    g->kv_cap += FLYX_MAX_WIDE_ROWS;
    wider.geometry = g;
    const Qwen4Ledger wide = reconcile_qwen4_manifest(wider, t, rb, ple_disk());
    check(!wide.ok && has(wide.reason, "slots"), at + ": K/V objects narrower than the session's cache refuse the "
                                                      "ledger: " + wide.reason);
    const Qwen4Ledger unknown = reconcile_qwen4_manifest(q, t, rb, Qwen4LedgerFacts{});
    const size_t want = t.ple_table >= 0 ? 1 : 0;
    check(unknown.ok == (want == 0) && unknown.missing_facts.size() == want,
          at + ": the ledger names its missing facts (" + std::to_string(unknown.missing_facts.size()) + ")");
    Qwen4Manifest bare = q;
    bare.geometry.reset();
    check(!reconcile_qwen4_manifest(bare, t, rb, ple_disk()).ok, at + ": a manifest without its geometry: no ledger");
  }
}

void check_refusals(const std::string& m, const Qwen4Trunk& t, const ModuleNode& tree) {
  const ManifestRequest plain = continuation(37, 16, 11);
  const Geometry geo = session(t, kTinyCtx);
  const ManifestRequest req = bound(plain, geo);
  ManifestGenOptions opts;
  auto refused_by = [&](const std::string& what, const ManifestRequest& r, const ManifestGenOptions& o,
                        const std::string& because) {
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, r, o);
    bool homes = q.kv_home.size() == t.layers.size();
    for (Qwen4KvHome h : q.kv_home) homes = homes && h == Qwen4KvHome::none;
    check(refused_with(q, because) && homes, m + ": " + what + " refused: " + q.reason());
  };
  // The geometry: missing, or of another shape.
  refused_by("no session K/V geometry", plain, opts, "kv_geometry");
  {
    auto g = std::make_shared<SessionKvGeometry>(*geo);
    g->cache_home.assign(t.layers.size(), KvHome::paged);  // a GDN layer's index is never a cache's
    if (t.layers.size() != t.kv_cache_layer.size())
      refused_by("a geometry of one entry a layer", bound(plain, g), opts, "cache_home names");
    g->cache_home.assign(t.kv_cache_layer.size() - 1, KvHome::paged);
    refused_by("a geometry a cache short", bound(plain, g), opts, "cache_home names");
  }
  refused_by("an unknown home", bound(plain, with_home(geo, 0, KvHome::unknown)), opts, "has no home");
  refused_by("a tiered cache", bound(plain, with_home(geo, 0, KvHome::tiered)), opts, "Strata");
  for (const TrunkLayer& L : t.layers)
    if (L.attention && !L.qsa) {
      refused_by("a hosted QSA cache without an indexer", bound(plain, with_home(geo, L.kv_cache, KvHome::hosted_qsa)),
                 opts, "without an indexer");
      break;
    }
  for (const auto& [what, field, because] :
       {std::tuple{"no kv_cap", 0, "no kv_cap"}, std::tuple{"no rows_cap", 1, "no rows_cap"},
        std::tuple{"no wide_rows", 2, "no wide_rows"}}) {
    auto g = std::make_shared<SessionKvGeometry>(*geo);
    if (field == 0) g->kv_cap = 0;
    if (field == 1) g->rows_cap = 0;
    if (field == 2) g->wide_rows = 0;
    refused_by(what, bound(plain, g), opts, because);
  }
  refused_by("a cache too small for the context", bound(plain, session(t, kTinyCtx - 64)), opts, "fewer positions");
  // A pass wider than a hosted QSA cache's ring; the same pass on paged caches.
  for (const TrunkLayer& L : t.layers)
    if (L.qsa) {
      const Geometry narrow = session(t, kTinyCtx, KvHome::paged, FLYX_MAX_ROWS, 8);
      refused_by("a pass past a hosted ring", bound(plain, with_home(narrow, L.kv_cache, KvHome::hosted_qsa)), opts,
                 "hosted ring");
      const Qwen4Manifest q = generate_qwen4_manifest(tree, t, bound(plain, narrow), opts);
      check(!q.refused(), m + ": rows_cap binds a hosted ring only (paged caches take a wider pass): " + q.reason());
      break;
    }
  // The request: layer_by_layer is accepted and slices sub-batches against rows_cap and HC norm carry.
  ManifestRequest r = req;
  r.order = ManifestOrder::layer_by_layer;
  const int pass_w = r.pass_rows > 0 ? std::min(r.pass_rows, r.rows) : r.rows;
  r.sub_rows = std::max(1, pass_w / 2);
  {
    const Qwen4Manifest q_lbl = generate_qwen4_manifest(tree, t, r, opts);
    check(!q_lbl.refused(), m + ": layer_by_layer accepted: " + q_lbl.reason());
    check(!q_lbl.gen.manifest.steps.empty(), m + ": layer_by_layer emits steps");
    if (t.hc) {
      const Qwen4Manifest q_pbp = generate_qwen4_manifest(tree, t, req, opts);
      // A pass's hc_norm sits in each step's generic workspace (sized at the step's rows), not in the carry: the
      // carry is hc_wide and hc_inject over the whole pass either way.
      const uint64_t wide = uint64_t(t.streams) * uint64_t(t.hidden), pass = uint64_t(pass_w);
      const uint64_t carry = interfaces::op_sizing::align_up(pass * wide * sizeof(float), 256) +
                             interfaces::op_sizing::align_up(pass * uint64_t(t.streams) * sizeof(float), 256);
      check(q_lbl.hc_pass_carry_bytes == carry && q_pbp.hc_pass_carry_bytes == carry,
            m + ": a pass's HC carry is hc_wide and hc_inject alone (hc_norm in the step workspace), either order");
    }
    for (const TrunkLayer& L : t.layers) {
      if (!L.attention || !L.qsa) continue;
      const Geometry narrow = session(t, kTinyCtx, KvHome::paged, FLYX_MAX_ROWS, r.sub_rows);
      const Qwen4Manifest q_sub =
          generate_qwen4_manifest(tree, t, bound(r, with_home(narrow, L.kv_cache, KvHome::hosted_qsa)), opts);
      check(!q_sub.refused(), m + ": hosted QSA accepts layer_by_layer when sub_rows <= rows_cap < pass: " +
                                  q_sub.reason());
      break;
    }
  }
  r = req;
  r.speculation = true;
  refused_by("speculation", r, opts, "speculation");
  r = req;
  r.kv_indexed = true;
  refused_by("indexed attention", r, opts, "indexed");
  refused_by("a prefill past its capacity", bound(continuation(37, 16, kTinyCtx - 30), geo), opts, "past the context");
  ManifestGenOptions leaf;
  leaf.granularity = StepGranularity::leaf;
  refused_by("Mode B", req, leaf, "Mode B");

  // Generated: kv_draft (allowed, none declared), the arena's K/V and a hosted QSA cache (the session's own, no
  // objects).
  auto generated = [&](const std::string& what, const ManifestRequest& rq, int kv_objects) {
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, rq, opts);
    check(!q.refused() && count_kind(q.gen.manifest, ObjectKind::kv_exact) == kv_objects &&
              count_kind(q.gen.manifest, ObjectKind::kv_draft) == 0,
          m + ": prefill " + what + ": " + std::to_string(kv_objects) + " kv_exact objects: " + q.reason());
  };
  const int attention = attention_layers(t);
  r = req;
  r.kv_draft = true;
  generated("with kv_draft allowed", r, 2 * attention);
  generated("on the arena's K/V", bound(plain, session(t, kTinyCtx, KvHome::arena)), 0);
  for (const TrunkLayer& L : t.layers)
    if (L.qsa) {
      generated("with layer " + std::to_string(L.layer) + "'s QSA cache hosted",
                bound(plain, with_home(geo, L.kv_cache, KvHome::hosted_qsa)), 2 * attention - 2);
      break;
    }
  // The same homes under a frozen OFF mode: the shared builder states no visit K/V itself, so Qwen4's own
  // drop_objects has nothing of theirs to drop; a hosted QSA cache stays legal, a paged
  // home under OFF is refused by the builder, and tiered stays refused by Qwen4 before the builder runs.
  {
    auto off_geo = std::make_shared<SessionKvGeometry>(*session(t, kTinyCtx, KvHome::arena));
    off_geo->paged_kv_mode = PagedKvMode::off;
    generated("on the arena's K/V under OFF", bound(plain, off_geo), 0);
    for (const TrunkLayer& L : t.layers)
      if (L.qsa) {
        generated("with layer " + std::to_string(L.layer) + "'s QSA cache hosted under OFF",
                  bound(plain, with_home(off_geo, L.kv_cache, KvHome::hosted_qsa)), 0);
        break;
      }
    for (const TrunkLayer& L : t.layers)
      if (L.attention && L.mixer_ordinal == L.layer) {
        refused_by("a paged home under OFF", bound(plain, with_home(off_geo, L.kv_cache, KvHome::paged)), opts,
                   "FLYX_PAGED_KV_OFF");
        break;
      }
    refused_by("a tiered home under OFF", bound(plain, with_home(off_geo, 0, KvHome::tiered)), opts, "Strata");
  }
}

// open()'s round program is read against the trunk; programs of another shape are refused.
void check_round_program(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t,
                         const std::vector<flyx_node>& prefill, const std::vector<flyx_node>& round) {
  auto refused = [&](const std::string& what, const std::vector<flyx_node>& program) {
    Qwen4Trunk tr = t;
    std::string err;
    const bool ok = models::qwen4exp::read_qwen4_round(d, program, &tr, &err);
    check(!ok && !tr.round_read && !err.empty(), m + ": a round program " + what + " is refused: " + err);
  };
  refused("that is the prefill's (head on the last row, no ACCEPT)", prefill);
  std::vector<flyx_node> p = round;
  p.insert(p.begin(), flyx_node{FLYX_NODE_DRAFT, 0, 3, 0});
  refused("with a draft", p);
  p = round;
  p.pop_back();
  refused("without COMMIT", p);
  p = round;
  p.push_back(flyx_node{FLYX_NODE_CONTEXT, 0, 0, 0});
  refused("with a drafter's context", p);
  p = round;
  p.insert(p.begin() + 2, flyx_node{FLYX_NODE_TAP, 0, 0, 0});
  refused("with a tap", p);
  p = round;
  for (flyx_node& n : p)
    if (n.kind == FLYX_NODE_ACCEPT) n.arg0 = 1;
  refused("accepting a draft", p);
  p = round;
  if (p.size() > 4) std::swap(p[2], p[3]);
  refused("running blocks out of order", p);
}

// Qwen4ManifestSource: read once from open()'s description and programs, its manifests generate's, its failures
// kept as the refusal.
void check_source(const std::string& m, const flyx_model_desc& d, const Qwen4Trunk& t, const ModuleNode& tree,
                  const std::vector<flyx_node>& prefill, const std::vector<flyx_node>& round) {
  const Geometry geo = session(t, kTinyCtx);
  const ManifestRequest pre = bound(continuation(37, 16, 11), geo), dec = bound(round_at(48, kTinyCtx), geo);
  const Qwen4ManifestSource src(d, prefill, round);
  const ModuleNode* st = src.tree();
  check(st && models::common::unfold_model_tree(*st).visits.size() == t.layers.size() && src.refusal().empty() &&
            src.trunk().round_read && src.trunk().kv_cache_layer == t.kv_cache_layer,
        m + ": the source reads the trunk and the round program and builds the tree: " + src.refusal());
  for (const ManifestRequest& r : {pre, dec}) {
    const std::string at = m + " source " + (r.phase == ManifestPhase::decode ? "decode" : "prefill");
    const GeneratedManifest g = src.generate(r);
    const Qwen4Manifest want = generate_qwen4_manifest(tree, t, r, ManifestGenOptions{});
    check(g.manifest.refusal.empty() && keyed(g.manifest, false) == keyed(want.gen.manifest, false) &&
              keyed(g.manifest, true) == keyed(want.gen.manifest, true) &&
              g.manifest.steps.size() == want.gen.manifest.steps.size(),
          at + ": the manifest generate_qwen4_manifest makes: " + g.manifest.refusal);
    ManifestRequest bare = r;
    bare.kv_geometry.reset();
    const ResourceManifest none = src.manifest(bare);
    check(has(none.refusal, "kv_geometry") && none.objects.empty() && none.steps.empty(),
          at + ": without a geometry, refused with the reason: " + none.refusal);
  }
  {
    const Qwen4ManifestSource bad(d, round, round);
    const ResourceManifest man = bad.manifest(pre);
    check(!bad.tree() && starts_with(bad.refusal(), "qwen4 trunk") && man.refusal == bad.refusal() &&
              man.objects.empty(),
          m + ": a trunk that does not read: no tree, every manifest refused with its reason: " + bad.refusal());
  }
  {
    const Qwen4ManifestSource unread(d, prefill, prefill);
    const ResourceManifest p = unread.manifest(pre), r = unread.manifest(dec);
    check(unread.tree() && p.refusal.empty() && !p.objects.empty() && starts_with(r.refusal, "decode: qwen4 round") &&
              r.objects.empty(),
          m + ": a round program that does not read refuses decode only: " + r.refusal);
  }
}

// The bytes the CUDA backend carves for one generic prefill step of `rows` rows, replicated from
// carve_prefill_workspace's generic branch and prefill_part_floats (backends/cuda/runtime/state.cpp) over the
// trunk's own facts, for the block kinds a Qwen4 trunk holds (HC, PLE, ATTN/QSA, GDN, MoE/MLP, head; no rel
// attention, loops, LoRA, MTP or feats, which the trunk reader refuses or leaves out): sequential 256-byte
// takes in the backend's order (in a prefill pass the MoE execution buffers overlaying slots p, a and b, h taken
// apart from slot b), the GEMM scratch and the MoE stage from the shared op_sizing mirrors, and the
// attention partials the backend reserves per block - the flash base (8 splits over min(rows, 16) rows), for a
// block with an indexer state (QSA) 32 splits over those rows (kQsaDecodeSplits in kernels.cuh; the indexer's
// own 128-wide indexer blocks do not enter the partials), and for a non-indexed global block past 16 rows the
// split-KV flash upper bound op_sizing prices (the backend's exact fp8 split count is tuning/KV dependent and
// no larger).  Decode-once staging is 0 here, as in the model's estimates: the backend carves it only where a
// tuning table has a rule for the exact matrix shape, and no committed table has one for a Qwen4 shape.  MoE
// tasks hold `pairs` tasks (moe_task_room's floor; the bf16 two-class room past it needs a tuning rule no
// committed table carries, and never exceeds pairs at these shapes).  For a decode row the same layout with
// the round partials (64 splits over the round's rows, QSA's 32 inside them) and the decode MoE stage.  In a prefill
// pass PLE's embedded and input rows share slot a and the HC norm sits in slot b, apart from h (at slot b's base
// A prefill pass's HC norm sits after non-GDN slot a beside the MoE overlay (h apart, overlaying GDN/attention), or
// past h's rows in slot b otherwise; QSA's index_proj sits in slot a right after R * act beside the overlay (in the
// prefix otherwise); a round takes the PLE rows and index_proj after the GEMM staging and keeps its HC norm in the
// session arena (hc_pass_carry_bytes).
uint64_t backend_generic_need(const Qwen4Trunk& t, int rows, bool prefill) {
  namespace os = interfaces::op_sizing;
  const int H = t.hidden;
  const int streams = t.hc ? t.streams : 1;
  const int W = streams * H;
  int proj = 0, act = 0, q = 0, gdn_o = 0, k = 0;
  int ple_embed = 0, ple_input = 0, index_proj = 0;
  int attn_state = 0, split_state = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0;
  flyx_dtype moe_dtype = FLYX_DT_F32;
  bool glu = false;
  auto ks = [&](std::initializer_list<int> l) { k = std::max(k, *std::max_element(l.begin(), l.end())); };
  if (t.hc) {
    proj = std::max({proj, W, t.hc_rank + streams});
    act = std::max(act, t.hc_rank + streams);
    ks({W, t.hc_rank});
  }
  for (const TrunkLayer& L : t.layers) {
    if (L.ple >= 0) {
      ple_embed = std::max(ple_embed, L.ple_heads * L.ple_row_width);
      ple_input = std::max(ple_input, W + 1);
      proj = std::max(proj, W);
      act = std::max(act, W);
      ks({L.ple_heads * L.ple_row_width});
    }
    if (L.attention) {
      if (L.qsa) index_proj = std::max(index_proj, (1 + L.index_heads) * L.index_dim);
      proj = std::max(proj, L.mixer_in);
      act = std::max(act, L.n_heads * L.head_dim);
      q = std::max(q, L.n_heads * L.head_dim);
      attn_state = std::max(attn_state, L.n_heads * (L.head_dim + 8));
      split_state = std::max(split_state, L.n_heads * 4 * (L.head_dim + 40));
      ks({H, L.n_heads * L.head_dim});
    } else {
      const int vw = L.gdn_nv * L.gdn_dv;
      proj = std::max(proj, L.mixer_in);
      act = std::max(act, vw);
      gdn_o = std::max(gdn_o, vw);
      ks({H, vw});
    }
    if (L.moe) {
      proj = std::max({proj, L.n_experts, 2 * L.shared_inter});
      act = std::max(act, L.shared_inter);
      if (L.shared_inter) ks({L.shared_inter});
      moe_experts = std::max(moe_experts, L.n_experts);
      moe_topk = std::max(moe_topk, L.top_k);
      moe_inter = std::max(moe_inter, L.expert_inter);
      moe_dtype = L.expert_dtype;
      ks({H, L.expert_inter, 2 * H});
    } else {
      proj = std::max(proj, 2 * L.inter);
      act = std::max(act, L.inter);
      glu = true;  // the model's assumption for an MLP (the test trunks are all-MoE, so this never fires there)
      ks({H, L.inter});
    }
  }
  ks({H});  // the head
  const int k_max = (k + 63) / 64 * 64;

  uint64_t off = 0;
  auto take = [&](uint64_t bytes) {
    if (bytes) off += os::align_up(bytes, os::kBufferAlignBytes);
  };
  const uint64_t r = uint64_t(rows);
  const bool overlay = prefill && moe_experts > 0;
  take(os::gemm_scratch_bytes(rows, k_max, t.q8_inputs, false, glu, false));
  if (ple_embed > 0 && !prefill) {
    take(r * uint64_t(ple_embed) * sizeof(float));
    take(r * uint64_t(ple_input) * sizeof(float));
  }
  if (index_proj > 0 && !overlay) take(r * uint64_t(index_proj) * sizeof(float));
  // The experts' execution buffers (each 256-aligned from their base) and slots p, a and b: in a prefill pass the
  // former overlay the latter, h apart (one take of the larger); in a round all of them in sequence.
  const auto a = [](uint64_t bytes) { return os::align_up(bytes, os::kBufferAlignBytes); };
  uint64_t moe_exec = 0;
  if (moe_experts > 0) {
    const uint64_t tk = uint64_t(moe_topk);
    take(r * uint64_t(H) * sizeof(float));  // post_raw
    if (prefill) take(r * uint64_t(H) * sizeof(float));  // h, apart from slot b
    take(r * tk * sizeof(int32_t));                      // moe_idx
    take(r * tk * sizeof(float));                        // moe_w
    moe_exec = a(r * tk * std::max<uint64_t>(2 * uint64_t(moe_inter), uint64_t(H)) * 4) +  // moe_gu
               a(r * tk * uint64_t(moe_inter) * sizeof(float)) +                           // moe_act
               a(r * tk * sizeof(int32_t)) +                                               // pairs
               a(r * tk * 3 * sizeof(int32_t)) +                                           // tasks (room = pairs)
               a(3 * sizeof(int32_t)) +                                                    // task classes
               a(os::moe_stage_bytes(rows, H, moe_topk, moe_inter, prefill, moe_dtype));  // stage
  }
  const uint64_t p_bytes = a(r * uint64_t(proj) * sizeof(float));  // slot p
  uint64_t pre_floats = 0;
  for (const TrunkLayer& L : t.layers)
    if (!L.attention) pre_floats = std::max(pre_floats, os::gdn_prefill_floats(rows, L.gdn_nk, L.gdn_nv, L.gdn_dk, L.gdn_dv));
  uint64_t hc_a_floats = r * uint64_t(act);
  if (prefill && ple_embed > 0) hc_a_floats = std::max({hc_a_floats, r * uint64_t(ple_embed), r * uint64_t(ple_input)});
  const uint64_t slot_a = std::max(hc_a_floats, pre_floats);
  uint64_t part = 0;
  for (const TrunkLayer& L : t.layers) {
    if (!L.attention) continue;
    const uint64_t heads_rows = uint64_t(L.n_heads) * uint64_t(L.head_dim + 2);
    if (prefill) {
      part = std::max(part, uint64_t(std::min(rows, FLYX_MAX_ROWS)) * heads_rows * 8);
      if (L.qsa)
        part = std::max(part, uint64_t(std::min(rows, FLYX_MAX_ROWS)) * heads_rows * 32);
      else if (rows > FLYX_MAX_ROWS && L.window == 0) {
        const uint64_t eff = std::max<uint64_t>(7ull * std::min<uint64_t>(r, 736), 2 * r);
        part = std::max(part, eff * heads_rows);
      }
    } else {
      int splits = 64;  // round_splits at head_dim <= 256 (every trunk here); a QSA block's 32 fits inside it
      if (L.qsa) splits = std::max(splits, 32);
      part = std::max(part, r * heads_rows * uint64_t(splits));
    }
  }
  const uint64_t q_off = os::align_up(r * uint64_t(q), 64);
  const uint64_t part_span = os::align_up(part, 64);
  const uint64_t split_st = 2ull * uint64_t(std::min(rows, FLYX_MAX_ROWS)) * uint64_t(split_state);
  const uint64_t state_floats = r * uint64_t(attn_state);
  const uint64_t hc_norm = prefill && t.hc ? r * uint64_t(W) : 0;
  const uint64_t slot_b_non_h = std::max(r * uint64_t(gdn_o), q_off + std::max(state_floats, part_span + split_st));
  uint64_t slots = 0;
  if (overlay) {
    uint64_t a_bytes = a(slot_a * sizeof(float));
    if (index_proj > 0)
      a_bytes = std::max(a_bytes, a(r * uint64_t(act) * sizeof(float)) + a(r * uint64_t(index_proj) * sizeof(float)));
    const uint64_t b_bytes = a(slot_b_non_h * sizeof(float));
    const uint64_t hc_bytes = hc_norm ? a(hc_a_floats * sizeof(float)) + a(hc_norm * sizeof(float)) : 0;
    slots = p_bytes + std::max(a_bytes + b_bytes, hc_bytes);
  } else {
    const uint64_t slot_b =
        std::max({r * uint64_t(H), slot_b_non_h, hc_norm ? os::align_up(r * uint64_t(H), 64) + hc_norm : 0});
    slots = p_bytes + a(slot_a * sizeof(float)) + a(slot_b * sizeof(float));
  }
  if (overlay) take(std::max(moe_exec, slots));
  else take(moe_exec), take(slots);
  return off;
}

// The model's generic workspace against the backend carve above: exact where no split-KV bound is in play
// (short passes, a 45-row prompt pass - the shape that first failed a real prefill - and one decode row; the
// bound only widens the model past it), never below the backend at any width, and the 45-row manifest's
// embed and first layer steps holding the backend's bytes (the arena the preflight checks them against).
void check_workspace_backend(const std::string& m, const Qwen4Trunk& t, const ModuleNode& tree, int64_t ctx) {
  for (int rows : {1, 17, 45}) {
    const uint64_t model = models::qwen4exp::qwen4_generic_workspace(t, rows, true).bytes;
    const uint64_t backend = backend_generic_need(t, rows, true);
    check(model == backend, m + ": generic prefill workspace at " + std::to_string(rows) +
                                " rows is the backend carve (" + std::to_string(backend) + " B), model holds " +
                                std::to_string(model));
  }
  for (int rows : {256, 8192}) {
    const uint64_t model = models::qwen4exp::qwen4_generic_workspace(t, rows, true).bytes;
    const uint64_t backend = backend_generic_need(t, rows, true);
    check(model >= backend, m + ": generic prefill workspace at " + std::to_string(rows) +
                                " rows holds the backend carve (" + std::to_string(backend) + " B), model holds " +
                                std::to_string(model));
  }
  {
    const uint64_t model = models::qwen4exp::qwen4_generic_workspace(t, 1, false).bytes;
    const uint64_t backend = backend_generic_need(t, 1, false);
    check(model == backend, m + ": generic decode workspace at 1 row is the backend carve (" +
                                std::to_string(backend) + " B), model holds " + std::to_string(model));
  }
  {
    const ManifestRequest req = bound(continuation(45, 45, 0, ctx), session(t, ctx));
    const Qwen4Manifest q = generate_qwen4_manifest(tree, t, req, ManifestGenOptions{});
    const uint64_t backend = backend_generic_need(t, 45, true);
    check(!q.refused() && q.gen.manifest.steps.size() > 1 && q.gen.manifest.steps[1].workspace_bytes() == backend &&
              (!t.hc || q.gen.manifest.steps[0].workspace_bytes() == backend),
          m + ": a 45-row prefill's embed and first layer steps hold the backend carve (" +
              std::to_string(backend) + " B): " + q.reason());
  }
}

// ---- The native QSA selection, from the manifest to the production pricer ----

constexpr uint64_t kNativeBudget = 64ull << 30;  // every budget the planner checks here: everything fits

// One QSA layer's selection read from the trunk alone, as the CUDA kernel runs it (indexed attention binds group > 0,
// budget >= group, budget % group == 0; a row that sees v positions reads min(v / group, keep) * group + v % group, so
// a row that sees fewer than (keep + 1) * group reads every one): never through KvIndexerSpec, so the checks below
// hold the manifest's spec and the pricer to the kernel's count.
struct QsaRule {
  int64_t group = 0;
  int64_t keep = 0;
  bool valid() const { return group > 0 && keep > 0; }
  int64_t read(int64_t v) const { return std::min(v / group, keep) * group + v % group; }
  int64_t sink() const { return (keep + 1) * group; }
  // What `rows` consecutive rows (the last one seeing v) read at least once, the bound the manifest states: the last
  // row's read and at most budget + group - 1 for each row before it, never more than v.
  int64_t rows_read(int64_t v, int64_t rows) const {
    const int64_t last = read(v);
    if (rows <= 1 || last >= v) return last;
    return std::min(v, last + (rows - 1) * std::min(v, keep * group + group - 1));
  }
};

QsaRule qsa_rule(const TrunkLayer& L) {
  QsaRule r;
  if (L.attention && L.qsa && L.index_group > 0 && L.index_budget >= L.index_group &&
      L.index_budget % L.index_group == 0) {
    r.group = L.index_group;
    r.keep = L.index_budget / L.index_group;
  }
  return r;
}

bool close_to(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max({1.0, std::abs(a), std::abs(b)}); }

// The manifest's selections: each distinct QSA selection once (native, valid, no low-bit copy, the kernel's group and
// keep); its dense prefix the smallest sink.
bool indexers_match(const Qwen4Trunk& t, const ResourceManifest& man) {
  std::set<std::pair<int64_t, int64_t>> want;
  int64_t sink = 0;
  for (const TrunkLayer& L : t.layers) {
    const QsaRule r = qsa_rule(L);
    if (!r.valid()) continue;
    want.insert({r.group, r.keep});
    sink = sink == 0 ? r.sink() : std::min(sink, r.sink());
  }
  bool ok = man.kv_indexers.size() == want.size() && man.native_sparse_from_tokens() == sink;
  for (const interfaces::KvIndexerSpec& s : man.kv_indexers)
    ok = ok && s.native && s.valid() && !s.has_low_bit_copy() && s.bits_per_elem == 0 &&
         want.count({int64_t(s.block_tokens), int64_t(s.keep_blocks)}) == 1;
  return ok;
}

// Each step's selection and in-place K/V reads: a QSA layer's step names its selection (whatever its cache's home),
// every other step none; on a paged full-context cache each exact K/V use reads in place what the step's rows read at
// least once (never less than the step writes) when that is fewer positions than they see, and states nothing
// otherwise (the dense prefix, a wide pass, every other layer).  `stamped` counts the uses that state a read.
bool stamps_match(const Qwen4Trunk& t, const Qwen4Manifest& q, bool kv_fp8, int* stamped) {
  const ResourceManifest& man = q.gen.manifest;
  bool ok = !q.refused();
  for (const auto& st : man.steps) {
    if (st.kind != StepKind::layer || st.visit < 0 || size_t(st.visit) >= t.layers.size()) {
      ok = ok && st.kv_indexer < 0;
      continue;
    }
    const TrunkLayer& L = t.layers[size_t(st.visit)];
    const QsaRule rule = qsa_rule(L);
    const interfaces::KvIndexerSpec* spec = man.kv_indexer_of(st);
    ok = ok && st.indexed_cache == (rule.valid() ? L.kv_cache : -1);
    ok = ok && (rule.valid() ? spec != nullptr && spec->block_tokens == rule.group && spec->keep_blocks == rule.keep
                             : st.kv_indexer < 0);
    const bool priced = rule.valid() && L.window == 0 && q.kv_home[size_t(L.layer)] == Qwen4KvHome::paged_object;
    const int64_t seen = st.pos_begin + st.rows;
    for (const auto& use : st.uses) {
      if (man.objects[size_t(use.object)].kind != ObjectKind::kv_exact) continue;
      const bool fp8 = kv_fp8 && L.window == 0;
      const uint64_t prow = uint64_t(L.n_kv) * uint64_t(L.head_dim) * (fp8 ? 1 : 2);
      const uint64_t srow = fp8 ? uint64_t(L.n_kv) * 4 : 0;
      const uint64_t row = use.offset != 0 ? srow : prow;
      uint64_t want = 0;
      if (priced) {
        const int64_t read = rule.rows_read(seen, st.rows);
        const uint64_t in_place = std::max<uint64_t>(use.write_bytes, uint64_t(read) * row);
        if (read < seen && in_place < use.bytes) want = in_place;
      }
      ok = ok && use.read_in_place_bytes == want;
      *stamped += want > 0;
    }
  }
  return ok;
}

// The native QSA selection from the manifest to the production pricer, on a bound session of `cap` positions (FP8
// K/V): the manifest's stamps on rounds before, at and past the dense prefix's end, prompt passes and hosted caches;
// ExactStepWorkModel's step price against the kernel's count (flat in the context past the dense prefix; the stamp is
// what prices: twice the kept groups the wider read, no stamp the dense read, a 2-bit draft Strata's price) and against
// calibration's helpers; the same model without its selection (its attention blocks' indexer off, the manifest
// stripped) dearer past the dense prefix and equal before it, step by step and through UnifiedPlanner's decode layout and
// plan(); a hosted cache's quote billed once for the model, for rows past the dense prefix only, a price and never a
// layout.
void check_native_pricing(const std::string& m, const flyx_model_desc& d, const std::vector<flyx_node>& program,
                          const Qwen4Trunk& t, const ModuleNode& tree, int64_t cap) {
  const std::string at = m + " native QSA (ctx " + std::to_string(cap) + ")";
  const TrunkLayer* probe = nullptr;  // the full-context QSA layer whose dense prefix ends first
  int64_t dense_end = 0;              // the manifest's dense prefix: the smallest sink of every QSA layer
  for (const TrunkLayer& L : t.layers) {
    const QsaRule r = qsa_rule(L);
    if (!r.valid()) continue;
    dense_end = dense_end == 0 ? r.sink() : std::min(dense_end, r.sink());
    if (L.window == 0 && (!probe || r.sink() < qsa_rule(*probe).sink())) probe = &L;
  }
  if (!probe || 2 * qsa_rule(*probe).sink() + 2 * qsa_rule(*probe).group + 64 > cap) {
    check(false, at + ": a full-context QSA layer whose dense prefix ends well inside the session");
    return;
  }
  const QsaRule rule = qsa_rule(*probe);
  const int64_t sink = rule.sink();
  const int64_t late = cap - 56;  // a round's visible positions far past the dense prefix
  const ManifestGenOptions opts{};
  const Geometry paged = session(t, cap);
  Geometry hosted = paged;  // every QSA cache hosted
  int hosted_caches = 0;
  for (const TrunkLayer& L : t.layers) {
    if (!qsa_rule(L).valid()) continue;
    hosted = with_home(hosted, L.kv_cache, KvHome::hosted_qsa);
    ++hosted_caches;
  }
  auto round_manifest = [&](int64_t visible, const Geometry& g) {
    return generate_qwen4_manifest(tree, t, bound(round_at(visible - 1, cap), g), opts);
  };
  auto layer_step = [](const ResourceManifest& man, int layer) {
    for (size_t s = 0; s < man.steps.size(); ++s)
      if (man.steps[s].kind == StepKind::layer && man.steps[s].visit == layer) return int(s);
    return -1;
  };

  // The manifest: each selection once, on its layer's steps; in-place reads past the dense prefix only; no draft.
  {
    int stamped = 0;
    bool ok = true;
    std::string why;
    for (int64_t v : {sink - 1, sink, 2 * sink, late}) {
      const Qwen4Manifest q = round_manifest(v, paged);
      const bool good = !q.refused() && indexers_match(t, q.gen.manifest) && stamps_match(t, q, true, &stamped) &&
                        count_kind(q.gen.manifest, ObjectKind::kv_draft) == 0;
      if (!good && why.empty()) why = "round seeing " + std::to_string(v) + ": " + q.reason();
      ok = ok && good;
    }
    for (const ManifestRequest& r : {continuation(2, 2, late - 2, cap), continuation(37, 16, 11, cap)}) {
      ManifestRequest fp8 = r;
      fp8.kv_fp8 = true;
      const Qwen4Manifest q = generate_qwen4_manifest(tree, t, bound(fp8, paged), opts);
      const bool good = !q.refused() && indexers_match(t, q.gen.manifest) && stamps_match(t, q, true, &stamped);
      if (!good && why.empty()) why = "prompt at " + std::to_string(r.pos_begin) + ": " + q.reason();
      ok = ok && good;
    }
    const Qwen4Manifest h = round_manifest(late, hosted);
    const bool hosted_ok = !h.refused() && indexers_match(t, h.gen.manifest) && stamps_match(t, h, true, &stamped) &&
                           count_kind(h.gen.manifest, ObjectKind::kv_exact) == 2 * (attention_layers(t) - hosted_caches);
    if (!hosted_ok && why.empty()) why = "hosted: " + h.reason();
    check(ok && hosted_ok && stamped > 0,
          at + ": each QSA selection stated once, on its layer's steps (a hosted cache's too, without objects); the "
               "in-place K/V reads the kernel's past the dense prefix only; no draft: " + why);
  }

  // The work model: the description's selection on each QSA attention visit, the manifest's rule.
  const auto sw = plan::ExactStepWorkModel::from_desc(d, program, /*kv_fp8=*/true);
  bool geometry_ok = sw->visit_count() == int(t.layers.size());
  for (const TrunkLayer& L : t.layers) {
    if (!geometry_ok) break;
    const plan::LayerStepGeometry& g = sw->visits()[size_t(L.layer)];
    const QsaRule r = qsa_rule(L);
    const interfaces::KvIndexerSpec& own = g.native_indexer;
    geometry_ok = g.has_attn == L.attention && own.native == (L.attention && L.qsa) &&
                  (own.native && own.valid()) == r.valid() &&
                  (!r.valid() || (own.block_tokens == r.group && own.keep_blocks == r.keep));
  }
  check(geometry_ok, at + ": the work model's visits are the trunk's layers, each QSA attention's selection the "
                          "description's (the manifest's rule)");

  const double sdpa = 4.0 * double(probe->n_heads) * double(probe->head_dim);  // a row's SDPA FLOPs a position
  const double bpt = 2.0 * double(probe->n_kv) * double(probe->head_dim);       // K and V a position (FP8: a byte)
  {
    bool ok = true;
    for (int64_t v : {sink - 1, sink, sink + 1, 2 * sink, late}) {
      const Qwen4Manifest q = round_manifest(v, paged);
      const int s = layer_step(q.gen.manifest, probe->layer);
      const plan::StepWorkEstimate w = sw->estimate_step(q.gen.manifest, s, 1, v);
      ok = ok && s >= 0 && close_to(w.attn_flops, sdpa * double(rule.read(v))) &&
           close_to(w.kv_read_bytes, bpt * double(rule.read(v)));
    }
    check(ok, at + ": a decode row's SDPA and K/V read are the kernel's count (every position up to the dense "
                   "prefix's end; past it the kept groups and the open one)");
  }
  {
    const int64_t v1 = 2 * sink, v2 = (cap - 1) / rule.group * rule.group;
    const Qwen4Manifest q1 = round_manifest(v1, paged), q2 = round_manifest(v2, paged);
    const int s1 = layer_step(q1.gen.manifest, probe->layer), s2 = layer_step(q2.gen.manifest, probe->layer);
    const plan::StepWorkEstimate w1 = sw->estimate_step(q1.gen.manifest, s1, 1, v1);
    const plan::StepWorkEstimate w2 = sw->estimate_step(q2.gen.manifest, s2, 1, v2);
    check(s1 >= 0 && s2 >= 0 && v2 > v1 && w1.attn_flops > 0.0 && w1.attn_flops == w2.attn_flops &&
              w1.kv_read_bytes == w2.kv_read_bytes,
          at + ": past the dense prefix a row's price stops growing with the context (" + std::to_string(v1) +
              " and " + std::to_string(v2) + " positions: the same kept groups)");
  }
  {
    const Qwen4Manifest q = round_manifest(late, paged);
    const int s = layer_step(q.gen.manifest, probe->layer);
    const bool stamped = s >= 0 && q.gen.manifest.steps[size_t(s)].kv_indexer >= 0;
    ResourceManifest twice = q.gen.manifest, none = q.gen.manifest, drafted = q.gen.manifest;
    QsaRule wider = rule;
    wider.keep *= 2;
    uint64_t exact_in_place = 0;
    if (stamped) {
      twice.kv_indexers[size_t(twice.steps[size_t(s)].kv_indexer)].keep_blocks *= 2;
      none.steps[size_t(s)].kv_indexer = -1;
      for (const auto& u : drafted.steps[size_t(s)].uses)
        if (drafted.objects[size_t(u.object)].kind == ObjectKind::kv_exact)
          exact_in_place += u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
      ResourceObject draft;  // a 2-bit draft the step reads (Strata's): never a Qwen4 object
      draft.id = int(drafted.objects.size());
      draft.kind = ObjectKind::kv_draft;
      draft.owner.kind = OwnerKind::visit;
      draft.owner.index = probe->layer;
      draft.bytes = 4096;
      interfaces::StepUse use;
      use.object = draft.id;
      use.bytes = 4096;
      use.access = Access::read;
      drafted.objects.push_back(draft);
      drafted.steps[size_t(s)].uses.push_back(use);
    }
    const plan::StepWorkEstimate w = sw->estimate_step(q.gen.manifest, s, 1, late);
    const plan::StepWorkEstimate w2 = sw->estimate_step(twice, s, 1, late);
    const plan::StepWorkEstimate wn = sw->estimate_step(none, s, 1, late);
    const plan::StepWorkEstimate wd = sw->estimate_step(drafted, s, 1, late);
    check(stamped && close_to(w2.attn_flops, sdpa * double(wider.read(late))) && w2.attn_flops > w.attn_flops &&
              w2.kv_read_bytes > w.kv_read_bytes,
          at + ": the manifest's stamp is what prices the visit (twice the kept groups: the wider read)");
    check(stamped && close_to(wn.attn_flops, sdpa * double(late)) && close_to(wn.kv_read_bytes, bpt * double(late)),
          at + ": a step the manifest names no selection for reads every position (the description's indexer is "
               "not consulted once the manifest states any)");
    check(stamped && close_to(wd.attn_flops, sdpa * double(late)) &&
              close_to(wd.kv_read_bytes, std::min(bpt * double(late), double(exact_in_place)) + 4096.0),
          at + ": a step that reads a 2-bit draft keeps Strata's price (its stated exact read plus the draft, every "
               "position's SDPA): the native selection never stands in for it");
  }
  {
    // Calibration's helpers (generation's decode K/V and prompt-pass SDPA fits) read the description's selection:
    // the manifest steps' priced totals.
    const Qwen4Manifest q = round_manifest(late, paged);
    double kv = 0.0;
    for (size_t s = 0; s < q.gen.manifest.steps.size(); ++s)
      kv += sw->estimate_step(q.gen.manifest, int(s), 1, late).kv_read_bytes;
    ManifestRequest pre = continuation(37, 37, late - 37, cap);
    pre.kv_fp8 = true;
    const Qwen4Manifest p = generate_qwen4_manifest(tree, t, bound(pre, paged), opts);
    double attn = 0.0;
    for (size_t s = 0; s < p.gen.manifest.steps.size(); ++s)
      attn += sw->estimate_step(p.gen.manifest, int(s), 37, late - 37).attn_flops;
    check(!q.refused() && kv > 0.0 && close_to(sw->decode_kv_read_bytes(late), kv),
          at + ": calibration's decode K/V read (decode_kv_read_bytes) is the manifest steps' priced read");
    check(!p.refused() && attn > 0.0 && close_to(sw->prefill_pass_work(37, late - 37, 37).attn_flops, attn),
          at + ": calibration's prompt-pass SDPA (prefill_pass_work) is the manifest steps' priced SDPA");
  }

  // The same model without its selection: its attention blocks' indexer off, its manifests stripped of every stamp.
  std::vector<flyx_block> plain_blocks(d.blocks, d.blocks + d.n_blocks);
  for (flyx_block& b : plain_blocks)
    if (b.kind == FLYX_BLOCK_ATTN) b.attn.has_indexer = 0;
  flyx_model_desc plain_desc = d;
  plain_desc.blocks = plain_blocks.data();
  const auto dense = plan::ExactStepWorkModel::from_desc(plain_desc, program, /*kv_fp8=*/true);
  const auto strip = [](ResourceManifest man) {
    for (auto& st : man.steps) {
      for (auto& u : st.uses)
        if (st.kv_indexer >= 0 && man.objects[size_t(u.object)].kind == ObjectKind::kv_exact)
          u.read_in_place_bytes = 0;
      st.kv_indexer = -1;
    }
    man.kv_indexers.clear();
    return man;
  };
  {
    bool ok = true;
    for (int64_t v : {dense_end - 1, late}) {
      const Qwen4Manifest q = round_manifest(v, paged);
      const ResourceManifest plain = strip(q.gen.manifest);
      double nat_attn = 0.0, den_attn = 0.0, nat_kv = 0.0, den_kv = 0.0;
      bool equal = true;
      for (size_t s = 0; s < plain.steps.size(); ++s) {
        const plan::StepWorkEstimate a = sw->estimate_step(q.gen.manifest, int(s), 1, v);
        const plan::StepWorkEstimate b = dense->estimate_step(plain, int(s), 1, v);
        nat_attn += a.attn_flops;
        den_attn += b.attn_flops;
        nat_kv += a.kv_read_bytes;
        den_kv += b.kv_read_bytes;
        equal = equal && a.attn_flops == b.attn_flops && a.kv_read_bytes == b.kv_read_bytes &&
                a.compute_flops == b.compute_flops && a.weight_read_bytes == b.weight_read_bytes;
      }
      ok = ok && !q.refused() && (v < dense_end ? equal : nat_attn < den_attn && nat_kv < den_kv);
    }
    check(ok, at + ": step by step, the dense model's price up to the dense prefix's end, past it less SDPA and less "
                   "K/V read than the same model without its selection");
  }

  // Through the production planner (decode layout and plan()): a fresh UnifiedPlanner a solve, the work model's callback.
  const plan::HardwareSpeeds speeds = plan::HardwareSpeeds::conservative_defaults();
  const plan::BuildManifestForRequestFn build = [&](const ManifestRequest& mr) {
    return generate_qwen4_manifest(tree, t, mr, ManifestGenOptions{}).gen.manifest;
  };
  const plan::BuildManifestForRequestFn build_plain = [&](const ManifestRequest& mr) { return strip(build(mr)); };
  auto solve = [&](const Geometry& g, bool native, const plan::WorkBatch& w, bool steady) {
    plan::UnifiedPlanner planner;
    interfaces::SessionBinding sb;
    sb.context_cap = cap;
    sb.kv_fp8 = true;
    sb.kv_geometry = g;
    const interfaces::BoundModelTree bm = interfaces::bind_model_tree(tree, sb);
    plan::PlanRequest r;
    r.bound_model = &bm;
    r.speeds = &speeds;
    r.work = w;
    r.state.budgets = plan::PrefillBudgets{kNativeBudget, kNativeBudget, kNativeBudget};
    r.state.max_prefill_rows = 4096;
    r.state.min_shape_rows = 256;
    r.state.allow_layer_by_layer = false;  // Qwen4's manifests are pass by pass
    r.build_manifest = native ? build : build_plain;
    r.estimate_step_work = (native ? sw : dense)->make_planner_callback();
    r.budget_for_shape = [](const plan::HandPlanShape&) -> std::optional<plan::PrefillBudgets> {
      return plan::PrefillBudgets{kNativeBudget, kNativeBudget, kNativeBudget};
    };
    r.model_name = "qwen4exp";
    return steady ? planner.solve_decode_layout(r, w.post_ctx()) : planner.plan(r);
  };
  auto decode_work = [&](int64_t visible) {
    plan::WorkBatch w;
    w.rows = 1;
    w.pos_begin = visible - 1;
    w.max_ctx = cap;
    w.is_decode_round = true;
    w.kv_fp8 = true;
    return w;
  };
  auto prompt_work = [&](int rows, int64_t pos) {
    plan::WorkBatch w;
    w.rows = rows;
    w.pos_begin = pos;
    w.max_ctx = cap;
    w.is_decode_round = false;
    w.kv_fp8 = true;
    return w;
  };
  {
    const plan::UnifiedPlan nat = solve(paged, true, decode_work(late), true);
    const plan::UnifiedPlan den = solve(paged, false, decode_work(late), true);
    const plan::UnifiedPlan nat0 = solve(paged, true, decode_work(dense_end - 1), true);
    const plan::UnifiedPlan den0 = solve(paged, false, decode_work(dense_end - 1), true);
    std::printf("  %s: group %lld keep %lld (dense prefix %lld): decode layout round at %lld %.6f ms, without the selection "
                "%.6f ms; at %lld %.6f / %.6f ms\n",
                at.c_str(), (long long)rule.group, (long long)rule.keep, (long long)dense_end, (long long)late,
                nat.exec_ms, den.exec_ms, (long long)(dense_end - 1), nat0.exec_ms, den0.exec_ms);
    check(nat.ok && den.ok && nat0.ok && den0.ok,
          at + ": decode layout solves on the manifests: " + nat.error + den.error + nat0.error + den0.error);
    check(nat.ok && den.ok && nat.exec_ms < den.exec_ms,
          at + ": decode layout's round past the dense prefix is cheaper with the selection than without it");
    check(nat0.ok && den0.ok && close_to(nat0.exec_ms, den0.exec_ms),
          at + ": decode layout's round up to the dense prefix's end is the dense round's price");
    const plan::UnifiedPlan pn = solve(paged, true, prompt_work(16, late - 16), false);
    const plan::UnifiedPlan pd = solve(paged, false, prompt_work(16, late - 16), false);
    check(pn.ok && pd.ok && pn.total_cost_ms < pd.total_cost_ms,
          at + ": plan()'s continuation past the dense prefix is cheaper with the selection than without it (" +
              std::to_string(pn.total_cost_ms) + " vs " + std::to_string(pd.total_cost_ms) + " ms): " + pn.error +
              pd.error);
  }
  {
    // A hosted cache: the session's own quote (flyx_seq_size::qsa_round_bytes / qsa_prompt_bytes) for the rows past
    // the dense prefix, once for the model however many caches are hosted; the layout unchanged.
    constexpr uint64_t kRoundQuote = 3'000'000, kPromptQuote = 5'000'000;
    auto quote = [&](const Geometry& g) {
      auto out = std::make_shared<SessionKvGeometry>(*g);
      out->hosted_round_row_bytes = kRoundQuote;
      out->hosted_prompt_row_bytes = kPromptQuote;
      return Geometry(out);
    };
    const Geometry hosted_quoted = quote(hosted);
    const Geometry one = with_home(paged, probe->kv_cache, KvHome::hosted_qsa);
    const double h2d = speeds.pcie_h2d_bytes_per_ms;
    bool rounds = true, layout = true;
    std::string why;
    for (int64_t v : {dense_end, dense_end + 1, late}) {
      const plan::UnifiedPlan a = solve(hosted, true, decode_work(v), true);
      const plan::UnifiedPlan b = solve(hosted_quoted, true, decode_work(v), true);
      const double want = v > dense_end ? double(kRoundQuote) / h2d : 0.0;
      rounds = rounds && a.ok && b.ok && close_to(b.exec_ms - a.exec_ms, want);
      layout = layout && a.layout_hash == b.layout_hash;
      if (!(a.ok && b.ok) && why.empty()) why = a.error + b.error;
    }
    const plan::UnifiedPlan o0 = solve(one, true, decode_work(late), true);
    const plan::UnifiedPlan oq = solve(quote(one), true, decode_work(late), true);
    const bool once = o0.ok && oq.ok && close_to(oq.exec_ms - o0.exec_ms, double(kRoundQuote) / h2d);
    check(rounds && layout && once,
          at + ": a hosted round bills the session's quote for a row past the dense prefix only, once for the model (" +
              std::to_string(hosted_caches) + " hosted caches or one), a price that leaves the layout as it is: " +
              why);
    const plan::UnifiedPlan pa = solve(hosted, true, prompt_work(37, 0), false);
    const plan::UnifiedPlan pb = solve(hosted_quoted, true, prompt_work(37, 0), false);
    const int64_t past = std::max<int64_t>(0, 37 - dense_end);
    const double want = double(kPromptQuote) * double(past) / h2d;
    check(pa.ok && pb.ok && close_to(pb.exec_ms - pa.exec_ms, want) &&
              close_to(pb.total_cost_ms - pa.total_cost_ms, want),
          at + ": a hosted prompt bills the quote for its rows past the dense prefix (" + std::to_string(past) +
              " of 37), in its passes and the plan's total: " + pa.error + pb.error);
  }
}

// The session's own state as fixed objects (ResourceManifest::fixed_objects), never planned: every GDN, indexer and PLE
// state once, of its layer's visit, its floor recomputed here from the description alone (float32 state and window, PLE
// history rows and IDs; indexer keys 0), keys scoped to the session and the same in every manifest of it (phases,
// passes, positions, paged_kv modes), none of them among the planned objects, whose keys and bytes they leave as they
// were; a hosted QSA cache adds its K and V (the keys its paged planes have); the floor held to the session's own quote
// (refused past it, unchecked without one); the ledger names each with its payer once and refuses a tampered list; the
// reader refuses a state of another kind; and open()'s Decoder carries the same fixed objects.
uint64_t floor_from_desc(const flyx_state& st) {
  if (st.kind == FLYX_STATE_GDN)
    return 4ull * (uint64_t(st.nv) * st.dv * st.dk + uint64_t(st.conv - 1) * (2ull * st.nk * st.dk + uint64_t(st.nv) * st.dv));
  if (st.kind == FLYX_STATE_PLE) return 4ull * (uint64_t(st.conv - 1) * st.channels + uint64_t(st.width));
  return 0;
}

std::map<uint64_t, std::string> fixed_keys(const ResourceManifest& man) {
  std::map<uint64_t, std::string> out;
  for (const ResourceObject& o : man.fixed_objects)
    if (o.scope == interfaces::ObjectScope::session) out[o.key] = o.name + "/" + std::to_string(o.bytes);
  return out;
}

void check_fixed_objects(const std::string& m, const flyx_model_desc& d, const std::vector<flyx_node>& program,
                         const Qwen4Trunk& t, const ModuleNode& tree, const interfaces::Model& model) {
  const std::string at = m + ": fixed objects";
  const Geometry geo = session(t, kTinyCtx);
  const ManifestRequest pre = bound(continuation(37, 16, 11), geo);
  const Qwen4Manifest q = generate_qwen4_manifest(tree, t, pre, ManifestGenOptions{});
  check(!q.refused(), at + ": the prefill generates: " + q.reason());
  if (q.refused()) return;
  const ResourceManifest& man = q.gen.manifest;

  // One a state, of its layer's visit, its floor the description's, its kind and part as the generator names them.
  size_t want = 0;
  uint64_t floor = 0;
  bool each = true;
  for (const TrunkLayer& L : t.layers) {
    for (const auto& [state, kind, part] : {std::tuple{L.gdn_state, ObjectKind::recurrent_state, 0},
                                            std::tuple{L.ple_state, ObjectKind::recurrent_state, 1},
                                            std::tuple{L.index_state, ObjectKind::kv_exact, 2}}) {
      if (state < 0) continue;
      ++want;
      floor += floor_from_desc(d.states[state]);
      int n = 0;
      for (const ResourceObject& o : man.fixed_objects)
        n += o.state == state && o.kind == kind && o.part == part && o.owner.kind == OwnerKind::visit &&
             o.owner.index == L.layer && o.bytes == floor_from_desc(d.states[state]) && o.fixed && o.persistent &&
             o.scope == interfaces::ObjectScope::session;
      each = each && n == 1;
    }
  }
  const size_t stores = t.ple_table >= 0 ? 1 : 0;
  auto table_key = [&](const ResourceManifest& manifest) {
    uint64_t key = 0;
    for (const ResourceObject& o : manifest.fixed_objects) {
      if (o.fixed_role != interfaces::FixedWeightRole::ple_table) continue;
      check(!key && o.key && o.owner.kind == OwnerKind::model && o.session_id == 0 &&
                o.scope == interfaces::ObjectScope::shared && o.bytes == t.ple_table_bytes && o.bytes > 0,
            at + ": one shared table at its full source size");
      key = o.key;
    }
    return key;
  };
  const uint64_t table = table_key(man);
  check(bool(table) == bool(stores), at + ": a shared PLE table exactly when described");
  check(each && man.fixed_objects.size() == want + stores && want == t.unpaged_states.size() && want > 0,
        at + ": each GDN, indexer and PLE state once, its layer's visit and its floor (" + std::to_string(want) + ")");
  check(man.fixed_floor_bytes() == floor && floor > 0, at + ": the floor is the description's (" +
                                                           std::to_string(floor) + " B)");
  if (floor == 0) return;
  check(interfaces::fixed_objects_refusal(man).empty(), at + ": the list stands");
  bool none_planned = true;
  for (const ResourceObject& o : man.objects)
    none_planned = none_planned && !o.fixed && !(o.kind == ObjectKind::recurrent_state) &&
                   !(o.kind == ObjectKind::kv_exact && o.part == 2);
  check(none_planned, at + ": none among the planned objects (no recurrent_state, no indexer keys there)");

  // The planned objects are what they were without them: the fixed list cleared leaves the same keys and bytes, and the
  // whole manifest's planned bytes do not count a fixed byte (one allocation, one payer).
  {
    uint64_t planned = 0;
    for (const ResourceObject& o : man.objects) planned += o.bytes;
    ResourceManifest bare = man;
    bare.fixed_objects.clear();
    uint64_t bare_planned = 0;
    for (const ResourceObject& o : bare.objects) bare_planned += o.bytes;
    check(keyed(bare, true) == keyed(man, true) && keyed(bare, false) == keyed(man, false) && planned == bare_planned,
          at + ": the planned objects' keys and bytes are untouched by them");
  }

  // The same objects in every manifest of the session: other passes, positions, a decode round, an OFF quote.
  const auto keys = fixed_keys(man);
  auto off = std::make_shared<SessionKvGeometry>(*geo);
  off->cache_home.assign(off->cache_home.size(), KvHome::arena);
  off->paged_kv_mode = PagedKvMode::off;
  for (const auto& [what, r] : {std::pair{"a fresh prompt", bound(continuation(48, 48, 0), geo)},
                                std::pair{"one pass", bound(continuation(37, 0, 11), geo)},
                                std::pair{"a decode round", bound(round_at(48, kTinyCtx), geo)},
                                std::pair{"the capacity round", bound(round_at(0, kTinyCtx), geo)},
                                std::pair{"an OFF session's prefill", bound(continuation(37, 16, 11), Geometry(off))},
                                std::pair{"an OFF session's round", bound(round_at(48, kTinyCtx), Geometry(off))}}) {
    const Qwen4Manifest o = generate_qwen4_manifest(tree, t, r, ManifestGenOptions{});
    check(!o.refused() && fixed_keys(o.gen.manifest) == keys && table_key(o.gen.manifest) == table,
          at + ": " + what + " names the same fixed objects (keys, names, floors): " + o.reason());
  }

  // Keys scoped to the session: another session's are disjoint, its own the same across its manifests.
  {
    ManifestRequest s1 = pre, s2 = pre;
    s1.session_id = 1;
    s2.session_id = 2;
    const Qwen4Manifest a = generate_qwen4_manifest(tree, t, s1, ManifestGenOptions{});
    const Qwen4Manifest b = generate_qwen4_manifest(tree, t, s2, ManifestGenOptions{});
    ManifestRequest s1r = bound(round_at(48, kTinyCtx), geo);
    s1r.session_id = 1;
    const Qwen4Manifest ar = generate_qwen4_manifest(tree, t, s1r, ManifestGenOptions{});
    bool disjoint = !a.refused() && !b.refused();
    for (const auto& [k, v] : fixed_keys(a.gen.manifest)) disjoint = disjoint && !fixed_keys(b.gen.manifest).count(k);
    for (const auto& [k, v] : fixed_keys(a.gen.manifest)) disjoint = disjoint && !keys.count(k);
    bool sessions = true;
    for (const ResourceObject& o : a.gen.manifest.fixed_objects)
      if (o.scope == interfaces::ObjectScope::session) sessions = sessions && o.session_id == 1;
    check(table_key(a.gen.manifest) == table && table_key(b.gen.manifest) == table &&
              table_key(ar.gen.manifest) == table, at + ": the table stays shared across sessions and phases");
    check(disjoint && sessions && fixed_keys(ar.gen.manifest) == fixed_keys(a.gen.manifest),
          at + ": keys scoped to the session (1 and 2 disjoint, 0 apart; session 1's the same at a round)");
  }

  // A hosted QSA cache: its K and V are fixed objects too, with the keys its paged planes have; nothing else changes.
  for (const TrunkLayer& H : t.layers) {
    if (!H.qsa) continue;
    const std::string hat = at + ": hosted QSA on layer " + std::to_string(H.layer);
    const ManifestRequest r = bound(round_at(48, kTinyCtx), with_home(geo, H.kv_cache, KvHome::hosted_qsa));
    const Qwen4Manifest h = generate_qwen4_manifest(tree, t, r, ManifestGenOptions{});
    const Qwen4Manifest p = generate_qwen4_manifest(tree, t, bound(round_at(48, kTinyCtx), geo), ManifestGenOptions{});
    if (h.refused() || p.refused()) {
      check(false, hat + ": generates: " + h.reason() + p.reason());
      continue;
    }
    std::map<uint64_t, std::string> planes;
    for (const ResourceObject& o : p.gen.manifest.objects)
      if (o.kind == ObjectKind::kv_exact && o.owner.index == H.layer) planes[o.key] = o.name;
    int hosted = 0;
    bool same_keys = true;
    for (const ResourceObject& o : h.gen.manifest.fixed_objects) {
      if (o.kind != ObjectKind::kv_exact || o.part > 1) continue;
      ++hosted;
      same_keys = same_keys && planes.count(o.key) && o.state == H.kv_state && o.bytes == 0 &&
                  o.owner.index == H.layer;
    }
    check(hosted == 2 && same_keys && planes.size() == 2 && h.gen.manifest.fixed_objects.size() == want + stores + 2,
          hat + ": its K and V fixed (floor 0: the backend's store), the keys of its paged planes");
    const Qwen4Ledger led = reconcile_qwen4_manifest(h, t, r, ple_disk());
    check(led.ok && h.gen.manifest.fixed_floor_bytes() == floor, hat + ": the ledger reconciles it: " + led.reason);
  }

  // The session's own quote pays for them: past it refused (one would be unpaid), at it or unstated not.
  for (const auto& [own, refused] : {std::pair{floor - 1, true}, std::pair{floor, false}, std::pair{uint64_t(0), false},
                                     std::pair{floor * 1000, false}}) {
    auto g = std::make_shared<SessionKvGeometry>(*geo);
    g->own_device_bytes = own / 2;
    g->own_host_bytes = own - own / 2;
    const Qwen4Manifest o = generate_qwen4_manifest(tree, t, bound(continuation(37, 16, 11), Geometry(g)),
                                                    ManifestGenOptions{});
    check(o.refused() == refused && (!refused || refused_with(o, "own quote")),
          at + ": a session quote of " + std::to_string(own) + " B " + (refused ? "refused" : "taken") + ": " +
              o.reason());
    // The quote is neither identity nor price: the planned objects are the unquoted session's.
    if (!refused) check(keyed(o.gen.manifest, false) == keyed(man, false), at + ": the quote changes no object");
  }

  // The ledger: each state's line names its fixed object and the payer, bytes 0 (the backend's count), the floor once.
  const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, pre, ple_disk());
  size_t named = 0;
  for (const auto& e : led.entries) named += has(e.payer, "fixed object") && has(e.payer, "unpaged_device") && !e.known;
  check(led.ok && named == want && q.gen.manifest.fixed_floor_bytes() == floor,
        at + ": the ledger names each once with its payer and the floor apart: " + led.reason);
  // Counterexamples the ledger refuses: a fixed object listed among the planned (a second payer), one missing, one of
  // another session, one of another floor.
  auto tampered = [&](const std::string& what, const std::function<void(Qwen4Manifest*)>& edit,
                      const std::string& because) {
    Qwen4Manifest bad = q;
    edit(&bad);
    const Qwen4Ledger l = reconcile_qwen4_manifest(bad, t, pre, ple_disk());
    check(!l.ok && has(l.reason, because), at + ": " + what + " refused: " + l.reason);
  };
  tampered("one among the planned objects", [](Qwen4Manifest* b) {
    ResourceObject o = b->gen.manifest.fixed_objects.back();
    b->gen.manifest.fixed_objects.pop_back();
    o.id = int(b->gen.manifest.objects.size());
    b->gen.manifest.objects.push_back(o);
  }, "is fixed but listed among the planned");
  tampered("one missing", [](Qwen4Manifest* b) { b->gen.manifest.fixed_objects.pop_back(); }, "fixed objects");
  if (stores) {
    tampered("the wrong PLE table size", [](Qwen4Manifest* b) {
      for (auto& o : b->gen.manifest.fixed_objects)
        if (o.fixed_role == interfaces::FixedWeightRole::ple_table) ++o.bytes;
    }, "PLE table count or bytes");
  }
  tampered("one of another session", [](Qwen4Manifest* b) { b->gen.manifest.fixed_objects.back().session_id = 7; },
           "fixed objects");
  tampered("one of another floor", [](Qwen4Manifest* b) { b->gen.manifest.fixed_objects.back().bytes += 4; },
           "fixed objects");
  {
    ResourceManifest twice = man;
    ResourceObject o = twice.fixed_objects.front();
    o.id = int(twice.objects.size());
    twice.objects.push_back(o);
    check(has(interfaces::fixed_objects_refusal(twice), "listed among the planned"),
          at + ": a fixed object among the planned objects is refused by the list's own check");
  }

  // The reader: a block's state of another kind is refused (its floor and identity would be another state's).
  for (const TrunkLayer& L : t.layers) {
    const int s = L.gdn_state >= 0 ? L.gdn_state : L.index_state >= 0 ? L.index_state : L.ple_state;
    if (s < 0) continue;
    std::vector<flyx_state> states(d.states, d.states + d.n_states);
    states[size_t(s)].kind = FLYX_STATE_KV;
    flyx_model_desc bad = d;
    bad.states = states.data();
    Qwen4Trunk tb;
    std::string err;
    check(!models::qwen4exp::read_qwen4_trunk(bad, program, &tb, &err) && has(err, "is no FLYX_STATE_"),
          at + ": the reader refuses state " + std::to_string(s) + " of another kind: " + err);
    break;
  }

  // open()'s Decoder (the production route) carries the same fixed objects.
  const GeneratedManifest got = model.generate_tree_manifest(pre);
  check(got.manifest.refusal.empty() && fixed_keys(got.manifest) == keys && table_key(got.manifest) == table,
        at + ": open()'s Decoder names the same fixed objects: " + got.manifest.refusal);
}

// A tied head (Qwen4Trunk::head_tied: the head's matrix is the embedding's table, which head_bytes leaves out to the
// embed object): its step names the one embed object, the whole table read in place, on a prompt pass's last row and
// every round; the objects stay the untied tree's (names, keys, bytes: no copy, no bytes added) and every other use
// too; an untied head names none.
void check_tied_head(const std::string& m, const Qwen4Trunk& t) {
  Qwen4Trunk tu = t, tt = t;
  tu.head_tied = false;
  tt.head_tied = true;
  const ModuleNode untied = models::qwen4exp::build_qwen4_model_tree(tu), tied = models::qwen4exp::build_qwen4_model_tree(tt);
  const auto embed_of = [](const ResourceManifest& man) {
    int e = -1, n = 0;
    for (const auto& o : man.objects)
      if (o.kind == ObjectKind::embed_weights) e = o.id, ++n;
    return n == 1 ? e : -1;
  };
  for (const ManifestRequest& r : {continuation(37, 16, 11), round_at(48, kTinyCtx)}) {
    const std::string at = m + ": a tied head, " + (r.phase == ManifestPhase::decode ? "a round" : "a prompt") + ": ";
    const ManifestRequest rb = bound(r, session(t, kTinyCtx));
    const Qwen4Manifest qu = generate_qwen4_manifest(untied, tu, rb, ManifestGenOptions{});
    const Qwen4Manifest qt = generate_qwen4_manifest(tied, tt, rb, ManifestGenOptions{});
    if (qu.refused() || qt.refused()) {
      check(false, at + "refused: " + qu.reason() + qt.reason());
      continue;
    }
    const ResourceManifest &mu = qu.gen.manifest, &mt = qt.gen.manifest;
    const int e = embed_of(mt);
    bool objects = e >= 0 && embed_of(mu) == e && mu.objects.size() == mt.objects.size();
    for (size_t i = 0; objects && i < mu.objects.size(); ++i)
      objects = mu.objects[i].kind == mt.objects[i].kind && mu.objects[i].name == mt.objects[i].name &&
                mu.objects[i].key == mt.objects[i].key && mu.objects[i].bytes == mt.objects[i].bytes;
    check(objects && mt.objects[size_t(e)].bytes == t.embed_bytes, at + "the untied tree's objects, one embed object");
    bool uses = mu.steps.size() == mt.steps.size();
    int heads = 0;
    for (size_t s = 0; uses && s < mt.steps.size(); ++s) {
      const auto &su = mu.steps[s], &st = mt.steps[s];
      int named_u = 0, named_t = 0;
      for (const auto& u : su.uses) named_u += u.object == e;
      for (const auto& u : st.uses)
        if (u.object == e)
          named_t += st.kind == StepKind::embed || (u.bytes == t.embed_bytes && u.read_in_place_bytes == t.embed_bytes &&
                                                    u.access == Access::read);
      const bool head = st.kind == StepKind::head;
      heads += head;
      uses = uses && su.kind == st.kind && named_u == (st.kind == StepKind::embed ? 1 : 0) &&
             named_t == named_u + (head ? 1 : 0) && st.uses.size() == su.uses.size() + (head ? 1 : 0);
    }
    check(uses && heads > 0, at + "each head step names the whole table once beside its own; nothing else changes");
  }
}

void run_model(const std::string& path, const std::string& name, bool real) {
  ModelFile file;
  std::string error;
  if (!file.open(path, &error)) {
    check(false, name + ": opens: " + error);
    return;
  }
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.vision = false;
  const auto model = interfaces::open_model(file, mo, &error);
  if (!model) {
    check(false, name + ": open_model: " + error);
    return;
  }
  const flyx_model_desc& d = model->desc();
  const std::vector<flyx_node> program = model->prefill_program();
  Qwen4Trunk t;
  if (!models::qwen4exp::read_qwen4_trunk(d, program, &t, &error)) {
    check(false, name + ": the trunk reads: " + error);
    return;
  }
  const std::vector<flyx_node> round = model->round_program(0, 0, false);
  check(model->drafters() == 0, name + ": no drafter without speculation");
  check(models::qwen4exp::read_qwen4_round(d, round, &t, &error) && t.round_read,
        name + ": open()'s no-spec round program reads against the trunk: " + error);
  int attn = 0, qsa = 0, moe = 0, ple = 0;
  for (const TrunkLayer& L : t.layers) {
    attn += L.attention;
    qsa += L.qsa;
    moe += L.moe;
    ple += L.ple >= 0;
  }
  std::printf("%s: %zu layers (%d attention, %d QSA, %d GDN; %zu target caches), %d MoE (E=%d top-%d, %s gate/up, "
              "prior %s), %d PLE, hc %d x %d; dense %llu (PLE weights %llu), experts %llu, PLE table %llu, "
              "embed %llu, head %llu (output_hc %llu)%s\n",
              name.c_str(), t.layers.size(), attn, qsa, int(t.layers.size()) - attn, t.kv_cache_layer.size(), moe,
              t.layers.empty() ? 0 : t.layers[0].n_experts, t.layers.empty() ? 0 : t.layers[0].top_k,
              !t.layers.empty() && t.layers[0].separate_gate_up ? "separate" : "merged",
              !t.layers.empty() && !t.layers[0].expert_prior.empty() ? "from the file" : "none", ple, t.streams,
              t.hidden,
              (unsigned long long)std::accumulate(t.layers.begin(), t.layers.end(), uint64_t(0),
                                                  [](uint64_t a, const TrunkLayer& L) { return a + L.dense_bytes(); }),
              (unsigned long long)std::accumulate(t.layers.begin(), t.layers.end(), uint64_t(0),
                                                  [](uint64_t a, const TrunkLayer& L) { return a + L.ple_bytes; }),
              (unsigned long long)std::accumulate(t.layers.begin(), t.layers.end(), uint64_t(0),
                                                  [](uint64_t a, const TrunkLayer& L) { return a + L.expert_bytes; }),
              (unsigned long long)t.ple_table_bytes, (unsigned long long)t.embed_bytes,
              (unsigned long long)t.head_object_bytes(), (unsigned long long)t.output_hc_bytes,
              t.head_tied ? " (tied)" : "");
  for (int rows : {512, 2048, 4096}) {
    const auto ws = models::qwen4exp::qwen4_generic_workspace(t, rows, true);
    std::printf("  %s: generic workspace estimate at %d rows: %llu bytes (", name.c_str(), rows,
                (unsigned long long)ws.bytes);
    for (const auto& item : ws.items) std::printf(" %s %llu;", item.name.c_str(), (unsigned long long)item.bytes);
    std::printf(" )\n");
  }
  check(t.program_taps == 0 && t.program_contexts == 0, name + ": no taps or drafter contexts without speculation");
  check(t.hc && t.output_hc >= 0 && !t.output_hc_weights.empty(), name + ": hyper-connections with output_hc");
  check(qsa > 0 && attn > 0 && moe == int(t.layers.size()), name + ": QSA attention and MoE layers");

  check_claims(name, d, t);
  check_file_coverage(name, file, d, t.layers.size());
  check_cache_ordinals(name, d, t);
  const ModuleNode tree = models::qwen4exp::build_qwen4_model_tree(t);
  check_tree(name, d, t, tree);
  check_manifest(name, d, t, tree);
  check_refusals(name, t, tree);
  check_round_program(name, d, t, program, round);
  check_source(name, d, t, tree, program, round);
  check_workspace_backend(name, t, tree, real ? 8192 : kTinyCtx);
  check_decode(name, t, tree, kTinyCtx, true, false);
  check_decode(name, t, tree, kTinyCtx, false, true);
  check_decode(name, t, tree, kTinyCtx, true, true, FLYX_MAX_WIDE_ROWS);  // no-spec with wide rounds: +64
  check_tied_head(name, t);
  if (const Qwen4Trunk t3 = three_caches(t); attention_layers(t3) >= 3) {  // the 2-layer parent has one GDN layer to turn
    const ModuleNode tree3 = models::qwen4exp::build_qwen4_model_tree(t3);
    check_mixed(name + " (three caches)", t3, tree3, kTinyCtx, true);
    check_mixed(name + " (three caches)", t3, tree3, kTinyCtx, false);
    // Plain attention beside QSA in one session: the plain layers' steps name no selection and read every position.
    int stamped = 0;
    bool plain_ok = true;
    for (int64_t v : {int64_t(48), int64_t(200)}) {
      const ManifestRequest r = bound(round_at(v - 1, kTinyCtx), session(t3, kTinyCtx));
      const Qwen4Manifest q = generate_qwen4_manifest(tree3, t3, r, ManifestGenOptions{});
      plain_ok = plain_ok && indexers_match(t3, q.gen.manifest) && stamps_match(t3, q, true, &stamped);
    }
    check(plain_ok, name + " (three caches): plain attention beside QSA: a selection on the QSA steps only");
  }
  check_native_pricing(name, d, program, t, tree, real ? 8192 : kTinyCtx);
  check_fixed_objects(name, d, program, t, tree, *model);
  if (real) {
    // The local session: --ctx 8192 --kv 16 --no-spec --ple disk --ple-hot-mb 0 --no-vision (the geometry as given).
    check_decode(name, t, tree, 8192, false, true);
    check_decode(name, t, tree, 8192, true, false);
    check_decode(name, t, tree, 8192, true, false, FLYX_MAX_WIDE_ROWS);
    check_mixed(name, t, tree, 8192, false);
    for (int wide : {FLYX_MAX_ROWS, FLYX_MAX_WIDE_ROWS}) {
      const ManifestRequest req = bound(round_at(4096, 8192, false), session(t, 8192, KvHome::paged, wide));
      const Qwen4Manifest q = generate_qwen4_manifest(tree, t, req, ManifestGenOptions{});
      const Qwen4Ledger led = reconcile_qwen4_manifest(q, t, req, ple_disk());
      if (q.refused()) continue;
      const auto& man = q.gen.manifest;
      std::printf("  %s: --ctx 8192 --kv 16 (wide_rows %d, kv_cap %lld) round at 4096: %zu objects, %zu steps; K/V "
                  "%llu (%d objects), weights %llu, graph %llu; ledger %s, %zu lines, fixed device %llu, PLE host "
                  "%llu\n",
                  name.c_str(), wide, (long long)q.geometry->kv_cap, man.objects.size(), man.steps.size(),
                  (unsigned long long)sum_kind(man, ObjectKind::kv_exact), count_kind(man, ObjectKind::kv_exact),
                  (unsigned long long)(sum_kind(man, ObjectKind::dense_weights) +
                                       sum_kind(man, ObjectKind::expert_group) +
                                       sum_kind(man, ObjectKind::embed_weights) +
                                       sum_kind(man, ObjectKind::head_weights)),
                  (unsigned long long)sum_kind(man, ObjectKind::graph), led.ok ? "ok" : led.reason.c_str(),
                  led.entries.size(), (unsigned long long)led.fixed_device_bytes,
                  (unsigned long long)led.ple_table_host_bytes);
      if (wide == FLYX_MAX_ROWS)
        for (const auto& e : led.entries)
          std::printf("    %s: %s%llu -> %s\n", e.what.c_str(), e.known ? "" : "(backend's) ",
                      (unsigned long long)e.bytes, e.payer.c_str());
    }
  }

  // open()'s Decoder routes an eligible no-spec trunk: a request without a session K/V geometry is refused with its
  // reason (never an empty manifest taken for "none declared"), prefill and decode, through both overrides; with one,
  // its paged K/V objects are generate_qwen4_manifest's.
  for (const ManifestRequest& r : {continuation(37, 16, 11), round_at(48, kTinyCtx)}) {
    const std::string at = name + ": open()'s " + (r.phase == ManifestPhase::decode ? "decode" : "prefill");
    const ResourceManifest man = model->resource_manifest(r);
    const GeneratedManifest gen = model->generate_tree_manifest(r);
    check(has(man.refusal, "kv_geometry") && man.objects.empty() && man.steps.empty() &&
              gen.manifest.refusal == man.refusal && gen.manifest.objects.empty(),
          at + " manifest without a geometry is refused with the reason: '" + man.refusal + "'");
    const ManifestRequest rb = bound(r, session(t, kTinyCtx));
    const ResourceManifest with = model->resource_manifest(rb);
    const Qwen4Manifest want = generate_qwen4_manifest(tree, t, rb, ManifestGenOptions{});
    check(with.refusal.empty() && !with.objects.empty() && keyed(with, false) == keyed(want.gen.manifest, false),
          at + " manifest on a geometry names generate_qwen4_manifest's K/V objects: '" + with.refusal + "'");
  }
  if (const ModuleNode* mt = model->model_tree())
    check(models::common::unfold_model_tree(*mt).visits.size() == t.layers.size(),
          name + ": open()'s model_tree() is the trunk's (one visit a layer)");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: qwen4exp_tree_test <qwen4exp assets dir> [a real Qwen4 GGUF's first shard]\n");
    return 2;
  }
  const std::string dir = argv[1];
  check_input_scale_rule();
  for (const char* name : {"qwen4_moe", "qwen4_q8_exp", "qwen4exp_parent", "qwen4_35b"})
    run_model(dir + "/" + name + ".gguf", name, false);
  // Opt-in: a real file, mapped (its routers read for the prior's fingerprint, no expert or table bytes).
  if (argc > 2) run_model(argv[2], "real", true);
  return flyx::test::finish("qwen4exp_tree_test");
}
