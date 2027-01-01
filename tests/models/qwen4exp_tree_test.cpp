// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4's ModelTree and its manifests on the tiny files of tests/e2e/make_qwen4exp.py, by the tensors' names
// (tests/models/tree_by_name.h), and what the shared description takes from Qwen4 alone:
//   - every tensor of the file read once by the description's weights, merged ones (attn_qkv_gate, ffn_gate_up_exps,
//     hc_*_down_inject) in views of their rows;
//   - hyper-connections' EXPAND in the embedding's step and their COLLAPSE in the head's, in a layer's workspace each;
//   - a hosted QSA cache: the session's own memory, so no K or V object, its layers' selections as before, a pass wider
//     than its ring refused;
//   - a block drafter's taps: each an object its layer's step writes and the context's reads, after the head.
//
//   qwen4exp_tree_test <qwen4exp assets dir>
//   qwen4exp_tree_test <a Qwen4 GGUF's first shard> [its drafter's GGUF]
//     the same checks on a real file, and what a 32K session of it takes, by object kind
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "tests/common/check.h"
#include "tests/models/open_files.h"
#include "tests/models/tree_by_name.h"

using namespace flyx;
using namespace flyx::test::by_name;
using flyx::test::check;
using flyx::test::open_files;
using flyx::test::Opened;

namespace {

int count(const ResourceManifest& m, ObjectKind kind) {
  int n = 0;
  for (const ResourceObject& o : m.objects) n += o.kind == kind;
  return n;
}

bool has_block(const flyx_model_desc& d, int kind) {
  for (int b = 0; b < d.n_blocks; ++b)
    if (d.blocks[b].kind == kind) return true;
  return false;
}

// The steps the hyper-connections run in hold a layer's workspace, where the model has them.
void check_streams(const std::string& what, const interfaces::Model& m) {
  const bool streams = has_block(m.desc(), FLYX_BLOCK_HC);
  const size_t caches = target_attention(m.desc(), m.prefill_program()).size();
  for (const ManifestPhase phase : {ManifestPhase::prefill, ManifestPhase::decode}) {
    uint64_t layer = 0;
    bool held = true;
    const ResourceManifest man = m.generate_tree_manifest(request(phase, 1, false, caches)).manifest;
    for (const auto& s : man.steps)
      if (s.kind == StepKind::layer && s.rows == man.steps.front().rows) layer = s.workspace_bytes();
    for (const auto& s : man.steps)
      if (s.kind == StepKind::embed && s.rows == man.steps.front().rows) held = held && s.workspace_bytes() == layer;
    for (const auto& s : man.steps)
      if (s.kind == StepKind::head && s.rows == man.steps.front().rows) held = held && s.workspace_bytes() >= layer;
    check(layer > 0 && held == streams, what + "the embedding's step and the head's hold a layer's workspace exactly "
                                               "where hyper-connections run in them");
  }
}

// Every target cache hosted: as on the session's slots but for the K and V objects.
void check_hosted(const std::string& what, const interfaces::Model& m) {
  const auto attention = target_attention(m.desc(), m.prefill_program());
  for (const ManifestPhase phase : {ManifestPhase::prefill, ManifestPhase::decode}) {
    const ResourceManifest paged = m.generate_tree_manifest(request(phase, 1, false, attention.size())).manifest;
    const ResourceManifest hosted =
        m.generate_tree_manifest(request(phase, 1, false, attention.size(), KvHome::hosted_qsa)).manifest;
    bool same = hosted.refusal.empty() && paged.steps.size() == hosted.steps.size();
    for (size_t i = 0; same && i < paged.steps.size(); ++i) {
      const auto &p = paged.steps[i], &h = hosted.steps[i];
      size_t kv = 0;
      for (const auto& u : p.uses) kv += paged.objects[size_t(u.object)].kind == ObjectKind::kv_exact;
      same = p.kind == h.kind && p.visit == h.visit && p.kv_indexer == h.kv_indexer &&
             p.indexed_cache == h.indexed_cache && p.uses.size() == h.uses.size() + kv;
    }
    check(same && count(hosted, ObjectKind::kv_exact) == 0 &&
              count(paged, ObjectKind::kv_exact) == int(2 * attention.size()) &&
              hosted.objects.size() + 2 * attention.size() == paged.objects.size(),
          what + "hosted caches: no K or V object, every step as with paged ones (" + hosted.refusal + ")");
  }
  ManifestRequest wide = request(ManifestPhase::prefill, 0, false, attention.size(), KvHome::hosted_qsa);
  wide.pass_rows = wide.rows = 2 * kPassRows;
  check(has(m.resource_manifest(wide).refusal, "rows_cap"), what + "a pass wider than a hosted cache's ring refused");
}

// A block drafter's taps, each written by one step before the context's that reads it, which follows the head's.
void check_taps(const std::string& what, const interfaces::Model& m, int n_taps) {
  const size_t caches = target_attention(m.desc(), m.prefill_program()).size();
  ManifestRequest r = request(ManifestPhase::prefill, 0, true, caches);
  r.rows = r.pass_rows;
  const ResourceManifest man = m.generate_tree_manifest(r).manifest;
  check(man.refusal.empty() && !man.steps.empty() && man.steps.back().kind == StepKind::drafter_context,
        what + "the drafter's context closes the pass: " + man.refusal);
  if (!man.refusal.empty() || man.steps.empty()) return;
  std::map<int, int> writes;  // a tap the context reads -> the steps that write it
  for (const auto& u : man.steps.back().uses)
    if (man.objects[size_t(u.object)].kind == ObjectKind::feature_tap) writes[u.object] = 0;
  for (const auto& s : man.steps)
    for (const auto& u : s.uses)
      if (u.access != interfaces::Access::read && writes.count(u.object)) ++writes[u.object];
  bool once = int(writes.size()) == n_taps;
  for (const auto& [object, n] : writes) once = once && n == 1;
  check(once, what + "the context reads its " + std::to_string(n_taps) + " taps, each written by one step");
}

Totals check_model(const std::string& what, const Opened& o) {
  check(o.model != nullptr, what + "opens: " + o.error);
  if (!o.model) return {};
  const Totals t = check_tree(what, *o.model, std::string(o.model->drafter()) == "mtp");
  check_streams(what, *o.model);
  const auto attention = target_attention(o.model->desc(), o.model->prefill_program());
  if (std::all_of(attention.begin(), attention.end(), [](const flyx_attn_block* a) { return a->has_indexer != 0; }))
    check_hosted(what, *o.model);
  return t;
}

void test_tiny(const std::string& dir) {
  interfaces::ModelOptions plain;
  plain.speculative = false;
  for (const char* name : {"qwen4_moe", "qwen4_35b", "qwen4_35b_gate_up_exps", "qwen4_27b", "qwen4_4b", "qwen4_q8_exp",
                           "qwen4_plain", "qwen4_recurrent", "qwen4exp_embedded_mtp", "qwen4exp_nvfp4",
                           "qwen4exp_mixed"}) {
    const std::string path = dir + "/" + name + ".gguf", what = std::string(name) + ": ";
    const Opened o = open_files(path);
    check_model(what, o);
    if (!o.model) continue;
    const flyx_model_desc& d = o.model->desc();
    // What a file holds and nothing runs: the indexer of an attention that reads every token (an MTP's always does).
    const size_t layers = child(*o.model->model_tree(), ModuleKind::sequence)->children.size();
    const std::string mtp = "blk." + std::to_string(layers) + ".";
    std::vector<std::string> unread{mtp + "indexer."};
    if (std::string(name) == "qwen4exp_nvfp4") unread.push_back("blk.1.indexer.");  // compress_ratios [0, 0]
    check_file_read_once(what, *o.file, d, unread);
    if (mtp_block(d) < 0) continue;
    const Opened alone = open_files(path, {}, plain);
    check_model(what + "without its MTP: ", alone);
    if (alone.model) check_file_read_once(what + "without its MTP: ", *alone.file, alone.model->desc(), {mtp});
  }
  const Opened o = open_files(dir + "/qwen4exp_parent.gguf", {dir + "/qwen4exp_dflash2.gguf"});
  check(o.model != nullptr && std::string(o.model->drafter()) == "dflash2", "a DFlash2 companion: " + o.error);
  if (!o.model) return;
  for (int b = 0; b < o.model->desc().n_blocks; ++b)
    if (o.model->desc().blocks[b].kind == FLYX_BLOCK_DFLASH2)
      check_taps("a DFlash2 companion: ", *o.model, o.model->desc().blocks[b].dflash2.n_taps);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: qwen4exp_tree_test <qwen4exp assets dir> | <GGUF> [<drafter GGUF>]\n");
    return 2;
  }
  try {
    if (std::filesystem::is_directory(argv[1])) {
      test_tiny(argv[1]);
    } else {
      interfaces::ModelOptions plain;
      plain.speculative = argc > 2;
      const Opened o = open_files(argv[1], std::vector<std::string>(argv + 2, argv + argc), plain);
      const Totals t = check_model("", o);
      std::printf("a session of %lld positions, GB: %.2f beside the experts, %.2f of experts as stored, "
                  "%.2f of drafter, %.2f of K/V\n",
                  static_cast<long long>(kContext), t.dense / 1e9, t.experts / 1e9, t.drafter / 1e9, t.kv / 1e9);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("qwen4exp_tree");
}
