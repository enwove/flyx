// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block drafter is one drafter whichever way it comes: from its authors' directory (config.json and safetensors),
// from the .flyx files python/convert makes of that directory, alone and in its model's file, and from a .flyx file
// that holds it as the engine describes it ("draft" and "draft.*" tensors: files of earlier builds, written here).
// Each gives the same canonical config and tensors, byte for byte, the same model description and, drafting on the CPU
// reference backend, the same tokens in the same rounds.  Every .flyx asset with a drafter is taken (tiny.flyx,
// tiny_dspine.flyx, tiny_draft_eagle4.flyx, ...); its source.draft names the directory it was made of.
// Then what is read, and refused, of a directory: published configs edited, Gemma 4's assistant.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "models/drafters/directory.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/models/drafters/canonical_file.h"

namespace {

namespace fs = std::filesystem;
using flyx::models::drafters::DirectoryDraft;
using flyx::testing::FlyxParts;
using flyx::testing::read_flyx_parts;
using nlohmann::json;

// The model with one companion added from `path`.
bool with(const std::string& model, const std::string& path, flyx::ModelFile* f) {
  std::string err;
  if (!f->open(model, &err) || !f->add(path, &err)) {
    std::printf("FAIL %s: %s\n", path.c_str(), err.c_str());
    ++flyx::test::failures;
    return false;
  }
  return true;
}

bool same_view(const flyx_tensor_view* a, const flyx_tensor_view* b) {
  if (!a || !b) return a == b;
  return a->dtype == b->dtype && a->ndim == b->ndim && std::equal(a->shape, a->shape + a->ndim, b->shape) &&
         a->nbytes == b->nbytes && std::memcmp(a->data, b->data, size_t(a->nbytes)) == 0;
}

// The same canonical config and tensors.
bool same_draft(const DirectoryDraft& a, const DirectoryDraft& b) {
  return a.config == b.config && std::equal(a.tensors.begin(), a.tensors.end(), b.tensors.begin(), b.tensors.end(),
                                            [](const auto& x, const auto& y) {
                                              return x.first == y.first && same_view(&x.second, &y.second);
                                            });
}

// A model with a drafter, opened from `path` and the drafter's file or directory beside it (none: ""): its
// description, and the reply and rounds of a prompt it drafts for.
struct Opened {
  flyx::ModelFile file;
  std::unique_ptr<flyx::interfaces::Model> model;
  std::vector<int32_t> reply;
  int rounds = 0, drafted = 0, accepted = 0;
};

bool open_drafting(const std::string& path, const std::string& beside, const std::string& kind, Opened* o,
                   std::string* err) {
  flyx::interfaces::ModelOptions mo;
  mo.drafter = kind;
  if (!o->file.open(path, err) || (!beside.empty() && !o->file.add(beside, err)) ||
      !(o->model = flyx::interfaces::open_model(o->file, mo, err)))
    return false;
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.kv = FLYX_KV_16;
  eo.kv_method = "exact";
  eo.lookup = false;
  eo.adaptive = false;  // the stop rule learns from measured round costs
  eo.adaptive_given = true;
  eo.drafter = kind;
  eo.width = 3;
  if (!beside.empty()) eo.drafter_files = {beside};
  flyx::Engine engine;
  if (!engine.load(path, eo, err)) return false;
  flyx::Session session(&engine);
  if (!session.init(err)) return false;
  flyx::GenerateRequest rq;
  rq.prompt = {5, 17, 33, 9, 300, 301, 302, 303, 11, 500, 7};
  rq.max_new_tokens = 24;
  rq.ignore_eos = true;
  flyx::GenerateResult r;
  auto collect = [&](std::string_view, const int32_t* t, int n) {
    o->reply.insert(o->reply.end(), t, t + n);
    return true;
  };
  if (flyx::generate(session, rq, collect, &r, err) != 0) return false;
  o->rounds = r.usage.rounds, o->drafted = r.usage.drafted, o->accepted = r.usage.accepted_drafts;
  return true;
}

// The same description but for the names the files give its tensors.
bool same_model(const flyx_model_desc& a, const flyx_model_desc& b) {
  if (a.hidden != b.hidden || a.vocab != b.vocab || a.n_weights != b.n_weights || a.n_states != b.n_states ||
      a.n_blocks != b.n_blocks)
    return false;
  for (int i = 0; i < a.n_weights; ++i)
    if (!same_view(a.weights[i].t, b.weights[i].t) || !same_view(a.weights[i].scale, b.weights[i].scale) ||
        !same_view(a.weights[i].scale2, b.weights[i].scale2) || a.weights[i].activations != b.weights[i].activations)
      return false;
  for (int i = 0; i < a.n_blocks; ++i)
    if (a.blocks[i].kind != b.blocks[i].kind) return false;
  return true;
}

// A .flyx asset with a drafter against the directory it was made of, beside the same model.
void same_as_directory(const std::string& dir, const std::string& name, const fs::path& tmp) {
  const std::string path = dir + "/" + name;
  FlyxParts plain = read_flyx_parts(path);
  const bool alone = plain.header.contains("directory_config");
  const std::string published = dir + "/" + plain.header["source"]["draft"].get<std::string>();
  if (alone)
    plain = read_flyx_parts(dir + (name.find("qwen3") != std::string::npos ? "/tiny_qwen3.flyx" : "/tiny.flyx"));
  plain.header.erase("bundled");
  plain.header.erase("requires");
  const std::string model = (tmp / "model.flyx").string(), canonical = (tmp / "canonical.flyx").string();
  check(flyx::testing::write_flyx_parts(model, plain), "write " + model);

  flyx::ModelFile a, b;
  std::string err;
  if (!with(model, published, &a) || !(alone ? with(model, path, &b) : b.open(path, &err)))
    return check(false, name + ": opens " + err);
  const DirectoryDraft want = flyx::models::drafters::directory_draft(a.companion(0));
  check(b.companions() == 1 && same_draft(want, flyx::models::drafters::directory_draft(b.companion(0))),
        name + ": the config and " + std::to_string(want.tensors.size()) + " tensors of its directory, byte for byte");
  FlyxParts own = alone ? flyx::testing::drafter_parts() : plain;
  flyx::testing::add_canonical(want, &own);
  check(flyx::testing::write_flyx_parts(canonical, own), "write " + canonical);

  const std::string kind = want.config.at("kind");
  Opened from_dir, from_file, from_canonical;
  check(open_drafting(model, published, kind, &from_dir, &err), name + ": its directory drafts " + err);
  check(open_drafting(alone ? model : path, alone ? path : "", kind, &from_file, &err), name + ": drafts " + err);
  check(open_drafting(alone ? model : canonical, alone ? canonical : "", kind, &from_canonical, &err),
        name + ": the drafter as the engine describes it drafts " + err);
  if (!from_dir.model || !from_file.model || !from_canonical.model) return;
  auto as_directory = [&](const Opened& o) {
    return same_model(from_dir.model->desc(), o.model->desc()) && o.reply.size() == 24 && o.reply == from_dir.reply &&
           o.rounds == from_dir.rounds && o.drafted == from_dir.drafted && o.accepted == from_dir.accepted;
  };
  check(from_dir.drafted > 0 && as_directory(from_file) && as_directory(from_canonical),
        name + ": the directory's model, tokens and " + std::to_string(from_dir.rounds) + " rounds (" +
            std::to_string(from_dir.accepted) + " of " + std::to_string(from_dir.drafted) + " drafts accepted)");
}

// Every .flyx asset that holds a drafter as published.
void files(const std::string& dir) {
  const fs::path tmp = fs::temp_directory_path() / ("flyx-drafter-files-test-" + std::to_string(flyx::os::process_id()));
  fs::create_directories(tmp);
  int alone = 0, with_model = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    const std::string name = e.path().filename().string();
    if (!name.starts_with("tiny") || !name.ends_with(".flyx")) continue;
    const json requires_ = read_flyx_parts(e.path().string()).header.value("requires", json::array());
    if (std::find(requires_.begin(), requires_.end(), "directory_config") == requires_.end()) continue;
    same_as_directory(dir, name, tmp);
    ++(name.starts_with("tiny_draft") || name.starts_with("tiny_dspark_") ? alone : with_model);
  }
  check(alone >= 9 && with_model >= 18, std::to_string(alone) + " drafter files and " + std::to_string(with_model) +
                                            " models with a drafter compared");
  std::error_code ec;
  fs::remove_all(tmp, ec);
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 2) return std::fprintf(stderr, "usage: drafter_dir_test ASSETS\n"), 2;
  const std::string dir = argv[1], model = dir + "/tiny_gguf.gguf";
  files(dir);
  {
    // A part the build does not know, required beside the drafter's (what a build before this one finds in every
    // file with a drafter as published): refused by its name, in the model's file and in one beside it.
    const std::string later = (fs::temp_directory_path() / ("flyx-later-part-" +
                               std::to_string(flyx::os::process_id()) + ".flyx")).string();
    for (const char* name : {"/tiny.flyx", "/tiny_draft.flyx"}) {
      FlyxParts parts = read_flyx_parts(dir + name);
      parts.header["requires"].push_back("later");
      check(flyx::testing::write_flyx_parts(later, parts), "write " + later);
      const bool alone = parts.header.contains("directory_config");
      flyx::ModelFile f;
      std::string err;
      const bool read = alone ? with(model, later, &f) : f.open(later, &err);
      const bool refused = read && !flyx::interfaces::open_model(f, {}, &err) &&
                           err.find("\"later\"") != std::string::npos;
      check(refused, std::string(name + 1) + " requiring a part of a later build: refused (" + err + ")");
    }
    std::error_code ec;
    fs::remove(later, ec);
  }
  {
    // speculators' layout of z-lab's drafter: the same one, but that it does not say how many layers its target has.
    flyx::ModelFile a, b;
    if (!with(model, dir + "/hf_draft_zlab", &a) || !with(model, dir + "/hf_draft", &b)) return 1;
    DirectoryDraft zlab = flyx::models::drafters::directory_draft(a.companion(0));
    check(zlab.config["target"]["layers"] == 8, "z-lab's config names its target's layers");
    zlab.config["target"]["layers"] = nullptr;
    check(same_draft(zlab, flyx::models::drafters::directory_draft(b.companion(0))),
          "speculators' layout: the same drafter");
  }
  {
    flyx::ModelFile file;
    if (!with(model, dir + "/hf_dspine", &file)) return 1;
    auto raw = file.companion(0);
    uint32_t bits = 0x80000000u;
    flyx_tensor_view terminal{"selected_prefix_bridge.out.weight", FLYX_DT_F32, 1, {1}, &bits, sizeof(bits)};
    for (auto it = raw.tensors.begin(); it != raw.tensors.end(); ++it)
      if (flyx::models::drafters::inner_name(it->name) == terminal.name) { raw.tensors.erase(it); break; }
    raw.tensors.push_back(terminal);
    check(!flyx::models::drafters::directory_draft(raw).tensors.empty(), "negative floating zero is a zero terminal");
    raw.tensors.back().dtype = FLYX_DT_I32;
    bool rejected = false;
    try { flyx::models::drafters::directory_draft(raw); }
    catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("floating point") != std::string::npos; }
    check(rejected, "the integer with only its sign bit set is an invalid terminal projection");
  }
  {
    flyx::ModelFile f;
    std::string err;
    const bool opened = f.open(dir + "/hf_draft_zlab", &err);
    check(!opened && err.find("a drafter alone") != std::string::npos, "a drafter's directory is no model (" + err + ")");
  }
  {
    // Null optional draft_vocab_size / rope_theta fall back cleanly, and deeply nested config.json is rejected.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-drafter-dir-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::copy(fs::path(dir) / "hf_draft", tmp, fs::copy_options::recursive, ec);
    check(!ec, "copy hf_draft fixture: " + ec.message());
    int vocab = 0;
    {
      std::ifstream in(tmp / "config.json");
      auto cfg = nlohmann::json::parse(in);
      cfg["draft_vocab_size"] = nullptr;
      vocab = cfg["transformer_layer_config"].at("vocab_size").get<int>();
      cfg["transformer_layer_config"].erase("rope_parameters");
      cfg["transformer_layer_config"]["rope_theta"] = nullptr;
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << cfg.dump();
    }
    {
      flyx::ModelFile f;
      if (with(model, tmp.string(), &f)) {
        const auto draft = flyx::models::drafters::directory_draft(f.companion(0));
        check(draft.config.at("target").at("vocab") == vocab && draft.config.at("rope_theta") == 10000.0,
              "explicit null draft_vocab_size and rope_theta select the layer vocabulary and default theta");
      }
    }
    {
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << R"({"dflash_config":{},"architectures":["DFlash2DraftModel"],"x":)" << std::string(200, '[')
          << std::string(200, ']') << "}";
    }
    {
      flyx::ModelFile f2;
      std::string err;
      check(f2.open(model, &err) && !f2.add(tmp.string(), &err) && err.find("nest") != std::string::npos,
            "deeply nested drafter config.json is rejected cleanly: " + err);
    }
    // A config whose target_layer_ids reach num_target_layers counts the target's hidden states (Inco's drafter for
    // Inkling-2): its ids are the taps as they are, the last the final norm's output; the selector's soft cap and its
    // mode come along.
    fs::remove_all(tmp, ec);
    fs::copy(fs::path(dir) / "hf_draft_zlab", tmp, fs::copy_options::recursive, ec);
    {
      std::ifstream in(tmp / "config.json");
      auto cfg = nlohmann::json::parse(in);
      const int n_target = cfg.at("num_target_layers").get<int>();
      cfg["dflash_config"]["target_layer_ids"] = {1, 2, n_target};
      cfg["dflash_config"]["final_logit_softcapping"] = 30.0;
      cfg["dflash_config"]["selector_softcap_mode"] = "after_correction";
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << cfg.dump();
    }
    {
      flyx::ModelFile f3;
      std::string err;
      const bool ok = f3.open(model, &err) && f3.add(tmp.string(), &err);
      const auto draft = ok ? flyx::models::drafters::directory_draft(f3.companion(0)).config : nlohmann::json::object();
      const auto taps = ok ? draft["taps"].get<std::vector<int>>() : std::vector<int>{};
      const int n_target = ok ? draft["target"]["layers"].get<int>() : -1;
      check(ok && taps == std::vector<int>({1, 2, n_target}) && draft.value("softcap", 0.0) == 30.0 &&
                draft.value("softcap_mode", "") == "after_correction",
            "target_layer_ids that reach num_target_layers are the taps as they are, with the soft cap and its mode: " +
                err);
    }
    fs::remove_all(tmp, ec);
  }
  {
    // DSpine's training-only fields (the refinement's weight, the bridge's kappa) take Tencent's readers' values, and
    // nothing else is read: a negative weight, a bridge key of another kind or a kappa that is no number is refused.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-dspine-dir-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    auto refused = [&](const std::string& what, auto edit) {
      fs::remove_all(tmp, ec);
      fs::copy(fs::path(dir) / "hf_dspine_window", tmp, fs::copy_options::recursive, ec);
      nlohmann::json cfg;
      {
        std::ifstream in(tmp / "config.json");
        cfg = nlohmann::json::parse(in);
      }
      edit(cfg);
      {
        std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
        out << cfg.dump();
      }
      flyx::ModelFile f;
      std::string err;
      const bool added = f.open(model, &err) && f.add(tmp.string(), &err);
      flyx::interfaces::ModelOptions o;
      o.drafter = "none";
      check(added && flyx::interfaces::open_model(f, o, &err), "unselected directory skips unsupported semantics: " + err);
      o.speculative = true;
      o.drafter = "dspine";
      check(added && !flyx::interfaces::open_model(f, o, &err) && err.find("DSpine") != std::string::npos,
            "a DSpine config with " + what + " refused: " + err);
    };
    constexpr const char *kRefine = "selected_prefix_last_write_refine", *kBridge = "selected_prefix_code_bridge";
    refused("a negative refinement weight", [&](json& c) { c["dflash_config"][kRefine]["weight"] = -1; });
    refused("a bridge key of another kind", [&](json& c) { c["dflash_config"][kBridge]["scale"] = 2; });
    refused("a kappa that is no number", [&](json& c) { c["dflash_config"][kBridge]["kappa"] = "10"; });
    // A boolean is no number, whichever field holds it.
    for (const char* key : {"code_size", "rank", "eps", "kappa"})
      refused(key, [&](json& c) { c["dflash_config"][kBridge][key] = true; });
    for (const char* key : {"version", "head_topk", "weight"})
      refused(key, [&](json& c) { c["dflash_config"][kRefine][key] = true; });
    for (const char* key : {"head_topk", "first_exact"})
      refused(key, [&](json& c) { c["code_bridge_second_pass"][key] = true; });
    fs::remove_all(tmp, ec);
  }
  {
    // Another architecture's own drafter (Gemma 4's assistant, tiny_gemma4.py's) beside a model whose hooks do not
    // claim it: refused by its kind, chosen or not.
    for (const char* drafter : {"mtp", "none"}) {
      flyx::ModelFile f;
      std::string err;
      flyx::interfaces::ModelOptions o;
      o.speculative = true;
      o.drafter = drafter;
      const bool refused = with(model, dir + "/tiny_gemma4_assistant", &f) && !flyx::interfaces::open_model(f, o, &err) &&
                           err.find("a drafter of kind 'gemma4_mtp', which a qwen35 model does not run") !=
                               std::string::npos;
      check(refused, std::string("Gemma 4's assistant beside a Qwen3.5, --drafter ") + drafter + ": refused (" + err +
                         ")");
    }
    // Its directory as read: the draft description's kind gemma4_mtp (what models/gemma4 claims), made for the width
    // and vocabulary its config gives its target; and what --drafter calls it (the model lists, a load's mode): mtp.
    const std::string assistant = dir + "/tiny_gemma4_assistant";
    nlohmann::json cfg;
    {
      std::ifstream in(assistant + "/config.json");
      cfg = nlohmann::json::parse(in);
    }
    flyx::ModelFile f;
    if (with(model, assistant, &f)) {
      const auto& draft = f.header()["companions"][0]["draft"];
      check(draft.value("kind", "") == "gemma4_mtp" &&
                draft["target"] == nlohmann::json({{"hidden", cfg.at("backbone_hidden_size")},
                                                   {"vocab", cfg.at("text_config").at("vocab_size")}}),
            "Gemma 4's assistant's directory: kind gemma4_mtp, its target's width and vocabulary: " + draft.dump());
    }
    check(flyx::drafter_source_kind(assistant) == "mtp", "and --drafter's word for it: mtp");
  }
  {
    // Its rotary as transformers reads its config.json (python/convert reads a target's alike: converter), beside
    // the tiny Gemma 4, whose global layers turn a quarter of their heads of 64 at theta 1e6, its sliding ones the
    // whole head at 1e4: a global rotary without partial_rotary_factor turns the whole head (refused beside that
    // target), the config's own share stands in for it, and a config without rope_parameters is Gemma4TextConfig's
    // (the target's); what transformers fails on or turns another way is refused.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-gemma4-rope-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    auto opens = [&](const auto& edit, std::string* err) {
      fs::remove_all(tmp, ec);
      fs::copy(fs::path(dir) / "tiny_gemma4_assistant", tmp, fs::copy_options::recursive, ec);
      nlohmann::json cfg;
      {
        std::ifstream in(tmp / "config.json");
        cfg = nlohmann::json::parse(in);
      }
      edit(cfg["text_config"]);
      {
        std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
        out << cfg.dump();
      }
      flyx::ModelFile f;
      flyx::interfaces::ModelOptions o;
      o.speculative = true;
      o.drafter = "mtp";
      err->clear();
      return f.open(dir + "/tiny_gemma4.gguf", err) && f.add(tmp.string(), err) &&
             flyx::interfaces::open_model(f, o, err) != nullptr;
    };
    using Edit = std::function<void(nlohmann::json&)>;
    auto global = [](nlohmann::json& tc) -> nlohmann::json& { return tc["rope_parameters"]["full_attention"]; };
    const Edit unshared = [&](nlohmann::json& tc) { global(tc).erase("partial_rotary_factor"); };
    const std::vector<std::pair<std::string, Edit>> opened = {
        {"as transformers wrote it", [](nlohmann::json&) {}},
        {"with its global rotary's share left out and the config's own share of a quarter in its place",
         [&](nlohmann::json& tc) {
           unshared(tc);
           tc["partial_rotary_factor"] = 0.25;
         }},
        {"without rope_parameters (Gemma4TextConfig's, the target's)",
         [](nlohmann::json& tc) { tc.erase("rope_parameters"); }}};
    std::string err;
    for (const auto& [what, edit] : opened) {
      const bool ok = opens(edit, &err);
      check(ok, "Gemma 4's assistant " + what + ": opens beside the tiny Gemma 4" + (ok ? "" : " (" + err + ")"));
    }
    const std::vector<std::tuple<std::string, std::string, Edit>> refusals = {
        {"its global rotary without partial_rotary_factor: the whole head, not the target's quarter",
         "rotary is not its target's (64 dims at theta 1000000; the target's 16 dims at theta 1000000)", unshared},
        {"its global rotary without its rope_type (transformers' default rotary: the whole head)",
         "a rotary its layers do not take", [&](nlohmann::json& tc) { global(tc).erase("rope_type"); }},
        {"its global rotary scaled", "a rotary its layers do not take",
         [&](nlohmann::json& tc) { global(tc)["factor"] = 2.0; }},
        {"its global rotary without its theta", "without full_attention's rope_theta",
         [&](nlohmann::json& tc) { global(tc).erase("rope_theta"); }},
        {"no sliding rotary", "without sliding_attention's rope_theta",
         [](nlohmann::json& tc) { tc["rope_parameters"].erase("sliding_attention"); }}};
    for (const auto& [what, because, edit] : refusals) {
      const bool refused = !opens(edit, &err) && err.find(because) != std::string::npos;
      check(refused, "Gemma 4's assistant, " + what + ": refused (" + err + ")");
    }
    fs::remove_all(tmp, ec);
  }
  return flyx::test::finish("drafter_dir_test");
}
