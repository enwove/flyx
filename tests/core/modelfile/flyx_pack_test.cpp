// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A .flyx file packed from a GGUF (core/modelfile/flyx_pack.cpp, flyx pack) reads as its GGUF reads: the same header
// (but for the packed file's own "recommended" and "packed"), the same tensors byte for byte under the same names and
// dtypes, the same blobs, and the files packed beside it its first companions with their roles, headers, tensors and
// a drafter directory's config.  Every GGML block type, a split GGUF, the MTP layer in a file of its own, a DFlash2
// GGUF drafter and DSpine's drafter directory.  What the writer refuses (a model not read from a GGUF, a LoRA adapter,
// the reader's keys) and what the reader refuses of a packed header.
//
//   flyx_pack_test ASSETS     (after make_gguf.py; the packed files are written there)
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <source_location>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

using namespace flyx;
using namespace flyx::testing;
using json = nlohmann::json;

namespace {

// A header as a file says what it is: without the keys a .flyx reader reads of its layout, and the packed file's own.
json described(json h) {
  for (const char* k : {"tensors", "blobs", "bundled", "requires", "companions", "recommended", "packed"}) h.erase(k);
  return h;
}

// Where two readings part ("" when they do not).
std::string parting(const ModelFile::Contents& a, const ModelFile::Contents& b) {
  if (a.arch != b.arch) return "arch " + a.arch + " / " + b.arch;
  if (described(a.header) != described(b.header)) return "the header";
  if (a.directory_config != b.directory_config) return "the directory's config";
  if (a.tensors.size() != b.tensors.size()) return "the number of tensors";
  for (size_t i = 0; i < a.tensors.size(); ++i) {
    const auto it = b.index.find(a.names[i]);
    if (it == b.index.end()) return "tensor " + a.names[i] + " missing";
    const flyx_tensor_view &x = a.tensors[i], &y = b.tensors[it->second];
    if (x.dtype != y.dtype || x.ndim != y.ndim || x.nbytes != y.nbytes ||
        !std::equal(x.shape, x.shape + x.ndim, y.shape) || std::memcmp(x.data, y.data, size_t(x.nbytes)) != 0)
      return "tensor " + a.names[i];
  }
  if (a.blobs.size() != b.blobs.size()) return "the number of blobs";
  for (const auto& [name, bytes] : a.blobs) {
    const auto it = b.blobs.find(name);
    if (it == b.blobs.end() || it->second != bytes) return "blob " + name;
  }
  return "";
}

// check(), and whether it held (a case that fails one goes no further).
bool held(bool ok, std::string_view what, std::source_location where = std::source_location::current()) {
  check(ok, what, where);
  return ok;
}

struct Case {
  std::string model;
  std::vector<std::pair<std::string, ModelFile::CompanionRole>> beside;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: flyx_pack_test ASSETS\n");
    return 2;
  }
  const std::string dir = argv[1];
  // What it writes, in a directory of its own (never the assets, which other tests read at the same time).
  const std::filesystem::path scratch =
      std::filesystem::temp_directory_path() / ("flyx-pack-test-" + std::to_string(flyx::os::process_id()));
  std::filesystem::create_directories(scratch);
  const std::string out_dir = scratch.string();
  const auto drafter = ModelFile::CompanionRole::Drafter;
  std::vector<Case> cases = {
      {"tiny_gguf.gguf", {}},
      {"tiny_bf16.gguf", {}},
      {"tiny_q8.gguf", {}},
      {"tiny_nvfp4.gguf", {}},
      {"tiny_q8_split-00001-of-00002.gguf", {}},
      {"tiny_qwen3_gguf.gguf", {}},
      {"tiny_gpt_oss.gguf", {}},
      {"tiny_q8_target.gguf", {{"tiny_q8_mtp.gguf", drafter}}},
      {"tiny_gguf.gguf", {{"tiny_draft_q8.gguf", drafter}}},
      {"tiny_q8.gguf", {{"hf_dspine", drafter}}},
  };
  for (const auto& e : std::filesystem::directory_iterator(dir)) {  // a tiny Qwen3 for every GGML block type
    const std::string name = e.path().filename().string();
    if (name.starts_with("quant_") && name.ends_with(".gguf")) cases.push_back({name, {}});
  }
  const json recommended = {{"drafter", "mtp"}, {"measured", {{"decode_tok_s", {{"mtp", 271.2}}}}}};
  std::string err;
  int n = 0;
  for (const Case& c : cases) {
    std::string what = c.model;
    for (const auto& [file, role] : c.beside) what += " + " + file;
    ModelFile gguf;
    if (!held(gguf.open(dir + "/" + c.model, &err), what + ": opens: " + err)) continue;
    bool added = true;
    for (const auto& [file, role] : c.beside) added = added && gguf.add(dir + "/" + file, &err, {}, role);
    if (!held(added, what + ": its companions: " + err)) continue;
    const std::string packed = out_dir + "/packed_" + std::to_string(n++) + ".flyx";
    if (!held(modelfile::write_packed(gguf, {{"recommended", recommended}}, packed, &err), what + ": packs: " + err))
      continue;
    {  // every reader of it gone before it is removed (Windows removes no file a process has open)
      ModelFile back;
      if (held(back.open(packed, &err), what + ": the packed file opens: " + err)) {
        const std::string part = parting(gguf.contents(), back.contents());
        check(part.empty(), what + ": the packed file reads as the GGUF" + (part.empty() ? "" : " (not " + part + ")"));
        check(back.header().at("recommended") == recommended, what + ": its recommended settings in the header");
        check(!back.header().contains("requires") && !back.header().contains("bundled"),
              what + ": the reader's parts taken off the header");
        check(back.bundled() == gguf.companions() && back.companions() == gguf.companions(),
              what + ": the files beside it its companions");
        for (int i = 0; i < gguf.companions() && i < back.companions(); ++i) {
          const std::string cpart = parting(gguf.companion(i), back.companion(i));
          check(back.companion_role(i) == gguf.companion_role(i) && cpart.empty(),
                what + ": companion " + std::to_string(i) + " reads as the file it was" +
                    (cpart.empty() ? "" : " (not " + cpart + ")"));
        }
        check(interfaces::open_model(back, {}, &err) != nullptr, what + ": opens as a model: " + err);
        // What the loader reads of it before opening it: the model's own MTP layer, then each bundled drafter's kind.
        const auto kinds = packed_peek(packed).drafters;
        const size_t own_mtp = gguf_peek(dir + "/" + c.model).mtp_layers > 0 ? 1 : 0;
        bool named = kinds.size() == own_mtp + c.beside.size();
        std::string listed;
        for (const auto& k : kinds) named = named && !k.empty(), listed += " " + k;
        check(named, what + ": its drafters read from its header:" + listed);
      }
    }
    std::filesystem::remove(packed);
  }
  bool staged_left = false;
  for (const auto& e : std::filesystem::directory_iterator(scratch))
    staged_left = staged_left || e.path().filename().string().starts_with(".flyx-pack-");
  check(!staged_left, "no staging file left beside the files written");

  {  // what the writer refuses
    const std::string out = out_dir + "/packed_refused.flyx";
    ModelFile f;
    check(f.open(dir + "/tiny.flyx", &err), "tiny.flyx opens: " + err);
    check(!modelfile::write_packed(f, {}, out, &err) && err.find("GGUF") != std::string::npos,
          "a model not read from a GGUF: refused (" + err + ")");
    ModelFile g;
    check(g.open(dir + "/tiny_gguf.gguf", &err), "tiny_gguf.gguf opens: " + err);
    for (const char* key : {"tensors", "bundled", "requires"})
      check(!modelfile::write_packed(g, {{key, 1}}, out, &err), std::string("the reader's key ") + key +
                                                                    " given: refused (" + err + ")");
    check(!modelfile::write_packed(g, {{"gguf", 1}}, out, &err), "a key of the GGUF's header given: refused (" + err + ")");
    check(g.add(dir + "/peft_qwen35", &err, {}, ModelFile::CompanionRole::Lora), "a LoRA adapter beside it: " + err);
    check(!modelfile::write_packed(g, {}, out, &err) && err.find("drafter or a projector") != std::string::npos,
          "a LoRA adapter beside it: refused (" + err + ")");
    json deep = json::object();
    for (int i = 0; i < 63; ++i) deep = json{{"x", deep}};  // 64 deep: 65 in the header, beyond what its reader reads
    ModelFile plain;
    check(plain.open(dir + "/tiny_gguf.gguf", &err) && !modelfile::write_packed(plain, {{"recommended", deep}}, out, &err) &&
              err.find("nested") != std::string::npos,
          "a header nested deeper than its reader reads: refused (" + err + ")");
    check(!std::filesystem::exists(out), "nothing written when refused");
  }

  {  // what the reader refuses of a packed header
    const std::string path = out_dir + "/packed_header.flyx";
    const std::string data(64, '\0');
    const std::string gguf_head = R"("arch": "qwen35", "source": {"format": "gguf"}, "gguf": {})";
    auto opens = [&](const std::string& header, uint32_t version) {
      write_file(path, flyx_file(header, data, header.size(), version));
      ModelFile f;
      return f.open(path, &err);
    };
    check(opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {"dtype": "ggml_q8_0", "shape": [1, 32], )"
                                  R"("offset": 0, "nbytes": 34}}})", 2),
          "a GGML Q8_0 row of one block: read (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {"dtype": "ggml_q8_0", "shape": [1, 32], )"
                                   R"("offset": 0, "nbytes": 32}}})", 2),
          "a GGML block tensor of the wrong size: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {"dtype": "ggml_q8_0", "shape": [2, 16], )"
                                   R"("offset": 0, "nbytes": 34}}})", 2),
          "GGML block rows not whole blocks: refused (" + err + ")");
    check(!opens(R"({"arch": "qwen35", "requires": ["gguf"], "tensors": {}})", 2) &&
              err.find("GGUF's header") != std::string::npos,
          "requires \"gguf\" without a GGUF's header: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "tensors": {}, "bundled": []})", 1) && err.find("not packed") != std::string::npos,
          "bundled files in a file not packed from a GGUF: refused (" + err + ")");
    const std::string q8 = R"("dtype": "ggml_q8_0", "shape": [1, 32], "nbytes": 34)";
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {)" + q8 + R"(, "offset": 0.5}}})", 2) &&
              err.find("not a non-negative integer") != std::string::npos,
          "an offset that is no integer: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {"dtype": "ggml_q8_0", )"
                                   R"("shape": [1.9, 32], "offset": 0, "nbytes": 34}}})", 2),
          "a dimension that is no integer: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"w": {)" + q8 + R"(, "offset": 32}}})", 2) &&
              err.find("not 256-byte aligned") != std::string::npos,
          "a packed tensor off its alignment: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"a": {)" + q8 + R"(, "offset": 0}, )"
                                   R"("b": {)" + q8 + R"(, "offset": 0}}})", 2) &&
              err.find("overlaps") != std::string::npos,
          "two packed tensors over one byte: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {"a": {)" + q8 + R"(, "offset": 0}}, )"
                                   R"("blobs": {"b": {"offset": 0, "nbytes": 4}}})", 2) &&
              err.find("overlaps") != std::string::npos,
          "a packed blob over a tensor: refused (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {}, "bundled": [{"role": "lora", "header": {}, )"
                                   R"("tensors": {}}]})", 2),
          "a bundled file of a role other than a drafter's or a projector's: refused (" + err + ")");
    const std::string bundles = "{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {}, "bundled": [{"role": )"
                                R"("drafter", "header": {"arch": "dflash"}, "tensors": {}}]})";
    check(opens(bundles, 2), "a packed file with a bundled drafter: read (" + err + ")");
    check(!opens("{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {}, "bundled": {"one": {"role": "drafter", )"
                                   R"("header": {"arch": "dflash"}, "tensors": {}}}})", 2) &&
              err.find("not a list") != std::string::npos,
          "\"bundled\" not a list: refused (" + err + ")");
    // The loader's peek at a packed header: its drafters and projector, and nothing thrown for fields of the wrong
    // type (a header it cannot read is no packed file's).
    write_file(path, flyx_file(bundles, data, bundles.size(), 2));
    const PackedPeek one = packed_peek(path);
    check(one.packed && one.drafters == std::vector<std::string>{"dflash2"} && !one.projector,
          "peek: a packed file's bundled DFlash2 drafter");
    const std::string with_projector = "{" + gguf_head +
                                       R"(, "requires": ["gguf"], "tensors": {}, "bundled": [{"role": "projector", )"
                                       R"("header": {"arch": "clip"}, "tensors": {}}]})";
    write_file(path, flyx_file(with_projector, data, with_projector.size(), 2));
    check(packed_peek(path).projector && packed_peek(path).drafters.empty(), "peek: a bundled projector");
    const std::string not_packed = "{" + gguf_head + R"(, "tensors": {}})";
    write_file(path, flyx_file(not_packed, data, not_packed.size(), 1));
    check(!packed_peek(path).packed, "peek: a \"gguf\" key without \"requires\": [\"gguf\"] is no packed file's");
    const std::string odd = "{" + gguf_head + R"(, "requires": ["gguf"], "tensors": {}, "bundled": [{"role": 1, )"
                            R"("header": {"arch": 2}}, {"role": "drafter", "header": {"arch": "dflash", "gguf": )"
                            R"({"dflash.has_markov_context": "yes"}}}]})";
    write_file(path, flyx_file(odd, data, odd.size(), 2));
    bool threw = false;
    PackedPeek peeked;
    try {
      peeked = packed_peek(path);
    } catch (...) {
      threw = true;
    }
    check(!threw && peeked.packed && peeked.drafters == std::vector<std::string>{"dflash2"},
          "peek: fields of the wrong type read as absent, nothing thrown");
    // A companion in the other's place: a projector given as a drafter, a drafter as the projector.
    const std::string projector = R"({"arch": "clip", "tensors": {}})";
    check(write_file(path, flyx_file(projector, data, projector.size(), 1)), "a projector's file written");
    {  // closed before the file is rewritten: Windows keeps a mapped file from being replaced or removed
      ModelFile roles;
      check(roles.open(dir + "/tiny_gguf.gguf", &err) &&
                !roles.add(path, &err, {}, ModelFile::CompanionRole::Drafter) &&
                err.find("a vision projector, not a drafter") != std::string::npos,
            "a projector given as a drafter: refused (" + err + ")");
      check(!roles.add(dir + "/tiny_draft_q8.gguf", &err, {}, ModelFile::CompanionRole::Projector) &&
                err.find("not a vision projector") != std::string::npos,
            "a drafter given as the projector: refused (" + err + ")");
      check(roles.add(path, &err, {}, ModelFile::CompanionRole::Projector), "a projector as the projector: " + err);
    }
    check(write_file(path, flyx_file(bundles, data, bundles.size(), 2)), "a packed file's header rewritten");
    {
      ModelFile g;
      check(g.open(dir + "/tiny_gguf.gguf", &err) && !g.add(path, &err) &&
                err.find("as the model") != std::string::npos,
            "a packed file given beside a model: refused (" + err + ")");
    }
    std::error_code removed;
    check(std::filesystem::remove(path, removed) && !removed, "the test's file removed once nothing maps it");
  }
  std::error_code ignored;
  std::filesystem::remove_all(scratch, ignored);
  return flyx::test::finish("flyx_pack_test");
}
