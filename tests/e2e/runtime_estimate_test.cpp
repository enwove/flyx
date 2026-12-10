// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load estimate's runtime (ABI 63: flyx_load_estimate::session_bytes, session_row_bytes, prefill_fixed_bytes,
// prefill_row_bytes), which the CUDA backend sizes on a model of the description's shapes before any weight is read,
// against what the opened model takes once a prefill plan of R rows is lowered, at the rows the estimate's lines were
// drawn through (256, 1,024) and between them (512): the workspace it holds, and seq_size of a session at the context
// with its K/V and copies in host memory (read exactly, or through the open's AUTO switch where the open locks one),
// whose window rings and stagings hold a pass's rows.  Only prefill plans are lowered: a session's round graphs are
// sized by the round plans lowered, which the estimate cannot see (elastic loading measures them after the open).  A
// second implementation of the session's sizing drifts from the session code where they part; this test fails where
// they part by more than kSlack.
// A split with mapped experts (MODEL@N) adds the sessions' expert gather buffers once a round of FLYX_MAX_ROWS rows is
// lowered (ABI 64: gather_row_bytes).
//   runtime_estimate_test BACKEND MODEL[:DRAFTER][@EXPERTS]...
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// Both sizings lay their buffers out alike; the slack covers a VMM granule of rounding per slab
// (one slab for a session; two independently rounded slabs — carried + paged transient workspace — for prefill).
constexpr int64_t kSlack = 2ll << 20;
constexpr int64_t kPrefillSlack = 4ll << 20;

int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

std::string mib(int64_t bytes) {
  char s[32];
  std::snprintf(s, sizeof(s), "%.3f MiB", double(bytes) / 1048576.0);
  return s;
}

// The peak prefill workspace for `rows` rows once lowered: persistent carried buffers (mi.workspace,
// which also carries any QSA staging slab) plus on-demand paged transient workspace when Class 1 is paged.
int64_t prefill_workspace(const flyx_backend_api* api, flyx_bmodel* bm, int rows, const std::string& at) {
  flyx_node node{FLYX_NODE_COMMIT, 0, 0};
  flyx_program prog{FLYX_PHASE_PREFILL, 0, rows, 1, &node};
  flyx_plan* plan = nullptr;
  if (api->lower(bm, &prog, &plan) != 0) {
    check(false, at + ": lowering a prefill plan of " + std::to_string(rows) + " rows: " + api->last_error());
    return -1;
  }
  api->plan_free(plan);
  flyx_memory_info mi{};
  check(api->memory(bm, &mi) == 0, at + ": memory");
  if (api->prefill_workspace_budget && api->prefill_carried_workspace) {
    flyx_prefill_workspace ws{};
    flyx_program pbp = prog;
    pbp.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    uint64_t carried = 0, carried_per_row = 0;
    if (api->prefill_workspace_budget(bm, rows, FLYX_PROGRAM_ORDER_PASS_BY_PASS, &ws) == 0 &&
        api->prefill_carried_workspace(bm, &pbp, &carried, &carried_per_row) == 0 && ws.workspace_bytes > 0) {
      const uint64_t extra_held = mi.workspace > carried ? (mi.workspace - carried) : 0;
      const uint64_t peak = ws.workspace_bytes + extra_held;
      return int64_t(std::max<uint64_t>(mi.workspace, peak));
    }
  }
  return int64_t(mi.workspace);
}

void one_case(const flyx_backend_api* api, const flyx_model_desc& desc, const std::string& name, int ctx, bool fp8,
              int lock, bool* windowed, int experts = -1, const std::vector<flyx_node>* lookup = nullptr,
              const char* options = "") {
  flyx_open_options oo{};
  oo.max_ctx = ctx;
  if (experts >= 0) oo.gpu_experts_plus_one = flyx_encode_cap(experts);
  oo.kv_fp8 = fp8;
  oo.lock_auto_from = lock > 0;
  oo.auto_from = lock;
  oo.options = options;
  const std::string at = name + (experts >= 0 ? " at " + std::to_string(experts) + " experts" : std::string()) +
                         " (context " + std::to_string(ctx) + (fp8 ? ", fp8 K/V" : ", bf16 K/V") +
                         (lock > 0 ? ", the open's switch at " + std::to_string(lock) : ", read exactly") +
                         (options && *options ? std::string(", ") + options : std::string()) + ")";
  flyx_load_estimate est{};
  const bool estimated = api->estimate_load(&desc, &oo, 0, 0, &est) == 0;
  check(estimated && est.session_bytes > 0 && est.prefill_row_bytes > 0,
        at + ": the estimate sizes the session and the prefill buffers (session " + mib(int64_t(est.session_bytes)) +
            ", prefill " + mib(int64_t(est.prefill_fixed_bytes)) + " + " + std::to_string(est.prefill_row_bytes) +
            " bytes a row)");
  if (!estimated || !est.session_bytes) return;
  if (est.window_kv_bytes_per_position) *windowed = true;

  flyx_bmodel* bm = nullptr;
  if (api->open(&desc, &oo, &bm) != 0) return check(false, at + ": open: " + api->last_error());
  // When the backend quotes a global linear upper envelope over [1, w_max] (to bound every pass width up to
  // w_max without under-quoting), a convex buffer like max(R * attn_state, part_span) forces any linear upper
  // bound at intermediate widths (512, 1024) to sit at or above the chord from 256 to w_max. Measure the opened
  // model's own chord endpoints so the test still catches any drift > kPrefillSlack without demanding an
  // impossible line below a convex chord.
  int64_t chord_lo = -1, chord_hi = -1;
  int chord_w_max = 0;
  if (api->prefill_workspace_budget && api->prefill_carried_workspace) {
    flyx_backend_abilities ab{};
    const int cap = (api->backend_abilities && api->backend_abilities(bm, &ab) == 0 && ab.prefill_launch_rows > 0)
                        ? ab.prefill_launch_rows
                        : 16384;
    chord_w_max = std::min(cap, std::max(4096, ctx));
    flyx_prefill_workspace ws_lo{}, ws_hi{};
    if (chord_w_max > 256 &&
        api->prefill_workspace_budget(bm, 256, FLYX_PROGRAM_ORDER_PASS_BY_PASS, &ws_lo) == 0 &&
        api->prefill_workspace_budget(bm, chord_w_max, FLYX_PROGRAM_ORDER_PASS_BY_PASS, &ws_hi) == 0) {
      chord_lo = int64_t(ws_lo.workspace_bytes);
      chord_hi = int64_t(ws_hi.workspace_bytes);
    }
  }
  const flyx_seq_layout least{ctx, 0, lock > 0 ? FLYX_KV_AUTO : FLYX_KV_READ_ALL, 0, INT32_MAX, FLYX_STRATA_INHERIT};
  int64_t extra_256 = 0;
  for (int rows : {256, 512, 1024}) {
    const std::string passes = at + ", passes of " + std::to_string(rows) + " rows";
    const int64_t took = prefill_workspace(api, bm, rows, at);
    if (took < 0) break;
    if (rows == 256 && chord_lo >= 0 && took > chord_lo) extra_256 = took - chord_lo;
    const int64_t want = int64_t(est.prefill_fixed_bytes + uint64_t(rows) * est.prefill_row_bytes);
    const int64_t prefill_slack = api->prefill_carried_workspace ? kPrefillSlack : kSlack;
    int64_t convex_ref = took;
    if (chord_lo >= 0 && chord_hi > chord_lo && chord_w_max > 256 && rows > 256 && rows < chord_w_max) {
      const double frac = double(rows - 256) / double(chord_w_max - 256);
      const int64_t chord_at = chord_lo + extra_256 + int64_t(frac * double(chord_hi - chord_lo));
      if (chord_at > convex_ref) convex_ref = chord_at;
    }
    check(want + kSlack >= took && want <= convex_ref + prefill_slack,
          passes + ": the prefill buffers estimated " + mib(want) + ", the workspace " + mib(took) + " (" +
              mib(want - took) + ")");
    flyx_seq_size size{};
    if (api->seq_size(bm, &least, &size) != 0) {
      check(false, passes + ": seq_size: " + api->last_error());
      break;
    }
    const int64_t session = int64_t(est.session_bytes) + int64_t(rows - 256) * int64_t(est.session_row_bytes);
    check(abs64(session - int64_t(size.device)) <= kSlack,
          passes + ": the session estimated " + mib(session) + ", the open's " + mib(int64_t(size.device)) + " (" +
              mib(session - int64_t(size.device)) + ")");
  }
  // Mapped experts: once a round of FLYX_MAX_ROWS rows is lowered (prompt lookup's widest), each session keeps the
  // gather buffers of that many rows' cold experts; the estimate's share a row times the rows.  Freeing the round
  // plan drops its round-graph room (which varies by compute capability and is measured after open, not estimated)
  // while the model retains the lowered round width for gather buffers.
  if (experts >= 0 && lookup) {
    check(est.gather_row_bytes > 0, at + ": the split maps experts: the estimate sizes the gather buffers (" +
                                        std::to_string(est.gather_row_bytes) + " bytes a row)");
    flyx_program round{FLYX_PHASE_ROUND, FLYX_MAX_ROWS - 1, FLYX_MAX_ROWS, int32_t(lookup->size()), lookup->data()};
    flyx_plan* plan = nullptr;
    flyx_seq_size with_graph{}, size{};
    if (api->lower(bm, &round, &plan) != 0) {
      check(false, at + ": lowering a round of " + std::to_string(FLYX_MAX_ROWS) + " rows: " + api->last_error());
    } else {
      const bool got_with_graph = api->seq_size(bm, &least, &with_graph) == 0;
      if (!got_with_graph) check(false, at + ": seq_size beside the round: " + api->last_error());
      api->plan_free(plan);
      plan = nullptr;
      if (api->seq_size(bm, &least, &size) != 0) {
        check(false, at + ": seq_size after freeing the round: " + api->last_error());
      } else {
        const int64_t session = int64_t(est.session_bytes) + int64_t(1024 - 256) * int64_t(est.session_row_bytes) +
                                int64_t(FLYX_MAX_ROWS) * int64_t(est.gather_row_bytes);
        check(abs64(session - int64_t(size.device)) <= kSlack,
              at + ": beside a round of " + std::to_string(FLYX_MAX_ROWS) + " rows, the session estimated " +
                  mib(session) + ", the open's " + mib(int64_t(size.device)) + " (" +
                  mib(session - int64_t(size.device)) + ")");
        if (got_with_graph) {
          const int64_t graph_bytes = int64_t(with_graph.device) - int64_t(size.device);
          check(graph_bytes > 0, at + ": an active round plan adds positive round-graph room (" + mib(graph_bytes) +
                                     ") excluded from estimate_load");
        }
      }
    }
    if (plan) api->plan_free(plan);
  }
  api->close(bm);
}

// Whether the open takes FP8 caches for the description: asked for where it does not, the open is refused, and the
// test would have no model to hold the estimate to.  FP8 caches are the grouped kernel's, which has no instance past
// heads of 256 (an attention block's 512 are binary16's), and a kv-shared MTP drafter's draft steps read binary16
// caches only.
bool supports_fp8_kv(const flyx_model_desc& d) {
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind == FLYX_BLOCK_KV_SHARED_MTP) return false;
    if (d.blocks[i].kind != FLYX_BLOCK_ATTN) continue;
    const auto& a = d.blocks[i].attn;
    if (a.n_kv <= 0) continue;
    if (a.head_dim > 256) return false;
    const int gqa = a.n_heads / a.n_kv;
    const bool wide = a.head_dim == 128 || a.head_dim == 256;  // gqa_compiled's (attention.cu)
    if (!(gqa == 1 || gqa == 2 || gqa == 4 || (gqa == 6 && wide) || (gqa == 8 && (wide || a.head_dim == 64))))
      return false;
  }
  return true;
}

void one_model(const flyx_backend_api* api, const flyx_device_info& info, std::string arg, bool* windowed) {
  // MODEL[+COMPANION][:DRAFTER][@EXPERTS]: N resident experts a layer (the rest mapped, their pages in host memory).
  int experts = -1;
  if (const size_t at = arg.rfind('@'); at != std::string::npos) {
    experts = std::atoi(arg.c_str() + at + 1);
    arg.resize(at);
  }
  const size_t colon = arg.rfind(':');
  const bool drafted = colon != std::string::npos && colon > 1;  // not a Windows drive's colon
  const std::string files = drafted ? arg.substr(0, colon) : arg, drafter = drafted ? arg.substr(colon + 1) : "none";
  const size_t plus = files.find('+');
  const std::string path = plus != std::string::npos ? files.substr(0, plus) : files;
  const std::string companion = plus != std::string::npos ? files.substr(plus + 1) : std::string();
  ModelFile file;
  std::string err;
  if (!file.open(path, &err)) return check(false, path + ": " + err);
  if (!companion.empty() && !file.add(companion, &err)) return check(false, companion + ": " + err);
  interfaces::ModelOptions mo;
  mo.drafter = drafter;
  mo.speculative = drafter != "none";
  mo.vision = false;
  mo.fp4_inputs = info.fp4_inputs != 0;
  const auto model = interfaces::open_model(file, mo, &err);
  if (!model) return check(false, path + ": " + err);
  const std::string name = path.substr(path.find_last_of("/\\") + 1) + (drafted ? " with " + drafter : "");
  const bool fp8_ok = supports_fp8_kv(model->desc());
  if (experts >= 0) {
    // Prompt lookup's widest round, as the load lowers it (given drafts).
    const auto lookup = model->round_program(FLYX_MAX_ROWS - 1, -1, true);
    return one_case(api, model->desc(), name, 4096, fp8_ok, 0, windowed, experts, &lookup);
  }
  for (int ctx : {4096, 65536}) {
    if (fp8_ok) one_case(api, model->desc(), name, ctx, true, 0, windowed);
    one_case(api, model->desc(), name, ctx, false, 0, windowed);
  }
  one_case(api, model->desc(), name, 65536, fp8_ok, 8192, windowed);
  bool has_indexer = false;
  for (int i = 0; i < model->desc().n_blocks; ++i)
    if (model->desc().blocks[i].kind == FLYX_BLOCK_ATTN && model->desc().blocks[i].attn.has_indexer) has_indexer = true;
  if (has_indexer) {
    one_case(api, model->desc(), name, 65536, fp8_ok, 0, windowed, -1, nullptr, "index_prec=fp32");
    one_case(api, model->desc(), name, 65536, fp8_ok, 0, windowed, -1, nullptr, "qsa_host=1,qsa_stage=1");
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: runtime_estimate_test BACKEND MODEL[+COMPANION][:DRAFTER][@EXPERTS]...\n");
    return 2;
  }
  EngineOptions eo;
  eo.backend = argv[1];
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!open_backend(eo, &lib, &api, &info, &err)) {
    std::fprintf(stderr, "cannot open the %s backend: %s\n", argv[1], err.c_str());
    return 1;
  }
  bool windowed = false;
  for (int i = 2; i < argc; ++i) one_model(api, info, argv[i], &windowed);
  check(windowed, "a model with sliding-window caches among them");
  return flyx::test::finish("runtime_estimate_test");
}
