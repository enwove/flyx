// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/resource_walk.h"

#include <algorithm>
#include <map>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::Access;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

struct PieceUse {
  int step = 0;
  uint64_t bytes = 0;
  uint64_t write_bytes = 0;
  uint64_t in_place = 0;
  uint8_t access = 0;
};

bool reads(uint8_t a) { return a & uint8_t(Access::read); }
bool writes(uint8_t a) { return a & uint8_t(Access::write); }

WalkResult invalid(const char* why) {
  WalkResult r;
  r.valid = false;
  r.error = why;
  return r;
}

}  // namespace

WalkPlan keep_everything(const ResourceManifest& m, Keep how) {
  WalkPlan p;
  p.keep.assign(m.objects.size(), how);
  return p;
}

WalkPlan floor_plan(const ResourceManifest& m) {
  return keep_everything(m, Keep::streamed);
}

namespace {

uint64_t round_up_gran(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return bytes;
  return ((bytes + gran - 1) / gran) * gran;
}

// Block count under PagePool's 16x / 4x / 1x granule composition.
uint32_t vmm_blocks_for(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return 0;
  uint64_t rem = round_up_gran(bytes, gran) / gran;
  uint32_t calls = uint32_t(rem / 16);
  rem %= 16;
  calls += uint32_t(rem / 4);
  rem %= 4;
  calls += uint32_t(rem);
  return calls;
}

}  // namespace

WalkResult walk(const ResourceManifest& m, const WalkPlan& plan, const WalkOptions& options) {
  const size_t n = m.steps.size();
  if (plan.keep.size() != m.objects.size()) return invalid("the plan has no placement for some object");
  if (!plan.hold_between_uses.empty() && plan.hold_between_uses.size() != m.objects.size())
    return invalid("hold_between_uses does not match the objects");

  // The pieces and their uses, in step order (uses of one piece inside one step merge).
  std::map<std::pair<int, int>, std::vector<PieceUse>> pieces;
  for (size_t s = 0; s < n; ++s) {
    for (const auto& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) return invalid("a use names no object");
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (u.slice < 0 || u.slice >= std::max(o.slices, 1)) return invalid("a use names a slice the object lacks");
      auto& list = pieces[{u.object, u.slice}];
      if (!list.empty() && list.back().step == int(s)) {
        PieceUse& p = list.back();
        p.bytes = std::max(p.bytes, u.bytes);
        p.write_bytes += u.write_bytes;
        p.in_place += u.read_in_place_bytes;
        p.access |= uint8_t(u.access);
      } else {
        list.push_back({int(s), u.bytes, u.write_bytes, u.read_in_place_bytes, uint8_t(u.access)});
      }
    }
  }

  WalkResult r;
  r.steps.resize(n);
  // live bytes by category, as difference arrays over the steps
  std::vector<int64_t> lent(n + 1, 0), streamed(n + 1, 0), prefetch(n + 1, 0);
  auto add = [&](std::vector<int64_t>& d, int from, int to, uint64_t bytes) {  // steps from..to inclusive
    d[size_t(from)] += int64_t(bytes);
    d[size_t(to) + 1] -= int64_t(bytes);
  };
  auto item = [&](int step, int object, int slice, Keep how, bool pre, uint64_t bytes) {
    if (!options.detail) return;
    LiveItem li;
    li.object = object;
    li.slice = slice;
    li.how = how;
    li.prefetch = pre;
    li.bytes = bytes;
    if (object >= 0) {
      li.kind = m.objects[size_t(object)].kind;
      li.owner = m.objects[size_t(object)].owner;
    }
    r.steps[size_t(step)].live.push_back(li);
  };

  // resident objects: whole, always
  for (const ResourceObject& o : m.objects)
    if (plan.keep[size_t(o.id)] == Keep::resident) {
      r.resident_bytes += o.bytes;
      for (size_t s = 0; s < n; ++s) item(int(s), o.id, 0, Keep::resident, false, o.bytes);
    }

  for (const auto& [key, uses] : pieces) {
    const ResourceObject& o = m.objects[size_t(key.first)];
    const Keep how = plan.keep[size_t(key.first)];
    if (how == Keep::resident) continue;
    if (how == Keep::host_read) {
      for (const PieceUse& u : uses) {
        const uint64_t b = u.in_place ? u.in_place : u.bytes;
        r.steps[size_t(u.step)].host_read_bytes += b;
        r.host_read_total += b;
      }
      continue;
    }
    if (how == Keep::lent) {
      uint64_t bytes = 0;
      for (const PieceUse& u : uses) bytes = std::max(bytes, u.bytes);
      const int first = uses.front().step, last = uses.back().step;
      add(lent, first, last, bytes);
      for (int s = first; s <= last; ++s) item(s, key.first, key.second, Keep::lent, false, bytes);
      r.steps[size_t(last)].release.push_back({key.first, key.second, bytes});
      continue;
    }
    // streamed: runs of steps, split where the piece is not used (or one run where the plan holds it)
    const bool hold = !plan.hold_between_uses.empty() && plan.hold_between_uses[size_t(key.first)];
    struct Run {
      int a, b;
      size_t first_use, last_use;
    };
    std::vector<Run> runs;
    for (size_t i = 0; i < uses.size(); ++i) {
      if (!runs.empty() && (hold || uses[i].step == runs.back().b + 1)) {
        runs.back().b = uses[i].step;
        runs.back().last_use = i;
      } else {
        runs.push_back({uses[i].step, uses[i].step, i, i});
      }
    }
    std::vector<uint64_t> run_bytes(runs.size(), 0), run_write(runs.size(), 0);
    std::vector<bool> run_pulls(runs.size(), false), run_writes(runs.size(), false);
    for (size_t k = 0; k < runs.size(); ++k) {
      for (size_t i = runs[k].first_use; i <= runs[k].last_use; ++i) {
        run_bytes[k] = std::max(run_bytes[k], uses[i].bytes);
        if (writes(uses[i].access)) {
          run_writes[k] = true;
          run_write[k] += uses[i].write_bytes ? uses[i].write_bytes : uses[i].bytes;
        }
      }
      run_pulls[k] = reads(uses[runs[k].first_use].access);
    }
    for (size_t k = 0; k < runs.size(); ++k) {
      const Run& run = runs[k];
      const uint64_t bytes = run_bytes[k];
      add(streamed, run.a, run.b, bytes);
      for (int s = run.a; s <= run.b; ++s) item(s, key.first, key.second, Keep::streamed, false, bytes);
      if (run_pulls[k]) {
        r.steps[size_t(run.a)].h2d_before += bytes;
        r.h2d_total += bytes;
        if (run.a == 0) {
          r.pull_before_first.push_back({key.first, key.second, bytes});
        } else {
          r.steps[size_t(run.a) - 1].pull_for_next.push_back({key.first, key.second, bytes});
        }
      }
      if (run.a > 0) {  // beside the step before it: the pulled copy lands there while that step computes
        add(prefetch, run.a - 1, run.a - 1, bytes);
        item(run.a - 1, key.first, key.second, Keep::streamed, true, bytes);
      }
      r.steps[size_t(run.b)].release.push_back({key.first, key.second, bytes});
      const bool later = k + 1 < runs.size();
      if (run_writes[k] && (o.persistent || later)) {
        r.steps[size_t(run.b)].d2h_after += run_write[k];
        r.d2h_total += run_write[k];
        r.steps[size_t(run.b)].write_back.push_back({key.first, key.second, run_write[k]});
      }
    }
    // the gaps between uses, priced both ways, from the raw use sequence
    for (size_t i = 0; i + 1 < uses.size(); ++i) {
      if (uses[i + 1].step <= uses[i].step + 1) continue;
      ReuseGap g;
      g.from = uses[i].step;
      g.to = uses[i + 1].step;
      g.piece = {key.first, key.second, std::max(uses[i].bytes, uses[i + 1].bytes)};
      g.hold_byte_steps = g.piece.bytes * uint64_t(g.to - g.from - 1);
      g.repull_h2d = reads(uses[i + 1].access) ? uses[i + 1].bytes : 0;
      g.repull_d2h = writes(uses[i].access) ? (uses[i].write_bytes ? uses[i].write_bytes : uses[i].bytes) : 0;
      r.gaps.push_back(g);
    }
  }

  int64_t run_lent = 0, run_streamed = 0, run_prefetch = 0;
  uint64_t prev_ws_mapped = 0;
  const uint64_t gran = options.vmm_granule_bytes;
  for (size_t s = 0; s < n; ++s) {
    run_lent += lent[s];
    run_streamed += streamed[s];
    run_prefetch += prefetch[s];
    StepWalk& w = r.steps[s];
    w.resident_bytes = r.resident_bytes;
    w.lent_bytes = uint64_t(run_lent);
    w.streamed_bytes = uint64_t(run_streamed);
    w.prefetch_bytes = uint64_t(run_prefetch);
    w.workspace_bytes = m.steps[s].workspace_bytes();
    if (w.workspace_bytes) item(int(s), -1, 0, Keep::lent, false, w.workspace_bytes);
    w.live_bytes = w.resident_bytes + w.lent_bytes + w.streamed_bytes + w.prefetch_bytes + w.workspace_bytes;
    if (gran > 0) {
      // Workspace delta remapping cost.
      const uint64_t ws_mapped = round_up_gran(w.workspace_bytes, gran);
      if (ws_mapped > prev_ws_mapped) {
        w.vmm_map_calls += vmm_blocks_for(ws_mapped - prev_ws_mapped, gran);
        w.vmm_access_calls += 1;
      } else if (ws_mapped < prev_ws_mapped) {
        w.vmm_unmap_calls += 1;
      }
      prev_ws_mapped = ws_mapped;
      // Pulls issued before step 0 (on step 0) and pull_for_next on step s.
      if (s == 0) {
        for (const auto& p : r.pull_before_first) {
          w.vmm_map_calls += vmm_blocks_for(p.bytes, gran);
          w.vmm_access_calls += 1;
        }
      }
      for (const auto& p : w.pull_for_next) {
        w.vmm_map_calls += vmm_blocks_for(p.bytes, gran);
        w.vmm_access_calls += 1;
      }
      w.vmm_unmap_calls += uint32_t(w.release.size());
      w.vmm_overhead_ms = double(w.vmm_map_calls) * options.vmm_map_ms_per_call +
                          double(w.vmm_unmap_calls) * options.vmm_unmap_ms_per_call +
                          double(w.vmm_access_calls) * options.vmm_access_ms_per_call;
      r.vmm_map_calls_total += w.vmm_map_calls;
      r.vmm_unmap_calls_total += w.vmm_unmap_calls;
      r.vmm_access_calls_total += w.vmm_access_calls;
      r.vmm_overhead_total_ms += w.vmm_overhead_ms;
    }
    if (w.live_bytes > r.peak_bytes || r.peak_step < 0) {
      r.peak_bytes = w.live_bytes;
      r.peak_step = int(s);
    }
  }
  return r;
}

FlatResourcePlan flatten_resource_plan(const ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes) {
  FlatResourcePlan out;
  out.names.reserve(manifest.objects.size());
  out.objects.reserve(manifest.objects.size());
  for (const auto& o : manifest.objects) out.names.push_back(o.name);
  for (size_t i = 0; i < manifest.objects.size(); ++i) {
    const auto& o = manifest.objects[i];
    flyx_res_object fo{};
    fo.id = o.id;
    fo.kind = int32_t(o.kind);
    fo.owner_kind = int32_t(o.owner.kind);
    fo.owner_index = o.owner.index;
    fo.part = o.part;
    fo.slices = o.slices;
    fo.persistent = o.persistent ? 1 : 0;
    fo.bytes = o.bytes;
    fo.max_bytes = o.bytes;
    fo.name = out.names[i].c_str();
    out.objects.push_back(fo);
  }
  auto add_pieces = [&](const std::vector<Piece>& src, uint32_t* off, uint32_t* cnt) {
    *off = uint32_t(out.pieces.size());
    *cnt = uint32_t(src.size());
    for (const auto& p : src) {
      flyx_res_piece fp{};
      fp.object = p.object;
      fp.slice = p.slice;
      fp.bytes = p.bytes;
      fp.offset = 0;
      out.pieces.push_back(fp);
    }
  };
  for (const auto& p : walk_result.pull_before_first) {
    flyx_res_piece fp{};
    fp.object = p.object;
    fp.slice = p.slice;
    fp.bytes = p.bytes;
    fp.offset = 0;
    out.pull_before_first.push_back(fp);
  }
  uint64_t max_ws = max_workspace_bytes;
  out.steps.reserve(manifest.steps.size());
  for (size_t i = 0; i < manifest.steps.size(); ++i) {
    const auto& st = manifest.steps[i];
    flyx_res_step fs{};
    fs.kind = int32_t(st.kind);
    fs.visit = st.visit;
    fs.physical_layer = st.physical_layer;
    fs.chunk = st.chunk;
    fs.slice = st.slice;
    fs.rows = st.rows;
    fs.workspace_bytes = st.workspace_bytes();
    fs.workspace_carry_bytes = st.workspace_carry_bytes;
    if (fs.workspace_bytes > max_ws) max_ws = fs.workspace_bytes;
    if (i < walk_result.steps.size()) {
      const auto& ws = walk_result.steps[i];
      add_pieces(ws.pull_for_next, &fs.pull_offset, &fs.pull_count);
      add_pieces(ws.write_back, &fs.write_back_offset, &fs.write_back_count);
      add_pieces(ws.release, &fs.release_offset, &fs.release_count);
    }
    out.steps.push_back(fs);
  }
  out.header.struct_size = uint32_t(sizeof(flyx_resource_plan));
  out.header.phase = req.phase == interfaces::ManifestPhase::decode ? 1u : 0u;
  out.header.rows = req.rows;
  out.header.pass_rows = req.pass_rows;
  out.header.sub_rows = req.sub_rows;
  out.header.order = req.order == interfaces::ManifestOrder::layer_by_layer ? 1 : 0;
  out.header.peak_bytes = walk_result.peak_bytes;
  out.header.max_workspace_bytes = max_ws;
  out.header.objects = out.objects.empty() ? nullptr : out.objects.data();
  out.header.n_objects = uint32_t(out.objects.size());
  out.header.steps = out.steps.empty() ? nullptr : out.steps.data();
  out.header.n_steps = uint32_t(out.steps.size());
  out.header.pull_before_first = out.pull_before_first.empty() ? nullptr : out.pull_before_first.data();
  out.header.n_pull_before_first = uint32_t(out.pull_before_first.size());
  out.header.pieces = out.pieces.empty() ? nullptr : out.pieces.data();
  out.header.n_pieces = uint32_t(out.pieces.size());
  return out;
}

}  // namespace flyx::plan
