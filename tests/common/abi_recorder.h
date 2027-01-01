// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A recording shim for the backend ABI: a flyx_backend_api table that forwards every call to a real backend (cpu_ref,
// cuda) and records the calls in order, each with a canonical summary of its arguments and results.  Two runs of the
// same scenario give the same trace, so a refactor of the core that must not change what it asks of a backend can be
// checked mechanically: dump the traces before it (save), compare after it (load, diff).
//
//   AbiRecorder rec(cpu);                // cpu: the real table (open_backend)
//   flyx_test_delegate(rec.api());       // libflyx-test-host-kv hands the engine the recording table
//   ... Engine::load with backend "test-host-kv", sessions, generations ...
//   AbiTrace t = rec.events();
//
// Canonical: a summary never holds an address.  Handles are numbered in the order they first appear (bm#0, plan#3,
// seq#1; freeing one forgets its number, so a reused address gets a new one), session ids likewise (sid#0), and
// arrays are reduced to their length and an FNV-1a hash of their contents.  What depends on the clock or the machine's
// live state (ready(): whether the device finished; measured costs; free memory; device statistics) is not part of an
// event: the polling calls are only counted (volatile_counts()), and the fields that carry measurements (stop
// policies' costs, budgets of free memory) are left out of the summaries.
//
// One recorder is active at a time (the table's entries are plain C functions, so they reach the recorder through
// process state); the calls may come from any thread.
#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::test {

struct AbiEvent {
  std::string name;  // the flyx_backend_api member called
  std::string args;  // its canonical inputs, then "->" and its results
  bool operator==(const AbiEvent& o) const { return name == o.name && args == o.args; }
  bool operator!=(const AbiEvent& o) const { return !(*this == o); }
};
using AbiTrace = std::vector<AbiEvent>;

namespace abi_detail {

// FNV-1a 64 over the bytes of fields (never over a whole struct: its padding is not the caller's to set).
struct Hash {
  uint64_t h = 1469598103934665603ull;
  void bytes(const void* p, size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  }
  template <class T>
  void add(T v) {
    bytes(&v, sizeof v);
  }
  void str(const char* s) {
    if (!s) return add(uint8_t(0xff));
    while (*s) add(*s++);
    add(uint8_t(0));
  }
  std::string hex() const {
    char buf[20];
    std::snprintf(buf, sizeof buf, "%016" PRIx64, h);
    return buf;
  }
};

template <class T>
std::string array(const T* p, int64_t n) {
  if (!p) return n > 0 ? std::to_string(n) + ":null" : std::to_string(n);
  Hash h;
  for (int64_t i = 0; i < n; ++i) h.add(p[i]);
  return std::to_string(n) + ":" + h.hex();
}

// The calls whose answers follow the clock or the machine's live state, and that the core polls as it waits.
inline bool is_volatile(const std::string& name) {
  static const char* const kNames[] = {"ready",
                                       "last_error",
                                       "device_stats",
                                       "memory",
                                       "graph_stats",
                                       "graph_capture_attempts",
                                       "host_pinned",
                                       "link_rate",
                                       "startup_measure_event_overhead",
                                       "startup_measure_pcie",
                                       "last_pass_telemetry",
                                       "kv_pool_usage"};
  for (const char* n : kNames)
    if (name == n) return true;
  return false;
}

struct State {
  std::mutex mu;
  const flyx_backend_api* real = nullptr;
  AbiTrace events;
  std::map<std::string, int> volatile_counts;
  std::unordered_map<const void*, std::string> handles;
  std::map<std::string, int> next_handle;
  std::unordered_map<uint64_t, std::string> sessions;
  int next_session = 0;
  int32_t vocab = 0;  // the last model opened: a mask's length
};

inline State& state() {
  static State s;
  return s;
}

// Under state().mu.
inline std::string handle_locked(const char* kind, const void* p) {
  if (!p) return "null";
  State& s = state();
  auto it = s.handles.find(p);
  if (it != s.handles.end()) return it->second;
  std::string name = std::string(kind) + "#" + std::to_string(s.next_handle[kind]++);
  s.handles.emplace(p, name);
  return name;
}
inline std::string handle(const char* kind, const void* p) {
  std::lock_guard<std::mutex> lock(state().mu);
  return handle_locked(kind, p);
}
inline void forget(const void* p) {
  std::lock_guard<std::mutex> lock(state().mu);
  state().handles.erase(p);
}
inline std::string session(uint64_t id) {
  if (id == 0) return "sid0";
  std::lock_guard<std::mutex> lock(state().mu);
  State& s = state();
  auto it = s.sessions.find(id);
  if (it != s.sessions.end()) return it->second;
  std::string name = "sid#" + std::to_string(s.next_session++);
  s.sessions.emplace(id, name);
  return name;
}

inline void push(const char* name, std::string args) {
  std::lock_guard<std::mutex> lock(state().mu);
  state().events.push_back(AbiEvent{name, std::move(args)});
}
inline void count_volatile(const char* name) {
  std::lock_guard<std::mutex> lock(state().mu);
  ++state().volatile_counts[name];
}
inline const flyx_backend_api& real() { return *state().real; }

inline std::string rc(int64_t v) { return " -> " + std::to_string(v); }

inline std::string program(const flyx_program* p) {
  if (!p) return "prog=null";
  Hash nodes;
  for (int32_t i = 0; p->nodes && i < p->n_nodes; ++i) {
    nodes.add(p->nodes[i].kind);
    nodes.add(p->nodes[i].block);
    nodes.add(p->nodes[i].arg0);
    nodes.add(p->nodes[i].arg1);
  }
  std::ostringstream o;
  o << "prog{phase=" << p->phase << " width=" << p->width << " max_rows=" << p->max_rows << " nodes=" << p->n_nodes
    << ":" << nodes.hex() << " cps=" << array(p->checkpoints, p->n_checkpoints) << " stop=" << p->stop_mode
    << " temp=" << p->temporary << " cold=" << p->cold_path << " order=" << p->order << " sub=" << p->sub_rows
    << " bound=" << p->bound << "}";
  return o.str();
}

inline std::string gen(const flyx_gen_params* g) {
  if (!g) return "gen=null";
  const int32_t vocab = state().vocab;
  std::ostringstream o;
  o << "gen{t=" << g->temperature << " p=" << g->top_p << " k=" << g->top_k << " pp=" << g->presence_penalty
    << " fp=" << g->frequency_penalty << " seed=" << g->seed
    << " stops=" << array(g->stop_ids, g->n_stop_ids < 0 ? 0 : std::min(g->n_stop_ids, int32_t(FLYX_MAX_STOP_IDS)))
    << " limit=" << g->limit << " mask=" << (g->mask ? array(g->mask, (int64_t(vocab) + 31) / 32) : std::string("-"))
    << " drafts=" << array(g->drafts, g->n_drafts) << "@" << g->drafts_at
    << " parents=" << (g->parents ? array(g->parents, g->n_drafts) : std::string("-")) << " amp=" << g->accept_min_p
    << " atyp=" << g->accept_typical;
  // A stop policy's costs, rates and weights are the controller's measurements: only its shape is canonical.
  if (g->stop_policy) {
    const int32_t n = std::max<int32_t>(0, std::min<int32_t>(g->stop_policy->n_buckets, FLYX_MAX_STOP_BUCKETS));
    o << " policy{on=" << g->stop_policy->enabled << " widths=" << array(g->stop_policy->widths, n) << "}";
  }
  // A tree's calibration is what the engine's rounds taught it: only that one was given is canonical.
  if (g->tree_calibration) o << " tree_calibration";
  o << "}";
  return o.str();
}

inline std::string layout(const flyx_seq_layout* l) {
  if (!l) return "layout=null";
  std::ostringstream o;
  o << "layout{ctx=" << l->max_ctx << " dev=" << l->device_positions << " method=" << l->method << "/"
    << l->method_arg << " copy=" << l->copy_host << " strata=" << l->strata_from
    << " dev_per=" << array(l->device_positions_per_cache, l->n_device_positions)
    << " copy_per=" << array(l->copy_host_per_cache, l->n_copy_host) << " paged=" << l->paged_kv
    << " " << session(l->session_id) << " demand=" << l->demand_end << " bound_pass=" << l->bound_pass_rows << "}";
  return o.str();
}

// A session's objects carry keys with its session id mixed in (interfaces::scoped_object_key: the low 56 bits of the
// default key, kind | owner kind | owner index | part, XORed with splitmix64(session id)), and session ids count up
// through the process.  Canonical: such a key unmixed under the call's session id, where that gives the object's own
// owner index and part back (a shared object's key has them as it is); every other key as it is.
inline bool key_shaped(uint64_t key, const flyx_res_object& o) {
  return ((key >> 24) & 0xFFFFFFu) == (uint32_t(o.owner_index) & 0xFFFFFFu) &&
         (key & 0xFFFFFFu) == (uint32_t(o.part) & 0xFFFFFFu);
}
inline uint64_t key_unmixed(uint64_t key, uint64_t session_id) {
  uint64_t z = session_id + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  constexpr uint64_t kLow = 0x00FFFFFFFFFFFFFFull;
  return (key & ~kLow) | ((key ^ z) & kLow);
}

inline std::string objects(const flyx_res_object* obj, uint32_t n, uint64_t session_id) {
  Hash h;
  for (uint32_t i = 0; obj && i < n; ++i) {
    const flyx_res_object& b = obj[i];
    const bool scoped = session_id != 0 && !key_shaped(b.key, b) && key_shaped(key_unmixed(b.key, session_id), b);
    h.add(b.id), h.add(b.kind), h.add(b.owner_kind), h.add(b.owner_index), h.add(b.part), h.add(b.slices);
    h.add(b.persistent), h.add(b.resident), h.add(uint8_t(scoped)), h.add(scoped ? key_unmixed(b.key, session_id) : b.key);
    h.add(b.bytes), h.add(b.max_bytes), h.str(b.name);
    h.add(b.host_tier), h.add(b.expert_first), h.add(b.expert_count), h.add(b.keep), h.add(b.compute_target);
    h.add(b.release_source_on_move);
  }
  return std::to_string(n) + ":" + (obj ? h.hex() : std::string("null"));
}
inline std::string slots(const flyx_res_slot* s, uint32_t n) {
  Hash h;
  for (uint32_t i = 0; s && i < n; ++i) h.add(s[i].object), h.add(s[i].flags), h.add(s[i].pool_offset), h.add(s[i].bytes);
  return std::to_string(n) + ":" + (s ? h.hex() : std::string("null"));
}
inline std::string pieces(const flyx_res_piece* p, uint32_t n) {
  Hash h;
  for (uint32_t i = 0; p && i < n; ++i) {
    h.add(p[i].object), h.add(p[i].slice), h.add(p[i].bytes), h.add(p[i].offset), h.add(p[i].arena_offset);
    h.add(p[i].copy_group), h.add(p[i].flags);
  }
  return std::to_string(n) + ":" + (p ? h.hex() : std::string("null"));
}
inline std::string steps(const flyx_res_step* s, uint32_t n) {
  Hash h;
  for (uint32_t i = 0; s && i < n; ++i) {
    const flyx_res_step& t = s[i];
    h.add(t.kind), h.add(t.visit), h.add(t.physical_layer), h.add(t.chunk), h.add(t.slice), h.add(t.rows);
    h.add(t.workspace_bytes), h.add(t.pull_offset), h.add(t.pull_count);
    h.add(t.alloc_offset), h.add(t.alloc_count), h.add(t.write_back_offset), h.add(t.write_back_count);
    h.add(t.release_offset), h.add(t.release_count), h.add(t.host_release_offset), h.add(t.host_release_count);
    h.add(t.stage_offset), h.add(t.stage_count), h.add(t.workspace_arena_offset);
  }
  return std::to_string(n) + ":" + (s ? h.hex() : std::string("null"));
}

// device_budget_bytes is the core's live reading of free device memory: left out.
inline std::string res_layout(const flyx_res_layout* l) {
  if (!l) return "res=null";
  std::ostringstream o;
  o << "res{" << session(l->session_id) << " objs=" << objects(l->objects, l->n_objects, l->session_id)
    << " resident=" << slots(l->resident, l->n_resident)
    << " spans=" << pieces(l->resident_spans, l->n_resident_spans) << " cold_splits=" << l->n_cold_splits
    << " va=" << l->device_pool_va_bytes << " ws=" << l->max_workspace_bytes << " held=" << l->held_peak_bytes
    << " pinned=" << l->pinned_peak_bytes << " pageable=" << l->pageable_peak_bytes
    << " reads=" << (l->file_reads ? 1 : 0) << " out=" << (l->out_object_bytes ? 1 : 0) << (l->out_vmm_cost ? 1 : 0)
    << (l->out_active_classes_mask ? 1 : 0) << (l->out_object_host_tier ? 1 : 0)
    << (l->out_object_cpu_mlp_bytes ? 1 : 0) << (l->out_object_lead_bytes ? 1 : 0) << "}";
  return o.str();
}

inline std::string pass_plan(const flyx_res_pass_plan* p) {
  if (!p) return "pass=null";
  std::ostringstream o;
  o << "pass{" << session(p->session_id) << " rows=" << p->rows << " pass_rows=" << p->pass_rows
    << " sub=" << p->sub_rows << " order=" << p->order << " pull_ahead=" << p->pull_ahead
    << " stage_ahead=" << p->stage_ahead << " objs=" << objects(p->objects, p->n_objects, p->session_id)
    << " steps=" << steps(p->steps, p->n_steps) << " pieces=" << pieces(p->pieces, p->n_pieces)
    << " pull0=" << pieces(p->pull_before_first, p->n_pull_before_first)
    << " stage0=" << pieces(p->stage_before_first, p->n_stage_before_first)
    << " resident=" << slots(p->resident, p->n_resident) << " clobbers=" << p->n_clobbers
    << " spans=" << pieces(p->resident_spans, p->n_resident_spans) << " cold_splits=" << p->n_cold_splits
    << " arena=" << p->stream_arena_offset << "+" << p->stream_arena_bytes << "/" << p->stream_arena_align
    << " carried=" << p->carried_prefill_bytes
    << " ws=" << p->max_workspace_bytes << " held=" << p->held_peak_bytes << " pinned=" << p->pinned_peak_bytes
    << " pageable=" << p->pageable_peak_bytes << " ring=" << p->stage_ring_bytes
    << " out=" << (p->out_vmm_cost ? 1 : 0) << (p->out_active_classes_mask ? 1 : 0)
    << (p->out_object_host_tier ? 1 : 0) << "}";
  return o.str();
}

inline std::string round_result(const flyx_round_result* r) {
  if (!r) return "null";
  std::ostringstream o;
  o << "round{no=" << r->seq_no << " n=" << r->n_tokens << " acc=" << r->n_accepted << " stopped=" << r->stopped
    << " pos=" << r->position << " tokens="
    << array(r->tokens, std::max(0, std::min<int32_t>(r->n_tokens, FLYX_MAX_WIDE_ROWS)))
    << " drafts=" << array(r->drafts, std::max(0, std::min<int32_t>(r->n_drafts, FLYX_MAX_WIDE_ROWS))) << "}";
  return o.str();
}

// ---- the forwarding entries -----------------------------------------------------------------------------------
// Each one summarizes its inputs before the call (a handle the call frees is still known), forwards, then adds the
// results and records the event.

inline int probe(flyx_device_info* out) {
  const int r = real().probe(out);
  push("probe", rc(r));
  return r;
}
inline int open(const flyx_model_desc* model, const flyx_open_options* opts, flyx_bmodel** out) {
  std::ostringstream o;
  if (model) {
    o << "model{hidden=" << model->hidden << " vocab=" << model->vocab << " weights=" << model->n_weights
      << " states=" << model->n_states << " blocks=" << model->n_blocks << "}";
    std::lock_guard<std::mutex> lock(state().mu);
    state().vocab = model->vocab;
  }
  // cpu_cap, cpu_brand, cpu_quota_milli and the PLE rooms are the machine's: left out.
  if (opts)
    o << " opts{ctx=" << opts->max_ctx << " kv_format=" << opts->kv_format << " options=\""
      << (opts->options ? opts->options : "") << "\" vision=" << opts->vision_device << "/" << opts->vision_quant
      << " draft_weights=" << opts->draft_weights << " auto_from=" << opts->lock_auto_from << "/" << opts->auto_from
      << " ple=" << opts->ple_placement << " round_rows=" << opts->round_rows
      << " reads=" << (opts->file_reads ? 1 : 0) << "}";
  const int r = real().open(model, opts, out);
  push("open", o.str() + rc(r) + " " + (r == 0 && out ? handle("bm", *out) : std::string("-")));
  return r;
}
inline void close(flyx_bmodel* m) {
  const std::string h = handle("bm", m);
  real().close(m);
  forget(m);
  push("close", h);
}
inline int lower(flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
  const std::string a = handle("bm", m) + " " + program(p);
  const int r = real().lower(m, p, out);
  push("lower", a + rc(r) + " " + (r == 0 && out ? handle("plan", *out) : std::string("-")));
  return r;
}
inline void plan_free(flyx_plan* p) {
  const std::string h = handle("plan", p);
  real().plan_free(p);
  forget(p);
  push("plan_free", h);
}
inline int seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const std::string a = handle("bm", m) + " ctx=" + std::to_string(max_ctx);
  const int r = real().seq_new(m, max_ctx, out);
  push("seq_new", a + rc(r) + " " + (r == 0 && out ? handle("seq", *out) : std::string("-")));
  return r;
}
inline void seq_free(flyx_seq* s) {
  const std::string h = handle("seq", s);
  real().seq_free(s);
  forget(s);
  push("seq_free", h);
}
inline int prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* g) {
  const std::string a = handle("plan", p) + " " + handle("seq", s) + " tokens=" + array(tokens, n) + " " + gen(g);
  const int r = real().prefill(p, s, tokens, n, g);
  push("prefill", a + rc(r));
  return r;
}
inline int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  const std::string a = handle("plan", p) + " " + handle("seq", s) + " " + gen(g);
  const int r = real().launch(p, s, g);
  push("launch", a + rc(r));
  return r;
}
inline int read(flyx_seq* s, flyx_round_result* out) {
  const std::string a = handle("seq", s);
  const int r = real().read(s, out);
  push("read", a + rc(r) + " " + (r == 0 ? round_result(out) : std::string("-")));
  return r;
}
inline int rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const std::string a = handle("seq", s) + " pos=" + std::to_string(pos) + " anchor=" + std::to_string(anchor);
  const int r = real().rewind(s, pos, anchor);
  push("rewind", a + rc(r));
  return r;
}
inline int checkpoint(flyx_seq* s, int32_t slot) {
  const std::string a = handle("seq", s) + " slot=" + std::to_string(slot);
  const int r = real().checkpoint(s, slot);
  push("checkpoint", a + rc(r));
  return r;
}
inline int restore(flyx_seq* s, int32_t slot, int32_t anchor) {
  const std::string a = handle("seq", s) + " slot=" + std::to_string(slot) + " anchor=" + std::to_string(anchor);
  const int r = real().restore(s, slot, anchor);
  push("restore", a + rc(r));
  return r;
}
inline int set_oracle(flyx_seq* s, const int32_t* tokens, int32_t n) {
  const std::string a = handle("seq", s) + " tokens=" + array(tokens, n);
  const int r = real().set_oracle(s, tokens, n);
  push("set_oracle", a + rc(r));
  return r;
}
inline const char* last_error() {
  count_volatile("last_error");
  return real().last_error();
}
inline int memory(flyx_bmodel* m, flyx_memory_info* out) {
  count_volatile("memory");
  return real().memory(m, out);
}
inline int32_t prefill_align(flyx_bmodel* m) {
  const std::string a = handle("bm", m);
  const int32_t r = real().prefill_align(m);
  push("prefill_align", a + rc(r));
  return r;
}
inline int device_stats(flyx_device_stats* out) {
  count_volatile("device_stats");
  return real().device_stats(out);
}
inline int ready(flyx_seq* s) {
  count_volatile("ready");
  return real().ready(s);
}
inline int set_reply(flyx_seq* s, const int32_t* tokens, int32_t n) {
  const std::string a = handle("seq", s) + " tokens=" + array(tokens, n);
  const int r = real().set_reply(s, tokens, n);
  push("set_reply", a + rc(r));
  return r;
}
inline int snapshot_bytes(flyx_seq* s, int32_t slot, int32_t begin, uint64_t* out) {
  const std::string a = handle("seq", s) + " slot=" + std::to_string(slot) + " begin=" + std::to_string(begin);
  const int r = real().snapshot_bytes(s, slot, begin, out);
  push("snapshot_bytes", a + rc(r) + (r == 0 && out ? " bytes=" + std::to_string(*out) : std::string()));
  return r;
}
inline int snapshot_save(flyx_seq* s, int32_t slot, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  const std::string a = handle("seq", s) + " slot=" + std::to_string(slot) + " begin=" + std::to_string(begin) +
                        " pieces=" + (dst ? std::to_string(dst->n) + "x" + std::to_string(dst->piece_bytes) : "null") +
                        " bytes=" + std::to_string(bytes);
  const int r = real().snapshot_save(s, slot, begin, dst, bytes);
  push("snapshot_save", a + rc(r));
  return r;
}
inline int snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  const std::string a = handle("seq", s) +
                        " pieces=" + (src ? std::to_string(src->n) + "x" + std::to_string(src->piece_bytes) : "null") +
                        " bytes=" + std::to_string(bytes) + " anchor=" + std::to_string(anchor);
  const int r = real().snapshot_load(s, src, bytes, anchor);
  push("snapshot_load", a + rc(r));
  return r;
}
inline int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                        int32_t n) {
  std::string a = "n=" + std::to_string(n);
  for (int32_t i = 0; i < n; ++i)
    a += " [" + handle("plan", plans ? plans[i] : nullptr) + " " + handle("seq", seqs ? seqs[i] : nullptr) + " " +
         gen(gens ? gens[i] : nullptr) + "]";
  const int r = real().launch_batch(plans, seqs, gens, n);
  push("launch_batch", a + rc(r));
  return r;
}
inline void* host_alloc(uint64_t bytes) {
  void* p = real().host_alloc(bytes);
  push("host_alloc", "bytes=" + std::to_string(bytes) + " -> " + handle("host", p));
  return p;
}
inline void host_free(void* p) {
  const std::string h = handle("host", p);
  real().host_free(p);
  forget(p);
  push("host_free", h);
}
inline int logits(flyx_seq* s, int32_t row, float* out) {
  const std::string a = handle("seq", s) + " row=" + std::to_string(row);
  const int r = real().logits(s, row, out);
  push("logits", a + rc(r));
  return r;
}
inline int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
  const std::string a = handle("bm", m) + " " + layout(l);
  const int r = real().seq_new_in(m, l, out);
  push("seq_new_in", a + rc(r) + " " + (r == 0 && out ? handle("seq", *out) : std::string("-")));
  return r;
}
inline std::string seq_size_str(const flyx_seq_size* o) {
  std::ostringstream s;
  s << "size{dev=" << o->device << " host=" << o->host << " positions=" << o->device_positions
    << " strata=" << o->strata_from << " copies=" << o->copies << " kv_cap=" << o->kv_cap << " rows=" << o->rows_cap
    << "/" << o->wide_rows << " paged=" << o->paged << " homes=" << o->n_kv_home << "+" << o->n_draft_kv_home << "}";
  return s.str();
}
inline int seq_size(flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq_size* out) {
  const std::string a = handle("bm", m) + " " + layout(l);
  const int r = real().seq_size(m, l, out);
  push("seq_size", a + rc(r) + (r == 0 && out ? " " + seq_size_str(out) : std::string()));
  return r;
}
inline uint64_t graph_capture_attempts(const flyx_seq* s) {
  count_volatile("graph_capture_attempts");
  return real().graph_capture_attempts(s);
}
inline int graph_stats(flyx_seq* s, flyx_graph_stats* out) {
  count_volatile("graph_stats");
  return real().graph_stats(s, out);
}
inline int prefill_snapshot(flyx_seq* s, int32_t pos) {
  const std::string a = handle("seq", s) + " pos=" + std::to_string(pos);
  const int r = real().prefill_snapshot(s, pos);
  push("prefill_snapshot", a + rc(r));
  return r;
}
inline int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out, int32_t cap, int32_t* rows) {
  const std::string a = handle("plan", p) + " cap=" + std::to_string(cap);
  const int r = real().encode_vision(p, in, out, cap, rows);
  push("encode_vision", a + rc(r) + (r == 0 && rows ? " rows=" + std::to_string(*rows) : std::string()));
  return r;
}
inline int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  std::ostringstream o;
  o << handle("plan", p) << " " << handle("seq", s);
  if (in)
    o << " in{tokens=" << array(in->tokens, in->n) << " embeds=" << in->n_embeds
      << " rows=" << array(in->embed_rows, in->n_embeds) << " pos3d=" << (in->pos_3d ? array(in->pos_3d, 3 * int64_t(in->n)) : "-")
      << " rope=" << in->set_rope_delta << "/" << in->rope_delta << " snap_rope=" << in->has_snap_rope_delta << "/"
      << in->snap_rope_delta << " return_to_decode=" << in->return_to_decode
      << " prev=" << array(in->prev_tokens, in->n_prev_tokens) << "}";
  else
    o << " in=null";
  o << " " << gen(g);
  const std::string a = o.str();
  const int r = real().prefill_ex(p, s, in, g);
  push("prefill_ex", a + rc(r));
  return r;
}
inline int qsa_host_bytes_per_position(const flyx_model_desc* model, const flyx_open_options* opts, uint64_t* out) {
  const int r = real().qsa_host_bytes_per_position(model, opts, out);
  push("qsa_host_bytes_per_position", rc(r) + (r == 0 && out ? " bytes=" + std::to_string(*out) : std::string()));
  return r;
}
inline const char* draft_weights(flyx_bmodel* m) {
  const std::string a = handle("bm", m);
  const char* r = real().draft_weights(m);
  push("draft_weights", a + " -> \"" + (r ? r : "(null)") + "\"");
  return r;
}
inline int replay_head(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  const std::string a = handle("plan", p) + " " + handle("seq", s) + " " + gen(g);
  const int r = real().replay_head(p, s, g);
  push("replay_head", a + rc(r));
  return r;
}
inline int request_boundary(flyx_seq* s, int32_t begin) {
  const std::string a = handle("seq", s) + " begin=" + std::to_string(begin);
  const int r = real().request_boundary(s, begin);
  push("request_boundary", a + rc(r));
  return r;
}
inline int link_rate(double* out) {
  count_volatile("link_rate");
  return real().link_rate(out);
}
inline int plan_facts(flyx_bmodel* m, flyx_plan_facts* out) {
  const std::string a = handle("bm", m);
  const int r = real().plan_facts(m, out);
  push("plan_facts", a + rc(r));
  return r;
}
inline int seq_limits(flyx_seq* s, int32_t prompt_end, flyx_seq_limits* out) {
  const std::string a = handle("seq", s) + " prompt_end=" + std::to_string(prompt_end);
  const int r = real().seq_limits(s, prompt_end, out);
  push("seq_limits", a + rc(r));
  return r;
}
inline int vision_room(flyx_plan* p, int32_t* out) {
  const std::string a = handle("plan", p);
  const int r = real().vision_room(p, out);
  push("vision_room", a + rc(r));
  return r;
}
inline int host_pinned(uint64_t* usage, uint64_t* cap) {
  count_volatile("host_pinned");
  return real().host_pinned(usage, cap);
}
inline int router_hits(flyx_bmodel* m, int32_t layer, uint64_t* distinct, uint64_t* rows, uint64_t* per, int32_t n) {
  const std::string a = handle("bm", m) + " layer=" + std::to_string(layer) + " n=" + std::to_string(n);
  const int r = real().router_hits(m, layer, distinct, rows, per, n);
  push("router_hits", a + rc(r));
  return r;
}
inline int prefill_workspace(flyx_bmodel* m, const flyx_program* p, uint64_t* dev, uint64_t* carried) {
  const std::string a = handle("bm", m) + " " + program(p);
  const int r = real().prefill_workspace(m, p, dev, carried);
  push("prefill_workspace", a + rc(r) +
                                (r == 0 && dev && carried
                                     ? " dev=" + std::to_string(*dev) + " carried=" + std::to_string(*carried)
                                     : std::string()));
  return r;
}
inline int startup_measure_event_overhead(int32_t repeats, flyx_startup_point_result* out) {
  count_volatile("startup_measure_event_overhead");
  return real().startup_measure_event_overhead(repeats, out);
}
inline int startup_measure_pcie(int32_t direction, int32_t pinned, uint64_t bytes, int32_t repeats,
                                flyx_startup_point_result* out) {
  count_volatile("startup_measure_pcie");
  return real().startup_measure_pcie(direction, pinned, bytes, repeats, out);
}
inline int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out) {
  const std::string a = handle("bm", m);
  const int r = real().backend_abilities(m, out);
  push("backend_abilities", a + rc(r));
  return r;
}
inline int reserve_resources(flyx_bmodel* m, const flyx_res_layout* l) {
  const std::string a = handle("bm", m) + " " + res_layout(l);
  const int r = real().reserve_resources(m, l);
  push("reserve_resources", a + rc(r));
  return r;
}
inline int place_weights(flyx_bmodel* m, const flyx_res_layout* l) {
  const std::string a = handle("bm", m) + " " + res_layout(l);
  const int r = real().place_weights(m, l);
  push("place_weights", a + rc(r));
  return r;
}
inline int enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* p) {
  const std::string a = handle("bm", m) + " " + pass_plan(p);
  const int r = real().enter_prefill(m, p);
  push("enter_prefill", a + rc(r));
  return r;
}
inline int enter_decode(flyx_bmodel* m, const flyx_res_pass_plan* p) {
  const std::string a = handle("bm", m) + " " + pass_plan(p);
  const int r = real().enter_decode(m, p);
  push("enter_decode", a + rc(r));
  return r;
}
inline int prefill_carried_workspace(flyx_bmodel* m, const flyx_program* p, uint64_t* dev, uint64_t* carried) {
  const std::string a = handle("bm", m) + " " + program(p);
  const int r = real().prefill_carried_workspace(m, p, dev, carried);
  push("prefill_carried_workspace", a + rc(r) +
                                        (r == 0 && dev && carried ? " dev=" + std::to_string(*dev) +
                                                                        " carried=" + std::to_string(*carried)
                                                                  : std::string()));
  return r;
}
inline int last_pass_telemetry(flyx_bmodel* m, flyx_pass_telemetry* out) {
  count_volatile("last_pass_telemetry");
  return real().last_pass_telemetry(m, out);
}
inline int cold_layer_caps(flyx_bmodel* m, uint32_t* caps, uint32_t capacity, uint32_t* n_layers) {
  const std::string a = handle("bm", m) + " capacity=" + std::to_string(capacity);
  const int r = real().cold_layer_caps(m, caps, capacity, n_layers);
  std::string out;
  if (r == 0 && n_layers) {
    out = " layers=" + std::to_string(*n_layers);
    if (caps) out += " caps=" + array(caps, std::min(*n_layers, capacity));
  }
  push("cold_layer_caps", a + rc(r) + out);
  return r;
}
inline int seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq_size* out, int32_t* homes, int32_t n) {
  const std::string a = handle("bm", m) + " " + layout(l) + " n=" + std::to_string(n);
  const int r = real().seq_kv_geometry(m, l, out, homes, n);
  std::string res;
  if (r == 0 && out) {
    res = " " + seq_size_str(out);
    if (homes && n > 0) res += " homes=" + array(homes, std::min(n, out->n_kv_home + out->n_draft_kv_home));
  }
  push("seq_kv_geometry", a + rc(r) + res);
  return r;
}
inline int prefill_step_workspaces(flyx_bmodel* m, const flyx_node* nodes, int32_t n_nodes, int32_t rows,
                                   int32_t enclosing, flyx_step_workspace* out, int32_t* n_out) {
  const std::string a = handle("bm", m) + " nodes=" + std::to_string(n_nodes) + " rows=" + std::to_string(rows) +
                        " enclosing=" + std::to_string(enclosing);
  const int r = real().prefill_step_workspaces(m, nodes, n_nodes, rows, enclosing, out, n_out);
  Hash h;
  for (int32_t i = 0; r == 0 && i < *n_out; ++i) h.add(out[i].kind), h.add(out[i].visit), h.add(out[i].bytes);
  push("prefill_step_workspaces", a + rc(r) + (r == 0 ? " " + std::to_string(*n_out) + ":" + h.hex() : std::string()));
  return r;
}
inline int expert_prior_scores(flyx_bmodel* m, int32_t layer, double* out, int32_t n) {
  const std::string a = handle("bm", m) + " layer=" + std::to_string(layer) + " n=" + std::to_string(n);
  const int r = real().expert_prior_scores(m, layer, out, n);
  push("expert_prior_scores", a + rc(r));
  return r;
}
inline int kv_pool_usage(flyx_bmodel* m, uint64_t session_id, int64_t end, flyx_kv_pool_usage* out) {
  count_volatile("kv_pool_usage");
  return real().kv_pool_usage(m, session_id, end, out);
}
inline int seq_stops_on_device(const flyx_seq* s, const flyx_plan* p) {
  const std::string a = handle("seq", s) + " " + handle("plan", p);
  const int r = real().seq_stops_on_device(s, p);
  push("seq_stops_on_device", a + rc(r));
  return r;
}
inline int seq_commit(flyx_seq* s, int32_t positions, int32_t checkpoints) {
  const std::string a =
      handle("seq", s) + " positions=" + std::to_string(positions) + " checkpoints=" + std::to_string(checkpoints);
  const int r = real().seq_commit(s, positions, checkpoints);
  push("seq_commit", a + rc(r));
  return r;
}
inline void checkpoint_drop(flyx_seq* s, int32_t slot) {
  push("checkpoint_drop", handle("seq", s) + " slot=" + std::to_string(slot));
  real().checkpoint_drop(s, slot);
}
inline int expert_cache_moves(flyx_bmodel* m, flyx_expert_move* moves, uint32_t capacity, uint32_t* n) {
  const int r = real().expert_cache_moves(m, moves, capacity, n);
  push("expert_cache_moves", handle("bm", m) + rc(r));
  return r;
}
inline int expert_cache_stats(flyx_bmodel* m, flyx_expert_cache_stats* out) {
  const int r = real().expert_cache_stats(m, out);
  push("expert_cache_stats", handle("bm", m) + rc(r));
  return r;
}
inline int expert_cache_layers(flyx_bmodel* m, flyx_expert_cache_layer* layers, uint32_t capacity, uint32_t* n) {
  const int r = real().expert_cache_layers(m, layers, capacity, n);
  push("expert_cache_layers", handle("bm", m) + rc(r));
  return r;
}
inline int read_logprobs(flyx_seq* s, uint64_t seq_no, flyx_token_logprob* out, int32_t cap) {
  const int r = real().read_logprobs(s, seq_no, out, cap);
  push("read_logprobs", handle("seq", s) + " seq_no=" + std::to_string(seq_no) + " cap=" + std::to_string(cap) + rc(r));
  return r;
}
inline int score_head(flyx_plan* p, flyx_seq* s, int32_t target_id, int32_t top_logprobs, flyx_token_logprob* out) {
  const int r = real().score_head(p, s, target_id, top_logprobs, out);
  push("score_head", handle("plan", p) + " " + handle("seq", s) + " target=" + std::to_string(target_id) +
                         " top=" + std::to_string(top_logprobs) + rc(r));
  return r;
}
inline void prefetch_inputs(const flyx_bmodel* m, const flyx_prefetch_req* req) {
  std::string a = handle("bm", m);
  if (req)
    a += " flags=" + std::to_string(req->flags) + " " + handle("seq", req->seq) + " pos=" + std::to_string(req->pos) +
         " tokens=" + array(req->tokens, req->n) + " prev=" + array(req->prev_tokens, req->n_prev);
  real().prefetch_inputs(m, req);
  push("prefetch_inputs", a);
}

}  // namespace abi_detail

class AbiRecorder {
 public:
  // Records the calls made through api() into `real`, which must outlive the recorder.  One recorder at a time.
  explicit AbiRecorder(const flyx_backend_api* real) {
    namespace d = abi_detail;
    {
      std::lock_guard<std::mutex> lock(d::state().mu);
      d::state().real = real;
    }
    reset();
    table_ = *real;  // abi_version, struct_size, name; every entry the backend leaves NULL stays NULL
#define FLYX_ABI_RECORD(f) \
  if (table_.f) table_.f = &d::f
    FLYX_ABI_RECORD(probe);
    FLYX_ABI_RECORD(open);
    FLYX_ABI_RECORD(close);
    FLYX_ABI_RECORD(lower);
    FLYX_ABI_RECORD(plan_free);
    FLYX_ABI_RECORD(seq_new);
    FLYX_ABI_RECORD(seq_free);
    FLYX_ABI_RECORD(prefill);
    FLYX_ABI_RECORD(launch);
    FLYX_ABI_RECORD(read);
    FLYX_ABI_RECORD(rewind);
    FLYX_ABI_RECORD(checkpoint);
    FLYX_ABI_RECORD(restore);
    FLYX_ABI_RECORD(set_oracle);
    FLYX_ABI_RECORD(last_error);
    FLYX_ABI_RECORD(memory);
    FLYX_ABI_RECORD(prefill_align);
    FLYX_ABI_RECORD(device_stats);
    FLYX_ABI_RECORD(ready);
    FLYX_ABI_RECORD(set_reply);
    FLYX_ABI_RECORD(snapshot_bytes);
    FLYX_ABI_RECORD(snapshot_save);
    FLYX_ABI_RECORD(snapshot_load);
    FLYX_ABI_RECORD(launch_batch);
    FLYX_ABI_RECORD(host_alloc);
    FLYX_ABI_RECORD(host_free);
    FLYX_ABI_RECORD(logits);
    FLYX_ABI_RECORD(seq_new_in);
    FLYX_ABI_RECORD(seq_size);
    FLYX_ABI_RECORD(graph_stats);
    FLYX_ABI_RECORD(prefill_snapshot);
    FLYX_ABI_RECORD(encode_vision);
    FLYX_ABI_RECORD(prefill_ex);
    FLYX_ABI_RECORD(qsa_host_bytes_per_position);
    FLYX_ABI_RECORD(draft_weights);
    FLYX_ABI_RECORD(replay_head);
    FLYX_ABI_RECORD(request_boundary);
    FLYX_ABI_RECORD(link_rate);
    FLYX_ABI_RECORD(plan_facts);
    FLYX_ABI_RECORD(seq_limits);
    FLYX_ABI_RECORD(vision_room);
    FLYX_ABI_RECORD(host_pinned);
    FLYX_ABI_RECORD(router_hits);
    FLYX_ABI_RECORD(prefill_workspace);
    FLYX_ABI_RECORD(startup_measure_event_overhead);
    FLYX_ABI_RECORD(startup_measure_pcie);
    FLYX_ABI_RECORD(backend_abilities);
    FLYX_ABI_RECORD(reserve_resources);
    FLYX_ABI_RECORD(place_weights);
    FLYX_ABI_RECORD(enter_prefill);
    FLYX_ABI_RECORD(enter_decode);
    FLYX_ABI_RECORD(prefill_carried_workspace);
    FLYX_ABI_RECORD(last_pass_telemetry);
    FLYX_ABI_RECORD(cold_layer_caps);
    FLYX_ABI_RECORD(seq_kv_geometry);
    FLYX_ABI_RECORD(prefill_step_workspaces);
    FLYX_ABI_RECORD(expert_prior_scores);
    FLYX_ABI_RECORD(kv_pool_usage);
    FLYX_ABI_RECORD(seq_stops_on_device);
    FLYX_ABI_RECORD(prefetch_inputs);
    FLYX_ABI_RECORD(seq_commit);
    FLYX_ABI_RECORD(checkpoint_drop);
    FLYX_ABI_RECORD(expert_cache_moves);
    FLYX_ABI_RECORD(expert_cache_stats);
    FLYX_ABI_RECORD(expert_cache_layers);
    FLYX_ABI_RECORD(read_logprobs);
    FLYX_ABI_RECORD(score_head);
    FLYX_ABI_RECORD(graph_capture_attempts);
#undef FLYX_ABI_RECORD
  }
  ~AbiRecorder() {
    std::lock_guard<std::mutex> lock(abi_detail::state().mu);
    abi_detail::state().real = nullptr;
  }
  AbiRecorder(const AbiRecorder&) = delete;
  AbiRecorder& operator=(const AbiRecorder&) = delete;

  // The recording table: the real backend's, its entries recorded.
  const flyx_backend_api* api() const { return &table_; }

  // Forgets every event, count and number given (the next handle seen is #0 of its kind again).
  void reset() {
    auto& s = abi_detail::state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.events.clear();
    s.volatile_counts.clear();
    s.handles.clear();
    s.next_handle.clear();
    s.sessions.clear();
    s.next_session = 0;
  }
  AbiTrace events() const {
    std::lock_guard<std::mutex> lock(abi_detail::state().mu);
    return abi_detail::state().events;
  }
  // The polling calls (abi_detail::is_volatile), counted but not recorded: how often depends on the clock.
  std::map<std::string, int> volatile_counts() const {
    std::lock_guard<std::mutex> lock(abi_detail::state().mu);
    return abi_detail::state().volatile_counts;
  }

  // One line an event: "name args".
  static std::string line(const AbiEvent& e) { return e.args.empty() ? e.name : e.name + " " + e.args; }
  static std::string format(const AbiTrace& t) {
    std::string out;
    for (size_t i = 0; i < t.size(); ++i) out += std::to_string(i) + "\t" + line(t[i]) + "\n";
    return out;
  }
  // Empty when the traces are equal; else where they first differ, with `context` events around it from each.
  static std::string diff(const AbiTrace& expected, const AbiTrace& actual, size_t context = 4) {
    size_t i = 0;
    while (i < expected.size() && i < actual.size() && expected[i] == actual[i]) ++i;
    if (i == expected.size() && i == actual.size()) return {};
    std::string out = "first difference at event " + std::to_string(i) + " (expected " +
                      std::to_string(expected.size()) + " events, actual " + std::to_string(actual.size()) + ")\n";
    const size_t from = i > context ? i - context : 0;
    auto side = [&](const char* label, const AbiTrace& t) {
      out += std::string(label) + ":\n";
      for (size_t k = from; k < t.size() && k <= i + context; ++k)
        out += (k == i ? "  > " : "    ") + std::to_string(k) + "\t" + line(t[k]) + "\n";
      if (i >= t.size()) out += "  > " + std::to_string(i) + "\t(end of trace)\n";
    };
    side("expected", expected);
    side("actual", actual);
    return out;
  }
  // Events whose name is `name`.
  static size_t count(const AbiTrace& t, const std::string& name) {
    size_t n = 0;
    for (const auto& e : t) n += e.name == name;
    return n;
  }

  // A trace as text: a header line ("# ..."), then one event a line, name and args separated by a tab.
  static bool save(const std::string& path, const AbiTrace& t, const std::string& header, std::string* err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return *err = "cannot write " + path, false;
    f << "# flyx abi trace: " << header << " (abi " << FLYX_BACKEND_ABI_VERSION << ", " << t.size() << " events)\n";
    for (const auto& e : t) f << e.name << "\t" << e.args << "\n";
    if (!f) return *err = "cannot write " + path, false;
    return true;
  }
  static bool load(const std::string& path, AbiTrace* t, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return *err = "cannot read " + path, false;
    t->clear();
    std::string l;
    while (std::getline(f, l)) {
      if (!l.empty() && l.back() == '\r') l.pop_back();
      if (l.empty() || l[0] == '#') continue;
      const size_t tab = l.find('\t');
      t->push_back(tab == std::string::npos ? AbiEvent{l, ""} : AbiEvent{l.substr(0, tab), l.substr(tab + 1)});
    }
    return true;
  }

 private:
  flyx_backend_api table_{};
};

}  // namespace flyx::test
