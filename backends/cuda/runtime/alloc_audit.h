// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The allocation audit: with the backend option alloc_audit=FILE (start), every device allocation the backend makes is
// written to FILE (JSON lines) with its size, the API that made it, the object it belongs to (a scope the code that
// asks sets, or the weight being bound) and where in the source it was asked for, beside the free that ends it and a
// marker at the start of every step the executor runs (a layer visit, the embedding, the head), so that a report can
// say what was live at each one.  Off (the default), each hook is one relaxed load of a flag and a branch, on paths
// that allocate (never on one that launches a kernel); nothing is recorded, opened or kept.
//
// Events (one JSON object a line, in order):
//   {"ev":"alloc","p":ADDRESS,"bytes":N,"api":"cudaMalloc","scope":"...","name":"...","file":"...","line":N}
//   {"ev":"free","p":ADDRESS}
//   {"ev":"extent","p":ADDRESS,"bytes":N,"name":"...","file":"...","line":N}  a named piece inside an allocation (the prefill slab's buffers)
//   {"ev":"step","n":N,"kind":"attn|embed|head|...","block":B,"rows":R,"live":BYTES}   the live bytes at that boundary
//   {"ev":"phase","name":"..."}
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <source_location>
#include <string_view>

namespace flyx::cuda {
struct RowBufs;
}

namespace flyx::cuda::audit {

extern std::atomic<bool> g_on;
inline bool on() noexcept { return g_on.load(std::memory_order_relaxed); }

void alloc_slow(const void* p, size_t bytes, const char* api, const std::source_location& where);
void free_slow(const void* p);
void extent_slow(const void* p, size_t bytes, std::string_view name, const std::source_location& where);
void step_slow(const char* kind, int block, int rows);
void phase_slow(std::string_view name);
void name_slow(std::string_view name);
void scope_enter(std::string_view what, std::string_view name);
void scope_leave();
void dynamic_slow(const void* id, const char* api, std::function<size_t()> bytes, const std::source_location& where);
void dynamic_drop_slow(const void* id);

// Opens the audit's file and turns it on (the option's value, once the options are resolved at load).
void start(const char* path);

// An allocation of `bytes` at p, asked for at `where` (the caller's line: wrappers take it as a defaulted parameter).
inline void alloc(const void* p, size_t bytes, const char* api,
                  const std::source_location& where = std::source_location::current()) {
  if (on()) alloc_slow(p, bytes, api, where);
}
inline void release(const void* p) {
  if (on()) free_slow(p);
}
// An object whose device bytes change while it lives (WeightPages: chunks move to and from host memory): `bytes` is
// asked at every step and an alloc event written when it changed; id names it until dynamic_drop.
inline void dynamic(const void* id, const char* api, std::function<size_t()> bytes,
                    const std::source_location& where = std::source_location::current()) {
  if (on()) dynamic_slow(id, api, std::move(bytes), where);
}
inline void dynamic_drop(const void* id) {
  if (on()) dynamic_drop_slow(id);
}
// A named piece [p, p + bytes) inside an allocation.
inline void extent(const void* p, size_t bytes, std::string_view name,
                   const std::source_location& where = std::source_location::current()) {
  if (on()) extent_slow(p, bytes, name, where);
}
// A step begins (the executor's node): kind, the model's block, the rows of the pass.
inline void step(const char* kind, int block, int rows) {
  if (on()) step_slow(kind, block, rows);
}
inline void phase(std::string_view name) {
  if (on()) phase_slow(name);
}
// The weight the loader is binding: allocations until the next call carry its name.
inline void weight(std::string_view name) {
  if (on()) name_slow(name);
}

// Names the buffers of a row set carved in order from the allocation at `base` of `total` bytes (alloc_audit_rows.cpp).
void row_extents(const RowBufs& buffers, const void* base, size_t total);

// Allocations made in its life carry `what` (their object's kind, as the manifest names kinds) and `name`.
class Scope {
 public:
  Scope(std::string_view what, std::string_view name) : active_(on()) {
    if (active_) scope_enter(what, name);
  }
  ~Scope() {
    if (active_) scope_leave();
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  bool active_;
};

}  // namespace flyx::cuda::audit
