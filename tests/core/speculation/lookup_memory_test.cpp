// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The lookup index of a long prompt where host memory refuses it: at 1M tokens its table is 128 MiB, allocated on the
// scheduler's thread, where an exception would end every request (core/exec/scheduler.cpp has no handler).  The
// sequence then drafts no lookup rounds and the next one indexes as before.  This program's operator new refuses
// blocks of at least kRefused bytes while `refusing` is set.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "core/speculation/lookup.h"
#include "tests/common/check.h"

namespace {
std::atomic<bool> refusing{false};
constexpr size_t kRefused = size_t(64) << 20;
void* allocate(size_t n) {
  if (refusing.load(std::memory_order_relaxed) && n >= kRefused) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
}  // namespace
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept {
  try {
    return allocate(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
  try {
    return allocate(n);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

int main() {
  using flyx::LookupDrafter;
  using flyx::test::check;
  // 1M tokens of a repeating 16-token pattern: every n-gram repeats, so a lookup would find the continuation.
  std::vector<int32_t> seq(size_t(1) << 20);
  for (size_t i = 0; i < seq.size(); ++i) seq[i] = int32_t(100 + i % 16);
  LookupDrafter d;
  std::vector<int32_t> drafts;
  refusing = true;
  bool threw = false;
  try {
    d.sync(seq);
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  check(!threw, "a 1M-token prompt whose lookup index host memory refuses throws nothing to the scheduler's thread");
  check(d.propose(seq, 4, &drafts) == 0 && drafts.empty(), "a sequence whose index was refused drafts no lookup");
  seq.push_back(seq[seq.size() - 16]);
  threw = false;
  try {
    d.sync(seq);  // the sequence grew: no new attempt at the refused index
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  check(!threw && d.propose(seq, 4, &drafts) == 0, "nor once it grew");
  refusing = false;
  d.reset();  // a new sequence: the index is built as before
  std::vector<int32_t> small(seq.begin(), seq.begin() + 4096);
  d.sync(small);
  check(d.propose(small, 4, &drafts) > 0 && drafts.size() == 4 && drafts[0] == small[small.size() - 16],
        "after reset() the next sequence's index drafts its repeat");
  return flyx::test::finish("lookup_memory");
}
