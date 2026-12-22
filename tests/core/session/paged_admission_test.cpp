// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The unified path's session admission (Session::admit): the build is quoted once, leased at its exact bill and made; a
// bill over the budget is refused (kBudget) with nothing built, a refused build gives its lease back, and neither is
// tried again; the geometry a build was quoted with is the one a binding's every manifest request carries, never asked
// again.  Pure CPU: the ports are a scripted backend over real ledgers (no engine, no model, no GPU).
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/resources/ledger.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

flyx_seq_size bill_of(uint64_t device, uint64_t host, int32_t paged, int64_t kv_cap) {
  flyx_seq_size s{};
  s.device = s.unpaged_device = device;
  s.host = host;
  s.kv_cap = kv_cap;
  s.rows_cap = 256;
  s.wide_rows = 16;
  s.paged = paged;
  s.n_kv_home = 2;
  return s;
}

// A backend and a budget: the bill and geometry, what the build returns, the device and host ledgers the leases come
// from, and every call as it came (with whether the admission lock was held then).
struct Scripted final : Session::AdmissionPorts {
  std::unique_lock<std::recursive_mutex>* admission = nullptr;
  ResourceLedger device, host;
  flyx_seq_size size = bill_of(100, 10, 1, 4160);
  bool quote_ok = true;
  int rc = 0;                         // what the build returns
  bool write_out_on_failure = false;  // a build that refuses yet writes *out (no such call should)
  Session::KvGeometry geometry;

  struct Held {
    Lease device, host;
  };
  std::vector<Held> held;  // a lease per reservation not given back
  int quotes = 0, reserves = 0, releases = 0, makes = 0;
  bool lock_held_in_quote = true, lock_held_in_reserve = true, lock_free_in_make = true, made_as_quoted = false;
  int reservation_id = 0;
  flyx_seq* const made = reinterpret_cast<flyx_seq*>(uintptr_t(0x1000));
  flyx_seq* const junk = reinterpret_cast<flyx_seq*>(uintptr_t(0x2000));

  Scripted() {
    device.set_budget(1000);
    host.set_budget(1000);
    auto g = std::make_shared<interfaces::SessionKvGeometry>();
    g->kv_cap = 4160;
    g->rows_cap = 256;
    g->wide_rows = 16;
    g->cache_home = {interfaces::KvHome::paged, interfaces::KvHome::paged};
    geometry = std::move(g);
  }
  bool quote(plan::SessionPlan* bill, Session::KvGeometry* out, std::string* err) override {
    lock_held_in_quote = lock_held_in_quote && admission && admission->owns_lock();
    ++quotes;
    if (!quote_ok) return *err = "dry build refused", false;
    *bill = {};
    bill->layout.max_ctx = 4096;
    bill->layout.paged_kv = FLYX_PAGED_KV_SESSION;
    bill->layout.session_id = 7;
    bill->size = size;
    *out = geometry;
    return true;
  }
  bool reserve(const plan::SessionPlan& bill, std::string* err) override {
    lock_held_in_reserve = lock_held_in_reserve && admission && admission->owns_lock();
    ++reserves;
    const std::string id = std::to_string(++reservation_id);
    Held h;
    h.device = device.reserve("session", id, bill.size.device, err);
    if (!h.device) return false;
    h.host = host.reserve("session", id, bill.size.host, err);
    if (!h.host) return false;
    held.push_back(std::move(h));
    return true;
  }
  void release(const plan::SessionPlan&) override {
    ++releases;
    if (!held.empty()) held.pop_back();
  }
  int make(const plan::SessionPlan& bill, flyx_seq** out) override {
    lock_free_in_make = lock_free_in_make && admission && !admission->owns_lock();
    ++makes;
    made_as_quoted = bill.layout.session_id == 7 && bill.size.device == size.device;
    *out = rc == 0 ? made : write_out_on_failure ? junk : nullptr;
    return rc;
  }
};

struct Run {
  Session::Admitted a;
  bool lock_released = false;
};

Run admit(Scripted& b) {
  std::recursive_mutex mu;
  std::unique_lock<std::recursive_mutex> lock(mu);
  b.admission = &lock;
  Run r;
  r.a = Session::admit(b, lock);
  r.lock_released = !lock.owns_lock();
  b.admission = nullptr;
  return r;
}

void locks_kept(const Scripted& b, const Run& r, const std::string& what) {
  check(b.lock_held_in_quote && b.lock_held_in_reserve, what + ": quotes and reservations under the admission lock");
  check(b.lock_free_in_make, what + ": the build outside the admission lock");
  check(r.lock_released, what + ": the admission lock released on return");
}

void made() {
  Scripted b;
  const Run r = admit(b);
  check(r.a.seq == b.made && r.a.rc == 0, "a build the backend takes is the session's sequence");
  check(r.a.plan.layout.paged_kv == FLYX_PAGED_KV_SESSION && r.a.plan.layout.session_id == 7 && b.made_as_quoted,
        "its layout is the quoted one, the session's id in it");
  check(r.a.plan.size.device == 100 && r.a.plan.size.paged == 1, "its bill is the quote's");
  check(r.a.geometry == b.geometry, "its geometry is the quote's, the object quoted");
  check(b.quotes == 1 && b.reserves == 1 && b.makes == 1, "one quote, one reservation and one build");
  check(b.device.used() == 100 && b.held.size() == 1 && b.releases == 0, "its lease is held at its bill");
  locks_kept(b, r, "made");
}

void over_budget() {
  Scripted b;
  b.device.set_budget(60);
  const Run r = admit(b);
  check(!r.a.seq && r.a.rc == 0 && r.a.failure == Session::InitFailure::kBudget && !r.a.err.empty(),
        "a bill over the budget is refused (kBudget), with why");
  check(r.a.plan.size.device == 100, "the refused bill is the quote's");
  check(b.quotes == 1 && b.reserves == 1 && b.makes == 0, "quoted and tried once, nothing built without its lease");
  check(b.device.used() == 0 && b.host.used() == 0 && b.held.empty(), "nothing leased is left");
  check(!r.a.geometry, "no geometry without a sequence");
  locks_kept(b, r, "over budget");
}

void refusals_not_retried() {
  struct Case {
    int rc;
    Session::InitFailure failure;
    const char* what;
  };
  for (const Case& c : {Case{FLYX_ERR_OOM, Session::InitFailure::kBackendOom, "device memory"},
                        Case{FLYX_ERR_HOST_OOM, Session::InitFailure::kHostOom, "page-locked host memory"},
                        Case{-1, Session::InitFailure::kError, "another error"}}) {
    Scripted b;
    b.rc = c.rc;
    const Run r = admit(b);
    const std::string what = std::string("a build refused for ") + c.what;
    check(!r.a.seq && r.a.rc == c.rc && r.a.failure == c.failure, what + ": refused as it was");
    check(b.makes == 1 && b.quotes == 1, what + ": never retried, nor quoted again");
    check(b.device.used() == 0 && b.held.empty() && b.releases == 1, what + ": its lease given back");
    locks_kept(b, r, what);
  }
  {
    Scripted b;
    b.rc = -1;
    b.write_out_on_failure = true;
    const Run r = admit(b);
    check(!r.a.seq && r.a.rc == -1 && r.a.failure == Session::InitFailure::kError && b.makes == 1,
          "a refusal that wrote a sequence does not keep it");
    check(b.device.used() == 0, "nothing leased left");
  }
  {
    Scripted b;
    b.quote_ok = false;
    const Run r = admit(b);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kError && r.a.err == "dry build refused",
          "a refused quote refuses the session with the backend's why");
    check(b.reserves == 0 && b.makes == 0, "nothing leased or built");
    check(r.lock_released, "the lock released on an early refusal too");
  }
}

void geometry_on_the_hot_path() {
  // The geometry is read once, at admission: a binding's every request (each round's, each pass's) carries that object.
  Scripted b;
  const Run r = admit(b);
  interfaces::SessionBinding sb;
  sb.kv_geometry = r.a.geometry;
  interfaces::BoundModelTree bound{nullptr, sb};
  bool same = true;
  for (int round = 0; round < 1000; ++round) {
    bound.session.pos_begin = round;
    same = same && bound.make_request(1 + round % 8, round % 2 == 0).kv_geometry == b.geometry;
  }
  check(same, "every request of the bound session carries the admitted geometry");
  check(b.quotes == 1, "and the backend was quoted once, at admission");
  // A session without a sequence has no geometry, nor owner count (the engine is never asked).
  Session fresh(nullptr);
  check(!fresh.kv_geometry() && !fresh.paged_owner() && !fresh.seq(),
        "a session never made has no geometry or owner count");
}

}  // namespace

int main() {
  made();
  over_budget();
  refusals_not_retried();
  geometry_on_the_hot_path();
  return flyx::test::finish("paged_admission_test");
}
