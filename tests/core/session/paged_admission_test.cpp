// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The unified path's session admission (Session::admit, ABI 113): an OWNER build quoted, leased at its exact bill and
// made; one the paged K/V slots refuse busy gives its lease back and is quoted, leased and made once more as OFF; OFF
// over the budget is refused (kOffBudget, at OFF's bill) with nothing leased, where an OWNER bill's refusal with no
// smaller OFF bill stands as kBudget; other refusals are never retried; an owner's bill the budget refuses
// is admitted as OFF where OFF asks less; a session that never takes the slots (OFF after a park) is quoted as OFF
// alone; the geometry a build was quoted with is the one a binding's every manifest request carries, never asked again.
// Pure CPU: the ports are a scripted backend over real ledgers (no engine, no model, no GPU).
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

constexpr int32_t kOwner = FLYX_PAGED_KV_OWNER;
constexpr int32_t kOff = FLYX_PAGED_KV_OFF;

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

// A backend and a budget: each mode's bill and geometry, what each build returns, the device and host ledgers the
// leases come from, and every call as it came (with whether the admission lock was held then).
struct Scripted final : Session::AdmissionPorts {
  std::unique_lock<std::recursive_mutex>* admission = nullptr;
  ResourceLedger device, host;
  flyx_seq_size owner_size = bill_of(100, 10, 1, 4160);
  flyx_seq_size off_size = bill_of(400, 10, 0, 4160);
  bool owner_quote_ok = true, off_quote_ok = true;
  std::vector<int> owner_rcs{0}, off_rcs{0};  // what each make of the mode returns, in turn (the last one repeats)
  bool write_out_on_failure = false;          // a build that refuses yet writes *out (no such call should)
  Session::KvGeometry owner_geometry, off_geometry;

  struct Held {
    Lease device, host;
  };
  std::vector<Held> held;  // a lease per reservation not given back
  int quotes[3] = {0, 0, 0}, reserves = 0, releases = 0;
  std::vector<int32_t> makes;  // the mode of each make
  bool lock_held_in_quote = true, lock_held_in_reserve = true, lock_free_in_make = true;
  int reservation_id = 0;
  flyx_seq* const made = reinterpret_cast<flyx_seq*>(uintptr_t(0x1000));
  flyx_seq* const junk = reinterpret_cast<flyx_seq*>(uintptr_t(0x2000));

  Scripted() {
    device.set_budget(1000);
    host.set_budget(1000);
    auto geometry = [](int64_t kv_cap, interfaces::KvHome home) {
      auto g = std::make_shared<interfaces::SessionKvGeometry>();
      g->kv_cap = kv_cap;
      g->rows_cap = 256;
      g->wide_rows = 16;
      g->cache_home = {home, home};
      return Session::KvGeometry(std::move(g));
    };
    owner_geometry = geometry(4160, interfaces::KvHome::paged);
    off_geometry = geometry(4160, interfaces::KvHome::arena);
  }
  bool quote(int32_t paged_kv, plan::SessionPlan* bill, Session::KvGeometry* geometry, std::string* err) override {
    lock_held_in_quote = lock_held_in_quote && admission && admission->owns_lock();
    ++quotes[paged_kv];
    if (!(paged_kv == kOwner ? owner_quote_ok : off_quote_ok)) return *err = "dry build refused", false;
    *bill = {};
    bill->layout.max_ctx = 4096;
    bill->layout.paged_kv = paged_kv;
    bill->size = paged_kv == kOwner ? owner_size : off_size;
    *geometry = paged_kv == kOwner ? owner_geometry : off_geometry;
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
    makes.push_back(bill.layout.paged_kv);
    std::vector<int>& rcs = bill.layout.paged_kv == kOwner ? owner_rcs : off_rcs;
    const int rc = rcs.front();
    if (rcs.size() > 1) rcs.erase(rcs.begin());
    *out = rc == 0 ? made : write_out_on_failure ? junk : nullptr;
    return rc;
  }
};

struct Run {
  Session::Admitted a;
  bool lock_released = false;
};

Run admit(Scripted& b, bool owner_first) {
  std::recursive_mutex mu;
  std::unique_lock<std::recursive_mutex> lock(mu);
  b.admission = &lock;
  Run r;
  r.a = Session::admit(b, lock, owner_first);
  r.lock_released = !lock.owns_lock();
  b.admission = nullptr;
  return r;
}

void locks_kept(const Scripted& b, const Run& r, const std::string& what) {
  check(b.lock_held_in_quote && b.lock_held_in_reserve, what + ": quotes and reservations under the admission lock");
  check(b.lock_free_in_make, what + ": every build outside the admission lock");
  check(r.lock_released, what + ": the admission lock released on return");
}

void owner_made() {
  Scripted b;
  const Run r = admit(b, true);
  check(r.a.seq == b.made && r.a.rc == 0, "an OWNER build the slots take is the session's sequence");
  check(r.a.paged_kv == kOwner && r.a.plan.layout.paged_kv == kOwner, "its mode and layout are OWNER's");
  check(r.a.plan.size.device == 100 && r.a.plan.size.paged == 1, "its bill is the OWNER quote's");
  check(r.a.geometry == b.owner_geometry, "its geometry is the OWNER quote's, the object quoted");
  check(b.quotes[kOwner] == 1 && b.quotes[kOff] == 0 && b.makes == std::vector<int32_t>{kOwner},
        "one quote and one build, OWNER's");
  check(b.device.used() == 100 && b.held.size() == 1, "its lease is held at OWNER's bill");
  locks_kept(b, r, "owner made");
}

void owner_busy_retried_as_off() {
  Scripted b;
  b.owner_rcs = {FLYX_ERR_BUSY};
  const Run r = admit(b, true);
  check(r.a.seq == b.made && r.a.paged_kv == kOff && r.a.plan.layout.paged_kv == kOff,
        "an OWNER build refused busy is made once more as OFF");
  check(r.a.plan.size.device == 400 && r.a.plan.size.paged == 0, "leased at OFF's own bill, not the owner's");
  check(r.a.geometry == b.off_geometry, "with OFF's geometry");
  check(b.makes == std::vector<int32_t>{kOwner, kOff} && b.quotes[kOwner] == 1 && b.quotes[kOff] == 1,
        "OWNER quoted and built, then OFF quoted and built, once each");
  check(b.reserves == 2 && b.releases == 1 && b.held.size() == 1 && b.device.used() == 400,
        "the owner's lease given back before OFF's, only OFF's held");
  locks_kept(b, r, "busy retry");
}

void off_over_budget() {
  Scripted b;
  b.owner_rcs = {FLYX_ERR_BUSY};
  b.device.set_budget(300);  // room for the owner's bill, not OFF's
  const Run r = admit(b, true);
  check(!r.a.seq && r.a.failure == Session::InitFailure::kOffBudget && !r.a.err.empty(),
        "OFF over the budget after a busy OWNER build: refused at OFF's bill (kOffBudget), with why");
  check(r.a.paged_kv == kOff && r.a.plan.size.device == 400, "the refused bill is OFF's");
  check(b.makes == std::vector<int32_t>{kOwner}, "no OFF build without its lease");
  check(b.device.used() == 0 && b.host.used() == 0 && b.held.empty(), "nothing leased is left");
  check(!r.a.geometry, "no geometry without a sequence");
  locks_kept(b, r, "off over budget");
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
    b.owner_rcs = {c.rc};
    const Run r = admit(b, true);
    const std::string what = std::string("an OWNER build refused for ") + c.what;
    check(!r.a.seq && r.a.rc == c.rc && r.a.failure == c.failure, what + ": refused as it was");
    check(b.makes.size() == 1 && b.quotes[kOff] == 0, what + ": never retried, nor OFF quoted");
    check(b.device.used() == 0 && b.held.empty() && b.releases == 1, what + ": its lease given back");
    locks_kept(b, r, what);
  }
  {
    // Busy, yet *out written: not the side-effect-free refusal the retry is for.
    Scripted b;
    b.owner_rcs = {FLYX_ERR_BUSY};
    b.write_out_on_failure = true;
    const Run r = admit(b, true);
    check(!r.a.seq && r.a.rc == FLYX_ERR_BUSY && r.a.failure == Session::InitFailure::kError,
          "a busy refusal that wrote a sequence is not retried, nor that sequence kept");
    check(b.makes.size() == 1 && b.device.used() == 0, "one build, nothing leased left");
  }
  {
    // OFF never finds the slots busy; a backend that says so is refused, not asked again.
    Scripted b;
    b.owner_rcs = {FLYX_ERR_BUSY};
    b.off_rcs = {FLYX_ERR_BUSY};
    const Run r = admit(b, true);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kError && b.makes.size() == 2,
          "a busy OFF build after the retry is refused: one retry at most");
    check(b.device.used() == 0 && b.held.empty() && b.reserves == 2 && b.releases == 2,
          "both leases given back");
  }
  {
    Scripted b;
    b.owner_quote_ok = false;
    const Run r = admit(b, true);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kError && r.a.err == "dry build refused",
          "a refused OWNER quote refuses the session with the backend's why");
    check(b.reserves == 0 && b.makes.empty(), "nothing leased or built");
    check(r.lock_released, "the lock released on an early refusal too");
  }
  {
    Scripted b;
    b.owner_rcs = {FLYX_ERR_BUSY};
    b.off_quote_ok = false;
    const Run r = admit(b, true);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kError, "a refused OFF quote after a busy build refuses");
    check(b.device.used() == 0 && b.held.empty() && b.makes.size() == 1, "the owner's lease given back, no OFF build");
  }
}

void owner_bill_refused_off_smaller() {
  // An owner holds the slots and the OWNER bill does not fit, yet OFF's does: admitted as OFF, built once, never busy.
  Scripted b;
  b.owner_size = bill_of(500, 10, 1, 4160);
  b.off_size = bill_of(200, 10, 0, 4160);
  b.device.set_budget(300);
  b.owner_rcs = {FLYX_ERR_BUSY};  // what an OWNER build would get
  const Run r = admit(b, true);
  check(r.a.seq == b.made && r.a.paged_kv == kOff && r.a.plan.size.device == 200 && r.a.geometry == b.off_geometry,
        "an owner's bill the budget refuses is admitted as OFF where OFF asks less");
  check(b.makes == std::vector<int32_t>{kOff} && b.reserves == 2 && b.releases == 0,
        "OWNER never built without its lease; OFF leased and built once");
  check(b.device.used() == 200 && b.held.size() == 1, "only OFF's lease held");
  locks_kept(b, r, "owner bill refused");
}

void owner_bill_refused_off_no_smaller() {
  Scripted b;
  b.owner_size = bill_of(500, 10, 1, 4160);
  b.off_size = bill_of(800, 10, 0, 4160);
  b.device.set_budget(300);
  const Run r = admit(b, true);
  check(!r.a.seq && r.a.failure == Session::InitFailure::kBudget && r.a.paged_kv == kOwner,
        "where OFF asks no less of any memory, the owner's refusal stands");
  check(b.reserves == 1 && b.makes.empty() && b.device.used() == 0, "OFF never reserved, nothing built or leased");
  // The same OFF bill as the owner's (a backend without slots: OWNER builds as LIVE does): no second reservation.
  Scripted same;
  same.owner_size = same.off_size = bill_of(500, 10, 0, 4160);
  same.device.set_budget(300);
  const Run r2 = admit(same, true);
  check(!r2.a.seq && r2.a.failure == Session::InitFailure::kBudget && same.reserves == 1,
        "an OFF bill no smaller than the owner's is not reserved again");
}

void off_bill_refused() {
  {
    // OFF alone (owner_first false): its own bill over the budget is kOffBudget at OFF's bill, OWNER never quoted.
    Scripted b;
    b.device.set_budget(300);  // OFF's bill is 400
    const Run r = admit(b, false);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kOffBudget && r.a.paged_kv == kOff &&
              r.a.plan.size.device == 400 && !r.a.err.empty(),
          "an OFF-alone bill over the budget: refused at OFF's bill (kOffBudget)");
    check(b.quotes[kOwner] == 0 && b.reserves == 1 && b.makes.empty() && b.device.used() == 0 && b.held.empty(),
          "OWNER never quoted, nothing built or leased");
    locks_kept(b, r, "off alone over budget");
  }
  {
    // The OWNER bill refused, OFF asks less, yet OFF's bill is still over the budget: kOffBudget at OFF's bill.
    Scripted b;
    b.owner_size = bill_of(500, 10, 1, 4160);
    b.off_size = bill_of(400, 10, 0, 4160);
    b.device.set_budget(300);
    const Run r = admit(b, true);
    check(!r.a.seq && r.a.failure == Session::InitFailure::kOffBudget && r.a.paged_kv == kOff &&
              r.a.plan.size.device == 400,
          "an OWNER bill refused and its smaller OFF bill over the budget too: kOffBudget at OFF's bill");
    check(b.reserves == 2 && b.makes.empty() && b.device.used() == 0 && b.held.empty(),
          "both bills tried by reservation only, nothing built or leased");
    locks_kept(b, r, "owner then off over budget");
  }
}

void never_promoted() {
  // A session once OFF (parked and made again, or after its owner gave the slots back) asks for OFF alone.
  Scripted b;
  const Run r = admit(b, false);
  check(r.a.seq == b.made && r.a.paged_kv == kOff && b.quotes[kOwner] == 0 && b.quotes[kOff] == 1 &&
            b.makes == std::vector<int32_t>{kOff},
        "an OFF session is quoted and built as OFF only, the slots free or not");
  check(b.device.used() == 400, "at OFF's bill");
  Scripted busy;
  busy.off_rcs = {FLYX_ERR_BUSY};
  const Run r2 = admit(busy, false);
  check(!r2.a.seq && busy.makes.size() == 1 && busy.quotes[kOwner] == 0 && busy.device.used() == 0,
        "an OFF session's refusal is never retried as OWNER");
}

void geometry_on_the_hot_path() {
  // The geometry is read once, at admission: a binding's every request (each round's, each pass's) carries that object.
  Scripted b;
  const Run r = admit(b, true);
  interfaces::SessionBinding sb;
  sb.kv_geometry = r.a.geometry;
  interfaces::BoundModelTree bound{nullptr, sb};
  bool same = true;
  for (int round = 0; round < 1000; ++round) {
    bound.session.pos_begin = round;
    same = same && bound.make_request(1 + round % 8, round % 2 == 0).kv_geometry == b.owner_geometry;
  }
  check(same, "every request of the bound session carries the admitted geometry");
  check(b.quotes[kOwner] + b.quotes[kOff] == 1, "and the backend was quoted once, at admission");
  // A session without a sequence has no geometry, nor mode, nor owner (the engine is never asked).
  Session fresh(nullptr);
  check(!fresh.kv_geometry() && fresh.paged_kv() == FLYX_PAGED_KV_LIVE && !fresh.paged_owner() && !fresh.seq(),
        "a session never made has no geometry, mode or owner count");
}

}  // namespace

int main() {
  owner_made();
  owner_busy_retried_as_off();
  off_over_budget();
  refusals_not_retried();
  owner_bill_refused_off_smaller();
  owner_bill_refused_off_no_smaller();
  off_bill_refused();
  never_promoted();
  geometry_on_the_hot_path();
  return flyx::test::finish("paged_admission_test");
}
