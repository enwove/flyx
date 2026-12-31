// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::session_room and plan::session_device_bill (core/plan/budget.h): the room the end of a unified load leaves its
// committed sessions, from one live memory report.  Free memory already excludes what holds the device (weights,
// workspace, runtime, warm-up graphs, the paged pool, other programs): nothing is taken from it twice, the reserve is
// --vram-reserve and the live floor as one bound, and the device ledger set from the result has the room available.
#include <algorithm>
#include <cstdint>
#include <string>

#include "core/plan/budget.h"
#include "core/plan/hand_plan.h"
#include "core/resources/ledger.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
constexpr uint64_t kGranule = 2 * kMiB;  // a VMM piece: the live floor alone is the reserve without --vram-reserve
constexpr int64_t kNoReserveFlag = -1;   // no --vram-reserve

// The unified load's reserve (the engine's paged_prefill_device_reserve call at the end of the load).
uint64_t live_reserve(uint64_t total, int64_t vram_reserve, uint64_t floor, uint64_t granularity = kGranule) {
  return plan::paged_prefill_device_reserve(total, /*gpu_paged=*/false, vram_reserve, floor, granularity);
}

plan::SessionRoomInputs inputs(uint64_t free, uint64_t reserve, uint64_t bill, uint64_t leased = 14 * kGiB,
                               int sessions = 1) {
  plan::SessionRoomInputs in;
  in.total = 16 * kGiB;
  in.free = free;
  in.reserve = reserve;
  in.leased = leased;
  in.session_bill = bill;
  in.sessions = sessions;
  return in;
}

void check_bill() {
  flyx_seq_size s{};
  s.device = 900 * kMiB;
  s.unpaged_device = 300 * kMiB;
  check(plan::session_device_bill(s, true) == 300 * kMiB,
        "after the manifest's publish a paged session leases its unpaged bytes, as reserve_session does");
  check(plan::session_device_bill(s, false) == 900 * kMiB, "before the publish it leases its whole device bill");
  s.unpaged_device = 0;
  check(plan::session_device_bill(s, true) == 900 * kMiB, "no unpaged part reported: the whole device bill");
}

void check_snapshots() {
  // Qwen4 IQ4_XS, ctx 8192 (D:/tmp/flyx263-coord/base/results/run3/qwen4_iq4xs_code_short): the first session's
  // seq_new was refused, 492 MiB asked, 623 MiB free, 256 MiB kept.  At that report the load is refused instead,
  // naming the 125 MiB it lacks; the floor is taken once, not added to a reserve of its own.
  {
    const uint64_t reserve = live_reserve(16 * kGiB, kNoReserveFlag, 256 * kMiB);
    check(reserve == 256 * kMiB, "round 1: no --vram-reserve, the live floor alone is kept free");
    const plan::SessionRoom r = plan::session_room(inputs(623 * kMiB, reserve, 492 * kMiB));
    check(r.known && r.room == 367 * kMiB && r.need == 492 * kMiB, "round 1: 623 MiB free less 256 MiB leaves 367");
    check(!r.fits() && r.shortfall == 125 * kMiB, "round 1: the load is refused 125 MiB short");
  }
  {
    const plan::SessionRoom r =
        plan::session_room(inputs(493 * kMiB, live_reserve(16 * kGiB, kNoReserveFlag, 256 * kMiB), 482 * kMiB));
    check(!r.fits() && r.room == 237 * kMiB && r.shortfall == 245 * kMiB, "round 2: 482 asked, 493 free: 245 short");
  }
}

void check_enough() {
  const uint64_t leased = 13 * kGiB + 300 * kMiB;
  const uint64_t reserve = live_reserve(16 * kGiB, kNoReserveFlag, 256 * kMiB);
  const plan::SessionRoom r = plan::session_room(inputs(2 * kGiB, reserve, 492 * kMiB, leased));
  check(r.fits() && r.room == 2 * kGiB - 256 * kMiB, "enough: the room is free less the floor");
  check(r.ledger_budget == leased + r.room, "enough: the ledger's budget is what it leases and the room");

  // The ledger the load sets: its leases (taken before, kept as they are), then the budget; the sessions have the room.
  ResourceLedger ledger;
  std::string why;
  Lease weights = ledger.reserve("weights", "engine", 13 * kGiB, &why);
  Lease workspace = ledger.reserve("workspace", "engine", 300 * kMiB, &why);
  check(weights && workspace && ledger.used() == leased, "the model's leases are what the inputs count");
  ledger.set_budget(r.ledger_budget);
  check(ledger.available() == r.room, "the synced ledger has exactly the room available");
  {
    Lease first = ledger.reserve("session", "1", 492 * kMiB, &why);
    check(bool(first), "the first session's lease fits the room it was checked against");
    Lease second = ledger.reserve("session", "2", 492 * kMiB, &why);
    check(bool(second), "a second one fits too (1.75 GiB of room)");
    Lease third = ledger.reserve("session", "3", 1 * kGiB, &why);
    check(!third, "a lease past the room is refused by the ledger, not by the allocator");
  }
  check(ledger.available() == r.room, "released session leases give the room back");
}

void check_explicit_reserve() {
  // --vram-reserve and the floor are one bound: the larger, never their sum.
  const uint64_t reserve = live_reserve(16 * kGiB, int64_t(1536 * kMiB), 256 * kMiB);
  check(reserve == 1536 * kMiB, "--vram-reserve 1.5 GiB above a 256 MiB floor keeps 1.5 GiB, not 1.75");
  check(live_reserve(16 * kGiB, int64_t(128 * kMiB), 256 * kMiB) == 256 * kMiB,
        "--vram-reserve below the floor keeps the floor");
  check(live_reserve(16 * kGiB, int64_t(1536 * kMiB), 256 * kMiB, /*granularity=*/0) == 1536 * kMiB &&
            live_reserve(16 * kGiB, int64_t(128 * kMiB), 256 * kMiB, /*granularity=*/0) == 256 * kMiB,
        "without a reported granularity the same bound: the larger of --vram-reserve and the floor");
  const plan::SessionRoom fits = plan::session_room(inputs(1536 * kMiB + 492 * kMiB, reserve, 492 * kMiB));
  check(fits.fits() && fits.room == 492 * kMiB, "a room of exactly the bill above 1.5 GiB fits");
  const plan::SessionRoom short_by_one = plan::session_room(inputs(1536 * kMiB + 492 * kMiB - 1, reserve, 492 * kMiB));
  check(!short_by_one.fits() && short_by_one.shortfall == 1, "one byte less is one byte short");
}

void check_steady_headroom_pad() {
  // The pad is a gap over what the reserve already keeps, whatever the reserve's source: an automatic reserve
  // kept at the 256 MiB live floor owes the 768 MiB WDDM allocation floor's gap (512 MiB) plus the 256 MiB dynamic
  // part; a 1.5 GiB reserve owes no floor gap, only the 256 MiB dynamic part -- never a second WDDM floor stacked on
  // top of 768 MiB.
  check(plan::steady_headroom_pad(256 * kMiB, true) == 768 * kMiB,
        "auto floor kept: the pad is the 768 MiB floor gap (512 MiB) plus 256 MiB dynamic");
  check(plan::steady_headroom_pad(1536 * kMiB, true) == 256 * kMiB,
        "1.5 GiB kept: the pad is the 256 MiB dynamic part only, the floor gap already covered");
  check(plan::steady_headroom_pad(512 * kMiB, true) == 512 * kMiB,
        "a kept reserve under the WDDM floor: only the missing floor bytes (256 MiB) plus 256 MiB dynamic");
  check(plan::steady_headroom_pad(768 * kMiB, true) == 256 * kMiB,
        "a kept reserve at the WDDM floor: 256 MiB dynamic only");
  check(plan::steady_headroom_pad(0, true) == 1024 * kMiB,
        "nothing kept: the whole 768 MiB floor gap plus 256 MiB dynamic");
  // An explicit --vram-reserve is kept as given, down to the 256 MiB that memory in small pieces needs free.
  check(plan::steady_headroom_pad(256 * kMiB, true, /*asked=*/true) == 256 * kMiB &&
            plan::steady_headroom_pad(300 * kMiB, true, /*asked=*/true) == 256 * kMiB &&
            plan::steady_headroom_pad(0, true, /*asked=*/true) == 512 * kMiB,
        "an explicit reserve: no gap to the 768 MiB floor, only to 256 MiB, plus 256 MiB dynamic");
  // A headless Linux GPU has neither paged memory nor a live reserve floor: the 256 MiB dynamic part is still kept,
  // since the allocations between a budget and the next session/graph allocation happen there too.
  check(plan::steady_headroom_pad(1024 * kMiB, false) == 256 * kMiB &&
            plan::steady_headroom_pad(0, false) == 256 * kMiB,
        "unpaged memory: no floor gap, the 256 MiB dynamic part kept whatever the reserve");
  check(plan::prefill_workspace_growth(300, 100, false) == 200 && plan::prefill_workspace_growth(100, 300, false) == 0,
        "new workspace pays only incremental bytes");
  check(plan::prefill_workspace_growth(300, 100, true) == 200 + 128 * kMiB &&
            plan::prefill_workspace_growth(100, 300, true) == 128 * kMiB &&
            plan::prefill_workspace_growth(UINT64_MAX, 0, true) == UINT64_MAX,
        "remapping pad applies once and cannot wrap");
  check(plan::steady_headroom_pad(UINT64_MAX, true) == 256 * kMiB,
        "a kept reserve at the saturating top: 256 MiB dynamic only, never wraps");
  // Tail session-room reserve keeps WDDM's 768 MiB floor out of ledger_budget so extra unbudgeted sessions cannot
  // steal steady_headroom_pad's floor gap on paged/WDDM GPU memory, while leaving non-paged GPUs and larger reserves
  // unchanged.
  check(plan::session_room_device_reserve(324 * kMiB, true) == 768 * kMiB,
        "WDDM session room keeps at least the 768 MiB floor");
  check(plan::session_room_device_reserve(324 * kMiB, true, /*asked=*/true) == 324 * kMiB &&
            plan::session_room_device_reserve(0, true, /*asked=*/true) == 256 * kMiB,
        "WDDM session room keeps an explicit reserve as given, at least 256 MiB");
  check(plan::session_room_device_reserve(1536 * kMiB, true) == 1536 * kMiB,
        "WDDM session room keeps an explicit reserve above the floor");
  check(plan::session_room_device_reserve(324 * kMiB, false) == 324 * kMiB,
        "non-paged session room preserves the kept reserve unchanged");
  // Concrete regression: 1,299 MiB free after load with a 324 MiB live floor and 409 MiB/session admits 1 session
  // (531 MiB room >= 409 MiB) without handing the 768 MiB WDDM floor to a 2nd unbudgeted session (818 > 531 MiB).
  const uint64_t wddm_res = plan::session_room_device_reserve(324 * kMiB, true);
  const plan::SessionRoom one_sess = plan::session_room(inputs(1299 * kMiB, wddm_res, 409 * kMiB, 0, 1));
  check(one_sess.fits() && one_sess.room == 531 * kMiB && one_sess.room < 2 * 409 * kMiB,
        "WDDM session ledger fits the committed session while refusing an unbudgeted 2nd session from stealing the floor");
}

// One WDDM predicate for every session budget: native Windows (gpu_memory_paged() false, a live allocator floor from
// the backend) keeps the same floors as WSL2 (paged, no live floor), Linux (neither) none.
void check_wddm_native_and_wsl() {
  constexpr uint64_t kNativeFloor = 324 * kMiB;  // the CUDA backend's live floor on native Windows (DXGI reserve)
  const bool native = plan::wddm_device_memory(/*gpu_paged=*/false, kNativeFloor);
  const bool wsl = plan::wddm_device_memory(/*gpu_paged=*/true, 0);
  const bool linux_gpu = plan::wddm_device_memory(/*gpu_paged=*/false, 0);
  check(native && wsl && !linux_gpu, "native Windows (live floor) and WSL2 (paged) are WDDM memory, Linux is not");

  // The session room of the #328 regression holds on native Windows too, not only under WSL2.
  const uint64_t kept = live_reserve(16 * kGiB, kNoReserveFlag, kNativeFloor);
  check(kept == kNativeFloor, "native Windows: the live floor alone is the kept reserve");
  const uint64_t native_room = plan::session_room_device_reserve(kept, native);
  check(native_room == 768 * kMiB && native_room == plan::session_room_device_reserve(kept, wsl),
        "native Windows and WSL2 keep the same 768 MiB session-room floor");
  check(plan::session_room_device_reserve(kept, linux_gpu) == kept, "Linux keeps the reserve unchanged");
  const plan::SessionRoom two = plan::session_room(inputs(1299 * kMiB, native_room, 409 * kMiB, 0, 2));
  check(!two.fits() && two.room == 531 * kMiB, "native Windows refuses a 2nd session that would take the floor");
  const plan::SessionRoom no_pressure = plan::session_room(inputs(4 * kGiB, native_room, 409 * kMiB, 0, 2));
  check(no_pressure.fits() && no_pressure.shortfall == 0, "with room for both, native Windows admits both sessions");

  // An explicit --vram-reserve: above the floor it is kept as it is (one bound, never a sum with the floor), below the
  // live floor the floor wins; neither depends on the platform beyond the WDDM floor itself.
  const uint64_t big = live_reserve(16 * kGiB, int64_t(2 * kGiB), kNativeFloor);
  check(big == 2 * kGiB && plan::session_room_device_reserve(big, native) == 2 * kGiB &&
            plan::steady_headroom_pad(big, native) == 256 * kMiB,
        "an explicit reserve above the floor: kept once, the pad only its 256 MiB dynamic part");
  const uint64_t small = live_reserve(16 * kGiB, int64_t(64 * kMiB), kNativeFloor);
  check(small == kNativeFloor && plan::session_room_device_reserve(small, native, /*asked=*/true) == kNativeFloor,
        "an explicit reserve under the live floor: the live floor, for sessions too");
  check(plan::session_room_device_reserve(0, false) == 0 && plan::steady_headroom_pad(0, false) == 256 * kMiB,
        "Linux with --vram-reserve 0: nothing kept beyond the 256 MiB dynamic pad");

  // The steady plan keeps what the session room keeps plus its 256 MiB dynamic part, on every platform and reserve.
  for (const bool wddm : {false, true}) {
    for (const uint64_t k : {uint64_t(0), 256 * kMiB, kNativeFloor, 768 * kMiB, 1536 * kMiB}) {
      for (const bool asked : {false, true}) {
        constexpr uint64_t kDynamic = 256 * kMiB;
        check(k + plan::steady_headroom_pad(k, wddm, asked) ==
                  plan::session_room_device_reserve(k, wddm, asked) + kDynamic,
              "steady pad == session-room floor gap + 256 MiB dynamic (kept " + std::to_string(k >> 20) +
                  " MiB, wddm " + std::to_string(wddm) + ", asked " + std::to_string(asked) + ")");
      }
    }
  }
}

// The automatic reserve (device_reserve): a fortieth of the card, at least 384 MiB, and on a Linux GPU (not paged, no
// live floor) at most 1 GiB, so the 80 to 192 GB datacenter cards keep 1 GiB instead of 2 to 4.8 GB; WDDM memory
// (WSL2's paged memory, native Windows' live floor) keeps the fortieth with no ceiling, as before.
void check_linux_reserve_ceiling() {
  constexpr uint64_t kLinuxMost = kGiB;
  struct Card {
    const char* name;
    uint64_t total, linux_reserve;
  };
  const Card cards[] = {
      {"8 GB", 8 * kGiB, 384 * kMiB},             // a fortieth (205 MiB) under the 384 MiB floor
      {"16 GB", 16 * kGiB, 16 * kGiB / 40},       // 409.6 MiB
      {"24 GB", 24 * kGiB, 24 * kGiB / 40},       // 614.4 MiB
      {"32 GB", 32 * kGiB, 32 * kGiB / 40},       // 819.2 MiB
      {"40 GB", 40 * kGiB, kLinuxMost},           // a fortieth is the ceiling exactly
      {"48 GB", 48 * kGiB, kLinuxMost},           // 1.2 GiB before
      {"80 GB", 80 * kGiB, kLinuxMost},           // H100 / A100 80 GB: 2 GiB before
      {"141 GB", 143771 * kMiB, kLinuxMost},      // H200 (143,771 MiB): 3.5 GiB before
      {"192 GB", 192 * kGiB, kLinuxMost},         // B200: 4.8 GiB before
  };
  for (const Card& c : cards) {
    const std::string at = std::string(c.name) + ": ";
    const uint64_t fortieth = std::max<uint64_t>(384 * kMiB, c.total / 40);
    const uint64_t linux_auto = plan::device_reserve(c.total, /*gpu_paged=*/false, /*live_floor=*/0);
    check(linux_auto == c.linux_reserve && linux_auto == std::min(fortieth, kLinuxMost),
          at + "Linux keeps a fortieth of the card between 384 MiB and 1 GiB (" + std::to_string(linux_auto >> 20) +
              " MiB)");
    check(plan::effective_device_reserve(c.total, false, kNoReserveFlag, 0) == linux_auto &&
              plan::paged_prefill_device_reserve(c.total, false, kNoReserveFlag, 0, kGranule) == linux_auto,
          at + "the load's and the prefill budgets' reserve on Linux is the same ceilinged one");
    // WDDM memory is untouched: WSL2 (paged) and native Windows (a live floor) keep the whole fortieth.
    check(plan::device_reserve(c.total, /*gpu_paged=*/true) == std::max(fortieth, 832 * kMiB),
          at + "WSL2 keeps a fortieth of the card, at least 832 MiB, with no ceiling");
    constexpr uint64_t kNativeFloor = 256 * kMiB;
    check(plan::device_reserve(c.total, /*gpu_paged=*/false, kNativeFloor) == fortieth &&
              plan::effective_device_reserve(c.total, false, kNoReserveFlag, kNativeFloor) == fortieth &&
              plan::paged_prefill_device_reserve(c.total, false, kNoReserveFlag, kNativeFloor, 0) == fortieth,
          at + "native Windows (a live floor, no pieces) keeps a fortieth of the card with no ceiling");
    check(live_reserve(c.total, kNoReserveFlag, kNativeFloor) == kNativeFloor,
          at + "native Windows with pieces keeps the live floor alone, as before");
    // An explicit --vram-reserve is the user's on every platform.
    check(plan::effective_device_reserve(c.total, false, int64_t(3 * kGiB), 0) == 3 * kGiB &&
              plan::effective_device_reserve(c.total, false, 0, 0) == 0,
          at + "an explicit --vram-reserve on Linux is kept as given, past the ceiling or 0");
  }
  // What the ceiling gives back to sessions on the datacenter cards, from the same free memory.
  const uint64_t h100 = 80 * kGiB, b200 = 192 * kGiB;
  const plan::SessionRoom r80 =
      plan::session_room(inputs(h100 - 40 * kGiB, plan::device_reserve(h100, false), 30 * kGiB, 40 * kGiB));
  check(r80.fits() && r80.room == h100 - 40 * kGiB - kGiB && h100 / 40 - plan::device_reserve(h100, false) == kGiB,
        "80 GB Linux: the session room keeps 1 GiB, 1 GiB more for sessions than a fortieth (2 GiB)");
  check(b200 / 40 - plan::device_reserve(b200, false) == b200 / 40 - kGiB && b200 / 40 - kGiB > 3800 * kMiB,
        "192 GB Linux: 3.8 GiB of the fortieth (4.8 GiB) go back to sessions");
}

// End-to-end steady decode budget math across 16 GB WDDM (native Windows & WSL2), 16/24/32 GB Linux:
// WDDM physical floor (768 MiB) and auto device_reserve floors (max(384 MiB, total/40), 832 MiB paged; on Linux at
// most 1 GiB, past these sizes: check_linux_reserve_ceiling) stay intact while the redundant 256 MiB decode pad
// inflation is eliminated.
void check_platform_steady_budgets() {
  // 1. 16 GB native Windows WDDM (RTX 5070 Ti: 665 MiB DXGI live floor, 320 MiB pending session, 68 MiB frag).
  {
    constexpr uint64_t kTotal = 15995 * kMiB;
    constexpr uint64_t kUsable = 14758 * kMiB;
    constexpr uint64_t kDxgiFloor = 665 * kMiB;
    constexpr uint64_t kSession = 320 * kMiB;
    constexpr uint64_t kFrag = 68 * kMiB;
    constexpr uint64_t kOverhead = 137 * kMiB;  // measured post-publish pool rounding + runtime overhead
    const bool wddm = plan::wddm_device_memory(/*gpu_paged=*/false, kDxgiFloor);
    const uint64_t kept = live_reserve(kTotal, kNoReserveFlag, kDxgiFloor);
    const uint64_t pad = plan::steady_headroom_pad(kept, wddm);
    check(wddm && kept == kDxgiFloor && pad == (768 - 665 + 256) * kMiB,
          "16 GB WDDM: kept 665 MiB + floor_gap 103 MiB + dynamic 256 MiB = 1024 MiB");
    plan::PrefillBudgetInputs in{};
    in.device_total_bytes = kTotal;
    in.device_free_bytes = kUsable;
    in.device_reserve_floor_bytes = kDxgiFloor;
    in.device_reserve_override_bytes = kNoReserveFlag;
    in.device_granularity_bytes = kGranule;
    in.pending_unpaged_session_device_bytes = kSession + pad + kFrag;
    const plan::PrefillBudgets b = plan::compute_prefill_budgets(in);
    check(b.device_bytes == kUsable - (768 + 256 + 320 + 68) * kMiB,
          "16 GB WDDM: steady decode budget reclaims 256 MiB without shrinking 768 MiB floor");
    const uint64_t live_free_after_publish = kUsable - b.device_bytes - kOverhead;
    const uint64_t tail_reserve = plan::session_room_device_reserve(kept, wddm);
    const plan::SessionRoom tail = plan::session_room(inputs(live_free_after_publish - kFrag, tail_reserve, kSession));
    const uint64_t free_after_session = live_free_after_publish - kSession;
    check(tail.fits() && tail.room - tail.need == (256 - 137) * kMiB && free_after_session > 768 * kMiB,
          "16 GB WDDM: tail session check passes with 119 MiB margin and leaves > 768 MiB free VRAM after session");
  }
  // 2. 16 GB WSL2 (gpu_paged=true, kPagedReserve = 832 MiB untouched).
  {
    const uint64_t wsl_res = plan::device_reserve(16 * kGiB, /*gpu_paged=*/true);
    check(wsl_res == 832 * kMiB, "WSL2 auto reserve stays at kPagedReserve (832 MiB)");
    const uint64_t pad = plan::steady_headroom_pad(wsl_res, /*wddm=*/true);
    check(pad == 256 * kMiB && wsl_res + pad == 1088 * kMiB,
          "WSL2 steady decode keeps 832 MiB reserve + 256 MiB dynamic = 1088 MiB");
  }
  // 3. 16 GB, 24 GB, and 32 GB Linux (unpaged, live_floor=0): auto reserve max(384 MiB, total/40) untouched + 256 MiB.
  for (const uint64_t total : {16 * kGiB, 24 * kGiB, 32 * kGiB}) {
    const uint64_t want_res = std::max<uint64_t>(384 * kMiB, total / 40);
    const uint64_t kept = plan::paged_prefill_device_reserve(total, /*gpu_paged=*/false, kNoReserveFlag, 0, kGranule);
    const bool wddm = plan::wddm_device_memory(/*gpu_paged=*/false, 0);
    const uint64_t pad = plan::steady_headroom_pad(kept, wddm);
    check(!wddm && kept == want_res && pad == 256 * kMiB,
          "Linux " + std::to_string(total >> 30) + " GB: reserve max(384 MiB, total/40) untouched + 256 MiB dynamic");
    plan::PrefillBudgetInputs in{};
    in.device_total_bytes = total;
    in.device_free_bytes = total - 512 * kMiB;
    in.device_reserve_override_bytes = kNoReserveFlag;
    in.device_granularity_bytes = kGranule;
    in.pending_unpaged_session_device_bytes = 320 * kMiB + pad;
    const plan::PrefillBudgets b = plan::compute_prefill_budgets(in);
    check(b.device_bytes == in.device_free_bytes - kept - 320 * kMiB - 256 * kMiB,
          "Linux " + std::to_string(total >> 30) + " GB: steady decode budget math exact");
  }
}

void check_others_and_warmup() {
  // The ledger the load set at post_lower_mi: the device's total less the reserve, its leases inside.  Another program
  // (3 GiB), the runtime (500 MiB) and a warm-up (300 MiB) are in neither that budget nor the leases: the live report
  // takes them out of free once, and the process's own growth is not taken again.
  const uint64_t total = 16 * kGiB, weights = 11 * kGiB, workspace = 300 * kMiB;
  const uint64_t others = 3 * kGiB, runtime = 500 * kMiB, warmup = 300 * kMiB;
  flyx_memory_info mi{};
  mi.total = total;
  mi.weights = weights;
  mi.workspace = workspace;
  mi.free = total - weights - workspace - others - runtime - warmup;
  mi.process = weights + workspace + runtime + warmup;  // the system's count: the warm-up is in it as in free
  mi.reserve_floor = 256 * kMiB;
  mi.granularity = kGranule;
  const uint64_t reserve = live_reserve(mi.total, kNoReserveFlag, mi.reserve_floor, mi.granularity);
  const uint64_t stale_room = (total - reserve) - weights - workspace;  // the post-lower ledger's available()
  plan::SessionRoomInputs in = inputs(mi.free, reserve, 600 * kMiB, weights + workspace);
  const plan::SessionRoom r = plan::session_room(in);
  check(r.room == mi.free - reserve && r.room == 692 * kMiB,
        "free is taken as reported (948 MiB less 256): no process growth or weights subtracted again");
  check(stale_room - r.room == others + runtime + warmup,
        "the synced room is the post-lower one less exactly the other program, the runtime and the warm-up");
  check(r.fits() && r.ledger_budget == weights + workspace + r.room, "a 600 MiB session fits the 692 MiB left");
  in.session_bill = r.room + 1;
  check(!plan::session_room(in).fits() && stale_room > in.session_bill,
        "a bill one byte past that room is refused at load, though the post-lower ledger would have granted it");
}

void check_no_gpu_and_zero() {
  plan::SessionRoomInputs none = inputs(0, 0, 492 * kMiB);
  none.total = 0;  // a CPU backend: memory() reports nothing
  const plan::SessionRoom unknown = plan::session_room(none);
  check(!unknown.known && unknown.fits() && unknown.ledger_budget == 0,
        "no device reported: nothing binds and the ledger is left unknown");

  const plan::SessionRoom at_reserve = plan::session_room(inputs(256 * kMiB, 256 * kMiB, 492 * kMiB));
  check(at_reserve.room == 0 && at_reserve.shortfall == 492 * kMiB, "free at the reserve: no room, all of it short");
  const plan::SessionRoom under = plan::session_room(inputs(100 * kMiB, 880 * kMiB, 492 * kMiB));
  check(under.room == 0 && under.shortfall == 492 * kMiB, "free under the reserve does not wrap around");

  const plan::SessionRoom zero = plan::session_room(inputs(100 * kMiB, 880 * kMiB, 0, /*leased=*/0));
  check(zero.fits() && zero.ledger_budget == 1,
        "a known room of nothing beside no lease is a 1-byte budget, never the ledger's unknown 0");
  ResourceLedger ledger;
  std::string why;
  ledger.set_budget(zero.ledger_budget);
  check(!ledger.reserve("session", "1", 492 * kMiB, &why), "that ledger refuses a session (a 0 budget grants all)");
}

void check_bounds() {
  const uint64_t reserve = 256 * kMiB;
  check(plan::session_room(inputs(256 * kMiB + 2 * 492 * kMiB, reserve, 492 * kMiB, 14 * kGiB, 2)).fits(),
        "two committed sessions: twice the bill, fitting exactly");
  const plan::SessionRoom two_short =
      plan::session_room(inputs(256 * kMiB + 2 * 492 * kMiB - 1, reserve, 492 * kMiB, 14 * kGiB, 2));
  check(!two_short.fits() && two_short.need == 2 * 492 * kMiB && two_short.shortfall == 1,
        "two committed sessions one byte short");
  check(plan::session_room(inputs(1 * kGiB, reserve, 492 * kMiB, 14 * kGiB, 0)).need == 492 * kMiB,
        "no committed count (0) is one session");
  check(plan::session_room(inputs(1 * kGiB, reserve, 492 * kMiB, 14 * kGiB, -3)).need == 492 * kMiB,
        "a negative committed count is one session");
  const plan::SessionRoom huge = plan::session_room(inputs(1 * kGiB, reserve, UINT64_MAX / 2 + 1, 14 * kGiB, 3));
  check(huge.need == UINT64_MAX && !huge.fits(), "the sessions' bill saturates rather than wrapping");
  const plan::SessionRoom wide = plan::session_room(inputs(UINT64_MAX, reserve, 1, UINT64_MAX - 5));
  check(wide.ledger_budget == UINT64_MAX, "leases and room saturate rather than wrapping");
}

void check_multi_bill() {
  // Only the first session can be paged: B1 = 300 for it, Bn = 900 for each later one.
  check(plan::pending_session_bytes(2, 0, false, 300, 900) == 1200, "pending N=2, none allocated: 300 + 900");
  check(plan::pending_session_bytes(2, 1, true, 300, 900) == 900,
        "owner taken (the allocated one): the remaining pending session is a non-owner at 900");
  check(plan::pending_session_bytes(2, 2, true, 300, 900) == 0 &&
            plan::pending_session_bytes(2, 2, false, 300, 900) == 0,
        "pending N=2, both allocated: nothing pending");
  check(plan::pending_session_bytes(2, 1, false, 300, 900) == 300,
        "owner released and the allocated session is a non-owner: the one pending slot takes the first bytes");
  check(plan::pending_session_bytes(2, 0, true, 300, 900) == 1800,
        "owner taken with none allocated: every pending session is an additional one");
  // Allocated counts only sessions already in the caller's live free figure: a merely leased or in-flight session
  // is excluded by the caller, so it stays pending (here allocated stays 0 for it).
  check(plan::pending_session_bytes(1, 0, false, 300, 900) == 300,
        "a session leased but not yet allocated stays pending at the first bytes");
  check(plan::pending_session_bytes(2, -5, false, 300, 900) == 1200, "a negative allocated count is none");
  check(plan::pending_session_bytes(0, 0, false, 300, 900) == 300, "no committed count (0) is one session");
  check(plan::pending_session_bytes(-3, 0, false, 300, 900) == 300, "a negative committed count is one session");
  check(plan::pending_session_bytes(0, 1, true, 300, 900) == 0, "one committed and it is allocated: none pending");
  check(plan::pending_session_bytes(3, 0, false, 1, UINT64_MAX / 2 + 1) == UINT64_MAX,
        "the additional sessions' product saturates rather than wrapping");
  check(plan::pending_session_bytes(3, 1, true, 300, UINT64_MAX / 2 + 1) == UINT64_MAX,
        "the owner-taken product saturates rather than wrapping");
  check(plan::pending_session_bytes(2, 0, false, UINT64_MAX, 1) == UINT64_MAX,
        "first plus additional saturates rather than wrapping");
  check(plan::pending_session_bytes(2, 0, false, UINT64_MAX - 901, 900) == UINT64_MAX - 1,
        "a sum one byte under the maximum is exact, not saturated");

  const plan::SessionRoomInputs base = inputs(1200, 0, 300, 0, 2);
  check(plan::session_room(base).need == 600 && plan::session_room(base).fits(),
        "no additional bill provided: every session at session_bill, as before");
  plan::SessionRoomInputs two = base;
  two.additional_session_bill = 900;
  check(plan::session_room(two).need == 1200 && plan::session_room(two).fits(),
        "session_room N=2 at B1/Bn: need is 300 + 900 and fits exactly");
  two.free = 1199;
  check(!plan::session_room(two).fits() && plan::session_room(two).shortfall == 1,
        "session_room N=2 at B1/Bn one byte short");
  two.additional_session_bill = 0;
  check(plan::session_room(two).need == 300, "an explicit additional bill of 0 is a real price: only B1 is needed");
  plan::SessionRoomInputs one = inputs(1 * kGiB, 0, 300, 0, 1);
  one.additional_session_bill = 900;
  check(plan::session_room(one).need == 300, "session_room N=1 pays only the first session's bill");
  one.sessions = 0;
  check(plan::session_room(one).need == 300, "session_room with 0 sessions pays one first bill");
  one.sessions = -3;
  check(plan::session_room(one).need == 300, "session_room with a negative count pays one first bill");
  plan::SessionRoomInputs none = two;
  none.total = 0;
  const plan::SessionRoom unknown = plan::session_room(none);
  check(!unknown.known && unknown.fits() && unknown.need == 0 && unknown.ledger_budget == 0,
        "no device reported: an additional bill still binds nothing");
  plan::SessionRoomInputs huge = inputs(1 * kGiB, 0, UINT64_MAX, 0, 2);
  huge.additional_session_bill = 1;
  check(plan::session_room(huge).need == UINT64_MAX, "session_room's first-plus-additional sum saturates");
  huge.session_bill = 1;
  huge.sessions = 3;
  huge.additional_session_bill = UINT64_MAX / 2 + 1;
  check(plan::session_room(huge).need == UINT64_MAX, "session_room's additional product saturates");
}

void check_remaining_decode_pool_fragment_room() {
  constexpr uint64_t kFrag = 205 * kMiB;
  constexpr uint64_t kBudget = 13000 * kMiB;

  // Boundary cases: zero frag, zero budget, zero live_paged, at/below budget, partial, full, and overshoot.
  check(plan::remaining_decode_pool_fragment_room(0, kBudget + 50 * kMiB, kBudget) == 0,
        "zero fragment room always leaves zero remaining");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget + 50 * kMiB, 0) == kFrag,
        "zero decode budget conservatively keeps full fragment room");
  check(plan::remaining_decode_pool_fragment_room(kFrag, 0, kBudget) == kFrag,
        "zero live paged_device keeps full fragment room");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget - 100 * kMiB, kBudget) == kFrag,
        "live paged_device below decode budget preserves 100% of swap fragment room");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget, kBudget) == kFrag,
        "live paged_device exactly at decode budget preserves 100% of swap fragment room");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget + 1, kBudget) == kFrag - 1,
        "one byte past decode budget reduces remaining fragment room by one byte");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget + 80 * kMiB, kBudget) == 125 * kMiB,
        "partial occupancy past decode budget deducts only the unspent remainder");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget + kFrag, kBudget) == 0,
        "full occupancy of fragment room past decode budget leaves zero remaining");
  check(plan::remaining_decode_pool_fragment_room(kFrag, kBudget + kFrag + 64 * kMiB, kBudget) == 0,
        "overshoot past decode budget + fragment room saturates at zero");
  check(plan::remaining_decode_pool_fragment_room(kFrag, UINT64_MAX, 1) == 0,
        "extreme live paged_device saturates at zero without wrapping");

  // Realistic 16 GB WDDM auto post-gather retry scenario reproducing the -29 MiB false refusal under
  // unconditional `-frag` (double-charging fragment bytes already spent out of live.free) and passing cleanly
  // under remaining_decode_pool_fragment_room.
  constexpr uint64_t kTotal = 15995 * kMiB;
  constexpr uint64_t kUsable = 14758 * kMiB;
  constexpr uint64_t kFloor = 256 * kMiB;
  constexpr uint64_t kSession = 480 * kMiB;
  constexpr uint64_t kOverhead = 80 * kMiB;
  const bool wddm = plan::wddm_device_memory(/*gpu_paged=*/false, kFloor);
  const uint64_t kept = live_reserve(kTotal, kNoReserveFlag, kFloor, kGranule);
  const uint64_t tail_reserve = plan::session_room_device_reserve(kept, wddm);
  const uint64_t pad = plan::steady_headroom_pad(kept, wddm);
  check(wddm && kept == kFloor && tail_reserve == 768 * kMiB && pad == 768 * kMiB,
        "16 GB WDDM auto: 256 MiB floor, 768 MiB session-room reserve, 768 MiB steady pad");

  plan::PrefillBudgetInputs bin{};
  bin.device_total_bytes = kTotal;
  bin.device_free_bytes = kUsable;
  bin.device_reserve_floor_bytes = kFloor;
  bin.device_reserve_override_bytes = kNoReserveFlag;
  bin.device_granularity_bytes = kGranule;
  bin.pending_unpaged_session_device_bytes = kSession + pad + kFrag;
  const uint64_t b2 = plan::compute_prefill_budgets(bin).device_bytes;
  check(b2 == kUsable - (768 + 256 + 480 + 205) * kMiB, "16 GB WDDM auto steady decode budget B2");

  // Pool occupies B2 + kFrag (all 205 MiB of fragment room already subtracted from live_free), plus 80 MiB overhead.
  const uint64_t live_paged_full = b2 + kFrag;
  const uint64_t live_free_full = kUsable - live_paged_full - kOverhead;
  const plan::SessionRoom buggy = plan::session_room(inputs(live_free_full - kFrag, tail_reserve, kSession));
  check(!buggy.fits() && buggy.shortfall == 29 * kMiB,
        "unconditional -frag double-charges already-occupied pool room and falsely refuses by 29 MiB");

  const uint64_t rem_full = plan::remaining_decode_pool_fragment_room(kFrag, live_paged_full, b2);
  const plan::SessionRoom fixed = plan::session_room(inputs(live_free_full - rem_full, tail_reserve, kSession));
  check(rem_full == 0 && fixed.fits() && fixed.room == kSession + 176 * kMiB &&
            live_free_full - kSession > tail_reserve,
        "remaining_decode_pool_fragment_room avoids double-charging and admits with 176 MiB margin above 768 MiB floor");

  // Partial occupancy past B2 (125 MiB used, 80 MiB unspent) with 150 MiB overhead: still protects the unspent 80 MiB
  // while admitting cleanly (unconditional -frag would falsely fail by 19 MiB).
  const uint64_t live_paged_part = b2 + 125 * kMiB;
  const uint64_t live_free_part = kUsable - live_paged_part - 150 * kMiB;
  const plan::SessionRoom buggy_part = plan::session_room(inputs(live_free_part - kFrag, tail_reserve, kSession));
  check(!buggy_part.fits() && buggy_part.shortfall == 19 * kMiB,
        "partial occupancy: unconditional -frag falsely refuses by 19 MiB");
  const uint64_t rem_part = plan::remaining_decode_pool_fragment_room(kFrag, live_paged_part, b2);
  const plan::SessionRoom fixed_part = plan::session_room(inputs(live_free_part - rem_part, tail_reserve, kSession));
  check(rem_part == 80 * kMiB && fixed_part.fits() && fixed_part.room == kSession + 106 * kMiB,
        "partial occupancy: keeps unspent 80 MiB swap headroom while admitting cleanly");
}

// The budget of the decode layouts against the one read now: moved past what flyx's own allocations take, by all of it.
void check_device_budget_move() {
  const uint64_t solved = 13600 * kMiB;
  check(plan::device_budget_move(solved, solved) == 0 && plan::device_budget_move(solved, solved - 256 * kMiB) == 0 &&
            plan::device_budget_move(solved, solved + 256 * kMiB) == 0,
        "within the pad's 256 MiB dynamic part the budget stays");
  check(plan::device_budget_move(solved, solved - 257 * kMiB) == -int64_t(257 * kMiB),
        "more taken: the budget falls by the whole difference");
  check(plan::device_budget_move(solved, solved + 2048 * kMiB) == int64_t(2048 * kMiB),
        "given back: it rises by the whole difference");
  check(plan::device_budget_move(solved, 1) == -int64_t(solved - 1), "no room left (1) is a figure like any other");
  check(plan::device_budget_move(0, solved) == 0 && plan::device_budget_move(solved, 0) == 0,
        "an unknown budget (0) moves nothing");
}

}  // namespace

int main() {
  check_device_budget_move();
  check_bill();
  check_snapshots();
  check_enough();
  check_explicit_reserve();
  check_steady_headroom_pad();
  check_wddm_native_and_wsl();
  check_linux_reserve_ceiling();
  check_platform_steady_budgets();
  check_others_and_warmup();
  check_no_gpu_and_zero();
  check_bounds();
  check_multi_bill();
  check_remaining_decode_pool_fragment_room();
  return flyx::test::finish("session_room_test");
}
