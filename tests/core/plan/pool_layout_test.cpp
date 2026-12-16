// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::build_pool_layout and its watermark helpers (core/plan/pool_layout.h) on synthetic manifests: the
// reverse-layer order, Strategy A's dual-copy watermark on small, medium and large RAM, a prefill pass's clobber list,
// and which final-pass pulls the next decode adopts in place.  Differential checks hold build_prefill_resident_slots,
// update_pool_layout and compute_in_place_promotions to copies of their earlier, quadratic algorithms on thousands of
// random cases and on a 40-layer x 256-expert pool (whose old and new times are printed).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/plan/pool_layout.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using plan::ClobberAction;
using plan::PoolLayout;
using plan::PoolLayoutRequest;
using plan::StepArenaWrite;
using plan::StreamedPull;
using test::check;

namespace {

constexpr uint64_t kMiB = 1ull << 20;

int add(ResourceManifest& m, const std::string& name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
        uint32_t expert_first = 0, bool persistent = false) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.expert_first = expert_first;
  o.expert_count = kind == ObjectKind::expert_group ? 8 : 0;
  o.persistent = persistent;
  return m.add_object(o);
}

std::vector<int> all_ids(const ResourceManifest& m) {
  std::vector<int> ids;
  for (const auto& o : m.objects) ids.push_back(o.id);
  return ids;
}

bool same_layout(const PoolLayout& a, const PoolLayout& b) {
  if (a.slots.size() != b.slots.size() || a.end_bytes != b.end_bytes || a.fixed_objects != b.fixed_objects)
    return false;
  for (size_t i = 0; i < a.slots.size(); ++i) {
    const auto &x = a.slots[i], &y = b.slots[i];
    if (x.object_id != y.object_id || x.offset != y.offset || x.bytes != y.bytes || x.dual_copy != y.dual_copy)
      return false;
  }
  return true;
}

// A 40-layer model: each layer a dense object and two expert groups (first experts 0 and 8), with odd byte sizes so
// the 256-byte alignment shows; plus a DFlash2 drafter, the head, the embedding and per-sequence state.
struct Model40 {
  ResourceManifest m;
  int drafter = -1, head = -1, embed = -1, kv = -1, kv_draft = -1, state = -1;
  int dense[40], e0[40], e8[40];
};

Model40 model40() {
  Model40 x;
  x.embed = add(x.m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 5000);
  for (int l = 0; l < 40; ++l) {
    x.dense[l] = add(x.m, "L" + std::to_string(l) + ".dense", ObjectKind::dense_weights, OwnerKind::layer, l, 1001);
    x.e0[l] = add(x.m, "L" + std::to_string(l) + ".e0", ObjectKind::expert_group, OwnerKind::layer, l, 3001, 0);
    x.e8[l] = add(x.m, "L" + std::to_string(l) + ".e8", ObjectKind::expert_group, OwnerKind::layer, l, 3001, 8);
  }
  x.head = add(x.m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 7000);
  x.drafter = add(x.m, "DF2", ObjectKind::drafter_weights, OwnerKind::model, 0, 9000);
  x.kv = add(x.m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 4096, 0, true);
  x.kv_draft = add(x.m, "kv draft", ObjectKind::kv_draft, OwnerKind::visit, 0, 1024, 0, true);
  x.state = add(x.m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 0, true);
  return x;
}

// Ten 1 MiB dense objects on layers 9..0, so slot i (offset i MiB) holds layer 9 - i.
ResourceManifest ten_slots() {
  ResourceManifest m;
  for (int l = 9; l >= 0; --l)
    add(m, "L" + std::to_string(l), ObjectKind::dense_weights, OwnerKind::layer, l, kMiB);
  return m;
}

int slot_object(const PoolLayout& l, uint64_t offset) {
  for (const auto& s : l.slots)
    if (s.offset == offset) return s.object_id;
  return -1;
}

void reverse_layer_order() {
  const Model40 x = model40();
  PoolLayoutRequest req;
  req.objects = all_ids(x.m);
  const PoolLayout l = plan::build_pool_layout(x.m, req);
  check(l.valid && plan::validate_pool_layout(x.m, l).empty(), "the 40-layer layout is valid");
  if (!l.valid) return;
  auto off = [&](int id) {
    const auto* s = l.find(id);
    return s ? s->offset : ~0ull;
  };
  check(off(x.drafter) == 0 && off(x.drafter) < off(x.head) && off(x.head) < off(x.e8[39]),
        "DF2 sits at offset 0, then the head, then layer 39");
  bool descending = true;
  for (int lay = 39; lay > 0; --lay) {
    // Within a layer: expert groups (higher first expert lower) then dense; the next layer down sits above.
    descending = descending && off(x.e8[lay]) < off(x.e0[lay]) && off(x.e0[lay]) < off(x.dense[lay]) &&
                 off(x.dense[lay]) < off(x.e8[lay - 1]);
  }
  check(descending, "layers pack L39 < L38 < ... < L0, experts by descending first expert below the layer's dense");
  check(off(x.dense[0]) < off(x.embed) && l.slots.back().object_id == x.embed,
        "L0 sits highest among the layers, the embedding above it");
  check(l.find(x.kv) == nullptr && l.find(x.kv_draft) == nullptr && l.find(x.state) == nullptr &&
            l.fixed_objects == std::vector<int>({x.kv, x.kv_draft, x.state}),
        "persistent K/V, K/V draft and recurrent state keep their fixed VAs, out of the pool");
  bool aligned = true;
  for (const auto& s : l.slots) aligned = aligned && s.offset % plan::kPoolSlotAlignment == 0 && !s.dual_copy;
  check(aligned && l.slots.size() == 123 && l.end_bytes == l.slots.back().offset + 5000,
        "every slot is 256-byte aligned, none dual-copy before tagging, end_bytes is the last slot's end");

  // Deterministic: any request order gives the same layout.
  PoolLayoutRequest rev = req;
  std::reverse(rev.objects.begin(), rev.objects.end());
  check(same_layout(l, plan::build_pool_layout(x.m, rev)), "request order does not change the layout");

  // A session-resident dense weight keeps its fixed VA.
  PoolLayoutRequest fixed = req;
  fixed.fixed_va.assign(x.m.objects.size(), 0);
  fixed.fixed_va[size_t(x.dense[5])] = 1;
  const PoolLayout lf = plan::build_pool_layout(x.m, fixed);
  check(lf.valid && lf.find(x.dense[5]) == nullptr &&
            std::find(lf.fixed_objects.begin(), lf.fixed_objects.end(), x.dense[5]) != lf.fixed_objects.end() &&
            plan::validate_pool_layout(x.m, lf).empty(),
        "a fixed_va (session-resident) dense weight is left out of the pool");

  // A hand-built layout that packs persistent state fails validation.
  PoolLayout bad = l;
  bad.slots.push_back({x.kv, bad.end_bytes + 256 - bad.end_bytes % 256, 4096, false});
  bad.end_bytes = bad.slots.back().offset + 4096;
  check(!plan::validate_pool_layout(x.m, bad).empty(), "validation refuses persistent state packed into the pool");
  PoolLayout misaligned = l;
  misaligned.slots[1].offset += 8;
  check(!plan::validate_pool_layout(x.m, misaligned).empty(), "validation refuses a misaligned slot");
}

void heat_orders_experts() {
  ResourceManifest m;
  const int a = add(m, "e0", ObjectKind::expert_group, OwnerKind::layer, 0, 1000, 0);
  const int b = add(m, "e8", ObjectKind::expert_group, OwnerKind::layer, 0, 1000, 8);
  const int c = add(m, "e16", ObjectKind::expert_group, OwnerKind::layer, 0, 1000, 16);
  const int d = add(m, "dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 1000);
  PoolLayoutRequest req;
  req.objects = {a, b, c, d};
  req.heat = {5.0, 1.0, 3.0, 100.0};
  const PoolLayout l = plan::build_pool_layout(m, req);
  check(l.valid && l.slots.size() == 4 && l.slots[0].object_id == b && l.slots[1].object_id == c &&
            l.slots[2].object_id == a && l.slots[3].object_id == d,
        "with heat, a layer's expert groups pack coldest lowest, its dense weights above them");
  req.heat.clear();
  const PoolLayout nh = plan::build_pool_layout(m, req);
  check(nh.valid && nh.slots[0].object_id == c && nh.slots[1].object_id == b && nh.slots[2].object_id == a,
        "without heat, expert groups pack by descending first expert");
}

void refusals() {
  ResourceManifest m;
  const int w = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int row = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 100);
  const int zero = add(m, "empty", ObjectKind::dense_weights, OwnerKind::layer, 1, 0);
  auto build = [&](std::vector<int> ids, uint64_t align = plan::kPoolSlotAlignment) {
    PoolLayoutRequest r;
    r.objects = std::move(ids);
    r.alignment = align;
    return plan::build_pool_layout(m, r);
  };
  check(!build({w, row}).valid, "a row result is not a decode pool object");
  check(!build({w, w}).valid, "a duplicate request is refused");
  check(!build({w, 7}).valid && !build({-1}).valid, "an id outside the manifest is refused");
  check(!build({w}, 0).valid && !build({w}, 384).valid, "a non-power-of-two alignment is refused");
  PoolLayoutRequest h;
  h.objects = {w};
  h.heat = {1.0};
  check(!plan::build_pool_layout(m, h).valid, "heat must cover every manifest object");
  const PoolLayout z = build({w, zero});
  check(z.valid && z.slots.size() == 1 && z.find(zero) == nullptr, "a zero-byte object gets no slot");
}

void dual_copy_watermark() {
  const ResourceManifest m = ten_slots();
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  const PoolLayout base = plan::build_pool_layout(m, req);
  check(base.valid && base.end_bytes == 10 * kMiB && slot_object(base, 0) == 0, "ten 1 MiB slots, L9 at offset 0");
  struct Machine {
    const char* name;
    uint64_t pinned;
    uint64_t want_dual_slots;
    uint64_t want_watermark;
  };
  const uint64_t arena = 6 * kMiB;
  const Machine machines[] = {
      {"small RAM", 2 * kMiB + kMiB / 2, 2, 2 * kMiB + kMiB / 2},  // the pinned room bounds D_dual
      {"medium RAM", 6 * kMiB, 6, 6 * kMiB},                        // both bounds meet
      {"large RAM", 64ull << 30, 6, 6 * kMiB},                      // the widest prefill arena bounds D_dual
      {"no pinned room", 0, 0, 0},
  };
  for (const Machine& mc : machines) {
    const std::string tag = std::string(mc.name) + ": ";
    plan::DualCopyBudget budget;
    budget.safe_free_pinned_bytes = mc.pinned;
    budget.max_prefill_arena_bytes = arena;
    budget.device_room_bytes = 16 * kMiB;
    budget.fixed_bytes = 3 * kMiB;
    check(budget.dual_copy_watermark() == mc.want_watermark, tag + "D_dual = min(pinned room, widest arena)");
    check(budget.device_resident_span() == 7 * kMiB,
          tag + "the device span is device room - fixed - arena, whatever the pinned room");
    PoolLayout l = base;
    plan::tag_dual_copy(l, budget);
    uint64_t dual = 0;
    bool prefix = true;  // dual-copy slots form the low prefix of the pool
    for (size_t i = 0; i < l.slots.size(); ++i) {
      if (l.slots[i].dual_copy) ++dual;
      prefix = prefix && l.slots[i].dual_copy == (i < mc.want_dual_slots);
    }
    check(dual == mc.want_dual_slots && prefix && l.dual_copy_boundary == mc.want_watermark,
          tag + "the slots wholly below D_dual are dual-copy, the rest single-copy");
    check(l.dual_copy_bytes == mc.want_dual_slots * kMiB && l.dual_copy_bytes <= budget.safe_free_pinned_bytes,
          tag + "the host mirrors fit the pinned room");
    check(plan::validate_pool_layout(m, l).empty(), tag + "the tagged layout validates");
  }
  plan::DualCopyBudget tight;
  tight.device_room_bytes = 4 * kMiB;
  tight.fixed_bytes = 3 * kMiB;
  tight.max_prefill_arena_bytes = 6 * kMiB;
  check(tight.device_resident_span() == 0, "a device room the fixed objects and arena exceed leaves no span");
  PoolLayout retag = base;
  plan::tag_dual_copy(retag, 6 * kMiB);
  plan::tag_dual_copy(retag, 1 * kMiB);
  check(retag.dual_copy_bytes == kMiB && retag.slots[0].dual_copy && !retag.slots[1].dual_copy,
        "tagging again replaces the earlier tags");
}

void clobbers() {
  const ResourceManifest m = ten_slots();
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  PoolLayout l = plan::build_pool_layout(m, req);
  plan::tag_dual_copy(l, 4 * kMiB);  // slots 0..3 dual-copy
  const std::vector<StepArenaWrite> writes = {
      {0, 0, kMiB + kMiB / 2},                       // slots 0 and 1 at step 0
      {3, 5 * kMiB, 5 * kMiB + 1},                   // slot 5 at step 3 ...
      {1, 0, 3 * kMiB},                              // slots 0..2: slot 2 first at step 1
      {2, 5 * kMiB + kMiB / 2, 5 * kMiB + kMiB / 2 + 256},  // ... but first at step 2 (listed later)
      {4, 7 * kMiB - 256, 7 * kMiB},                 // the top of slot 6 only, not slot 7
      {5, 4 * kMiB, 4 * kMiB},                       // empty: ignored
  };
  const auto c = plan::clobber_list(l, writes);
  auto obj = [&](uint64_t mib) { return slot_object(l, mib * kMiB); };
  check(c.size() == 5, "exactly the five slots the arena reaches are listed");
  if (c.size() == 5) {
    check(c[0].object_id == obj(0) && c[0].first_write_step == 0 && c[0].action == ClobberAction::drop &&
              c[1].object_id == obj(1) && c[1].first_write_step == 0 && c[1].action == ClobberAction::drop &&
              c[2].object_id == obj(2) && c[2].first_write_step == 1 && c[2].action == ClobberAction::drop,
          "dual-copy slots below D_dual are dropped at their first write step");
    check(c[3].object_id == obj(5) && c[3].first_write_step == 2 && c[3].action == ClobberAction::evict &&
              c[4].object_id == obj(6) && c[4].first_write_step == 4 && c[4].action == ClobberAction::evict,
          "single-copy slots above D_dual are evicted; the earliest step wins whatever the list order");
  }
  bool survivors = true;
  for (uint64_t mib : {3, 4, 7, 8, 9})
    for (const auto& e : c) survivors = survivors && e.object_id != obj(mib);
  check(survivors, "slots no write reaches stay warm and are not listed");
  check(plan::clobber_list(l, {}).empty(), "a pass without arena writes clobbers nothing");
  bool threw = false;
  try {
    (void)plan::clobber_list(l, {{-1, 0, 1}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a negative step is refused");
}

void promotions() {
  const ResourceManifest m = ten_slots();
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  const PoolLayout l = plan::build_pool_layout(m, req);
  auto obj = [&](uint64_t mib) { return slot_object(l, mib * kMiB); };
  // The final pass: pulls of slots 9, 8, 7, 6, 5, 4 at their decode offsets (or not), plus other arena writes.
  std::vector<StreamedPull> pulls = {
      {obj(9), 3, 9 * kMiB, 0, kMiB},             // promoted: only earlier steps overlap slot 9
      {obj(8), 1, 8 * kMiB, 0, kMiB},             // a later workspace write overlaps slot 8
      {obj(7), 0, 7 * kMiB, 0, kMiB},             // promoted: nothing later touches slot 7
      {obj(6), 0, 6 * kMiB, 0, kMiB},             // another piece writes slot 6 at the same step
      {obj(5), 2, 5 * kMiB + 256, 0, kMiB},       // lands off its decode slot
      {obj(4), 2, 4 * kMiB, 0, kMiB / 2, true},   // covers half its slot (and a stale tag is cleared)
      {obj(3), 2, 3 * kMiB, 256, kMiB - 256},     // a piece that does not start at the object's start
      {77, 0, 2 * kMiB, 0, kMiB},                 // not decode-resident
  };
  std::vector<StepArenaWrite> writes;
  for (const auto& p : pulls) writes.push_back({p.step, p.arena_offset, p.arena_offset + p.bytes, p.object_id});
  writes.push_back({0, 9 * kMiB, 9 * kMiB + kMiB / 2, -1});         // before slot 9's pull: harmless
  writes.push_back({2, 8 * kMiB + kMiB / 2, 8 * kMiB + kMiB, -1});  // after slot 8's pull
  writes.push_back({0, 6 * kMiB + kMiB / 2, 6 * kMiB + kMiB / 2 + 256, obj(1)});  // same step, other piece
  plan::compute_in_place_promotions(l, writes, pulls);
  check(pulls[0].promote_in_place, "a pull covering its decode slot with no later overlap is promoted");
  check(pulls[2].promote_in_place, "a pull at the pass's first step that nothing later overwrites is promoted");
  check(!pulls[1].promote_in_place, "a later step overlapping the slot rejects promotion");
  check(!pulls[3].promote_in_place, "another piece writing the slot at the pull's own step rejects promotion");
  check(!pulls[4].promote_in_place && !pulls[5].promote_in_place && !pulls[6].promote_in_place,
        "a pull off its slot, covering part of it, or not starting at the object's start is not promoted");
  check(!pulls[7].promote_in_place, "an object the decode does not keep resident is not promoted");
}

void incremental_update_and_prefill_slots() {
  // 1. Same-size & cross-size Inkling-2-Mini hole-closing update_pool_layout: 24 coda (8.07 MiB) + 80 core (4.27 MiB).
  const uint64_t coda_nb = 8460288;
  const uint64_t core_nb = 4478976;
  ResourceManifest m;
  std::vector<int> c, k;
  for (int i = 0; i < 24; ++i)
    c.push_back(add(m, "c" + std::to_string(i), ObjectKind::expert_group, OwnerKind::layer, 23, coda_nb, uint32_t(i)));
  for (int i = 0; i < 90; ++i)
    k.push_back(add(m, "k" + std::to_string(i), ObjectKind::expert_group, OwnerKind::layer, 0, core_nb, uint32_t(i)));
  const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 4 * kMiB, 0, true);

  PoolLayoutRequest r1;
  for (int i = 0; i < 24; ++i) r1.objects.push_back(c[size_t(i)]);
  for (int i = 0; i < 80; ++i) r1.objects.push_back(k[size_t(i)]);
  r1.objects.push_back(kv);
  const PoolLayout l1 = plan::build_pool_layout(m, r1);
  check(l1.valid && plan::validate_pool_layout(m, l1).empty() && l1.fixed_objects == std::vector<int>({kv}),
        "initial Inkling-style layout valid and keeps kv fixed");

  // Evict 4 non-adjacent coda + 2 core, add 8 core -> hole closing keeps >= 90% unchanged untouched without growing.
  PoolLayoutRequest r2;
  for (int i = 0; i < 24; ++i)
    if (i != 1 && i != 5 && i != 9 && i != 13) r2.objects.push_back(c[size_t(i)]);
  for (int i = 0; i < 88; ++i)
    if (i != 3 && i != 25) r2.objects.push_back(k[size_t(i)]);
  r2.objects.push_back(kv);
  const uint64_t gran = 2 * kMiB;
  const uint64_t ceil1 = ((l1.end_bytes + gran - 1) / gran) * gran;
  const PoolLayout l2 = plan::update_pool_layout(m, r2, &l1, ceil1);
  check(l2.valid && plan::validate_pool_layout(m, l2).empty() && l2.end_bytes <= ceil1,
        "incremental update fits within existing mapped ceiling");
  int unchanged = 0, stayed = 0;
  for (const auto& s : l2.slots) {
    if (const auto* old = l1.find(s.object_id)) {
      ++unchanged;
      if (old->offset == s.offset) ++stayed;
    }
  }
  check(unchanged == 98 && (unchanged - stayed) <= 8,
        "hole-closing update relocates O(delta) slots (<= 8 of 98 unchanged)");

  // 2. build_prefill_resident_slots keeps persistent state fixed and high-zone decode weights in-place.
  const ResourceManifest m10 = ten_slots();
  PoolLayoutRequest dreq;
  dreq.objects = all_ids(m10);
  const PoolLayout dec = plan::build_pool_layout(m10, dreq);
  PoolLayoutRequest preq;
  preq.objects = {slot_object(dec, 0), slot_object(dec, 7 * kMiB)};  // 0 is clobbered, 7 MiB survives above 5 MiB
  const PoolLayout pf = plan::build_prefill_resident_slots(m10, preq, 5 * kMiB, &dec);
  check(pf.valid && plan::validate_pool_layout(m10, pf).empty(), "prefill resident layout valid");
  const auto* s7 = pf.find(slot_object(dec, 7 * kMiB));
  const auto* s0 = pf.find(slot_object(dec, 0));
  check(s7 && s7->offset == 7 * kMiB && s0 && s0->offset >= 5 * kMiB,
        "high-zone weight stays in-place at 7 MiB and clobbered weight packs >= arena_bytes (5 MiB)");

  // 3. Displaced large head weight on a short prompt must respect `ceiling_bytes` by sliding only the low prefix
  //    into interior retired holes instead of appending past the decode ceiling.
  ResourceManifest mh;
  const int hd = add(mh, "head", ObjectKind::head_weights, OwnerKind::model, 0, 16 * kMiB);
  std::vector<int> ex;
  for (int i = 0; i < 64; ++i)
    ex.push_back(add(mh, "e" + std::to_string(i), ObjectKind::expert_group, OwnerKind::layer, i / 8, 2 * kMiB, uint32_t(i)));
  PoolLayoutRequest rd;
  rd.objects.push_back(hd);
  for (int id : ex) rd.objects.push_back(id);
  const PoolLayout dec_h = plan::build_pool_layout(mh, rd);
  check(dec_h.valid && dec_h.end_bytes == (16 + 128) * kMiB, "head+experts decode layout ends at 144 MiB");

  // Short prompt arena = 4 MiB (< head 16 MiB), retires 4 experts (8 MiB) -> plenty of room <= 144 MiB.
  PoolLayoutRequest rp;
  rp.objects.push_back(hd);
  for (int i = 0; i < 64; ++i)
    if (i != 10 && i != 20 && i != 30 && i != 40) rp.objects.push_back(ex[size_t(i)]);
  const PoolLayout pf_h = plan::build_prefill_resident_slots(mh, rp, 4 * kMiB, &dec_h, dec_h.end_bytes);
  check(pf_h.valid && plan::validate_pool_layout(mh, pf_h).empty() && pf_h.end_bytes <= dec_h.end_bytes,
        "displaced head on short prompt stays <= decode ceiling");
  int stayed_h = 0;
  for (int i = 0; i < 64; ++i) {
    if (i == 10 || i == 20 || i == 30 || i == 40) continue;
    const auto* a = dec_h.find(ex[size_t(i)]);
    const auto* b = pf_h.find(ex[size_t(i)]);
    if (a && b && a->offset == b->offset) ++stayed_h;
  }
  check(stayed_h >= 55, "low-prefix slide keeps almost all decode experts in-place (>= 55 of 60)");

  // 4. Short prompt with drafter + head behind floor and zero retired experts (sub-expert sliver at soft ceiling):
  //    stepping up by <= 4 MiB under hard_ceiling_bytes must avoid a full dense repack and keep nearly all experts
  //    at their decode offsets.
  ResourceManifest md;
  const int dr = add(md, "drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 12 * kMiB);
  const int hd2 = add(md, "head2", ObjectKind::head_weights, OwnerKind::model, 0, 24 * kMiB);
  std::vector<int> ex2;
  for (int i = 0; i < 80; ++i)
    ex2.push_back(
        add(md, "ex" + std::to_string(i), ObjectKind::expert_group, OwnerKind::layer, i / 8, 2 * kMiB, uint32_t(i)));
  PoolLayoutRequest rdd;
  rdd.objects.push_back(dr);
  rdd.objects.push_back(hd2);
  for (int id : ex2) rdd.objects.push_back(id);
  const PoolLayout dec_d = plan::build_pool_layout(md, rdd);
  check(dec_d.valid && dec_d.end_bytes == (12 + 24 + 160) * kMiB, "drafter+head+experts decode ends at 196 MiB");

  // Arena = 5 MiB (not a multiple of 2 MiB expert size!) with 0 retired experts -> exact soft_ceil = 202 MiB has a
  // 1 MiB front sliver after drafter+head, while hard_ceil = 220 MiB allows a +2 MiB bounded slide.
  const uint64_t soft_d = 202 * kMiB;
  const uint64_t hard_d = 220 * kMiB;
  const PoolLayout pf_d = plan::build_prefill_resident_slots(md, rdd, 5 * kMiB, &dec_d, soft_d, hard_d);
  check(pf_d.valid && plan::validate_pool_layout(md, pf_d).empty() && pf_d.end_bytes <= soft_d + 4 * kMiB,
        "drafter+head sliver slide stays within soft_ceil + 4 MiB");
  int stayed_d = 0;
  for (int id : ex2) {
    const auto* a = dec_d.find(id);
    const auto* b = pf_d.find(id);
    if (a && b && a->offset == b->offset) ++stayed_d;
  }
  check(stayed_d >= 75, "drafter+head bounded slide keeps >= 75 of 80 decode experts in-place");
}

// The earlier algorithms, as they were before the gap lists, the best-fit set and the per-slot write index: every
// displaced object rebuilt and sorted the whole occupancy, every placement scanned every gap, the hole closing sorted
// the kept slots twice a move and scanned them a gap, and every pull scanned every write.  The request's validation and
// watermark order come from build_pool_layout, which did not change.
namespace old {

using plan::PoolSlotLayout;
using Iv = std::pair<uint64_t, uint64_t>;

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

bool overlaps(uint64_t lo, uint64_t hi, const PoolSlotLayout& s) { return lo < s.offset + s.bytes && s.offset < hi; }

std::vector<Iv> free_gaps(const std::vector<Iv>& occupied, uint64_t floor, uint64_t ceiling, uint64_t align) {
  std::vector<Iv> gaps;
  uint64_t cursor = align_up(floor, align);
  for (const auto& [lo, hi] : occupied) {
    if (hi <= cursor) continue;
    if (lo >= ceiling) break;
    if (lo > cursor) gaps.push_back({cursor, lo});
    cursor = align_up(hi, align);
    if (cursor >= ceiling) break;
  }
  if (cursor < ceiling) gaps.push_back({cursor, ceiling});
  return gaps;
}

PoolLayout refused(std::string why) {
  PoolLayout l;
  l.valid = false;
  l.error = std::move(why);
  return l;
}

// The request's packable ids in watermark order and its fixed objects into `out`; false (with `out` the refusal)
// when the request is refused.
bool entries_of(const ResourceManifest& m, const PoolLayoutRequest& req, PoolLayout* out, std::vector<int>* ids) {
  PoolLayout base = plan::build_pool_layout(m, req);
  if (!base.valid) {
    *out = std::move(base);
    return false;
  }
  out->fixed_objects = base.fixed_objects;
  for (const PoolSlotLayout& s : base.slots) ids->push_back(s.object_id);
  return true;
}

bool best_fit(const ResourceManifest& m, const std::vector<PoolSlotLayout>& kept, std::vector<Iv> gaps,
              std::vector<int> ids, uint64_t align, std::vector<PoolSlotLayout>* merged_out) {
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
    return ba != bb ? ba > bb : a < b;
  });
  std::vector<PoolSlotLayout> added;
  for (int id : ids) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    size_t best = gaps.size();
    uint64_t best_len = UINT64_MAX;
    for (size_t gi = 0; gi < gaps.size(); ++gi) {
      const uint64_t len = gaps[gi].second - gaps[gi].first;
      if (len >= bytes && len < best_len) {
        best = gi;
        best_len = len;
      }
    }
    if (best == gaps.size()) return false;
    const uint64_t off = gaps[best].first;
    added.push_back({id, off, bytes, false});
    const uint64_t next_lo = align_up(off + bytes, align);
    if (next_lo < gaps[best].second) {
      gaps[best].first = next_lo;
    } else {
      gaps.erase(gaps.begin() + ptrdiff_t(best));
    }
  }
  merged_out->clear();
  merged_out->insert(merged_out->end(), kept.begin(), kept.end());
  merged_out->insert(merged_out->end(), added.begin(), added.end());
  std::sort(merged_out->begin(), merged_out->end(),
            [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
  return true;
}

enum UpdatePath { kRebuilt, kEarly, kPlacedFirst, kHoleClosed, kTailSlid, kFellBack, kUpdatePaths };

PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* prev,
                              uint64_t ceiling_bytes, int* path) {
  *path = kRebuilt;
  if (!prev || !prev->valid || prev->slots.empty()) return plan::build_pool_layout(m, req);
  *path = kEarly;
  PoolLayout out;
  std::vector<int> entries;
  if (!entries_of(m, req, &out, &entries) || entries.empty()) return out;
  const uint64_t align = req.alignment;
  uint64_t packed_bytes = 0;
  for (int id : entries) packed_bytes += align_up(m.objects[size_t(id)].bytes, align);
  const uint64_t eff_ceiling = ceiling_bytes > 0 ? ceiling_bytes : std::max(prev->end_bytes, packed_bytes);
  if (eff_ceiling < packed_bytes) return plan::build_pool_layout(m, req);

  std::unordered_map<int, const PoolSlotLayout*> prev_by_id;
  for (const PoolSlotLayout& s : prev->slots) prev_by_id.emplace(s.object_id, &s);
  std::vector<PoolSlotLayout> kept;
  std::vector<int> incoming;
  for (int id : entries) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    const auto it = prev_by_id.find(id);
    if (it != prev_by_id.end() && it->second->bytes == bytes && (it->second->offset % align) == 0 &&
        it->second->offset + bytes <= eff_ceiling) {
      kept.push_back({id, it->second->offset, bytes, false});
    } else {
      incoming.push_back(id);
    }
  }
  const auto by_offset = [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; };
  std::sort(kept.begin(), kept.end(), by_offset);
  {
    std::vector<PoolSlotLayout> clean;
    uint64_t prev_end = 0;
    for (const PoolSlotLayout& s : kept) {
      if (s.offset >= prev_end) {
        clean.push_back(s);
        prev_end = s.offset + s.bytes;
      } else {
        incoming.push_back(s.object_id);
      }
    }
    kept.swap(clean);
  }
  auto try_place = [&](const std::vector<PoolSlotLayout>& cur_kept, std::vector<PoolSlotLayout>* merged_out) {
    std::vector<Iv> occ;
    for (const PoolSlotLayout& s : cur_kept) occ.push_back({s.offset, s.offset + s.bytes});
    return best_fit(m, cur_kept, free_gaps(occ, 0, eff_ceiling, align), incoming, align, merged_out);
  };
  auto finish = [&](std::vector<PoolSlotLayout> slots) {
    out.slots = std::move(slots);
    out.end_bytes = out.slots.empty() ? 0 : (out.slots.back().offset + out.slots.back().bytes);
    return out;
  };
  std::vector<PoolSlotLayout> merged;
  *path = kPlacedFirst;
  if (try_place(kept, &merged)) return finish(std::move(merged));
  {
    *path = kHoleClosed;
    std::vector<PoolSlotLayout> compacted = kept;
    for (size_t iter = 0; iter < compacted.size(); ++iter) {
      std::sort(compacted.begin(), compacted.end(), by_offset);
      std::vector<Iv> occ;
      for (const PoolSlotLayout& s : compacted) occ.push_back({s.offset, s.offset + s.bytes});
      const uint64_t cur_end = compacted.empty() ? 0 : (compacted.back().offset + compacted.back().bytes);
      bool moved_any = false;
      for (const auto& [g_lo, g_hi] : free_gaps(occ, 0, cur_end, align)) {
        const uint64_t g_len = g_hi - g_lo;
        for (size_t i = compacted.size(); i-- > 0;) {
          if (compacted[i].offset <= g_lo) break;
          const uint64_t sb = align_up(compacted[i].bytes, align);
          if (sb > 0 && sb <= g_len && (g_len % sb) == 0) {
            compacted[i].offset = g_lo;
            moved_any = true;
            break;
          }
        }
        if (moved_any) break;
      }
      if (!moved_any) break;
      std::sort(compacted.begin(), compacted.end(), by_offset);
      if (try_place(compacted, &merged)) return finish(std::move(merged));
    }
    kept.swap(compacted);
  }
  *path = kTailSlid;
  const size_t max_pops = std::min(kept.size() / 4, size_t(24));
  for (size_t pop = 0; pop < max_pops && !kept.empty(); ++pop) {
    incoming.push_back(kept.back().object_id);
    kept.pop_back();
    if (try_place(kept, &merged)) return finish(std::move(merged));
  }
  *path = kFellBack;
  return plan::build_pool_layout(m, req);
}

struct PrefillStats {
  int avoid_gap = 0, open_gap = 0, slid = 0, repacked = 0, refused = 0;
};

PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req,
                                        uint64_t arena_bytes, const PoolLayout* decode_layout, uint64_t ceiling_bytes,
                                        uint64_t hard_ceiling_bytes, PrefillStats* st) {
  PoolLayout out;
  std::vector<int> entries;
  if (!entries_of(m, req, &out, &entries) || entries.empty()) return out;
  const uint64_t align = req.alignment;
  const uint64_t floor = align_up(arena_bytes, align);
  const uint64_t eff_hard = hard_ceiling_bytes;
  const auto by_offset = [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; };
  std::vector<PoolSlotLayout> stationary;
  std::vector<int> displaced;
  for (int id : entries) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    if (decode_layout && decode_layout->valid) {
      if (const PoolSlotLayout* s = decode_layout->find(id);
          s && s->bytes == bytes && s->offset >= floor && (s->offset % align) == 0 &&
          (eff_hard == 0 || s->offset + bytes <= eff_hard)) {
        stationary.push_back({id, s->offset, bytes, s->dual_copy});
        continue;
      }
    }
    displaced.push_back(id);
  }
  std::sort(stationary.begin(), stationary.end(), by_offset);
  std::vector<PoolSlotLayout> placed = stationary;
  auto build_occ = [&](const std::vector<PoolSlotLayout>& cur, bool include_decode) {
    std::vector<Iv> occ;
    for (const PoolSlotLayout& s : cur) occ.push_back({s.offset, s.offset + s.bytes});
    if (include_decode && decode_layout && decode_layout->valid) {
      for (const PoolSlotLayout& s : decode_layout->slots) {
        if (s.offset + s.bytes > floor) occ.push_back({s.offset, s.offset + s.bytes});
      }
    }
    std::sort(occ.begin(), occ.end());
    std::vector<Iv> merged;
    for (const auto& iv : occ) {
      if (!merged.empty() && iv.first <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, iv.second);
      } else {
        merged.push_back(iv);
      }
    }
    return merged;
  };
  const uint64_t dec_end = (decode_layout && decode_layout->valid) ? decode_layout->end_bytes : 0;
  for (int id : displaced) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    uint64_t chosen = UINT64_MAX;
    if (dec_end > floor) {
      for (const auto& [lo, hi] : free_gaps(build_occ(placed, true), floor, dec_end, align)) {
        if (hi - lo >= bytes) {
          chosen = lo;
          ++st->avoid_gap;
          break;
        }
      }
    }
    if (chosen == UINT64_MAX) {
      ++st->open_gap;
      uint64_t cursor = floor;
      for (const auto& [lo, hi] : build_occ(placed, false)) {
        if (hi <= cursor) continue;
        if (cursor + bytes <= lo) break;
        cursor = align_up(hi, align);
      }
      chosen = cursor;
    }
    if (chosen + bytes < chosen) {
      ++st->refused;
      return refused("the prefill pool layout overflows 64-bit offsets");
    }
    placed.push_back({id, chosen, bytes, false});
  }
  std::sort(placed.begin(), placed.end(), by_offset);
  uint64_t end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);

  if (ceiling_bytes > 0 && end_b > ceiling_bytes) {
    auto try_fit_ceiling = [&](const std::vector<PoolSlotLayout>& kept_slots, const std::vector<int>& ids,
                               uint64_t ceil, std::vector<PoolSlotLayout>* merged_out) {
      return best_fit(m, kept_slots, free_gaps(build_occ(kept_slots, false), floor, ceil, align), ids, align,
                      merged_out);
    };
    auto try_slide_under = [&](uint64_t ceil, std::vector<PoolSlotLayout>* out_slots) -> bool {
      std::vector<int> to_fit;
      uint64_t front_need = 0;
      for (int id : displaced) {
        to_fit.push_back(id);
        front_need += align_up(m.objects[size_t(id)].bytes, align);
      }
      if (try_fit_ceiling(stationary, to_fit, ceil, out_slots)) return true;
      if (stationary.empty()) return false;
      constexpr uint64_t kLargeNonExpertBytes = uint64_t(4) << 20;
      constexpr uint64_t kLargeAnyBytes = uint64_t(16) << 20;
      size_t drop_n = 0;
      while (drop_n < stationary.size() && stationary[drop_n].offset < floor + front_need) {
        const int sid = stationary[drop_n].object_id;
        const ResourceObject& so = m.objects[size_t(sid)];
        const uint64_t sb = align_up(so.bytes, align);
        to_fit.push_back(sid);
        if (sb >= kLargeAnyBytes || (so.kind != ObjectKind::expert_group && sb >= kLargeNonExpertBytes)) {
          front_need += sb;
        }
        ++drop_n;
      }
      if (drop_n == 0) return false;
      std::vector<PoolSlotLayout> tail_kept(stationary.begin() + ptrdiff_t(drop_n), stationary.end());
      if (try_fit_ceiling(tail_kept, to_fit, ceil, out_slots)) return true;
      for (size_t extra = 0; extra < 32 && drop_n < stationary.size(); ++extra, ++drop_n) {
        to_fit.push_back(stationary[drop_n].object_id);
        tail_kept.assign(stationary.begin() + ptrdiff_t(drop_n + 1), stationary.end());
        if (try_fit_ceiling(tail_kept, to_fit, ceil, out_slots)) return true;
      }
      return false;
    };
    std::vector<uint64_t> cand_ceils;
    auto push_ceil = [&](uint64_t c) {
      if (eff_hard > 0 && c > eff_hard) c = eff_hard;
      if (c > 0 && (cand_ceils.empty() || c > cand_ceils.back())) cand_ceils.push_back(c);
    };
    push_ceil(ceiling_bytes);
    for (uint64_t pad : {uint64_t(4) << 20, uint64_t(16) << 20, uint64_t(64) << 20}) {
      if (ceiling_bytes <= UINT64_MAX - pad) push_ceil(ceiling_bytes + pad);
    }
    if (eff_hard > 0) push_ceil(eff_hard);
    std::vector<PoolSlotLayout> fitted;
    for (uint64_t cand : cand_ceils) {
      if (try_slide_under(cand, &fitted)) {
        ++st->slid;
        placed = std::move(fitted);
        end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);
        break;
      }
    }
  }
  if (eff_hard > 0 && end_b > eff_hard) {
    std::vector<PoolSlotLayout> dense;
    uint64_t cursor = floor;
    for (int id : entries) {
      const uint64_t bytes = m.objects[size_t(id)].bytes;
      const uint64_t off = align_up(cursor, align);
      if (off < cursor || off + bytes < off) return refused("the prefill pool layout overflows 64-bit offsets");
      dense.push_back({id, off, bytes, false});
      cursor = off + bytes;
    }
    if (cursor < end_b) {
      ++st->repacked;
      placed = std::move(dense);
      end_b = cursor;
    }
  }
  out.slots = std::move(placed);
  out.end_bytes = end_b;
  return out;
}

void compute_in_place_promotions(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls) {
  std::unordered_map<int, const PoolSlotLayout*> slot_of;
  for (const PoolSlotLayout& s : decode_layout.slots) slot_of.emplace(s.object_id, &s);
  for (StreamedPull& p : pulls) {
    p.promote_in_place = false;
    const auto it = slot_of.find(p.object_id);
    if (it == slot_of.end()) continue;
    const PoolSlotLayout& s = *it->second;
    if (p.arena_offset != s.offset || p.piece_offset != 0 || p.bytes < s.bytes) continue;
    bool overwritten = false;
    for (const StepArenaWrite& w : writes) {
      if (w.hi <= w.lo || !overlaps(w.lo, w.hi, s)) continue;
      if (w.step > p.step || (w.step == p.step && w.object_id != p.object_id)) {
        overwritten = true;
        break;
      }
    }
    p.promote_in_place = !overwritten;
  }
}

}  // namespace old

bool identical(const PoolLayout& a, const PoolLayout& b) {
  return a.valid == b.valid && a.error == b.error && a.dual_copy_boundary == b.dual_copy_boundary &&
         a.dual_copy_bytes == b.dual_copy_bytes && same_layout(a, b);
}

// The bytes of `l`'s slots that `prev` held at another offset (moved), 0 for none or no prev.
uint64_t moved_bytes(const PoolLayout* prev, const PoolLayout& l) {
  if (!prev) return 0;
  uint64_t b = 0;
  for (const auto& s : l.slots)
    if (const auto* p = prev->find(s.object_id); p && p->offset != s.offset) b += s.bytes;
  return b;
}

// Where the earlier algorithm moved kept slots (closing holes, sliding the tail, a fresh pack), the current one places
// the incoming objects by size first and keeps a prefix in place last: a layout of its own, valid, holding the same
// objects within the same extent, that moves no more bytes.
bool as_good(const ResourceManifest& m, const PoolLayout* prev, const PoolLayout& want, const PoolLayout& got,
             uint64_t ceiling, uint64_t align) {
  if (!want.valid || !got.valid || !plan::validate_pool_layout(m, got, align).empty()) return false;
  if (want.fixed_objects != got.fixed_objects || want.slots.size() != got.slots.size()) return false;
  std::vector<int> a, b;
  for (const auto& s : want.slots) a.push_back(s.object_id);
  for (const auto& s : got.slots) b.push_back(s.object_id);
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  // A zero ceiling is the previous end or the packed bytes, whichever is larger (update_pool_layout's).
  uint64_t top = ceiling;
  if (top == 0) {
    uint64_t packed = 0;
    for (const auto& s : want.slots) packed += (s.bytes + align - 1) & ~(align - 1);
    top = std::max(prev ? prev->end_bytes : 0, packed);
  }
  return a == b && got.end_bytes <= std::max(want.end_bytes, top) && moved_bytes(prev, got) <= moved_bytes(prev, want);
}

// The current update against the earlier one: the same layout where that one placed without moving a kept slot.
bool matches_earlier(const ResourceManifest& m, const PoolLayout* prev, int path, const PoolLayout& want,
                     const PoolLayout& got, uint64_t ceiling, uint64_t align) {
  if (path == old::kHoleClosed || path == old::kTailSlid || path == old::kFellBack)
    return as_good(m, prev, want, got, ceiling, align);
  return identical(want, got);
}

// Where the earlier prefill layout fell back to the dense repack from floor, the current one keeps a prefix of the
// decode slots in place first: a layout of its own, valid, holding the same objects within the hard ceiling (or the
// dense repack's end), that leaves no fewer of the decode slots' bytes where they were.
bool prefill_as_good(const ResourceManifest& m, const PoolLayout* dec, const PoolLayout& want, const PoolLayout& got,
                     uint64_t hard, uint64_t align) {
  if (!want.valid || !got.valid) return false;
  PoolLayout plain = got;  // slots in place keep their decode dual_copy, which no boundary of the prefill layout covers
  for (auto& s : plain.slots) s.dual_copy = false;
  plain.dual_copy_bytes = 0;
  if (!plan::validate_pool_layout(m, plain, align).empty()) return false;
  if (want.fixed_objects != got.fixed_objects || want.slots.size() != got.slots.size()) return false;
  std::vector<int> a, b;
  for (const auto& s : want.slots) a.push_back(s.object_id);
  for (const auto& s : got.slots) b.push_back(s.object_id);
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  auto stayed = [&](const PoolLayout& l) {
    if (!dec || !dec->valid) return uint64_t(0);
    const auto by_id = plan::slots_by_object(*dec, m.objects.size());
    uint64_t bytes = 0;
    for (const auto& s : l.slots)
      if (const auto* d = by_id[size_t(s.object_id)]; d && d->offset == s.offset && d->bytes == s.bytes) bytes += s.bytes;
    return bytes;
  };
  return a == b && got.end_bytes <= std::max(want.end_bytes, hard) && stayed(got) >= stayed(want);
}

struct Rng {
  std::mt19937_64 g;
  explicit Rng(uint64_t seed) : g(seed) {}
  uint64_t below(uint64_t n) { return n ? g() % n : 0; }
  bool chance(double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(g) < p; }
  template <class T>
  const T& pick(const std::vector<T>& v) {
    return v[size_t(below(v.size()))];
  }
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

// A small random model: layers of a dense object and expert groups of one to three sizes (aligned, a little under, or
// any), maybe a head, an embedding and a drafter, a few zero-byte objects and per-sequence state.
struct FuzzModel {
  ResourceManifest m;
  std::vector<int> packable;  // pool kinds, zero-byte ones included
  std::vector<int> fixed;     // per-sequence state
  uint64_t align = plan::kPoolSlotAlignment;
};

FuzzModel fuzz_model(Rng& r) {
  FuzzModel f;
  const uint64_t aligns[] = {256, 4096, 2 * kMiB};
  f.align = aligns[r.below(3)];
  auto size_near = [&](uint64_t units) {
    const uint64_t a = f.align;
    switch (r.below(3)) {
      case 0: return units * a;
      case 1: return units * a - r.below(a / 2 + 1);
      default: return units * a + r.below(2 * a);
    }
  };
  std::vector<uint64_t> expert_sizes;
  for (uint64_t k = 1 + r.below(3); k-- > 0;) expert_sizes.push_back(std::max<uint64_t>(1, size_near(1 + r.below(4))));
  auto pool = [&](const std::string& name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
                  uint32_t first = 0) {
    f.packable.push_back(add(f.m, name, kind, owner, index, r.chance(0.03) ? 0 : bytes, first));
  };
  if (r.chance(0.8)) pool("embed", ObjectKind::embed_weights, OwnerKind::model, 0, size_near(3 + r.below(12)));
  const int layers = 1 + int(r.below(6));
  for (int l = 0; l < layers; ++l) {
    if (r.chance(0.8)) pool("dense", ObjectKind::dense_weights, OwnerKind::layer, l, size_near(1 + r.below(5)));
    for (uint32_t e = 0, n = uint32_t(r.below(11)); e < n; ++e)
      pool("expert", ObjectKind::expert_group, OwnerKind::layer, l, r.pick(expert_sizes), 8 * e);
  }
  if (r.chance(0.2)) pool("shared", ObjectKind::dense_weights, OwnerKind::model, 0, size_near(1 + r.below(3)));
  if (r.chance(0.8)) pool("head", ObjectKind::head_weights, OwnerKind::model, 0, size_near(3 + r.below(12)));
  if (r.chance(0.5)) pool("drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, size_near(3 + r.below(16)));
  if (r.chance(0.5)) f.fixed.push_back(add(f.m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 4096, 0, true));
  if (r.chance(0.3))
    f.fixed.push_back(add(f.m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 0, true));
  return f;
}

// A random request over `f`: each pool object with probability `keep`, any fixed object, maybe heat and fixed_va.
PoolLayoutRequest fuzz_request(Rng& r, const FuzzModel& f, double keep) {
  PoolLayoutRequest req;
  req.alignment = f.align;
  for (int id : f.packable)
    if (r.chance(keep)) req.objects.push_back(id);
  for (int id : f.fixed)
    if (r.chance(0.5)) req.objects.push_back(id);
  std::shuffle(req.objects.begin(), req.objects.end(), r.g);
  const size_t n = f.m.objects.size();
  if (r.chance(0.3)) {
    req.heat.resize(n);
    for (double& h : req.heat) h = double(r.below(5));
  }
  if (r.chance(0.15)) {
    req.fixed_va.assign(n, 0);
    for (auto& v : req.fixed_va) v = r.chance(0.1) ? 1 : 0;
  }
  return req;
}

// A random decode layout: a fresh packing (maybe with evicted slots left as holes, maybe dual-copy tagged), or a
// hand-made one with unaligned, mis-sized, zero-byte, overlapping, repeated and foreign slots.
PoolLayout fuzz_decode(Rng& r, const FuzzModel& f) {
  PoolLayout l;
  if (r.chance(0.65)) {
    l = plan::build_pool_layout(f.m, fuzz_request(r, f, 0.7 + 0.3 * double(r.below(2))));
    if (!l.valid) return l;
    if (r.chance(0.5)) {
      std::vector<plan::PoolSlotLayout> keep;
      for (const auto& s : l.slots)
        if (!r.chance(0.2)) keep.push_back(s);
      l.slots.swap(keep);  // end_bytes stays: the pool keeps its size
    }
  } else {
    std::vector<int> ids = f.packable;
    std::shuffle(ids.begin(), ids.end(), r.g);
    uint64_t cursor = 0;
    for (int id : ids) {
      if (r.chance(0.2)) continue;
      if (r.chance(0.5)) cursor += r.chance(0.5) ? r.below(f.align) : f.align * r.below(3);
      if (r.chance(0.08)) cursor -= std::min(cursor, r.below(2 * f.align));
      const uint64_t offset = r.chance(0.7) ? align_up(cursor, f.align) : cursor;
      const uint64_t obj_bytes = f.m.objects[size_t(id)].bytes;
      const uint64_t bytes = r.chance(0.88) ? obj_bytes : (r.chance(0.5) ? 0 : obj_bytes + 1 + r.below(f.align));
      int oid = id;
      if (r.chance(0.03)) oid = int(f.m.objects.size() + r.below(4));
      if (r.chance(0.03) && !l.slots.empty()) oid = l.slots[size_t(r.below(l.slots.size()))].object_id;
      l.slots.push_back({oid, offset, bytes, r.chance(0.3)});
      cursor = offset + bytes;
    }
    l.end_bytes = cursor;
  }
  if (r.chance(0.2)) l.end_bytes += r.below(4 * f.align);
  if (r.chance(0.1)) l.end_bytes -= std::min(l.end_bytes, r.below(4 * f.align));
  if (r.chance(0.3)) {
    plan::tag_dual_copy(l, r.below(l.end_bytes + 1));
  }
  return l;
}

uint64_t packed_bytes(const FuzzModel& f, const PoolLayoutRequest& req) {
  uint64_t sum = 0;
  for (int id : req.objects) sum += align_up(f.m.objects[size_t(id)].bytes, f.align);
  return sum;
}

void differential_prefill_slots() {
  constexpr int kCases = 4000;
  old::PrefillStats st;
  int mismatches = 0, refused_cases = 0, no_decode = 0;
  for (int c = 0; c < kCases; ++c) {
    Rng r(0x5eed0000ull + uint64_t(c));
    const FuzzModel f = fuzz_model(r);
    const PoolLayout dec = fuzz_decode(r, f);
    const PoolLayout* decp = r.chance(0.05) ? nullptr : &dec;
    if (!decp || !dec.valid) ++no_decode;
    const PoolLayoutRequest req = fuzz_request(r, f, r.chance(0.2) ? 1.0 : 0.75);
    const uint64_t dec_end = dec.end_bytes;
    const uint64_t need = packed_bytes(f, req);
    uint64_t arena = 0;
    switch (r.below(4)) {
      case 0: arena = 0; break;
      case 1: arena = f.align * r.below(dec_end / f.align + 2); break;
      case 2: arena = r.below(dec_end + dec_end / 3 + 1); break;
      default: arena = r.below(dec_end / 4 + 1); break;
    }
    const uint64_t floor = align_up(arena, f.align);
    uint64_t ceiling = 0;
    switch (r.below(6)) {
      case 0: ceiling = 0; break;
      case 1: ceiling = dec_end; break;
      case 2: ceiling = dec_end + r.below(8 * f.align); break;
      case 3: ceiling = floor + need - std::min(need, r.below(need / 4 + 1)); break;  // tight or a sliver short
      case 4: ceiling = floor + need + r.below(3 * f.align); break;                    // a little slack
      default: ceiling = r.below(dec_end + need + 1); break;
    }
    uint64_t hard = 0;
    switch (r.below(4)) {
      case 0: hard = 0; break;
      case 1: hard = ceiling + r.below(70 * kMiB); break;
      case 2: hard = floor + need + r.below(2 * f.align); break;  // the dense repack fits
      default: hard = r.below(ceiling + need + 1); break;
    }
    const int repacked_before = st.repacked;
    const PoolLayout want = old::build_prefill_resident_slots(f.m, req, arena, decp, ceiling, hard, &st);
    const PoolLayout got = plan::build_prefill_resident_slots(f.m, req, arena, decp, ceiling, hard);
    if (!want.valid) ++refused_cases;
    const bool same = st.repacked > repacked_before ? prefill_as_good(f.m, decp, want, got, hard, f.align)
                                                    : identical(want, got);
    if (!same) {
      if (++mismatches <= 3) std::printf("prefill case %d differs from the earlier algorithm\n", c);
    }
  }
  std::printf("prefill slots: %d cases, %d avoid-gap and %d open-gap placements, %d slides, %d dense repacks, "
              "%d refusals, %d without a decode layout\n",
              kCases, st.avoid_gap, st.open_gap, st.slid, st.repacked, refused_cases, no_decode);
  check(mismatches == 0,
        "build_prefill_resident_slots gives the earlier layout on every random case it did not repack, and one as good "
        "(valid, the same objects within the hard ceiling, no fewer decode bytes in place) on the rest");
  check(st.avoid_gap > 1000 && st.open_gap > 1000 && st.slid > 50 && st.repacked > 50,
        "the random cases reach avoid gaps, open gaps, slides and dense repacks");
}

void differential_update() {
  constexpr int kCases = 4000;
  int paths[old::kUpdatePaths] = {};
  int mismatches = 0;
  for (int c = 0; c < kCases; ++c) {
    Rng r(0xc0de0000ull + uint64_t(c));
    const FuzzModel f = fuzz_model(r);
    PoolLayout prev;
    const PoolLayout* prevp = &prev;
    switch (r.below(10)) {
      case 0: prevp = nullptr; break;
      case 1: prev = fuzz_decode(r, f); break;  // hand-made or holed
      case 2: {                                 // a chain of updates
        prev = plan::build_pool_layout(f.m, fuzz_request(r, f, 0.6));
        for (int k = 0; k < 3 && prev.valid; ++k) {
          const PoolLayoutRequest step = fuzz_request(r, f, 0.6);
          prev = plan::update_pool_layout(f.m, step, &prev, r.chance(0.5) ? 0 : align_up(prev.end_bytes, f.align));
        }
        break;
      }
      default: prev = plan::build_pool_layout(f.m, fuzz_request(r, f, 0.5 + 0.1 * double(r.below(5)))); break;
    }
    // The next request keeps most of prev's objects and swaps some for others (often of another size).
    PoolLayoutRequest req;
    req.alignment = f.align;
    std::vector<uint8_t> in(f.m.objects.size(), 0);
    for (const auto& s : prev.slots)
      if (s.object_id >= 0 && size_t(s.object_id) < in.size()) in[size_t(s.object_id)] = 1;
    const double drop = 0.3 * double(r.below(4)) / 3.0, take = 0.3 * double(r.below(4)) / 3.0;
    for (int id : f.packable)
      if (in[size_t(id)] ? !r.chance(drop) : r.chance(take)) req.objects.push_back(id);
    for (int id : f.fixed)
      if (r.chance(0.5)) req.objects.push_back(id);
    std::shuffle(req.objects.begin(), req.objects.end(), r.g);
    if (r.chance(0.2)) {
      req.heat.resize(f.m.objects.size());
      for (double& h : req.heat) h = double(r.below(5));
    }
    const uint64_t need = packed_bytes(f, req);
    uint64_t ceiling = 0;
    switch (r.below(6)) {
      case 0: ceiling = 0; break;
      case 1: ceiling = align_up(prev.end_bytes, f.align); break;
      case 2: ceiling = align_up(prev.end_bytes, 2 * kMiB); break;
      case 3: ceiling = std::max(prev.end_bytes, need) + r.below(3 * f.align); break;
      case 4: ceiling = need - std::min(need, r.below(2 * f.align)); break;  // under the packed sum: a fresh build
      default: ceiling = need + r.below(need / 8 + 1); break;
    }
    int path = 0;
    const PoolLayout want = old::update_pool_layout(f.m, req, prevp, ceiling, &path);
    const PoolLayout got = plan::update_pool_layout(f.m, req, prevp, ceiling);
    ++paths[path];
    if (!matches_earlier(f.m, prevp, path, want, got, ceiling, f.align)) {
      if (++mismatches <= 3) std::printf("update case %d (path %d) differs from the earlier algorithm\n", c, path);
    }
  }
  // Cross-size expert swaps under a tight ceiling (the cases that close holes, often over many moves): experts of two
  // to four sizes, scattered ones given up, others (often larger) taken in, now and then a dense or head weight too.
  constexpr int kSwaps = 3000;
  for (int c = 0; c < kSwaps; ++c) {
    Rng r(0x5a1b0000ull + uint64_t(c));
    const uint64_t aligns[] = {256, 4096, 2 * kMiB};
    const uint64_t align = aligns[r.below(3)];
    ResourceManifest m;
    std::vector<uint64_t> sizes;
    for (uint64_t k = 2 + r.below(3); k-- > 0;)
      sizes.push_back(align * (1 + r.below(6)) - (r.chance(0.5) ? r.below(align / 2 + 1) : 0));
    std::vector<int> ids;
    const int layers = 2 + int(r.below(8));
    for (int l = 0; l < layers; ++l) {
      const uint64_t layer_size = r.pick(sizes);
      for (uint32_t e = 0, n = 4 + uint32_t(r.below(20)); e < n; ++e) {
        const uint64_t bytes = r.chance(0.8) ? layer_size : r.pick(sizes);
        ids.push_back(add(m, "e", ObjectKind::expert_group, OwnerKind::layer, l, bytes, 8 * e));
      }
      if (r.chance(0.3)) {
        const uint64_t bytes = align * (1 + r.below(4)) + r.below(align);
        ids.push_back(add(m, "d", ObjectKind::dense_weights, OwnerKind::layer, l, bytes));
      }
    }
    if (r.chance(0.3))
      ids.push_back(add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, align * (2 + r.below(8))));
    PoolLayoutRequest first;
    first.alignment = align;
    std::vector<uint8_t> in(m.objects.size(), 0);
    for (int id : ids)
      if (r.chance(0.7)) {
        first.objects.push_back(id);
        in[size_t(id)] = 1;
      }
    const PoolLayout prev = plan::build_pool_layout(m, first);
    PoolLayoutRequest req;
    req.alignment = align;
    const double drop = 0.05 + 0.25 * double(r.below(5)) / 4.0, take = 0.05 + 0.5 * double(r.below(5)) / 4.0;
    for (int id : ids)
      if (in[size_t(id)] ? !r.chance(drop) : r.chance(take)) req.objects.push_back(id);
    // The mapped pool (or the request's aligned bytes when it outgrows it), or the request's bytes alone: a pool
    // shrunk to what it holds.
    uint64_t need = 0;
    for (int id : req.objects) need += align_up(m.objects[size_t(id)].bytes, align);
    const uint64_t gran = r.chance(0.5) ? align : 2 * kMiB;
    const uint64_t slack = r.chance(0.5) ? r.below(2 * align) : 0;
    const uint64_t ceiling = r.chance(0.5) ? need + slack : std::max(align_up(prev.end_bytes, gran), need + slack);
    int path = 0;
    const PoolLayout want = old::update_pool_layout(m, req, &prev, ceiling, &path);
    const PoolLayout got = plan::update_pool_layout(m, req, &prev, ceiling);
    ++paths[path];
    if (!matches_earlier(m, &prev, path, want, got, ceiling, align)) {
      if (++mismatches <= 3) std::printf("swap case %d (path %d) differs from the earlier algorithm\n", c, path);
    }
  }
  std::printf("update: %d cases: %d fresh builds, %d early returns, %d first placements, %d hole closings, %d tail "
              "slides, %d fallbacks\n",
              kCases + kSwaps, paths[old::kRebuilt], paths[old::kEarly], paths[old::kPlacedFirst],
              paths[old::kHoleClosed], paths[old::kTailSlid], paths[old::kFellBack]);
  check(mismatches == 0,
        "update_pool_layout gives the earlier layout on every random case it placed without moves, and one as good "
        "(valid, the same objects and extent, no more bytes moved) on the rest");
  check(paths[old::kPlacedFirst] > 500 && paths[old::kHoleClosed] > 300 && paths[old::kTailSlid] > 50 &&
            paths[old::kFellBack] > 50,
        "the random cases reach first placements, hole closings, tail slides and fallbacks");
}

// Random writes and pulls over a layout: steps from -3 up, writes cut across slot edges, empty ones, pulls on and off
// their slots.
void fuzz_pass(Rng& r, const PoolLayout& l, int nwrites, int npulls, std::vector<StepArenaWrite>* writes,
               std::vector<StreamedPull>* pulls) {
  const uint64_t span = l.end_bytes + 1;
  for (int i = 0; i < nwrites; ++i) {
    StepArenaWrite w;
    w.step = int(r.below(12)) - 3;
    if (!l.slots.empty() && r.chance(0.8)) {
      const auto& s = l.slots[size_t(r.below(l.slots.size()))];
      w.lo = s.offset + r.below(s.bytes + 1) - std::min(s.offset, r.chance(0.3) ? r.below(4096) : 0);
    } else {
      w.lo = r.below(span);
    }
    w.hi = r.chance(0.07) ? w.lo - std::min(w.lo, r.below(64))
                          : w.lo + 1 + r.below(r.chance(0.5) ? 4096 : span / 4 + 1);
    w.object_id = r.chance(0.3) ? -1 : (!l.slots.empty() ? l.slots[size_t(r.below(l.slots.size()))].object_id : 3);
    writes->push_back(w);
  }
  for (int i = 0; i < npulls; ++i) {
    StreamedPull p;
    p.step = int(r.below(12)) - 3;
    p.promote_in_place = r.chance(0.5);
    if (l.slots.empty() || r.chance(0.05)) {
      p.object_id = 77 + int(r.below(5));
      p.bytes = 1 + r.below(4096);
    } else {
      const auto& s = l.slots[size_t(r.below(l.slots.size()))];
      p.object_id = s.object_id;
      p.arena_offset = r.chance(0.85) ? s.offset : s.offset + 1 + r.below(512);
      p.piece_offset = r.chance(0.85) ? 0 : 1 + r.below(512);
      p.bytes = r.chance(0.8) ? s.bytes + (r.chance(0.3) ? r.below(512) : 0) : s.bytes - std::min(s.bytes, uint64_t(1));
    }
    if (r.chance(0.3)) writes->push_back({p.step, p.arena_offset, p.arena_offset + p.bytes, p.object_id});
    pulls->push_back(p);
  }
  std::shuffle(writes->begin(), writes->end(), r.g);
}

void differential_promotions() {
  constexpr int kCases = 4000;
  int mismatches = 0, promoted = 0, refused = 0;
  for (int c = 0; c < kCases; ++c) {
    Rng r(0xf00d0000ull + uint64_t(c));
    const FuzzModel f = fuzz_model(r);
    PoolLayout l = fuzz_decode(r, f);
    if (r.chance(0.1)) std::shuffle(l.slots.begin(), l.slots.end(), r.g);  // not ascending
    std::vector<StepArenaWrite> writes;
    std::vector<StreamedPull> want;
    fuzz_pass(r, l, int(r.below(40)), int(r.below(30)), &writes, &want);
    std::vector<StreamedPull> got = want;
    old::compute_in_place_promotions(l, writes, want);
    plan::compute_in_place_promotions(l, writes, got);
    bool same = true;
    for (size_t i = 0; i < want.size(); ++i) {
      same = same && want[i].promote_in_place == got[i].promote_in_place;
      if (want[i].promote_in_place) {
        ++promoted;
      } else if (const auto* s = l.find(want[i].object_id);
                 s && want[i].arena_offset == s->offset && want[i].piece_offset == 0 && want[i].bytes >= s->bytes) {
        ++refused;  // matched its slot but a write overwrote it
      }
    }
    if (!same && ++mismatches <= 3) std::printf("promotion case %d differs from the earlier algorithm\n", c);
  }
  std::printf("promotions: %d cases, %d pulls promoted, %d on their slot but overwritten\n", kCases, promoted, refused);
  check(mismatches == 0, "compute_in_place_promotions gives the earlier flags on every random case");
  check(promoted > 1000 && refused > 1000, "the random cases promote pulls and reject overwritten ones");
}

// A 40-layer x 256-expert MoE pool: experts of two sizes (even and odd layers), 170 hot experts a layer resident
// (~6,840 decode slots) with 2% of them since evicted (holes), a prefill arena over the pool's low ~1.5 GiB, a request
// that swaps 10 experts a layer, and a pass of 5,000 writes and 5,000 pulls.  Prints the earlier and the new times.
template <class F>
double best_ms(int runs, F&& f) {
  double best = 1e300;
  for (int i = 0; i < runs; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}

void moe_scale() {
  Rng r(40256);
  ResourceManifest m;
  std::vector<int> experts[40];
  std::vector<int> base;
  base.push_back(add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 300 * kMiB + 17));
  base.push_back(add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 300 * kMiB));
  base.push_back(add(m, "drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 480 * kMiB + 4096));
  for (int l = 0; l < 40; ++l) {
    base.push_back(
        add(m, "dense", ObjectKind::dense_weights, OwnerKind::layer, l, 18 * kMiB + uint64_t(l) * 4096 + 123));
    for (uint32_t e = 0; e < 256; ++e)
      experts[l].push_back(add(m, "e", ObjectKind::expert_group, OwnerKind::layer, l,
                               l % 2 ? 2494464 : 1662976, e));
    std::shuffle(experts[l].begin(), experts[l].end(), r.g);  // the first 170 are hot
  }
  const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 512 * kMiB, 0, true);
  PoolLayoutRequest dreq;
  dreq.objects = base;
  dreq.objects.push_back(kv);
  dreq.heat.assign(m.objects.size(), 0.0);
  for (int l = 0; l < 40; ++l) {
    for (size_t i = 0; i < 170; ++i) dreq.objects.push_back(experts[l][i]);
    for (size_t i = 0; i < 256; ++i) dreq.heat[size_t(experts[l][i])] = double(256 - i);
  }
  PoolLayout dec = plan::build_pool_layout(m, dreq);
  {
    std::vector<plan::PoolSlotLayout> keep;
    for (const auto& s : dec.slots)
      if (m.objects[size_t(s.object_id)].kind != ObjectKind::expert_group || !r.chance(0.02)) keep.push_back(s);
    dec.slots.swap(keep);
  }
  plan::tag_dual_copy(dec, 2ull << 30);
  check(dec.valid && plan::validate_pool_layout(m, dec).empty() && dec.slots.size() > 6500,
        "the 40-layer x 256-expert decode layout is valid");

  // Prefill: the decode's objects, 10 experts a layer swapped for colder ones.
  PoolLayoutRequest preq;
  preq.objects = base;
  preq.objects.push_back(kv);
  preq.heat = dreq.heat;
  for (int l = 0; l < 40; ++l) {
    for (size_t i = 10; i < 180; ++i) preq.objects.push_back(experts[l][i]);
  }
  // A prefill keeping 130 of the 170 a layer: its large displaced weights end past the decode end without a slide.
  PoolLayoutRequest small = preq;
  small.objects = base;
  small.objects.push_back(kv);
  for (int l = 0; l < 40; ++l) {
    for (size_t i = 10; i < 140; ++i) small.objects.push_back(experts[l][i]);
  }
  const uint64_t arena = 1536 * kMiB + 4096 + 5;
  struct Shape {
    const char* name;
    const PoolLayoutRequest* req;
    uint64_t ceiling, hard;
  };
  const Shape shapes[] = {{"no ceiling", &preq, 0, 0},
                          {"soft ceiling = decode end", &preq, dec.end_bytes, dec.end_bytes + 256 * kMiB},
                          {"tight hard ceiling", &preq, dec.end_bytes, dec.end_bytes},
                          {"130 a layer, no ceiling", &small, 0, 0},
                          {"130 a layer, soft ceiling", &small, dec.end_bytes, dec.end_bytes + 256 * kMiB}};
  for (const Shape& sh : shapes) {
    old::PrefillStats st;
    PoolLayout want, got;
    const double t_old = best_ms(
        1, [&] { want = old::build_prefill_resident_slots(m, *sh.req, arena, &dec, sh.ceiling, sh.hard, &st); });
    const double t_new =
        best_ms(5, [&] { got = plan::build_prefill_resident_slots(m, *sh.req, arena, &dec, sh.ceiling, sh.hard); });
    const auto dec_slot = plan::slots_by_object(dec, m.objects.size());
    size_t displaced = 0;
    for (const auto& s : got.slots)
      if (const auto* d = dec_slot[size_t(s.object_id)]; !d || d->offset != s.offset) ++displaced;
    std::printf("build_prefill_resident_slots (%s): %zu slots, %zu moved or new (%d slid, %d repacked): %.2f ms -> "
                "%.3f ms (%.0fx)\n",
                sh.name, got.slots.size(), displaced, st.slid, st.repacked, t_old, t_new,
                t_old / std::max(t_new, 1e-6));
    check(got.valid && (st.repacked > 0 ? prefill_as_good(m, &dec, want, got, sh.hard, plan::kPoolSlotAlignment)
                                         : identical(want, got)),
          std::string("the MoE-scale prefill layout matches the earlier one, or keeps no less in place (") + sh.name +
              ")");
  }

  // Decode updates within the mapped pool: small (even-layer) experts out, large (odd-layer) ones in.
  const PoolLayout prev = plan::build_pool_layout(m, dreq);
  int update_paths[old::kUpdatePaths] = {};
  // (odd-layer experts taken in, even-layer experts given up every `stride`th, so scattered single holes)
  for (const auto& [odd_hot, stride] : {std::pair<size_t, size_t>{175, 12}, {180, 8}, {185, 6}}) {
    PoolLayoutRequest ureq;
    ureq.objects = base;
    ureq.objects.push_back(kv);
    for (int l = 0; l < 40; ++l) {
      for (size_t i = 0; i < (l % 2 ? odd_hot : 170); ++i)
        if (l % 2 || i % stride != 3) ureq.objects.push_back(experts[l][i]);
    }
    const uint64_t ceil = align_up(prev.end_bytes, 2 * kMiB);
    int path = 0;
    PoolLayout want, got;
    const double t_old = best_ms(1, [&] { want = old::update_pool_layout(m, ureq, &prev, ceil, &path); });
    const double t_new = best_ms(5, [&] { got = plan::update_pool_layout(m, ureq, &prev, ceil); });
    ++update_paths[path];
    std::printf("update_pool_layout (odd layers %zu hot, even layers 1 in %zu out: path %d, %zu slots): %.2f ms -> "
                "%.3f ms (%.0fx)\n",
                odd_hot, stride, path, got.slots.size(), t_old, t_new, t_old / std::max(t_new, 1e-6));
    check(matches_earlier(m, &prev, path, want, got, ceil, dreq.alignment),
          "the MoE-scale decode update matches the earlier one, or moves no more");
  }
  check(update_paths[old::kHoleClosed] > 0, "a MoE-scale decode update closes holes");

  // A final pass's in-place promotions: 5,000 writes and 5,000 pulls over the decode pool.
  std::vector<StepArenaWrite> writes;
  std::vector<StreamedPull> pulls;
  for (int i = 0; i < 5000; ++i) {
    const auto& s = dec.slots[size_t(r.below(dec.slots.size()))];
    pulls.push_back({s.object_id, int(r.below(84)), s.offset, 0, s.bytes, false});
    const uint64_t lo = r.below(dec.end_bytes);
    writes.push_back({int(r.below(84)), lo, lo + 1 + r.below(8 * kMiB), r.chance(0.5) ? -1 : s.object_id});
  }
  std::vector<StreamedPull> want = pulls, got = pulls;
  const double t_old = best_ms(1, [&] { old::compute_in_place_promotions(dec, writes, want); });
  const double t_new = best_ms(5, [&] { plan::compute_in_place_promotions(dec, writes, got); });
  bool same = true;
  int promoted = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    same = same && want[i].promote_in_place == got[i].promote_in_place;
    promoted += got[i].promote_in_place ? 1 : 0;
  }
  std::printf("compute_in_place_promotions (%zu writes, %zu pulls, %d promoted): %.2f ms -> %.3f ms (%.0fx)\n",
              writes.size(), pulls.size(), promoted, t_old, t_new, t_old / std::max(t_new, 1e-6));
  check(same && promoted > 0 && promoted < 5000, "the MoE-scale promotions match the earlier ones");
}

}  // namespace

// An expert swap on a full pool whose sizes do not match the holes one for one: two 3-unit experts leave a 6-unit
// hole, two 4-unit ones an 8-unit hole, and two of each come in.  Largest-first best fit puts a 4 in the 6 and strands
// a 3; filled by size (two 3s in the 6, two 4s in the 8) nothing that stays moves.  Then a swap whose incoming object
// no hole holds: with room past the ceiling (the hard ceiling) it goes to the tail, again moving nothing.
void swap_fills_holes_by_size() {
  constexpr uint64_t u = 64 * 1024;  // one unit
  ResourceManifest m;
  auto expert = [&](const char* name, int layer, uint64_t units) {
    return add(m, name, ObjectKind::expert_group, OwnerKind::layer, layer, units * u);
  };
  const int x1 = expert("x1", 0, 4), s1 = expert("s1", 1, 3), s2 = expert("s2", 1, 3), x2 = expert("x2", 0, 4);
  const int l1 = expert("l1", 0, 4), l2 = expert("l2", 0, 4), x3 = expert("x3", 0, 4);
  const int n1 = expert("n1", 0, 4), n2 = expert("n2", 0, 4), n3 = expert("n3", 1, 3), n4 = expert("n4", 1, 3);
  PoolLayout prev;
  uint64_t at = 0;
  for (int id : {x1, s1, s2, x2, l1, l2, x3}) {
    prev.slots.push_back({id, at, m.objects[size_t(id)].bytes, false});
    at += m.objects[size_t(id)].bytes;
  }
  prev.end_bytes = at;
  PoolLayoutRequest req;
  req.objects = {x1, x2, x3, n1, n2, n3, n4};
  const PoolLayout got = plan::update_pool_layout(m, req, &prev, prev.end_bytes);
  check(got.valid && plan::validate_pool_layout(m, got).empty() && got.slots.size() == 7,
        "a size-mismatched swap on a full pool lays out every object");
  check(moved_bytes(&prev, got) == 0 && got.end_bytes <= prev.end_bytes,
        "filled by size, the swap moves no slot that stays and stays inside the pool");
  check(got.find(n3) && got.find(n4) && got.find(n3)->offset >= 4 * u && got.find(n4)->offset < 10 * u &&
            got.find(n1)->offset >= 14 * u && got.find(n2)->offset < 22 * u,
        "the 3-unit experts take the 6-unit hole and the 4-unit ones the 8-unit hole");

  // x2 (4 units) out, a 5-unit expert in: no hole holds it.
  const int big = expert("big", 2, 5);
  PoolLayoutRequest req2;
  req2.objects = {x1, x3, n1, n2, n3, n4, big};
  const uint64_t ceiling = got.end_bytes + u;  // the packed bytes: one unit more than before
  const PoolLayout tight = plan::update_pool_layout(m, req2, &got, ceiling);
  const PoolLayout room = plan::update_pool_layout(m, req2, &got, ceiling, ceiling + 8 * u);
  check(tight.valid && plan::validate_pool_layout(m, tight).empty() && tight.end_bytes <= ceiling,
        "without room past the ceiling the swap still lays out every object");
  check(room.valid && plan::validate_pool_layout(m, room).empty() && moved_bytes(&got, room) == 0 &&
            room.find(big) && room.find(big)->offset >= got.end_bytes && room.end_bytes > ceiling &&
            room.end_bytes <= ceiling + 8 * u,
        "with room past the ceiling the object no hole holds goes to the tail and nothing moves");
}

// A long prompt on a full pool whose decode layout has holes no object fits (a 2-unit hole after every 3-unit expert,
// beside 4-unit ones): the arena displaces the lowest 40 groups, which no hole holds and which pass the hard ceiling
// appended at the top.  The bounded slide cannot close that many holes, and the earlier layout packed every object
// again from floor, moving them all; now a prefix of the decode slots stays in place and the rest packs above it.
void prefill_keeps_prefix_past_hard_ceiling() {
  constexpr uint64_t u = 64 * 1024;  // one unit
  constexpr int kGroups = 300, kDisplacedGroups = 40;
  ResourceManifest m;
  PoolLayout dec;
  PoolLayoutRequest req;
  for (int g = 0; g < kGroups; ++g) {
    const uint64_t at = uint64_t(g) * 13 * u;
    const int a = add(m, "a" + std::to_string(g), ObjectKind::expert_group, OwnerKind::layer, 0, 3 * u, uint32_t(g));
    const int b = add(m, "b" + std::to_string(g), ObjectKind::expert_group, OwnerKind::layer, 1, 4 * u, uint32_t(g));
    const int c = add(m, "c" + std::to_string(g), ObjectKind::expert_group, OwnerKind::layer, 2, 4 * u, uint32_t(g));
    dec.slots.push_back({a, at, 3 * u, false});
    dec.slots.push_back({b, at + 5 * u, 4 * u, false});
    dec.slots.push_back({c, at + 9 * u, 4 * u, false});
    for (int id : {a, b, c}) req.objects.push_back(id);
  }
  dec.end_bytes = uint64_t(kGroups) * 13 * u;
  const uint64_t arena = uint64_t(kDisplacedGroups) * 13 * u;
  const uint64_t dense_end = arena + uint64_t(kGroups) * 11 * u;
  const uint64_t hard = dense_end + 200 * u;  // a prefix of 100 groups keeps its 2-unit holes
  old::PrefillStats st;
  const PoolLayout want = old::build_prefill_resident_slots(m, req, arena, &dec, dec.end_bytes, hard, &st);
  const PoolLayout got = plan::build_prefill_resident_slots(m, req, arena, &dec, dec.end_bytes, hard);
  check(st.repacked == 1 && want.valid && want.end_bytes == dense_end,
        "the earlier prefill layout packs every object again from floor");
  check(got.valid && plan::validate_pool_layout(m, got).empty() && got.slots.size() == req.objects.size() &&
            got.end_bytes <= hard,
        "the prefill layout past the hard ceiling holds every object within it");
  const auto by_id = plan::slots_by_object(dec, m.objects.size());
  uint64_t stayed = 0;
  for (const auto& sl : got.slots)
    if (const auto* d = by_id[size_t(sl.object_id)]; d && d->offset == sl.offset) stayed += sl.bytes;
  check(stayed >= 100 * 11 * u, "it keeps the 100 groups above floor that fit in place instead of moving every slot");
  check(prefill_as_good(m, &dec, want, got, hard, plan::kPoolSlotAlignment), "it is as good as the dense repack");
}

// The room past the packed bytes: one of each routed layer's largest experts, each at the slot alignment.
void fragment_room() {
  check(plan::decode_pool_fragment_bytes({}) == 0, "a model without routed layers gets no room past its pool");
  const uint64_t a = plan::kPoolSlotAlignment;
  check(plan::decode_pool_fragment_bytes({3 * a, 2 * a + 1, a - 7}) == 3 * a + 3 * a + a,
        "the room is each routed layer's largest expert, at the slot alignment");
}

int main() {
  reverse_layer_order();
  fragment_room();
  prefill_keeps_prefix_past_hard_ceiling();
  heat_orders_experts();
  refusals();
  dual_copy_watermark();
  clobbers();
  promotions();
  incremental_update_and_prefill_slots();
  differential_prefill_slots();
  differential_update();
  differential_promotions();
  moe_scale();
  swap_fills_holes_by_size();
  return test::finish("pool_layout_test");
}
