// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::build_pool_layout and its watermark helpers (core/plan/pool_layout.h) on synthetic manifests: the
// reverse-layer order, Strategy A's dual-copy tags at several boundaries, a prefill pass's clobber list, which
// final-pass pulls the next decode adopts in place, and whether a prefill arena leaves the decode's slots in place.
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "tests/common/check.h"
#include "tests/common/pool_slot.h"

using namespace flyx;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using plan::PoolLayout;
using plan::PoolLayoutRequest;
using plan::StepArenaWrite;
using plan::StreamedPull;
using test::check;
using test::slot_of;

namespace {

constexpr uint64_t kMiB = 1ull << 20;

std::string validate_pool_layout(const ResourceManifest& m, const PoolLayout& layout,
                                 uint64_t alignment = plan::kPoolSlotAlignment) {
  if (!layout.valid) return "the layout was refused: " + layout.error;
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) return "alignment is not a power of two";
  std::vector<uint8_t> seen(m.objects.size(), 0);
  uint64_t prev_end = 0, dual_bytes = 0;
  for (size_t i = 0; i < layout.slots.size(); ++i) {
    const plan::PoolSlotLayout& s = layout.slots[i];
    const std::string at = "slot " + std::to_string(i);
    if (s.object_id < 0 || size_t(s.object_id) >= m.objects.size()) return at + " names no manifest object";
    if (seen[size_t(s.object_id)]++) return at + " repeats object " + std::to_string(s.object_id);
    const ResourceObject& o = m.objects[size_t(s.object_id)];
    if (is_kv_or_state_kind(o.kind)) return at + " packs persistent state '" + o.name + "' that keeps a fixed VA";
    if (!is_weight_object_kind(o.kind)) return at + " packs '" + o.name + "', not a decode pool kind";
    if (s.bytes != o.bytes || s.bytes == 0) return at + " bytes differ from object '" + o.name + "'";
    if (s.offset % alignment != 0) return at + " is not aligned";
    if (s.offset < prev_end) return at + " overlaps or precedes the slot before it";
    if (s.dual_copy) {
      if (s.offset + s.bytes > layout.dual_copy_boundary) return at + " is dual_copy above the boundary";
      dual_bytes += s.bytes;
    }
    prev_end = s.offset + s.bytes;
  }
  if (prev_end != layout.end_bytes) return "end_bytes is not the last slot's end";
  if (dual_bytes != layout.dual_copy_bytes) return "dual_copy_bytes is not the sum of dual_copy slots";
  for (int id : layout.fixed_objects) {
    if (id < 0 || size_t(id) >= m.objects.size()) return "a fixed object names no manifest object";
    if (seen[size_t(id)]) return "object " + std::to_string(id) + " is both fixed and packed";
  }
  return {};
}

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
  check(l.valid && validate_pool_layout(x.m, l).empty(), "the 40-layer layout is valid");
  if (!l.valid) return;
  auto off = [&](int id) {
    const auto* s = slot_of(l, id);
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
  check(slot_of(l, x.kv) == nullptr && slot_of(l, x.kv_draft) == nullptr && slot_of(l, x.state) == nullptr &&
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
  check(lf.valid && slot_of(lf, x.dense[5]) == nullptr &&
            std::find(lf.fixed_objects.begin(), lf.fixed_objects.end(), x.dense[5]) != lf.fixed_objects.end() &&
            validate_pool_layout(x.m, lf).empty(),
        "a fixed_va (session-resident) dense weight is left out of the pool");

  // A hand-built layout that packs persistent state fails validation.
  PoolLayout bad = l;
  bad.slots.push_back({x.kv, bad.end_bytes + 256 - bad.end_bytes % 256, 4096, false});
  bad.end_bytes = bad.slots.back().offset + 4096;
  check(!validate_pool_layout(x.m, bad).empty(), "validation refuses persistent state packed into the pool");
  PoolLayout misaligned = l;
  misaligned.slots[1].offset += 8;
  check(!validate_pool_layout(x.m, misaligned).empty(), "validation refuses a misaligned slot");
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
  check(z.valid && z.slots.size() == 1 && slot_of(z, zero) == nullptr, "a zero-byte object gets no slot");
}

void dual_copy_tags() {
  const ResourceManifest m = ten_slots();
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  const PoolLayout base = plan::build_pool_layout(m, req);
  check(base.valid && base.end_bytes == 10 * kMiB && slot_object(base, 0) == 0, "ten 1 MiB slots, L9 at offset 0");
  const struct {
    uint64_t boundary, dual_slots;
  } cases[] = {{2 * kMiB + kMiB / 2, 2}, {6 * kMiB, 6}, {64ull << 30, 10}, {0, 0}};
  for (const auto& c : cases) {
    const std::string tag = "boundary " + std::to_string(c.boundary) + ": ";
    PoolLayout l = base;
    plan::tag_dual_copy(l, c.boundary);
    uint64_t dual = 0;
    bool prefix = true;  // dual-copy slots form the low prefix of the pool
    for (size_t i = 0; i < l.slots.size(); ++i) {
      if (l.slots[i].dual_copy) ++dual;
      prefix = prefix && l.slots[i].dual_copy == (i < c.dual_slots);
    }
    check(dual == c.dual_slots && prefix && l.dual_copy_boundary == c.boundary,
          tag + "the slots wholly below it are dual-copy, the rest single-copy");
    check(l.dual_copy_bytes == c.dual_slots * kMiB && l.dual_copy_bytes <= c.boundary,
          tag + "the host mirrors stay within it");
    check(validate_pool_layout(m, l).empty(), tag + "the tagged layout validates");
  }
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
      {3, 5 * kMiB, 5 * kMiB + 1},                   // slot 5, its first byte
      {0, 0, kMiB + kMiB / 2},                       // slots 0 and 1
      {1, 0, 3 * kMiB},                              // slots 0..2
      {2, 5 * kMiB + kMiB / 2, 5 * kMiB + kMiB / 2 + 256},  // slot 5 again
      {4, 7 * kMiB - 256, 7 * kMiB},                 // the top of slot 6 only, not slot 7
      {5, 4 * kMiB, 4 * kMiB},                       // empty: ignored
  };
  const auto c = plan::clobber_list(l, writes);
  auto obj = [&](uint64_t mib) { return slot_object(l, mib * kMiB); };
  check(c == std::vector<int>({obj(0), obj(1), obj(2), obj(5), obj(6)}),
        "exactly the five slots the arena reaches, by slot offset whatever the writes' order; the slots no write "
        "reaches stay warm and are not listed");
  check(plan::clobber_list(l, {}).empty(), "a pass without arena writes clobbers nothing");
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
  check(l1.valid && validate_pool_layout(m, l1).empty() && l1.fixed_objects == std::vector<int>({kv}),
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
  check(l2.valid && validate_pool_layout(m, l2).empty() && l2.end_bytes <= ceil1,
        "incremental update fits within existing mapped ceiling");
  int unchanged = 0, stayed = 0;
  for (const auto& s : l2.slots) {
    if (const auto* old = slot_of(l1, s.object_id)) {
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
  check(pf.valid && validate_pool_layout(m10, pf).empty(), "prefill resident layout valid");
  const auto* s7 = slot_of(pf, slot_object(dec, 7 * kMiB));
  const auto* s0 = slot_of(pf, slot_object(dec, 0));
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
  check(pf_h.valid && validate_pool_layout(mh, pf_h).empty() && pf_h.end_bytes <= dec_h.end_bytes,
        "displaced head on short prompt stays <= decode ceiling");
  int stayed_h = 0;
  for (int i = 0; i < 64; ++i) {
    if (i == 10 || i == 20 || i == 30 || i == 40) continue;
    const auto* a = slot_of(dec_h, ex[size_t(i)]);
    const auto* b = slot_of(pf_h, ex[size_t(i)]);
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
  check(pf_d.valid && validate_pool_layout(md, pf_d).empty() && pf_d.end_bytes <= soft_d + 4 * kMiB,
        "drafter+head sliver slide stays within soft_ceil + 4 MiB");
  int stayed_d = 0;
  for (int id : ex2) {
    const auto* a = slot_of(dec_d, id);
    const auto* b = slot_of(pf_d, id);
    if (a && b && a->offset == b->offset) ++stayed_d;
  }
  check(stayed_d >= 75, "drafter+head bounded slide keeps >= 75 of 80 decode experts in-place");
}


struct Rng {
  std::mt19937_64 g;
  explicit Rng(uint64_t seed) : g(seed) {}
  uint64_t below(uint64_t n) { return n ? g() % n : 0; }
  bool chance(double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(g) < p; }
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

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
    std::shuffle(experts[l].begin(), experts[l].end(), r.g);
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
  check(dec.valid && validate_pool_layout(m, dec).empty() && dec.slots.size() > 6500,
        "the 40-layer x 256-expert decode layout is valid");

  PoolLayoutRequest preq;
  preq.objects = base;
  preq.objects.push_back(kv);
  preq.heat = dreq.heat;
  for (int l = 0; l < 40; ++l)
    for (size_t i = 10; i < 180; ++i) preq.objects.push_back(experts[l][i]);

  PoolLayoutRequest small = preq;
  small.objects = base;
  small.objects.push_back(kv);
  for (int l = 0; l < 40; ++l)
    for (size_t i = 10; i < 140; ++i) small.objects.push_back(experts[l][i]);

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
  uint64_t preq_no_ceil_end = 0;
  for (const Shape& sh : shapes) {
    PoolLayout got = plan::build_prefill_resident_slots(m, *sh.req, arena, &dec, sh.ceiling, sh.hard);
    check(got.valid && got.slots.size() == sh.req->objects.size() - 1,
          std::string("MoE-scale prefill layout valid (") + sh.name + ")");
    // Prefill slots carry decode's dual_copy flags without a dual_copy_boundary; clear before generic validation.
    plan::tag_dual_copy(got, 0);
    check(validate_pool_layout(m, got).empty(),
          std::string("MoE-scale prefill layout disjoint & aligned (") + sh.name + ")");
    if (sh.req == &preq && sh.ceiling == 0) preq_no_ceil_end = got.end_bytes;
    if (sh.req == &preq && sh.hard > 0) {
      check(got.end_bytes <= preq_no_ceil_end,
            std::string("MoE-scale prefill ceiling layout is no larger than uncapped (") + sh.name + ")");
    }
    for (const auto& s : got.slots) {
      check(s.offset >= align_up(arena, plan::kPoolSlotAlignment),
            std::string("MoE-scale prefill slot starts above arena (") + sh.name + ")");
    }
  }

  const PoolLayout prev = plan::build_pool_layout(m, dreq);
  for (const auto& [odd_hot, stride] : {std::pair<size_t, size_t>{175, 12}, {180, 8}, {185, 6}}) {
    PoolLayoutRequest ureq;
    ureq.objects = base;
    ureq.objects.push_back(kv);
    for (int l = 0; l < 40; ++l)
      for (size_t i = 0; i < (l % 2 ? odd_hot : 170); ++i)
        if (l % 2 || i % stride != 3) ureq.objects.push_back(experts[l][i]);
    const uint64_t ceil = align_up(prev.end_bytes, 2 * kMiB);
    const PoolLayout got = plan::update_pool_layout(m, ureq, &prev, ceil);
    check(got.valid && validate_pool_layout(m, got).empty() && got.end_bytes <= ceil,
          "MoE-scale decode update valid within ceiling");
  }

  std::vector<StepArenaWrite> writes;
  std::vector<StreamedPull> pulls;
  for (int i = 0; i < 5000; ++i) {
    const auto& s = dec.slots[size_t(r.below(dec.slots.size()))];
    pulls.push_back({s.object_id, int(r.below(84)), s.offset, 0, s.bytes, false});
    const uint64_t lo = r.below(dec.end_bytes);
    writes.push_back({int(r.below(84)), lo, lo + 1 + r.below(8 * kMiB), r.chance(0.5) ? -1 : s.object_id});
  }
  plan::compute_in_place_promotions(dec, writes, pulls);
  int promoted = 0;
  for (const auto& p : pulls) promoted += p.promote_in_place ? 1 : 0;
  check(promoted > 0 && promoted < 5000, "MoE-scale promotions classify both promotable and clobbered pulls");
}


// The bytes of `l`'s slots that `prev` held at another offset (moved), 0 for none or no prev.
uint64_t moved_bytes(const PoolLayout* prev, const PoolLayout& l) {
  if (!prev) return 0;
  uint64_t b = 0;
  for (const auto& s : l.slots)
    if (const auto* p = slot_of(*prev, s.object_id); p && p->offset != s.offset) b += s.bytes;
  return b;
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
  check(got.valid && validate_pool_layout(m, got).empty() && got.slots.size() == 7,
        "a size-mismatched swap on a full pool lays out every object");
  check(moved_bytes(&prev, got) == 0 && got.end_bytes <= prev.end_bytes,
        "filled by size, the swap moves no slot that stays and stays inside the pool");
  check(slot_of(got, n3) && slot_of(got, n4) && slot_of(got, n3)->offset >= 4 * u &&
            slot_of(got, n4)->offset < 10 * u && slot_of(got, n1)->offset >= 14 * u &&
            slot_of(got, n2)->offset < 22 * u,
        "the 3-unit experts take the 6-unit hole and the 4-unit ones the 8-unit hole");

  // x2 (4 units) out, a 5-unit expert in: no hole holds it.
  const int big = expert("big", 2, 5);
  PoolLayoutRequest req2;
  req2.objects = {x1, x3, n1, n2, n3, n4, big};
  const uint64_t ceiling = got.end_bytes + u;  // the packed bytes: one unit more than before
  const PoolLayout tight = plan::update_pool_layout(m, req2, &got, ceiling);
  const PoolLayout room = plan::update_pool_layout(m, req2, &got, ceiling, ceiling + 8 * u);
  check(tight.valid && validate_pool_layout(m, tight).empty() && tight.end_bytes <= ceiling,
        "without room past the ceiling the swap still lays out every object");
  check(room.valid && validate_pool_layout(m, room).empty() && moved_bytes(&got, room) == 0 &&
            slot_of(room, big) && slot_of(room, big)->offset >= got.end_bytes && room.end_bytes > ceiling &&
            room.end_bytes <= ceiling + 8 * u,
        "with room past the ceiling the object no hole holds goes to the tail and nothing moves");
}

// A long prompt on a full pool whose decode layout has holes no object fits (a 2-unit hole after every 3-unit expert,
// beside 4-unit ones): the arena displaces the lowest 40 groups, which no hole holds and which pass the hard ceiling
// appended at the top.  The bounded slide cannot close that many holes, and a dense repack from floor (ending at
// dense_end) would move them all; instead a prefix of the decode slots stays in place and the rest packs above it.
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
  const PoolLayout got = plan::build_prefill_resident_slots(m, req, arena, &dec, dec.end_bytes, hard);
  check(got.valid && validate_pool_layout(m, got).empty() && got.slots.size() == req.objects.size() &&
            got.end_bytes <= hard,
        "the prefill layout past the hard ceiling holds every object within it");
  const auto by_id = plan::slots_by_object(dec, m.objects.size());
  uint64_t stayed = 0;
  for (const auto& sl : got.slots)
    if (const auto* d = by_id[size_t(sl.object_id)]; d && d->offset == sl.offset) stayed += sl.bytes;
  check(stayed >= 100 * 11 * u, "it keeps the 100 groups above floor that fit in place instead of moving every slot");
}

void prefill_adds_residents_beside_the_arena() {
  constexpr uint64_t u = kMiB;
  ResourceManifest m;
  for (int l = 0; l < 5; ++l)
    add(m, "L" + std::to_string(l), ObjectKind::dense_weights, OwnerKind::layer, l, u);
  PoolLayout dec;
  dec.slots = {{4, 0, u, false}, {2, 2 * u, u, false}};
  dec.end_bytes = 3 * u;
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  const std::vector<uint8_t> kept{0, 0, 1, 0, 1};
  const auto place = [&](uint64_t limit) { return plan::prefill_beside_slots(m, req, dec, kept, u / 4, limit); };
  const auto at = place(5 * u + u / 4);
  check(at && at->arena_offset == 5 * u && at->pool.slots.size() == 5 && validate_pool_layout(m, at->pool).empty() &&
            at->pool.slots[0].object_id == 4 && at->pool.slots[2].object_id == 2,
        "one new layer fits a hole and two fit above the old layers without displacing either one");
  check(!place(5 * u + u / 4 - 1), "an arena cannot overlap a newly placed layer even by one byte");
  dec.slots.push_back({-1, 5 * u, u, false});
  dec.end_bytes = 6 * u;
  const auto extra = place(6 * u + u / 4);
  check(extra && extra->arena_offset == 6 * u, "a weight only the decode reads still occupies its slot");
  dec.slots = {{4, 0, u, false}, {-1, u, u, false}};
  dec.end_bytes = 2 * u;
  const auto tail = place(6 * u + u / 4);
  check(tail && tail->arena_offset == 6 * u && tail->pool.slots[1].offset == 2 * u,
        "a new resident goes above a decode-only slot even when no interior hole fits it");
}

// A prefill arena from offset 0 reaches the drafter and the head at the bottom of the decode pool.  The slots it
// reaches move into what the kept slots past it leave free: the layers the prefill gives up from the bottom of the
// layer zone (the highest first).  prefill_arena_keeps_slots says whether they fit there, as the prefill layout then
// leaves every other kept slot in place; where they do not, the layout moves kept slots too.
void prefill_arena_reaches_the_head() {
  constexpr uint64_t u = kMiB;
  ResourceManifest m;
  const int drafter = add(m, "drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 2 * u);
  const int head = add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 9 * u);
  std::vector<int> layer;
  for (int l = 0; l < 8; ++l)
    layer.push_back(add(m, "L" + std::to_string(l), ObjectKind::dense_weights, OwnerKind::layer, l, 4 * u));
  PoolLayoutRequest req;
  req.objects = all_ids(m);
  const PoolLayout dec = plan::build_pool_layout(m, req);
  const auto off = [&](int id) { return slot_of(dec, id) ? slot_of(dec, id)->offset : ~0ull; };
  check(dec.valid && off(drafter) == 0 && off(head) == 2 * u && off(layer[7]) == 11 * u && off(layer[0]) == 39 * u &&
            dec.end_bytes == 43 * u,
        "the decode pool holds the drafter, the head, then L7 up to L0");

  // `dropped` leave the prefill's pool, which may end at `ceiling` (the decode pool's end on a pool filled to its
  // budget).
  const auto case_of = [&](uint64_t arena, std::vector<int> dropped, const std::string& what, bool expect,
                           uint64_t ceiling = 43 * kMiB) {
    std::vector<uint8_t> kept(m.objects.size(), 0);
    PoolLayoutRequest pre;
    for (int id : req.objects) {
      if (std::find(dropped.begin(), dropped.end(), id) != dropped.end()) continue;
      kept[size_t(id)] = 1;
      pre.objects.push_back(id);
    }
    const bool keeps = plan::prefill_arena_keeps_slots(dec, kept, arena, ceiling);
    check(keeps == expect, what + (expect ? ": the reached slots fit" : ": the reached slots do not fit"));
    // As PlanAllocator lays the pass out: the arena in a free range, or from offset 0.
    const auto at = plan::prefill_arena_offset(dec, kept, arena, ceiling);
    const PoolLayout got = plan::build_prefill_resident_slots(m, pre, at ? 0 : arena, &dec, ceiling, ceiling);
    bool stayed = got.valid && validate_pool_layout(m, got).empty();
    for (const auto& s : dec.slots)
      if (kept[size_t(s.object_id)] && (at || s.offset >= arena))
        stayed = stayed && slot_of(got, s.object_id) && slot_of(got, s.object_id)->offset == s.offset;
    for (const auto& s : got.slots) stayed = stayed && (!at || s.offset >= *at + arena || s.offset + s.bytes <= *at);
    check(stayed == keeps, what + ": the prefill layout " + (keeps ? "leaves" : "does not leave") +
                               " every kept slot past the arena in place");
  };
  case_of(4 * u, {drafter}, "a plain prefill keeping every layer", false);
  case_of(4 * u, {drafter, layer[7]}, "a plain prefill giving up L7", true);
  case_of(7 * u, {drafter, layer[7]}, "a wider arena giving up L7 (a sliver short)", false);
  case_of(7 * u, {drafter, layer[7], layer[6]}, "a wider arena giving up L7 and L6", true);
  case_of(4 * u, {layer[7]}, "the drafter kept beside the head, giving up L7", true);
  case_of(4 * u, {layer[0]}, "giving up L0, the arena in its place", true);
  case_of(5 * u, {layer[0]}, "an arena wider than L0, given up past its reach", false);
  case_of(1 * u, {drafter, head}, "an arena reaching no kept slot", true);
  case_of(4 * u, {drafter}, "a pool with room for the head past its end", true, 52 * u);
  case_of(9 * u, {drafter}, "a pool with room a sliver short of the arena and the head", false, 51 * u);
  case_of(4 * u, {drafter}, "a pool whose ceiling cuts L0", false, 41 * u);
  // A small model's arena can reach past the whole decode pool: every kept slot moves past it, into the compact
  // layout's room, and giving layers up keeps nothing more in place.
  case_of(50 * u, {}, "an arena past the whole decode pool", true, 100 * u);
}

// Where the arena lies: a range no decode slot holds before the place of one the prefill gives up, the lowest of each.
void prefill_arena_takes_a_free_range() {
  constexpr uint64_t u = kMiB;
  PoolLayout dec;  // ids 0 to 3, a hole of 2 units after 1 and one of 3 after 2
  dec.slots = {{0, 0, 9 * u, false}, {1, 9 * u, 4 * u, false}, {2, 15 * u, 4 * u, false}, {3, 22 * u, 4 * u, false}};
  dec.end_bytes = 26 * u;
  const auto at = [&](uint64_t arena, std::vector<uint8_t> kept, uint64_t ceiling) {
    const auto got = plan::prefill_arena_offset(dec, kept, arena, ceiling);
    return got ? int64_t(*got / u) : int64_t(-1);
  };
  const std::vector<uint8_t> all{1, 1, 1, 1};
  check(at(2 * u, all, 26 * u) == 13, "the lowest hole that takes the arena");
  check(at(3 * u, all, 26 * u) == 19, "a hole wide enough past one that is not");
  check(at(4 * u, all, 30 * u) == 26, "the room above the layout's end");
  check(at(4 * u, all, 29 * u) == -1, "no range: a sliver short of the ceiling");
  check(at(40 * u, all, 0) == 26, "no ceiling: any arena fits above the end");
  check(at(3 * u, {1, 0, 1, 1}, 26 * u) == 19, "a free hole before the place of a slot given up below it");
  check(at(4 * u, {1, 0, 1, 1}, 26 * u) == 9, "the place of a slot given up, with the hole after it");
  check(at(9 * u, {0, 1, 1, 1}, 26 * u) == 0, "the bottom, where the pass gives it up");
  check(at(2 * u, all, 25 * u) == -1, "a kept slot past the ceiling has to move");
  check(at(2 * u, {1, 1, 1, 0}, 25 * u) == 13, "a slot given up past the ceiling does not");
  check(at(u / 2, {1, 1, 1}, 26 * u) == 13, "a slot past the kept list is given up");
  dec.slots[1].object_id = -1;  // of a weight the prefill does not know
  check(at(4 * u, {1, 0, 0, 1}, 26 * u) == 13, "the place of a weight only the decode reads is not given up");
  check(plan::prefill_arena_offset(PoolLayout{}, {}, 5 * u, 5 * u) == std::optional<uint64_t>(0), "an empty pool");
}

// A prefill's plan is weighed against its decode plan's layout, the head and then the layers from the highest down,
// whose layers right above the head it gives up for its arena.  The slide that makes room for what the arena displaces
// moves the lowest layers while they lie under the span it and the layers already moved need, which with layers of one
// size is every one of them; the layout within the hard ceiling that moves the fewest leaves the others in place.  Both
// decode layouts below are ones a server binds.
namespace slide {

constexpr uint64_t u = kMiB;

struct Pool {
  ResourceManifest m;
  int head = -1;
  std::vector<int> layer;  // L0 to L14, 4 units each; the head 11 units
};

Pool make() {
  Pool p;
  p.head = add(p.m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 11 * u);
  for (int l = 0; l < 15; ++l)
    p.layer.push_back(add(p.m, "L" + std::to_string(l), ObjectKind::dense_weights, OwnerKind::layer, l, 4 * u));
  return p;
}

PoolLayoutRequest holding(const Pool& p, int lo, int hi) {  // the head and L<lo> to L<hi>
  PoolLayoutRequest r;
  r.objects.push_back(p.head);
  for (int l = lo; l <= hi; ++l) r.objects.push_back(p.layer[size_t(l)]);
  return r;
}

uint64_t off(const PoolLayout& l, int id) { return slot_of(l, id) ? slot_of(l, id)->offset : ~0ull; }

int stayed(const Pool& p, const PoolLayout& dec, const PoolLayout& got, int lo, int hi) {
  int n = 0;
  for (int l = lo; l <= hi; ++l) n += off(got, p.layer[size_t(l)]) == off(dec, p.layer[size_t(l)]) ? 1 : 0;
  return n;
}

}  // namespace slide

// The decode plan bound at load was solved for less room than a request's, so the request's plan keeps a layer that
// layout lacks.  The head takes the bottom the given-up layers free; the missing layer finds 3 units left there and 3
// under the soft ceiling, and goes past the decode end.
void prefill_places_a_layer_the_decode_layout_lacks() {
  using namespace slide;
  const Pool p = make();
  const PoolLayout dec = plan::build_pool_layout(p.m, holding(p, 1, 14));
  check(dec.valid && off(dec, p.head) == 0 && off(dec, p.layer[14]) == 11 * u && off(dec, p.layer[1]) == 63 * u &&
            dec.end_bytes == 67 * u,
        "the decode pool holds the head, then L14 down to L1");

  // The plan keeps L11 to L0 and gives up L14 to L12; its 9-unit arena displaces the head.
  const PoolLayoutRequest pre = holding(p, 0, 11);
  const uint64_t arena = 9 * u, soft = 70 * u, hard = 72 * u;
  const PoolLayout got = plan::build_prefill_resident_slots(p.m, pre, arena, &dec, soft, hard);
  check(got.valid && validate_pool_layout(p.m, got).empty() && got.slots.size() == pre.objects.size() &&
            got.end_bytes <= hard,
        "the prefill layout holds the head and the 12 layers within the hard ceiling");
  const int n = stayed(p, dec, got, 1, 11);
  check(n == 11 && off(got, p.head) == arena && off(got, p.layer[0]) == dec.end_bytes,
        "the head takes the bottom, L0 goes past the decode end and L11 to L1 stay (" + std::to_string(n) + " stayed)");
}

// An update keeps each layer where it was and puts the layer it adds where the one it drops was: the layout bound at
// load held L13 to L0, the plan L14 to L1, and L14 took L0's slot at the top.  Of the layers the next prefill gives up
// (L14 to L12) two lie above the head, which then finds 10 units at the bottom; moving L11 into L14's slot leaves the
// other ten in place.
void prefill_moves_one_layer_where_an_update_left_the_bottom_short() {
  using namespace slide;
  const Pool p = make();
  const PoolLayout loaded = plan::build_pool_layout(p.m, holding(p, 0, 13));
  const PoolLayout dec = plan::update_pool_layout(p.m, holding(p, 1, 14), &loaded, loaded.end_bytes);
  check(dec.valid && off(dec, p.head) == 0 && off(dec, p.layer[13]) == 11 * u && off(dec, p.layer[1]) == 59 * u &&
            off(dec, p.layer[14]) == 63 * u && dec.end_bytes == 67 * u,
        "the update keeps the head and L13 to L1 in place and puts L14 where L0 was");

  const PoolLayoutRequest pre = holding(p, 1, 11);
  const uint64_t arena = 9 * u, soft = 68 * u, hard = 72 * u;
  const PoolLayout got = plan::build_prefill_resident_slots(p.m, pre, arena, &dec, soft, hard);
  check(got.valid && validate_pool_layout(p.m, got).empty() && got.slots.size() == pre.objects.size() &&
            got.end_bytes <= hard,
        "the prefill layout holds the head and the 11 layers within the hard ceiling");
  const int n = stayed(p, dec, got, 1, 10);
  check(n == 10 && off(got, p.head) == arena && off(got, p.layer[11]) == off(dec, p.layer[14]),
        "the head takes the bottom, L11 moves into L14's slot and L10 to L1 stay (" + std::to_string(n) + " stayed)");
}

// Weights that all stay: the update returns the slots it was given, whatever the order they are asked for in, and a
// prefill pass above whose arena every one of them lies keeps the decode layout's slots, with or without all of them.
void unchanged_objects_keep_their_slots() {
  ResourceManifest m;
  std::vector<int> ids;
  std::mt19937 rng(3);
  for (int i = 0; i < 300; ++i)
    ids.push_back(add(m, "e" + std::to_string(i), ObjectKind::expert_group, OwnerKind::layer, i / 30,
                      (1 + rng() % 4) * plan::kPoolSlotAlignment, uint32_t(i % 30)));
  PoolLayoutRequest all;
  all.objects = ids;
  all.heat.assign(m.objects.size(), 0.0);
  for (double& h : all.heat) h = double(rng() % 100);
  // Two rounds of swaps leave slots out of the watermark's order.
  PoolLayoutRequest part = all;
  part.objects.erase(part.objects.begin() + 40, part.objects.begin() + 70);
  const PoolLayout first = plan::build_pool_layout(m, part);
  const PoolLayout held = plan::update_pool_layout(m, all, &first, first.end_bytes * 2);
  check(held.valid && validate_pool_layout(m, held).empty() && held.slots.size() == ids.size(),
        "the pool that takes thirty more experts is valid");

  const auto equal = [](const PoolLayout& a, const PoolLayout& b) {
    if (a.end_bytes != b.end_bytes || a.slots.size() != b.slots.size()) return false;
    for (size_t i = 0; i < a.slots.size(); ++i)
      if (a.slots[i].object_id != b.slots[i].object_id || a.slots[i].offset != b.slots[i].offset ||
          a.slots[i].bytes != b.slots[i].bytes)
        return false;
    return true;
  };
  PoolLayoutRequest again = all;
  std::shuffle(again.objects.begin(), again.objects.end(), rng);
  for (double& h : again.heat) h = double(rng() % 100);
  const PoolLayout same = plan::update_pool_layout(m, again, &held, held.end_bytes);
  check(same.valid && equal(same, held), "an update for the objects the pool holds returns its slots");

  // Every weight sits above an arena of no bytes; the slots a decode copies twice keep their mark.
  PoolLayout dual = held;
  dual.slots[0].dual_copy = true;
  dual.dual_copy_boundary = dual.slots[0].offset + dual.slots[0].bytes;
  dual.dual_copy_bytes = dual.slots[0].bytes;
  const PoolLayout pf = plan::build_prefill_resident_slots(m, again, 0, &dual, held.end_bytes, held.end_bytes);
  check(pf.valid && equal(pf, held) && pf.slots[0].dual_copy, "a prefill pass that displaces no weight keeps every slot");
  PoolLayoutRequest fewer = again;
  fewer.objects.resize(200);
  const PoolLayout sub = plan::build_prefill_resident_slots(m, fewer, 0, &held, held.end_bytes, held.end_bytes);
  bool stays = sub.valid && validate_pool_layout(m, sub).empty() && sub.slots.size() == 200;
  for (const auto& s : sub.slots) {
    const auto h = std::find_if(held.slots.begin(), held.slots.end(),
                                [&](const plan::PoolSlotLayout& t) { return t.object_id == s.object_id; });
    stays = stays && h != held.slots.end() && h->offset == s.offset;
  }
  check(stays, "so does one that keeps only some of them");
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
  prefill_adds_residents_beside_the_arena();
  prefill_arena_reaches_the_head();
  prefill_arena_takes_a_free_range();
  prefill_places_a_layer_the_decode_layout_lacks();
  prefill_moves_one_layer_where_an_update_left_the_bottom_short();
  heat_orders_experts();
  refusals();
  dual_copy_tags();
  clobbers();
  promotions();
  incremental_update_and_prefill_slots();
  unchanged_objects_keep_their_slots();
  moe_scale();
  swap_fills_holes_by_size();
  return test::finish("pool_layout_test");
}
