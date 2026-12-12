// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A manifest's fixed objects (core/interfaces/resource_manifest.h: ResourceObject::fixed, ResourceManifest::
// fixed_objects): the session's own state, named for identity and accounting and never planned.
//   * add_fixed_object: marked fixed and persistent, numbered in its own list, the kind's scope, keys scoped to the
//     session as add_object's (the same key a planned object of that kind, owner and part has), other sessions apart;
//   * fixed_objects_refusal: a fixed object among the planned objects (a second payer) refused, as one not fixed, not
//     the session's (a weight), numbered out of its list, without its state, or a key in both lists or twice;
//   * fixed_objects_quote_refusal: the floor held to the session's own quote (unpaged_device + host), refused past it,
//     taken at it, unchecked without a geometry or a quote;
//   * the planned objects' bytes never count a fixed byte;
//   * session_kv_geometry_from carries the dry build's unpaged_device and host as that quote, outside the geometry's
//     identity and its price (kv_geometry_key.h).
// CPU only, headers only.
#include <cstdint>
#include <memory>
#include <string>

#include "core/exec/seq_geometry.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/kv_geometry_key.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::KvHome;
using interfaces::ObjectKind;
using interfaces::ObjectScope;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::SessionKvGeometry;

namespace {

bool has(const std::string& s, const std::string& p) { return s.find(p) != std::string::npos; }

ResourceObject state_object(ObjectKind kind, int visit, int part, int state, uint64_t bytes, uint64_t session) {
  ResourceObject o;
  o.name = "visit " + std::to_string(visit) + " part " + std::to_string(part);
  o.kind = kind;
  o.owner = {OwnerKind::visit, visit};
  o.part = part;
  o.state = state;
  o.bytes = bytes;
  o.session_id = session;
  return o;
}

// Two layers: a planned weight and K/V on visit 1, fixed state on visits 0 and 1 (a GDN state, indexer keys).
ResourceManifest sample(uint64_t session = 0) {
  ResourceManifest m;
  ResourceObject w;
  w.name = "L1 dense";
  w.kind = ObjectKind::dense_weights;
  w.owner = {OwnerKind::layer, 1};
  w.bytes = 1000;
  m.add_object(w);
  ResourceObject k = state_object(ObjectKind::kv_exact, 1, 0, 3, 4096, session);
  k.persistent = true;
  m.add_object(k);
  m.add_fixed_object(state_object(ObjectKind::recurrent_state, 0, 0, 0, 512, session));
  m.add_fixed_object(state_object(ObjectKind::kv_exact, 1, 2, 4, 0, session));
  return m;
}

void test_add() {
  const ResourceManifest m = sample(5);
  check(m.objects.size() == 2 && m.fixed_objects.size() == 2, "fixed objects listed apart from the planned");
  bool stamped = true;
  for (size_t i = 0; i < m.fixed_objects.size(); ++i) {
    const ResourceObject& o = m.fixed_objects[i];
    stamped = stamped && o.fixed && o.persistent && o.id == int(i) && o.scope == ObjectScope::session &&
              o.session_id == 5 &&
              o.key == interfaces::scoped_object_key(o.kind, o.owner, o.part, ObjectScope::session, 5);
  }
  check(stamped, "add_fixed_object: fixed, persistent, its own numbering, the session's scope and key");
  check(m.fixed_floor_bytes() == 512, "the floor sums the fixed objects' bytes");
  check(interfaces::fixed_objects_refusal(m).empty(), "the sample stands: " + interfaces::fixed_objects_refusal(m));
  // The same object a planned list would name: the same key (identity reused, never a second scheme).
  ResourceManifest planned;
  const int id = planned.add_object(state_object(ObjectKind::recurrent_state, 0, 0, 0, 512, 5));
  check(planned.objects[size_t(id)].key == m.fixed_objects[0].key, "a fixed object's key is add_object's for it");
  const ResourceManifest other = sample(6);
  check(other.fixed_objects[0].key != m.fixed_objects[0].key && other.fixed_objects[1].key != m.fixed_objects[1].key,
        "another session's fixed keys are its own");
  // The planned bytes are what they are without the fixed objects: nothing walks fixed_objects.
  uint64_t planned_bytes = 0;
  for (const ResourceObject& o : m.objects) planned_bytes += o.bytes;
  check(planned_bytes == 5096, "the planned bytes count no fixed byte");
}

void test_refusals() {
  auto refused = [](const std::string& what, ResourceManifest m, const std::string& because) {
    const std::string why = interfaces::fixed_objects_refusal(m);
    check(has(why, because), what + " refused ('" + because + "'): '" + why + "'");
  };
  {
    ResourceManifest m = sample();
    ResourceObject o = m.fixed_objects.back();
    m.fixed_objects.pop_back();
    o.id = int(m.objects.size());
    m.objects.push_back(o);  // a second payer: the plan's budget beside the session's quote
    refused("a fixed object among the planned objects", m, "listed among the planned objects");
  }
  {
    ResourceManifest m = sample();
    m.fixed_objects[0].fixed = false;
    refused("an object not marked fixed", m, "not marked fixed");
  }
  {
    ResourceManifest m = sample();
    m.fixed_objects[1].id = 7;
    refused("an id out of its list", m, "outside its list's numbering");
  }
  {
    ResourceManifest m = sample();
    ResourceObject w;
    w.name = "a weight";
    w.kind = ObjectKind::dense_weights;
    w.state = 0;
    m.add_fixed_object(w);  // a shared object: never the session's own
    refused("a weight as a fixed object", m, "not the session's");
  }
  {
    ResourceManifest m = sample();
    m.fixed_objects[0].persistent = false;
    refused("a fixed object not persistent", m, "not persistent");
  }
  {
    ResourceManifest m = sample();
    m.fixed_objects[0].state = -1;
    refused("a fixed object without its state", m, "names no description state");
  }
  {
    ResourceManifest m = sample();
    m.add_fixed_object(state_object(ObjectKind::kv_exact, 1, 0, 3, 0, 0));  // the planned K plane's identity
    refused("a key both planned and fixed", m, "key named twice");
  }
  {
    ResourceManifest m = sample();
    m.add_fixed_object(state_object(ObjectKind::recurrent_state, 0, 0, 0, 512, 0));
    refused("a fixed key twice", m, "key named twice");
  }
}

void test_quote() {
  const ResourceManifest m = sample();
  auto quoted = [](uint64_t device, uint64_t host) {
    auto g = std::make_shared<SessionKvGeometry>();
    g->own_device_bytes = device;
    g->own_host_bytes = host;
    return g;
  };
  check(interfaces::fixed_objects_quote_refusal(m, nullptr).empty(), "no geometry: unchecked");
  check(interfaces::fixed_objects_quote_refusal(m, quoted(0, 0).get()).empty(), "no quote stated: unchecked");
  check(interfaces::fixed_objects_quote_refusal(m, quoted(512, 0).get()).empty(), "a quote of the floor: taken");
  check(interfaces::fixed_objects_quote_refusal(m, quoted(0, 512).get()).empty(), "in host memory too: taken");
  check(interfaces::fixed_objects_quote_refusal(m, quoted(300, 212).get()).empty(), "split over both: taken");
  check(has(interfaces::fixed_objects_quote_refusal(m, quoted(300, 211).get()), "past the session's own quote"),
        "a quote one byte short of the floor: refused (a state would be unpaid)");
}

void test_geometry() {
  flyx_seq_size size{};
  size.device = 9000;
  size.unpaged_device = 7000;
  size.host = 333;
  size.kv_cap = 288;
  size.rows_cap = 256;
  size.wide_rows = 32;
  size.n_kv_home = 1;
  size.qsa_round_bytes = 64;
  const int32_t homes[] = {FLYX_KV_HOME_HOSTED_QSA};
  SessionKvGeometry g;
  std::string err;
  check(session_kv_geometry_from(size, homes, 1, &g, &err), "the dry build converts: " + err);
  check(g.own_device_bytes == 7000 && g.own_host_bytes == 333,
        "the session's own quote is the build's unpaged_device and host");
  SessionKvGeometry h = g;
  h.own_device_bytes = 1;
  h.own_host_bytes = 2;
  check(plan::same_kv_geometry_content(&g, &h) &&
            plan::kv_geometry_content_hash(&g) == plan::kv_geometry_content_hash(&h),
        "the quote is no part of the geometry's identity (a new quote rebinds nothing)");
  check(plan::kv_geometry_price_of(&g) == plan::kv_geometry_price_of(&h), "nor of its price");
}

void test_model_stores() {
  ResourceManifest m = sample();
  const uint64_t floor = m.fixed_floor_bytes();
  m.add_fixed_weight(interfaces::FixedWeightRole::ple_table, 1ull << 32, "PLE");
  m.add_fixed_weight(interfaces::FixedWeightRole::vision_encoder, 1ull << 31, "vision");
  check(interfaces::fixed_objects_refusal(m).empty(), "two independent model stores beside the session state");
  check(m.fixed_floor_bytes() == floor && m.fixed_objects.back().session_id == 0,
        "shared weights do not inflate the session's budget");
  auto bad = m;
  bad.fixed_objects.back().session_id = 7;
  check(has(interfaces::fixed_objects_refusal(bad), "invalid fixed model weight"), "cannot own a store per session");
  bad = m;
  bad.fixed_objects.back().state = 1;
  check(has(interfaces::fixed_objects_refusal(bad), "invalid fixed model weight"), "a store cannot be a state");
  bad = m;
  bad.fixed_objects.back().bytes = 0;
  check(has(interfaces::fixed_objects_refusal(bad), "invalid fixed model weight"), "a named empty store is refused");
  m.add_fixed_weight(interfaces::FixedWeightRole::ple_table, 64, "duplicate");
  check(has(interfaces::fixed_objects_refusal(m), "key named twice"), "one table per model");
}

}  // namespace

int main() {
  test_model_stores();
  test_add();
  test_refusals();
  test_quote();
  test_geometry();
  return flyx::test::finish("fixed_objects_test");
}
