// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Responses retained for continuation: DELETE, FIFO eviction and the serialized byte budget.
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "apps/flyx-server/response_store.h"

using flyx::server::ResponseStore;

int main() {
  int failures = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      std::printf("FAIL %s\n", what);
      ++failures;
    }
  };
  auto entry = [](const std::string& id, const std::string& previous = "") {
    return ResponseStore::Entry{{{"id", id}, {"output", ResponseStore::Json::array({id + " reply"})}},
                               ResponseStore::Json::array({id + " input"}), previous};
  };
  const auto a = entry("a");
  const size_t unit = a.input.dump().size() + a.response.dump().size();
  ResponseStore store(2 * unit);
  for (int i = 0; i < 256; ++i) {
    const std::string id = std::to_string(i);
    store.put(entry(id));
    check(store.erase(id), "delete a stored response");
  }
  check(store.size() == 0, "deletes release every place in eviction order");
  store.put(a);
  store.put(entry("b", "a"));
  ResponseStore::Json items;
  std::string missing;
  const auto turns = ResponseStore::Json::array({"a input", "a reply", "b input", "b reply"});
  check(store.conversation("b", &items, &missing) && items == turns,
        "a chain exactly at the byte limit keeps both turns");
  auto large = entry("large");
  large.input.push_back(std::string(2 * unit, 'x'));
  store.put(std::move(large));
  check(store.size() == 2 && !store.get("large") && store.get("a"), "an oversized response leaves the rest");
  const auto reading = store.get("b");
  check(store.erase("b") && !store.erase("b"), "deleting twice reports the missing response");
  store.put(entry("c", "a"));
  store.put(entry("d", "c"));
  check(store.size() == 2 && !store.get("a") && store.get("c") && store.get("d"),
        "after DELETE the next overflow evicts the oldest live entry");
  check(!store.conversation("d", &items, &missing) && missing == "a" && items == turns,
        "an evicted ancestor is identified without returning a partial chain");
  const auto before_replace = store.get("c");
  store.put(entry("c"));  // replace in place by id, newest for eviction
  check(before_replace && before_replace->previous == "a" && store.get("c")->previous.empty(),
        "a replaced response remains readable by a reader that already held it");
  store.put(entry("e"));
  check(store.size() == 2 && store.get("c") && !store.get("d"), "a replaced id has one place in the order");
  check(reading && reading->input == entry("b").input && reading->previous == "a",
        "a reader can finish on the original entry after deletion and eviction");
  auto truncated = entry("x");
  truncated.response["output"][0] = std::string("word ") + "\xe2\x82";
  const auto wire = truncated.response.dump(-1, ' ', false, ResponseStore::Json::error_handler_t::replace);
  const auto received = ResponseStore::Json::parse(wire);
  ResponseStore exact(truncated.input.dump().size() + wire.size());
  exact.put(std::move(truncated));
  const auto out = exact.get("x");
  check(out && out->response == received && exact.conversation("x", &items, &missing) &&
            items.back() == received["output"][0],
        "a truncated UTF-8 character has the same bytes in stored history as in the HTTP response");
  ResponseStore cyclic(4 * unit);
  cyclic.put(entry("p"));
  cyclic.put(entry("q", "p"));
  cyclic.put(entry("p", "q"));  // replace creates a cycle p -> q -> p
  check(!cyclic.conversation("q", &items, &missing) && !missing.empty(),
        "a cycle in previous_response_id terminates instead of looping");

  // Fast recursive JSON byte estimator matches compact dump().size() without string allocations.
  auto check_exact_size = [&](const ResponseStore::Json& j, const char* what) {
    bool valid = false;
    const size_t est = ResponseStore::estimate_json_bytes(j, &valid);
    const size_t want = j.dump().size();
    check(valid && est == want, what);
  };
  check_exact_size(nullptr, "estimate null");
  check_exact_size(true, "estimate true");
  check_exact_size(false, "estimate false");
  for (int64_t v : {int64_t(0), int64_t(1), int64_t(-1), int64_t(42), int64_t(-9876543210LL),
                    std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()})
    check_exact_size(ResponseStore::Json(v), "estimate int64");
  for (uint64_t v : {uint64_t(0), uint64_t(9999999999999ULL), std::numeric_limits<uint64_t>::max()})
    check_exact_size(ResponseStore::Json(v), "estimate uint64");
  for (double v : {0.0, -0.0, 1.0, -42.0, 0.6, 0.7, double(0.7f), -123.456,
                   std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity()})
    check_exact_size(ResponseStore::Json(v), "estimate double");
  {
    // Scientific-notation doubles stay strictly bounded near dump().size().
    for (double v : {1e20, -1e20, 1e-10, 1.23456789e-30}) {
      bool valid = false;
      const ResponseStore::Json j(v);
      const size_t est = ResponseStore::estimate_json_bytes(j, &valid);
      const size_t want = j.dump().size();
      const size_t diff = est > want ? est - want : want - est;
      check(valid && diff <= 4, "estimate scientific double bounded");
    }
  }
  {
    std::string all_ascii;
    for (int b = 0; b < 128; ++b) {
      check_exact_size(ResponseStore::Json(std::string(1, static_cast<char>(b))), "estimate single ASCII byte");
      all_ascii.push_back(static_cast<char>(b));
    }
    check_exact_size(ResponseStore::Json(all_ascii), "estimate all ASCII 0..127");
  }
  check_exact_size(ResponseStore::Json(""), "estimate empty string");
  check_exact_size(ResponseStore::Json("UTF-8: caf\xc3\xa9 \xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x9a\x80"),
                   "estimate valid multibyte UTF-8");
  check_exact_size(ResponseStore::Json::array(), "estimate empty array");
  check_exact_size(ResponseStore::Json::object(), "estimate empty object");
  {
    const ResponseStore::Json nested = {
        {"id", "resp_123"},
        {"temperature", 0.7},
        {"top_p", 1.0},
        {"store", true},
        {"error", nullptr},
        {"output", ResponseStore::Json::array({{{"type", "message"},
                                                {"content", ResponseStore::Json::array({{{"type", "output_text"},
                                                                                         {"text", "hi \"there\"\n\t\\ \x01 \xf0\x9f\x9a\x80"}}})}}})},
        {"usage", {{"input_tokens", 12}, {"output_tokens", 34}, {"total_tokens", 46}}},
    };
    check_exact_size(nested, "estimate nested Responses payload");
  }
  // Invalid UTF-8 in values or keys is flagged so put() normalizes via replacement.
  for (const std::string& bad : {std::string("\x80"), std::string("\xc0\xaf"), std::string("\xe2\x82"),
                                 std::string("\xed\xa0\x80"), std::string("\xf4\x90\x80\x80")}) {
    bool valid = true;
    const size_t est = ResponseStore::estimate_json_bytes(ResponseStore::Json(bad), &valid);
    check(!valid && est == 0, "invalid UTF-8 string value flagged");
    ResponseStore::Json obj = ResponseStore::Json::object();
    obj[bad] = 1;
    valid = true;
    const size_t key_est = ResponseStore::estimate_json_bytes(obj, &valid);
    check(!valid && key_est == 0, "invalid UTF-8 object key flagged");
  }
  {
    // Nested invalid UTF-8 object key normalizes cleanly inside ResponseStore::put().
    auto bad_key = entry("k");
    ResponseStore::Json meta = ResponseStore::Json::object();
    meta[std::string("k\xe2\x82")] = "v";
    bad_key.response["metadata"] = std::move(meta);
    const std::string wire = bad_key.response.dump(-1, ' ', false, ResponseStore::Json::error_handler_t::replace);
    const auto want = ResponseStore::Json::parse(wire);
    ResponseStore key_store(bad_key.input.dump().size() + wire.size());
    key_store.put(std::move(bad_key));
    const auto got = key_store.get("k");
    check(got && got->response == want, "invalid UTF-8 object key normalized identically to HTTP wire JSON");
  }
  return failures ? 1 : 0;
}
