// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// RequestLog: single-pass escaped-byte request budgeting, clipping thresholds,
// pre-serialized immutable snapshot responses, and concurrent writer/reader safety.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "apps/flyx-server/http_util.h"
#include "apps/flyx-server/request_log.h"
#include "apps/flyx-server/server.h"
#include "tests/common/check.h"

namespace flyx::server {

thread_local size_t serialized_bytes = 0;

std::string dump_json(const ojson& body) {
  auto out = body.dump(-1, ' ', false, ojson::error_handler_t::replace);
  serialized_bytes += out.size();
  return out;
}
std::string new_id(const char* prefix) { return std::string(prefix) + "test"; }
bool require_access(const Server&, const httplib::Request&, httplib::Response&, Access, const char*) { return true; }
int query_int(const httplib::Request&, const char*, int dflt, int, int) { return dflt; }

}  // namespace flyx::server

using flyx::ojson;
using flyx::server::RequestLog;
using flyx::server::dump_json;

namespace {

ojson record_one(const ojson& body) {
  RequestLog log(true);
  auto rec = log.start("chat", "id-1", "test-model", false, body, {});
  rec->finish();
  const auto snap = log.snapshot(10);
  const auto parsed = ojson::parse(snap.json_response(true));
  return parsed.at("requests").at(0).at("request");
}

}  // namespace

int main() {
  // 0. Documents' base64 (a data: URI of any type, OpenAI's bare file_data, Anthropic's source.data) is logged as a
  // placeholder, like an image's.
  {
    const std::string data(4000, 'A');
    ojson body = ojson::parse(R"({"messages": [{"role": "user", "content": [
      {"type": "file", "file": {"filename": "r.pdf", "file_data": ""}},
      {"type": "file", "file": {"filename": "s.pdf", "file_data": ""}},
      {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ""}}]}]})");
    auto& parts = body["messages"][0]["content"];
    parts[0]["file"]["file_data"] = "data:application/pdf;base64," + data;
    parts[1]["file"]["file_data"] = data;
    parts[2]["source"]["data"] = data;
    const ojson logged = record_one(body)["messages"][0]["content"];
    check(logged[0]["file"]["file_data"] == "<base64 application/pdf, 4000 chars>" &&
              logged[1]["file"]["file_data"] == "<base64 file, 4000 chars>" &&
              logged[2]["source"]["data"] == "<base64 application/pdf, 4000 chars>",
          "document payloads are logged as placeholders");
  }

  // 1. Disabled log and empty snapshots produce exact compact JSON.
  {
    RequestLog off(false);
    check(off.start("chat", "x", "m", false, ojson::object(), {}) == nullptr, "disabled log returns nullptr");
    check(off.snapshot(10).json_response(false) == "{\"enabled\":false,\"requests\":[]}",
          "disabled empty snapshot json");
    RequestLog on(true);
    check(on.snapshot(10).json_response(true) == "{\"enabled\":true,\"requests\":[]}", "enabled empty snapshot json");
  }

  // 2. Normal body under 256 KiB with escapes, control chars, multibyte UTF-8, invalid UTF-8, and scalars stays intact.
  {
    std::string all_bytes;
    for (int b = 0; b < 256; ++b) all_bytes.push_back(static_cast<char>(b));
    ojson body = {
        {"z_first", 1},
        {"a_second", all_bytes},
        {"utf8", "中文🙂\n\t\"\\\x01\x1f\x7f"},
        {"nums", ojson::array({0, -1, std::numeric_limits<int64_t>::min(), std::numeric_limits<uint64_t>::max(), 3.14159})},
        {"flags", ojson::array({true, false, nullptr})},
        {"key\"with\\esc\n", "val"},
    };
    const ojson got = record_one(body);
    const ojson want = ojson::parse(dump_json(body));
    check(dump_json(got) == dump_json(want), "normal body with all byte values, escapes, scalars keeps exact order");
  }

  // 3. Escaped length crossover: 10 strings fit unescaped at 16 KiB, exceed 256 KiB escaped -> clipped to 4 KiB.
  {
    std::string text;
    text.reserve(20500);
    for (int i = 0; i < 5100; ++i) text += "\"\\\n\t";
    text += "\xE7\xB5\x82";  // 終
    ojson probe = ojson::array();
    for (int i = 0; i < 10; ++i) probe.push_back({{"z", i}, {"a", text}, {"empty", ojson::object()}, {"flag", false}});
    ojson body = {{"model", "m"}, {"log_probe", probe}};
    const ojson got = record_one(body);
    const std::string want_a = RequestLog::clip(text, 4096);
    ojson want = body;
    for (auto& item : want["log_probe"]) item["a"] = want_a;
    check(dump_json(got) == dump_json(want), "escaped length picks 4 KiB cap and preserves key order");
  }

  // 4. Many short values exceeding 256 KiB stay intact up to 4 MiB.
  {
    ojson probe = ojson::array();
    for (int i = 0; i < 320; ++i) probe.push_back({{"name", "call"}, {"arguments", std::string(900, 'x')}});
    ojson body = {{"model", "m"}, {"log_probe", probe}};
    const ojson got = record_one(body);
    check(dump_json(got) == dump_json(body), "many short values exceeding 256 KiB stay intact");
  }

  // 5. Deeply nested JSON (> 64 levels) triggers depth truncation marker without stack overflow.
  {
    ojson nested = "leaf";
    for (int d = 0; d < 70; ++d) nested = ojson{{"n", std::move(nested)}};
    const ojson got = record_one(nested);
    const std::string wire = dump_json(got);
    check(wire.find("[truncated depth]") != std::string::npos && wire.find("leaf") == std::string::npos,
          "deep JSON truncates past max depth");
  }
  {
    ojson nested = 123;
    for (int d = 0; d < 65; ++d) nested = ojson::array({std::move(nested)});
    check(dump_json(record_one(nested)).find("[truncated depth]") != std::string::npos,
          "scalar array elements obey the same depth limit as strings and objects");
  }

  // 6. Oversized body (> 4 MiB even at 1 KiB cap) falls back to compact summary with exact serialized byte count.
  {
    ojson arr = ojson::array();
    const std::string item(1000, 'a');
    for (int i = 0; i < 4500; ++i) arr.push_back(item);
    ojson body = {{"model", "big-model"}, {"stream", true}, {"items", std::move(arr)}};
    const ojson got = record_one(body);
    const size_t exact_bytes = dump_json(body).size();
    check(got.value("_truncated", false) && got.value("bytes", size_t(0)) == exact_bytes &&
              got.value("model", std::string()) == "big-model" && got.value("stream", false),
          "oversized body emits compact summary with exact byte count");
  }

  // Serialize a long token prompt just once at submission. The handler can release its body before the reply.
  {
    using flyx::server::serialized_bytes;
    RequestLog log(true);
    const std::string text = R"("},"status":"forged","request":{")";
    ojson body = {{"prompt", std::vector<int>(65536, 12345)}, {"suffix", text}};
    serialized_bytes = 0;
    auto rec = log.start("completions", "token-ids", "m", true, body, {});
    check(serialized_bytes > RequestLog::kRequestBytes, "long prompt serialized on submission");
    body.clear();
    serialized_bytes = 0;
    rec->set_client_hints({{"label", text}});
    flyx::JobEvent done{flyx::JobEvent::kDone};
    done.result.usage.prompt_tokens = 65536;
    rec->see(done);
    rec->finish();
    check(serialized_bytes < RequestLog::kRequestBytes, "finish serializes only the reply and metadata");
    const auto parsed = ojson::parse(log.snapshot(1).json_response(true));
    const auto& row = parsed.at("requests").at(0);
    const auto& prompt = row.at("request").at("prompt");
    check(prompt.size() == 65536 && prompt.back() == 12345 && row.at("request").at("suffix") == text &&
              row.at("client_hints").at("label") == text && row.at("usage").at("prompt_tokens") == 65536 &&
              row.at("status") == "stop",
          "escaped request and response fields stay separate");
  }

  // A queued request's serialized body must never be published, even if its stream was visible.
  for (bool stream : {false, true}) {
    RequestLog log(true);
    auto rec = log.start("chat", "queued", "m", stream, {{"prompt", "private"}}, {}, std::make_shared<flyx::Job>());
    flyx::JobEvent ev{flyx::JobEvent::kError};
    ev.superseded = true;
    rec->see(ev);
    rec->finish();
    const auto snap = log.snapshot(1);
    if (!stream) {
      check(snap.entries.empty(), "unstarted non-stream request omitted");
      continue;
    }
    const auto parsed = ojson::parse(snap.json_response(true));
    const auto& row = parsed.at("requests").at(0);
    check(row.at("request").is_null() && row.at("status") == "cancelled" && row.at("cancel_reason") == "superseded",
          "unstarted stream keeps cancellation details but omits the prompt");
  }

  // 7. Ring eviction (kKept = 50), newest-first order, limit slicing, and concurrent writer/reader stress (TSan).
  {
    RequestLog log(true);
    for (int i = 0; i < 65; ++i) {
      auto rec = log.start("chat", "req-" + std::to_string(i), "m", false, {{"i", i}}, {});
      rec->finish();
    }
    const auto all = log.snapshot(RequestLog::kKept);
    const auto parsed = ojson::parse(all.json_response(true));
    check(parsed["requests"].size() == RequestLog::kKept && parsed["requests"][0]["id"] == "req-64" &&
              parsed["requests"][RequestLog::kKept - 1]["id"] == "req-15" && all.revision == 65,
          "ring keeps newest 50 entries in newest-first order");
    const auto top3 = log.snapshot(3);
    const auto parsed3 = ojson::parse(top3.json_response(true));
    check(parsed3["requests"].size() == 3 && parsed3["requests"][2]["id"] == "req-62", "snapshot limit slices newest");

    std::atomic<bool> done{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> writers, readers;
    for (int w = 0; w < 4; ++w) {
      writers.emplace_back([&, w] {
        ojson payload = {{"worker", w}, {"text", std::string(4096, 'k')}};
        for (int i = 0; i < 40; ++i) {
          auto rec = log.start("messages", "w" + std::to_string(w) + "-" + std::to_string(i), "m", true, payload, {});
          rec->finish();
        }
      });
    }
    for (int r = 0; r < 2; ++r) {
      readers.emplace_back([&] {
        while (!done.load(std::memory_order_relaxed)) {
          const auto snap = log.snapshot(10);
          const std::string wire = snap.json_response(true);
          const auto j = ojson::parse(wire, nullptr, false);
          if (j.is_discarded() || !j.contains("requests") || !j["requests"].is_array())
            bad.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (auto& w : writers) w.join();
    done.store(true, std::memory_order_relaxed);
    for (auto& r : readers) r.join();
    check(bad.load() == 0, "concurrent RequestLog writers and readers produce valid JSON");
  }

  // A finished request's images, the GPU's memory having capped one of them: their tokens beside the uncapped ones,
  // under usage; a request without images has no such field.
  for (const bool with_images : {true, false}) {
    RequestLog log(true);
    auto rec = log.start("chat", "img-1", "m", false, ojson::object(), {});
    flyx::JobEvent done{flyx::JobEvent::kDone};
    done.result.usage.prompt_tokens = 1300;
    if (with_images) done.result.images = {2, 1, 1269 + 64, 2006 + 64};
    rec->see(done);
    rec->finish();
    const auto usage = ojson::parse(log.snapshot(1).json_response(true))["requests"][0]["usage"];
    if (with_images)
      check(usage["prompt_tokens"] == 1300 && usage["images"] == ojson({{"count", 2}, {"capped", 1}, {"tokens", 1333},
                                                                         {"tokens_uncapped", 2070}}),
            "the request log gives a request's image tokens beside the uncapped ones: " + usage.dump());
    else
      check(!usage.contains("images"), "a request without images has no usage.images");
  }

  // If-None-Match ETag matching: weak tags, comma inside opaque tag, wildcard with trailing whitespace or in a list.
  {
    using flyx::server::matches_etag;
    check(matches_etag("\"abc\"", "\"abc\""), "exact etag matches");
    check(matches_etag("W/\"abc\"", "\"abc\""), "weak etag matches");
    check(matches_etag("\"x,y\", \"abc\"", "\"abc\""), "etag list with comma inside quoted tag matches");
    check(matches_etag("*", "\"abc\""), "bare wildcard etag matches");
    check(matches_etag("* ", "\"abc\""), "wildcard etag with trailing space matches");
    check(matches_etag("*, \"other\"", "\"abc\""), "wildcard etag in list matches");
    check(!matches_etag("*foo", "\"abc\""), "malformed *foo does not match wildcard");
    check(!matches_etag("\"other\"", "\"abc\""), "mismatched etag does not match");
  }

  return flyx::test::finish("request_log_test");
}
