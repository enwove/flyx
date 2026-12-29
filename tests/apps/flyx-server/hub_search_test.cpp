// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// apps/flyx-server/hub_search: GET /v1/hub/search's pages for a query against a stand-in Hub of two streams (its
// repositories with GGUF files, and all of them with their configs): every page the next of each, the safetensors
// drafters among the second beside the first's repositories whatever words the query has, each repository once, the
// pages walked by their cursors to the end of both, a drafter stream the Hub does not answer leaving the GGUF one.
// And its pages without a query: the repositories of the architectures asked for, picked out of the Hub's batches.
#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/hub_search.h"
#include "tests/common/check.h"

using flyx::hub::Found;
using flyx::server::HubSearchFn;

namespace {

Found repo(const std::string& id, const std::string& arch = "", bool drafter = false) {
  Found f;
  f.id = id;
  f.architecture = arch;
  f.is_drafter = drafter;
  return f;
}

// A stream's pages, by the cursor that asks for each ("" the first), and the cursor after it ("" at the end).
using Pages = std::map<std::string, std::pair<std::vector<Found>, std::string>>;

struct StandIn {
  Pages gguf, all;
  bool all_fails = false, gguf_fails = false;
  std::mutex mu;
  std::vector<std::string> asked;  // "gguf:CURSOR" / "all:CURSOR", with the limit and query checked
  int limit = 0;
  std::string query;

  HubSearchFn fn() {
    return [this](const std::string& q, const std::string&, int n, std::vector<Found>* out, std::string* err,
                  const std::string& cursor, std::string* next, bool gguf_only, flyx::hub::HubOutcome* outcome) {
      {
        std::lock_guard<std::mutex> lock(mu);
        asked.push_back(std::string(gguf_only ? "gguf:" : "all:") + cursor);
        limit = n, query = q;
      }
      if (gguf_only ? gguf_fails : all_fails) {
        if (outcome) *outcome = {flyx::hub::HubError::kRateLimited, gguf_only ? "30" : "7"};
        return *err = std::string("the Hub answered 429 (") + (gguf_only ? "gguf" : "all") + ")", false;
      }
      const Pages& pages = gguf_only ? gguf : all;
      const auto it = pages.find(cursor);
      if (it == pages.end()) return *err = "no such page: " + cursor, false;
      *out = it->second.first;
      *next = it->second.second;
      return true;
    };
  }
};

std::vector<std::string> ids(const std::vector<Found>& found) {
  std::vector<std::string> out;
  for (const Found& f : found) out.push_back(f.id);
  return out;
}

std::string joined(const std::vector<std::string>& v) {
  std::string s;
  for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
  return s;
}

// Without a query: five batches of the Hub's, the repositories of the architectures asked for among them.
void browse() {
  StandIn hub;
  hub.gguf = {{"", {{repo("a/1", "qwen35"), repo("a/2", "llama"), repo("a/3", "qwen35"), repo("a/4", "gemma4")}, "b2"}},
              {"b2", {{repo("a/5", "llama")}, "b3:x"}},
              {"b3:x", {{repo("a/6", "gemma4"), repo("a/7", "qwen35")}, "b4"}},
              {"b4", {{repo("a/8", "llama")}, "b5"}},
              {"b5", {{repo("a/9", "qwen35")}, ""}}};
  const std::set<std::string> both = {"qwen35", "gemma4"};
  std::vector<Found> found;
  std::string next, err;
  flyx::hub::HubOutcome outcome;
  const auto page = [&](const std::set<std::string>& architectures, int limit, std::string cursor) {
    found.clear(), next.clear(), err.clear(), hub.asked.clear(), outcome = {};
    return flyx::server::browse_page(hub.fn(), architectures, "trending", limit, cursor, &found, &next, &err, &outcome);
  };
  std::vector<std::string> walked, cursors;
  bool ok = true;
  for (std::string cursor; ok && cursors.size() < 10; cursor = next) {
    ok = page(both, 2, cursor) && found.size() <= 2;
    for (const std::string& id : ids(found)) walked.push_back(id);
    cursors.push_back(next);
    if (next.empty()) break;
  }
  check(ok && walked == std::vector<std::string>{"a/1", "a/3", "a/4", "a/6", "a/7", "a/9"},
        "browsing: each repository of the architectures once, in the Hub's order: " + joined(walked));
  check(cursors == std::vector<std::string>{"2:", "1:b3:x", ""},
        "a cursor is the batch to go on from and how many of its repositories were shown: " + joined(cursors));
  check(hub.limit == 100 && hub.query.empty() &&
            hub.asked == std::vector<std::string>{"gguf:b3:x", "gguf:b4", "gguf:b5"},
        "whole batches asked for, of the GGUF repositories: " + joined(hub.asked));

  ok = page({"gemma4"}, 20, "");
  check(ok && ids(found) == std::vector<std::string>{"a/4", "a/6"} && next == "0:b5" && hub.asked.size() == 4,
        "a page asks for four batches at most, and the next goes on after them: " + next);
  ok = page({"gemma4"}, 20, next);
  check(ok && found.empty() && next.empty(), "the last batch without a match: an empty page, and no other after it");

  ok = page(both, 1, "b3:x");
  check(!ok && hub.asked == std::vector<std::string>{"gguf:x"},
        "a cursor's text up to its first colon is the count, no part of the Hub's cursor: " + joined(hub.asked));
  ok = page(both, 1, "b4");
  check(ok && ids(found) == std::vector<std::string>{"a/9"} && next.empty() && hub.asked.front() == "gguf:b4",
        "one without a colon is the Hub's own");

  const auto second = hub.gguf.extract("b2");  // the Hub fails after the first batch
  ok = page(both, 20, "");
  check(ok && ids(found) == std::vector<std::string>{"a/1", "a/3", "a/4"} && next == "0:b2",
        "a later batch unanswered ends the page, what it found standing, and the next asks for it again: " + next);
  ok = page(both, 20, next);
  check(!ok && found.empty() && hub.asked == std::vector<std::string>{"gguf:b2"},
        "still unanswered, it fails the page that begins with it: " + joined(hub.asked));
  hub.gguf[second.key()] = second.mapped();
  ok = page(both, 20, "0:b2");
  check(ok && ids(found) == std::vector<std::string>{"a/6", "a/7", "a/9"} && next.empty(),
        "answered again, the list goes on where it stopped: " + joined(ids(found)));
  hub.gguf_fails = true;
  ok = page(both, 20, "");
  check(!ok && found.empty() && outcome.error == flyx::hub::HubError::kRateLimited && outcome.retry_after == "30",
        "the first unanswered fails it with the Hub's error: " + err);
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  StandIn hub;
  // The GGUF stream: models, and a GGUF drafter (architecture dflash: the Hub says it is one), over two pages.
  hub.gguf = {{"", {{repo("acme/Model-GGUF", "qwen35"), repo("acme/Model-DFlash2-GGUF", "dflash", true)}, "g2"}},
              {"g2", {{repo("acme/Model-Q8-GGUF", "qwen35")}, ""}}};
  // Every repository, with its config: the same GGUF ones again, a safetensors drafter (no GGUF architecture, a config
  // the Hub module reads as a drafter's), repositories that are neither, over three pages.
  hub.all = {{"", {{repo("acme/Model-GGUF", "qwen35"), repo("acme/Model-EAGLE4", "", true),
                    repo("acme/Model-DFlash2-GGUF", "dflash", true), repo("acme/Model-safetensors")},
                   "a2"}},
             {"a2", {{repo("other/Model-DSpine", "", true), repo("acme/Model-AWQ")}, "a3"}},
             {"a3", {{repo("acme/Model-DFlash", "", true)}, ""}}};
  std::vector<std::vector<std::string>> pages;
  std::string cursor, next, err;
  std::vector<Found> found;
  bool ok = true;
  for (int i = 0; ok && i < 10; ++i) {
    ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, cursor, &found, &next, &err, nullptr);
    if (ok) pages.push_back(ids(found));
    if (next.empty()) break;
    cursor = next;
  }
  check(ok && next.empty() && pages.size() == 3, "the pages walk both streams to their end: " + err);
  check(pages.size() == 3 &&
            pages[0] == std::vector<std::string>{"acme/Model-GGUF", "acme/Model-DFlash2-GGUF", "acme/Model-EAGLE4"} &&
            pages[1] == std::vector<std::string>{"acme/Model-Q8-GGUF", "other/Model-DSpine"} &&
            pages[2] == std::vector<std::string>{"acme/Model-DFlash"},
        "a page: the GGUF stream's repositories, then the safetensors drafters, the GGUF ones not twice: " +
            (pages.empty() ? std::string() : joined(pages[0])));
  std::set<std::string> all_ids;
  size_t shown = 0;
  for (const auto& p : pages) shown += p.size(), all_ids.insert(p.begin(), p.end());
  check(shown == all_ids.size() && shown == 6, "every repository once across the pages");
  check(hub.limit == 20 && hub.query == "acme model",
        "each stream asked for the page's limit and the query as it is (no words of a drafter in it)");
  check(hub.asked.size() == 5, "five requests: three of the unfiltered stream, two of the GGUF one, none past an end (" +
                                   joined(hub.asked) + ")");

  // The drafter stream unanswered: the page keeps the GGUF repositories, and its cursor resumes the GGUF stream alone.
  hub.all_fails = true;
  hub.asked.clear();
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"acme/Model-GGUF", "acme/Model-DFlash2-GGUF"} && !next.empty(),
        "an unanswered drafter stream leaves the page its GGUF repositories");
  ok = ok && flyx::server::search_page(hub.fn(), "acme model", "trending", 20, next, &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"acme/Model-Q8-GGUF"} && next.empty() &&
            hub.asked.back() == "gguf:g2",
        "and ends that stream: the next page asks the GGUF stream alone");
  hub.all_fails = false;

  // The GGUF stream unanswered: the page fails with the Hub's reason.
  hub.gguf_fails = true;
  err.clear();
  flyx::hub::HubOutcome outcome;
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, &outcome);
  check(!ok && err == "the Hub answered 429 (gguf)" && outcome.error == flyx::hub::HubError::kRateLimited &&
            outcome.retry_after == "30",
        "an unanswered GGUF stream fails the page with its error: " + err);
  hub.gguf_fails = false;

  // The GGUF stream at its end and the drafter stream unanswered: its error (Retry-After kept), not an empty last
  // page, so the same cursor can be asked again.
  const std::string drafters_only = R"({"v":1,"d":"a2"})";
  hub.all_fails = true;
  outcome = {};
  err.clear();
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, drafters_only, &found, &next, &err, &outcome);
  check(!ok && err == "the Hub answered 429 (all)" && outcome.error == flyx::hub::HubError::kRateLimited &&
            outcome.retry_after == "7" && found.empty() && next.empty(),
        "the only stream left unanswered fails the page with its error: " + err);
  hub.all_fails = false;
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, drafters_only, &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"other/Model-DSpine"} && next == R"({"d":"a3","v":1})",
        "and the same cursor asked again goes on: " + next);

  // A cursor of this search's version that is not one fails as a bad request; an object of another shape (an older
  // server's, the Hub's) is the Hub's own cursor, the GGUF stream's alone.
  for (const std::string bad : {R"({"v":1})", R"({"v":1,"g":""})", R"({"v":1,"g":5})", R"({"v":2,"g":"g2"})",
                                R"({"v":1,"g":"g2","page":2})", R"({"v":1,"g":"g2","x":""})"}) {
    outcome = {};
    hub.asked.clear();
    ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, bad, &found, &next, &err, &outcome);
    check(!ok && outcome.error == flyx::hub::HubError::kInvalidName && hub.asked.empty(),
          "a malformed cursor of this search's is refused, the Hub not asked: " + bad);
  }
  hub.gguf[R"({"page":2})"] = {{repo("acme/Legacy-GGUF", "qwen35")}, ""};
  hub.asked.clear();
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, R"({"page":2})", &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"acme/Legacy-GGUF"} &&
            hub.asked == std::vector<std::string>{R"(gguf:{"page":2})"},
        "an object that is not this search's cursor goes to the GGUF stream as it is (" + joined(hub.asked) + ")");

  // An exact name's repository a first page showed (hub_routes.cpp's lookup) on no page after it, whichever stream
  // lists it there, the exclusion carried to the end.
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, nullptr);
  next = flyx::server::cursor_excluding(next, "acme/Model-Q8-GGUF");
  std::vector<std::string> later;
  for (int i = 0; ok && !next.empty() && i < 10; ++i) {
    const std::string at = next;
    ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, at, &found, &next, &err, nullptr);
    for (const std::string& id : ids(found)) later.push_back(id);
    if (!next.empty() && next.find(R"("x":"acme/Model-Q8-GGUF")") == std::string::npos) ok = false;
  }
  check(ok && later == std::vector<std::string>{"other/Model-DSpine", "acme/Model-DFlash"},
        "the exact name's repository on no later page, the exclusion in every cursor: " + joined(later));
  // The exact name typed in another case than the Hub's ID (the Hub resolves either): a first page holding the Hub's
  // spelling does not add the lookup's again (repo_key), and the exclusion, carried as typed, holds on page two.
  check(flyx::server::repo_key("ACME/Model-Q8-GGUF") == flyx::server::repo_key("acme/model-q8-gguf") &&
            flyx::server::repo_key("acme/Model-Q8-GGUF") == "acme/model-q8-gguf",
        "a repository's key ignores the case of its letters");
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, nullptr);
  next = flyx::server::cursor_excluding(next, "ACME/MODEL-Q8-GGUF");
  ok = ok && flyx::server::search_page(hub.fn(), "acme model", "trending", 20, next, &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"other/Model-DSpine"},
        "an exact name typed in another case is still on no later page: " + joined(ids(found)));
  hub.gguf[""].first.push_back(repo("ACME/MODEL-GGUF", "qwen35"));  // the Hub giving one repository twice in two cases
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, nullptr);
  const std::vector<std::string> page_one = ids(found);
  check(ok && std::count(page_one.begin(), page_one.end(), "ACME/MODEL-GGUF") == 0 &&
            std::count(page_one.begin(), page_one.end(), "acme/Model-GGUF") == 1,
        "and on one page a repository is once whatever its case: " + joined(page_one));
  hub.gguf[""].first.pop_back();
  check(flyx::server::cursor_excluding("", "acme/Model-Q8-GGUF").empty() &&
            flyx::server::cursor_excluding("g2", "acme/Model-Q8-GGUF") == "g2",
        "nothing to exclude from where there is no page after, or from the Hub's own cursor");

  // A cursor that is not a page's (the Hub's own, as an older server gave): the GGUF stream from it, alone.
  hub.asked.clear();
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "g2", &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"acme/Model-Q8-GGUF"} && next.empty() &&
            hub.asked == std::vector<std::string>{"gguf:g2"},
        "the Hub's own cursor resumes the GGUF stream alone (" + joined(hub.asked) + ")");

  // No GGUF repository matches: the drafters alone (the query naming a drafter's model, say).
  hub.gguf = {{"", {{}, ""}}};
  ok = flyx::server::search_page(hub.fn(), "acme model", "trending", 20, "", &found, &next, &err, nullptr);
  check(ok && ids(found) == std::vector<std::string>{"acme/Model-EAGLE4"} && !next.empty(),
        "no GGUF match: the safetensors drafters still found, and the drafter stream goes on");
  browse();
  return flyx::test::finish("hub_search_test");
}
