// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hugging Face Hub HTTP API queries (describe) and multi-connection resumable blob transfers (fetch).
// A file being fetched is blobs/<id>.flyx-part with a map of the pieces that came (<part>.map, a byte a piece),
// so a fetch cut short goes on where it stopped; huggingface_hub's own partial files (<id>.incomplete) are untouched.
#include "core/hub/hub_internal.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>

#include "core/hub/sha256.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/os/http.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "nlohmann/json.hpp"

namespace flyx::hub {

namespace fs = std::filesystem;
using os::from_path;
using os::to_path;

namespace {

// 16 connections of 32 MB pieces: 734 MB/s from the Hub to a 9 Gbit/s machine where huggingface_hub fetched 430 MB/s;
// 32 connections, 928 MB/s, ask a lot of a home router for the last 25%.
constexpr uint64_t kPiece = uint64_t(32) << 20;
constexpr int kConnections = 16;
constexpr int kAttempts = 5;

struct Meter {  // bytes of all the files of one fetch, for its progress reports
  ProgressFn fn;
  std::atomic<uint64_t> done{0};
  uint64_t total = 0;
  std::string file;
  bool fetched = false;  // a file is being, or was, fetched (Progress::fetched)
  double last_ms = 0, rate = 0;
  uint64_t last_bytes = 0;
  void report(bool checking, bool force = false) {
    const double now = os::now_ms();
    if (!fn || (!force && now - last_ms < 250)) return;
    const uint64_t d = done.load();
    if (last_ms > 0 && now > last_ms) {
      const double r = double(d - std::min(d, last_bytes)) * 1000 / (now - last_ms);
      rate = rate > 0 ? 0.7 * rate + 0.3 * r : r;
    }
    last_ms = now, last_bytes = d;
    fn(Progress{file, d, total, rate, checking, fetched});
  }
};

// Other flyx processes may be using the same partial file. The owner holds this blob's lock through verification
// and publication; a waiting caller can cancel without changing what the owner has downloaded.
bool lock_blob(os::FileLock& lock, const std::atomic<bool>* stop, std::string* err) {
  for (;;) {
    if (stop && stop->load()) return *err = "stopped", false;
    const auto result = lock.try_lock(err);
    if (result != os::FileLock::Result::kBusy) return result == os::FileLock::Result::kLocked;
    os::sleep_ms(100);
  }
}

struct PartialBlob {
  PartialBlob(const fs::path& blob, uint64_t size)
      : data(fs::path(blob).concat(".flyx-part")), map(fs::path(blob).concat(".flyx-part.map")),
        bytes(size), pieces(size ? size_t((size - 1) / kPiece + 1) : 1) {}
  fs::path data, map;
  uint64_t bytes;
  size_t pieces;
  bool can_resume() const { return detail::has_size(data, bytes) && detail::has_size(map, pieces); }
  uint64_t completed(const std::vector<char>& flags) const {
    uint64_t kept = 0;
    for (size_t i = 0; i < flags.size(); ++i)
      if (flags[i]) kept += std::min(kPiece, bytes - uint64_t(i) * kPiece);
    return kept;
  }
  // The disk room the rest of a resumed fetch takes: the file's length less what the partial file holds on disk
  // already, its pieces in or, where more, its clusters: fetch_blob makes it the file's length before the first
  // piece, which allocates all of it on NTFS (an ordinary file there), so the pieces to come are written in place.
  // A sparse file (POSIX's ftruncate) or a compressed one holds less: its pieces in, as before.
  uint64_t room_needed() const {
    if (!can_resume()) return bytes;  // not resumed: fetch_blob deletes it and starts over
    std::vector<char> flags(pieces);
    std::ifstream in(map, std::ios::binary);
    if (!in.read(flags.data(), std::streamsize(flags.size()))) return bytes;
    return bytes - std::max(completed(flags), std::min(bytes, os::disk_bytes(from_path(data))));
  }
};

struct Missing {
  const RepoFile* file;
  fs::path blob;
};

// Check on the first blob we have to fetch. A concurrent download may already have reserved its disk space.
bool cache_has_room(const Repo& r, const fs::path& blobs, const std::vector<Missing>& missing, std::string* err) {
  std::error_code ec;
  const auto room = fs::space(blobs, ec);
  if (ec || room.available == static_cast<uintmax_t>(-1)) return true;  // the system does not say
  std::vector<detail::BlobFile> files;
  for (const auto& [file, blob] : missing) files.push_back({blob, file->size});
  return detail::has_room(r.id, files, room.available, err);
}

// The Hub answers a file's address with a redirect to its storage, a signed address: asked for once here, the
// pieces then go there directly (two hops a piece were half a small piece's time), without the token, which is
// the Hub's own.  Only its one byte is read: an answer of another status (a server that ignores the range sends the
// whole file with 200) is cut off at once.
std::string probe_direct_url(const std::string& url, const std::vector<std::string>& headers,
                             const std::atomic<bool>* stop) {
  os::HttpClient probe;
  os::HttpGet g;
  g.url = url, g.headers = headers, g.ranged = true, g.first = 0, g.last = 0;
  int status = 0;
  std::string e, where;
  const auto one_byte = [&](int code, const char*, size_t) { return code == 206 && !(stop && stop->load()); };
  if (probe.get(g, one_byte, &status, &e, &where) && status == 206 && where != url) return where;
  return "";
}

// Multi-connection piece download with pipelined sequential SHA-256 verification.
struct BlobTransfer {
  BlobTransfer(const RepoFile& f, std::string u, std::vector<std::string> h, size_t pieces, Meter* m,
               const std::atomic<bool>* s)
      : file(f), url(std::move(u)), headers(std::move(h)), done(pieces, 0), meter(m), stop(s) {}

  const RepoFile& file;
  std::string url;
  std::vector<std::string> headers;
  std::string direct;
  os::RandomAccessFile out, map;
  std::vector<char> done;
  Meter* meter = nullptr;
  const std::atomic<bool>* stop = nullptr;

  std::atomic<bool> direct_ok{false};
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::string first_error;
  std::string digest;

  bool cancelled() const { return stop && stop->load(); }
  bool stopped() const { return failed.load() || cancelled(); }

  void fail(const std::string& e) {
    std::lock_guard<std::mutex> lock(mu);
    if (!failed.exchange(true)) first_error = e;
    cv.notify_all();
  }

  void download_piece(os::HttpClient& client, size_t i) {
    const uint64_t a = uint64_t(i) * kPiece, b = std::min(file.size, a + kPiece) - 1;
    std::string last;
    bool ok = file.size == 0;
    for (int attempt = 0; attempt < kAttempts && !ok && !stopped(); ++attempt) {
      if (attempt > 0)
        for (int t = 0; t < (5 << attempt) && !stopped(); ++t) os::sleep_ms(200);
      const bool to_storage = direct_ok.load();
      os::HttpGet g;
      g.url = to_storage ? direct : url, g.ranged = true, g.first = a, g.last = b;
      if (!to_storage) g.headers = headers;
      uint64_t at = a;
      int status = 0;
      std::string e, werr;
      const bool whole = a == 0 && b + 1 == file.size;
      bool ignored_range = false;  // the whole file came for a part of it (200): not read on, nor asked again
      const bool got = client.get(
          g,
          [&](int code, const char* data, size_t n) {
            if (cancelled()) return false;
            if (code == 200 && !whole) return ignored_range = true, false;
            if (code != 206 && !(code == 200 && whole)) return true;  // an error page: not written
            if (at + n > b + 1 || !out.write_at(at, data, n, &werr)) return false;
            at += n;
            meter->done += n;
            return true;
          },
          &status, &e);
      if (got && (status == 206 || (status == 200 && whole)) && at == b + 1) {
        ok = true;
        break;
      }
      meter->done -= at - a;  // what this attempt counted
      if (!werr.empty()) return fail(werr);
      if (ignored_range)
        return fail(file.path + ": the server answered a request for part of it with status 200, not 206: a mirror "
                    "that does not serve ranges, which a file of more than " + std::to_string(kPiece >> 20) +
                    " MB is fetched in, or a page put in its place (a network's sign-in page)");
      if (to_storage && got && (status == 401 || status == 403 || status == 410)) {  // the signature ran out
        direct_ok = false;
        --attempt;
        continue;
      }
      last = got ? file.path + ": the Hub answered " + std::to_string(status) : file.path + ": " + e;
      if (got && (status == 401 || status == 403 || status == 404 || status == 200)) break;  // no point repeating
    }
    if (!ok) return stopped() ? void() : fail(last);
    static const char one = 1;
    std::string merr;
    if (!map.write_at(i, &one, 1, &merr)) return fail(merr);
    std::lock_guard<std::mutex> lock(mu);
    done[i] = 1;
    cv.notify_all();
  }

  void run_worker() {
    os::HttpClient client;  // its connection kept from piece to piece
    for (size_t i; (i = next++) < done.size() && !stopped();) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (done[i]) continue;
      }
      download_piece(client, i);
    }
  }

  void run_hasher() {
    Sha256 h;
    std::vector<char> buf(size_t(8) << 20);
    for (size_t i = 0; i < done.size(); ++i) {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return done[i] || failed.load() || cancelled(); });
        if (!done[i]) return;
      }
      const uint64_t a = uint64_t(i) * kPiece, e = std::min(file.size, a + kPiece);
      for (uint64_t at = a; at < e;) {
        if (stopped()) return;
        const size_t n = size_t(std::min<uint64_t>(buf.size(), e - at));
        std::string rerr;
        if (!out.read_at(at, buf.data(), n, &rerr)) return fail(rerr);
        h.update(buf.data(), n);
        at += n;
      }
    }
    digest = h.hex();
  }
};

// Whether the bytes at `p` hash to `sha256` (the Hub's, lowercase); false where they cannot be read or `stop` came.
bool hashes_to(const fs::path& p, const std::string& sha256, const std::atomic<bool>* stop) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return false;
  Sha256 h;
  std::vector<char> buf(size_t(8) << 20);
  while (in.read(buf.data(), std::streamsize(buf.size())) || in.gcount() > 0) {
    if (stop && stop->load()) return false;
    h.update(buf.data(), size_t(in.gcount()));
  }
  return !in.bad() && h.hex() == sha256;
}

// A snapshot entry holding a file's bytes with no blob beside it (huggingface_hub moves the blob there where it can
// make no link): where its SHA-256 is the Hub's, it becomes the blob, not fetched again.  Under the blob's lock the
// entry is staged beside the blob (a hard link to it, else a copy), the staged file hashed and renamed to the blob:
// what becomes the blob is what was hashed, whatever replaces the entry meanwhile.
bool adopt(const fs::path& dst, const RepoFile& f, const fs::path& blob, const std::atomic<bool>* stop) {
  std::error_code ec;
  if (f.sha256.empty() || fs::is_symlink(dst, ec) || ec || !detail::has_size(dst, f.size)) return false;
  const fs::path staged = fs::path(blob).concat(".flyx-adopt");
  fs::remove(staged, ec);
  ec.clear();
  fs::create_hard_link(dst, staged, ec);
  if (ec) ec.clear(), fs::copy_file(dst, staged, ec);
  // Not a link (where the entry became one before it was linked, POSIX links the link): only a file is the blob.
  const bool ok = !ec && !fs::is_symlink(staged, ec) && !ec && detail::has_size(staged, f.size) &&
                  hashes_to(staged, detail::lower(f.sha256), stop) && (fs::rename(staged, blob, ec), !ec);
  if (!ok) fs::remove(staged, ec);
  return ok;
}

// One file into blobs/<id>: its pieces over several connections, each written where it belongs, the hash following
// the pieces in order as they complete.
bool fetch_blob(const Repo& r, const RepoFile& f, const fs::path& blob, Meter* meter, const std::atomic<bool>* stop,
                std::string* err) {
  const PartialBlob partial(blob, f.size);
  std::error_code ec;
  if (!partial.can_resume()) fs::remove(partial.data, ec), fs::remove(partial.map, ec);  // unknown state: start over

  const auto ep = resolve_endpoint();
  BlobTransfer tx(f, ep.value + "/" + r.id + "/resolve/" + r.commit + "/" + detail::url_path(f.path),
                  detail::auth_headers(ep), partial.pieces, meter, stop);
  if (!tx.out.open(from_path(partial.data), f.size, err) ||
      !tx.map.open(from_path(partial.map), partial.pieces, err) ||
      !tx.map.read_at(0, tx.done.data(), partial.pieces, err))
    return false;
  const size_t missing = size_t(std::count(tx.done.begin(), tx.done.end(), 0));
  meter->done += partial.completed(tx.done);
  if (missing && f.size > kPiece && !tx.cancelled()) {
    tx.direct = probe_direct_url(tx.url, tx.headers, stop);
    tx.direct_ok = !tx.direct.empty();
  }

  std::vector<std::thread> pool;
  for (size_t k = 0; k < std::min<size_t>(kConnections, missing); ++k) pool.emplace_back([&] { tx.run_worker(); });
  std::thread hashing;
  if (!f.sha256.empty()) hashing = std::thread([&] { tx.run_hasher(); });
  for (bool all_in = false; !all_in;) {
    {
      std::unique_lock<std::mutex> lock(tx.mu);
      all_in = tx.cv.wait_for(lock, std::chrono::milliseconds(250), [&] {
        return tx.stopped() || std::all_of(tx.done.begin(), tx.done.end(), [](char d) { return d != 0; });
      });
    }
    meter->report(false);
  }
  for (auto& t : pool) t.join();
  {
    std::lock_guard<std::mutex> lock(tx.mu);
    tx.cv.notify_all();
  }
  meter->report(true, true);
  if (hashing.joinable()) hashing.join();
  if (tx.failed) return *err = tx.first_error, false;
  if (tx.cancelled()) return *err = "stopped", false;
  if (!f.sha256.empty() && tx.digest != detail::lower(f.sha256)) {
    tx.out.close(), tx.map.close();
    fs::remove(partial.data, ec), fs::remove(partial.map, ec);
    meter->done -= f.size;
    return *err = f.path + ": what came does not match the Hub's sha256 (deleted; fetch it again)", false;
  }
  tx.out.close(), tx.map.close();
  fs::rename(partial.data, blob, ec);
  if (ec) return *err = from_path(blob) + ": " + ec.message(), false;
  fs::remove(partial.map, ec);
  return true;
}

// A field of one of the Hub's JSON answers, or `dflt` when it is absent or of another type.
std::string str_field(const nlohmann::json& o, const char* k, const std::string& dflt = "") {
  const auto it = o.find(k);
  return (it != o.end() && it->is_string()) ? it->get<std::string>() : dflt;
}
uint64_t u64_field(const nlohmann::json& o, const char* k, uint64_t dflt = 0) {
  const auto it = o.find(k);
  if (it == o.end()) return dflt;
  if (it->is_number_unsigned()) return it->get<uint64_t>();
  if (it->is_number_integer() && it->get<int64_t>() >= 0) return static_cast<uint64_t>(it->get<int64_t>());
  return dflt;
}
// "gated" is false, or the way the repository's terms are accepted ("auto", "manual").
bool gated_field(const nlohmann::json& o) {
  const auto it = o.find("gated");
  return it != o.end() && (it->is_string() || (it->is_boolean() && it->get<bool>()));
}

bool is_digits(std::string_view s) {
  if (s.empty()) return false;
  for (char c : s)
    if (c < '0' || c > '9') return false;
  return true;
}

bool valid_hms(std::string_view s) {
  if (s.size() != 8 || s[2] != ':' || s[5] != ':') return false;
  if (!is_digits(s.substr(0, 2)) || !is_digits(s.substr(3, 2)) || !is_digits(s.substr(6, 2))) return false;
  const int hh = (s[0] - '0') * 10 + (s[1] - '0');
  const int mm = (s[3] - '0') * 10 + (s[4] - '0');
  const int ss = (s[6] - '0') * 10 + (s[7] - '0');
  return hh <= 23 && mm <= 59 && ss <= 60;
}

bool valid_day3(std::string_view s) {
  return s == "Mon" || s == "Tue" || s == "Wed" || s == "Thu" || s == "Fri" || s == "Sat" || s == "Sun";
}

bool valid_day_long(std::string_view s) {
  return s == "Monday" || s == "Tuesday" || s == "Wednesday" || s == "Thursday" || s == "Friday" ||
         s == "Saturday" || s == "Sunday";
}

bool valid_month(std::string_view s) {
  return s == "Jan" || s == "Feb" || s == "Mar" || s == "Apr" || s == "May" || s == "Jun" ||
         s == "Jul" || s == "Aug" || s == "Sep" || s == "Oct" || s == "Nov" || s == "Dec";
}

bool valid_http_date(std::string_view s) {
  // IMF-fixdate: "Sun, 06 Nov 1994 08:49:37 GMT" (29 chars)
  if (s.size() == 29 && valid_day3(s.substr(0, 3)) && s.substr(3, 2) == ", " && is_digits(s.substr(5, 2)) &&
      s[7] == ' ' && valid_month(s.substr(8, 3)) && s[11] == ' ' && is_digits(s.substr(12, 4)) && s[16] == ' ' &&
      valid_hms(s.substr(17, 8)) && s.substr(25, 4) == " GMT") {
    const int d = (s[5] - '0') * 10 + (s[6] - '0');
    return d >= 1 && d <= 31;
  }
  // Obsolete asctime-date: "Sun Nov  6 08:49:37 1994" (24 chars)
  if (s.size() == 24 && valid_day3(s.substr(0, 3)) && s[3] == ' ' && valid_month(s.substr(4, 3)) && s[7] == ' ' &&
      (s[8] == ' ' || (s[8] >= '0' && s[8] <= '9')) && (s[9] >= '0' && s[9] <= '9') && s[10] == ' ' &&
      valid_hms(s.substr(11, 8)) && s[19] == ' ' && is_digits(s.substr(20, 4))) {
    const int d = (s[8] == ' ' ? 0 : (s[8] - '0') * 10) + (s[9] - '0');
    return d >= 1 && d <= 31;
  }
  // Obsolete rfc850-date: "Sunday, 06-Nov-94 08:49:37 GMT"
  const size_t comma = s.find(", ");
  if (comma != std::string_view::npos && valid_day_long(s.substr(0, comma))) {
    const std::string_view rest = s.substr(comma + 2);
    if (rest.size() == 22 && is_digits(rest.substr(0, 2)) && rest[2] == '-' && valid_month(rest.substr(3, 3)) &&
        rest[6] == '-' && is_digits(rest.substr(7, 2)) && rest[9] == ' ' && valid_hms(rest.substr(10, 8)) &&
        rest.substr(18, 4) == " GMT") {
      const int d = (rest[0] - '0') * 10 + (rest[1] - '0');
      return d >= 1 && d <= 31;
    }
  }
  return false;
}

bool set_outcome(HubOutcome* outcome, HubError err, std::string retry_after = {}) {
  if (outcome) {
    outcome->error = err;
    outcome->retry_after = err == HubError::kRateLimited ? std::move(retry_after) : std::string();
  }
  return false;
}

HubError error_for_status(int status) {
  if (status == 404) return HubError::kNotFound;
  if (status == 401 || status == 403) return HubError::kUnauthorized;
  if (status == 429) return HubError::kRateLimited;
  return HubError::kUnreachable;
}

std::vector<std::string> config_architectures(const nlohmann::json& j) {
  std::vector<std::string> out;
  if (const auto cfg = j.find("config"); cfg != j.end() && cfg->is_object()) {
    if (const auto arch = cfg->find("architectures"); arch != cfg->end() && arch->is_array()) {
      for (const auto& a : *arch)
        if (a.is_string()) out.push_back(a.get<std::string>());
    }
  }
  return out;
}

std::string write_aliased_error(const std::string& repo, const fs::path& repo_root, const std::string& commit) {
  return repo + ": cannot keep beside the cache which of its paths are one name on a case-insensitive file system (" +
         from_path(repo_root / "flyx-aliased" / to_path(commit)) + ")";
}

}  // namespace

bool detail::has_room(const std::string& repo, const std::vector<BlobFile>& files, uint64_t available,
                      std::string* err) {
  uint64_t need = 0;
  for (const auto& [blob, size] : files) {
    if (detail::has_size(blob, size)) continue;
    const uint64_t rem = PartialBlob(blob, size).room_needed();
    need = rem > UINT64_MAX - need ? UINT64_MAX : need + rem;
  }
  if (available >= need) return true;
  return *err = "fetching " + repo + " needs " + detail::format_gb(need) + " in " + cache_dir() + ", which has " +
                detail::format_gb(available) + " free (HF_HUB_CACHE moves the cache)", false;
}

std::string sanitize_retry_after(std::string_view raw) {
  size_t s = 0;
  while (s < raw.size() && (raw[s] == ' ' || raw[s] == '\t')) ++s;
  size_t e = raw.size();
  while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
  if (s >= e) return "";
  const std::string_view v = raw.substr(s, e - s);
  for (unsigned char c : v)
    if (c < 0x20 || c >= 0x7f) return "";
  if (is_digits(v) && v.size() <= 20) return std::string(v);
  if (valid_http_date(v)) return std::string(v);
  return "";
}

std::string base_relation(const std::string& repo) {
  if (offline()) return "";
  const auto ep = resolve_endpoint();
  os::HttpGet g;
  g.url = ep.value + "/api/models/" + repo + "?expand[]=baseModels";
  g.headers = detail::auth_headers(ep);
  std::string body, net;
  int status = 0;
  if (!os::http_get_text(g, &body, &status, &net) || status != 200) return "";
  const auto j = nlohmann::json::parse(body, nullptr, false);
  if (!j.is_object() || !j.contains("baseModels") || !j["baseModels"].is_object()) return "";
  return str_field(j["baseModels"], "relation");
}

bool describe(const std::string& repo, const std::string& revision, Repo* out, std::string* err, HubOutcome* outcome,
              const PathAllowFn& allow_path) {
  if (outcome) *outcome = {};
  if (!detail::valid_repo(repo)) {
    *err = "not a Hub repository name: " + repo;
    return set_outcome(outcome, HubError::kInvalidName);
  }
  Repo r;
  r.id = repo, r.revision = revision.empty() ? "main" : revision;
  if (!detail::valid_word(r.revision)) {
    *err = "not a Hub revision name: " + r.revision;
    return set_outcome(outcome, HubError::kInvalidName);
  }
  std::string net, retry_after;
  int last_status = 0;
  if (!offline()) {
    const auto ep = resolve_endpoint();
    os::HttpGet g;
    g.url = ep.value + "/api/models/" + repo + "/revision/" + detail::url_path(r.revision) + "?blobs=true";
    g.headers = detail::auth_headers(ep);
    std::string body;
    int status = 0;
    if (os::http_get_text(g, &body, &status, &net, 64u << 20, nullptr, &retry_after)) {
      last_status = status;
      // A repository the Hub no longer shows this machine (gone, made private, a token expired) is still served
      // from the cache when it has the revision.
      if ((status == 401 || status == 403 || status == 404) && detail::from_cache(repo, r.revision, &r, allow_path)) {
        *out = std::move(r);
        return true;
      }
      if (status == 401 || status == 403) {  // the Hub answers a name it does not show anyone this way too
        *err = repo + ": not on the Hub, or gated or private: check the name; for a gated model accept its "
                      "terms on huggingface.co, then set HF_TOKEN or run `hf auth login`";
        return set_outcome(outcome, HubError::kUnauthorized);
      }
      if (status == 404) {
        *err = repo + (r.revision == "main" ? "" : "@" + r.revision) +
               ": not on the Hub (a typo, or a private repository: set HF_TOKEN)";
        return set_outcome(outcome, HubError::kNotFound);
      }
      if (status == 200) {
        try {
          const auto j = nlohmann::json::parse(body);
          if (!j.is_object()) {
            *err = repo + ": the Hub's answer is not a JSON object";
            return set_outcome(outcome, HubError::kBadAnswer);
          }
          r.commit = str_field(j, "sha");
          r.info.downloads = u64_field(j, "downloads"), r.info.likes = u64_field(j, "likes");
          r.info.updated = str_field(j, "lastModified"), r.info.pipeline = str_field(j, "pipeline_tag");
          r.info.gated = gated_field(j);
          if (const auto g = j.find("gguf"); g != j.end() && g->is_object()) {
            r.info.gguf_architecture = str_field(*g, "architecture");
            r.info.gguf_context = u64_field(*g, "context_length"), r.info.gguf_parameters = u64_field(*g, "total");
          }
          if (const auto sib = j.find("siblings"); sib != j.end() && sib->is_array()) {
            for (const auto& s : *sib) {
              if (!s.is_object()) continue;
              RepoFile f;
              f.path = str_field(s, "rfilename");
              if (!detail::safe_path(f.path)) continue;
              f.size = u64_field(s, "size", 0);
              f.blob_id = str_field(s, "blobId");
              if (const auto lfs = s.find("lfs"); lfs != s.end() && lfs->is_object()) {
                f.sha256 = str_field(*lfs, "sha256");
                f.size = u64_field(*lfs, "size", f.size);
              }
              r.files.push_back(std::move(f));
            }
          }
          r.architectures = config_architectures(j);
          if (const auto card = j.find("cardData"); card != j.end() && card->is_object()) {
            r.info.license = str_field(*card, "license");
            if (const auto bm = card->find("base_model"); bm != card->end()) {
              if (bm->is_string()) r.base_models.push_back(bm->get<std::string>());
              else if (bm->is_array())
                for (const auto& x : *bm)
                  if (x.is_string()) r.base_models.push_back(x.get<std::string>());
            }
          }
        } catch (const std::exception& e) {
          *err = repo + ": the Hub's answer: " + e.what();
          return set_outcome(outcome, HubError::kBadAnswer);
        }
        if (!detail::is_commit(r.commit)) {
          *err = repo + ": the Hub named no commit";
          return set_outcome(outcome, HubError::kBadAnswer);
        }
        // Paths one file stands for on a case-insensitive file system: kept for offline, where the cache shows one.
        r.aliased = detail::aliased_paths(r.files);
        // fetch() keeps them before it places a file, or fails.  A snapshot of this commit already there is read
        // offline with what this leaves: where it cannot be kept, the repository is refused, not left to be misread.
        std::error_code ec;
        if (!detail::write_aliased(r, allow_path) && fs::is_directory(to_path(snapshot_dir(r)), ec)) {
          *err = write_aliased_error(repo, detail::repo_dir(repo), r.commit);
          return set_outcome(outcome, HubError::kNone);  // the cache's, not the Hub's
        }
        *out = std::move(r);
        return true;
      }
      net = "the Hub answered " + std::to_string(status);
    }
  }
  std::string untrusted;
  if (detail::from_cache(repo, r.revision, &r, allow_path, nullptr, &untrusted)) {
    *out = std::move(r);
    return true;
  }
  *err = !untrusted.empty() ? untrusted
         : repo + ": " + (offline() ? std::string("not in the cache (") + cache_dir() + ") and HF_HUB_OFFLINE is set"
                                    : "cannot reach the Hub (" + net + ") and not in the cache (" + cache_dir() + ")");
  if (last_status == 429) return set_outcome(outcome, HubError::kRateLimited, sanitize_retry_after(retry_after));
  return set_outcome(outcome, HubError::kUnreachable);
}

// Pulls the `cursor` parameter from a Link header entry with rel="next" (RFC 8288), or empty when absent.
std::string extract_next_cursor(const std::string& link) {
  size_t pos = 0;
  while (pos < link.size()) {
    const size_t lt = link.find('<', pos);
    if (lt == std::string::npos) break;
    const size_t gt = link.find('>', lt + 1);
    if (gt == std::string::npos) break;
    const size_t comma = link.find(',', gt + 1);
    const std::string url = link.substr(lt + 1, gt - lt - 1);
    const std::string params = link.substr(gt + 1, comma == std::string::npos ? std::string::npos : comma - gt - 1);
    pos = comma == std::string::npos ? link.size() : comma + 1;
    if (params.find("rel=\"next\"") == std::string::npos && params.find("rel=next") == std::string::npos) continue;
    const size_t q = url.find('?');
    if (q == std::string::npos) return "";
    size_t p = q + 1;
    while (p < url.size()) {
      const size_t amp = url.find('&', p);
      const std::string part = url.substr(p, amp == std::string::npos ? std::string::npos : amp - p);
      if (part.starts_with("cursor=")) return detail::url_decode(part.substr(7));
      if (amp == std::string::npos) break;
      p = amp + 1;
    }
    return "";
  }
  return "";
}

namespace {
// A repository of the Hub's /api/models list: what every listing reads of it (false: not a repository's name).
bool found_of(const nlohmann::json& m, Found* f) {
  if (!m.is_object()) return false;
  f->id = str_field(m, "id");
  if (!detail::valid_repo(f->id)) return false;
  f->downloads = u64_field(m, "downloads"), f->likes = u64_field(m, "likes");
  f->updated = str_field(m, "lastModified"), f->created = str_field(m, "createdAt");
  f->pipeline = str_field(m, "pipeline_tag"), f->gated = gated_field(m);
  return true;
}

bool fetch_model_list(const std::string& path_and_query, size_t max_bytes, nlohmann::json* out_json,
                      std::string* next_cursor, std::string* err, HubOutcome* outcome) {
  if (offline()) {
    *err = "HF_HUB_OFFLINE is set: the Hub is not asked";
    return set_outcome(outcome, HubError::kUnreachable);
  }
  const auto ep = resolve_endpoint();
  os::HttpGet g;
  g.url = ep.value + path_and_query;
  g.headers = detail::auth_headers(ep);
  g.connect_timeout_s = 10, g.stall_timeout_s = 20;
  std::string body, link, net, retry_after;
  int status = 0;
  if (!os::http_get_text(g, &body, &status, &net, max_bytes, next_cursor ? &link : nullptr, &retry_after)) {
    *err = "cannot reach the Hub (" + net + ")";
    return set_outcome(outcome, HubError::kUnreachable);
  }
  if (status != 200) {
    *err = "the Hub answered " + std::to_string(status);
    return set_outcome(outcome, error_for_status(status), sanitize_retry_after(retry_after));
  }
  *out_json = nlohmann::json::parse(body, nullptr, false);
  if (!out_json->is_array()) {
    *err = "the Hub's answer is not a list of repositories";
    return set_outcome(outcome, HubError::kBadAnswer);
  }
  if (next_cursor) *next_cursor = extract_next_cursor(link);
  return true;
}
}  // namespace

bool search(const std::string& query, const std::string& sort, int limit, std::vector<Found>* out, std::string* err,
            const std::string& cursor, std::string* next_cursor, bool gguf_only, HubOutcome* outcome) {
  out->clear();
  if (next_cursor) next_cursor->clear();
  if (outcome) *outcome = {};
  const char* by = sort == "downloads" ? "downloads" : sort == "likes" ? "likes" : sort == "updated" ? "lastModified"
                 : sort == "created" ? "createdAt" : "trendingScore";
  // expand[]: returns GGUF architecture, timestamps, counts and gated status without full sibling file lists.
  const std::string path =
      "/api/models?" + std::string(gguf_only ? "filter=gguf&" : "") + "direction=-1&sort=" + by + "&limit=" +
      std::to_string(std::clamp(limit, 1, 100)) +
      "&expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified&expand[]=createdAt"
      "&expand[]=pipeline_tag&expand[]=gated" +
      (gguf_only ? "" : "&expand[]=config") +
      (query.empty() ? "" : "&search=" + detail::url_query(query)) +
      (cursor.empty() ? "" : "&cursor=" + detail::url_query(cursor));
  nlohmann::json j;
  if (!fetch_model_list(path, 64u << 20, &j, next_cursor, err, outcome)) return false;
  for (const auto& m : j) {
    Found f;
    if (!found_of(m, &f)) continue;
    if (const auto gg = m.find("gguf"); gg != m.end() && gg->is_object()) f.architecture = str_field(*gg, "architecture");
    if (f.architecture == "dflash") f.is_drafter = true;
    if (!drafter_kind_of(config_architectures(m)).empty()) f.is_drafter = true;
    out->push_back(std::move(f));
  }
  return true;
}

namespace {
// A file of r at its commit: whether r names one (false with *err), its place in the cache and its Hub address.
bool file_of(const Repo& r, const RepoFile& f, fs::path* local, os::HttpGet* g, std::string* err) {
  if (!detail::valid_repo(r.id) || !detail::is_commit(r.commit) || !detail::safe_path(f.path))
    return *err = "not a file of a Hub repository: " + r.id + "/" + f.path, false;
  const auto ep = resolve_endpoint();
  *local = to_path(snapshot_dir(r)) / to_path(f.path);
  g->url = ep.value + "/" + r.id + "/resolve/" + r.commit + "/" + detail::url_path(f.path);
  g->headers = detail::auth_headers(ep);
  g->connect_timeout_s = 10, g->stall_timeout_s = 20;
  return true;
}

// The name of f's blob in the cache: the Hub's id of it (its SHA-256, else git's id).
std::string blob_name(const RepoFile& f) { return f.sha256.empty() ? f.blob_id : detail::lower(f.sha256); }

// A snapshot entry that is this revision's file. From the Hub's listing it is the file's blob (a link to it, a hard
// link): a length alone does not tell it from another of the same length left in the snapshot by an older run or
// filesystem-specific folding.  From the cache, where nothing tells a file's id, its length.
bool placed(const Repo& r, const fs::path& entry, const RepoFile& f, const fs::path& blob) {
  if (!detail::has_size(entry, f.size)) return false;
  std::error_code ec;
  return r.from_cache || (fs::equivalent(entry, blob, ec) && !ec);
}

// Why no file of path is served: a case-insensitive file system names it as another of r's paths.
std::string aliased_why(const Repo& r, const std::string& path) {
  return r.id + ": " + path + " is the same name as another of its files on a case-insensitive file system (case, " +
         "Unicode normalization, trailing spaces or dots): neither is served";
}

// A read of f's bytes without fetching it (read_text, safetensors_header), as fetch would serve f: false, with *err,
// where fetch refuses it (a name a case-insensitive file system gives another of r's paths, or its blob a path the
// policy refuses); else *entry, whether the cache's entry, local, is the file (placed), the Hub's bytes read if not.
bool readable(const Repo& r, const RepoFile& f, const fs::path& local, const PathAllowFn& allow_path, bool* entry,
              std::string* err) {
  if (is_aliased(r, f.path)) return *err = aliased_why(r, f.path), false;
  const std::string id = blob_name(f);
  const fs::path blob = r.from_cache || !detail::hex_id(id) ? fs::path() : detail::repo_dir(r.id) / "blobs" / id;
  if (!blob.empty() && allow_path && !allow_path(from_path(blob)))
    return *err = from_path(blob) + ": path is not allowed by remote path policy", false;
  *entry = placed(r, local, f, blob);
  return true;
}
// Shared setup for read_text and safetensors_header: resolve local path + Hub GET, check optional max byte cap,
// allow_path, and whether the cached entry is already placed (without fetching).
bool prepare_file_read(const Repo& r, const RepoFile& f, const PathAllowFn& allow_path, fs::path* local, os::HttpGet* g,
                       bool* entry, std::string* err, uint64_t max_bytes = UINT64_MAX) {
  if (!file_of(r, f, local, g, err)) return false;
  if (f.size > max_bytes)
    return *err = f.path + ": " + std::to_string(f.size) + " bytes, more than " + std::to_string(max_bytes), false;
  if (allow_path && !allow_path(from_path(*local)))
    return *err = from_path(*local) + ": path is not allowed by remote path policy", false;
  return readable(r, f, *local, allow_path, entry, err);
}
}  // namespace

bool read_text(const Repo& r, const RepoFile& f, uint64_t max, std::string* text, std::string* err,
               const PathAllowFn& allow_path) {
  fs::path local;
  os::HttpGet g;
  bool entry = false;
  if (!prepare_file_read(r, f, allow_path, &local, &g, &entry, err, max)) return false;
  if (entry) {
    std::ifstream in(local, std::ios::binary);
    text->assign(size_t(f.size), '\0');
    if (!in.read(text->data(), std::streamsize(f.size))) return *err = f.path + ": cannot read it", false;
    return true;
  }
  if (r.from_cache || offline()) return *err = f.path + " is not in the cache, and the Hub is not reached", false;
  int status = 0;
  std::string net;
  if (!os::http_get_text(g, text, &status, &net, size_t(max))) return *err = "cannot reach the Hub (" + net + ")", false;
  if (status != 200) return *err = f.path + ": the Hub answered " + std::to_string(status), false;
  return true;
}

namespace {
// An uncached GGUF's first bytes, read without the file: the first request's, and the most of its metadata read, which
// holds a tokenizer's tables (a Qwen3.5 GGUF's metadata takes 10.4 MiB, gpt-oss's 12.4).
constexpr uint64_t kGgufHeadBytes = uint64_t(64) << 10, kGgufMetadataMostBytes = uint64_t(16) << 20;

// f's Hub address for a read of its bytes without fetching it, where the Hub may be asked for them (online, a listing
// from the Hub, a place in the cache the policy allows): false where not.
bool head_request(const Repo& r, const RepoFile& f, const PathAllowFn& allow_path, os::HttpGet* g) {
  fs::path local;
  std::string ignored;
  return !r.from_cache && !offline() && f.size && file_of(r, f, &local, g, &ignored) &&
         (!allow_path || allow_path(from_path(local)));
}

// Bytes first .. last of a file of `size` bytes by one ranged request (or the whole file, where that is all of it),
// appended to *out: false where they did not come.
bool append_range(os::HttpGet g, uint64_t size, uint64_t first, uint64_t last, std::string* out) {
  g.ranged = true, g.first = first, g.last = last;
  const uint64_t n = last - first + 1;
  std::string got, ignored;
  int status = 0;
  if (!os::http_get_text(g, &got, &status, &ignored, size_t(n)) || got.size() != n ||
      (status != 206 && !(status == 200 && first == 0 && n == size)))
    return false;
  *out += got;
  return true;
}
}  // namespace

std::string gguf_prefix(const Repo& r, const RepoFile& f, const PathAllowFn& allow_path) {
  os::HttpGet g;
  std::string prefix;
  if (!head_request(r, f, allow_path, &g) ||
      !append_range(g, f.size, 0, std::min(f.size, kGgufHeadBytes) - 1, &prefix))
    return {};
  return prefix;
}

std::string gguf_metadata(const Repo& r, const RepoFile& f, const PathAllowFn& allow_path) {
  os::HttpGet g;
  std::string head;
  if (!head_request(r, f, allow_path, &g) || !append_range(g, f.size, 0, std::min(f.size, kGgufHeadBytes) - 1, &head))
    return {};
  const uint64_t reach = gguf_metadata_bytes(head);
  if (reach <= head.size()) return head;  // all of the metadata, or no GGUF header (its peek says which)
  // The rest, up to the cap, in one more request: where the metadata ends is known only once its last value is read.
  const uint64_t last = std::min(f.size, kGgufMetadataMostBytes) - 1;
  if (reach - 1 > last || !append_range(g, f.size, head.size(), last, &head) ||
      gguf_metadata_bytes(head) > head.size())
    return {};
  return head;
}

bool safetensors_header(const Repo& r, const RepoFile& f, std::string* header, std::string* err,
                        const PathAllowFn& allow_path) {
  fs::path local;
  os::HttpGet file;
  bool entry = false;
  if (!prepare_file_read(r, f, allow_path, &local, &file, &entry, err)) return false;
  constexpr uint64_t kMax = modelfile::kSafetensorsHeaderMaxBytes;  // what a load of the file reads
  if (entry) {
    std::ifstream in(local, std::ios::binary);
    uint64_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 8) || n > kMax || n + 8 > f.size)
      return *err = f.path + ": not a safetensors file", false;
    header->assign(size_t(n), '\0');
    if (!in.read(header->data(), std::streamsize(n))) return *err = f.path + ": cannot read its header", false;
    return true;
  }
  if (r.from_cache || offline()) return *err = f.path + " is not in the cache, and the Hub is not reached", false;
  auto range = [&](uint64_t first, uint64_t last, std::string* out) {
    os::HttpGet g = file;
    g.ranged = true, g.first = first, g.last = last;
    int status = 0;
    std::string net;
    if (!os::http_get_text(g, out, &status, &net, size_t(last - first + 1)))
      return *err = "cannot reach the Hub (" + net + ")", false;
    if (status != 206 || out->size() != last - first + 1)
      return *err = f.path + ": the Hub answered " + std::to_string(status) + " to a range", false;
    return true;
  };
  std::string len;
  if (!range(0, 7, &len)) return false;
  uint64_t n = 0;
  std::memcpy(&n, len.data(), 8);
  if (n == 0 || n > kMax || n + 8 > f.size) return *err = f.path + ": not a safetensors file", false;
  return range(8, 8 + n - 1, header);
}

bool adapters_of(const std::string& base, int limit, std::vector<Found>* out, std::string* err,
                 const std::string& cursor, std::string* next_cursor, HubOutcome* outcome) {
  out->clear();
  if (next_cursor) next_cursor->clear();
  if (outcome) *outcome = {};
  if (!detail::valid_repo(base)) {
    *err = "not a Hub repository name: " + base;
    return set_outcome(outcome, HubError::kInvalidName);
  }
  const std::string path =
      "/api/models?filter=" + detail::url_query("base_model:adapter:" + base) +
      "&sort=downloads&direction=-1&limit=" + std::to_string(std::clamp(limit, 1, 100)) +
      "&expand[]=downloads&expand[]=likes&expand[]=lastModified&expand[]=createdAt&expand[]=gated" +
      (cursor.empty() ? "" : "&cursor=" + detail::url_query(cursor));
  nlohmann::json j;
  if (!fetch_model_list(path, 16u << 20, &j, next_cursor, err, outcome)) return false;
  for (const auto& m : j) {
    Found f;
    if (found_of(m, &f)) out->push_back(std::move(f));
  }
  return true;
}

bool fetch(const Repo& r, const std::vector<RepoFile>& files, std::vector<std::string>* paths, const ProgressFn& progress,
           const std::atomic<bool>* stop, std::string* err, const PathAllowFn& allow_path) {
  paths->clear();
  if (!detail::valid_repo(r.id)) return *err = "not a Hub repository name: " + r.id, false;
  if (!detail::is_commit(r.commit)) return *err = r.id + ": invalid Hub commit: " + r.commit, false;
  if (!r.revision.empty() && !detail::valid_word(r.revision))
    return *err = "not a Hub revision name: " + r.revision, false;
  if (stop && stop->load()) return *err = "stopped", false;
  auto check_allow = [&](const fs::path& p) -> bool {
    if (!allow_path || allow_path(from_path(p))) return true;
    paths->clear();
    *err = from_path(p) + ": path is not allowed by remote path policy";
    return false;
  };
  const fs::path repo_root = detail::repo_dir(r.id), snap = to_path(snapshot_dir(r)), blobs = repo_root / "blobs";
  if (!check_allow(to_path(cache_dir())) || !check_allow(repo_root) || !check_allow(repo_root / "snapshots") ||
      !check_allow(snap) || !check_allow(blobs))
    return false;
  if (!r.revision.empty() && r.revision != r.commit) {
    const fs::path refs = repo_root / "refs";
    if (!check_allow(refs) || !check_allow(refs / to_path(r.revision))) return false;
  }
  Meter meter;
  meter.fn = progress;
  std::vector<Missing> missing;
  std::set<std::string> aliased;  // the names a case-insensitive file system gives r.aliased or colliding paths
  for (const std::string& p : r.aliased) aliased.insert(detail::fs_key(p));
  for (const std::string& p : detail::aliased_paths(r.files)) aliased.insert(detail::fs_key(p));
  for (const std::string& p : detail::aliased_paths(files)) aliased.insert(detail::fs_key(p));
  for (const RepoFile& f : files) {
    if (!detail::safe_path(f.path)) return paths->clear(), *err = r.id + ": unsafe file path: " + f.path, false;
    // One snapshot entry for both on a case-insensitive file system: either's bytes could be the other's.
    if (aliased.count(detail::fs_key(f.path))) return paths->clear(), *err = aliased_why(r, f.path), false;
    const fs::path dst = snap / to_path(f.path);
    for (fs::path p = dst; !p.empty() && p != snap; p = p.parent_path())
      if (!check_allow(p)) return false;
    paths->push_back(from_path(dst));
    meter.total += f.size;
    const std::string id = blob_name(f);
    if (!r.from_cache && !detail::hex_id(id))
      return paths->clear(), *err = r.id + ": " + f.path + " has no id on the Hub", false;
    const fs::path blob = r.from_cache ? fs::path() : blobs / id;
    if (!r.from_cache && !check_allow(blob)) return false;
    if (placed(r, dst, f, blob)) {
      meter.done += f.size;
      meter.file = f.path;
      continue;
    }
    if (r.from_cache)
      return paths->clear(), *err = r.id + ": " + f.path + " is not in the cache, and the Hub is not reached", false;
    const PartialBlob partial(blob, f.size);
    if (!check_allow(to_path(from_path(blob) + ".flyx-lock")) || !check_allow(fs::path(blob).concat(".flyx-adopt")) ||
        !check_allow(fs::path(blob).concat(".flyx-copy")) || !check_allow(fs::path(blob).concat(".flyx-link")) ||
        !check_allow(partial.data) || !check_allow(partial.map))
      return false;
    missing.push_back({&f, blob});
  }
  if (!missing.empty()) {
    std::error_code ec;
    fs::create_directories(blobs, ec);
    if (ec) return paths->clear(), *err = from_path(blobs) + ": " + ec.message(), false;
  }
  // The Hub's names that are one on a case-insensitive file system, kept before a file of this revision is placed:
  // offline, where the cache shows one of them, they are refused too.
  if (!r.from_cache && !detail::write_aliased(r, allow_path))
    return paths->clear(), *err = write_aliased_error(r.id, repo_root, r.commit), false;
  bool checked_space = false;
  for (const auto& [f, blob] : missing) {
    os::FileLock lock(from_path(blob) + ".flyx-lock");
    if (!lock_blob(lock, stop, err)) return false;
    meter.file = f->path;
    const auto dst = snap / to_path(f->path);
    if (placed(r, dst, *f, blob)) {  // the owner already placed this revision's file
      meter.done += f->size;
      continue;
    }
    // An entry that is no link beside a blob of its length (a copy place() made where it could make no link, or
    // either damaged since): served where its bytes are the file's (its SHA-256 the Hub's; with none, the blob's
    // bytes), else replaced only from a blob that is the file's (with no SHA-256, none is: fetched again, the new
    // blob renamed over the old), never by length alone.
    bool entry_wrong = false, blob_wrong = false;
    if (detail::has_size(blob, f->size)) {
      std::error_code ec;
      const std::string sha = detail::lower(f->sha256);
      const bool entry = !fs::is_symlink(dst, ec) && !ec && detail::has_size(dst, f->size);
      const bool entry_ok = entry && (sha.empty() ? detail::same_contents(dst, blob, f->size)
                                                  : hashes_to(dst, sha, stop));
      if (stop && stop->load()) return *err = "stopped", false;
      if (entry_ok) {
        meter.done += f->size;
        continue;
      }
      entry_wrong = entry;
      blob_wrong = entry && (sha.empty() || !hashes_to(blob, sha, stop));
      if (stop && stop->load()) return *err = "stopped", false;
      if (blob_wrong && !sha.empty()) fs::remove(blob, ec);  // not the file's: its room counted as the fetch's
    }
    if (!blob_wrong && detail::has_size(blob, f->size)) meter.done += f->size;
    else if (!entry_wrong && adopt(dst, *f, blob, stop)) {  // its blob now: nothing to place
      meter.done += f->size;
      continue;
    } else {
      if (stop && stop->load()) return *err = "stopped", false;  // adopt() stopped
      if (!checked_space) {
        if (!cache_has_room(r, blobs, missing, err)) return false;
        checked_space = true;
      }
      meter.fetched = true;
      if (!fetch_blob(r, *f, blob, &meter, stop, err)) return false;
    }
    if (!detail::place(blob, dst, err)) return false;
  }
  if (!files.empty()) meter.report(false, true);
  detail::write_ref(r);
  return true;
}

}  // namespace flyx::hub
