// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/calls.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <utility>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_CALLS_SSE2 1
#else
#define FLYX_CALLS_SSE2 0
#endif

#include "models/formats/parse_util.h"
#include "models/formats/pytext.h"

namespace flyx::models::formats {
namespace {

// Trailing bytes that begin an incomplete UTF-8 scalar (0..3 bytes), so streaming deltas
// never split a multibyte UTF-8 character across JSON chunks.
size_t trailing_incomplete_utf8(std::string_view s) {
  const size_t n = s.size();
  if (n == 0 || static_cast<unsigned char>(s[n - 1]) < 0x80) return 0;
  const size_t lim = std::min<size_t>(n, 3);
  for (size_t back = 1; back <= lim; ++back) {
    const unsigned char b = static_cast<unsigned char>(s[n - back]);
    if ((b & 0xC0) == 0x80) continue;  // continuation byte: keep looking for lead
    size_t want = 0;
    if (b >= 0xC2 && b <= 0xDF) want = 2;
    else if (b >= 0xE0 && b <= 0xEF) want = 3;
    else if (b >= 0xF0 && b <= 0xF4) want = 4;
    return back < want ? back : 0;
  }
  return 0;
}

inline bool json_body_needs_escape(uint8_t c) noexcept { return c < 0x20 || c == '"' || c == '\\'; }

inline void append_json_escape_char(std::string* out, uint8_t c) {
  static constexpr char kHex[] = "0123456789abcdef";
  switch (c) {
    case '"': out->append("\\\"", 2); break;
    case '\\': out->append("\\\\", 2); break;
    case '\b': out->append("\\b", 2); break;
    case '\f': out->append("\\f", 2); break;
    case '\n': out->append("\\n", 2); break;
    case '\r': out->append("\\r", 2); break;
    case '\t': out->append("\\t", 2); break;
    default: {
      const char hex[6] = {'\\', 'u', '0', '0', kHex[c >> 4], kHex[c & 15]};
      out->append(hex, 6);
      break;
    }
  }
}

#if FLYX_CALLS_SSE2
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void append_json_escape_body_wide(std::string* out, const char* p, size_t n) {
  const auto* u = reinterpret_cast<const uint8_t*>(p);
  out->reserve(out->size() + n);
  const __m128i v_sign = _mm_set1_epi8(char(-128));
  const __m128i v_ctrl_lim = _mm_set1_epi8(char(-128 + 0x20));
  const __m128i v_quote = _mm_set1_epi8('"');
  const __m128i v_slash = _mm_set1_epi8('\\');
  size_t i = 0;
  size_t run = 0;
  while (i + 16 <= n) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u + i));
    const __m128i ctrl = _mm_cmpgt_epi8(v_ctrl_lim, _mm_xor_si128(v, v_sign));
    const __m128i m = _mm_or_si128(ctrl, _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_slash)));
    unsigned mask = unsigned(_mm_movemask_epi8(m));
    while (mask != 0) {
      const size_t hit = i + size_t(std::countr_zero(mask));
      if (hit > run) out->append(p + run, hit - run);
      append_json_escape_char(out, u[hit]);
      run = hit + 1;
      mask &= mask - 1;
    }
    i += 16;
  }
  for (; i < n; ++i) {
    if (json_body_needs_escape(u[i])) {
      if (i > run) out->append(p + run, i - run);
      append_json_escape_char(out, u[i]);
      run = i + 1;
    }
  }
  if (run < n) out->append(p + run, n - run);
}
#endif

void append_json_escape_body(std::string* out, std::string_view s) {
  const char* const p = s.data();
  const size_t n = s.size();
#if FLYX_CALLS_SSE2
  if (n >= 16) {
    append_json_escape_body_wide(out, p, n);
    return;
  }
#endif
  const auto* u = reinterpret_cast<const uint8_t*>(p);
  size_t run = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!json_body_needs_escape(u[i])) continue;
    if (i > run) out->append(p + run, i - run);
    append_json_escape_char(out, u[i]);
    run = i + 1;
  }
  if (run < n) out->append(p + run, n - run);
}

void emit_escaped_delta(std::vector<OutputEvent>* out, std::string_view raw, bool close_quote = false) {
  if (raw.empty() && !close_quote) return;
  if (!out->empty() && out->back().kind == OutputEvent::kToolCallDelta) {
    append_json_escape_body(&out->back().text, raw);
    if (close_quote) out->back().text.push_back('"');
    return;
  }
  std::string piece;
  piece.reserve(raw.size() + (close_quote ? 9 : 8));
  append_json_escape_body(&piece, raw);
  if (close_quote) piece.push_back('"');
  out->push_back({OutputEvent::kToolCallDelta, std::move(piece), {}});
}

void emit_start(std::vector<OutputEvent>* out, const std::string& name) {
  ToolCall tc;
  tc.name = name;
  out->push_back({OutputEvent::kToolCallStart, {}, std::move(tc)});
}

void emit_delta(std::vector<OutputEvent>* out, std::string piece) {
  if (piece.empty()) return;
  if (!out->empty() && out->back().kind == OutputEvent::kToolCallDelta) out->back().text += piece;
  else out->push_back({OutputEvent::kToolCallDelta, std::move(piece), {}});
}

const ojson* find_param_schema(const std::vector<ojson>* tools, const std::string& fn, const std::string& param) {
  if (!tools) return nullptr;
  for (const auto& t : *tools) {
    const ojson* f = function_of(t);
    if (!f) continue;
    const auto name_it = f->find("name");
    if (name_it == f->end() || !name_it->is_string() || name_it->get_ref<const std::string&>() != fn) continue;
    for (const char* key : {"parameters", "input_schema"}) {
      const auto kit = f->find(key);
      if (kit == f->end() || !kit->is_object()) continue;
      const auto pit = kit->find("properties");
      if (pit == kit->end() || !pit->is_object()) continue;
      const auto param_it = pit->find(param);
      if (param_it != pit->end()) return &(*param_it);
    }
  }
  return nullptr;
}

bool allows(const ojson& type, const char* name) {
  if (type.is_string()) return type.get_ref<const std::string&>() == name;
  if (type.is_array())
    for (const auto& t : type)
      if (t.is_string() && t.get_ref<const std::string&>() == name) return true;
  return false;
}

// True when typed_value() is guaranteed to keep the parameter value as a JSON string,
// so its bytes can be JSON-escaped and streamed incrementally before </parameter> arrives.
bool always_string_param(const ojson* schema) {
  if (!schema || !schema->is_object()) return true;
  const auto it = schema->find("type");
  if (it != schema->end() && !it->is_null()) return allows(*it, "string");
  return !schema->contains("anyOf") && !schema->contains("oneOf") && !schema->contains("enum");
}

// A parameter value as the tool's schema types it; strings stay strings.
ojson typed_value(const std::string& v, const ojson* schema) {
  if (!schema || !schema->is_object()) return v;
  const auto it = schema->find("type");
  const bool no_type = (it == schema->end() || it->is_null());
  if (no_type || allows(*it, "string")) {
    if (no_type && (schema->contains("anyOf") || schema->contains("oneOf") || schema->contains("enum"))) {
      ojson j = interfaces::parse_json(v);
      if (!j.is_discarded() && !j.is_string()) return j;
    }
    return v;
  }
  ojson j = interfaces::parse_json(v);
  if (!j.is_discarded()) return j;
  if (v == "True") return true;
  if (v == "False") return false;
  if (v == "None") return nullptr;
  return v;
}

class BufferedCallStream final : public CallStream {
 public:
  BufferedCallStream(CallReader reader, const std::vector<ojson>* tools) : reader_(reader), tools_(tools) {}
  bool started() const override { return false; }
  void feed(std::string_view chunk, std::vector<OutputEvent>*) override { body_.append(chunk); }
  bool finish(std::vector<OutputEvent>* out) override {
    ToolCall call;
    if (!reader_(body_, tools_, &call)) return false;
    emit_start(out, call.name);
    emit_delta(out, dump_safe(call.arguments));
    out->push_back({OutputEvent::kToolCall, {}, std::move(call)});
    return true;
  }

 private:
  CallReader reader_;
  const std::vector<ojson>* tools_;
  std::string body_;
};

// Streaming XML tool-call parser: emits kToolCallStart as soon as <function=NAME> closes,
// streams JSON-escaped string parameters incrementally, and buffers non-string parameters
// until </parameter> so schema-driven typing matches read_xml_call() identically.
class XmlCallStream final : public CallStream {
 public:
  explicit XmlCallStream(const std::vector<ojson>* tools) : tools_(tools) {}
  bool started() const override { return started_; }

  void feed(std::string_view chunk, std::vector<OutputEvent>* out) override {
    if (state_ == kDone) return;
    buf_.append(chunk);
    step(false, out);
  }

  bool finish(std::vector<OutputEvent>* out) override {
    if (state_ != kDone) step(true, out);
    if (!started_) return false;
    if (state_ != kDone) {
      emit_delta(out, opened_obj_ ? "}" : "{}");
      state_ = kDone;
    }
    ToolCall tc;
    tc.name = name_;
    tc.arguments = std::move(args_);
    out->push_back({OutputEvent::kToolCall, {}, std::move(tc)});
    return true;
  }

 private:
  static constexpr std::string_view kFuncOpen = "<function=";
  static constexpr std::string_view kFuncClose = "</function>";
  static constexpr std::string_view kParamOpen = "<parameter=";
  static constexpr std::string_view kParamClose = "</parameter>";

  enum State { kWaitFunc, kSeekParam, kParamString, kParamTyped, kDone };

  void close_object(std::vector<OutputEvent>* out) {
    emit_delta(out, opened_obj_ ? "}" : "{}");
    state_ = kDone;
    buf_.clear();
  }

  void step(bool final, std::vector<OutputEvent>* out) {
    for (;;) {
      if (state_ == kWaitFunc) {
        const size_t f = buf_.find(kFuncOpen);
        if (f == std::string::npos) {
          if (final) {
            buf_.clear();
            return;
          }
          const size_t keep = partial_tail(buf_, kFuncOpen);
          buf_.erase(0, buf_.size() - keep);
          return;
        }
        const size_t e = buf_.find('>', f + kFuncOpen.size());
        if (e == std::string::npos) {
          if (f > 0) buf_.erase(0, f);
          return;
        }
        name_ = std::string(py_strip(std::string_view(buf_).substr(f + kFuncOpen.size(), e - (f + kFuncOpen.size()))));
        if (name_.empty()) {
          buf_.clear();
          state_ = kDone;
          return;
        }
        buf_.erase(0, e + 1);
        started_ = true;
        emit_start(out, name_);
        state_ = kSeekParam;
        continue;
      }

      if (state_ == kSeekParam) {
        const size_t fc = buf_.find(kFuncClose);
        const size_t p = buf_.find(kParamOpen);
        if (fc != std::string::npos && (p == std::string::npos || fc < p)) {
          close_object(out);
          return;
        }
        if (p == std::string::npos) {
          if (final) {
            close_object(out);
            return;
          }
          const size_t keep = std::max(partial_tail(buf_, kParamOpen), partial_tail(buf_, kFuncClose));
          buf_.erase(0, buf_.size() - keep);
          return;
        }
        const size_t q = buf_.find('>', p + kParamOpen.size());
        if (q == std::string::npos || (fc != std::string::npos && q >= fc)) {
          if (final || (fc != std::string::npos && q >= fc)) {
            close_object(out);
            return;
          }
          if (p > 0) buf_.erase(0, p);
          return;
        }
        key_ = std::string(py_strip(std::string_view(buf_).substr(p + kParamOpen.size(), q - (p + kParamOpen.size()))));
        buf_.erase(0, q + 1);
        param_schema_ = find_param_schema(tools_, name_, key_);
        val_started_ = false;
        val_raw_.clear();
        const std::string prefix = (opened_obj_ ? "," : "{") + dump_safe(ojson(key_)) + ":";
        opened_obj_ = true;
        if (always_string_param(param_schema_)) {
          emit_delta(out, prefix + "\"");
          state_ = kParamString;
        } else {
          emit_delta(out, prefix);
          state_ = kParamTyped;
        }
        continue;
      }

      if (state_ == kParamString) {
        if (!val_started_) {
          if (buf_.empty()) {
            if (!final) return;
            args_[key_] = "";
            emit_delta(out, "\"");
            close_object(out);
            return;
          }
          if (buf_[0] == '\n') buf_.erase(0, 1);
          val_started_ = true;
        }
        const size_t pc = buf_.find(kParamClose);
        const size_t fc = buf_.find(kFuncClose);
        const bool hit_pc = pc != std::string::npos && (fc == std::string::npos || pc <= fc);
        const bool hit_fc = !hit_pc && fc != std::string::npos;
        if (hit_pc || hit_fc || final) {
          size_t end = hit_pc ? pc : hit_fc ? fc : buf_.size();
          // Strip the single trailing newline before </parameter> or </function> (matching read_xml_call).
          if (end > 0 && buf_[end - 1] == '\n') --end;
          const std::string_view tail(buf_.data(), end);
          emit_escaped_delta(out, tail, /*close_quote=*/true);
          val_raw_.append(tail);
          args_[key_] = std::move(val_raw_);
          if (hit_pc) {
            buf_.erase(0, pc + kParamClose.size());
            state_ = kSeekParam;
            continue;
          }
          close_object(out);
          return;
        }
        size_t keep = std::max(partial_tail(buf_, kParamClose), partial_tail(buf_, kFuncClose));
        // Hold back one '\n' immediately preceding a potential closing tag (or end of buffer),
        // because read_xml_call strips one trailing '\n' right before </parameter> or </function>.
        if (keep < buf_.size() && buf_[buf_.size() - keep - 1] == '\n') ++keep;
        size_t safe = buf_.size() - keep;
        safe -= trailing_incomplete_utf8(std::string_view(buf_).substr(0, safe));
        if (safe > 0) {
          const std::string_view chunk(buf_.data(), safe);
          emit_escaped_delta(out, chunk);
          val_raw_.append(chunk);
          buf_.erase(0, safe);
        }
        return;
      }

      // kParamTyped: buffer until </parameter>, </function>, or EOF, then apply schema typing.
      const size_t pc = buf_.find(kParamClose);
      const size_t fc = buf_.find(kFuncClose);
      const bool hit_pc = pc != std::string::npos && (fc == std::string::npos || pc <= fc);
      const bool hit_fc = !hit_pc && fc != std::string::npos;
      if (!hit_pc && !hit_fc && !final) return;
      size_t end = hit_pc ? pc : hit_fc ? fc : buf_.size();
      size_t consume = hit_pc ? pc + kParamClose.size() : end;
      if (!hit_pc) {
        const size_t next_p = buf_.find(kParamOpen);
        if (next_p != std::string::npos && next_p < end) {
          end = next_p;
          consume = next_p;
        }
      }
      std::string v = buf_.substr(0, end);
      if (!v.empty() && v.front() == '\n') v.erase(0, 1);
      if (!v.empty() && v.back() == '\n') v.pop_back();
      ojson tv = typed_value(v, param_schema_);
      emit_delta(out, dump_safe(tv));
      args_[key_] = std::move(tv);
      if (hit_pc || consume < (hit_fc ? fc : buf_.size())) {
        buf_.erase(0, consume);
        state_ = kSeekParam;
        continue;
      }
      close_object(out);
      return;
    }
  }

  const std::vector<ojson>* tools_;
  State state_ = kWaitFunc;
  bool started_ = false;
  bool opened_obj_ = false;
  bool val_started_ = false;
  std::string buf_;
  std::string name_;
  std::string key_;
  std::string val_raw_;
  const ojson* param_schema_ = nullptr;
  ojson args_ = ojson::object();
};

enum class StrScan { kNeedMore, kOk, kInvalid };

// Parses a JSON string starting at s[*pos] == '"'. Advances *pos past the closing '"' on kOk.
StrScan scan_json_string(std::string_view s, size_t* pos, std::string* out) {
  size_t i = *pos;
  if (i >= s.size()) return StrScan::kNeedMore;
  if (s[i] != '"') return StrScan::kInvalid;
  ++i;
  bool esc = false;
  for (; i < s.size(); ++i) {
    const char c = s[i];
    if (esc) {
      esc = false;
      continue;
    }
    if (c == '\\') {
      esc = true;
      continue;
    }
    if (c == '"') {
      const ojson parsed = interfaces::parse_json(std::string_view(s).substr(*pos, i - *pos + 1));
      if (parsed.is_discarded() || !parsed.is_string()) return StrScan::kInvalid;
      *out = parsed.get<std::string>();
      *pos = i + 1;
      return StrScan::kOk;
    }
  }
  return StrScan::kNeedMore;
}

void skip_ws(std::string_view s, size_t* pos) {
  while (*pos < s.size()) {
    const char c = s[*pos];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
    ++(*pos);
  }
}

// A JSON object's text as it streams, from just past its opening '{': which bytes keep it the beginning of an object
// parse_json reads, and the text that ends it there.  A byte that no valid JSON continues is refused, so whatever was
// taken, plus completion(), always parses.  holding() says the last bytes taken must not be streamed yet: after a ','
// (until the next key or element begins: a reply that ends there would need a made-up one) and an unfinished UTF-8
// character (a stream never splits one); completion() leaves those bytes out.
class JsonPrefix {
 public:
  bool take(unsigned char c) {
    if (depth_ == 0) return false;
    if (tok_ == kString) return string_byte(c);
    if (tok_ == kLiteral) {
      if (c != uint8_t(lit_[lit_pos_])) return false;
      if (lit_[++lit_pos_] == '\0') end_value();
      return true;
    }
    if (tok_ == kNumber) {
      if (number_byte(c)) return true;
      if (!number_may_end()) return false;
      const Expect before = expect_;
      end_value();  // the number ended at the byte before c, which begins what follows it
      if (structural(c)) return true;
      tok_ = kNumber;  // refused: as it was
      expect_ = before;
      return false;
    }
    return structural(c);
  }
  bool closed() const { return depth_ == 0; }
  bool holding() const { return after_comma_ || utf8_need_ > 0; }

  std::string completion() const {
    std::string s;
    if (tok_ == kString) {
      if (esc_ == 1) {
        s += want_low_ ? "udc00" : "\\";
      } else if (esc_ >= 2) {
        const int at = esc_ - 2;  // hex digits written
        if (want_low_) {
          s += std::string_view("dc00").substr(size_t(at));
        } else {
          s.append(size_t(4 - at), '0');
          const uint32_t v = uint32_t(hex_) << (4 * (4 - at));
          if (v >= 0xD800 && v <= 0xDBFF) s += "\\udc00";  // a high surrogate needs its low one
        }
      } else if (want_low_) {
        s += "\\udc00";
      }
      s += '"';
      if (key_) s += ":null";
    } else if (tok_ == kNumber) {
      if (!number_may_end()) s += '0';
    } else if (tok_ == kLiteral) {
      s += lit_ + lit_pos_;
    } else if (expect_ == kColon) {
      s += ":null";
    } else if (expect_ == kValue && !after_comma_) {
      s += "null";
    }
    for (int i = depth_; i-- > 0;) s += stack_[size_t(i)];
    return s;
  }

 private:
  enum Expect : uint8_t { kKeyOrEnd, kKey, kColon, kValueOrEnd, kValue, kAfterValue };
  enum Token : uint8_t { kNone, kString, kNumber, kLiteral };
  enum Number : uint8_t { kMinus, kZero, kInt, kDot, kFrac, kE, kESign, kExp };

  void end_value() {
    tok_ = kNone;
    expect_ = kAfterValue;
  }

  bool close(unsigned char c) {
    if (uint8_t(stack_[size_t(depth_ - 1)]) != c) return false;
    --depth_;
    expect_ = kAfterValue;
    return true;
  }

  bool structural(unsigned char c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return true;
    switch (expect_) {
      case kKeyOrEnd:
        if (c == '}') return close(c);
        [[fallthrough]];
      case kKey:
        if (c != '"') return false;
        begin_string(true);
        return true;
      case kColon:
        if (c != ':') return false;
        expect_ = kValue;
        return true;
      case kValueOrEnd:
        if (c == ']') return close(c);
        [[fallthrough]];
      case kValue:
        return begin_value(c);
      case kAfterValue:
        if (c == ',') {
          expect_ = stack_[size_t(depth_ - 1)] == '}' ? kKey : kValue;
          after_comma_ = true;
          return true;
        }
        return (c == '}' || c == ']') && close(c);
    }
    return false;
  }

  void begin_string(bool key) {
    tok_ = kString;
    key_ = key;
    after_comma_ = false;
  }

  bool begin_value(unsigned char c) {
    if (c == '"') {
      begin_string(false);
      return true;
    }
    if (c == '{' || c == '[') {
      if (depth_ >= interfaces::kMaxJsonDepth) return false;  // parse_json would refuse it
      stack_[size_t(depth_++)] = c == '{' ? '}' : ']';
      expect_ = c == '{' ? kKeyOrEnd : kValueOrEnd;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      tok_ = kNumber;
      num_ = c == '-' ? kMinus : c == '0' ? kZero : kInt;
    } else if (c == 't' || c == 'f' || c == 'n') {
      tok_ = kLiteral;
      lit_ = c == 't' ? "true" : c == 'f' ? "false" : "null";
      lit_pos_ = 1;
    } else {
      return false;
    }
    after_comma_ = false;
    return true;
  }

  bool number_may_end() const { return num_ == kZero || num_ == kInt || num_ == kFrac || num_ == kExp; }

  // The number's next byte, by JSON's grammar: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
  bool number_byte(unsigned char c) {
    const bool digit = c >= '0' && c <= '9';
    const bool exponent = c == 'e' || c == 'E';
    Number next;
    if (digit) {
      if (num_ == kZero) return false;
      next = num_ == kMinus ? (c == '0' ? kZero : kInt) : num_ == kDot ? kFrac : num_ == kE || num_ == kESign ? kExp : num_;
    } else if (c == '.' && (num_ == kZero || num_ == kInt)) {
      next = kDot;
    } else if (exponent && (num_ == kZero || num_ == kInt || num_ == kFrac)) {
      next = kE;
    } else if ((c == '+' || c == '-') && num_ == kE) {
      next = kESign;
    } else {
      return false;
    }
    num_ = next;
    return true;
  }

  static int hex_digit(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  // A byte inside a string: escapes (\uXXXX surrogates paired) and UTF-8 checked as nlohmann's lexer checks them.
  bool string_byte(unsigned char c) {
    if (utf8_need_ > 0) {
      if (c < utf8_lo_ || c > utf8_hi_) return false;
      --utf8_need_;
      utf8_lo_ = 0x80;
      utf8_hi_ = 0xBF;
      return true;
    }
    if (esc_ == 1) {
      if (c == 'u') {
        esc_ = 2;
        hex_ = 0;
        return true;
      }
      if (want_low_ || !(c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't'))
        return false;
      esc_ = 0;
      return true;
    }
    if (esc_ >= 2) {
      const int d = hex_digit(c);
      if (d < 0) return false;
      const int at = esc_ - 2;
      // Each digit must leave a code an escape can still end as: a low surrogate right after a high one, never
      // a low surrogate alone.
      if (want_low_ && ((at == 0 && d != 0xD) || (at == 1 && d < 0xC))) return false;
      if (!want_low_ && at == 1 && hex_ == 0xD && d >= 0xC) return false;
      hex_ = uint16_t(hex_ << 4 | d);
      if (++esc_ == 6) {
        esc_ = 0;
        if (want_low_) want_low_ = false;
        else if (hex_ >= 0xD800 && hex_ <= 0xDBFF) want_low_ = true;
      }
      return true;
    }
    if (c == '\\') {
      esc_ = 1;
      return true;
    }
    if (want_low_) return false;
    if (c == '"') {
      tok_ = kNone;
      expect_ = key_ ? kColon : kAfterValue;
      return true;
    }
    if (c < 0x20) return false;
    if (c < 0x80) return true;
    auto lead = [&](uint8_t need, uint8_t lo, uint8_t hi) {
      utf8_need_ = need;
      utf8_lo_ = lo;
      utf8_hi_ = hi;
      return true;
    };
    if (c >= 0xC2 && c <= 0xDF) return lead(1, 0x80, 0xBF);
    if (c == 0xE0) return lead(2, 0xA0, 0xBF);
    if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) return lead(2, 0x80, 0xBF);
    if (c == 0xED) return lead(2, 0x80, 0x9F);
    if (c == 0xF0) return lead(3, 0x90, 0xBF);
    if (c >= 0xF1 && c <= 0xF3) return lead(3, 0x80, 0xBF);
    if (c == 0xF4) return lead(3, 0x80, 0x8F);
    return false;
  }

  std::array<char, interfaces::kMaxJsonDepth> stack_{'}'};  // the closers of the open containers, outermost first
  int depth_ = 1;
  Expect expect_ = kKeyOrEnd;
  Token tok_ = kNone;
  bool after_comma_ = false;
  bool key_ = false;        // the string being read is a key
  uint8_t esc_ = 0;         // 0: none, 1: after '\', 2 + n: n hex digits of a \u escape read
  uint16_t hex_ = 0;        // those digits' value
  bool want_low_ = false;   // a high surrogate escape was read: its low one comes next
  uint8_t utf8_need_ = 0;   // continuation bytes the character being read still needs
  uint8_t utf8_lo_ = 0x80, utf8_hi_ = 0xBF;  // the range the next of them must fall in
  Number num_ = kInt;
  const char* lit_ = "";
  uint8_t lit_pos_ = 0;
};

// Streaming JSON tool-call parser: when the body starts with {"name": "<fn>", "arguments": {...,
// emits kToolCallStart immediately and streams the JSON arguments object as it arrives: only bytes that keep it valid
// JSON (JsonPrefix), so that the deltas, with what finish() adds, always parse to the arguments the call reports.
// Falls back to buffered read_json_call() for stringified arguments or non-canonical key order.
class JsonCallStream final : public CallStream {
 public:
  explicit JsonCallStream(const std::vector<ojson>* tools) : tools_(tools) {}
  bool started() const override { return started_; }

  void feed(std::string_view chunk, std::vector<OutputEvent>* out) override {
    if (state_ == kDone) return;
    if (state_ == kBufferAll) {
      raw_.append(chunk);
      return;
    }
    if (!started_) raw_.append(chunk);
    buf_.append(chunk);
    step(out);
  }

  bool finish(std::vector<OutputEvent>* out) override {
    if (state_ == kHeader || state_ == kBufferAll) {
      ToolCall call;
      if (!read_json_call(raw_, tools_, &call)) return false;
      emit_start(out, call.name);
      emit_delta(out, dump_safe(call.arguments));
      out->push_back({OutputEvent::kToolCall, {}, std::move(call)});
      state_ = kDone;
      return true;
    }
    if (state_ == kStreamArgs) {  // the reply ended inside the arguments (a token limit, a malformed object)
      std::string suffix = args_.completion();
      args_raw_ += suffix;
      emit_delta(out, std::move(suffix));
    }
    ojson parsed = interfaces::parse_json(args_raw_);
    ToolCall call;
    call.name = name_;
    call.arguments = (!parsed.is_discarded() && parsed.is_object()) ? std::move(parsed) : ojson::object();
    out->push_back({OutputEvent::kToolCall, {}, std::move(call)});
    state_ = kDone;
    return true;
  }

 private:
  enum State { kHeader, kStreamArgs, kDone, kBufferAll };

  void step(std::vector<OutputEvent>* out) {
    if (state_ == kHeader) {
      size_t p = 0;
      std::string k1, fn, k2;
      auto bail = [&] { state_ = kBufferAll; };
      auto need_char = [&](char c) -> int {
        skip_ws(buf_, &p);
        if (p >= buf_.size()) return 0;
        if (buf_[p] != c) return bail(), -1;
        ++p;
        return 1;
      };
      auto need_str = [&](std::string* s) -> int {
        skip_ws(buf_, &p);
        const StrScan r = scan_json_string(buf_, &p, s);
        if (r == StrScan::kNeedMore) return 0;
        if (r == StrScan::kInvalid) return bail(), -1;
        return 1;
      };
      if (need_char('{') <= 0) return;
      if (need_str(&k1) <= 0) return;
      if (k1 != "name") return bail();
      if (need_char(':') <= 0) return;
      if (need_str(&fn) <= 0) return;
      if (fn.empty()) return bail();
      // Only `,` streams arguments; `}` (no arguments) or anything else buffers for finish() -> read_json_call.
      if (need_char(',') <= 0) return;
      if (need_str(&k2) <= 0) return;
      if (k2 != "arguments" && k2 != "parameters") return bail();
      if (need_char(':') <= 0) return;
      // Non-object arguments (stringified JSON, null, invalid) buffer for finish() -> read_json_call.
      if (need_char('{') <= 0) return;
      // Peek at the first non-whitespace byte inside the arguments object: an empty object (`}`) has nothing to
      // stream, and anything other than a JSON key quote (`"`) is malformed JSON that must stay text via read_json_call.
      size_t q = p;
      skip_ws(buf_, &q);
      if (q >= buf_.size()) return;
      if (buf_[q] != '"') return bail();
      name_ = std::move(fn);
      started_ = true;
      emit_start(out, name_);
      emit_delta(out, "{");
      args_raw_ = "{";
      buf_.erase(0, p);
      raw_.clear();
      state_ = kStreamArgs;
    }

    if (state_ == kStreamArgs) {
      // Bytes past one no JSON continues (refused_) are not the arguments'; the call ends before them.
      std::string piece;
      size_t i = 0;
      for (; i < buf_.size() && !refused_; ++i) {
        if (!args_.take(uint8_t(buf_[i]))) {
          refused_ = true;
          break;
        }
        held_ += buf_[i];
        if (!args_.holding()) {
          piece += held_;
          held_.clear();
        }
        if (args_.closed()) {
          state_ = kDone;
          break;
        }
      }
      buf_.clear();
      if (!piece.empty()) {
        args_raw_ += piece;
        emit_delta(out, std::move(piece));
      }
    }
  }

  const std::vector<ojson>* tools_;
  State state_ = kHeader;
  bool started_ = false;
  JsonPrefix args_;        // the arguments object read so far (kStreamArgs)
  std::string held_;       // bytes it took but holds back
  bool refused_ = false;   // a byte no JSON continues came: the rest is ignored
  std::string raw_;
  std::string buf_;
  std::string name_;
  std::string args_raw_;
};

}  // namespace

std::unique_ptr<CallStream> open_call_stream(CallReader reader, const std::vector<ojson>* tools) {
  if (reader == read_xml_call) return std::make_unique<XmlCallStream>(tools);
  if (reader == read_json_call) return std::make_unique<JsonCallStream>(tools);
  return std::make_unique<BufferedCallStream>(reader, tools);
}

// The templates' own spellings (Qwen3.5's chat_template.jinja; Qwen3's).
// XML uses "</function>\n</tool_call>" without a leading newline so zero-parameter functions match
// Qwen3.5's template spelling, and triggers on "<tool_call>" so non-newline variants cannot bypass the grammar.
const CallSyntax kXmlCallSyntax = {"<tool_call>\n<function=", ">\n", "</function>\n</tool_call>", "<tool_call>",
                                   "qwen_xml"};
const CallSyntax kJsonCallSyntax = {"<tool_call>\n{\"name\": \"", "\", \"arguments\": ", "}\n</tool_call>",
                                    "<tool_call>", "json"};

bool read_xml_call(const std::string& body, const std::vector<ojson>* tools, ToolCall* out) {
  size_t f = body.find("<function=");
  if (f == std::string::npos) return false;
  size_t e = body.find('>', f);
  if (e == std::string::npos) return false;
  out->name = py_strip(std::string_view(body).substr(f + 10, e - f - 10));
  if (out->name.empty()) return false;
  out->arguments = ojson::object();
  size_t limit = body.find("</function>", e + 1);
  if (limit == std::string::npos) limit = body.size();
  size_t pos = e + 1;
  while (pos < limit) {
    size_t p = body.find("<parameter=", pos);
    if (p == std::string::npos || p >= limit) break;
    size_t q = body.find('>', p);
    if (q == std::string::npos || q >= limit) return false;
    std::string key(py_strip(std::string_view(body).substr(p + 11, q - p - 11)));
    size_t end = body.find("</parameter>", q);
    size_t next_pos;
    if (end != std::string::npos && end <= limit) {
      next_pos = end + 12;
    } else {
      size_t next = body.find("<parameter=", q);
      end = (next != std::string::npos && next < limit) ? next : limit;
      next_pos = end;
    }
    std::string v = body.substr(q + 1, end - q - 1);
    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
    if (!v.empty() && v.back() == '\n') v.pop_back();
    out->arguments[key] = typed_value(v, find_param_schema(tools, out->name, key));
    pos = next_pos;
  }
  return true;
}

namespace {

// The escapes Muse Glimmer's template writes a name with (its esc_attr), undone.
std::string xml_unescape(std::string_view s) {
  static constexpr std::pair<std::string_view, char> kEscapes[] = {
      {"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
  std::string out;
  for (size_t i = 0; i < s.size();) {
    bool escape = false;
    if (s[i] == '&')
      for (const auto& [text, c] : kEscapes)
        if (s.substr(i).starts_with(text)) {
          out += c;
          i += text.size();
          escape = true;
          break;
        }
    if (!escape) out += s[i++];
  }
  return out;
}

}  // namespace

bool read_atem_call(const std::string& body, const std::vector<ojson>* tools, ToolCall* out) {
  constexpr std::string_view kInvoke = "<atem:invoke name=\"", kParam = "<atem:parameter name=\"",
                             kParamEnd = "</atem:parameter>", kInvokeEnd = "</atem:invoke>", kNameEnd = "\">";
  const size_t i = body.find(kInvoke);
  if (i == std::string::npos) return false;
  const size_t n = body.find(kNameEnd, i + kInvoke.size());
  if (n == std::string::npos) return false;
  out->name = xml_unescape(std::string_view(body).substr(i + kInvoke.size(), n - i - kInvoke.size()));
  if (out->name.empty()) return false;
  out->arguments = ojson::object();
  size_t limit = body.find(kInvokeEnd, n);
  if (limit == std::string::npos) limit = body.size();
  for (size_t pos = n + kNameEnd.size(); pos < limit;) {
    const size_t p = body.find(kParam, pos);
    if (p == std::string::npos || p >= limit) break;
    const size_t q = body.find(kNameEnd, p + kParam.size());
    if (q == std::string::npos || q >= limit) return false;
    const std::string key = xml_unescape(std::string_view(body).substr(p + kParam.size(), q - p - kParam.size()));
    size_t end = body.find(kParamEnd, q);
    size_t next_pos;
    if (end != std::string::npos && end <= limit) {
      next_pos = end + kParamEnd.size();
    } else {  // a value never closed: up to the next parameter or the call's end
      const size_t next = body.find(kParam, q);
      end = (next != std::string::npos && next < limit) ? next : limit;
      next_pos = end;
    }
    const std::string v = body.substr(q + kNameEnd.size(), end - q - kNameEnd.size());
    out->arguments[key] = typed_value(v, find_param_schema(tools, out->name, key));
    pos = next_pos;
  }
  return true;
}

bool read_json_call(const std::string& body, const std::vector<ojson>*, ToolCall* out) {
  ojson j = interfaces::parse_json(body);
  if (j.is_discarded() || !j.is_object() || !j.contains("name") || !j["name"].is_string()) return false;
  out->name = j["name"].get<std::string>();
  if (out->name.empty()) return false;
  // "arguments" (or "parameters"): an object, or an object written as JSON text.
  const char* key = j.contains("arguments") ? "arguments" : "parameters";
  ojson args = j.contains(key) ? j[key] : ojson::object();
  if (args.is_string()) args = interfaces::parse_json(args.get<std::string>());
  if (args.is_null()) args = ojson::object();
  if (!args.is_object()) return false;
  out->arguments = std::move(args);
  return true;
}

}  // namespace flyx::models::formats
