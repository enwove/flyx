# Jinja engine from llama.cpp

The chat-template engine flyx renders model templates with. It is
llama.cpp's own Jinja implementation (introduced in llama.cpp PR #18462),
copied (with the differences below) from

    https://github.com/ggml-org/llama.cpp  commit f7591a6 (2026-11-07)

under the MIT license (`LICENSE`, "Copyright (c) 2023-2026 The ggml authors").

| here | llama.cpp |
|---|---|
| `jinja/` | `common/jinja/` (lexer, parser, runtime, values, input marking, template capabilities) |
| `json.h`, `json.cpp` | `common/json.h`, `common/json.cpp` (`common_json`, a thin layer over nlohmann/json) |
| `unicode.h`, `unicode.cpp` | `common/unicode.h`, `common/unicode.cpp` (UTF-8 helpers) |
| `LICENSE` | `LICENSE` |

nlohmann/json is ours (`third_party/nlohmann`). Differences from upstream:

* `ggml.h` is added: a shim that defines `GGML_ASSERT`, the one thing
  `json.cpp` takes from ggml.
* `jinja/value.cpp`, `jinja/value.h`: `dictsort` compares strings
  case-insensitively unless `case_sensitive` is given (Jinja2's default),
  in a stable sort as Python's `sorted()`; upstream always compared them as
  they are.  Strings are lowercased as the engine's `lower` filter lowers
  them, ASCII letters only; Jinja2 lowers all of Unicode, so keys that
  differ in a capital beyond ASCII (`Ä`, `Ω`) can sort otherwise than in
  transformers.  A float printed (`{{ x }}`, `~`) is Python's `repr()` of it
  (upstream: six decimals, trailing zeros removed).  Gemma 4's template
  sorts a tool's properties and a call's arguments by `dictsort` and prints
  numbers bare, so without these a key that begins in capitals or a float
  of more digits renders differently from transformers.  Marked `flyx:` in
  the source; candidates to send upstream.
* `jinja/string.cpp`: `strip()` without a character set (the `trim` filter,
  `.strip()`, `.lstrip()`, `.rstrip()`) removes the whitespace Python's
  `str.isspace()` accepts, Unicode spaces such as U+3000 included; upstream
  removes ASCII whitespace only.  transformers renders with Python's rules,
  so without this a message ending in an ideographic space renders
  differently (`tests/e2e/check_real_model.py`, the content-parts case).
  Marked `fastest:` in the source; a candidate to send upstream.
* `jinja/value.cpp`: `split()` and `rsplit()` mark every piece of a client
  string as client text; upstream marks only the last piece, so in
  `content.split('</think>')[0]` (Qwen3.5's template takes an assistant
  turn's thinking this way) special-token text would be read as real
  tokens. Found by the differential test of decision 0018
  (`tests/models/formats/qwen35_test.cpp`). Marked `fastest:` in the source;
  a candidate to send upstream.
* `jinja/value.cpp`, `jinja/value.h`: text made from a value that holds a
  client string is client text: `tojson` of it, and a list or a mapping
  turned into a string (`| string`, `~`).  Object keys from client JSON are
  client strings.  Upstream returns such text as template text, so a tool
  definition, a call's arguments or an argument's name could carry
  special-token text that is then read as real tokens.  Found while checking
  that the special tokens of a prompt are the ones the template wrote
  (`tests/core/render/chat_test.cpp`, the twin with the client's special-token
  text taken out).  Marked `fastest:` in the source; a candidate to send
  upstream.
* `jinja/value.cpp`, `jinja/value.h`: `tojson(sort_keys=true)` is implemented
  (sorting object keys lexicographically in UTF-8 order, matching Python's
  `json.dumps(..., sort_keys=True)`); upstream threw `not_implemented_exception`.
  Needed by Inkling-2-Mini's chat template. Marked `flyx:` in the source.
* `jinja/value.h`, `jinja/value.cpp`: `value_uint_t`, an Integer above
  `INT64_MAX` (JSON's unsigned 64-bit range, e.g. an id in a tool call's
  arguments) whose text (output, `~`, `| string`, `tojson`) is its exact
  digits, as Python's int prints them; upstream holds every integer as
  `int64_t`, so such a value renders as a negative number.
  `core/render/chat.cpp` makes one for such a JSON number
  (`tests/core/render/chat_cases.py`, the 64-bit id case).  Marked `flyx:`
  in the source.
* `jinja/lexer.cpp`: `lstrip_blocks` trims the start of a template only
  where whitespace alone stands before its first block or comment tag;
  upstream trimmed it whatever the template's first character was, so
  `a{% if x %}` lost its `a`, `x   {% if x %}` its `x   ` and a template
  opening with a newline before a tag its newline (Jinja2 keeps all three).
  `tests/third_party/jinja/local_changes_test.cpp`.  Marked `flyx:` in the
  source; a candidate to send upstream.
* `jinja/runtime.cpp`: a negative index into a string counts from its end
  (`content[-1]`), as one into a list does; upstream gave undefined, so
  `{% if s[-1] == '\n' %}` was never true.  Strings still index bytes, as
  everywhere in the engine (Python indexes code points).
  `tests/third_party/jinja/local_changes_test.cpp`.  Marked `flyx:` in the
  source; a candidate to send upstream.
* `jinja/runtime.cpp`, `jinja/value.cpp`, `jinja/string.h`,
  `jinja/string.cpp`: a byte taken from a string by index (`content[0]`,
  `content[-1]`) or by slice keeps the client-text mark of the part it comes
  from (`string::bytes_at`).  Upstream returned an indexed byte as template
  text, so a template copying a message a byte at a time
  (`{% for i in range(content | length) %}{{ content[i] }}{% endfor %}`)
  wrote the client's special-token text as template text, which
  `core/render/chat.cpp` then reads as real tokens; and it marked a slice as
  client text only where every part of the string was, so a slice of a
  string the template had joined to a client's (`('x' ~ content)[1:]`) lost
  the mark too.  `tests/third_party/jinja/local_changes_test.cpp`.  Marked
  `flyx:` in the source; a candidate to send upstream.
* `jinja/runtime.cpp`: arithmetic as Python's.  Two integers are added,
  subtracted, multiplied, compared and reduced (`%`) exactly in int64, the
  remainder taking the divisor's sign (`-1 % 2` is `1`), a float's too
  (`-5 % 3.0` is `1.0`); a zero divisor raises (`division by zero`,
  `integer modulo by zero`, `float modulo by zero`).  Upstream computed in
  doubles with C's `fmod`: integers past 2^53 lost digits or, held as +-inf
  by `value_int_t`, came back from an undefined cast (`9007199254740993 - 1`
  gave `-9223372036854775808`), the remainder took the dividend's sign, and
  a zero divisor gave `inf`, `nan` or an undefined cast.  Left as they are:
  a result past int64 is a float (Python's int prints every digit), and a
  quotient by an integer past 2^53 can differ in its last digit.
  `tests/third_party/jinja/local_changes_test.cpp`.  Marked `flyx:` in the
  source; a candidate to send upstream.

Everything else is byte-for-byte upstream.

To update: copy the same files from a newer llama.cpp commit, note the
commit here, and run the chat-template tests (`ctest -R chat`).

flyx uses it in `core/render/chat.cpp` (decision 0017).
