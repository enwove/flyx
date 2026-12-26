// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Zero-dependency 7-language i18n runtime backed by build-time string pool,
// sorted lookup tables, Thompson NFA PikeVM bytecode, and folded arrow-function rules.

use std::borrow::Cow;

include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

/// Supported desktop console languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    En,
    Zh,
    Es,
    Fr,
    De,
    Ja,
    Ko,
}

impl Lang {
    pub const ALL: &'static [Lang] = &[
        Lang::En,
        Lang::Zh,
        Lang::Es,
        Lang::Fr,
        Lang::De,
        Lang::Ja,
        Lang::Ko,
    ];

    /// Short ISO-639-1 code (`"en"`, `"zh"`, `"es"`, `"fr"`, `"de"`, `"ja"`, `"ko"`).
    pub fn code(self) -> &'static str {
        match self.table_index() {
            None => "en",
            Some(i) => LANG_META[i].0,
        }
    }

    /// Native display name (`"English"`, `"中文"`, `"Español"`, ...).
    pub fn label(self) -> &'static str {
        match self.table_index() {
            None => "English",
            Some(i) => LANG_META[i].1,
        }
    }

    /// BCP-47 language tag (`"en"`, `"zh-CN"`, `"es"`, `"fr"`, `"de"`, `"ja"`, `"ko"`).
    pub fn tag(self) -> &'static str {
        match self.table_index() {
            None => "en",
            Some(i) => LANG_META[i].2,
        }
    }

    /// Parse a language code or locale tag (e.g. `"zh"`, `"zh-CN"`, `"fr_FR.UTF-8"`).
    pub fn from_code(s: &str) -> Option<Lang> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        let primary = trimmed
            .split(['-', '_', '.', '@', ':'])
            .next()
            .unwrap_or("");
        if primary.eq_ignore_ascii_case("en") {
            Some(Lang::En)
        } else if primary.eq_ignore_ascii_case("zh") {
            Some(Lang::Zh)
        } else if primary.eq_ignore_ascii_case("es") {
            Some(Lang::Es)
        } else if primary.eq_ignore_ascii_case("fr") {
            Some(Lang::Fr)
        } else if primary.eq_ignore_ascii_case("de") {
            Some(Lang::De)
        } else if primary.eq_ignore_ascii_case("ja") {
            Some(Lang::Ja)
        } else if primary.eq_ignore_ascii_case("ko") {
            Some(Lang::Ko)
        } else {
            None
        }
    }

    /// Detect the user's preferred UI language via `cpui::preferred_languages()` first,
    /// falling back to `LC_ALL`/`LC_MESSAGES`/`LANG` environment variables and finally `En`.
    pub fn detect_system() -> Lang {
        for tag in cpui::preferred_languages() {
            if let Some(lang) = Self::from_code(&tag) {
                return lang;
            }
        }
        for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(var) {
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("C") || trimmed.eq_ignore_ascii_case("POSIX") {
                    return Lang::En;
                }
                if let Some(lang) = Self::from_code(trimmed) {
                    return lang;
                }
            }
        }
        Lang::En
    }

    #[inline]
    fn table_index(self) -> Option<usize> {
        match self {
            Lang::En => None,
            Lang::Zh => Some(0),
            Lang::Es => Some(1),
            Lang::Fr => Some(2),
            Lang::De => Some(3),
            Lang::Ja => Some(4),
            Lang::Ko => Some(5),
        }
    }
}

/// Translate a UI string (preserving leading/trailing whitespace, normalizing internal runs of
/// whitespace, checking `dict` first then all 132 ordered PikeVM regex + arrow-function rules).
pub fn t(lang: Lang, s: &str) -> Cow<'static, str> {
    if s.is_empty() {
        return Cow::Borrowed("");
    }
    let Some(lang_idx) = lang.table_index() else {
        return Cow::Owned(s.to_owned());
    };

    let (lead_ws, core, trail_ws) = split_ws_and_normalize(s);
    if core.is_empty() || !core.bytes().any(|b| b.is_ascii_alphabetic()) {
        return Cow::Owned(s.to_owned());
    }

    if let Some(v) = lookup_table(DICT_KEYS, DICT_VALS, lang_idx, &core) {
        if lead_ws.is_empty() && trail_ws.is_empty() {
            return Cow::Borrowed(v);
        }
        let mut out = String::with_capacity(lead_ws.len() + v.len() + trail_ws.len());
        out.push_str(lead_ws);
        out.push_str(v);
        out.push_str(trail_ws);
        return Cow::Owned(out);
    }

    for (rule_idx, actions) in RULE_ACTIONS.iter().enumerate() {
        let action = actions[lang_idx];
        if matches!(action, RuleAction::None) {
            continue;
        }
        let mut caps: [Option<&str>; MAX_CAP_GROUPS + 1] = [None; MAX_CAP_GROUPS + 1];
        let num_caps = match RULE_MATCHERS[rule_idx] {
            RuleMatcher::Exact(span) => {
                if span.get() != Some(core.as_ref()) {
                    continue;
                }
                caps[0] = Some(core.as_ref());
                0usize
            }
            RuleMatcher::Nfa {
                start,
                len,
                num_caps,
                min_len,
                prefix,
                suffix,
                needle,
            } => {
                let k = core.as_ref();
                if k.len() < min_len as usize {
                    continue;
                }
                if prefix.get().is_some_and(|pre| !k.starts_with(pre))
                    || suffix.get().is_some_and(|suf| !k.ends_with(suf))
                    || needle.get().is_some_and(|mid| !k.contains(mid))
                {
                    continue;
                }
                let Some(saves) = pikevm_match(start, len, k) else {
                    continue;
                };
                caps[0] = Some(k);
                let nc = num_caps as usize;
                for g in 1..=nc {
                    let s0 = saves[(g - 1) * 2];
                    let s1 = saves[(g - 1) * 2 + 1];
                    if s0 != usize::MAX && s1 != usize::MAX && s0 <= s1 {
                        caps[g] = Some(&k[s0..s1]);
                    }
                }
                nc
            }
        };

        let mut out = String::with_capacity(s.len() + 32);
        out.push_str(lead_ws);
        match action {
            RuleAction::None => unreachable!(),
            RuleAction::Template(span) => {
                if let Some(tpl) = span.get() {
                    expand_template(tpl, &caps, num_caps, &mut out);
                }
            }
            RuleAction::Fn(fn_id) => {
                eval_fn_rule(fn_id, &caps, &mut out);
            }
        }
        out.push_str(trail_ws);
        return Cow::Owned(out);
    }

    Cow::Owned(s.to_owned())
}

/// Translate a server/client error string (whole string first, else split sentences on
/// `(?<=\.)\s+`, translate each sentence, and collapse space after CJK punctuation `。！？`).
pub fn t_err(lang: Lang, s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let whole = t(lang, s);
    if whole.as_ref() != s {
        return whole.into_owned();
    }

    let parts = split_sentences_after_dot(s);
    if parts.len() <= 1 {
        return whole.into_owned();
    }

    let mut joined = String::with_capacity(s.len() + 32);
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            joined.push(' ');
        }
        joined.push_str(&t(lang, part));
    }
    collapse_cjk_punct_space(&joined)
}

/// Translate an API-doc sentence (exact lookup in `html` table after normalizing whitespace,
/// preserving inline HTML tags verbatim as in `lib/i18n.js`).
pub fn tx(lang: Lang, en: &str) -> Cow<'static, str> {
    if en.is_empty() {
        return Cow::Borrowed("");
    }
    let Some(lang_idx) = lang.table_index() else {
        return Cow::Owned(en.to_owned());
    };
    let (_, core, _) = split_ws_and_normalize(en);
    if let Some(v) = lookup_table(HTML_KEYS, HTML_VALS, lang_idx, &core).filter(|v| !v.is_empty()) {
        return Cow::Borrowed(v);
    }
    Cow::Owned(en.to_owned())
}

/// Translate an API-doc sentence via `tx()` and strip inline HTML tags (`<code>`, `<a>`, etc.)
/// for plain-text native UI labels.
pub fn tx_plain(lang: Lang, en: &str) -> Cow<'static, str> {
    strip_html_tags(tx(lang, en))
}

/// Lookup one of the 6 long named paragraphs (`sessions1`, `sessionsCompact`, `sessionsDisk`,
/// `sessions2`, `sessionsInspect`, `more`) from `paras`, returning the English default for
/// `Lang::En` (or missing translation) and `""` for unknown keys.
pub fn para(lang: Lang, key: &str) -> &'static str {
    if let Some(v) = lang
        .table_index()
        .and_then(|idx| lookup_table(PARAS_KEYS, PARAS_VALS, idx, key))
    {
        return v;
    }
    en_para(key)
}

fn en_para(key: &str) -> &'static str {
    match key {
        "sessions1" => "FLYX matches requests to conversations by their history. By default, the server plans for two full-context sessions so a title request can run while the main conversation is active. If only one session fits, the next turn can restore a matching checkpoint from host memory or disk.",
        "sessionsCompact" => "Claude Code generates a summary during <code>/compact</code>. If a reply reaches its output limit, the client may ask the model to continue. On the next turn, FLYX prefills the rewritten history after the last reusable prefix. If none matches, it prefills the whole prompt.",
        "sessionsDisk" => "For a 40 GB disk cache, start <code>flyx serve</code> with <code>--kv-disk ./flyx-cache:40</code>. As a long conversation grows, FLYX captures incremental checkpoints roughly every 10,240 tokens and writes new KV rows in the background.",
        "sessions2" => "Available slots limit how many requests run at once. The rest wait according to <code>--queue</code> and <code>--queue-timeout</code>. A new request that repeats or extends a conversation still generating a reply cancels the older request. Disconnecting also cancels that client's request. Claude Code sessions, subagents and Codex threads with different identifiers can send identical prompts without cancelling each other.",
        "sessionsInspect" => "Open <a href=\"#requests\">Requests</a> and select the affected turn to see how many input tokens it reused and how long it spent in the queue, in prefill and in decode. The detail also shows when a newer request replaced it. When Claude Code provides the labels, you can also identify the summary and the first turn after compaction.",
        "more" => "<code>docs/server.md</code> has every field, <code>docs/models.md</code> the models and drafters, <code>docs/monitor.md</code> this page and the terminal panel, <code>docs/building.md</code> the build; the C API is <code>include/flyx/flyx.h</code>.",
        _ => "",
    }
}

// ============================================================================
// Whitespace, Table Lookup, Template Expansion, Sentence Splitting, HTML Strip
// ============================================================================

/// ECMAScript `\s` (`WhiteSpace` | `LineTerminator`).
#[inline]
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
            | '\u{FEFF}'
    )
}

fn split_ws_and_normalize(s: &str) -> (&str, Cow<'_, str>, &str) {
    let lead_end = s
        .char_indices()
        .find(|&(_, c)| !is_js_whitespace(c))
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    if lead_end == s.len() {
        return (s, Cow::Borrowed(""), "");
    }
    let trail_start = s
        .char_indices()
        .rev()
        .find(|&(_, c)| !is_js_whitespace(c))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(lead_end);

    let lead = &s[..lead_end];
    let core = &s[lead_end..trail_start];
    let trail = &s[trail_start..];

    // Fast path: check whether `core` already has single ASCII spaces only.
    let mut needs_norm = false;
    let mut prev_space = false;
    for c in core.chars() {
        if c == ' ' {
            if prev_space {
                needs_norm = true;
                break;
            }
            prev_space = true;
        } else if is_js_whitespace(c) {
            needs_norm = true;
            break;
        } else {
            prev_space = false;
        }
    }

    if !needs_norm {
        return (lead, Cow::Borrowed(core), trail);
    }

    let mut normalized = String::with_capacity(core.len());
    let mut in_ws = false;
    for c in core.chars() {
        if is_js_whitespace(c) {
            if !in_ws {
                normalized.push(' ');
                in_ws = true;
            }
        } else {
            normalized.push(c);
            in_ws = false;
        }
    }
    (lead, Cow::Owned(normalized), trail)
}

#[inline]
fn lookup_table(
    keys: &[Span],
    vals: &[[Span; 6]],
    lang_idx: usize,
    key: &str,
) -> Option<&'static str> {
    let idx = keys
        .binary_search_by(|span| span.get().unwrap_or("").cmp(key))
        .ok()?;
    vals[idx][lang_idx].get()
}

fn expand_template(tpl: &str, caps: &[Option<&str>], num_caps: usize, out: &mut String) {
    let bytes = tpl.as_bytes();
    let mut i = 0;
    let mut seg_start = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            match next {
                b'$' => {
                    out.push_str(&tpl[seg_start..i]);
                    out.push('$');
                    i += 2;
                    seg_start = i;
                    continue;
                }
                b'&' => {
                    out.push_str(&tpl[seg_start..i]);
                    if let Some(m0) = caps[0] {
                        out.push_str(m0);
                    }
                    i += 2;
                    seg_start = i;
                    continue;
                }
                b'`' | b'\'' => {
                    // Anchored ^...$: prefix before match and suffix after match are empty.
                    out.push_str(&tpl[seg_start..i]);
                    i += 2;
                    seg_start = i;
                    continue;
                }
                b'0'..=b'9' => {
                    let d1 = (next - b'0') as usize;
                    let mut matched_group: Option<(usize, usize)> = None;
                    if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                        let d2 = d1 * 10 + (bytes[i + 2] - b'0') as usize;
                        if (1..=num_caps).contains(&d2) {
                            matched_group = Some((d2, 3));
                        }
                    }
                    if matched_group.is_none() && (1..=num_caps).contains(&d1) {
                        matched_group = Some((d1, 2));
                    }
                    if let Some((group, adv)) = matched_group {
                        out.push_str(&tpl[seg_start..i]);
                        if let Some(val) = caps.get(group).and_then(|s| *s) {
                            out.push_str(val);
                        }
                        i += adv;
                        seg_start = i;
                        continue;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    out.push_str(&tpl[seg_start..]);
}

/// Split `s` matching JS `s.split(/(?<=\.)\s+/)`.
fn split_sentences_after_dot(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut iter = s.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if ch == '.' && iter.peek().is_some_and(|&(_, next_ch)| is_js_whitespace(next_ch)) {
            let after_dot = idx + 1;
            parts.push(&s[start..after_dot]);
            let mut ws_end = after_dot;
            while let Some(&(w_idx, w_ch)) = iter.peek() {
                if is_js_whitespace(w_ch) {
                    ws_end = w_idx + w_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            start = ws_end;
        }
    }
    parts.push(&s[start..]);
    parts
}

/// Collapse a single ASCII space immediately following `。`, `！`, or `？`
/// (matching JS `.replace(/([。！？]) /g, "$1")`).
fn collapse_cjk_punct_space(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cjk_punct = false;
    for ch in s.chars() {
        if prev_cjk_punct && ch == ' ' {
            prev_cjk_punct = false;
            continue;
        }
        out.push(ch);
        prev_cjk_punct = matches!(ch, '。' | '！' | '？');
    }
    out
}

fn strip_html_tags(s: Cow<'static, str>) -> Cow<'static, str> {
    if !s.contains('<') {
        return s;
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        let is_tag_start = bytes[i] == b'<'
            && i + 1 < bytes.len()
            && (bytes[i + 1] == b'/' || bytes[i + 1].is_ascii_alphabetic());
        if let Some(rel_end) = is_tag_start.then(|| s[i + 1..].find('>')).flatten() {
            i = i + 1 + rel_end + 1;
            continue;
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Cow::Owned(out)
}

// ============================================================================
// Linear-Time Safe PikeVM (Thompson NFA with Leftmost-First Priority)
// ============================================================================

type Saves = [usize; MAX_SAVE_SLOTS];

#[inline]
fn match_class(class_id: u16, ch: char) -> bool {
    let cd = CLASS_DEFS[class_id as usize];
    let start = cd.start as usize;
    let end = start + cd.len as usize;
    let hit = CLASS_ITEMS[start..end]
        .iter()
        .any(|&(lo, hi)| (lo..=hi).contains(&ch));
    if cd.negated { !hit } else { hit }
}

fn pikevm_match(prog_start: u16, prog_len: u16, input: &str) -> Option<Saves> {
    let prog = &NFA_INSTS[prog_start as usize..(prog_start as usize + prog_len as usize)];
    let mut visited = vec![0u32; prog.len()];
    let mut epoch: u32 = 1;
    let mut clist: Vec<(u16, Saves)> = Vec::with_capacity(16);
    let mut nlist: Vec<(u16, Saves)> = Vec::with_capacity(16);
    let mut stack: Vec<(u16, Saves)> = Vec::with_capacity(16);

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        prog: &[Inst],
        start_pc: u16,
        start_saves: Saves,
        pos: usize,
        at_end: bool,
        epoch: u32,
        visited: &mut [u32],
        list: &mut Vec<(u16, Saves)>,
        stack: &mut Vec<(u16, Saves)>,
    ) -> Option<Saves> {
        stack.clear();
        stack.push((start_pc, start_saves));
        while let Some((pc, mut saves)) = stack.pop() {
            let idx = pc as usize;
            if visited[idx] == epoch {
                continue;
            }
            visited[idx] = epoch;
            match prog[idx] {
                Inst::Jump(target) => stack.push((target, saves)),
                Inst::Split(a, b) => {
                    // Push b before a so a (higher priority) is popped first.
                    stack.push((b, saves));
                    stack.push((a, saves));
                }
                Inst::Save(slot) => {
                    saves[slot as usize] = pos;
                    stack.push((pc + 1, saves));
                }
                Inst::End => {
                    if at_end {
                        stack.push((pc + 1, saves));
                    }
                }
                Inst::Match => return Some(saves),
                Inst::Char(_) | Inst::Any | Inst::Digit | Inst::NonWs | Inst::Class(_) => {
                    if !at_end {
                        list.push((pc, saves));
                    }
                }
            }
        }
        None
    }

    let init = [usize::MAX; MAX_SAVE_SLOTS];
    if let Some(m) = add_thread(
        prog,
        0,
        init,
        0,
        input.is_empty(),
        epoch,
        &mut visited,
        &mut clist,
        &mut stack,
    ) {
        return Some(m);
    }

    for (byte_pos, ch) in input.char_indices() {
        if clist.is_empty() {
            return None;
        }
        let next_pos = byte_pos + ch.len_utf8();
        let next_at_end = next_pos == input.len();
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            visited.fill(0);
            epoch = 1;
        }
        nlist.clear();

        for (pc, saves) in clist.drain(..) {
            let matched = match prog[pc as usize] {
                Inst::Char(expected) => ch == expected,
                Inst::Any => !matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}'),
                Inst::Digit => ch.is_ascii_digit(),
                Inst::NonWs => !is_js_whitespace(ch),
                Inst::Class(cid) => match_class(cid, ch),
                _ => false,
            };
            if !matched {
                continue;
            }
            if let Some(m) = add_thread(
                prog,
                pc + 1,
                saves,
                next_pos,
                next_at_end,
                epoch,
                &mut visited,
                &mut nlist,
                &mut stack,
            ) {
                return Some(m);
            }
        }
        std::mem::swap(&mut clist, &mut nlist);
    }

    None
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys in the `dict` of a language's file, read apart from build.rs's parser: string
    /// literals with a colon behind them.
    fn dict_keys_in(js: &str) -> usize {
        let dict = js.split_once("\n  dict: {").unwrap().1;
        let dict = dict.split_once("\n  },").unwrap().0;
        let mut keys = 0;
        for line in dict.lines().filter(|l| !l.trim_start().starts_with("//")) {
            let mut rest = line;
            while let Some((_, open)) = rest.split_once('"') {
                let mut escaped = false;
                let end = open
                    .find(|c| {
                        let closes = c == '"' && !escaped;
                        escaped = c == '\\' && !escaped;
                        closes
                    })
                    .expect("an unclosed string");
                rest = &open[end + 1..];
                keys += usize::from(rest.starts_with(':'));
            }
        }
        keys
    }

    #[test]
    fn every_dictionary_line_is_read_once() {
        let sources = [
            include_str!("../i18n/zh.js"),
            include_str!("../i18n/es.js"),
            include_str!("../i18n/fr.js"),
            include_str!("../i18n/de.js"),
            include_str!("../i18n/ja.js"),
            include_str!("../i18n/ko.js"),
        ];
        for (js, lang) in sources.into_iter().zip(Lang::ALL.iter().skip(1)) {
            assert_eq!(DICT_KEYS.len(), dict_keys_in(js), "{lang:?}: a key twice, or one not read");
        }
    }

    #[test]
    fn every_language_has_every_key() {
        assert_eq!(RULE_MATCHERS.len(), RULE_ACTIONS.len());
        const {
            assert!(!DICT_KEYS.is_empty() && !HTML_KEYS.is_empty() && !PARAS_KEYS.is_empty());
            assert!(GENERATED_FN_RULES > 0);
            assert!(GENERATED_POOL_BYTES > 0);
            assert!(GENERATED_UNIQUE_STRINGS > 0);
            assert!(GENERATED_NFA_INSTS > 0);
            assert!(GENERATED_CHAR_CLASSES > 0);
        }
        assert_eq!(POOL.len(), GENERATED_POOL_BYTES);
        assert_eq!(NFA_INSTS.len(), GENERATED_NFA_INSTS);
        assert_eq!(CLASS_DEFS.len(), GENERATED_CHAR_CLASSES);

        for (lang_idx, &lang) in Lang::ALL[1..].iter().enumerate() {
            let dict_count = DICT_VALS
                .iter()
                .filter(|row| row[lang_idx].get().is_some())
                .count();
            let html_count = HTML_VALS
                .iter()
                .filter(|row| row[lang_idx].get().is_some())
                .count();
            let paras_count = PARAS_VALS
                .iter()
                .filter(|row| row[lang_idx].get().is_some())
                .count();
            let rules_count = RULE_ACTIONS
                .iter()
                .filter(|row| !matches!(row[lang_idx], RuleAction::None))
                .count();

            assert_eq!(dict_count, DICT_KEYS.len(), "a text without its {lang:?}");
            assert_eq!(html_count, HTML_KEYS.len(), "a marked-up text without its {lang:?}");
            assert_eq!(paras_count, PARAS_KEYS.len(), "a paragraph without its {lang:?}");
            // Chinese has no rule for a bare "on": its dictionary has the word.
            let missing = usize::from(lang == Lang::Zh);
            assert_eq!(rules_count + missing, RULE_MATCHERS.len(), "a rule without its {lang:?}");
        }

        // Keys are kept as written, runs of spaces included.
        for raw_key in ["Overview  (1)", "Model  (2)", "Requests  (3)", "Chat  (4)"] {
            for lang_idx in 0..6 {
                assert!(
                    lookup_table(DICT_KEYS, DICT_VALS, lang_idx, raw_key).is_some(),
                    "missing raw dict key {raw_key:?} for lang_idx {lang_idx}"
                );
            }
        }
    }

    #[test]
    fn workload_and_first_output_weight_strings_in_every_language() {
        // What the Model page's two fields show (pages/model/settings.rs, render_general).
        for key in [
            "Workload",
            "First output weight",
            "Who reads the replies. Auto: by whether they stream.",
            "How much the wait for the first output counts beside the whole reply.",
            "the workload's",
        ] {
            assert!(lookup_table(DICT_KEYS, DICT_VALS, 0, key).is_some(), "missing dict key {key:?}");
        }
        // The kinds as --workload spells them.
        for &lang in Lang::ALL {
            for kind in ["chat", "agent", "batch"] {
                assert_eq!(t(lang, kind), kind);
            }
        }
    }

    #[test]
    fn lang_metadata_and_parsing() {
        assert_eq!(Lang::ALL.len(), 7);
        assert_eq!(Lang::default(), Lang::En);

        let expected = [
            (Lang::En, "en", "English", "en"),
            (Lang::Zh, "zh", "中文", "zh-CN"),
            (Lang::Es, "es", "Español", "es"),
            (Lang::Fr, "fr", "Français", "fr"),
            (Lang::De, "de", "Deutsch", "de"),
            (Lang::Ja, "ja", "日本語", "ja"),
            (Lang::Ko, "ko", "한국어", "ko"),
        ];
        for (lang, code, label, tag) in expected {
            assert_eq!(lang.code(), code);
            assert_eq!(lang.label(), label);
            assert_eq!(lang.tag(), tag);
            assert_eq!(Lang::from_code(code), Some(lang));
            assert_eq!(Lang::from_code(tag), Some(lang));
            assert_eq!(Lang::from_code(&code.to_ascii_uppercase()), Some(lang));
        }

        assert_eq!(Lang::from_code("zh_CN.UTF-8"), Some(Lang::Zh));
        assert_eq!(Lang::from_code("fr-CA"), Some(Lang::Fr));
        assert_eq!(Lang::from_code("pt-BR"), None);
        assert_eq!(Lang::from_code(""), None);
        assert_eq!(Lang::from_code("english"), None);

        // detect_system always returns a valid Lang without panicking.
        let detected = Lang::detect_system();
        assert!(Lang::ALL.contains(&detected));
    }

    #[test]
    fn whitespace_ascii_guard_and_unicode_escapes() {
        // Zero-copy borrowed dict lookup when no surrounding whitespace.
        let overview = t(Lang::Zh, "Overview");
        assert_eq!(overview.as_ref(), "概览");
        assert!(matches!(overview, Cow::Borrowed(_)));

        // Preserves leading & trailing whitespace, collapses internal runs.
        assert_eq!(t(Lang::Zh, "  Server\n\t  settings  "), "  服务器设置  ");
        assert_eq!(t(Lang::De, "\tOverview\n"), "\tÜbersicht\n");

        // ASCII-letter guard: strings without [A-Za-z] are untouched.
        assert_eq!(t(Lang::Zh, "123.45"), "123.45");
        assert_eq!(t(Lang::Zh, "   "), "   ");
        assert_eq!(t(Lang::Zh, ""), "");
        assert_eq!(t(Lang::De, "你好世界"), "你好世界");

        // English is identity pass-through.
        assert_eq!(t(Lang::En, "  Overview  "), "  Overview  ");

        // \u2026 decoded identically to literal U+2026 in zh.js.
        assert_eq!(t(Lang::Zh, "Add a folder…"), "添加文件夹…");
        assert_eq!(
            t(Lang::Zh, "Choose the folder in the window that opened…"),
            "请在弹出的窗口里选择文件夹…"
        );
        for &lang in &Lang::ALL[1..] {
            assert_ne!(t(lang, "Add a folder…"), "Add a folder…");
        }

        // Literal `$` inside dict entries (`$env:FLYX_KEY`) is preserved verbatim.
        let ps_key = "Set $env:FLYX_KEY to the server API key first.";
        for &lang in &Lang::ALL[1..] {
            let tr = t(lang, ps_key);
            assert!(tr.contains("$env:FLYX_KEY"), "missing literal $env in {lang:?}: {tr}");
            assert_ne!(tr.as_ref(), ps_key);
        }

        // Dict shadowing (`on` omitted in zh.js rules, present in dict for all 6).
        assert_eq!(t(Lang::Zh, "on"), "开");
        assert_eq!(t(Lang::De, "on"), "an");
        assert_eq!(t(Lang::Zh, "Delete the whole history?"), "删除全部历史记录？");
        assert_eq!(t(Lang::Zh, "from HF_ENDPOINT"), "来自 HF_ENDPOINT");
    }

    #[test]
    fn arrow_function_singular_plural_rules() {
        // d_ago, mo_ago, y_ago, files, messages, conversations_kept_browser_will
        assert_eq!(t(Lang::De, "1d ago"), "vor 1 Tag");
        assert_eq!(t(Lang::De, "5d ago"), "vor 5 Tagen");
        assert_eq!(t(Lang::Es, "1d ago"), "hace 1 día");
        assert_eq!(t(Lang::Es, "3d ago"), "hace 3 días");
        assert_eq!(t(Lang::De, "1mo ago"), "vor 1 Monat");
        assert_eq!(t(Lang::De, "2mo ago"), "vor 2 Monaten");
        assert_eq!(t(Lang::Es, "1mo ago"), "hace 1 mes");
        assert_eq!(t(Lang::Es, "4mo ago"), "hace 4 meses");
        assert_eq!(t(Lang::Fr, "1y ago"), "il y a 1 an");
        assert_eq!(t(Lang::Fr, "2y ago"), "il y a 2 ans");

        assert_eq!(t(Lang::De, "1 file"), "1 Datei");
        assert_eq!(t(Lang::De, "3 files"), "3 Dateien");
        assert_eq!(t(Lang::Es, "1 file"), "1 archivo");
        assert_eq!(t(Lang::Es, "2 files"), "2 archivos");
        assert_eq!(t(Lang::Fr, "1 file"), "1 fichier");
        assert_eq!(t(Lang::Fr, "7 files"), "7 fichiers");

        assert_eq!(t(Lang::De, "1 message"), "1 Nachricht");
        assert_eq!(t(Lang::De, "12 messages"), "12 Nachrichten");
        assert_eq!(t(Lang::Fr, "1 message"), "1 message");
        assert_eq!(t(Lang::Fr, "4 messages"), "4 messages");

        assert_eq!(
            t(Lang::De, "1 conversation kept in this browser will be deleted."),
            "Die in diesem Browser gespeicherte Unterhaltung wird gelöscht."
        );
        assert_eq!(
            t(Lang::De, "3 conversations kept in this browser will be deleted."),
            "Die 3 in diesem Browser gespeicherten Unterhaltungen werden gelöscht."
        );

        // Dual ternary + m[2]: files_removed_from_hugging
        assert_eq!(
            t(
                Lang::De,
                "1 file (4.2 GB) are removed from the Hugging Face cache, freeing their space."
            ),
            "1 Datei (4.2 GB) wird aus dem Hugging Face-Cache gelöscht und der Speicherplatz wird frei."
        );
        assert_eq!(
            t(
                Lang::De,
                "3 files (12.5 GB) are removed from the Hugging Face cache, freeing their space."
            ),
            "3 Dateien (12.5 GB) werden aus dem Hugging Face-Cache gelöscht und der Speicherplatz wird frei."
        );
        assert_eq!(
            t(
                Lang::Fr,
                "1 file (2.0 GB) are removed from the Hugging Face cache, freeing their space."
            ),
            "1 fichier (2.0 GB) est supprimé du cache Hugging Face, ce qui libère leur espace."
        );
        assert_eq!(
            t(
                Lang::Es,
                "2 files (8.0 GB) are removed from the Hugging Face cache, freeing their space."
            ),
            "Se eliminan 2 archivos (8.0 GB) de la caché de Hugging Face y se libera su espacio."
        );
    }

    #[test]
    fn arrow_function_gb_disk_all_three_variants() {
        let cases = [
            (Lang::Zh, "4.5 GB", "4.5 GB，自带 MTP", "4.5 GB，MTP 文件已下载"),
            (Lang::Es, "4.5 GB en disco", "4.5 GB en disco, MTP incluido", "4.5 GB en disco, archivo MTP descargado"),
            (Lang::Fr, "4.5 GB sur disque", "4.5 GB sur disque, MTP intégré", "4.5 GB sur disque, fichier MTP téléchargé"),
            (Lang::De, "4.5 GB", "4.5 GB, MTP enthalten", "4.5 GB, MTP-Datei heruntergeladen"),
            (Lang::Ja, "4.5 GB", "4.5 GB、MTP 内蔵", "4.5 GB、MTP ファイル取得済み"),
            (Lang::Ko, "4.5 GB", "4.5 GB, MTP 내장", "4.5 GB, MTP 파일 다운로드됨"),
        ];
        for (lang, plain, inside, downloaded) in cases {
            assert_eq!(t(lang, "4.5 GB on disk"), plain);
            assert_eq!(t(lang, "4.5 GB on disk, MTP inside"), inside);
            assert_eq!(t(lang, "4.5 GB on disk, MTP file fetched"), downloaded);
        }
    }

    #[test]
    fn arrow_function_file_alone_gb_against_with_and_without_reserve() {
        let no_res = "The file alone: 14.2 GB against 24.0 GiB of GPU memory for a model. Its context, drafter and projector need more, its embedding can stay in host memory; the engine sizes them as it loads.";
        let with_res = "The file alone: 14.2 GB against 22.5 GiB of GPU memory for a model (after a 1.5 GiB reserve). Its context, drafter and projector need more, its embedding can stay in host memory; the engine sizes them as it loads.";

        assert_eq!(
            t(Lang::Zh, no_res),
            "仅按文件计：14.2 GB，对比模型可用的 24.0 GiB 显存。上下文、草稿器和投影器还需更多空间，嵌入层可留在主机内存；引擎加载时会自行分配。"
        );
        assert_eq!(
            t(Lang::Zh, with_res),
            "仅按文件计：14.2 GB，对比模型可用的 22.5 GiB 显存（已扣除 1.5 GiB 预留）。上下文、草稿器和投影器还需更多空间，嵌入层可留在主机内存；引擎加载时会自行分配。"
        );
        assert_eq!(
            t(Lang::De, no_res),
            "Nur die Datei: 14.2 GB gegenüber 24.0 GiB GPU-Speicher für ein Modell. Kontext, Drafter und Projektor brauchen mehr, die Einbettung kann im Hostspeicher bleiben; die Engine bemisst sie beim Laden."
        );
        assert_eq!(
            t(Lang::De, with_res),
            "Nur die Datei: 14.2 GB gegenüber 22.5 GiB GPU-Speicher für ein Modell (nach 1.5 GiB Reserve). Kontext, Drafter und Projektor brauchen mehr, die Einbettung kann im Hostspeicher bleiben; die Engine bemisst sie beim Laden."
        );
        for &lang in &Lang::ALL[1..] {
            let a = t(lang, no_res);
            let b = t(lang, with_res);
            assert_ne!(a.as_ref(), no_res);
            assert_ne!(b.as_ref(), with_res);
            assert!(a.contains("14.2") && a.contains("24.0"));
            assert!(b.contains("14.2") && b.contains("22.5") && b.contains("1.5"));
            assert!(!a.contains("$1") && !b.contains("$3"));
        }
    }

    #[test]
    fn lazy_quantifiers_captures_and_rule_ordering() {
        // #35 up_2 lazy .*? stops at first ` · up `
        assert_eq!(
            t(Lang::De, "v1 · up 2h · up 3m"),
            "v1 · läuft seit 2h · up 3m"
        );
        // Leading whitespace is trimmed before rule matching, so " · up 5m" normalizes to
        // "· up 5m" (does not match `^(.*?) · up (.+)$`). Verify lazy empty `.*?` directly
        // via PikeVM on rule #35 as well.
        assert_eq!(t(Lang::De, " · up 5m"), " · up 5m");
        if let RuleMatcher::Nfa { start, len, .. } = RULE_MATCHERS[35] {
            let saves = pikevm_match(start, len, " · up 5m").expect("lazy empty prefix matches");
            assert_eq!((saves[0], saves[1]), (0, 0));
            assert_eq!(&" · up 5m"[saves[2]..saves[3]], "5m");
        } else {
            panic!("expected NFA matcher for rule #35 up_2");
        }

        // #20 download_first, #90 by_other_apps_free, #91 freed alternations (?:GB|MB)
        assert_eq!(t(Lang::De, "4.2 GB to download first"), "4.2 GB zuerst herunterzuladen");
        assert_eq!(t(Lang::De, "512 MB to download first"), "512 MB zuerst herunterzuladen");
        assert_eq!(t(Lang::De, "1.2 GB by other apps · 22.8 GB free"), "1.2 GB durch andere Apps · 22.8 GB frei");
        assert_eq!(t(Lang::De, "+512 MB freed"), "+512 MB freigegeben");

        // Exact-string rules (zero-capture fast path)
        assert_eq!(t(Lang::De, "Use NVFP4 weights."), "Verwende NVFP4-Gewichte.");
        assert_eq!(t(Lang::Zh, "Use NVFP4 weights."), "请改用 NVFP4 权重。");

        // #124 and #125 lazy .+?
        assert_eq!(
            t(
                Lang::De,
                "org/repo:sub: not on the Hub (a typo, or a private repository: set HF_TOKEN)"
            ),
            "org/repo:sub: nicht auf dem Hub (ein Tippfehler, oder ein privates Repository: setze HF_TOKEN)"
        );
        assert_eq!(
            t(
                Lang::De,
                "org/repo: not on the Hub, or gated or private: check the name; for a gated model accept its terms on huggingface.co, then set HF_TOKEN or run `hf auth login`"
            ),
            "org/repo: nicht auf dem Hub, oder zugangsbeschränkt oder privat: prüfe den Namen; für ein zugangsbeschränktes Modell akzeptiere seine Bedingungen auf huggingface.co und setze dann HF_TOKEN oder führe `hf auth login` aus"
        );

        // #75 four captures ($1..$4) + escaped \/
        assert_eq!(
            t(
                Lang::De,
                "Loading needs at least 18.5 GB (14.0 GB weights + 3.0 GB session + 1.5 GB runtime/reserve)."
            ),
            "Das Laden benötigt mindestens 18.5 GB (14.0 GB Gewichte + 3.0 GB Sitzung + 1.5 GB Runtime/Reserve)."
        );

        // #3 failed_load_reverted must beat #4 failed_load
        assert_eq!(
            t(Lang::De, "Failed to load foo; reverted to bar"),
            "foo konnte nicht geladen werden; zurück zu bar"
        );
        assert_eq!(
            t(Lang::De, "Failed to load foo"),
            "foo konnte nicht geladen werden"
        );

        // #9 counted quantifier {1,2} and {2}
        assert_eq!(t(Lang::De, "at 9:05:12"), "um 9:05:12");
        assert_eq!(t(Lang::De, "at 14:30:00"), "um 14:30:00");
        assert_eq!(t(Lang::De, "at 123:00:00"), "at 123:00:00");

        // #63 non-capturing alternation
        assert_eq!(
            t(Lang::De, "1 request is running or waiting: it is stopped."),
            "1 laufende oder wartende Anfrage(n) werden abgebrochen."
        );
        assert_eq!(
            t(Lang::De, "4 requests are running or waiting: they are stopped."),
            "4 laufende oder wartende Anfrage(n) werden abgebrochen."
        );

        // #70 \S+
        assert_eq!(
            t(
                Lang::De,
                "Beside --drafter dflash2, prefill passes stay 64 rows: shorter ones could make its tokens differ from plain decoding's."
            ),
            "Neben --drafter dflash2 bleiben Prefill-Durchgänge bei 64 Zeilen: kürzere könnten seine Tokens von denen der normalen Dekodierung abweichen lassen."
        );

        // #131 reading_which_drafter
        assert_eq!(
            t(Lang::De, "Reading which drafter dflash.gguf is ..."),
            "Lese, welcher Drafter dflash.gguf ist ..."
        );
        for &lang in &Lang::ALL[1..] {
            let tr = t(lang, "Reading which drafter dflash.gguf is ...");
            assert!(tr.contains("dflash.gguf"), "missing filename for {lang:?}: {tr}");
            assert_ne!(tr.as_ref(), "Reading which drafter dflash.gguf is ...");
        }
    }

    #[test]
    fn t_err_multi_sentence_and_cjk_space_collapse() {
        assert_eq!(t_err(Lang::Zh, ""), "");
        assert_eq!(
            t_err(Lang::Zh, "D:\\x y: no such folder or file on this machine"),
            "D:\\x y：本机没有这个文件夹或文件"
        );

        let err = "Not enough VRAM: 12.0 / 24.0 GB used by other apps. Close other apps to free at least 4.5 GB VRAM, or use a smaller quantization.";
        let zh = t_err(Lang::Zh, err);
        assert!(!zh.contains("。 "));
        assert!(zh.contains("12.0") && zh.contains("24.0") && zh.contains("4.5"));

        let ja = t_err(Lang::Ja, err);
        assert!(!ja.contains("。 "));
        assert!(ja.contains("12.0") && ja.contains("4.5"));

        // Latin languages keep the space between sentences.
        let de = t_err(Lang::De, err);
        assert_eq!(
            de,
            "Nicht genug VRAM: 12.0 / 24.0 GB von anderen Programmen belegt. Schließe andere Programme, um mindestens 4.5 GB VRAM freizugeben, oder verwende eine kleinere Quantisierung."
        );

        // CJK ！ and ？ space collapsing too.
        assert_eq!(collapse_cjk_punct_space("失败！ 请重试？ 好的。 完成"), "失败！请重试？好的。完成");
    }

    #[test]
    fn tx_tx_plain_and_para() {
        let html_key = "<code>messages</code>, <code>tools</code> (<code>strict: false</code> lets a tool's arguments be any object), <code>tool_choice</code> (<code>auto</code>, <code>required</code>, <code>none</code>, or a named function), <code>parallel_tool_calls</code>";
        let de_html = tx(Lang::De, html_key);
        assert!(de_html.contains("<code>messages</code>"));
        assert!(de_html.contains("erlaubt beliebige Objekte"));
        assert!(matches!(de_html, Cow::Borrowed(_)));

        // Whitespace normalization in tx does not re-attach outer spaces.
        assert_eq!(tx(Lang::De, "  Empty while no model is loaded.  "), "Leer, solange kein Modell geladen ist.");
        assert_eq!(tx(Lang::En, "Empty while no model is loaded."), "Empty while no model is loaded.");

        // tx_plain strips inline HTML tags cleanly.
        let plain = tx_plain(Lang::De, html_key);
        assert!(!plain.contains("<code>") && !plain.contains("</code>"));
        assert!(plain.contains("messages, tools"));

        // All 6 named paragraphs exist in English and all 6 locales.
        for key in [
            "sessions1",
            "sessionsCompact",
            "sessionsDisk",
            "sessions2",
            "sessionsInspect",
            "more",
        ] {
            let en = para(Lang::En, key);
            assert!(!en.is_empty(), "empty English para for {key}");
            for &lang in &Lang::ALL[1..] {
                let loc = para(lang, key);
                assert!(!loc.is_empty(), "empty para for {lang:?}/{key}");
                assert_ne!(loc, en, "untranslated para for {lang:?}/{key}");
            }
        }
        assert_eq!(para(Lang::En, "unknown_key"), "");
        assert_eq!(para(Lang::Zh, "unknown_key"), "");
    }
}
