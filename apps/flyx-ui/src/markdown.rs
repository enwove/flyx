// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Markdown and `<think>` block and inline parser.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Heading {
        level: u8,
        runs: Vec<InlineRun>,
    },
    Paragraph(Vec<InlineRun>),
    /// `depth` counts the list items this one stands inside.
    BulletItem {
        depth: usize,
        runs: Vec<InlineRun>,
    },
    OrderedItem {
        depth: usize,
        number: u32,
        runs: Vec<InlineRun>,
    },
    BlockQuote(Vec<InlineRun>),
    CodeBlock {
        id: usize,
        lang: Option<String>,
        code: String,
        closed: bool,
    },
    Rule,
    Table {
        /// Per column; a row may hold more cells than this.
        align: Vec<ColumnAlign>,
        headers: Vec<Vec<InlineRun>>,
        rows: Vec<Vec<Vec<InlineRun>>>,
    },
    Think {
        content: String,
        char_count: usize,
        complete: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnAlign {
    #[default]
    Start,
    Center,
    End,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineRun {
    Text(String),
    Bold(String),
    Italic(String),
    Code(String),
    Strike(String),
    Link { label: String, url: String },
    LineBreak,
}

/// Parses an assistant message combining optional structured `reasoning_content`
/// and fallback inline `<think>...</think>` regions outside fenced code blocks.
pub fn parse_assistant_message(
    content: &str,
    reasoning_content: Option<&str>,
    is_streaming: bool,
) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut code_id = 0usize;

    if let Some(rc) = reasoning_content
        && !rc.is_empty()
    {
        blocks.push(Block::Think {
            char_count: rc.chars().count(),
            content: rc.to_owned(),
            complete: !is_streaming || !content.is_empty(),
        });
    }

    let normalized = normalize_newlines(content);
    let segments = split_think_segments(&normalized);
    for seg in segments {
        match seg {
            Segment::Think { text, closed } => {
                if !text.is_empty() || !closed {
                    let trimmed = text.trim_matches('\n').to_owned();
                    let char_count = trimmed.chars().count();
                    blocks.push(Block::Think {
                        content: trimmed,
                        char_count,
                        complete: closed || !is_streaming,
                    });
                }
            }
            Segment::Markdown(md) => {
                parse_markdown_into(&md, &mut blocks, &mut code_id);
            }
        }
    }

    blocks
}

/// Parses Markdown text into blocks (including fallback `<think>` handling if present).
pub fn parse_markdown(src: &str) -> Vec<Block> {
    let normalized = normalize_newlines(src);
    let mut blocks = Vec::new();
    let mut code_id = 0usize;
    parse_markdown_into(&normalized, &mut blocks, &mut code_id);
    blocks
}

fn normalize_newlines(src: &str) -> String {
    if src.contains('\r') {
        src.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        src.to_owned()
    }
}

enum Segment {
    Markdown(String),
    Think { text: String, closed: bool },
}

/// Finds `<think>` in `line` outside inline backtick code spans (e.g. ``Use `<think>` tags``).
fn find_think_open_outside_code(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'`' {
            let mut ticks = 0usize;
            while i + ticks < len && bytes[i + ticks] == b'`' {
                ticks += 1;
            }
            let after_open = i + ticks;
            let mut j = after_open;
            let mut closed = None;
            while j < len {
                if bytes[j] == b'`' {
                    let mut run = 0usize;
                    while j + run < len && bytes[j + run] == b'`' {
                        run += 1;
                    }
                    if run == ticks {
                        closed = Some(j + run);
                        break;
                    }
                    j += run;
                } else {
                    j += 1;
                }
            }
            if let Some(end) = closed {
                i = end;
            } else {
                i = after_open;
            }
            continue;
        }
        if line[i..].starts_with("<think>") {
            return Some(i);
        }
        let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }
    None
}

/// Splits `<think>...</think>` outside fenced code blocks and inline backtick code spans
/// so `<think>` inside `` ```xml ... ``` `` or `` `<think>` `` is never stripped.
fn split_think_segments(src: &str) -> Vec<Segment> {
    if !src.contains("<think>") {
        return vec![Segment::Markdown(src.to_owned())];
    }
    let mut out = Vec::new();
    let mut md_buf = String::new();
    let mut think_buf = String::new();
    let mut in_fence = false;
    let mut in_think = false;

    for chunk in src.split_inclusive('\n') {
        let line_no_nl = chunk.strip_suffix('\n').unwrap_or(chunk);
        if !in_think {
            let trimmed_start = line_no_nl.trim_start();
            if trimmed_start.starts_with("```") {
                in_fence = !in_fence;
                md_buf.push_str(chunk);
                continue;
            }
        }

        if in_fence {
            md_buf.push_str(chunk);
            continue;
        }

        let mut rest = chunk;
        while !rest.is_empty() {
            if !in_think {
                if let Some(pos) = find_think_open_outside_code(rest) {
                    md_buf.push_str(&rest[..pos]);
                    if !md_buf.is_empty() {
                        out.push(Segment::Markdown(std::mem::take(&mut md_buf)));
                    }
                    rest = &rest[pos + "<think>".len()..];
                    in_think = true;
                } else {
                    md_buf.push_str(rest);
                    break;
                }
            } else if let Some(pos) = rest.find("</think>") {
                think_buf.push_str(&rest[..pos]);
                out.push(Segment::Think {
                    text: std::mem::take(&mut think_buf),
                    closed: true,
                });
                rest = &rest[pos + "</think>".len()..];
                in_think = false;
            } else {
                think_buf.push_str(rest);
                break;
            }
        }
    }

    if in_think {
        out.push(Segment::Think {
            text: think_buf,
            closed: false,
        });
    } else if !md_buf.is_empty() {
        out.push(Segment::Markdown(md_buf));
    }
    out
}

fn parse_markdown_into(src: &str, out: &mut Vec<Block>, code_id: &mut usize) {
    let lines: Vec<&str> = src.split('\n').collect();
    let mut i = 0;
    // The indents of the open list's levels, outermost first.
    let mut list_indents: Vec<usize> = Vec::new();

    while i < lines.len() {
        let line = lines[i];

        // Blank line
        if line.trim().is_empty() {
            i += 1;
            continue;
        }
        if !line.starts_with([' ', '\t'])
            && parse_bullet_line(line).is_none()
            && parse_ordered_line(line).is_none()
        {
            list_indents.clear();
        }

        // Fenced code block
        if let Some(lang) = parse_fence_open(line) {
            let id = *code_id;
            *code_id += 1;
            i += 1;
            let indent = indent_of(line);
            let mut code_lines = Vec::new();
            let mut closed = false;
            while i < lines.len() {
                if is_fence_close(lines[i]) {
                    closed = true;
                    i += 1;
                    break;
                }
                code_lines.push(strip_indent(lines[i], indent));
                i += 1;
            }
            out.push(Block::CodeBlock {
                id,
                lang,
                code: code_lines.join("\n"),
                closed,
            });
            continue;
        }

        // Heading (# to ######)
        if let Some((level, rest)) = parse_heading(line) {
            out.push(Block::Heading {
                level,
                runs: parse_inlines(rest),
            });
            i += 1;
            continue;
        }

        // Horizontal rule
        if is_horizontal_rule(line) {
            out.push(Block::Rule);
            i += 1;
            continue;
        }

        // Blockquote
        if let Some(first_quote) = parse_blockquote_line(line) {
            let mut runs = parse_inlines(first_quote);
            i += 1;
            while i < lines.len() {
                if let Some(q) = parse_blockquote_line(lines[i]) {
                    runs.push(InlineRun::LineBreak);
                    runs.extend(parse_inlines(q));
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(Block::BlockQuote(runs));
            continue;
        }

        // Unordered list item
        if let Some(first) = parse_bullet_line(line) {
            let mut text = first.to_owned();
            i += 1;
            while i < lines.len() && is_list_continuation(lines[i]) {
                text.push(' ');
                text.push_str(lines[i].trim());
                i += 1;
            }
            out.push(Block::BulletItem {
                depth: list_depth(&mut list_indents, indent_of(line)),
                runs: parse_inlines(&text),
            });
            continue;
        }

        // Ordered list item
        if let Some((num, first)) = parse_ordered_line(line) {
            let mut text = first.to_owned();
            i += 1;
            while i < lines.len() && is_list_continuation(lines[i]) {
                text.push(' ');
                text.push_str(lines[i].trim());
                i += 1;
            }
            out.push(Block::OrderedItem {
                depth: list_depth(&mut list_indents, indent_of(line)),
                number: num,
                runs: parse_inlines(&text),
            });
            continue;
        }

        // Pipe table (header + separator)
        if i + 1 < lines.len() && is_table_row(line) && is_table_separator(lines[i + 1]) {
            let headers = split_table_cells(line)
                .into_iter()
                .map(parse_inlines)
                .collect();
            let align = split_table_cells(lines[i + 1])
                .into_iter()
                .map(parse_column_align)
                .collect();
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() && is_table_row(lines[i]) {
                rows.push(
                    split_table_cells(lines[i])
                        .into_iter()
                        .map(parse_inlines)
                        .collect(),
                );
                i += 1;
            }
            out.push(Block::Table {
                align,
                headers,
                rows,
            });
            continue;
        }

        // Paragraph (consume until blank or block opener)
        let mut runs = parse_inlines(line);
        i += 1;
        while i < lines.len() {
            let next = lines[i];
            if next.trim().is_empty()
                || parse_fence_open(next).is_some()
                || parse_heading(next).is_some()
                || is_horizontal_rule(next)
                || parse_blockquote_line(next).is_some()
                || parse_bullet_line(next).is_some()
                || parse_ordered_line(next).is_some()
                || (i + 1 < lines.len() && is_table_row(next) && is_table_separator(lines[i + 1]))
            {
                break;
            }
            runs.push(InlineRun::LineBreak);
            runs.extend(parse_inlines(next));
            i += 1;
        }
        out.push(Block::Paragraph(runs));
    }
}

fn indent_of(line: &str) -> usize {
    line.chars()
        .take_while(|c| matches!(c, ' ' | '\t'))
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

/// Drops up to `indent` leading spaces, those of the list item a fence stands in.
fn strip_indent(line: &str, indent: usize) -> &str {
    let spaces = line.bytes().take(indent).take_while(|b| *b == b' ').count();
    &line[spaces..]
}

/// Moves `indents` to the level of an item indented by `indent` and returns its depth.
fn list_depth(indents: &mut Vec<usize>, indent: usize) -> usize {
    while indents.last().is_some_and(|&open| open > indent) {
        indents.pop();
    }
    if indents.last() != Some(&indent) {
        indents.push(indent);
    }
    indents.len() - 1
}

fn parse_column_align(cell: &str) -> ColumnAlign {
    match (cell.starts_with(':'), cell.ends_with(':')) {
        (true, true) => ColumnAlign::Center,
        (false, true) => ColumnAlign::End,
        _ => ColumnAlign::Start,
    }
}

fn parse_fence_open(line: &str) -> Option<Option<String>> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("```")?;
    let lang = rest.split_whitespace().next().unwrap_or("").trim();
    if lang.is_empty() {
        Some(None)
    } else {
        Some(Some(lang.to_owned()))
    }
}

fn is_fence_close(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("```") && trimmed.chars().all(|c| c == '`')
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let bytes = line.as_bytes();
    let mut hashes = 0usize;
    while hashes < bytes.len() && hashes < 6 && bytes[hashes] == b'#' {
        hashes += 1;
    }
    if hashes == 0 || hashes >= bytes.len() || !bytes[hashes].is_ascii_whitespace() {
        return None;
    }
    let rest = line[hashes..].trim_start();
    Some((hashes as u8, rest))
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.len() < 3 {
        return false;
    }
    let mut kind: Option<char> = None;
    let mut count = 0usize;
    for c in trimmed.chars() {
        if c == ' ' || c == '\t' {
            continue;
        }
        if matches!(c, '-' | '*' | '_') {
            match kind {
                None => {
                    kind = Some(c);
                    count += 1;
                }
                Some(k) if k == c => count += 1,
                _ => return false,
            }
        } else {
            return false;
        }
    }
    count >= 3
}

fn parse_blockquote_line(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

fn parse_bullet_line(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let first = trimmed.as_bytes().first().copied()?;
    if matches!(first, b'-' | b'*' | b'+') {
        let rest = &trimmed[1..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            return Some(rest.trim_start());
        }
    }
    None
}

fn parse_ordered_line(line: &str) -> Option<(u32, &str)> {
    let trimmed = line.trim_start();
    let bytes = trimmed.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == 0 || idx + 1 >= bytes.len() {
        return None;
    }
    if !matches!(bytes[idx], b'.' | b')') || !matches!(bytes[idx + 1], b' ' | b'\t') {
        return None;
    }
    let number = trimmed[..idx].parse::<u32>().ok()?;
    Some((number, trimmed[idx + 1..].trim_start()))
}

fn is_list_continuation(line: &str) -> bool {
    if !line.starts_with("  ") {
        return false;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    parse_bullet_line(line).is_none()
        && parse_ordered_line(line).is_none()
        && parse_fence_open(line).is_none()
        && parse_blockquote_line(line).is_none()
}

fn is_table_row(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 3 && trimmed.starts_with('|') && trimmed.ends_with('|')
}

fn is_table_separator(line: &str) -> bool {
    let trimmed = line.trim();
    is_table_row(trimmed)
        && trimmed.contains('-')
        && trimmed
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

fn split_table_cells(line: &str) -> Vec<&str> {
    let trimmed = line.trim();
    let inner = trimmed
        .strip_prefix('|')
        .unwrap_or(trimmed)
        .strip_suffix('|')
        .unwrap_or(trimmed);
    inner.split('|').map(str::trim).collect()
}

/// Parses inline Markdown constructs: `` `code` ``, `**bold**`, `~~strike~~`,
/// `*italic*`, and `[label](https://...)`.
pub fn parse_inlines(text: &str) -> Vec<InlineRun> {
    let mut runs: Vec<InlineRun> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut plain_start = 0usize;

    let flush_plain = |runs: &mut Vec<InlineRun>, start: usize, end: usize| {
        if start < end {
            push_text(runs, &text[start..end]);
        }
    };

    while i < len {
        // 1. Inline code: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = text[i + 1..].find('`')
            && rel_end > 0
        {
            flush_plain(&mut runs, plain_start, i);
            let inner = &text[i + 1..i + 1 + rel_end];
            runs.push(InlineRun::Code(inner.to_owned()));
            i = i + 1 + rel_end + 1;
            plain_start = i;
            continue;
        }

        // 2. Bold: ***...*** (bold italic, shown bold) and **...**
        if text[i..].starts_with("***")
            && let Some(rel_end) = text[i + 3..].find("***")
            && rel_end > 0
            && !text[i + 3..i + 3 + rel_end].contains('*')
        {
            flush_plain(&mut runs, plain_start, i);
            runs.push(InlineRun::Bold(text[i + 3..i + 3 + rel_end].to_owned()));
            i = i + 3 + rel_end + 3;
            plain_start = i;
            continue;
        }
        if i + 2 < len
            && bytes[i] == b'*'
            && bytes[i + 1] == b'*'
            && let Some(rel_end) = text[i + 2..].find("**")
            && rel_end > 0
            && !text[i + 2..i + 2 + rel_end].contains('*')
        {
            flush_plain(&mut runs, plain_start, i);
            // Code and links keep their own look inside bold text.
            runs.extend(
                parse_inlines(&text[i + 2..i + 2 + rel_end])
                    .into_iter()
                    .map(|run| match run {
                        InlineRun::Text(s) => InlineRun::Bold(s),
                        other => other,
                    }),
            );
            i = i + 2 + rel_end + 2;
            plain_start = i;
            continue;
        }

        // 3. Strikethrough: ~~...~~
        if i + 2 < len
            && bytes[i] == b'~'
            && bytes[i + 1] == b'~'
            && let Some(rel_end) = text[i + 2..].find("~~")
            && rel_end > 0
        {
            flush_plain(&mut runs, plain_start, i);
            runs.push(InlineRun::Strike(text[i + 2..i + 2 + rel_end].to_owned()));
            i = i + 2 + rel_end + 2;
            plain_start = i;
            continue;
        }

        // 4. Italic: *...* with ASCII word-boundary guard
        if bytes[i] == b'*' && (i + 1 >= len || bytes[i + 1] != b'*') {
            let prev_ok = i == 0 || (!is_ascii_word(bytes[i - 1]) && bytes[i - 1] != b'*');
            if prev_ok && let Some(rel_end) = text[i + 1..].find('*') && rel_end > 0 {
                let close = i + 1 + rel_end;
                let next_ok = close + 1 >= len || !is_ascii_word(bytes[close + 1]);
                let inner = &text[i + 1..close];
                if next_ok && !inner.starts_with(' ') && !inner.ends_with(' ') {
                    flush_plain(&mut runs, plain_start, i);
                    runs.push(InlineRun::Italic(inner.to_owned()));
                    i = close + 1;
                    plain_start = i;
                    continue;
                }
            }
        }

        // 5. Link: [label](http://... | https://...)
        if bytes[i] == b'['
            && let Some((label, url, next_i)) = parse_link(text, i)
        {
            flush_plain(&mut runs, plain_start, i);
            runs.push(InlineRun::Link {
                label: label.to_owned(),
                url: url.to_owned(),
            });
            i = next_i;
            plain_start = i;
            continue;
        }

        // Advance one UTF-8 char
        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    flush_plain(&mut runs, plain_start, len);
    runs
}

fn parse_link(text: &str, start: usize) -> Option<(&str, &str, usize)> {
    let rest = &text[start + 1..];
    let close_bracket = rest.find(']')?;
    if close_bracket == 0 {
        return None;
    }
    let after_bracket = &rest[close_bracket + 1..];
    let url_part = after_bracket.strip_prefix('(')?;
    let close_paren = url_part.find(')')?;
    let label = &rest[..close_bracket];
    let url = &url_part[..close_paren];
    let valid_scheme = url.starts_with("http://") || url.starts_with("https://");
    if !valid_scheme || url.chars().any(char::is_whitespace) {
        return None;
    }
    let next_i = start + 1 + close_bracket + 2 + close_paren + 1;
    Some((label, url, next_i))
}

fn is_ascii_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn push_text(runs: &mut Vec<InlineRun>, s: &str) {
    if let Some(InlineRun::Text(last)) = runs.last_mut() {
        last.push_str(s);
    } else {
        runs.push(InlineRun::Text(s.to_owned()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_blocks_and_inlines() {
        let md = "\
# Title

Hello **bold**, ***both***, *italic*, ~~old~~, `**code**`, and [docs](https://example.com/a).

---

> quoted line 1
> quoted line 2

- bullet one
  continued
- bullet two

1. first
2. second

| Col A | Col B |
| --- | --- |
| 1 | `x` |

```rust
fn main() {
    println!(\"<think>not stripped</think>\");
}
```
";
        let blocks = parse_assistant_message(md, None, false);
        assert!(matches!(blocks[0], Block::Heading { level: 1, .. }));
        assert!(matches!(blocks[1], Block::Paragraph(_)));
        if let Block::Paragraph(ref runs) = blocks[1] {
            assert!(runs.contains(&InlineRun::Bold("bold".into())));
            assert!(runs.contains(&InlineRun::Bold("both".into())));
            assert!(runs.contains(&InlineRun::Italic("italic".into())));
            assert!(runs.contains(&InlineRun::Strike("old".into())));
            assert!(runs.contains(&InlineRun::Code("**code**".into())));
            assert!(runs.contains(&InlineRun::Link {
                label: "docs".into(),
                url: "https://example.com/a".into(),
            }));
        }
        assert!(blocks.contains(&Block::Rule));
        assert!(blocks.iter().any(|b| matches!(b, Block::BlockQuote(_))));
        assert!(blocks.iter().any(|b| matches!(b, Block::BulletItem { .. })));
        assert!(blocks.iter().any(|b| matches!(b, Block::OrderedItem { number: 2, .. })));
        assert!(blocks.iter().any(|b| matches!(b, Block::Table { .. })));
        let code = blocks
            .iter()
            .find_map(|b| match b {
                Block::CodeBlock { lang, code, closed, .. } => Some((lang, code, closed)),
                _ => None,
            })
            .unwrap();
        assert_eq!(code.0.as_deref(), Some("rust"));
        assert!(code.1.contains("<think>not stripped</think>"));
        assert!(*code.2);
    }

    #[test]
    fn keeps_list_nesting_column_alignment_and_code_in_bold() {
        let md = "\
- outer
    1. inner
       ```sh
       ls
         -l
       ```
- outer again

| a | b | c |
| --- | :-: | --: |
| 1 | 2 | 3 |

###### **see `x`**
";
        let blocks = parse_markdown(md);
        assert!(matches!(blocks[0], Block::BulletItem { depth: 0, .. }));
        assert!(matches!(blocks[1], Block::OrderedItem { depth: 1, number: 1, .. }));
        assert!(matches!(&blocks[2], Block::CodeBlock { code, .. } if code == "ls\n  -l"));
        assert!(matches!(blocks[3], Block::BulletItem { depth: 0, .. }));
        assert!(matches!(
            &blocks[4],
            Block::Table { align, .. }
                if align == &[ColumnAlign::Start, ColumnAlign::Center, ColumnAlign::End]
        ));
        assert!(matches!(
            &blocks[5],
            Block::Heading { level: 6, runs }
                if runs == &[InlineRun::Bold("see ".into()), InlineRun::Code("x".into())]
        ));
    }

    #[test]
    fn parses_reasoning_and_streaming_think_tags() {
        let blocks = parse_assistant_message("Answer here.", Some("Step 1"), true);
        assert!(matches!(
            &blocks[0],
            Block::Think {
                content,
                char_count: 6,
                complete: true
            } if content == "Step 1"
        ));

        let streaming = parse_assistant_message("<think>still reasoning", None, true);
        assert!(matches!(
            &streaming[0],
            Block::Think {
                content,
                complete: false,
                ..
            } if content == "still reasoning"
        ));
    }

    #[test]
    fn rejects_non_http_links_and_preserves_word_asterisks() {
        let runs = parse_inlines("foo_bar*baz*qux [bad](javascript:alert(1))");
        assert_eq!(
            runs,
            vec![InlineRun::Text("foo_bar*baz*qux [bad](javascript:alert(1))".into())]
        );
    }

    #[test]
    fn ignores_think_tags_inside_inline_code_spans() {
        let blocks = parse_assistant_message("Use `<think>` tags or ``<think>`` safely.", None, false);
        assert!(
            !blocks.iter().any(|b| matches!(b, Block::Think { .. })),
            "inline code `<think>` must not create a Think block: {blocks:?}"
        );
        assert_eq!(blocks.len(), 1);
        if let Block::Paragraph(ref runs) = blocks[0] {
            assert!(runs.contains(&InlineRun::Code("<think>".into())));
        } else {
            panic!("expected paragraph block");
        }
    }
}
