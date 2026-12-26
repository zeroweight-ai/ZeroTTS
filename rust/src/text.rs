//! Splitting long text into utterances the model can speak. A port of
//! `zerotts/chunking.py`; the fixtures in `tests/` hold the two together.

pub use crate::text_norm::normalize_vi_text;

const CHARS_PER_SEC: f64 = 15.0;

/// Characters that already end or pause a clause, so a line break after one
/// needs no added full stop.
const EXISTING_PUNCT: &str = ".!?…,;:—–-\"')]}";

/// Whitespace as Python's `str` defines it: Unicode's, plus the four ASCII
/// separators.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn trim(s: &str) -> &str {
    s.trim_matches(is_space)
}

fn len(s: &str) -> usize {
    s.chars().count()
}

/// Rewrites punctuation that exists only on paper into breaks the model voices:
/// `;` becomes `,`, and a line break becomes a full stop unless the line already
/// ends in punctuation.
pub fn normalize_punctuation(text: &str) -> String {
    let chars: Vec<char> = text
        .chars()
        .map(|c| if c == ';' { ',' } else { c })
        .collect();
    let blank = |c: char| c == ' ' || c == '\t';
    let newline_at = |i: usize| match chars.get(i) {
        Some('\n') => 1,
        Some('\r') if chars.get(i + 1) == Some(&'\n') => 2,
        _ => 0,
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        // One optional character, blanks, then a run of line breaks.
        let has_prev = chars[i] != '\n';
        let mut j = i + has_prev as usize;
        while j < chars.len() && blank(chars[j]) {
            j += 1;
        }
        let mut end = None;
        while newline_at(j) > 0 {
            j += newline_at(j);
            while j < chars.len() && blank(chars[j]) {
                j += 1;
            }
            end = Some(j);
        }
        match end {
            Some(end) => {
                if has_prev {
                    out.push(chars[i]);
                    out.push_str(if EXISTING_PUNCT.contains(chars[i]) {
                        " "
                    } else {
                        ". "
                    });
                }
                i = end;
            }
            None => {
                out.push(chars[i]);
                i += 1;
            }
        }
    }
    trim(&out).to_string()
}

/// Splits after any of `marks` that is followed by whitespace, dropping the
/// whitespace and any empty piece.
fn split_after<'a>(text: &'a str, marks: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev = None;
    for (i, c) in text.char_indices() {
        if is_space(c) && prev.is_some_and(|p| marks.contains(p)) {
            out.push(trim(&text[start..i]));
            start = i;
        }
        prev = Some(c);
    }
    out.push(trim(&text[start..]));
    out.retain(|s| !s.is_empty());
    out
}

/// A blank line always ends a sentence.
fn split_paragraphs(text: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    for line in text.split('\n') {
        if trim(line).is_empty() {
            out.push(String::new());
        } else {
            let last = out.last_mut().expect("never empty");
            if !last.is_empty() {
                last.push('\n');
            }
            last.push_str(line);
        }
    }
    out
}

/// Joins pieces with spaces, filling each chunk as far as `max_chars` allows.
fn pack(pieces: &[String], max_chars: usize) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut current_len = 0;
    for piece in pieces {
        let n = len(piece);
        match chunks.last_mut() {
            Some(chunk) if current_len + 1 + n <= max_chars => {
                chunk.push(' ');
                chunk.push_str(piece);
                current_len += 1 + n;
            }
            _ => {
                chunks.push(piece.clone());
                current_len = n;
            }
        }
    }
    chunks
}

fn split_by_chars(text: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(max_chars)
        .map(|c| c.iter().collect())
        .collect()
}

/// Breaks `text` until every piece fits: at commas, then words, then anywhere.
fn atomize(text: &str, max_chars: usize) -> Vec<String> {
    let text = trim(text);
    if text.is_empty() {
        return Vec::new();
    }
    if len(text) <= max_chars {
        return vec![text.to_string()];
    }
    let parts = split_after(text, ",");
    if parts.len() > 1 {
        return parts.iter().flat_map(|p| atomize(p, max_chars)).collect();
    }
    if text.contains(' ') {
        let words: Vec<String> = text
            .split(is_space)
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect();
        return pack(&words, max_chars)
            .into_iter()
            .flat_map(|p| {
                if len(&p) <= max_chars {
                    vec![p]
                } else {
                    split_by_chars(&p, max_chars)
                }
            })
            .collect();
    }
    split_by_chars(text, max_chars)
}

/// Splits text into chunks of roughly `max_chunk_sec` seconds of speech.
pub fn chunk_text(text: &str, max_chunk_sec: f64) -> Vec<String> {
    let max_chars = ((max_chunk_sec * CHARS_PER_SEC) as usize).max(1);
    let atoms: Vec<String> = split_paragraphs(text)
        .iter()
        .flat_map(|p| split_after(p, ".!?…"))
        .flat_map(|s| atomize(s, max_chars))
        .collect();
    pack(&atoms, max_chars)
}

/// Tidies one chunk: stray symbols inside it become comma pauses, and it ends in
/// `.`, `!` or `?`.
pub fn clean_segment_punctuation(text: &str) -> String {
    let text = trim(text);
    let core_end = text
        .char_indices()
        .rev()
        .find(|&(_, c)| is_word(c))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let (core, trailing) = text.split_at(core_end);
    let end = trailing
        .chars()
        .last()
        .filter(|c| ".!?".contains(*c))
        .unwrap_or('.');

    // Runs of commas, with any whitespace around them, collapse to ", ".
    let mut out = String::with_capacity(core.len());
    let mut spaces = String::new();
    let mut in_commas = false;
    for c in core.chars() {
        let c = if is_word(c) || is_space(c) || "-/.,:?@!\"'%".contains(c) {
            c
        } else {
            ','
        };
        if c == ',' {
            if !in_commas {
                out.push_str(", ");
            }
            in_commas = true;
            spaces.clear();
        } else if is_space(c) {
            if !in_commas {
                spaces.push(c);
            }
        } else {
            out.push_str(&spaces);
            spaces.clear();
            out.push(c);
            in_commas = false;
        }
    }
    out.push_str(&spaces);
    let core = out.trim_matches([' ', ',']);
    if core.is_empty() {
        String::new()
    } else {
        format!("{core}{end}")
    }
}

/// Long text to the segments to synthesize one by one.
pub fn segment(text: &str, max_chunk_sec: f64) -> Vec<String> {
    chunk_text(&normalize_punctuation(text), max_chunk_sec)
        .iter()
        .map(|s| clean_segment_punctuation(s))
        .filter(|s| !s.is_empty())
        .collect()
}
