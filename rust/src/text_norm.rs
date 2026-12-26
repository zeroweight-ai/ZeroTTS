//! Rewrites dates, times, numbers and acronyms as the Vietnamese words a speaker
//! would say. A port of `zerotts/text_norm/vi_normalizer.py`, which documents the
//! rules; the tests hold the two together.
//!
//! The rules and `data/abbreviations.txt` are adapted from soe-vinorm (MIT, see
//! `data/LICENSE.soe-vinorm`).

use crate::text::is_space;
use fancy_regex::{Captures, Regex, RegexBuilder};
use std::collections::HashMap;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

const UPPER: &str = "A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯẠ-Ỹ";
const LOWER: &str = "a-zàáâãèéêìíòóôõùúýăđĩũơưạ-ỹ";

/// Words after which `D/M` is a date rather than a fraction.
const DATE_CUES: &str = "ngày|mùng|mồng|hôm|sáng|trưa|chiều|tối|đêm|từ|đến|và|hoặc";

/// Words after which a roman numeral is a number rather than an acronym.
const ROMAN_CUES: [&str; 9] = [
    "quý",
    "thứ",
    "khóa",
    "kỳ",
    "đợt",
    "loại",
    "chương",
    "phần",
    "thế kỷ",
];

/// `\w` may only be used inside `[...]`: it is extended to what Python counts as a
/// word character, which includes "²" and "½".
fn regex(pattern: &str) -> Regex {
    RegexBuilder::new(&pattern.replace(r"\w", r"\w\p{N}"))
        // The default limit is for untrusted patterns; it would stop on long text.
        .backtrack_limit(usize::MAX)
        .build()
        .expect("valid pattern")
}

/// URLs and email addresses, which are left alone.
static PROTECTED: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        r"(?i)(?:(?:https?|ftp)://\S+",
        r"|www\.\S+",
        r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
        r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|vn|io|edu|gov|info|dev|ai)(?![\w])(?:/\S*)?)",
    ))
});

/// Every written form, most specific first. Each has its own group names.
static SCANNER: LazyLock<Regex> = LazyLock::new(|| {
    let forms = [
        // HH:MM:SS, HHhMMmSS
        r"(?<![\d:])(?P<t_h>[01]?\d|2[0-3])[:hg](?P<t_m>[0-5]?\d)[:mp](?P<t_s>[0-5]?\d)(?![\d:])",
        // DD/MM/YYYY
        r"(?<![\d/.\-])(?P<d_d>0?[1-9]|[12]\d|3[01])(?P<d_sep>[/.\-])(?P<d_m>0?[1-9]|1[0-2])(?P=d_sep)(?P<d_y>[12]\d{3})(?![\d/-])(?!\.\d)",
        // MM/YYYY
        r"(?<![\d/.\-])(?P<my_m>0?[1-9]|1[0-2])[/\-](?P<my_y>1\d{3}|20\d{2}|21\d{2})(?![\d/-])(?!\.\d)",
        // DD/MM after a cue word
        r"(?<![\w])(?P<dm_cue>(?i:DATE_CUES))(?P<dm_gap>\s+)(?P<dm_d>0?[1-9]|[12]\d|3[01])[/\-](?P<dm_m>0?[1-9]|1[0-2])(?![\d/-])(?!\.\d)",
        // HH:MM, HHhMM, HHh
        r"(?<![\d:])(?P<hm_h>[01]?\d|2[0-3]):(?P<hm_m>[0-5]\d)(?![\d:])",
        r"(?<![\d:])(?P<hg_h>[01]?\d|2[0-3])[hg](?P<hg_m>[0-5]\d)(?![\dhg])",
        r"(?<![\d:])(?P<h_h>[01]?\d|2[0-3])[hg](?![\w])",
        // Versions: v1.2, 1.2.3
        r"(?<![\w.])(?P<vp>[vV])(?P<v_num>\d+(?:\.\d+)+)(?![\w]|\.\d|,\d)",
        r"(?<![\w.,])(?P<v_bare>\d+(?:\.\d+){2,})(?![\w]|\.\d|,\d)",
        // Fractions
        r"(?<![\w/.,])(?P<f_a>\d+)\s*/\s*(?P<f_b>\d+)(?![\w/,])(?!\.\d)",
        // Degrees
        r"(?<![\w.,])(?P<deg_n>-?\d[\d.,]*)\s*°\s*(?P<deg_u>[CF])?(?![LOWER])",
        // Percentages
        r"(?<![\w.,])(?P<pct_num>[-+]?\d[\d.,]*?)\s*%(?![\w])",
        // Numbers and arithmetic
        r"(?<![\w.,])(?P<n_num>[-+]?\d[\d.,]*(?:\s*[*^+]\s*[-+]?\d[\d.,]*|\s+[-/]\s+[-+]?\d[\d.,]*|[*^]\s*[-+]?\d[\d.,]*)*)(?![.,]?\d)",
        // "TP. HCM": the dot belongs to the abbreviation
        r"(?<![\w.])(?P<pfx>TP|TX|TT|KP|[QPH])\.(?=\s+[UPPER])",
        // USD/VND, read well as written
        r"(?<![\w/])(?P<ap>[UPPER]{1,6}/[UPPER]{1,6})(?![\w/])",
        // Codes: AB-1234
        r"(?<![\w-])(?P<code_a>[UPPER]{1,4})-?(?P<code_n>\d{1,6})(?![\w-])",
        // Acronyms
        r"(?<![\w.])(?P<abbr>[UPPER][UPPER\d]+(?:\.[UPPER][UPPER\d]*)*)(?![LOWER\d])",
        r"(?P<at>@)",
    ];
    let pattern = forms.join("|");
    regex(
        &pattern
            .replace("DATE_CUES", DATE_CUES)
            .replace("UPPER", UPPER)
            .replace("LOWER", LOWER),
    )
});

/// Acronym to reading. When there are several, the first is used.
static ABBREVIATIONS: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    let mut table = HashMap::new();
    for line in include_str!("../data/abbreviations.txt").lines() {
        let line = line.trim();
        if let Some((abbr, readings)) = line.split_once(':')
            && !line.starts_with('#')
        {
            let first = readings.split(',').next().unwrap_or(readings);
            table.entry(abbr).or_insert(first);
        }
    }
    table
});

fn digit(c: char) -> String {
    let word = match c {
        '0' => "không",
        '1' => "một",
        '2' => "hai",
        '3' => "ba",
        '4' => "bốn",
        '5' => "năm",
        '6' => "sáu",
        '7' => "bảy",
        '8' => "tám",
        '9' => "chín",
        ',' => "phẩy",
        other => return other.to_string(),
    };
    word.to_string()
}

/// "2024" to "hai không hai bốn".
fn read_digits(digits: &str) -> String {
    let words: Vec<_> = digits.chars().filter(|&c| c != ' ').map(digit).collect();
    words.join(" ")
}

/// Up to three digits, without the scale word.
fn read_chunk(chunk: &[char]) -> String {
    let (&units, rest) = chunk.split_last().expect("chunks are not empty");
    let mut out = if units == '0' && !rest.is_empty() {
        String::new()
    } else {
        digit(units)
    };
    if let Some((&tens, rest)) = rest.split_last() {
        out = match tens {
            '1' => format!("mười {out}"),
            '0' if rest.is_empty() || out.is_empty() => out,
            '0' => format!("linh {out}"),
            _ => format!("{} mươi {out}", digit(tens)),
        };
        if let Some(&hundreds) = rest.last() {
            out = format!("{} trăm {out}", digit(hundreds));
        }
    }
    out.trim().to_string()
}

/// `None` when the number is too large to have a name.
fn read_integer(number: &str) -> Option<String> {
    const SCALES: [&str; 7] = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ", "tỷ tỷ"];
    let digits: Vec<char> = number.chars().collect();
    let mut parts = Vec::new();
    for (scale, chunk) in digits.rchunks(3).enumerate() {
        if chunk != ['0'; 3] {
            let words = format!("{} {}", read_chunk(chunk), SCALES.get(scale)?);
            parts.push(words.trim().to_string());
        }
    }
    parts.reverse();
    // 15 is "mười lăm", 21 "hai mươi mốt", 24 "hai mươi tư", 104 "một trăm linh tư".
    Some(
        parts
            .join(" ")
            .replace("mười năm", "mười lăm")
            .replace("mươi năm", "mươi lăm")
            .replace("mươi bốn", "mươi tư")
            .replace("mươi một", "mươi mốt")
            .replace("linh bốn", "linh tư"),
    )
}

/// Reads an integer, a decimal or simple arithmetic. `.` separates thousands,
/// unless at most two digits follow it; `,` is the decimal mark.
fn read_number(number: &str) -> String {
    static OPERAND: LazyLock<Regex> = LazyLock::new(|| regex(r"[-+]?[0-9.,]+"));
    static PADDED: LazyLock<Regex> = LazyLock::new(|| regex(r"\s*([-+]?[0-9.,]+)\s*"));

    let (sign, mut number) = match number.chars().next() {
        Some('-') => ("trừ", &number[1..]),
        Some('+') => ("cộng", &number[1..]),
        _ => ("", number),
    };
    while number.starts_with('0') && number[1..].starts_with(char::is_numeric) {
        number = &number[1..];
    }
    let number = number.trim_matches(is_space);

    let first = OPERAND.find(number).ok().flatten();
    if first.is_some_and(|m| m.as_str() != number) {
        let words = PADDED.replace_all(number, |m: &Captures| format!(" {} ", read_number(&m[1])));
        return words
            .trim_matches(is_space)
            .replace('+', "cộng")
            .replace('-', "trừ")
            .replace('*', "nhân")
            .replace('/', "chia")
            .replace('^', "mũ");
    }

    let number: String = number
        .chars()
        .filter(|c| c.is_ascii_digit() || ".,".contains(*c))
        .collect();
    let (integer, decimals) = if number.matches(',').count() == 1 {
        let plain = number.replace('.', "");
        let (integer, tail) = plain.split_once(',').expect("has a comma");
        (integer.to_string(), format!("phẩy {}", read_digits(tail)))
    } else if number.matches('.').count() == 1
        && number.split_once('.').is_some_and(|(_, t)| t.len() <= 2)
    {
        let plain = number.replace(',', "");
        let (integer, tail) = plain.split_once('.').expect("has a dot");
        (integer.to_string(), format!("chấm {}", read_digits(tail)))
    } else {
        (number.replace('.', ""), String::new())
    };
    match read_integer(&integer) {
        Some(words) => format!("{sign} {words} {decimals}").trim().to_string(),
        None => read_digits(&integer),
    }
}

fn read_month(month: &str) -> String {
    if month.trim_start_matches('0') == "4" {
        "tư".to_string()
    } else {
        read_number(month)
    }
}

fn read_time(hours: &str, minutes: Option<&str>, seconds: Option<&str>) -> String {
    let mut out = format!("{} giờ", read_number(hours));
    // "17:00" is just "mười bảy giờ".
    if let Some(m) = minutes
        && (seconds.is_some() || !m.trim_matches('0').is_empty())
    {
        out += &format!(" {} phút", read_number(m));
    }
    if let Some(s) = seconds {
        out += &format!(" {} giây", read_number(s));
    }
    out
}

fn read_version(version: &str) -> String {
    let parts: Vec<_> = version.split('.').map(read_number).collect();
    parts.join(" chấm ")
}

fn read_roman(numeral: &str) -> Option<&'static str> {
    Some(match numeral {
        "I" => "một",
        "II" => "hai",
        "III" => "ba",
        "IV" => "bốn",
        "V" => "năm",
        "VI" => "sáu",
        "VII" => "bảy",
        "VIII" => "tám",
        "IX" => "chín",
        "X" => "mười",
        _ => return None,
    })
}

fn read_abbreviation(token: &str) -> Option<String> {
    let table = &*ABBREVIATIONS;
    let joined = token.replace(['.', '-'], "");
    if let Some(reading) = table.get(token).or_else(|| table.get(joined.as_str())) {
        return Some(reading.to_string());
    }
    let parts: Vec<_> = token.split(['.', '-']).filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 || parts.iter().any(|p| p.chars().count() < 2) {
        return None;
    }
    let readings: Option<Vec<&str>> = parts.iter().map(|p| table.get(p).copied()).collect();
    Some(readings?.join(" "))
}

/// The last `n` characters.
fn tail(text: &str, n: usize) -> &str {
    let start = text.char_indices().rev().take(n).last();
    &text[start.map_or(text.len(), |(i, _)| i)..]
}

/// What to say for a match, or `None` to leave it as written.
fn expand(m: &Captures, before: &str, after: &str) -> Option<String> {
    static CUE: LazyLock<Regex> = LazyLock::new(|| regex(&format!(r"\b(?:{DATE_CUES})\b")));
    static LETTER_DIGIT: LazyLock<Regex> = LazyLock::new(|| regex(r"^(?![\d_])[\w]\d"));
    static PLAIN: LazyLock<Regex> = LazyLock::new(|| regex(r"^[-+]?\d+$"));

    let group = |name: &str| m.name(name).map(|g| g.as_str());
    let ends_with = |n: usize, word: &str| {
        let text = tail(before, n).to_lowercase();
        text.trim_end_matches(is_space).ends_with(word)
    };

    if let Some(h) = group("t_h") {
        return Some(read_time(h, group("t_m"), group("t_s")));
    }
    if let Some(h) = group("hm_h") {
        return Some(read_time(h, group("hm_m"), None));
    }
    if let Some(h) = group("hg_h") {
        return Some(read_time(h, group("hg_m"), None));
    }
    if let Some(h) = group("h_h") {
        return Some(read_time(h, None, None));
    }
    if let (Some(d), Some(month), Some(y)) = (group("d_d"), group("d_m"), group("d_y")) {
        return Some(format!(
            "{} tháng {} năm {}",
            read_number(d),
            read_month(month),
            read_number(y)
        ));
    }
    if let (Some(month), Some(y)) = (group("my_m"), group("my_y")) {
        let lead = if ends_with(8, "tháng") {
            ""
        } else {
            "tháng "
        };
        return Some(format!(
            "{lead}{} năm {}",
            read_month(month),
            read_number(y)
        ));
    }
    if let (Some(cue), Some(gap), Some(d), Some(month)) = (
        group("dm_cue"),
        group("dm_gap"),
        group("dm_d"),
        group("dm_m"),
    ) {
        // "3 và 4/5" is arithmetic, unless a real date word came earlier.
        let joins = ["và", "hoặc"].contains(&cue.to_lowercase().as_str());
        if joins
            && !CUE
                .is_match(&tail(before, 40).to_lowercase())
                .unwrap_or(false)
        {
            return None;
        }
        return Some(format!(
            "{cue}{gap}{} tháng {}",
            read_number(d),
            read_month(month)
        ));
    }
    if let (Some(v), Some(version)) = (group("vp"), group("v_num")) {
        return Some(format!("{v} {}", read_version(version)));
    }
    if let Some(version) = group("v_bare") {
        // 1.250.000 is a number.
        let mut groups = version.split('.');
        let thousands = groups.next().is_some_and(|g| g.chars().count() <= 3)
            && groups.all(|g| g.chars().count() == 3);
        return Some(if thousands {
            read_number(version)
        } else {
            read_version(version)
        });
    }
    if let (Some(a), Some(b)) = (group("f_a"), group("f_b")) {
        return Some(format!("{} trên {}", read_number(a), read_number(b)));
    }
    if let Some(n) = group("pct_num") {
        let n = n.trim_end_matches(['.', ',']);
        return Some(format!("{} phần trăm", read_number(n)));
    }
    if let Some(n) = group("deg_n") {
        let unit = match group("deg_u") {
            Some("C") => " xê",
            Some("F") => " ép",
            _ => "",
        };
        return Some(format!("{} độ{unit}", read_number(n)));
    }
    if let Some(raw) = group("n_num") {
        // It always starts with a digit, so something is left after trimming.
        let number = raw.trim_end_matches(|c| ".,".contains(c) || is_space(c));
        let is_plain = PLAIN.is_match(number).unwrap_or(false);
        // A long run of digits is a phone or account number, and "1m65" is not a
        // quantity either.
        if is_plain && number.trim_start_matches(['-', '+']).chars().count() > 8
            || LETTER_DIGIT.is_match(after).unwrap_or(false)
        {
            return None;
        }
        return Some(read_number(number) + &raw[number.len()..]);
    }
    if let Some(prefix) = group("pfx") {
        return Some(read_abbreviation(prefix).unwrap_or_else(|| prefix.to_string()));
    }
    if let (Some(letters), Some(digits)) = (group("code_a"), group("code_n")) {
        let digits: Vec<_> = digits.chars().map(String::from).collect();
        return Some(format!("{} {}", letters.to_uppercase(), digits.join(" ")));
    }
    if let Some(token) = group("abbr") {
        if let Some(number) = read_roman(token)
            && ROMAN_CUES.iter().any(|cue| ends_with(12, cue))
        {
            return Some(number.to_string());
        }
        let reading = read_abbreviation(token)?;
        // In "ủy ban nhân dân (UBND)" the reading was just said.
        let said = tail(before, reading.chars().count() + 4);
        if said.trim_end_matches(is_space).ends_with('(')
            && said.to_lowercase().contains(&reading.to_lowercase())
        {
            return Some(token.to_uppercase());
        }
        return Some(reading);
    }
    group("at").map(|_| "a còng".to_string())
}

/// Separates an acronym from the word it is glued to: "ChatGPT" to "Chat GPT",
/// but not "YouTube".
fn split_camel_case(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for token in chars.chunk_by(|a, b| is_space(*a) == is_space(*b)) {
        let mut lower_run = 0;
        for (i, &c) in token.iter().enumerate() {
            if c.is_uppercase() && i > 0 {
                let is_acronym = token.get(i + 1).is_some_and(|n| n.is_uppercase());
                let starts_word = token.get(i + 1).is_some_and(|n| n.is_lowercase());
                if lower_run >= 2 && is_acronym || token[i - 1].is_uppercase() && starts_word {
                    out.push(' ');
                }
            }
            lower_run = if c.is_lowercase() { lower_run + 1 } else { 0 };
            out.push(c);
        }
    }
    out
}

fn expand_all(text: &str) -> String {
    let text = split_camel_case(text);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in SCANNER.captures_iter(&text).map_while(Result::ok) {
        let whole = m.get(0).expect("group 0 is the match");
        let (before, after) = (&text[..whole.start()], &text[whole.end()..]);
        out.push_str(&text[last..whole.start()]);
        last = whole.end();
        match expand(&m, before, after) {
            Some(words) if words != whole.as_str() => {
                // "5G" must not become one word.
                if before.ends_with(char::is_alphanumeric) && !words.starts_with(is_space) {
                    out.push(' ');
                }
                out.push_str(&words);
                if after.starts_with(char::is_alphanumeric) && !words.ends_with(is_space) {
                    out.push(' ');
                }
            }
            _ => out.push_str(whole.as_str()),
        }
    }
    out + &text[last..]
}

/// Rewrites dates, clock times, versions, fractions, percentages, numbers and
/// known acronyms as spoken Vietnamese:
///
/// ```
/// let text = zerotts::text::normalize_vi_text("Ngày 23/8/2024 lúc 15h30");
/// assert_eq!(
///     text,
///     "Ngày hai mươi ba tháng tám năm hai nghìn không trăm hai mươi tư \
///      lúc mười lăm giờ ba mươi phút"
/// );
/// ```
///
/// Everything else, URLs and email addresses included, stays as written. Use it
/// before [`segment`](crate::text::segment), and only on Vietnamese text.
pub fn normalize_vi_text(text: &str) -> String {
    static BLANKS: LazyLock<Regex> = LazyLock::new(|| regex(r"[ \t]{2,}"));
    if text.chars().all(is_space) {
        return text.to_string();
    }
    let text: String = text.nfc().collect();
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for link in PROTECTED.find_iter(&text).map_while(Result::ok) {
        out += &expand_all(&text[last..link.start()]);
        out += link.as_str();
        last = link.end();
    }
    out += &expand_all(&text[last..]);
    BLANKS.replace_all(&out, " ").into_owned()
}
