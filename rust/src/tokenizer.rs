//! Text to BPE ids. Must stay identical to `zerotts/tokenizer.py`: a difference
//! does not raise, it only makes the model sound worse.

use anyhow::{Context, Result, anyhow, ensure};
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

/// Ids the exported graphs hardcode.
const SPECIAL_TOKENS: [&str; 8] = [
    "<pad>", "<bos>", "<eot>", "<soa>", "<slot>", "<eoa>", "<en>", "<vi>",
];
const BOS: i64 = 1;
const EOT: i64 = 2;
const MAX_BODY_TOKENS: usize = 512;

pub struct Tokenizer(tokenizers::Tokenizer);

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("loading {}", path.display()))?;
        for (id, name) in SPECIAL_TOKENS.iter().enumerate() {
            ensure!(
                inner.token_to_id(name) == Some(id as u32),
                "{name} is not token {id}: this tokenizer does not belong to these weights"
            );
        }
        Ok(Self(inner))
    }

    /// `[BOS | body | EOT]`.
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let encoding = self
            .0
            .encode(normalize(text), true)
            .map_err(|e| anyhow!("tokenizing: {e}"))?;
        let body = encoding.get_ids().iter().take(MAX_BODY_TOKENS);
        Ok(std::iter::once(BOS)
            .chain(body.map(|&id| id as i64))
            .chain(std::iter::once(EOT))
            .collect())
    }
}

/// NFC, then every whitespace run becomes one space. Vietnamese typed with
/// combining marks would otherwise split into different tokens.
fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_space = false;
    for c in text.nfc() {
        let space = crate::text::is_space(c);
        if !space {
            out.push(c);
        } else if !in_space {
            out.push(' ');
        }
        in_space = space;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_marks_and_whitespace() {
        assert_eq!(normalize("Vie\u{302}\u{323}t\t\n Nam "), "Việt Nam ");
    }
}
