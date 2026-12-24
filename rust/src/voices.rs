//! Voice packs: directories holding a `voice.npz` of speaker latents. The
//! format and the install location are shared with the Python package.

use crate::npy;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Speaker latents, ready to condition synthesis on.
#[derive(Clone, Debug)]
pub struct Voice {
    pub name: String,
    /// The pack's `meta.json`: display name, tags, description. Null if absent.
    pub meta: Value,
    /// `n_voice_queries * d_model` values, row-major.
    pub(crate) emb: Vec<f32>,
}

impl Voice {
    /// A voice from raw latents, `n_voice_queries * d_model` values.
    pub fn from_latents(name: impl Into<String>, emb: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            meta: Value::Null,
            emb,
        }
    }

    pub fn latents(&self) -> &[f32] {
        &self.emb
    }

    /// Loads the pack in `dir`, checking it was made for this model.
    pub(crate) fn load(dir: &Path, queries: usize, dim: usize) -> Result<Self> {
        let name = dir
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let array = npy::read_npz_f32(&dir.join("voice.npz"), "voice_emb")?;
        ensure!(
            array.shape.ends_with(&[queries, dim]) && array.data.len() == queries * dim,
            "voice {name:?} has shape {:?} but this model uses {queries} x {dim}: \
             it belongs to different weights",
            array.shape
        );
        let meta = match std::fs::read(dir.join("meta.json")) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("reading meta.json of voice {name:?}"))?,
            Err(_) => Value::Null,
        };
        Ok(Self {
            name,
            meta,
            emb: array.data,
        })
    }
}

/// `$ZEROTTS_VOICES_HOME`, or `~/.zerotts/voices`: where clones are kept.
pub fn user_voices_dir() -> PathBuf {
    match std::env::var_os("ZEROTTS_VOICES_HOME").filter(|v| !v.is_empty()) {
        Some(dir) => dir.into(),
        None => std::env::home_dir()
            .unwrap_or_default()
            .join(".zerotts/voices"),
    }
}

/// Every pack directly under `roots`, by name. Later roots win, so a user's
/// voice shadows a shipped one of the same name.
pub(crate) fn discover(roots: &[PathBuf]) -> BTreeMap<String, PathBuf> {
    roots
        .iter()
        .filter_map(|root| std::fs::read_dir(root).ok())
        .flat_map(|entries| entries.flatten())
        .map(|entry| entry.path())
        .filter(|dir| dir.join("voice.npz").is_file())
        .filter_map(|dir| Some((dir.file_name()?.to_string_lossy().into_owned(), dir)))
        .collect()
}

/// A name that is safe as a directory name.
pub(crate) fn safe_name(name: &str) -> Result<String> {
    let kept: String = name
        .chars()
        .filter(|&c| c.is_alphanumeric() || matches!(c, '_' | '-' | ' '))
        .collect();
    let safe = kept.split_whitespace().collect::<Vec<_>>().join("_");
    ensure!(
        !safe.is_empty(),
        "voice name {name:?} has no letters or digits in it"
    );
    Ok(safe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_cannot_escape_the_voices_directory() {
        assert_eq!(safe_name("Giọng của tôi").unwrap(), "Giọng_của_tôi");
        assert_eq!(safe_name("../../etc/passwd").unwrap(), "etcpasswd");
        assert!(safe_name("..").is_err());
        assert!(safe_name("  ").is_err());
    }
}
