//! Finding the model: a local directory, or the Hugging Face cache, which is
//! shared with the Python package.

use anyhow::{Context, Result, ensure};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};
use std::path::{Path, PathBuf};

pub const DEFAULT_REPO_ID: &str = "zeroweight-ai/ZeroTTS";
const CODEC_ENCODER_REPO_ID: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";
const VOICE_ENCODER_FILE: &str = "onnx/voice_encoder.onnx";

/// Files every synthesis needs. The voice encoder is fetched on the first clone.
const MODEL_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "null_voice_emb.npy",
    "onnx/text_encoder.onnx",
    "onnx/prefix_step.onnx",
    "onnx/local_frame_decode.onnx",
];

fn is_model_file(file: &str) -> bool {
    MODEL_FILES.contains(&file)
        || file.starts_with("onnx/codec/")
        || (file.starts_with("voices/")
            && (file.ends_with("/voice.npz") || file.ends_with("/meta.json")))
}

/// Where the model came from, so the cloning graphs can be fetched to match.
pub enum Source {
    Local(PathBuf),
    Hub {
        repo: String,
        revision: String,
        dir: PathBuf,
        offline: bool,
    },
}

impl Source {
    pub fn dir(&self) -> &Path {
        match self {
            Source::Local(dir) | Source::Hub { dir, .. } => dir,
        }
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| matches!(v.to_ascii_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE"))
}

/// Downloads the files `wanted` selects, or finds them in the cache, and returns
/// the directory they are in. `probe` is a file of the repo, requested on every
/// online call to learn the current commit.
fn snapshot(
    repo: &str,
    revision: &str,
    probe: &str,
    offline: bool,
    wanted: impl Fn(&str) -> bool,
) -> Result<PathBuf> {
    ensure!(
        repo.split('/').filter(|part| !part.is_empty()).count() == 2,
        "{repo} is neither a directory nor a Hugging Face repo id (owner/name)"
    );
    let at = |rev: &str| Repo::with_revision(repo.into(), RepoType::Model, rev.into());
    let cache = Cache::from_env();
    let branch = cache.repo(at(revision));
    let cached = || {
        let path = branch.get(probe).or_else(|| {
            let path = branch.pointer_path(revision).join(probe); // a commit hash
            path.is_file().then_some(path)
        })?;
        let depth = Path::new(probe).components().count();
        path.ancestors().nth(depth).map(Path::to_path_buf)
    };
    if offline {
        return cached().with_context(|| format!("{repo} is not downloaded yet"));
    }

    let api = ApiBuilder::from_env()
        .with_user_agent("zerotts-rs", env!("CARGO_PKG_VERSION"))
        .with_retries(3)
        .build()?;
    let latest = || {
        let commit = api
            .metadata(&api.repo(at(revision)).url(probe))?
            .commit_hash()
            .to_string();
        let files = api.repo(at(&commit)).info()?.siblings;
        Ok::<_, hf_hub::api::sync::ApiError>((commit, files))
    };
    let (commit, files) = match latest() {
        Ok(latest) => latest,
        // Without a network, a model that is already here must still load.
        Err(err) => return cached().with_context(|| format!("downloading {repo}: {err}")),
    };
    let dir = branch.pointer_path(&commit);
    let remote = api.repo(at(&commit));
    for file in files.iter().map(|s| &s.rfilename).filter(|f| wanted(f)) {
        if !dir.join(file).is_file() {
            remote
                .download(file)
                .with_context(|| format!("downloading {file} from {repo}"))?;
        }
    }
    // Only now: an interrupted download leaves the previous model usable offline.
    branch.create_ref(&commit)?;
    Ok(dir)
}

pub fn resolve(model: &str, revision: Option<&str>, offline: bool) -> Result<Source> {
    let path = Path::new(model);
    if path.is_dir() {
        return Ok(Source::Local(path.to_path_buf()));
    }
    let offline = offline || env_flag("HF_HUB_OFFLINE");
    let revision = revision.unwrap_or("main");
    // Probing config.json matters: it is the request the Hub counts as a
    // download of the model.
    let dir = snapshot(model, revision, "config.json", offline, is_model_file)?;
    Ok(Source::Hub {
        repo: model.to_string(),
        revision: revision.to_string(),
        dir,
        offline,
    })
}

/// `$ZEROTTS_VOICE_ENCODER`, the model directory, or the repo it came from.
pub fn voice_encoder(source: &Source) -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("ZEROTTS_VOICE_ENCODER") {
        return Ok(path.into());
    }
    let path = source.dir().join(VOICE_ENCODER_FILE);
    if path.is_file() {
        return Ok(path);
    }
    let Source::Hub {
        repo,
        revision,
        offline,
        ..
    } = source
    else {
        anyhow::bail!("{} is missing; voice cloning needs it", path.display());
    };
    let dir = snapshot(repo, revision, VOICE_ENCODER_FILE, *offline, |f| {
        f == VOICE_ENCODER_FILE
    })?;
    let path = dir.join(VOICE_ENCODER_FILE);
    ensure!(path.is_file(), "{repo} has no {VOICE_ENCODER_FILE}");
    Ok(path)
}

/// The codec's encoder half, which OpenMOSS publishes. It is not in our repo.
pub fn codec_encoder(source: &Source) -> Result<PathBuf> {
    const GRAPH: &str = "moss_audio_tokenizer_encode.onnx";
    let offline = match source {
        Source::Hub { offline, .. } => *offline,
        Source::Local(_) => env_flag("HF_HUB_OFFLINE"),
    };
    let wanted = |f: &str| f == GRAPH || f == crate::codec::ENCODER_WEIGHTS;
    let path = snapshot(CODEC_ENCODER_REPO_ID, "main", GRAPH, offline, wanted)?.join(GRAPH);
    ensure!(
        path.is_file(),
        "{} is missing; voice cloning needs it",
        path.display()
    );
    Ok(path)
}
