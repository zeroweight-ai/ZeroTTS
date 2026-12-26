//! Vietnamese zero-shot text-to-speech, with streaming and voice cloning, on CPU.
//!
//! Runs the published ZeroTTS ONNX graphs through ONNX Runtime. It produces the
//! same audio codes as the Python package for the same text, voice and seed.
//!
//! ```no_run
//! use zerotts::{SynthOptions, ZeroTts};
//!
//! # fn main() -> anyhow::Result<()> {
//! let mut tts = ZeroTts::from_pretrained(zerotts::DEFAULT_REPO_ID)?;
//! let voice = tts.load_voice("maichi")?;
//! let audio = tts.synthesize("Xin chào các bạn.", &voice, &SynthOptions::default())?;
//! zerotts::audio::write_wav("out.wav", &audio, tts.sample_rate())?;
//! # Ok(())
//! # }
//! ```
//!
//! What the graphs expect is documented in the repository's `docs/RUNTIME.md`.

pub mod audio;
mod clone;
mod codec;
mod frame;
mod hub;
mod kernel;
mod npy;
mod onnx;
mod pool;
mod rng;
mod synth;
pub mod text;
mod text_norm;
mod tokenizer;
mod voices;

pub use clone::{CloneOptions, MAX_REF_AUDIO_SEC};
pub use hub::DEFAULT_REPO_ID;
pub use synth::{LoadOptions, SynthOptions, ZeroTts};
pub use voices::{Voice, user_voices_dir};
