//! Voice cloning: a reference clip becomes a voice pack.
//!
//! ```text
//! audio -> mono 24 kHz -> 48 kHz -> trim silence -> codec encoder -> voice encoder
//! ```
//!
//! Going through 24 kHz removes everything above 12 kHz. On phone and browser
//! recordings that band is mostly encoder hiss, which the voice encoder is
//! sensitive to.

use crate::codec::Encoder;
use crate::synth::ZeroTts;
use crate::voices::{Voice, safe_name, user_voices_dir};
use crate::{audio, hub, npy};
use anyhow::{Context, Result, ensure};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use serde_json::json;
use std::path::{Path, PathBuf};

/// Longer reference files are rejected. Only the first 30 s are used anyway.
pub const MAX_REF_AUDIO_SEC: f64 = 60.0;
const ANALYSIS_RATE: u32 = 24_000;

pub(crate) struct Cloner {
    codec: Encoder,
    voice: Session,
    /// The reference length the voice encoder was exported at.
    max_frames: usize,
}

/// What to store with a cloned voice.
#[derive(Clone, Debug, Default)]
pub struct CloneOptions {
    /// Where to write the pack. `None` is [`user_voices_dir`].
    pub voices_dir: Option<PathBuf>,
    /// Shown by voice pickers. `None` uses the voice's name.
    pub display_name: Option<String>,
    pub tags: Vec<String>,
}

impl ZeroTts {
    /// Clones the speaker in an audio file (3 to 30 seconds of clean speech) and
    /// saves it as voice `name`, replacing any clone of that name.
    ///
    /// The first call downloads two encoders, about 185 MB.
    pub fn clone_voice(
        &mut self,
        ref_audio: impl AsRef<Path>,
        name: &str,
        options: &CloneOptions,
    ) -> Result<Voice> {
        let name = safe_name(name)?;
        let (samples, rate) = audio::read_mono(ref_audio, MAX_REF_AUDIO_SEC)?;
        let duration = samples.len() as f64 / rate as f64;
        let (emb, codes) = self.encode_reference(&samples, rate)?;
        let frames = codes.len() / self.config.codebooks;
        let preview = self.codec.decode(&codes, self.config.codebooks)?;

        let root = options.voices_dir.clone().unwrap_or_else(user_voices_dir);
        let dir = root.join(&name);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let (queries, dim) = (self.config.voice_queries, self.config.d_model);
        let tags = if options.tags.is_empty() {
            vec!["cloned".into()]
        } else {
            options.tags.clone()
        };
        let meta = json!({
            "display_name": options.display_name.as_ref().unwrap_or(&name),
            "language": "vi",
            "tags": tags,
            "description": "",
            "cloned": true,
            "ref_audio_duration_sec": (duration * 100.0).round() / 100.0,
            "ref_sec_encoded": frames as f64 * 0.08,
            "ref_frames_encoded": frames,
            "n_voice_queries": queries,
        });
        let write = |file: &str, bytes: Vec<u8>| {
            let path = dir.join(file);
            std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))
        };
        write("meta.json", serde_json::to_vec_pretty(&meta)?)?;
        write("voice.bin", npy::f32_to_le(&emb))?;
        audio::write_wav(dir.join("preview.wav"), &preview, self.config.sample_rate)?;
        // Last: this file is what makes the directory a voice.
        write("voice.npz", npy::voice_npz(&emb, queries, dim)?)?;
        Ok(Voice { name, meta, emb })
    }

    /// Clones from mono samples without saving anything.
    pub fn clone_voice_from_samples(&mut self, samples: &[f32], rate: u32) -> Result<Voice> {
        ensure!(rate > 0, "sample rate must be positive");
        let (emb, _) = self.encode_reference(samples, rate)?;
        Ok(Voice::from_latents("clone", emb))
    }

    /// The latents, and the codes they were computed from.
    fn encode_reference(&mut self, samples: &[f32], rate: u32) -> Result<(Vec<f32>, Vec<i32>)> {
        if self.cloner.is_none() {
            let voice = self.runtime.session(&hub::voice_encoder(&self.source)?)?;
            let max_frames = match voice.inputs().first().map(|i| i.dtype()) {
                Some(ValueType::Tensor { shape, .. }) if shape.len() == 3 && shape[1] > 0 => {
                    shape[1] as usize
                }
                _ => 375,
            };
            let codec = Encoder::load(&hub::codec_encoder(&self.source)?, &self.runtime)?;
            self.cloner = Some(Cloner {
                codec,
                voice,
                max_frames,
            });
        }
        let cloner = self.cloner.as_mut().expect("set above");
        let codebooks = self.config.codebooks;

        let narrow = audio::resample(samples, rate, ANALYSIS_RATE);
        let wide = audio::resample(&narrow, ANALYSIS_RATE, Encoder::SAMPLE_RATE);
        let speech = audio::trim_silence(&wide);
        ensure!(
            speech.iter().any(|&s| s != 0.0),
            "the reference audio is silent"
        );

        let mut codes = cloner.codec.encode(speech, codebooks)?;
        codes.truncate(cloner.max_frames * codebooks);
        let frames = codes.len() / codebooks;
        ensure!(frames > 0, "the reference audio is too short");
        let mut padded: Vec<i64> = codes.iter().map(|&c| c as i64).collect();
        padded.resize(cloner.max_frames * codebooks, 0);
        let outputs = cloner.voice.run(ort::inputs![
            "ref_codes" => Tensor::from_array(([1, cloner.max_frames, codebooks], padded))?,
            "ref_lengths" => Tensor::from_array(([1], vec![frames as i64]))?,
        ])?;
        let emb = outputs["voice_emb"].try_extract_tensor::<f32>()?.1.to_vec();
        ensure!(
            emb.len() == self.config.voice_queries * self.config.d_model,
            "the voice encoder belongs to different weights"
        );
        Ok((emb, codes))
    }
}
