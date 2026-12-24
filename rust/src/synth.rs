//! The model: text encoder, then two graph calls per 80 ms audio frame.

use crate::clone::Cloner;
use crate::codec::Decoder;
use crate::hub::{self, Source};
use crate::npy;
use crate::rng::Mt19937;
use crate::tokenizer::Tokenizer;
use crate::voices::{self, Voice};
use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::{DynValue, Tensor};
use serde_json::Value;
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Largest streaming chunk, in frames. Chunks double up to it from one frame, so
/// the first audio is early and the codec's per-call cost is spread out later.
const MAX_STREAM_CHUNK: usize = 16;

/// How to load the model.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Branch, tag or commit on the Hub. `None` is the latest.
    pub revision: Option<String>,
    /// Threads per graph.
    pub threads: usize,
    /// Use only files that are already downloaded.
    pub offline: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            revision: None,
            threads: 4,
            offline: false,
        }
    }
}

/// Sampling settings. The defaults are the ones the published benchmark used.
#[derive(Clone, Debug)]
pub struct SynthOptions {
    /// Above 1, pushes toward the voice's identity at twice the cost per frame.
    pub cfg_scale: f32,
    pub text_temperature: f32,
    /// 0 turns top-k off.
    pub text_topk: usize,
    pub audio_temperature: f32,
    /// 0 turns top-k off.
    pub audio_topk: usize,
    pub audio_topp: f32,
    pub audio_repetition_penalty: f32,
    pub min_frames: usize,
    pub max_frames: usize,
    /// Trailing frames kept once the model signals the end. 0 clips the release
    /// of the last sound.
    pub eoa_extra_frames: usize,
    /// Same seed, same audio. `None` differs on every call.
    pub seed: Option<u32>,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            cfg_scale: 1.0,
            text_temperature: 1.0,
            text_topk: 50,
            audio_temperature: 0.8,
            audio_topk: 25,
            audio_topp: 0.95,
            audio_repetition_penalty: 1.2,
            min_frames: 4,
            max_frames: 1500,
            eoa_extra_frames: 1,
            seed: None,
        }
    }
}

/// Creates ONNX Runtime sessions with one set of options.
pub struct Runtime {
    env: Environment,
    threads: usize,
}

impl Runtime {
    pub fn session(&self, path: &Path) -> Result<Session> {
        self.session_with_weights(path, None)
    }

    /// `weights` is the graph's external data file, by name and content. ONNX
    /// Runtime will not open that file itself in a Hugging Face cache, where it
    /// is a link to a different directory than the graph.
    pub fn session_with_weights(
        &self,
        path: &Path,
        weights: Option<(&str, Arc<[u8]>)>,
    ) -> Result<Session> {
        let build = || -> ort::Result<Session> {
            let mut builder = Session::builder(&self.env)?
                // By default ort prefers an NPU, which on a Mac means CoreML,
                // and CoreML cannot run these graphs.
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                .with_intra_threads(self.threads)?
                .with_inter_threads(1)?;
            if let Some((name, data)) = weights {
                builder = builder.with_external_initializer_file_in_memory(name, data)?;
            }
            builder.commit_from_file(path)
        };
        build().with_context(|| format!("loading {}", path.display()))
    }
}

pub(crate) struct Config {
    pub codebooks: usize,
    pub codebook_size: usize,
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub voice_queries: usize,
    pub sample_rate: u32,
}

impl Config {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "{} not found: this is not a ZeroTTS model directory",
                path.display()
            )
        })?;
        let json: Value = serde_json::from_slice(&bytes)?;
        let get = |key: &str| -> Result<usize> {
            let value = json[key].as_u64().filter(|&v| v > 0);
            Ok(value.with_context(|| format!("config.json has no {key}"))? as usize)
        };
        Ok(Self {
            codebooks: get("num_codebooks")?,
            codebook_size: get("codebook_size")?,
            d_model: get("d_model")?,
            layers: get("n_layers")?,
            heads: get("n_heads")?,
            voice_queries: get("n_voice_queries")?,
            sample_rate: get("sample_rate")? as u32,
        })
    }
}

/// A loaded model. Synthesis takes `&mut self`; use one instance per thread.
pub struct ZeroTts {
    pub(crate) config: Config,
    pub(crate) runtime: Runtime,
    pub(crate) source: Source,
    pub(crate) codec: Decoder,
    pub(crate) cloner: Option<Cloner>,
    tokenizer: Tokenizer,
    text_encoder: Session,
    prefix_step: Session,
    frame_decode: Session,
    null_voice: Vec<f32>,
}

/// What `prefix_step` carries from one frame to the next. The caches are handed
/// back as ONNX Runtime returned them, so they are never copied here.
struct State {
    hidden: Vec<f32>,
    packed_kv: DynValue,
    full_valid: DynValue,
}

fn bools(rows: usize, cols: usize, value: bool) -> ort::Result<Tensor<bool>> {
    Tensor::from_array(([rows, cols], vec![value; rows * cols]))
}

fn scalar<T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(
    value: T,
) -> ort::Result<Tensor<T>> {
    Tensor::from_array(([1], vec![value]))
}

impl ZeroTts {
    /// Loads a Hugging Face repo id (downloading it on first use) or a local
    /// model directory.
    pub fn from_pretrained(model: &str) -> Result<Self> {
        Self::load(model, &LoadOptions::default())
    }

    pub fn load(model: &str, options: &LoadOptions) -> Result<Self> {
        let source = hub::resolve(model, options.revision.as_deref(), options.offline)?;
        let dir = source.dir();
        let config = Config::load(&dir.join("config.json"))?;
        let env = ort::init()
            .with_name("zerotts")
            .with_telemetry(false)
            .build()?;
        let runtime = Runtime {
            env,
            threads: options.threads.max(1),
        };
        let null_voice = npy::read_f32(&dir.join("null_voice_emb.npy"))?.data;
        ensure!(
            null_voice.len() == config.voice_queries * config.d_model,
            "null_voice_emb.npy does not match config.json"
        );
        let graph = |name: &str| runtime.session(&dir.join("onnx").join(name));
        let mut tts = Self {
            tokenizer: Tokenizer::from_file(&dir.join("tokenizer.json"))?,
            text_encoder: graph("text_encoder.onnx")?,
            prefix_step: graph("prefix_step.onnx")?,
            frame_decode: graph("local_frame_decode.onnx")?,
            codec: Decoder::load(&dir.join("onnx/codec"), &runtime)?,
            cloner: None,
            null_voice,
            config,
            runtime,
            source,
        };
        // Allocators and thread pools are set up lazily; do it now rather than
        // during the first request.
        let warmup = SynthOptions {
            min_frames: 2,
            max_frames: 2,
            ..Default::default()
        };
        tts.synthesize_stream("a", None, &warmup, |_| ControlFlow::Continue(()))?;
        Ok(tts)
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    fn voice_dirs(&self) -> BTreeMap<String, PathBuf> {
        voices::discover(&[self.source.dir().join("voices"), voices::user_voices_dir()])
    }

    /// Names of the shipped voices and the ones cloned on this machine.
    pub fn list_voices(&self) -> Vec<String> {
        self.voice_dirs().into_keys().collect()
    }

    pub fn load_voice(&self, name: &str) -> Result<Voice> {
        let dirs = self.voice_dirs();
        let dir = dirs.get(name).with_context(|| {
            let names: Vec<_> = dirs.keys().map(String::as_str).collect();
            format!("no voice {name:?} (available: {})", names.join(", "))
        })?;
        Voice::load(dir, self.config.voice_queries, self.config.d_model)
    }

    /// Synthesizes one utterance to mono samples at [`Self::sample_rate`].
    ///
    /// Without a voice the model picks one itself, differently on every call.
    /// Split long text with [`crate::text::segment`] first.
    pub fn synthesize<'v>(
        &mut self,
        text: &str,
        voice: impl Into<Option<&'v Voice>>,
        options: &SynthOptions,
    ) -> Result<Vec<f32>> {
        let codes = self.generate_codes(text, voice.into(), options)?;
        if codes.is_empty() {
            return Ok(Vec::new());
        }
        self.codec.decode(&codes, self.config.codebooks)
    }

    /// Synthesizes one utterance, passing audio to `on_audio` as it is made.
    /// Return `ControlFlow::Break(())` from it to stop early.
    pub fn synthesize_stream<'v>(
        &mut self,
        text: &str,
        voice: impl Into<Option<&'v Voice>>,
        options: &SynthOptions,
        mut on_audio: impl FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<()> {
        let codebooks = self.config.codebooks;
        let mut pending: Vec<i32> = Vec::new();
        let mut target = 1;
        let mut stream = self.codec.stream()?;
        let mut graphs = Graphs {
            config: &self.config,
            tokenizer: &self.tokenizer,
            text_encoder: &mut self.text_encoder,
            prefix_step: &mut self.prefix_step,
            frame_decode: &mut self.frame_decode,
            null_voice: &self.null_voice,
        };
        let mut stopped = false;
        graphs.generate(text, voice.into(), options, |frame| {
            pending.extend(frame);
            if pending.len() < target * codebooks {
                return Ok(ControlFlow::Continue(()));
            }
            let audio = stream.decode(&pending, codebooks)?;
            pending.clear();
            target = (target * 2).min(MAX_STREAM_CHUNK);
            let flow = on_audio(&audio);
            stopped = flow.is_break();
            Ok(flow)
        })?;
        if !stopped && !pending.is_empty() {
            let _ = on_audio(&stream.decode(&pending, codebooks)?);
        }
        Ok(())
    }

    /// The audio codes behind [`Self::synthesize`]: `frames * codebooks`.
    #[doc(hidden)]
    pub fn generate_codes(
        &mut self,
        text: &str,
        voice: Option<&Voice>,
        options: &SynthOptions,
    ) -> Result<Vec<i32>> {
        let mut graphs = Graphs {
            config: &self.config,
            tokenizer: &self.tokenizer,
            text_encoder: &mut self.text_encoder,
            prefix_step: &mut self.prefix_step,
            frame_decode: &mut self.frame_decode,
            null_voice: &self.null_voice,
        };
        let mut codes = Vec::new();
        graphs.generate(text, voice, options, |frame| {
            codes.extend(frame);
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(codes)
    }

    #[doc(hidden)]
    pub fn token_ids(&self, text: &str) -> Result<Vec<i64>> {
        self.tokenizer.encode(text)
    }
}

/// The generating half of the model, borrowed apart from the codec so audio can
/// be decoded while frames are still being made.
struct Graphs<'m> {
    config: &'m Config,
    tokenizer: &'m Tokenizer,
    text_encoder: &'m mut Session,
    prefix_step: &'m mut Session,
    frame_decode: &'m mut Session,
    null_voice: &'m [f32],
}

impl Graphs<'_> {
    fn generate(
        &mut self,
        text: &str,
        voice: Option<&Voice>,
        options: &SynthOptions,
        mut on_frame: impl FnMut(&[i32]) -> Result<ControlFlow<()>>,
    ) -> Result<()> {
        let c = self.config;
        let (codebooks, d_model, voice_len) = (c.codebooks, c.d_model, c.voice_queries);
        let voice = voice.map_or(self.null_voice, |v| &v.emb);
        ensure!(
            voice.len() == voice_len * d_model,
            "voice latents have {} values, this model needs {voice_len} x {d_model}",
            voice.len()
        );
        // Guidance runs an unconditional copy as a second batch row.
        let rows: Vec<&[f32]> = if options.cfg_scale > 1.0 {
            vec![voice, self.null_voice]
        } else {
            vec![voice]
        };
        let batch = rows.len();

        let ids = self.tokenizer.encode(text)?;
        let text_len = ids.len();
        let mut encoded = self.text_encoder.run(ort::inputs![
            "text_ids" => Tensor::from_array(([batch, text_len], ids.repeat(batch)))?,
            "txt_lengths" => Tensor::from_array(([batch], vec![text_len as i64; batch]))?,
        ])?;
        let cross_kv = encoded.remove("cross_kv").context("no output cross_kv")?;
        let text_valid = encoded
            .remove("text_valid")
            .context("no output text_valid")?;

        // Cold start: the voice latents, then the start-of-audio embedding.
        let steps = voice_len + 1;
        let (_, soa) = encoded["soa_embed"].try_extract_tensor::<f32>()?;
        let mut prefix = Vec::with_capacity(batch * steps * d_model);
        for (row, soa) in rows.iter().zip(soa.chunks_exact(d_model)) {
            prefix.extend_from_slice(row);
            prefix.extend_from_slice(soa);
        }
        drop(encoded);
        let positions: Vec<i64> = (0..steps as i64).collect();
        let voice_row: Vec<bool> = (0..steps).map(|i| i < voice_len).collect();
        let kv_shape = [c.layers, 2, batch, c.heads, 0, d_model / c.heads];
        let mut state = State::from_outputs(
            self.prefix_step.run(ort::inputs![
                "external_embed" => Tensor::from_array(([batch, steps, d_model], prefix))?,
                "use_external_embed" => bools(batch, steps, true)?,
                "frame_codes" => Tensor::from_array((
                    [batch, steps, codebooks], vec![0i64; batch * steps * codebooks]))?,
                "new_pos" => Tensor::from_array(([batch, steps], positions.repeat(batch)))?,
                "new_valid" => bools(batch, steps, true)?,
                "new_bidirectional" => Tensor::from_array((
                    [batch, steps], voice_row.repeat(batch)))?,
                "packed_kv" => Tensor::from_array((kv_shape, Vec::<f32>::new()))?,
                "past_valid" => bools(batch, 0, true)?,
                "cross_kv" => &cross_kv,
                "text_valid" => &text_valid,
            ])?,
            d_model,
        )?;

        // Inputs that stay the same for every frame.
        let no_embed = Tensor::from_array(([batch, 1, d_model], vec![0f32; batch * d_model]))?;
        let no = bools(batch, 1, false)?;
        let yes = bools(batch, 1, true)?;
        let topk = |k: usize| scalar(if k == 0 { c.codebook_size } else { k } as i64);
        let text_temperature = scalar(options.text_temperature)?;
        let text_topk = topk(options.text_topk)?;
        let audio_temperature = scalar(options.audio_temperature)?;
        let audio_topk = topk(options.audio_topk)?;
        let audio_topp = scalar(options.audio_topp)?;
        let penalty = scalar(options.audio_repetition_penalty)?;
        let cfg_scale = scalar(options.cfg_scale)?;

        // Which codes each codebook has used, for the repetition penalty.
        let mut seen = Tensor::from_array((
            [1, codebooks, c.codebook_size],
            vec![false; codebooks * c.codebook_size],
        ))?;
        let mut rng = options
            .seed
            .map_or_else(Mt19937::from_entropy, Mt19937::new);
        let mut tail: Option<usize> = None;

        for t in 0.. {
            let ctrl_u = rng.uniform();
            let audio_u: Vec<f32> = (0..codebooks).map(|_| rng.uniform()).collect();
            let outputs = self.frame_decode.run(ort::inputs![
                "global_hidden" => Tensor::from_array(([batch, d_model], state.hidden))?,
                "forbid_eoa" => scalar(t < options.min_frames || tail.is_some())?,
                "text_temperature" => &text_temperature,
                "text_topk" => &text_topk,
                "audio_temperature" => &audio_temperature,
                "audio_topk" => &audio_topk,
                "audio_topp" => &audio_topp,
                "audio_repetition_penalty" => &penalty,
                "seen_mask" => &seen,
                "ctrl_random_u" => scalar(ctrl_u)?,
                "audio_random_u" => Tensor::from_array(([1, codebooks], audio_u))?,
                "cfg_scale" => &cfg_scale,
            ])?;
            let ended = outputs["is_eoa"].try_extract_tensor::<i32>()?.1[0] != 0;
            let frame = outputs["codes"].try_extract_tensor::<i32>()?.1.to_vec();
            drop(outputs);
            let (_, seen_mask) = seen.extract_tensor_mut();
            for (book, &code) in frame.iter().enumerate() {
                seen_mask[book * c.codebook_size + code as usize] = true;
            }

            // The frame sampled along with the end signal is the model's own
            // trailing audio, so it is kept, up to `eoa_extra_frames`.
            if tail.is_none() && ended {
                tail = Some(options.eoa_extra_frames);
            }
            if tail == Some(0) || t >= options.max_frames {
                break;
            }
            if on_frame(&frame)?.is_break() {
                break;
            }
            if let Some(left) = &mut tail {
                *left -= 1;
                if *left == 0 {
                    break;
                }
            }

            let codes: Vec<i64> = frame.iter().map(|&code| code as i64).collect();
            // The voice and start-of-audio come first; an offset here would not
            // raise, only degrade the audio.
            let position = (voice_len + 1 + t) as i64;
            state = State::from_outputs(
                self.prefix_step.run(ort::inputs![
                    "external_embed" => &no_embed,
                    "use_external_embed" => &no,
                    "frame_codes" => Tensor::from_array((
                        [batch, 1, codebooks], codes.repeat(batch)))?,
                    "new_pos" => Tensor::from_array(([batch, 1], vec![position; batch]))?,
                    "new_valid" => &yes,
                    "new_bidirectional" => &no,
                    "packed_kv" => &state.packed_kv,
                    "past_valid" => &state.full_valid,
                    "cross_kv" => &cross_kv,
                    "text_valid" => &text_valid,
                ])?,
                d_model,
            )?;
        }
        Ok(())
    }
}

impl State {
    fn from_outputs(mut outputs: ort::session::SessionOutputs, d_model: usize) -> Result<Self> {
        // The last step of each batch row.
        let (shape, hidden) = outputs["hidden"].try_extract_tensor::<f32>()?;
        let row = shape[1] as usize * d_model;
        let hidden = hidden
            .chunks_exact(row)
            .flat_map(|r| &r[row - d_model..])
            .copied()
            .collect();
        Ok(Self {
            hidden,
            packed_kv: outputs
                .remove("new_packed_kv")
                .context("no output new_packed_kv")?,
            full_valid: outputs
                .remove("full_valid")
                .context("no output full_valid")?,
        })
    }
}
