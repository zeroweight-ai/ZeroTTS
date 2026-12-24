//! The MOSS audio codec: codes to 48 kHz audio, and back for voice cloning.
//! Its integer tensors are int32 and its codes are `(batch, time, codebook)`.

use crate::synth::Runtime;
use anyhow::{Context, Result, ensure};
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::{DynValue, Tensor};
use serde_json::Value;
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

const SHARED_WEIGHTS: &str = "moss_audio_tokenizer_decode_shared.data";
pub(crate) const ENCODER_WEIGHTS: &str = "moss_audio_tokenizer_encode.data";

/// A streaming-state tensor: the graph's input name, the output that replaces
/// it, and how to create it.
struct StateSpec {
    input: String,
    output: String,
    shape: Vec<usize>,
    kind: StateKind,
}

#[derive(Clone, Copy)]
enum StateKind {
    Float,
    Offset,
    Positions,
}

pub struct Decoder {
    full: Session,
    step: Session,
    state: Vec<StateSpec>,
}

fn string(spec: &Value, key: &str) -> Result<String> {
    Ok(spec[key]
        .as_str()
        .with_context(|| format!("codec metadata has no {key}"))?
        .to_string())
}

fn shape(spec: &Value, key: &str) -> Result<Vec<usize>> {
    spec[key]
        .as_array()
        .and_then(|a| a.iter().map(|d| Some(d.as_u64()? as usize)).collect())
        .with_context(|| format!("codec metadata has no {key}"))
}

impl Decoder {
    pub fn load(dir: &Path, runtime: &Runtime) -> Result<Self> {
        let path = dir.join("codec_browser_onnx_meta.json");
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let meta: Value = serde_json::from_slice(&bytes)?;

        let mut state = Vec::new();
        let streaming = &meta["streaming_decode"];
        for spec in streaming["transformer_offsets"]
            .as_array()
            .into_iter()
            .flatten()
        {
            state.push(StateSpec {
                input: string(spec, "input_name")?,
                output: string(spec, "output_name")?,
                shape: shape(spec, "shape")?,
                kind: StateKind::Offset,
            });
        }
        for spec in streaming["attention_caches"]
            .as_array()
            .into_iter()
            .flatten()
        {
            for (name, dims, kind) in [
                ("offset", "offset_shape", StateKind::Offset),
                ("cached_keys", "cache_shape", StateKind::Float),
                ("cached_values", "cache_shape", StateKind::Float),
                ("cached_positions", "positions_shape", StateKind::Positions),
            ] {
                state.push(StateSpec {
                    input: string(spec, &format!("{name}_input_name"))?,
                    output: string(spec, &format!("{name}_output_name"))?,
                    shape: shape(spec, dims)?,
                    kind,
                });
            }
        }
        let weights_path = dir.join(SHARED_WEIGHTS);
        let weights: Arc<[u8]> = std::fs::read(&weights_path)
            .with_context(|| format!("reading {}", weights_path.display()))?
            .into();
        let session = |key: &str| {
            let path = dir.join(string(&meta["files"], key)?);
            runtime.session_with_weights(&path, Some((SHARED_WEIGHTS, weights.clone())))
        };
        Ok(Self {
            full: session("decode_full")?,
            step: session("decode_step")?,
            state,
        })
    }

    /// Decodes a whole utterance of `frames * codebooks` codes.
    pub fn decode(&mut self, codes: &[i32], codebooks: usize) -> Result<Vec<f32>> {
        let outputs = self.full.run(code_inputs(codes, codebooks)?)?;
        mono(&outputs)
    }

    pub fn stream(&mut self) -> Result<StreamingDecoder<'_>> {
        let state = self
            .state
            .iter()
            .map(|spec| {
                let count = spec.shape.iter().product();
                let shape = spec.shape.clone();
                Ok(match spec.kind {
                    StateKind::Float => Tensor::from_array((shape, vec![0f32; count]))?.into_dyn(),
                    StateKind::Offset => Tensor::from_array((shape, vec![0i32; count]))?.into_dyn(),
                    // -1 marks an empty slot; 0 is a real position.
                    StateKind::Positions => {
                        Tensor::from_array((shape, vec![-1i32; count]))?.into_dyn()
                    }
                })
            })
            .collect::<Result<_>>()?;
        Ok(StreamingDecoder {
            session: &mut self.step,
            specs: &self.state,
            state,
        })
    }
}

type Inputs<'v> = Vec<(Cow<'v, str>, SessionInputValue<'v>)>;

fn code_inputs<'v>(codes: &[i32], codebooks: usize) -> Result<Inputs<'v>> {
    let frames = codes.len() / codebooks;
    Ok(vec![
        (
            "audio_codes".into(),
            Tensor::from_array(([1, frames, codebooks], codes.to_vec()))?.into(),
        ),
        (
            "audio_code_lengths".into(),
            Tensor::from_array(([1], vec![frames as i32]))?.into(),
        ),
    ])
}

/// Averages the codec's channels.
fn mono(outputs: &SessionOutputs) -> Result<Vec<f32>> {
    let (shape, audio) = outputs["audio"].try_extract_tensor::<f32>()?;
    let (_, lengths) = outputs["audio_lengths"].try_extract_tensor::<i32>()?;
    let (channels, stride) = (shape[1] as usize, shape[2] as usize);
    let len = (lengths[0] as usize).min(stride);
    Ok((0..len)
        .map(|i| (0..channels).map(|c| audio[c * stride + i]).sum::<f32>() / channels as f32)
        .collect())
}

/// Decodes an utterance chunk by chunk, carrying the attention caches across.
pub struct StreamingDecoder<'d> {
    session: &'d mut Session,
    specs: &'d [StateSpec],
    state: Vec<DynValue>,
}

impl StreamingDecoder<'_> {
    pub fn decode(&mut self, codes: &[i32], codebooks: usize) -> Result<Vec<f32>> {
        let mut inputs = code_inputs(codes, codebooks)?;
        for (spec, value) in self.specs.iter().zip(&self.state) {
            inputs.push((spec.input.as_str().into(), value.into()));
        }
        let mut outputs = self.session.run(inputs)?;
        let audio = mono(&outputs)?;
        self.state = self
            .specs
            .iter()
            .map(|spec| {
                outputs
                    .remove(&spec.output)
                    .with_context(|| format!("no output {}", spec.output))
            })
            .collect::<Result<_>>()?;
        Ok(audio)
    }
}

/// Audio to codes. Loaded only for voice cloning.
pub struct Encoder(Session);

impl Encoder {
    pub const SAMPLE_RATE: u32 = 48_000;
    const FRAME: usize = 3840;
    const CHANNELS: usize = 2;

    pub fn load(path: &Path, runtime: &Runtime) -> Result<Self> {
        let weights_path = path.with_file_name(ENCODER_WEIGHTS);
        let weights = std::fs::read(&weights_path)
            .with_context(|| format!("reading {}", weights_path.display()))?;
        Ok(Self(runtime.session_with_weights(
            path,
            Some((ENCODER_WEIGHTS, weights.into())),
        )?))
    }

    /// Mono audio at [`Self::SAMPLE_RATE`] to `frames * codebooks` codes.
    pub fn encode(&mut self, audio: &[f32], codebooks: usize) -> Result<Vec<i32>> {
        let len = audio.len().next_multiple_of(Self::FRAME);
        let mut channel = audio.to_vec();
        channel.resize(len, 0.0);
        let waveform = channel.repeat(Self::CHANNELS);
        let outputs = self.0.run(ort::inputs![
            "waveform" => Tensor::from_array(([1, Self::CHANNELS, len], waveform))?,
            "input_lengths" => Tensor::from_array(([1], vec![len as i32]))?,
        ])?;
        let (shape, codes) = outputs["audio_codes"].try_extract_tensor::<i32>()?;
        let stride = shape[2] as usize;
        ensure!(
            stride >= codebooks,
            "codec encoder has {stride} codebooks, need {codebooks}"
        );
        Ok(codes
            .chunks_exact(stride)
            .flat_map(|f| &f[..codebooks])
            .copied()
            .collect())
    }
}
