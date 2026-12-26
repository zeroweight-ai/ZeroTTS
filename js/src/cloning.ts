/**
 * Voice cloning: a reference clip becomes voice latents. A port of
 * `zerotts.cloning`, run in the worker.
 *
 *   24 kHz mono -> 48 kHz -> trim -> codec encoder -> codes -> voice encoder
 *
 * The two encoders (~185 MB) are fetched on the first clone, not with the model,
 * and their sessions are released afterwards: cloning is rare, and the memory is
 * worth more to synthesis.
 */

import * as ort from 'onnxruntime-web';

import { fetchWithCache, ProgressFn, totalBytes } from './cache';
import { trimSilence, upsample2x } from './reference';
import { ONNX_REPO, repoBaseUrl } from './repo';
import type { ZeroTTSBrowser } from './synthesizer';

const CODEC_REPO = 'OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX';
const CODEC_WEIGHTS = 'moss_audio_tokenizer_encode.data';

/** The voice encoder's fixed input width: 30 s at the codec's 12.5 Hz. */
const MAX_REF_FRAMES = 375;
/** Samples per codec frame, at 48 kHz. */
const FRAME_SIZE = 3840;

const SESSION_OPTIONS: ort.InferenceSession.SessionOptions = {
  executionProviders: ['wasm'],
  graphOptimizationLevel: 'all',
};

export interface CloneResult {
  /** The latents, flat: (1, n_voice_queries, d_model). */
  emb: Float32Array;
  /** What the voice encoder heard, decoded back from its codes. */
  preview: Float32Array;
}

async function runOnce(
  graph: ArrayBuffer, feeds: Record<string, ort.Tensor>, output: string,
  options: ort.InferenceSession.SessionOptions = {},
): Promise<ort.Tensor> {
  const session = await ort.InferenceSession.create(graph, { ...SESSION_OPTIONS, ...options });
  try {
    return (await session.run(feeds))[output] as ort.Tensor;
  } finally {
    await session.release();
  }
}

/** `wav` is mono at 24 kHz, whatever it was recorded at — see zerotts/cloning.py
 *  for why every reference goes through that rate. */
export async function cloneVoice(
  tts: ZeroTTSBrowser, wav: Float32Array, onProgress?: ProgressFn,
): Promise<CloneResult> {
  const speech = trimSilence(upsample2x(wav));
  if (!speech.some((s) => s !== 0)) throw new Error('đoạn ghi âm không có tiếng.');

  const urls = [
    `${repoBaseUrl(ONNX_REPO)}/onnx/voice_encoder.onnx`,
    `${repoBaseUrl(CODEC_REPO)}/moss_audio_tokenizer_encode.onnx`,
    `${repoBaseUrl(CODEC_REPO)}/${CODEC_WEIGHTS}`,
  ];
  const overall = { loaded: 0, total: await totalBytes(urls) };
  const files: ArrayBuffer[] = [];
  for (const url of urls) files.push(await fetchWithCache(url, onProgress, overall));
  const [voiceEncoder, codecEncoder, codecWeights] = files;

  // The codec is stereo: the mono clip goes on both channels.
  const length = Math.ceil(speech.length / FRAME_SIZE) * FRAME_SIZE;
  const stereo = new Float32Array(2 * length);
  stereo.set(speech, 0);
  stereo.set(speech, length);
  const codes = await runOnce(codecEncoder, {
    waveform: new ort.Tensor('float32', stereo, [1, 2, length]),
    input_lengths: new ort.Tensor('int32', Int32Array.of(length), [1]),
  }, 'audio_codes', { externalData: [{ path: CODEC_WEIGHTS, data: codecWeights }] });

  const K = tts.numCodebooks;
  const [, T, codebooks] = codes.dims as number[];
  const used = Math.min(T, MAX_REF_FRAMES);
  const frames = Array.from({ length: used }, (_, t) =>
    (codes.data as Int32Array).slice(t * codebooks, t * codebooks + K));

  const padded = new BigInt64Array(MAX_REF_FRAMES * K);
  frames.forEach((frame, t) => padded.set(BigInt64Array.from(frame, BigInt), t * K));
  const latents = await runOnce(voiceEncoder, {
    ref_codes: new ort.Tensor('int64', padded, [1, MAX_REF_FRAMES, K]),
    ref_lengths: new ort.Tensor('int64', BigInt64Array.of(BigInt(used)), [1]),
  }, 'voice_emb');

  const emb = Float32Array.from(latents.data as Float32Array);
  if (emb.length !== tts.nVoiceQueries * tts.dModel) {
    throw new Error('bộ mã hoá giọng không khớp với mô hình đang dùng.');
  }
  return { emb, preview: await tts.decodeFrames(frames) };
}
