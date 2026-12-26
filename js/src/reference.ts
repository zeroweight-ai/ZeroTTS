/**
 * Preparing a reference clip for cloning: a port of `zerotts.audio`'s
 * `resample_wav` (24 -> 48 kHz) and `trim_silence`.
 *
 * Both must match Python: a clip trimmed or resampled differently encodes to
 * different codes and clones slightly differently. test/reference.mjs checks.
 */

/** Modified Bessel function of the first kind, order 0 (for the Kaiser window). */
function i0(x: number): number {
  let sum = 1;
  let term = 1;
  for (let k = 1; term > sum * 1e-17; k++) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
  }
  return sum;
}

/** scipy.signal.resample_poly(wav, 2, 1): a Kaiser-windowed (beta 5) sinc. */
export function upsample2x(wav: Float32Array): Float32Array {
  const half = 20;
  const taps = Float64Array.from({ length: 2 * half + 1 }, (_, i) => {
    const x = (i - half) / 2;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    return sinc * i0(5 * Math.sqrt(1 - ((i - half) / half) ** 2));
  });
  const gain = 2 / taps.reduce((a, b) => a + b, 0);

  const out = new Float32Array(wav.length * 2);
  for (let i = 0; i < out.length; i++) {
    // Only even positions of the zero-stuffed input hold a sample.
    const first = Math.max(0, Math.ceil((i - half) / 2));
    const last = Math.min(wav.length - 1, Math.floor((i + half) / 2));
    let sum = 0;
    for (let n = first; n <= last; n++) sum += wav[n] * taps[i - 2 * n + half];
    out[i] = sum * gain;
  }
  return out;
}

/** Cut leading and trailing audio more than `topDb` below the loudest window. */
export function trimSilence(
  wav: Float32Array, topDb = 30, frame = 2048, hop = 512,
): Float32Array {
  if (wav.length < frame) return wav;
  const rms = Array.from({ length: 1 + Math.floor((wav.length - frame) / hop) }, (_, i) => {
    let sum = 0;
    for (let n = i * hop; n < i * hop + frame; n++) sum += wav[n] * wav[n];
    return Math.sqrt(sum / frame);
  });
  const peak = rms.reduce((a, b) => Math.max(a, b), 0);
  if (peak <= 0) return wav;
  const loud = (r: number) => 20 * Math.log10(Math.max(r, 1e-10) / peak) > -topDb;
  const start = rms.findIndex(loud) * hop;
  let last = rms.length - 1;
  while (!loud(rms[last])) last--;
  return wav.subarray(start, Math.min(wav.length, last * hop + frame));
}
