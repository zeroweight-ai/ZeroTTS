"""Audio I/O helpers — plain numpy + soundfile/scipy, no torch."""

from __future__ import annotations

from math import gcd

import numpy as np

SAMPLE_RATE = 48_000


def load_wav_mono(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a wav, downmix to mono, resample to ``target_sr``. Returns (T,) float32."""
    import soundfile as sf

    wav, sr = sf.read(path, always_2d=True)
    wav = wav.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        from scipy.signal import resample_poly

        g = gcd(target_sr, sr)
        wav = resample_poly(wav, target_sr // g, sr // g)
    return wav.astype(np.float32)


def resample_wav(wav: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Resample a 1-D float32 array, matching load_wav_mono's resampler."""
    if sr_from == sr_to:
        return wav.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(sr_from, sr_to)
    return resample_poly(wav, sr_to // g, sr_from // g).astype(np.float32)


def save_wav(audio: np.ndarray, path: str, sample_rate: int = SAMPLE_RATE) -> None:
    """Save a (..., T) float array (leading dims squeezed) as 16-bit PCM wav."""
    import soundfile as sf

    sf.write(path, np.asarray(audio).squeeze(), sample_rate, subtype="PCM_16")


def concat_with_silence(chunks: list[np.ndarray], silence_sec: float,
                        sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Join (1, T) or (T,) chunks with ``silence_sec`` of silence between them."""
    parts = [np.asarray(c).reshape(-1) for c in chunks if np.asarray(c).size]
    if not parts:
        return np.zeros((1, 0), dtype=np.float32)
    if silence_sec > 0 and len(parts) > 1:
        gap = np.zeros(int(silence_sec * sample_rate), dtype=np.float32)
        joined: list = []
        for i, p in enumerate(parts):
            if i:
                joined.append(gap)
            joined.append(p)
        parts = joined
    return np.concatenate(parts).astype(np.float32)[None, :]


def trim_silence(wav: np.ndarray, top_db: float = 30.0,
                 frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Trim leading/trailing silence from a 1-D waveform.

    A librosa.effects.trim-style trimmer written in plain numpy (librosa is not
    a dependency): slide a ``frame_length`` window every ``hop_length`` samples,
    take each window's RMS in dB relative to the loudest one, and keep
    everything between the first and last window within ``top_db`` of the peak.

    This is the trimmer reference audio for voice cloning goes through, and it
    matches how the training codes were extracted — a clip trimmed differently
    encodes to different codes and clones slightly differently.

    Returns the input unchanged when it is shorter than one window or
    effectively silent.
    """
    if len(wav) < frame_length:
        return wav
    n_frames = 1 + (len(wav) - frame_length) // hop_length
    if n_frames <= 0:
        return wav
    # Each window's sum of squares from a running sum: one pass over the clip
    # instead of gathering a (n_frames, frame_length) copy of it.
    csum = np.concatenate([[0.0], np.cumsum(np.square(wav, dtype=np.float64))])
    starts = hop_length * np.arange(n_frames)
    rms = np.sqrt(np.maximum(csum[starts + frame_length] - csum[starts], 0.0) / frame_length)
    peak = rms.max()
    if peak <= 0:
        return wav
    db = 20.0 * np.log10(np.maximum(rms, 1e-10) / peak)
    non_silent = np.nonzero(db > -top_db)[0]
    if len(non_silent) == 0:
        return wav
    start = int(non_silent[0]) * hop_length
    end = min(len(wav), int(non_silent[-1]) * hop_length + frame_length)
    trimmed = wav[start:end]
    return trimmed if len(trimmed) > 0 else wav
