"""Voice cloning tests.

The end-to-end ones need weights; the voice encoder comes from the same model
directory or repo (see zerotts.cloning), and they skip when it cannot be found.

    ZEROTTS_TEST_MODEL=/path/to/model pytest
"""

import numpy as np
import pytest

from zerotts.audio import trim_silence
from zerotts.cloning import (
    ANALYSIS_SAMPLE_RATE,
    prepare_reference,
    resolve_voice_encoder,
    safe_voice_name,
)


def test_safe_voice_name_sanitizes():
    assert safe_voice_name("Giọng của tôi") == "Giọng_của_tôi"
    assert safe_voice_name("a/b: c") == "ab_c"
    assert safe_voice_name("   ").startswith("voice_")
    assert safe_voice_name(None).startswith("voice_")


def test_trim_silence_keeps_the_speech():
    rng = np.random.default_rng(0)
    speech = rng.normal(0, 0.3, 24_000).astype(np.float32)
    padded = np.concatenate([np.zeros(48_000, np.float32), speech,
                             np.zeros(48_000, np.float32)])
    trimmed = trim_silence(padded)
    assert speech.size <= trimmed.size < padded.size


def test_trim_silence_passes_through_degenerate_input():
    # Shorter than one analysis window, and all-zero: both must come back
    # unchanged rather than empty — an empty clip reads as "nothing to clone".
    short = np.zeros(100, dtype=np.float32)
    assert trim_silence(short).size == short.size
    silent = np.zeros(96_000, dtype=np.float32)
    assert trim_silence(silent).size == silent.size


def _band_energy(wav, sr, lo, hi):
    spectrum = np.abs(np.fft.rfft(wav)) ** 2
    freqs = np.fft.rfftfreq(wav.size, 1 / sr)
    return float(spectrum[(freqs >= lo) & (freqs < hi)].sum())


@pytest.mark.parametrize("from_file", [False, True])
def test_reference_is_band_limited_through_24k(tmp_path, from_file):
    """Whatever it was recorded at, a reference reaches the codec at 48 kHz with
    nothing left above the 24 kHz stage's 12 kHz Nyquist."""
    import soundfile as sf

    sr = 44_100
    t = np.arange(sr * 2) / sr
    wav = (0.3 * np.sin(2 * np.pi * 440 * t)
           + 0.3 * np.sin(2 * np.pi * 16_000 * t)).astype(np.float32)
    src = wav
    if from_file:
        src = tmp_path / "ref.wav"
        sf.write(str(src), wav, sr)

    out, duration = prepare_reference(src, 48_000, sample_rate=sr)
    assert duration == pytest.approx(2.0, abs=0.01)
    assert out.size == pytest.approx(96_000, abs=4)
    voiced = _band_energy(out, 48_000, 300, 600)
    hiss = _band_energy(out, 48_000, ANALYSIS_SAMPLE_RATE // 2, 24_000)
    assert hiss < voiced * 1e-3


def test_reference_too_long_is_rejected():
    with pytest.raises(ValueError, match="at most"):
        prepare_reference(np.zeros(48_000 * 70, np.float32), 48_000)


@pytest.fixture(scope="session")
def voice_encoder(tts):
    try:
        return str(resolve_voice_encoder(
            None, tts.model_dir, repo_id=tts.hub_repo_id, revision=tts.hub_revision))
    except Exception as exc:  # noqa: BLE001 - missing locally and not downloadable
        pytest.skip(str(exc))


@pytest.mark.model
def test_clone_round_trips_through_a_voice_pack(tts, voice_encoder, tmp_path):
    """Clone a shipped voice's own preview clip, then check the pack loads, the
    latents land nearest the voice it was cloned from, and it synthesizes."""
    names = [n for n in tts.list_voices()
             if not tts.load_voice(n).meta.get("cloned")]
    source = next((n for n in names if tts.load_voice(n).preview_path), None)
    if source is None:
        pytest.skip("no preview clips to clone from")

    voice = tts.clone_voice(tts.load_voice(source).preview_path, name="test_clone",
                            voices_dir=tmp_path, voice_encoder=voice_encoder)
    assert voice.emb.shape == (1, tts.n_voice_queries, tts.d_model)
    assert np.isfinite(voice.emb).all()
    assert (tmp_path / "test_clone" / "voice.npz").exists()

    def cos(a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    to_source = cos(voice.emb, tts.load_voice(source).emb)
    others = [cos(voice.emb, tts.load_voice(n).emb) for n in names if n != source]
    assert not others or to_source > max(others), "clone is not nearest its own speaker"

    # Registered on this instance under its name, not only returned.
    assert "test_clone" in tts.list_voices()
    audio = tts.synthesize("Xin chào.", voice="test_clone")
    assert audio.shape[1] > tts.sample_rate * 0.2
    assert np.abs(audio).max() > 1e-3
