"""Voice cloning — a reference clip becomes a voice pack.

A voice in ZeroTTS is ``n_voice_queries`` latents prepended to the sequence
(zerotts.voices), and cloning is the one operation that *creates* them. Two
graphs, back to back, once per voice:

    audio ──decode @ 24 kHz──▶ resample to 48 kHz ──trim──▶ codec encoder
          ──codes──▶ voice_encoder.onnx ──▶ (1, Q, D) latents

That is the whole of it: no transcription, no candidate search, no scoring, no
gradient step. It costs about as much as generating a second of audio, and the
result is a few dozen KB written to disk as a voice pack that loads exactly like
the shipped ones.

Two graphs are needed, and neither is loaded for plain synthesis:

  * ``voice_encoder.onnx`` — published in the weights repo under ``onnx/`` but
    left out of the default download (it is ~140 MB); fetched from the same repo
    the first time something is cloned. ``voice_encoder=`` or
    ``$ZEROTTS_VOICE_ENCODER`` points at a local copy instead.
  * the MOSS codec's ENCODER graph, downloaded from OpenMOSS's ONNX repo on
    first use (zerotts.codec.MossCodecEncoder) — the codec vendored with the
    weights decodes only.

Why 24 kHz first. Every reference is decoded to 24 kHz and only then resampled
up to the codec's 48 kHz. The band-limiting is the point: references come from
phone and browser recorders whose content above 12 kHz is mostly encoder hiss
and sibilance, and the voice encoder is sensitive to it — two takes of the same
speaker embed further apart than they should. One 24 kHz stage puts every
reference, whatever it was recorded at, on the same footing and makes clones
noticeably more stable.

Clip length. The encoder's positional bias was trained at a fixed width —
``voice_max_ref_frames`` frames at the codec's 12.5 Hz, 30 s — and the graph is
traced at exactly that width, so shorter references are zero-padded and masked
off through ``ref_lengths`` while a longer one has its leading window used. More
reference is better up to that ceiling; 3 s already clones.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from . import hub
from . import voices as _voices
from .audio import resample_wav, save_wav, trim_silence
from .codec import MOSS_TOKENIZER_ONNX_REPO_ID, MossCodecEncoder
from .voices import Voice

# Long references are truncated to the encoder's window anyway; this cap is
# about not making someone wait while a podcast episode is decoded and resampled
# for the sake of its first 30 seconds.
MAX_REF_AUDIO_SEC = 60.0

# The rate every reference passes through on its way to the codec. See the
# module docstring: this is deliberate band-limiting, not a decode convenience.
ANALYSIS_SAMPLE_RATE = 24_000

# What the graph is traced at, when it does not say so itself.
DEFAULT_VOICE_MAX_REF_FRAMES = 375

VOICE_ENCODER_ENV = "ZEROTTS_VOICE_ENCODER"

# Long enough for a reference that decodes slowly, short enough that a
# pathological file cannot hang the caller.
_FFMPEG_TIMEOUT_SECONDS = 120


def default_voices_dir() -> Path:
    """Where cloned voices go: :data:`zerotts.voices.USER_VOICES_DIR`
    (``~/.zerotts/voices``, or ``$ZEROTTS_VOICES_HOME``).

    The same root installed voice zips land in, so a clone is found by every
    later ``ZeroTTS`` with no further step. Deliberately not the model directory
    — that is a Hugging Face cache entry, wiped and re-downloaded on a revision
    change, and a clone should outlive the weights it was made with.
    """
    return _voices.USER_VOICES_DIR


def resolve_voice_encoder(path: str | Path | None = None,
                          model_dir: str | Path | None = None,
                          repo_id: str | None = None,
                          revision: str | None = None,
                          cache_dir: str | None = None,
                          local_files_only: bool = False) -> Path:
    """Locate ``voice_encoder.onnx``, downloading it if needed.

    In order: the explicit ``path``, ``$ZEROTTS_VOICE_ENCODER``,
    ``<model_dir>/onnx/voice_encoder.onnx``, ``./checkpoints/voice_encoder.onnx``,
    and finally ``onnx/voice_encoder.onnx`` from the Hugging Face repo
    ``repo_id`` (when the model was loaded from one).
    """
    candidates = []
    if path:
        candidates.append(Path(path).expanduser())
    if os.environ.get(VOICE_ENCODER_ENV):
        candidates.append(Path(os.environ[VOICE_ENCODER_ENV]).expanduser())
    if model_dir:
        candidates.append(Path(model_dir) / hub.VOICE_ENCODER_FILE)
    candidates.append(Path("checkpoints") / "voice_encoder.onnx")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
        if candidate.is_dir() and (candidate / "voice_encoder.onnx").is_file():
            return candidate / "voice_encoder.onnx"

    if repo_id:
        return hub.download_voice_encoder(
            repo_id, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only)

    raise FileNotFoundError(
        "voice_encoder.onnx not found — voice cloning needs it. Looked at: "
        + ", ".join(str(c) for c in candidates)
        + f". Pass voice_encoder=<path>, set ${VOICE_ENCODER_ENV}, or load the "
        f"model with ZeroTTS.from_pretrained({hub.DEFAULT_REPO_ID!r}) so it can "
        "be downloaded."
    )


def safe_voice_name(name: str | None) -> str:
    """A file-system-safe pack directory name. Empty or all-punctuation input
    gets a generated one rather than an error — the UI has a text box here."""
    cleaned = re.sub(r"[^\w\- ]+", "", name or "", flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or f"voice_{uuid.uuid4().hex[:8]}"


# ── reference audio ──────────────────────────────────────────────────────────

def _decode_with_ffmpeg(path: Path) -> np.ndarray:
    """Mono float32 at ANALYSIS_SAMPLE_RATE via ffmpeg — the only path that reads
    m4a and MP4 containers, and the right one for files whose extension lies
    (an ``.mp3`` from an iOS or browser recorder is routinely MPEG-4 inside)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not installed")
    # `-map 0:a:0` keeps this to the first audio track: a QuickTime file can
    # carry cover art that `-vn` alone would still make ffmpeg complain about.
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
         "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(ANALYSIS_SAMPLE_RATE),
         "-c:a", "pcm_f32le", "-f", "f32le", "-"],
        capture_output=True,
        timeout=_FFMPEG_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"ffmpeg exited with {result.returncode}")
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)


def _decode_with_soundfile(path: Path) -> np.ndarray:
    """Same, through libsndfile: wav, flac, ogg, bare mp3 — so a host without
    ffmpeg still clones from those."""
    import soundfile as sf

    wav, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return resample_wav(wav.mean(axis=1), int(sr), ANALYSIS_SAMPLE_RATE)


def decode_reference(path: str | Path) -> np.ndarray:
    """Decode any audio file to mono float32 at ANALYSIS_SAMPLE_RATE (24 kHz).

    ffmpeg goes first because it demuxes containers properly; libsndfile is the
    fallback for what it genuinely owns.
    """
    path = Path(path).expanduser()
    errors = []
    for decode in (_decode_with_ffmpeg, _decode_with_soundfile):
        try:
            wav = decode(path)
        except Exception as exc:  # noqa: BLE001 - the next decoder gets a turn
            errors.append(f"{decode.__name__}: {exc}")
            continue
        if wav.size == 0:
            raise ValueError(f"{path.name} decoded to no audio.")
        return wav
    raise ValueError(
        f"Could not decode {path.name} (wav, flac, ogg and mp3 are read directly; "
        "m4a and other containers need ffmpeg on PATH). " + "; ".join(errors))


def prepare_reference(ref_audio: str | Path | np.ndarray, target_sr: int,
                      sample_rate: int | None = None) -> tuple:
    """Reference audio -> (mono float32 at ``target_sr``, duration in seconds).

    Always through ANALYSIS_SAMPLE_RATE first: a file is decoded straight to
    24 kHz, an array (at ``sample_rate``, default ``target_sr``) is resampled
    down to it — then both are resampled up to ``target_sr``.
    """
    if isinstance(ref_audio, (str, Path)):
        wav = decode_reference(ref_audio)
    else:
        wav = np.asarray(ref_audio, dtype=np.float32).reshape(-1)
        wav = resample_wav(wav, int(sample_rate or target_sr), ANALYSIS_SAMPLE_RATE)

    duration = wav.size / float(ANALYSIS_SAMPLE_RATE)
    if duration > MAX_REF_AUDIO_SEC + 0.5:
        raise ValueError(
            f"Reference audio is {duration:.1f}s long — at most "
            f"{MAX_REF_AUDIO_SEC:.0f} seconds, please.")
    return resample_wav(wav, ANALYSIS_SAMPLE_RATE, target_sr), duration


class VoiceCloner:
    """Turns reference audio into voice latents.

    Holds the two sessions cloning needs — the codec encoder and the voice
    encoder — so cloning several voices in a row loads them once. Built lazily
    by :meth:`ZeroTTS.cloner`; construct it directly only to control where the
    graphs come from.

    Args:
        tts: a loaded :class:`~zerotts.synthesizer.ZeroTTS` — its config decides
            how many codebooks are encoded and what latent shape is expected,
            and its decoder renders the reference preview.
        voice_encoder: path to ``voice_encoder.onnx`` (see
            :func:`resolve_voice_encoder` for what is searched by default).
        codec_encoder: directory or HF repo id for the codec's encoder graph.
    """

    def __init__(self, tts, voice_encoder: str | Path | None = None,
                 codec_encoder: str | Path = MOSS_TOKENIZER_ONNX_REPO_ID,
                 providers: list[str] | None = None,
                 intra_op_num_threads: int = 4):
        self._tts = tts
        self._torch_voice = None
        # With a torch device both networks run in PyTorch on that device
        # (zerotts.torch_cloning) — unless a specific ONNX voice encoder or
        # codec export was asked for, which only the ONNX path can honour.
        if (tts._torch is not None and voice_encoder is None
                and str(codec_encoder) == MOSS_TOKENIZER_ONNX_REPO_ID):
            self._init_torch()
            return

        import onnxruntime as ort

        self.voice_encoder_path = resolve_voice_encoder(
            voice_encoder, tts.model_dir,
            repo_id=tts.hub_repo_id, revision=tts.hub_revision,
            cache_dir=tts.hub_cache_dir, local_files_only=tts.hub_local_files_only)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = intra_op_num_threads
        sess_options.inter_op_num_threads = 1
        self.voice_encoder_sess = ort.InferenceSession(
            str(self.voice_encoder_path), sess_options=sess_options,
            providers=providers or tts.providers)

        # The reference width is baked into the graph's own input shape, so read
        # it there rather than assuming: an encoder traced at a different window
        # would otherwise be fed a wrongly sized tensor and fail deep in ORT.
        ref_shape = self.voice_encoder_sess.get_inputs()[0].shape
        self.voice_max_ref_frames = (
            int(ref_shape[1]) if isinstance(ref_shape[1], int)
            else DEFAULT_VOICE_MAX_REF_FRAMES)

        self.codec_encoder = MossCodecEncoder(
            codec_encoder, providers=providers or tts.providers,
            intra_op_num_threads=intra_op_num_threads,
            local_files_only=tts.hub_local_files_only)

    def _init_torch(self) -> None:
        from .hub import TORCH_WEIGHTS_FILE
        from .torch_cloning import TorchMossEncoder, load_voice_encoder

        engine = self._tts._torch
        with engine._on_device():
            self.codec_encoder = TorchMossEncoder(
                engine.device, local_files_only=self._tts.hub_local_files_only)
            self._torch_voice = load_voice_encoder(
                self._tts.model_dir, self._tts.config, engine.w.audio_embed,
                engine.device, weights_file=TORCH_WEIGHTS_FILE)
        self.voice_encoder_path = self._tts.model_dir / TORCH_WEIGHTS_FILE
        self.voice_encoder_sess = None
        self.voice_max_ref_frames = self._torch_voice.max_ref_frames

    # ── the two graphs ───────────────────────────────────────────────────────

    def encode_codes(self, ref_codes: np.ndarray) -> np.ndarray:
        """(1, T_ref, K) codec codes -> (1, n_voice_queries, d_model) latents."""
        width = self.voice_max_ref_frames
        n = min(int(ref_codes.shape[1]), width)
        if self._torch_voice is not None:
            if n == 0:
                raise ValueError("Reference encoded to zero frames — the clip is too short.")
            engine = self._tts._torch
            with engine._on_device():
                import torch

                codes = torch.as_tensor(np.asarray(ref_codes)[:, :n], device=engine.device)
                return self._torch_voice(codes).float().cpu().numpy()
        if n == 0:
            raise ValueError("Reference encoded to zero frames — the clip is too short.")
        padded = np.zeros((1, width, self._tts.num_codebooks), dtype=np.int64)
        padded[0, :n] = ref_codes[0, :n]
        (voice_emb,) = self.voice_encoder_sess.run(
            None, {"ref_codes": padded, "ref_lengths": np.array([n], dtype=np.int64)})
        voice_emb = voice_emb.astype(np.float32)
        if voice_emb.shape[1] != self._tts.n_voice_queries:
            raise ValueError(
                f"{self.voice_encoder_path.name} produces {voice_emb.shape[1]} voice "
                f"queries but this model uses {self._tts.n_voice_queries} — the "
                f"encoder belongs to different weights.")
        return voice_emb

    def encode_wav(self, wav: np.ndarray) -> tuple:
        """Mono waveform at the codec's sample rate -> (latents, used_codes).

        Expects audio that has already been through :func:`prepare_reference`.
        ``used_codes`` is (1, T_used, K) — the codes the voice encoder actually
        read, truncated to its window. Decoding them back is what the preview
        wav is: exactly what the encoder saw, codec loss and all.
        """
        wav = trim_silence(np.asarray(wav, dtype=np.float32).reshape(-1))
        if wav.size == 0 or not np.any(wav):
            raise ValueError("Reference audio is silent — nothing to clone.")
        codes = self.codec_encoder.encode(wav, num_quantizers=self._tts.num_codebooks)
        n_used = min(int(codes.shape[1]), self.voice_max_ref_frames)
        used_codes = codes[:, :n_used, :]
        return self.encode_codes(used_codes), used_codes

    def encode_wavs(self, wavs: list) -> list:
        """Several references (each through :func:`prepare_reference`) ->
        a list of (1, Q, D) latents. On a torch device the codec and voice
        encoders each run once for the whole list; elsewhere one by one."""
        from concurrent.futures import ThreadPoolExecutor

        def trim(wav):
            w = trim_silence(np.asarray(wav, dtype=np.float32).reshape(-1))
            if w.size == 0 or not np.any(w):
                raise ValueError("Reference audio is silent — nothing to clone.")
            return w

        # numpy releases the GIL in the trimmer's heavy parts.
        with ThreadPoolExecutor(min(8, max(1, len(wavs)))) as pool:
            trimmed = list(pool.map(trim, wavs))
        if self._torch_voice is None:
            return [self.encode_codes(self.codec_encoder.encode(
                w, num_quantizers=self._tts.num_codebooks)[:, :self.voice_max_ref_frames])
                for w in trimmed]
        import torch

        engine = self._tts._torch
        with engine._on_device():
            codes = self.codec_encoder.encode_many(trimmed, num_quantizers=self._tts.num_codebooks)
            width = min(self.voice_max_ref_frames, max(c.shape[1] for c in codes))
            lengths = [min(c.shape[1], width) for c in codes]
            if min(lengths) == 0:
                raise ValueError("Reference encoded to zero frames — the clip is too short.")
            batch = torch.zeros(len(codes), width, self._tts.num_codebooks,
                                dtype=torch.long, device=engine.device)
            for i, (c, n) in enumerate(zip(codes, lengths)):
                batch[i, :n] = c[0, :n]
            embs = self._torch_voice(batch, torch.tensor(lengths, device=engine.device))
            embs = embs.float().cpu().numpy()
        return [embs[i:i + 1] for i in range(len(codes))]

    # ── the public operation ─────────────────────────────────────────────────

    def clone(
        self,
        ref_audio: str | Path | np.ndarray,
        name: str | None = None,
        voices_dir: str | Path | None = None,
        display_name: str | None = None,
        language: str = "vi",
        tags: list | None = None,
        description: str = "",
        write_preview: bool = True,
        sample_rate: int | None = None,
    ) -> Voice:
        """Clone the speaker in ``ref_audio`` and save a voice pack.

        Args:
            ref_audio: path to an audio file (wav, mp3, flac, ogg; m4a and other
                containers with ffmpeg installed), or a mono float array.
            name: pack directory name; sanitized, and generated if empty.
            voices_dir: root to write under (default :func:`default_voices_dir`).
            display_name, language, tags, description: written to ``meta.json``,
            which is what the voice picker shows.
            write_preview: also write ``preview.wav`` — the reference window
                decoded back from the codes the encoder consumed.
            sample_rate: rate of an array ``ref_audio`` (default: the model's).

        Returns the loaded :class:`~zerotts.voices.Voice`, ready to pass
        straight to ``synthesize(voice=...)``.

        Overwrites an existing pack of the same name; that is what re-cloning a
        voice with a better clip means.
        """
        t0 = time.perf_counter()
        wav, duration = prepare_reference(
            ref_audio, self.codec_encoder.sample_rate, sample_rate=sample_rate)
        voice_emb, used_codes = self.encode_wav(wav)

        voice_name = safe_voice_name(name)
        root = Path(voices_dir).expanduser() if voices_dir is not None else default_voices_dir()
        vdir = root / voice_name
        vdir.mkdir(parents=True, exist_ok=True)

        # Through an open handle so numpy does not append a second ".npz".
        with open(vdir / "voice.npz", "wb") as f:
            np.savez(f,
                     n_voice_queries=np.int64(self._tts.n_voice_queries),
                     voice_emb=voice_emb)
        # The browser demo reads raw float32 rather than parsing a zip.
        voice_emb.astype("<f4").tofile(vdir / "voice.bin")

        preview_path = vdir / "preview.wav"
        if write_preview:
            save_wav(self._tts.codec.decode(used_codes.transpose(0, 2, 1)),
                     str(preview_path), self._tts.sample_rate)

        n_used = int(used_codes.shape[1])
        used_sec = n_used / self.codec_encoder.frame_rate
        meta = {
            "display_name": display_name or voice_name,
            "language": language,
            "tags": list(tags or ["cloned"]),
            "description": description,
            "cloned": True,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ref_audio_duration_sec": round(float(duration), 2),
            "ref_sec_encoded": round(float(used_sec), 2),
            "ref_frames_encoded": n_used,
            "n_voice_queries": int(self._tts.n_voice_queries),
            "clone_time_sec": round(time.perf_counter() - t0, 2),
        }
        (vdir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        return Voice(name=voice_name, emb=voice_emb, meta=meta,
                     preview_path=str(preview_path) if write_preview else None)
