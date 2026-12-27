"""ZeroTTS inference — onnxruntime + numpy, and optionally PyTorch on a GPU.

On the CPU, the default, there is no PyTorch anywhere: three ONNX graphs
and a two-level autoregressive loop:

  1. ``text_encoder.onnx`` — the text ids become encoder states, once per
     utterance. Also returns the ``<soa>`` control embedding.
  2. ``prefix_step.onnx`` — advances the global (time-axis) transformer. Called
     once to build the ``[voice | soa]`` prefix from an empty KV cache, then once
     per generated frame with T=1. Same graph, same session, different shapes.
  3. ``local_frame_decode.onnx`` — decodes one whole frame: the control channel
     (continue vs. stop) plus all K codebooks, with the embeddings, CFG mixing,
     and sampling fused into the graph.

So two onnxruntime calls per audio frame. Frames come out at 12.5 Hz and are
decoded to a waveform by the vendored MOSS codec decoder (see zerotts.codec).

``device="cuda"`` swaps the three graphs for the same network in PyTorch
(zerotts.torch_backend), and the codec for its PyTorch port
(zerotts.torch_codec). The loop, the sampling arithmetic and the voices are
shared, so everything below reads the same for both.

Speaker conditioning
────────────────────
A voice is ``n_voice_queries`` latents prepended to the sequence, and that is
all of it: no reference transcript, no in-context audio prompt, no teacher-forced
frames. The latents come from a precomputed voice pack (zerotts.voices) or,
with no voice at all, from the model's learned unconditional prefix
(``null_voice_emb.npy``) — which is also the branch CFG guides away from.

New latents are created from a reference clip by :meth:`ZeroTTS.clone_voice`
(zerotts.cloning), which needs two graphs synthesis never loads: the voice
encoder, and the codec's encoder half. Both are fetched on first use; cloning is
a one-off cost per voice and generation never touches either.

Sampling
────────
Temperature / top-k / top-p and a per-codebook repetition penalty all happen
*inside* ``local_frame_decode.onnx``, not out here. This runtime feeds it fresh
random draws and a ``seen_mask`` — a dense (1, K, codebook_size) bool array
standing in for a per-codebook history set, since a graph cannot carry
variable-length state between calls — and mutates that mask in place after each
sampled frame.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from . import cloning as _cloning
from . import hub
from . import voices as _voices
from .audio import save_wav
from .codec import MossCodecDecoder
from .tokenizer import load_tokenizer

DEFAULT_MAX_FRAMES = 1500


def resolve_device(device: str) -> str:
    """``"auto"`` -> ``"cuda"`` or ``"cpu"``; anything else is checked and returned.

    "auto" falls back to the CPU quietly, including when torch is not installed.
    An explicit GPU that cannot be used is an error: the caller asked for it.
    """
    if device == "cpu":
        return device
    try:
        import safetensors  # noqa: F401
        import torch
    except ImportError as e:
        if device == "auto":
            return "cpu"
        raise ImportError(
            f"device={device!r} runs on PyTorch, which is not installed. "
            'Run: pip install "zerotts[torch]"') from e

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    parsed = torch.device(device)
    if parsed.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r}, but this PyTorch ({torch.__version__}) finds no CUDA GPU. "
            "Check `nvidia-smi`, and that torch is a CUDA build "
            "(https://pytorch.org/get-started/locally/) — or use device=\"cpu\".")
    if parsed.type == "cuda" and parsed.index is not None:
        count = torch.cuda.device_count()
        if parsed.index >= count:
            raise RuntimeError(
                f"device={device!r}, but there {'is' if count == 1 else 'are'} only "
                f"{count} CUDA GPU{'' if count == 1 else 's'} (cuda:0"
                f"{f' to cuda:{count - 1}' if count > 1 else ''}).")
    return device


def _weights_for(device: str) -> str:
    return "onnx" if device == "cpu" else "torch"


class ZeroTTS:
    """ZeroTTS synthesizer.

    Prefer :meth:`from_pretrained`. The constructor takes an already-resolved
    local directory.
    """

    def __init__(
        self,
        model_dir: str | Path,
        providers: list[str] | None = None,
        intra_op_num_threads: int = 4,
        codec_intra_op_num_threads: int | None = None,
        warmup: bool = True,
        voice_encoder: str | Path | None = None,
        device: str = "cpu",
    ):
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.device = resolve_device(device)
        # `providers` is for the ONNX graphs: all of them on the CPU, and with a
        # torch device only the cloning encoders.
        self.providers = providers or ["CPUExecutionProvider"]
        config = hub.load_config(model_dir, weights=_weights_for(self.device))
        self.config = config

        self._torch = None
        if self.device == "cpu":
            self._load_onnx(intra_op_num_threads)
        else:
            from .torch_backend import TorchEngine

            self._torch = TorchEngine(model_dir, config, self.device)

        self.num_codebooks = int(config["num_codebooks"])
        self.codebook_size = int(config["codebook_size"])
        self.d_model = int(config["d_model"])
        self.n_layers = int(config["n_layers"])
        self.n_heads = int(config["n_heads"])
        self.d_head = self.d_model // self.n_heads
        self.n_voice_queries = int(config.get("n_voice_queries", 0))
        self.sample_rate = int(config.get("sample_rate", 48_000))
        self.frame_rate = float(config.get("codec_frame_rate", 12.5))
        special = config["special_tokens"]
        self.slot_id = int(special["<slot>"])
        self.eoa_id = int(special["<eoa>"])
        self.soa_id = int(special["<soa>"])

        self.tokenizer = load_tokenizer(config, model_dir)
        self.null_voice_emb = np.load(model_dir / "null_voice_emb.npy").astype(np.float32)

        n_codec_threads = (codec_intra_op_num_threads
                           if codec_intra_op_num_threads is not None else intra_op_num_threads)
        if self._torch is not None:
            # On a GPU the ONNX codec on the CPU would be the slowest stage by
            # far; the same decoder in PyTorch runs next to the model.
            from .torch_codec import TorchCodecDecoder

            self.codec = TorchCodecDecoder(model_dir / "onnx" / "codec", self._torch.device)
        else:
            self.codec = MossCodecDecoder(
                model_dir / "onnx" / "codec",
                providers=self.providers,
                intra_op_num_threads=n_codec_threads,
            )

        self.voices_root = model_dir / "voices"
        # Voice packs from outside the model directory, name -> directory. Kept
        # separate from `voices_root` rather than copied into it: the model
        # directory is a cache of a read-only repo, and writing a user's voice
        # into it would be wiped by the next re-download.
        #
        # Seeded from the install directory, so a voice added once is simply
        # there on every later run — the zip is dropped in once, not on every
        # start. Unvalidated at this point: these may predate a model change,
        # and refusing to construct because of an old voice would be absurd;
        # `load_voice` is where the shape is checked.
        self._extra_voices: dict[str, Path] = _voices.installed_voices()

        # Cloning state, all lazy (see `cloner`). The hub source is filled in by
        # `from_pretrained`, so the voice encoder can be fetched from the same
        # repo and revision the rest of the model came from.
        self._voice_encoder_path = voice_encoder
        self._cloner = None
        self.hub_repo_id: str | None = None
        self.hub_revision: str | None = None
        self.hub_cache_dir: str | None = None
        self.hub_local_files_only = False
        if warmup:
            self.warmup()

    # ── construction ─────────────────────────────────────────────────────────

    def _load_onnx(self, intra_op_num_threads: int) -> None:
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = intra_op_num_threads
        sess_options.inter_op_num_threads = 1

        def _session(name: str):
            return ort.InferenceSession(
                str(self.model_dir / "onnx" / name),
                sess_options=sess_options,
                providers=self.providers,
            )

        self.prefix_step_sess = _session("prefix_step.onnx")
        self.local_frame_decode_sess = _session("local_frame_decode.onnx")
        self.text_encoder_sess = _session("text_encoder.onnx")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path = hub.DEFAULT_REPO_ID,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        device: str = "cpu",
        **kwargs,
    ) -> ZeroTTS:
        """Load from a Hugging Face repo id or a local directory.

            tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")
            tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS", device="cuda")

        ``device``: ``"cpu"`` runs the ONNX graphs; ``"cuda"`` (or ``"cuda:1"``)
        runs the PyTorch weights and needs ``pip install "zerotts[torch]"``;
        ``"auto"`` is ``"cuda"`` where that would work and ``"cpu"`` elsewhere.
        Only the weights the device needs are downloaded.
        """
        # Before the download: a device that cannot work should not cost 900 MB.
        device = resolve_device(device)
        model_dir = hub.resolve_model_dir(
            model_id, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, weights=_weights_for(device))
        tts = cls(model_dir, device=device, **kwargs)
        if not Path(model_id).expanduser().is_dir():
            tts.hub_repo_id = str(model_id)
            tts.hub_revision = revision
            tts.hub_cache_dir = cache_dir
            tts.hub_local_files_only = local_files_only
        return tts

    def warmup(self) -> None:
        """Push one dummy request through every session on the hot path, so lazy
        allocator and thread-pool setup lands here instead of skewing the first
        real call's time-to-first-audio. The text encoder is included because it
        is on the critical path for TTFA even though it runs once per utterance."""
        text_ids = np.zeros((1, 1), dtype=np.int64)
        txt_lengths = np.ones(1, dtype=np.int64)
        h, packed_kv, full_valid, cross_kv, text_valid = self._prefix_step_init(
            text_ids, txt_lengths, self.null_voice_emb)
        seen = np.zeros((1, self.num_codebooks, self.codebook_size), dtype=bool)
        _ctrl, codes = self._local_decode_frame(
            h, forbid_eoa=True, text_temperature=1.0, text_topk=50,
            audio_temperature=0.8, audio_topk=25, audio_topp=0.95,
            audio_repetition_penalty=1.2, seen_mask=seen, cfg_scale=1.0, state=packed_kv)
        self._prefix_step_frame(
            codes[:, None, :], np.array([0], dtype=np.int64), packed_kv, full_valid,
            n_voice=self.null_voice_emb.shape[1],
            cross_kv=cross_kv, text_valid=text_valid)

    # ── voices ───────────────────────────────────────────────────────────────

    def add_voices(self, path: str | Path) -> list:
        """Make the voice(s) at ``path`` available. Returns the names added.

        ``path`` is whichever of these the user has:

        * **the downloaded zip** — the usual case. It is unpacked into
          :data:`zerotts.voices.USER_VOICES_DIR` and stays there, so this is a
          one-time step: later runs find the voice without being told.
        * a pack directory (one holding a ``voice.npz``), or a directory of
          them. Used where they already are, not copied.

        Added voices SHADOW bundled ones of the same name: someone who adds a
        voice called ``maichi`` means theirs, and silently generating in the
        shipped one instead would be the worse surprise.
        """
        path = Path(path).expanduser()
        if path.is_file():
            packs = _voices.install_voice_zip(path)
        else:
            packs = _voices.discover_packs(path)
            if not packs:
                raise FileNotFoundError(
                    f"no voice pack in {path} — expected the downloaded .zip, a "
                    "directory with a voice.npz in it, or a directory of those")

        # Validated eagerly. A pack built for different weights is a real and
        # quiet failure mode (right dtype, right rank, wrong model), and finding
        # out here beats finding out mid-generation.
        try:
            for name, vdir in packs.items():
                _voices.load_voice_dir(vdir, name, expect_queries=self.n_voice_queries)
        except Exception:
            # An installed-but-unusable voice would come back on every later run
            # and have to be rejected again. Undo the install rather than leave
            # that behind; a pack used where it lies is left alone.
            if path.is_file():
                for vdir in packs.values():
                    shutil.rmtree(vdir, ignore_errors=True)
            raise

        self._extra_voices.update(packs)
        return list(packs)

    def add_voices_dir(self, path: str | Path) -> list:
        """Deprecated alias for :meth:`add_voices`, which now also takes the
        downloaded zip directly."""
        return self.add_voices(path)

    def list_voices(self) -> list:
        """Names of every voice this instance can use: the packs bundled with
        these weights, plus anything installed or added with :meth:`add_voices`."""
        return sorted(set(_voices.list_voices(self.voices_root)) | set(self._extra_voices))

    def load_voice(self, name: str) -> _voices.Voice:
        vdir = self._extra_voices.get(name)
        if vdir is not None:
            return _voices.load_voice_dir(vdir, name, expect_queries=self.n_voice_queries)
        return _voices.load_voice(self.voices_root, name, expect_queries=self.n_voice_queries)

    # ── cloning ──────────────────────────────────────────────────────────────

    def cloner(self, voice_encoder: str | Path | None = None) -> _cloning.VoiceCloner:
        """The lazily built :class:`~zerotts.cloning.VoiceCloner`.

        Lazy because it loads two graphs synthesis never needs — both downloaded
        on first use — so an install that only speaks text pays nothing for
        cloning being available. Kept for later calls; naming a different
        ``voice_encoder`` rebuilds it.
        """
        wanted = voice_encoder or self._voice_encoder_path
        if self._cloner is None or wanted != self._voice_encoder_path:
            self._cloner = _cloning.VoiceCloner(
                self, voice_encoder=wanted, providers=self.providers)
            self._voice_encoder_path = wanted
        return self._cloner

    def clone_voice(self, ref_audio, name: str | None = None, **kwargs) -> _voices.Voice:
        """Clone the speaker in ``ref_audio`` into a reusable voice pack.

            voice = tts.clone_voice("speaker.wav", name="minhanh")
            tts.save_audio(tts.synthesize("Xin chào.", voice="minhanh"), "out.wav")

        ``ref_audio`` is an audio file path or a mono float array (at
        ``sample_rate=``, default ``self.sample_rate``); 3 to 30 seconds of
        clean speech is the useful range. The pack is written under
        :data:`zerotts.voices.USER_VOICES_DIR` (or ``voices_dir=``) and shows up
        in :meth:`list_voices` from then on, including in new processes.

        See :meth:`zerotts.cloning.VoiceCloner.clone` for the other keyword
        arguments, and that module's docstring for the audio pipeline.
        """
        voice_encoder = kwargs.pop("voice_encoder", None)
        voices_dir = Path(kwargs.pop("voices_dir", None) or _cloning.default_voices_dir())
        voice = self.cloner(voice_encoder=voice_encoder).clone(
            ref_audio, name=name, voices_dir=voices_dir, **kwargs)
        self._extra_voices[voice.name] = voices_dir.expanduser() / voice.name
        return voice

    def resolve_voice(self, voice: str | _voices.Voice | np.ndarray | None) -> np.ndarray:
        """Latents to condition on, from a name, a Voice, a raw array, or None.

        None means the learned unconditional prefix — the model then picks a
        voice itself, and it will not be stable across calls.
        """
        if voice is None:
            return self.null_voice_emb
        if isinstance(voice, np.ndarray):
            emb = voice.astype(np.float32)
            return emb[None, :, :] if emb.ndim == 2 else emb
        if isinstance(voice, _voices.Voice):
            return voice.emb
        return self.load_voice(str(voice)).emb

    # ── prefix_step.onnx (cold start + per-frame step share one session) ──────

    def _prefix_step_init(self, text_ids: np.ndarray, txt_lengths: np.ndarray,
                          voice_emb: np.ndarray):
        """Cold start: build the [voice | soa] prefix from an empty KV cache.

        With a torch device, ``packed_kv`` is the engine's own state for the
        utterance and the last three values are None: it holds them itself.

        ``voice_emb`` (B, V, d) sets the batch — B=1 normally, B=2 for CFG
        ([conditional; unconditional]). text_ids is broadcast to match, since
        only the voice differs between guidance branches.

        Returns (h (B, d) predicting frame 0, packed_kv, full_valid,
        cross_kv, text_valid).
        """
        if self._torch is not None:
            return (*self._torch.start(text_ids, voice_emb), None, None, None)

        B = voice_emb.shape[0]
        V = voice_emb.shape[1]
        L = text_ids.shape[1]
        if text_ids.shape[0] != B:
            text_ids = np.broadcast_to(text_ids, (B, L))
            txt_lengths = np.broadcast_to(txt_lengths, (B,))
        # The encoder also returns cross_kv: every decoder layer's
        # cross-attention K and V over this text, already projected, QK-normed
        # and RoPE-rotated. They cannot change within an utterance, so
        # prefix_step takes them precomputed instead of re-deriving both
        # projections from text_states on every frame. text_states itself is no
        # longer fed anywhere; it is returned for inspection only.
        _text_states, text_valid, soa_embed, cross_kv = self.text_encoder_sess.run(
            None,
            {"text_ids": np.ascontiguousarray(text_ids),
             "txt_lengths": np.ascontiguousarray(txt_lengths)},
        )
        external_embed = np.concatenate(
            [voice_emb.astype(np.float32), soa_embed.astype(np.float32)], axis=1)
        T = V + 1
        hidden, packed_kv, full_valid = self.prefix_step_sess.run(
            None,
            {
                "external_embed": external_embed,
                "use_external_embed": np.ones((B, T), dtype=bool),
                "frame_codes": np.zeros((B, T, self.num_codebooks), dtype=np.int64),
                "new_pos": np.tile(np.arange(T, dtype=np.int64), (B, 1)),
                "new_valid": np.ones((B, T), dtype=bool),
                "packed_kv": np.zeros(
                    (self.n_layers, 2, B, self.n_heads, 0, self.d_head), dtype=np.float32),
                "new_bidirectional": np.concatenate(
                    [np.ones((B, V), dtype=bool), np.zeros((B, 1), dtype=bool)], axis=1),
                "past_valid": np.zeros((B, 0), dtype=bool),
                "cross_kv": cross_kv,
                "text_valid": text_valid,
            },
        )
        return hidden[:, -1, :], packed_kv, full_valid, cross_kv, text_valid

    def _prefix_step_frame(self, frame_codes: np.ndarray, frame_index: np.ndarray,
                           packed_kv: np.ndarray, full_valid: np.ndarray, n_voice: int = 0,
                           cross_kv=None, text_valid=None):
        """Advance the global transformer by one frame (T=1, S_past = cache len).

        ``n_voice`` shifts the position id: the voice block occupies logical
        positions 0..V-1, so audio frame t sits at V + 1 + t. Getting this wrong
        does not raise — it silently offsets every RoPE position.

        The frame is tiled across the guidance batch: one sampled frame is the
        history BOTH branches continue from.
        """
        if self._torch is not None:
            return self._torch.advance(frame_codes[:, 0], packed_kv), packed_kv, None

        B = packed_kv.shape[2]
        if frame_codes.shape[0] != B:
            frame_codes = np.broadcast_to(frame_codes, (B,) + frame_codes.shape[1:])
        new_pos = (n_voice + 1 + frame_index).astype(np.int64)
        new_pos = np.tile(new_pos.reshape(1, 1), (B, 1))
        hidden, new_packed_kv, new_full_valid = self.prefix_step_sess.run(
            None,
            {
                "external_embed": np.zeros((B, 1, self.d_model), dtype=np.float32),
                "use_external_embed": np.zeros((B, 1), dtype=bool),
                "frame_codes": np.ascontiguousarray(frame_codes),
                "new_pos": new_pos,
                "new_valid": np.ones((B, 1), dtype=bool),
                "packed_kv": packed_kv,
                "past_valid": full_valid,
                "cross_kv": cross_kv,
                "new_bidirectional": np.zeros((B, 1), dtype=bool),
                "text_valid": text_valid,
            },
        )
        return hidden[:, -1, :], new_packed_kv, new_full_valid

    # ── frame generation ─────────────────────────────────────────────────────

    def _local_decode_frame(self, h, forbid_eoa, text_temperature, text_topk,
                            audio_temperature, audio_topk, audio_topp,
                            audio_repetition_penalty, seen_mask, cfg_scale=1.0, state=None):
        """Decode one frame from the global hidden — one call to the fused graph.

        h is (1, d) with no guidance, (2, d) = [conditional; unconditional] with
        it; the graph samples once either way, so seen_mask, the random draws,
        and the outputs all stay batch 1.

        Returns (ctrl_id, codes (1, K)). ``codes`` comes back even when the
        control channel said <eoa>: those codes were sampled from the same global
        hidden and are the model's own trailing frame, which the caller may keep.
        """
        K = self.num_codebooks
        text_topk = text_topk if text_topk and text_topk > 0 else self.codebook_size
        audio_topk = audio_topk if audio_topk and audio_topk > 0 else self.codebook_size
        # Drawn here, in this order, so a seed means the same thing on any device.
        ctrl_random_u = np.random.random(1).astype(np.float32)
        audio_random_u = np.random.random((1, K)).astype(np.float32)

        if self._torch is not None:
            # `state` is the engine's; it keeps the repetition history there.
            is_eoa, codes = self._torch.decode_frame(
                h, state, forbid_eoa=bool(forbid_eoa),
                text_temperature=text_temperature, text_topk=text_topk,
                audio_temperature=audio_temperature, audio_topk=audio_topk,
                audio_topp=audio_topp, audio_repetition_penalty=audio_repetition_penalty,
                cfg_scale=cfg_scale, ctrl_random_u=ctrl_random_u,
                audio_random_u=audio_random_u)
            return (self.eoa_id if is_eoa else self.slot_id), codes

        is_eoa, codes = self.local_frame_decode_sess.run(
            None,
            {
                "global_hidden": h.astype(np.float32, copy=False),
                "forbid_eoa": np.array([bool(forbid_eoa)], dtype=bool),
                "text_temperature": np.array([text_temperature], dtype=np.float32),
                "text_topk": np.array([text_topk], dtype=np.int64),
                "audio_temperature": np.array([audio_temperature], dtype=np.float32),
                "audio_topk": np.array([audio_topk], dtype=np.int64),
                "audio_topp": np.array([audio_topp], dtype=np.float32),
                "audio_repetition_penalty": np.array(
                    [audio_repetition_penalty], dtype=np.float32),
                "seen_mask": seen_mask,
                "ctrl_random_u": ctrl_random_u,
                "audio_random_u": audio_random_u,
                "cfg_scale": np.array([cfg_scale], dtype=np.float32),
            },
        )
        codes = codes.astype(np.int64)
        for c in range(K):
            seen_mask[0, c, codes[0, c]] = True
        return (self.eoa_id if bool(is_eoa.reshape(-1)[0]) else self.slot_id), codes

    def _generate_frames(self, text, min_frames, max_frames, voice_emb=None,
                         cfg_scale=1.0, text_temperature=1.0, text_topk=50,
                         audio_temperature=0.8, audio_topk=25, audio_topp=0.95,
                         audio_repetition_penalty=1.2, eoa_extra_frames=1,
                         timing=None):
        """Generator yielding one (1, num_codebooks) int64 frame at a time.

        ``eoa_extra_frames``: how many frames sampled at and after <eoa> to KEEP.
        The control channel and the audio channels are decoded from the same
        global hidden, so when <eoa> fires that frame's codes already exist — and
        they are the model's own trailing silence. Discarding them cuts the
        waveform the instant the last phone ends, clipping its release and
        butting it against whatever comes next. <eoa> is forbidden for those tail
        frames so they are real audio rather than an immediate re-stop.
        """
        t_total0 = time.perf_counter() if timing is not None else None

        if voice_emb is None:
            voice_emb = self.null_voice_emb
        if cfg_scale > 1.0:
            voice_emb = np.concatenate([voice_emb, self.null_voice_emb], axis=0)
        n_voice = voice_emb.shape[1]

        text_ids = self.tokenizer(text)[None, :].astype(np.int64)
        txt_lengths = np.array([text_ids.shape[1]], dtype=np.int64)

        t_ttft0 = time.perf_counter() if timing is not None else None
        h, packed_kv, full_valid, cross_kv, text_valid = self._prefix_step_init(
            text_ids, txt_lengths, voice_emb)

        step_times = [] if timing is not None else None
        n_frames = 0
        first_logged = False
        t = 0
        seen_mask = np.zeros((1, self.num_codebooks, self.codebook_size), dtype=bool)
        tail_left = None  # None until <eoa>, then a countdown of tail frames to keep

        while True:
            t_step0 = time.perf_counter() if timing is not None else None

            ctrl, codes = self._local_decode_frame(
                h, forbid_eoa=(t < min_frames or tail_left is not None),
                text_temperature=text_temperature, text_topk=text_topk,
                audio_temperature=audio_temperature, audio_topk=audio_topk,
                audio_topp=audio_topp,
                audio_repetition_penalty=audio_repetition_penalty,
                seen_mask=seen_mask, cfg_scale=cfg_scale, state=packed_kv)
            if tail_left is None and ctrl == self.eoa_id:
                tail_left = max(0, int(eoa_extra_frames))
            if (tail_left is not None and tail_left <= 0) or t >= max_frames:
                break

            if timing is not None:
                step_times.append(time.perf_counter() - t_step0)
                if not first_logged:
                    timing["time_to_first_frame"] = time.perf_counter() - t_ttft0
                    first_logged = True
            n_frames += 1
            yield codes

            if tail_left is not None:
                tail_left -= 1
                if tail_left <= 0:
                    break  # don't pay for a step whose output is discarded

            h, packed_kv, full_valid = self._prefix_step_frame(
                codes[:, None, :], np.array([t], dtype=np.int64), packed_kv, full_valid,
                n_voice=n_voice, cross_kv=cross_kv, text_valid=text_valid)
            t += 1

        if timing is not None:
            timing["frame_step_times"] = step_times
            timing["n_frames"] = n_frames
            timing["total_time"] = time.perf_counter() - t_total0

    # ── public API ───────────────────────────────────────────────────────────

    def synthesize(self, text: str, voice=None, cfg_scale: float = 1.0,
                   text_temperature: float = 1.0, text_topk: int = 50,
                   audio_temperature: float = 0.8, audio_topk: int = 25,
                   audio_topp: float = 0.95, audio_repetition_penalty: float = 1.2,
                   min_frames: int = 4, max_frames: int = DEFAULT_MAX_FRAMES,
                   eoa_extra_frames: int = 1, timing: dict | None = None) -> np.ndarray:
        """Synthesize ``text``. Returns (1, T) float32 at ``self.sample_rate``.

        voice: a voice name, a :class:`~zerotts.voices.Voice`, a latent array, or
            None for the model's unconditional voice.
        cfg_scale: >1 doubles the per-frame cost and pushes the output toward the
            voice's identity. 1.0 (default) computes no unconditional branch.
        audio_repetition_penalty: 1.2 is the benchmarked default; 1.0 measurably
            raises WER and leaves more dead air.
        """
        voice_emb = self.resolve_voice(voice)
        frames = list(self._generate_frames(
            text, min_frames, max_frames, voice_emb=voice_emb, cfg_scale=cfg_scale,
            text_temperature=text_temperature, text_topk=text_topk,
            audio_temperature=audio_temperature, audio_topk=audio_topk,
            audio_topp=audio_topp, audio_repetition_penalty=audio_repetition_penalty,
            eoa_extra_frames=eoa_extra_frames, timing=timing))

        if not frames:
            return np.zeros((1, 0), dtype=np.float32)
        codes_out = np.stack(frames, axis=1)[0].transpose(1, 0)  # (K, T_gen)
        return self.codec.decode(codes_out[None, :, :])

    def synthesize_batch(self, texts: list, voice=None, batch_size: int = 32,
                         text_temperature: float = 1.0, text_topk: int = 50,
                         audio_temperature: float = 0.8, audio_topk: int = 25,
                         audio_topp: float = 0.95, audio_repetition_penalty: float = 1.2,
                         min_frames: int = 4, max_frames: int = DEFAULT_MAX_FRAMES,
                         eoa_extra_frames: int = 1, seed: int | None = None) -> list:
        """Synthesize many texts at once on a GPU. Returns a list of (1, T_i) float32.

        ``batch_size`` utterances are generated side by side, each frame of all
        of them in one CUDA graph replay; a finished utterance's place is taken
        by the next text at once, so ``texts`` can be longer than
        ``batch_size``. Throughput grows with the batch, the time to any one
        utterance does not shrink: for interactive use, :meth:`synthesize_stream`.

        voice: one voice for every text, or a list with one per text (names,
            :class:`~zerotts.voices.Voice` objects, latent arrays or None).
        seed: seeds the GPU sampler; the samples differ from :meth:`synthesize`
            with the same numpy seed, the model and sampling do not.
        """
        if self._torch is None:
            raise RuntimeError('synthesize_batch needs a torch device, e.g. device="cuda"')
        texts = list(texts)
        voices = list(voice) if isinstance(voice, (list, tuple)) else [voice] * len(texts)
        if len(voices) != len(texts):
            raise ValueError(f"{len(voices)} voices for {len(texts)} texts")
        if not texts:
            return []
        import torch

        from .torch_batch import BatchEngine, _Request

        resolved: dict = {}

        def emb(v):
            # Names and None by value; arrays and Voice objects by identity.
            key = v if v is None or isinstance(v, str) else id(v)
            if key not in resolved:
                resolved[key] = self.resolve_voice(v)
            return resolved[key]

        requests = [_Request(i, self.tokenizer(t).astype(np.int64), emb(v))
                    for i, (t, v) in enumerate(zip(texts, voices))]
        engines = self.__dict__.setdefault("_batch_engines", {})
        batch = max(1, min(int(batch_size), len(texts)))
        engine = engines.get(batch)
        if engine is None:
            engine = engines[batch] = BatchEngine(self._torch, batch)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self._torch.device)
            generator.manual_seed(int(seed))
        frames = engine.generate(
            requests, min_frames=min_frames, max_frames=max_frames,
            eoa_extra_frames=eoa_extra_frames, text_temperature=text_temperature,
            text_topk=text_topk, audio_temperature=audio_temperature, audio_topk=audio_topk,
            audio_topp=audio_topp, audio_repetition_penalty=audio_repetition_penalty,
            generator=generator)
        return self._decode_many(frames, batch)

    def _decode_many(self, frames: list, batch: int) -> list:
        """Codec-decode (T_i, K) code arrays, ``batch`` at a time, grouped by
        length so little is padded. The codec is causal, so frames padded on
        after an utterance's end cannot change its audio; they are cut off."""
        from .torch_codec import TorchCodecDecoder

        if not isinstance(self.codec, TorchCodecDecoder):
            batch = 1  # the ONNX decoder graph takes one utterance at a time
        out: list = [None] * len(frames)
        order = sorted(range(len(frames)), key=lambda i: len(frames[i]))
        hop = int(self.codec.frame_size)
        for start in range(0, len(order), batch):
            group = order[start:start + batch]
            longest = max(len(frames[i]) for i in group)
            if longest == 0:
                for i in group:
                    out[i] = np.zeros((1, 0), dtype=np.float32)
                continue
            codes = np.zeros((len(group), self.num_codebooks, longest), dtype=np.int64)
            for row, i in enumerate(group):
                codes[row, :, :len(frames[i])] = frames[i].T
            audio = self.codec.decode(codes)
            for row, i in enumerate(group):
                out[i] = audio[row:row + 1, :len(frames[i]) * hop]
        return out

    def synthesize_stream(self, text: str, voice=None, cfg_scale: float = 1.0,
                          text_temperature: float = 1.0, text_topk: int = 50,
                          audio_temperature: float = 0.8, audio_topk: int = 25,
                          audio_topp: float = 0.95,
                          audio_repetition_penalty: float = 1.2,
                          min_frames: int = 4, max_frames: int = DEFAULT_MAX_FRAMES,
                          eoa_extra_frames: int = 1, first_chunk_frames: int = 1,
                          max_chunk_frames: int = 16):
        """Streaming synthesis — yields (1, chunk_samples) float32 chunks.

        The chunk schedule ramps: the first chunk is ``first_chunk_frames`` (low
        time-to-first-audio), then each chunk doubles up to ``max_chunk_frames``,
        so the per-call codec overhead — the main CPU cost of streaming — is
        amortized once a playback buffer exists.
        """
        voice_emb = self.resolve_voice(voice)
        target = max(1, int(first_chunk_frames))
        cap = max(target, int(max_chunk_frames))

        stream = self.codec.streaming_decoder()
        buf: list = []

        def _decode(frames: list) -> np.ndarray:
            return stream.decode_chunk(np.stack(frames, axis=-1))

        try:
            for frame_codes in self._generate_frames(
                text, min_frames, max_frames, voice_emb=voice_emb, cfg_scale=cfg_scale,
                text_temperature=text_temperature, text_topk=text_topk,
                audio_temperature=audio_temperature, audio_topk=audio_topk,
                audio_topp=audio_topp,
                audio_repetition_penalty=audio_repetition_penalty,
                eoa_extra_frames=eoa_extra_frames,
            ):
                buf.append(frame_codes)
                if len(buf) >= target:
                    yield _decode(buf)
                    buf = []
                    target = min(cap, target * 2)
            if buf:
                yield _decode(buf)
        finally:
            stream.close()

    def save_audio(self, audio: np.ndarray, path: str) -> None:
        save_wav(audio, path, self.sample_rate)
