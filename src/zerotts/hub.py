"""Resolving a ZeroTTS model directory — local path or Hugging Face repo.

Published layout (hf.co/zeroweight-ai/ZeroTTS):

    config.json
    tokenizer.json
    model.safetensors         # PyTorch weights; fetched only for a torch device
    null_voice_emb.npy
    onnx/{text_encoder,prefix_step,local_frame_decode}.onnx
    onnx/voice_encoder.onnx   # voice cloning only; fetched on first clone
    onnx/codec/...            # vendored MOSS decoder, Apache-2.0
    voices/index.json
    voices/<name>/{voice.npz,voice.bin,preview.wav,meta.json}

``voice.bin`` exists only for the browser demo (raw f32, no zip parser needed),
so the Python download skips it — it is a byte-for-byte duplicate of what
``voice.npz`` already carries.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_REPO_ID = "zeroweight-ai/ZeroTTS"

# The model revision this package resolves by default: always the latest on the
# Hub's default branch.
#
# This is deliberately NOT a pinned commit. Every released version of the
# package therefore tracks whatever the Hub serves today, so a model change
# reaches users without a package release — and, by the same mechanism, an
# incompatible re-export of the graphs breaks already-published versions
# retroactively (it has happened before: moving `prefix_step` to precomputed
# cross-attention K/V instead of `text_states`). Keeping Hub graph changes
# backward-compatible with shipped runtimes is now a repo-side obligation.
#
# Callers who need reproducibility pass `revision=` explicitly (or `--revision`
# on the CLI) with a commit SHA.
DEFAULT_REVISION = "main"

# The whole model for PyTorch (zerotts.torch_backend): the same weights as the
# three TTS graphs, plus the voice encoder's.
TORCH_WEIGHTS_FILE = "model.safetensors"

# voice.bin is browser-only and duplicates voice.npz; never worth the bytes here.
_COMMON_PATTERNS = [
    "config.json",
    "tokenizer.json",
    "null_voice_emb.npy",
    # The codec's canonical silence frame, used to pad between segments in
    # long-form streaming. Small, and there is no way to derive it without the
    # codec encoder, which is not shipped.
    "silence_frame.npy",
    "onnx/codec/*",
    "voices/index.json",
    "voices/*/voice.npz",
    "voices/*/meta.json",
    "voices/*/preview.wav",
]

# By runtime. Each set of TTS weights is ~900 MB, so only the one in use is
# downloaded; the codec is ONNX for both.
_ALLOW_PATTERNS = {
    "onnx": [*_COMMON_PATTERNS, "onnx/*"],
    "torch": [*_COMMON_PATTERNS, TORCH_WEIGHTS_FILE],
}

# Voice cloning's encoder (zerotts.cloning). ~140 MB that synthesis never
# touches, so `onnx/*` above must not pull it in for every install — it is
# fetched on its own, the first time something is cloned.
VOICE_ENCODER_FILE = "onnx/voice_encoder.onnx"
_IGNORE_PATTERNS = [VOICE_ENCODER_FILE]

REQUIRED_FILES = {
    "onnx": (
        "config.json",
        "null_voice_emb.npy",
        "onnx/text_encoder.onnx",
        "onnx/prefix_step.onnx",
        "onnx/local_frame_decode.onnx",
    ),
    "torch": ("config.json", "null_voice_emb.npy", TORCH_WEIGHTS_FILE),
}


def resolve_model_dir(
    model_id: str | Path = DEFAULT_REPO_ID,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
    weights: str = "onnx",
) -> Path:
    """A local directory containing the model, downloading it if needed.

    ``model_id`` is either an existing local directory (used as-is, nothing is
    fetched) or a Hugging Face repo id.

    ``revision`` defaults to DEFAULT_REVISION ("main"), i.e. the latest
    published model; pass a commit SHA to pin.

    ``weights`` is which copy of the TTS weights to download: ``"onnx"`` or
    ``"torch"``.
    """
    path = Path(model_id).expanduser()
    if path.is_dir():
        return path

    if revision is None:
        revision = DEFAULT_REVISION

    from huggingface_hub import snapshot_download

    cache_dir = cache_dir or os.environ.get("HF_HOME_MODELS")
    if not local_files_only:
        _check_config(str(model_id), revision, cache_dir)

    return Path(snapshot_download(
        repo_id=str(model_id),
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        **_client_info(),
        allow_patterns=_ALLOW_PATTERNS[weights],
        ignore_patterns=_IGNORE_PATTERNS,
    ))


def _client_info() -> dict:
    """Names this package in the Hub's User-Agent, so its traffic is
    recognizable in the repo's access logs. No user data is in it."""
    from . import __version__

    return {"library_name": "zerotts", "library_version": __version__}


def _check_config(repo_id: str, revision: str, cache_dir: str | None) -> None:
    """Re-validate the cached ``config.json`` against the Hub, once per load.

    This is what makes the model page's download counter follow usage. The Hub
    counts requests to ``config.json`` and nothing else for this repo
    (https://huggingface.co/docs/hub/models-download-stats). ``snapshot_download``
    resolves the branch through the Hub API and then skips every cached file
    without a request, so with it alone a machine is counted on its first
    download and never again. ``hf_hub_download`` on a branch name sends one
    HEAD for the file — the same thing ``transformers`` does on every
    ``from_pretrained``.

    Best effort: offline, or with the Hub down, the cached model must still
    load, and a real problem (no such repo, no access) is reported better by the
    ``snapshot_download`` that follows. Nothing is sent in offline mode or for a
    cached pinned commit, which cannot have changed.
    """
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision,
                        cache_dir=cache_dir, **_client_info())
    except Exception:  # noqa: BLE001 - see above; never the reason a load fails
        pass


def download_voice_encoder(
    model_id: str = DEFAULT_REPO_ID,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Fetch ``onnx/voice_encoder.onnx`` from a Hugging Face model repo.

    Same repo, revision and cache as :func:`resolve_model_dir`, so the file lands
    in the snapshot the rest of the model was read from.
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=str(model_id),
        filename=VOICE_ENCODER_FILE,
        revision=revision or DEFAULT_REVISION,
        cache_dir=cache_dir or os.environ.get("HF_HOME_MODELS"),
        local_files_only=local_files_only,
        **_client_info(),
    ))


def load_config(model_dir: str | Path, weights: str = "onnx") -> dict:
    """Read and validate ``config.json``, checking the weights are actually there."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{model_dir} has no config.json — it is not a ZeroTTS model directory.")

    missing = [f for f in REQUIRED_FILES[weights] if not (model_dir / f).exists()]
    if TORCH_WEIGHTS_FILE in missing:
        raise FileNotFoundError(
            f"{model_dir} has no {TORCH_WEIGHTS_FILE}, the PyTorch weights a GPU needs. "
            f"This model, or this revision of it, is ONNX only — use device=\"cpu\".")
    if missing:
        raise FileNotFoundError(
            f"{model_dir} is missing {missing}. If this is a local export, it may "
            f"predate the published layout (graphs under onnx/, text_encoder.onnx "
            f"formerly named char_embed.onnx).")

    return json.loads(config_path.read_text(encoding="utf-8"))
