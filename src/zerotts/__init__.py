"""ZeroTTS — Vietnamese zero-shot text-to-speech, ONNX runtime on the CPU, PyTorch on a GPU.

    from zerotts import ZeroTTS

    tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")
    audio = tts.synthesize("Xin chào các bạn.", voice="maichi")
    tts.save_audio(audio, "out.wav")

    voice = tts.clone_voice("speaker.wav", name="minhanh")   # voice cloning
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .cloning import VoiceCloner
from .hub import DEFAULT_REPO_ID, resolve_model_dir
from .synthesizer import ZeroTTS
from .text_norm import normalize_vi_text
from .voices import (
    USER_VOICES_DIR,
    Voice,
    install_voice_zip,
    installed_voices,
    list_voices,
    load_voice,
)

# pyproject.toml is the one place the version is written.
try:
    __version__ = _version("zerotts")
except _PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"

__all__ = [
    "ZeroTTS",
    "normalize_vi_text",
    "Voice",
    "VoiceCloner",
    "install_voice_zip",
    "installed_voices",
    "list_voices",
    "load_voice",
    "USER_VOICES_DIR",
    "resolve_model_dir",
    "DEFAULT_REPO_ID",
    "__version__",
]
