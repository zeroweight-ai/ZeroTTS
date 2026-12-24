"""ZeroTTS — Vietnamese zero-shot text-to-speech, ONNX runtime, no PyTorch.

    from zerotts import ZeroTTS

    tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")
    audio = tts.synthesize("Xin chào các bạn.", voice="maichi")
    tts.save_audio(audio, "out.wav")

    voice = tts.clone_voice("speaker.wav", name="an")   # voice cloning
"""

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

__version__ = "0.1.2"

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
