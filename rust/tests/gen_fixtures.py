"""Regenerates tests/fixtures.json, the Python package's answers that the Rust
port is held to. Needs the weights:

    python rust/tests/gen_fixtures.py /path/to/model
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

from zerotts import ZeroTTS
from zerotts.audio import resample_wav
from zerotts.chunking import chunk_text, clean_segment_punctuation, normalize_punctuation

TEXTS = [
    "Xin chào các bạn.",
    "Ngày 31/12/2026, ZeroTTS đọc 1.250.000 đồng — OK?",
    "Vie\u0302\u0323t Nam\t có\u00a0  khoảng trắng\nlạ",
    "Emoji 🎉 và chữ Hán 漢字; hết",
    "",
]


def random_texts(n):
    rng = random.Random(0)
    atoms = ["Xin", "chào", "đường", "a", "3.5", "x" * 40, "ờ_1", " ", "  ", "\t", "\n",
             "\r\n", "\n\n", " \n ", ".", "!", "?", "…", ",", ";", ":", "—", "-", "(", ")",
             '"', "'", "%", "@", "/", "🎉", "\u00a0", "\u0302", "²"]
    return ["".join(rng.choices(atoms, k=rng.randint(1, 40))) for _ in range(n)]


def main():
    tts = ZeroTTS.from_pretrained(sys.argv[1])

    splitting = [{
        "text": t,
        "normalized": normalize_punctuation(t),
        "chunks": chunk_text(t, 2.0),
        "cleaned": clean_segment_punctuation(t),
    } for t in TEXTS + random_texts(200)]

    wave = np.sin(np.arange(700) * 0.05).astype(np.float32) * np.linspace(0, 1, 700,
                                                                          dtype=np.float32)
    resampling = [{"from": a, "to": b, "input": wave.tolist(),
                   "output": resample_wav(wave, a, b).tolist()}
                  for a, b in [(44_100, 24_000), (24_000, 48_000), (16_000, 24_000)]]

    synthesis = []
    for text, voice, cfg, seed in [
        ("Xin chào các bạn.", "maichi", 1.0, 42),
        ("Hôm nay trời đẹp quá, mình đi chơi nhé!", "giahuy", 1.0, 7),
        ("Xin chào các bạn.", "maichi", 2.0, 3),
        ("Xin chào.", None, 1.0, 1),
    ]:
        np.random.seed(seed)
        frames = list(tts._generate_frames(
            text, 4, 1500, voice_emb=tts.resolve_voice(voice), cfg_scale=cfg))
        synthesis.append({"text": text, "voice": voice, "cfg_scale": cfg, "seed": seed,
                          "codes": np.concatenate(frames).reshape(-1).tolist()})

    out = {
        "tokens": [{"text": t, "ids": tts.tokenizer(t).tolist()} for t in TEXTS],
        "splitting": splitting,
        "resampling": resampling,
        "synthesis": synthesis,
    }
    path = Path(__file__).with_name("fixtures.json")
    path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")


main()
