"""Expected results for reference.mjs, from the Python package.

    python test/gen_reference.py > test/reference.json
"""

import json

import numpy as np

from zerotts.audio import resample_wav, trim_silence

SR = 24_000


def clip(lead, voiced, tail):
    """Silence, a decaying two-tone, silence — in seconds."""
    t = np.arange(int(voiced * SR)) / SR
    tone = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 3100 * t)
    parts = [np.zeros(int(lead * SR)), tone * np.exp(-2 * t), np.zeros(int(tail * SR))]
    return np.concatenate(parts).astype(np.float32)


cases = []
for spec in [(0.5, 1.0, 0.7), (0.0, 3.0, 0.0), (0.2, 0.01, 0.0), (0.0, 0.03, 0.0), (1.0, 0.0, 0.0)]:
    up = resample_wav(clip(*spec), SR, 2 * SR)
    out = trim_silence(up)
    cases.append({"clip": spec, "upsampled": up.size, "trimmed": out.size,
                  "samples": [float(x) for x in out[::401]]})
print(json.dumps(cases))
