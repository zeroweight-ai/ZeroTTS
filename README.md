<div align="center">

<img src="https://raw.githubusercontent.com/zeroweight-ai/ZeroTTS/main/docs/assets/banner.png" alt="ZeroTTS — Vietnamese zero-shot text-to-speech" width="100%">

# ZeroTTS

### Vietnamese Zero-Shot Text-to-Speech (TTS) with real-time streaming and voice cloning from seconds of audio. Fast, natural, and optimised for CPU inference.

[![PyPI](https://img.shields.io/pypi/v/zerotts?color=3775AB&cacheSeconds=3600)](https://pypi.org/project/zerotts/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/zeroweight-ai/ZeroTTS/blob/main/LICENSE)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![HuggingFace](https://img.shields.io/badge/🤗-Weights-yellow)](https://huggingface.co/zeroweight-ai/ZeroTTS)
[![Blog](https://img.shields.io/badge/Blog-ZeroTTS-orange)](https://zeroweight.ai/blog/zero-tts)

</div>

**The most accurate open Vietnamese TTS we know of — 4× fewer word errors than
the next open model**, and it runs faster than real time on a laptop CPU.

* 🗣️ **Zero-shot voice cloning** — cloned from as little as 3 seconds of reference
  audio (up to 30 seconds). No fine-tuning, no per-speaker training.
* ⚡ **Real-time on CPU, streaming** — ~2× faster than real time (RTF 0.5×),
  first audio chunk in ~70 ms. No GPU required.
* 🇻🇳 **Built for Vietnamese** — tones, code-switched English, and 
  reads words like `31/12/2026` and `ZeroTTS` without text normalizer.

## Samples

<table>
<tr>
<td width="33%" align="center"><b>Two-speaker conversation</b></td>
<td width="33%" align="center"><b>Long-form narration</b></td>
<td width="33%" align="center"><b>News read, code-switched English</b></td>
</tr>
<tr>
<td width="33%"><video src="https://github.com/user-attachments/assets/7f97b370-4544-4df7-9165-ffad8a08eb90" controls width="100%"><a href="https://raw.githubusercontent.com/zeroweight-ai/ZeroTTS/main/docs/samples/conversation.mp3">▶ Two-speaker conversation (mp3)</a></video></td>
<td width="33%"><video src="https://github.com/user-attachments/assets/3c80a328-11cc-4815-b3fb-97ca8d994401" controls width="100%"><a href="https://raw.githubusercontent.com/zeroweight-ai/ZeroTTS/main/docs/samples/storytelling.mp3">▶ Long-form narration (mp3)</a></video></td>
<td width="33%"><video src="https://github.com/user-attachments/assets/9a5f6125-3ac3-4f09-81f1-986f38e18f69" controls width="100%"><a href="https://raw.githubusercontent.com/zeroweight-ai/ZeroTTS/main/docs/samples/news-code-switch.mp3">▶ News read, code-switched English (mp3)</a></video></td>
</tr>
</table>

## Contents

1. [Samples](#samples)
2. [Install](#install)
3. [Usage](#usage)
4. [Voices — and voice cloning](#voices--and-voice-cloning)
5. [Web UI](#web-ui)
6. [Browser demo](#browser-demo)
7. [Benchmarks](#benchmarks)
8. [Credits](#credits)

---

## Install

```bash
pip install zerotts
```

That pulls `numpy`, `onnxruntime`, `tokenizers`, `huggingface_hub`, `soundfile`,
`scipy`, `sounddevice` — and nothing else. Weights download from the Hub on first
use (~900 MB, cached under `HF_HOME`); voice cloning fetches another ~185 MB the
first time you clone. Later loads only check the Hub for a newer model, and work
offline.

If loading fails with `'Tokenizer' object has no attribute 'get_vocab'`, you have
zerotts 0.1.5 or older with `tokenizers` 1.x: run `pip install -U zerotts`.

Optional extras:

```bash
pip install "zerotts[torch]"   # run on an NVIDIA GPU
pip install "zerotts[webui]"   # Gradio demo
pip install "zerotts[eval]"    # benchmark scorers — these need torch too
```

Running on the CPU never needs PyTorch.

### GPU (CUDA)

```bash
pip install "zerotts[torch]"
```

```python
tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS", device="cuda")
```

```bash
zerotts say "Xin chào các bạn." --voice maichi --device cuda -o out.wav
python webui/app.py --device cuda
```

On a GPU the model runs in PyTorch from `model.safetensors` (~900 MB, downloaded
instead of the ONNX graphs), and so do the speech codec and voice cloning (the
PyTorch MOSS tokenizer encoder, ~90 MB from `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`
on first clone, plus the voice encoder from `model.safetensors`). Voices, sampling
options and streaming are the same, and the output matches the CPU's for the same
seed, up to rounding. `device` also takes
`"cuda:1"`, or `"auto"` to use a GPU when there is one; the default is `"cpu"`.

Each frame runs as two CUDA graphs over fused [Triton](https://triton-lang.org)
kernels (`zerotts/torch_kernels.py`). Triton comes with PyTorch on Linux. The
first run on a machine compiles the kernels, which takes 15–30 s once; they are
cached after that. Without Triton (Windows, or `ZEROTTS_TRITON=0`) the same
graphs run on plain PyTorch ops, at about a third of the speed.

`zerotts bench` on an H100, with the GPU shared with another job:

| | realtime factor | first frame |
|---|---|---|
| CPU, 4 threads (ONNX Runtime) | 1.8x | 71 ms |
| GPU, without Triton | 9x | 17 ms |
| GPU | 22–29x | 12–30 ms |

#### Many texts at once

For throughput — a batch job, an eval, a server under load — `synthesize_batch`
generates many utterances side by side, every frame of all of them in one CUDA
graph replay. A finished utterance's place goes to the next text straight away,
so the list can be longer than the batch:

```python
audios = tts.synthesize_batch(texts, voice="maichi", batch_size=64, seed=0)
# or one voice per text: voice=[...]
```

Each utterance takes as long as it would alone, or a little longer; what grows
is how many are done per second. 402 Vietnamese and English sentences on an
H100, codec decoding included:

| batch | realtime factor | GPU memory |
|---|---|---|
| 1 (`synthesize`) | 23x | – |
| 16 | 110x | 2.8 GB |
| 32 | 178x | 3.8 GB |
| 64 | 252x | 6.8 GB |
| 128 | 318x | 14.9 GB |

Word error rate, speaker similarity and UTMOS are the same at every batch size.
Classifier-free guidance (`cfg_scale > 1`) is not batched.

If you get `finds no CUDA GPU`, pip probably installed a CPU build of PyTorch: pick
the CUDA one at [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

### Python

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")

print(tts.list_voices())

# One shot
audio = tts.synthesize("Hôm nay trời đẹp quá.", voice="maichi")
tts.save_audio(audio, "out.wav")

# Streaming — first chunk arrives in ~70 ms
import queue

import numpy as np
import sounddevice as sd   # pip install sounddevice

TEXT = ("Đây là chế độ phát trực tuyến. Âm thanh được tạo ra và phát ngay lập tức, "
        "không cần chờ toàn bộ đoạn văn hoàn thành. Nhờ vậy, người nghe chỉ mất "
        "khoảng 70 mili giây là đã nghe thấy câu đầu tiên, ngay cả khi mô "
        "hình đang chạy trên CPU của một chiếc laptop bình thường.")

pending, tail = queue.Queue(), np.zeros(0, dtype="float32")

def feed(outdata, frames, _time, _status):
    global tail
    while len(tail) < frames and not pending.empty():
        tail = np.concatenate([tail, pending.get_nowait()])
    n = min(frames, len(tail))
    outdata[:n, 0] = tail[:n]
    outdata[n:] = 0
    tail = tail[n:]

with sd.OutputStream(samplerate=tts.sample_rate, channels=1,
                     dtype="float32", callback=feed):
    for chunk in tts.synthesize_stream(TEXT, voice="maichi"):
        pending.put(chunk.reshape(-1))   # chunk is (1, n) float32 at 48 kHz
    while not pending.empty() or len(tail):
        sd.sleep(50)                     # let the buffer drain before closing
```

Dates, clock times, fractions and acronyms are expanded to spoken Vietnamese
before synthesis:

```python
from zerotts import normalize_vi_text

normalize_vi_text("Ngày 23/8/2024 lúc 15h30, giá 1.250.000")
# 'Ngày hai mươi ba tháng tám năm hai nghìn không trăm hai mươi tư lúc
#  mười lăm giờ ba mươi phút, giá một triệu hai trăm năm mươi nghìn'
```

`synthesize()` does **not** apply it — it is a separate step so you stay in
control (the expansions are Vietnamese words, so they are wrong for English
text). The CLI and web UI apply it by default; `zerotts say --no_text_norm`
turns it off.

Long input should be segmented — the model is trained on utterances, not
paragraphs:

```python
from zerotts.chunking import chunk_text, clean_segment_punctuation, normalize_punctuation

segments = [clean_segment_punctuation(s)
            for s in chunk_text(normalize_punctuation(long_text), max_chunk_sec=15)]
```

### Command line

```bash
zerotts voices
zerotts say "Xin chào các bạn." --voice maichi -o hello.wav
zerotts say "$(cat article.txt)" --voice maichi --chunk -o article.wav
zerotts bench --voice maichi
```

### Generation settings

| Argument | Default | Effect |
|---|---|---|
| `voice` | `None` | Voice pack name. `None` = the model's unconditional voice, which is *not* stable across runs. |
| `cfg_scale` | `1.0` | `>1` guides toward the voice's identity, at 2× the per-frame cost. |
| `audio_temperature` | `0.8` | |
| `audio_topk` / `audio_topp` | `25` / `0.95` | |
| `audio_repetition_penalty` | `1.2` | Benchmarked default. `1.0` measurably raises WER and leaves more dead air. |
| `eoa_extra_frames` | `1` | Frames of trailing audio kept after the model signals stop. `0` clips the last phone's release. |

Defaults are the exact settings the [benchmark numbers](#benchmarks) were
produced with, so out-of-the-box output matches the published scores.

## Voices — and voice cloning

A voice in ZeroTTS is a small array of speaker latents, shape
`(1, n_voice_queries, d_model)`. That array is the *entire* speaker
conditioning — there is no reference transcript, no in-context audio prompt, no
teacher-forced frames. It is stored as a `.npz`: eight ship inside the weights
repo, and you can clone your own from a short clip.

### Clone a voice

Clone any speaker from **3–30 seconds** of clean speech. No transcript, no
fine-tuning: the clip goes through a voice encoder once and comes out as a voice
pack, which then works exactly like the shipped ones.

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")

voice = tts.clone_voice("speaker.wav", name="minhanh")       # wav, mp3, flac, ogg, m4a
audio = tts.synthesize("Xin chào, mình là giọng được nhân bản.", voice="minhanh")
tts.save_audio(audio, "minhanh.wav")
```

Or from the command line:

```bash
zerotts clone speaker.wav --name minhanh --say "Xin chào các bạn." -o minhanh.wav
zerotts say "Một câu khác." --voice minhanh -o another.wav
```

Or without code: both the [Web UI](#web-ui) and the [browser demo](#browser-demo)
have a **Nhân bản giọng** tab that clones an uploaded or recorded clip.

The pack is saved to `~/.zerotts/voices/minhanh/` (override with
`ZEROTTS_VOICES_HOME` or `voices_dir=`), so `voice="minhanh"` keeps working in every
later session, with no need to clone again. Cloning the same name again
overwrites it.

What happens inside `clone_voice`:

1. **Decode at 24 kHz, mono.** ffmpeg is used if it is on `PATH` (needed
   for m4a/MP4); otherwise soundfile.
2. **Resample up to 48 kHz**, the codec's rate. Going through 24 kHz first
   removes everything above 12 kHz. On phone and browser recordings that band is
   mostly encoder hiss, and the voice encoder is sensitive to it, so clones come
   out more consistent.
3. **Trim leading and trailing silence**, then encode to codec tokens (MOSS
   encoder, downloaded from OpenMOSS on first use).
4. **Voice encoder** (`onnx/voice_encoder.onnx`, ~140 MB, downloaded from the
   weights repo on first use, not on install). It turns the first 30 s of codes
   into the `(1, 10, 768)` latents, which are written to `voice.npz`.

A clone takes about a second on CPU. Tips for a good clone: one speaker, no
music, little room echo, and 10–30 s of natural speech; anything past 30 s is
not used.

### Voices from platform.zeroweight.ai

Voices cloned on
**[platform.zeroweight.ai/audio](https://platform.zeroweight.ai/audio)** come as
one zip per voice. Every surface here takes that file as it came down, with no
unzipping or copying:

```python
tts.add_voices("my-voice.zip")   # once, ever
tts.synthesize("Xin chào.", voice="my-voice")
```

Both demos have it as the voice picker's last tab, **Nhập file .zip** —
drop the zip on it and the voice is installed, selected, and there again next
time. The Gradio server can start with one: `python webui/app.py --voice
~/Downloads/my-voice.zip`. Details and the pack format:
[docs/VOICES.md](https://github.com/zeroweight-ai/ZeroTTS/blob/main/docs/VOICES.md).

### Built-in voices

Eight presets ship with the weights, each tagged by gender, age and register so
you can pick one by ear or by filter — `maichi` (Mai Chi) is the default used
throughout this README. Full list, tags, and preview clips:
[docs/VOICES.md](https://github.com/zeroweight-ai/ZeroTTS/blob/main/docs/VOICES.md).

```python
tts.list_voices()                       # ['maichi', 'baotrang', ...]
v = tts.load_voice("maichi")
v.emb.shape                             # (1, 10, 768)
v.display_name, v.gender, v.tags        # 'Mai Chi', 'nữ', ['nữ', 'trẻ', 'kể chuyện', ...]

# A latent array from anywhere works directly
audio = tts.synthesize("…", voice=my_latents)
```

## Web UI

```bash
pip install "zerotts[webui]"
python webui/app.py                       # http://localhost:7860
python webui/app.py --model ./local_dir   # a local model directory
```

Voice picker and cloning, streaming playback, long-form segmentation, and the generation
settings above.

## Browser demo

[`js/`](https://github.com/zeroweight-ai/ZeroTTS/blob/main/js) runs the same model client-side with `onnxruntime-web` — no server,
no upload. See [docs/BROWSER.md](https://github.com/zeroweight-ai/ZeroTTS/blob/main/docs/BROWSER.md).

Note the download: the weights are **fp32 and not quantized**, so the demo fetches
~900 MB once and persists it (OPFS/Cache API). That is a deliberate
quality-over-size choice; it targets desktop broadband, not mobile data.

## Benchmarks

Measured on **[ZeroBench-TTS](https://huggingface.co/datasets/zeroweight-ai/ZeroBench-TTS)** 

Every system reads **raw text** — dates, numbers and acronyms verbatim, exactly
as they appear in the wild, with no text frontend in front of the model. 

| | **ZeroTTS** | OmniVoice | XTTS-v2-vietnamse | viXTTS |
|---|:-:|:-:|:-:|:-:|
| **WER** ↓ | **1.03 %** | 4.13 % | 16.42 % | 18.40 % |
| **Naturalness** (UTMOS) ↑ | **2.91** | 2.76 | 2.43 | 2.35 |
| **Voice similarity** (SSIM) ↑ | 0.936 | **0.950** | 0.940 | 0.935 |
| **Dead air** (excess silence) ↓ | **0.029 s** | 0.340 s | 0.532 s | 0.233 s |
| **RTF, CPU** ↓ | **0.50×** | 6.12× | 0.71× | 0.73× |
| **Time to first audio, CPU** ↓ | **~70 ms** | ~34 s | ~6.1 s | ~5.1 s |
| **Parameters**  ↓ | **202 M** | 775 M | 467 M | 467 M |

**4× fewer word errors than the next-best system**, and the fastest of the four
on CPU. The gap is much wider in latency than in throughput: the two XTTS
fine-tunes also beat real time (0.71×) but need seconds to emit their first
sample, while OmniVoice is 6× *slower* than real time. All three are sized and
tuned for a GPU, and it shows.

Full comparison tables, per-subset breakdowns, and CPU speed methodology:
**[docs/BENCHMARKS.md](https://github.com/zeroweight-ai/ZeroTTS/blob/main/docs/BENCHMARKS.md)**

### Speed — CPU

RTF (realtime factor, wall-clock synthesis time ÷ output audio duration — lower
is faster; below 1× is faster than real time) and time-to-first-audio, all
measured **on CPU**, single request, 8 inference threads pinned to a dedicated
core pool (no other synthesis running concurrently). Three Vietnamese samples —
short (26 chars), medium (77 chars), long (227 chars) — each run 6 times with
the first 2 (cold-cache) discarded; figures below are the mean of the
remaining 4.

| | **ZeroTTS** | OmniVoice | XTTS-v2-vietnamse | viXTTS |
|---|:-:|:-:|:-:|:-:|
| RTF — short | **0.51×** | 10.87× | 0.70× | 0.71× |
| RTF — medium | **0.47×** | 4.82× | 0.70× | 0.70× |
| RTF — long | **0.53×** | 2.67× | 0.71× | 0.78× |
| TTFA — short | **53 ms** | 21.7 s | 4.02 s | 2.45 s |
| TTFA — medium | **66 ms** | 28.9 s | 4.02 s | 3.72 s |
| TTFA — long | **89 ms** | 52.3 s | 10.3 s | 9.22 s |

ZeroTTS's time-to-first-audio comes from its real streaming path — first audio frame,
not first full utterance. The three baselines have no working CPU streaming
path, so their TTFA is the time to the complete utterance. 

### Quantization

On an ordinary DDR4 desktop the fp32 graphs are memory-bandwidth-bound, so an
int8 copy roughly halves RTF. Build one (it downloads the fp32 model from the
Hub and writes `checkpoints/zerotts-int8`), then point the runtime at it:

```bash
python tools/quantize_onnx_int8.py
zerotts say "Xin chào" --model checkpoints/zerotts-int8 --voice maichi -o out.wav
```

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("checkpoints/zerotts-int8")
audio = tts.synthesize("Hôm nay trời đẹp quá.", voice="maichi")
tts.save_audio(audio, "out.wav")
```

## Rust

[`rust/`](https://github.com/zeroweight-ai/ZeroTTS/tree/main/rust) is a Rust
library and a single command-line program that need no Python. They run the same
model with streaming and voice cloning, on CPU kernels of their own that make them
faster: 1.6x on an Apple M4 Pro, or 2.6x with `--int8`.

```bash
cargo install --git https://github.com/zeroweight-ai/ZeroTTS zerotts
zerotts say "Xin chào các bạn." --voice maichi -o out.wav
```

## Credits

Speech codec: **[MOSS-Audio-Tokenizer-Nano](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer)**
by the OpenMOSS team, Apache-2.0. ZeroTTS bundles its ONNX **decoder** graphs in
the weights repo so there is no external runtime dependency; see
[NOTICE](https://github.com/zeroweight-ai/ZeroTTS/blob/main/NOTICE) and [LICENSES/](https://github.com/zeroweight-ai/ZeroTTS/blob/main/LICENSES).

```bibtex
@misc{gong2026mossaudiotokenizerscalingaudiotokenizers,
  title={MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models},
  author={Yitian Gong and Kuangwei Chen and Zhaoye Fei and Xiaogui Yang and Ke Chen
          and Yang Wang and Kexin Huang and Mingshu Chen and Ruixiao Li
          and Qingyuan Cheng and Shimin Li and Xipeng Qiu},
  year={2026}, eprint={2602.10934}, archivePrefix={arXiv}, primaryClass={cs.SD}
}
```

Vietnamese text normalization adapts the expansion rules and abbreviation table
of **[soe-vinorm](https://github.com/vinhdq842/soe-vinorm)** (MIT), reimplemented
as pure stdlib regex so the inference path keeps its no-torch, no-download
guarantee. See [NOTICE](https://github.com/zeroweight-ai/ZeroTTS/blob/main/NOTICE).

Benchmark reference audio comes from
[VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos),
[viVoice](https://huggingface.co/datasets/capleaf/viVoice),
[phoaudiobook](https://huggingface.co/datasets/thivux/phoaudiobook) and
[Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset).
ASR scoring uses [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-large) (VinAI).

## License

Code and weights: **MIT**. The bundled MOSS codec decoder is Apache-2.0.
The ZeroBench-TTS *dataset* is CC-BY-NC-4.0 (it redistributes audio from the
corpora above) — that applies to the benchmark, not to ZeroTTS.
