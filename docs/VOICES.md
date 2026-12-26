# Voices

## What a voice is

A voice is a small float32 array of speaker latents:

```
voice_emb : (1, n_voice_queries, d_model)     # e.g. (1, 10, 768) — ~30 KB
```

That array is the **entire** speaker conditioning. At generation time it is
prepended to the sequence and nothing else about the speaker is involved: no
reference transcript, no in-context audio prompt, no teacher-forced frames. Two
runs with the same latents and the same seed produce the same speaker.

With no voice at all, the model falls back to a learned *unconditional* prefix
(`null_voice_emb.npy`). That is a valid mode — it produces natural speech — but
the identity is whatever the model picks and is not stable across runs.

## Built-in voices

Eight presets ship with the weights repo, each tagged by gender, age and
register/tone so you can pick one by ear or by filter. `maichi` (Mai Chi) is
the default used throughout this README and the demos.

| id | name | gender | tags |
|---|---|---|---|
| `maichi` | Mai Chi | nữ | trẻ · kể chuyện · nhẹ nhàng · thân thiện |
| `baotrang` | Bảo Trang | nữ | trưởng thành · tin tức · rõ ràng · trung tính |
| `kimoanh` | Kim Oanh | nữ | trung niên · kể chuyện · ấm áp · truyền cảm |
| `hamy` | Hà My | nữ | trẻ · hoạt hình · cao · biểu cảm |
| `giahuy` | Gia Huy | nam | trẻ · kể chuyện · trầm ấm · tâm tình |
| `huuduc` | Hữu Đức | nam | lớn tuổi · kể chuyện · trầm · điềm đạm |
| `quangminh` | Quang Minh | nam | trẻ · tin tức · rõ ràng · dứt khoát |
| `tiendat` | Tiến Đạt | nam | trẻ · bình luận · sôi nổi · năng lượng cao |

`v.tags` (a `list[str]`) and `v.gender`/`v.display_name` read straight off each
pack's `meta.json` — see [Voice pack format](#voice-pack-format) below.

## Using voices

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")

tts.list_voices()                    # ['maichi', 'baotrang', ...]

v = tts.load_voice("maichi")
v.emb.shape                          # (1, 10, 768)
v.language, v.description, v.preview_path

tts.synthesize("Xin chào.", voice="maichi")   # by name
tts.synthesize("Xin chào.", voice=v)        # by object
tts.synthesize("Xin chào.", voice=v.emb)    # by raw array
tts.synthesize("Xin chào.", voice=None)     # unconditional
```

`cfg_scale > 1` sharpens the identity by guiding away from the unconditional
branch, at twice the per-frame cost:

```python
tts.synthesize("Xin chào.", voice="maichi", cfg_scale=2.0)
```

## Cloning your own voice

Any speaker, from 3–30 seconds of clean speech. No transcript and no
fine-tuning. The clip runs through a voice encoder once, and the result is a
voice pack like the ones above.

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")

voice = tts.clone_voice(
    "speaker.m4a",              # wav, mp3, flac, ogg; m4a/mp4 need ffmpeg on PATH
    name="minhanh",             # pack directory name (sanitized; generated if omitted)
    display_name="An",          # what a voice picker shows
    tags=["nam", "trẻ"],
)
tts.synthesize("Xin chào.", voice="minhanh")       # by name, in this and later sessions
tts.synthesize("Xin chào.", voice=voice)      # or by the returned object

# A mono float array works too; say what rate it is at.
tts.clone_voice(samples, name="minhanh", sample_rate=16_000)
```

```bash
zerotts clone speaker.wav --name minhanh --tags nam,trẻ --say "Xin chào." -o minhanh.wav
zerotts voices                              # cloned packs are marked "cloned"
```

The pack is written to `~/.zerotts/voices/<name>/` (`ZEROTTS_VOICES_HOME`, or
`voices_dir=` / `--voices_dir`), next to installed zips, and every later
`ZeroTTS` finds it. A clone with a shipped voice's name shadows the shipped one.
Cloning to an existing name overwrites it, so you can re-clone a voice from a
better clip.

The Gradio app and the browser demo clone too, in the voice picker's **Nhân bản
giọng** tab. The Gradio app saves the voice in the same directory as above. The
browser demo keeps it in the browser, and the clip never leaves the machine.

### What cloning does

```
audio ─▶ decode, mono, 24 kHz ─▶ resample to 48 kHz ─▶ trim silence
      ─▶ MOSS codec encoder ─▶ codes (12.5 Hz) ─▶ voice_encoder.onnx ─▶ (1, 10, 768)
```

* **24 kHz, then 48 kHz.** Every reference passes through 24 kHz before
  going up to the codec's 48 kHz, whatever rate it was recorded at. This
  removes everything above 12 kHz. On phone and browser recordings that band is
  mostly encoder hiss and sibilance, and the voice encoder is sensitive to it:
  two takes of the same speaker would otherwise embed further apart than they
  should.
* **30-second window.** The voice encoder reads at most 375 codec frames
  (30 s). Shorter clips are padded and masked; longer ones contribute their
  first 30 s. Files longer than 60 s are rejected.
* **Two downloads on first use, none on install.** `onnx/voice_encoder.onnx`
  (~140 MB) comes from the weights repo, and the codec's encoder graph (~45 MB)
  from `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX`. Plain synthesis loads
  neither. To use a local copy of the voice encoder, pass `voice_encoder=` or
  set `ZEROTTS_VOICE_ENCODER`.

A pack holds `voice.npz`, `voice.bin` (for the browser demo), `meta.json`
(`"cloned": true`, plus how much reference was used), and `preview.wav`: the
reference window decoded back from the codes the encoder read, so you can hear
exactly what it heard. Pass `write_preview=False` to skip it.

For a good clone: one speaker, no background music, little room echo, and 10–30
s of natural, expressive speech rather than a flat read.

## Voices from platform.zeroweight.ai

Voices can also be cloned at
**[platform.zeroweight.ai/audio](https://platform.zeroweight.ai/audio)**, open
the voice library, and press the download button on the voice's row. You get a
zip holding one folder:

```
my-speaker/
  voice.npz      # the latents — this is the voice
  voice.bin      # the same latents as raw float32, for the browser demo
  preview.wav    # a sample of the voice
  meta.json      # display name, language, tags
  README.txt     # these instructions, in the folder
```

**Do not unzip it.** Every surface below takes the file as it came down, copies
what it needs out of it, and keeps the voice — so this is a one-time step, not
something to repeat on every run.

### Gradio demo

Open the voice picker's last tab, **Nhập file .zip**, and drop the `.zip`
on it. The voice is installed, selected, and in the picker from then on. To
install one at startup instead:

```bash
python webui/app.py --voice ~/Downloads/my-speaker.zip     # repeatable
```

### Browser demo

Same place — the voice card's **Nhập file .zip** tab — and the same gesture:
drop the `.zip` on it, or click to pick it. The file is read in the page;
nothing is uploaded. The voice is kept in IndexedDB, so it is in the picker on
the next visit too, and each one has an × to remove it again.

### Python

```python
from zerotts import ZeroTTS

tts = ZeroTTS.from_pretrained("zeroweight-ai/ZeroTTS")
tts.add_voices("~/Downloads/my-speaker.zip")   # once, ever
tts.list_voices()                              # ['baotrang', ..., 'my-speaker']
tts.synthesize("Xin chào.", voice="my-speaker")
```

`add_voices` unpacks the zip into `~/.zerotts/voices` (override with
`ZEROTTS_VOICES_HOME`) and every later `ZeroTTS` finds it there without being
told — which is why the call is not needed again. It also takes an
already-unpacked pack directory, or a directory of them, and uses those where
they lie rather than copying.

Each pack is validated against these weights as it is added: one built for a
different model raises here, and is not left installed, rather than generating a
confident stranger later. Added names shadow bundled ones, so a voice called
`maichi` means yours.

`zerotts.install_voice_zip(path, dest)` is the unpacking on its own, if you want
to install without a model in memory; `zerotts.installed_voices()` lists what is
already there.

### By hand

A pack dropped into `voices/<name>/` inside a local model directory is found by
the ordinary loader, with no API call at all. Or skip packs entirely and pass
the array: `tts.synthesize("...", voice=emb)`.

## Voice pack format

```
voices/
  index.json                     # manifest of every voice
  <name>/
    voice.npz                    # required
    voice.bin                    # optional: raw f32, for the browser demo
    preview.wav                  # optional
    meta.json                    # optional
```

`voice.npz` holds exactly two arrays:

| key | dtype | shape |
|---|---|---|
| `n_voice_queries` | int64 | scalar |
| `voice_emb` | float32 | `(1, n_voice_queries, d_model)` |

`voice.bin` is the same `voice_emb` as raw little-endian float32 in C order. It
exists so the browser demo can `fetch` + `new Float32Array` without a zip
parser; the Python loader ignores it and `from_pretrained` does not download it.
A pack with only a `voice.bin` and no `voice.npz` is a browser-demo voice, not a
voice pack — `list_voices` keys off `voice.npz`.