# ZeroTTS in Rust

[ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) as a Rust library and a
single command-line program, with no Python. It runs the published ONNX model
and generates the same speech as the Python package for the same text, voice and
seed. Streaming and voice cloning are included.

## Command line

Needs Rust 1.92 or newer.

```bash
cargo install --git https://github.com/zeroweight-ai/ZeroTTS zerotts

zerotts say "Xin chào các bạn." --voice maichi -o out.wav
zerotts voices
zerotts clone speaker.wav --name minhanh --say "Xin chào các bạn." -o minhanh.wav
zerotts bench --voice maichi
```

The model (about 900 MB) downloads on first use into the same Hugging Face cache
the Python package uses. Voices cloned by either one work in both.

Options have the same names as in the Python CLI. Two are new: `--offline`, and
`--raw_stdout`, which writes 48 kHz 16-bit mono PCM as it is generated:

```bash
zerotts say "Xin chào các bạn." --voice maichi --raw_stdout | ffplay -f s16le -ar 48000 -
```

## Library

```toml
[dependencies]
zerotts = { git = "https://github.com/zeroweight-ai/ZeroTTS" }
```

```rust
use std::ops::ControlFlow;
use zerotts::{CloneOptions, SynthOptions, ZeroTts, audio};

let mut tts = ZeroTts::from_pretrained(zerotts::DEFAULT_REPO_ID)?;
let options = SynthOptions::default();

let voice = tts.load_voice("maichi")?;
let samples = tts.synthesize("Xin chào các bạn.", &voice, &options)?;
audio::write_wav("out.wav", &samples, tts.sample_rate())?;

// Streaming: called with each piece of audio as soon as it exists.
tts.synthesize_stream("Hôm nay trời đẹp quá.", &voice, &options, |chunk| {
    // play or send `chunk`
    ControlFlow::Continue(())
})?;
```

Split long text with `zerotts::text::segment` and synthesize each part.

## Speed

Apple M4 Pro, 4 threads, a 4.7 s sentence, median of 5 runs. RTF is time spent
divided by audio length, so lower is faster.

| | model | load | RTF | first audio |
|---|---|---:|---:|---:|
| Python, onnxruntime 1.32 | fp32 | 1.1 s | 0.25 | 38 ms |
| Rust, built-in ONNX Runtime | fp32 | 2.5 s | 0.24 | 42 ms |
| Rust, onnxruntime 1.32 loaded dynamically | fp32 | 1.1 s | 0.25 | 37 ms |
| Python, onnxruntime 1.32 | int8 | 0.8 s | 0.15 | 28 ms |
| Rust, built-in ONNX Runtime | int8 | 1.8 s | 0.18 | 34 ms |
| Rust, onnxruntime 1.32 loaded dynamically | int8 | 0.8 s | 0.15 | 28 ms |

Rust is not faster than Python here: nearly all the time is spent inside ONNX
Runtime, which both use. What makes a difference:

- **The int8 model**, about 1.6x faster. Build it with
  [`tools/quantize_onnx_int8.py`](https://github.com/zeroweight-ai/ZeroTTS#quantization)
  and pass its directory with `--model`. Its output differs slightly from fp32.
- **The official ONNX Runtime library** instead of the built-in one. Build with
  `--no-default-features --features load-dynamic` and set `ORT_DYLIB_PATH` to the
  library file from an [ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases).

## Differences from the Python package

- No Vietnamese text normalizer. The Python CLI rewrites numbers and dates before
  synthesis; here the model reads them as written.
- Voice packs in `.zip` form cannot be installed.
- CPU only.
- There is no built-in ONNX Runtime for Intel Macs. Use `load-dynamic`.

## Tests

```bash
cargo test --release                                        # no weights needed
ZEROTTS_TEST_MODEL=zeroweight-ai/ZeroTTS cargo test --release
```

`tests/fixtures.json` holds the Python package's answers. Regenerate it with
`tests/gen_fixtures.py` when the Python behaviour changes on purpose.
