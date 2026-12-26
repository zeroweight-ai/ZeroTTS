# ZeroTTS in Rust

[ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) as a Rust library and a
single command-line program, with no Python. It runs the published ONNX model
faster than the Python package, and generates the same speech for the same text,
voice and seed. Streaming and voice cloning are included.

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

Options have the same names as in the Python CLI. Three are new: `--offline`,
`--int8` (see [Speed](#speed)), and `--raw_stdout`, which writes 48 kHz 16-bit
mono PCM as it is generated:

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

The command line reads numbers, dates and acronyms as Vietnamese words, like the
Python one (`--no_text_norm` turns it off). The library does not do it by itself:
call `zerotts::text::normalize_vi_text` first. Split long text with
`zerotts::text::segment` and synthesize each part.

## Speed

The frame decoder, the slowest part of the model, does not run in ONNX Runtime
here. It has its own multi-threaded kernels ([`src/kernel.rs`](src/kernel.rs))
for ARM (NEON) and x86 (AVX2), and reads its weights from the same model files.

Times faster than real time, at 4 threads:

| | Python | Rust | Rust, `--int8` |
|---|---:|---:|---:|
| Apple M4 Pro | 3.8x | **6.2x** | **9.8x** |

| | Rust with only ONNX Runtime | Rust | Rust, `--int8` |
|---|---:|---:|---:|
| 4-core ARM server (Neoverse N2) | 1.4x | **2.4x** | **3.7x** |
| x86 server, 4 virtual cores (EPYC 9V74) | 1.1x | **1.4x** | **2.9x** |
| Windows x86, GitHub runner | 0.8–1.1x | **1.4x** | **2.6x** |

More threads help up to the number of fast physical cores. In ONNX Runtime they
made no difference to this part.

`--int8` (`LoadOptions { int8: true, .. }`) runs the frame decoder in 8-bit
integers. The same seed then gives slightly different speech. For the rest of the
model in int8 too, build the int8 model with
[`tools/quantize_onnx_int8.py`](https://github.com/zeroweight-ai/ZeroTTS#quantization)
and pass its directory with `--model`; the kernels use its weights as well.

ONNX Runtime still runs the other parts. The official library is a little faster
than the built-in one: build with `--no-default-features --features load-dynamic`
and set `ORT_DYLIB_PATH` to the library file from an
[ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases).

## Differences from the Python package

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
