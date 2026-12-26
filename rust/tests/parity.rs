//! Holds the port to the Python package's own answers (see gen_fixtures.py).
//!
//! Tests that need the weights run only when ZEROTTS_TEST_MODEL names a model
//! directory or repo id.

use serde_json::Value;
use std::ops::ControlFlow;
use std::sync::{LazyLock, Mutex, MutexGuard};
use zerotts::{CloneOptions, LoadOptions, SynthOptions, ZeroTts, audio, text};

static FIXTURES: LazyLock<Value> = LazyLock::new(|| {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
});

fn cases(kind: &str) -> &'static [Value] {
    FIXTURES[kind].as_array().unwrap()
}

/// One model shared by the tests, or `None` when there are no weights to test.
fn model() -> Option<MutexGuard<'static, ZeroTts>> {
    static MODEL: LazyLock<Option<Mutex<ZeroTts>>> = LazyLock::new(|| {
        let name = std::env::var("ZEROTTS_TEST_MODEL").ok()?;
        Some(Mutex::new(ZeroTts::from_pretrained(&name).unwrap()))
    });
    let model = MODEL.as_ref();
    if model.is_none() {
        eprintln!("skipped: set ZEROTTS_TEST_MODEL to run this test");
    }
    model.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn text_splitting_matches_python() {
    for case in cases("splitting") {
        let input = case["text"].as_str().unwrap();
        assert_eq!(
            text::normalize_punctuation(input),
            case["normalized"],
            "{input:?}"
        );
        assert_eq!(
            Value::from(text::chunk_text(input, 2.0)),
            case["chunks"],
            "{input:?}"
        );
        assert_eq!(
            text::clean_segment_punctuation(input),
            case["cleaned"],
            "{input:?}"
        );
    }
}

/// The same cases that hold the browser demo's normalizer to Python's.
#[test]
fn text_normalization_matches_python() {
    let repo = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let cases = std::fs::read(format!("{repo}/js/test/cases.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_slice(&cases).unwrap();
    assert!(cases.len() > 1000);
    for case in cases {
        let input = case["in"].as_str().unwrap();
        assert_eq!(
            text::normalize_vi_text(input),
            case["expected"],
            "{input:?}"
        );
    }
    // The crate carries its own copy, to be complete when packaged.
    let table = std::fs::read_to_string(format!(
        "{repo}/src/zerotts/text_norm/data/abbreviations.txt"
    ));
    assert!(table.unwrap() == include_str!("../data/abbreviations.txt"));
}

#[test]
fn resampling_matches_scipy() {
    for case in cases("resampling") {
        let rate = |key: &str| case[key].as_u64().unwrap() as u32;
        let got = audio::resample(&floats(&case["input"]), rate("from"), rate("to"));
        let want = floats(&case["output"]);
        assert_eq!(got.len(), want.len());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            worst < 1e-5,
            "{} -> {}: off by {worst}",
            case["from"],
            case["to"]
        );
    }
}

#[test]
fn trimming_keeps_the_speech() {
    let mut clip = vec![0f32; 48_000];
    clip.extend((0..24_000).map(|i| (i as f32 * 0.1).sin() * 0.3));
    clip.extend(vec![0f32; 48_000]);
    let trimmed = audio::trim_silence(&clip);
    assert!(
        (24_000..30_000).contains(&trimmed.len()),
        "{}",
        trimmed.len()
    );
    assert_eq!(audio::trim_silence(&[0.0; 100]).len(), 100);
    assert_eq!(audio::trim_silence(&[0.0; 9000]).len(), 9000);
}

#[test]
fn tokens_match_python() {
    let Some(tts) = model() else { return };
    for case in cases("tokens") {
        let input = case["text"].as_str().unwrap();
        assert_eq!(
            Value::from(tts.token_ids(input).unwrap()),
            case["ids"],
            "{input:?}"
        );
    }
}

#[test]
fn seeded_codes_match_python() {
    let Some(mut tts) = model() else { return };
    for case in cases("synthesis") {
        let voice = case["voice"]
            .as_str()
            .map(|name| tts.load_voice(name).unwrap());
        let options = SynthOptions {
            cfg_scale: case["cfg_scale"].as_f64().unwrap() as f32,
            seed: Some(case["seed"].as_u64().unwrap() as u32),
            ..Default::default()
        };
        let input = case["text"].as_str().unwrap();
        let codes = tts.generate_codes(input, voice.as_ref(), &options).unwrap();
        assert_eq!(
            Value::from(codes),
            case["codes"],
            "{input:?} seed {}",
            case["seed"]
        );
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Rounding changes which codes are drawn, so this checks the voice instead.
#[test]
fn int8_keeps_the_voice() {
    // Also the test that two models can be loaded at once. The first one downloads
    // the files, if needed.
    if model().is_none() {
        return;
    }
    let name = std::env::var("ZEROTTS_TEST_MODEL").unwrap();
    let options = LoadOptions {
        int8: true,
        ..Default::default()
    };
    let mut tts = ZeroTts::load(&name, &options).unwrap();
    let options = SynthOptions {
        seed: Some(5),
        ..Default::default()
    };
    let voices = ["maichi", "huuduc"].map(|name| tts.load_voice(name).unwrap());
    for (i, voice) in voices.iter().enumerate() {
        let text = "Xin chào các bạn, hôm nay chúng ta sẽ cùng nhau tìm hiểu về công nghệ.";
        let audio = tts.synthesize(text, voice, &options).unwrap();
        let seconds = audio.len() as f32 / tts.sample_rate() as f32;
        assert!((2.0..7.0).contains(&seconds), "{seconds} s");
        let clone = tts
            .clone_voice_from_samples(&audio, tts.sample_rate())
            .unwrap();
        let [same, other] = [i, 1 - i].map(|v| cosine(clone.latents(), voices[v].latents()));
        assert!(same > other, "{same} <= {other}");
    }
}

#[test]
fn streaming_produces_the_same_audio_and_can_stop() {
    let Some(mut tts) = model() else { return };
    let voice = tts.load_voice("maichi").unwrap();
    let options = SynthOptions {
        seed: Some(5),
        ..Default::default()
    };
    let input = "Một đoạn văn bản để kiểm tra chế độ phát trực tuyến.";
    let whole = tts.synthesize(input, &voice, &options).unwrap();
    let mut streamed = Vec::new();
    tts.synthesize_stream(input, &voice, &options, |chunk| {
        streamed.extend_from_slice(chunk);
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(whole.len(), streamed.len());
    let energy: f32 = whole.iter().map(|s| s * s).sum();
    let error: f32 = whole
        .iter()
        .zip(&streamed)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    assert!(
        energy > 1.0 && error < energy * 1e-3,
        "error {error} of energy {energy}"
    );

    let mut calls = 0;
    tts.synthesize_stream(input, &voice, &options, |_| {
        calls += 1;
        ControlFlow::Break(())
    })
    .unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn a_clone_sounds_like_its_source() {
    let Some(mut tts) = model() else { return };
    let dir = std::env::temp_dir().join(format!("zerotts-test-{}", std::process::id()));
    let shipped: Vec<_> = tts
        .list_voices()
        .iter()
        .map(|n| tts.load_voice(n).unwrap())
        .collect();
    let voice = tts.load_voice("giahuy").unwrap();
    let options = SynthOptions {
        seed: Some(1),
        ..Default::default()
    };
    let clip = tts
        .synthesize(
            "Hôm nay trời đẹp quá, mình cùng nhau đi dạo một vòng nhé.",
            &voice,
            &options,
        )
        .unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let reference = dir.join("reference.wav");
    audio::write_wav(&reference, &clip, tts.sample_rate()).unwrap();

    let options = CloneOptions {
        voices_dir: Some(dir.clone()),
        ..Default::default()
    };
    let clone = tts.clone_voice(&reference, "bản sao", &options).unwrap();
    let nearest = shipped
        .iter()
        .max_by(|a, b| {
            cosine(a.latents(), clone.latents()).total_cmp(&cosine(b.latents(), clone.latents()))
        })
        .unwrap();
    assert_eq!(nearest.name, "giahuy");
    for file in ["voice.npz", "voice.bin", "meta.json", "preview.wav"] {
        assert!(
            dir.join("bản_sao").join(file).is_file(),
            "{file} was not written"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
