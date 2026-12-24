//! Reading reference clips and writing WAV files.

use anyhow::{Context, Result, ensure};
use std::f64::consts::PI;
use std::io::Write;
use std::path::Path;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;

/// Decodes an audio file (wav, mp3, flac, ogg, m4a) to mono, returning the
/// samples and their rate. Fails once the clip runs past `max_sec`.
pub fn read_mono(path: impl AsRef<Path>, max_sec: f64) -> Result<(Vec<f32>, u32)> {
    let path = path.as_ref();
    let name = path.display();
    let file = std::fs::File::open(path).with_context(|| format!("opening {name}"))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    // No extension hint: recorders routinely write MPEG-4 into an ".mp3".
    let mut format = symphonia::default::get_probe()
        .probe(&Hint::new(), stream, Default::default(), Default::default())
        .with_context(|| format!("{name} is not an audio format this build reads"))?;
    let track = format
        .default_track(TrackType::Audio)
        .with_context(|| format!("{name} has no audio track"))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .with_context(|| format!("{name} has no audio track"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &Default::default())
        .with_context(|| format!("no decoder for the audio in {name}"))?;

    let mut mono = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut rate = 0;
    while let Some(packet) = format
        .next_packet()
        .with_context(|| format!("reading {name}"))?
    {
        if packet.track_id != track_id {
            continue;
        }
        let buffer = match decoder.decode(&packet) {
            Ok(buffer) => buffer,
            Err(SymphoniaError::DecodeError(_)) => continue, // one bad packet
            Err(e) => return Err(e).with_context(|| format!("decoding {name}")),
        };
        let channels = buffer.spec().channels().count().max(1);
        rate = buffer.spec().rate();
        interleaved.resize(buffer.samples_interleaved(), 0.0);
        buffer.copy_to_slice_interleaved(&mut interleaved);
        mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|f| f.iter().sum::<f32>() / channels as f32),
        );
        ensure!(
            mono.len() as f64 <= (max_sec + 0.5) * rate as f64,
            "{name} is longer than {max_sec:.0} seconds"
        );
    }
    ensure!(!mono.is_empty() && rate > 0, "{name} decoded to no audio");
    Ok((mono, rate))
}

/// Mono 16-bit PCM.
pub fn write_wav(path: impl AsRef<Path>, audio: &[f32], sample_rate: u32) -> Result<()> {
    let path = path.as_ref();
    let data_len = u32::try_from(audio.len() * 2).context("audio is too long for a WAV file")?;
    let mut out = Vec::with_capacity(44 + audio.len() * 2);
    out.extend(b"RIFF");
    out.extend(data_len.saturating_add(36).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // mono
    out.extend(sample_rate.to_le_bytes());
    out.extend((sample_rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data_len.to_le_bytes());
    out.extend(pcm16(audio));
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&out))
        .with_context(|| format!("writing {}", path.display()))
}

/// Little-endian signed 16-bit samples.
pub fn pcm16(audio: &[f32]) -> Vec<u8> {
    audio
        .iter()
        .flat_map(|s| {
            ((s * 32768.0).round_ties_even().clamp(-32768.0, 32767.0) as i16).to_le_bytes()
        })
        .collect()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while term > sum * 1e-17 {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

/// `scipy.signal.resample_poly` with its default Kaiser window, which is what
/// the Python package resamples references with.
pub fn resample(audio: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || audio.is_empty() {
        return audio.to_vec();
    }
    let g = gcd(from as usize, to as usize);
    let (up, down) = (to as usize / g, from as usize / g);
    let half = 10 * up.max(down);
    let cutoff = 1.0 / up.max(down) as f64;
    let mut filter: Vec<f64> = (0..=2 * half)
        .map(|n| {
            let t = n as f64 - half as f64;
            let sinc = if t == 0.0 {
                1.0
            } else {
                (PI * cutoff * t).sin() / (PI * cutoff * t)
            };
            let r = t / half as f64;
            sinc * bessel_i0(5.0 * (1.0 - r * r).max(0.0).sqrt())
        })
        .collect();
    let gain = up as f64 / filter.iter().sum::<f64>();
    filter.iter_mut().for_each(|h| *h *= gain);

    let out_len = (audio.len() * up).div_ceil(down);
    (0..out_len)
        .map(|m| {
            // Output m sits at `center` on the upsampled grid, input k at k * up.
            let center = m * down + half;
            let first = center.saturating_sub(2 * half).div_ceil(up);
            let last = (center / up).min(audio.len() - 1);
            (first..=last)
                .map(|k| audio[k] as f64 * filter[center - k * up])
                .sum::<f64>() as f32
        })
        .collect()
}

/// Cuts leading and trailing audio more than 30 dB below the loudest window.
/// The voice encoder was trained on clips trimmed exactly this way.
pub fn trim_silence(audio: &[f32]) -> &[f32] {
    const FRAME: usize = 2048;
    const HOP: usize = 512;
    if audio.len() < FRAME {
        return audio;
    }
    let rms: Vec<f64> = (0..=(audio.len() - FRAME) / HOP)
        .map(|i| {
            let frame = &audio[i * HOP..i * HOP + FRAME];
            (frame.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / FRAME as f64).sqrt()
        })
        .collect();
    let peak = rms.iter().copied().fold(0.0, f64::max);
    let loud = |r: &f64| 20.0 * (r.max(1e-10) / peak).log10() > -30.0;
    match (rms.iter().position(loud), rms.iter().rposition(loud)) {
        (Some(first), Some(last)) if peak > 0.0 => {
            &audio[first * HOP..(last * HOP + FRAME).min(audio.len())]
        }
        _ => audio,
    }
}
