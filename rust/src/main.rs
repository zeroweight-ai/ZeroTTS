use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
use std::io::{Read, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::Instant;
use zerotts::{CloneOptions, LoadOptions, SynthOptions, Voice, ZeroTts, audio, text};

/// Vietnamese text-to-speech on CPU, with streaming and voice cloning.
#[derive(Parser)]
#[command(name = "zerotts", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Option names match the Python CLI, underscores included.
#[derive(Subcommand)]
enum Command {
    /// Synthesize text to a wav file.
    #[command(rename_all = "snake_case")]
    Say {
        /// Text to speak, or '-' to read stdin.
        text: String,
        #[arg(short, long, default_value = "out.wav")]
        out: PathBuf,
        /// Voice name. Omit for the model's unconditional voice.
        #[arg(short, long)]
        voice: Option<String>,
        /// Read numbers, dates and acronyms as written, e.g. for text that is not
        /// Vietnamese.
        #[arg(long)]
        no_text_norm: bool,
        /// Split long text into segments and join the audio.
        #[arg(long)]
        chunk: bool,
        #[arg(long, default_value_t = 15.0)]
        max_chunk_sec: f64,
        /// Silence inserted between chunks.
        #[arg(long, default_value_t = 0.15)]
        gap_sec: f64,
        /// Write raw 16-bit mono PCM to stdout as it is generated, not a file.
        #[arg(long)]
        raw_stdout: bool,
        #[command(flatten)]
        sampling: Sampling,
        #[command(flatten)]
        model: Model,
    },
    /// List available voices.
    Voices {
        #[command(flatten)]
        model: Model,
    },
    /// Clone a voice from a reference clip.
    #[command(rename_all = "snake_case")]
    Clone {
        /// Reference audio: 3-30s of clean speech.
        ref_audio: PathBuf,
        /// Voice name.
        #[arg(short, long)]
        name: String,
        /// Comma-separated tags for the pack.
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        /// Where to write the pack [default: ~/.zerotts/voices].
        #[arg(long)]
        voices_dir: Option<PathBuf>,
        /// Immediately synthesize this text in the new voice.
        #[arg(long)]
        say: Option<String>,
        /// Output for --say.
        #[arg(short, long, default_value = "clone.wav")]
        out: PathBuf,
        #[command(flatten)]
        model: Model,
    },
    /// Measure speed and time to first audio.
    #[command(rename_all = "snake_case")]
    Bench {
        #[arg(
            long,
            default_value = "Xin chào các bạn, hôm nay chúng ta sẽ cùng nhau tìm hiểu về công nghệ."
        )]
        text: String,
        #[arg(short, long)]
        voice: Option<String>,
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
        runs: u32,
        #[command(flatten)]
        sampling: Sampling,
        #[command(flatten)]
        model: Model,
    },
}

#[derive(Args)]
#[command(rename_all = "snake_case")]
struct Model {
    /// HF repo id or local model directory.
    #[arg(long, default_value = zerotts::DEFAULT_REPO_ID)]
    model: String,
    /// HF revision to pin.
    #[arg(long)]
    revision: Option<String>,
    /// Threads per graph.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Use only files that are already downloaded.
    #[arg(long)]
    offline: bool,
    /// Run the slowest part in 8-bit integers: faster, slightly different output.
    #[arg(long)]
    int8: bool,
}

impl Model {
    fn load(self) -> Result<ZeroTts> {
        let options = LoadOptions {
            revision: self.revision,
            threads: self.threads,
            offline: self.offline,
            int8: self.int8,
        };
        ZeroTts::load(&self.model, &options)
    }
}

#[derive(Args)]
#[command(rename_all = "snake_case")]
struct Sampling {
    /// Above 1, guides toward the voice at 2x the per-frame cost.
    #[arg(long, default_value_t = 1.0)]
    cfg_scale: f32,
    #[arg(long, default_value_t = 0.8)]
    audio_temperature: f32,
    #[arg(long, default_value_t = 25)]
    audio_topk: usize,
    #[arg(long, default_value_t = 0.95)]
    audio_topp: f32,
    #[arg(long, default_value_t = 1.2)]
    audio_repetition_penalty: f32,
    /// Same seed, same audio.
    #[arg(long)]
    seed: Option<u32>,
}

impl Sampling {
    fn options(&self) -> SynthOptions {
        SynthOptions {
            cfg_scale: self.cfg_scale,
            audio_temperature: self.audio_temperature,
            audio_topk: self.audio_topk,
            audio_topp: self.audio_topp,
            audio_repetition_penalty: self.audio_repetition_penalty,
            seed: self.seed,
            ..Default::default()
        }
    }
}

fn load_voice(tts: &ZeroTts, name: Option<&str>) -> Result<Option<Voice>> {
    name.map(|n| tts.load_voice(n)).transpose()
}

fn seconds(tts: &ZeroTts, samples: usize) -> f64 {
    samples as f64 / tts.sample_rate() as f64
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Say {
            text,
            out,
            voice,
            no_text_norm,
            chunk,
            max_chunk_sec,
            gap_sec,
            raw_stdout,
            sampling,
            model,
        } => {
            let mut text = text;
            if text == "-" {
                text.clear();
                std::io::stdin().read_to_string(&mut text)?;
            }
            if !no_text_norm {
                text = text::normalize_vi_text(&text);
            }
            let segments = if chunk {
                text::segment(&text, max_chunk_sec)
            } else {
                vec![text]
            };
            ensure!(
                segments.iter().any(|s| !s.trim().is_empty()),
                "nothing to say"
            );
            let mut tts = model.load()?;
            let voice = load_voice(&tts, voice.as_deref())?;
            let options = sampling.options();
            let gap = vec![0f32; (gap_sec.max(0.0) * tts.sample_rate() as f64) as usize];

            let start = Instant::now();
            let mut audio = Vec::new();
            for (i, segment) in segments.iter().enumerate() {
                if segments.len() > 1 {
                    eprintln!("[{}/{}] {segment}", i + 1, segments.len());
                }
                if raw_stdout {
                    let mut stdout = std::io::stdout().lock();
                    let mut result = Ok(());
                    let mut write = |samples: &[f32]| {
                        result = stdout
                            .write_all(&audio::pcm16(samples))
                            .and_then(|()| stdout.flush());
                        if result.is_ok() {
                            ControlFlow::Continue(())
                        } else {
                            ControlFlow::Break(())
                        }
                    };
                    if i > 0 {
                        let _ = write(&gap);
                    }
                    tts.synthesize_stream(segment, voice.as_ref(), &options, &mut write)?;
                    result?;
                } else {
                    if i > 0 {
                        audio.extend(&gap);
                    }
                    audio.extend(tts.synthesize(segment, voice.as_ref(), &options)?);
                }
            }
            if !raw_stdout {
                let elapsed = start.elapsed().as_secs_f64();
                audio::write_wav(&out, &audio, tts.sample_rate())?;
                let duration = seconds(&tts, audio.len());
                println!(
                    "{}  {duration:.2}s audio in {elapsed:.2}s ({:.1}x realtime)",
                    out.display(),
                    duration / elapsed
                );
            }
        }
        Command::Voices { model } => {
            let tts = model.load()?;
            for name in tts.list_voices() {
                let voice = tts.load_voice(&name)?;
                let cloned = voice.meta["cloned"].as_bool().unwrap_or(false);
                println!(
                    "{name:20} {:8} {}",
                    if cloned { "cloned" } else { "shipped" },
                    voice.meta["description"].as_str().unwrap_or("")
                );
            }
        }
        Command::Clone {
            ref_audio,
            name,
            tags,
            voices_dir,
            say,
            out,
            model,
        } => {
            let mut tts = model.load()?;
            let start = Instant::now();
            let options = CloneOptions {
                voices_dir,
                tags,
                ..Default::default()
            };
            let voice = tts.clone_voice(&ref_audio, &name, &options)?;
            println!(
                "{} cloned in {:.1}s",
                voice.name,
                start.elapsed().as_secs_f64()
            );
            if let Some(text) = say {
                let audio = tts.synthesize(&text, &voice, &SynthOptions::default())?;
                audio::write_wav(&out, &audio, tts.sample_rate())?;
                println!("{}  {:.2}s", out.display(), seconds(&tts, audio.len()));
            }
        }
        Command::Bench {
            text,
            voice,
            runs,
            sampling,
            model,
        } => {
            let threads = model.threads;
            let mut tts = model.load()?;
            let voice = load_voice(&tts, voice.as_deref())?;
            let options = sampling.options();
            let mut speeds = Vec::new();
            let mut firsts = Vec::new();
            for run in 1..=runs {
                let start = Instant::now();
                let samples = tts.synthesize(&text, voice.as_ref(), &options)?.len();
                let wall = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let mut first = 0.0;
                tts.synthesize_stream(&text, voice.as_ref(), &options, |_| {
                    first = start.elapsed().as_secs_f64() * 1000.0;
                    ControlFlow::Break(())
                })?;
                let duration = seconds(&tts, samples);
                println!(
                    "run {run}: {duration:.2}s audio, {wall:.2}s wall, first audio {first:.0}ms, \
                     {:.1}x realtime",
                    duration / wall
                );
                speeds.push(duration / wall);
                firsts.push(first);
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            println!(
                "\nmedian over {runs}: {:.1}x realtime, first audio {:.0}ms, {threads} threads",
                median(&mut speeds),
                median(&mut firsts)
            );
        }
    }
    Ok(())
}
