//! The frame decoder: a small transformer that turns the model's hidden state
//! into one frame of audio codes, one codebook at a time, each code feeding the
//! next step. It is where most of the time goes, so it does not run in ONNX
//! Runtime; it computes what `local_frame_decode.onnx` computes, from the
//! weights in that file.

use crate::kernel::{self, Matrix};
use crate::onnx::Graph;
use crate::pool::{Awake, Pool};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// Not recorded in the model: the heads change no weight's shape.
const HEADS: usize = 8;

/// Sampling settings, with `topk` already resolved (never 0).
pub struct Sampling {
    pub cfg_scale: f32,
    pub text_temperature: f32,
    pub text_topk: usize,
    pub audio_temperature: f32,
    pub audio_topk: usize,
    pub audio_topp: f32,
    pub audio_repetition_penalty: f32,
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(graph: &Graph, name: &str, d: usize) -> Result<Self> {
        let get = |kind| graph.weight(&format!("{name}.{kind}"), &[d]);
        anyhow::Ok(Self {
            weight: get("weight")?,
            bias: get("bias")?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let d = self.weight.len();
        for (x, out) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            kernel::normalize(x, &self.weight, &self.bias, out);
        }
    }
}

struct Layer {
    norm_attention: Norm,
    query_key_value: Matrix,
    output: Matrix,
    norm_feed_forward: Norm,
    up: Matrix,
    up_bias: Vec<f32>,
    down: Matrix,
    down_bias: Vec<f32>,
    /// Keys and values so far: [batch row][step][d_model].
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct FrameDecoder {
    d_model: usize,
    codebook_size: usize,
    /// Steps per frame: the end-of-audio decision, then one per codebook.
    steps: usize,
    layers: Vec<Layer>,
    norm: Norm,
    /// Scores for (continue, end of audio).
    control: Matrix,
    heads: Vec<Matrix>,
    /// Added to each step's input.
    positions: Vec<Vec<f32>>,
    /// The input of the first codebook's step.
    first: Vec<f32>,
    /// Embeddings of each codebook's codes, the next step's input.
    embeddings: Vec<Vec<f32>>,
    pool: Pool,
}

impl FrameDecoder {
    pub fn load(
        path: &Path,
        d: usize,
        codebooks: usize,
        codebook_size: usize,
        threads: usize,
        int8: bool,
    ) -> Result<Self> {
        let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let graph = Graph::parse(&file)?;
        ensure!(d.is_multiple_of(HEADS * 16), "d_model {d} is not supported");
        let int8 = int8 || graph.is_quantized();
        let matrix = |node: &str, inputs, outputs| graph.used_by(node, &[inputs, outputs]);

        let layer = |i: usize| -> Result<Layer> {
            let weights = format!("backbone.local_transformer.blocks.{i}");
            let node = |name: &str| format!("/blocks.{i}/{name}/MatMul");
            let attention = |name: &str| matrix(&node(&format!("attn/{name}")), d, d);
            let up_bias = format!("{weights}.ffn.net.0.bias");
            let wide = graph.size(&up_bias)?;
            Ok(Layer {
                norm_attention: Norm::load(&graph, &format!("{weights}.norm_attn"), d)?,
                query_key_value: Matrix::new(
                    d,
                    &[
                        attention("q_proj")?,
                        attention("k_proj")?,
                        attention("v_proj")?,
                    ],
                    int8,
                ),
                output: Matrix::new(d, &[attention("out_proj")?], int8),
                norm_feed_forward: Norm::load(&graph, &format!("{weights}.norm_ffn"), d)?,
                up: Matrix::new(d, &[matrix(&node("ffn/net/net.0"), d, wide)?], int8),
                up_bias: graph.weight(&up_bias, &[wide])?,
                down: Matrix::new(wide, &[matrix(&node("ffn/net/net.3"), wide, d)?], int8),
                down_bias: graph.weight(&format!("{weights}.ffn.net.3.bias"), &[d])?,
                keys: Vec::new(),
                values: Vec::new(),
            })
        };
        let mut layers = vec![layer(0)?];
        while graph.has_node(&format!("/blocks.{}/attn/q_proj/MatMul", layers.len())) {
            layers.push(layer(layers.len())?);
        }

        // The exporter numbered repeated operations: a step has two additions, the
        // second for its position, and one product, for its scores.
        let nth = |op: &str, n: usize| match n {
            0 => op.to_string(),
            n => format!("{op}_{n}"),
        };
        let steps = codebooks + 1;
        Ok(Self {
            d_model: d,
            codebook_size,
            steps,
            layers,
            norm: Norm::load(&graph, "backbone.local_transformer.ln_f", d)?,
            control: Matrix::new(d, &[matrix("/lm_head/MatMul", d, 2)?], false),
            // Small, and they decide the code directly: not worth rounding.
            heads: (0..codebooks)
                .map(|i| {
                    let head = matrix(&nth("/MatMul", i), d, codebook_size)?;
                    Ok(Matrix::new(d, &[head], false))
                })
                .collect::<Result<_>>()?,
            positions: (0..steps)
                .map(|step| graph.used_by(&nth("/Add", (2 * step).saturating_sub(1)), &[1, 1, d]))
                .collect::<Result<_>>()?,
            first: graph.used_by("/Mul", &[1, 1, d])?,
            // The last code of a frame is not fed back.
            embeddings: (0..codebooks - 1)
                .map(|i| {
                    let name = format!("backbone.audio_embeddings.{i}.weight");
                    graph.weight(&name, &[codebook_size + 1, d])
                })
                .collect::<Result<_>>()?,
            pool: Pool::new(threads),
        })
    }

    /// Samples one frame. `hidden` is one row, or two for guidance, the second
    /// being the unconditional one. `seen` marks the codes each codebook has used
    /// and is updated. Returns whether the audio ends here, and the codes.
    pub fn decode(
        &mut self,
        hidden: &[f32],
        forbid_end: bool,
        sampling: &Sampling,
        seen: &mut [bool],
        control_u: f32,
        audio_u: &[f32],
    ) -> (bool, Vec<i32>) {
        let d = self.d_model;
        let batch = hidden.len() / d;
        for layer in &mut self.layers {
            layer.keys.resize(batch * self.steps * d, 0.0);
            layer.values.resize(batch * self.steps * d, 0.0);
        }
        let mut pool = self.pool.wake();

        // The first two steps' inputs are both known, so they run together.
        let mut x = Vec::with_capacity(batch * 2 * d);
        for hidden in hidden.chunks_exact(d) {
            for (input, position) in [hidden, &self.first].into_iter().zip(&self.positions) {
                x.extend(input.iter().zip(position).map(|(a, b)| a + b));
            }
        }
        run_layers(
            &mut self.layers,
            &self.norm,
            &mut pool,
            &mut x,
            batch,
            0,
            self.steps,
        );

        let mut control = [0f32; 2];
        self.control
            .apply(&mut pool, &x[..d], &mut control, |_, _| {});
        if forbid_end {
            control[1] = f32::NEG_INFINITY;
        }
        let ended = sample(
            &control,
            control_u,
            sampling.text_temperature,
            sampling.text_topk,
            1.0,
        ) == 1;

        // Only the second step's rows from here on.
        let mut x: Vec<f32> = x
            .chunks_exact(2 * d)
            .flat_map(|rows| &rows[d..])
            .copied()
            .collect();
        let mut codes = Vec::with_capacity(self.heads.len());
        let mut logits = vec![0f32; batch * self.codebook_size];
        for (book, head) in self.heads.iter().enumerate() {
            head.apply(&mut pool, &x, &mut logits, |_, _| {});
            let (scores, unconditional) = logits.split_at_mut(self.codebook_size);
            for (score, other) in scores.iter_mut().zip(unconditional) {
                *score += (sampling.cfg_scale - 1.0) * (*score - *other);
            }
            let seen = &mut seen[book * self.codebook_size..][..self.codebook_size];
            let penalty = sampling.audio_repetition_penalty;
            for (score, _) in scores.iter_mut().zip(&*seen).filter(|(_, seen)| **seen) {
                *score = if *score < 0.0 {
                    *score * penalty
                } else {
                    *score / penalty
                };
            }
            let code = sample(
                scores,
                audio_u[book],
                sampling.audio_temperature,
                sampling.audio_topk,
                sampling.audio_topp,
            );
            seen[code] = true;
            codes.push(code as i32);

            let Some(table) = self.embeddings.get(book) else {
                break;
            };
            let step = book + 2;
            for x in x.chunks_exact_mut(d) {
                x.copy_from_slice(&table[code * d..][..d]);
                kernel::add(x, &self.positions[step]);
            }
            run_layers(
                &mut self.layers,
                &self.norm,
                &mut pool,
                &mut x,
                batch,
                step,
                self.steps,
            );
        }
        (ended, codes)
    }
}

/// Runs the transformer over `x`, [batch][new steps][d_model], in place. The
/// first new step is number `start`.
fn run_layers(
    layers: &mut [Layer],
    norm: &Norm,
    pool: &mut Awake,
    x: &mut [f32],
    batch: usize,
    start: usize,
    steps: usize,
) {
    let d = norm.weight.len();
    let rows = x.len() / d;
    let new = rows / batch;
    let mut normed = vec![0f32; rows * d];
    let mut projected = vec![0f32; rows * 3 * d];
    let mut wide = Vec::new();
    for layer in layers {
        layer.norm_attention.apply(x, &mut normed);
        layer
            .query_key_value
            .apply(pool, &normed, &mut projected, |_, _| {});
        for (i, projected) in projected.chunks_exact(3 * d).enumerate() {
            let (row, step) = (i / new, start + i % new);
            let (query, key_value) = projected.split_at(d);
            let (key, value) = key_value.split_at(d);
            let cache = row * steps * d;
            layer.keys[cache + step * d..][..d].copy_from_slice(key);
            layer.values[cache + step * d..][..d].copy_from_slice(value);
            let so_far = cache..cache + (step + 1) * d;
            kernel::attend(
                query,
                &layer.keys[so_far.clone()],
                &layer.values[so_far],
                HEADS,
                &mut normed[i * d..][..d],
            );
        }
        let mut change = std::mem::take(&mut wide);
        change.resize(rows * d, 0.0);
        layer.output.apply(pool, &normed, &mut change, |_, _| {});
        kernel::add(x, &change);

        layer.norm_feed_forward.apply(x, &mut normed);
        wide = change;
        wide.resize(rows * layer.up_bias.len(), 0.0);
        layer.up.apply(pool, &normed, &mut wide, |start, y| {
            kernel::silu(y, &layer.up_bias[start..]);
        });
        layer.down.apply(pool, &wide, &mut normed, |start, y| {
            kernel::add(y, &layer.down_bias[start..]);
        });
        kernel::add(x, &normed);
    }
    normed.copy_from_slice(x);
    norm.apply(&normed, x);
}

/// Draws an index from `scores`, limited to the `topk` best and then to the best
/// ones holding `topp` of the probability. `u` is uniform in [0, 1).
fn sample(scores: &[f32], u: f32, temperature: f32, topk: usize, topp: f32) -> usize {
    let temperature = temperature.max(1e-4);
    let topk = topk.clamp(1, scores.len());
    let mut ranked: Vec<(usize, f32)> =
        scores.iter().map(|s| s / temperature).enumerate().collect();
    // Ties go to the lower index, as in the graph.
    let better = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if topk < ranked.len() {
        ranked.select_nth_unstable_by(topk - 1, better);
        ranked.truncate(topk);
    }
    ranked.sort_unstable_by(better);

    let best = ranked[0].1;
    let mut weights: Vec<f32> = ranked.iter().map(|(_, s)| (s - best).exp()).collect();
    let total: f32 = weights.iter().sum();
    let topp = topp.clamp(1e-6, 1.0) * total;
    let mut before = 0.0;
    // The one that crosses the threshold still counts.
    let kept = weights.iter().take_while(|&&w| {
        let keep = before <= topp;
        before += w;
        keep
    });
    let kept = kept.count();
    weights.truncate(kept);

    let target = u.clamp(0.0, 0.999_999) * weights.iter().sum::<f32>();
    let mut reached = 0.0;
    let chosen = weights.iter().position(|w| {
        reached += w;
        reached > target
    });
    ranked[chosen.unwrap_or(0)].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_respects_its_limits() {
        let scores = [0.0, 2.0, 1.0, 2.0];
        assert_eq!(
            sample(&scores, 0.0, 1.0, 4, 1.0),
            1,
            "ties go to the lower index"
        );
        assert_eq!(sample(&scores, 0.99, 1.0, 2, 1.0), 3, "only the two best");
        assert_eq!(
            sample(&scores, 0.99, 1.0, 4, 0.1),
            1,
            "only the first reaches topp"
        );
        assert_eq!(sample(&scores, 0.99, 1e-9, 1, 1.0), 1);
        assert_eq!(sample(&[1.0, f32::NEG_INFINITY], 0.999_999, 1.0, 2, 1.0), 0);
    }
}
