//! The arithmetic of the frame decoder: matrix products in f32 or int8, and the
//! small vector functions around them.
//!
//! A frame reads every weight 16 times and caches do not hold them, so what
//! limits speed is memory. Weights are therefore stored in the exact order they
//! are read, in panels of [`WIDTH`] outputs that the threads share out.

use crate::pool::Awake;

/// Outputs per panel: the most that fit in registers as running sums (16 of 4
/// floats on ARM, 8 of 8 on x86).
const WIDTH: usize = 64;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row([f32; WIDTH]);

/// Four inputs' weights for each output, the unit of an int8 dot product.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row8([[i8; 4]; WIDTH]);

enum Weights {
    F32(Vec<Row>),
    /// With a scale for each output.
    I8(Vec<Row8>, Vec<f32>),
}

pub struct Matrix {
    inputs: usize,
    outputs: usize,
    weights: Weights,
}

/// Lets threads write to disjoint parts of one slice.
#[derive(Clone, Copy)]
struct SharedMut(*mut f32);
unsafe impl Sync for SharedMut {}

impl SharedMut {
    /// SAFETY: the range must be in bounds and no other thread may touch it.
    unsafe fn write(&self, at: usize, values: &[f32]) {
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), self.0.add(at), values.len()) }
    }
}

impl Matrix {
    /// Joins matrices that take the same input, each `inputs` rows by its own
    /// number of outputs, as ONNX stores them.
    pub fn new(inputs: usize, parts: &[Vec<f32>], int8: bool) -> Self {
        let outputs = parts.iter().map(|p| p.len() / inputs).sum();
        let columns: Vec<(&[f32], usize, usize)> = parts
            .iter()
            .flat_map(|p| {
                let width = p.len() / inputs;
                (0..width).map(move |column| (p.as_slice(), width, column))
            })
            .collect();
        let at = |input: usize, output: usize| {
            columns
                .get(output)
                .map_or(0.0, |&(part, width, column)| part[input * width + column])
        };
        let panels = usize::div_ceil(outputs, WIDTH);
        let weights = if int8 {
            assert!(inputs.is_multiple_of(4));
            let scales: Vec<f32> = (0..panels * WIDTH)
                .map(|o| (0..inputs).map(|i| at(i, o).abs()).fold(0.0, f32::max) / 127.0)
                .collect();
            let quantize = |i, o: usize| match scales[o] {
                0.0 => 0,
                scale => (at(i, o) / scale).round() as i8,
            };
            let row = |panel, group| {
                Row8(std::array::from_fn(|k| {
                    std::array::from_fn(|i| quantize(group * 4 + i, panel * WIDTH + k))
                }))
            };
            let rows = (0..panels).flat_map(|p| (0..inputs / 4).map(move |g| (p, g)));
            Weights::I8(rows.map(|(p, g)| row(p, g)).collect(), scales)
        } else {
            let rows = (0..panels).flat_map(|p| (0..inputs).map(move |i| (p, i)));
            let row = |(p, i)| Row(std::array::from_fn(|k| at(i, p * WIDTH + k)));
            Weights::F32(rows.map(row).collect())
        };
        Self {
            inputs,
            outputs,
            weights,
        }
    }

    /// Multiplies each row of `x`, applying `finish` to every piece of output
    /// along with the number of its first column.
    pub fn apply(
        &self,
        pool: &mut Awake,
        x: &[f32],
        y: &mut [f32],
        finish: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        let rows = x.len() / self.inputs;
        assert!(x.len() == rows * self.inputs && y.len() == rows * self.outputs);
        let y = SharedMut(y.as_mut_ptr());
        let store = |row: usize, panel: usize, mut out: [f32; WIDTH]| {
            let start = panel * WIDTH;
            let out = &mut out[..WIDTH.min(self.outputs - start)];
            finish(start, out);
            let y = &y;
            // SAFETY: each (row, panel) is computed once and is in bounds.
            unsafe { y.write(row * self.outputs + start, out) };
        };
        let panels = self.outputs.div_ceil(WIDTH);
        match &self.weights {
            Weights::F32(weights) => pool.run(panels, |p| {
                let panel = &weights[p * self.inputs..][..self.inputs];
                for (row, x) in x.chunks_exact(self.inputs).enumerate() {
                    store(row, p, product(panel, x));
                }
            }),
            Weights::I8(weights, scales) => {
                let (scale, x): (Vec<f32>, Vec<Vec<[i8; 4]>>) =
                    x.chunks_exact(self.inputs).map(quantize).unzip();
                let groups = self.inputs / 4;
                pool.run(panels, |p| {
                    let panel = &weights[p * groups..][..groups];
                    for (row, x) in x.iter().enumerate() {
                        let sums = product8(panel, x);
                        let scales = &scales[p * WIDTH..][..WIDTH];
                        let out =
                            std::array::from_fn(|k| sums[k] as f32 * (scale[row] * scales[k]));
                        store(row, p, out);
                    }
                });
            }
        }
    }
}

/// Defines functions compiled twice on x86, for any CPU and for AVX2 with FMA,
/// choosing at run time. `mul_add!(a, b, c)` is a * b + c with whichever the CPU
/// has: without FMA, `f32::mul_add` is a slow library call.
macro_rules! simd {
    ($($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block)*) => {$(
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn body<const FMA: bool>($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn avx2($($arg: $ty),*) $(-> $ret)? { body::<true>($($arg),*) }
                if has_avx2() {
                    // SAFETY: just checked.
                    return unsafe { avx2($($arg),*) };
                }
            }
            body::<{ cfg!(target_arch = "aarch64") }>($($arg),*)
        }
    )*};
}

#[inline(always)]
fn mul_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// e^x to about float precision, in a form compilers turn into vector code.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0; // adding 1.5 * 2^23 leaves an integer
    let x = x.clamp(-87.0, 88.0);
    let n = mul_add::<FMA>(x, std::f32::consts::LOG2_E, ROUND) - ROUND;
    let r = mul_add::<FMA>(n, -0.693_359_4, x);
    let r = mul_add::<FMA>(n, 2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        0.166_666_65,
        0.5,
        1.0,
        1.0,
    ] {
        p = mul_add::<FMA>(p, r, c);
    }
    let bits = (n + ROUND).to_bits().wrapping_sub(ROUND.to_bits());
    p * f32::from_bits(bits.wrapping_add(127) << 23)
}

const LANES: usize = 16;

#[inline(always)]
fn sum<const FMA: bool>(x: &[f32], y: &[f32], f: impl Fn(f32, f32, f32) -> f32) -> f32 {
    let mut sums = [0f32; LANES];
    for (x, y) in x
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(y.as_chunks::<LANES>().0)
    {
        for i in 0..LANES {
            sums[i] = f(sums[i], x[i], y[i]);
        }
    }
    sums.iter().sum()
}

simd! {
    fn product(panel: &[Row], x: &[f32]) -> [f32; WIDTH] {
        let mut sums = [0f32; WIDTH];
        for (weights, &x) in panel.iter().zip(x) {
            for (sum, weight) in sums.iter_mut().zip(&weights.0) {
                *sum = mul_add::<FMA>(x, *weight, *sum);
            }
        }
        sums
    }

    fn quantize(x: &[f32]) -> (f32, Vec<[i8; 4]>) {
        let mut max = [0f32; 4];
        let groups = x.as_chunks::<4>().0;
        for x in groups {
            for i in 0..4 {
                max[i] = if x[i].abs() > max[i] { x[i].abs() } else { max[i] };
            }
        }
        let scale = max.into_iter().fold(f32::MIN_POSITIVE, f32::max) / 127.0;
        let inverse = 1.0 / scale;
        let round = |x: f32| (x * inverse + 0.5f32.copysign(x)) as i32 as i8;
        (scale, groups.iter().map(|x| x.map(round)).collect())
    }

    /// x * sigmoid(x + bias) after adding `bias`: the feed-forward activation.
    pub fn silu(x: &mut [f32], bias: &[f32]) {
        for (x, bias) in x.iter_mut().zip(bias) {
            let v = *x + bias;
            *x = v / (1.0 + exp::<FMA>(-v));
        }
    }

    pub fn add(x: &mut [f32], y: &[f32]) {
        for (x, y) in x.iter_mut().zip(y) {
            *x += y;
        }
    }

    /// Layer normalization of one row, whose length is a multiple of 16.
    pub fn normalize(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
        const EPSILON: f32 = 1e-5;
        let n = x.len() as f32;
        let mean = sum::<FMA>(x, x, |s, x, _| s + x) / n;
        let variance = sum::<FMA>(x, x, |s, x, _| {
            mul_add::<FMA>(x - mean, x - mean, s)
        }) / n;
        let scale = 1.0 / (variance + EPSILON).sqrt();
        for i in 0..x.len().min(out.len()) {
            out[i] = mul_add::<FMA>((x[i] - mean) * scale, weight[i], bias[i]);
        }
    }

    /// Attention of one query row over the `keys` and `values` rows, `heads`
    /// ways. The width of a head must be a multiple of 16.
    pub fn attend(query: &[f32], keys: &[f32], values: &[f32], heads: usize, out: &mut [f32]) {
        let width = query.len();
        let head = width / heads;
        let scale = 1.0 / (head as f32).sqrt();
        let steps = keys.len() / width;
        let mut scores = vec![0f32; steps];
        out.fill(0.0);
        for h in (0..width).step_by(head) {
            let query = &query[h..][..head];
            for (score, keys) in scores.iter_mut().zip(keys.chunks_exact(width)) {
                *score = scale * sum::<FMA>(query, &keys[h..][..head], |s, q, k| {
                    mul_add::<FMA>(q, k, s)
                });
            }
            let max = scores.iter().copied().fold(f32::MIN, f32::max);
            scores.iter_mut().for_each(|s| *s = exp::<FMA>(*s - max));
            let total: f32 = scores.iter().sum();
            let out = &mut out[h..][..head];
            for (score, values) in scores.iter().zip(values.chunks_exact(width)) {
                let share = score / total;
                for (out, value) in out.iter_mut().zip(&values[h..][..head]) {
                    *out = mul_add::<FMA>(share, *value, *out);
                }
            }
        }
    }
}

fn product8(panel: &[Row8], x: &[[i8; 4]]) -> [i32; WIDTH] {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: just checked.
        return unsafe { product8_dotprod(panel, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: just checked.
        return unsafe { product8_avx2(panel, x) };
    }
    product8_any(panel, x)
}

fn product8_any(panel: &[Row8], x: &[[i8; 4]]) -> [i32; WIDTH] {
    let mut sums = [0i32; WIDTH];
    for (weights, x) in panel.iter().zip(x) {
        for (sum, w) in sums.iter_mut().zip(&weights.0) {
            for i in 0..4 {
                *sum += i32::from(w[i]) * i32::from(x[i]);
            }
        }
    }
    sums
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn product8_dotprod(panel: &[Row8], x: &[[i8; 4]]) -> [i32; WIDTH] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let mut sums = [vdupq_n_s32(0); WIDTH / 4];
    for (weights, &x) in panel.iter().zip(x) {
        let x = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_le_bytes(x.map(|b| b as u8))));
        for (sum, weights) in sums.iter_mut().zip(weights.0.as_chunks::<4>().0) {
            // SAFETY: `weights` is 16 bytes, and the CPU has the instruction.
            // The intrinsic for it is not stable yet.
            unsafe {
                let weights = vld1q_s8(weights.as_ptr().cast());
                asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                    inout(vreg) *sum, in(vreg) weights, in(vreg) x,
                    options(pure, nomem, nostack, preserves_flags));
            }
        }
    }
    let mut out = [0; WIDTH];
    for (out, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
        // SAFETY: `out` is 4 integers.
        unsafe { vst1q_s32(out.as_mut_ptr(), sum) };
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn product8_avx2(panel: &[Row8], x: &[[i8; 4]]) -> [i32; WIDTH] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut sums = [_mm256_setzero_si256(); WIDTH / 8];
    for (weights, &x) in panel.iter().zip(x) {
        // The instruction wants one unsigned factor, so the input's sign moves to
        // the weight. Neither exceeds 127, so its 16-bit sums cannot overflow.
        let x = _mm256_set1_epi32(i32::from_le_bytes(x.map(|b| b as u8)));
        let size = _mm256_abs_epi8(x);
        for (sum, weights) in sums.iter_mut().zip(weights.0.as_chunks::<8>().0) {
            // SAFETY: `weights` is 32 bytes.
            let weights = unsafe { _mm256_loadu_si256(weights.as_ptr().cast()) };
            let pairs = _mm256_maddubs_epi16(size, _mm256_sign_epi8(weights, x));
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
        }
    }
    let mut out = [0; WIDTH];
    for (out, sum) in out.as_chunks_mut::<8>().0.iter_mut().zip(sums) {
        // SAFETY: `out` is 8 integers.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), sum) };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::Pool;
    use crate::rng::Mt19937;

    fn random(rng: &mut Mt19937, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect()
    }

    #[test]
    fn products_match_plain_loops() {
        let mut rng = Mt19937::new(1);
        let (inputs, rows, widths) = (96, 3, [128, 70]);
        let parts = widths.map(|w| random(&mut rng, inputs * w));
        let x = random(&mut rng, rows * inputs);
        let mut expected = Vec::new();
        for x in x.chunks(inputs) {
            for (part, width) in parts.iter().zip(widths) {
                expected.extend((0..width).map(|o| {
                    (0..inputs).map(|i| x[i] * part[i * width + o]).sum::<f32>() + o as f32
                }));
            }
        }
        for threads in [1, 3] {
            for (int8, tolerance) in [(false, 1e-4), (true, 0.15)] {
                let matrix = Matrix::new(inputs, &parts, int8);
                let mut y = vec![0.0; expected.len()];
                matrix.apply(&mut Pool::new(threads).wake(), &x, &mut y, |start, y| {
                    for (i, y) in y.iter_mut().enumerate() {
                        let column = start + i;
                        *y += if column < widths[0] {
                            column
                        } else {
                            column - widths[0]
                        } as f32;
                    }
                });
                for (y, e) in y.iter().zip(&expected) {
                    assert!((y - e).abs() < tolerance, "{y} != {e} (int8: {int8})");
                }
            }
        }
    }

    #[test]
    fn int8_products_are_exact_at_the_extremes() {
        for (w, x) in [
            (127, 127),
            (-127, 127),
            (127, -127),
            (-127, -127),
            (0, -127),
        ] {
            let panel = vec![Row8([[w; 4]; WIDTH]); 512];
            let expected = [i32::from(w) * i32::from(x) * 2048; WIDTH];
            assert_eq!(product8(&panel, &[[x; 4]; 512]), expected);
            assert_eq!(product8_any(&panel, &[[x; 4]; 512]), expected);
        }
    }

    #[test]
    fn activation_matches_the_standard_library() {
        let x: Vec<f32> = (-4000..4000).map(|i| i as f32 / 40.0).collect();
        let mut y = x.clone();
        silu(&mut y, &vec![0.0; x.len()]);
        for (x, y) in x.iter().zip(y) {
            let expected = x / (1.0 + (-x).exp());
            assert!(
                (y - expected).abs() <= 1e-6 * x.abs().max(1e-3),
                "silu({x}) = {y}"
            );
        }
    }
}
