//! NumPy's legacy generator, so a seed means the same thing here and in Python:
//! `np.random.seed(s)` followed by `np.random.random()`.

const N: usize = 624;
const M: usize = 397;

pub struct Mt19937 {
    state: [u32; N],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: N }
    }

    /// Seeded from the OS, for calls that do not ask for reproducibility.
    pub fn from_entropy() -> Self {
        use std::hash::{BuildHasher, Hasher};
        let hash = std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish();
        Self::new((hash ^ (hash >> 32)) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            for i in 0..N {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
                let mag = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + M) % N] ^ (y >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Uniform in [0, 1), 53-bit, then narrowed as `.astype(np.float32)` does.
    pub fn uniform(&mut self) -> f32 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        ((a * 67_108_864.0 + b) / 9_007_199_254_740_992.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_seed_42() {
        let mut rng = Mt19937::new(42);
        let want = [0.374_540_12f32, 0.950_714_3, 0.731_993_9, 0.598_658_5];
        for w in want {
            assert!((rng.uniform() - w).abs() < 1e-6);
        }
    }
}
