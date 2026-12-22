//! Deterministic, replayable pure-Rust PRNG and antithetic trial wrapper.
//!
//! Uses `Xoshiro256StarStar` seeded via `SplitMix64` so replay depends only on
//! the recorded `(algo, seed, trials)` tuple — independent of external crate
//! versions or platform `RandomState`.

use serde::{Deserialize, Serialize};

pub const DEFAULT_RNG_ALGO: &str = "xoshiro256ss-splitmix64-v1";
pub const DEFAULT_MC_TRIALS: usize = 1000;

/// Recorded RNG configuration for `ReplayManifest` determinism stamps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngSeedRecord {
    pub algo: String,
    pub seed: u64,
    pub trials: usize,
}

impl RngSeedRecord {
    pub fn new(seed: u64, trials: usize) -> Self {
        Self {
            algo: DEFAULT_RNG_ALGO.to_string(),
            seed,
            trials: trials.max(2),
        }
    }

    pub fn replay_stamp(&self) -> String {
        format!("{}:{:#018x}:trials={}", self.algo, self.seed, self.trials)
    }
}

impl Default for RngSeedRecord {
    fn default() -> Self {
        Self::new(0x5254_5232_2026_1222, DEFAULT_MC_TRIALS)
    }
}

/// Deterministic `Xoshiro256**` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: [u64; 4],
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut s = [next_sm(), next_sm(), next_sm(), next_sm()];
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0, 1)` using the top 53 bits.
    #[inline]
    pub fn gen_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Box-Muller standard normal `N(0, 1)`.
    #[inline]
    pub fn gen_std_normal(&mut self) -> f64 {
        let u1 = self.gen_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.gen_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Uniform `usize` in `0..upper` (returns 0 if `upper <= 1`).
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Uniform `i32` in `lo..=hi` (returns `lo` if `hi <= lo`).
    #[inline]
    pub fn gen_range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        let span = (hi as i64 - lo as i64 + 1) as u64;
        let offset = (self.next_u64() % span) as i64;
        (lo as i64 + offset) as i32
    }
}

/// Deterministic antithetic trial RNG source salvaged from `engine/src/montecarlo.rs`.
///
/// On even trials draws fresh `(N(0, 1), U(0, 1))` values and records them; on
/// the paired odd trial replays `(-z, 1 - u)` while falling back to the base
/// RNG if control-flow branches diverge.
pub struct AntitheticTrialRng<'a> {
    pub rng: &'a mut DeterministicRng,
    is_anti: bool,
    normals: &'a mut Vec<f64>,
    uniforms: &'a mut Vec<f64>,
    n_idx: usize,
    u_idx: usize,
}

impl<'a> AntitheticTrialRng<'a> {
    pub fn new(
        rng: &'a mut DeterministicRng,
        is_anti: bool,
        normals: &'a mut Vec<f64>,
        uniforms: &'a mut Vec<f64>,
    ) -> Self {
        if !is_anti {
            normals.clear();
            uniforms.clear();
        }
        Self {
            rng,
            is_anti,
            normals,
            uniforms,
            n_idx: 0,
            u_idx: 0,
        }
    }

    #[inline]
    pub fn gen_u(&mut self) -> f64 {
        if self.is_anti {
            if let Some(&prev) = self.uniforms.get(self.u_idx) {
                self.u_idx += 1;
                return 1.0 - prev;
            }
            self.rng.gen_f64()
        } else {
            let u = self.rng.gen_f64();
            self.uniforms.push(u);
            u
        }
    }

    #[inline]
    pub fn gen_std_normal(&mut self) -> f64 {
        if self.is_anti {
            if let Some(&prev) = self.normals.get(self.n_idx) {
                self.n_idx += 1;
                return -prev;
            }
            self.rng.gen_std_normal()
        } else {
            let z = self.rng.gen_std_normal();
            self.normals.push(z);
            z
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_rng_replays_identically() {
        let mut a = DeterministicRng::from_seed(42);
        let mut b = DeterministicRng::from_seed(42);
        for _ in 0..128 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let rec = RngSeedRecord::new(42, 1000);
        assert!(rec.replay_stamp().contains("xoshiro256ss"));
        assert!(rec.replay_stamp().contains("trials=1000"));
    }

    #[test]
    fn antithetic_rng_pairs_values() {
        let mut rng = DeterministicRng::from_seed(99);
        let mut normals = Vec::new();
        let mut uniforms = Vec::new();
        let (u0, z0) = {
            let mut t = AntitheticTrialRng::new(&mut rng, false, &mut normals, &mut uniforms);
            (t.gen_u(), t.gen_std_normal())
        };
        let (u1, z1) = {
            let mut t = AntitheticTrialRng::new(&mut rng, true, &mut normals, &mut uniforms);
            (t.gen_u(), t.gen_std_normal())
        };
        assert!((u0 + u1 - 1.0).abs() < 1e-12);
        assert!((z0 + z1).abs() < 1e-12);
    }
}
