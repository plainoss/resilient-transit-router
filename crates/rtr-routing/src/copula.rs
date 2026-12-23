//! Pure-safe-Rust statistical helpers and Student-`t` copula math salvaged
//! from `engine/src/{delay_model,rtrp,montecarlo}.rs`.
//!
//! Upgrades copula degrees of freedom to continuous [`rtr_core::StudentNu`]
//! (`0.0` = Gaussian sentinel, `>= 3.0` = continuous Student-`t`) and keeps
//! factor loadings strictly in [`rtr_core::FactorVec`] (16 floats), never
//! conflated with [`rtr_core::LevelTag`].

use rtr_core::{FactorVec, StudentNu, WalkPace};

use crate::forecast::{DELAY_BIN_BOUNDS_MIN, NUM_DELAY_BINS};
use crate::rng::DeterministicRng;

/// Abramowitz & Stegun 7.1.26 standard normal CDF approximation.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    (0.5 * (1.0 + sign * y)).clamp(0.0, 1.0)
}

/// Peter Acklam rational approximation for the inverse standard normal CDF.
#[inline]
pub fn norm_inv_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Lanczos approximation of `ln(Gamma(x))` for `x > 0`.
fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().abs().max(1e-300).ln()
            - ln_gamma(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut s = 0.999_999_999_999_809_9;
        for (i, &c) in COEFFS.iter().enumerate() {
            s += c / (z + (i as f64) + 1.0);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
    }
}

/// Regularized incomplete beta function `I_x(a, b)` via modified Lentz
/// continued fraction (Numerical Recipes `betai`/`betacf`).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 1e-14;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa1 = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa1 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa1 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

fn reg_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Precomputed per-query Student-`t` CDF parameters so `ln_gamma` is never
/// evaluated inside the Monte Carlo inner loop.
#[derive(Debug, Clone, Copy)]
pub struct StudentTCdfParams {
    pub df: f64,
    pub half_df: f64,
    pub log_beta_norm: f64,
    pub split_x: f64,
    pub nu: StudentNu,
}

impl StudentTCdfParams {
    /// Returns `None` for the Gaussian sentinel (`nu == 0.0`).
    pub fn new(nu: StudentNu) -> Option<Self> {
        if nu.is_gaussian() {
            return None;
        }
        let df = f64::from(nu.get());
        let half_df = 0.5 * df;
        let b = 0.5;
        let log_beta_norm = ln_gamma(half_df + b) - ln_gamma(half_df) - ln_gamma(b);
        let split_x = (half_df + 1.0) / (half_df + b + 2.0);
        Some(Self {
            df,
            half_df,
            log_beta_norm,
            split_x,
            nu,
        })
    }

    #[inline]
    pub fn cdf(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return if x.is_sign_negative() { 0.0 } else { 1.0 };
        }
        let x_beta = self.df / (self.df + x * x);
        let ib = if x_beta <= 0.0 {
            0.0
        } else if x_beta >= 1.0 {
            1.0
        } else {
            let a = self.half_df;
            let b = 0.5;
            let bt = (self.log_beta_norm + a * x_beta.ln() + b * (1.0 - x_beta).ln()).exp();
            if x_beta < self.split_x {
                bt * betacf(a, b, x_beta) / a
            } else {
                1.0 - bt * betacf(b, a, 1.0 - x_beta) / b
            }
        };
        if x >= 0.0 {
            (1.0 - 0.5 * ib).clamp(0.0, 1.0)
        } else {
            (0.5 * ib).clamp(0.0, 1.0)
        }
    }
}

/// Precomputed Marsaglia-Tsang parameters for `chi^2(nu)`.
#[derive(Debug, Clone, Copy)]
pub struct Chi2Params {
    pub d: f64,
    pub c: f64,
    pub fallback_nu: f64,
}

impl Chi2Params {
    pub fn new(nu: StudentNu) -> Option<Self> {
        if nu.is_gaussian() {
            return None;
        }
        let alpha = 0.5 * f64::from(nu.get());
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        Some(Self {
            d,
            c,
            fallback_nu: f64::from(nu.get()),
        })
    }

    #[inline]
    pub fn sample(&self, rng: &mut DeterministicRng) -> f64 {
        for _ in 0..1024 {
            let z = rng.gen_std_normal();
            let v = 1.0 + self.c * z;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = rng.gen_f64().clamp(1e-12, 1.0 - 1e-12);
            let z2 = z * z;
            if u < 1.0 - 0.0331 * (z2 * z2) || u.ln() < 0.5 * z2 + self.d * (1.0 - v3 + v3.ln()) {
                return (2.0 * self.d * v3).max(1e-12);
            }
        }
        self.fallback_nu
    }
}

/// Allocation-free hot-path copula uniform using precomputed `f64` loadings
/// and optional [`StudentTCdfParams`] (for `alpha_mult == 1.0`).
#[inline]
pub fn factor_copula_u_fast(
    loadings: &[f64; FactorVec::DIM],
    idio_sd: f64,
    z_macro: &[f64; FactorVec::DIM],
    eps_e: f64,
    t_scale: f64,
    t_params: Option<&StudentTCdfParams>,
) -> f64 {
    let mut dot = 0.0f64;
    for i in 0..FactorVec::DIM {
        dot += loadings[i] * z_macro[i];
    }
    let z_e = dot + idio_sd * eps_e;
    match t_params {
        None => norm_cdf(z_e).clamp(1e-12, 1.0 - 1e-12),
        Some(tp) => tp.cdf(t_scale * z_e).clamp(1e-12, 1.0 - 1e-12),
    }
}

/// Student-`t` CDF supporting continuous `f32` degrees of freedom via
/// [`StudentNu`] (`0.0` = Gaussian sentinel, `>= 3.0` = Student-`t`).
#[inline]
pub fn student_t_cdf(x: f64, nu: StudentNu) -> f64 {
    if nu.is_gaussian() {
        return norm_cdf(x);
    }
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    let df = f64::from(nu.get());
    let x_beta = df / (df + x * x);
    let ib = reg_incomplete_beta(0.5 * df, 0.5, x_beta);
    if x >= 0.0 {
        (1.0 - 0.5 * ib).clamp(0.0, 1.0)
    } else {
        (0.5 * ib).clamp(0.0, 1.0)
    }
}

/// Marsaglia-Tsang sampler for `chi^2(nu)` supporting continuous `f32` `nu >= 3.0`.
/// Returns `1.0` for the Gaussian sentinel (`nu == 0.0`).
#[inline]
pub fn sample_chi2_nu(rng: &mut DeterministicRng, nu: StudentNu) -> f64 {
    if nu.is_gaussian() {
        return 1.0;
    }
    let alpha = 0.5 * f64::from(nu.get());
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    // Bounded rejection loop guarantees termination without panicking even on
    // pathological inputs while keeping acceptance probability > 99.999999%.
    for _ in 0..1024 {
        let z = rng.gen_std_normal();
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.gen_f64().clamp(1e-12, 1.0 - 1e-12);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * (z2 * z2) || u.ln() < 0.5 * z2 + d * (1.0 - v3 + v3.ln()) {
            return (2.0 * d * v3).max(1e-12);
        }
    }
    f64::from(nu.get())
}

/// Computes correlated copula uniform `u in (0, 1)` from a 16-factor
/// [`FactorVec`], macro latent draws `z_macro`, idiosyncratic draw `eps_e`,
/// regime scaling `alpha_mult`, Student-`t` scale `t_scale`, and `StudentNu`.
#[inline]
pub fn factor_copula_u(
    factor_vec: &FactorVec,
    idio_sd: f32,
    z_macro: &[f64; FactorVec::DIM],
    eps_e: f64,
    alpha_mult: f64,
    t_scale: f64,
    nu: StudentNu,
) -> f64 {
    let a = if alpha_mult.is_finite() {
        alpha_mult.clamp(0.0, 2.0)
    } else {
        1.0
    };
    let mut loadings = [0.0f64; FactorVec::DIM];
    let mut norm_sq = 0.0f64;
    let l_scale = a.sqrt();
    for (i, &lv) in factor_vec.as_slice().iter().enumerate() {
        let scaled = f64::from(lv) * l_scale;
        loadings[i] = scaled;
        norm_sq += scaled * scaled;
    }
    let eff_idio = if (a - 1.0).abs() < 1e-9 {
        f64::from(idio_sd).max(0.0)
    } else {
        if norm_sq > 0.99 * 0.99 {
            let cap = 0.99 / norm_sq.sqrt();
            norm_sq = 0.0;
            for lv in &mut loadings {
                *lv *= cap;
                norm_sq += (*lv) * (*lv);
            }
        }
        (1.0 - norm_sq).max(0.0).sqrt()
    };
    let mut dot = 0.0f64;
    for (lv, zm) in loadings.iter().zip(z_macro.iter()) {
        dot += lv * zm;
    }
    let z_e = dot + eff_idio * eps_e;
    if nu.is_gaussian() {
        norm_cdf(z_e).clamp(1e-12, 1.0 - 1e-12)
    } else {
        student_t_cdf(t_scale * z_e, nu).clamp(1e-12, 1.0 - 1e-12)
    }
}

/// Realistic credit for an announced live departure delay on the outgoing train:
/// 1-minute door-closing haircut and 15% recovery discount (salvaged from `montecarlo.rs`).
#[inline]
pub fn credited_live_dep_delay_min(raw_live_dep_min: i32) -> f64 {
    let d = f64::from(raw_live_dep_min.clamp(0, 180));
    if d <= 1.0 {
        0.0
    } else {
        ((d - 1.0) * 0.85).max(0.0)
    }
}

/// Exact Gram-Schmidt orthogonalized Gaussian copula latent normal for a
/// downstream leg conditioned on `z_dep` and hub shock `z_hub` (salvaged from `montecarlo.rs`).
#[inline]
pub fn gram_schmidt_coupled_z_leg(
    z_hub: f64,
    z_dep: f64,
    rho_dest: f64,
    rho_dep: f64,
    a: f64,
    is_final_leg: bool,
    eps: f64,
) -> f64 {
    let c_hub = if is_final_leg { 0.605 } else { 0.1225 };
    let gamma = c_hub * rho_dep.max(0.0).sqrt();
    let z_dest_perp = (z_hub - gamma * z_dep) / (1.0 - gamma * gamma).max(1e-6).sqrt();
    a * z_dep
        + (1.0 - a * a).max(0.0).sqrt()
            * (rho_dest.max(0.0).sqrt() * z_dest_perp
                + (1.0 - rho_dest.max(0.0)).max(0.0).sqrt() * eps)
}

/// Right-skewed asymmetric triangular walk distribution `(w_min, w_mode, w_max)`.
/// Salvaged from `engine/src/montecarlo.rs::walk_triangular_params_with_platform`.
#[allow(clippy::too_many_arguments)]
pub fn walk_triangular_params_with_platform(
    eff_walk_min: f64,
    floor_walk_min: f64,
    is_user_override: bool,
    walk_pace: WalkPace,
    is_same_platform: bool,
    is_same_island: bool,
    distance_m: Option<f64>,
) -> (f64, f64, f64) {
    let delta_plat = if !is_user_override && !is_same_platform && !is_same_island {
        match distance_m {
            Some(d) if d > 1.0 && d < 600.0 => (1.3 * (d - 100.0) / 60.0).clamp(-1.5, 2.5),
            _ => 0.0,
        }
    } else {
        0.0
    };
    let w_floor = if !is_user_override && is_same_platform {
        1.5
    } else if !is_user_override && is_same_island {
        2.0
    } else {
        floor_walk_min.max(2.0)
    };
    let mut w_mode = if is_user_override {
        eff_walk_min.max(2.0)
    } else {
        (eff_walk_min + delta_plat).max(w_floor)
    };
    let (down, up) = if is_user_override {
        (
            (0.12 * w_mode).clamp(0.5, 1.5),
            (0.20 * w_mode).clamp(0.8, 2.2),
        )
    } else if is_same_platform || is_same_island {
        (0.5, if is_same_platform { 1.0 } else { 1.5 })
    } else if walk_pace == WalkPace::Fast {
        (
            (0.15 * w_mode).clamp(0.5, 2.0),
            (0.25 * w_mode).clamp(1.0, 2.8),
        )
    } else {
        (
            (0.22 * w_mode).clamp(0.8, 2.5),
            (0.42 * w_mode).clamp(1.5, 4.5),
        )
    };
    let floor_bound = if is_user_override || is_same_platform {
        1.5
    } else {
        w_floor
    };
    let w_min = (w_mode - down).max(floor_bound);
    w_mode = w_mode.max(w_min);
    let w_max = (w_mode + up).max(w_min + 0.5);
    (w_min, w_mode, w_max)
}

/// Inverse-CDF sampler for `Triangular(a, c, b)`.
#[inline]
pub fn sample_triangular_with<F: FnMut() -> f64>(mut gen_u: F, a: f64, c: f64, b: f64) -> f64 {
    let span = b - a;
    if span <= 1e-9 {
        return c;
    }
    let u = gen_u().clamp(0.0, 1.0);
    let fc = ((c - a) / span).clamp(0.0, 1.0);
    if u < fc {
        a + (u * span * (c - a)).max(0.0).sqrt()
    } else {
        b - ((1.0 - u) * span * (b - c)).max(0.0).sqrt()
    }
}

/// Precomputes cumulative 15-bin delay CDF for fast repeated inverse-CDF sampling.
#[inline]
pub fn precompute_pmf15_cdf(
    pmf: &[f32; NUM_DELAY_BINS],
) -> ([f64; NUM_DELAY_BINS], [f64; NUM_DELAY_BINS]) {
    let mut probs = [0.0f64; NUM_DELAY_BINS];
    let mut cdfs = [0.0f64; NUM_DELAY_BINS];
    let mut acc = 0.0f64;
    for b in 0..NUM_DELAY_BINS {
        let p_b = f64::from(pmf[b]).max(0.0);
        probs[b] = p_b;
        acc += p_b;
        cdfs[b] = acc;
    }
    (probs, cdfs)
}

/// Continuous inverse-CDF sampling using precomputed `(probs, cdfs)`.
#[inline]
pub fn sample_delay_from_cdf15(
    probs: &[f64; NUM_DELAY_BINS],
    cdfs: &[f64; NUM_DELAY_BINS],
    u: f64,
) -> f64 {
    let mut prev_cdf = 0.0f64;
    for (b, &(lo, hi)) in DELAY_BIN_BOUNDS_MIN.iter().enumerate() {
        let cdf = cdfs[b];
        if u <= cdf || b == NUM_DELAY_BINS - 1 {
            if b == 0 {
                return 0.0;
            }
            let p_b = probs[b];
            let frac = if p_b > 1e-12 {
                ((u - prev_cdf) / p_b).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (lo + frac * (hi - lo)).max(0.0);
        }
        prev_cdf = cdf;
    }
    0.0
}

/// Uniform-weight entropic risk combination (avoids allocating a `probs` buffer).
#[inline]
pub fn entropic_combine_uniform(vals: &[f64], theta: f64) -> f64 {
    let count = vals.len();
    if count == 0 {
        return 1e12;
    }
    if count == 1 {
        return vals[0];
    }
    let inv_n = 1.0 / (count as f64);
    if theta <= 1e-6 {
        vals.iter().copied().sum::<f64>() * inv_n
    } else {
        let mut m = f64::NEG_INFINITY;
        for &v in vals {
            if v > m {
                m = v;
            }
        }
        let mut s = 0.0;
        for &v in vals {
            s += (theta * (v - m)).exp();
        }
        m + (s * inv_n).max(1e-300).ln() / theta
    }
}

/// Continuous inverse-CDF sampling of the 15-bin discrete delay PMF.
#[inline]
pub fn sample_delay_from_pmf15(pmf: &[f32; NUM_DELAY_BINS], u: f64) -> f64 {
    let mut prev_cdf = 0.0f64;
    for (b, (&p_raw, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let p_b = f64::from(p_raw).max(0.0);
        let cdf = prev_cdf + p_b;
        if u <= cdf || b == NUM_DELAY_BINS - 1 {
            if b == 0 {
                return 0.0;
            }
            let frac = if p_b > 1e-12 {
                ((u - prev_cdf) / p_b).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (lo + frac * (hi - lo)).max(0.0);
        }
        prev_cdf = cdf;
    }
    0.0
}

/// Entropic risk combination for two outcome branches (salvaged from `meat.rs`).
#[inline]
pub fn entropic_combine_two(p1: f64, v1: f64, p2: f64, v2: f64, theta: f64) -> f64 {
    if theta <= 1e-6 {
        p1 * v1 + p2 * v2
    } else {
        let m = v1.max(v2);
        let s = p1 * (theta * (v1 - m)).exp() + p2 * (theta * (v2 - m)).exp();
        if s <= 1e-300 { m } else { m + s.ln() / theta }
    }
}

/// Entropic risk combination across a slice of `(prob, value)` pairs.
#[inline]
pub fn entropic_combine_slices(probs: &[f64], vals: &[f64], theta: f64) -> f64 {
    let count = probs.len().min(vals.len());
    let p_sum: f64 = probs.iter().take(count).copied().sum();
    if count == 0 || p_sum <= 1e-12 {
        return 1e12;
    }
    if count == 1 {
        return vals[0];
    }
    if theta <= 1e-6 {
        let mut s = 0.0;
        for i in 0..count {
            s += probs[i] * vals[i];
        }
        s / p_sum
    } else {
        let mut m = f64::NEG_INFINITY;
        for &v in vals.iter().take(count) {
            if v > m {
                m = v;
            }
        }
        let mut s = 0.0;
        for i in 0..count {
            s += probs[i] * (theta * (vals[i] - m)).exp();
        }
        m + (s / p_sum).max(1e-300).ln() / theta
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn norm_cdf_and_inverse_roundtrip() {
        for &p in &[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
            let z = norm_inv_cdf(p);
            let p_rt = norm_cdf(z);
            assert!((p_rt - p).abs() < 1e-6, "p={p}, z={z}, p_rt={p_rt}");
        }
    }

    #[test]
    fn student_t_cdf_handles_continuous_nu_and_gaussian_sentinel() {
        let gauss = StudentNu::GAUSSIAN_SENTINEL;
        assert!((student_t_cdf(0.0, gauss) - 0.5).abs() < 1e-9);
        assert!((student_t_cdf(1.96, gauss) - 0.975002).abs() < 1e-4);

        // Known analytic values: t_4(0)=0.5, t_4(2.776445)=0.975, continuous t_4.5 between t_4 and t_5
        let nu4 = StudentNu::new(4.0).unwrap();
        let nu45 = StudentNu::new(4.5).unwrap();
        let nu5 = StudentNu::new(5.0).unwrap();
        assert!((student_t_cdf(0.0, nu4) - 0.5).abs() < 1e-9);
        assert!((student_t_cdf(2.776_445, nu4) - 0.975).abs() < 1e-5);
        assert!((student_t_cdf(-2.776_445, nu4) - 0.025).abs() < 1e-5);
        let c4 = student_t_cdf(2.0, nu4);
        let c45 = student_t_cdf(2.0, nu45);
        let c5 = student_t_cdf(2.0, nu5);
        assert!(c4 < c45 && c45 < c5, "c4={c4}, c45={c45}, c5={c5}");
    }

    #[test]
    fn chi2_sampler_matches_mean_for_continuous_nu() {
        let nu = StudentNu::new(4.7).unwrap();
        let mut rng = DeterministicRng::from_seed(1234);
        let n = 4000;
        let sum: f64 = (0..n).map(|_| sample_chi2_nu(&mut rng, nu)).sum();
        let mean = sum / (n as f64);
        assert!((mean - 4.7).abs() < 0.25, "mean={mean}");
    }

    #[test]
    fn factor_copula_uses_factor_vec_and_positive_corr_exceeds_negative() {
        let mut pos = [0.0f32; FactorVec::DIM];
        pos[0] = 0.85;
        let mut neg = [0.0f32; FactorVec::DIM];
        neg[0] = -0.85;
        let fv_a = FactorVec(pos);
        let fv_b_pos = FactorVec(pos);
        let fv_b_neg = FactorVec(neg);
        let idio = (1.0f64 - 0.85 * 0.85).sqrt() as f32;
        let nu = StudentNu::new(4.5).unwrap();
        let mut rng = DeterministicRng::from_seed(777);
        let mut both_pos = 0usize;
        let mut both_neg = 0usize;
        for _ in 0..2000 {
            let mut z_macro = [0.0f64; FactorVec::DIM];
            z_macro[0] = rng.gen_std_normal();
            let t_scale = (f64::from(nu.get()) / sample_chi2_nu(&mut rng, nu)).sqrt();
            let e_a = rng.gen_std_normal();
            let e_b = rng.gen_std_normal();
            let ua = factor_copula_u(&fv_a, idio, &z_macro, e_a, 1.0, t_scale, nu);
            let ub_p = factor_copula_u(&fv_b_pos, idio, &z_macro, e_b, 1.0, t_scale, nu);
            let ub_n = factor_copula_u(&fv_b_neg, idio, &z_macro, e_b, 1.0, t_scale, nu);
            if ua > 0.8 && ub_p > 0.8 {
                both_pos += 1;
            }
            if ua > 0.8 && ub_n > 0.8 {
                both_neg += 1;
            }
        }
        assert!(both_pos > both_neg * 2, "pos={both_pos}, neg={both_neg}");
    }

    #[test]
    fn entropic_combine_reduces_to_expectation_at_zero_theta() {
        let e0 = entropic_combine_two(0.3, 10.0, 0.7, 20.0, 0.0);
        assert!((e0 - 17.0).abs() < 1e-9);
        let e_pos = entropic_combine_two(0.3, 10.0, 0.7, 20.0, 0.05);
        assert!(e_pos > e0);
    }
}
