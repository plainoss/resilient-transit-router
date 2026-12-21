use crate::delay_model::{norm_cdf, DelayDist, DelayModel, NUM_BINS as FALLBACK_NUM_BINS};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const RTRP_MAGIC: [u8; 4] = *b"RTRP";
pub const RTRP_VERSION: u16 = 1;
pub const RTRP_VERSION_V2: u16 = 2;
pub const RTRP_NUM_BINS: usize = 20;
pub const RTRP_RANK_R: usize = 16;
pub const RTRP_HEADER_BYTES: usize = 200;
pub const RTRP_TRIP_ENTRY_BYTES: usize = 12;
pub const RTRP_EVENT_BYTES: usize = 68;
pub const RTRP_V2_NUM_COMP: usize = 4;
pub const RTRP_V2_EVENT_BYTES: usize = 80;
pub const RTRP_D_OBS_MISSING: i16 = i16::MIN;

/// Low 8 bits of RTRP `header_flags` encode Student-t copula degrees of freedom `nu`:
/// `0` = Gaussian copula (v1 backward compatible), `>0` = Student-t_nu factor copula.
pub const HEADER_FLAG_COPULA_NU_MASK: u16 = 0x00FF;
/// Bit 8 of RTRP `header_flags`: RTRP v2 Hurdle-MoLN uses shifted LogNormal `X = -1.0 + exp(mu + sigma * Z)`
/// matching `train_hurdle_moln.py` / `train_seq_gnn.py` (`shift_min = -1.0`). When unset, `shift_min = 0.0`.
pub const HEADER_FLAG_MOLN_SHIFT_M1: u16 = 0x0100;

#[inline]
pub fn decode_copula_nu(header_flags: u16) -> u8 {
    (header_flags & HEADER_FLAG_COPULA_NU_MASK) as u8
}

#[inline]
pub fn decode_moln_shift_min(header_flags: u16) -> f64 {
    if (header_flags & HEADER_FLAG_MOLN_SHIFT_M1) != 0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
pub fn encode_copula_nu_flag(nu: u8) -> u16 {
    nu as u16
}

pub const FLAG_ARRIVAL: u16 = 0x0001;
pub const FLAG_DEPARTURE: u16 = 0x0002;
pub const FLAG_CANCELED: u16 = 0x0004;
pub const FLAG_HAS_D_OBS: u16 = 0x0008;
pub const FLAG_HAS_OVERTAKE_LB: u16 = 0x0010;
pub const FLAG_HAS_UMLAUF_LB: u16 = 0x0020;
pub const FLAG_TELEMETRY_MISSING: u16 = 0x0040;

/// Canonical upper delay bin edges (minutes) matching `pipeline/models/common.py`.
/// Full edges are `[-inf, 0.5, 1.5, ..., 180.5, +inf]`.
pub const RTRP_BIN_EDGES_HI: [f32; RTRP_NUM_BINS] = [
    0.5,
    1.5,
    2.5,
    3.5,
    4.5,
    6.5,
    8.5,
    11.5,
    15.5,
    20.5,
    26.5,
    35.5,
    45.5,
    60.5,
    75.5,
    95.5,
    120.5,
    150.5,
    180.5,
    f32::INFINITY,
];

/// Canonical 20-bin delay centers (minutes) matching `pipeline/models/common.py`.
pub const RTRP_BIN_CENTERS: [f32; RTRP_NUM_BINS] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0, 23.5, 31.0, 40.5, 53.0, 68.0, 85.5,
    108.0, 135.5, 165.5, 210.0,
];

/// Continuous `[lo, hi]` sampling bounds per bin so midpoints of bins 1..19 match `RTRP_BIN_CENTERS`
/// and bin 0 maps to `0.0` (matching `RTRP_BIN_CENTERS[0] = 0.0`).
pub const RTRP_MC_BOUNDS: [(f64, f64); RTRP_NUM_BINS] = [
    (0.0, 0.0),
    (0.5, 1.5),
    (1.5, 2.5),
    (2.5, 3.5),
    (3.5, 4.5),
    (4.5, 6.5),
    (6.5, 8.5),
    (8.5, 11.5),
    (11.5, 15.5),
    (15.5, 20.5),
    (20.5, 26.5),
    (26.5, 35.5),
    (35.5, 45.5),
    (45.5, 60.5),
    (60.5, 75.5),
    (75.5, 95.5),
    (95.5, 120.5),
    (120.5, 150.5),
    (150.5, 180.5),
    (180.5, 239.5),
];

#[derive(Debug)]
pub enum RtrpError {
    Io(std::io::Error),
    TooShort(usize),
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    InvalidGridDims { num_bins: u16, rank_r: u16 },
    InvalidBinGrid(String),
    SizeMismatch { expected: usize, actual: usize },
    CrcMismatch { expected: u32, actual: u32 },
    CorruptTable(String),
    InvalidUtf8,
    InvalidRecord(String),
}

impl fmt::Display for RtrpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RtrpError::Io(e) => write!(f, "RTRP I/O error: {e}"),
            RtrpError::TooShort(n) => write!(f, "RTRP payload too short ({n} bytes)"),
            RtrpError::BadMagic(m) => write!(f, "RTRP bad magic: {m:?} (expected b\"RTRP\")"),
            RtrpError::UnsupportedVersion(v) => write!(f, "RTRP unsupported version {v} (expected 1 or 2)"),
            RtrpError::InvalidGridDims { num_bins, rank_r } => {
                write!(f, "RTRP invalid dims num_bins={num_bins} rank_r={rank_r} (expected 20, 16)")
            }
            RtrpError::InvalidBinGrid(msg) => write!(f, "RTRP invalid bin grid: {msg}"),
            RtrpError::SizeMismatch { expected, actual } => {
                write!(f, "RTRP size mismatch: expected {expected} bytes, got {actual}")
            }
            RtrpError::CrcMismatch { expected, actual } => {
                write!(f, "RTRP CRC32 mismatch: header/footer=0x{expected:08x}, computed=0x{actual:08x}")
            }
            RtrpError::CorruptTable(msg) => write!(f, "RTRP corrupt table: {msg}"),
            RtrpError::InvalidUtf8 => write!(f, "RTRP invalid UTF-8 in trip string table"),
            RtrpError::InvalidRecord(msg) => write!(f, "RTRP invalid event record: {msg}"),
        }
    }
}

impl std::error::Error for RtrpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RtrpError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for RtrpError {
    fn from(e: std::io::Error) -> Self {
        RtrpError::Io(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RtrpEventRecord {
    pub stop_seq: u16,
    pub flags: u16,
    pub p_cancel: f32,
    pub pmf_q16: [u16; RTRP_NUM_BINS],
    pub factor_loadings_q8: [i8; RTRP_RANK_R],
    pub d_obs_min: i16,
    pub overtake_wait_lb_min: u8,
    pub umlauf_wait_lb_min: u8,
}

impl RtrpEventRecord {
    #[inline]
    pub fn is_canceled(&self) -> bool {
        (self.flags & FLAG_CANCELED) != 0 || self.p_cancel >= 1.0 - 1e-6
    }

    #[inline]
    pub fn is_telemetry_missing(&self) -> bool {
        (self.flags & FLAG_TELEMETRY_MISSING) != 0
    }

    #[inline]
    pub fn effective_p_cancel(&self) -> f64 {
        if self.is_canceled() {
            1.0
        } else {
            (self.p_cancel as f64).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn d_obs(&self) -> Option<i32> {
        if (self.flags & FLAG_HAS_D_OBS) != 0 && self.d_obs_min != RTRP_D_OBS_MISSING {
            Some(self.d_obs_min as i32)
        } else {
            None
        }
    }

    #[inline]
    pub fn physical_wait_lb_min(&self) -> f64 {
        let ov = self.overtake_wait_lb_min as f64;
        let mut um = self.umlauf_wait_lb_min as f64;
        // Ignore stale/heuristic Umlauf turnaround floor when observed telemetry on this trip
        // already contradicts it (e.g. train running on-time or low delay mid-journey).
        if um > 0.0 {
            if let Some(d_obs) = self.d_obs() {
                if (d_obs.max(0) as f64) + 4.0 < um {
                    um = 0.0;
                }
            }
        }
        ov.max(um)
    }

    #[inline]
    pub fn expected_delay_min(&self) -> f64 {
        let pmf = self.pmf_f64();
        let mut mean = 0.0f64;
        for b in 0..RTRP_NUM_BINS {
            mean += pmf[b] * (RTRP_BIN_CENTERS[b] as f64);
        }
        mean.max(self.physical_wait_lb_min())
    }

    #[inline]
    pub fn pmf_f64(&self) -> [f64; RTRP_NUM_BINS] {
        let mut out = [0.0f64; RTRP_NUM_BINS];
        let mut sum = 0.0f64;
        for b in 0..RTRP_NUM_BINS {
            let v = self.pmf_q16[b] as f64;
            out[b] = v;
            sum += v;
        }
        if sum > 0.0 {
            for v in &mut out {
                *v /= sum;
            }
        } else {
            out[0] = 1.0;
        }
        out
    }

    #[inline]
    pub fn factor_loadings_f64(&self) -> ([f64; RTRP_RANK_R], f64) {
        let mut l = [0.0f64; RTRP_RANK_R];
        let mut norm_sq = 0.0f64;
        for k in 0..RTRP_RANK_R {
            let v = (self.factor_loadings_q8[k] as f64) / 127.0;
            l[k] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1.0 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            for v in &mut l {
                *v *= inv_norm;
            }
            return (l, 0.0);
        }
        let idio_sd = (1.0 - norm_sq).max(0.0).sqrt();
        (l, idio_sd)
    }

    /// Piecewise-linearly invert the 20-bin `pmf_q16` CDF at survival-conditioned `u_cond in [0, 1)`.
    #[inline]
    pub fn sample_delay_from_u_cond(&self, u_cond: f64) -> f64 {
        let u = u_cond.clamp(0.0, 1.0 - 1e-12);
        let pmf = self.pmf_f64();
        let mut prev_cdf = 0.0f64;
        let mut sampled = 0.0f64;
        for b in 0..RTRP_NUM_BINS {
            let p_b = pmf[b];
            let cdf = prev_cdf + p_b;
            if u <= cdf || b == RTRP_NUM_BINS - 1 {
                if b == 0 {
                    sampled = 0.0;
                } else {
                    let (lo, hi) = RTRP_MC_BOUNDS[b];
                    let frac = if p_b > 1e-12 {
                        ((u - prev_cdf) / p_b).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    sampled = (lo + frac * (hi - lo)).max(0.0);
                }
                break;
            }
            prev_cdf = cdf;
        }
        sampled.max(self.physical_wait_lb_min())
    }

    /// Sample one trial from the 16-factor latent Gaussian copula with explicit cancellation probability:
    /// `z_e = L_e^T z_macro + sqrt(max(0, 1 - ||L_e||^2)) * eps_e`, `u = Phi(z_e)`.
    /// Returns `None` if canceled (`u >= 1 - p_can` or `p_can >= 1.0`), else `Some(delay_min)`.
    #[inline]
    pub fn sample_copula_with_p_cancel(
        &self,
        z_macro: &[f64; RTRP_RANK_R],
        eps_e: f64,
        p_can: f64,
    ) -> Option<f64> {
        let p_can = p_can.clamp(0.0, 1.0);
        let surv = 1.0 - p_can;
        if surv <= 1e-9 {
            return None;
        }
        let (l, idio_sd) = self.factor_loadings_f64();
        let mut dot = 0.0f64;
        for k in 0..RTRP_RANK_R {
            dot += l[k] * z_macro[k];
        }
        let z_e = dot + idio_sd * eps_e;
        let u = norm_cdf(z_e).clamp(1e-12, 1.0 - 1e-12);
        if u >= surv {
            return None;
        }
        let u_cond = (u / surv).clamp(0.0, 1.0 - 1e-12);
        Some(self.sample_delay_from_u_cond(u_cond))
    }

    /// Sample one trial from the 16-factor latent Gaussian copula:
    /// `z_e = L_e^T z_macro + sqrt(max(0, 1 - ||L_e||^2)) * eps_e`, `u = Phi(z_e)`.
    /// Returns `None` if canceled (`u >= 1 - p_cancel` or `FLAG_CANCELED`), else `Some(delay_min)`.
    #[inline]
    pub fn sample_copula(&self, z_macro: &[f64; RTRP_RANK_R], eps_e: f64) -> Option<f64> {
        if self.is_canceled() {
            return None;
        }
        self.sample_copula_with_p_cancel(z_macro, eps_e, self.p_cancel as f64)
    }

    /// Sample delay conditioned on survival (`u = Phi(z_e)` for Gaussian or `F_{t_nu}(t_e)` for Student-t).
    #[inline]
    pub fn sample_delay_copula_survived(&self, z_macro: &[f64; RTRP_RANK_R], eps_e: f64) -> f64 {
        self.sample_delay_copula_survived_with_params(z_macro, eps_e, 1.0, 1.0, 0, None)
    }

    /// Generalized copula survival-delay sampler supporting regime-pair `alpha_mult`,
    /// Student-t `nu` scaling (`t_scale = sqrt(nu / chi2_nu)` when `nu > 0`), and optional v2 Hurdle-MoLN.
    #[inline]
    pub fn sample_delay_copula_survived_with_params(
        &self,
        z_macro: &[f64; RTRP_RANK_R],
        eps_e: f64,
        alpha_mult: f64,
        t_scale: f64,
        copula_nu: u8,
        moln: Option<&RtrpMolnRecord>,
    ) -> f64 {
        let u = self.copula_u(z_macro, eps_e, alpha_mult, t_scale, copula_nu);
        if let Some(m) = moln {
            m.sample_delay_from_u_cond(u, self.physical_wait_lb_min())
        } else {
            self.sample_delay_from_u_cond(u)
        }
    }

    /// Compute latent copula uniform `u in (0, 1)` under Gaussian (`copula_nu == 0`) or Student-t_nu (`copula_nu > 0`).
    #[inline]
    pub fn copula_u(
        &self,
        z_macro: &[f64; RTRP_RANK_R],
        eps_e: f64,
        alpha_mult: f64,
        t_scale: f64,
        copula_nu: u8,
    ) -> f64 {
        let (l, idio_sd) = self.scaled_loadings_f64(alpha_mult);
        let mut dot = 0.0f64;
        for k in 0..RTRP_RANK_R {
            dot += l[k] * z_macro[k];
        }
        let z_e = dot + idio_sd * eps_e;
        if copula_nu == 0 {
            norm_cdf(z_e).clamp(1e-12, 1.0 - 1e-12)
        } else {
            student_t_cdf(t_scale * z_e, copula_nu).clamp(1e-12, 1.0 - 1e-12)
        }
    }

    #[inline]
    pub fn scaled_loadings_f64(&self, alpha_mult: f64) -> ([f64; RTRP_RANK_R], f64) {
        let (mut l, mut idio_sd) = self.factor_loadings_f64();
        let a = if alpha_mult.is_finite() {
            alpha_mult.clamp(0.0, 2.0)
        } else {
            1.0
        };
        if (a - 1.0).abs() < 1e-9 {
            return (l, idio_sd);
        }
        let l_scale = a.sqrt();
        let mut norm_sq = 0.0f64;
        for v in &mut l {
            *v *= l_scale;
            norm_sq += (*v) * (*v);
        }
        if norm_sq > 0.99 * 0.99 {
            let scale = 0.99 / norm_sq.sqrt();
            norm_sq = 0.0;
            for v in &mut l {
                *v *= scale;
                norm_sq += (*v) * (*v);
            }
        }
        idio_sd = (1.0 - norm_sq).max(0.0).sqrt();
        (l, idio_sd)
    }

    /// Generalized copula sampler with explicit cancellation probability, `alpha_mult`, Student-t `nu`, and optional v2 MoLN.
    #[inline]
    pub fn sample_copula_with_params(
        &self,
        z_macro: &[f64; RTRP_RANK_R],
        eps_e: f64,
        p_can: f64,
        alpha_mult: f64,
        t_scale: f64,
        copula_nu: u8,
        moln: Option<&RtrpMolnRecord>,
    ) -> Option<f64> {
        self.sample_copula_with_params_shifted(z_macro, eps_e, p_can, alpha_mult, t_scale, copula_nu, moln, 0.0)
    }

    /// Generalized copula sampler supporting shifted RTRP v2 Hurdle-MoLN (`moln_shift_min = -1.0` or `0.0`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_copula_with_params_shifted(
        &self,
        z_macro: &[f64; RTRP_RANK_R],
        eps_e: f64,
        p_can: f64,
        alpha_mult: f64,
        t_scale: f64,
        copula_nu: u8,
        moln: Option<&RtrpMolnRecord>,
        moln_shift_min: f64,
    ) -> Option<f64> {
        let p_can = p_can.clamp(0.0, 1.0);
        let surv = 1.0 - p_can;
        if surv <= 1e-9 {
            return None;
        }
        let u = self.copula_u(z_macro, eps_e, alpha_mult, t_scale, copula_nu);
        if u >= surv {
            return None;
        }
        let u_cond = (u / surv).clamp(0.0, 1.0 - 1e-12);
        if let Some(m) = moln {
            Some(m.sample_delay_from_u_cond_shifted(u_cond, self.physical_wait_lb_min(), moln_shift_min))
        } else {
            Some(self.sample_delay_from_u_cond(u_cond))
        }
    }

    /// Project the 20-bin RTRP PMF onto the 15-bin `DelayDist` used by `DelayModel` / Stage 2 DP / API JSON.
    pub fn project_to_delay_dist_15(&self, model: &DelayModel) -> DelayDist {
        self.project_to_delay_dist_15_shifted(model, 0.0)
    }

    /// Project the 20-bin RTRP PMF onto the 15-bin `DelayDist`, optionally shifted by `shift_min`
    /// (clamped at 0m) to accommodate modest live-feed drift without dropping the ML forecast.
    pub fn project_to_delay_dist_15_shifted(&self, model: &DelayModel, shift_min: f64) -> DelayDist {
        let mut pmf20 = self.pmf_f64();
        let lb = self.physical_wait_lb_min();
        if lb > 0.0 {
            let target_b = (0..(RTRP_NUM_BINS - 1))
                .find(|&b| (RTRP_BIN_EDGES_HI[b] as f64) > lb)
                .unwrap_or(RTRP_NUM_BINS - 1);
            let mut shifted = 0.0f64;
            for b in 0..target_b {
                shifted += pmf20[b];
                pmf20[b] = 0.0;
            }
            pmf20[target_b] += shifted;
        }
        let mut pmf15 = [0.0f64; FALLBACK_NUM_BINS];
        if shift_min.abs() < 1e-6 {
            // Bin 0 (<=0.5m) maps 100% into 15-bin bin 0 (<=0.5m)
            pmf15[0] += pmf20[0];
            // Bins 1..=18 map by continuous interval overlap against 15-bin bounds
            for b20 in 1..(RTRP_NUM_BINS - 1) {
                let p = pmf20[b20];
                if p <= 0.0 {
                    continue;
                }
                let (lo20, hi20) = RTRP_MC_BOUNDS[b20];
                let span20 = (hi20 - lo20).max(1e-9);
                let mut allocated = 0.0f64;
                for b15 in 0..FALLBACK_NUM_BINS {
                    let (lo15, hi15) = if b15 + 1 == FALLBACK_NUM_BINS {
                        (model.meta.bin_upper[FALLBACK_NUM_BINS - 2] as f64 + 0.5, f64::INFINITY)
                    } else {
                        model.bin_bounds(b15)
                    };
                    let ov = (hi15.min(hi20) - lo15.max(lo20)).max(0.0);
                    if ov > 0.0 {
                        let w = p * (ov / span20);
                        pmf15[b15] += w;
                        allocated += w;
                    }
                }
                if allocated < p - 1e-9 {
                    pmf15[FALLBACK_NUM_BINS - 1] += p - allocated;
                }
            }
            // Bin 19 (>180.5m) maps 100% into 15-bin tail bin 14 (>130.5m)
            pmf15[FALLBACK_NUM_BINS - 1] += pmf20[RTRP_NUM_BINS - 1];
        } else {
            for b20 in 0..RTRP_NUM_BINS {
                let p = pmf20[b20];
                if p <= 0.0 {
                    continue;
                }
                let (lo_orig, hi_orig) = if b20 == 0 {
                    (-0.5, 0.5)
                } else if b20 + 1 == RTRP_NUM_BINS {
                    (180.5, 239.5)
                } else {
                    RTRP_MC_BOUNDS[b20]
                };
                let lo_s = lo_orig + shift_min;
                let hi_s = hi_orig + shift_min;
                let span_s = (hi_s - lo_s).max(1e-9);
                if hi_s <= 0.5 {
                    pmf15[0] += p;
                    continue;
                }
                let mut allocated = 0.0f64;
                if lo_s < 0.5 {
                    let w0 = p * ((0.5 - lo_s) / span_s);
                    pmf15[0] += w0;
                    allocated += w0;
                }
                let lo_pos = lo_s.max(0.5);
                for b15 in 1..FALLBACK_NUM_BINS {
                    let (lo15, hi15) = if b15 + 1 == FALLBACK_NUM_BINS {
                        (model.meta.bin_upper[FALLBACK_NUM_BINS - 2] as f64 + 0.5, f64::INFINITY)
                    } else {
                        model.bin_bounds(b15)
                    };
                    let ov = (hi15.min(hi_s) - lo15.max(lo_pos)).max(0.0);
                    if ov > 0.0 {
                        let w = p * (ov / span_s);
                        pmf15[b15] += w;
                        allocated += w;
                    }
                }
                if allocated < p - 1e-9 {
                    pmf15[FALLBACK_NUM_BINS - 1] += p - allocated;
                }
            }
        }

        let sum: f64 = pmf15.iter().sum();
        let mut out_pmf = [0.0f32; FALLBACK_NUM_BINS];
        if sum > 0.0 {
            for i in 0..FALLBACK_NUM_BINS {
                out_pmf[i] = (pmf15[i] / sum) as f32;
            }
        } else {
            out_pmf[0] = 1.0;
        }
        DelayDist {
            pmf: out_pmf,
            p_cancel: if self.is_canceled() {
                1.0
            } else {
                self.p_cancel.clamp(0.0, 1.0)
            },
        }
    }
}

/// Quantize a normalized 20-bin PMF into `[u16; 20]` summing to `65535` (largest-remainder).
pub fn quantize_pmf_q16(pmf: &[f64; RTRP_NUM_BINS]) -> [u16; RTRP_NUM_BINS] {
    let mut cleaned = [0.0f64; RTRP_NUM_BINS];
    let mut sum = 0.0f64;
    for b in 0..RTRP_NUM_BINS {
        let v = if pmf[b].is_finite() && pmf[b] > 0.0 { pmf[b] } else { 0.0 };
        cleaned[b] = v;
        sum += v;
    }
    if sum <= 0.0 {
        let mut out = [0u16; RTRP_NUM_BINS];
        out[0] = 65535;
        return out;
    }
    let mut out = [0u16; RTRP_NUM_BINS];
    let mut rem = [(0.0f64, 0usize); RTRP_NUM_BINS];
    let mut total: u32 = 0;
    for b in 0..RTRP_NUM_BINS {
        let scaled = (cleaned[b] / sum) * 65535.0;
        let floor_v = scaled.floor().clamp(0.0, 65535.0) as u16;
        out[b] = floor_v;
        total += floor_v as u32;
        rem[b] = (scaled - floor_v as f64, b);
    }
    rem.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut i = 0;
    while total < 65535 && i < RTRP_NUM_BINS {
        let b = rem[i].1;
        if out[b] < u16::MAX {
            out[b] += 1;
            total += 1;
        }
        i += 1;
    }
    out
}

/// Quantize 16 factor loadings (`||L_e||_2 <= 0.98`) to `[i8; 16]`.
pub fn quantize_loadings_q8(loadings: &[f64; RTRP_RANK_R]) -> [i8; RTRP_RANK_R] {
    let mut out = [0i8; RTRP_RANK_R];
    for k in 0..RTRP_RANK_R {
        let v = if loadings[k].is_finite() { loadings[k] } else { 0.0 };
        out[k] = (v * 127.0).round().clamp(-127.0, 127.0) as i8;
    }
    out
}

/// Regime-pair copula factor multipliers (`FV->FV`, `FV->RV`, `RV->FV`, `RV->RV`), defaulting to `1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegimePairAlpha {
    pub fv_fv: f64,
    pub fv_rv: f64,
    pub rv_fv: f64,
    pub rv_rv: f64,
}

impl Default for RegimePairAlpha {
    fn default() -> Self {
        Self {
            fv_fv: 1.0,
            fv_rv: 1.0,
            rv_fv: 1.0,
            rv_rv: 1.0,
        }
    }
}

impl RegimePairAlpha {
    #[inline]
    pub fn for_pair(&self, from_is_ld: bool, to_is_ld: bool) -> f64 {
        match (from_is_ld, to_is_ld) {
            (true, true) => self.fv_fv,
            (true, false) => self.fv_rv,
            (false, true) => self.rv_fv,
            (false, false) => self.rv_rv,
        }
    }

    pub fn from_json_str(raw: &str) -> Option<Self> {
        let val: serde_json::Value = serde_json::from_str(raw).ok()?;
        let obj = val
            .get("regime_pair_alpha")
            .or_else(|| val.get("alpha_by_regime_pair"))
            .and_then(|v| v.as_object())
            .or_else(|| val.as_object())?;
        let get_f = |k1: &str, k2: &str| -> f64 {
            obj.get(k1)
                .or_else(|| obj.get(k2))
                .and_then(|v| v.as_f64())
                .filter(|x| x.is_finite())
                .map(|x| x.clamp(0.0, 2.0))
                .unwrap_or(1.0)
        };
        Some(Self {
            fv_fv: get_f("FV->FV", "fv_fv"),
            fv_rv: get_f("FV->RV", "fv_rv"),
            rv_fv: get_f("RV->FV", "rv_fv"),
            rv_rv: get_f("RV->RV", "rv_rv"),
        })
    }

    pub fn from_env_or_default() -> Self {
        Self::from_env_or_default_for_nu(0)
    }

    pub fn from_env_or_default_for_nu(copula_nu: u8) -> Self {
        if let Ok(raw) = std::env::var("RTRP_REGIME_PAIR_ALPHA_JSON") {
            let trimmed = raw.trim();
            if trimmed.starts_with('{') {
                if let Some(cfg) = Self::from_json_str(trimmed) {
                    return cfg;
                }
            } else if !trimmed.is_empty() {
                if let Ok(text) = std::fs::read_to_string(trimmed) {
                    if let Some(cfg) = Self::from_json_str(&text) {
                        return cfg;
                    }
                }
            }
        }
        if let Ok(path) = std::env::var("RTRP_COPULA_CONFIG_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                if let Ok(text) = std::fs::read_to_string(trimmed) {
                    if let Some(cfg) = Self::from_json_str(&text) {
                        return cfg;
                    }
                }
            }
        }
        if copula_nu > 0 {
            static DISK_COPULA_CFGS: std::sync::OnceLock<Vec<(u8, RegimePairAlpha)>> =
                std::sync::OnceLock::new();
            let loaded = DISK_COPULA_CFGS.get_or_init(|| {
                let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .to_path_buf();
                let rels = [
                    "data/processed/models_v6/iter9_ens/student_t_copula_params.json",
                    "data/processed/models_v5/iter9_ens/student_t_copula_params.json",
                    "data/processed/models_v4/iter9_ens/student_t_copula_params.json",
                ];
                let mut found: Vec<(u8, RegimePairAlpha)> = Vec::new();
                for rel in rels {
                    let candidates = [
                        std::path::PathBuf::from(rel),
                        std::path::PathBuf::from("..").join(rel),
                        root.join(rel),
                    ];
                    for cand in &candidates {
                        if let Ok(text) = std::fs::read_to_string(cand) {
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                                let file_nu = val.get("nu").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                                if file_nu > 0 && !found.iter().any(|(n, _)| *n == file_nu) {
                                    if let Some(cfg) = Self::from_json_str(&text) {
                                        found.push((file_nu, cfg));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                found
            });
            for (file_nu, cfg) in loaded {
                if *file_nu == copula_nu {
                    return *cfg;
                }
            }
        }
        Self::default()
    }
}

/// Wichura AS 241 rational approximation for the standard normal inverse CDF `Phi^{-1}(p)`.
#[inline]
pub fn norm_ppf(p: f64) -> f64 {
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
            + 6.7265770927008700853e4)
            * r
            + 4.5921953931549871457e4)
            * r
            + 1.3731693765509461125e4)
            * r
            + 1.9715909503065514427e3)
            * r
            + 1.3314166789178437745e2)
            * r
            + 3.3871328727963666080e0)
            * q;
        let den = ((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
            + 3.9307895800092710610e4)
            * r
            + 2.1213794301586595867e4)
            * r
            + 5.3941960214247511077e3)
            * r
            + 6.8718700749205790830e2)
            * r
            + 4.2313330701600911252e1)
            * r
            + 1.0;
        return num / den;
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let val = if r <= 5.0 {
        let s = r - 1.6;
        let num = ((((((7.74545014278341407640e-4 * s + 2.27238449892691845833e-2) * s
            + 2.41780725177450611770e-1)
            * s
            + 1.27045825245236838258e0)
            * s
            + 3.64784832476320460504e0)
            * s
            + 5.76949722146069140550e0)
            * s
            + 4.63033784615654529590e0)
            * s
            + 1.42343711074968357734e0;
        let den = ((((((1.05075007164441684324e-9 * s + 5.47593808499534494600e-4) * s
            + 1.51986665636164571966e-2)
            * s
            + 1.48103976427480074590e-1)
            * s
            + 6.89767334985100004550e-1)
            * s
            + 1.67638483018380384940e0)
            * s
            + 2.05319162663775882187e0)
            * s
            + 1.0;
        num / den
    } else {
        let s = r - 5.0;
        let num = ((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) * s
            + 1.24266094738807843860e-3)
            * s
            + 2.65321895265761230930e-2)
            * s
            + 2.96560571828504891230e-1)
            * s
            + 1.78482653991729133580e0)
            * s
            + 5.46378491116411436990e0)
            * s
            + 6.65790464350110377720e0;
        let den = ((((((2.04426310338993978564e-15 * s + 1.42151175831644588870e-7) * s
            + 1.84631831751005468180e-5)
            * s
            + 7.86869131145613259100e-4)
            * s
            + 1.48753612908506148525e-2)
            * s
            + 1.36929880922735805310e-1)
            * s
            + 5.99832206555887937690e-1)
            * s
            + 1.0;
        num / den
    };
    if q < 0.0 { -val } else { val }
}

/// Exact Student-t_nu CDF for integer `nu` (`nu == 0` falls back to standard normal CDF).
#[inline]
pub fn student_t_cdf(x: f64, nu: u8) -> f64 {
    if nu == 0 {
        return norm_cdf(x);
    }
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    let df = nu as f64;
    let t = x / df.sqrt();
    let cos_t = 1.0 / (1.0 + t * t).sqrt();
    let cos2 = cos_t * cos_t;
    let sin_t = t * cos_t;
    if nu % 2 == 1 {
        let theta = t.atan();
        if nu == 1 {
            return (0.5 + theta / std::f64::consts::PI).clamp(0.0, 1.0);
        }
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        let steps = (nu as usize - 3) / 2;
        for j in 1..=steps {
            let num = (2 * j) as f64;
            let den = (2 * j + 1) as f64;
            term *= (num / den) * cos2;
            sum += term;
        }
        let a_signed = (2.0 / std::f64::consts::PI) * (theta + sin_t * cos_t * sum);
        (0.5 + 0.5 * a_signed).clamp(0.0, 1.0)
    } else {
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        let steps = (nu as usize - 2) / 2;
        for j in 1..=steps {
            let num = (2 * j - 1) as f64;
            let den = (2 * j) as f64;
            term *= (num / den) * cos2;
            sum += term;
        }
        let a_signed = sin_t * sum;
        (0.5 + 0.5 * a_signed).clamp(0.0, 1.0)
    }
}

/// Sample `W ~ chi2(nu)` via exact `Z^2` (`nu=1`), `-2 ln U` (`nu=2`), or Marsaglia-Tsang `Gamma(nu/2, 2)`.
#[inline]
pub fn sample_chi2_nu<R: rand::Rng + ?Sized>(rng: &mut R, nu: u8) -> f64 {
    #[inline]
    fn gen_std_norm<R2: rand::Rng + ?Sized>(rng: &mut R2) -> f64 {
        let u1 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.gen::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    match nu {
        0 => 1.0,
        1 => {
            let z = gen_std_norm(rng);
            (z * z).max(1e-12)
        }
        2 => {
            let u = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
            (-2.0 * u.ln()).max(1e-12)
        }
        _ => {
            let alpha = 0.5 * (nu as f64);
            let d = alpha - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();
            loop {
                let z = gen_std_norm(rng);
                let v = 1.0 + c * z;
                if v <= 0.0 {
                    continue;
                }
                let v3 = v * v * v;
                let u = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
                let z2 = z * z;
                if u < 1.0 - 0.0331 * (z2 * z2) {
                    return (2.0 * d * v3).max(1e-12);
                }
                if u.ln() < 0.5 * z2 + d * (1.0 - v3 + v3.ln()) {
                    return (2.0 * d * v3).max(1e-12);
                }
            }
        }
    }
}

/// RTRP v2 continuous Hurdle-MoLN parameters (4-component Mixture of LogNormals with hurdle mass at 0).
#[derive(Debug, Clone, PartialEq)]
pub struct RtrpMolnRecord {
    pub p_ontime: f32,
    pub weights: [f32; RTRP_V2_NUM_COMP],
    pub mu: [f32; RTRP_V2_NUM_COMP],
    pub sigma: [f32; RTRP_V2_NUM_COMP],
}

impl RtrpMolnRecord {
    #[inline]
    pub fn normalized_weights(&self) -> [f64; RTRP_V2_NUM_COMP] {
        let mut w = [0.0f64; RTRP_V2_NUM_COMP];
        let mut sum = 0.0f64;
        for k in 0..RTRP_V2_NUM_COMP {
            let v = self.weights[k] as f64;
            if v.is_finite() && v > 0.0 {
                w[k] = v;
                sum += v;
            }
        }
        if sum > 0.0 {
            for v in &mut w {
                *v /= sum;
            }
        } else {
            w[0] = 1.0;
        }
        w
    }

    #[inline]
    pub fn positive_mix_cdf_log(&self, y_log: f64, w: &[f64; RTRP_V2_NUM_COMP]) -> (f64, f64) {
        const INV_SQRT_2PI: f64 = 0.3989422804014327;
        let mut cdf = 0.0f64;
        let mut pdf = 0.0f64;
        for k in 0..RTRP_V2_NUM_COMP {
            let wk = w[k];
            if wk <= 1e-12 {
                continue;
            }
            let sig = (self.sigma[k] as f64).max(1e-6);
            let z = (y_log - self.mu[k] as f64) / sig;
            cdf += wk * norm_cdf(z);
            pdf += (wk / sig) * INV_SQRT_2PI * (-0.5 * z * z).exp();
        }
        (cdf.clamp(0.0, 1.0), pdf)
    }

    #[inline]
    pub fn cdf_at(&self, delay_min: f64) -> f64 {
        self.cdf_at_shifted(delay_min, 0.0)
    }

    #[inline]
    pub fn cdf_at_shifted(&self, delay_min: f64, shift_min: f64) -> f64 {
        let p0 = (self.p_ontime as f64).clamp(0.0, 1.0);
        let w = self.normalized_weights();
        let h_mass = if delay_min >= 0.0 { p0 } else { 0.0 };
        let shifted = delay_min - shift_min;
        let g = if shifted > 1e-9 {
            self.positive_mix_cdf_log(shifted.ln(), &w).0
        } else {
            0.0
        };
        (h_mass + (1.0 - p0) * g).clamp(0.0, 1.0)
    }

    /// Fast safeguarded Newton-Raphson inverse-CDF sampler for Hurdle-MoLN conditioned on survival.
    #[inline]
    pub fn sample_delay_from_u_cond(&self, u_cond: f64, physical_wait_lb_min: f64) -> f64 {
        self.sample_delay_from_u_cond_shifted(u_cond, physical_wait_lb_min, 0.0)
    }

    /// Fast safeguarded Newton-Raphson inverse-CDF sampler supporting shifted LogNormal (`shift_min = -1.0` or `0.0`).
    #[inline]
    pub fn sample_delay_from_u_cond_shifted(
        &self,
        u_cond: f64,
        physical_wait_lb_min: f64,
        shift_min: f64,
    ) -> f64 {
        let u = u_cond.clamp(0.0, 1.0 - 1e-12);
        let p0 = (self.p_ontime as f64).clamp(0.0, 1.0);
        let w = self.normalized_weights();
        let g_zero = if -shift_min > 1e-9 {
            self.positive_mix_cdf_log((-shift_min).ln(), &w).0
        } else {
            0.0
        };
        let p_le_zero = (p0 + (1.0 - p0) * g_zero).clamp(0.0, 1.0);
        if u <= p_le_zero || p0 >= 1.0 - 1e-9 {
            return 0.0f64.max(physical_wait_lb_min);
        }
        let u_pos = ((u - p0) / (1.0 - p0)).clamp(1e-12, 1.0 - 1e-12);
        let z_pos = norm_ppf(u_pos);

        let mut y_lo = f64::INFINITY;
        let mut y_hi = f64::NEG_INFINITY;
        let mut y_init = 0.0f64;
        let mut active_cnt = 0usize;
        for k in 0..RTRP_V2_NUM_COMP {
            if w[k] > 1e-12 {
                let sig = (self.sigma[k] as f64).max(1e-6);
                let yk = (self.mu[k] as f64) + sig * z_pos;
                if yk < y_lo {
                    y_lo = yk;
                }
                if yk > y_hi {
                    y_hi = yk;
                }
                y_init += w[k] * yk;
                active_cnt += 1;
            }
        }
        if !y_lo.is_finite() || !y_hi.is_finite() {
            return 0.0f64.max(physical_wait_lb_min);
        }
        if active_cnt <= 1 || (y_hi - y_lo) < 1e-9 {
            return (y_init.exp() + shift_min).clamp(0.0, 360.0).max(physical_wait_lb_min);
        }

        let mut lo = y_lo;
        let mut hi = y_hi;
        let mut y = y_init.clamp(lo, hi);
        for _ in 0..16 {
            let (g, gp) = self.positive_mix_cdf_log(y, &w);
            let err = g - u_pos;
            if err.abs() < 1e-10 {
                break;
            }
            if err < 0.0 {
                lo = y;
            } else {
                hi = y;
            }
            if (hi - lo) < 1e-9 {
                y = 0.5 * (lo + hi);
                break;
            }
            let next_y = if gp > 1e-15 { y - err / gp } else { 0.5 * (lo + hi) };
            y = if next_y > lo && next_y < hi {
                next_y
            } else {
                0.5 * (lo + hi)
            };
        }
        (y.exp() + shift_min).clamp(0.0, 360.0).max(physical_wait_lb_min)
    }

    /// Project the continuous Hurdle-MoLN CDF onto the canonical 20-bin grid.
    pub fn to_pmf_20(&self) -> [f64; RTRP_NUM_BINS] {
        self.to_pmf_20_shifted(0.0)
    }

    /// Project the shifted continuous Hurdle-MoLN CDF (`shift_min = -1.0` or `0.0`) onto the 20-bin grid.
    pub fn to_pmf_20_shifted(&self, shift_min: f64) -> [f64; RTRP_NUM_BINS] {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        let mut prev_cdf = 0.0f64;
        for b in 0..(RTRP_NUM_BINS - 1) {
            let c = self.cdf_at_shifted(RTRP_BIN_EDGES_HI[b] as f64, shift_min);
            pmf[b] = (c - prev_cdf).max(0.0);
            prev_cdf = c;
        }
        pmf[RTRP_NUM_BINS - 1] = (1.0 - prev_cdf).max(0.0);
        let sum: f64 = pmf.iter().sum();
        if sum > 0.0 {
            for v in &mut pmf {
                *v /= sum;
            }
        } else {
            pmf[0] = 1.0;
        }
        pmf
    }
}

/// Input record for encoding RTRP `version == 2` continuous Hurdle-MoLN snapshots.
#[derive(Debug, Clone, PartialEq)]
pub struct RtrpV2EventInput {
    pub stop_seq: u16,
    pub flags: u16,
    pub p_cancel: f32,
    pub moln: RtrpMolnRecord,
    pub factor_loadings_q8: [i8; RTRP_RANK_R],
    pub d_obs_min: i16,
    pub overtake_wait_lb_min: u8,
    pub umlauf_wait_lb_min: u8,
}

#[derive(Debug, Clone)]
pub struct RtrpSnapshot {
    pub version: u16,
    pub header_flags: u16,
    pub copula_nu: u8,
    pub moln_shift_min: f64,
    pub snapshot_ts: i64,
    pub horizon_end_ts: i64,
    pub n_trips: u32,
    pub n_events: u32,
    pub crc32: u32,
    pub bin_edges_hi: [f32; RTRP_NUM_BINS],
    pub bin_centers: [f32; RTRP_NUM_BINS],
    trip_index: HashMap<String, (u32, u16)>,
    events: Vec<RtrpEventRecord>,
    moln_params: Vec<RtrpMolnRecord>,
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_i16_le(bytes: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

impl RtrpSnapshot {
    pub fn load_from_file(path: &Path) -> Result<Self, RtrpError> {
        let mut f = File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RtrpError> {
        if bytes.len() < RTRP_HEADER_BYTES + 4 {
            return Err(RtrpError::TooShort(bytes.len()));
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != RTRP_MAGIC {
            return Err(RtrpError::BadMagic(magic));
        }

        // Verify trailing CRC32 over [0 .. len - 4] before trusting table counts/offsets.
        let payload_len = bytes.len() - 4;
        let expected_crc = read_u32_le(bytes, payload_len);
        let actual_crc = crc32fast::hash(&bytes[..payload_len]);
        if expected_crc != actual_crc {
            return Err(RtrpError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let version = read_u16_le(bytes, 0x04);
        if version != RTRP_VERSION && version != RTRP_VERSION_V2 {
            return Err(RtrpError::UnsupportedVersion(version));
        }
        let num_bins = read_u16_le(bytes, 0x06);
        let rank_r = read_u16_le(bytes, 0x08);
        if num_bins as usize != RTRP_NUM_BINS || rank_r as usize != RTRP_RANK_R {
            return Err(RtrpError::InvalidGridDims { num_bins, rank_r });
        }
        let header_flags = read_u16_le(bytes, 0x0A);
        let copula_nu = decode_copula_nu(header_flags);
        let moln_shift_min = decode_moln_shift_min(header_flags);
        let n_trips = read_u32_le(bytes, 0x0C);
        let n_events = read_u32_le(bytes, 0x10);
        let string_table_bytes = read_u32_le(bytes, 0x14);
        let snapshot_ts = read_i64_le(bytes, 0x18);
        let horizon_end_ts = read_i64_le(bytes, 0x20);

        let mut bin_edges_hi = [0.0f32; RTRP_NUM_BINS];
        for i in 0..RTRP_NUM_BINS {
            bin_edges_hi[i] = read_f32_le(bytes, 0x28 + i * 4);
        }
        let mut bin_centers = [0.0f32; RTRP_NUM_BINS];
        for i in 0..RTRP_NUM_BINS {
            bin_centers[i] = read_f32_le(bytes, 0x78 + i * 4);
        }

        // Validate canonical 20-bin grid
        for i in 0..(RTRP_NUM_BINS - 1) {
            if !bin_edges_hi[i].is_finite() || (bin_edges_hi[i] - RTRP_BIN_EDGES_HI[i]).abs() > 1e-3 {
                return Err(RtrpError::InvalidBinGrid(format!(
                    "bin_edges_hi[{i}]={} expected {}",
                    bin_edges_hi[i], RTRP_BIN_EDGES_HI[i]
                )));
            }
        }
        let last_edge = bin_edges_hi[RTRP_NUM_BINS - 1];
        let last_edge_ok = (last_edge.is_infinite() && last_edge.is_sign_positive())
            || (last_edge.is_finite() && last_edge > 180.5);
        if !last_edge_ok {
            return Err(RtrpError::InvalidBinGrid(format!(
                "bin_edges_hi[19]={} must be +inf or finite >180.5",
                last_edge
            )));
        }
        for i in 0..RTRP_NUM_BINS {
            if !bin_centers[i].is_finite() || (bin_centers[i] - RTRP_BIN_CENTERS[i]).abs() > 1e-3 {
                return Err(RtrpError::InvalidBinGrid(format!(
                    "bin_centers[{i}]={} expected {}",
                    bin_centers[i], RTRP_BIN_CENTERS[i]
                )));
            }
        }

        let event_stride = if version == RTRP_VERSION_V2 {
            RTRP_V2_EVENT_BYTES
        } else {
            RTRP_EVENT_BYTES
        };
        let str_len = string_table_bytes as usize;
        let trip_table_bytes = (n_trips as usize)
            .checked_mul(RTRP_TRIP_ENTRY_BYTES)
            .ok_or_else(|| RtrpError::CorruptTable("n_trips overflow".into()))?;
        let event_table_bytes = (n_events as usize)
            .checked_mul(event_stride)
            .ok_or_else(|| RtrpError::CorruptTable("n_events overflow".into()))?;
        let expected_size = RTRP_HEADER_BYTES
            .checked_add(str_len)
            .and_then(|x| x.checked_add(trip_table_bytes))
            .and_then(|x| x.checked_add(event_table_bytes))
            .and_then(|x| x.checked_add(4))
            .ok_or_else(|| RtrpError::CorruptTable("file size overflow".into()))?;

        if bytes.len() != expected_size {
            return Err(RtrpError::SizeMismatch {
                expected: expected_size,
                actual: bytes.len(),
            });
        }

        let str_start = RTRP_HEADER_BYTES;
        let trip_start = str_start + str_len;
        let event_start = trip_start + trip_table_bytes;

        let str_pool = &bytes[str_start..trip_start];
        let mut events = Vec::with_capacity(n_events as usize);
        let mut moln_params = if version == RTRP_VERSION_V2 {
            Vec::with_capacity(n_events as usize)
        } else {
            Vec::new()
        };
        for idx in 0..(n_events as usize) {
            let off = event_start + idx * event_stride;
            let p_cancel = read_f32_le(bytes, off);
            if !p_cancel.is_finite() || !(0.0..=1.0).contains(&p_cancel) {
                return Err(RtrpError::InvalidRecord(format!(
                    "event {idx} p_cancel={p_cancel} out of [0,1]"
                )));
            }
            if version == RTRP_VERSION_V2 {
                let p_ontime = read_f32_le(bytes, off + 0x04);
                if !p_ontime.is_finite() || !(0.0..=1.0).contains(&p_ontime) {
                    return Err(RtrpError::InvalidRecord(format!(
                        "v2 event {idx} p_ontime={p_ontime} out of [0,1]"
                    )));
                }
                let mut weights = [0.0f32; RTRP_V2_NUM_COMP];
                let mut mu = [0.0f32; RTRP_V2_NUM_COMP];
                let mut sigma = [0.0f32; RTRP_V2_NUM_COMP];
                let mut w_sum = 0.0f64;
                for k in 0..RTRP_V2_NUM_COMP {
                    let wk = read_f32_le(bytes, off + 0x08 + k * 4);
                    let mk = read_f32_le(bytes, off + 0x18 + k * 4);
                    let sk = read_f32_le(bytes, off + 0x28 + k * 4);
                    if !wk.is_finite()
                        || wk < 0.0
                        || !mk.is_finite()
                        || !sk.is_finite()
                        || sk < 0.0
                        || (wk > 1e-12 && sk <= 1e-6)
                    {
                        return Err(RtrpError::InvalidRecord(format!(
                            "v2 event {idx} comp {k} invalid (w={wk}, mu={mk}, sigma={sk})"
                        )));
                    }
                    weights[k] = wk;
                    mu[k] = mk;
                    sigma[k] = sk;
                    w_sum += wk as f64;
                }
                if p_ontime < 1.0 - 1e-7 && w_sum <= 0.0 {
                    return Err(RtrpError::InvalidRecord(format!(
                        "v2 event {idx} component weights sum to 0"
                    )));
                }
                let mut factor_loadings_q8 = [0i8; RTRP_RANK_R];
                for k in 0..RTRP_RANK_R {
                    factor_loadings_q8[k] = bytes[off + 0x38 + k] as i8;
                }
                let stop_seq = read_u16_le(bytes, off + 0x48);
                let d_obs_min = read_i16_le(bytes, off + 0x4A);
                let overtake_wait_lb_min = bytes[off + 0x4C];
                let umlauf_wait_lb_min = bytes[off + 0x4D];
                let flags = read_u16_le(bytes, off + 0x4E);

                let moln = RtrpMolnRecord {
                    p_ontime,
                    weights,
                    mu,
                    sigma,
                };
                let pmf_q16 = quantize_pmf_q16(&moln.to_pmf_20_shifted(moln_shift_min));
                moln_params.push(moln);
                events.push(RtrpEventRecord {
                    stop_seq,
                    flags,
                    p_cancel,
                    pmf_q16,
                    factor_loadings_q8,
                    d_obs_min,
                    overtake_wait_lb_min,
                    umlauf_wait_lb_min,
                });
            } else {
                let mut pmf_q16 = [0u16; RTRP_NUM_BINS];
                for b in 0..RTRP_NUM_BINS {
                    pmf_q16[b] = read_u16_le(bytes, off + 0x04 + b * 2);
                }
                let mut factor_loadings_q8 = [0i8; RTRP_RANK_R];
                for k in 0..RTRP_RANK_R {
                    factor_loadings_q8[k] = bytes[off + 0x2C + k] as i8;
                }
                let stop_seq = read_u16_le(bytes, off + 0x3C);
                let d_obs_min = read_i16_le(bytes, off + 0x3E);
                let overtake_wait_lb_min = bytes[off + 0x40];
                let umlauf_wait_lb_min = bytes[off + 0x41];
                let flags = read_u16_le(bytes, off + 0x42);

                events.push(RtrpEventRecord {
                    stop_seq,
                    flags,
                    p_cancel,
                    pmf_q16,
                    factor_loadings_q8,
                    d_obs_min,
                    overtake_wait_lb_min,
                    umlauf_wait_lb_min,
                });
            }
        }

        let mut trip_index = HashMap::with_capacity(n_trips as usize);
        for t in 0..(n_trips as usize) {
            let off = trip_start + t * RTRP_TRIP_ENTRY_BYTES;
            let s_off = read_u32_le(bytes, off) as usize;
            let s_len = read_u16_le(bytes, off + 0x04) as usize;
            let ev_count = read_u16_le(bytes, off + 0x06);
            let ev_start = read_u32_le(bytes, off + 0x08);

            let s_end = s_off
                .checked_add(s_len)
                .ok_or_else(|| RtrpError::CorruptTable("string offset overflow".into()))?;
            if s_end > str_pool.len() {
                return Err(RtrpError::CorruptTable(format!(
                    "trip {t} string slice [{s_off}..{s_end}] exceeds pool {}",
                    str_pool.len()
                )));
            }
            let trip_id = std::str::from_utf8(&str_pool[s_off..s_end])
                .map_err(|_| RtrpError::InvalidUtf8)?
                .to_string();

            let ev_end = (ev_start as usize)
                .checked_add(ev_count as usize)
                .ok_or_else(|| RtrpError::CorruptTable("event slice overflow".into()))?;
            if ev_end > events.len() {
                return Err(RtrpError::CorruptTable(format!(
                    "trip {t} event slice [{ev_start}..{ev_end}] exceeds n_events {}",
                    events.len()
                )));
            }
            let slice = &events[(ev_start as usize)..ev_end];
            for w in slice.windows(2) {
                if w[0].stop_seq > w[1].stop_seq {
                    return Err(RtrpError::CorruptTable(format!(
                        "trip '{trip_id}' events not sorted by stop_seq ({} > {})",
                        w[0].stop_seq, w[1].stop_seq
                    )));
                }
            }
            if trip_index.insert(trip_id.clone(), (ev_start, ev_count)).is_some() {
                return Err(RtrpError::CorruptTable(format!(
                    "duplicate trip_id '{trip_id}' in trip index table"
                )));
            }
        }

        Ok(Self {
            version,
            header_flags,
            copula_nu,
            moln_shift_min,
            snapshot_ts,
            horizon_end_ts,
            n_trips,
            n_events,
            crc32: actual_crc,
            bin_edges_hi,
            bin_centers,
            trip_index,
            events,
            moln_params,
        })
    }

    /// Encode `(trip_id, events)` pairs into canonical little-endian RTRP v1 wire bytes (`header_flags = 0`).
    pub fn encode(
        snapshot_ts: i64,
        horizon_end_ts: i64,
        trips: &[(&str, &[RtrpEventRecord])],
    ) -> Result<Vec<u8>, RtrpError> {
        Self::encode_with_flags(snapshot_ts, horizon_end_ts, 0, trips)
    }

    /// Encode `(trip_id, events)` pairs into canonical little-endian RTRP v1 wire bytes with explicit `header_flags`.
    pub fn encode_with_flags(
        snapshot_ts: i64,
        horizon_end_ts: i64,
        header_flags: u16,
        trips: &[(&str, &[RtrpEventRecord])],
    ) -> Result<Vec<u8>, RtrpError> {
        let mut string_pool: Vec<u8> = Vec::new();
        let mut trip_entries: Vec<(u32, u16, u16, u32)> = Vec::with_capacity(trips.len());
        let mut all_events: Vec<RtrpEventRecord> = Vec::new();

        for &(trip_id, evs) in trips {
            let tid_bytes = trip_id.as_bytes();
            let s_len = u16::try_from(tid_bytes.len())
                .map_err(|_| RtrpError::CorruptTable(format!("trip_id too long: {trip_id}")))?;
            let s_off = u32::try_from(string_pool.len())
                .map_err(|_| RtrpError::CorruptTable("string pool >4GiB".into()))?;
            string_pool.extend_from_slice(tid_bytes);

            let ev_start = u32::try_from(all_events.len())
                .map_err(|_| RtrpError::CorruptTable("event count >4G".into()))?;
            let ev_count = u16::try_from(evs.len())
                .map_err(|_| RtrpError::CorruptTable(format!("trip {trip_id} >65535 events")))?;

            let mut sorted_evs = evs.to_vec();
            sorted_evs.sort_by_key(|e| (e.stop_seq, e.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)));
            for ev in &sorted_evs {
                if !ev.p_cancel.is_finite() || !(0.0..=1.0).contains(&ev.p_cancel) {
                    return Err(RtrpError::InvalidRecord(format!(
                        "trip {trip_id} stop {} invalid p_cancel={}",
                        ev.stop_seq, ev.p_cancel
                    )));
                }
            }
            all_events.extend(sorted_evs);
            trip_entries.push((s_off, s_len, ev_count, ev_start));
        }

        let n_trips = u32::try_from(trip_entries.len())
            .map_err(|_| RtrpError::CorruptTable("n_trips >4G".into()))?;
        let n_events = u32::try_from(all_events.len())
            .map_err(|_| RtrpError::CorruptTable("n_events >4G".into()))?;
        let str_bytes = u32::try_from(string_pool.len())
            .map_err(|_| RtrpError::CorruptTable("string_table_bytes >4G".into()))?;

        let total = RTRP_HEADER_BYTES
            + string_pool.len()
            + trip_entries.len() * RTRP_TRIP_ENTRY_BYTES
            + all_events.len() * RTRP_EVENT_BYTES
            + 4;
        let mut out = Vec::with_capacity(total);

        // Header (200 bytes)
        out.extend_from_slice(&RTRP_MAGIC);
        out.extend_from_slice(&RTRP_VERSION.to_le_bytes());
        out.extend_from_slice(&(RTRP_NUM_BINS as u16).to_le_bytes());
        out.extend_from_slice(&(RTRP_RANK_R as u16).to_le_bytes());
        out.extend_from_slice(&header_flags.to_le_bytes()); // header_flags
        out.extend_from_slice(&n_trips.to_le_bytes());
        out.extend_from_slice(&n_events.to_le_bytes());
        out.extend_from_slice(&str_bytes.to_le_bytes());
        out.extend_from_slice(&snapshot_ts.to_le_bytes());
        out.extend_from_slice(&horizon_end_ts.to_le_bytes());
        for &e in &RTRP_BIN_EDGES_HI {
            out.extend_from_slice(&e.to_le_bytes());
        }
        for &c in &RTRP_BIN_CENTERS {
            out.extend_from_slice(&c.to_le_bytes());
        }
        debug_assert_eq!(out.len(), RTRP_HEADER_BYTES);

        // Section 1: String Table
        out.extend_from_slice(&string_pool);

        // Section 2: Trip Index Table
        for (s_off, s_len, ev_count, ev_start) in trip_entries {
            out.extend_from_slice(&s_off.to_le_bytes());
            out.extend_from_slice(&s_len.to_le_bytes());
            out.extend_from_slice(&ev_count.to_le_bytes());
            out.extend_from_slice(&ev_start.to_le_bytes());
        }

        // Section 3: Event Table
        for ev in all_events {
            out.extend_from_slice(&ev.p_cancel.to_le_bytes());
            for &q in &ev.pmf_q16 {
                out.extend_from_slice(&q.to_le_bytes());
            }
            for &l in &ev.factor_loadings_q8 {
                out.push(l as u8);
            }
            out.extend_from_slice(&ev.stop_seq.to_le_bytes());
            out.extend_from_slice(&ev.d_obs_min.to_le_bytes());
            out.push(ev.overtake_wait_lb_min);
            out.push(ev.umlauf_wait_lb_min);
            out.extend_from_slice(&ev.flags.to_le_bytes());
        }

        // Trailer: CRC32
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    /// Encode `(trip_id, v2_events)` into RTRP `version == 2` continuous Hurdle-MoLN wire bytes (`header_flags = 0`).
    pub fn encode_v2(
        snapshot_ts: i64,
        horizon_end_ts: i64,
        trips: &[(&str, &[RtrpV2EventInput])],
    ) -> Result<Vec<u8>, RtrpError> {
        Self::encode_v2_with_flags(snapshot_ts, horizon_end_ts, 0, trips)
    }

    /// Encode `(trip_id, v2_events)` into RTRP `version == 2` continuous Hurdle-MoLN wire bytes with explicit `header_flags`.
    pub fn encode_v2_with_flags(
        snapshot_ts: i64,
        horizon_end_ts: i64,
        header_flags: u16,
        trips: &[(&str, &[RtrpV2EventInput])],
    ) -> Result<Vec<u8>, RtrpError> {
        let mut string_pool: Vec<u8> = Vec::new();
        let mut trip_entries: Vec<(u32, u16, u16, u32)> = Vec::with_capacity(trips.len());
        let mut all_events: Vec<RtrpV2EventInput> = Vec::new();

        for &(trip_id, evs) in trips {
            let tid_bytes = trip_id.as_bytes();
            let s_len = u16::try_from(tid_bytes.len())
                .map_err(|_| RtrpError::CorruptTable(format!("trip_id too long: {trip_id}")))?;
            let s_off = u32::try_from(string_pool.len())
                .map_err(|_| RtrpError::CorruptTable("string pool >4GiB".into()))?;
            string_pool.extend_from_slice(tid_bytes);

            let ev_start = u32::try_from(all_events.len())
                .map_err(|_| RtrpError::CorruptTable("event count >4G".into()))?;
            let ev_count = u16::try_from(evs.len())
                .map_err(|_| RtrpError::CorruptTable(format!("trip {trip_id} >65535 events")))?;

            let mut sorted_evs = evs.to_vec();
            sorted_evs.sort_by_key(|e| (e.stop_seq, e.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)));
            for ev in &sorted_evs {
                if !ev.p_cancel.is_finite() || !(0.0..=1.0).contains(&ev.p_cancel) {
                    return Err(RtrpError::InvalidRecord(format!(
                        "trip {trip_id} stop {} invalid p_cancel={}",
                        ev.stop_seq, ev.p_cancel
                    )));
                }
                if !ev.moln.p_ontime.is_finite() || !(0.0..=1.0).contains(&ev.moln.p_ontime) {
                    return Err(RtrpError::InvalidRecord(format!(
                        "trip {trip_id} stop {} invalid p_ontime={}",
                        ev.stop_seq, ev.moln.p_ontime
                    )));
                }
            }
            all_events.extend(sorted_evs);
            trip_entries.push((s_off, s_len, ev_count, ev_start));
        }

        let n_trips = u32::try_from(trip_entries.len())
            .map_err(|_| RtrpError::CorruptTable("n_trips >4G".into()))?;
        let n_events = u32::try_from(all_events.len())
            .map_err(|_| RtrpError::CorruptTable("n_events >4G".into()))?;
        let str_bytes = u32::try_from(string_pool.len())
            .map_err(|_| RtrpError::CorruptTable("string_table_bytes >4G".into()))?;

        let total = RTRP_HEADER_BYTES
            + string_pool.len()
            + trip_entries.len() * RTRP_TRIP_ENTRY_BYTES
            + all_events.len() * RTRP_V2_EVENT_BYTES
            + 4;
        let mut out = Vec::with_capacity(total);

        out.extend_from_slice(&RTRP_MAGIC);
        out.extend_from_slice(&RTRP_VERSION_V2.to_le_bytes());
        out.extend_from_slice(&(RTRP_NUM_BINS as u16).to_le_bytes());
        out.extend_from_slice(&(RTRP_RANK_R as u16).to_le_bytes());
        out.extend_from_slice(&header_flags.to_le_bytes());
        out.extend_from_slice(&n_trips.to_le_bytes());
        out.extend_from_slice(&n_events.to_le_bytes());
        out.extend_from_slice(&str_bytes.to_le_bytes());
        out.extend_from_slice(&snapshot_ts.to_le_bytes());
        out.extend_from_slice(&horizon_end_ts.to_le_bytes());
        for &e in &RTRP_BIN_EDGES_HI {
            out.extend_from_slice(&e.to_le_bytes());
        }
        for &c in &RTRP_BIN_CENTERS {
            out.extend_from_slice(&c.to_le_bytes());
        }
        debug_assert_eq!(out.len(), RTRP_HEADER_BYTES);

        out.extend_from_slice(&string_pool);
        for (s_off, s_len, ev_count, ev_start) in trip_entries {
            out.extend_from_slice(&s_off.to_le_bytes());
            out.extend_from_slice(&s_len.to_le_bytes());
            out.extend_from_slice(&ev_count.to_le_bytes());
            out.extend_from_slice(&ev_start.to_le_bytes());
        }
        for ev in all_events {
            out.extend_from_slice(&ev.p_cancel.to_le_bytes());
            out.extend_from_slice(&ev.moln.p_ontime.to_le_bytes());
            for &wk in &ev.moln.weights {
                out.extend_from_slice(&wk.to_le_bytes());
            }
            for &mk in &ev.moln.mu {
                out.extend_from_slice(&mk.to_le_bytes());
            }
            for &sk in &ev.moln.sigma {
                out.extend_from_slice(&sk.to_le_bytes());
            }
            for &l in &ev.factor_loadings_q8 {
                out.push(l as u8);
            }
            out.extend_from_slice(&ev.stop_seq.to_le_bytes());
            out.extend_from_slice(&ev.d_obs_min.to_le_bytes());
            out.push(ev.overtake_wait_lb_min);
            out.push(ev.umlauf_wait_lb_min);
            out.extend_from_slice(&ev.flags.to_le_bytes());
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, RtrpError> {
        let mut keys: Vec<(&String, &(u32, u16))> = self.trip_index.iter().collect();
        keys.sort_by(|a, b| a.0.cmp(b.0));
        if self.version == RTRP_VERSION_V2 && self.moln_params.len() == self.events.len() {
            let mut owned: Vec<(&str, Vec<RtrpV2EventInput>)> = Vec::with_capacity(keys.len());
            for (k, &(st, cnt)) in &keys {
                let s = st as usize;
                let e = s + cnt as usize;
                let mut vec_ev = Vec::with_capacity(cnt as usize);
                for idx in s..e {
                    let ev = &self.events[idx];
                    vec_ev.push(RtrpV2EventInput {
                        stop_seq: ev.stop_seq,
                        flags: ev.flags,
                        p_cancel: ev.p_cancel,
                        moln: self.moln_params[idx].clone(),
                        factor_loadings_q8: ev.factor_loadings_q8,
                        d_obs_min: ev.d_obs_min,
                        overtake_wait_lb_min: ev.overtake_wait_lb_min,
                        umlauf_wait_lb_min: ev.umlauf_wait_lb_min,
                    });
                }
                owned.push((k.as_str(), vec_ev));
            }
            let refs: Vec<(&str, &[RtrpV2EventInput])> = owned.iter().map(|(k, v)| (*k, v.as_slice())).collect();
            return Self::encode_v2_with_flags(self.snapshot_ts, self.horizon_end_ts, self.header_flags, &refs);
        }
        let mut refs: Vec<(&str, &[RtrpEventRecord])> = Vec::with_capacity(keys.len());
        for (k, &(st, cnt)) in keys {
            let s = st as usize;
            let e = s + cnt as usize;
            refs.push((k.as_str(), &self.events[s..e]));
        }
        Self::encode_with_flags(self.snapshot_ts, self.horizon_end_ts, self.header_flags, &refs)
    }

    #[inline]
    fn lookup_slice(&self, trip_id: &str) -> Option<&[RtrpEventRecord]> {
        let &(start, count) = self.trip_index.get(trip_id)?;
        let s = start as usize;
        let e = s + count as usize;
        self.events.get(s..e)
    }

    #[inline]
    pub fn has_trip(&self, internal_id: &str, raw_trip_id: &str) -> bool {
        self.trip_index.contains_key(internal_id)
            || (!raw_trip_id.is_empty()
                && raw_trip_id != internal_id
                && self.trip_index.contains_key(raw_trip_id))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.trip_index.is_empty()
    }

    /// Returns `true` if any key in `trip_index` uses the `journey_uid` v2 namespace (`v2:...`).
    #[inline]
    pub fn has_v2_journey_uid_keys(&self) -> bool {
        self.trip_index.keys().any(|k| k.starts_with("v2:"))
    }

    /// O(1) trip lookup + O(log K) binary search by `stop_seq`.
    pub fn lookup_event(
        &self,
        trip_id: &str,
        stop_seq: u16,
        prefer_departure: Option<bool>,
    ) -> Option<&RtrpEventRecord> {
        let slice = self.lookup_slice(trip_id)?;
        let idx = slice.partition_point(|e| e.stop_seq < stop_seq);
        if idx >= slice.len() || slice[idx].stop_seq != stop_seq {
            return None;
        }
        let mut end = idx + 1;
        while end < slice.len() && slice[end].stop_seq == stop_seq {
            end += 1;
        }
        let cands = &slice[idx..end];
        match prefer_departure {
            Some(true) => cands
                .iter()
                .find(|e| (e.flags & FLAG_DEPARTURE) != 0)
                .or_else(|| {
                    cands
                        .iter()
                        .find(|e| (e.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)) == 0)
                })
                .or_else(|| cands.first()),
            Some(false) => cands
                .iter()
                .find(|e| (e.flags & FLAG_ARRIVAL) != 0)
                .or_else(|| {
                    cands
                        .iter()
                        .find(|e| (e.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)) == 0)
                })
                .or_else(|| cands.first()),
            None => cands.first(),
        }
    }

    #[inline]
    pub fn get_event(&self, trip_id: &str, stop_seq: u16) -> Option<&RtrpEventRecord> {
        self.lookup_event(trip_id, stop_seq, None)
    }

    #[inline]
    pub fn get_arrival_event(&self, trip_id: &str, stop_seq: u16) -> Option<&RtrpEventRecord> {
        self.lookup_event(trip_id, stop_seq, Some(false))
    }

    #[inline]
    pub fn get_departure_event(&self, trip_id: &str, stop_seq: u16) -> Option<&RtrpEventRecord> {
        self.lookup_event(trip_id, stop_seq, Some(true))
    }

    /// Look up by engine `internal_id` first (e.g. `"fv:123"`), then fallback to GTFS `raw_trip_id` (`"123"`).
    #[inline]
    pub fn lookup_trip_stop(
        &self,
        internal_id: &str,
        raw_trip_id: &str,
        stop_seq: u16,
        prefer_departure: Option<bool>,
    ) -> Option<&RtrpEventRecord> {
        self.lookup_trip_stop_with_moln(internal_id, raw_trip_id, stop_seq, prefer_departure)
            .map(|(ev, _)| ev)
    }

    /// Look up event and optional v2 Hurdle-MoLN parameters by `internal_id` then `raw_trip_id`.
    #[inline]
    pub fn lookup_trip_stop_with_moln(
        &self,
        internal_id: &str,
        raw_trip_id: &str,
        stop_seq: u16,
        prefer_departure: Option<bool>,
    ) -> Option<(&RtrpEventRecord, Option<&RtrpMolnRecord>)> {
        self.lookup_event_with_idx(internal_id, stop_seq, prefer_departure)
            .or_else(|| {
                if raw_trip_id != internal_id && !raw_trip_id.is_empty() {
                    self.lookup_event_with_idx(raw_trip_id, stop_seq, prefer_departure)
                } else {
                    None
                }
            })
            .map(|idx| {
                let ev = &self.events[idx];
                let moln = self.moln_params.get(idx);
                (ev, moln)
            })
    }

    #[inline]
    fn lookup_event_with_idx(
        &self,
        trip_id: &str,
        stop_seq: u16,
        prefer_departure: Option<bool>,
    ) -> Option<usize> {
        let &(start, count) = self.trip_index.get(trip_id)?;
        let s = start as usize;
        let e = s + count as usize;
        let slice = self.events.get(s..e)?;
        let idx = slice.partition_point(|ev| ev.stop_seq < stop_seq);
        if idx >= slice.len() || slice[idx].stop_seq != stop_seq {
            return None;
        }
        let mut end = idx + 1;
        while end < slice.len() && slice[end].stop_seq == stop_seq {
            end += 1;
        }
        let cands = &slice[idx..end];
        let local_offset = match prefer_departure {
            Some(true) => cands
                .iter()
                .position(|ev| (ev.flags & FLAG_DEPARTURE) != 0)
                .or_else(|| {
                    cands
                        .iter()
                        .position(|ev| (ev.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)) == 0)
                })
                .unwrap_or(0),
            Some(false) => cands
                .iter()
                .position(|ev| (ev.flags & FLAG_ARRIVAL) != 0)
                .or_else(|| {
                    cands
                        .iter()
                        .position(|ev| (ev.flags & (FLAG_ARRIVAL | FLAG_DEPARTURE)) == 0)
                })
                .unwrap_or(0),
            None => 0,
        };
        Some(s + idx + local_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn sample_std_normal(rng: &mut StdRng) -> f64 {
        let u1: f64 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
        let u2: f64 = rng.gen::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn test_rtrp_roundtrip_encode_decode_and_lookup() {
        let mut pmf1 = [0.0f64; RTRP_NUM_BINS];
        pmf1[0] = 0.60;
        pmf1[5] = 0.25; // [4.5, 6.5]
        pmf1[10] = 0.15; // [20.5, 26.5]
        let pmf1_q16 = quantize_pmf_q16(&pmf1);
        assert_eq!(pmf1_q16.iter().map(|&x| x as u32).sum::<u32>(), 65535);

        let mut l1 = [0.0f64; RTRP_RANK_R];
        l1[0] = 0.70;
        l1[3] = -0.35;
        let l1_q8 = quantize_loadings_q8(&l1);

        let ev_arr = RtrpEventRecord {
            stop_seq: 4,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS | FLAG_HAS_OVERTAKE_LB,
            p_cancel: 0.04,
            pmf_q16: pmf1_q16,
            factor_loadings_q8: l1_q8,
            d_obs_min: 7,
            overtake_wait_lb_min: 3,
            umlauf_wait_lb_min: 0,
        };
        let ev_dep = RtrpEventRecord {
            stop_seq: 4,
            flags: FLAG_DEPARTURE,
            p_cancel: 0.02,
            pmf_q16: quantize_pmf_q16(&pmf1),
            factor_loadings_q8: l1_q8,
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 5,
        };
        let ev_earlier = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | FLAG_DEPARTURE,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf1),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };

        // Pass unsorted events to verify encode sorts by (stop_seq, kind)
        let bytes = RtrpSnapshot::encode(
            1_797_340_000,
            1_797_354_400,
            &[
                ("fv:ICE101", &[ev_dep.clone(), ev_arr.clone(), ev_earlier.clone()]),
                ("rv:RE2", &[ev_earlier.clone()]),
            ],
        )
        .expect("encode");

        let expected_size = RTRP_HEADER_BYTES
            + "fv:ICE101".len()
            + "rv:RE2".len()
            + 2 * RTRP_TRIP_ENTRY_BYTES
            + 4 * RTRP_EVENT_BYTES
            + 4;
        assert_eq!(bytes.len(), expected_size);

        let snap = RtrpSnapshot::from_bytes(&bytes).expect("decode");
        assert_eq!(snap.snapshot_ts, 1_797_340_000);
        assert_eq!(snap.horizon_end_ts, 1_797_354_400);
        assert_eq!(snap.n_trips, 2);
        assert_eq!(snap.n_events, 4);

        let got_arr = snap.get_arrival_event("fv:ICE101", 4).expect("arr");
        assert_eq!(got_arr, &ev_arr);
        assert_eq!(got_arr.d_obs(), Some(7));

        let got_dep = snap.get_departure_event("fv:ICE101", 4).expect("dep");
        assert_eq!(got_dep, &ev_dep);
        assert_eq!(got_dep.d_obs(), None);

        let got_via_raw = snap
            .lookup_trip_stop("rv:RE2+1", "rv:RE2", 1, Some(false))
            .expect("raw fallback");
        assert_eq!(got_via_raw, &ev_earlier);
        assert!(snap.get_event("fv:ICE101", 99).is_none());
        assert!(snap.get_event("missing_trip", 1).is_none());

        // Re-encoding via to_bytes preserves CRC and content
        let re_bytes = snap.to_bytes().expect("to_bytes");
        let snap2 = RtrpSnapshot::from_bytes(&re_bytes).expect("re-decode");
        assert_eq!(snap2.get_arrival_event("fv:ICE101", 4), Some(&ev_arr));
    }

    #[test]
    fn test_rtrp_rejects_bad_magic_crc_and_truncation() {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 1.0;
        let ev = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.01,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes = RtrpSnapshot::encode(100, 200, &[("T1", &[ev])]).unwrap();

        // 1. Corrupt magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            RtrpSnapshot::from_bytes(&bad_magic),
            Err(RtrpError::BadMagic(_))
        ));

        // 2. Flip 1 payload byte -> CRC32 rejection
        let mut bad_crc = bytes.clone();
        bad_crc[RTRP_HEADER_BYTES + 10] ^= 0x01;
        assert!(matches!(
            RtrpSnapshot::from_bytes(&bad_crc),
            Err(RtrpError::CrcMismatch { .. })
        ));

        // 3. Corrupt footer CRC directly -> CRC32 rejection
        let mut bad_footer = bytes.clone();
        let last = bad_footer.len() - 1;
        bad_footer[last] ^= 0xFF;
        assert!(matches!(
            RtrpSnapshot::from_bytes(&bad_footer),
            Err(RtrpError::CrcMismatch { .. })
        ));

        // 4. Truncated file
        assert!(matches!(
            RtrpSnapshot::from_bytes(&bytes[..100]),
            Err(RtrpError::TooShort(100))
        ));

        // 5. Missing file returns Io error cleanly
        let missing = std::env::temp_dir().join("nonexistent_rtrp_snapshot_99999.rtrp");
        assert!(matches!(
            RtrpSnapshot::load_from_file(&missing),
            Err(RtrpError::Io(_))
        ));
    }

    #[test]
    fn test_rtrp_16_factor_copula_correlation_cancel_and_pmf_inversion() {
        // Construct two events with strong positive loading on factor 0 (L = [0.85, 0..])
        // and one event with opposite loading (L = [-0.85, 0..])
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.50; // 0m
        pmf[9] = 0.50; // [15.5, 20.5], center 18.0
        let pmf_q16 = quantize_pmf_q16(&pmf);

        let mut l_pos = [0.0f64; RTRP_RANK_R];
        l_pos[0] = 0.85;
        let mut l_neg = [0.0f64; RTRP_RANK_R];
        l_neg[0] = -0.85;

        let ev_a = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.10,
            pmf_q16,
            factor_loadings_q8: quantize_loadings_q8(&l_pos),
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let ev_b = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_DEPARTURE,
            p_cancel: 0.10,
            pmf_q16,
            factor_loadings_q8: quantize_loadings_q8(&l_pos),
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let ev_c = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_DEPARTURE,
            p_cancel: 0.10,
            pmf_q16,
            factor_loadings_q8: quantize_loadings_q8(&l_neg),
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };

        // Direct piecewise-linear CDF inversion checks
        assert_eq!(ev_a.sample_delay_from_u_cond(0.0), 0.0);
        assert_eq!(ev_a.sample_delay_from_u_cond(0.49), 0.0);
        let mid_hi = ev_a.sample_delay_from_u_cond(0.75);
        assert!((mid_hi - 18.0).abs() < 0.05, "expected 18.0, got {mid_hi}");
        let top_hi = ev_a.sample_delay_from_u_cond(0.9999);
        assert!((top_hi - 20.5).abs() < 0.05, "expected ~20.5, got {top_hi}");

        let mut rng = StdRng::seed_from_u64(42);
        let n = 8000usize;
        let mut can_a = 0usize;
        let mut both_can = 0usize;
        let mut delays_a = Vec::new();
        let mut delays_b = Vec::new();
        let mut delays_c = Vec::new();

        for _ in 0..n {
            let mut z_macro = [0.0f64; RTRP_RANK_R];
            for z in &mut z_macro {
                *z = sample_std_normal(&mut rng);
            }
            let ra = ev_a.sample_copula(&z_macro, sample_std_normal(&mut rng));
            let rb = ev_b.sample_copula(&z_macro, sample_std_normal(&mut rng));
            let rc = ev_c.sample_copula(&z_macro, sample_std_normal(&mut rng));
            if ra.is_none() {
                can_a += 1;
                if rb.is_none() {
                    both_can += 1;
                }
            }
            if let (Some(da), Some(db), Some(dc)) = (ra, rb, rc) {
                delays_a.push(da);
                delays_b.push(db);
                delays_c.push(dc);
            }
        }

        let p_can_emp = can_a as f64 / n as f64;
        assert!(
            (p_can_emp - 0.10).abs() < 0.015,
            "expected empirical cancel rate ~0.10, got {p_can_emp}"
        );
        // Positively correlated cancellations: P(B canceled | A canceled) >> 0.10
        let cond_can = both_can as f64 / can_a.max(1) as f64;
        assert!(
            cond_can > 0.35,
            "expected positive copula cancel correlation, got P(B|A)={cond_can}"
        );

        let corr = |xs: &[f64], ys: &[f64]| -> f64 {
            let m = xs.len() as f64;
            let mx = xs.iter().sum::<f64>() / m;
            let my = ys.iter().sum::<f64>() / m;
            let mut num = 0.0;
            let mut vx = 0.0;
            let mut vy = 0.0;
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let dx = x - mx;
                let dy = y - my;
                num += dx * dy;
                vx += dx * dx;
                vy += dy * dy;
            }
            num / (vx * vy).sqrt()
        };

        let r_pos = corr(&delays_a, &delays_b);
        let r_neg = corr(&delays_a, &delays_c);
        assert!(r_pos > 0.35, "expected strong positive delay correlation, got {r_pos}");
        assert!(r_neg < -0.35, "expected strong negative delay correlation, got {r_neg}");
    }

    #[test]
    fn test_rtrp_survived_unbiased_nan_edge_d_obs_and_over_norm_loadings() {
        // 1. sample_delay_copula_survived must be unbiased even when p_cancel = 0.50
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.50; // 0m
        pmf[9] = 0.50; // [15.5, 20.5] -> center 18.0 -> true mean = 9.0
        let ev_surv = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.50,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0, // FLAG_HAS_D_OBS not set -> d_obs() must be None
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        assert_eq!(ev_surv.d_obs(), None);

        let ev_neg_obs = RtrpEventRecord {
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            d_obs_min: -2,
            ..ev_surv.clone()
        };
        assert_eq!(ev_neg_obs.d_obs(), Some(-2));

        let mut rng = StdRng::seed_from_u64(123);
        let z_zero = [0.0f64; RTRP_RANK_R];
        let mut sum_d = 0.0;
        let n = 6000;
        for _ in 0..n {
            sum_d += ev_surv.sample_delay_copula_survived(&z_zero, sample_std_normal(&mut rng));
        }
        let mean_d = sum_d / (n as f64);
        assert!(
            (mean_d - 9.0).abs() < 0.45,
            "sample_delay_copula_survived biased for p_cancel=0.5: got mean {mean_d}, expected ~9.0"
        );

        // 2. Over-unit quantized factor loadings are renormalized to unit variance
        let mut over_q8 = [0i8; RTRP_RANK_R];
        over_q8[0] = 127;
        over_q8[1] = 127;
        let ev_over = RtrpEventRecord {
            factor_loadings_q8: over_q8,
            ..ev_surv.clone()
        };
        let (l_normed, idio) = ev_over.factor_loadings_f64();
        let norm_sq: f64 = l_normed.iter().map(|x| x * x).sum();
        assert!((norm_sq - 1.0).abs() < 1e-9);
        assert_eq!(idio, 0.0);

        // 3. NaN in bin_edges_hi[19] must be rejected (with valid CRC32)
        let mut raw = RtrpSnapshot::encode(100, 200, &[("T1", &[ev_surv])]).unwrap();
        let last_edge_off = 0x28 + 19 * 4;
        raw[last_edge_off..last_edge_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let payload_len = raw.len() - 4;
        let new_crc = crc32fast::hash(&raw[..payload_len]);
        raw[payload_len..].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            RtrpSnapshot::from_bytes(&raw),
            Err(RtrpError::InvalidBinGrid(_))
        ));
    }

    #[test]
    fn test_student_t_cdf_norm_ppf_and_regime_pair_alpha() {
        // Verify student_t_cdf against exact analytical / reference values
        assert!((student_t_cdf(0.0, 4) - 0.5).abs() < 1e-12);
        assert!((student_t_cdf(0.0, 5) - 0.5).abs() < 1e-12);
        // nu=1 (Cauchy): F(1.0) = 0.75
        assert!((student_t_cdf(1.0, 1) - 0.75).abs() < 1e-12);
        // nu=2: F(x) = 0.5 * (1 + x / sqrt(2 + x^2)), at x = sqrt(2): 0.5 * (1 + 0.5) = 0.75? Wait: sqrt(2)/sqrt(4) = sqrt(2)/2 = 0.70710678 -> 0.85355339
        let f_t2 = student_t_cdf(std::f64::consts::SQRT_2, 2);
        assert!((f_t2 - 0.8535533905932737).abs() < 1e-12, "got {f_t2}");
        // nu=4 at x=2.131846786 (exact 95th percentile of t_4)
        let f_t4 = student_t_cdf(2.131846786326649, 4);
        assert!((f_t4 - 0.95).abs() < 1e-6, "t_4 95th pct err: {f_t4}");
        // nu=5 at x=2.015048373 (exact 95th percentile of t_5)
        let f_t5 = student_t_cdf(2.015048373333023, 5);
        assert!((f_t5 - 0.95).abs() < 1e-6, "t_5 95th pct err: {f_t5}");
        // nu=6 at x=1.943180281 (exact 95th percentile of t_6)
        let f_t6 = student_t_cdf(1.943180280515302, 6);
        assert!((f_t6 - 0.95).abs() < 1e-6, "t_6 95th pct err: {f_t6}");

        // norm_ppf roundtrip
        for p in [1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1e-4] {
            let z = norm_ppf(p);
            let p_back = norm_cdf(z);
            assert!((p_back - p).abs() < 1e-6, "norm_ppf roundtrip p={p} got {p_back}");
        }

        // RegimePairAlpha JSON parsing & defaults
        let def = RegimePairAlpha::default();
        assert_eq!(def.for_pair(true, true), 1.0);
        assert_eq!(def.for_pair(true, false), 1.0);
        let parsed = RegimePairAlpha::from_json_str(
            r#"{"FV->FV": 1.15, "FV->RV": 0.75, "RV->FV": 0.85, "RV->RV": 1.05}"#,
        )
        .expect("parse alpha json");
        assert!((parsed.for_pair(true, true) - 1.15).abs() < 1e-9);
        assert!((parsed.for_pair(true, false) - 0.75).abs() < 1e-9);
        assert!((parsed.for_pair(false, true) - 0.85).abs() < 1e-9);
        assert!((parsed.for_pair(false, false) - 1.05).abs() < 1e-9);

        // student_t_copula_params.json schema (`alpha_by_regime_pair`)
        let parsed_st = RegimePairAlpha::from_json_str(
            r#"{"nu": 6, "alpha_by_regime_pair": {"FV->FV": 1.0, "FV->RV": 0.25, "RV->FV": 0.64, "RV->RV": 1.0}}"#,
        )
        .expect("parse student_t_copula_params json");
        assert!((parsed_st.for_pair(true, false) - 0.25).abs() < 1e-9);
        assert!((parsed_st.for_pair(false, true) - 0.64).abs() < 1e-9);
    }

    #[test]
    fn test_student_t_copula_gaussian_parity_and_tail_amplification() {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.40;
        pmf[5] = 0.25;
        pmf[9] = 0.20;
        pmf[13] = 0.10;
        pmf[16] = 0.05;
        let pmf_q16 = quantize_pmf_q16(&pmf);

        let mut l = [0.0f64; RTRP_RANK_R];
        l[0] = 0.50;
        let l_q8 = quantize_loadings_q8(&l);

        let ev = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.0,
            pmf_q16,
            factor_loadings_q8: l_q8,
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };

        // header_flags = 0 -> copula_nu = 0 (Gaussian backward compatible), v1 record size = 68 unchanged
        let bytes_gauss = RtrpSnapshot::encode_with_flags(100, 200, 0, &[("T1", &[ev.clone()])]).unwrap();
        assert_eq!(bytes_gauss.len(), RTRP_HEADER_BYTES + 2 + RTRP_TRIP_ENTRY_BYTES + RTRP_EVENT_BYTES + 4);
        let snap_gauss = RtrpSnapshot::from_bytes(&bytes_gauss).unwrap();
        assert_eq!(snap_gauss.version, RTRP_VERSION);
        assert_eq!(snap_gauss.copula_nu, 0);

        // header_flags = 5 -> copula_nu = 5 (Student-t_5), exact same v1 record size
        let bytes_t5 = RtrpSnapshot::encode_with_flags(
            100,
            200,
            encode_copula_nu_flag(5),
            &[("T1", &[ev.clone()])],
        )
        .unwrap();
        assert_eq!(bytes_t5.len(), bytes_gauss.len());
        let snap_t5 = RtrpSnapshot::from_bytes(&bytes_t5).unwrap();
        assert_eq!(snap_t5.copula_nu, 5);

        // Exact Gaussian parity: copula_u with nu=0 == norm_cdf(dot + idio*eps)
        let mut z_macro = [0.0f64; RTRP_RANK_R];
        z_macro[0] = 1.25;
        let u_old = norm_cdf((l_q8[0] as f64 / 127.0) * 1.25 + (1.0 - (l_q8[0] as f64 / 127.0).powi(2)).sqrt() * 0.4);
        let u_new = ev.copula_u(&z_macro, 0.4, 1.0, 1.0, 0);
        assert!((u_old - u_new).abs() < 1e-12);
        // Regime-pair alpha scales factor loadings by sqrt(alpha)
        let (l_half, _) = ev.scaled_loadings_f64(0.25);
        assert!((l_half[0] - 0.5 * (l_q8[0] as f64 / 127.0)).abs() < 1e-12);

        // Heavy-tail joint-delay amplification when nu=5 vs nu=0 (Gaussian)
        let mut rng_g = StdRng::seed_from_u64(777);
        let mut rng_t = StdRng::seed_from_u64(777);
        let n = 25_000usize;
        let mut joint_hi_g = 0usize;
        let mut joint_hi_t = 0usize;
        let mut sum_g = 0.0;
        let mut sum_t = 0.0;
        let thresh = 60.0; // >60m joint tail event

        for _ in 0..n {
            let mut zm_g = [0.0f64; RTRP_RANK_R];
            for z in &mut zm_g {
                *z = sample_std_normal(&mut rng_g);
            }
            let e1_g = sample_std_normal(&mut rng_g);
            let e2_g = sample_std_normal(&mut rng_g);
            let d1_g = ev.sample_delay_copula_survived_with_params(&zm_g, e1_g, 1.0, 1.0, 0, None);
            let d2_g = ev.sample_delay_copula_survived_with_params(&zm_g, e2_g, 1.0, 1.0, 0, None);
            sum_g += d1_g;
            if d1_g > thresh && d2_g > thresh {
                joint_hi_g += 1;
            }

            let mut zm_t = [0.0f64; RTRP_RANK_R];
            for z in &mut zm_t {
                *z = sample_std_normal(&mut rng_t);
            }
            let e1_t = sample_std_normal(&mut rng_t);
            let e2_t = sample_std_normal(&mut rng_t);
            let w_chi2 = sample_chi2_nu(&mut rng_t, 5);
            let t_sc = (5.0 / w_chi2).sqrt();
            let d1_t = ev.sample_delay_copula_survived_with_params(&zm_t, e1_t, 1.0, t_sc, 5, None);
            let d2_t = ev.sample_delay_copula_survived_with_params(&zm_t, e2_t, 1.0, t_sc, 5, None);
            sum_t += d1_t;
            if d1_t > thresh && d2_t > thresh {
                joint_hi_t += 1;
            }
        }
        // Marginals remain unbiased
        assert!((sum_g / n as f64 - sum_t / n as f64).abs() < 0.75);
        // Student-t_5 produces strictly higher joint tail exceedance than Gaussian
        assert!(
            joint_hi_t > joint_hi_g + 40,
            "expected t_5 tail amplification: t5={joint_hi_t}, gauss={joint_hi_g}"
        );
    }

    #[test]
    fn test_rtrp_v2_hurdle_moln_roundtrip_quantile_accuracy_and_v1_compat() {
        let moln = RtrpMolnRecord {
            p_ontime: 0.45,
            weights: [0.60, 0.30, 0.10, 0.0],
            mu: [1.1, 2.5, 3.6, 0.0],
            sigma: [0.55, 0.45, 0.40, 0.0],
        };
        // Quantile accuracy check: cdf_at(sample_delay_from_u_cond(u)) == u across interior quantiles
        assert_eq!(moln.sample_delay_from_u_cond(0.0, 0.0), 0.0);
        assert_eq!(moln.sample_delay_from_u_cond(0.44, 0.0), 0.0);
        assert_eq!(moln.sample_delay_from_u_cond(0.44, 3.0), 3.0);
        for u in [0.46, 0.55, 0.70, 0.85, 0.95, 0.99] {
            let d = moln.sample_delay_from_u_cond(u, 0.0);
            let u_back = moln.cdf_at(d);
            assert!(
                (u_back - u).abs() < 1e-6,
                "Hurdle-MoLN inverse CDF mismatch at u={u}: d={d}, cdf(d)={u_back}"
            );
        }

        let mut l_pos = [0.0f64; RTRP_RANK_R];
        l_pos[0] = 0.75;
        let ev_v2 = RtrpV2EventInput {
            stop_seq: 2,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.03,
            moln: moln.clone(),
            factor_loadings_q8: quantize_loadings_q8(&l_pos),
            d_obs_min: 4,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes_v2 = RtrpSnapshot::encode_v2_with_flags(
            1_797_340_000,
            1_797_354_400,
            encode_copula_nu_flag(6),
            &[("fv:ICE700", &[ev_v2])],
        )
        .unwrap();
        let expected_v2_size = RTRP_HEADER_BYTES
            + "fv:ICE700".len()
            + RTRP_TRIP_ENTRY_BYTES
            + RTRP_V2_EVENT_BYTES
            + 4;
        assert_eq!(bytes_v2.len(), expected_v2_size);

        let snap_v2 = RtrpSnapshot::from_bytes(&bytes_v2).unwrap();
        assert_eq!(snap_v2.version, RTRP_VERSION_V2);
        assert_eq!(snap_v2.copula_nu, 6);
        let (ev_dec, moln_dec) = snap_v2
            .lookup_trip_stop_with_moln("fv:ICE700", "ICE700", 2, Some(false))
            .expect("v2 lookup");
        let moln_ref = moln_dec.expect("v2 moln present");
        assert!((moln_ref.p_ontime - 0.45).abs() < 1e-6);
        assert_eq!(ev_dec.d_obs(), Some(4));

        // Round-trip via to_bytes preserves version 2 & flags
        let re_bytes = snap_v2.to_bytes().unwrap();
        let snap_v2_re = RtrpSnapshot::from_bytes(&re_bytes).unwrap();
        assert_eq!(snap_v2_re.version, RTRP_VERSION_V2);
        assert_eq!(snap_v2_re.copula_nu, 6);

        // v1 backward compatibility: projected PMF in ev_dec is valid & v1 snapshots still decode with moln=None
        let mut pmf1 = [0.0f64; RTRP_NUM_BINS];
        pmf1[0] = 1.0;
        let ev_v1 = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.01,
            pmf_q16: quantize_pmf_q16(&pmf1),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes_v1 = RtrpSnapshot::encode(100, 200, &[("rv:RE1", &[ev_v1])]).unwrap();
        let snap_v1 = RtrpSnapshot::from_bytes(&bytes_v1).unwrap();
        assert_eq!(snap_v1.version, RTRP_VERSION);
        let (_, moln_v1) = snap_v1
            .lookup_trip_stop_with_moln("rv:RE1", "RE1", 0, Some(false))
            .unwrap();
        assert!(moln_v1.is_none());
    }

    #[test]
    fn test_v4_student_t6_copula_params_loading() {
        let mut pmf1 = [0.0f64; RTRP_NUM_BINS];
        pmf1[0] = 0.7;
        pmf1[3] = 0.3;
        let ev = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.02,
            pmf_q16: quantize_pmf_q16(&pmf1),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes = RtrpSnapshot::encode_with_flags(
            1000,
            2000,
            encode_copula_nu_flag(6),
            &[("fv:ICE1", &[ev])],
        )
        .unwrap();
        let snap = RtrpSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(snap.copula_nu, 6);

        let alpha = RegimePairAlpha::from_env_or_default_for_nu(snap.copula_nu);
        // When models_v4/iter9_ens/student_t_copula_params.json exists locally, it auto-loads exact v4 params
        if std::path::Path::new("data/processed/models_v4/iter9_ens/student_t_copula_params.json").exists()
            || std::path::Path::new("../data/processed/models_v4/iter9_ens/student_t_copula_params.json").exists()
        {
            assert!((alpha.fv_fv - 1.15).abs() < 1e-6);
            assert!((alpha.fv_rv - 0.85).abs() < 1e-6);
            assert!((alpha.rv_fv - 0.0).abs() < 1e-6);
            assert!((alpha.rv_rv - 0.85).abs() < 1e-6);
        }
        assert_eq!(RegimePairAlpha::from_env_or_default_for_nu(0), RegimePairAlpha::default());
        // Verify v5 (nu=8) auto-loads from models_v5/iter9_ens/student_t_copula_params.json when present
        let v5_p1 = std::path::Path::new("data/processed/models_v5/iter9_ens/student_t_copula_params.json");
        let v5_p2 = std::path::Path::new("../data/processed/models_v5/iter9_ens/student_t_copula_params.json");
        if let Some(p) = [v5_p1, v5_p2].into_iter().find(|p| p.exists()) {
            let txt = std::fs::read_to_string(p).unwrap();
            let val: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let v5_nu = val.get("nu").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
            if v5_nu > 0 && v5_nu != 6 {
                let expected = RegimePairAlpha::from_json_str(&txt).unwrap();
                let got = RegimePairAlpha::from_env_or_default_for_nu(v5_nu);
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn test_rtrp_umlauf_lb_ignored_when_contradicted_by_d_obs() {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.6;
        pmf[2] = 0.4;
        let mut ev = RtrpEventRecord {
            stop_seq: 6,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS | FLAG_HAS_UMLAUF_LB,
            p_cancel: 0.01,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 6,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 61,
        };
        // d_obs=6 + 4 < 61 -> stale Umlauf floor must be ignored
        assert_eq!(ev.physical_wait_lb_min(), 0.0);
        assert!(ev.expected_delay_min() < 2.0);

        // When d_obs is missing, umlauf_wait_lb_min still applies
        ev.flags &= !FLAG_HAS_D_OBS;
        ev.d_obs_min = RTRP_D_OBS_MISSING;
        assert_eq!(ev.physical_wait_lb_min(), 61.0);
        assert!(ev.expected_delay_min() >= 61.0);

        // When d_obs is consistent with turnaround overrun (d_obs=58), floor still applies
        ev.flags |= FLAG_HAS_D_OBS;
        ev.d_obs_min = 58;
        assert_eq!(ev.physical_wait_lb_min(), 61.0);
    }

    #[test]
    fn test_rtrp_v2_shifted_moln_m1_roundtrip_and_quantile_inversion() {
        let moln = RtrpMolnRecord {
            p_ontime: 0.25,
            weights: [0.55, 0.35, 0.10, 0.0],
            mu: [0.8, 2.0, 3.2, 0.0],
            sigma: [0.5, 0.6, 0.7, 0.5],
        };
        let ev = RtrpV2EventInput {
            stop_seq: 3,
            flags: FLAG_ARRIVAL | FLAG_DEPARTURE | FLAG_HAS_D_OBS,
            p_cancel: 0.02,
            moln: moln.clone(),
            factor_loadings_q8: [12; RTRP_RANK_R],
            d_obs_min: 4,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let hdr_flags = encode_copula_nu_flag(8) | HEADER_FLAG_MOLN_SHIFT_M1;
        let bytes = RtrpSnapshot::encode_v2_with_flags(1000, 2000, hdr_flags, &[("fv:ICE77", &[ev])]).unwrap();
        let snap = RtrpSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(snap.version, RTRP_VERSION_V2);
        assert_eq!(snap.copula_nu, 8);
        assert!((snap.moln_shift_min - (-1.0)).abs() < 1e-9);
        let (rec, moln_dec) = snap.lookup_trip_stop_with_moln("fv:ICE77", "ICE77", 3, None).unwrap();
        let m = moln_dec.expect("v2 must carry moln");
        // Continuous quantile inversion must be exact inverse of shifted CDF for d > 0
        for &u in &[0.45, 0.65, 0.85, 0.95] {
            let d = m.sample_delay_from_u_cond_shifted(u, 0.0, snap.moln_shift_min);
            if d > 0.0 {
                let cdf_back = m.cdf_at_shifted(d, snap.moln_shift_min);
                assert!((cdf_back - u).abs() < 1e-6, "u={u} -> d={d} -> cdf={cdf_back}");
            }
        }
        // Projected 20-bin PMF must match to_pmf_20_shifted(-1.0)
        let pmf_expected = moln.to_pmf_20_shifted(-1.0);
        let pmf_got = rec.pmf_f64();
        for b in 0..RTRP_NUM_BINS {
            assert!((pmf_got[b] - pmf_expected[b]).abs() < 5e-4, "bin {b} mismatch");
        }
    }
}
