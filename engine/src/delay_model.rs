use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

pub const NUM_BINS: usize = 15;

#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 erf approximation
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * y)
}

#[derive(Debug, Clone, Deserialize)]
pub struct PmfEntry {
    pub pmf: [f64; NUM_BINS],
    pub p_cancel: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BottleneckStats {
    pub n_events: u64,
    pub cancel_rate: f64,
    pub avg_delay: f64,
    pub p_gt5: f64,
    pub p_gt15: f64,
    pub n_delta: u64,
    pub avg_added_delay: f64,
    pub p_added_gt5: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StationMeta {
    pub canonical_name: String,
    pub count: u64,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RecoveryCell {
    pub n: u64,
    pub mean_diff: f64,
    pub std_diff: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelMeta {
    pub source: String,
    pub n_events: u64,
    pub bin_upper: Vec<i32>,
    pub bin_centers: [f64; NUM_BINS],
    pub bin_labels: Vec<String>,
    pub evaluation_nov24_30: serde_json::Value,
}

#[derive(Debug, Deserialize)]
pub struct RawDelayModel {
    pub meta: ModelMeta,
    pub global: PmfEntry,
    pub cat: HashMap<String, PmfEntry>,
    pub cat_tod: HashMap<String, PmfEntry>,
    pub cat_prog: HashMap<String, PmfEntry>,
    pub station_cat: HashMap<String, PmfEntry>,
    pub station_cat_tod: HashMap<String, PmfEntry>,
    pub line_station: HashMap<String, PmfEntry>,
    pub prog_mult: HashMap<String, f64>,
    pub station_meta: HashMap<String, StationMeta>,
    pub gtfs_norm_to_key: HashMap<String, String>,
    #[serde(default)]
    pub gtfs_id_to_key: HashMap<String, String>,
    pub bottlenecks: HashMap<String, BottleneckStats>,
    pub station_rho: HashMap<String, f64>,
    pub recovery_kernel: HashMap<String, RecoveryCell>,
}

#[derive(Debug, Clone)]
pub struct DelayDist {
    pub pmf: [f32; NUM_BINS],
    pub p_cancel: f32,
}

pub struct DelayModel {
    pub meta: ModelMeta,
    pub global: PmfEntry,
    pub cat: HashMap<String, PmfEntry>,
    pub cat_tod: HashMap<String, PmfEntry>,
    pub cat_prog: HashMap<String, PmfEntry>,
    pub station_cat: HashMap<String, PmfEntry>,
    pub station_cat_tod: HashMap<String, PmfEntry>,
    pub line_station: HashMap<String, PmfEntry>,
    pub prog_mult: HashMap<String, f64>,
    pub station_meta: HashMap<String, StationMeta>,
    pub gtfs_norm_to_key: HashMap<String, String>,
    pub gtfs_id_to_key: HashMap<String, String>,
    pub bottlenecks: HashMap<String, BottleneckStats>,
    pub station_rho: HashMap<String, f64>,
    pub recovery_kernel: HashMap<String, RecoveryCell>,
}

/// Normalize German station names identically to `pipeline/train_delay_model.py`.
pub fn norm_station(name: &str) -> String {
    let trimmed = name.trim().to_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut s = trimmed.as_str();
    for prefix in ["s+u ", "s ", "u "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
            break;
        }
    }
    let mut owned = s.to_string();
    if let Some(idx) = owned.find("(tief)") {
        owned.replace_range(idx..idx + 6, "");
    }
    if let Some(idx) = owned.find("(gl.") {
        if let Some(end) = owned[idx..].find(')') {
            owned.replace_range(idx..idx + end + 1, "");
        }
    }
    owned = replace_word(&owned, "hauptbahnhof", "hbf");
    owned = replace_word(&owned, "bahnhof", "");
    owned = replace_word(&owned, "bhf", "");
    owned = replace_word(&owned, "bf", "");
    owned = replace_word(&owned, "tief", "");

    owned = owned
        .replace('ß', "ss")
        .replace('ä', "ae")
        .replace('ö', "oe")
        .replace('ü', "ue");
    for (from, to) in [
        ("nordbahnhof", "nord"),
        ("suedbahnhof", "sued"),
        ("ostbahnhof", "ost"),
        ("westbahnhof", "west"),
    ] {
        owned = owned.replace(from, to);
    }
    owned = replace_word(&owned, "busbf", "");

    let ascii: String = owned
        .nfkd()
        .filter(|c| c.is_ascii())
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();

    let mut parts: Vec<&str> = ascii.split_whitespace().collect();
    if parts.len() >= 2 && parts[0] == parts[1] {
        parts.remove(0);
    }
    parts.join(" ")
}

fn replace_word(s: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with(from) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after = i + from.len();
            let next_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                out.push_str(to);
                i = after;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn tod_bucket(minute_of_day: i32) -> usize {
    let h = ((minute_of_day % 1440) + 1440) % 1440 / 60;
    if h < 6 {
        0
    } else if h < 10 {
        1
    } else if h < 15 {
        2
    } else if h < 20 {
        3
    } else {
        4
    }
}

pub fn prog_bucket(stop_seq: u16) -> usize {
    if stop_seq <= 2 {
        0
    } else if stop_seq <= 8 {
        1
    } else if stop_seq <= 15 {
        2
    } else {
        3
    }
}

fn shift_pmf_scale(pmf: &[f64; NUM_BINS], mult: f64) -> [f64; NUM_BINS] {
    let mut out = *pmf;
    if mult <= 1.0 {
        let alpha = mult.max(0.65);
        let mut sum_rest = 0.0;
        for v in out.iter_mut() {
            *v *= alpha;
            sum_rest += *v;
        }
        out[0] += (1.0 - sum_rest).max(0.0);
    } else {
        let shift = ((mult - 1.0) * 0.5).min(0.35);
        for v in out.iter_mut() {
            *v *= 1.0 - shift;
        }
        for i in 1..NUM_BINS {
            out[i] += pmf[i - 1] * shift;
        }
        out[NUM_BINS - 1] += pmf[NUM_BINS - 1] * shift;
        let s: f64 = out.iter().sum();
        if s > 0.0 {
            for v in out.iter_mut() {
                *v /= s;
            }
        }
    }
    out
}

impl DelayModel {
    pub fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let raw: RawDelayModel = serde_json::from_reader(reader)?;
        Ok(Self {
            meta: raw.meta,
            global: raw.global,
            cat: raw.cat,
            cat_tod: raw.cat_tod,
            cat_prog: raw.cat_prog,
            station_cat: raw.station_cat,
            station_cat_tod: raw.station_cat_tod,
            line_station: raw.line_station,
            prog_mult: raw.prog_mult,
            station_meta: raw.station_meta,
            gtfs_norm_to_key: raw.gtfs_norm_to_key,
            gtfs_id_to_key: raw.gtfs_id_to_key,
            bottlenecks: raw.bottlenecks,
            station_rho: raw.station_rho,
            recovery_kernel: raw.recovery_kernel,
        })
    }

    pub fn resolve_station_key(&self, gtfs_parent_id: &str, gtfs_name: &str) -> Option<&str> {
        if let Some(k) = self.gtfs_id_to_key.get(gtfs_parent_id) {
            return Some(k.as_str());
        }
        let norm = norm_station(gtfs_name);
        if let Some(k) = self.gtfs_norm_to_key.get(&norm) {
            return Some(k.as_str());
        }
        if self.station_meta.contains_key(&norm) {
            return self.station_meta.get_key_value(&norm).map(|(k, _)| k.as_str());
        }
        None
    }

    pub fn canonical_display_name(&self, gtfs_parent_id: &str, gtfs_name: &str) -> String {
        if let Some(sk) = self.resolve_station_key(gtfs_parent_id, gtfs_name) {
            if let Some(meta) = self.station_meta.get(sk) {
                return meta.canonical_name.clone();
            }
        }
        gtfs_name.to_string()
    }

    pub fn predict(
        &self,
        station_key: Option<&str>,
        cat: &str,
        minute_of_day: i32,
        is_weekend: bool,
        stop_seq: u16,
        line_clean: &str,
    ) -> DelayDist {
        let tod = tod_bucket(minute_of_day);
        let wknd = if is_weekend { 1 } else { 0 };
        let prog = prog_bucket(stop_seq);

        let mut use_mult = true;
        let entry: &PmfEntry = if let Some(sk) = station_key {
            let ls_key = format!("{sk}|{cat}|{line_clean}");
            if !line_clean.is_empty() && self.line_station.contains_key(&ls_key) {
                &self.line_station[&ls_key]
            } else {
                let sct_key = format!("{sk}|{cat}|{tod}");
                if let Some(e) = self.station_cat_tod.get(&sct_key) {
                    e
                } else {
                    let sc_key = format!("{sk}|{cat}");
                    if let Some(e) = self.station_cat.get(&sc_key) {
                        e
                    } else {
                        let cp_key = format!("{cat}|{tod}|{prog}");
                        if let Some(e) = self.cat_prog.get(&cp_key) {
                            use_mult = false;
                            e
                        } else {
                            self.fallback_cat(cat, tod, wknd)
                        }
                    }
                }
            }
        } else {
            let cp_key = format!("{cat}|{tod}|{prog}");
            if let Some(e) = self.cat_prog.get(&cp_key) {
                use_mult = false;
                e
            } else {
                self.fallback_cat(cat, tod, wknd)
            }
        };

        let mut pmf = entry.pmf;
        if use_mult {
            let mut mult = *self.prog_mult.get(&format!("{cat}|{prog}")).unwrap_or(&1.0);
            if is_weekend {
                mult *= 0.90;
            }
            if (mult - 1.0).abs() > 0.05 {
                pmf = shift_pmf_scale(&pmf, mult);
            }
        }

        let mut out_pmf = [0.0f32; NUM_BINS];
        for i in 0..NUM_BINS {
            out_pmf[i] = pmf[i] as f32;
        }
        DelayDist {
            pmf: out_pmf,
            p_cancel: entry.p_cancel as f32,
        }
    }

    fn fallback_cat(&self, cat: &str, tod: usize, wknd: usize) -> &PmfEntry {
        let ct_key = format!("{cat}|{tod}|{wknd}");
        if let Some(e) = self.cat_tod.get(&ct_key) {
            return e;
        }
        if let Some(e) = self.cat.get(cat) {
            return e;
        }
        &self.global
    }

    pub fn mean_delay(&self, dist: &DelayDist) -> f64 {
        let mut m = 0.0;
        for i in 0..NUM_BINS {
            m += (dist.pmf[i] as f64) * self.meta.bin_centers[i];
        }
        m
    }

    pub fn std_delay(&self, dist: &DelayDist) -> f64 {
        let mean = self.mean_delay(dist);
        let mut var = 0.0;
        for i in 0..NUM_BINS {
            let diff = self.meta.bin_centers[i] - mean;
            var += (dist.pmf[i] as f64) * diff * diff;
        }
        var.max(0.0).sqrt()
    }

    /// Continuous bin bounds `[lower, upper]` (minutes) derived from `meta.bin_upper`.
    pub fn bin_bounds(&self, b: usize) -> (f64, f64) {
        if b == 0 {
            (0.0, self.meta.bin_upper[0] as f64 + 0.5)
        } else if b + 1 < NUM_BINS {
            let lo = self.meta.bin_upper[b - 1] as f64 + 0.5;
            let hi = self.meta.bin_upper[b] as f64 + 0.5;
            (lo, hi)
        } else {
            let lo = self.meta.bin_upper[NUM_BINS - 2] as f64 + 0.5;
            let hi = (2.0 * self.meta.bin_centers[b] - lo).max(lo + 30.0);
            (lo, hi)
        }
    }

    /// Integrate exact Gaussian CDF probability mass over each discrete delay bin interval.
    fn discretize_gaussian_cdf(&self, mu: f64, sigma: f64) -> [f32; NUM_BINS] {
        let sigma = sigma.max(1.0);
        let mut weights = [0.0f64; NUM_BINS];
        let mut total = 0.0;
        let first_hi = self.meta.bin_upper[0] as f64 + 0.5;
        let mut prev_cdf = norm_cdf((first_hi - mu) / sigma);
        weights[0] = prev_cdf.max(0.0);
        total += weights[0];
        for i in 1..(NUM_BINS - 1) {
            let hi = self.meta.bin_upper[i] as f64 + 0.5;
            let cur_cdf = norm_cdf((hi - mu) / sigma);
            let w = (cur_cdf - prev_cdf).max(0.0);
            weights[i] = w;
            total += w;
            prev_cdf = cur_cdf;
        }
        let tail = (1.0 - prev_cdf).max(0.0);
        weights[NUM_BINS - 1] = tail;
        total += tail;

        let mut pmf = [0.0f32; NUM_BINS];
        if total > 0.0 {
            for i in 0..NUM_BINS {
                pmf[i] = (weights[i] / total) as f32;
            }
        } else {
            pmf[0] = 1.0;
        }
        pmf
    }

    /// Blend a live-conditioned distribution with the static historical prior.
    pub fn blend_dists(live: &DelayDist, base: &DelayDist, w_live: f64) -> DelayDist {
        let w = w_live.clamp(0.0, 1.0);
        let wb = 1.0 - w;
        let mut pmf = [0.0f32; NUM_BINS];
        let mut sum = 0.0f64;
        for i in 0..NUM_BINS {
            let v = w * (live.pmf[i] as f64) + wb * (base.pmf[i] as f64);
            pmf[i] = v as f32;
            sum += v;
        }
        if sum > 0.0 {
            for v in &mut pmf {
                *v = ((*v as f64) / sum) as f32;
            }
        }
        DelayDist {
            pmf,
            p_cancel: (w * (live.p_cancel as f64) + wb * (base.p_cancel as f64)) as f32,
        }
    }

    /// Condition downstream arrival PMF on an observed live delay (min) + remaining stops.
    pub fn condition_on_live_delay(&self, cat: &str, live_delay_min: i32, remaining_stops: u16) -> DelayDist {
        let d_obs = live_delay_min.clamp(0, 180) as f64;
        let d_bin = if d_obs <= 2.0 {
            0
        } else if d_obs <= 7.0 {
            1
        } else if d_obs <= 15.0 {
            2
        } else if d_obs <= 30.0 {
            3
        } else {
            4
        };
        let hop_bin = if remaining_stops <= 2 {
            0
        } else if remaining_stops <= 5 {
            1
        } else if remaining_stops <= 10 {
            2
        } else {
            3
        };
        let (mean_diff, std_diff) = self
            .recovery_kernel
            .get(&format!("{cat}|{d_bin}|{hop_bin}"))
            .map(|c| (c.mean_diff, c.std_diff.max(1.5)))
            .unwrap_or((0.0, 4.0));

        let mu = (d_obs + mean_diff).max(0.0);
        let pmf = self.discretize_gaussian_cdf(mu, std_diff);
        DelayDist {
            pmf,
            p_cancel: 0.01,
        }
    }

    /// Discretize a Normal residual distribution centered directly at an already-observed live stop delay
    /// by integrating the exact Gaussian CDF over each delay bin interval.
    pub fn residual_around_observed(&self, obs_delay: i32, sigma: f64, p_cancel: f32) -> DelayDist {
        let mu = obs_delay.clamp(0, 180) as f64;
        let pmf = self.discretize_gaussian_cdf(mu, sigma.max(1.2));
        DelayDist { pmf, p_cancel }
    }

    pub fn station_rho(&self, station_key: Option<&str>) -> f64 {
        station_key
            .and_then(|k| self.station_rho.get(k))
            .copied()
            .unwrap_or(0.25)
    }

    pub fn bottleneck(&self, station_key: Option<&str>) -> Option<&BottleneckStats> {
        station_key.and_then(|k| self.bottlenecks.get(k))
    }
}
