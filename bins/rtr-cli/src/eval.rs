//! Probabilistic evaluation metrics: CRPS (Gaussian, Student-t, empirical
//! samples), Brier score, ROC-AUC, ECE with reliability bins, and seeded
//! bootstrap confidence intervals.

use std::f64::consts::PI;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{CliError, CliResult};
use crate::util::read_file;

/// Single prediction record loaded from NDJSON or CSV.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct PredRecord {
    /// Continuous observed outcome (for CRPS).
    #[serde(default)]
    pub y_true: Option<f64>,
    /// Parametric location parameter (`mu`).
    #[serde(default)]
    pub mu: Option<f64>,
    /// Parametric scale parameter (`sigma > 0`).
    #[serde(default)]
    pub sigma: Option<f64>,
    /// Optional Student-t degrees of freedom (`0.0`/omitted = Gaussian; `> 1.0` = Student-t).
    #[serde(default)]
    pub nu: Option<f64>,
    /// Optional empirical predictive samples (NDJSON array).
    #[serde(default)]
    pub samples: Option<Vec<f64>>,
    /// Binary observed label (`0` or `1`, for Brier / ROC-AUC / ECE).
    #[serde(default)]
    pub label: Option<f64>,
    /// Predicted event probability in `[0, 1]`.
    #[serde(default)]
    pub prob: Option<f64>,
}

/// One reliability-diagram bin for ECE.
#[derive(Debug, Clone, Serialize)]
pub struct ReliabilityBin {
    pub bin_index: usize,
    pub low: f64,
    pub high: f64,
    pub count: usize,
    pub mean_prob: f64,
    pub empirical_rate: f64,
    pub abs_gap: f64,
}

/// Percentile bootstrap confidence interval.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct BootstrapCi {
    pub low: f64,
    pub high: f64,
    pub iters: usize,
    pub seed: u64,
    pub alpha: f64,
}

/// Metric estimate plus optional bootstrap CI.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct MetricEstimate {
    pub value: f64,
    pub count: usize,
    pub ci: Option<BootstrapCi>,
}

/// Full evaluation report emitted by `rtr-cli eval`.
#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub total_rows: usize,
    pub crps_parametric: Option<MetricEstimate>,
    pub crps_empirical: Option<MetricEstimate>,
    pub brier: Option<MetricEstimate>,
    pub roc_auc: Option<MetricEstimate>,
    pub ece: Option<MetricEstimate>,
    pub reliability_bins: Vec<ReliabilityBin>,
}

/// Configuration for [`evaluate_records`].
#[derive(Debug, Clone, Copy)]
pub struct EvalConfig {
    pub ece_bins: usize,
    pub bootstrap_iters: usize,
    pub seed: u64,
    pub alpha: f64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            ece_bins: 10,
            bootstrap_iters: 1000,
            seed: 42,
            alpha: 0.05,
        }
    }
}

/// Loads prediction records from NDJSON or CSV (auto-detected by extension
/// unless `format` is `"ndjson"` or `"csv"`).
pub fn load_records(path: &Path, format: Option<&str>) -> CliResult<Vec<PredRecord>> {
    let bytes = read_file(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    let fmt = format
        .map(|s| s.to_ascii_lowercase())
        .or(ext)
        .unwrap_or_else(|| "ndjson".into());

    match fmt.as_str() {
        "ndjson" | "jsonl" | "json" => parse_ndjson(&bytes),
        "csv" => parse_csv(&bytes),
        other => Err(CliError::invalid(format!(
            "unsupported eval input format {other:?}; expected ndjson or csv"
        ))),
    }
}

/// Parses NDJSON prediction rows (blank lines ignored).
pub fn parse_ndjson(bytes: &[u8]) -> CliResult<Vec<PredRecord>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| CliError::invalid("eval NDJSON is not valid UTF-8"))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: PredRecord = serde_json::from_str(trimmed).map_err(|e| {
            CliError::invalid(format!("NDJSON parse error on line {}: {e}", idx + 1))
        })?;
        out.push(rec);
    }
    Ok(out)
}

/// Parses CSV prediction rows. `samples` column accepts `;` or `|` separated floats.
pub fn parse_csv(bytes: &[u8]) -> CliResult<Vec<PredRecord>> {
    let mut rdr = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(bytes);
    let headers: Vec<String> = rdr
        .headers()?
        .iter()
        .map(|h| h.to_ascii_lowercase())
        .collect();
    let idx_of = |name: &str| headers.iter().position(|h| h == name);

    let i_y = idx_of("y_true");
    let i_mu = idx_of("mu");
    let i_sigma = idx_of("sigma");
    let i_nu = idx_of("nu");
    let i_samples = idx_of("samples");
    let i_label = idx_of("label");
    let i_prob = idx_of("prob");

    let parse_opt_f64 =
        |row: &csv::StringRecord, col: Option<usize>, field: &str| -> CliResult<Option<f64>> {
            let Some(c) = col else { return Ok(None) };
            let Some(s) = row.get(c) else { return Ok(None) };
            let t = s.trim();
            if t.is_empty() {
                return Ok(None);
            }
            let v: f64 = t.parse().map_err(|_| {
                CliError::invalid(format!("invalid float in column {field}: {t:?}"))
            })?;
            Ok(Some(v))
        };

    let mut out = Vec::new();
    for result in rdr.records() {
        let row = result?;
        let samples = match i_samples.and_then(|c| row.get(c)) {
            Some(s) if !s.trim().is_empty() => {
                let mut vals = Vec::new();
                for part in s.split([';', '|', ' ']).filter(|p| !p.is_empty()) {
                    let v: f64 = part
                        .parse()
                        .map_err(|_| CliError::invalid(format!("invalid sample float {part:?}")))?;
                    vals.push(v);
                }
                Some(vals)
            }
            _ => None,
        };
        out.push(PredRecord {
            y_true: parse_opt_f64(&row, i_y, "y_true")?,
            mu: parse_opt_f64(&row, i_mu, "mu")?,
            sigma: parse_opt_f64(&row, i_sigma, "sigma")?,
            nu: parse_opt_f64(&row, i_nu, "nu")?,
            samples,
            label: parse_opt_f64(&row, i_label, "label")?,
            prob: parse_opt_f64(&row, i_prob, "prob")?,
        });
    }
    Ok(out)
}

/// Evaluates all applicable metrics over `records`.
pub fn evaluate_records(records: &[PredRecord], cfg: EvalConfig) -> CliResult<EvalReport> {
    if cfg.ece_bins == 0 {
        return Err(CliError::invalid("ece_bins must be >= 1"));
    }
    if !(cfg.alpha > 0.0 && cfg.alpha < 1.0 && cfg.alpha.is_finite()) {
        return Err(CliError::invalid("alpha must be in (0, 1)"));
    }

    let mut param_crps = Vec::new();
    let mut emp_crps = Vec::new();
    let mut binary_pairs: Vec<(f64, f64)> = Vec::new();

    for (idx, r) in records.iter().enumerate() {
        if let (Some(y), Some(mu), Some(sigma)) = (r.y_true, r.mu, r.sigma) {
            let val = match r.nu {
                None | Some(0.0) => crps_gaussian(mu, sigma, y)?,
                Some(nu) => crps_student_t(mu, sigma, nu, y)?,
            };
            param_crps.push(val);
        }
        if let (Some(y), Some(samples)) = (r.y_true, r.samples.as_deref())
            && !samples.is_empty()
        {
            emp_crps.push(crps_empirical(samples, y)?);
        }
        if let (Some(label), Some(prob)) = (r.label, r.prob) {
            if !((label == 0.0) || (label == 1.0)) {
                return Err(CliError::invalid(format!(
                    "row {idx}: binary label must be 0 or 1, got {label}"
                )));
            }
            if !(prob.is_finite() && (0.0..=1.0).contains(&prob)) {
                return Err(CliError::invalid(format!(
                    "row {idx}: probability must be in [0, 1], got {prob}"
                )));
            }
            binary_pairs.push((label, prob));
        }
    }

    let crps_parametric = if param_crps.is_empty() {
        None
    } else {
        let v = mean(&param_crps);
        let ci = bootstrap_mean(&param_crps, cfg, cfg.seed.wrapping_add(1));
        Some(MetricEstimate {
            value: v,
            count: param_crps.len(),
            ci,
        })
    };

    let crps_empirical = if emp_crps.is_empty() {
        None
    } else {
        let v = mean(&emp_crps);
        let ci = bootstrap_mean(&emp_crps, cfg, cfg.seed.wrapping_add(2));
        Some(MetricEstimate {
            value: v,
            count: emp_crps.len(),
            ci,
        })
    };

    let (brier, roc_auc, ece, reliability_bins) = if binary_pairs.is_empty() {
        (None, None, None, Vec::new())
    } else {
        let brier_vals: Vec<f64> = binary_pairs
            .iter()
            .map(|&(y, p)| (p - y) * (p - y))
            .collect();
        let brier_est = MetricEstimate {
            value: mean(&brier_vals),
            count: brier_vals.len(),
            ci: bootstrap_mean(&brier_vals, cfg, cfg.seed.wrapping_add(3)),
        };

        let auc_est = roc_auc_pairs(&binary_pairs).map(|v| MetricEstimate {
            value: v,
            count: binary_pairs.len(),
            ci: bootstrap_pairs(&binary_pairs, cfg, cfg.seed.wrapping_add(4), roc_auc_pairs),
        });

        let (ece_val, bins) = ece_pairs(&binary_pairs, cfg.ece_bins);
        let n_bins = cfg.ece_bins;
        let ece_est = MetricEstimate {
            value: ece_val,
            count: binary_pairs.len(),
            ci: bootstrap_pairs(&binary_pairs, cfg, cfg.seed.wrapping_add(5), |pairs| {
                Some(ece_pairs(pairs, n_bins).0)
            }),
        };

        (Some(brier_est), auc_est, Some(ece_est), bins)
    };

    Ok(EvalReport {
        total_rows: records.len(),
        crps_parametric,
        crps_empirical,
        brier,
        roc_auc,
        ece,
        reliability_bins,
    })
}

/// Closed-form Gaussian CRPS:
/// `sigma * [z * (2 * Phi(z) - 1) + 2 * phi(z) - 1 / sqrt(pi)]`.
pub fn crps_gaussian(mu: f64, sigma: f64, y: f64) -> CliResult<f64> {
    if !(mu.is_finite() && sigma.is_finite() && y.is_finite()) {
        return Err(CliError::invalid("Gaussian CRPS inputs must be finite"));
    }
    if sigma <= 0.0 {
        return Err(CliError::invalid(format!(
            "Gaussian CRPS requires sigma > 0, got {sigma}"
        )));
    }
    let z = (y - mu) / sigma;
    let phi = std_normal_pdf(z);
    let big_phi = std_normal_cdf(z);
    let inv_sqrt_pi = 1.0 / PI.sqrt();
    Ok(sigma * (z * (2.0 * big_phi - 1.0) + 2.0 * phi - inv_sqrt_pi))
}

/// Closed-form Student-t CRPS (Jordan, Krüger & Lerch 2019, `scoringRules::crps_t`).
/// Requires finite `nu > 1.0` and `sigma > 0.0`.
pub fn crps_student_t(mu: f64, sigma: f64, nu: f64, y: f64) -> CliResult<f64> {
    if !(mu.is_finite() && sigma.is_finite() && nu.is_finite() && y.is_finite()) {
        return Err(CliError::invalid("Student-t CRPS inputs must be finite"));
    }
    if sigma <= 0.0 {
        return Err(CliError::invalid(format!(
            "Student-t CRPS requires sigma > 0, got {sigma}"
        )));
    }
    if nu <= 1.0 {
        return Err(CliError::invalid(format!(
            "Student-t CRPS requires nu > 1.0, got {nu}"
        )));
    }
    let z = (y - mu) / sigma;
    let pdf = student_t_pdf(z, nu);
    let cdf = student_t_cdf(z, nu);
    let ln_b_num = ln_beta(0.5, nu - 0.5);
    let ln_b_den = ln_beta(0.5, 0.5 * nu);
    let g_term = (2.0 * nu.sqrt() / (nu - 1.0)) * (ln_b_num - 2.0 * ln_b_den).exp();
    let crps = sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf * ((nu + z * z) / (nu - 1.0)) - g_term);
    if !crps.is_finite() {
        return Err(CliError::invalid(
            "Student-t CRPS overflowed to non-finite value",
        ));
    }
    Ok(crps.max(0.0))
}

/// Empirical-sample CRPS in `O(m log m)`:
/// `mean(|x_i - y|) - (1 / (2 m^2)) * sum_{i,j} |x_i - x_j|`.
pub fn crps_empirical(samples: &[f64], y: f64) -> CliResult<f64> {
    if samples.is_empty() {
        return Err(CliError::invalid("empirical CRPS requires >= 1 sample"));
    }
    if !y.is_finite() || samples.iter().any(|x| !x.is_finite()) {
        return Err(CliError::invalid("empirical CRPS inputs must be finite"));
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len() as f64;
    let abs_term: f64 = sorted.iter().map(|x| (x - y).abs()).sum::<f64>() / m;
    let spread_sum: f64 = sorted
        .iter()
        .enumerate()
        .map(|(k, &x)| (2.0 * (k as f64) - m + 1.0) * x)
        .sum();
    let spread_term = spread_sum / (m * m);
    Ok((abs_term - spread_term).max(0.0))
}

/// Exact Brier score over `(label, prob)` pairs.
pub fn brier_pairs(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.is_empty() {
        return None;
    }
    let sum: f64 = pairs.iter().map(|&(y, p)| (p - y) * (p - y)).sum();
    Some(sum / (pairs.len() as f64))
}

/// Exact tie-aware ROC-AUC via Mann-Whitney U statistic.
/// Returns `None` if all labels are positive or all negative.
pub fn roc_auc_pairs(pairs: &[(f64, f64)]) -> Option<f64> {
    let mut n_pos = 0usize;
    let mut n_neg = 0usize;
    for &(y, _) in pairs {
        if y >= 0.5 {
            n_pos += 1;
        } else {
            n_neg += 1;
        }
    }
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut indexed: Vec<(f64, f64)> = pairs.iter().map(|&(y, p)| (p, y)).collect();
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut pos_rank_sum = 0.0;
    let mut i = 0usize;
    while i < indexed.len() {
        let Some(&(score_i, _)) = indexed.get(i) else {
            break;
        };
        let mut j = i + 1;
        while let Some(&(score_j, _)) = indexed.get(j) {
            if score_j == score_i {
                j += 1;
            } else {
                break;
            }
        }
        // Average 1-based rank across ties in [i, j).
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &(.., y) in indexed.get(i..j).unwrap_or(&[]) {
            if y >= 0.5 {
                pos_rank_sum += avg_rank;
            }
        }
        i = j;
    }

    let n1 = n_pos as f64;
    let n0 = n_neg as f64;
    Some((pos_rank_sum - 0.5 * n1 * (n1 + 1.0)) / (n1 * n0))
}

/// Computes Expected Calibration Error and per-bin reliability statistics.
pub fn ece_pairs(pairs: &[(f64, f64)], n_bins: usize) -> (f64, Vec<ReliabilityBin>) {
    if pairs.is_empty() || n_bins == 0 {
        return (0.0, Vec::new());
    }
    let mut counts = vec![0usize; n_bins];
    let mut prob_sums = vec![0.0f64; n_bins];
    let mut label_sums = vec![0.0f64; n_bins];

    for &(y, p) in pairs {
        let scaled = (p.clamp(0.0, 1.0) * n_bins as f64).floor() as usize;
        let bin = scaled.min(n_bins - 1);
        if let Some(c) = counts.get_mut(bin) {
            *c += 1;
        }
        if let Some(ps) = prob_sums.get_mut(bin) {
            *ps += p;
        }
        if let Some(ls) = label_sums.get_mut(bin) {
            *ls += y;
        }
    }

    let n_total = pairs.len() as f64;
    let mut ece = 0.0;
    let mut bins = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let count = counts.get(b).copied().unwrap_or(0);
        let low = b as f64 / n_bins as f64;
        let high = (b + 1) as f64 / n_bins as f64;
        let (mean_prob, empirical_rate, abs_gap) = if count == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let mp = prob_sums.get(b).copied().unwrap_or(0.0) / count as f64;
            let er = label_sums.get(b).copied().unwrap_or(0.0) / count as f64;
            let gap = (er - mp).abs();
            ece += (count as f64 / n_total) * gap;
            (mp, er, gap)
        };
        bins.push(ReliabilityBin {
            bin_index: b,
            low,
            high,
            count,
            mean_prob,
            empirical_rate,
            abs_gap,
        });
    }
    (ece, bins)
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn bootstrap_mean(vals: &[f64], cfg: EvalConfig, seed: u64) -> Option<BootstrapCi> {
    if cfg.bootstrap_iters == 0 || vals.is_empty() {
        return None;
    }
    let mut rng = SplitMix64(seed);
    let n = vals.len();
    let mut samples = Vec::with_capacity(cfg.bootstrap_iters);
    for _ in 0..cfg.bootstrap_iters {
        let mut s = 0.0;
        for _ in 0..n {
            let idx = rng.next_index(n);
            s += vals.get(idx).copied().unwrap_or(0.0);
        }
        samples.push(s / n as f64);
    }
    percentile_ci(&mut samples, cfg, seed)
}

fn bootstrap_pairs<F>(
    pairs: &[(f64, f64)],
    cfg: EvalConfig,
    seed: u64,
    stat: F,
) -> Option<BootstrapCi>
where
    F: Fn(&[(f64, f64)]) -> Option<f64>,
{
    if cfg.bootstrap_iters == 0 || pairs.is_empty() {
        return None;
    }
    let mut rng = SplitMix64(seed);
    let n = pairs.len();
    let mut buf = Vec::with_capacity(n);
    let mut samples = Vec::with_capacity(cfg.bootstrap_iters);
    for _ in 0..cfg.bootstrap_iters {
        buf.clear();
        for _ in 0..n {
            let idx = rng.next_index(n);
            if let Some(&p) = pairs.get(idx) {
                buf.push(p);
            }
        }
        if let Some(v) = stat(&buf) {
            samples.push(v);
        }
    }
    percentile_ci(&mut samples, cfg, seed)
}

fn percentile_ci(samples: &mut [f64], cfg: EvalConfig, seed: u64) -> Option<BootstrapCi> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let last = samples.len() - 1;
    let lo_idx = ((0.5 * cfg.alpha) * last as f64).floor() as usize;
    let hi_idx = ((1.0 - 0.5 * cfg.alpha) * last as f64).ceil() as usize;
    let low = samples.get(lo_idx.min(last)).copied()?;
    let high = samples.get(hi_idx.min(last)).copied()?;
    Some(BootstrapCi {
        low,
        high,
        iters: samples.len(),
        seed,
        alpha: cfg.alpha,
    })
}

/// Deterministic SplitMix64 PRNG (zero extra dependencies, reproducible across platforms).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_index(&mut self, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        (self.next_u64() % len as u64) as usize
    }
}

// --- Pure-safe-Rust special functions (full f64 accuracy) ---

fn std_normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

fn std_normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// Error function via Maclaurin series (small `|x|`) and Laplace continued
/// fraction for `erfc` (large `|x|`). Accurate to ~1e-14 across `f64`.
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.5 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for n in 1..60 {
            term *= -x2 / n as f64;
            let add = term / (2.0 * n as f64 + 1.0);
            sum += add;
            if add.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        (2.0 / PI.sqrt()) * sum
    } else {
        let erfc_val = erfc_cf(ax);
        let r = 1.0 - erfc_val;
        if x.is_sign_negative() { -r } else { r }
    }
}

fn erfc_cf(x: f64) -> f64 {
    // Lentz continued fraction for erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 0.5/(x + 1/(x + 1.5/...))).
    if x > 27.0 {
        return 0.0;
    }
    const TINY: f64 = 1e-300;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0;
    for i in 1..200 {
        let a = 0.5 * i as f64;
        d = x + a * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = x + a / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Lanczos approximation for `ln(Gamma(x))` (x > 0), ~15 digits accuracy.
fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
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
        PI.ln() - (PI * x).sin().ln() - ln_gamma(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut s = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            s += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
    }
}

fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// Regularized incomplete beta function `I_x(a, b)` via Numerical Recipes Lentz CF.
fn betai(a: f64, b: f64, x: f64) -> f64 {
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

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-14 {
            break;
        }
    }
    h
}

fn student_t_pdf(z: f64, nu: f64) -> f64 {
    let ln_c = ln_gamma(0.5 * (nu + 1.0)) - ln_gamma(0.5 * nu) - 0.5 * (nu * PI).ln();
    (ln_c - 0.5 * (nu + 1.0) * (1.0 + z * z / nu).ln()).exp()
}

fn student_t_cdf(z: f64, nu: f64) -> f64 {
    let x = nu / (nu + z * z);
    let ib = betai(0.5 * nu, 0.5, x);
    if z >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_crps_matches_closed_form() {
        // At y = mu, CRPS(N(mu, sigma^2), mu) = sigma * (sqrt(2) - 1) / sqrt(pi).
        let expected_0 = (2.0_f64.sqrt() - 1.0) / PI.sqrt();
        assert!((crps_gaussian(0.0, 1.0, 0.0).unwrap() - expected_0).abs() < 1e-12);
        // Scale equivariance: sigma = 3.5, shifted mu = 10.0.
        assert!((crps_gaussian(10.0, 3.5, 10.0).unwrap() - 3.5 * expected_0).abs() < 1e-12);
        // Known value at z = 1: ~0.602441...
        let z1 = crps_gaussian(0.0, 1.0, 1.0).unwrap();
        let manual = 1.0 * (2.0 * 0.841_344_746_068_542_9 - 1.0) + 2.0 * 0.241_970_724_519_143_37
            - 1.0 / PI.sqrt();
        assert!((z1 - manual).abs() < 1e-12);
        // Symmetry around mu.
        assert!(
            (crps_gaussian(2.0, 1.5, 5.0).unwrap() - crps_gaussian(2.0, 1.5, -1.0).unwrap()).abs()
                < 1e-12
        );
        assert!(crps_gaussian(0.0, 0.0, 0.0).is_err());
    }

    #[test]
    fn student_t_crps_matches_quadrature_and_gaussian_limit() {
        // Numerical integral: CRPS = int (F_nu(x) - 1[x >= y])^2 dx.
        for &(nu, y) in &[(3.0, 0.0), (4.0, 1.2), (6.5, -0.7)] {
            let lo = -80.0_f64;
            let hi = 80.0_f64;
            let steps = 40_000usize;
            let dx = (hi - lo) / steps as f64;
            let mut integral = 0.0;
            for i in 0..steps {
                let x = lo + (i as f64 + 0.5) * dx;
                let f = student_t_cdf(x, nu);
                let ind = if x >= y { 1.0 } else { 0.0 };
                integral += (f - ind) * (f - ind) * dx;
            }
            let analytic = crps_student_t(0.0, 1.0, nu, y).unwrap();
            assert!(
                (analytic - integral).abs() < 2e-3,
                "nu={nu} y={y}: analytic={analytic} integral={integral}"
            );
        }
        // As nu -> large, approaches Gaussian CRPS.
        let g = crps_gaussian(1.0, 2.0, 2.5).unwrap();
        let t = crps_student_t(1.0, 2.0, 500.0, 2.5).unwrap();
        assert!((g - t).abs() < 5e-3, "g={g} t={t}");
        assert!(crps_student_t(0.0, 1.0, 1.0, 0.0).is_err());
    }

    #[test]
    fn empirical_crps_matches_naive_and_point_mass() {
        // Point mass at y has CRPS 0.
        assert!((crps_empirical(&[3.0, 3.0, 3.0], 3.0).unwrap()).abs() < 1e-12);
        // Point mass at x has CRPS |x - y|.
        assert!((crps_empirical(&[5.0], 2.0).unwrap() - 3.0).abs() < 1e-12);
        // Compare O(m log m) against brute-force O(m^2).
        let xs: [f64; 7] = [2.5, -1.0, 0.0, 4.2, 1.1, 1.1, -0.3];
        let y: f64 = 0.7;
        let m = xs.len() as f64;
        let t1: f64 = xs.iter().map(|x| (x - y).abs()).sum::<f64>() / m;
        let mut t2 = 0.0;
        for a in xs {
            for b in xs {
                t2 += (a - b).abs();
            }
        }
        let expected = t1 - t2 / (2.0 * m * m);
        assert!((crps_empirical(&xs, y).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn brier_auc_ece_on_toy_sets() {
        // Perfect ranking -> AUC 1.0
        let perfect = [(0.0, 0.1), (0.0, 0.2), (1.0, 0.8), (1.0, 0.9)];
        assert!((roc_auc_pairs(&perfect).unwrap() - 1.0).abs() < 1e-12);
        // Inverted -> AUC 0.0
        let inverted = [(1.0, 0.1), (0.0, 0.9)];
        assert!((roc_auc_pairs(&inverted).unwrap()).abs() < 1e-12);
        // Tie -> AUC 0.5
        let tied = [(0.0, 0.5), (1.0, 0.5)];
        assert!((roc_auc_pairs(&tied).unwrap() - 0.5).abs() < 1e-12);
        // Partial ties: (0,0.2), (0,0.5), (1,0.5), (1,0.8) -> 3.5 / 4 = 0.875
        let partial = [(0.0, 0.2), (0.0, 0.5), (1.0, 0.5), (1.0, 0.8)];
        assert!((roc_auc_pairs(&partial).unwrap() - 0.875).abs() < 1e-12);
        // Single class -> None
        assert!(roc_auc_pairs(&[(1.0, 0.5), (1.0, 0.6)]).is_none());

        // Brier = ((0.2)^2 + (0.8)^2) / 2 = 0.34
        let b = brier_pairs(&[(0.0, 0.2), (1.0, 0.2)]).unwrap();
        assert!((b - 0.34).abs() < 1e-12);

        // ECE with 2 bins: bin0 [0,0.5) has (0,0.2),(1,0.2) -> gap 0.3; bin1 [0.5,1] has (1,0.8) -> gap 0.2
        let (ece, bins) = ece_pairs(&[(0.0, 0.2), (1.0, 0.2), (1.0, 0.8)], 2);
        assert_eq!(bins.len(), 2);
        let expected_ece = (2.0 * 0.3 + 1.0 * 0.2) / 3.0;
        assert!((ece - expected_ece).abs() < 1e-12);
    }

    #[test]
    fn crps_student_t_rejects_non_finite_result() {
        // Huge z overflows z*z to +inf -> pdf * inf = NaN; must return Err, never Ok(0.0).
        let err = crps_student_t(0.0, 1e-308, 4.0, 1.0);
        assert!(err.is_err());
    }

    #[test]
    fn eval_csv_ndjson_and_bootstrap_determinism() {
        let ndjson = b"{\"y_true\":0.0,\"mu\":0.0,\"sigma\":1.0,\"samples\":[-1.0,0.0,1.0],\"label\":0,\"prob\":0.1}\n\
                       {\"y_true\":1.0,\"mu\":0.5,\"sigma\":1.0,\"nu\":4.0,\"samples\":[0.0,1.0,2.0],\"label\":1,\"prob\":0.9}\n";
        let csv = b"y_true,mu,sigma,nu,samples,label,prob\n\
                    0.0,0.0,1.0,,-1.0;0.0;1.0,0,0.1\n\
                    1.0,0.5,1.0,4.0,0.0;1.0;2.0,1,0.9\n";
        let r1 = parse_ndjson(ndjson).unwrap();
        let r2 = parse_csv(csv).unwrap();
        let cfg = EvalConfig {
            ece_bins: 5,
            bootstrap_iters: 200,
            seed: 123,
            alpha: 0.05,
        };
        let rep1 = evaluate_records(&r1, cfg).unwrap();
        let rep2 = evaluate_records(&r2, cfg).unwrap();
        assert!(
            (rep1.crps_parametric.unwrap().value - rep2.crps_parametric.unwrap().value).abs()
                < 1e-12
        );
        assert_eq!(
            rep1.brier.unwrap().ci.unwrap().low,
            rep2.brier.unwrap().ci.unwrap().low
        );
        assert_eq!(
            rep1.brier.unwrap().ci.unwrap().high,
            rep2.brier.unwrap().ci.unwrap().high
        );
    }
}
