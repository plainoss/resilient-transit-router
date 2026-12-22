//! `ReplayManifest` validation, local file-hash verification, and deterministic
//! replay planning. Actual re-execution hooks into `rtr-serve`/`rtr-ml` in Stage 3.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::Serialize;

use rtr_core::ReplayManifest;

use crate::error::{CliError, CliResult};
use crate::util::{is_sha256_hex, read_file, sha256_file_hex};

/// Canonical static config keys listed in `rtr_core::ReplayManifest`.
pub const CANONICAL_STATIC_CONFIGS: &[&str] = &[
    "transfer_times",
    "systemanschluss_holds",
    "hub_platforms",
    "calendar_ferien_de",
];

/// Verification status for one referenced feed or static config file.
#[derive(Debug, Clone, Serialize)]
pub struct FileCheck {
    pub kind: String,
    pub key: String,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub resolved_path: Option<String>,
    pub ok: bool,
    pub note: String,
}

/// Deterministic replay plan produced from a validated `ReplayManifest`.
#[derive(Debug, Clone, Serialize)]
pub struct ReplayPlan {
    pub stamp_sha256: String,
    pub stamp_matches_expected: Option<bool>,
    pub wall_clock_now: i64,
    pub calib_wal_offset: u64,
    pub rtrm_bundle_hash: String,
    pub rng_algo_and_seed: String,
    pub isa_thread_mode: String,
    pub feeds: Vec<(String, String)>,
    pub static_configs: Vec<(String, String)>,
    pub missing_canonical_configs: Vec<String>,
    pub file_checks: Vec<FileCheck>,
    pub all_files_verified: bool,
}

/// Output of a replay execution backend.
#[derive(Debug, Clone, Serialize)]
pub struct ReplayExecutionSummary {
    pub executor: String,
    pub executed: bool,
    pub stamp_sha256: String,
    pub note: String,
}

/// Stage 3 integration seam: `rtr-serve` / `rtr-ml` will implement this trait
/// to re-execute a validated [`ReplayPlan`] byte-for-byte.
// TODO(Stage 3): implement ReplayExecutor backed by rtr-routing + rtr-ml + rtr-archive WAL.
pub trait ReplayExecutor {
    fn execute(&self, plan: &ReplayPlan) -> CliResult<ReplayExecutionSummary>;
}

/// Default offline executor that emits the validated deterministic plan without
/// invoking live routing or model code.
pub struct PlanOnlyExecutor;

impl ReplayExecutor for PlanOnlyExecutor {
    fn execute(&self, plan: &ReplayPlan) -> CliResult<ReplayExecutionSummary> {
        Ok(ReplayExecutionSummary {
            executor: "plan_only".into(),
            executed: false,
            stamp_sha256: plan.stamp_sha256.clone(),
            note: "Stage 3 re-execution hook not linked yet; deterministic plan emitted".into(),
        })
    }
}

/// Loads and validates a `ReplayManifest` JSON file, recomputes its SHA-256
/// stamp, and optionally verifies referenced files in `data_dir` and
/// `rtrm_bundle`.
pub fn build_replay_plan_from_file(
    manifest_path: &Path,
    data_dir: Option<&Path>,
    rtrm_bundle: Option<&Path>,
    expected_stamp: Option<&str>,
) -> CliResult<ReplayPlan> {
    let raw = read_file(manifest_path)?;
    let manifest: ReplayManifest = serde_json::from_slice(&raw)?;
    build_replay_plan(&manifest, data_dir, rtrm_bundle, expected_stamp)
}

/// Validates all 6 determinism inputs of `manifest` and returns a canonical
/// [`ReplayPlan`].
pub fn build_replay_plan(
    manifest: &ReplayManifest,
    data_dir: Option<&Path>,
    rtrm_bundle: Option<&Path>,
    expected_stamp: Option<&str>,
) -> CliResult<ReplayPlan> {
    validate_manifest(manifest)?;
    let stamp_sha256 = manifest.stamp_sha256()?;

    let stamp_matches_expected = if let Some(exp) = expected_stamp {
        let exp_norm = exp.trim().to_ascii_lowercase();
        if !is_sha256_hex(&exp_norm) {
            return Err(CliError::invalid(
                "expected stamp must be 64 lowercase hex chars",
            ));
        }
        Some(exp_norm == stamp_sha256)
    } else {
        None
    };

    let mut feeds = manifest.feed_content_hashes.clone();
    feeds.sort();
    let mut static_configs = manifest.static_config_hashes.clone();
    static_configs.sort();

    let cfg_keys: BTreeSet<&str> = static_configs.iter().map(|(k, _)| k.as_str()).collect();
    let missing_canonical_configs: Vec<String> = CANONICAL_STATIC_CONFIGS
        .iter()
        .copied()
        .filter(|name| !cfg_keys.contains(name))
        .map(str::to_string)
        .collect();

    let mut file_checks = Vec::new();
    if let Some(dir) = data_dir {
        for (k, h) in &feeds {
            file_checks.push(verify_named_file(dir, "feed", k, h, &["feeds", "raw"])?);
        }
        for (k, h) in &static_configs {
            file_checks.push(verify_named_file(
                dir,
                "config",
                k,
                h,
                &["configs", "static"],
            )?);
        }
    }
    if let Some(bundle_path) = rtrm_bundle {
        let actual = sha256_file_hex(bundle_path)?;
        let ok = actual == manifest.rtrm_bundle_hash;
        file_checks.push(FileCheck {
            kind: "rtrm_bundle".into(),
            key: "rtrm_bundle".into(),
            expected_sha256: manifest.rtrm_bundle_hash.clone(),
            actual_sha256: Some(actual),
            resolved_path: Some(bundle_path.display().to_string()),
            ok,
            note: if ok {
                "ok".into()
            } else {
                "hash mismatch".into()
            },
        });
    }

    let all_files_verified = !file_checks.is_empty() && file_checks.iter().all(|c| c.ok);

    Ok(ReplayPlan {
        stamp_sha256,
        stamp_matches_expected,
        wall_clock_now: manifest.wall_clock_now.get(),
        calib_wal_offset: manifest.calib_wal_offset,
        rtrm_bundle_hash: manifest.rtrm_bundle_hash.clone(),
        rng_algo_and_seed: manifest.rng_algo_and_seed.clone(),
        isa_thread_mode: manifest.isa_thread_mode.clone(),
        feeds,
        static_configs,
        missing_canonical_configs,
        file_checks,
        all_files_verified,
    })
}

/// Validates all 6 determinism inputs in a `ReplayManifest`.
pub fn validate_manifest(m: &ReplayManifest) -> CliResult<()> {
    // 1. Feed content hashes.
    if m.feed_content_hashes.is_empty() {
        return Err(CliError::invalid(
            "feed_content_hashes must contain at least one feed",
        ));
    }
    validate_hash_pairs("feed_content_hashes", &m.feed_content_hashes)?;

    // 2. .rtrm v2 bundle hash.
    if !is_sha256_hex(&m.rtrm_bundle_hash) {
        return Err(CliError::invalid(
            "rtrm_bundle_hash must be 64 lowercase hex chars",
        ));
    }

    // 3. UTC wall-clock timestamp.
    if m.wall_clock_now.get() < 0 {
        return Err(CliError::invalid(format!(
            "wall_clock_now must be >= 0, got {}",
            m.wall_clock_now.get()
        )));
    }

    // 4. calib_wal_offset is u64 (always non-negative; presence enforced by serde).

    // 5. Static config hashes.
    if m.static_config_hashes.is_empty() {
        return Err(CliError::invalid(
            "static_config_hashes must contain at least one config",
        ));
    }
    validate_hash_pairs("static_config_hashes", &m.static_config_hashes)?;

    // 6. RNG algorithm + seed and ISA/thread mode.
    if m.rng_algo_and_seed.trim().is_empty() {
        return Err(CliError::invalid("rng_algo_and_seed must not be empty"));
    }
    if m.isa_thread_mode.trim().is_empty() {
        return Err(CliError::invalid("isa_thread_mode must not be empty"));
    }
    Ok(())
}

fn validate_hash_pairs(field: &str, pairs: &[(String, String)]) -> CliResult<()> {
    let mut seen = BTreeSet::new();
    for (k, h) in pairs {
        if k.trim().is_empty() {
            return Err(CliError::invalid(format!("{field} contains an empty key")));
        }
        if !is_safe_key(k) {
            return Err(CliError::invalid(format!(
                "{field} key {k:?} contains disallowed path characters"
            )));
        }
        if !seen.insert(k.as_str()) {
            return Err(CliError::invalid(format!(
                "{field} contains duplicate key {k:?}"
            )));
        }
        if !is_sha256_hex(h) {
            return Err(CliError::invalid(format!(
                "{field}[{k:?}] must be 64 lowercase hex chars"
            )));
        }
    }
    Ok(())
}

fn is_safe_key(k: &str) -> bool {
    !k.starts_with('.') && !k.contains("..") && !k.contains('/') && !k.contains('\\')
}

fn verify_named_file(
    dir: &Path,
    kind: &str,
    key: &str,
    expected: &str,
    subdirs: &[&str],
) -> CliResult<FileCheck> {
    let Some(path) = locate_file(dir, key, subdirs) else {
        return Ok(FileCheck {
            kind: kind.into(),
            key: key.into(),
            expected_sha256: expected.into(),
            actual_sha256: None,
            resolved_path: None,
            ok: false,
            note: "file not found".into(),
        });
    };
    let actual = sha256_file_hex(&path)?;
    let ok = actual == expected;
    Ok(FileCheck {
        kind: kind.into(),
        key: key.into(),
        expected_sha256: expected.into(),
        actual_sha256: Some(actual),
        resolved_path: Some(path.display().to_string()),
        ok,
        note: if ok {
            "ok".into()
        } else {
            "hash mismatch".into()
        },
    })
}

fn locate_file(dir: &Path, key: &str, subdirs: &[&str]) -> Option<PathBuf> {
    const EXTS: &[&str] = &["", ".zip", ".gtfs.zip", ".json", ".csv"];
    let mut bases = vec![dir.to_path_buf()];
    for s in subdirs {
        bases.push(dir.join(s));
    }
    for base in bases {
        for ext in EXTS {
            let name = if ext.is_empty() {
                key.to_string()
            } else {
                format!("{key}{ext}")
            };
            let cand = base.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::util::{testutil::TempDir, write_file};
    use rtr_core::{EpochSec, sha256_hex};

    fn fixture_manifest(fv_hash: String, cfg_hash: String) -> ReplayManifest {
        ReplayManifest {
            feed_content_hashes: vec![
                ("rv_free".into(), sha256_hex(b"rv")),
                ("fv_free".into(), fv_hash),
            ],
            rtrm_bundle_hash: sha256_hex(b"bundle"),
            wall_clock_now: EpochSec::new(1_766_000_000),
            calib_wal_offset: 4096,
            static_config_hashes: vec![
                ("transfer_times".into(), cfg_hash),
                ("systemanschluss_holds".into(), sha256_hex(b"holds")),
                ("hub_platforms".into(), sha256_hex(b"hubs")),
                ("calendar_ferien_de".into(), sha256_hex(b"cal")),
            ],
            rng_algo_and_seed: "splitmix64:42".into(),
            isa_thread_mode: "neon-4t".into(),
        }
    }

    #[test]
    fn replay_plan_is_order_independent_and_verifies_files() {
        let dir = TempDir::new("replay");
        write_file(&dir.path().join("fv_free.zip"), b"fv").unwrap();
        write_file(&dir.path().join("rv_free.zip"), b"rv").unwrap();
        write_file(&dir.path().join("transfer_times.json"), b"tt").unwrap();
        write_file(&dir.path().join("systemanschluss_holds.json"), b"holds").unwrap();
        write_file(&dir.path().join("hub_platforms.json"), b"hubs").unwrap();
        write_file(&dir.path().join("calendar_ferien_de.json"), b"cal").unwrap();
        let bundle = dir.path().join("model.rtrm");
        write_file(&bundle, b"bundle").unwrap();

        let m1 = fixture_manifest(sha256_hex(b"fv"), sha256_hex(b"tt"));
        let mut m2 = m1.clone();
        m2.feed_content_hashes.reverse();
        m2.static_config_hashes.reverse();

        let p1 = build_replay_plan(&m1, Some(dir.path()), Some(&bundle), None).unwrap();
        let p2 = build_replay_plan(&m2, Some(dir.path()), Some(&bundle), Some(&p1.stamp_sha256))
            .unwrap();
        assert_eq!(p1.stamp_sha256, p2.stamp_sha256);
        assert_eq!(p2.stamp_matches_expected, Some(true));
        assert!(p1.all_files_verified);
        assert!(p1.missing_canonical_configs.is_empty());

        // Mismatch detected.
        write_file(&dir.path().join("fv_free.zip"), b"corrupt").unwrap();
        let p_bad = build_replay_plan(&m1, Some(dir.path()), Some(&bundle), None).unwrap();
        assert!(!p_bad.all_files_verified);

        // PlanOnlyExecutor hook works.
        let exec = PlanOnlyExecutor.execute(&p1).unwrap();
        assert!(!exec.executed);
        assert_eq!(exec.stamp_sha256, p1.stamp_sha256);
    }

    #[test]
    fn replay_plan_with_no_paths_is_not_vacuously_verified() {
        let m = fixture_manifest(sha256_hex(b"fv"), sha256_hex(b"tt"));
        let p = build_replay_plan(&m, None, None, None).unwrap();
        assert!(p.file_checks.is_empty());
        assert!(!p.all_files_verified);
    }

    #[test]
    fn rejects_invalid_manifest_and_traversal_keys() {
        let mut m = fixture_manifest(sha256_hex(b"fv"), sha256_hex(b"tt"));
        m.feed_content_hashes
            .push(("../evil".into(), sha256_hex(b"x")));
        assert!(validate_manifest(&m).is_err());

        let mut m2 = fixture_manifest(sha256_hex(b"fv"), sha256_hex(b"tt"));
        m2.rtrm_bundle_hash = "not-a-hash".into();
        assert!(validate_manifest(&m2).is_err());

        let mut m3 = fixture_manifest(sha256_hex(b"fv"), sha256_hex(b"tt"));
        m3.rng_algo_and_seed = "  ".into();
        assert!(validate_manifest(&m3).is_err());
    }
}
