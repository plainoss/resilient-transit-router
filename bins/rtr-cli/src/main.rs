#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! `rtr-cli` binary entry point.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use rtr_cli::eval::{EvalConfig, evaluate_records, load_records};
use rtr_cli::import::{ImportOptions, export_sqlite_to_ndjson};
use rtr_cli::ops::{
    DEFAULT_FETCH_FRESH_SEC, DEFAULT_FORECAST_STALE_SEC, DEFAULT_RT_FREEZE_SEC, HealthThresholds,
    build_schema_dump, check_health_file,
};
use rtr_cli::replay::{PlanOnlyExecutor, ReplayExecutor, build_replay_plan_from_file};
use rtr_cli::rtrm::{
    keygen_to_files, leak_check_file, load_signing_key, load_verifying_key, pack_bundle,
    sign_bundle_file, verify_bundle_file,
};
use rtr_cli::util::{read_file, to_pretty_json, write_file};

#[derive(Parser)]
#[command(
    name = "rtr-cli",
    version,
    about = "Offline ops, ReplayManifest replay, eval, .rtrm v2 signing, and eval_audit importer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Pack, sign, verify, leak-check, or generate test keys for `.rtrm` v2 bundles.
    Rtrm {
        #[command(subcommand)]
        action: RtrmAction,
    },
    /// Compute probabilistic evaluation metrics (CRPS, Brier, ROC-AUC, ECE, bootstrap CI).
    Eval {
        /// Prediction file (NDJSON or CSV).
        #[arg(long)]
        input: PathBuf,
        /// Optional format override: `ndjson` or `csv`.
        #[arg(long)]
        format: Option<String>,
        /// Number of equal-width reliability bins for ECE.
        #[arg(long, default_value_t = 10)]
        ece_bins: usize,
        /// Seeded bootstrap iterations (0 disables CIs).
        #[arg(long, default_value_t = 1000)]
        bootstrap: usize,
        /// Deterministic SplitMix64 bootstrap seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Two-sided significance level for percentile CIs.
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
    },
    /// Validate a `ReplayManifest`, verify local file hashes, and emit a deterministic plan.
    Replay {
        /// Path to `ReplayManifest` JSON file.
        #[arg(long)]
        manifest: PathBuf,
        /// Optional local directory containing referenced feeds and static configs.
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Optional `.rtrm` v2 bundle file to hash-verify against `rtrm_bundle_hash`.
        #[arg(long)]
        rtrm_bundle: Option<PathBuf>,
        /// Optional expected SHA-256 stamp to compare against.
        #[arg(long)]
        expected_stamp: Option<String>,
    },
    /// One-shot read-only `eval_audit.sqlite` -> NDJSON exporter (pure safe Rust).
    ImportEvalAudit {
        /// Path to SQLite database file (opened strictly read-only).
        #[arg(long)]
        input: PathBuf,
        /// Output directory for `<table>.ndjson` and `export_manifest.json`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Allow reading even when a `-wal` sidecar exists (does NOT replay WAL).
        #[arg(long)]
        allow_wal_ignore: bool,
        /// Optional comma-separated subset of table names to export.
        #[arg(long)]
        tables: Option<String>,
        /// Optional max rows per table.
        #[arg(long)]
        limit: Option<u64>,
    },
    /// Small offline ops helpers.
    Ops {
        #[command(subcommand)]
        action: OpsAction,
    },
}

#[derive(Subcommand)]
enum RtrmAction {
    /// Pack manifest JSON and raw payload bytes into a 64-byte-aligned `.rtrm` v2 bundle.
    Pack {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        payload: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Optional Ed25519 signing key file (32 raw bytes or 64 hex chars).
        #[arg(long)]
        key_file: Option<PathBuf>,
        /// Optional env var holding Ed25519 signing key (never logged).
        #[arg(long)]
        key_env: Option<String>,
    },
    /// Sign an `.rtrm` v2 bundle with Ed25519 over `header[0..128] || manifest || payload`.
    Sign {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        key_file: Option<PathBuf>,
        #[arg(long)]
        key_env: Option<String>,
    },
    /// Verify `.rtrm` v2 integrity (CRC32C, SHA-256, alignment) and Ed25519 signature.
    Verify {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        pubkey_file: Option<PathBuf>,
        #[arg(long)]
        pubkey_env: Option<String>,
    },
    /// Scan manifest and attribution strings for leaks and verify CC BY-SA 4.0 / ODbL.
    LeakCheck {
        /// `.rtrm` v2 bundle or standalone manifest JSON file.
        #[arg(long)]
        input: PathBuf,
    },
    /// Test-only Ed25519 keypair generator (writes 32-byte seed and public key).
    Keygen {
        #[arg(long)]
        secret_out: PathBuf,
        #[arg(long)]
        public_out: PathBuf,
        /// Encode keys as 64 lowercase hex chars instead of 32 raw bytes.
        #[arg(long)]
        hex: bool,
    },
}

#[derive(Subcommand)]
enum OpsAction {
    /// Inspect a saved `/api/health` JSON snapshot file for `rt_frozen` and `forecast_stale`.
    FeedsHealth {
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long, default_value_t = DEFAULT_FORECAST_STALE_SEC)]
        forecast_stale_sec: i64,
        #[arg(long, default_value_t = DEFAULT_FETCH_FRESH_SEC)]
        fetch_fresh_sec: i64,
        #[arg(long, default_value_t = DEFAULT_RT_FREEZE_SEC)]
        rt_freeze_sec: i64,
        /// Exit 0 even when unhealthy flags are detected.
        #[arg(long)]
        no_fail: bool,
    },
    /// Dump `SILVER_SCHEMA` and `FeatureSchema` contract (plus optional validated file).
    PrintSchema {
        #[arg(long)]
        feature_schema: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> rtr_cli::CliResult<ExitCode> {
    match cli.command {
        Commands::Rtrm { action } => run_rtrm(action),
        Commands::Eval {
            input,
            format,
            ece_bins,
            bootstrap,
            seed,
            alpha,
        } => {
            let records = load_records(&input, format.as_deref())?;
            let report = evaluate_records(
                &records,
                EvalConfig {
                    ece_bins,
                    bootstrap_iters: bootstrap,
                    seed,
                    alpha,
                },
            )?;
            print!("{}", to_pretty_json(&report)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Replay {
            manifest,
            data_dir,
            rtrm_bundle,
            expected_stamp,
        } => {
            let plan = build_replay_plan_from_file(
                &manifest,
                data_dir.as_deref(),
                rtrm_bundle.as_deref(),
                expected_stamp.as_deref(),
            )?;
            let exec = PlanOnlyExecutor.execute(&plan)?;
            let ok = plan.all_files_verified && plan.stamp_matches_expected != Some(false);
            let output = serde_json::json!({ "plan": plan, "execution": exec });
            print!("{}", to_pretty_json(&output)?);
            Ok(if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            })
        }
        Commands::ImportEvalAudit {
            input,
            out_dir,
            allow_wal_ignore,
            tables,
            limit,
        } => {
            let table_filter = tables.map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(str::to_string)
                    .collect::<BTreeSet<_>>()
            });
            let summary = export_sqlite_to_ndjson(
                &input,
                &out_dir,
                &ImportOptions {
                    allow_wal_ignore,
                    table_filter,
                    limit_per_table: limit,
                },
            )?;
            print!("{}", to_pretty_json(&summary)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Ops { action } => run_ops(action),
    }
}

fn run_rtrm(action: RtrmAction) -> rtr_cli::CliResult<ExitCode> {
    match action {
        RtrmAction::Pack {
            manifest,
            payload,
            output,
            key_file,
            key_env,
        } => {
            let manifest_bytes = read_file(&manifest)?;
            let payload_bytes = read_file(&payload)?;
            let sk = if key_file.is_some() || key_env.is_some() {
                Some(load_signing_key(key_file.as_deref(), key_env.as_deref())?)
            } else {
                None
            };
            let bundle = pack_bundle(&manifest_bytes, &payload_bytes, sk.as_ref())?;
            write_file(&output, &bundle)?;
            println!(
                "packed {} ({} bytes, signed={})",
                output.display(),
                bundle.len(),
                sk.is_some()
            );
            Ok(ExitCode::SUCCESS)
        }
        RtrmAction::Sign {
            input,
            output,
            key_file,
            key_env,
        } => {
            let sk = load_signing_key(key_file.as_deref(), key_env.as_deref())?;
            sign_bundle_file(&input, &output, &sk)?;
            println!("signed {}", output.display());
            Ok(ExitCode::SUCCESS)
        }
        RtrmAction::Verify {
            input,
            pubkey_file,
            pubkey_env,
        } => {
            let pk = load_verifying_key(pubkey_file.as_deref(), pubkey_env.as_deref())?;
            let report = verify_bundle_file(&input, &pk)?;
            print!("{}", to_pretty_json(&report)?);
            Ok(ExitCode::SUCCESS)
        }
        RtrmAction::LeakCheck { input } => {
            let report = leak_check_file(&input)?;
            print!("{}", to_pretty_json(&report)?);
            Ok(if report.clean {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            })
        }
        RtrmAction::Keygen {
            secret_out,
            public_out,
            hex,
        } => {
            keygen_to_files(&secret_out, &public_out, hex)?;
            println!(
                "generated test-only Ed25519 keypair: secret={}, public={} (hex={hex})",
                secret_out.display(),
                public_out.display()
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn run_ops(action: OpsAction) -> rtr_cli::CliResult<ExitCode> {
    match action {
        OpsAction::FeedsHealth {
            snapshot,
            forecast_stale_sec,
            fetch_fresh_sec,
            rt_freeze_sec,
            no_fail,
        } => {
            let report = check_health_file(
                &snapshot,
                HealthThresholds {
                    forecast_stale_sec,
                    fetch_fresh_sec,
                    rt_freeze_sec,
                },
            )?;
            print!("{}", to_pretty_json(&report)?);
            Ok(if report.healthy || no_fail {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            })
        }
        OpsAction::PrintSchema { feature_schema } => {
            let dump = build_schema_dump(feature_schema.as_deref())?;
            print!("{}", to_pretty_json(&dump)?);
            Ok(ExitCode::SUCCESS)
        }
    }
}
