//! Offline ops helpers: `/api/health` snapshot analysis and schema printing.

use std::path::Path;

use serde::{Deserialize, Serialize};

use rtr_core::{DegradedReason, FeatureSchema, FieldDtype, HealthSnapshot, SILVER_SCHEMA};

use crate::error::CliResult;
use crate::util::read_file;

/// Default staleness threshold for forecasts (seconds).
pub const DEFAULT_FORECAST_STALE_SEC: i64 = 900;
/// Default max age of `last_fetched_ts` for a feed to count as "actively fetched".
pub const DEFAULT_FETCH_FRESH_SEC: i64 = 120;
/// Default max age of `last_entity_change_ts` before flagging `rt_frozen`.
pub const DEFAULT_RT_FREEZE_SEC: i64 = 600;

/// Input file format for `rtr-cli ops feeds-health`.
/// Superset of `rtr_core::HealthSnapshot` so snapshots carrying `now_ts`,
/// `forecast_ts`, or `forecast_age_sec` are supported without changing `rtr-core`.
#[derive(Debug, Clone, Deserialize)]
pub struct HealthSnapshotInput {
    #[serde(flatten)]
    pub core: HealthSnapshot,
    /// Reference UTC epoch timestamp used for age checks. If omitted, the max
    /// `last_fetched_ts` across feeds is used.
    #[serde(default)]
    pub now_ts: Option<i64>,
    /// UTC epoch timestamp of the active forecast snapshot.
    #[serde(default)]
    pub forecast_ts: Option<i64>,
    /// Explicit forecast age in seconds (takes precedence over `forecast_ts`).
    #[serde(default)]
    pub forecast_age_sec: Option<i64>,
}

/// Thresholds for [`check_health_snapshot`].
#[derive(Debug, Clone, Copy)]
pub struct HealthThresholds {
    pub forecast_stale_sec: i64,
    pub fetch_fresh_sec: i64,
    pub rt_freeze_sec: i64,
}

impl Default for HealthThresholds {
    fn default() -> Self {
        Self {
            forecast_stale_sec: DEFAULT_FORECAST_STALE_SEC,
            fetch_fresh_sec: DEFAULT_FETCH_FRESH_SEC,
            rt_freeze_sec: DEFAULT_RT_FREEZE_SEC,
        }
    }
}

/// Per-feed health diagnostic.
#[derive(Debug, Clone, Serialize)]
pub struct FeedHealthFinding {
    pub feed_id: String,
    pub entity_count: u64,
    pub fetch_age_sec: i64,
    pub change_age_sec: i64,
    pub rt_frozen: bool,
}

/// Report returned by `rtr-cli ops feeds-health`.
#[derive(Debug, Clone, Serialize)]
pub struct HealthReport {
    pub healthy: bool,
    pub reference_now_ts: i64,
    pub reported_degraded_reason: DegradedReason,
    pub forecast_age_sec: Option<i64>,
    pub forecast_stale: bool,
    pub active_delayed_trips: u64,
    pub cumulative_delayed_today: u64,
    pub flags: Vec<String>,
    pub feeds: Vec<FeedHealthFinding>,
}

/// Reads and evaluates a `/api/health` JSON snapshot from `path` (no live HTTP).
pub fn check_health_file(path: &Path, thresholds: HealthThresholds) -> CliResult<HealthReport> {
    let bytes = read_file(path)?;
    let input: HealthSnapshotInput = serde_json::from_slice(&bytes)?;
    Ok(check_health_snapshot(&input, thresholds))
}

/// Evaluates an already-parsed `/api/health` snapshot.
pub fn check_health_snapshot(
    input: &HealthSnapshotInput,
    thresholds: HealthThresholds,
) -> HealthReport {
    let ref_now = input.now_ts.unwrap_or_else(|| {
        input
            .core
            .feeds
            .iter()
            .map(|f| f.last_fetched_ts.get())
            .max()
            .unwrap_or(0)
    });

    let mut flags = Vec::new();
    if !input.core.is_ready() {
        flags.push(format!(
            "reported_degraded:{:?}",
            input.core.degraded_reason
        ));
    }

    let forecast_age_sec = input
        .forecast_age_sec
        .or_else(|| input.forecast_ts.map(|ts| ref_now.saturating_sub(ts)));
    let forecast_stale = matches!(input.core.degraded_reason, DegradedReason::ForecastStale)
        || forecast_age_sec.is_some_and(|age| age > thresholds.forecast_stale_sec);
    if forecast_stale {
        flags.push("forecast_stale".into());
    }

    let mut any_frozen = matches!(input.core.degraded_reason, DegradedReason::RtFrozen);
    let mut any_future_skew = false;
    let no_feeds = input.core.feeds.is_empty();
    if no_feeds {
        flags.push("no_feeds".into());
    }
    let mut feed_reports = Vec::with_capacity(input.core.feeds.len());
    for f in &input.core.feeds {
        let future_skew = f.last_fetched_ts.get() > ref_now;
        if future_skew {
            any_future_skew = true;
            flags.push(format!("future_skew:{}", f.feed_id.as_str()));
        }
        let fetch_age = ref_now.saturating_sub(f.last_fetched_ts.get());
        let change_age = ref_now.saturating_sub(f.last_entity_change_ts.get());
        let rt_frozen = !future_skew
            && fetch_age <= thresholds.fetch_fresh_sec
            && change_age > thresholds.rt_freeze_sec;
        if rt_frozen {
            any_frozen = true;
            flags.push(format!("rt_frozen:{}", f.feed_id.as_str()));
        }
        feed_reports.push(FeedHealthFinding {
            feed_id: f.feed_id.as_str().to_string(),
            entity_count: f.entity_count,
            fetch_age_sec: fetch_age,
            change_age_sec: change_age,
            rt_frozen,
        });
    }
    if any_frozen && !flags.iter().any(|f| f == "rt_frozen") {
        flags.push("rt_frozen".into());
    }

    let healthy =
        input.core.is_ready() && !no_feeds && !any_future_skew && !forecast_stale && !any_frozen;

    HealthReport {
        healthy,
        reference_now_ts: ref_now,
        reported_degraded_reason: input.core.degraded_reason,
        forecast_age_sec,
        forecast_stale,
        active_delayed_trips: input.core.active_delayed_trips,
        cumulative_delayed_today: input.core.cumulative_delayed_today,
        flags,
        feeds: feed_reports,
    }
}

/// Serializable description of one column in `rtr_core::SILVER_SCHEMA`.
#[derive(Debug, Clone, Serialize)]
pub struct SilverFieldDoc {
    pub name: &'static str,
    pub dtype: FieldDtype,
    pub nullable: bool,
}

/// Combined dump emitted by `rtr-cli ops print-schema`.
#[derive(Debug, Clone, Serialize)]
pub struct SchemaDump {
    pub silver_schema_columns: usize,
    pub silver_schema: Vec<SilverFieldDoc>,
    pub feature_schema_contract: FeatureSchemaContract,
    pub feature_schema: Option<FeatureSchema>,
    pub feature_schema_hash: Option<String>,
}

/// Structural contract for `rtr_core::FeatureSchema` (matches Stage 1 docs).
#[derive(Debug, Clone, Serialize)]
pub struct FeatureSchemaContract {
    pub field_order: Vec<&'static str>,
    pub x_mask_polarity_variants: Vec<&'static str>,
    pub dtypes: Vec<FieldDtype>,
    pub hash_algorithm: &'static str,
}

/// Builds a [`SchemaDump`] covering `SILVER_SCHEMA` and `FeatureSchema`.
/// When `feature_schema_path` is provided, the file is validated and its
/// canonical SHA-256 hash is computed.
pub fn build_schema_dump(feature_schema_path: Option<&Path>) -> CliResult<SchemaDump> {
    let silver_schema: Vec<SilverFieldDoc> = SILVER_SCHEMA
        .iter()
        .map(|f| SilverFieldDoc {
            name: f.name,
            dtype: f.dtype,
            nullable: f.nullable,
        })
        .collect();

    let (feature_schema, feature_schema_hash) = if let Some(p) = feature_schema_path {
        let bytes = read_file(p)?;
        let fs: FeatureSchema = serde_json::from_slice(&bytes)?;
        let hash = fs.schema_hash_hex()?;
        (Some(fs), Some(hash))
    } else {
        (None, None)
    };

    Ok(SchemaDump {
        silver_schema_columns: silver_schema.len(),
        silver_schema,
        feature_schema_contract: FeatureSchemaContract {
            field_order: vec![
                "schema_version",
                "x_mask_polarity",
                "num_fields",
                "mask_fields",
                "cat_fields",
            ],
            x_mask_polarity_variants: vec![
                "one_is_present_zero_is_missing",
                "one_is_missing_zero_is_present",
            ],
            dtypes: vec![
                FieldDtype::F32,
                FieldDtype::F16,
                FieldDtype::I8,
                FieldDtype::I32,
                FieldDtype::I64,
                FieldDtype::Bool,
                FieldDtype::Utf8,
            ],
            hash_algorithm: "sha256(compact_utf8_json)",
        },
        feature_schema,
        feature_schema_hash,
    })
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
    use rtr_core::{EpochSec, FeedHealth, FeedId};

    #[test]
    fn detects_rt_frozen_and_forecast_stale() {
        let now = 1_766_000_000i64;
        let snap = HealthSnapshotInput {
            core: HealthSnapshot {
                active_delayed_trips: 42,
                cumulative_delayed_today: 180,
                degraded_reason: DegradedReason::None,
                feeds: vec![
                    FeedHealth {
                        feed_id: FeedId::new("de_fv").unwrap(),
                        last_fetched_ts: EpochSec::new(now - 10),
                        last_entity_change_ts: EpochSec::new(now - 1800), // frozen!
                        entity_count: 1200,
                    },
                    FeedHealth {
                        feed_id: FeedId::new("de_rv").unwrap(),
                        last_fetched_ts: EpochSec::new(now - 15),
                        last_entity_change_ts: EpochSec::new(now - 30), // healthy
                        entity_count: 9000,
                    },
                ],
            },
            now_ts: Some(now),
            forecast_ts: Some(now - 901), // > 900s stale!
            forecast_age_sec: None,
        };
        let rep = check_health_snapshot(&snap, HealthThresholds::default());
        assert!(!rep.healthy);
        assert!(rep.forecast_stale);
        assert!(rep.flags.contains(&"forecast_stale".to_string()));
        assert!(rep.flags.contains(&"rt_frozen:de_fv".to_string()));
        assert!(!rep.flags.contains(&"rt_frozen:de_rv".to_string()));

        // Exactly 900s is not > 900s.
        let mut ok_snap = snap;
        ok_snap.forecast_ts = Some(now - 900);
        ok_snap.core.feeds[0].last_entity_change_ts = EpochSec::new(now - 20);
        let rep_ok = check_health_snapshot(&ok_snap, HealthThresholds::default());
        assert!(rep_ok.healthy);
        assert!(!rep_ok.forecast_stale);
    }

    #[test]
    fn flags_empty_feeds_and_future_skewed_fetch_ts() {
        let now = 1_766_000_000i64;
        let empty = HealthSnapshotInput {
            core: HealthSnapshot {
                active_delayed_trips: 0,
                cumulative_delayed_today: 0,
                degraded_reason: DegradedReason::None,
                feeds: vec![],
            },
            now_ts: Some(now),
            forecast_ts: Some(now),
            forecast_age_sec: None,
        };
        let rep_empty = check_health_snapshot(&empty, HealthThresholds::default());
        assert!(!rep_empty.healthy);
        assert!(rep_empty.flags.contains(&"no_feeds".to_string()));

        let skewed = HealthSnapshotInput {
            core: HealthSnapshot {
                active_delayed_trips: 0,
                cumulative_delayed_today: 0,
                degraded_reason: DegradedReason::None,
                feeds: vec![FeedHealth {
                    feed_id: FeedId::new("de_fv").unwrap(),
                    last_fetched_ts: EpochSec::new(now + 300),
                    last_entity_change_ts: EpochSec::new(now + 300),
                    entity_count: 10,
                }],
            },
            now_ts: Some(now),
            forecast_ts: Some(now),
            forecast_age_sec: None,
        };
        let rep_skew = check_health_snapshot(&skewed, HealthThresholds::default());
        assert!(!rep_skew.healthy);
        assert!(rep_skew.flags.contains(&"future_skew:de_fv".to_string()));
    }

    #[test]
    fn print_schema_includes_all_17_silver_columns() {
        let dump = build_schema_dump(None).unwrap();
        assert_eq!(dump.silver_schema_columns, 17);
        assert_eq!(dump.silver_schema.len(), 17);
    }
}
