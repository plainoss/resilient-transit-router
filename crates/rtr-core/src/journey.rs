use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, RtrError};
use crate::ids::{ClusterId, OperatorUid};
use crate::time::EpochSec;

/// Default numeric departure tolerance (seconds) for `JourneyUidV2` matching.
/// No `round_to_2min` bucketing is ever performed inside the hash.
pub const DEFAULT_TIME_TOL_SEC: u32 = 120;

/// Normalizes a line token matching `pipeline/archiver/schema.py::norm_line_token`
/// (uses Unicode `.to_uppercase()` to match Python `.upper()`).
pub fn norm_line_token(raw: &str) -> String {
    raw.split_whitespace().collect::<String>().to_uppercase()
}

/// Validates a strict `YYYY-MM-DD` service date without silent normalization.
fn validate_service_date(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() != 10 || bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return Err(RtrError::InvalidServiceDate {
            value: raw.to_string(),
        });
    }
    let year: u32 = trimmed
        .get(0..4)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| RtrError::InvalidServiceDate {
            value: raw.to_string(),
        })?;
    let month: u32 = trimmed
        .get(5..7)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| RtrError::InvalidServiceDate {
            value: raw.to_string(),
        })?;
    let day: u32 = trimmed
        .get(8..10)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| RtrError::InvalidServiceDate {
            value: raw.to_string(),
        })?;

    if year < 1970 || !(1..=12).contains(&month) {
        return Err(RtrError::InvalidServiceDate {
            value: raw.to_string(),
        });
    }
    let is_leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap => 29,
        2 => 28,
        _ => 0,
    };
    if day == 0 || day > max_day {
        return Err(RtrError::InvalidServiceDate {
            value: raw.to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// Structural fields hashed into [`JourneyUidV2`].
///
/// Intentionally omits any departure timestamp or `round_to_2min` bucket so
/// minor schedule jitter (`±1s..±120s`) never flips the identity hash.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JourneyUidKey {
    pub operator_uid: OperatorUid,
    pub service_class: String,
    pub line_token: String,
    pub origin_cluster: ClusterId,
    pub dest_cluster: ClusterId,
    pub service_date: String,
    pub disambig: String,
}

/// Canonical `jv2_<sha256[:16]>` journey identifier matching
/// `pipeline/archiver/schema.py::compute_journey_uid_base`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct JourneyUidV2(String);

impl JourneyUidV2 {
    /// Computes `jv2_<sha256[:16]>` from structural fields using exact `service_date`,
    /// `service_class`, normalized `line_token`, cluster IDs, and `disambig`.
    pub fn compute(key: &JourneyUidKey) -> Result<Self> {
        let service_date = validate_service_date(&key.service_date)?;
        let service_class = key.service_class.trim().to_uppercase();
        let line_token = norm_line_token(&key.line_token);
        let origin_cluster = key.origin_cluster.canonical_key();
        let dest_cluster = key.dest_cluster.canonical_key();
        let disambig = key.disambig.trim();

        let payload = [
            "jv2",
            key.operator_uid.as_str(),
            &service_class,
            &line_token,
            &origin_cluster,
            &dest_cluster,
            &service_date,
            disambig,
        ]
        .join("|");

        let digest = Sha256::digest(payload.as_bytes());
        let first_8 = digest
            .get(0..8)
            .ok_or_else(|| RtrError::InvalidJourneyUid {
                value: payload,
                reason: "sha256 output truncated".to_string(),
            })?;
        Ok(Self(format!("jv2_{}", hex::encode(first_8))))
    }

    /// Computes using pre-formatted cluster ID strings (useful for byte-for-byte
    /// parity tests against `pipeline/archiver/schema.py`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_raw(
        operator_uid: &OperatorUid,
        service_class: &str,
        line_token: &str,
        origin_cluster_id: &str,
        dest_cluster_id: &str,
        service_date: &str,
        disambig: &str,
    ) -> Result<Self> {
        let service_date = validate_service_date(service_date)?;
        let origin_cluster_id = origin_cluster_id.trim();
        let dest_cluster_id = dest_cluster_id.trim();
        if origin_cluster_id.is_empty() || dest_cluster_id.is_empty() {
            return Err(RtrError::InvalidJourneyUid {
                value: format!("{origin_cluster_id}->{dest_cluster_id}"),
                reason: "origin and destination cluster IDs must be non-empty".to_string(),
            });
        }
        let payload = [
            "jv2",
            operator_uid.as_str(),
            &service_class.trim().to_uppercase(),
            &norm_line_token(line_token),
            origin_cluster_id,
            dest_cluster_id,
            &service_date,
            disambig.trim(),
        ]
        .join("|");

        let digest = Sha256::digest(payload.as_bytes());
        let first_8 = digest
            .get(0..8)
            .ok_or_else(|| RtrError::InvalidJourneyUid {
                value: payload,
                reason: "sha256 output truncated".to_string(),
            })?;
        Ok(Self(format!("jv2_{}", hex::encode(first_8))))
    }

    /// Parses and validates an existing `jv2_<16 lowercase hex>` string.
    pub fn parse(raw: &str) -> Result<Self> {
        let Some(hex_part) = raw.strip_prefix("jv2_") else {
            return Err(RtrError::InvalidJourneyUid {
                value: raw.to_string(),
                reason: "missing 'jv2_' prefix".to_string(),
            });
        };
        if hex_part.len() != 16
            || !hex_part
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(RtrError::InvalidJourneyUid {
                value: raw.to_string(),
                reason: "expected exactly 16 lowercase hex characters after 'jv2_'".to_string(),
            });
        }
        Ok(Self(raw.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for JourneyUidV2 {
    type Error = RtrError;

    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

impl From<JourneyUidV2> for String {
    fn from(value: JourneyUidV2) -> Self {
        value.0
    }
}

impl fmt::Display for JourneyUidV2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Dual-read result supporting both canonical `jv2_<sha256[:16]>` and legacy
/// gateway `v2:<OPERATOR_UID>:<fnv1a_hex16>` during the shadow cutover window.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ParsedJourneyUid {
    V2(JourneyUidV2),
    LegacyV2 {
        operator_uid: String,
        fnv1a_hex16: String,
    },
}

/// Parses either canonical `jv2_<sha256[:16]>` or legacy `v2:<OPERATOR_UID>:<fnv1a_hex16>`.
///
/// Legacy `OPERATOR_UID` may itself contain `:` (e.g. `v2:delfi:DB:0123456789abcdef`),
/// so splitting occurs at the rightmost `:`.
pub fn parse_journey_uid_dual_read(raw: &str) -> Result<ParsedJourneyUid> {
    let trimmed = raw.trim();
    if trimmed.starts_with("jv2_") {
        return Ok(ParsedJourneyUid::V2(JourneyUidV2::parse(trimmed)?));
    }
    if let Some(rest) = trimmed.strip_prefix("v2:") {
        let Some((operator_uid, hash)) = rest.rsplit_once(':') else {
            return Err(RtrError::InvalidJourneyUid {
                value: raw.to_string(),
                reason: "legacy v2: UID missing trailing ':<fnv1a_hex16>'".to_string(),
            });
        };
        if operator_uid.trim().is_empty() {
            return Err(RtrError::InvalidJourneyUid {
                value: raw.to_string(),
                reason: "legacy v2: UID has empty OPERATOR_UID".to_string(),
            });
        }
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(RtrError::InvalidJourneyUid {
                value: raw.to_string(),
                reason: "legacy v2: UID hash must be 16 hex characters".to_string(),
            });
        }
        return Ok(ParsedJourneyUid::LegacyV2 {
            operator_uid: operator_uid.to_string(),
            fnv1a_hex16: hash.to_ascii_lowercase(),
        });
    }
    Err(RtrError::InvalidJourneyUid {
        value: raw.to_string(),
        reason: "expected 'jv2_<sha256[:16]>' or legacy 'v2:<OPERATOR_UID>:<fnv1a_hex16>'"
            .to_string(),
    })
}

/// Overflow-safe numeric `±tol_sec` comparison replacing `round_to_2min`.
#[inline]
pub const fn within_tolerance_sec(a: EpochSec, b: EpochSec, tol_sec: u32) -> bool {
    a.abs_diff(b) <= tol_sec as u64
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::ids::{AgencyId, ClusterEpoch, FeedId, StopId};

    #[test]
    fn journey_uid_v2_matches_python_sha256_contract() {
        let op = OperatorUid::from_parts(
            &FeedId::new("de_delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let uid =
            JourneyUidV2::compute_raw(&op, "ice", "ICE 22", "sc_fra", "sc_muc", "2026-12-22", "")
                .unwrap();

        let expected_payload = "jv2|de_delfi:DB|ICE|ICE22|sc_fra|sc_muc|2026-12-22|";
        let expected_hash = hex::encode(&Sha256::digest(expected_payload.as_bytes())[..8]);
        assert_eq!(uid.as_str(), format!("jv2_{expected_hash}"));
        assert_eq!(JourneyUidV2::parse(uid.as_str()).unwrap(), uid);
    }

    #[test]
    fn journey_uid_v2_uses_disambig_and_exact_service_date() {
        let op = OperatorUid::parse("de_fv:DB").unwrap();
        let base = JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: "ICE 40".to_string(),
            origin_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("2or8").unwrap()),
            dest_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("11vv").unwrap()),
            service_date: "2026-12-22".to_string(),
            disambig: String::new(),
        };
        let mut with_disambig = base.clone();
        with_disambig.disambig = "part2".to_string();
        assert_ne!(
            JourneyUidV2::compute(&base).unwrap(),
            JourneyUidV2::compute(&with_disambig).unwrap()
        );

        let mut bad_date = base.clone();
        bad_date.service_date = "2026-02-29".to_string();
        assert!(JourneyUidV2::compute(&bad_date).is_err());

        let mut leap_date = base;
        leap_date.service_date = "2024-02-29".to_string();
        assert!(JourneyUidV2::compute(&leap_date).is_ok());
    }

    #[test]
    fn dual_read_parser_supports_jv2_and_legacy_v2() {
        let op = OperatorUid::parse("de_fv:DB").unwrap();
        let jv2 = JourneyUidV2::compute_raw(
            &op,
            "ECE",
            "ECE 20",
            "e1:2or8",
            "e1:basel",
            "2026-12-22",
            "",
        )
        .unwrap();
        assert_eq!(
            parse_journey_uid_dual_read(jv2.as_str()).unwrap(),
            ParsedJourneyUid::V2(jv2)
        );

        // Namespaced operator_uid inside legacy v2: prefix
        assert_eq!(
            parse_journey_uid_dual_read("v2:de_fv:DB:0123456789ABCDEF").unwrap(),
            ParsedJourneyUid::LegacyV2 {
                operator_uid: "de_fv:DB".to_string(),
                fnv1a_hex16: "0123456789abcdef".to_string(),
            }
        );

        // Simple operator_uid inside legacy v2: prefix
        assert_eq!(
            parse_journey_uid_dual_read("v2:DB:deadbeef01234567").unwrap(),
            ParsedJourneyUid::LegacyV2 {
                operator_uid: "DB".to_string(),
                fnv1a_hex16: "deadbeef01234567".to_string(),
            }
        );

        assert!(parse_journey_uid_dual_read("v2:DB:short").is_err());
        assert!(parse_journey_uid_dual_read("raw_trip_123").is_err());
    }

    #[test]
    fn tolerance_check_is_overflow_safe() {
        assert!(within_tolerance_sec(
            EpochSec::new(1000),
            EpochSec::new(1120),
            120
        ));
        assert!(!within_tolerance_sec(
            EpochSec::new(1000),
            EpochSec::new(1121),
            120
        ));
        assert!(!within_tolerance_sec(
            EpochSec::new(i64::MIN),
            EpochSec::new(i64::MAX),
            120
        ));
    }

    #[test]
    fn serde_deserialization_validates_journey_uid_v2() {
        assert!(serde_json::from_str::<JourneyUidV2>(r#""x""#).is_err());
        assert!(serde_json::from_str::<JourneyUidV2>(r#""jv2_0123456789ABCDEF""#).is_err());
        let valid = r#""jv2_0123456789abcdef""#;
        assert_eq!(
            serde_json::from_str::<JourneyUidV2>(valid)
                .unwrap()
                .as_str(),
            "jv2_0123456789abcdef"
        );
    }
}
