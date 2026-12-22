use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RtrError};

fn validate_non_empty(kind: &'static str, raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(RtrError::InvalidId {
            kind,
            reason: "must not be empty".to_string(),
        });
    }
    Ok(trimmed.to_string())
}

macro_rules! string_id {
    ($name:ident, $label:literal) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            pub fn new(raw: impl AsRef<str>) -> Result<Self> {
                Ok(Self(validate_non_empty($label, raw.as_ref())?))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_inner(self) -> String {
                self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = RtrError;

            fn try_from(value: String) -> Result<Self> {
                Self::new(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_id!(StopId, "StopId");
string_id!(TripId, "TripId");
string_id!(RouteId, "RouteId");
string_id!(FeedId, "FeedId");
string_id!(AgencyId, "AgencyId");

/// Monotonic clustering epoch. Changing platform names or adding new platforms
/// never alters an existing `(epoch, anchor_id)` identity within the same epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ClusterEpoch(pub u32);

impl ClusterEpoch {
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for ClusterEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

/// Stable, epoch-versioned stop cluster identifier.
///
/// Ordering is strictly by `(epoch, anchor_id)` — never by `stop_name` — so
/// renaming or adding a sibling platform never mutates downstream `JourneyUidV2`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ClusterId {
    epoch: ClusterEpoch,
    anchor_id: StopId,
}

impl ClusterId {
    pub fn new(epoch: ClusterEpoch, anchor_id: StopId) -> Self {
        Self { epoch, anchor_id }
    }

    pub fn epoch(&self) -> ClusterEpoch {
        self.epoch
    }

    pub fn anchor_id(&self) -> &StopId {
        &self.anchor_id
    }

    /// Canonical string representation used in `JourneyUidV2` hashing.
    pub fn canonical_key(&self) -> String {
        format!("{}:{}", self.epoch, self.anchor_id)
    }

    /// Sorts a slice of member stop IDs strictly by immutable `StopId` order.
    pub fn sort_member_stops(members: &mut [StopId]) {
        members.sort();
    }
}

impl fmt::Display for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.epoch, self.anchor_id)
    }
}

/// Namespaced operator identifier: `<feed>:<agency_id>`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct OperatorUid(String);

impl OperatorUid {
    /// Builds a canonical `<feed>:<agency_id>` identifier matching
    /// `pipeline/archiver/schema.py::make_operator_uid`.
    pub fn from_parts(feed: &FeedId, agency: &AgencyId) -> Result<Self> {
        let feed_norm = feed.as_str().trim().to_ascii_lowercase();
        if feed_norm.is_empty() || feed_norm.contains(':') {
            return Err(RtrError::InvalidId {
                kind: "OperatorUid",
                reason: "feed must be non-empty and must not contain ':'".to_string(),
            });
        }
        let agency_norm = agency.as_str().trim();
        if agency_norm.is_empty() {
            return Err(RtrError::InvalidId {
                kind: "OperatorUid",
                reason: "agency_id must be non-empty".to_string(),
            });
        }
        Ok(Self(format!("{feed_norm}:{agency_norm}")))
    }

    /// Parses an existing namespaced `<feed>:<agency_id>` string, normalizing
    /// `feed` to lowercase to match [`Self::from_parts`] and `schema.py`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let Some((feed, agency)) = trimmed.split_once(':') else {
            return Err(RtrError::InvalidId {
                kind: "OperatorUid",
                reason: format!("expected 'feed:agency_id', got {raw:?}"),
            });
        };
        let feed_norm = feed.trim().to_ascii_lowercase();
        let agency_norm = agency.trim();
        if feed_norm.is_empty() || agency_norm.is_empty() {
            return Err(RtrError::InvalidId {
                kind: "OperatorUid",
                reason: format!("feed and agency_id must be non-empty, got {raw:?}"),
            });
        }
        Ok(Self(format!("{feed_norm}:{agency_norm}")))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn feed(&self) -> &str {
        self.0
            .split_once(':')
            .map(|(feed, _)| feed)
            .unwrap_or(&self.0)
    }

    pub fn agency(&self) -> &str {
        self.0
            .split_once(':')
            .map(|(_, agency)| agency)
            .unwrap_or("")
    }
}

impl TryFrom<String> for OperatorUid {
    type Error = RtrError;

    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

impl From<OperatorUid> for String {
    fn from(value: OperatorUid) -> Self {
        value.0
    }
}

impl fmt::Display for OperatorUid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated IANA timezone identifier (e.g. `"Europe/Berlin"`, `"Europe/London"`).
///
/// Used solely for formatting and service-date derivation; internal timestamps
/// are always stored as UTC `EpochSec`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TzId(String);

impl TzId {
    pub fn new(raw: impl AsRef<str>) -> Result<Self> {
        let s = validate_non_empty("TzId", raw.as_ref())?;
        if s.chars().any(char::is_whitespace) {
            return Err(RtrError::InvalidId {
                kind: "TzId",
                reason: "must not contain whitespace".to_string(),
            });
        }
        if !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'-' | b'+'))
        {
            return Err(RtrError::InvalidId {
                kind: "TzId",
                reason: "contains non-IANA characters".to_string(),
            });
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TzId {
    type Error = RtrError;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

impl From<TzId> for String {
    fn from(value: TzId) -> Self {
        value.0
    }
}

impl fmt::Display for TzId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Canonical Student-`t` copula factor loadings (replaces ambiguous `L_k`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FactorVec(pub [f32; 16]);

impl FactorVec {
    pub const DIM: usize = 16;

    pub const fn zero() -> Self {
        Self([0.0; Self::DIM])
    }

    pub fn as_slice(&self) -> &[f32; Self::DIM] {
        &self.0
    }

    pub fn is_finite(&self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }
}

impl Default for FactorVec {
    fn default() -> Self {
        Self::zero()
    }
}

/// Vertical station interchange level (replaces ambiguous `L_k`).
///
/// Matches `oben` / `tief` / `surface` partitioning in `pipeline/archiver/schema.py`
/// while preserving arbitrary numeric GTFS `levels.txt` indices via `Other(i16)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LevelTag {
    Oben,
    Tief,
    #[default]
    Surface,
    Other(i16),
}

impl LevelTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Oben => "oben",
            Self::Tief => "tief",
            Self::Surface => "surface",
            Self::Other(_) => "other",
        }
    }

    /// Normalizes vertical station level metadata following
    /// `pipeline/archiver/schema.py::normalize_level_tag`.
    pub fn parse(stop_name: Option<&str>, explicit_level: Option<&str>) -> Self {
        if let Some(raw) = explicit_level {
            let lv = raw.trim().to_ascii_lowercase();
            match lv.as_str() {
                "oben" | "upper" | "elevated" | "1" | "2" => return Self::Oben,
                "tief" | "underground" | "subsurface" | "-1" | "-2" | "u" => return Self::Tief,
                "surface" | "0" => return Self::Surface,
                "" => {}
                _ if lv.contains("tief") => return Self::Tief,
                _ if lv.contains("oben") => return Self::Oben,
                _ => {
                    if let Ok(idx) = lv.parse::<i16>() {
                        return Self::Other(idx);
                    }
                }
            }
        }
        if let Some(name) = stop_name {
            let lower = name.trim().to_ascii_lowercase();
            if has_word(&lower, "tief")
                || lower.contains("untergrund")
                || lower.starts_with("u-bahn")
            {
                return Self::Tief;
            }
            if has_word(&lower, "oben") || lower.contains("hochbahn") {
                return Self::Oben;
            }
        }
        Self::Surface
    }
}

fn has_word(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == needle)
}

impl fmt::Display for LevelTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other(idx) => write!(f, "other({idx})"),
            _ => f.write_str(self.as_str()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn cluster_id_orders_strictly_by_epoch_and_anchor_id() {
        let mut ids = [
            ClusterId::new(ClusterEpoch(2), StopId::new("a_stop").unwrap()),
            ClusterId::new(ClusterEpoch(1), StopId::new("z_stop").unwrap()),
            ClusterId::new(ClusterEpoch(1), StopId::new("a_stop").unwrap()),
        ];
        ids.sort();
        assert_eq!(ids[0].to_string(), "e1:a_stop");
        assert_eq!(ids[1].to_string(), "e1:z_stop");
        assert_eq!(ids[2].to_string(), "e2:a_stop");
    }

    #[test]
    fn serde_deserialization_validates_ids() {
        assert!(serde_json::from_str::<StopId>(r#""""#).is_err());
        assert!(serde_json::from_str::<StopId>(r#""   ""#).is_err());
        assert_eq!(
            serde_json::from_str::<StopId>(r#""2or8""#)
                .unwrap()
                .as_str(),
            "2or8"
        );
        assert!(serde_json::from_str::<OperatorUid>(r#""missing_colon""#).is_err());
        assert!(serde_json::from_str::<TzId>(r#""Europe Berlin""#).is_err());
    }

    #[test]
    fn cluster_member_sorting_uses_stop_id() {
        let mut members = vec![
            StopId::new("88lx").unwrap(),
            StopId::new("2or8").unwrap(),
            StopId::new("1ok1").unwrap(),
        ];
        ClusterId::sort_member_stops(&mut members);
        let strs: Vec<&str> = members.iter().map(StopId::as_str).collect();
        assert_eq!(strs, vec!["1ok1", "2or8", "88lx"]);
    }

    #[test]
    fn operator_uid_validates_namespace() {
        let op = OperatorUid::from_parts(
            &FeedId::new("DE_FV").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        assert_eq!(op.as_str(), "de_fv:DB");
        assert_eq!(op.feed(), "de_fv");
        assert_eq!(op.agency(), "DB");
        let parsed = OperatorUid::parse("  DE_FV : DB ").unwrap();
        assert_eq!(parsed, op);
        assert_eq!(parsed.as_str(), "de_fv:DB");
        assert!(OperatorUid::parse("missing_colon").is_err());
        assert!(OperatorUid::parse(":DB").is_err());
        assert!(OperatorUid::parse("fv:").is_err());
    }

    #[test]
    fn tz_id_validation() {
        assert!(TzId::new("Europe/Berlin").is_ok());
        assert!(TzId::new("Europe/London").is_ok());
        assert!(TzId::new("Etc/GMT+1").is_ok());
        assert!(TzId::new("").is_err());
        assert!(TzId::new("Europe Berlin").is_err());
        assert!(TzId::new("Europe/Berlin;DROP").is_err());
    }

    #[test]
    fn level_tag_parsing_and_factor_vec_distinctness() {
        assert_eq!(
            LevelTag::parse(Some("Frankfurt Hbf (tief)"), None),
            LevelTag::Tief
        );
        assert_eq!(
            LevelTag::parse(Some("Berlin Hbf (oben)"), None),
            LevelTag::Oben
        );
        assert_eq!(
            LevelTag::parse(Some("München Hbf"), None),
            LevelTag::Surface
        );
        assert_eq!(LevelTag::parse(Some("Main"), Some("-1")), LevelTag::Tief);
        assert_eq!(
            LevelTag::parse(Some("Main"), Some("-3")),
            LevelTag::Other(-3)
        );
        assert_eq!(LevelTag::parse(Some("Tiefenbach"), None), LevelTag::Surface);

        let fv = FactorVec::zero();
        assert_eq!(fv.as_slice().len(), 16);
        assert!(fv.is_finite());
    }
}
