use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RtrError};
use crate::ids::{OperatorUid, StopId};
use crate::journey::JourneyUidV2;

/// UTC Unix timestamp in whole seconds.
///
/// All internal timestamps are stored as UTC `EpochSec`. Per-stop `TzId` is
/// used strictly for display formatting and service-date derivation (anchoring
/// GTFS times `>= 24:00:00` to local service-day noon minus 12 hours).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpochSec(pub i64);

impl EpochSec {
    pub const fn new(utc_seconds: i64) -> Self {
        Self(utc_seconds)
    }

    pub const fn get(self) -> i64 {
        self.0
    }

    /// Truncates UTC epoch seconds down to the containing hour boundary (div-euclid).
    pub const fn floor_hour_epoch(self) -> i64 {
        self.0.div_euclid(3600)
    }

    pub const fn checked_add(self, delta_sec: i64) -> Option<Self> {
        match self.0.checked_add(delta_sec) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn checked_sub(self, other: Self) -> Option<i64> {
        self.0.checked_sub(other.0)
    }

    pub const fn abs_diff(self, other: Self) -> u64 {
        self.0.abs_diff(other.0)
    }
}

impl fmt::Display for EpochSec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Static scheduled UTC epoch second.
///
/// Deliberately non-interchangeable with [`RtEpoch`] (no `From` conversion
/// exists between the two) so real-time updates can never silently overwrite
/// scheduled times (`ECE 20 @ 10:20 +2m` regression).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SchedEpoch(i64);

impl SchedEpoch {
    pub const fn from_utc(utc_seconds: i64) -> Self {
        Self(utc_seconds)
    }

    pub const fn from_epoch(epoch: EpochSec) -> Self {
        Self(epoch.0)
    }

    pub const fn as_epoch(self) -> EpochSec {
        EpochSec(self.0)
    }

    pub const fn get(self) -> i64 {
        self.0
    }

    /// Derives an [`RtEpoch`] strictly by applying an explicit delay delta.
    pub fn apply_delay_sec(self, delay_sec: i32) -> Option<RtEpoch> {
        self.0
            .checked_add(i64::from(delay_sec))
            .map(RtEpoch::from_utc)
    }
}

impl fmt::Display for SchedEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sched:{}", self.0)
    }
}

/// Real-time observed or predicted UTC epoch second.
///
/// Deliberately distinct from [`SchedEpoch`] so RT timestamps cannot be passed
/// where scheduled timestamps are required.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RtEpoch(i64);

impl RtEpoch {
    pub const fn from_utc(utc_seconds: i64) -> Self {
        Self(utc_seconds)
    }

    pub const fn from_epoch(epoch: EpochSec) -> Self {
        Self(epoch.0)
    }

    pub const fn as_epoch(self) -> EpochSec {
        EpochSec(self.0)
    }

    pub const fn get(self) -> i64 {
        self.0
    }

    /// Computes signed delay relative to an explicit [`SchedEpoch`].
    pub const fn delay_vs(self, sched: SchedEpoch) -> Option<i64> {
        self.0.checked_sub(sched.0)
    }
}

impl fmt::Display for RtEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rt:{}", self.0)
    }
}

/// Explicit real-time status for a stop event or trip leg.
///
/// Sign convention:
/// - `Delayed(sec)`: late arrival/departure (`sec >= 0` in seconds; enforced by [`Self::delayed_sec`]).
/// - `Early(sec)`: early arrival/departure (`sec <= 0` in seconds; enforced by [`Self::early_sec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "state", content = "delta_sec", rename_all = "snake_case")]
pub enum RealtimeState {
    Scheduled,
    Delayed(i32),
    Early(i32),
    NoData,
    Cancelled,
    Added,
    Duplicated,
    Skipped,
    TrackChanged,
}

impl<'de> Deserialize<'de> for RealtimeState {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(tag = "state", content = "delta_sec", rename_all = "snake_case")]
        enum RawRealtimeState {
            Scheduled,
            Delayed(i32),
            Early(i32),
            NoData,
            Cancelled,
            Added,
            Duplicated,
            Skipped,
            TrackChanged,
        }

        match RawRealtimeState::deserialize(deserializer)? {
            RawRealtimeState::Scheduled => Ok(Self::Scheduled),
            RawRealtimeState::Delayed(d) if d >= 0 => Ok(Self::Delayed(d)),
            RawRealtimeState::Delayed(d) => Err(serde::de::Error::custom(format!(
                "RealtimeState::Delayed requires delta_sec >= 0, got {d}"
            ))),
            RawRealtimeState::Early(d) if d <= 0 => Ok(Self::Early(d)),
            RawRealtimeState::Early(d) => Err(serde::de::Error::custom(format!(
                "RealtimeState::Early requires delta_sec <= 0, got {d}"
            ))),
            RawRealtimeState::NoData => Ok(Self::NoData),
            RawRealtimeState::Cancelled => Ok(Self::Cancelled),
            RawRealtimeState::Added => Ok(Self::Added),
            RawRealtimeState::Duplicated => Ok(Self::Duplicated),
            RawRealtimeState::Skipped => Ok(Self::Skipped),
            RawRealtimeState::TrackChanged => Ok(Self::TrackChanged),
        }
    }
}

impl RealtimeState {
    /// Constructs a validated non-negative delay state.
    pub const fn delayed_sec(sec: u32) -> Option<Self> {
        if sec <= i32::MAX as u32 {
            Some(Self::Delayed(sec as i32))
        } else {
            None
        }
    }

    /// Constructs a validated non-positive early state (`sec` is negated).
    pub const fn early_sec(sec: u32) -> Option<Self> {
        if sec <= i32::MAX as u32 {
            Some(Self::Early(-(sec as i32)))
        } else {
            None
        }
    }
    /// Returns true if the trip or stop is unavailable for normal boarding.
    pub const fn is_unavailable(self) -> bool {
        matches!(self, Self::Cancelled | Self::Skipped)
    }

    /// Returns the explicit signed delay in seconds when known.
    pub const fn known_delay_sec(self) -> Option<i32> {
        match self {
            Self::Scheduled => Some(0),
            Self::Delayed(d) => Some(d),
            Self::Early(d) => Some(d),
            Self::NoData
            | Self::Cancelled
            | Self::Added
            | Self::Duplicated
            | Self::Skipped
            | Self::TrackChanged => None,
        }
    }
}

/// Classifies whether a leg carries a transit service or a footpath walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LegKind {
    Transit,
    Footpath,
}

/// Transit-only deduplication key excluding all footpaths/access walks.
///
/// Used across K-sweep profiles and static-vs-RT fallback passes so identical
/// transit sequences never duplicate due to intra-station walks or RT drift.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TransitRunKey {
    operator_uid: OperatorUid,
    journey_uid: JourneyUidV2,
    board_stop: StopId,
    alight_stop: StopId,
    sched_dep: SchedEpoch,
}

impl TransitRunKey {
    /// Constructs a transit-only dedup key. Rejects [`LegKind::Footpath`].
    pub fn try_new(
        kind: LegKind,
        operator_uid: OperatorUid,
        journey_uid: JourneyUidV2,
        board_stop: StopId,
        alight_stop: StopId,
        sched_dep: SchedEpoch,
    ) -> Result<Self> {
        if kind != LegKind::Transit {
            return Err(RtrError::FootpathNotTransitRun);
        }
        Ok(Self {
            operator_uid,
            journey_uid,
            board_stop,
            alight_stop,
            sched_dep,
        })
    }

    pub fn operator_uid(&self) -> &OperatorUid {
        &self.operator_uid
    }

    pub fn journey_uid(&self) -> &JourneyUidV2 {
        &self.journey_uid
    }

    pub fn board_stop(&self) -> &StopId {
        &self.board_stop
    }

    pub fn alight_stop(&self) -> &StopId {
        &self.alight_stop
    }

    pub fn sched_dep(&self) -> SchedEpoch {
        self.sched_dep
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::ids::{AgencyId, ClusterEpoch, ClusterId, FeedId};
    use crate::journey::JourneyUidKey;

    #[test]
    fn sched_and_rt_epochs_are_distinct_and_compute_delay() {
        let sched = SchedEpoch::from_utc(1_766_397_600);
        let rt = sched.apply_delay_sec(120).unwrap();
        assert_eq!(rt.delay_vs(sched), Some(120));
        assert_eq!(sched.as_epoch().get(), 1_766_397_600);
        assert_eq!(rt.as_epoch().get(), 1_766_397_720);
        // Verify compile-time type separation: SchedEpoch and RtEpoch have distinct TypeIds.
        assert_ne!(
            std::any::TypeId::of::<SchedEpoch>(),
            std::any::TypeId::of::<RtEpoch>()
        );
    }

    #[test]
    fn floor_hour_epoch_handles_negative_and_positive_utc() {
        assert_eq!(EpochSec::new(3599).floor_hour_epoch(), 0);
        assert_eq!(EpochSec::new(3600).floor_hour_epoch(), 1);
        assert_eq!(EpochSec::new(-1).floor_hour_epoch(), -1);
    }

    #[test]
    fn realtime_state_variants_and_helpers() {
        assert_eq!(RealtimeState::Scheduled.known_delay_sec(), Some(0));
        assert_eq!(RealtimeState::Delayed(120).known_delay_sec(), Some(120));
        assert_eq!(RealtimeState::Early(-60).known_delay_sec(), Some(-60));
        assert_eq!(RealtimeState::NoData.known_delay_sec(), None);
        assert_eq!(RealtimeState::TrackChanged.known_delay_sec(), None);
        assert_eq!(RealtimeState::Added.known_delay_sec(), None);
        assert_eq!(RealtimeState::Duplicated.known_delay_sec(), None);
        assert!(RealtimeState::Cancelled.is_unavailable());
        assert!(RealtimeState::Skipped.is_unavailable());
        assert!(!RealtimeState::Delayed(30).is_unavailable());
    }

    #[test]
    fn realtime_state_serde_validates_delay_signs() {
        let delayed = RealtimeState::Delayed(120);
        let j = serde_json::to_string(&delayed).unwrap();
        assert_eq!(j, r#"{"state":"delayed","delta_sec":120}"#);
        assert_eq!(serde_json::from_str::<RealtimeState>(&j).unwrap(), delayed);
        assert_eq!(
            serde_json::from_str::<RealtimeState>(r#"{"state":"delayed","delta_sec":0}"#).unwrap(),
            RealtimeState::Delayed(0)
        );
        assert!(
            serde_json::from_str::<RealtimeState>(r#"{"state":"delayed","delta_sec":-1}"#).is_err()
        );

        let early = RealtimeState::Early(-60);
        let je = serde_json::to_string(&early).unwrap();
        assert_eq!(je, r#"{"state":"early","delta_sec":-60}"#);
        assert_eq!(serde_json::from_str::<RealtimeState>(&je).unwrap(), early);
        assert_eq!(
            serde_json::from_str::<RealtimeState>(r#"{"state":"early","delta_sec":0}"#).unwrap(),
            RealtimeState::Early(0)
        );
        assert!(
            serde_json::from_str::<RealtimeState>(r#"{"state":"early","delta_sec":1}"#).is_err()
        );
        assert_eq!(
            serde_json::from_str::<RealtimeState>(r#"{"state":"scheduled"}"#).unwrap(),
            RealtimeState::Scheduled
        );
    }

    #[test]
    fn transit_run_key_excludes_footpaths_and_rt_drift() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let jkey = JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ECE".to_string(),
            line_token: "ECE 20".to_string(),
            origin_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("2or8").unwrap()),
            dest_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("basel").unwrap()),
            service_date: "2026-12-22".to_string(),
            disambig: String::new(),
        };
        let juid = JourneyUidV2::compute(&jkey).unwrap();
        let board = StopId::new("2or8").unwrap();
        let alight = StopId::new("basel").unwrap();
        let sched = SchedEpoch::from_utc(1_766_398_800);

        assert!(matches!(
            TransitRunKey::try_new(
                LegKind::Footpath,
                op.clone(),
                juid.clone(),
                board.clone(),
                alight.clone(),
                sched,
            ),
            Err(RtrError::FootpathNotTransitRun)
        ));

        let k1 = TransitRunKey::try_new(
            LegKind::Transit,
            op.clone(),
            juid.clone(),
            board.clone(),
            alight.clone(),
            sched,
        )
        .unwrap();
        let k2 = TransitRunKey::try_new(LegKind::Transit, op, juid, board, alight, sched).unwrap();
        assert_eq!(k1, k2);
    }
}
