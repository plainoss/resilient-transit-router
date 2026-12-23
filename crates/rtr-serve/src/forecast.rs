//! Swappable forecast snapshot (the third inner `Arc` of the serving world).
//!
//! A [`ForecastSnapshot`] wraps any [`ForecastSource`] (champion `.rtrm` v2
//! adapters from `rtr-ml`, in-memory sources for replay/tests, or the explicit
//! [`NoForecastSource`]) with a monotonically increasing generation id. It
//! implements [`ForecastSource`] itself so it can be passed straight into
//! `rtr_routing::route_query` without any adapter.

use std::fmt;
use std::sync::Arc;

use rtr_core::{EpochSec, JourneyUidV2};
use rtr_routing::{ForecastSnapshotMeta, ForecastSource, NoForecastSource, StopEventForecast};

/// One immutable forecast generation.
pub struct ForecastSnapshot {
    /// Generation id stamped into `ReplayManifest` + audit events.
    pub generation: u64,
    /// Wall-clock second at which this snapshot was installed.
    pub loaded_at: EpochSec,
    /// Human label (`"none"`, `"champion"`, `"challenger"`, ...). Never a path.
    pub label: String,
    source: Arc<dyn ForecastSource>,
}

impl ForecastSnapshot {
    pub fn new(
        generation: u64,
        loaded_at: EpochSec,
        label: impl Into<String>,
        source: Arc<dyn ForecastSource>,
    ) -> Self {
        Self {
            generation,
            loaded_at,
            label: label.into(),
            source,
        }
    }

    /// Explicit "no forecast" snapshot (`ForecastAvailability::Missing`).
    pub fn none(generation: u64, loaded_at: EpochSec) -> Self {
        Self::new(generation, loaded_at, "none", Arc::new(NoForecastSource))
    }

    pub fn source(&self) -> &dyn ForecastSource {
        &*self.source
    }
}

impl fmt::Debug for ForecastSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForecastSnapshot")
            .field("generation", &self.generation)
            .field("loaded_at", &self.loaded_at)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl ForecastSource for ForecastSnapshot {
    fn meta(&self) -> ForecastSnapshotMeta {
        self.source.meta()
    }

    fn event_forecast(
        &self,
        journey_uid: &JourneyUidV2,
        stop_seq: u32,
    ) -> Option<&StopEventForecast> {
        self.source.event_forecast(journey_uid, stop_seq)
    }

    #[inline]
    fn trip_events(
        &self,
        journey_uid: &JourneyUidV2,
    ) -> Option<Option<&[(u32, StopEventForecast)]>> {
        self.source.trip_events(journey_uid)
    }
}
