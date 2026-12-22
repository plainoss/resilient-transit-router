//! `ReplayManifest` stamping (all 6 determinism inputs, SHA-256).

use rtr_core::{EpochSec, ReplayManifest};
use serde::Serialize;

use crate::error::ApiError;
use crate::state::AppState;
use crate::world::{Generations, WorldSnapshot};

/// Response header carrying the manifest stamp.
pub const REPLAY_MANIFEST_HEADER: &str = "x-rtr-replay-manifest";

/// Manifest inputs + stamp + the generation ids of the snapshot used.
#[derive(Debug, Clone, Serialize)]
pub struct StampedManifest {
    /// SHA-256 over the canonical 6-input encoding
    /// ([`ReplayManifest::stamp_sha256`]); also sent in the header.
    pub stamp_sha256: String,
    pub inputs: ReplayManifest,
    pub generations: Generations,
}

/// Builds the manifest for a request evaluated on `snapshot` at `now`.
///
/// 1. `feed_content_hashes`: static feeds (`static:<id>`) + RT payloads
///    (`rt:<feed>`) *of this exact snapshot*;
/// 2. `rtrm_bundle_hash`: forecast bundle SHA-256 or `"none"`;
/// 3. `wall_clock_now`;
/// 4. `calib_wal_offset`: live offset from [`crate::World::calib_wal_offset`];
/// 5. `static_config_hashes` (`--data-dir`);
/// 6. RNG algo/seed/trials + ISA/thread mode.
pub fn stamp(
    state: &AppState,
    snapshot: &WorldSnapshot,
    now: EpochSec,
    rng_stamp: String,
) -> Result<StampedManifest, ApiError> {
    let mut feed_content_hashes: Vec<(String, String)> = snapshot
        .timetable
        .feeds()
        .iter()
        .map(|f| (format!("static:{}", f.id), f.content_sha256.clone()))
        .collect();
    feed_content_hashes.extend(
        snapshot
            .overlay
            .feed_meta
            .iter()
            .map(|m| (format!("rt:{}", m.feed_id), m.payload_sha256.clone())),
    );
    let rtrm_bundle_hash = snapshot
        .forecast
        .source()
        .meta()
        .bundle_sha256
        .unwrap_or_else(|| "none".to_string());
    let inputs = ReplayManifest {
        feed_content_hashes,
        rtrm_bundle_hash,
        wall_clock_now: now,
        calib_wal_offset: state.world.calib_wal_offset(),
        static_config_hashes: state.config.static_config_hashes.clone(),
        rng_algo_and_seed: rng_stamp,
        isa_thread_mode: format!(
            "{}-{}/routing_threads={}",
            std::env::consts::ARCH,
            std::env::consts::OS,
            state.pool.num_threads()
        ),
    };
    let stamp_sha256 = inputs
        .stamp_sha256()
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    Ok(StampedManifest {
        stamp_sha256,
        inputs,
        generations: snapshot.generations,
    })
}
