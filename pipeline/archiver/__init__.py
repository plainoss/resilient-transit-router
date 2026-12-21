"""Phase 1A: Thin Pre-nigiri R2 Archiver.

Provides lean Bronze (raw wire-frame `.pb.zst`/`.json.zst`) and Silver
(hourly delta-encoded `rt_deltas` Parquet, `zstd-3`) archiving with strict
license-prefix isolation and deterministic `journey_uid` v2 identity.
"""

from .schema import (
    LICENSE_TAGS,
    OPEN_LICENSE_TAGS,
    SILVER_SCHEMA,
    ClusterResult,
    JourneyKey,
    LineageInfo,
    SplitRole,
    build_stop_clusters,
    compute_delay_mod60_sec,
    compute_journey_uid_base,
    haversine_m,
    license_prefix,
    make_operator_uid,
    match_journey_uid_v2,
    normalize_level_tag,
    validate_license_tag,
)

__all__ = [
    "LICENSE_TAGS",
    "OPEN_LICENSE_TAGS",
    "SILVER_SCHEMA",
    "ClusterResult",
    "JourneyKey",
    "LineageInfo",
    "SplitRole",
    "build_stop_clusters",
    "compute_delay_mod60_sec",
    "compute_journey_uid_base",
    "haversine_m",
    "license_prefix",
    "make_operator_uid",
    "match_journey_uid_v2",
    "normalize_level_tag",
    "validate_license_tag",
]
