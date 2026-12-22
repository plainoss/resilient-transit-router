"""Phase 3 European open-feed registry and Gate 3 readiness evaluator.

Design goals:
  - Pure stdlib + `pipeline.archiver.schema` validation (zero extra dependencies).
  - Canonical `license_tag` values validated against `SILVER_SCHEMA` (`cc_by_4`,
    `cc_by_sa_4`, `odbl_1`, `commercial_gated`) so Silver archives remain isolated
    by license obligation, paired with `upstream_license_name` for attribution.
  - Strict zero-shot holdout flags (`zero_shot_holdout=True` for CH and AT).
  - Clear user-action inventory for feeds requiring a `free_api_key` (env var names
    only; never commit API keys or secrets).
  - Explicit deferral table for IT (Trenitalia), ES (Renfe), and FlixBus pending
    commercial licenses. No scrapers are implemented for deferred sources.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

from pipeline.archiver.schema import COMMERCIAL_GATED_TAG, validate_license_tag

FeedTier = Literal["tier1_open", "tier2_verify"]
StaticFormat = Literal["GTFS", "NeTEx"]
RtFormat = Literal["GTFS-RT", "SIRI-ET", "VDV-454", "Darwin"]
AuthRequired = Literal["none", "free_api_key"]

VALID_TIERS: frozenset[str] = frozenset({"tier1_open", "tier2_verify"})
VALID_STATIC_FORMATS: frozenset[str] = frozenset({"GTFS", "NeTEx"})
VALID_RT_FORMATS: frozenset[str] = frozenset({"GTFS-RT", "SIRI-ET", "VDV-454", "Darwin"})
VALID_AUTH_MODES: frozenset[str] = frozenset({"none", "free_api_key"})
ZERO_SHOT_HOLDOUT_COUNTRIES: frozenset[str] = frozenset({"CH", "AT"})


@dataclass(frozen=True)
class Gate3Targets:
    """Acceptance thresholds for Phase 3 Gate 3 feed onboarding."""

    unresolved_trip_pct_max: float = 2.0
    obs_age_sec_p95_max: float = 180.0


GATE3_DEFAULT_TARGETS = Gate3Targets()


@dataclass(frozen=True)
class FeedEntry:
    """Declarative registry record for an EU rail / transit open feed."""

    feed_id: str
    country: str
    provider_name: str
    tier: FeedTier
    operator_uid_prefix: str
    static_format: StaticFormat
    rt_format: RtFormat
    license_tag: str
    upstream_license_name: str
    auth_required: AuthRequired
    api_key_env_vars: tuple[str, ...]
    auth_notes: str
    floor_bias_indicator: float
    zero_shot_holdout: bool
    gate3_targets: Gate3Targets
    static_url: str
    rt_url: str
    adapter_mode: str = "native_silver"
    coverage_notes: str = ""
    verify_freshness: bool = False


@dataclass(frozen=True)
class DeferredFeed:
    """Source explicitly deferred pending commercial licensing (no scrapers)."""

    feed_id: str
    country_or_scope: str
    operator_name: str
    status: Literal["deferred_commercial_license"]
    reason: str
    scraper_allowed: bool = False


@dataclass(frozen=True)
class Gate3Evaluation:
    """Dry-run evaluation result for a feed against Gate 3 thresholds."""

    feed_id: str
    country: str
    unresolved_trip_pct: float
    obs_age_sec_p95: float
    unresolved_trip_ok: bool
    obs_age_ok: bool
    passed: bool
    targets: Gate3Targets
    failure_reasons: tuple[str, ...]


# Canonical EU rail feed registry (8 Tier 1 open + 4 Tier 2 verify).
# URLs reference public upstream open-data portals only — never credentials or private buckets.
EU_FEEDS: tuple[FeedEntry, ...] = (
    # --- Tier 1: Open Feeds ---
    FeedEntry(
        feed_id="de_delfi_gtfsde",
        country="DE",
        provider_name="DELFI-RT (Mobilithek) / gtfs.de",
        tier="tier1_open",
        operator_uid_prefix="de_delfi:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_sa_4",
        upstream_license_name="CC BY-SA 4.0 (DELFI e.V. realtime-free) / CC BY 4.0 (static gtfs.de)",
        auth_required="none",
        api_key_env_vars=("MOBILITHEK_DELFI_RT_URL", "MOBILITHEK_API_KEY"),
        auth_notes=(
            "Fallback `realtime.gtfs.de/realtime-free.pb` requires no key. "
            "Optional primary Mobilithek DELFI-RT offer 858688352316981248 uses free registration."
        ),
        floor_bias_indicator=0.2,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://download.gtfs.de/germany/fv_free/latest.zip",
        rt_url="https://realtime.gtfs.de/realtime-free.pb",
        adapter_mode="native_silver",
        coverage_notes="Primary DE pre-training backbone (FV + RV feeds).",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="ch_sbb_otd",
        country="CH",
        provider_name="SBB / opentransportdata.swiss",
        tier="tier1_open",
        operator_uid_prefix="ch_sbb:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="CC BY 4.0 (opentransportdata.swiss open data terms)",
        auth_required="free_api_key",
        api_key_env_vars=("CH_OTD_API_KEY",),
        auth_notes="Requires free bearer token from opentransportdata.swiss developer portal.",
        floor_bias_indicator=0.0,
        zero_shot_holdout=True,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://opentransportdata.swiss/en/dataset/timetable-2025-gtfs2020",
        rt_url="https://api.opentransportdata.swiss/la/gtfs-rt",
        adapter_mode="native_silver",
        coverage_notes="Strict zero-shot holdout country for DE -> CH generalization audit.",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="at_oebb_vao",
        country="AT",
        provider_name="ÖBB / VAO (mobilitydata.gv.at)",
        tier="tier1_open",
        operator_uid_prefix="at_oebb:",
        static_format="GTFS",
        rt_format="VDV-454",
        license_tag="cc_by_4",
        upstream_license_name="CC BY 4.0 (Austria Open Data / mobilitydata.gv.at)",
        auth_required="free_api_key",
        api_key_env_vars=("AT_OEBB_VAO_API_KEY",),
        auth_notes="Static GTFS is open; VDV-454 / GTFS-RT subscription via free mobilitydata.gv.at account.",
        floor_bias_indicator=0.1,
        zero_shot_holdout=True,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://www.data.gv.at/",
        rt_url="https://www.mobilitydata.gv.at/",
        adapter_mode="vdv454_to_silver",
        coverage_notes="Strict zero-shot holdout country for DE -> AT generalization audit.",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="nl_ns_ovapi",
        country="NL",
        provider_name="NS / OVapi (NDOVloket)",
        tier="tier1_open",
        operator_uid_prefix="nl_ns:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="CC0 / CC BY 4.0 (NDOVloket / OVapi open transit data)",
        auth_required="none",
        api_key_env_vars=(),
        auth_notes="Public OVapi/NDOVloket GTFS and GTFS-RT feeds require no API key.",
        floor_bias_indicator=0.0,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://gtfs.ovapi.nl/",
        rt_url="https://gtfs.ovapi.nl/nl/",
        adapter_mode="native_silver",
        coverage_notes="High-frequency national rail + regional coverage; strong Venlo/Arnhem stitching.",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="no_entur_netex",
        country="NO",
        provider_name="Entur (NeTEx + SIRI-ET)",
        tier="tier1_open",
        operator_uid_prefix="no_entur:",
        static_format="NeTEx",
        rt_format="SIRI-ET",
        license_tag="cc_by_4",
        upstream_license_name="NLOD 2.0 (Norwegian Licence for Open Government Data, CC BY 4.0 compatible)",
        auth_required="none",
        api_key_env_vars=(),
        auth_notes=(
            "No key required; polite `ET-Client-Name` identification header required by Entur "
            "(use GET; HEAD may return 502). Portal: https://developer.entur.no/"
        ),
        floor_bias_indicator=0.0,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://storage.googleapis.com/marduk-production/outbound/netex/rb_norway-aggregated-netex.zip",
        rt_url="https://api.entur.io/realtime/v1/rest/et",
        adapter_mode="netex_siri_to_silver",
        coverage_notes=(
            "Reference Nordic NeTEx + SIRI-ET schema adapter feeding Silver "
            "(GTFS mirror: https://storage.googleapis.com/marduk-production/outbound/gtfs/rb_norway-aggregated-gtfs.zip)."
        ),
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="se_trafiklab_gtfs",
        country="SE",
        provider_name="Trafiklab (GTFS Sweden / GTFS-RT)",
        tier="tier1_open",
        operator_uid_prefix="se_trafiklab:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="CC BY 4.0 (Trafiklab / Samtrafiken)",
        auth_required="free_api_key",
        api_key_env_vars=("SE_TRAFIKLAB_STATIC_API_KEY", "SE_TRAFIKLAB_RT_API_KEY"),
        auth_notes="Requires free Trafiklab project API keys for GTFS Sweden 3 static and RT feeds.",
        floor_bias_indicator=0.0,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://opendata.samtrafiken.se/gtfs-sweden/sweden.zip",
        rt_url="https://opendata.samtrafiken.se/gtfs-rt-sweden/",
        adapter_mode="native_silver",
        coverage_notes="National rail and regional operators with second-resolution RT updates.",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="dk_rejseplanen_gtfs",
        country="DK",
        provider_name="Rejseplanen (GTFS / GTFS-RT)",
        tier="tier1_open",
        operator_uid_prefix="dk_rejseplanen:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="CC BY 4.0 (Rejseplanen Open Data)",
        auth_required="free_api_key",
        api_key_env_vars=("DK_REJSEPLANEN_API_KEY",),
        auth_notes="Requires free API access key from Rejseplanen Labs / open-data portal.",
        floor_bias_indicator=0.1,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://www.rejseplanen.dk/labs/",
        rt_url="https://www.rejseplanen.dk/labs/",
        adapter_mode="native_silver",
        coverage_notes="Cross-border partner for Flensburg/Padborg basin.",
        verify_freshness=False,
    ),
    FeedEntry(
        feed_id="uk_darwin_rail",
        country="UK",
        provider_name="National Rail Darwin (OpenLDBWS / Push Port)",
        tier="tier1_open",
        operator_uid_prefix="uk_darwin:",
        static_format="GTFS",
        rt_format="Darwin",
        license_tag="cc_by_4",
        upstream_license_name="Open Government Licence v3.0 / National Rail Data Portal Terms",
        auth_required="free_api_key",
        api_key_env_vars=("UK_DARWIN_TOKEN",),
        auth_notes="Requires free registration on National Rail Data Portal (NRDP) / Rail Data Marketplace.",
        floor_bias_indicator=0.3,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://raildata.org.uk/",
        rt_url="https://raildata.org.uk/",
        adapter_mode="darwin_to_silver",
        coverage_notes="Darwin XML/STOMP adapter maps directly into canonical Silver schema.",
        verify_freshness=False,
    ),
    # --- Tier 2: Verify Coverage / Freshness ---
    FeedEntry(
        feed_id="fr_sncf_open",
        country="FR",
        provider_name="SNCF (transport.data.gouv.fr / Open Data)",
        tier="tier2_verify",
        operator_uid_prefix="fr_sncf:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="Licence Ouverte / Open Licence 2.0 (Etalab)",
        auth_required="free_api_key",
        api_key_env_vars=("FR_SNCF_API_KEY",),
        auth_notes="Static GTFS open via transport.data.gouv.fr; SNCF Navitia/API RT needs free token.",
        floor_bias_indicator=0.5,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://transport.data.gouv.fr/",
        rt_url="https://api.sncf.com/v1/",
        adapter_mode="native_silver",
        coverage_notes="Verify TGV/TER RT freshness and trip_id stability before promoting to Tier 1.",
        verify_freshness=True,
    ),
    FeedEntry(
        feed_id="be_nmbs_sncb",
        country="BE",
        provider_name="NMBS / SNCB (GTFS / GTFS-RT)",
        tier="tier2_verify",
        operator_uid_prefix="be_sncb:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="NMBS/SNCB Open Data Licence (CC BY 4.0 equivalent)",
        auth_required="none",
        api_key_env_vars=(),
        auth_notes=(
            "Public Belgian Mobility Open Data endpoints (static ZIP + GTFS-RT JSON, no API key required). "
            "Portal: https://data.belgianmobility.io; mirror: https://gtfs.irail.be/nmbs/gtfs/latest.zip (https://gtfs.be/)."
        ),
        floor_bias_indicator=0.5,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://api-management-opendata-production.azure-api.net/api/gtfs/feed/nmbssncb/static",
        rt_url="https://api-management-opendata-production.azure-api.net/api/gtfs/feed/nmbssncb/rt/trip-update",
        adapter_mode="native_silver",
        coverage_notes="Verify live RT JSON freshness and Aachen/Liège cross-border trip linkage (alerts at /rt/alert).",
        verify_freshness=True,
    ),
    FeedEntry(
        feed_id="pl_pkp_gtfs",
        country="PL",
        provider_name="PKP / Kolejowy Open Data",
        tier="tier2_verify",
        operator_uid_prefix="pl_pkp:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="Open Data Poland / CC BY 4.0 (verify per regional operator)",
        auth_required="free_api_key",
        api_key_env_vars=("PL_PKP_API_KEY",),
        auth_notes="Static/RT availability varies across PKP Intercity and regional voivodeships.",
        floor_bias_indicator=0.5,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://dane.gov.pl/",
        rt_url="https://dane.gov.pl/",
        adapter_mode="native_silver",
        coverage_notes="Verify coverage/freshness for Frankfurt(Oder)/Słubice basin.",
        verify_freshness=True,
    ),
    FeedEntry(
        feed_id="cz_cd_gtfs",
        country="CZ",
        provider_name="ČD / Czech National Open Data (CIS JŘ)",
        tier="tier2_verify",
        operator_uid_prefix="cz_cd:",
        static_format="GTFS",
        rt_format="GTFS-RT",
        license_tag="cc_by_4",
        upstream_license_name="Czech Open Data Terms / CC BY 4.0 (verify per feed)",
        auth_required="none",
        api_key_env_vars=(),
        auth_notes=(
            "Public CIS JŘ static GTFS via spojenka.cz (redirects to spojenka D3S endpoint); "
            "no verified national ČD GTFS-RT URL yet (Prague PID static: https://data.pid.cz/PID_GTFS.zip)."
        ),
        floor_bias_indicator=0.5,
        zero_shot_holdout=False,
        gate3_targets=GATE3_DEFAULT_TARGETS,
        static_url="https://spojenka.d3s.mff.cuni.cz/api/data/timetable/gtfs",
        rt_url="",
        adapter_mode="native_silver",
        coverage_notes=(
            "Verify national RT coverage/freshness for Bad Schandau/Děčín basin "
            "(legacy portal https://data.gov.cz/ kept as directory reference only)."
        ),
        verify_freshness=True,
    ),
)

# Explicitly deferred sources — DO NOT implement scrapers until commercial licenses exist.
DEFERRED_FEEDS: tuple[DeferredFeed, ...] = (
    DeferredFeed(
        feed_id="it_trenitalia",
        country_or_scope="IT",
        operator_name="Trenitalia",
        status="deferred_commercial_license",
        reason=(
            "No open free live GTFS-RT feed or multi-year public delay archive. "
            "Deferred pending commercial data license; scraping is prohibited."
        ),
        scraper_allowed=False,
    ),
    DeferredFeed(
        feed_id="es_renfe",
        country_or_scope="ES",
        operator_name="Renfe (AVE / Avlo / Cercanías)",
        status="deferred_commercial_license",
        reason=(
            "No open free live GTFS-RT feed with reliable national rail delay history. "
            "Deferred pending commercial data license; scraping is prohibited."
        ),
        scraper_allowed=False,
    ),
    DeferredFeed(
        feed_id="eu_flixbus",
        country_or_scope="EU",
        operator_name="FlixBus",
        status="deferred_commercial_license",
        reason=(
            "Proprietary intercity bus network without open live GTFS-RT delay feeds. "
            "Deferred pending commercial data license; scraping is prohibited."
        ),
        scraper_allowed=False,
    ),
)


def validate_registry(
    feeds: Sequence[FeedEntry] = EU_FEEDS,
    deferred: Sequence[DeferredFeed] = DEFERRED_FEEDS,
) -> None:
    """Validate registry schema integrity, license tags, holdout rules, and hygiene."""
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    forbidden_substrings = ("/Users/", "/home/", "AKIA", "SECRET_KEY=")

    for entry in feeds:
        if not entry.feed_id or entry.feed_id in seen_ids:
            raise ValueError(f"Duplicate or empty feed_id: {entry.feed_id!r}")
        seen_ids.add(entry.feed_id)

        if not entry.operator_uid_prefix.endswith(":") or ":" in entry.operator_uid_prefix[:-1]:
            raise ValueError(
                f"operator_uid_prefix must match '<prefix>:', got {entry.operator_uid_prefix!r}"
            )
        if entry.operator_uid_prefix in seen_prefixes:
            raise ValueError(f"Duplicate operator_uid_prefix: {entry.operator_uid_prefix!r}")
        seen_prefixes.add(entry.operator_uid_prefix)

        if entry.tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier for {entry.feed_id}: {entry.tier!r}")
        if entry.static_format not in VALID_STATIC_FORMATS:
            raise ValueError(f"Invalid static_format for {entry.feed_id}: {entry.static_format!r}")
        if entry.rt_format not in VALID_RT_FORMATS:
            raise ValueError(f"Invalid rt_format for {entry.feed_id}: {entry.rt_format!r}")
        if entry.auth_required not in VALID_AUTH_MODES:
            raise ValueError(f"Invalid auth_required for {entry.feed_id}: {entry.auth_required!r}")
        if entry.auth_required == "free_api_key" and not entry.api_key_env_vars:
            raise ValueError(f"Feed {entry.feed_id} requires free_api_key but lists no env vars")

        validated_license = validate_license_tag(entry.license_tag)
        if validated_license == COMMERCIAL_GATED_TAG:
            raise ValueError(
                f"Active {entry.tier} feed {entry.feed_id!r} must not carry "
                f"license_tag={COMMERCIAL_GATED_TAG!r}; defer commercial sources instead"
            )

        if not (math.isfinite(entry.floor_bias_indicator) and 0.0 <= entry.floor_bias_indicator <= 1.0):
            raise ValueError(
                f"floor_bias_indicator out of [0, 1] for {entry.feed_id}: "
                f"{entry.floor_bias_indicator}"
            )

        expected_holdout = entry.country in ZERO_SHOT_HOLDOUT_COUNTRIES
        if entry.zero_shot_holdout != expected_holdout:
            raise ValueError(
                f"zero_shot_holdout mismatch for {entry.feed_id} ({entry.country}): "
                f"got {entry.zero_shot_holdout}, expected {expected_holdout}"
            )

        unresolved_max = entry.gate3_targets.unresolved_trip_pct_max
        if not (math.isfinite(unresolved_max) and 0.0 < unresolved_max <= 100.0):
            raise ValueError(
                f"Invalid unresolved_trip_pct_max for {entry.feed_id}: {unresolved_max!r} "
                "(must be finite in (0, 100])"
            )
        obs_age_max = entry.gate3_targets.obs_age_sec_p95_max
        if not (math.isfinite(obs_age_max) and obs_age_max > 0.0):
            raise ValueError(
                f"Invalid obs_age_sec_p95_max for {entry.feed_id}: {obs_age_max!r} "
                "(must be finite and > 0)"
            )

        for text in (
            entry.provider_name,
            entry.static_url,
            entry.rt_url,
            entry.auth_notes,
            entry.coverage_notes,
            entry.upstream_license_name,
            *entry.api_key_env_vars,
        ):
            for bad in forbidden_substrings:
                if bad in text:
                    raise ValueError(f"Forbidden token {bad!r} found in feed {entry.feed_id}")

    deferred_ids: set[str] = set()
    for df in deferred:
        if df.feed_id in seen_ids:
            raise ValueError(f"Deferred feed {df.feed_id!r} must not appear in active EU_FEEDS")
        if df.feed_id in deferred_ids:
            raise ValueError(f"Duplicate deferred feed_id: {df.feed_id!r}")
        if df.scraper_allowed:
            raise ValueError(f"Deferred feed {df.feed_id!r} must have scraper_allowed=False")
        for text in (df.feed_id, df.country_or_scope, df.operator_name, df.reason):
            for bad in forbidden_substrings:
                if bad in text:
                    raise ValueError(f"Forbidden token {bad!r} found in deferred feed {df.feed_id}")
        deferred_ids.add(df.feed_id)


def get_feed(feed_id: str) -> FeedEntry:
    """Look up a registered EU feed by `feed_id`."""
    for entry in EU_FEEDS:
        if entry.feed_id == feed_id:
            return entry
    raise KeyError(f"Unknown feed_id: {feed_id!r}")


def list_feeds(
    *,
    tier: FeedTier | None = None,
    zero_shot_holdout: bool | None = None,
    auth_required: AuthRequired | None = None,
) -> list[FeedEntry]:
    """Filter registered feeds by tier, zero-shot holdout flag, or auth mode."""
    out: list[FeedEntry] = []
    for entry in EU_FEEDS:
        if tier is not None and entry.tier != tier:
            continue
        if zero_shot_holdout is not None and entry.zero_shot_holdout != zero_shot_holdout:
            continue
        if auth_required is not None and entry.auth_required != auth_required:
            continue
        out.append(entry)
    return out


def feeds_requiring_api_keys() -> dict[str, tuple[str, ...]]:
    """Return mapping `feed_id -> required env var names` for `free_api_key` feeds."""
    return {
        entry.feed_id: entry.api_key_env_vars
        for entry in EU_FEEDS
        if entry.auth_required == "free_api_key"
    }


def evaluate_gate3_metrics(
    feed_id: str,
    *,
    unresolved_trip_pct: float,
    obs_age_sec_p95: float,
) -> Gate3Evaluation:
    """Evaluate a feed's dry-run or live metrics against Gate 3 acceptance targets.

    Strict inequalities matching Phase 3 Gate 3 spec:
      - `unresolved_trip_pct < targets.unresolved_trip_pct_max` (default `< 2.0`)
      - `obs_age_sec_p95 < targets.obs_age_sec_p95_max` (default `< 180.0`)
    """
    entry = get_feed(feed_id)
    targets = entry.gate3_targets
    unresolved_ok = 0.0 <= unresolved_trip_pct < targets.unresolved_trip_pct_max
    obs_age_ok = 0.0 <= obs_age_sec_p95 < targets.obs_age_sec_p95_max

    reasons: list[str] = []
    if not unresolved_ok:
        reasons.append(
            f"unresolved_trip_pct={unresolved_trip_pct:.2f} "
            f"(must be >=0 and < {targets.unresolved_trip_pct_max:.2f})"
        )
    if not obs_age_ok:
        reasons.append(
            f"obs_age_sec_p95={obs_age_sec_p95:.2f} "
            f"(must be >=0 and < {targets.obs_age_sec_p95_max:.2f})"
        )

    return Gate3Evaluation(
        feed_id=entry.feed_id,
        country=entry.country,
        unresolved_trip_pct=float(unresolved_trip_pct),
        obs_age_sec_p95=float(obs_age_sec_p95),
        unresolved_trip_ok=unresolved_ok,
        obs_age_ok=obs_age_ok,
        passed=unresolved_ok and obs_age_ok,
        targets=targets,
        failure_reasons=tuple(reasons),
    )


def evaluate_gate3_batch(metrics_by_feed: dict[str, tuple[float, float]]) -> dict[str, object]:
    """Evaluate a batch of `(unresolved_trip_pct, obs_age_sec_p95)` observations."""
    evals = [
        evaluate_gate3_metrics(
            feed_id,
            unresolved_trip_pct=unresolved_pct,
            obs_age_sec_p95=obs_age_p95,
        )
        for feed_id, (unresolved_pct, obs_age_p95) in sorted(metrics_by_feed.items())
    ]
    n_passed = sum(1 for e in evals if e.passed)
    return {
        "n_feeds": len(evals),
        "n_passed": n_passed,
        "all_passed": len(evals) > 0 and n_passed == len(evals),
        "results": evals,
    }


# Validate registry invariants at import time to fail fast on misconfiguration.
validate_registry()
