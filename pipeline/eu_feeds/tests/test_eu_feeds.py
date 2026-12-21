"""Unit tests for Phase 3 EU feed registry, cross-border stitcher, and Gate 3 evaluator."""

from __future__ import annotations

from dataclasses import replace
import math

import pytest

from pipeline.archiver.schema import (
    COMMERCIAL_GATED_TAG,
    JourneyKey,
    compute_journey_uid_base,
    make_operator_uid,
    validate_license_tag,
)
from pipeline.eu_feeds.cross_border import (
    BASINS,
    CrossBorderLeg,
    ZeroShotSplit,
    assert_no_holdout_leakage,
    assign_basin,
    get_basin,
    split_zero_shot_holdout,
    stitch_cross_border_legs,
)
from pipeline.eu_feeds.registry import (
    DEFERRED_FEEDS,
    EU_FEEDS,
    Gate3Targets,
    evaluate_gate3_batch,
    evaluate_gate3_metrics,
    feeds_requiring_api_keys,
    get_feed,
    list_feeds,
    validate_registry,
)


def _jv2(prefix: str, agency: str, line: str, orig: str, dest: str, date: str = "2026-12-21") -> str:
    return compute_journey_uid_base(
        operator_uid=make_operator_uid(prefix, agency),
        service_class="EC",
        line_token=line,
        origin_cluster_id=orig,
        dest_cluster_id=dest,
        service_date=date,
    )


def test_registry_schema_integrity_and_tiers() -> None:
    validate_registry()

    tier1 = list_feeds(tier="tier1_open")
    tier2 = list_feeds(tier="tier2_verify")
    assert {e.country for e in tier1} == {"DE", "CH", "AT", "NL", "NO", "SE", "DK", "UK"}
    assert {e.country for e in tier2} == {"FR", "BE", "PL", "CZ"}
    assert len(EU_FEEDS) == 12

    # Every active feed carries a valid canonical license tag for SILVER_SCHEMA partitioning.
    for entry in EU_FEEDS:
        assert validate_license_tag(entry.license_tag) == entry.license_tag
        assert entry.gate3_targets.unresolved_trip_pct_max == 2.0
        assert entry.gate3_targets.obs_age_sec_p95_max == 180.0
        assert 0.0 <= entry.floor_bias_indicator <= 1.0

    # Specific adapter format requirements
    assert get_feed("no_entur_netex").static_format == "NeTEx"
    assert get_feed("no_entur_netex").rt_format == "SIRI-ET"
    assert get_feed("at_oebb_vao").rt_format == "VDV-454"
    assert get_feed("uk_darwin_rail").rt_format == "Darwin"
    assert get_feed("uk_darwin_rail").adapter_mode == "darwin_to_silver"

    # Zero-shot holdout strictly CH and AT
    holdout = list_feeds(zero_shot_holdout=True)
    assert {e.country for e in holdout} == {"CH", "AT"}
    for entry in list_feeds(zero_shot_holdout=False):
        assert entry.country not in {"CH", "AT"}

    # Tier 2 marked verify_freshness=True
    assert all(e.verify_freshness for e in tier2)

    # Free API key reporting never contains secret values
    key_map = feeds_requiring_api_keys()
    assert "ch_sbb_otd" in key_map
    assert "at_oebb_vao" in key_map
    assert "uk_darwin_rail" in key_map
    assert "se_trafiklab_gtfs" in key_map
    assert "dk_rejseplanen_gtfs" in key_map
    assert "nl_ns_ovapi" not in key_map
    assert "no_entur_netex" not in key_map

    # Deferred sources explicitly blocked from scraping
    deferred_ids = {d.feed_id for d in DEFERRED_FEEDS}
    assert deferred_ids == {"it_trenitalia", "es_renfe", "eu_flixbus"}
    assert all(d.status == "deferred_commercial_license" and not d.scraper_allowed for d in DEFERRED_FEEDS)


def test_cross_border_ten_basins_in_50_to_100_km_range() -> None:
    expected = {
        "basel",
        "konstanz",
        "salzburg",
        "passau",
        "venlo_arnhem",
        "aachen_liege",
        "saarbruecken_strasbourg",
        "flensburg",
        "bad_schandau_decin",
        "frankfurt_oder_slubice",
    }
    assert {b.basin_id for b in BASINS} == expected
    assert len(BASINS) == 10
    for basin in BASINS:
        assert 50.0 <= basin.radius_km <= 100.0
        assert "DE" in basin.countries
        assert len(basin.countries) >= 2
        assert assign_basin(basin.center_lat, basin.center_lon) == basin.basin_id
    assert get_basin("basel").countries == ("DE", "CH", "FR")


@pytest.mark.parametrize("dwell_min", [0.0, 8.0, 20.0])
def test_stitch_cross_border_accepts_valid_dwell(dwell_min: float) -> None:
    base_ts = 1_797_850_000
    in_uid = _jv2("de_delfi", "DB", "EC 7", "sc_de_orig", "sc_basel_sbb")
    out_uid = _jv2("ch_sbb", "SBB", "EC 7", "sc_basel_sbb", "sc_ch_dest")

    legs = [
        CrossBorderLeg(
            journey_uid=in_uid,
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="de_basel_sbb_1",
            stop_name="Basel SBB",
            lat=47.5474,
            lon=7.5896,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
            line_token="EC 7",
            raw_trip_id="raw_de_trip_alpha",
        ),
        CrossBorderLeg(
            journey_uid=out_uid,
            operator_uid="ch_sbb:SBB",
            country="CH",
            direction="outbound",
            stop_id="ch_basel_sbb_2",
            stop_name="Basel SBB",
            lat=47.5478,  # ~45m away (inside 150m clique)
            lon=7.5900,
            level_tag="surface",
            event_ts_sec=base_ts + int(dwell_min * 60),
            license_tag="cc_by_4",
            line_token="EC 7",
            raw_trip_id="raw_ch_trip_beta",
        ),
    ]

    stitched = stitch_cross_border_legs(legs)
    assert len(stitched) == 1
    s = stitched[0]
    assert s.basin_id == "basel"
    assert s.dwell_min == pytest.approx(dwell_min)
    assert s.level_tag == "surface"
    assert s.inbound_operator_uid == "de_delfi:DB"
    assert s.outbound_operator_uid == "ch_sbb:SBB"
    assert s.countries == ("DE", "CH")
    # Conservative Share-Alike propagation: cc_by_sa_4 + cc_by_4 -> cc_by_sa_4
    assert s.license_tag == "cc_by_sa_4"

    # Mutating raw_trip_id MUST NOT change stitched_uid (journey_uid v2 invariant)
    legs_renamed = [
        CrossBorderLeg(**{**legs[0].__dict__, "raw_trip_id": "completely_different_de"}),
        CrossBorderLeg(**{**legs[1].__dict__, "raw_trip_id": "completely_different_ch"}),
    ]
    stitched_renamed = stitch_cross_border_legs(legs_renamed)
    assert stitched_renamed[0].stitched_uid == s.stitched_uid


@pytest.mark.parametrize("dwell_min", [-5.0, -0.1, 20.1, 45.0])
def test_stitch_cross_border_rejects_invalid_dwell(dwell_min: float) -> None:
    base_ts = 1_797_850_000
    legs = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "RJX 63", "sc_de", "sc_salz"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="de_szg",
            stop_name="Salzburg Hbf",
            lat=47.8129,
            lon=13.0459,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        ),
        CrossBorderLeg(
            journey_uid=_jv2("at_oebb", "OEBB", "RJX 63", "sc_salz", "sc_at"),
            operator_uid="at_oebb:OEBB",
            country="AT",
            direction="outbound",
            stop_id="at_szg",
            stop_name="Salzburg Hbf",
            lat=47.8130,
            lon=13.0460,
            level_tag="surface",
            event_ts_sec=base_ts + int(round(dwell_min * 60)),
            license_tag="cc_by_4",
        ),
    ]
    assert stitch_cross_border_legs(legs) == []


def test_stitch_cross_border_enforces_operator_level_clique_and_license() -> None:
    base_ts = 1_797_850_000
    # 1. Same operator_uid rejected
    same_op = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "IC 1", "a", "b"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="s1",
            stop_name="Passau Hbf",
            lat=48.5734,
            lon=13.4508,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        ),
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "IC 1", "b", "c"),
            operator_uid="de_delfi:DB",
            country="AT",
            direction="outbound",
            stop_id="s2",
            stop_name="Passau Hbf",
            lat=48.5735,
            lon=13.4509,
            level_tag="surface",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_sa_4",
        ),
    ]
    assert stitch_cross_border_legs(same_op) == []

    # 2. Mismatched level_tag rejected (`oben` vs `tief`)
    diff_level = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "RE 1", "a", "b"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="s_oben",
            stop_name="Basel Bad Bf (oben)",
            lat=47.5674,
            lon=7.6075,
            level_tag="oben",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        ),
        CrossBorderLeg(
            journey_uid=_jv2("ch_sbb", "SBB", "S6", "b", "c"),
            operator_uid="ch_sbb:SBB",
            country="CH",
            direction="outbound",
            stop_id="s_tief",
            stop_name="Basel Bad Bf (tief)",
            lat=47.5674,
            lon=7.6075,
            level_tag="tief",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_4",
        ),
    ]
    assert stitch_cross_border_legs(diff_level) == []

    # 3. Distance > 150m rejected (different cliques)
    too_far = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "EC 173", "a", "b"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="s_near",
            stop_name="Bad Schandau",
            lat=50.9180,
            lon=14.1390,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        ),
        CrossBorderLeg(
            journey_uid=_jv2("cz_cd", "CD", "EC 173", "b", "c"),
            operator_uid="cz_cd:CD",
            country="CZ",
            direction="outbound",
            stop_id="s_far",
            stop_name="Bad Schandau Ost",
            lat=50.9205,  # ~278m north (> 150m)
            lon=14.1390,
            level_tag="surface",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_4",
        ),
    ]
    assert stitch_cross_border_legs(too_far) == []

    # 4. Mixing commercial_gated with open license raises ValueError
    mixed_lic = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "RE 19", "a", "b"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="v1",
            stop_name="Venlo",
            lat=51.3646,
            lon=6.1726,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag=COMMERCIAL_GATED_TAG,
        ),
        CrossBorderLeg(
            journey_uid=_jv2("nl_ns", "NS", "IC", "b", "c"),
            operator_uid="nl_ns:NS",
            country="NL",
            direction="outbound",
            stop_id="v2",
            stop_name="Venlo",
            lat=51.3647,
            lon=6.1727,
            level_tag="surface",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_4",
        ),
    ]
    with pytest.raises(ValueError, match="commercial_gated"):
        stitch_cross_border_legs(mixed_lic)

    # 5. Raw trip_id rejected as journey_uid
    bad_uid = [
        CrossBorderLeg(
            journey_uid="raw_trip_12345",
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="f1",
            stop_name="Flensburg",
            lat=54.7745,
            lon=9.4375,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        )
    ]
    with pytest.raises(ValueError, match="journey_uid v2"):
        stitch_cross_border_legs(bad_uid)


def test_zero_shot_holdout_splitter_isolates_ch_and_at() -> None:
    records: list[dict[str, object]] = []
    for i in range(40):
        records.append({"journey_uid": f"jv2_de_{i:04d}", "country": "DE"})
    for i in range(40):
        records.append({"journey_uid": f"jv2_ch_{i:04d}", "country": "CH"})
    for i in range(40):
        records.append({"journey_uid": f"jv2_at_{i:04d}", "country": "AT"})
    # Cross-border stitched rows touching CH / AT must NEVER enter stage0_de_pretrain
    for i in range(10):
        records.append({"stitched_uid": f"cbv1_dech_{i:04d}", "countries": ("DE", "CH")})
        records.append({"stitched_uid": f"cbv1_deat_{i:04d}", "countries": ("DE", "AT")})
    # Non-holdout cross-border row (DE-NL) stays in stage0_de_pretrain
    records.append({"stitched_uid": "cbv1_denl_0001", "countries": ("DE", "NL")})

    split = split_zero_shot_holdout(records, adapter_tune_fraction=0.25, adapter_param_budget=8_192)
    assert len(split.stage0_de_pretrain) == 41  # 40 DE + 1 DE-NL
    assert len(split.stage1_adapter_tune) > 0
    assert len(split.eval_holdout) > 0
    assert len(split.stage1_adapter_tune) + len(split.eval_holdout) == 100
    assert len(split.stage2_joint_train) == len(split.stage0_de_pretrain) + len(split.stage1_adapter_tune)

    # Confirm zero CH/AT leakage in stage0_de_pretrain
    for rec in split.stage0_de_pretrain:
        assert rec.get("country") not in {"CH", "AT"}
        countries = rec.get("countries") or ()
        assert "CH" not in countries and "AT" not in countries

    # Confirm adapter param budget >= 10_000 is rejected
    with pytest.raises(ValueError, match="<10k params"):
        split_zero_shot_holdout(records, adapter_param_budget=10_000)

    # Confirm leakage guard catches injected CH row in stage0_de_pretrain
    corrupted = ZeroShotSplit(
        stage0_de_pretrain=split.stage0_de_pretrain + ({"journey_uid": "jv2_ch_leak", "country": "CH"},),
        stage1_adapter_tune=split.stage1_adapter_tune,
        stage2_joint_train=split.stage2_joint_train,
        eval_holdout=split.eval_holdout,
        adapter_param_budget=8_192,
        holdout_countries=frozenset({"CH", "AT"}),
    )
    with pytest.raises(ValueError, match="Zero-shot leakage"):
        assert_no_holdout_leakage(corrupted)


def test_gate3_dry_run_evaluator() -> None:
    ok = evaluate_gate3_metrics("de_delfi_gtfsde", unresolved_trip_pct=1.99, obs_age_sec_p95=179.9)
    assert ok.passed is True
    assert ok.unresolved_trip_ok is True
    assert ok.obs_age_ok is True
    assert ok.failure_reasons == ()

    # Boundary equality must FAIL (strict `<`)
    eq_unresolved = evaluate_gate3_metrics("ch_sbb_otd", unresolved_trip_pct=2.0, obs_age_sec_p95=60.0)
    assert eq_unresolved.passed is False
    assert eq_unresolved.unresolved_trip_ok is False
    assert eq_unresolved.obs_age_ok is True

    eq_obs = evaluate_gate3_metrics("at_oebb_vao", unresolved_trip_pct=0.5, obs_age_sec_p95=180.0)
    assert eq_obs.passed is False
    assert eq_obs.unresolved_trip_ok is True
    assert eq_obs.obs_age_ok is False

    batch = evaluate_gate3_batch(
        {
            "de_delfi_gtfsde": (0.8, 92.0),
            "ch_sbb_otd": (0.3, 45.0),
            "fr_sncf_open": (3.4, 210.0),
        }
    )
    assert batch["n_feeds"] == 3
    assert batch["n_passed"] == 2
    assert batch["all_passed"] is False
    # Ensure schema JourneyKey import works cleanly alongside eu_feeds
    _ = JourneyKey(
        operator_uid="ch_sbb:SBB",
        service_class="IC",
        line_token="IC 1",
        origin_cluster_id="sc_surface_a",
        dest_cluster_id="sc_surface_b",
        service_date="2026-12-21",
        planned_origin_dep_sec=36000,
    )


def test_review_regressions_cross_border_matching_and_bounds() -> None:
    base_ts = 1_797_850_000

    # 1. Domestic DE -> DE rejected even across distinct operator_uids
    domestic = [
        CrossBorderLeg(
            journey_uid=_jv2("de_delfi", "DB", "RE 7", "a", "b"),
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="b1",
            stop_name="Basel Bad Bf",
            lat=47.5674,
            lon=7.6075,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        ),
        CrossBorderLeg(
            journey_uid=_jv2("de_other", "SWEG", "RE 7", "b", "c"),
            operator_uid="de_other:SWEG",
            country="DE",
            direction="outbound",
            stop_id="b2",
            stop_name="Basel Bad Bf",
            lat=47.5675,
            lon=7.6076,
            level_tag="surface",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_4",
        ),
    ]
    assert stitch_cross_border_legs(domestic) == []

    # 2. Out-of-basin country (UK inside Basel DE-CH-FR basin) rejected
    out_of_basin = [
        domestic[0],
        CrossBorderLeg(
            journey_uid=_jv2("uk_darwin", "GWR", "RE 7", "b", "c"),
            operator_uid="uk_darwin:GWR",
            country="UK",
            direction="outbound",
            stop_id="b2",
            stop_name="Basel Bad Bf",
            lat=47.5675,
            lon=7.6076,
            level_tag="surface",
            event_ts_sec=base_ts + 300,
            license_tag="cc_by_4",
        ),
    ]
    assert stitch_cross_border_legs(out_of_basin) == []

    # 3. Ranking: continuing EC 7 (+5m) beats unrelated RE 99 (+2m)
    in_ec7 = CrossBorderLeg(
        journey_uid=_jv2("de_delfi", "DB", "EC 7", "de_orig", "basel"),
        operator_uid="de_delfi:DB",
        country="DE",
        direction="inbound",
        stop_id="bs1",
        stop_name="Basel SBB",
        lat=47.5474,
        lon=7.5896,
        level_tag="surface",
        event_ts_sec=base_ts,
        license_tag="cc_by_sa_4",
        line_token="EC 7",
    )
    out_re99 = CrossBorderLeg(
        journey_uid=_jv2("ch_sbb", "SBB", "RE 99", "basel", "ch_dest1"),
        operator_uid="ch_sbb:SBB",
        country="CH",
        direction="outbound",
        stop_id="bs2",
        stop_name="Basel SBB",
        lat=47.5475,
        lon=7.5897,
        level_tag="surface",
        event_ts_sec=base_ts + 120,  # +2 min
        license_tag="cc_by_4",
        line_token="RE 99",
    )
    out_ec7 = CrossBorderLeg(
        journey_uid=_jv2("ch_sbb", "SBB", "EC 7", "basel", "ch_dest2"),
        operator_uid="ch_sbb:SBB",
        country="CH",
        direction="outbound",
        stop_id="bs3",
        stop_name="Basel SBB",
        lat=47.5476,
        lon=7.5898,
        level_tag="surface",
        event_ts_sec=base_ts + 300,  # +5 min
        license_tag="odbl_1",
        line_token="EC 7",
    )
    res = stitch_cross_border_legs([in_ec7, out_re99, out_ec7])
    assert len(res) == 1
    assert res[0].outbound_journey_uid == out_ec7.journey_uid
    assert res[0].dwell_min == pytest.approx(5.0)
    # Both Share-Alike obligations preserved (cc_by_sa_4 + odbl_1)
    assert res[0].license_tag == "cc_by_sa_4"
    assert res[0].license_tags == ("cc_by_sa_4", "odbl_1")

    # 4. Non-finite / non-positive radius & dwell bounds rejected
    for bad_r in (0.0, -5.0, float("nan"), float("inf"), 150.1):
        with pytest.raises(ValueError, match="cluster_radius_m"):
            stitch_cross_border_legs([in_ec7, out_ec7], cluster_radius_m=bad_r)
    for lo, hi in ((float("nan"), 20.0), (0.0, float("inf")), (-1.0, 20.0), (10.0, 5.0)):
        with pytest.raises(ValueError, match="Invalid dwell bounds"):
            stitch_cross_border_legs([in_ec7, out_ec7], min_dwell_min=lo, max_dwell_min=hi)

    # 5. Bare "jv2_" without hash suffix rejected
    for bad_uid in ("jv2_", "jv2_   "):
        bare = CrossBorderLeg(
            journey_uid=bad_uid,
            operator_uid="de_delfi:DB",
            country="DE",
            direction="inbound",
            stop_id="bs1",
            stop_name="Basel SBB",
            lat=47.5474,
            lon=7.5896,
            level_tag="surface",
            event_ts_sec=base_ts,
            license_tag="cc_by_sa_4",
        )
        with pytest.raises(ValueError, match="non-empty journey_uid v2"):
            stitch_cross_border_legs([bare])


def test_review_regressions_holdout_grouping_and_registry_validation() -> None:
    # Connected component grouping: CH leg + stitched crossing referencing it stay together
    records: list[dict[str, object]] = [
        {"journey_uid": "jv2_de_solo", "country": "DE", "operator_uid": "de_delfi:DB"},
        # Defense-in-depth: operator_uid prefix ch_sbb: triggers CH holdout even if country="DE"
        {"journey_uid": "jv2_ch_spoofed", "country": "DE", "operator_uid": "ch_sbb:SBB"},
        {"journey_uid": "jv2_ch_linked", "country": "CH", "operator_uid": "ch_sbb:SBB"},
        {
            "stitched_uid": "cbv1_linked_crossing",
            "countries": ("DE", "CH"),
            "inbound_journey_uid": "jv2_de_linked",
            "outbound_journey_uid": "jv2_ch_linked",
        },
        {"journey_uid": "jv2_de_linked", "country": "DE", "operator_uid": "de_delfi:DB"},
    ]
    split = split_zero_shot_holdout(records, adapter_tune_fraction=0.5)
    assert [r.get("journey_uid") for r in split.stage0_de_pretrain] == ["jv2_de_solo"]

    # Linked trio must all land in the exact same holdout bucket
    in_tune = {r.get("journey_uid") or r.get("stitched_uid") for r in split.stage1_adapter_tune}
    in_eval = {r.get("journey_uid") or r.get("stitched_uid") for r in split.eval_holdout}
    trio = {"jv2_ch_linked", "cbv1_linked_crossing", "jv2_de_linked"}
    assert (trio <= in_tune) or (trio <= in_eval)

    # Empty country metadata caught by assert_no_holdout_leakage
    no_country = ZeroShotSplit(
        stage0_de_pretrain=({"journey_uid": "jv2_mystery"},),
        stage1_adapter_tune=(),
        stage2_joint_train=(),
        eval_holdout=(),
        adapter_param_budget=8_192,
        holdout_countries=frozenset({"CH", "AT"}),
    )
    with pytest.raises(ValueError, match="Missing country metadata"):
        assert_no_holdout_leakage(no_country)

    # Cross-split linked UID overlap caught by assert_no_holdout_leakage
    uid_overlap = ZeroShotSplit(
        stage0_de_pretrain=(),
        stage1_adapter_tune=({"journey_uid": "jv2_ch_1", "country": "CH"},),
        stage2_joint_train=({"journey_uid": "jv2_ch_1", "country": "CH"},),
        eval_holdout=(
            {
                "stitched_uid": "cbv1_1",
                "countries": ("DE", "CH"),
                "outbound_journey_uid": "jv2_ch_1",
            },
        ),
        adapter_param_budget=8_192,
        holdout_countries=frozenset({"CH", "AT"}),
    )
    with pytest.raises(ValueError, match="overlaps stage1_adapter_tune"):
        assert_no_holdout_leakage(uid_overlap)

    # Non-finite / boundary adapter_tune_fraction rejected
    for bad_frac in (0.0, 1.0, -0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="adapter_tune_fraction"):
            split_zero_shot_holdout(records, adapter_tune_fraction=bad_frac)

    # Registry validation rejects commercial_gated in active tier, bad gate3 bounds, and hygiene hits
    base = EU_FEEDS[0]
    with pytest.raises(ValueError, match="commercial_gated"):
        validate_registry([replace(base, license_tag=COMMERCIAL_GATED_TAG)], DEFERRED_FEEDS)
    for bad_pct in (0.0, 100.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="unresolved_trip_pct_max"):
            validate_registry(
                [replace(base, gate3_targets=Gate3Targets(unresolved_trip_pct_max=bad_pct))],
                DEFERRED_FEEDS,
            )
    for bad_age in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="obs_age_sec_p95_max"):
            validate_registry(
                [replace(base, gate3_targets=Gate3Targets(obs_age_sec_p95_max=bad_age))],
                DEFERRED_FEEDS,
            )
    with pytest.raises(ValueError, match="Forbidden token"):
        validate_registry([replace(base, provider_name="bad /home/leak")], DEFERRED_FEEDS)
    with pytest.raises(ValueError, match="Forbidden token"):
        validate_registry([replace(base, api_key_env_vars=("AKIA_BAD",))], DEFERRED_FEEDS)
    with pytest.raises(ValueError, match="Forbidden token"):
        validate_registry(
            EU_FEEDS,
            [replace(DEFERRED_FEEDS[0], reason="leaked SECRET_KEY=xyz")],
        )
    assert math.isfinite(base.floor_bias_indicator)
