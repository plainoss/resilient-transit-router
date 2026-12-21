# Phase 4: Multimodal Isolation Plan (Metro / Regional / Bus Workers)

This document specifies how **Resilient Transit Router** expands beyond
long-distance and mainline EU rail (Phase 3) into high-frequency urban and
regional transit **without** destabilizing or coupling the Tier-1 rail backbone.

## 1. Isolation Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    Tier-1 Mainline Rail Backbone                        │
│   (DE DELFI/gtfs.de + Phase 3 EU Tier 1 open feeds, strict .rtrm)       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                    Hub Interchange Contract ONLY:
                        (PMF, p_cancel, L_k)
               scoped by (stop_cluster_id <= 150m, level_tag)
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│ Tier-2 Worker │       │ Tier-2 Worker │       │ Tier-2 Worker │
│ Metro / S-Bahn│       │ Tram / Bus    │       │ Regional Feed │
│ L2_d64 /      │       │ Headway Dist. │       │ L3_d128 /     │
│ L3_d128       │       │ (arrival PMF) │       │ Headway Model │
└───────────────┘       └───────────────┘       └───────────────┘
```

### Hard Isolation Invariants

1. **Separate worker processes & failure domains:** Each Tier-2 metro/regional
   worker runs as an independent process/service with its own feed ingest loop,
   checkpoint schedule, and latency SLO. A stalled municipal GTFS-RT feed never
   blocks mainline rail routing or inference.
2. **Minimal hub interface — `(PMF, p_cancel, L_k)` only:** Workers exchange
   strictly the discrete arrival/departure delay probability mass function
   (`PMF`), cancellation probability (`p_cancel`), and vertical interchange level /
   walk-buffer metadata (`L_k`, mapped to `level_tag` ∈ `{oben, tief, surface}`
   within `clique <= 150m` `stop_clusters`). No raw `trip_id`s, hidden-state
   embeddings, or operator-internal payloads cross the worker boundary.
3. **Shared `.rtrm` bundle container:** Tier-2 workers package weights using the
   exact `.rtrm` release bundle layout defined in
   [`RELEASE_BUNDLE_LAYOUT.md`](RELEASE_BUNDLE_LAYOUT.md), carrying per-worker
   `BUNDLE_MANIFEST.json`, SHA-256 checksums, upstream attribution, and strict
   license isolation.
4. **Independent model families matched to transit physics:**
   - **High-frequency metro / S-Bahn / light rail (headway ≤ 10 min):** Use
     compact headway-distribution models (modeling waiting-time + disruption
     tail risk directly) or lightweight **`L2_d64`** sequence workers.
   - **Regional rail / dense commuter corridors (timetable-anchored):** Use
     isolated **`L3_d128`** workers trained strictly on regional Silver partitions
     with namespaced `operator_uid` and `journey_uid` v2.
   - **No gradient coupling** with Tier-1 mainline weights during Phase 4
     onboarding; cross-mode hub coupling happens exclusively at routing time via
     the `(PMF, p_cancel, L_k)` contract.

## 2. License & Partition Hygiene

- Every Tier-2 worker writes Silver archives partitioned by `license=<tag>`
  (`cc_by_4`, `cc_by_sa_4`, `odbl_1`, or isolated `commercial_gated`).
- `commercial_gated` payloads are NEVER mixed into open-weight `.rtrm` bundles.
- Share-Alike feeds (`cc_by_sa_4`, `odbl_1`) remain tracked in
  `BUNDLE_MANIFEST.json` and `ATTRIBUTION.md`.

## 3. Explicitly Deferred Sources (Commercial License Required)

The following high-demand networks are **explicitly deferred** from both Phase 3
and Phase 4 until formal commercial data licenses are secured. **No scrapers are
built or permitted.**

| Scope | Operator | Status | Rationale |
|---|---|---|---|
| **IT** | Trenitalia | `deferred_commercial_license` | No open free live GTFS-RT feed or multi-year public delay archive |
| **ES** | Renfe (AVE / Avlo / Cercanías) | `deferred_commercial_license` | No open free live GTFS-RT feed with reliable national delay history |
| **EU** | FlixBus | `deferred_commercial_license` | Proprietary intercity bus network without open live GTFS-RT delay feeds |

## 4. Phase 4 Exit Criteria (Per Worker)

1. Hub contract conformance test verifying only `(PMF, p_cancel, L_k)` fields
   cross the worker boundary (PMF sums to 1.0 ± 1e-6, `0 <= p_cancel <= 1`).
2. `clique <= 150m` and `level_tag` matching validated at every interchange hub
   (never chaining `oben` with `tief` platforms).
3. Zero regression on Tier-1 mainline rail Gate 2 / Gate 3 latency and accuracy
   when a Tier-2 worker is delayed, restarted, or offline (graceful fallback to
   static timetable + conservative headway buffer).
4. Validated `.rtrm` bundle passes dry-run manifest & license allow/deny checks.
