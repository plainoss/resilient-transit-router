# Synthetic CI Fixtures (`fixtures/synthetic/`)

Compact, committed, license-clean synthetic fixtures used by fast PR CI
(`cargo test --workspace`) without requiring gitignored `data/raw/*.zip` files.

All station IDs, trip IDs, coordinates, and times are synthetic (inspired by
real live-diff regressions documented in the v2 architecture plan).

## Contents

| Path | Purpose |
| :--- | :--- |
| `fv_free/` | Minimal long-distance (`fv_free`-style) GTFS CSV set: `ICE 22`, `ICE 40`, `ICE 11`, `ICE 41`, `ICE 25`, `ECE 20` spanning `Frankfurt(Main)Hbf` (`2or8`), `Hamburg Hbf` (`d57m`), `Stuttgart Hbf`, `München Hbf` (`11vv`), `Basel SBB`. |
| `rv_free/` | Minimal regional (`rv_free`-style) GTFS CSV set: `RE70` departing `Frankfurt(Main)Hbf` (`1ok1`, cross-feed twin of `2or8`) to `Stuttgart Hbf` and `Basel SBB`, plus `S1` subterranean `tief` platform trip. |
| `cross_feed_cliques.csv` | Co-located cross-feed parent station pairs (`2or8 <-> 1ok1`, `d57m <-> 88lx`) within `<= 150.0 m` (zero `transfers.txt` required). |
| `levels.csv` | Vertical level metadata (`oben`, `tief`, `surface`) plus explicit inter-level walking edge durations and accessibility flags. |
| `dst_transitions.csv` | DST spring-forward (23h day, `Europe/Berlin` 2026-03-29), fall-back (25h day, `Europe/Berlin` 2026-10-25), and `Europe/London` overnight `>= 24:00:00` noon-minus-12h anchoring vectors. |
| `eval_audit_synthetic.sqlite` | Compact synthetic SQLite audit DB fixture for testing `rtr-cli`'s read-only importer. |
| `gen_eval_audit_fixture.py` | Deterministic generator script for `eval_audit_synthetic.sqlite`. |

## Conventions

- All internal timestamps are UTC `EpochSec`; `TzId` is used strictly for display formatting and service-date derivation.
- GTFS `stop_times.txt` values `>= 24:00:00` anchor to **local service-day noon minus 12 hours**.
- Cross-feed cliques never assume a single feed — Stage 2 tests always ingest `fv_free/` and `rv_free/` together.
