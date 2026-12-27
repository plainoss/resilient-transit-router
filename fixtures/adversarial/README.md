# German Rail Adversarial Micro-Corpus (`fixtures/adversarial/`)

**License:** MIT — 100% authored from scratch. Zero live DB OpenBoards payloads,
zero proprietary tables, zero real `journeyId` UUIDs (all synthetic IDs use the
`synthetic-*` prefix).

Covers all 12 production regression scenarios (`S01`–`S12`) documented in
`neon_testing_infra_and_dataset_plan.md`:
- `S01`: Early-RT non-negative `pmf15` trap (`NJ 420 -13m`, `ICE 49 -3m`)
- `S02`: Midnight rollover & overnight carryover (`24:xx–33:xx`, `calendar_dates.txt`)
- `S03`: DST 23h spring-forward (`2026-03-29`) & 25h fall-back (`2026-10-25`)
- `S04`: Coupled Nightjets (`NJ 490` / `NJ 40420`), border truncation & dep-vs-arr track shunt
- `S05`: Truncation & winner ordering (`limit=40`)
- `S06`: Decoy itinerary (`IC 87` vs `MEX 14`) & `sameMinFbDom`
- `S07`: Already-missed live transfer & fallback reachability (`ICE 9591 +31m`)
- `S08`: Platform rules, IFOPT stripping & `/api/trip` dwell drift
- `S09`: Train classification, foreign prefixes (`THY`/`THA`/`ECM`/`FLX`/`REG 75`) & `db_id != uic`
- `S10`: 20-train cancellation recall benchmark (`>= 95%` gate) & partial cancellations
- `S11`: ML forecast anchoring, far-tier & causal WAL settlement
- `S12`: What-if simulation, hub walk override (`7m->9m`) & `arrive-by` pagination
