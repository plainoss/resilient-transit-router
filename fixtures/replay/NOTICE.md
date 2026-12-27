# Third-Party Open Transit Replay Fixtures (`fixtures/replay/`)

All recorded realtime slices in this directory were extracted exclusively from
open-licensed feeds using `scripts/slice_replay_pack.py` with strict license
scrubbing enforced by `crates/rtr-archive/tests/license_guard.rs`.

**Zero commercial-gated or DB OpenBoards payloads are present in this directory.**

## Attributions

1. **`cc_by_4/siri_hasaname/` — CC BY 4.0**
   - Source: DELFI / `siri_hasaname` open SIRI-ET realtime feed.
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0).
   - Modifications: Corridor-sliced to `<= 60` `EstimatedVehicleJourney` records per frame and compressed with Zstandard.

2. **`cc_by_sa_4/gtfs_de_rt/` — CC BY-SA 4.0**
   - Source: `https://realtime.gtfs.de/realtime-free.pb` (`gtfs.de`).
   - License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
   - Modifications: Corridor-sliced to `<= 80` `FeedEntity` records per frame, deterministically sorted by entity ID, and compressed with Zstandard.
