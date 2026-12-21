# `nigiri-gateway` (Phase A Standalone C++23 Sidecar)

Standalone C++23 routing sidecar pinning `motis-project/nigiri` at commit
`6606beada78f4ab8d69c6987002aaa59da9566aa` with **0 LOC modified in `nigiri`**.

## What it does
- Runs a **K=4 `transfer_time_settings` sweep** via
  `nigiri::routing::raptor_search<void, raptor_state>`:
  1. `default`
  2. `min=8m`
  3. `min=12m + 5m × 1.2`
  4. `min=15m + 10m × 1.5`
- Runs optional direct single-leg `leg_alternatives` and a static pass to
  surface canceled/partial trips skipped by RT-aware RAPTOR.
- Deduplicates candidate journeys by exact `run_enter_exit` sequence.
- Emits **`journey_uid` v2** legs (`operator_uid` namespaced, numeric `±120s`
  match tolerance, **NO `round_to_2min` inside hash**, never raw `trip_id`).
- Serves `/health`, `/route`, and `/reload` over HTTP-JSON (`:8090` default) or
  Unix domain socket (`NIGIRI_GATEWAY_SOCKET`).

## Build

### Fast local core + unit-test build (no network / no `nigiri` deps)
```bash
cmake -S services/nigiri-gateway -B build/nigiri-gateway-core \
  -DCMAKE_BUILD_TYPE=Release \
  -DNIGIRI_GATEWAY_WITH_NIGIRI=OFF \
  -DNIGIRI_GATEWAY_BUILD_TESTS=ON
cmake --build build/nigiri-gateway-core -j4
ctest --test-dir build/nigiri-gateway-core --output-on-failure
```

### Full Docker build (with pinned `motis-project/nigiri @ 6606beada78f`)
```bash
docker build -f services/nigiri-gateway/Dockerfile -t rtr/nigiri-gateway:phase-a .
```

`cmake/fetch_nigiri.cmake` handles both upstream `nigiri` quirks without
modifying a single line of `nigiri`:
1. Rewrites `git@github.com:` SSH URLs in `.pkg` to HTTPS via `GIT_CONFIG_*`
   env vars (and `git config --global insteadOf` in Docker).
2. Links the `nigiri` library target directly via `add_subdirectory` (since
   `nigiri/CMakeLists.txt` defines no `install()`/`export()` rules).

## Shadow Router Startup (`:8082` vs production `:8080`)

Do **not** modify or restart `:8080`. To stand up a shadow comparison pair:

```bash
# 1. Start nigiri-gateway on :8090
NIGIRI_GATEWAY_BIND=127.0.0.1 \
NIGIRI_GATEWAY_PORT=8090 \
NIGIRI_TIMETABLE_PATH=/path/to/tt.bin \
NIGIRI_GTFSRT_PATH=/path/to/gtfsrt.pb \
./build/nigiri-gateway/nigiri-gateway

# 2. Start shadow router on :8082 pointing at :8090
PORT=8082 \
RTR_NIGIRI_GATEWAY_URL=http://127.0.0.1:8090 \
./target/release/rtr-engine

# 3. Compare :8080 (baseline) vs :8082 (shadow) on an OD matrix
python3 scripts/compare_routing_od.py \
  --baseline http://127.0.0.1:8080 \
  --shadow http://127.0.0.1:8082 \
  --date 2026-12-21
```
