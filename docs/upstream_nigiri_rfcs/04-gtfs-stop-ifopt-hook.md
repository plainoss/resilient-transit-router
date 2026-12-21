# RFC 04: Optional IFOPT Normalization Hook in `src/loader/gtfs/stop.cc`

## Context (`nigiri @ 6606beada78f`)

Across European GTFS feeds (DE `DELFI`, CH `SBB`, AT `ÖBB`/`VAO`, NL `OVapi`,
NO `Entur`), platform IDs frequently encode IFOPT/DHID identifiers with varying
delimiters or optional quay suffixes (e.g., `de:08111:6118:0:1` vs
`de:08111:6118`). `read_stops()` in `src/loader/gtfs/stop.cc:108-185` stores
`s.id_->view()` verbatim as `new_stop->id_`.

## Proposed Change

See [`04-gtfs-stop-ifopt-hook.patch`](04-gtfs-stop-ifopt-hook.patch).

Adds an optional trailing `ifopt_normalizer_t const& = {}` parameter to
`read_stops()` so existing callers stay 100% source-compatible with zero overhead
when unset.

> **Lifetime Note (must fix before merging upstream):** The minimal draft patch
> illustrates the hook placement at `src/loader/gtfs/stop.cc:157`. Because
> `new_stop->id_` is a `std::string_view`, a production patch must intern any
> non-empty `normalized_id` inside a function-scoped `std::vector<std::string>`
> (or `cista::raw::generic_string` field on `struct stop`) so the view outlives
> the `utl::for_each` lambda and remains valid through `locations.emplace(...)`
> and `i18n.get(...)`. Similarly, if `parent_station` normalization is desired,
> apply the same normalizer to `s.parent_station_->trim().view()` and use the
> interned key as the `stops` map key consistently.
