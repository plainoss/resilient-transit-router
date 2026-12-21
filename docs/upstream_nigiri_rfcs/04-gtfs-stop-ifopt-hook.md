# RFC 04: Optional IFOPT Normalization Hook in `src/loader/gtfs/stop.cc` *(Ready to Apply)*

## Context (`nigiri @ 6606beada78f`)

Across European GTFS feeds (DE `DELFI`, CH `SBB`, AT `ÖBB`/`VAO`, NL `OVapi`,
NO `Entur`), platform IDs frequently encode IFOPT/DHID identifiers with varying
delimiters or optional quay suffixes (e.g., `de:08111:6118:0:1` vs
`de:08111:6118`). `read_stops()` in `src/loader/gtfs/stop.cc:108-185` stores
`s.id_->view()` verbatim as `new_stop->id_`.

## Proposed Change

See [`04-gtfs-stop-ifopt-hook.patch`](04-gtfs-stop-ifopt-hook.patch).

- Adds `#include <functional>` and `#include <string_view>` in `stop.h`, and
  `#include <deque>` in `stop.cc`.
- Adds an optional trailing `ifopt_normalizer_t const& = {}` parameter to
  `read_stops()` so existing callers remain 100% source-compatible with zero
  overhead when unset.
- Interns any non-empty normalized `std::string` into a function-scoped
  `std::deque<std::string> interned_ids` so `std::string_view` keys and
  `stop::id_` pointers **never invalidate on growth** and remain valid for the
  entire lifetime of `read_stops()` (including `locations.emplace`, `i18n.get`,
  `register_location`, and `get_metas`).
- Applies the same normalizer consistently to both `stop_id` and
  `parent_station` keys.
