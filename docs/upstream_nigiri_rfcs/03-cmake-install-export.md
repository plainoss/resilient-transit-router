# RFC 03: Add CMake `install()`/`export()` and `nigiriConfig.cmake`

## Context (`nigiri @ 6606beada78f`)

`CMakeLists.txt` defines the `nigiri` and `gtfsrt` library targets (lines 30–33,
89–119) but currently has no `install()` or `export()` rules and no
`nigiriConfig.cmake.in`. Downstream C++ services must either vendor `nigiri` via
`add_subdirectory()` or manually wire include paths and transitive links.

## Proposed Change

See [`03-cmake-install-export.patch`](03-cmake-install-export.patch).

1. Uses `GNUInstallDirs` and `CMakePackageConfigHelpers`.
2. Installs `nigiri` and `gtfsrt` targets, `include/`, and generated
   `gtfsrt/*.h` headers.
3. Exports `nigiri::` targets via `nigiriTargets.cmake` and configures
   `nigiriConfig.cmake` from `cmake/nigiriConfig.cmake.in`.

## Follow-Up Note for Upstream

Upstream `cmake/pkg.cmake` fetches several transitive `PUBLIC` dependencies
(`cista`, `ctx`, `geo`, `utl`, `fmt`, `date`, `miniz`, `date-tz`, `wyhash`,
`unordered_dense`, `oh`, `opentelemetry_api`, `pugixml`, `boost-json`, `sol2`,
`libluajit`). Before merging upstream, decide whether those targets should also
be exported in `nigiriTargets` or declared via `find_dependency(...)` inside
`nigiriConfig.cmake.in` when building against system packages.
