# RFC 03: Add CMake `install()`/`export()` and `nigiriConfig.cmake` *(Design RFC)*

## Status

**Design RFC — Configure-Time Blocker Requiring Upstream Coordination.**

## Context (`nigiri @ 6606beada78f`)

`CMakeLists.txt` defines the `nigiri` and `gtfsrt` library targets (lines 30–33,
89–119) but currently has no `install()` or `export()` rules and no
`nigiriConfig.cmake.in`. Downstream C++ services must either vendor `nigiri` via
`add_subdirectory()` or manually wire include paths and transitive links.

## Configure-Time Blocker (Transitive `PUBLIC` `.pkg` Export Set)

> **Blocker:** `cmake/pkg.cmake` fetches and links numerous transitive `PUBLIC`
> dependencies (`cista`, `ctx`, `geo`, `utl`, `fmt`, `date`, `miniz`, `date-tz`,
> `wyhash`, `unordered_dense`, `oh`, `opentelemetry_api`, `pugixml`,
> `boost-json`, `sol2`, `libluajit`). CMake will reject
> `install(EXPORT nigiriTargets ...)` at **configure time** with
> `target "nigiri" links to target "..." which is not in any export set` until
> upstream chooses one of:
>
> 1. Add the vendored `.pkg` targets to the `nigiriTargets` export set, **or**
> 2. Mark internal headers `PRIVATE` / replace vendored `PUBLIC` links with
>    `find_dependency(...)` calls in `cmake/nigiriConfig.cmake.in`.

## Proposed Change

See [`03-cmake-install-export.patch`](03-cmake-install-export.patch).

1. Uses `GNUInstallDirs` and `CMakePackageConfigHelpers`.
2. Installs `nigiri` and `gtfsrt` targets, `include/`, and generated
   `gtfsrt/*.h` headers.
3. Exports `nigiri::` targets via `nigiriTargets.cmake` and configures
   `nigiriConfig.cmake` from `cmake/nigiriConfig.cmake.in`.
