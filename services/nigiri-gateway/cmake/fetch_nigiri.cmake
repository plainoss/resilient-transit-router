# Fetches and wires motis-project/nigiri at a pinned commit with ZERO LOC
# modified in nigiri itself.
#
# Workarounds handled here without patching nigiri source:
#   1. cmake/pkg.cmake uses SSH URLs (git@github.com:...) in .pkg.
#      We pass GIT_CONFIG_* environment variables (and recommend git insteadOf
#      in Docker) so pkg clones over HTTPS without rewriting .pkg.
#   2. nigiri/CMakeLists.txt has no install()/export() rules.
#      We pull it in via FetchContent/SOURCE_DIR + add_subdirectory and link
#      directly against the `nigiri` CMake target.

include(FetchContent)

set(NIGIRI_PINNED_COMMIT "6606beada78f4ab8d69c6987002aaa59da9566aa" CACHE STRING "Pinned motis-project/nigiri commit")
set(NIGIRI_SOURCE_DIR "" CACHE PATH "Optional pre-cloned motis-project/nigiri source directory (read-only)")

function(fetch_and_link_nigiri)
  if (NOT NIGIRI_SOURCE_DIR STREQUAL "")
    message(STATUS "Using existing nigiri source directory: ${NIGIRI_SOURCE_DIR}")
    set(_nigiri_src "${NIGIRI_SOURCE_DIR}")
  else ()
    message(STATUS "Fetching motis-project/nigiri @ ${NIGIRI_PINNED_COMMIT}")
    FetchContent_Declare(
      nigiri_ext
      GIT_REPOSITORY "https://github.com/motis-project/nigiri.git"
      GIT_TAG "${NIGIRI_PINNED_COMMIT}"
      GIT_SHALLOW FALSE
      SOURCE_SUBDIR "does-not-exist-disable-auto-add"
    )
    FetchContent_MakeAvailable(nigiri_ext)
    set(_nigiri_src "${nigiri_ext_SOURCE_DIR}")
  endif ()

  # Ensure nigiri's .pkg dependencies are populated over HTTPS without touching
  # any file tracked inside nigiri. Note: pkg writes into <src>/deps, so for a
  # strictly read-only pre-cloned directory, deps must already be present or
  # provided via NIGIRI_DEPS_DIR.
  set(_nigiri_deps "${_nigiri_src}/deps")
  if (NOT IS_DIRECTORY "${_nigiri_deps}")
    if (DEFINED ENV{NIGIRI_DEPS_DIR} AND IS_DIRECTORY "$ENV{NIGIRI_DEPS_DIR}")
      set(_nigiri_deps "$ENV{NIGIRI_DEPS_DIR}")
    else ()
      find_program(_pkg_bin pkg HINTS /opt/pkg)
      if (NOT _pkg_bin)
        set(_pkg_bin "${CMAKE_BINARY_DIR}/dl/pkg")
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
          set(_pkg_url "pkg-linux-arm64")
        elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
          set(_pkg_url "pkg")
        elseif (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
          set(_pkg_url "pkgosx")
        else ()
          set(_pkg_url "pkg")
        endif ()
        if (NOT EXISTS "${_pkg_bin}")
          file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/dl")
          message(STATUS "Downloading motis-project/pkg (${_pkg_url}) -> ${_pkg_bin}")
          file(DOWNLOAD
            "https://github.com/motis-project/pkg/releases/latest/download/${_pkg_url}"
            "${_pkg_bin}"
            SHOW_PROGRESS
          )
          execute_process(COMMAND chmod +x "${_pkg_bin}")
        endif ()
      endif ()

      message(STATUS "Running pkg -l over HTTPS (insteadOf git@github.com:) in ${_nigiri_src}")
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
          "GIT_CONFIG_COUNT=1"
          "GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf"
          "GIT_CONFIG_VALUE_0=git@github.com:"
          "${_pkg_bin}" -l
        WORKING_DIRECTORY "${_nigiri_src}"
        RESULT_VARIABLE _pkg_rc
      )
      if (NOT _pkg_rc EQUAL 0)
        message(FATAL_ERROR "pkg -l failed with exit code ${_pkg_rc}")
      endif ()
    endif ()
  endif ()

  # Because nigiri's CMakeLists.txt skips include(cmake/pkg.cmake) when
  # PROJECT_IS_TOP_LEVEL is FALSE, add deps/ explicitly before nigiri itself.
  # Pre-create generated output dirs required by CMake 4.x Makefiles generators.
  file(MAKE_DIRECTORY
    "${CMAKE_BINARY_DIR}/nigiri-deps/date/ianatzdb/obj"
    "${CMAKE_BINARY_DIR}/nigiri-build/generated/gtfsrt"
  )
  if (IS_DIRECTORY "${_nigiri_deps}" AND NOT TARGET cista)
    add_subdirectory("${_nigiri_deps}" "${CMAKE_BINARY_DIR}/nigiri-deps" EXCLUDE_FROM_ALL)
  endif ()

  if (NOT TARGET nigiri)
    # Build only the nigiri library targets cleanly (0 LOC modified in nigiri).
    add_subdirectory("${_nigiri_src}" "${CMAKE_BINARY_DIR}/nigiri-build" EXCLUDE_FROM_ALL)
  endif ()
endfunction()
