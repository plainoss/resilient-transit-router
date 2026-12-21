cmake_minimum_required(VERSION 3.22)
project(nigiri_gateway LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NIGIRI_GATEWAY_WITH_NIGIRI "Build and link against motis-project/nigiri (pinned 6606beada78f)" ON)
option(NIGIRI_GATEWAY_BUILD_TESTS "Build core C++23 unit tests" ON)

add_library(nigiri_gateway_core INTERFACE)
target_include_directories(nigiri_gateway_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(nigiri_gateway_core INTERFACE cxx_std_23)

add_executable(nigiri-gateway
  src/main.cpp
)
target_link_libraries(nigiri-gateway PRIVATE nigiri_gateway_core)
target_compile_options(nigiri-gateway PRIVATE -Wall -Wextra -Wpedantic)

if (APPLE)
  target_link_options(nigiri-gateway PRIVATE -Wl,-no_deduplicate)
endif ()

find_package(Threads REQUIRED)
target_link_libraries(nigiri-gateway PRIVATE Threads::Threads)

if (NIGIRI_GATEWAY_WITH_NIGIRI)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/fetch_nigiri.cmake")
  fetch_and_link_nigiri()

  target_sources(nigiri-gateway PRIVATE src/nigiri_backend.cpp)
  target_compile_definitions(nigiri-gateway PRIVATE NIGIRI_GATEWAY_WITH_NIGIRI=1)
  target_link_libraries(nigiri-gateway PRIVATE nigiri ianatzdb-res)
  message(STATUS "nigiri-gateway configured WITH motis-project/nigiri (${NIGIRI_PINNED_COMMIT})")
else ()
  target_compile_definitions(nigiri-gateway PRIVATE NIGIRI_GATEWAY_WITH_NIGIRI=0)
  message(STATUS "nigiri-gateway configured WITHOUT nigiri (core/stub mode for fast local testing)")
endif ()

if (NIGIRI_GATEWAY_BUILD_TESTS)
  enable_testing()
  add_executable(nigiri-gateway-tests tests/test_core.cpp)
  target_link_libraries(nigiri-gateway-tests PRIVATE nigiri_gateway_core Threads::Threads)
  target_compile_options(nigiri-gateway-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME nigiri_gateway_core_tests COMMAND nigiri-gateway-tests)
endif ()
