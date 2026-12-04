cmake_minimum_required(VERSION 3.24)
project(hnsw_vector_engine VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(HVE_BUILD_TESTS "Build unit tests" ON)
option(HVE_BUILD_BENCH "Build micro-benchmarks" OFF)
set(HVE_SANITIZE "" CACHE STRING "Sanitizer to enable: address | thread | (empty)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /EHsc /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(HVE_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=${HVE_SANITIZE} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${HVE_SANITIZE})
endif()

find_package(Threads REQUIRED)
include(FetchContent)

# ---- third-party (pinned) -------------------------------------------------
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(roaring
  URL https://github.com/RoaringBitmap/CRoaring/archive/refs/tags/v4.2.1.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(ENABLE_ROARING_TESTS OFF CACHE BOOL "" FORCE)
set(ROARING_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ROARING_USE_CPM OFF CACHE BOOL "" FORCE)       # no extra downloads
FetchContent_MakeAvailable(nlohmann_json roaring)

# ---- vecore ---------------------------------------------------------------
add_library(hve_vecore
  src/vecore/distance.cpp
  src/vecore/distance_avx2.cpp
  src/vecore/cpu.cpp)
target_include_directories(hve_vecore PUBLIC include)

# Only the AVX2 file gets AVX2 code generation; the rest stays portable and the
# AVX2 path is chosen at runtime after a CPU check.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|i.86")
  target_compile_definitions(hve_vecore PRIVATE HVE_X86=1)
  if(MSVC)
    set_source_files_properties(src/vecore/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/vecore/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

# ---- hnsw -----------------------------------------------------------------
add_library(hve_hnsw src/hnsw/hnsw.cpp)
target_include_directories(hve_hnsw PUBLIC include)
target_link_libraries(hve_hnsw PUBLIC hve_vecore Threads::Threads)

# ---- storage --------------------------------------------------------------
add_library(hve_storage
  src/storage/crc32c.cpp
  src/storage/file.cpp
  src/storage/wal.cpp
  src/storage/snapshot.cpp
  src/storage/durable_hnsw.cpp)
target_include_directories(hve_storage PUBLIC include)
target_link_libraries(hve_storage PUBLIC hve_hnsw)
if(MSVC)
  target_compile_definitions(hve_storage PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# ---- textindex ------------------------------------------------------------
add_library(hve_textindex
  src/textindex/tokenizer.cpp
  src/textindex/porter.cpp
  src/textindex/inverted_index.cpp)
target_include_directories(hve_textindex PUBLIC include)
target_link_libraries(hve_textindex PUBLIC hve_vecore)

# ---- filter ---------------------------------------------------------------
add_library(hve_filter
  src/filter/filter.cpp
  src/filter/metadata_store.cpp)
target_include_directories(hve_filter PUBLIC include)
target_link_libraries(hve_filter PUBLIC hve_vecore nlohmann_json::nlohmann_json roaring roaring-headers-cpp)

# ---- tests ----------------------------------------------------------------
if(HVE_BUILD_TESTS)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(hve_tests
    tests/test_distance.cpp
    tests/test_hnsw.cpp
    tests/test_wal.cpp
    tests/test_snapshot.cpp
    tests/test_durable.cpp
    tests/test_tokenizer.cpp
    tests/test_bm25.cpp
    tests/test_filter.cpp)
  target_link_libraries(hve_tests PRIVATE hve_storage hve_textindex hve_filter GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(hve_tests DISCOVERY_TIMEOUT 60)
endif()

# ---- benchmarks -----------------------------------------------------------
if(HVE_BUILD_BENCH)
  FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  # Newer compilers warn inside <regex>; Google Benchmark's feature checks use -Werror.
  set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
  # Its regex feature check compiles but fails to run in some Windows setups;
  # every supported compiler has std::regex, so skip the check.
  set(HAVE_STD_REGEX ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(hve_bench bench/bench_main.cpp)
  target_link_libraries(hve_bench PRIVATE hve_hnsw benchmark::benchmark_main)
endif()
