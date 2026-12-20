cmake_minimum_required(VERSION 3.20)

project(metal_pbr
  VERSION 1.0.0
  DESCRIPTION "C++20 and Apple Metal 3D PBR renderer with PCF shadow mapping, SAH BVH, and CPU reference rasterizer"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MPBR_BUILD_TESTS "Build GoogleTest suite" ON)
option(MPBR_ENABLE_METAL "Build native Apple Metal GPU backend on macOS" ON)

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)

set(MPBR_HAS_METAL OFF)
if(APPLE AND MPBR_ENABLE_METAL)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(MPBR_HAS_METAL ON)
endif()

set(MPBR_SOURCES
  src/mesh.cpp
  src/bvh.cpp
  src/scene.cpp
  src/png_writer.cpp
  src/cpu_rasterizer.cpp
)

if(MPBR_HAS_METAL)
  list(APPEND MPBR_SOURCES src/metal_renderer.mm)
else()
  list(APPEND MPBR_SOURCES src/metal_renderer_stub.cpp)
endif()

add_library(mpbr_core STATIC ${MPBR_SOURCES})
target_include_directories(mpbr_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(mpbr_core PUBLIC Threads::Threads ZLIB::ZLIB)

if(MPBR_HAS_METAL)
  target_compile_definitions(mpbr_core PUBLIC MPBR_HAS_METAL=1)
  target_link_libraries(mpbr_core PUBLIC
    "-framework Metal"
    "-framework Foundation"
  )
else()
  target_compile_definitions(mpbr_core PUBLIC MPBR_HAS_METAL=0)
endif()

target_compile_definitions(mpbr_core PUBLIC
  "MPBR_SHADER_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/shaders\""
)

set(MPBR_STRICT_FLAGS -Wall -Wextra -Werror -pedantic -Wshadow -Wconversion)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(mpbr_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${MPBR_STRICT_FLAGS}>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Werror -fobjc-arc>
  )
endif()

add_executable(metal_pbr src/main.cpp)
target_link_libraries(metal_pbr PRIVATE mpbr_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(metal_pbr PRIVATE ${MPBR_STRICT_FLAGS})
endif()

if(MPBR_BUILD_TESTS)
  #Reuse cached googletest if present locally; otherwise fetch via CMake FetchContent
  set(LOCAL_GTEST_CACHE "${CMAKE_CURRENT_SOURCE_DIR}/../warehouse-amr-engine/build/_deps/googletest-src")
  if(EXISTS "${LOCAL_GTEST_CACHE}/CMakeLists.txt")
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LOCAL_GTEST_CACHE}" "${CMAKE_BINARY_DIR}/_deps/googletest-build" EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
  endif()

  enable_testing()
  add_executable(mpbr_tests tests/test_renderer.cpp)
  target_link_libraries(mpbr_tests PRIVATE mpbr_core GTest::gtest_main)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(mpbr_tests PRIVATE ${MPBR_STRICT_FLAGS})
  endif()
  include(GoogleTest)
  gtest_discover_tests(mpbr_tests)
endif()
