cmake_minimum_required(VERSION 3.23)
project(mero_bp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MERO_BUILD_PYTHON "Build the Python extension" OFF)
option(MERO_BUILD_TESTS "Build standalone C++ tests" ON)
option(MERO_ENABLE_SANITIZERS "Enable address/undefined sanitizers" OFF)

if(NOT MERO_ENABLE_SANITIZERS AND NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT MERO_IPO_SUPPORTED LANGUAGES CXX)
  if(MERO_IPO_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  endif()
endif()

set(MERO_CORE_SOURCES
  cpp/src/graph.cpp
  cpp/src/parameters.cpp
  cpp/src/check_update.cpp
  cpp/src/variable_update.cpp
  cpp/src/memory.cpp
  cpp/src/prior_offset.cpp
  cpp/src/hard_decision.cpp
  cpp/src/workspace.cpp
  cpp/src/decoder.cpp
  cpp/src/study.cpp
  cpp/src/study_policy.cpp
)
add_library(mero_core STATIC ${MERO_CORE_SOURCES})
target_include_directories(mero_core PUBLIC cpp/include)
set_target_properties(mero_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  target_compile_options(mero_core PUBLIC /fp:strict)
  target_compile_options(mero_core PRIVATE /W4)
else()
  target_compile_options(mero_core PUBLIC -fno-fast-math -ffp-contract=off)
  target_compile_options(mero_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(MERO_ENABLE_SANITIZERS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_compile_options(mero_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(mero_core PUBLIC -fsanitize=address,undefined)
  else()
    message(FATAL_ERROR "Sanitizer preset requires a supported GCC/Clang toolchain.")
  endif()
endif()

if(MERO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()

if(MERO_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE NO_EXTRAS cpp/src/bindings.cpp)
  target_link_libraries(_core PRIVATE mero_core)
  install(TARGETS _core LIBRARY DESTINATION mero_bp RUNTIME DESTINATION mero_bp)
endif()

# Explicit opt-in for independent study shots. The regular Python module and
# the production core stay single-threaded and have no OpenMP dependency.
option(MERO_STUDY_OPENMP "Build the separate study-only batch driver" OFF)
if(MERO_BUILD_PYTHON AND MERO_STUDY_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  pybind11_add_module(_study_parallel MODULE NO_EXTRAS cpp/src/study_batch.cpp)
  target_link_libraries(_study_parallel PRIVATE mero_core OpenMP::OpenMP_CXX)
  install(TARGETS _study_parallel LIBRARY DESTINATION mero_bp RUNTIME DESTINATION mero_bp)
endif()
