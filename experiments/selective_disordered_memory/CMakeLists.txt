cmake_minimum_required(VERSION 3.22)
project(mero_selective_memory LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(MERO_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp")
pybind11_add_module(_selective_memory MODULE NO_EXTRAS native.cpp
    "${MERO_CPP}/src/check_update.cpp"
    "${MERO_CPP}/src/graph.cpp"
    "${MERO_CPP}/src/hard_decision.cpp")
target_include_directories(_selective_memory PRIVATE "${MERO_CPP}/include")
if(MSVC)
    target_compile_options(_selective_memory PRIVATE /W4 /fp:strict)
else()
    target_compile_options(_selective_memory PRIVATE
        -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
endif()
