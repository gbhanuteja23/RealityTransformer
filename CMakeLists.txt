cmake_minimum_required(VERSION 3.22)
project(RealityTransformer
    VERSION 1.0.0
    DESCRIPTION "Decoupled Hybrid C++20/Python World Model, RL & OpenGL 4.6 Path-Traced Engine"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RT_BUILD_SIM_CORE "Build headless C++20 simulation core (zero OpenGL/ImGui)" ON)
option(RT_BUILD_USD "Build zero-dependency OpenUSD (.usda) schema & state bridge library" ON)
option(RT_BUILD_TESTS "Build C++ unit, determinism, and throughput tests" ON)
option(RT_BUILD_PYTHON "Build nanobind zero-copy Python extension (_rt_core)" OFF)
option(RT_BUILD_INFERENCE "Build standalone ONNX Runtime C++ inference library" OFF)
option(RT_BUILD_RENDERER "Build OpenGL 4.6 PBR / Compute Path Tracer & ImGui Editor (Phase 4)" OFF)

if(RT_BUILD_TESTS)
    enable_testing()
endif()

if(RT_BUILD_SIM_CORE)
    add_subdirectory(cpp/rt_sim_core)
endif()

if(RT_BUILD_USD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/rt_usd/CMakeLists.txt")
    add_subdirectory(cpp/rt_usd)
endif()

if(RT_BUILD_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/rt_py/CMakeLists.txt")
    add_subdirectory(cpp/rt_py)
endif()

if(RT_BUILD_INFERENCE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/rt_inference/CMakeLists.txt")
    add_subdirectory(cpp/rt_inference)
endif()

if(RT_BUILD_RENDERER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/rt_renderer/CMakeLists.txt")
    add_subdirectory(cpp/rt_renderer)
endif()
