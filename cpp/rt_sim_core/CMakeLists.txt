include(FetchContent)

set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CROSS_PLATFORM_DETERMINISTIC ON CACHE BOOL "" FORCE)
set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    JoltPhysics
    GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
    GIT_TAG v5.2.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR Build
)
FetchContent_MakeAvailable(JoltPhysics)

add_library(rt_sim_core STATIC
    src/jolt_backend.cpp
    src/cartpole_env.cpp
    src/rover_pusher_env.cpp
    src/hal_tejas_env.cpp
    src/vec_env_runner.cpp
)

add_library(rt::sim_core ALIAS rt_sim_core)

target_include_directories(rt_sim_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(rt_sim_core
    PUBLIC
        Jolt
)

find_package(Threads REQUIRED)
target_link_libraries(rt_sim_core PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(rt_sim_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(rt_sim_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(RT_BUILD_TESTS)
    add_executable(test_determinism tests/test_determinism.cpp)
    target_link_libraries(test_determinism PRIVATE rt_sim_core)
    add_test(NAME rt_sim_determinism COMMAND test_determinism)

    add_executable(test_regimes tests/test_regimes.cpp)
    target_link_libraries(test_regimes PRIVATE rt_sim_core)
    add_test(NAME rt_sim_regimes COMMAND test_regimes)

    add_executable(test_hal_tejas tests/test_hal_tejas.cpp)
    target_link_libraries(test_hal_tejas PRIVATE rt_sim_core)
    add_test(NAME rt_sim_hal_tejas COMMAND test_hal_tejas)

    add_executable(bench_throughput tests/bench_throughput.cpp)
    target_link_libraries(bench_throughput PRIVATE rt_sim_core)
endif()
