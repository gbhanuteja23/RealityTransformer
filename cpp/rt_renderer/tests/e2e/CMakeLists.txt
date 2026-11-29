# tests/e2e/CMakeLists.txt — Progressive E2E CMake hook (safe across M1..M5)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.20)
    project(RealityTransformerE2E LANGUAGES NONE)
    include(CTest)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

option(REALITY_E2E_STRICT "Fail CTest E2E targets if any test reports PENDING_TARGET" OFF)

# Header-only C++ helpers for Interface Contract tests
if(NOT TARGET reality_e2e_gl_helpers)
    add_library(reality_e2e_gl_helpers INTERFACE)
    target_include_directories(reality_e2e_gl_helpers INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/cpp"
    )
    target_compile_features(reality_e2e_gl_helpers INTERFACE cxx_std_17)
endif()

# Progressive suite discovery (E2E-1 .. E2E-4)
set(_RT_E2E_SUITES
    foundation
    scene_pathtracer
    viewport_editor
    pairwise_tier3
    scenarios_tier4
)

foreach(_suite IN LISTS _RT_E2E_SUITES)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/suites/${_suite}/CMakeLists.txt")
        add_subdirectory("suites/${_suite}")
    endif()
endforeach()

# CTest integration (safe whether root uses include(CTest) or enable_testing())
set(_RT_E2E_CTEST_ENABLED OFF)
if(DEFINED BUILD_TESTING)
    if(BUILD_TESTING)
        set(_RT_E2E_CTEST_ENABLED ON)
    endif()
elseif(CMAKE_TESTING_ENABLED)
    set(_RT_E2E_CTEST_ENABLED ON)
endif()

if(_RT_E2E_CTEST_ENABLED)
    set(_RT_E2E_RUNNER "${CMAKE_CURRENT_SOURCE_DIR}/run_e2e.py")
    set(_RT_E2E_MODE_FLAG "--allow-pending")
    if(REALITY_E2E_STRICT)
        set(_RT_E2E_MODE_FLAG "--strict")
    endif()

    add_test(
        NAME e2e.harness.self_test
        COMMAND "${Python3_EXECUTABLE}" "${_RT_E2E_RUNNER}" --self-test
    )
    set_tests_properties(e2e.harness.self_test PROPERTIES
        LABELS "e2e;self_test"
        TIMEOUT 60
    )

    foreach(_suite IN LISTS _RT_E2E_SUITES)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/suites/${_suite}")
            add_test(
                NAME "e2e.suite.${_suite}"
                COMMAND "${Python3_EXECUTABLE}" "${_RT_E2E_RUNNER}"
                    --suite "${_suite}"
                    --build-dir "${CMAKE_BINARY_DIR}"
                    ${_RT_E2E_MODE_FLAG}
            )
            set_tests_properties("e2e.suite.${_suite}" PROPERTIES
                LABELS "e2e;suite_${_suite}"
                TIMEOUT 1200
            )
        endif()
    endforeach()
endif()
