# Foundation E2E Suite (F1-F5, F11) - Progressive CMake Target Guards
# Safely configures at any milestone M1..M5 without failing when upper targets are unbuilt.

set(FOUNDATION_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
set(REALITY_SHADERS_DIR "${REALITY_RENDERER_ROOT}/shaders")

set(_RT_FOUNDATION_CTEST OFF)
if(DEFINED BUILD_TESTING)
    if(BUILD_TESTING)
        set(_RT_FOUNDATION_CTEST ON)
    endif()
elseif(CMAKE_TESTING_ENABLED)
    set(_RT_FOUNDATION_CTEST ON)
endif()

# Resolve M1+ public library target names (supports RealityTransformer* and reality_* aliases)
set(_RT_CORE_LIB "")
if(TARGET RealityTransformerCore)
    set(_RT_CORE_LIB RealityTransformerCore)
elseif(TARGET reality_core)
    set(_RT_CORE_LIB reality_core)
endif()

set(_RT_RHI_LIB "")
if(TARGET RealityTransformerRHI)
    set(_RT_RHI_LIB RealityTransformerRHI)
elseif(TARGET reality_rhi)
    set(_RT_RHI_LIB reality_rhi)
endif()

set(_RT_PT_LIB "")
if(TARGET RealityTransformerPathTracer)
    set(_RT_PT_LIB RealityTransformerPathTracer)
elseif(TARGET reality_pathtracer)
    set(_RT_PT_LIB reality_pathtracer)
endif()

# F4: Core Platform C++ Interface Contract Tests (M1+)
if(_RT_CORE_LIB)
    add_executable(foundation_core_test
        "${FOUNDATION_CPP_DIR}/foundation_core_test.cpp"
    )
    target_link_libraries(foundation_core_test PRIVATE
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(foundation_core_test PRIVATE RealityCompilerOptions)
    endif()
    set_target_properties(foundation_core_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )

    if(_RT_FOUNDATION_CTEST)
        add_test(NAME E2E.Foundation.F4_T1_02 COMMAND foundation_core_test --case F4_T1_02)
        add_test(NAME E2E.Foundation.F4_T1_03 COMMAND foundation_core_test --case F4_T1_03)
        add_test(NAME E2E.Foundation.F4_T1_04 COMMAND foundation_core_test --case F4_T1_04)
        add_test(NAME E2E.Foundation.F4_T1_05 COMMAND foundation_core_test --case F4_T1_05)
        add_test(NAME E2E.Foundation.F4_T2_04 COMMAND foundation_core_test --case F4_T2_04)
    endif()
endif()

# F5: RHI Abstractions & Shader Logging C++ Interface Contract Tests (M1+)
if(_RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(foundation_rhi_test
        "${FOUNDATION_CPP_DIR}/foundation_rhi_test.cpp"
    )
    target_link_libraries(foundation_rhi_test PRIVATE
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(foundation_rhi_test PRIVATE RealityCompilerOptions)
    endif()
    set_target_properties(foundation_rhi_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(foundation_rhi_test PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
    )

    if(_RT_FOUNDATION_CTEST)
        add_test(NAME E2E.Foundation.F5_T1_01 COMMAND foundation_rhi_test --case F5_T1_01 --shaders-dir "${REALITY_SHADERS_DIR}")
        add_test(NAME E2E.Foundation.F5_T1_02 COMMAND foundation_rhi_test --case F5_T1_02)
        add_test(NAME E2E.Foundation.F5_T1_03 COMMAND foundation_rhi_test --case F5_T1_03)
        add_test(NAME E2E.Foundation.F5_T1_04 COMMAND foundation_rhi_test --case F5_T1_04)
        add_test(NAME E2E.Foundation.F5_T1_05 COMMAND foundation_rhi_test --case F5_T1_05)
        add_test(NAME E2E.Foundation.F5_T2_01 COMMAND foundation_rhi_test --case F5_T2_01)
        add_test(NAME E2E.Foundation.F5_T2_02 COMMAND foundation_rhi_test --case F5_T2_02)
        add_test(NAME E2E.Foundation.F5_T2_03 COMMAND foundation_rhi_test --case F5_T2_03)
        add_test(NAME E2E.Foundation.F5_T2_04 COMMAND foundation_rhi_test --case F5_T2_04)
        add_test(NAME E2E.Foundation.F5_T2_05 COMMAND foundation_rhi_test --case F5_T2_05)
    endif()
endif()

# F11: std430 / std140 GPU Struct Layout Verification C++ Interface Contract Tests (M3+)
if(_RT_PT_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(foundation_layout_test
        "${FOUNDATION_CPP_DIR}/foundation_layout_test.cpp"
    )
    target_link_libraries(foundation_layout_test PRIVATE
        ${_RT_PT_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(foundation_layout_test PRIVATE RealityCompilerOptions)
    endif()
    set_target_properties(foundation_layout_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(foundation_layout_test PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
    )

    if(_RT_FOUNDATION_CTEST)
        add_test(NAME E2E.Foundation.F11_T1_01 COMMAND foundation_layout_test --case F11_T1_01)
        add_test(NAME E2E.Foundation.F11_T1_02 COMMAND foundation_layout_test --case F11_T1_02)
        add_test(NAME E2E.Foundation.F11_T1_03 COMMAND foundation_layout_test --case F11_T1_03)
        add_test(NAME E2E.Foundation.F11_T1_04 COMMAND foundation_layout_test --case F11_T1_04)
        add_test(NAME E2E.Foundation.F11_T1_05 COMMAND foundation_layout_test --case F11_T1_05)
        add_test(NAME E2E.Foundation.F11_T2_01 COMMAND foundation_layout_test --case F11_T2_01)
        add_test(NAME E2E.Foundation.F11_T2_02 COMMAND foundation_layout_test --case F11_T2_02)
        add_test(NAME E2E.Foundation.F11_T2_03 COMMAND foundation_layout_test --case F11_T2_03)
        add_test(NAME E2E.Foundation.F11_T2_04 COMMAND foundation_layout_test --case F11_T2_04)
        add_test(NAME E2E.Foundation.F11_T2_05 COMMAND foundation_layout_test --case F11_T2_05)
    endif()
endif()
