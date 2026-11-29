# Scene, Assets, Camera & Path Tracer Core E2E Suite (F6-F10, F12-F15)
# Progressive CMake Target Guards — safe across M1..M5 without failing when upper targets are unbuilt.

set(SC_PT_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
set(REALITY_SHADERS_DIR "${REALITY_RENDERER_ROOT}/shaders")
set(REALITY_E2E_FIXTURES_DIR "${REALITY_RENDERER_ROOT}/tests/e2e/fixtures")

set(_RT_SC_PT_CTEST OFF)
if(DEFINED BUILD_TESTING)
    if(BUILD_TESTING)
        set(_RT_SC_PT_CTEST ON)
    endif()
elseif(CMAKE_TESTING_ENABLED)
    set(_RT_SC_PT_CTEST ON)
endif()

# Resolve M1/M2/M3 public library target names (supports RealityTransformer* and reality_* aliases)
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

set(_RT_SCENE_LIB "")
if(TARGET RealityTransformerScene)
    set(_RT_SCENE_LIB RealityTransformerScene)
elseif(TARGET reality_scene)
    set(_RT_SCENE_LIB reality_scene)
endif()

set(_RT_PT_LIB "")
if(TARGET RealityTransformerPathTracer)
    set(_RT_PT_LIB RealityTransformerPathTracer)
elseif(TARGET reality_pathtracer)
    set(_RT_PT_LIB reality_pathtracer)
endif()

# Independent M2 Guard: F6-F10 Scene, Camera, Material/Mesh, Loaders/Serializer, BuiltinScenes
if(_RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(scene_contract_test
        "${SC_PT_CPP_DIR}/scene_contract_test.cpp"
    )
    target_link_libraries(scene_contract_test PRIVATE
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(scene_contract_test PRIVATE RealityCompilerOptions)
    else()
        target_compile_definitions(scene_contract_test PRIVATE
            REALITY_ASSETS_DIR="${REALITY_RENDERER_ROOT}/assets"
        )
    endif()
    set_target_properties(scene_contract_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(scene_contract_test PRIVATE
        REALITY_E2E_FIXTURES_DIR="${REALITY_E2E_FIXTURES_DIR}"
    )

    if(_RT_SC_PT_CTEST)
        foreach(_case_id IN ITEMS
            F6_T1_01 F6_T1_02 F6_T1_03 F6_T1_04 F6_T1_05
            F6_T2_01 F6_T2_02 F6_T2_03 F6_T2_04 F6_T2_05
            F7_T1_01 F7_T1_02 F7_T1_03 F7_T1_04 F7_T1_05
            F7_T2_01 F7_T2_02 F7_T2_03 F7_T2_04 F7_T2_05
            F8_T1_01 F8_T1_02 F8_T1_03 F8_T1_04 F8_T1_05
            F8_T2_01 F8_T2_02 F8_T2_03 F8_T2_04 F8_T2_05
            F9_T1_01 F9_T1_02 F9_T1_03 F9_T1_04 F9_T1_05
            F9_T2_01 F9_T2_02 F9_T2_03 F9_T2_04 F9_T2_05
            F10_T1_01 F10_T1_02 F10_T1_03 F10_T1_05
            F10_T2_01 F10_T2_02 F10_T2_03 F10_T2_04
        )
            add_test(
                NAME "E2E.ScenePathTracer.${_case_id}"
                COMMAND scene_contract_test --case "${_case_id}"
            )
            set_tests_properties("E2E.ScenePathTracer.${_case_id}" PROPERTIES
                LABELS "e2e;suite_scene_pathtracer"
                TIMEOUT 60
            )
        endforeach()
    endif()
endif()

# Independent M3 Guard: F12-F15 BVHBuilder, PathTracer, AccumulationBuffer, ATrousDenoiser
if(_RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(pathtracer_contract_test
        "${SC_PT_CPP_DIR}/pathtracer_contract_test.cpp"
    )
    target_link_libraries(pathtracer_contract_test PRIVATE
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(pathtracer_contract_test PRIVATE RealityCompilerOptions)
    else()
        target_compile_definitions(pathtracer_contract_test PRIVATE
            REALITY_ASSETS_DIR="${REALITY_RENDERER_ROOT}/assets"
        )
    endif()
    set_target_properties(pathtracer_contract_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(pathtracer_contract_test PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
        REALITY_E2E_FIXTURES_DIR="${REALITY_E2E_FIXTURES_DIR}"
    )

    if(_RT_SC_PT_CTEST)
        foreach(_case_id IN ITEMS
            F12_T1_01 F12_T1_02 F12_T1_03 F12_T1_04 F12_T1_05
            F12_T2_01 F12_T2_02 F12_T2_03 F12_T2_04 F12_T2_05
            F13_T1_01 F13_T1_02 F13_T1_03 F13_T1_04 F13_T1_05
            F13_T2_01 F13_T2_02 F13_T2_03 F13_T2_04 F13_T2_05 F13_T2_06
            F14_T1_01 F14_T1_02 F14_T1_03 F14_T1_04 F14_T1_05
            F14_T2_01 F14_T2_02 F14_T2_03 F14_T2_04 F14_T2_05
            F15_T1_01 F15_T1_02 F15_T1_03 F15_T1_04 F15_T1_05
            F15_T2_01 F15_T2_02 F15_T2_03 F15_T2_04 F15_T2_05
        )
            add_test(
                NAME "E2E.ScenePathTracer.${_case_id}"
                COMMAND pathtracer_contract_test --case "${_case_id}"
            )
            set_tests_properties("E2E.ScenePathTracer.${_case_id}" PROPERTIES
                LABELS "e2e;suite_scene_pathtracer"
                TIMEOUT 120
            )
        endforeach()
    endif()
endif()
