# Tier 3 Pairwise E2E Suite (P01..P25 across F1..F19)
# Progressive CMake target guards allow M1-M3 tests to build and run live while
# M4/M5-dependent targets remain cleanly guarded until landed.

set(PW_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
set(REALITY_SHADERS_DIR "${REALITY_RENDERER_ROOT}/shaders")
set(REALITY_ASSETS_DIR "${REALITY_RENDERER_ROOT}/assets")

set(_RT_PW_CTEST OFF)
if(DEFINED BUILD_TESTING)
    if(BUILD_TESTING)
        set(_RT_PW_CTEST ON)
    endif()
elseif(CMAKE_TESTING_ENABLED)
    set(_RT_PW_CTEST ON)
endif()

# Resolve public engine library target aliases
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

set(_RT_RENDERER_LIB "")
if(TARGET RealityTransformerRenderer)
    set(_RT_RENDERER_LIB RealityTransformerRenderer)
elseif(TARGET reality_renderer)
    set(_RT_RENDERER_LIB reality_renderer)
endif()

set(_RT_EDITOR_LIB "")
if(TARGET RealityTransformerEditor)
    set(_RT_EDITOR_LIB RealityTransformerEditor)
elseif(TARGET reality_editor)
    set(_RT_EDITOR_LIB reality_editor)
endif()

function(_rt_pw_configure_exe target_name)
    if(TARGET RealityCompilerOptions)
        target_link_libraries(${target_name} PRIVATE RealityCompilerOptions)
    else()
        target_compile_definitions(${target_name} PRIVATE
            REALITY_SOURCE_DIR="${REALITY_RENDERER_ROOT}"
            REALITY_ASSETS_DIR="${REALITY_ASSETS_DIR}"
        )
    endif()
    target_compile_definitions(${target_name} PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /WX)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
endfunction()

function(_rt_pw_register_ctest case_id target_name)
    if(_RT_PW_CTEST)
        add_test(
            NAME "E2E.PairwiseTier3.${case_id}"
            COMMAND ${target_name} --case ${case_id}
        )
        set_tests_properties("E2E.PairwiseTier3.${case_id}" PROPERTIES
            LABELS "e2e;pairwise_tier3"
            ENVIRONMENT "MESA_GL_VERSION_OVERRIDE=4.6;MESA_GLSL_VERSION_OVERRIDE=460;LIBGL_ALWAYS_SOFTWARE=1"
        )
    endif()
endfunction()

# M1 + M2 Pairwise Tests: P04, P05, P07, P08, P09, P10, P12
if(_RT_CORE_LIB AND _RT_RHI_LIB AND _RT_SCENE_LIB)
    add_executable(pairwise_m12_test
        "${PW_CPP_DIR}/pairwise_m12_test.cpp"
    )
    target_link_libraries(pairwise_m12_test PRIVATE
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    _rt_pw_configure_exe(pairwise_m12_test)

    foreach(_cid IN ITEMS P04 P05 P07 P08 P09 P10 P12)
        _rt_pw_register_ctest(${_cid} pairwise_m12_test)
    endforeach()
endif()

# M3 PathTracer Pairwise Tests: P06, P11, P13, P14, P15, P16, P17, P18
if(_RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(pairwise_m3_test
        "${PW_CPP_DIR}/pairwise_m3_test.cpp"
    )
    target_link_libraries(pairwise_m3_test PRIVATE
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    _rt_pw_configure_exe(pairwise_m3_test)

    foreach(_cid IN ITEMS P06 P11 P13 P14 P15 P16 P17 P18)
        _rt_pw_register_ctest(${_cid} pairwise_m3_test)
    endforeach()
endif()

# M4 Renderer Pairwise Tests: P19, P20, P21, P22, P23
if(_RT_RENDERER_LIB AND _RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(pairwise_m4_test
        "${PW_CPP_DIR}/pairwise_m4_test.cpp"
    )
    target_link_libraries(pairwise_m4_test PRIVATE
        ${_RT_RENDERER_LIB}
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    _rt_pw_configure_exe(pairwise_m4_test)

    foreach(_cid IN ITEMS P19 P20 P21 P22 P23)
        _rt_pw_register_ctest(${_cid} pairwise_m4_test)
    endforeach()
endif()

# M5 Editor Pairwise Tests: P24, P25
if(_RT_EDITOR_LIB AND _RT_RENDERER_LIB AND _RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(pairwise_m5_test
        "${PW_CPP_DIR}/pairwise_m5_test.cpp"
    )
    target_link_libraries(pairwise_m5_test PRIVATE
        ${_RT_EDITOR_LIB}
        ${_RT_RENDERER_LIB}
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET imgui)
        target_link_libraries(pairwise_m5_test PRIVATE imgui)
    endif()
    _rt_pw_configure_exe(pairwise_m5_test)

    foreach(_cid IN ITEMS P24 P25)
        _rt_pw_register_ctest(${_cid} pairwise_m5_test)
    endforeach()
endif()
