# Viewport & Editor E2E Suite (F16-F19) - Progressive CMake Target Guards
# Safely configures at any milestone M1..M5 without failing when M4/M5 targets are unbuilt.

set(VE_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
set(REALITY_SHADERS_DIR "${REALITY_RENDERER_ROOT}/shaders")
set(REALITY_ASSETS_DIR "${REALITY_RENDERER_ROOT}/assets")

set(_RT_VE_CTEST OFF)
if(DEFINED BUILD_TESTING)
    if(BUILD_TESTING)
        set(_RT_VE_CTEST ON)
    endif()
elseif(CMAKE_TESTING_ENABLED)
    set(_RT_VE_CTEST ON)
endif()

set(_RT_VE_CTEST_ENV
    "MESA_GL_VERSION_OVERRIDE=4.6;MESA_GLSL_VERSION_OVERRIDE=460;LIBGL_ALWAYS_SOFTWARE=1"
)

# Resolve public library target aliases (supports RealityTransformer* and reality_*)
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

# F16, F17, F18: RasterPreviewPass, DisplayPass & ViewportRenderer Contract Tests (M4+)
if(_RT_RENDERER_LIB AND _RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(viewport_renderer_test
        "${VE_CPP_DIR}/viewport_renderer_test.cpp"
    )
    target_link_libraries(viewport_renderer_test PRIVATE
        ${_RT_RENDERER_LIB}
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET RealityCompilerOptions)
        target_link_libraries(viewport_renderer_test PRIVATE RealityCompilerOptions)
    endif()
    target_compile_options(viewport_renderer_test PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /WX>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic -Werror>
    )
    set_target_properties(viewport_renderer_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(viewport_renderer_test PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
        REALITY_ASSETS_DIR="${REALITY_ASSETS_DIR}"
    )

    if(_RT_VE_CTEST)
        set(_RT_VE_RENDERER_CASES
            F16_T1_01 F16_T1_02 F16_T1_03 F16_T1_04 F16_T1_05
            F16_T2_01 F16_T2_02 F16_T2_03 F16_T2_04 F16_T2_05
            F17_T1_01 F17_T1_02 F17_T1_03 F17_T1_04 F17_T1_05
            F17_T2_01 F17_T2_02 F17_T2_03 F17_T2_04 F17_T2_05
            F18_T1_01 F18_T1_02 F18_T1_03 F18_T1_04
            F18_T2_01 F18_T2_02 F18_T2_03 F18_T2_04 F18_T2_05
        )
        foreach(_case IN LISTS _RT_VE_RENDERER_CASES)
            add_test(
                NAME "E2E.ViewportEditor.${_case}"
                COMMAND viewport_renderer_test --case "${_case}"
            )
            set_tests_properties("E2E.ViewportEditor.${_case}" PROPERTIES
                ENVIRONMENT "${_RT_VE_CTEST_ENV}"
                LABELS "e2e;viewport_editor"
                TIMEOUT 60
            )
        endforeach()
    endif()
endif()

# F19: Dear ImGui Docking Editor & Telemetry Contract Tests (M5+)
if(_RT_EDITOR_LIB AND _RT_RENDERER_LIB AND _RT_PT_LIB AND _RT_SCENE_LIB AND _RT_RHI_LIB AND _RT_CORE_LIB)
    add_executable(viewport_editor_test
        "${VE_CPP_DIR}/viewport_editor_test.cpp"
    )
    target_link_libraries(viewport_editor_test PRIVATE
        ${_RT_EDITOR_LIB}
        ${_RT_RENDERER_LIB}
        ${_RT_PT_LIB}
        ${_RT_SCENE_LIB}
        ${_RT_RHI_LIB}
        ${_RT_CORE_LIB}
        reality_e2e_gl_helpers
    )
    if(TARGET imgui)
        target_link_libraries(viewport_editor_test PRIVATE imgui)
    endif()
    if(TARGET RealityCompilerOptions)
        target_link_libraries(viewport_editor_test PRIVATE RealityCompilerOptions)
    endif()
    target_compile_options(viewport_editor_test PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /WX>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic -Werror>
    )
    set_target_properties(viewport_editor_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/e2e"
    )
    target_compile_definitions(viewport_editor_test PRIVATE
        REALITY_SHADERS_DIR="${REALITY_SHADERS_DIR}"
        REALITY_ASSETS_DIR="${REALITY_ASSETS_DIR}"
    )

    if(_RT_VE_CTEST)
        set(_RT_VE_EDITOR_CASES
            F19_T1_01 F19_T1_02 F19_T1_03 F19_T1_04 F19_T1_05
            F19_T2_01 F19_T2_02 F19_T2_03 F19_T2_05
        )
        foreach(_case IN LISTS _RT_VE_EDITOR_CASES)
            add_test(
                NAME "E2E.ViewportEditor.${_case}"
                COMMAND viewport_editor_test --case "${_case}"
            )
            set_tests_properties("E2E.ViewportEditor.${_case}" PROPERTIES
                ENVIRONMENT "${_RT_VE_CTEST_ENV}"
                LABELS "e2e;viewport_editor"
                TIMEOUT 60
            )
        endforeach()
    endif()
endif()
