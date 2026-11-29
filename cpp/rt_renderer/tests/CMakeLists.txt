add_executable(reality_unit_tests
    unit/test_main.cpp
    unit/test_logger.cpp
    unit/test_timer_events_input.cpp
    unit/test_shader_preprocessor.cpp
)
target_include_directories(reality_unit_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_link_libraries(reality_unit_tests PRIVATE
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M1_UnitTests COMMAND reality_unit_tests)
set_tests_properties(M1_UnitTests PROPERTIES LABELS "unit")

add_executable(reality_rhi_runtime_tests
    unit/test_main.cpp
    unit/test_gl_context.cpp
    unit/test_core_lifecycle.cpp
    unit/test_shader_error_logging.cpp
    unit/test_rhi_dsa_roundtrip.cpp
    unit/test_rhi_validation.cpp
)
target_include_directories(reality_rhi_runtime_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_link_libraries(reality_rhi_runtime_tests PRIVATE
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M1_RHIRuntimeTests COMMAND reality_rhi_runtime_tests)
set_tests_properties(M1_RHIRuntimeTests PROPERTIES
    LABELS "gl_runtime"
    ENVIRONMENT "MESA_GL_VERSION_OVERRIDE=4.6;MESA_GLSL_VERSION_OVERRIDE=460"
)

add_executable(reality_scene_tests
    unit/test_main.cpp
    unit/test_scene_transform_camera.cpp
    unit/test_scene_material_mesh.cpp
    unit/test_scene_modelloader.cpp
    unit/test_scene_serializer_builtins.cpp
)
target_include_directories(reality_scene_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_link_libraries(reality_scene_tests PRIVATE
    RealityTransformerScene
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M2_SceneTests COMMAND reality_scene_tests)
set_tests_properties(M2_SceneTests PROPERTIES LABELS "unit;scene")

add_executable(reality_scene_gl_tests
    unit/test_main.cpp
    unit/test_scene_gl_upload.cpp
)
target_include_directories(reality_scene_gl_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_link_libraries(reality_scene_gl_tests PRIVATE
    RealityTransformerScene
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M2_SceneGLTests COMMAND reality_scene_gl_tests)
set_tests_properties(M2_SceneGLTests PROPERTIES
    LABELS "gl_runtime;scene"
    ENVIRONMENT "MESA_GL_VERSION_OVERRIDE=4.6;MESA_GLSL_VERSION_OVERRIDE=460"
)

add_executable(reality_pathtracer_tests
    unit/test_main.cpp
    unit/test_pathtracer_bvh.cpp
)
target_include_directories(reality_pathtracer_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_link_libraries(reality_pathtracer_tests PRIVATE
    RealityTransformerPathTracer
    RealityTransformerScene
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M3_PathTracerTests COMMAND reality_pathtracer_tests)
set_tests_properties(M3_PathTracerTests PROPERTIES LABELS "unit;pathtracer")

add_executable(reality_pathtracer_gl_tests
    unit/test_main.cpp
    unit/test_pathtracer_gl.cpp
)
target_include_directories(reality_pathtracer_gl_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit"
)
target_compile_definitions(reality_pathtracer_gl_tests PRIVATE
    REALITY_SHADERS_DIR="${REALITY_RENDERER_ROOT}/shaders"
)
target_link_libraries(reality_pathtracer_gl_tests PRIVATE
    RealityTransformerPathTracer
    RealityTransformerScene
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

add_test(NAME M3_PathTracerGLTests COMMAND reality_pathtracer_gl_tests)
set_tests_properties(M3_PathTracerGLTests PROPERTIES
    LABELS "gl_runtime;pathtracer"
    ENVIRONMENT "MESA_GL_VERSION_OVERRIDE=4.6;MESA_GLSL_VERSION_OVERRIDE=460"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/e2e/CMakeLists.txt")
    add_subdirectory(e2e)
endif()
