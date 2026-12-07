cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(RealityTransformer VERSION 0.1.0 LANGUAGES C CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    option(REALITY_BUILD_TESTS "Build RealityTransformer unit and integration tests" ON)
    if(REALITY_BUILD_TESTS)
        enable_testing()
    endif()
else()
    set(REALITY_BUILD_TESTS ${RT_BUILD_TESTS})
endif()

set(REALITY_RENDERER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

find_package(OpenGL REQUIRED)

include(FetchContent)

# ------------------------------------------------------------------------------
# Third-party dependencies via FetchContent
# ------------------------------------------------------------------------------
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)

set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 1.0.1
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.93.0-docking
    GIT_SHALLOW TRUE
)

set(TINYOBJLOADER_BUILD_TEST_LOADER OFF CACHE BOOL "" FORCE)
set(TINYOBJLOADER_BUILD_OBJ_STICHER OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    tinyobjloader
    GIT_REPOSITORY https://github.com/tinyobjloader/tinyobjloader.git
    GIT_TAG v2.0.0rc13
    GIT_SHALLOW TRUE
)

set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.12.0
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(glfw glm tinyobjloader nlohmann_json)

FetchContent_GetProperties(imgui)
if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
endif()

add_library(imgui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp"
)
target_include_directories(imgui PUBLIC
    "${imgui_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}/backends"
)
target_link_libraries(imgui PUBLIC glfw)

# ------------------------------------------------------------------------------
# Vendored third-party targets (compiled without engine strict warnings)
# ------------------------------------------------------------------------------
add_subdirectory(third_party/glad)
add_subdirectory(third_party/stb)

# ------------------------------------------------------------------------------
# Engine compiler warnings & definitions (applied ONLY to RealityTransformer* & tests)
# ------------------------------------------------------------------------------
add_library(RealityCompilerOptions INTERFACE)
if(MSVC)
    target_compile_options(RealityCompilerOptions INTERFACE /W4 /permissive- /Zc:__cplusplus)
    target_compile_definitions(RealityCompilerOptions INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(RealityCompilerOptions INTERFACE -Wall -Wextra -Wpedantic)
endif()
target_compile_definitions(RealityCompilerOptions INTERFACE
    REALITY_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    REALITY_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)

# ------------------------------------------------------------------------------
# Engine Libraries
# ------------------------------------------------------------------------------
add_library(RealityTransformerCore STATIC
    src/core/Logger.cpp
    src/core/Timer.cpp
    src/core/Input.cpp
    src/core/Window.cpp
    src/core/Application.cpp
)
target_include_directories(RealityTransformerCore PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerCore
    PUBLIC glad glfw glm::glm
    PRIVATE RealityCompilerOptions
)

add_library(RealityTransformerRHI STATIC
    src/rhi/GLCheck.cpp
    src/rhi/ShaderPreprocessor.cpp
    src/rhi/Shader.cpp
    src/rhi/ComputeShader.cpp
    src/rhi/Texture2D.cpp
    src/rhi/Framebuffer.cpp
    src/rhi/Buffer.cpp
    src/rhi/VertexArray.cpp
)
target_include_directories(RealityTransformerRHI PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerRHI
    PUBLIC RealityTransformerCore stb_image OpenGL::GL
    PRIVATE RealityCompilerOptions
)

add_library(RealityTransformerScene STATIC
    src/scene/Camera.cpp
    src/scene/Mesh.cpp
    src/scene/Scene.cpp
    src/scene/ModelLoader.cpp
    src/scene/SceneSerializer.cpp
    src/scene/BuiltinScenes.cpp
)
target_include_directories(RealityTransformerScene PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerScene
    PUBLIC RealityTransformerRHI RealityTransformerCore glm::glm
    PRIVATE tinyobjloader nlohmann_json::nlohmann_json stb_image RealityCompilerOptions
)

add_library(RealityTransformerPathTracer STATIC
    src/pathtracer/GPULayoutVerifier.cpp
    src/pathtracer/BVHBuilder.cpp
    src/pathtracer/AccumulationBuffer.cpp
    src/pathtracer/ATrousDenoiser.cpp
    src/pathtracer/PathTracer.cpp
)
target_include_directories(RealityTransformerPathTracer PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerPathTracer
    PUBLIC RealityTransformerScene RealityTransformerRHI RealityTransformerCore glm::glm
    PRIVATE RealityCompilerOptions
)
target_compile_definitions(RealityTransformerPathTracer PRIVATE
    REALITY_SHADERS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

add_library(RealityTransformerRenderer STATIC
    src/renderer/RasterPreviewPass.cpp
    src/renderer/DisplayPass.cpp
    src/renderer/ViewportRenderer.cpp
)
target_include_directories(RealityTransformerRenderer PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerRenderer
    PUBLIC RealityTransformerPathTracer RealityTransformerScene RealityTransformerRHI RealityTransformerCore glm::glm
    PRIVATE RealityCompilerOptions
)

add_library(RealityTransformerEditor STATIC
    src/editor/ImGuiLayer.cpp
    src/editor/ViewportPanel.cpp
    src/editor/ControlsPanel.cpp
    src/editor/MaterialEditorPanel.cpp
    src/editor/TelemetryPanel.cpp
    src/editor/StagePanel.cpp
    src/editor/StageFileDialog.cpp
    src/stage/StageManager.cpp
)
target_include_directories(RealityTransformerEditor PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerEditor
    PUBLIC RealityTransformerRenderer imgui rt::usd
    PRIVATE RealityCompilerOptions
)

add_library(RealityTransformerWorldModel STATIC
    src/worldmodel/WorldModelBridge.cpp
    src/editor/WorldModelPanel.cpp
)
target_include_directories(RealityTransformerWorldModel PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(RealityTransformerWorldModel
    PUBLIC RealityTransformerEditor rt::sim_core rt::inference nlohmann_json::nlohmann_json
    PRIVATE RealityCompilerOptions
)

# ------------------------------------------------------------------------------
# Main Executable
# ------------------------------------------------------------------------------
set(REALITY_APP_SOURCES
    src/main.cpp
)
if(WIN32)
    list(APPEND REALITY_APP_SOURCES resources/app_icon.rc)
endif()

add_executable(RealityTransformer
    ${REALITY_APP_SOURCES}
)
target_link_libraries(RealityTransformer PRIVATE
    RealityTransformerWorldModel
    RealityTransformerEditor
    RealityTransformerRenderer
    RealityTransformerPathTracer
    RealityTransformerScene
    RealityTransformerRHI
    RealityTransformerCore
    RealityCompilerOptions
)

set(RT_DEFAULT_LAYOUT_INI "${CMAKE_CURRENT_SOURCE_DIR}/src/editor/studio_layout.ini")
set(RT_UI_FONT_FILE "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/Roboto-Medium.ttf")
set(RT_UI_ICONS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets/icons")
set(RT_UI_STAGES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets/stages")
set(RT_UI_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets/models")
set(RT_UI_AIRBASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets/airbase")
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(WIN32)
        set(RT_STAGE_BIN_DIR "${CMAKE_SOURCE_DIR}/build/bin/win64")
    else()
        set(RT_STAGE_BIN_DIR "${CMAKE_SOURCE_DIR}/build/bin")
    endif()
else()
    set(RT_STAGE_BIN_DIR "")
endif()

add_custom_command(TARGET RealityTransformer POST_BUILD
    COMMAND "${CMAKE_COMMAND}"
        "-DSRC_EXE=$<TARGET_FILE:RealityTransformer>"
        "-DTARGET_DIR=$<TARGET_FILE_DIR:RealityTransformer>"
        "-DDEFAULT_INI=${RT_DEFAULT_LAYOUT_INI}"
        "-DUI_FONT=${RT_UI_FONT_FILE}"
        "-DUI_ICONS_DIR=${RT_UI_ICONS_DIR}"
        "-DUI_STAGES_DIR=${RT_UI_STAGES_DIR}"
        "-DUI_MODELS_DIR=${RT_UI_MODELS_DIR}"
        "-DUI_AIRBASE_DIR=${RT_UI_AIRBASE_DIR}"
        "-DSTAGE_DIR=${RT_STAGE_BIN_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StageStudioOutput.cmake"
    COMMENT "Staging RealityTransformer binary, UI font, brand icons, sample .usda stages, HAL Tejas/airbase assets, and studio_layout.ini"
)

# ------------------------------------------------------------------------------
# Tests & Optional Legacy Samples
# ------------------------------------------------------------------------------
if(REALITY_BUILD_TESTS)
    add_subdirectory(tests)
endif()
