set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    include(FetchContent)
    FetchContent_Declare(
        onnxruntime_nuget
        URL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1"
        DOWNLOAD_NAME "onnxruntime-1.20.1.zip"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(onnxruntime_nuget)
    set(ORT_INCLUDE_DIR "${onnxruntime_nuget_SOURCE_DIR}/build/native/include")
    if(WIN32)
        set(ORT_LIB_DIR "${onnxruntime_nuget_SOURCE_DIR}/runtimes/win-x64/native")
    else()
        set(ORT_LIB_DIR "${onnxruntime_nuget_SOURCE_DIR}/runtimes/linux-x64/native")
    endif()
else()
    set(ORT_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
    if(WIN32)
        set(ORT_LIB_DIR "${ONNXRUNTIME_ROOT}/win-x64")
    else()
        set(ORT_LIB_DIR "${ONNXRUNTIME_ROOT}/lib")
    endif()
endif()

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS "${ORT_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

add_library(rt_inference STATIC
    src/world_model_runner.cpp
)
add_library(rt::inference ALIAS rt_inference)

target_include_directories(rt_inference
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        "${ORT_INCLUDE_DIR}"
)

target_link_libraries(rt_inference
    PUBLIC
        rt_sim_core
        "${ONNXRUNTIME_LIB}"
)

if(UNIX AND NOT APPLE)
    target_link_options(rt_inference PUBLIC "-Wl,-rpath,${ORT_LIB_DIR}")
endif()

if(MSVC)
    target_compile_options(rt_inference PRIVATE /W4 /permissive-)
else()
    target_compile_options(rt_inference PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(rt_infer_verify tools/rt_infer_verify.cpp)
target_link_libraries(rt_infer_verify PRIVATE rt_inference)
if(UNIX AND NOT APPLE)
    if(NOT EXISTS "${ORT_LIB_DIR}/libonnxruntime.so.1" AND EXISTS "${ORT_LIB_DIR}/libonnxruntime.so")
        file(COPY_FILE "${ORT_LIB_DIR}/libonnxruntime.so" "${ORT_LIB_DIR}/libonnxruntime.so.1")
    endif()
    set_target_properties(rt_infer_verify PROPERTIES
        BUILD_RPATH "${ORT_LIB_DIR}"
    )
elseif(WIN32)
    add_custom_command(TARGET rt_infer_verify POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_LIB_DIR}/onnxruntime.dll"
            "$<TARGET_FILE_DIR:rt_infer_verify>"
    )
endif()
