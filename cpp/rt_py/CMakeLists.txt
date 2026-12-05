find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

# Discover nanobind installed inside the active Python environment
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RESULT
)

if(NB_RESULT EQUAL 0 AND EXISTS "${NB_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)
else()
    include(FetchContent)
    FetchContent_Declare(
        nanobind
        GIT_REPOSITORY https://github.com/wjakob/nanobind.git
        GIT_TAG v2.4.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(nanobind)
endif()

nanobind_add_module(_rt_core
    STABLE_ABI
    bindings.cpp
)

target_link_libraries(_rt_core PRIVATE rt_sim_core rt::usd)

# Place built extension directly inside python/rt_wm/ for immediate editable import
set_target_properties(_rt_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/rt_wm"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/rt_wm"
)

if(MSVC)
    target_compile_options(_rt_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(_rt_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
