add_library(rt_usd STATIC
    src/frame_transform.cpp
    src/usda_io.cpp
    src/state_bridge.cpp
)
add_library(rt::usd ALIAS rt_usd)

target_include_directories(rt_usd PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(MSVC)
    target_compile_options(rt_usd PRIVATE /W4 /permissive- /Zc:__cplusplus)
    target_compile_definitions(rt_usd PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(rt_usd PUBLIC ws2_32)
else()
    target_compile_options(rt_usd PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(RT_BUILD_TESTS)
    add_executable(rt_usd_tests tests/test_rt_usd.cpp)
    target_link_libraries(rt_usd_tests PRIVATE rt::usd)
    if(MSVC)
        target_compile_options(rt_usd_tests PRIVATE /W4 /permissive- /Zc:__cplusplus)
    else()
        target_compile_options(rt_usd_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME RT_UsdCoreTests COMMAND rt_usd_tests)
    set_tests_properties(RT_UsdCoreTests PROPERTIES LABELS "unit;usd")
endif()
