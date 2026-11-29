add_library(glad STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gl.c"
)

target_include_directories(glad PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_definitions(glad PUBLIC
    GLFW_INCLUDE_NONE
)

if(UNIX AND NOT APPLE)
    target_link_libraries(glad PUBLIC ${CMAKE_DL_LIBS})
endif()
