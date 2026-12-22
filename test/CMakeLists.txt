find_package(Vulkan REQUIRED)
find_program(SUKIMA_GLSLANG glslangValidator HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
find_program(SUKIMA_SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)

add_executable(sukima_ring ring.cpp)
target_link_libraries(sukima_ring PRIVATE sukima::sukima)
target_include_directories(sukima_ring PRIVATE ${Vulkan_INCLUDE_DIRS})
add_test(NAME ring COMMAND sukima_ring)

add_executable(sukima_vulkan vulkan.cpp)
target_link_libraries(sukima_vulkan PRIVATE sukima::sukima Vulkan::Vulkan)

add_executable(sukima_binary vulkan.cpp)
target_compile_definitions(sukima_binary PRIVATE SUKIMA_BINARY_ONLY)
target_link_libraries(sukima_binary PRIVATE sukima::sukima Vulkan::Vulkan)

function(tile_test name target env)
    set(spv "${CMAKE_CURRENT_BINARY_DIR}/${name}.spv")
    add_custom_command(OUTPUT "${spv}"
        COMMAND "${SUKIMA_GLSLANG}" -V --target-env ${env}
                "-I$<TARGET_PROPERTY:sukima::sukima,INTERFACE_INCLUDE_DIRECTORIES>"
                ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/tile.comp" -o "${spv}"
        COMMAND "${SUKIMA_SPIRV_VAL}" --target-env ${env} "${spv}"
        DEPENDS tile.comp ../src/sukima.glsl
        VERBATIM)
    target_sources(${target} PRIVATE "${spv}")
    add_test(NAME ${name} COMMAND ${target} "${spv}" ${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endfunction()

tile_test(tile sukima_vulkan vulkan1.1)
tile_test(layout sukima_vulkan vulkan1.1 -DSUKIMA_TEST_LAYOUT=1)
tile_test(tile_binary sukima_binary vulkan1.0)
tile_test(layout_binary sukima_binary vulkan1.0 -DSUKIMA_TEST_LAYOUT=1)
option(SUKIMA_TEST_SPLIT "Test VK_EXT_shader_split_barrier" OFF)
if(SUKIMA_TEST_SPLIT)
    target_compile_definitions(sukima_vulkan PRIVATE SUKIMA_TEST_SPLIT)
    tile_test(split sukima_vulkan vulkan1.1 -DSUKIMA_USE_SPLIT_BARRIER=1)
endif()
