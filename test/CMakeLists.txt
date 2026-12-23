find_package(Vulkan REQUIRED)
find_program(SUKIMA_GLSLANG glslangValidator HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
find_program(SUKIMA_SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)

add_executable(sukima_ring ring.cpp)
target_link_libraries(sukima_ring PRIVATE sukima::sukima)
target_include_directories(sukima_ring PRIVATE ${Vulkan_INCLUDE_DIRS})
add_test(NAME ring COMMAND sukima_ring)

add_executable(sukima_vulkan vulkan.cpp)
target_link_libraries(sukima_vulkan PRIVATE sukima::sukima Vulkan::Vulkan)

function(tile_test name)
    set(spv "${CMAKE_CURRENT_BINARY_DIR}/${name}.spv")
    add_custom_command(OUTPUT "${spv}"
        COMMAND "${SUKIMA_GLSLANG}" -V --target-env vulkan1.0
                "-I$<TARGET_PROPERTY:sukima::sukima,INTERFACE_INCLUDE_DIRECTORIES>"
                ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/tile.comp" -o "${spv}"
        COMMAND "${SUKIMA_SPIRV_VAL}" --target-env vulkan1.0 "${spv}"
        DEPENDS tile.comp ../src/sukima.glsl
        VERBATIM)
    target_sources(sukima_vulkan PRIVATE "${spv}")
    add_test(NAME ${name} COMMAND sukima_vulkan "${spv}" ${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30
        FAIL_REGULAR_EXPRESSION "Validation Error;SYNC-HAZARD-")
endfunction()

tile_test(tile)
tile_test(layout -DSUKIMA_TEST_LAYOUT=1)
option(SUKIMA_TEST_SPLIT "Test VK_EXT_shader_split_barrier" OFF)
if(SUKIMA_TEST_SPLIT)
    target_compile_definitions(sukima_vulkan PRIVATE SUKIMA_TEST_SPLIT)
    tile_test(split -DSUKIMA_USE_SPLIT_BARRIER=1)
endif()
