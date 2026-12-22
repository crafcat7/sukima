cmake_minimum_required(VERSION 3.21)
project(sukima LANGUAGES NONE)

add_library(sukima INTERFACE)
add_library(sukima::sukima ALIAS sukima)
target_compile_features(sukima INTERFACE cxx_std_11)
target_include_directories(sukima INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
    "$<INSTALL_INTERFACE:include/sukima>")

install(FILES src/sukima.h src/sukima.glsl DESTINATION include/sukima)
install(FILES LICENSE DESTINATION share/licenses/sukima)
install(TARGETS sukima EXPORT sukimaTargets)
install(EXPORT sukimaTargets FILE sukimaConfig.cmake
        NAMESPACE sukima:: DESTINATION lib/cmake/sukima)

option(SUKIMA_BUILD_TESTS "Build Sukima correctness tests" OFF)
if(SUKIMA_BUILD_TESTS)
    enable_language(CXX)
    enable_testing()
    add_subdirectory(test)
endif()
