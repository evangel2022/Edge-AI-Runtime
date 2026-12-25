cmake_minimum_required(VERSION 3.16)
project(edge_c_kernels VERSION 0.1.0 LANGUAGES C)

add_library(edge_c_kernels SHARED src/edge_c_kernels.c)
target_include_directories(edge_c_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(edge_c_kernels PRIVATE EDGE_C_KERNELS_BUILD)

if(MSVC)
  target_compile_options(edge_c_kernels PRIVATE /W4 /O2)
else()
  target_compile_options(edge_c_kernels PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

set_target_properties(edge_c_kernels PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  OUTPUT_NAME "edge_c_kernels"
)

