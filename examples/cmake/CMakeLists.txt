# A separate project that uses an installed tinyembed through find_package.
#
#   cmake -S examples/cmake -B build/example -DCMAKE_PREFIX_PATH=/path/to/tinyembed/install
#   cmake --build build/example
#   ./build/example/similarity models/multilingual-e5-small.temb "query: ..." "passage: ..."
cmake_minimum_required(VERSION 3.21)
project(tinyembed_example LANGUAGES C)

find_package(tinyembed 0.1 REQUIRED)

add_executable(similarity similarity.c)
target_link_libraries(similarity PRIVATE tinyembed::tinyembed)
set_target_properties(similarity PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
