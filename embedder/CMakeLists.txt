cmake_minimum_required(VERSION 3.16)

project(cpp_embedder LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)

add_subdirectory(external/llama.cpp)
add_subdirectory(external/pybind11)

add_library(embedder
    src/Embedder.cpp
)

pybind11_add_module(cpp_embedder
  src/binding.cpp
)

target_link_libraries(cpp_embedder
  PRIVATE embedder
)

target_include_directories(embedder PUBLIC include)
target_link_libraries(embedder PUBLIC llama)

add_executable(test_embedder
    src/test.cpp
)

target_link_libraries(test_embedder PRIVATE embedder)
