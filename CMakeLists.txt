cmake_minimum_required(VERSION 3.27)
cmake_minimum_required(VERSION 3.29)
project(bytecode_interpreter)

set(CMAKE_CXX_STANDARD 20)

set(CMAKE_CXX_FLAGS "-Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include(FetchContent)

include(libs/technical_analysis/libs/cmake_utilities/scan_for_files.cmake)
include(libs/technical_analysis/libs/cmake_utilities/configure_pytorch.cmake)

set(PYBIND11_FINDPYTHON ON)

cmake_language(CALL configure_pytorch)

option(BUILD_TESTS "Specify whenever to build tests" OFF)
option(BUILD_PYBIND11 "Specify whenever to build PYBIND11 version of the binaries" OFF)

if (NOT PROJECT_IS_TOP_LEVEL)
    set(BUILD_TESTS OFF)
endif()

add_subdirectory(libs/technical_analysis)


cmake_language(CALL scan_for_files FTCI_SOURCES src/*.cpp src/exceptions/*.cpp src/instructions/*.cpp src/msc/*.cpp src/registers/*.cpp)

add_executable(${PROJECT_NAME} main.cpp ${FTCI_SOURCES})
target_link_libraries(${PROJECT_NAME} PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} ${LINK_AGAINST_MODULES} Python::Python)
