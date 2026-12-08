#
# FTCI/CMakeLists.txt: configures build system
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

cmake_minimum_required(VERSION 3.27)
cmake_minimum_required(VERSION 3.29)
project(ftci)

set(CMAKE_CXX_STANDARD 20)

set(CMAKE_CXX_FLAGS "-Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include(FetchContent)
include(libs/cmake_utilities/configure_pytorch.cmake)

option(BUILD_EXAMPLES "Specify whenever to build examples" ON)
option(BUILD_PYBIND11 "Specify whenever to build PYBIND11 version of the binaries" OFF)

# Disable examples and Python bindings when FTCI is included in another project.
if (NOT PROJECT_IS_TOP_LEVEL)
    set(BUILD_EXAMPLES OFF)
    set(BUILD_PYBIND11 OFF)
endif()

# force pybind to find python if we build python bindings
if (BUILD_PYBIND11)
    set(PYBIND11_FINDPYTHON ON)
    add_subdirectory(libs/pybind11)
endif()

# configure PyTorch
cmake_language(CALL configure_pytorch)

# print build options
message("# ------------------- ${PROJECT_NAME} build options ------------------- #")
message("-- BUILD_EXAMPLES: ${BUILD_EXAMPLES}")
message("-- BUILD_PYBIND11: ${BUILD_PYBIND11}")

# Set libraries to link against
set(LINK_AGAINST_LIBRARIES ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} Python::Python)

# build base library
file(GLOB_RECURSE FTCI_SOURCES CONFIGURE_DEPENDS src/*.cpp)

set(COMPONENT_NAME ${PROJECT_NAME})
add_library(${COMPONENT_NAME} SHARED ${FTCI_SOURCES})
set_property(TARGET ${COMPONENT_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_features(${COMPONENT_NAME} PRIVATE cxx_std_20)
target_link_libraries(${COMPONENT_NAME} ${LINK_AGAINST_LIBRARIES} ${LINK_AGAINST_MODULES})
target_include_directories(${COMPONENT_NAME} PRIVATE ${TORCH_INCLUDE_DIRS})
set(LINK_AGAINST_MODULES ${LINK_AGAINST_MODULES} ${COMPONENT_NAME})

# build python bindings
if (BUILD_PYBIND11)
    file(GLOB FTCI_PYBIND python/*.cpp)
    set(COMPONENT_NAME "py_${PROJECT_NAME}${PYBIND11_PYTHON_VERSION}")
    pybind11_add_module(${COMPONENT_NAME} ${FTCI_PYBIND})
    set_property(TARGET ${COMPONENT_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_features(${COMPONENT_NAME} PRIVATE cxx_std_20)
    target_link_libraries(${COMPONENT_NAME} PRIVATE ${LINK_AGAINST_LIBRARIES} ${LINK_AGAINST_MODULES})
    target_include_directories(${COMPONENT_NAME} PRIVATE ${TORCH_INCLUDE_DIRS})
endif()

# build examples
if (BUILD_EXAMPLES)
    file(GLOB FTCI_EXAMPLES CONFIGURE_DEPENDS
            examples/cpp/*.cpp
            examples/cpp/instructions/*.cpp
            examples/cpp/use_cases/*.cpp
    )
    foreach(SOURCE_PATH ${FTCI_EXAMPLES})

        get_filename_component(EXECUTABLE_NAME ${SOURCE_PATH} NAME_WE)

        add_executable(${EXECUTABLE_NAME} ${SOURCE_PATH})
        target_compile_features(${EXECUTABLE_NAME} PRIVATE cxx_std_20)
        target_include_directories(${EXECUTABLE_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(${EXECUTABLE_NAME} ${LINK_AGAINST_LIBRARIES} ${LINK_AGAINST_MODULES})

        set_target_properties(${EXECUTABLE_NAME}
                PROPERTIES
                ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${PROJECT_NAME}/lib
                LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${PROJECT_NAME}/lib
                RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${PROJECT_NAME}/bin
        )

        # aggregate compiler options and flags in order to print them
        get_target_property(UNIT_OPTIONS ${EXECUTABLE_NAME} COMPILE_OPTIONS)
        get_source_file_property(SOURCE_FLAGS ${SOURCE_PATH} COMPILE_FLAGS)

        # if UNIT_OPTIONS are defined concat them to compile flags
        if(NOT UNIT_OPTIONS STREQUAL UNIT_OPTIONS-NOTFOUND)
            list(APPEND SOURCE_FLAGS ${UNIT_OPTIONS} ${SOURCE_FLAGS})
        endif()

        # display compilation flags
        message("-- Target: ${EXECUTABLE_NAME}, compiler flags are: ${SOURCE_FLAGS}")
        set(SOURCE_FLAGS "")

    endforeach(SOURCE_PATH ${FTCI_EXAMPLES})
endif()
