cmake_minimum_required(VERSION 3.29)
project(bytecode_interpreter)

set(CMAKE_CXX_STANDARD 20)

add_executable(bytecode_interpreter main.cpp
        instructions.hpp
        virtual_machine.hpp)
