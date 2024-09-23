#ifndef PYTHON_INTERPRETER_HPP
#define PYTHON_INTERPRETER_HPP

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_interpreter(pybind11::module& m_ftci) {
        auto m_interpreter = m_ftci.def_submodule("interpreter");

        // TODO



        py::class_<mz::ftci::interpreter::program_state>(m_ftci, "program_state")
            .def_readwrite("_ir", &mz::ftci::interpreter::program_state::_ir)
            .def_readwrite("_or", &mz::ftci::interpreter::program_state::_or)
            .def_readwrite("_gpr", &mz::ftci::interpreter::program_state::_gpr)
            .def_readwrite("sr", &mz::ftci::interpreter::program_state::sr)
            .def_readwrite("pc", &mz::ftci::interpreter::program_state::pc)
            .def_readwrite("ic", &mz::ftci::interpreter::program_state::ic);
    }

}

#endif
