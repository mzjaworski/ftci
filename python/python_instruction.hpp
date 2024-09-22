#ifndef PYTHON_INSTRUCTION_HPP
#define PYTHON_INSTRUCTION_HPP

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_instruction(pybind11::module& m) {
        auto m_instruction = m.def_submodule("instruction");

        // TODO
    }

}

#endif
