#ifndef PYTHON_INTERPRETER_HPP
#define PYTHON_INTERPRETER_HPP

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_interpreter(pybind11::module& m) {
        auto m_interpreter = m.def_submodule("interpreter");

        // TODO
    }

}

#endif
