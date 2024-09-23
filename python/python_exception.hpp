#ifndef PYTHON_EXCEPTION_HPP
#define PYTHON_EXCEPTION_HPP

#include "../include/ftci/exception/inconsistent_state.hpp"
#include "../include/ftci/exception/program_halted.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_exception(pybind11::module& m_ftci) {
        auto m_exception = m_ftci.def_submodule("exception");

        py::register_exception<mz::ftci::exception::inconsistent_state>(m_exception, "inconsistent_state");
        py::register_exception<mz::ftci::exception::program_halted>(m_exception, "program_halted");
    }

}

#endif
