//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_EXCEPTION_HPP
#define FTCI_PYTHON_EXCEPTION_HPP

#include "../include/ftci/exception/inconsistent_state.hpp"
#include "../include/ftci/exception/program_halted.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_exception(pybind11::module& m) {
        auto m_exception = m.def_submodule("exception", "exceptions raised during program execution.");

        py::register_exception<mz::ftci::exception::inconsistent_state>(m_exception, "inconsistent_state")
            .attr("__doc__") = "an instruction left the program counter at a different position.";
        py::register_exception<mz::ftci::exception::program_halted>(m_exception, "program_halted")
            .attr("__doc__") = "native halt signal. an incomplete final instruction makes context.interpret() return the current state.";
    }

}

#endif
