//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_MSC_HPP
#define FTCI_PYTHON_MSC_HPP

#include "../include/ftci/msc/counter.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_msc(pybind11::module& m) {
        auto m_msc = m.def_submodule("msc", "the counter used to track positions in a program.");

        py::class_<mz::ftci::msc::counter>(m_msc, "counter", "a position in the opcode stream, measured in individual values.")
            .def(py::init<std::size_t>(), py::arg("value") = 0, "start at the given opcode index.")
            .def(py::init<const mz::ftci::msc::counter&>(), py::arg("other"), "copy another counter's position.")
            .def("__iadd__", &mz::ftci::msc::counter::operator+=, py::return_value_policy::reference,
                "advance this counter by the supplied number of positions.")
            .def("__add__", [](const mz::ftci::msc::counter& lhs, const std::size_t rhs) { return lhs + rhs; },
                "return a counter advanced by the supplied number of positions.")
            .def("__int__", [](const mz::ftci::msc::counter& c) { return static_cast<std::size_t>(c); },
                "return the current opcode index.")
            .def("__repr__", [](const mz::ftci::msc::counter& c) { return std::to_string(static_cast<std::size_t>(c)); },
                "format the current opcode index as text.");
    }

}

#endif
