#ifndef PYTHON_MSC_HPP
#define PYTHON_MSC_HPP

#include "../include/ftci/msc/counter.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_msc(pybind11::module& m_ftci) {
        auto m_msc = m_ftci.def_submodule("msc");

        py::class_<mz::ftci::msc::counter, std::shared_ptr<mz::ftci::msc::counter>>(m_msc, "counter")
            .def(py::init<size_t>(), py::arg("value") = 0)
            .def("__iadd__", &mz::ftci::msc::counter::operator+=, py::return_value_policy::reference)
            .def("__add__", [](const mz::ftci::msc::counter& lhs, const size_t rhs) { return lhs + rhs; })
            .def("__int__", [](const mz::ftci::msc::counter& c) { return static_cast<size_t>(c); })
            .def("__repr__", [](const mz::ftci::msc::counter& c) { return std::to_string(static_cast<size_t>(c)); });
    }

}

#endif
