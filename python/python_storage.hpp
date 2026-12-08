//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_STORAGE_HPP
#define FTCI_PYTHON_STORAGE_HPP

#include "../include/ftci/storage/index_range.hpp"
#include "../include/ftci/storage/memory_register.hpp"
#include "../include/ftci/storage/register_group.hpp"
#include "../include/ftci/storage/status_registers.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_storage(pybind11::module& m) {
        auto m_storage = m.def_submodule("storage", "tensor registers, inclusive index ranges, and the condition flag.");

        py::class_<mz::ftci::storage::index_range>(m_storage, "index_range",
            "inclusive lower and upper indices for a tensor region.\n"
            "\n"
            "supply one lower and one upper index per dimension. both endpoints are\n"
            "included, so index_range([1], [3]) covers indices 1, 2, and 3.\n"
            "arithmetic and comparisons pair bounds of matching dimensionality.\n")
            .def(py::init<>(), "create a range with no stored dimensions.")
            .def(py::init<std::vector<int64_t>, std::vector<int64_t>>(), py::arg("lower_bound"), py::arg("upper_bound"),
                "build a range from separate sequences of inclusive bounds.")
            .def(py::init<std::tuple<std::vector<int64_t>, std::vector<int64_t>>>(), py::arg("data"),
                "build a range from a (lower_bounds, upper_bounds) pair.")
            .def(py::init<torch::Tensor>(), py::arg("data"), "span the full shape of a tensor.")
            .def("dump", &mz::ftci::storage::index_range::dump, "format the bounds as text.")
            .def("data", &mz::ftci::storage::index_range::operator std::tuple<std::vector<int64_t>, std::vector<int64_t>>,
                "return the lower and upper bounds as a pair of lists.")
            .def("__add__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> mz::ftci::storage::index_range { return self + other; },
                "add corresponding lower and upper bounds.")
            .def("__sub__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> mz::ftci::storage::index_range { return self - other; },
                "subtract corresponding bounds and clamp differences at zero.")
            .def("__eq__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> bool { return self == other; },
                "return whether both ranges have the same bounds.")
            .def("__ne__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> bool { return self != other; },
                "return whether the bounds differ.");

        py::class_<mz::ftci::storage::memory_register>(m_storage, "memory_register",
            "a named tensor that instructions can read or write.\n"
            "\n"
            "get_data() and set_data() use the full tensor by default. for a 1d\n"
            "tensor, reg.get_data(index_range([1], [3])) reads indices 1 through 3.\n"
            "\n"
            "get_range() and set_range() read and update the bounds that\n"
            "instructions associate with the tensor. pass a range to get_data()\n"
            "or set_data() to apply it to the read or write.\n")
            .def(py::init<torch::Tensor, std::string>(), py::arg("memory"), py::arg("name"),
                "store the tensor handle and record its full shape as the initial range. name labels the register.")
            .def(py::init<const mz::ftci::storage::memory_register&>(), py::arg("other"),
                "copy a register and clone its tensor storage.")
            .def("dump", &mz::ftci::storage::memory_register::dump, "format the name, bounds, and tensor as text.")
            // for now we do not expose operator= in python
            .def("data", &mz::ftci::storage::memory_register::operator torch::Tensor, "read the full tensor as with get_data().")
            .def("get_data", &mz::ftci::storage::memory_register::get_data,
                py::arg("range") = std::optional<mz::ftci::storage::index_range>{},
                "read the full tensor or the supplied inclusive slice.\n"
                "\n"
                "raises ValueError for a range outside the tensor and RuntimeError if the\n"
                "range dimensionality differs from the tensor rank.\n")
            .def("set_data", &mz::ftci::storage::memory_register::set_data,
                py::arg("data"), py::arg("range") = std::optional<mz::ftci::storage::index_range>{},
                "write data to the full tensor or the supplied inclusive slice.\n"
                "\n"
                "applies the assignment to a clone of the stored tensor and returns this\n"
                "register. raises ValueError for a range outside the tensor and\n"
                "RuntimeError if the range dimensionality differs from the tensor rank.\n")
            .def("get_range", &mz::ftci::storage::memory_register::get_range, "return the recorded valid index range.")
            .def("set_range", &mz::ftci::storage::memory_register::set_range, py::arg("range"),
                "replace the recorded range metadata and return this register.");

        constexpr auto floating_index_doc =
            "round the absolute index to the nearest integer, then wrap within the group.";
        constexpr auto write_register_doc =
            "write a tensor to the selected register using the same index rules as reading.";

        py::class_<mz::ftci::storage::register_group>(m_storage, "register_group",
            "one group of input, working, output, or data store registers.\n"
            "\n"
            "indexing a nonempty group wraps within its size. floating point and\n"
            "negative indices use their rounded absolute value.\n")
            .def(py::init<std::size_t, std::function<mz::ftci::storage::memory_register()>>(), py::arg(" number_of_registers"), py::arg("factory_function"),
                "call factory_function() once per register to create the requested number of registers.")
            .def(py::init<const mz::ftci::storage::register_group&>(), py::arg("other"),
                "copy the registers and clone their tensors.")
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const std::size_t index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal, "return the register at the wrapped index.")
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const double index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal, floating_index_doc)
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const float index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal, floating_index_doc)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const std::size_t index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal, write_register_doc)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const double index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal, write_register_doc)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const float index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal, write_register_doc)
            .def("get_all", &mz::ftci::storage::register_group::get_all, py::return_value_policy::reference_internal,
                "return the registers as a list in index order.")
            .def("dump", &mz::ftci::storage::register_group::dump, "format each register in index order.");

        // flags
        py::class_<mz::ftci::storage::status_registers>(m_storage, "status_registers",
            "a condition flag that custom instructions can share through the program state.")
            .def(py::init<>(), "initialize the condition flag to False.")
            .def_readwrite("condition_flag", &mz::ftci::storage::status_registers::condition_flag, "condition value, initially False.");

    }

}

#endif
