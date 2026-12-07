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
        auto m_storage = m.def_submodule("storage");

        py::class_<mz::ftci::storage::index_range>(m_storage, "index_range")
            .def(py::init<>())
            .def(py::init<std::vector<int64_t>, std::vector<int64_t>>(), py::arg("lower_bound"), py::arg("upper_bound"))
            .def(py::init<std::tuple<std::vector<int64_t>, std::vector<int64_t>>>(), py::arg("data"))
            .def(py::init<torch::Tensor>(), py::arg("data"))
            .def("dump", &mz::ftci::storage::index_range::dump)
            .def("data", &mz::ftci::storage::index_range::operator std::tuple<std::vector<int64_t>, std::vector<int64_t>>)
            .def("__add__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> mz::ftci::storage::index_range { return self + other; })
            .def("__sub__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> mz::ftci::storage::index_range { return self - other; })
            .def("__eq__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> bool { return self == other; })
            .def("__ne__", [](mz::ftci::storage::index_range& self, const mz::ftci::storage::index_range& other) -> bool { return self != other; });

        py::class_<mz::ftci::storage::memory_register>(m_storage, "memory_register")
            .def(py::init<torch::Tensor, std::string>(), py::arg("memory"), py::arg("name"))
            .def(py::init<const mz::ftci::storage::memory_register&>(), py::arg("other"))
            .def("dump", &mz::ftci::storage::memory_register::dump)
            // for now we do not expose operator= in python
            .def("data", &mz::ftci::storage::memory_register::operator torch::Tensor)
            .def("get_data", &mz::ftci::storage::memory_register::get_data, py::arg("range") = std::optional<mz::ftci::storage::index_range>{})
            .def("set_data", &mz::ftci::storage::memory_register::set_data, py::arg("data"), py::arg("range") = std::optional<mz::ftci::storage::index_range>{})
            .def("get_range", &mz::ftci::storage::memory_register::get_range)
            .def("set_range", &mz::ftci::storage::memory_register::set_range, py::arg("range"));

        py::class_<mz::ftci::storage::register_group>(m_storage, "register_group")
            .def(py::init<std::size_t, std::function<mz::ftci::storage::memory_register()>>(), py::arg(" number_of_registers"), py::arg("factory_function"))
            .def(py::init<const mz::ftci::storage::register_group&>(), py::arg("other"))
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const std::size_t index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const double index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__getitem__", [](mz::ftci::storage::register_group& self, const float index) -> mz::ftci::storage::memory_register& {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const std::size_t index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const double index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::register_group& self, const float index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("get_all", &mz::ftci::storage::register_group::get_all, py::return_value_policy::reference_internal)
            .def("dump", &mz::ftci::storage::register_group::dump);

        // flags
        py::class_<mz::ftci::storage::status_registers>(m_storage, "status_registers")
            .def(py::init<>())
            .def_readwrite("condition_flag", &mz::ftci::storage::status_registers::condition_flag);

    }

}

#endif
