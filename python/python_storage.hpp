#ifndef PYTHON_STORAGE_HPP
#define PYTHON_STORAGE_HPP

#include "../include/ftci/storage/base_registers.hpp"
#include "../include/ftci/storage/general_purpose_registers.hpp"
#include "../include/ftci/storage/input_registers.hpp"
#include "../include/ftci/storage/output_registers.hpp"
#include "../include/ftci/storage/status_registers.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_storage(pybind11::module& m) {
        auto m_storage = m.def_submodule("storage");

        // base register
        py::class_<mz::ftci::storage::base_registers>(m_storage, "base_registers")
            .def("__getitem__", [](mz::ftci::storage::base_registers& self, const size_t index) -> torch::Tensor {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__getitem__", [](mz::ftci::storage::base_registers& self, const double index) -> torch::Tensor {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__getitem__", [](mz::ftci::storage::base_registers& self, const float index) -> torch::Tensor {
                return self[index];
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::base_registers& self, const size_t index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::base_registers& self, const double index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("__setitem__", [](mz::ftci::storage::base_registers& self, const float index, const torch::Tensor& data) -> void {
                self[index] = data;
            }, py::return_value_policy::reference_internal)
            .def("get_all", &mz::ftci::storage::base_registers::get_all, py::return_value_policy::reference_internal)
            .def("dump", &mz::ftci::storage::base_registers::dump);

        // derived registers
        py::class_<mz::ftci::storage::general_purpose_registers, mz::ftci::storage::base_registers>(m_storage, "general_purpose_registers")
            .def(py::init<const int32_t, const torch::Tensor&>(), py::arg("count"), py::arg("data"));

        py::class_<mz::ftci::storage::input_registers, mz::ftci::storage::base_registers>(m_storage, "input_registers")
            .def(py::init<const int32_t, const torch::Tensor&>(), py::arg("count"), py::arg("data"));

        py::class_<mz::ftci::storage::output_registers, mz::ftci::storage::base_registers>(m_storage, "output_registers")
            .def(py::init<const int32_t, const torch::Tensor&>(), py::arg("count"), py::arg("data"));

        // flags
        py::class_<mz::ftci::storage::status_registers>(m_storage, "status_registers")
            .def(py::init<>())
            .def_readwrite("condition_flag", &mz::ftci::storage::status_registers::condition_flag);

    }

}

#endif
