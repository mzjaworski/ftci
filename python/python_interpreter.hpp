//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_INTERPRETER_HPP
#define FTCI_PYTHON_INTERPRETER_HPP

#include "../include/ftci/interpreter/context.hpp"
#include "../include/ftci/interpreter/instruction_set.hpp"
#include "../include/ftci/interpreter/statistics.hpp"
#include "../include/ftci/interpreter/program_state.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_interpreter(pybind11::module& m) {
        auto m_interpreter = m.def_submodule("interpreter");

        py::class_<mz::ftci::interpreter::instruction_set, std::shared_ptr<mz::ftci::interpreter::instruction_set>>(m_interpreter, "instruction_set")
            .def(py::init<>())
            .def("add_instruction", &mz::ftci::interpreter::instruction_set::add_instruction, py::arg("instruction"))
            .def("get_instructions", &mz::ftci::interpreter::instruction_set::get_instructions)
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const std::size_t index) {
                return self[index];
            })
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const float index) {
                return self[index];
            })
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const double index) {
                return self[index];
            });

        py::enum_<mz::ftci::interpreter::statistics::type>(m_interpreter, "type")
            .value("instructions_executed", mz::ftci::interpreter::statistics::type::instructions_executed)
            .value("external_memory_access", mz::ftci::interpreter::statistics::type::external_memory_access)
            .value("input_register_access", mz::ftci::interpreter::statistics::type::input_register_access)
            .value("output_register_access", mz::ftci::interpreter::statistics::type::output_register_access);

        py::class_<mz::ftci::interpreter::statistics>(m_interpreter, "statistics")
            .def(py::init<>())
            .def("__setitem__", &mz::ftci::interpreter::statistics::set)
            .def("increment", &mz::ftci::interpreter::statistics::increment)
            .def("__getitem__", &mz::ftci::interpreter::statistics::get)
            .def("dump", &mz::ftci::interpreter::statistics::dump);

        py::class_<mz::ftci::interpreter::program_state, std::shared_ptr<mz::ftci::interpreter::program_state>>(m_interpreter, "program_state")
            .def_readwrite("_ir", &mz::ftci::interpreter::program_state::_ir)
            .def_readwrite("_gpr", &mz::ftci::interpreter::program_state::_gpr)
            .def_readwrite("_or", &mz::ftci::interpreter::program_state::_or)
            .def_readwrite("_dst", &mz::ftci::interpreter::program_state::_dst)
            .def_readwrite("sr", &mz::ftci::interpreter::program_state::sr)
            .def_readwrite("pc", &mz::ftci::interpreter::program_state::pc)
            .def_readwrite("stats", &mz::ftci::interpreter::program_state::stats)
            .def("clone", [](const mz::ftci::interpreter::program_state& self) -> std::shared_ptr<mz::ftci::interpreter::program_state> { return std::make_shared<mz::ftci::interpreter::program_state>(self); })
            .def("reset", [](mz::ftci::interpreter::program_state& self) -> void {
                self.sr = {false};
                self.pc = mz::ftci::msc::counter(0);
                self.stats = mz::ftci::interpreter::statistics();
            });

        py::class_<mz::ftci::interpreter::context, std::shared_ptr<mz::ftci::interpreter::context>>(m_interpreter, "context")
            .def(py::init<const int32_t, const int32_t>(), py::arg("gpr_count") = 8, py::arg("or_count") = 1)
            .def("add_instruction", &mz::ftci::interpreter::context::add_instruction, py::arg("instruction"))
            .def("get_instructions", &mz::ftci::interpreter::context::get_instructions)
            .def("interpret", [](const mz::ftci::interpreter::context& self, const std::vector<float>& opcodes, const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state)
                -> auto { return self.interpret(opcodes, program_state); }, py::arg("opcodes"), py::arg("program_state"))
            .def("interpret", [](const mz::ftci::interpreter::context& self, const std::vector<float>& opcodes, const torch::Tensor& input, const std::optional<torch::Tensor>& data)
                -> auto { return self.interpret(opcodes, input, data); }, py::arg("opcodes"), py::arg("input"), py::arg("data") = std::optional<torch::Tensor>{});

    }

}

#endif
