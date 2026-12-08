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
        auto m_interpreter = m.def_submodule("interpreter", "instruction registration, program execution, and run state.");

        constexpr auto floating_selector_doc =
            "round the absolute selector to the nearest integer, then wrap within the instruction set.";

        py::class_<mz::ftci::interpreter::instruction_set, std::shared_ptr<mz::ftci::interpreter::instruction_set>>(
            m_interpreter, "instruction_set", "instructions in registration order. register an instruction before indexing.")
            .def(py::init<>(), "create an empty instruction set.")
            .def("add_instruction", &mz::ftci::interpreter::instruction_set::add_instruction, py::arg("instruction"),
                "append an instruction at the next selector index.")
            .def("get_instructions", &mz::ftci::interpreter::instruction_set::get_instructions,
                "return the registered instructions as a list in selector order.")
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const std::size_t index) {
                return self[index];
            }, "select an instruction by index, wrapping within the instruction set.")
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const float index) {
                return self[index];
            }, floating_selector_doc)
            .def("__getitem__", [](const mz::ftci::interpreter::instruction_set& self, const double index) {
                return self[index];
            }, floating_selector_doc);

        py::enum_<mz::ftci::interpreter::statistics::type>(m_interpreter, "type", "keys for the counters in state.stats.")
            .value("instructions_executed", mz::ftci::interpreter::statistics::type::instructions_executed,
                "instructions executed during the run.")
            .value("external_memory_access", mz::ftci::interpreter::statistics::type::external_memory_access,
                "data store accesses reported by instructions, such as scalar weights and biases read.")
            .value("input_register_access", mz::ftci::interpreter::statistics::type::input_register_access,
                "reported input register reads.")
            .value("output_register_access", mz::ftci::interpreter::statistics::type::output_register_access,
                "reported output register writes.");

        py::class_<mz::ftci::interpreter::statistics>(m_interpreter, "statistics",
            "execution and access counters for a program state.\n"
            "\n"
            "read a counter with state.stats[interpreter.type.instructions_executed].\n"
            "custom instructions can record accesses with increment(key, amount).\n")
            .def(py::init<>(), "initialize all counters to zero.")
            .def("__setitem__", &mz::ftci::interpreter::statistics::set,
                "add the supplied value to the current count. assignment uses accumulation.")
            .def("increment", &mz::ftci::interpreter::statistics::increment, "add an amount to the selected counter.")
            .def("__getitem__", &mz::ftci::interpreter::statistics::get, "return the count for the selected key.")
            .def("dump", &mz::ftci::interpreter::statistics::dump, "format the counters as text in key order.");

        py::class_<mz::ftci::interpreter::program_state, std::shared_ptr<mz::ftci::interpreter::program_state>>(
            m_interpreter, "program_state",
            "results and execution state returned by context.interpret().\n"
            "\n"
            "read the first output with state._or[0].get_data(). use state._gpr\n"
            "to inspect intermediate tensors and state.stats to read counters.\n")
            .def_readwrite("_ir", &mz::ftci::interpreter::program_state::_ir, "input tensors read by instructions.")
            .def_readwrite("_gpr", &mz::ftci::interpreter::program_state::_gpr, "working tensors shared between instructions.")
            .def_readwrite("_or", &mz::ftci::interpreter::program_state::_or, "output tensors produced by the program.")
            .def_readwrite("_dst", &mz::ftci::interpreter::program_state::_dst, "data store rows for parameters or other data.")
            .def_readwrite("sr", &mz::ftci::interpreter::program_state::sr, "status registers containing the condition flag.")
            .def_readwrite("pc", &mz::ftci::interpreter::program_state::pc, "counter indexing individual values in the opcode stream.")
            .def_readwrite("stats", &mz::ftci::interpreter::program_state::stats, "execution and access counters.")
            .def("clone", [](const mz::ftci::interpreter::program_state& self) -> std::shared_ptr<mz::ftci::interpreter::program_state> {
                return std::make_shared<mz::ftci::interpreter::program_state>(self);
            }, "copy the execution state and clone the tensor storage in each register.")
            .def("reset", [](mz::ftci::interpreter::program_state& self) -> void {
                self.sr = {false};
                self.pc = mz::ftci::msc::counter(0);
                self.stats = mz::ftci::interpreter::statistics();
            }, "clear the flag, program counter, and statistics while preserving register contents.");

        py::class_<mz::ftci::interpreter::context, std::shared_ptr<mz::ftci::interpreter::context>>(
            m_interpreter, "context",
            "register instructions and run a program on tensors.\n"
            "\n"
            "a register holds a tensor. for a fresh run, gpr_count reserves working\n"
            "registers for intermediate results and or_count reserves registers\n"
            "for outputs. register each instruction with add_instruction(). its\n"
            "position in registration order is its selector, starting at zero.\n"
            "\n"
            "opcodes is one flat list of numbers. each step starts with its selector\n"
            "followed by the instruction's operands. before the next selector, pad\n"
            "a shorter operand list with zeros up to the largest opcode_budget()\n"
            "in the context. the final step only needs its own operands.\n"
            "\n"
            "start a run with interpret(opcodes, input=inputs, data=parameters).\n"
            "read the first output with state._or[0].get_data(). for a complete\n"
            "example, see help(py_ftci.instruction.dense).\n")
            .def(py::init<const int32_t, const int32_t>(), py::arg("gpr_count") = 8, py::arg("or_count") = 1,
                "set the working register count (gpr_count) and output register count (or_count) for fresh states.")
            .def("add_instruction", &mz::ftci::interpreter::context::add_instruction, py::arg("instruction"),
                "register a built in or custom instruction at the next selector index and return this context.")
            .def("get_instructions", &mz::ftci::interpreter::context::get_instructions,
                "return the registered instructions as a list in selector order.")
            .def("interpret", [](const mz::ftci::interpreter::context& self, const std::vector<float>& opcodes,
                const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state) -> auto {
                return self.interpret(opcodes, program_state);
            }, py::arg("opcodes"), py::arg("program_state"),
                "continue using an existing state from program_state.pc.\n"
                "\n"
                "pass the full opcode sequence so the counter still refers to the same\n"
                "position. the interpreter updates and returns the supplied state.\n"
                "if a step runs out of operands, the interpreter returns the results\n"
                "of completed steps and leaves the counter just after the incomplete\n"
                "step's selector.\n")
            .def("interpret", [](const mz::ftci::interpreter::context& self, const std::vector<float>& opcodes,
                const torch::Tensor& input, const std::optional<torch::Tensor>& data) -> auto {
                return self.interpret(opcodes, input, data);
            }, py::arg("opcodes"), py::arg("input"), py::arg("data") = std::optional<torch::Tensor>{},
                "run opcodes from the beginning with a fresh program state.\n"
                "\n"
                "input[0] goes into the first input register. for example, an input of\n"
                "shape (1, 3) gives one register holding three samples. working and\n"
                "output registers start at zero with the same shape, dtype, and device\n"
                "as an input register. data[0] is the first parameter row. when data\n"
                "is None, the data store contains one row holding a single zero.\n"
                "\n"
                "returns the state from the completed steps if the final step runs out\n"
                "of operands. raises ValueError if no instructions are registered or\n"
                "every registered instruction has a zero operand budget.\n");

    }

}

#endif
