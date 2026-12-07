//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_INSTRUCTION_HPP
#define FTCI_PYTHON_INSTRUCTION_HPP

#include "../include/ftci/instructions.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>


namespace mz::ftci::instruction {

    class py_instruction: public instruction {
        public:
            using instruction::instruction;

            void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    safe_execute,
                    ps, opcodes
                );
            }

            std::size_t opcode_budget() const override {
                PYBIND11_OVERRIDE(
                    std::size_t,
                    mz::ftci::instruction::instruction,
                    opcode_budget,
                );
            }

            std::size_t memory_budget() const override {
                PYBIND11_OVERRIDE(
                    std::size_t,
                    mz::ftci::instruction::instruction,
                    memory_budget,
                );
            }

            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    execute,
                    ps, opcodes
                );
            }

            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    update_index_range,
                    ps, opcodes
                );
            }

            void update_codomain(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    update_codomain,
                    ps, opcodes
                );
            }
    };

}

FIX_SHARED_POINTER_REFCOUNTER(mz::ftci::instruction::instruction)

namespace mz::ftci::python {

    void init_instruction(pybind11::module& m) {
        auto m_instruction = m.def_submodule("instruction");

        // base classes
        py::class_<mz::ftci::instruction::instruction, mz::ftci::instruction::py_instruction, std::shared_ptr<mz::ftci::instruction::instruction>>(m_instruction, "instruction")
            .def(py::init<const std::size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::instruction::safe_execute, py::arg("ps"), py::arg("opcodes"))
            .def("opcode_budget", &mz::ftci::instruction::instruction::opcode_budget)
            .def("memory_budget", &mz::ftci::instruction::instruction::memory_budget)
            .def("execute", &mz::ftci::instruction::instruction::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::instruction::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_codomain", &mz::ftci::instruction::instruction::update_codomain, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::causal_conv1d, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::causal_conv1d>>(m_instruction, "causal_conv1d")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::causal_conv1d::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::causal_conv1d::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::causal_conv1d::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::causal_conv1d::memory_budget);

        py::class_<mz::ftci::instruction::linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::linear>>(m_instruction, "linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::linear::memory_budget);



        py::class_<mz::ftci::instruction::step_window_linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::step_window_linear>>(m_instruction, "step_window_linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::step_window_linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::step_window_linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::step_window_linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::step_window_linear::memory_budget);

        py::class_<mz::ftci::instruction::split_window_linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::split_window_linear>>(m_instruction, "split_window_linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("gpr_activation_function") = "tanh", py::arg("or_activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::split_window_linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::split_window_linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::split_window_linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::split_window_linear::memory_budget);

        py::class_<mz::ftci::instruction::window_linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::window_linear>>(m_instruction, "window_linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::window_linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::window_linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::window_linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::window_linear::memory_budget);



        py::class_<mz::ftci::instruction::step_linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::step_linear>>(m_instruction, "step_linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg") = 2, py::arg("max_gpr_reg") = 2, py::arg("max_out_reg") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::step_linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::step_linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::step_linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::step_linear::memory_budget);

        py::class_<mz::ftci::instruction::range_linear, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::range_linear>>(m_instruction, "range_linear")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::range_linear::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::range_linear::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::range_linear::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::range_linear::memory_budget);

        py::class_<mz::ftci::instruction::window_rnn, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::window_rnn>>(m_instruction, "window_rnn")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::window_rnn::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::window_rnn::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::window_rnn::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::window_rnn::memory_budget);

    }

}

#endif
