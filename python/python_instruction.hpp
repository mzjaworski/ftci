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

        py::class_<mz::ftci::instruction::CASUALCONV1DACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::CASUALCONV1DACCOUT>>(m_instruction, "CASUALCONV1DACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::CASUALCONV1DACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::CASUALCONV1DACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::CASUALCONV1DACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::CASUALCONV1DACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::LINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LINEARACCOUT>>(m_instruction, "LINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::LINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::LINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::LINEARACCOUT::memory_budget);



        py::class_<mz::ftci::instruction::LSEQLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LSEQLINEARACCOUT>>(m_instruction, "LSEQLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::LSEQLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LSEQLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::LSEQLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::LSEQLINEARACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DLSEQLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLSEQLINEARACCOUT>>(m_instruction, "DLSEQLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("gpr_activation_function") = "tanh", py::arg("or_activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::DLSEQLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLSEQLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLSEQLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLSEQLINEARACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::SEQLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SEQLINEARACCOUT>>(m_instruction, "SEQLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::SEQLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SEQLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::SEQLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::SEQLINEARACCOUT::memory_budget);



        py::class_<mz::ftci::instruction::BLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BLINEARACCOUT>>(m_instruction, "BLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg") = 2, py::arg("max_gpr_reg") = 2, py::arg("max_out_reg") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::BLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::BLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::BLINEARACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::SLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SLINEARACCOUT>>(m_instruction, "SLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::SLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::SLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::SLINEARACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::RNNACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::RNNACCOUT>>(m_instruction, "RNNACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120, py::arg("activation_function") = "tanh")
            .def("execute", &mz::ftci::instruction::RNNACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::RNNACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::RNNACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::RNNACCOUT::memory_budget);

    }

}

#endif
