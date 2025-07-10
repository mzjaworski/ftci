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

        py::class_<mz::ftci::instruction::control_flow_instruction, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::control_flow_instruction>>(m_instruction, "control_flow_instruction")
            .def(py::init<const std::size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::control_flow_instruction::safe_execute, py::arg("ps"), py::arg("opcodes"))
            .def("execute", &mz::ftci::instruction::control_flow_instruction::execute, py::arg("ps"), py::arg("opcodes"));

        // ------------------------------------------- static instructions ------------------------------------------ //

        // activation function instructions
        py::class_<mz::ftci::instruction::CELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::CELU>>(m_instruction, "CELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::CELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::CELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ELU>>(m_instruction, "ELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::ELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::GELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::GELU>>(m_instruction, "GELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::GELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::GELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HARDSHRINK, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HARDSHRINK>>(m_instruction, "HARDSHRINK")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::HARDSHRINK::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::HARDSHRINK::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HARDSIGMOID, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HARDSIGMOID>>(m_instruction, "HARDSIGMOID")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::HARDSIGMOID::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::HARDSIGMOID::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HARDSWISH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HARDSWISH>>(m_instruction, "HARDSWISH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::HARDSWISH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::HARDSWISH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HARDTANH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HARDTANH>>(m_instruction, "HARDTANH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::HARDTANH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::HARDTANH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LEAKYRELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LEAKYRELU>>(m_instruction, "LEAKYRELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LEAKYRELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LEAKYRELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOGSIGMOID, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOGSIGMOID>>(m_instruction, "LOGSIGMOID")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LOGSIGMOID::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOGSIGMOID::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MISH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MISH>>(m_instruction, "MISH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MISH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MISH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::PRELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::PRELU>>(m_instruction, "PRELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::PRELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::PRELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::RELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::RELU>>(m_instruction, "RELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::RELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::RELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::RELU6, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::RELU6>>(m_instruction, "RELU6")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::RELU6::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::RELU6::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::RRELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::RRELU>>(m_instruction, "RRELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::RRELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::RRELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SELU>>(m_instruction, "SELU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SELU::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SIGMOID, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SIGMOID>>(m_instruction, "SIGMOID")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SIGMOID::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SIGMOID::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SILU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SILU>>(m_instruction, "SILU")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SILU::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SILU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SOFTPLUS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SOFTPLUS>>(m_instruction, "SOFTPLUS")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SOFTPLUS::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SOFTPLUS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SOFTSHRINK, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SOFTSHRINK>>(m_instruction, "SOFTSHRINK")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SOFTSHRINK::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SOFTSHRINK::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SOFTSIGN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SOFTSIGN>>(m_instruction, "SOFTSIGN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::SOFTSIGN::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::SOFTSIGN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::TANHSHRINK, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::TANHSHRINK>>(m_instruction, "TANHSHRINK")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::TANHSHRINK::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::TANHSHRINK::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::THRESHOLD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::THRESHOLD>>(m_instruction, "THRESHOLD")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
             .def("execute", &mz::ftci::instruction::THRESHOLD::execute, py::arg("ps"), py::arg("opcodes"))
             .def("update_index_range", &mz::ftci::instruction::THRESHOLD::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // arithmetic instruction
        py::class_<mz::ftci::instruction::ABS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ABS>>(m_instruction, "ABS")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::ABS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ABS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ADD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ADD>>(m_instruction, "ADD")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::ADD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ADD::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BISYMINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BISYMINV>>(m_instruction, "BISYMINV")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::BISYMINV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BISYMINV::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BISYMLOG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BISYMLOG>>(m_instruction, "BISYMLOG")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::BISYMLOG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BISYMLOG::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DIV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DIV>>(m_instruction, "DIV")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::DIV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DIV::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::EXP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::EXP>>(m_instruction, "EXP")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::EXP::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::EXP::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::EXP2, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::EXP2>>(m_instruction, "EXP2")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::EXP2::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::EXP2::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LN>>(m_instruction, "LN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG1P, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG1P>>(m_instruction, "LOG1P")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LOG1P::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG1P::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG2, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG2>>(m_instruction, "LOG2")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LOG2::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG2::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG10, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG10>>(m_instruction, "LOG10")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LOG10::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG10::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOD>>(m_instruction, "MOD")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MOD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOD::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MUL, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MUL>>(m_instruction, "MUL")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MUL::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MUL::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MULINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MULINV>>(m_instruction, "MULINV")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MULINV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MULINV::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::NEG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::NEG>>(m_instruction, "NEG")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::NEG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::NEG::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::POW, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::POW>>(m_instruction, "POW")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::POW::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::POW::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SQRT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SQRT>>(m_instruction, "SQRT")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::SQRT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SQRT::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SUB, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SUB>>(m_instruction, "SUB")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::SUB::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SUB::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // branching instructions
        py::class_<mz::ftci::instruction::JNE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::JNE>>(m_instruction, "JNE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::JNE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::JE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::JE>>(m_instruction, "JE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::JE::execute, py::arg("ps"), py::arg("opcodes"));

        // condition
        py::class_<mz::ftci::instruction::AGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AGE>>(m_instruction, "AGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AGE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SGE>>(m_instruction, "SGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SGE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ALE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ALE>>(m_instruction, "ALE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ALE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SLE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SLE>>(m_instruction, "SLE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SLE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::AGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AGT>>(m_instruction, "AGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AGT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SGT>>(m_instruction, "SGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SGT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ALT>>(m_instruction, "ALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ALT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SLT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SLT>>(m_instruction, "SLT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SLT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::AEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AEQ>>(m_instruction, "AEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AEQ::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SEQ>>(m_instruction, "SEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SEQ::execute, py::arg("ps"), py::arg("opcodes"));

        // core
        py::class_<mz::ftci::instruction::MOVIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVIN>>(m_instruction, "MOVIN")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::MOVIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::MOVIN::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ACCIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ACCIN>>(m_instruction, "ACCIN")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::ACCIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ACCIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::ACCIN::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVOUT>>(m_instruction, "MOVOUT")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::MOVOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::MOVOUT::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ACCOUT>>(m_instruction, "ACCOUT")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::ACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::ACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVGP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVGP>>(m_instruction, "MOVGP")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::MOVGP::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVGP::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVCNS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVCNS>>(m_instruction, "MOVCNS")
            .def(py::init<const std::size_t>(), py::arg("mov_count") = 1)
            .def("execute", &mz::ftci::instruction::MOVCNS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVCNS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::NOOP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::NOOP>>(m_instruction, "NOOP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::NOOP::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HALT>>(m_instruction, "HALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::HALT::execute, py::arg("ps"), py::arg("opcodes"));

        // logic instructions
        py::class_<mz::ftci::instruction::LXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LXOR>>(m_instruction, "LXOR")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::LXOR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LXOR::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BXOR>>(m_instruction, "BXOR")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::BXOR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BXOR::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // statistic instructions
        py::class_<mz::ftci::instruction::MEAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MEAN>>(m_instruction, "MEAN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MEAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MEAN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MEDIAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MEDIAN>>(m_instruction, "MEDIAN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MEDIAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MEDIAN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::STD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::STD>>(m_instruction, "STD")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::STD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::STD::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::VAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::VAR>>(m_instruction, "VAR")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::VAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::VAR::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // neural instructions
        py::class_<mz::ftci::instruction::LINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LINEAR>>(m_instruction, "LINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("in_reg") = 2, py::arg("out_reg") = 2)
            .def("execute", &mz::ftci::instruction::LINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::LINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::LINEAR::memory_budget);

        py::class_<mz::ftci::instruction::CASUALCONV1D, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::CASUALCONV1D>>(m_instruction, "CASUALCONV1D")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("in_reg") = 2, py::arg("out_reg") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::CASUALCONV1D::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::CASUALCONV1D::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::CASUALCONV1D::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::CASUALCONV1D::memory_budget);

        py::class_<mz::ftci::instruction::LSTM, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LSTM>>(m_instruction, "LSTM")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("in_reg") = 2, py::arg("out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::LSTM::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LSTM::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::LSTM::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::LSTM::memory_budget);

        py::class_<mz::ftci::instruction::GRU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::GRU>>(m_instruction, "GRU")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("in_reg") = 2, py::arg("out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::GRU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::GRU::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::GRU::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::GRU::memory_budget);

        py::class_<mz::ftci::instruction::RNN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::RNN>>(m_instruction, "RNN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("in_reg") = 2, py::arg("out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::RNN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::RNN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::RNN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::RNN::memory_budget);

        // trigonometric instructions
        py::class_<mz::ftci::instruction::COS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::COS>>(m_instruction, "COS")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::COS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::COS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::COSH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::COSH>>(m_instruction, "COSH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::COSH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::COSH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SIN>>(m_instruction, "SIN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::SIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SIN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SINH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SINH>>(m_instruction, "SINH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::SINH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SINH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::TAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::TAN>>(m_instruction, "TAN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::TAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::TAN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::TANH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::TANH>>(m_instruction, "TANH")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::TANH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::TANH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // remaining instructions
        py::class_<mz::ftci::instruction::ARGMAX, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ARGMAX>>(m_instruction, "ARGMAX")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::ARGMAX::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ARGMAX::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ARGMIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ARGMIN>>(m_instruction, "ARGMIN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::ARGMIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ARGMIN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MAX, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MAX>>(m_instruction, "MAX")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MAX::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MAX::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MIN>>(m_instruction, "MIN")
            .def(py::init<const std::size_t>(), py::arg("ins_count") = 1)
            .def("execute", &mz::ftci::instruction::MIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MIN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        // ------------------------------------------ dynamic instructions ------------------------------------------ //

        // activation function instructions
        py::class_<mz::ftci::instruction::DMISH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMISH>>(m_instruction, "DMISH")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DMISH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMISH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSMISH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMISH>>(m_instruction, "DSMISH")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSMISH::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DRELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRELU>>(m_instruction, "DRELU")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DRELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DHEAVISIDE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DHEAVISIDE>>(m_instruction, "DHEAVISIDE")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DHEAVISIDE::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DHEAVISIDE::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSHEAVISIDE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSHEAVISIDE>>(m_instruction, "DSHEAVISIDE")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSHEAVISIDE::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSIGMOID, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSIGMOID>>(m_instruction, "DSIGMOID")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSIGMOID::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSIGMOID::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSELU>>(m_instruction, "DSELU")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSELU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSELU::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSSELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSSELU>>(m_instruction, "DSSELU")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSSELU::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSRELU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSRELU>>(m_instruction, "DSRELU")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSRELU::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSSIGMOID, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSSIGMOID>>(m_instruction, "DSSIGMOID")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSSIGMOID::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSOFTSIGN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSOFTSIGN>>(m_instruction, "DSOFTSIGN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSOFTSIGN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSOFTSIGN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSSOFTSIGN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSSOFTSIGN>>(m_instruction, "DSSOFTSIGN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSSOFTSIGN::execute, py::arg("ps"), py::arg("opcodes"));

        // arithmetic instructions
        py::class_<mz::ftci::instruction::DABS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DABS>>(m_instruction, "DABS")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DABS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DABS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSABS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSABS>>(m_instruction, "DSABS")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSABS::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DBISYMLOG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBISYMLOG>>(m_instruction, "DBISYMLOG")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DBISYMLOG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBISYMLOG::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSBISYMLOG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSBISYMLOG>>(m_instruction, "DSBISYMLOG")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSBISYMLOG::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DGAUSSIAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DGAUSSIAN>>(m_instruction, "DGAUSSIAN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DGAUSSIAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DGAUSSIAN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSGAUSSIAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSGAUSSIAN>>(m_instruction, "DSGAUSSIAN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSGAUSSIAN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DMULINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMULINV>>(m_instruction, "DMULINV")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DMULINV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMULINV::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSMULINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMULINV>>(m_instruction, "DSMULINV")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSMULINV::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DNEG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DNEG>>(m_instruction, "DNEG")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DNEG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DNEG::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSNEG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSNEG>>(m_instruction, "DSNEG")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSNEG::execute, py::arg("ps"), py::arg("opcodes"));

        // core instructions required by the system to operate effectively
        py::class_<mz::ftci::instruction::DACCIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DACCIN>>(m_instruction, "DACCIN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DACCIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DACCIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DACCIN::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DACCOUT>>(m_instruction, "DACCOUT")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBILINEARIN>>(m_instruction, "DBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DMBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMBILINEARIN>>(m_instruction, "DMBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DMBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DMBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DMBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DBIMLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIMLINEARIN>>(m_instruction, "DBIMLINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DBIMLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIMLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIMLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIMLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DBIMCASUALCONV1DIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIMCASUALCONV1DIN>>(m_instruction, "DBIMCASUALCONV1DIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DBIMCASUALCONV1DIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIMCASUALCONV1DIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIMCASUALCONV1DIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIMCASUALCONV1DIN::memory_budget);

        py::class_<mz::ftci::instruction::DBIRNNIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIRNNIN>>(m_instruction, "DBIRNNIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DBIRNNIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIRNNIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIRNNIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIRNNIN::memory_budget);

        py::class_<mz::ftci::instruction::DBIMLINEARINACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIMLINEARINACCOUT>>(m_instruction, "DBIMLINEARINACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2)
            .def("execute", &mz::ftci::instruction::DBIMLINEARINACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIMLINEARINACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIMLINEARINACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIMLINEARINACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DBITLINEARINACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBITLINEARINACCOUT>>(m_instruction, "DBITLINEARINACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2)
            .def("execute", &mz::ftci::instruction::DBITLINEARINACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBITLINEARINACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBITLINEARINACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBITLINEARINACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT>>(m_instruction, "DBIMCASUALCONV1DINACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIMCASUALCONV1DINACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DBITCASUALCONV1DINACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBITCASUALCONV1DINACCOUT>>(m_instruction, "DBITCASUALCONV1DINACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DBITCASUALCONV1DINACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBITCASUALCONV1DINACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBITCASUALCONV1DINACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBITCASUALCONV1DINACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DBIRNNINACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DBIRNNINACCOUT>>(m_instruction, "DBIRNNINACCOUT")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DBIRNNINACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DBIRNNINACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DBIRNNINACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DBIRNNINACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DSBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSBILINEARIN>>(m_instruction, "DSBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DSMBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMBILINEARIN>>(m_instruction, "DSMBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSMBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSMBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSMBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSMBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DTBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DTBILINEARIN>>(m_instruction, "DTBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DTBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DTBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DTBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DTBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DRBILINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRBILINEARIN>>(m_instruction, "DRBILINEARIN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DRBILINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRBILINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DRBILINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DRBILINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLINEARIN>>(m_instruction, "DLINEARIN")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DSLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSLINEARIN>>(m_instruction, "DSLINEARIN")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DSMLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMLINEARIN>>(m_instruction, "DSMLINEARIN")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSMLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSMLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSMLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSMLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DTLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DTLINEARIN>>(m_instruction, "DTLINEARIN")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DTLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DTLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DTLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DTLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DRLINEARIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRLINEARIN>>(m_instruction, "DRLINEARIN")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DRLINEARIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRLINEARIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DRLINEARIN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DRLINEARIN::memory_budget);

        py::class_<mz::ftci::instruction::DLINEAROUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLINEAROUT>>(m_instruction, "DLINEAROUT")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DLINEAROUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLINEAROUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLINEAROUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLINEAROUT::memory_budget);

        py::class_<mz::ftci::instruction::DLINEARACCOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLINEARACCOUT>>(m_instruction, "DLINEARACCOUT")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DLINEARACCOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLINEARACCOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLINEARACCOUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLINEARACCOUT::memory_budget);

        py::class_<mz::ftci::instruction::DSLINEAROUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSLINEAROUT>>(m_instruction, "DSLINEAROUT")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSLINEAROUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSLINEAROUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSLINEAROUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSLINEAROUT::memory_budget);

        py::class_<mz::ftci::instruction::DTLINEAROUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DTLINEAROUT>>(m_instruction, "DTLINEAROUT")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DTLINEAROUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DTLINEAROUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DTLINEAROUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DTLINEAROUT::memory_budget);

        py::class_<mz::ftci::instruction::DRLINEAROUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRLINEAROUT>>(m_instruction, "DRLINEAROUT")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DRLINEAROUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRLINEAROUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DRLINEAROUT::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DRLINEAROUT::memory_budget);

        py::class_<mz::ftci::instruction::DMOVGP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMOVGP>>(m_instruction, "DMOVGP")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DMOVGP::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMOVGP::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DMOVIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMOVIN>>(m_instruction, "DMOVIN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DMOVIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMOVIN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DMOVIN::update_statistics, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DMOVOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DMOVOUT>>(m_instruction, "DMOVOUT")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DMOVOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DMOVOUT::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DMOVOUT::update_statistics, py::arg("ps"), py::arg("opcodes"));

        // neural instructions
        py::class_<mz::ftci::instruction::DLINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLINEAR>>(m_instruction, "DLINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DLINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLINEAR::memory_budget);

        py::class_<mz::ftci::instruction::DSLINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSLINEAR>>(m_instruction, "DSLINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSLINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSLINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSLINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSLINEAR::memory_budget);

        py::class_<mz::ftci::instruction::DSMLINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMLINEAR>>(m_instruction, "DSMLINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DSMLINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSMLINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSMLINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSMLINEAR::memory_budget);

        py::class_<mz::ftci::instruction::DTLINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DTLINEAR>>(m_instruction, "DTLINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DTLINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DTLINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DTLINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DTLINEAR::memory_budget);

        py::class_<mz::ftci::instruction::DRLINEAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRLINEAR>>(m_instruction, "DRLINEAR")
            .def(py::init<const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2)
            .def("execute", &mz::ftci::instruction::DRLINEAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRLINEAR::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DRLINEAR::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DRLINEAR::memory_budget);

        py::class_<mz::ftci::instruction::DCASUALCONV1D, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DCASUALCONV1D>>(m_instruction, "DCASUALCONV1D")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DCASUALCONV1D::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DCASUALCONV1D::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DCASUALCONV1D::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DCASUALCONV1D::memory_budget);

        py::class_<mz::ftci::instruction::DSCASUALCONV1D, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSCASUALCONV1D>>(m_instruction, "DSCASUALCONV1D")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DSCASUALCONV1D::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSCASUALCONV1D::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSCASUALCONV1D::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSCASUALCONV1D::memory_budget);

        py::class_<mz::ftci::instruction::DSMCASUALCONV1D, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSMCASUALCONV1D>>(m_instruction, "DSMCASUALCONV1D")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_kernel") = 100, py::arg("max_dilation") = 10)
            .def("execute", &mz::ftci::instruction::DSMCASUALCONV1D::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSMCASUALCONV1D::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSMCASUALCONV1D::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSMCASUALCONV1D::memory_budget);

        py::class_<mz::ftci::instruction::DLSTM, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DLSTM>>(m_instruction, "DLSTM")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DLSTM::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DLSTM::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DLSTM::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DLSTM::memory_budget);

        py::class_<mz::ftci::instruction::DSLSTM, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSLSTM>>(m_instruction, "DSLSTM")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DSLSTM::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSLSTM::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSLSTM::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSLSTM::memory_budget);

        py::class_<mz::ftci::instruction::DGRU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DGRU>>(m_instruction, "DGRU")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DGRU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DGRU::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DGRU::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DGRU::memory_budget);

        py::class_<mz::ftci::instruction::DSGRU, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSGRU>>(m_instruction, "DSGRU")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DSGRU::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSGRU::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSGRU::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSGRU::memory_budget);

        py::class_<mz::ftci::instruction::DRNN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DRNN>>(m_instruction, "DRNN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DRNN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DRNN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DRNN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DRNN::memory_budget);

        py::class_<mz::ftci::instruction::DSRNN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSRNN>>(m_instruction, "DSRNN")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t>(), py::arg("max_in_reg") = 2, py::arg("max_out_reg") = 2, py::arg("max_history") = 100, py::arg("max_layers") = 3, py::arg("max_batch_size") = 5120)
            .def("execute", &mz::ftci::instruction::DSRNN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSRNN::update_index_range, py::arg("ps"), py::arg("opcodes"))
            .def("update_statistics", &mz::ftci::instruction::DSRNN::update_statistics, py::arg("ps"), py::arg("opcodes"))
            .def("memory_budget", &mz::ftci::instruction::DSRNN::memory_budget);

        // trigonometric instructions
        py::class_<mz::ftci::instruction::DCOS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DCOS>>(m_instruction, "DCOS")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DCOS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DCOS::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSCOS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSCOS>>(m_instruction, "DSCOS")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSCOS::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSIN>>(m_instruction, "DSIN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DSIN::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSSIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSSIN>>(m_instruction, "DSSIN")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSSIN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DTANH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DTANH>>(m_instruction, "DTANH")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DTANH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DTANH::update_index_range, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DSTANH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DSTANH>>(m_instruction, "DSTANH")
            .def(py::init<const std::size_t>(), py::arg("max_ins") = 1)
            .def("execute", &mz::ftci::instruction::DSTANH::execute, py::arg("ps"), py::arg("opcodes"));

    }

}

#endif
