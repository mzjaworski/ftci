#ifndef PYTHON_INSTRUCTION_HPP
#define PYTHON_INSTRUCTION_HPP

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

            void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    safe_execute,
                    ps, opcodes
                );
            }

            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    execute,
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
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::instruction::safe_execute)
            .def("opcode_cost", &mz::ftci::instruction::instruction::opcode_cost)
            .def("execute", &mz::ftci::instruction::instruction::execute);

        py::class_<mz::ftci::instruction::control_flow_instruction, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::control_flow_instruction>>(m_instruction, "control_flow_instruction")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::control_flow_instruction::safe_execute)
            .def("opcode_cost", &mz::ftci::instruction::control_flow_instruction::opcode_cost)
            .def("execute", &mz::ftci::instruction::control_flow_instruction::execute);

        // branch
        py::class_<mz::ftci::instruction::JNE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::JNE>>(m_instruction, "JNE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::JNE::execute);

        py::class_<mz::ftci::instruction::JE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::JE>>(m_instruction, "JE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::JE::execute);

        // condition
        py::class_<mz::ftci::instruction::AGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AGE>>(m_instruction, "AGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AGE::execute);

        py::class_<mz::ftci::instruction::SGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SGE>>(m_instruction, "SGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SGE::execute);

        py::class_<mz::ftci::instruction::ALE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ALE>>(m_instruction, "ALE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ALE::execute);

        py::class_<mz::ftci::instruction::SLE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SLE>>(m_instruction, "SLE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SLE::execute);

        py::class_<mz::ftci::instruction::AGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AGT>>(m_instruction, "AGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AGT::execute);

        py::class_<mz::ftci::instruction::SGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SGT>>(m_instruction, "SGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SGT::execute);

        py::class_<mz::ftci::instruction::ALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ALT>>(m_instruction, "ALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ALT::execute);

        py::class_<mz::ftci::instruction::SLT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SLT>>(m_instruction, "SLT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SLT::execute);

        py::class_<mz::ftci::instruction::AEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::AEQ>>(m_instruction, "AEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::AEQ::execute);

        py::class_<mz::ftci::instruction::SEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SEQ>>(m_instruction, "SEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SEQ::execute);

        // core
        py::class_<mz::ftci::instruction::MOVIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVIN>>(m_instruction, "MOVIN")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("execute", &mz::ftci::instruction::MOVIN::execute);

        py::class_<mz::ftci::instruction::MOVOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVOUT>>(m_instruction, "MOVOUT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVOUT::execute);

        py::class_<mz::ftci::instruction::MOVGP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVGP>>(m_instruction, "MOVGP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVGP::execute);

        py::class_<mz::ftci::instruction::MOVCNS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVCNS>>(m_instruction, "MOVCNS")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVCNS::execute);

        py::class_<mz::ftci::instruction::NOOP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::NOOP>>(m_instruction, "NOOP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::NOOP::execute);

        py::class_<mz::ftci::instruction::HALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HALT>>(m_instruction, "HALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::HALT::execute);

        // remaining
        py::class_<mz::ftci::instruction::ADD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ADD>>(m_instruction, "ADD")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ADD::execute);

        py::class_<mz::ftci::instruction::SUB, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SUB>>(m_instruction, "SUB")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SUB::execute);

        py::class_<mz::ftci::instruction::MUL, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MUL>>(m_instruction, "MUL")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MUL::execute);

        py::class_<mz::ftci::instruction::LXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LXOR>>(m_instruction, "LXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LXOR::execute);

        py::class_<mz::ftci::instruction::BXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BXOR>>(m_instruction, "BXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::BXOR::execute);

    }

}

#endif
