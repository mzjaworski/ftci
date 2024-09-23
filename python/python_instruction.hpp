#ifndef PYTHON_INSTRUCTION_HPP
#define PYTHON_INSTRUCTION_HPP

#include "../include/ftci/instruction/instruction.hpp"
#include "../include/ftci/instruction/control_flow_instruction.hpp"
#include "../include/ftci/instruction/arithmetic.hpp"
#include "../include/ftci/instruction/branching.hpp"
#include "../include/ftci/instruction/conditional.hpp"
#include "../include/ftci/instruction/logic.hpp"
#include "../include/ftci/instruction/memory.hpp"
#include "../include/ftci/instruction/miscellaneous.hpp"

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

    class py_control_flow_instruction: public control_flow_instruction {
        using control_flow_instruction::control_flow_instruction;

        void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override {
            PYBIND11_OVERRIDE(
                void,
                mz::ftci::instruction::control_flow_instruction,
                safe_execute,
                ps, opcodes
            );
        }

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override {
            PYBIND11_OVERRIDE(
                void,
                mz::ftci::instruction::control_flow_instruction,
                execute,
                ps, opcodes
            );
        }
    };

}

FIX_SHARED_POINTER_REFCOUNTER(mz::ftci::instruction::instruction)
FIX_SHARED_POINTER_REFCOUNTER(mz::ftci::instruction::control_flow_instruction)

namespace mz::ftci::python {

    void init_instruction(pybind11::module& m_ftci) {
        auto m_instruction = m_ftci.def_submodule("instruction");

        // base classes
        py::class_<mz::ftci::instruction::instruction, mz::ftci::instruction::py_instruction, std::shared_ptr<mz::ftci::instruction::instruction>>(m_instruction, "instruction")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::instruction::safe_execute)
            .def("opcode_cost", &mz::ftci::instruction::instruction::opcode_cost)
            .def("execute", &mz::ftci::instruction::instruction::execute);

        py::class_<mz::ftci::instruction::control_flow_instruction, mz::ftci::instruction::py_control_flow_instruction, std::shared_ptr<mz::ftci::instruction::control_flow_instruction>>(m_instruction, "control_flow_instruction")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::control_flow_instruction::safe_execute)
            .def("opcode_cost", &mz::ftci::instruction::control_flow_instruction::opcode_cost)
            .def("execute", &mz::ftci::instruction::control_flow_instruction::execute);

        // arithmetic
        auto m_arithmetic = m_instruction.def_submodule("arithmetic");

        py::class_<mz::ftci::instruction::arithmetic::ADD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::arithmetic::ADD>>(m_arithmetic, "ADD")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::arithmetic::ADD::execute);

        py::class_<mz::ftci::instruction::arithmetic::SUB, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::arithmetic::SUB>>(m_arithmetic, "SUB")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::arithmetic::SUB::execute);

        py::class_<mz::ftci::instruction::arithmetic::MUL, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::arithmetic::MUL>>(m_arithmetic, "MUL")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::arithmetic::MUL::execute);

        // branching
        auto m_branching = m_instruction.def_submodule("branching");

        py::class_<mz::ftci::instruction::branching::JNE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::branching::JNE>>(m_branching, "JNE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::branching::JNE::execute);

        py::class_<mz::ftci::instruction::branching::JE, mz::ftci::instruction::control_flow_instruction, std::shared_ptr<mz::ftci::instruction::branching::JE>>(m_branching, "JE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::branching::JE::execute);

        // conditional
        auto m_conditional = m_instruction.def_submodule("conditional");

        py::class_<mz::ftci::instruction::conditional::AGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::AGE>>(m_conditional, "AGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::AGE::execute);

        py::class_<mz::ftci::instruction::conditional::SGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SGE>>(m_conditional, "SGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SGE::execute);

        py::class_<mz::ftci::instruction::conditional::SGE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SGE>>(m_conditional, "SGE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SGE::execute);

        py::class_<mz::ftci::instruction::conditional::ALE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::ALE>>(m_conditional, "ALE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::ALE::execute);

        py::class_<mz::ftci::instruction::conditional::SLE, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SLE>>(m_conditional, "SLE")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SLE::execute);

        py::class_<mz::ftci::instruction::conditional::AGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::AGT>>(m_conditional, "AGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::AGT::execute);

        py::class_<mz::ftci::instruction::conditional::SGT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SGT>>(m_conditional, "SGT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SGT::execute);

        py::class_<mz::ftci::instruction::conditional::ALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::ALT>>(m_conditional, "ALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::ALT::execute);

        py::class_<mz::ftci::instruction::conditional::SLT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SLT>>(m_conditional, "SLT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SLT::execute);

        py::class_<mz::ftci::instruction::conditional::AEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::AEQ>>(m_conditional, "AEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::AEQ::execute);

        py::class_<mz::ftci::instruction::conditional::SEQ, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::conditional::SEQ>>(m_conditional, "SEQ")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::conditional::SEQ::execute);

        // logic
        auto m_logic = m_instruction.def_submodule("logic");

        py::class_<mz::ftci::instruction::logic::LXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::logic::LXOR>>(m_logic, "LXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::logic::LXOR::execute);

        py::class_<mz::ftci::instruction::logic::BXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::logic::BXOR>>(m_logic, "BXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::logic::BXOR::execute);

        // memory
        auto m_memory = m_instruction.def_submodule("memory");

        py::class_<mz::ftci::instruction::memory::MOVIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::memory::MOVIN>>(m_memory, "MOVIN")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("execute", &mz::ftci::instruction::memory::MOVIN::execute);

        py::class_<mz::ftci::instruction::memory::MOVOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::memory::MOVOUT>>(m_memory, "MOVOUT")
            .def("execute", &mz::ftci::instruction::memory::MOVOUT::execute);

        py::class_<mz::ftci::instruction::memory::MOVGP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::memory::MOVGP>>(m_memory, "MOVGP")
            .def("execute", &mz::ftci::instruction::memory::MOVGP::execute);

        py::class_<mz::ftci::instruction::memory::MOVCNS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::memory::MOVCNS>>(m_memory, "MOVCNS")
            .def("execute", &mz::ftci::instruction::memory::MOVCNS::execute);

        // miscellaneous
        auto m_miscellaneous = m_instruction.def_submodule("miscellaneous");

        py::class_<mz::ftci::instruction::miscellaneous::NOOP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::miscellaneous::NOOP>>(m_miscellaneous, "NOOP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::miscellaneous::NOOP::execute);

        py::class_<mz::ftci::instruction::miscellaneous::HALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::miscellaneous::HALT>>(m_miscellaneous, "HALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::miscellaneous::HALT::execute);

    }

}

#endif
