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

            void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    safe_execute,
                    ps, opcodes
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
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::instruction::safe_execute, py::arg("ps"), py::arg("opcodes"))
            .def("opcode_budget", &mz::ftci::instruction::instruction::opcode_budget)
            .def("execute", &mz::ftci::instruction::instruction::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::instruction::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_codomain", &mz::ftci::instruction::instruction::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::control_flow_instruction, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::control_flow_instruction>>(m_instruction, "control_flow_instruction")
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("safe_execute", &mz::ftci::instruction::control_flow_instruction::safe_execute, py::arg("ps"), py::arg("opcodes"))
            .def("opcode_budget", &mz::ftci::instruction::control_flow_instruction::opcode_budget)
            .def("execute", &mz::ftci::instruction::control_flow_instruction::execute, py::arg("ps"), py::arg("opcodes"));

        // arithmetic instruction
        py::class_<mz::ftci::instruction::ABS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ABS>>(m_instruction, "ABS")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ABS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ABS::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ADD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ADD>>(m_instruction, "ADD")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ADD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ADD::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BISYMINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BISYMINV>>(m_instruction, "BISYMINV")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::BISYMINV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BISYMINV::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BISYMLOG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BISYMLOG>>(m_instruction, "BISYMLOG")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::BISYMLOG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BISYMLOG::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::DIV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::DIV>>(m_instruction, "DIV")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::DIV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::DIV::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::EXP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::EXP>>(m_instruction, "EXP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::EXP::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::EXP::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::EXP2, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::EXP2>>(m_instruction, "EXP2")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::EXP2::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::EXP2::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG>>(m_instruction, "LOG")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LOG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG1P, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG1P>>(m_instruction, "LOG1P")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LOG1P::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG1P::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG2, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG2>>(m_instruction, "LOG2")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LOG2::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG2::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::LOG10, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LOG10>>(m_instruction, "LOG10")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LOG10::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LOG10::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOD>>(m_instruction, "MOD")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOD::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MUL, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MUL>>(m_instruction, "MUL")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MUL::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MUL::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MULINV, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MULINV>>(m_instruction, "MULINV")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MULINV::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MULINV::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::NEG, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::NEG>>(m_instruction, "NEG")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::NEG::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::NEG::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::POW, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::POW>>(m_instruction, "POW")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::POW::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::POW::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SQRT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SQRT>>(m_instruction, "SQRT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SQRT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SQRT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SUB, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SUB>>(m_instruction, "SUB")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SUB::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SUB::execute, py::arg("ps"), py::arg("opcodes"));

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
            .def(py::init<const size_t>(), py::arg("opcode_budget") = 3)
            .def("execute", &mz::ftci::instruction::MOVIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVIN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVOUT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVOUT>>(m_instruction, "MOVOUT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVOUT::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVOUT::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVGP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVGP>>(m_instruction, "MOVGP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVGP::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVGP::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MOVCNS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MOVCNS>>(m_instruction, "MOVCNS")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MOVCNS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MOVCNS::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::NOOP, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::NOOP>>(m_instruction, "NOOP")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::NOOP::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::HALT, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::HALT>>(m_instruction, "HALT")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::HALT::execute, py::arg("ps"), py::arg("opcodes"));

        // logic instructions
        py::class_<mz::ftci::instruction::LXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::LXOR>>(m_instruction, "LXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::LXOR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::LXOR::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::BXOR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::BXOR>>(m_instruction, "BXOR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::BXOR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::BXOR::execute, py::arg("ps"), py::arg("opcodes"));

        // statistic instructions
        py::class_<mz::ftci::instruction::MEAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MEAN>>(m_instruction, "MEAN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MEAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MEAN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MEDIAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MEDIAN>>(m_instruction, "MEDIAN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MEDIAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MEDIAN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::STD, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::STD>>(m_instruction, "STD")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::STD::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::STD::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::VAR, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::VAR>>(m_instruction, "VAR")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::VAR::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::VAR::execute, py::arg("ps"), py::arg("opcodes"));

        // trigonometric instructions
        py::class_<mz::ftci::instruction::COS, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::COS>>(m_instruction, "COS")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::COS::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::COS::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::COSH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::COSH>>(m_instruction, "COSH")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::COSH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::COSH::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SIN>>(m_instruction, "SIN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SIN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::SINH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::SINH>>(m_instruction, "SINH")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::SINH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::SINH::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::TAN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::TAN>>(m_instruction, "TAN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::TAN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::TAN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::TANH, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::TANH>>(m_instruction, "TANH")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::TANH::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::TANH::execute, py::arg("ps"), py::arg("opcodes"));

        // remaining instructions
        py::class_<mz::ftci::instruction::ARGMAX, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ARGMAX>>(m_instruction, "ARGMAX")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ARGMAX::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ARGMAX::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::ARGMIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::ARGMIN>>(m_instruction, "ARGMIN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::ARGMIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::ARGMIN::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MAX, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MAX>>(m_instruction, "MAX")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MAX::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MAX::execute, py::arg("ps"), py::arg("opcodes"));

        py::class_<mz::ftci::instruction::MIN, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::MIN>>(m_instruction, "MIN")
            .def(py::init<>())
            .def("execute", &mz::ftci::instruction::MIN::execute, py::arg("ps"), py::arg("opcodes"))
            .def("update_index_range", &mz::ftci::instruction::MIN::execute, py::arg("ps"), py::arg("opcodes"));

    }

}

#endif
