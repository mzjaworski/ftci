#ifndef ARITHMETIC_HPP
#define ARITHMETIC_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::arithmetic {

    class ADD: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[ps->pc++];   // Destination register
            const auto regB = opcodes[ps->pc++];   // First source register
            const auto regC = opcodes[ps->pc++];   // Second source register
            ps->_gpr[regA] = ps->_gpr[regB] + ps->_gpr[regC];
        }
    };

    class SUB: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[ps->pc++];   // Destination register
            const auto regB = opcodes[ps->pc++];   // First source register
            const auto regC = opcodes[ps->pc++];   // Second source register
            ps->_gpr[regA] = ps->_gpr[regB] - ps->_gpr[regC];
        }
    };

    class MUL: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[ps->pc++];   // Destination register
            const auto regB = opcodes[ps->pc++];   // First source register
            const auto regC = opcodes[ps->pc++];   // Second source register
            ps->_gpr[regA] = ps->_gpr[regB] * ps->_gpr[regC];
        }
    };

}

#endif
